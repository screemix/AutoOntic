"""PDF pages → cleaned, page-addressable text flow plus document metadata.

Only poppler's ``pdftotext`` is used (no Python PDF dependency): the raw mode
for prose and the ``-layout`` mode for tables. Pages without a text layer are
reported, never silently dropped (OCR is not available in this repository).
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from src.ontodisco.corpus.pdf_to_corpus import (
    _LEADER_RE,
    clean_page_list,
    parse_source,
    pdf_pages,
)
from src.ontodisco.corpus.pdf_to_corpus import latest_amendment as _latest_act

MIN_PAGE_CHARS = 40          # fewer non-space characters in the raw page = no text layer
EMBEDDING_MODEL = "facebook/mcontriever"  # configs/pt_aneel/pt_aneel.yaml: embedding.contriever_model
EMBEDDING_MAX_TOKENS = 512   # BertTokenizer.model_max_length of the model above

# Noise that the edge-repetition heuristic of pdf_to_corpus does not always catch.
_NOISE_LINE_RES = [
    re.compile(r"^Leis\.org/aneel\b.*Gerado em:.*$"),
    re.compile(r"^\d{1,4}\s*/\s*\d{1,4}$"),                       # "15/187"
    re.compile(r"^DI[ÁA]RIO OFICIAL DA UNI[ÃA]O$"),
    re.compile(r"^Publicado em:\s*\d{2}/\d{2}/\d{4}\s*\|.*$"),       # DOU masthead
    re.compile(r"^Este conte[úu]do n[ãa]o substitui o publicado na vers[ãa]o certificada\.?$"),
]
# Clitic pronouns: "aplica-\nse" keeps its hyphen; "infor-\nmar" is rejoined.
_CLITICS = r"(?:se|lo|la|los|las|lhe|lhes|me|te|nos|vos|o|a|os|as|á|ão|ia|iam)"
_HYPHEN_CLITIC_RE = re.compile(rf"(\w)-\n({_CLITICS})\b")
_HYPHEN_RE = re.compile(r"(\w)-\n(\w)")
_LONE_ART_LABEL_RE = re.compile(r"^(Art\.\s*\d+[º°]?(?:-[A-Z])?)\.?\s*$")
# "Art. 9º Art. 9º O relacionamento…": an empty label immediately repeated (compiled text artefact).
_EMPTY_REPEATED_LABEL_RE = re.compile(r"\bArt\.\s*(\d+)([º°]?)(-[A-Z])?\.?[ \n]+(?=Art\.\s*\1\2(?:\3)?\b)")


@dataclass
class Page:
    number: int          # 1-based physical page
    raw_chars: int       # non-space characters before cleaning
    text: str            # cleaned raw-mode text
    layout: str          # cleaned layout-mode text
    fffd: int            # U+FFFD replacement characters (broken font encoding)

    @property
    def sem_texto(self) -> bool:
        return self.raw_chars < MIN_PAGE_CHARS


@dataclass
class DocMeta:
    doc_id: str
    arquivo_fonte: str
    familia: str
    tipo_ato: str | None
    numero: str | None
    ano: int | None
    modulo: str | None
    versao: str | None
    versao_fonte: str              # where versao came from (for the report)
    ultima_alteracao: str | None   # e.g. "REN 1.147/2025" (newest amendment note cited)
    anexo_de: str | None = None    # PRODIST: "Anexo VIII"
    nulos: dict = field(default_factory=dict)  # field -> reason it is None
    extra: dict = field(default_factory=dict)  # source fields carried as-is (.md front matter)


@dataclass
class SourceText:
    meta: DocMeta
    pages: list[Page]
    flow: str                       # cleaned pages joined by "\n"
    page_starts: list[int]          # flow offset where each kept page starts
    page_numbers: list[int]         # physical number of each kept page
    fonte: str = "pdf"              # pdf | md (extract_md: no pages, headings marked by the source)
    md_headings: list[tuple[int, int, int]] = field(default_factory=list)  # (start, end, '#' count) in flow

    def page_at(self, offset: int) -> int | None:
        if self.fonte == "md":
            return None
        i = bisect.bisect_right(self.page_starts, offset) - 1
        return self.page_numbers[max(i, 0)]

    @property
    def pages_without_text(self) -> list[int]:
        return [p.number for p in self.pages if p.sem_texto]


# ─────────────────────────────── cleaning ───────────────────────────────

def normalize_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    lines = [ln for ln in text.split("\n") if not any(r.match(ln.strip()) for r in _NOISE_LINE_RES)]
    text = "\n".join(lines)
    text = _LEADER_RE.sub(" … ", text)
    text = _HYPHEN_CLITIC_RE.sub(r"\1-\2", text)
    text = _HYPHEN_RE.sub(r"\1\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = _EMPTY_REPEATED_LABEL_RE.sub("", text)
    return text.strip()


def normalize_layout_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    lines = [ln.rstrip() for ln in text.split("\n") if not any(r.match(ln.strip()) for r in _NOISE_LINE_RES)]
    return "\n".join(lines).strip("\n")


def _drop_lone_labels(flow: str) -> str:
    """'Art. 97.' alone on a line, repeated as the start of the next line, is a
    rendering artefact of the compiled text (label of the new wording)."""
    lines = flow.split("\n")
    kept = []
    for i, line in enumerate(lines):
        m = _LONE_ART_LABEL_RE.match(line.strip())
        if m and i + 1 < len(lines):
            label = re.sub(r"\s+", " ", m.group(1))
            nxt = re.sub(r"\s+", " ", lines[i + 1].strip())
            if nxt.startswith(label) and len(nxt) > len(label) + 2:
                continue
        kept.append(line)
    return "\n".join(kept)


# ─────────────────────────────── metadata ───────────────────────────────

_MONTHS = "JANEIRO|FEVEREIRO|MAR[ÇC]O|ABRIL|MAIO|JUNHO|JULHO|AGOSTO|SETEMBRO|OUTUBRO|NOVEMBRO|DEZEMBRO"
_REN_TITLE_RE = re.compile(
    rf"RESOLU[ÇC][ÃA]O NORMATIVA(?: ANEEL)? N[º°O]\s*([\d.]+|X+),?\s+DE\s+(\d{{1,2}}|X+)[º°]?\s+DE\s+"
    rf"(?:{_MONTHS}|X+)\s+(?:DE\s+)?(\d{{4}})", re.IGNORECASE)
_PRODIST_ANNEX_RE = re.compile(
    r"ANEXO\s+([IVXL]+)\s+DA\s+RESOLU[ÇC][ÃA]O NORMATIVA(?: ANEEL)? N[º°O]\s*([\d.]+|X+),?\s+DE\s+"
    r"(?:\d{1,2}|X+)[º°]?\s+DE\s+\w+\s+(?:DE\s+)?(\d{4})", re.IGNORECASE)
_PRODIST_MODULE_RE = re.compile(r"PRODIST\s+M[ÓO]DULO\s+(\d+)", re.IGNORECASE)
_DOU_RE = re.compile(r"Publicado em:\s*(\d{2}/\d{2}/\d{4})\s*\|\s*Edi[çc][ãa]o:\s*(\d+)")
_COMPILED_RE = re.compile(r"Leis\.org/aneel.*?Gerado em:\s*(\d{2}/\d{2}/\d{4})")
def latest_amendment(text: str) -> str | None:
    """Newest amending act cited by a note (dated or not), e.g. 'REN 1.147/2025'."""
    key = _latest_act(text)
    if key is None:
        return None
    year, number = key
    digits = str(number)
    label = f"{digits[:-3]}.{digits[-3:]}" if len(digits) >= 4 else digits
    return f"REN {label}/{year}"


def parse_metadata(path: Path, raw_pages: list[str]) -> DocMeta:
    source = parse_source(path)
    head = "\n".join(raw_pages[:2])
    full = "\n".join(raw_pages)
    nulos: dict = {}
    module = _PRODIST_MODULE_RE.search(head)
    if module:
        familia, modulo = "PRODIST", module.group(1)
        annex = _PRODIST_ANNEX_RE.search(head)
        tipo_ato = "Resolução Normativa" if annex else None
        numero = annex.group(2) if annex and "X" not in annex.group(2).upper() else None
        ano = int(annex.group(3)) if annex else None
        anexo_de = f"Anexo {annex.group(1)}" if annex else None
        if annex and numero is None:
            nulos["numero"] = f"cabeçalho com placeholder: {annex.group(0)[:80]!r}"
        if source.version is not None:
            versao, versao_fonte = str(source.version), "sufixo do nome do arquivo (_v%d); o PDF não imprime a revisão" % source.version
        else:
            versao, versao_fonte = None, "não informada no PDF nem no nome do arquivo"
            nulos["versao"] = versao_fonte
    else:
        familia, modulo, anexo_de = "REN", None, None
        title = _REN_TITLE_RE.search(head)
        tipo_ato = "Resolução Normativa" if title else None
        numero = title.group(1) if title and "X" not in title.group(1).upper() else None
        ano = int(title.group(3)) if title else None
        if not title:
            nulos.update(tipo_ato="epígrafe não encontrada", numero="epígrafe não encontrada",
                         ano="epígrafe não encontrada")
        dou, compiled = _DOU_RE.search(head), _COMPILED_RE.search(full)
        if compiled:
            versao = f"compilação Leis.org/aneel gerada em {compiled.group(1)}"
            versao_fonte = "rodapé 'Leis.org/aneel … Gerado em' do PDF"
        elif dou:
            versao = f"DOU de {dou.group(1)}, edição {dou.group(2)}"
            versao_fonte = "cabeçalho 'Publicado em … Edição' do DOU"
        else:
            versao, versao_fonte = None, "sem data de publicação ou compilação no PDF"
            nulos["versao"] = versao_fonte
    return DocMeta(
        doc_id=source.doc_id, arquivo_fonte=path.name, familia=familia, tipo_ato=tipo_ato,
        numero=numero, ano=ano, modulo=modulo, versao=versao, versao_fonte=versao_fonte,
        ultima_alteracao=latest_amendment(full), anexo_de=anexo_de, nulos=nulos,
    )


# ─────────────────────────────── loading ───────────────────────────────

def build_source(path: Path, raw_pages: list[str], layout_pages: list[str],
                 page_numbers: list[int] | None = None) -> SourceText:
    """``page_numbers``: physical numbers of the given pages when they are a subset of the PDF
    (test fixtures); default 1..N."""
    meta = parse_metadata(path, raw_pages)
    page_numbers = page_numbers or list(range(1, len(raw_pages) + 1))
    cleaned = clean_page_list(raw_pages)
    cleaned_layout = clean_page_list(layout_pages) if len(layout_pages) == len(raw_pages) else layout_pages
    pages = []
    for i, raw in enumerate(raw_pages):
        pages.append(Page(
            number=page_numbers[i],
            raw_chars=len(re.sub(r"\s", "", raw)),
            text=normalize_page(cleaned[i]),
            layout=normalize_layout_page(cleaned_layout[i]) if i < len(cleaned_layout) else "",
            fffd=raw.count("\ufffd"),
        ))
    kept = [p for p in pages if not p.sem_texto and p.text]
    texts = [_drop_lone_labels(p.text) for p in kept]
    for i in range(len(texts) - 1):  # lone label at a page bottom, repeated at the next page top
        last = texts[i].rsplit("\n", 1)
        m = _LONE_ART_LABEL_RE.match(last[-1].strip())
        if m and texts[i + 1].startswith(re.sub(r"\s+", " ", m.group(1))):
            texts[i] = last[0] if len(last) > 1 else ""
    parts, starts, numbers, offset = [], [], [], 0
    for page, text in zip(kept, texts):
        if not text:
            continue
        if parts:
            if re.search(r"\w-$", parts[-1]) and re.match(r"\w", text) and not re.match(_CLITICS + r"\b", text):
                parts[-1] = parts[-1][:-1]  # word hyphenated across pages
                offset -= 1
            elif not (re.search(r"\w-$", parts[-1]) and re.match(r"\w", text)):
                parts.append("\n")
                offset += 1
        starts.append(offset)
        numbers.append(page.number)
        parts.append(text)
        offset += len(text)
    return SourceText(meta=meta, pages=pages, flow="".join(parts), page_starts=starts, page_numbers=numbers)


def load_source(path: Path, pdftotext: str = "pdftotext") -> SourceText:
    return build_source(path, pdf_pages(path, pdftotext), pdf_pages(path, pdftotext, layout=True))


# ─────────────────────────────── tokens ───────────────────────────────

@lru_cache(maxsize=1)
def _tokenizer():
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=True)
    tok.model_max_length = 10 ** 9  # count beyond 512 without warnings; the real limit is checked by C7
    return tok


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_tokenizer()(text, add_special_tokens=True, truncation=False)["input_ids"])
