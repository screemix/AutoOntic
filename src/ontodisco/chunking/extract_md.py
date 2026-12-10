"""Cleaned Markdown (acervo ``rag/docs``) → ``SourceText`` for the structural chunker.

The Markdown files were produced from the ANEEL PDFs by another tool, which
already removed page headers/footers, tables of contents and struck-through
(superseded) wording, and which rebuilt the section hierarchy as ``#``
headings. They carry a YAML front matter with the document metadata. So:

* metadata come from the front matter, never guessed from the text;
* there are no pages: ``page_at`` returns None and the reason is recorded
  in ``DocMeta.nulos``;
* ``#`` headings are kept as positions in the flow (``SourceText.md_headings``)
  so the PRODIST/PRORET parser can use them as structure;
* pipe tables are kept verbatim (``tables.find_md_tables`` reads them);
* list bullets, emphasis and Markdown escapes are removed from the prose.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from src.ontodisco.chunking.extract import (
    _COMPILED_RE,
    _DOU_RE,
    DocMeta,
    Page,
    SourceText,
    latest_amendment,
)

FAMILIAS_MD = {"REN": "REN", "PRODIST": "PRODIST", "PRORET": "PRORET"}
_SEM_PAGINA = "fonte .md sem paginação (o acervo convertido não preserva as páginas do PDF)"
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*[-*+]\s+(?=\S)")
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>])")
_EMPHASIS = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_INSTRUMENTO = re.compile(r"(Resolu[çc][ãa]o Normativa|Resolu[çc][ãa]o Homologat[óo]ria|Resolu[çc][ãa]o)"
                          r"(?:\s+ANEEL)?\s*n[º°o]\s*([\d.]+)\s*/\s*(\d{4})", re.IGNORECASE)


def split_front_matter(text: str) -> tuple[dict, str]:
    text = text.lstrip("﻿")
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta = yaml.safe_load(text[3:end]) or {}
    body = text[end + 4:]
    return meta, body.lstrip("\n")


def _clean_line(line: str) -> str:
    if line.lstrip().startswith("|"):
        return line.strip()                      # table row: kept verbatim (escaped pipes included)
    line = _BULLET.sub("", line)
    line = _EMPHASIS.sub(lambda m: m.group(1) or m.group(2), line)
    line = _ESCAPE.sub(r"\1", line)
    line = re.sub(r"^\$\$\s*(.*?)\s*\$\$$", r"\1", line.strip())  # display formula on its own line
    return re.sub(r"[ \t ]+", " ", line).strip()


def build_md_flow(body: str) -> tuple[str, list[tuple[int, int, int]]]:
    """Markdown body → flow with one line per paragraph, and the ``#`` headings' spans."""
    parts: list[str] = []
    headings: list[tuple[int, int, int]] = []
    offset = 0
    for raw in body.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        h = _HEADING.match(raw)
        line = _clean_line(h.group(2) if h else raw)
        if not line:
            continue
        if parts:
            offset += 1                          # the "\n" that joins this line to the previous one
        if h:
            headings.append((offset, offset + len(line), len(h.group(1))))
        parts.append(line)
        offset += len(line)
    return "\n".join(parts), headings


def _year(value) -> int | None:
    m = re.match(r"(\d{4})", str(value or ""))
    return int(m.group(1)) if m else None


def parse_md_metadata(path: Path, fm: dict, flow: str) -> DocMeta:
    nulos: dict = {"pagina_inicio": _SEM_PAGINA, "pagina_fim": _SEM_PAGINA}
    norma = str(fm.get("norma") or "").upper()
    familia = FAMILIAS_MD.get(norma)
    if familia is None:
        raise ValueError(f"{path.name}: front matter sem 'norma' reconhecida (REN, PRODIST ou PRORET): {norma!r}")
    doc_id = str(fm.get("doc_id") or path.stem)
    arquivo = str(fm.get("arquivo_original") or path.name)
    if familia == "REN":
        numero = str(fm["numero"]) if fm.get("numero") else None
        ano = _year(fm.get("data"))
        tipo_ato = "Resolução Normativa"
        modulo = None
        compiled, dou = _COMPILED_RE.search(flow), _DOU_RE.search(flow[:3000])
        if compiled:
            versao, versao_fonte = (f"compilação Leis.org/aneel gerada em {compiled.group(1)}",
                                    "rodapé 'Leis.org/aneel … Gerado em' preservado no .md")
        elif dou:
            versao, versao_fonte = f"DOU de {dou.group(1)}, edição {dou.group(2)}", "cabeçalho do DOU preservado no .md"
        elif "Texto Compilado" in flow[:5000]:
            versao, versao_fonte = (f"texto compilado do acervo .md ({fm.get('fonte') or 'fonte não informada'})",
                                    "marcação 'Texto Compilado' e campo 'fonte' do front matter")
        else:
            versao, versao_fonte = None, "o .md não informa data de publicação nem de compilação"
            nulos["versao"] = versao_fonte
        if numero is None:
            nulos["numero"] = "front matter sem 'numero'"
        if ano is None:
            nulos["ano"] = "front matter sem 'data'"
    else:
        # PRODIST / PRORET: the act fields name the resolution that approved this revision
        inst = _INSTRUMENTO.search(str(fm.get("instrumento_aprovacao") or ""))
        if inst:
            kind = inst.group(1)
            tipo_ato = "Resolução Normativa" if "normativa" in kind.lower() else kind
            numero, ano = inst.group(2), int(inst.group(3))
        else:
            tipo_ato = numero = ano = None
            reason = (f"instrumento de aprovação não identificável no front matter: "
                      f"{fm.get('instrumento_aprovacao')!r}")
            nulos.update(tipo_ato=reason, numero=reason, ano=reason)
        modulo = str(fm.get("submodulo") if familia == "PRORET" else fm.get("modulo") or "") or None
        rev = fm.get("revisao")
        versao = str(rev) if rev not in (None, "") else None
        versao_fonte = "front matter: revisao" if versao else "front matter sem 'revisao'"
        ret = re.search(r"-ret(\d+)", doc_id)
        if versao and ret:
            # "PRODIST_M03_r00-ret1_…": a rectified edition of the same revision (same 'revisao' value)
            versao += f", retificação {ret.group(1)}"
            versao_fonte += " + sufixo '-retN' do doc_id"
        if versao is None:
            nulos["versao"] = versao_fonte
        if modulo is None:
            nulos["modulo"] = "front matter sem módulo/submódulo"
    meta = DocMeta(doc_id=doc_id, arquivo_fonte=arquivo, familia=familia, tipo_ato=tipo_ato, numero=numero, ano=ano,
                   modulo=modulo, versao=versao, versao_fonte=versao_fonte, ultima_alteracao=latest_amendment(flow),
                   nulos=nulos)
    meta.extra = {k: fm.get(k) for k in ("data", "status", "ultima_revisao_no_acervo", "vigencia_confirmada",
                                         "instrumento_aprovacao", "titulo") if k in fm}
    return meta


def build_md_source(path: Path, text: str) -> SourceText:
    fm, body = split_front_matter(text)
    flow, headings = build_md_flow(body)
    meta = parse_md_metadata(path, fm, flow)
    page = Page(number=1, raw_chars=len(re.sub(r"\s", "", flow)), text=flow, layout=flow, fffd=flow.count(chr(0xFFFD)))
    return SourceText(meta=meta, pages=[page], flow=flow, page_starts=[0], page_numbers=[1], fonte="md",
                      md_headings=headings)


def load_md_source(path: Path) -> SourceText:
    return build_md_source(path, path.read_text(encoding="utf-8"))


def read_front_matter(path: Path) -> dict:
    return split_front_matter(path.read_text(encoding="utf-8"))[0]
