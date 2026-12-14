"""Hierarchy of a regulation as a tree of nodes over the cleaned flow.

REN: TÍTULO > CAPÍTULO > Seção > Subseção (headings) and Art. > § / Parágrafo
único > inciso > alínea (devices). Text quoted by amending acts ("Art. 659-A
…" (NR)) is NOT parsed as the act's own devices: it becomes a ``citado`` leaf
of the article that quotes it.

PRODIST: Seção N.x > subtitle (headings), ANEXO N.X (heading) and numbered
items (26. > 26.5. > 26.5.1.) as devices.

Validity: a device whose own text carries "(Revogado…)" is ``revogado``; an
earlier sibling with the same label as a later one is ``redacao_alterada``
(the compiled REN 1.000 keeps the superseded wording right before the new one).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ontodisco.chunking.extract import SourceText
from src.ontodisco.chunking.tables import TableRegion

_REF_WORDS = frozenset({
    "o", "a", "os", "as", "no", "na", "nos", "nas", "do", "da", "dos", "das", "ao", "aos", "pelo", "pela",
    "pelos", "pelas", "conforme", "com", "em", "de", "seu", "sua", "nº", "inciso", "incisos", "alínea",
    "caput", "anexo", "módulo", "seção", "capítulo", "título", "item", "itens", "art.", "arts.", "tabela",
    "parte", "e", "ou", "termos", "vide", "este", "esta", "desse", "dessa",
})
_ROMAN = re.compile(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_REVOKED = re.compile(r"\((?:Revogad[oa]|revogad[oa])\b")
_NOTE_ACT = re.compile(r"\(Reda[çc][ãa]o dada\s+pel[ao]\s+(?:Resolu[çc][ãa]o Normativa|REN)(?:\s+ANEEL)?\s*"
                       r"(?:n[º°o]\s*)?([\d.]+)(?:\s*/\s*(\d{4})|,\s*de\s*\d{2}\.\d{2}\.(\d{4}))?")


def roman_value(s: str) -> int:
    total, prev = 0, 0
    for ch in reversed(s):
        v = _ROMAN_VALUES[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


def act_label(number: str, year: str | None) -> str:
    digits = number.replace(".", "")
    if len(digits) >= 4 and digits.isdigit():
        number = f"{digits[:-3]}.{digits[-3:]}"
    return f"REN {number}/{year}" if year else f"REN {number}"


@dataclass
class Node:
    kind: str                      # artigo paragrafo inciso alinea item citado tabela parte bloco heading
    label: str                     # path component: "Art. 42", "§ 2º", "inciso III", "item 26.5", "Tabela 8"
    start: int
    level: int
    head_end: int = -1             # end of the node's own text (first child / next marker)
    end: int = -1                  # end of the subtree
    children: list["Node"] = field(default_factory=list)
    parent: "Node | None" = None
    status: str = "vigente"
    hierarquia: list[str] = field(default_factory=list)  # heading texts in force at this node
    seq: tuple = ()                # ordering key used for sequence validation
    meta: dict = field(default_factory=dict)

    def path(self) -> list["Node"]:
        nodes, n = [], self
        while n is not None and n.kind != "raiz":
            nodes.append(n)
            n = n.parent
        return list(reversed(nodes))

    def unit(self) -> "Node":
        return self.path()[0]


@dataclass
class Heading:
    level: int
    text: str                      # exact (whitespace-normalized) heading text
    short: str | None              # breadcrumb label ("Cap. III"); None = only in hierarquia
    start: int
    end: int


@dataclass
class Parsed:
    src: SourceText
    root: Node
    headings: list[Heading]
    tables: list[TableRegion]
    quotes: list[tuple[int, int]]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _prev_word(text: str, pos: int) -> str:
    before = text[max(0, pos - 40):pos].rstrip()
    if not before:
        return ""
    return before.split()[-1].lower().strip("(\"“,")


def _prev_char(text: str, pos: int) -> str:
    before = text[max(0, pos - 5):pos].rstrip(" ")
    return before[-1] if before else "\n"


def _opens_clause(text: str, pos: int) -> bool:
    """True when a list marker at ``pos`` follows a clause boundary (":", ";", ".", ")", "; e", newline)."""
    before = text[max(0, pos - 12):pos]
    stripped = before.rstrip(" ")
    if not stripped or stripped.endswith("\n"):
        return True
    if stripped[-1] in ":;.)\"”…":
        return True
    return re.search(r"[;:,.]\s*(?:e|ou)$", stripped) is not None


def _in_spans(pos: int, spans) -> bool:
    return any(a <= pos < b for a, b in spans)


# ─────────────────────────────── quotes (REN) ───────────────────────────────

_QUOTE_START = re.compile(
    r"(?:(?<=\s)|^)[\"“]\s*(?=Art\.\s*\d|§\s*\d|\d{1,3}(?:\.\d{1,3})*(?:-[A-Z])?\.?\s*(?:…|[A-ZÀ-Ý])|"
    r"[IVXLC]{1,6}\s*[-–]|[a-z]\)\s|Se[çc][ãa]o\s|CAP[ÍI]TULO|ANEXO|Par[áa]grafo único)", re.M)
_QUOTE_END = re.compile(r"[\"”]\s*\(NR\)|[\"”](?=\s+(?:Art\.\s*\d|Se[çc][ãa]o\s+[IVXLC]|CAP[ÍI]TULO|T[ÍI]TULO|"
                        r"ANEXO\b|[\"“]\s*Art\.)|\s*$)")


def find_quotes(flow: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    while True:
        m = _QUOTE_START.search(flow, pos)
        if not m:
            return spans
        e = _QUOTE_END.search(flow, m.end())
        end = e.end() if e else len(flow)
        nxt = re.search(r"\nArt\.\s*\d", flow[m.end():end])
        if e is None and nxt:
            end = m.end() + nxt.start()
        spans.append((m.start(), end))
        pos = end


# ─────────────────────────────── REN markers ───────────────────────────────

_HEADINGS_REN = [
    (1, re.compile(r"T[ÍI]TULO\s+([IVXLC]+)\b"), "Título"),
    (2, re.compile(r"CAP[ÍI]TULO\s+([IVXLC]+)\b"), "Cap."),
    (3, re.compile(r"Se[çc][ãa]o\s+([IVXLC]+)\b"), "Seção"),
    (4, re.compile(r"Subse[çc][ãa]o\s+([IVXLC]+)\b"), "Subseção"),
    (1, re.compile(r"ANEXO(?:\s+([IVXLC]+))?\b"), "Anexo"),
]
_REN_MARKER = re.compile(
    r"(?P<art>Art(?:\.\s*|\s+(?=\d{1,4}\s*[º°o]?\s*\.\s+[A-ZÀ-Ý]))(?P<artn>\d{1,4})\s*(?P<arto>[º°o](?![a-zà-ú]))?(?:\s*-\s*(?P<arts>[A-Z]{1,2})\b)?\.?)"
    r"|(?P<par>§\s*(?P<parn>\d{1,3})\s*[º°o]?(?![\d§]))"
    r"|(?P<pu>Par[áa]grafo [úu]nico\.?)"
    r"|(?P<inc>(?<![\w./])(?P<incn>[IVXLC]{1,7})(?:\s*-\s*(?P<incs>[A-Z]{1,2})(?=\s*[-–]\s|:\s))?\s*(?P<incsep>(?(incs)[-–:]|[-–]))\s*(?=\S))"
    r"|(?P<ali>(?<![\w./])(?P<alin>[a-z])\)\s)"
    r"|(?P<head>T[ÍI]TULO\s+[IVXLC]+\b|CAP[ÍI]TULO\s+[IVXLC]+\b|Se[çc][ãa]o\s+[IVXLC]+\b|Subse[çc][ãa]o\s+[IVXLC]+\b"
    r"|ANEXO(?:\s+[IVXLC]+)?\b)"
)


def _upper_run_end(rest: str) -> int | None:
    """End of the leading run of words without lower-case letters (a title in capitals)."""
    words = list(re.finditer(r"\S+", rest))
    taken = []
    for w in words:
        if re.search(r"[a-zà-ÿ]", w.group()):
            break
        taken.append(w)
    # a lone capital article before the content ("… ELÉTRICA A (nome da …") belongs to the content
    while taken and len(taken) < len(words) and re.fullmatch(r"[AO]S?", taken[-1].group()):
        taken.pop()
    if len(taken) < 2:
        return None
    return taken[-1].end()


def _heading_title(flow: str, start: int, label_end: int, stops: re.Pattern) -> int:
    """End offset of a heading: label plus its title (same line, or the next line if the label is alone)."""
    line_end = flow.find("\n", label_end)
    line_end = len(flow) if line_end < 0 else line_end
    rest = flow[label_end:line_end]
    stop = stops.search(rest)
    if stop:
        return label_end + stop.start()
    if len(rest) > 150:
        # "ANEXO I CONTRATO DE ADESÃO - GRUPO B … ENERGIA ELÉTRICA A (nome da DISTRIBUIDORA), CNPJ …":
        # the title is the run of upper-case words; the rest of the line is content
        title_end = _upper_run_end(rest)
        if title_end:
            return label_end + title_end
    if rest.strip(" –-"):
        # "Seção VII Da Arrecadação … de Sistemas de Monitoramento\nPara Segurança e Preservação de
        # Logradouros Públicos (Redação dada …)": an unpunctuated title wrapped onto the next line
        nxt_end = flow.find("\n", line_end + 1)
        nxt_end = len(flow) if nxt_end < 0 else nxt_end
        nxt = flow[line_end + 1:nxt_end]
        if (re.search(r"[A-Za-zÀ-ÿ]$", rest) and re.match(r"[A-ZÀ-Ý][a-zà-ÿ]+\s", nxt) and len(nxt) <= 200
                and not stops.search(nxt)
                and not re.match(r"(?:Art\.?\s*\d|Par[áa]grafo|§|CAP[ÍI]TULO|Se[çc][ãa]o|Subse[çc][ãa]o|T[ÍI]TULO|"
                                 r"ANEXO)", nxt)
                and not re.search(r"[.:;]$", nxt.split(" (")[0])):
            return nxt_end
        return line_end
    nxt_end = flow.find("\n", line_end + 1)
    nxt_end = len(flow) if nxt_end < 0 else nxt_end
    nxt = flow[line_end + 1:nxt_end]
    stop = stops.search(nxt)
    if stop:
        return line_end + 1 + stop.start()
    # "Seção III\nDas Informações…": the title is on the next line; a signature
    # in capitals ("ANEXO\nSANDOVAL DE …") is not a title.
    if nxt and re.match(r"\s*(?:D[aeo]s?\s|[A-ZÀ-Ý][a-zà-ÿ])", nxt) and len(nxt) <= 200:
        return nxt_end
    return line_end


_REN_TITLE_STOPS = re.compile(r"(?<=\S)\s+(?=Art\.?\s*\d|CAP[ÍI]TULO\s+[IVXLC]|Se[çc][ãa]o\s+[IVXLC]|"
                              r"Subse[çc][ãa]o\s+[IVXLC]|T[ÍI]TULO\s+[IVXLC])")


_UNQUOTED_ART = re.compile(r"(?<![\"“])\bArt\.?\s*(\d{1,4})\s*[º°o]?\.?\s+(?=[A-ZÀ-Ý])")
_HEADING_LINE_BEFORE = re.compile(r"(?:^|(?<=[.\n]))\s*(?:Se[çc][ãa]o|CAP[ÍI]TULO|T[ÍI]TULO)\s+[IVXLC]+\s[^\n\"“]*$")


def _close_runaway_quotes(flow: str) -> list[tuple[int, int]]:
    """A quote the source never closes ('"171 … 172. …' in REN 1.137, Art. 5º) runs until a later
    '(NR)' and swallows the next articles. Cut it before an unquoted article numbered host + 1
    (and before the heading line just before it), then keep scanning from the cut."""
    out, pos = [], 0
    while True:
        spans = find_quotes(flow[pos:])
        if not spans:
            return out
        a, b = spans[0][0] + pos, spans[0][1] + pos
        host = None
        for m in re.finditer(r"\bArt\.?\s*(\d{1,4})", flow[max(0, a - 4000):a]):
            host = int(m.group(1))
        cut = b
        if host is not None:
            for m in _UNQUOTED_ART.finditer(flow, a, b):
                if int(m.group(1)) == host + 1 and flow[max(a, m.start() - 2):m.start()].strip() not in ("\"", "“"):
                    cut = m.start()
                    h = _HEADING_LINE_BEFORE.search(flow, a, cut)
                    if h:
                        cut = h.start() + (len(h.group(0)) - len(h.group(0).lstrip()))
                    break
        out.append((a, cut))
        pos = cut if cut > a else b


def parse_ren(src: SourceText, tables: list[TableRegion]) -> Parsed:
    flow = src.flow
    quotes = _close_runaway_quotes(flow)
    table_spans = [(t.start, t.end) for t in tables]
    skip = quotes + table_spans
    markers: list[dict] = []
    last_art: tuple | None = None
    last_par: int | None = None
    pu_seen = 0
    inc_last: int | None = None
    ali_last: int | None = None
    heading_seen = False
    for m in _REN_MARKER.finditer(flow):
        pos = m.start()
        if _in_spans(pos, skip):
            continue
        prev_word = _prev_word(flow, pos)
        if m.group("head"):
            label = m.group("head")
            at_line_start = pos == 0 or flow[pos - 1] == "\n" or _prev_char(flow, pos) in ".:;)\"”"
            if not at_line_start or prev_word in _REF_WORDS:
                continue
            after = flow[m.end():m.end() + 3]
            if label.startswith(("Se", "Sub")) and not re.match(r"\s*(?:[–-]\s*)?[A-ZÀ-Ý]", flow[m.end():m.end() + 4]):
                continue
            for level, rx, short in _HEADINGS_REN:
                hm = rx.match(label)
                if hm:
                    break
            end = _heading_title(flow, pos, m.end(), _REN_TITLE_STOPS)
            num = hm.group(1) if hm.lastindex else None
            markers.append({"kind": "heading", "start": pos, "end": end, "level": level,
                            "short": f"{short} {num}" if num else short, "text": _norm(flow[pos:end])})
            heading_seen = True
            if short in ("Anexo",):
                last_art = None
            continue
        if m.group("art"):
            at_boundary = (pos == 0 or _prev_char(flow, pos) in ".:;)\"”\n" or flow[pos - 1] == "\n"
                           or heading_seen)
            # "... de 2021 Art. 14. As distribuidoras" (DOU print, no punctuation): accepted only as
            # the next article in sequence followed by ". Uppercase".
            next_in_seq = (last_art is not None and int(m.group("artn")) == last_art[0] + 1 and not m.group("arts")
                           and re.match(r"\s*[A-ZÀ-Ý]", flow[m.end():m.end() + 3])
                           and (m.group(0).endswith(".") or m.group("arto")))
            if (prev_word in _REF_WORDS and not (heading_seen and flow[pos - 1] == "\n")) or not (at_boundary or
                                                                                               next_in_seq):
                continue
            if re.match(r"\s*(?:da|do|desta|deste)\s+(?:Lei|Decreto|Resolu)", flow[m.end():m.end() + 30]):
                continue
            n = int(m.group("artn"))
            suffix = m.group("arts") or ""
            key = (n, suffix)
            if last_art is not None and key < last_art:
                continue  # numbering goes backwards: a citation, not a new article
            ordinal = "º" if m.group("arto") and n < 10 else ""
            label = f"Art. {n}{ordinal}" + (f"-{suffix}" if suffix else "")
            markers.append({"kind": "artigo", "start": pos, "label_end": m.end(), "level": 1, "label": label})
            last_art, last_par, pu_seen, inc_last, ali_last = key, None, 0, None, None
            heading_seen = False
            continue
        heading_seen = False
        if last_art is None:
            continue
        if m.group("par") or m.group("pu"):
            # "... não enquadradas no inciso I do § 1º § 2º Durante ...": the source lost the line break
            # after a citation that ends in a § label; the next § in sequence followed by an upper-case
            # word opens a clause there
            after_par_ref = (m.group("par") and last_par is not None and int(m.group("parn")) == last_par + 1
                             and re.search(r"§\s*\d{1,3}\s*[º°o]?\s+$", flow[max(0, pos - 12):pos])
                             and re.match(r"\s*[A-ZÀ-Ý][a-zà-ÿ]", flow[m.end():m.end() + 4]))
            if not after_par_ref and (prev_word in _REF_WORDS and prev_word not in ("e",)
                                      or not _opens_clause(flow, pos)):
                continue
            if m.group("par"):
                n = int(m.group("parn"))
                if last_par is not None and not (last_par <= n <= last_par + 3):
                    continue
                if last_par is None and n > 3:
                    continue
                label, last_par = f"§ {n}º" if n < 10 else f"§ {n}", n
            else:
                if pu_seen >= 2:
                    continue
                label, pu_seen = "Parágrafo único", pu_seen + 1
            markers.append({"kind": "paragrafo", "start": pos, "label_end": m.end(), "level": 2, "label": label})
            inc_last, ali_last = None, None
            continue
        if m.group("inc"):
            roman = m.group("incn")
            if not _ROMAN.match(roman) or prev_word in _REF_WORDS - {"e", "ou"} or not _opens_clause(flow, pos):
                continue
            v = roman_value(roman)
            suffix = m.group("incs")  # "I-A - autoconsumo remoto": inciso I-A, inserted after I
            if m.group("incsep") == ":" and not (pos == 0 or flow[pos - 1] == "\n"):
                continue  # "II-A: até …" only at a line start (never "inciso I: a")
            if suffix:
                if inc_last is None or v not in (inc_last, inc_last + 1):
                    continue
            else:
                if inc_last is None and v != 1:
                    continue
                if inc_last is not None and not (inc_last <= v <= inc_last + 3) and v != 1:
                    continue
                if inc_last is not None and v == 1 and inc_last != 1:
                    continue
            inc_last, ali_last = v, None
            markers.append({"kind": "inciso", "start": pos, "label_end": m.end(), "level": 3,
                            "label": f"inciso {roman}" + (f"-{suffix}" if suffix else "")})
            continue
        if m.group("ali"):
            letter = m.group("alin")
            if not _opens_clause(flow, pos):
                continue
            v = ord(letter) - 96
            if ali_last is None and v != 1:
                continue
            if ali_last is not None and not (ali_last <= v <= ali_last + 3):
                continue
            ali_last = v
            markers.append({"kind": "alinea", "start": pos, "label_end": m.end(), "level": 4,
                            "label": f"alínea {letter}"})
    for t in tables:
        markers.append({"kind": "tabela", "start": t.start, "end": t.end, "level": 9, "label": f"Tabela {t.number}",
                        "table": t, "in_quote": _in_spans(t.start, quotes)})
    # quoted text is cut around the tables it contains (tables become chunks of their own)
    pieces = []
    for a, b in quotes:
        cur = a
        for t in sorted((t for t in tables if a <= t.start < b), key=lambda t: t.start):
            if flow[cur:t.start].strip():
                pieces.append((cur, t.start))
            cur = max(cur, t.end)
        if flow[cur:b].strip():
            pieces.append((cur, b))
    for a, b in pieces:
        markers.append({"kind": "citado", "start": a, "end": b, "level": 9, "label": "citado"})
    markers += _ren_signature(flow, markers)
    # Leis.org compilation trailer: list of acts that amend the resolution; not part of any annex
    trailer = _LEIS_TRAILER.search(flow)
    if trailer:
        markers = [m for m in markers if m["start"] < trailer.start()]
        markers.append({"kind": "parte", "start": trailer.start(), "end": len(flow), "level": 0,
                        "label": TRAILER_LABEL, "reset": True})
    return _build(src, markers, tables, pieces, family="REN")


TRAILER_LABEL = "Atos que alteram esta Resolução (lista Leis.org)"
_LEIS_TRAILER = re.compile(r"(?m)^Atos que alteram, regulamentam ou revogam est[ae] Resolu[çc][ãa]o Normativa:")
_SIGNATURE = re.compile(r"(?m)^(?!ANEXO|CAP[ÍI]TULO|T[ÍI]TULO)[A-ZÀ-Ý][A-ZÀ-Ý]+(?: [A-ZÀ-Ý]+){1,6}$")


def _ren_signature(flow: str, markers: list[dict]) -> list[dict]:
    last_art = max((m["start"] for m in markers if m["kind"] == "artigo"), default=0)
    found = [m for m in _SIGNATURE.finditer(flow) if m.start() > last_art]
    return [{"kind": "parte", "start": m.start(), "end": m.end(), "level": 0, "label": "Assinatura"} for m in found[-1:]]


# ─────────────────────────────── PRODIST markers ───────────────────────────────

_ITEM = re.compile(r"(?m)^(\d{1,3}(?:\.\d{1,3}){0,3})\.\s+(?=\S)")
_INLINE_ITEM = re.compile(r"(?<=[.;:] )(\d{1,3})\.\s+(?=[A-ZÀ-Ý](?:[a-zà-ÿ]|\s))")
_SECAO = re.compile(r"(?m)^Se[çc][ãa]o\s+(\d+)\.(\d+)\b")
_ANEXO_P = re.compile(r"(?m)^ANEXO\s+(\d+\.[A-Z])\b")


def _is_subtitle(line: str) -> bool:
    s = line.strip()
    return (2 <= len(s) <= 150 and re.match(r"[A-ZÀ-Ý][a-zà-ÿ]", s) is not None and not re.search(r"[.;:,]$", s)
            and "=" not in s and not re.match(r"\d", s) and not re.match(r"(?:Tabela|Equa[çc][ãa]o|Figura)\s+\d", s))


def parse_prodist(src: SourceText, tables: list[TableRegion]) -> Parsed:
    flow = src.flow
    modulo = src.meta.modulo
    skip = [(t.start, t.end) for t in tables]
    markers: list[dict] = []
    for m in _SECAO.finditer(flow):
        if modulo and m.group(1) != modulo or _in_spans(m.start(), skip):
            continue
        end = flow.find("\n", m.start())
        end = len(flow) if end < 0 else end
        if ":" in flow[m.start():end] or end - m.start() > 90:
            continue  # "Seção 8.1 – Qualidade do produto: define…" is a table-of-contents entry
        markers.append({"kind": "heading", "start": m.start(), "end": end, "level": 1,
                        "short": f"Seção {m.group(1)}.{m.group(2)}", "text": _norm(flow[m.start():end])})
    for m in _ANEXO_P.finditer(flow):
        if _in_spans(m.start(), skip):
            continue
        end = flow.find("\n", m.start())
        end = len(flow) if end < 0 else end
        while True:  # absorb the module header lines printed under the annex title
            nxt = flow.find("\n", end + 1)
            nxt = len(flow) if nxt < 0 else nxt
            line = flow[end + 1:nxt]
            if line and not re.search(r"[a-zà-ÿ]", line) and not CAPTION.match(line) and len(line) < 200:
                end = nxt
            else:
                break
        markers.append({"kind": "heading", "start": m.start(), "end": end, "level": 1,
                        "short": f"Anexo {m.group(1)}", "text": _norm(flow[m.start():end])})
    # numbered items, validated by sequence
    last_top: int | None = None
    last_path: list[int] = []
    last_pos = -1
    heading_starts = sorted(x["start"] for x in markers if x["kind"] == "heading")
    # "… Anexo 8.A. 25. A tensão …": an item printed inline after a sentence end, accepted only
    # as the next top-level number (checked below)
    candidates = sorted([(m, False) for m in _ITEM.finditer(flow)] + [(m, True) for m in _INLINE_ITEM.finditer(flow)],
                        key=lambda x: x[0].start())
    for m, inline in candidates:
        if _in_spans(m.start(), skip):
            continue
        parts = [int(x) for x in m.group(1).split(".")]
        top = parts[0]
        if inline and (last_top is None or top != last_top + 1):
            continue
        crossed_heading = any(last_pos < s < m.start() for s in heading_starts)
        if len(parts) == 1:
            ok = (last_top is None or last_top <= top <= last_top + 5 or (crossed_heading and top == 1))
            if not ok:
                continue
            last_top, last_path = top, parts
        else:
            k = len(parts)
            if last_top != top or last_path[:k - 1] != parts[:-1]:
                continue
            if len(last_path) >= k:
                if not (last_path[k - 1] <= parts[-1] <= last_path[k - 1] + 5):
                    continue
            elif parts[-1] > 5:
                continue
            last_path = parts
        last_pos = m.start()
        markers.append({"kind": "item", "start": m.start(), "label_end": m.end(), "level": len(parts),
                        "label": f"item {m.group(1)}"})
    # subtitles: a short unnumbered line right before an item
    item_starts = {x["start"] for x in markers if x["kind"] == "item"}
    heading_spans = [(x["start"], x["end"]) for x in markers if x["kind"] == "heading"]
    pos = 0
    for line in flow.split("\n"):
        line_start, pos = pos, pos + len(line) + 1
        if pos in item_starts and _is_subtitle(line) and not _in_spans(line_start, skip + heading_spans):
            markers.append({"kind": "heading", "start": line_start, "end": line_start + len(line), "level": 2,
                            "short": None, "text": _norm(line)})
    for t in tables:
        markers.append({"kind": "tabela", "start": t.start, "end": t.end, "level": 9, "label": f"Tabela {t.number}",
                        "table": t})
    return _build(src, markers, tables, [], family="PRODIST")


# ──────────────────────── PRODIST (2009-2020) / PRORET from Markdown ────────────────────────
#
# The acervo .md has the section hierarchy as "#" headings (SourceText.md_headings): "SEÇÃO 8.1",
# "2 TENSÃO EM REGIME PERMANENTE", "2.5.1 Indicadores individuais", "ANEXO …" and unnumbered
# subtitles. Devices are the numbered lines that are not headings:
#   PRODIST: "2.5.1.3 Texto" (with or without the final dot), nested under the numbered headings;
#   PRORET:  "10. Texto", numbered continuously through the submodule (the headings have their own numbers).
# Below an item: alíneas "a)" and roman sub-items "i." / "i)".

_MD_ITEM = re.compile(r"(?m)^(\d{1,3}(?:\.\d{1,3}){0,4})(\.?)\s+(?=\S)")
_MD_ALINEA = re.compile(r"(?m)^([a-z])\)\s+(?=\S)")
_MD_ROMAN = re.compile(r"(?m)^([ivx]{1,5})[.)]\s+(?=\S)")
_MD_SECAO = re.compile(r"SE[ÇC][ÃA]O\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
_MD_ANEXO = re.compile(r"ANEXO(?:\s+([\w.]+))?")
_MD_CLAUSULA = re.compile(r"CL[ÁA]USULA\s+(\d{1,3})\b", re.IGNORECASE)
_MD_NUM_HEAD = re.compile(r"(\d{1,3}(?:\.\d{1,3}){0,4})\.?\s+(\S.*)$")
_ROMAN_SMALL = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10,
                "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15}
_MD_ITEM_MAX_STEP = 5


def _next_number(last: list[int] | None, parts: list[int]) -> bool:
    """``parts`` continues the numbering after ``last``: first child, next sibling at any level
    (then first children below it), or a fresh start when there is no previous number."""
    if last is None:
        return parts[0] <= _MD_ITEM_MAX_STEP and all(p <= 1 for p in parts[1:])
    k = 0
    while k < min(len(last), len(parts)) and last[k] == parts[k]:
        k += 1
    if k == len(parts):
        return False                      # same number or an ancestor repeated: a citation
    if k == len(last):
        return len(parts) == k + 1 and 1 <= parts[k] <= _MD_ITEM_MAX_STEP
    return last[k] < parts[k] <= last[k] + _MD_ITEM_MAX_STEP and all(p <= 1 for p in parts[k + 1:])


def _md_heading_marker(flow: str, start: int, end: int) -> dict:
    text = _norm(flow[start:end])
    base = {"kind": "heading", "start": start, "end": end, "text": text, "anchor": None, "reset": False}
    m = _MD_SECAO.match(text)
    if m:
        return {**base, "level": 1, "short": f"Seção {m.group(1)}", "reset": True}
    m = _MD_ANEXO.match(text)
    if m:
        return {**base, "level": 1, "short": f"Anexo {m.group(1)}" if m.group(1) else "Anexo", "reset": True,
                "anexo": True}
    m = _MD_CLAUSULA.match(text)
    if m:  # contract annexes: "CLÁUSULA 1 - DEFINIÇÕES" numbers the items 1.1, 1.2 …
        return {**base, "level": 2, "short": f"Cláusula {m.group(1)}", "anchor": [int(m.group(1))]}
    m = _MD_NUM_HEAD.match(text)
    if m and re.match(r"[A-ZÀ-Ýa-zà-ÿ(]", m.group(2)):
        parts = [int(x) for x in m.group(1).split(".")]
        return {**base, "level": 1 + len(parts), "short": text if len(text) <= 60 else m.group(1), "anchor": parts}
    return {**base, "level": 9, "short": None}


# BDGD annexes (PRODIST M06/M10): every entity is a block "<name>" + "Designação da
# Entidade: <name> …", followed by "Entidades relacionadas:" and its field table. In the
# .md these are unnumbered "###" headings (all level 9 above), and some entity names are
# plain lines, so "Entidades relacionadas:" replaced the entity in ``hierarquia`` and every
# list got the same breadcrumb (laudo pt_aneel_rag, §6 item 3, achado lateral).
_BDGD_DESIGNACAO = re.compile(r"Designa[çc][ãa]o da Entidade:\s*")
_BDGD_GRUPO = re.compile(r"Entidades\s+(?:N[ãa]o\s+)?Geogr[áa]ficas:?$", re.IGNORECASE)
_BDGD_RELACIONADAS = re.compile(r"Entidades\s+relacionad[ao]s:?$", re.IGNORECASE)
_BDGD_GROUP_LEVEL, _BDGD_ENTITY_LEVEL, _BDGD_SUB_LEVEL = 7, 8, 9


def _bdgd_entity_headings(flow: str, headings: list[dict], table_spans) -> list[dict]:
    """Nest BDGD annexes as group (7) > entity (8) > "Entidades relacionadas:" (9).

    In a document with BDGD blocks every unnumbered heading is an entity (or a
    data-dictionary entry, Annex II), so all of them become siblings at level 8;
    only "Entidades relacionad[ao]s:" stays one level below, under the heading
    that precedes it, and "Entidades (Não) Geográficas" one level above. A short
    plain line right before "Designação da Entidade:" that the designation
    repeats ("Subestação") is an entity name too and becomes a level-8 heading."""
    if not _BDGD_DESIGNACAO.search(flow) and not any(_BDGD_RELACIONADAS.match(h["text"]) for h in headings):
        return headings
    out = [dict(h) for h in headings]
    by_start = {h["start"]: h for h in out}
    for m in _BDGD_DESIGNACAO.finditer(flow):
        if m.start() == 0 or flow[m.start() - 1] != "\n":
            continue                                   # only at the start of a line
        prev_end = m.start() - 1
        prev_start = flow.rfind("\n", 0, prev_end) + 1
        if prev_start >= prev_end or prev_start in by_start or _in_spans(prev_start, table_spans):
            continue
        name = _norm(flow[prev_start:prev_end])
        if len(name) > 80 or not _norm(flow[m.end():m.end() + len(name) + 1]).startswith(name):
            continue
        marker = _md_heading_marker(flow, prev_start, prev_end)
        if marker["level"] == 9:                       # an unnumbered line, not an item or section
            out.append(marker)
            by_start[prev_start] = marker
    for h in out:
        if h["level"] != 9:
            continue                                   # sections, annexes, numbered headings keep theirs
        if _BDGD_GRUPO.match(h["text"]):
            h["level"] = _BDGD_GROUP_LEVEL
        elif _BDGD_RELACIONADAS.match(h["text"]):
            h["level"] = _BDGD_SUB_LEVEL
        else:
            h["level"] = _BDGD_ENTITY_LEVEL
    return sorted(out, key=lambda h: h["start"])


def parse_md_numbered(src: SourceText, tables: list[TableRegion]) -> Parsed:
    flow = src.flow
    family = src.meta.familia
    proret = family == "PRORET"
    table_spans = [(t.start, t.end) for t in tables]
    headings = [_md_heading_marker(flow, a, b) for a, b, _ in src.md_headings if not _in_spans(a, table_spans)]
    headings = _bdgd_entity_headings(flow, headings, table_spans)
    skip = table_spans + [(h["start"], h["end"]) for h in headings]
    events = [(h["start"], 0, "heading", h) for h in headings]
    for kind, rx in (("item", _MD_ITEM), ("alinea", _MD_ALINEA), ("roman", _MD_ROMAN)):
        events += [(m.start(), 1, kind, m) for m in rx.finditer(flow) if not _in_spans(m.start(), skip)]
    events.sort(key=lambda e: (e[0], e[1]))
    markers: list[dict] = list(headings)
    last: list[int] | None = None
    anchor: list[int] | None = None   # PRODIST: number of the numbered heading in force
    after_heading = True
    ali_last = rom_last = None
    has_item = False
    for pos, _, kind, m in events:
        if kind == "heading":
            # PRODIST items continue the numbering of the heading above them ("2.5" -> "2.5.1");
            # PRORET paragraphs are numbered continuously and only restart in an annex
            if not proret and m["anchor"] is not None:
                last = anchor = m["anchor"]
            elif m["reset"] and (not proret or m.get("anexo")):
                last = anchor = None
            after_heading, has_item = True, False
            ali_last = rom_last = None
            continue
        if kind == "item":
            parts = [int(x) for x in m.group(1).split(".")]
            if proret and len(parts) == 1 and not m.group(2):
                continue                  # "3 PROCEDIMENTOS" outside a heading: a stray title, not a paragraph
            ok = _next_number(last, parts) or (after_heading and parts == [1])
            if proret and len(parts) > 1 and (last is None or parts[0] != last[0]):
                ok = False                # PRORET sub-paragraph "10.1" only right under paragraph 10
            if anchor is not None and len(parts) <= len(anchor):
                ok = False                # "3 dias…" inside "2 GLOSSÁRIO" (items 2.x): not an item
            if not ok:
                continue
            last, after_heading, has_item = parts, False, True
            ali_last = rom_last = None
            markers.append({"kind": "item", "start": pos, "label_end": m.end(), "level": len(parts),
                            "label": f"item {m.group(1)}"})
            continue
        if not has_item:
            continue                      # enumerations before the first item stay in the text block
        letter = m.group(1)
        if kind == "alinea":
            v = ord(letter) - 96
            continues_alinea = ali_last is None and v == 1 or ali_last is not None and ali_last < v <= ali_last + 3
            continues_roman = rom_last is not None and _ROMAN_SMALL.get(letter) == rom_last + 1
            if continues_alinea and not (continues_roman and v != (ali_last or 0) + 1):
                ali_last, rom_last = v, None
                markers.append({"kind": "alinea", "start": pos, "label_end": m.end(), "level": 6,
                                "label": f"alínea {letter}"})
                continue
            if letter not in _ROMAN_SMALL:
                continue
        rv = _ROMAN_SMALL.get(letter)
        if rv is None or not (rom_last is None and rv == 1 or rom_last is not None and rom_last < rv <= rom_last + 2):
            continue
        rom_last = rv
        markers.append({"kind": "alinea", "start": pos, "label_end": m.end(), "level": 7, "label": f"{letter}."})
    for t in tables:
        markers.append({"kind": "tabela", "start": t.start, "end": t.end, "level": 9, "label": f"Tabela {t.number}",
                        "table": t})
    return _build(src, markers, tables, [], family=family)


# ─────────────────────────────── tree ───────────────────────────────

def _build(src: SourceText, markers: list[dict], tables, quotes, family: str) -> Parsed:
    flow = src.flow
    markers.sort(key=lambda m: (m["start"], 0 if m["kind"] == "heading" else 1))
    # drop markers swallowed by an earlier heading/table/quote/part span
    clean, covered_until = [], -1
    for mk in markers:
        if mk["start"] < covered_until:
            continue
        clean.append(mk)
        if mk["kind"] in ("heading", "tabela", "citado", "parte"):
            covered_until = mk["end"]
    markers = clean
    if src.fonte == "md":
        markers = _demote_empty_headings(flow, markers)
    root = Node("raiz", "", 0, -1, head_end=0, end=len(flow))
    headings: list[Heading] = []
    heading_stack: list[Heading] = []
    stack: list[Node] = [root]
    first = markers[0]["start"] if markers else len(flow)
    if first > 0 and flow[:first].strip():
        for part in _front_matter(flow[:first], family):
            node = Node("parte", part[0], part[1], 0, head_end=part[2], end=part[2])
            node.parent, node.hierarquia = root, []
            root.children.append(node)
    prev_mk = None
    for i, mk in enumerate(markers):
        nxt = markers[i + 1]["start"] if i + 1 < len(markers) else len(flow)
        kind = mk["kind"]
        if kind == "heading":
            h = Heading(mk["level"], mk["text"], mk["short"], mk["start"], mk["end"])
            if (prev_mk is not None and prev_mk["kind"] == "heading" and prev_mk["level"] == h.level
                    and prev_mk["short"] and prev_mk["short"] == h.short and not flow[prev_mk["end"]:h.start].strip()):
                # same heading printed twice in a row: the first is the superseded title
                old = heading_stack.pop()
                headings.remove(old)
                node = Node("titulo_anterior", f"{old.short} (título, redação anterior)", old.start, 0,
                            head_end=old.end, end=old.end, status="redacao_alterada")
                node.parent, node.hierarquia = root, [x.text for x in heading_stack]
                root.children.append(node)
            prev_mk = mk
            headings.append(h)
            while heading_stack and heading_stack[-1].level >= h.level:
                heading_stack.pop()
            heading_stack.append(h)
            stack = [root]
            if mk["end"] < nxt and flow[mk["end"]:nxt].strip():
                node = Node("bloco", "", mk["end"], 0, head_end=nxt, end=nxt)
                node.parent, node.hierarquia = root, [x.text for x in heading_stack]
                root.children.append(node)
            continue
        prev_mk = mk
        if kind == "parte":
            if mk.get("reset"):  # outside the act's structure (Leis.org trailer)
                heading_stack.clear()
            node = Node("parte", mk["label"], mk["start"], 0, head_end=mk["end"], end=mk["end"])
            node.parent, node.hierarquia = root, [x.text for x in heading_stack]
            root.children.append(node)
            stack = [root]
            if mk["end"] < nxt and flow[mk["end"]:nxt].strip():
                tail = Node("bloco", "", mk["end"], 0, head_end=nxt, end=nxt)
                tail.parent, tail.hierarquia = root, node.hierarquia
                root.children.append(tail)
            continue
        level = mk["level"]
        if kind in ("tabela", "citado"):
            parent = stack[-1]
            node = Node(kind, mk["label"], mk["start"], level, head_end=mk["end"], end=mk["end"])
            if kind == "tabela":
                node.meta["table"] = mk["table"]
                node.meta["in_quote"] = mk.get("in_quote", False)
        else:
            while len(stack) > 1 and stack[-1].level >= level:
                stack.pop()
            parent = stack[-1]
            node = Node(kind, mk["label"], mk["start"], level, head_end=nxt, end=nxt)
            node.meta["label_end"] = mk["label_end"]
        node.parent = parent
        node.hierarquia = [x.text for x in heading_stack]
        parent.children.append(node)
        if kind not in ("tabela", "citado"):
            stack.append(node)
        elif mk["end"] < nxt and flow[mk["end"]:nxt].strip():
            # text after a table/quote and before the next marker continues the enclosing device
            cont = Node("continua", parent.label, mk["end"], 9, head_end=nxt, end=nxt)
            cont.parent, cont.hierarquia = parent, node.hierarquia
            parent.children.append(cont)
    _fix_extents(root)
    # The acervo .md already dropped the struck-through (superseded) wording: a repeated label there is a
    # parsing collision, not an earlier wording, so only explicit "(Revogado…)" notes set a status.
    _assign_status(root, flow, repeated_is_superseded=src.fonte != "md")
    return Parsed(src=src, root=root, headings=headings, tables=list(tables), quotes=list(quotes))


def _demote_empty_headings(flow: str, markers: list[dict]) -> list[dict]:
    """A heading followed directly by another of the same or higher rank heads nothing (.md cover lines
    "Agência Nacional…", "MÓDULO 1 - INTRODUÇÃO" above "SEÇÃO 1.0", a list of annex titles). Kept as a
    heading it would be popped before any chunk carries it, and its text would be lost; it becomes
    unstructured text instead, consecutive ones in one block."""
    out: list[dict] = []
    for i, mk in enumerate(markers):
        nxt = markers[i + 1] if i + 1 < len(markers) else None
        until = nxt["start"] if nxt is not None else len(flow)
        closes = nxt is None or nxt["kind"] == "parte" or (nxt["kind"] == "heading" and nxt["level"] <= mk["level"])
        if mk["kind"] == "heading" and closes and not flow[mk["end"]:until].strip():
            prev = out[-1] if out else None
            if prev is not None and prev.get("demoted") and not flow[prev["end"]:mk["start"]].strip():
                prev["end"] = mk["end"]
            else:
                out.append({"kind": "parte", "start": mk["start"], "end": mk["end"], "level": 0, "label": "",
                            "demoted": True})
            continue
        out.append(mk)
    return out


def _front_matter(text: str, family: str) -> list[tuple[str, int, int]]:
    """Epígrafe / Ementa / Preâmbulo spans of the text before the first marker."""
    if family in ("PRODIST", "PRORET"):
        return [("Epígrafe", 0, len(text))]
    lines, pos, spans = text.split("\n"), 0, []
    offsets = []
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    title = next((i for i, ln in enumerate(lines) if re.search(r"RESOLU[ÇC][ÃA]O NORMATIVA", ln)), None)
    pre = next((i for i, ln in enumerate(lines) if re.match(r"\s*O DIRETOR|\s*A DIRETORIA", ln)), None)
    end = len(text)
    if title is None:
        return [("", 0, end)]
    e_end = offsets[title + 1] if title + 1 < len(lines) else end
    spans.append(("Epígrafe", 0, e_end))
    if pre is not None and pre > title:
        if offsets[pre] > e_end:
            spans.append(("Ementa", e_end, offsets[pre]))
        spans.append(("Preâmbulo", offsets[pre], end))
    elif e_end < end:
        spans.append(("Ementa", e_end, end))
    return [(n, a, b) for n, a, b in spans if text[a:b].strip()]


def _fix_extents(node: Node):
    for i, child in enumerate(node.children):
        _fix_extents(child)
    if node.children and node.kind != "raiz":
        node.head_end = min(node.head_end, node.children[0].start)
        node.end = max(node.end, max(c.end for c in node.children))


def _assign_status(node: Node, flow: str, repeated_is_superseded: bool = True):
    by_label: dict[tuple, list[Node]] = {}
    for child in node.children:
        if child.kind in ("artigo", "paragrafo", "inciso", "alinea", "item"):
            by_label.setdefault((child.kind, child.label), []).append(child)
    for child in node.children:
        head = flow[child.start:child.head_end]
        if child.kind in ("artigo", "paragrafo", "inciso", "alinea", "item") and _REVOKED.search(head):
            child.status = "revogado"
    for (kind, label), group in (by_label.items() if repeated_is_superseded else ()):
        for older, newer in zip(group, group[1:]):
            if older.status == "vigente":
                older.status = "redacao_alterada"
            note = _NOTE_ACT.search(flow[newer.start:newer.head_end])
            if note:
                older.meta["substituida_por"] = act_label(note.group(1), note.group(2) or note.group(3))
    for child in node.children:
        if node.kind in _STATUS_KINDS and node.status != "vigente" and child.kind in _STATUS_KINDS \
                and child.status == "vigente":
            # the incisos/alíneas of a superseded or revoked device share its status
            child.status = node.status
            if node.meta.get("substituida_por"):
                child.meta.setdefault("substituida_por", node.meta["substituida_por"])
        _assign_status(child, flow, repeated_is_superseded)


_STATUS_KINDS = ("artigo", "paragrafo", "inciso", "alinea", "item")


CAPTION = re.compile(r"^(?:Tabela|Quadro)\s+\d+[A-Z]?\s*[–-]")


def parse(src: SourceText, tables: list[TableRegion]) -> Parsed:
    if src.meta.familia == "REN":
        return parse_ren(src, tables)
    if src.fonte == "md":
        return parse_md_numbered(src, tables)   # PRODIST 2009-2020 and PRORET, structured by the .md headings
    return parse_prodist(src, tables)
