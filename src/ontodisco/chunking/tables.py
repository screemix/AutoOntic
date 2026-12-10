"""Tables: locate captioned tables in the raw flow, recover them from ``pdftotext -layout``.

A table region starts at a caption line ("Tabela 8 – …") and ends before the
next structural line (item, article, heading, caption, equation, prose
sentence) — possibly on a later page. The same rules are applied to the
layout-mode text of those pages; the layout version is used only when its
words match the raw region (multiset overlap >= ``MIN_OVERLAP``), otherwise
the table stays linearized and is reported under C4.

Rendering: Markdown when a consistent column grid exists, otherwise a fenced
block that preserves the physical layout (merged cells, multi-line headers).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from src.ontodisco.chunking.extract import SourceText

MIN_OVERLAP = 0.9
MAX_TABLE_PAGES = 3

CAPTION_RE = re.compile(r"(?m)^(?:Tabela|Quadro)\s+(\d+[A-Z]?)\s*[–-]\s*\S.*$")
_ITEM_LINE = re.compile(r"^[\"“]?\d{1,3}(?:\.\d{1,3})*(?:-[A-Z])?\.\s+\S")
_STRUCT_LINE = re.compile(r"^[\"“]?(?:Art\.\s*\d|§\s*\d|Parágrafo único|Se[çc][ãa]o\s+[\dIVXLC]|CAP[ÍI]TULO\s|"
                          r"T[ÍI]TULO\s|ANEXO\s|(?:Tabela|Quadro)\s+\d+[A-Z]?\s*[–-]|Equa[çc][ãa]o\s+\d+)")
_NR_LINE = re.compile(r"^[\"”]?\s*\(NR\)")
_LEGEND_LINE = re.compile(r"^(?:onde|em que|sendo|Nota|Notas|Fonte|Obs)\b", re.IGNORECASE)


@dataclass
class TableRegion:
    number: str
    caption: str
    start: int                    # flow offsets of the raw region (caption included)
    end: int
    page_start: int
    page_end: int
    mode: str                     # markdown | layout | linearizada
    header: str                   # rendered header (repeated in later parts)
    rows: list[str]               # rendered body rows (or row blocks)
    notes: str = ""               # legend lines after the table ("onde: …")
    overlap: float = 0.0
    raw_text: str = ""
    fence: bool = False
    warnings: list[str] = field(default_factory=list)

    def render(self, rows: list[str] | None = None, *, with_caption: bool = True, with_header: bool = True) -> str:
        rows = self.rows if rows is None else rows
        body = "\n".join(([self.header] if with_header and self.header else []) + rows)
        if self.fence:
            body = f"```text\n{body}\n```"
        parts = ([self.caption] if with_caption else []) + [body]
        return "\n".join(p for p in parts if p)


def _words(text: str) -> Counter:
    return Counter(w for w in re.findall(r"\w+", text.lower()) if w != "text")


def word_overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa and not wb:
        return 1.0
    common = sum((wa & wb).values())
    return common / max(sum(wa.values()), sum(wb.values()))


def _is_subheading(line: str) -> bool:
    s = line.strip()
    return (3 <= len(s) <= 150 and re.match(r"[A-ZÀ-Ý][a-zà-ÿ]", s) is not None and not re.search(r"\d", s)
            and not re.search(r"[.;:,]$", s) and len(s.split()) >= 3 and not re.search(r"\s{3,}", s))


def _is_prose(line: str) -> bool:
    s = line.strip()
    return len(s) >= 90 and re.search(r"[.:;]$", s) is not None and len(s.split()) >= 12 \
        and not re.search(r"\S\s{3,}\S", s)


_LEGEND_ENTRY = re.compile(r"^(?:\(\d+\)\s|\*+\s|[A-Z][\wÀ-ÿ%]{0,12}\s*[–=-]\s)")


def _terminator_index(lines: list[str], begin: int) -> int | None:
    """Index of the first line (>= begin) that ends the table; legend lines extend it.

    Once in the legend ("onde:", "(1) …", "TC – …"), a new paragraph (after a
    blank line, layout mode) that is not a legend entry ends the table."""
    in_legend = False
    prev_blank = False
    for i in range(begin, len(lines)):
        s = lines[i].strip()
        if not s:
            prev_blank = True
            continue
        block_start, prev_blank = prev_blank, False
        if _NR_LINE.match(s):
            return i
        if _LEGEND_LINE.match(s) or (_LEGEND_ENTRY.match(s) and (in_legend or s.startswith("("))):
            in_legend = True
            continue
        if in_legend and block_start and not _ITEM_LINE.match(s) and not _STRUCT_LINE.match(s):
            return i
        if _ITEM_LINE.match(s) or _STRUCT_LINE.match(s):
            # a one-line subheading right before an item belongs to what follows
            j = i - 1
            while j >= begin and not lines[j].strip():
                j -= 1
            if j >= begin and _ITEM_LINE.match(s) and _is_subheading(lines[j]):
                return j
            return i
        if not in_legend and _is_prose(s):
            return i
    return None


def _split_legend(lines: list[str]) -> tuple[list[str], list[str]]:
    for i, ln in enumerate(lines):
        if _LEGEND_LINE.match(ln.strip()) or re.match(r"\(\d+\)\s", ln.strip()):
            return lines[:i], lines[i:]
    return lines, []


# ─────────────────────────────── layout → rows ───────────────────────────────

def _blocks(lines: list[str]) -> list[list[str]]:
    blocks, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def _separators(lines: list[str]) -> list[tuple[int, int]]:
    width = max((len(ln) for ln in lines), default=0)
    if not width:
        return []
    blank = [all(c >= len(ln) or ln[c] == " " for ln in lines) for c in range(width)]
    left = min(len(ln) - len(ln.lstrip()) for ln in lines if ln.strip())
    seps, c = [], left
    while c < width:
        if blank[c]:
            s = c
            while c < width and blank[c]:
                c += 1
            if c - s >= 2 and c < width:
                seps.append((s, c))
        else:
            c += 1
    return seps


def _cells(block: list[str], seps: list[tuple[int, int]]) -> list[str]:
    bounds = [0] + [s for s, _ in seps] + [10 ** 6]
    starts = [0] + [e for _, e in seps]
    cells = []
    for k in range(len(starts)):
        lo, hi = starts[k], bounds[k + 1]
        text = " ".join(ln[lo:hi].strip() for ln in block if ln[lo:hi].strip())
        cells.append(re.sub(r"\s+", " ", text).replace("|", "\\|"))
    return cells


def to_markdown(lines: list[str]) -> tuple[str, list[str]] | None:
    """(header, rows) when a consistent grid exists; None otherwise."""
    lines = [ln for ln in lines]
    content = [ln for ln in lines if ln.strip()]
    if len(content) < 2:
        return None
    seps = _separators(content)
    k = len(seps) + 1
    if not 2 <= k <= 12:
        return None
    blocks = _blocks(lines)
    if len(blocks) < 2:
        return None
    rows = [_cells(b, seps) for b in blocks]
    header, data = rows[0], rows[1:]
    if sum(1 for c in header if c) < k - 1:
        return None
    for row in data:
        if sum(1 for c in row if c) < 1:
            return None
        if any(len(re.findall(r"\d+(?:[.,]\d+)?", c)) >= 3 and not re.search(r"[A-Za-zÀ-ÿ]{3,}", c) for c in row):
            return None  # several numbers glued in one cell: columns did not align
    if sum(1 for row in data if sum(1 for c in row if c) >= 2) < 0.7 * len(data):
        return None
    head = "| " + " | ".join(header) + " |\n|" + "|".join(" --- " for _ in header) + "|"
    return head, ["| " + " | ".join(r) + " |" for r in data]


def to_layout_blocks(lines: list[str]) -> tuple[str, list[str]]:
    """Fenced fallback: first row block is the header, each later block one row."""
    blocks = _blocks(lines)
    if not blocks:
        return "", []
    indent = min(len(ln) - len(ln.lstrip()) for b in blocks for ln in b)
    text = ["\n".join(ln[indent:].rstrip() for ln in b) for b in blocks]
    return text[0], text[1:]


# ─────────────────────────────── locate ───────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _layout_region(src: SourceText, caption: str, page_from: int, page_to: int
                   ) -> tuple[list[str], int, str | None] | None:
    """Table lines from the layout pages (caption excluded), the last page used
    and the text of the line that terminated the region (None at a page/limit end)."""
    pages = {p.number: p for p in src.pages}
    full = _norm(caption)
    key = full[:40]
    first = pages.get(page_from)
    if first is None:
        return None
    lines = first.layout.split("\n")
    start = next((i for i, ln in enumerate(lines) if _norm(ln).startswith(key)), None)
    if start is None:
        return None
    acc = _norm(lines[start])
    while start + 1 < len(lines) and lines[start + 1].strip() and \
            full.startswith(_norm(acc + " " + lines[start + 1])) and len(acc) < len(full):
        start += 1  # caption wrapped over several layout lines
        acc = _norm(acc + " " + lines[start])
    collected: list[str] = []
    page, rest = page_from, lines[start + 1:]
    while True:
        end = _terminator_index(rest, 0)
        if end is not None:
            collected += rest[:end]
            return collected, page, rest[end].strip()
        collected += rest
        page += 1
        if page > page_to + 1 or page - page_from >= MAX_TABLE_PAGES or page not in pages or pages[page].sem_texto:
            return collected, page - 1, None
        collected.append("")
        rest = pages[page].layout.split("\n")


def find_tables(src: SourceText, skip: list[tuple[int, int]] = ()) -> list[TableRegion]:
    flow = src.flow
    regions: list[TableRegion] = []
    for m in CAPTION_RE.finditer(flow):
        if any(a <= m.start() < b for a, b in skip) or (regions and m.start() < regions[-1].end):
            continue
        caption = m.group(0).strip()
        after = flow[m.end():]
        lines = after.split("\n")
        end_idx = _terminator_index(lines, 1 if lines and not lines[0].strip() else 0)
        if end_idx is None:
            raw_end = len(flow)
        else:
            raw_end = m.end() + sum(len(ln) + 1 for ln in lines[:end_idx])
        p0 = src.page_at(m.start())
        layout = _layout_region(src, caption, p0, src.page_at(max(m.start(), min(raw_end, len(flow)) - 1)))
        if layout is not None and layout[2]:
            # the layout mode sees the end of the table better: cut the raw region at the same line
            stop = _norm(layout[2])[:50]
            for ln_start in (i + 1 for i in range(m.end(), min(len(flow), m.end() + 20000)) if flow[i] == "\n"):
                if _norm(flow[ln_start:ln_start + 200]).startswith(stop):
                    raw_end = ln_start
                    break
        raw_end = min(raw_end, len(flow))
        raw_text = flow[m.start():raw_end].rstrip()
        raw_end = m.start() + len(raw_text)
        p1 = src.page_at(max(m.start(), raw_end - 1))
        warnings = []
        body_lines = raw_text.split("\n")[1:]
        table_lines, legend = _split_legend(body_lines)
        region = TableRegion(number=m.group(1), caption=caption, start=m.start(), end=raw_end, page_start=p0,
                             page_end=p1, mode="linearizada", header="", rows=[ln for ln in table_lines if ln.strip()],
                             notes="\n".join(legend).strip(), raw_text=raw_text)
        if layout is None:
            warnings.append("legenda não encontrada no texto -layout")
        else:
            lay_lines = layout[0]
            lay_table, lay_legend = _split_legend(lay_lines)
            overlap = word_overlap("\n".join(table_lines), "\n".join(lay_table))
            region.overlap = round(overlap, 3)
            if overlap >= MIN_OVERLAP:
                md = to_markdown(lay_table)
                if md:
                    region.mode, (region.header, region.rows) = "markdown", md
                else:
                    region.mode, region.fence = "layout", True
                    region.header, region.rows = to_layout_blocks(lay_table)
            else:
                warnings.append(f"texto -layout diverge do raw (sobreposição {overlap:.2f}); mantida linearizada")
        region.warnings = warnings
        regions.append(region)
    return regions


# ─────────────────────────────── Markdown pipe tables ───────────────────────────────

_MD_ROW = re.compile(r"^\|.*\|$")
_MD_SEP = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+$")
_MD_CAPTION = re.compile(r"^(?:Tabela|Quadro)\s+(\d+[A-Z]?)\b")


def _md_cells(row: str) -> list[str]:
    cells = re.split(r"(?<!\\)\|", row.strip()[1:-1])   # "\|" is a pipe inside a cell
    return [re.sub(r"\s+", " ", c).strip() for c in cells]


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def find_md_tables(src: SourceText) -> list[TableRegion]:
    """Pipe tables of a Markdown source (``extract_md``): a run of ``|…|`` lines with a ``|---|`` separator.

    The region includes a caption line right above it ("Tabela 3 – …"); tables without one are
    numbered by order of appearance, as "(seq. k)". Cells are kept as they are, only the column
    padding of the converter is collapsed (it costs tokens and carries no content)."""
    flow = src.flow
    lines = flow.split("\n")
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    regions: list[TableRegion] = []
    seq = 0
    i = 0
    while i < len(lines):
        if not _MD_ROW.match(lines[i]):
            i += 1
            continue
        j = i
        while j < len(lines) and _MD_ROW.match(lines[j]):
            j += 1
        block = lines[i:j]
        sep = next((k for k, ln in enumerate(block) if _MD_SEP.match(ln.replace(" ", ""))), None)
        if sep is None or sep == 0:
            i = j
            continue
        seq += 1
        first = i
        caption, number = "", None
        if i > 0:
            cap = _MD_CAPTION.match(lines[i - 1])
            if cap and len(lines[i - 1]) <= 300:
                caption, number, first = lines[i - 1], cap.group(1), i - 1
        header = _md_row(_md_cells(block[sep - 1])) + "\n|" + "|".join(" --- " for _ in _md_cells(block[sep - 1])) + "|"
        pre = [_md_row(_md_cells(r)) for r in block[:sep - 1]]
        # two tables printed back to back merge into one run: the second separator line is dropped, its header
        # row stays as a data row (content, in document order)
        rows = pre + [_md_row(_md_cells(r)) for r in block[sep + 1:] if not _MD_SEP.match(r.replace(" ", ""))]
        start, end = starts[first], starts[j - 1] + len(lines[j - 1])
        regions.append(TableRegion(number=number or f"(seq. {seq})", caption=caption, start=start, end=end,
                                   page_start=src.page_at(start), page_end=src.page_at(end), mode="markdown",
                                   header=header, rows=rows, raw_text=flow[start:end], overlap=1.0))
        i = j
    return regions
