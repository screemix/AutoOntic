"""
PDF → document corpus for triplet extraction
============================================

Turns regulatory PDFs (e.g. ANEEL resolutions and PRODIST modules) into the
JSON array of ``{id, topic, content, ...}`` records that
``scripts/benchmarks/mine/extract_triplets.py`` reads.

Text comes from poppler's ``pdftotext`` (no Python PDF dependency). Cleaning:
  * running headers/footers (lines repeated at the top/bottom of most pages)
    and bare page numbers ("12", "12/187") are dropped;
  * dotted leaders ("Art. 13........") are collapsed;
  * words hyphenated across lines are rejoined;
  * a blank line is inserted before structural units (Art., §, TÍTULO,
    CAPÍTULO, Seção, numbered PRODIST items like "26.1."), so the extraction
    chunker (``text_chunk.iter_chunks``) breaks between units, not inside them.

Versions: files named ``<family>_v<N>.pdf`` are versions of ``<family>``. A
file without a suffix has an unknown version (``version: null``): the PDF
itself does not state it, and it is not necessarily the oldest
(``prodist_modulo_8.pdf`` already incorporates REN 1.147/2025).
``--versions latest`` keeps only the newest file per family; an unsuffixed
file is placed by the newest amending act its text cites ("Redação dada
pela REN …") against the one cited by the newest numbered version; when
they tie (``prodist_modulo_8.pdf`` and ``_v14`` both cite REN 1.147/2025) or
there is no evidence, both are kept with a warning.
The default ``all`` keeps every file and records ``family``/``version`` so
the triplets can be told apart downstream.

Usage:
    python -m src.ontodisco.corpus.pdf_to_corpus --input data/raw --output data/interim/pt/docs.json
    python -m src.ontodisco.corpus.pdf_to_corpus --input data/raw --output data/interim/pt/docs.json --versions latest
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"^(?P<family>.+?)_v(?P<version>\d+)$", re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:p[áa]g(?:ina)?\.?\s*)?\d{1,4}(?:\s*(?:/|de)\s*\d{1,4})?\s*$", re.IGNORECASE)
_LEADER_RE = re.compile(r"(?:\s*\.){4,}")
_HYPHEN_RE = re.compile(r"(\w)-\n(\w)")
# Dispositivos (Art., §, Parágrafo único) open a paragraph unless the word
# before them makes them a cross-reference ("conforme o § 2º", "do Art. 5º").
# An opening quote right before one moves with it ('alterações: "Art. 659-A').
_UNIT_RE = re.compile(
    r"(?<!§)(?<![\"“])(?<=\S)(\s*)([\"“]?)"
    r"(?=Art\.\s*\d+[º°o]?(?:-[A-Z])?\b|§\s*\d+[º°]|Parágrafo único)"
)
_REFERENCE_WORDS = frozenset({
    "o", "a", "os", "as", "no", "na", "nos", "nas", "do", "da", "dos", "das", "ao", "aos",
    "pelo", "pela", "pelos", "pelas", "conforme", "e", "ou", "com", "em", "de", "seu", "sua",
    "nº", "inciso", "alínea", "caput",
})
# Headings: always a new paragraph. "Seção II Da ..." only with its title, so
# "na Seção II deste Capítulo" stays inline.
_HEADING_RE = re.compile(
    r"(?<!\n\n)(?<=\S)\s*"
    r"(?=T[ÍI]TULO\s+[IVXLC]+\b|CAP[ÍI]TULO\s+[IVXLC]+\b"
    r"|Se[çc][ãa]o\s+[IVXLC]+\s+D[aeo]s?\b|ANEXO\s+[IVXLC]+\b)"
)
_NUMBERED_ITEM_RE = re.compile(r"\n(?=\d{1,3}(?:\.\d{1,3})*\.\s+[A-ZÀ-Ý])")
_FAMILY_TITLES = {
    "prodist_modulo_": "PRODIST Módulo {n}",
    "ren_": "Resolução Normativa ANEEL nº {n}",
}


@dataclass(frozen=True)
class SourcePdf:
    path: Path
    family: str
    version: int | None  # None: not stated by the file name (and not printed in the PDF)

    @property
    def doc_id(self) -> str:
        return self.path.stem


def parse_source(path: Path) -> SourcePdf:
    match = _VERSION_RE.match(path.stem)
    if match:
        return SourcePdf(path, match["family"], int(match["version"]))
    return SourcePdf(path, path.stem, None)


# Amendment notes, dated or not: "(Redação dada pela REN ANEEL 1.147, de 09.12.2025)",
# "(Redação dada pela Resolução Normativa nº 1147/2025)".
_AMENDMENT_RE = re.compile(
    r"\((?:Reda[çc][ãa]o dada|Reda[çc][ãa]o acrescida|Inclu[íi]d[oa]|Acrescid[oa]|Revogad[oa])\s+pel[ao]\s+"
    r"(?:REN|Resolu[çc][ãa]o Normativa)(?:\s+ANEEL)?\s*(?:n[º°o]\s*)?(\d[\d.]*)"
    r"(?:\s*/\s*(\d{4})|,\s*de\s*\d{2}\.\d{2}\.(\d{4}))?[^()]*\)")


def latest_amendment(text: str) -> tuple[int, int] | None:
    """(year, act number) of the newest amending act cited by a note."""
    keys = [(int(y1 or y2), int(num.replace(".", ""))) for num, y1, y2 in _AMENDMENT_RE.findall(text) if y1 or y2]
    return max(keys, default=None)


def select_versions(sources: list[SourcePdf], policy: str,
                    evidence: Callable[[SourcePdf], tuple | None] | None = None) -> list[SourcePdf]:
    """``evidence(source)`` returns the newest amending act a file cites (see
    ``latest_amendment``); it is only consulted for families mixing numbered
    and unnumbered files. Files whose evidence ties with the newest numbered
    version are all kept: the content cannot order them."""
    if policy == "all":
        return sorted(sources, key=lambda s: s.doc_id)
    if policy != "latest":
        raise ValueError(f"unknown version policy: {policy!r}")
    by_family: dict[str, list[SourcePdf]] = defaultdict(list)
    for source in sources:
        by_family[source.family].append(source)
    kept = []
    for family, group in sorted(by_family.items()):
        newest = _newest(group, evidence)
        if len(newest) > 1:
            logger.warning("Family %s: the content cannot tell which of %s is newest (same newest amending "
                           "act, or no evidence); keeping them all", family, ", ".join(s.doc_id for s in newest))
        dropped = [s.doc_id for s in group if s not in newest]
        if dropped:
            logger.info("Family %s: keeping %s, dropping %s", family,
                        ", ".join(s.doc_id for s in newest), ", ".join(dropped))
        kept.extend(sorted(newest, key=lambda s: s.doc_id))
    return kept


def _newest(group: list[SourcePdf], evidence) -> list[SourcePdf]:
    numbered = sorted((s for s in group if s.version is not None), key=lambda s: s.version)
    unnumbered = [s for s in group if s.version is None]
    if not unnumbered:
        return [numbered[-1]]
    if not numbered or evidence is None:
        return list(group) if len(group) > 1 else group[:]
    top = numbered[-1]
    top_key = evidence(top)
    keep = [top]
    for candidate in unnumbered:
        key = evidence(candidate)
        if key is None or top_key is None or key == top_key:
            keep.append(candidate)        # cannot order them: keep both
        elif key > top_key:
            keep = [candidate] + [s for s in keep if s is not top and evidence(s) == key]
            top_key = key
    return keep


def topic_for(source: SourcePdf) -> str:
    for prefix, template in _FAMILY_TITLES.items():
        if source.family.startswith(prefix):
            rest = source.family[len(prefix):]
            number = rest.split("_")[0]
            title = template.format(n=number)
            if prefix == "ren_" and "_" in rest:
                title += f" ({rest.split('_', 1)[1].replace('_', ' ')})"
            break
    else:
        title = source.family.replace("_", " ")
    return f"{title} (revisão {source.version})" if source.version else title


# ─────────────────────────────── text extraction ───────────────────────────────

def pdf_pages(path: Path, pdftotext: str = "pdftotext", layout: bool = False) -> list[str]:
    """One string per page; pdftotext separates pages with form feeds.

    ``layout=True`` keeps the physical column layout (used for tables)."""
    command = [pdftotext, "-enc", "UTF-8"] + (["-layout"] if layout else []) + [str(path), "-"]
    result = subprocess.run(command, capture_output=True, check=True)
    text = result.stdout.decode("utf-8", errors="replace")
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def _edge_lines(page: str, depth: int) -> list[str]:
    """Top and bottom lines of a page; a page too short to have distinct edges has none."""
    lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
    return lines[:depth] + lines[-depth:] if len(lines) > depth * 2 else []


def _boilerplate_key(line: str) -> str:
    # Running headers often embed the page number; compare without digits.
    return re.sub(r"\d+", "#", line.strip().lower())


def find_boilerplate(pages: list[str], depth: int = 3, min_share: float = 0.5) -> set[str]:
    """Keys of lines that recur at page edges on at least ``min_share`` of the pages."""
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_boilerplate_key(ln) for ln in _edge_lines(page, depth)})
    threshold = max(2, int(len(pages) * min_share))
    return {key for key, n in counts.items() if n >= threshold and len(key) > 1}


def clean_page_list(pages: list[str], depth: int = 3, min_share: float = 0.5) -> list[str]:
    """Per-page text without running headers/footers or edge page numbers (same index as ``pages``)."""
    boilerplate = find_boilerplate(pages, depth, min_share)
    kept_pages = []
    for page in pages:
        lines = page.splitlines()
        non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
        edges = set(non_empty[:depth] + non_empty[-depth:]) if len(non_empty) > depth * 2 else set()
        kept = []
        for i, line in enumerate(lines):
            if i in edges and (_boilerplate_key(line) in boilerplate or _PAGE_NUMBER_RE.match(line)):
                continue
            kept.append(line)
        kept_pages.append("\n".join(kept).strip())
    return kept_pages


def clean_pages(pages: list[str], depth: int = 3, min_share: float = 0.5) -> str:
    return "\n\n".join(p for p in clean_page_list(pages, depth, min_share) if p)


def _unit_break(match: re.Match) -> str:
    space, quote = match.group(1), match.group(2)
    before = match.string[:match.start()]
    if quote and not space:
        return match.group(0)  # a quote glued to the previous word closes it
    previous = before.rsplit(None, 1)[-1] if before.strip() else ""
    if previous.lower().strip("(\"“") in _REFERENCE_WORDS:
        return match.group(0)
    if before.endswith("\n\n"):
        return quote
    return "\n\n" + quote


def normalize_structure(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("­", "")
    text = _LEADER_RE.sub(" … ", text)
    text = _HYPHEN_RE.sub(r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = _UNIT_RE.sub(_unit_break, text)
    text = _HEADING_RE.sub("\n\n", text)
    text = _NUMBERED_ITEM_RE.sub("\n\n", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_to_text(path: Path, pdftotext: str = "pdftotext") -> str:
    return normalize_structure(clean_pages(pdf_pages(path, pdftotext)))


def build_corpus(sources: list[SourcePdf], pdftotext: str = "pdftotext", failed: list | None = None) -> list[dict]:
    """Records for readable PDFs; unreadable ones are logged and appended to ``failed``."""
    records = []
    for source in sources:
        try:
            content = pdf_to_text(source.path, pdftotext)
        except (subprocess.CalledProcessError, OSError) as error:
            logger.error("%s: pdftotext failed, skipped (%s)", source.path, error)
            if failed is not None:
                failed.append(source.path)
            continue
        if not content:
            logger.warning("%s: no text extracted (scanned PDF? OCR is not supported)", source.path)
        records.append({
            "id": source.doc_id,
            "topic": topic_for(source),
            "content": content,
            "source_file": source.path.name,
            "family": source.family,
            "version": source.version,
        })
        logger.info("%s: %d characters", source.doc_id, len(content))
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="PDF file or directory of PDFs")
    parser.add_argument("--output", required=True, help="JSON array to write")
    parser.add_argument("--versions", choices=("all", "latest"), default="all")
    parser.add_argument("--pdftotext", default="pdftotext", help="Path to poppler's pdftotext")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if shutil.which(args.pdftotext) is None:
        logger.error("pdftotext not found; install poppler-utils or pass --pdftotext")
        return 2
    root = Path(args.input)
    paths = sorted(root.glob("*.pdf")) if root.is_dir() else [root]
    if not paths:
        logger.error("No PDFs found in %s", root)
        return 1
    acts: dict[Path, tuple | None] = {}

    def evidence(source: SourcePdf) -> tuple | None:
        if source.path not in acts:
            try:
                acts[source.path] = latest_amendment("\n".join(pdf_pages(source.path, args.pdftotext)))
            except (subprocess.CalledProcessError, OSError):
                acts[source.path] = None
        return acts[source.path]

    sources = select_versions([parse_source(p) for p in paths], args.versions, evidence)
    failed: list = []
    records = build_corpus(sources, args.pdftotext, failed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)
    logger.info("Wrote %d documents to %s", len(records), out)
    if failed:
        logger.error("%d PDF(s) could not be read: %s", len(failed), ", ".join(str(f) for f in failed))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
