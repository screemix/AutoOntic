"""Structural chunks -> extraction corpus whose windows never split a dispositivo.

    python -m src.ontodisco.chunking --input data/raw --output data/interim/pt_aneel_rag/chunks.jsonl
    python -m src.ontodisco.chunking.to_corpus --chunks data/interim/pt_aneel_rag/chunks.jsonl \\
        --output data/interim/pt_aneel_rag/docs_struct.json --config configs/pt_aneel/pt_aneel.yaml

Writes the ``[{id, topic, content, windows}]`` JSON read by
``scripts.benchmarks.mine.extract_triplets`` and ``scripts.export.filter_grounded_triplets``:

- ``content``: the ``texto`` of each chunk of one ``doc_id``, in document order,
  joined by a blank line. Offsets point into it, so the groundedness filter can
  slice the evidence.
- ``windows``: consecutive chunks packed while ``len(context) + len(body)``
  stays within ``--pack-chars`` (default: ``extraction.max_chars`` of
  ``--config``, else 6000). When ``--table-pack-chars`` (default:
  ``extraction.table_max_chars`` of ``--config``; none, no separate limit) is
  set, a window holding a table chunk uses that smaller budget: tables produce
  the densest extraction output (dec/2026 run: 77 windows with >= 120 triples,
  85% of their chunks tables; the RAG configs use 3000). A chunk is never split; one
  larger than the budget is a window of its own. ``context`` holds each packed chunk's breadcrumb and
  ``contexto`` (read-only for the model, never evidence); ``meta`` carries the
  citation fields to every extracted triplet (exported as ``source_<key>``).
- ``--marcadores-dispositivo`` (default: ``provenance.per_dispositivo`` of ``--config``):
  each chunk is preceded in ``content`` by a line ``[[Dn]]`` (n = position in its
  window), so the model can name the device of each triple. ``meta.dispositivo_marcadores``
  maps ``Dn`` to the chunk_id and ``meta.dispositivo_spans`` gives each chunk's
  ``[start, end)`` in ``content``. Markers count against the window budget.
- ``--remissoes`` (default: ``provenance.remissoes`` of ``--config``): ``meta.remissoes`` and
  ``meta.hierarquia`` per chunk, and a line "Remissões de <dispositivo>: …" in ``context`` with the
  chunker's resolved cross-references (counted in the budget).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from src.ontodisco.chunking.schema import RegulatoryChunk

logger = logging.getLogger(__name__)
SEPARATOR = "\n\n"
DEFAULT_PACK_CHARS = 6000
# [Decisão] short per-window labels instead of the chunk_id: ~4 output tokens per triple
# instead of ~15 (output is ~87% of the extraction cost, auditoria §custo).
MARKER = "[[D{}]]\n"


def read_chunks(path: Path) -> list[RegulatoryChunk]:
    with path.open(encoding="utf-8") as f:
        return [RegulatoryChunk.from_dict(json.loads(line)) for line in f if line.strip()]


def _resolved(chunk: RegulatoryChunk) -> list[str]:
    return [r for r in chunk.remissoes or [] if not r.startswith("não resolvida")]


def _header(chunk: RegulatoryChunk, remissoes: bool = False) -> str:
    parts = [chunk.breadcrumb, chunk.contexto]
    if remissoes and _resolved(chunk):
        parts.append(f"Remissões de {chunk.dispositivo or chunk.chunk_id}: " + "; ".join(_resolved(chunk)))
    return "\n".join(p for p in parts if p)


def _context(group: list[tuple[int, int, RegulatoryChunk]], remissoes: bool = False) -> str:
    return "\n".join(dict.fromkeys(h for _, _, c in group if (h := _header(c, remissoes))))


def _cost(group: list[tuple[int, int, RegulatoryChunk]], remissoes: bool = False) -> int:
    return len(_context(group, remissoes)) + group[-1][1] - group[0][0]


def _window(content: str, group: list[tuple[int, int, RegulatoryChunk]], markers: bool = False,
            remissoes: bool = False) -> dict:
    chunks = [c for _, _, c in group]
    statuses = sorted({c.status_vigencia for c in chunks})
    pages = [p for c in chunks for p in (c.pagina_inicio, c.pagina_fim) if p is not None]
    start, end = group[0][0], group[-1][1]
    extra = {}
    if markers:  # spans start at each chunk's own text; the window starts at its first marker
        start -= len(MARKER.format(1))
        assert content[start:end].startswith(MARKER.format(1) + chunks[0].texto)
        extra = {"dispositivo_marcadores": {f"D{i}": c.chunk_id for i, c in enumerate(chunks, 1)},
                 "dispositivo_spans": {c.chunk_id: [a, b] for a, b, c in group}}
    else:
        assert content[start:end].startswith(chunks[0].texto)
    assert content[start:end].endswith(chunks[-1].texto)
    if remissoes:
        extra["remissoes"] = {c.chunk_id: _resolved(c) for c in chunks if _resolved(c)}
        extra["hierarquia"] = {c.chunk_id: list(c.hierarquia or []) for c in chunks}
    return {
        "start": start, "end": end, "context": _context(group, remissoes),
        "meta": {
            **extra,
            "regulatory_chunk_ids": [c.chunk_id for c in chunks],
            "dispositivos": [c.dispositivo for c in chunks if c.dispositivo],
            "citacoes": list(dict.fromkeys(c.citacao() for c in chunks)),
            "status_vigencia": statuses[0] if len(statuses) == 1 else statuses,
            "pagina_inicio": min(pages) if pages else None,
            "pagina_fim": max(pages) if pages else None,
        },
    }


def anexar_remissoes(corpus: list[dict], chunks: list[RegulatoryChunk]) -> int:
    """D12: add ``meta.remissoes`` / ``meta.hierarquia`` to every window from its chunks, leaving the
    Context, the text and the window partition untouched. Returns the number of windows with remissões."""
    by_id = {c.chunk_id: c for c in chunks}
    n = 0
    for doc in corpus:
        for w in doc.get("windows") or ():
            cs = [by_id[i] for i in w["meta"].get("regulatory_chunk_ids") or () if i in by_id]
            w["meta"]["remissoes"] = {c.chunk_id: _resolved(c) for c in cs if _resolved(c)}
            w["meta"]["hierarquia"] = {c.chunk_id: list(c.hierarquia or []) for c in cs}
            n += bool(w["meta"]["remissoes"])
    return n


def _budget(group: list[tuple[int, int, RegulatoryChunk]], pack_chars: int, table_pack_chars: int) -> int:
    if table_pack_chars > 0 and any(c.tipo_bloco == "tabela" for _, _, c in group):
        return min(pack_chars, table_pack_chars)
    return pack_chars


def _build_marked(chunks: list[RegulatoryChunk], pack_chars: int, table_pack_chars: int,
                  remissoes: bool = False) -> tuple[str, list]:
    """Pack first (each chunk costs its marker, numbered within its window), then lay out
    ``content``. Same partition rule as the unmarked path otherwise."""
    def cost(g: list[RegulatoryChunk]) -> int:
        ctx = "\n".join(dict.fromkeys(h for c in g if (h := _header(c, remissoes))))
        body = sum(len(MARKER.format(i)) + len(c.texto) for i, c in enumerate(g, 1))
        return len(ctx) + body + len(SEPARATOR) * (len(g) - 1)

    def budget(g: list[RegulatoryChunk]) -> int:
        if table_pack_chars > 0 and any(c.tipo_bloco == "tabela" for c in g):
            return min(pack_chars, table_pack_chars)
        return pack_chars

    groups, group = [], []
    for c in chunks:
        if group and cost(group + [c]) > budget(group + [c]):
            groups.append(group)
            group = []
        group.append(c)
    if group:
        groups.append(group)
    parts, cursor, laid = [], 0, []
    for g in groups:
        spans = []
        for i, c in enumerate(g, 1):
            if parts:
                parts.append(SEPARATOR)
                cursor += len(SEPARATOR)
            mark = MARKER.format(i)
            parts.append(mark + c.texto)
            spans.append((cursor + len(mark), cursor + len(mark) + len(c.texto), c))
            cursor += len(mark) + len(c.texto)
        laid.append(spans)
    content = "".join(parts)
    return content, [_window(content, spans, markers=True, remissoes=remissoes) for spans in laid]


def build_document(doc_id: str, chunks: list[RegulatoryChunk], pack_chars: int,
                   table_pack_chars: int = 0, markers: bool = False, remissoes: bool = False) -> dict:
    """One corpus record; windows partition the chunks, in order, never splitting one.
    A window with a table chunk is packed within ``table_pack_chars`` (<= 0: no limit).
    With ``markers`` each chunk is preceded by its ``[[Dn]]`` line (n restarts per window)."""
    if markers:
        content, windows = _build_marked(chunks, pack_chars, table_pack_chars, remissoes)
        first = chunks[0]
        return {"id": doc_id, "topic": first.ato_curto(), "arquivo_fonte": first.arquivo_fonte,
                "content": content, "windows": windows}
    parts, spans, cursor = [], [], 0
    for c in chunks:
        if parts:
            cursor += len(SEPARATOR)
        parts.append(c.texto)
        spans.append((cursor, cursor + len(c.texto), c))
        cursor += len(c.texto)
    content = SEPARATOR.join(parts)
    windows, group = [], []
    for span in spans:
        if group and _cost(group + [span], remissoes) > _budget(group + [span], pack_chars, table_pack_chars):
            windows.append(_window(content, group, remissoes=remissoes))
            group = []
        group.append(span)
    if group:
        windows.append(_window(content, group, remissoes=remissoes))
    first = chunks[0]
    return {"id": doc_id, "topic": first.ato_curto(), "arquivo_fonte": first.arquivo_fonte,
            "content": content, "windows": windows}


# "PRODIST_M06_r12_2016-07-18", "PRORET_S10.2_v1.1_2012-07-06": base, revision, date.
_REVISION_ID = re.compile(
    r"^(?P<base>.+?)_(?P<rev>(?:r\d+|v[\d.]+)(?:-ret\d+)?)_(?P<date>\d{4}-\d{2}-\d{2})$")


def _revision_key(rev: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", rev))


def latest_revision_ids(doc_ids) -> set[str]:
    """The newest revision of each document (PRODIST module, PRORET
    submodule), by date and then revision number. A doc_id without a
    revision suffix (each REN) is its own document. A whole superseded
    revision is not marked "revogado" chunk by chunk, so --vigentes-only
    alone keeps all 153 documents of the RAG corpus (laudo pt_aneel_rag,
    crítica 8)."""
    best: dict[str, tuple] = {}
    unmatched: list[str] = []
    # Sorted, so the result never depends on set order (string hashing is
    # randomized per process).
    for doc_id in sorted(set(doc_ids)):
        m = _REVISION_ID.match(doc_id)
        if not m:
            if doc_id not in best:  # a base already seen keeps its newest revision
                best[doc_id] = ((), doc_id)
            unmatched.append(doc_id)
            continue
        key = (m["date"], _revision_key(m["rev"]))
        if m["base"] not in best or key > best[m["base"]][0]:
            best[m["base"]] = (key, doc_id)
    multi = [d for d in unmatched if not d.upper().startswith(("REN_", "REH_", "RES_"))]
    if multi:
        logger.warning("%d doc_id(s) without a revision suffix are kept whole, as one document each: %s",
                       len(multi), ", ".join(multi[:10]))
    return {doc_id for _, doc_id in best.values()}


def build_corpus(chunks: list[RegulatoryChunk], pack_chars: int = DEFAULT_PACK_CHARS,
                 vigentes_only: bool = False, doc_ids: set[str] | None = None,
                 latest_only: bool = False, table_pack_chars: int = 0, markers: bool = False,
                 remissoes: bool = False) -> list[dict]:
    if latest_only:
        latest = latest_revision_ids(c.doc_id for c in chunks)
        doc_ids = latest if doc_ids is None else doc_ids & latest
    by_doc: dict[str, list[RegulatoryChunk]] = {}
    for c in chunks:  # chunker output is in document order; keep it
        if doc_ids is not None and c.doc_id not in doc_ids:
            continue
        if vigentes_only and c.status_vigencia != "vigente":
            continue
        if not c.texto.strip():
            continue
        by_doc.setdefault(c.doc_id, []).append(c)
    return [build_document(doc, cs, pack_chars, table_pack_chars, markers, remissoes)
            for doc, cs in by_doc.items()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", required=True, help="JSONL from python -m src.ontodisco.chunking")
    parser.add_argument("--output", required=True, help="Corpus JSON for extract_triplets / filter")
    parser.add_argument("--config", help="Pipeline YAML; its extraction.max_chars / table_max_chars are the "
                                         "defaults of --pack-chars / --table-pack-chars")
    parser.add_argument("--pack-chars", type=int, help="Window budget (context + body); <=0: one chunk per window")
    parser.add_argument("--table-pack-chars", type=int,
                        help="Smaller budget for a window holding a table chunk, e.g. 3000 (default: "
                             "extraction.table_max_chars of --config, else none); <=0: no separate limit")
    parser.add_argument("--vigentes-only", action="store_true",
                        help="Drop chunks whose status_vigencia is revogado or redacao_alterada")
    parser.add_argument("--latest-revision-only", action="store_true",
                        help="Keep only the newest revision of each PRODIST module / PRORET submodule "
                             "(by the date and revision in the doc_id); combine with --vigentes-only")
    parser.add_argument("--doc-ids", help="Comma-separated doc_ids to keep (e.g. only the latest revisions)")
    parser.add_argument("--marcadores-dispositivo", action=argparse.BooleanOptionalAction, default=None,
                        help="Precede each chunk with a [[Dn]] line for per-device provenance "
                             "(default: provenance.per_dispositivo of --config, else off)")
    parser.add_argument("--remissoes", action=argparse.BooleanOptionalAction, default=None,
                        help="Carry each chunk's resolved remissões (and hierarquia) in meta and Context "
                             "(default: provenance.remissoes of --config, else off)")
    parser.add_argument("--resolver-remissoes", action=argparse.BooleanOptionalAction, default=None,
                        help="Carry each chunk's resolved remissões in meta only (no Context line), so the "
                             "extraction resolves bare references deterministically (D12; default: "
                             "provenance.resolver_remissoes of --config, else off)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pack, table_pack, markers = args.pack_chars, args.table_pack_chars, args.marcadores_dispositivo
    rems, resolver = args.remissoes, args.resolver_remissoes
    if args.config and (pack is None or table_pack is None or markers is None or rems is None or resolver is None):
        from src.ontodisco.core.pipeline import load_config

        cfg = load_config(args.config)
        extraction = cfg.extraction
        if markers is None:
            markers = cfg.provenance.per_dispositivo
        if rems is None:
            rems = cfg.provenance.remissoes
        if resolver is None:
            resolver = cfg.provenance.resolver_remissoes
        if pack is None:
            pack = extraction.max_chars
        if table_pack is None:
            table_pack = extraction.table_max_chars
    if pack is None:
        pack = DEFAULT_PACK_CHARS
    if table_pack is None or table_pack < 0:
        table_pack = 0  # no separate limit
    keep = {d.strip() for d in args.doc_ids.split(",") if d.strip()} if args.doc_ids else None
    chunks = read_chunks(Path(args.chunks))
    corpus = build_corpus(chunks, pack, args.vigentes_only, keep,
                          latest_only=args.latest_revision_only, table_pack_chars=table_pack,
                          markers=bool(markers), remissoes=bool(rems))
    if resolver and not rems:
        anexar_remissoes(corpus, chunks)
    if keep and (missing := keep - {d["id"] for d in corpus}):
        logger.warning("doc_ids sem chunks: %s", sorted(missing))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    n_windows = sum(len(d["windows"]) for d in corpus)
    logger.info("%d documentos, %d janelas (pack_chars=%d, table_pack_chars=%d) -> %s",
                len(corpus), n_windows, pack, table_pack, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
