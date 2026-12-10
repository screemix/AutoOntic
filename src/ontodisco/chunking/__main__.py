"""Structural chunking of the ANEEL PDFs into self-sufficient chunks.

    python -m src.ontodisco.chunking --input data/raw --output data/interim/pt_aneel_rag/chunks.jsonl
    python -m src.ontodisco.chunking --input <acervo>/rag/docs --output output/audit/rag_md/chunks_md.jsonl

``--input`` is a PDF, a cleaned Markdown file with YAML front matter (see
``extract_md``), or a directory: PDFs directly inside it or, when it has none,
every ``*.md`` below it.

Writes four audit reports to ``--audit-dir`` (default ``output/audit/<corpus>``, where
``<corpus>`` is the folder of ``--output``; an ``--output`` already under ``output/audit``
keeps its reports beside it), each prefixed with the stem of ``--output`` so two runs never
overwrite each other: ``<stem>.paginas_sem_ocr.json`` (pages without a text layer, never
processed silently), ``<stem>.campos_nulos.json`` (why a metadata field is null),
``<stem>.tabelas.json`` (table recovery per table) and ``<stem>.fidelidade.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.ontodisco.chunking.chunker import Assembler
from src.ontodisco.chunking.extract import load_source
from src.ontodisco.chunking.extract_md import load_md_source, read_front_matter
from src.ontodisco.chunking.audit.fidelity import check
from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.chunking.structure import parse
from src.ontodisco.chunking.tables import find_md_tables, find_tables
from src.ontodisco.logging_config import add_log_argument, add_log_file, log_path
from src.ontodisco.paths import AUDIT_DIR, audit_dir

logger = logging.getLogger(__name__)


def chunk_pdf(path: Path, pdftotext: str = "pdftotext"):
    src = load_source(path, pdftotext)
    return chunk_source(src)


def chunk_md(path: Path):
    return chunk_source(load_md_source(path))


def chunk_source(src):
    tables = find_md_tables(src) if src.fonte == "md" else find_tables(src)
    parsed = parse(src, tables)
    chunks = Assembler(parsed).run()
    return src, parsed, chunks


def default_audit_dir(out: Path) -> Path:
    """``output/audit/<folder of out>``, or the folder of ``out`` when it already is under AUDIT_DIR."""
    folder = out.resolve().parent
    audit_root = AUDIT_DIR.resolve()
    if folder == audit_root or audit_root in folder.parents:
        return folder
    return audit_dir(folder.name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="PDF or .md file, or directory")
    parser.add_argument("--output", required=True, help="JSONL of chunks")
    parser.add_argument("--audit-dir", default=None,
                        help="where the 4 audit reports go (default: output/audit/<folder of --output>)")
    parser.add_argument("--pdftotext", default="pdftotext")
    add_log_argument(parser, "chunks")
    parser.add_argument("--only-latest", action="store_true",
                        help=".md: only documents with 'ultima_revisao_no_acervo: true' in the front matter")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = log_path(args.log, Path(args.output).resolve().parent.name, "chunks")
    if log:
        add_log_file(log)
    root = Path(args.input)
    if root.is_dir():
        paths = sorted(root.glob("*.pdf")) or sorted(root.rglob("*.md"))
    else:
        paths = [root]
    if args.only_latest:
        paths = [p for p in paths if p.suffix.lower() != ".md" or read_front_matter(p).get("ultima_revisao_no_acervo")]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_chunks: list[RegulatoryChunk] = []
    no_text, nulls, tables, fidelity = {}, {}, {}, {}
    for path in paths:
        if path.suffix.lower() == ".md":
            src, parsed, chunks = chunk_md(path)
        else:
            src, parsed, chunks = chunk_pdf(path, args.pdftotext)
        doc = src.meta.doc_id
        missing = src.pages_without_text
        if missing:
            logger.warning("%s: %d página(s) sem camada de texto (requer OCR, não processadas): %s",
                           path.name, len(missing), missing)
        no_text[doc] = {"arquivo": path.name, "paginas_total": len(src.pages), "paginas_sem_texto": missing}
        nulls[doc] = src.meta.nulos
        tables[doc] = [{"tabela": t.number, "legenda": t.caption, "paginas": [t.page_start, t.page_end],
                        "modo": t.mode, "sobreposicao_raw_layout": t.overlap, "avisos": t.warnings}
                       for t in parsed.tables]
        fidelity[doc] = check(parsed, chunks)
        all_chunks += chunks
        fid = fidelity[doc]
        logger.info("%s: %d chunks, fidelidade sequencial=%s", doc, len(chunks), fid["sequencia_identica"])
        if not fid["sequencia_identica"]:
            first = fid["diff"][0] if fid["diff"] else {}
            log = logger.info if fid["sequencia_equivalente"] else logger.warning
            log("%s: divergências %s; primeira na palavra %s da fonte (chunk %s, %s): fonte=%r chunks=%r",
                doc, fid["divergencias_por_classe"], first.get("pos_palavra_fonte"), first.get("chunk_id"),
                first.get("classe"), first.get("fonte", "")[:120], first.get("chunks", "")[:120])
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for c in all_chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    audit = Path(args.audit_dir) if args.audit_dir else default_audit_dir(out)
    audit.mkdir(parents=True, exist_ok=True)
    for name, data in (("paginas_sem_ocr.json", no_text), ("campos_nulos.json", nulls),
                       ("tabelas.json", tables), ("fidelidade.json", fidelity)):
        (audit / f"{out.stem}.{name}").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("%d chunks -> %s (audit reports: %s/%s.*.json)", len(all_chunks), out, audit, out.stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
