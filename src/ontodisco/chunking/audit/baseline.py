"""Etapa 3: run the CURRENT chunking (pdf_to_corpus + text_chunk.iter_chunks) on all PDFs.

Reproduces exactly what ``corpus_extraction.extract_documents`` feeds the
model: ``pdf_to_corpus.build_corpus`` (all versions) and
``iter_chunks(content, extraction.max_chars, extraction.overlap_chars)`` from
the ANEEL preset, with the provenance tags it attaches to each window.

    python -m src.ontodisco.chunking.audit.baseline --input data/raw \
        --config configs/pt_aneel/pt_aneel.yaml --output output/audit/pt_aneel/chunks_antes.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from src.ontodisco.paths import CONFIGS_DIR
from src.ontodisco.corpus import pdf_to_corpus as conv
from src.ontodisco.chunking.extract import count_tokens
from src.ontodisco.core.text_chunk import iter_chunks


def baseline_chunks(input_dir: Path, max_chars: int, overlap: int) -> list[dict]:
    sources = conv.select_versions([conv.parse_source(p) for p in sorted(input_dir.glob("*.pdf"))], "all")
    rows = []
    for record in conv.build_corpus(sources):
        for idx, chunk in enumerate(iter_chunks(record["content"], max_chars, overlap)):
            rows.append({
                "chunk_id": f"{record['id']}::{idx}",          # corpus_extraction.py:195
                "doc_id": record["id"],
                "source_essay_topic": record["topic"],         # extract_triplets.py:43
                "source_chunk_index": idx,
                "source_char_start": chunk.start,
                "source_char_end": chunk.end,
                "source_context_start": chunk.start - len(chunk.context),
                "context": chunk.context,
                "body": chunk.body,
                "n_tokens": count_tokens(chunk.context + chunk.body),
            })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pt_aneel/pt_aneel.yaml"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    extraction = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["extraction"]
    rows = baseline_chunks(Path(args.input), extraction["max_chars"], extraction["overlap_chars"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} chunks -> {out} (max_chars={extraction['max_chars']}, overlap={extraction['overlap_chars']})")
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    sys.exit(main())
