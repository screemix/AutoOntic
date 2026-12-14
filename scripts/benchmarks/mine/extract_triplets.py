"""
Step 0 -- Typed Triplet Extraction over a JSON document collection
==================================================================

Accepts a JSON array of {id, topic, content} records. The combined JSONL
contains only triplets; each carries source_essay_id, source_essay_topic,
source_chunk_id ("{id}::{index}"), index and source character offsets.
The adjacent <output>.state.sqlite3 stores atomic per-chunk results, including
empty ones. Keep it for resume; rerunning also restores a missing JSONL.
Use a new output for changed settings/source. Do not trust a legacy JSONL
from an interrupted extraction: its last row cannot prove chunk completion.

Usage:
    python -m scripts.benchmarks.mine.extract_triplets \\
        --essays data/raw/docs/documents.json \\
        --output data/processed/docs/triplets.jsonl \\
        --config configs/pt_aneel/pt.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.ontodisco.corpus.corpus_extraction import Document, add_extraction_options, run_driver, windows_from_json
from src.ontodisco.logging_config import add_log_argument, add_log_file, log_path
from src.ontodisco.paths import CONFIGS_DIR, processed, raw

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _document(e: dict) -> Document:
    """A record with ``windows`` (from ``src.ontodisco.chunking.to_corpus``)
    is extracted window by window; otherwise ``content`` is split by characters."""
    text = e.get("content") or ""
    windows = windows_from_json(text, e["windows"]) if e.get("windows") is not None else None
    return Document(e["id"], text, {"source_essay_topic": e.get("topic", "")}, windows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--essays", default=str(raw("mine", "essays.json")))
    parser.add_argument("--output", default=str(processed("mine")))
    parser.add_argument("--config", default=str(CONFIGS_DIR / "experiments/gpt_oss.yaml"),
                         help="Pipeline YAML config to read the LLM client settings from "
                              "(model / api_key_env / base_url / language / extraction).")
    add_extraction_options(parser)
    add_log_argument(parser, "extract")
    args = parser.parse_args(argv)
    log = log_path(args.log, Path(args.output).resolve().parent.name, "extract")
    if log:
        add_log_file(log)

    with open(args.essays, "r", encoding="utf-8") as f:
        essays = json.load(f)
    documents = (_document(e) for e in essays)
    return run_driver(args, documents, "source_essay_id")


if __name__ == "__main__":
    raise SystemExit(main())
