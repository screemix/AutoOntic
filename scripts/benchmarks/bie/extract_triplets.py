"""
Step 0 -- Typed Triplet Extraction over the BIE biomedical NER benchmark
==========================================================================

Uses the MINE/custom-document extraction contract, chunk budget, retries and
transactional <output>.state.sqlite3 resume checkpoint, with BIE-specific
passage unwrapping, stable source_item_id and source_task_name tags.

Source file shape: a JSON file whose top-level value is a ONE-ELEMENT list
wrapping the real list of 33998 items, each:
    {"task_name": "aimed", "text": "# This is the text to analyze\\ntext = \"...\"\\n\\n# ...",
     "labels": "[\\n    Gene_or_Genome(span=\"Cdk2\"), ...]"}
"text" is itself a code-completion-style prompt wrapping the real passage --
_extract_passage() pulls out just the quoted string between `text = "` and the
following `"\\n\\n#` so our own extraction prompt sees the raw biomedical text,
not the wrapping fixture. "labels" is pre-existing NER span annotations (entity
+ coarse type only, no relations) -- unused here; Step 0 extracts full
subject/relation/object triplets from scratch, same as the MINE driver.

Supports a task-stratified pilot sample (--sample-per-task) instead of the full
33998 items, since a first full run's cost/time is unknown up front -- see the
chat this was built from: a single gpt-oss call took 37.8s for one 1.2KB
passage, and even short passages can run long due to gpt-oss's reasoning-token
verbosity, making a blind full run a multi-week commitment.

Usage:
    # Pilot: 3 items from each of the 29 tasks (~87 items)
    python -m scripts.benchmarks.bie.extract_triplets \\
        --source data/raw/bie/BIE_test_extracted.json \\
        --output data/processed/bie/triplets_pilot.jsonl \\
        --config configs/experiments/mine_gptoss.yaml \\
        --sample-per-task 3

    # Full run (all 33998 items) -- only after the pilot's density/cost/time
    # numbers are in hand and scope is confirmed:
    python -m scripts.benchmarks.bie.extract_triplets \\
        --source data/raw/bie/BIE_test_extracted.json \\
        --output data/processed/bie/triplets.jsonl \\
        --config configs/experiments/mine_gptoss.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re

from src.ontodisco.corpus.corpus_extraction import Document, add_extraction_options, run_driver
from src.ontodisco.paths import CONFIGS_DIR, processed, raw

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_TEXT_RE = re.compile(r'text = "(.*?)"\n\n#', re.DOTALL)


def _extract_passage(wrapped: str) -> str:
    m = _TEXT_RE.search(wrapped)
    return m.group(1) if m else wrapped


def _load_items(source_path: str) -> list[dict]:
    with open(source_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Top level is a 1-element list wrapping the real list of items.
    return data[0] if isinstance(data, list) and len(data) == 1 and isinstance(data[0], list) else data


def _select_items(items: list[dict], sample_per_task: int | None, seed: int) -> list[dict]:
    # Assign IDs by original source position regardless of sampling.
    indexed = [{"_item_id": idx, **item} for idx, item in enumerate(items)]
    if not sample_per_task:
        return indexed
    if sample_per_task < 0:
        raise ValueError("--sample-per-task must be nonnegative")
    rng = random.Random(seed)
    by_task: dict[str, list[dict]] = {}
    for item in indexed:
        by_task.setdefault(item.get("task_name", "unknown"), []).append(item)
    selected: list[dict] = []
    for task_items in by_task.values():
        selected.extend(rng.sample(task_items, min(sample_per_task, len(task_items))))
    selected.sort(key=lambda it: it["_item_id"])
    return selected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(raw("bie", "BIE_test_extracted.json")))
    parser.add_argument("--output", default=str(processed("bie")))
    parser.add_argument("--config", default=str(CONFIGS_DIR / "experiments/mine_gptoss.yaml"),
                         help="Pipeline YAML config to read the LLM client settings from.")
    parser.add_argument("--sample-per-task", type=int, default=None,
                         help="If set, sample this many items per task_name (task-stratified pilot) "
                              "instead of processing the full item list.")
    parser.add_argument("--sample-seed", type=int, default=0)
    add_extraction_options(parser)
    args = parser.parse_args(argv)

    all_items = _load_items(args.source)
    items = _select_items(all_items, args.sample_per_task, args.sample_seed)
    logger.info("Loaded %d items from %s (%d selected%s)",
                len(all_items), args.source, len(items),
                f", stratified {args.sample_per_task}/task" if args.sample_per_task else "")

    documents = (Document(it["_item_id"], _extract_passage(it["text"]),
                          {"source_task_name": it.get("task_name", "unknown")}) for it in items)
    return run_driver(args, documents, "source_item_id")


if __name__ == "__main__":
    raise SystemExit(main())
