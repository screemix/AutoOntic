r"""
Unified Step 0 -- Typed Triplet Extraction over any preprocessed dataset
=========================================================================

The corpus-level Step 0 driver for EVERY dataset in the unified
preprocessed format -- one JSON dict

    {sample_id: [paragraph_text, ...]}

produced by datasets/dataset_preprocessing/unified_preprocess.py.

  - sample_id is the dict key VERBATIM (a MuSiQue question id, a clinrecs
    cr_id, a Text2KGBench sentence id, a MINE essay id, a BIE item index,
    ...). Keys are always strings (JSON object keys), including BIE's item
    indices.
  - source_text_id duplicates sample_id: a sample has one source (its
    paragraph list), so the sample IS the source text.
  - source_chunk_id is "{sample_id}::{source_text_id}::{chunk_idx}" with
    chunk_idx the paragraph position inside the list -- the resumability
    key. The format is byte-compatible with the per-dataset scripts'
    output, so their results and this script's are interchangeable and
    resumable against each other.

Extraction runs CONCURRENTLY (--max-workers, default 4). Each worker thread
gets its OWN LLMTripletExtractor instance rather than sharing one:
extract_triplets_from_text()'s retry bookkeeping (_refine_attempt /
_prev_error) is per-instance, read-modify-write, and not guarded by a lock.
Per-instance token/cost counters are summed across all worker extractors at 
the end instead.

Resumable per chunk: re-running skips chunks whose source_chunk_id is
already in --output. This doubles as the retry mechanism -- failed chunks
contribute nothing and are not marked done, so re-running retries exactly
them.

--limit counts SAMPLES, not chunks (a pilot slice is more useful at sample
granularity).

Usage (run from the repository root):
    # Pilot run on the checked-in MuSiQue-200 preprocessed file
    python -m scripts.unified_extract_triplets \
        --input datasets/musique_200_test_preprocessed.json \
        --output data/musique_initial_triplets.jsonl \
        --config configs/musique_qwen38flash.yaml \
        --limit 2

    # Full run (all 200 questions)
    python -m scripts.unified_extract_triplets \
        --input datasets/musique_200_test_preprocessed.json \
        --output data/musique_initial_triplets.jsonl \
        --config configs/musique_qwen38flash.yaml

    # Any other dataset: preprocess first (unified_preprocess.py), then
    # extract with that dataset's usual config:
    python datasets/dataset_preprocessing/unified_preprocess.py -d clinrecs
    python -m scripts.unified_extract_triplets \
        --input data/clinrecs_chunked_preprocessed.json \
        --output data/clinrecs_triplets.jsonl \
        --config configs/clinrecs_config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.ontodisco.pipeline import load_config
from src.ontodisco.utils.openai_utils import LLMTripletExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("unified_extract_triplets")


def _default_output_path(input_path: Path) -> Path:
    """<input_stem>_triplets.jsonl next to the preprocessed input -- the same
    next-to-input convention as unified_preprocess.py's
    <input_stem>_preprocessed.json."""
    return input_path.with_name(f"{input_path.stem}_triplets.jsonl")


def _load_chunks(path: str, limit: int | None = None) -> list[dict]:
    """Flatten a unified preprocessed file {sample_id: [paragraph_text, ...]}
    (see datasets/dataset_preprocessing/unified_preprocess.py) into one chunk
    record per paragraph:
    {sample_id, source_text_id, chunk_idx, text}.
    """
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if not isinstance(dataset, dict):
        raise ValueError(
            f"{path}: expected a JSON dict of {{sample_id: [paragraph_text, ...]}}, "
            f"got {type(dataset).__name__}. Run datasets/dataset_preprocessing/"
            f"unified_preprocess.py --dataset <name> first."
        )

    chunks: list[dict] = []
    samples_seen = 0
    for sample_id, paragraphs in dataset.items():
        if limit is not None and samples_seen >= limit:
            break
        samples_seen += 1
        # The preprocessed file holds bare paragraph strings in a list; accept
        # a lone string or {paragraph_text: ...} / {text: ...} dict entries
        # too rather than crashing on a hand-edited variant.
        if isinstance(paragraphs, str):
            texts = [paragraphs]
        elif isinstance(paragraphs, list):
            texts = paragraphs
        else:
            raise ValueError(
                f"{path}: sample {sample_id!r} must map to a list of paragraph "
                f"strings, got {type(paragraphs).__name__}."
            )
        for chunk_idx, para in enumerate(texts):
            if isinstance(para, dict):
                para = para.get("paragraph_text", para.get("text", ""))
            # chunk_idx stays at the paragraph's position in the ORIGINAL list
            # even when a blank entry is skipped, so resume keys are stable.
            if not isinstance(para, str) or not para.strip():
                continue
            chunks.append({
                "sample_id": sample_id,
                "source_text_id": sample_id,
                "chunk_idx": chunk_idx,
                "text": para,
            })
    logger.info("Loaded %d extraction chunks from %d sample(s) of %s",
                len(chunks), samples_seen, path)
    return chunks


def _chunk_id(rec: dict) -> str:
    return f"{rec.get('sample_id', '')}::{rec.get('source_text_id', '')}::{rec.get('chunk_idx', '')}"


def _get_ready_samples(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "source_chunk_id" in row:
                done.add(row["source_chunk_id"])
    return done


def _extract_one(record: dict, get_extractor) -> tuple[str, list[dict] | None, str | None]:
    """Returns (chunk_id, triplets, error_reason). Triplets is None iff
    error_reason is set. get_extractor is called HERE, on the worker thread
    that actually runs this function."""
    extractor = get_extractor()
    chunk_id = _chunk_id(record)
    text = record.get("text", "")
    # LLMTripletExtractor tracks retry state (_refine_attempt / _prev_error)
    # at the INSTANCE level, not per-call -- without this reset, chunk N's
    # system prompt gets a fabricated "(Previous attempt #N-1 failed with
    # error: ...)" tacked on from chunk N-1's history. Safe here because each
    # thread has its OWN extractor.
    extractor.reset_error_state()
    try:
        result = extractor.extract_triplets_from_text(text)
    except Exception:
        logger.exception("Extraction failed for chunk %s, skipping", chunk_id)
        return chunk_id, None, "extraction_failed"

    # Not every model wraps its output in {"triplets": [...]} the way the
    # prompt asks -- some models return a bare JSON list instead (observed
    # with Qwen3).
    # Accept either shape rather than silently losing every triplet.
    if isinstance(result, dict) and "triplets" in result:
        triplets = result["triplets"]
    elif isinstance(result, list):
        triplets = result
    else:
        logger.warning("Chunk %s: unparseable extraction response, skipping", chunk_id)
        return chunk_id, None, "unparseable"

    return chunk_id, [t for t in triplets if isinstance(t, dict)], None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", "-i", required=True,
                        help="unified preprocessed JSON file "
                             "{sample_id: [paragraph_text, ...]} -- the output of "
                             "datasets/dataset_preprocessing/unified_preprocess.py")
    parser.add_argument("--output", "-o", default=None,
                        help="output JSONL (defaults to <input_stem>_triplets.jsonl "
                             "next to --input)")
    parser.add_argument("--config", required=True,
                        help="Pipeline YAML config to read the LLM client settings from "
                             "(model / api_key_env / base_url / proxy_key_env / extra_body). "
                             "Required -- there is no universal default across datasets, and "
                             "a wrong model here is an expensive surprise.")
    parser.add_argument("--dataset", default=None,
                        help="optional dataset name (e.g. a unified_preprocess.py registry "
                             "name: mine, clinrecs, ...) tagged onto every triplet as "
                             "source_dataset -- useful for combined multi-dataset files")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="concurrent chunk extractions (each worker thread gets its own "
                             "extractor instance -- see module docstring)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N SAMPLES (not chunks) -- worth "
                             "sanity-checking on a small slice before a full run")
    parser.add_argument("--en", action="store_true",
                        help="use English prompts regardless of the config language")
    args = parser.parse_args()

    config = load_config(args.config)
    api_key = os.environ.get(config.llm.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {config.llm.api_key_env!r} is not set")
    proxy = os.environ.get(config.llm.proxy_key_env) if config.llm.proxy_key_env else None
    if config.llm.proxy_key_env and not proxy:
        logger.warning(
            "config.llm.proxy_key_env=%r is set but that environment variable is empty -- "
            "proceeding without a proxy", config.llm.proxy_key_env,
        )

    language = "en" if args.en else config.language

    thread_local = threading.local()
    all_extractors: list[LLMTripletExtractor] = []
    extractors_lock = threading.Lock()

    def get_extractor() -> LLMTripletExtractor:
        ext = getattr(thread_local, "extractor", None)
        if ext is None:
            ext = LLMTripletExtractor(api_key=api_key, model=config.llm.model,
                                       base_url=config.llm.base_url, proxy=proxy,
                                       language=language,
                                       extra_body=config.llm.extra_body)
            thread_local.extractor = ext
            with extractors_lock:
                all_extractors.append(ext)
        return ext

    input_path = Path(args.input)
    try:
        records = _load_chunks(str(input_path), limit=args.limit)
    except (OSError, ValueError) as exc:
        # OSError: file missing/unreadable. ValueError: bad JSON
        # (json.JSONDecodeError is a ValueError subclass) and the shape
        # checks in _load_chunks.
        logger.error("Failed to load preprocessed input '%s': %r", input_path, exc)
        sys.exit(1)

    output_path = Path(args.output) if args.output else _default_output_path(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _get_ready_samples(output_path)
    todo = [r for r in records if _chunk_id(r) not in done_ids]
    if done_ids:
        logger.info("Resuming: %d/%d chunks already extracted, %d remaining",
                    len(done_ids), len(records), len(todo))

    num_triplets_written = 0
    num_failed = 0
    write_lock = threading.Lock()

    with open(output_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(_extract_one, record, get_extractor): record
                       for record in todo}
            completed = 0
            for future in as_completed(futures):
                record = futures[future]
                chunk_id, triplets, error = future.result()
                completed += 1
                if error is not None:
                    num_failed += 1
                else:
                    with write_lock:
                        for triplet in triplets:
                            triplet["sample_id"] = record["sample_id"]
                            triplet["source_text_id"] = record["source_text_id"]
                            triplet["source_chunk_id"] = chunk_id
                            if args.dataset:
                                triplet["source_dataset"] = args.dataset
                            out_f.write(json.dumps(triplet, ensure_ascii=False) + "\n")
                        out_f.flush()
                    num_triplets_written += len(triplets)
                if completed % 25 == 0 or completed == len(todo):
                    logger.info("Extracted %d/%d chunks (%d triplets so far, %d failed)",
                                completed, len(todo), num_triplets_written, num_failed)

    total_prompt = sum(e.calculate_used_tokens()[0] for e in all_extractors)
    total_completion = sum(e.calculate_used_tokens()[1] for e in all_extractors)
    total_cost = sum(e.calculate_cost() for e in all_extractors)
    logger.info(
        "Done. %d triplets written to %s. %d chunks failed. Tokens: prompt=%d completion=%d cost=$%.4f",
        num_triplets_written, output_path, num_failed, total_prompt, total_completion, total_cost,
    )


if __name__ == "__main__":
    main()
