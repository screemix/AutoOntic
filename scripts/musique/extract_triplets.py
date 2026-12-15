r"""
Step 0 -- Typed Triplet Extraction over the MuSiQue-200 context paragraphs
==========================================================================

Mirror of scripts/clinrecs/extract_triplets.py for the preprocessed MuSiQue
corpus: datasets/musique_200_test_preprocessed.json, a JSON DICT of
    {sample_id: [paragraph_text, ...]}
(produced by datasets/dataset_preprocessing/preprocess_dataset.py's
convert_musique_200_dataset, 200 questions x ~20 paragraphs each). Each
paragraph of a question is one extraction chunk; every extracted raw triplet
keeps the standard schema (subject, subject_type, relation, object,
object_type, qualifiers) exactly as produced by
LLMTripletExtractor.extract_triplets_from_text() -- nothing renamed or
restructured -- tagged additionally with sample_id, source_text_id and
source_chunk_id for provenance, following the clinrecs convention:
  - sample_id is the MuSiQue question id (the dict key, e.g.
    "2hop__121145_561444"). scripts/musique_qa_eval/run_qa_eval.py groups
    raw triplets by exactly this key to rebuild per-sample subgraphs, so the
    ids here must stay verbatim dict keys.
  - source_text_id duplicates sample_id: a MuSiQue sample has one source
    (its paragraph list), so the sample IS the source text.
  - source_chunk_id is "{sample_id}::{source_text_id}::{chunk_idx}" with
    chunk_idx the paragraph position inside the list -- the resumability key.
These extra keys are harmless downstream: src/ontodisco/pipeline.py only
ever reads subject/subject_type/relation/object/object_type, and
scripts/export_refined_triplets.py's PROVENANCE_HINTS preserves them on
export.

Extraction runs CONCURRENTLY (--max-workers, default 4) -- ~4k chunks is
too slow sequentially. Each worker thread gets its OWN LLMTripletExtractor
instance rather than sharing one: extract_triplets_from_text()'s retry
bookkeeping (_refine_attempt / _prev_error) is per-instance and not safe to
share across threads (same reasoning as scripts/clinrecs/extract_triplets.py
and scripts/text2kgbench_eval/extract_triplets.py).

NOTE: paragraphs are NOT deduplicated across questions -- ~20% of the ~4k
paragraphs recur in more than one question's context. Every
(sample_id, chunk_idx) pair is extracted separately on purpose, so each
sample's subgraph is complete for run_qa_eval.py without a post-hoc fan-out
step.

Usage:
    # Pilot run first -- ~20 LLM calls per question.
    python -m scripts.musique.extract_triplets \
        --input datasets/musique_200_test_preprocessed.json \
        --output data/musique_initial_triplets.jsonl \
        --config configs/musique_qwen38flash.yaml \
        --limit 2

    # Full run (all 200 questions)
    python -m scripts.musique.extract_triplets \
        --input datasets/musique_200_test_preprocessed.json \
        --output data/musique_initial_triplets.jsonl \
        --config configs/musique_qwen38flash.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.ontodisco.pipeline import load_config
from src.ontodisco.utils.openai_utils import LLMTripletExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _load_chunks(path: str, limit: int | None = None) -> list[dict]:
    """Flatten the preprocessed MuSiQue dict {sample_id: [paragraph_text, ...]}
    into one chunk record per paragraph:
    {sample_id, source_text_id, chunk_idx, text}.
    --limit counts QUESTIONS (samples), not chunks -- a pilot slice is more
    useful at sample granularity (~20 paragraphs per question)."""
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if not isinstance(dataset, dict):
        raise ValueError(
            f"{path}: expected a JSON dict of {{sample_id: [paragraph_text, ...]}}, "
            f"got {type(dataset).__name__}. Run datasets/dataset_preprocessing/"
            f"preprocess_dataset.py --preprocessing musique200 first."
        )

    chunks: list[dict] = []
    samples_seen = 0
    for sample_id, paragraphs in dataset.items():
        if limit is not None and samples_seen >= limit:
            break
        samples_seen += 1
        texts = [paragraphs] if isinstance(paragraphs, str) else paragraphs
        for chunk_idx, para in enumerate(texts):
            # The preprocessed file holds bare paragraph strings; accept a
            # {paragraph_text: ...} / {text: ...} dict too rather than crashing
            # on a hand-edited variant.
            if isinstance(para, dict):
                para = para.get("paragraph_text", para.get("text", ""))
            if not isinstance(para, str) or not para.strip():
                continue
            chunks.append({
                "sample_id": sample_id,
                "source_text_id": sample_id,
                "chunk_idx": chunk_idx,
                "text": para,
            })
    return chunks


def _chunk_id(rec: dict) -> str:
    return f"{rec.get('sample_id', '')}::{rec.get('source_text_id', '')}::{rec.get('chunk_idx', '')}"


def _already_done(output_path: Path) -> set[str]:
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
    """Returns (chunk_id, triplets, error_reason). triplets is None iff
    error_reason is set. get_extractor is called HERE, on the worker
    thread that actually runs this function -- calling it at the submit()
    call site instead would hand every task the same extractor instance
    (see scripts/text2kgbench_eval/extract_triplets.py for why that's
    wrong)."""
    extractor = get_extractor()
    chunk_id = _chunk_id(record)
    text = record.get("text", "")
    extractor.reset_error_state()
    try:
        result = extractor.extract_triplets_from_text(text)
    except Exception:
        logger.exception("Extraction failed for chunk %s, skipping", chunk_id)
        return chunk_id, None, "extraction_failed"

    # Not every model wraps its output in {"triplets": [...]} the way the
    # prompt asks -- some models return a bare JSON list instead (observed
    # with Qwen3, see scripts/text2kgbench_eval/extract_triplets.py).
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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="datasets/musique_200_test_preprocessed.json")
    parser.add_argument("--output", default="data/musique_initial_triplets.jsonl",
                        help="Raw triplets JSONL -- the default matches configs/musique_qwen38flash.yaml's "
                             "input_path and scripts/musique_qa_eval/run_qa_eval.py's --triplets.")
    parser.add_argument("--config", default="configs/musique_qwen38flash.yaml",
                        help="Pipeline YAML config to read the LLM client settings from "
                             "(model / api_key_env / base_url / proxy_key_env / extra_body).")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N QUESTIONS (samples, ~20 paragraphs each) "
                             "-- worth sanity-checking on a small slice before the full ~4k-chunk run.")
    parser.add_argument("--ru", action="store_true",
                        help="Use Russian prompts regardless of the config language.")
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

    language = "ru" if args.ru else config.language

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

    records = _load_chunks(args.input, limit=args.limit)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _already_done(output_path)
    todo = [r for r in records if _chunk_id(r) not in done_ids]
    if done_ids:
        logger.info("Resuming: %d/%d chunks already extracted, %d remaining",
                    len(done_ids), len(records), len(todo))

    num_triplets_written = 0
    num_failed = 0
    write_lock = threading.Lock()

    with open(output_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(_extract_one, record, get_extractor): record for record in todo}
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
                            triplet["sample_id"] = record.get("sample_id")
                            triplet["source_text_id"] = record.get("source_text_id")
                            triplet["source_chunk_id"] = chunk_id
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
