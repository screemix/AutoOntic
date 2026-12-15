r"""
Unified dataset preprocessing -- prepare a raw corpus for triplet extraction.


Convert it to the standard preprocessed format consumed downstream by the
triplet-extraction scripts,
{sample_id: [paragraph_text, ...]}
where the sample_id keys are kept verbatim so provenance survives.

Usage (run from the repository root):

    # Checked-in MuSiQue-200 test split, using its registered default input
    python datasets/dataset_preprocessing/unified_preprocess.py --dataset musique200

    # Any other dataset: point at its raw file (JSON or JSONL)
    python datasets/dataset_preprocessing/unified_preprocess.py -d hotpot \
        --input /path/to/hotpot_raw.json

    # Explicit output path
    python datasets/dataset_preprocessing/unified_preprocess.py -d musique \
        --input /path/to/musique_raw.jsonl -o /path/to/musique_preprocessed.json

    # clinrecs: JSONL chunk records in -> one sample per clinical record out
    python datasets/dataset_preprocessing/unified_preprocess.py -d clinrecs

    # Show every supported dataset and its default input
    python datasets/dataset_preprocessing/unified_preprocess.py --list

Adding a dataset: write a convert_<name> function (raw records ->
{sample_id: [paragraph_text, ...]}) and register it in DATASETS below.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("unified_preprocess")


# ---------------------------------------------------------------------------
# Conversions: raw dataset records -> {sample_id: [paragraph_text, ...]}
# ---------------------------------------------------------------------------

def convert_musique(raw: Any) -> dict:
    """Full MuSiQue: a .json/.jsonl list of records
    {"id": ..., "answerable": bool, "paragraphs": [{"paragraph_text": ...}, ...]}.

    Samples are keyed "<id>_<Answerable|Unanswerable>".
    """
    id2texts: dict = {}
    for elem in raw:
        answerable = "Answerable" if elem["answerable"] else "Unanswerable"
        texts = [item["paragraph_text"] for item in elem["paragraphs"]]
        id2texts[f"{elem['id']}_{answerable}"] = texts
    return id2texts


def convert_musique_200(raw: Any) -> dict:
    """MuSiQue-200 (e.g. datasets/musique_200_test.json): a .json object
    {"data": [{"id": ..., "paragraphs": [{"paragraph_text": ...}, ...]}, ...]}.

    Samples are keyed by the question id verbatim.
    """
    id2texts: dict = {}
    for elem in raw["data"]:
        texts = [item["paragraph_text"] for item in elem["paragraphs"]]
        id2texts[elem["id"]] = texts
    return id2texts


def convert_edgar(raw: Any) -> dict:
    """EDGAR: a list of records that are already {document_id: text} dicts
    (possibly several pairs per record); all pairs are flattened into one
    flat mapping. Each document's text becomes a single-element paragraph
    list so every dataset shares the same {sample_id: [paragraph_text, ...]}
    shape (the legacy preprocess_dataset.py stored the bare string instead).
    """
    id2texts: dict = {}
    for elem in raw:
        for key, value in elem.items():
            id2texts[key] = value if isinstance(value, list) else [value]
    return id2texts


def convert_hotpot(raw: Any) -> dict:
    """HotpotQA: a list of records {"_id": ..., "context": [[title, [sentence, ...]], ...]}.

    Each context entry contributes its sentences joined into a single paragraph.
    """
    id2texts: dict = {}
    for elem in raw:
        texts = [" ".join(item[1]) for item in elem["context"]]
        id2texts[elem["_id"]] = texts
    return id2texts


def convert_clinrecs(raw: Any) -> dict:
    """clinrecs chunked corpus (data/clinrecs_chunked.jsonl): a JSONL list of
    chunk records {"cr_id": ..., "section_id": ..., "chunk_idx": ...,
    "text": ..., ...} 

    Each clinical record (cr_id) is one sample; all of its chunk texts become
    that sample's paragraph list, in the order the records appear in the input
    file (so chunks of the same section stay contiguous and in chunk order,
    as long as the file lists them contiguously).
    """
    id2texts: dict = {}
    for elem in raw:
        id2texts.setdefault(elem["cr_id"], []).append(elem["text"])
    return id2texts


# ---------------------------------------------------------------------------
# Helpers for the BIE wrapper format
# ---------------------------------------------------------------------------


_TEXT_RE = re.compile(r'text = "(.*?)"\n\n#', re.DOTALL)


def _extract_passage(wrapped: str) -> str:
    """Pull the real passage out of BIE's code-completion-style wrapper.
    Same regex and fallback as scripts/bie_benchmark/extract_triplets.py's
    _extract_passage: if the wrapper pattern is not found, the input is
    already clean text and is returned unchanged.
    """
    m = _TEXT_RE.search(wrapped)
    return m.group(1) if m else wrapped


def convert_bie(raw: Any) -> dict:
    """BIE biomedical NER benchmark (data/BIE_test_extracted.json): a JSON file
    whose top-level value is a ONE-ELEMENT list wrapping the real list of items
    {"task_name": ..., "text": "<code-completion-style prompt wrapping the
    passage>", "labels": ...}.

    Unwraps the top level and replaces each item's "text" with the real
    passage (see _extract_passage). Items carry no id field, so each one
    becomes a single-paragraph sample keyed by its zero-based position in the
    unwrapped list.
    Returns {str(item_index): [passage]}.
    """
    items = raw[0] if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list) else raw
    id2texts: dict = {}
    for idx, item in enumerate(items):
        id2texts[str(idx)] = [_extract_passage(item["text"])]
    return id2texts


def convert_mine(raw: Any) -> dict:
    """MINE essays (data/mine/essays.json, produced by
    scripts/mine_benchmark/download_mine.py): a JSON list of
    {"id": ..., "topic": ..., "content": ...} records.

    Each essay's content is split into paragraphs on blank lines ("\\n\\n");
    the FIRST paragraph is skipped and whitespace-only paragraphs are dropped.
    Returns {essay_id: [paragraph, ...]}.

    NOTE: an essay whose content is a single paragraph (no blank line) ends
    up with an empty paragraph list after the skip.
    """
    id2texts: dict = {}
    for essay in raw:
        paragraphs = [p for p in essay["content"].split("\n\n")[1:] if p.strip()]
        id2texts[essay["id"]] = paragraphs
    return id2texts


def convert_text2kgbench(raw: Any) -> dict:
    """Text2KGBench ground truth (data/text2kgbench/<source>/<ontology-id>/ground_truth.jsonl,
    produced by scripts/text2kgbench_eval/download_text2kgbench.py): a JSONL list
    of records, each one benchmark sentence with its gold triples.

    Each record contributes its "sent" as the sample text, keyed by the
    record's globally-unique "id" (e.g. "ont_2_music_test_1"). The gold
    triples are evaluation data, not corpus text, so they are not part of the
    preprocessed output (the judge eval reads ground_truth.jsonl directly).
    Returns {sentence_id: [sentence]}.

    NOTE: the data is per-ontology -- pass --input pointing at the domain you
    want (the registered default is the downloader's own default domain).
    """
    id2texts: dict = {}
    for record in raw:
        id2texts[record["id"]] = [record["sent"]]
    return id2texts


# ---------------------------------------------------------------------------
# Registry: short CLI name -> how to preprocess that dataset
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetSpec:
    """Everything the unified script needs to know about one dataset."""

    convert: Callable[[Any], dict]  # raw records -> {sample_id: [paragraph_text, ...]}
    default_input: str              # raw file used when --input is omitted
    description: str                # one-line summary shown by --list


DATASETS: dict[str, DatasetSpec] = {
    "musique": DatasetSpec(
        convert=convert_musique,
        default_input="datasets/data/musique_full_v1.0_train.jsonl",
        description="full MuSiQue train split (JSONL, answerable/unanswerable variants)",
    ),
    "musique200": DatasetSpec(
        convert=convert_musique_200,
        default_input="datasets/musique_200_test.json",
        description="MuSiQue-200 test split (checked-in JSON)",
    ),
    "edgar": DatasetSpec(
        convert=convert_edgar,
        default_input="datasets/edgar.json",
        description="EDGAR documents (records of {document_id: text} pairs)",
    ),
    "hotpot": DatasetSpec(
        convert=convert_hotpot,
        default_input="datasets/hotpot.json",
        description="HotpotQA (records with _id and context lists)",
    ),
    "clinrecs": DatasetSpec(
        convert=convert_clinrecs,
        default_input="data/clinrecs_chunked.jsonl",
        description="clinrecs chunked corpus: chunk texts grouped per clinical record (cr_id)",
    ),
    "bie": DatasetSpec(
        convert=convert_bie,
        default_input="data/BIE_test_extracted.json",
        description="BIE benchmark: passages extracted from wrapped prompts, keyed by item index",
    ),
    "mine": DatasetSpec(
        convert=convert_mine,
        default_input="data/mine/essays.json",
        description="MINE essays: content split into paragraphs per essay id",
    ),
    "text2kgbench": DatasetSpec(
        convert=convert_text2kgbench,
        # Matches download_text2kgbench.py's defaults (wikidata_tekgen/ont_2_music);
        # the data is per-ontology, so pass --input for other domains.
        default_input="data/text2kgbench/wikidata_tekgen/ont_2_music/ground_truth.jsonl",
        description="Text2KGBench ground truth: sentence id -> sentence (per ontology)",
    ),
}


# ---------------------------------------------------------------------------
# Loading / output helpers
# ---------------------------------------------------------------------------

def load_raw_dataset(path: Path) -> Any:
    """Load a raw dataset file: .json -> one JSON value,
    .jsonl -> list of one JSON object per line.
    """
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    if suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    raise ValueError(
        f"Unsupported dataset format '{path}': expected a .json or .jsonl file."
    )


def default_output_path(input_path: Path) -> Path:
    """<input_stem>_preprocessed.json next to the input file -- the location
    and naming convention used by the legacy preprocess_dataset.py.
    """
    return input_path.with_name(f"{input_path.stem}_preprocessed.json")


def log_registry() -> None:
    """Log the dataset registry table in a single call, so the rows stay
    under one timestamp instead of one timestamp per line."""
    lines = ["Supported datasets (short name -- default raw input):"]
    for name in sorted(DATASETS):
        spec = DATASETS[name]
        lines.append(f"  {name:<12} {spec.default_input:<55} {spec.description}")
    logger.info("%s", "\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", "-d", choices=sorted(DATASETS), default=None,
        help="short name of the dataset to preprocess (see --list)",
    )
    parser.add_argument(
        "--input", "-i", default=None,
        help="raw dataset file, .json or .jsonl "
             "(defaults to the dataset's registered input path)",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="output file (defaults to <input_stem>_preprocessed.json "
             "next to the input file)",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="list the supported datasets and exit",
    )
    args = parser.parse_args()

    if args.list:
        log_registry()
        return
    if args.dataset is None:
        parser.error("--dataset is required -- use --list to see the supported datasets")

    spec = DATASETS[args.dataset]
    input_path = Path(args.input) if args.input else Path(spec.default_input)
    if not input_path.is_file():
        logger.error(
            "Raw dataset not found: %s. Place the raw file there or pass --input <path>.",
            input_path,
        )
        sys.exit(1)

    logger.info("Loading raw dataset %s (dataset '%s')...", input_path, args.dataset)
    try:
        raw = load_raw_dataset(input_path)
    except ValueError as exc:
        # json.JSONDecodeError is a ValueError subclass; the .json/.jsonl
        # extension check also raises ValueError.
        logger.error(
            "Failed to load raw dataset '%s' from %s (expected a .json or "
            ".jsonl file containing valid JSON). Original error: %r",
            args.dataset, input_path, exc,
        )
        sys.exit(1)

    logger.info("Converting with %s()...", spec.convert.__name__)
    try:
        preprocessed = spec.convert(raw)
    except (KeyError, TypeError) as exc:
        logger.error(
            "Failed to convert '%s': the raw file does not match the expected "
            "format (see the docstring of %s). Original error: %r",
            args.dataset, spec.convert.__name__, exc,
        )
        sys.exit(1)
    if not preprocessed:
        logger.warning("The converted dataset is empty -- check the input file.")

    output_path = Path(args.output) if args.output else default_output_path(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(preprocessed, f, indent=4)
    logger.info("Wrote %d samples to %s", len(preprocessed), output_path)


if __name__ == "__main__":
    main()
