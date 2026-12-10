"""Score source-scoped, normalized (subject, relation, object) label matches.

Each distinct gold fact can match one prediction in the same source. Duplicate
predictions remain in the precision denominator; the first occurrence supplies
the type labels. Non-null source IDs from MINE, BIE, Text2KGBench and
document/sentence records must agree exactly (including string vs integer). A chunk ID alone is not a
source association.
On matched facts only, compare each annotated gold endpoint to the prediction
in that role. A lexical mismatch is not a judgment about semantic relatedness.
Qualifiers and gold's sentence-wide type inventory are not scored. All rates
with a zero denominator are null.

Use --export-essays FILE to create extractor input with the gold source IDs.
Score the resulting JSONL with --predictions FILE.

--semantic --config CFG adds an LLM-judged pass (prompts/<lang>/triple_match.txt):
every gold fact still unmatched after the exact pass is compared with the
same source's unconsumed predictions, so paraphrased relations ("localizado
em" vs "fica em") and swapped roles count. Each prediction matches at most
one gold fact. Judge call failures are reported apart from misses.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.ontodisco.paths import CONFIGS_DIR, REPO_ROOT
from src.ontodisco.dedup.dedup_base import normalize_label


SOURCE_FIELDS = ("source_essay_id", "source_item_id", "source_sentence_id", "sentence_id", "source_document_id")
ROLES = ("subject_type", "object_type")


def _label(value) -> str:
    return normalize_label(value) if isinstance(value, str) else ""


def _triple_key(triple: dict) -> tuple[str, str, str]:
    return (_label(triple.get("subject")), _label(triple.get("relation")), _label(triple.get("object")))


def _valid_id(value) -> bool:
    # bool and float compare equal to some ints in a Python dictionary.
    return type(value) is int or (isinstance(value, str) and bool(value.strip()))


def _gold_index(gold: dict):
    sources = set()
    facts = {}
    duplicates = 0
    sentences = gold.get("sentences") if isinstance(gold, dict) else None
    if not isinstance(sentences, list):
        raise ValueError("gold must contain a sentences array")
    for sentence in sentences:
        source = sentence.get("id") if isinstance(sentence, dict) else None
        if not _valid_id(source) or source in sources:
            raise ValueError(f"invalid or duplicate gold source ID: {source!r}")
        sources.add(source)
        triples = sentence.get("triples")
        if not isinstance(triples, list):
            raise ValueError(f"gold source {source!r} must contain a triples array")
        for triple in triples:
            if not isinstance(triple, dict):
                raise ValueError(f"gold triple in source {source!r} must be a JSON object")
            key = _triple_key(triple)
            if not all(key):
                raise ValueError(f"incomplete gold triple in source {source!r}: {key}")
            types = tuple(_label(triple.get(role)) for role in ROLES)
            if (source, key) in facts:
                if facts[source, key] != types:
                    raise ValueError(f"conflicting gold endpoint annotations for {(source, key)!r}")
                duplicates += 1
            facts[source, key] = types
    return sources, facts, duplicates


def _source(prediction: dict, sources: set):
    values = [prediction[f] for f in SOURCE_FIELDS if prediction.get(f) is not None]
    if not values:
        return None, "missing"
    if not all(_valid_id(v) for v in values):
        return None, "invalid"
    if len(set(values)) != 1:
        return None, "conflicting"
    if values[0] not in sources:
        return None, "unknown"
    return values[0], None


def _rate(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def score_gold(gold: dict, predictions: list[dict]) -> dict:
    """Evaluate extraction labels, not canonical entities, hierarchies or semantic correctness."""
    sources, facts, duplicate_gold = _gold_index(gold)
    seen = set()
    hits = 0
    duplicate_predictions = 0
    incomplete = 0
    rejected_sources = Counter()
    roles = {role: Counter() for role in ROLES}
    for i, prediction in enumerate(predictions, 1):
        if not isinstance(prediction, dict):
            raise ValueError(f"prediction {i} must be a JSON object")
        source, rejection = _source(prediction, sources)
        if rejection:
            rejected_sources[rejection] += 1
            continue
        key = _triple_key(prediction)
        if not all(key):
            incomplete += 1
            continue
        if (source, key) in seen:
            duplicate_predictions += 1
            continue
        seen.add((source, key))
        if (source, key) not in facts:
            continue
        hits += 1
        for role, expected in zip(ROLES, facts[source, key]):
            actual = _label(prediction.get(role))
            if not expected:
                roles[role]["unannotated_gold"] += 1
            elif not actual:
                roles[role]["missing_prediction"] += 1
            elif actual == expected:
                roles[role]["match"] += 1
            else:
                roles[role]["mismatch"] += 1

    totals = roles["subject_type"] + roles["object_type"]
    compared = totals["match"] + totals["mismatch"]
    return {
        "recall": _rate(hits, len(facts)),
        "precision": _rate(hits, len(predictions)),
        "n_gold": len(facts),
        "n_predicted": len(predictions),
        "n_matched_gold": hits,
        "n_duplicate_gold": duplicate_gold,
        "n_duplicate_predictions": duplicate_predictions,
        "n_incomplete_sourced_predictions": incomplete,
        "rejected_source_ids": {k: rejected_sources[k] for k in ("missing", "unknown", "invalid", "conflicting")},
        "type_label_mismatch_rate": _rate(totals["mismatch"], compared),
        "type_label_coverage": _rate(compared, compared + totals["missing_prediction"]),
        "n_compared_type_labels": compared,
        "type_labels_by_role": {
            role: {k: counts[k] for k in ("match", "mismatch", "missing_prediction", "unannotated_gold")}
            for role, counts in roles.items()
        },
    }


def score_gold_semantic(gold: dict, predictions: list[dict], matcher) -> dict:
    """Exact matches first, then ``matcher(gold_triple, candidates) -> {"match": i|None, ...}``
    over the remaining same-source predictions. Returns semantic recall/precision."""
    sources, facts, _ = _gold_index(gold)
    remaining: dict = {}
    for prediction in predictions:
        source, rejection = _source(prediction, sources) if isinstance(prediction, dict) else (None, "invalid")
        key = _triple_key(prediction) if not rejection else None
        if rejection or not all(key):
            continue
        bucket = remaining.setdefault(source, {})
        bucket.setdefault(key, prediction)  # duplicates collapse, as in score_gold
    exact = semantic = failures = 0
    inverse = 0
    unmatched = []
    for (source, key) in facts:
        bucket = remaining.get(source, {})
        if key in bucket:
            del bucket[key]
            exact += 1
        else:
            unmatched.append((source, key))
    for source, key in unmatched:
        bucket = remaining.get(source, {})
        if not bucket:
            continue
        candidates = list(bucket)
        try:
            verdict = matcher(key, candidates)
        except Exception:
            failures += 1
            continue
        index = verdict.get("match") if isinstance(verdict, dict) else None
        if isinstance(index, int) and 0 <= index < len(candidates):
            del bucket[candidates[index]]
            semantic += 1
            inverse += verdict.get("direction") == "inverse"
    hits = exact + semantic
    return {
        "semantic_recall": _rate(hits, len(facts)),
        "semantic_precision": _rate(hits, len(predictions)),
        "n_gold": len(facts),
        "n_predicted": len(predictions),
        "n_exact_matches": exact,
        "n_semantic_matches": semantic,
        "n_inverse_matches": inverse,
        "n_judge_failures": failures,
    }


def _llm_matcher(config_path: str):

    from src.ontodisco.core.pipeline import load_config
    from src.ontodisco.llm.openai_utils import LLMTripletExtractor

    config = load_config(config_path)
    from src.ontodisco.llm.llm_client import llm_client_kwargs

    try:
        client = LLMTripletExtractor(**llm_client_kwargs(config))
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    return lambda gold_key, candidates: client.match_triple_with_llm(*gold_key, candidates)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default=str(REPO_ROOT / "tests/fixtures/pt_gold.json"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--predictions", type=Path, help="Score this JSONL of predictions.")
    action.add_argument("--export-essays", type=Path, help="Write gold texts in MINE extractor input format.")
    parser.add_argument("--semantic", action="store_true", help="Add the LLM-judged matching pass.")
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pt_aneel/pt.yaml"), help="LLM settings for --semantic.")
    args = parser.parse_args()
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    if args.export_essays is not None:
        _gold_index(gold)
        docs = [{"id": s["id"], "topic": "", "content": s["text"]} for s in gold["sentences"]]
        args.export_essays.parent.mkdir(parents=True, exist_ok=True)
        args.export_essays.write_text(json.dumps(docs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    predictions = load_jsonl(args.predictions)
    report = score_gold(gold, predictions)
    if args.semantic:
        report["semantic"] = score_gold_semantic(gold, predictions, _llm_matcher(args.config))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    main()
