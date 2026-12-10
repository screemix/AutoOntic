"""Measure Portuguese HDBSCAN *candidate* quality, before LLM verification.

Each fixture pool is input to one production clustering call. Relation/type
vocabularies are separate. Entity pools model an exact-type pass or a
reconciliation pass over prescribed sibling-type survivors. The encoder sees
normalized "name type", not the verifier's "name [type]". Every pair within
a gold group is positive; every cross-group pair in that pool is negative.
For relations, inverse grammatical forms of the same underlying predicate
belong together: direction is resolved after candidate generation.

Select on calibration pools only. Relations/types maximize micro candidate-pair
F1, breaking ties by proximity to the original PT baseline, then the stricter
threshold. Entities maximize gold-pair recall (tp / gold), breaking ties by
fewer candidate pairs (tp+fp); the grid always includes 0.590 and 0.85.
Choices are frozen before holdout is scored. If entity holdout recall fails to
match the fixture baseline's gold-pair coverage, deploy 0.590 without
searching another threshold on holdout. This small, curated test does not run
later verifier-driven rounds, induce a hierarchy or estimate final
corpus/ontology quality.

    python -m scripts.tools.calibrate_embedding_thresholds --config configs/pt_aneel/pt.yaml

Output is JSON. Neither the config nor the model is trained/updated. Tested
with scikit-learn 1.9.1 and NumPy 2.3.5; with NumPy 2.5.5 the same sklearn
HDBSCAN can fail inside epsilon_search on branching cluster trees.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from src.ontodisco.paths import CONFIGS_DIR, REPO_ROOT
from src.ontodisco.dedup.entity_dedup import (
    ENTITY_EMBEDDING_TEXTS,
    _make_compound,
    _normalize_compound,
    _parse_compound,
    entity_embedding_text,
)
from src.ontodisco.core.pipeline import load_config
from src.ontodisco.dedup.dedup_base import ContrieverEmbedder, cluster_hdbscan, normalize_label

DEFAULT_PROBE = REPO_ROOT / "tests/fixtures/pt_embedding_probe.json"
TRACKS = ("relations", "types", "entities")
GRID = tuple(i / 100 for i in range(50, 100))
# Always compared for the entities track (baseline midpoints + current F1 pick).
ENTITY_ANCHORS = (0.590, 0.85)
ENTITY_FALLBACK_THRESHOLD = 0.590


@dataclass(frozen=True)
class Member:
    key: str             # normalized pipeline key, for sorting and deduplication
    name: str            # bare surface, for detecting cross-split leakage
    text: str            # passed to the actual encoder
    group: str           # annotated identity/concept


ENTITY_TEXT = "label_type"  # set by --entity-text (entity_dedup.entity_embedding_text)


def _member(track: str, surface, group: str) -> Member:
    if track == "entities":
        if not (isinstance(surface, list) and len(surface) == 2 and
                all(isinstance(s, str) and s.strip() for s in surface)):
            raise ValueError(f"{group}: expected a [name, canonical type label] pair")
        key = _normalize_compound(_make_compound(*surface))
        name, type_label = _parse_compound(key)
        return Member(key, name, entity_embedding_text(name, type_label, ENTITY_TEXT), group)
    if not isinstance(surface, str) or not surface.strip():
        raise ValueError(f"{group}: expected a nonempty surface label")
    key = normalize_label(surface)
    return Member(key, key, key, group)


def load_pools(probe: dict, track: str) -> dict[str, list[list[Member]]]:
    splits = {}
    seen_groups = set()
    seen_names = set()
    for split in ("calibration", "holdout"):
        pools = []
        keys = set()
        names = set()
        positives = negatives = 0
        for pool_name, groups in probe[split][track].items():
            if not isinstance(groups, dict) or not groups:
                raise ValueError(f"{split}/{track}/{pool_name}: expected a nonempty pool of gold groups")
            members = []
            for group, surfaces in groups.items():
                if group in seen_groups or not isinstance(surfaces, list) or not surfaces:
                    raise ValueError(f"{split}/{track}: repeated or empty gold group {group!r}")
                seen_groups.add(group)
                for surface in surfaces:
                    member = _member(track, surface, group)
                    if member.key in keys or member.name in seen_names:
                        raise ValueError(f"{split}/{track}: duplicate or leaked label {member.key!r}")
                    keys.add(member.key)
                    names.add(member.name)
                    members.append(member)
            for left, right in combinations(members, 2):
                if left.group == right.group:
                    positives += 1
                else:
                    negatives += 1
            pools.append(sorted(members, key=lambda member: member.key))
        if not positives or not negatives:
            raise ValueError(f"{split}/{track}: need both positive and negative in-pool pairs")
        seen_names.update(names)
        splits[split] = pools
    return splits


@dataclass
class EmbeddedPool:
    members: list[Member]
    vectors: np.ndarray


def _embed_pools(embedder, pools, batch_size):
    return [
        EmbeddedPool(pool, embedder.embed([m.text for m in pool], batch_size=batch_size))
        for pool in pools
    ]


def candidate_metrics(pools: list[EmbeddedPool], threshold: float) -> dict:
    tp = fp = fn = tn = largest = 0
    for pool in pools:
        labels = cluster_hdbscan(pool.vectors, threshold=threshold)
        largest = max(largest, max(Counter(labels).values()))
        for i, j in combinations(range(len(labels)), 2):
            positive = pool.members[i].group == pool.members[j].group
            candidate = labels[i] == labels[j]
            if candidate and positive:
                tp += 1
            elif candidate:
                fp += 1
            elif positive:
                fn += 1
            else:
                tn += 1
    return {
        "threshold": threshold, "n_surfaces": sum(len(pool.members) for pool in pools),
        "n_gold_pairs": tp + fn, "n_candidate_pairs": tp + fp, "largest_cluster": largest,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def recommend_threshold(
    calibration: list[EmbeddedPool],
    baseline: float,
    *,
    recall_first: bool = False,
) -> dict:
    """Choose using actual clustered candidate pairs, without access to holdout."""
    grid = {baseline, *GRID}
    if recall_first:
        grid.update(ENTITY_ANCHORS)
    scores = [candidate_metrics(calibration, t) for t in sorted(grid)]
    if recall_first:
        # Maximize gold-pair recall; on ties prefer fewer candidate pairs,
        # then the stricter (higher) threshold for a stable frozen choice.
        return max(
            scores,
            key=lambda s: (
                s["recall"] if s["recall"] is not None else -1.0,
                -(s["n_candidate_pairs"]),
                s["threshold"],
            ),
        )
    return max(
        scores,
        key=lambda s: (
            s["f1"] if s["f1"] is not None else -1.0,
            -round(abs(s["threshold"] - baseline), 12),
            s["threshold"],
        ),
    )


def _holdout_preserves_reference_coverage(holdout_selected: dict, holdout_baseline: dict) -> bool:
    """True when selected recovers at least as many gold pairs as the reference baseline."""
    selected_tp = holdout_selected["tp"]
    baseline_tp = holdout_baseline["tp"]
    selected_gold = holdout_selected["n_gold_pairs"]
    baseline_gold = holdout_baseline["n_gold_pairs"]
    if selected_gold != baseline_gold:
        raise ValueError("holdout gold-pair count must match between selected and baseline metrics")
    return selected_tp >= baseline_tp


def run_probe(probe, embedder, batch_size):
    report = {}
    for track in TRACKS:
        pools = load_pools(probe, track)
        baseline = probe["baseline_thresholds"][track]
        calibration = _embed_pools(embedder, pools["calibration"], batch_size)
        selected = recommend_threshold(
            calibration, baseline, recall_first=(track == "entities"),
        )
        held_out = _embed_pools(embedder, pools["holdout"], batch_size)
        holdout_selected = candidate_metrics(held_out, selected["threshold"])
        holdout_baseline = candidate_metrics(held_out, baseline)
        track_report = {
            "calibration_selected": selected,
            "holdout_selected": holdout_selected,
            "holdout_baseline": holdout_baseline,
        }
        if track == "entities":
            # Acceptance only: never retune from holdout. If coverage is lost,
            # deploy the predeclared 0.590 fallback.
            if _holdout_preserves_reference_coverage(holdout_selected, holdout_baseline):
                track_report["deployed"] = holdout_selected
                track_report["fell_back_to_baseline"] = False
            else:
                fallback = (
                    holdout_baseline
                    if abs(holdout_baseline["threshold"] - ENTITY_FALLBACK_THRESHOLD) < 1e-12
                    else candidate_metrics(held_out, ENTITY_FALLBACK_THRESHOLD)
                )
                track_report["deployed"] = fallback
                track_report["fell_back_to_baseline"] = True
        report[track] = track_report
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pt_aneel/pt.yaml"))
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument(
        "--model", nargs="+", default=None,
        help="One or more models to compare; default: embedding.contriever_model from the config.",
    )
    parser.add_argument("--pooling", default=None, help="Override pooling (mean | cls | last_token).")
    parser.add_argument("--prefix", default=None, help="Override the text prefix (\"\" for none).")
    parser.add_argument(
        "--entity-text", nargs="+", default=None, choices=list(ENTITY_EMBEDDING_TEXTS),
        help="Entity text forms to compare (default: entity_canonicalization.embedding_text of the config).",
    )
    args = parser.parse_args()
    global ENTITY_TEXT

    config = load_config(args.config)
    model_names = args.model or [config.embedding.contriever_model]
    pooling = args.pooling or config.embedding.pooling
    prefix = args.prefix if args.prefix is not None else config.embedding.prefix
    probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))
    forms = args.entity_text or [getattr(config.entity_canonicalization, "embedding_text", "label_type")]
    results = []
    for model_name in model_names:
        embedder = ContrieverEmbedder(
            model_name=model_name, device=config.embedding.device, pooling=pooling, prefix=prefix,
        )
        for form in forms:
            ENTITY_TEXT = form
            results.append({
                "model": model_name,
                "pooling": embedder.pooling,
                "prefix": embedder.prefix,
                "entity_text": form,
                "tracks": run_probe(probe, embedder, config.embedding.embed_batch_size),
            })
        del embedder
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2, allow_nan=False))

if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    main()
