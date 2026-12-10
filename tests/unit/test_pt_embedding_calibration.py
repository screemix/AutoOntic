import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.tools import calibrate_embedding_thresholds as probe
from src.ontodisco.dedup import entity_dedup


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pt_embedding_probe.json"


def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_uses_disjoint_pools_with_aliases_and_hard_negatives():
    for track in probe.TRACKS:
        pools = probe.load_pools(fixture(), track)
        train = [m for pool in pools["calibration"] for m in pool]
        test = [m for pool in pools["holdout"] for m in pool]
        assert {m.name for m in train}.isdisjoint(m.name for m in test)
        assert {m.group for m in train}.isdisjoint(m.group for m in test)
        for split_pools in pools.values():
            for pool in split_pools:
                assert 1 < len({m.group for m in pool}) < len(pool)


def test_inverse_relations_are_positive_candidates_before_direction_is_resolved():
    pools = probe.load_pools(fixture(), "relations")["holdout"]
    groups = {m.name: m.group for pool in pools for m in pool}
    assert groups["dirigiu o filme"] == groups["foi dirigido por"]
    assert groups["dirigiu o filme"] != groups["teve roteiro de"]


@pytest.mark.parametrize("bad_case", ["trivial alias", "same name across splits", "same gold concept"])
def test_leakage_and_aliases_already_collapsed_by_pipeline_are_rejected(bad_case):
    p = fixture()
    fit = next(iter(p["calibration"]["entities"].values()))
    test = next(iter(p["holdout"]["entities"].values()))
    group = next(iter(fit))
    name, typ = fit[group][0]
    if bad_case == "trivial alias":
        fit[group].append([f" {name.upper()} ", typ])
    elif bad_case == "same name across splits":
        next(iter(test.values())).append([name, "outro tipo"])
    else:
        test[group] = test.pop(next(iter(test)))
    with pytest.raises(ValueError, match="duplicate|leaked|repeated"):
        probe.load_pools(p, "entities")


def test_entity_encoder_inputs_match_the_real_first_round(monkeypatch):
    members = probe.load_pools(fixture(), "entities")["calibration"][0]
    seen = []

    class Recorder:
        def embed(self, texts, batch_size):
            seen.append(texts)
            return np.eye(len(texts))

    # All singletons: enter the actual embedding path and stop before verification.
    monkeypatch.setattr(entity_dedup, "cluster_hdbscan", lambda x, threshold: np.arange(len(x)))
    entity_dedup._run_partition_merge_rounds(
        [m.key for m in members], Recorder(), None, partition_type_label="cientista",
        similarity_threshold=.85, embed_batch_size=16, max_workers=1, max_merge_rounds=1,
    )
    probe._embed_pools(Recorder(), [members], batch_size=16)
    assert seen[0] == seen[1]
    assert "marie curie cientista" in seen[1]


def test_candidate_metrics_count_real_cluster_comembership_not_cosine_cutoff():
    # Chain: A-B and B-C pass .93; A-C does not. Production HDBSCAN still
    # proposes all three pairs. A-C is the only true pair, and D is isolated.
    angles = np.deg2rad([0., 20., 40., 180.])
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    assert np.dot(vectors[0], vectors[2]) < .93
    pool = probe.EmbeddedPool([probe.Member(k, k, k, g) for k, g in zip("abcd", "xyxz")], vectors)
    result = probe.candidate_metrics([pool], .93)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 2, 0, 3)
    assert result["largest_cluster"] == 3
    assert result["n_candidate_pairs"] == 3
    assert result["precision"] == 1 / 3
    assert result["recall"] == 1


def _synthetic_probe():
    def groups(prefix, entity):
        labels = [prefix + c for c in "abcd"]
        if entity:
            labels = [[label, "pessoa"] for label in labels]
        return {
            prefix + "1": [labels[0], labels[2]],
            prefix + "2": [labels[1]],
            prefix + "3": [labels[3]],
        }

    data = {"baseline_thresholds": {track: .93 for track in probe.TRACKS}}
    for split in ("calibration", "holdout"):
        data[split] = {
            track: {"pool": groups(split, track == "entities")} for track in probe.TRACKS
        }
    return data


class _FixedAngles:
    def embed(self, texts, batch_size):
        angles = np.deg2rad([0., 20., 40., 180.])
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def test_threshold_selection_is_independent_of_holdout_labels(monkeypatch):
    # All three tracks share this tiny synthetic geometry, without any real
    # encoder download. Perturb the test *groups* so the scores must change.
    data = _synthetic_probe()
    monkeypatch.setattr(probe, "GRID", (.5, .93, .99))
    monkeypatch.setattr(probe, "ENTITY_ANCHORS", ())
    before = probe.run_probe(data, _FixedAngles(), 4)
    changed = copy.deepcopy(data)
    for track in probe.TRACKS:
        g = changed["holdout"][track]["pool"]
        g["holdout1"][1], g["holdout3"][0] = g["holdout3"][0], g["holdout1"][1]
    after = probe.run_probe(changed, _FixedAngles(), 4)
    for track in probe.TRACKS:
        assert before[track]["calibration_selected"] == after[track]["calibration_selected"]
        assert before[track]["holdout_selected"]["recall"] == 1
        assert after[track]["holdout_selected"]["recall"] == 0
        # Relations/types: F1 ties prefer the baseline. Entities: recall ties
        # prefer fewer candidates, then the stricter threshold (.93 over .5).
        assert before[track]["calibration_selected"]["threshold"] == .93


def test_entity_selection_is_recall_primary_not_f1(monkeypatch):
    # Craft metrics so F1 prefers .85 (few FP, miss gold) while recall-first
    # prefers .590 (full gold coverage, many FP).
    def fake_metrics(pools, threshold):
        if abs(threshold - .590) < 1e-12:
            return {
                "threshold": .590, "n_surfaces": 10, "n_gold_pairs": 8,
                "n_candidate_pairs": 110, "largest_cluster": 9,
                "tp": 8, "fp": 102, "fn": 0, "tn": 0,
                "precision": 8 / 110, "recall": 1.0, "f1": 2 * 8 / (2 * 8 + 102),
            }
        if abs(threshold - .85) < 1e-12:
            return {
                "threshold": .85, "n_surfaces": 10, "n_gold_pairs": 8,
                "n_candidate_pairs": 37, "largest_cluster": 4,
                "tp": 4, "fp": 33, "fn": 4, "tn": 69,
                "precision": 4 / 37, "recall": 0.5, "f1": 2 * 4 / (2 * 4 + 33 + 4),
            }
        return {
            "threshold": threshold, "n_surfaces": 10, "n_gold_pairs": 8,
            "n_candidate_pairs": 0, "largest_cluster": 1,
            "tp": 0, "fp": 0, "fn": 8, "tn": 100,
            "precision": None, "recall": 0.0, "f1": 0.0,
        }

    monkeypatch.setattr(probe, "candidate_metrics", fake_metrics)
    monkeypatch.setattr(probe, "GRID", (.590, .85))
    monkeypatch.setattr(probe, "ENTITY_ANCHORS", (.590, .85))
    pools = [probe.EmbeddedPool([], np.zeros((0, 1)))]
    entity_pick = probe.recommend_threshold(pools, .590, recall_first=True)
    f1_pick = probe.recommend_threshold(pools, .590, recall_first=False)
    assert entity_pick["threshold"] == .590
    assert entity_pick["recall"] == 1.0
    assert f1_pick["threshold"] == .85
    assert f1_pick["f1"] > entity_pick["f1"]


def test_entity_ties_prefer_fewer_candidate_pairs(monkeypatch):
    angles = np.deg2rad([0., 20., 40., 180.])
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    members = [
        probe.Member(k, k, k, g)
        for k, g in zip("abcd", ("x", "y", "x", "z"))
    ]
    pools = [probe.EmbeddedPool(members, vectors)]
    # Both thresholds recover the gold pair; the stricter one yields fewer FPs.
    monkeypatch.setattr(probe, "GRID", (.5, .93))
    monkeypatch.setattr(probe, "ENTITY_ANCHORS", ())
    pick = probe.recommend_threshold(pools, .93, recall_first=True)
    loose = probe.candidate_metrics(pools, .5)
    tight = probe.candidate_metrics(pools, .93)
    assert loose["recall"] == tight["recall"] == 1
    assert tight["n_candidate_pairs"] <= loose["n_candidate_pairs"]
    assert pick["threshold"] == .93


def test_holdout_preserves_reference_coverage_compares_gold_tp():
    assert probe._holdout_preserves_reference_coverage(
        {"tp": 8, "n_gold_pairs": 8}, {"tp": 8, "n_gold_pairs": 8},
    )
    assert not probe._holdout_preserves_reference_coverage(
        {"tp": 4, "n_gold_pairs": 8}, {"tp": 8, "n_gold_pairs": 8},
    )


def test_entity_holdout_coverage_loss_falls_back_without_retuning(monkeypatch):
    data = _synthetic_probe()
    data["baseline_thresholds"]["entities"] = .590

    def fake_recommend(calibration, baseline, *, recall_first=False):
        if recall_first:
            return {
                "threshold": .85, "n_surfaces": 10, "n_gold_pairs": 8,
                "n_candidate_pairs": 20, "largest_cluster": 3,
                "tp": 6, "fp": 14, "fn": 2, "tn": 50,
                "precision": 6 / 20, "recall": 6 / 8, "f1": 0.4,
            }
        return {
            "threshold": baseline, "n_surfaces": 4, "n_gold_pairs": 1,
            "n_candidate_pairs": 1, "largest_cluster": 2,
            "tp": 1, "fp": 0, "fn": 0, "tn": 5,
            "precision": 1.0, "recall": 1.0, "f1": 1.0,
        }

    def fake_metrics(pools, threshold):
        if abs(threshold - .85) < 1e-12:
            return {
                "threshold": .85, "n_surfaces": 10, "n_gold_pairs": 8,
                "n_candidate_pairs": 37, "largest_cluster": 4,
                "tp": 4, "fp": 33, "fn": 4, "tn": 69,
                "precision": 4 / 37, "recall": 0.5, "f1": 2 * 4 / (2 * 4 + 37),
            }
        if abs(threshold - .590) < 1e-12:
            return {
                "threshold": .590, "n_surfaces": 10, "n_gold_pairs": 8,
                "n_candidate_pairs": 110, "largest_cluster": 9,
                "tp": 8, "fp": 102, "fn": 0, "tn": 0,
                "precision": 8 / 110, "recall": 1.0, "f1": 2 * 8 / (2 * 8 + 102),
            }
        return {
            "threshold": threshold, "n_surfaces": 4, "n_gold_pairs": 1,
            "n_candidate_pairs": 0, "largest_cluster": 1,
            "tp": 0, "fp": 0, "fn": 1, "tn": 5,
            "precision": None, "recall": 0.0, "f1": 0.0,
        }

    monkeypatch.setattr(probe, "recommend_threshold", fake_recommend)
    monkeypatch.setattr(probe, "candidate_metrics", fake_metrics)
    monkeypatch.setattr(
        probe, "_embed_pools",
        lambda embedder, pools, batch_size: [
            probe.EmbeddedPool(p, np.eye(len(p))) for p in pools
        ],
    )

    before = probe.run_probe(data, _FixedAngles(), 4)
    assert before["entities"]["calibration_selected"]["threshold"] == .85
    assert before["entities"]["holdout_selected"]["tp"] == 4
    assert before["entities"]["fell_back_to_baseline"] is True
    assert before["entities"]["deployed"]["threshold"] == .590
    assert before["entities"]["deployed"]["tp"] == 8

    # Holdout label flip must not change the frozen calibration choice.
    changed = copy.deepcopy(data)
    g = changed["holdout"]["entities"]["pool"]
    g["holdout1"][1], g["holdout3"][0] = g["holdout3"][0], g["holdout1"][1]
    after = probe.run_probe(changed, _FixedAngles(), 4)
    assert after["entities"]["calibration_selected"] == before["entities"]["calibration_selected"]
    assert after["entities"]["deployed"]["threshold"] == .590
