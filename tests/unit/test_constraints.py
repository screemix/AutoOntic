"""Unit tests for src/ontodisco/hierarchy/constraints.py (no LLM, no network)."""

import threading
from types import SimpleNamespace

from src.ontodisco.hierarchy.constraints import (
    ConstraintConfig,
    ConstraintStrength,
    _apply_direction,
    _assign_strength,
    _classify_relation_directions,
    _descendant_count,
    _generalize_to_signature_map,
    _ResolvedTriplet,
    induce_constraints,
)
from src.ontodisco.hierarchy.hierarchy_induction import TypeHierarchy


def _hierarchy(parent_of: dict[str, str]) -> TypeHierarchy:
    children: dict[str, list[str]] = {}
    for child, parent in parent_of.items():
        children.setdefault(parent, []).append(child)
    nodes = set(parent_of) | set(parent_of.values())
    roots = sorted(n for n in nodes if n not in parent_of)
    return TypeHierarchy(
        edges=[],
        children=children,
        parents={c: [p] for c, p in parent_of.items()},
        roots=roots,
    )


# top -> {a, b}; a -> {a1, a2}; b -> {b1}; separate tree: z -> {z1}
H = _hierarchy({"a": "top", "b": "top", "a1": "a", "a2": "a", "b1": "b", "z1": "z"})


class FakeLLM:
    def __init__(self, answers=None):
        self.answers = answers or {}
        self.calls: list[tuple[str, list[str]]] = []
        self.threads: set[int] = set()
        self._lock = threading.Lock()

    def classify_relation_direction(self, canonical_label, surface_forms):
        with self._lock:
            self.calls.append((canonical_label, list(surface_forms)))
            self.threads.add(threading.get_ident())
        return {sf: self.answers.get(sf, "forward") for sf in surface_forms}


def _rel_vocab(relations: dict[str, tuple[str, list[str]]]):
    rels = {
        rid: SimpleNamespace(canonical_label=label, surface_forms=forms)
        for rid, (label, forms) in relations.items()
    }
    surface_to_id = {sf: rid for rid, (_, forms) in relations.items() for sf in forms}
    return SimpleNamespace(relations=rels, surface_to_id=surface_to_id)


# ── generalization ────────────────────────────────────────────────────────────

def test_generalize_exact_lca():
    assert _generalize_to_signature_map({"a1", "a2"}, H) == {"a1": "a", "a2": "a"}
    assert _generalize_to_signature_map({"a1", "b1"}, H) == {"a1": "top", "b1": "top"}


def test_generalize_partitions_disconnected_trees():
    assert _generalize_to_signature_map({"a1", "a2", "z1"}, H) == {"a1": "a", "a2": "a", "z1": "z1"}


def test_generalize_cap_splits_by_children_of_generic_node():
    # top has 5 descendants; with a cap of 3 it is too generic
    result = _generalize_to_signature_map({"a1", "a2", "b1"}, H, max_descendants=3)
    assert result == {"a1": "a", "a2": "a", "b1": "b1"}
    # no cap -> old behaviour
    assert set(_generalize_to_signature_map({"a1", "a2", "b1"}, H).values()) == {"top"}


def test_generalize_cap_keeps_observed_ancestor():
    # "top" itself was observed, so it stays the signature even above the cap
    result = _generalize_to_signature_map({"top", "a1"}, H, max_descendants=1)
    assert result == {"top": "top", "a1": "top"}


def test_descendant_count():
    memo: dict[str, int] = {}
    assert _descendant_count("top", H, memo) == 5
    assert _descendant_count("a", H, memo) == 2
    assert _descendant_count("a1", H, memo) == 0


# ── direction ─────────────────────────────────────────────────────────────────

def test_apply_direction_swaps_inverted_and_drops_unknown():
    rts = [
        _ResolvedTriplet("r", "s", "o", "fiscaliza"),
        _ResolvedTriplet("r", "o", "s", "é fiscalizado por"),
        _ResolvedTriplet("r", "s", "o", "outra forma"),
    ]
    directions = {"r": {"fiscaliza": "forward", "é fiscalizado por": "inverted"}}
    out = _apply_direction(rts, directions)
    assert [(rt.subject_type_id, rt.object_type_id) for rt in out] == [("s", "o"), ("s", "o")]


def test_classify_skips_single_or_unobserved_forms():
    vocab = _rel_vocab({
        "r1": ("fiscaliza", ["fiscaliza"]),
        "r2": ("fiscaliza", ["fiscaliza", "Fiscaliza "]),           # same after normalization
        "r3": ("regula", ["regula", "é regulado por", "nunca vista"]),
    })
    llm = FakeLLM({"é regulado por": "inverted"})
    observed = {"r1": {"fiscaliza"}, "r2": {"fiscaliza"}, "r3": {"regula", "é regulado por"}}
    out = _classify_relation_directions(vocab, llm, {"r1", "r2", "r3"},
                                        observed_forms_by_relation=observed)
    assert len(llm.calls) == 1
    assert sorted(llm.calls[0][1]) == ["regula", "é regulado por"]   # unobserved form not sent
    assert out["r3"]["é regulado por"] == "inverted"
    assert out["r1"] == {"fiscaliza": "forward"}


def test_classify_parallel_is_deterministic_and_resumable():
    relations = {f"r{i:02d}": (f"rel{i}", [f"rel{i}", f"rel{i} inv"]) for i in range(20)}
    vocab = _rel_vocab(relations)
    ids = set(relations)

    sequential = _classify_relation_directions(vocab, FakeLLM(), ids, max_workers=1)
    llm = FakeLLM()
    snapshots = []
    parallel = _classify_relation_directions(vocab, llm, ids, max_workers=4,
                                             on_progress=snapshots.append, progress_every=5)
    assert parallel == sequential
    assert list(parallel) == sorted(parallel)
    assert len(snapshots) == 4 and len(snapshots[-1]) == 20

    # resume from a partial: already-classified relations are not called again
    partial = snapshots[1]                      # 10 relations done
    llm2 = FakeLLM()
    resumed = _classify_relation_directions(vocab, llm2, ids, max_workers=4, known_directions=partial)
    assert len(llm2.calls) == 10
    assert resumed == sequential


# ── strength / end to end ─────────────────────────────────────────────────────

def test_assign_strength_thresholds():
    cfg = ConstraintConfig()
    assert _assign_strength(0.95, cfg, support=5) is ConstraintStrength.HARD
    assert _assign_strength(0.95, cfg, support=1) is ConstraintStrength.SOFT
    assert _assign_strength(0.6, cfg) is ConstraintStrength.SOFT
    assert _assign_strength(0.3, cfg) is ConstraintStrength.HINT
    assert _assign_strength(0.1, cfg) is None


def test_induce_constraints_end_to_end_with_inversion():
    rel_vocab = _rel_vocab({"r": ("fiscaliza", ["fiscaliza", "é fiscalizado por"])})
    type_vocab = SimpleNamespace(surface_to_id={"a1": "a1", "a2": "a2", "b1": "b1"})
    triplets = (
        [{"relation": "fiscaliza", "subject_type": "a1", "object_type": "b1"}] * 3
        + [{"relation": "é fiscalizado por", "subject_type": "b1", "object_type": "a2"}] * 2
    )
    llm = FakeLLM({"é fiscalizado por": "inverted"})
    constraints, directions = induce_constraints(
        triplets, type_vocab, rel_vocab, H, llm, ConstraintConfig(max_workers=2),
    )
    assert directions["r"]["é fiscalizado por"] == "inverted"
    assert len(constraints) == 1
    c = constraints[0]
    assert (c.domain_type_id, c.range_type_id, c.support, c.total) == ("a", "b1", 5, 5)
    assert c.strength is ConstraintStrength.HARD


# ── retry on an unusable direction answer (openai_utils) ──────────────────────

def test_classify_relation_direction_retries_once_on_unusable_answer():
    from src.ontodisco.llm.openai_utils import LLMTripletExtractor

    extractor = LLMTripletExtractor.__new__(LLMTripletExtractor)
    extractor.prompts = {"relation_direction": "sys"}
    answers = iter(["not json", {"labels": {"é regulado por": "inverted"}}])
    calls = []

    def fake_completion(system_prompt, user_prompt):
        calls.append(user_prompt)
        return next(answers)

    extractor.get_completion = fake_completion
    out = extractor.classify_relation_direction("regula", ["regula", "é regulado por"])
    assert len(calls) == 2 and "not valid" in calls[1]
    assert out == {"regula": "forward", "é regulado por": "inverted"}


def test_lone_observed_non_canonical_form_still_goes_to_llm():
    # only the passive form occurs in the triplets: it may be the inverse, so it is not assumed forward
    vocab = _rel_vocab({"r": ("regula", ["regula", "é regulado por"])})
    llm = FakeLLM({"é regulado por": "inverted"})
    out = _classify_relation_directions(vocab, llm, {"r"},
                                        observed_forms_by_relation={"r": {"é regulado por"}})
    assert llm.calls == [("regula", ["é regulado por"])]
    assert out["r"] == {"é regulado por": "inverted"}


def test_lone_observed_canonical_form_skips_llm():
    vocab = _rel_vocab({"r": ("regula", ["regula", "é regulado por"])})
    llm = FakeLLM()
    out = _classify_relation_directions(vocab, llm, {"r"},
                                        observed_forms_by_relation={"r": {"regula"}})
    assert llm.calls == [] and out["r"] == {"regula": "forward"}


def test_resume_from_complete_directions_makes_no_llm_call():
    vocab = _rel_vocab({"r": ("regula", ["regula", "é regulado por"])})
    llm = FakeLLM()
    done = {"r": {"regula": "forward", "é regulado por": "inverted"}}
    out = _classify_relation_directions(vocab, llm, {"r"}, max_workers=4, known_directions=done)
    assert llm.calls == [] and out == done


def test_failure_saves_finished_work_before_raising():
    import pytest

    relations = {f"r{i:02d}": (f"rel{i}", [f"rel{i}", f"rel{i} inv"]) for i in range(7)}
    vocab = _rel_vocab(relations)

    class FailingLLM(FakeLLM):
        def classify_relation_direction(self, canonical_label, surface_forms):
            if canonical_label == "rel5":
                raise TimeoutError("claude -p timed out")
            return super().classify_relation_direction(canonical_label, surface_forms)

    saved = []
    with pytest.raises(TimeoutError):
        _classify_relation_directions(vocab, FailingLLM(), set(relations), max_workers=1,
                                      on_progress=saved.append, progress_every=50)
    assert sorted(saved[-1]) == [f"r{i:02d}" for i in range(5)]


def test_default_config_keeps_exact_lca():
    assert ConstraintConfig().max_signature_descendants is None


# ── coverage signatures ───────────────────────────────────────────────────────

from src.ontodisco.hierarchy.constraints import _signatures_for_relation  # noqa: E402


def _rts(pairs):
    return [_ResolvedTriplet("r", s, o, "r") for s, o in pairs]


def test_coverage_rare_type_does_not_lift_signature_to_root():
    rts = _rts([("a1", "b1")] * 9 + [("z1", "b1")])           # one outlier in another tree
    exact = _signatures_for_relation(rts, H, ConstraintConfig(), {})
    assert ("a1", "b1") in exact and ("z1", "b1") in exact      # exact LCA: split by root
    rts = _rts([("a1", "b1")] * 9 + [("b1", "b1")])            # outlier in the same tree
    assert _signatures_for_relation(rts, H, ConstraintConfig(), {}) == {("top", "b1"): 10}
    cov = _signatures_for_relation(rts, H, ConstraintConfig(signature_mode="coverage"), {})
    assert cov == {("a1", "b1"): 9}                             # outlier < hint share: total only


def test_coverage_residual_becomes_secondary_constraint():
    rts = _rts([("a1", "b1")] * 6 + [("b1", "a2")] * 4)
    cov = _signatures_for_relation(rts, H, ConstraintConfig(signature_mode="coverage"), {})
    assert cov == {("top", "top"): 10}       # at 80% only the root covers both sides
    cfg = ConstraintConfig(signature_mode="coverage", signature_coverage=0.6)
    cov = _signatures_for_relation(rts, H, cfg, {})
    assert cov == {("a1", "b1"): 6, ("b1", "a2"): 4}


def test_coverage_support_never_exceeds_total():
    import random
    rnd = random.Random(0)
    types = ["a1", "a2", "b1", "z1", "a", "b"]
    for _ in range(50):
        rts = _rts([(rnd.choice(types), rnd.choice(types)) for _ in range(rnd.randint(1, 30))])
        for cov in (0.5, 0.8, 0.95):
            out = _signatures_for_relation(
                rts, H, ConstraintConfig(signature_mode="coverage", signature_coverage=cov), {})
            assert 0 < sum(out.values()) <= len(rts)
            assert len(out) <= 3


def test_exact_lca_mode_matches_generalize_map():
    rts = _rts([("a1", "b1"), ("a2", "b1"), ("z1", "a1")])
    out = _signatures_for_relation(rts, H, ConstraintConfig(), {})
    assert out == {("a", "top"): 2, ("z1", "top"): 1}


def test_stale_known_entries_are_reclassified():
    vocab = _rel_vocab({
        "r1": ("regula", ["regula", "é regulado por"]),
        "r2": ("fiscaliza", ["fiscaliza", "é fiscalizado por"]),
    })
    llm = FakeLLM({"é regulado por": "inverted", "é fiscalizado por": "inverted"})
    known = {
        "r1": {"regula": "forward", "forma que sumiu": "inverted"},   # form no longer in the vocab
        "r2": {"fiscaliza": "forward"},                               # misses an observed form
    }
    out = _classify_relation_directions(vocab, llm, {"r1", "r2"}, known_directions=known)
    assert sorted(c[0] for c in llm.calls) == ["fiscaliza", "regula"]
    assert out["r1"] == {"regula": "forward", "é regulado por": "inverted"}
    assert out["r2"]["é fiscalizado por"] == "inverted"


def test_webapp_bundle_reads_run_constraint_config(tmp_path):
    import json
    from apps.webapp.lib.data import _constraint_config_for

    assert _constraint_config_for(tmp_path) == ConstraintConfig()
    (tmp_path / "run_metadata.json").write_text(json.dumps(
        {"config": {"constraints": {"signature_mode": "coverage", "signature_coverage": 0.7,
                                    "unknown_key": 1}}}), encoding="utf-8")
    cfg = _constraint_config_for(tmp_path)
    assert (cfg.signature_mode, cfg.signature_coverage) == ("coverage", 0.7)
    # a run whose metadata predates signature_mode keeps the mode it was produced with
    (tmp_path / "run_metadata.json").write_text(json.dumps(
        {"config": {"constraints": {"hard_threshold": 0.9}}}), encoding="utf-8")
    assert _constraint_config_for(tmp_path).signature_mode == "exact_lca"


# ── seed-root ceiling ─────────────────────────────────────────────────────────

from src.ontodisco.hierarchy.constraints import ceiling_ancestors, seed_ceiling_type_ids  # noqa: E402

# "super" was put above the two seed roots a and b (like "categoria ontológica")
HS = _hierarchy({"a": "super", "b": "super", "a1": "a", "a2": "a", "b1": "b"})


def _ceiling(mode="coverage"):
    cfg = ConstraintConfig(signature_mode=mode, signature_ceiling="seed_roots")
    return cfg, ceiling_ancestors({"a", "b"}, HS, cfg)


def test_seed_ceiling_ids_match_top_level_labels():
    labels = {"t1": "Endurante", "t2": "qualidade", "t3": "outro"}
    seeds = ["Endurante", {"label": "Qualidade", "children": ["x"]}, "sem tipo"]
    assert seed_ceiling_type_ids(seeds, labels) == {"t1", "t2"}


def test_ceiling_off_by_default():
    assert ceiling_ancestors({"a", "b"}, HS, ConstraintConfig()) == frozenset()
    assert ceiling_ancestors({"a", "b"}, HS, _ceiling()[0]) == frozenset({"super"})


def test_exact_lca_does_not_climb_above_seed_roots():
    rts = _rts([("a1", "b1"), ("b1", "b1")])
    assert _signatures_for_relation(rts, HS, ConstraintConfig(), {}) == {("super", "b1"): 2}
    cfg, above = _ceiling("exact_lca")
    out = _signatures_for_relation(rts, HS, cfg, {}, above_ceiling=above)
    assert out == {("a1", "b1"): 1, ("b1", "b1"): 1}


def test_coverage_does_not_climb_above_seed_roots():
    rts = _rts([("a1", "b1")] * 5 + [("b1", "b1")] * 5)
    plain = _signatures_for_relation(rts, HS, ConstraintConfig(signature_mode="coverage"), {})
    assert plain == {("super", "b1"): 10}
    cfg, above = _ceiling()
    out = _signatures_for_relation(rts, HS, cfg, {}, above_ceiling=above)
    assert "super" not in {d for d, _ in out} and sum(out.values()) == 10


def test_observed_type_above_ceiling_is_kept():
    rts = _rts([("super", "b1"), ("a1", "b1")])
    cfg, above = _ceiling()
    out = _signatures_for_relation(rts, HS, cfg, {}, above_ceiling=above)
    assert ("super", "b1") in out


# ── direction answers with rewritten or missing keys (openai_utils) ───────────

def _extractor(answers):
    from src.ontodisco.llm.openai_utils import LLMTripletExtractor

    extractor = LLMTripletExtractor.__new__(LLMTripletExtractor)
    extractor.prompts = {"relation_direction": "sys"}
    calls = []
    answers = iter(answers)

    def fake_completion(system_prompt, user_prompt):
        calls.append(user_prompt)
        return next(answers)

    extractor.get_completion = fake_completion
    return extractor, calls


def test_direction_keys_match_without_accents():
    extractor, calls = _extractor([{"labels": {"deve observar limites de frequência de": "forward"}}])
    out = extractor.classify_relation_direction(
        "deve observar limite de frequência de", ["deve observar limites de freqüência de"])
    assert out == {"deve observar limites de freqüência de": "forward"} and len(calls) == 1


def test_direction_asks_again_only_for_unlabeled_forms():
    extractor, calls = _extractor([
        {"labels": {"forma de cobrança": "forward", "é cobrado por": "inverted"}},
        {"labels": {"meio de cobrança permitido": "forward"}},
    ])
    out = extractor.classify_relation_direction(
        "forma de cobrança", ["forma de cobrança", "é cobrado por", "meio de cobrança permitido"])
    assert out == {"forma de cobrança": "forward", "é cobrado por": "inverted",
                   "meio de cobrança permitido": "forward"}
    assert len(calls) == 2 and "meio de cobrança permitido" in calls[1] and "é cobrado por" not in calls[1]


# ── minimum support for secondary signatures / ceiling warning ────────────────

def test_small_residual_is_not_a_secondary_constraint():
    cfg = ConstraintConfig(signature_mode="coverage", signature_coverage=0.6)
    rts = _rts([("a1", "b1")] * 6 + [("b1", "a2")] * 2)       # residual of 2 < min_secondary_support
    assert _signatures_for_relation(rts, H, cfg, {}) == {("a1", "b1"): 6}
    rts = _rts([("a1", "b1")] * 6 + [("b1", "a2")] * 3)       # residual of 3 is kept
    assert _signatures_for_relation(rts, H, cfg, {}) == {("a1", "b1"): 6, ("b1", "a2"): 3}


def test_first_signature_of_a_one_triplet_relation_is_kept():
    cfg = ConstraintConfig(signature_mode="coverage")
    assert _signatures_for_relation(_rts([("a1", "b1")]), H, cfg, {}) == {("a1", "b1"): 1}


def test_ceiling_without_seed_types_warns(caplog):
    import logging
    cfg = ConstraintConfig(signature_ceiling="seed_roots")
    with caplog.at_level(logging.WARNING):
        assert ceiling_ancestors(set(), HS, cfg) == frozenset()
    assert "ceiling disabled" in caplog.text


def test_known_unknown_direction_is_retried():
    vocab = _rel_vocab({"r": ("regula", ["regula", "é regulado por"])})
    llm = FakeLLM({"é regulado por": "inverted"})
    known = {"r": {"regula": "forward", "é regulado por": "unknown"}}
    out = _classify_relation_directions(vocab, llm, {"r"}, known_directions=known)
    assert len(llm.calls) == 1 and out["r"]["é regulado por"] == "inverted"


def test_canonical_wording_not_in_surface_forms_gets_forward():
    # relation_dedup maps the canonical label to the relation, but it is not a listed surface form
    vocab = _rel_vocab({"r": ("possui", ["tem", "é possuído por"])})
    llm = FakeLLM({"é possuído por": "inverted"})
    out = _classify_relation_directions(vocab, llm, {"r"},
                                        observed_forms_by_relation={"r": {"possui", "é possuído por"}})
    assert out["r"]["possui"] == "forward" and out["r"]["é possuído por"] == "inverted"
    out = _classify_relation_directions(vocab, FakeLLM(), {"r"},
                                        observed_forms_by_relation={"r": {"possui"}})
    assert out["r"] == {"possui": "forward"}
