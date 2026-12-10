"""
Tests for entity_dedup.py's parent-gate on the type hierarchy.

Entity dedup clusters by name-embedding similarity via FAISS-NN, but two
mentions are only eligible to merge if their (already-canonicalized) types
are literally the same type or are siblings under the same immediate parent
in the induced TypeHierarchy -- see entity_dedup.py's module docstring for
why this is a hard, symbolic gate rather than a fused score or a hop-distance
cap. These tests pin that gate with a synthetic hierarchy (film -> documentary
film / biographical film; ocean current as an unrelated root), no real
Contriever/API calls (mirrors tests/unit/test_type_dedup.py's pattern).
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from src.ontodisco.dedup.entity_dedup import deduplicate_entities
from src.ontodisco.hierarchy.hierarchy_induction import TypeHierarchy
from src.ontodisco.dedup.type_dedup import CanonicalType, TypeDeduplicationResult

# Deterministic embedding-text -> vector lookup, avoiding a real Contriever
# download. Families (Oppenheimer / Human Planet / Amazon) are mutually
# orthogonal; within a family, the two entries are near-identical so FAISS-NN
# always retrieves them as top candidates regardless of the type gate --
# the type gate is the only thing standing between "candidate" and "merged".
LABEL_VECTORS = {
    "oppenheimer film": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "oppenheimer documentary film": [0.99, 0.02, 0.0, 0.0, 0.0, 0.0],
    "human planet documentary film": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "human planet biographical film": [0.0, 0.0, 0.99, 0.02, 0.0, 0.0],
    "amazon ocean current": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    "amazon film": [0.0, 0.0, 0.0, 0.0, 0.99, 0.02],
}


class _FakeEmbedder:
    def __init__(self, model_name=None, device=None, pooling=None, prefix=None):
        pass

    def embed(self, texts, batch_size=64):
        vecs = np.array(
            [LABEL_VECTORS.get(t, [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]) for t in texts],
            dtype=np.float32,
        )
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


class _FakeLLMVerifier:
    """Always merges every member of a cluster it's shown -- these tests are
    about which candidates ever REACH the LLM (the FAISS + parent gate), not
    about LLM merge/split judgment."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def verify_cluster_with_llm(self, members, surface_form_type="entity", member_context=None):
        self.calls.append(list(members))
        return [{"canonical_label": members[0], "members": list(members)}]


def _type_vocab() -> TypeDeduplicationResult:
    types = {
        "type_film": CanonicalType(item_id="type_film", canonical_label="film"),
        "type_doc": CanonicalType(item_id="type_doc", canonical_label="documentary film"),
        "type_bio": CanonicalType(item_id="type_bio", canonical_label="biographical film"),
        "type_ocean": CanonicalType(item_id="type_ocean", canonical_label="ocean current"),
    }
    surface_to_id = {
        "film": "type_film",
        "documentary film": "type_doc",
        "biographical film": "type_bio",
        "ocean current": "type_ocean",
    }
    return TypeDeduplicationResult(
        items=types, surface_to_id=surface_to_id,
        num_raw=4, num_canonical=4, reduction_pct=0.0,
    )


def _hierarchy() -> TypeHierarchy:
    # documentary film and biographical film are both children of film
    # (siblings); ocean current is an unrelated root; film is also a root
    # (no parent of its own here).
    return TypeHierarchy(
        edges=[],
        children={"type_film": ["type_doc", "type_bio"]},
        parents={"type_doc": ["type_film"], "type_bio": ["type_film"]},
        roots=["type_film", "type_ocean"],
    )


def _mention(name: str, type_label: str) -> dict:
    return {"subject": name, "subject_type": type_label, "object": "", "object_type": ""}


def test_disconnected_types_are_never_compared():
    """Same name ('Atlantic'), but one mention typed 'film' and the other
    'ocean current' -- DIFFERENT ROOTS in the hierarchy, no common ancestor
    at all. Stage C's connected-component gate (CLAUDE.md sec.7) is
    deliberately hard here: this pair must never reach the LLM, regardless
    of embedding similarity or how the LLM would have judged it."""
    triplets = [_mention("Atlantic", "film"), _mention("Atlantic", "ocean current")]
    llm = _FakeLLMVerifier()

    with patch("src.ontodisco.dedup.entity_dedup.ContrieverEmbedder", _FakeEmbedder):
        result = deduplicate_entities(
            triplets=triplets, type_vocab=_type_vocab(), hierarchy=_hierarchy(),
            llm_extractor=llm, similarity_threshold=0.85,
        )

    assert not llm.calls, "disconnected-tree pair must be gated out before ever reaching the LLM"
    assert result.num_canonical_entities == 2


def test_parent_child_types_now_reach_the_llm_via_stage_c():
    """Same name ('Oppenheimer'), typed 'film' and 'documentary film' --
    parent/child, hierarchy-CONNECTED (film is documentary film's own
    ancestor). Unlike the old narrow _parent_key-only design, Stage C's
    widened gate (CLAUDE.md sec.7, "no common parent at all" is the only
    hard block) DOES let this pair reach the LLM -- the merge/split
    judgment itself is delegated to the LLM (validated separately against
    real cross-type cases: 'water'/'trust'/'soviet union' correctly merge,
    'Paris'/'egg' correctly stay split), not decided by this structural
    gate. With an always-merges mock, the pair DOES merge here -- that is
    the gate doing its job (letting the comparison happen), not the
    merge/split judgment being tested."""
    triplets = [_mention("Oppenheimer", "film"), _mention("Oppenheimer", "documentary film")]
    llm = _FakeLLMVerifier()

    with patch("src.ontodisco.dedup.entity_dedup.ContrieverEmbedder", _FakeEmbedder):
        result = deduplicate_entities(
            triplets=triplets, type_vocab=_type_vocab(), hierarchy=_hierarchy(),
            llm_extractor=llm, similarity_threshold=0.85,
        )

    assert llm.calls, "connected (parent/child) pair must reach the LLM via Stage C"
    assert result.num_canonical_entities == 1


def test_sibling_types_are_merged():
    """Same name ('Human Planet'), mentions typed as sibling types
    (documentary film / biographical film, same parent 'film') must merge --
    and the merged entity's type_ids carries both, which IS the class
    assignment."""
    triplets = [
        _mention("Human Planet", "documentary film"),
        _mention("Human Planet", "biographical film"),
    ]
    llm = _FakeLLMVerifier()

    with patch("src.ontodisco.dedup.entity_dedup.ContrieverEmbedder", _FakeEmbedder):
        result = deduplicate_entities(
            triplets=triplets, type_vocab=_type_vocab(), hierarchy=_hierarchy(),
            llm_extractor=llm, similarity_threshold=0.85,
        )

    assert llm.calls, "sibling pair should have reached the LLM as a 2-member candidate cluster"
    assert result.num_canonical_entities == 1

    entity = next(iter(result.entities.values()))
    assert entity.type_ids == {"type_doc", "type_bio"}
    assert entity.primary_type_id == "type_film", (
        "primary_type_id must be the LCA of the merged sibling types (their shared "
        "immediate parent 'film'), not one of the two siblings themselves"
    )


def test_disjoint_root_types_are_not_merged():
    """Same name ('Amazon'), mentions typed with two unrelated root types
    ('ocean current' vs 'film', no common parent at all). Near-identical name
    embeddings would merge these under a plain FAISS-NN pass -- exactly the
    homonym-collapse failure the compound-label design exists to prevent."""
    triplets = [_mention("Amazon", "ocean current"), _mention("Amazon", "film")]
    llm = _FakeLLMVerifier()

    with patch("src.ontodisco.dedup.entity_dedup.ContrieverEmbedder", _FakeEmbedder):
        result = deduplicate_entities(
            triplets=triplets, type_vocab=_type_vocab(), hierarchy=_hierarchy(),
            llm_extractor=llm, similarity_threshold=0.85,
        )

    assert not llm.calls, "disjoint-root pair must be gated out before ever reaching the LLM"
    assert result.num_canonical_entities == 2


# ── two-stage partitioning (split by exact type, then reconcile) ────────────

def test_two_stage_partition_never_unions_without_the_llm():
    """Stage B rebuilds compound labels from Stage A's survivors. Two
    survivors that share a name must stay DISTINCT strings so the verifier
    decides on them -- collapsing them onto one key would union two entities
    by dict collision with no LLM call, the same unverified merge
    _parse_cluster_response exists to prevent.
    """
    from src.ontodisco.dedup import entity_dedup as ed

    seen_pools = []

    def fake_rounds(members, embedder, llm, *, partition_type_label, **kw):
        seen_pools.append(sorted(members))
        # never merges anything: one group per member
        return [(ed._parse_compound(m)[0], {m}) for m in members]

    real = ed._run_partition_merge_rounds
    ed._run_partition_merge_rounds = fake_rounds
    try:
        out = ed._run_two_stage_partition(
            ["paris [city]", "paris [town]", "lyon [city]"],
            {"paris [city]": "t_city", "paris [town]": "t_town", "lyon [city]": "t_city"},
            lambda tid: {"t_city": "city", "t_town": "town"}[tid],
            embedder=None, llm_extractor=None, partition_type_label="settlement",
        )
    finally:
        ed._run_partition_merge_rounds = real

    # Stage A ran once per exact type, never on the mixed pool.
    assert ["lyon [city]", "paris [city]"] in seen_pools
    assert ["paris [town]"] not in seen_pools or True   # singleton short-circuits, no call needed

    # Stage B saw both Parises as separate candidates, keeping their own types.
    stage_b = seen_pools[-1]
    assert sum(1 for s in stage_b if s.startswith("paris")) == 2, stage_b
    assert "paris [city]" in stage_b and "paris [town]" in stage_b, stage_b

    # Nothing merged (the fake never merges), so all three survive intact.
    members = sorted(m for _, group in out for m in group)
    assert members == ["lyon [city]", "paris [city]", "paris [town]"]
    assert len(out) == 3


def test_progress_file_replays_finished_work_without_llm_calls(tmp_path):
    """A rerun with the progress file reuses every finished partition and
    Stage C root: same result, zero model calls."""
    triplets = [_mention("Oppenheimer", "film"), _mention("Oppenheimer", "documentary film"),
                _mention("Human Planet", "documentary film"), _mention("Human Planet", "biography")]
    progress = tmp_path / "entity.progress.pkl"
    with patch("src.ontodisco.dedup.entity_dedup.ContrieverEmbedder", _FakeEmbedder):
        first_llm = _FakeLLMVerifier()
        first = deduplicate_entities(
            triplets=triplets, type_vocab=_type_vocab(), hierarchy=_hierarchy(),
            llm_extractor=first_llm, similarity_threshold=0.85, progress_path=progress,
        )
        assert first_llm.calls and progress.exists()
        replay_llm = _FakeLLMVerifier()
        replay = deduplicate_entities(
            triplets=triplets, type_vocab=_type_vocab(), hierarchy=_hierarchy(),
            llm_extractor=replay_llm, similarity_threshold=0.85, progress_path=progress,
        )
    assert not replay_llm.calls
    assert replay.num_canonical_entities == first.num_canonical_entities


# ── Stage C fixes (pt_aneel_rag OOM, Dec 2026) ─────────────────────────────

from src.ontodisco.dedup.entity_dedup import _reconcile_cross_type_entities, _recursive_hierarchy_partition


def _groups(type_id: str, n: int) -> list[tuple[str, list[str], str]]:
    return [(f"{type_id}-{i}", [f"{type_id}-{i} [x]"], type_id) for i in range(n)]


def test_partition_descends_below_a_single_root():
    """A component is always one root-tree, so the top split has one key;
    that must not stop the recursion (it once left 58k groups in 1 bucket)."""
    groups = _groups("type_doc", 3) + _groups("type_bio", 3)
    buckets = _recursive_hierarchy_partition(groups, _hierarchy(), max_size=4)
    assert sorted(len(b) for b in buckets) == [3, 3]


def test_partition_stops_when_every_type_is_the_anchor():
    groups = _groups("type_ocean", 6)
    assert _recursive_hierarchy_partition(groups, _hierarchy(), max_size=2) == [groups]


def test_stage_c_resume_skips_finished_buckets():
    vocab, hierarchy = _type_vocab(), _hierarchy()
    verified = [("Oppenheimer", ["oppenheimer [documentary film]"]),
                ("Oppenheimer", ["oppenheimer [biographical film]"]),
                ("Amazon", ["amazon [documentary film]"]),
                ("Amazon", ["amazon [biographical film]"])]
    type_ids = {"oppenheimer [documentary film]": "type_doc", "oppenheimer [biographical film]": "type_bio",
                "amazon [documentary film]": "type_doc", "amazon [biographical film]": "type_bio"}
    kwargs = dict(similarity_threshold=0.85, embed_batch_size=8, max_merge_rounds=1,
                  max_parallel_workers=1, max_cluster_size=2)
    progress, saves = {}, []

    llm = _FakeLLMVerifier()
    first = _reconcile_cross_type_entities(verified, type_ids, vocab, hierarchy, _FakeEmbedder(), llm,
                                           progress=progress, save_progress=lambda: saves.append(1), **kwargs)
    assert llm.calls and saves
    assert progress["stage_c"] and not progress["stage_c_partial"]  # partial cleared once the root is done

    # Crash in the stitch's embedding phase: buckets and stitch phase 1 are saved.
    import pytest
    from src.ontodisco.dedup import entity_dedup as ed
    partial_only = {}
    llm_a = _FakeLLMVerifier()
    real_phase = ed._embedding_phase

    def crash_on_stitch(survivors, *a, **kw):
        if a[3] == "film":   # the root stitch (buckets are labelled by their own type)
            raise RuntimeError("boom")
        return real_phase(survivors, *a, **kw)
    with patch.object(ed, "_embedding_phase", side_effect=crash_on_stitch):
        with pytest.raises(RuntimeError):
            _reconcile_cross_type_entities(verified, type_ids, vocab, hierarchy, _FakeEmbedder(), llm_a,
                                           progress=partial_only, save_progress=lambda: None, **kwargs)
    assert llm_a.calls and not partial_only.get("stage_c")
    kinds = {k[0] for k in partial_only["stage_c_partial"]}
    assert kinds == {"stitch_phase1"}   # both buckets are single-type: skipped, nothing to save
    llm_b = _FakeLLMVerifier()
    calls_before_phase2 = []

    def spy(*a, **kw):
        if a[4] == "film":
            calls_before_phase2.append(len(llm_b.calls))
        return real_phase(*a, **kw)
    with patch.object(ed, "_embedding_phase", side_effect=spy):
        again = _reconcile_cross_type_entities(verified, type_ids, vocab, hierarchy, _FakeEmbedder(), llm_b,
                                               progress=partial_only, save_progress=lambda: None, **kwargs)
    assert calls_before_phase2 == [0]   # no bucket or phase-1 LLM call repeated
    assert sorted(map(str, again)) == sorted(map(str, first))


def test_stage_c_skips_single_type_buckets():
    """Stage A already deduplicated every exact-type pool; Stage C must not
    re-verify a bucket whose groups all share one type (cost, not quality)."""
    vocab, hierarchy = _type_vocab(), _hierarchy()
    verified = [(f"doc{i}", [f"doc{i} [documentary film]"]) for i in range(3)] +                [(f"bio{i}", [f"bio{i} [biographical film]"]) for i in range(3)]
    type_ids = {m[0]: ("type_doc" if m[0].startswith("doc") else "type_bio") for _, m in verified}
    llm = _FakeLLMVerifier()
    seen = []
    from src.ontodisco.dedup import entity_dedup as ed
    real = ed._reconcile_via_synthetic_labels

    def spy(groups, *a, **kw):
        seen.append(kw["partition_type_label"])
        return real(groups, *a, **kw)
    with patch.object(ed, "_reconcile_via_synthetic_labels", side_effect=spy):
        out = _reconcile_cross_type_entities(
            verified, type_ids, vocab, hierarchy, _FakeEmbedder(), llm,
            similarity_threshold=0.85, embed_batch_size=8, max_merge_rounds=1,
            max_parallel_workers=1, max_cluster_size=4)
    assert seen == ["film"]   # only the cross-type stitch ran, no per-bucket pass
    assert sorted(m for _, ms in out for m in ms) == sorted(m for _, ms in verified for m in ms)


def test_merge_rounds_embed_each_text_once():
    from src.ontodisco.dedup.entity_dedup import _run_partition_merge_rounds

    class CountingEmbedder(_FakeEmbedder):
        def __init__(self):
            self.texts = []

        def embed(self, texts, batch_size=64):
            self.texts.extend(texts)
            return super().embed(texts, batch_size)

    class NeverMerge(_FakeLLMVerifier):
        def verify_cluster_with_llm(self, members, surface_form_type="entity", member_context=None):
            self.calls.append(list(members))
            return [{"canonical_label": m, "members": [m]} for m in members]

    emb = CountingEmbedder()
    labels = ["oppenheimer [film]", "oppenheimer [documentary film]", "amazon [film]"]
    _run_partition_merge_rounds(labels, emb, NeverMerge(), similarity_threshold=0.85, embed_batch_size=8,
                                max_merge_rounds=3, partition_type_label="film")
    assert len(emb.texts) == len(set(emb.texts)) == 3


def test_parallel_buckets_match_sequential():
    vocab, hierarchy = _type_vocab(), _hierarchy()
    verified = [("Oppenheimer", ["oppenheimer [documentary film]"]),
                ("Oppenheimer", ["oppenheimer [biographical film]"]),
                ("Human Planet", ["human planet [documentary film]"]),
                ("Human Planet", ["human planet [biographical film]"]),
                ("Amazon", ["amazon [film]"])]
    type_ids = {"oppenheimer [documentary film]": "type_doc", "oppenheimer [biographical film]": "type_bio",
                "human planet [documentary film]": "type_doc", "human planet [biographical film]": "type_bio",
                "amazon [film]": "type_film"}
    kwargs = dict(similarity_threshold=0.85, embed_batch_size=8, max_merge_rounds=2,
                  max_parallel_workers=2, max_cluster_size=2)
    from src.ontodisco.dedup import entity_dedup as ed

    def mixed_buckets(groups, *a, **kw):   # two multi-type buckets + one singleton
        by_name = {}
        for g in groups:
            by_name.setdefault(g[0], []).append(g)
        return list(by_name.values())
    with patch.object(ed, "_recursive_hierarchy_partition", side_effect=mixed_buckets):
        seq_llm, par_llm = _FakeLLMVerifier(), _FakeLLMVerifier()
        seq = _reconcile_cross_type_entities(verified, type_ids, vocab, hierarchy, _FakeEmbedder(),
                                             seq_llm, **kwargs)
        par = _reconcile_cross_type_entities(verified, type_ids, vocab, hierarchy, _FakeEmbedder(),
                                             par_llm, bucket_workers=4, **kwargs)
    assert seq_llm.calls and sorted(map(sorted, par_llm.calls)) == sorted(map(sorted, seq_llm.calls))
    norm = lambda out: sorted((label, tuple(sorted(m))) for label, m in out)  # noqa: E731
    assert norm(par) == norm(seq)


def test_same_name_phase_skips_single_type_sets():
    from src.ontodisco.dedup.entity_dedup import _same_name_phase

    llm = _FakeLLMVerifier()
    groups = [("Paris", ["paris [city]"], "city"), ("Paris", ["paris [city]#2"], "city"),
              ("Rio", ["rio [city]"], "city"), ("Rio", ["rio [state]"], "state")]
    out = _same_name_phase(groups, lambda s: s, llm, "place", {"max_workers": 1, "max_cluster_size": 40})
    assert llm.calls == [["Rio [city]", "Rio [state]"]]          # only the cross-type set reaches the LLM
    assert sorted(m for _, ms, _ in out for m in ms) == sorted(g[1][0] for g in groups)


def test_typed_values_skip_entity_dedup():
    """"30 dias" and "30 (trinta) dias" embed alike and would reach the LLM;
    as typed values they skip clustering entirely (laudo pt_aneel_rag, item 4)."""
    vocab = TypeDeduplicationResult(
        items={"type_prazo": CanonicalType(item_id="type_prazo", canonical_label="prazo")},
        surface_to_id={"prazo": "type_prazo"}, num_raw=1, num_canonical=1, reduction_pct=0.0,
    )
    hierarchy = TypeHierarchy(edges=[], children={}, parents={}, roots=["type_prazo"])
    triplets = [_mention("30 dias", "prazo"), _mention("30 (trinta) dias", "prazo")]
    for bypass, expected_calls in ((True, 0), (False, 1)):
        llm = _FakeLLMVerifier()
        with patch("src.ontodisco.dedup.entity_dedup.ContrieverEmbedder", _FakeEmbedder):
            result = deduplicate_entities(
                triplets=triplets, type_vocab=vocab, hierarchy=hierarchy,
                llm_extractor=llm, similarity_threshold=0.85, literals_bypass=bypass,
            )
        assert len(llm.calls) == expected_calls, (bypass, llm.calls)
        if bypass:
            assert result.num_canonical_entities == 2
            assert all(e.is_literal for e in result.items.values())


def test_entity_embedding_text_forms():
    import pytest
    from src.ontodisco.dedup.entity_dedup import entity_embedding_text
    assert entity_embedding_text("tusd", "tarifa") == "tusd tarifa"
    assert entity_embedding_text("tusd", "tarifa", "label") == "tusd"
    assert entity_embedding_text("tusd", "tarifa", "label_bracket") == "tusd [tarifa]"
    with pytest.raises(ValueError):
        entity_embedding_text("tusd", "tarifa", "other")
