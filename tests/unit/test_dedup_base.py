"""
Tests for dedup_base.py's parallel LLM cluster verification and the
round-based convergence loop (deduplicate_with_rounds).

No real Contriever/API calls -- mirrors the existing test files' pattern of
small, deterministic fakes.
"""

from __future__ import annotations

import time

import numpy as np

from src.ontodisco.dedup.dedup_base import (
    deduplicate_with_rounds,
    verify_clusters_with_llm,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  verify_clusters_with_llm: parallel execution
# ═══════════════════════════════════════════════════════════════════════════════

class _SlowLLMVerifier:
    """Merges every cluster it's shown, but sleeps a per-cluster-configured
    amount first -- used to force completion order to differ from submission
    order, so tests can check verified_groups' order doesn't depend on it."""

    def __init__(self, delays: dict[frozenset, float]):
        self._delays = delays
        self.calls: list[list[str]] = []

    def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
        self.calls.append(list(members))
        delay = self._delays.get(frozenset(members), 0.0)
        time.sleep(delay)
        return [{"canonical_label": members[0], "members": list(members)}]


def test_verify_clusters_with_llm_output_order_is_deterministic():
    """Cluster 0 is the slowest, cluster 2 the fastest -- completion order is
    therefore the REVERSE of submission order. verified_groups must still
    come back in original cluster order, since downstream code assigns item
    IDs via enumerate(verified_groups)."""
    clusters = {
        0: ["a1", "a2"],
        1: ["b1", "b2"],
        2: ["c1", "c2"],
    }
    llm = _SlowLLMVerifier(delays={
        frozenset({"a1", "a2"}): 0.06,
        frozenset({"b1", "b2"}): 0.03,
        frozenset({"c1", "c2"}): 0.0,
    })

    verified_groups = verify_clusters_with_llm(clusters, llm, verbose=False, max_workers=4)

    assert [g[0] for g in verified_groups] == ["a1", "b1", "c1"], (
        "output order must follow original cluster order, not completion timing"
    )


class _FlakyLLMVerifier:
    """Raises for one specific cluster, merges every other cluster it sees."""

    def __init__(self, fails_on: frozenset):
        self._fails_on = fails_on
        self.calls: list[list[str]] = []

    def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
        self.calls.append(list(members))
        if frozenset(members) == self._fails_on:
            raise RuntimeError("simulated LLM failure")
        return [{"canonical_label": members[0], "members": list(members)}]


def test_verify_clusters_with_llm_isolates_exceptions_per_cluster():
    """One cluster's LLM call failing must not affect any other cluster's
    result. The failing cluster falls back to SINGLETONS -- never a wholesale
    merge of its unverified HDBSCAN grouping: HDBSCAN is candidate generation,
    and only the LLM call decides identity, so a failed call means "unknown"
    and the safe direction is split (see _resolve_cluster_groups)."""
    clusters = {
        0: ["x1", "x2"],
        1: ["y1", "y2", "y3"],
    }
    llm = _FlakyLLMVerifier(fails_on=frozenset({"y1", "y2", "y3"}))

    verified_groups = verify_clusters_with_llm(clusters, llm, verbose=False, max_workers=4)

    by_canonical = {g[0]: g[1] for g in verified_groups}
    assert by_canonical["x1"] == ["x1", "x2"], "unaffected cluster must still verify normally"
    assert by_canonical["y1"] == ["y1"], (
        "a cluster whose LLM verification failed must fall back to singletons, "
        "not be merged wholesale on unverified embedding proximity"
    )
    assert by_canonical["y2"] == ["y2"]
    assert by_canonical["y3"] == ["y3"]
    assert {"y1", "y2", "y3"} <= set(by_canonical), (
        "no member of a failed cluster may be dropped -- each survives as its own entity"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  verify_clusters_with_llm: max_cluster_size split + stitch
# ═══════════════════════════════════════════════════════════════════════════════

class _NoMergeLLMVerifier:
    """Never merges anything -- every member comes back as its own singleton
    group. Used to isolate the split/stitch bookkeeping from any actual
    merge decision."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
        self.calls.append(list(members))
        return [{"canonical_label": m, "members": [m]} for m in members]


def test_oversized_cluster_split_never_loses_a_trailing_singleton_chunk():
    """5 members with max_cluster_size=2 split into chunks of 2, 2, 1. The
    trailing chunk of 1 never gets its own LLM call (it's a singleton), but
    it must still surface in the final output -- not be silently dropped."""
    members = ["a", "b", "c", "d", "e"]
    llm = _NoMergeLLMVerifier()

    verified_groups = verify_clusters_with_llm(
        {0: members}, llm, verbose=False, max_cluster_size=2,
    )

    recovered = sorted(m for _, group in verified_groups for m in group)
    assert recovered == members, "no member may be lost when a trailing chunk is a singleton"


def test_oversized_cluster_split_exactly_one_full_chunk_plus_trailing_singleton():
    """41 members with max_cluster_size=40 split into chunks of 40 and 1 --
    only ONE chunk goes through verify_cluster_with_llm, so the naive 'was
    this cluster split?' check (num LLM-bearing work items > 1) would say
    no and skip stitching/folding-in entirely, dropping the last member."""
    members = [f"m{i}" for i in range(41)]
    llm = _NoMergeLLMVerifier()

    verified_groups = verify_clusters_with_llm(
        {0: members}, llm, verbose=False, max_cluster_size=40,
    )

    recovered = sorted(m for _, group in verified_groups for m in group)
    assert recovered == sorted(members)


def test_oversized_cluster_stitches_sub_batches_split_only_by_size_cap():
    """4 members, max_cluster_size=2 -> two sub-batches of 2. Each sub-batch
    merges internally; a stitching call must then be given the chance to
    reunite the two sub-batch canonical labels, since they were only ever
    split apart by the size cap."""
    members = ["alpha1", "alpha2", "alpha3", "alpha4"]

    class _StitchingVerifier:
        def __init__(self):
            self.calls: list[list[str]] = []

        def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
            self.calls.append(list(members))
            if set(members) == {"alpha1", "alpha2"}:
                return [{"canonical_label": "alpha_a", "members": ["alpha1", "alpha2"]}]
            if set(members) == {"alpha3", "alpha4"}:
                return [{"canonical_label": "alpha_b", "members": ["alpha3", "alpha4"]}]
            # stitching call: reunite the two sub-batch canonical labels
            if set(members) == {"alpha_a", "alpha_b"}:
                return [{"canonical_label": "alpha_a", "members": ["alpha_a", "alpha_b"]}]
            raise AssertionError(f"unexpected call: {members}")

    llm = _StitchingVerifier()
    verified_groups = verify_clusters_with_llm(
        {0: members}, llm, verbose=False, max_cluster_size=2,
    )

    assert len(verified_groups) == 1, "stitching should have reunited both sub-batches into one group"
    canonical, group = verified_groups[0]
    assert sorted(group) == sorted(members)
    assert len(llm.calls) == 3, "two sub-batch calls plus one stitching call"


def test_llm_assigning_a_member_to_two_groups_does_not_duplicate_it():
    """A malformed response can list the same member under two different
    groups. The first group to claim it must win; the duplicate must be
    dropped, not counted twice -- otherwise a cluster's total output member
    count could exceed its own input size."""
    class _DuplicatingVerifier:
        def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
            return [
                {"canonical_label": "g1", "members": ["x1", "x2"]},
                {"canonical_label": "g2", "members": ["x2", "x3"]},
            ]

    members = ["x1", "x2", "x3"]
    verified_groups = verify_clusters_with_llm(
        {0: members}, _DuplicatingVerifier(), verbose=False,
    )

    recovered = [m for _, group in verified_groups for m in group]
    assert sorted(recovered) == members, "no member may be counted twice across groups"
    assert recovered.count("x2") == 1


def test_duplicated_label_in_stitching_response_does_not_duplicate_a_whole_sub_batch():
    """The same duplicate-assignment bug is more consequential once it hits
    the stitching call: a duplicated sub-batch label there would duplicate
    every real member of that sub-batch, not just one label."""
    class _DuplicatingStitchVerifier:
        def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
            if set(members) == {"a1", "a2"}:
                return [{"canonical_label": "batch_a", "members": ["a1", "a2"]}]
            if set(members) == {"b1", "b2"}:
                return [{"canonical_label": "batch_b", "members": ["b1", "b2"]}]
            # malformed stitch response: "batch_a" claimed by two groups
            return [
                {"canonical_label": "batch_a", "members": ["batch_a", "batch_b"]},
                {"canonical_label": "batch_a_dup", "members": ["batch_a"]},
            ]

    members = ["a1", "a2", "b1", "b2"]
    verified_groups = verify_clusters_with_llm(
        {0: members}, _DuplicatingStitchVerifier(), verbose=False, max_cluster_size=2,
    )

    recovered = [m for _, group in verified_groups for m in group]
    assert sorted(recovered) == sorted(members), (
        "a duplicated sub-batch label in the stitching response must not "
        "duplicate that whole sub-batch's real members"
    )


def test_stitch_pool_over_max_cluster_size_skips_stitching_instead_of_recursing():
    """A cluster oversized enough that its sub-batches still survive as more
    than max_cluster_size labels (i.e. the LLM barely merged anything within
    any sub-batch) must NOT attempt one giant stitch call, and must not
    recurse unboundedly either -- it should terminate immediately, keeping
    the sub-batch groups separate, with every member still recovered."""
    members = [f"m{i:04d}" for i in range(500)]
    llm = _NoMergeLLMVerifier()

    verified_groups = verify_clusters_with_llm(
        {1394: members}, llm, verbose=False, max_cluster_size=40,
    )

    recovered = sorted(m for _, group in verified_groups for m in group)
    assert recovered == sorted(members)
    # 13 sub-batch calls (ceil(500/40)), no stitching call on top
    assert len(llm.calls) == 13
    assert all(len(call) <= 40 for call in llm.calls), "no call may exceed max_cluster_size"


def test_cluster_at_or_under_max_cluster_size_makes_a_single_call_no_stitch():
    """A cluster that already fits within max_cluster_size must not be split
    at all -- one LLM call, no stitching call."""
    members = ["x1", "x2", "x3"]
    llm = _NoMergeLLMVerifier()

    verify_clusters_with_llm({0: members}, llm, verbose=False, max_cluster_size=40)

    assert llm.calls == [members], "no split should happen when the cluster already fits the cap"


# ═══════════════════════════════════════════════════════════════════════════════
#  deduplicate_with_rounds: convergence loop
# ═══════════════════════════════════════════════════════════════════════════════

# "a"/"b" are near-identical (round 1 merges them); "c" is orthogonal to both
# in round 1 (so it stays a singleton), but the LABEL the fake LLM picks for
# the a+b merge ("ab") is deliberately embedded identically to "c" -- so only
# round 2, re-embedding the SURVIVING canonical labels, can discover that
# merge. This is the same "merge in round N unlocks a merge in round N+1"
# shape as entity_dedup's own motivating example (Chris Nolan / C. Nolan /
# Christopher J. Nolan), at the plain-label level dedup_base operates on.
LABEL_VECTORS = {
    "a": [1.0, 0.0, 0.0, 0.0],
    "b": [0.99, 0.02, 0.0, 0.0],
    "ab": [0.0, 0.0, 1.0, 0.0],
    "c": [0.0, 0.0, 0.99, 0.02],
}


class _FakeEmbedder:
    def embed(self, texts, batch_size=64):
        vecs = np.array(
            [LABEL_VECTORS.get(t, [0.5, 0.5, 0.5, 0.5]) for t in texts],
            dtype=np.float32,
        )
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


class _ScriptedLLMVerifier:
    def __init__(self, decisions: dict[frozenset, list[dict]]):
        self._decisions = decisions
        self.calls: list[list[str]] = []

    def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
        self.calls.append(list(members))
        key = frozenset(m.lower() for m in members)
        return self._decisions.get(key, [{"canonical_label": members[0], "members": list(members)}])


def test_round_based_convergence_catches_merge_missed_in_round_one():
    """With max_rounds=1 (single pass, deduplicate()'s own behavior),
    "ab" and "c" never get compared -- they only look alike once "ab"
    exists as its own pool entry. max_rounds>=2 must catch it."""
    llm = _ScriptedLLMVerifier(decisions={
        frozenset({"a", "b"}): [{"canonical_label": "ab", "members": ["a", "b"]}],
        frozenset({"ab", "c"}): [{"canonical_label": "abc", "members": ["ab", "c"]}],
    })

    result_single_pass = deduplicate_with_rounds(
        all_labels=["a", "b", "c"],
        embedder=_FakeEmbedder(),
        llm_verifier=llm,
        hac_threshold=0.9,
        id_prefix="item",
        max_rounds=1,
    )
    assert result_single_pass.num_canonical == 2, (
        "single pass should only merge a+b, leaving c and 'ab' as two separate items"
    )

    llm2 = _ScriptedLLMVerifier(decisions={
        frozenset({"a", "b"}): [{"canonical_label": "ab", "members": ["a", "b"]}],
        frozenset({"ab", "c"}): [{"canonical_label": "abc", "members": ["ab", "c"]}],
    })
    result_rounds = deduplicate_with_rounds(
        all_labels=["a", "b", "c"],
        embedder=_FakeEmbedder(),
        llm_verifier=llm2,
        hac_threshold=0.9,
        id_prefix="item",
        max_rounds=5,
    )
    assert result_rounds.num_canonical == 1, (
        "round 2 must re-embed 'ab' and discover it belongs with 'c', converging to one item"
    )
    item = next(iter(result_rounds.items.values()))
    assert item.canonical_label == "abc"
    assert set(item.surface_forms) == {"a", "b", "c"}


def test_round_based_convergence_stops_without_extra_llm_calls_once_stable():
    """Once nothing merges further, no extra round should fire -- confirms
    the stop condition is a real pool-size check, not just "run max_rounds
    every time"."""
    llm = _ScriptedLLMVerifier(decisions={
        frozenset({"a", "b"}): [{"canonical_label": "ab", "members": ["a", "b"]}],
    })
    # "c" is orthogonal to "ab" too in this variant (reuse LABEL_VECTORS but
    # drop "ab"'s special placement by overriding it back to orthogonal).
    class _NoFurtherMergeEmbedder(_FakeEmbedder):
        def embed(self, texts, batch_size=64):
            overrides = dict(LABEL_VECTORS)
            overrides["ab"] = [0.0, 1.0, 0.0, 0.0]  # orthogonal to everything else now
            vecs = np.array(
                [overrides.get(t, [0.5, 0.5, 0.5, 0.5]) for t in texts], dtype=np.float32,
            )
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return vecs / norms

    result = deduplicate_with_rounds(
        all_labels=["a", "b", "c"],
        embedder=_NoFurtherMergeEmbedder(),
        llm_verifier=llm,
        hac_threshold=0.9,
        id_prefix="item",
        max_rounds=5,
    )
    assert result.num_canonical == 2
    # Only the a+b cluster should ever have reached the LLM -- round 2 (and
    # any later round) must never fire once "ab" vs "c" both come back as
    # all-singleton clusters.
    assert llm.calls == [["a", "b"]]


# ═══════════════════════════════════════════════════════════════════════════════
#  ContrieverEmbedder: backend selection (Contriever vs. FRIDA)
# ═══════════════════════════════════════════════════════════════════════════════
#
# No real model download -- AutoTokenizer/AutoModel/T5EncoderModel are patched
# with fakes so these pin only the branching logic (which model class gets
# loaded, whether the "paraphrase: " prefix is applied, CLS vs. mean pooling),
# not anything about the real Contriever or FRIDA weights.

def test_identical_cluster_reuses_cached_verdict_without_new_llm_call():
    verifier = _SlowLLMVerifier({})
    clusters = {0: ["a", "b"], 1: ["c", "d"]}
    first = verify_clusters_with_llm(clusters, verifier, verbose=False)
    assert len(verifier.calls) == 2
    second = verify_clusters_with_llm({0: ["b", "a"], 1: ["c", "e"]}, verifier, verbose=False)
    assert len(verifier.calls) == 3  # only {c, e} is new
    assert sorted(second[0][1]) == ["a", "b"] and first[0][1] == ["a", "b"]


def test_failed_verdict_is_not_cached():
    class _FlakyVerifier:
        def __init__(self):
            self.calls = 0

        def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
            self.calls += 1
            if self.calls == 1:
                return []  # unparseable reply
            return [{"canonical_label": members[0], "members": list(members)}]

    verifier = _FlakyVerifier()
    verify_clusters_with_llm({0: ["a", "b"]}, verifier, verbose=False)
    second = verify_clusters_with_llm({0: ["a", "b"]}, verifier, verbose=False)
    assert verifier.calls == 2
    assert sorted(second[0][1]) == ["a", "b"]


def test_verdict_cache_can_be_disabled():
    verifier = _SlowLLMVerifier({})
    verify_clusters_with_llm({0: ["a", "b"]}, verifier, verbose=False)
    verify_clusters_with_llm({0: ["a", "b"]}, verifier, verbose=False, use_verdict_cache=False)
    assert len(verifier.calls) == 2


from collections import namedtuple
import pytest
from unittest.mock import patch

import torch

from src.ontodisco.dedup.dedup_base import ContrieverEmbedder

_FakeModelOutput = namedtuple("_FakeModelOutput", ["last_hidden_state"])


class _FakeBatchEncoding(dict):
    """Stands in for transformers' BatchEncoding -- a dict with a `.to(device)`."""
    def to(self, device):
        return self


class _FakeTokenizer:
    def __init__(self, *args, **kwargs):
        self.calls: list[list[str]] = []

    def __call__(self, texts, **kwargs):
        self.calls.append(list(texts))
        batch, seq_len = len(texts), 3
        return _FakeBatchEncoding(
            input_ids=torch.ones(batch, seq_len, dtype=torch.long),
            attention_mask=torch.ones(batch, seq_len, dtype=torch.long),
        )

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


class _FakeHFModel:
    """Returns a deterministic, position-distinguishable hidden state so
    CLS-pooling (position 0) and mean-pooling are numerically distinguishable."""
    hidden_dim = 4
    seq_len = 3

    def __init__(self, *args, **kwargs):
        self.forward_calls: list[dict] = []

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, **kwargs):
        self.forward_calls.append(kwargs)
        batch = kwargs["input_ids"].shape[0]
        hidden = torch.arange(batch * self.seq_len * self.hidden_dim, dtype=torch.float32)
        return _FakeModelOutput(last_hidden_state=hidden.reshape(batch, self.seq_len, self.hidden_dim))

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


def _patched_embedder(model_name):
    with patch("src.ontodisco.dedup.dedup_base.AutoTokenizer", _FakeTokenizer), \
         patch("src.ontodisco.dedup.dedup_base.AutoModel", _FakeHFModel), \
         patch("src.ontodisco.dedup.dedup_base.T5EncoderModel", _FakeHFModel):
        return ContrieverEmbedder(model_name=model_name, device="cpu")


def test_frida_model_name_is_detected_case_insensitively():
    assert _patched_embedder("ai-forever/FRIDA").is_frida is True
    assert _patched_embedder("some/FriDa-variant").is_frida is True
    assert _patched_embedder("facebook/contriever").is_frida is False


def test_frida_backend_prefixes_text_and_uses_cls_pooling():
    embedder = _patched_embedder("ai-forever/FRIDA")
    vectors = embedder.embed(["hello", "mir"])

    # every text sent to the tokenizer must carry FRIDA's symmetric-similarity prefix
    assert embedder.tokenizer.calls == [["paraphrase: hello", "paraphrase: mir"]]

    # CLS pooling = the model's own position-0 hidden vector, L2-normalised
    expected_cls = torch.nn.functional.normalize(
        torch.tensor([0.0, 1.0, 2.0, 3.0]).unsqueeze(0), p=2, dim=1
    ).numpy()
    np.testing.assert_allclose(vectors[0], expected_cls[0], atol=1e-6)


def test_contriever_backend_does_not_prefix_and_uses_mean_pooling():
    embedder = _patched_embedder("facebook/contriever")
    vectors = embedder.embed(["hello", "mir"])

    # Contriever gets the raw text, no task prefix
    assert embedder.tokenizer.calls == [["hello", "mir"]]

    # mean pooling over the 3 (unmasked) positions, L2-normalised
    expected_mean = torch.nn.functional.normalize(
        torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]])
        .mean(dim=0, keepdim=True),
        p=2, dim=1,
    ).numpy()
    np.testing.assert_allclose(vectors[0], expected_mean[0], atol=1e-6)


from src.ontodisco.dedup.dedup_base import resolve_embedding_spec


def test_resolve_embedding_spec_known_families():
    assert resolve_embedding_spec("facebook/mcontriever") == ("mean", "")
    assert resolve_embedding_spec("BAAI/bge-m3") == ("cls", "")
    assert resolve_embedding_spec("intfloat/multilingual-e5-large") == ("mean", "query: ")
    pooling, prefix = resolve_embedding_spec("Qwen/Qwen3-Embedding-0.6B")
    assert pooling == "last_token" and prefix.startswith("Instruct: ")


def test_resolve_embedding_spec_overrides_and_validation():
    assert resolve_embedding_spec("BAAI/bge-m3", pooling="mean", prefix="x: ") == ("mean", "x: ")
    assert resolve_embedding_spec("intfloat/multilingual-e5-large", prefix="") == ("mean", "")
    with pytest.raises(ValueError):
        resolve_embedding_spec("facebook/mcontriever", pooling="max")


def test_cls_override_and_prefix_reach_tokenizer():
    with patch("src.ontodisco.dedup.dedup_base.AutoTokenizer", _FakeTokenizer), \
         patch("src.ontodisco.dedup.dedup_base.AutoModel", _FakeHFModel):
        embedder = ContrieverEmbedder("BAAI/bge-m3", device="cpu", prefix="p: ")
    vectors = embedder.embed(["a"])
    assert embedder.tokenizer.calls == [["p: a"]]
    expected = torch.nn.functional.normalize(torch.tensor([[0.0, 1.0, 2.0, 3.0]]), p=2, dim=1).numpy()
    np.testing.assert_allclose(vectors[0], expected[0], atol=1e-6)


def test_last_token_pool_handles_right_and_left_padding():
    hidden = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    right = torch.tensor([[1, 1, 0], [1, 1, 1]])
    out = ContrieverEmbedder._last_token_pool(hidden, right)
    assert torch.equal(out[0], hidden[0, 1]) and torch.equal(out[1], hidden[1, 2])
    left = torch.tensor([[0, 1, 1], [1, 1, 1]])
    out = ContrieverEmbedder._last_token_pool(hidden, left)
    assert torch.equal(out, hidden[:, -1])


def test_min_round_reduction_stops_low_yield_rounds():
    """Round 1 merges 1 of 3 labels (33%); with a 50% floor round 2 never
    runs, so the 'ab'+'c' merge that only round 2 finds is skipped."""
    llm = _ScriptedLLMVerifier(decisions={
        frozenset({"a", "b"}): [{"canonical_label": "ab", "members": ["a", "b"]}],
        frozenset({"ab", "c"}): [{"canonical_label": "abc", "members": ["ab", "c"]}],
    })
    result = deduplicate_with_rounds(
        all_labels=["a", "b", "c"], embedder=_FakeEmbedder(), llm_verifier=llm,
        hac_threshold=0.9, id_prefix="item", max_rounds=5, min_round_reduction=0.5,
    )
    assert result.num_canonical == 2
    assert len(llm.calls) == 1


def test_sparse_clustering_matches_dense_on_separated_groups():
    import numpy as np
    from src.ontodisco.dedup.dedup_base import cluster_hdbscan

    rng = np.random.default_rng(0)
    centers = np.eye(8, dtype=np.float32)
    x = np.repeat(centers, 5, axis=0) + rng.normal(0, 0.01, (40, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    def partition(labels):
        return sorted(sorted(np.flatnonzero(labels == c).tolist()) for c in set(labels.tolist()))

    dense = cluster_hdbscan(x, threshold=0.9)
    sparse = cluster_hdbscan(x, threshold=0.9, dense_limit=0, sparse_k=4)
    assert partition(sparse) == partition(dense) == [list(range(i, i + 5)) for i in range(0, 40, 5)]


def test_sparse_clustering_scales_without_dense_matrix():
    import numpy as np
    from src.ontodisco.dedup.dedup_base import cluster_hdbscan

    rng = np.random.default_rng(1)
    x = rng.normal(size=(20000, 8)).astype(np.float32)   # dense float64 would need 3.2 GB
    labels = cluster_hdbscan(x, threshold=0.999)
    assert labels.shape == (20000,)


def test_groups_key_blocks_same_key_pairs_dense_and_sparse():
    import numpy as np
    from src.ontodisco.dedup.dedup_base import cluster_hdbscan

    x = np.array([[1, 0], [0.999, 0.04], [0.998, 0.06], [0, 1]], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    keys = ["a", "a", "b", "c"]
    for kw in ({}, {"dense_limit": 0, "sparse_k": 3}):
        labels = cluster_hdbscan(x, threshold=0.9, groups_key=keys, **kw)
        assert labels[0] == labels[2] and labels[1] == labels[2]   # joined only through the "b" point
        assert labels[3] != labels[0]
        alone = cluster_hdbscan(x[:2], threshold=0.9, groups_key=keys[:2], **kw)
        assert alone[0] != alone[1]                                 # same key, no other route


def test_llm_gate_bounds_concurrency_and_checkpoint_fires():
    import threading
    import time
    from src.ontodisco.dedup import dedup_base as db

    active, peak, lock = [0], [0], threading.Lock()

    class Verifier:
        def verify_cluster_with_llm(self, members, surface_form_type="entity", member_context=None):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            with lock:
                active[0] -= 1
            return [{"canonical_label": members[0], "members": list(members)}]

    saves = []
    db.configure_verify_hooks(max_concurrent_calls=2, checkpoint=lambda: saves.append(1), every=3)
    try:
        clusters = {i: [f"a{i}", f"b{i}"] for i in range(9)}
        db.verify_clusters_with_llm(clusters, Verifier(), surface_form_type="entity",
                                    max_workers=8, verbose=False)
    finally:
        db.configure_verify_hooks()
    assert peak[0] <= 2 and len(saves) == 3


def test_bound_verdict_cache_is_reused_by_a_new_verifier_binding():
    from src.ontodisco.dedup import dedup_base as db

    class Verifier:
        def __init__(self):
            self.calls = 0

        def verify_cluster_with_llm(self, members, surface_form_type="entity", member_context=None):
            self.calls += 1
            return [{"canonical_label": members[0], "members": list(members)}]

    store = {}
    first = Verifier()
    db.bind_verdict_cache(first, store)
    db.verify_clusters_with_llm({0: ["x", "y"]}, first, surface_form_type="entity", verbose=False)
    assert first.calls == 1 and store
    second = Verifier()                       # "after a restart": new process, same pickled store
    db.bind_verdict_cache(second, dict(store))
    db.verify_clusters_with_llm({0: ["x", "y"]}, second, surface_form_type="entity", verbose=False)
    assert second.calls == 0


# ═══════════════════════════════════════════════════════════════════════════════
#  Sub-batches by embedding neighbourhood, probe pairs (laudo pt_aneel_rag, item 7)
# ═══════════════════════════════════════════════════════════════════════════════

def test_oversized_cluster_sub_batches_follow_embedding_neighbourhood():
    """Alphabetically "ato normativo" and "norma" fall in different
    sub-batches; with embeddings they must share one."""
    members = ["ato normativo", "barra", "campo", "norma"]
    emb = {
        "ato normativo": np.array([1.0, 0.0]), "norma": np.array([0.99, 0.05]),
        "barra": np.array([0.0, 1.0]), "campo": np.array([0.05, 0.99]),
    }
    llm = _NoMergeLLMVerifier()
    verify_clusters_with_llm({0: members}, llm, verbose=False, max_cluster_size=2, member_embeddings=emb)
    batches = [sorted(c) for c in llm.calls if len(c) == 2 and set(c) <= set(members)]
    assert ["ato normativo", "norma"] in batches, llm.calls

    alpha = _NoMergeLLMVerifier()
    verify_clusters_with_llm({0: members}, alpha, verbose=False, max_cluster_size=2)
    assert ["ato normativo", "barra"] in [sorted(c) for c in alpha.calls], "no embeddings -> alphabetical"


def test_probe_pairs_log_cosine_cluster_and_verdict(caplog):
    llm = _ScriptedLLMVerifier(decisions={
        frozenset({"a", "b"}): [{"canonical_label": "a", "members": ["a"]}, {"canonical_label": "b", "members": ["b"]}],
    })
    with caplog.at_level("INFO"):
        deduplicate_with_rounds(
            all_labels=["a", "b", "c"], embedder=_FakeEmbedder(), llm_verifier=llm,
            hac_threshold=0.9, id_prefix="item", max_rounds=1, probe_pairs=[("a", "b"), ("a", "zzz")],
        )
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("probe")]
    assert any("same_cluster=True" in l and "verdict=SEPARATE" in l and "cos=" in l for l in lines), lines
    assert any("'zzz' not in the pool" in l for l in lines), lines


# ═══════════════════════════════════════════════════════════════════════════════
#  Verifier answers: shape normalisation and one corrected re-ask (laudo item 8)
# ═══════════════════════════════════════════════════════════════════════════════

from unittest import mock

from src.ontodisco.dedup.dedup_base import _parse_cluster_response
from src.ontodisco.llm.openai_utils import LLMTripletExtractor, cluster_group_errors, normalize_cluster_groups


def _cli_extractor():
    return LLMTripletExtractor(api_key=None, model="claude-haiku-5-5", provider="claude_cli", cli_path="claude")


def test_bare_list_answer_is_accepted():
    groups = [{"canonical_label": "a", "members": ["a", "b"]}]
    assert normalize_cluster_groups(groups) == groups
    ext = _cli_extractor()
    with mock.patch.object(ext, "get_completion", return_value=groups) as call:
        assert ext.verify_cluster_with_llm(["a", "b"]) == groups
    assert call.call_count == 1, "a valid bare list needs no re-ask"


def test_malformed_shapes_never_raise_and_stay_separate():
    for groups in (["a", "b"], [{"canonical_label": "x", "members": "a"}], {"groups": "x"},
                   [{"canonical_label": "x", "members": [1, 2]}]):
        out = _parse_cluster_response(groups, None, ["a", "b"], 0)
        assert sorted(out) == [("a", ["a"]), ("b", ["b"])], groups


def test_duplicate_member_triggers_one_reask_that_fixes_it():
    bad = {"groups": [{"canonical_label": "a", "members": ["a", "b"]},
                      {"canonical_label": "b", "members": ["b", "c"]}]}
    good = {"groups": [{"canonical_label": "a", "members": ["a", "b"]},
                       {"canonical_label": "c", "members": ["c"]}]}
    assert cluster_group_errors(bad["groups"], ["a", "b", "c"])
    ext = _cli_extractor()
    with mock.patch.object(ext, "get_completion", side_effect=[bad, good]) as call:
        out = ext.verify_cluster_with_llm(["a", "b", "c"])
    assert out == good["groups"] and call.call_count == 2
    assert "more than one group" in call.call_args_list[1].kwargs["user_prompt"]
    assert ext.get_reask_stats()["cluster_reasks_fixed"] == 1


def test_failed_reask_keeps_first_answer_and_parser_stays_safe():
    bad = {"groups": [{"canonical_label": "a", "members": ["a"]}]}  # "b" dropped
    ext = _cli_extractor()
    with mock.patch.object(ext, "get_completion", side_effect=[bad, "prose, not json"]):
        groups = ext.verify_cluster_with_llm(["a", "b"])
    assert groups == bad["groups"]
    assert sorted(_parse_cluster_response(groups, None, ["a", "b"], 0)) == [("a", ["a"]), ("b", ["b"])]
    assert ext.get_reask_stats() == {"cluster_reasks": 1, "cluster_reasks_fixed": 0, "cluster_reask_tokens": 0}


# ═══════════════════════════════════════════════════════════════════════════════
#  Review fixes: exhausted usage limit propagates; a re-ask never makes it worse
# ═══════════════════════════════════════════════════════════════════════════════

from src.ontodisco.dedup.dedup_base import _verdict_cache_for
from src.ontodisco.llm.openai_utils import cluster_group_damage
from src.ontodisco.llm.usage_gate import UsageLimitExhausted


class _ExhaustedVerifier:
    def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
        raise UsageLimitExhausted("limit")


def test_exhausted_usage_limit_propagates_instead_of_keeping_all_apart():
    verifier = _ExhaustedVerifier()
    with pytest.raises(UsageLimitExhausted):
        verify_clusters_with_llm({0: ["a", "b"], 1: ["c", "d"]}, verifier, verbose=False)
    assert not _verdict_cache_for(verifier), "nothing may be cached as a verdict"


def test_exhausted_usage_limit_in_stitch_propagates():
    class _StitchExhausted(_NoMergeLLMVerifier):
        def verify_cluster_with_llm(self, members, surface_form_type="entity_type", member_context=None):
            if len(self.calls) >= 2:
                raise UsageLimitExhausted("limit")
            self.calls.append(list(members))
            return [{"canonical_label": members[0], "members": list(members)}]  # merge the sub-batch

    with pytest.raises(UsageLimitExhausted):
        verify_clusters_with_llm({0: ["a", "b", "c", "d"]}, _StitchExhausted(), verbose=False,
                                 max_cluster_size=2, max_workers=1)


def test_malformed_reask_never_replaces_a_usable_first_answer():
    first = {"groups": [{"canonical_label": "a", "members": ["a", "b"]},
                        {"canonical_label": "b", "members": ["b"]}]}          # b twice, c and d missing
    malformed = [{"canonical_label": "x", "members": "a"}]
    assert cluster_group_damage(first["groups"], ["a", "b", "c", "d"]) == 3
    assert cluster_group_damage(malformed, ["a", "b", "c", "d"]) == 4
    ext = _cli_extractor()
    with mock.patch.object(ext, "get_completion", side_effect=[first, malformed]):
        assert ext.verify_cluster_with_llm(["a", "b", "c", "d"]) == first["groups"]


def test_member_repeated_inside_one_group_is_not_in_two_groups():
    groups = [{"canonical_label": "a", "members": ["a", "a", "b"]}]
    assert cluster_group_errors(groups, ["a", "b"]) == []
    ext = _cli_extractor()
    with mock.patch.object(ext, "get_completion", return_value=groups) as call:
        ext.verify_cluster_with_llm(["a", "b"])
    assert call.call_count == 1
