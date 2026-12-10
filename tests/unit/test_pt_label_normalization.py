"""Portuguese morphological key: accent/plural-insensitive candidate merging and seed matching."""

import threading

import numpy as np
import pytest

from src.ontodisco.hierarchy import hierarchy_induction as hi
from src.ontodisco.dedup.dedup_base import (
    deduplicate,
    deduplicate_with_rounds,
    merge_clusters_by_morph_key,
    morph_key,
)


@pytest.mark.parametrize("label,key", [
    ("Distribuidoras", "distribuidora"),
    ("Prêmio", "premio"),
    ("Premios", "premio"),
    ("Unidades  Consumidoras", "unidade consumidora"),
    ("tensões", "tensao"),
    ("níveis", "nivel"),
    ("indicadores", "indicador"),
    ("itens", "item"),
    ("papéis", "papel"),
    ("análises", "analise"),
    ("mês", "mes"),  # accented singulars are not stripped of their final s
    ("ônibus", "onibus"),
    ("ANEEL", "aneel"),
])
def test_pt_key(label, key):
    assert morph_key(label, "pt") == key


def test_other_languages_are_untouched():
    assert morph_key("Distribuidoras", "en") == "distribuidoras"
    assert morph_key("Prêmios", None) == "prêmios"
    assert merge_clusters_by_morph_key("en") is None
    sentinel = lambda c: c  # noqa: E731
    assert merge_clusters_by_morph_key("ru", sentinel) is sentinel


def test_postprocess_unions_clusters_and_chains_next():
    seen = {}

    def then(clusters):
        seen.update(clusters)
        return clusters

    out = merge_clusters_by_morph_key("pt", then)(
        {0: ["distribuidora"], 1: ["agente"], 2: ["distribuidoras", "concessionária"], 3: ["prêmio"], 4: ["premios"]})
    groups = sorted(sorted(m) for m in out.values())
    assert groups == [["agente"], ["concessionária", "distribuidora", "distribuidoras"], ["premios", "prêmio"]]
    assert seen == out


class _OrthogonalEmbedder:
    """Every label gets its own axis, so embeddings alone never cluster anything."""

    def embed(self, texts, batch_size=64):
        return np.eye(len(texts), dtype=np.float32)


LABELS = ["Distribuidora", "distribuidoras", "Unidade consumidora", "unidades consumidoras", "Agente"]


@pytest.mark.parametrize("fn", [deduplicate, deduplicate_with_rounds])
def test_dedup_merges_inflections_only_for_pt(fn):
    pt = fn(LABELS, _OrthogonalEmbedder(), None, language="pt", hac_threshold=0.99)
    en = fn(LABELS, _OrthogonalEmbedder(), None, language="en", hac_threshold=0.99)
    assert pt.num_canonical == 3
    assert en.num_canonical == 5
    assert pt.surface_to_id["Distribuidora"] == pt.surface_to_id["distribuidoras"]
    # Labels keep their accents and number: the key is never used as a label.
    assert {item.canonical_label for item in pt.items.values()} <= {
        "distribuidora", "distribuidoras", "unidade consumidora", "unidades consumidoras", "agente"}


def _pool(*labels):
    return {f"type_{i}": hi._Node(type_id=f"type_{i}", label=lab, profile={}, is_leaf=True)
            for i, lab in enumerate(labels)}


def _seed(pool, language, seed=("Distribuidora",)):
    all_nodes = dict(pool)
    return hi._apply_seed_roots(list(seed), pool, all_nodes, [], [0], {}, threading.Lock(), [], language=language)


def test_seed_adopts_plural_corpus_type_in_pt():
    assert _seed(_pool("distribuidoras", "agente"), "pt") == {"type_0"}


def test_seed_does_not_adopt_without_pt_or_when_ambiguous():
    assert _seed(_pool("distribuidoras"), "en") == {"type_seed0000"}
    assert _seed(_pool("distribuidoras", "distribuidôras"), "pt") == {"type_seed0000"}


@pytest.mark.parametrize("label,key", [
    ("Distribuidoras", "distribuidora"),
    ("Unidades Consumidoras", "unidade consumidora"),
    ("Subestações", "subestacao"),
    ("mais", "mais"),
    ("Minas Gerais", "mina gerais"),  # still imperfect for names; seeds are class labels
    ("simples", "simples"),
    ("indicadores", "indicadores"),  # irregular -res/-zes plurals are left alone (no adoption)
    ("luzes", "luzes"),
])
def test_strict_pt_key(label, key):
    assert morph_key(label, "pt", strict=True) == key


def test_seed_strict_fallback_rejects_aggressive_rules():
    assert _seed(_pool("mais"), "pt", seed=("Mal",)) == {"type_seed0000"}
    assert _seed(_pool("subestações"), "pt", seed=("Subestação",)) == {"type_0"}
