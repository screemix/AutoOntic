"""ANEEL domain seed: `extends`/`attach` loading and the shipped seed's shape."""

from pathlib import Path

import pytest

from src.ontodisco.core.pipeline import flatten_seed_labels, load_config, load_seed_roots

ROOT = Path(__file__).resolve().parents[2]


def _find(items, label):
    for item in items:
        if isinstance(item, dict):
            if item.get("label") == label:
                return item
            found = _find(item.get("children") or [], label)
            if found:
                return found
    return None


def test_extends_and_attach(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "seed_roots:\n  - label: Raiz\n    children:\n      - label: Filho\n", encoding="utf-8")
    (tmp_path / "dom.yaml").write_text(
        "extends: base.yaml\nattach:\n  - under: filho\n    children:\n      - label: Neto\n"
        "seed_roots:\n  - Outra\n", encoding="utf-8")
    roots = load_seed_roots(tmp_path / "dom.yaml")
    assert roots[1] == "Outra"
    assert _find(roots, "Filho")["children"] == [{"label": "Neto"}]


def test_attach_to_unknown_label_fails(tmp_path):
    (tmp_path / "base.yaml").write_text("seed_roots:\n  - label: Raiz\n", encoding="utf-8")
    (tmp_path / "dom.yaml").write_text(
        "extends: base.yaml\nattach:\n  - under: Inexistente\n    children: [X]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Inexistente"):
        load_seed_roots(tmp_path / "dom.yaml")


def test_aneel_seed_extends_dolce_pt():
    config = load_config(ROOT / "configs" / "pt_aneel" / "pt_aneel.yaml")
    assert config.language == "pt"
    roots = load_seed_roots(ROOT / config.hierarchy.seed_roots_path)
    assert [r["label"] for r in roots] == ["Endurante", "Perdurante", "Qualidade", "Abstrato"]
    labels = flatten_seed_labels(roots)
    dolce = flatten_seed_labels(load_seed_roots(ROOT / "configs" / "seeds" / "dolce_pt.yaml"))
    assert dolce < labels
    for domain in ("distribuidora", "unidade consumidora", "indicador de continuidade", "prazo", "tarifa"):
        assert domain in labels
    assert _find(roots, "Distribuidora") in _find(roots, "Agente do setor elétrico")["children"]


def test_every_domain_node_has_a_description():
    dolce = flatten_seed_labels(load_seed_roots(ROOT / "configs" / "seeds" / "dolce_pt.yaml"))
    missing = []

    def walk(items):
        for item in items:
            if item["label"].lower() not in dolce and not item.get("description"):
                missing.append(item["label"])
            walk(item.get("children") or [])

    walk(load_seed_roots(ROOT / "configs" / "seeds" / "aneel_pt.yaml"))
    assert missing == []


def test_extends_cycle_is_reported(tmp_path):
    import pytest
    from src.ontodisco.core.pipeline import load_seed_roots

    (tmp_path / "a.yaml").write_text("extends: b.yaml\nseed_roots: [A]\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\nseed_roots: [B]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_seed_roots(tmp_path / "a.yaml")
