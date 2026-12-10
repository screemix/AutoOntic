"""Smoke-test the five viewer surfaces without a Streamlit server or paid API."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from apps.webapp.lib import data, graph, sandbox
from src.ontodisco.hierarchy.constraints import ConstraintStrength, RelationConstraint
from src.ontodisco.dedup.entity_dedup import CanonicalEntity, EntityDeduplicationResult
from src.ontodisco.hierarchy.hierarchy_induction import (
    HierarchyEdge,
    HierarchyInductionResult,
    SynthesizedType,
    TypeHierarchy,
)
from src.ontodisco.core import checkpoints
from src.ontodisco.dedup.relation_dedup import CanonicalRelation, RelationDeduplicationResult
from src.ontodisco.dedup.type_dedup import CanonicalType, TypeDeduplicationResult


def _edge(child, parent):
    return HierarchyEdge(child_type_id=child, parent_type_id=parent,
                         relation_signature_score=None, llm_score=1.0, ensemble_score=1.0)


def _write_run(root: Path) -> Path:
    run = root / "output" / "demo" / "checkpoints" / "run_1"
    run.mkdir(parents=True)
    types = {
        "type_film": CanonicalType("type_film", "filme"),
        "type_doc": CanonicalType("type_doc", "documentário"),
        "type_person": CanonicalType("type_person", "pessoa"),
    }
    tv = TypeDeduplicationResult(
        items=types,
        surface_to_id={v.canonical_label: k for k, v in types.items()},
    )
    rv = RelationDeduplicationResult(
        items={"R": CanonicalRelation("R", "dirigiu", surface_forms=["dirigiu"])},
        surface_to_id={"dirigiu": "R"},
    )
    ev = EntityDeduplicationResult(
        items={
            "e1": CanonicalEntity("e1", "Ana", type_ids={"type_person"}, primary_type_id="type_person",
                                  surface_forms=["Ana [pessoa]"]),
            "e2": CanonicalEntity("e2", "Luz", type_ids={"type_doc"}, primary_type_id="type_doc",
                                  surface_forms=["Luz [documentário]"]),
        },
        surface_to_id={"ana [pessoa]": "e1", "luz [documentário]": "e2"},
    )
    hierarchy = TypeHierarchy(
        edges=[_edge("type_doc", "type_film")],
        children={"type_film": ["type_doc"]},
        parents={"type_doc": ["type_film"]},
        roots=["type_film", "type_person"],
    )
    h = HierarchyInductionResult(
        hierarchy=hierarchy,
        synthesized_types=[SynthesizedType("type_h0001", "obra", "inventado", ["type_film"])],
    )
    constraints = [
        RelationConstraint("R", "type_person", "type_doc", 1, 1, 1.0, ConstraintStrength.HARD),
    ]
    triplets = root / "triplets.jsonl"
    triplets.write_text(
        json.dumps({
            "subject": "Ana", "subject_type": "pessoa", "relation": "dirigiu",
            "object": "Luz", "object_type": "documentário",
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for name, obj in (
        ("type_dedup", tv), ("relation_dedup", rv), ("entity_dedup", ev),
        ("hierarchy_induction", h), ("constraints", constraints),
        ("relation_directions", {"R": {"dirigiu": "forward"}}),
        ("run_uuid", "viewer-smoke-uuid"),
    ):
        checkpoints.save(run, name, obj)
    (run / "run_metadata.json").write_text(json.dumps({
        "config": {
            "language": "pt",
            "input_path": str(triplets),
            "hierarchy": {"seed_roots": [{"label": "filme"}]},
        }
    }), encoding="utf-8")
    return run


def test_viewer_surfaces_load_edit_and_preserve_source(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REPO_ROOT", tmp_path)
    source = _write_run(tmp_path)
    before = {p.name: p.read_bytes() for p in source.glob("*.pkl")}

    runs = data.discover_runs(tmp_path)
    assert source in runs
    assert "demo" in data.run_label(source)

    bundle = data.load_run(source)
    assert bundle.triplets_path is not None and bundle.triplets_path.exists()
    assert data.type_label_lookup(bundle)["type_h0001"] == "obra"
    assert "type_film" in data.seed_type_ids(bundle)

    rows = data.load_triplets_cached(str(bundle.triplets_path))
    index = graph.build_graph(bundle.type_vocab, bundle.relation_vocab, bundle.entity_vocab,
                              str(bundle.triplets_path), rows)
    assert index.num_resolved == 1
    assert set(index.graph.nodes()) >= {"e1", "e2"}
    assert graph.color_group_for("type_doc", bundle.hierarchy_result.hierarchy, {"type_film"}) == "type_film"
    sub, truncated = graph.type_selection_subgraph(index, {"type_doc"}, max_nodes=50)
    assert not truncated and set(sub.nodes()) == {"e1", "e2"}

    # Ontology Lab: reparent a root, save as a new run, reopen it.
    moved = sandbox.demo_reparent(bundle.hierarchy_result.hierarchy, "type_person", "type_film")
    assert moved.ok
    new_dir = sandbox.save_sandbox_as_run(bundle, moved.hierarchy)
    assert new_dir != source and new_dir.name == "run_2"
    reopened = data.load_run(new_dir)
    assert reopened.hierarchy_result.hierarchy.parents["type_person"] == ["type_film"]
    with open(new_dir / "run_uuid.pkl", "rb") as handle:
        assert pickle.load(handle) != "viewer-smoke-uuid"
    assert {p.name: p.read_bytes() for p in source.glob("*.pkl")} == before

    # The five Streamlit surfaces are present; they execute UI code on import.
    webapp = Path(__file__).resolve().parents[2] / "apps" / "webapp"
    assert (webapp / "app.py").is_file() and (webapp / "Statistics.py").is_file()
    for name in ("1_Hierarchy.py", "2_Constraints.py", "3_Graph.py", "4_Ontology_Lab.py"):
        assert (webapp / "pages" / name).is_file()
