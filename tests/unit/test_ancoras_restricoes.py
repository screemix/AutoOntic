"""§4.2 step 6: seed entity anchors and constraint enforcement (mark, never drop). No model."""

from types import SimpleNamespace

from src.ontodisco.paths import CONFIGS_DIR
from src.ontodisco.normative.ancoras import aplicar_ancoras, carregar_ancoras
from src.ontodisco.hierarchy.constraints import ConstraintConfig, ConstraintStrength, RelationConstraint, validate_constraints
from src.ontodisco.dedup.entity_dedup import CanonicalEntity, EntityDeduplicationResult
from src.ontodisco.hierarchy.hierarchy_induction import TypeHierarchy
from src.ontodisco.core.pipeline import EntityCanonicalizationConfig, load_seed_roots

ANC = [{"rotulo": "ONS", "aliases": ["ONS", "Operador Nacional do Sistema"],
        "tipos_permitidos": "entidade|organiza|operador", "tipos_excluidos": "encargo|componente"}]


def _ent(groups):
    items = {i: CanonicalEntity(i, fs[0], surface_forms=list(fs), surface_form_counts={f: 1 for f in fs},
                                type_ids={"t_" + i}) for i, fs in groups.items()}
    s2i = {f: i for i, fs in groups.items() for f in fs}
    s2i["ons [entidade]"] = "e1"  # normalized variant kept by entity_dedup's index
    return EntityDeduplicationResult(items=items, surface_to_id=s2i, num_raw=len(s2i), num_canonical=len(items))


def test_anchor_separates_operator_from_charge_and_merges_spread_forms():
    r = _ent({"e1": ["ONS [entidade]", "ONS [encargo setorial]", "NOS [encargo setorial]"],
              "e2": ["Operador Nacional do Sistema [organização]"], "e3": ["ONS [componente de custo]"]})
    out, log = aplicar_ancoras(r, ANC)
    g = out.surface_to_id
    assert g["ONS [entidade]"] == g["ons [entidade]"] == g["Operador Nacional do Sistema [organização]"] == "ent_ancora_ons"
    assert g["ONS [encargo setorial]"] == g["NOS [encargo setorial]"] == "e1"
    assert g["ONS [componente de custo]"] == "e3"
    assert "e2" not in out.items and out.items["ent_ancora_ons"].type_ids == {"t_e1", "t_e2"}
    assert sorted(f for f, _ in log["ONS"]) == ["ONS [entidade]", "Operador Nacional do Sistema [organização]"]
    assert r.surface_to_id["ONS [entidade]"] == "e1"  # input untouched


def test_seed_v2_loads_anchors_and_keeps_hierarchy_loader_working():
    anc = carregar_ancoras(CONFIGS_DIR / "seeds/aneel_rag_pt_v2.yaml")
    assert [a["rotulo"] for a in anc] == ["distribuidora", "CCEE", "ANEEL", "ONS"]
    assert load_seed_roots(CONFIGS_DIR / "seeds/aneel_rag_pt_v2.yaml")
    assert EntityCanonicalizationConfig().seed_anchors_path is None


def test_validate_constraints_marks_without_dropping():
    par = {"agente": "raiz", "distribuidora": "agente", "doc": "raiz", "valor": "raiz"}
    h = TypeHierarchy(edges=[], children={}, parents={k: [v] for k, v in par.items()}, roots=["raiz"])
    tv = SimpleNamespace(surface_to_id={x: x for x in ("agente", "distribuidora", "doc", "valor")})
    rv = SimpleNamespace(surface_to_id={"deve enviar": "r1", "foi enviado por": "r1", "livre": "r2"})
    cons = [RelationConstraint("r1", "agente", "doc", 5, 5, 1.0, ConstraintStrength.HARD)]
    rows = [{"subject": "a", "relation": "deve enviar", "object": "b", "subject_type": "distribuidora", "object_type": "doc"},
            {"subject": "a", "relation": "deve enviar", "object": "b", "subject_type": "valor", "object_type": "doc"},
            {"subject": "b", "relation": "foi enviado por", "object": "a", "subject_type": "doc", "object_type": "agente"},
            {"subject": "a", "relation": "livre", "object": "b", "subject_type": "valor", "object_type": "doc"}]
    out, stats = validate_constraints(rows, tv, rv, h, cons, {"r1": {"foi enviado por": "inverted"}})
    assert [("ontology_misaligned" in r) for r in out] == [False, True, False, False]
    assert out[1]["ontology_misaligned"] == {"relation_id": "r1", "esperado": [["agente", "doc"]]}
    assert stats == {"verificadas": 3, "desalinhadas": 1, "total": 4} and len(out) == len(rows)
    assert "ontology_misaligned" not in rows[1]
    assert ConstraintConfig().enforce is False
