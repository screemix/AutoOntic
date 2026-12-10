"""Merge gold set: sampling strata and scoring (laudo pt_aneel_rag, item 10)."""

import json

import numpy as np

from scripts.eval.sample_merge_gold import build_sample, jaccard, merged_pairs, split_form
from scripts.eval.score_merge_gold import score, wilson
from src.ontodisco.dedup.entity_dedup import CanonicalEntity


def _entity(eid, label, forms, primary="t1", literal=False):
    return CanonicalEntity(item_id=eid, canonical_label=label, surface_forms=forms,
                           primary_type_id=primary, is_literal=literal)


ENTITIES = {
    # same name, other type: easy merge
    "e1": _entity("e1", "CERES", ["CERES [cooperativa]", "CERES [distribuidora]"]),
    # names far apart: hard merge
    "e2": _entity("e2", "tp", ["tp [campo]", "tipo de projeto [campo]"]),
    # names close: neither stratum
    "e3": _entity("e3", "cabo pára-raios", ["cabo pára-raios [cabo]", "cabos pára-raios [cabo]"]),
    "e4": _entity("e4", "subestação", ["subestação [instalação]"]),
    "e5": _entity("e5", "sub", ["sub [entidade bdgd]"]),
    "e6": _entity("e6", "0.0578", ["0.0578 [índice]", "0,0578 [índice]"], literal=True),
}


def test_split_and_jaccard():
    assert split_form("tarifa tusd [tarifa]") == ("tarifa tusd", "tarifa")
    assert split_form("sem tipo") == ("sem tipo", "")
    assert jaccard("passivo oneroso", "passivo oneroso de curto prazo") < 0.5


def test_merged_strata():
    pools = merged_pairs(ENTITIES, jaccard_cut=0.34)
    assert [p[0] for p in pools["facil"]] == ["e1"]
    assert [p[0] for p in pools["dificil"]] == ["e2"]   # literals and close names are left out


def test_separated_pairs_use_nearest_neighbour_of_another_entity():
    close = {"subestação instalação": [1, 0.0], "sub entidade bdgd": [0.95, 0.31]}

    def embed(texts):
        # the two texts above are near each other; every other text gets its own axis
        out = np.zeros((len(texts), len(texts) + 2), dtype=np.float32)
        for i, t in enumerate(texts):
            if t in close:
                out[i, :2] = close[t]
            else:
                out[i, i + 2] = 1.0
        return out

    types = {"t1": "", "ti": "instalação"}
    entities = dict(ENTITIES)
    entities["e4"] = _entity("e4", "subestação", ["subestação [instalação]"], primary="ti")
    entities["e5"] = _entity("e5", "sub", ["sub [entidade bdgd]"], primary="tb")
    types["tb"] = "entidade bdgd"
    rows, meta = build_sample(entities, types, n_per_stratum=5, seed=1, min_cos=0.9, embed=embed)
    separated = [r for r in rows if r["estrato"] == "separado"]
    assert len(separated) == 1
    assert {separated[0]["a"]["entidade"], separated[0]["b"]["entidade"]} == {"e4", "e5"}
    assert meta["populacao"] == {"facil": 1, "dificil": 1, "separado": 1}
    assert all(r["rotulo"] is None for r in rows)


def test_examples_come_from_triplets(tmp_path):
    triplets = tmp_path / "t.jsonl"
    triplets.write_text(json.dumps({"subject": "TP", "subject_type": "campo", "relation": "indica",
                                    "object": "projeto", "object_type": "projeto",
                                    "source_window_context": "PRODIST Módulo 10 > Anexo I\nresto"}) + "\n",
                        encoding="utf-8")
    rows, _ = build_sample(ENTITIES, {}, n_per_stratum=5, seed=0, triplets_path=triplets)
    hard = next(r for r in rows if r["estrato"] == "dificil")
    side = hard["a"] if hard["a"]["nome"] == "tp" else hard["b"]
    assert side["exemplos"] and "PRODIST Módulo 10 > Anexo I" in side["exemplos"][0]


def test_score_by_stratum_with_population():
    rows = ([{"estrato": "facil", "rotulo": "mesmo"}] * 9 + [{"estrato": "facil", "rotulo": "diferente"}]
            + [{"estrato": "separado", "rotulo": "mesmo"}, {"estrato": "separado", "rotulo": "diferente"},
               {"estrato": "separado", "rotulo": "incerto"}, {"estrato": "separado", "rotulo": None}])
    result = score(rows, {"populacao": {"facil": 1000, "dificil": 0, "separado": 200}})
    assert result["facil"]["precisao_fusao"] == 0.9
    assert result["facil"]["fusoes_erradas_estimadas"] == 100
    assert result["separado"]["taxa_duplicata_perdida"] == 0.5
    assert result["separado"]["incerto"] == 1 and result["separado"]["sem_rotulo"] == 1
    assert result["separado"]["duplicatas_perdidas_estimadas_min"] == 100
    assert result["dificil"]["precisao_fusao"] is None
    low, high = wilson(9, 10)
    assert low < 0.9 < high
