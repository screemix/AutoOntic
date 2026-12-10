"""§4.3 tooling: device sample and paired bootstrap, on a SYNTHETIC gold (marked as such). No model."""

import json

from scripts.eval import bootstrap_pareado as bp
from scripts.eval.amostra_dispositivos import amostrar, vigentes
from src.ontodisco.paths import CONFIGS_DIR

# SINTÉTICO: not annotated text, only exercises the arithmetic.
GOLD = [{"dispositivo": f"d{i}", "estrato": "REN/texto" if i < 4 else "PRORET/texto", "sintetico": True,
         "fatos": [{"subject": "distribuidora", "relation": "deve enviar", "object": f"doc{i}",
                    "qualifiers": [{"relation": "em até", "object": "30 dias"}]}]} for i in range(8)]


def _pred(i, prazo):
    return {"subject": "Distribuidora", "relation": "deve enviar", "object": f"doc{i}", "dispositivo": f"d{i}",
            "qualifiers": [{"relation": "prazo", "object": "30 dias"}] if prazo else []}


def test_contar_and_bootstrap_detect_qualifier_gain():
    leg = [_pred(i, False) for i in range(8)]
    novo = [_pred(i, True) for i in range(8)]
    a, b = bp.contar(GOLD, leg), bp.contar(GOLD, novo)
    assert a["d0"] == {"estrato": "REN/texto", "tp": 1, "n_pred": 1, "n_gold": 1, "qual_ok": 0, "qual_total": 1}
    res = bp.bootstrap(a, b, 200, 1, 0.95)
    assert res["f1"] == [1.0, 1.0] and res["delta_qualificadores"] == 1.0 and res["ic_delta_qualificadores"] == [1.0, 1.0]


def test_criteria_are_never_passed_without_data(tmp_path):
    import yaml
    crit = yaml.safe_load(open(CONFIGS_DIR / "eval/criterio_ganho_v1.yaml", encoding="utf-8"))
    res = bp.bootstrap(bp.contar(GOLD, []), bp.contar(GOLD, [_pred(i, True) for i in range(8)]), 100, 1, 0.95)
    out = {c["id"]: c["passa"] for c in bp.avaliar(crit, res, 1.0, None, None)}
    assert out == {1: True, 2: "nao_avaliado", 3: True, 4: "nao_avaliado", 5: "nao_avaliado"}


def test_cli_end_to_end(tmp_path):
    g, l, n, o = (tmp_path / x for x in ("g.jsonl", "l.jsonl", "n.jsonl", "o.json"))
    g.write_text("\n".join(map(json.dumps, GOLD)), encoding="utf-8")
    l.write_text("\n".join(json.dumps(_pred(i, False)) for i in range(8)), encoding="utf-8")
    n.write_text("\n".join(json.dumps(_pred(i, True)) for i in range(8)), encoding="utf-8")
    bp.main(["--gold", str(g), "--legacy", str(l), "--novo", str(n), "--custo-legacy", "1", "--custo-novo", "1.5",
             "--reamostras", "100", "--out", str(o)])
    out = json.loads(o.read_text(encoding="utf-8"))
    assert out["gold_sintetico"] is True and out["substitui"] is False  # criterion 4 not evaluated
    assert [c["passa"] for c in out["criterios"]] == [True, True, True, "nao_avaliado", True]


def test_sample_uses_latest_expression_and_oversamples_cues():
    assert vigentes(["PRODIST_M01_r10_2018-12-28", "PRODIST_M01_r11_2021-01-01"]) == {"PRODIST_M01_r11_2021-01-01"}
    chunks = [{"chunk_id": f"REN_1000_2021-12-07::a{i}", "doc_id": "REN_1000_2021-12-07", "familia": "REN",
               "tipo_bloco": "texto", "texto": "desde que atendido" if i < 3 else "texto comum"} for i in range(20)]
    rows, man = amostrar(chunks, 1, {("REN", "texto"): 6})
    assert man["estratos"]["REN/texto"] == {"pedido": 6, "sorteado": 6, "com_pista": 3, "disponivel": 20}
    assert all(r["fatos"] == [] for r in rows)
