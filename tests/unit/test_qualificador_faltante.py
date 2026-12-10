"""§4.2 step 7: regex missing-qualifier check, on the literal articles of the report's cases. No model."""

import json
from pathlib import Path

from src.ontodisco.normative.qualificador_faltante import faltantes, marcar, normativa

CHUNKS = {c["chunk_id"]: c for c in map(json.loads, (Path(__file__).resolve().parents[1] / "fixtures/regression/chunks_casos.jsonl")
                                         .read_text(encoding="utf-8").splitlines())}
REN = "REN_1000_2021-12-07::"


def test_art565_missing_deadline_is_flagged_and_queued():
    # pilot line 21342: the 30-day deadline of art. 565 is lost
    t = {"subject": "consumidor", "relation": "pode solicitar", "object": "retorno à modalidade de faturamento convencional",
         "qualifiers": [{"relation": "momento", "object": "a qualquer tempo"}, {"relation": "custo", "object": "sem custos"}],
         "dispositivo": REN + "art-565::1"}
    out, fila = marcar([t], CHUNKS)
    assert out[0]["qualificador_faltante"] == ["prazo"]
    assert fila == [{"dispositivo": REN + "art-565::1", "tipos": ["prazo"], "triplas": [0]}]
    assert "qualificador_faltante" not in t


def test_art104_missing_condition_is_flagged():
    t = {"subject": "consumidor", "relation": "direito a", "object": "conexão gratuita", "qualifiers": [],
         "dispositivo": REN + "art-104-caput-a-2o::1"}
    assert "condição" in marcar([t], CHUNKS)[0][0]["qualificador_faltante"]


def test_present_qualifier_or_cue_in_text_is_not_flagged():
    texto = CHUNKS[REN + "art-565::1"]["texto"]
    with_q = {"relation": "pode solicitar", "object": "x", "qualifiers": [{"relation": "em até", "object": "30 dias"}]}
    in_rel = {"relation": "deve ter prazo para providenciar retorno", "object": "30 dias", "qualifiers": []}
    assert faltantes(with_q, texto) == [] and faltantes(in_rel, texto) == []


def test_only_normative_triples_are_checked():
    assert normativa({"relation": "deve providenciar"}) and normativa({"relation": "direito a"})
    assert not normativa({"relation": "localização padrão"})  # pilot line 17814: out of scope (see doc)
