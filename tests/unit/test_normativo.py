"""Normative schema (§4.2 step 3): JSON Schema, closed qualifier vocabulary, literal few-shot. No model."""

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from src.ontodisco.corpus import corpus_extraction
from src.ontodisco.normative.normativo import QUALIFICADORES, TIPOS_ENUNCIADO, contar, validar_normativo
from src.ontodisco.paths import interim
from src.ontodisco.core.pipeline import ExtractionConfig
from src.ontodisco.llm.openai_utils import PROMPT_FOLDER

ROOT = Path(__file__).parents[2]
# core.autocrlf may check the prompt out with CRLF; the recorded literal text uses LF
PROMPT = (PROMPT_FOLDER / "pt" / "prompt_normativo.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
ORIGEM = json.loads((PROMPT_FOLDER / "pt" / "prompt_normativo.origem.json").read_text(encoding="utf-8"))
ROW = {"subject": "distribuidora", "subject_type": "agente", "relation": "fornecer", "object": "cópia",
       "object_type": "documento", "tipo_enunciado": "obrigação"}


def test_default_mode_is_legacy():
    assert ExtractionConfig().mode == "legacy"


@pytest.mark.parametrize("bad, msg", [
    ({**ROW, "tipo_enunciado": "dever"}, "tipo_enunciado"),
    ({k: v for k, v in ROW.items() if k != "tipo_enunciado"}, "tipo_enunciado"),
    ({**ROW, "object": " "}, "object"),
    ({**ROW, "qualifiers": [{"relation": "prazo", "object": "30 dias"}]}, "object_type"),
])
def test_schema_rejects(bad, msg):
    with pytest.raises(ValueError, match=msg):
        validar_normativo({"triplets": [bad]})


def test_out_of_vocabulary_qualifier_is_kept_and_flagged():
    res = validar_normativo({"triplets": [{**ROW, "qualifiers": [
        {"relation": "Prazo", "object": "30 dias", "object_type": "prazo"},
        {"relation": "inicio do prazo", "object": "solicitação", "object_type": "evento"},
        {"relation": "ponto no tempo", "object": "2021", "object_type": "ano"}]}]})
    q = res["triplets"][0]["qualifiers"]
    assert [x["relation"] for x in q] == ["prazo", "início do prazo", "ponto no tempo"]
    assert [x.get("fora_vocabulario", False) for x in q] == [False, False, True]
    assert res["triplets"][0]["schema_version"] == 2
    c = contar(res["triplets"])
    assert (c["qualificadores"], c["fora_vocabulario"], c["rotulos_fora"]) == (3, 1, {"ponto no tempo": 1})


def _exemplos():
    pairs = re.findall(r'Text: "(.*?)"\n### Saída:\n(\{.*?\})\n</exemplo>', PROMPT, re.S)
    assert len(pairs) == len(ORIGEM["exemplos"]) == 4
    return pairs


def test_few_shot_outputs_follow_the_schema_and_vocabulary():
    tipos = set()
    for _, out in _exemplos():
        res = validar_normativo(json.loads(out))
        corpus_extraction.parse_response(res)
        assert contar(res["triplets"])["fora_vocabulario"] == 0
        tipos |= {t["tipo_enunciado"] for t in res["triplets"]}
    assert {"obrigação", "proibição", "definição", "alteração", "fato"} <= tipos <= set(TIPOS_ENUNCIADO)
    assert all(q in PROMPT for q in QUALIFICADORES)


def test_few_shot_texts_are_the_recorded_literal_corpus_text():
    for (text, _), ex in zip(_exemplos(), ORIGEM["exemplos"]):
        assert text == ex["texto"]
    chunks = interim("pilot", "chunks.jsonl")
    if not chunks.exists():
        pytest.skip("data/interim/pilot/chunks.jsonl ausente: só a origem gravada foi conferida")
    by_id = {e["chunk_id"]: e for e in ORIGEM["exemplos"]}
    seen = 0
    for line in chunks.open(encoding="utf-8"):
        c = json.loads(line)
        if c["chunk_id"] in by_id:
            e = by_id[c["chunk_id"]]
            assert c["texto"].startswith(e["texto"])
            assert hashlib.sha256(c["texto"].encode()).hexdigest() == e["sha256_chunk"]
            seen += 1
    assert seen == 4


def test_few_shot_avoids_control_devices_and_dev_windows():
    controle = re.compile(r"REN_1000_2021-12-07::art-(104|45|25|63|565|97|56|102)-|REN_1137_2025-10-21::")
    ids = [e["chunk_id"] for e in ORIGEM["exemplos"]]
    assert not [i for i in ids if controle.search(i)]
    dev = yaml.safe_load((ROOT / "configs" / "eval" / "janelas_dev.yaml").read_text(encoding="utf-8"))
    corpus = ROOT / dev["corpus"]
    if corpus.exists():
        docs = {d["id"]: d for d in json.loads(corpus.read_text(encoding="utf-8"))}
        dev_ids = {c for w in dev["janelas"]
                   for c in docs[w["id"].rsplit("::", 1)[0]]["windows"][int(w["id"].rsplit("::", 1)[1])]["meta"][
                       "regulatory_chunk_ids"]}
        assert not dev_ids & set(ids)


class _Fake:
    prompts = {}

    def __init__(self, answer):
        self.answer = answer

    def reset_error_state(self):
        pass

    def extract_triplets_from_text(self, text, context=None, validate=None, **kw):
        return validate(self.answer)


def test_extract_window_uses_the_given_validator():
    from src.ontodisco.corpus.corpus_extraction import extract_window
    from src.ontodisco.core.text_chunk import TextChunk

    chunk = TextChunk(0, "", "x")
    ok = {"triplets": [dict(ROW)]}
    assert extract_window(_Fake(ok), chunk, validar_normativo)["triplets"][0]["schema_version"] == 2
    legacy = {"triplets": [{k: v for k, v in ROW.items() if k != "tipo_enunciado"}]}
    assert extract_window(_Fake(legacy), chunk) == corpus_extraction.parse_response(legacy)
    with pytest.raises(ValueError):
        extract_window(_Fake(legacy), chunk, validar_normativo)
