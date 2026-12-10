"""Per-device provenance (§4.2 step 1): [[Dn]] markers in to_corpus, the dispositivo field
in extraction and the heuristic fallback. No model: a fake extractor stands in."""

import json

from src.ontodisco.chunking import to_corpus
from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.corpus.corpus_extraction import Document, extract_documents, parse_response, windows_from_json
from src.ontodisco.core.provenance import atribuir_dispositivos, marked_chunks, strip_markers


def _chunk(i, texto, **kw):
    base = dict(chunk_id=f"DOC::art-{i}::1", doc_id="DOC", arquivo_fonte="x.md", familia="REN",
                tipo_ato="Resolução Normativa", numero="1", ano=2021, modulo=None, versao=None,
                hierarquia=[], dispositivo=f"Art. {i}", tipo_bloco="texto", breadcrumb=f"REN 1/2021 > Art. {i}",
                contexto="", texto=texto, remissoes=[], status_vigencia="vigente", pagina_inicio=None,
                pagina_fim=None, n_tokens=10)
    base.update(kw)
    return RegulatoryChunk.from_dict(base)


CHUNKS = [_chunk(1, "A distribuidora deve elaborar o orçamento em até 30 dias."),
          _chunk(2, "O consumidor pode solicitar a vistoria da unidade consumidora."),
          _chunk(3, "A ANEEL fiscaliza o cumprimento desta Resolução.")]


def test_markers_off_keeps_legacy_corpus():
    plain = to_corpus.build_corpus(CHUNKS, pack_chars=6000)
    assert "[[D" not in plain[0]["content"]
    assert "dispositivo_marcadores" not in plain[0]["windows"][0]["meta"]


def test_markers_number_each_window_and_map_to_chunk_ids():
    [doc] = to_corpus.build_corpus(CHUNKS, pack_chars=6000, markers=True)
    [w] = doc["windows"]
    body = doc["content"][w["start"]:w["end"]]
    assert body.startswith("[[D1]]\nA distribuidora")
    assert w["meta"]["dispositivo_marcadores"] == {"D1": "DOC::art-1::1", "D2": "DOC::art-2::1", "D3": "DOC::art-3::1"}
    for cid, (a, b) in w["meta"]["dispositivo_spans"].items():
        assert doc["content"][a:b] == next(c.texto for c in CHUNKS if c.chunk_id == cid)
    assert marked_chunks(body, w["meta"]["dispositivo_marcadores"])["DOC::art-2::1"] == CHUNKS[1].texto
    assert strip_markers(body).startswith("A distribuidora")


def test_markers_count_against_the_budget():
    # exactly what the first two chunks cost unmarked: with markers they no longer fit together
    ctx = "\n".join(c.breadcrumb for c in CHUNKS[:2])
    budget = len(ctx) + len(CHUNKS[0].texto) + len(to_corpus.SEPARATOR) + len(CHUNKS[1].texto)
    plain = to_corpus.build_corpus(CHUNKS, pack_chars=budget)
    marked = to_corpus.build_corpus(CHUNKS, pack_chars=budget, markers=True)
    assert len(marked[0]["windows"]) > len(plain[0]["windows"])
    for w in marked[0]["windows"]:
        assert len(w["context"]) + w["end"] - w["start"] <= budget or len(w["meta"]["regulatory_chunk_ids"]) == 1
        assert marked[0]["content"][w["start"]:w["end"]].startswith("[[D1]]\n")


def test_parse_response_accepts_dispositivo_label_only_as_string():
    row = {"subject": "a", "subject_type": "t", "relation": "r", "object": "b", "object_type": "t"}
    assert parse_response({"triplets": [{**row, "dispositivo": "D1"}]})[0]["dispositivo"] == "D1"
    try:
        parse_response({"triplets": [{**row, "dispositivo": 3}]})
    except ValueError:
        pass
    else:
        raise AssertionError("non-string dispositivo accepted")


def test_atribuir_llm_label_heuristic_fallback_and_unattributed():
    texts = {c.chunk_id: c.texto for c in CHUNKS}
    marc = {"D1": "DOC::art-1::1", "D2": "DOC::art-2::1", "D3": "DOC::art-3::1"}
    rows = [
        {"subject": "distribuidora", "relation": "deve elaborar", "object": "orçamento", "dispositivo": "D1"},
        {"subject": "consumidor", "relation": "pode solicitar", "object": "vistoria", "dispositivo": "D9"},
        {"subject": "consumidor", "relation": "pode solicitar", "object": "vistoria"},
        {"subject": "x", "relation": "y", "object": "nada disso aparece"},
    ]
    atribuir_dispositivos(rows, texts, marc, {"DOC::art-1::1": [7, 64]}, window_chunk_ids=list(marc.values()))
    assert (rows[0]["dispositivo"], rows[0]["dispositivo_origem"]) == ("DOC::art-1::1", "llm")
    assert (rows[0]["dispositivo_char_start"], rows[0]["dispositivo_char_end"]) == (7, 64)
    assert texts["DOC::art-1::1"][rows[0]["evidencia_char_start"]:rows[0]["evidencia_char_end"]] == "orçamento"
    assert (rows[1]["dispositivo"], rows[1]["dispositivo_origem"]) == ("DOC::art-2::1", "heuristica")
    assert rows[2]["dispositivo_origem"] == "heuristica"
    assert (rows[3]["dispositivo"], rows[3]["dispositivo_origem"]) == (None, "nao_atribuido")
    assert all(r["schema_version"] == 2 for r in rows)


class _FakeExtractor:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, chunk):
        self.calls.append(chunk)
        return self.answer


def test_extract_documents_resolves_dispositivo_and_keeps_legacy_fields(tmp_path):
    [doc] = to_corpus.build_corpus(CHUNKS, pack_chars=6000, markers=True)
    windows = windows_from_json(doc["content"], doc["windows"])
    fake = _FakeExtractor({"triplets": [
        {"subject": "consumidor", "subject_type": "pessoa", "relation": "pode solicitar", "object": "vistoria",
         "object_type": "serviço", "dispositivo": "D2"}]})
    out = tmp_path / "t.jsonl"
    assert extract_documents([Document(doc["id"], doc["content"], {}, windows)], out,
                             source_field="source_essay_id", extract=fake) == 0
    [row] = [json.loads(line) for line in out.open(encoding="utf-8")]
    assert row["dispositivo"] == "DOC::art-2::1" and row["dispositivo_origem"] == "llm"
    assert row["source_regulatory_chunk_ids"] == ["DOC::art-1::1", "DOC::art-2::1", "DOC::art-3::1"]
    assert "source_dispositivo_marcadores" not in row and "source_dispositivo_spans" not in row
    for k in ("subject", "relation", "object", "subject_type", "object_type", "qualifiers", "source_char_start"):
        assert k in row
    assert doc["content"][row["dispositivo_char_start"]:row["dispositivo_char_end"]] == CHUNKS[1].texto
