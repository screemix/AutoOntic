"""Structural chunks as extraction units: to_corpus -> extract_documents -> filter (no model)."""

import json

import pytest

from scripts.export import filter_grounded_triplets as flt
from scripts.benchmarks.mine import extract_triplets as mine
from src.ontodisco.paths import CONFIGS_DIR
from src.ontodisco.chunking import to_corpus
from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.corpus import corpus_extraction as corpus
from src.ontodisco.core.text_chunk import TextChunk

FACT = {"subject": "distribuidora", "subject_type": "agente", "relation": "deve enviar",
        "object": "dados", "object_type": "informação", "qualifiers": []}


def _chunk(n, texto, doc="REN_1000_2021", disp=None, crumb="REN 1000/2021 > Capítulo I",
           status="vigente", contexto="", page=1):
    return RegulatoryChunk(chunk_id=f"{doc}#{n}", doc_id=doc, arquivo_fonte=f"{doc}.pdf", familia="REN",
                           tipo_ato="Resolução Normativa", numero="1.000", ano=2021, modulo=None,
                           versao=None, dispositivo=disp or f"art. {n}", breadcrumb=crumb,
                           contexto=contexto, texto=texto, status_vigencia=status,
                           pagina_inicio=page, pagina_fim=page)


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ── to_corpus ──────────────────────────────────────────────────────────────

def test_windows_point_at_whole_chunks_and_partition_them():
    chunks = [_chunk(i, f"Art. {i}. A distribuidora deve cumprir o prazo {i}." * 3, page=i) for i in range(1, 8)]
    [doc] = to_corpus.build_corpus(chunks, pack_chars=300)
    content = doc["content"]
    assert content == "\n\n".join(c.texto for c in chunks)
    seen = []
    for w in doc["windows"]:
        ids = w["meta"]["regulatory_chunk_ids"]
        texts = [c.texto for c in chunks if c.chunk_id in ids]
        assert content[w["start"]:w["end"]] == "\n\n".join(texts)  # never a split chunk
        assert len(w["context"]) + w["end"] - w["start"] <= 300 or len(ids) == 1
        assert w["meta"]["citacoes"] and w["meta"]["dispositivos"] == [f"art. {i[len('REN_1000_2021#'):]}" for i in ids]
        seen += ids
    assert seen == [c.chunk_id for c in chunks]
    assert len(doc["windows"]) > 1
    assert doc["topic"] == "REN 1.000/2021"


def test_oversized_chunk_is_its_own_window_and_zero_budget_means_one_per_chunk():
    chunks = [_chunk(1, "curto."), _chunk(2, "x" * 500), _chunk(3, "outro curto.")]
    [doc] = to_corpus.build_corpus(chunks, pack_chars=100)
    assert [w["meta"]["regulatory_chunk_ids"] for w in doc["windows"]] == [["REN_1000_2021#1"], ["REN_1000_2021#2"], ["REN_1000_2021#3"]]
    [doc] = to_corpus.build_corpus(chunks[:1] + chunks[2:], pack_chars=0)
    assert len(doc["windows"]) == 2


def test_context_holds_distinct_breadcrumbs_and_contexto_not_source():
    chunks = [_chunk(1, "Art. 1. Texto.", contexto="Enunciado do artigo"),
              _chunk(2, "Art. 2. Texto.", crumb="REN 1000/2021 > Capítulo II")]
    [doc] = to_corpus.build_corpus(chunks, pack_chars=6000)
    [w] = doc["windows"]
    assert w["context"] == "REN 1000/2021 > Capítulo I\nEnunciado do artigo\nREN 1000/2021 > Capítulo II"
    assert "Capítulo" not in doc["content"]


def test_vigentes_only_and_mixed_status_and_documents():
    chunks = [_chunk(1, "a."), _chunk(2, "b.", status="revogado"), _chunk(1, "c.", doc="REN_1095_2024"),
              _chunk(3, "   ")]
    docs = to_corpus.build_corpus(chunks)
    assert [d["id"] for d in docs] == ["REN_1000_2021", "REN_1095_2024"]
    assert docs[0]["windows"][0]["meta"]["status_vigencia"] == ["revogado", "vigente"]
    assert docs[0]["content"] == "a.\n\nb."  # blank chunk dropped
    docs = to_corpus.build_corpus(chunks, vigentes_only=True)
    assert docs[0]["content"] == "a." and docs[0]["windows"][0]["meta"]["status_vigencia"] == "vigente"
    assert [d["id"] for d in to_corpus.build_corpus(chunks, doc_ids={"REN_1095_2024"})] == ["REN_1095_2024"]


def _sizes(doc):
    return [len(w["context"]) + w["end"] - w["start"] for w in doc["windows"]]


def test_windows_with_a_table_use_the_smaller_budget():
    texts = [_chunk(i, f"Art. {i}. " + "texto corrido " * 6) for i in range(1, 9)]  # ~120 chars each
    tables = [_chunk(i, f"Tabela {i} | a | b | " + "1,0 | " * 20) for i in range(1, 9)]
    for t in tables:
        t.tipo_bloco = "tabela"
    [plain] = to_corpus.build_corpus(texts, pack_chars=1000, table_pack_chars=300)
    [dense] = to_corpus.build_corpus(tables, pack_chars=1000, table_pack_chars=300)
    assert max(_sizes(plain)) > 300 and max(_sizes(plain)) <= 1000  # text-only: table budget unused
    assert max(_sizes(dense)) <= 300 and len(dense["windows"]) > len(plain["windows"])
    [mixed] = to_corpus.build_corpus(texts[:1] + tables[:1] + texts[1:], pack_chars=1000, table_pack_chars=300)
    assert _sizes(mixed)[0] <= 300  # the window that took the table
    [off] = to_corpus.build_corpus(tables, pack_chars=1000, table_pack_chars=0)
    assert max(_sizes(off)) > 300


def test_cli_table_pack_chars(tmp_path):
    rows = []
    for i in range(1, 7):  # ~730 chars each: ~4.5k together, under 6000, over 3000
        c = _chunk(i, f"Tabela {i} | " + "1,0 | " * 120)
        c.tipo_bloco = "tabela"
        rows.append(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    src, out = tmp_path / "chunks.jsonl", tmp_path / "docs.json"
    src.write_text("".join(rows), encoding="utf-8")
    def windows(*extra):
        assert to_corpus.main(["--chunks", str(src), "--output", str(out), *extra]) == 0
        return len(json.loads(out.read_text(encoding="utf-8"))[0]["windows"])

    assert windows("--pack-chars", "6000", "--table-pack-chars", "0") == 1
    assert windows("--pack-chars", "6000") == 1  # no flag, no config: no separate limit
    assert windows("--pack-chars", "6000", "--table-pack-chars", "3000") == 2
    # pt_aneel_rag.yaml sets table_max_chars: 3000; pt.yaml sets nothing
    assert windows("--pack-chars", "6000", "--config", str(CONFIGS_DIR / "pt_aneel/pt_aneel_rag.yaml")) == 2
    assert windows("--pack-chars", "6000", "--config", str(CONFIGS_DIR / "pt_aneel/pt.yaml")) == 1


def test_cli_reads_jsonl_and_writes_corpus(tmp_path):
    src = tmp_path / "chunks.jsonl"
    src.write_text("".join(json.dumps(_chunk(i, f"Art. {i}.").to_dict(), ensure_ascii=False) + "\n"
                           for i in (1, 2)), encoding="utf-8")
    out = tmp_path / "docs.json"
    assert to_corpus.main(["--chunks", str(src), "--output", str(out), "--pack-chars", "5"]) == 0
    [doc] = json.loads(out.read_text(encoding="utf-8"))
    assert len(doc["windows"]) == 2


# ── corpus_extraction with precomputed windows ────────────────────────────

def _struct_doc(chunks, pack=6000):
    [rec] = to_corpus.build_corpus(chunks, pack_chars=pack)
    return rec, mine._document(rec)


def test_extraction_uses_given_windows_and_tags_citation(tmp_path):
    rec, doc = _struct_doc([_chunk(1, "Art. 1. A distribuidora deve enviar dados."),
                            _chunk(2, "Art. 2. Prazo de 30 dias.", contexto="Seção de prazos")], pack=60)
    seen = []

    def extract(chunk):
        seen.append(chunk)
        return {"triplets": [FACT]}

    out = tmp_path / "t.jsonl"
    assert corpus.extract_documents([doc], out, source_field="source_essay_id", extract=extract,
                                    max_chars=10) == 0  # max_chars is ignored
    assert [c.body for c in seen] == ["Art. 1. A distribuidora deve enviar dados.", "Art. 2. Prazo de 30 dias."]
    assert seen[1].context == "REN 1000/2021 > Capítulo I\nSeção de prazos"
    rows = _rows(out)
    assert [r["source_regulatory_chunk_ids"] for r in rows] == [["REN_1000_2021#1"], ["REN_1000_2021#2"]]
    assert rows[1]["source_dispositivos"] == ["art. 2"]
    assert rows[1]["source_citacoes"] == ["REN 1.000/2021, art. 2, p. 1"]
    assert rows[1]["source_window_context"] == seen[1].context
    assert rows[1]["source_context_start"] == rows[1]["source_char_start"]
    assert rec["content"][rows[1]["source_char_start"]:rows[1]["source_char_end"]] == seen[1].body
    # the groundedness filter rebuilds the same (context, text) the extractor saw
    docs = {doc.id: rec["content"]}
    assert flt.window_of(rows[1], docs, "source_essay_id") == (seen[1].context, seen[1].body)


def test_structural_resume_and_mode_change_is_rejected(tmp_path):
    rec, doc = _struct_doc([_chunk(1, "Art. 1. x."), _chunk(2, "Art. 2. y.")], pack=5)
    out = tmp_path / "t.jsonl"
    calls = []
    corpus.extract_documents([doc], out, source_field="s", extract=lambda c: calls.append(c) or [FACT])
    corpus.extract_documents([doc], out, source_field="s", extract=lambda c: pytest.fail("no rework"))
    assert len(calls) == 2 and len(_rows(out)) == 2
    plain = corpus.Document(doc.id, doc.text, doc.metadata)
    with pytest.raises(ValueError, match="settings changed"):
        corpus.extract_documents([plain], out, source_field="s", extract=lambda c: [])
    _, other = _struct_doc([_chunk(1, "Art. 1. x."), _chunk(2, "Art. 2. y.")], pack=6000)
    with pytest.raises(ValueError, match="changed"):  # same text, different windows
        corpus.extract_documents([other], out, source_field="s", extract=lambda c: [])


@pytest.mark.parametrize("windows", [
    (corpus.Window(TextChunk(5, "", "fghij")), corpus.Window(TextChunk(0, "", "abcde"))),  # out of order
    (corpus.Window(TextChunk(0, "", "abcdef")), corpus.Window(TextChunk(3, "", "defg"))),  # overlap
    (corpus.Window(TextChunk(0, "", "zzz")),),  # body is not the source
    (corpus.Window(TextChunk(8, "", "ijklm")),),  # past the end
])
def test_invalid_windows_are_rejected(tmp_path, windows):
    doc = corpus.Document("d", "abcdefghij", {}, windows)
    with pytest.raises(ValueError, match="window"):
        corpus.extract_documents([doc], tmp_path / "t.jsonl", source_field="s", extract=lambda c: [])


def test_windows_from_json_validates_bounds():
    with pytest.raises(ValueError, match="outside"):
        corpus.windows_from_json("abc", [{"start": 0, "end": 9}])
    with pytest.raises(ValueError, match="integer"):
        corpus.windows_from_json("abc", [{"start": 0}])
    [w] = corpus.windows_from_json("abc", [{"start": 1, "end": 3, "meta": {"k": 1}}])
    assert (w.chunk.body, w.chunk.context, w.meta) == ("bc", "", {"k": 1})


def test_driver_without_windows_keeps_character_mode():
    doc = mine._document({"id": 7, "topic": "t", "content": "texto"})
    assert doc.windows is None and doc.metadata == {"source_essay_topic": "t"}
