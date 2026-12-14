"""Cross-references for triples (§4.2 step 2): resolution of bare references, ELI-like ids, derived
`remete a` triples and the to_corpus flag. Chunks are the recorded regression fixtures (literal corpus)."""

import json
from pathlib import Path

from src.ontodisco.chunking import to_corpus
from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.normative.remissoes import (aplicar_remissoes, eli_dispositivo, eli_remissao, is_reference,
                                     resolver_objeto, triplas_remissao)

FIX = Path(__file__).parents[1] / "fixtures" / "regression" / "chunks_casos.jsonl"
CH = {c["chunk_id"]: c for c in map(json.loads, FIX.read_text(encoding="utf-8").splitlines()) if c}
ART89 = "REN_1000_2021-12-07::art-89-6o-a-8o::1"
ART104 = "REN_1000_2021-12-07::art-104-caput-a-2o::1"


def test_is_reference_only_bare_short_references():
    assert is_reference("art. 43")
    assert is_reference("item 6 desta Seção")
    assert not is_reference("REN 1.000/2021, art. 43")
    assert not is_reference("distribuidora")
    assert not is_reference("indicar na norma técnica a responsabilidade do consumidor pela primeira estrutura "
                            "dentro do imóvel nos casos dos incisos III e IV do caput do art. 25")


def test_resolver_appends_specific_labels_and_refuses_ambiguity():
    assert resolver_objeto("disposto no § 2º do art. 89", [CH[ART89]]) == "REN 1.000/2021, art. 89, § 2º"
    amb = {"remissoes": ["REN 1.000/2021, art. 43", "REN 414/2010, art. 43"]}
    assert resolver_objeto("art. 43", [amb]) is None
    assert resolver_objeto("art. 999", [CH[ART89]]) is None


def test_eli_ids():
    assert eli_remissao("REN 1.000/2021, art. 89, § 2º") == "ren/2021/1000/art_89/par_2"
    assert eli_remissao("Lei nº 10.438/2002") == "lei/2002/10438"
    assert eli_remissao("PRODIST Módulo 8, item 2.1") == "prodist/mod_8/item_2_1"
    assert eli_dispositivo(CH[ART104]) == "ren/2021/1000/art_104/caput/a/par_2"
    assert eli_dispositivo(CH[ART89]) == "ren/2021/1000/art_89/par_6/a/par_8"


def test_aplicar_keeps_original_object():
    rows = [{"subject": "x", "relation": "observa", "object": "art. 89", "dispositivo": ART89,
             "source_regulatory_chunk_ids": [ART89]}]
    aplicar_remissoes(rows, CH)
    assert rows[0]["object"] == "art. 89"
    assert rows[0]["object_remissao"] == "REN 1.000/2021, art. 89"
    assert rows[0]["object_eli"] == "ren/2021/1000/art_89"


def test_triplas_remissao_are_structural_and_skip_unresolved():
    out = triplas_remissao([CH[ART89]])
    # §§ 6º-8º citing "art. 89" point to the whole article: a different id, kept
    assert {t["object"] for t in out} == {"ren/2021/1000/art_655_c", "ren/2021/1000/art_89"}
    assert triplas_remissao([{**CH[ART89], "remissoes": ["não resolvida: art. x"]}]) == []
    assert all(t["relation"] == "remete a" and t["dispositivo_origem"] == "estrutural" for t in out)


def test_to_corpus_flag_off_is_legacy_and_on_adds_meta_and_context():
    chunks = [RegulatoryChunk.from_dict(CH[ART89]), RegulatoryChunk.from_dict(CH[ART104])]
    plain = to_corpus.build_corpus(chunks, pack_chars=20000)
    on = to_corpus.build_corpus(chunks, pack_chars=20000, remissoes=True)
    assert plain[0]["content"] == on[0]["content"]
    assert "remissoes" not in plain[0]["windows"][0]["meta"] and "Remissões de" not in plain[0]["windows"][0]["context"]
    w = on[0]["windows"][0]
    assert w["meta"]["remissoes"][ART89] == CH[ART89]["remissoes"]
    assert set(w["meta"]["hierarquia"]) == {ART89, ART104}
    assert "Remissões de" in w["context"] and "REN 1.000/2021, art. 655-C" in w["context"]


def test_phrase_mentioning_a_device_is_not_the_reference():
    rows = [{"subject": "x", "relation": "pode", "object": "suspender os prazos do art. 89", "dispositivo": ART89,
             "source_regulatory_chunk_ids": [ART89]},
            {"subject": "x", "relation": "observa", "object": "o disposto no § 2º do art. 89", "dispositivo": ART89,
             "source_regulatory_chunk_ids": [ART89]}]
    aplicar_remissoes(rows, CH)
    assert "object_remissao" not in rows[0]
    assert rows[0]["object_remissao_mencionada"] == "REN 1.000/2021, art. 89"
    assert rows[0]["object_eli_mencionada"] == "ren/2021/1000/art_89"
    assert rows[1]["object_remissao"] == "REN 1.000/2021, art. 89, § 2º"
