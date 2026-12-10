"""D12: deterministic parts turned on without changing the extraction. No model."""

from types import SimpleNamespace

from scripts.export.aplicar_remissoes_triplas import aplicar
from src.ontodisco.paths import CONFIGS_DIR
from src.ontodisco.chunking.to_corpus import anexar_remissoes
from src.ontodisco.core.pipeline import ProvenanceConfig, load_config


def test_anexar_remissoes_touches_meta_only():
    c = SimpleNamespace(chunk_id="X::art-5::1", remissoes=["art. 4º -> X::art-4::1", "não resolvida: § 9º"],
                        hierarquia=["Capítulo I"])
    corpus = [{"id": "X", "content": "t", "windows": [{"start": 0, "end": 1, "context": "ctx",
                                                       "meta": {"regulatory_chunk_ids": ["X::art-5::1"]}}]}]
    assert anexar_remissoes(corpus, [c]) == 1
    w = corpus[0]["windows"][0]
    assert w["context"] == "ctx" and w["meta"]["remissoes"] == {"X::art-5::1": ["art. 4º -> X::art-4::1"]}
    assert w["meta"]["hierarquia"] == {"X::art-5::1": ["Capítulo I"]}


def test_offline_resolution_never_rewrites_subject_or_object():
    row = {"subject": "distribuidora", "relation": "deve observar", "object": "art. 4º",
           "source_regulatory_chunk_ids": ["REN_1000_2021-12-07::art-5::1"]}
    stats = aplicar([row], {"REN_1000_2021-12-07::art-5::1": {
        "remissoes": ["art. 4º -> REN_1000_2021-12-07::art-4::1"]}})
    assert row["object"] == "art. 4º" and stats["triplas"] == 1


def test_flags_default_off_and_on_in_production_configs():
    assert ProvenanceConfig() == ProvenanceConfig(False, False, False, False)
    for f in (CONFIGS_DIR / "pt_aneel/pt_aneel_rag.yaml", CONFIGS_DIR / "pt_aneel/pt_aneel_rag_pilot.yaml"):
        c = load_config(f)
        assert c.provenance.resolver_remissoes and c.provenance.obra_expressao
        assert not c.provenance.remissoes and c.extraction.mode == "legacy"
        assert c.entity_canonicalization.seed_anchors_path == "configs/seeds/aneel_rag_pt_v2.yaml"
        assert not (c.canonicalization.veto or c.canonicalization.definitions or c.constraints.enforce)
