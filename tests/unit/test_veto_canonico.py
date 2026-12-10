"""§4.2 step 5: deterministic veto, regência join, qualifier labels, EDC definitions. No model."""

from collections import defaultdict

import pytest

from src.ontodisco.core import pipeline
from src.ontodisco.normative.definicoes import gerar_definicoes, texto_embedding, tipos_por_relacao
from src.ontodisco.dedup.relation_dedup import CanonicalRelation, RelationDeduplicationResult
from src.ontodisco.normative.veto_canonico import (aplicar_veto, canonicalizar_relacoes, canonizar_qualificador,
                                         canonizar_qualificadores, compativel, modalidade, unir_regencia)


@pytest.mark.parametrize("a, b, rule", [
    ("obrigatório", "obrigação", "modalidade"),
    ("observação", "deve observar", "modalidade"),
    ("pode suspender fornecimento com aviso prévio", "pode suspender fornecimento sem aviso prévio", "polaridade"),
    ("faturamento quando não atingido o limite mínimo", "faturamento quando ultrapassado o limite máximo",
     "polaridade"),
    ("responsável por", "responsável", "modalidade"),  # "responsável por" is a duty; the bare form is not
    ("valor estabelecido", "valor estabelecido por", "direção"),
    ("deve atender a", "tensão de operação", "modalidade"),
    ("pode suspender", "não pode suspender", "polaridade"),
])
def test_incompatible_pairs_from_the_report(a, b, rule):
    ok, why = compativel(a, b)
    assert not ok and why.startswith(rule)


@pytest.mark.parametrize("a, b", [
    ("deve atender", "deve atender a"),
    ("capacidade", "capacidade de"),            # specificity, not direction
    ("percentual de referência", "percentual de referência de perdas não técnicas"),  # a term, not negation
    ("cobrança proibida de", "proibição de cobrança"),
    ("somente pode solicitar", "pode solicitar"),
    ("obrigado", "obrigar"),
    ("responsável por", "responsável por realizar"),
    ("deve atender a", "deve ser atendida por"),  # inverse forms: oriented by relation_directions, not split
    ("dirigiu", "foi dirigido por"),
    ("pode ser rescindido", "pode ser rescindido por"),  # already passive: "por" only adds the agent
    ("responsável pelo reembolso", "obrigação de reembolsar"),
])
def test_compatible_pairs(a, b):
    assert compativel(a, b) == (True, None)


def test_modalidade_classes():
    assert [modalidade(x) for x in ("deve fornecer", "pode solicitar", "não pode exigir", "é vedado", "obrigatório",
                                    "fornecer")] == ["obrigação", "permissão", "proibição", "proibição", "atributo", "—"]


def _result(groups):
    items, s2i = {}, {}
    for iid, forms in groups.items():
        counts = defaultdict(int, {f: n for f, n in forms})
        items[iid] = CanonicalRelation(iid, forms[0][0], surface_forms=[f for f, _ in forms],
                                       surface_form_counts=counts, subject_types={"s"}, object_types={"o"})
        s2i.update({f: iid for f, _ in forms})
    return RelationDeduplicationResult(items=items, surface_to_id=s2i, num_raw=len(s2i), num_canonical=len(items))


def test_veto_splits_and_keeps_the_most_frequent_form_on_the_id():
    r = _result({"rel_1": [("tem obrigação de", 9), ("obrigatório", 30), ("obrigação", 4), ("dado obrigatório", 2)]})
    out, log = aplicar_veto(r)
    assert out.surface_to_id["obrigatório"] == "rel_1" and out.surface_to_id["dado obrigatório"] == "rel_1"
    assert out.surface_to_id["tem obrigação de"] == out.surface_to_id["obrigação"] == "rel_1~1"
    assert {x[2] for x in log} == {"tem obrigação de", "obrigação"}
    assert r.surface_to_id["obrigação"] == "rel_1"  # input untouched
    assert out.num_canonical == 2


def test_regencia_join_only_when_every_pair_is_compatible():
    r = _result({"rel_1": [("deve atender", 3)], "rel_2": [("deve atender a", 5)],
                 "rel_3": [("pode atender a", 1)]})
    out, log = unir_regencia(r)
    assert out.surface_to_id["deve atender"] == out.surface_to_id["deve atender a"] == "rel_2"
    assert out.surface_to_id["pode atender a"] == "rel_3"
    assert log == [("rel_1", "rel_2", "deve atender")]


def test_canonicalizar_is_deterministic():
    r = _result({"rel_1": [("deve atender a", 5), ("tensão de operação", 2), ("deve ser atendida por", 1)],
                 "rel_2": [("deve atender", 3)]})
    a, _ = canonicalizar_relacoes(r)
    b, _ = canonicalizar_relacoes(r)
    assert a.surface_to_id == b.surface_to_id
    assert a.surface_to_id["deve atender"] == a.surface_to_id["deve atender a"] == a.surface_to_id["deve ser atendida por"]
    assert a.surface_to_id["tensão de operação"] != a.surface_to_id["deve atender a"]


@pytest.mark.parametrize("label, canon", [
    ("Prazo", "prazo"), ("em até", "prazo"), ("contado a partir de", "início do prazo"), ("ressalva", "exceção"),
    ("desde que", "condição"), ("base legal", "base normativa"), ("fundamento", "base normativa"),
    ("beneficiário", "destinatário"), ("nova redação de", "nova redação de"),
    ("redação dada por", None), ("período de referência", None), ("condição de operação", None),
    ("tamanho máximo", None), ("grupo", None),
])
def test_qualifier_labels(label, canon):
    assert canonizar_qualificador(label) == canon


def test_canonizar_qualificadores_keeps_the_original_label():
    rows = [{"subject": "a", "relation": "r", "object": "b",
             "qualifiers": [{"relation": "base legal", "object": "Lei", "object_type": "lei"},
                            {"relation": "grupo", "object": "X", "object_type": "g"}]}]
    out = canonizar_qualificadores(rows)
    assert out[0]["qualifiers"][0] == {"relation": "base normativa", "object": "Lei", "object_type": "lei",
                                       "relation_original": "base legal"}
    assert out[0]["qualifiers"][1] == rows[0]["qualifiers"][1]
    assert rows[0]["qualifiers"][0]["relation"] == "base legal"


class _FakeLLM:
    prompts = {"relation_definition": "defina"}

    def __init__(self):
        self.calls = 0

    def get_completion(self, system, user):
        import json
        self.calls += 1
        rels = [r["relation"] for r in json.loads(user)["relations"]]
        # the first call skips one form, to exercise the retry
        return {"definitions": {r: f"def de {r}" for r in rels[: len(rels) - (1 if self.calls == 1 else 0)]}}


def test_definicoes_batches_retry_and_cache(tmp_path):
    llm = _FakeLLM()
    cache = tmp_path / "defs.json"
    tipos = tipos_por_relacao([{"relation": "deve fornecer", "subject_type": "agente", "object_type": "documento",
                                "qualifiers": [{"relation": "prazo", "object": "30 dias", "object_type": "prazo"}]}])
    assert tipos["prazo"] == {"subject_types": [], "object_types": ["prazo"]}
    got = gerar_definicoes(["deve fornecer", "prazo"], tipos, llm, cache_path=cache, batch_size=10)
    assert got == {"deve fornecer": "def de deve fornecer", "prazo": "def de prazo"} and llm.calls == 2
    again = gerar_definicoes(["deve fornecer", "prazo"], tipos, _FakeLLM(), cache_path=cache)
    assert again == got
    fn = texto_embedding(got)
    assert fn("deve fornecer") == "deve fornecer: def de deve fornecer" and fn("outra") == "outra"


def test_canonicalization_flags_default_off():
    c = pipeline.CanonicalizationConfig()
    assert (c.definitions, c.veto, c.qualificadores) == (False, False, False)
    assert pipeline.PipelineConfig.__dataclass_fields__["canonicalization"].default_factory().veto is False
