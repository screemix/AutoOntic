"""Groundedness filter: windows from provenance, batching/caching, verdict parsing (no model)."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.export import filter_grounded_triplets as flt
from src.ontodisco.llm.openai_utils import LLMTripletExtractor

DOC = "Preâmbulo. A distribuidora deve enviar os dados em até 30 dias. Outra frase."


def _row(subject, relation, obj, start=11, end=63, ctx=11, doc="d1"):
    return {"subject": subject, "subject_type": "t", "relation": relation, "object": obj, "object_type": "t",
            "source_essay_id": doc, "source_char_start": start, "source_char_end": end,
            "source_context_start": ctx}


@pytest.fixture
def rows():
    return [
        _row("distribuidora", "tem prazo de", "30 dias"),
        _row("distribuidora", "é multada em", "R$ 10"),
        _row("x", "y", "z", start=63, end=len(DOC), ctx=50),
        {"subject": "a", "relation": "b", "object": "c"},  # no provenance
        _row("a", "b", "c", doc="missing"),
    ]


def test_windows_follow_provenance(rows):
    docs = {"d1": DOC}
    assert flt.window_of(rows[0], docs, "source_essay_id") == ("", DOC[11:63])
    assert flt.window_of(rows[2], docs, "source_essay_id") == (DOC[50:63], DOC[63:])
    assert flt.window_of(rows[3], docs, "source_essay_id") is None
    assert flt.window_of(rows[4], docs, "source_essay_id") is None
    assert flt.window_of(_row("a", "b", "c", start=5, end=999), docs, "source_essay_id") is None
    groups, orphans = flt.group_rows(rows, docs, "source_essay_id")
    assert orphans == [3, 4]
    assert sorted(len(g[2]) for g in groups.values()) == [1, 2]


def test_judge_batches_caches_and_splits(rows, tmp_path):
    docs = {"d1": DOC}
    groups, orphans = flt.group_rows(rows, docs, "source_essay_id")
    calls = []

    def judge(context, text, facts):
        calls.append(len(facts))
        return [{"grounded": f["object"] != "R$ 10", **({} if f["object"] != "R$ 10" else {"missing": "object"})}
                for f in facts]

    cache = tmp_path / "cache.jsonl"
    verdicts, failures = flt.judge_windows(groups, rows, judge, cache, max_workers=2, batch_size=1)
    assert failures == 0 and sorted(calls) == [1, 1, 1]
    kept, rejected, stats = flt.split_rows(rows, verdicts, set(orphans))
    assert stats == {"grounded": 2, "rejected": 1, "unchecked": 2}
    assert rejected[0]["object"] == "R$ 10" and rejected[0]["groundedness_missing"] == "object"
    assert [r["groundedness"] for r in kept] == ["grounded", "grounded", "unchecked", "unchecked"]
    kept, _, _ = flt.split_rows(rows, verdicts, set(orphans), drop_unchecked=True)
    assert len(kept) == 2

    calls.clear()
    again, _ = flt.judge_windows(groups, rows, judge, cache, batch_size=1)
    assert calls == [] and again == verdicts  # everything served from cache


def test_failed_and_partial_calls_are_not_cached(rows, tmp_path):
    groups, _ = flt.group_rows(rows[:2], {"d1": DOC}, "source_essay_id")
    cache = tmp_path / "cache.jsonl"
    verdicts, failures = flt.judge_windows(groups, rows, Mock(side_effect=RuntimeError("boom")), cache)
    assert failures == 1 and verdicts == {0: None, 1: None}
    verdicts, failures = flt.judge_windows(groups, rows, lambda c, t, f: [{"grounded": True}], cache)
    assert failures == 0 and verdicts == {0: {"grounded": True}, 1: None}
    assert not cache.read_text(encoding="utf-8").strip()


@pytest.mark.parametrize("response,expected", [
    ({"results": [{"i": 1, "grounded": False, "missing": "x"}, {"i": 0, "grounded": True}]},
     [{"grounded": True}, {"grounded": False, "missing": "unspecified"}]),
    ([{"grounded": True}], [{"grounded": True}, None]),
    ({"results": [{"i": 7, "grounded": True}, {"i": 0, "grounded": "yes"}]}, [None, None]),
    ("not json", [None, None]),
])
def test_client_parses_batched_verdicts(response, expected):
    client = LLMTripletExtractor.__new__(LLMTripletExtractor)
    client.prompts = {"extraction_groundedness": "system"}
    client.get_completion = Mock(return_value=response)
    facts = [{"subject": "a", "relation": "r", "object": "b"}, {"subject": "c", "relation": "r", "object": "d"}]
    assert client.check_extraction_groundedness_with_llm("ctx", "texto", facts) == expected
    payload = json.loads(client.get_completion.call_args.kwargs["user_prompt"])
    assert payload["Text"] == "texto" and payload["Facts"][1] == {"i": 1, **facts[1]}


def test_pt_prompt_is_bundled():
    from src.ontodisco.llm.openai_utils import PROMPT_FOLDER, resolve_system_prompt_paths_for_language

    path = resolve_system_prompt_paths_for_language("pt")["extraction_groundedness"]
    assert path == "pt/extraction_groundedness.txt"
    assert '"results"' in (PROMPT_FOLDER / path).read_text(encoding="utf-8")


def test_cache_is_keyed_by_judge_identity(rows, tmp_path):
    groups, _ = flt.group_rows(rows[:1], {"d1": DOC}, "source_essay_id")
    cache = tmp_path / "cache.jsonl"
    calls = []

    def judge(c, t, f):
        calls.append(1)
        return [{"grounded": True}]

    flt.judge_windows(groups, rows, judge, cache, salt="model-a")
    flt.judge_windows(groups, rows, judge, cache, salt="model-a")
    flt.judge_windows(groups, rows, judge, cache, salt="model-b")
    assert len(calls) == 2


def test_judge_identity_changes_with_model():
    cfg = lambda model: SimpleNamespace(language="pt", llm=SimpleNamespace(provider="anthropic", model=model))  # noqa: E731
    assert flt.judge_identity(cfg("a")) != flt.judge_identity(cfg("b"))


# ── Enumerations (laudo pt_aneel_rag, crítica 6) ──────────────────────────────

import pytest as _pytest

from scripts.export.filter_grounded_triplets import is_enumeration, split_rows


@_pytest.mark.parametrize("mention", [
    "alteração de titularidade, área urbana",
    "DEC, FEC e TUSD",
    "leitura; faturamento",
    "alteração de titularidade, área urbana [obrigação]",
    "geração, transmissão e distribuição",
    "negligência, dolo, erro ou omissão",
    "Plano 1, Plano 2, Plano 3",
])
def test_enumerations_are_detected(mention):
    assert is_enumeration(mention)


@_pytest.mark.parametrize("mention", [
    "art. 36 do decreto n° 5.163, de 2004",
    "Resolução Normativa nº 1.000, de 7 de dezembro de 2021",
    "Rio de Janeiro, RJ",
    "R$ 1.234,56",
    "0,0578",
    "transmissão e distribuição",
    "PRODIST Módulo 8, seção 8.1",
    "",
    # Flagged by the first version in the pt_aneel_rag mentions (revisão das correções):
    "REN 1.000, de 2021",
    "Grupo A, subgrupo A4",
    "energia ativa, em kWh",
    "unidade consumidora, exceto a de baixa renda",
    "interrupção de origem interna e programada, não ocorrida em dia crítico",
    "dispositivos de comando, proteção, medição e comunicação",
    "estratificação comercial, industrial e subterrânea",
    "duração mínima, média e máxima das interrupções",
    "indicar normas, padrões e procedimentos técnicos",
    "Edificações, obras civis e benfeitorias",
    "classe comercial, serviços e outras atividades",
    "12 MVA; 12/16/20 MVA",
    "Outras (dif/dit, deslocamento de fase, etc)",
    "Classe comercial, poder público e consumo próprio atendida pelo SDBT",
    # Known miss, accepted: a noun that looks like a participle ("conjugado")
    # reads as a clause, so this laudo example is no longer caught.
    "conjugado motor x velocidade, conjugado da carga x velocidade, corrente",
])
def test_single_things_with_commas_pass(mention):
    assert not is_enumeration(mention)


def test_enumeration_rows_are_rejected_with_reason():
    rows = [{"subject": "a", "object": "x, y e z"}, {"subject": "b", "object": "c"}]
    kept, rejected, stats = split_rows(rows, {1: {"grounded": True}}, set(), enumerations={0})
    assert [r["subject"] for r in kept] == ["b"]
    assert rejected[0]["groundedness_missing"] == "enumeration" and stats["enumeration"] == 1
