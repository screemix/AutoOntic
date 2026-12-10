"""Semantic gold scoring (LLM matcher mocked) and the passage sampler."""

import json

import pytest

from scripts.eval import sample_gold_passages as sampler
from scripts.eval.score_gold import score_gold_semantic

GOLD = {"sentences": [
    {"id": "a", "text": "...", "triples": [
        {"subject": "Distribuidora", "relation": "deve enviar", "object": "base de dados"},
        {"subject": "Distribuidora", "relation": "tem prazo de", "object": "30 dias"},
        {"subject": "ANEEL", "relation": "regula", "object": "distribuidora"},
    ]},
    {"id": "b", "text": "...", "triples": [{"subject": "x", "relation": "r", "object": "y"}]},
]}


def _p(source, s, r, o):
    return {"source_essay_id": source, "subject": s, "relation": r, "object": o}


PREDICTIONS = [
    _p("a", "distribuidora", "deve enviar", "base de dados"),   # exact
    _p("a", "distribuidora", "deve enviar", "base de dados"),   # duplicate
    _p("a", "distribuidora", "possui prazo de", "30 dias"),     # paraphrase
    _p("a", "distribuidora", "é regulada por", "ANEEL"),        # inverse
    _p("b", "y", "z", "w"),                                     # wrong
]


def fake_matcher(gold_key, candidates):
    for i, (s, r, o) in enumerate(candidates):
        if gold_key[2] == "30 dias" and o == "30 dias":
            return {"match": i, "direction": "same"}
        if gold_key[0] == "aneel" and o == "aneel":
            return {"match": i, "direction": "inverse"}
    return {"match": None}


def test_semantic_pass_after_exact():
    report = score_gold_semantic(GOLD, PREDICTIONS, fake_matcher)
    assert report["n_exact_matches"] == 1
    assert report["n_semantic_matches"] == 2 and report["n_inverse_matches"] == 1
    assert report["semantic_recall"] == pytest.approx(3 / 4)
    assert report["semantic_precision"] == pytest.approx(3 / 5)


def test_a_prediction_matches_one_gold_fact_and_failures_are_separate():
    calls = []

    def greedy(gold_key, candidates):
        calls.append(len(candidates))
        return {"match": 0}

    report = score_gold_semantic(GOLD, PREDICTIONS, greedy)
    assert report["n_semantic_matches"] == 3  # 2 left in "a" + 1 in "b", each consumed once
    assert calls == [2, 1, 1]

    def broken(gold_key, candidates):
        raise RuntimeError("api down")

    report = score_gold_semantic(GOLD, PREDICTIONS, broken)
    assert report["n_judge_failures"] == 3 and report["n_semantic_matches"] == 0


def test_sampler_spreads_over_documents_and_is_reproducible(tmp_path):
    para = "Art. {i}º A distribuidora deve cumprir o prazo estabelecido nesta resolução normativa, " * 3
    docs = [{"id": d, "content": "\n\n".join(para.format(i=i) for i in range(10)) + "\n\nx"}
            for d in ("d1", "d2")]
    first = sampler.sample(docs, 6, 0, 150, 1200)
    assert first == sampler.sample(docs, 6, 0, 150, 1200)
    assert [s["id"].split("#")[0] for s in first].count("d1") == 3
    assert all(s["triples"] == [] and len(s["text"]) >= 150 for s in first)
    src = tmp_path / "docs.json"
    src.write_text(json.dumps(docs), encoding="utf-8")
    out = tmp_path / "gold.json"
    assert sampler.main(["--documents", str(src), "--output", str(out), "--n", "3"]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["sentences"]) == 3
    with pytest.raises(SystemExit):
        sampler.main(["--documents", str(src), "--output", str(out)])
