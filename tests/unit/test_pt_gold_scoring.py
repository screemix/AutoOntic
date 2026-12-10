import json
import sys

import pytest

from scripts.eval import score_gold as scorer


FACT = {"subject": "Rui", "relation": "nasceu em", "object": "Porto",
        "subject_type": "pessoa", "object_type": "cidade"}


def gold(*ids):
    return {"sentences": [{"id": i, "text": "Rui nasceu no Porto.", "triples": [dict(FACT)]}
                          for i in ids]}


def test_one_prediction_one_source_and_duplicate_predictions_are_false_positives():
    dataset = gold("a", "b")
    dataset["sentences"][0]["triples"].append(dict(FACT, subject=" RUI "))
    predictions = [
        dict(FACT, source_essay_id="a", source_chunk_id="a::0", relation="NASCEU  EM"),
        dict(FACT, source_essay_id="a", source_chunk_id="a::1"),
        dict(FACT), dict(FACT, sentence_id="unknown"),
        dict(FACT, sentence_id="a", source_document_id="b"),
        dict(FACT, sentence_id=[]),
        dict(FACT, source_essay_id="b", object=None),
        dict(FACT, source_essay_id="a", object="elsewhere"),
    ]
    report = scorer.score_gold(dataset, predictions)
    assert (report["n_gold"], report["n_matched_gold"]) == (2, 1)
    assert report["recall"] == 0.5
    assert report["precision"] == 1 / 8
    assert report["n_duplicate_gold"] == report["n_duplicate_predictions"] == 1
    assert report["n_incomplete_sourced_predictions"] == 1
    assert report["rejected_source_ids"] == dict(missing=1, unknown=1, conflicting=1, invalid=1)
    assert report["n_compared_type_labels"] == 2


def test_ids_are_opaque_and_a_known_wrong_source_cannot_match():
    dataset = gold(1, "other")
    dataset["sentences"][1]["triples"] = []
    predictions = [dict(FACT, source_document_id=v) for v in ("1", True, 1.0, "other", "", None)]
    predictions.append(dict(FACT, source_document_id=1, sentence_id=1))
    report = scorer.score_gold(dataset, predictions)
    assert report["n_matched_gold"] == 1
    assert report["precision"] == 1 / 7
    assert report["rejected_source_ids"] == dict(missing=1, unknown=1, conflicting=0, invalid=3)


@pytest.mark.parametrize("field", ["source_item_id", "source_sentence_id"])
def test_benchmark_ids_associate_facts_to_examples_but_cannot_override_conflicts(field):
    report = scorer.score_gold(gold(0), [
        {**FACT, field: 0}, {**FACT, field: 1, "source_document_id": 0},
    ])
    assert report["precision"] == .5 and report["recall"] == 1
    assert report["rejected_source_ids"]["conflicting"] == 1


def test_type_scores_are_matched_endpoint_label_comparisons_not_semantic_judgments():
    dataset = gold("scope")
    dataset["sentences"][0].update(types=["humano", "cidade", "pessoa"])
    dataset["sentences"][0]["triples"].append(dict(FACT, subject="Ana", object_type=None))
    report = scorer.score_gold(dataset, [
        dict(FACT, sentence_id="scope", subject_type="cidade", object_type="pessoa"),  # swapped
        dict(FACT, sentence_id="scope"),  # no second type judgment for duplicates
        dict(FACT, sentence_id="scope", subject="Ana", subject_type=None),
        dict(FACT, sentence_id="scope", subject="Unknown", subject_type="extraterrestre"),
    ])
    assert report["type_labels_by_role"] == {
        "subject_type": {"match": 0, "mismatch": 1, "missing_prediction": 1, "unannotated_gold": 0},
        "object_type": {"match": 0, "mismatch": 1, "missing_prediction": 0, "unannotated_gold": 1},
    }
    assert report["n_compared_type_labels"] == 2
    assert report["type_label_mismatch_rate"] == 1
    assert report["type_label_coverage"] == 2 / 3
    assert "unrelated_type_rate" not in report

    report = scorer.score_gold(gold("scope"), [
        dict(FACT, sentence_id="scope", subject_type="ser humano", object_type=" CIDADE "),
    ])
    assert report["type_label_mismatch_rate"] == 0.5
    assert report["type_labels_by_role"]["object_type"]["match"] == 1


def test_undefined_metrics_are_null_not_perfect():
    report = scorer.score_gold(gold(), [])
    for metric in ("precision", "recall", "type_label_mismatch_rate", "type_label_coverage"):
        assert report[metric] is None
    assert scorer.score_gold(gold("a"), [])["recall"] == 0
    assert scorer.score_gold(gold(), [FACT])["precision"] == 0


def test_invalid_or_ambiguous_gold_is_not_silently_overwritten():
    for dataset in (gold(False), gold([]), gold("a", "a")):
        with pytest.raises(ValueError, match="gold source ID"):
            scorer.score_gold(dataset, [])
    dataset = gold("a")
    dataset["sentences"][0]["triples"].append(dict(FACT, subject_type="papel"))
    with pytest.raises(ValueError, match="conflicting gold endpoint"):
        scorer.score_gold(dataset, [])
    dataset["sentences"][0]["triples"][1]["object"] = []
    with pytest.raises(ValueError, match="incomplete gold triple"):
        scorer.score_gold(dataset, [])


def test_cli_export_preserves_source_ids_for_scoring(tmp_path, monkeypatch, capsys):
    fixture = tmp_path / "gold.json"
    essays = tmp_path / "data" / "essays.json"
    predictions = tmp_path / "preds.jsonl"
    fixture.write_text(json.dumps(gold("doc", 0)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["score", "--gold", str(fixture), "--export-essays", str(essays)])
    scorer.main()
    docs = json.loads(essays.read_text(encoding="utf-8"))
    assert [doc["id"] for doc in docs] == ["doc", 0]
    assert all(doc["content"] == "Rui nasceu no Porto." for doc in docs)
    predictions.write_text("\n".join(json.dumps(dict(FACT, source_essay_id=d["id"])) for d in docs),
                           encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["score", "--gold", str(fixture), "--predictions", str(predictions)])
    scorer.main()
    report = json.loads(capsys.readouterr().out)
    assert report["recall"] == report["precision"] == report["type_label_coverage"] == 1
