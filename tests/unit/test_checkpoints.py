"""core.checkpoints: the one place that knows the checkpoints/run_<n>/<step>.pkl layout."""

import pickle

import pytest

from src.ontodisco.core import checkpoints, pipeline


def _make_runs(output_dir, *numbers):
    for n in numbers:
        (output_dir / "checkpoints" / f"run_{n}").mkdir(parents=True)


def test_run_numbers_are_numeric_and_ignore_strays(tmp_path):
    _make_runs(tmp_path, 10, 2, 1)
    root = tmp_path / "checkpoints"
    (root / "run_x").mkdir()
    (root / "run_3").write_text("a file, not a run")
    assert checkpoints.run_numbers(root) == [1, 2, 10]
    assert checkpoints.run_numbers(tmp_path / "missing") == []


def test_find_run_latest_specific_and_missing(tmp_path):
    _make_runs(tmp_path, 1, 2, 10)
    assert checkpoints.find_run(tmp_path) == tmp_path / "checkpoints" / "run_10"
    assert checkpoints.find_run(tmp_path, 2) == tmp_path / "checkpoints" / "run_2"
    with pytest.raises(FileNotFoundError):
        checkpoints.find_run(tmp_path, 7)
    with pytest.raises(FileNotFoundError):
        checkpoints.find_run(tmp_path / "empty")


def test_list_runs_walks_nested_output_dirs_in_order(tmp_path):
    _make_runs(tmp_path / "b", 10, 2)
    _make_runs(tmp_path / "a" / "nested", 1)
    assert checkpoints.list_runs(tmp_path) == [
        tmp_path / "a" / "nested" / "checkpoints" / "run_1",
        tmp_path / "b" / "checkpoints" / "run_2",
        tmp_path / "b" / "checkpoints" / "run_10",
    ]
    assert checkpoints.list_runs(tmp_path / "missing") == []


def test_allocate_resume_continues_and_fresh_never_reuses(tmp_path):
    first = checkpoints.allocate_run_dir(tmp_path, resume=True)
    assert first == tmp_path / "checkpoints" / "run_1" and first.is_dir()
    assert checkpoints.allocate_run_dir(tmp_path, resume=True) == first
    second = checkpoints.allocate_run_dir(tmp_path, resume=False)
    assert second == tmp_path / "checkpoints" / "run_2"


def test_save_load_has_round_trip_is_plain_pickle(tmp_path):
    run = tmp_path / "checkpoints" / "run_1"
    assert not checkpoints.has(run, "type_dedup")
    checkpoints.save(run, "type_dedup", {"T1": {"label", "rótulo"}})
    assert checkpoints.has(run, "type_dedup")
    assert checkpoints.load(run, "type_dedup") == {"T1": {"label", "rótulo"}}
    with open(checkpoints.path(run, "type_dedup"), "rb") as f:
        assert pickle.load(f) == {"T1": {"label", "rótulo"}}
    assert [p.name for p in run.iterdir()] == ["type_dedup.pkl"]  # no temp file left behind


def test_pipeline_private_names_are_the_public_api():
    assert pipeline._save_checkpoint is checkpoints.save
    assert pipeline._load_checkpoint is checkpoints.load
    assert pipeline._has_checkpoint is checkpoints.has
    assert pipeline._existing_run_numbers is checkpoints.run_numbers
