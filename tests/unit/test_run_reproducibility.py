"""Run metadata, LLM-change warning, cache identity and progress logging (laudo pt_aneel_rag, item 11)."""

import json
import logging
from types import SimpleNamespace

from src.ontodisco.core.pipeline import _git_state, warn_if_llm_changed
from src.ontodisco.logging_config import progress


def test_git_state_records_commit_and_dirty_flag():
    state = _git_state()
    assert state is None or (len(state["commit"]) == 40 and isinstance(state["dirty"], bool))


def test_resume_with_another_model_warns(tmp_path):
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"llm": {"provider": "claude_cli", "model": "claude-sonnet-5-5"}}), encoding="utf-8")
    cfg = SimpleNamespace(llm=SimpleNamespace(provider="claude_cli", model="claude-haiku-5-5"))
    assert "claude-sonnet-5-5 -> claude_cli/claude-haiku-5-5" in warn_if_llm_changed(tmp_path, cfg)
    cfg.llm.model = "claude-sonnet-5-5"
    assert warn_if_llm_changed(tmp_path, cfg) is None


def test_progress_logs_lines_instead_of_a_bar_outside_a_terminal(monkeypatch, caplog):
    monkeypatch.delenv("ONTODISCO_PROGRESS", raising=False)
    log = logging.getLogger("test.progress")
    with caplog.at_level("INFO", logger="test.progress"):
        assert list(progress(range(20), desc="band", logger=log)) == list(range(20))
    lines = [r.getMessage() for r in caplog.records]
    assert lines[-1] == "band: 20/20 (100%)" and len(lines) == 10
    assert all(len(line) < 100 for line in lines)


def test_filter_warns_when_cache_is_from_another_judge(tmp_path, caplog):
    from scripts.export.filter_grounded_triplets import judge_windows

    cache = tmp_path / "c.jsonl"
    cache.write_text(json.dumps({"digest": "x", "verdicts": [], "identity": "old-model"}) + "\n", encoding="utf-8")
    with caplog.at_level("WARNING"):
        judge_windows({}, [], lambda *a: [], cache, salt="new-model")
    assert any("from another judge" in r.getMessage() for r in caplog.records)


def test_resume_after_crash_compares_with_the_start_stamp(tmp_path):
    """No run_metadata.json after a crash: the stamp written at start is used."""
    from src.ontodisco.core.pipeline import _write_llm_stamp
    cfg = SimpleNamespace(llm=SimpleNamespace(provider="claude_cli", model="claude-sonnet-5-5", effort=None))
    _write_llm_stamp(tmp_path, cfg)
    cfg.llm.model = "claude-haiku-5-5"
    assert "claude-sonnet-5-5 -> claude_cli/claude-haiku-5-5" in warn_if_llm_changed(tmp_path, cfg)


def test_stage_models_rejects_unknown_step():
    import pytest
    from src.ontodisco.core.pipeline import LLMConfig

    with pytest.raises(ValueError, match="unknown step"):
        LLMConfig(stage_models={"export": "claude-sonnet-5-5"})


def test_extraction_and_filter_models_come_from_stage_models():
    from src.ontodisco.core.pipeline import LLMConfig, PipelineConfig
    from src.ontodisco.llm.llm_client import llm_client_kwargs, stage_model

    config = PipelineConfig(llm=LLMConfig(provider="claude_cli", model="claude-haiku-5-5",
                                          stage_models={"extraction": "claude-sonnet-5-5"}))
    assert llm_client_kwargs(config, model=stage_model(config.llm, "extraction"))["model"] == "claude-sonnet-5-5"
    assert stage_model(config.llm, "grounding_filter") == "claude-haiku-5-5"


def test_resume_warns_when_only_one_step_changed_model(tmp_path):
    from src.ontodisco.core.pipeline import LLMConfig, _write_llm_stamp

    cfg = SimpleNamespace(llm=LLMConfig(provider="claude_cli", model="claude-haiku-5-5",
                                        stage_models={"hierarchy_induction": "claude-sonnet-5-5"}))
    _write_llm_stamp(tmp_path, cfg)
    assert warn_if_llm_changed(tmp_path, cfg) is None
    cfg.llm.stage_models = {}
    message = warn_if_llm_changed(tmp_path, cfg)
    assert "hierarchy_induction: claude-sonnet-5-5 -> claude-haiku-5-5" in message
    assert "entity_dedup" not in message


def test_resume_of_a_run_without_stage_models_warns_for_the_changed_step(tmp_path):
    """The December run recorded only `model`: every step ran on it. Moving one
    step to another model on resume must still warn, once, for that step."""
    from src.ontodisco.core.pipeline import LLMConfig

    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"llm": {"provider": "claude_cli", "model": "claude-haiku-5-5"}}), encoding="utf-8")
    cfg = SimpleNamespace(llm=LLMConfig(provider="claude_cli", model="claude-haiku-5-5",
                                        stage_models={"hierarchy_induction": "claude-sonnet-5-5"}))
    message = warn_if_llm_changed(tmp_path, cfg)
    assert message.count("->") == 1 and "hierarchy_induction: claude-haiku-5-5 -> claude-sonnet-5-5" in message
    # default changed for every step: one line, not one per step
    cfg = SimpleNamespace(llm=LLMConfig(provider="claude_cli", model="claude-sonnet-5-5"))
    assert warn_if_llm_changed(tmp_path, cfg).count("->") == 1


def test_each_step_gets_the_client_of_its_model(tmp_path, monkeypatch):
    """llm.stage_models: one client per distinct model, handed to its step."""
    from unittest.mock import Mock

    from src.ontodisco.core import pipeline

    class _Stop(Exception):
        pass

    clients: dict[str, Mock] = {}

    def factory(**kwargs):
        client = Mock(model=kwargs["model"])
        client.get_usage_snapshot.return_value = {"cost_usd": 0}
        clients[kwargs["model"]] = client
        return client

    used: dict[str, str] = {}

    def step(name, position=None):
        def run(*args, **kwargs):
            llm = kwargs.get("llm_extractor") or args[position]
            used[name] = llm.model
            if name == "constraints":
                raise _Stop
            return Mock()
        return run

    monkeypatch.setattr(pipeline, "LLMTripletExtractor", factory)
    monkeypatch.setattr(pipeline, "load_triplets", lambda path: [])
    monkeypatch.setattr(pipeline, "_save_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "update_relation_type_map", lambda rv, tv: rv)
    monkeypatch.setattr(pipeline, "_merge_synthesized_types_into_vocab", lambda tv, h: tv)
    monkeypatch.setattr(pipeline, "deduplicate_relations", step("relation_dedup"))
    monkeypatch.setattr(pipeline, "deduplicate_types", step("type_dedup"))
    monkeypatch.setattr(pipeline, "induce_hierarchy", step("hierarchy_induction", position=2))
    monkeypatch.setattr(pipeline, "deduplicate_entities", step("entity_dedup"))
    monkeypatch.setattr(pipeline, "induce_constraints", step("constraints"))

    config = pipeline.PipelineConfig(output_dir=str(tmp_path))
    config.llm.provider, config.llm.model = "claude_cli", "claude-haiku-5-5"
    config.llm.stage_models = {"hierarchy_induction": "claude-sonnet-5-5"}
    try:
        pipeline.run_pipeline(config)
    except _Stop:
        pass
    assert used == {"relation_dedup": "claude-haiku-5-5", "type_dedup": "claude-haiku-5-5",
                    "hierarchy_induction": "claude-sonnet-5-5", "entity_dedup": "claude-haiku-5-5",
                    "constraints": "claude-haiku-5-5"}
    assert set(clients) == {"claude-haiku-5-5", "claude-sonnet-5-5"}


def test_old_metadata_without_provider_does_not_warn(tmp_path):
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"config": {"llm": {"model": "gpt-4o"}}}), encoding="utf-8")
    cfg = SimpleNamespace(llm=SimpleNamespace(provider="openai", model="gpt-4o"))
    assert warn_if_llm_changed(tmp_path, cfg) is None
