"""paths.resolve(): one rule for relative paths, independent of the cwd."""
import os
import subprocess
import sys
from pathlib import Path

from src.ontodisco import paths
from src.ontodisco.core.pipeline import PipelineConfig, resolve_output_dir


def test_relative_paths_anchor_at_their_root():
    assert paths.resolve("configs/pt_aneel/pt.yaml") == paths.CONFIGS_DIR / "pt_aneel/pt.yaml"
    assert paths.resolve("./data/processed/pilot/triplets.jsonl") == paths.PROCESSED_DIR / "pilot/triplets.jsonl"
    assert paths.resolve("output/runs/pt_aneel") == paths.RUNS_DIR / "pt_aneel"
    assert paths.resolve("logs/pilot/x.log") == paths.LOG_DIR / "pilot/x.log"
    assert paths.resolve(".cache/model") == paths.CACHE_DIR / "model"
    assert paths.resolve("") == paths.REPO_ROOT


def test_absolute_paths_are_kept(tmp_path):
    assert paths.resolve(tmp_path / "a.jsonl") == tmp_path / "a.jsonl"
    assert paths.resolve(str(tmp_path)) == tmp_path


def test_resolve_ignores_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert paths.resolve("configs/seeds/aneel_rag_pt_v2.yaml").is_file()


def test_roots_follow_their_module_value(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    assert paths.resolve("data/raw/x.pdf") == tmp_path / "raw/x.pdf"


def test_env_override_applies_to_relative_config_paths(tmp_path):
    """AUTOONTIC_DATA_DIR moves `data/...` paths of a YAML config, from any cwd."""
    code = "from src.ontodisco import paths; print(paths.resolve('data/processed/c/t.jsonl'))"
    env = {**os.environ, "AUTOONTIC_DATA_DIR": str(tmp_path / "big_disk"), "PYTHONPATH": str(paths.REPO_ROOT)}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out) == (tmp_path / "big_disk/processed/c/t.jsonl").resolve()


def test_pipeline_output_dir_default_and_resolution():
    assert resolve_output_dir(PipelineConfig(corpus_id="abc")) == paths.RUNS_DIR / "abc"
    assert resolve_output_dir(PipelineConfig(output_dir="output/runs/x")) == paths.RUNS_DIR / "x"


def test_helpers():
    assert paths.config("pt_aneel/pt.yaml") == paths.CONFIGS_DIR / "pt_aneel/pt.yaml"
    assert paths.audit_dir("pilot") == paths.AUDIT_DIR / "pilot"
    assert paths.log_file("pilot", "extract") == paths.LOG_DIR / "pilot/extract.log"
    assert paths.log_file("pilot", "extract.log") == paths.LOG_DIR / "pilot/extract.log"
    assert paths.raw("mine", "essays.json") == paths.RAW_DIR / "mine/essays.json"


def test_chunking_audit_reports_default_to_output_audit_corpus():
    from src.ontodisco.chunking.__main__ import default_audit_dir

    assert default_audit_dir(paths.interim("pilot", "chunks.jsonl")) == paths.AUDIT_DIR / "pilot"
    assert default_audit_dir(paths.AUDIT_DIR / "rag_md/chunks_md.jsonl") == paths.AUDIT_DIR / "rag_md"
    assert default_audit_dir(paths.AUDIT_DIR / "chunks_depois.jsonl") == paths.AUDIT_DIR


def test_relocated_follows_the_migration_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "data")
    new = tmp_path / "data/processed/pilot/triplets.jsonl"
    new.parent.mkdir(parents=True)
    new.write_text("{}\n", encoding="utf-8")
    assert paths.relocated("data/pilot/triplets.jsonl") == tmp_path / "data/pilot/triplets.jsonl"  # no manifest
    (tmp_path / "logs").mkdir()
    paths.moves_manifest().write_text("data/pilot/triplets.jsonl\tdata/processed/pilot/triplets.jsonl\n",
                                      encoding="utf-8")
    assert paths.relocated("data/pilot/triplets.jsonl") == new
    assert paths.relocated("data/processed/pilot/triplets.jsonl") == new          # already new
    assert paths.relocated("data/other.jsonl") == tmp_path / "data/other.jsonl"   # not moved
