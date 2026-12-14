"""Canonical locations of the repository's inputs and outputs.

Scripts resolve their default paths from here instead of hardcoding ``data/...`` or
``output/...`` relative to the current directory, so commands work from any cwd. Each root
can be moved with an environment variable (e.g. large datasets on another disk):

====================  =========================  ==========================================
Constant              Env override               Contents
====================  =========================  ==========================================
``DATA_DIR``          ``AUTOONTIC_DATA_DIR``     raw and intermediate data (git-ignored)
``RAW_DIR``           ``AUTOONTIC_RAW_DIR``      source documents, e.g. ANEEL PDFs (ignored)
``INTERIM_DIR``       --                         per-corpus chunks, docs_struct, raw triplets
``PROCESSED_DIR``     --                         per-corpus filtered triplets (pipeline input)
``ANNOTATION_DIR``    --                         samples handed out for annotation
``OUTPUT_DIR``        ``AUTOONTIC_OUTPUT_DIR``   pipeline runs, evals, exports (ignored)
``RUNS_DIR``          --                         one folder per config family (``output_dir``)
``EVAL_DIR``          --                         evaluation reports
``AUDIT_DIR``         --                         chunking/extraction audit reports
``LOG_DIR``           ``AUTOONTIC_LOG_DIR``      run logs (ignored)
``CACHE_DIR``         ``AUTOONTIC_CACHE_DIR``    model/embedding caches (ignored)
``RESOURCES_DIR``     --                         curated gold data and baselines (versioned)
``CONFIGS_DIR``       --                         YAML configs (versioned)
====================  =========================  ==========================================

Sidecar files (``<x>.raw.jsonl.state.sqlite3``, ``<x>.jsonl.groundedness-cache.jsonl``,
``<x>.rejected.jsonl``) are resume state and stay next to the JSONL they belong to.

**One rule for relative paths** (YAML configs, CLI defaults, the webapp): pass them through
:func:`resolve`. A path starting with ``data/``, ``output/``, ``logs/`` or ``.cache/`` is anchored
at that root, so the env overrides above move it too; any other relative path (``configs/...``,
``resources/...``, ``tests/...``) is anchored at the repository root. Never at the cwd.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _root(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser().resolve() if value else default


DATA_DIR = _root("AUTOONTIC_DATA_DIR", REPO_ROOT / "data")
RAW_DIR = _root("AUTOONTIC_RAW_DIR", DATA_DIR / "raw")
OUTPUT_DIR = _root("AUTOONTIC_OUTPUT_DIR", REPO_ROOT / "output")
LOG_DIR = _root("AUTOONTIC_LOG_DIR", REPO_ROOT / "logs")
CACHE_DIR = _root("AUTOONTIC_CACHE_DIR", REPO_ROOT / ".cache")
RESOURCES_DIR = REPO_ROOT / "resources"
CONFIGS_DIR = REPO_ROOT / "configs"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATION_DIR = DATA_DIR / "annotation"
RUNS_DIR = OUTPUT_DIR / "runs"
EVAL_DIR = OUTPUT_DIR / "eval"
AUDIT_DIR = OUTPUT_DIR / "audit"


_ANCHORED_ROOTS = {"data": lambda: DATA_DIR, "output": lambda: OUTPUT_DIR,
                   "logs": lambda: LOG_DIR, ".cache": lambda: CACHE_DIR}


def resolve(path: str | Path) -> Path:
    """Resolve a repository path the same way from any cwd (see the module docstring).

    Absolute paths (and ``~``) are returned as given. ``data/x`` -> ``DATA_DIR/x``,
    ``output/x`` -> ``OUTPUT_DIR/x``, ``logs/x`` -> ``LOG_DIR/x``, ``.cache/x`` -> ``CACHE_DIR/x``;
    anything else relative -> ``REPO_ROOT/<path>``. A leading ``./`` is ignored.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    parts = p.parts
    if not parts:
        return REPO_ROOT
    root = _ANCHORED_ROOTS.get(parts[0])
    return root().joinpath(*parts[1:]) if root else REPO_ROOT.joinpath(*parts)


def moves_manifest() -> Path:
    """``logs/reorg_moves.tsv``: ``old<TAB>new`` per file moved by scripts/tools/migrar_layout_dados.py."""
    return LOG_DIR / "reorg_moves.tsv"


def relocated(path: str | Path) -> Path:
    """:func:`resolve`, following the data-layout migration.

    Runs made before the migration record their inputs by the old path (e.g.
    ``data/pt_aneel_triplets.jsonl`` in ``run_metadata.json``). When the resolved path no
    longer exists and the migration manifest moved it, the new location is returned.
    """
    resolved = resolve(path)
    manifest = moves_manifest()
    if resolved.exists() or Path(path).is_absolute() or not manifest.is_file():
        return resolved
    old = Path(path).as_posix()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        src, _, dst = line.partition("\t")
        if src == old and dst:
            return resolve(dst)
    return resolved


def config(name: str | Path) -> Path:
    """``configs/<name>``, e.g. ``config("pt_aneel/pt.yaml")``."""
    return CONFIGS_DIR / name


def audit_dir(corpus: str) -> Path:
    """``output/audit/<corpus>``: chunking/extraction audit reports of one corpus."""
    return AUDIT_DIR / corpus


def log_file(scope: str, name: str) -> Path:
    """``logs/<scope>/<name>.log`` (``scope`` = corpus or activity, e.g. ``pilot``, ``eval``)."""
    return LOG_DIR / scope / (name if name.endswith(".log") else f"{name}.log")


def raw(corpus: str, name: str = "") -> Path:
    """``data/raw/<corpus>/<name>``: source documents or downloaded datasets of one corpus."""
    return RAW_DIR / corpus / name


def interim(corpus: str, name: str = "") -> Path:
    """``data/interim/<corpus>/<name>``: chunks, docs_struct, raw triplets of one corpus."""
    return INTERIM_DIR / corpus / name


def processed(corpus: str, name: str = "triplets.jsonl") -> Path:
    """``data/processed/<corpus>/<name>``: filtered triplets of one corpus."""
    return PROCESSED_DIR / corpus / name


def run_dir(name: str) -> Path:
    """``output/runs/<name>``: a pipeline ``output_dir`` (holds ``checkpoints/run_N``)."""
    return RUNS_DIR / name
