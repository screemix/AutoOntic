"""Load pipeline checkpoints for the Streamlit viewer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.ontodisco.hierarchy.constraints import ConstraintConfig
from src.ontodisco.core import checkpoints
from src.ontodisco.core.pipeline import config_from_dict, load_seed_labels_for_run, load_triplets
from src.ontodisco.dedup.dedup_base import normalize_label
from src.ontodisco import paths

REPO_ROOT = paths.REPO_ROOT


@dataclass
class RunBundle:
    run_dir: Path
    type_vocab: object = None
    relation_vocab: object = None
    hierarchy_result: object = None
    entity_vocab: object = None
    constraints: object = None
    triplets_path: Optional[Path] = None
    # The ConstraintConfig the run was produced with (from run_metadata.json),
    # so the Ontology Lab recomputes constraints the same way the run did.
    constraint_config: ConstraintConfig = field(default_factory=ConstraintConfig)
    seed_roots: list = field(default_factory=list)   # config.hierarchy.seed_roots of the run


def discover_runs(root: Path | None = None) -> list[Path]:
    """Every checkpoints/run_N under output/runs (paths.RUNS_DIR, which follows
    AUTOONTIC_OUTPUT_DIR), or under a given root. Never the whole repository:
    .venv/, data/ and worktrees are not searched."""
    return checkpoints.list_runs(Path(root) if root is not None else paths.RUNS_DIR)


def run_label(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    # checkpoints/run_N -> show the pipeline output_dir (may be nested, e.g. output/demo).
    output_dir = run_dir.parent.parent
    label = output_dir.name
    for base in (paths.RUNS_DIR, REPO_ROOT):
        try:
            label = output_dir.relative_to(base).as_posix()
            break
        except ValueError:
            continue
    return f"{label} / {run_dir.name}"


def _optional_checkpoint(run_dir: Path, name: str):
    if not checkpoints.has(run_dir, name):
        return None
    return checkpoints.load(run_dir, name)


def _run_config(run_dir: Path) -> dict:
    meta = Path(run_dir) / "run_metadata.json"
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("config") or {}
    except Exception:
        return {}


def _constraint_config_for(run_dir: Path) -> ConstraintConfig:
    try:
        return config_from_dict(ConstraintConfig, _run_config(run_dir).get("constraints") or {})
    except Exception:
        return ConstraintConfig()


def _seed_roots_for(run_dir: Path) -> list:
    return list((_run_config(run_dir).get("hierarchy") or {}).get("seed_roots") or [])


def _triplets_path_for(run_dir: Path) -> Optional[Path]:
    meta = run_dir / "run_metadata.json"
    if not meta.exists():
        return None
    try:
        config = json.loads(meta.read_text(encoding="utf-8")).get("config") or {}
    except Exception:
        return None
    raw = config.get("input_path")
    if not raw:
        return None
    # the pipeline's own rule (data/... -> DATA_DIR, else repo root); runs older than the
    # data-layout migration recorded the old path, which logs/reorg_moves.tsv maps to the new one
    path = paths.relocated(raw)
    return path if path.exists() else None


def load_run(run_dir: Path | str) -> RunBundle:
    run_dir = Path(run_dir)
    return RunBundle(
        run_dir=run_dir,
        type_vocab=_optional_checkpoint(run_dir, "type_dedup"),
        relation_vocab=_optional_checkpoint(run_dir, "relation_dedup"),
        hierarchy_result=_optional_checkpoint(run_dir, "hierarchy_induction"),
        entity_vocab=_optional_checkpoint(run_dir, "entity_dedup"),
        constraints=_optional_checkpoint(run_dir, "constraints"),
        triplets_path=_triplets_path_for(run_dir),
        constraint_config=_constraint_config_for(run_dir),
        seed_roots=_seed_roots_for(run_dir),
    )


def require_run_bundle() -> RunBundle:
    import streamlit as st

    run_dir = st.session_state.get("run_dir")
    if run_dir is None:
        st.error("Select a run on the Statistics page first.")
        st.stop()
    return load_run(run_dir)


@lru_cache(maxsize=8)
def load_triplets_cached(path: str) -> list[dict]:
    return load_triplets(path)


def type_label_lookup(bundle: RunBundle) -> dict[str, str]:
    """T* labels plus hierarchy-minted parents (type_h / type_seed)."""
    labels: dict[str, str] = {}
    if bundle.type_vocab is not None:
        labels.update({tid: ct.canonical_label for tid, ct in bundle.type_vocab.items.items()})
    if bundle.hierarchy_result is not None:
        for synthesized in bundle.hierarchy_result.synthesized_types:
            labels.setdefault(synthesized.type_id, synthesized.canonical_label)
    return labels


def seed_type_ids(bundle: RunBundle) -> set[str]:
    labels = type_label_lookup(bundle)
    seed_labels = load_seed_labels_for_run(bundle.run_dir)
    ids = {
        tid for tid, label in labels.items()
        if tid.startswith("type_seed") or normalize_label(label) in seed_labels
    }
    if bundle.hierarchy_result is not None:
        for edge in bundle.hierarchy_result.hierarchy.edges:
            if getattr(edge, "is_seed", False):
                ids.update((edge.child_type_id, edge.parent_type_id))
    return ids
