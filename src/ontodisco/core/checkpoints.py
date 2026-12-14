"""Pipeline checkpoints: ``<output_dir>/checkpoints/run_<n>/<step>.pkl``.

The public API for everything that reads or writes runs -- the pipeline, the export and
evaluation scripts, the webapp -- instead of private helpers of ``core.pipeline`` or a local
copy of "find run_<n> or the latest one". Pickles written before the subpackage split load
through ``src/ontodisco/_legacy.py``.
"""

from __future__ import annotations

import logging
import os
import pickle
import re
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

RUN_DIR_RE = re.compile(r"^run_(\d+)$")


def run_numbers(checkpoints_root: Path) -> list[int]:
    """Sorted ``n`` of the ``run_<n>`` directories under ``checkpoints_root``."""
    checkpoints_root = Path(checkpoints_root)
    if not checkpoints_root.exists():
        return []
    numbers = []
    for child in checkpoints_root.iterdir():
        m = RUN_DIR_RE.match(child.name)
        if m and child.is_dir():
            numbers.append(int(m.group(1)))
    return sorted(numbers)


def find_run(output_dir: Path, run: int | None = None) -> Path:
    """``<output_dir>/checkpoints/run_<run>``, or the highest-numbered run when ``run`` is None.
    Raises FileNotFoundError when it does not exist."""
    checkpoints_root = Path(output_dir) / "checkpoints"
    if run is not None:
        run_dir = checkpoints_root / f"run_{run}"
        if not run_dir.is_dir():
            raise FileNotFoundError(f"No such run directory: {run_dir}")
        return run_dir
    existing = run_numbers(checkpoints_root)
    if not existing:
        raise FileNotFoundError(f"No run_<n> directories found under {checkpoints_root}")
    return checkpoints_root / f"run_{existing[-1]}"


def list_runs(root: Path) -> list[Path]:
    """Every ``checkpoints/run_<n>`` below ``root`` (any depth), sorted by output_dir and number."""
    root = Path(root)
    runs: list[Path] = []
    if not root.is_dir():
        return runs
    for checkpoints_root in root.rglob("checkpoints"):
        if checkpoints_root.is_dir():
            runs.extend(checkpoints_root / f"run_{n}" for n in run_numbers(checkpoints_root))
    runs.sort(key=lambda p: (str(p.parent.parent).casefold(), int(RUN_DIR_RE.match(p.name).group(1))))
    return runs


def allocate_run_dir(output_dir: Path, *, resume: bool) -> Path:
    """Pick (and create) the ``checkpoints/run_<n>`` directory for one pipeline invocation.

    resume=True continues the highest-numbered existing run (or starts run_1 if none exist).
    resume=False always allocates a brand new run_<n> one past the highest existing number, so
    fresh runs never overwrite a previous run's checkpoints/metadata.
    """
    checkpoints_root = Path(output_dir) / "checkpoints"
    existing = run_numbers(checkpoints_root)
    if resume:
        run_number = existing[-1] if existing else 1
    else:
        run_number = (existing[-1] + 1) if existing else 1
    while True:
        run_dir = checkpoints_root / f"run_{run_number}"
        try:
            run_dir.mkdir(parents=True, exist_ok=resume)
            break
        except FileExistsError:
            if resume or not run_dir.is_dir():
                raise
            # Another fresh invocation claimed this number after our directory
            # listing. Never mix their checkpoints or give both the same UUID.
            run_number += 1
    logger.info("Using run directory: %s (resume=%s)", run_dir, resume)
    return run_dir


def path(run_dir: Path, step: str) -> Path:
    return Path(run_dir) / f"{step}.pkl"


def has(run_dir: Path, step: str) -> bool:
    return path(run_dir, step).exists()


def save(run_dir: Path, step: str, obj) -> None:
    """Write ``<run_dir>/<step>.pkl`` atomically: resume treats existence as completion."""
    target = path(run_dir, step)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    logger.info("Checkpoint saved: %s", target)


def load(run_dir: Path, step: str):
    source = path(run_dir, step)
    with open(source, "rb") as f:
        obj = pickle.load(f)
    logger.info("Checkpoint loaded: %s", source)
    return obj
