"""Central logging configuration.

``ONTODISCO_LOG_LEVEL`` controls verbosity for project code under
``src.ontodisco`` only. Third-party libraries are capped at WARNING by default
so DEBUG on your code does not flood the console with pymongo/urllib3 noise.

To debug a library, set ``ONTODISCO_LIB_LOG_LEVEL=DEBUG`` (applies to the
known noisy loggers listed in ``_QUIET_LOGGER_NAMES``).

Importing a module does NOT configure logging: ``get_logger`` only caps the noisy
third-party loggers, so a CLI's own ``logging.basicConfig`` still takes effect.
Entry points call :func:`configure_logging` (stderr handler + levels) and may pass
``log_file`` to also append to a file -- by convention ``logs/<corpus>/<step>.log``
(``paths.log_file``), via the ``--log`` option of :func:`add_log_argument`.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator, Optional, TypeVar

ENV_VAR = "ONTODISCO_LOG_LEVEL"
LIB_ENV_VAR = "ONTODISCO_LIB_LOG_LEVEL"
DEFAULT_LEVEL_NAME = "INFO"
_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

APP_LOGGER_ROOT = "src.ontodisco"

# Loggers that become very noisy when the root level is DEBUG.
_QUIET_LOGGER_NAMES = (
    "pymongo",
    "urllib3",
    "httpcore",
    "httpx",
    "huggingface_hub",
    "transformers",
    "filelock",
    "matplotlib",
    "fsspec",
    "asyncio",
    "openai",
    "charset_normalizer",
)

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s — %(message)s"
DATE_FORMAT = "%H:%M:%S"

_configured = False
_quieted = False
_file_handlers: dict[Path, logging.Handler] = {}


def resolve_log_level_name(level_name: Optional[str] = None) -> str:
    name = (level_name or os.getenv(ENV_VAR) or DEFAULT_LEVEL_NAME).upper()
    if name not in _VALID_LEVELS:
        return DEFAULT_LEVEL_NAME
    return name


def get_log_level(level_name: Optional[str] = None) -> int:
    return getattr(logging, resolve_log_level_name(level_name))


def _resolve_lib_log_level() -> int:
    lib_name = os.getenv(LIB_ENV_VAR)
    if lib_name and lib_name.upper() in _VALID_LEVELS:
        return getattr(logging, lib_name.upper())
    return logging.WARNING


def quiet_libraries(*, force: bool = False) -> None:
    """Cap the noisy third-party loggers. Installs no handler."""
    global _quieted
    if _quieted and not force:
        return
    lib_level = _resolve_lib_log_level()
    for name in _QUIET_LOGGER_NAMES:
        logging.getLogger(name).setLevel(lib_level)
    _quieted = True


def configure_logging(level_name: Optional[str] = None, *, log_file: str | Path | None = None,
                      force: bool = False) -> None:
    """CLI defaults: a stderr handler (if the root has none) and the levels; force
    reapplies the levels, not the handlers. ``log_file`` also appends to that file."""
    global _configured
    if not _configured or force:
        app_level = get_log_level(level_name)
        logging.basicConfig(level=app_level, format=LOG_FORMAT, datefmt=DATE_FORMAT)
        logging.getLogger(APP_LOGGER_ROOT).setLevel(app_level)
        quiet_libraries(force=True)
        _configured = True
    if log_file is not None:
        add_log_file(log_file)


def add_log_file(path: str | Path) -> Path:
    """Also append every record to ``path`` (UTF-8, parents created), formatted like
    the console handler already installed -- the file reads as a ``> log 2>&1`` would."""
    path = Path(path).resolve()
    if path in _file_handlers:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    console = next((h.formatter for h in root.handlers if h.formatter is not None), None)
    handler.setFormatter(console or logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    root.addHandler(handler)
    _file_handlers[path] = handler
    return path


AUTO_LOG = "auto"


def add_log_argument(parser, step: str) -> None:
    """``--log [PATH]``: absent = console only; bare ``--log`` = ``logs/<corpus>/<step>.log``."""
    parser.add_argument("--log", nargs="?", const=AUTO_LOG, default=None, metavar="PATH",
                        help=f"also append the log to PATH (bare --log: logs/<corpus>/{step}.log)")


def log_path(value: Optional[str], corpus: str, step: str) -> Optional[Path]:
    """The file an ``add_log_argument`` value names, or None."""
    if not value:
        return None
    if value == AUTO_LOG:
        from src.ontodisco.paths import log_file
        return log_file(corpus, step)
    return Path(value)


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``src.ontodisco`` namespace (configures no handler)."""
    quiet_libraries()
    if name.startswith(f"{APP_LOGGER_ROOT}.") or name == APP_LOGGER_ROOT:
        return logging.getLogger(name)
    return logging.getLogger(f"{APP_LOGGER_ROOT}.{name}")


T = TypeVar("T")


def progress_enabled() -> bool:
    """Whether a tqdm bar should be drawn: on a terminal, unless
    ONTODISCO_PROGRESS=0; ONTODISCO_PROGRESS=1 forces it."""
    flag = os.getenv("ONTODISCO_PROGRESS", "").strip()
    if flag in ("0", "1"):
        return flag == "1"
    return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()


def progress(iterable: Iterable[T], *, desc: str = "", total: Optional[int] = None,
             disable: bool = False, logger: Optional[logging.Logger] = None) -> Iterator[T]:
    """tqdm on a terminal; elsewhere an INFO line every 10% instead.

    A tqdm bar redirected to a file is one line of carriage returns: the
    pt_aneel_rag pipeline log had lines of 112.979 characters (laudo,
    crítica 12). ``ONTODISCO_PROGRESS=0`` turns both forms off, ``=1``
    forces the bar."""
    if disable or os.getenv("ONTODISCO_PROGRESS", "").strip() == "0":
        yield from iterable
        return
    if progress_enabled():
        from tqdm import tqdm

        yield from tqdm(iterable, desc=desc, total=total)
        return
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = None
    log = logger or get_logger("progress")
    step = max(1, (total or 0) // 10) if total else 0
    done = 0
    for item in iterable:
        yield item
        done += 1
        if step and (done % step == 0 or done == total):
            log.info("%s: %d/%d (%.0f%%)", desc or "progress", done, total, 100 * done / total)
