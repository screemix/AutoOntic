"""Tests for logging_config."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
import sys

import pytest

from src.ontodisco import logging_config as lc


@pytest.fixture(autouse=True)
def reset_logging_state(monkeypatch):
    """Isolate env and allow re-configuration between tests."""
    monkeypatch.delenv(lc.ENV_VAR, raising=False)
    monkeypatch.delenv(lc.LIB_ENV_VAR, raising=False)
    monkeypatch.setattr(lc, "_configured", False)
    loggers = [logging.getLogger(name) for name in (lc.APP_LOGGER_ROOT, *lc._QUIET_LOGGER_NAMES)]
    levels = [(logger, logger.level) for logger in loggers]
    try:
        yield
    finally:
        for logger, level in levels:
            logger.setLevel(level)


def test_app_debug_does_not_enable_pymongo_debug(monkeypatch, caplog):
    monkeypatch.setenv(lc.ENV_VAR, "DEBUG")
    lc.configure_logging(force=True)

    app_logger = logging.getLogger("src.ontodisco.dedup.dedup_base")
    pymongo_logger = logging.getLogger("pymongo.topology")

    assert app_logger.getEffectiveLevel() == logging.DEBUG
    assert pymongo_logger.getEffectiveLevel() == logging.WARNING

    with caplog.at_level(logging.DEBUG):
        app_logger.debug("app debug message")
        pymongo_logger.debug("pymongo heartbeat")

    assert "app debug message" in caplog.text
    assert "pymongo heartbeat" not in caplog.text


def test_lib_log_level_override(monkeypatch):
    monkeypatch.setenv(lc.ENV_VAR, "INFO")
    monkeypatch.setenv(lc.LIB_ENV_VAR, "DEBUG")
    lc.configure_logging(force=True)

    assert logging.getLogger("pymongo").getEffectiveLevel() == logging.DEBUG
    assert logging.getLogger("src.ontodisco").getEffectiveLevel() == logging.INFO


def test_get_logger_uses_project_namespace():
    lc.configure_logging(force=True)
    logger = lc.get_logger("OpenAIUtils")
    assert logger.name == "src.ontodisco.OpenAIUtils"


def test_force_keeps_host_handlers_and_reapplies_levels(caplog):
    root = logging.getLogger()
    before = list(root.handlers)
    lc.configure_logging("ERROR")
    lc.configure_logging("DEBUG")  # no force: keep the previous configuration
    assert logging.getLogger(lc.APP_LOGGER_ROOT).level == logging.ERROR
    lc.configure_logging("DEBUG", force=True)
    assert root.handlers == before and caplog.handler in root.handlers
    lc.get_logger("client").debug("single event")
    assert caplog.messages.count("single event") == 1


def test_fresh_cli_writes_once_to_stderr():
    program = ("from src.ontodisco.logging_config import configure_logging, get_logger; "
               "configure_logging('INFO'); configure_logging('INFO', force=True); "
               "get_logger('cli').info('cli sentinel')")
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, check=True, text=True)
    assert result.stderr.count("cli sentinel") == 1


def _run(program: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", program, *args], capture_output=True, check=True, text=True)


def test_importing_a_module_installs_no_handler_but_quiets_libraries():
    result = _run("import logging, src.ontodisco.llm.openai_utils; "
                  "print(len(logging.getLogger().handlers), logging.getLogger('httpx').level)")
    assert result.stdout.split() == ["0", str(logging.WARNING)]


def test_a_cli_basicconfig_takes_effect_after_imports():
    result = _run("import logging, src.ontodisco.llm.openai_utils; "
                  "logging.basicConfig(level=logging.INFO, format='CLI %(message)s'); "
                  "from src.ontodisco.logging_config import get_logger; get_logger('x').info('sentinel')")
    assert "CLI sentinel" in result.stderr


def test_log_file_gets_each_record_once_in_the_console_format(tmp_path):
    log = tmp_path / "logs" / "pilot" / "pipeline.log"
    result = _run("import sys; from src.ontodisco.logging_config import configure_logging, get_logger; "
                  "configure_logging(log_file=sys.argv[1]); configure_logging(log_file=sys.argv[1]); "
                  "get_logger('cli').info('file sentinel')", str(log))
    assert result.stderr.count("file sentinel") == 1
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "INFO" in lines[0] and "src.ontodisco.cli — file sentinel" in lines[0]


def test_log_path_resolves_the_log_option():
    from src.ontodisco import paths

    assert lc.log_path(None, "pilot", "pipeline") is None
    assert lc.log_path(lc.AUTO_LOG, "pilot", "pipeline") == paths.LOG_DIR / "pilot/pipeline.log"
    assert lc.log_path("x/y.log", "pilot", "pipeline") == Path("x/y.log")
