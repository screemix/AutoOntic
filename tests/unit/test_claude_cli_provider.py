"""provider: claude_cli runs `claude -p` and parses its JSON result (subprocess mocked)."""

import json
import subprocess
from unittest import mock

import pytest

from src.ontodisco.llm.openai_utils import LLMTripletExtractor


def _extractor():
    return LLMTripletExtractor(api_key=None, model="claude-haiku-5-5", provider="claude_cli", cli_path="claude")


def _proc(payload, code=0):
    return subprocess.CompletedProcess([], code, stdout=json.dumps(payload), stderr="")


def test_cli_completion_parses_result_and_tokens():
    payload = {"is_error": False, "result": " {\"ok\": true} ",
               "usage": {"input_tokens": 3, "cache_read_input_tokens": 2, "output_tokens": 5}}
    with mock.patch("subprocess.run", return_value=_proc(payload)) as run:
        out = _extractor()._claude_cli_completion(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    # tokens count every input token; the cost weights a cache read at 0.1x
    assert out == ('{"ok": true}', 5, 5, pytest.approx(3.2))
    cmd = run.call_args.args[0]
    assert cmd[:2] == ["claude", "-p"] and "--system-prompt" in cmd and "--tools" in cmd
    assert "--effort" not in cmd
    assert run.call_args.kwargs["input"] == "hi"


def test_cli_passes_effort_when_set():
    payload = {"is_error": False, "result": "x", "usage": {}}
    ex = _extractor()
    ex.effort = "low"
    with mock.patch("subprocess.run", return_value=_proc(payload)) as run:
        ex._claude_cli_completion([{"role": "user", "content": "hi"}])
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("--effort") + 1] == "low"


def test_cli_max_tokens_stop_is_raised_once_without_retries():
    from src.ontodisco.llm.openai_utils import OutputTruncatedError

    payload = {"is_error": False, "result": '{"triplets": [', "stop_reason": "max_tokens",
               "usage": {"input_tokens": 1, "output_tokens": 32000}}
    with mock.patch("subprocess.run", return_value=_proc(payload)) as run:
        with pytest.raises(OutputTruncatedError):
            _extractor().get_completion("sys", "hi")
    assert run.call_count == 1


def test_cli_cache_writes_are_priced_by_ttl():
    usage = {"input_tokens": 10, "cache_creation_input_tokens": 100, "output_tokens": 1,
             "cache_creation": {"ephemeral_1h_input_tokens": 40, "ephemeral_5m_input_tokens": 60}}
    payload = {"is_error": False, "result": "x", "usage": usage}
    with mock.patch("subprocess.run", return_value=_proc(payload)):
        _, tokens_in, _, billable = _extractor()._claude_cli_completion([{"role": "user", "content": "hi"}])
    assert tokens_in == 110
    assert billable == pytest.approx(10 + 60 * 1.25 + 40 * 2.0)
    usage.pop("cache_creation")  # no breakdown: all writes count as 5-minute
    with mock.patch("subprocess.run", return_value=_proc(payload)):
        *_, billable = _extractor()._claude_cli_completion([{"role": "user", "content": "hi"}])
    assert billable == pytest.approx(10 + 100 * 1.25)


def test_cli_error_raises():
    with mock.patch("subprocess.run", return_value=_proc({"is_error": True, "result": "auth"}, 1)):
        with pytest.raises(RuntimeError, match="auth"):
            _extractor()._claude_cli_completion([{"role": "user", "content": "hi"}])


def test_cli_call_runs_isolated_from_user_mcp_and_settings():
    payload = {"is_error": False, "result": "x", "usage": {}}
    with mock.patch("subprocess.run", return_value=_proc(payload)) as run:
        _extractor()._claude_cli_completion([{"role": "user", "content": "hi"}])
    cmd = run.call_args.args[0]
    assert "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--mcp-config") + 1] == '{"mcpServers":{}}'
    assert cmd[cmd.index("--setting-sources") + 1] == ""


# ── Usage limit: pause and probe instead of quick retries (laudo pt_aneel_rag, crítica 3) ──

from src.ontodisco.llm import usage_gate as ug

_LIMIT = {"is_error": True, "result": "You've hit your 5-hour limit · resets 3am"}
_OK = {"is_error": False, "result": "{\"ok\": true}", "usage": {"input_tokens": 1, "output_tokens": 1}}


@pytest.fixture
def gate(monkeypatch):
    ug.USAGE_GATE.reset()
    monkeypatch.setattr(ug.USAGE_GATE, "_sleep", lambda s: None)
    monkeypatch.setattr(ug.USAGE_GATE, "probe_seconds", 0)
    monkeypatch.setattr(ug.USAGE_GATE, "max_wait_seconds", 3600)
    yield ug.USAGE_GATE
    ug.USAGE_GATE.reset()


def test_usage_limit_message_raises_usage_limit_error():
    with mock.patch("subprocess.run", return_value=_proc(_LIMIT, 1)):
        with pytest.raises(ug.UsageLimitError):
            _extractor()._claude_cli_completion([{"role": "user", "content": "hi"}])


def test_usage_limit_pauses_probes_and_retries_once(gate):
    calls = [_proc(_LIMIT, 1), _proc(_LIMIT, 1), _proc(_OK), _proc(_OK)]  # call, probe, probe, retry
    with mock.patch("subprocess.run", side_effect=calls) as run:
        out = _extractor().get_completion("sys", "hi")
    assert out == {"ok": True}
    assert run.call_count == 4, "one failed call, two probes, one retry -- no tenacity storm"
    assert gate.pauses == 1


def test_usage_limit_exhausted_raises_without_retries(gate, monkeypatch):
    monkeypatch.setattr(gate, "max_wait_seconds", 0)
    with mock.patch("subprocess.run", return_value=_proc(_LIMIT, 1)) as run:
        with pytest.raises(ug.UsageLimitExhausted):
            _extractor().get_completion("sys", "hi")
    assert run.call_count == 1
    with pytest.raises(ug.UsageLimitExhausted):
        gate.wait_open()  # later calls fail fast instead of hammering the CLI


def test_filter_does_not_record_unchecked_on_usage_limit(tmp_path):
    from scripts.export.filter_grounded_triplets import judge_windows

    def judge(context, text, facts):
        raise ug.UsageLimitExhausted("limit")

    rows = [{"subject": "a", "relation": "r", "object": "b"}]
    cache = tmp_path / "cache.jsonl"
    with pytest.raises(ug.UsageLimitError):
        judge_windows({"w": ("ctx", "text", [0])}, rows, judge, cache, max_workers=1)
    assert cache.read_text(encoding="utf-8") == ""


def test_latency_summary_reports_p95():
    ug.latency_summary(reset=True)
    for s in range(1, 101):
        ug.record_latency("m", float(s))
    summary = ug.latency_summary(reset=True)["m"]
    assert summary["calls"] == 100 and summary["p95"] == 95.0 and summary["max"] == 100.0


def test_probe_failing_for_another_reason_does_not_restart_the_wait_clock():
    """A probe that times out reopens the gate; the next limit hit must count
    from the first pause, or max_wait_seconds is never reached (revisão)."""
    now = [0.0]
    gate = ug.UsageGate(probe_seconds=100, max_wait_seconds=250,
                        sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])

    def flaky_probe():
        raise TimeoutError("probe timed out")

    for _ in range(3):                                          # t=100, 200, 300: reopened by the timeout
        gate.on_limit(flaky_probe, RuntimeError("limit"))
    with pytest.raises(ug.UsageLimitExhausted):
        gate.on_limit(flaky_probe, RuntimeError("limit"))       # 300 >= 250 since the first pause
    gate.reset()
    gate.on_limit(lambda: None, RuntimeError("limit"))          # a new run starts a new streak
    gate.note_success()
    assert gate._streak_start is None
