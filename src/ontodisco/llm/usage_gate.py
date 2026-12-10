"""Shared pause gate for account usage limits, and per-model call latency.

The ``claude -p`` provider runs on the account of ``claude login``, which has
a rolling usage limit ("You've hit your 5-hour limit"). Treated as an ordinary
error, the limit burned 11.837 + 13.089 quick retries in the pt_aneel_rag run
and left 695 windows incomplete (laudo pt_aneel_rag, crítica 3). Here, the
first worker that hits the limit closes a process-wide gate and probes the
CLI every ``probe_seconds``; every other worker waits at the gate instead of
retrying. When a probe succeeds the gate opens and the workers retry their
call. After ``max_wait_seconds`` the gate gives up and every waiting call
raises :class:`UsageLimitExhausted`, which callers must not record as a
model verdict (e.g. "unchecked") -- the run stops and is resumed later.

No heavy imports: callers that only need the exception types import this
module without loading the LLM SDKs.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import defaultdict
from typing import Callable

logger = logging.getLogger("src.ontodisco.UsageGate")

# Texts the CLI uses for an account usage/rate limit. Matched against the
# error text of a failed call only, never against a model answer.
USAGE_LIMIT_RE = re.compile(
    r"hit your [\w\s-]{0,30}limit|usage limit|rate[ _-]?limit|limit (?:will )?reset|too many requests|\b429\b",
    re.IGNORECASE,
)


class UsageLimitError(RuntimeError):
    """The account hit its usage limit; the call itself was fine."""


class UsageLimitExhausted(UsageLimitError):
    """The limit did not reset within the configured maximum wait."""


def is_usage_limit_message(text: str) -> bool:
    return bool(text) and bool(USAGE_LIMIT_RE.search(text))


class UsageGate:
    def __init__(self, probe_seconds: float = 600.0, max_wait_seconds: float = 6 * 3600.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.probe_seconds = probe_seconds
        self.max_wait_seconds = max_wait_seconds
        self._sleep = sleep
        self._clock = clock
        self._cond = threading.Condition()
        self._paused = False
        self._exhausted: UsageLimitExhausted | None = None
        # Start of the current streak of pauses. Cleared only by a real call
        # that succeeds (note_success): a probe that fails for another reason
        # reopens the gate, and the next limit hit must not restart the clock,
        # or max_wait_seconds is never reached.
        self._streak_start: float | None = None
        self.pauses = 0
        self.paused_seconds = 0.0

    def configure(self, *, probe_seconds: float | None = None, max_wait_seconds: float | None = None) -> None:
        if probe_seconds is not None:
            self.probe_seconds = float(probe_seconds)
        if max_wait_seconds is not None:
            self.max_wait_seconds = float(max_wait_seconds)

    def reset(self) -> None:
        """New run: forget an exhausted limit and the counters (a long-lived
        process such as the webapp otherwise fails every later run)."""
        with self._cond:
            self._paused = False
            self._exhausted = None
            self._streak_start = None
            self.pauses = 0
            self.paused_seconds = 0.0
            self._cond.notify_all()

    def note_success(self) -> None:
        """A real call succeeded: the limit is really gone."""
        if self._streak_start is not None:
            with self._cond:
                self._streak_start = None

    def wait_open(self) -> None:
        """Block while another worker is waiting out the limit."""
        with self._cond:
            while self._paused:
                self._cond.wait()
            if self._exhausted is not None:
                raise self._exhausted

    def on_limit(self, probe: Callable[[], None], error: BaseException) -> None:
        """Called by a worker whose call hit the limit. The first such worker
        probes until the limit resets; the others wait. Returns when the
        caller should retry its call; raises UsageLimitExhausted otherwise."""
        with self._cond:
            if self._exhausted is not None:
                raise self._exhausted
            if self._paused:
                while self._paused:
                    self._cond.wait()
                if self._exhausted is not None:
                    raise self._exhausted
                return
            self._paused = True
            self.pauses += 1
            now = self._clock()
            if self._streak_start is None:
                self._streak_start = now
            started = self._streak_start
            resumed_at = now
        logger.warning("Usage limit hit (%s); pausing all LLM calls and probing every %.0f s (giving up after %.1f h)",
                       str(error)[:200], self.probe_seconds, self.max_wait_seconds / 3600)
        exhausted = None
        try:
            while True:
                if self._clock() - started >= self.max_wait_seconds:
                    exhausted = UsageLimitExhausted(
                        f"usage limit did not reset within {self.max_wait_seconds / 3600:.1f} h: {str(error)[:200]}")
                    break
                self._sleep(self.probe_seconds)
                try:
                    probe()
                except UsageLimitError as probe_error:
                    logger.info("Usage limit still active after %.0f min: %s",
                                (self._clock() - started) / 60, str(probe_error)[:120])
                    continue
                except Exception as probe_error:  # some other failure: the limit itself is gone
                    logger.info("Usage-limit probe failed for another reason (%s); resuming", str(probe_error)[:120])
                break
        finally:
            waited = self._clock() - resumed_at
            with self._cond:
                self.paused_seconds += waited
                self._exhausted = exhausted
                self._paused = False
                self._cond.notify_all()
        if exhausted is not None:
            logger.error("%s", exhausted)
            raise exhausted
        logger.info("Usage limit lifted after %.0f min (%.0f min since the first pause); resuming LLM calls",
                    waited / 60, (self._clock() - started) / 60)


USAGE_GATE = UsageGate()


# ── Latency ────────────────────────────────────────────────────────────────────

_LAT_LOCK = threading.Lock()
_LATENCIES: dict[str, list[float]] = defaultdict(list)


def record_latency(model: str, seconds: float) -> None:
    with _LAT_LOCK:
        _LATENCIES[model].append(seconds)


def latency_summary(reset: bool = False) -> dict[str, dict[str, float]]:
    """Per model: number of successful calls and p50/p95/max seconds. The
    laudo asks to set the CLI timeout from the measured p95, not by guess."""
    with _LAT_LOCK:
        data = {m: sorted(v) for m, v in _LATENCIES.items() if v}
        if reset:
            _LATENCIES.clear()
    out = {}
    for model, values in data.items():
        def pct(q: float) -> float:
            return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]
        out[model] = {"calls": len(values), "p50": round(pct(0.50), 2), "p95": round(pct(0.95), 2),
                      "max": round(values[-1], 2)}
    return out
