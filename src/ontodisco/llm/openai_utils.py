from __future__ import annotations

import openai

# import os
# from dotenv import load_dotenv, find_dotenv
from tenacity import (
    retry,
    retry_if_not_exception_type,
    wait_random_exponential,
    before_sleep_log,
    stop_after_attempt,
    stop_never
)
import logging
import os
import shutil
import subprocess
import sys
import json
import re
import threading
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Union, Optional
import time
import tenacity
import httpx

from src.ontodisco.logging_config import get_logger
from src.ontodisco.llm.usage_gate import (
    USAGE_GATE,
    UsageLimitError,
    is_usage_limit_message,
    record_latency,
)

# Configure logging
logger = get_logger("OpenAIUtils")

# _ = load_dotenv(find_dotenv())
# OpenAI
MAX_ATTEMPTS = 1

# Model prices are logged once per process, not once per worker/extractor.
_PRICE_LOGGED: set[str] = set()
_PRICE_LOCK = threading.Lock()

def normalize_cluster_groups(response) -> list | None:
    """The groups list of a cluster-verification answer, whatever its shape:
    {"groups": [...]}, the {"merged"/"split"} variant, or a bare list
    (which used to raise AttributeError: 'list' object has no attribute
    'get' -- laudo pt_aneel_rag, crítica 13). None when the answer is not
    JSON at all."""
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        groups = response.get("groups")
        if not groups:
            groups = response.get("merged") or response.get("split") or []
        return groups if isinstance(groups, list) else [groups]
    return None


def _well_formed_groups(groups) -> bool:
    return bool(groups) and isinstance(groups, list) and all(
        isinstance(g, dict) and isinstance(g.get("members"), list)
        and isinstance(g.get("canonical_label"), str) and g.get("canonical_label")
        and all(isinstance(m, str) for m in g["members"]) for g in groups)


def _member_group_counts(groups: list) -> dict[str, int]:
    """Normalised candidate -> number of groups holding it. A candidate
    repeated inside one group counts once: that is not "in two groups"."""
    seen: dict[str, int] = {}
    for g in groups:
        for key in {m.lower().strip() for m in g["members"]}:
            seen[key] = seen.get(key, 0) + 1
    return seen


def cluster_group_damage(groups: list | None, members: list[str]) -> int:
    """How many candidates an answer gets visibly wrong: all of them when it
    is not usable at all (not JSON, empty, malformed), else the candidates in
    two groups plus those left out plus any surplus groups. Used to decide
    whether a re-ask improved the answer; counting error lines instead let a
    malformed re-ask (one error line) replace a usable first answer with two."""
    if not _well_formed_groups(groups):
        return len(members)
    wanted = {m.lower().strip() for m in members}
    seen = _member_group_counts(groups)
    twice = sum(1 for k, n in seen.items() if n > 1)
    missing = sum(1 for k in wanted if k not in seen)
    return twice + missing + max(0, len(groups) - len(members))


def cluster_group_errors(groups: list | None, members: list[str]) -> list[str]:
    """Problems in a cluster-verification answer that are clearly errors,
    worth one corrected re-ask: not JSON, malformed groups, a candidate in
    two groups, a candidate left out, more groups than candidates. A member
    spelled differently from every candidate is NOT an error here (it may be
    a better name); it is only counted downstream."""
    if groups is None:
        return ["the answer was not the JSON object described in the instructions"]
    if not groups:
        return ["the answer had no groups"]
    errors: list[str] = []
    if not _well_formed_groups(groups):
        return ['every group must be {"canonical_label": "<text>", "members": ["<candidate>", ...]}']
    wanted = {m.lower().strip(): m for m in members}
    seen = _member_group_counts(groups)
    twice = [wanted.get(k, k) for k, n in seen.items() if n > 1]
    if twice:
        errors.append(f"these candidates appear in more than one group: {twice}")
    missing = [m for k, m in wanted.items() if k not in seen]
    if missing:
        errors.append(f"these candidates are missing from every group: {missing}")
    if len(groups) > len(members):
        errors.append(f"{len(groups)} groups for {len(members)} candidates")
    return errors


class OutputTruncatedError(RuntimeError):
    """The answer hit the output-token limit. Asking again with the same input
    truncates again, so it is never retried or format-repaired; shrink the
    window (extraction.max_chars / table_max_chars) instead."""


def _looks_truncated(raw) -> bool:
    """An answer that opens a JSON value and breaks off at its very end."""
    if not isinstance(raw, str):
        return False
    text = raw.strip()
    if not text.startswith(("{", "[")):
        return False
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return error.pos >= len(text) - 5
    return False


# Retries skip the usage limit (waited out at the shared gate,
# utils/usage_gate.py: quick retries only burn the window) and a truncated
# answer (the same input truncates again).
_NO_RETRY = (UsageLimitError, OutputTruncatedError)
_RETRY = dict(
    retry=retry_if_not_exception_type(_NO_RETRY),
    wait=wait_random_exponential(multiplier=1, max=60),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    stop=stop_after_attempt(5),
)

PROMPT_FOLDER = Path(__file__).resolve().parents[1] / "prompts"

DEFAULT_SYSTEM_PROMPT_PATHS = {
    "triplet_extraction": "prompt_1_with_types_and_qualifiers.txt",
    # Appended to triplet_extraction when a window has a read-only "Context"
    # (overlap tail or structural breadcrumb + ancestors' enunciados).
    "triplet_extraction_context": "context_rules.txt",
    # Appended when the window body carries [[Dn]] device markers (per-device provenance).
    "triplet_extraction_dispositivo": "dispositivo_rules.txt",
    # Appended when the Context lists the chunker's resolved remissões (§4.2 step 2).
    "triplet_extraction_remissoes": "remissoes_rules.txt",
    # extraction.mode: normativo (§4.2 step 3) replaces triplet_extraction with this prompt.
    "triplet_extraction_normativo": "prompt_normativo.txt",
    "cluster_entity_types": "cluster_entity_types.txt",
    "cluster_entity_names": "cluster_entity_names.txt",
    "cluster_relations": "cluster_relations.txt",
    # canonicalization.definitions (§4.2 step 5): one definition per relation form, embedded with it.
    "relation_definition": "relation_definition.txt",
    "hierarchy_parent_check": "hierarchy_parent_check.txt",
    "hierarchy_child_check": "hierarchy_child_check.txt",
    "hierarchy_regroup": "hierarchy_regroup.txt",
    "relation_direction": "relation_direction.txt",
    "triple_match": "triple_match.txt",
    "type_compare": "type_compare.txt",
    "gold_triple_groundedness": "gold_triple_groundedness.txt",
    "extraction_groundedness": "extraction_groundedness.txt",
    "question_entity_extractor": "question_entity_extraction.txt",
    "question_entity_ranker": "question_entity_ranker.txt",
    "qa": "qa_answer.txt",
    "link_entity_type": "link_entity_type.txt",
    "link_relation": "link_relation.txt",
}


def resolve_system_prompt_paths_for_language(language: str) -> Dict[str, str]:
    """Resolve bundled prompts relative to PROMPT_FOLDER, with English fallback."""
    paths = {}
    for key, filename in DEFAULT_SYSTEM_PROMPT_PATHS.items():
        localized = Path(language) / filename
        if (PROMPT_FOLDER / localized).is_file():
            paths[key] = localized.as_posix()
        else:
            paths[key] = f"en/{filename}"
            logger.warning(
                "No %s prompt variant for language=%r (looked for %s) -- "
                "falling back to the English default for this prompt",
                key, language, localized,
            )
    return paths


# Anthropic prompt-cache pricing relative to the base input price: reads cost
# 0.1x, 5-minute writes 1.25x and 1-hour writes 2x.
CACHE_READ_FACTOR = 0.1
CACHE_WRITE_5M_FACTOR = 1.25
CACHE_WRITE_1H_FACTOR = 2.0


def _billable_input(uncached: int, cache_read: int = 0, cache_write_5m: int = 0, cache_write_1h: int = 0) -> float:
    """Input tokens weighted by cache pricing, in base-input-price units."""
    return (uncached + CACHE_READ_FACTOR * cache_read
            + CACHE_WRITE_5M_FACTOR * cache_write_5m + CACHE_WRITE_1H_FACTOR * cache_write_1h)


def _split_cache_writes(total_write: int, detail) -> tuple[int, int]:
    """(5-minute, 1-hour) cache writes; without a breakdown all count as 5-minute."""
    one_hour = 0
    if isinstance(detail, dict):
        one_hour = int(detail.get("ephemeral_1h_input_tokens") or 0)
    elif detail is not None:
        one_hour = int(getattr(detail, "ephemeral_1h_input_tokens", 0) or 0)
    one_hour = min(one_hour, total_write)
    return total_write - one_hour, one_hour


def _fold_label(text: str) -> str:
    """Case-, accent- and whitespace-insensitive key for matching a surface
    form against the (sometimes rewritten) keys an LLM answers with."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.casefold().split())


class LLMTripletExtractor:
    """A class for extracting and processing knowledge graph triplets using OpenAI's LLMs."""

    MODEL_PRICES = {
        "gpt-4o": {"input": 2.5, "output": 10},
        "gpt-4o-mini": {"input": 0.15, "output": 0.6},
        "gpt-4.1-mini": {"input": 0.4, "output": 1.6},
        "gpt-4.1": {"input": 2.0, "output": 8.0},
        "Meta-llama/Llama-3.3-70B-Instruct": {"input": 0.04, "output": 0.12},
        "qwen/qwen3-32b": {"input": 0.05, "output": 0.2},
        "Openai/Gpt-oss-120b": {"input": 0.05, "output": 0.2},
        "Qwen/Qwen3-32B": {"input": 0.05, "output": 0.2},
        "openai/gpt-oss-120b": {"input": 0.05, "output": 0.2},
        "Qwen/Qwen3-Next-80B-A3B-Instruct": {"input": 0.05, "output": 0.2},  # configs/experiments/qwen.yaml, same AIRI-gateway placeholder rate as the other AIRI-served models above
        "openai/gpt-4o": {"input": 2.5, "output": 10},  # OpenRouter slug for the judge model -- same real per-token rate as "gpt-4o" above
        "openai/gpt-4o-mini": {"input": 0.15, "output": 0.6},  # OpenRouter slug; same rate as "gpt-4o-mini". Without
                                                                # this entry the price lookup falls back to 0 and every
                                                                # cost/token report for the run silently reads $0.000.
        "claude-opus-5-5": {"input": 4.0, "output": 20.0},
        "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
        "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    }
    ANTHROPIC_MAX_TOKENS = 16000
    ANTHROPIC_BETAS = ["server-side-fallback-2026-07-01"]
    CLI_TIMEOUT = 600  # seconds per `claude -p` call (provider: claude_cli)

    def __init__(
        self,
        api_key: str,
        prompt_folder_path: Optional[str] = None,
        system_prompt_paths: Optional[Dict[str, str]] = None,
        model: str = "gpt-4o",
        max_attempts=MAX_ATTEMPTS,
        proxy: str = None,
        base_url: str = "https://api.openai.com/v1",
        save_messages: bool = False,
        *,
        language: str = "en",
        provider: str = "openai",
        effort: Optional[str] = None,
        cli_path: Optional[str] = None,
        cli_timeout: Optional[float] = None,
        usage_limit_probe_seconds: Optional[float] = None,
        usage_limit_max_wait_hours: Optional[float] = None,
    ):
        """
        Initialize the LLMTripletExtractor.

        Args:
            prompt_folder_path: Custom folder containing prompt files
            system_prompt_paths: Dictionary mapping prompt types to file paths
            model: Name of the OpenAI model to use
            language: Preferred language for bundled prompts
        """
        self.provider = provider
        self.effort = effort
        # Per-call `claude -p` timeout. Keep the 600 s default until the
        # p95 latency logged by usage_gate.latency_summary() says otherwise.
        self.cli_timeout = float(cli_timeout) if cli_timeout else self.CLI_TIMEOUT
        USAGE_GATE.configure(
            probe_seconds=usage_limit_probe_seconds,
            max_wait_seconds=usage_limit_max_wait_hours * 3600 if usage_limit_max_wait_hours else None,
        )
        if provider == "anthropic":
            # Official Anthropic SDK. api_key=None lets the SDK resolve
            # credentials itself (ANTHROPIC_API_KEY or `ant auth login`).
            import anthropic

            kwargs = {"api_key": api_key or None}
            if proxy:
                kwargs["http_client"] = anthropic.DefaultHttpxClient(proxy=proxy)
            self.client = anthropic.Anthropic(**kwargs)
        elif provider == "claude_cli":
            # Claude CLI in print mode: uses the account logged in with
            # `claude login`; no API key is read or needed.
            self.client = None
            self.cli_path = cli_path or os.environ.get("CLAUDE_CODE_EXECPATH") or shutil.which("claude")
            if not self.cli_path:
                raise RuntimeError("Claude CLI not found: put `claude` on PATH or set config.llm.cli_path")
        elif provider != "openai":
            raise ValueError(f"Unknown LLM provider {provider!r} (expected 'openai', 'anthropic' or 'claude_cli')")
        elif proxy:
            http_client = httpx.Client(proxy=proxy)
            self.client = openai.OpenAI(
                api_key=api_key, http_client=http_client, base_url=base_url
            )
        else:
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

        if system_prompt_paths is None:
            system_prompt_paths = (
                resolve_system_prompt_paths_for_language(language)
                if prompt_folder_path is None
                else DEFAULT_SYSTEM_PROMPT_PATHS
            )

        # Load all prompts (paths may include subfolders, e.g. triplet_extraction/foo.txt)
        prompt_folder = PROMPT_FOLDER if prompt_folder_path is None else Path(prompt_folder_path)
        self.prompts = {}
        for prompt_type, filename in system_prompt_paths.items():
            prompt_path = prompt_folder / filename
            if prompt_path.is_file():
                self.prompts[prompt_type] = prompt_path.read_text(encoding="utf-8")
            else:
                logger.warning(f"Prompt file {filename} not found in {prompt_folder}")
                self.prompts[prompt_type] = ""

        self.model = model
        self.messages = []
        self.prompt_tokens_num = 0
        self.completion_tokens_num = 0
        self.current_cost = 0
        # get_completion() is called from multiple threads once dedup_base's
        # verify_clusters_with_llm / hierarchy_induction's band placement run
        # concurrently -- the plain `+=` below is a read-modify-write across
        # three attributes and isn't atomic under the GIL, so concurrent
        # callers can lose updates without this lock.
        self._token_lock = threading.Lock()
        self._last_call = threading.local()  # tokens of this thread's last get_completion
        # Corrected re-asks of cluster verification (laudo pt_aneel_rag, item 8).
        self.cluster_reasks = 0
        self.cluster_reasks_fixed = 0
        self.cluster_reask_tokens = 0
        self.save_messages = save_messages
        # Format-repair attempt counter and last error, per thread: corpus
        # extraction workers share one extractor, and a shared counter made
        # one window's failures count against another's attempts.
        self._refine_state = threading.local()
        self.MAX_ATTEMPTS = max_attempts

        # Set pricing
        if model not in self.MODEL_PRICES:
            logger.error(f"Unknown model: {model}. Price will be set to 0.")
            self.input_price = 0.0
            self.output_price = 0.0
        else:
            self.input_price = self.MODEL_PRICES[model]["input"]
            self.output_price = self.MODEL_PRICES[model]["output"]
            with _PRICE_LOCK:
                first = model not in _PRICE_LOGGED
                _PRICE_LOGGED.add(model)
            if first:
                logger.info(f"Model: {model}. Input price: {self.input_price}. Output price: {self.output_price}.")

    def _anthropic_completion(self, messages: list) -> tuple[str, int, int, float]:
        """One Messages API call. Current Claude models reject `temperature`
        and think adaptively on their own; depth is set by `effort`. Refusals
        are retried server-side on a fallback model before surfacing here."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        kwargs = {
            "model": self.model,
            "max_tokens": self.ANTHROPIC_MAX_TOKENS,
            "messages": turns,
            "betas": self.ANTHROPIC_BETAS,
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        response = self.client.beta.messages.create(**kwargs)
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude refused the request (model {self.model})")
        if response.stop_reason == "max_tokens":
            raise OutputTruncatedError(
                f"output truncated at max_tokens={self.ANTHROPIC_MAX_TOKENS} (model {self.model}); "
                "use smaller windows (extraction.max_chars / table_max_chars)")
        content = "".join(block.text for block in response.content if block.type == "text").strip()
        usage = response.usage
        read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        write_5m, write_1h = _split_cache_writes(write, getattr(usage, "cache_creation", None))
        tokens_in = usage.input_tokens + read + write
        return (content, tokens_in, usage.output_tokens,
                _billable_input(usage.input_tokens, read, write_5m, write_1h))

    def _claude_cli_completion(self, messages: list) -> tuple[str, int, int, float]:
        """One `claude -p` call: no tools, no session persistence, prompt on stdin."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        cmd = [self.cli_path, "-p", "--output-format", "json", "--model", self.model,
               "--tools", "", "--no-session-persistence", "--disable-slash-commands",
               # No MCP servers, user/project settings, hooks or CLAUDE.md: each
               # call is a fresh process, and those add startup time (an MCP
               # connect can block ~30 s) and input tokens to every call.
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
               "--setting-sources", ""]
        if getattr(self, "effort", None):
            cmd += ["--effort", self.effort]
        if system:
            cmd += ["--system-prompt", system]
        # Drop the parent Claude Code session markers so a nested call runs standalone.
        env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE_CODE_") and k != "CLAUDECODE"}
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              env=env, timeout=getattr(self, "cli_timeout", self.CLI_TIMEOUT))
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            detail = (proc.stderr or proc.stdout or "")[:300]
            if is_usage_limit_message(detail):
                raise UsageLimitError(f"claude CLI usage limit: {detail}")
            raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): {detail}")
        if proc.returncode != 0 or data.get("is_error"):
            detail = str(data.get("result"))[:300]
            if is_usage_limit_message(detail) or is_usage_limit_message(proc.stderr or ""):
                raise UsageLimitError(f"claude CLI usage limit: {detail}")
            raise RuntimeError(f"claude CLI error: {detail}")
        if data.get("stop_reason") == "max_tokens":  # read defensively: not every CLI version reports it
            raise OutputTruncatedError(
                f"claude CLI output truncated at max_tokens (model {self.model}); "
                "use smaller windows (extraction.max_chars / table_max_chars)")
        usage = data.get("usage") or {}
        uncached = usage.get("input_tokens", 0) or 0
        read = usage.get("cache_read_input_tokens", 0) or 0
        write = usage.get("cache_creation_input_tokens", 0) or 0
        write_5m, write_1h = _split_cache_writes(write, usage.get("cache_creation"))
        return ((data.get("result") or "").strip(), uncached + write + read, usage.get("output_tokens", 0),
                _billable_input(uncached, read, write_5m, write_1h))

    def extract_json(self, text: str) -> Union[dict, list, str]:
        """Extract JSON from text, handling both code blocks and inline JSON."""
        fenced_pattern = r"```json\s*(\{.*?\}|\[.*?\])\s*```"  # JSON in code blocks

        logger.log(logging.DEBUG, "LLM Output: %s", text)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(fenced_pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                logger.error("Failed to parse fenced JSON block: %s", text)

        # Inline JSON (no code fence): `(\{.*?\}|\[.*?\])` used to be tried
        # here too, but a non-greedy brace match has nothing forcing it to
        # backtrack past the FIRST closing brace it finds -- for nested
        # JSON (e.g. {"triplets": [{...}, {...}]}), that's the first
        # triplet's closing brace, not the outer object's, so the captured
        # substring was truncated and json.loads always failed on it.
        # json.JSONDecoder.raw_decode() parses however much valid JSON
        # starts at the given position and tells us where it ends, so it
        # isn't fooled by nested braces the way the regex was.
        start = next((i for i, ch in enumerate(text) if ch in "{["), None)
        if start is not None:
            try:
                obj, _ = json.JSONDecoder().raw_decode(text, start)
                return obj
            except json.JSONDecodeError:
                logger.error("Failed to parse inline JSON: %s", text)

        return text

    def _usage_probe(self) -> None:
        """Smallest possible call, used by the usage gate to see whether the
        account limit has reset."""
        self._claude_cli_completion([{"role": "user", "content": "Responda só: ok"}])

    def _call_provider(self, messages: list) -> tuple[str, int, int, float]:
        """One provider call behind the shared usage gate: wait while the
        limit is being waited out, and on a limit error hand over to the gate
        (which probes until it resets) and then repeat the call."""
        while True:
            USAGE_GATE.wait_open()
            started = time.monotonic()
            try:
                if self.provider == "anthropic":
                    result = self._anthropic_completion(messages)
                elif self.provider == "claude_cli":
                    result = self._claude_cli_completion(messages)
                else:
                    response = self.client.chat.completions.create(
                        model=self.model, messages=messages, temperature=0
                    )
                    result = (response.choices[0].message.content.strip(),
                              response.usage.prompt_tokens, response.usage.completion_tokens,
                              float(response.usage.prompt_tokens))
            except UsageLimitError as error:
                USAGE_GATE.on_limit(self._usage_probe, error)
                continue
            except subprocess.TimeoutExpired:
                logger.warning("claude CLI call timed out after %.0f s (model %s)",
                               time.monotonic() - started, self.model)
                raise
            record_latency(self.model, time.monotonic() - started)
            USAGE_GATE.note_success()
            return result

    @retry(**_RETRY)
    def get_completion(
        self, system_prompt: str, user_prompt: str, transform_to_json: bool = True
    ) -> Union[dict, list, str]:
        """Get completion from OpenAI API with retry logic."""

        if self.model == "qwen/qwen3-32b" or self.model == "Qwen/Qwen3-32B":
            user_prompt = "/no_think \n" + user_prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if self.save_messages:
            self.messages.extend(messages)
            messages = self.messages

        content, prompt_tokens, completion_tokens, billable_in = self._call_provider(messages)
        last = getattr(self, "_last_call", None)
        if last is not None:
            last.tokens = prompt_tokens + completion_tokens
            # Per-window totals (all attempts of one window); reset by reset_error_state().
            last.window_in = getattr(last, "window_in", 0) + prompt_tokens
            last.window_out = getattr(last, "window_out", 0) + completion_tokens
        with self._token_lock:
            self.completion_tokens_num += completion_tokens
            self.prompt_tokens_num += prompt_tokens
            self.current_cost += completion_tokens * self.output_price + billable_in * self.input_price

        logger.debug("Output content: %s\n%s", str(content), "-" * 100)
        output = self.extract_json(content) if transform_to_json else content
                
        if self.save_messages:
            self.messages.append({"role": "assistant", "content": content})

        return output

    # Outer attempts re-ask with the previous error in the prompt (format
    # repair); transport errors are already retried inside get_completion.
    @retry(
        retry=retry_if_not_exception_type(_NO_RETRY),
        wait=wait_random_exponential(multiplier=1, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        stop=stop_after_attempt(3),
        reraise=True,  # the caller sees the last real error, not a RetryError
    )
    def extract_triplets_from_text(self, text: str, context: Optional[str] = None,
                                   validate: Optional[Callable] = None,
                                   extra_rules: Optional[str] = None) -> dict:
        """Extract knowledge graph triplets from text.

        context: read-only text shown next to ``text`` (an overlap tail or a
        structural breadcrumb); the ``triplet_extraction_context`` rules are
        appended to the system prompt and both go in a JSON user message.
        validate: called on the parsed answer; an exception it raises is
        repaired like any other failure (re-asked with the error). With
        validate, an answer cut off mid-JSON raises OutputTruncatedError at
        once: re-asking the same input would truncate again.
        """

        self._refine_attempt += 1
        attempt = self._refine_attempt
        logger.log(
            logging.DEBUG,
            "Attempt of a function call extract_triplets_from_text: %s",
            attempt,
        )
        system_prompt = self.prompts["triplet_extraction"]
        if context:
            # Source text stays in the user message, never in the instructions;
            # JSON quoting keeps a source heading from changing sections.
            system_prompt += "\n" + self.prompts["triplet_extraction_context"]
            user_prompt = json.dumps({"Context": context, "Text": text},
                                     ensure_ascii=False, sort_keys=True, allow_nan=False)
        else:
            user_prompt = f'Text: "{text}"'
        if extra_rules:
            system_prompt += "\n" + extra_rules
        if attempt > 1:
            prev_error = self._prev_error
            system_prompt += f"\n(Previous attempt #{attempt-1} failed with error: {prev_error}. Please adjust your answer!)"
            logger.debug("System prompt: %s", system_prompt)

        try:
            result = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
            if validate is not None:
                if _looks_truncated(result):  # extract_json hands back the raw text it could not parse
                    raise OutputTruncatedError(
                        f"answer cut off mid-JSON after {len(result)} chars; "
                        "use smaller windows (extraction.max_chars / table_max_chars)")
                validate(result)
            return result
        except _NO_RETRY:
            raise  # a usage limit is never an empty answer; a truncation is not repairable
        except Exception as e:
            self._prev_error = e
            # Always re-raise: the @retry above repeats the call with this
            # error in the system prompt (format repair) and gives up after 3
            # attempts. Returning None here (the old behaviour while attempt <=
            # MAX_ATTEMPTS) skipped the repair and failed the window instead.
            logger.warning("extract_triplets_from_text attempt %d failed: %s", attempt, e)
            raise
        
    def verify_cluster_with_llm(
        self, members: list[str], surface_form_type='entity_type',
        member_context: Optional[Dict[str, str]] = None,
    ) -> list[tuple[str, list[str]]]:
        """Verify clusters with LLM.

        member_context: optional label -> relational-context evidence string
        (e.g. "often appears as object of: directed, starred in"), rendered
        alongside each candidate so the LLM has concrete evidence for merge/
        split decisions beyond surface-form similarity.
        """
        if surface_form_type == 'entity_type':
            system_prompt = self.prompts["cluster_entity_types"]
        elif surface_form_type == 'entity':
            system_prompt = self.prompts["cluster_entity_names"]
        elif surface_form_type == 'relation':
            system_prompt = self.prompts["cluster_relations"]
        else:
            raise Exception("Unknown surface form type")

        if member_context:
            candidates_str = ", ".join(
                f"{m} (context: {member_context[m]})" if member_context.get(m) else m
                for m in members
            )
        else:
            candidates_str = ", ".join(members)

        user_prompt = f'Candidates: {candidates_str}'
        response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        if isinstance(response, str):
            # The model sometimes answers in prose (e.g. reading "[tipo]" as an
            # unfilled placeholder). One retry that restates the contract
            # recovers most of these instead of silently keeping all apart.
            response = self.get_completion(
                system_prompt=system_prompt,
                user_prompt=(f"{user_prompt}\n\nEach candidate above is a complete "
                             "label (the bracketed part is its type, not a placeholder). "
                             "Reply ONLY with the JSON object described in the instructions."))

        logger.log(logging.DEBUG, f"Input: {members}")
        logger.log(logging.DEBUG, f"Response: {response}")

        if isinstance(response, str):
            logger.warning("verify_cluster_with_llm: LLM returned unparseable string")
            return []

        groups = normalize_cluster_groups(response)
        errors = cluster_group_errors(groups, members)
        if errors:
            groups = self._reask_cluster(system_prompt, user_prompt, members, groups, errors)
        return groups

    def _reask_cluster(self, system_prompt: str, user_prompt: str, members: list[str],
                       groups: list, errors: list[str]) -> list:
        """One re-ask with the problems spelled out. The new answer replaces
        the first only when it gets fewer candidates wrong
        (cluster_group_damage); the parser downstream handles what is left."""
        problems = "; ".join(errors)
        logger.info("verify_cluster_with_llm: re-asking a %d-member cluster (%s)", len(members), problems[:200])
        try:
            response = self.get_completion(
                system_prompt=system_prompt,
                user_prompt=(f"{user_prompt}\n\nYour previous answer had these problems: {problems}. "
                             "Answer again: put EVERY candidate in exactly one group, copy each candidate "
                             "exactly as written, and reply ONLY with the JSON object."))
        except UsageLimitError:
            raise
        except Exception as error:
            logger.warning("verify_cluster_with_llm: re-ask failed (%s); using the first answer", error)
            response = None
        tokens = getattr(getattr(self, "_last_call", None), "tokens", 0) if response is not None else 0
        new_groups = normalize_cluster_groups(response) if response is not None else None
        new_errors = cluster_group_errors(new_groups, members)
        fixed = not new_errors
        with self._token_lock:
            self.cluster_reasks += 1
            self.cluster_reasks_fixed += int(fixed)
            self.cluster_reask_tokens += tokens
        if fixed or cluster_group_damage(new_groups, members) < cluster_group_damage(groups, members):
            return new_groups
        return groups if groups is not None else []

    def get_reask_stats(self) -> Dict[str, int]:
        with self._token_lock:
            return {"cluster_reasks": self.cluster_reasks, "cluster_reasks_fixed": self.cluster_reasks_fixed,
                    "cluster_reask_tokens": self.cluster_reask_tokens}

    def link_entity_type(self, entity_name: str, sentence: str, candidate_labels: list[str]) -> dict:
        """Pick which of an existing type vocabulary's candidate labels a
        freshly-extracted entity mention IS-A, or None if none genuinely
        fit (see prompts/en/link_entity_type.txt). Used by ontology-linked,
        per-sample extraction (scripts/benchmarks/mine/ontology_linked_extraction.py)
        to resolve a raw extracted type onto a PRE-BUILT ontology instead of
        letting it free-float as a new, never-canonicalized label.

        Returns {"type": <label> or None}. None on any unparseable response
        or call failure, never raises."""
        system_prompt = self.prompts["link_entity_type"]
        user_prompt = (
            f"Entity: {entity_name}\nSentence: {sentence}\n"
            f"Candidate types: {', '.join(candidate_labels)}"
        )
        try:
            response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        except UsageLimitError:
            raise  # an exhausted usage limit is not "no answer"
        except Exception:
            logger.exception("link_entity_type: LLM call failed")
            return {"type": None}
        if not isinstance(response, dict):
            logger.warning("link_entity_type: LLM returned unparseable response")
            return {"type": None}
        picked = response.get("type")
        return {"type": picked if picked in candidate_labels else None}

    def link_relation(
        self, relation_text: str, subject_label: str, object_label: str,
        sentence: str, candidate_labels: list[str],
    ) -> dict:
        """Pick which of an existing relation vocabulary's candidate labels
        a freshly-extracted relation means, in the same direction, or None
        if none genuinely match (see prompts/en/link_relation.txt). Same
        provenance/use as link_entity_type, for the relation side.

        Returns {"relation": <label> or None}. None on any unparseable
        response or call failure, never raises."""
        system_prompt = self.prompts["link_relation"]
        user_prompt = (
            f"Extracted relation: {relation_text}\nSubject: {subject_label}\nObject: {object_label}\n"
            f"Sentence: {sentence}\nCandidate relations: {', '.join(candidate_labels)}"
        )
        try:
            response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        except UsageLimitError:
            raise  # an exhausted usage limit is not "no answer"
        except Exception:
            logger.exception("link_relation: LLM call failed")
            return {"relation": None}
        if not isinstance(response, dict):
            logger.warning("link_relation: LLM returned unparseable response")
            return {"relation": None}
        picked = response.get("relation")
        return {"relation": picked if picked in candidate_labels else None}

    @staticmethod
    def _render_hierarchy_prompt(focal_label, focal_context, candidate_labels, candidate_context):
        focal_str = f"{focal_label} (context: {focal_context})" if focal_context else focal_label
        if candidate_context:
            candidates_str = ", ".join(
                f"{c} (context: {candidate_context[c]})" if candidate_context.get(c) else c
                for c in candidate_labels
            )
        else:
            candidates_str = ", ".join(candidate_labels)
        return f"Focal type: {focal_str}\nCandidates: {candidates_str}"

    def check_hierarchy_parent(
        self, focal_label: str, candidate_labels: list[str],
        focal_context: str = "", candidate_context: Optional[Dict[str, str]] = None,
    ) -> dict:
        """Does focal belong UNDER any one candidate ("every focal is a kind
        of candidate")? This is the ONLY question asked here -- whether focal
        is a parent OF a candidate is a separate call, check_hierarchy_children.
        Splitting the old five-way resolve_hierarchy_relation into these two
        single-purpose questions is what fixed the model's measured positional
        bias (CLAUDE.md §6): asked as one multi-option choice, the model
        defaulted to "the candidate is my parent" regardless of true
        direction; asked this question alone, it doesn't.

        Returns {"parent": <label> or None, "same_concept": bool, "confidence": float}.
        {"parent": None} on any unparseable response or call failure, never raises.
        """
        system_prompt = self.prompts["hierarchy_parent_check"]
        user_prompt = self._render_hierarchy_prompt(focal_label, focal_context, candidate_labels, candidate_context)
        try:
            response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        except UsageLimitError:
            raise  # an exhausted usage limit is not "no answer"
        except Exception:
            logger.exception("check_hierarchy_parent: LLM call failed")
            return {"parent": None}
        logger.log(logging.DEBUG, f"parent_check: focal={focal_label!r} candidates={candidate_labels!r} -> {response}")
        if not isinstance(response, dict):
            logger.warning("check_hierarchy_parent: LLM returned unparseable response")
            return {"parent": None}
        parent = response.get("parent")
        if parent is not None and parent not in candidate_labels:
            logger.warning(
                "check_hierarchy_parent: LLM named %r, not one of the given candidates; treating as no match",
                parent,
            )
            return {"parent": None}
        return {
            "parent": parent,
            "same_concept": bool(response.get("same_concept")),
            "confidence": response.get("confidence", 0.5),
        }

    def check_hierarchy_children(
        self, focal_label: str, candidate_labels: list[str],
        focal_context: str = "", candidate_context: Optional[Dict[str, str]] = None,
    ) -> dict:
        """Which candidates, if any, does focal subsume ("every candidate is
        a kind of focal")? Only worth calling once check_hierarchy_parent has
        already found nothing for this level -- see hierarchy_induction.py's
        _place_node.

        Returns {"children": [<label>, ...], "confidence": float} -- an empty
        list on any unparseable response or call failure, never raises.
        Labels not among candidate_labels are dropped rather than trusted.
        """
        system_prompt = self.prompts["hierarchy_child_check"]
        user_prompt = self._render_hierarchy_prompt(focal_label, focal_context, candidate_labels, candidate_context)
        try:
            response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        except UsageLimitError:
            raise  # an exhausted usage limit is not "no answer"
        except Exception:
            logger.exception("check_hierarchy_children: LLM call failed")
            return {"children": []}
        logger.log(logging.DEBUG, f"child_check: focal={focal_label!r} candidates={candidate_labels!r} -> {response}")
        if not isinstance(response, dict):
            logger.warning("check_hierarchy_children: LLM returned unparseable response")
            return {"children": []}
        raw = response.get("children")
        if raw is None:
            raw = []
        elif not isinstance(raw, list):
            raw = [raw]
        valid = set(candidate_labels)
        children = [str(c) for c in raw if c in valid]
        dropped = [c for c in raw if c not in valid]
        if dropped:
            logger.warning("check_hierarchy_children: dropping unmatched label(s) %r", dropped)
        return {"children": children, "confidence": response.get("confidence", 0.5)}

    def regroup_hierarchy_siblings(self, candidate_labels: list[str]) -> list[dict]:
        """Given a level too large to compare one-by-one, group true
        siblings under an invented shared parent (hierarchy_induction.py's
        _regroup_level -- the ONLY place synthesis happens now; see
        HierarchyConfig.candidate_batch_size). Only ever called when a level
        overflows -- never offered as a per-comparison judgment the way the
        old same_class relation was.

        Returns a list of {"label", "definition", "members"} dicts, each with
        len(members) >= 2 and members drawn only from candidate_labels.
        Empty list on any unparseable response or call failure, never raises.
        """
        system_prompt = self.prompts["hierarchy_regroup"]
        user_prompt = "Types: " + ", ".join(candidate_labels)
        try:
            response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        except UsageLimitError:
            raise  # an exhausted usage limit is not "no answer"
        except Exception:
            logger.exception("regroup_hierarchy_siblings: LLM call failed")
            return []
        logger.log(logging.DEBUG, f"regroup: candidates={candidate_labels!r} -> {response}")
        if not isinstance(response, dict):
            logger.warning("regroup_hierarchy_siblings: LLM returned unparseable response")
            return []
        valid = set(candidate_labels)
        groups = []
        for g in (response.get("groups") or []):
            if not isinstance(g, dict):
                continue
            members = [m for m in (g.get("members") or []) if m in valid]
            if len(members) < 2:
                continue
            groups.append({
                "label": g.get("label"), "definition": g.get("definition"), "members": members,
            })
        return groups

    def classify_relation_direction(
        self, canonical_label: str, surface_forms: list[str],
    ) -> Dict[str, str]:
        """
        Classify each surface form merged into one canonical relation as
        "forward" or "inverted" relative to canonical_label
        (see constraints.py's direction-resolution stage for why this is
        needed: relation canonicalization is role-blind, so a canonical
        relation can silently pool a predicate with its grammatical
        inverse).

        Only worth calling when a canonical relation has more than one
        surface form -- callers should treat a single-surface-form relation
        as trivially "forward" without invoking this.
        """
        system_prompt = self.prompts["relation_direction"]
        user_prompt = (
            f'Canonical relation: "{canonical_label}"\n'
            f"Surface forms: {json.dumps(surface_forms, ensure_ascii=False)}"
        )

        def _usable(resp) -> bool:
            return isinstance(resp, dict) and isinstance(resp.get("labels"), dict)

        response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)
        if not _usable(response):
            # One corrective retry: an unusable answer would otherwise turn every
            # surface form into "unknown" and drop all of this relation's triplets.
            logger.info(
                "classify_relation_direction: unusable response for %r, retrying once",
                canonical_label,
            )
            response = self.get_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt + (
                    '\n\nYour previous answer was not valid. Reply with ONLY a JSON object '
                    'of the form {"labels": {"<surface form>": "forward" | "inverted"}}.'
                ),
            )

        logger.log(logging.DEBUG, f"Input: {canonical_label} / {surface_forms}")
        logger.log(logging.DEBUG, f"Response: {response}")

        if not _usable(response):
            logger.warning(
                "classify_relation_direction: LLM returned unparseable response for %r",
                canonical_label,
            )
        canonical_key = _fold_label(canonical_label)

        def _labels_by_key(resp) -> Dict[str, str]:
            # The model sometimes rewrites a form in its JSON keys (e.g.
            # "freqüência" -> "frequência"), so match on a case/accent-folded key.
            raw = resp.get("labels") if isinstance(resp, dict) else None
            if not isinstance(raw, dict):
                return {}
            return {_fold_label(k): v for k, v in raw.items()
                    if isinstance(k, str) and v in ("forward", "inverted")}

        by_key = _labels_by_key(response)
        missing = [sf for sf in surface_forms
                   if _fold_label(sf) != canonical_key and _fold_label(sf) not in by_key]
        if missing and by_key:
            # The answer was usable but skipped some forms: ask once more, for
            # those forms only, instead of dropping their triplets as "unknown".
            logger.info(
                "classify_relation_direction: %d form(s) of %r left unlabeled, asking again for them",
                len(missing), canonical_label,
            )
            retry = self.get_completion(
                system_prompt=system_prompt,
                user_prompt=(f'Canonical relation: "{canonical_label}"\n'
                             f"Surface forms: {json.dumps(missing, ensure_ascii=False)}"),
            )
            for key, value in _labels_by_key(retry).items():
                by_key.setdefault(key, value)

        # A missing answer is not evidence that the grammatical subject is
        # the canonical subject. Preserve the mention, not a guessed fact.
        return {
            sf: "forward" if _fold_label(sf) == canonical_key
            else by_key.get(_fold_label(sf), "unknown")
            for sf in surface_forms
        }

    def match_triple_with_llm(
        self, gold_subject: str, gold_relation: str, gold_object: str,
        candidates: list[tuple[str, str, str]],
    ) -> Dict:
        """
        Match a reference (gold_subject, gold_relation, gold_object) triple
        against a list of candidate (subject, relation, object) triples
        extracted from the same sentence (see
        scripts/benchmarks/text2kgbench/run_judge_eval.py's per-sentence matching
        loop, which shows this the REMAINING, not-yet-consumed candidate
        bucket for one sentence and removes whichever one gets matched).

        Returns {"match": <int index into candidates>, "direction": "same" |
        "inverse"} if exactly one candidate expresses the same real-world
        fact as the reference (possibly with subject/object swapped), or
        {"match": None} if none do (including on an unparseable response --
        that case is logged and defaulted, not raised). Does NOT catch
        exceptions from the underlying API call itself -- callers must
        handle those (see run_judge_eval.py's explicit call-failure
        tracking, kept separate from a genuine "no match" judgment so an API
        outage never gets silently counted as a real miss, mirroring the
        documented lesson in scripts/benchmarks/mine/run_judge_eval.py).
        """
        system_prompt = self.prompts["triple_match"]
        candidates_str = "\n".join(
            f"{i}: ({s}) -[{r}]-> ({o})" for i, (s, r, o) in enumerate(candidates)
        )
        user_prompt = (
            f"Reference triple: ({gold_subject}) -[{gold_relation}]-> ({gold_object})\n"
            f"Candidate triples:\n{candidates_str}"
        )

        response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)

        logger.log(logging.DEBUG, f"Reference: {gold_subject}/{gold_relation}/{gold_object}")
        logger.log(logging.DEBUG, f"Response: {response}")

        if not isinstance(response, dict):
            logger.warning("match_triple_with_llm: LLM returned unparseable response")
            return {"match": None}

        match = response.get("match")
        if match is None:
            return {"match": None}
        if not isinstance(match, int) or not (0 <= match < len(candidates)):
            logger.warning("match_triple_with_llm: LLM returned out-of-range match index %r", match)
            return {"match": None}

        direction = response.get("direction", "same")
        if direction not in ("same", "inverse"):
            direction = "same"

        return {"match": match, "direction": direction}

    def compare_types_with_llm(
        self,
        domain_pair: Optional[tuple],
        range_pair: Optional[tuple],
    ) -> Dict[str, Optional[str]]:
        """
        Compare our induced type against a reference ontology's type, for
        the domain (subject) side and/or the range (object) side of a
        matched relation instance. Each pair is (our_type_label,
        reference_type_label); pass None for a side that has no reference
        type to compare against (some Text2KGBench relations only specify a
        domain, or only a range).

        Returns {"domain": label|None, "range": label|None} where each
        label (when the corresponding pair was given) is one of "exact" /
        "more_general" / "more_narrow" / "not_related". A side that wasn't
        given, or came back unparseable, is None -- never fabricated.
        Does NOT catch exceptions from the underlying API call (see
        match_triple_with_llm's docstring for why).
        """
        if domain_pair is None and range_pair is None:
            return {"domain": None, "range": None}

        system_prompt = self.prompts["type_compare"]
        lines = []
        if domain_pair:
            lines.append(f"Domain/subject side -- our type: {domain_pair[0]!r}, reference type: {domain_pair[1]!r}")
        if range_pair:
            lines.append(f"Range/object side -- our type: {range_pair[0]!r}, reference type: {range_pair[1]!r}")
        user_prompt = "\n".join(lines)

        response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)

        logger.log(logging.DEBUG, f"domain_pair={domain_pair} range_pair={range_pair}")
        logger.log(logging.DEBUG, f"Response: {response}")

        valid_labels = ("exact", "more_general", "more_narrow", "not_related")
        if not isinstance(response, dict):
            logger.warning("compare_types_with_llm: LLM returned unparseable response")
            return {"domain": None, "range": None}

        result = {"domain": None, "range": None}
        if domain_pair and response.get("domain") in valid_labels:
            result["domain"] = response["domain"]
        if range_pair and response.get("range") in valid_labels:
            result["range"] = response["range"]
        return result

    def extract_entities_from_question(self, question: str) -> list:
        """
        Extract entity mentions from a natural-language question (used by
        QA evaluation to seed retrieval into a constructed KG -- see
        scripts/benchmarks/musique_qa/run_qa_eval.py). Mirrors Wikontic's
        identify_relevant_entities_from_question_with_llm's first step.
        Returns whatever the LLM produced (normally a list of strings);
        callers must defensively handle a non-list response.
        """
        return self.get_completion(
            system_prompt=self.prompts["question_entity_extractor"],
            user_prompt=f"Question: {question}",
        )

    def identify_relevant_entities(
        self, question: str, entity_list: List[Dict[str, str]]
    ) -> list:
        """
        Re-rank/filter a batch of {"entity", "entity_type"} candidates
        (typically an embedding-retrieval shortlist) for relevance to a
        question. Returns whatever the LLM produced (normally a list of
        {"entity", "entity_type"} dicts); callers must defensively handle a
        non-list response.
        """
        return self.get_completion(
            system_prompt=self.prompts["question_entity_ranker"],
            user_prompt=f"Question: {question}\nEntities: {entity_list}",
        )

    def answer_question(self, question: str, triplets: List[dict]) -> str:
        """Answer a question using a list of {subject, relation, object,
        qualifiers} dicts retrieved from a constructed KG."""
        return self.get_completion(
            system_prompt=self.prompts["qa"],
            user_prompt=f'Question: {question}\n\nTriplets: "{triplets}"',
            transform_to_json=False,
        )

    def check_triple_groundedness_with_llm(
        self, sentence: str, subject: str, relation: str, obj: str,
    ) -> Dict:
        """
        Judge whether `sentence`, taken in isolation (no outside knowledge,
        no surrounding-article context), actually supports the reference
        (subject, relation, object) triple -- see
        scripts/benchmarks/text2kgbench/check_groundedness.py, which uses this to
        identify Text2KGBench gold triples whose subject is only
        established anaphorically by context outside the given sentence
        (e.g. the source Wikipedia article's own topic), which no extractor
        given only that isolated sentence could ever recover -- a
        structural property of the benchmark, not a pipeline defect.

        Returns {"grounded": True} or {"grounded": False, "missing":
        "subject"|"object"|"relation"|"multiple"}. On an unparseable
        response this FAILS OPEN ({"grounded": True}) rather than
        defaulting to False: silently excluding a real gold triple would
        bias the filtered recall metric upward without anyone noticing,
        which is worse than one ungrounded triple slipping through
        unfiltered. Does NOT catch exceptions from the underlying API call
        itself (see match_triple_with_llm's docstring for why -- callers
        must track call failures separately from a genuine "not grounded"
        judgment).
        """
        system_prompt = self.prompts["gold_triple_groundedness"]
        user_prompt = f'Sentence: "{sentence}"\nReference triple: ({subject}) -[{relation}]-> ({obj})'

        response = self.get_completion(system_prompt=system_prompt, user_prompt=user_prompt)

        logger.log(logging.DEBUG, f"Sentence: {sentence!r} Triple: {subject}/{relation}/{obj}")
        logger.log(logging.DEBUG, f"Response: {response}")

        if not isinstance(response, dict) or "grounded" not in response:
            logger.warning("check_triple_groundedness_with_llm: LLM returned unparseable response")
            return {"grounded": True}

        if response.get("grounded"):
            return {"grounded": True}

        missing = response.get("missing")
        if missing not in ("subject", "object", "relation", "multiple"):
            missing = "unspecified"
        return {"grounded": False, "missing": missing}

    def check_extraction_groundedness_with_llm(
        self, context: str, text: str, facts: List[Dict],
    ) -> List[Optional[Dict]]:
        """
        Judge, in one call per source window, whether each extracted fact is
        supported by `text` (the window that owns the evidence), with
        `context` (the read-only left overlap) usable only to resolve
        references. `facts` are dicts with subject/relation/object.

        Returns one entry per fact, in order: {"grounded": True},
        {"grounded": False, "missing": ...}, or None when the reply has no
        usable verdict for that fact. Callers decide what None means (the
        filter script keeps such facts as "unchecked" rather than silently
        dropping them). API exceptions propagate.
        """
        payload = {
            "Context": context,
            "Text": text,
            "Facts": [{"i": i, "subject": f.get("subject", ""), "relation": f.get("relation", ""),
                       "object": f.get("object", "")} for i, f in enumerate(facts)],
        }
        response = self.get_completion(
            system_prompt=self.prompts["extraction_groundedness"],
            user_prompt=json.dumps(payload, ensure_ascii=False),
        )
        verdicts: List[Optional[Dict]] = [None] * len(facts)
        results = response.get("results") if isinstance(response, dict) else response
        if not isinstance(results, list):
            logger.warning("check_extraction_groundedness_with_llm: unparseable response")
            return verdicts
        for position, item in enumerate(results):
            if not isinstance(item, dict) or not isinstance(item.get("grounded"), bool):
                continue
            index = item.get("i", position)
            if not isinstance(index, int) or not 0 <= index < len(facts) or verdicts[index] is not None:
                continue
            if item["grounded"]:
                verdicts[index] = {"grounded": True}
            else:
                missing = item.get("missing")
                if missing not in ("subject", "object", "relation", "multiple"):
                    missing = "unspecified"
                verdicts[index] = {"grounded": False, "missing": missing}
        return verdicts

    def calculate_cost(self) -> float:
        """Calculate the total cost of API usage."""
        return self.current_cost / 1e6

    def calculate_used_tokens(self) -> int:
        """Calculate the total # of used tokens for generation"""
        return self.prompt_tokens_num, self.completion_tokens_num

    def get_usage_snapshot(self) -> Dict[str, float]:
        """Atomic (single-lock) read of the three running counters, for
        callers that need a consistent point-in-time snapshot -- e.g.
        pipeline.py diffing before/after a step to get that step's own
        token usage, where reading the three attributes one at a time could
        otherwise race against a concurrent get_completion() call landing
        mid-read (see the lock added in get_completion() itself)."""
        with self._token_lock:
            prompt_tokens = self.prompt_tokens_num
            completion_tokens = self.completion_tokens_num
            cost = self.current_cost
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cost_usd": cost / 1e6,
        }

    def reset_tokens(self):
        """Reset the total # of used tokens for generation"""
        self.prompt_tokens_num = 0
        self.completion_tokens_num = 0

    def reset_messages(self):
        """Reset the messages"""
        self.messages = []

    def _refine_local(self) -> threading.local:
        # Created lazily too: tests build extractors with __new__.
        state = self.__dict__.get("_refine_state")
        if state is None:
            state = self.__dict__.setdefault("_refine_state", threading.local())
        return state

    @property
    def _refine_attempt(self) -> int:
        return getattr(self._refine_local(), "attempt", 0)

    @_refine_attempt.setter
    def _refine_attempt(self, value: int) -> None:
        self._refine_local().attempt = value

    @property
    def _prev_error(self):
        return getattr(self._refine_local(), "error", None)

    @_prev_error.setter
    def _prev_error(self, value) -> None:
        self._refine_local().error = value

    def reset_error_state(self):
        """Reset this thread's format-repair state and per-window token
        totals (other workers keep theirs); call it before each window."""
        self._prev_error = None
        self._refine_attempt = 0
        last = self._last_call_local()
        last.window_in = last.window_out = 0

    def window_usage(self) -> tuple[int, int]:
        """(prompt, completion) tokens of this thread's calls since reset_error_state()."""
        last = self._last_call_local()
        return getattr(last, "window_in", 0), getattr(last, "window_out", 0)

    def _last_call_local(self) -> threading.local:
        # Created lazily too: tests build extractors with __new__.
        last = self.__dict__.get("_last_call")
        if last is None:
            last = self.__dict__.setdefault("_last_call", threading.local())
        return last
