"""Format-repair attempts of extract_triplets_from_text: counted per thread
(laudo pt_aneel_rag, §6.1: corpus_extraction workers share one extractor) and
actually repeated with the previous error in the prompt (§6.2)."""

import threading

import pytest
from tenacity import wait_none

from src.ontodisco.llm.openai_utils import LLMTripletExtractor

# The decorated method without the random backoff, called as (self, text).
_extract = LLMTripletExtractor.extract_triplets_from_text.retry_with(wait=wait_none())


def _extractor():
    ex = LLMTripletExtractor.__new__(LLMTripletExtractor)
    ex.prompts = {"triplet_extraction": "extract"}
    ex.MAX_ATTEMPTS = 1
    return ex


def test_state_is_isolated_between_threads():
    ex = _extractor()
    ex._refine_attempt = 3
    ex._prev_error = ValueError("main")
    seen = {}

    def worker():
        seen["before"] = (ex._refine_attempt, ex._prev_error)
        ex._refine_attempt = 7
        ex.reset_error_state()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen["before"] == (0, None)
    assert ex._refine_attempt == 3 and str(ex._prev_error) == "main"


def test_failure_is_repeated_with_the_error_in_the_prompt():
    """It used to return None on the first failure (MAX_ATTEMPTS = 1), so the
    repair never happened and the window failed."""
    ex = _extractor()
    prompts = []

    def fake_completion(system_prompt, user_prompt):
        prompts.append(system_prompt)
        if len(prompts) == 1:
            raise ValueError("broken json")
        return {"triplets": []}

    ex.get_completion = fake_completion
    ex.reset_error_state()
    assert _extract(ex, "texto") == {"triplets": []}
    assert prompts[0] == "extract"
    assert "Previous attempt #1 failed with error: broken json" in prompts[1]


def test_gives_up_after_three_attempts():
    ex = _extractor()
    ex.get_completion = lambda system_prompt, user_prompt: (_ for _ in ()).throw(ValueError("always"))
    ex.reset_error_state()
    with pytest.raises(ValueError, match="always"):
        _extract(ex, "texto")
    assert ex._refine_attempt == 3


def test_concurrent_windows_do_not_share_attempts():
    ex = _extractor()
    barrier = threading.Barrier(2)
    prompts: dict[str, list[str]] = {}

    def fake_completion(system_prompt, user_prompt):
        name = threading.current_thread().name
        prompts.setdefault(name, []).append(system_prompt)
        barrier.wait(timeout=10)  # both threads inside the same attempt at once
        raise ValueError(f"bad json from {name}")

    ex.get_completion = fake_completion
    attempts = {}

    def worker():
        ex.reset_error_state()
        with pytest.raises(ValueError):
            _extract(ex, "texto")
        attempts[threading.current_thread().name] = (ex._refine_attempt, str(ex._prev_error))

    threads = [threading.Thread(target=worker, name=f"w{i}") for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for name in ("w0", "w1"):
        assert attempts[name] == (3, f"bad json from {name}")
        other = "w1" if name == "w0" else "w0"
        # each repair prompt carries this window's own error, never the other's
        assert prompts[name][0] == "extract"
        assert all(f"bad json from {name}" in p and other not in p for p in prompts[name][1:])


# ── Context windows and validation go through the same repair (auditoria, R1/R5) ──

def test_context_appends_rules_and_sends_json():
    import json

    ex = _extractor()
    ex.prompts["triplet_extraction_context"] = "RULES"
    seen = []

    def fake_completion(system_prompt, user_prompt):
        seen.append((system_prompt, user_prompt))
        return {"triplets": []}

    ex.get_completion = fake_completion
    ex.reset_error_state()
    assert _extract(ex, "corpo", context="REN 1000/2021 > Art. 2") == {"triplets": []}
    system, user = seen[0]
    assert system == "extract\nRULES"
    assert json.loads(user) == {"Context": "REN 1000/2021 > Art. 2", "Text": "corpo"}


def test_validation_error_is_repaired_with_the_error_in_the_prompt():
    from src.ontodisco.corpus.corpus_extraction import parse_response

    ex = _extractor()
    answers = iter(["not json at all", {"triplets": []}])
    prompts = []

    def fake_completion(system_prompt, user_prompt):
        prompts.append(system_prompt)
        return next(answers)

    ex.get_completion = fake_completion
    ex.reset_error_state()
    assert _extract(ex, "texto", validate=parse_response) == {"triplets": []}
    assert len(prompts) == 2 and "Previous attempt #1 failed" in prompts[1]


def test_window_usage_sums_attempts_and_resets():
    ex = _extractor()
    ex.model, ex.messages, ex.save_messages = "m", [], False
    ex.prompt_tokens_num = ex.completion_tokens_num = 0
    ex.current_cost, ex.input_price, ex.output_price = 0, 1.0, 5.0
    ex._token_lock = threading.Lock()
    ex._call_provider = lambda messages: ("[]", 100, 40, 60.0)
    ex.reset_error_state()
    ex.get_completion("s", "u")
    ex.get_completion("s", "u")
    assert ex.window_usage() == (200, 80)
    assert ex.current_cost == 2 * (60.0 * 1.0 + 40 * 5.0)  # cache-weighted input
    ex.reset_error_state()
    assert ex.window_usage() == (0, 0)


def test_answer_cut_mid_json_is_not_repaired():
    """A truncated window would truncate again on every repair (revisão)."""
    from src.ontodisco.corpus.corpus_extraction import parse_response
    from src.ontodisco.llm.openai_utils import OutputTruncatedError, _looks_truncated

    ex = _extractor()
    calls = []

    def fake_completion(system_prompt, user_prompt):
        calls.append(system_prompt)
        return '{"triplets":[{"subject":"a","relation":"r"'  # extract_json hands back the raw text

    ex.get_completion = fake_completion
    ex.reset_error_state()
    with pytest.raises(OutputTruncatedError):
        _extract(ex, "texto", validate=parse_response)
    assert len(calls) == 1
    assert _looks_truncated('[{"a": 1}, {"b"')
    assert not _looks_truncated('{"a": 1} trailing words') and not _looks_truncated("not json")
    assert not _looks_truncated({"triplets": []})
