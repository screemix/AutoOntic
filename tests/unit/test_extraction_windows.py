"""Extraction invariants, both CLI adapters and crash/retry paths; no external model."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.benchmarks.bie import extract_triplets as bie
from scripts.benchmarks.mine import extract_triplets as mine
from src.ontodisco.corpus import corpus_extraction as corpus
from src.ontodisco.core.text_chunk import chunk_text, iter_chunks


FACT = {"subject": "Ana", "subject_type": "pessoa", "relation": "visita",
        "object": "Porto", "object_type": "cidade", "qualifiers": []}


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _run(path, docs, extract, **opts):
    return corpus.extract_documents(docs, path, source_field="source_essay_id", extract=extract, **opts)


@pytest.mark.parametrize("text", ["", "  \r\n " * 25, "ç🙂Ж" * 50,
                                  "Uma cidade. Outra frase.\r\n\r\n" * 8,
                                  "AAA\n\nBBB\n\nCCC", "abcdef" + " " * 50 + "ghi"])
def test_source_windows_are_bounded_and_bodies_partition_original(text):
    for size in (1, 2, 3, 5, 15, 47):
        for overlap in (-1, 0, 1, 4, size, size * 2):
            windows = list(iter_chunks(text, size, overlap))
            assert "".join(w.body for w in windows) == text
            assert chunk_text(text, size, overlap) == [w.context + w.body for w in windows]
            cursor = 0
            for w in windows:
                assert w.start == cursor
                assert w.body or not text
                assert w.context == text[w.start - len(w.context):w.start]
                assert len(w.context) <= max(0, min(overlap, size // 2))
                assert len(w.context + w.body) <= size
                cursor = w.end


def test_breaks_and_long_paragraph_context_fallback():
    assert chunk_text("abcd", 0, 99) == ["abcd"]
    assert chunk_text(" Aná \n", 7, 99) == [" Aná \n"]
    text = "Olá mundo.\n\n" + "A cidade tem uma ponte antiga. " * 10
    windows = list(iter_chunks(text, 41, 13))
    assert windows[0].body == "Olá mundo.\n\n"  # prioritize paragraphs
    assert any("antiga." in w.context for w in windows[2:])  # useful word tail, not no overlap
    identifier = list(iter_chunks("abcdefghijklmnop", 6, 40))
    assert [w.context for w in identifier[:3]] == ["", "def", "ghi"]


@pytest.mark.parametrize("bad", [None, "bad", {}, {"triplets": {}}, [FACT, None],
                                 [FACT, {**FACT, "object_type": " "}],
                                 [{**FACT, "qualifiers": {"object": "Porto"}}],
                                 [{**FACT, "qualifiers": [{"relation": "ano", "object": "1900"}]}]])
def test_response_validation_is_all_or_nothing(bad):
    with pytest.raises(ValueError):
        corpus.parse_response(bad)
    assert corpus.parse_response({"triplets": [FACT]}) == corpus.parse_response([FACT])


def test_missing_qualifiers_are_filled_for_consumers():
    """The pt prompt omits empty qualifiers to save output tokens."""
    bare = {k: v for k, v in FACT.items() if k != "qualifiers"}
    assert corpus.parse_response({"triplets": [bare]}) == [FACT]


def test_pt_prompt_example_uses_canonical_contract():
    root = Path(__file__).resolve().parents[2]
    folder = root / "src/ontodisco/prompts/pt"
    prompt = (folder / "prompt_1_with_types_and_qualifiers.txt").read_text(encoding="utf-8")
    assert '{"triplets": []}' in prompt
    block = prompt.split("### Saída:")[1].split("</exemplo>")[0].strip()
    assert "\n" not in block and ": " not in block  # compact, as the prompt asks
    example = json.loads(block)
    assert corpus.parse_response(example) == example["triplets"]
    rules = (folder / "context_rules.txt").read_text(encoding="utf-8")
    assert '"Context"' in rules and '"Text"' in rules and '{"triplets": []}' in rules
    assert "final do trecho anterior" in rules and "enunciados" in rules  # both window modes


@pytest.mark.parametrize("language", ["pt", "en", "ru"])
def test_every_language_has_context_rules(language):
    root = Path(__file__).resolve().parents[2]
    rules = (root / f"src/ontodisco/prompts/{language}/context_rules.txt").read_text(encoding="utf-8")
    assert '"Context"' in rules and '{"triplets": []}' in rules


def test_blank_documents_never_need_a_model(tmp_path):
    docs = [corpus.Document("empty", "", {}), corpus.Document("spaces", "\r\n " * 60, {})]
    output = tmp_path / "out.jsonl"
    assert _run(output, docs, lambda _: pytest.fail(), max_chars=9, overlap=9) == 0
    assert output.read_bytes() == b""


def test_invalid_chunk_cannot_commit_prefix_and_completed_empty_survives_restart(tmp_path):
    path = tmp_path / "out.jsonl"
    docs = [corpus.Document("1", "first", {}), corpus.Document("2", "empty", {}),
            corpus.Document("3", "retry", {})]
    responses = {"first": [FACT], "empty": [], "retry": [FACT, {"invalid": True}]}
    calls = []

    def extract(c):
        calls.append(c.body)
        return responses[c.body]

    assert _run(path, docs, extract, retry_passes=1) == 1
    assert calls == ["first", "empty", "retry", "retry"]
    assert [r["source_essay_id"] for r in _rows(path)] == ["1"]
    calls.clear()
    responses["retry"] = {"triplets": [FACT, {**FACT, "object": "Lisboa"}]}
    assert _run(path, docs, extract) == 0
    assert calls == ["retry"]
    assert [r["source_essay_id"] for r in _rows(path)] == ["1", "3", "3"]
    calls.clear()
    snapshot = path.read_bytes()
    path.unlink()
    assert _run(path, docs, extract) == 0
    assert not calls and path.read_bytes() == snapshot


def test_crash_after_chunk_commit_before_next_chunk(tmp_path):
    path = tmp_path / "out.jsonl"
    docs = [corpus.Document("d", "abcdefghi", {})]
    # No finally, interpreter shutdown, connection.close(), or JSONL export.
    program = textwrap.dedent("""\
        import json, os, sys
        from pathlib import Path
        from src.ontodisco.corpus.corpus_extraction import Document, extract_documents
        def interrupt(chunk):
            if chunk.body == "ghi":
                os._exit(17)
            return [json.loads(sys.argv[2])] if chunk.body == "abc" else []
        extract_documents([Document("d", "abcdefghi", {})], Path(sys.argv[1]),
                          source_field="source_essay_id", extract=interrupt, max_chars=3)
    """)
    child = subprocess.run([sys.executable, "-c", program, str(path), json.dumps(FACT)],
                           cwd=Path(__file__).resolve().parents[2], timeout=30)
    assert child.returncode == 17
    calls = []
    assert _run(path, docs, lambda c: calls.append(c.body) or [FACT], max_chars=3) == 0
    assert calls == ["ghi"]
    assert [r["source_chunk_id"] for r in _rows(path)] == ["d::0", "d::2"]


def test_crash_during_publication_leaves_old_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "out.jsonl"
    docs = [corpus.Document("a", "empty", {})]
    assert _run(path, docs, lambda _: []) == 0
    docs.append(corpus.Document("b", "facts", {}))
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise OSError("replace interrupted")
        m.setattr(corpus.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            _run(path, docs, lambda _: [FACT, FACT])
    assert path.read_bytes() == b""
    assert _run(path, docs, lambda _: pytest.fail("committed chunk called again")) == 0
    assert len(_rows(path)) == 2


def test_legacy_requires_explicit_complete_doc_assumption(tmp_path):
    path = tmp_path / "old.jsonl"
    docs = [corpus.Document(k, "source", {}) for k in ("old", "chunked", "new")]
    legacy = [{**FACT, "source_essay_id": "old"},
              {**FACT, "source_essay_id": "chunked", "source_chunk_id": "chunked::0"}]
    raw = "\n".join(map(json.dumps, legacy)) + "\n"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="trust-legacy"):
        _run(path, docs, lambda _: pytest.fail())
    assert path.read_text(encoding="utf-8") == raw
    path.write_text(raw + '{"torn"', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid legacy row"):
        _run(path, docs, lambda _: pytest.fail(), trust_legacy=True)
    path.write_text(raw, encoding="utf-8")
    assert _run(path, docs, lambda _: [FACT], trust_legacy=True) == 0
    assert _rows(path)[:2] == legacy
    assert [r["source_essay_id"] for r in _rows(path)] == ["old", "chunked", "new"]


def test_refuse_changed_text_settings_and_ambiguous_document_ids(tmp_path):
    path = tmp_path / "out.jsonl"
    docs = [corpus.Document(1, "source", {})]
    assert _run(path, docs, lambda _: []) == 0
    for changed in ([corpus.Document(1, "changed", {})], docs + [corpus.Document("1", "x", {})]):
        with pytest.raises(ValueError):
            _run(path, changed, lambda _: pytest.fail())
    with pytest.raises(ValueError, match="settings changed"):
        _run(path, docs, lambda _: pytest.fail(), max_chars=9)


@pytest.mark.parametrize("adapter", [mine, bie])
def test_cli_adapters_with_fake_model_preserve_distinct_occurrences(tmp_path, monkeypatch, adapter):
    # Integration seam: exercise both real argument parsers, source schemas,
    # prompts, checkpoint and JSONL export; replace only config and provider.
    config = SimpleNamespace(language="pt", llm=SimpleNamespace(model="fake", base_url="offline",
                             api_key_env="TEST_EXTRACTION_KEY", proxy_key_env=None),
                             extraction=SimpleNamespace(max_chars=20, overlap_chars=8))
    sections = []

    class Fake:
        def __init__(self, *, language, **kwargs):
            assert language == "pt"
            self.prompts = {"triplet_extraction": "PT", "triplet_extraction_context": "CTX"}

        def reset_error_state(self):
            pass

        def extract_triplets_from_text(self, text, context=None, validate=None):
            assert validate is corpus.parse_response  # repaired inside the extractor
            sections.append((context or "", text))
            if context:
                return [FACT] * text.count("Porto.")  # historical bare-list format
            return {"triplets": [FACT] * text.count("Porto.")}

        def calculate_used_tokens(self):
            return 0, 0

        def calculate_cost(self):
            return 0

    monkeypatch.setitem(sys.modules, "src.ontodisco.core.pipeline", SimpleNamespace(load_config=lambda _: config))
    monkeypatch.setitem(sys.modules, "src.ontodisco.llm.openai_utils", SimpleNamespace(LLMTripletExtractor=Fake))
    monkeypatch.setenv("TEST_EXTRACTION_KEY", "not-a-real-key")
    text = "Ana visita Porto. / Ana visita Porto. Fim."
    source, output = tmp_path / "docs.json", tmp_path / "triplets.jsonl"
    if adapter is mine:
        data, flag = [{"id": "p", "topic": "locais", "content": text}], "--essays"
        id_field, doc_id, tag = "source_essay_id", "p", "source_essay_topic"
    else:
        data, flag = [[{"task_name": "locais", "text": f'text = "{text}"\n\n# wrap'}]], "--source"
        id_field, doc_id, tag = "source_item_id", 0, "source_task_name"
    source.write_text(json.dumps(data), encoding="utf-8")
    args = [flag, str(source), "--output", str(output), "--retry-passes", "0"]
    assert adapter.main(args) == 0
    assert any("Porto." in context for context, _ in sections)
    assert all(len(context + body) <= 20 for context, body in sections)
    rows = _rows(output)
    assert len(rows) == 2 and rows[0]["source_chunk_id"] != rows[1]["source_chunk_id"]
    assert all(row[id_field] == doc_id and row[tag] == "locais" for row in rows)
    assert all("Porto." in text[r["source_char_start"]:r["source_char_end"]] for r in rows)
    sections.clear()
    monkeypatch.delenv("TEST_EXTRACTION_KEY")
    assert adapter.main(args) == 0 and not sections
    # Invalid model output must also be a *driver* failure, not a 0 exit.
    monkeypatch.setenv("TEST_EXTRACTION_KEY", "not-a-real-key")
    monkeypatch.setattr(Fake, "extract_triplets_from_text", lambda self, text, **kw: [FACT, 0])
    assert adapter.main([*args, "--output", str(tmp_path / "bad.jsonl")]) == 1


def test_parallel_workers_match_sequential_output_and_retry_failures(tmp_path):
    import threading
    docs = [corpus.Document(f"d{i}", "Uma frase. " * 40, {}) for i in range(4)]
    seen, lock = {}, threading.Lock()

    def extract(chunk):
        with lock:
            seen[chunk.start, chunk.body] = seen.get((chunk.start, chunk.body), 0) + 1
            first = seen[chunk.start, chunk.body] == 1
        if first and chunk.start == 0:
            raise RuntimeError("transient")  # every doc's first window fails once
        return {"triplets": [FACT]}

    seq, par = tmp_path / "seq.jsonl", tmp_path / "par.jsonl"
    assert _run(seq, docs, lambda c: {"triplets": [FACT]}, max_chars=60, overlap=10) == 0
    assert _run(par, docs, extract, max_chars=60, overlap=10, max_workers=4) == 0
    key = lambda r: (r["source_essay_id"], r["source_chunk_index"])
    assert sorted(_rows(par), key=key) == sorted(_rows(seq), key=key)
