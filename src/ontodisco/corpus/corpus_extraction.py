"""Shared, restartable extraction for MINE/custom documents and BIE.

The SQLite sidecar is authoritative: a single committed row contains *all*
JSONL bytes for one chunk (possibly zero). Publish a complete snapshot of
committed chunks via atomic rename after the retry passes, even if some failed.
A crash can leave an older snapshot, never a partial chunk. Rerunning repairs
the snapshot without calling the model again for committed work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from src.ontodisco.core.provenance import MARKER_RE, atribuir_dispositivos, marked_chunks
from src.ontodisco.normative.remissoes import aplicar_remissoes
from src.ontodisco.core.text_chunk import TextChunk, iter_chunks
from src.ontodisco.llm.usage_gate import UsageLimitError

logger = logging.getLogger(__name__)
_FIELDS = ("subject", "subject_type", "relation", "object", "object_type")
_QUALIFIER_FIELDS = ("relation", "object", "object_type")
# window meta used to resolve devices; never exported as source_* fields
_PROVENANCE_META = ("dispositivo_marcadores", "dispositivo_spans", "remissoes", "hierarquia")


class _ClientSetupError(RuntimeError):
    """Global configuration failed; retrying every chunk cannot help."""


@dataclass(frozen=True)
class Window:
    """A precomputed evidence window, e.g. whole structural chunks of a regulation.

    ``chunk.body`` must equal ``text[chunk.start:chunk.end]`` of its document.
    ``chunk.context`` is read-only and need *not* be a suffix of the source
    (a breadcrumb, an ancestor's enunciado); it is exported literally as
    ``source_window_context``. ``meta`` keys are exported with a ``source_`` prefix.
    """
    chunk: TextChunk
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Document:
    id: str | int
    text: str
    metadata: dict  # additional source fields for each exported triplet
    # None: split ``text`` with ``iter_chunks``. Otherwise these windows are
    # the extraction units, in order, disjoint and inside ``text``.
    windows: tuple[Window, ...] | None = None


def _window_json(window: Window) -> list:
    c = window.chunk
    return [c.start, c.context, c.body, window.meta]


def validate_windows(doc: Document) -> None:
    cursor = 0
    for n, window in enumerate(doc.windows or ()):
        c = getattr(window, "chunk", None)
        if not isinstance(c, TextChunk) or not isinstance(window.meta, dict):
            raise ValueError(f"Document {doc.id!r}: window {n} must be a Window(TextChunk, dict)")
        if c.start < cursor or c.end > len(doc.text) or doc.text[c.start:c.end] != c.body:
            raise ValueError(f"Document {doc.id!r}: window {n} is out of order, overlaps "
                             "or does not match the document text")
        cursor = c.end


def windows_from_json(text: str, raw: list[dict]) -> tuple[Window, ...]:
    """``[{start, end, context?, meta?}, ...]`` (as written by
    ``src.ontodisco.chunking.to_corpus``) -> Windows over ``text``."""
    windows = []
    for n, w in enumerate(raw):
        try:
            start, end = int(w["start"]), int(w["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"window {n}: needs integer start/end") from error
        if not 0 <= start <= end <= len(text):
            raise ValueError(f"window {n}: [{start}, {end}) outside the document")
        windows.append(Window(TextChunk(start, w.get("context") or "", text[start:end]), dict(w.get("meta") or {})))
    return tuple(windows)


def document_windows(doc: Document, max_chars: int, overlap: int) -> list[Window]:
    if doc.windows is not None:
        return list(doc.windows)
    return [Window(chunk) for chunk in iter_chunks(doc.text, max_chars, overlap)]


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _require_fields(row, fields):
    if not isinstance(row, dict):
        raise ValueError("triplet/qualifier must be an object")
    for field in fields:
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"{field!r} must be a nonempty string")


def parse_response(result) -> list[dict]:
    """Canonical {"triplets": [...]} or historical bare list; never salvage half a response."""
    rows = result.get("triplets") if isinstance(result, dict) else result
    if not isinstance(rows, list):
        raise ValueError('expected {"triplets": [...]} or a triplet list')
    for row in rows:
        _require_fields(row, _FIELDS)
        qualifiers = row.get("qualifiers", [])
        if not isinstance(qualifiers, list):
            raise ValueError("qualifiers must be a list when supplied")
        for qualifier in qualifiers:
            _require_fields(qualifier, _QUALIFIER_FIELDS)
        if "dispositivo" in row and row["dispositivo"] is not None and not isinstance(row["dispositivo"], str):
            raise ValueError("'dispositivo' must be a string (a [[Dn]] marker label) when supplied")
    for row in rows:
        # The prompt may omit empty qualifiers to save output tokens;
        # every consumer downstream reads row["qualifiers"].
        row.setdefault("qualifiers", [])
    return rows


def extract_window(extractor, chunk: TextChunk, validate=None):
    """One window through the extractor's format-repair loop: a malformed
    answer is re-asked with the parse error instead of failing the window.
    The "Context" rules come from the language's ``context_rules.txt``; a body with
    ``[[Dn]]`` device markers (per-device provenance) adds ``dispositivo_rules.txt``."""
    extractor.reset_error_state()
    prompts = getattr(extractor, "prompts", {}) or {}
    rules = []
    if MARKER_RE.search(chunk.body):
        rules.append(prompts.get("triplet_extraction_dispositivo"))
    if "Remissões de " in (chunk.context or ""):
        rules.append(prompts.get("triplet_extraction_remissoes"))
    extra = "\n".join(r for r in rules if r) or None
    kwargs = {"extra_rules": extra} if extra else {}
    return extractor.extract_triplets_from_text(chunk.body, context=chunk.context or None,
                                                validate=validate or parse_response, **kwargs)


def _doc_key(source_id) -> str:
    if type(source_id) not in (int, str) or not str(source_id).strip():
        raise ValueError("document IDs must be integers or nonempty strings")
    # Same representation as the public "{id}::{index}" provenance.
    return str(source_id)


def _import_legacy(db, path, source_field):
    groups: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                parse_response([row])
                key = _doc_key(row[source_field])
            except (ValueError, KeyError) as error:
                raise ValueError(f"Invalid legacy row {path}:{n}: {error}") from error
            groups.setdefault(key, []).append(_json(row) + "\n")
    # -1 means the operator asserted this entire legacy document was
    # complete. Old chunk indices do not identify slices under the new
    # splitter. Never map old per-row success to new per-chunk success.
    db.executemany("INSERT INTO chunks VALUES (?, -1, ?)",
                   ((key, "".join(lines)) for key, lines in groups.items()))


def _prepare(db, output, documents, source_field, signature, trust_legacy):
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS settings (signature TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, digest TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS chunks (doc TEXT, part INTEGER, payload TEXT NOT NULL, "
                   "PRIMARY KEY (doc, part))")
        saved = db.execute("SELECT signature FROM settings").fetchone()
        if saved is None:
            if output.exists() and output.stat().st_size:
                if not trust_legacy:
                    raise ValueError(f"{output} has no extraction checkpoint. Use a fresh --output, "
                                     "or --trust-legacy only if ALL represented documents are complete.")
                _import_legacy(db, output, source_field)
            db.execute("INSERT INTO settings VALUES (?)", (signature,))
        elif saved[0] != signature:
            raise ValueError("Extraction settings changed; use a fresh --output")
        seen = set()
        for doc in documents:
            key = _doc_key(doc.id)
            if key in seen:
                raise ValueError(f"Duplicate document ID {key!r}")
            seen.add(key)
            if not isinstance(doc.text, str):
                raise ValueError(f"Document {key!r}: text must be a string")
            validate_windows(doc)
            identity = [doc.id, doc.metadata, doc.text]
            if doc.windows is not None:
                identity.append([_window_json(w) for w in doc.windows])
            digest = hashlib.sha256(_json(identity).encode()).hexdigest()
            old = db.execute("SELECT digest FROM documents WHERE id=?", (key,)).fetchone()
            if old and old[0] != digest:
                raise ValueError(f"Document {key!r} changed; use a fresh --output")
            if not old:
                db.execute("INSERT INTO documents VALUES (?, ?)", (key, digest))


def _publish(db, output: Path):
    temp = None
    try:
        with db:
            # Serialize snapshots with concurrent commits/publishers.
            db.execute("BEGIN IMMEDIATE")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                             dir=output.parent, delete=False) as f:
                temp = Path(f.name)
                for payload, in db.execute("SELECT payload FROM chunks ORDER BY rowid"):
                    f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def extract_documents(
    documents: Iterable[Document], output: Path, *, source_field: str,
    extract: Callable[[TextChunk], object], max_chars: int = 0, overlap: int = 0,
    retry_passes: int = 2, settings: tuple = (), trust_legacy: bool = False,
    max_workers: int = 1,
) -> int:
    """Returns CLI status: 0 if complete, 1 if any chunk exhausted all attempts."""
    if retry_passes < 0:
        raise ValueError("retry_passes must be nonnegative")
    documents = list(documents)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    state = Path(str(output) + ".state.sqlite3")
    # Precomputed windows ignore max_chars/overlap; never resume one mode as the other.
    mode = "structural-v1" if any(d.windows is not None for d in documents) else "windows-v1"
    signature = _json([mode, source_field, max_chars, overlap, settings])
    with closing(sqlite3.connect(state)) as db:
        db.execute("PRAGMA synchronous=FULL")
        _prepare(db, output, documents, source_field, signature, trust_legacy)
        done = set(db.execute("SELECT doc, part FROM chunks"))
        pending = (
            (doc, idx, window) for doc in documents if (str(doc.id), -1) not in done
            for idx, window in enumerate(document_windows(doc, max_chars, overlap))
            if (str(doc.id), idx) not in done
        )
        def work(doc, idx, window):
            # Runs in a worker thread: only the model call and parsing, never
            # the database (sqlite connections stay on the calling thread).
            chunk = window.chunk
            key = f"{doc.id}::{idx}"
            rows = parse_response(extract(chunk)) if chunk.body.strip() else []
            tags = {**doc.metadata, source_field: doc.id, "source_chunk_id": key,
                    "source_chunk_index": idx, "source_char_start": chunk.start,
                    "source_char_end": chunk.end}
            if doc.windows is None:
                tags["source_context_start"] = chunk.start - len(chunk.context)
            else:  # the context is not a slice of the source: carry it literally
                tags["source_context_start"] = chunk.start
                tags["source_window_context"] = chunk.context
                tags.update({f"source_{k}": v for k, v in window.meta.items() if k not in _PROVENANCE_META})
                marcadores = window.meta.get("dispositivo_marcadores")
                if marcadores:
                    texts = marked_chunks(chunk.body, marcadores)
                    rows = [{**row, **{k: tags[k] for k in ("source_regulatory_chunk_ids",) if k in tags}}
                            for row in rows]
                    atribuir_dispositivos(rows, texts, marcadores, window.meta.get("dispositivo_spans"),
                                          window_chunk_ids=list(marcadores.values()))
                rems = window.meta.get("remissoes")
                if rems is not None:
                    ids = window.meta.get("regulatory_chunk_ids") or []
                    rows = [{**row, "source_regulatory_chunk_ids": ids} for row in rows]
                    aplicar_remissoes(rows, {i: {"remissoes": rems.get(i, []), "chunk_id": i} for i in ids})
            return rows, "".join(_json({**row, **tags}) + "\n" for row in rows)

        def commit(doc, idx, rows, payload):
            # Storage errors must propagate; never report them as model
            # failures or publish a completion marker before its payload.
            with db:
                db.execute("INSERT INTO chunks VALUES (?, ?, ?) ON CONFLICT(doc, part) DO NOTHING",
                           (str(doc.id), idx, payload))
            logger.info("Chunk %s::%d completed: %d triplets", doc.id, idx, len(rows))

        for attempt in range(retry_passes + 1):
            failed = []
            if max_workers <= 1:
                for doc, idx, window in pending:
                    try:
                        rows, payload = work(doc, idx, window)
                    except (_ClientSetupError, UsageLimitError):
                        raise
                    except Exception as error:
                        logger.warning("Chunk %s::%d failed (pass %d): %s", doc.id, idx, attempt + 1, error)
                        failed.append((doc, idx, window))
                        continue
                    commit(doc, idx, rows, payload)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {pool.submit(work, *item): item for item in pending}
                    try:
                        for future in as_completed(futures):
                            doc, idx, window = futures[future]
                            try:
                                rows, payload = future.result()
                            except (_ClientSetupError, UsageLimitError):
                                raise
                            except Exception as error:
                                logger.warning("Chunk %s::%d failed (pass %d): %s",
                                               doc.id, idx, attempt + 1, error)
                                failed.append((doc, idx, window))
                                continue
                            commit(doc, idx, rows, payload)
                    except BaseException:
                        for f in futures:
                            f.cancel()
                        raise
            if not failed:
                break
            pending = failed
        _publish(db, output)
    if failed:
        logger.error("%d incomplete chunks; rerun with the same output to retry", len(failed))
    return int(bool(failed))


def add_extraction_options(parser: argparse.ArgumentParser):
    parser.add_argument("--retry-passes", type=int, default=2, help="Extra passes over failed chunks.")
    parser.add_argument("--max-chars", type=int, help="Source window budget including left context; "
                        "default: extraction.max_chars (<=0 disables splitting).")
    parser.add_argument("--overlap-chars", type=int, help="Maximum left context, capped at half "
                        "the window; default: extraction.overlap_chars.")
    parser.add_argument("--workers", type=int, help="Concurrent windows sent to the model; "
                        "default: extraction.max_parallel_workers (1 = sequential).")
    parser.add_argument("--trust-legacy", action="store_true", help="Import a JSONL without a "
                        "checkpoint, asserting ALL documents represented (including chunk-tagged "
                        "ones) are complete. For partial legacy data use a fresh --output instead.")


def _extraction_model(config) -> str:
    from src.ontodisco.llm.llm_client import stage_model

    return stage_model(config.llm, "extraction")


def run_driver(args, documents, source_field) -> int:
    from src.ontodisco.core.pipeline import load_config
    from src.ontodisco.llm.openai_utils import LLMTripletExtractor

    config = load_config(args.config)
    mode = getattr(config.extraction, "mode", "legacy") or "legacy"
    if mode not in ("legacy", "normativo"):
        raise ValueError(f"extraction.mode must be 'legacy' or 'normativo', got {mode!r}")
    validate = None
    if mode == "normativo":
        from src.ontodisco.normative.normativo import validar_normativo

        def validate(result):  # schema first, then the legacy checks every consumer relies on
            return parse_response(validar_normativo(result))
    extractor = None
    lock = threading.Lock()
    window_out: list[int] = []  # completion tokens per window, all attempts included

    def extract(chunk):
        nonlocal extractor
        with lock:  # workers share one client; build it exactly once
            if extractor is None:
                from src.ontodisco.llm.llm_client import llm_client_kwargs, stage_model

                try:
                    kwargs = llm_client_kwargs(config, model=stage_model(config.llm, "extraction"))
                except RuntimeError as error:
                    raise _ClientSetupError(str(error)) from error
                try:
                    built = LLMTripletExtractor(**kwargs)
                except Exception as error:
                    raise _ClientSetupError("Could not initialize the extraction client") from error
                if not (built.prompts.get("triplet_extraction_context") or "").strip():
                    raise _ClientSetupError("Empty triplet_extraction_context prompt (context_rules.txt)")
                if mode == "normativo":
                    normativo = (built.prompts.get("triplet_extraction_normativo") or "").strip()
                    if not normativo:
                        raise _ClientSetupError("extraction.mode=normativo but prompt_normativo.txt is missing "
                                                f"for language {config.language!r}")
                    built.prompts["triplet_extraction"] = normativo
                extractor = built
        try:
            return extract_window(extractor, chunk, validate)
        finally:
            usage = getattr(extractor, "window_usage", None)
            if usage is not None:
                _, tokens_out = usage()
                with lock:
                    window_out.append(tokens_out)

    workers = getattr(args, "workers", None)
    if workers is None:
        workers = getattr(config.extraction, "max_parallel_workers", 1)
    effort = getattr(config.llm, "effort", None)
    settings = (config.language, _extraction_model(config), config.llm.base_url)
    if mode != "legacy":  # legacy checkpoints keep their signature and stay resumable
        settings += (f"mode={mode}",)
    if effort:  # only when set: checkpoints written without it stay resumable
        settings += (f"effort={effort}",)

    status = extract_documents(
        documents, Path(args.output), source_field=source_field, extract=extract,
        max_chars=config.extraction.max_chars if args.max_chars is None else args.max_chars,
        overlap=config.extraction.overlap_chars if args.overlap_chars is None else args.overlap_chars,
        retry_passes=args.retry_passes, settings=settings,
        trust_legacy=args.trust_legacy, max_workers=max(1, workers),
    )
    if extractor is not None:
        prompt, completion = extractor.calculate_used_tokens()
        logger.info("Tokens: prompt=%d completion=%d cost=$%.4f", prompt, completion, extractor.calculate_cost())
    if window_out:
        ordered = sorted(window_out)
        logger.info("Completion tokens per window: n=%d p50=%d p90=%d max=%d", len(ordered),
                    ordered[len(ordered) // 2], ordered[int(len(ordered) * 0.9)], ordered[-1])
    return status
