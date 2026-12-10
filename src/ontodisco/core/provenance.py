"""Per-device provenance of extracted triples (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2, step 1).

A window built by ``to_corpus --marcadores-dispositivo`` precedes each chunk with a line
``[[Dn]]``; its meta maps ``Dn`` to the chunk_id (``dispositivo_marcadores``) and gives the
chunk spans in the document (``dispositivo_spans``). The model returns ``"dispositivo": "Dn"``
per triple. ``atribuir_dispositivos`` turns that into the chunk_id, validated against the
window, and falls back to the deterministic heuristic of
``src.ontodisco.normative.dispositivos.attribute`` (built on ``dispositivos.present``) when the
label is missing or invalid, so step 1 also holds in plan B (§4.4).

Fields added to each triple (none removed or renamed):
* ``dispositivo``: chunk_id, or None when nothing could be attributed;
* ``dispositivo_origem``: ``"llm"`` | ``"heuristica"`` | ``"nao_atribuido"``;
* ``dispositivo_char_start`` / ``dispositivo_char_end``: the chunk's span in the document;
* ``evidencia_char_start`` / ``evidencia_char_end``: span of the object inside the chunk text,
  relative to the chunk, when the object occurs literally (case-insensitive), else None.
"""

from __future__ import annotations

import re

SCHEMA_VERSION = 2
MARKER_RE = re.compile(r"\[\[(D\d+)\]\]\n?")


def marked_chunks(body: str, marcadores: dict[str, str]) -> dict[str, str]:
    """chunk_id -> its text, cut from a window body at the ``[[Dn]]`` markers."""
    out, hits = {}, list(MARKER_RE.finditer(body))
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(body)
        cid = marcadores.get(m.group(1))
        if cid:
            out[cid] = body[m.end():end].rstrip("\n")
    return out


def strip_markers(text: str) -> str:
    return MARKER_RE.sub("", text)


def _heuristic(t: dict, chunk_ids: list[str], chunks: dict) -> str | None:
    from src.ontodisco.normative.dispositivos import attribute

    cands = [{"chunk_id": c, "texto": chunks[c]["texto"] if isinstance(chunks[c], dict) else chunks[c]}
             for c in chunk_ids if c in chunks]
    return attribute(t, cands)


def _evidence(t: dict, text: str) -> tuple[int | None, int | None]:
    obj = (t.get("object") or "").strip()
    if not obj:
        return None, None
    i = text.lower().find(obj.lower())
    return (i, i + len(obj)) if i >= 0 else (None, None)


def atribuir_dispositivos(rows: list[dict], chunks: dict, marcadores: dict[str, str] | None = None,
                          spans: dict[str, list[int]] | None = None,
                          window_chunk_ids: list[str] | None = None) -> list[dict]:
    """Resolve each row's device in place and return ``rows``.

    ``chunks``: chunk_id -> chunk dict (with ``texto``) or chunk text. ``marcadores``: the window's
    ``Dn`` -> chunk_id map. ``window_chunk_ids``: the chunks of the window (defaults to the row's
    ``source_regulatory_chunk_ids``). A label naming a chunk outside the window is invalid.
    """
    marcadores = marcadores or {}
    for t in rows:
        allowed = list(window_chunk_ids or t.get("source_regulatory_chunk_ids") or [])
        label = t.get("dispositivo")
        cid = marcadores.get(label, label) if isinstance(label, str) else None
        if cid and cid in allowed:
            origem = "llm"
        else:
            cid = _heuristic(t, allowed, chunks)
            origem = "heuristica" if cid else "nao_atribuido"
        t["dispositivo"] = cid
        t["dispositivo_origem"] = origem
        span = (spans or {}).get(cid) if cid else None
        t["dispositivo_char_start"], t["dispositivo_char_end"] = (span or [None, None])[:2]
        text = chunks.get(cid) if cid else None
        text = text["texto"] if isinstance(text, dict) else text
        t["evidencia_char_start"], t["evidencia_char_end"] = _evidence(t, text) if text else (None, None)
        t["schema_version"] = SCHEMA_VERSION
    return rows
