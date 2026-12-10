"""Bounded source windows with disjoint evidence regions and optional left context."""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Iterator


_BREAKS = (
    re.compile(r"\r?\n[^\S\r\n]*\r?\n"),  # blank line (also CRLF)
    re.compile(r"(?<=[.!?…])\s+"),
    re.compile(r"\s+"),
)


@dataclass(frozen=True)
class TextChunk:
    """Offsets are Python character indices into the original, unmodified source.

    Only ``body`` owns new evidence. ``context`` is an exact suffix of text
    already processed; it can resolve a pronoun or a fact spanning the split.
    """
    start: int  # first owned character
    context: str
    body: str

    @property
    def end(self) -> int:
        return self.start + len(self.body)


def _left_context(text: str, start: int, budget: int) -> str:
    floor = max(0, start - budget)
    suffix = text[floor:start]
    last_content = len(suffix.rstrip())
    if not last_content:
        return ""
    # Prefer complete trailing paragraphs/sentences/words. Never throw
    # away the entire overlap merely because the previous unit was long.
    for boundary in _BREAKS:
        if floor == 0 or (boundary is _BREAKS[-1] and text[floor - 1].isspace()):
            return suffix
        for match in boundary.finditer(suffix):
            if match.end() < last_content:
                return suffix[match.end():]
    return suffix


def _body_end(text: str, start: int, limit: int) -> int:
    if limit == len(text):
        return limit
    window = text[start:limit]
    if not window.strip():
        return limit
    leading_space = len(window) - len(window.lstrip())
    for boundary in _BREAKS:
        if boundary.match(text, limit, limit + 4):
            return limit
        if boundary is _BREAKS[-1] and (text[limit].isspace() or window[-1].isspace()):
            return limit
        last = None
        for match in boundary.finditer(window):
            if match.start() > leading_space:
                last = match.end()
        if last is not None:
            return start + last
    return limit  # no usable boundary (e.g. a long unbroken identifier)


def iter_chunks(text: str, max_chars: int, overlap: int = 0) -> Iterator[TextChunk]:
    """Each positive budget includes both context and body. Bodies reconstruct the source."""
    if max_chars <= 0 or len(text) <= max_chars:
        yield TextChunk(0, "", text)
        return
    budget = min(max(overlap, 0), max_chars // 2)
    start = 0
    while start < len(text):
        context = _left_context(text, start, budget)
        limit = min(len(text), start + max_chars - len(context))
        end = _body_end(text, start, limit)
        yield TextChunk(start, context, text[start:end])
        start = end


def chunk_text(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """Return plain source windows. Use ``iter_chunks`` to distinguish context from evidence."""
    return [chunk.context + chunk.body for chunk in iter_chunks(text, max_chars, overlap)]
