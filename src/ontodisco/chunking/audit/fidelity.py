"""Fidelity checks: chunks must reproduce the normalized source.

1. Sequence: concatenating ``texto`` in order (headings re-inserted from
   ``hierarquia`` transitions; ``breadcrumb``/``contexto``/overlap excluded)
   must equal the cleaned flow with table regions removed, whitespace
   collapsed. Noise removed under C8 is not part of the cleaned flow.
2. Tables: word-multiset overlap between each raw table region and the
   ``texto`` of its chunks (Markdown pipes and fences ignored).
3. Coverage: word-multiset recall of all chunk texts against the cleaned
   page texts (catches silently lost text).
"""

from __future__ import annotations

import difflib
import re
from collections import Counter

from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.chunking.structure import Parsed
from src.ontodisco.chunking.tables import word_overlap


def _collapse(s: str) -> str:
    return " ".join(s.split())


def _words(s: str) -> Counter:
    s = re.sub(r"```text|```|\|\s*-{3}\s*", " ", s)
    s = s.replace("\\|", " ").replace("|", " ")
    return Counter(w for w in re.findall(r"\w+", s.lower()))


def reconstruct(chunks: list[RegulatoryChunk]) -> str:
    return _reconstruct_indexed(chunks)[0]


def _reconstruct_indexed(chunks: list[RegulatoryChunk]) -> tuple[str, list[tuple[int, str]]]:
    """reconstruct() plus (first word index, chunk_id) for every chunk, so a
    divergence position can be mapped back to the chunk that holds it."""
    out, prev, starts, n_words = [], [], [], 0
    for c in chunks:
        if c.tipo_bloco == "anexo":
            continue
        h = c.hierarquia
        i = 0
        while i < min(len(prev), len(h)) and prev[i] == h[i]:
            i += 1
        starts.append((n_words, c.chunk_id))
        for piece in h[i:]:
            out.append(piece)
            n_words += len(piece.split())
        prev = h
        if c.tipo_bloco != "tabela":
            out.append(c.texto)
            n_words += len(c.texto.split())
    return _collapse(" ".join(out)), starts


def _boundary_headings(chunks: list[RegulatoryChunk]) -> dict[int, set[str]]:
    """Word index in reconstruct()'s output -> headings that a chunk starting
    there carries in ``hierarquia`` but that reconstruct() did NOT re-insert
    (shared with the previous chunk: the same heading repeated under the same
    parent). Both the chunk start and the start of its ``texto`` (after the
    re-inserted pieces) map to them: only there can such a heading be missing."""
    out: dict[int, set[str]] = {}
    prev, n_words = [], 0
    for c in chunks:
        if c.tipo_bloco == "anexo":
            continue
        h = c.hierarquia
        i = 0
        while i < min(len(prev), len(h)) and prev[i] == h[i]:
            i += 1
        kept = {_collapse(x) for x in h[:i]}
        out.setdefault(n_words, set()).update(kept)
        n_words += sum(len(piece.split()) for piece in h[i:])
        out.setdefault(n_words, set()).update(kept)
        prev = h
        if c.tipo_bloco != "tabela":
            n_words += len(c.texto.split())
    return out


_FILLER = re.compile(r"^[\\_\-.\s()]*$")


def _classify(tag: str, src_words: list[str], got_words: list[str], headings: set[str]) -> str:
    """Why a sequence divergence happened, when it is known to be harmless:
    - ``cabecalho_repetido``: the missing words are a heading that the chunks
      carry in ``hierarquia``. The same heading repeated under the same parent
      ("### Entidades relacionadas:" for every BDGD entity) makes no hierarchy
      transition, so reconstruct() cannot re-insert it -- the text is not lost.
      ``headings`` must be the ones that can be missing AT THIS POSITION
      (``_boundary_headings``): body text that merely equals some heading of
      the document, lost elsewhere, is real loss;
    - ``preenchimento``: only form-filler underscores/dots differ;
    - ``texto``: anything else (a real divergence to investigate)."""
    removed, added = " ".join(src_words), " ".join(got_words)
    if tag == "delete" and _collapse(removed) in headings:
        return "cabecalho_repetido"
    if _FILLER.match(removed) and _FILLER.match(added):
        return "preenchimento"
    return "texto"


def check(parsed: Parsed, chunks: list[RegulatoryChunk]) -> dict:
    flow = parsed.src.flow
    pieces, pos = [], 0
    for t in sorted(parsed.tables, key=lambda t: t.start):
        pieces.append(flow[pos:t.start])
        pos = t.end
    pieces.append(flow[pos:])
    expected = _collapse(" ".join(pieces))
    got, starts = _reconstruct_indexed(chunks)
    seq_ok = expected == got
    diff, classes = [], Counter()
    if not seq_ok:
        a, b = expected.split(), got.split()
        boundaries = _boundary_headings(chunks)
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            kind = _classify(tag, a[i1:i2], b[j1:j2], boundaries.get(j1, set()))
            classes[kind] += 1
            if len(diff) < 20:
                chunk_id = next((cid for start, cid in reversed(starts) if start <= j1), None)
                diff.append({"op": tag, "classe": kind,
                             "pos_palavra_fonte": i1, "pos_palavra_chunks": j1,
                             "pos_char_fonte": len(" ".join(a[:i1])) + (1 if i1 else 0),
                             "chunk_id": chunk_id,
                             "fonte": " ".join(a[max(0, i1 - 5):i2 + 5])[:300],
                             "chunks": " ".join(b[max(0, j1 - 5):j2 + 5])[:300]})
    tables = []
    for t in parsed.tables:
        texts = [c.texto for c in chunks if c.tipo_bloco == "tabela" and c.pagina_inicio == t.page_start
                 and (c.dispositivo or "").startswith(f"Tabela {t.number}")]
        joined = "\n".join(texts)
        tables.append({"tabela": t.number, "pagina": t.page_start, "modo": t.mode,
                       "sobreposicao_palavras": round(word_overlap(t.raw_text, re.sub(r"[|`]", " ", joined)), 3)})
    cleaned = Counter()
    for p in parsed.src.pages:
        if not p.sem_texto:
            cleaned += _words(p.text)
    # headings are carried in ``hierarquia`` (re-inserted by reconstruct), tables in their own chunks
    produced = _words(got) + _words("\n".join(c.texto for c in chunks if c.tipo_bloco == "tabela"))
    common = sum((cleaned & produced).values())
    return {
        "sequencia_identica": seq_ok,
        # True when every divergence is a known-harmless kind (see _classify).
        "sequencia_equivalente": seq_ok or (bool(classes) and set(classes) <= {"cabecalho_repetido", "preenchimento"}),
        "divergencias_por_classe": dict(classes),
        "palavras_fonte": len(expected.split()),
        "palavras_chunks": len(got.split()),
        "diff": diff,
        "tabelas": tables,
        "recall_palavras_vs_paginas_limpas": round(common / max(1, sum(cleaned.values())), 4),
        "precisao_palavras_vs_paginas_limpas": round(common / max(1, sum(produced.values())), 4),
    }
