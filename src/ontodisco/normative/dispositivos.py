"""Normative triggers and per-device attribution of extracted triples.

Shared by ``scripts.eval.baseline_metrics`` (trigger coverage), the per-device
provenance fallback of ``corpus_extraction`` and the missing-qualifier check of
``scripts.export.filter_grounded_triplets``. No LLM, no I/O.

* A *trigger* is a phrase in a device that, per the evaluation report (§4.2 step 3),
  must surface as a qualifier on the main triple: "desde que" -> condição,
  "exceto"/"salvo" -> exceção, "em até N dias"/"no prazo de" -> prazo,
  "a partir de" -> início.
* A triple *covers* a trigger when it carries a qualifier whose label belongs to the
  trigger's kind (``QUALIFIER_KINDS``), or (prazo only) when the qualifier object
  holds the deadline itself.
* A triple is *in scope* of a trigger when its object occurs (``present``)
  in the same sentence as the trigger. Sentences end at ``.``, ``;`` or ``:``
  followed by whitespace, so "…desde que atendidos os seguintes critérios:" keeps
  the condition with its main clause.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

# ───────────────────────────── matching primitives ─────────────────────────────
# Accent-folded token matching of an entity in a text, also used by the chunk audit
# (chunking/audit/triplas.py), which measures triple -> device attribution with it.

STOP = frozenset(
    "das dos nos nas para por com sem sob sobre entre aos uns umas que seu sua seus suas pelo pela pelos "
    "pelas ate apos como quando onde cujo cuja cujos cujas este esta esse essa estes estas esses essas "
    "deste desta neste nesta nesse nessa qual quais mais menos nao ser sao foi tem ter caso cada".split()
)


def fold(s: str) -> str:
    s = s.replace("°", "o")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def tokens(s: str) -> list[str]:
    return re.findall(r"§|[a-z0-9]+", fold(s))


class Text:
    __slots__ = ("seq", "stems")

    def __init__(self, s: str):
        toks = tokens(s)
        self.seq = " " + " ".join(toks) + " "
        self.stems = {t[:5] for t in toks if len(t) >= 3}


class Entity:
    __slots__ = ("raw", "seq", "stems")

    def __init__(self, s: str):
        toks = tokens(s)
        self.raw = s
        self.seq = " " + " ".join(toks) + " " if toks else ""
        self.stems = sorted({t[:5] for t in toks if len(t) >= 3 and t not in STOP and not t.isdigit()})


def present(e: Entity, t: Text, mode: str) -> int:
    """2 = exact token sequence, 1 = content tokens, 0 = absent."""
    if not e.seq:
        return 0
    if e.seq in t.seq:
        return 2
    if mode == "exato" or len(e.stems) < 2:
        return 0
    need = len(e.stems) if mode == "tokens" else math.ceil(0.8 * len(e.stems))
    return 1 if sum(s in t.stems for s in e.stems) >= need else 0


# ───────────────────────────── triggers ─────────────────────────────

TRIGGERS: dict[str, re.Pattern] = {
    "condição": re.compile(r"\bdesde que\b"),
    "exceção": re.compile(r"\b(?:exceto|salvo)\b"),
    "prazo": re.compile(r"\b(?:em ate|no prazo (?:maximo )?de|com antecedencia (?:minima )?de)\s+\d+"),
    "início": re.compile(r"\ba partir d[aeo]s?\b"),
}

# folded qualifier labels accepted as covering each trigger kind
QUALIFIER_KINDS: dict[str, re.Pattern] = {
    "condição": re.compile(r"condic|requisito|criterio|hipotese"),
    "exceção": re.compile(r"excec|ressalva|salvo|exclus"),
    "prazo": re.compile(r"prazo|antecedenc|periodo|tempo maximo|data limite"),
    "início": re.compile(r"inicio|a partir|termo inicial|contad|vigencia inicio|data de vigencia"),
}

# relations that state a duty, permission, prohibition or competence (folded)
_DEONTIC_REL = re.compile(r"\b(?:dev[ea]r?|deve|obrig|pode|poder|vedad|proib|compet|responsav|direito|cabe|incumb)")
DEONTIC_TYPES = {"obrigação", "permissão", "proibição"}

_SENT = re.compile(r"(?<=[.;:])\s+")
_DEADLINE_VALUE = re.compile(r"\b\d+\s*(?:\(\w+\)\s*)?(?:dias?|meses|mes|anos?|horas?)\b")


def is_deontic(t: dict) -> bool:
    if t.get("tipo_enunciado") in DEONTIC_TYPES:
        return True
    return bool(_DEONTIC_REL.search(fold(t.get("relation", ""))))


def qualifier_kinds(t: dict) -> set[str]:
    out = set()
    for q in t.get("qualifiers") or []:
        lab = fold(q.get("relation", ""))
        for kind, rx in QUALIFIER_KINDS.items():
            if rx.search(lab):
                out.add(kind)
        if _DEADLINE_VALUE.search(fold(q.get("object", ""))):
            out.add("prazo")
    return out


def sentences(text: str) -> list[str]:
    return [s for s in _SENT.split(text) if s.strip()]


def triggers_in(text: str) -> set[str]:
    f = fold(text)
    return {k for k, rx in TRIGGERS.items() if rx.search(f)}


@dataclass
class Scope:
    kinds: set[str]          # trigger kinds sharing a sentence with the triple's object
    missing: set[str]        # of those, the kinds the triple does not cover


def scope(t: dict, chunk_text: str) -> Scope:
    """Triggers of ``chunk_text`` that apply to triple ``t`` and the ones it misses."""
    o = Entity(t.get("object", ""))
    kinds: set[str] = set()
    for s in sentences(chunk_text):
        trig = triggers_in(s)
        if trig and present(o, Text(s), "tokens"):
            kinds |= trig
    return Scope(kinds, kinds - qualifier_kinds(t))


def attribute(t: dict, chunks: list[dict]) -> str | None:
    """chunk_id of the device that best holds subject and object of ``t``, else None.

    Score per chunk = presence of object, subject, relation and each qualifier object
    (0..2 each, ``present`` in "tokens" mode); the object must be present. Only a
    single best chunk is returned; a tie returns None.
    """
    o = Entity(t.get("object", ""))
    others = [Entity(t.get("subject", "")), Entity(t.get("relation", ""))]
    others += [Entity(q.get("object", "")) for q in t.get("qualifiers") or []]
    best, best_ids = 0, []
    for c in chunks:
        txt = Text(c["texto"])
        po = present(o, txt, "tokens")
        if not po:
            continue
        score = po + sum(present(e, txt, "tokens") for e in others)
        if score > best:
            best, best_ids = score, [c["chunk_id"]]
        elif score == best:
            best_ids.append(c["chunk_id"])
    return best_ids[0] if len(best_ids) == 1 else None
