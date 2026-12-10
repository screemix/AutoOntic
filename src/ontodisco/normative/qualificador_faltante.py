"""Missing-qualifier check (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2 step 7). Regex, no LLM.

A normative triple (obligation, permission, prohibition or right) whose source device says "desde que"
(condição), "exceto / salvo / ressalvado" (exceção) or "em até N dias / no prazo de" (prazo), but which
carries no qualifier of that kind, is marked ``qualificador_faltante: [kinds]``. The fact is kept; the device
goes to a re-extraction queue (``fila_reextracao``).

The device is the triple's own (``dispositivo``, Phase 1), or the one ``provenance.atribuir_dispositivos``
infers from the triple's text when the extraction predates Phase 1: legacy windows list up to 11 articles.
A kind counts as present when a qualifier label canonicalizes to it (veto_canonico.canonizar_qualificador)
or when the relation/object/qualifier text already carries the cue ("prazo para providenciar…").
"""

from __future__ import annotations

import re
import unicodedata

from src.ontodisco.core.provenance import atribuir_dispositivos
from src.ontodisco.normative.veto_canonico import canonizar_qualificador, modalidade


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", (s or "").lower()) if not unicodedata.combining(c))


CUES = {
    "condição": re.compile(r"\bdesde que\b|\bcontanto que\b|\bcondicionad[oa]s? a\b"),
    "exceção": re.compile(r"\bexceto\b|\bsalvo\b|\bressalvad[oa]s?\b|\bexcetuad[oa]s?\b"),
    "prazo": re.compile(r"\bem ate \d+|\bno prazo (maximo )?de\b|\bprazo de ate\b|\bate \d+ (dias|horas|meses)\b"),
}
# qualifier canonical labels that satisfy each kind
_SATISFY = {"condição": {"condição"}, "exceção": {"exceção"}, "prazo": {"prazo", "início do prazo"}}
_TEXT_PRESENT = {"condição": re.compile(r"desde que|condic"), "exceção": re.compile(r"exceto|salvo|exce[cç]|ressalv"),
                 "prazo": re.compile(r"prazo|periodo|\d+ (dias|horas|meses)|em ate")}
_DIREITO = re.compile(r"\bdireito\b|\bfaz jus\b|\bassegurad")


def normativa(t: dict) -> bool:
    rel = t.get("relation") or ""
    return modalidade(rel) in {"obrigação", "permissão", "proibição"} or bool(_DIREITO.search(_fold(rel)))


def faltantes(t: dict, texto: str) -> list[str]:
    """Kinds cued in ``texto`` and absent from the triple."""
    src = _fold(texto)
    have = set()
    bag = [t.get("relation"), t.get("object")]
    for q in t.get("qualifiers") or ():
        if isinstance(q, dict):
            c = canonizar_qualificador(q.get("relation") or "")
            have.update(k for k, ok in _SATISFY.items() if c in ok)
            bag += [q.get("relation"), q.get("object")]
    bag_f = _fold(" ".join(x for x in bag if x))
    return [k for k, rx in CUES.items()
            if rx.search(src) and k not in have and not _TEXT_PRESENT[k].search(bag_f)]


def marcar(rows: list[dict], chunks: dict) -> tuple[list[dict], list[dict]]:
    """Copies of ``rows`` with ``qualificador_faltante`` on normative triples that miss a cued kind, plus the
    re-extraction queue: one entry per device, with the kinds and the indices of the triples that flagged it."""
    out, fila = [], {}
    for i, t in enumerate(rows):
        t2 = dict(t)
        if normativa(t):
            cid = t.get("dispositivo")
            if not (isinstance(cid, str) and cid in chunks):
                cid = atribuir_dispositivos([dict(t, dispositivo=None)], chunks)[0]["dispositivo"]
            texto = chunks.get(cid) if cid else None
            texto = texto["texto"] if isinstance(texto, dict) else texto
            if texto:
                kinds = faltantes(t, texto)
                if kinds:
                    t2["qualificador_faltante"] = kinds
                    e = fila.setdefault(cid, {"dispositivo": cid, "tipos": set(), "triplas": []})
                    e["tipos"].update(kinds)
                    e["triplas"].append(i)
        out.append(t2)
    queue = [{**e, "tipos": sorted(e["tipos"])} for e in fila.values()]
    return out, queue
