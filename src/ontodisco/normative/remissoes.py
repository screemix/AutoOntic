"""Cross-references resolved for the triples (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2 step 2).

The chunker already resolves every cross-reference of a device (``chunker.remissoes()``, e.g.
"REN 1.000/2021, art. 43", "PRODIST Módulo 5, item 6"). This module carries that resolution to the
triples, without LLM:

* ``resolver_objeto(value, chunks)``: an object/subject that is a bare structural reference
  ("art. 43", "disposto no § 2º do art. 89", "item 6 desta Seção") -> the resolved form, picked
  from the ``remissoes`` of the given chunks (the triple's device first, then its window); the
  more specific labels of the value (§, inciso, alínea, item) are appended. None when no single
  remissão matches.
* ``aplicar_remissoes(rows, chunks)``: adds ``object_remissao`` / ``subject_remissao`` (the
  resolved form) and ``object_eli`` / ``subject_eli`` when the value is a pure reference, or
  ``*_remissao_mencionada`` / ``*_eli_mencionada`` when it is a phrase mentioning one; the original
  fields are kept as extracted.
* ``triplas_remissao(chunks)``: one derived triple ``<device> remete a <target>`` per resolved
  remissão of each chunk, with stable ELI-like ids (grammar in docs/reports/GRAMATICA_ID_ELI.md).
"""

from __future__ import annotations

import re
import unicodedata

SCHEMA_VERSION = 2


def _fold(s: str) -> str:
    s = s.replace("°", "o").replace("º", "o")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


# labels as written in the value (original casing kept for the output)
_LABEL = re.compile(
    r"(?P<art>\barts?\.?\s*\d+(?:-[A-Z]+)?[º°o]?|\bartigos?\s+\d+(?:-[A-Z]+)?[º°o]?)"
    r"|(?P<par>§\s*\d+[º°o]?|\bpar[áa]grafo [úu]nico)"
    r"|(?P<inc>\bincisos?\s+[IVXLC]+(?:-[A-Z])?\b)"
    r"|(?P<ali>\bal[íi]neas?\s+\"?[a-z]\"?(?![a-z]))"
    r"|(?P<item>\bite(?:m|ns)\s+\d+(?:\.\d+)*)"
    r"|(?P<sec>\bse[çc][ãa]o\s+\d+(?:\.\d+)*)"
    r"|(?P<tab>\btabela\s+\d+)",
    re.I,
)
_ACT = re.compile(r"\b(?:resolu[çc][ãa]o normativa|ren|lei|decreto|prodist|m[óo]dulo|portaria|despacho)\b"
                  r"|\bn[ºo°]\s*\d", re.I)
_RELATIVE = re.compile(r"\b(?:dest[ea]|nest[ea]|do mesmo|da mesma)\s+(?:artigo|par[áa]grafo|inciso|al[íi]nea|item|"
                       r"cap[íi]tulo|se[çc][ãa]o|subse[çc][ãa]o|t[íi]tulo|anexo|m[óo]dulo|resolu[çc][ãa]o)\b|\bdo caput\b",
                       re.I)


def _canon_label(m: re.Match) -> str:
    kind = m.lastgroup
    raw = m.group(0)
    num = re.search(r"\d+(?:\.\d+)*(?:-[A-Z]+)?|[IVXLC]+(?:-[A-Z])?|único|unico|\"?[a-z]\"?$", raw.split(None, 1)[-1]
                    if kind != "par" else raw, re.I)
    n = num.group(0).strip('"') if num else raw
    if kind == "art":
        return f"art. {n}"
    if kind == "par":
        return "parágrafo único" if re.search(r"[úu]nico", raw, re.I) else f"§ {n}º"
    if kind == "inc":
        return f"inciso {n.upper()}"
    if kind == "ali":
        return f'alínea "{n.lower()}"'
    if kind == "item":
        return f"item {n}"
    if kind == "sec":
        return f"Seção {n}"
    return f"Tabela {n}"


def labels(value: str) -> list[str]:
    """Canonical labels in the order written (most specific first in Portuguese prose)."""
    return [_canon_label(m) for m in _LABEL.finditer(value)]


# [Decisão] longer values are statements that merely mention a device ("indicar … nos casos dos
# incisos III e IV do caput do art. 25"); resolving them would rewrite a fact, not a reference.
MAX_REFERENCE_CHARS = 80


def is_reference(value: str) -> bool:
    """A structural reference that does not name its act (what the triples leave unresolved)."""
    v = value.strip()
    if not v or len(v) > MAX_REFERENCE_CHARS or _ACT.search(v):
        return False
    return bool(_LABEL.search(v) or _RELATIVE.search(v))


_GLUE = set("""o a os as do da dos das de no na nos nas em que trata tratam disposto previsto prevista
conforme caput termos referido referida mencionado mencionada este esta deste desta neste nesta e ou
seguinte seguintes mesmo mesma presente""".split())


def is_pure_reference(value: str) -> bool:
    """Only labels and connectives ("o disposto no § 2º do art. 89"): the value *is* the reference.
    Otherwise ("suspender os prazos do art. 89") it is a fact that merely mentions one."""
    rest = _RELATIVE.sub(" ", _LABEL.sub(" ", value))
    words = [w for w in re.findall(r"[^\W\d_]+", _fold(rest)) if w not in {_fold(g) for g in _GLUE}]
    return not words


def _chunk_remissoes(chunks) -> list[str]:
    seen = []
    for c in chunks:
        for r in c.get("remissoes") or []:
            if not r.startswith("não resolvida") and r not in seen:
                seen.append(r)
    return seen


def _ends_with(rem: str, label: str) -> bool:
    return _fold(rem).rstrip().endswith(_fold(label))


def resolver_objeto(value: str, chunks) -> str | None:
    if not is_reference(value):
        return None
    labs = labels(value)
    rems = _chunk_remissoes(chunks)
    if labs:
        # the least specific label written (last) must close a single remissão
        for i in range(len(labs) - 1, -1, -1):
            hits = [r for r in rems if _ends_with(r, labs[i])]
            if len(hits) == 1:
                extra = [x for x in reversed(labs[:i]) if _fold(x) not in _fold(hits[0])]
                return ", ".join([hits[0], *extra])
            if len(hits) > 1:
                return None
        return None
    if re.search(r"resolu[çc][ãa]o", value, re.I) and chunks:
        return act_label(chunks[0])
    return None


def act_label(c: dict) -> str:
    if c.get("familia") == "PRODIST":
        return f"PRODIST Módulo {c.get('modulo')}"
    if c.get("familia") == "PRORET":
        return f"PRORET Submódulo {c.get('modulo')}"
    num = c.get("numero")
    return f"REN {num}/{c.get('ano')}" if num else (c.get("tipo_ato") or "ato")


# ───────────────────────── ELI-like ids ─────────────────────────

def _slug(s: str) -> str:
    s = re.sub(r"(\d)[º°]", r"\1", s)
    s = _fold(s)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def _num(s: str) -> str:
    return s.replace(".", "")


_ACT_FORMS = [
    (re.compile(r"^REN\s+(?:n[ºo°]\s*)?([\d.]+)(?:/(\d{4}))?", re.I), "ren"),
    (re.compile(r"^Resolu[çc][ãa]o Normativa\s+(?:ANEEL\s+)?n[ºo°]\s*([\d.]+)(?:/(\d{4}))?", re.I), "ren"),
    (re.compile(r"^Lei\s+n[ºo°]\s*([\d.]+)(?:/(\d{4}))?", re.I), "lei"),
    (re.compile(r"^Decreto\s+n[ºo°]\s*([\d.]+)(?:/(\d{4}))?", re.I), "decreto"),
]


def _act_eli(act: str, revisao: str | None = None) -> str | None:
    act = act.strip()
    for rx, kind in _ACT_FORMS:
        m = rx.match(act)
        if m:
            return f"{kind}/{m.group(2) or 'sd'}/{_num(m.group(1))}"
    m = re.match(r"^PRODIST M[óo]dulo\s+(\d+)", act, re.I)
    if m:
        return f"prodist/mod_{m.group(1)}" + (f"/rev_{revisao}" if revisao else "")
    m = re.match(r"^PRORET Subm[óo]dulo\s+([\d.]+)", act, re.I)
    if m:
        return f"proret/sub_{_slug(m.group(1))}" + (f"/v_{_slug(revisao)}" if revisao else "")
    return None


def _labels_eli(text: str) -> str:
    parts = []
    for m in _LABEL.finditer(text):
        lab = _canon_label(m)
        kind = m.lastgroup
        val = _slug(lab.split(" ", 1)[1]) if " " in lab else _slug(lab)
        parts.append({"art": "art", "par": "par", "inc": "inc", "ali": "ali", "item": "item",
                      "sec": "secao", "tab": "tabela"}[kind] + "_" + (val or "unico"))
    return "/".join(parts)


def eli_remissao(rem: str, citing: dict | None = None) -> str | None:
    """ELI-like id of a resolved remissão ("REN 1.000/2021, art. 89, § 2º" -> ren/2021/1000/art_89/par_2).

    PRODIST/PRORET targets carry the revision only when they cite their own module (the revision
    of the citing chunk); a reference to another module stays at Work level (no revision)."""
    head, _, rest = rem.partition(",")
    rev = None
    if citing and citing.get("familia") in ("PRODIST", "PRORET") and act_label(citing) == head.strip():
        rev = citing.get("versao")
    base = _act_eli(head, rev)
    if base is None:
        return None
    tail = _labels_eli(rest)
    return f"{base}/{tail}" if tail else base


def eli_dispositivo(c: dict) -> str:
    """ELI-like id of a chunk: act (with revision for PRODIST/PRORET) + its device labels.
    A range ("Art. 89, § 6º a § 8º") keeps both ends: art_89/par_6/a/par_8."""
    if c.get("familia") in ("PRODIST", "PRORET"):
        base = _act_eli(act_label(c), c.get("versao")) or _slug(c["doc_id"])
    else:
        base = _act_eli(act_label(c)) or _slug(c["doc_id"])
    disp = c.get("dispositivo") or ""
    tail = []
    for piece in re.split(r"\s+a\s+", disp):
        t = _labels_eli(piece)
        if "caput" in _fold(piece) and not t.count("/"):
            t = (t + "/caput") if t else "caput"
        if t:
            tail.append(t)
    if not tail and disp:
        tail.append(_slug(disp))
    return base + ("/" + "/a/".join(tail) if tail else "")


# ───────────────────────── applying to triples ─────────────────────────

def aplicar_remissoes(rows: list[dict], chunks: dict) -> list[dict]:
    """Add ``<campo>_remissao`` and ``<campo>_eli`` for subject/object that are bare references.
    Chunks searched: the row's ``dispositivo`` first, then its window (``source_regulatory_chunk_ids``)."""
    for t in rows:
        ids = list(t.get("source_regulatory_chunk_ids") or [])
        own = [chunks[t["dispositivo"]]] if t.get("dispositivo") in chunks else []
        window = [chunks[i] for i in ids if i in chunks]
        citing = own[0] if own else (window[0] if window else None)
        for campo in ("subject", "object"):
            v = t.get(campo) or ""
            if not is_reference(v):
                continue
            res = resolver_objeto(v, own) or resolver_objeto(v, window)
            if res:
                # [Decisão] a phrase that only mentions a device keeps its own meaning: the resolved
                # reference goes to *_remissao_mencionada and does not stand for the value
                key = f"{campo}_remissao" if is_pure_reference(v) else f"{campo}_remissao_mencionada"
                t[key] = res
                t[key.replace("remissao", "eli")] = eli_remissao(res, citing)
    return rows


def triplas_remissao(chunks) -> list[dict]:
    """Derived ``<dispositivo> remete a <alvo>`` triples from the chunker's resolved remissões."""
    out = []
    for c in chunks:
        src = eli_dispositivo(c)
        for r in c.get("remissoes") or []:
            if r.startswith("não resolvida"):
                continue
            alvo = eli_remissao(r, c)
            if not alvo or alvo == src:
                continue
            out.append({
                "subject": src, "subject_type": "dispositivo normativo", "relation": "remete a",
                "object": alvo, "object_type": "dispositivo normativo", "qualifiers": [],
                "tipo_enunciado": "remissão", "remissao_texto": r, "derivada_de": "chunker.remissoes",
                "dispositivo": c["chunk_id"], "dispositivo_origem": "estrutural",
                "source_essay_id": c["doc_id"], "schema_version": SCHEMA_VERSION,
            })
    return out
