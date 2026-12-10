"""Normative extraction schema (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2 step 3).

``extraction.mode: normativo`` swaps the extraction prompt for ``prompts/pt/prompt_normativo.txt``
and validates each answer with ``validar_normativo``: the JSON Schema below (structure, the
``tipo_enunciado`` enum) plus a count of qualifier relations outside the closed vocabulary.
An out-of-vocabulary qualifier is kept and flagged (``fora_vocabulario: true``), not rejected:
rejecting it would send the window back through the repair loop for a fact that is otherwise
right, and the canonicalization of qualifier labels is step 5.
"""

from __future__ import annotations

import unicodedata

import jsonschema

SCHEMA_VERSION = 2

TIPOS_ENUNCIADO = ("obrigação", "permissão", "proibição", "definição", "alteração", "revogação", "fato")

QUALIFICADORES = ("modalidade", "destinatário", "prazo", "início do prazo", "condição", "exceção",
                  "vigência início", "vigência fim", "base normativa", "nova redação de")

_STR = {"type": "string", "minLength": 1, "pattern": r"\S"}

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["triplets"],
    "properties": {
        "triplets": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["subject", "subject_type", "relation", "object", "object_type", "tipo_enunciado"],
                "properties": {
                    "subject": _STR, "subject_type": _STR, "relation": _STR, "object": _STR, "object_type": _STR,
                    "tipo_enunciado": {"enum": list(TIPOS_ENUNCIADO)},
                    "dispositivo": {"type": ["string", "null"]},
                    "qualifiers": {
                        "type": "array",
                        "items": {"type": "object", "required": ["relation", "object", "object_type"],
                                  "properties": {"relation": _STR, "object": _STR, "object_type": _STR}},
                    },
                },
            },
        },
    },
}

_VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.strip().lower()) if not unicodedata.combining(c))


_VOCAB = {_fold(q): q for q in QUALIFICADORES}


def validar_normativo(result) -> dict:
    """Raises ValueError (re-asked by the extractor's repair loop) on a schema violation.
    Marks out-of-vocabulary qualifiers in place and normalizes in-vocabulary spelling."""
    errors = sorted(_VALIDATOR.iter_errors(result), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = "/".join(map(str, e.path)) or "<root>"
        raise ValueError(f"schema normativo: {where}: {e.message}")
    for row in result["triplets"]:
        row["schema_version"] = SCHEMA_VERSION
        for q in row.get("qualifiers") or ():
            canon = _VOCAB.get(_fold(q["relation"]))
            if canon:
                q["relation"] = canon
            else:
                q["fora_vocabulario"] = True
    return result


def contar(rows) -> dict:
    """Out-of-vocabulary qualifiers and statement types over extracted rows."""
    quals = [q for r in rows for q in r.get("qualifiers") or ()]
    fora = [q["relation"] for q in quals if q.get("fora_vocabulario")]
    tipos: dict[str, int] = {}
    for r in rows:
        tipos[r.get("tipo_enunciado", "—")] = tipos.get(r.get("tipo_enunciado", "—"), 0) + 1
    rotulos: dict[str, int] = {}
    for f in fora:
        rotulos[f] = rotulos.get(f, 0) + 1
    return {"triplas": len(rows), "qualificadores": len(quals), "fora_vocabulario": len(fora),
            "pct_fora_vocabulario": round(100 * len(fora) / len(quals), 1) if quals else 0.0,
            "tipos_enunciado": tipos, "rotulos_fora": dict(sorted(rotulos.items(), key=lambda x: -x[1])[:20])}
