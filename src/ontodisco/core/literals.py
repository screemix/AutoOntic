"""Recognize Portuguese literal values (dates, amounts, durations) in entity names.

The extractor treats every triplet object as an entity, so "7 de novembro de
2021", "30 (trinta) dias" or "R$ 1.234,56" become individuals. ``parse_literal``
maps such a name to an XSD-typed lexical form so exporters can emit an
``owl:DatatypeProperty`` value instead. Only whole-string matches count:
"Lei nº 9.427" or "Grupo A" are never literals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

XSD = "http://www.w3.org/2001/XMLSchema#"

_MONTHS = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4, "maio": 5, "junho": 6,
    "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_SPELLED = re.compile(r"\s*\([a-zà-ú\s-]+\)", re.IGNORECASE)  # "30 (trinta)" -> "30"
_NUMBER = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"

_DATE_LONG = re.compile(rf"^(\d{{1,2}})[º°o]?\s+de\s+({_MONTH_RE})\s+de\s+(\d{{4}})$", re.IGNORECASE)
_DATE_SLASH = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_DATE_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_YEAR_MONTH = re.compile(rf"^({_MONTH_RE})\s+de\s+(\d{{4}})$", re.IGNORECASE)
_YEAR = re.compile(r"^(1[89]\d{2}|20\d{2}|2100)$")
_PERCENT = re.compile(rf"^({_NUMBER})\s*(?:%|por\s+cento)$", re.IGNORECASE)
_MONEY = re.compile(rf"^R\$\s*({_NUMBER})(?:\s+(mil|milhões|milhão|bilhões|bilhão))?$", re.IGNORECASE)
_DURATION = re.compile(
    r"^(\d+)\s+(dias?|meses|mês|mes|anos?|horas?|minutos?|segundos?)$", re.IGNORECASE)
_QUANTITY = re.compile(
    rf"^({_NUMBER})\s*(dias\s+úteis|ciclos?(?:\s+de\s+faturamento)?|leituras?|kV|V|kW|MW|kWh|MWh|GWh|Hz|kVA|MVA|A)$",
    re.IGNORECASE)
_PLAIN = re.compile(rf"^({_NUMBER})$")

_DURATION_CODES = {"dia": ("D", False), "mes": ("M", False), "mê": ("M", False), "ano": ("Y", False),
                   "hora": ("H", True), "minuto": ("M", True), "segundo": ("S", True)}
_SCALE = {"mil": 1_000, "milhão": 1_000_000, "milhões": 1_000_000, "bilhão": 10**9, "bilhões": 10**9}


@dataclass(frozen=True)
class TypedLiteral:
    datatype: str  # XSD local name: date, gYear, gYearMonth, decimal, duration
    lexical: str
    unit: str | None = None

    @property
    def iri(self) -> str:
        return XSD + self.datatype


def _decimal(text: str) -> Decimal | None:
    """Portuguese number: '.' groups thousands, ',' is the decimal mark."""
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _fmt(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return text


def _date(year: int, month: int, day: int) -> TypedLiteral | None:
    try:
        return TypedLiteral("date", date(year, month, day).isoformat())
    except ValueError:
        return None


def _duration_code(unit: str) -> tuple[str, bool]:
    unit = unit.lower()
    for stem, code in _DURATION_CODES.items():
        if unit.startswith(stem):
            return code
    raise KeyError(unit)


_VALUE_TYPE = re.compile(
    r"\b(valor|quantidade|n[úu]mero|percentual|porcentagem|ano|data|montante|limite|taxa|[íi]ndice|"
    r"medida|grandeza|prazo|dura[çc][ãa]o|quantia|total|m[ée]dia)\b",
    re.IGNORECASE)
# "número da resolução", "número do módulo", "ano de referência"... name an
# identifier, not a quantity: "414 [número da resolução]" is not a value.
_IDENTIFIER_TYPE = re.compile(
    r"\bn[úu]mero\s+(?:d[aeo]s?|de\s+identifica[çc][ãa]o)\s+(?:resolu|m[óo]dulo|subm[óo]dulo|se[çc][ãa]o|"
    r"artigo|inciso|item|processo|despacho|of[íi]cio|lei|decreto|portaria|nota|contrato|documento|"
    r"identifica|registro|protocolo|s[ée]rie|c[óo]digo|ordem)",
    re.IGNORECASE)


def parse_literal(text: str, object_type: str | None = None) -> TypedLiteral | None:
    """Typed literal for a whole-string Portuguese value, else None.

    A bare number ("1.000", "8") is only a value when ``object_type`` says so
    ("valor", "quantidade", "percentual"...): otherwise it is more likely an
    identifier, such as a resolution or module number."""
    value = " ".join(str(text).split())
    if not value:
        return None
    value = _SPELLED.sub("", value).strip()
    if m := _DATE_LONG.match(value):
        return _date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
    if m := _DATE_SLASH.match(value):
        return _date(int(m[3]), int(m[2]), int(m[1]))
    if m := _DATE_ISO.match(value):
        return _date(int(m[1]), int(m[2]), int(m[3]))
    if m := _YEAR_MONTH.match(value):
        return TypedLiteral("gYearMonth", f"{int(m[2]):04d}-{_MONTHS[m[1].lower()]:02d}")
    if m := _YEAR.match(value):
        return TypedLiteral("gYear", m[1])
    if m := _PERCENT.match(value):
        number = _decimal(m[1])
        return TypedLiteral("decimal", _fmt(number), "%") if number is not None else None
    if m := _MONEY.match(value):
        number = _decimal(m[1])
        if number is None:
            return None
        if m[2]:
            number *= _SCALE[m[2].lower()]
        return TypedLiteral("decimal", _fmt(number), "BRL")
    if m := _DURATION.match(value):
        code, is_time = _duration_code(m[2])
        return TypedLiteral("duration", f"P{'T' if is_time else ''}{int(m[1])}{code}")
    if m := _QUANTITY.match(value):
        number = _decimal(m[1])
        return TypedLiteral("decimal", _fmt(number), " ".join(m[2].split())) if number is not None else None
    if ((m := _PLAIN.match(value)) and object_type and _VALUE_TYPE.search(object_type)
            and not _IDENTIFIER_TYPE.search(object_type)):
        number = _decimal(m[1])
        return TypedLiteral("decimal", _fmt(number)) if number is not None else None
    return None


_BRACKET_TYPE = re.compile(r"^(.*?)\s*\[([^\]]*)\]\s*$")


def parse_entity_literal(label: str, type_label: str | None = None) -> TypedLiteral | None:
    """parse_literal for an entity label that may carry its type in brackets,
    as the dedup stages write them ("0.0578 [índice]"). The bracketed type is
    used when ``type_label`` is not given."""
    text = str(label or "")
    m = _BRACKET_TYPE.match(text)
    if m:
        text = m[1]
        type_label = type_label or m[2]
    return parse_literal(text, type_label)


def is_literal_entity(label: str, type_label: str | None = None) -> bool:
    """True when the entity is really a typed value. Such entities skip entity
    deduplication: there is nothing to resolve, and value-only clusters only
    add noise for the verifier (laudo pt_aneel_rag, críticas 4 e 6)."""
    return parse_entity_literal(label, type_label) is not None
