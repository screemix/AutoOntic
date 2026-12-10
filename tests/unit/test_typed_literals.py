"""Portuguese typed literals: parsing and the exporter's --typed-literals mode."""

from decimal import Decimal

import pytest
from antlr4 import CommonTokenStream, InputStream
from antlr4.error.ErrorListener import ErrorListener
from antlr4_cypher.CypherLexer import CypherLexer
from antlr4_cypher.CypherParser import CypherParser
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import OWL, RDF, RDFS, XSD

from scripts.export import export_kg_formats as export
from src.ontodisco.dedup.entity_dedup import CanonicalEntity, EntityDeduplicationResult
from src.ontodisco.core.literals import TypedLiteral, parse_literal
from src.ontodisco.dedup.relation_dedup import CanonicalRelation, RelationDeduplicationResult
from src.ontodisco.dedup.type_dedup import CanonicalType, TypeDeduplicationResult


@pytest.mark.parametrize("text,expected", [
    ("7 de novembro de 2021", TypedLiteral("date", "2021-11-07")),
    ("1º de janeiro de 2025", TypedLiteral("date", "2025-01-01")),
    ("26/06/2024", TypedLiteral("date", "2024-06-26")),
    ("2024-06-18", TypedLiteral("date", "2024-06-18")),
    ("dezembro de 2025", TypedLiteral("gYearMonth", "2025-12")),
    ("2021", TypedLiteral("gYear", "2021")),
    ("10%", TypedLiteral("decimal", "10", "%")),
    ("2,5 por cento", TypedLiteral("decimal", "2.5", "%")),
    ("R$ 1.234,56", TypedLiteral("decimal", "1234.56", "BRL")),
    ("R$ 3 milhões", TypedLiteral("decimal", "3000000", "BRL")),
    ("30 (trinta) dias", TypedLiteral("duration", "P30D")),
    ("168 horas", TypedLiteral("duration", "PT168H")),
    ("12 meses", TypedLiteral("duration", "P12M")),
    ("1.008 leituras", TypedLiteral("decimal", "1008", "leituras")),
    ("13,8 kV", TypedLiteral("decimal", "13.8", "kV")),
])
def test_parse(text, expected):
    assert parse_literal(text) == expected


def test_bare_numbers_need_a_value_type():
    assert parse_literal("0,5", "valor limite") == TypedLiteral("decimal", "0.5")
    assert parse_literal("1.008", "quantidade de leituras") == TypedLiteral("decimal", "1008")
    assert parse_literal("1.000", "resolução normativa") is None
    assert parse_literal("8", None) is None


@pytest.mark.parametrize("text", ["Lei nº 9.427", "Grupo A", "ANEEL", "31/02/2024", "art. 2º", "", "Módulo 8"])
def test_not_literals(text):
    assert parse_literal(text) is None


class _Reject(ErrorListener):
    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        pytest.fail(f"Cypher syntax error at {line}:{column}: {msg}")


def _validate_cypher(statement):
    lexer = CypherLexer(InputStream(statement))
    parser = CypherParser(CommonTokenStream(lexer))
    for component in (lexer, parser):
        component.removeErrorListeners()
        component.addErrorListener(_Reject())
    parser.script()


@pytest.fixture
def vocab():
    types = {"D": "distribuidora", "P": "prazo", "V": "valor"}
    tv = TypeDeduplicationResult({i: CanonicalType(i, t) for i, t in types.items()},
                                 {t: i for i, t in types.items()})
    rv = RelationDeduplicationResult(
        {"R": CanonicalRelation("R", "tem prazo de", surface_forms=["tem prazo de"]),
         "S": CanonicalRelation("S", "atende", surface_forms=["atende"])},
        {"tem prazo de": "R", "atende": "S"},
    )
    ev = EntityDeduplicationResult(
        {"d": CanonicalEntity("d", "Distribuidora X", type_ids={"D"}),
         "u": CanonicalEntity("u", "Unidade Y", type_ids={"D"}),
         "p": CanonicalEntity("p", "30 (trinta) dias", type_ids={"P"}),
         "q": CanonicalEntity("q", "12 meses", type_ids={"P"}),
         "n": CanonicalEntity("n", "2021", type_ids={"V"})},
        {},
    )
    statements = [
        {"relation_id": "R", "subject_id": "d", "object_id": "p"},
        {"relation_id": "R", "subject_id": "d", "object_id": "q"},
        {"relation_id": "R", "subject_id": "d", "object_id": "p"},  # duplicate value
        {"relation_id": "S", "subject_id": "d", "object_id": "u"},
        {"relation_id": "S", "subject_id": "n", "object_id": "u"},  # "2021" acts as a subject: stays an entity
    ]
    return tv, rv, None, ev, [], statements


def test_default_export_is_unchanged(vocab):
    ttl = export.render_turtle(*vocab)
    assert "owl:DatatypeProperty" not in ttl
    assert "ent:p a owl:NamedIndividual" in ttl


def test_typed_literals_turtle(vocab):
    g = Graph().parse(data=export.render_turtle(*vocab, typed_literals=True), format="turtle")
    base = "https://autoontic.local/runs/standalone/"
    ENT, DREL, REL = (Namespace(base + k + "/") for k in ("Entity", "DataRelation", "Relation"))
    assert (DREL.R, RDF.type, OWL.DatatypeProperty) in g
    assert (DREL.R, RDFS.range, XSD.duration) in g
    assert set(g.objects(ENT.d, DREL.R)) == {Literal("P30D", datatype=XSD.duration),
                                             Literal("P12M", datatype=XSD.duration)}
    assert (ENT.p, RDF.type, OWL.NamedIndividual) not in g
    assert (ENT.n, RDF.type, OWL.NamedIndividual) in g  # used as subject
    assert (ENT.d, REL.S, ENT.u) in g


def test_typed_literals_cypher(vocab):
    cypher = export.render_cypher(*vocab, typed_literals=True)
    assert "SET s.`val:tem prazo de` = [duration('P30D'), duration('P12M')];" in cypher
    assert "MERGE (n:Entity {run_id: 'standalone', id: 'p'})" not in cypher
    assert "MERGE (n:Entity {run_id: 'standalone', id: 'd'})" in cypher
    for statement in cypher.splitlines():
        _validate_cypher(statement)


def test_mixed_value_types_fall_back_to_strings():
    values = [TypedLiteral("decimal", "10", "%"), TypedLiteral("date", "2024-01-01")]
    assert export._cypher_values(values) == "['10', '2024-01-01']"
    assert export._cypher_values(values[:1]) == "[10]"
    assert Decimal(parse_literal("1.008", "valor").lexical) == 1008


def test_schema_only_export_keeps_value_named_entities(vocab):
    tv, rv, h, ev, constraints, _ = vocab
    ttl = export.render_turtle(tv, rv, h, ev, constraints, None, typed_literals=True)
    assert "ent:p a owl:NamedIndividual" in ttl and "owl:DatatypeProperty" not in ttl


def test_identifier_numbers_stay_entities(vocab):
    tv, rv, h, ev, constraints, statements = vocab
    ev.items["m"] = CanonicalEntity("m", "1.000", type_ids={"D"})  # typed "distribuidora", not a value
    statements = statements + [{"relation_id": "S", "subject_id": "d", "object_id": "m"}]
    ttl = export.render_turtle(tv, rv, h, ev, constraints, statements, typed_literals=True)
    assert "ent:m a owl:NamedIndividual" in ttl


def test_number_typed_as_an_identifier_is_not_a_value():
    from src.ontodisco.core.literals import is_literal_entity
    assert not is_literal_entity("414", "número da resolução")
    assert not is_literal_entity("8", "número do módulo")
    assert is_literal_entity("12", "número de unidades consumidoras")
