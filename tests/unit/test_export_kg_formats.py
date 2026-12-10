"""Offline contract of the run → OWL/Cypher exporter."""
import json
import re
import sys
from decimal import Decimal
from unittest.mock import Mock

import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import OWL, RDF, RDFS

from scripts.export import export_kg_formats as export
from src.ontodisco.core import checkpoints, pipeline
from src.ontodisco.hierarchy.constraints import ConstraintStrength, RelationConstraint, induce_constraints
from src.ontodisco.dedup.entity_dedup import CanonicalEntity, EntityDeduplicationResult
from src.ontodisco.hierarchy.hierarchy_induction import HierarchyEdge, HierarchyInductionResult, SynthesizedType, TypeHierarchy
from src.ontodisco.dedup.relation_dedup import CanonicalRelation, RelationDeduplicationResult
from src.ontodisco.dedup.type_dedup import CanonicalType, TypeDeduplicationResult
from src.ontodisco.llm.openai_utils import LLMTripletExtractor

A = Namespace("https://autoontic.local/vocab#")
DIRECTIONS = {"R": {"dirigiu": "forward", "foi dirigido por": "inverted"}}
SOURCE = {"source_essay_id": "d'água;\n\\doc", "source_chunk_id": "doc::0",
          "source_chunk_index": 0, "source_detail": {"páginas": [4, 5]}}
TITLE = 'O "filme"\tde João\r\n\\parte 2'


@pytest.fixture
def schema():
    types = {"P": "pessoa", "F": "filme", "Y": "ano", "D": "Endurante"}
    tv = TypeDeduplicationResult({i: CanonicalType(i, t) for i, t in types.items()},
                                 {t: i for i, t in types.items()})
    rv = RelationDeduplicationResult(
        {"R": CanonicalRelation("R", "dirigiu", surface_forms=["dirigiu", "foi dirigido por"]),
         "Q": CanonicalRelation("Q", "em", surface_forms=["em"])},
        {"dirigiu": "R", "foi dirigido por": "R", "em": "Q"},
    )
    ev = EntityDeduplicationResult(
        {"a/b": CanonicalEntity("a/b", "Ana [pessoa]", type_ids={"P"}),
         "a_b": CanonicalEntity("a_b", TITLE, type_ids={"F"}),
         "Y": CanonicalEntity("Y", "1903", type_ids={"Y"})},
        {"ana [pessoa]": "a/b", "x [filme]": "a_b", "1903 [ano]": "Y"},
    )
    hierarchy = HierarchyInductionResult(
        hierarchy=TypeHierarchy([HierarchyEdge("P", "D", None, 1, 1)], {"D": ["P"]}, {"P": ["D"]}, ["D"]),
        synthesized_types=[SynthesizedType("type_seed0001", "Perdurante", "semente", []),
                           SynthesizedType("type_h0002", "Agente", "inventado", ["P"])],
    )
    constraints = [RelationConstraint("R", "P", "F", 6, 10, .6, ConstraintStrength.HARD),
                   RelationConstraint("R", "Y", "D", 3, 10, .3, ConstraintStrength.SOFT),
                   RelationConstraint("R", "F", "P", 1, 10, .1, ConstraintStrength.HINT)]
    return tv, rv, hierarchy, ev, constraints


@pytest.fixture
def rows():
    return [
        {**SOURCE, "subject": "Ana", "subject_type": "pessoa", "relation": "dirigiu",
         "object": "X", "object_type": "filme",
         "qualifiers": [{"relation": "em", "object": "1903", "object_type": "ano"}]},
        {**SOURCE, "source_chunk_id": "doc::1", "source_chunk_index": 1,
         "subject": "X", "subject_type": "filme", "relation": "FOI DIRIGIDO POR",
         "object": "Ana", "object_type": "pessoa",
         "qualifiers": [{"relation": "em", "object": "1911", "object_type": "ano"}]},
    ]


def parse_ttl(text):
    g = Graph().parse(data=text, format="turtle")
    return g, {k: Namespace(v) for k, v in g.namespaces()}


def test_canonical_fact_and_occurrences_round_trip(schema, rows):
    tv, rv, h, ev, _ = schema
    records = export.resolve_statements([*rows, rows[1]], tv, rv, ev, DIRECTIONS)
    graph, ns = parse_ttl(export.render_turtle(*schema, records))
    ana, film = ns["ent"]["a%2Fb"], ns["ent"]["a_b"]
    assert set(graph.subject_objects(ns["rel"].R)) == {(ana, film)}
    assert graph.value(ana, RDFS.label) == Literal("Ana")
    assert graph.value(film, RDFS.label) == Literal(TITLE)

    occs = list(graph.subjects(RDF.type, A.Occurrence))
    assert len(occs) == 3  # include the verbatim repeat in the same chunk
    for occ in occs:
        assert graph.value(occ, A.subject) == ana and graph.value(occ, A.object) == film
        assert graph.value(occ, A.predicate) == ns["rel"].R
        src = json.loads(graph.value(occ, A.sourceJson))
        idx = src["source_chunk_index"]
        assert src == {**SOURCE, "source_chunk_index": idx, "source_chunk_id": f"doc::{idx}"}
        assert graph.value(occ, A.direction) == Literal(["forward", "inverted"][idx])
        assert graph.value(occ, A.rawSubject) == [ana, film][idx]
        q, = graph.objects(occ, A.qualifier)
        assert graph.value(q, A.rawObject) == Literal(["1903", "1911"][idx])
        assert graph.value(q, A.predicate) == ns["rel"].Q
        assert graph.value(q, A.objectType) == ns["cls"].Y
        assert graph.value(q, A.object) == [ns["ent"].Y, None][idx]
    assert ns["ent"].Y != ns["cls"].Y
    assert not list(graph.triples((None, ns["rel"].Q, None)))

    cypher = export.render_cypher(*schema, records)
    lines = cypher.splitlines()
    assert all(line.endswith(";") for line in lines)
    assert len([line for line in lines if line.startswith("MERGE (n:Occurrence ")]) == 3
    assert len([line for line in lines if line.startswith("MERGE (n:Qualifier ")]) == 3
    fact, = [line for line in lines if "[e:RELATED " in line]
    before_object, after_object = fact.split(", (o:Entity ")
    assert "id: 'a/b'" in before_object and "id: 'a_b'" in after_object
    assert "relation_id: 'R'" in fact
    assert f"name: {export.cypher_string(TITLE)}" in cypher
    for record in records:
        occ = record["occurrence_id"]
        q = occ + "_0"
        assert any(f"id: '{occ}'" in line and f"id: '{q}'" in line and "[:QUALIFIER]" in line for line in lines)
        assert any(q in line and "rawObject: '" + record["qualifiers"][0]["raw"]["object"] + "'" in line
                   for line in lines)
        source_json = json.dumps(record["source"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        assert any(occ in line and f"sourceJson: {export.cypher_string(source_json)}" in line for line in lines)


@pytest.mark.parametrize("directions", [None, {}, {"R": {"foi dirigido por": "invalid"}}])
def test_missing_direction_keeps_only_raw_roles_for_aliases(schema, rows, directions, caplog):
    tv, rv, _, ev, _ = schema
    records = export.resolve_statements(rows, tv, rv, ev, directions)
    assert "Unknown direction" in caplog.text
    active, passive = records
    assert active["direction"] == "forward"  # literally the canonical label
    assert passive["subject_id"] is passive["object_id"] is None
    g, ns = parse_ttl(export.render_turtle(*schema, [passive]))
    occ, = g.subjects(RDF.type, A.Occurrence)
    assert g.value(occ, A.direction) == Literal("unknown")
    assert g.value(occ, A.rawSubject) == ns["ent"].a_b
    assert g.value(occ, A.predicate) == ns["rel"].R
    assert g.value(occ, A.subject) is None and g.value(occ, A.object) is None
    assert not list(g.triples((None, ns["rel"].R, None)))
    assert g.value(occ, A.qualifier) and g.value(occ, A.sourceJson)
    cypher = export.render_cypher(*schema, [passive])
    assert "RELATED" not in cypher and "[:SUBJECT]" not in cypher
    assert "[:RAW_SUBJECT]" in cypher and "direction: 'unknown'" in cypher


def test_joint_signatures_seeds_and_annotations(schema):
    g, ns = parse_ttl(export.render_turtle(*schema, seed_labels={"endurante"}))
    rel, cls = ns["rel"].R, ns["cls"]
    def values(node, *props):
        return tuple(g.value(node, prop).toPython() for prop in props)
    pairs = {(g.value(sig, A.domain), g.value(sig, A.range)):
             values(sig, A.strength, A.support, A.total, A.pcaConfidence)
             for sig in g.objects(rel, A.signature)}
    assert pairs == {(cls.P, cls.F): ("hard", 6, 10, Decimal(".6")),
                     (cls.Y, cls.D): ("soft", 3, 10, Decimal(".3")),
                     (cls.F, cls.P): ("hint", 1, 10, Decimal(".1"))}
    for prop, expected in ((RDFS.domain, {cls.P, cls.Y}), (RDFS.range, {cls.F, cls.D})):
        union, = g.objects(rel, prop)
        assert set(g.items(g.value(union, OWL.unionOf))) == expected
    assert set(g.objects(rel, A.hintDomain)) == {cls.F}
    for term in (A.hintDomain, A.hintRange, A.seed, A.synthesized, A.signature):
        assert (term, RDF.type, OWL.AnnotationProperty) in g
    assert values(cls.D, A.seed, A.synthesized) == (True, False)
    assert values(cls.type_seed0001, A.seed, A.synthesized) == (True, False)
    assert values(cls.type_h0002, A.seed, A.synthesized) == (False, True)
    assert export.synthesized_lines(schema[2]) == ["type_h0002\tAgente\tinventado"]

    cypher = export.render_cypher(*schema, seed_labels={"endurante"})
    assert "label: 'Endurante', seed: true, synthesized: false" in cypher
    for sig in g.objects(rel, A.signature):
        local_id = str(sig).rsplit("/", 1)[1]
        block = [line for line in cypher.splitlines() if local_id in line]
        assert len(block) == 4  # node + relation + exactly one domain and range
        assert any("strength: '" + str(g.value(sig, A.strength)) + "'" in line for line in block)
        for role, prop in (("DOMAIN", A.domain), ("RANGE", A.range)):
            end_id = str(g.value(sig, prop)).rsplit("/", 1)[1]
            assert any(f"[:{role}]" in line and f"id: '{end_id}'" in line for line in block)


SKOS_ALT = Namespace("http://www.w3.org/2004/02/skos/core#").altLabel


def test_language_tags_and_alt_labels(schema, rows):
    tv, rv, _, ev, _ = schema
    ev.items["a/b"].surface_forms = ["Ana [pessoa]", "ana [pessoa]", "Ana Silva [pessoa]"]
    records = export.resolve_statements(rows, tv, rv, ev, DIRECTIONS)
    g, ns = parse_ttl(export.render_turtle(*schema, records, lang="pt"))
    ana, rel = ns["ent"]["a%2Fb"], ns["rel"].R
    assert g.value(ana, RDFS.label) == Literal("Ana", lang="pt")
    assert set(g.objects(ana, SKOS_ALT)) == {Literal("Ana Silva", lang="pt")}
    assert set(g.objects(rel, SKOS_ALT)) == {Literal("foi dirigido por", lang="pt")}
    assert g.value(ns["cls"].P, RDFS.label) == Literal("pessoa", lang="pt")
    assert g.value(ana, RDFS.label) and not list(g.objects(ns["cls"].P, SKOS_ALT))
    plain, _ = parse_ttl(export.render_turtle(*schema, records))
    assert plain.value(ana, RDFS.label) == Literal("Ana")
    assert "altLabels: ['Ana Silva']" in export.render_cypher(*schema, records)
    with pytest.raises(ValueError):
        export.render_turtle(*schema, lang="pt BR")


def test_without_occurrences_keeps_facts_only(schema, rows):
    tv, rv, _, ev, _ = schema
    records = export.resolve_statements(rows, tv, rv, ev, DIRECTIONS)
    g, ns = parse_ttl(export.render_turtle(*schema, records, occurrences=False))
    assert set(g.subject_objects(ns["rel"].R)) == {(ns["ent"]["a%2Fb"], ns["ent"]["a_b"])}
    assert not list(g.subjects(RDF.type, A.Occurrence)) and not list(g.subjects(RDF.type, A.Qualifier))
    assert not list(g.subjects(A.qualifier, None))
    cypher = export.render_cypher(*schema, records, occurrences=False)
    assert "Occurrence" not in cypher and "Qualifier" not in cypher and "RELATED" in cypher


def test_cli_schema_only_and_extra_formats(schema, rows, tmp_path, monkeypatch):
    triplets = tmp_path / "input.jsonl"
    triplets.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    run = tmp_path / "checkpoints" / "run_1"
    _checkpoints(run, schema)
    monkeypatch.setattr(sys, "argv", ["export", "--triplets", str(triplets), "--output-dir", str(tmp_path),
                                      "--run", "1", "--schema-only", "--format", "xml",
                                      "--format", "json-ld", "--format", "nt"])
    export.main()
    g, ns = parse_ttl((run / "ontology.ttl").read_text(encoding="utf-8"))
    assert (ns["cls"].P, RDFS.subClassOf, ns["cls"].D) in g
    assert (ns["rel"].R, RDF.type, OWL.ObjectProperty) in g
    assert not list(g.subjects(RDF.type, OWL.NamedIndividual))
    assert not list(g.subjects(RDF.type, A.Occurrence))
    for suffix, fmt in ((".owl", "xml"), (".jsonld", "json-ld"), (".nt", "nt")):
        other = Graph().parse(run / ("ontology" + suffix), format=fmt)
        assert len(other) == len(g)


def _checkpoints(run, schema):
    for key, value in zip(("type_dedup", "relation_dedup", "hierarchy_induction", "entity_dedup", "constraints"),
                          schema):
        checkpoints.save(run, key, value)


def test_cli_scopes_runs_stably_and_uses_frozen_seed_metadata(schema, rows, tmp_path, monkeypatch, capsys):
    triplets = tmp_path / "input.jsonl"
    triplets.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    merged = Graph()
    outputs = []
    for folder, run_no in (("a", 1), ("b", 1), ("a", 2)):
        output = tmp_path / folder
        run = output / "checkpoints" / f"run_{run_no}"
        _checkpoints(run, schema)
        checkpoints.save(run, "relation_directions", DIRECTIONS)
        (run / "run_metadata.json").write_text(json.dumps({"config": {"hierarchy": {"seed_roots": ["Endurante"]}}}))
        monkeypatch.setattr(sys, "argv", ["export", "--triplets", str(triplets), "--output-dir", str(output),
                                          "--run", str(run_no)])
        export.main()
        ttl = (run / "ontology.ttl").read_text(encoding="utf-8")
        cyf = (run / "graph.cypher").read_text(encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--ttl", str(tmp_path / "alt.ttl"),
                                          "--cypher", str(tmp_path / "alt.cypher")])
        export.main()
        assert ttl == (tmp_path / "alt.ttl").read_text(encoding="utf-8")
        assert cyf == (tmp_path / "alt.cypher").read_text(encoding="utf-8")
        merged.parse(data=ttl, format="turtle")
        keys = set(re.findall(r"run_id: '([^']+)'", cyf))
        assert keys == {export.run_scope(run)}
        assert not any("run_id: " not in line for line in cyf.splitlines())
        outputs.extend(keys)
    assert len(set(outputs)) == 3
    assert len(set(merged.subjects(RDFS.label, Literal("Ana", lang="pt")))) == 3
    assert len(set(merged.subjects(RDF.type, A.Occurrence))) == 6
    assert "Perdurante" not in capsys.readouterr().out


def test_pipeline_saves_directions_and_legacy_resume_is_free(schema, rows, tmp_path, monkeypatch):
    tv, rv, hierarchy, ev, _ = schema
    source = tmp_path / "data.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    config = pipeline.PipelineConfig(input_path=str(source), output_dir=str(tmp_path))
    monkeypatch.setenv(config.llm.api_key_env, "offline-test-only")
    llm = Mock()
    llm.get_usage_snapshot.return_value = {"cost_usd": 0}
    llm.classify_relation_direction.return_value = DIRECTIONS["R"]
    monkeypatch.setattr(pipeline, "LLMTripletExtractor", lambda **kwargs: llm)
    for name, result in [("deduplicate_relations", rv), ("deduplicate_types", tv),
                         ("induce_hierarchy", hierarchy), ("deduplicate_entities", ev)]:
        monkeypatch.setattr(pipeline, name, Mock(return_value=result))
    run = tmp_path / "checkpoints" / "run_1"
    first = pipeline.run_pipeline(config)
    scope = export.run_scope(run)
    assert scope == checkpoints.load(run, "run_uuid")
    moved = tmp_path / "copy" / "checkpoints" / "run_1"
    checkpoints.save(moved, "run_uuid", scope)
    assert export.run_scope(moved) == scope
    assert first.direction_by_relation == checkpoints.load(run, "relation_directions") == DIRECTIONS
    assert first.constraints == checkpoints.load(run, "constraints")
    assert [(c.domain_type_id, c.range_type_id, c.support) for c in first.constraints] == [("P", "F", 2)]
    assert pipeline.run_pipeline(config, resume=True).direction_by_relation == DIRECTIONS
    assert export.run_scope(run) == scope
    (run / "relation_directions.pkl").unlink()
    assert pipeline.run_pipeline(config, resume=True).direction_by_relation is None
    llm.classify_relation_direction.assert_called_once()
    assert not (run / "relation_directions.pkl").exists()
    config.output_dir = str(tmp_path / "independent")
    pipeline.run_pipeline(config)
    assert export.run_scope(tmp_path / "independent" / "checkpoints" / "run_1") != scope


def test_fresh_runs_do_not_share_a_directory_if_the_listing_is_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "run_numbers", lambda root: [])
    first = checkpoints.allocate_run_dir(tmp_path, resume=False)
    second = checkpoints.allocate_run_dir(tmp_path, resume=False)
    assert first.is_dir() and second.is_dir() and first != second


@pytest.mark.parametrize("input_rows", [
    [], [{"relation": None}], [{"subject_type": "?", "object_type": "?", "relation": "dirigiu"}],
])
def test_no_resolved_types_returns_pair_without_calling_classifier(schema, input_rows):
    tv, rv, h, _, _ = schema
    assert induce_constraints(input_rows, tv, rv, h.hierarchy, None) == ([], {})


@pytest.mark.parametrize("reply", ["unparseable", {"labels": None}, {"labels": {"foi dirigido por": "?"}}])
def test_unanswered_direction_neither_inverts_nor_asserts_a_fact(schema, rows, reply):
    tv, rv, h, ev, _ = schema
    classifier = LLMTripletExtractor.__new__(LLMTripletExtractor)
    classifier.prompts = {"relation_direction": "test"}
    classifier.get_completion = Mock(return_value=reply)
    signatures, directions = induce_constraints(rows, tv, rv, h.hierarchy, classifier)
    assert directions == {"R": {"dirigiu": "forward", "foi dirigido por": "unknown"}}
    assert [(s.domain_type_id, s.range_type_id, s.support, s.total) for s in signatures] == [("P", "F", 1, 1)]
    _, unclassified = export.resolve_statements(rows, tv, rv, ev, directions)
    assert unclassified["direction"] == "unknown" and unclassified["subject_id"] is None


# ───────────── §4.2 step 3: Work / Expression ─────────────

@pytest.mark.parametrize("doc, obra, expr", [
    ("PRODIST_M03_r10_2018-12-28", "prodist/mod_3", "prodist/mod_3/rev_10@2018-12-28"),
    ("PRODIST_M03_r11_2021-01-01", "prodist/mod_3", "prodist/mod_3/rev_11@2021-01-01"),
    ("REN_1000_2021-12-07", "ren/2021/1000", "ren/2021/1000@2021-12-07"),
    ("PRORET_S8.1_v2.0_2016-03-28", "proret/sub_8_1", "proret/sub_8_1/v_2_0@2016-03-28"),
    ("REN_1000_2021-12-07@8", "ren/2021/1000", "ren/2021/1000@2021-12-07"),
    ("PRODIST_M03_r04-ret2_2012-09-20", "prodist/mod_3", "prodist/mod_3/rev_4/ret_2@2012-09-20"),
    ("PRORET_S2.1_v1.0-ret1_2012-02-17", "proret/sub_2_1", "proret/sub_2_1/v_1_0/ret_1@2012-02-17"),
])
def test_obra_expressao_grammar(doc, obra, expr):
    assert export.obra_expressao(doc) == (obra, expr)


def test_obra_expressao_outside_grammar_is_none():
    assert export.obra_expressao(SOURCE["source_essay_id"]) is None


def _versioned_rows(rows):
    docs = [("PRODIST_M03_r10_2018-12-28", "revogado"), ("PRODIST_M03_r11_2021-01-01", "vigente")]
    return [{**r, "source_essay_id": d, "source_status_vigencia": st} for r, (d, st) in zip(rows, docs)]


def test_versions_flag_off_is_unchanged(schema, rows):
    tv, rv, h, ev, _ = schema
    records = export.resolve_statements(_versioned_rows(rows), tv, rv, ev, DIRECTIONS)
    assert export.render_turtle(*schema, records) == export.render_turtle(*schema, records, versions=False)
    assert "Expression" not in export.render_turtle(*schema, records)


def test_versions_link_occurrences_to_distinct_expressions_of_one_work(schema, rows):
    tv, rv, h, ev, _ = schema
    records = export.resolve_statements(_versioned_rows(rows), tv, rv, ev, DIRECTIONS)
    graph, ns = parse_ttl(export.render_turtle(*schema, records, versions=True))
    works = set(graph.subjects(RDF.type, A.Work))
    exprs = set(graph.subjects(RDF.type, A.Expression))
    assert len(works) == 1 and len(exprs) == 2
    assert {graph.value(e, A.realizes) for e in exprs} == works
    assert {str(graph.value(e, A.statusVigencia)) for e in exprs} == {"revogado", "vigente"}
    last = {str(graph.value(e, A.documento)): graph.value(e, A.ultimaExpressao).toPython() for e in exprs}
    assert last == {"PRODIST_M03_r10_2018-12-28": False, "PRODIST_M03_r11_2021-01-01": True}
    by_doc = {str(graph.value(e, A.documento)): e for e in exprs}
    assert graph.value(by_doc["PRODIST_M03_r10_2018-12-28"], A.substituidaPor) == by_doc["PRODIST_M03_r11_2021-01-01"]
    assert graph.value(by_doc["PRODIST_M03_r11_2021-01-01"], A.substituidaPor) is None
    for occ in graph.subjects(RDF.type, A.Occurrence):
        assert graph.value(occ, A.expression) in exprs
    # the deduplicated fact stays one fact across both versions; the versions live on its occurrences
    assert len(set(graph.subject_objects(ns["rel"].R))) == 1

    cypher = export.render_cypher(*schema, records, versions=True)
    from tests.integration.test_pt_document_to_graph import _validate_cypher
    for statement in cypher.splitlines():
        _validate_cypher(statement)
    assert sum(line.startswith("MERGE (n:Expression ") for line in cypher.splitlines()) == 2
    assert sum("[:REALIZES]" in line for line in cypher.splitlines()) == 2
    assert sum("[:SUBSTITUIDA_POR]" in line for line in cypher.splitlines()) == 1


def test_pipeline_canonicalization_flags(schema, rows, tmp_path, monkeypatch):
    """§4.2 step 5 wired in run_pipeline: definitions reach deduplicate_relations, the veto log is written,
    and qualifier labels are canonicalized before relation dedup."""
    tv, rv, hierarchy, ev, _ = schema
    source = tmp_path / "data.jsonl"
    rows = [{**r, "qualifiers": [{"relation": "base legal", "object": "Lei", "object_type": "lei"}]} for r in rows]
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    config = pipeline.PipelineConfig(input_path=str(source), output_dir=str(tmp_path))
    config.canonicalization = pipeline.CanonicalizationConfig(definitions=True, veto=True, qualificadores=True)
    config.constraints.enforce = True  # §4.2 step 6 wiring
    config.entity_canonicalization.seed_anchors_path = "configs/seeds/aneel_rag_pt_v2.yaml"
    monkeypatch.setenv(config.llm.api_key_env, "offline-test-only")
    llm = Mock()
    llm.prompts = {"relation_definition": "defina"}
    llm.get_usage_snapshot.return_value = {"cost_usd": 0}
    llm.classify_relation_direction.return_value = DIRECTIONS["R"]
    llm.get_completion.side_effect = lambda s, u: {"definitions": {r["relation"]: "d" for r in json.loads(u)["relations"]}}
    monkeypatch.setattr(pipeline, "LLMTripletExtractor", lambda **kwargs: llm)
    dedup = Mock(return_value=rv)
    monkeypatch.setattr(pipeline, "deduplicate_relations", dedup)
    for name, result in [("deduplicate_types", tv), ("induce_hierarchy", hierarchy), ("deduplicate_entities", ev)]:
        monkeypatch.setattr(pipeline, name, Mock(return_value=result))
    pipeline.run_pipeline(config)
    kwargs = dedup.call_args.kwargs
    assert set(kwargs["definitions"]) >= {"dirigiu", "base normativa"}
    assert all(q["relation"] == "base normativa" for t in kwargs["triplets"] for q in t["qualifiers"])
    run = tmp_path / "checkpoints" / "run_1"
    # "dirigiu" / "foi dirigido por" are inverse forms: kept together, oriented by relation_directions
    assert json.loads((run / "relation_veto.json").read_text(encoding="utf-8")) == {"veto": [], "regencia": []}
    assert json.loads((run / "relation_definitions.json").read_text(encoding="utf-8"))["dirigiu"] == "d"
    validated = [json.loads(x) for x in (run / "triplets_validated.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(validated) == len(rows)
    assert json.loads((run / "constraints_enforce.json").read_text(encoding="utf-8"))["total"] == len(rows)
    assert json.loads((run / "entity_anchors.json").read_text(encoding="utf-8")) == {}
