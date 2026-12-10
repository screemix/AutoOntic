"""Portuguese adaptation: prompts, chunking, DOLCE seed, thresholds, export, gold score."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.ontodisco.hierarchy.constraints import ConstraintStrength, RelationConstraint
from src.ontodisco.dedup.entity_dedup import CanonicalEntity, EntityDeduplicationResult
from src.ontodisco.hierarchy.hierarchy_induction import (
    HierarchyEdge,
    HierarchyInductionResult,
    SynthesizedType,
    TypeHierarchy,
)
from src.ontodisco.core.pipeline import load_config, load_seed_roots
from src.ontodisco.dedup.relation_dedup import CanonicalRelation, RelationDeduplicationResult
from src.ontodisco.core.text_chunk import chunk_text
from src.ontodisco.dedup.type_dedup import CanonicalType, TypeDeduplicationResult
from src.ontodisco.llm.openai_utils import (
    DEFAULT_SYSTEM_PROMPT_PATHS,
    PROMPT_FOLDER,
    resolve_system_prompt_paths_for_language,
)
from scripts.export.export_kg_formats import render_cypher, render_turtle
from scripts.eval.score_gold import score_gold

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_PROMPT_TOKENS = {
    "triplet_extraction": '"subject"',
    "triplet_extraction_context": '"Context"',
    "triplet_extraction_dispositivo": '"dispositivo"',
    "triplet_extraction_remissoes": "Remissões de",
    "triplet_extraction_normativo": '"tipo_enunciado"',
    "relation_definition": '"definitions"',
    "cluster_entity_types": '"merge"',
    "cluster_entity_names": '"canonical_label"',
    "cluster_relations": '"split"',
    "hierarchy_parent_check": '"same_concept"',
    "hierarchy_child_check": '"children"',
    "hierarchy_regroup": '"definition"',
    "relation_direction": '"forward"',
    "triple_match": '"inverse"',
    "type_compare": '"more_general"',
    "link_entity_type": '"type"',
    "link_relation": '"relation"',
    "gold_triple_groundedness": '"grounded"',
    "extraction_groundedness": '"results"',
    "question_entity_extractor": "JSON",
    "question_entity_ranker": '"entity_type"',
    "qa": "None",
}


def test_pt_prompts_resolve_without_english_fallback(caplog):
    with caplog.at_level(logging.WARNING):
        paths = resolve_system_prompt_paths_for_language("pt")

    assert set(paths) == set(DEFAULT_SYSTEM_PROMPT_PATHS)
    for key, relative in paths.items():
        assert relative.startswith("pt/"), key
        text = (PROMPT_FOLDER / relative).read_text(encoding="utf-8")
        assert text.strip(), key
        assert REQUIRED_PROMPT_TOKENS[key] in text, key
    assert "falling back" not in caplog.text.lower()


def test_chunk_short_text_and_disabled_limit_stay_whole():
    assert chunk_text("olá", 100, 10) == ["olá"]
    long_text = "a" * 50
    assert chunk_text(long_text, 0, 10) == [long_text]
    assert chunk_text(long_text, -1, 10) == [long_text]


def test_overlap_never_expands_a_full_pt_window():
    text = "a" * 400 + "\n\n" + "b" * 6000
    windows = chunk_text(text, 6000, 400)
    assert len(windows) > 1
    assert max(map(len, windows)) <= 6000
    assert chunk_text("ABCDEFGH", 4, 2) == ["ABCD", "CDEF", "EFGH"]


def test_pt_config_loads_mcontriever_and_portuguese_dolce_seed():
    config = load_config(ROOT / "configs" / "pt_aneel" / "pt.yaml")
    assert config.language == "pt"
    assert config.embedding.contriever_model == "facebook/mcontriever"
    assert config.llm.model == "gpt-4o-mini"
    assert config.extraction.max_chars == 6000
    assert config.extraction.overlap_chars == 400
    assert config.relation_canonicalization.similarity_threshold == 0.90
    assert config.type_canonicalization.hac_threshold == 0.80
    assert config.entity_canonicalization.similarity_threshold == 0.63

    seed = load_seed_roots(ROOT / config.hierarchy.seed_roots_path)
    labels = [node["label"] for node in seed]
    assert labels == ["Endurante", "Perdurante", "Qualidade", "Abstrato"]
    assert seed[0]["children"][0]["label"] == "Endurante físico"
    assert seed[0]["description"]


def _children(node):
    if isinstance(node, dict):
        return node.get("children") or []
    return []


def _same_shape(english, portuguese):
    english_children = _children(english)
    portuguese_children = _children(portuguese)
    assert len(english_children) == len(portuguese_children)
    for left, right in zip(english_children, portuguese_children):
        _same_shape(left, right)


def _labels(nodes):
    found = []
    for node in nodes:
        if isinstance(node, dict):
            found.append(node["label"])
            found.extend(_labels(node.get("children") or []))
        else:
            found.append(node)
    return found


def test_portuguese_dolce_seed_matches_english_shape_and_renames_misleading_labels():
    english = load_seed_roots(ROOT / "configs" / "seeds" / "dolce.yaml")
    portuguese = load_seed_roots(ROOT / "configs" / "seeds" / "dolce_pt.yaml")
    assert len(english) == len(portuguese)
    for left, right in zip(english, portuguese):
        _same_shape(left, right)

    labels = _labels(portuguese)
    assert "Aspecto dependente" in labels
    assert "Evento instantâneo" in labels
    assert "Característica" not in labels
    assert "Consecução" not in labels


def _export_inputs():
    type_vocab = TypeDeduplicationResult(
        items={
            "type_lib": CanonicalType(item_id="type_lib", canonical_label="biblioteca"),
            "type_city": CanonicalType(item_id="type_city", canonical_label="cidade"),
            "type_town": CanonicalType(item_id="type_town", canonical_label="vila"),
        },
        surface_to_id={},
    )
    relation_vocab = RelationDeduplicationResult(
        items={"rel_in": CanonicalRelation(item_id="rel_in", canonical_label="localizado em")},
        surface_to_id={},
    )
    hierarchy = TypeHierarchy(
        edges=[
            HierarchyEdge("type_town", "type_city", None, 0.9, 0.9, is_direct=True),
            HierarchyEdge("type_town", "type_place", None, None, 0.5, is_direct=False),
        ],
        children={"type_city": ["type_town"]},
        parents={"type_town": ["type_city"]},
        roots=["type_lib", "type_city"],
    )
    hierarchy_result = HierarchyInductionResult(
        hierarchy=hierarchy,
        synthesized_types=[SynthesizedType("type_place", "lugar", "um lugar", ["type_city"])],
    )
    entity_vocab = EntityDeduplicationResult(
        items={
            "ent_lib": CanonicalEntity(
                item_id="ent_lib",
                canonical_label="Biblioteca Municipal",
                primary_type_id="type_lib",
                type_ids={"type_lib"},
            ),
            "ent_city": CanonicalEntity(
                item_id="ent_city",
                canonical_label="Riverton",
                primary_type_id="type_city",
                type_ids={"type_city"},
            ),
        },
        surface_to_id={},
    )
    constraints = [
        RelationConstraint("rel_in", "type_lib", "type_city", 8, 10, 0.8, ConstraintStrength.HARD),
        RelationConstraint("rel_in", "type_town", "type_city", 2, 10, 0.5, ConstraintStrength.SOFT),
        RelationConstraint("rel_in", "type_place", "type_city", 1, 10, 0.2, ConstraintStrength.HINT),
    ]
    statements = [{"subject_id": "ent_lib", "relation_id": "rel_in", "object_id": "ent_city"}]
    return type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements


def test_turtle_unions_asserted_domains_and_keeps_hints_as_annotations():
    type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements = _export_inputs()
    ttl = render_turtle(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements)

    assert "owl:unionOf ( cls:type_lib cls:type_town )" in ttl
    assert "rdfs:domain cls:type_place" not in ttl
    assert "autoontic:hintDomain cls:type_place" in ttl
    assert "cls:type_town rdfs:subClassOf cls:type_city ." in ttl
    assert "cls:type_town rdfs:subClassOf cls:type_place" not in ttl
    assert 'rdfs:label "lugar"' in ttl
    assert "autoontic:synthesized true" in ttl
    assert "ent:ent_lib rel:rel_in ent:ent_city ." in ttl

    cypher = render_cypher(
        type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements,
    )
    assert "SUBCLASS_OF" in cypher
    assert "INSTANCE_OF" in cypher
    assert "RELATED" in cypher
    assert "strength: 'hint'" in cypher
    assert "[:DOMAIN" in cypher
    assert "[:RANGE" in cypher


def test_gold_score_compares_only_endpoints_of_matched_facts():
    gold = json.loads((ROOT / "tests" / "fixtures" / "pt_gold.json").read_text(encoding="utf-8"))
    predictions = [
        {
            "source_essay_id": "curie",
            "subject": "marie curie",
            "relation": "Data de Nascimento",
            "object": "7 de novembro de 1867",
            "subject_type": "pessoa",
            "object_type": "data",
        },
        {
            "source_essay_id": "curie",
            "subject": "Marie Curie",
            "relation": "local de nascimento",
            "object": "Varsóvia",
            "subject_type": "pessoa",
            "object_type": "cidade",
        },
        {
            "source_essay_id": "premio",
            "subject": "Marie Curie",
            "relation": "ganhou",
            "object": "Prêmio Nobel de Física",
            "subject_type": "cientista",
            "object_type": "prêmio",
        },
    ]
    report = score_gold(gold, predictions)
    assert report["n_gold"] == 4
    assert report["n_matched_gold"] == 2
    assert report["recall"] == 0.5
    assert report["precision"] == 2 / 3
    assert report["n_compared_type_labels"] == 4
    assert report["type_label_mismatch_rate"] == 0
