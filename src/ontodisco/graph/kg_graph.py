"""Canonical knowledge graph from a pipeline run: raw triplets -> (entity, relation, entity).

Resolves raw triplets with the canonical vocabularies of a run (type_dedup /
relation_dedup / entity_dedup checkpoints) and returns a kg-gen-compatible
Graph dict (the {"entities": [...], "edges": [...], "relations": [[s,r,o], ...]}
schema KGGen.export_graph() writes -- see
https://github.com/stair-lab/kg-gen/blob/main/src/kg_gen/models.py).

The resolvers are shared by the MINE CLI (scripts/benchmarks/mine/build_kg_graph.py),
the exporters (scripts/export/) and the webapp Graph page, so a triple resolves the
same way everywhere.

Triplet -> canonical triple resolution mirrors the pattern
constraints.py::_resolve_triplets already uses for type_id/relation_id
lookup, and entity_dedup.py::collect_entity_surface_forms's compound-label
construction for entity_id lookup:
    1. subject_type_id  = type_vocab.surface_to_id[normalize(subject_type)]
    2. object_type_id   = type_vocab.surface_to_id[normalize(object_type)]
    3. relation_id       = relation_vocab.surface_to_id[relation]
    4. compound_subject = "{subject} [{canonical subject_type label}]"
       subject_entity_id = entity_vocab.surface_to_id[compound_subject]
       (object symmetric)
Triplets that fail any of these four lookups are dropped (logged, not
silently ignored) -- e.g. a type/relation left as noise by its dedup step,
or an entity mention skipped by collect_entity_surface_forms because its
type never resolved.

With use_qualifiers=True each triplet's qualifiers (e.g. "point in time: 1903")
are folded into that triplet's own edge label (e.g. "received Nobel Prize
(point in time: 1903)"), so a qualifier fact is retrievable in the same hop as
its base fact -- no new entities, no extra graph-walk cost.
"""

from __future__ import annotations

import logging

from src.ontodisco.dedup.dedup_base import normalize_label
from src.ontodisco.dedup.entity_dedup import _make_compound, _normalize_compound, _parse_compound

logger = logging.getLogger(__name__)


def resolve_type_id(raw_type: str, type_vocab) -> str | None:
    return type_vocab.surface_to_id.get(normalize_label(raw_type)) or type_vocab.surface_to_id.get(raw_type)


def resolve_relation_id(raw_relation: str, relation_vocab) -> str | None:
    return relation_vocab.surface_to_id.get(raw_relation) or relation_vocab.surface_to_id.get(normalize_label(raw_relation))


def entity_label(entity_id: str, entity_vocab) -> str:
    """The entity's canonical label as a GRAPH NODE name -- always the bare
    entity name, never the compound "name [type]" form.

    entity_dedup now strips this at the source, but checkpoints written before
    that fix still carry leaked brackets (measured: 17.3% of canonical labels
    in one MINE run), and a node called "alexander fleming [human]" embeds
    differently from "alexander fleming", which measurably degrades retrieval.
    Stripping here too keeps graph building correct against any checkpoint.
    """
    return _parse_compound(entity_vocab.entities[entity_id].canonical_label)[0]


def resolve_entity_id(raw_name: str, canonical_type_label: str, entity_vocab) -> str | None:
    compound = _make_compound(raw_name, canonical_type_label)
    return entity_vocab.surface_to_id.get(compound) or entity_vocab.surface_to_id.get(_normalize_compound(compound))


def qualifier_enriched_relation(triplet: dict, relation_label: str, *,
                                  relation_vocab=None, type_vocab=None, entity_vocab=None) -> str | None:
    """Fold a triplet's qualifiers directly into an enriched predicate label
    for THIS triplet's own (subject, relation, object) edge -- e.g.
    "received Nobel Prize (point in time: 1903)" -- instead of reifying the
    triplet into a synthetic statement node linked back to subject/object
    via invented has_subject/has_object edges (the previous design here).
    That reification was semantically principled (see the collision note
    below) but a poor fit for how this graph actually gets read: MINE's
    retriever (kg_gen.KGGen.retrieve(), embedding-match seed nodes + a
    fixed-depth graph walk, with no special handling for reified statement
    nodes) essentially never reaches a node whose only path back to a real
    entity is through an invented has_subject/has_object edge -- measured
    on an AutoOntic MINE graph, reification cost ~11% of entities and ~32%
    of triples as pure bookkeeping that rarely surfaced in retrieved
    context. Folding into the relation label keeps qualifier facts
    reachable in the exact same hop as their base fact, at zero extra
    entities or graph-walk cost.

    Folding into the RELATION label (rather than attaching the qualifier
    directly to the object, which is what motivated reification in the
    first place) avoids the same collision: two different statements that
    happen to share a canonical object -- e.g. two different people
    "receiving" the same canonical award in different years -- each get
    their OWN qualifier on their OWN edge, since the enriched predicate
    lives on the (subject, *, object) triple specific to this one triplet
    and never touches a node shared with any other statement.

    Qualifier predicates and values are resolved through the SAME canonical
    vocabularies as the main triple before folding, rather than being
    embedded as raw extraction strings. Without this, "point in time" /
    "time period" / "date" stay three distinct predicates inside the
    enriched label even though relation dedup merged them, and a qualifier
    value stays a raw string even when the identical string is a canonical
    entity elsewhere in the graph (measured on MINE: 27% of distinct
    qualifier objects also occur as a main subject/object). Anything that
    fails to resolve falls back to its raw string rather than being dropped.

    Returns None if the triplet has no (parseable) qualifiers.
    """
    qualifiers = triplet.get("qualifiers") or []
    parts = []
    for qualifier in qualifiers:
        if not isinstance(qualifier, dict):
            continue
        q_relation = str(qualifier.get("relation") or "").strip()
        q_object = str(qualifier.get("object") or "").strip()
        if not (q_relation and q_object):
            continue

        if relation_vocab is not None:
            relation_id = resolve_relation_id(q_relation, relation_vocab)
            if relation_id is not None:
                q_relation = relation_vocab.relations[relation_id].canonical_label

        q_object_type = str(qualifier.get("object_type") or "").strip()
        if type_vocab is not None and entity_vocab is not None and q_object_type:
            type_id = resolve_type_id(q_object_type, type_vocab)
            if type_id is not None:
                entity_id = resolve_entity_id(
                    q_object, type_vocab.types[type_id].canonical_label, entity_vocab,
                )
                if entity_id is not None:
                    q_object = entity_label(entity_id, entity_vocab)

        parts.append(f"{q_relation}: {q_object}")
    if not parts:
        return None
    return f"{relation_label} ({'; '.join(parts)})"


def build_graph(triplets: list[dict], type_vocab, relation_vocab, entity_vocab,
                 use_qualifiers: bool = False) -> tuple[dict, dict]:
    entities: set[str] = set()
    edges: set[str] = set()
    relations: set[tuple[str, str, str]] = set()

    skip_counts = {"subject_type": 0, "object_type": 0, "relation": 0,
                    "subject_entity": 0, "object_entity": 0}
    num_resolved = 0
    num_qualifiers_added = 0
    num_triplets_with_qualifiers = 0

    for triplet in triplets:
        raw_subject = triplet.get("subject", "").strip()
        raw_object = triplet.get("object", "").strip()
        raw_relation = triplet.get("relation", "").strip()
        raw_subject_type = triplet.get("subject_type", "").strip()
        raw_object_type = triplet.get("object_type", "").strip()
        if not (raw_subject and raw_object and raw_relation and raw_subject_type and raw_object_type):
            continue

        subject_type_id = resolve_type_id(raw_subject_type, type_vocab)
        if subject_type_id is None:
            skip_counts["subject_type"] += 1
            continue
        object_type_id = resolve_type_id(raw_object_type, type_vocab)
        if object_type_id is None:
            skip_counts["object_type"] += 1
            continue
        relation_id = resolve_relation_id(raw_relation, relation_vocab)
        if relation_id is None:
            skip_counts["relation"] += 1
            continue

        subject_type_label = type_vocab.types[subject_type_id].canonical_label
        object_type_label = type_vocab.types[object_type_id].canonical_label

        subject_entity_id = resolve_entity_id(raw_subject, subject_type_label, entity_vocab)
        if subject_entity_id is None:
            skip_counts["subject_entity"] += 1
            continue
        object_entity_id = resolve_entity_id(raw_object, object_type_label, entity_vocab)
        if object_entity_id is None:
            skip_counts["object_entity"] += 1
            continue

        subject_label = entity_label(subject_entity_id, entity_vocab)
        object_label = entity_label(object_entity_id, entity_vocab)
        relation_label = relation_vocab.relations[relation_id].canonical_label

        entities.add(subject_label)
        entities.add(object_label)
        edges.add(relation_label)
        relations.add((subject_label, relation_label, object_label))
        num_resolved += 1

        if use_qualifiers:
            enriched_relation = qualifier_enriched_relation(
                triplet, relation_label,
                relation_vocab=relation_vocab, type_vocab=type_vocab, entity_vocab=entity_vocab,
            )
            if enriched_relation is not None:
                edges.add(enriched_relation)
                relations.add((subject_label, enriched_relation, object_label))
                num_qualifiers_added += 1
                num_triplets_with_qualifiers += 1

    logger.info(
        "Resolved %d/%d triplets into %d unique canonical relations over %d entities / %d edge labels",
        num_resolved, len(triplets), len(relations), len(entities), len(edges),
    )
    logger.info("Skip breakdown: %s", skip_counts)
    if use_qualifiers:
        logger.info(
            "Qualifiers: %d enriched-relation edges added from %d triplets (folded into the base edge's own predicate, no new entities)",
            num_qualifiers_added, num_triplets_with_qualifiers,
        )

    graph_dict = {
        "entities": sorted(entities),
        "edges": sorted(edges),
        "relations": sorted(relations),
        "entity_clusters": None,
        "edge_clusters": None,
        "entity_metadata": None,
    }
    stats = {
        "num_input_triplets": len(triplets),
        "num_resolved_triplets": num_resolved,
        "num_entities": len(entities),
        "num_edge_labels": len(edges),
        "num_relation_triples": len(relations),
        "skip_counts": skip_counts,
        "use_qualifiers": use_qualifiers,
        "num_qualifiers_added": num_qualifiers_added,
        "num_triplets_with_qualifiers": num_triplets_with_qualifiers,
    }
    return graph_dict, stats
