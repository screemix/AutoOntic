"""Entity-graph helpers for the Streamlit Graph page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import networkx as nx

from src.ontodisco.graph.kg_graph import entity_label, resolve_entity_id, resolve_relation_id, resolve_type_id
from src.ontodisco.hierarchy.hierarchy_induction import ancestor_path


@dataclass
class GraphIndex:
    graph: nx.MultiDiGraph
    num_resolved: int = 0
    num_triplets_seen: int = 0


def build_graph(type_vocab, relation_vocab, entity_vocab, triplets_path: str,
                triplets: list[dict] | None = None) -> GraphIndex:
    """Resolve triplets into an id-keyed MultiDiGraph for interactive browsing."""
    from src.ontodisco.core.pipeline import load_triplets

    if triplets is None:
        triplets = load_triplets(triplets_path)

    g = nx.MultiDiGraph()
    # Pre-register every canonical entity so orphans still appear if selected.
    for entity_id, entity in entity_vocab.items.items():
        type_id = entity.primary_type_id or (next(iter(entity.type_ids), None) if entity.type_ids else None)
        type_label = ""
        if type_id and type_id in type_vocab.items:
            type_label = type_vocab.items[type_id].canonical_label
        g.add_node(
            entity_id,
            label=entity_label(entity_id, entity_vocab),
            type_id=type_id,
            type_label=type_label,
        )

    resolved = 0
    for triplet in triplets:
        raw_subject = str(triplet.get("subject") or "").strip()
        raw_object = str(triplet.get("object") or "").strip()
        raw_relation = str(triplet.get("relation") or "").strip()
        raw_subject_type = str(triplet.get("subject_type") or "").strip()
        raw_object_type = str(triplet.get("object_type") or "").strip()
        if not (raw_subject and raw_object and raw_relation and raw_subject_type and raw_object_type):
            continue

        subject_type_id = resolve_type_id(raw_subject_type, type_vocab)
        object_type_id = resolve_type_id(raw_object_type, type_vocab)
        relation_id = resolve_relation_id(raw_relation, relation_vocab)
        if not (subject_type_id and object_type_id and relation_id):
            continue

        subject_label = type_vocab.types[subject_type_id].canonical_label
        object_label = type_vocab.types[object_type_id].canonical_label
        subject_id = resolve_entity_id(raw_subject, subject_label, entity_vocab)
        object_id = resolve_entity_id(raw_object, object_label, entity_vocab)
        if not (subject_id and object_id):
            continue

        for node_id, type_id, type_label in (
            (subject_id, subject_type_id, subject_label),
            (object_id, object_type_id, object_label),
        ):
            if node_id not in g:
                g.add_node(node_id, label=entity_label(node_id, entity_vocab),
                           type_id=type_id, type_label=type_label)
            else:
                g.nodes[node_id].setdefault("type_id", type_id)
                g.nodes[node_id].setdefault("type_label", type_label)

        g.add_edge(
            subject_id, object_id,
            label=relation_vocab.relations[relation_id].canonical_label,
            relation_id=relation_id,
        )
        resolved += 1

    return GraphIndex(graph=g, num_resolved=resolved, num_triplets_seen=len(triplets))


def color_group_for(type_id: Optional[str], hierarchy, selected_type_ids: set[str]) -> Optional[str]:
    """Nearest selected ancestor (including self), or None if none selected."""
    if not type_id:
        return None
    for ancestor in ancestor_path(type_id, hierarchy):
        if ancestor in selected_type_ids:
            return ancestor
    return None


def type_selection_subgraph(index: GraphIndex, included_type_ids: set[str],
                            max_nodes: int = 150) -> tuple[nx.MultiDiGraph, bool]:
    """Core entities of the selected types, then 1-hop neighbors, capped."""
    g = index.graph
    core = [n for n, d in g.nodes(data=True) if d.get("type_id") in included_type_ids]
    if not core:
        return g.subgraph([]).copy(), False

    neighbors: list[str] = []
    seen = set(core)
    for node in core:
        for other in set(g.predecessors(node)) | set(g.successors(node)):
            if other not in seen:
                seen.add(other)
                neighbors.append(other)

    keep = list(core)
    truncated = False
    if len(keep) > max_nodes:
        keep = keep[:max_nodes]
        truncated = True
    else:
        room = max_nodes - len(keep)
        if len(neighbors) > room:
            truncated = True
        keep.extend(neighbors[:room])

    return g.subgraph(keep).copy(), truncated
