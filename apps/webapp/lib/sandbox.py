"""Pure hierarchy edit / impact helpers for the Ontology Lab."""

from __future__ import annotations

import copy
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Optional
from uuid import uuid4

import numpy as np

from src.ontodisco.hierarchy.constraints import (
    ConstraintConfig,
    RelationConstraint,
    _assign_strength,
    _resolve_triplets,
    _signatures_for_relation,
    ceiling_ancestors,
    seed_ceiling_type_ids,
)
from src.ontodisco.dedup.entity_dedup import (
    CanonicalEntity,
    _make_compound,
    _normalize_compound,
    _parse_compound,
    _parent_key,
    _run_partition_merge_rounds,
)
from src.ontodisco.hierarchy.hierarchy_induction import (
    HierarchyEdge,
    HierarchyInductionResult,
    TypeHierarchy,
    ancestor_path,
)
from src.ontodisco.core import checkpoints
from src.ontodisco.dedup.dedup_base import normalize_label

logger = logging.getLogger(__name__)


@dataclass
class DemoOutcome:
    ok: bool
    hierarchy: TypeHierarchy
    reason: str = ""
    deleted_ids: set[str] | None = None


def _rebuild(edges: list[HierarchyEdge], preferred_roots: list[str] | None = None) -> TypeHierarchy:
    children: dict[str, list[str]] = defaultdict(list)
    parents: dict[str, list[str]] = defaultdict(list)
    nodes: set[str] = set()
    for edge in edges:
        nodes.update((edge.child_type_id, edge.parent_type_id))
        if edge.child_type_id not in children[edge.parent_type_id]:
            children[edge.parent_type_id].append(edge.child_type_id)
        if edge.parent_type_id not in parents[edge.child_type_id]:
            parents[edge.child_type_id].append(edge.parent_type_id)
    child_ids = {e.child_type_id for e in edges}
    roots = [n for n in (preferred_roots or sorted(nodes)) if n in nodes and n not in child_ids]
    # Keep any preferred root that survived even if it gained no edges.
    for root in preferred_roots or ():
        if root in nodes and root not in roots and root not in child_ids:
            roots.append(root)
    return TypeHierarchy(edges=list(edges), children=dict(children), parents=dict(parents), roots=roots)


def subtree_ids(hierarchy: TypeHierarchy, root_id: str) -> set[str]:
    found = {root_id}
    stack = [root_id]
    while stack:
        current = stack.pop()
        for child in hierarchy.children.get(current, ()):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def demo_reparent(hierarchy: TypeHierarchy, child_id: str, new_parent_id: str) -> DemoOutcome:
    if child_id == new_parent_id:
        return DemoOutcome(False, hierarchy, "cannot reparent a node under itself")
    if new_parent_id in subtree_ids(hierarchy, child_id):
        return DemoOutcome(False, hierarchy, "reparent would create a cycle")
    if hierarchy.parents.get(child_id) == [new_parent_id]:
        return DemoOutcome(False, hierarchy, "noop: already the parent")

    known = set(hierarchy.roots) | set(hierarchy.parents) | set(hierarchy.children)
    for edge in hierarchy.edges:
        known.update((edge.child_type_id, edge.parent_type_id))
    if child_id not in known:
        # Allow moving a known root that has no edges yet.
        if child_id not in hierarchy.roots:
            return DemoOutcome(False, hierarchy, f"unknown node {child_id!r}")
    if new_parent_id not in known and new_parent_id not in hierarchy.roots:
        # Destination may also be a root without edges.
        pass

    edges = [e for e in hierarchy.edges if e.child_type_id != child_id]
    edges.append(HierarchyEdge(
        child_type_id=child_id, parent_type_id=new_parent_id,
        relation_signature_score=None, llm_score=1.0, ensemble_score=1.0,
    ))
    preferred_roots = [r for r in hierarchy.roots if r != child_id]
    if new_parent_id not in preferred_roots and new_parent_id not in {e.child_type_id for e in edges}:
        preferred_roots.append(new_parent_id)
    # Preserve unrelated roots that are not in the edge set.
    for root in hierarchy.roots:
        if root not in preferred_roots and root != child_id:
            preferred_roots.append(root)
    # Ensure every former node remains addressable via roots if orphaned.
    all_nodes = known | {child_id, new_parent_id}
    new_h = _rebuild(edges, preferred_roots)
    for node in all_nodes:
        if node not in new_h.parents and node not in new_h.roots and node not in {e.child_type_id for e in edges}:
            new_h.roots.append(node)
    return DemoOutcome(True, new_h)


def demo_delete_subtree(hierarchy: TypeHierarchy, node_id: str) -> DemoOutcome:
    known = set(hierarchy.roots) | set(hierarchy.parents) | set(hierarchy.children)
    for edge in hierarchy.edges:
        known.update((edge.child_type_id, edge.parent_type_id))
    if node_id not in known:
        return DemoOutcome(False, hierarchy, f"unknown node {node_id!r}")

    deleted = subtree_ids(hierarchy, node_id)
    edges = [
        e for e in hierarchy.edges
        if e.child_type_id not in deleted and e.parent_type_id not in deleted
    ]
    preferred_roots = [r for r in hierarchy.roots if r not in deleted]
    new_h = _rebuild(edges, preferred_roots)
    survivors = (known - deleted)
    for node in survivors:
        if node not in new_h.parents and node not in new_h.roots:
            new_h.roots.append(node)
    return DemoOutcome(True, new_h, deleted_ids=deleted)


def affected_type_ids(old_hierarchy: TypeHierarchy, new_hierarchy: TypeHierarchy,
                      moved_id: str) -> set[str]:
    """Moved node, its ancestors, and siblings under the new parent (incl. pre-existing)."""
    affected = set(subtree_ids(new_hierarchy, moved_id))
    affected.update(ancestor_path(moved_id, new_hierarchy))
    parents = new_hierarchy.parents.get(moved_id) or []
    for parent in parents:
        affected.add(parent)
        affected.update(new_hierarchy.children.get(parent, ()))
    # Also keep previous siblings/ancestors so diffs see what changed.
    affected.update(ancestor_path(moved_id, old_hierarchy))
    for parent in old_hierarchy.parents.get(moved_id) or ():
        affected.update(old_hierarchy.children.get(parent, ()))
    return affected


def _bare_name(entity: CanonicalEntity) -> str:
    return normalize_label(_parse_compound(entity.canonical_label)[0])


def _partition_entities(hierarchy: TypeHierarchy, entity_vocab) -> dict[tuple, list[str]]:
    groups: dict[tuple, list[str]] = defaultdict(list)
    for entity_id, entity in entity_vocab.items.items():
        keys = {_parent_key(tid, hierarchy) for tid in (entity.type_ids or set())}
        if not keys:
            keys = {("self", "")}
        for key in keys:
            groups[key].append(entity_id)
    return groups


def diff_merge_candidates(old_hierarchy, new_hierarchy, entity_vocab, affected_ids,
                          embedder=None, similarity_threshold: float = 0.75) -> list[dict]:
    """Pairs that newly share a hierarchy partition after the edit."""
    old_groups = _partition_entities(old_hierarchy, entity_vocab)
    new_groups = _partition_entities(new_hierarchy, entity_vocab)
    old_pairs = set()
    for members in old_groups.values():
        for a, b in combinations(sorted(members), 2):
            old_pairs.add((a, b))

    vectors = None
    entity_ids = list(entity_vocab.items)
    if embedder is not None and entity_ids:
        texts = [_bare_name(entity_vocab.items[eid]) for eid in entity_ids]
        vectors = {eid: vec for eid, vec in zip(entity_ids, embedder.embed(texts))}

    candidates = []
    seen = set()
    for key, members in new_groups.items():
        # Only partitions that touch an affected type.
        if key[0] == "parent" and key[1] not in affected_ids:
            # Still allow if any member's type is affected.
            if not any((entity_vocab.items[m].type_ids or set()) & set(affected_ids) for m in members):
                continue
        elif key[0] == "self" and key[1] not in affected_ids and key[1]:
            if key[1] not in affected_ids:
                continue
        for a, b in combinations(sorted(members), 2):
            pair = (a, b)
            if pair in old_pairs or pair in seen:
                continue
            entity_a = entity_vocab.items[a]
            entity_b = entity_vocab.items[b]
            if not ((entity_a.type_ids | entity_b.type_ids) & set(affected_ids)):
                continue
            if _bare_name(entity_a) != _bare_name(entity_b):
                if vectors is None:
                    continue
                va, vb = vectors[a], vectors[b]
                sim = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))
                if sim < similarity_threshold:
                    continue
            else:
                sim = 1.0 if vectors is None else float(
                    np.dot(vectors[a], vectors[b]) /
                    (np.linalg.norm(vectors[a]) * np.linalg.norm(vectors[b]) + 1e-12)
                )
            seen.add(pair)
            candidates.append({
                "entity_a_id": a, "entity_b_id": b,
                "entity_a": entity_a.canonical_label, "entity_b": entity_b.canonical_label,
                "similarity": round(sim, 4),
                "new_partition_key": key,
            })
    return candidates


def _constraints_for_hierarchy(triplets, type_vocab, relation_vocab, hierarchy,
                               config: ConstraintConfig, relation_ids: set[str],
                               ceiling_type_ids: set[str] | None = None) -> list[RelationConstraint]:
    resolved = [rt for rt in _resolve_triplets(triplets, type_vocab, relation_vocab)
                if rt.relation_id in relation_ids]
    by_relation: dict[str, list] = defaultdict(list)
    for rt in resolved:
        by_relation[rt.relation_id].append(rt)

    out: list[RelationConstraint] = []
    descendant_memo: dict[str, int] = {}
    path_memo: dict[str, list[str]] = {}
    above_ceiling = ceiling_ancestors(ceiling_type_ids, hierarchy, config)
    for relation_id, rows in by_relation.items():
        total = len(rows)
        joint = _signatures_for_relation(rows, hierarchy, config, descendant_memo, path_memo,
                                         above_ceiling)
        for (domain, range_), support in joint.items():
            confidence = support / total
            strength = _assign_strength(confidence, config, support=support)
            if strength is None:
                continue
            out.append(RelationConstraint(
                relation_id=relation_id, domain_type_id=domain, range_type_id=range_,
                support=support, total=total, pca_confidence=confidence, strength=strength,
            ))
    return out


def diff_affected_constraints(old_hierarchy, new_hierarchy, old_constraints, triplets,
                              type_vocab, relation_vocab, config, affected_ids,
                              synthesized_labels: dict[str, str] | None = None,
                              seed_roots: list | None = None) -> list[dict]:
    labels = {tid: ct.canonical_label for tid, ct in type_vocab.items.items()}
    if synthesized_labels:
        labels.update(synthesized_labels)

    def label_of(tid: str) -> str:
        return labels.get(tid, tid)

    affected_relations = {
        c.relation_id for c in old_constraints
        if c.domain_type_id in affected_ids or c.range_type_id in affected_ids
    }
    if not affected_relations:
        return []

    ceiling_ids = (seed_ceiling_type_ids(seed_roots, labels)
                   if config.signature_ceiling == "seed_roots" else None)
    new_constraints = _constraints_for_hierarchy(
        triplets, type_vocab, relation_vocab, new_hierarchy, config, affected_relations,
        ceiling_type_ids=ceiling_ids,
    )
    old_by_rel = defaultdict(list)
    for c in old_constraints:
        if c.relation_id in affected_relations:
            old_by_rel[c.relation_id].append(c)
    new_by_rel = defaultdict(list)
    for c in new_constraints:
        new_by_rel[c.relation_id].append(c)

    rows = []
    for relation_id in sorted(affected_relations):
        relation = relation_vocab.items.get(relation_id)
        relation_label = relation.canonical_label if relation else relation_id
        old_sigs = {(c.domain_type_id, c.range_type_id): c for c in old_by_rel.get(relation_id, ())}
        new_sigs = {(c.domain_type_id, c.range_type_id): c for c in new_by_rel.get(relation_id, ())}
        for key in sorted(set(old_sigs) | set(new_sigs)):
            old_c, new_c = old_sigs.get(key), new_sigs.get(key)
            domain_id = (new_c or old_c).domain_type_id
            range_id = (new_c or old_c).range_type_id
            status = "unchanged"
            if old_c is None:
                status = "new"
            elif new_c is None:
                status = "removed"
            elif (old_c.strength, old_c.pca_confidence, old_c.support) != (
                new_c.strength, new_c.pca_confidence, new_c.support
            ):
                status = "changed"
            rows.append({
                "relation": relation_label,
                "domain": label_of(domain_id),
                "range": label_of(range_id),
                "status": status,
                "old_strength": None if old_c is None else old_c.strength.value,
                "new_strength": None if new_c is None else new_c.strength.value,
                "old_confidence": None if old_c is None else round(old_c.pca_confidence, 3),
                "new_confidence": None if new_c is None else round(new_c.pca_confidence, 3),
            })
    return rows


def _nearest_surviving_ancestor(type_id: str, hierarchy: TypeHierarchy,
                                deleted_ids: set[str]) -> Optional[str]:
    for ancestor in ancestor_path(type_id, hierarchy)[1:]:
        if ancestor not in deleted_ids:
            return ancestor
    return None


def diff_delete_impact(old_hierarchy, new_hierarchy, entity_vocab, constraints,
                       deleted_ids: set[str]) -> dict:
    reassigned, narrowed = [], []
    for entity_id, entity in entity_vocab.items.items():
        lost = sorted(entity.type_ids & deleted_ids)
        if not lost:
            continue
        remaining = entity.type_ids - deleted_ids
        row = {
            "entity_id": entity_id,
            "entity": entity.canonical_label,
            "lost_types": lost,
            "remaining_types": sorted(remaining),
        }
        if not remaining:
            # Prefer the nearest surviving ancestor of each lost type; first wins.
            target = None
            for tid in lost:
                target = _nearest_surviving_ancestor(tid, old_hierarchy, deleted_ids)
                if target is not None:
                    break
            row["reassigned_type_id"] = target
            reassigned.append(row)
        else:
            narrowed.append(row)

    stale = [
        {
            "relation_id": c.relation_id,
            "domain_type_id": c.domain_type_id,
            "range_type_id": c.range_type_id,
            "strength": c.strength.value,
        }
        for c in constraints
        if c.domain_type_id in deleted_ids or c.range_type_id in deleted_ids
    ]
    return {
        "reassigned_entities": reassigned,
        "narrowed_entities": narrowed,
        "stale_constraints": stale,
    }


def run_sandbox_remerge(entity_vocab, type_vocab, hierarchy, affected_ids, llm_extractor,
                        embedder, *, similarity_threshold=0.85, embed_batch_size=64,
                        max_merge_rounds=5, max_parallel_workers=8, max_cluster_size=40,
                        synthesized_labels: dict[str, str] | None = None) -> list[CanonicalEntity]:
    labels = {tid: ct.canonical_label for tid, ct in type_vocab.items.items()}
    if synthesized_labels:
        labels.update(synthesized_labels)

    def type_label_of(type_id: str) -> str:
        return labels.get(type_id, type_id)

    # Collect compound surface forms under affected types.
    members_by_partition: dict[tuple, list[str]] = defaultdict(list)
    type_id_by_normalized: dict[str, str] = {}
    for entity in entity_vocab.items.values():
        if not (entity.type_ids & set(affected_ids)):
            continue
        for type_id in entity.type_ids:
            if type_id not in affected_ids:
                continue
            for surface in entity.surface_forms or [entity.canonical_label]:
                name, _ = _parse_compound(surface)
                if not name:
                    name = _parse_compound(entity.canonical_label)[0]
                compound = _normalize_compound(_make_compound(name, type_label_of(type_id)))
                type_id_by_normalized[compound] = type_id
                members_by_partition[_parent_key(type_id, hierarchy)].append(compound)

    merged: list[CanonicalEntity] = []
    next_id = 0
    for key, members in members_by_partition.items():
        unique = sorted(set(members))
        partition_label = type_label_of(key[1]) if key[1] else "entity"
        groups = _run_partition_merge_rounds(
            unique, embedder, llm_extractor,
            partition_type_label=partition_label,
            similarity_threshold=similarity_threshold,
            embed_batch_size=embed_batch_size,
            max_merge_rounds=max_merge_rounds,
            max_workers=max_parallel_workers,
            max_cluster_size=max_cluster_size,
        )
        for name, norm_members in groups:
            type_ids = {type_id_by_normalized[m] for m in norm_members if m in type_id_by_normalized}
            item_id = f"sandbox_{next_id:04d}"
            next_id += 1
            merged.append(CanonicalEntity(
                item_id=item_id,
                canonical_label=name,
                surface_forms=sorted(norm_members),
                type_ids=type_ids,
                primary_type_id=next(iter(type_ids), None),
            ))
    return merged


def _apply_deletions_to_entities(entity_vocab, hierarchy, deleted_ids: set[str]):
    impact = diff_delete_impact(hierarchy, hierarchy, entity_vocab, [], deleted_ids)
    reassigned = {r["entity_id"]: r["reassigned_type_id"] for r in impact["reassigned_entities"]}
    items = {}
    for entity_id, entity in entity_vocab.items.items():
        remaining = set(entity.type_ids) - deleted_ids
        if entity_id in reassigned:
            target = reassigned[entity_id]
            type_ids = {target} if target is not None else set()
            items[entity_id] = replace(entity, type_ids=type_ids, primary_type_id=target)
        elif remaining != entity.type_ids:
            primary = entity.primary_type_id if entity.primary_type_id in remaining else (
                next(iter(remaining), None)
            )
            items[entity_id] = replace(entity, type_ids=remaining, primary_type_id=primary)
        else:
            items[entity_id] = entity
    return replace(entity_vocab, items=items, num_canonical=len(items))


def save_sandbox_as_run(bundle, hierarchy, merged_entities=None, *,
                        deleted_type_ids: set[str] | None = None) -> Path:
    """Persist the sandbox as a brand-new run directory with its own UUID."""
    deleted_type_ids = set(deleted_type_ids or ())
    # checkpoints/run_<n> -> the run's output_dir; a fresh, never-reused run_<n+1> under it.
    new_dir = checkpoints.allocate_run_dir(Path(bundle.run_dir).parent.parent, resume=False)

    # Hierarchy result: keep synthesized types that still appear.
    old_result = bundle.hierarchy_result
    synthesized = []
    if old_result is not None:
        live = set(hierarchy.roots) | set(hierarchy.parents) | set(hierarchy.children)
        for edge in hierarchy.edges:
            live.update((edge.child_type_id, edge.parent_type_id))
        synthesized = [
            s for s in old_result.synthesized_types
            if s.type_id in live and s.type_id not in deleted_type_ids
        ]
        hierarchy_result = HierarchyInductionResult(
            hierarchy=hierarchy,
            synthesized_types=synthesized,
            unresolved_children=getattr(old_result, "unresolved_children", {}) or {},
            deferred_low_support=[
                t for t in (getattr(old_result, "deferred_low_support", None) or [])
                if t not in deleted_type_ids
            ],
        )
    else:
        hierarchy_result = HierarchyInductionResult(hierarchy=hierarchy)

    entity_vocab = bundle.entity_vocab
    if entity_vocab is not None and deleted_type_ids:
        # Use the pre-delete hierarchy from the bundle to find ancestors.
        source_hierarchy = bundle.hierarchy_result.hierarchy if bundle.hierarchy_result else hierarchy
        entity_vocab = _apply_deletions_to_entities(entity_vocab, source_hierarchy, deleted_type_ids)
    if merged_entities:
        # Replace entities that were re-merged; keep the rest.
        items = dict(entity_vocab.items) if entity_vocab is not None else {}
        for entity in merged_entities:
            items[entity.item_id] = entity
        entity_vocab = replace(entity_vocab, items=items, num_canonical=len(items))

    constraints = list(bundle.constraints or [])
    if deleted_type_ids:
        constraints = [
            c for c in constraints
            if c.domain_type_id not in deleted_type_ids and c.range_type_id not in deleted_type_ids
        ]

    if bundle.type_vocab is not None:
        checkpoints.save(new_dir, "type_dedup", bundle.type_vocab)
    if bundle.relation_vocab is not None:
        checkpoints.save(new_dir, "relation_dedup", bundle.relation_vocab)
    checkpoints.save(new_dir, "hierarchy_induction", hierarchy_result)
    if entity_vocab is not None:
        checkpoints.save(new_dir, "entity_dedup", entity_vocab)
    checkpoints.save(new_dir, "constraints", constraints)
    checkpoints.save(new_dir, "run_uuid", uuid4().hex)
    if checkpoints.has(bundle.run_dir, "relation_directions"):
        checkpoints.save(new_dir, "relation_directions",
                         checkpoints.load(bundle.run_dir, "relation_directions"))

    meta_path = Path(bundle.run_dir) / "run_metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["run_id"] = new_dir.name
            meta["sandbox_source_run"] = str(bundle.run_dir)
            (new_dir / "run_metadata.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8",
            )
        except Exception:
            logger.exception("Could not copy run_metadata.json into sandbox run")

    return new_dir
