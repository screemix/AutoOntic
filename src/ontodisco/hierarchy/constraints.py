"""
Domain/Range Constraint Induction
==================================

Mines a domain (expected subject type) and range (expected object type) for
every canonical relation.

Three stages, each addressing a specific problem surfaced while designing
this step (see CLAUDE.md Step 6 for the full writeup):

  0. Re-resolve raw triplets to (relation_id, subject_type_id, object_type_id).
     Nothing upstream kept this joint pairing -- CanonicalRelation.subject_types
     / object_types (relation_dedup.py) are marginal sets, not paired counts --
     so it has to be rebuilt here from the raw triplet dicts.

  1. Relation-direction resolution. Relation canonicalization (relation_dedup.py)
     merges surface forms role-blind, so a canonical relation can silently pool
     a predicate with its grammatical inverse (e.g. "directed" / "was directed
     by"). Left uncorrected this fragments domain/range support into two
     competing, individually-weak orientations. Direction can't be recovered
     from type statistics in general (subject/object type sets always share
     *some* common ancestor eventually, and plenty of genuinely directional
     relations have identical domain/range types to begin with) -- it comes
     from the literal surface form via one small LLM call per multi-surface-
     form relation (see prompts/en/relation_direction.txt). This does not catch
     genuinely order-free relations (e.g. "collaborated with") where a
     single surface form gets extracted with subject/object swapped across
     sentences purely by chance -- domain and range are still walked
     independently for those, which is a known simplification, not
     something this module tries to detect.

  2. Hierarchy generalization via exact LCA (no threshold, no pruning). Every
     observed type, however rare, is folded into its lowest common ancestor
     with the rest of its role's observed types (TypeHierarchy is a
     single-parent forest, so this is a deterministic ancestor-path
     intersection). If the observed types don't all share one ancestor, they
     are partitioned by which root-tree they descend from and generalized
     independently per partition, producing more than one signature type
     (and hence more than one RelationConstraint) for that relation.

Confidence (PCA-style) is scored once, at the very end, on the resulting
direction-corrected, hierarchy-generalized (domain, range) pairs, using the
same three thresholds (hard/soft/hint) as the original design -- the only
tunables anywhere in this module.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Callable, Optional

from src.ontodisco.dedup.dedup_base import normalize_label
from src.ontodisco.hierarchy.hierarchy_induction import ancestor_path, lowest_common_ancestor

if TYPE_CHECKING:
    from src.ontodisco.hierarchy.hierarchy_induction import TypeHierarchy
    from src.ontodisco.dedup.relation_dedup import RelationDeduplicationResult
    from src.ontodisco.dedup.type_dedup import TypeDeduplicationResult

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Structures
# ═══════════════════════════════════════════════════════════════════════════════

class ConstraintStrength(Enum):
    HARD = "hard"    # pca_confidence >= hard_threshold
    SOFT = "soft"     # pca_confidence >= soft_threshold
    HINT = "hint"     # pca_confidence >= hint_threshold
    BELOW_HINT = "below_hint"  # pca_confidence < hint_threshold -- never returned unless the
                                # caller passes induce_constraints(..., include_below_threshold=True);
                                # every existing caller (pipeline.py, sandbox.py) keeps today's
                                # behavior of discarding these entirely.


@dataclass
class RelationConstraint:
    """One domain/range constraint for a canonical relation. A relation can
    have several of these (one per disconnected hierarchy partition, or a
    genuinely disjunctive domain/range)."""
    relation_id: str
    domain_type_id: str
    range_type_id: str
    support: int              # joint triple count backing this (domain, range) pair
    total: int                # total resolved+direction-corrected triples for this relation
    pca_confidence: float     # support / total
    strength: ConstraintStrength


@dataclass
class ConstraintConfig:
    hard_threshold: float = 0.90
    soft_threshold: float = 0.50
    hint_threshold: float = 0.20
    min_support_for_hard: int = 3   # a (domain, range) pair seen on fewer than this many triples can
                                     # never be HARD, however high its pca_confidence. A relation
                                     # observed ONCE gives support=1/total=1 -> confidence 1.0 -> HARD,
                                     # which encodes "this relation is rare", not "this constraint is
                                     # certain": measured on MINE, 78% of HARD constraints (343/440)
                                     # rested on a single triple. Such a pair is demoted one tier to
                                     # SOFT rather than discarded -- the observation is real, just not
                                     # strong enough to bear a hard constraint. Set to 1 to restore
                                     # the pre-min-support behaviour.
    max_workers: int = 8            # concurrent relation-direction LLM calls. Each call is independent
                                     # (one canonical relation); 1 restores the old sequential loop.
    max_signature_descendants: Optional[int] = None
                                     # a signature (LCA) type with more descendants than this is too
                                     # generic to be a useful domain/range (e.g. a super-root that
                                     # swallowed most of the hierarchy): the observed types are then
                                     # split by which child of that node they descend from, and each
                                     # part is generalized on its own. An observed type is never
                                     # split further. None (default) disables the cap: pure exact-LCA
                                     # behaviour, so existing configs and benchmarks are unchanged.
    signature_mode: str = "exact_lca"
                                     # "exact_lca": domain/range = lowest common ancestor of EVERY
                                     # observed type (one rare type can lift it to a super-root).
                                     # "coverage": domain/range = deepest ancestor covering at least
                                     # signature_coverage of the relation's triplets; the triplets
                                     # left out are generalized again as secondary constraints (up to
                                     # max_signatures_per_relation) while they still make up at least
                                     # hint_threshold of the relation, otherwise they only count in total.
    signature_coverage: float = 0.8
    signature_ceiling: str = "none"
                                     # "seed_roots": never use as domain/range a node strictly ABOVE a
                                     # top-level seed root (e.g. a synthetic parent the regroup put over
                                     # Endurante/Perdurante/Abstrato), unless that node is itself an
                                     # observed type. The caller passes the seed roots' type ids to
                                     # induce_constraints(ceiling_type_ids=...). "none": no ceiling.
    max_signatures_per_relation: int = 3
    enforce: bool = False           # §4.2 step 6: after induction, mark (never drop) every triplet whose
                                     # (subject_type, object_type) falls outside all HARD constraints of its
                                     # relation with ``ontology_misaligned`` (validate_constraints). False
                                     # keeps the pre-existing behaviour: constraints are only induced.
    min_secondary_support: int = 3  # coverage mode: a SECONDARY (residual) signature needs at least this
                                     # many triplets; below it the residual only counts in the total.
                                     # Run 6 with the seed-root ceiling: 436 HINT constraints rested on 1-2
                                     # triplets of small relations split across seed roots -- noise.
                                     # The first signature of a relation is always emitted.


@dataclass
class _ResolvedTriplet:
    relation_id: str
    subject_type_id: str
    object_type_id: str
    surface_relation: str   # raw predicate string, needed to look up its direction label


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 0 — Re-resolve raw triplets to canonical ids
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_triplets(
    triplets: list[dict],
    type_vocab: "TypeDeduplicationResult",
    relation_vocab: "RelationDeduplicationResult",
) -> list[_ResolvedTriplet]:
    """
    Resolve each raw triplet dict's relation/subject_type/object_type surface
    forms to canonical ids. Triplets that don't resolve (empty fields, or a
    surface form that was never seen by relation_dedup.py/type_dedup.py) are
    dropped and counted, not raised on -- extraction noise is expected.
    """
    resolved: list[_ResolvedTriplet] = []
    n_dropped = 0

    for triplet in triplets:
        raw_relation = (triplet.get("relation") or "").strip()
        raw_subject_type = (triplet.get("subject_type") or "").strip()
        raw_object_type = (triplet.get("object_type") or "").strip()
        if not raw_relation or not raw_subject_type or not raw_object_type:
            n_dropped += 1
            continue

        relation_id = relation_vocab.surface_to_id.get(raw_relation) or \
            relation_vocab.surface_to_id.get(normalize_label(raw_relation))
        subject_type_id = type_vocab.surface_to_id.get(normalize_label(raw_subject_type)) or \
            type_vocab.surface_to_id.get(raw_subject_type)
        object_type_id = type_vocab.surface_to_id.get(normalize_label(raw_object_type)) or \
            type_vocab.surface_to_id.get(raw_object_type)

        if not (relation_id and subject_type_id and object_type_id):
            n_dropped += 1
            continue

        resolved.append(_ResolvedTriplet(
            relation_id=relation_id,
            subject_type_id=subject_type_id,
            object_type_id=object_type_id,
            surface_relation=raw_relation,
        ))

    logger.info(
        "Resolved %d/%d triplets to (relation_id, subject_type_id, object_type_id) "
        "(%d dropped: unresolved relation/type surface form)",
        len(resolved), len(triplets), n_dropped,
    )
    return resolved


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 1 — Relation-direction resolution
# ═══════════════════════════════════════════════════════════════════════════════

def _forms_to_classify(
    relation,
    observed_forms: Optional[set[str]],
) -> list[str]:
    """Surface forms of `relation` worth sending to the LLM: only those that
    occur in resolved triplets (when known), one per normalized label."""
    by_norm: dict[str, str] = {}
    # The canonical label resolves to the relation too (relation_dedup maps it)
    # but is not always listed among surface_forms; without it, triplets that
    # use the canonical wording verbatim would be left with no direction.
    for sf in [relation.canonical_label, *relation.surface_forms]:
        norm = normalize_label(sf)
        if observed_forms is not None and norm not in observed_forms:
            continue
        by_norm.setdefault(norm, sf)
    return list(by_norm.values())


def _classify_relation_directions(
    relation_vocab: "RelationDeduplicationResult",
    llm_extractor,
    relation_ids: set[str],
    observed_forms_by_relation: Optional[dict[str, set[str]]] = None,
    max_workers: int = 1,
    known_directions: Optional[dict[str, dict[str, str]]] = None,
    on_progress: Optional[Callable[[dict[str, dict[str, str]]], None]] = None,
    progress_every: int = 50,
) -> dict[str, dict[str, str]]:
    """
    relation_id -> {normalized_surface_form: "forward" | "inverted" | "unknown"}

    Only classifies relations in `relation_ids` (the ones that actually have
    resolved triplets) to avoid wasted LLM calls. When
    `observed_forms_by_relation` is given, only the surface forms that occur
    in those triplets are considered. A relation left with a single distinct
    (normalized) form, or whose forms all equal its canonical label, skips
    the LLM entirely -- nothing to disambiguate, it is trivially "forward".

    The remaining relations are independent, so they are classified on a
    thread pool of `max_workers`. An entry of `known_directions` (a partial
    or complete result saved by an earlier run) is reused only while it
    still fits the relation: all its forms are current surface forms of that
    relation, and it labels every form that needs a label now. Otherwise the
    relation is classified again (relation ids can point elsewhere after
    relation_dedup is redone, and a missing form would silently become
    "unknown" and drop its triplets). `on_progress` receives the
    accumulated result every `progress_every` LLM-classified relations so a
    caller can persist it.
    """
    direction_by_relation: dict[str, dict[str, str]] = {}
    pending: list[tuple[str, str, list[str]]] = []
    known_directions = known_directions or {}
    n_reused = n_stale = 0

    for relation_id in sorted(relation_ids):
        relation = relation_vocab.relations[relation_id]
        observed = (observed_forms_by_relation or {}).get(relation_id) \
            if observed_forms_by_relation is not None else None
        forms = _forms_to_classify(relation, observed)
        canonical_norm = normalize_label(relation.canonical_label)

        known = known_directions.get(relation_id)
        if known is not None:
            vocab_norms = {normalize_label(sf) for sf in [relation.canonical_label, *relation.surface_forms]}
            needed = {normalize_label(sf) for sf in forms}
            # An "unknown" left by an earlier run is retried: the classifier
            # now matches rewritten keys and re-asks for skipped forms.
            if (set(known) <= vocab_norms and needed <= set(known)
                    and all(known[f] != "unknown" for f in needed)):
                direction_by_relation[relation_id] = known
                n_reused += 1
                continue
            n_stale += 1

        # Skip the LLM only when no inversion is possible: the relation has a
        # single distinct form in the whole vocabulary, or every form left to
        # label IS the canonical wording (forward by definition). A lone
        # observed form that differs from the canonical label may be its
        # inverse, so it still goes to the LLM.
        n_vocab_forms = len({normalize_label(sf) for sf in relation.surface_forms})
        if n_vocab_forms <= 1 or all(normalize_label(sf) == canonical_norm for sf in forms):
            direction_by_relation[relation_id] = {normalize_label(sf): "forward" for sf in forms}
        else:
            pending.append((relation_id, relation.canonical_label, forms))

    logger.info(
        "Direction classification: %d relations, %d reused from a previous run, "
        "%d stale entries reclassified, %d need an LLM call (%d workers)",
        len(relation_ids), n_reused, n_stale, len(pending), max_workers,
    )

    def _classify(item: tuple[str, str, list[str]]) -> tuple[str, dict[str, str]]:
        relation_id, canonical_label, forms = item
        labels = llm_extractor.classify_relation_direction(
            canonical_label=canonical_label, surface_forms=forms,
        )
        return relation_id, {normalize_label(sf): d for sf, d in labels.items()}

    done = 0

    def _record(relation_id: str, labels: dict[str, str]) -> None:
        nonlocal done
        direction_by_relation[relation_id] = labels
        done += 1
        if done % progress_every == 0 or done == len(pending):
            logger.info("Direction classification: %d/%d LLM calls done", done, len(pending))
            if on_progress is not None:
                on_progress(dict(direction_by_relation))

    try:
        if max_workers <= 1:
            for item in pending:
                _record(*_classify(item))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_classify, item) for item in pending]
                for future in as_completed(futures):
                    _record(*future.result())
    except BaseException:
        # A failed call aborts the step; persist everything that did finish
        # first, so a resume does not repeat it. The failure is re-raised, not
        # turned into "unknown" (which would silently drop triplets).
        if on_progress is not None and done % progress_every != 0:
            on_progress(dict(direction_by_relation))
        raise

    direction_by_relation = {rid: direction_by_relation[rid] for rid in sorted(direction_by_relation)}

    n_with_inversion = sum(
        1 for labels in direction_by_relation.values()
        if any(v == "inverted" for v in labels.values())
    )
    logger.info(
        "Direction classification: %d relations classified, %d with an inverted surface form",
        len(direction_by_relation), n_with_inversion,
    )
    return direction_by_relation


def _apply_direction(
    resolved: list[_ResolvedTriplet],
    direction_by_relation: dict[str, dict[str, str]],
) -> list[_ResolvedTriplet]:
    """
    Swap subject/object on triplets whose surface form was classified
    "inverted", so every triplet for a relation shares one consistent
    orientation.
    """
    corrected: list[_ResolvedTriplet] = []

    for rt in resolved:
        direction = direction_by_relation.get(rt.relation_id, {}).get(
            normalize_label(rt.surface_relation), "unknown"
        )
        if direction == "inverted":
            corrected.append(_ResolvedTriplet(
                relation_id=rt.relation_id,
                subject_type_id=rt.object_type_id,
                object_type_id=rt.subject_type_id,
                surface_relation=rt.surface_relation,
            ))
        elif direction == "forward":
            corrected.append(rt)

    if len(corrected) != len(resolved):
        corrected_ids = Counter(rt.relation_id for rt in corrected)
        resolved_ids = Counter(rt.relation_id for rt in resolved)
        n_lost_relations = sum(1 for rid in resolved_ids if rid not in corrected_ids)
        logger.warning(
            "Excluded %d occurrence(s) of unknown direction from signature induction "
            "(%d relation(s) affected, %d left with no usable triplet)",
            len(resolved) - len(corrected),
            sum(1 for rid, n in resolved_ids.items() if corrected_ids.get(rid, 0) < n),
            n_lost_relations,
        )
    return corrected


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 2 — Hierarchy generalization (exact LCA, no threshold)
# ═══════════════════════════════════════════════════════════════════════════════

# ancestor_path / lowest_common_ancestor live in hierarchy_induction.py (that's
# where TypeHierarchy itself is defined) -- entity_dedup.py needs the same LCA
# walk for its primary_type_id field, so it's a shared helper rather than a
# constraints.py-private one.


def _root_of(type_id: str, hierarchy: "TypeHierarchy") -> str:
    return ancestor_path(type_id, hierarchy)[-1]


def _descendant_count(type_id: str, hierarchy: "TypeHierarchy", memo: dict[str, int]) -> int:
    """Number of strict descendants of type_id (iterative, memoized)."""
    if type_id in memo:
        return memo[type_id]
    stack = [(type_id, False)]
    on_stack = {type_id}
    while stack:
        node, expanded = stack.pop()
        if node in memo:
            continue
        children = hierarchy.children.get(node, [])
        if expanded:
            memo[node] = sum(1 + memo.get(c, 0) for c in children)
            continue
        stack.append((node, True))
        for child in children:
            if child not in memo and child not in on_stack:
                on_stack.add(child)
                stack.append((child, False))
    return memo[type_id]


def _child_on_path(type_id: str, ancestor: str, hierarchy: "TypeHierarchy") -> str:
    """The child of `ancestor` that lies on type_id's ancestor path."""
    path = ancestor_path(type_id, hierarchy)
    idx = path.index(ancestor)
    return path[idx - 1]


def _generalize_to_signature_map(
    observed_types: set[str],
    hierarchy: "TypeHierarchy",
    max_descendants: Optional[int] = None,
    _memo: Optional[dict[str, int]] = None,
    above_ceiling: frozenset = frozenset(),
) -> dict[str, str]:
    """
    Map every type in observed_types to its signature type (the most
    specific common ancestor). If they all share one, every type maps to
    that single node. If they don't, types are partitioned by root-tree and
    each partition gets its own signature -- one relation's domain (or
    range) can end up with more than one signature type. No thresholding:
    every observed type, however rare, is included in some partition.

    With `max_descendants` set, a common ancestor that has more descendants
    than that (and is not itself one of the observed types) is treated as
    too generic: the types are split by which of its children they descend
    from, and each part is generalized again. None keeps the exact-LCA rule.
    """
    if not observed_types:
        return {}
    memo = _memo if _memo is not None else {}

    lca = lowest_common_ancestor(observed_types, hierarchy)
    if lca is None:
        by_root: dict[str, set[str]] = defaultdict(set)
        for type_id in observed_types:
            by_root[_root_of(type_id, hierarchy)].add(type_id)
        signature_map: dict[str, str] = {}
        for members in by_root.values():
            # members share their root, so the recursive call always finds an LCA
            signature_map.update(_generalize_to_signature_map(
                members, hierarchy, max_descendants, memo, above_ceiling))
        return signature_map

    too_generic = (
        len(observed_types) > 1
        and lca not in observed_types
        and (lca in above_ceiling
             or (max_descendants is not None and _descendant_count(lca, hierarchy, memo) > max_descendants))
    )
    if not too_generic:
        return {t: lca for t in observed_types}

    by_child: dict[str, set[str]] = defaultdict(set)
    for type_id in observed_types:
        by_child[_child_on_path(type_id, lca, hierarchy)].add(type_id)
    signature_map = {}
    for members in by_child.values():
        signature_map.update(_generalize_to_signature_map(
            members, hierarchy, max_descendants, memo, above_ceiling))
    return signature_map


def _cached_path(type_id: str, hierarchy: "TypeHierarchy", path_memo: dict[str, list[str]]) -> list[str]:
    path = path_memo.get(type_id)
    if path is None:
        path = path_memo[type_id] = ancestor_path(type_id, hierarchy)
    return path


def _coverage_signature(
    type_ids: list[str],
    hierarchy: "TypeHierarchy",
    coverage: float,
    max_descendants: Optional[int],
    memo: dict[str, int],
    path_memo: dict[str, list[str]],
    above_ceiling: frozenset = frozenset(),
) -> str:
    """
    Deepest type whose subtree (itself + descendants) holds at least
    `coverage` of the occurrences in `type_ids` (one entry per triplet, so
    frequent types weigh more). Ties on depth go to the higher count. With
    `max_descendants`, candidates above the cap are skipped unless they were
    observed directly; so are candidates in `above_ceiling`. If no allowed
    candidate reaches `coverage` (types spread over several trees or seed
    roots), the allowed type covering the most occurrences is returned and
    the caller handles the rest as a residual.
    """
    counts: Counter = Counter()
    for t in type_ids:
        counts.update(_cached_path(t, hierarchy, path_memo))
    observed = set(type_ids)
    needed = coverage * len(type_ids)

    def depth(node: str) -> int:
        return len(_cached_path(node, hierarchy, path_memo))

    def allowed(node: str) -> bool:
        if node in observed:
            return True
        if node in above_ceiling:
            return False
        return max_descendants is None or _descendant_count(node, hierarchy, memo) <= max_descendants

    pool = [n for n in counts if allowed(n)]   # never empty: observed types are always allowed
    candidates = [n for n in pool if counts[n] >= needed]
    if candidates:
        return max(candidates, key=lambda n: (depth(n), counts[n], n))
    return max(pool, key=lambda n: (counts[n], depth(n), n))


def _signatures_for_relation(
    rts: list[_ResolvedTriplet],
    hierarchy: "TypeHierarchy",
    config: ConstraintConfig,
    memo: dict[str, int],
    path_memo: Optional[dict[str, list[str]]] = None,
    above_ceiling: frozenset = frozenset(),
) -> dict[tuple[str, str], int]:
    """
    (domain_signature, range_signature) -> joint support for one relation's
    direction-corrected triplets. Supports never add up to more than
    len(rts); in coverage mode, triplets left in the final residual count
    only in the relation's total. Shared by the pipeline and the webapp
    sandbox so both generalize the same way.
    """
    if path_memo is None:
        path_memo = {}
    joint_support: dict[tuple[str, str], int] = defaultdict(int)

    if config.signature_mode == "exact_lca":
        domain_map = _generalize_to_signature_map(
            {rt.subject_type_id for rt in rts}, hierarchy, config.max_signature_descendants, memo,
            above_ceiling,
        )
        range_map = _generalize_to_signature_map(
            {rt.object_type_id for rt in rts}, hierarchy, config.max_signature_descendants, memo,
            above_ceiling,
        )
        # Regroup by resolved (domain_signature, range_signature) using the
        # per-triplet mapping -- NOT a cross-product of the marginal
        # signature sets, which would fabricate (domain, range) pairs that
        # never actually co-occurred.
        for rt in rts:
            joint_support[(domain_map[rt.subject_type_id], range_map[rt.object_type_id])] += 1
        return dict(joint_support)

    if config.signature_mode != "coverage":
        raise ValueError(f"unknown signature_mode {config.signature_mode!r}")

    total = len(rts)
    remaining = list(rts)
    for _ in range(max(1, config.max_signatures_per_relation)):
        if not remaining or (joint_support and len(remaining) < config.hint_threshold * total):
            break
        domain = _coverage_signature([rt.subject_type_id for rt in remaining], hierarchy,
                                     config.signature_coverage, config.max_signature_descendants,
                                     memo, path_memo, above_ceiling)
        range_ = _coverage_signature([rt.object_type_id for rt in remaining], hierarchy,
                                     config.signature_coverage, config.max_signature_descendants,
                                     memo, path_memo, above_ceiling)
        covered, rest = [], []
        for rt in remaining:
            inside = (domain in _cached_path(rt.subject_type_id, hierarchy, path_memo)
                      and range_ in _cached_path(rt.object_type_id, hierarchy, path_memo))
            (covered if inside else rest).append(rt)
        if not covered:
            # domain and range each cover a share, but never together: anchor
            # on the most frequent concrete pair so the loop always progresses
            pair = Counter((rt.subject_type_id, rt.object_type_id) for rt in remaining).most_common(1)[0][0]
            domain, range_ = pair
            covered = [rt for rt in remaining if (rt.subject_type_id, rt.object_type_id) == pair]
            rest = [rt for rt in remaining if (rt.subject_type_id, rt.object_type_id) != pair]
        if joint_support and len(covered) < config.min_secondary_support:
            break   # too few triplets to back a secondary constraint: residual stays in total only
        joint_support[(domain, range_)] += len(covered)
        remaining = rest
    return dict(joint_support)


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 3 — Confidence scoring
# ═══════════════════════════════════════════════════════════════════════════════

def _assign_strength(
    pca_confidence: float, config: ConstraintConfig, support: int = None,
) -> Optional[ConstraintStrength]:
    if pca_confidence >= config.hard_threshold:
        if support is not None and support < config.min_support_for_hard:
            return ConstraintStrength.SOFT
        return ConstraintStrength.HARD
    if pca_confidence >= config.soft_threshold:
        return ConstraintStrength.SOFT
    if pca_confidence >= config.hint_threshold:
        return ConstraintStrength.HINT
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def induce_constraints(
    triplets: list[dict],
    type_vocab: "TypeDeduplicationResult",
    relation_vocab: "RelationDeduplicationResult",
    hierarchy: "TypeHierarchy",
    llm_extractor,
    config: Optional[ConstraintConfig] = None,
    include_below_threshold: bool = False,
    known_directions: Optional[dict[str, dict[str, str]]] = None,
    on_direction_progress: Optional[Callable[[dict[str, dict[str, str]]], None]] = None,
    ceiling_type_ids: Optional[set[str]] = None,
) -> tuple[list[RelationConstraint], dict[str, dict[str, str]]]:
    """
    Mine domain/range constraints for every canonical relation with at least
    one resolvable triplet.

    Args:
        triplets:      Raw triplet dicts (same input pipeline.py loads).
        type_vocab:    Output of type_dedup.deduplicate_types().
        relation_vocab: Output of relation_dedup.deduplicate_relations(),
                       AFTER relation_dedup.update_relation_type_map() has
                       run (subject_types/object_types must already be
                       type_ids -- not required here directly, but the
                       caller's pipeline order should guarantee it).
        hierarchy:     TypeHierarchy from hierarchy_induction.induce_hierarchy().
        llm_extractor: LLMTripletExtractor instance (classify_relation_direction()).
        config:        Confidence thresholds (see ConstraintConfig).
        include_below_threshold: if True, also return every (domain, range)
                       signature that did NOT clear hint_threshold, tagged
                       ConstraintStrength.BELOW_HINT, instead of discarding
                       them. Default False reproduces today's behavior
                       exactly -- only set True for evaluation code that
                       needs the full candidate pool (e.g. the Text2KGBench
                       Constraint Plausibility judge), never for the
                       pipeline's own run (pipeline.py, sandbox.py) where
                       BELOW_HINT constraints would leak into downstream
                       consumers that assume only kept tiers appear here.

    Returns:
        (constraints, direction_by_relation). constraints: RelationConstraints,
        one per (relation_id, domain, range) triple that cleared
        hint_threshold (or every candidate, if include_below_threshold=True);
        multiple constraints per relation are allowed. direction_by_relation:
        relation_id -> {normalized_surface_form: "forward"|"inverted"|"unknown"}, the
        SAME per-surface-form correction already baked into every returned
        constraint's own (domain,range) -- callers that need to compare a
        SPECIFIC triple's own (uncorrected) types against a constraint, e.g.
        Text2KGBench's Constraint Plausibility eval, must apply this same
        correction to that triple first or containment will spuriously fail
        for every triple extracted via a relation's inverted surface form.
        Unknown directions are excluded from signature support and total.
    """
    if config is None:
        config = ConstraintConfig()

    resolved = _resolve_triplets(triplets, type_vocab, relation_vocab)
    if not resolved:
        logger.warning("induce_constraints: no triplets resolved, returning no constraints")
        return [], {}

    relevant_relation_ids = {rt.relation_id for rt in resolved}
    observed_forms: dict[str, set[str]] = defaultdict(set)
    for rt in resolved:
        observed_forms[rt.relation_id].add(normalize_label(rt.surface_relation))
    direction_by_relation = _classify_relation_directions(
        relation_vocab, llm_extractor, relevant_relation_ids,
        observed_forms_by_relation=observed_forms,
        max_workers=config.max_workers,
        known_directions=known_directions,
        on_progress=on_direction_progress,
    )
    corrected = _apply_direction(resolved, direction_by_relation)

    by_relation: dict[str, list[_ResolvedTriplet]] = defaultdict(list)
    for rt in corrected:
        by_relation[rt.relation_id].append(rt)

    constraints: list[RelationConstraint] = []
    n_discarded = 0
    descendant_memo: dict[str, int] = {}
    path_memo: dict[str, list[str]] = {}
    above_ceiling = ceiling_ancestors(ceiling_type_ids, hierarchy, config)

    for relation_id, rts in by_relation.items():
        total = len(rts)
        joint_support = _signatures_for_relation(rts, hierarchy, config, descendant_memo, path_memo,
                                                 above_ceiling)

        for (domain_type_id, range_type_id), support in joint_support.items():
            pca_confidence = support / total
            strength = _assign_strength(pca_confidence, config, support=support)
            if strength is None:
                n_discarded += 1
                if not include_below_threshold:
                    logger.debug(
                        "Discarding constraint: relation=%s domain=%s range=%s "
                        "support=%d/%d (pca_confidence=%.2f below hint_threshold=%.2f)",
                        relation_id, domain_type_id, range_type_id, support, total,
                        pca_confidence, config.hint_threshold,
                    )
                    continue
                strength = ConstraintStrength.BELOW_HINT
            constraints.append(RelationConstraint(
                relation_id=relation_id,
                domain_type_id=domain_type_id,
                range_type_id=range_type_id,
                support=support,
                total=total,
                pca_confidence=pca_confidence,
                strength=strength,
            ))

    logger.info(
        "Constraint induction complete: %d constraints emitted across %d relations "
        "(%d discarded below hint_threshold)",
        len(constraints), len(by_relation), n_discarded,
    )
    _log_constraint_summary(constraints, hierarchy, descendant_memo, config)
    return constraints, direction_by_relation


def seed_ceiling_type_ids(seed_roots: list, type_labels: dict[str, str]) -> set[str]:
    """Type ids of the TOP-LEVEL seed roots (a seed_roots list as in
    HierarchyConfig: plain labels or {"label", "children"} dicts), matched by
    normalized label against `type_labels` (type_id -> label, synthesized
    types included). Labels with no matching type are skipped."""
    by_label: dict[str, str] = {}
    for type_id, label in type_labels.items():
        by_label.setdefault(normalize_label(label), type_id)
    ids: set[str] = set()
    for entry in seed_roots or []:
        label = entry if isinstance(entry, str) else (entry or {}).get("label")
        if label and normalize_label(label) in by_label:
            ids.add(by_label[normalize_label(label)])
    return ids


def ceiling_ancestors(
    ceiling_type_ids: Optional[set[str]],
    hierarchy: "TypeHierarchy",
    config: ConstraintConfig,
) -> frozenset:
    """Nodes strictly above any ceiling type (empty unless
    config.signature_ceiling == "seed_roots" and ids were given)."""
    if config.signature_ceiling == "none":
        return frozenset()
    if not ceiling_type_ids:
        logger.warning("signature_ceiling=%r but no seed root type found; ceiling disabled",
                       config.signature_ceiling)
        return frozenset()
    if config.signature_ceiling != "seed_roots":
        raise ValueError(f"unknown signature_ceiling {config.signature_ceiling!r}")
    above: set[str] = set()
    for type_id in ceiling_type_ids:
        above.update(ancestor_path(type_id, hierarchy)[1:])
    return frozenset(above - set(ceiling_type_ids))


def _log_constraint_summary(
    constraints: list[RelationConstraint],
    hierarchy: "TypeHierarchy",
    memo: dict[str, int],
    config: ConstraintConfig,
) -> None:
    """One INFO line with the strength mix and how many constraints rest on a
    generic signature (a hierarchy root, or a node above the descendant cap)."""
    if not constraints:
        return
    by_strength = Counter(c.strength.value for c in constraints)
    roots = set(hierarchy.roots)
    # Fixed reporting threshold (independent of the cap) so runs with
    # different settings stay comparable.
    cap = config.max_signature_descendants or _GENERIC_REPORT_DESCENDANTS

    def _generic(type_id: str) -> bool:
        if type_id in roots and hierarchy.children.get(type_id):
            return True
        return _descendant_count(type_id, hierarchy, memo) > cap

    def _depth(type_id: str) -> int:
        return len(ancestor_path(type_id, hierarchy)) - 1

    n_generic = sum(1 for c in constraints if _generic(c.domain_type_id) or _generic(c.range_type_id))
    n = len(constraints)
    logger.info(
        "Constraint summary (%s): %s; %d/%d (%.1f%%) with a generic domain or range "
        "(non-leaf root or >%d descendants); mean depth domain %.1f, range %.1f",
        config.signature_mode,
        ", ".join(f"{k}={v}" for k, v in sorted(by_strength.items())),
        n_generic, n, 100.0 * n_generic / n, cap,
        sum(_depth(c.domain_type_id) for c in constraints) / n,
        sum(_depth(c.range_type_id) for c in constraints) / n,
    )


_GENERIC_REPORT_DESCENDANTS = 200


# ═══════════════════════════════════════════════════════════════════════════════
#  Enforcement (§4.2 step 6) — mark, never drop
# ═══════════════════════════════════════════════════════════════════════════════

def validate_constraints(
    triplets: list[dict],
    type_vocab: "TypeDeduplicationResult",
    relation_vocab: "RelationDeduplicationResult",
    hierarchy: "TypeHierarchy",
    constraints: list[RelationConstraint],
    direction_by_relation: Optional[dict[str, dict[str, str]]] = None,
) -> tuple[list[dict], dict]:
    """Copy of ``triplets`` where each triple that contradicts the HARD constraints of its relation gets
    ``ontology_misaligned: {"relation_id", "esperado": [[domain, range], ...]}``. A triple is aligned when,
    after orienting it by relation_directions, its subject type descends from (or is) the domain and its
    object type from the range of at least one HARD constraint. Relations without a HARD constraint, and
    triples that do not resolve to ids, are left unmarked. Returns (triplets, stats)."""
    hard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for c in constraints:
        if c.strength == ConstraintStrength.HARD:
            hard[c.relation_id].append((c.domain_type_id, c.range_type_id))
    memo: dict[str, set[str]] = {}

    def anc(t: str) -> set[str]:
        if t not in memo:
            memo[t] = set(ancestor_path(t, hierarchy))
        return memo[t]

    out, stats = [], Counter()
    for t in triplets:
        t2 = dict(t)
        rel = (t.get("relation") or "").strip()
        rid = relation_vocab.surface_to_id.get(rel) or relation_vocab.surface_to_id.get(normalize_label(rel))
        st = type_vocab.surface_to_id.get(normalize_label(t.get("subject_type") or ""))
        ot = type_vocab.surface_to_id.get(normalize_label(t.get("object_type") or ""))
        if rid in hard and st and ot:
            stats["verificadas"] += 1
            d = (direction_by_relation or {}).get(rid, {}).get(normalize_label(rel), "forward")
            if d == "inverted":
                st, ot = ot, st
            if not any(dom in anc(st) and rng in anc(ot) for dom, rng in hard[rid]):
                t2["ontology_misaligned"] = {"relation_id": rid, "esperado": [list(x) for x in hard[rid]]}
                stats["desalinhadas"] += 1
        out.append(t2)
    stats["total"] = len(triplets)
    return out, dict(stats)
