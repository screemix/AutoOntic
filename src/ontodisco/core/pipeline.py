"""
Pipeline Orchestration
=======================

Runs the steps of the ontology discovery pipeline from a single YAML config:

    Relation Canonicalization -> Type Canonicalization -> Hierarchy Induction
    -> Entity Deduplication + Class Assignment -> Constraint Induction

Relation canonicalization runs FIRST and entity dedup runs
LAST, because:
  - type_dedup.deduplicate_types() optionally takes the relation vocabulary
    as a `relation_result` signal (relation-signature-assisted clustering,
    see type_dedup.py) to help it avoid the exact hypernym/hyponym-as-synonym
    over-merges.
  - At the point deduplicate_relations() runs, CanonicalRelation.subject_types
    / object_types are still raw type labels (type dedup hasn't produced T*
    yet); relation_dedup.update_relation_type_map() is what later resolves
    them to canonical type_ids, and it must run exactly once, AFTER type
    dedup, BEFORE hierarchy induction.
  - entity_dedup.deduplicate_entities() needs canonical type_ids (from type
    dedup) to build its compound "name [type]" labels -- that's what makes
    class assignment fall out of clustering for free -- AND needs the
    induced TypeHierarchy (from hierarchy induction) to gate candidate
    merges by shared immediate parent (see entity_dedup.py's module
    docstring). So it can only run after BOTH of those steps.
  - constraints.induce_constraints() runs LAST of all: it needs the
    canonical type vocabulary, the canonical relation vocabulary WITH
    subject_types/object_types already resolved to type_ids (the same
    update_relation_type_map() bridge hierarchy induction depends on), and
    the induced TypeHierarchy for its hierarchy-generalization stage (LCA
    over observed domain/range types). It re-resolves the raw triplets
    itself (nothing upstream keeps the joint per-triple (subject_type,
    object_type) pairing for a relation), so it does not depend on
    entity_dedup's output at all.

Each of the five LLM-backed steps (relation dedup, type dedup, hierarchy
induction, entity dedup, constraint induction) is checkpointed to
`output_dir/checkpoints/run_<n>/<step>.pkl`, preserving the
dataclasses / sets exactly.
Every run gets its own `run_<n>` folder (n = 1, 2, 3, ... auto-incremented) so successive
runs never clobber each other's checkpoints or metadata:
  - resume=False (a fresh run) always allocates a NEW run_<n> folder --
    n = 1 + the highest existing run number under output_dir/checkpoints
    (0 if none exist yet).
  - resume=True continues the MOST RECENT run_<n> folder (creating run_1 if
    none exists yet), so a crash mid-pipeline never forces re-paying for
    already-completed (expensive, LLM-backed) work, and never silently
    starts a fresh run number instead of picking up where it left off.

Each run folder also gets its own `run_metadata.json`, capturing everything
needed to reproduce that specific run: the full resolved PipelineConfig
(LLM model/base_url, embedding model/device/batch size, every step's
hyperparameters) plus corpus stats, step durations, and start/end
timestamps.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

import yaml

from src.ontodisco.hierarchy.constraints import (
    ConstraintConfig,
    RelationConstraint,
    induce_constraints,
    seed_ceiling_type_ids,
)
from src.ontodisco.dedup.entity_dedup import EntityDeduplicationResult, deduplicate_entities
from src.ontodisco.hierarchy.hierarchy_induction import (
    HierarchyConfig,
    HierarchyInductionResult,
    flat_hierarchy_result,
    induce_hierarchy,
)
from src.ontodisco.normative.veto_canonico import canonizar_qualificadores
from src.ontodisco.dedup.relation_dedup import (
    RelationDeduplicationResult,
    deduplicate_relations,
    update_relation_type_map,
)
from src.ontodisco.dedup.type_dedup import CanonicalType, TypeDeduplicationResult, deduplicate_types
from src.ontodisco.metrics.quality_metrics import compute_metrics
from src.ontodisco import paths
from src.ontodisco.core import checkpoints
from src.ontodisco.dedup.dedup_base import normalize_label
from src.ontodisco.llm.llm_client import SCRIPT_STAGES, llm_client_kwargs, stage_model  # noqa: F401  (re-export)
from src.ontodisco.llm.openai_utils import LLMTripletExtractor

logger = logging.getLogger(__name__)

STEP_NAMES = (
    "relation_dedup", "type_dedup", "hierarchy_induction", "entity_dedup", "constraints",
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class LLMConfig:
    model: str = "gpt-4o-mini"
    provider: str = "openai"                 # "openai" (OpenAI-compatible API) or "anthropic" (Claude)
    effort: Optional[str] = None             # anthropic and claude_cli (--effort): low | medium | high | xhigh | max
    cli_path: Optional[str] = None           # claude_cli only: path to claude(.exe); default PATH / CLAUDE_CODE_EXECPATH
    cli_timeout: float = 600                 # claude_cli only: seconds per call; set from the p95 in run_metadata
                                              # (llm_latency_seconds), not by guess -- extraction answers are long
    usage_limit_probe_seconds: float = 600   # on an account usage limit, pause all calls and probe this often
    usage_limit_max_wait_hours: float = 6    # then give up (UsageLimitExhausted); the run resumes later
    api_key_env: str = "OPENAI_API_KEY"      # env var to read the key from -- never put keys in YAML
    base_url: str = "https://api.openai.com/v1"
    proxy_key_env: Optional[str] = None      # optional: env var holding an HTTP(S) proxy URL, routed
                                              # through httpx.Client(proxy=...)
                                              # None (default) means no proxy -- direct connection
    # Model per pipeline step, fixed in the config instead of switched mid-run
    # (laudo pt_aneel_rag, crítica 9). Keys: STEP_NAMES plus "extraction"
    # (corpus_extraction) and "grounding_filter" (filter_grounded_triplets);
    # a step not listed uses `model`. Same provider and settings for every step.
    stage_models: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid = (*STEP_NAMES, *SCRIPT_STAGES)
        unknown = set(self.stage_models or {}) - set(valid)
        if unknown:
            raise ValueError(f"llm.stage_models: unknown step(s) {sorted(unknown)}; valid: {list(valid)}")
        self.stage_models = {k: str(v) for k, v in (self.stage_models or {}).items() if v}


@dataclass
class EmbeddingConfig:
    contriever_model: str = "facebook/contriever"
    device: Optional[str] = None
    embed_batch_size: int = 64
    pooling: Optional[str] = None            # mean | cls | last_token; None = per-model default
    prefix: Optional[str] = None             # text prefix; None = per-model default, "" = none


@dataclass
class ExtractionConfig:
    """Document splitting for the text extractor. The orchestrated pipeline
    reads triplets that have already been extracted; these fields are read by
    scripts.benchmarks.mine.extract_triplets. max_chars <= 0 leaves each
    document as a single LLM call, which is what the English benchmarks use."""
    max_chars: int = 0
    overlap_chars: int = 400
    max_parallel_workers: int = 1  # concurrent LLM calls over windows; 1 = sequential
    # Structural windows holding a table chunk (src.ontodisco.chunking.to_corpus):
    # a smaller budget, since tables yield the densest output. None or <= 0: no
    # separate limit (table windows use max_chars like the others).
    table_max_chars: Optional[int] = None
    # "legacy": prompt_1_with_types_and_qualifiers (current behaviour);
    # "normativo": prompt_normativo with tipo_enunciado and a closed qualifier vocabulary
    # (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2 step 3).
    mode: str = "legacy"


@dataclass
class ProvenanceConfig:
    """Per-device provenance (§4.2 step 1). Off by default: the legacy corpus and
    output are unchanged. On, to_corpus marks each chunk with [[Dn]] and every triple
    gets ``dispositivo`` (chunk_id), ``dispositivo_origem`` and chunk offsets."""
    per_dispositivo: bool = False
    # §4.2 step 2: each chunk's resolved remissões (chunker.remissoes) and hierarquia go to the
    # window meta and Context; the extraction resolves bare references with them.
    remissoes: bool = False
    # D12: resolve bare references in the triples with the chunker's remissões (remissoes.aplicar_remissoes),
    # WITHOUT the Context line: the extraction prompt and the window count stay as they were.
    resolver_remissoes: bool = False
    # D12: export_kg_formats links occurrences to Work/Expression (--obra-expressao) by default for runs
    # whose config turns this on.
    obra_expressao: bool = False


@dataclass
class TypeCanonicalizationConfig:
    hac_threshold: float = 0.75
    relation_context_top_k: int = 5
    max_merge_rounds: int = 5          # embed->cluster->LLM-verify passes; stops early once a
                                        # round produces no further reduction (dedup_base.deduplicate_with_rounds)
    max_parallel_workers: int = 8      # thread pool size for concurrent LLM cluster verification
    max_cluster_size: int = 40         # clusters over this size are split into sub-batches + stitched
                                        # back together, instead of one oversized LLM call (dedup_base.verify_clusters_with_llm)
    min_round_reduction: float = 0.0   # stop rounds once one merges less than this fraction of the pool
    # Label pairs traced through every dedup round at INFO (cosine, cluster,
    # verdict), to explain a missed merge -- e.g. [[norma, ato normativo]].
    probe_pairs: list = field(default_factory=list)


@dataclass
class RelationCanonicalizationConfig:
    similarity_threshold: float = 0.75
    max_merge_rounds: int = 5
    max_parallel_workers: int = 8
    max_cluster_size: int = 40
    min_round_reduction: float = 0.0


@dataclass
class CanonicalizationConfig:
    """§4.2 step 5 (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md). All off: legacy behaviour.
    definitions: embed each relation form with an LLM definition (EDC) before clustering.
    veto: deterministic split of canonical relations that mix modality, polarity or direction
          (src/ontodisco/normative/veto_canonico.py), then the regência join; applied after relation_dedup.
    qualificadores: map free qualifier labels to the closed vocabulary of the normative schema;
          the extracted label is kept in qualifier["relation_original"]."""
    definitions: bool = False
    veto: bool = False
    qualificadores: bool = False


@dataclass
class EntityCanonicalizationConfig:
    similarity_threshold: float = 0.85
    max_merge_rounds: int = 5
    max_parallel_workers: int = 8      # thread pool size for concurrent LLM cluster verification
    max_cluster_size: int = 40
    min_round_reduction: float = 0.0   # stop a partition's rounds once one merges less than this fraction
    # Stage C (cross-type reconciliation): buckets run concurrently; rounds and
    # LLM workers can differ from Stage A/B (None = same as above).
    stage_c_bucket_workers: int = 4
    stage_c_max_merge_rounds: Optional[int] = 2
    stage_c_max_workers: Optional[int] = None
    # Text embedded per entity: label_type | label | label_bracket
    # (entity_dedup.entity_embedding_text). Calibrate before changing.
    embedding_text: str = "label_type"
    literals_bypass: bool = True       # typed values skip entity dedup (literals.is_literal_entity)
    # §4.2 step 6: a seed file with an ``entidades:`` list (src/ontodisco/normative/ancoras.py). Its anchored
    # surface forms are moved into one canonical entity per anchor after entity dedup. None = off.
    seed_anchors_path: Optional[str] = None


@dataclass
class PipelineConfig:
    corpus_id: str = "my_corpus"
    # Relative paths are resolved with paths.resolve() (repo root / AUTOONTIC_*_DIR), never the cwd.
    input_path: str = ""                     # JSONL file of raw triplets
    output_dir: str = ""                     # "" = output/runs/<corpus_id> (paths.run_dir)
    include_qualifiers: bool = True           # fold each triplet's qualifiers into the ONTOLOGY, not just
                                               # the graph: qualifier object_types enter T*, qualifier
                                               # predicates enter R*, qualifier (object, object_type)
                                               # pairs enter the entity vocabulary. Requires the
                                               # extraction prompt's qualifier naming rules (which keep
                                               # qualifier values atomic)
    language: str = "en"  # Preferred language for bundled prompts.

    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    type_canonicalization: TypeCanonicalizationConfig = field(default_factory=TypeCanonicalizationConfig)
    relation_canonicalization: RelationCanonicalizationConfig = field(default_factory=RelationCanonicalizationConfig)
    canonicalization: CanonicalizationConfig = field(default_factory=CanonicalizationConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    entity_canonicalization: EntityCanonicalizationConfig = field(default_factory=EntityCanonicalizationConfig)
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)


def config_from_dict(cls, data: dict):
    """Build a dataclass from a dict, ignoring unknown keys (with a warning)
    and leaving the dataclass's own defaults for any keys that are absent."""
    valid_fields = {f.name for f in fields(cls)}
    unknown = set(data) - valid_fields
    if unknown:
        logger.warning("Ignoring unknown config keys for %s: %s", cls.__name__, sorted(unknown))
    return cls(**{k: v for k, v in data.items() if k in valid_fields})


_from_dict = config_from_dict


def load_config(path: str | Path) -> PipelineConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return PipelineConfig(
        corpus_id=raw.get("corpus_id", PipelineConfig.corpus_id),
        input_path=raw.get("input_path", ""),
        output_dir=raw.get("output_dir", PipelineConfig.output_dir),
        include_qualifiers=raw.get("include_qualifiers", PipelineConfig.include_qualifiers),
        language=raw.get("language", PipelineConfig.language),
        llm=_from_dict(LLMConfig, raw.get("llm", {})),
        embedding=_from_dict(EmbeddingConfig, raw.get("embedding", {})),
        extraction=_from_dict(ExtractionConfig, raw.get("extraction", {})),
        provenance=_from_dict(ProvenanceConfig, raw.get("provenance", {})),
        type_canonicalization=_from_dict(TypeCanonicalizationConfig, raw.get("type_canonicalization", {})),
        relation_canonicalization=_from_dict(RelationCanonicalizationConfig, raw.get("relation_canonicalization", {})),
        canonicalization=_from_dict(CanonicalizationConfig, raw.get("canonicalization", {})),
        hierarchy=_from_dict(HierarchyConfig, raw.get("hierarchy", {})),
        entity_canonicalization=_from_dict(EntityCanonicalizationConfig, raw.get("entity_canonicalization", {})),
        constraints=_from_dict(ConstraintConfig, raw.get("constraints", {})),
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Input loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_triplets(path: str | Path) -> list[dict]:
    """Load raw triplets from a JSONL file (one triplet dict per line, with
    at least subject/subject_type/relation/object/object_type keys)."""
    triplets: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                triplets.append(json.loads(line))
    logger.info("Loaded %d triplets from %s", len(triplets), path)
    return triplets


def load_seed_roots(path: str | Path, _chain: tuple = ()) -> list:
    """Load a seed hierarchy (hierarchy_induction.HierarchyConfig.seed_roots'
    shape -- a flat list of labels, or nested {"label", "children"} dicts)
    from a standalone YAML file, so a reusable seed ontology like DOLCE
    (configs/seeds/dolce.yaml) doesn't have to be duplicated inline in every
    pipeline config that wants it. Accepts either a file whose top-level
    content IS the list, or one that wraps it under a `seed_roots:` key
    (matching how the same structure is written inline under `hierarchy:`
    in a pipeline config) -- the latter is the documented/recommended form,
    since it self-labels the file's contents.

    A domain seed can build on another one instead of copying it:
    ``extends: dolce_pt.yaml`` (relative to this file) loads that tree first,
    and each ``attach: [{under: <label>, children: [...]}]`` entry appends
    children below the node with that label (matched by normalized label);
    an ``aliases: [...]`` key on the entry adds aliases to that node (see
    hierarchy_induction._apply_seed_roots for what an alias does).
    Any ``seed_roots`` in the same file are appended as extra roots."""
    path = Path(path)
    resolved = path.resolve()
    if resolved in _chain:
        cycle = " -> ".join(str(p) for p in (*_chain, resolved))
        raise ValueError(f"Seed 'extends' cycle: {cycle}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        raise ValueError(f"Seed roots file {str(path)!r} must contain a list or a 'seed_roots:' mapping")
    roots = load_seed_roots(path.parent / raw["extends"], (*_chain, resolved)) if raw.get("extends") else []
    for attachment in raw.get("attach") or []:
        target = normalize_label(str(attachment.get("under", "")))
        node = _find_seed_node(roots, target)
        if node is None:
            raise ValueError(f"{path}: attach target {attachment.get('under')!r} not found in the seed tree")
        node.setdefault("children", []).extend(attachment.get("children") or [])
        if attachment.get("aliases"):
            extra = attachment["aliases"]
            current = node.get("aliases") or []
            node["aliases"] = ([current] if isinstance(current, str) else list(current)) + (
                [extra] if isinstance(extra, str) else list(extra))
    return roots + list(raw.get("seed_roots") or [])


def _find_seed_node(items: list, norm_label: str) -> dict | None:
    for item in items:
        if isinstance(item, dict):
            if normalize_label(str(item.get("label", ""))) == norm_label:
                return item
            found = _find_seed_node(item.get("children") or [], norm_label)
            if found is not None:
                return found
    return None


def flatten_seed_labels(seed_roots: list) -> set[str]:
    """Every label appearing anywhere in a seed_roots tree (root or nested
    child), normalized. This is the only reliable way to recognize a "seed
    node" downstream: hierarchy_induction._reparent drops any is_seed
    marker when a seed node is later reparented (a real, observed outcome --
    see CLAUDE.md's known limitation on pinned roots), and a seed label that
    matched an existing T* type never enters hierarchy_result.synthesized_types
    at all. Label text survives both cases, since it's never rewritten."""
    labels: set[str] = set()

    def _walk(items: list) -> None:
        for item in items:
            if isinstance(item, str):
                labels.add(normalize_label(item))
            elif isinstance(item, dict):
                label = item.get("label")
                if label:
                    labels.add(normalize_label(label))
                # An alias adopts a corpus type, whose own label is what the
                # hierarchy carries for that seed node.
                raw_aliases = item.get("aliases") or []
                for alias in [raw_aliases] if isinstance(raw_aliases, str) else raw_aliases:
                    labels.add(normalize_label(str(alias)))
                _walk(item.get("children") or [])

    _walk(seed_roots or [])
    return labels


def load_seed_labels_for_run(run_dir: str | Path) -> set[str]:
    """Normalized seed-ontology labels for an already-completed run, read
    from its frozen run_metadata.json config dump rather than the live
    configs/seeds/*.yaml file (which may have moved, changed, or been
    deleted since that run finished -- run_metadata.json's config.hierarchy.
    seed_roots is always the fully-resolved tree the run actually used, per
    run_pipeline()'s own seed-resolution-before-metadata-write ordering).
    Empty set if the run wasn't seeded, or run_metadata.json is missing or
    unreadable."""
    meta_path = Path(run_dir) / "run_metadata.json"
    if not meta_path.exists():
        return set()
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    seed_roots = (meta.get("config") or {}).get("hierarchy", {}).get("seed_roots") or []
    return flatten_seed_labels(seed_roots)


# ═══════════════════════════════════════════════════════════════════════════════
#  Checkpointing
# ═══════════════════════════════════════════════════════════════════════════════

# Checkpoint I/O lives in core.checkpoints (the public API for scripts and the webapp);
# these internal names keep the pipeline's call sites and older imports working.
_RUN_DIR_RE = checkpoints.RUN_DIR_RE
_existing_run_numbers = checkpoints.run_numbers
_checkpoint_path = checkpoints.path
_save_checkpoint = checkpoints.save
_load_checkpoint = checkpoints.load
_has_checkpoint = checkpoints.has


def _resolve_run_dir(output_dir: Path, *, resume: bool) -> Path:
    return checkpoints.allocate_run_dir(output_dir, resume=resume)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class OntoDiscoResult:
    relation_vocab: RelationDeduplicationResult   # subject_types/object_types already resolved to type_ids
    type_vocab: TypeDeduplicationResult
    hierarchy_result: HierarchyInductionResult
    entity_vocab: EntityDeduplicationResult
    constraints: list[RelationConstraint]
    # None denotes a pre-direction-checkpoint run; {} denotes a classified
    # run with no resolvable triplets.
    direction_by_relation: Optional[dict[str, dict[str, str]]] = None


def resolve_output_dir(config: PipelineConfig) -> Path:
    """Where this config's runs live: ``output_dir`` via paths.resolve(), or
    ``output/runs/<corpus_id>`` when the config leaves it empty."""
    return paths.resolve(config.output_dir) if config.output_dir else paths.run_dir(config.corpus_id)


def run_pipeline(config: PipelineConfig, *, resume: bool = False) -> OntoDiscoResult:
    output_dir = resolve_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = _resolve_run_dir(output_dir, resume=resume)
    if resume:
        warn_if_llm_changed(run_dir, config)
    _write_llm_stamp(run_dir, config)
    from src.ontodisco.llm.usage_gate import USAGE_GATE
    USAGE_GATE.reset()  # a previous run in this process may have exhausted it
    start_time = datetime.now(timezone.utc)

    # One client per distinct model (llm.stage_models); a step not listed
    # there shares the default client.
    extractors: dict[str, LLMTripletExtractor] = {}

    def _stage_llm(stage: str) -> LLMTripletExtractor:
        model = stage_model(config.llm, stage)
        if model not in extractors:
            extractors[model] = LLMTripletExtractor(**llm_client_kwargs(config, model=model))
        if model != config.llm.model:
            logger.info("Step %s uses model %s (llm.stage_models)", stage, model)
        return extractors[model]

    triplets = load_triplets(paths.resolve(config.input_path))
    step_durations: dict[str, float] = {}
    token_usage_by_step: dict[str, dict] = {}

    # Resolve an external seed-ontology file (if any) before hierarchy induction runs
    if config.hierarchy.seed_roots_path:
        if config.hierarchy.seed_roots:
            logger.warning(
                "hierarchy.seed_roots_path is set; ignoring the %d inline seed_roots "
                "entry/entries already present in hierarchy.seed_roots",
                len(config.hierarchy.seed_roots),
            )
        config.hierarchy.seed_roots = load_seed_roots(paths.resolve(config.hierarchy.seed_roots_path))
        logger.info(
            "Loaded %d top-level seed root(s) from %s",
            len(config.hierarchy.seed_roots), config.hierarchy.seed_roots_path,
        )

    # ── Step: Relation Canonicalization ───────────────────────────────────────
    # Checkpointed in its RAW (pre-type-map-resolution) form deliberately --
    # see update_relation_type_map() below for why.
    t0 = time.monotonic()
    llm_extractor = _stage_llm("relation_dedup")
    usage0 = llm_extractor.get_usage_snapshot()
    if config.canonicalization.qualificadores:
        triplets = canonizar_qualificadores(triplets)
    if resume and _has_checkpoint(run_dir, "relation_dedup"):
        relation_vocab = _load_checkpoint(run_dir, "relation_dedup")
    else:
        logger.info("=== Step: Relation Canonicalization ===")
        definitions = None
        if config.canonicalization.definitions:
            from src.ontodisco.normative.definicoes import gerar_definicoes, tipos_por_relacao
            from src.ontodisco.dedup.relation_dedup import collect_relation_surface_forms

            forms = collect_relation_surface_forms(triplets, include_qualifiers=config.include_qualifiers)
            definitions = gerar_definicoes(forms, tipos_por_relacao(triplets), llm_extractor,
                                           cache_path=run_dir / "relation_definitions.json")
        relation_vocab = deduplicate_relations(
            triplets=triplets,
            llm_extractor=llm_extractor,
            contriever_model=config.embedding.contriever_model,
            embedding_pooling=config.embedding.pooling,
            embedding_prefix=config.embedding.prefix,
            similarity_threshold=config.relation_canonicalization.similarity_threshold,
            embed_batch_size=config.embedding.embed_batch_size,
            device=config.embedding.device,
            max_merge_rounds=config.relation_canonicalization.max_merge_rounds,
            min_round_reduction=config.relation_canonicalization.min_round_reduction,
            max_parallel_workers=config.relation_canonicalization.max_parallel_workers,
            max_cluster_size=config.relation_canonicalization.max_cluster_size,
            language=config.language,
            include_qualifiers=config.include_qualifiers,
            definitions=definitions,
        )
        _save_checkpoint(run_dir, "relation_dedup", relation_vocab)
    if config.canonicalization.veto:
        # deterministic: recomputed on resume instead of checkpointed, so the raw dedup stays comparable
        from src.ontodisco.normative.veto_canonico import canonicalizar_relacoes

        relation_vocab, veto_log = canonicalizar_relacoes(relation_vocab)
        (run_dir / "relation_veto.json").write_text(json.dumps(veto_log, ensure_ascii=False, indent=0),
                                                     encoding="utf-8")
    step_durations["relation_dedup"] = time.monotonic() - t0
    token_usage_by_step["relation_dedup"] = _diff_usage(usage0, llm_extractor.get_usage_snapshot())

    # ── Step: Type Canonicalization ───────────────────────────────────────────
    # Always given the relation vocabulary as a disambiguating signal (see
    # module docstring) -- this pipeline never runs it "bare".
    t0 = time.monotonic()
    llm_extractor = _stage_llm("type_dedup")
    usage0 = llm_extractor.get_usage_snapshot()
    if resume and _has_checkpoint(run_dir, "type_dedup"):
        type_vocab = _load_checkpoint(run_dir, "type_dedup")
    else:
        logger.info("=== Step: Type Canonicalization ===")
        raw_type_labels = _collect_type_surface_forms(
            triplets, include_qualifiers=config.include_qualifiers,
        )
        type_vocab = deduplicate_types(
            raw_type_labels=raw_type_labels,
            llm_extractor=llm_extractor,
            contriever_model=config.embedding.contriever_model,
            embedding_pooling=config.embedding.pooling,
            embedding_prefix=config.embedding.prefix,
            hac_threshold=config.type_canonicalization.hac_threshold,
            embed_batch_size=config.embedding.embed_batch_size,
            device=config.embedding.device,
            relation_result=relation_vocab,
            relation_context_top_k=config.type_canonicalization.relation_context_top_k,
            max_merge_rounds=config.type_canonicalization.max_merge_rounds,
            min_round_reduction=config.type_canonicalization.min_round_reduction,
            max_parallel_workers=config.type_canonicalization.max_parallel_workers,
            max_cluster_size=config.type_canonicalization.max_cluster_size,
            language=config.language,
            probe_pairs=[tuple(p) for p in config.type_canonicalization.probe_pairs if len(p) == 2],
        )
        _save_checkpoint(run_dir, "type_dedup", type_vocab)
    step_durations["type_dedup"] = time.monotonic() - t0
    token_usage_by_step["type_dedup"] = _diff_usage(usage0, llm_extractor.get_usage_snapshot())

    # ── Bridge: resolve relation_vocab's subject_types/object_types to type_ids ──
    # Deliberately NOT its own checkpoint: it mutates relation_vocab in place,
    # and update_relation_type_map() is not idempotent -- calling it twice on
    # an already-resolved relation_vocab would look up type_ids as if they
    # were raw surface forms and silently wipe subject_types/object_types to
    # empty sets. Always re-derive it fresh, in-process, from the RAW
    # relation_vocab checkpoint + the type_vocab checkpoint; it's a pure
    # lookup with no LLM calls, so re-running it costs nothing.
    relation_vocab = update_relation_type_map(relation_vocab, type_vocab)

    # ── Step: Hierarchy Induction ─────────────────────────────────────────────
    t0 = time.monotonic()
    llm_extractor = _stage_llm("hierarchy_induction")
    usage0 = llm_extractor.get_usage_snapshot()
    if resume and _has_checkpoint(run_dir, "hierarchy_induction"):
        hierarchy_result = _load_checkpoint(run_dir, "hierarchy_induction")
        check_hierarchy_seed(run_dir, config)
    elif config.hierarchy.skip:
        logger.info("=== Step: Hierarchy Induction SKIPPED (ablation: config.hierarchy.skip=True) ===")
        hierarchy_result = flat_hierarchy_result(list(type_vocab.items.keys()))
        _save_checkpoint(run_dir, "hierarchy_induction", hierarchy_result)
    else:
        logger.info("=== Step: Hierarchy Induction ===")
        hierarchy_result = induce_hierarchy(
            type_vocab, relation_vocab, llm_extractor, triplets,
            contriever_model=config.embedding.contriever_model,
            embedding_pooling=config.embedding.pooling,
            embedding_prefix=config.embedding.prefix,
            device=config.embedding.device,
            config=config.hierarchy,
            language=config.language,
            progress_path=run_dir / "hierarchy_induction.progress.pkl",
        )
        _save_checkpoint(run_dir, "hierarchy_induction", hierarchy_result)
        _write_hierarchy_seed(run_dir, config)
        (run_dir / "hierarchy_induction.progress.pkl").unlink(missing_ok=True)
    step_durations["hierarchy_induction"] = time.monotonic() - t0
    token_usage_by_step["hierarchy_induction"] = _diff_usage(usage0, llm_extractor.get_usage_snapshot())

    # ── Bridge: fold hierarchy induction's synthesized types into type_vocab ──
    # Same rationale/pattern as update_relation_type_map above: cheap, pure,
    # idempotent, so always re-derive it rather than checkpoint it on its
    # own. Must run before entity_dedup/constraints so both see verbalized
    # labels for synthesized parent types, not just their raw type_ids.
    type_vocab = _merge_synthesized_types_into_vocab(type_vocab, hierarchy_result)

    # ── Step: Entity Deduplication + Class Assignment ─────────────────────────
    # Runs LAST, after the type hierarchy exists: entity_dedup.py gates
    # candidate merges by shared immediate parent in the induced TypeHierarchy
    # (see its module docstring), and class assignment falls out of using
    # canonical type_ids in the compound labels -- neither is available until
    # both type_dedup and hierarchy_induction have run.
    t0 = time.monotonic()
    llm_extractor = _stage_llm("entity_dedup")
    usage0 = llm_extractor.get_usage_snapshot()
    if resume and _has_checkpoint(run_dir, "entity_dedup"):
        entity_vocab = _load_checkpoint(run_dir, "entity_dedup")
    else:
        logger.info("=== Step: Entity Deduplication ===")
        entity_vocab = deduplicate_entities(
            triplets=triplets,
            type_vocab=type_vocab,
            hierarchy=hierarchy_result.hierarchy,
            llm_extractor=llm_extractor,
            contriever_model=config.embedding.contriever_model,
            embedding_pooling=config.embedding.pooling,
            embedding_prefix=config.embedding.prefix,
            similarity_threshold=config.entity_canonicalization.similarity_threshold,
            embed_batch_size=config.embedding.embed_batch_size,
            device=config.embedding.device,
            max_merge_rounds=config.entity_canonicalization.max_merge_rounds,
            max_parallel_workers=config.entity_canonicalization.max_parallel_workers,
            max_cluster_size=config.entity_canonicalization.max_cluster_size,
            include_qualifiers=config.include_qualifiers,
            min_round_reduction=config.entity_canonicalization.min_round_reduction,
            progress_path=run_dir / "entity_dedup.progress.pkl",
            stage_c_bucket_workers=config.entity_canonicalization.stage_c_bucket_workers,
            stage_c_max_merge_rounds=config.entity_canonicalization.stage_c_max_merge_rounds,
            stage_c_max_workers=config.entity_canonicalization.stage_c_max_workers,
            embedding_text=config.entity_canonicalization.embedding_text,
            literals_bypass=config.entity_canonicalization.literals_bypass,
        )
        _save_checkpoint(run_dir, "entity_dedup", entity_vocab)
        (run_dir / "entity_dedup.progress.pkl").unlink(missing_ok=True)
    if config.entity_canonicalization.seed_anchors_path:
        from src.ontodisco.normative.ancoras import aplicar_ancoras, carregar_ancoras
        entity_vocab, anchor_log = aplicar_ancoras(
            entity_vocab, carregar_ancoras(paths.resolve(config.entity_canonicalization.seed_anchors_path)))
        (run_dir / "entity_anchors.json").write_text(
            json.dumps(anchor_log, ensure_ascii=False, indent=1), encoding="utf-8")
    step_durations["entity_dedup"] = time.monotonic() - t0
    token_usage_by_step["entity_dedup"] = _diff_usage(usage0, llm_extractor.get_usage_snapshot())

    # ── Step: Domain/Range Constraint Induction ───────────────────────────────
    # Doesn't depend on entity_dedup's output at all (see module docstring) --
    # ordered last only because it's the remaining orchestrated step. Needs
    # relation_vocab's subject_types/object_types already resolved to type_ids
    # (the update_relation_type_map() bridge above, same precondition
    # hierarchy induction has) and the induced TypeHierarchy for its
    # hierarchy-generalization (LCA) stage.
    t0 = time.monotonic()
    llm_extractor = _stage_llm("constraints")
    usage0 = llm_extractor.get_usage_snapshot()
    if resume and _has_checkpoint(run_dir, "constraints"):
        constraints_result = _load_checkpoint(run_dir, "constraints")
        direction_by_relation = (
            _load_checkpoint(run_dir, "relation_directions")
            if _has_checkpoint(run_dir, "relation_directions") else None
        )
    else:
        logger.info("=== Step: Constraint Induction ===")
        # Direction classification is the only slow part (one LLM call per
        # multi-form relation): persist it periodically so a crash or a
        # usage-limit stop resumes from the relations already classified.
        # A complete relation_directions.pkl (constraints.pkl removed to
        # recompute signatures) is reused too: zero LLM calls in that case.
        known_directions = None
        if resume:
            for name in ("relation_directions_progress", "relation_directions"):
                if _has_checkpoint(run_dir, name):
                    known_directions = _load_checkpoint(run_dir, name)
                    break
        constraints_result, direction_by_relation = induce_constraints(
            triplets=triplets,
            type_vocab=type_vocab,
            relation_vocab=relation_vocab,
            hierarchy=hierarchy_result.hierarchy,
            llm_extractor=llm_extractor,
            config=config.constraints,
            known_directions=known_directions,
            on_direction_progress=lambda partial: _save_checkpoint(
                run_dir, "relation_directions_progress", partial,
            ),
            ceiling_type_ids=(
                seed_ceiling_type_ids(
                    config.hierarchy.seed_roots,
                    {tid: item.canonical_label for tid, item in type_vocab.items.items()},
                )
                if config.constraints.signature_ceiling == "seed_roots" else None
            ),
        )
        # constraints.pkl remains the original list (and completion marker),
        # so a crash between writes cannot look like a completed legacy run.
        # A UUID identifies this run even if copied/moved or its original
        # directory is later reused for an unrelated run_1.
        if not _has_checkpoint(run_dir, "run_uuid"):
            _save_checkpoint(run_dir, "run_uuid", uuid4().hex)
        _save_checkpoint(run_dir, "relation_directions", direction_by_relation)
        _save_checkpoint(run_dir, "constraints", constraints_result)
        _checkpoint_path(run_dir, "relation_directions_progress").unlink(missing_ok=True)
    if config.constraints.enforce:
        from src.ontodisco.hierarchy.constraints import validate_constraints
        validated, enforce_stats = validate_constraints(
            triplets, type_vocab, relation_vocab, hierarchy_result.hierarchy, constraints_result,
            direction_by_relation)
        with open(run_dir / "triplets_validated.jsonl", "w", encoding="utf-8") as f:
            for row in validated:
                f.write(json.dumps(row, ensure_ascii=False) + chr(10))
        (run_dir / "constraints_enforce.json").write_text(json.dumps(enforce_stats), encoding="utf-8")
    step_durations["constraints"] = time.monotonic() - t0
    token_usage_by_step["constraints"] = _diff_usage(usage0, llm_extractor.get_usage_snapshot())

    _write_run_metadata(
        run_dir, config, triplets, relation_vocab, type_vocab, hierarchy_result, entity_vocab,
        constraints_result, step_durations, token_usage_by_step, start_time,
        llm_extractors=list(extractors.values()),
    )

    return OntoDiscoResult(
        relation_vocab=relation_vocab, type_vocab=type_vocab, hierarchy_result=hierarchy_result,
        entity_vocab=entity_vocab, constraints=constraints_result,
        direction_by_relation=direction_by_relation,
    )


def _merge_synthesized_types_into_vocab(
    type_vocab: TypeDeduplicationResult,
    hierarchy_result: HierarchyInductionResult,
) -> TypeDeduplicationResult:
    """Fold each SynthesizedType minted during hierarchy induction into the
    type vocabulary as a real CanonicalType (SynthesizedType's own docstring
    says callers must do this; nothing previously did). Without this, any
    consumer that resolves a type_id to a display label -- constraint
    domain/range signatures land on synthesized parents constantly, since
    that's exactly what LCA over the hierarchy tends to produce -- falls
    back to the raw "type_h0007"-style id instead of its verbalized name.
    Mutates type_vocab in place (same "cheap, idempotent, recompute after
    loading checkpoints" pattern as update_relation_type_map) and returns it."""
    n_label_taken = 0
    for st in hierarchy_result.synthesized_types:
        if st.type_id in type_vocab.items:
            continue
        type_vocab.items[st.type_id] = CanonicalType(
            item_id=st.type_id,
            canonical_label=st.canonical_label,
            surface_forms=[st.canonical_label],
        )
        # NEVER clobber an existing surface_to_id entry. A synthesized label
        # frequently collides with a label already in T* -- hierarchy induction
        # invents exactly the kind of abstract parent ("organism", "process",
        # "outcome") the corpus also mentions literally -- and it can collide
        # with another synthesized label too, since duplicate-label
        # reconciliation there is deliberately confirm-only and
        # leaves genuine duplicates split when profiles are too sparse to judge.

        # The synthesized type stays in `items` either way, so type_id -> label
        # resolution (this function's actual purpose) still works for it.
        norm_label = normalize_label(st.canonical_label)
        if norm_label in type_vocab.surface_to_id:
            n_label_taken += 1
            continue
        type_vocab.surface_to_id[norm_label] = st.type_id
    if n_label_taken:
        logger.info(
            "Folded %d synthesized types into the type vocabulary; %d kept their id->label "
            "entry only, because their label was already claimed (existing type left intact)",
            len(hierarchy_result.synthesized_types), n_label_taken,
        )
    return type_vocab


def _collect_type_surface_forms(triplets: list[dict], *, include_qualifiers: bool = True) -> list[str]:
    """Collect every raw type label the corpus mentions, for Step 2 to canonicalize.

    include_qualifiers also folds each qualifier's own `object_type` into T*.
    Without it a qualifier value's type (e.g. "year" for a "point in time"
    qualifier) never enters the type vocabulary at all, so it can never be
    canonicalized, placed in the hierarchy, or used to type the qualifier
    object as an entity in Step 4 -- the extraction prompt emits the field
    and nothing downstream reads it.
    """
    labels: list[str] = []
    for triplet in triplets:
        for type_key in ("subject_type", "object_type"):
            raw_type = (triplet.get(type_key) or "").strip()
            if raw_type:
                labels.append(raw_type)
        if include_qualifiers:
            for qualifier in (triplet.get("qualifiers") or []):
                if not isinstance(qualifier, dict):
                    continue
                raw_type = (qualifier.get("object_type") or "").strip()
                if raw_type:
                    labels.append(raw_type)
    return labels


def _diff_usage(before: dict, after: dict) -> dict:
    """Per-step token/cost usage: after - before, for the two
    LLMTripletExtractor.get_usage_snapshot() calls bracketing one step. A
    resumed (checkpoint-loaded) step makes no LLM calls, so its diff is
    correctly all zeros rather than omitted."""
    return {key: after[key] - before[key] for key in before}


def _git_state() -> dict | None:
    """Commit, branch and dirty state of the checkout running the pipeline.
    None outside a git checkout; never raises."""
    import subprocess

    repo = Path(__file__).resolve().parents[3]

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              timeout=20, check=True).stdout.strip()
    try:
        changed = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(changed), "changed_files": len(changed)}
    except Exception:
        return None


def _reask_stats(llm_extractor) -> dict | None:
    stats = getattr(llm_extractor, "get_reask_stats", None)
    value = stats() if callable(stats) else None
    return value if isinstance(value, dict) else None


def _sum_reask_stats(llm_extractors) -> dict | None:
    """Re-ask counters added over every per-model client of the run."""
    total: dict | None = None
    for extractor in llm_extractors:
        stats = _reask_stats(extractor)
        if stats is None:
            continue
        total = total or {}
        for key, value in stats.items():
            total[key] = total.get(key, 0) + value
    return total


_HIERARCHY_SEED = "hierarchy_induction.seed.json"


def _write_hierarchy_seed(run_dir: Path, config: "PipelineConfig") -> None:
    """Record which seed the hierarchy checkpoint was built from."""
    from src.ontodisco.hierarchy.hierarchy_induction import seed_fingerprint

    try:
        (run_dir / _HIERARCHY_SEED).write_text(json.dumps(
            {"seed_fingerprint": seed_fingerprint(config.hierarchy.seed_roots),
             "seed_roots_path": config.hierarchy.seed_roots_path}, ensure_ascii=False), encoding="utf-8")
    except OSError as error:
        logger.warning("Could not write %s: %s", run_dir / _HIERARCHY_SEED, error)


def check_hierarchy_seed(run_dir: Path, config: "PipelineConfig") -> str | None:
    """On --resume with a hierarchy checkpoint, say loudly when it was built
    from another seed. It is not recomputed here: entity_dedup and constraints
    were built on it too, so the fix is a fresh run from the hierarchy step."""
    from src.ontodisco.hierarchy.hierarchy_induction import seed_fingerprint

    path = run_dir / _HIERARCHY_SEED
    if not path.exists():
        logger.info("Hierarchy checkpoint has no seed record (%s); seed not verified", path.name)
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8")).get("seed_fingerprint")
    except (OSError, ValueError):
        return None
    current = seed_fingerprint(config.hierarchy.seed_roots)
    if saved and saved != current:
        message = (f"Hierarchy checkpoint in {run_dir} was built from another seed "
                   f"({saved} != {current}). Its seed nodes and aliases are outdated; delete "
                   f"hierarchy_induction.pkl and the later checkpoints (entity_dedup, constraints) "
                   f"to rebuild with the current seed")
        logger.error(message)
        return message
    return None


_LLM_STAMP = "llm_stamp.json"


def _write_llm_stamp(run_dir: Path, config: "PipelineConfig") -> None:
    """Record the LLM when a run (or a resume) starts. run_metadata.json is
    only written at the end, so after a crash or a usage-limit stop -- the
    usual reason to resume -- it does not exist to compare against."""
    try:
        (run_dir / _LLM_STAMP).write_text(json.dumps(
            {"provider": config.llm.provider, "model": config.llm.model, "effort": config.llm.effort,
             "stage_models": {stage: stage_model(config.llm, stage) for stage in STEP_NAMES},
             "started": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False), encoding="utf-8")
    except OSError as error:
        logger.warning("Could not write %s: %s", run_dir / _LLM_STAMP, error)


def warn_if_llm_changed(run_dir: Path, config: "PipelineConfig") -> str | None:
    """On --resume, compare the LLM with the one stamped when this run dir
    last started (else the one in its run_metadata.json). Changing it mid-run
    silently mixes models (and invalidates model-keyed caches) -- laudo
    pt_aneel_rag, crítica 9. A side that was not recorded is not compared."""
    llm: dict = {}
    for name in (_LLM_STAMP, "run_metadata.json"):
        path = run_dir / name
        if not path.exists():
            continue
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        llm = previous if name == _LLM_STAMP else (
            previous.get("llm") or (previous.get("config") or {}).get("llm") or {})
        break
    before = (llm.get("provider"), llm.get("model"))
    now = (config.llm.provider, config.llm.model)
    changes = []
    if any(b is not None and b != n for b, n in zip(before, now)):
        changes.append(f"{before[0]}/{before[1]} -> {now[0]}/{now[1]}")
    # Per step. A stamp or metadata written before stage_models existed ran
    # every step on its `model`. A step whose change is just the default
    # change above is not repeated.
    previous_stages = llm.get("stage_models") or {}
    for stage in STEP_NAMES:
        old_model = previous_stages.get(stage) or before[1]
        new_model = stage_model(config.llm, stage)
        if old_model is None or old_model == new_model:
            continue
        if (old_model, new_model) == (before[1], now[1]):
            continue
        changes.append(f"{stage}: {old_model} -> {new_model}")
    if changes:
        message = (f"LLM changed since the last run in {run_dir}: {'; '.join(changes)}; "
                   f"resumed steps will mix models")
        logger.warning(message)
        return message
    return None


def _write_run_metadata(
    run_dir: Path,
    config: PipelineConfig,
    triplets: list[dict],
    relation_vocab: RelationDeduplicationResult,
    type_vocab: TypeDeduplicationResult,
    hierarchy_result: HierarchyInductionResult,
    entity_vocab: EntityDeduplicationResult,
    constraints_result: list[RelationConstraint],
    step_durations: dict[str, float],
    token_usage_by_step: dict[str, dict],
    start_time: datetime,
    llm_extractors=(),
) -> None:
    end_time = datetime.now(timezone.utc)
    from src.ontodisco.llm.usage_gate import USAGE_GATE, latency_summary
    metadata = {
        "run_id": run_dir.name,
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "corpus_id": config.corpus_id,
        # Code and model that produced this run (laudo pt_aneel_rag, críticas 9 e 10).
        "git": _git_state(),
        "llm": {"provider": config.llm.provider, "model": config.llm.model, "effort": config.llm.effort,
                "stage_models": {stage: stage_model(config.llm, stage) for stage in STEP_NAMES}},
        "llm_latency_seconds": latency_summary(),
        "usage_limit": {"pauses": USAGE_GATE.pauses, "paused_seconds": round(USAGE_GATE.paused_seconds, 1)},
        "cluster_reasks": _sum_reask_stats(llm_extractors),
        "num_triplets": len(triplets),
        "num_canonical_relations": relation_vocab.num_canonical_relations,
        "num_canonical_types": type_vocab.num_canonical_types,
        "num_synthesized_types": len(hierarchy_result.synthesized_types),
        "num_hierarchy_edges": len(hierarchy_result.hierarchy.edges),
        "num_hierarchy_roots": len(hierarchy_result.hierarchy.roots),
        "num_canonical_entities": entity_vocab.num_canonical_entities,
        "num_relation_constraints": len(constraints_result),
        "num_constraints_by_strength": {
            strength: sum(1 for c in constraints_result if c.strength.value == strength)
            for strength in ("hard", "soft", "hint")
        },
        "step_durations_seconds": step_durations,
        # Per-step {prompt_tokens, completion_tokens, total_tokens, cost_usd},
        # computed as a before/after snapshot diff around each step
        "token_usage_by_step": token_usage_by_step,
        # Zero-LLM structural quality metrics (see quality_metrics.py), from the
        # in-memory step outputs. Graph metrics need an exported kg-gen graph
        # and are absent here -- run quality_metrics.py --graph for those.
        "quality_metrics": compute_metrics(
            type_vocab=type_vocab,
            relation_vocab=relation_vocab,
            entity_vocab=entity_vocab,
            hierarchy_result=hierarchy_result,
            constraints=constraints_result,
        ),
        # Full resolved config, so the run is reproducible from this file.
        # api_key_env only records which env var was read, never the key.
        "config": asdict(config),
    }
    path = run_dir / "run_metadata.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Run metadata written: %s", path)


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    from src.ontodisco.logging_config import add_log_argument, configure_logging, log_path

    parser = argparse.ArgumentParser(description="Run the ontology discovery pipeline")
    parser.add_argument("--config", required=True, help="Path to a pipeline YAML config")
    parser.add_argument("--resume", action="store_true", help="Skip steps with an existing checkpoint")
    add_log_argument(parser, "pipeline")
    args = parser.parse_args()

    pipeline_config = load_config(args.config)
    configure_logging(log_file=log_path(args.log, pipeline_config.corpus_id, "pipeline"))
    run_pipeline(pipeline_config, resume=args.resume)
