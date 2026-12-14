"""Export a checkpointed run to ontology.ttl and graph.cypher (no model calls).

    python -m scripts.export.export_kg_formats --output-dir output/runs/pt --run 1 \
        --triplets data/processed/pt/triplets.jsonl

Omit --triplets for a schema/vocabulary export; --schema-only also drops the
individuals, and --no-occurrences keeps facts but drops provenance nodes.
Labels carry --lang (default pt) and merged surface forms become
skos:altLabel. --format xml|json-ld|nt also writes ontology.owl/.jsonld/.nt
(rdflib re-serialization of the Turtle). --typed-literals turns
objects that are whole Portuguese values (dates, amounts, durations; see
src/ontodisco/core/literals.py) and are never a subject into XSD-typed values of
an owl:DatatypeProperty (Turtle) or node properties (Cypher), instead of
individuals. Constraints retain their
joint (relation, domain, range) signature and strength. OWL domain/range
axioms are marginal unions of the hard/soft classes, not validation rules.
An Occurrence records source metadata and qualifiers separately from the
deduplicated fact. Uncertain orientations are evidence, not directed facts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
import logging
import os
import re
from pathlib import Path

from scripts.export.export_refined_triplets import _entity_block
from src.ontodisco.graph.kg_graph import entity_label, resolve_relation_id
from src.ontodisco.dedup.entity_dedup import _parse_compound
from src.ontodisco.core.literals import TypedLiteral, parse_literal
from src.ontodisco.core import checkpoints
from src.ontodisco.core.pipeline import load_seed_labels_for_run, load_triplets
from src.ontodisco.dedup.dedup_base import normalize_label
from src.ontodisco.paths import RUNS_DIR

logger = logging.getLogger(__name__)

_BASE = "https://autoontic.local/"
_PREFIX = {
    "Class": "cls", "Relation": "rel", "Entity": "ent",
    "Occurrence": "occ", "Qualifier": "qual", "Signature": "sig", "DataRelation": "drel",
    "Work": "obra", "Expression": "expr",
}
# RDF schema vocabulary, separate from the per-run instances below.
_ANNOTATIONS = (
    "seed", "synthesized", "signature", "domain", "range", "strength", "support",
    "total", "pcaConfidence", "hintDomain", "hintRange", "direction", "rawRelation",
    "rawSubject", "rawObject", "sourceJson", "qualifier", "position", "rawObjectType",
    "rawJson", "subject", "predicate", "object", "objectType",
    "rawSubjectValue", "rawObjectValue", "objectValue", "unit",
)
# declared only when the graph has Work/Expression nodes, so the default export is unchanged
_VERSION_ANNOTATIONS = ("expression", "realizes", "dataVersao", "statusVigencia", "documento", "ultimaExpressao",
                        "substituidaPor")


# ───────────── Work / Expression (FRBR-like), §4.2 step 3 ─────────────
# doc ids of src/ontodisco/chunking: REN_1000_2021-12-07, PRODIST_M03_r10_2018-12-28,
# PRORET_S8.1_v2.0_2016-03-28. The Work is the act or module; the Expression is one dated
# version of it (a PRODIST revision, a PRORET version, a REN as published).
_DOC_ID = re.compile(
    r"^(?:(?P<ren>REN)_(?P<num>\d+)"
    r"|PRODIST_M(?P<mod>\d+)_r(?P<rev>\d+)"
    r"|PRORET_S(?P<sub>[\d.]+)_v(?P<ver>[\d.]+))"
    r"(?:-ret(?P<ret>\d+))?"
    r"_(?P<data>\d{4}-\d{2}-\d{2})$")


def obra_expressao(doc_id: str) -> tuple[str, str] | None:
    """(Work id, Expression id) of a corpus doc id; None for an id outside the grammar.
    Window suffixes of the dev corpus ("…@8") are ignored."""
    m = _DOC_ID.match(doc_id.split("@", 1)[0])
    if not m:
        return None
    data = m["data"]
    ret = f"/ret_{int(m['ret'])}" if m["ret"] else ""  # a retificação is its own Expression
    if m["ren"]:
        obra = f"ren/{data[:4]}/{int(m['num'])}"
        return obra, f"{obra}{ret}@{data}"
    if m["mod"]:
        obra = f"prodist/mod_{int(m['mod'])}"
        return obra, f"{obra}/rev_{int(m['rev'])}{ret}@{data}"
    obra = "proret/sub_" + m["sub"].replace(".", "_")
    return obra, f"{obra}/v_{m['ver'].replace('.', '_')}{ret}@{data}"


def _link_versions(g: "_Graph") -> int:
    """Occurrence -expression-> Expression -realizes-> Work, from each occurrence's source doc id.
    Returns the number of occurrences linked."""
    linked, realized = 0, {}
    for ref, props in list(g.nodes.items()):
        if ref[0] != "Occurrence":
            continue
        src = json.loads(props.get("sourceJson") or "{}")
        doc = src.get("source_essay_id") or src.get("source_doc_id") or ""
        ids = obra_expressao(str(doc))
        if not ids:
            continue
        obra, expr = ids
        g.node("Work", obra, label=obra)
        e = g.node("Expression", expr, label=expr, documento=str(doc).split("@", 1)[0], dataVersao=expr[-10:])
        status = src.get("source_status_vigencia")
        if isinstance(status, str):
            g.nodes[e]["statusVigencia"] = status
        if e not in realized:
            realized[e] = obra
            g.link(e, "realizes", ("Work", obra))
        g.link(ref, "expression", e)
        linked += 1
    # [Decisão] the corpus marks every revision "vigente"; the latest Expression of each Work
    # *present in this graph* is flagged, without overwriting statusVigencia
    latest = {}
    for e, obra in realized.items():
        if obra not in latest or e[1].rsplit("@", 1)[1] > latest[obra][1].rsplit("@", 1)[1]:
            latest[obra] = e
    for e in realized:
        g.nodes[e]["ultimaExpressao"] = e in latest.values()
    # §4.2 step 4: each Expression points to the next one of its Work present in the graph
    by_work = defaultdict(list)
    for e, obra in realized.items():
        by_work[obra].append(e)
    for exprs in by_work.values():
        exprs.sort(key=lambda e: (e[1].rsplit("@", 1)[1], e[1]))
        for older, newer in zip(exprs, exprs[1:]):
            g.link(older, "substituidaPor", newer)
    return linked


# D05 (provisional rule). A "revoga" occurrence whose object names a WHOLE act ("Resolução Normativa ANEEL
# nº 414"), with no device ("art.", "inciso", "§", "item", "anexo"), revokes that REN. "revogado por" is NOT
# used: in REN 1.000 it marks devices of REN 1.000 revoked by later acts, not the whole act.
_REN_INTEIRA = re.compile(r"^\s*(?:a\s+)?(?:resolu[cç][aã]o\s+normativa|ren)\b(?:\s+aneel)?\s*"
                          r"(?:n[ºo°.]*\s*)?(?P<num>\d{1,2}\.\d{3}|\d{1,4})"
                          r"(?:\s*,\s*de\s+[^,;]*|/(?P<ano>\d{4}))?\s*\.?\s*$",
                          re.IGNORECASE)
_DISPOSITIVO = re.compile(r"\b(?:art\.?|artigo|inciso|par[aá]grafo|item|anexo|al[ií]nea|cap[ií]tulo)\b|§",
                          re.IGNORECASE)


def revogacoes(statements) -> dict[int, str]:
    """REN number -> doc id of the revoking act, from extracted "revoga" occurrences (D05)."""
    out: dict[int, str] = {}
    for st in statements or ():
        rel = (st.get("raw_relation") or "").strip().lower()
        obj = st.get("raw_object") or ""
        doc = str((st.get("source") or {}).get("source_essay_id") or "").split("@", 1)[0]
        if rel != "revoga" or not doc.startswith("REN_") or _DISPOSITIVO.search(obj):
            continue
        m = _REN_INTEIRA.match(obj)
        if m:
            out.setdefault(int(m["num"].replace(".", "")), doc)
    return out


def vigencia_derivada(g: "_Graph", revogadas: dict[int, str]) -> dict:
    """D05: ``statusVigenciaDerivado`` + ``vigenciaOrigem: "derivada"`` on every Expression, never touching
    ``statusVigencia``. PRODIST/PRORET (and REN retificações): the latest Expression of its Work is
    "vigente", earlier ones "substituída". REN: "revogada" when an extracted "revoga" names it, else the
    same latest/earlier rule. Revoked RENs outside the graph are counted, not invented as nodes."""
    stats = Counter()
    nums = {}
    for ref, props in g.nodes.items():
        if ref[0] != "Expression":
            continue
        status = "vigente" if props.get("ultimaExpressao") else "substituída"
        m = re.match(r"ren/\d{4}/(\d+)", ref[1])
        if m:
            nums[int(m[1])] = True
            if int(m[1]) in revogadas:
                status = "revogada"
                props["revogadaPor"] = revogadas[int(m[1])]
        props["statusVigenciaDerivado"] = status
        props["vigenciaOrigem"] = "derivada"
        stats[status] += 1
    stats["revogacoes_extraidas"] = len(revogadas)
    stats["revogadas_fora_do_grafo"] = sum(n not in nums for n in revogadas)
    return dict(stats)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def run_scope(run_dir: Path) -> str:
    """Portable identity for new runs. For legacy trees only, key by the
    canonical checkpoint directory, not the output filenames or mutable
    metadata. Moving a legacy tree gives it a new scope.
    """
    if checkpoints.has(run_dir, "run_uuid"):
        return checkpoints.load(run_dir, "run_uuid")
    return _digest(os.path.normcase(str(run_dir.resolve())))


def _local(value: str) -> str:
    # Injective UTF-8 percent encoding, also valid at the start/end of a PN_LOCAL.
    return "".join(chr(b) if b < 128 and (chr(b).isalnum() or b == 95) else f"%{b:02X}"
                   for b in str(value).encode("utf-8"))


def _quoted(value, quote: str) -> str:
    escapes = {quote: "\\" + quote, "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
    return quote + "".join(
        escapes[c] if c in escapes else f"\\u{ord(c):04X}"
        if ord(c) < 32 or 127 <= ord(c) <= 159 or c in "\u2028\u2029" else c
        for c in str(value)
    ) + quote


def turtle_string(value: str) -> str:
    return _quoted(value, '"')


def cypher_string(value: str) -> str:
    return _quoted(value, "'")


def type_labels(type_vocab, hierarchy_result) -> dict[str, str]:
    labels = {k: v.canonical_label for k, v in type_vocab.items.items()} if type_vocab else {}
    for item in hierarchy_result.synthesized_types if hierarchy_result else ():
        labels.setdefault(item.type_id, item.canonical_label)
    return labels


def relation_labels(relation_vocab) -> dict[str, str]:
    return {k: v.canonical_label for k, v in relation_vocab.items.items()} if relation_vocab else {}


def _seed_ids(labels, hierarchy_result, seed_labels) -> set[str]:
    # A configured seed can reuse an existing corpus class (no type_seed ID).
    # A regroup-minted parent stays invented even if its label collides.
    minted = {s.type_id for s in hierarchy_result.synthesized_types} if hierarchy_result else set()
    ids = {tid for tid, label in labels.items()
           if tid.startswith("type_seed") or (tid not in minted and normalize_label(label) in seed_labels)}
    if hierarchy_result:
        for edge in hierarchy_result.hierarchy.edges:
            if getattr(edge, "is_seed", False):
                ids.update((edge.child_type_id, edge.parent_type_id))
    return ids


def synthesized_lines(hierarchy_result, seed_labels=()) -> list[str]:
    if not hierarchy_result:
        return []
    seeds = _seed_ids(type_labels(None, hierarchy_result), hierarchy_result, seed_labels)
    return [f"{s.type_id}\t{s.canonical_label}\t{s.definition}"
            for s in hierarchy_result.synthesized_types if s.type_id not in seeds]


def _direction(relation, surface, labels):
    normalized = normalize_label(surface)
    if normalized in labels:
        return labels[normalized] if labels[normalized] in ("forward", "inverted") else "unknown"
    # Exact canonical wording is safe even if other aliases might be inverse.
    # A singleton was by definition forward during induction. Never guess from
    # types, linguistic heuristics, or an arbitrary alias of a legacy relation.
    if normalized == normalize_label(relation.canonical_label) or {
        normalize_label(s) for s in relation.surface_forms
    } == {normalized}:
        return "forward"
    return "unknown"


_CORE_FIELDS = {"subject", "subject_type", "relation", "object", "object_type", "qualifiers"}


def _text(row, key):
    value = row.get(key)
    return "" if value is None else str(value).strip()


def resolve_statements(triplets, type_vocab, relation_vocab, entity_vocab,
                       direction_by_relation=None) -> list[dict]:
    """Resolve mentions, retaining one evidence record per complete input row.

    subject_id/object_id are canonical roles, never populated for unknown
    orientation. raw_subject_id/raw_object_id always follow the source row.
    """
    occurrences = []
    duplicates = Counter()
    uncertain = Counter()
    dropped = 0
    for row in triplets:
        raw_relation = _text(row, "relation")
        rid = resolve_relation_id(raw_relation, relation_vocab)
        sid, oid = (
            _entity_block(_text(row, role), _text(row, role + "_type"), type_vocab, entity_vocab)["entity_id"]
            for role in ("subject", "object")
        )
        if not (rid and sid and oid):
            dropped += 1
            continue
        direction = _direction(relation_vocab.items[rid], raw_relation, (direction_by_relation or {}).get(rid, {}))
        roles = {"forward": (sid, oid), "inverted": (oid, sid), "unknown": (None, None)}
        subject_id, object_id = roles[direction]
        if direction == "unknown":
            uncertain[(rid, raw_relation)] += 1
        qualifiers = []
        for q in row.get("qualifiers") or ():
            # Preserve even malformed/partly resolved source qualifiers; no
            # fabricated entity, and no assertion of a qualifier as a base fact.
            qr = q if isinstance(q, dict) else {}
            obj = _entity_block(_text(qr, "object"), _text(qr, "object_type"), type_vocab, entity_vocab)
            qualifiers.append({
                "raw": q, "relation_id": resolve_relation_id(_text(qr, "relation"), relation_vocab),
                "object_id": obj["entity_id"], "type_id": obj["type_id"],
            })
        digest = _digest(row)
        duplicates[digest] += 1
        occurrences.append({
            "occurrence_id": f"{digest}_{duplicates[digest]}", "relation_id": rid,
            "subject_id": subject_id, "object_id": object_id,
            "raw_subject_id": sid, "raw_object_id": oid, "raw_relation": raw_relation,
            "raw_object": row.get("object"),  # D05: read by revogacoes(); not emitted in the graph
            "direction": direction, "source": {k: v for k, v in row.items() if k not in _CORE_FIELDS},
            "qualifiers": qualifiers,
        })
    if uncertain:
        logger.warning("Unknown direction: kept %d occurrence(s) without asserting a canonical fact: %s",
                       sum(uncertain.values()), dict(uncertain))
    if dropped:
        logger.warning("Skipped %d row(s) with unresolved relation or entities", dropped)
    return occurrences


Ref = tuple[str, str]  # node kind, per-run local id


@dataclass
class _Graph:
    nodes: dict[Ref, dict] = field(default_factory=dict)
    edges: list[tuple[Ref, str, Ref]] = field(default_factory=list)
    facts: set[tuple[str, str, str]] = field(default_factory=set)
    # Marginal RDFS axioms and historical hint annotations, in addition to
    # the authoritative joint Signature nodes.
    marginals: dict = field(default_factory=lambda: defaultdict(lambda: defaultdict(set)))
    # (subject entity, relation) -> typed values, for --typed-literals only.
    data_facts: dict = field(default_factory=lambda: defaultdict(list))
    # Merged surface forms other than the label (skos:altLabel / altLabels).
    alt_labels: dict[Ref, list[str]] = field(default_factory=dict)

    def node(self, kind, key, **properties) -> Ref:
        ref = (kind, key)
        self.nodes.setdefault(ref, {}).update(properties)
        return ref

    def link(self, s: Ref, role: str, o: Ref):
        self.edges.append((s, role, o))
        for ref in (s, o):
            if ref not in self.nodes:
                # Legacy vocabularies may lack a hierarchy/constraint-only
                # class. Retain the class and its display fallback in both files.
                self.nodes[ref] = {"label": ref[1]} if ref[0] in ("Relation", "Class") else {}


def literal_entities(entity_vocab, statements, class_labels=None) -> dict[str, TypedLiteral]:
    """Entities whose whole name is a typed value, used as an object, never as a subject.

    Without statements (schema-only export) nothing qualifies, so no entity
    is dropped without a typed value taking its place. A bare number also
    needs a value-like class label (see literals.parse_literal)."""
    if not entity_vocab:
        return {}
    subjects, objects = set(), set()
    for st in statements or ():
        subjects.update(st.get(k) for k in ("subject_id", "raw_subject_id"))
        objects.update(st.get(k) for k in ("object_id", "raw_object_id"))
        objects.update(q.get("object_id") for q in st.get("qualifiers", ()))
    found = {}
    for key in sorted(objects - subjects - {None}):
        entity = entity_vocab.items.get(key)
        if entity is None:
            continue
        type_ids = set(entity.type_ids or ()) | ({entity.primary_type_id} if entity.primary_type_id else set())
        type_text = " ".join((class_labels or {}).get(t, "") for t in sorted(type_ids))
        literal = parse_literal(entity_label(key, entity_vocab), type_text)
        if literal is not None:
            found[key] = literal
    return found


def _alt_labels(label: str, surface_forms, strip_type=False) -> list[str]:
    """Distinct merged surface forms that differ from the label (case/space-insensitive)."""
    seen = {normalize_label(label)}
    out = []
    for form in sorted(surface_forms or ()):
        text = _parse_compound(form)[0] if strip_type else form
        key = normalize_label(text)
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def _build(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements, seed_labels,
           typed_literals=False, occurrences=True, versions=False):
    """occurrences=False keeps the deduplicated facts but drops the Occurrence
    and Qualifier provenance nodes (a much smaller ontology). versions=True links each
    Occurrence to the Expression (dated version) and Work of its source document."""
    g = _build_full(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements,
                    seed_labels, typed_literals)
    if versions:
        if not occurrences:
            logger.warning("--obra-expressao needs occurrences: no Work/Expression nodes without them")
        else:
            logger.info("Linked %d occurrence(s) to a Work/Expression", _link_versions(g))
            logger.info("Vigência derivada (D05): %s", vigencia_derivada(g, revogacoes(statements)))
    vocabs = (("Class", type_vocab, False), ("Relation", relation_vocab, False), ("Entity", entity_vocab, True))
    for kind, vocab, strip in vocabs:
        for key, item in (vocab.items.items() if vocab else ()):
            ref = (kind, key)
            if ref in g.nodes:
                label = g.nodes[ref].get("label") or g.nodes[ref].get("name") or item.canonical_label
                if alts := _alt_labels(label, item.surface_forms, strip):
                    g.alt_labels[ref] = alts
    if not occurrences:
        drop = {ref for ref in g.nodes if ref[0] in ("Occurrence", "Qualifier")}
        for ref in drop:
            del g.nodes[ref]
        g.edges = [e for e in g.edges if e[0] not in drop and e[2] not in drop]
    return g


def _build_full(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints, statements, seed_labels,
                typed_literals=False):
    g = _Graph()
    labels = type_labels(type_vocab, hierarchy_result)
    literals = literal_entities(entity_vocab, statements, labels) if typed_literals else {}
    seeds = _seed_ids(labels, hierarchy_result, seed_labels)
    minted = {s.type_id for s in hierarchy_result.synthesized_types} if hierarchy_result else set()
    invented = minted - seeds
    for key, label in sorted(labels.items()):
        g.node("Class", key, label=label, seed=key in seeds, synthesized=key in invented)
    if hierarchy_result:
        for edge in hierarchy_result.hierarchy.edges:
            if edge.is_direct:
                g.link(("Class", edge.child_type_id), "subClassOf", ("Class", edge.parent_type_id))
    for key, label in sorted(relation_labels(relation_vocab).items()):
        g.node("Relation", key, label=label)
    for c in constraints or ():
        strength = getattr(c.strength, "value", c.strength)
        rid, did, gid = c.relation_id, c.domain_type_id, c.range_type_id
        sig = g.node("Signature", _digest([rid, did, gid]), strength=strength, support=c.support,
                     total=c.total, pcaConfidence=c.pca_confidence)
        g.link(("Relation", rid), "signature", sig)
        g.link(sig, "domain", ("Class", did))
        g.link(sig, "range", ("Class", gid))
        if strength in ("hard", "soft", "hint"):
            tier = "hint" if strength == "hint" else "asserted"
            for role, key in (("domain", did), ("range", gid)):
                g.marginals[rid][tier, role].add(key)
    for key, e in sorted(entity_vocab.items.items()) if entity_vocab else ():
        if key in literals:
            continue
        ent = g.node("Entity", key, name=entity_label(key, entity_vocab))
        types = set(e.type_ids or ())
        if e.primary_type_id:
            types.add(e.primary_type_id)
        for tid in sorted(types):
            g.link(ent, "instanceOf", ("Class", tid))
    for i, st in enumerate(statements or ()):
        # Existing callers may supply a bare, already oriented canonical triple.
        key = st.get("occurrence_id", str(i + 1))
        direction = st.get("direction", "forward")
        occ = g.node("Occurrence", key, direction=direction, sourceJson=_json(st.get("source", {})))
        if "raw_relation" in st:
            g.nodes[occ]["rawRelation"] = st["raw_relation"]
        g.link(occ, "predicate", ("Relation", st["relation_id"]))
        for field_name, role in (("raw_subject_id", "rawSubject"), ("raw_object_id", "rawObject")):
            if st.get(field_name) in literals:
                g.nodes[occ][role + "Value"] = literals[st[field_name]].lexical
            elif st.get(field_name):
                g.link(occ, role, ("Entity", st[field_name]))
        if direction in ("forward", "inverted"):
            sid, rid, oid = st["subject_id"], st["relation_id"], st["object_id"]
            g.link(occ, "subject", ("Entity", sid))
            if oid in literals:
                g.nodes[occ]["objectValue"] = literals[oid].lexical
                g.node("DataRelation", rid, label=g.nodes.get(("Relation", rid), {}).get("label", rid))
                if literals[oid] not in g.data_facts[sid, rid]:
                    g.data_facts[sid, rid].append(literals[oid])
            else:
                g.link(occ, "object", ("Entity", oid))
                g.facts.add((sid, rid, oid))
        for j, q in enumerate(st.get("qualifiers", ())):
            qr = q["raw"] if isinstance(q["raw"], dict) else {}
            qual = g.node("Qualifier", f"{key}_{j}", position=j, rawJson=_json(q["raw"]),
                          rawRelation=_text(qr, "relation"), rawObject=_text(qr, "object"),
                          rawObjectType=_text(qr, "object_type"))
            g.link(occ, "qualifier", qual)
            for field_name, role, kind in (("relation_id", "predicate", "Relation"),
                                           ("object_id", "object", "Entity"), ("type_id", "objectType", "Class")):
                if field_name == "object_id" and q[field_name] in literals:
                    g.nodes[qual]["objectValue"] = literals[q[field_name]].lexical
                elif q[field_name]:
                    g.link(qual, role, (kind, q[field_name]))
    return g


def _iri(ref: Ref) -> str:
    return f"{_PREFIX[ref[0]]}:{_local(ref[1])}"


def _literal(value, string):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return _json(value)
    return string(value)


_LANG_TAG = re.compile(r"^[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*$")


def _turtle(g: _Graph, run_id: str, lang: str | None = None) -> str:
    """lang (e.g. "pt") tags rdfs:label and skos:altLabel; other strings stay plain."""
    if lang and not _LANG_TAG.match(lang):
        raise ValueError(f"invalid language tag: {lang!r}")
    tag = f"@{lang}" if lang else ""

    def text(value):
        return turtle_string(value) + tag

    base = f"{_BASE}runs/{_local(run_id)}/"
    versioned = any(ref[0] == "Work" for ref in g.nodes)
    rows = [f"@prefix {prefix}: <{iri}> ." for prefix, iri in {
        "owl": "http://www.w3.org/2002/07/owl#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "autoontic": _BASE + "vocab#",
        "xsd": "http://www.w3.org/2001/XMLSchema#", "skos": "http://www.w3.org/2004/02/skos/core#",
        **{v: base + k + "/" for k, v in _PREFIX.items() if versioned or k not in ("Work", "Expression")},
    }.items()]
    rows += ["", f"<{base}> a owl:Ontology ."]
    rows.extend(f"autoontic:{p} a owl:AnnotationProperty ."
                for p in _ANNOTATIONS + (_VERSION_ANNOTATIONS if versioned else ()))
    rows.append("skos:altLabel a owl:AnnotationProperty .")
    rows.extend(f"autoontic:{k} a owl:Class ." for k in ("Occurrence", "Qualifier", "Signature")
                + (("Work", "Expression") if versioned else ()))
    types = {"Class": "owl:Class", "Relation": "owl:ObjectProperty", "Entity": "owl:NamedIndividual",
             "DataRelation": "owl:DatatypeProperty"}
    data_types, data_units = defaultdict(set), defaultdict(set)
    for (_, rid), values in g.data_facts.items():
        for v in values:
            data_types[rid].add(v.datatype)
            if v.unit:
                data_units[rid].add(v.unit)
    for ref, props in g.nodes.items():
        pairs = [("a", types.get(ref[0], "autoontic:" + ref[0]))]
        for k, v in props.items():
            if k in ("name", "label"):
                pairs.append(("rdfs:label", text(v)))
            else:
                pairs.append(("autoontic:" + k, _literal(v, turtle_string)))
        pairs.extend(("skos:altLabel", text(alt)) for alt in g.alt_labels.get(ref, ()))
        marginals = g.marginals.get(ref[1], {}) if ref[0] == "Relation" else {}
        for (tier, role), keys in marginals.items():
            members = [_iri(("Class", key)) for key in sorted(keys)]
            if tier == "hint":
                pairs.extend(("autoontic:hint" + role.title(), m) for m in members)
            else:
                union = f"[ a owl:Class ; owl:unionOf ( {' '.join(members)} ) ]"
                pairs.append(("rdfs:" + role, members[0] if len(members) == 1 else union))
        if ref[0] == "DataRelation":
            if len(data_types[ref[1]]) == 1:
                pairs.append(("rdfs:range", "xsd:" + next(iter(data_types[ref[1]]))))
            pairs.extend(("autoontic:unit", turtle_string(u)) for u in sorted(data_units[ref[1]]))
        rows.append(f"{_iri(ref)} " + " ;\n    ".join(f"{p} {o}" for p, o in pairs) + " .")
    for s, role, o in g.edges:
        p = {"subClassOf": "rdfs:subClassOf", "instanceOf": "a"}.get(role, "autoontic:" + role)
        rows.append(f"{_iri(s)} {p} {_iri(o)} .")
    for s, r, o in sorted(g.facts):
        rows.append(f"{_iri(('Entity', s))} {_iri(('Relation', r))} {_iri(('Entity', o))} .")
    for (s, r), values in sorted(g.data_facts.items()):
        for v in values:
            rows.append(f"{_iri(('Entity', s))} {_iri(('DataRelation', r))} "
                        f"{turtle_string(v.lexical)}^^xsd:{v.datatype} .")
    return "\n".join(rows) + "\n"


_EDGES = {
    "subClassOf": "SUBCLASS_OF", "instanceOf": "INSTANCE_OF", "signature": "HAS_SIGNATURE",
    "rawSubject": "RAW_SUBJECT", "rawObject": "RAW_OBJECT", "objectType": "OBJECT_TYPE",
    "expression": "EXPRESSION", "realizes": "REALIZES", "substituidaPor": "SUBSTITUIDA_POR",
}


def _cypher(g: _Graph, run_id: str) -> str:
    def node(var, ref):
        return f"({var}:{ref[0]} {{run_id: {cypher_string(run_id)}, id: {cypher_string(ref[1])}}})"

    rows = []
    for ref, props in g.nodes.items():
        row = "MERGE " + node("n", ref)
        fields = [f"{k}: {_literal(v, cypher_string)}" for k, v in props.items()]
        if alts := g.alt_labels.get(ref):
            fields.append("altLabels: [" + ", ".join(map(cypher_string, alts)) + "]")
        if fields:
            row += f" SET n += {{{', '.join(fields)}}}"
        rows.append(row + ";")
    for s, role, o in g.edges:
        edge = _EDGES.get(role, role.upper())
        rows.append(f"MATCH {node('s', s)}, {node('o', o)} MERGE (s)-[:{edge}]->(o);")
    for s, r, o in sorted(g.facts):
        rows.append(f"MATCH {node('s', ('Entity', s))}, {node('o', ('Entity', o))} "
                    f"MERGE (s)-[e:RELATED {{relation_id: {cypher_string(r)}}}]->(o) "
                    f"SET e.label = {cypher_string(g.nodes['Relation', r].get('label', r))};")
    for (s, r), values in sorted(g.data_facts.items()):
        key = "val:" + g.nodes["DataRelation", r].get("label", r)
        rows.append(f"MATCH {node('s', ('Entity', s))} "
                    f"SET s.`{key.replace('`', '``')}` = {_cypher_values(values)};")
    return "\n".join(rows) + "\n"


def _cypher_values(values: list[TypedLiteral]) -> str:
    """A Neo4j list must be homogeneous: typed when all values share a type, else strings."""
    kinds = {v.datatype for v in values}

    def one(v):
        if kinds == {"decimal"}:
            return v.lexical
        if kinds == {"date"}:
            return f"date({cypher_string(v.lexical)})"
        if kinds == {"duration"}:
            return f"duration({cypher_string(v.lexical)})"
        return cypher_string(v.lexical)

    return "[" + ", ".join(one(v) for v in values) + "]"


def render_turtle(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints,
                  statements=None, *, run_id="standalone", seed_labels=(), typed_literals=False,
                  occurrences=True, lang=None, versions=False) -> str:
    return _turtle(_build(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints,
                          statements, seed_labels, typed_literals, occurrences, versions), run_id, lang)


def render_cypher(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints,
                  statements=None, *, run_id="standalone", seed_labels=(), typed_literals=False,
                  occurrences=True, versions=False) -> str:
    return _cypher(_build(type_vocab, relation_vocab, hierarchy_result, entity_vocab, constraints,
                          statements, seed_labels, typed_literals, occurrences, versions), run_id)


# --format value -> (rdflib serializer, file suffix). Turtle is always written.
RDF_FORMATS = {"xml": ("xml", ".owl"), "json-ld": ("json-ld", ".jsonld"), "nt": ("nt", ".nt")}


def convert_turtle(ttl_path: Path, fmt: str) -> Path:
    """Re-serialize a written ontology.ttl (RDF/XML, JSON-LD or N-Triples) with rdflib."""
    from rdflib import Graph

    serializer, suffix = RDF_FORMATS[fmt]
    graph = Graph().parse(ttl_path, format="turtle")
    out = ttl_path.with_suffix(suffix)
    graph.serialize(destination=out, format=serializer, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triplets", help="Raw extraction JSONL. Omit for schema only.")
    parser.add_argument("--output-dir", default=str(RUNS_DIR / "pt"))
    parser.add_argument("--run", type=int)
    parser.add_argument("--ttl")
    parser.add_argument("--cypher")
    parser.add_argument("--typed-literals", action="store_true",
                        help="Export date/amount/duration objects as XSD-typed values, not individuals.")
    parser.add_argument("--schema-only", action="store_true",
                        help="Only classes, hierarchy, relations and constraints: no individuals, facts or "
                             "provenance (a light ontology for Protégé/reasoners). Ignores --triplets.")
    parser.add_argument("--no-occurrences", action="store_true",
                        help="Keep individuals and deduplicated facts but drop Occurrence/Qualifier provenance.")
    parser.add_argument("--obra-expressao", action=argparse.BooleanOptionalAction, default=None,
                        help="Link each Occurrence to the Expression (dated version: PRODIST revision, PRORET "
                             "version, REN as published) and Work of its source document (§4.2 step 3). "
                             "Default: provenance.obra_expressao of the run's config (D12), else off.")
    parser.add_argument("--lang", default="pt",
                        help="Language tag for rdfs:label/skos:altLabel (default pt; empty string for none).")
    parser.add_argument("--format", action="append", choices=sorted(RDF_FORMATS), default=[],
                        help="Also write the Turtle ontology as xml (.owl), json-ld or nt; repeatable.")
    args = parser.parse_args()
    run_dir = checkpoints.find_run(Path(args.output_dir), args.run)
    tv, rv, ev, h, constraints = (checkpoints.load(run_dir, name) for name in
                                  ("type_dedup", "relation_dedup", "entity_dedup", "hierarchy_induction", "constraints"))
    occurrences = []
    if args.schema_only:
        if args.triplets:
            logger.warning("--schema-only: ignoring --triplets")
        ev = None
    elif args.triplets:
        directions = (checkpoints.load(run_dir, "relation_directions")
                      if checkpoints.has(run_dir, "relation_directions") else None)
        occurrences = resolve_statements(load_triplets(args.triplets), tv, rv, ev, directions)
    seeds = load_seed_labels_for_run(run_dir)
    if args.obra_expressao is None:
        meta_path = run_dir / "run_metadata.json"
        cfg = json.loads(meta_path.read_text(encoding="utf-8")).get("config") or {} if meta_path.exists() else {}
        args.obra_expressao = bool((cfg.get("provenance") or {}).get("obra_expressao"))
    graph = _build(tv, rv, h, ev, constraints, occurrences, seeds, args.typed_literals,
                   occurrences=not args.no_occurrences, versions=args.obra_expressao)
    scope = run_scope(run_dir)
    ttl_path = Path(args.ttl or run_dir / "ontology.ttl")
    for path, text in ((ttl_path, lambda: _turtle(graph, scope, args.lang or None)),
                       (Path(args.cypher or run_dir / "graph.cypher"), lambda: _cypher(graph, scope))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text(), encoding="utf-8")
        logger.info("Wrote %s", path)
    for fmt in dict.fromkeys(args.format):
        logger.info("Wrote %s", convert_turtle(ttl_path, fmt))
    logger.info("Exported %d distinct facts and %d typed values from %d resolved occurrences",
                len(graph.facts), sum(len(v) for v in graph.data_facts.values()), len(occurrences))
    lines = synthesized_lines(h, seeds)
    print(f"Synthesized types ({len(lines)}):")
    for line in lines:
        print(line)


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    main()
