"""Export the three demo ontology snapshots without model/API dependencies.

Reads local checkpoint records through an allowlisted data-only unpickler.
No pipeline code is imported or executed. Source files are never modified.
"""
from __future__ import annotations

import argparse
import builtins
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RECORD_NAMES = {
    "CanonicalItem", "DeduplicationResult", "CanonicalRelation", "RelationDeduplicationResult",
    "CanonicalType", "TypeDeduplicationResult", "HierarchyEdge", "TypeHierarchy",
    "SynthesizedType", "HierarchyInductionResult", "CanonicalEntity", "EntityDeduplicationResult",
    "RelationConstraint", "ConstraintStrength",
}


class Record:
    def __init__(self, *args):
        if args:
            self.value = args[0]


class CheckpointReader(pickle.Unpickler):
    classes = {}

    def find_class(self, module, name):
        if module.startswith("src.ontodisco.") and name in RECORD_NAMES:
            return self.classes.setdefault((module, name), type(name, (Record,), {}))
        if (module, name) == ("collections", "defaultdict"):
            return defaultdict
        if module == "builtins" and name in {"set", "dict", "list", "tuple", "str", "int", "float"}:
            return getattr(builtins, name)
        raise ValueError(f"Unsupported checkpoint record: {module}.{name}")


def load_record(run, name):
    with (run / (name + ".pkl")).open("rb") as stream:
        return CheckpointReader(stream).load()


def normalize(label):
    return " ".join(unicodedata.normalize("NFKC", label).lower().split())


def frequencies(triplets, include_qualifiers=True):
    types, relations = Counter(), Counter()
    for fact in triplets:
        for key in ("subject_type", "object_type"):
            if fact.get(key):
                types[normalize(fact[key])] += 1
        if fact.get("relation"):
            relations[normalize(fact["relation"])] += 1
        if include_qualifiers:
            for qualifier in fact.get("qualifiers") or []:
                if qualifier.get("relation"):
                    relations[normalize(qualifier["relation"])] += 1
                if qualifier.get("object_type"):
                    types[normalize(qualifier["object_type"])] += 1
    return types, relations


def resolved_graph(triplets, types, relations, entities, labels):
    """Mirror AutoOnto webapp graph resolution without importing model code."""
    nodes, edges = {}, []
    def entity(name, raw_type):
        tid = types.surface_to_id.get(normalize(raw_type)) or types.surface_to_id.get(raw_type)
        if tid not in types.items:
            return None
        compound = f"{name} [{types.items[tid].canonical_label}]"
        eid = entities.surface_to_id.get(compound) or entities.surface_to_id.get(normalize(compound))
        if eid not in entities.items:
            return None
        item = entities.items[eid]
        if eid not in nodes:
            bare = re.sub(r"\s*\[[^\]]+\]$", "", item.canonical_label).strip()
            assigned = set(getattr(item, "type_ids", None) or [tid])
            nodes[eid] = {"id": eid, "label": bare, "types": sorted(assigned & labels.keys())}
        return eid
    for index, fact in enumerate(triplets):
        source = entity(str(fact.get("subject", "")).strip(), str(fact.get("subject_type", "")).strip())
        target = entity(str(fact.get("object", "")).strip(), str(fact.get("object_type", "")).strip())
        if not source or not target:
            continue
        raw = str(fact.get("relation", "")).strip()
        rid = relations.surface_to_id.get(raw) or relations.surface_to_id.get(normalize(raw))
        relation = relations.items[rid].canonical_label if rid in relations.items else raw
        edges.append({"id": f"fact-{index}", "source": source, "target": target, "label": relation,
                      "qualifiers": fact.get("qualifiers") or [],
                      "sourceRecord": {k: v for k, v in fact.items() if k.startswith("source_") or k in {"doc_id", "document_id", "sample_id"}}})
    return {"nodes": list(nodes.values()), "edges": edges, "numInputFacts": len(triplets), "numResolvedFacts": len(edges)}


def snapshot(autoonto, run_path, key, title, description):
    run = autoonto / run_path
    metadata = json.loads((run / "run_metadata.json").read_text())
    source = autoonto / metadata["config"]["input_path"]
    triplets = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    assert len(triplets) == metadata["num_triplets"], "Input does not match the saved run"
    relations = load_record(run, "relation_dedup")
    types = load_record(run, "type_dedup")
    entities = load_record(run, "entity_dedup")
    induction = load_record(run, "hierarchy_induction")
    constraints = load_record(run, "constraints")
    if isinstance(constraints, tuple):
        constraints = constraints[0]
    raw_types, raw_relations = frequencies(triplets, metadata["config"].get("include_qualifiers", True))
    assert len(raw_types) == types.num_raw, "Raw type count does not match checkpoint"
    assert len(raw_relations) == relations.num_raw, "Raw relation count does not match checkpoint"
    labels = {tid: item.canonical_label for tid, item in types.items.items()}
    synthesized = {item.type_id: item for item in induction.synthesized_types}
    labels.update({tid: item.canonical_label for tid, item in synthesized.items()})
    h = induction.hierarchy
    children = defaultdict(set)
    parents = defaultdict(set)
    hierarchy_ids = set(h.roots)
    for edge in h.edges:
        children[edge.parent_type_id].add(edge.child_type_id)
        parents[edge.child_type_id].add(edge.parent_type_id)
        hierarchy_ids.update([edge.parent_type_id, edge.child_type_id])
    assert hierarchy_ids <= labels.keys(), "Hierarchy contains unresolved type IDs"
    roots = sorted(hierarchy_ids - parents.keys(), key=lambda tid: (labels[tid].lower(), tid))
    visited = set()

    def node(tid, ancestors=frozenset()):
        if tid in ancestors:
            raise ValueError("Cycle in hierarchy")
        visited.add(tid)
        item = types.items.get(tid)
        raw = sorted({normalize(value) for value in item.surface_forms if normalize(value) in raw_types}) if item else []
        return {"id": tid, "label": labels[tid], "rawTypes": raw,
                "synthesized": tid in synthesized,
                "definition": getattr(synthesized.get(tid), "definition", ""),
                "children": [node(child, ancestors | {tid}) for child in sorted(children[tid], key=lambda child: (labels[child].lower(), child))]}

    tree = {"id": "root", "virtual": True, "children": [node(tid) for tid in roots]}
    assert visited == hierarchy_ids, "Hierarchy has unreachable nodes"
    unplaced = sorted(labels.keys() - hierarchy_ids, key=lambda tid: (labels[tid].lower(), tid))
    if unplaced:
        tree["children"].append({"id": "unplaced", "label": "Не размещены в иерархии", "group": True,
                                 "children": [node(tid) for tid in unplaced]})
    exported_constraints = []
    by_relation = defaultdict(list)
    for constraint in constraints:
        assert constraint.relation_id in relations.items
        assert constraint.domain_type_id in labels and constraint.range_type_id in labels
        row = {"relation": relations.items[constraint.relation_id].canonical_label,
               "domain": labels[constraint.domain_type_id], "range": labels[constraint.range_type_id],
               "strength": constraint.strength.value, "confidence": float(constraint.pca_confidence),
               "support": constraint.support, "total": constraint.total, "flagged": False, "note": ""}
        assert row["strength"] in {"hard", "soft", "hint"}
        assert 0 <= row["confidence"] <= 1
        exported_constraints.append(row)
        by_relation[constraint.relation_id].append(row)
    canonical_relations = []
    for rid, relation in sorted(relations.items.items(), key=lambda pair: pair[1].canonical_label.lower()):
        forms = sorted({normalize(value) for value in relation.surface_forms if normalize(value) in raw_relations})
        signatures = sorted({(row["domain"], row["range"]) for row in by_relation[rid]})
        canonical_relations.append({"canonical": relation.canonical_label,
                                    "raw": [[form, raw_relations[form]] for form in forms],
                                    "signatures": [{"domain": domain, "range": target} for domain, target in signatures],
                                    "flagged": False, "note": ""})
    strengths = dict(Counter(row["strength"] for row in exported_constraints))
    documents = len({fact.get("source_essay_id", fact.get("source_item_id")) for fact in triplets})
    metrics = {"numTriplets": len(triplets), "numCanonicalTypes": len(labels),
               "numDeduplicatedTypes": len(types.items), "numSynthesizedTypes": len(synthesized),
               "numHierarchyNodes": len(hierarchy_ids), "numHierarchyEdges": len(h.edges),
               "numHierarchyRoots": len(roots), "numUnplacedTypes": len(unplaced),
               "numCanonicalRelations": len(relations.items), "numCanonicalEntities": len(entities.items),
               "numRelationConstraints": len(exported_constraints), "numConstraintsByStrength": strengths,
               "qualityMetrics": {"types": {"numRaw": types.num_raw, "numCanonical": len(labels)},
                                  "relations": {"numRaw": relations.num_raw, "numCanonical": len(relations.items)},
                                  "entities": {"numRaw": entities.num_raw, "numCanonical": len(entities.items)}}}
    return {"id": key, "title": title, "description": description,
            "sourceNote": f"Сохранённый результат AutoOntic без начальной онтологии. {documents} исходных фрагментов; модель {metadata['config']['llm']['model']}.",
            "beforeNote": "Сырые названия типов и отношений до канонизации. Регистр и пробелы нормализованы; учтены также типы и отношения квалификаторов.",
            "afterNote": f"Синтезированные типы включены в итоговый словарь. В иерархии {len(hierarchy_ids)} узлов; вне иерархии — {len(unplaced)} типа. Разворачивайте ветви для просмотра подтипов и исходных названий.",
            "provenance": {"run": run_path, "input": str(source.relative_to(autoonto)),
                           "model": metadata["config"]["llm"]["model"],
                           "inputSha256": hashlib.sha256(source.read_bytes()).hexdigest()},
            "metrics": metrics, "rawTypes": dict(raw_types), "rawRelations": dict(raw_relations),
            "hierarchyTree": tree, "canonicalRelations": canonical_relations, "constraints": exported_constraints,
            "graph": resolved_graph(triplets, types, relations, entities, labels)}


def business():
    source = (ROOT / "js/data.js").read_text()
    data = json.loads(source[source.index("{"):].rstrip().removesuffix(";"))
    ontology = data["ontology"]
    metrics = dict(ontology["metrics"])
    metrics["numHierarchyNodes"] = metrics["numHierarchyEdges"] + metrics["numHierarchyRoots"]
    metrics["numUnplacedTypes"] = 0
    type_lookup = {}
    def index_type(node):
        if not node.get("virtual"):
            for raw in [node["label"], *node.get("rawTypes", [])]:
                type_lookup[normalize(raw)] = node["id"]
        for child in node.get("children", []):
            index_type(child)
    index_type(ontology["hierarchyTree"])
    nodes, edges = {}, []
    for index, fact in enumerate(data["allTriplets"]):
        ids = []
        for slot in ("subject", "object"):
            name = fact[slot]
            tid = type_lookup.get(normalize(fact[slot + "Type"]))
            eid = name
            if eid not in nodes:
                nodes[eid] = {"id": eid, "label": name, "types": []}
            if tid and tid not in nodes[eid]["types"]:
                nodes[eid]["types"].append(tid)
            ids.append(eid)
        edges.append({"id": fact["id"], "source": ids[0], "target": ids[1], "label": fact["relation"], "qualifiers": fact.get("qualifiers", []), "sourceRecord": {"document": fact.get("doc")}})
    graph = {"nodes": list(nodes.values()), "edges": edges, "numInputFacts": len(edges), "numResolvedFacts": len(edges)}
    return {"id": "business", "title": "Бизнес-досье", "description": "Предприниматели, компании и связи между ними. Тот же корпус, что в демонстрации Wikontic.",
            "sourceNote": "6 бизнес-досье. Факты извлечены Wikontic; демонстрационная онтология подготовлена вручную на основе этого корпуса.",
            "beforeNote": "Сырые типы и отношения, как их увидела модель: дубли названий, расхождения и путаница в направлении.",
            "afterNote": "Междокументное агрегирование: факт о родстве Ветрова Евгения и Ветрова Виктора встречается в двух досье с разными именами отношений и квалификаторами. Общая структура позволяет сопоставить такие факты, сохранив их источники и уточняющие сведения.",
            "provenance": {"run": "js/data.js / ontology", "input": "js/data.js", "model": "Демонстрационный пример"},
            "metrics": metrics,
            "rawTypes": dict(Counter(fact[key] for fact in data["allTriplets"] for key in ("subjectType", "objectType"))),
            "rawRelations": dict(Counter(fact["relation"] for fact in data["allTriplets"])),
            "hierarchyTree": ontology["hierarchyTree"], "canonicalRelations": ontology["canonicalRelations"], "constraints": ontology["constraints"], "graph": graph}


def export(autoonto):
    return {
        "business": business(),
        "bie": snapshot(autoonto, "output/bie/from_scratch", "bie", "Медицина — BIE", "Биомедицинские понятия, заболевания и процессы. Пилотный корпус медицинских фактов."),
        "mine": snapshot(autoonto, "output/mine/checkpoints/run_7", "mine", "Общие знания — MINE", "Повседневные и общие знания о мире: природа, технологии, общество и другие области."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoonto-root", type=Path, default=ROOT.parent / "AutoOnto")
    parser.add_argument("--output", type=Path, default=ROOT / "js/ontology-data.js")
    args = parser.parse_args()
    datasets = export(args.autoonto_root)
    args.output.write_text("// Generated by scripts/export_ontology_data.py; no API calls required.\nwindow.ONTOLOGY_DATA = " + json.dumps(datasets, ensure_ascii=False, separators=(",", ":")) + ";\n")
    for key, dataset in datasets.items():
        m = dataset["metrics"]
        print(f"{key}: {m['numTriplets']} facts, {m['numCanonicalTypes']} types, {m['numRelationConstraints']} constraints")
    print(f"Export size: {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
