"""
Build a single kg-gen-format KG graph from the ontodisco pipeline output
============================================================================

Independent, standalone step: resolves the raw MINE triplets into canonical
(entity, relation, entity) triples using the canonical vocabularies produced
by run_pipeline_mine.py (type_dedup / relation_dedup / entity_dedup
checkpoints), and writes them out as a single kg-gen-compatible Graph JSON
file (the same {"entities": [...], "edges": [...], "relations": [[s,r,o],
...]} schema KGGen.export_graph() writes -- see
https://github.com/stair-lab/kg-gen/blob/main/src/kg_gen/models.py).

This script only needs this repo's existing venv (torch/transformers/sklearn
for unpickling the checkpoints) -- it does NOT need kg-gen or
sentence-transformers. run_judge_eval.py (a separate script, run in a
separate Python 3.10+ conda env with kg-gen installed) consumes the JSON file
this script produces and knows nothing about ontodisco's internal
dataclasses -- so graph construction and judge evaluation can be re-run
independently of one another, exactly like the two-stage kg-gen MINE
workflow (generate once, evaluate against it any number of times, e.g. with
a different judge model later).

The graph itself is built by src/ontodisco/graph/kg_graph.py (resolution
rules documented there); this script only loads the run and writes the files.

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

Usage:
    python -m scripts.benchmarks.mine.build_kg_graph \\
        --triplets data/processed/mine/triplets.jsonl \\
        --output-dir output/runs/mine \\
        --graph-output output/runs/mine/kg_graph.json
    # --run picks a specific run_<n>; default is the most recent run.
    # --use-qualifiers additionally folds each triplet's qualifiers (e.g.
    #   "point in time: 1903") directly into that triplet's own edge label
    #   (e.g. "received Nobel Prize (point in time: 1903)"), so a qualifier
    #   fact is retrievable in the exact same hop as its base fact -- no
    #   new entities, no extra graph-walk cost. Qualifiers are otherwise
    #   extracted (Step 0) but never used anywhere downstream. Without
    #   --graph-output, the default filename switches to
    #   kg_graph_qualifiers.json so both variants can be built side by
    #   side and A/B'd in evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.ontodisco.core import checkpoints
from src.ontodisco.core.pipeline import load_triplets
from src.ontodisco.graph.kg_graph import build_graph
from src.ontodisco.paths import RUNS_DIR, processed

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triplets", default=str(processed("mine")))
    parser.add_argument("--output-dir", default=str(RUNS_DIR / "mine"),
                         help="Same output_dir passed to run_pipeline_mine.py")
    parser.add_argument("--run", type=int, default=None,
                         help="Specific run_<n> to load; default is the most recent.")
    parser.add_argument("--graph-output", default=None,
                         help="Defaults to output-dir/kg_graph.json, or "
                              "output-dir/kg_graph_qualifiers.json if --use-qualifiers is set "
                              "-- so both variants can be built side by side and compared "
                              "in evaluation without overwriting each other.")
    parser.add_argument("--use-qualifiers", action="store_true",
                         help="Fold each triplet's qualifiers (e.g. 'point in time: 1903') into "
                              "the graph as extra edges off a synthesized per-triplet statement "
                              "node, instead of discarding them (the current default pipeline "
                              "behavior -- qualifiers are extracted but never used downstream).")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    run_dir = checkpoints.find_run(output_dir, args.run)
    logger.info("Loading canonical vocabularies from %s", run_dir)

    type_vocab = checkpoints.load(run_dir, "type_dedup")
    relation_vocab = checkpoints.load(run_dir, "relation_dedup")
    entity_vocab = checkpoints.load(run_dir, "entity_dedup")

    triplets = load_triplets(args.triplets)
    graph_dict, stats = build_graph(triplets, type_vocab, relation_vocab, entity_vocab,
                                     use_qualifiers=args.use_qualifiers)

    if args.graph_output is not None:
        graph_output = Path(args.graph_output)
    else:
        filename = "kg_graph_qualifiers.json" if args.use_qualifiers else "kg_graph.json"
        graph_output = output_dir / filename
    graph_output.parent.mkdir(parents=True, exist_ok=True)
    with open(graph_output, "w", encoding="utf-8") as f:
        json.dump(graph_dict, f, indent=2, ensure_ascii=False)
    logger.info("Wrote KG graph to %s", graph_output)

    stats_output = graph_output.with_name(graph_output.stem + "_stats.json")
    with open(stats_output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("Wrote stats to %s", stats_output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
