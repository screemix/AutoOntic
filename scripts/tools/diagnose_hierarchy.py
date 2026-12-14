"""Diagnose a hierarchy checkpoint: where did the seed roots end up, and what put them there?

For each seed root (the top-level labels of the seed file) it prints the path to the top of the
tree, tagging every edge on the way with its probable origin:

- ``seed``: a trusted edge from the seed file (``is_seed=True``);
- ``regroup``: the parent is a regroup-minted node (``type_h*``);
- ``child-check/collapse``: an LLM edge to an existing type (corpus or seed), which comes from
  ``_place_node`` (the focal type claimed the child) or from a ``same_concept`` collapse.

It also lists the largest roots by number of descendants.

    python -m scripts.tools.diagnose_hierarchy --run output/runs/pt_aneel_rag/checkpoints/run_1 \
        --seed configs/seeds/aneel_rag_pt.yaml
"""

from __future__ import annotations

import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path

from src.ontodisco.core.pipeline import load_seed_roots
from src.ontodisco.dedup.dedup_base import morph_key, normalize_label


def _labels(run: Path, hierarchy_result) -> dict[str, str]:
    labels: dict[str, str] = {}
    type_ckpt = run / "type_dedup.pkl"
    if type_ckpt.exists():
        with open(type_ckpt, "rb") as f:
            vocab = pickle.load(f)
        types = getattr(vocab, "types", None) or {}
        for tid, t in (types.items() if isinstance(types, dict) else ((t.type_id, t) for t in types)):
            labels[tid] = t.canonical_label
    for s in hierarchy_result.synthesized_types:
        labels[s.type_id] = s.canonical_label
    return labels


def _origin(edge) -> str:
    if edge.is_seed:
        return "seed"
    if edge.parent_type_id.startswith("type_h"):
        return "regroup"
    return "child-check/collapse"


def _descendants(children: dict[str, list[str]], root: str) -> int:
    seen: set[str] = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        for c in children.get(cur, []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return len(seen)


def diagnose(run: Path, seed_path: Path | None, top: int = 10) -> dict:
    with open(run / "hierarchy_induction.pkl", "rb") as f:
        result = pickle.load(f)
    h = result.hierarchy
    labels = _labels(run, result)
    parent_edge = {e.child_type_id: e for e in h.edges}
    children: dict[str, list[str]] = defaultdict(list)
    for e in h.edges:
        children[e.parent_type_id].append(e.child_type_id)
    by_label = {normalize_label(v): k for k, v in labels.items()}
    # A seed root may have adopted a corpus type under that type's label, by
    # alias or by plural ("Qualidade" -> "qualidades"): look those up too, or
    # the root is reported missing and the pilot checklist cannot check it.
    by_morph: dict[str, str] = {}
    for k, v in labels.items():
        by_morph.setdefault(morph_key(v, "pt", strict=True), k)

    seed_roots: list[tuple[str, list[str]]] = []
    if seed_path is not None:
        for item in load_seed_roots(seed_path):
            if isinstance(item, dict):
                aliases = item.get("aliases") or []
                aliases = [aliases] if isinstance(aliases, str) else [str(a) for a in aliases]
                seed_roots.append((item["label"], aliases))
            else:
                seed_roots.append((str(item), []))

    report: dict = {"seed_roots": [], "largest_roots": [],
                    "labels_complete": (run / "type_dedup.pkl").exists()}
    for label, aliases in seed_roots:
        tid = None
        for name in [label, *aliases]:
            tid = by_label.get(normalize_label(name)) or by_morph.get(morph_key(name, "pt", strict=True))
            if tid is not None:
                break
        if tid is None:
            report["seed_roots"].append({"label": label, "found": False})
            continue
        path, cur, seen = [], tid, {tid}
        while cur in parent_edge:
            e = parent_edge[cur]
            path.append((labels.get(e.parent_type_id, e.parent_type_id), e.parent_type_id, _origin(e)))
            cur = e.parent_type_id
            if cur in seen:
                path.append(("<cycle>", cur, ""))
                break
            seen.add(cur)
        report["seed_roots"].append({
            "label": label, "type_id": tid, "found": True, "is_root": tid in set(h.roots),
            "depth": len(path), "path": path,
        })

    sizes = sorted(((_descendants(children, r), r) for r in h.roots), reverse=True)
    total = sum(s for s, _ in sizes) or 1
    for size, r in sizes[:top]:
        report["largest_roots"].append({
            "label": labels.get(r, r), "type_id": r, "descendants": size, "share": size / total,
        })
    report["num_roots"] = len(h.roots)
    report["num_edges"] = len(h.edges)
    origins = defaultdict(int)
    for e in h.edges:
        origins[_origin(e)] += 1
    report["edge_origins"] = dict(origins)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path, help="checkpoint dir (…/checkpoints/run_N)")
    ap.add_argument("--seed", type=Path, help="seed YAML used by the run")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rep = diagnose(args.run, args.seed, args.top)
    print(f"{rep['num_roots']} roots, {rep['num_edges']} edges; edge origins: {rep['edge_origins']}")
    print("\nSeed roots:")
    ok = True
    for s in rep["seed_roots"]:
        if not s["found"]:
            print(f"  {s['label']}: not in the hierarchy")
            ok = False
            continue
        state = "ROOT" if s["is_root"] else f"buried at depth {s['depth']}"
        print(f"  {s['label']} ({s['type_id']}): {state}")
        if not s["is_root"]:
            ok = False
            for label, tid, origin in s["path"]:
                print(f"      ^ {label} ({tid}) [{origin}]")
    print("\nLargest roots:")
    for r in rep["largest_roots"]:
        print(f"  {r['label']} ({r['type_id']}): {r['descendants']} descendants ({r['share']:.1%})")
    return 0 if ok else 1


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    sys.exit(main())
