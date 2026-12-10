"""Checklist to approve a pilot run before the full run (laudo pt_aneel_rag, item 2).

The pt_aneel_rag run spent ~45 h and six restarts before three problems became
visible: a super-root above the seed, a Stage C component with 97.5% of the
entity groups, and composite/numeric mentions. All three show up in a pilot of
~10 documents in about an hour. This script reads a run's checkpoints (and,
optionally, its pipeline log) and prints each check with PASS/FAIL:

1. every seed root is still a root of the hierarchy (path to the top if not);
2. the largest hierarchy root holds at most ``--max-root-share`` of the types.
   Stage C compares entities within one root's subtree, so this share is what
   the largest Stage C component will be;
3. the same share over the canonical entities, when entity_dedup has run;
4. clusters over ``max_cluster_size`` in the log, and how many skipped stitching;
5. entity labels that are enumerations or only a number (with a sample).

    python -m scripts.tools.pilot_checklist --run output/runs/pt_aneel_rag_vigente/checkpoints/run_1 \
        --seed configs/seeds/aneel_rag_pt.yaml --log data/rag_pipeline.log

Exit code 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts.tools.diagnose_hierarchy import _labels, diagnose
from scripts.export.filter_grounded_triplets import is_enumeration

_NUMERIC = re.compile(r"^[\d\s.,%/()-]+$")
_OVERSIZED = re.compile(r"over max_cluster_size=\d+")
_SKIPPED = re.compile(r"skipping stitching")


def _root_of(hierarchy) -> dict[str, str]:
    """type_id -> its root (parents[...][0] chain)."""
    parent = {c: ps[0] for c, ps in hierarchy.parents.items() if ps}
    out: dict[str, str] = {}
    for tid in set(parent) | set(hierarchy.roots):
        cur, seen = tid, set()
        while cur in parent and cur not in seen:
            seen.add(cur)
            cur = parent[cur]
        out[tid] = cur
    return out


def entity_root_share(run: Path) -> tuple[float, str, int] | None:
    ent_path, hi_path = run / "entity_dedup.pkl", run / "hierarchy_induction.pkl"
    if not ent_path.exists() or not hi_path.exists():
        return None
    with open(ent_path, "rb") as f:
        entities = pickle.load(f)
    with open(hi_path, "rb") as f:
        result = pickle.load(f)
    hierarchy = result.hierarchy
    labels = _labels(run, result)
    root_of = _root_of(hierarchy)
    per_root: Counter = Counter()
    typed = 0
    for entity in entities.items.values():
        roots = {root_of.get(t, t) for t in (entity.type_ids or ())}
        typed += bool(roots)
        for r in roots:  # untyped entities are not in any Stage C component
            per_root[r] += 1
    if not per_root:
        return None
    root, n = per_root.most_common(1)[0]
    return n / max(1, typed), labels.get(root, str(root)), typed


def mention_sample(run: Path, k: int = 10) -> dict | None:
    path = run / "entity_dedup.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        entities = pickle.load(f)
    labels = [e.canonical_label for e in entities.items.values()]
    enum = [lab for lab in labels if is_enumeration(lab)]
    numeric = [lab for lab in labels if _NUMERIC.match(lab or "")
               and not getattr(entities.items.get(entities.surface_to_id.get(lab, ""), None), "is_literal", False)]
    return {"total": len(labels), "enumerations": len(enum), "numeric": len(numeric),
            "enum_sample": enum[:k], "numeric_sample": numeric[:k]}


def log_clusters(log: Path) -> dict:
    oversized = skipped = 0
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            if _OVERSIZED.search(line):
                oversized += 1
                skipped += bool(_SKIPPED.search(line))
    return {"oversized": oversized, "skipped_stitching": skipped}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path, help="checkpoint dir (…/checkpoints/run_N)")
    ap.add_argument("--seed", type=Path, help="seed YAML used by the run")
    ap.add_argument("--log", type=Path, help="pipeline log, for oversized clusters")
    ap.add_argument("--max-root-share", type=float, default=0.5)
    ap.add_argument("--max-bad-mentions", type=float, default=0.02,
                    help="max share of entity labels that are enumerations or bare numbers")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results: list[tuple[str, bool | None, str]] = []
    if not (args.run / "hierarchy_induction.pkl").exists():
        print(f"[FAIL] Hierarquia: {args.run / 'hierarchy_induction.pkl'} não existe (o piloto parou antes?)")
        print("\nNÃO aprovado: corrija antes da execução completa.")
        return 1
    rep = diagnose(args.run, args.seed)

    buried = [s for s in rep["seed_roots"] if s.get("found") and not s["is_root"]]
    missing = [s["label"] for s in rep["seed_roots"] if not s.get("found")]
    if args.seed is None:
        results.append(("Raízes da semente no topo", None, "sem --seed"))
    else:
        problems = [
            f"{s['label']} a {s['depth']} níveis, sob " + " > ".join(p[0] for p in reversed(s["path"]))
            for s in buried]
        if missing:
            # Not found is not "fine": it used to pass silently (revisão das correções).
            note = "" if rep.get("labels_complete", True) else " (sem type_dedup.pkl, rótulos incompletos)"
            problems.append(f"ausentes na hierarquia{note}: {', '.join(missing)}")
        detail = "todas são raízes" if not problems else "; ".join(problems)
        results.append(("Raízes da semente no topo", not problems, detail))

    top = rep["largest_roots"][0] if rep["largest_roots"] else None
    if top:
        results.append(("Maior raiz da hierarquia (tipos)", top["share"] <= args.max_root_share,
                        f"{top['label']}: {top['share']:.1%} dos tipos ({top['descendants']})"))

    share = entity_root_share(args.run)
    if share is not None:
        s, root, n = share
        results.append(("Maior componente do estágio C (entidades)", s <= args.max_root_share,
                        f"{s:.1%} de {n} entidades sob a raiz {root}"))

    if args.log is not None and args.log.exists():
        lc = log_clusters(args.log)
        results.append(("Clusters acima de max_cluster_size", lc["skipped_stitching"] == 0,
                        f"{lc['oversized']} cortados, {lc['skipped_stitching']} sem stitching"))

    sample = mention_sample(args.run)
    if sample is not None:
        bad = (sample["enumerations"] + sample["numeric"]) / max(1, sample["total"])
        results.append(("Menções compostas ou só número", bad <= args.max_bad_mentions,
                        f"{sample['enumerations']} enumerações e {sample['numeric']} só número "
                        f"de {sample['total']} ({bad:.1%})"))

    ok = True
    for name, passed, detail in results:
        mark = "    " if passed is None else ("PASS" if passed else "FAIL")
        ok = ok and passed is not False
        print(f"[{mark}] {name}: {detail}")
    if sample is not None and (sample["enum_sample"] or sample["numeric_sample"]):
        print("\nAmostra de enumerações:", sample["enum_sample"])
        print("Amostra de rótulos só número:", sample["numeric_sample"])
    print("\nAprovado para a execução completa." if ok else "\nNÃO aprovado: corrija antes da execução completa.")
    return 0 if ok else 1


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    sys.exit(main())
