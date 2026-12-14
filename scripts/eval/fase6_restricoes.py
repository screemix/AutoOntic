"""Phase 6 (§4.2 step 6) measurements, no LLM, on the December checkpoints.

* seed anchors (configs/seeds/aneel_rag_pt_v2.yaml) applied to entity_dedup of the full run; writes
  grupos_entidades_v2.json for the forms the regression cases cite to --fixtures-dir (default
  output/eval/regression_fixtures; pass tests/fixtures/regression to update the versioned fixture), and
  checks that every alias exists in the corpus;
* constraints.enforce: validate_constraints over each run's input triples, with a sample of misaligned ones.

Writes output/eval/fase6.json.

    python -m scripts.eval.fase6_restricoes [--fixtures-dir tests/fixtures/regression]
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import random
from pathlib import Path

from src.ontodisco.normative.ancoras import _FORM, _fold, aplicar_ancoras, carregar_ancoras
from src.ontodisco.hierarchy.constraints import ConstraintStrength, validate_constraints
from src.ontodisco.core.pipeline import _merge_synthesized_types_into_vocab
from src.ontodisco.paths import CONFIGS_DIR, EVAL_DIR, REPO_ROOT, processed, run_dir

SEED = CONFIGS_DIR / "seeds/aneel_rag_pt_v2.yaml"
# versioned regression fixtures: read here; written only when --fixtures-dir points at them
FIX = REPO_ROOT / "tests/fixtures/regression"
RUNS = {"run_completo": (run_dir("pt_aneel_rag") / "checkpoints/run_1", processed("pt_aneel_rag")),
        "piloto": (run_dir("pt_aneel_rag_pilot") / "checkpoints/run_1", processed("pilot"))}


def _load(run: Path, name: str):
    return pickle.load((run / f"{name}.pkl").open("rb"))


def _ancoras(out: dict, fixtures_dir: Path) -> None:
    ancoras = carregar_ancoras(SEED)
    run = RUNS["run_completo"][0]
    ent = _load(run, "entity_dedup")
    names = collections.Counter()
    for f in ent.surface_to_id:
        m = _FORM.match(f.strip())
        names[_fold(m["name"] if m else f)] += 1
    res, log = aplicar_ancoras(ent, ancoras)
    v1 = json.loads((FIX / "grupos_entidades.json").read_text(encoding="utf-8"))
    v2 = {f: res.surface_to_id[f] for f in v1 if f in res.surface_to_id}
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    (fixtures_dir / "grupos_entidades_v2.json").write_text(json.dumps(v2, ensure_ascii=False, indent=1, sort_keys=True),
                                                  encoding="utf-8")
    out["ancoras"] = {
        "entidades_antes": len(ent.items), "entidades_depois": len(res.items),
        "formas_ancoradas": {k: len(v) for k, v in log.items()},
        "grupos_de_origem": {k: len({i for _, i in v}) for k, v in log.items()},
        "aliases_no_corpus": {a["rotulo"]: {x: names.get(_fold(x), 0) for x in a["aliases"]} for a in ancoras},
    }


def _enforce(out: dict) -> None:
    for name, (run, data) in RUNS.items():
        tv = _load(run, "type_dedup")
        rv = _load(run, "relation_dedup")
        hr = _load(run, "hierarchy_induction")
        cons = _load(run, "constraints")
        dirs = _load(run, "relation_directions")
        tv = _merge_synthesized_types_into_vocab(tv, hr)
        rows = [json.loads(line) for line in data.open(encoding="utf-8")]
        val, stats = validate_constraints(rows, tv, rv, hr.hierarchy, cons, dirs)
        bad = [r for r in val if "ontology_misaligned" in r]
        rng = random.Random(6)
        label = {tid: it.canonical_label for tid, it in tv.items.items()}
        amostra = []
        for r in rng.sample(bad, min(15, len(bad))):
            esp = r["ontology_misaligned"]["esperado"]
            amostra.append({"tripla": [r["subject"], r["relation"], r["object"]],
                            "tipos": [r.get("subject_type"), r.get("object_type")],
                            "esperado": [[label.get(d, d), label.get(g, g)] for d, g in esp]})
        out.setdefault("enforce", {})[name] = {
            **stats, "taxa": round(stats.get("desalinhadas", 0) / max(stats.get("verificadas", 1), 1), 4),
            "restricoes_hard": sum(c.strength == ConstraintStrength.HARD for c in cons),
            "amostra": amostra}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fixtures-dir", type=Path, default=EVAL_DIR / "regression_fixtures",
                    help="where grupos_entidades_v2.json goes (tests/fixtures/regression updates the fixture)")
    args = ap.parse_args(argv)
    out: dict = {"schema_version": "fase6.v1"}
    _ancoras(out, args.fixtures_dir)
    _enforce(out)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "fase6.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "enforce"}, ensure_ascii=False)[:1500])
    for k, v in out["enforce"].items():
        print(k, {x: y for x, y in v.items() if x != "amostra"})


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    main()
