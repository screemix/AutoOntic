"""Build the fixtures of tests/regression from real pipeline outputs (no LLM).

    python -m scripts.eval.build_regression_fixtures [--out-dir tests/fixtures/regression]

Writes to --out-dir (default output/eval/regression_fixtures; pass tests/fixtures/regression to update
the versioned fixtures on purpose, as with resources/):
* ``chunks_casos.jsonl``: every chunk of the dev windows (configs/eval/janelas_dev.yaml) and of
  the windows of the lines cited by the evaluation report, verbatim from data/interim/pilot/chunks.jsonl.
* ``extracao_legacy.jsonl``: the legacy triples of those windows, verbatim from
  data/processed/pilot/triplets.jsonl, plus ``_fixture_linha`` (1-based line in that file).
* ``grupos_relacoes.json`` / ``grupos_entidades.json``: for the surface forms the report cites,
  the canonical item of output/runs/pt_aneel_rag/checkpoints/run_1 that holds them (``{form: id}``).
* ``ORIGEM.json``: sources, date and the list of cited lines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
from pathlib import Path

import yaml
from src.ontodisco.paths import CONFIGS_DIR, EVAL_DIR, REPO_ROOT, interim, processed, run_dir

TRIPLES = processed("pilot")
CHUNKS = interim("pilot", "chunks.jsonl")
CKPT = run_dir("pt_aneel_rag") / "checkpoints/run_1"
CKPT_PILOT = run_dir("pt_aneel_rag_pilot") / "checkpoints/run_1"
DEV = CONFIGS_DIR / "eval/janelas_dev.yaml"

# lines of data/processed/pilot/triplets.jsonl cited by the report (§1.2, §1.3)
CITED = [13, 52, 507, 3876, 17106, 17107, 17108, 17814, 17904, 17951, 18076, 18456, 18490, 18541,
         18604, 19437, 21342, 22956]

REL_FORMS = ["obrigatório", "obrigação", "observação", "deve observar", "deve considerar",
             "pode suspender fornecimento com aviso prévio", "pode suspender fornecimento sem aviso prévio",
             "responsável por", "responsável", "responsabilidade", "deve atender", "deve atender a",
             "tensão de operação"]
# cited only from the pilot checkpoint (rel_00976)
REL_FORMS_PILOT = ["faturamento quando não atingido o limite mínimo",
                   "faturamento quando ultrapassado o limite máximo"]
ENT_PREFIXES = ("distribuidora", "concessionária de distribuição", "agente de distribuição", "ccee",
                "câmara de comercialização de energia elétrica", "aneel", "agência nacional de energia elétrica",
                "ons", "nos [", "operador nacional do sistema elétrico", "seção 3.1")


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                yield i, json.loads(line)


def _dump_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _rel(path: Path) -> str:
    """``path`` relative to the repo root when it is inside it (ORIGEM.json stays machine-independent)."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, default=EVAL_DIR / "regression_fixtures",
                    help="destination (tests/fixtures/regression updates the versioned fixtures)")
    OUT = ap.parse_args(argv).out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    dev = [w["id"] for w in yaml.safe_load(DEV.read_text(encoding="utf-8"))["janelas"]]
    cited = {}
    for i, t in _jsonl(TRIPLES):
        if i in CITED:
            cited[i] = t
    windows = list(dict.fromkeys(dev + [cited[i]["source_chunk_id"] for i in CITED]))
    triples, chunk_ids = [], []
    for i, t in _jsonl(TRIPLES):
        if t["source_chunk_id"] in windows:
            triples.append({**t, "_fixture_linha": i})
            chunk_ids.extend(t["source_regulatory_chunk_ids"])
    want = set(chunk_ids)
    chunks = [c for _, c in _jsonl(CHUNKS) if c["chunk_id"] in want]
    _dump_jsonl(OUT / "extracao_legacy.jsonl", triples)
    _dump_jsonl(OUT / "chunks_casos.jsonl", chunks)

    rel = pickle.load((CKPT / "relation_dedup.pkl").open("rb"))
    rel_groups = {f: item.item_id for item in rel.items.values() for f in item.surface_forms if f in REL_FORMS}
    rel_pilot = pickle.load((CKPT_PILOT / "relation_dedup.pkl").open("rb"))
    rel_groups.update({f: "piloto:" + item.item_id for item in rel_pilot.items.values() for f in item.surface_forms
                       if f in REL_FORMS_PILOT})
    ent = pickle.load((CKPT / "entity_dedup.pkl").open("rb"))
    ent_groups = {f: item.item_id for item in ent.items.values() for f in item.surface_forms
                  if f.lower().startswith(ENT_PREFIXES)}
    (OUT / "grupos_relacoes.json").write_text(json.dumps(rel_groups, ensure_ascii=False, indent=1, sort_keys=True),
                                              encoding="utf-8")
    (OUT / "grupos_entidades.json").write_text(json.dumps(ent_groups, ensure_ascii=False, indent=1, sort_keys=True),
                                               encoding="utf-8")
    (OUT / "ORIGEM.json").write_text(json.dumps({
        "gerado_em": dt.date.today().isoformat(), "modo": "legacy (run piloto de dezembro/2026)",
        "triplas": _rel(TRIPLES), "chunks": _rel(CHUNKS),
        "grupos": f"{_rel(CKPT)} (run completo); limite mínimo/máximo de {_rel(CKPT_PILOT)}", "janelas": windows,
        "linhas_citadas": CITED,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(triples)} triplas, {len(chunks)} chunks, {len(windows)} janelas, "
          f"{len(rel_groups)} formas de relação, {len(ent_groups)} formas de entidade")
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
