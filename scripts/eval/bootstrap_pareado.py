"""Paired, stratified bootstrap of legacy × normativo against a device-level gold
(docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.3), applying the pre-registered criteria in
configs/eval/criterio_ganho_v2.yaml (D03; same criteria as v1).

Gold: JSONL from amostra_dispositivos.py with ``fatos`` filled in. Predictions: extraction JSONL whose rows carry
``dispositivo`` (Phase 1); rows of devices outside the gold are ignored. Matching is strict: normalized
(subject, relation, object), optionally through ``--mapa`` (surface form -> canonical label, e.g. the
canonicalization output), one prediction per gold fact. Qualifier accuracy counts, on matched facts, the gold
qualifiers of kind prazo / condição / exceção whose (canonical label, normalized value) the prediction has.

A criterion that needs data not given (merge gold for 4, costs for 5) is reported ``nao_avaliado``, never
passed. ``score_gold.py`` (already in the repo) scores essay-scoped facts without qualifiers. It is kept as is;
this script is the device-level scorer that §4.3 asks for.

    python -m scripts.eval.bootstrap_pareado --gold gold.jsonl --legacy a.jsonl --novo b.jsonl \
        --custo-legacy 0.06 --custo-novo 0.07 --out output/eval/comparacao.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

from src.ontodisco.dedup.dedup_base import normalize_label
from src.ontodisco.normative.veto_canonico import canonizar_qualificador
from src.ontodisco.paths import CONFIGS_DIR, EVAL_DIR

QUAL_TIPOS = {"prazo", "condição", "exceção"}


def _n(s, mapa=None) -> str:
    s = normalize_label(s) if isinstance(s, str) else ""
    return normalize_label(mapa.get(s, s)) if mapa else s


def _key(t, mapa):
    return _n(t.get("subject"), mapa), _n(t.get("relation"), mapa), _n(t.get("object"), mapa)


def _quals(t) -> set[tuple[str, str]]:
    out = set()
    for q in t.get("qualifiers") or ():
        if isinstance(q, dict):
            c = canonizar_qualificador(q.get("relation") or "") or _n(q.get("relation"))
            if c in QUAL_TIPOS:
                out.add((c, _n(q.get("object"))))
    return out


def contar(gold: list[dict], preds: list[dict], mapa: dict | None = None) -> dict[str, dict]:
    """Per-device counts: tp, n_pred, n_gold, qual_ok, qual_total, rastreavel (preds on that device)."""
    by_dev = defaultdict(list)
    for p in preds:
        if isinstance(p.get("dispositivo"), str):
            by_dev[p["dispositivo"]].append(p)
    out = {}
    for g in gold:
        dev = g["dispositivo"]
        pool = list(by_dev.get(dev, []))
        free = {i: _key(p, mapa) for i, p in enumerate(pool)}
        tp = qok = qtot = 0
        for f in g.get("fatos") or ():
            k = _key(f, mapa)
            gq = _quals(f)
            hit = next((i for i, pk in free.items() if pk == k), None)
            if hit is not None:  # §4.3: qualifier accuracy is measured on matched facts only
                del free[hit]
                tp += 1
                qtot += len(gq)
                qok += len(gq & _quals(pool[hit]))
        out[dev] = {"estrato": g.get("estrato", ""), "tp": tp, "n_pred": len(pool), "n_gold": len(g.get("fatos") or ()),
                    "qual_ok": qok, "qual_total": qtot}
    return out


def _f1(rows) -> float:
    tp = sum(r["tp"] for r in rows)
    p = sum(r["n_pred"] for r in rows)
    g = sum(r["n_gold"] for r in rows)
    return 0.0 if tp == 0 else 2 * tp / (p + g)


def _qacc(rows) -> float | None:
    tot = sum(r["qual_total"] for r in rows)
    return None if tot == 0 else sum(r["qual_ok"] for r in rows) / tot


def bootstrap(a: dict, b: dict, reamostras: int, semente: int, confianca: float) -> dict:
    """Stratified paired bootstrap over devices of Δ = b - a for F1 and qualifier accuracy."""
    devs = sorted(a)
    strata = defaultdict(list)
    for d in devs:
        strata[a[d]["estrato"]].append(d)
    rng = random.Random(semente)
    df1, dq = [], []
    for _ in range(reamostras):
        sample = [rng.choice(ds) for ds in strata.values() for _ in ds]
        ra, rb = [a[d] for d in sample], [b[d] for d in sample]
        df1.append(_f1(rb) - _f1(ra))
        qa, qb = _qacc(ra), _qacc(rb)
        if qa is not None and qb is not None:
            dq.append(qb - qa)
    lo, hi = (1 - confianca) / 2, 1 - (1 - confianca) / 2

    def ic(xs):
        if not xs:
            return None
        xs = sorted(xs)
        return [xs[int(lo * (len(xs) - 1))], xs[int(hi * (len(xs) - 1))]]
    ra, rb = list(a.values()), list(b.values())
    qa, qb = _qacc(ra), _qacc(rb)
    return {"f1": [_f1(ra), _f1(rb)], "delta_f1": _f1(rb) - _f1(ra), "ic_delta_f1": ic(df1),
            "acuracia_qualificadores": [qa, qb],
            "delta_qualificadores": None if qa is None or qb is None else qb - qa, "ic_delta_qualificadores": ic(dq)}


def taxa_rastreavel(preds: list[dict], gold_devs: set[str]) -> float | None:
    """Fraction of predictions on gold devices whose ``dispositivo`` names exactly one gold device (Phase 1:
    a string, not a list). Predictions without a device count as not traceable."""
    rel = [p for p in preds if p.get("dispositivo") in gold_devs or set(p.get("source_regulatory_chunk_ids") or ()) & gold_devs]
    if not rel:
        return None
    return sum(isinstance(p.get("dispositivo"), str) and p["dispositivo"] in gold_devs for p in rel) / len(rel)


def avaliar(criterio: dict, res: dict, rastreavel: float | None, custos: tuple | None, duplicatas: dict | None) -> list:
    out = []
    for c in criterio["criterios"]:
        r = {"id": c["id"], "nome": c["nome"]}
        if c["id"] == 1:
            ic = res["ic_delta_f1"]
            r["valor"], r["passa"] = ic, (ic[0] > c["limiar"]) if ic else "nao_avaliado"
        elif c["id"] == 2:
            d, ic = res["delta_qualificadores"], res["ic_delta_qualificadores"]
            r["valor"] = [d, ic]
            r["passa"] = "nao_avaliado" if d is None or not ic else (d >= c["delta_minimo"] and ic[0] > c["limiar"])
        elif c["id"] == 3:
            r["valor"], r["passa"] = rastreavel, "nao_avaliado" if rastreavel is None else rastreavel >= c["limiar"]
        elif c["id"] == 4:
            r["valor"] = duplicatas
            r["passa"] = "nao_avaliado" if duplicatas is None else not any(
                v.get("piora_alem_do_ic") for v in duplicatas.values())
        elif c["id"] == 5:
            r["valor"] = None if not custos else custos[1] / custos[0]
            r["passa"] = "nao_avaliado" if not custos else custos[1] / custos[0] <= c["limiar"]
        out.append(r)
    return out


def _jsonl(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--legacy", required=True)
    ap.add_argument("--novo", required=True)
    ap.add_argument("--criterio", default=str(CONFIGS_DIR / "eval/criterio_ganho_v2.yaml"))  # D03/D10
    ap.add_argument("--mapa", help="JSON surface form -> canonical label, applied to both sides")
    ap.add_argument("--custo-legacy", type=float)
    ap.add_argument("--custo-novo", type=float)
    ap.add_argument("--duplicatas", help="JSON {estrato: {piora_alem_do_ic: bool}} from score_merge_gold runs")
    ap.add_argument("--reamostras", type=int)
    ap.add_argument("--out", default=str(EVAL_DIR / "comparacao_pareada.json"))
    args = ap.parse_args(argv)
    criterio = yaml.safe_load(Path(args.criterio).read_text(encoding="utf-8"))
    cmp_ = criterio["comparacao"]
    gold = _jsonl(args.gold)
    mapa = json.loads(Path(args.mapa).read_text(encoding="utf-8")) if args.mapa else None
    leg, novo = _jsonl(args.legacy), _jsonl(args.novo)
    a, b = contar(gold, leg, mapa), contar(gold, novo, mapa)
    res = bootstrap(a, b, args.reamostras or cmp_["reamostras"], cmp_["semente"], cmp_["confianca"])
    rast = taxa_rastreavel(novo, {g["dispositivo"] for g in gold})
    custos = (args.custo_legacy, args.custo_novo) if args.custo_legacy and args.custo_novo else None
    dup = json.loads(Path(args.duplicatas).read_text(encoding="utf-8")) if args.duplicatas else None
    crit = avaliar(criterio, res, rast, custos, dup)
    out = {"schema_version": "comparacao_pareada.v1", "criterio_versao": criterio["versao"],
           "dispositivos": len(gold), "gold_sintetico": any(g.get("sintetico") for g in gold), **res,
           "taxa_rastreavel_novo": rast, "criterios": crit,
           "substitui": all(c["passa"] is True for c in crit)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
