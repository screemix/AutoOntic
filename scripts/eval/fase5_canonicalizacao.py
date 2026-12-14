"""Phase 5 measurements (§4.2 step 5): deterministic veto, qualifier labels, EDC definitions on a sample.

    python -m scripts.eval.fase5_canonicalizacao --out output/eval/fase5.json [--definicoes --amostra 300]

* veto + regência over the December relation_dedup checkpoints (full run and pilot), no LLM; writes
  grupos_relacoes_v2.json for the forms the regression cases cite to --fixtures-dir (default
  output/eval/regression_fixtures; pass tests/fixtures/regression to update the versioned fixture);
* closed-vocabulary mapping of the qualifier labels of the pilot's legacy triples, no LLM;
* with --definicoes: LLM definitions (relation_dedup stage model of --config) for the forms of the
  fused groups cited by the report plus a seeded random sample of pilot forms, and the cosine similarity
  (embedding model of --config) of cited bad pairs and of same-group pairs, bare vs "form: definition".
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import random
from pathlib import Path
from src.ontodisco.paths import CONFIGS_DIR, EVAL_DIR, REPO_ROOT, processed, run_dir

FULL = run_dir("pt_aneel_rag") / "checkpoints/run_1/relation_dedup.pkl"
PILOT = run_dir("pt_aneel_rag_pilot") / "checkpoints/run_1/relation_dedup.pkl"
# versioned regression fixtures: read here; written only when --fixtures-dir points at them
FIX = REPO_ROOT / "tests/fixtures/regression"
BAD_PAIRS = [("obrigatório", "obrigação"), ("observação", "deve observar"),
             ("pode suspender fornecimento com aviso prévio", "pode suspender fornecimento sem aviso prévio"),
             ("faturamento quando não atingido o limite mínimo", "faturamento quando ultrapassado o limite máximo"),
             ("responsável por", "responsável"), ("deve atender a", "tensão de operação")]
# "deve atender a" × "deve ser atendida por" is a good pair: inverse forms, oriented by relation_directions
GOOD_PAIRS = [("deve atender", "deve atender a"), ("deve atender a", "deve ser atendida por"),
              ("obrigação de", "tem obrigação de"),
              ("responsável por", "responsável por realizar"), ("observa", "observado"),
              ("obrigatório", "obrigatório para")]


def _veto(out: dict, fixtures_dir: Path) -> None:
    from src.ontodisco.normative.veto_canonico import canonicalizar_relacoes

    v1 = json.loads((FIX / "grupos_relacoes.json").read_text(encoding="utf-8"))
    v2 = {}
    for name, path, prefix in (("run_completo", FULL, ""), ("piloto", PILOT, "piloto:")):
        rel = pickle.load(path.open("rb"))
        res, log = canonicalizar_relacoes(rel)
        out.setdefault("veto", {})[name] = {
            "relacoes_antes": len(rel.items), "relacoes_depois": len(res.items),
            "formas_separadas": len(log["veto"]),
            "por_regra": dict(collections.Counter(x[3].split(":")[0] for x in log["veto"])),
            "unioes_regencia": len(log["regencia"]),
            "grupos_afetados": len({x[0] for x in log["veto"]}),
        }
        for f, gid in v1.items():
            if gid.startswith("piloto:") == bool(prefix) and f in res.surface_to_id:
                v2[f] = prefix + res.surface_to_id[f]
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    (fixtures_dir / "grupos_relacoes_v2.json").write_text(json.dumps(v2, ensure_ascii=False, indent=1, sort_keys=True),
                                                 encoding="utf-8")


def _qualificadores(out: dict) -> None:
    from src.ontodisco.normative.veto_canonico import canonizar_qualificador

    labels = collections.Counter()
    for line in open(processed("pilot"), encoding="utf-8"):
        for q in json.loads(line).get("qualifiers") or ():
            if isinstance(q, dict) and q.get("relation"):
                labels[q["relation"]] += 1
    total = sum(labels.values())
    mapped = collections.Counter()
    unmapped = collections.Counter()
    for lab, n in labels.items():
        c = canonizar_qualificador(lab)
        (mapped if c else unmapped)[c or lab] += n
    homonimo = labels.get("modalidade", 0)  # BDGD tariff modality ("COM", "CA"), not normative force
    real = sum(mapped.values()) - homonimo
    out["qualificadores_piloto_legacy"] = {
        "ocorrencias": total, "rotulos_distintos": len(labels),
        "mapeadas": real, "pct_mapeadas": round(100 * real / total, 1),
        "modalidade_homonimo_bdgd": homonimo,
        "por_rotulo_canonico": dict(mapped.most_common()),
        "nao_mapeados_top": dict(unmapped.most_common(25)),
    }


def _definicoes(out: dict, config: str, n: int, seed: int) -> None:
    import numpy as np

    from src.ontodisco.normative.definicoes import gerar_definicoes, tipos_por_relacao
    from src.ontodisco.core.pipeline import load_config
    from src.ontodisco.dedup.dedup_base import ContrieverEmbedder
    from src.ontodisco.llm.llm_client import llm_client_kwargs, stage_model
    from src.ontodisco.llm.openai_utils import LLMTripletExtractor

    cfg = load_config(config)
    rel = pickle.load(FULL.open("rb"))
    pil = pickle.load(PILOT.open("rb"))
    cited = set()
    for item in list(rel.items.values()) + list(pil.items.values()):
        if any(f in item.surface_forms for pair in BAD_PAIRS + GOOD_PAIRS for f in pair):
            cited |= set(item.surface_forms)
    rng = random.Random(seed)
    pool = sorted(set(pil.surface_to_id) - cited)
    forms = sorted(cited) + rng.sample(pool, min(n, len(pool)))
    triplets = [json.loads(line) for line in open(processed("pilot"), encoding="utf-8")]
    tipos = tipos_por_relacao(triplets)
    llm = LLMTripletExtractor(**llm_client_kwargs(cfg, model=stage_model(cfg.llm, "relation_dedup")))
    defs = gerar_definicoes(forms, tipos, llm, cache_path=EVAL_DIR / "fase5_definicoes.json")
    emb = ContrieverEmbedder(model_name=cfg.embedding.contriever_model, device=cfg.embedding.device,
                             pooling=cfg.embedding.pooling, prefix=cfg.embedding.prefix)

    def cos(pairs, with_def):
        txt = lambda f: f"{f}: {defs[f]}" if with_def and f in defs else f  # noqa: E731
        a = emb.embed([txt(x) for x, _ in pairs]); b = emb.embed([txt(y) for _, y in pairs])
        a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True)
        return [round(float(v), 3) for v in (a * b).sum(1)]

    res = {}
    for name, pairs in (("pares_ruins", BAD_PAIRS), ("pares_bons", GOOD_PAIRS)):
        pairs = [p for p in pairs if p[0] in defs and p[1] in defs]
        bare, wdef = cos(pairs, False), cos(pairs, True)
        res[name] = {"n": len(pairs), "cos_sem_definicao": dict(zip(map(" × ".join, pairs), bare)),
                     "cos_com_definicao": dict(zip(map(" × ".join, pairs), wdef)),
                     "media_sem": round(sum(bare) / len(bare), 3), "media_com": round(sum(wdef) / len(wdef), 3)}
    # threshold-free view: fraction of bad pairs that would still sit above the run's merge threshold
    thr = cfg.relation_canonicalization.similarity_threshold
    res["limiar_relacoes"] = thr
    for k in ("pares_ruins", "pares_bons"):
        for mode in ("sem", "com"):
            vals = list(res[k][f"cos_{mode}_definicao"].values())
            res[k][f"acima_do_limiar_{mode}"] = sum(v >= thr for v in vals)
    res["formas_definidas"] = len(defs)
    res["formas_pedidas"] = len(forms)
    res["exemplos_definicao"] = {f: defs[f] for p in BAD_PAIRS[:4] for f in p if f in defs}
    res["custo_usd"] = round(llm.calculate_cost(), 4)
    res["tokens"] = {"prompt": llm.prompt_tokens_num, "completion": llm.completion_tokens_num}
    out["definicoes_amostra"] = res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=EVAL_DIR / "fase5.json")
    ap.add_argument("--config", default=str(CONFIGS_DIR / "pt_aneel/pt_aneel_rag_pilot.yaml"))
    ap.add_argument("--fixtures-dir", type=Path, default=EVAL_DIR / "regression_fixtures",
                    help="where grupos_relacoes_v2.json goes (tests/fixtures/regression updates the fixture)")
    ap.add_argument("--definicoes", action="store_true")
    ap.add_argument("--amostra", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args(argv)
    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    _veto(out, args.fixtures_dir)
    _qualificadores(out)
    if args.definicoes:
        _definicoes(out, args.config, args.amostra, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "definicoes_amostra"}, ensure_ascii=False, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
