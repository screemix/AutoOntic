"""Sample entity-merge decisions of a finished run into a gold-annotation file.

Laudo pt_aneel_rag, item 10: the entity merges (entity_dedup, Stage C
included) were only judged by reading a few examples. This writes a JSONL a
person labels, one pair per line, in three strata:

    facil      two variants merged into one entity whose names are equal
               (after normalization) and only the type differs;
    dificil    the least similar pair of names merged into one entity, when
               their token Jaccard is < --jaccard (0.34, the laudo's §5.3 cut);
    separado   two DIFFERENT entities, one the nearest neighbour of the other
               by embedding with cosine >= --min-cos: a missed duplicate if
               they are the same thing. Its population counts only these
               nearest-neighbour pairs, so the missed-duplicate estimate of
               score_merge_gold.py is a lower bound.

Each line: {"id", "estrato", "a": {...}, "b": {...}, "cosseno"?, "rotulo": null,
"nota": ""}, where a/b carry the entity id, name, type and up to two example
statements from the triplets (subject/relation/object plus where it came from).
Label "rotulo" as "mesmo", "diferente" or "incerto". The population of each
stratum goes to ``<output>.meta.json`` so score_merge_gold.py can extrapolate.

    python -m scripts.eval.sample_merge_gold --run output/runs/pt_aneel_rag/checkpoints/run_1 \\
        --config configs/pt_aneel/pt_aneel_rag.yaml --triplets data/processed/pt_aneel_rag/triplets.jsonl \\
        --n-por-estrato 60 --output data/annotation/merge_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from src.ontodisco.paths import CONFIGS_DIR, run_dir

logger = logging.getLogger(__name__)

_COMPOUND = re.compile(r"^(.*)\s\[([^\[\]]+)\]\s*$")
_TOKEN = re.compile(r"\w+")
STRATA = ("facil", "dificil", "separado")


def split_form(form: str) -> tuple[str, str]:
    """'tarifa tusd [tarifa]' -> ('tarifa tusd', 'tarifa')."""
    m = _COMPOUND.match(form)
    return (m.group(1).strip(), m.group(2).strip()) if m else (form.strip(), "")


def _norm(text: str) -> str:
    from src.ontodisco.dedup.dedup_base import normalize_label

    return normalize_label(text)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(_norm(text)))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 1.0


def _variants(entity) -> list[tuple[str, str]]:
    """Distinct (name, type) variants of a merged entity, by normalized form."""
    seen: dict[tuple[str, str], tuple[str, str]] = {}
    for form in entity.surface_forms:
        name, type_label = split_form(form)
        seen.setdefault((_norm(name), _norm(type_label)), (name, type_label))
    return list(seen.values())


def merged_pairs(entities: dict, jaccard_cut: float) -> dict[str, list[tuple]]:
    """facil / dificil candidates: (entity_id, variant a, variant b, jaccard)."""
    out: dict[str, list[tuple]] = {"facil": [], "dificil": []}
    for eid, entity in entities.items():
        if getattr(entity, "is_literal", False):
            continue
        variants = _variants(entity)
        if len(variants) < 2:
            continue
        by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for v in variants:
            by_name[_norm(v[0])].append(v)
        same_name = next((vs for vs in by_name.values() if len(vs) > 1), None)
        if same_name is not None:
            out["facil"].append((eid, same_name[0], same_name[1], 1.0))
        names = list(by_name.values())
        if len(names) > 1:
            best = None
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    score = jaccard(names[i][0][0], names[j][0][0])
                    if best is None or score < best[3]:
                        best = (eid, names[i][0], names[j][0], score)
            if best[3] < jaccard_cut:
                out["dificil"].append(best)
    return out


def separated_pairs(
    entities: dict, type_labels: dict[str, str], embed: Callable[[list[str]], np.ndarray],
    min_cos: float, text_form: str = "label_type", batch: int = 1024,
) -> list[tuple]:
    """Mutual-or-not nearest neighbours among DIFFERENT entities with cosine
    >= min_cos: (entity a, entity b, cosine), each unordered pair once."""
    from src.ontodisco.dedup.entity_dedup import entity_embedding_text

    ids = [eid for eid, e in entities.items() if not getattr(e, "is_literal", False)]
    if len(ids) < 2:
        return []
    texts = [entity_embedding_text(entities[eid].canonical_label,
                                   type_labels.get(entities[eid].primary_type_id or "", ""), text_form)
             for eid in ids]
    vectors = np.asarray(embed(texts), dtype=np.float32)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)
    pairs: dict[tuple[str, str], float] = {}
    for start in range(0, len(ids), batch):
        sims = vectors[start:start + batch] @ vectors.T
        for row in range(sims.shape[0]):
            sims[row, start + row] = -1.0          # never the entity itself
        best = sims.argmax(axis=1)
        for row, col in enumerate(best):
            cos = float(sims[row, col])
            if cos >= min_cos:
                key = tuple(sorted((ids[start + row], ids[col])))
                pairs[key] = max(cos, pairs.get(key, -1.0))
    return [(a, b, cos) for (a, b), cos in pairs.items()]


def example_statements(triplets_path: Optional[Path], wanted: set[str], per_label: int = 2) -> dict[str, list[str]]:
    """Up to per_label example statements for each wanted surface name
    (normalized), read in one pass over the triplets JSONL."""
    found: dict[str, list[str]] = defaultdict(list)
    if triplets_path is None or not wanted:
        return found
    with open(triplets_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for side in ("subject", "object"):
                key = _norm(str(row.get(side) or ""))
                if key in wanted and len(found[key]) < per_label:
                    where = str(row.get("source_window_context") or "").split("\n", 1)[0]
                    found[key].append(
                        f"{row.get('subject')} [{row.get('subject_type')}] — {row.get('relation')} → "
                        f"{row.get('object')} [{row.get('object_type')}]  ({where or row.get('source_essay_id')})")
    return found


def _side(entity_id: str, name: str, type_label: str, examples: dict) -> dict:
    return {"entidade": entity_id, "nome": name, "tipo": type_label, "exemplos": examples.get(_norm(name), [])}


def build_sample(
    entities: dict, type_labels: dict[str, str], n_per_stratum: int, seed: int,
    jaccard_cut: float = 0.34, min_cos: float = 0.63,
    embed: Optional[Callable[[list[str]], np.ndarray]] = None, text_form: str = "label_type",
    triplets_path: Optional[Path] = None,
) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    pools = merged_pairs(entities, jaccard_cut)
    pools["separado"] = separated_pairs(entities, type_labels, embed, min_cos, text_form) if embed else []
    meta = {"populacao": {s: len(pools[s]) for s in STRATA}, "seed": seed, "jaccard": jaccard_cut,
            "min_cos": min_cos, "embedding_text": text_form,
            "entidades": len(entities)}
    chosen = {s: rng.sample(pools[s], min(n_per_stratum, len(pools[s]))) for s in STRATA}
    names = {_norm(v[0]) for s in ("facil", "dificil") for _, a, b, _ in chosen[s] for v in (a, b)}
    names |= {_norm(entities[e].canonical_label) for a, b, _ in chosen["separado"] for e in (a, b)}
    examples = example_statements(triplets_path, names)
    rows = []
    for stratum in ("facil", "dificil"):
        for i, (eid, a, b, score) in enumerate(chosen[stratum]):
            rows.append({"id": f"{stratum}-{i:03d}", "estrato": stratum,
                         "a": _side(eid, a[0], a[1], examples), "b": _side(eid, b[0], b[1], examples),
                         "jaccard": round(score, 3), "rotulo": None, "nota": ""})
    for i, (ea, eb, cos) in enumerate(chosen["separado"]):
        sides = []
        for eid in (ea, eb):
            e = entities[eid]
            sides.append(_side(eid, e.canonical_label, type_labels.get(e.primary_type_id or "", ""), examples))
        rows.append({"id": f"separado-{i:03d}", "estrato": "separado", "a": sides[0], "b": sides[1],
                     "cosseno": round(cos, 3), "rotulo": None, "nota": ""})
    return rows, meta


def _type_labels(run: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for name in ("type_dedup.pkl", "hierarchy_induction.pkl"):
        path = run / name
        if not path.exists():
            continue
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if hasattr(obj, "items"):
            labels.update({tid: t.canonical_label for tid, t in obj.items.items()})
        for st in getattr(obj, "synthesized_types", []) or []:
            labels.setdefault(st.type_id, st.canonical_label)
    return labels


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=str(run_dir("pt_aneel_rag") / "checkpoints/run_1"))
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pt_aneel/pt_aneel_rag.yaml"),
                        help="embedding model, pooling, text form and default --min-cos")
    parser.add_argument("--triplets", help="triplets JSONL for example statements (optional)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-por-estrato", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jaccard", type=float, default=0.34)
    parser.add_argument("--min-cos", type=float, help="default: entity_canonicalization.similarity_threshold")
    parser.add_argument("--sem-separados", action="store_true", help="skip the embedding (no 'separado' stratum)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from src.ontodisco.core.pipeline import load_config

    config = load_config(args.config)
    run = Path(args.run)
    with open(run / "entity_dedup.pkl", "rb") as f:
        entities = pickle.load(f).items
    embed = None
    if not args.sem_separados:
        from src.ontodisco.dedup.dedup_base import ContrieverEmbedder

        embedder = ContrieverEmbedder(model_name=config.embedding.contriever_model, device=config.embedding.device,
                                      pooling=config.embedding.pooling, prefix=config.embedding.prefix)
        embed = lambda texts: embedder.embed(texts, batch_size=config.embedding.embed_batch_size)  # noqa: E731
    min_cos = args.min_cos if args.min_cos is not None else config.entity_canonicalization.similarity_threshold
    rows, meta = build_sample(
        entities, _type_labels(run), args.n_por_estrato, args.seed, jaccard_cut=args.jaccard, min_cos=min_cos,
        embed=embed, text_form=config.entity_canonicalization.embedding_text,
        triplets_path=Path(args.triplets) if args.triplets else None)
    meta["run"] = str(run)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(str(output) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {s: sum(r["estrato"] == s for r in rows) for s in STRATA}
    logger.info("%d pares em %s (%s); população %s", len(rows), output, counts, meta["populacao"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
