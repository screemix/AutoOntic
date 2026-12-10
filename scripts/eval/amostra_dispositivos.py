"""Stratified device sample and annotation template (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.3).

The annotation unit is the device (chunk). The sample is drawn from the current corpus: the latest Expression of
each Work (scripts/export/export_kg_formats.obra_expressao; 55 Works in December 2026), with a fixed seed and the
report's strata:

    REN texto 200 (>= 50% with "desde que", "exceto", "salvo", a deadline or "nova redação"),
    PRODIST texto 130, PRODIST tabela 70, PRORET texto 130, PRORET tabela 70.

Writes the template (one JSON line per device: id, stratum, text, empty ``fatos`` to fill in by the guide's
rules) and a manifest with the counts. When a stratum has fewer devices than asked, it takes all of them
and the manifest says so.

    python -m scripts.eval.amostra_dispositivos --chunks data/interim/pt_aneel_rag/chunks.jsonl \
        --output output/eval/gold_dispositivos_template.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

from scripts.export.export_kg_formats import obra_expressao
from src.ontodisco.paths import EVAL_DIR, interim

ESTRATOS = {("REN", "texto"): 200, ("PRODIST", "texto"): 130, ("PRODIST", "tabela"): 70,
            ("PRORET", "texto"): 130, ("PRORET", "tabela"): 70}
SOBREAMOSTRA = re.compile(r"\bdesde que\b|\bexceto\b|\bsalvo\b|\bem ate \d+|\bno prazo de\b|\bnova redacao\b")
FATO_MODELO = {"subject": "", "relation": "", "object": "", "tipo_enunciado": "", "qualifiers": []}


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", (s or "").lower()) if not unicodedata.combining(c))


def vigentes(doc_ids) -> set[str]:
    """Doc ids that are the latest Expression of their Work (by the Expression's date, then id)."""
    best: dict[str, tuple[str, str]] = {}
    for d in doc_ids:
        ids = obra_expressao(d)
        if not ids:
            continue
        obra, expr = ids
        key = (expr.rsplit("@", 1)[-1], expr)
        if obra not in best or key > best[obra][0]:
            best[obra] = (key, d)
    return {d for _, d in best.values()}


def amostrar(chunks: list[dict], semente: int = 20261209, estratos: dict | None = None) -> tuple[list[dict], dict]:
    estratos = estratos or ESTRATOS
    docs = vigentes({c["doc_id"] for c in chunks})
    pool: dict[tuple, list[dict]] = {k: [] for k in estratos}
    for c in chunks:
        k = (c.get("familia"), c.get("tipo_bloco"))
        if c["doc_id"] in docs and k in pool and c.get("status_vigencia", "vigente") == "vigente":
            pool[k].append(c)
    rng = random.Random(semente)
    out, manifest = [], {"semente": semente, "obras_vigentes": len(docs), "estratos": {}}
    for k, n in estratos.items():
        cands = sorted(pool[k], key=lambda c: c["chunk_id"])
        if k == ("REN", "texto"):
            com = [c for c in cands if SOBREAMOSTRA.search(_fold(c.get("texto")))]
            sem = [c for c in cands if not SOBREAMOSTRA.search(_fold(c.get("texto")))]
            a = rng.sample(com, min(len(com), max(n // 2, n - len(sem))))
            b = rng.sample(sem, min(len(sem), n - len(a)))
            pick = a + b
            manifest["estratos"]["/".join(k)] = {"pedido": n, "sorteado": len(pick), "com_pista": len(a),
                                                 "disponivel": len(cands)}
        else:
            pick = rng.sample(cands, min(n, len(cands)))
            manifest["estratos"]["/".join(k)] = {"pedido": n, "sorteado": len(pick), "disponivel": len(cands)}
        for c in sorted(pick, key=lambda c: c["chunk_id"]):
            out.append({"dispositivo": c["chunk_id"], "estrato": "/".join(k), "doc_id": c["doc_id"],
                        "breadcrumb": c.get("breadcrumb"), "texto": c.get("texto"), "fatos": []})
    manifest["total"] = len(out)
    manifest["modelo_de_fato"] = FATO_MODELO
    return out, manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default=str(interim("pt_aneel_rag", "chunks.jsonl")))
    ap.add_argument("--output", default=str(EVAL_DIR / "gold_dispositivos_template.jsonl"))
    ap.add_argument("--semente", type=int, default=20261209)
    args = ap.parse_args(argv)
    chunks = [json.loads(line) for line in open(args.chunks, encoding="utf-8")]
    rows, manifest = amostrar(chunks, args.semente)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
