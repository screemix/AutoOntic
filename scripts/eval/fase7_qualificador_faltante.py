"""Phase 7 (§4.2 step 7): run the regex missing-qualifier check over the pilot's legacy triples. No LLM.

Writes output/eval/fase7.json (counts, the three report cases, a sample for annotation) and
output/eval/fila_reextracao_piloto.jsonl (one entry per device to re-extract).

    python -m scripts.eval.fase7_qualificador_faltante
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from src.ontodisco.normative.qualificador_faltante import marcar, normativa
from src.ontodisco.paths import EVAL_DIR, interim, processed

CASOS = {18490: "condição", 17814: "exceção", 21342: "prazo"}


def main() -> None:
    chunks = {}
    for line in open(interim("pilot", "chunks.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        chunks[c["chunk_id"]] = c
    rows = [json.loads(line) for line in open(processed("pilot"), encoding="utf-8")]
    out, fila = marcar(rows, chunks)
    marked = [i for i, t in enumerate(out) if "qualificador_faltante" in t]
    rng = random.Random(7)
    res = {
        "schema_version": "fase7.v1",
        "triplas": len(rows), "normativas": sum(map(normativa, rows)), "marcadas": len(marked),
        "por_tipo": dict(collections.Counter(k for i in marked for k in out[i]["qualificador_faltante"])),
        "dispositivos_na_fila": len(fila),
        "casos_relatorio": {str(n): {"esperado": k, "marcado": out[n - 1].get("qualificador_faltante"),
                                     "tripla": [rows[n - 1]["subject"], rows[n - 1]["relation"], rows[n - 1]["object"]]}
                            for n, k in CASOS.items()},
        "amostra_para_anotacao": [{"linha": i + 1, "faltante": out[i]["qualificador_faltante"],
                                   "tripla": [out[i]["subject"], out[i]["relation"], out[i]["object"]],
                                   "qualificadores": [q.get("relation") for q in out[i].get("qualifiers") or []]}
                                  for i in sorted(rng.sample(marked, min(30, len(marked))))],
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "fase7.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(EVAL_DIR / "fila_reextracao_piloto.jsonl", "w", encoding="utf-8") as f:
        for e in fila:
            f.write(json.dumps(e, ensure_ascii=False) + chr(10))
    print(json.dumps({k: v for k, v in res.items() if k != "amostra_para_anotacao"}, ensure_ascii=False))


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    main()
