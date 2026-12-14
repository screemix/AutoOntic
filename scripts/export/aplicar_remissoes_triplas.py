"""D12: resolve bare references in triples that were ALREADY extracted, with the chunker's remissões.

Deterministic, no LLM: src/ontodisco/normative/remissoes.aplicar_remissoes over each row's
``source_regulatory_chunk_ids``. Adds ``*_remissao``/``*_eli`` fields; never rewrites subject/object.

    python -m scripts.export.aplicar_remissoes_triplas --triplets data/processed/pilot/triplets.jsonl \
        --chunks data/interim/pilot/chunks.jsonl --output data/processed/pilot/triplets.remissoes.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ontodisco.normative.remissoes import aplicar_remissoes


def aplicar(rows: list[dict], chunks: dict[str, dict]) -> dict:
    stats = {"triplas": len(rows), "resolvidas": 0}
    for row in rows:
        ids = row.get("source_regulatory_chunk_ids") or []
        mapa = {i: {"chunk_id": i, "remissoes": [r for r in (chunks.get(i, {}).get("remissoes") or [])
                                                  if not r.startswith("não resolvida")]} for i in ids}
        aplicar_remissoes([row], mapa)
        stats["resolvidas"] += any(k.endswith("_remissao") for k in row)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--triplets", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if Path(args.output).resolve() == Path(args.triplets).resolve():
        raise SystemExit("--output must differ from --triplets")
    chunks = {}
    for line in open(args.chunks, encoding="utf-8"):
        c = json.loads(line)
        r = c.get("remissoes")
        c["remissoes"] = json.loads(r) if isinstance(r, str) else (r or [])
        chunks[c["chunk_id"]] = c
    rows = [json.loads(x) for x in open(args.triplets, encoding="utf-8") if x.strip()]
    stats = aplicar(rows, chunks)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
