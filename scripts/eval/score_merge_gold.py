"""Score an annotated merge sample (scripts/eval/sample_merge_gold.py).

For the merged strata (facil, dificil) the share labelled "mesmo" is the merge
precision; for "separado" it is the share of nearest-neighbour pairs that are
missed duplicates. "incerto" and unlabelled lines are reported apart and left
out of the rates. Each rate has a 95% Wilson interval and, when the
``.meta.json`` written by the sampler is next to the file, an estimate over the
whole stratum population. For "separado" the population is only the
nearest-neighbour pairs above the threshold, so ``duplicatas_perdidas_estimadas_min``
is a lower bound on the duplicates left unmerged.

    python -m scripts.eval.score_merge_gold --gold data/annotation/merge_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

STRATA = ("facil", "dificil", "separado")
LABELS = ("mesmo", "diferente", "incerto")


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    if total == 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def score(rows: list[dict], meta: dict | None = None) -> dict:
    population = (meta or {}).get("populacao", {})
    out = {}
    for stratum in STRATA:
        lines = [r for r in rows if r.get("estrato") == stratum]
        counts = {label: sum(r.get("rotulo") == label for r in lines) for label in LABELS}
        counts["sem_rotulo"] = sum(r.get("rotulo") not in LABELS for r in lines)
        decided = counts["mesmo"] + counts["diferente"]
        rate = counts["mesmo"] / decided if decided else None
        name = "taxa_duplicata_perdida" if stratum == "separado" else "precisao_fusao"
        entry = {"amostra": len(lines), **counts, name: None if rate is None else round(rate, 3),
                 "ic95": wilson(counts["mesmo"], decided)}
        if rate is not None and population.get(stratum):
            key = "duplicatas_perdidas_estimadas_min" if stratum == "separado" else "fusoes_erradas_estimadas"
            share = rate if stratum == "separado" else 1 - rate
            entry[key] = round(share * population[stratum])
            entry["populacao"] = population[stratum]
        out[stratum] = entry
    return out


def load(path: Path) -> tuple[list[dict], dict | None]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta_path = Path(str(path) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    return rows, meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", required=True, type=Path)
    args = parser.parse_args(argv)
    rows, meta = load(args.gold)
    print(json.dumps(score(rows, meta), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
