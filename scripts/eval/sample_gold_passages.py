"""Sample passages from a document corpus into a gold-annotation template.

Reads the JSON array written by src/ontodisco/corpus/pdf_to_corpus.py and writes the
format scripts/eval/score_gold.py reads, with empty ``types``/``triples``
for a person to fill in:

    {"sentences": [{"id": "ren_1095_2024#12", "text": "...", "types": [], "triples": []}, ...]}

Passages are the paragraphs the converter separates with blank lines
(articles, §, numbered items), kept when their length is within
[--min-chars, --max-chars]. Sampling is spread evenly over documents and
reproducible with --seed. Annotate each triple as
{"subject", "relation", "object", "subject_type", "object_type"} using only
what the passage states.

    python -m scripts.eval.sample_gold_passages --documents data/interim/pt_aneel/docs.json \\
        --n 80 --output data/annotation/pt_aneel_gold_template.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


def passages(content: str, min_chars: int, max_chars: int) -> list[tuple[int, str]]:
    found = []
    for index, block in enumerate(re.split(r"\n\s*\n", content)):
        text = " ".join(block.split())
        if min_chars <= len(text) <= max_chars and not re.fullmatch(r"[\W\d…]+", text):
            found.append((index, text))
    return found


def sample(documents: list[dict], n: int, seed: int, min_chars: int, max_chars: int) -> list[dict]:
    rng = random.Random(seed)
    pools = {}
    for doc in documents:
        items = passages(doc.get("content") or "", min_chars, max_chars)
        rng.shuffle(items)
        if items:
            pools[str(doc["id"])] = items
    chosen = []
    while len(chosen) < n and any(pools.values()):
        for doc_id in sorted(pools):
            if pools[doc_id] and len(chosen) < n:
                index, text = pools[doc_id].pop()
                chosen.append({"id": f"{doc_id}#{index}", "text": text, "types": [], "triples": []})
    return chosen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-chars", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=1200)
    args = parser.parse_args(argv)
    documents = json.loads(Path(args.documents).read_text(encoding="utf-8"))
    chosen = sample(documents, args.n, args.seed, args.min_chars, args.max_chars)
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite annotations")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sentences": chosen}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(chosen)} passages to {out}")
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
