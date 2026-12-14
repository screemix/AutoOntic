"""Corpus of the development windows (configs/eval/janelas_dev.yaml), for cheap real runs.

    python -m scripts.eval.build_dev_corpus --output output/eval/dev/docs_struct.json [--marcadores]

Each dev window of the pilot corpus becomes one record ``<doc_id>@<window index>`` holding exactly
that window's chunks (from data/interim/pilot/chunks.jsonl), packed again by ``to_corpus.build_document``
with the pilot budget (6000 / 3000 chars). With markers a window may split in two; the record id
keeps the legacy window it came from, so outputs stay comparable with the legacy triples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.ontodisco.paths import CONFIGS_DIR
from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.chunking.to_corpus import build_document


def build(dev_yaml: Path, markers: bool, pack: int = 6000, table_pack: int = 3000,
          remissoes: bool = False) -> list[dict]:
    cfg = yaml.safe_load(dev_yaml.read_text(encoding="utf-8"))
    corpus = {d["id"]: d for d in json.loads(Path(cfg["corpus"]).read_text(encoding="utf-8"))}
    chunks = {}
    with open(cfg["chunks"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                chunks[c["chunk_id"]] = c
    out = []
    for w in cfg["janelas"]:
        doc, idx = w["id"].rsplit("::", 1)
        ids = corpus[doc]["windows"][int(idx)]["meta"]["regulatory_chunk_ids"]
        rec = build_document(f"{doc}@{idx}", [RegulatoryChunk.from_dict(chunks[i]) for i in ids],
                             pack, table_pack, markers, remissoes)
        rec["janela_legacy"] = w["id"]
        out.append(rec)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--janelas", type=Path, default=CONFIGS_DIR / "eval/janelas_dev.yaml")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--marcadores", action="store_true")
    ap.add_argument("--remissoes", action="store_true")
    args = ap.parse_args(argv)
    corpus = build(args.janelas, args.marcadores, remissoes=args.remissoes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(corpus)} registros, {sum(len(d['windows']) for d in corpus)} janelas -> {args.output}")
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
