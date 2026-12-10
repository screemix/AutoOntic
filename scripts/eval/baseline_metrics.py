"""Proxy metrics of an extraction run, without LLM and without a gold set.

    python -m scripts.eval.baseline_metrics --label piloto \
        --triplas data/processed/pilot/triplets.jsonl --chunks data/interim/pilot/chunks.jsonl \
        [--checkpoints output/runs/pt_aneel_rag/checkpoints/run_1] --out output/eval/baseline_v0.json

Each call writes one section (``--label``) into ``--out``, keeping other sections, so the
same file can hold the pilot and the full run. Accepts any triples JSONL (legacy or
``schema_version`` >= 2). Metric definitions (see docs/reports/IMPLEMENTACAO_MELHORIAS_TRIPLAS.md):

* ``um_dispositivo``: triples whose ``source_dispositivos`` has exactly one entry, or that
  carry a valid ``dispositivo`` (per-device provenance, phase 1).
* ``offsets_de_janela``: triples with ``source_char_start == source_context_start`` and no
  chunk-relative offset, i.e. offsets that only locate the window.
* ``referencias_soltas``: canonical entities whose label is a structural reference with no
  act (``triplas.ref_kind``), and their occurrences. Needs ``--checkpoints``.
* ``rotulos_prazo`` / ``qualificadores_vigencia``: distinct deadline-like qualifier labels
  and the number of validity-like qualifiers (folded regexes ``_PRAZO`` / ``_VIGENCIA``).
* ``entidades_agentes``: canonical entities holding a surface form of each agent
  (``AGENTES``). Needs ``--checkpoints``.
* ``cobertura_gatilhos``: over deontic triples attributed to one device, the fraction of
  (triple, trigger) pairs in scope that the triple covers (``dispositivos.scope``).
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path

from src.ontodisco.chunking.audit.triplas import ref_kind
from src.ontodisco.normative.dispositivos import TRIGGERS, attribute, fold, is_deontic, scope

_PRAZO = re.compile(r"\bprazo|antecedenc")
_VIGENCIA = re.compile(r"vigenc|vigor\b|revogad|revoga")
_TYPE_SUFFIX = re.compile(r"\s*\[[^\]]*\]\s*$")

# folded surface forms (type suffix removed) that name each agent
AGENTES = {
    "distribuidora": {
        "distribuidora", "distribuidora de energia eletrica", "distribuidora de energia",
        "concessionaria de distribuicao", "concessionaria de servico publico de distribuicao de energia eletrica",
        "agente de distribuicao", "agente de distribuicao de energia eletrica", "distribuidora acessada",
        "concessionaria ou permissionaria de distribuicao",
    },
    "ccee": {"ccee", "camara de comercializacao de energia eletrica"},
    "aneel": {"aneel", "agencia nacional de energia eletrica"},
}


def _norm(form: str) -> str:
    return re.sub(r"\s+", " ", fold(_TYPE_SUFFIX.sub("", form))).strip()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 2) if n else None


def triple_metrics(triplas: Path, chunks: dict[str, dict]) -> dict:
    n = one = window_offsets = 0
    origem = Counter()
    prazo_labels: set[str] = set()
    vig = 0
    pairs = Counter()
    covered = Counter()
    deontic = attributed = 0
    for t in read_jsonl(triplas):
        n += 1
        disp = t.get("dispositivo")
        valid = disp is not None and disp in (t.get("source_regulatory_chunk_ids") or [disp])
        if valid or len(t.get("source_dispositivos") or []) == 1:
            one += 1
        if valid:
            origem[t.get("dispositivo_origem", "llm")] += 1
        if t.get("source_char_start") == t.get("source_context_start") and "dispositivo_char_start" not in t:
            window_offsets += 1
        for q in t.get("qualifiers") or []:
            lab = fold(q.get("relation", ""))
            if _PRAZO.search(lab):
                prazo_labels.add(lab)
            if _VIGENCIA.search(lab):
                vig += 1
        if not is_deontic(t):
            continue
        deontic += 1
        cid = disp if valid else attribute(
            t, [chunks[c] for c in t.get("source_regulatory_chunk_ids") or [] if c in chunks])
        if cid is None or cid not in chunks:
            continue
        attributed += 1
        sc = scope(t, chunks[cid]["texto"])
        for k in sc.kinds:
            pairs[k] += 1
            if k not in sc.missing:
                covered[k] += 1
    total_pairs, total_cov = sum(pairs.values()), sum(covered.values())
    return {
        "triplas": n,
        "um_dispositivo": {"n": one, "pct": _pct(one, n), "origem": dict(origem)},
        "offsets_de_janela": {"n": window_offsets, "pct": _pct(window_offsets, n)},
        "rotulos_prazo": {"distintos": len(prazo_labels), "rotulos": sorted(prazo_labels)},
        "qualificadores_vigencia": vig,
        "cobertura_gatilhos": {
            "triplas_deonticas": deontic, "atribuidas_a_um_dispositivo": attributed,
            "pares": total_pairs, "cobertos": total_cov, "pct": _pct(total_cov, total_pairs),
            "por_tipo": {k: {"pares": pairs[k], "cobertos": covered[k], "pct": _pct(covered[k], pairs[k])}
                         for k in TRIGGERS},
        },
    }


def checkpoint_metrics(ckpt: Path) -> dict:
    ent = pickle.load((ckpt / "entity_dedup.pkl").open("rb"))
    soltas, occ = 0, 0
    agentes = {a: [] for a in AGENTES}
    for item in ent.items.values():
        if ref_kind(_norm(item.canonical_label)):
            soltas += 1
            occ += sum(item.surface_form_counts.values())
        forms = {_norm(f) for f in item.surface_forms}
        for a, names in AGENTES.items():
            if forms & names:
                agentes[a].append(item.item_id)
    return {
        "referencias_soltas": {"entidades": soltas, "ocorrencias": occ},
        "entidades_agentes": {a: {"n": len(ids), "ids": sorted(ids)} for a, ids in agentes.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--triplas", type=Path, required=True)
    ap.add_argument("--chunks", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    chunks = {c["chunk_id"]: c for c in read_jsonl(args.chunks)}
    section = {"triplas_path": str(args.triplas).replace("\\", "/"), **triple_metrics(args.triplas, chunks)}
    if args.checkpoints:
        section["checkpoints"] = str(args.checkpoints).replace("\\", "/")
        section.update(checkpoint_metrics(args.checkpoints))
    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    out[args.label] = section
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    brief = {k: v for k, v in section.items() if k not in ("rotulos_prazo",)}
    print(json.dumps(brief, ensure_ascii=False)[:2000])
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    raise SystemExit(main())
