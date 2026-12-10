"""Relation definitions for canonicalization, in the style of EDC (Zhang & Soh, 2024): §4.2 step 5.

``canonicalization.definitions: true`` makes ``relation_dedup`` embed each relation form as
"<form>: <definition>" instead of the bare form, so that forms that look alike but state different
things (modality, direction, polarity) land farther apart before the LLM merge. Definitions come from
``prompts/pt/relation_definition.txt``, in batches, and are cached in a JSON file keyed by form, so a
resumed run or a second run over the same forms does not pay again.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

PROMPT_KEY = "relation_definition"


def tipos_por_relacao(triplets, max_tipos: int = 4) -> dict[str, dict[str, list[str]]]:
    """Most frequent subject/object types of each relation form (qualifier relations: object side only)."""
    subj, obj = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for t in triplets:
        r = (t.get("relation") or "").strip()
        if r:
            subj[r][(t.get("subject_type") or "").strip()] += 1
            obj[r][(t.get("object_type") or "").strip()] += 1
        for q in t.get("qualifiers") or ():
            if isinstance(q, dict) and (qr := (q.get("relation") or "").strip()):
                obj[qr][(q.get("object_type") or "").strip()] += 1
    top = lambda d: [k for k, _ in sorted(d.items(), key=lambda x: -x[1]) if k][:max_tipos]  # noqa: E731
    return {r: {"subject_types": top(subj.get(r, {})), "object_types": top(obj.get(r, {}))}
            for r in set(subj) | set(obj)}


def gerar_definicoes(forms, tipos, llm, *, cache_path: Path | None = None, batch_size: int = 40,
                     prompt: str | None = None) -> dict[str, str]:
    """{form: definition} for every form; missing answers are retried once per batch, then left out
    (the form is then embedded bare, as in the legacy path)."""
    cache: dict[str, str] = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    system = prompt if prompt is not None else (getattr(llm, "prompts", {}) or {}).get(PROMPT_KEY, "")
    if not system.strip():
        raise RuntimeError("relation_definition prompt is empty")
    todo = [f for f in dict.fromkeys(forms) if f not in cache]
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        for _attempt in range(2):
            missing = [f for f in batch if f not in cache]
            if not missing:
                break
            payload = {"relations": [{"relation": f, **tipos.get(f, {"subject_types": [], "object_types": []})}
                                     for f in missing]}
            try:
                out = llm.get_completion(system, json.dumps(payload, ensure_ascii=False))
            except Exception as e:  # a failed batch keeps the legacy (bare) embedding for its forms
                logger.warning("relation_definition batch failed: %s", e)
                continue
            defs = out.get("definitions") if isinstance(out, dict) else None
            if isinstance(defs, dict):
                for f in missing:
                    d = defs.get(f)
                    if isinstance(d, str) and d.strip():
                        cache[f] = d.strip()
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=0, sort_keys=True),
                                        encoding="utf-8")
    got = {f: cache[f] for f in forms if f in cache}
    logger.info("Definições de relação: %d/%d formas definidas (%d já em cache)",
                len(got), len(set(forms)), len(set(forms)) - len(todo))
    return got


def texto_embedding(definicoes: dict[str, str]):
    """embedding_text_fn for dedup_base.deduplicate_with_rounds, which passes *normalized* labels:
    "<label>: <definition>", or the bare label when the form has no definition."""
    from src.ontodisco.dedup.dedup_base import normalize_label

    by_norm = {}
    for form, d in definicoes.items():
        by_norm.setdefault(normalize_label(form), d)

    def fn(label: str) -> str:
        d = by_norm.get(label) or definicoes.get(label)
        return f"{label}: {d}" if d else label
    return fn
