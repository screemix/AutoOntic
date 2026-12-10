"""
Filter extracted triplets that their own source passage does not support
========================================================================

Extraction only *asks* the model to stay faithful to the text; nothing checks
it. This step re-reads each source window (the evidence region recorded by
``src/ontodisco/corpus/corpus_extraction.py`` via ``source_char_start``/``_end`` and
``source_context_start``) and asks an LLM judge, once per window, whether each
triplet extracted from it is stated or directly implied there (prompt
``prompts/<lang>/extraction_groundedness.txt``).

Outputs (same row shape as the input, plus a ``groundedness`` field):
  * ``--output``: grounded rows, plus "unchecked" rows (no provenance, missing
    document, or no usable verdict) unless ``--drop-unchecked``;
  * ``--rejected`` (default ``<output>.rejected.jsonl``): unsupported rows with
    ``groundedness_missing`` (subject/object/relation/multiple/unspecified).

Verdicts are cached per window in ``<output>.groundedness-cache.jsonl`` keyed
by the window text, its triplets, the judge model, the language and the
prompt text, so a rerun only pays for windows that
failed or changed. Exit status 1 means some judge calls failed: rerun.

Usage:
    python -m scripts.export.filter_grounded_triplets \\
        --triplets data/interim/pt_aneel/triplets.raw.jsonl --documents data/interim/pt_aneel/docs.json \\
        --output data/processed/pt_aneel/triplets.jsonl --config configs/pt_aneel/pt_aneel.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.ontodisco.llm.usage_gate import UsageLimitError
from src.ontodisco.logging_config import add_log_argument, add_log_file, log_path

logger = logging.getLogger(__name__)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def window_of(row: dict, documents: dict[str, str], source_field: str) -> tuple[str, str] | None:
    """(context, text) for the row's evidence window, or None without provenance."""
    text = documents.get(str(row.get(source_field)))
    try:
        start, end = int(row["source_char_start"]), int(row["source_char_end"])
        context_start = int(row.get("source_context_start", start))
    except (KeyError, TypeError, ValueError):
        return None
    if text is None or not 0 <= context_start <= start <= end <= len(text):
        return None
    # Structural windows (corpus_extraction.Window) carry a literal context
    # (breadcrumb, enunciado) that is not a slice of the source.
    literal = row.get("source_window_context")
    context = literal if isinstance(literal, str) else text[context_start:start]
    return context, text[start:end]


# A mention that cites a norm is one thing even with commas:
# "art. 36 do decreto n° 5.163, de 2004", "REN 1.000, de 2021".
_CITATION = re.compile(
    r"\b(?:arts?\.|artigos?|incisos?|al[ií]neas?|par[áa]grafos?|resolu[çc][ãa]o|decreto|lei|portaria|"
    r"m[óo]dulo|subm[óo]dulo|se[çc][ãa]o|anexo|item|tabela|despacho|of[íi]cio|nota\s+t[ée]cnica|"
    r"ren|reh|prodist|proret|prorede|procedimentos\s+de)(?!\w)|§|\bn[º°o]\.?\s*\d",
    re.IGNORECASE,
)
_DECIMAL = re.compile(r"\d+[.,]\d+")
_TYPE_SUFFIX = re.compile(r"\s*\[[^\]]*\]\s*$")
# A segment after a comma that starts like this qualifies what came before
# ("energia ativa, em kWh"; "interrupção programada, não ocorrida em dia
# crítico"; "unidade consumidora, exceto a de baixa renda"): not a list item.
_CLAUSE_START = re.compile(
    r"^(?:em|no|na|nos|nas|de|do|da|dos|das|com|sem|por|pelo|pela|pelos|pelas|para|sob|sobre|entre|até|"
    r"após|desde|conforme|segundo|mediante|exceto|salvo|inclusive|incluindo|exclusive|ainda|não|nem|"
    r"que|quando|onde|cujo|cuja|cujos|cujas|caso|se|bem|tanto|mas|porém|como|a|o|as|os|ao|aos|à|às|"
    r"etc\.?|i\.e\.|e\.g\.|\w+(?:ndo|ad[oa]s?|id[oa]s?|ível|ável|mente))$",
    re.IGNORECASE,
)
# Infinitive at the start: an action phrase ("indicar normas, padrões e
# procedimentos"), whose inner list is the object of one action.
_INFINITIVE = re.compile(r"^\w{3,}(?:ar|er|ir|or)$", re.IGNORECASE)
_NOT_INFINITIVE = frozenset({
    "lugar", "par", "titular", "auxiliar", "poder", "solar", "familiar", "militar", "popular", "similar",
    "celular", "mulher", "regular", "nuclear", "valor", "fator", "setor", "consumidor", "gerador",
    "medidor", "operador", "indicador", "distribuidor", "transformador", "condutor", "agente", "interior",
    "exterior", "superior", "inferior", "anterior", "posterior", "maior", "menor", "melhor", "pior",
    "vapor", "motor", "rotor", "estator", "reator", "capacitor", "disjuntor", "seccionador", "religador",
    "regulador", "comercializador", "importador", "exportador", "armazenador", "acessante", "autor",
    "credor", "devedor", "tutor", "fiscalizador", "permissionário", "custo", "teor", "rigor", "calor",
    "vigor", "ar", "mar", "lar", "bar", "polar", "lunar", "modular", "tabular", "circular", "linear",
})
_HEAD_PREPOSITION = re.compile(
    r"^(?:de|do|da|dos|das|sobre|entre|para|em|no|na|nos|nas|a|ao|aos|à|às|pelo|pela|pelos|pelas|por|sob|"
    r"com|relativos?|relativas?)$",
    re.IGNORECASE,
)
# Names that are one thing although they read as a list: the asset class of
# the ANEEL patrimonial control manual, the consumer class "Comercial,
# serviços e outras atividades", and account paths "A - B - C".
_FIXED_NAME = re.compile(
    r"^edifica[çc](?:ão|ões|oes),\s*obras?\s+civ(?:il|is)\s+e\s+benfeitorias?\b|"
    r"comercial,\s*servi[çc]os\s+e\s+outras\s+atividades|\s-\s",
    re.IGNORECASE,
)
_PARENTHETICAL = re.compile(r"\([^)]*\)")
# The last item ends in a participle clause that qualifies the whole mention.
_QUALIFIED_TAIL = re.compile(r"\b\w+(?:ad|id)[oa]s?\s+(?:pel|por|n[oa]s?\b|em\b)", re.IGNORECASE)
_MAX_WORDS = 12        # longer mentions with commas are definitions, not lists
_MAX_ITEM_WORDS = 5    # an item longer than this is a description
_CODE = re.compile(r"\b(?:[A-Z]{1,3}\d*|\d+[A-Za-z]*)\b")  # "Grupo A, subgrupo A4"


def _strip_complement(item: str) -> str:
    """'máxima das interrupções' -> 'máxima': drop a trailing prepositional
    complement shared by the whole list."""
    words = item.split()
    for i, word in enumerate(words[1:], start=1):
        if _HEAD_PREPOSITION.match(word):
            return " ".join(words[:i])
    return item


def is_enumeration(mention: str) -> bool:
    """True when a subject/object packs a list of short noun phrases into one
    mention ("geração, transmissão e distribuição"; "DEC, FEC e TUSD";
    "leitura; faturamento"). Such rows are rejected before the judge (laudo
    pt_aneel_rag, crítica 6). Deliberately narrow: a false positive drops a
    whole triple. A first version also caught definitions with a qualifying
    clause after the comma ("demanda medida de injeção, em kW"), about half
    of what it flagged in the pt_aneel_rag mentions (revisão das correções).
    Norm citations, decimals, action phrases, long mentions and segments that
    start like a clause all pass."""
    text = _TYPE_SUFFIX.sub("", str(mention or "")).strip()
    if not text or _CITATION.search(text) or _FIXED_NAME.search(text):
        return False
    text = _PARENTHETICAL.sub(" ", _DECIMAL.sub("0", text)).strip()
    words = text.split()
    if not words:
        return False
    if len(words) > _MAX_WORDS:
        return False
    first = words[0].lower().strip(",;")
    if _INFINITIVE.match(first) and first not in _NOT_INFINITIVE:
        return False
    parts = [p.strip() for p in re.split(r"[;,]", text)]
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return False
    if any(_CLAUSE_START.match(p.split()[0]) for p in parts[1:]):
        return False
    last = re.split(r"\s+(?:e|ou)\s+", parts[-1])
    items = parts[:-1] + [p for p in last if p.strip()]
    items = [p for p in items if re.search(r"[^\W\d_]", p)]
    if len(items) < 2 or all(re.match(r"\d", p) for p in items):
        return False  # "12 MVA; 12/16/20 MVA": values, handled as literals
    if _QUALIFIED_TAIL.search(items[-1]):
        return False  # "Classe comercial, poder público e consumo próprio atendida pelo SDBT"
    if any(len(p.split()) > _MAX_ITEM_WORDS for p in items):
        return False
    if any(_CLAUSE_START.match(p.split()[0]) for p in items[1:]):
        return False
    head = items[0].split()
    if len(head) >= 2:
        # "dispositivos de comando, proteção e medição", "ausência de licença,
        # autorização ou aprovação": a head noun whose complement is the list.
        if len(items) >= 3 and any(_HEAD_PREPOSITION.match(w) for w in head[1:]):
            return False
        # "estratificação comercial, industrial e subterrânea", "duração
        # mínima, média e máxima das interrupções", "Consumidor AT, MT ou BT":
        # one noun with a list of modifiers (and maybe a shared complement).
        rest = items[1:-1] + [_strip_complement(items[-1])]
        if all(len(p.split()) == 1 for p in rest):
            return False
    if len(items) >= 3 or (";" in text and len(items) >= 2):
        return True
    # Two items only: both short noun phrases, no codes ("Rio de Janeiro, RJ",
    # "Grupo A, subgrupo A4" are one thing).
    return (len(items) == 2 and all(2 <= len(p.split()) <= 3 for p in items)
            and not any(_CODE.search(p) for p in items))


def group_rows(rows: list[dict], documents: dict[str, str], source_field: str):
    """Window key -> (context, text, [row indices]); plus indices with no window."""
    groups: dict[str, list] = {}
    orphans: list[int] = []
    for index, row in enumerate(rows):
        window = window_of(row, documents, source_field)
        if window is None:
            orphans.append(index)
            continue
        key = f"{row.get(source_field)}@{row['source_char_start']}-{row['source_char_end']}"
        groups.setdefault(key, [window[0], window[1], []])[2].append(index)
    return groups, orphans


def _digest(context: str, text: str, facts: list[dict], salt: str = "") -> str:
    return hashlib.sha256(_json([salt, context, text, facts]).encode("utf-8")).hexdigest()


def judge_identity(config) -> str:
    """Cache salt: a verdict is reused only with the same model, language and prompt text."""
    from src.ontodisco.llm.openai_utils import PROMPT_FOLDER, resolve_system_prompt_paths_for_language

    prompt = (PROMPT_FOLDER / resolve_system_prompt_paths_for_language(config.language)["extraction_groundedness"])
    prompt_hash = hashlib.sha256(prompt.read_bytes()).hexdigest()
    from src.ontodisco.llm.llm_client import stage_model

    return _json([getattr(config.llm, "provider", "openai"), stage_model(config.llm, "grounding_filter"),
                  config.language, prompt_hash])


def _fact(row: dict) -> dict:
    return {k: row.get(k, "") for k in ("subject", "relation", "object")}


def judge_windows(groups, rows, judge, cache_path: Path, *, max_workers: int = 8, batch_size: int = 30,
                  salt: str = ""):
    """Fill verdicts per row index. Returns (verdicts, number of failed calls)."""
    entries = _read_jsonl(cache_path)
    cached = {entry["digest"]: entry["verdicts"] for entry in entries}
    # The digest is salted with the judge identity (provider, model, language,
    # prompt), so a changed model silently misses every entry. Say so: the
    # pt_aneel_rag filter re-judged everything after a model switch without a
    # word (laudo, crítica 9). Entries older than this field have no identity.
    stale = sum(1 for e in entries if e.get("identity") not in (None, salt))
    if stale:
        logger.warning("%d cached verdict(s) in %s are from another judge (provider/model/language/prompt) "
                       "and will not be reused", stale, cache_path)
    verdicts: dict[int, dict | None] = {}
    jobs = []
    for context, text, indices in groups.values():
        for offset in range(0, len(indices), batch_size):
            batch = indices[offset:offset + batch_size]
            facts = [_fact(rows[i]) for i in batch]
            digest = _digest(context, text, facts, salt)
            if digest in cached:
                verdicts.update(zip(batch, cached[digest]))
            else:
                jobs.append((digest, context, text, batch, facts))
    logger.info("%d judge call(s) to make, %d window batch(es) cached", len(jobs), len(cached))

    lock = threading.Lock()
    failures = 0
    with open(cache_path, "a", encoding="utf-8") as cache, ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(judge, context, text, facts): (digest, batch)
                   for digest, context, text, batch, facts in jobs}
        for future in as_completed(futures):
            digest, batch = futures[future]
            try:
                result = list(future.result())
            except UsageLimitError:
                # The account limit did not reset within the wait: stop here.
                # Nothing is written as "unchecked"; the cache lets a rerun
                # resume (laudo pt_aneel_rag, crítica 3).
                for f in futures:
                    f.cancel()
                raise
            except Exception as error:  # keep going; the rerun retries this batch
                logger.warning("Judge call failed for %d fact(s): %s", len(batch), error)
                failures += 1
                verdicts.update((i, None) for i in batch)
                continue
            result = (result + [None] * len(batch))[:len(batch)]
            verdicts.update(zip(batch, result))
            if all(v is not None for v in result):  # partial answers are retried next time
                with lock:
                    cache.write(_json({"digest": digest, "verdicts": result, "identity": salt}) + "\n")
                    cache.flush()
    return verdicts, failures


def split_rows(rows, verdicts, orphans, drop_unchecked=False, enumerations=frozenset()):
    kept, rejected = [], []
    stats = Counter()
    for index, row in enumerate(rows):
        if index in enumerations:
            stats["rejected"] += 1
            stats["enumeration"] += 1
            rejected.append({**row, "groundedness": "rejected", "groundedness_missing": "enumeration"})
            continue
        verdict = verdicts.get(index) if index not in orphans else None
        if verdict is None:
            stats["unchecked"] += 1
            if not drop_unchecked:
                kept.append({**row, "groundedness": "unchecked"})
        elif verdict.get("grounded"):
            stats["grounded"] += 1
            kept.append({**row, "groundedness": "grounded"})
        else:
            stats["rejected"] += 1
            rejected.append({**row, "groundedness": "rejected",
                             "groundedness_missing": verdict.get("missing", "unspecified")})
    return kept, rejected, stats


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _make_judge(config):
    from src.ontodisco.llm.llm_client import llm_client_kwargs, stage_model
    from src.ontodisco.llm.openai_utils import LLMTripletExtractor

    try:
        kwargs = llm_client_kwargs(config, model=stage_model(config.llm, "grounding_filter"))
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    local = threading.local()
    clients = []

    def judge(context, text, facts):
        client = getattr(local, "client", None)
        if client is None:
            client = LLMTripletExtractor(**kwargs)
            local.client = client
            clients.append(client)
        return client.check_extraction_groundedness_with_llm(context, text, facts)

    def cost():
        return sum(c.calculate_cost() for c in clients)

    return judge, cost


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--triplets", required=True, help="Extraction JSONL with provenance tags")
    parser.add_argument("--documents", required=True, help="JSON array of {id, content} used for extraction")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rejected", help="Default: <output>.rejected.jsonl")
    parser.add_argument("--config", required=True, help="Pipeline YAML (LLM settings and language)")
    parser.add_argument("--source-field", default="source_essay_id")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=30, help="Max facts per judge call")
    parser.add_argument("--drop-unchecked", action="store_true")
    parser.add_argument("--chunks", help="Regulatory chunks JSONL (chunk_id, texto). With it, kept normative "
                        "triples whose device cues a condition/exception/deadline they lack get "
                        "qualificador_faltante, and those devices go to --fila-reextracao (§4.2 step 7). "
                        "Default: off, output unchanged.")
    parser.add_argument("--fila-reextracao", help="Default: <output dir>/fila_reextracao.jsonl")
    add_log_argument(parser, "filter")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = log_path(args.log, Path(args.output).resolve().parent.name, "filter")
    if log:
        add_log_file(log)

    from src.ontodisco.core.pipeline import load_config

    output = Path(args.output)
    rejected_path = Path(args.rejected) if args.rejected else output.with_name(output.stem + ".rejected.jsonl")
    if output.resolve() == Path(args.triplets).resolve():
        raise SystemExit("--output must differ from --triplets")
    rows = _read_jsonl(Path(args.triplets))
    with open(args.documents, "r", encoding="utf-8") as f:
        documents = {str(d["id"]): d.get("content") or "" for d in json.load(f)}
    enumerations = {i for i, row in enumerate(rows)
                    if is_enumeration(row.get("subject")) or is_enumeration(row.get("object"))}
    if enumerations:
        logger.info("%d row(s) have an enumeration as subject or object; rejected without a judge call",
                    len(enumerations))
    groups, orphans = group_rows([{} if i in enumerations else row for i, row in enumerate(rows)],
                                 documents, args.source_field)
    orphans = [i for i in orphans if i not in enumerations]
    if orphans:
        logger.warning("%d row(s) have no usable source window; kept as unchecked", len(orphans))

    config = load_config(args.config)
    judge, cost = _make_judge(config)
    try:
        verdicts, failures = judge_windows(groups, rows, judge, Path(str(output) + ".groundedness-cache.jsonl"),
                                           max_workers=args.max_workers, batch_size=args.batch_size,
                                           salt=judge_identity(config))
    except UsageLimitError as error:
        logger.error("Stopped on the account usage limit (%s). No output written; the verdicts so far are "
                     "cached -- rerun the same command after the limit resets.", error)
        return 2
    kept, rejected, stats = split_rows(rows, verdicts, set(orphans), args.drop_unchecked, enumerations)
    if args.chunks:
        from src.ontodisco.normative.qualificador_faltante import marcar

        chunks = {c["chunk_id"]: c for c in _read_jsonl(Path(args.chunks))}
        kept, fila = marcar(kept, chunks)
        fila_path = Path(args.fila_reextracao) if args.fila_reextracao else output.with_name("fila_reextracao.jsonl")
        _write_jsonl(fila_path, fila)
        logger.info("qualificador_faltante: %d triple(s); %d device(s) queued in %s",
                    sum("qualificador_faltante" in r for r in kept), len(fila), fila_path)
    _write_jsonl(output, kept)
    _write_jsonl(rejected_path, rejected)
    logger.info("Grounded %d, rejected %d, unchecked %d (of %d); judge cost $%.4f",
                stats["grounded"], stats["rejected"], stats["unchecked"], len(rows), cost())
    logger.info("Wrote %s and %s", output, rejected_path)
    if failures:
        logger.error("%d judge call(s) failed; rerun the same command to retry them", failures)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
