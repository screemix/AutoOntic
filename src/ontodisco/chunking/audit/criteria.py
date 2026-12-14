"""Criteria C1-C10 over chunk JSONL files (before: current windows; after: structural chunks).

Every violation is recorded with its ``chunk_id`` and a real excerpt (<= 200
characters). The heuristics are deliberately simple and written out here so
the report can state exactly what was measured.

    python -m src.ontodisco.chunking.audit --before output/audit/pt_aneel/chunks_antes.jsonl \
        --after output/audit/pt_aneel/chunks_depois.jsonl --output output/audit/pt_aneel/auditoria.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.ontodisco.chunking.extract import EMBEDDING_MAX_TOKENS
from src.ontodisco.chunking.structure import find_quotes

MIN_TOKENS = 50
MAX_TOKENS = EMBEDDING_MAX_TOKENS
CRITERIA = ("C1", "C2", "C3", "C4", "C5", "C6", "C6b", "C7", "C8", "C9", "C10")

_REN_UNIT_START = re.compile(
    r"^\s*(?:[\"“]?Art\.\s*\d|T[ÍI]TULO\s+[IVXLC]|CAP[ÍI]TULO\s+[IVXLC]|Se[çc][ãa]o\s+[IVXLC]|Subse[çc][ãa]o"
    r"|ANEXO)")
_PRODIST_UNIT_START = re.compile(
    r"^\s*(?:\d{1,3}\.\s|Se[çc][ãa]o\s+\d+\.\d+|ANEXO|Tabela\s+\d+|[A-ZÀ-Ý][^\n.;:]{2,120}\n\d{1,3}\.\s)")
_SUB_START = re.compile(r"^\s*(?:§\s*\d|Parágrafo único|[IVXLC]{1,6}(?:\s*-\s*[A-Z]{1,2}(?=\s*[-–]\s))?\s*[-–]\s|[a-z]\)\s|[ivx]{1,5}\.\s"
                        r"|\d{1,3}\.\d{1,3}(?:\.\d{1,3})*\.\s)")
_CAPTION = re.compile(r"(?m)^(?:Tabela|Quadro)\s+(\d+[A-Z]?)\s*[–-]")
_NOISE = {
    "rodape_leis_org": re.compile(r"Leis\.org/aneel"),
    "contador_pagina": re.compile(r"(?m)^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"),
    "cabecalho_dou": re.compile(r"DI[ÁA]RIO OFICIAL DA UNI[ÃA]O|Publicado em:\s*\d{2}/\d{2}/\d{4}\s*\|"),
    "aviso_dou": re.compile(r"Este conte[úu]do n[ãa]o substitui o publicado"),
    "hifenizacao_quebrada": re.compile(r"[a-zà-ú]{2,}-\s+(?!(?:se|lo|la|los|las|lhe|lhes|me|te|nos|o|a|os|as|e|ou)\b)[a-zà-ú]{2,}"),
    "caractere_invalido_U+FFFD": re.compile("�"),
}
_NOTE = re.compile(r"\((?:Reda[çc][ãa]o dada|Reda[çc][ãa]o acrescida|Inclu[íi]d[oa]|Acrescid[oa]|Revogad[oa])[^()]*\)")
# Device labels that open a clause (line start or after ". : ;"), so "prazo do § 5º" is not a label.
_LABEL = re.compile(r"(?:^|(?<=\n)|(?<=[:;.)]\s))(Art\.\s*\d+[º°]?(?:-[A-Z])?|§\s*\d+\s*[º°]?|Parágrafo único|"
                    r"[IVXLC]{1,6}(?:\s*-\s*[A-Z]{1,2}(?=\s*[-–]\s))?(?=\s*[-–]\s))")


def _excerpt(text: str, at: int = 0, width: int = 200) -> str:
    text = re.sub(r"\s+", " ", text[max(0, at):]).strip()
    return text[:width]


ITEM_FAMILIES = ("PRODIST", "PRORET")


def _family(doc_id: str, row: dict | None = None) -> str:
    fam = (row or {}).get("familia") or (row or {}).get("norma")
    if fam:
        return str(fam).upper()
    return "PRODIST" if doc_id.lower().startswith("prodist") else "REN"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ───────────────────────────── before (windows) ─────────────────────────────

def audit_before(rows: list[dict]) -> dict:
    v: dict[str, list] = defaultdict(list)
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    m8_docs = {d for d in by_doc if d.startswith("prodist_modulo_8")}
    for doc, chunks in by_doc.items():
        fam = _family(doc, chunks[0])
        unit_re = _REN_UNIT_START if fam == "REN" else _PRODIST_UNIT_START
        for i, r in enumerate(chunks):
            body, cid = r["body"], r["chunk_id"]
            if i > 0 and not unit_re.match(body):
                v["C1"].append((cid, "janela começa no meio de " + ("artigo" if fam == "REN" else "item"),
                                _excerpt(body)))
                if _SUB_START.match(body):
                    v["C3"].append((cid, "inciso/alínea/subitem separado do enunciado (que ficou na janela anterior)",
                                    _excerpt(body)))
            v["C2"].append((cid, "janela sem metadado de hierarquia (só doc_id e offsets)", _excerpt(body)))
            v["C5"].append((cid, "sem campos ato/número/ano/versão/dispositivo", _excerpt(body)))
            for m in _CAPTION.finditer(body):
                v["C4"].append((cid, f"Tabela {m.group(1)} linearizada pelo modo raw (células uma por linha, "
                                     "sem associação linha/coluna)", _excerpt(body, m.start())))
            if doc.lower().startswith("ren_1000"):
                labels = [re.sub(r"\s+", "", x) for x in _LABEL.findall(body)]
                arts = [x for x in labels if x.startswith("Art.")]
                rep = [a for a, n in Counter(arts).items() if n > 1]
                if rep:
                    m = re.search(re.escape(rep[0][:4]) + r"\s*" + re.escape(rep[0][4:]), body)
                    v["C6"].append((cid, f"redação anterior e vigente de {rep[0]} misturadas sem marcação",
                                    _excerpt(body, m.start() if m else 0)))
            n = r["n_tokens"]
            if n < MIN_TOKENS or n > MAX_TOKENS:
                v["C7"].append((cid, f"{n} tokens (limite {MIN_TOKENS}-{MAX_TOKENS})", _excerpt(body)))
            for name, rx in _NOISE.items():
                m = rx.search(body)
                if m:
                    v["C8"].append((cid, name, _excerpt(body, m.start() - 40)))
            if doc in m8_docs and len(m8_docs) > 1 and "revisão" not in r.get("source_essay_topic", ""):
                v["C9"].append((cid, f"tópico {r.get('source_essay_topic')!r} não identifica a versão; "
                                     "pdf_to_corpus tratava este arquivo como revisão 0 (a mais antiga)",
                                _excerpt(body)))
    return _summarize(rows, v)


# ───────────────────────────── after (structural) ─────────────────────────────

_ALLOWED_NULL_DISP = {"nao_estruturado"}
_PARTS = {"Epígrafe", "Ementa", "Preâmbulo", "Assinatura", "Atos que alteram esta Resolução"}


def audit_after(rows: list[dict], *, null_reasons: dict | None = None, rerun_ids: list[str] | None = None) -> dict:
    null_reasons = null_reasons or {}
    v: dict[str, list] = defaultdict(list)
    ids = Counter(r["chunk_id"] for r in rows)
    for cid, n in ids.items():
        if n > 1:
            v["C10"].append((cid, f"chunk_id repetido {n}x", ""))
    if rerun_ids is not None and rerun_ids != [r["chunk_id"] for r in rows]:
        v["C10"].append(("*", "chunk_id não estável entre duas execuções", ""))
    # C9 groups: several versions of the same module / submodule (PDF: Módulo 8 v13/v14/consolidado;
    # .md acervo: every revision of each PRODIST módulo and PRORET submódulo)
    versions: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["familia"] in ITEM_FAMILIES:
            versions[(r["familia"], r.get("modulo"))].append(r)
    for r in rows:
        cid, texto, ctx = r["chunk_id"], r["texto"], r["contexto"]
        fam = r["familia"]
        disp = r.get("dispositivo") or ""
        split_leaf = "(parte " in disp
        # C1: unit integrity
        if split_leaf:
            # allowed by the rules (unit > 512 tokens, ancestors in contexto): reported, not a violation
            v["info_divisoes"].append((cid, f"unidade acima do limite dividida por tamanho: {disp}", _excerpt(texto)))
        if _needs_enunciado(r) and not ctx and r["tipo_bloco"] == "texto":
            v["C1"].append((cid, "parte de unidade sem o enunciado (caput/item pai) no contexto", _excerpt(texto)))
        # C2: hierarchy
        if not disp and r["tipo_bloco"] not in _ALLOWED_NULL_DISP:
            v["C2"].append((cid, "sem dispositivo", _excerpt(texto)))
        # C3: enumerations keep their enunciado
        if _needs_enunciado(r) and r["tipo_bloco"] == "texto":
            if not ctx.strip():
                v["C3"].append((cid, "enumeração sem o enunciado que a introduz", _excerpt(texto)))
        # C4: tables
        if r["tipo_bloco"] == "tabela":
            if "(parte " in disp and "(parte 1/" not in disp and not ctx.strip():
                v["C4"].append((cid, "parte de tabela sem cabeçalho repetido", _excerpt(texto)))
            if not re.search(r"(?m)^(?:\|.*\||```)", texto):
                v["C4"].append((cid, "tabela linearizada (layout não recuperado)", _excerpt(texto)))
        elif r["tipo_bloco"] == "texto":
            m = _CAPTION_IN_TEXT.search(texto)
            if m:
                v["C4"].append((cid, "legenda de tabela dentro de chunk de texto", _excerpt(texto, m.start() - 40)))
        # C5: metadata
        missing = [f for f in ("tipo_ato", "numero", "ano") if r.get(f) in (None, "")]
        if fam in ITEM_FAMILIES and not r.get("versao"):
            missing.append("versao")
        if not disp and r["tipo_bloco"] != "nao_estruturado":
            missing.append("dispositivo")
        unexplained = [f for f in missing if f not in null_reasons.get(r["doc_id"], {})]
        if unexplained:
            v["C5"].append((cid, "campos nulos sem justificativa: " + ", ".join(unexplained), _excerpt(texto)))
        # C6: validity (REN 1.000)
        if r["doc_id"].lower().startswith("ren_1000"):
            head = texto[:200]
            if r["status_vigencia"] == "vigente" and re.search(r"\(Revogad[oa]", head) and \
                    not re.search(r"\(Revogad[oa][^()]*\)\s*\S", head):
                v["C6"].append((cid, "dispositivo principal revogado marcado como vigente", _excerpt(texto)))
            own = "".join(texto[a:b] for a, b in _outside(texto, find_quotes(texto)))  # quoted text: other act
            labels = [re.sub(r"\s+", "", x) for x in _LABEL.findall(own)]
            if r["status_vigencia"] == "vigente" and _has_consecutive_repeat(labels):
                v["C6"].append((cid, "rótulo repetido em sequência (redação anterior?) dentro de chunk vigente",
                                _excerpt(texto)))
        # C7: size
        n = r["n_tokens"]
        if n < MIN_TOKENS or n > MAX_TOKENS:
            v["C7"].append((cid, f"{n} tokens (limite {MIN_TOKENS}-{MAX_TOKENS})", _excerpt(texto)))
        # C8: noise
        for name, rx in _NOISE.items():
            m = rx.search(texto)
            if m:
                v["C8"].append((cid, name, _excerpt(texto, m.start() - 40)))
        # C10: self-sufficiency
        problems = _self_sufficiency(r, null_reasons.get(r["doc_id"], {}))
        for p in problems:
            v["C10"].append((cid, p, _excerpt(texto)))
    # C6b: a current chunk under a superseded/revoked device (status must reach the descendants)
    last_status: dict[tuple, str] = {}
    for r in rows:
        disp = r.get("dispositivo") or ""
        parts = [x.strip() for x in disp.split(" a ")[0].split(",")]
        own = ", ".join(p for p in parts if p != "caput")
        if r["status_vigencia"] == "vigente":
            for k in range(1, len(parts)):
                if ", ".join(parts[:k]) == own:
                    continue  # the new caput restates its own article
                anc = (r["doc_id"], ", ".join(parts[:k]))
                if last_status.get(anc, "vigente") != "vigente":
                    v["C6b"].append((r["chunk_id"], f"vigente sob dispositivo {last_status[anc]}: {anc[1]}",
                                     _excerpt(r["texto"])))
                    break
        last_status[(r["doc_id"], own)] = r["status_vigencia"]
    # C9: versions of the same module must be distinguishable in the breadcrumb
    for group in versions.values():
        _check_versions(group, v)
    return _summarize(rows, v)


def _check_versions(group: list[dict], v: dict) -> None:
    by_doc = defaultdict(list)
    for r in group:
        by_doc[r["doc_id"]].append(r)
    if len(by_doc) > 1:
        crumbs = {d: {re.split(r" > ", r["breadcrumb"])[0] for r in rs} for d, rs in by_doc.items()}
        for d, rs in by_doc.items():
            others = set().union(*(c for k, c in crumbs.items() if k != d))
            for r in rs:
                if re.split(r" > ", r["breadcrumb"])[0] in others or (r.get("versao") is None and
                                                                        "revisão não informada" not in r["breadcrumb"]):
                    v["C9"].append((r["chunk_id"], "versão indistinguível no breadcrumb", _excerpt(r["texto"])))
        # dedup check: every version keeps its own chunks (nothing collapsed across versions)
        for d in by_doc:
            if not by_doc[d]:
                v["C9"].append((d, "versão sem chunks", ""))


def _needs_enunciado(r: dict) -> bool:
    """Text opens with a sub-device whose enunciado lives in an ancestor device. In the .md PRODIST
    (2009-2020) "1.1. …" sits under the numbered heading "1 …", which is in the breadcrumb/hierarquia:
    that is its enunciado, not a missing one."""
    texto = r["texto"].lstrip()
    if not _SUB_START.match(texto):
        return False
    m = re.match(r"(\d{1,3}(?:\.\d{1,3})*)\.\d{1,3}\.?\s", texto)
    if m and r.get("familia") in ITEM_FAMILIES:
        parent = m.group(1)
        if any(re.match(r"(?:CL[ÁA]USULA\s+)?" + re.escape(parent) + r"\.?\s", h, re.IGNORECASE)
               for h in r.get("hierarquia") or []):
            return False
    return True


_CAPTION_IN_TEXT = re.compile(r"^\s*Tabela\s+\d+[A-Z]?\s*[–-]\s", re.M)


def _outside(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out, pos = [], 0
    for a, b in spans:
        out.append((pos, a))
        pos = b
    return out + [(pos, len(text))]


def _has_consecutive_repeat(labels: list[str]) -> bool:
    return any(a == b for a, b in zip(labels, labels[1:]))


def _self_sufficiency(r: dict, reasons: dict) -> list[str]:
    problems = []
    cite = []
    for f in ("tipo_ato", "numero", "ano"):
        if r.get(f) in (None, "") and f not in reasons:
            problems.append(f"citação sem {f}")
    if r["familia"] in ITEM_FAMILIES and not r.get("versao") and "versao" not in reasons:
        problems.append("citação sem versão")
    disp = r.get("dispositivo") or ""
    texto = r["texto"].lstrip()
    # quoted amendments: dispositivo is the amending article (plan, item 5); labels inside belong to the cited act
    quoted = "citado" in disp or re.search(r"\((?:caput e )?(?:arts?\.|ite[mn]s?|Seç|alínea|inciso|\d+ (?:arts|itens))[^)]*\bd[ae] (?:REN|PRODIST)", disp)
    if quoted and r["tipo_bloco"] == "texto" and "(parte " not in disp:
        # the inner label named in the dispositivo ("(item 99 da …", "(art. 659-B da …") must open the text
        inner = re.search(r"\((?:caput e )?(item|art\.) ([\w.º°-]+?)(?: da | e |, |\))", disp)
        if inner and not disp.split("(")[1].startswith("caput"):
            label = inner.group(2)
            opens = re.match(r"[\"“]?\s*(?:Art\.\s*)?" + re.escape(label.rstrip("º°")) + r"[º°]?(?:\.|\s)", texto)
            if not opens:
                problems.append(f"texto citado não começa no dispositivo interno ({label}) de {disp}")
    if r["tipo_bloco"] == "texto" and disp and not quoted and not any(disp.startswith(p) for p in _PARTS):
        first = _first_label(texto, r["familia"])
        if first and first not in _norm(disp):
            problems.append(f"primeiro rótulo do texto ({first}) não está no dispositivo ({disp})")
    if r["tipo_bloco"] == "texto" and _needs_enunciado(r) and not r["contexto"].strip():
        problems.append("texto começa em sub-dispositivo sem enunciado ancestral no contexto")
    if any(x.startswith("não resolvida:") for x in r.get("remissoes", [])):
        pass  # marked explicitly, allowed (counted separately in the report)
    if not r.get("pagina_inicio") and "pagina_inicio" not in reasons:
        problems.append("sem página")
    return problems


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).replace("°", "º").lower()


def _first_label(texto: str, familia: str) -> str | None:
    if familia == "REN":
        m = re.match(r"[\"“]?(Art\.\s*\d+[º°]?(?:-[A-Z])?|§\s*\d+\s*[º°]?|Parágrafo único|[IVXLC]{1,6}(?:\s*-\s*[A-Z]{1,2}(?=\s*[-–]\s))?(?=\s*[-–]\s)|"
                     r"[a-z](?=\)\s))", texto)
        if not m:
            return None
        label = m.group(1)
        if re.fullmatch(r"[IVXLC]{1,6}(?:\s*-\s*[A-Z]{1,2})?", label):
            return _norm(f"inciso {label}")
        if re.fullmatch(r"[a-z]", label):
            return _norm(f"alínea {label}")
        return _norm(label).rstrip(".")
    m = re.match(r"(\d{1,3}(?:\.\d{1,3})*(?:-[A-Z])?)\.?\s", texto)   # .md PRODIST: "2.5.1 Texto"
    return _norm(m.group(1)) if m else None


def _summarize(rows: list[dict], v: dict) -> dict:
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    docs = {}
    for doc, rs in sorted(by_doc.items()):
        toks = [r["n_tokens"] for r in rs]
        ids = {r["chunk_id"] for r in rs}
        docs[doc] = {
            "chunks": len(rs),
            "tokens_min": min(toks), "tokens_mediana": statistics.median(toks), "tokens_max": max(toks),
            "violacoes": {c: len({x[0] for x in v.get(c, []) if x[0] in ids}) for c in CRITERIA},
        }
    total = len(rows)
    return {
        "total_chunks": total,
        "violacoes_por_criterio": {c: len({x[0] for x in v.get(c, [])}) for c in CRITERIA},
        "pct_chunks_por_criterio": {c: round(100 * len({x[0] for x in v.get(c, [])}) / total, 1) if total else 0
                                    for c in CRITERIA},
        "por_documento": docs,
        "violacoes": {c: [{"chunk_id": a, "motivo": b, "trecho": t} for a, b, t in v.get(c, [])] for c in CRITERIA},
        "divisoes_por_tamanho": [{"chunk_id": a, "motivo": b} for a, b, _ in v.get("info_divisoes", [])],
    }


def token_profile(rows: list[dict], texts: list[str]) -> dict:
    """Embedding-size profile of an existing chunk set (any schema): tokens of what is embedded."""
    from src.ontodisco.chunking.extract import count_tokens

    toks = sorted(count_tokens(t) for t in texts)
    n = len(toks)
    q = (lambda f: toks[min(n - 1, int(f * n))]) if n else (lambda f: 0)
    return {"total_chunks": n, "tokens_min": toks[0] if n else 0, "tokens_mediana": q(0.5), "tokens_p90": q(0.9),
            "tokens_max": toks[-1] if n else 0,
            "acima_de_512": sum(t > MAX_TOKENS for t in toks),
            "pct_acima_de_512": round(100 * sum(t > MAX_TOKENS for t in toks) / n, 1) if n else 0,
            "abaixo_de_50": sum(t < MIN_TOKENS for t in toks)}


def decide(before: dict) -> str:
    """Etapa 4 rule applied to the measured numbers."""
    pct = before["pct_chunks_por_criterio"]
    structural = [c for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C9") if before["violacoes_por_criterio"][c]]
    if not structural and not before["violacoes_por_criterio"]["C7"] and not before["violacoes_por_criterio"]["C8"]:
        return "sem violações: não refatorar"
    if not structural and pct["C7"] < 5 and pct["C8"] < 5:
        return "violações só em C7/C8 e < 5%: correção local"
    return "violações em " + ", ".join(structural) + ": refatoração estrutural (Etapa 5)"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", help="old extraction windows (baseline.py)")
    parser.add_argument("--before-rag", help="chunks.jsonl of the acervo rag/ (texto_embedding): token profile only")
    parser.add_argument("--after")
    parser.add_argument("--null-reasons", help="JSON {doc_id: {field: reason}} written by the chunker")
    parser.add_argument("--rerun", help="second run of the chunker, to check chunk_id stability (C10f)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result: dict = {}
    if args.before:
        result["antes"] = audit_before(load_jsonl(Path(args.before)))
        result["decisao"] = decide(result["antes"])
    if args.before_rag:
        rag = load_jsonl(Path(args.before_rag))
        result["antes_rag"] = token_profile(rag, [r.get("texto_embedding") or r["texto"] for r in rag])
    if args.after:
        reasons = json.loads(Path(args.null_reasons).read_text(encoding="utf-8")) if args.null_reasons else {}
        result["depois"] = audit_after(load_jsonl(Path(args.after)), null_reasons=reasons,
            rerun_ids=[r["chunk_id"] for r in load_jsonl(Path(args.rerun))] if args.rerun else None)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if "depois" in result:
        after = load_jsonl(Path(args.after))
        result["depois_perfil_tokens"] = token_profile(after, [_embedding_text(r) for r in after])
    for key in ("antes", "depois"):
        if key in result:
            print(key, result[key]["total_chunks"], "chunks", result[key]["violacoes_por_criterio"])
    for key in ("antes_rag", "depois_perfil_tokens"):
        if key in result:
            print(key, result[key])
    if "decisao" in result:
        print("decisão:", result["decisao"])
    return 0


def _embedding_text(r: dict) -> str:
    return "\n".join(x for x in (r.get("breadcrumb"), r.get("contexto"), r.get("texto")) if x)


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    sys.exit(main())
