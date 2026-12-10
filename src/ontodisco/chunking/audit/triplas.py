"""Impact of the RAG chunks on the extracted subject → relation → object triples.

Read-only audit tool: it never writes to the triples, the corpus or the chunks.

    python -m src.ontodisco.chunking.audit.triplas \
        --triplas data/processed/pt_aneel/triplets.jsonl --corpus data/interim/pt_aneel/docs.json \
        --chunks output/audit/pt_aneel/chunks_depois.jsonl --out output/audit/pt_aneel/impacto_triplas.json \
        --anotadas output/audit/pt_aneel/triplas_anotadas.jsonl [--rotulos resources/gold/triplas_rotulos.jsonl] \
        [--amostra <file to label>]

Method (see docs/reports/RELATORIO_CHUNKING.md, "Impacto nas triplas"):

* A triple only carries the offsets of its extraction *window* (body plus left
  context), not of the sentence. Each chunk ``texto`` is anchored in the corpus
  ``content`` (first 60 normalized characters, sequential search); a chunk spans
  up to the next anchor. Table chunks are candidates through their pages.
* Evidence comes from the chunks crossing the window *body*; the left context
  is a fallback reported apart (``apenas_contexto``).
* An entity is present in a chunk at level 1 when its accent-folded token
  sequence occurs with word boundaries; at level 2 when *all* its content
  tokens (>= 3 letters, no stopwords, 5-letter prefix) occur and it has at
  least two of them. The level is fixed a priori, never tuned on labels.
* Specificity: ``unica`` (one chunk holds the pair at the best level),
  ``homogenea`` (several, same status) or ``ambigua`` (several statuses; no
  citation is given).
* Nothing is inferred: a citation field without evidence is null with a reason.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.ontodisco.chunking.structure import find_quotes
from src.ontodisco.normative.dispositivos import Entity, Text, fold, present, tokens
from src.ontodisco.paths import RESOURCES_DIR, audit_dir, interim, processed

SEED = 20261205
SAMPLE_PER_STRATUM = 15
EXHAUSTIVE_UP_TO = 60
ANCHOR = 60

MODES = ("tokens", "exato", "tokens80")  # first one is the main analysis

_TARGET = re.compile(r"\b(?:da|de) ((?:REN|Resolução Normativa) [\d.]+/\d{4}(?:, Anexo [IVXLC]+)?)")
_QUOTED_HINT = re.compile(r"citad|\b(?:da|de) REN \d")
_AMENDMENT_REL = re.compile(r"revog|redacao dada|alterad|incluid|acrescid")
_ARTICLE = re.compile(r"^(Art\.\s*\d+[º°o]?(?:-[A-Z]+)?|item \d+|Anexo [IVXLC]+(?:\.[A-Z])?|Tabela \d+)")
_SUBST = re.compile(r"\[substituída pela ([^\]]+)\]")

# references to a device that do not name the act
_REL = re.compile(r"\b(?:dest[ea]|nest[ea]|do mesmo|da mesma) (?:artigo|paragrafo|inciso|alinea|item|capitulo|secao|"
                  r"subsecao|titulo|anexo|modulo|resolucao|norma)\b|\bdo caput\b(?! do art)|\b(?:artigo|paragrafo|"
                  r"inciso|item) anterior\b")
_LABEL = r"(?:arts?\.?|artigos?) ?\d+o?(?:-[a-z]+)?|§ ?\d+o?|paragrafo unico|incisos? [ivxlc]+(?:-[a-z])?|" \
         r"alineas? \"?[a-z]\"?|itens? \d+(?:\.\d+)*"
_BARE = re.compile(rf"^\s*(?:{_LABEL})\s*$")
_HAS_LABEL = re.compile(rf"(?<![a-z0-9])(?:{_LABEL})(?![a-z0-9])")
_ACT = re.compile(r"\b(?:resolucao|ren|lei|decreto|prodist|modulo|portaria|despacho|aneel)\b|\bn[o] ?\d")


# ───────────────────────────── normalization ─────────────────────────────

def _alnum(s: str) -> tuple[str, list[int]]:
    out, idx = [], []
    for i, ch in enumerate(s):
        if ch.isalnum():
            out.append(ch.lower())
            idx.append(i)
    return "".join(out), idx


# ───────────────────────────── chunk index ─────────────────────────────

def article_of(dispositivo: str | None) -> str | None:
    if not dispositivo:
        return None
    m = _ARTICLE.match(dispositivo)
    return re.sub(r"\s+", " ", m.group(1)) if m else dispositivo


def own_act(c: dict) -> str:
    if c["familia"] == "PRODIST":
        rev = f" ({c['versao']})" if c.get("versao") else ""
        return f"PRODIST Módulo {c['modulo']}{rev}"
    return f"REN {c['numero']}/{c['ano']}" if c.get("numero") else f"{c['tipo_ato']} (número não informado)"


def quoted_target(dispositivo: str | None) -> str | None:
    if not dispositivo or not _QUOTED_HINT.search(dispositivo):
        return None
    m = _TARGET.search(dispositivo)
    return m.group(1) if m else "não parseado"


# page furniture that pdf_to_corpus leaves in ``content`` but the chunker removes (C8);
# blanked with spaces, so offsets into ``content`` stay valid
_FURNITURE = re.compile(r"Leis\.org/aneel - [^\n]*Gerado em: [^\n]*|^[ \t]*\d{1,3}/\d{1,3}[ \t]*$", re.M)
_GAP_KIND = [("tabela", re.compile(r"^(?:tabela|quadro)\s*\d")),
             ("titulo_da_hierarquia", re.compile(r"^(?:titulo|capitulo|secao|subsecao)\s*[ivxlc0-9]")),
             ("anexo", re.compile(r"^anexo\b")),
             ("equacao", re.compile(r"^(?:equacao|sendo)\b")),
             ("mobilia_de_pagina", re.compile(r"^(?:diario oficial da uniao|este conteudo nao substitui)"))]


def _gap_kind(text: str) -> str:
    head = " ".join(tokens(text[:80]))
    return next((k for k, rx in _GAP_KIND if rx.search(head)), "outro")


_FORMULA = re.compile(r"(?:(Anexo [IVXLC]+) d[ao] )?Resolução Normativa (?:ANEEL )?n[º°o]\s*([\d.]+),? de \d+[º°o]? de "
                      r"\w+ de (\d{4})[^.]{0,80}?passa(?:m)? a vigorar")


def formula_target(c: dict) -> str | None:
    """Act named by the amending formula ("A Resolução Normativa nº N, de …, passa a vigorar …")."""
    m = _FORMULA.search(c["contexto"] + " " + c["texto"])
    if not m:
        return None
    return f"REN {m.group(2)}/{m.group(3)}" + (f", {m.group(1)}" if m.group(1) else "")


class DocIndex:
    def __init__(self, content: str, chunks: list[dict]):
        self.content = content
        blank = _FURNITURE.sub(lambda m: " " * len(m.group(0)), content)
        nc, idx = _alnum(blank)
        self.starts: list[int] = []
        self.owners: list[dict] = []
        self.tables = [c for c in chunks if c["tipo_bloco"] == "tabela"]
        self.qa = {"chunks_texto": 0, "ancorados": 0, "cauda_exata": 0, "sem_ancora": [], "cauda_divergente": [],
                   "caracteres_normalizados": len(nc), "caracteres_em_chunk_exato": 0}
        covered = bytearray(len(nc))
        cur = 0
        for c in chunks:
            if c["tipo_bloco"] in ("tabela", "anexo"):
                continue
            self.qa["chunks_texto"] += 1
            nt = _alnum(c["texto"])[0]
            p = nc.find(nt[:ANCHOR], cur) if nt else -1
            if p < 0:
                self.qa["sem_ancora"].append(c["chunk_id"])
                continue
            self.qa["ancorados"] += 1
            k = next((i for i, (a, b) in enumerate(zip(nt, nc[p:])) if a != b), min(len(nt), len(nc) - p))
            covered[p:p + k] = b"\x01" * k
            self.qa["caracteres_em_chunk_exato"] += k
            if k == len(nt):
                self.qa["cauda_exata"] += 1
            else:
                self.qa["cauda_divergente"].append({
                    "chunk_id": c["chunk_id"], "divergencia_em": k, "de": len(nt),
                    "chunk": nt[max(0, k - 25):k + 35], "content": nc[p + max(0, k - 25):p + k + 35]})
            self.starts.append(idx[p])
            self.owners.append(c)
            cur = p + 1
        # tables: anchored by their caption (the raw flow has the caption, then the cells);
        # a table whose caption is not found stays a candidate through its pages
        self.unanchored_tables = []
        text_at = {c["chunk_id"]: s for s, c in zip(self.starts, self.owners)}
        floor = 0
        for c in chunks:
            if c["tipo_bloco"] != "tabela":
                floor = text_at.get(c["chunk_id"], floor)
                continue
            cap = _alnum(c["texto"].split("\n", 1)[0])[0][:40]
            p = nc.find(cap, bisect.bisect_left(idx, floor)) if len(cap) >= 12 else -1
            if p < 0:
                self.unanchored_tables.append(c)
                continue
            k = bisect.bisect_right(self.starts, idx[p])
            self.starts.insert(k, idx[p])
            self.owners.insert(k, c)
        self.qa["tabelas_ancoradas"] = len(self.tables) - len(self.unanchored_tables)
        self.qa["tabelas_sem_ancora"] = [c["chunk_id"] for c in self.unanchored_tables]
        gaps, i = Counter(), 0
        others = []
        while i < len(nc):
            if covered[i]:
                i += 1
                continue
            j = i
            while j < len(nc) and not covered[j]:
                j += 1
            kind = _gap_kind(content[idx[i]:idx[j - 1] + 1])
            gaps[kind] += j - i
            if kind == "outro":
                others.append((j - i, content[idx[i]:idx[i] + 120]))
            i = j
        self.qa["lacunas_por_tipo"] = dict(sorted(gaps.items()))
        self.qa["cobertura_explicada"] = round(1 - gaps.get("outro", 0) / max(1, len(nc)), 4)
        self.qa["maiores_lacunas_outro"] = [{"caracteres": n, "inicio": s} for n, s in sorted(others, reverse=True)[:5]]

    def crossing(self, a: int, b: int) -> list[dict]:
        if b <= a or not self.starts:
            return []
        i = max(0, bisect.bisect_right(self.starts, a) - 1)
        j = bisect.bisect_left(self.starts, b)
        found = self.owners[i:j] if j > i else self.owners[i:i + 1]
        pages = {p for c in found for p in range(c["pagina_inicio"], c["pagina_fim"] + 1)}
        return found + [t for t in self.unanchored_tables
                        if pages & set(range(t["pagina_inicio"], t["pagina_fim"] + 1))]


# ───────────────────────────── analysis ─────────────────────────────

class Analysis:
    def __init__(self, triples: list[dict], docs: list[dict], chunks: list[dict]):
        self.triples = triples
        self.chunks = chunks
        self.corpus_ids = [d["id"] for d in docs]
        by_doc = defaultdict(list)
        for c in chunks:
            by_doc[c["doc_id"]].append(c)
        self.index = {d["id"]: DocIndex(d["content"], by_doc[d["id"]]) for d in docs}
        self.text = {c["chunk_id"]: Text(c["texto"]) for c in chunks}
        self.successors = self._successors(by_doc)
        self.vigentes = [c for d in self.corpus_ids for c in by_doc[d] if c["status_vigencia"] == "vigente"]
        self._quote_parts: dict[str, tuple[Text, Text]] = {}

    @staticmethod
    def _successors(by_doc) -> dict[str, list[dict]]:
        """Current chunks of the same article printed after a non-current one."""
        out = {}
        for rows in by_doc.values():
            for i, c in enumerate(rows):
                if c["status_vigencia"] != "redacao_alterada":
                    continue
                art, nxt = article_of(c["dispositivo"]), []
                for d in rows[i + 1:]:
                    if article_of(d["dispositivo"]) != art:
                        break
                    if d["status_vigencia"] == "vigente":
                        nxt.append(d)
                out[c["chunk_id"]] = nxt
        return out

    def _parts(self, c: dict) -> tuple[Text, Text]:
        """(own text, quoted text) of a chunk that mixes the amending caput with quoted text."""
        if c["chunk_id"] not in self._quote_parts:
            spans = find_quotes(c["texto"])
            quoted = " ".join(c["texto"][a:b] for a, b in spans)
            own, pos = [], 0
            for a, b in spans:
                own.append(c["texto"][pos:a])
                pos = b
            own.append(c["texto"][pos:])
            self._quote_parts[c["chunk_id"]] = (Text(" ".join(own)), Text(quoted))
        return self._quote_parts[c["chunk_id"]]

    def attribution(self, c: dict, s: Entity, o: Entity, mode: str) -> tuple[str, str]:
        target = quoted_target(c["dispositivo"])
        whole = target is not None and "caput e" not in (c["dispositivo"] or "")
        if target is None:
            # an amending article kept whole: its caput and the quoted text share the chunk
            target = formula_target(c) if find_quotes(c["texto"]) else None
            if target is None:
                return "proprio", own_act(c)
        if whole:
            return "citado", target
        own, quoted = self._parts(c)
        if present(s, quoted, mode) and present(o, quoted, mode):
            return "citado", target
        if present(s, own, mode) and present(o, own, mode):
            return "proprio", own_act(c)
        return "misto", f"{own_act(c)} / {target}"

    def classify(self, t: dict, mode: str) -> dict:
        idx = self.index[t["source_essay_id"]]
        s, o = Entity(t["subject"]), Entity(t["object"])
        body = idx.crossing(t["source_char_start"], t["source_char_end"])
        res = {"modo": mode}
        if not s.seq or not o.seq:
            return {**res, "categoria": "nao_localizada", "motivo": "sujeito ou objeto vazio após normalização"}
        ps = {c["chunk_id"]: present(s, self.text[c["chunk_id"]], mode) for c in body}
        po = {c["chunk_id"]: present(o, self.text[c["chunk_id"]], mode) for c in body}
        pair = [c for c in body if ps[c["chunk_id"]] and po[c["chunk_id"]]]
        res["exposicao_nao_vigente"] = any(c["status_vigencia"] != "vigente" and (ps[c["chunk_id"]] or po[c["chunk_id"]])
                                           for c in body)
        if pair:
            best = max(ps[c["chunk_id"]] + po[c["chunk_id"]] for c in pair)
            ev = [c for c in pair if ps[c["chunk_id"]] + po[c["chunk_id"]] == best]
            res["metodo"] = "exato" if best == 4 else "tokens"
            # the same fact in the previous and in the current wording of one device is current
            # text: cite the current wording and record that the previous one also had it
            cur = {c["chunk_id"] for c in ev if c["status_vigencia"] == "vigente"}
            old = [c for c in ev if c["status_vigencia"] == "redacao_alterada"]
            if cur and old and len(old) + len(cur) == len(ev) and all(
                    any(d["chunk_id"] in cur for d in self.successors.get(c["chunk_id"], [])) for c in old):
                ev = [c for c in ev if c["chunk_id"] in cur]
                res["tambem_na_redacao_anterior"] = True
            statuses = sorted({c["status_vigencia"] for c in ev})
            res["evidencia"] = ev
            if len(ev) == 1:
                res["categoria"], res["especificidade"] = "localizada_unica", "unica"
            elif len(statuses) == 1:
                res["categoria"], res["especificidade"] = "localizada_homogenea", "homogenea"
            else:
                res["categoria"], res["especificidade"] = "ambigua", "ambigua"
                res["motivo"] = f"par em {len(ev)} dispositivos com status {', '.join(statuses)}"
                return res
            res["status"] = statuses[0]
            if statuses[0] != "vigente":
                subs = {self._sub(c, s, o, mode) for c in ev}
                res["subcategoria"] = subs.pop() if len(subs) == 1 else "misto"
                # "REN X revogou art. N" is a fact about the device and stays true
                res["suporte"] = "metadado_de_alteracao" if _AMENDMENT_REL.search(fold(t["relation"])) else \
                    "ainda_suportado" if any(
                    present(s, self.text[v["chunk_id"]], mode) and present(o, self.text[v["chunk_id"]], mode)
                    for v in self.vigentes) else "obsoleto"
            atts = {self.attribution(c, s, o, mode) for c in ev}
            res["atribuicao"], res["ato_da_norma"] = atts.pop() if len(atts) == 1 else ("misto", None)
            return res
        ctx = idx.crossing(t["source_context_start"], t["source_char_start"])
        if any(present(s, self.text[c["chunk_id"]], mode) and present(o, self.text[c["chunk_id"]], mode) for c in ctx):
            return {**res, "categoria": "apenas_contexto", "motivo": "par só na sobreposição à esquerda (janela anterior)"}
        S = [c for c in body if ps[c["chunk_id"]]]
        O = [c for c in body if po[c["chunk_id"]]]
        if S and O:
            if any(article_of(a["dispositivo"]) == article_of(b["dispositivo"]) for a in S for b in O):
                sub = "mesmo_artigo"
            elif any(a["hierarquia"] == b["hierarquia"] for a in S for b in O):
                sub = "mesmo_pai"
            else:
                sub = "distante"
            return {**res, "categoria": "entre_dispositivos", "subcategoria": sub, "lados": (S, O),
                    "motivo": "sujeito e objeto só em dispositivos diferentes"}
        if S or O:
            return {**res, "categoria": "parcial", "lados": (S, O),
                    "motivo": f"{'objeto' if S else 'sujeito'} não encontrado no corpo da janela"}
        return {**res, "categoria": "nao_localizada", "motivo": "sujeito e objeto não encontrados no corpo da janela"}

    def _sub(self, c: dict, s: Entity, o: Entity, mode: str) -> str:
        if c["status_vigencia"] == "revogado":
            return "revogado"
        succ = self.successors.get(c["chunk_id"], [])
        if not succ:
            return "sem_sucessora"
        if any(present(s, self.text[d["chunk_id"]], mode) and present(o, self.text[d["chunk_id"]], mode) for d in succ):
            return "inalterado"
        return "alterado"


# ───────────────────────────── references ─────────────────────────────

def ref_kind(value: str) -> str | None:
    f = fold(value)
    if _ACT.search(f):
        return None
    if _BARE.match(f):
        return "rotulo_nu"
    if _REL.search(f):
        return "relativa"
    if _HAS_LABEL.search(f):
        return "dispositivo_sem_ato"
    return None


def _label_tokens(value: str) -> list[list[str]]:
    out = []
    for m in _HAS_LABEL.finditer(fold(value)):
        toks = [("art" if t in ("arts", "artigo", "artigos") else "inciso" if t == "incisos" else
                 "item" if t == "itens" else t) for t in re.findall(r"§|[a-z0-9]+", m.group(0))]
        out.append(toks)
    return out


def resolve(value: str, kind: str, c: dict) -> str:
    rems = [(r, [("art" if t == "artigo" else t) for t in re.findall(r"§|[a-z0-9]+", fold(r))]) for r in c["remissoes"]]
    labels = _label_tokens(value)
    if labels:
        lab = labels[-1]
        hits = sorted({r for r, toks in rems if len(toks) >= len(lab) and toks[-len(lab):] == lab})
        if len(hits) == 1:
            return hits[0]
        if hits:
            return "ambígua: " + " | ".join(hits)
    if kind == "relativa" and re.search(r"\b(?:dest[ea]|nest[ea]) artigo\b|\bdo caput\b", fold(value)):
        art = article_of(c["dispositivo"])
        if art and art.startswith("Art"):
            act = quoted_target(c["dispositivo"]) or own_act(c)
            return f"{act}, {art.lower()} (artigo do chunk)"
    return f"não resolvida: {value}"


# ───────────────────────────── report ─────────────────────────────

def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(mid - half, 3), round(mid + half, 3)]


def stratum(r: dict) -> str | None:
    if r["categoria"] in ("localizada_unica", "localizada_homogenea") and r.get("status") != "vigente":
        return "nao_vigente"
    if r.get("atribuicao") == "citado":
        return "citado"
    if r["categoria"] == "localizada_unica":
        return f"localizada_unica|{r['metodo']}"
    if r["categoria"] == "localizada_homogenea":
        return "localizada_homogenea"
    if r["categoria"] == "entre_dispositivos" and r.get("subcategoria") == "distante":
        return "entre_dispositivos|distante"
    if r["categoria"] in ("parcial", "nao_localizada"):
        return r["categoria"]
    return None


CRITERIA = {
    "nao_vigente": "o chunk citado contém sujeito e objeto e permite ler a relação, e a subcategoria "
                   "(alterado/inalterado/revogado) confere com as redações",
    "citado": "o chunk citado sustenta a tripla e o fato está no texto citado do ato alterado",
    "localizada_unica|exato": "o chunk citado contém sujeito e objeto e permite ler a relação",
    "localizada_unica|tokens": "o chunk citado contém sujeito e objeto e permite ler a relação",
    "localizada_homogenea": "algum dos chunks candidatos sustenta a tripla",
    "entre_dispositivos|distante": "nenhum dispositivo isolado sustenta a tripla (ligação real entre dispositivos)",
    "parcial": "nenhum chunk do corpo sustenta a tripla (a não localização não é falha do casamento)",
    "nao_localizada": "nenhum chunk do corpo sustenta a tripla (a não localização não é falha do casamento)",
}


def _cite(t: dict, r: dict) -> dict:
    base = dict.fromkeys(("chunk_id", "doc_id", "tipo_ato", "numero", "ano", "modulo", "versao", "dispositivo",
                          "pagina_inicio", "pagina_fim", "status_vigencia", "substituida_por", "ato_da_norma",
                          "metodo", "especificidade", "categoria", "subcategoria", "suporte"))
    base.update(categoria=r["categoria"], subcategoria=r.get("subcategoria"), metodo=r.get("metodo"),
                especificidade=r.get("especificidade"), referencias_resolvidas=[], candidatos=[], motivo=r.get("motivo"))
    ev = r.get("evidencia") or []
    if r["categoria"] == "ambigua":
        base["candidatos"] = [{"chunk_id": c["chunk_id"], "dispositivo": c["dispositivo"],
                               "status_vigencia": c["status_vigencia"]} for c in ev]
        return base
    if not ev:
        return base
    c = ev[0]
    base.update({k: c[k] for k in ("doc_id", "tipo_ato", "numero", "ano", "modulo", "versao")})
    base.update(status_vigencia=r["status"], ato_da_norma=r.get("ato_da_norma"), suporte=r.get("suporte"))
    if len(ev) == 1:
        m = _SUBST.search(c["breadcrumb"])
        base.update(chunk_id=c["chunk_id"], dispositivo=c["dispositivo"], pagina_inicio=c["pagina_inicio"],
                    pagina_fim=c["pagina_fim"], substituida_por=m.group(1) if m else None)
    else:
        base["candidatos"] = [{"chunk_id": x["chunk_id"], "dispositivo": x["dispositivo"],
                               "paginas": [x["pagina_inicio"], x["pagina_fim"]]} for x in ev]
        base["motivo"] = f"evidência em {len(ev)} dispositivos com o mesmo status; dispositivo não determinável"
    for side in ("subject", "object"):
        kind = ref_kind(t[side])
        if kind:
            base["referencias_resolvidas"].append({"campo": side, "valor": t[side], "tipo": kind,
                                                   "resolucao": resolve(t[side], kind, c)})
    for q in t.get("qualifiers") or []:
        kind = ref_kind(str(q.get("object", "")))
        if kind:
            base["referencias_resolvidas"].append({"campo": f"qualifier:{q.get('relation')}", "valor": q["object"],
                                                   "tipo": kind, "resolucao": resolve(q["object"], kind, c)})
    return base


def _brief(t: dict, r: dict, i: int) -> dict:
    out = {"linha": i, "doc": t["source_essay_id"], "tripla": [t["subject"], t["relation"], t["object"]],
           "categoria": r["categoria"]}
    for k in ("subcategoria", "status", "metodo", "atribuicao", "ato_da_norma", "suporte", "motivo"):
        if r.get(k):
            out[k] = r[k]
    if r.get("evidencia"):
        out["dispositivos"] = [c["dispositivo"] for c in r["evidencia"]]
    if r.get("lados"):
        out["sujeito_em"] = [c["dispositivo"] for c in r["lados"][0]][:3]
        out["objeto_em"] = [c["dispositivo"] for c in r["lados"][1]][:3]
    return out


def _excerpts(text: str, entities: list[Entity], width: int = 160) -> list[str]:
    f = fold(text)
    out = []
    for e in entities:
        words = [w for w in e.seq.split() if len(w) >= 3] or e.seq.split()
        pos = next((f.find(w) for w in words if f.find(w) >= 0), -1)
        if pos >= 0:
            out.append(text[max(0, pos - width):pos + width].replace("\n", " "))
    return out


def duplicates(triples: list[dict]) -> dict:
    groups = defaultdict(list)
    for t in triples:
        groups[(t["source_essay_id"], fold(t["subject"]), fold(t["relation"]), fold(t["object"]))].append(
            t["source_chunk_index"])
    adjacent = distant = 0
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        s = sorted(idxs)
        extra = len(s) - 1
        adj = sum(1 for a, b in zip(s, s[1:]) if b - a == 1)
        adjacent += adj
        distant += extra - adj
    docs = defaultdict(set)
    for t in triples:
        docs[(fold(t["subject"]), fold(t["relation"]), fold(t["object"]))].add(t["source_essay_id"])
    return {"repeticoes_janelas_adjacentes": adjacent, "repeticoes_no_mesmo_documento_distantes": distant,
            "triplas_distintas_em_mais_de_um_documento": sum(1 for v in docs.values() if len(v) > 1)}


def references(triples: list[dict]) -> dict:
    occ = defaultdict(Counter)
    triples_with = 0
    for t in triples:
        hit = False
        for side in ("subject", "object"):
            k = ref_kind(t[side])
            if k:
                occ[k][t[side]] += 1
                hit = True
        triples_with += hit
        for q in t.get("qualifiers") or []:
            k = ref_kind(str(q.get("object", "")))
            if k:
                occ[f"qualificador_{k}"][q["object"]] += 1
    labels = defaultdict(set)
    for t in triples:
        for side in ("subject", "object"):
            if ref_kind(t[side]) == "rotulo_nu":
                labels[" ".join(tokens(t[side]))].add(t["source_essay_id"])
    return {"triplas_com_referencia_sem_ato": triples_with,
            "ocorrencias": {k: sum(v.values()) for k, v in sorted(occ.items())},
            "rotulos_nus_em_mais_de_um_documento": {k: sorted(v) for k, v in sorted(labels.items()) if len(v) > 1},
            "sujeito_objeto": {k: sorted(v.items()) for k, v in sorted(occ.items()) if not k.startswith("qualificador")}}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(triples: list[dict], docs: list[dict], chunks: list[dict], labels: list[dict] | None = None):
    an = Analysis(triples, docs, chunks)
    main = [an.classify(t, MODES[0]) for t in triples]
    report: dict = {}
    report["alinhamento"] = {d: {**ix.qa, "cobertura_exata": round(ix.qa["caracteres_em_chunk_exato"] /
                                                                   max(1, ix.qa["caracteres_normalizados"]), 4)}
                             for d, ix in an.index.items()}
    cats = Counter(r["categoria"] for r in main)
    report["total_triplas"] = len(triples)
    report["por_categoria"] = dict(sorted(cats.items()))
    by_doc = defaultdict(Counter)
    for t, r in zip(triples, main):
        by_doc[t["source_essay_id"]][r["categoria"]] += 1
    report["por_documento"] = {d: dict(sorted(c.items())) for d, c in sorted(by_doc.items())}
    loc = [r for r in main if r["categoria"] in ("localizada_unica", "localizada_homogenea")]
    report["por_metodo"] = dict(Counter(r["metodo"] for r in loc))
    report["vigencia"] = {
        "status": dict(Counter(r["status"] for r in loc)),
        "nao_vigente_subcategoria": dict(Counter(r["subcategoria"] for r in loc if r["status"] != "vigente")),
        "nao_vigente_suporte": dict(Counter(r["suporte"] for r in loc if r["status"] != "vigente")),
        "limite_inferior": sum(1 for r in main if r["categoria"] == "localizada_unica" and r["status"] != "vigente"),
        "localizadas_nao_vigentes": sum(1 for r in loc if r["status"] != "vigente"),
        "limite_superior": sum(1 for r in main if r.get("exposicao_nao_vigente")),
        "ambiguas": cats.get("ambigua", 0),
    }
    report["entre_dispositivos"] = dict(Counter(r["subcategoria"] for r in main if r["categoria"] == "entre_dispositivos"))
    att = Counter((t["source_essay_id"], r["atribuicao"]) for t, r in zip(triples, main)
                  if r["categoria"] in ("localizada_unica", "localizada_homogenea"))
    report["atribuicao"] = {
        "por_documento": {d: {a: n for (dd, a), n in sorted(att.items()) if dd == d} for d in sorted({d for d, _ in att})},
        "atos_da_norma_citados": dict(Counter(r["ato_da_norma"] for r in loc if r["atribuicao"] == "citado")),
        "dispositivos_citados_nao_parseados": sorted({c["dispositivo"] for c in chunks
                                                      if quoted_target(c["dispositivo"]) == "não parseado"}),
        "dispositivos_citados": len({c["dispositivo"] for c in chunks if quoted_target(c["dispositivo"])}),
        "artigos_alteradores_inteiros": sorted(f"{c['doc_id']} {c['dispositivo']} -> {formula_target(c)}" for c in chunks
                                               if not quoted_target(c["dispositivo"]) and find_quotes(c["texto"])
                                               and formula_target(c)),
    }
    report["referencias_sem_ato"] = references(triples)
    cites = [_cite(t, r) for t, r in zip(triples, main)]
    res = Counter()
    for c in cites:
        for ref in c["referencias_resolvidas"]:
            res[("resolvida" if not ref["resolucao"].startswith(("não", "ambígua")) else ref["resolucao"].split(":")[0])] += 1
    report["referencias_sem_ato"]["resolucao_nas_localizadas"] = dict(res)
    report["repeticoes"] = duplicates(triples)
    report["sensibilidade"] = {MODES[0]: dict(sorted(cats.items()))}
    for mode in MODES[1:]:
        rs = [an.classify(t, mode) for t in triples]
        report["sensibilidade"][mode] = dict(sorted(Counter(r["categoria"] for r in rs).items()))
        report["sensibilidade"][mode + "_nao_vigentes_localizadas"] = sum(
            1 for r in rs if r["categoria"] in ("localizada_unica", "localizada_homogenea") and r["status"] != "vigente")
    rng = random.Random(SEED)
    exemplos = defaultdict(list)
    for i, (t, r) in enumerate(zip(triples, main)):
        exemplos[r["categoria"]].append(i)
        if r.get("status") not in (None, "vigente"):
            exemplos["nao_vigente"].append(i)
        if r.get("atribuicao") == "citado":
            exemplos["citado"].append(i)
    report["exemplos"] = {k: [_brief(triples[i], main[i], i) for i in sorted(rng.sample(v, min(10, len(v))))]
                          for k, v in sorted(exemplos.items())}
    strata = defaultdict(list)
    for i, r in enumerate(main):
        s = stratum(r)
        if s:
            strata[s].append(i)
    report["estratos"] = {k: len(v) for k, v in sorted(strata.items())}
    report["validacao"] = validation(labels or [], strata)
    return an, main, cites, report, strata


def validation(labels: list[dict], strata: dict) -> dict:
    out = {"criterios": CRITERIA}
    by = defaultdict(list)
    for lab in labels:
        by[lab["estrato"]].append(lab)
    for k, labs in sorted(by.items()):
        n, ok = len(labs), sum(1 for x in labs if x["correto"])
        out[k] = {"rotulados": n, "corretos": ok, "precisao": round(ok / n, 3) if n else None, "ic95": wilson(ok, n),
                  "tamanho_estrato": len(strata.get(k, [])) if k != "referencia" else None,
                  "exaustivo": n >= len(strata.get(k, [])) if k != "referencia" else True}
    return out


def sample_of(k: str, idxs: list[int]) -> list[int]:
    """Exhaustive up to EXHAUSTIVE_UP_TO, else a sample that depends only on this stratum."""
    if len(idxs) <= EXHAUSTIVE_UP_TO:
        return list(idxs)
    return sorted(random.Random(f"{SEED}:{k}").sample(idxs, SAMPLE_PER_STRATUM))


def sample(an: Analysis, triples: list[dict], main: list[dict], strata: dict) -> list[dict]:
    out = []
    for k, idxs in sorted(strata.items()):
        pick = sample_of(k, idxs)
        for i in pick:
            t, r = triples[i], main[i]
            s, o = Entity(t["subject"]), Entity(t["object"])
            item = {"estrato": k, **_brief(t, r, i), "qualifiers": t.get("qualifiers") or []}
            shown = r.get("evidencia") or [c for side in (r.get("lados") or ([], [])) for c in side][:2]
            if not shown and r["categoria"] == "nao_localizada":
                body = an.index[t["source_essay_id"]].crossing(t["source_char_start"], t["source_char_end"])
                scored = sorted(body, key=lambda c: -sum(x in an.text[c["chunk_id"]].stems for x in s.stems + o.stems))
                shown = scored[:2]
            item["trechos"] = [{"dispositivo": c["dispositivo"], "status": c["status_vigencia"],
                                "trechos": _excerpts(c["texto"], [s, o])} for c in shown[:3]]
            if r.get("status") not in (None, "vigente"):
                item["sucessoras"] = [{"dispositivo": d["dispositivo"], "trechos": _excerpts(d["texto"], [s, o])}
                                      for c in r["evidencia"] for d in an.successors.get(c["chunk_id"], [])][:2]
            out.append(item)
    return out


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--triplas", type=Path, default=processed("pt_aneel"))
    ap.add_argument("--corpus", type=Path, default=interim("pt_aneel", "docs.json"))
    ap.add_argument("--chunks", type=Path, default=audit_dir("pt_aneel") / "chunks_depois.jsonl")
    ap.add_argument("--out", type=Path, default=audit_dir("pt_aneel") / "impacto_triplas.json")
    ap.add_argument("--anotadas", type=Path, default=audit_dir("pt_aneel") / "triplas_anotadas.jsonl")
    ap.add_argument("--rotulos", type=Path, default=RESOURCES_DIR / "gold" / "triplas_rotulos.jsonl")
    ap.add_argument("--amostra", type=Path, help="write the items to label (exhaustive or stratified sample)")
    args = ap.parse_args(argv)
    triples = _load_jsonl(args.triplas)
    docs = json.loads(args.corpus.read_text(encoding="utf-8"))
    chunks = _load_jsonl(args.chunks)
    labels = _load_jsonl(args.rotulos) if args.rotulos.exists() else []
    an, main_rows, cites, report, strata = run(triples, docs, chunks, labels)
    report = {"entradas": {str(p).replace("\\", "/"): sha256(p) for p in (args.triplas, args.corpus, args.chunks)},
              "escopo": "triplas aceitas pelo filtro de groundedness; rejeitadas e o probe de 3.500 caracteres ficam fora",
              **report}
    for p in (args.out, args.anotadas):
        p.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(args.anotadas, "w", encoding="utf-8", newline="\n") as f:
        for t, c in zip(triples, cites):
            f.write(json.dumps({**t, "citacao": c}, ensure_ascii=False) + "\n")
    if args.amostra:
        with open(args.amostra, "w", encoding="utf-8", newline="\n") as f:
            for item in sample(an, triples, main_rows, strata):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("por_categoria", "vigencia", "estratos")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    sys.exit(main())
