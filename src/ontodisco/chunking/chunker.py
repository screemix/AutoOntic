"""Parsed tree → self-sufficient chunks (REN: article; PRODIST: item; tables apart).

Packing rule: a unit (article / top item) is one chunk when it fits the
embedding budget and all its devices share the unit's validity status.
Otherwise it is expanded into its children, recursively, and contiguous
blocks with the same status are packed greedily. A device whose status
differs from its parent's (revoked, or superseded wording) always becomes a
chunk of its own. The ancestors' own texts (caput, § enunciado, item
enunciado) go to ``contexto``. They are not truncated unless the chain alone
exceeds ``CTX_MAX_TOKENS``: then the farthest ancestors are replaced by "[…]"
and, if needed, the nearest enunciado is cut at a sentence end (the
immediate parent is always present), so the chunk's own text keeps room in
the embedding limit.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from src.ontodisco.chunking.extract import EMBEDDING_MAX_TOKENS, SourceText, count_tokens
from src.ontodisco.chunking.schema import RegulatoryChunk
from src.ontodisco.chunking.structure import TRAILER_LABEL, Heading, Node, Parsed, act_label, find_quotes
from src.ontodisco.chunking.tables import TableRegion
from src.ontodisco.core.text_chunk import iter_chunks

MAX_TOKENS = EMBEDDING_MAX_TOKENS
MARGIN = 16                      # tokens kept free for join/breadcrumb approximation
FALLBACK_CHARS = 1200            # unstructured text windows (≈ 300-400 tokens)
FALLBACK_OVERLAP = 200
CTX_MAX_TOKENS = 200             # ancestors' enunciados above this are shortened (see module docstring)
ITEM_FAMILIES = ("PRODIST", "PRORET")  # numbered items as devices (no articles)
_PARTS = ("Epígrafe", "Ementa", "Preâmbulo", "Assinatura", TRAILER_LABEL)
_DEVICE = ("artigo", "paragrafo", "inciso", "alinea", "item")


def norm_text(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return s.strip()


@dataclass
class Block:
    start: int
    end: int
    node: Node                    # node whose path names the block
    kind: str = "text"            # text | table | citado | leafpart | continua
    full: bool = False            # covers node's whole subtree
    isolated: bool = False
    status: str = "vigente"
    label: str | None = None      # explicit dispositivo (leaf parts, quoted text)
    extra_ctx: str = ""           # enunciado repeated for leaf parts >= 2
    tokens: int = 0
    table: TableRegion | None = None
    target: str | None = None


@dataclass
class DocResult:
    chunks: list[RegulatoryChunk]
    warnings: list[str] = field(default_factory=list)
    table_report: list[dict] = field(default_factory=list)
    fidelity: dict = field(default_factory=dict)


class Assembler:
    def __init__(self, parsed: Parsed):
        self.p = parsed
        self.src: SourceText = parsed.src
        self.meta = parsed.src.meta
        self.flow = parsed.src.flow
        self.chunks: list[RegulatoryChunk] = []
        self.ids: Counter = Counter()
        self.warnings: list[str] = []
        self._tok_cache: dict[str, int] = {}

    # ─────────────── helpers ───────────────
    def tok(self, s: str) -> int:
        if s not in self._tok_cache:
            self._tok_cache[s] = count_tokens(s)
        return self._tok_cache[s]

    def doc_label(self) -> str:
        m = self.meta
        if m.familia == "PRORET":
            return f"PRORET Submódulo {m.modulo} (v{m.versao})" if m.versao else \
                f"PRORET Submódulo {m.modulo} (versão não informada)"
        if m.familia == "PRODIST":
            if m.versao:
                return f"PRODIST Módulo {m.modulo} (rev. {m.versao})"
            extra = f"; alterações até {m.ultima_alteracao}" if m.ultima_alteracao else ""
            return f"PRODIST Módulo {m.modulo} (revisão não informada{extra})"
        return f"REN {m.numero}/{m.ano}" if m.numero else f"REN s/nº/{m.ano}"

    def heading_shorts(self, hierarquia: list[str]) -> list[str]:
        shorts = {h.text: h.short for h in self.p.headings}
        return [shorts[h] for h in hierarquia if shorts.get(h)]

    def head_text(self, node: Node) -> str:
        return norm_text(self.flow[node.start:node.head_end])

    def path_str(self, node: Node) -> str:
        nodes = [n for n in node.path() if n.kind in _DEVICE]
        if not nodes:
            return ""
        if self.meta.familia in ITEM_FAMILIES:
            items = [i for i, n in enumerate(nodes) if n.kind == "item"]
            if not items:
                return ", ".join(n.label for n in nodes)
            return ", ".join(n.label for n in nodes[items[-1]:])  # "item 2.5.3, alínea b"
        return ", ".join(n.label for n in nodes)

    def enunciado(self, node: Node) -> str:
        """REN: the device's own text (caput, § or inciso text). PRODIST: the item's
        first paragraph; the rest of its own text (lists, equations, legends) is in
        the item's own chunk."""
        text = self.head_text(node)
        if self.meta.familia in ITEM_FAMILIES:
            return text.split("\n", 1)[0]
        return text

    def ancestors_ctx(self, node: Node, include_self: bool = False) -> str:
        chain = [n for n in node.path() if n.kind in _DEVICE]
        if not include_self and chain and chain[-1] is node:
            chain = chain[:-1]
        return self.fit_ctx([self.enunciado(n) for n in chain])

    def fit_ctx(self, texts: list[str]) -> str:
        """Ancestors' enunciados, shortened only when together above ``CTX_MAX_TOKENS``."""
        ctx = "\n".join(texts)
        if not texts or self.tok(ctx) <= CTX_MAX_TOKENS:
            return ctx
        kept = list(texts)
        while len(kept) > 1 and self.tok("\n".join(["[…]"] + kept)) > CTX_MAX_TOKENS:
            kept.pop(0)                    # farthest ancestor first; the immediate parent stays
        prefix = ["[…]"] if len(kept) < len(texts) else []
        if self.tok("\n".join(prefix + kept)) <= CTX_MAX_TOKENS:
            return "\n".join(prefix + kept)
        last = kept[-1]
        sentences = re.split(r"(?<=[.:;])\s+(?=[A-ZÀ-Ý§\"“])", last)   # not after "Art." / "nº."
        cut = ""
        for sentence in sentences:
            if cut and self.tok("\n".join(prefix + kept[:-1] + [cut + " " + sentence + " […]"])) > CTX_MAX_TOKENS:
                break
            cut = f"{cut} {sentence}".strip()
        if len(cut) < 200 < len(last):
            cut = last                     # first sentence alone is already too long: cut by words below
        while self.tok("\n".join(prefix + kept[:-1] + [cut + " […]"])) > CTX_MAX_TOKENS and len(cut) > 40:
            cut = cut[:int(len(cut) * 0.8)].rsplit(" ", 1)[0]
        return "\n".join(prefix + kept[:-1] + [cut + " […]"])

    def crumb(self, hierarquia: list[str], dispositivo: str | None, status: str, node: Node | None) -> str:
        parts = [self.doc_label()] + self.heading_shorts(hierarquia)
        if dispositivo:
            if len(parts) > 1 and (dispositivo == parts[-1] or dispositivo.startswith(parts[-1] + " (")):
                parts.pop()  # "Anexo I > Anexo I (parte 2/16)" -> "Anexo I (parte 2/16)"
            parts.append(dispositivo)
        text = " > ".join(parts)
        if status == "redacao_alterada":
            text += " [redação anterior]"
            if node is not None and node.meta.get("substituida_por"):
                text += f" [substituída pela {node.meta['substituida_por']}]"
        elif status == "revogado":
            text += " [revogado]"
        return text

    def budget(self, node: Node, extra: str = "") -> int:
        ctx = self.join_ctx(self.ancestors_ctx(node), extra)
        crumb = self.crumb(node.hierarquia, self.path_str(node) + " (parte 9/9)", node.status, None)
        return MAX_TOKENS - self.tok(crumb) - self.tok(ctx) - MARGIN

    def join_ctx(self, ctx: str, extra: str) -> str:
        """``contexto`` of a chunk: ancestors plus the repeated enunciado of a split device, within the cap."""
        if not extra or extra in ctx:
            return ctx
        lines = [x for x in (ctx, extra) if x]
        return self.fit_ctx(lines) if self.tok("\n".join(lines)) > CTX_MAX_TOKENS else "\n".join(lines)

    # ─────────────── expansion ───────────────
    def homogeneous(self, node: Node) -> bool:
        stack = list(node.children)
        while stack:
            c = stack.pop()
            if c.kind == "tabela" or (c.kind in _DEVICE and c.status != node.status):
                return False
            stack.extend(c.children)
        return True

    def expand(self, node: Node) -> list[Block]:
        text = self.flow[node.start:node.end]
        t = self.tok(text)
        if self.homogeneous(node) and t <= self.budget(node):
            kind = "citado" if node.kind == "citado" else "text"
            return [Block(node.start, node.end, node, kind=kind, full=True, status=node.status, tokens=t)]
        blocks: list[Block] = []
        if node.head_end > node.start and self.flow[node.start:node.head_end].strip():
            blocks += self.leaf(node, node.start, node.head_end, head=True)
        for child in node.children:
            if child.kind == "tabela":
                blocks.append(Block(child.start, child.end, child, kind="table", isolated=True, status=node.status,
                                    table=child.meta["table"]))
            elif child.kind == "citado":
                blocks += self.citado(child)
            elif child.kind == "continua":
                for b in self.leaf(node, child.start, child.end, head=False):
                    b.kind = "continua"
                    blocks.append(b)
            else:
                sub = self.expand(child)
                if child.status != node.status:
                    for b in sub:
                        b.isolated = True
                blocks += sub
        return blocks

    def leaf(self, node: Node, start: int, end: int, head: bool, extra: str | None = None) -> list[Block]:
        """Own text of a node; split by lines, then sentences, when above budget.

        ``extra`` overrides the context added to continuation parts (default: the
        node's enunciado for text after a table, the first line for a head)."""
        text = self.flow[start:end]
        enunciado = ""
        first_line = norm_text(text).split("\n", 1)[0]
        if head:
            enunciado = first_line if len(first_line) < 600 else re.split(r"(?<=[.:;])\s", first_line, maxsplit=1)[0]
        cont_ctx = extra if extra is not None else (enunciado if head else self.enunciado(node))
        b_all = self.budget(node, cont_ctx)
        if self.tok(text) <= b_all:
            return [Block(start, end, node, kind="text" if head else "continua", status=node.status,
                          tokens=self.tok(text))]
        pieces = _split_points(text)
        parts, cur_start, cur_tok = [], 0, 0
        for a, b in pieces:
            pt = self.tok(text[a:b])
            if cur_tok and cur_tok + pt > b_all:
                parts.append((cur_start, a))
                cur_start, cur_tok = a, 0
            cur_tok += pt
        parts.append((cur_start, len(text)))
        parts = [(a, b) for a, b in parts if text[a:b].strip()]
        n = len(parts)
        blocks = []
        for k, (a, b) in enumerate(parts, 1):
            label = f"{self.path_str(node) or node.label} (parte {k}/{n})" if n > 1 else None
            ctx_k = "" if (k == 1 and head) else cont_ctx
            blocks.append(Block(start + a, start + b, node, kind="leafpart" if n > 1 else "text", status=node.status,
                                label=label, extra_ctx=ctx_k, tokens=self.tok(text[a:b])))
        return blocks

    def citado(self, node: Node) -> list[Block]:
        parent = node.parent
        target = _target_act(self.head_text(parent)) if parent and parent.kind in _DEVICE else None
        text = self.flow[node.start:node.end]
        budget = self.budget(node, self.head_text(parent) if parent and parent.kind in _DEVICE else "")
        starts = [0] + [m.start(1) for m in _QUOTED_SPLIT.finditer(text)
                        if m.start(1) > 0 and _prev_word_ok(text, m.start(1))]
        if self.tok(text) <= budget:
            starts = [0]
        bounds = list(zip(starts, starts[1:] + [len(text)]))
        blocks = []
        for a, b in bounds:
            seg = text[a:b]
            if not seg.strip():
                continue
            label = _quoted_label(seg)
            disp = f"{self.path_str(parent)} ({label}{' da ' + target if target else ''})" if parent else label
            if self.tok(seg) > budget:
                sub = self.leaf(node, node.start + a, node.start + b, head=False, extra="")
                for k, s in enumerate(sub, 1):
                    s.kind, s.target = "citado", target
                    s.label = f"{disp} (parte {k}/{len(sub)})" if len(sub) > 1 else disp
                    s.extra_ctx = ""
                blocks += sub
            else:
                blocks.append(Block(node.start + a, node.start + b, node, kind="citado", status=node.status,
                                    label=disp, tokens=self.tok(seg), target=target))
        return blocks

    # ─────────────── packing ───────────────
    def pack(self, blocks: list[Block]) -> list[list[Block]]:
        packs, cur, cur_tok, cur_budget = [], [], 0, 0
        for b in blocks:
            if b.isolated or b.kind in ("table", "leafpart") or (b.kind == "citado" and b.label and "(parte" in b.label):
                if cur:
                    packs.append(cur)
                packs.append([b])
                cur, cur_tok = [], 0
                continue
            if cur and (cur_tok + b.tokens > cur_budget or b.status != cur[0].status):
                packs.append(cur)
                cur, cur_tok = [], 0
            if not cur:
                cur_budget = self.budget(b.node, b.extra_ctx) if b.kind != "citado" else \
                    self.budget(b.node, self.head_text(b.node.parent) if b.node.parent else "")
            cur.append(b)
            cur_tok += b.tokens
        if cur:
            packs.append(cur)
        return packs

    # ─────────────── chunk construction ───────────────
    def dispositivo(self, pack: list[Block]) -> str:
        first, last = pack[0], pack[-1]
        unit = first.node.unit() if first.node.kind != "raiz" else first.node
        if len(pack) == 1:
            b = first
            if b.label:
                return b.label
            if b.kind == "continua":
                return self.path_str(b.node)
            if b.full or not b.node.children:
                return self.path_str(b.node)
            if self.meta.familia == "REN" and b.node.kind == "artigo":
                return f"{self.path_str(b.node)}, caput"
            return self.path_str(b.node)
        if first.start == unit.start and last.end >= unit.end and unit.kind in _DEVICE:
            return self.path_str(unit)
        quoted = [b for b in pack if b.kind == "citado"]
        if quoted:
            return self._quoted_range(pack, quoted)
        a = self.dispositivo([first])
        z = last.label or self.path_str(last.node)
        if self.meta.familia in ITEM_FAMILIES:
            return f"itens {a.replace('item ', '')} a {z.replace('item ', '')}"
        common = 0
        pa, pz = [x.strip() for x in a.split(",")], [x.strip() for x in z.split(",")]
        while common < min(len(pa), len(pz)) - 1 and pa[common] == pz[common]:
            common += 1
        return f"{a} a {', '.join(pz[common:])}"

    def _quoted_range(self, pack: list[Block], quoted: list[Block]) -> str:
        """Pack of an amending article: 'Art. 4º (caput e itens 23-I a 23-J da REN 956/2021, Anexo VI)'."""
        host = quoted[0].node.parent
        head = self.path_str(host) if host is not None else (quoted[0].label or "")
        target = quoted[0].target
        inners = []
        for b in quoted:
            m = re.match(r".*?\((.+?)(?: da .+)?\)$", b.label or "")
            inner = m.group(1) if m else ""
            if inner and inner != "texto citado" and "(parte" not in inner:
                inners.append(inner)
        if inners:
            # quoted devices of an amending act are scattered (arts. 13, 27, 144): enumerate, never "a"
            kind = inners[0].split(" ", 1)[0] if " " in inners[0] else ""
            nums = list(dict.fromkeys(x.split(" ", 1)[-1] for x in inners))
            plural = {"item": "itens", "art.": "arts."}.get(kind, kind)
            if len({x.split(" ", 1)[0] for x in inners}) > 1:  # "art. 7º" and "inciso V": keep each label
                labels = list(dict.fromkeys(inners))
                desc = labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} e {labels[-1]}"
            elif len(nums) == 1:
                desc = inners[0]
            elif len(nums) <= 6:
                desc = f"{plural} {', '.join(nums[:-1])} e {nums[-1]}".strip()
            else:
                desc = f"{len(nums)} {plural} citados, de {nums[0]} a {nums[-1]}".strip()
            if any((b.label or "").find("texto citado") >= 0 for b in quoted):
                desc = f"texto citado, {desc}"
        else:
            desc = "texto citado"
        if pack[0].kind != "citado":
            desc = ("caput e " if pack[0].node.kind == "artigo" else "") + desc
        return f"{head} ({desc}{' da ' + target if target else ''})"

    def make_chunk(self, *, start: int, end: int, texto: str, contexto: str, dispositivo: str | None,
                   tipo: str, status: str, hierarquia: list[str], node: Node | None, remissao_ctx: dict) -> None:
        texto = texto.strip()
        if not texto:
            return
        breadcrumb = self.crumb(hierarquia, dispositivo, status, node)
        slug = _slug(dispositivo or tipo)
        self.ids[slug] += 1
        chunk = RegulatoryChunk(
            chunk_id=f"{self.meta.doc_id}::{slug}::{self.ids[slug]}",
            doc_id=self.meta.doc_id, arquivo_fonte=self.meta.arquivo_fonte, familia=self.meta.familia,
            tipo_ato=self.meta.tipo_ato, numero=self.meta.numero, ano=self.meta.ano, modulo=self.meta.modulo,
            versao=self.meta.versao, hierarquia=list(hierarquia), dispositivo=dispositivo, tipo_bloco=tipo,
            breadcrumb=breadcrumb, contexto=contexto.strip(), texto=texto,
            remissoes=remissoes(texto, self.meta, remissao_ctx),
            status_vigencia=status, pagina_inicio=self.src.page_at(start),
            pagina_fim=self.src.page_at(max(start, end - 1)),
        )
        chunk.n_tokens = count_tokens(chunk.texto_embedding())
        self.chunks.append(chunk)

    def emit_pack(self, pack: list[Block]) -> None:
        first = pack[0]
        if first.kind == "table":
            self.emit_table(first)
            return
        node = first.node
        if first.kind == "continua":
            ctx = self.ancestors_ctx(node, include_self=True)
        elif first.kind == "citado":
            ctx = self.ancestors_ctx(node.parent, include_self=True) if node.parent else ""
        else:
            ctx = self.ancestors_ctx(node)
        ctx = self.join_ctx(ctx, first.extra_ctx)
        start, end = first.start, pack[-1].end
        texto = norm_text(self.flow[start:end])
        disp = self.dispositivo(pack)
        self.make_chunk(start=start, end=end, texto=texto, contexto=ctx, dispositivo=disp, tipo="texto",
                        status=first.status, hierarquia=node.hierarquia if node.kind != "citado" else node.parent.hierarquia,
                        node=node, remissao_ctx=self._rctx(node, first.target))

    def emit_table(self, block: Block) -> None:
        t = block.table
        parent = block.node.parent
        anchor = self.path_str(parent) if parent is not None and parent.kind in _DEVICE else ""
        if not anchor:
            shorts = self.heading_shorts(block.node.hierarquia)
            anchor = shorts[-1] if shorts else ""
        base = f"Tabela {t.number}" + (f" ({anchor})" if anchor else "")
        target = None
        if block.node.meta.get("in_quote") and parent is not None and parent.kind in _DEVICE:
            target = _target_act(self.head_text(parent))
            if target:
                base += f" [texto citado de {target}]"
        ctx_chain = self.ancestors_ctx(parent, include_self=True) if parent is not None and parent.kind in _DEVICE else ""
        header_ctx = "\n".join(x for x in (t.caption, (f"```text\n{t.header}\n```" if t.fence else t.header)) if x)
        # later parts repeat caption + header in ``contexto``; with the ancestors, kept within the cap
        rep_ctx = "\n".join(x for x in (ctx_chain, header_ctx) if x)
        if self.tok(rep_ctx) > CTX_MAX_TOKENS:
            rep_ctx = self.fit_ctx([x for x in (ctx_chain, header_ctx) if x])
        crumb_tok = self.tok(self.crumb(block.node.hierarquia, base + " (parte 9/9)", "vigente", None))
        first_budget = MAX_TOKENS - crumb_tok - self.tok(ctx_chain + "\n" + header_ctx) - MARGIN  # header in texto
        budget = MAX_TOKENS - crumb_tok - self.tok(rep_ctx) - MARGIN
        rows, parts, cur, cur_tok = t.rows, [], [], 0
        notes_tok = self.tok(t.notes) if t.notes else 0
        for row in rows:
            rt = self.tok(row)
            if cur and cur_tok + rt > (budget if parts else first_budget):
                parts.append(cur)
                cur, cur_tok = [], 0
            cur.append(row)
            cur_tok += rt
        parts.append(cur)
        if t.notes and cur_tok + notes_tok > budget and len(parts[-1]) > 0:
            parts.append([])
        n = len(parts)
        for k, rows_k in enumerate(parts, 1):
            first_part = k == 1
            if t.mode == "linearizada":
                body = "\n".join(rows_k)
                texto = "\n".join(x for x in ((t.caption if first_part else ""), body) if x)
            elif rows_k or first_part:
                texto = t.render(rows_k, with_caption=first_part, with_header=first_part)
            else:
                texto = ""
            if k == n and t.notes:
                texto = "\n".join(x for x in (texto, t.notes) if x)
            ctx = ctx_chain if first_part else rep_ctx
            disp = base + (f" (parte {k}/{n})" if n > 1 else "")
            self.make_chunk(start=t.start, end=t.end, texto=texto, contexto=ctx, dispositivo=disp, tipo="tabela",
                            status=block.status, hierarquia=block.node.hierarquia, node=block.node,
                            remissao_ctx=self._rctx(parent if parent is not None else block.node, None))
            if self.chunks and self.chunks[-1].dispositivo == disp:
                self.chunks[-1].pagina_inicio, self.chunks[-1].pagina_fim = t.page_start, t.page_end

    def emit_fallback(self, node: Node, label: str | None) -> None:
        text = self.flow[node.start:node.end]
        tipo = "texto" if label else "nao_estruturado"
        if label and self.tok(text) <= MAX_TOKENS - self.tok(self.crumb(node.hierarquia, label, "vigente", None)) - MARGIN:
            self.make_chunk(start=node.start, end=node.end, texto=norm_text(text), contexto="", dispositivo=label,
                            tipo=tipo, status="vigente", hierarquia=node.hierarquia, node=node,
                            remissao_ctx=self._rctx(node, None))
            return
        # forms full of "____" tokenize densely: shrink the window until every one fits the embedding limit
        chars = FALLBACK_CHARS
        while True:
            windows = list(iter_chunks(text, chars, FALLBACK_OVERLAP * chars // FALLBACK_CHARS))
            crumb_tok = self.tok(self.crumb(node.hierarquia, f"{label} (parte 99/99)" if label else "x", "vigente", None))
            if chars <= 300 or all(self.tok(w.context + "\n" + w.body) + crumb_tok + MARGIN <= MAX_TOKENS
                                   for w in windows):
                break
            chars = int(chars * 0.8)
        n = len(windows)
        for k, w in enumerate(windows, 1):
            disp = f"{label} (parte {k}/{n})" if label and n > 1 else label
            self.make_chunk(start=node.start + w.start, end=node.start + w.end, texto=norm_text(w.body),
                            contexto=norm_text(w.context), dispositivo=disp, tipo=tipo, status="vigente",
                            hierarquia=node.hierarquia, node=node, remissao_ctx=self._rctx(node, None))

    def _rctx(self, node: Node | None, target: str | None) -> dict:
        path = [n for n in (node.path() if node is not None else []) if n.kind in _DEVICE]
        art = next((n.label for n in path if n.kind == "artigo"), None)
        shorts = self.heading_shorts(node.hierarquia if node is not None else [])
        return {
            "doc": self.doc_label().split(" (")[0], "artigo": art, "path": [n.label for n in path],
            "capitulo": next((s for s in reversed(shorts) if s.startswith("Cap.")), None),
            "secao": next((s for s in reversed(shorts) if s.startswith("Seção")), None),
            "titulo": next((s for s in reversed(shorts) if s.startswith("Título")), None),
            "target": target,
        }

    # ─────────────── driver ───────────────
    def run(self) -> list[RegulatoryChunk]:
        for node in self.p.root.children:
            if node.kind == "parte":
                self.emit_fallback(node, node.label if node.label in _PARTS else None)
            elif node.kind == "bloco" or (node.kind == "continua" and self.src.fonte == "md"):
                # text with no device under an annex (contract clauses, forms): named after the annex
                shorts = self.heading_shorts(node.hierarquia)
                if self.src.fonte == "md" and self.meta.familia in ITEM_FAMILIES:
                    # prose under a numbered heading before its first item: cited by that heading
                    self.emit_fallback(node, shorts[-1] if shorts else None)
                else:
                    self.emit_fallback(node, shorts[-1] if shorts and shorts[-1].startswith("Anexo") else None)
            elif node.kind == "titulo_anterior":
                self.make_chunk(start=node.start, end=node.end, texto=norm_text(self.flow[node.start:node.end]),
                                contexto="Título substituído pela redação seguinte de mesmo número.",
                                dispositivo=node.label, tipo="texto", status=node.status,
                                hierarquia=node.hierarquia, node=node, remissao_ctx=self._rctx(node, None))
            elif node.kind == "tabela":
                self.emit_table(Block(node.start, node.end, node, kind="table", table=node.meta["table"]))
            else:
                for pack in self.pack(self.expand(node)):
                    self.emit_pack(pack)
        self.annex_markers()
        return self.chunks

    def annex_markers(self) -> None:
        """An annex heading with no extractable content before pages without text layer."""
        missing = self.src.pages_without_text
        if not missing:
            return
        for h in self.p.headings:
            if not (h.short or "").startswith("Anexo"):
                continue
            content = [c for c in self.chunks if h.text in c.hierarquia and c.dispositivo != "Assinatura"]
            page = self.src.page_at(h.start)
            after = [p for p in missing if p > page]
            if content or not after:
                continue
            run = _first_run(after)
            hier = [x.text for x in self.p.headings if x.start < h.start and x.level < h.level][-3:]
            self.make_chunk(start=h.start, end=h.end, texto=h.text,
                            contexto=(f"Conteúdo do anexo sem camada de texto nas páginas {run[0]}–{run[-1]} "
                                      "(provável digitalização); não extraído — requer OCR."),
                            dispositivo=h.short, tipo="anexo", status="vigente", hierarquia=hier, node=None,
                            remissao_ctx={"doc": self.doc_label()})
            self.chunks[-1].pagina_inicio, self.chunks[-1].pagina_fim = run[0], run[-1]


# Split points inside quoted (amending) text: quoted articles, numbered items
# ("105.", "23-B.") at a line start, after a sentence end or after a subtitle.
_QUOTED_SPLIT = re.compile(r"(?:^|(?<=\s))([\"“]?(?:Art\.\s*\d+|\d{1,3}(?:\.\d{1,3})*(?:-[A-Z])?\.\s+(?=[A-ZÀ-Ý])))",
                           re.M)
_NO_SPLIT_BEFORE = frozenset({"item", "itens", "art.", "arts.", "nº", "n°", "o", "a", "do", "da", "no", "na",
                              "e", "ou", "de", "conforme", "anexo", "módulo", "tabela", "seção"})


def _prev_word_ok(text: str, pos: int) -> bool:
    before = text[max(0, pos - 30):pos].rstrip()
    if not before or before.endswith(("\n", ".", ":", ";", ")", "\"", "”")):
        return True
    return before.split()[-1].lower() not in _NO_SPLIT_BEFORE


def _first_run(pages: list[int]) -> list[int]:
    run = [pages[0]]
    for p in pages[1:]:
        if p != run[-1] + 1:
            break
        run.append(p)
    return run


def _split_points(text: str) -> list[tuple[int, int]]:
    """Line pieces; lines longer than ~1200 chars further split at sentence ends, and a sentence
    still longer than that at clause commas/semicolons (last resort, pieces of >= ~600 chars)."""
    pieces, pos = [], 0
    for line in text.split("\n"):
        end = min(pos + len(line) + 1, len(text))
        if len(line) <= 1200:
            pieces.append((pos, end))
        else:
            cuts = [pos + m.end() for m in re.finditer(r"(?<=[.;:])\s+(?=[A-ZÀ-Ý\"“§]|[IVXLC]+\s*-|[a-z]\)\s)", line)]
            last = pos
            for cut in cuts + [end]:
                if cut - last > 1200:
                    for m in re.finditer(r"(?<=[,;])\s+", text[last:cut]):
                        sub = last + m.end()
                        if sub - last >= 600 and cut - sub >= 200:
                            pieces.append((last, sub))
                            last = sub
                pieces.append((last, cut))
                last = cut
        pos = pos + len(line) + 1
    return [(a, b) for a, b in pieces if b > a]


def _slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:80] or "chunk"


_TARGET = re.compile(r"(?:(Anexo\s+[IVXL]+)\s+d[ao]\s+)?Resolu[çc][ãa]o Normativa(?:\s+ANEEL)?\s*n[º°o]\s*([\d.]+)"
                     r"(?:,?\s*de\s*\d{1,2}[º°]?\s*de\s*\w+\s*(?:de\s*)?(\d{4})|\s+de\s+(\d{4}))?", re.IGNORECASE)


def _target_act(caput: str) -> str | None:
    m = _TARGET.search(caput)
    if not m:
        return None
    label = act_label(m.group(2), m.group(3) or m.group(4))
    return f"{label}, {m.group(1)}" if m.group(1) else label


def _quoted_label(seg: str) -> str:
    s = seg.lstrip(" \"“")
    m = re.match(r"Art\.\s*(\d+[º°]?(?:-[A-Z])?)", s)
    if m:
        return f"art. {m.group(1)}"
    m = re.match(r"(\d{1,3}(?:\.\d{1,3})*(?:-[A-Z])?)\.", s)
    if m:
        return f"item {m.group(1)}"
    m = re.match(r"§\s*(\d+)\s*[º°]?", s)
    if m:
        return f"§ {m.group(1)}º"
    m = re.match(r"([IVXLC]{1,6})\s*[-–]", s)
    if m:
        return f"inciso {m.group(1)}"
    return "texto citado"


# ─────────────────────────────── remissões ───────────────────────────────

_EXT_ACT = re.compile(
    r"(?P<kind>Resolu[çc][ãa]o Normativa(?:\s+ANEEL)?|Lei(?:\s+Complementar)?|Decreto(?:-Lei)?|Medida Provis[óo]ria)"
    r"\s*n[º°o]\s*(?P<num>[\d.]+)(?:\s*/\s*(?P<y1>\d{4})|,?\s*de\s*\d{1,2}[º°]?\s*de\s*\w+\s*(?:de\s*)?(?P<y2>\d{4}))?",
    re.IGNORECASE)
_ART_REF = re.compile(r"\b[Aa]rts?\.\s*(\d+[º°]?(?:-[A-Z])?)((?:\s*(?:,|e|a)\s*\d+[º°]?(?:-[A-Z])?)*)")
_PAR_REF = re.compile(r"§\s*(\d+)\s*[º°]?\s+(?:do|deste)\s+(?:art\.\s*(\d+[º°]?(?:-[A-Z])?)|(artigo))")
# D14: "o § 6º" with no article -- a sibling paragraph of the same article. Not a "§ N do/deste art(igo)"
# (_PAR_REF), not a list ("§§"), not followed by another device's article ("§ 2º da Lei…").
_PAR_IRMAO = re.compile(r"(?<![§\w])§\s*(\d+)\s*[º°]?(?![\d\w])(?!\s+(?:do|deste|desta|da|d[ao]s)\s)")
_INC_REF = re.compile(r"\bincisos?\s+([IVXLC]+(?:\s*(?:,|e|a)\s*[IVXLC]+)*)\s+do\s+caput(?:\s+do\s+art\.\s*(\d+[º°]?))?")
_REL = [
    (re.compile(r"\bdeste artigo\b", re.I), "artigo"),
    (re.compile(r"\bdesta Resolu[çc][ãa]o(?: Normativa)?\b", re.I), "doc"),
    (re.compile(r"\bdeste Cap[íi]tulo\b", re.I), "capitulo"),
    (re.compile(r"\bdesta Se[çc][ãa]o\b", re.I), "secao"),
    (re.compile(r"\bdeste T[íi]tulo\b", re.I), "titulo"),
    (re.compile(r"\bdeste M[óo]dulo\b", re.I), "doc"),
]
_ITEM_REF = re.compile(r"\bite(?:m|ns)\s+(\d{1,3}(?:\.\d{1,3})*)(?:\s*(?:a|e)\s*(\d{1,3}(?:\.\d{1,3})*))?"
                       r"(?:\s+do\s+M[óo]dulo\s+(\d+))?")
_SEC_REF = re.compile(r"\bSe[çc][ãa]o\s+(\d+)\.(\d+)\b")
_TAB_REF = re.compile(r"\bTabela\s+(\d+)\b(?!\s*[–-])")
_MOD_REF = re.compile(r"\bM[óo]dulo\s+(\d+)(?:\s+do\s+PRODIST)?")


def remissoes(texto: str, meta, ctx: dict) -> list[str]:
    out: list[str] = []
    doc = ctx.get("doc") or ""

    def add(x: str):
        if x and x not in out:
            out.append(x)

    for m in _EXT_ACT.finditer(texto):
        kind = m.group("kind").lower()
        year = m.group("y1") or m.group("y2")
        if kind.startswith("resolu"):
            add(act_label(m.group("num"), year))
        else:
            name = {"lei": "Lei", "decreto": "Decreto", "medida": "Medida Provisória"}
            label = next((v for k, v in name.items() if kind.startswith(k)), m.group("kind"))
            add(f"{label} nº {m.group('num')}" + (f"/{year}" if year else ""))
    # Quoted amending text belongs to the amended act: its article labels resolve there and
    # its relative references ("deste artigo") are internal to that act, not to this document.
    quotes = find_quotes(texto)
    target = ctx.get("target") or (_target_act(texto[:quotes[0][0]]) if quotes else None)

    if ctx.get("target") and not quotes:
        quotes = [(0, len(texto))]  # a part of quoted text cut from its amending article
    base = target.split(", Anexo")[0] if target else None

    def quoted(pos: int) -> bool:
        return any(a <= pos < b for a, b in quotes)

    def quoted_art(pos: int) -> str | None:
        """Label of the cited article whose text contains ``pos`` ('"Art. 4º …' -> '4º')."""
        a = next((a for a, b in quotes if a <= pos < b), None)
        if a is None:
            return None
        labels = re.findall(r"(?:^|[\"“\n])\s*Art\.\s*(\d+[º°]?(?:-[A-Z])?)", texto[a:pos])
        return labels[-1] if labels else None

    def in_amended(pos: int, rel: str, literal: str) -> None:
        """Relative reference inside quoted text: resolved in the amended act, or marked."""
        art = quoted_art(pos)
        if base and art:
            add(f"{base}, art. {art}{rel}")
        else:
            add(f"não resolvida: {literal}")

    if target:
        add(target)
    for m in _PAR_REF.finditer(texto):
        if quoted(m.start()):
            if m.group(2) and base:
                add(f"{base}, art. {m.group(2)}, § {m.group(1)}º")
            else:
                in_amended(m.start(), f", § {m.group(1)}º", m.group(0))
            continue
        art = m.group(2) or (ctx.get("artigo") or "").replace("Art. ", "") or None
        if m.group(3) and not ctx.get("artigo"):
            add(f"não resolvida: {m.group(0)}")
        elif art:
            add(f"{doc}, art. {art}, § {m.group(1)}º")
    for m in _PAR_IRMAO.finditer(texto):
        line_start = texto.rfind("\n", 0, m.start()) + 1
        before = texto[line_start:m.start()]
        if not before.strip():
            continue  # a paragraph's own label ("§ 7º A obrigação…"), not a reference
        if re.search(r"[.:;]\s*$", before) and re.match(r"\s+[A-ZÀ-Ý]", texto[m.end():]):
            continue  # an inline label after a sentence ("…compartilham. § 4º O rateio…")
        if re.search(r"\barts?\.?\s*\d+[º°]?(?:-[A-Z])?\s*,\s*(?:§\s*\d+[º°]?\s*(?:,|e)\s*)*$", before):
            continue  # "art. 179, §1º e §2º": a paragraph of the article just named
        if re.match(r"(?:\s*(?:,|e)\s*§\s*\d+[º°]?)*\s+(?:do|deste|da)\s+(?:art|lei|resolu)", texto[m.end():],
                    re.IGNORECASE):
            continue  # "nos § 5º e § 6º do Art. 162": a list that names its article (or act) at the end
        if quoted(m.start()):
            in_amended(m.start(), f", § {m.group(1)}º", m.group(0))
        elif ctx.get("artigo"):
            add(f"{doc}, {ctx['artigo'].replace('Art.', 'art.')}, § {m.group(1)}º")
        else:
            add(f"não resolvida: {m.group(0)}")
    for m in _ART_REF.finditer(texto):
        if not texto[:m.start()].strip():
            continue  # the chunk's own label ("Art. 42. …"), not a reference
        tail = texto[m.end():m.end() + 90]
        ext = re.match(r"\s*(?:,\s*)?(?:d[ao]s?|na|no)\s+(Lei|Decreto|Resolu[çc][ãa]o|Medida|Anexo|Constitui)", tail)
        nums = [m.group(1)] + re.findall(r"\d+[º°]?(?:-[A-Z])?", m.group(2) or "")
        in_q = quoted(m.start())
        if in_q and not ext:
            if target:
                for n in nums:
                    add(f"{target.split(', Anexo')[0]}, art. {n}")
            continue
        for n in nums:
            if ext:
                act = _EXT_ACT.search(tail)
                if act and act.group("kind").lower().startswith("resolu"):
                    add(f"{act_label(act.group('num'), act.group('y1') or act.group('y2'))}, art. {n}")
            elif meta.familia == "REN":
                add(f"{doc}, art. {n}")
    for m in _INC_REF.finditer(texto):
        if quoted(m.start()):
            for r in re.findall(r"[IVXLC]+", m.group(1)):
                if m.group(2) and base:
                    add(f"{base}, art. {m.group(2)}, inciso {r}")
                else:
                    in_amended(m.start(), f", inciso {r}", m.group(0))
            continue
        art = (m.group(2) and f"Art. {m.group(2)}") or ctx.get("artigo")
        if not art:
            add(f"não resolvida: {m.group(0)}")
            continue
        for r in re.findall(r"[IVXLC]+", m.group(1)):
            add(f"{doc}, {art.replace('Art.', 'art.')}, inciso {r}")
    for rx, key in _REL:
        for m in rx.finditer(texto):
            if quoted(m.start()):
                if key == "doc":
                    add(base or f"não resolvida: {m.group(0)}")
                elif key == "artigo":
                    in_amended(m.start(), "", m.group(0))
                else:
                    add(f"não resolvida: {m.group(0)}")
                continue
            if key == "doc":
                add(doc)
            elif key == "artigo":
                add(f"{doc}, {ctx['artigo'].replace('Art.', 'art.')}" if ctx.get("artigo") else f"não resolvida: {m.group(0)}")
            else:
                add(f"{doc}, {ctx[key]}" if ctx.get(key) else f"não resolvida: {m.group(0)}")
    if meta.familia == "PRODIST" or "PRODIST" in texto:
        for m in _ITEM_REF.finditer(texto):
            mod = m.group(3) or (meta.modulo if meta.familia == "PRODIST" else None)
            if not mod:
                continue
            rng = m.group(1) + (f" a {m.group(2)}" if m.group(2) else "")
            add(f"PRODIST Módulo {mod}, {'itens' if m.group(2) else 'item'} {rng}")
        for m in _SEC_REF.finditer(texto):
            add(f"PRODIST Módulo {m.group(1)}, Seção {m.group(1)}.{m.group(2)}")
        if meta.familia == "PRODIST":
            for m in _TAB_REF.finditer(texto):
                add(f"PRODIST Módulo {meta.modulo}, Tabela {m.group(1)}")
        for m in _MOD_REF.finditer(texto):
            if m.group(1) != (meta.modulo or ""):
                add(f"PRODIST Módulo {m.group(1)}")
    return out
