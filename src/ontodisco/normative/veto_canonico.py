"""Deterministic veto for relation canonicalization (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2 step 5).

The embedding + LLM merge of ``relation_dedup`` fuses forms whose normative meaning differs. Examples from
the December run, kept as regression cases C7-C11:

* polarity / extremes: "pode suspender fornecimento com aviso prévio" × "… sem aviso prévio";
  "… limite mínimo" × "… limite máximo";
* modality: "deve observar" (a duty) × "observação" (a note field);
* word class: "obrigação" (a duty) × "obrigatório" (a BDGD field property);
* direction: "responsável por" (agent → object) × "responsável" (object → agent).

Active × passive ("deve atender a" × "deve ser atendida por") is NOT vetoed: relation_directions already
keeps inverse forms in one relation and orients each occurrence (the pilot marks "deve ser atendida por"
``inverted``). The bare adjective × "+ por" veto stays because that classifier marked "responsável"
``forward`` next to "responsável por", while the report shows it used object → agent.

``compativel(a, b)`` says whether two surface forms may share a canonical relation, and which rule forbids it.
``aplicar_veto(result)`` splits every canonical relation into groups whose members are pairwise compatible
(the most frequent form keeps the id). ``unir_regencia(result)`` then joins relations that differ only by a
trailing verbal regência preposition ("deve atender" / "deve atender a"), when every pair stays compatible.

No model call; the same input always gives the same output.
"""

from __future__ import annotations

import copy
import logging
import re
import unicodedata
from collections import defaultdict

logger = logging.getLogger(__name__)


def _fold(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _fold(s))


# ───────────── polarity and extremes ─────────────
ANTONIMOS = [("com", "sem"), ("minimo", "maximo"), ("antes", "apos"), ("antes", "depois"),
             ("inferior", "superior"), ("menor", "maior"), ("abaixo", "acima"), ("inicio", "fim"),
             ("entrada", "saida"), ("atingido", "ultrapassado"), ("credito", "debito"),
             ("ativo", "inativo"), ("inclusao", "exclusao"), ("ligacao", "desligamento")]
# clausal negation only: "não pode", "não se aplica", "é vedado"; "perdas não técnicas" is a term, not a negation
_NEG_RX = re.compile(r"(^|\b(se|e|ha|pode|deve|podera|devera)\s)nao\b|\b(vedad[oa]s?|vedacao|proibid[oa]s?|proibicao|"
                     r"nenhum|nunca)\b")


def _polaridade(a: list[str], b: list[str]) -> str | None:
    sa, sb = set(a), set(b)
    for x, y in ANTONIMOS:
        if (x in sa and y in sb and y not in sa and x not in sb) or (y in sa and x in sb and x not in sa and y not in sb):
            return f"polaridade:{x}/{y}"
    if bool(_NEG_RX.search(" ".join(a))) != bool(_NEG_RX.search(" ".join(b))):
        return "polaridade:negação"
    return None


# ───────────── modality and word class ─────────────
_MODAL = [
    ("proibição", re.compile(r"^(nao (pode|deve|podera|devera)|e? ?vedad|e? ?proibid)")),
    ("obrigação", re.compile(r"^(deve|devem|dever|devera|deverao|tem (a )?obrigacao|obrigacao\b|obrigar?\b|e? ?obrigad|"
                             r"cabe a|compete a|incumbe|e? ?responsavel (por|pel[oa])\b)")),
    ("permissão", re.compile(r"^(pode|podem|poder|podera|e facultad|faculdade|tem direito|possivel|possibilidade de)")),
    # a property of a data field or document, not a duty of an agent
    ("atributo", re.compile(r"\bobrigatori[oa]s?\b|\bobrigatoriedade\b|\bopcional\b|\bfacultativ[oa]\b")),
]


_ADVERBIO = re.compile(r"^(somente|apenas|so|tambem|ainda|sempre|igualmente|obrigatoriamente) ")


def modalidade(form: str) -> str:
    f = _ADVERBIO.sub("", _fold(form))
    for name, rx in _MODAL:
        if rx.search(f):
            return name
    return "—"


# ───────────── direction ─────────────
_PASSIVA = re.compile(r"\b(ser|e|sao|foi|sido|seja|sejam|estar|esta)\s+[a-z]+(ad|id)[oa]s?\s+(por|pel[oa]s?)\b")
# [Decisão] only the agentive "por" inverts the arguments ("responsável" × "responsável por"); "X" × "X de Y"
# is a matter of specificity ("capacidade" × "capacidade de"), not of direction, and is left to the LLM merge
_ROLE_PREP = {"por", "pelo", "pela", "pelos", "pelas"}
_ADJ_OR_PART = re.compile(r"(vel|ad[oa]s?|id[oa]s?)$")
_AUX_PASSIVA = {"ser", "sido", "foi", "e", "sao", "seja", "sejam", "sera", "serao", "estar", "esta"}
_REGENCIA = {"a", "ao", "a", "aos", "as", "em", "no", "na", "nos", "nas"}


def _voz(form: str) -> str:
    return "passiva" if _PASSIVA.search(_fold(form)) else "ativa"


def _direcao(a: list[str], b: list[str]) -> str | None:
    """A bare head versus the same head followed by a role preposition ("responsável" × "responsável por …")."""
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    # a bare form already in the passive ("pode ser rescindido") keeps its direction when "por" adds the agent
    if (short and long_[: len(short)] == short and len(long_) > len(short) and long_[len(short)] in _ROLE_PREP
            and _ADJ_OR_PART.search(short[-1]) and not set(short) & _AUX_PASSIVA):
        return f"direção:'{' '.join(short)}'×'{' '.join(short)} {long_[len(short)]}'"
    return None


def compativel(a: str, b: str) -> tuple[bool, str | None]:
    """(True, None) when ``a`` and ``b`` may share a canonical relation; else (False, rule)."""
    if _fold(a) == _fold(b):
        return True, None
    ta, tb = _tokens(a), _tokens(b)
    if (rule := _polaridade(ta, tb)):
        return False, rule
    ma, mb = modalidade(a), modalidade(b)
    if ma != mb:
        return False, f"modalidade:{ma}/{mb}"
    if (rule := _direcao(ta, tb)):
        return False, rule
    return True, None


# ───────────── applying to a RelationDeduplicationResult ─────────────

def _count(item, form) -> int:
    return (getattr(item, "surface_form_counts", None) or {}).get(form, 0)


def _sync(result):
    result.surface_to_id = {f: iid for iid, it in result.items.items() for f in it.surface_forms}
    result.num_canonical = len(result.items)
    if getattr(result, "num_raw", 0):
        result.reduction_pct = 100.0 * (1 - result.num_canonical / result.num_raw)
    return result


def aplicar_veto(result):
    """Copy of ``result`` with each canonical relation split into pairwise-compatible groups.
    Returns (new_result, log) where log lists every split: (item_id, new_id, form, rule)."""
    out = copy.deepcopy(result)
    log = []
    new_items = {}
    for iid, item in out.items.items():
        forms = sorted(item.surface_forms, key=lambda f: (-_count(item, f), f != item.canonical_label, f))
        groups: list[list[str]] = []
        rules: list[str | None] = []
        for f in forms:
            placed = False
            first_rule = None
            for g in groups:
                checks = [compativel(f, m) for m in g]
                if all(ok for ok, _ in checks):
                    g.append(f)
                    placed = True
                    break
                first_rule = first_rule or next(r for ok, r in checks if not ok)
            if not placed:
                groups.append([f])
                rules.append(first_rule)
        for k, g in enumerate(groups):
            if k == 0:
                gid, label = iid, (item.canonical_label if item.canonical_label in g else g[0])
            else:
                gid, label = f"{iid}~{k}", g[0]
                log.extend((iid, gid, f, rules[k]) for f in g)
            new = copy.copy(item)
            new.item_id, new.canonical_label = gid, label
            new.surface_forms = list(g)
            new.surface_form_counts = {f: c for f, c in (item.surface_form_counts or {}).items() if f in g}
            # [Decisão] subject/object types are not recomputed per split (the checkpoint does not keep them
            # per surface form); each part inherits the parent's sets.
            new_items[gid] = new
    out.items = new_items
    return _sync(out), log


def _chave_regencia(form: str) -> str | None:
    toks = _tokens(form)
    if len(toks) >= 2 and modalidade(form) in ("obrigação", "permissão", "proibição") and toks[-1] in _REGENCIA:
        return " ".join(toks[:-1])
    if modalidade(form) in ("obrigação", "permissão", "proibição"):
        return " ".join(toks)
    return None


def unir_regencia(result):
    """Join canonical relations whose forms differ only by a trailing regência preposition of a modal verb
    phrase ("deve atender" / "deve atender a"), when every cross pair is compatible. Returns (result, log)."""
    out = copy.deepcopy(result)
    by_key = defaultdict(set)
    for iid, item in out.items.items():
        for f in item.surface_forms:
            if (k := _chave_regencia(f)) is not None:
                by_key[k].add(iid)
    log = []
    alias = {}

    def root(i):
        while i in alias:
            i = alias[i]
        return i

    for key, ids in sorted(by_key.items()):
        ids = sorted({root(i) for i in ids}, key=lambda i: (-sum((out.items[i].surface_form_counts or {}).values()), i))
        keep = ids[0]
        for other in ids[1:]:
            a, b = out.items[keep], out.items[other]
            if all(compativel(x, y)[0] for x in a.surface_forms for y in b.surface_forms):
                a.surface_forms = a.surface_forms + [f for f in b.surface_forms if f not in a.surface_forms]
                counts = dict(a.surface_form_counts or {})
                for f, c in (b.surface_form_counts or {}).items():
                    counts[f] = counts.get(f, 0) + c
                a.surface_form_counts = counts
                a.subject_types = set(a.subject_types) | set(b.subject_types)
                a.object_types = set(a.object_types) | set(b.object_types)
                del out.items[other]
                alias[other] = keep
                log.append((other, keep, key))
    return _sync(out), log


def canonicalizar_relacoes(result):
    """Veto, then regência join. Returns (result, {"veto": [...], "regencia": [...]})."""
    vetado, log_v = aplicar_veto(result)
    unido, log_r = unir_regencia(vetado)
    logger.info("Veto determinístico: %d forma(s) separada(s) de seu grupo; %d união(ões) por regência",
                len(log_v), len(log_r))
    return unido, {"veto": log_v, "regencia": log_r}


# ───────────── qualifier labels against the closed vocabulary (§4.2 step 3) ─────────────
# [Decisão] rules checked against the qualifier labels of the pilot (legacy): "redação dada por" / "alterado por"
# point to the AMENDING act (the inverse of "nova redação de") and stay unmapped; "período de referência",
# "duração" and "condição de operação" are descriptive (tables), not deadlines or conditions; the label
# "modalidade" in the legacy output is the BDGD tariff modality (objects "COM", "CA"), a homonym.
_QUAL_RULES = [
    ("início do prazo", r"^(inicio|contagem) do prazo|^a partir d|^contad[oa]s? (a partir )?d|^termo inicial"),
    ("prazo", r"^prazos?( maximo| minimo| para| de \w+)?$|^em ate\b|^antecedencia|^tempo (maximo|limite) para|^dentro de"),
    ("vigência início", r"^vigencia( inicio)?$|^inicio (da )?vigencia|^vigente a partir|^entra(da)? em vigor|^produz(ir)? efeito"),
    ("vigência fim", r"^fim (da )?vigencia|^vigencia fim|^vigente ate"),
    ("exceção", r"^excec|^exceto|^salvo|^ressalva|^nao (se )?aplica"),
    ("condição", r"^condicao( previa| necessaria| para| de que)?$|^condicoes( para)?$|^desde que|^se$|^caso$|^em caso de|"
                 r"^hipotese|^sob condicao|^mediante$"),
    ("base normativa", r"^(base|fundamento|amparo) (legal|normativ)|^fundamento$|^conforme$|^nos termos d|^de acordo com$|"
                       r"^previsto em$|^estabelecid[oa] (em|por)$|^referencia normativa|^norma( aplicavel)?$"),
    ("destinatário", r"^destinatari|^beneficiari|^a quem"),
    ("nova redação de", r"^nova redacao"),
    ("modalidade", r"^preferencialmente|^a criterio|^facultativ"),
]
_QUAL_RX = [(lab, re.compile(rx)) for lab, rx in _QUAL_RULES]


def canonizar_qualificador(label: str) -> str | None:
    """Closed-vocabulary label for a free qualifier label, or None when no rule applies."""
    from src.ontodisco.normative.normativo import QUALIFICADORES

    f = _fold(label)
    for q in QUALIFICADORES:
        if f == _fold(q):
            return q
    for lab, rx in _QUAL_RX:
        if rx.search(f):
            return lab
    return None


def canonizar_qualificadores(triplets):
    """Copy of the triples with each qualifier label mapped to the closed vocabulary when a rule applies;
    the extracted label stays in ``relation_original``. Unmapped labels are kept as they are."""
    out = []
    for t in triplets:
        quals = []
        for q in t.get("qualifiers") or ():
            if isinstance(q, dict) and isinstance(q.get("relation"), str):
                canon = canonizar_qualificador(q["relation"])
                if canon and canon != q["relation"]:
                    q = {**q, "relation": canon, "relation_original": q["relation"]}
            quals.append(q)
        out.append({**t, "qualifiers": quals} if t.get("qualifiers") else t)
    return out
