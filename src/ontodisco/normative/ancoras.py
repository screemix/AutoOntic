"""Seed entity anchors (docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md §4.2 step 6).

The December run spread the sector's agents over many canonical entities (``distribuidora`` in 39 groups,
ANEEL and CCEE in two each), and fused the operator ONS with the ONS cost component. A seed file may list
``entidades`` (ignored by the seed-hierarchy loader):

    entidades:
      - rotulo: distribuidora
        aliases: [distribuidora, concessionária de distribuição, agente de distribuição]
        tipos_permitidos: "agente|organiza|empresa|concession|..."   # regex over the folded type
        tipos_excluidos: "valor|padr|dominio|componente|custo|encargo"

``aplicar_ancoras(entity_result, ancoras)`` moves every surface form "<name> [<type>]" whose name is an
alias (case and accents ignored) and whose type passes the two patterns into one canonical entity per
anchor (id ``ent_ancora_<slug>``); everything else stays where entity_dedup put it. Deterministic, no LLM.
Turned on by ``entity_canonicalization.seed_anchors_path``.
"""

from __future__ import annotations

import copy
import logging
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_FORM = re.compile(r"^(?P<name>.*?)\s*\[(?P<type>[^\]]*)\](?:#\d+)?$")


def _fold(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _fold(s)).strip("_")


def carregar_ancoras(path: str | Path) -> list[dict]:
    """``entidades`` of a seed file, following ``extends`` (entries of the extending file come last)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = carregar_ancoras(path.parent / raw["extends"]) if isinstance(raw, dict) and raw.get("extends") else []
    own = (raw.get("entidades") or []) if isinstance(raw, dict) else []
    for a in own:
        if not a.get("rotulo") or not a.get("aliases"):
            raise ValueError(f"{path}: anchor without rotulo/aliases: {a!r}")
    return base + own


def _matcher(ancoras: list[dict]):
    compiled = []
    for a in ancoras:
        names = {_fold(x) for x in a["aliases"]}
        allow = re.compile(a["tipos_permitidos"]) if a.get("tipos_permitidos") else None
        deny = re.compile(a["tipos_excluidos"]) if a.get("tipos_excluidos") else None
        compiled.append((a, names, allow, deny))

    def match(form: str) -> dict | None:
        m = _FORM.match(form.strip())
        name, typ = (m["name"], m["type"]) if m else (form, "")
        n, t = _fold(name), _fold(typ)
        for a, names, allow, deny in compiled:
            if n in names and (allow is None or allow.search(t)) and not (deny and deny.search(t)):
                return a
        return None
    return match


def aplicar_ancoras(result, ancoras: list[dict]):
    """Copy of an EntityDeduplicationResult with anchored forms moved into one entity per anchor.
    Returns (result, log) where log maps anchor label -> list of (form, original entity id)."""
    out = copy.deepcopy(result)
    match = _matcher(ancoras)
    log: dict[str, list] = defaultdict(list)
    moved = defaultdict(list)
    for iid, item in list(out.items.items()):
        keep = []
        for f in item.surface_forms:
            a = match(f)
            if a is None:
                keep.append(f)
            else:
                moved[a["rotulo"]].append((f, iid, (item.surface_form_counts or {}).get(f, 0)))
                log[a["rotulo"]].append((f, iid))
        if len(keep) != len(item.surface_forms):
            item.surface_forms = keep
            item.surface_form_counts = {f: c for f, c in (item.surface_form_counts or {}).items() if f in keep}
            if not keep:
                del out.items[iid]
    template = next(iter(result.items.values()), None)
    for a in ancoras:
        forms = moved.get(a["rotulo"])
        if not forms:
            continue
        gid = "ent_ancora_" + _slug(a["rotulo"])
        anchor = copy.copy(template)
        anchor.item_id, anchor.canonical_label = gid, a["rotulo"]
        anchor.surface_forms = [f for f, _, _ in forms]
        anchor.surface_form_counts = {f: c for f, _, c in forms}
        for attr in ("type_ids",):
            if hasattr(anchor, attr):
                setattr(anchor, attr, set().union(*(getattr(result.items[i], attr, set()) or set()
                                                    for _, i, _ in forms)))
        if hasattr(anchor, "primary_type_id"):
            anchor.primary_type_id = None
        out.items[gid] = anchor
    # the index also holds normalized variants of each form ("ccee [organização]"): remap every key
    taken_from = {}
    for label, forms in moved.items():
        for _, iid, _ in forms:
            taken_from.setdefault(iid, "ent_ancora_" + _slug(label))
    by_label = {a["rotulo"]: "ent_ancora_" + _slug(a["rotulo"]) for a in ancoras}
    index = {}
    for key, iid in result.surface_to_id.items():
        a = match(key)
        if a is not None:
            index[key] = by_label[a["rotulo"]]
        elif iid in out.items:
            index[key] = iid
        elif iid in taken_from:  # every form of the entity went to an anchor
            index[key] = taken_from[iid]
    for iid, it in out.items.items():
        for f in it.surface_forms:
            index.setdefault(f, iid)
    out.surface_to_id = index
    out.num_canonical = len(out.items)
    logger.info("Âncoras da semente: %s", {k: len(v) for k, v in log.items()})
    return out, dict(log)
