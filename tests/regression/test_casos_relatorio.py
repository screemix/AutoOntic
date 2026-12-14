"""Regression cases of docs/reports/AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md (§1.2, §1.3).

No LLM: every case reads recorded outputs in tests/fixtures/regression/ (see ORIGEM.json and
scripts/eval/build_regression_fixtures.py). The *current* output of each stage is the newest
recorded fixture (``_atual``): the normative extraction once phase 4 records it, else the legacy
pilot output; the canonical groups of phase 5/6 once recorded, else the December run.

Cases still failing are ``xfail(strict=True)`` with the phase that must fix them; the phase that
fixes a case removes its marker. C1-C4 are checked on the few-shot devices and, apart, on control
devices of the same pattern that are not in the prompt (``*_controle``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.ontodisco.paths import CONFIGS_DIR
from src.ontodisco.normative.dispositivos import attribute, fold, qualifier_kinds

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "regression"
REN = "REN_1000_2021-12-07::"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _newest(*names: str) -> Path:
    return next(FIX / n for n in names if (FIX / n).exists())


CHUNKS = {c["chunk_id"]: c for c in _jsonl(FIX / "chunks_casos.jsonl")}
LEGACY = _jsonl(FIX / "extracao_legacy.jsonl")
EXTRACAO = _jsonl(_newest("extracao_normativo.jsonl", "extracao_dev_marcado.jsonl", "extracao_legacy.jsonl"))
GRUPOS_REL = json.loads(_newest("grupos_relacoes_v2.json", "grupos_relacoes.json").read_text(encoding="utf-8"))
GRUPOS_ENT = json.loads(_newest("grupos_entidades_v2.json", "grupos_entidades.json").read_text(encoding="utf-8"))


def xfail(fase: int, motivo: str):
    return pytest.mark.xfail(strict=True, reason=f"corrigido na fase {fase}: {motivo}")


def pendente(motivo: str):
    """The phase ran and the predicate still fails; whether the output or the predicate is wrong is a
    human call (docs/reports/IMPLEMENTACAO_MELHORIAS_TRIPLAS.md, pendências). The predicate is not relaxed."""
    return pytest.mark.xfail(strict=True, reason=f"pendente de decisão humana: {motivo}")


def dispositivo_de(t: dict) -> str | None:
    if t.get("dispositivo"):
        return t["dispositivo"]
    return attribute(t, [CHUNKS[c] for c in t.get("source_regulatory_chunk_ids") or [] if c in CHUNKS])


def no(chunk_id: str, rows: list[dict] | None = None) -> list[dict]:
    return [t for t in (EXTRACAO if rows is None else rows) if dispositivo_de(t) == chunk_id]


def tem(texto: str, *termos: str) -> bool:
    f = fold(texto)
    return all(fold(x) in f for x in termos)


def qual(t: dict, rotulo: str, valor: str = "") -> bool:
    return any(re.search(rotulo, fold(q["relation"])) and fold(valor) in fold(q["object"])
               for q in t.get("qualifiers") or [])


def linha(n: int) -> dict:
    return next(t for t in LEGACY if t["_fixture_linha"] == n)


# ───────────────────────── C1-C4: qualifiers on the main triple ─────────────────────────

def test_c1_condicao_art104():
    assert any(tem(t["object"], "conexão gratuita") and "condição" in qualifier_kinds(t)
               for t in no(REN + "art-104-caput-a-2o::1"))


def test_c1_controle_art45():
    assert any(tem(t["subject"] + " " + t["object"], "compartilhamento") and "condição" in qualifier_kinds(t)
               for t in no(REN + "art-45-caput-a-3o::1"))


def test_c2_excecao_art25():
    assert any(tem(t["object"], "via pública") and "exceção" in qualifier_kinds(t)
               for t in no(REN + "art-25-caput-a-inciso-vii::1"))


def test_c2_controle_art63():
    assert any("exceção" in qualifier_kinds(t) for t in no(REN + "art-63::1"))


@pendente("predicado v1 (criterio_ganho_v1); decidido em D01/D02: vale test_c3_prazo_art565_v2")
def test_c3_prazo_art565():
    assert any(tem(t["object"], "retorno", "convencional") and qual(t, "prazo", "30")
               for t in no(REN + "art-565::1"))


def test_c3_controle_art97():
    assert any(tem(t["object"], "projeto") and qual(t, "prazo", "10") for t in no(REN + "art-97::1"))


def _alteracao(rows: list[dict], anexo: str) -> bool:
    return any(re.search(r"alter|reda", fold(t["relation"]) + " " + fold(t.get("tipo_enunciado", "")))
               and tem(t["object"] + " " + json.dumps(t.get("qualifiers") or [], ensure_ascii=False), "956", anexo)
               and qual(t, r"nova redacao")
               for t in rows)


@pendente("predicado v1 (criterio_ganho_v1); decidido em D01/D02: vale test_c4_alteracao_ren1137_art2_v2")
def test_c4_alteracao_ren1137_art2():
    assert _alteracao(no("REN_1137_2025-10-21::art-2o::1"), "anexo i")


@pendente("predicado v1 (criterio_ganho_v1); decidido em D01/D02: vale test_c4_controle_ren1137_art3_v2")
def test_c4_controle_ren1137_art3():
    assert _alteracao(no("REN_1137_2025-10-21::art-3o-parte-1-4::1"), "anexo iv")


# ───────────────────────── C5: cross-references ─────────────────────────

@pytest.mark.parametrize("n, esperado", [
    (17951, "REN 1.000/2021, art. 43"),
    (18456, "REN 1.000/2021, art. 89, § 2º"),
    (52, "PRODIST Módulo 5, item 6"),
])
def test_c5_remissao_resolvida(n, esperado):
    from src.ontodisco.normative.remissoes import resolver_objeto

    t = linha(n)
    chunks = [CHUNKS[c] for c in t["source_regulatory_chunk_ids"] if c in CHUNKS]
    assert resolver_objeto(t["object"], chunks) == esperado


# ───────────────────────── C6: per-device provenance ─────────────────────────

def test_c6_um_dispositivo():
    from src.ontodisco.core.provenance import atribuir_dispositivos

    t = linha(18490)
    (out,) = atribuir_dispositivos([dict(t)], CHUNKS)
    assert out["dispositivo"] == REN + "art-104-caput-a-2o::1"
    assert out["dispositivo_origem"] in ("llm", "heuristica")


# ───────────────────────── C7-C11: relation canonicalization ─────────────────────────

def mesmo_grupo(a: str, b: str) -> bool:
    return GRUPOS_REL.get(a) is not None and GRUPOS_REL.get(a) == GRUPOS_REL.get(b)


def test_c7_obrigatorio_obrigacao():
    assert not mesmo_grupo("obrigatório", "obrigação")


def test_c8_observacao_deve_observar():
    assert not mesmo_grupo("observação", "deve observar")


@pytest.mark.parametrize("a, b", [
    ("pode suspender fornecimento com aviso prévio", "pode suspender fornecimento sem aviso prévio"),
    ("faturamento quando não atingido o limite mínimo", "faturamento quando ultrapassado o limite máximo"),
])
def test_c9_polaridade(a, b):
    assert not mesmo_grupo(a, b)


def test_c10_direcao_responsavel():
    assert not mesmo_grupo("responsável por", "responsável")


def test_c11_deve_atender():
    assert mesmo_grupo("deve atender", "deve atender a")
    assert not mesmo_grupo("deve atender a", "tensão de operação")


# ───────────────────────── C12-C14: entities and versions ─────────────────────────

def grupo_ent(forma: str) -> str | None:
    return GRUPOS_ENT.get(forma)


def test_c12_ons_encargo():
    assert grupo_ent("ONS [entidade]") is not None
    assert grupo_ent("ONS [entidade]") != grupo_ent("ONS [encargo setorial]")
    assert grupo_ent("ONS [entidade]") != grupo_ent("NOS [encargo setorial]")


@pytest.mark.parametrize("formas", [
    ["Distribuidora [organização]", "Distribuidora [agente regulado]", "Concessionária de distribuição [organização]",
     "Agente de distribuição [agente]", "concessionária de distribuição [concessionária]", "Distribuidora [empresa]"],
    ["CCEE [organização]", "Câmara de Comercialização de Energia Elétrica [organização]"],
    ["ANEEL [organização]", "ANEEL [sigla]", "Agência Nacional de Energia Elétrica [organização]"],
])
def test_c13_agentes_convergem(formas):
    grupos = {grupo_ent(f) for f in formas}
    assert None not in grupos and len(grupos) == 1


def test_c14_revisoes_m03_distintas():
    from scripts.export.export_kg_formats import obra_expressao

    o1, e1 = obra_expressao("PRODIST_M03_r10_2018-12-28")
    o2, e2 = obra_expressao("PRODIST_M03_r11_2021-01-01")
    assert o1 == o2 and e1 != e2


# ───────────────────────── N1-N4: what works today must keep working ─────────────────────────

def test_n1_orcamento_estimado_art56():
    assert any(tem(t["object"], "orçamento estimado") and qual(t, "prazo", "30") and qual(t, "condi")
               for t in no(REN + "art-56::1"))


def test_n2_relatorio_comissionamento_art97():
    assert any(tem(t["object"], "relatório de comissionamento") and qual(t, "prazo", "10")
               for t in no(REN + "art-97::1"))


def test_n3_ressarcimento_art102():
    assert any(tem(t["object"], "proprietário") and qual(t, "prazo", "180") and "exceção" in qualifier_kinds(t)
               for t in no(REN + "art-102::1"))


@pytest.mark.parametrize("revogada", ["414", "470", "901"])
def test_n4_revogacoes_ren1000(revogada):
    assert any(re.search(r"revog", fold(t["relation"]) + " " + fold(t.get("tipo_enunciado", "")))
               and tem(t["subject"], "1.000") and tem(t["object"], revogada)
               for t in EXTRACAO if (t.get("dispositivo") or "").startswith(REN)
               or t["source_chunk_id"] in (REN + "0", "REN_1000_2021-12-07@0::0"))


# ───────────────────────── v2 predicates (configs/eval/criterio_ganho_v2.yaml; D01–D03) ─────────────────────────
# The v1 predicates above stay as they are (xfail, pending). These are the pre-registered v2 ones.

def _distribuidora(t: dict) -> bool:
    from src.ontodisco.normative.ancoras import _matcher, carregar_ancoras
    match = _matcher(carregar_ancoras(CONFIGS_DIR / "seeds/aneel_rag_pt_v2.yaml"))
    a = match(f"{t['subject']} [{t.get('subject_type') or 'agente'}]")
    return bool(a) and a["rotulo"] == "distribuidora"


def _prazo_30_dias(t: dict) -> bool:
    from src.ontodisco.normative.veto_canonico import canonizar_qualificador
    return any(canonizar_qualificador(q.get("relation") or "") == "prazo"
               and re.fullmatch(r"(em )?(ate )?30 dias", fold(q.get("object") or "").strip())
               for q in t.get("qualifiers") or [])


def c3_v2(rows: list[dict]) -> bool:
    return any(t.get("tipo_enunciado") == "obrigação" and _distribuidora(t) and _prazo_30_dias(t)
               and (tem(t["object"], "alteração") or tem(t["object"], "retorno", "modalidade", "convencional"))
               for t in rows)


def test_c3_prazo_art565_v2():
    assert c3_v2(no(REN + "art-565::1"))


def test_c3_v2_rejeita_permissao_do_consumidor_e_prazo_solto():
    # the consumer's permission (no deadline) and the legacy line-19437 shape (deadline in the relation name)
    assert not c3_v2([{"tipo_enunciado": "permissão", "subject": "consumidor", "relation": "solicitar",
                       "object": "retorno à modalidade de faturamento convencional", "qualifiers": []},
                      {"tipo_enunciado": "fato", "subject": "distribuidora",
                       "relation": "prazo para providenciar retorno à modalidade tarifária convencional",
                       "object": "30 dias", "qualifiers": []}])


def _item_alterado(obj: str) -> str:
    return re.sub(r"\s+da\s+ren\s+(n[ºo.]*\s*)?956(/2021)?\s*$", "", fold(obj)).strip()


def c4_v2(rows: list[dict]) -> bool:
    """Two triples of the same device: an 'alteração' naming the REN 956 item, and a fact whose
    'nova redação de' qualifier points to that item. Vigência is NOT required (L1)."""
    alts = [_item_alterado(t["object"]) for t in rows
            if t.get("tipo_enunciado") == "alteração" and "956" in fold(t["object"])]
    novas = [fold(q.get("object") or "") for t in rows if t.get("tipo_enunciado") != "alteração"
             for q in t.get("qualifiers") or [] if re.search(r"nova redacao", fold(q.get("relation") or ""))]
    return any(item and item in n and "956" in n for item in alts for n in novas)


def test_c4_alteracao_ren1137_art2_v2():
    assert c4_v2(no("REN_1137_2025-10-21::art-2o::1"))


def test_c4_controle_ren1137_art3_v2():
    assert c4_v2(no("REN_1137_2025-10-21::art-3o-parte-1-4::1"))


def test_c4_v2_exige_as_duas_triplas():
    rows = no("REN_1137_2025-10-21::art-2o::1")
    assert not c4_v2([t for t in rows if t.get("tipo_enunciado") == "alteração"])
    assert not c4_v2([t for t in rows if t.get("tipo_enunciado") != "alteração"])


def test_pre_registro_v1_intacto():
    import hashlib
    raw = (CONFIGS_DIR / "eval/criterio_ganho_v1.yaml").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == V1_SHA256


# sha256 of the v1 pre-registration (LF-normalized) at commit time: D03 forbids editing it.
V1_SHA256 = "3a514c5edda7b21f149f2479a644ed304ea436974daf2e01ea7850e7354f30a6"
