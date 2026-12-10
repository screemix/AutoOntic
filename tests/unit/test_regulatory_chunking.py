"""Structural chunking of the ANEEL PDFs (src/ontodisco/chunking).

Fixtures in tests/fixtures/aneel_chunks/ are the unmodified pdftotext output (raw
and -layout) of selected pages of the PDFs in data/raw/, with their physical
page numbers (regenerate with make_fixtures.py). One test per criterion C1-C10,
plus the cases named in the audit plan.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "aneel_chunks"


def _tokenizer_available() -> bool:
    try:
        from src.ontodisco.chunking.extract import count_tokens

        return count_tokens("teste") > 0
    except Exception:  # model not in the local HF cache
        return False


pytestmark = pytest.mark.skipif(not _tokenizer_available(),
                                reason="needs the facebook/mcontriever tokenizer in the local HF cache")


@lru_cache(maxsize=None)
def _run(name: str):
    from src.ontodisco.chunking.__main__ import chunk_source
    from src.ontodisco.chunking.extract import build_source

    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    pages = data["paginas"]
    src = build_source(Path(data["arquivo"]), [p["raw"] for p in pages], [p["layout"] for p in pages],
                       [p["numero"] for p in pages])
    return chunk_source(src)


def chunks(name: str):
    return _run(name)[2]


def by_disp(name: str, dispositivo: str, status: str | None = None):
    found = [c for c in chunks(name) if c.dispositivo == dispositivo and (status is None or c.status_vigencia == status)]
    assert found, f"{dispositivo!r} not found in {name}: {[c.dispositivo for c in chunks(name)]}"
    return found


REN1000, REN1095, REN1137 = "ren_1000_2021_consolidada", "ren_1095_2024", "ren_1137_2025"
V13, V14 = "prodist_modulo_8_v13", "prodist_modulo_8_v14"
ALL = (REN1000, REN1095, REN1137, V13, V14)


# ── C1: unit integrity ─────────────────────────────────────────────────────

def test_c1_article_across_pages_stays_whole():
    """REN 1.000 Art. 42 runs from p. 14 to p. 15 with the Leis.org footer in between."""
    (art,) = by_disp(REN1000, "Art. 42")
    assert (art.pagina_inicio, art.pagina_fim) == (14, 15)
    assert art.texto.startswith("Art. 42. O consumidor")
    assert "Parágrafo único" in art.texto and "Leis.org" not in art.texto and "/187" not in art.texto


# ── C2: hierarchy ──────────────────────────────────────────────────────────

def test_c2_hierarchy_and_breadcrumb_from_document_labels():
    (art,) = by_disp(REN1000, "Art. 42")
    assert art.hierarquia == ["TÍTULO I PARTE GERAL", "CAPÍTULO I DAS DISPOSIÇÕES GERAIS", "Seção II Das Definições"]
    assert art.breadcrumb == "REN 1.000/2021 > Título I > Cap. I > Seção II > Art. 42"
    item = by_disp(V14, "itens 26 a 26.5")[0]
    assert item.breadcrumb == "PRODIST Módulo 8 (rev. 14) > Seção 8.1 > itens 26 a 26.5"


# ── C3: enumerations keep their enunciado ──────────────────────────────────

def test_c3_alinea_carries_the_whole_ancestor_chain():
    (ali,) = by_disp(REN1000, "Art. 67, inciso II, alínea b")
    assert ali.texto.startswith("b) Carteira de Identidade")
    ctx = ali.contexto.splitlines()
    assert ctx[0].startswith("Art. 67. O consumidor e demais usuários devem fornecer")
    assert ctx[1] == "II - para pessoa física, apresentação de:"


def test_c3_lettered_inciso_is_not_a_repeated_inciso():
    """'I-A - autoconsumo remoto' and 'I - C - armazenador' are incisos I-A / I-C, not a second inciso I."""
    art2 = [c for c in chunks(REN1000) if c.dispositivo and c.dispositivo.startswith("Art. 2º")]
    assert not [c for c in art2 if c.status_vigencia != "vigente" and c.dispositivo.startswith("Art. 2º, inciso I")
                and c.texto.startswith(("I -", "I-A", "I - C"))]
    holder = [c for c in art2 if "I-A - autoconsumo remoto" in c.texto]
    assert holder and all(c.status_vigencia == "vigente" for c in holder)
    assert any("I - C - armazenador autônomo" in c.texto and c.status_vigencia == "vigente" for c in art2)


# ── C4: tables ─────────────────────────────────────────────────────────────

def test_c4_multipage_table_is_one_chunk_with_its_caption():
    (tab,) = by_disp(V14, "Tabela 2 (item 46)")
    assert tab.tipo_bloco == "tabela" and (tab.pagina_inicio, tab.pagina_fim) == (13, 14)
    assert tab.texto.startswith("Tabela 2 – Limites das distorções harmônicas totais")
    assert "DTT95%" in tab.texto and "10,0%" in tab.texto
    # the item that introduces the table is its own chunk, the table is not split from its caption
    assert by_disp(V14, "item 46")[0].texto.startswith("46.")


def test_c4_table_part_two_repeats_caption_and_header_in_contexto():
    """REN 1.137 Tabela 15 (inside the text quoted from REN 956/2021) splits in two parts."""
    parts = [c for c in chunks(REN1137) if c.tipo_bloco == "tabela" and c.dispositivo.startswith("Tabela 15 ")]
    assert [p.dispositivo.endswith(f"(parte {k}/2)") for k, p in enumerate(parts, 1)] == [True, True]
    assert "[texto citado de REN 956/2021, Anexo VI]" in parts[0].dispositivo
    second = parts[1]
    assert "Tabela 15 - Informações sobre os valores relativos à Cessão Emergencial" in second.contexto
    assert "Informação" in second.contexto and "Periodicidade" in second.contexto  # header row
    assert "Tabela 15 -" not in second.texto
    assert second.contexto.startswith("Art. 4º O Anexo VI da Resolução Normativa nº 956")


# ── C5: metadata ───────────────────────────────────────────────────────────

def test_c5_metadata_from_the_document_itself():
    art = by_disp(REN1000, "Art. 42")[0]
    assert (art.tipo_ato, art.numero, art.ano, art.familia) == ("Resolução Normativa", "1.000", 2021, "REN")
    assert art.versao == "compilação Leis.org/aneel gerada em 25/08/2026"
    assert by_disp(REN1095, "Art. 1º")[0].versao == "DOU de 26/06/2024, edição 121"
    item = by_disp(V14, "itens 26 a 26.5")[0]
    assert (item.tipo_ato, item.numero, item.ano, item.modulo, item.versao) == \
        ("Resolução Normativa", "956", 2021, "8", "14")


def test_c5_unsuffixed_prodist_file_gets_null_version_with_reason():
    from src.ontodisco.chunking.extract import parse_metadata

    data = json.loads((FIXTURES / f"{V14}.json").read_text(encoding="utf-8"))
    meta = parse_metadata(Path("prodist_modulo_8.pdf"), [p["raw"] for p in data["paginas"]])
    assert meta.versao is None and "versao" in meta.nulos
    assert meta.numero == "956" and meta.modulo == "8"


# ── C6: validity ───────────────────────────────────────────────────────────

def test_c6_revoked_alinea_is_its_own_chunk():
    (rev,) = by_disp(REN1000, "Art. 67, inciso II, alínea b")
    assert rev.status_vigencia == "revogado" and "(Revogado" in rev.texto
    assert rev.breadcrumb.endswith("[revogado]") and rev.citacao().endswith("dispositivo revogado")
    for c in chunks(REN1000):
        if c.status_vigencia == "vigente":  # no current chunk opens with a revoked device
            assert not re.search(r"\(Revogad[oa][^()]*\)\s*$", c.texto.split("\n", 1)[0]), c.chunk_id


def test_c6_superseded_wording_is_separated_from_the_current_one():
    """Art. 1º, § 1º, inciso IV appears twice: previous wording, then the current one (REN 1.162/2026)."""
    old, new = by_disp(REN1000, "Art. 1º, § 1º, inciso IV")
    assert (old.status_vigencia, new.status_vigencia) == ("redacao_alterada", "vigente")
    assert old.chunk_id != new.chunk_id
    assert "[redação anterior] [substituída pela REN 1.162/2026]" in old.breadcrumb
    assert "(Redação dada pela Resolução Normativa nº1162/2026)" in new.texto


def test_c6_status_reaches_the_descendants_of_a_superseded_device():
    """Art. 160: the previous caput carried incisos I-V; the current caput (REN 1.059/2023) has none.
    The incisos belong to the superseded wording and must not be served as current."""
    old = [c for c in chunks(REN1000) if c.dispositivo == "Art. 160"]
    assert old and old[0].status_vigencia == "redacao_alterada"
    assert "I - a partir de 1º de julho de 2019: 2.500 kW" in old[0].texto
    assert "[substituída pela REN 1.059/2023]" in old[0].breadcrumb
    (new,) = by_disp(REN1000, "Art. 160", "vigente")
    assert new.texto.startswith("Art. 160. O consumidor do grupo A")
    for c in chunks(REN1000):
        if c.status_vigencia == "vigente" and c.dispositivo and c.dispositivo.startswith("Art. 160"):
            assert "2.500 kW" not in c.texto, c.chunk_id


def test_c6b_audit_flags_current_chunk_under_superseded_device():
    from src.ontodisco.chunking.audit.criteria import audit_after

    rows = [c.to_dict() for c in chunks(REN1000)]
    assert audit_after(rows)["violacoes_por_criterio"]["C6b"] == 0
    old = next(r for r in rows if r["dispositivo"] == "Art. 160")
    planted = dict(old, chunk_id="x::1", dispositivo="Art. 160, inciso I", status_vigencia="vigente")
    rows.insert(rows.index(old) + 1, planted)
    assert audit_after(rows)["violacoes_por_criterio"]["C6b"] == 1


def test_lettered_inciso_with_colon():
    """REN 1.000 Art. 668: 'II-A: até 30 de setembro de 2022, para:' is inciso II-A, not text of inciso II."""
    _, parsed, cks = _run(REN1000)
    labels = []

    def walk(n):
        for c in n.children:
            if c.kind == "inciso" and n.label == "Art. 668":
                labels.append(c.label)
            walk(c)

    walk(parsed.root)
    assert labels == ["inciso I", "inciso II", "inciso II-A", "inciso III", "inciso IV"]
    assert all(c.status_vigencia == "vigente" for c in cks if c.dispositivo and
               c.dispositivo.startswith("Art. 668, inciso II,") and "alínea g" not in c.dispositivo)


def test_c6_superseded_section_title():
    (old,) = by_disp(REN1000, "Seção VII (título, redação anterior)")
    assert old.status_vigencia == "redacao_alterada"
    assert old.texto == "Seção VII Da Arrecadação da Contribuição Para o Custeio do Serviço de Iluminação Pública"
    art = [c for c in chunks(REN1000) if c.dispositivo and c.dispositivo.startswith("Art. 476")][0]
    assert art.hierarquia[-1].startswith("Seção VII Da Arrecadação da Contribuição Para o Custeio, a Expansão")
    assert "Logradouros Públicos" in art.hierarquia[-1]  # wrapped title kept whole


# ── C7: size ───────────────────────────────────────────────────────────────

def test_c7_token_counts_are_measured_and_bounded():
    from src.ontodisco.chunking.extract import EMBEDDING_MAX_TOKENS, count_tokens

    for name in ALL:
        for c in chunks(name):
            assert c.n_tokens == count_tokens(c.texto_embedding())
            assert c.n_tokens <= EMBEDDING_MAX_TOKENS, (c.chunk_id, c.n_tokens)


# ── C8: noise ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("noise", ["Leis.org", "Gerado em:", "Este conteúdo não substitui", "DIÁRIO OFICIAL DA UNIÃO",
                                   "/187\n"])
def test_c8_no_page_noise(noise):
    for name in ALL:
        for c in chunks(name):
            assert noise not in c.texto + "\n", (c.chunk_id, noise)


# ── C9: versions ───────────────────────────────────────────────────────────

def test_c9_same_item_in_two_revisions_stays_distinct():
    a = [c for c in chunks(V13) if c.dispositivo.startswith("itens 26 a")][0]
    b = [c for c in chunks(V14) if c.dispositivo.startswith("itens 26 a")][0]
    assert (a.versao, b.versao) == ("13", "14")
    assert a.chunk_id.startswith(V13 + "::") and b.chunk_id.startswith(V14 + "::")
    assert a.breadcrumb.startswith("PRODIST Módulo 8 (rev. 13)") and b.breadcrumb.startswith("PRODIST Módulo 8 (rev. 14)")
    assert a.texto.startswith("26.") and b.texto.startswith("26.")


# ── C10: self-sufficiency ──────────────────────────────────────────────────

def test_c10_citation_from_the_chunk_alone():
    (art,) = by_disp(REN1000, "Art. 42")
    assert art.citacao() == "REN 1.000/2021 (compilação Leis.org/aneel gerada em 25/08/2026), Art. 42, p. 14-15"
    tab = by_disp(V14, "Tabela 2 (item 46)")[0]
    assert tab.citacao() == ("PRODIST Módulo 8 (rev. 14), aprovado pela Resolução Normativa nº 956/2021, "
                             "Tabela 2 (item 46), p. 13-14")


def test_c10_relative_reference_resolved_to_absolute():
    (art,) = by_disp(REN1000, "Art. 42")
    assert "deste artigo" in art.texto
    assert "REN 1.000/2021, art. 42" in art.remissoes


def test_c10_audit_reports_no_violation_on_fixtures():
    from src.ontodisco.chunking.audit.criteria import audit_after

    rows = [c.to_dict() for name in ALL for c in chunks(name)]
    nulls = {name: _run(name)[0].meta.nulos for name in ALL}
    result = audit_after(rows, null_reasons=nulls, rerun_ids=[r["chunk_id"] for r in rows])
    for crit in ("C1", "C2", "C3", "C5", "C6", "C9", "C10"):
        assert result["violacoes_por_criterio"][crit] == 0, (crit, result["violacoes"][crit][:3])


def test_c10_chunk_ids_unique_and_stable():
    from src.ontodisco.chunking.__main__ import chunk_source

    for name in ALL:
        ids = [c.chunk_id for c in chunks(name)]
        assert len(ids) == len(set(ids))
        src = _run(name)[0]
        assert [c.chunk_id for c in chunk_source(src)[2]] == ids


# ── amending acts (quoted text) ────────────────────────────────────────────

def test_quoted_article_belongs_to_the_amending_article():
    """REN 1.095 Art. 2º quotes art. 659-A of REN 1.000: one chunk, dispositivo of the amending act."""
    (art,) = by_disp(REN1095, "Art. 2º")
    assert '"Art. 659-A' in art.texto
    assert "REN 1.000/2021, art. 659-A" in art.remissoes and "REN 1.095/2024, art. 659-A" not in art.remissoes
    assert not [c for c in chunks(REN1095) if c.dispositivo == "Art. 659-A"]


def test_quoted_devices_are_enumerated_not_ranged():
    disp = [c.dispositivo for c in chunks(REN1095) if c.dispositivo.startswith("Art. 3º (caput")][0]
    assert disp == "Art. 3º (caput e arts. 13 e 144 da REN 1.000/2021)"


def test_article_label_without_punctuation_before_it():
    """DOU print: '... de 7 de dezembro de 2021 Art. 14. As distribuidoras ...'."""
    labels = [c.dispositivo for c in chunks(REN1095) if c.dispositivo and c.dispositivo.startswith("Art. ")]
    numbers = sorted({int(d.split()[1].rstrip("º").split(",")[0]) for d in labels})
    assert numbers == list(range(1, 16))


def test_quoted_refs_resolve_to_the_amended_act():
    from src.ontodisco.chunking.chunker import remissoes

    meta = _run(REN1000)[0].meta
    texto = ('Art. 673. A Resolução Normativa nº 583, de 22 de outubro de 2013, passa a vigorar com as seguintes '
             'alterações:\n"Art. 4º …\nIII - declaração emitida pelo agente, conforme o § 2º deste artigo." (NR)')
    refs = remissoes(texto, meta, {"doc": "REN 1.000/2021", "artigo": "Art. 673", "path": ["Art. 673"]})
    assert "REN 583/2013, art. 4º" in refs
    assert "REN 583/2013, art. 4º, § 2º" in refs  # "§ 2º deste artigo" inside the quoted art. 4º
    assert "REN 1.000/2021, art. 4º" not in refs and "REN 1.000/2021, art. 673, § 2º" not in refs
    # a quoted fragment that does not name its article stays explicitly unresolved, never dropped
    frag = remissoes('"§ 5º O desconto, de que trata o § 4º deste artigo." (NR)', meta,
                     {"doc": "REN 1.162/2026", "target": "REN 1.000/2021", "path": []})
    assert "não resolvida: § 4º deste artigo" in frag or "não resolvida: deste artigo" in frag


def test_runaway_quote_does_not_swallow_the_next_articles():
    """REN 1.137 Art. 5º opens a quote it never closes; Arts. 6º-8º must still be articles."""
    from src.ontodisco.chunking.__main__ import chunk_source
    from src.ontodisco.chunking.extract import build_source

    page = ("RESOLUÇÃO NORMATIVA ANEEL Nº 9.999, DE 1 DE JANEIRO DE 2025\n"
            "Art. 1º Esta Resolução altera regras.\n"
            "Art. 2º O Anexo VIII da Resolução Normativa nº 956, de 7 de dezembro de 2021, passa a vigorar com a "
            'seguinte redação: "171 … 172. Os indicadores devem ser apurados mensalmente.\n'
            "Seção II Das Regras de Transmissão Art. 3º Aprovar a revisão do Módulo 4.\n"
            'Art. 4º A Resolução Normativa nº 1.000, de 2021, passa a vigorar com a seguinte alteração: '
            '"Art. 371. Texto alterado." (NR)\n'
            "Art. 5º Esta Resolução entra em vigor na data de sua publicação.\n")
    src = build_source(Path("ren_9999_2025.pdf"), [page], [page])
    labels = [c.dispositivo for c in chunk_source(src)[2]]
    for n in ("1º", "3º", "5º"):
        assert f"Art. {n}" in labels, labels
    assert any(d.startswith("Art. 2º") for d in labels) and any(d.startswith("Art. 4º") for d in labels)
    assert "Art. 371" not in labels


# ── pages without text layer ───────────────────────────────────────────────

def test_page_without_text_is_reported_not_chunked():
    src, _, cks = _run(V14)
    assert src.pages_without_text == [11]
    assert 11 not in src.page_numbers
    assert not [c for c in cks if c.pagina_inicio == 11 and c.pagina_fim == 11]


# ── fidelity ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ALL)
def test_fidelity_sequence_identical(name):
    from src.ontodisco.chunking.audit.fidelity import check

    src, parsed, cks = _run(name)
    result = check(parsed, cks)
    assert result["sequencia_identica"], result.get("primeira_diferenca")


# ── schema ─────────────────────────────────────────────────────────────────

def test_schema_rejects_invalid_values_and_round_trips():
    from src.ontodisco.chunking.schema import RegulatoryChunk

    c = by_disp(REN1000, "Art. 42")[0]
    assert RegulatoryChunk.from_dict(c.to_dict()) == c
    bad = c.to_dict() | {"tipo_bloco": "paragrafo"}
    with pytest.raises(ValueError):
        RegulatoryChunk.from_dict(bad)
    assert list(c.to_dict()) == ["chunk_id", "doc_id", "arquivo_fonte", "familia", "tipo_ato", "numero", "ano",
                                 "modulo", "versao", "hierarquia", "dispositivo", "tipo_bloco", "breadcrumb",
                                 "contexto", "texto", "remissoes", "status_vigencia", "pagina_inicio", "pagina_fim",
                                 "n_tokens"]


def test_b4_paragraph_after_citation_ending_in_paragraph_label():
    # p. 171: "… não enquadradas no inciso I do § 1º § 2º Durante a realização …" (no line break):
    # § 2º must open a paragraph of Art. 666, or the old inciso II wording swallows it
    root = _run(REN1000)[1].root
    art = next(n for n in root.children if n.label == "Art. 666")
    assert [n.label for n in art.children if n.kind == "paragrafo"][:2] == ["§ 1º", "§ 2º"]


# ── Fidelity diagnostics (laudo pt_aneel_rag, crítica 5) ──────────────────────

from src.ontodisco.chunking.audit.fidelity import _classify, _reconstruct_indexed
from src.ontodisco.chunking.schema import RegulatoryChunk as _Chunk


def _ck(cid, hier, texto):
    return _Chunk(chunk_id=cid, doc_id="d", arquivo_fonte="d.md", familia="PRODIST", tipo_ato=None,
                  numero=None, ano=None, modulo=None, versao=None, hierarquia=hier, texto=texto)


def test_repeated_heading_under_same_parent_is_classified_harmless():
    """M10: "Entidades relacionadas:" repeats for every BDGD entity with the
    same hierarchy, so reconstruct() cannot re-insert the second one."""
    chunks = [_ck("c1", ["Anexo", "Entidades relacionadas:"], "UCBT; UCMT"),
              _ck("c2", ["Anexo", "Entidades relacionadas:"], "EQSE; UNTRD")]
    got, starts = _reconstruct_indexed(chunks)
    assert got == "Anexo Entidades relacionadas: UCBT; UCMT EQSE; UNTRD"
    assert starts == [(0, "c1"), (5, "c2")]
    headings = {h for c in chunks for h in c.hierarquia}
    assert _classify("delete", ["Entidades", "relacionadas:"], [], headings) == "cabecalho_repetido"
    assert _classify("replace", ["\_\_\_\_"], ["\_\_"], headings) == "preenchimento"
    assert _classify("delete", ["texto", "perdido"], [], headings) == "texto"


def test_lost_body_text_equal_to_a_heading_is_not_harmless():
    """Laudo §6.1: a lost passage that merely equals some heading of the
    document, away from a chunk boundary that repeats it, is real loss."""
    from src.ontodisco.chunking.audit.fidelity import _boundary_headings

    chunks = [_ck("c1", ["Anexo", "Entidades relacionadas:"], "UCBT; UCMT"),
              _ck("c2", ["Anexo", "Entidades relacionadas:"], "EQSE; UNTRD")]
    boundaries = _boundary_headings(chunks)
    # c2 starts at word 5 and repeats "Entidades relacionadas:" without re-inserting it
    assert "Entidades relacionadas:" in boundaries[5]
    assert _classify("delete", ["Entidades", "relacionadas:"], [], boundaries[5]) == "cabecalho_repetido"
    # the same words lost in the middle of c1's text (word 3) are real loss
    assert _classify("delete", ["Entidades", "relacionadas:"], [], boundaries.get(3, set())) == "texto"
    # a heading that WAS re-inserted (a transition) cannot be "repeated"
    assert "Entidades relacionadas:" not in boundaries.get(0, set())
