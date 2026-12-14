"""Tests for src/ontodisco/chunking/audit/triplas.py (triple -> RAG chunk impact audit).

Synthetic documents built from the device shapes of the ANEEL fixtures (revoked article,
superseded + current wording, quoted article of another act), so they need no PDFs.
"""

from __future__ import annotations

from src.ontodisco.chunking.audit.triplas import Analysis, _cite, quoted_target
from src.ontodisco.normative.dispositivos import Entity, Text, present

DOC = "ren_1000_2021_consolidada"


def _chunk(i, texto, disp, status="vigente", pag=1, hier=("Título I",), doc=DOC):
    return {"chunk_id": f"{doc}#{i}", "doc_id": doc, "texto": texto, "dispositivo": disp,
            "status_vigencia": status, "hierarquia": list(hier), "breadcrumb": f"REN 1000/2021 > {disp}",
            "pagina_inicio": pag, "pagina_fim": pag, "tipo_bloco": "artigo", "tipo_ato": "REN", "familia": "REN",
            "numero": "1000", "ano": 2021, "modulo": None, "versao": None, "remissoes": []}


TEXTS = [
    ("Art. 160. A distribuidora deve entregar a fatura ao consumidor com antecedência mínima.", "Art. 160", "vigente", 51),
    ("Art. 666. O medidor da unidade consumidora deve ser aferido pela distribuidora anualmente.", "Art. 666",
     "redacao_alterada", 171),
    ("Art. 666. O medidor da unidade consumidora deve ser substituído pela distribuidora a cada ciclo.", "Art. 666",
     "vigente", 171),
    ("Art. 667. A permissionária deve publicar o relatório de reclamações em sua página. (Revogado)", "Art. 667",
     "revogado", 171),
    ("Art. 668. A permissionária deve publicar o relatório de reclamações em seu sítio eletrônico.", "Art. 668",
     "vigente", 172),
    ("Art. 670. As cooperativas devem observar os prazos do art. 60 desta Resolução para ligação.", "Art. 670",
     "vigente", 172),
]


def _build(extra_chunks=()):
    rows = [_chunk(i, t, d, s, p) for i, (t, d, s, p) in enumerate(TEXTS)] + list(extra_chunks)
    content = "\n\n".join(c["texto"] for c in rows if c["doc_id"] == DOC)
    docs = [{"id": DOC, "content": content}]
    extra_docs = {c["doc_id"] for c in extra_chunks if c["doc_id"] != DOC}
    for d in sorted(extra_docs):
        docs.append({"id": d, "content": "\n\n".join(c["texto"] for c in extra_chunks if c["doc_id"] == d)})
    return docs, rows


def _triple(docs, s, r, o, find, ctx_from=None, doc=DOC):
    content = next(d["content"] for d in docs if d["id"] == doc)
    a = content.index(find)
    start = a if ctx_from is None else content.index(ctx_from)
    return {"subject": s, "relation": r, "object": o, "source_essay_id": doc,
            "source_char_start": a, "source_char_end": len(content), "source_context_start": min(start, a)}


def _classify(t, docs, rows):
    return Analysis([t], docs, rows).classify(t, "tokens")


def test_current_article_is_localized_vigente_with_page():
    docs, rows = _build()
    t = _triple(docs, "distribuidora", "deve entregar", "fatura", "Art. 160")
    r = _classify(t, docs, rows)
    assert r["categoria"] == "localizada_unica" and r["status"] == "vigente"
    cite = _cite(t, r)
    assert cite["dispositivo"] == "Art. 160" and cite["pagina_inicio"] == 51


def test_revoked_article_is_nao_vigente_revogado():
    docs, rows = _build()
    t = _triple(docs, "permissionária", "publica", "página", "Art. 667")
    r = _classify(t, docs, rows)
    assert r["categoria"] == "localizada_unica"
    assert r["status"] == "revogado" and r["subcategoria"] == "revogado"
    assert r["suporte"] == "obsoleto"


def test_superseded_wording_without_the_pair_is_alterado():
    docs, rows = _build()
    t = _triple(docs, "medidor", "aferido por", "distribuidora", "Art. 666. O medidor da unidade consumidora deve ser aferido")
    r = _classify(t, docs, rows)
    # "medidor"+"distribuidora" is in both wordings: current one wins
    assert r["status"] == "vigente" and r.get("tambem_na_redacao_anterior")
    t2 = _triple(docs, "medidor", "aferido", "anualmente", "Art. 666. O medidor da unidade consumidora deve ser aferido")
    r2 = _classify(t2, docs, rows)
    assert r2["status"] == "redacao_alterada" and r2["subcategoria"] == "alterado"


def test_quoted_article_is_attributed_to_the_amended_act():
    assert quoted_target("Art. 5º (texto citado da REN 1.000/2021)") is not None
    q = _chunk(0, 'Art. 659-A. A distribuidora deve disponibilizar o painel de geração distribuída.',
               "Art. 5º (texto citado da REN 1.000/2021)", doc="ren_1095_2024")
    docs, rows = _build([q])
    t = _triple(docs, "distribuidora", "disponibiliza", "painel de geração distribuída", "Art. 659-A",
                doc="ren_1095_2024")
    r = Analysis([t], docs, rows).classify(t, "tokens")
    assert r["atribuicao"] == "citado" and "1.000/2021" in r["ato_da_norma"]


def test_word_boundary_art_6_does_not_match_art_60():
    assert not present(Entity("art. 6"), Text("observar os prazos do art. 60 desta Resolução"), "tokens")
    assert present(Entity("art. 60"), Text("observar os prazos do art. 60 desta Resolução"), "tokens") == 2


def test_level2_matches_plural_with_all_content_tokens():
    text = Text("nas unidades consumidoras atendidas")
    assert present(Entity("unidade consumidora"), text, "tokens") == 1
    assert present(Entity("unidade consumidora"), text, "exato") == 0
    # known limit: a 4-letter word's plural changes its 5-letter prefix ("área" vs "áreas")
    assert present(Entity("área protegida"), Text("ocuparem áreas protegidas"), "tokens") == 0


def test_pair_in_chunks_of_different_status_is_ambigua_without_citation():
    docs, rows = _build()
    t = _triple(docs, "permissionária", "publica", "relatório de reclamações", "Art. 667")
    r = _classify(t, docs, rows)
    assert r["categoria"] == "ambigua"
    cite = _cite(t, r)
    assert cite["chunk_id"] is None and len(cite["candidatos"]) == 2


def test_pair_only_in_left_context_is_apenas_contexto():
    docs, rows = _build()
    t = _triple(docs, "fatura", "entregue ao", "consumidor", "Art. 666. O medidor da unidade consumidora deve ser aferido",
                ctx_from="Art. 160")
    assert _classify(t, docs, rows)["categoria"] == "apenas_contexto"


def test_missing_entity_gives_null_citation_with_reason():
    docs, rows = _build()
    t = _triple(docs, "subestação compartilhada", "operada por", "central geradora", "Art. 160")
    r = _classify(t, docs, rows)
    assert r["categoria"] == "nao_localizada"
    cite = _cite(t, r)
    assert cite["chunk_id"] is None and cite["motivo"]
