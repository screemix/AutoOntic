"""D05: provisional derived vigência on Expressions. No model."""

from scripts.export.export_kg_formats import _Graph, revogacoes, vigencia_derivada


def _st(rel, obj, doc="REN_1000_2021-12-07"):
    return {"raw_relation": rel, "raw_object": obj, "source": {"source_essay_id": doc}}


def test_revogacoes_only_whole_acts_and_only_revoga():
    sts = [_st("revoga", "Resolução Normativa ANEEL nº 414"),
           _st("revoga", "Resolução Normativa ANEEL nº 470, de 20 de dezembro de 2011"),
           _st("revoga", "art. 5º da Resolução Normativa nº 901"),      # a device, not the act
           _st("revogado por", "REN ANEEL 1.098"),                      # devices of REN 1.000, not the act
           _st("revoga", "Resolução nº 145"),                           # not identified as a REN
           _st("revoga", "Resolução Normativa ANEEL nº 956", doc="PRODIST_M01_r10_2018-12-28")]
    assert revogacoes(sts) == {414: "REN_1000_2021-12-07", 470: "REN_1000_2021-12-07"}


def test_vigencia_derivada_never_overwrites_status():
    g = _Graph()
    old = g.node("Expression", "prodist/mod_1/rev_9@2016-01-01", statusVigencia="vigente", ultimaExpressao=False)
    new = g.node("Expression", "prodist/mod_1/rev_10@2018-12-28", statusVigencia="vigente", ultimaExpressao=True)
    ren = g.node("Expression", "ren/2010/414@2010-09-09", statusVigencia="vigente", ultimaExpressao=True)
    stats = vigencia_derivada(g, {414: "REN_1000_2021-12-07", 901: "REN_1000_2021-12-07"})
    n = g.nodes
    assert [n[x]["statusVigenciaDerivado"] for x in (old, new, ren)] == ["substituída", "vigente", "revogada"]
    assert all(n[x]["statusVigencia"] == "vigente" and n[x]["vigenciaOrigem"] == "derivada" for x in (old, new, ren))
    assert n[ren]["revogadaPor"] == "REN_1000_2021-12-07"
    assert stats == {"substituída": 1, "vigente": 1, "revogada": 1, "revogacoes_extraidas": 2,
                     "revogadas_fora_do_grafo": 1}
