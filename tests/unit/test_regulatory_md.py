"""Structural chunking of the cleaned Markdown acervo (src/ontodisco/chunking/extract_md.py).

The documents below are excerpts of the acervo ``rag/docs`` .md files (front matter, "#" headings,
"- " bullets, pipe tables and Markdown escapes as the converter wrote them).
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _tokenizer_available() -> bool:
    try:
        from src.ontodisco.chunking.extract import count_tokens

        return count_tokens("teste") > 0
    except Exception:  # model not in the local HF cache
        return False


pytestmark = pytest.mark.skipif(not _tokenizer_available(),
                                reason="needs the facebook/mcontriever tokenizer in the local HF cache")

PRODIST_MD = """---
doc_id: PRODIST_M01_r09_2016-03-31
titulo: PRODIST Módulo 1 – INTRODUÇÃO – Revisão 9
norma: PRODIST
modulo: '1'
revisao: '9'
data: '2016-03-31'
instrumento_aprovacao: Resolução Normativa nº 687/2015
ultima_revisao_no_acervo: false
arquivo_original: prodist/M01_introducao/PRODIST_M01_r09_2016-03-31.md
---
### Agência Nacional de Energia Elétrica - ANEEL

### Procedimentos de Distribuição de Energia Elétrica no Sistema Elétrico Nacional - PRODIST

## MÓDULO 1 - INTRODUÇÃO

## SEÇÃO 1.0 - OBJETIVOS GERAIS

## 2 OBJETIVOS DOS PROCEDIMENTOS DE DISTRIBUIÇÃO

- 2.1 Os Procedimentos de Distribuição são documentos elaborados pela ANEEL, com a participação dos agentes de distribuição, que normatizam e padronizam as atividades técnicas.
- 2.2 Os principais objetivos do PRODIST são:
- a) garantir que os sistemas de distribuição operem com segurança, eficiência, qualidade e confiabilidade;
- b) propiciar o acesso aos sistemas de distribuição, assegurando tratamento não discriminatório entre agentes;
- c) disciplinar os procedimentos técnicos para as atividades relacionadas ao planejamento da expansão.

## 3 APLICABILIDADE

- 3.1 Nesta subseção são definidos o âmbito de aplicação dos Procedimentos de Distribuição.
- 3.2 Âmbito de Aplicação dos Procedimentos de Distribuição.
- 3.2.1 Precede a questão da aplicabilidade do PRODIST, situá-lo no contexto geral do setor elétrico brasileiro.

- 3.2.2 Modelo do setor elétrico.
- 3.2.2.1 O setor elétrico brasileiro tem suas diretrizes básicas definidas no documento Proposta do Modelo Institucional, que estabelece:
- a) a prevalência do conceito de serviço público;
- b) a modicidade tarifária.
- 3.3 Os agentes estão sujeitos ao disposto no item 2.1, observado o prazo de 30 dias.

| Ministério de Minas e Energia - MME | O MME encarrega-se da formulação da política energética. |
|-------------------------------------|----------------------------------------------------------|
| Conselho Nacional de Política Energética - CNPE | Órgão de assessoramento do Presidente da República. |
"""

PRORET_MD = """---
doc_id: PRORET_S2.1_v2.1_2016-03-16
norma: PRORET
modulo: '2'
submodulo: '2.1'
revisao: '2.1'
data: '2016-03-16'
instrumento_aprovacao: Resolução Normativa nº 686/2015, de 23/11/2015
arquivo_original: proret/M02/PRORET_S2.1_v2.1_2016-03-16.md
---
## AGÊNCIA NACIONAL DE ENERGIA ELÉTRICA

### Submódulo 2.1

## PROCEDIMENTOS GERAIS

## 1 OBJETIVO

1. Estabelecer os procedimentos gerais para cálculo da Receita Requerida nas Revisões Tarifárias Periódicas.

## 3 PROCEDIMENTOS GERAIS

2. O reposicionamento das tarifas na Revisão Tarifária compreende duas etapas.
3. O Período de Referência é definido como o período de 12 (doze) meses imediatamente anterior ao mês da revisão.

### 3.1 COMPOSIÇÃO DA RECEITA

4. A Receita Requerida é composta pela soma da Parcela A e da Parcela B.

$$R R = V P A + V P B \\quad ( 1 )$$

onde:

RR: Receita Requerida;

5. A Parcela A é composta pelos custos não gerenciáveis \\(encargos setoriais\\), conforme o Submódulo 2.6.
"""

REN_MD = """---
doc_id: REN_1095_2024-06-18
titulo: REN ANEEL nº 1.095/2024
norma: REN
numero: '1.095'
data: '2024-06-18'
arquivo_original: ren/REN_1095_2024-06-18.md
---
AGÊNCIA NACIONAL DE ENERGIA ELÉTRICA – ANEEL

RESOLUÇÃO NORMATIVA ANEEL Nº 1.095, DE 18 DE JUNHO DE 2024

Estabelece a padronização do número de identificação da unidade consumidora.

O DIRETOR-GERAL DA AGÊNCIA NACIONAL DE ENERGIA ELÉTRICA – ANEEL, no uso de suas atribuições regimentais, resolve:

Art. 1º Estabelece a padronização do número de identificação da unidade consumidora e das demais instalações.

### Seção I – Da padronização nacional do número de identificação

Art. 2º A Resolução Normativa nº 1.000, de 7 de dezembro de 2021, passa a vigorar com as seguintes alterações:

“Art. 659-A Para codificação do número de identificação da unidade consumidora, a distribuidora deve observar o seguinte formato:

§ 1º O número de identificação não deve ser alterado, com exceção das seguintes situações:

I - alteração do grupo de tensão, de A para B ou de B para A; e

II - alteração do subgrupo de tensão de conexão no Grupo A.

§ 2º O número de identificação não deve ser reaproveitado.”

Art. 3º O art. 13 da Resolução Normativa nº 1.000, de 2021, fica revogado.

§ 1º A distribuidora deve observar o seguinte:

I - informar o consumidor; e

II - manter o registro por 5 anos.

§ 2º [dispositivo revogado] (Revogado pela REN ANEEL 1.137, de 21.10.2025)

Art. 4º Esta Resolução entra em vigor na data de sua publicação.
"""


def _run(name: str, text: str):
    from src.ontodisco.chunking.__main__ import chunk_source
    from src.ontodisco.chunking.extract_md import build_md_source

    return chunk_source(build_md_source(Path(name), text))


def _disp(chunks, dispositivo):
    found = [c for c in chunks if c.dispositivo == dispositivo]
    assert found, f"{dispositivo!r} not in {[c.dispositivo for c in chunks]}"
    return found[0]


# ─────────────── loader ───────────────

def test_flow_drops_markup_and_keeps_heading_spans():
    from src.ontodisco.chunking.extract_md import build_md_source

    src = build_md_source(Path("x.md"), PRORET_MD)
    assert "## " not in src.flow and "\\(" not in src.flow and "$$" not in src.flow
    assert "custos não gerenciáveis (encargos setoriais)" in src.flow
    heads = [src.flow[a:b] for a, b, _ in src.md_headings]
    assert "3.1 COMPOSIÇÃO DA RECEITA" in heads and "1 OBJETIVO" in heads
    assert src.page_at(10) is None


def test_metadata_from_front_matter():
    from src.ontodisco.chunking.extract_md import build_md_source

    prodist = build_md_source(Path("x.md"), PRODIST_MD).meta
    assert (prodist.familia, prodist.modulo, prodist.versao) == ("PRODIST", "1", "9")
    assert (prodist.tipo_ato, prodist.numero, prodist.ano) == ("Resolução Normativa", "687", 2015)
    assert prodist.doc_id == "PRODIST_M01_r09_2016-03-31"
    assert "pagina_inicio" in prodist.nulos
    proret = build_md_source(Path("x.md"), PRORET_MD).meta
    assert (proret.familia, proret.modulo, proret.versao, proret.numero) == ("PRORET", "2.1", "2.1", "686")
    ren = build_md_source(Path("x.md"), REN_MD).meta
    assert (ren.familia, ren.numero, ren.ano) == ("REN", "1.095", 2024)


# ─────────────── PRODIST 2009-2020 ───────────────

def test_prodist_items_nest_under_numbered_headings():
    _, _, chunks = _run("p.md", PRODIST_MD)
    c = _disp(chunks, "item 2.2")
    assert c.breadcrumb.startswith("PRODIST Módulo 1 (rev. 9) > Seção 1.0 > 2 OBJETIVOS DOS PROCEDIMENTOS")
    assert "a) garantir" in c.texto and "c) disciplinar" in c.texto   # alíneas stay with their enunciado
    # item 3.2 fits the budget with all its sub-items (3.2.1, 3.2.2, 3.2.2.1 and alíneas): one chunk
    deep = [x for x in chunks if "3.2.2.1 O setor elétrico" in x.texto]
    assert len(deep) == 1 and deep[0].dispositivo == "item 3.2", [x.dispositivo for x in chunks]
    assert "b) a modicidade tarifária" in deep[0].texto
    assert all(x.pagina_inicio is None for x in chunks)


def test_prodist_cover_lines_are_not_lost():
    from src.ontodisco.chunking.audit.fidelity import check

    _, parsed, chunks = _run("p.md", PRODIST_MD)
    result = check(parsed, chunks)
    assert result["sequencia_identica"], result["diff"]
    assert any("Agência Nacional de Energia Elétrica" in x.texto for x in chunks)


def test_md_pipe_table_becomes_table_chunk():
    _, parsed, chunks = _run("p.md", PRODIST_MD)
    assert len(parsed.tables) == 1 and parsed.tables[0].mode == "markdown"
    table = [x for x in chunks if x.tipo_bloco == "tabela"]
    assert len(table) == 1
    assert "| Ministério de Minas e Energia - MME |" in table[0].texto
    assert "  " not in table[0].texto            # converter padding collapsed


def test_prodist_item_references_resolve_to_module():
    _, _, chunks = _run("p.md", PRODIST_MD)
    c = _disp(chunks, "item 3.3")
    assert "PRODIST Módulo 1, item 2.1" in c.remissoes


# ─────────────── PRORET ───────────────

def test_proret_paragraphs_are_numbered_through_headings():
    _, parsed, chunks = _run("r.md", PRORET_MD)
    c = _disp(chunks, "item 4")
    assert c.familia == "PRORET"
    assert c.breadcrumb == "PRORET Submódulo 2.1 (v2.1) > 3 PROCEDIMENTOS GERAIS > 3.1 COMPOSIÇÃO DA RECEITA > item 4"
    assert "R R = V P A + V P B" in c.texto and "RR: Receita Requerida" in c.texto   # formula and legend stay
    assert c.citacao().startswith("PRORET Submódulo 2.1 (rev. 2.1)")
    assert _disp(chunks, "item 5")


def test_proret_fidelity():
    from src.ontodisco.chunking.audit.fidelity import check

    _, parsed, chunks = _run("r.md", PRORET_MD)
    result = check(parsed, chunks)
    assert result["sequencia_identica"], result["diff"]


# ─────────────── REN ───────────────

def test_ren_md_quoted_text_and_revoked_device():
    _, parsed, chunks = _run("ren.md", REN_MD)
    assert all(c.status_vigencia != "redacao_alterada" for c in chunks)   # .md has no superseded wording
    quoted = [c for c in chunks if "659-A" in c.texto]
    assert quoted and all(c.dispositivo.startswith("Art. 2º") for c in quoted)
    revoked = [c for c in chunks if c.status_vigencia == "revogado"]
    assert revoked and revoked[0].dispositivo == "Art. 3º, § 2º"
    assert any(c.breadcrumb.startswith("REN 1.095/2024 > Seção I > Art. 2º") for c in chunks)


def test_context_is_capped_for_huge_enunciados():
    from src.ontodisco.chunking.chunker import CTX_MAX_TOKENS
    from src.ontodisco.chunking.extract import count_tokens

    caput = "Art. 5º A distribuidora deve observar " + "o disposto no regulamento, em especial as regras " * 60 + ":"
    incisos = "\n\n".join(f"{r} - obrigação número {i} da distribuidora perante o consumidor;"
                          for i, r in enumerate(["I", "II", "III", "IV"], 1))
    text = REN_MD.replace("Art. 4º Esta Resolução", caput + "\n\n" + incisos + "\n\nArt. 6º Esta Resolução")
    _, _, chunks = _run("ren.md", text)
    parts = [c for c in chunks if (c.dispositivo or "").startswith("Art. 5º")]
    assert parts
    assert all(c.n_tokens <= 512 for c in parts)
    assert all(count_tokens(c.contexto) <= CTX_MAX_TOKENS + 5 for c in parts)


# ─────────────── BDGD annexes (laudo pt_aneel_rag, §6 item 3, achado lateral) ───────────────

BDGD_MD = """---
doc_id: PRODIST_M10_r00_2016-07-18
norma: PRODIST
modulo: '10'
revisao: '0'
data: '2016-07-18'
instrumento_aprovacao: Resolução Normativa nº 724/2016
arquivo_original: prodist/M10/PRODIST_M10_r00_2016-07-18.md
---
## SEÇÃO 10.1 - BASE DE DADOS GEOGRÁFICA DA DISTRIBUIDORA

## 1 OBJETIVO

- 1.1 Estabelecer a estrutura da base de dados geográfica da distribuidora.

## ANEXO I - ESTRUTURA DA BASE DE DADOS GEOGRÁFICA DA DISTRIBUIDORA - BDGD

### Entidades Geográficas

As entidades geográficas representam o conjunto de informações que terão representação geográfica no SIG-R.

Subestação

Designação da Entidade: Subestação Designação da Modelagem: SUB Tipo: Polígono

Entidades relacionadas:

UCBT; UCMT; UCAT

### Ponto Notável

Designação da Entidade: Ponto Notável

### Entidades relacionadas:

SSDBT; SSDMT

### Unidade Transformadora de Distribuição

Designação da Entidade: Unidade Transformadora de Distribuição

### Entidades relacionadas:

UCBT; RAMLIG

### Indicadores Gerenciais

Os indicadores gerenciais consolidam informações por conjunto elétrico.

## ANEXO II - DICIONÁRIO DE DADOS ANEEL DO SIG-R - DDA

### Tipo da Referência da Área de Localização (TARE)

### Entidades relacionadas:

UCBT; UCMT; PIP

### Tipo de Grupo de Tensão (TGRUTEN)

### Entidades relacionadas:

UGBT; UGMT

### Tipo de Grupo Tarifário (TGRUTAR)

O grupo tarifário classifica as unidades consumidoras por nível de tensão.

### Tipo de Estrutura (TESTR)

A estrutura identifica o suporte físico da rede de distribuição.
"""


def test_bdgd_entity_name_enters_hierarquia():
    from src.ontodisco.chunking.audit.fidelity import check

    _, parsed, chunks = _run("m10.md", BDGD_MD)
    related = {tuple(c.hierarquia) for c in chunks if "UCBT; RAMLIG" in c.texto or "SSDBT; SSDMT" in c.texto
               or "UCBT; UCMT; PIP" in c.texto or "UGBT; UGMT" in c.texto}
    assert len(related) == 4, related   # one breadcrumb per entity, not one shared "Entidades relacionadas:"
    assert any(h[-2:] == ("Ponto Notável", "Entidades relacionadas:") for h in related)
    assert any(h[-2:] == ("Tipo de Grupo de Tensão (TGRUTEN)", "Entidades relacionadas:") for h in related)
    ponto = next(h for h in related if "Ponto Notável" in h)
    assert "Entidades Geográficas" in ponto
    # the plain-line entity name "Subestação" becomes a heading too
    sub = next(c for c in chunks if "UCBT; UCMT; UCAT" in c.texto)
    assert "Subestação" in sub.hierarquia
    # entries without "Entidades relacionadas:" are siblings, not children of the previous entry
    by_text = {c.texto: tuple(c.hierarquia) for c in chunks}
    tgrutar = next(h for t, h in by_text.items() if "grupo tarifário classifica" in t)
    testr = next(h for t, h in by_text.items() if "estrutura identifica" in t)
    indicadores = next(h for t, h in by_text.items() if "indicadores gerenciais consolidam" in t)
    assert tgrutar[-1] == "Tipo de Grupo Tarifário (TGRUTAR)" and "Tipo de Grupo de Tensão (TGRUTEN)" not in tgrutar
    assert testr[-1] == "Tipo de Estrutura (TESTR)" and "Tipo de Grupo Tarifário (TGRUTAR)" not in testr
    assert indicadores[-1] == "Indicadores Gerenciais" and "Unidade Transformadora de Distribuição" not in indicadores
    assert check(parsed, chunks)["sequencia_identica"]


def test_cli_writes_audit_reports_to_audit_dir_with_stem_prefix(tmp_path):
    """The 4 audit reports go to --audit-dir, prefixed with the --output stem, never beside the chunks."""
    from src.ontodisco.chunking.__main__ import main

    source = tmp_path / "PRODIST_M01_r09_2016-03-31.md"
    source.write_text(PRODIST_MD, encoding="utf-8")
    out = tmp_path / "interim/pilot/chunks.jsonl"
    audit = tmp_path / "audit/pilot"
    assert main(["--input", str(source), "--output", str(out), "--audit-dir", str(audit)]) == 0
    assert out.read_text(encoding="utf-8").strip()
    assert sorted(p.name for p in audit.iterdir()) == [
        "chunks.campos_nulos.json", "chunks.fidelidade.json", "chunks.paginas_sem_ocr.json", "chunks.tabelas.json"]
    assert sorted(p.name for p in out.parent.iterdir()) == ["chunks.jsonl"]
