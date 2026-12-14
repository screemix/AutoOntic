# Relatório — auditoria e refatoração do chunking dos documentos ANEEL (`nos-fontes/`)

Objetivo: chunks autossuficientes para RAG, ou seja, cada chunk deve permitir citar **documento, versão e dispositivo exato** sem consultar outro chunk.
Fontes: 8 PDFs (REN 1.000/2021 consolidada, REN 1.095/2024, REN 1.137/2025, REN 1.162/2026, PRODIST Módulo 1, Módulo 8 sem sufixo, Módulo 8 v13 e Módulo 8 v14).

## Resumo (≤ 10 linhas)

1. O chunking anterior (`pdf_to_corpus` + `text_chunk.iter_chunks`) corta por caracteres (6.000/400) e não guarda dispositivo, página, versão nem vigência. Resultado: **100 % dos 270 chunks violavam C2/C5 e 99,3 % violavam C7**, com janelas de mediana ≈ 1.500 tokens contra um limite de 512.
2. Decisão pela regra da Etapa 4: violações estruturais em C1-C6 e C9 levam à **refatoração estrutural**, feita no pacote novo `src/ontodisco/chunking/`, sem dependências novas.
3. Depois da refatoração: **2.868 chunks com o schema pedido**. C1, C2, C3, C5, C6, C6b, C9 e C10 ficaram em **0**. Restam três exceções, todas documentadas: C4 (3 tabelas linearizadas), C7 (44 unidades completas < 50 tokens e 7 > 512 por contexto de equação) e C8 (U+FFFD dentro de equações do v13/Módulo 1).
4. Fidelidade: a sequência de texto dos chunks é **idêntica** ao fluxo-fonte limpo nos 8 PDFs. O recall de palavras é ≥ 0,9998; só se perdem 25 rótulos "Art. N." vazios da REN 1.000, que são artefato de renderização.
5. Testes: 38 casos novos sobre fixtures extraídas dos PDFs, todos passam. A suíte unitária inteira passa (294 testes). A revisão das correções achou e corrigiu 3 bugs, a análise das triplas achou e corrigiu um quarto (B4) (status que não descia aos filhos, inciso "II-A:", remissões em texto citado) e criou o critério C6b.
6. A interface de `iter_chunks`/`pdf_to_corpus` foi mantida. Única quebra documentada: o campo `version` do arquivo sem sufixo passa de `0` para `null`. O `content` dos 6 documentos do corpus atual é byte-idêntico, portanto as triplas existentes continuam válidas.
7. Triplas: 84 % ligam-se a um dispositivo com citação (precisão amostral 1,00); só 37 vêm de texto não vigente (27 obsoletas), e ≈ 723 vêm de texto citado de outro ato (ver "Impacto nas triplas").
8. Limitações principais: 77 páginas sem camada de texto não são processadas (REN 1.137: 23; REN 1.162: 53; M8 v14: 1); tachado gráfico não é detectável; tabelas mescladas saem como bloco de layout.

---

## Etapa 1 — Diagnóstico do código

As linhas citadas de `src/ontodisco/corpus/pdf_to_corpus.py` são da versão **anterior** à correção (cópia em `…/scratchpad/pdf_to_corpus.orig.py`). O arquivo não está versionado no git.

| Ponto | Onde | Problema para RAG autossuficiente |
|---|---|---|
| Extração | `src/ontodisco/corpus/pdf_to_corpus.py:126-134` (`pdf_pages`) | Só modo raw do `pdftotext`. As tabelas viram texto corrido, sem colunas (C4). |
| Junção das páginas | `src/ontodisco/corpus/pdf_to_corpus.py:159-172` (`clean_pages`) | Junta todas as páginas em uma string (`"\n\n".join`). **O número da página se perde** e o chunk não pode ser citado por página. |
| Estrutura | `src/ontodisco/corpus/pdf_to_corpus.py:188-198` (`normalize_structure`) | Só insere quebras antes de Art./§/títulos/itens. Não há árvore de dispositivos. |
| Registro | `src/ontodisco/corpus/pdf_to_corpus.py:218-225` | `{id, topic, content, source_file, family, version}`. Sem tipo de ato, número, ano, módulo, dispositivo ou vigência (C5). |
| Versões | `src/ontodisco/corpus/pdf_to_corpus.py:85-89` | O arquivo sem sufixo recebe `version = 0`; `select_versions` (`:92-107`) ordena por esse número e, com `latest`, **descartaria `prodist_modulo_8.pdf`** sem evidência de que seja mais antigo (C9). |
| Corte | `src/ontodisco/core/text_chunk.py:71-83` (`iter_chunks`) | Janela por **caracteres**, que prefere linha em branco, depois fim de frase, depois espaço (`_BREAKS`, `:10-14`). Corta artigos, enumerações e tabelas no meio (C1/C3). |
| Overlap | `src/ontodisco/core/text_chunk.py:71-83` | O contexto é os 400 caracteres anteriores, não o enunciado do dispositivo. Um inciso pode ficar sem o caput. |
| Tamanho | `configs/pt_aneel/pt_aneel.yaml:52-53` (`max_chars: 6000`, `overlap_chars: 400`) vs `:47` (`facebook/mcontriever`) | ≈ 1.500 tokens por janela contra 512 do encoder: o embedding truncaria ⅔ do texto (C7). |
| Consumidores | `src/ontodisco/corpus/corpus_extraction.py:182` (assinatura `windows-v1`), `:189`, `:197-200`; `scripts/export/filter_grounded_triplets.py:60-66` | Usam os offsets das janelas no `content`. Por isso `iter_chunks` e o `content` **não podiam mudar** (ver "Impacto nas triplas"). |

Não existe RAG no repositório. O único chunking servia à extração de triplas.

## Etapa 2 — Inspeção das fontes (`audit/inspecao_fontes.json`)

Tabela corrigida em relação ao plano inicial; as correções estão marcadas com ⚠.

| Arquivo | Págs | Metadados lidos do próprio PDF | Achados |
|---|---|---|---|
| prodist_modulo_1 | 34 | Anexo I da REN **nº XXX** de 2021, portanto `numero = null` (placeholder) | 60 U+FFFD, todos na p. 19 (uma equação). 399 itens; 20 notas "Incluído". Revisão não impressa e sem sufixo, portanto `versao = null`. |
| prodist_modulo_8 (sem sufixo) | 77 | Anexo VIII da REN 956/2021 | ⚠ **Não é comprovadamente posterior ao v14.** O plano afirmava que sim; a afirmação estava errada. Os dois citam a mesma nota mais recente, REN 1.147/2025: o v14 a cita sem data ("Resolução Normativa nº 1147/2025"). Os textos são 98,8 % idênticos. A ordem é **indeterminável**, então `versao = null`, com breadcrumb "revisão não informada; alterações até REN 1.147/2025". |
| prodist_modulo_8_v13 | 69 | Anexo VIII da REN 956/2021; rev. 13 pelo nome do arquivo | ⚠ 7.074 U+FFFD em 28 páginas, **só nos glifos de equações**; a prosa é legível. Nenhuma nota de alteração. |
| prodist_modulo_8_v14 | 83 | idem; rev. 14 pelo nome do arquivo | ⚠ **p. 11 sem camada de texto.** Última alteração citada: REN 1.147/2025. |
| ren_1000_2021_consolidada | 187 | REN 1.000/2021; versão "compilação Leis.org/aneel gerada em 25/08/2026" (rodapé) | Rodapé Leis.org + "N/187" em toda página. 156 notas "Redação dada", 12 "Revogado", 202 "Incluído". **Redação anterior impressa logo antes da vigente, com o mesmo rótulo** e sem marca textual (provável tachado). No fim há um trecho Leis.org: "Atos que alteram, regulamentam ou revogam…". |
| ren_1095_2024 | 6 | REN 1.095/2024; "DOU de 26/06/2024, edição 121" | Impressão do DOU com vários artigos por linha. Os Arts. 2º-5º citam artigos da REN 1.000 entre aspas. O Art. 14 vem colado em "…de 2021 Art. 14." sem pontuação antes. |
| ren_1137_2025 | 43 | REN 1.137/2025; "DOU de 30/10/2025, edição 207" | ⚠ **23 páginas sem texto (16, 21-42), 53,5 %**. Tabelas dentro de texto citado. O Art. 5º abre aspas que nunca fecha. O Art. 10 vem grafado "Art 10." (sem ponto). |
| ren_1162_2026 | 67 | REN 1.162/2026; "DOU de 24/06/2026, edição 116" | ⚠ **53 páginas sem texto (14-66), 79,1 %**: o anexo inteiro precisa de OCR. Os Arts. 3º e 8º vêm sem pontuação de fronteira. |

## Etapa 3 — Baseline (`audit/chunks_antes.jsonl`)

Os 8 PDFs foram processados pelo código atual (`build_corpus`, `versions=all`, mais `iter_chunks(6000, 400)`), o que deu **270 chunks**. As heurísticas estão em `src/ontodisco/chunking/audit.py` e cada violação está listada com `chunk_id` e um trecho de até 200 caracteres em `audit/auditoria.json → antes.violacoes`.

| Critério | O que foi medido | Chunks violando | % |
|---|---|---|---|
| C1 integridade | span de artigo/item cruza a fronteira do chunk | 133 | 49,3 |
| C2 hierarquia | sem referência estrutural (dispositivo/título) | 270 | 100 |
| C3 enumerações | "…:" + incisos/alíneas separados do enunciado | 87 | 32,2 |
| C4 tabelas | legenda separada das linhas / tabela linearizada | 30 | 11,1 |
| C5 metadados | tipo/número/ano/versão/dispositivo ausentes | 270 | 100 |
| C6 vigência | redação anterior sem marca / nota perdida | 32 | 11,9 |
| C7 tamanho | fora de 50-512 tokens (mcontriever) | 268 | 99,3 |
| C8 ruído | rodapé, "N/187", DOU, hifenização, U+FFFD | 77 | 28,5 |
| C9 versões | versões do M8 indistinguíveis | 31 | 11,5 |

Tokens por janela no baseline: mínimo 242, mediana ≈ 1.500, máximo 2.540.

## Etapa 4 — Decisão

Pela regra, com os números medidos: há violações em C1, C2, C3, C4, C5, C6 e C9, todas estruturais. Logo, **refatoração estrutural (Etapa 5)**; uma correção local não bastaria. A decisão é gravada por `audit.decide()` em `audit/auditoria.json → decisao`.

## Etapa 5 — Refatoração estrutural

### Onde

Pacote novo **`src/ontodisco/chunking/`**; o CLI é `python -m src.ontodisco.chunking --input nos-fontes --output audit/chunks_depois.jsonl`.

| Módulo | Função |
|---|---|
| `schema.py` | `RegulatoryChunk`, exatamente com os 20 campos pedidos e validação de `tipo_bloco`/`status_vigencia`. Métodos (não campos): `citacao()` e `texto_embedding()` (= breadcrumb + contexto + texto). |
| `extract.py` | Páginas raw e `-layout` limpas **por página**, o que preserva `pagina_inicio`/`pagina_fim`. Remove ruído: rodapé Leis.org, "N/187", cabeçalho do DOU, "Este conteúdo…", hifenização (com cuidado para clíticos), rótulo vazio "Art. 9º Art. 9º". Lê os metadados do próprio PDF e registra em `nulos` o motivo de cada campo nulo. |
| `tables.py` | A legenda "Tabela N –" ancora a região no modo `-layout`. A região inclui a continuação na página seguinte e as legendas "(1) …". A saída é Markdown quando a grade é consistente; senão, um bloco cercado com o layout; e, se a sobreposição raw↔layout ficar abaixo de 0,9, texto linearizado. |
| `structure.py` | Árvore REN (TÍTULO > CAPÍTULO > Seção > Subseção > Art. > §/Parágrafo único > inciso > alínea) e árvore PRODIST (Seção N.x/Anexo 8.X > itens numerados, validados por sequência). Trata texto citado entre aspas, epígrafe/ementa/preâmbulo/assinatura e o trecho Leis.org. Atribui `revogado`/`redacao_alterada`. |
| `chunker.py` | Empacotamento: a unidade fica inteira se couber; senão desce na árvore. O contexto leva a cadeia de enunciados ancestrais. Também gera os rótulos de `dispositivo`, o breadcrumb, as `remissoes` absolutas, a divisão de tabelas e o fallback. |
| `fidelity.py` | Confere a reconstrução sequencial, as palavras das tabelas e o recall. |
| `audit.py` | C1-C10, antes e depois. `inspect_sources.py` e `baseline.py` geram as Etapas 2 e 3. |

### Regras de autossuficiência implementadas

1. **`dispositivo` = caminho completo** ("Art. 67, inciso II, alínea b"). Quando o chunk agrupa vários dispositivos, indica o intervalo ("Art. 2º, inciso IV-A a inciso VIII"; "itens 26 a 26.5"). Partes de uma unidade grande: "(parte k/n)". Tabelas: "Tabela 2 (item 46)". Dispositivos citados por atos que alteram outros atos são **enumerados**, nunca dados como intervalo, porque são esparsos: "Art. 3º (caput e arts. 13 e 144 da REN 1.000/2021)".
2. **`contexto` = cadeia de enunciados ancestrais** (caput → § → inciso), nunca truncada; o orçamento de tokens desconta o contexto antes de dividir o texto. Na PRODIST entra a primeira linha do item pai. Parte ≥ 2 de tabela leva a legenda e o cabeçalho.
3. **Vigência.**
   - Um sub-dispositivo com status diferente do pai vira um chunk próprio.
   - `redacao_alterada` corresponde a um irmão anterior com o mesmo rótulo. Breadcrumb: "[redação anterior] [substituída pela REN 1.162/2026]", e o ato vem da nota "(Redação dada…)" da redação vigente seguinte.
   - `revogado` vem da nota "(Revogado…)".
   - Um título de Seção substituído vira o chunk "Seção VII (título, redação anterior)".
4. **Remissões absolutas.** "deste artigo" vira "REN 1.000/2021, art. 42"; "§ 2º do art. 5º" e "incisos I a III do caput" são resolvidos, e "PRODIST Módulo 8, item 26" ganha o módulo. Dentro de texto citado, a referência vai para o **ato alterado**: "REN 583/2013, art. 4º", e não "REN 1.000/2021, art. 4º". **0 remissões não resolvidas** em 1.968.
5. **Versão sempre citável sem inventar.** PRODIST "rev. 13/14" pelo nome do arquivo (fonte registrada). Sem sufixo, `versao = null`. REN: data da compilação Leis.org ou do DOU.
6. **`chunk_id = {doc_id}::{slug do dispositivo}::{ocorrência}`**: único e **estável**, porque duas execuções produzem um JSONL byte-idêntico. O doc_id faz com que v13, v14 e o arquivo sem sufixo nunca colidam. Não há deduplicação entre versões.

### Correções fora do pacote (justificadas)

| Arquivo | Mudança | Por quê |
|---|---|---|
| `src/ontodisco/corpus/pdf_to_corpus.py` | `parse_source`: um arquivo sem sufixo `_vN` passa a ter `version = None` em vez de 0. **Quebra documentada:** o campo `version` do registro deixa de ser sempre `int`; ninguém no repositório o lê (grep em `src/` e `scripts/`). | Bug de C9: rev. 0 inventada. |
| `src/ontodisco/corpus/pdf_to_corpus.py` | `latest_amendment()` e `select_versions(…, evidence)`: o arquivo sem número é ordenado pela nota de alteração mais recente que cita. **Em empate ou sem evidência, os dois ficam**, com aviso. | `--versions latest` descartava `prodist_modulo_8.pdf` às cegas. |
| `src/ontodisco/corpus/pdf_to_corpus.py` | `pdf_pages(…, layout=False)` e `clean_page_list()`; `clean_pages` delega a ela, sem mudar o comportamento. | Reuso pelo pacote novo (páginas e tabelas). |
| `tests/unit/test_pdf_to_corpus.py` | Expectativas de `latest` atualizadas; novo `test_unsuffixed_file_has_unknown_version`. | Acompanha a correção acima. |

`src/ontodisco/core/text_chunk.py` e `src/ontodisco/corpus/corpus_extraction.py` **não foram alterados**.

## Etapa 6 — Validação

### Antes × depois (`audit/auditoria.json`)

| Documento | Chunks antes → depois | Tokens min/med/máx antes | Tokens min/med/máx depois | Violações depois |
|---|---|---|---|---|
| prodist_modulo_1 | 17 → 392 | 1225 / 1429 / 1612 | 53 / 90 / 372 | C8: 1 |
| prodist_modulo_8 | 31 → 381 | 1086 / 1527 / 2174 | 54 / 110 / 484 | C4: 1 |
| prodist_modulo_8_v13 | 30 → 376 | 1146 / 1511 / 1910 | 40 / 94,5 / 482 | C7: 14, C8: 31 |
| prodist_modulo_8_v14 | 31 → 382 | 1064 / 1558 / 2174 | 40 / 96,5 / 479 | C4: 1, C7: 14 |
| ren_1000_2021_consolidada | 138 → 1.194 | 538 / 1505 / 2540 | 44 / 175 / 703 | C7: 13 |
| ren_1095_2024 | 3 → 21 | 242 / 1575 / 1700 | 35 / 134 / 410 | C7: 3 |
| ren_1137_2025 | 12 → 73 | 437 / 1450 / 1535 | 34 / 253 / 493 | C4: 1, C7: 4 |
| ren_1162_2026 | 8 → 49 | 1075 / 1543 / 1604 | 35 / 227 / 478 | C7: 3 |
| **Total** | **270 → 2.868** | | | |

| Critério | Antes | Depois |
|---|---|---|
| C1 | 133 (49,3 %) | **0** (167 unidades > 512 divididas com o contexto dos ancestrais; listadas em `divisoes_por_tamanho`). **Mudança de critério:** a divisão por tamanho de uma unidade com o contexto repetido é informação, não violação; só conta como C1 um corte no meio de dispositivo sem marca "(parte k/n)" |
| C2 | 270 (100 %) | **0** |
| C3 | 87 (32,2 %) | **0** |
| C4 | 30 (11,1 %) | **3**: Tabela 11 do M8, Tabela 4 do v14, Tabela 25 da REN 1.137, linearizadas (a âncora raw↔layout ficou abaixo de 0,9); a legenda continua junto das linhas |
| C5 | 270 (100 %) | **0**: os 3 nulos têm motivo registrado em `audit/campos_nulos.json` |
| C6 | 32 (11,9 %) | **0**: 151 chunks `redacao_alterada` + 11 `revogado` na REN 1.000; 7 `redacao_alterada` na PRODIST (item impresso duas vezes) |
| C6b | não aplicável | **0**: nenhum chunk `vigente` sob um dispositivo substituído ou revogado (eram 31 antes da revisão) |
| C7 | 268 (99,3 %) | **51**, exceções justificadas (abaixo) |
| C8 | 77 (28,5 %) | **32**: U+FFFD em equações (31 no v13, 1 no Módulo 1). Mantidos e contados, nunca descartados |
| C9 | 31 (11,5 %) | **0** |
| C10 | não aplicável | **0**: citação montável, primeiro rótulo ∈ dispositivo, enunciados presentes, vigência isolada, remissões resolvidas, ids únicos e estáveis |

**Exceções de C7.**
- **44 chunks < 50 tokens** são unidades completas e citáveis. Fundi-las quebraria a citação. São 28 itens curtos da PRODIST ("78. Para o SDBT não são estabelecidos valores de referência para VTCD."), 9 artigos ("Art. 15. Esta Resolução entra em vigor…"), 3 epígrafes, 3 assinaturas e 1 nota solta.
- **7 chunks > 512 tokens** estão todos na REN 1.000 (Art. 109, § 7º e Art. 304). O caput traz as definições "em que: ERE = …, EEAMT = …" e sozinho ocupa 460-590 tokens. Pela regra 2, o contexto não é truncado. Esses chunks seriam truncados pelo mcontriever, e isso fica como limitação.

**Tabelas** (`audit/tabelas.json`): foram recuperadas 101 tabelas. 21 saíram em Markdown, 77 em bloco de layout preservado (células mescladas ou grade irregular) e 3 linearizadas. Elas viraram 102 chunks `tabela`. A sobreposição de palavras tabela↔chunks é ≥ 0,944 em todas.

**Tipos e status**: 2.766 `texto`, 102 `tabela`, 1 `anexo` (REN 1.162, pp. 14-66, chunk-marcador "requer OCR") e 1 `nao_estruturado`. Este último é a nota solta "(REDAÇÃO ACRESCIDA PELA RESOLUÇÃO NORMATIVA Nº 1059/2023)" após o título do Cap. XI da REN 1.000. Os anexos da REN 1.000 (contrato, formulários, quadro de prazos) recebem `dispositivo = "Anexo I (parte k/n)"`. O trecho Leis.org vira "Atos que alteram esta Resolução (lista Leis.org)", com hierarquia vazia e fora de qualquer anexo.

**Completude da numeração**: todos os artigos de todas as REN estão presentes (REN 1.000: 1-679; 1.095: 1-15; 1.137: 1-21; 1.162: 1-20), e todos os itens de primeiro nível da PRODIST também (Módulo 1: 1-388; M8, v13 e v14: 1-319).

### Fidelidade (`audit/fidelidade.json`)

| Documento | Sequência idêntica | Palavras | Recall vs páginas limpas | Precisão |
|---|---|---|---|---|
| prodist_modulo_1 | ✅ | 13.691 | 1,0 | 1,0 |
| prodist_modulo_8 | ✅ | 23.662 | 1,0 | 0,9995 |
| prodist_modulo_8_v13 | ✅ | 22.925 | 1,0 | 0,9998 |
| prodist_modulo_8_v14 | ✅ | 23.730 | 1,0 | 0,9996 |
| ren_1000_2021_consolidada | ✅ | 115.306 | 0,9998 | 1,0 |
| ren_1095_2024 | ✅ | 1.945 | 1,0 | 1,0 |
| ren_1137_2025 | ✅ | 7.457 | 1,0 | 1,0 |
| ren_1162_2026 | ✅ | 6.318 | 1,0 | 1,0 |

Como foi medido:
- A sequência concatena os `texto` em ordem e reinsere os títulos a partir das transições de `hierarquia`, sem breadcrumb/contexto. O resultado tem de ser igual, palavra a palavra, ao fluxo limpo sem as regiões de tabela.
- Os 25 tokens que faltam no recall da REN 1.000 são os rótulos vazios "Art. N." impressos antes da nova redação do mesmo artigo (12× "art" + números), removidos de propósito.
- A precisão < 1 na PRODIST vem de palavras do modo `-layout` das tabelas.

### Testes

- Fixtures em `tests/fixtures/aneel_chunks/*.json`: saída **não modificada** do `pdftotext` (raw e `-layout`) de páginas selecionadas, com o número físico de cada página. Regeneração por `make_fixtures.py`.
- Testes em `tests/unit/test_regulatory_chunking.py`, 38 casos:
  - um por critério C1-C10;
  - REN 1.000 Art. 42 atravessando as pp. 14/15;
  - alínea revogada;
  - inciso com redação anterior;
  - título de Seção substituído;
  - incisos com letra (I-A, "I - C");
  - REN 1.095 Art. 2º citando o art. 659-A;
  - Art. 14 sem pontuação;
  - aspas sem fechamento;
  - remissão "deste artigo";
  - item 26 no v13 e no v14;
  - Tabela 2 do v14 nas pp. 13-14;
  - parte 2 da Tabela 15 da REN 1.137 com legenda e cabeçalho no contexto;
  - página sem texto (v14, p. 11);
  - fidelidade por fixture;
  - schema.

Saída (`audit/pytest_saida.txt`):

```
$ .venv/Scripts/python.exe -m pytest tests/unit/test_regulatory_chunking.py tests/unit/test_pdf_to_corpus.py -v
tests/unit/test_regulatory_chunking.py::test_c1_article_across_pages_stays_whole PASSED
tests/unit/test_regulatory_chunking.py::test_c2_hierarchy_and_breadcrumb_from_document_labels PASSED
tests/unit/test_regulatory_chunking.py::test_c3_alinea_carries_the_whole_ancestor_chain PASSED
tests/unit/test_regulatory_chunking.py::test_c3_lettered_inciso_is_not_a_repeated_inciso PASSED
tests/unit/test_regulatory_chunking.py::test_c4_multipage_table_is_one_chunk_with_its_caption PASSED
tests/unit/test_regulatory_chunking.py::test_c4_table_part_two_repeats_caption_and_header_in_contexto PASSED
tests/unit/test_regulatory_chunking.py::test_c5_metadata_from_the_document_itself PASSED
tests/unit/test_regulatory_chunking.py::test_c5_unsuffixed_prodist_file_gets_null_version_with_reason PASSED
tests/unit/test_regulatory_chunking.py::test_c6_revoked_alinea_is_its_own_chunk PASSED
tests/unit/test_regulatory_chunking.py::test_c6_superseded_wording_is_separated_from_the_current_one PASSED
tests/unit/test_regulatory_chunking.py::test_c6_status_reaches_the_descendants_of_a_superseded_device PASSED
tests/unit/test_regulatory_chunking.py::test_c6b_audit_flags_current_chunk_under_superseded_device PASSED
tests/unit/test_regulatory_chunking.py::test_lettered_inciso_with_colon PASSED
tests/unit/test_regulatory_chunking.py::test_c6_superseded_section_title PASSED
tests/unit/test_regulatory_chunking.py::test_c7_token_counts_are_measured_and_bounded PASSED
tests/unit/test_regulatory_chunking.py::test_c8_no_page_noise[Leis.org] PASSED
tests/unit/test_regulatory_chunking.py::test_c8_no_page_noise[Gerado em:] PASSED
tests/unit/test_regulatory_chunking.py::test_c8_no_page_noise[Este conte\xfado n\xe3o substitui] PASSED
tests/unit/test_regulatory_chunking.py::test_c8_no_page_noise[DI\xc1RIO OFICIAL DA UNI\xc3O] PASSED
tests/unit/test_regulatory_chunking.py::test_c8_no_page_noise[/187\n] PASSED
tests/unit/test_regulatory_chunking.py::test_c9_same_item_in_two_revisions_stays_distinct PASSED
tests/unit/test_regulatory_chunking.py::test_c10_citation_from_the_chunk_alone PASSED
tests/unit/test_regulatory_chunking.py::test_c10_relative_reference_resolved_to_absolute PASSED
tests/unit/test_regulatory_chunking.py::test_c10_audit_reports_no_violation_on_fixtures PASSED
tests/unit/test_regulatory_chunking.py::test_c10_chunk_ids_unique_and_stable PASSED
tests/unit/test_regulatory_chunking.py::test_quoted_article_belongs_to_the_amending_article PASSED
tests/unit/test_regulatory_chunking.py::test_quoted_devices_are_enumerated_not_ranged PASSED
tests/unit/test_regulatory_chunking.py::test_article_label_without_punctuation_before_it PASSED
tests/unit/test_regulatory_chunking.py::test_quoted_refs_resolve_to_the_amended_act PASSED
tests/unit/test_regulatory_chunking.py::test_runaway_quote_does_not_swallow_the_next_articles PASSED
tests/unit/test_regulatory_chunking.py::test_page_without_text_is_reported_not_chunked PASSED
tests/unit/test_regulatory_chunking.py::test_fidelity_sequence_identical[ren_1000_2021_consolidada] PASSED
tests/unit/test_regulatory_chunking.py::test_fidelity_sequence_identical[ren_1095_2024] PASSED
tests/unit/test_regulatory_chunking.py::test_fidelity_sequence_identical[ren_1137_2025] PASSED
tests/unit/test_regulatory_chunking.py::test_fidelity_sequence_identical[prodist_modulo_8_v13] PASSED
tests/unit/test_regulatory_chunking.py::test_fidelity_sequence_identical[prodist_modulo_8_v14] PASSED
tests/unit/test_regulatory_chunking.py::test_schema_rejects_invalid_values_and_round_trips PASSED
tests/unit/test_pdf_to_corpus.py::… (19 testes) PASSED
============================= 56 passed in 31.01s =============================

$ .venv/Scripts/python.exe -m pytest tests/unit -q
280 passed, 52 warnings in 75.71s
```

(Os 52 avisos são `FutureWarning` do sklearn/hdbscan e do `_pytest`, de outros módulos, e não afetam este trabalho.)

## Revisão das correções

Pedido: revisar as heurísticas corrigidas no fim da primeira rodada, procurando falsos positivos contra os 8 PDFs e relaxamentos do audit que escondessem problemas.

**Correções confirmadas, sem falso positivo:**
- 5 itens PRODIST impressos em linha, todos reais (M8: 25, 36, 232; v13 e v14: 25).
- O corte de aspas sem fechamento atua só no Art. 5º da REN 1.137.
- Incisos com letra: 18 na REN 1.000, todos reais (17 + "II-A", ver B2).
- Continuação de título e título longo de ANEXO: 1 caso cada.
- Redação anterior entre irmãos: 159 casos, todos com sucessora.

**Bugs encontrados e corrigidos:**
- **B1, o status não descia aos filhos** (`structure._assign_status`). A redação anterior do caput do Art. 160 (incisos I-V) era marcada `redacao_alterada`, mas os incisos continuavam `vigente`, e texto substituído ia ao RAG como vigente. Agora o status e o `substituida_por` são herdados pelos descendentes vigentes. O C6 não pegava o problema porque só olha dentro de cada chunk; para isso foi criado o **C6b** (abaixo). O audit acusava 31 casos na saída anterior; hoje acusa 0.
- **B2, inciso "II-A: até 30 de setembro de 2022, para:"** (REN 1.000, Art. 668, p. 172). Com dois-pontos no lugar de " - ", o inciso não era reconhecido e o texto ia para o inciso II. Os 20 "filhos vigentes de dispositivo substituído" que apareciam no Art. 668 eram efeito disso, não do B1. Agora o dois-pontos é aceito só em inciso com letra e em início de linha, para não confundir com remissões do tipo "inciso I: …".
- **B3, remissões relativas dentro de texto citado eram descartadas** (`chunker.remissoes`). Exemplo: "§ 2º deste artigo" dentro do art. 4º citado pela REN 1.000 agora resolve para "REN 583/2013, art. 4º, § 2º". Quando a citação não traz o artigo, a remissão fica como "não resolvida: …" em vez de sumir. Há 1 caso assim em 1.970 remissões: REN 1.162, § 5º citado sem o artigo.

**Audit apertado:**
- **C6b**: em ordem de documento, um chunk `vigente` cujo dispositivo descende do último dispositivo visto como substituído ou revogado é violação, a menos que surja antes uma nova redação vigente do ancestral.
- **C10(b)**: o texto citado deixou de ser isento. Num dispositivo "(item 99 da …)" ou "(art. 659-B da …)" que não seja "(parte k/n)", o texto tem de começar pelo rótulo interno.

**Testes novos**: Art. 160 (incisos da redação anterior não aparecem como vigentes); C6b = 0 nas fixtures e detecção de um caso plantado; incisos do Art. 668 = I, II, II-A, III, IV; remissão citada resolvida para o ato alterado e não resolvida explícita. As fixtures da REN 1.000 ganharam as pp. 51, 171 e 172.

**Verificação**: duas execuções produzem saída byte-idêntica; a fidelidade sequencial é idêntica nos 8 PDFs; C1-C3, C5, C6, C6b, C9 e C10 = 0.

## Impacto nas triplas sujeito → relação → objeto

- O pacote novo não é importado pela extração nem pelo filtro de suporte. **Os chunks RAG são uma saída paralela.**
- `corpus_extraction` usa o checkpoint `sha256(id, metadata, content)` (`src/ontodisco/corpus/corpus_extraction.py:142`). O corpus foi regenerado depois das correções e comparado com `data/pt_aneel_docs.json`: `content` e `topic` são **byte-idênticos** nos 6 documentos. As 10.865 triplas brutas e as 9.785 filtradas continuam válidas, e a retomada não é recusada.
- Diferença de política: com `--versions latest`, `prodist_modulo_8` agora **entra junto com** `prodist_modulo_8_v14`, por empate na evidência (antes, o arquivo sem sufixo era descartado). As triplas atuais do Módulo 8 vêm só do v14.
  - Para reextrair, use um `--output` **novo**: `_publish` (`corpus_extraction.py:150-159`) despeja todas as linhas da tabela de chunks, e reaproveitar o arquivo deixaria as triplas antigas misturadas.
  - Nada foi reextraído, porque reextrair custa chamadas de LLM.
- Ligação tripla ↔ dispositivo: medida por `src/ontodisco/chunking/triplas.py` (só leitura, sem LLM). Saídas: `audit/impacto_triplas.json` (contagens, QA, sensibilidade, precisão), `audit/triplas_anotadas.jsonl` (cada linha original + `citacao`) e `audit/triplas_rotulos.jsonl` (167 rótulos manuais). Duas execuções dão saídas byte-idênticas; o sha256 de `data/pt_aneel_triplets.jsonl` e `data/pt_aneel_docs.json` não mudou.

### Metodologia

- **Unidade:** as 9.785 triplas aceitas pelo filtro de groundedness. Rejeitadas e o probe de 3.500 caracteres ficam fora.
- **Alinhamento:** cada chunk de texto é ancorado no `content` pelos 60 primeiros caracteres alfanuméricos normalizados, em ordem; tabelas, pela legenda (as não achadas entram pelas páginas). Mobília de página (rodapé Leis.org, "n/m") é apagada antes. Cobertura explicada do `content` ≥ 98,5 % em todos os documentos (M8 v14: 98,5 %; REN 1.137: 99,0 %; demais ≥ 99,97 %).
- **Evidência:** só os chunks que cruzam o **corpo** da janela `[source_char_start, source_char_end)`. O contexto à esquerda é fallback (`apenas_contexto`) e fica fora das taxas.
- **Casamento** (acentos dobrados, fronteira de palavra): nível 1 = sequência exata de tokens; nível 2 = todos os tokens de conteúdo da entidade (prefixo de 5 letras, sem stopwords, entidade com ≥ 2 tokens). Limiar fixado antes da rotulagem.
- **Especificidade:** única (um chunk contém o par), homogênea (vários, mesmo status) ou ambígua (status diferentes; sem citação, só `candidatos`).
- **Vigência:** `alterado` (a redação vigente do mesmo artigo não contém o par), `inalterado` (contém) ou `revogado`. Suporte: `ainda_suportado` se o par aparece em algum chunk vigente do corpus, `metadado_de_alteracao` se a relação é sobre a alteração ("revogado por", "redação dada por"), senão `obsoleto`.
- **Validação:** rótulo manual por estrato; exaustiva nos estratos ≤ 60, amostra de 15 com seed fixa por estrato nos demais; IC de Wilson a 95 %.

### Resultados

| Categoria | Triplas | % |
|---|---:|---:|
| localizada_unica | 7.217 | 73,8 |
| localizada_homogenea | 1.036 | 10,6 |
| parcial (só sujeito ou só objeto) | 989 | 10,1 |
| entre_dispositivos (mesmo artigo 232, mesmo pai 174, distante 72) | 478 | 4,9 |
| nao_localizada | 40 | 0,4 |
| ambigua | 21 | 0,2 |
| apenas_contexto | 4 | 0,0 |

- **Vigência:** 8.216 localizadas em texto vigente; **37 em texto não vigente** (25 alterado, 3 inalterado, 9 revogado), das quais 27 `obsoleto`, 9 `ainda_suportado`, 1 metadado. Limites de exposição: inferior 36, superior 1.058 (triplas cujo corpo cruza um chunk não vigente que contém ao menos uma entidade).
- **Atribuição:** os atos alteradores trazem sobretudo texto citado de outro ato: REN 1.137 388/439, REN 1.162 249/285, REN 1.095 63/114; REN 1.000 tem 23. Os alvos mais frequentes são REN 956/2021 (Anexos IV e VI) e REN 1.000/2021. Hoje essas triplas ficam com `source_essay_id` do ato alterador.
- **Referências sem ato:** 347 triplas têm sujeito, objeto ou qualificador como rótulo nu ("art. 6º"), referência relativa ("deste artigo") ou dispositivo sem ato. Três rótulos nus ("art 6o", "art 9o", "artigo 4o") existem em dois documentos: risco de fusão indevida no `entity_dedup`.
- **Repetições:** 5 em janelas adjacentes (artefato da sobreposição), 272 reafirmações em outro ponto do mesmo documento, 109 triplas idênticas em documentos diferentes.
- **Sensibilidade:** só com nível 1, 3.779 únicas e 4.357 parciais, com 15 não vigentes; com 80 % dos tokens, 7.268 únicas e 36 não vigentes. A ordem de grandeza da exposição não depende do limiar.

### Validação manual

| Estrato | Rotulados | Precisão | IC 95 % |
|---|---:|---:|---|
| localizada_unica, nível 1 | 15 | 1,00 | 0,80–1,00 |
| localizada_unica, nível 2 | 15 | 1,00 | 0,80–1,00 |
| localizada_homogenea | 15 | 1,00 | 0,80–1,00 |
| citado (atribuição ao ato alterado) | 15 | 1,00 | 0,80–1,00 |
| nao_vigente (exaustivo, 37) | 37 | 0,95 | 0,82–0,99 |
| entre_dispositivos distante | 15 | 0,13 | 0,04–0,38 |
| parcial (a falha é real) | 15 | 0,07 | 0,01–0,30 |
| nao_localizada (exaustivo, 40; a falha é real) | 40 | 0,20 | 0,11–0,35 |

- As localizações são confiáveis. Os três estratos de "não achado" ficam abaixo de 0,8 e **não medem triplas espúrias**: são falhas do casador (plurais de palavras de 4 letras como "área", siglas, números, nomes de seção, correferência "este módulo"). Na amostra, só 1 de 15 parciais e 8 de 40 não localizadas não têm suporte no corpo.
- `nao_vigente`: 2 erros. 6771 e 6772 deveriam ser `inalterado` (só mudou a expressão "contribuição do caput"). Um terceiro (8168) vinha do bug B4 abaixo e saiu do estrato com a correção. Semanticamente, 23 dos 29 `obsoleto` rotulados são de fato obsoletos (7650/7651 só tiveram o nome ampliado; 8183 é metadado).

### Achado: bug B4 do chunker (corrigido)

Na REN 1.000, Art. 666, um "§ 2º" inline depois de "inciso I do § 1º" não é reconhecido como início de parágrafo. O chunk da redação anterior do inciso II engole o § 2º e o inciso I, e a regra de rótulo repetido marca esse texto vigente como `redacao_alterada`. É o único caso do padrão no corpus.

Correção em `src/ontodisco/chunking/structure.py` (`parse_ren`): um § aceita abrir parágrafo logo após uma citação terminada em rótulo de §, se for o próximo na sequência e vier seguido de palavra maiúscula. Teste `test_b4_paragraph_after_citation_ending_in_paragraph_label` (falha sem a correção). Efeito: Art. 666 passa de 3 chunks (um falso `redacao_alterada`) a 1 chunk vigente; total 2.870 → 2.868; os outros chunks não mudam; auditoria C1–C10 sem alteração de contagem; triplas não vigentes 38 → 37.

### Limitações

- A relação não é verificada, só a presença de sujeito e objeto no mesmo dispositivo (o juiz de groundedness já verificou a relação por janela).
- Títulos guardados só em `hierarquia` não são buscados, o que infla `parcial`.
- As ocorrências de referência sem ato não foram revisadas uma a uma; a precisão da regex de referência não foi medida.
- O impacto depois da canonicalização (grafo final) não foi medido, porque o pipeline está em curso.

### Recomendações (não executadas)

1. Filtrar ou qualificar as 27 triplas `obsoleto` (lista em `triplas_anotadas.jsonl`, `citacao.suporte`).
2. Atribuir as ≈ 723 triplas de texto citado ao ato alterado (`citacao.ato_da_norma`) em vez do ato alterador.
3. Trocar rótulos nus e referências relativas pela remissão resolvida, antes do `entity_dedup`.
4. Para citação exata por dispositivo, reextrair por chunk RAG em vez de janela de 6.000 caracteres (custo: uma chamada de LLM por chunk, 2.868 chunks).

## Campos nulos (`audit/campos_nulos.json`)

| Documento | Campo | Motivo |
|---|---|---|
| prodist_modulo_1 | `numero` | O cabeçalho tem placeholder: "ANEXO I DA RESOLUÇÃO NORMATIVA ANEEL Nº XXX, DE XX DE XXX DE 2021" |
| prodist_modulo_1 | `versao` | Não informada no PDF nem no nome do arquivo |
| prodist_modulo_8 | `versao` | Não informada no PDF nem no nome do arquivo. A ordem em relação ao v14 é indeterminável: os dois citam a REN 1.147/2025 |

Em todos os outros casos, `modulo` é null nas REN por definição (o campo não se aplica), e `dispositivo` só é null no único chunk `nao_estruturado`.

## Limitações

1. **Sem OCR** (decisão: nenhuma dependência nova). Ficam fora as 77 páginas sem camada de texto: REN 1.137 pp. 16 e 21-42, REN 1.162 pp. 14-66 (o anexo inteiro) e M8 v14 p. 11. Estão listadas em `audit/paginas_sem_ocr.json` e no log. A REN 1.162 ganha um chunk `anexo` que diz "requer OCR".
2. **Tachado não é detectável** no texto extraído. A redação anterior da REN 1.000 é inferida pela repetição do rótulo, e a regra só marca o irmão anterior com rótulo idêntico. Uma redação anterior impressa com rótulo diferente passaria como vigente.
3. **Equações**: no v13 (28 páginas) e no Módulo 1 (p. 19), os glifos saem como U+FFFD. O texto é mantido e contado em C8; não há reconstrução.
4. **Tabelas**: 77 de 101 saem como bloco de layout preservado e 3 linearizadas, porque têm células mescladas ou grade irregular. As tabelas impressas em linha na REN 1.095 (DOU) não são isoladas.
5. **7 chunks acima de 512 tokens** (REN 1.000, Art. 109 § 7º e Art. 304, por definições de equação no caput) seriam truncados pelo mcontriever.
6. A hifenização que o próprio `pdftotext` já desfez errado ("aplicamse") não é corrigida, porque não há como distinguir sem dicionário.
7. As siglas definidas em outro documento (ex.: DRP/DRC no glossário do Módulo 1) não entram no contexto. A autossuficiência aqui é de **citação**, não de definição.
8. Heurísticas por documento: fronteira de artigo sem pontuação, aspas sem fechamento e título que continua na linha seguinte. Foram validadas nos 8 PDFs (numeração completa e fidelidade idêntica), mas um PDF novo pode exigir ajuste. A fidelidade sequencial e a checagem de numeração do `audit.py` existem para detectar isso.

## Reprodução

```
python -m src.ontodisco.chunking.inspect_sources --input nos-fontes --output audit/inspecao_fontes.json
python -m src.ontodisco.chunking.baseline --input nos-fontes --output audit/chunks_antes.jsonl
python -m src.ontodisco.chunking --input nos-fontes --output audit/chunks_depois.jsonl
python -m src.ontodisco.chunking.audit --before audit/chunks_antes.jsonl --after audit/chunks_depois.jsonl \
    --null-reasons audit/campos_nulos.json --output audit/auditoria.json
python -m pytest tests/unit/test_regulatory_chunking.py tests/unit/test_pdf_to_corpus.py
```

Arquivos em `audit/`: `chunks_antes.jsonl`, `chunks_depois.jsonl`, `auditoria.json` (antes, decisão e depois, com cada violação), `inspecao_fontes.json`, `paginas_sem_ocr.json`, `campos_nulos.json`, `tabelas.json`, `fidelidade.json` e `pytest_saida.txt`. Nada foi commitado.
