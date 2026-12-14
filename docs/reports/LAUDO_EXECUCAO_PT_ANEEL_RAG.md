# Laudo técnico — execução `pt_aneel_rag` do AutoOntic

**Período:** 5/12/2026 21:26 → 8/12/2026 09:52 (`constraints` e export refeitos com o código novo)
**Situação na emissão (7/12, 23:45; revisão 4; estado das correções na §6, revisão 5; revisão 6 e piloto de 9/12 nas §6.2 e §6.3):** execução concluída. O pipeline terminou às 22:50 e o export
com `--typed-literals` às 23:27. Tempo de relógio total: **~50 h**. A avaliação da qualidade final está na §5;
ela é por amostragem e leitura, não por gold set anotado.
**Fontes:** `data/rag_chunks.log`, `rag_extract.log`, `rag_extract_retry.log`, `rag_filter_run1.log`,
`rag_filter.log`, `rag_pipeline.log`, `rag_pipeline_2.log` … `rag_pipeline_6.log` e os checkpoints em
`output/pt_aneel_rag/checkpoints/run_1/`. As contagens são de buscas diretas nesses arquivos.

## 1. Escopo e configuração

- **Corpus:** 153 arquivos `.md` de `mds_ren_prodist_proret/rag/docs` (4 REN, 67 PRODIST de 2009 a 2020,
  82 PRORET), com todas as revisões, inclusive revogadas.
- **Config:** `configs/pt_aneel/pt_aneel_rag.yaml`, derivado de `pt_aneel.yaml` (saída em `output/pt_aneel_rag`).
- **Semente:** `configs/seeds/aneel_rag_pt.yaml`, que estende `aneel_pt.yaml` com classes de dicionário de
  dados, divisões de documento e valores. A cobertura das menções de tipo pelas âncoras subiu de 35,8% para
  57,4%.
- **LLM via `claude_cli`:** extração com `claude-sonnet-5-5`; filtro e pipeline com `claude-haiku-5-5`. A
  troca de modelo foi feita durante a execução.
- **Janelas estruturais:** todas as triplas carregam `source_window_context` e os ids dos chunks de origem.

## 2. Linha do tempo

| Etapa | Log | Período | Resultado |
|---|---|---|---|
| Chunks estruturais | `rag_chunks` | 5/12 21:26 | 26.994 chunks; fidelidade sequencial OK em 149 documentos e **False em 4** (PRODIST M06 r06, M06 r12, M10 r00 e REN 1000: 2.399 chunks, ~9%) |
| Corpus em janelas | — | 5/12 | 2.922 janelas (pack de 6.000 caracteres) |
| Extração, passada 1 | `rag_extract` | 5/12 21:27 → 6/12 03:39 | 2.227 janelas concluídas e **695 incompletas**; limite de 5 h atingido a partir de 22:36; **11.837 retentativas** inúteis; US$ 125,05 |
| Extração, retomada | `rag_extract_retry` | 6/12 → 09:11 | as 695 janelas concluídas; US$ 41,32. Total: **136.622 triplas, ~US$ 166** |
| Filtro, run 1 (Sonnet) | `rag_filter_run1` | 6/12 09:12 → 13:19 | limite atingido a partir de 09:33; **13.089 retentativas**; abortado manualmente; custo não aparece no log |
| Filtro, run 2 (Haiku) | `rag_filter` | 6/12 13:25 → 15:17 | **129.752 mantidas, 6.870 rejeitadas (5,0%)**, 0 sem checagem; US$ 7,31. O cache do run 1 não serviu, porque a troca de modelo mudou a chave |
| Pipeline, run 1 | `rag_pipeline` | 6/12 15:18 → 17:38 | relações 6.836 → 3.856 (−43,6%); tipos 2.350 → 2.225 (−5,3%); interrompido na hierarquia para trocar a semente |
| Pipeline, run 2 | `rag_pipeline_2` | 6/12 17:41 → 7/12 16:03 | hierarquia até 01:01 (**7h20**; 21 faixas; 50 raízes, 2.436 arestas, 294 tipos sintetizados); `entity_dedup` estágios A e B de 01:01 a 13:00 (**~12 h**; 69.295 rótulos → 59.870 grupos, −13,6%); estágio C a partir de 13:00, **morto por falta de memória às 16:03** (matriz 53.611 × 53.611 float32 = 10,7 GiB) |
| Pipeline, runs 3 a 5 | `rag_pipeline_3`…`_5` | 7/12 16:17 → 16:46 | correções e otimizações do estágio C (1 → 1.486 buckets); reinícios sem perder buckets concluídos |
| Pipeline, run 6 | `rag_pipeline_6` | 7/12 16:47 → 22:50 | stitching de 58.267 sobreviventes: fase 1 com 9.232 clusters (até 19:42), fase 2 com 2 rodadas (1.337 e 1.130 clusters, até 21:37); 12 `TimeoutExpired` de 600 s às 17:57. Estágio C: **59.870 → 45.091 grupos**; total `entity_dedup` 69.295 → 45.091 (−34,9%) |
| `constraints` | `rag_pipeline_6` | 7/12 21:37 → 22:50 | **73 min**, quase só chamadas sequenciais de direção (~1.150 relações); 3.469 restrições (HARD 1.757, SOFT 1.616, HINT 96); 5 formas sem direção (384 triplas) |
| Export (1º) | `rag_export` | 7/12 23:20 → 23:27 | `ontology.ttl` (620 MB) e `graph.cypher` (756 MB); **64.674 fatos distintos** e **4.104 valores tipados** a partir de 127.143 ocorrências; 2.609 linhas puladas (relação ou entidade não resolvida); 8 ocorrências sem direção, mantidas sem afirmar o fato. Guardado comprimido em `run_1/backup_exact_lca/` |
| `constraints` refeito | `rag_pipeline_7_constraints` | 7/12 23:53 | código novo (`coverage` + `seed_roots`), `--resume` reaproveitando as direções: 9 chamadas ao LLM, **14 s**. **3.808 restrições** (HARD 670, SOFT 2.449, HINT 689) em todas as 3.358 relações; **0 triplas sem direção** (antes 384) |
| Export refeito | `rag_export_2` | 7/12 23:58 → 8/12 00:03 | **64.679 fatos** e 4.104 valores tipados; 2.609 linhas puladas; 0 ocorrências sem direção. A 1ª tentativa falhou por **disco cheio** (C: com 525 MB livres) |
| `constraints` + export reexecutados | `rag_pipeline_8_constraints`, `rag_export_3` | 8/12 08:56 → 09:03 | Reexecução de conferência: as 3.358 direções foram reaproveitadas (0 chamadas ao LLM). **Resultado idêntico:** 3.808 restrições e 64.679 fatos; arquivos com o mesmo tamanho |
| 2ª reexecução de conferência | `rag_pipeline_9_constraints`, `rag_export_4` | 8/12 09:45 → 09:52 | Mesmas direções reaproveitadas, 0 chamadas ao LLM. Resultado de novo idêntico: 3.808 restrições (HARD 670, SOFT 2.449, HINT 689); 64.679 fatos, 4.104 valores tipados, 2.609 linhas puladas; arquivos com o mesmo tamanho |

**Tokens do pipeline:** ~88,0 M no run 2 (55,6 M de entrada e 32,4 M de saída). No run 6, o
`run_metadata.json` registra 40,6 M no `entity_dedup` (24,4 M de entrada e 16,2 M de saída; equivalente a
US$ 10,54) e 2,1 M no `constraints` (US$ 0,27). Os contadores do run 2 são o último valor impresso no log e
podem não cobrir todas as etapas.

## 3. Críticas, por gravidade

Cada crítica traz quatro partes: **evidência** (onde e quanto), **impacto**, **causa** (hipóteses marcadas
como tal) e **estado/ação** (com o item correspondente da §4).

### Críticas: afetaram o resultado ou o custo de forma grande

#### 1. A hierarquia degenerou, e por isso o estágio C ficou gigante

- **Evidência:** no checkpoint da hierarquia (`rag_pipeline_2`, 17:41 → 01:01), a maior raiz é
  `entidade bdgd` (`type_1800`, tipo do corpus, não sintetizado), com **2.310 tipos**. A segunda,
  `ordenamento`, tem 102, e as outras 48 são pequenas. Todo o DOLCE ficou abaixo da cadeia `entidade bdgd >
  bem patrimonial > item patrimonial > bem imaterial > artefato computacional > artefato de software >
  artefato de modelagem de dados > elemento de modelagem de dados > entidade > elemento de vocabulário
  controlado > categoria ontológica > Endurante/Perdurante/Abstrato`. Folhas como `campo` ficam a 20 níveis
  ou mais da raiz. No log há 142 avisos como "regroup made no progress on an oversized level (41
  candidates)" e 44 ciclos evitados, e há sinônimos em ramos paralelos ("norma" × "ato normativo",
  "agente regulado" × "agente do setor elétrico").
- **Impacto:** **58.395 dos 59.870 grupos** caíram num único componente do estágio C. Isso levou à falta de
  memória (crítica 2), a ~3 h de chamadas perdidas (13:00 → 16:03) e a seis reinícios. A taxonomia que vai
  para o OWL/Turtle não serve para consulta tal como está.
- **Causa (provável):** a polissemia de "entidade". O LLM tratou a entidade do modelo de dados da BDGD e a
  entidade ontológica como uma só, e o regroup de `hierarchy_induction.py` criou pais acima das raízes
  semeadas. Isso foi possível porque as raízes DOLCE não são fixas e a semente não declara sinônimos.
- **Estado/ação:** não corrigido. Ver §4, itens 6 e 7: proteger as raízes da semente no regroup,
  desambiguar "entidade bdgd" e aceitar `aliases`.

#### 2. O estágio C não escalava, por limitações do código

- **Evidência:** às 16:03, `_ArrayMemoryError: Unable to allocate 10.7 GiB for an array with shape (53611,
  53611) and data type float32`.
- **Impacto:** o run 2 morreu depois de 3 h no estágio C, e só os estágios A e B se salvaram.
- **Causa:**
  - `_recursive_hierarchy_partition` (`entity_dedup.py`) nunca descia abaixo da raiz quando havia um só
    bucket;
  - `cluster_hdbscan` (`utils/dedup_base.py`) montava a matriz densa n×n;
  - o progresso só era salvo por raiz inteira, e o cache de veredictos ficava só na memória;
  - buckets de um só tipo eram refeitos sem necessidade.
- **Estado/ação:** corrigido durante a execução nos runs 3 a 6 (1 → 1.486 buckets; agrupamento esparso k-NN
  acima de 8.000 itens; progresso por bucket e fase; veredictos no pickle; buckets em paralelo; filtro de
  tipos; cache de embeddings). Os testes passam. **Nada foi commitado.** A qualidade das fusões foi avaliada
  só por amostra e leitura (§5.3); falta o gold set (§4, item 10).

#### 3. O limite de uso do `claude -p` não tinha tratamento

- **Evidência:** em `rag_extract.log`, o erro "You've hit your 5-hour limit" aparece de 5/12 22:36 a 6/12
  03:38, com **11.837 retentativas**. Em `rag_filter_run1.log`, de 09:33 a 13:19, com **13.089
  retentativas**. Todas foram registradas como ERROR pelo `tenacity` em `openai_utils.get_completion`.
- **Impacto:** 695 janelas da extração ficaram incompletas e exigiram uma retomada (US$ 41,32). O filtro ficou
  ~3h45 só falhando e teria gravado as triplas como "sem checagem" se não fosse abortado. Foram ~9 h de
  relógio perdidas no total.
- **Causa:** o provedor `claude_cli` trata o erro de limite como uma falha qualquer, com backoff curto, embora
  a própria mensagem informe a hora do reset.
- **Estado/ação:** não corrigido. Ver §4, item 5: parar os workers e sondar até o limite voltar.

### Altas: afetam a qualidade

#### 4. Ruído do verificador de clusters (Haiku)

- **Evidência (run 2):**
  - 1.042 avisos "LLM returned label … not matching any cluster member" (rótulo canônico que não está no
    cluster, mantido como o LLM escreveu);
  - 435 avisos "LLM dropped label … adding as singleton". Um exemplo é uma menção com cinco grandezas
    ("conjugado motor x velocidade, conjugado da carga x velocidade, …"), descartada repetidas vezes;
  - 386 avisos "LLM assigned label … to more than one group" (o mesmo membro em dois grupos);
  - 179 avisos como "produced 43 groups from 40 input members";
  - 7 respostas em texto em vez de JSON ("Failed to parse inline JSON"; mais 1 no run 6) e 4 clusters
    mantidos separados por isso. Em uma delas o modelo recusa porque os membros eram só números com tipo
    (ex.: `0.0578 [índice]`), sem nome de entidade — outro sinal da crítica 6.
- **Impacto:** fusões perdidas, porque os clusters afetados são mantidos SEPARATE, e nomes canônicos que não
  aparecem no corpus.
- **Causa:** o Haiku com clusters de até 40 membros heterogêneos (crítica 7). A validação em `dedup_base`
  descarta ou aceita a resposta, mas não faz uma nova pergunta corrigida.
- **Estado/ação:** não corrigido. Ver §4, item 8.

#### 5. Chunking não fiel em 4 documentos

- **Evidência:** em `rag_chunks.log`, "fidelidade sequencial=False" para `PRODIST_M06_r06_2013-04-05` (565
  chunks), `PRODIST_M06_r12_2016-07-18` (373), `PRODIST_M10_r00_2016-07-18` (479) e `REN_1000_2021-12-07`
  (982). São 2.399 chunks, ~9% do total, e os outros 149 documentos estão OK.
- **Impacto:** as janelas desses documentos podem ter trechos fora de ordem, repetidos ou faltando. Isso
  afeta o `source_window_context`, as citações e, possivelmente, as triplas da REN 1000, uma norma vigente
  central do corpus.
- **Causa:** não investigada. O log não diz onde a sequência diverge.
- **Estado/ação:** pendente. Ver §4, item 3.

#### 6. A extração produz menções compostas ou mal tipadas

- **Evidência:** "alteração de titularidade, área urbana [obrigação]" junta dois conceitos; a lista de cinco
  grandezas da crítica 4 é uma única menção; "reatância de dispersão (x1)" aparece com 3 a 4 tipos.
- **Impacto:** a deduplicação e o estágio C recebem mais itens, que não se fundem, e o grafo final ganha nós
  que não são entidades.
- **Causa (provável):** o prompt de extração em `prompts/pt/` não proíbe listas e enumerações dentro de uma
  menção, e nada as separa depois.
- **Estado/ação:** não corrigido. Ver §4, item 4.

#### 7. Clusters de embedding heterogêneos

- **Evidência:** 696 clusters passaram de `max_cluster_size` (40) e foram cortados. Os clusters agrupam pela
  forma do rótulo (prefixo "a…" nas obrigações), não pelo sentido.
- **Impacto:** o verificador recebe listas sem relação entre si, o que alimenta a crítica 4, e gasta tokens.
- **Causa:** embeddings de rótulos curtos com tipo entre colchetes. Os limiares de `configs/pt_aneel/pt_aneel_rag.yaml`
  (0,90 / 0,80 / 0,63) foram calibrados no pool geral em português. No probe ANEEL anotado na própria
  config, o mcontriever tem F1 de 0,080 em relações e 0,092 em tipos. **Para entidades, porém, ele recupera
  9 de 10 pares do gold a 0,55** (111 candidatos). Então o risco no estágio C é de candidatos ruidosos, que o
  LLM precisa recusar, e não de fusões perdidas por falta de candidato.
- **Estado/ação:** não corrigido. Ver §4, item 9.

#### 8. Escopo temporal

- **Evidência:** o corpus junta todas as revisões: 67 PRODIST de 2009 a 2020 e 82 PRORET, inclusive
  revogadas.
- **Impacto:** valores e dispositivos de revisões diferentes viram a mesma entidade ou entram em conflito, e o
  grafo não diz qual está vigente.
- **Causa:** decisão de escopo da entrada. O pipeline não tem atributo de vigência.
- **Estado/ação:** ver §4, item 1.

### Médias: operação e reprodutibilidade

#### 9. Troca de modelo no meio da execução

- **Evidência:** a extração usou `claude-sonnet-5-5`; o filtro run 2 e o pipeline usaram `claude-haiku-5-5`.
- **Impacto:** o cache do filtro run 1 não serviu, porque a chave inclui o modelo, sem nenhum aviso. Etapas
  com modelos diferentes dificultam comparar e reproduzir.
- **Estado/ação:** ver §4, item 11.

#### 10. Seis reinícios do pipeline com código alterado

- **Evidência:** inícios em 6/12 15:18 e 17:41, e em 7/12 16:17, 16:22, 16:36 e 16:47
  (`rag_pipeline*.log`).
- **Impacto:** os 434 primeiros buckets do estágio C rodaram com regras antigas (até 5 rodadas, sem filtro de
  tipos). O resultado final mistura versões do código, e nenhuma delas está commitada.
- **Estado/ação:** ver §4, item 11.

#### 11. Travamentos do `claude -p`

- **Evidência:** 12 `TimeoutExpired` (600 s) no run 6, todos por volta das 17:57; nenhum nos runs anteriores.
- **Impacto:** os workers ficam parados ~10 minutos a cada rajada.
- **Causa:** tempo limite fixo de 600 s no subprocesso, sem tempo limite menor por tentativa.
- **Estado/ação:** ver §4, item 5.

#### 12. Logs difíceis de auditar

- **Evidência:** `rag_pipeline_2.log` tem 5,1 MB, com linhas de até **112.979 caracteres** (barras do tqdm
  sem quebra de linha); os logs de extração e do filtro run 1 têm ~3,5 MB cada, quase todos de retentativas
  registradas como ERROR; o preço do modelo é repetido por worker.
- **Impacto:** grep e diff ficam lentos, e erros reais se perdem no ruído. Este laudo exigiu buscas
  específicas para cada número.
- **Estado/ação:** ver §4, item 11.

#### 13. Bug latente em `dedup_base`

- **Evidência:** 2 ocorrências de `AttributeError: 'list' object has no attribute 'get'` em
  `rag_pipeline.log` (run 1), quando o LLM devolve uma lista simples em vez de `{"groups": [...]}`.
- **Impacto:** o cluster afetado fica sem fusão. O efeito é pequeno, mas silencioso.
- **Estado/ação:** o código atual tem uma checagem `isinstance(result, list)`, mas **não foi verificado** se ela
  cobre esse caminho. Ver §4, item 8.

### Pontos positivos

- O chunking estrutural é fiel em 149 dos 153 documentos (ver crítica 5), e a proveniência
  (`source_window_context`, citações) está em todas as triplas.
- O filtro de fundamentação foi barato (US$ 7,31) e efetivo: 5% de triplas rejeitadas e nenhuma sem checagem.
- Os checkpoints e o `--resume` evitaram perder a extração, a hierarquia e os estágios A e B nas quedas.
- Nenhuma fusão acontece só por embedding: toda fusão passa pela confirmação do LLM.

## 4. Recomendações, em fases

As recomendações estão em fases, seguindo o fluxo do pipeline. Uma correção numa etapa de cima muda tudo o
que vem depois, então medir uma etapa de baixo antes de corrigir as de cima obriga a medir de novo.
Cada item diz **o quê**, **onde**, qual crítica **resolve**, **como verificar** e o **esforço**. O esforço é
uma estimativa, sem medição. A §4 deve ser revista quando a execução terminar.

### Fase 0 — antes de qualquer nova execução

#### 1. Decidir o escopo temporal

- **O quê:** é uma decisão, não um conserto. Para uma ontologia do regulamento em vigor, gerar o corpus com
  `--vigentes-only`, que já existe. Para manter o histórico, a vigência precisa chegar às triplas, o que é
  trabalho novo. A decisão vem primeiro porque muda o tamanho do corpus e a quantidade de duplicatas e
  conflitos que todas as etapas seguintes vão encontrar.
- **Onde:** `src/ontodisco/chunking/to_corpus.py:115`.
- **Resolve:** crítica 8.
- **Como verificar:** contar documentos e janelas do corpus resultante.
- **Esforço:** pequeno (filtrar) ou grande (propagar a vigência).

#### 2. Rodar um piloto pequeno antes da execução completa

- **O quê:** rodar o pipeline inteiro em ~10 documentos escolhidos para expor os riscos, como a REN 1000,
  um PRODIST com tabelas do BDGD e um dos documentos sem fidelidade. Depois, ler a hierarquia, o tamanho dos
  componentes do estágio C e uma amostra de menções antes de liberar os 153.
- **Resolve:** é o que mais teria economizado nesta execução. A super-raiz (crítica 1), o tamanho do estágio
  C (2) e as menções compostas (6) apareceriam em cerca de 1 h, e não depois de 45 h e seis reinícios.
- **Como verificar:** um checklist curto do piloto (raízes da semente no topo, maior componente, amostra de
  menções) aprovado antes da execução completa.
- **Esforço:** pequeno.

### Fase 1 — entrada (chunking e extração)

#### 3. Investigar o chunking dos 4 documentos sem fidelidade

- **O quê:** descobrir onde a sequência diverge em PRODIST M06 r06, M06 r12, M10 r00 e REN 1000, e fazer a
  checagem registrar a primeira posição divergente.
- **Onde:** `src/ontodisco/chunking/__main__.py` (checagem) e `chunker.py`.
- **Resolve:** crítica 5.
- **Como verificar:** os 153 documentos com fidelidade True, ou a divergência explicada.
- **Esforço:** pequeno a médio.

#### 4. Menções compostas para fora, valores para literais

- **O quê:**
  - instruir o prompt a não juntar vários conceitos numa menção;
  - separar ou rejeitar, no filtro, menções que são enumerações;
  - encaminhar valores numéricos para literais tipados em vez de descartá-los. O projeto já tem
    `parse_literal` (`src/ontodisco/core/literals.py`) e o `--typed-literals` do export. Falta ampliar o
    reconhecimento para casos como `0.0578 [índice]` e aplicá-lo antes da deduplicação, não só no export.
- **Onde:** `src/ontodisco/prompts/pt/`, `scripts/export/filter_grounded_triplets.py`,
  `src/ontodisco/core/literals.py`.
- **Resolve:** crítica 6, e reduz as críticas 4 e 7.
- **Como verificar:** contagem de menções compostas e numéricas numa amostra, antes e depois.
- **Esforço:** médio.

#### 5. Limite de uso e travamentos do `claude -p`

- **O quê:**
  - ao reconhecer o erro de limite, parar todos os workers e sondar a cada 10–15 min, em vez de retentar
    com espera curta. Sondar é mais robusto que interpretar a hora de reset da mensagem;
  - nunca gravar "sem checagem" por causa desse erro;
  - escolher o tempo limite pelo p95 da latência real. Esse dado não está nos logs desta execução e precisa
    ser registrado antes; o valor de 600 s não deve ser trocado por outro sem medir, porque a extração com o
    Sonnet produz respostas longas.
- **Onde:** `src/ontodisco/llm/openai_utils.py` (`CLI_TIMEOUT` na l. 100; retentativas em
  `get_completion`).
- **Resolve:** críticas 3 e 11.
- **Como verificar:** teste com um provedor falso que devolve o erro de limite (zero retentativas rápidas e
  nenhuma tripla "sem checagem"); histograma da latência no log.
- **Esforço:** médio.

### Fase 2 — estrutura (tipos e hierarquia)

#### 6. Corrigir a degeneração da hierarquia, reproduzindo-a antes

- **O quê:**
  - primeiro, reproduzir o mecanismo no checkpoint da hierarquia: confirmar que o regroup
    (`_regroup_level`) agrupou as raízes pinadas sob `categoria ontológica` e como `entidade bdgd` subiu ao
    topo. Hoje essa explicação vem do resultado e de uma leitura do código;
  - se confirmado, excluir as raízes da semente do regroup e impedir que um tipo fora da semente fique acima
    delas;
  - acrescentar à semente um nó âncora, como "entidade do modelo BDGD" sob `Abstrato`, para o sentido de
    modelo de dados de "entidade" ter onde ficar.
- **Onde:** `src/ontodisco/hierarchy/hierarchy_induction.py` (`_regroup_level`, l. 968; `_apply_seed_roots`, l. 1334);
  `configs/seeds/aneel_rag_pt.yaml`.
- **Resolve:** crítica 1, e com ela o tamanho do estágio C (crítica 2).
- **Como verificar:** teste unitário em que o regroup recebe raízes pinadas e não as agrupa. No piloto e na
  execução, as 4 raízes da semente ficam no topo, e o maior componente do estágio C fica bem abaixo dos 97,5%
  atuais.
- **Esforço:** médio, mais a nova execução a partir da hierarquia.

#### 7. Entender por que o `type_dedup` não fundiu sinônimos, antes de criar `aliases`

- **O quê:** "norma" × "ato normativo" e "agente regulado" × "agente do setor elétrico" deveriam ter sido
  fundidos pelo `type_dedup` (limiar 0,80). Verificar por que não foram: similaridade abaixo do limiar,
  veto do LLM ou outra causa. Só se a causa não tiver conserto ali, aceitar `aliases` na semente, o que hoje
  `load_seed_roots` (`pipeline.py:244`) não suporta.
- **Onde:** `src/ontodisco/dedup/type_dedup.py`; `configs/pt_aneel/pt_aneel_rag.yaml` (l. 62).
- **Resolve:** a parte de sinônimos da crítica 1.
- **Como verificar:** os pares citados ficam no mesmo tipo canônico.
- **Esforço:** pequeno (diagnóstico) a médio (aliases).

### Fase 3 — deduplicação de entidades

#### 8. Validação do verificador, com custo medido

- **O quê:**
  - perguntar de novo, com o erro apontado, só nos casos claramente inválidos: membro em dois grupos, mais
    grupos que membros e resposta fora do JSON;
  - manter a política atual para rótulo canônico fora do cluster, que pode ser um nome melhor. Medir numa
    amostra quantos desses casos são erro antes de mudar;
  - confirmar que o caso de lista simples da crítica 13 já está coberto.
  Clusters acima de `max_cluster_size` já são divididos em sub-lotes (`dedup_base.py`, l. 643–680), então
  não há o que acrescentar nesse ponto.
- **Onde:** `src/ontodisco/dedup/dedup_base.py` (avisos nas l. 535–555; parse da resposta).
- **Resolve:** críticas 4 e 13.
- **Como verificar:** testes com respostas defeituosas; nº de novas perguntas e custo em tokens registrados.
- **Esforço:** médio.

#### 9. Embedding: testar o modelo e a forma do texto

- **O quê:** no probe ANEEL, todos os modelos registrados na config ficam com F1 < 0,3. Por isso, trocar só
  de modelo não basta. Testar também a forma do texto que vai para o embedding: rótulo sem o tipo entre
  colchetes, ou rótulo com um trecho de contexto. Usar `scripts/tools/calibrate_embedding_thresholds.py` com
  `tests/fixtures/pt_aneel_embedding_probe.json`.
- **Onde:** `configs/pt_aneel/pt_aneel_rag.yaml` (l. 22–30 e 57–67); a montagem do texto embutido nas etapas de
  dedup.
- **Resolve:** crítica 7, com efeito indireto na 4.
- **Como verificar:** F1 do probe por combinação de modelo e forma do texto; nº de clusters acima de
  `max_cluster_size` (hoje 696).
- **Esforço:** médio.

### Fase 4 — medir e registrar

#### 10. Avaliar a qualidade do grafo final

- **O quê:**
  - usar o que já existe para gerar e pontuar um gold set: `scripts/eval/sample_gold_passages.py` e
    `score_gold.py`;
  - para o estágio C, amostrar fusões para medir a precisão, e amostrar pares que ficaram separados para
    medir a cobertura;
  - comparar o resultado com e sem o estágio C.
- **Resolve:** dá o critério de sucesso que falta às outras recomendações; crítica 2.
- **Como verificar:** números de precisão e cobertura registrados neste laudo.
- **Esforço:** médio (inclui anotação manual).

#### 11. Reprodutibilidade e logs

- **O quê:**
  - fixar o modelo de cada etapa na config: Sonnet na extração e Haiku nas demais é uma escolha razoável de
    custo. O problema desta execução foi trocar o modelo de uma etapa no meio do caminho;
  - avisar quando o cache for invalidado;
  - gravar o commit e o estado do git em `run_metadata.json`;
  - desligar o tqdm fora de terminal e registrar retentativas como WARNING.
- **Onde:** `_write_run_metadata` (`src/ontodisco/core/pipeline.py:733`); `utils/logging_config.py`.
- **Resolve:** críticas 9, 10 e 12.
- **Como verificar:** `run_metadata.json` com o commit; nenhuma linha de log com mais de ~1 KB.
- **Esforço:** pequeno.

**Retirado:** "subir `min_type_support`". A config usa 1 com justificativa, e a execução não traz evidência
contra isso.

## 5. Resultado final e avaliação de qualidade

Esta avaliação usa os checkpoints de `output/pt_aneel_rag/checkpoints/run_1/`, o `run_metadata.json` e o
export. Não há gold set anotado: as precisões abaixo são **leituras de amostras feitas na revisão, não
medições**, e servem para orientar o gold set do §4, item 10.

### 5.1 Números do grafo

| Item | Valor |
|---|---|
| Triplas de entrada (após o filtro) | 129.752 |
| Relações canônicas | 3.856 (de 6.836; −43,6%) |
| Tipos canônicos | 2.225 + 294 sintetizados (de 2.350; −5,3%) |
| Hierarquia | 2.436 arestas, 50 raízes, 41 órfãos; profundidade média **15,5**, máxima **28** |
| Entidades canônicas | **45.091** (de 69.295 rótulos; −34,9%); 18.678 nunca fundidas |
| Restrições domínio/imagem | **3.808** (HARD 670, SOFT 2.449, HINT 689), modo `coverage` + `seed_roots`; no 1º export, 3.469 com `exact_lca` |
| Export | 64.679 fatos distintos, 4.104 valores tipados, 127.143 ocorrências; 2.609 linhas não resolvidas (2,0%) |

### 5.2 Hierarquia
A degeneração da crítica 1 chegou intacta ao OWL. A profundidade média de 15,5 e a máxima de 28 refletem a
cadeia `entidade bdgd > … > categoria ontológica > Endurante/Perdurante/Abstrato`. Uma consulta por classe
no Turtle percorre essa cadeia; a taxonomia não deve ser publicada sem a correção do §4, item 6.

### 5.3 Entidades (fusões)
- **Distribuição:** 26.413 entidades resultam de fusão. 9.060 juntam mais de um tipo (fusões entre tipos, o
  alvo do estágio C). A maior junta 52 formas (`fator de potência`).
- **Amostra de 25 fusões entre tipos:** todas parecem corretas (mesmo referente com tipos sinônimos ou
  hiperônimos, como `CERES [cooperativa]` = `[distribuidora]` = `[permissionária]`). São, porém, os casos
  fáceis: o rótulo é o mesmo e só o tipo muda.
- **Amostra de 30 fusões com rótulos pouco parecidos** (2.044 entidades em que o menor Jaccard de tokens
  entre as variantes é < 0,34): ~25 corretas (plurais, siglas, grafias: `cabo pára-raios` = `cabo
  para-raios`, `tp` = `tipo de projeto`) e ~5 duvidosas:
  - `seção 5.3` fundida ao título de uma seção específica. Com todas as revisões e módulos no corpus, "seção
    5.3" denota seções diferentes (crítica 8);
  - `após 25` = `após 25 dias desde o início do processo`;
  - `passivo oneroso` = `passivo oneroso de curto e longo prazo` (hiperônimo fundido ao hipônimo);
  - `sub` / `sub (cod_id)` (tabela do BDGD) = `subestação` (conceito). É a mesma confusão entre modelo de
    dados e domínio da crítica 1.
- **Leitura:** precisão alta nas fusões fáceis e ~80–85% nas difíceis, numa amostra pequena. A cobertura
  (duplicatas que sobraram) não foi medida.

### 5.4 Menções problemáticas que chegaram ao grafo
- **5.065** entidades canônicas com vírgula ou ";" no rótulo. Nem todas são compostas (por exemplo, `art. 36
  do decreto n° 5.163, de 2004`), mas é a ordem de grandeza da crítica 6.
- **3.384** entidades cujo rótulo é só número. O export converteu 4.104 valores em literais tipados, mas
  esses rótulos continuam como nós. É o caso do §4, item 4.

### 5.5 Restrições de domínio e imagem
- **No 1º export (`exact_lca`), 58%** das 3.469 restrições tinham domínio ou imagem com mais de 200 descendentes. As relações com mais triplas
  saem como `entidade → entidade` HARD. Exemplo: `denominar` tem 2.792 de 2.840 sujeitos do tipo `sigla`,
  mas o domínio saiu `elemento de vocabulário controlado`. A causa é o LCA exato sobre a hierarquia
  degenerada: um tipo raro basta para levar a assinatura à super-raiz.
- **Código novo, usado no export refeito:** `constraints.py` ganhou paralelismo, retomada e reaproveitamento
  das direções, assinatura por cobertura (`signature_mode: coverage`), teto nas raízes da semente
  (`signature_ceiling: seed_roots`) e suporte mínimo para restrições secundárias. Também passou a dar direção à
  forma canônica quando ela não está na lista de formas de superfície. Esse bug deixava 373 triplas sem
  direção. Comparação sobre os mesmos checkpoints:

| Modo | Restrições | HARD | SOFT | HINT | % genérica | Acima da semente |
|---|---|---|---|---|---|---|
| `exact_lca` (1º export) | 3.469 | 1.757 | 1.616 | 96 | 58,0% | 1.342 |
| `coverage` + `seed_roots` (export refeito) | 3.808 | 670 | 2.449 | 689 | 49,5% | ~72 |

Com o modo novo, `denominar` passa a `sigla → Endurante` e `periodicidade` a `informação → periodicidade`.
HARD cai por construção: os HARD perdidos eram do tipo `entidade → entidade`. O que sobra de genérico vem
da hierarquia (crítica 1). Exemplos do export refeito: `contém` é `entidade → Endurante` (3.607/4.955) e
`definido em` é `Endurante → Objeto social não agentivo` (2.573/3.543).

### 5.6 Conclusão
O grafo é utilizável **como grafo de fatos com proveniência**: 64.679 fatos, cada ocorrência ligada à janela
de origem, e fusões de entidades com boa precisão aparente. **Não é utilizável como ontologia**: a taxonomia
e as restrições de domínio e imagem herdam a degeneração da hierarquia. As prioridades do §4 se confirmam:
- a hierarquia (item 6) é o que mais limita a qualidade final;
- o escopo temporal (item 1) aparece nas fusões duvidosas;
- menções compostas e numéricas (item 4) somam ~8 mil nós;
- falta o gold set (item 10) para transformar as leituras acima em medições.

## 6. Estado das recomendações (revisão 5, 8/12/2026)

Correções aplicadas no código após o laudo. **Nenhuma foi medida numa execução nova**: a confirmação fica para o
piloto (item 2). A suíte de testes passa (440 testes, unitários e de integração, após a revisão abaixo). Nada foi commitado.

| Item | Estado | O que mudou | Onde |
|---|---|---|---|
| 1. Escopo temporal | Feito | `--vigentes-only` sozinho tirava só 22 chunks: uma revisão substituída inteira não é marcada "revogado". Novo `--latest-revision-only` (inclui retificações `-retN`) seleciona exatamente as 55 revisões com `ultima_revisao_no_acervo: true`. Corpus vigente: **55 documentos e 718 janelas** (antes 153 e 2.922). A config `pt_aneel_rag.yaml` passou a apontar para ele (`output/pt_aneel_rag_vigente`) | `src/ontodisco/chunking/to_corpus.py` |
| 2. Piloto | Ferramenta pronta | `scripts/tools/pilot_checklist.py` dá PASS/FAIL para raízes da semente, maior raiz (tipos e entidades), clusters sem stitching e menções compostas/numéricas. No run de dez/2026 falha nos 5 itens (94,8% dos tipos e 96,9% das entidades sob `entidade bdgd`; 696 clusters sem stitching; 11,1% de menções ruins). O piloto em si não foi rodado | `scripts/tools/pilot_checklist.py`, README |
| 3. Chunking | Explicado; não há texto perdido | Os 4 casos são da checagem, não do chunker. M06 r06/r12 (1 caso cada) e M10 r00 (8 casos): o mesmo título repetido sob o mesmo pai ("CENTRAL GERADORA…", "Entidades relacionadas:") não gera transição de `hierarquia`, e a reconstrução não o reinsere. REN 1000: uma linha de sublinhados de formulário. A checagem agora classifica (`cabecalho_repetido`, `preenchimento`, `texto`), grava posição e `chunk_id` e loga a primeira divergência; os 4 saem com `sequencia_equivalente=true`. **Achado lateral:** no M10, o nome da entidade da BDGD ("Designação da Entidade: Subestação") não entra na `hierarquia`, então todas as listas "Entidades relacionadas" têm o mesmo breadcrumb | `src/ontodisco/chunking/fidelity.py` |
| 4. Menções compostas e valores | Feito | Prompt PT proíbe enumerações numa menção e manda valor com unidade e tipo de valor. O filtro rejeita enumerações antes do juiz (`groundedness_missing: enumeration`), preservando citações normativas. Literais tipados (`0.0578 [índice]`, `30 dias [prazo]`) não entram no dedup de entidades (`is_literal`) | `prompts/pt/prompt_1_…`, `filter_grounded_triplets.py`, `literals.py`, `entity_dedup.py` |
| 5. Limite do `claude -p` | Feito | A mensagem de limite vira `UsageLimitError`. O primeiro worker fecha um portão global e sonda a cada 10 min (máx. 6 h, configurável); os outros esperam, sem retentativas. Esgotado o teto, filtro e extração param sem gravar "sem checagem". Latência p50/p95 por modelo vai para `run_metadata.json`; `llm.cli_timeout` configurável (mantido 600 s até medir) | `utils/usage_gate.py`, `openai_utils.py` |
| 6. Hierarquia | Feito | Reprodução no checkpoint (`scripts/tools/diagnose_hierarchy.py`): as 4 raízes DOLCE foram enterradas a 9–11 níveis por **dois** caminhos, o regroup (`categoria ontológica`, `bem patrimonial`… são `type_h*`) e o child-check (`entidade` e `entidade bdgd`, tipos do corpus, adotaram a cadeia). Nós da semente agora têm posição fixa: fora do regroup, fora de child claims, sobrevivem ao `same_concept` e `_reparent` recusa movê-los. Na semente, `entidade bdgd` fica preso sob `Entidade de modelagem` (`aliases`) | `hierarchy_induction.py`, `configs/seeds/aneel_rag_pt.yaml` |
| 7. Sinônimos de tipo | Diagnóstico pronto, causa provável corrigida | Os sub-lotes de clusters grandes eram alfabéticos ("ato normativo" e "norma" caíam longe) e o stitch é pulado acima de 40 sobreviventes. Agora os sub-lotes seguem vizinhança de embedding. `type_canonicalization.probe_pairs` loga cosseno, cluster e veredicto dos pares do laudo por rodada. `aliases` na semente prendem `norma`/`documento normativo` sob Ato normativo e `agente regulado` sob Agente do setor elétrico | `dedup_base.py`, `pipeline.py`, semente |
| 8. Verificador | Feito | Resposta em lista simples aceita (o `AttributeError` da crítica 13 ainda existia, em `openai_utils.py`); formatos inválidos não derrubam mais o parse. Uma nova pergunta, com os erros apontados, só para membro em dois grupos, membro omitido, mais grupos que membros ou resposta fora do JSON. Nº de re-asks, corrigidos e tokens vão para o metadata | `openai_utils.py`, `dedup_base.py` |
| 9. Forma do texto do embedding | Medido; padrão mantido | `entity_canonicalization.embedding_text`. Probe ANEEL, mcontriever, entidades: `label_type` 9/10 pares (111 candidatos), `label_bracket` 9/10 (111), `label` sem tipo 7/10 (81). Nenhuma forma reduz os candidatos sem perder cobertura | `entity_dedup.py`, `calibrate_embedding_thresholds.py --entity-text` |
| 10. Gold set | Pendente | Exige anotação manual | — |
| 11. Reprodutibilidade e logs | Feito | `run_metadata.json` grava commit, branch e `dirty`, modelo, latência, pausas por limite e re-asks. `--resume` avisa se o modelo mudou. O filtro avisa quando o cache é de outro juiz. Fora de terminal, o tqdm vira uma linha INFO a cada 10%. Retentativas são WARNING; o preço do modelo é logado uma vez | `pipeline.py`, `logging_config.py`, `openai_utils.py`, `filter_grounded_triplets.py` |

**Não feito:** modelo por etapa dentro do pipeline (`llm.stage_models`). O pipeline usa um só modelo, e a troca
no meio do run agora gera aviso. O gold set (item 10) e o piloto continuam pendentes.

### 6.1 Revisão das correções (8/12/2026)

Três revisões independentes do código acima (hierarquia; dedup, verificador e limite; filtro, chunking e
metadata), com os achados conferidos no código e nos dados antes de corrigir.

| Achado | Gravidade | Correção |
|---|---|---|
| Limite de uso esgotado era engolido pelos `except Exception` do dedup (sub-lotes e stitch), da hierarquia (regroup, parent e child check) e dos métodos de LLM. Depois das 6 h, cada chamada falhava na hora e o run terminava "com sucesso", sem fusões e sem pais, com isso gravado no progresso | Grave | `UsageLimitError` é relançado em todos esses pontos; no dedup os futures pendentes são cancelados e nada vai ao cache de veredictos |
| A nova pergunta ao verificador comparava nº de linhas de erro: uma resposta de formato errado (1 linha) vencia uma resposta utilizável com 2, e todas as fusões se perdiam | Grave | `cluster_group_damage` conta candidatos afetados (formato inválido = todos); a nova resposta só vale se afetar menos. Membro repetido dentro do mesmo grupo não é mais "em dois grupos" |
| Filtro de enumerações: nas 44.218 menções do run, marcava 1.750 (4%), metade definições com oração após a vírgula ("demanda medida de injeção, em kW") | Importante | Regra estreitada: menção de até 12 palavras, itens de até 5, nenhum segmento iniciado por preposição/conector/particípio, sem núcleo com complemento ("dispositivos de comando, proteção…") ou com lista de adjetivos, sem citação (agora com REN, REH, PRODIST, Despacho…), sem nomes fixos (classe "Comercial, serviços e outras atividades", "Edificações, obras civis e benfeitorias"). Agora marca **123** menções; amostra de 50 classificada à mão: **48 enumerações reais (96%)**. Perda aceita: "conjugado motor x velocidade, …" (o substantivo "conjugado" parece particípio) |
| Checklist do piloto: raiz da semente que adotou tipo do corpus por alias ou plural saía "não encontrada" e passava como PASS | Importante | `diagnose` procura também por aliases e pela chave morfológica; raiz ausente é FAIL. Sem `hierarchy_induction.pkl` o checklist falha com mensagem; entidades sem tipo não contam como componente |
| Semente: alias que nomeia outro rótulo da semente dependia da ordem de leitura (podia criar raiz com pai ou laço `x → x`); fallback de plural adotava nó da semente; `aliases: norma` sem colchetes virava letras | Robustez | Alias que colide com rótulo da semente é ignorado com WARNING; fallback de plural recusa nó da semente e registra em `known_labels`; aresta com filho = pai recusada; alias escalar vira lista |
| Portão de limite: sonda que falhava por outro motivo reabria o portão e zerava o relógio, então o teto de 6 h podia nunca chegar; estado "esgotado" ficava no processo para sempre | Menor | O teto conta da 1ª pausa até uma chamada real dar certo; `reset()` no início de cada run |
| `--resume` só comparava o modelo com o `run_metadata.json`, que não existe após crash ou parada por limite | Menor | `llm_stamp.json` gravado no início de cada run; campo não registrado (metadata antigo) não gera aviso |
| `"414 [número da resolução]"` virava literal decimal | Menor | Tipo "número da/do <norma, módulo, processo…>" é identificador, não valor |
| Progresso do estágio C salvo antes do bypass de literais podia devolver o mesmo literal em duas entidades | Menor | Literais são retirados dos grupos restaurados antes de serem acrescentados |
| `latest_revision_ids` dependia da ordem do conjunto | Menor | Ordenado; WARNING para ids sem sufixo de revisão (exceto REN/REH) |
| Exemplo numérico do prompt PT sem `subject_type` e `qualifiers` | Menor | Exemplo no formato completo |

Checklist do piloto sobre o run de dez/2026 depois da revisão: continua reprovado nos 5 itens (as 4 raízes
DOLCE a 11 níveis sob `entidade bdgd`; 94,8% dos tipos; 96,9% das entidades; clusters sem stitching; 179
enumerações e 3.390 rótulos só número, 7,9%).

**Pendências conhecidas na revisão 5:** o contador de retentativas da extração (`_refine_attempt`,
`_prev_error`) é compartilhado entre os workers de `corpus_extraction` (pré-existente); a checagem de
fidelidade classifica como `cabecalho_repetido` um trecho perdido igual a qualquer título do documento;
um snapshot da hierarquia aceito no resume pode trazer uma semente desatualizada (há ERROR quando uma raiz
fica enterrada); um rótulo usado como raiz e como filho na semente ainda causa `KeyError` no log
(pré-existente). Todas foram corrigidas na revisão 6 (§6.2).

### 6.2 Revisão 6 (9/12/2026): pendências, modelo por etapa, gold set e piloto

| Item | Estado | O que mudou | Onde |
|---|---|---|---|
| Contador de retentativas | Corrigido | `_refine_attempt` e `_prev_error` passam a ser por thread (`threading.local`). Uma janela não conta mais as falhas de outra, nem recebe o erro dela no prompt. **Alcance:** só janelas sem `context`. No preset RAG todas têm contexto (as 395 do piloto e as do run de dezembro), e `extract_window` chama `get_completion` direto, sem esse contador e sem nova pergunta com o erro: lá uma resposta inválida vai para a passada de retentativa da janela | `openai_utils.py` |
| Nova pergunta com o erro (pré-existente) | Corrigido | Com `MAX_ATTEMPTS = 1`, `extract_triplets_from_text` devolvia `None` na 1ª falha, sem relançar: o `@retry` nunca repetia a pergunta com o erro no prompt, e a janela falhava. Agora a falha é relançada, a 2ª e a 3ª tentativas levam o erro anterior, e no fim o chamador recebe o erro original (`reraise`). `ontology_linked_extraction` mantém o grafo vazio por ensaio que falha, agora com ERROR no log | `openai_utils.py`, `ontology_linked_extraction.py` |
| `cabecalho_repetido` | Corrigido | Só vale numa fronteira de chunk, para um título que o chunk traz na `hierarquia` sem transição (`_boundary_headings`). O mesmo texto perdido no meio de um chunk é `texto`. Os 4 documentos do laudo continuam equivalentes com a regra nova | `fidelity.py` |
| Semente no resume | Corrigido | Impressão digital da semente no snapshot de progresso (snapshot de outra semente é descartado com WARNING) e em `hierarchy_induction.seed.json`, ao lado do checkpoint. No `--resume`, outra semente gera ERROR com o que apagar para refazer. A hierarquia não é recalculada sozinha, porque o `entity_dedup` e o `constraints` foram feitos sobre ela | `hierarchy_induction.py`, `pipeline.py` |
| Rótulo raiz e filho na semente | Corrigido | Vale a primeira posição, em qualquer ordem; as ocorrências seguintes só acrescentam filhos. Antes, o nó ficava em `pinned_roots` fora do `pool` (`KeyError`) | `hierarchy_induction.py` |
| Achado lateral do M10 | Corrigido | O `.md` não dá nível aos títulos sem número (todos nível 9), então "Entidades relacionadas:" substituía a entidade na `hierarquia`. Nos anexos da BDGD: grupo (Entidades Geográficas / Não Geográficas) > entidade > subtítulo. Num documento com blocos da BDGD, todo título sem número é entidade (ou entrada do dicionário do Anexo II) e fica no mesmo nível que os outros; "Entidades relacionadas:" fica um nível abaixo do título anterior. A linha curta antes de "Designação da Entidade:" ("Subestação") vira título. Na revisão, a 1ª versão aninhava cada entrada do Anexo II sob a anterior (`TARE > TGRUTEN`); corrigido, com teste. No M10 r00, os breadcrumbs com "Entidades relacionadas" passam de 2 para 23, nenhuma entrada fica sob outra, e M10 r00 e M06 r06 ficam com sequência idêntica. Exige refazer os chunks e o corpus. Resta um título falso no `.md` ("## UCBT; UCMT; UCAT; PIP", lista formatada como título), que é da fonte | `structure.py` |
| Modelo por etapa | Feito | `llm.stage_models` fixa o modelo de `relation_dedup`, `type_dedup`, `hierarchy_induction`, `entity_dedup`, `constraints`, `extraction` e `grounding_filter`. Chave desconhecida é erro. O pipeline cria um cliente por modelo. O `run_metadata.json` e o `llm_stamp.json` gravam o modelo de cada etapa, e o `--resume` avisa a etapa que mudou, inclusive num run antigo sem `stage_models` (todas as etapas no `model`). A chave de cache do filtro e do estado da extração usa o modelo da etapa | `pipeline.py`, `llm_client.py`, `corpus_extraction.py`, `filter_grounded_triplets.py` |
| Gold set | Ferramentas e amostras prontas; anotação pendente | `sample_merge_gold.py` sorteia fusões fáceis, fusões difíceis (Jaccard < 0,34) e entidades separadas vizinhas por embedding; `score_merge_gold.py` dá precisão e duplicatas perdidas por estrato, com IC de Wilson e estimativa sobre a população. Amostras em `data/gold/` (fora do git): passagens do corpus vigente para triplas e pares de fusão do run de dez/2026 | `scripts/eval/` |
| Piloto | Concluído; **reprovado** no checklist | A 1ª tentativa foi parada durante a extração, porque usava os chunks com o aninhamento errado do Anexo II. A 2ª terminou, com dois itens reprovados na fusão de entidades. Ver §6.3 | `configs/pt_aneel/pt_aneel_rag_pilot.yaml` |

A suíte passa (460 testes).

### 6.3 Piloto (9/12/2026)

**Escopo:** 10 documentos vigentes (REN 1000 e 1137; PRODIST M05, M06, M09 e M10; PRORET 2.1, 2.3, 6.1 e 8.1),
395 janelas, chunks refeitos com as correções da §6.2. Extração com `claude-sonnet-5-5`; filtro e pipeline com
`claude-haiku-5-5` (`configs/pt_aneel/pt_aneel_rag_pilot.yaml`). Checkpoints em `output/pt_aneel_rag_pilot/checkpoints/run_1/`;
logs, checklist e diagnóstico em `data/pilot/` (fora do git).

**Linha do tempo:**

| Etapa | Início → fim | Observação |
|---|---|---|
| Extração | 10:12 → 10:51 | 395 janelas, 25.440 triplas; custo nominal US$ 29,84 |
| Filtro de ancoragem | 10:51 → 11:12 | 23.908 aceitas, 1.532 rejeitadas (56 enumerações sem chamada ao juiz); US$ 1,31 |
| Relações e tipos | 11:12 → 11:27 | |
| Hierarquia | 11:27 → 15:03 | Interrompida às 14:18 por reinício do Windows Update (evento 1074, 14:23); retomada às 14:33 com `--resume` a partir do snapshot (faixa 8, lote 7 de 11). O snapshot e a impressão da semente funcionaram como esperado |
| Fusão de entidades | 15:03 → 21:08 | ~6 h de relógio, das quais 53 min com o notebook em espera (17:43 → 18:36; a chamada em curso estourou o tempo limite ao acordar e foi repetida) |
| Restrições | 21:08 → 21:17 | 370 chamadas para a direção das relações |

**Resultado:**

| Medida | Valor |
|---|---|
| Relações | 2.598 → 1.861 canônicas (redução de 28,4%) |
| Tipos | 991 canônicos, 188 sintetizados; 4 raízes da semente no topo |
| Hierarquia | 1.125 arestas (203 da semente, 658 de checagem de filhos, 264 de reagrupamento), 41 raízes, 21 órfãos (1,8%), profundidade média 4,6, máxima 18 |
| Entidades | 22.162 → 20.202 (redução de 8,8%); 803 valores tipados fora da fusão |
| Restrições | 1.730 (280 fortes, 1.192 fracas, 258 indicações); 21,7% com domínio ou imagem genéricos |
| LLM do pipeline | 5.071 chamadas ao Haiku, mediana 15 s, p95 28 s; nenhuma pausa por limite de uso; 57 reperguntas de cluster, 48 consertadas |

O `step_durations_seconds` e o custo por etapa do `run_metadata.json` cobrem só a parte retomada: a hierarquia
aparece com 30 min e US$ 0,33, quando levou ~3 h 20 min de execução (11:27 → 14:18 e 14:33 → 15:03).

**Checklist (`scripts/tools/pilot_checklist.py`): não aprovado.**

| Item | Resultado |
|---|---|
| Raízes da semente no topo | Passou |
| Maior raiz da hierarquia de tipos | Passou: Endurante com 39,8% dos tipos (448) |
| Maior componente do estágio C | **Reprovou:** 50,2% das 20.202 entidades sob Endurante. A costura dessa raiz foi um bloco único de 10.618 entidades: duas rodadas de ~28 min cada, a parte mais lenta do run |
| Clusters acima de `max_cluster_size` | **Reprovou:** 256 clusters cortados em sub-lotes, 249 sem costura entre eles. Duplicatas que caíram em sub-lotes diferentes não são fundidas, então a redução de 8,8% subestima as fusões possíveis |
| Menções compostas ou só número | Passou: 15 enumerações e 305 só número (1,6%) |

**Leitura:**

- A fusão de entidades é o gargalo: ~5 h efetivas em 10 documentos, contra ~3 h da hierarquia e 9 min das
  restrições. No fim ela anda devagar porque restam muitos grupos pequenos (2 a 20 entidades), cada um com
  pelo menos uma chamada de 5 a 15 s. No corpus completo, a costura sob Endurante cresce com o número de
  entidades e precisa ser particionada antes da execução completa (por exemplo, pelos filhos diretos de
  Endurante, em vez da raiz).
- Os dois itens reprovados têm a mesma origem: um nível com muitas entidades e o limite de 40 por cluster.
  Ficam como pendência para a próxima revisão; a execução completa não deve começar antes.
- Robustez: o reinício e a espera do notebook não corromperam nada. A execução completa deve rodar com a
  máquina na tomada, sem suspensão e com as atualizações do Windows adiadas.
- Uma frase em prosa de uma resposta do LLM ("Ao analisar, vou tratar…") saiu no `pipeline.log` (linha 4900).
  Não afeta o resultado.
- O `run_metadata.json` registra o branch `feat/triplas-normativas` (commit `09df7db`, 13 arquivos alterados):
  o branch foi trocado durante o piloto. O código das §6.2 vale para esse estado da árvore.
