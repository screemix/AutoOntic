# AutoOntic: descrição da versão atual

> **Base deste retrato:** árvore de trabalho do branch `dev` em 2026-12-05, incluindo mudanças não commitadas e arquivos não rastreados. O último commit é `cd0a9a6` ("enforced use of Russian lang in extraction prompt", de 2026-11-30). Desde ele, 22 arquivos rastreados foram modificados (+1145 / −527) e dezenas de arquivos novos foram criados.
>
> Arquivos ou partes marcados com *(não commitado)* existem só na árvore de trabalho.
> As referências seguem o formato `arquivo:linha`, relativo à raiz do repositório.

---

## 1. Resumo

O AutoOntic (pacote Python `src/ontodisco/`) **induz uma ontologia e um vocabulário canônico de entidades a partir de triplas tipadas extraídas de texto**. O pipeline recebe triplas abertas (`sujeito`, `tipo do sujeito`, `relação`, `objeto`, `tipo do objeto`, mais qualificadores opcionais) e produz:

- relações canônicas, com os nomes sinônimos fundidos;
- tipos canônicos organizados numa **hierarquia de classes** (uma floresta `subClassOf`), opcionalmente ancorada em sementes como DOLCE, Wikidata, UMLS ou o domínio ANEEL;
- entidades canônicas, cada uma com classe primária;
- **restrições de domínio e alcance** (domain/range) por relação, graduadas em HARD, SOFT ou HINT.

O princípio que se repete em todas as etapas: **embeddings locais propõem candidatos** (clusters HDBSCAN sobre similaridade de cosseno) e **um LLM verifica cada fusão ou cada aresta da hierarquia**. Um cluster que não foi verificado nunca é fundido.

O método está descrito no artigo em `paper/acl_latex.tex` (*"AutoOntic: Automatic Ontology Induction from Text for Knowledge Graph Construction"*, formato ACL). A avaliação intrínseca usa o Text2KGBench (Wikidata-TekGen e DBpedia-WebNLG) e a extrínseca usa o MINE. Os resultados do artigo valem só para inglês.

Desde o último commit, a versão atual acrescentou, entre outras coisas:

- **suporte completo a português**, com prompts, normalização morfológica, sementes e literais tipados;
- **extração de documentos com retomada**, por janelas com contexto e estado em SQLite;
- os provedores de LLM **Anthropic** e **`claude_cli`**;
- um **fluxo ponta a ponta para normas da ANEEL**: PDF → corpus → triplas → filtro de fundamentação → ontologia → TTL/Cypher;
- uma **auditoria de chunking regulatório** e um viewer Streamlit ampliado.

---

## 2. Arquitetura geral

```mermaid
flowchart LR
    subgraph Entrada
        PDF[PDFs / textos] -->|src/ontodisco/corpus/pdf_to_corpus.py| DOCS["docs JSON<br/>{id, topic, content}"]
        PDF -->|"regulatory_chunking<br/>+ to_corpus (opcional)"| SDOCS["docs JSON<br/>{id, topic, content, windows}"]
    end
    SDOCS -->|"extract_triplets.py<br/>(janelas estruturais)"| RAW
    DOCS -->|"extract_triplets.py<br/>(corpus_extraction)"| RAW[triplas brutas JSONL]
    RAW -->|filter_grounded_triplets.py| TRIP[triplas fundamentadas JSONL]

    subgraph PIPE[Pipeline ontodisco]
        direction TB
        R[relation_dedup] --> T[type_dedup]
        T --> B1[ponte: update_relation_type_map]
        B1 --> H[hierarchy_induction]
        H --> B2[ponte: tipos sintetizados]
        B2 --> E[entity_dedup]
        E --> C[constraints]
    end

    TRIP -->|"python -m src.ontodisco.core.pipeline"| PIPE
    PIPE --> CK[(checkpoints/run_N/*.pkl<br/>run_metadata.json)]
    CK -->|export_kg_formats.py| OUT[ontology.ttl<br/>graph.cypher]
    CK -->|export_refined_triplets.py| REF[refined_triplets.jsonl]
    CK -->|streamlit run apps/webapp/app.py| VIEW[Viewer / Ontology Lab]
```

### Layout do repositório

| Caminho | Conteúdo |
|---|---|
| `src/ontodisco/` | Biblioteca: `core/` (pipeline, proveniência, checkpoints), `dedup/`, `hierarchy/`, `normative/`, `corpus/`, `chunking/` (+ `chunking/audit/`), `graph/`, `metrics/`, `llm/`, `prompts/` (`en/`, `pt/`, `ru/`); `paths.py` (raízes de I/O) e `logging_config.py` |
| `apps/webapp/` | Visualizador Streamlit e Ontology Lab (lê `output/runs/`) |
| `configs/` | `experiments/`, `pt_aneel/`, `eval/` e `seeds/`; caminhos relativos à raiz do repositório |
| `scripts/` | CLIs finos: `benchmarks/`, `eval/`, `export/`, `tools/` |
| `resources/` | Gold e baselines curados (versionados; atualizados só por cópia deliberada) |
| `tests/` | Testes unitários, de integração e de regressão, mais fixtures |
| `docs/` | `reports/`, `paper/` (artigo ACL e figuras), `demo/index.html` (demonstração animada, pt-BR) |
| `data/` *(ignorado)* | `raw/` (PDFs ANEEL, downloads de benchmark), `interim/<corpus>/`, `processed/<corpus>/`, `annotation/` |
| `output/` *(ignorado)* | `runs/<família>/checkpoints/run_N/`, `eval/`, `audit/<corpus>/` |
| `logs/`, `.cache/` *(ignorados)* | `logs/<corpus>/<etapa>.log` (opção `--log`); modelos salvos à mão |

**Como instalar e importar:** `pip install -e .[dev]` na raiz instala `src.ontodisco` e `apps.webapp`, importáveis de qualquer diretório, sem edições de `sys.path`; os scripts rodam da raiz como `python -m scripts.<grupo>.<módulo>`. O `pyproject.toml` declara a versão (0.1.0), as dependências (`requirements.txt`) e o extra `dev` (`requirements-dev.txt`). Checkpoints gravados antes da divisão em subpacotes carregam pelo mapa de nomes antigos de `src/ontodisco/_legacy.py`.

---

## 3. Entrada e configuração

### 3.1 Formato das triplas

`load_triplets` (`src/ontodisco/core/pipeline.py:226`) lê um JSONL com um objeto por linha:

```json
{"subject": "Distribuidora", "subject_type": "agente", "relation": "deve informar",
 "object": "consumidor", "object_type": "pessoa",
 "qualifiers": [{"relation": "prazo", "object": "30 dias", "object_type": "prazo"}],
 "source_essay_id": "ren_1000_2021_consolidada", "source_char_start": 1200, "...": "..."}
```

Os cinco campos principais são obrigatórios. `qualifiers` é opcional. Campos extras de proveniência (`source_*`, `groundedness`) passam adiante sem alteração.

### 3.2 Dataclasses de configuração

`load_config` (`pipeline.py:201`) converte o YAML em dataclasses. Chaves desconhecidas só geram um aviso no log.

| Dataclass | Linha | Campos principais (default) |
|---|---|---|
| `LLMConfig` | `pipeline.py:106` | `model="gpt-4o-mini"`, `provider="openai"` (aceita `anthropic` ou `claude_cli`), `effort=None`, `cli_path=None`, `api_key_env="OPENAI_API_KEY"`, `base_url="https://api.openai.com/v1"`, `proxy_key_env=None` |
| `EmbeddingConfig` | `:119` | `contriever_model="facebook/contriever"`, `device=None`, `embed_batch_size=64`, `pooling=None`, `prefix=None` |
| `ExtractionConfig` *(não commitado)* | `:128` | `max_chars=0` (≤0 desliga as janelas), `overlap_chars=400`, `max_parallel_workers=1`. Só os scripts de extração leem esta seção. |
| `TypeCanonicalizationConfig` | `:139` | `hac_threshold=0.75`, `relation_context_top_k=5`, `max_merge_rounds=5`, `max_parallel_workers=8`, `max_cluster_size=40`, `min_round_reduction=0.0` |
| `RelationCanonicalizationConfig` | `:151` | `similarity_threshold=0.75`, rodadas, workers, `max_cluster_size` e `min_round_reduction` iguais aos de tipos |
| `EntityCanonicalizationConfig` | `:160` | `similarity_threshold=0.85`, demais campos iguais |
| `HierarchyConfig` | `hierarchy_induction.py:159` | Ver §4.4 |
| `ConstraintConfig` | `constraints.py:95` | `hard_threshold=0.90`, `soft_threshold=0.50`, `hint_threshold=0.20`, `min_support_for_hard=3` |
| `PipelineConfig` | `pipeline.py:169` | `corpus_id`, `input_path`, `output_dir="./output"`, `include_qualifiers=True`, `language="en"`, mais as subseções acima |

> **Atenção aos defaults duplicados:** `deduplicate_relations` e `deduplicate_types` têm default 0.85 na própria função, mas o pipeline sempre passa o valor do config (0.75 por padrão). Para quem usa o pipeline, vale o config.

### 3.3 Sementes (seed roots)

`load_seed_roots` (`pipeline.py:239`) aceita uma lista YAML ou um mapeamento com `seed_roots:`. Cada nó é um rótulo ou `{label, description, children}`. Duas extensões *(não commitadas)*:

- `extends: <arquivo>` carrega uma árvore-pai, com detecção de ciclos;
- `attach: [{under: <rótulo>, children: [...]}]` enxerta filhos sob um nó já existente. A busca é por rótulo normalizado, e um alvo desconhecido gera erro.

Um exemplo é `configs/seeds/aneel_pt.yaml`, que estende `dolce_pt.yaml` com as classes do domínio ANEEL.

---

## 4. O pipeline, etapa por etapa

A ordem está em `STEP_NAMES` (`pipeline.py:96`) e a orquestração em `run_pipeline` (`pipeline.py:429`). A docstring do módulo (`pipeline.py:1-56`) explica a ordem:

- tipos dependem do contexto de relações;
- entidades dependem de tipos canônicos e da hierarquia;
- restrições dependem de relações resolvidas e da hierarquia.

### 4.1 `relation_dedup` (`src/ontodisco/dedup/relation_dedup.py`)

- **Coleta:** `collect_relation_surface_forms` (`:61`) junta as relações das triplas principais e, se `include_qualifiers` estiver ligado, as dos qualificadores.
- **Assinatura de tipos:** registra, para cada relação, os tipos brutos de sujeito e de objeto. Nos qualificadores só entra o tipo do objeto.
- **Fusão:** `deduplicate_relations` (`:102`) chama `deduplicate_with_rounds` com `surface_form_type="relation"` (prompt `cluster_relations`). Os IDs ficam `rel_00000`.
- **Saída:** `RelationDeduplicationResult`, com `CanonicalRelation.subject_types` e `object_types`. Checkpoint: `relation_dedup.pkl`.

### 4.2 `type_dedup` (`src/ontodisco/dedup/type_dedup.py`)

- `deduplicate_types` (`:84`) segue o mesmo motor, com `surface_form_type="entity_type"` (prompt `cluster_entity_types`) e IDs `type_0000`.
- **Contexto relacional:** cada candidato recebe um `member_context` montado a partir de perfis PPMI de relações (`relation_context.py`), no formato *"often appears with: r1, r2…"* com os top-k = `relation_context_top_k`. Isso ajuda o LLM a distinguir homônimos.
- Checkpoint: `type_dedup.pkl`.

### 4.3 Ponte: `update_relation_type_map`

`relation_dedup.py:255` troca, em cada relação, os rótulos brutos de tipo pelos IDs de tipo canônicos. Como a operação não é idempotente, ela **não tem checkpoint**: é sempre recalculada a partir do `relation_dedup.pkl` bruto.

### 4.4 `hierarchy_induction` (`src/ontodisco/hierarchy/hierarchy_induction.py`)

A hierarquia é construída de cima para baixo por `induce_hierarchy` (`:1274`). A estrutura resultante é uma floresta: cada tipo tem no máximo um pai.

**Parâmetros de `HierarchyConfig` (`:159`):**

| Campo | Default | Papel |
|---|---|---|
| `skip` | False | Ablação: hierarquia plana |
| `relation_signature_weighting` | `"ppmi"` | Pesos do perfil relacional (`ppmi`, `tfidf` ou `raw`) |
| `seed_roots` / `seed_roots_path` | `[]` / None | Árvore de sementes |
| `weeds_containment_threshold` | 0.75 | Limiar de precisão de Weeds para contar in-degree |
| `priority_band_tolerance` | 10 | Largura de cada faixa de prioridade |
| `candidate_batch_size` | 30 | Maior número de candidatos que o LLM vê num nível; acima disso o nível é reagrupado |
| `max_regroup_input` / `max_regroup_rounds` | 90 / 3 | Limites do reagrupamento |
| `label_collision_threshold` | 0.90 | Similaridade a partir da qual um pai proposto reutiliza um rótulo existente |
| `max_child_claim_share` | 0.6 | Rejeita reivindicações de filhos que cubram mais de 60% dos candidatos (e mais de 3) |
| `min_type_support` | 1 | Tipos com suporte menor são adiados |
| `max_depth` | 15 | Profundidade máxima; `None` = ilimitada |
| `context_max_examples` / `context_max_subclasses` | 10 / 5 | Exemplos do corpus e subclasses mostrados ao LLM |
| `max_parallel_workers` | 8 | Threads a partir da faixa 2 |
| `progress_slice_size` *(não commitado)* | 50 | Quantos nós entre um snapshot de progresso e o próximo |

**Algoritmo:**

1. **Pool inicial** (`_initial_pool`): cada tipo canônico vira um nó com seu perfil PPMI de relações. Tipos abaixo de `min_type_support` vão para `deferred_low_support`.
2. **Sementes** (`_apply_seed_roots`):
   - Cada rótulo de semente é casado com um tipo existente pelo rótulo normalizado. Em português há um fallback pela `morph_key` estrita, aceito só quando o casamento é único.
   - Sementes sem tipo correspondente viram nós `type_seed0000`, cuja definição é a `description` da semente.
   - Raízes semeadas ficam fixas e servem de candidatas. Filhos semeados entram com arestas confiáveis (`is_seed=True`).
3. **Faixas de prioridade:**
   - Para cada par de nós com relações em comum, calcula-se a precisão de Weeds; o nó mais geral ganha in-degree.
   - Os nós são ordenados por in-degree e agrupados em faixas. Sem sementes, a primeira faixa acaba descobrindo as raízes.
4. **Colocação de cada nó** (`_place_node`). Em cada nível, os candidatos são as raízes ou os filhos da âncora atual.
   - **Reagrupamento:** se o nível tem mais de `candidate_batch_size` candidatos, o LLM propõe grupos (`hierarchy_regroup`). Cada grupo recebe um pai: reaproveitado por rótulo exato, reaproveitado por colisão de embedding ou criado como novo `type_h0000`.
   - **Verificação de pai** (`hierarchy_parent_check`): se o LLM aponta um pai, o nó desce para ele. Se aponta `same_concept`, os nós são fundidos.
   - **Verificação de filhos** (`hierarchy_child_check`), só quando não há pai: o nó pode "adotar" candidatos, com proteção contra ciclos e contra reivindicações amplas demais.
   - **Nenhum dos dois:** o nó vira filho da âncora ou uma nova raiz. Se atingiu `max_depth`, vai para `unresolved_children`.
5. **Contexto mostrado ao LLM:** a definição do tipo, até 10 nomes reais de entidades do corpus e até 5 subclasses já colocadas. O perfil relacional não é mostrado, de propósito.
6. **Concorrência:** a faixa 1 roda em sequência. Da faixa 2 em diante há um pool de threads, com um lock por âncora e locks no contador de IDs, nos rótulos conhecidos e nos embeddings.
7. **Snapshots de progresso** *(não commitado)*: a cada `progress_slice_size` nós, o estado é salvo em `hierarchy_induction.progress.pkl`. O snapshot só é reaproveitado se o plano de faixas for idêntico.

**Saída:** `HierarchyInductionResult`, que contém:

- `hierarchy`: um `TypeHierarchy` com `edges`, `children`, `parents` e `roots`;
- `synthesized_types`;
- `unresolved_children`;
- `deferred_low_support`.

Checkpoint: `hierarchy_induction.pkl`. Com `skip: true`, o resultado vem de `flat_hierarchy_result`.

Funções auxiliares usadas pelas etapas seguintes: `ancestor_path` (`:1507`) e `lowest_common_ancestor` (`:1525`).

### 4.5 Ponte: tipos sintetizados

`_merge_synthesized_types_into_vocab` (`pipeline.py:645`) adiciona ao vocabulário de tipos os pais criados durante a indução (`type_h…`, `type_seed…`), sem sobrescrever entradas já existentes.

### 4.6 `entity_dedup` (`src/ontodisco/dedup/entity_dedup.py`)

- **Rótulo composto:** cada menção vira `"nome [rótulo do tipo canônico]"`.
- **Gate rígido pelo pai imediato:** as menções são particionadas pelo pai do tipo, ou pelo próprio tipo se ele for raiz. Partições diferentes nunca se comparam.
- **Estágio A:** rodadas de fusão dentro de cada tipo exato.
- **Estágio B:** os sobreviventes do estágio A são comparados entre tipos irmãos. Strings idênticas recebem sufixos `#n`, para que só se fundam com decisão do LLM.
- **Estágio C** (`_reconcile_cross_type_entities`, `:706`):
  - reconcilia entidades dentro de cada árvore de raiz, nunca entre árvores desconectadas;
  - grupos grandes são divididos ao longo da árvore em buckets de até `max_cluster_size`;
  - nomes idênticos vão direto à verificação por LLM, e o restante passa por rodadas de embedding;
  - uma costura final é feita entre buckets.
- **Atribuição de classe:** `CanonicalEntity.type_ids` é a união dos tipos de todas as menções fundidas, e `primary_type_id` é o LCA desses tipos na hierarquia. IDs: `ent_00000`.
- Checkpoint: `entity_dedup.pkl`. O progresso parcial fica em `entity_dedup.progress.pkl` *(não commitado)*.

### 4.7 `constraints` (`src/ontodisco/hierarchy/constraints.py`)

`induce_constraints` (`:314`) devolve `(constraints, direction_by_relation)`:

1. **Resolução:** cada tripla principal vira `(relation_id, tipo_sujeito, tipo_objeto)`. Os qualificadores não entram.
2. **Direção da relação:**
   - Para relações com mais de uma forma de superfície, o LLM (`relation_direction`) classifica cada forma como `forward`, `inverted` ou `unknown`.
   - Formas invertidas têm sujeito e objeto trocados.
   - **Mudança atual:** ocorrências com direção `unknown` são **excluídas**. Antes eram tratadas como `forward`.
3. **Generalização:** domínio e alcance são o LCA dos tipos observados. Sem ancestral comum, os tipos são particionados por árvore. O suporte é contado sobre os pares reais (domínio, alcance) de cada tripla.
4. **Graduação:** `pca_confidence = support / total`.
   - HARD: confiança ≥ 0.90 e suporte ≥ 3. Com suporte menor, cai para SOFT.
   - SOFT: ≥ 0.50.
   - HINT: ≥ 0.20.
   - O restante é descartado.

Checkpoints: `constraints.pkl`, que também marca a etapa como concluída, e `relation_directions.pkl` *(não commitado)*.

---

## 5. Motor de deduplicação compartilhado (`src/ontodisco/dedup/dedup_base.py`)

Relações, tipos e entidades usam o mesmo motor:

- **Normalização** (`normalize_label`, `:222`): NFKC, minúsculas e espaços colapsados.
- **Chave morfológica PT** (`morph_key`, `:266`) *(não commitado)*:
  - remove acentos e singulariza cada palavra;
  - `merge_clusters_by_morph_key` (`:283`) une, antes da verificação por LLM, clusters candidatos que compartilham a chave;
  - vale só para `language: pt`, e só em relações e tipos.
- **Embedding** (`ContrieverEmbedder`, `:109`):
  - qualquer encoder do Hugging Face;
  - truncamento em 512 tokens e normalização L2;
  - tenta `safetensors` primeiro e cai para `.bin`.
- **Clustering** (`cluster_hdbscan`, `:330`):
  - HDBSCAN sobre uma matriz de distância de cosseno, com `cluster_selection_epsilon = 1 − limiar`, `min_cluster_size=2` e `min_samples=1`;
  - pontos de ruído viram singletons.
- **Verificação por LLM** (`verify_clusters_with_llm`, `:537`):
  - cada cluster com mais de um membro vai ao LLM, em paralelo;
  - clusters maiores que `max_cluster_size` são ordenados, divididos em pedaços e verificados por partes, com uma chamada extra de "costura" entre os rótulos resultantes;
  - respostas inválidas mantêm todos os membros separados.
- **Cache de veredictos** *(não commitado)*: guardado por verificador e indexado por (tipo, membros, contexto). Um cluster já julgado não é perguntado de novo nas rodadas seguintes.
- **Rodadas de fusão** (`deduplicate_with_rounds`, `:1038`):
  - a cada rodada, re-embeda, re-agrupa e re-verifica o pool de rótulos canônicos;
  - para quando não há candidatos, quando o pool não encolhe, quando a redução fica abaixo de `min_round_reduction` *(não commitado)* ou quando atinge `max_merge_rounds`.

---

## 6. LLMs e embeddings

### 6.1 Provedores (`src/ontodisco/llm/openai_utils.py`, classe `LLMTripletExtractor`, `:76`)

| `provider` | Como chama | Credenciais |
|---|---|---|
| `openai` | `openai.OpenAI(api_key, base_url)`, `temperature=0`, proxy httpx opcional | Variável indicada em `api_key_env` (obrigatória) |
| `anthropic` *(não commitado)* | `client.beta.messages.create`, `max_tokens=16000`, beta `server-side-fallback`, `effort` opcional; falha se `stop_reason=="refusal"` | `ANTHROPIC_API_KEY` ou login do SDK (opcional) |
| `claude_cli` *(não commitado)* | Um subprocesso `claude -p --output-format json` por chamada, sem ferramentas, MCP, configurações nem persistência de sessão; timeout de 600 s | Conta logada no `claude` (sem chave). O binário vem de `llm.cli_path`, `CLAUDE_CODE_EXECPATH` ou do PATH |

`llm_client_kwargs` (`src/ontodisco/llm/llm_client.py`, *não commitado*) monta os argumentos do cliente a partir de `LLMConfig`. O `.env` é carregado por `python-dotenv`.

**Retries:** `get_completion` tenta até 5 vezes, com backoff exponencial aleatório de no máximo 60 s. A extração usa `MAX_ATTEMPTS = 1` (`openai_utils.py:34`) e faz as novas tentativas no nível de passada de `corpus_extraction` (ver §8).

**Custo:** a tabela `MODEL_PRICES` (`openai_utils.py:79-97`) traz o preço em USD por milhão de tokens. Ela cobre GPT-4o/4o-mini/4.1, Llama-3.3-70B, Qwen3, gpt-oss e *(não commitado)* claude-opus/sonnet/haiku-5-5. Um modelo que não está na tabela custa 0 e gera um log de erro. O uso é acumulado sob lock e aparece por etapa no `run_metadata.json`.

### 6.2 Prompts por idioma

`resolve_system_prompt_paths_for_language` (`openai_utils.py:59`) procura `prompts/<idioma>/<arquivo>` e, se o arquivo não existir, usa `prompts/en/<arquivo>` com um aviso.

| Idioma | Arquivos | Observação |
|---|---|---|
| `en` | 17 | Conjunto completo |
| `pt` *(não commitado)* | 17 | Conjunto completo; pede rótulos "em português, no lema e no singular" |
| `ru` | 8 | Clusterização, hierarquia, extração e direção; os outros 9 usam o fallback em inglês |

Prompts por tarefa:

- extração: `prompt_1_with_types_and_qualifiers`;
- clusterização: `cluster_relations`, `cluster_entity_types`, `cluster_entity_names`;
- hierarquia: `hierarchy_parent_check`, `hierarchy_child_check`, `hierarchy_regroup`;
- direção de relação: `relation_direction`;
- avaliação: `triple_match`, `type_compare`, `gold_triple_groundedness`, `extraction_groundedness` *(não commitado)*;
- QA: `question_entity_extraction`, `question_entity_ranker`, `qa_answer`;
- extração ligada a ontologia: `link_entity_type`, `link_relation`.

### 6.3 Famílias de embedding (`EMBEDDING_FAMILIES`, `dedup_base.py:80`)

| Modelo contém | Pooling | Prefixo |
|---|---|---|
| `frida` | cls | `"paraphrase: "` |
| `bge-m3`, `gte-multilingual` | cls | — |
| `multilingual-e5-large-instruct` | mean | instrução |
| `e5-` | mean | `"query: "` |
| `qwen3-embedding` | last_token | instrução |
| outros (Contriever, mContriever…) | mean | — |

`embedding.pooling` e `embedding.prefix` no config sobrepõem esses padrões.

---

## 7. Checkpoints, retomada e metadados

- **Pasta de execução:** cada execução nova cria `output_dir/checkpoints/run_<n>/`. Com `--resume`, a pasta de número mais alto é continuada e as etapas que já têm `.pkl` são puladas.
- **Escrita atômica e segurança** *(não commitado)*: os checkpoints são gravados num arquivo temporário e depois renomeados. A escolha do número da execução tolera corridas entre processos.

| Arquivo | Conteúdo |
|---|---|
| `relation_dedup.pkl` | `RelationDeduplicationResult` bruto |
| `type_dedup.pkl` | `TypeDeduplicationResult` |
| `hierarchy_induction.pkl` | `HierarchyInductionResult` |
| `entity_dedup.pkl` | `EntityDeduplicationResult` |
| `constraints.pkl` | `list[RelationConstraint]` |
| `relation_directions.pkl` *(não commitado)* | `{relation_id: {forma: forward/inverted/unknown}}` |
| `run_uuid.pkl` *(não commitado)* | UUID da execução |
| `*.progress.pkl` *(não commitado)* | Progresso parcial da hierarquia e das entidades, apagado quando a etapa termina |
| `run_metadata.json` | Ver abaixo |

**`run_metadata.json`** (`_write_run_metadata`, `pipeline.py:725`) é reescrito a cada invocação e contém:

- `run_id`, horários e `corpus_id`;
- contagens de triplas, relações, tipos, tipos sintetizados, arestas, raízes, entidades e restrições (inclusive por nível);
- duração e uso de tokens/custo por etapa;
- `quality_metrics`;
- o `config` completo, com a semente já resolvida. Só o nome da variável de ambiente é guardado, nunca a chave.

**Métricas** (`src/ontodisco/metrics/quality_metrics.py`, `compute_metrics`, `:205`), calculadas sem LLM:

- **hierarquia:** nós, arestas, raízes, órfãos, profundidade máxima e média, tipos sintetizados, adiados;
- **vocabulários:** redução e itens nunca fundidos;
- **restrições:** contagem por nível e HARD com suporte menor que 3.

O CLI (`python -m src.ontodisco.metrics.quality_metrics --run-dir ...`) ainda acrescenta métricas de grafo (`--graph`) e sinônimos residuais medidos por embedding.

---

## 8. Extração de documentos *(não commitado)*

### 8.1 Janelas (`src/ontodisco/core/text_chunk.py`)

`iter_chunks(text, max_chars, overlap)` gera objetos `TextChunk(start, context, body)`:

- O orçamento de cada janela inclui o contexto à esquerda, limitado a `max_chars // 2`.
- Os cortes preferem, nesta ordem, parágrafo, fim de frase e espaço.
- Só o `body` conta como evidência. Os bodies são disjuntos e, juntos, reconstroem o texto exato.

> **Os dois chunkers do repositório.** As janelas desta seção **não são** os chunks estruturais do §9.4.
>
> | | `text_chunk.py` (extração de triplas) | `src/ontodisco/chunking/` (RAG) |
> |---|---|---|
> | Unidade de medida | Caracteres (`max_chars`, ex.: 6000 ≈ 1.500 tokens) | Tokens do tokenizer do mContriever (≤ 512) |
> | Onde corta | Parágrafo → frase → espaço, sem conhecer a estrutura da norma | Dispositivo: artigo, §, inciso, alínea, item, tabela |
> | Contexto | Os últimos ≤ `overlap` caracteres do texto anterior | Enunciados dos dispositivos ancestrais (caput, § ou item pai), sem truncar |
> | Metadados | Só offsets e `source_chunk_id` | Ato, número, ano, versão, hierarquia, dispositivo, vigência, páginas, remissões |
> | Usado por | `corpus_extraction` → triplas → pipeline (modo padrão) | RAG; e, opcionalmente, `corpus_extraction` via `to_corpus` (modo estrutural, §9.4.1) |
>
> No modo padrão, uma janela pode cortar um artigo ao meio ou juntar o fim de um com o começo de outro. É isso que os critérios C1–C3 da auditoria medem. O modo estrutural (§9.4.1) resolve isso: as janelas de extração passam a ser grupos de chunks inteiros. O `regulatory_chunking` também reutiliza `iter_chunks` como fallback para texto sem estrutura.

### 8.2 Extração retomável (`src/ontodisco/corpus/corpus_extraction.py`)

- **Entrada:** um array JSON `{id, topic, content}`, recebido via `scripts/benchmarks/mine/extract_triplets.py` (genérico) ou `scripts/benchmarks/bie/extract_triplets.py`.
- **Envio ao LLM:** sem contexto, o texto vai direto ao prompt de extração. Com contexto, a mensagem leva JSON `{"Context", "Text"}` e uma instrução adicional.
- **Validação estrita** (`parse_response`, `:56`): espera `{"triplets": [...]}` com os cinco campos não vazios. Qualquer erro invalida a janela inteira.
- **Estado:** um sidecar SQLite `<output>.state.sqlite3`, com assinatura de configuração (janelas, idioma, modelo) e hash por documento. Se o config ou um documento mudar, a execução recusa continuar.
- **Paralelismo e publicação** (`extract_documents`, `:169`): pool de threads, `--retry-passes` (2 por padrão) e publicação atômica do JSONL. Exit code 1 indica janelas incompletas; basta rodar o mesmo comando de novo.
- **Proveniência:** cada tripla leva `source_essay_id`, `source_chunk_id` (`"doc::idx"`), `source_char_start/end` e `source_context_start`.
- **Janelas prontas (modo estrutural):** um `Document` pode trazer `windows` (`Window` = `TextChunk` + `meta`). Elas substituem `iter_chunks`, e `max_chars`/`overlap` são ignorados. As janelas são validadas (ordenadas, disjuntas, `body` igual ao trecho do texto). O contexto não é um trecho da fonte: ele sai literalmente em `source_window_context`, e `source_context_start = source_char_start`. Cada chave de `meta` vira `source_<chave>` em todas as triplas da janela. A assinatura do estado muda para `structural-v1`, então não dá para retomar um modo com o estado do outro. O driver `mine_benchmark/extract_triplets.py` usa esse modo sozinho quando o registro JSON tem `windows`.
- **Legado:** `--trust-legacy` importa um JSONL antigo, sem sidecar, como documentos já concluídos.

### 8.3 Filtro de fundamentação (`scripts/export/filter_grounded_triplets.py`)

- Reconstrói a janela de origem de cada tripla a partir dos offsets.
- Pergunta a um LLM juiz (`extraction_groundedness`) se cada fato é sustentado pelo trecho, com até 30 fatos por chamada.
- **Saídas:**
  - `--output` recebe as triplas fundamentadas, mais as não verificadas, a menos que se use `--drop-unchecked`;
  - `<output>.rejected.jsonl` recebe as rejeitadas, com o motivo em `groundedness_missing`.
- **Cache:** `<output>.groundedness-cache.jsonl`, indexado por janela, fatos, provedor, modelo, idioma e hash do prompt.

---

## 9. Português e o fluxo ANEEL *(não commitado)*

### 9.1 Presets e sementes

| Arquivo | Conteúdo |
|---|---|
| `configs/pt_aneel/pt.yaml` | `language: pt`, `gpt-4o-mini` (OpenAI), `facebook/mcontriever`, semente DOLCE-pt, janelas 6000/400, limiares 0.90 (relações), 0.80 (tipos), 0.63 (entidades) |
| `configs/pt_aneel/pt_aneel.yaml` | Corpus ANEEL; `provider: claude_cli`, `claude-sonnet-5-5`; mcontriever; semente `aneel_pt.yaml`; 12 workers por etapa; `max_merge_rounds: 3` nas entidades; hierarquia com `candidate_batch_size: 40`, `label_collision_threshold: 0.95`, `max_depth: 20` |
| `configs/seeds/dolce_pt.yaml` | Quatro raízes DOLCE (Endurante, Perdurante, Qualidade, Abstrato), com descrições |
| `configs/seeds/aneel_pt.yaml` | Estende DOLCE-pt com classes de PRODIST, PRORET e REN 1000 (distribuidora, unidade consumidora, indicador, prazo, tarifa…), com definições do glossário |

O cabeçalho de `pt_aneel.yaml` registra que todos os encoders foram fracos no vocabulário ANEEL e que os limiares ainda são os genéricos de `pt.yaml`.

### 9.2 Componentes específicos

- **Calibração:** `scripts/tools/calibrate_embedding_thresholds.py` mede a qualidade dos pares candidatos do HDBSCAN em pools de calibração e de holdout. Os probes estão em `tests/fixtures/pt_embedding_probe.json` e `pt_aneel_embedding_probe.json`.
- **Literais tipados:** `src/ontodisco/core/literals.py`, função `parse_literal`, converte valores inteiros em português em literais XSD:
  - datas → `xsd:date`, `gYearMonth` ou `gYear`;
  - percentuais → `decimal` com unidade `%`;
  - valores em R$ (com mil/milhões) → `decimal` com unidade `BRL`;
  - durações → `xsd:duration`;
  - grandezas com unidade (kV, kWh, dias úteis…).
  Números soltos só são convertidos quando o tipo do objeto indica um valor. Só o exportador usa este módulo.
- **PDF → corpus:** `src/ontodisco/corpus/pdf_to_corpus.py`, com `pdftotext` do poppler:
  - remove cabeçalhos e rodapés repetidos e números de página, e reúne palavras hifenizadas;
  - abre parágrafos antes de Art., §, TÍTULO, CAPÍTULO, Seção e itens numerados;
  - trata arquivos `<família>_vN.pdf` como versões. Com `--versions latest`, um arquivo sem sufixo recebe `version: null` e é ordenado pela "Redação dada pela REN…" mais recente que cita.
  - Não faz OCR: páginas escaneadas saem vazias, com um aviso.
- **Avaliação PT:** `scripts/eval/`:
  - `sample_gold_passages.py` amostra trechos para anotação;
  - `score_gold.py` pontua contra o gold por casamento exato normalizado, com uma passada semântica opcional por LLM.

### 9.3 Sequência ANEEL completa (`README.md:157-165`)

```bash
python -m src.ontodisco.corpus.pdf_to_corpus --input nos-fontes --output data/pt_aneel_docs.json --versions latest
python -m scripts.benchmarks.mine.extract_triplets --essays data/pt_aneel_docs.json --output data/pt_aneel_triplets.raw.jsonl --config configs/pt_aneel/pt_aneel.yaml
python -m scripts.export.filter_grounded_triplets --triplets data/pt_aneel_triplets.raw.jsonl --documents data/pt_aneel_docs.json --output data/pt_aneel_triplets.jsonl --config configs/pt_aneel/pt_aneel.yaml
python -m src.ontodisco.core.pipeline --config configs/pt_aneel/pt_aneel.yaml
python -m scripts.export.export_kg_formats --triplets data/pt_aneel_triplets.jsonl --output-dir output/pt_aneel --typed-literals
```

**Execução de referência** (em `data/`): 6 documentos, cerca de 1,1M caracteres. A extração produziu 10.865 triplas. O filtro manteve 9.785 e rejeitou 1.080, com custo de juiz de US$ 1,51. O pipeline (`output/pt_aneel/checkpoints/run_1/`) está parcial: já tem relações, tipos e hierarquia, e a etapa de entidades estava em andamento em 2026-12-05.

### 9.4 Chunking regulatório para RAG (`src/ontodisco/chunking/`)

Pacote que transforma os PDFs da ANEEL em chunks estruturais **autossuficientes**, cada um com metadados de citação, para uso em RAG. Opcionalmente, ele também alimenta a extração de triplas (§9.4.1).

#### 9.4.1 Chunks estruturais como janelas de extração (`to_corpus.py`)

```powershell
python -m src.ontodisco.chunking --input nos-fontes --output data/pt_aneel_chunks.jsonl
python -m src.ontodisco.chunking.to_corpus --chunks data/pt_aneel_chunks.jsonl --output data/pt_aneel_docs_struct.json --config configs/pt_aneel/pt_aneel.yaml --doc-ids prodist_modulo_1,prodist_modulo_8_v14,ren_1000_2021_consolidada,ren_1095_2024,ren_1137_2025,ren_1162_2026
python -m scripts.benchmarks.mine.extract_triplets --essays data/pt_aneel_docs_struct.json --output data/pt_aneel_triplets_struct.raw.jsonl --config configs/pt_aneel/pt_aneel.yaml
python -m scripts.export.filter_grounded_triplets --triplets data/pt_aneel_triplets_struct.raw.jsonl --documents data/pt_aneel_docs_struct.json --output data/pt_aneel_triplets_struct.jsonl --config configs/pt_aneel/pt_aneel.yaml
```

- `content` = os `texto` dos chunks de cada `doc_id`, unidos por uma linha em branco. Os offsets das triplas apontam para esse texto, que **não** é o mesmo do `pdf_to_corpus`.
- **Empacotamento:** chunks consecutivos são agrupados enquanto contexto + corpo couberem em `--pack-chars` (padrão `extraction.max_chars`). Um chunk nunca é partido, e um chunk maior que o limite vira uma janela própria. O contexto da janela traz o breadcrumb e o `contexto` de cada chunk, sem repetição.
- **Metadados por tripla:** `source_regulatory_chunk_ids`, `source_dispositivos`, `source_citacoes`, `source_status_vigencia`, `source_pagina_inicio/fim`.
- `--vigentes-only` descarta os chunks revogados e os de redação substituída. `--doc-ids` limita os documentos. O chunker processa todas as revisões presentes em `nos-fontes/`, então use `--doc-ids` para reproduzir o `--versions latest` do `pdf_to_corpus`.
- Em 2026-12-05, sobre os mesmos 6 documentos da execução de referência, deu 248 janelas contra 215 no modo por caracteres (mediana de 5.649 caracteres e nenhuma acima de 6.000). Isso significa cerca de 15% mais chamadas ao LLM.
- `triplas.py` (auditoria) continua mapeando offsets sobre o texto do `pdf_to_corpus`. Ele só vale para as triplas do modo por caracteres.

**Como rodar:**

```powershell
python -m src.ontodisco.chunking --input nos-fontes --output audit/chunks_depois.jsonl
```

- `--input` aceita um PDF ou uma pasta.
- `--pdftotext` aponta para o binário do poppler, se ele não estiver no PATH.
- **Pré-requisito:** o tokenizer de `facebook/mcontriever` precisa estar no cache do Hugging Face, porque é carregado com `local_files_only=True` (`extract.py:253-257`). Basta ter rodado o pipeline PT uma vez.

**Saídas:** o JSONL de chunks, mais estes arquivos na mesma pasta (`__main__.py:86-88`):

| Arquivo | Conteúdo |
|---|---|
| `paginas_sem_ocr.json` | Por documento: total de páginas e páginas sem camada de texto. Essas páginas não são processadas, e isso é registrado (nunca descartado em silêncio) |
| `campos_nulos.json` | O motivo de cada metadado nulo (por exemplo, número do ato ausente no PDF) |
| `tabelas.json` | Para cada tabela: número, legenda, páginas, modo de recuperação, sobreposição entre os modos raw e layout, avisos |
| `fidelidade.json` | Resultado de `fidelity.check`: se a sequência de texto é idêntica à fonte, a sobreposição das tabelas e o recall de palavras |

**Pipeline interno** (`chunk_source`, `__main__.py:46-50`):

1. **`extract.py`:** lê o PDF página a página com `pdftotext` (modos raw e `-layout`), limpa cabeçalhos e rodapés e monta um fluxo de texto endereçável por página. Também extrai os metadados do ato.
2. **`tables.py`:** localiza as tabelas com legenda e recupera seu layout como Markdown ou como bloco cercado.
3. **`structure.py`:** monta a árvore de dispositivos.
   - **REN:** TÍTULO > CAPÍTULO > Seção > Art. > § > inciso > alínea.
   - **PRODIST:** Seção > itens numerados (26. > 26.5. > 26.5.1) > ANEXO.
   - Texto que um ato cita de outro vira nó `citado`.
   - Cada dispositivo recebe um status de vigência: `vigente`, `revogado` ou `redacao_alterada`.
4. **`chunker.py` (`Assembler`):** converte a árvore em chunks pela regra de empacotamento descrita abaixo.

**Regra de empacotamento** (docstring de `chunker.py`):

- **Orçamento:** o limite é de 512 tokens (`EMBEDDING_MAX_TOKENS`), dos quais se descontam o breadcrumb, o contexto e uma margem de 16 tokens (`budget`).
- **Unidade inteira:** uma unidade (artigo na REN, item de topo no PRODIST) vira **um chunk** quando cabe no orçamento e todos os seus dispositivos têm o mesmo status de vigência (`homogeneous`).
- **Unidade grande ou mista:** a unidade é expandida recursivamente nos filhos (`expand`). Os blocos contíguos com o mesmo status são então agrupados de forma gulosa até encher o orçamento (`pack`).
- **Chunks isolados:** um dispositivo com status diferente do pai (revogado ou com redação substituída), uma tabela ou uma parte de texto citado viram sempre um chunk à parte.
- **Texto próprio grande demais:** é dividido por linhas e depois por frases, e as partes são marcadas `(parte k/n)` (`leaf`).
- **Campo `contexto`:** recebe os enunciados dos ancestrais (caput do artigo, enunciado do §, primeira linha do item), **sem truncar**. Assim um inciso nunca fica separado da frase que o introduz. Nos chunks de tabela, o contexto leva a legenda e o cabeçalho, que se repete em cada parte.
- **Texto sem estrutura** (epígrafe, ementa, preâmbulo, assinatura, cláusulas e formulários de anexos): usa `emit_fallback`, que chama o mesmo `iter_chunks` do §8.1, com janelas de 1200 caracteres e 200 de sobreposição. A janela encolhe 20% por vez até que todas caibam em 512 tokens. Esses chunks recebem `tipo_bloco = nao_estruturado`, ou o rótulo do anexo.
- **Breadcrumb:** algo como `REN 1.000/2021 > Título II > Cap. III > Art. 41, § 2º`, com o sufixo `[revogado]` ou `[redação anterior] [substituída pela …]` quando for o caso.

**Esquema** (`RegulatoryChunk`, `schema.py`):

- `chunk_id`, `doc_id`, `arquivo_fonte`, `familia` (REN, PRODIST ou PRORET; esta última só com fonte `.md`, ver §9.4.1);
- `tipo_ato`, `numero`, `ano`, `modulo`, `versao` (nunca inventada);
- `hierarquia`, `dispositivo`, `tipo_bloco` (`texto`, `tabela`, `anexo` ou `nao_estruturado`);
- `breadcrumb`, `contexto`, `texto` (só o texto que pertence ao chunk, na ordem do documento);
- `remissoes`, `status_vigencia`, `pagina_inicio`, `pagina_fim`, `n_tokens`.

**Ferramentas de apoio** (em `src/ontodisco/chunking/audit/`; só leitura):

- `criteria.py` (`python -m src.ontodisco.chunking.audit`): critérios C1–C10 (mais C6b), aplicados às janelas antigas (`--before`) e aos chunks novos (`--after`).
  - C1: integridade da unidade.
  - C2: hierarquia.
  - C3: enumeração junto do seu enunciado.
  - C4: tabelas.
  - C5: metadados.
  - C6/C6b: vigência.
  - C7: tamanho entre 50 e 512 tokens.
  - C8: ruído.
  - C9: versão distinguível.
  - C10: `chunk_id` único e estável entre execuções.
- `baseline.py`: reproduz as janelas atuais da extração em `audit/chunks_antes.jsonl`, para comparação.
- `inspect_sources.py`: inspeção individual de cada PDF.
- `triplas.py`: auditoria, em modo leitura, de como as triplas existentes se ligam aos novos dispositivos.
- `fidelity.py`: checagem de fidelidade ao texto-fonte, executada em toda chamada de `python -m src.ontodisco.chunking`.

Os gatilhos normativos e as primitivas de casamento de entidades que a proveniência por dispositivo usa ficam em `src/ontodisco/normative/dispositivos.py`.

Resultados registrados em `audit/RELATORIO_CHUNKING.md`:

- as janelas antigas (270) violam os critérios C2 e C5 em 100% dos casos;
- os chunks novos (2.868) zeram C1–C3, C5, C6, C9 e C10;
- 77 páginas não têm camada de texto;
- 84% das triplas se ligam a um dispositivo citável.

#### 9.4.1 Fonte Markdown: o acervo `mds_ren_prodist_proret/rag/docs`

O pacote também aceita os `.md` limpos do acervo (153 documentos: 4 REN, 67 PRODIST de 2009-2020, 82 PRORET), cada um com front matter YAML. Com uma pasta sem PDFs, `--input` busca todos os `*.md` abaixo dela.

```powershell
python -m src.ontodisco.chunking --input C:\Users\aurelio\workspaces\mds_ren_prodist_proret\rag\docs --output audit/rag_md/chunks_md.jsonl
python -m src.ontodisco.chunking.audit --before-rag <acervo>/rag/chunks.jsonl --after audit/rag_md/chunks_md.jsonl --null-reasons audit/rag_md/campos_nulos.json --rerun <2ª execução> --output audit/rag_md/auditoria.json
```

- `--only-latest` limita a execução aos documentos com `ultima_revisao_no_acervo: true`.
- A pasta `rag/` não é alterada.

**O que muda em relação ao PDF:**

| Etapa | PDF | `.md` |
|---|---|---|
| Leitura | `extract.load_source` (pdftotext) | `extract_md.load_md_source`. Retira bullets, ênfase, escapes `\.` e delimitadores `$$`. Guarda a posição dos títulos `#` em `SourceText.md_headings` |
| Metadados | Regex na epígrafe | Front matter. PRODIST/PRORET: `tipo_ato`, `numero` e `ano` vêm do `instrumento_aprovacao`; `versao` = `revisao`, com o sufixo `, retificação N` quando o `doc_id` tem `-retN`. PRORET: `modulo` = submódulo |
| Páginas | Física | `None`, com o motivo em `campos_nulos.json` |
| Tabelas | Legenda + modo `-layout` | `tables.find_md_tables`: tabelas pipe, com o padding compactado. Sem legenda, ficam numeradas `(seq. k)` |
| Estrutura PRODIST/PRORET | `parse_prodist` (formato 2021+) | `structure.parse_md_numbered`, ver abaixo |
| Vigência | Rótulo repetido = redação anterior | Só notas "(Revogado…)", porque o `.md` já removeu o texto riscado |

**`parse_md_numbered`:**

- **Títulos:** vêm dos `#` do `.md` e são classificados assim:
  - `SEÇÃO N.M` e `ANEXO …` são nível 1;
  - `N TÍTULO` e `N.M Título` são nível 1 + profundidade;
  - `CLÁUSULA N` (contratos anexos) é nível 2;
  - títulos sem número são subtítulos.
- **Dispositivos:** são as linhas numeradas que não são títulos.
  - **PRODIST:** os itens `2.5.1 Texto`, com ou sem ponto final, continuam a numeração do título numerado acima deles. Números soltos de nível igual ao do título (por exemplo, `3 dias` dentro do Glossário 2.x) são recusados.
  - **PRORET:** os parágrafos `N.` são numerados continuamente ao longo do submódulo, e a numeração só recomeça em anexo.
  - **Abaixo do item:** alíneas `a)` e subitens romanos `i.`/`i)`.
- **Títulos órfãos:** um título seguido direto de outro de nível igual ou maior, ou do fim do texto, viraria um título sem nenhum chunk (por exemplo, as linhas de capa ou a lista de anexos no fim da REN 1.000). Nesse caso ele vira texto não estruturado, para que nada se perca (`_demote_empty_headings`).
- **Texto sob título numerado antes do 1º item:** recebe o título como dispositivo, com `tipo_bloco = texto`.

**Limite do contexto (vale também para PDF):** os enunciados dos ancestrais e o cabeçalho repetido de uma tabela só são encurtados quando passam de `CTX_MAX_TOKENS = 200`.

- Os ancestrais mais distantes viram `[…]`, e o pai imediato sempre fica.
- Se o pai imediato sozinho já passar do limite, ele é cortado numa fronteira de frase ou de palavra.
- Uma frase com mais de ~1.200 caracteres é dividida em vírgula ou ponto e vírgula.

Os 47 testes do pacote PDF continuam passando, e há mais 10 em `tests/unit/test_regulatory_md.py`.

**Resultado (2026-12-05), `audit/rag_md/`:**

| | `rag/chunks.jsonl` atual | Chunks §9.4 |
|---|---|---|
| Chunks | 7.108 | 26.994 (REN 1.174 · PRODIST 19.824 · PRORET 5.996) |
| Tokens mContriever (mediana / p90 / máx.) | 510 / 1.475 / 5.368 | 133 / 450 / 633 |
| Acima de 512 tokens (truncados no embedding) | **3.544 (49,9%)** | **25 (0,1%)**, todos linhas únicas de tabela |
| Não estruturado / epígrafe | — | 1,1% PRODIST, 2,0% PRORET, 1,7% REN |

**Auditoria, chunks "depois":**

- C2, C5, C6, C6b e C9 = 0. C10f também: os `chunk_id` são idênticos em duas execuções.
- C1/C3 = 137 (0,5%). São itens cujo pai numerado não está marcado como título no `.md`, como `6.1.2` sem `6.1`.
- C4 = 4: legenda "Tabela N" no meio de um parágrafo.
- C7 = 823: 798 chunks com menos de 50 tokens e as 25 linhas de tabela citadas acima.
- C8 = 123: hifenização e `�` que já vinham da conversão do PDF.
- C10 = 684: as 137 de C1, mais títulos numerados seguidos de itens irmãos em vez de filhos (`5.1.2 Título` > `5.1.3 …`).

**Fidelidade:**

- 149 dos 153 documentos reproduzem o texto limpo na ordem exata, e o recall de palavras é ≥ 0,9995 em todos.
- As 4 divergências são cortes de janela dentro de sequências longas de `____` ou de listas sem espaço (PRODIST M06 r06/r12, M10 r00, REN 1.000).
- Só a REN 1.000 tem dispositivos revogados (21), além de 1 no PRORET.

---

## 10. Exportação e visualização

| Ferramenta | Função |
|---|---|
| `scripts/export/export_kg_formats.py` *(não commitado)* | Gera `ontology.ttl` (OWL) e `graph.cypher` a partir dos checkpoints, sem LLM. Inclui nós de Occurrence (proveniência e qualificadores), nós de Signature (domínio/alcance conjunto) e orientação incerta como evidência. `--typed-literals` gera `owl:DatatypeProperty` e propriedades `val:` |
| `scripts/export/export_refined_triplets.py` | Re-resolve as triplas brutas para IDs canônicos e grava `refined_triplets.jsonl` |
| `scripts/tools/visualize_hierarchy.py` / `visualize_constraints.py` | HTML autocontido e pesquisável da hierarquia e das restrições (lógica em `src/ontodisco/graph/`, que a webapp reaproveita) |
| `apps/webapp/` (`streamlit run apps/webapp/app.py`) | Viewer Streamlit (ver abaixo) |

**Páginas do webapp:**

- `Statistics.py`: seleção da execução, guardada entre páginas.
- `pages/1_Hierarchy.py`: métricas e árvore, com as sementes destacadas.
- `pages/2_Constraints.py`: tabela de restrições.
- `pages/3_Graph.py`: subgrafo pyvis das entidades dos tipos selecionados.
- `pages/4_Ontology_Lab.py`: sandbox em memória.
  - Permite arrastar ramos, excluir subárvores e ver o impacto em entidades e restrições.
  - Permite rodar uma re-fusão limitada por LLM.
  - Ao salvar, cria **sempre uma nova execução** com novo UUID.

O apoio fica em `apps/webapp/lib/` *(não commitado)*: `data.py`, `graph.py` e `sandbox.py`. Os componentes D3 ficam em `components/`.

---

## 11. Benchmarks e avaliação

| Benchmark | Pasta | Fluxo |
|---|---|---|
| **MINE** (kg-gen, 101 ensaios) | `scripts/benchmarks/mine/` | `download_mine.py` → `extract_triplets.py` → `run_pipeline_mine.py` → `build_kg_graph.py` → `run_judge_eval.py` / `run_judge_eval_per_essay.py` (julgamento por LLM via kg-gen; precisa de um ambiente conda `mine_eval`, Python ≥3.10). Wrapper: `run_all.sh`. Também há `ontology_linked_extraction.py`, no estilo Wikontic |
| **Text2KGBench** (`wikidata_tekgen`: 10 ontologias; `dbpedia_webnlg`: 19) | `scripts/benchmarks/text2kgbench/` | Download, extração por sentença, pipeline e `run_judge_eval.py` (casamento com o gold por LLM juiz e julgamento de domínio/alcance contra a ontologia gold). Auxiliares: `check_groundedness.py`, `apply_groundedness_filter.py`, `ablate_type_canonicalization.py`, `compare_domain_reports.py`. Wrappers: `run_all.sh`, `run_multi_domain.sh`, `run_full_sweep.sh` |
| **BIE** (biomédico, 33.998 itens) | `scripts/benchmarks/bie/` | `extract_triplets.py` sobre `corpus_extraction`, com amostragem estratificada (`--sample-per-task`) |
| **MuSiQue QA** | `scripts/benchmarks/musique_qa/` | QA multi-hop sobre o KG (`run_qa_eval.py`, `compare_qa_reports.py`) |
| **Clinrecs** (recomendações clínicas em russo) | `scripts/benchmarks/clinrecs/` | Conversão de IDs e extração com `--ru` |
| **Sementes Wikidata** | `scripts/tools/seed_roots/` | Levantamento SPARQL de classes P279 e expansão; deu origem a `configs/seeds/wikidata.yaml` |

**Mudança atual na avaliação:** o juiz do Text2KGBench só seleciona a restrição quando a direção é `forward` ou `inverted`.

---

## 12. Configs disponíveis

| Arquivo | Alvo |
|---|---|
| `default.yaml` | Referência de todas as opções; MuSiQue; GigaChat via AIRI |
| `default_ru.yaml` | Igual ao default, com embedder russo `ai-forever/FRIDA` |
| `clinrecs_config.yaml` | Clinrecs (ru); Qwen3-Next-80B; FRIDA em GPU |
| `gpt_oss.yaml`, `gpt_oss_depth10.yaml` | gpt-oss-120b; profundidade 50 / 10 |
| `gpt_oss_dolce_seeded.yaml`, `gpt_oss_wikidata_seeded.yaml` | gpt-oss com semente DOLCE / Wikidata |
| `qwen.yaml`, `qwen_dolce_seeded.yaml`, `qwen_wikidata_seeded.yaml` | Qwen3-Next-80B, com e sem semente |
| `llama.yaml` | Llama-3.3-70B, profundidade 15 |
| `gpt4o.yaml`, `gpt4o_openrouter.yaml`, `gpt4o_mini_openrouter.yaml` | GPT-4o / 4o-mini |
| `mine_*.yaml` (7 arquivos) | Variantes MINE por modelo e semente |
| `bie_gptoss_umls_seeded.yaml` | Piloto BIE com semente UMLS |
| `pt.yaml` *(não commitado)* | Preset genérico em português |
| `pt_aneel.yaml` *(não commitado)* | Corpus ANEEL, com `claude_cli` |
| `seeds/dolce.yaml`, `seeds/wikidata.yaml`, `seeds/bie_umls.yaml` | Sementes DOLCE, Wikidata e UMLS |
| `seeds/dolce_pt.yaml`, `seeds/aneel_pt.yaml` *(não commitados)* | Sementes DOLCE-pt e domínio ANEEL |

---

## 13. Testes

- **Estrutura:**
  - `tests/unit/`: 24 arquivos.
  - `tests/integration/`: `test_pt_document_to_graph.py` (documento → grafo → TTL/Cypher, com LLM e embeddings mockados) e `test_viewer_pages.py` (smoke test do viewer).
  - `tests/fixtures/`: gold PT, probes de embedding e saídas brutas de `pdftotext` para o chunking.
- **Volume:** 296 testes coletados. A última execução registrada (`audit/pytest_saida.txt`) teve 294 aprovados em 63 s.
- **Áreas cobertas:**
  - motor de dedup, colocação na hierarquia e sementes;
  - provedores Anthropic e `claude_cli` (subprocesso mockado);
  - janelas de extração e retomada, filtro de fundamentação;
  - exportação KG e literais tipados;
  - adaptação PT (normalização, calibração, scoring), semente ANEEL;
  - chunking regulatório e sandbox do webapp.
- **Como rodar**, a partir da raiz, sem rede nem chave de API:

```powershell
pip install -e .[dev]
python -m pytest
```

A configuração do pytest fica em `pyproject.toml` (`testpaths`, `pythonpath`). Não há `conftest.py` nem markers customizados. Alguns testes usam `skipif` quando falta o `pdftotext` ou o pacote `anthropic`.

---

## 14. Dependências e ambiente

- **`requirements.txt`** *(não commitado)*:
  - `torch>=2.15`, `transformers>=5.25`, `safetensors>=0.8`;
  - **`numpy==2.3.5` e `scikit-learn==1.9.1` fixados**, porque o HDBSCAN do sklearn quebra com NumPy 2.5.5;
  - `openai>=3.63`, `anthropic>=1.0`, `httpx`, `tenacity`, `tqdm`, `PyYAML`, `python-dotenv`.
- **`requirements-dev.txt`** (extra `dev` do `pyproject.toml`; `pip install -e .[dev]` instala os dois arquivos): acrescenta `pytest`, `rdflib`, `antlr4-cypher`, `streamlit`, `pandas`, `pyvis` e `networkx`.
- **Python:** a `.venv` usa 3.13.5. O código precisa de pelo menos 3.10 (hints `X | Y`).
- **Binários e recursos externos:**
  - `pdftotext` (poppler), para `pdf_to_corpus` e `regulatory_chunking`;
  - o CLI `claude`, para `provider: claude_cli`;
  - downloads de modelos do Hugging Face (`HF_KEY` opcional).
- **Logging:** `ONTODISCO_LOG_LEVEL` (default INFO) e `ONTODISCO_LIB_LOG_LEVEL` (default WARNING). O módulo não força mais `basicConfig`.

---

## 15. Mudanças em relação ao último commit

**Arquivos rastreados de `src/`** (9 arquivos, +715 / −113):

| Arquivo | Mudança |
|---|---|
| `utils/dedup_base.py` (+248) | Famílias de embedding com pooling e prefixo configuráveis; fallback de safetensors; `morph_key` PT; cache de veredictos; `min_round_reduction` |
| `utils/openai_utils.py` (+183) | Provedores `anthropic` e `claude_cli`; preços Claude; prompt `extraction_groundedness`; novo prompt quando o modelo responde em prosa; direção `unknown` |
| `hierarchy_induction.py` (+141) | Snapshots de progresso e retomada; casamento de sementes em PT |
| `pipeline.py` (+136) | Novos campos de LLM, embedding e extração; seeds com `extends`/`attach`; checkpoints atômicos; `relation_directions.pkl` e `run_uuid.pkl` |
| `entity_dedup.py` (+72) | Pooling e prefixo; `min_round_reduction`; progresso parcial |
| `constraints.py` (+20) | Exclui direções `unknown`; trata campos `None` |
| `relation_dedup.py`, `type_dedup.py` (+25) | Repasse de `language`, pooling e `min_round_reduction` |
| `utils/logging_config.py` (+3) | Remove `basicConfig(force=True)` |

**Arquivos novos, por tema:**

- **Português:** `prompts/pt/` (17 arquivos), `literals.py`, configs e seeds PT, seção do README, demo traduzida.
- **Extração:** `corpus_extraction.py`, `text_chunk.py`; extratores MINE e BIE reescritos sobre o novo motor; extrator Text2KGBench passa a usar o idioma do config.
- **Provedores:** `utils/llm_client.py`.
- **Fluxo ANEEL:** `pdf_to_corpus.py`, `filter_grounded_triplets.py`, `export_kg_formats.py`, `calibrate_embedding_thresholds.py`, `pt_eval/`.
- **Auditoria RAG:** `src/ontodisco/chunking/`, `audit/`, `nos-fontes/`.
- **Viewer:** `apps/webapp/app.py` e `lib/`; o Ontology Lab repassa o idioma.
- **Testes:** 15 arquivos unitários novos, a suíte de integração, fixtures e `tests/requirements-pt.txt`.

---

## 16. Limitações e pendências conhecidas

1. **README desatualizado sobre versões de PDF.** O README (`README.md:157`) diz que um PDF sem sufixo conta como versão 0. O código e `audit/RELATORIO_CHUNKING.md` dizem que agora ele recebe `version: null` e é ordenado pelo ato de alteração mais recente que cita.
2. **Sem `morph_key` nas entidades.** `deduplicate_entities` não recebe `language`, então a fusão por plural e acentos do português não se aplica a entidades.
3. **Auto-correção inativa na extração.** Só a primeira janela de cada documento (a que não tem contexto) passa por `extract_triplets_from_text`. As demais chamam `get_completion` direto (`corpus_extraction.py:71-87`). Nesse caminho, com `MAX_ATTEMPTS = 1` (`openai_utils.py:34`) e `reset_error_state` a cada janela, uma falha devolve `None` em vez de relançar o erro. Assim, o `@retry` não age e a dica de auto-correção nunca dispara. Na prática, as novas tentativas acontecem no nível de passada (`--retry-passes`).
4. **Defeito de prompt.** `src/ontodisco/prompts/en/cluster_entity_types.txt` termina com um `"""` sobrando.
5. **Arquivo solto.** O arquivo `15`, não rastreado, na raiz parece uma saída redirecionada por engano do `triplas.py`.
6. **Docstrings desatualizadas.** As docstrings do MINE ainda dizem que a venv do repositório é Python 3.8; a `.venv` atual é 3.13.
7. **Limiares ANEEL não calibrados.** `pt_aneel.yaml` ainda usa os limiares genéricos de `pt.yaml`, e o probe mostrou encoders fracos nesse vocabulário.
8. **Execução pt_aneel parcial.** `output/pt_aneel/checkpoints/run_1/` não tem `entity_dedup` nem `constraints`. Na verificação de 2026-12-05, o processo `pipeline --config configs/pt_aneel/pt_aneel.yaml --resume` ainda estava ativo. O `data/pipeline.log` mostra a etapa de entidades rodando com `max_merge_rounds=5`, valor anterior à mudança do config para 3, e cerca de 187M tokens acumulados (166M de prompt e 20M de completion).
9. **Páginas sem OCR.** 77 páginas em `nos-fontes/` não têm camada de texto (REN 1.137: 23; REN 1.162: 53, o anexo inteiro; M8 v14: 1), e o `pdf_to_corpus` não faz OCR.
10. **Limites de escala.** Não há `--limit` nem amostragem nos CLIs de extração do fluxo PT (só `--sample-per-task` no BIE). Pilotos exigem um JSON de documentos menor. O custo das etapas de clusterização cresce de forma superlinear com o número de triplas.
11. **Empacotamento.** Não há `pyproject.toml` nem versão declarada, e os imports dependem de rodar a partir da raiz (`src.ontodisco…`).
