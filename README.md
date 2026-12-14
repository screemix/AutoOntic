# AutoOntic

AutoOntic builds an ontology and a canonical entity vocabulary from typed triplets extracted from text. It groups equivalent relations and types, organizes types into a subclass hierarchy, merges entity mentions, and infers which subject and object types each relation can connect. You can start with an empty hierarchy or supply seed classes to guide induction.

The core pipeline lives in `src/ontodisco/`. It uses local transformer embeddings to propose candidate groups and an OpenAI-compatible chat model to verify semantic decisions. Open [the interactive demo](docs/demo/index.html) for a walkthrough.

## Quick start

### 1. Set up the environment

Use Python 3.11+ and install the project from the repository root:

```shell
python -m pip install -e .[dev]
```

This installs `requirements.txt` (PyTorch, Transformers, scikit-learn with HDBSCAN, NumPy, OpenAI, HTTPX, PyYAML, python-dotenv, tenacity, tqdm), the `dev` extra from `requirements-dev.txt` (pytest, the RDF/Cypher parsers and the Streamlit viewer) and makes `src.ontodisco` and `apps.webapp` importable from any directory. Without `.[dev]` you get the pipeline only. Scripts run from the repository root as `python -m scripts.<group>.<module>`. Set the API key for your chat endpoint in the environment or a local `.env` file. The example below uses `OPENAI_API_KEY`. The first run also needs access to the embedding model files unless they are already cached locally. The default model is `facebook/contriever`.

### 2. Create a typed triplet file

Save these two lines as `data/processed/example/triplets.jsonl`. Create the folder if needed.

```jsonl
{"subject":"City Library","subject_type":"public library","relation":"located in","object":"Riverton","object_type":"city","qualifiers":[{"relation":"point in time","object":"2024","object_type":"year"}],"source_document_id":"doc-1"}
{"subject":"Riverton History Museum","subject_type":"museum","relation":"located in","object":"Riverton","object_type":"city","source_document_id":"doc-2"}
```

Each line is one JSON object with five string fields: `subject`, `subject_type`, `relation`, `object`, and `object_type`. A qualifier is an optional statement attached to a triplet, with its own `relation`, `object`, and `object_type`. By default, qualifier predicates and values also contribute to the canonical vocabularies. Keep source IDs if you need to trace exported statements back to documents.

If you are starting with text, see [Extraction and evaluation](#extraction-and-evaluation) for the available adapters.

### 3. Configure and run

Save this as `configs/example.yaml`. Set `llm.model`, `llm.base_url`, and `llm.api_key_env` to match your provider. Relative paths are resolved from the repository root, never the working directory: paths under `data/`, `output/`, `logs/` and `.cache/` follow the `AUTOONTIC_*_DIR` overrides (see [`paths.resolve`](src/ontodisco/paths.py)). Without `output_dir`, runs go to `output/runs/<corpus_id>`.

```yaml
corpus_id: example
input_path: data/processed/example/triplets.jsonl
output_dir: output/runs/example

llm:
  model: gpt-4o-mini
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY

embedding:
  contriever_model: facebook/contriever
  device: cpu
```

```bash
python -m src.ontodisco.core.pipeline --config configs/example.yaml
```

Use the same input and config when resuming an interrupted run:

```bash
python -m src.ontodisco.core.pipeline --config configs/example.yaml --resume
```

A fresh run creates a new numbered directory under `output/runs/example/checkpoints/`. With `--resume`, the pipeline uses the highest-numbered run and skips stages that already have checkpoints. Start a fresh run after changing the input, model, or stage settings so that all outputs come from the new configuration.

## Pipeline and outputs

For the first run in the example, the files below are written to `output/runs/example/checkpoints/run_1/`.

| Stage | Checkpoint | What it contains |
| --- | --- | --- |
| Relation canonicalization | `relation_dedup.pkl` | Canonical predicates and their surface forms. |
| Type canonicalization | `type_dedup.pkl` | Canonical types and their surface forms. Relation context can help distinguish types that have similar names. |
| Hierarchy induction | `hierarchy_induction.pkl` | Subclass edges, roots, and any new parent types introduced during induction. |
| Entity deduplication and class assignment | `entity_dedup.pkl` | Canonical entities, mention mappings, and assigned types. Type and hierarchy information constrain candidate merges. |
| Domain and range induction | `constraints.pkl`, `relation_directions.pkl` | Joint type pairs with confidence and strength, and the orientations used to compute them. `run_uuid.pkl` identifies the run across exports. |

On completion, `run_metadata.json` records the resolved configuration, counts, stage runtimes, LLM usage, and structural quality metrics. Checkpoints are Python pickle files. Load them only from trusted runs.

### View or export a run

Open the interactive viewer (Statistics, Hierarchy, Constraints, Graph, Ontology Lab):

```shell
streamlit run apps/webapp/app.py
```

Pick a run under `output/runs/*/checkpoints/run_N/` (the viewer lists only `output/runs/`). Lab edits write a **new** run with its own UUID; the source run is left unchanged. For standalone HTML views or canonicalized JSONL without Streamlit, run:

```bash
python -m scripts.tools.visualize_hierarchy --output-dir output/runs/example --run 1
python -m scripts.tools.visualize_constraints --output-dir output/runs/example --run 1
python -m scripts.export.export_refined_triplets \
  --triplets data/processed/example/triplets.jsonl --output-dir output/runs/example --run 1
```

The HTML files go directly in `output/runs/example/`. The exporter writes `refined_triplets.jsonl` inside the selected run directory. It adds canonical IDs and labels, preserves supported provenance fields such as `source_document_id`, and flags partially resolved rows. Use `--only-resolved` to keep just the fully resolved rows. For a graph JSON with entities and edges, use [`scripts.benchmarks.mine.build_kg_graph`](scripts/benchmarks/mine/build_kg_graph.py).

## Configuration

[configs/experiments/default.yaml](configs/experiments/default.yaml) shows the available stage settings. The checked-in presets point to local datasets and particular inference providers, so check both the input path and provider settings before using a preset.

- **Provider.** `llm.api_key_env` names the variable holding the key. Set `llm.proxy_key_env` to the name of a variable containing an HTTP(S) proxy URL if the provider requires one.
- **Embeddings.** Set `embedding.device` to `cpu`, `cuda`, or `null` for automatic selection. Reduce `embedding.embed_batch_size` if embedding batches exceed available memory.
- **Canonicalization.** Each canonicalization section controls clustering, merge rounds, and verifier concurrency. Reduce `max_parallel_workers` if the provider throttles requests.
- **Hierarchy.** The default starts from the types in the corpus. Supply `hierarchy.seed_roots` as a list of labels or nested `label` and `children` entries. To reuse a seed file, set `hierarchy.seed_roots_path`, which takes precedence over inline seeds. See [configs/seeds/](configs/seeds/) for DOLCE, Wikidata, and BIE/UMLS examples. Set `hierarchy.max_depth` to cap depth or `hierarchy.skip: true` for a flat-hierarchy ablation.
- **Language.** Set `language: ru` or `language: pt` to load prompts from `src/ontodisco/prompts/ru/` or `prompts/pt/`. Missing translations fall back to `prompts/en/`, the default language folder. See [Portuguese](#portuguese) for the Portuguese preset.
- **Constraints.** The `hard_threshold`, `soft_threshold`, and `hint_threshold` settings control how inferred domain and range pairs are classified.

## Extraction and evaluation

The core pipeline reads typed JSONL. Use a corpus adapter to produce it from text or supply triplets from your own extractor. Corpus data and generated runs under `data/` and `output/` are ignored by Git.

For example, save a document collection as `data/raw/docs/documents.json` using the format below. Use the same provider configuration as in the quick start.

```json
[
  {"id": "doc-1", "topic": "City Library", "content": "The City Library is a public library in Riverton."}
]
```

```bash
python -m scripts.benchmarks.mine.extract_triplets \
  --essays data/raw/docs/documents.json --output data/processed/docs/triplets.jsonl \
  --config configs/example.yaml
```

Set `input_path: data/processed/docs/triplets.jsonl` in your pipeline config before running induction on the extracted statements.

| Workflow | Entry point |
| --- | --- |
| Extract from your own documents | [MINE extractor](scripts/benchmarks/mine/extract_triplets.py). Pass `--essays` pointing to a JSON array of `{id, topic, content}` records with unique IDs, plus `--output` and `--config`. Keep the `.state.sqlite3` sidecar for resume. The JSONL alone cannot prove a chunk finished; see the Portuguese walkthrough for legacy imports. |
| MINE | [MINE runner](scripts/benchmarks/mine/run_all.sh). Downloads essays and queries, extracts triplets, induces the ontology, builds a graph, and evaluates graph retrieval with an LLM judge. Use `--limit N` for a pilot. The wrapper expects a separate Conda environment named `mine_eval` with Python 3.10 or newer and `kg-gen`, `openai`, `httpx`, and `python-dotenv`. |
| Text2KGBench | [Text2KGBench runner](scripts/benchmarks/text2kgbench/run_all.sh). Selects a source and ontology, runs extraction and induction, then matches predictions against benchmark triples with an LLM judge. |
| BIE-Bench | [BIE extractor](scripts/benchmarks/bie/extract_triplets.py). Takes the prepared BIE input JSON. Use [the UMLS-seeded preset](configs/experiments/bie_gptoss_umls_seeded.yaml) to induce a hierarchy from the resulting triplets. |

Use `python -m scripts.<module> --help` for the Python entry points. The shell wrappers list their arguments in their opening comments.

## Portuguese

O [preset português](configs/pt_aneel/pt.yaml) seleciona os prompts `pt`, o encoder `facebook/mcontriever` e a [semente DOLCE](configs/seeds/dolce_pt.yaml). Para dados reais, configure `OPENAI_API_KEY` para o modelo de chat ou altere `llm` para outro endpoint compatível.

**Do documento ao grafo.** Prepare `data/raw/pt/documents.json` como uma lista de `{id, topic, content}` com IDs únicos. Na raiz do projeto, execute cada comando **após o anterior terminar com sucesso**:

```shell
python -m scripts.benchmarks.mine.extract_triplets --essays data/raw/pt/documents.json --output data/processed/pt/triplets.jsonl --config configs/pt_aneel/pt.yaml
python -m src.ontodisco.core.pipeline --config configs/pt_aneel/pt.yaml
python -m scripts.export.export_kg_formats --triplets data/processed/pt/triplets.jsonl --output-dir output/runs/pt
```

O limite de 6.000 caracteres inclui o contexto anterior (até 400 caracteres), mas não as instruções do prompt. `source_char_start` e `source_char_end` delimitam o texto novo; a sobreposição serve para resolver referências, não para repetir fatos. A efetividade dessa instrução depende do extrator. MINE e BIE guardam o resultado completo de cada fatia, mesmo vazia, em `<output>.state.sqlite3` e publicam o JSONL por substituição atômica. Se restarem falhas, o CLI termina com código diferente de zero; repita o mesmo comando para concluir. Não apague a base de retomada. Use outro destino para outro corpus. Para JSONL antigo sem base, `--trust-legacy` só é apropriado se **todos** os documentos já representados estiverem completos; se a execução foi interrompida, use um destino novo.

**Como ler as saídas.** `ontology.ttl` e `graph.cypher` ficam em `output/runs/pt/checkpoints/run_N/`. Cada fato tem orientação canônica; cada `Occurrence` mantém a fonte, os papéis originais e os qualificadores. Duas menções com datas diferentes podem sustentar o mesmo fato sem perder as datas. Em runs antigos sem mapa de direção, uma forma ambígua é exportada como evidência `unknown`, sem afirmar uma aresta. `Signature` conserva o par domínio/imagem, força, suporte, total e confiança; as uniões OWL são inferências sobre cada ponta, não regras de validação do par. O exportador lista os pais inventados separadamente das sementes. Para inspeção local, use os HTMLs de hierarquia e restrições descritos acima. Os IDs são específicos de cada run: mover um run novo mantém seu UUID; mover um run legado sem UUID altera seu escopo.

**O que foi medido.** A sonda escolhe limiares na calibração e só mede na partição reservada. Com o mContriever, relações e tipos ficam em **0,90** / **0,80** (F1 reservado 0,681 e 0,538) e entidades em **0,63** (**8/8** pares, **110** candidatos). O MPNet multilíngue melhorou o F1 de relações (0,811) e tipos (0,560), mas manteve 110 candidatos de entidades. O Serafim 335M (`PORTULAN/serafim-335m-portuguese-pt-sentence-encoder`, média sem prefixo) subiu relações para 0,850 e, no recuo para 0,59, recuperou 8/8 entidades com 80 candidatos, porém o F1 de tipos caiu para 0,483. Nenhum substituiu o mContriever. Isso conta candidatos antes do verificador, não a precisão das fusões finais. Para reproduzir: `python -m scripts.tools.calibrate_embedding_thresholds --config configs/pt_aneel/pt.yaml --model NOME` com scikit-learn 1.9.1 e NumPy 2.3.5. Sem Hugging Face, `--model CAMINHO` aceita uma pasta local com configuração, tokenizador e pesos; um cache só com tokenizador na revisão principal não basta.

O [avaliador](scripts/eval/score_gold.py) mede **igualdade de rótulos normalizados** das triplas de cada fonte. Uma previsão não pode cobrir dois fatos; fontes desconhecidas e duplicatas não ganham crédito. A comparação de tipos considera sujeito e objeto separadamente nos fatos correspondentes. Divergência lexical não é sinônimo de erro semântico. A amostra de quatro fatos testa o fluxo: o nascimento de Marie Curie e o Nobel de Física também aparecem no exemplo do prompt. Para estimar qualidade linguística, use textos anotados independentes. Para testar o avaliador com a amostra, extraia os textos dela, preservando seus IDs:

```shell
python -m scripts.eval.score_gold --export-essays data/interim/pt_gold/docs.json
python -m scripts.benchmarks.mine.extract_triplets --essays data/interim/pt_gold/docs.json --output data/processed/pt_gold/triplets.jsonl --config configs/pt_aneel/pt.yaml
python -m scripts.eval.score_gold --predictions data/processed/pt_gold/triplets.jsonl
```

**Normas da ANEEL em PDF.** O [preset ANEEL](configs/pt_aneel/pt_aneel.yaml) usa a [semente de domínio](configs/seeds/aneel_pt.yaml), que estende a DOLCE com `extends`/`attach` (distribuidora, unidade consumidora, indicadores, prazo, tarifa etc.). O conversor usa o `pdftotext` do poppler, remove cabeçalhos e rodapés repetidos e abre parágrafos antes de artigos, §, seções e itens numerados, para o fatiamento não cortar dispositivos ao meio. Arquivos `<família>_vN.pdf` são versões; `--versions latest` mantém só a maior (um arquivo sem sufixo conta como versão 0), e `all` mantém todas com `family`/`version` no registro. O filtro de suporte relê cada janela de origem e descarta, com o motivo, as triplas que o próprio trecho não sustenta (uma chamada ao juiz por janela, com cache para retomada):

```shell
python -m src.ontodisco.corpus.pdf_to_corpus --input data/raw --output data/interim/pt_aneel/docs.json --versions latest
python -m scripts.benchmarks.mine.extract_triplets --essays data/interim/pt_aneel/docs.json --output data/interim/pt_aneel/triplets.raw.jsonl --config configs/pt_aneel/pt_aneel.yaml
python -m scripts.export.filter_grounded_triplets --triplets data/interim/pt_aneel/triplets.raw.jsonl --documents data/interim/pt_aneel/docs.json --output data/processed/pt_aneel/triplets.jsonl --config configs/pt_aneel/pt_aneel.yaml
python -m src.ontodisco.core.pipeline --config configs/pt_aneel/pt_aneel.yaml
python -m scripts.export.export_kg_formats --triplets data/processed/pt_aneel/triplets.jsonl --output-dir output/runs/pt_aneel --typed-literals
```

Com `language: pt`, a deduplicação de tipos e relações também agrupa candidatos que só diferem em plural e acentos ("unidades consumidoras" e "unidade consumidora"); o LLM ainda confirma cada fusão, e os rótulos exibidos não perdem acentos. A mesma chave deixa uma semente no singular adotar um tipo do corpus no plural, desde que haja um único candidato. `--typed-literals` exporta objetos que são valores (datas, prazos, percentuais, R$) como `owl:DatatypeProperty` com tipo XSD no Turtle e como propriedades `val:<relação>` no Cypher, em vez de indivíduos. A unidade vai em `autoontic:unit`.

**Acervo completo e piloto antes da execução completa.** O [preset RAG](configs/pt_aneel/pt_aneel_rag.yaml) usa os chunks estruturais do acervo Markdown e, por padrão, só a última revisão de cada documento (`to_corpus --vigentes-only --latest-revision-only`: 55 documentos e 718 janelas, contra 153 e 2.922 com todas as revisões; os comandos estão no cabeçalho da config). Antes de liberar o acervo, rode o pipeline num piloto de ~10 documentos que exponha os riscos (a REN 1000, um PRODIST com o dicionário da BDGD, como o Módulo 10, e um PRODIST com títulos repetidos, como o Módulo 6; use `--doc-ids`) e confira:

```shell
python -m scripts.tools.pilot_checklist --run output/runs/pt_aneel_rag_vigente/checkpoints/run_1 --seed configs/seeds/aneel_rag_pt.yaml --log <log do pipeline>
python -m scripts.tools.diagnose_hierarchy --run output/runs/pt_aneel_rag_vigente/checkpoints/run_1 --seed configs/seeds/aneel_rag_pt.yaml
```

O checklist verifica se as raízes da semente continuam no topo, se a maior raiz concentra no máximo metade dos tipos e das entidades (é o tamanho do maior componente do estágio C), se houve clusters cortados sem stitching e quantas menções são enumerações ou só número. Termina com código 1 se algum item falhar. O [laudo da execução de dez/2026](docs/reports/LAUDO_EXECUCAO_PT_ANEEL_RAG.md) explica cada item.

**Gold do domínio.** `python -m scripts.eval.sample_gold_passages --documents data/interim/pt_aneel/docs.json --n 80 --output data/annotation/pt_aneel_gold.json` sorteia trechos de forma equilibrada entre documentos e grava o modelo de anotação no formato do avaliador, com `triples` vazias. Depois de anotar, `score_gold --semantic --config configs/pt_aneel/pt_aneel.yaml` acrescenta uma passada com o prompt `triple_match`, que aceita paráfrases e papéis invertidos; falhas do juiz são contadas à parte.

**Gold das fusões de entidades.** `python -m scripts.eval.sample_merge_gold --run output/runs/pt_aneel_rag/checkpoints/run_1 --config configs/pt_aneel/pt_aneel_rag.yaml --triplets data/processed/pt_aneel_rag/triplets.jsonl --output data/annotation/merge_sample.jsonl` sorteia pares em três estratos: fusões fáceis (mesmo nome, tipo diferente), fusões difíceis (Jaccard de tokens < 0,34) e entidades separadas que são a vizinha mais próxima uma da outra por embedding (cosseno ≥ o limiar de entidades da config). Cada linha traz os dois lados, o tipo e até dois exemplos de triplas. Anote `rotulo` como `mesmo`, `diferente` ou `incerto` e rode `python -m scripts.eval.score_merge_gold --gold data/annotation/merge_sample.jsonl`. O resultado traz a precisão das fusões por estrato, a taxa de duplicatas perdidas, o intervalo de Wilson de 95% e a estimativa sobre a população de cada estrato, que fica no `.meta.json` ao lado da amostra. No estrato das separadas, a população são só os pares de vizinhas mais próximas acima do limiar, então a estimativa de duplicatas perdidas é um limite inferior.

**Modelo por etapa.** `llm.stage_models` fixa o modelo de uma etapa do pipeline (`relation_dedup`, `type_dedup`, `hierarchy_induction`, `entity_dedup`, `constraints`); as que não aparecem usam `llm.model`. O `run_metadata.json` grava o modelo de cada etapa, e o `--resume` avisa se o de alguma mudou.

**Teste sem API.** No ambiente Python do projeto, instale as dependências de teste (`python -m pip install -e .[dev]`) e execute `python -m pytest tests/integration/test_pt_document_to_graph.py`. O teste simula as respostas do chat e os embeddings, usa os estágios reais de indução e checkpoints e analisa os arquivos exportados com parsers de RDF e Cypher. Não mede qualidade linguística e não requer um servidor Neo4j. Os resultados do artigo continuam sendo referentes ao inglês.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/ontodisco/`](src/ontodisco/) | Library: `core/` (pipeline, provenance, chunks, `checkpoints`), `dedup/`, `hierarchy/`, `normative/`, `corpus/`, `chunking/` (regulatory chunking; read-only audit tools in `chunking/audit/`), `graph/` (canonical KG and HTML views of a run), `metrics/`, `llm/`, `prompts/`, and `paths.py` (canonical I/O roots). |
| [`apps/webapp/`](apps/webapp/) | Streamlit viewer and Ontology Lab. |
| [`scripts/`](scripts/) | Thin CLIs: `benchmarks/` (MINE, BIE, MuSiQue, Text2KGBench, ClinRecs), `eval/`, `export/`, `tools/`. |
| [`configs/`](configs/) | `experiments/` (benchmark presets), `pt_aneel/` (Portuguese/ANEEL presets), `seeds/` (seed hierarchies), `eval/` (evaluation pre-registrations). |
| [`resources/`](resources/) | Versioned curated inputs: gold annotations and reference baselines. |
| [`tests/`](tests/) | Unit, integration, and regression tests plus fixtures (`fixtures/regression/` holds the recorded outputs the regression tests read). |
| [`docs/`](docs/) | `reports/` (technical reports), `paper/`, `demo/` (browser walkthrough). |
| `data/` | Git-ignored inputs (only the skeleton is versioned): `raw/` (source PDFs; `raw/<bench>/` for benchmark downloads), `interim/<corpus>/` (docs_struct, chunks, raw triplets + resume state), `processed/<corpus>/` (pipeline-ready triplets + sidecars), `annotation/` (samples to label). |
| `output/` | Git-ignored results: `runs/<family>/checkpoints/run_N/` (one `output_dir` per config family; exports and HTML views beside it), `eval/` (incl. regenerated regression fixtures), `audit/<corpus>/` (chunking and extraction audit reports). |
| `logs/`, `.cache/` | Git-ignored logs (`logs/<corpus>/<step>.log`, written by `--log` on the pipeline, chunking, extraction and filter CLIs) and manually saved models (Hugging Face downloads stay in its own cache). Every root can be moved with `AUTOONTIC_*_DIR`. |

**Paths.** Relative paths in configs and CLI defaults go through [`paths.resolve`](src/ontodisco/paths.py): anchored at the repository root (or the `AUTOONTIC_*_DIR` root for `data/`, `output/`, `logs/`, `.cache/`), never at the working directory. Scripts never write into versioned folders (`resources/`, `tests/fixtures/`) by default; updating a reference means passing that folder explicitly or copying the output on purpose.

**Naming.** Generic ontology-discovery code is in English; ANEEL/regulatory code (normative, chunking audit, Portuguese evaluation phases) is in Portuguese, following the domain vocabulary.
