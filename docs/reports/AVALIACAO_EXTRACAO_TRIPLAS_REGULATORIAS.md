# Avaliação da extração de triplas para o corpus regulatório ANEEL

Data: 09/12/2026. Escopo: pipeline `pt_aneel_rag` / `pt_aneel_rag_pilot` neste repositório.
Evidência local: `data/pilot/triplets.jsonl` (piloto, 10 documentos, 23.908 triplas), `data/pt_aneel_rag_triplets.jsonl`
e `output/pt_aneel_rag/checkpoints/run_1/` (run completo, 153 revisões), além do
[laudo](LAUDO_EXECUCAO_PT_ANEEL_RAG.md) e da [auditoria do chunking](AUDITORIA_REGULATORY_CHUNKING.md).
Convenção: **[Lit.]** marca o que vem de um artigo; **[Inferência]** marca juízo nosso; números do repositório
indicam o arquivo de origem.

## Resumo executivo

1. **Manter:** o parsing estrutural, o resolvedor de remissões do chunker e os metadados de proveniência são bons.
2. **Rastreabilidade:** a extração recebe janelas de cerca de 8 dispositivos, e 99,3% das triplas apontam para 2 ou mais deles.
3. **Qualificadores:** são livres e somem em casos claros, como o "desde que", o "exceto" e o prazo dos arts. 104, 25 e 565 da REN 1.000. A vigência aparece em só 125 deles, entre 129.752 triplas.
4. **Canonicalização:** reduz relações em 43,6% e entidades em 34,9%, mas funde `obrigatório` (campo BDGD) com `obrigação`, junta "com" e "sem aviso prévio" e espalha "distribuidora" em 6 entidades.
5. **Literatura:** nenhum método foi avaliado em triplas regulatórias em português. AutoOntic, Wikontic, EDC e KGGen só foram testados em inglês, em domínio geral.
6. **Recomendação:** manter o núcleo AutoOntic e acrescentar âncora por dispositivo, remissões resolvidas, qualificadores normativos fechados (LegalRuleML), restrições de domínio e contradomínio (Wikontic) e definições (EDC).
7. **Validação:** 600 dispositivos anotados (REN, PRODIST, PRORET), bootstrap pareado e critério de ganho pré-registrado (§4.3).

---

## 1. Diagnóstico da lógica atual

### 1.1 Fluxo de ponta a ponta

| Etapa | Onde | O que faz |
|---|---|---|
| Parsing estrutural | `src/ontodisco/chunking/structure.py` | Monta a árvore TÍTULO > CAPÍTULO > Seção e Art. > § > inciso > alínea (REN). Para PRODIST e PRORET usa itens numerados. Marca `revogado`, `redacao_alterada` e `substituida_por` a partir das notas "(Redação dada pela…)". O texto citado em alterações vira folha `citado` |
| Chunking | `src/ontodisco/chunking/chunker.py` | Unidade = artigo ou item, com até 512 tokens mcontriever. O campo `contexto` leva o caput e os ancestrais (até 200 tokens). `remissoes()` (`:629-776`) resolve "art. N da REN x/aaaa", "deste artigo", itens do PRODIST etc. |
| Janelas de extração | `src/ontodisco/chunking/to_corpus.py` | Empacota chunks inteiros até 6.000 caracteres (3.000 com tabela). O `context` da janela concatena breadcrumbs e `contexto` sem alinhar ao corpo. A `meta` (`:58-74`) leva ids, dispositivos, citações e status, **mas não leva `remissoes` nem `hierarquia`**, e o corpo não tem marcadores de chunk |
| Extração | `src/ontodisco/corpus/corpus_extraction.py`, `prompts/pt/prompt_1_with_types_and_qualifiers.txt`, `prompts/pt/context_rules.txt` | 1 chamada por janela (Claude via `claude_cli`). Saída: `{subject, relation, object, subject_type, object_type, qualifiers[]}`. Os qualificadores são livres, e o único exemplo do prompt é o de Marie Curie |
| Filtro | `scripts/export/filter_grounded_triplets.py`, `prompts/pt/extraction_groundedness.txt` | Heurística contra enumerações, seguida de juiz LLM por janela (lotes de 30). Rejeitou 5,0% no run completo |
| Canonicalização | `src/ontodisco/core/pipeline.py` → `relation_dedup`, `type_dedup`, `hierarchy_induction` (semente `configs/seeds/aneel_rag_pt.yaml`), `entity_dedup`, `constraints` | Embeddings mcontriever + HDBSCAN, com o LLM verificando cada cluster. A hierarquia de tipos é alinhada à semente DOLCE-PT/ANEEL. Domínio e contradomínio são **induzidos** em camadas HARD, SOFT e HINT, mas não são aplicados como filtro |
| Armazenamento | `scripts/export/export_kg_formats.py` | `ontology.ttl` e `graph.cypher`. Cada ocorrência guarda `sourceJson` com todo o `source_*` |

Custo e escala reportados no laudo (§2): 2.922 janelas, 136.622 triplas brutas, cerca de US$ 166 na extração (US$ 0,057 por janela), US$ 7,31 no filtro e cerca de 50 h de relógio. Cerca de 87% do custo de extração vem dos tokens de saída (auditoria).

### 1.2 Limitações, com exemplos reais

Linhas = número da linha em `data/pilot/triplets.jsonl`. Ids `rel_*` e `ent_*` = `output/pt_aneel_rag/checkpoints/run_1/*.pkl`.

**(a) Relações sinônimas não padronizadas, e fusões erradas**
- O modelo já normaliza verbos: "compete a", "cabe a", "incumbe a" e "fica obrigado a" aparecem 0 vezes nas triplas brutas. O problema é a **proliferação de rótulos deônticos**: `obrigação` 2.296, `obrigatório` 1.290, `responsável por` 637, `deve conter` 441, `deve observar` 424, `dever` 42, `deve` 25…
- Depois da canonicalização ainda há duplicatas: `rel_00979 'deve atender'` (141) e `rel_01123 'dever atender a'` (111); `rel_03202 'responsável por'` (1.578) e `rel_01119 'dever'` (67) também continuam separados. Além disso, `rel_01123` absorveu `tensão de operação`, um atributo técnico.
- **Fusão que muda o sentido:** `rel_03459 'tem obrigação de'` junta `obrigatório` (flag de campo da BDGD, ex.: linha 3876 `ENE_06 | obrigatório | Sim`) com `obrigação` (dever legal, ex.: linha 17904 `distribuidora | obrigação | indicar na norma técnica…`). Do mesmo jeito, `rel_02272 'observar'` junta `observação` (campo de nota) com `deve observar`.
- **Direção invertida dentro da mesma relação canônica:** `rel_03202` funde `responsável por`, `responsável` e `responsabilidade`. Na linha 13, a distribuidora é o sujeito (`distribuidora acessada | responsável por | custo de instalação…`); na linha 507, é o objeto (`leitura do sistema de medição… | responsável | distribuidora acessada`).

**(b) Entidades duplicadas e grafias variantes**
- "Distribuidora" está espalhada em pelo menos 6 entidades canônicas: `ent_18066` *distribuidora de energia elétrica* (3.006), `ent_12399` *concessionária de serviço público de distribuição…* (1.108), `ent_18028` *distribuidora [parte contratual]* (343), `ent_06181` *agente de distribuição…* (193), `ent_18068` *…no brasil* (158) e `ent_12370` *concessionária de distribuição* (42).
- `ent_10628 'ccee'` (377) e `ent_14928 'câmara de comercialização de energia elétrica'` (204) continuam separadas. `ent_06306` (ANEEL) está certa, mas `ent_06755 'aneel'` (76) sobrou à parte.
- **Fusão errada:** `ent_29892` (ONS) absorveu `ONS [encargo setorial]` e o erro de digitação `NOS [encargo setorial]`, misturando o encargo com o operador.

**(c) Perda de prazos, condições, exceções e vigência**
- Linha 18490: `consumidor | direito a | conexão gratuita`. O art. 104 diz "…**desde que atendidos, de forma conjunta, os seguintes critérios**". A condição não foi registrada.
- Linha 17814: `ponto de conexão | localização padrão | limite da via pública…`. O art. 25 continua "…**exceto se tratar de:**". A exceção não foi registrada.
- Linha 21342: `consumidor | pode solicitar | retorno à modalidade de faturamento convencional`, com qualificadores só "a qualquer tempo" e "sem custos". O art. 565 também diz "devendo a distribuidora providenciar a alteração **em até 30 dias**". O prazo aparece só em outra tripla, desligada e com o prazo embutido no nome da relação (linha 19437, art. 223: `distribuidora | prazo para providenciar retorno à modalidade tarifária convencional | 30 dias`).
- Linha 22956: `REN 1.137/2025 | altera | REN nº 956/2021`, sem qualificadores. A nova redação e a data de vigência não são capturadas. No run completo, só 125 qualificadores tratam de vigência.
- **A canonicalização apaga condições:** `rel_00001 'poder suspender fornecimento'` junta "com aviso prévio" e "sem aviso prévio". No piloto, `rel_00976` junta "quando não atingido o limite mínimo" e "quando ultrapassado o limite máximo".
- **Qualificadores sem vocabulário:** há 46 rótulos distintos para prazo (`prazo`, `prazo máximo`, `antecedência mínima`, `início do prazo`…). No TTL eles saem como `autoontic:rawRelation`.

**(d) Remissões não resolvidas**
- O chunker resolve a remissão, mas a resolução não chega à tripla. Exemplos: linha 17951 `deficiência técnica ou de segurança | regulado por | art. 43` (sem a norma); linha 18456 `distribuidora | deve comunicar ao consumidor | disposto no § 2º do art. 89`; linha 52 (PRODIST M05) `… | regulamentado em | item 6 desta Seção`.
- No run completo, 859 entidades canônicas são referências estruturais soltas (3.275 ocorrências). Algumas fundem revisões diferentes, como `ent_37476 'seção 3.1 do módulo 3'` (148 ocorrências, de todas as revisões do M03).

**(e) Falta de rastreabilidade até o dispositivo**
- Em todas as 23.908 triplas do piloto, `source_char_start` é igual a `source_context_start`: os offsets são os limites da janela (mediana de 4.416 caracteres), não da sentença.
- 23.741 triplas (99,3%) listam 2 ou mais `source_dispositivos`, e só 58 listam exatamente 1. A linha 18490 aponta para os arts. 104 e 105 juntos, por exemplo.
- A atribuição por dispositivo só é recuperada depois, pela heurística de auditoria `regulatory_chunking/triplas.py`, que localiza 84% das triplas (recomendação R6 da auditoria, ainda pendente).

### 1.3 O que funciona e deve ser mantido
- **Parsing estrutural e chunking**, com hierarquia, `contexto` do caput, status de vigência, texto citado separado e checagem de fidelidade.
- **Resolver de remissões do chunker** (`chunker.remissoes()`): já resolve os casos que hoje ficam soltos nas triplas.
- **Qualificadores em obrigações bem redigidas da REN 1.000.**
  - Linha 18076: `deve elaborar | orçamento estimado`, com condição "sempre que consultada" e prazo "30 dias a partir da solicitação".
  - Linha 18541: prazo de 10 dias úteis, com início do prazo e base normativa.
  - Linha 18604: prazo de 180 dias e exceção "transferência… por doação".
  - Uma heurística sobre sentenças com prazo nas triplas deônticas da REN 1.000 encontrou 26 prazos preservados e 3 perdidos.
- **Revogações** extraídas sem erro (linhas 17106-17108: REN 1.000 revoga as RENs 414/2010, 470/2011 e 901/2020).
- **Filtro de groundedness** com uma regra específica para obrigações apresentadas como fato geral, e **metadados de proveniência** ricos, preservados até o TTL.
- **Pipeline AutoOntic** (dedup com verificação LLM, semente com aliases, restrições em camadas), além da ferramenta de avaliação de merges (`scripts/eval/sample_merge_gold.py` e `score_merge_gold.py`).

### 1.4 Observação sobre o corpus
O corpus local tem só **REN (4), PRODIST (67 revisões) e PRORET (82 revisões)**. **Não há REH, despachos nem notas técnicas**; essas categorias aparecem apenas como citações. Por isso o diagnóstico acima não cobre esses tipos, e eles entram no protocolo (§4.3) como estratos futuros.

---

## 2. Revisão da literatura

Cada ficha traz método, dados, métricas e resultados **reportados [Lit.]**, seguidos da transferibilidade para o nosso caso **[Inferência]**. "Não confirmado" marca um dado que não conseguimos verificar numa página aberta.

### 2.1 Indução e alinhamento de ontologia; canonicalização

**AutoOntic** — Chepurova, Bulatov, Burtsev, Kuratov. *AutoOntic: Automatic Ontology Induction from Text for Knowledge Graph Construction*. arXiv:2611.15467v1, 2026 (preprint). https://arxiv.org/html/2611.15467v1
- **Método [Lit.]:** seis etapas:
  1. extração tipada com qualificadores;
  2. canonicalização de relações (Contriever + HDBSCAN + LLM);
  3. canonicalização de tipos;
  4. indução de hierarquia (Weeds precision e checagens LLM de pai e filho);
  5. dedup de entidades por grupos irmãos;
  6. indução de domínio e contradomínio em camadas HARD, SOFT e HINT.
- **Dados e métricas [Lit.]:**
  - Text2KGBench (Wikidata-TekGen e DBpedia-WebNLG), em modo sem esquema: recall, extra rate, *type match* e *constraint plausibility*;
  - MINE-1: retenção.
- **Resultados [Lit.]:**
  - MINE-1: AutoOntic (gpt4.1) 85,87, com semente Wikidata 88,00, contra KGGen 82,37 e Wikontic 82,93 (Tab. 2).
  - *Type match* somado acima de 87% em todas as condições (Tab. 1).
  - Recall só nas triplas *grounded* do TekGen: 68,9 a 69,9 (Tab. 5).
  - **Não reporta precisão.** Diz que a generalização para outras línguas "remains untested".
  - O rótulo "gpt4.1" na Tab. 2 não bate com os backbones declarados (Qwen3-Next e gpt-oss).
- **Língua e domínio [Lit.]:** só inglês e domínio geral; nada em português nem em texto jurídico.
- **Transferência [Inferência]:** é o método que já usamos. Como não avalia qualificadores nem texto normativo, não se sabe como ele lida com prazo, condição e exceção.

**Wikontic** — Chepurova, Bulatov, Burtsev, Kuratov. *Wikontic: Constructing Wikidata-Aligned, Ontology-Aware Knowledge Graphs with Large Language Models*. EACL 2026 (Long), pp. 8304-8319. https://aclanthology.org/2026.eacl-long.388 (arXiv:2512.00590)
- **Método [Lit.]:** extração com tipos e qualificadores; refino contra uma base de ontologia derivada da Wikidata (2.464 propriedades com restrições de tipo de sujeito e objeto, e hierarquia P31/P279); canonicalização de entidades por aliases (Contriever top-10 e decisão LLM). As triplas fora da ontologia são marcadas, não descartadas.
- **Dados [Lit.]:** HotpotQA e MuSiQue (1.000 exemplos cada) e MINE-1.
- **Resultados [Lit.]:**
  - QA só com as triplas: HotpotQA EM/F1 64,5/76,0; MuSiQue 46,8/59,8 (Tab. 4).
  - MINE-1: 86% (gpt-4.1-mini) contra KGGen 73% (Tab. 1).
  - Entailment ontológico de 96,5% (Tab. 3).
  - **Ablação:** sem qualificadores, MuSiQue cai de EM/F1 42,6/55,9 para 23,9/39,4 (Tab. 6).
  - Custo: cerca de 12.687 tokens de prompt e 881 de completion por parágrafo (Tab. 5); cerca de US$ 500 no total.
  - **Nota sobre comparabilidade [Inferência]:** os números de MINE-1 não batem entre os artigos. O Wikontic reporta 86% para si e 73% para o KGGen (Tab. 1). A Tab. 2 do AutoOntic dá 82,93 para o Wikontic e 82,37 para o KGGen, e o próprio KGGen reporta 66,07%. Modelos e execuções diferem, então só vale comparar números dentro de um mesmo artigo.
- **Língua e domínio [Lit.]:** Wikipedia em inglês; nada em português nem em texto jurídico.
- **Transferência [Inferência]:** a ideia central (restrições de domínio e contradomínio aplicadas na extração, contra uma ontologia de referência) transfere bem se a semente ANEEL fizer o papel da Wikidata. Os dados são de Wikipedia em inglês, e não há nada sobre prazo, condição ou exceção.

**EDC** — Bowen Zhang, Harold Soh. *Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction*. EMNLP 2024. https://arxiv.org/abs/2404.03868
- **Método [Lit.]:** extração aberta; o LLM **escreve uma definição** para cada relação; a canonicalização embute essas definições (E5-Mistral) e o LLM escolhe um candidato. Funciona contra um esquema-alvo ou com autocanonicalização; EDC+R acrescenta refino com um *schema retriever* treinado.
- **Resultados [Lit.]:** F1 parcial no WebNLG 0,820 (EDC+R, GPT-4) contra REGEN 0,767 (Tab. 3); REBEL 0,601 contra GenIE 0,385; Wiki-NRE 0,713 contra 0,484. Na autocanonicalização (WebNLG, Tab. 2), EDC tem precisão 0,956 com 200 relações, contra CESI 0,724 com 280. Custo de cerca de US$ 0,009 por exemplo (GPT-3.5).
- **Língua e domínio [Lit.]:** dados derivados da Wikipedia mais SciERC (científico), em inglês; nada jurídico.
- **Transferência [Inferência]:** canonicalizar por **definição** e não só pelo rótulo atacaria diretamente o erro `obrigatório` × `obrigação` e os merges "com/sem aviso prévio". Dados em inglês, domínio geral.

**KGGen** — Mo, Yu, Kazdan et al. (9 autores). *KGGen: Extracting Knowledge Graphs from Plain Text with Language Models*. NeurIPS 2025 (o venue está confirmado só por busca; a página do arXiv não informa). https://arxiv.org/abs/2502.09956
- **Método [Lit.]:** extração em 2 passos (entidades, depois relações); resolução por k-means + BM25/semântica + LLM, com cada relação ligada ao chunk de origem.
- **Resultados [Lit.]:** MINE-1 66,07% contra GraphRAG 47,80%; validade manual de 98/100 triplas. Custo de cerca de 5,37 M tokens e US$ 0,84 por 1 M caracteres (Gemini 2.0 Flash).
- **Língua e domínio [Lit.]:** artigos gerados por LLM e Wikipedia, em inglês; nada jurídico.
- **Transferência [Inferência]:** não tem tipos, ontologia nem qualificadores. Serve como linha de base de custo.

**Text2KGBench** — Mihindukulasooriya, Tiwari, Enguix, Lata. ISWC 2023 (Resources). https://arxiv.org/abs/2308.02357
- É um benchmark de extração guiada por ontologia, com as métricas P/R/F1, conformidade ontológica (OC) e taxas de alucinação.
- Linhas de base: Vicuna-13B F1 0,35 e OC 0,83 no Wikidata-TekGen (Tab. 2).
- **Língua e domínio [Lit.]:** inglês, domínio enciclopédico.
- **[Inferência]:** as métricas OC e de alucinação podem ser reaproveitadas no nosso protocolo.

**OLLM** — Lo, Jiang, Li, Jamnik. *End-to-End Ontology Learning with Large Language Models*. NeurIPS 2024. https://arxiv.org/abs/2410.23584
- **Método [Lit.]:** Mistral-7B ajustado com LoRA gera, por documento, subgrafos de taxonomia (caminhos raiz → conceito). Os subgrafos são somados e podados. Produz só hierarquia is-a, sem triplas nem qualificadores.
- **Dados e métricas [Lit.]:** categorias da Wikipedia e taxonomia do arXiv; Literal, Fuzzy, Continuous e Graph F1, mais Motif distance.
- **Resultados [Lit.]:** na Wikipedia, Fuzzy F1 0,915 contra 0,871 do zero-shot (Tab. 1); no arXiv, Fuzzy F1 0,570 contra 0,460.
- **Língua e domínio:** inglês, enciclopédico e científico. **[Inferência]** Só seria relevante para a etapa de hierarquia; não trata triplas normativas.

**LLMs4OL** — Babaei Giglou, D'Souza, Auer. *LLMs4OL: Large Language Models for Ontology Learning*. ISWC 2023. https://arxiv.org/abs/2307.16648
- **Método [Lit.]:** 11 LLMs em zero-shot, além de Flan-T5 ajustado, em três tarefas: tipagem de termos, descoberta de taxonomia e relações não taxonômicas.
- **Dados e métricas [Lit.]:** WordNet, GeoNames, UMLS e schema.org; MAP@1 na tipagem e F1 nas outras tarefas.
- **Resultados [Lit.]:** taxonomia do schema.org com F1 74,4 no melhor zero-shot e 91,7 no ajustado; relações não taxonômicas no UMLS, 49,5 contra 53,1 (Tab. 3).
- **Língua e domínio:** inglês, recursos lexicais, geográficos e médicos. **[Inferência]** Mostra que o ajuste fino supera o zero-shot em tipagem; não há extração de texto corrido.

**SPIRES / OntoGPT** — Caufield, Hegde, Emonet et al. *Structured prompt interrogation and recursive extraction of semantics (SPIRES)*. Bioinformatics 40(3), 2024. https://arxiv.org/abs/2304.02711
- **Método [Lit.]:** esquema LinkML definido pelo usuário; extração zero-shot recursiva; *grounding* das entidades em IDs de ontologia; checagem opcional com raciocinador OWL.
- **Dados e métricas [Lit.]:** BC5CDR (500 resumos) com P, R e F; grounding em GO, EMAPA e MONDO.
- **Resultados [Lit.]:** BC5CDR F 43,80 com GPT-4 (P 0,69, R 0,32), contra BioGPT 44,98. Grounding de GO 98/100 com GPT-3.5.
- **Língua e domínio:** inglês, biomédico. **[Inferência]** É o precedente mais próximo de "esquema fixo + grounding em ontologia", o mesmo papel que a semente ANEEL teria no nosso caso.

**iText2KG** — Lairgi, Moncla, Cazabet, Benabdeslem, Cléau. *iText2KG: Incremental Knowledge Graphs Construction Using Large Language Models*. 2024 (venue WISE 2024 não confirmado). https://arxiv.org/abs/2409.03284
- **Método [Lit.]:** GPT-4 zero-shot em quatro módulos: destilação, extração incremental de entidades, extração incremental de relações e integração em Neo4j. A fusão é feita por cosseno acima de 0,7.
- **Dados e métricas [Lit.]:** CVs, sites e artigos científicos, mais G-T2KG; consistência de esquema, precisão de triplas e FDR de entidades e relações.
- **Resultados [Lit.]:** precisão de triplas de 0,83 a 0,94 (Tab. 2); FDR de entidades em artigos 0,01, contra 0,11 da extração com OpenAI Function (Tab. 3).
- **Língua e domínio:** inglês, geral. **[Inferência]** Um limiar fixo de cosseno é justamente o tipo de fusão que erra em pares como "com" e "sem aviso prévio".

**AutoSchemaKG** — Bai, Fan, Hu et al. *AutoSchemaKG: Autonomous Knowledge Graph Construction through Dynamic Schema Induction from Web-Scale Corpora*. ACL 2026. https://aclanthology.org/2026.acl-long.942/
- **Método [Lit.]:** Llama-3-8B extrai triplas entidade–entidade, entidade–evento e evento–evento; um passo de "conceitualização" induz o esquema sem ontologia prévia.
- **Dados e métricas [Lit.]:** Dolma (Wikipedia, Semantic Scholar, Common Crawl); precisão de triplas julgada por LLM; EM/F1 em MuSiQue, 2Wiki e HotpotQA.
- **Resultados [Lit.]:** precisão de triplas de 95,65 a 100% (Tab. 2); cerca de 78.400 GPU-horas no total.
- **Língua e domínio:** só inglês, pois o texto não inglês foi filtrado. **[Inferência]** Não tem qualificadores nem proveniência; sua escala é irrelevante para um corpus de 55 documentos.

### 2.2 Triplas com qualificadores (n-árias, hiper-relacionais)

**HyperRED / CubeRE** — Chia, Bing, Aljunied, Si, Poria. *A Dataset for Hyper-Relational Extraction and a Cube-Filling Approach*. EMNLP 2022. https://arxiv.org/abs/2211.10018
- **[Lit.]** É o benchmark de referência: fatos da Wikipedia em inglês, 62 relações e 44 qualificadores. CubeRE tem F1 de teste 65,04 (BERT-base) e 66,75 (BERT-large), valores que citamos a partir de trabalhos posteriores.

**Text2NKG** — Luo, E, Yang et al. NeurIPS 2024. https://arxiv.org/abs/2310.05185
- **Método [Lit.]:** classificação multi-rótulo sobre tuplas de spans, suportando os esquemas hiper-relacional, por evento, por papel e por hipergrafo.
- **Resultados [Lit.]:** F1 hiper-relacional 83,81 (BERT-large) contra CubeRE 66,75. **LLMs sem treino:** ChatGPT 11,15 e GPT-4 15,65 de F1 com casamento exato.

**Datta et al.** *Construction of Hyper-Relational Knowledge Graphs Using Pre-Trained Large Language Models*. arXiv:2403.11786, 2024 (venue não confirmado). https://arxiv.org/abs/2403.11786
- **[Lit.]** GPT-3.5 zero-shot no HyperRED: F1 0,01 com casamento exato e 0,58 com BERTScore, contra CubeRE 0,64 e 0,91.

**TSDRE** — Chen, Ouyang, Ren et al. *Timeline-based Sentence Decomposition with In-Context Learning for Temporal Fact Extraction*. ACL 2024. https://arxiv.org/abs/2405.10288
- **[Lit.]** Usa o LLM para decompor a sentença por linha do tempo antes de um extrator ajustado (Flan-T5).
- F1 no HyperRED-Temporal: TSDRE 66,71; Flan-T5 63,73; ChatGPT 14,43 (Tab. 3).

**Saini, Sarkar, Nayak.** *Are Relational Triple Extraction Frameworks Sufficient for Hyper-relational Facts?* IJCNLP-AACL 2025 (short). https://aclanthology.org/2025.ijcnlp-short.10
- **[Lit.]** Transforma qualificadores em relações (reificação por achatamento). Não conseguimos confirmar os números.

**Transferência [Inferência]:**
- Todos esses trabalhos são em inglês e de domínio Wikipedia. Os qualificadores avaliados são tempo, lugar, quantidade e papel; **nenhum trabalho revisado avalia qualificadores de condição ou exceção**.
- Duas lições transferem:
  - LLM sem esquema e sem exemplos vai muito mal no casamento exato de fatos com qualificadores, o que reforça o uso de um vocabulário fechado de qualificadores com exemplos do domínio;
  - decompor a sentença antes de extrair (TSDRE) ajuda em fatos complexos.

### 2.3 Textos jurídicos e regulatórios

**Horner, Mateis, Governatori, Ciabattoni.** *From Legal Texts to Defeasible Deontic Logic via LLMs: A Study in Automated Semantic Analysis*. arXiv:2506.08899, 2025 (preprint). https://arxiv.org/abs/2506.08899
- **[Lit.]** Segmentação em trechos atômicos, seguida de regras em lógica deôntica derrotável (DDL), que modela exceções. Testado num código de defesa do consumidor de telecomunicações australiano. O resumo não traz números.

**De Jure** — Guliani, Gill, Landsman et al. *De Jure: Iterative LLM Self-Refinement for Structured Extraction of Regulatory Rules*. arXiv:2604.02276, 2026. https://arxiv.org/abs/2604.02276
- **[Lit.]** Normaliza para Markdown, segmenta em unidades de regra, avalia cada unidade com um LLM-juiz em 19 dimensões e repara as que pontuam mal.
- Na QA de conformidade a jusante, as respostas foram preferidas em 73,8% e 84,0% dos casos. Não confirmamos a língua nem se modela prazo e condição.

**de Martim.** *An Ontology-Driven Graph RAG for Legal Norms: A Structural, Temporal, and Deterministic Approach*. JURIX 2025 (FAIA, IOS Press). https://arxiv.org/abs/2505.00039
- **[Lit.]** Modelo inspirado em LRMoo: separa a Obra (Work) de suas Expressões versionadas, e as alterações viram nós de Ação. Estudo de caso na Constituição brasileira. Arquitetura conceitual, sem números.

**Oliveira, Silva, Souza et al.** *Retrieval-Augmented Generation and Knowledge Graphs in Portuguese-Language Legal Documents*. PROPOR 2026, pp. 1-10. https://aclanthology.org/2026.propor-1.1/
- **[Lit.]** Grafo estrutural (artigo, parágrafo, item) com arestas normativas, sobre **203 resoluções da CEMIG (setor elétrico, português)**. Avaliado só por QA: RAGAS 0,81 em média. Não mede a qualidade das triplas.

**NORKE** — de Souza, Regino, dos Reis. *NORKE: A Framework for Normative Rule-Centric Knowledge Graph Construction using Language Models*. KGCW 2026 (CEUR-WS Vol-4245, pp. 96-111). https://ceur-ws.org/Vol-4245/
- Extração guiada por ontologia e ancorada no caput. **Método, língua e números não confirmados**: não conseguimos ler o PDF, e o valor de "82,1% de aprovação" veio só de um trecho de busca. Vale a leitura manual.

**de Oliveira, Santos, Silva, Silva.** *Exploring Legislative Textual Data in Brazilian Portuguese: Readability Analysis and Knowledge Graph Generation*. *Data* (MDPI) 10(7):106, 2025. https://doi.org/10.3390/data10070106
- **[Lit.]** Llama 3.2 3B extrai tuplas de 1.869 proposições da ALRN, com fusão por Levenshtein. Não reporta P, R nem F1.

**Esquemas-alvo (especificações oficiais):**
- **LegalRuleML Core v1.0** (OASIS, 2021), https://docs.oasis-open.org/legalruleml/legalruleml-core-spec/v1.0/legalruleml-core-spec-v1.0.html: obrigação, permissão, proibição e direito, com portador (*bearer*); regras derrotáveis com *overrides* para exceções; tempos de vigência e eficácia; e ligação com a fonte.
- **Akoma Ntoso v1.0** (OASIS, 2018), https://docs.oasis-open.org/legaldocml/akn-core/v1.0/akn-core-v1.0-part1-vocabulary.html: elemento `lifecycle` e modificações ativas e passivas, nos níveis FRBR.
- **ELI**, https://eur-lex.europa.eu/eli-register/about.html: URIs estáveis e ontologia FRBR.
- LKIF-Core não foi conferido numa página oficial.

**Lacuna [Lit. + Inferência]:** não achamos nenhum trabalho de 2023 em diante, revisado por pares, em português, que extraia triplas regulatórias com LLM e meça precisão e revocação de enunciados deônticos com qualificadores ou de remissões. Também não achamos trabalho nenhum sobre ANEEL, PRODIST ou PRORET. **Toda transferência para o nosso caso é, portanto, hipótese a testar.**

---

## 3. Comparação

Abordagens comparadas:
- **(A)** a lógica atual;
- **(B)** Wikontic, com restrições ontológicas na extração;
- **(C)** EDC, com canonicalização por definição;
- **(D)** extração hiper-relacional supervisionada (Text2NKG/TSDRE);
- **(E)** extração de regras deônticas e reificação normativa (DDL, De Jure, LegalRuleML).

Marcação das células: **R** = reportado (no artigo, ou, na coluna (A), no laudo/auditoria e nos arquivos do repositório, indicado como **R, repo**); **E** = estimado por nós; **N/D** = não disponível.

| Critério | (A) Atual | (B) Wikontic | (C) EDC | (D) Hiper-relacional supervisionado | (E) Regras deônticas / reificação |
|---|---|---|---|---|---|
| Precisão e cobertura de triplas | Precisão N/D (sem gold). 5,0% rejeitadas pelo juiz (**R, repo**). Merges difíceis 80-85% corretos em amostra pequena (**R, repo**: laudo) | MINE-1 86% (não comparável entre artigos, ver §2.1); QA EM/F1 64,5/76,0 (**R**, inglês). Precisão N/D | F1 parcial 0,820 no WebNLG; precisão de autocanonicalização 0,956 (**R**, inglês) | F1 83,8 no HyperRED (**R**, inglês). Exige anotação de treino que não temos (**E**) | Sem P/R públicos confirmados (**N/D**). De Jure: preferência em QA de 73,8-84,0% (**R**) |
| Consistência ontológica (tipos, domínio e contradomínio) | Restrições induzidas (3.808, HARD 670), **não aplicadas** (**R, repo**). Hierarquia colapsou sob "entidade bdgd" (**R, repo**) | Entailment ontológico de 96,5% (**R**) | Alinhamento a esquema-alvo, sem domínio e contradomínio (**R**) | Esquema fixo de relações (**R**); sem tipos ontológicos (**E**) | Alta, por construção, com esquema fixo (**E**) |
| Qualificadores (prazo, condição, exceção, vigência) | Genéricos. Condição/prazo/exceção 3.006/938/342; vigência 125 (**R, repo**). Perdas documentadas (§1.2c) | Qualificadores Wikidata; sem eles o EM cai 18,7 pp (**R**). Condição e exceção N/D | Não trata (**R**) | Tempo, lugar e quantidade (**R**). Condição e exceção N/D | Exceção via derrotabilidade; vigência (**R**, especificação LegalRuleML). Qualidade da extração N/D |
| Rastreabilidade à fonte | Por janela: 99,3% com ≥2 dispositivos (**R, repo**) | Não descrita (**R**) | Não descrita (**R**) | Spans no texto (**R**) | Ligação à fonte prevista na especificação (**R**); depende da implementação (**E**) |
| Custo e latência de LLM | 1 chamada por janela + filtro; ~US$ 0,057 por janela; ~50 h no corpus completo (**R, repo**) | ~12,7k tokens de entrada + 0,9k de saída por parágrafo (**R**). No nosso corpus: +1 chamada de alinhamento por janela, +30-60% (**E**) | ~US$ 0,009 por exemplo com GPT-3.5 (**R**). +1 chamada de definição por relação nova (**E**) | Inferência barata, sem LLM, mas com treino e anotação (**E**) | 2-4 chamadas por dispositivo (segmentar, extrair, julgar, reparar): 2-3× o atual (**E**) |
| Esforço no nosso pipeline | Nenhum: já está implementado (**R, repo**) | Médio: a semente já existe; falta o passo de restrição (**E**) | Baixo-médio: prompt de definição + chave de embedding em `relation_dedup` (**E**) | Alto: anotação de milhares de fatos + modelo PT (**E**) | Médio-alto: esquema novo, prompt, export (**E**) |

**Leitura [Inferência]:**
- Nenhuma abordagem sozinha cobre o caso.
- (B) e (C) atacam consistência e sinonímia, mas não tratam condição e exceção.
- (E) é a única que modela a semântica normativa, mas não tem avaliação publicada que se possa reaproveitar.
- (D) é a mais precisa em benchmark, mas exige dados de treino em português que não temos.

---

## 4. Recomendação

### 4.1 Abordagem
**Manter (A) como núcleo e acrescentar três peças: o esquema normativo de (E), as restrições de (B) e as definições de (C).** A extração passa a ser ancorada no dispositivo. Justificativa pelos critérios da tabela:
- **Qualificadores:** só (E) trata prazo, condição, exceção e vigência de forma explícita. As perdas documentadas (§1.2c) são o problema mais grave para o uso regulatório.
- **Rastreabilidade:** a ancoragem por dispositivo resolve o problema com custo de LLM quase nulo, porque a segmentação já existe.
- **Consistência:** restrições ao estilo Wikontic sobre a semente ANEEL evitam fusões como `obrigatório`/`obrigação`. As definições ao estilo EDC desfazem merges de polaridade oposta.
- **Custo e esforço:** o pipeline continua o mesmo. Estimamos de 1,5 a 2× o custo atual de extração **[Inferência]**, contra 2 a 3× de uma abordagem (E) pura.
- (D) fica para depois, se o gold anotado do §4.3 crescer a ponto de servir para treino.

### 4.2 Mudanças concretas, em ordem de implementação
1. **Proveniência por dispositivo** (`to_corpus.py`, `corpus_extraction.py`, prompt). O corpo da janela passa a levar marcadores `[[chunk_id]]` antes de cada chunk, e o esquema de saída ganha `"dispositivo": "<chunk_id>"` por tripla, validado em `parse_response` contra `meta.regulatory_chunk_ids`. Isso implementa a R6 da auditoria. É o passo mais barato e destrava a avaliação do §4.3.
2. **Remissões resolvidas na entrada** (`to_corpus._window`). Incluir `remissoes` por chunk na `meta` e no `Context`. A regra nova em `context_rules.txt` é usar a forma resolvida ("REN 1.000/2021, art. 43") como objeto. No pós-processamento, criar uma relação canônica `remete a` entre dispositivo e dispositivo-alvo, com um id estável (ELI-like: `ren/2021/1000/art_43`).
3. **Esquema normativo** (novo `prompts/pt/prompt_normativo.txt`, ou uma seção nova em `prompt_1_with_types_and_qualifiers.txt`).
   - Tipo de enunciado: `obrigação | permissão | proibição | definição | alteração | revogação | fato`.
   - **Vocabulário fechado de qualificadores:** `modalidade`, `destinatário`, `prazo`, `início do prazo`, `condição`, `exceção`, `vigência início`, `vigência fim`, `base normativa`, `nova redação de`.
   - Definições ("considera-se X") viram `X | definido como | …`, com o termo ligado ao dispositivo.
   - Exemplos tirados do próprio corpus (arts. 25, 104 e 565 da REN 1.000; uma alteração da REN 1.137) no lugar de Marie Curie.
   - Regra explícita: "desde que", "exceto", "salvo", "em até N dias" e "a partir de" **sempre** geram um qualificador na tripla principal.
4. **Vigência no grafo** (`export_kg_formats.py`). Levar `status_vigencia`, `substituida_por` e a revisão (FRBR: Obra = norma ou módulo; Expressão = revisão) para cada ocorrência, seguindo o modelo Obra/Expressão proposto por de Martim (2025). Isso impede que `seção 3.1 do módulo 3` funda revisões diferentes.
5. **Canonicalização sensível ao sentido normativo** (`relation_dedup.py`, `prompts/pt/cluster_relations.txt`).
   - Embutir a relação com uma **definição** gerada pelo LLM e com os tipos de sujeito e objeto (EDC).
   - Proibir merges que mudem modalidade ou polaridade ("com"/"sem", "mínimo"/"máximo").
   - Canonicalizar também os **rótulos de qualificador** contra o vocabulário fechado do passo 3.
6. **Restrições aplicadas** (`constraints.py`, novo passo `validate_constraints`). Triplas que violem uma restrição HARD (por exemplo, sujeito de `tem obrigação de` que não é agente) são marcadas `ontology_misaligned` e vão para revisão, sem descarte (como no Wikontic). Acrescentar à semente `aneel_rag_pt.yaml` os aliases de agentes (distribuidora, concessionária de distribuição, agente de distribuição; CCEE e seu nome por extenso) e separar "campo de dicionário BDGD" de "obrigação legal".
7. **Filtro de groundedness** (`extraction_groundedness.txt`). Adicionar um critério: quando o dispositivo tem "desde que", "exceto" ou prazo e a tripla deôntica não traz o qualificador correspondente, marcá-la como `qualificador_faltante` e mandar o dispositivo para reextração, em vez de descartar o fato. Essa checagem também pode ser feita por regex (sem LLM) em `filter_grounded_triplets.py`.

Os passos 1 e 2 podem ser medidos isoladamente antes dos demais. O passo 3 é o de maior risco e deve rodar primeiro no piloto (395 janelas, cerca de US$ 30).

### 4.3 Protocolo de validação

**Unidade de anotação:** o dispositivo (chunk), não a janela, para que precisão e revocação sejam comparáveis entre os sistemas.

**Amostra:** 600 dispositivos, estratificados e sorteados com semente fixa do corpus vigente (55 documentos):

| Estrato | n | Observação |
|---|---|---|
| REN, texto | 200 | Com sobreamostra de dispositivos que contenham "desde que", "exceto", "salvo", prazo ou "nova redação" (pelo menos 50%) |
| PRODIST, texto | 130 | |
| PRODIST, tabela | 70 | Inclui dicionário BDGD (o caso `obrigatório` × `obrigação`) |
| PRORET, texto | 130 | |
| PRORET, tabela | 70 | |
| *Futuro:* REH, despacho, nota técnica | 50 cada | Quando entrarem no acervo; mesmo guia |

[Inferência] Com cerca de 8 fatos por dispositivo, 600 dispositivos dão cerca de 4.800 fatos gold. Isso basta para um IC 95% de cerca de ±2 pp em F1 global e de cerca de ±5 pp por estrato.

**Guia de anotação** (documento a escrever, com 2 rodadas-piloto de 30 dispositivos):
1. Um fato por enunciado do dispositivo, com sujeito, relação, objeto, tipo de enunciado e qualificadores do vocabulário fechado.
2. Entidades na forma canônica de uma lista de referência (agentes do setor e normas citadas por id ELI-like).
3. Remissões anotadas como alvo resolvido.
4. Casos-limite documentados: listas (um fato por item), tabelas (linha = sujeito), definições e texto citado de alteração.

**Concordância:** 2 anotadores independentes em 20% da amostra (120 dispositivos) e adjudicação por um terceiro.
- Medir o α de Krippendorff no tipo de enunciado e em cada qualificador, e F1 entre anotadores no casamento de triplas.
- **Meta:** α ≥ 0,70 e F1 entre anotadores ≥ 0,75. Abaixo disso, revisar o guia antes de usar o gold.

**Métricas:**
- **P, R e F1 de triplas.** Casamento por (sujeito, relação, objeto) após canonicalização, com um juiz LLM conferido por amostra manual de 10%. Duas variantes, estrita e parcial (parcial no estilo WebNLG/EDC).
- **Acurácia de qualificadores:** para cada fato gold casado, a fração dos qualificadores gold com valor correto, por tipo (prazo, condição, exceção, vigência). Inclui também a revocação de qualificador.
- **Taxa de duplicatas:** pares de entidades ou relações que deveriam estar fundidos e não estão (e o inverso), estimada com `scripts/eval/sample_merge_gold.py` e `score_merge_gold.py`, que já existem (precisão de merge e taxa de duplicata perdida por estrato, com IC de Wilson).
- **Taxa rastreável:** fração das triplas cujo dispositivo atribuído é exatamente o dispositivo gold.
- **Conformidade ontológica:** OC e taxas de alucinação no estilo Text2KGBench, contra a semente.

**Critério de ganho (pré-registrado: fixado e versionado no repositório antes de rodar a abordagem nova):** a abordagem nova substitui a atual se, na comparação pareada por dispositivo com bootstrap estratificado de 10.000 reamostras, todas as condições abaixo valerem:
1. o F1 de triplas não piora: o limite inferior do IC 95% de ΔF1 fica acima de −1 pp;
2. a acurácia de qualificadores (prazo, condição e exceção somados) sobe pelo menos 10 pp, com limite inferior do IC acima de 0;
3. a taxa rastreável a 1 dispositivo fica em pelo menos 95% (hoje é ~0,2%);
4. a taxa de duplicatas perdidas não piora em nenhum estrato além do IC;
5. o custo por dispositivo não passa de 2× o atual.

### 4.4 Riscos e plano B
- **Prompt mais longo e mais saída:** o risco de truncamento a 16k tokens aumenta (a auditoria já registra p99 de 161 triplas por janela). Mitigação: com âncora por dispositivo, reduzir a janela de texto para cerca de 3.000 caracteres e medir os tokens de saída por janela (R7, já implementada).
- **Esquema rígido demais:** fatos descritivos (tabelas, BDGD) podem não caber na tipologia normativa. Mitigação: manter o tipo `fato`, com o prompt atual valendo para ele.
- **Viés do juiz LLM** no casamento de triplas: conferir 10% manualmente e reportar a concordância entre juiz e humano.
- **Custo de anotação** (cerca de 4.800 fatos): começar pela REN (200 dispositivos), que concentra as obrigações. Se o ganho em qualificadores não aparecer nesse estrato, parar.
- **Transferência não comprovada** (§2): nenhum dos resultados citados vale para português regulatório. Tratar os números da literatura só como motivação.
- **Plano B, se a abordagem não superar a atual:**
  - manter os passos 1, 2 e 4 (proveniência, remissões e vigência), que não dependem do LLM e já resolvem rastreabilidade e revisões;
  - reverter o esquema normativo para o prompt atual, com um pós-processador barato que liga prazos e condições do mesmo dispositivo à tripla deôntica (regex + regra), para atacar o padrão das linhas 19437/21342;
  - se o gold crescer para 2.000 dispositivos ou mais, avaliar (D), um extrator hiper-relacional ajustado em português.

---

## Referências

- Bai, J., Fan, W., Hu, Q. et al. (2026). *AutoSchemaKG: Autonomous Knowledge Graph Construction through Dynamic Schema Induction from Web-Scale Corpora*. ACL 2026. https://aclanthology.org/2026.acl-long.942/
- Babaei Giglou, H., D'Souza, J., Auer, S. (2023). *LLMs4OL: Large Language Models for Ontology Learning*. ISWC 2023. https://arxiv.org/abs/2307.16648
- Caufield, J. H., Hegde, H., Emonet, V. et al. (2024). *Structured prompt interrogation and recursive extraction of semantics (SPIRES)*. Bioinformatics 40(3). https://doi.org/10.1093/bioinformatics/btae104
- Chen, J., Ouyang, H., Ren, J. et al. (2024). *Timeline-based Sentence Decomposition with In-Context Learning for Temporal Fact Extraction*. ACL 2024. https://arxiv.org/abs/2405.10288
- Chepurova, A., Bulatov, A., Burtsev, M., Kuratov, Y. (2026). *AutoOntic: Automatic Ontology Induction from Text for Knowledge Graph Construction*. arXiv:2611.15467. https://arxiv.org/html/2611.15467v1
- Chepurova, A., Bulatov, A., Burtsev, M., Kuratov, Y. (2026). *Wikontic: Constructing Wikidata-Aligned, Ontology-Aware Knowledge Graphs with Large Language Models*. EACL 2026. https://aclanthology.org/2026.eacl-long.388
- Chia, Y. K., Bing, L., Aljunied, S. M., Si, L., Poria, S. (2022). *A Dataset for Hyper-Relational Extraction and a Cube-Filling Approach*. EMNLP 2022. https://arxiv.org/abs/2211.10018
- Datta, P., Vitiugin, F., Chizhikova, A., Sawhney, N. (2024). *Construction of Hyper-Relational Knowledge Graphs Using Pre-Trained Large Language Models*. arXiv:2403.11786. https://arxiv.org/abs/2403.11786
- de Martim, H. (2025). *An Ontology-Driven Graph RAG for Legal Norms: A Structural, Temporal, and Deterministic Approach*. JURIX 2025. https://arxiv.org/abs/2505.00039
- de Oliveira, G. L. A., Santos, B. S., Silva, M., Silva, I. (2025). *Exploring Legislative Textual Data in Brazilian Portuguese: Readability Analysis and Knowledge Graph Generation*. Data 10(7):106. https://doi.org/10.3390/data10070106
- de Souza, E., Regino, A. G., dos Reis, J. C. (2026). *NORKE: A Framework for Normative Rule-Centric Knowledge Graph Construction using Language Models*. KGCW 2026, CEUR-WS Vol-4245. https://ceur-ws.org/Vol-4245/ (conteúdo não verificado)
- Guliani, K., Gill, D., Landsman, D. et al. (2026). *De Jure: Iterative LLM Self-Refinement for Structured Extraction of Regulatory Rules*. arXiv:2604.02276. https://arxiv.org/abs/2604.02276
- Horner, E., Mateis, C., Governatori, G., Ciabattoni, A. (2025). *From Legal Texts to Defeasible Deontic Logic via LLMs*. arXiv:2506.08899. https://arxiv.org/abs/2506.08899
- Lairgi, Y., Moncla, L., Cazabet, R., Benabdeslem, K., Cléau, P. (2024). *iText2KG: Incremental Knowledge Graphs Construction Using Large Language Models*. arXiv:2409.03284. https://arxiv.org/abs/2409.03284
- Lo, A., Jiang, A. Q., Li, W., Jamnik, M. (2024). *End-to-End Ontology Learning with Large Language Models*. NeurIPS 2024. https://arxiv.org/abs/2410.23584
- Luo, H., E, H., Yang, Y. et al. (2024). *Text2NKG: Fine-Grained N-ary Relation Extraction for N-ary relational Knowledge Graph Construction*. NeurIPS 2024. https://arxiv.org/abs/2310.05185
- Mihindukulasooriya, N., Tiwari, S., Enguix, C. F., Lata, K. (2023). *Text2KGBench: A Benchmark for Ontology-Driven Knowledge Graph Generation from Text*. ISWC 2023. https://arxiv.org/abs/2308.02357
- Mo, B., Yu, K., Kazdan, J. et al. (2025). *KGGen: Extracting Knowledge Graphs from Plain Text with Language Models*. NeurIPS 2025. https://arxiv.org/abs/2502.09956
- Oliveira, V. T., Silva, D. O., Souza, M. A. et al. (2026). *Retrieval-Augmented Generation and Knowledge Graphs in Portuguese-Language Legal Documents*. PROPOR 2026. https://aclanthology.org/2026.propor-1.1/
- Saini, P., Sarkar, C., Nayak, T. (2025). *Are Relational Triple Extraction Frameworks Sufficient for Hyper-relational Facts?* IJCNLP-AACL 2025. https://aclanthology.org/2025.ijcnlp-short.10
- Zhang, B., Soh, H. (2024). *Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction*. EMNLP 2024. https://arxiv.org/abs/2404.03868
- OASIS (2021). *LegalRuleML Core Specification v1.0*. https://docs.oasis-open.org/legalruleml/legalruleml-core-spec/v1.0/legalruleml-core-spec-v1.0.html
- OASIS (2018). *Akoma Ntoso Version 1.0*. https://docs.oasis-open.org/legaldocml/akn-core/v1.0/akn-core-v1.0-part1-vocabulary.html
- Publications Office of the EU. *European Legislation Identifier (ELI)*. https://eur-lex.europa.eu/eli-register/about.html
