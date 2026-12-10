# Implementação das melhorias da extração de triplas regulatórias

Branch `feat/triplas-normativas`, a partir do `dev` em `549433a`. O primeiro commit (`8c8ff5e`) apenas registra
como baseline o trabalho ainda não commitado do `pt_aneel_rag`. Fonte das mudanças:
[AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md](AVALIACAO_EXTRACAO_TRIPLAS_REGULATORIAS.md), §4.2 (o relatório).
Convenções: **[Decisão]** = escolha minha que vai além do relatório; **[Divergência]** = algo citado no relatório que não
bate com o repositório.

## Status por passo do §4.2

| Passo | Fase | Status | Observação |
|---|---|---|---|
| — | 0 linha de base | feito | métricas-proxy, suíte de regressão, pré-registro |
| 1 proveniência por dispositivo | 1 | feito | 100% das triplas das janelas dev com 1 dispositivo, todas atribuídas pelo LLM |
| 2 remissões | 2 | feito | C5 passa; referências nuas nas janelas dev: 73 → 23; 2.061 triplas `remete a` no piloto |
| 3 esquema normativo | 4 | feito | `extraction.mode: normativo`; cobertura de gatilhos nas janelas dev 46,8% (legacy) → 78,0%; 0% de qualificadores fora do vocabulário; C1 e C2 passam, C3 e C4 pendentes de decisão humana |
| 4 vigência e versões | 3 | feito | Obra/Expressão no export (flag); 100% das ocorrências do piloto ligadas; C14 passa no teste, mas a fusão de entidades entre revisões continua (ver texto) |
| 5 canonicalização sensível ao sentido normativo | 5 | feito (veto); definições medidas e deixadas desligadas | C7–C11 passam; run completo 3.856 → 4.011 relações; definições EDC não separam pares ruins de bons com mcontriever |
| 6 restrições e semente | 6 | feito | C12 e C13 passam; 3,0% das triplas verificadas marcadas `ontology_misaligned` no run completo (nenhuma descartada) |
| 7 qualificador faltante | 7 | feito | piloto legacy: 458 das 2.193 triplas normativas marcadas, 158 dispositivos na fila; casos 18490 e 21342 marcados, 17814 fora do escopo |
| 8 ferramental de avaliação | §4.3 | feito | amostra de 600 dispositivos de 55 Obras vigentes gerada; bootstrap pareado testado com gold sintético |

## Fase 0 — linha de base e suíte de regressão

- `src/ontodisco/chunking/gatilhos.py`: detector de gatilhos normativos, cobertura por qualificador e
  atribuição de uma tripla a um dispositivo (reusado nas fases 1 e 7).
- `scripts/eval/baseline_metrics.py` → `resources/baselines/baseline_v0.json`, com as seções `piloto`, `run_completo`
  (com checkpoints) e `janelas_dev_legacy`.
- `tests/regression/test_casos_relatorio.py`: casos C1–C14 e N1–N4 sobre fixtures reais
  (`tests/fixtures/regressao/`, geradas por `scripts/eval/build_regression_fixtures.py`).
- `configs/eval/janelas_dev.yaml` (10 janelas) e `configs/eval/criterio_ganho_v1.yaml` (pré-registro).

**[Decisão] Definições das métricas que o relatório não detalha** (o laudo e a auditoria também não detalham):
- *Referência estrutural solta*: entidade canônica cujo rótulo, sem o sufixo de tipo, `triplas.ref_kind()` classifica
  como `rotulo_nu`, `relativa` ou `dispositivo_sem_ato`. É o mesmo critério da ferramenta de auditoria.
- *Rótulo de prazo*: rótulo de qualificador que, normalizado, casa com `\bprazo|antecedenc`.
- *Qualificador de vigência*: rótulo que casa com `vigenc|vigor\b|revogad|revoga`.
- *Entidades de agente*: entidades canônicas que têm ao menos uma forma de superfície (sem o sufixo de tipo) numa
  lista fechada de nomes do agente (`AGENTES` no script).
- *Cobertura de gatilhos*: só conta triplas deônticas (`tipo_enunciado` deôntico, ou relação com
  deve/obriga/pode/vedado/compete/responsável/direito) atribuídas a um único dispositivo. Para cada sentença desse
  dispositivo que tem um gatilho e contém o objeto da tripla, verifica se a tripla traz um qualificador daquele tipo.
- *Atribuição a dispositivo* (`gatilhos.attribute`): pontua cada chunk da janela pela presença do objeto (obrigatória),
  do sujeito, da relação e dos valores dos qualificadores, com `triplas.present` no modo "tokens". Só atribui quando um
  único chunk tem a melhor pontuação.

**[Divergência] Números do relatório × números reproduzidos**

| Métrica | Relatório | Reproduzido | Comentário |
|---|---|---|---|
| Triplas com 1 `source_dispositivos` (piloto) | 58 / 23.908 | 58 / 23.908 (0,24%) | confere |
| Offsets só de janela (piloto) | 100% | 100% | confere |
| Rótulos distintos de prazo (run completo) | 46 | 46 | confere |
| Qualificadores de vigência (run completo) | 125 | 82 | o relatório não diz o critério; com as formas citadas (`data de vigência` 55 + `vigência` 18 + `revogado por` 2) dá 75 |
| Referências estruturais soltas (run completo) | 859 (3.275 ocorr.) | 1.013 (1.707 ocorr.) | critério de origem desconhecido; o número reproduzido vem de `ref_kind` |
| Entidades de "distribuidora" / CCEE / ANEEL | 6 / 2 / 2 | 41 / 2 / 2 | o relatório contou só as 6 maiores; existem 35 grupos menores (`distribuidora [valor padrão]`, `[parte]`…) |
| Heurística de prazos da REN 1.000 | 26 preservados / 3 perdidos | não reproduzida isoladamente | substituída pela cobertura de gatilhos (prazo no piloto: 56/77) |

**[Divergência] Casos de regressão que já passam no legacy:** os controles de C1 (art. 45, "desde que") e de C3
(art. 97, II, prazo de 10 dias) já trazem o qualificador na saída legacy. Ficam como testes normais, sem xfail.

**[Decisão] Ids instáveis:** os casos C7–C14 comparam formas de superfície, não ids `rel_*`/`ent_*`, porque os ids
mudam a cada rodada.

## Fase 1 — proveniência por dispositivo (§4.2, passo 1; R6)

- `to_corpus --marcadores-dispositivo` (padrão: `provenance.per_dispositivo`, desligado): cada chunk recebe uma linha
  `[[Dn]]` no `content`; `meta.dispositivo_marcadores` (Dn → chunk_id) e `meta.dispositivo_spans`. O tamanho dos
  marcadores entra no limite de 6.000 / 3.000 caracteres.
- Prompt `prompts/pt/dispositivo_rules.txt` (também `en/`, e `ru/` com o texto em inglês), anexado só quando o corpo
  tem marcadores. A saída ganha `"dispositivo": "Dn"`, validado em `parse_response` (string) e resolvido em
  `corpus_extraction.work` contra os marcadores da janela.
- `src/ontodisco/core/provenance.py`: `atribuir_dispositivos` grava `dispositivo` (chunk_id), `dispositivo_origem`
  (`llm` | `heuristica` | `nao_atribuido`), `dispositivo_char_start/end` (span do chunk no documento),
  `evidencia_char_start/end` (objeto dentro do chunk, relativo ao chunk) e `schema_version: 2`. O fallback usa
  `gatilhos.attribute`, que se apoia em `triplas.present`.
- `scripts/eval/build_dev_corpus.py`: monta o corpus das 10 janelas dev.

**[Decisão] Rótulos curtos `[[Dn]]` em vez de `[[chunk_id]]`.** Um chunk_id como
`REN_1000_2021-12-07::art-104-caput-a-2o::1` custa ~15 tokens de saída por tripla; `D3` custa ~3. Com 46 triplas por
janela, a diferença seria ~550 tokens de saída por janela (~10% do custo de extração). O mapeamento Dn → chunk_id fica
na `meta` da janela, e a tripla final traz o chunk_id completo.

**[Decisão] O campo `dispositivo` é preenchido na extração**, não num passo posterior. Assim o chunk_id já sai no
JSONL bruto, que o filtro de groundedness e o pipeline leem sem mudança.

**[Decisão] `src` importa `src.ontodisco.chunking.gatilhos` só dentro da função de fallback**, para reusar a
heurística de `triplas.py` sem duplicá-la. Até então nenhum módulo de `src` importava `scripts`.

**Verificação (rodada real, 10 janelas dev, modo legacy + marcadores, Sonnet 5.5 via `claude_cli`):**
- 449 triplas. 449 (100%) com exatamente 1 dispositivo, todas com `dispositivo_origem: llm`; heurística 0%.
- Nenhum marcador vazou para sujeito ou objeto.
- Custo: 63.258 tokens de entrada, 47.168 de saída, US$ 0,61 (US$ 0,061 por janela). Saída por janela: p50 5.032,
  máx. 5.778 tokens.
- Observação: a rodada legacy de dezembro tinha 678 triplas nessas janelas. Com uma rodada de cada lado não dá para
  separar o efeito dos marcadores da variância do modelo.
- **Regressão encontrada:** o controle de C1 (art. 45, "desde que") passava no legacy e perdeu a condição nesta
  rodada. Ficou em `xfail` apontando a Fase 4. N1–N4 continuam passando.

## Fase 2 — remissões (§4.2, passo 2)

- `to_corpus --remissoes` (padrão: `provenance.remissoes`, desligado): `meta.remissoes` e `meta.hierarquia` por chunk,
  e uma linha "Remissões de <dispositivo>: …" no `context`, contada no orçamento. Reusa `chunker.remissoes()` sem
  alterá-lo (§1.3).
- Prompt `prompts/pt/remissoes_rules.txt` (e `en/`, `ru/`), anexado só quando o Context traz remissões.
- `src/ontodisco/normative/remissoes.py`, sem LLM:
  - `resolver_objeto` transforma uma referência nua na forma resolvida, escolhendo entre as remissões do dispositivo
    e depois as da janela. Se houver ambiguidade, devolve None.
  - `aplicar_remissoes` grava `*_remissao` / `*_eli`, e roda em `corpus_extraction` quando a janela traz remissões.
  - `triplas_remissao` gera as triplas derivadas `<dispositivo> remete a <alvo>`, com ids ELI-like.
- Gramática dos ids: `docs/reports/GRAMATICA_ID_ELI.md`.

**[Decisão] O sujeito e o objeto extraídos nunca são reescritos.** A forma resolvida vai para campos novos, porque o
prompt proíbe renomear ou remover os campos existentes.

**[Decisão] Valor que é referência × valor que menciona uma.** "o disposto no § 2º do art. 89" é a própria
referência e recebe `object_remissao`. "suspender os prazos do art. 89" é um fato que só menciona o artigo e recebe
`object_remissao_mencionada`. Valores com mais de 80 caracteres não são tratados como referência.

**[Decisão] PRODIST/PRORET:** o alvo carrega a revisão só quando a remissão cita o próprio módulo (ver a gramática).

**Verificação:**
- Sem LLM, sobre as triplas que já existiam:
  - no piloto, 1.022 valores são referências nuas; 522 (51,1%) foram resolvidos (336 puros, 186 menções);
  - numa amostra de 20 resoluções (seed 7), conferida à mão contra as remissões do chunk, os 20 alvos estão corretos e
    5 dos 20 eram menções;
  - o piloto gera 2.061 triplas `remete a` (1.061 chunks, 928 alvos distintos).
- Rodada real nas janelas dev com marcadores e remissões no Context (12 janelas, US$ 0,69):
  - referências nuas: 73 na fase 1 → 23 nesta rodada;
  - o LLM escreveu 24 referências já na forma resolvida. 19 constam das remissões do chunker. As outras 5 também estão
    corretas: 4 nomeiam o próprio dispositivo e 1 é o "§ 6º" citado pelo § 7º do art. 96.
  - Com as remissões no Context, as 10 janelas viram 12, porque o Context entra no orçamento de 6.000 caracteres.

**[Divergência] O chunker não registra a remissão a um parágrafo irmão.** No § 7º do art. 96, "A obrigação de que trata
o § 6º" não está em `remissoes`. O LLM resolveu esse caso corretamente pelo Context hierárquico. Não alterei o chunker,
porque o §1.3 manda mantê-lo; fica como pendência.

## Fase 3 — vigência e versões (§4.2, passo 4)

> Correção: o commit `4e3c901` cita "§4.2 passo 3", mas a vigência é o **passo 4** do relatório. O esquema
> normativo, que é o passo 3, foi implementado na Fase 4, seguindo a ordem de fases do prompt.

- `scripts/export/export_kg_formats.py`:
  - `obra_expressao(doc_id)` → (Obra, Expressão). A Obra é o ato ou módulo; a Expressão é uma versão datada:
    `PRODIST_M03_r10_2018-12-28` → (`prodist/mod_3`, `prodist/mod_3/rev_10@2018-12-28`). Retificações
    (`-retN`) são Expressões próprias.
  - `--obra-expressao` (desligado por padrão): cada Occurrence ganha a aresta `expression` para sua Expressão, e cada
    Expressão a aresta `realizes` para a Obra. A Expressão traz `documento`, `dataVersao`, `statusVigencia` e
    `ultimaExpressao`.
- Com a flag desligada, o TTL e o Cypher são idênticos byte a byte aos da versão anterior. Conferi importando o
  exportador do commit anterior e renderizando a mesma fixture; as declarações de prefixo, classe e anotação só
  aparecem quando há nós de versão.

**[Decisão] A versão fica na Occurrence, não no fato deduplicado.** O fato `(s, r, o)` continua único. Cada ocorrência
diz de qual Expressão veio, e quem consulta filtra por versão ou por `ultimaExpressao`. Fatiar o fato por versão
multiplicaria os fatos por 6 a 11 revisões e é uma mudança de semântica do grafo que pede autorização.

**Complemento (commit posterior à Fase 4):** a aresta `substituidaPor` liga cada Expressão à seguinte da mesma Obra
presente no grafo (`SUBSTITUIDA_POR` no Cypher), como o passo 4 do relatório pede (`substituida_por`). A ordem é a da
data do doc_id. O teste usa duas revisões do M03.

**[Decisão] `ultimaExpressao` é derivado e não sobrescreve `statusVigencia`.** É a Expressão mais recente de cada Obra
presente no grafo, pela data do doc_id.

**[Divergência] `status_vigencia` é "vigente" em todos os 153 documentos do corpus de chunks,** inclusive nas
revisões substituídas do M03 (rev. 0 a 7). O relatório trata a vigência como dado de entrada confiável, e ela não é.
A causa provável é o acervo `rag/docs` marcar como vigente tudo o que contém. Fica como pendência humana: confirmar a
fonte da vigência.

**[Divergência] C14 passa, mas só em parte.** O teste pré-registrado verifica que duas revisões do M03 têm a mesma
Obra e Expressões distintas, e isso foi feito. O problema de fundo do relatório (ent_37476 junta a "seção 3.1 do módulo
3" de todas as revisões) não muda nesta fase: a deduplicação de entidades continua fundindo os nomes. O que muda é que
cada ocorrência agora diz de que revisão veio. Separar as entidades por revisão fica para a Fase 5 (veto
determinístico), se o critério de ganho pedir.

**Verificação:**
- Export do run 1 do piloto com `--obra-expressao`:
  - 486.033 triplas RDF lidas pelo rdflib, 10 Obras, 10 Expressões;
  - 23.907 de 23.907 ocorrências ligadas a uma Expressão;
  - 5.000 linhas Cypher validadas pela gramática antlr4-cypher (todas as 23.937 linhas de versão estão no universo
    amostrado, e 3.000 delas na amostra);
  - o export completo (260 MB) não foi versionado.
- O piloto só tem a última revisão de cada ato. No corpus completo (`data/pt_aneel_rag_chunks.jsonl`), a gramática
  reconhece 153 de 153 doc_ids: 55 Obras, 27 com mais de uma Expressão, 125 Expressões nessas 27.
- Esta fase não chamou o LLM.

## Fase 4 — esquema normativo (§4.2, passo 3)

- `src/ontodisco/normative/normativo.py`: os 7 tipos de enunciado, o vocabulário fechado de 10 qualificadores e um JSON Schema
  (draft 2020-12, `jsonschema`). `validar_normativo` recusa uma saída fora do esquema, que volta ao laço de reparo do
  extrator. Um qualificador fora do vocabulário é mantido e marcado `fora_vocabulario: true`, e a grafia de um rótulo
  do vocabulário é normalizada.
- `prompts/pt/prompt_normativo.txt`: tipos, vocabulário, regra obrigatória dos gatilhos, definições como
  `definido como`, alterações com `nova redação de`.
- Quatro exemplos de texto literal do acervo, com origem e sha256 do chunk em
  `prompts/pt/prompt_normativo.origem.json`: REN 1.000 arts. 129 e 12, PRORET 12.4 item 3 (prefixo: caput +
  inciso I) e REN 1.095 art. 4º. Um teste confere que cada `Text` é o texto gravado e que o chunk em
  `data/pilot/chunks.jsonl` tem o mesmo sha256.
- `extraction.mode` (padrão `legacy`). No modo `normativo`, o driver troca o prompt de extração e usa o validador
  normativo antes de `parse_response`. O modo entra na assinatura do checkpoint, mas só quando não é `legacy`, e assim
  os checkpoints antigos continuam retomáveis.
- `configs/eval/pt_aneel_rag_pilot_normativo.yaml`: o piloto com `mode: normativo`, marcadores e remissões. É a
  configuração da rodada comparativa, que depende de autorização.

**[Divergência] Os exemplos não usam os arts. 25, 104 e 565 da REN 1.000 nem a REN 1.137, como o relatório sugere.**
Esses são os dispositivos dos casos C1–C4 e das janelas dev. Com eles no few-shot, os testes mediriam memorização.
Usei dispositivos do mesmo tipo fora desse conjunto, e um teste garante a exclusão.

**[Decisão] O destinatário é o sujeito, e a ação vai no infinitivo, sem o modal** ("distribuidora | fornecer | cópia
do CUSD", `tipo_enunciado: obrigação`). A modalidade fica no tipo, não na relação. Isso deve reduzir as variantes de
relação ("deve fornecer", "fornecer", "tem de fornecer") na Fase 5.

**[Decisão] Um qualificador fora do vocabulário não é recusado.** Recusar mandaria a janela inteira de volta ao
reparo, com custo, por um fato que de resto está certo. A canonicalização dos rótulos é a Fase 5.

**Verificação (rodada real, as mesmas 12 janelas dev da Fase 2, modo normativo + marcadores + remissões):**
- 267 triplas, todas com 1 dispositivo (llm 100%). Tipos: obrigação 116, fato 63, permissão 35, proibição 32,
  definição 11, alteração 7, revogação 3.
- 365 qualificadores, nenhum fora do vocabulário. Rótulos: condição 181, exceção 44, modalidade 32, base normativa 28,
  destinatário 24, início do prazo 21, prazo 20, nova redação de 14, vigência início 1.
- **Cobertura de gatilhos: 78,0% (39/50)**, contra 46,8% (22/47) do legacy nas mesmas janelas e 56,4% na Fase 2. Por
  tipo: condição 76,5%, exceção 88,9%, prazo 72,2%, início 83,3%.
- Custo: 91.042 / 50.039 tokens, US$ 0,70. Saída por janela: p50 4.644, p90 7.675, máx. 9.103 tokens. Com 12 janelas,
  o p99 é o máximo. O máximo subiu de 5.778 (Fase 1) para 9.103: o risco de truncamento do §4.4 existe, mas segue
  abaixo do limite de 16k.
- Regressão: C1, C1-controle, C2 e C2-controle passam a passar (as quatro falhavam no legacy ou na Fase 1). N1–N4
  continuam passando.
- **C3 e C4 continuam falhando, com saída que parece correta e predicado que não casa:**
  - C3: o prazo de 30 dias está ligado a "distribuidora | providenciar | alteração para a modalidade de faturamento
    convencional" (prazo "até 30 dias", início "solicitação"). O predicado pede "retorno" no objeto.
  - C4: há "art. 2º da REN 1.137/2025 | altera | item 134-A do Anexo I da REN 956/2021", e o fato do novo texto leva
    "nova redação de: item 134-A do Anexo I da REN 956/2021". O predicado exige tudo numa só tripla.
  - Não afrouxei os predicados pré-registrados. Ficam como `pendente` para decisão humana.
- **Atenção, recall:** 267 triplas contra 478 (Fase 2) e 678 (legacy) nas mesmas janelas. Parte da queda é esperada:
  a modalidade não gera mais tripla à parte, e o prazo e a condição viram qualificadores. Sem gold, não sei quanto é
  perda de fato. Essa é a pergunta central da rodada comparativa e do critério 1 do pré-registro (ΔF1 > −1 pp).
- Leitura informal de 12 qualificadores "condição" (seed 11): uns 10 são condições de fato; 2 são finalidade ou
  contexto ("equipamento com objetivo de permitir manobras"). Não é uma medida de precisão.

## Fase 5 — canonicalização sensível ao sentido normativo (§4.2, passo 5)

Três peças, cada uma atrás de uma flag em `canonicalization` (todas desligadas por padrão):

- **`veto` — `src/ontodisco/normative/veto_canonico.py`, sem LLM.** `compativel(a, b)` proíbe que duas formas de relação
  dividam o mesmo grupo canônico quando diferem em:
  - polaridade e extremos: com/sem, mínimo/máximo, inferior/superior, acima/abaixo… e negação oracional ("não
    pode", "é vedado"; "perdas não técnicas" é termo, não negação);
  - modalidade: obrigação × permissão × proibição × atributo (campo "obrigatório") × nenhuma;
  - direção: forma nua de adjetivo ou particípio × a mesma forma + "por" ("responsável" × "responsável por").
  `aplicar_veto` divide cada grupo em subgrupos compatíveis par a par; o id fica com a forma mais frequente.
  `unir_regencia` junta grupos que só diferem por uma preposição de regência final de verbo modal ("deve
  atender" / "deve atender a"). O pipeline aplica isso depois de `relation_dedup` e grava
  `relation_veto.json` no run. O checkpoint de `relation_dedup` continua sendo o bruto.
- **`qualificadores`:** os rótulos livres de qualificador passam pelo vocabulário fechado da Fase 4 antes da
  deduplicação; o rótulo extraído fica em `relation_original`.
- **`definitions` — `src/ontodisco/normative/definicoes.py`, EDC.** Uma definição por forma de relação, com
  `prompts/pt/relation_definition.txt` e o modelo da etapa `relation_dedup`, em lotes, com cache em
  `relation_definitions.json`. `deduplicate_relations(definitions=…)` embute "forma: definição" via
  `embedding_text_fn`.
- `scripts/eval/fase5_canonicalizacao.py` reproduz todas as medidas abaixo; `grupos_relacoes_v2.json` (fixture
  de regressão) sai dele.

**[Decisão] Ativa × passiva não é vetada.** A primeira versão do veto separava "deve atender a" de "deve ser
atendida por". O teste do pipeline mostrou o conflito: a etapa `relation_directions` já mantém formas inversas
numa relação e orienta cada ocorrência, e no piloto ela marcou "deve ser atendida por" como `inverted`. O veto de
direção ficou só para adjetivo ou particípio nu × "+ por". Nesse caso o classificador errou: marcou "responsável"
como `forward` ao lado de "responsável por".

**[Decisão] A modalidade separa fato de dever.** "deve verificar" e "verifica" não ficam no mesmo grupo. É a
leitura normativa do relatório, mas aumenta o número de relações. O critério 4 do pré-registro (duplicatas perdidas
não pioram) é o que decide se isso é aceitável. Sem gold, não dá para saber agora.

**[Decisão] O rótulo legado "modalidade" não conta como mapeado.** No piloto ele é a modalidade tarifária da BDGD
(objetos "COM", "CA", 762 de 780), homônimo da modalidade deôntica.

**Verificação (sem LLM, sobre os checkpoints de dezembro):**
- Run completo:
  - 3.856 → 4.011 relações canônicas;
  - 278 formas separadas, em 152 grupos: modalidade 229, polaridade 40, direção 9;
  - 9 uniões por regência.
- Piloto:
  - 1.861 → 1.906 relações;
  - 83 formas separadas, em 47 grupos;
  - 2 uniões.
- C7, C8, C9 (as duas variantes), C10 e C11 passam. N1–N4 continuam passando.
- Amostra manual de 30 grupos separados (seed 31): 25 aceitáveis e 5 questionáveis. Três destas foram corrigidas
  depois da amostra: passiva + "por", e "responsável por" tratado como dever. Restam dois casos de negação expressa de
  outro jeito ("sem representação" × "não possui"; "se não houver" × "ausência de"), separados sem necessidade.
- Rótulos de qualificador das triplas legacy do piloto: 13.474 ocorrências em 614 rótulos. 2.837 (21,1%) caem no
  vocabulário, sem contar o homônimo "modalidade": base normativa 1.193, condição 981, prazo 291, destinatário 221,
  exceção 102, início do prazo 45, vigência início 4. O resto é atributo de tabela ("grupo", "tipo", "unidade",
  "tamanho máximo"), que não é qualificador normativo e não deve ser forçado ao vocabulário. Regras recusadas depois
  de conferir os rótulos reais:
  - "redação dada por" aponta o ato que altera, o inverso de "nova redação de";
  - "período de referência", "duração" e "condição de operação" são descritivos.

**Verificação das definições (EDC), com LLM, numa amostra:**
- 357 formas: as dos grupos citados e mais 300 sorteadas do piloto (seed 20261209). Haiku 5.5, 26.216 / 49.337
  tokens, US$ 0,03.
- Cosseno do mcontriever, forma nua × "forma: definição":
  - 6 pares que deveriam ficar separados: média 0,835 → 0,787;
  - 5 pares que deveriam ficar juntos: 0,871 → 0,733.
- **As definições afastam todos os pares, não separam os ruins dos bons.** Os pares de polaridade continuam acima de
  0,9 mesmo com definição. Com o limiar do run (0,90), 2 pares ruins continuam acima dele (era 2), e os pares bons
  caem de 2 para 0.
- As definições em si são boas e explícitas, por exemplo: "permissão sem exigência de comunicação, oposta à versão com
  aviso". Quem não as aproveita é o embedding.
- Conclusão: com este encoder, `definitions` não substitui o veto, e a flag fica desligada.
- **[Divergência]** O relatório recomenda EDC para desfazer merges de polaridade oposta. Neste corpus e com o
  mcontriever, o efeito medido não sustenta isso.
- Não peço a rodada das definições no piloto inteiro (US$ 0,03 por 357 formas; ~1.900 formas daria ~US$ 0,20).
  Ela é barata, mas a amostra não mostra ganho. Se alguém quiser testar, a alternativa é usar as definições no prompt
  de verificação do cluster (`cluster_relations.txt`) em vez do embedding: o LLM lê a diferença que o encoder perde.

## Fase 6 — restrições aplicadas e semente (§4.2, passo 6)

- **`constraints.enforce`** (padrão `false`). `validate_constraints` (em `constraints.py`) roda depois da indução
  e marca com `ontology_misaligned: {relation_id, esperado}` cada tripla cujo par (tipo do sujeito, tipo do objeto),
  orientado por `relation_directions`, não desce de nenhum par domínio/imagem HARD da sua relação. Nenhuma tripla
  é descartada. O resultado vai para `triplets_validated.jsonl` e `constraints_enforce.json` no run.
- **`entity_canonicalization.seed_anchors_path`** (padrão `null`). `src/ontodisco/normative/ancoras.py` lê a lista
  `entidades:` da semente e, depois do `entity_dedup`, move para uma entidade por âncora
  (`ent_ancora_<rótulo>`) toda forma "<nome> [<tipo>]" cujo nome é alias e cujo tipo passa nos filtros. O
  log vai para `entity_anchors.json`. É determinístico e não usa LLM.
- **`configs/seeds/aneel_rag_pt_v2.yaml`** estende `aneel_rag_pt.yaml` sem alterá-la. Acrescenta a classe "Campo
  de dicionário de dados" (sob Informação, separada de Obrigação) e quatro âncoras: distribuidora, CCEE, ANEEL
  e ONS. Todos os aliases foram conferidos no `entity_dedup` do run completo; a contagem fica em
  `resources/baselines/fase6.json`. O único com 0 ocorrências é "distribuidoras", e é inofensivo.
- `scripts/eval/fase6_restricoes.py` reproduz as medidas e grava `grupos_entidades_v2.json`.

**[Decisão] Âncora por nome + filtro de tipo, não por embedding.** O homônimo é o problema: "Distribuidora
[valor padrão]", "Distribuidora [domínio de valores]" e "ONS [componente de custo]" são valores de tabela
BDGD/PRORET. O filtro de tipo (permitidos: agente, organização, entidade…; excluídos: bdgd, valor, padrão,
domínio, componente, custo, encargo…) separa esses casos sem LLM.

**[Decisão] Permissionária fica fora da âncora distribuidora.** É outro regime contratual (permissão).

**[Decisão] Marcar, não descartar.** A amostra (15 triplas marcadas do piloto, seed 6) mostra que a maioria é
**lacuna da hierarquia**, não tripla errada. Exemplo: "CDR119 valoração 9,84 R$" foi marcada porque "código
SISBASE" não está sob "Elemento de dado". Descartar perderia fatos corretos. A marca serve de fila de revisão da
hierarquia.

**Verificação (sem LLM):**
- Âncoras, run completo:
  - 45.091 → 45.085 entidades;
  - formas ancoradas: distribuidora 75 (vindas de 12 grupos), ANEEL 33 (2), CCEE 17 (2), ONS 28 (1);
  - o operador ONS foi separado de "ONS/NOS [encargo setorial]", que ficam em `ent_29892`.
- C12 e C13 (três variantes) passam.
- Enforce: no run completo, 17.969 triplas verificadas (com relação que tem restrição HARD) e 530 marcadas (2,95%);
  no piloto, 4.495 verificadas e 153 marcadas (3,4%).
- Custo: US$ 0.

## Fase 7 — filtro de qualificador faltante (§4.2, passo 7)

- `src/ontodisco/normative/qualificador_faltante.py`, só regex, sem LLM. Uma tripla normativa (obrigação, permissão,
  proibição ou direito) recebe `qualificador_faltante: [tipos]` quando o texto do seu dispositivo tem a pista e a
  tripla não tem o qualificador correspondente. As pistas:
  - condição: "desde que", "contanto que", "condicionado a";
  - exceção: "exceto", "salvo", "ressalvado";
  - prazo: "em até N", "no prazo de", "até N dias".
  O fato é mantido, e o dispositivo entra na fila de reextração.
- O dispositivo é o da Fase 1 quando existe; senão, `atribuir_dispositivos` o infere. As janelas legacy listam até
  11 artigos por tripla, e varrer todos daria falso positivo.
- Um tipo conta como presente quando um rótulo de qualificador canoniza para ele, ou quando a relação, o objeto ou
  o qualificador já trazem a pista ("prazo para providenciar…", "período mínimo").
- `scripts/export/filter_grounded_triplets.py --chunks <chunks.jsonl>` aplica a marca nas triplas mantidas e grava
  `fila_reextracao.jsonl`. Sem `--chunks`, a saída é a mesma de antes. Essa integração só foi exercida no nível de
  função: a CLI chama um juiz LLM, que não rodei nesta fase.
- `scripts/eval/fase7_qualificador_faltante.py` gera `resources/baselines/fase7.json` e
  `resources/baselines/fila_reextracao_piloto.jsonl`.

**Verificação no piloto legacy (23.908 triplas, US$ 0):**
- 2.193 triplas normativas, 458 marcadas: prazo 199, condição 197, exceção 137.
- 158 dispositivos na fila.
- Casos do relatório:
  - 18490 (art. 104, "desde que"): marcada `condição`;
  - 21342 (art. 565, "em até 30 dias"): marcada `prazo`;
  - 19437, que traz o prazo no nome da relação, não é marcada.
- **[Divergência]** A linha 17814 (`ponto de conexão | localização padrão | …`, art. 25 "exceto se tratar de")
  **não** é marcada. A relação é uma regra-padrão, não uma tripla deôntica, e o §4.2 passo 7 restringe a checagem
  às deônticas. Estender a exceção a qualquer tripla de dispositivo único é possível, mas fica para depois da
  medida de precisão.
- A precisão não foi medida. 30 marcadas (seed 7) estão em `fase7.json` → `amostra_para_anotacao`, para anotação
  humana.

## Fase 8 — ferramental de avaliação (§4.3)

- `scripts/eval/amostra_dispositivos.py`: amostra estratificada de dispositivos, com semente 20261209, tirada da
  última Expressão de cada Obra (55 Obras vigentes). Os estratos e tamanhos são os do relatório: REN texto 200, com
  100 dispositivos com pista ("desde que", "exceto", prazo, "nova redação"); PRODIST texto 130 e tabela 70; PRORET
  texto 130 e tabela 70. O script grava o modelo de anotação (`resources/baselines/gold_dispositivos_template.jsonl`, um
  dispositivo por linha, com `fatos: []` para preencher) e o manifesto.
- `scripts/eval/bootstrap_pareado.py`: placar por dispositivo e bootstrap pareado estratificado, com 10.000
  reamostras. Aplica os critérios de `configs/eval/criterio_ganho_v1.yaml`, que não foram editados.
  - Critério que precisa de dado ausente (gold de merge no 4, custos no 5) sai `nao_avaliado` e nunca conta como
    aprovado. `substitui` só fica `true` com os 5 critérios aprovados.
  - A saída marca `gold_sintetico` quando o gold tem esse marcador.
- Testes: `tests/unit/test_bootstrap_pareado.py`, com um gold **sintético**, marcado assim no próprio dado.
- **[Divergência]** O `score_gold.py` já existia e casa fatos por ensaio, sem qualificadores. Ficou intacto. O placar
  por dispositivo com acurácia de qualificador, que o §4.3 pede, está no `bootstrap_pareado.py`.
- **[Decisão]** A acurácia de qualificadores conta só fatos gold casados, conforme o §4.3. Um teste pegou a
  primeira versão, que contava todos.
- **[Decisão]** O casamento é estrito (texto normalizado, com `--mapa` opcional de canonicalização). O juiz LLM e a
  variante parcial do §4.3 ficam para quando houver gold; o `score_gold.py --semantic` já tem o juiz.
- Custo: US$ 0.

## Rodada comparativa no piloto — aguardando autorização

Estimativa feita com o custo medido por janela nas janelas dev:
- legacy com marcadores: US$ 0,061 por janela (fase 1);
- normativo: US$ 0,058 por janela (fase 4).

| Braço | Janelas | US$ estimado |
|---|---|---|
| Normativo (`configs/eval/pt_aneel_rag_pilot_normativo.yaml`) | 395 | ~23 |
| Legacy com marcadores (a extração legacy do piloto é anterior à Fase 1 e não tem `dispositivo`) | 395 | ~24 |
| **Total da extração** | 790 | **~47** |

O custo da canonicalização a jusante (dedup e restrições) não está incluído. Sem o gold, a rodada só dá
métricas-proxy e os critérios 3 e 5; os critérios 1, 2 e 4 precisam da anotação.

## Decisões D01–D15 (registro de decisões v1, 10/12/2026)

Cada linha: o que foi feito, o commit e a verificação executada. "—" na coluna de commit = decisão que só se
registra (vale sem mudança de código ou cabe a pessoas).

| ID | Status | Commit | Verificação executada |
|---|---|---|---|
| D04 | vale (veto mantém a separação fato × dever; o veto continua desligado em produção) | — | — |
| D08 | com Lero + anotador | — | — |
| D09 | com Lero + anotadores | — | — |
| D10 | espera o gold da REN | — | — |
| D11 | feito: merge `--no-ff` local em `dev`, sem push | `a29904a` | pytest no `dev`: 586 passed, 3 xfailed; testes de export com flags desligadas (byte a byte) passam |
| D12 | feito | `25b11eb` | ver D12 abaixo |
| D13 | vale (`definitions` desligada) | — | — |
| D15 | adiada | — | — |
| D01 | feito: C3 v2 = obrigação da âncora distribuidora no art. 565 com prazo "30 dias" e objeto com "alteração" ou "retorno+modalidade+convencional" | `55b4258` | `test_c3_prazo_art565_v2` passa na saída normativa; o controle negativo (permissão do consumidor + prazo no nome da relação, forma da linha 19437) não passa |
| D02 | feito: C4 v2 = `alteração` + fato com `nova redação de` no mesmo item da REN 956; vigência fora (L1) | `55b4258` | `test_c4_*_v2` passam nos arts. 2º e 3º da REN 1.137; com só uma das duas triplas, falham |
| D03 | feito: `configs/eval/criterio_ganho_v2.yaml` (mesmos 5 critérios e limiares da v1, mais os predicados v2 e L1); `bootstrap_pareado.py` usa a v2 por padrão | `55b4258` | teste confere que os critérios e a comparação da v2 são iguais aos da v1, e que o sha256 da v1 não mudou; os testes v1 de C3/C4 continuam `xfail`, agora com o motivo "decidido em D01/D02"; pytest: 595 passed, 3 xfailed |
| D05 | feito (regra provisória). A fonte oficial fica com Lero | `1159111` | `tests/unit/test_vigencia_derivada.py`; export do corpus completo (cópia do run): 55 Expressões vigentes (uma por Obra) e 98 substituídas, todas com `vigenciaOrigem "derivada"` e `statusVigencia` intacto. 53 RENs revogadas por "revoga" da REN 1.000, entre elas 414, 470 e 901, mas nenhuma está no acervo, então nenhuma Expressão ficou "revogada" |
| D14 | feito | `c48417e` | teste com o texto literal do art. 96, § 7º → § 6º; amostra de 20 casos com 19 corretos, e o único erro (lista "§ 5º e § 6º do Art. 162") virou exclusão e teste. Rechunk do acervo: mesmos ids e textos; remissões só acrescentadas, de 2.089 para 2.237, em 121 chunks |
| D06 | feito, US$ 2,25 (previsto ~2,60) | `4aaa7a9` | 3 rodadas por modo nas mesmas janelas dev (`output/eval/d06_variacao.json`). Triplas: legacy marcado 426–466 (média 447), normativo 267–274 (média 270). Cobertura de gatilhos: legacy 39–63% (média 51,8), normativo 74–78% (média 76,4). **Os dois efeitos do modo ficam fora da amplitude entre rodadas.** A queda de triplas é real, e não ruído; o legacy oscila muito mais na cobertura. Saída máxima por janela: 7.564 tokens |
| D07 | **parada antes de rodar**: a estimativa passa do teto de US$ 60 | — | ver "D07 — estimativa" abaixo |


### D12 — partes determinísticas ligadas

- **Separação pedida:** `aplicar_remissoes` só rodava quando `provenance.remissoes` estava ligada, e essa flag
  também acrescenta a linha "Remissões de …" ao Context. Agora há uma flag própria, `provenance.resolver_remissoes`:
  o `to_corpus` grava `meta.remissoes` sem tocar o Context, o texto ou a partição das janelas
  (`anexar_remissoes`). Para triplas já extraídas, `scripts/export/aplicar_remissoes_triplas.py` faz a resolução offline.
- **`provenance.obra_expressao`:** o export passa a ler esse valor da configuração do run quando
  `--obra-expressao/--no-obra-expressao` não é dado.
- **Configs de produção** (`configs/pt_aneel/pt_aneel_rag.yaml` e `configs/pt_aneel/pt_aneel_rag_pilot.yaml`): ligados
  `resolver_remissoes`, `obra_expressao` e `seed_anchors_path: configs/seeds/aneel_rag_pt_v2.yaml`. Ficam
  desligados `provenance.remissoes`, o veto, `definitions`, `constraints.enforce` e o modo normativo. Os
  padrões das dataclasses continuam desligados.
- **Verificação:**
  - Corpus do piloto com a config nova, comparado ao corpus montado pelo código-base do branch: mesmo `content`
    nos 10 documentos, mesmas janelas; 230 janelas ganham `meta.remissoes`.
  - Resolução offline nas 23.908 triplas legacy do piloto: 522 referências resolvidas (208 + 128 puras,
    117 + 69 mencionadas), o mesmo número da Fase 2.
  - Export de uma cópia do run do piloto: sem a chave na config, 0 nós Expression; com
    `provenance.obra_expressao: true` na config do run e sem flag na linha de comando, os nós aparecem.
  - `tests/unit/test_d12_deterministicos.py`.
- **Constatação que afeta D07:** o corpus do piloto de dezembro (`data/pilot/docs_struct.json`, 395 janelas) foi
  montado antes do limite de 3.000 caracteres por janela de tabela (`table_max_chars`). Com o código atual, mesmo
  no commit-base do branch (`8c8ff5e`), os mesmos 10 documentos dão **599 janelas**. Os +40 a +50% não vêm dos
  marcadores nem das remissões. O "395" do registro de decisões não é reproduzível sem voltar a partição antiga.

### D07 — estimativa (nenhuma chamada feita)

- **Janelas.** Os 10 documentos do piloto dão hoje 599 a 614 janelas, e não 395. O corpus de dezembro foi montado
  antes do limite de 3.000 caracteres por janela de tabela, e o commit-base do branch já dá 599 (ver D12). Nos
  corpora de D07, montados antes do D14: normativo 614 janelas, legacy com marcadores 604. Antes de rodar, o normativo
  precisa ser remontado com `data/pilot_d14/chunks.jsonl`; as remissões a mais podem mudar algumas janelas.
- **Custo de extração medido:**
  - piloto legacy de dezembro: US$ 29,84 em 395 janelas, US$ 0,0755 por janela, sobre o mesmo conteúdo;
  - janelas dev (D06, 3 rodadas): legacy marcado US$ 0,058 por janela, normativo US$ 0,050 por janela.
- **Custo de canonicalização medido no piloto:** US$ 6,08 (hierarquia 0,33, entidades 5,68, restrições 0,07). O dedup
  de relações e de tipos não ficou registrado, porque o run foi retomado de checkpoint; logo, US$ 6,08 é o mínimo.

| Braço | Janelas | Extração (custo dev / custo do piloto de dez.) | Canonicalização | Total |
|---|---|---|---|---|
| Legacy com marcadores | 604 | 35 / ≥ 30 | ≥ 6 | ≥ 36–41 |
| Normativo | 614 | 31 / ≥ 30 | ≥ 6 | ≥ 36–37 |
| **Dois braços** | 1.218 | **60–66** | **≥ 12** | **≥ 72–78** |

Pelas duas estimativas, a soma passa de US$ 60. Por D07, a rodada fica parada até nova autorização. Opções:
1. **Dois braços completos:** ~US$ 75–80.
2. **Subconjunto pareado dentro do teto:** cerca de 400 janelas por braço, dos mesmos documentos e com a mesma
   semente: ~US$ 43 de extração + ~US$ 8 de canonicalização.
3. **Só o normativo:** ~US$ 37, comparado com o legacy de dezembro. Esse legacy não tem `dispositivo` e usa outra
   partição, o que enfraquece o pareamento por dispositivo.

## Métricas-proxy

| Métrica | Linha de base (piloto) | Janelas dev, legacy | Janelas dev, fase 1 | Janelas dev, fase 2 | Janelas dev, fase 4 |
|---|---|---|---|---|---|
| Triplas | 23.908 | 678 | 449 | 478 | 267 |
| Triplas com 1 dispositivo | 0,24% | 0,0% | 100% (llm 100%, heurística 0%) | 100% (llm 100%) | 100% (llm 100%) |
| Offsets só de janela | 100% | 100% | 0% | 0% | 0% |
| Cobertura de gatilhos (pares cobertos/pares) | 55,8% (134/240) | 46,8% (22/47) | 39,1% (18/46) | 56,4% (22/39) | 78,0% (39/50) |
| — condição / exceção / prazo / início | 43,8 / 60,0 / 72,7 / 44,0% | 53,3 / 75,0 / 58,8 / 9,1% | 33,3 / 33,3 / 63,2 / 0% | 36,4 / 75,0 / 64,7 / 57,1% | 76,5 / 88,9 / 72,2 / 83,3% |
| Referências nuas em sujeito/objeto | 1.022 | — | 73 | 23 | — |
| Qualificadores fora do vocabulário | — | — | — | — | 0% (0/365) |
| Tokens de saída por janela (máx.) | — | — | 5.778 | — | 9.103 |

As janelas dev têm uma rodada por configuração. As variações de cobertura de gatilhos entre fases (39 → 56%) estão dentro
do que uma única rodada não permite separar de variância do modelo, com 39 a 47 pares. A comparação que vale é a do
piloto, com o critério pré-registrado.

## Custos de LLM

| Fase | Chamadas | Tokens (entrada/saída) | US$ |
|---|---|---|---|
| 0 | 0 | — | 0 |
| 1 | 10 janelas (+ reparos) | 63.258 / 47.168 | 0,61 |
| 2 | 12 janelas (+ reparos) | 74.830 / 54.038 | 0,69 |
| 3 | 0 | — | 0 |
| 4 | 12 janelas (+ reparos) | 91.042 / 50.039 | 0,70 |
| 5 | 9 lotes de definições (Haiku) | 26.216 / 49.337 | 0,03 |
| 6, 7, 8 | 0 | — | 0 |
| **Total** | | | **2,03** |

## Status dos casos de regressão

Estado após a Fase 0: 8 passam (C1-controle, C3-controle, N1, N2, N3, N4 × 3) e 21 estão em `xfail` (C1–C14).

Estado após a Fase 8: 26 passam e 3 estão em `xfail` (pendentes de decisão humana).

| Caso | Status | Fase |
|---|---|---|
| C1, C1c, C2, C2c | passa | 4 |
| C3 (art. 565) | xfail, pendente humano | 4 |
| C3-controle | passa | — |
| C4, C4-controle | xfail, pendente humano | 4 |
| C5 | passa | 2 |
| C6 | passa | 1 |
| C7–C11 | passam | 5 |
| C12, C13 (×3) | passam | 6 |
| C14 | passa (parcial: o dedup ainda funde entidades entre revisões) | 3 |
| N1–N4 | passam | — |

## Limitações conhecidas

- **L1 (D02):** a vigência de uma alteração costuma estar no artigo final do ato, que é outro dispositivo. A extração
  ancorada em um dispositivo não a liga à tripla de alteração. O C4 v2 não conta como "alteração com vigência
  resolvida".

## Pendências humanas

- Anotação do gold de 600 dispositivos e guia de anotação (§4.3).
- Leitura manual do PDF do NORKE (KGCW 2026), que não foi verificado no relatório.
- Fonte da vigência: `status_vigencia` é "vigente" em todos os 153 documentos, inclusive revisões substituídas (Fase 3).
- C3 e C4 (Fase 4): decidir se a saída do modo normativo está certa e o predicado pré-registrado é estreito demais,
  ou o contrário. Se o predicado mudar, a mudança deve ser versionada como um novo pré-registro, não como edição.
- Fase 7: anotar a amostra de 30 marcas `qualificador_faltante` (`resources/baselines/fase7.json`) para medir a precisão
  do regex antes de usar a fila para reextração paga.
- Fase 6: revisar as triplas `ontology_misaligned` como fila de lacunas da hierarquia (ex.: "código SISBASE" fora
  de "Elemento de dado").
- Fase 5: decidir se a separação fato × dever do veto ("deve verificar" × "verifica") é desejada; ela aumenta o número
  de relações em ~4% e precisa do gold para o critério 4.
- Remissão a parágrafo irmão ("o § 6º", dentro do art. 96) não é capturada por `chunker.remissoes()` (Fase 2).
