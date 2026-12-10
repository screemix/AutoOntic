# Auditoria técnica — `regulatory_chunking` → `corpus_extraction`

## Contexto
Pedido: auditar (1) a janela de contexto entregue à extração, (2) a granularidade das triplas brutas e (3) a eficiência do prompt e da chamada ao LLM. Base de evidência: código atual (`chunker.py`, `to_corpus.py`, `corpus_extraction.py`, `openai_utils.py`, prompt `pt/prompt_1_with_types_and_qualifiers.txt`) e medições somente leitura sobre os artefatos do run de dez/2026: `data/pt_aneel_rag_docs_struct.json` (2.922 janelas), `data/pt_aneel_rag_vigente_docs_struct.json` (718 janelas) e `data/pt_aneel_rag_triplets.raw.jsonl` (136.622 triplas, Sonnet, ~US$ 166).

Ressalva: os números de triplas vêm do prompt **anterior** às correções do laudo (proibição de enumerações, valor com unidade). O piloto (`configs/pt_aneel/pt_aneel_rag_pilot.yaml`) ainda não rodou. Por isso vários achados precisam ser medidos de novo no piloto.

---

## 1. Janela de contexto — **adequada no tamanho, fraca na estrutura**

**Medições**
| | corpus histórico | corpus vigente |
|---|---|---|
| Janelas | 2.922 | 718 |
| Chars por janela (context + body), p50 / p99 / máx | 5.612 / 5.995 / 6.000 | 5.574 / 5.994 / 6.000 |
| Context, média / p99 / máx | 1.306 / 3.129 / 3.767 | 1.200 / 3.082 / 3.745 |
| Parcela do context | 24% | 22% |
| Chunks por janela, p50 / p90 / máx | 8 / 16 / 28 | 7 / 15 / 25 |
| Janelas com status misto | 13 | 0 |

**Veredito**
- **Entrada: não há risco de estouro.** Prompt de sistema (7.894 chars, ~2,2k tokens) + janela (~1,6k tokens) dão ~3,8k tokens, muito abaixo da janela de qualquer modelo Claude. Nenhuma janela passa de 6.000 chars e nenhum chunk é cortado (`to_corpus.build_document`), então a semântica de cada dispositivo fica preservada.
- O limite de 512 tokens do chunker (`EMBEDDING_MAX_TOKENS`, mcontriever) é uma restrição de RAG/embedding, **não** da extração. A extração recebe pacotes de cerca de 8 chunks. Ele não prejudica a extração, mas também não a orienta.
- **Saída: aqui está o risco real.** Uma janela gera 46,8 triplas em média, 161 no p99 e 257 no máximo. A ~70–90 tokens por tripla, o p99 fica entre 11k e 14k tokens e o máximo passa de 20k. Isso supera `ANTHROPIC_MAX_TOKENS = 16000` (`openai_utils.py:202`): o JSON vem truncado, `parse_response` falha e a janela inteira é perdida ou chamada de novo.
- **Contexto desalinhado do corpo.** `to_corpus._context` empilha o breadcrumb e o `contexto` de até 28 chunks sem dizer qual linha pertence a qual trecho do body. O body também não tem marcadores entre chunks. O modelo não sabe a que dispositivo cada fato pertence. A atribuição é recuperada depois, por heurística (`triplas.py`, 84% localizadas). No corpus antigo, 6,2% das triplas têm sujeito ou objeto que só aparece literalmente no context: é risco de vazamento do contexto.
- **Breadcrumbs redundantes.** O rótulo do ato e a hierarquia ("REN 1000/2021 > Título I > Cap. II > …") se repetem em cada linha. Isso ocupa 22–24% da entrada com pouco ganho. O custo é baixo, porque a entrada é barata (ver §3).
- **Instrução de contexto errada.** A linha 11 do prompt PT diz que "Context" "repete o final do trecho anterior", o que só vale para janelas por caractere. No modo estrutural, o context é breadcrumb mais enunciados ancestrais. Além disso, `extract_window` (`corpus_extraction.py:133-142`) acrescenta um sufixo **em inglês** que repete essa instrução com outra semântica. O resultado é um prompt bilíngue e contraditório.

## 2. Granularidade das triplas — **densa demais e com objetos-enunciado**

**Medições (136.622 triplas brutas)**
- 11,5 triplas por 1k chars de body (p50 9,8; p99 39,8). Só 24 janelas ficaram vazias.
- Objeto com mais de 8 palavras: **13,3%**. Objeto com vírgula, "e", "ou" ou ";" (excluindo citações normativas): **15,4%**. São enumerações e enunciados.
- Relações mais frequentes que indicam objeto-enunciado: `descrição` (5.883), `definição` (2.972), `obrigação` (2.735), `especificação` (1.839), `finalidade` (1.388), `objetivo` (1.232).
- Relações redundantes com o tipo ou com aliases: `instância de` (1.997, repete `subject_type`), `sigla` (2.833), `nome completo` (916).
- Vocabulário aberto: **6.265 relações distintas** e **2.230 tipos distintos**. O `relation_dedup` depois reduziu as relações em 43,6%, e tudo isso custa chamadas ao LLM.
- 5.753 duplicatas exatas dentro do mesmo documento (4,2%).
- **Tabelas:** 948 janelas majoritariamente de tabela (32%) geraram 47.984 triplas (35%), com `campo`, `tipo de dado` e `informação requerida` (dicionário da BDGD). São a origem da super-raiz "entidade bdgd" (laudo, crítica 1).
- Por família: PRODIST 100k, PRORET 30k, REN 6k.

**Veredito**
- A estrutura (s, st, r, o, ot, qualifiers) está correta e é validada com rigor (`parse_response`).
- O tamanho não está bom. Cerca de 15–25% das triplas carregam um enunciado ou uma lista no objeto. Elas incham o dedup de entidades e o estágio C, e o filtro agora descarta as enumerações **depois** de pagar a saída.
- Faltam três coisas:
  - modelagem normativa: modalidade (deve, pode, vedado), prazo e destinatário como qualificadores;
  - exemplo do domínio: o único exemplo é sobre Marie Curie;
  - um vocabulário preferencial de relações vindo da semente.

## 3. Eficiência da extração — **custo dominado pela saída**

**Medições e estimativa de custo** (Sonnet a US$ 2 / US$ 10 por M tokens; US$ 166 / 2.922 = US$ 0,057 por janela)
- Entrada: ~3,8k tokens, ~US$ 0,008 (cerca de 13%).
- Saída: ~5k tokens, ~US$ 0,05 (cerca de 87%). Isso bate com 46,8 triplas × ~240 chars de JSON compacto, mais a indentação.

**Achados**
1. **Saída prolixa.** O exemplo do prompt é JSON indentado e o modelo imita. `"qualifiers": []` vazio aparece em 65% das triplas. O tipo da entidade se repete em cada tripla, o que também permite tipos diferentes para a mesma entidade na mesma janela (crítica 6: "reatância de dispersão (x1)" com 3 a 4 tipos).
2. **`effort` não chega ao `claude_cli`.** `_claude_cli_completion` (`openai_utils.py:347`) ignora `self.effort`. Se houver pensamento adaptativo, ele é cobrado como saída. Isso não foi medido, porque não há uso por janela registrado.
3. **O caminho com Context não tem reparo de formato.** `extract_window` chama `get_completion` direto, e não `extract_triplets_from_text`, que repete a chamada com o erro anterior. Uma tripla inválida em 47 descarta a janela inteira (cerca de 5k tokens). O retry por passada (`retry_passes=2`) refaz tudo, sem dizer ao modelo o que corrigir.
4. **Custo mal contabilizado.** `tokens_in` soma `cache_read` e `cache_creation` a preço cheio (`openai_utils.py:377`). O custo reportado fica superestimado e esconde o ganho de cache do prompt de sistema.
5. **Modelo.** A extração usa Sonnet (`stage_models.extraction` no piloto). O Haiku custa 1/20 por token. Não há medição de qualidade comparando os dois.
6. **Tabelas pelo LLM.** 32% das janelas são tabelas que `tables.py` já parseia em linhas e cabeçalho. A extração determinística seria exata e sem custo de LLM.
7. **Tamanho da janela.** Como o custo escala com a saída, que é proporcional ao texto, aumentar a janela quase não reduz custo. Só dilui os ~2,2k tokens fixos do prompt, que são baratos e cacheáveis. Ao mesmo tempo, aumenta o risco de truncamento e a perda de recall em janelas longas. **Manter cerca de 6.000 chars** e limitar as janelas densas.

---

## Recomendações priorizadas

| # | Ação | Arquivos | Ganho esperado |
|---|---|---|---|
| R1 | Prompt estrutural PT: corrigir a linha 11 e mover o sufixo inglês de `extract_window` para o arquivo do idioma (`pt/…` e `en/…`), sem string fixa no código | `corpus_extraction.py:133`, `prompts/pt/prompt_1_…txt` | coerência e menos vazamento do contexto |
| R2 | Saída compacta: JSON minificado, `qualifiers` omitido quando vazio, exemplo não indentado | prompt PT/EN; `parse_response` já aceita a ausência (`row.get("qualifiers", [])`) | cerca de 25–35% de tokens de saída |
| R3 | Formato com tabela de entidades por janela: `{"entities": {nome: tipo}, "triplets": [...]}`, convertido para o formato atual em `parse_response` (os consumidores não mudam) | `corpus_extraction.parse_response`, prompt, testes em `tests/unit/test_extraction_windows.py` | mais 15–20% de saída e um tipo por entidade |
| R4 | Exemplo ANEEL no prompt (obrigação com prazo e modalidade como qualificadores, definição, valor com unidade, citação inteira) e lista de relações preferenciais vinda da semente (`configs/seeds/aneel_rag_pt.yaml`) | prompt PT | menos objetos-enunciado e menos relações distintas, logo `relation_dedup` mais barato |
| R5 | Teto de saída: no `to_corpus`, limitar chunks por janela de tabela (ou orçamento por linhas) e, no `extract_window`, reparo de formato com o erro anterior, como em `extract_triplets_from_text` | `to_corpus.build_document`, `corpus_extraction.extract_window` | elimina truncamento e retries cegos |
| R6 | Marcar a origem: numerar as entradas do context (`[k] breadcrumb`) e pedir `"src": k` por tripla, mapeado para `regulatory_chunk_ids[k]` no export | `to_corpus._context`, `parse_response`, `work()` | citação por dispositivo sem heurística (hoje 84%) |
| R7 | Passar `effort` ao `claude_cli` (verificar a flag suportada pela CLI) e registrar tokens por janela no payload ou log | `openai_utils._claude_cli_completion`, `corpus_extraction.work` | mede e corta o pensamento oculto |
| R8 | Corrigir a contabilidade de cache (preço de leitura de cache separado) | `openai_utils.py:377`, `calculate_cost` | custo reportado correto |
| R9 | Tabelas da BDGD e dicionários de dados: extração determinística a partir de `TableRegion` (cabeçalho → relação), sem LLM | novo módulo em `src/ontodisco/chunking/`, reusando `tables.py` | cerca de 35% das triplas sem custo e sem ruído de tipos |
| R10 | A/B no piloto: Sonnet × Haiku e prompt atual × R1–R4, com métricas de groundedness (`filter_grounded_triplets.py`), localização (`triplas.py`), triplas por 1k chars, objetos com mais de 8 palavras e enumerações, relações distintas e US$ por janela | `configs/pt_aneel/pt_aneel_rag_pilot.yaml` | decisão de modelo com base em dados |

Ordem sugerida: R1 → R2 → R5 → R7/R8 (baratos, sem risco), depois R10 para medir, e então R3, R4, R6 e R9 conforme o resultado do piloto.

## Estado das recomendações

| # | Estado | Onde |
|---|---|---|
| R1 | Implementado. As regras de "Context" saíram do código e foram para `prompts/{pt,en,ru}/context_rules.txt` (chave `triplet_extraction_context`). O texto em pt cobre os dois modos de janela. O texto em en é o sufixo antigo, sem mudança. A frase errada do prompt pt foi removida | `openai_utils.py`, `corpus_extraction.extract_window`, prompts |
| R2 | Implementado no pt. Pede JSON compacto, omite `qualifiers` vazio e o exemplo ficou numa linha (2.150 → 1.085 chars). `parse_response` devolve `qualifiers: []` quando falta. Os prompts en e ru não mudaram, para preservar os benchmarks | `prompts/pt/prompt_1_…`, `corpus_extraction.parse_response` |
| R5 | Implementado. Uma janela com chunk de tabela usa `extraction.table_max_chars` (3.000 nas configs RAG), via `to_corpus --table-pack-chars`. **Sem config nem flag, não há limite próprio**, e os outros presets não mudam. O caminho com Context passa pelo reparo de formato (`extract_triplets_from_text(text, context=, validate=parse_response)`), e janelas sem Context também. **Truncamento não é reparado nem repetido**: `OutputTruncatedError` (`stop_reason == "max_tokens"` no anthropic e na CLI, quando ela informa, ou JSON cortado no fim) sai sem retry de transporte e sem reparo. Só a passada seguinte (`retry_passes`) tenta de novo | `to_corpus.py`, `pipeline.ExtractionConfig`, `configs/pt_aneel_rag*.yaml`, `openai_utils.py` |
| R7 | Implementado. `llm.effort` chega ao `claude -p --effort` e entra na assinatura do checkpoint só quando definido. Os tokens de cada janela somam as tentativas de reparo, e o fim da extração mostra p50, p90 e máximo da saída por janela | `openai_utils.py`, `corpus_extraction.run_driver` |
| R8 | Implementado. O custo pondera leitura de cache em 0,1×, escrita de 5 min em 1,25× e escrita de 1 h em 2×. As contagens de tokens continuam brutas | `openai_utils._billable_input` |
| R3, R4, R6, R9, R10 | Pendentes, para depois do piloto | — |

**Efeito medido sem LLM (corpus vigente):** foi regenerado com a config atual num diretório de rascunho. O `content` ficou idêntico (2.982.578 chars). As janelas passaram de 718 para 1.015, e as que têm tabela de 299 para 504. O tamanho das janelas com tabela caiu de p50 5.595 / máx 5.996 para p50 2.579 / máx 2.999 chars. O custo extra é repetir o prompt de sistema (cerca de 0,65 M tokens de entrada), pequeno diante da saída.

**Revisão da implementação:** corrigida uma rajada de até 45 chamadas por janela truncada. O retry de transporte (5×), o reparo (3×) e as passadas (3×) se multiplicavam. Agora uma janela truncada custa no máximo uma chamada por passada. Também deixou de existir o limite de tabela aplicado por padrão a qualquer config. Conferido byte a byte: `--config configs/pt_aneel/pt_aneel_rag.yaml` gera 1.015 janelas, e com `--table-pack-chars 0` o resultado é idêntico ao `data/pt_aneel_rag_vigente_docs_struct.json` atual (718 janelas).

**Ainda falta:**
- Regenerar `data/pt_aneel_rag_vigente_docs_struct.json` com o comando da config.
- Medir no piloto (R10) os tokens de saída por janela e o efeito de R2 e de `effort`.
- Escolher um valor de `llm.effort` para a extração. O padrão continua `None`, o que deixa o comportamento antigo.

## Verificação
- As medições podem ser reproduzidas com o script Python somente leitura usado nesta auditoria (estatísticas de janelas, triplas por janela e por 1k chars, objetos longos ou com enumeração, top de relações, parcela de tabelas), rodado sobre `data/pt_aneel_rag_*`.
- Para cada recomendação implementada: `pytest tests/unit/test_extraction_windows.py tests/unit/test_regulatory_chunking.py tests/unit/test_pt_adaptation.py` e o piloto de 10 documentos com `scripts.tools.pilot_checklist`, comparando as métricas do R10 antes e depois.

## Reprodução das medições (somente leitura)

```python
# python -I este_script.py, na raiz do repositório
import json, collections, re
def q(xs):
    xs = sorted(xs); n = len(xs)
    return dict(n=n, mean=round(sum(xs) / n, 1), p50=xs[n // 2], p90=xs[int(n * .9)], p99=xs[int(n * .99)], max=xs[-1])

docs = json.load(open("data/pt_aneel_rag_docs_struct.json", encoding="utf-8"))
win = {f'{d["id"]}::{i}': w for d in docs for i, w in enumerate(d["windows"])}
print("chars/janela", q([w["end"] - w["start"] + len(w["context"]) for w in win.values()]))
print("context", q([len(w["context"]) for w in win.values()]))
print("chunks/janela", q([len(w["meta"]["regulatory_chunk_ids"]) for w in win.values()]))

rows = [json.loads(l) for l in open("data/pt_aneel_rag_triplets.raw.jsonl", encoding="utf-8") if l.strip()]
per = collections.Counter(r["source_chunk_id"] for r in rows)
print("triplas/janela", q([per.get(k, 0) for k in win]))
print("objeto > 8 palavras", sum(len(r["object"].split()) > 8 for r in rows) / len(rows))
print("objeto com enumeração", sum(bool(re.search(r",| e | ou |;", r["object"])) and not re.search(r"art\.|nº|Resolu", r["object"]) for r in rows) / len(rows))
print("relações distintas", len({r["relation"].lower() for r in rows}))
print(collections.Counter(r["relation"].lower() for r in rows).most_common(25))
```
