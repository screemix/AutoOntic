# data/ (ignorado pelo git)

Insumos e corpora derivados. Só este README e o esqueleto (`.gitkeep`) são versionados.
Caminhos canônicos em `src/ontodisco/paths.py` (`raw()`, `interim()`, `processed()`, `ANNOTATION_DIR`).
Um caminho relativo numa config (`data/processed/...`) é resolvido a partir deste diretório
(ou de `AUTOONTIC_DATA_DIR`), seja qual for o cwd.

- `raw/` — documentos-fonte (PDFs ANEEL); `raw/<bench>/` — datasets de benchmark baixados pelos
  scripts de `scripts/benchmarks/` (`mine/essays.json`, `text2kgbench/<source>/<ontologia>/`, …).
- `interim/<corpus>/` — `docs.json`/`docs_struct.json`, `chunks.jsonl`, `triplets.raw.jsonl`
  (+ `.state.sqlite3`, estado de retomada da extração).
- `processed/<corpus>/` — `triplets.jsonl` filtrado (entrada do pipeline), com
  `.groundedness-cache.jsonl`, `.rejected.jsonl` e `.remissoes.jsonl` ao lado.
- `annotation/` — amostras para anotação (gold de passagens e de fusões).

`<corpus>` = `pt_aneel`, `pt_aneel_rag`, `pilot`, `pilot_d14`, `probe_3500`, …
Os benchmarks seguem o mesmo esquema: `processed/{mine,bie,clinrecs,musique,text2kgbench}/` guarda as
triplas extraídas (entrada do pipeline).

Logs vão para `logs/<corpus>/<etapa>.log` (opção `--log`); os relatórios de auditoria do chunking
(`<stem>.paginas_sem_ocr.json`, `.campos_nulos.json`, `.tabelas.json`, `.fidelidade.json`), para
`output/audit/<corpus>/` — nunca ao lado dos chunks.

Para migrar o layout antigo (arquivos planos em `data/`, `nos-fontes/`, `audit/`):
`python scripts/tools/migrar_layout_dados.py . --dry` e, conferido, sem `--dry`.
O manifesto das movimentações fica em `logs/reorg_moves.tsv`; `paths.relocated()` o consulta para
que runs anteriores à migração (que gravaram o caminho antigo no `run_metadata.json`) achem suas
triplas, por exemplo na webapp.

Para usar outro disco, defina `AUTOONTIC_DATA_DIR` / `AUTOONTIC_RAW_DIR`.
