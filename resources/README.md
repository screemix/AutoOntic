# resources/

Entradas curadas e pequenas, versionadas. Nada aqui é sobrescrito por um comando do pipeline.

- `gold/` — anotações manuais e snapshots anotados usados como referência
  (`triplas_rotulos.jsonl`: 167 rótulos manuais; `triplas_anotadas.jsonl`: snapshot da saída de
  `src/ontodisco/chunking/audit/triplas.py` que acompanha os rótulos).
- `baselines/` — resultados de referência das fases de avaliação (`baseline_v0.json`, `fase*.json`,
  `d14.json`) e o modelo de anotação de dispositivos. Os scripts de `scripts/eval/` continuam
  gravando em `output/eval/` (ignorado); para atualizar uma referência, copie a saída para cá de
  propósito e commite.
