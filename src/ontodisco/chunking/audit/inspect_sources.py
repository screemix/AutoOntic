"""Etapa 2: per-PDF inspection (pages, text layer, structure, tables, annexes).

    python -m src.ontodisco.chunking.audit.inspect_sources --input data/raw --output output/audit/pt_aneel/inspecao_fontes.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from src.ontodisco.chunking.extract import load_source

_PATTERNS = {
    "artigos": r"(?m)(?:^|(?<=[.:;\"“] ))Art\.\s*\d+",
    "paragrafos": r"§\s*\d+\s*[º°]|Parágrafo único",
    "incisos": r"(?:^|[:;.)]\s|;\s(?:e|ou)\s)[IVXLC]{1,6}\s*[-–]\s",
    "alineas": r"(?:^|[:;.]\s|;\s(?:e|ou)\s)[a-z]\)\s",
    "titulos": r"T[ÍI]TULO\s+[IVXLC]+\b",
    "capitulos": r"CAP[ÍI]TULO\s+[IVXLC]+\b",
    "secoes_ren": r"(?m)(?:^|(?<=[.:] ))Se[çc][ãa]o\s+[IVXLC]+\b",
    "secoes_prodist": r"(?m)^Se[çc][ãa]o\s+\d+\.\d+\b",
    "itens_prodist": r"(?m)^\d{1,3}(?:\.\d{1,3})*(?:-[A-Z])?\.\s+\S",
    "legendas_tabela": r"(?m)^(?:Tabela|Quadro)\s+\d+[A-Z]?\s*[–-]",
    "anexos": r"(?m)^ANEXO\b",
    "notas_redacao_dada": r"\(Reda[çc][ãa]o dada",
    "notas_revogado": r"\(Revogad[oa]",
    "notas_incluido": r"\((?:Inclu[íi]d[oa]|Reda[çc][ãa]o acrescida|Acrescid[oa])",
    "equacoes": r"Equa[çc][ãa]o\s+\d+\s*[–-]",
}


def inspect(path: Path) -> dict:
    src = load_source(path)
    meta = src.meta
    n = len(src.pages)
    sem_texto = src.pages_without_text
    fffd_pages = [p.number for p in src.pages if p.fffd]
    counts = {k: len(re.findall(v, src.flow)) for k, v in _PATTERNS.items()}
    return {
        "arquivo": path.name,
        "familia": meta.familia,
        "tipo_ato": meta.tipo_ato, "numero": meta.numero, "ano": meta.ano, "modulo": meta.modulo,
        "versao": meta.versao, "versao_fonte": meta.versao_fonte,
        "ultima_alteracao_citada": meta.ultima_alteracao, "anexo_de": meta.anexo_de,
        "campos_nulos": meta.nulos,
        "paginas": n,
        "paginas_sem_texto": sem_texto,
        "pct_paginas_sem_texto": round(100 * len(sem_texto) / n, 1) if n else 0.0,
        "precisa_ocr": bool(sem_texto),
        "paginas_com_U+FFFD": fffd_pages,
        "total_U+FFFD": sum(p.fffd for p in src.pages),
        "contagens": counts,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    paths = sorted(Path(args.input).glob("*.pdf"))
    report = [inspect(p) for p in paths]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in report:
        print(f"{r['arquivo']}: {r['paginas']} págs, sem texto {r['pct_paginas_sem_texto']}%, "
              f"U+FFFD {r['total_U+FFFD']}, versao={r['versao']!r}")
    return 0


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    sys.exit(main())
