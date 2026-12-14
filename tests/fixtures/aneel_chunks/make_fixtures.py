"""Regenerate the page fixtures used by tests/unit/test_regulatory_chunking.py.

Each fixture is the *unmodified* pdftotext output (raw and -layout) of a few pages
of a PDF in data/raw/ (src.ontodisco.paths.RAW_DIR), with the physical page numbers, so the tests run without
the PDFs or poppler:

    python -m tests.fixtures.aneel_chunks.make_fixtures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.ontodisco.corpus.pdf_to_corpus import pdf_pages
from src.ontodisco.paths import RAW_DIR

# file -> pages and why they were picked
PAGES = {
    "ren_1000_2021_consolidada.pdf": [1, 2, 14, 15, 19, 51, 119, 171, 172],
    # 1-2: epígrafe, Art. 1º/2º with superseded inciso wording; 14-15: Art. 42 across pages
    # (Leis.org footer in between); 19: revoked alínea + "deste artigo"; 51: Art. 160 (superseded
    # caput with incisos I-V); 119: superseded Seção title; 171-172: Art. 668 with "II-A:" inciso
    "ren_1095_2024.pdf": [1, 2, 3, 4, 5, 6],                  # whole act: quoted art. 659-A, Art. 14 inline
    "prodist_modulo_8_v14.pdf": list(range(1, 15)),
    # contiguous (item numbering is validated by sequence). 5-6: item 26 / 26.5; 11: page without
    # text layer; 13-14: Tabela 2 across pages
    "prodist_modulo_8_v13.pdf": [1, 2, 3, 4, 5],                # item 26 in the previous revision
    "ren_1137_2025.pdf": [1, 9, 10, 11],                       # Tabela 15 inside quoted text, 2 parts
}


def main() -> int:
    out_dir = Path(__file__).parent
    for name, pages in PAGES.items():
        path = RAW_DIR / name
        raw, layout = pdf_pages(path), pdf_pages(path, layout=True)
        data = {"arquivo": name, "paginas": [{"numero": p, "raw": raw[p - 1], "layout": layout[p - 1]}
                                             for p in pages]}
        (out_dir / f"{path.stem}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, pages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
