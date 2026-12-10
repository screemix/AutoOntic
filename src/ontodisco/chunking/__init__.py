"""Structural chunking of ANEEL regulations (REN and PRODIST) for retrieval.

Each chunk carries enough metadata to be cited on its own: act, number,
year, version, full device path (Art./§/inciso/alínea or PRODIST item),
pages and validity status. See ``docs/reports/RELATORIO_CHUNKING.md``.

This package is independent of the triplet-extraction windows
(``src/ontodisco/core/text_chunk.py``); it reuses only the PDF helpers of
``src/ontodisco/corpus/pdf_to_corpus.py``.
"""
