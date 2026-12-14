"""Read-only audit tools for the structural chunking: nothing here writes chunks, triples or corpora.

* ``criteria``: criteria C1-C10 over chunk JSONL files (also ``python -m src.ontodisco.chunking.audit``).
* ``baseline``: re-runs the previous windowing (``core.text_chunk``) to compare against.
* ``fidelity``: chunks must reproduce the normalized source; run by every ``python -m
  src.ontodisco.chunking`` invocation.
* ``inspect_sources``: what each source PDF/Markdown holds before chunking.
* ``triplas``: impact of the chunks on the extracted triples (triple -> device citation).

The matching primitives and normative triggers that the pipeline itself uses live in
``src.ontodisco.normative.dispositivos``, so library code never depends on this package.
"""
