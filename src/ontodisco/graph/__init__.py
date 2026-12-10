"""Views of a finished pipeline run, shared by the CLIs in scripts/ and the webapp.

* ``kg_graph``: raw triplets -> canonical (entity, relation, entity) graph (kg-gen schema),
  plus the type/relation/entity resolvers the exporters reuse.
* ``hierarchy_viz``: the induced type hierarchy as a searchable, self-contained HTML page.
* ``constraints_viz``: the induced domain/range constraints, same format.

Runs are read with ``src.ontodisco.core.checkpoints``; nothing here calls an LLM.
"""
