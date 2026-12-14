"""Module names of the flat layout, before ``src/ontodisco`` was split into subpackages.

Checkpoints pickled before that split store their classes under the old names
(``src.ontodisco.relation_dedup.RelationDedupResult``, ``src.ontodisco.constraints...``) and
``pickle.load`` imports them by name; old ``mock.patch`` strings do the same. :class:`LegacyAliasFinder`
makes ``import src.ontodisco.<old>`` return the module that now holds the code -- the very same
module object, so isinstance checks and patches reach the real thing. It replaces the 24 five-line
alias modules that used to sit in ``src/ontodisco/`` and ``src/ontodisco/utils/``.

Registered by ``src/ontodisco/__init__.py``; nothing else needs to import this module.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys

_PKG = "src.ontodisco"

# old name -> current module
ALIASES: dict[str, str] = {
    f"{_PKG}.{old}": f"{_PKG}.{new}" for old, new in {
        "ancoras": "normative.ancoras",
        "constraints": "hierarchy.constraints",
        "corpus_extraction": "corpus.corpus_extraction",
        "definicoes": "normative.definicoes",
        "entity_dedup": "dedup.entity_dedup",
        "hierarchy_induction": "hierarchy.hierarchy_induction",
        "literals": "core.literals",
        "normativo": "normative.normativo",
        "pdf_to_corpus": "corpus.pdf_to_corpus",
        "pipeline": "core.pipeline",
        "provenance": "core.provenance",
        "qualificador_faltante": "normative.qualificador_faltante",
        "quality_metrics": "metrics.quality_metrics",
        "relation_context": "normative.relation_context",
        "relation_dedup": "dedup.relation_dedup",
        "remissoes": "normative.remissoes",
        "text_chunk": "core.text_chunk",
        "type_dedup": "dedup.type_dedup",
        "veto_canonico": "normative.veto_canonico",
        "utils.dedup_base": "dedup.dedup_base",
        "utils.llm_client": "llm.llm_client",
        "utils.logging_config": "logging_config",
        "utils.openai_utils": "llm.openai_utils",
        "utils.usage_gate": "llm.usage_gate",
    }.items()
}
# old packages that no longer exist: an empty package, so their aliased children import
LEGACY_PACKAGES = frozenset({f"{_PKG}.utils"})


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str | None):
        self.target = target

    def create_module(self, spec):
        return None  # a fresh placeholder; exec_module swaps in the real module

    def exec_module(self, module):
        if self.target is None:  # legacy package: stays an empty package
            return
        # The import system returns whatever sys.modules holds after exec_module.
        sys.modules[module.__name__] = importlib.import_module(self.target)


class LegacyAliasFinder(importlib.abc.MetaPathFinder):
    """Resolves the names in :data:`ALIASES` and :data:`LEGACY_PACKAGES`; ignores everything else."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname in ALIASES:
            return importlib.machinery.ModuleSpec(fullname, _AliasLoader(ALIASES[fullname]))
        if fullname in LEGACY_PACKAGES:
            return importlib.machinery.ModuleSpec(fullname, _AliasLoader(None), is_package=True)
        return None


def install() -> None:
    """Put the finder first on ``sys.meta_path`` (once): a leftover directory of the old layout
    on disk must not win over the alias."""
    if not any(isinstance(f, LegacyAliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, LegacyAliasFinder())
