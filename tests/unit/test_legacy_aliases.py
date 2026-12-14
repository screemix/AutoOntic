"""Old flat module names keep resolving (src/ontodisco/_legacy.py): pickled checkpoints depend on it."""
import importlib
import subprocess
import sys

import pytest

from src.ontodisco import _legacy


@pytest.mark.parametrize("old,new", sorted(_legacy.ALIASES.items()))
def test_old_name_is_the_same_module_object(old, new):
    assert importlib.import_module(old) is importlib.import_module(new)


def test_real_module_keeps_its_own_spec():
    importlib.import_module("src.ontodisco.relation_dedup")
    assert importlib.import_module("src.ontodisco.dedup.relation_dedup").__spec__.name == \
        "src.ontodisco.dedup.relation_dedup"


def test_unpickling_an_old_name_needs_no_prior_import():
    """A script that only calls pickle.load on a pre-split checkpoint (GLOBAL opcode, old module)."""
    program = ("import pickle; "
               "cls = pickle.loads(b'csrc.ontodisco.relation_dedup\\nRelationDeduplicationResult\\n.'); "
               "print(cls.__module__)")
    out = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "src.ontodisco.dedup.relation_dedup"


def test_unknown_names_still_fail():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.ontodisco.no_such_module")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.ontodisco.utils.no_such_module")
