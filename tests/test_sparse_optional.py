from importlib.util import find_spec
import pytest


def test_structure_without_compiler():
    from torchising.sparse_structure import solve_sparse_structure

    if find_spec("torchising._structure") is None:
        with pytest.raises(RuntimeError, match="C[+][+]"):
            solve_sparse_structure(([], []), [], linear=[1])
    else:
        assert solve_sparse_structure(([], []), [], linear=[1]).best_energy == 0
