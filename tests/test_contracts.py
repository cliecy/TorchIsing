"""Contracts that users rely on: duplicate edges, precision, backends, counters."""

import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
import numpy as np
import pytest
import torch
import torchising as ti
from torchising import dispatch
from torchising.polish import improve

native = pytest.mark.skipif(
    not find_spec("torchising._native"), reason="requires C extension"
)


@pytest.mark.parametrize("mode", ["single", "pairs", "shuffle", "hybrid", "colored"])
@pytest.mark.parametrize("edges", [([0, 1], [1, 0]), ([0, 0], [1, 1])])
def test_repeated_edges_are_rejected(mode, edges):
    with pytest.raises(ValueError, match="repeated undirected edges"):
        ti.solve_sparse(edges, [-2, -3], linear=[0, 0], mode=mode)


@native
def test_documented_merge():
    i, j, v = np.array([0, 1, 0]), np.array([1, 0, 1]), np.array([-2.0, -3.0, 1.0])
    pairs, where = np.unique(np.sort(np.c_[i, j], 1), axis=0, return_inverse=True)
    out = ti.solve_sparse(
        pairs.T, np.bincount(where.ravel(), v), linear=[0, 0], mode="single"
    )
    assert out.best_energy.item() == -4


@native
def test_colored_scores_in_fp32():
    # The edge weight 2**24 + 1 has no FP32 representation.
    def solve(mode):
        return ti.solve_sparse(
            [[0], [1]], [-16777217], linear=[-1, -1], mode=mode, device="cpu"
        )

    exact, rounded = solve("hybrid"), solve("colored")
    assert exact.best_solution.tolist() == rounded.best_solution.tolist() == [1, 1]
    assert exact.best_energy.item() == -16777219
    assert exact.energies.dtype == torch.float64
    assert rounded.best_energy.item() == -16777218
    assert rounded.energies.dtype == torch.float32


def test_missing_extension(tmp_path):
    """Run a copy of the package without its compiled extension."""
    source = Path(ti.__file__).parent
    ignore = shutil.ignore_patterns("*.so", "*.pyd", "__pycache__")
    shutil.copytree(source, tmp_path / "torchising", ignore=ignore)
    code = """
import sys
# An editable install would otherwise still find the compiled module.
sys.meta_path = [f for f in sys.meta_path if "Editable" not in repr(f)]
import warnings, torch, torchising as ti
from importlib.util import find_spec
assert not find_spec("torchising._native")
Q = [[1, -3], [0, 1]]
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    out = ti.solve(Q, steps=10, device="cpu")
assert out.best_energy.item() == -1
assert out.solver_metadata["backend"] == "torch"
assert "not built" in out.solver_metadata["fallback_reason"]
assert [w.category for w in seen] == [RuntimeWarning], seen
with warnings.catch_warnings():
    warnings.simplefilter("error")
    ti.solve(Q, steps=10, device="cpu", backend="torch")
try:
    ti.solve(Q, device="cpu", backend="native")
except ValueError as exc:
    assert "native unavailable" in str(exc)
else:
    raise AssertionError("explicit backend must fail")
try:
    ti.solve_sparse([[0], [1]], [-3], linear=[1, 1])
except RuntimeError as exc:
    assert "C compiler" in str(exc)
else:
    raise AssertionError("sparse CPU search needs the extension")
out = ti.solve_sparse([[0], [1]], [-3], linear=[1, 1], mode="colored")
assert out.best_energy.item() == -1
"""
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)


def test_fallback_reasons(monkeypatch):
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    f32, f64 = torch.float32, torch.float64
    monkeypatch.setattr(dispatch, "find_spec", lambda name: None)
    assert dispatch.fallback_reason(cpu, f32, 8, 8)[1]
    assert dispatch.fallback_reason(cuda, f32, 8, 8) == ("Triton is not installed", True)
    assert not dispatch.fallback_reason(cuda, f64, 8, 8)[1]
    assert "8192" in dispatch.fallback_reason(cuda, f32, 9000, 8)[0]
    with pytest.raises(ValueError, match="native unavailable"):
        dispatch.choose("native", cpu, f32, 8, 8)


@native
def test_fast_path_reports_no_fallback():
    out = ti.solve([[1, -3], [0, 1]], steps=10, device="cpu")
    assert out.solver_metadata["backend"] == "native"
    assert out.solver_metadata["fallback_reason"] is None


def test_polish_moves_count_work():
    """A flip lost to FP32 rounding is undone but still counted."""
    a = torch.diag(torch.tensor([-(2.0**25), -1.0]))[None]
    x = torch.tensor([[[1.0, 0.0]]])
    w = a.diagonal(dim1=1, dim2=2)
    y, energy, moves = improve(x, a, w, -1, 2, "torch")
    assert torch.equal(y, x) and energy.item() == -(2.0**25)
    assert moves == 1
