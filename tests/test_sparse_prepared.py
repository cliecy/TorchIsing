"""Prepared CPU portfolio integration and optional extension contracts."""

from importlib.util import find_spec
from math import fsum
import json
import numpy as np
import torch
import pytest
from torchising import recommend
from torchising import sparse_plus as plus

native = pytest.mark.skipif(
    not all(find_spec("torchising." + m) for m in ("_breakout", "_native")),
    reason="requires C and C++",
)
data = dict(
    indices=([0, 1, 2], [1, 2, 0]),
    values=[-1.0, 0.25, 1 + 2.0**-36],
    linear=[0.125, -0.5, 0.375],
    offset=-1.125,
)


@native
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("budget,rounds", [("short", 1), ("long", 3)])
def test_round_contract(maximize, budget, rounds):
    opts = dict(**data, maximize=maximize, strategy="sparse_plus")
    a = recommend.solve(**opts, seed=875, budget=budget)
    assert a.solver_metadata["rounds"] == rounds
    assert a.solver_metadata["device"] == "cpu"
    assert a.runtime >= a.solver_metadata["preparation_time"] > 0
    with recommend.prepare_sparse(**opts) as graph:
        r = graph.run(875, rounds=rounds)
        assert r.random_seed == 875 and r.preprocessing_time == 0
        assert r.runtime > 0 and 0 <= r.accepted_moves <= r.attempted_moves
        assert r.solutions.shape == (1, 3) and r.energies.shape == (1,)
        assert (
            r.best_energy.dtype == torch.float64
            and r.best_solution.dtype == torch.uint8
        )
        assert torch.equal(a.best_solution, r.best_solution)
        assert a.best_energy.item() == r.best_energy.item()
        assert graph.step(0).solver_metadata["steps"] == rounds + 1
    with recommend.prepare_sparse(**opts) as graph:
        seq = [graph.step(875 + i) for i in range(rounds)]
        assert r.accepted_moves == sum(t.accepted_moves for t in seq)
        assert r.attempted_moves == sum(t.attempted_moves for t in seq)
        assert torch.equal(seq[-1].best_solution, r.best_solution)
        assert sum(r.solver_metadata["routes"].values()) == rounds
    json.dumps(a.solver_metadata, allow_nan=False)
    x = a.best_solution.numpy()
    i, j = data["indices"]
    assert a.best_energy == fsum(
        [data["offset"], *(x * data["linear"]), *(x[i] * x[j] * data["values"])]
    )


@native
def test_near_tie_and_validation():
    with plus.SparsePlus(([], []), [], linear=[-1.0, -(2.0**-53)], offset=1.0) as graph:
        assert graph.step(1).best_energy.item() == -(2.0**-53)
        for k in (False, 0, -1, 2**30):
            with pytest.raises(ValueError):
                graph.run(rounds=k)
        for k in (-1, True, 2**63):
            with pytest.raises(ValueError):
                graph.step(k)
    for opts in (
        dict(offset=[0]),
        dict(maximize=1),
        dict(linear=[float("inf")]),
        dict(values=[1, 2]),
        dict(values=[2**53 + 1, 0.0, 0.0]),
        dict(indices=([0.0, 1.0, 2.0], [1, 2, 0])),
    ):
        with pytest.raises(ValueError):
            plus.SparsePlus(**(data | opts))
    with pytest.raises(ValueError):
        recommend.solve(V=[[1.0]], linear=[1.0], strategy="sparse_plus")
    with pytest.raises(ValueError):
        recommend.prepare_sparse(**data, strategy="other")


def test_missing_extension(monkeypatch):
    def missing():
        raise ImportError("no breakout")

    monkeypatch.setattr(plus, "_kernel", missing)
    with pytest.raises(RuntimeError, match="C\\+\\+"):
        recommend.solve(**data, strategy="sparse_plus")
    assert recommend.solve(**data).best_energy.isfinite()
