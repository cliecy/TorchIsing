"""Result and archive checks, including installations without native extensions."""

from types import SimpleNamespace

import pytest
import torch

from torchising.sparse_flow import solve_sparse_flow, verify_sparse_flow

DATA = {"indices": ([], []), "values": [], "linear": [-1]}


def test_batch_replacement():
    r = solve_sparse_flow(**DATA)
    assert verify_sparse_flow(r, **DATA) == -1
    r.solutions = r.solutions.clone().zero_()
    r.energies = r.energies.clone().zero_()
    with pytest.raises(ValueError, match="inconsistent"):
        verify_sparse_flow(r, **DATA)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("solutions", torch.tensor([[0]], dtype=torch.uint8)),
        ("energies", torch.tensor([0.0], dtype=torch.float64)),
        ("best_energy", torch.tensor([-1.0], dtype=torch.float64)),
        ("best_energy", torch.tensor(-1.0)),
        ("best_energy", torch.tensor([-1.0])),
        ("energies", torch.tensor(-1.0, dtype=torch.float64)),
        ("energies", torch.tensor([-1.0])),
        ("best_solution", torch.ones(1, dtype=torch.int64)),
        ("solutions", torch.ones((1, 1), dtype=torch.bool)),
        ("best_solution", torch.ones((1, 1), dtype=torch.uint8)),
        ("solutions", torch.ones(1, dtype=torch.uint8).expand(2**35, 1)),
        ("solutions", torch.empty((1, 1), dtype=torch.uint8, device="meta")),
        ("solutions", torch.ones((1, 1), dtype=torch.uint8).to_sparse()),
        ("best_energy", None),
        ("solver_metadata", []),
    ],
)
def test_format(field, bad):
    r = solve_sparse_flow(**DATA)
    setattr(r, field, bad)
    with pytest.raises(ValueError):
        verify_sparse_flow(r, **DATA)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite(value):
    r = solve_sparse_flow(**DATA)
    r.energies.fill_(value)
    with pytest.raises(ValueError):
        verify_sparse_flow(r, **DATA)


@pytest.mark.parametrize(
    "key,value",
    [
        ("backend", "structure"),
        ("device", "other"),
        ("maximize", True),
        ("optimal", 1),
        ("offset", 1),
        ("upper", 0),
        ("work", True),
        ("work", 500000001),
        ("sha256", ["x"]),
    ],
)
def test_metadata(key, value):
    r = solve_sparse_flow(**DATA)
    r.solver_metadata[key] = value
    with pytest.raises(ValueError):
        verify_sparse_flow(r, **DATA)


def test_detached_replay(monkeypatch):
    import torchising.sparse_flow as f

    monkeypatch.setattr(f, "_kernel", None)
    # Source -> 0 -> 1 -> sink, flow 2. No extension required.
    d = {
        "indices": ([0], [1]),
        "values": [4],
        "linear": [-1, -2],
        "maximize": True,
        "offset": 5,
    }
    meta = {
        "backend": "flow",
        "device": "cpu",
        "maximize": True,
        "optimal": True,
        "sha256": f._problem(**d)[-1],
        "flows": [[[2, 2, 2]]],
        "work": 0,
    }
    x = torch.ones(2, dtype=torch.uint8)
    e = torch.tensor(6.0, dtype=torch.float64)
    r = SimpleNamespace(
        best_solution=x,
        solutions=x[None].clone(),
        best_energy=e,
        energies=e[None].clone(),
        solver_metadata=meta,
    )
    assert verify_sparse_flow(r, **d) == 6
    for change in ({"maximize": False}, {"offset": 4}):
        with pytest.raises(ValueError):
            verify_sparse_flow(r, **(d | change))
    del r.solutions
    with pytest.raises(ValueError):
        verify_sparse_flow(r, **d)
