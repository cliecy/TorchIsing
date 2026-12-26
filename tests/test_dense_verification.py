import itertools
from importlib.util import find_spec

import pytest
import torch

import torchising
from torchising.dense_search import ising_to_qubo, solve_dense_search
from torchising.verification import rerank_candidates, verify_candidates


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_all_assignments(device):
    bits = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=4)), dtype=torch.double
    )
    x = bits.repeat(2, 1, 1).to(device)
    a = torch.arange(32, dtype=torch.double).reshape(2, 4, 4) / 7 - 2
    w = a[:, :, 1]
    v = a[:, :, :3]
    c = torch.tensor([1.0, -2.0], dtype=torch.double)
    ij = torch.triu_indices(4, 4, 1)
    values = a[:, ij[0], ij[1]]
    q, offset = ising_to_qubo(a, w, c, device=device)
    for kind, obj in [
        ("dense", {"Q": a}),
        ("spin", {"J": a}),
        ("fm", {"V": v}),
        ("edges", {"indices": ij, "values": values}),
    ]:
        z = 2 * x - 1 if kind == "spin" else x
        scores = verify_candidates(z, **obj, offset=c, linear=w, block=2, chunk=3)
        ref = []
        for k in range(2):
            row = []
            for y in z[k].cpu():
                e = c[k] + w[k] @ y
                if kind in ("dense", "spin"):
                    e += y @ a[k] @ y
                else:
                    for i, j in ij.T:
                        t = v[k, i] @ v[k, j] if kind == "fm" else a[k, i, j]
                        e += t * y[i] * y[j]
                row.append(e)
            ref.append(torch.stack(row))
        torch.testing.assert_close(
            scores.cpu(), torch.stack(ref), atol=1e-12, rtol=1e-13
        )
        if kind == "spin":
            torch.testing.assert_close(
                scores, verify_candidates(x, Q=q, offset=offset), atol=1e-12, rtol=1e-13
            )


def test_mask_precision(device):
    x = torch.tensor([[1, 0], [0, 1], [1, 0], [2, 0]], device=device)
    q = [[1.0, 0.0], [0.0, 1.0 + 1e-11]]
    out = rerank_candidates(x, Q=q, mask=[True] * 3 + [False], maximize=True)
    assert out.indices.tolist() == [1, 0, 2, 3] and out.energies[-1].isnan()
    assert out.best_energy.item() == q[1][1]
    with pytest.raises(ValueError):
        verify_candidates(x, Q=q)
    with pytest.raises(ValueError):
        rerank_candidates(x, Q=q, mask=[False] * 4)
    with pytest.raises(ValueError):
        verify_candidates(x[:1], Q=q, offset=float("inf"))
    with pytest.raises(ValueError):
        verify_candidates(x[:1], indices=([0], [2]), values=[1.0])


@pytest.mark.parametrize("mode", ["ballistic", "discrete"])
@pytest.mark.parametrize("maximize", [True, False])
def test_search(device, mode, maximize):
    a = torch.randn(
        2, 7, 7, generator=torch.Generator().manual_seed(2), dtype=torch.double
    )
    h = a[:, :, 0]
    with torch.autocast(device):
        out = solve_dense_search(
            a,
            h=h,
            device=device,
            offset=[2.0, 3.0],
            mode=mode,
            maximize=maximize,
            steps=20,
            num_replicas=17,
        )
    e = verify_candidates(out.solutions.cpu(), J=a, linear=h, offset=[2.0, 3.0])
    torch.testing.assert_close(out.energies.cpu(), e)
    assert ((e.diff(dim=-1) <= 0) if maximize else (e.diff(dim=-1) >= 0)).all()
    q = torch.diag(torch.tensor([1.0, -1.0, 3.0]))
    out = solve_dense_search(q, device=device, maximize=maximize, mode=mode, steps=4)
    assert out.best_energy.item() == (4 if maximize else -1)


def test_existing_backends(device):
    a = torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(42))
    for fm in (True, False):
        kw = {
            "device": device,
            "steps": 128,
            "num_replicas": 16,
            "seed": 5,
            "maximize": True,
            "offset": 3.0,
        }
        if fm:
            v, w = a[:, :, :4], a[:, :, 0]
            result = torchising.solve_low_rank(v, w, **kw)
            obj = {"V": v, "linear": w}
        else:
            result = torchising.solve(a, polish=8, **kw)
            obj = {"Q": a}
        e = verify_candidates(result.solutions, **obj, offset=3.0)
        torch.testing.assert_close(result.energies.double(), e, atol=1e-4, rtol=1e-5)


def test_sparse_result_and_empty_edges(device):
    from torchising.sparse import solve_sparse

    edges = ([0, 1, 2], [1, 2, 3])
    costs = [2.0, -5.0, 3.0]
    w = [-1.0, 2.0, 1.0, 0.0]
    if device == "cpu" and not find_spec("torchising._native"):
        from torchising.recommend import solve

        with pytest.raises(RuntimeError, match="C compiler"):
            solve_sparse(edges, costs, linear=w)
        fallback = solve(indices=edges, values=costs, linear=w, offset=-3.0)
        assert fallback.solver_metadata["strategy"] == "greedy"
        assert (
            fallback.best_energy
            == verify_candidates(
                fallback.best_solution[None],
                indices=edges,
                values=costs,
                linear=w,
                offset=-3.0,
            )[0]
        )
        out = solve_sparse(
            edges, costs, linear=w, sweeps=4, device=device, offset=-3.0, mode="colored"
        )
    else:
        out = solve_sparse(edges, costs, linear=w, sweeps=4, device=device, offset=-3.0)
    e = verify_candidates(
        out.solutions, indices=edges, values=costs, linear=w, offset=-3.0
    )
    torch.testing.assert_close(e, out.energies.double())
    zero = verify_candidates(out.solutions, indices=([], []), values=[], offset=-3.0)
    assert (zero == -3).all()


def test_zero_and_tiny(device):
    for scale in (0.0, 1e-160, 1e160):
        out = solve_dense_search([[scale, 0.0], [0.0, -scale]], device=device, steps=3)
        assert out.best_energy.item() == -scale
    with pytest.raises(ValueError):
        verify_candidates(
            torch.tensor([[255]], dtype=torch.uint8, device=device), J=[[0.0]]
        )
