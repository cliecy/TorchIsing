import itertools

import pytest
import torch

from torchising import recommend as rec


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("key", ["J", "Q", "V"])
def test_batch(key, maximize):
    a = torch.randn(
        2, 4, 4, generator=torch.Generator().manual_seed(7), dtype=torch.double
    ).mT
    w = torch.tensor([1.0, -3.0, 4.0, -2.0], dtype=torch.double)
    offsets = [-2.75, 1.25]
    data = {key: a}
    if key != "Q":
        data["linear"] = w
    r = rec.solve(**data, offset=offsets, maximize=maximize, seed=19)
    assert r.best_solution.shape == (2, 4)
    assert r.best_energy.dtype == torch.double
    for i, m in enumerate(a):
        q = (m @ m.T).triu(1) if key == "V" else m
        domain = (-1, 1) if key == "J" else (0, 1)

        def score(x):
            y = torch.as_tensor(x, dtype=torch.double)
            return y @ q @ y + offsets[i] + (y @ w if key != "Q" else 0)

        exact = (max if maximize else min)(
            map(score, itertools.product(domain, repeat=4))
        )
        assert abs(r.best_energy[i] - exact) < 1e-12
        assert abs(score(r.best_solution[i]) - exact) < 1e-12
    forced = rec.solve(**data, offset=offsets, maximize=maximize, strategy="baseline")
    assert forced.best_energy.shape == (2,)


def test_near_tie_plugin():
    def generate(Q, **options):
        Q.zero_()
        return [[1, 0], [0, 1]]

    r = rec.solve([[1.0, 0], [0, 1.0 - 2e-10]], offset=-2.0, strategy=generate)
    assert r.best_solution.tolist() == [0, 1]
    assert r.best_energy.item() == -1.0 - 2e-10
    assert r.solver_metadata["backend"] == "generate"


@pytest.mark.parametrize(
    "args",
    [
        dict(Q=[[float("nan")]]),
        dict(Q=[[1, 2]]),
        dict(J=[[1]], linear=[1, 2]),
        dict(Q=[[1]], offset=[0]),
        dict(Q=[[1]], seed=True),
        dict(V=[[1]]),
        dict(Q=[[1]], strategy="active"),
        dict(Q=[[1]], budget="fast"),
        dict(Q=[[1]], strategy=lambda **kw: [[2]]),
        dict(Q=[[1]], strategy=lambda **kw: [[0, 1]]),
        dict(indices=[[0, 1], [1, 0]], values=[1, 2], linear=[1, 2]),
    ],
)
def test_invalid(args):
    with pytest.raises(ValueError):
        rec.solve(**args)


def test_sparse(monkeypatch):
    pytest.importorskip("torchising._native")
    pytest.importorskip("torchising._breakout")
    i = torch.arange(512)
    args = dict(
        indices=(i, i.roll(1)),
        values=torch.ones(512),
        linear=torch.full((512,), -0.5),
        seed=19,
        offset=-4.25,
    )
    r = rec.solve(**args)
    assert r.solver_metadata["strategy"] == "elite"
    assert torch.equal(r.best_solution, rec.solve(**args).best_solution)
    x = r.best_solution.double()
    assert r.best_energy == (x @ x.roll(1)) - x.sum() / 2 - 4.25
    assert rec.solve(**args, budget="long").solver_metadata["strategy"] == "baseline"

    def broken(**kwargs):
        raise ImportError

    monkeypatch.setattr(rec, "SparseElite", broken)
    assert "ImportError" in rec.solve(**args).solver_metadata["reason"]
    with pytest.raises(ImportError):
        rec.solve(**args, strategy="elite")


def test_large_factor_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    v = torch.randn(8, 65536, generator=torch.Generator().manual_seed(7)).T
    w = torch.zeros(len(v))
    r = rec.solve(V=v, linear=w, seed=7)
    assert r.best_solution.shape == w.shape
    assert "unavailable" in r.solver_metadata["reason"]
    r = rec.solve(V=v[:, :1].expand(-1, 8), linear=w)
    assert "correlated" in r.solver_metadata["reason"]


def test_memory_guard(monkeypatch):
    monkeypatch.setattr(rec, "_cuda_problem", lambda *a: "insufficient CUDA memory")
    r = rec.solve(torch.ones(1024, 1024))
    assert r.solver_metadata["strategy"] == "baseline"
    assert "memory" in r.solver_metadata["reason"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires SM80+",
)
def test_cuda_selection():
    g = torch.Generator().manual_seed(7)
    for key, n, k, method in [("Q", 1024, 1024, "stream"), ("V", 8192, 8, "active")]:
        a = torch.randn(k, n, generator=g).T
        args = {key: a}
        if key == "V":
            args["linear"] = torch.zeros(n)
        r = rec.solve(**args, seed=7, offset=-1.5)
        assert r.solver_metadata["strategy"] == method
        assert r.best_solution.device.type == "cpu"
        assert torch.equal(
            rec.solve(**args, seed=7, offset=-1.5).best_solution, r.best_solution
        )
        x = r.best_solution.double()
        m = a.double()
        e = (
            x @ m @ x
            if key == "Q"
            else ((x @ m).square().sum() - x @ m.square().sum(1)) / 2
        )
        assert abs(r.best_energy - e + 1.5) < 1e-8


@pytest.mark.parametrize("seed,budget", [(7, "short"), (19, "long")])
def test_fp64_identical_rows(seed, budget):
    # Constant factors make the interaction depend only on cardinality.
    # The linear terms within a row become identical after a float32 cast.
    n, k = 8192, 8
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([0.25, 2, 64, 256, 1024, 4096], dtype=torch.double)
    w = torch.rand(n, 6, generator=g, dtype=torch.double).T * 1e-9 - centers[:, None]
    v = torch.ones(6, n, k, dtype=torch.double)
    offset = torch.arange(6, dtype=torch.double) - 2.75
    r = rec.solve(V=v, linear=w, offset=offset, budget=budget, seed=seed)
    assert r.solver_metadata["strategy"] == "cardinality"
    assert r.solver_metadata["device"] == "cpu"
    count = torch.arange(1, n + 1, dtype=torch.double)
    sorted_w, order = w.sort()
    costs = sorted_w.cumsum(1) + k * count * (count - 1) / 2
    last = costs.argmin(1)
    expected = torch.stack(
        [row[: i + 1].sum() + k * (i + 1) * i / 2 for row, i in zip(sorted_w, last)]
    )
    torch.testing.assert_close(r.best_energy, expected + offset, atol=1e-8, rtol=0.0)
    chosen = r.best_solution.gather(1, order)
    assert torch.equal(chosen.bool(), count <= (last[:, None] + 1))


def test_nearly_collinear_prefix():
    g = torch.Generator().manual_seed(19)
    v = torch.ones(8192, 8, dtype=torch.double)
    v[:, 1] += 1e-12 * torch.rand(8192, generator=g, dtype=torch.double)
    w = torch.rand(8192, generator=g, dtype=torch.double) * 0.01 - 64
    r = rec.solve(V=v, linear=w, seed=19, offset=-2.75)
    assert r.solver_metadata["strategy"] == "prefix"
    assert r.solver_metadata["device"] == "cpu"
    picked = w.argsort()[:8]
    assert r.best_solution.sum() == 8 and r.best_solution[picked].all()
    a = v[picked]
    expected = (a @ a.T).triu(1).sum() + w[picked].sum() - 2.75
    torch.testing.assert_close(r.best_energy, expected, atol=1e-12, rtol=0.0)
