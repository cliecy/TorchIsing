import torch
import pytest
import torchising as ti

# Unavailable accelerators appear as skips, so a report never hides them.
devices = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple"),
    ),
]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["qubo", "ising", "low"])
@pytest.mark.parametrize("maximize", [True, False])
def test_backend(device, mode, maximize):
    g = torch.Generator().manual_seed(43)

    def rand(*shape):
        return torch.randint(-2, 3, shape, generator=g).float()

    v, w, q = rand(2, 27, 9), rand(2, 27), rand(2, 27, 27)

    def run(dev, backend):
        sa = ti.SimulatedAnnealing(dev, 17, 157, 33, backend)
        if mode == "low":
            return sa.solve_low_rank(v, w, maximize, 5)
        if mode == "ising":
            return sa.solve_ising(q[1], w[1], maximize, 5)
        return sa.solve(q, maximize, 5)

    a, b = run("cpu", "torch"), run(device, "auto")
    assert b.solutions.device.type == device
    assert a.accepted_moves == b.accepted_moves
    torch.testing.assert_close(a.energies, b.energies.cpu())
    # Ties may sort differently on different devices.
    for aa, bb in zip(
        a.solutions.reshape(-1, 17, 27), b.solutions.cpu().reshape(-1, 17, 27)
    ):
        assert sorted(aa.tolist()) == sorted(bb.tolist())


def test_quick():
    result = ti.solve([[1, -3], [0, 1]], steps=10)
    assert result.best_energy.item() == -1
    with pytest.raises(ValueError):
        ti.SimulatedAnnealing("mps", dtype=torch.float64)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple")
def test_mac_dispatch():
    from importlib.util import find_spec

    if not find_spec("torchising._native"):
        pytest.skip("optional native extension")
    q = torch.eye(16)
    assert ti.solve(q, steps=5).solutions.device.type == "cpu"
    assert ti.solve(q.to("mps"), steps=5).solutions.device.type == "mps"
    assert ti.solve(q.repeat(32, 1, 1), steps=5).solutions.device.type == "mps"


@pytest.mark.parametrize("device", devices)
def test_sequential(device):
    q = torch.randint(
        -3, 4, (2, 13, 13), generator=torch.Generator().manual_seed(22)
    ).float()

    def solve(dev, backend):
        return ti.solve(q, device=dev, order="sequential", steps=97, backend=backend)

    a, b = solve("cpu", "torch"), solve(device, "auto")
    assert a.accepted_moves == b.accepted_moves
    torch.testing.assert_close(a.energies, b.energies.cpu())


@pytest.mark.parametrize("device", devices)
def test_outer_autocast(device):
    q = torch.randn(31, 31, generator=torch.Generator().manual_seed(91))
    expected = ti.solve(q, device=device, steps=129)
    with torch.autocast(
        device_type=device, dtype=torch.bfloat16 if device == "cpu" else torch.float16
    ):
        actual = ti.solve(q, device=device, steps=129)
    torch.testing.assert_close(actual.solutions, expected.solutions)
    torch.testing.assert_close(actual.energies, expected.energies)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("n", [1025, 2048, 4097, 8192])
def test_wide(n):
    g = torch.Generator().manual_seed(84)
    v = torch.randint(-2, 3, (17, n), generator=g).float()
    w = torch.randint(-2, 3, (17,), generator=g).float()
    for low in [True, False]:
        a = (
            v
            if low
            else torch.randint(-2, 3, (n, n), generator=g, dtype=torch.int8).float()
        )

        def run(backend):
            solver = ti.SimulatedAnnealing("cuda", 7, 67, 12, backend)
            return solver.solve_low_rank(a, w, True) if low else solver.solve(a)

        ref, out = run("torch"), run("auto")
        assert out.solver_metadata["backend"] == "triton"
        assert ref.accepted_moves == out.accepted_moves
        torch.testing.assert_close(ref.solutions, out.solutions)
        torch.testing.assert_close(ref.energies, out.energies)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("maximize", [False, True])
def test_polish(device, maximize):
    q = torch.randint(
        -3, 4, (2, 17, 17), generator=torch.Generator().manual_seed(55)
    ).float()
    opts = dict(device=device, num_replicas=7, steps=5, maximize=maximize, offset=4)
    orig = ti.solve(q, **opts)
    out = ti.solve(q, polish=64, **opts)
    x = out.solutions.cpu()
    e = out.energies.cpu()
    torch.testing.assert_close(e, ((x @ q) * x).sum(-1) + 4)
    sign = 1 if maximize else -1
    assert (sign * (e - orig.energies.cpu()) >= 0).all()
    for i in range(17):
        y = x.clone()
        y[:, :, i] = 1 - y[:, :, i]
        assert (sign * (((y @ q) * y).sum(-1) + 4 - e) <= 0).all()


def test_shortcuts():
    from benchmarks.v0 import TorchFM

    m = TorchFM(5, 2)
    a = ti.solve_fm(m, steps=5)
    b = ti.solve_low_rank(
        m.factor_matrix,
        m.lin.weight.flatten(),
        offset=m.lin.bias[0],
        maximize=True,
        steps=5,
    )
    torch.testing.assert_close(a.energies, b.energies)
    assert ti.solve_ising([[0]], [1], steps=5).best_energy.item() == -1


def test_auto_polish_limit():
    result = ti.solve(-torch.eye(12), steps=1, num_replicas=1, polish=True)
    assert result.solver_metadata["polish_limit"] == 12
    assert result.best_energy.item() == -12
    with pytest.raises(ValueError):
        ti.solve_low_rank(torch.ones(3, 1), torch.ones(3), polish=True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple")
@pytest.mark.parametrize("n", [70, 300, 4096, 4097])
def test_mps_coop_dense(n):
    g = torch.Generator().manual_seed(55)
    a = torch.randint(-2, 3, (n, n), generator=g).float()
    replicas, steps = (3, 11) if n <= 300 else (1, 3)

    def run(backend):
        solver = ti.SimulatedAnnealing("mps", replicas, steps, 9, backend)
        return solver.solve(a)

    ref, out = run("torch"), run("auto")
    assert ref.accepted_moves == out.accepted_moves
    assert out.solver_metadata["backend"] == "metal"
    torch.testing.assert_close(ref.energies.cpu(), out.energies.cpu())
    for aa, bb in zip(ref.solutions.cpu().reshape(-1, replicas, n), out.solutions.cpu().reshape(-1, replicas, n)):
        assert sorted(aa.tolist()) == sorted(bb.tolist())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple")
@pytest.mark.parametrize("k", [64, 65, 256, 257, 1024, 1025, 4096, 4097])
def test_mps_coop_low_rank_buckets(k):
    g = torch.Generator().manual_seed(56)
    v = torch.randint(-2, 3, (37, k), generator=g).float()
    w = torch.randint(-2, 3, (37,), generator=g).float()

    def run(backend):
        solver = ti.SimulatedAnnealing("mps", 2, 7, 11, backend)
        return solver.solve_low_rank(v, w, True)

    ref, out = run("torch"), run("auto")
    assert ref.accepted_moves == out.accepted_moves
    assert out.solver_metadata["backend"] == "metal"
    torch.testing.assert_close(ref.energies.cpu(), out.energies.cpu())
    for aa, bb in zip(ref.solutions.cpu().reshape(-1, 2, 37), out.solutions.cpu().reshape(-1, 2, 37)):
        assert sorted(aa.tolist()) == sorted(bb.tolist())


def test_metal_coop_compiles_once_per_bucket(monkeypatch):
    from types import SimpleNamespace
    from torchising import dispatch

    sources = []

    def compile_shader(source):
        sources.append(source)
        return SimpleNamespace(anneal=object())

    monkeypatch.setattr(torch.mps, "compile_shader", compile_shader, raising=False)
    cached = dispatch._metal_coop_bucket
    cached.cache_clear()
    try:
        for start, stop in [(1, 64), (65, 256), (257, 1024), (1025, 4096)]:
            first = dispatch.metal_coop(start)
            assert first is dispatch.metal_coop(stop)
        assert len(sources) == len(set(sources)) == 4
    finally:
        cached.cache_clear()
