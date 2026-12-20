import torch
import pytest
import torchising as ti

devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")
if torch.backends.mps.is_available():
    devices.append("mps")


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
