import torch
import pytest
from torchising import SimulatedAnnealing as SA
from benchmarks.v0 import TorchFM


def test_exhaustive():
    torch.manual_seed(8)
    a = torch.randn(6, 3, dtype=torch.double)
    w = torch.randn(6, dtype=torch.double)
    q = a @ a.T / 2
    q.diagonal().copy_(w)
    x = torch.cartesian_prod(*[torch.arange(2)] * 6).double()
    e = ((x @ q) * x).sum(1)
    for i in range(6):
        y = x.clone()
        y[:, i] = 1 - x[:, i]
        delta = (1 - 2 * x[:, i]) * (
            w[i] + ((x @ a - x[:, i, None] * a[i]) * a[i]).sum(1)
        )
        torch.testing.assert_close(e + delta, ((y @ q) * y).sum(1))
    for m in [True, False]:
        sa = SA("cpu", steps=70, dtype=torch.double)
        for out in [sa.solve(q.triu() + q.tril(-1).T, m), sa.solve_low_rank(a, w, m)]:
            torch.testing.assert_close(out.best_energy, e.max() if m else e.min())
            torch.testing.assert_close(
                out.energies, ((out.solutions @ q) * out.solutions).sum(1)
            )
        out = sa.solve_ising(q, w, m)
        y = out.solutions
        torch.testing.assert_close(out.energies, ((y @ q) * y).sum(1) + y @ w)


def test_model():
    fm = TorchFM(8, 4)
    out = SA(steps=25).solve_fm(fm)
    torch.testing.assert_close(fm(out.solutions.cpu()).flatten(), out.energies.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("n,k", [(7, 3), (256, 16), (32, 64)])
def test_gpu(n, k):
    torch.manual_seed(17)
    v = torch.randint(-2, 3, (3, n, k)).float()
    w = torch.randint(-2, 3, (3, n)).float()
    for m in [True, False]:
        a, b = [
            SA("cuda", 32, 128, backend=name).solve_low_rank(v, w, m)
            for name in ("torch", "triton")
        ]
        assert a.accepted_moves == b.accepted_moves
        torch.testing.assert_close(a.solutions, b.solutions)
        torch.testing.assert_close(a.energies, b.energies)
