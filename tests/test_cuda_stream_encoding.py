"""Exhaust lifted assignments, including disagreeing auxiliaries."""

from itertools import product

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


@pytest.mark.parametrize("magnitude", [0.0, 1e-16, 0.25, 1e16])
@pytest.mark.parametrize("spin", [True, False])
def test_decode(magnitude, spin):
    pytest.importorskip("simulated_bifurcation")
    from benchmarks.stream_trial import External
    from torchising.dense_stream import checked_best
    from torchising.verification import verify_candidates

    a = torch.tensor(
        [[2.0, -3.0, 0.0], [1.0, 2.0, 4.0], [1.0, 0.0, -3.0]], dtype=torch.double
    )
    h = torch.tensor([magnitude, -2 * magnitude, 4 * magnitude], dtype=torch.double)
    q = 4 * a + torch.diag(2 * (h - a.sum(0) - a.sum(1)))
    c = 3.0 + (a.sum() - h.sum()).item()
    model = External(a, h, 3.0, 3) if spin else External(q, None, c, 3)
    all_spins = torch.tensor(list(product([-1.0, 1.0], repeat=6)), device="cuda")
    # Project relaxed positions by the same sign convention as the package.
    relaxed = all_spins * torch.linspace(0.01, 0.99, 6, device="cuda")
    x = model.decode(torch.where(relaxed >= 0, 1.0, -1.0))
    e = verify_candidates(x, **model.objective).cpu()
    s = all_spins[:, :3].cpu().double()
    ref = (s @ a * s).sum(-1) - (s @ h).abs() + 3.0
    torch.testing.assert_close(e, ref, atol=1e-12, rtol=1e-12)
    assert (e.view(-1, 8) == e.view(-1, 8)[:, :1]).all()
    best = checked_best(x, model.objective)
    assert best.best_energy == e.min().item()
    if magnitude == 0.25:
        j = model.model.as_simulated_bifurcation_tensor().double()
        y = all_spins.double()
        lifted = -0.5 * (y @ j * y).sum(-1)
        # Constants cancel after subtracting the first minimum.
        minimum = lifted.view(-1, 8).amin(-1).cpu()
        expected = ref[::8]
        torch.testing.assert_close(
            minimum - minimum[0], expected - expected[0], atol=1e-6, rtol=1e-6
        )
