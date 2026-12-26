from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from torchising.dense_anytime import DenseAnytime, solve_dense_anytime
from torchising.dense_stream import Incumbent


def test_schedule(monkeypatch):
    calls = []
    job = object.__new__(DenseAnytime)
    job.terms = (0.0,)
    job.model = SimpleNamespace(
        device="cpu",
        _exact=None,
        _check=lambda pool, best: Incumbent(torch.ones(2), 0.0),
        _sample=lambda seed, stage, **kw: calls.append((seed, stage)),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    job._neighbors = lambda x, seed: calls.append((seed, "repair"))
    for guard in (5, 20):
        seq = job.run(seed=6, guard_ms=guard)
        next(seq)
        next(seq)
    assert calls == [
        (6, (32, 68, 128)),
        (7, (64, 240, 384)),
        (6, (64, 240, 384)),
        (7, "repair"),
    ]


@pytest.mark.parametrize("polarity", [1, -1])
def test_probe(polarity):
    job = object.__new__(DenseAnytime)
    a = (torch.ones(128, 128) - torch.eye(128)).half() * polarity / 16
    job.model = SimpleNamespace(
        weight=a.clone(), bias=torch.ones(128), device="cpu", n=128
    )
    job._stabilize()
    assert (job.model.bias[0] < 1).item() == (polarity < 0)
    assert torch.allclose(
        job.model.weight.float(), a.float() * job.model.bias[0], atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("spin", [True, False])
@pytest.mark.parametrize("maximize", [True, False])
def test_delivery(spin, maximize):
    n = 128
    q = torch.ones(n, n, dtype=torch.double).triu(1) * (-1 if maximize else 1)
    q.diagonal().fill_(0.125)
    h = torch.linspace(-0.2, 0.2, n, dtype=torch.double) if spin else None
    seq = solve_dense_anytime(
        q, h=h, offset=7.125, maximize=maximize, stabilize=True, guard_ms=5
    )
    for _ in range(3):
        x, e = next(seq)
        y = x.double()
        assert e == pytest.approx(
            (y @ q @ y + (y @ h if spin else 0) + 7.125).item(), abs=1e-9, rel=0
        )
