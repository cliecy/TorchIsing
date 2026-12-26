"""CPU checkpoints for fixed and changing binary FM objectives."""

import torch

from torchising.low_rank_axis import PreparedAxis
from torchising.low_rank_azimuth import PreparedAzimuth
from torchising.low_rank_flux import Flux
from torchising.low_rank_meridian import PreparedMeridian


def check(v, w, result):
    x = result.best_solution.double()
    assert x.shape == w.shape and ((x == 0) | (x == 1)).all()
    z = v.double() * x[..., None]
    pairs = (z[:, 1:] * z[:, :-1].cumsum(1)).sum((1, 2))
    score = (w.double() * x).sum(1) + pairs + 0.25
    torch.testing.assert_close(score, result.best_energy, atol=1e-9, rtol=1e-11)
    return score


def main():
    g = torch.Generator().manual_seed(45)
    v = torch.randn(2, 768, 8, generator=g) / 8**0.5
    w = torch.randn(2, 768, generator=g)
    for cls, options in (
        (PreparedAxis, {}),
        (PreparedAzimuth, {}),
        (PreparedMeridian, {"device": "cpu"}),
    ):
        job = cls(v, w, offset=0.25, seed=7, **options)
        first = check(v, w, job.step())
        second = check(v, w, job.step())
        assert (second <= first + 1e-9).all()
        print(cls.__name__, first.tolist(), second.tolist())

    tracker = Flux(v, device="cpu", seed=7)
    print("Flux", check(v, w, tracker.step(w, offset=0.25)).tolist())
    indices = torch.tensor([[3], [7]])
    values = torch.tensor([[-2.0], [1.0]])
    updated = w.scatter(1, indices, values)
    result = tracker.replace(indices, values, offset=0.25)
    print("Flux updated", check(v, updated, result).tolist())


if __name__ == "__main__":
    main()
