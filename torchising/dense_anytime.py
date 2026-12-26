"""Explicit, pauseable dense CUDA optimization. Each next() is one checkpoint."""

import math

import torch

from .dense_stream import DenseStream, Incumbent
from .verification import _check_integers


class DenseAnytime:
    """Snapshot one QUBO, or one spin matrix when h is supplied."""

    def __init__(
        self,
        Q,
        *,
        h=None,
        offset=0.0,
        maximize=False,
        device="cuda",
        stabilize=False,
        selective=False,
    ):
        if type(selective) is not bool:
            raise ValueError("expected boolean selective")
        if type(stabilize) is not bool:
            raise ValueError("expected boolean stabilize")
        if type(maximize) is not bool:
            raise ValueError("expected boolean direction")
        _check_integers(offset)
        if torch.as_tensor(offset).is_complex():
            raise ValueError("complex offset")
        bias = torch.as_tensor(offset, dtype=torch.double)
        if bias.ndim:
            raise ValueError("expected scalar offset")
        self.model = DenseStream(
            Q, h=h, offset=offset, device=device, maximize=maximize, low_latency=True
        )
        self.model._exact.selective = selective
        # Sum all constants together, including a cancelling spin trace.
        terms = [bias.item()]
        if h is not None:
            terms.extend(
                (
                    Q
                    if isinstance(Q, torch.Tensor)
                    else torch.as_tensor(Q, dtype=torch.float64)
                )
                .diagonal()
                .tolist()
            )
        self.terms = tuple(terms)
        try:
            self.constant = math.fsum(terms)
        except OverflowError as exc:
            raise ValueError("offset overflow") from exc
        if not math.isfinite(self.constant):
            raise ValueError("nonfinite offset")

        if stabilize:
            self._stabilize()

    @torch.no_grad()
    def _stabilize(self):
        # Probe the signed, normalized search operator, never the objective.
        # Scale only the dynamics when a large negative mode dominates.
        m = self.model
        gen = torch.Generator(device=m.device).manual_seed(916)
        v = torch.randn((8, m.n), generator=gen, device=m.device)
        for _ in range(6):
            v = torch.nn.functional.normalize(v)
            f = (v.half() @ m.weight).float()
            ray = (v * f).sum(1)
            v = f
        peak = -ray.min().item()
        if peak > 2.5:
            gain = 3.0 / (1.0 + peak)
            m.weight.mul_(gain)
            m.bias.mul_(gain)
            m._spring_scale = 0.5 * gain

    @torch.no_grad()
    def _neighbors(self, x, seed):
        """Perturb weakly stable variables at several radii, then relax."""
        m = self.model
        s = x.to(device=m.device, dtype=torch.float16)
        if not m.spin:
            s = s * 2 - 1
        s = s.expand(32, -1).contiguous()
        stability = (s * (s @ m.weight + m.bias)).clamp_min_(0)
        gen = torch.Generator(device=m.device).manual_seed(seed)
        noise = torch.rand(s.shape, device=m.device, generator=gen)
        radius = torch.linspace(0.06, 0.45, len(s), device=m.device)[:, None]
        s = torch.where(noise < 0.5 * (-stability / radius).exp(), -s, s)
        z = s @ m.weight
        m.relax[(len(s),)](
            s, z, m.weight, m.bias, m.n, 1 << (m.n - 1).bit_length(), 384
        )
        return s if m.spin else (s + 1) / 2

    def run(self, *, seed=0, warm_start=None, guard_ms=None):
        """Independent iterator yielding a CPU winner at each visible stage.

        First a short ramp, then a long ramp. Alternate neighborhood search
        and long restarts thereafter. A supplied warm start competes from
        the first checkpoint. Only the iterator keeps an incumbent.

        guard_ms selects a work schedule, not a deadline. Choose 5 for
        prepared low latency or 20 for a stronger first checkpoint.
        No calibration or extra preparation occurs.
        """
        if guard_ms is not None and (
            type(guard_ms) is not int or guard_ms not in (5, 20)
        ):
            raise ValueError("guard_ms must be None, 5 or 20")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("invalid seed")
        m = self.model
        best = None
        if warm_start is not None:
            if torch.as_tensor(warm_start).is_complex():
                raise ValueError("complex start")
            x = torch.as_tensor(warm_start, device=m.device, dtype=torch.double)
            if x.shape != (m.n,):
                raise ValueError("expected one warm start")
            best = m._check(x[None])
        i = 0
        while True:
            with torch.cuda.device(m.device), torch.autocast("cuda", enabled=False):
                if guard_ms == 5 and i == 0:
                    # Stay near the bifurcation longer before releasing the walls.
                    pool = m._sample(seed, (32, 68, 128), spring_power=0.5)
                elif guard_ms is not None:
                    # With a strong incumbent spend the next checkpoint
                    # refining it, then alternate with independent ramps.
                    if (i + (guard_ms == 5)) % 2:
                        pool = self._neighbors(best.best_solution, seed + i)
                    else:
                        pool = m._sample(seed + i, (64, 240, 384))
                elif i and i % 2 == 0:
                    pool = self._neighbors(best.best_solution, seed + i)
                else:
                    stage = (
                        (32, 56, 128)
                        if i == 0
                        else ((32, 160, 256) if i == 1 else (64, 240, 384))
                    )
                    pool = m._sample(seed + i, stage)
                best = m._check(pool, best)
            energy = (
                m._exact.value(best.best_energy)
                if m._exact
                else math.fsum((best.best_energy, *self.terms))
            )
            if not math.isfinite(energy):
                raise ValueError("nonfinite objective")
            i += 1
            yield Incumbent(best.best_solution.clone(), energy)


def solve_dense_anytime(
    Q,
    *,
    h=None,
    offset=0.0,
    maximize=False,
    device="cuda",
    seed=0,
    warm_start=None,
    guard_ms=None,
    stabilize=False,
    selective=False,
):
    """Return a lazy iterator. The first next() includes preparation."""
    problem = DenseAnytime(
        Q,
        h=h,
        offset=offset,
        maximize=maximize,
        device=device,
        stabilize=stabilize,
        selective=selective,
    )
    yield from problem.run(seed=seed, warm_start=warm_start, guard_ms=guard_ms)
