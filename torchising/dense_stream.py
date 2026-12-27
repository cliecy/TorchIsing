"""Prepared CUDA search for a single dense problem."""

import math
from typing import NamedTuple

import torch

from ._dense_exact import ScreenedDense
from .verification import _check_integers, _split_spin, verify_candidates

STAGES = ((32, 24, 64), (64, 64, 128), (64, 144, 128))


class Incumbent(NamedTuple):
    best_solution: torch.Tensor
    best_energy: float


class DenseStream:
    """Immutable problem snapshot. Call run for successively refined CPU results."""

    @torch.no_grad()
    def __init__(
        self,
        Q,
        *,
        h=None,
        offset=0.0,
        maximize=False,
        device="cuda",
        low_latency=False,
        eager=False,
    ):
        self.device = torch.device(device)
        if (
            self.device.type != "cuda"
            or torch.cuda.get_device_capability(self.device)[0] < 8
        ):
            raise ValueError("requires CUDA SM80 or later")
        self.low_latency = low_latency
        self.eager = eager
        if not eager:
            from ._stream_kernels import advance, relax

            self.advance, self.relax = advance, relax

        def snapshot(x):
            _check_integers(x)
            if torch.as_tensor(x).is_complex():
                raise ValueError("expected real coefficients")
            if isinstance(x, torch.Tensor):
                return x.detach().to(
                    self.device, torch.float64, copy=True, non_blocking=low_latency
                )
            return torch.as_tensor(x, dtype=torch.float64, device=self.device)

        a = snapshot(Q)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or not 1 <= len(a) <= 8192:
            raise ValueError("expected square 1..8192 matrix")
        self.n = len(a)
        self.device = a.device
        self.spin = h is not None
        self.maximize = maximize
        self.objective = {"offset": snapshot(offset)}
        raw, bias = a, self.objective["offset"]
        field = None
        if self.spin:
            field = snapshot(h)
            if field.shape != (self.n,):
                raise ValueError("expected field vector")
            a, trace = _split_spin(a)
            self.objective["offset"] = self.objective["offset"] + trace
            self.objective.update(J=a, linear=field)
        else:
            self.objective.update(Q=a)
        # Equivalent spin score proportional to s'As+2b's.
        # QUBO uses b=A1 before zeroing the diagonal.
        sym = torch.lerp(a, a.T, 0.5)
        b = field * 0.5 if self.spin else sym.sum(-1)
        diag_ok = sym.diagonal().isfinite().all()
        sym.diagonal().zero_()

        row_mass = None
        if self.spin:
            mass = torch.linalg.vector_norm(a, ord=1) + torch.linalg.vector_norm(
                field, ord=1
            )
        else:
            row_mass = torch.linalg.vector_norm(a, ord=1, dim=1)
            mass = row_mass.sum()

        def prepare_exact(total):
            diagonal = raw.diagonal() if raw is not a else None
            screen = ScreenedDense(a, field, bias, total, diagonal, row_mass)
            # Only independent tensor snapshots have the ownership guarantee.
            screen.owned = isinstance(Q, torch.Tensor) and (
                h is None or isinstance(h, torch.Tensor)
            )
            return screen

        if low_latency:
            # Avoid full-size abs, square and division temporaries. Use
            # the original scaled path when sum of squares is unsafe.
            if self.objective["offset"].ndim:
                raise ValueError("invalid offset")
            left, right, valid, total = torch.stack(
                (
                    torch.linalg.vector_norm(sym),
                    torch.linalg.vector_norm(b),
                    diag_ok & self.objective["offset"].isfinite(),
                    mass,
                )
            ).tolist()
            if not valid:
                raise ValueError("invalid coefficients or offset")
            magnitude = math.hypot(left, right)
            if 1e-140 < magnitude < 1e140:
                self._exact = prepare_exact(total)
                scale = (0.5 if maximize else -0.5) * self.n**0.5 / magnitude
                self.weight = sym.mul_(scale).half().contiguous()
                self.bias = (b * scale).float().contiguous()
                return
        norm = torch.maximum(sym.abs().amax(), b.abs().amax())
        valid = diag_ok & norm.isfinite() & self.objective["offset"].isfinite()
        if self.objective["offset"].ndim:
            raise ValueError("invalid offset")
        valid, total = torch.stack((valid, mass)).tolist()
        if not valid:
            raise ValueError("invalid coefficients or offset")
        self._exact = prepare_exact(total)
        safe = torch.where(norm > 0, norm, 1.0)
        sym.div_(safe)
        b = b / safe
        rms = ((sym.square().sum() + b.square().sum()) / self.n).sqrt()
        scale = (0.5 if maximize else -0.5) / torch.where(rms > 0, rms, 1.0)
        self.weight = sym.mul_(scale).half().contiguous()
        self.bias = (b * scale).float().contiguous()

    @torch.no_grad()
    def _sample(self, seed, stage, *, spring_power=1.0):
        r, t, k = stage
        if not 1 <= r <= 4096 or min(t, k) < 0:
            raise ValueError("invalid stage")
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            gen = torch.Generator(device=self.device).manual_seed(seed)
            x = torch.empty(
                (r, self.n), device=self.device, dtype=self.weight.dtype
            ).uniform_(-0.1, 0.1, generator=gen)
            p = torch.empty_like(x, dtype=torch.float32).uniform_(
                -0.1, 0.1, generator=gen
            )
            f = torch.empty_like(x)
            spring_scale = getattr(self, "_spring_scale", 1.0)
            for i in range(t):
                spring = 1.0 - i / t
                if spring_power != 1.0:
                    spring = spring**spring_power
                spring *= spring_scale
                torch.mm(x, self.weight, out=f)
                if self.eager:
                    p.add_(f).add_(self.bias).add_(x, alpha=-spring)
                    x.add_(p)
                    p.masked_fill_(x.abs() > 1, 0.0)
                    x.clamp_(-1, 1)
                    continue
                self.advance[((x.numel() + 255) // 256,)](
                    x, p, f, self.bias, x.numel(), self.n, spring
                )
            s = (x >= 0).to(x.dtype).mul_(2).sub_(1)
            if k and self.eager:
                z = (s @ self.weight).float() + self.bias
                for _ in range(k):
                    gain, j = (-s * z).max(1, keepdim=True)
                    delta = -2 * s.gather(1, j) * (gain > 0)
                    z.add_(self.weight.index_select(0, j.flatten()).float() * delta)
                    s.scatter_add_(1, j, delta)
            elif k:
                torch.mm(s, self.weight, out=f)
                self.relax[(r,)](
                    s,
                    f,
                    self.weight,
                    self.bias,
                    self.n,
                    1 << (self.n - 1).bit_length(),
                    k,
                )
            return s if self.spin else s.add_(1).mul_(0.5)

    def _check(self, x, prior=None):
        return Incumbent(*self._exact.best(x, self.maximize, prior))

    def run(self, *, seed=0, rounds=3):
        """Yield a verified host incumbent after each round. Close to stop."""
        if rounds < 1:
            raise ValueError("expected positive rounds")
        best = None
        for i in range(rounds):
            best = self._check(
                self._sample(seed + i, STAGES[min(i, len(STAGES) - 1)]), best
            )
            value = self._exact.value(best.best_energy)
            yield Incumbent(best.best_solution.clone(), value)


@torch.no_grad()
def checked_best(x, objective, maximize=False):
    """One FP64 projection per candidate set, no sorting or matrix staging."""
    e = verify_candidates(
        x, block=x.shape[1], chunk=len(x), **dict(objective, offset=0.0)
    )
    idx = e.argmax() if maximize else e.argmin()
    y = x.index_select(0, idx.view(1))[0].to(device="cpu", dtype=torch.int8)
    energy = (e.index_select(0, idx.view(1)) + objective.get("offset", 0.0)).item()
    torch.cuda.synchronize(x.device)
    return Incumbent(y, energy)


@torch.no_grad()
def dense_best(x, objective, maximize=False):
    """Specialized CUDA FP64 check for prepared, unbatched dense objectives."""
    spin = "J" in objective
    a = objective["J" if spin else "Q"]
    y = x.double()
    e = ((y @ a) * y).sum(1)
    if spin:
        e.add_((y * objective["linear"]).sum(1))

    # Keep validity and winner selection on device until both are ready.
    valid = ((y == 1) | (y == (-1 if spin else 0))).all() & e.isfinite().all()
    idx = (e.argmax() if maximize else e.argmin()).view(1)
    energy = (e.index_select(0, idx) + objective["offset"]).masked_fill_(
        ~valid, float("nan")
    )
    solution = x.index_select(0, idx)[0].to(device="cpu", dtype=torch.int8)
    value = energy.item()
    torch.cuda.synchronize(x.device)
    if not math.isfinite(value):
        raise ValueError("invalid candidate or nonfinite objective")
    return Incumbent(solution, value)
