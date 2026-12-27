"""Heuristic for repeated binary FM minimization under changing linear costs."""

from dataclasses import dataclass
from time import perf_counter

import torch

from ._flux_audit import Audit


@dataclass
class Answer:
    best_solution: torch.Tensor
    best_energy: torch.Tensor
    solver_metadata: dict
    runtime: float


def _offset(bias):
    if type(bias) not in (float, int) and not isinstance(bias, torch.Tensor):
        raise ValueError("expected scalar or tensor offset")
    if isinstance(bias, torch.Tensor):
        if (
            bias.layout != torch.strided
            or bias.is_complex()
            or bias.dtype == torch.bool
        ):
            raise ValueError("invalid offset")
        if not bias.is_floating_point() and any(
            abs(int(x)) > 2**53 for x in bias.flatten().tolist()
        ):
            raise ValueError("inexact integer offset")
    elif isinstance(bias, int) and abs(bias) > 2**53:
        raise ValueError("inexact integer offset")
    return torch.as_tensor(bias, dtype=torch.float64).detach()


def _real(x, device):
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype not in (torch.float32, torch.float64)
        or x.layout != torch.strided
    ):
        raise ValueError("expected dense float32 or float64 tensor")
    return x.detach().to(
        device=device, copy=True, memory_format=torch.contiguous_format
    )


def _dot(x, v):
    return (x[:, None] @ v).squeeze(1)


@dataclass(frozen=True)
class _Region:
    price: torch.Tensor
    field: torch.Tensor
    ids: torch.Tensor
    exterior: torch.Tensor
    fixed: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    gram: torch.Tensor
    age: int


def _pivots(x, h, g, steps, compiled=True):
    b, r, m = x.shape
    best = x.new_zeros((b, r))
    if x.is_cuda and compiled:
        from ._flux_pivots import pivot

        with torch.cuda.device(x.device):
            pivot[(b * r,)](
                x,
                h.contiguous(),
                g.contiguous(),
                best,
                r,
                m,
                steps,
                num_warps=2,
                enable_fp_fusion=False,
            )
        return x, best
    score = best.clone()
    saved = x.clone()
    diag = g.diagonal(dim1=1, dim2=2)[:, None]
    unlock = torch.zeros_like(x)
    rows = torch.arange(b, device=x.device)[:, None]
    for i in range(steps):
        gain = (2 * x - 1) * h - 0.5 * diag
        val, j = gain.masked_fill(unlock > i, -torch.inf).max(2)
        pos = j[:, :, None]
        delta = 1 - 2 * x.gather(2, pos)
        h += delta * g[rows, j]
        x.scatter_add_(2, pos, delta)
        unlock.scatter_(2, pos, i + 5.0)
        score += val
        saved = torch.where((score > best)[:, :, None], x, saved)
        best = torch.maximum(score, best)
    return saved, best


class Flux:
    """Serial optimizer for fixed V. step(w) and replace(indices, values) return CPU Answers.

    Minimize w.x + sum(i<j) x_i x_j dot(v_i,v_j) plus offset.
    Positions in replace are absolute assignments, distinct within each row.
    No time, optimality, or distributional guarantee.
    """

    _audit_type = Audit

    def _covariance(self):
        return self._a.mT @ self._a

    @torch.no_grad()
    def __init__(self, V, *, seed=0, device="cuda", backend="auto"):
        start = perf_counter()
        if type(seed) != int or not 0 <= seed < 2**63:
            raise ValueError("invalid seed")
        if not isinstance(V, torch.Tensor) or V.ndim not in (2, 3) or not V.numel():
            raise ValueError("expected [N,K] or [B,N,K]")
        n, k = V.shape[-2:]
        b = V.numel() // (n * k)
        if b > 32 or not 512 <= n <= 2**20 or k > 32 or V.numel() > 2**26:
            raise ValueError("outside supported workspace")
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("expected cpu or cuda")
        if device.type == "cuda":
            if (
                not torch.cuda.is_available()
                or torch.cuda.get_device_capability(device)[0] < 8
            ):
                raise ValueError("requires SM80+")
            if (
                torch.cuda.mem_get_info(device)[0]
                < 2**28 + 64 * V.numel() + 128 * b * n
            ):
                raise MemoryError("insufficient device memory")
        if backend not in ("auto", "torch", "triton") or (
            backend == "triton" and device.type != "cuda"
        ):
            raise ValueError("unsupported backend")
        from importlib.util import find_spec

        self._compiled = (
            device.type == "cuda"
            and backend != "torch"
            and find_spec("triton") is not None
        )
        if backend == "triton" and not self._compiled:
            raise ValueError("Triton unavailable")
        self._shape = V.shape[:-1]
        self._v = _real(V, device).reshape(b, n, k)
        self._a = self._v.float()
        self._d = self._a.square().sum(2)
        if not self._d.amax() <= 2**20:
            raise ValueError("invalid or oversized factors")
        self._audit = self._audit_type(self._v, self._compiled)
        self._center = 0.5 * self._a.sum(1)
        self._norm = self._d.mean(1, keepdim=True)
        self._spiky = bool((self._d.amax(1) > 32 * self._norm[:, 0]).any())
        with torch.autocast(device_type=device.type, enabled=False):
            gram = self._covariance()
            gram *= (k / n) / self._norm.clamp_min(1e-20)[:, :, None]
        self._basis = None
        if ((gram - torch.eye(k, device=device)).square().sum((1, 2)) > 0.36).any():
            val, vec = torch.linalg.eigh(gram.cpu().double())
            self._basis = (
                vec.float().to(device),
                val.clamp_min(0.04).float().to(device),
            )
        self._common = None
        if (self._center.square().sum(1) > 16 * n * self._norm[:, 0]).any():
            self._common = _dot(self._center.double(), self._audit.v.double().mT)
        self._state = None
        self._seed = seed
        self._width = 512 if k > 12 and n >= 4096 else 256
        self._steps = 112 if self._compiled and k > 12 else 64
        self._replicas = (
            ((1024 if k > 12 else 256) if self._compiled else 192)
            if device.type == "cuda"
            else 24
        )
        self._passes = 5
        self._reuse = True
        self.setup_time = perf_counter() - start

    def _field(self, y):
        return _dot(y, self._a.mT)

    def _price(self, w, y, steps):
        a, d = self._a, self._d
        c = w - 0.5 * d
        k = a.shape[-1]
        scale = (w.abs().mean(1, keepdim=True) + self._norm).clamp_min(1e-20)
        anchor = None
        if (scale > 4 * self._norm).any():
            centered = (c + self._field(self._center)).abs().mean(1, keepdim=True)
            mask = centered < 0.25 * scale
            if steps == self._passes:
                y = torch.where(mask, self._center, y)
            scale = torch.where(mask, centered.clamp_min(0.0001 * self._norm), scale)
            if mask.any() and steps > 2:
                steps += 3
            if (mask & (scale < 0.0001 * w.abs().mean(1, keepdim=True))).any():
                # Accumulate just the correction around a large common price.
                anchor = torch.where(mask, self._center, 0.0)
                base = (
                    torch.where(mask, self._common, 0.0)
                    if self._common is not None
                    else _dot(anchor.double(), self._audit.v.double().mT)
                )
                c = (w.double() - 0.5 * d.double() + base).float()
                y = y - anchor
        end = max(0.00045, min(0.003, 6 * k / w.shape[1]))
        for t in range(steps):
            temp = (
                scale.clamp_min(1e-20)
                * end
                * (0.08 / end) ** ((steps - t - 1) / max(1, self._passes - 1))
            )
            p = torch.sigmoid(-(c + self._field(y)) / temp)
            stiffness = (d * p * (1 - p)).sum(1, keepdim=True) / (k * temp)
            rhs = _dot(p, a) - y
            if anchor is not None:
                rhs = rhs - anchor
            if self._basis:
                vec, val = self._basis
                change = _dot(_dot(rhs, vec) / (1 + stiffness * val), vec.mT)
            else:
                change = rhs / (1 + stiffness)
            y = y + 0.84 * change
        if anchor is not None:
            return anchor.double() + y.double(), base + _dot(y, a.mT)
        return y, _dot(y, a.mT)

    def _region(self, raw, patch):
        work = raw.float()
        v = self._v
        b, n, k = v.shape
        y = work.new_zeros((b, k))
        passes = self._passes
        if self._state is not None and self._reuse:
            old, prev = self._state[:2]
            if (
                patch is not None
                and patch.shape[1] <= self._width // 4
                and prev.age < 3
            ):
                h = (
                    work.gather(1, patch).to(prev.field.dtype)
                    - 0.5 * self._d.gather(1, patch)
                    + prev.field.gather(1, patch)
                )
                changed = (h < 0).float() * prev.exterior.gather(1, patch)
                delta = changed - prev.fixed.gather(1, patch)
                rows = v.gather(1, patch[:, :, None].expand(-1, -1, k))
                dz = _dot(delta.double(), rows.double())
                z = prev.z + dz
                # A few extreme factors can invalidate an otherwise tiny patch.
                limit = (
                    self._width * 0.5 if not prev.age or k <= 12 else self._width / k
                )
                if (dz.square().sum(1) <= limit * self._norm[:, 0]).all():
                    return _Region(
                        prev.price,
                        prev.field,
                        prev.ids,
                        prev.exterior,
                        prev.fixed.scatter(1, patch, changed),
                        z,
                        prev.a,
                        prev.gram,
                        prev.age + 1,
                    ), "patch"
            m = work.to(prev.field.dtype) - 0.5 * self._d + prev.field
            mismatch = (((m < 0) != prev.fixed.bool()) & prev.exterior).sum(1)
            shift = (work - old.float()).abs().mean(1) / (
                self._norm[:, 0] + work.abs().mean(1)
            ).clamp_min(1e-20)
            if prev.age < 3 and ((mismatch == 0) & (shift < 0.001)).all():
                return _Region(
                    prev.price,
                    prev.field,
                    prev.ids,
                    prev.exterior,
                    prev.fixed,
                    prev.z,
                    prev.a,
                    prev.gram,
                    prev.age + 1,
                ), "reuse"
            if (
                prev.price.dtype == torch.float32
                and ((shift < 0.06) & (mismatch < 0.04 * n)).all()
            ):
                y = prev.price
                passes = 2
        y, field = self._price(work, y, passes)
        m = work.to(field.dtype) - 0.5 * self._d + field
        ids = m.abs().topk(self._width, largest=False, sorted=False).indices
        exterior = torch.ones_like(m, dtype=torch.bool).scatter_(1, ids, False)
        fixed = ((m < 0) & exterior).float()
        z = self._audit.project(fixed[:, None])[:, 0]
        a = v.gather(1, ids[:, :, None].expand(-1, -1, k)).double()
        gram = (a @ a.mT).float()
        return _Region(
            y, field, ids, exterior, fixed, z, a, gram, 0
        ), "refresh" if passes == 2 else "build"

    def _round(self, reg, raw, seed):
        v = reg.a
        y = reg.price.double()
        m = raw.gather(1, reg.ids).double() - 0.5 * v.square().sum(2) + _dot(y, v.mT)
        scale = m.abs().mean(1, keepdim=True).clamp_min(1e-20)
        if reg.age and v.shape[-1] > 12:
            # Correct the rounding distribution after exterior flips, without
            # changing the global price or classifying untouched rows again.
            t = scale * 0.5
            p = torch.sigmoid(-m / t)
            residual = reg.z - y + _dot(p, v)
            curvature = 1 + (p * (1 - p) * v.square().sum(2)).sum(1, keepdim=True) / (
                t * v.size(2)
            )
            change = 0.7 * residual / curvature
            y = y + change
            m = m + _dot(change, v.mT)
        width = self._replicas
        temps = scale * torch.logspace(
            -2, -0.4, width, device=v.device, dtype=torch.float32
        )
        gen = torch.Generator(device=v.device).manual_seed(seed)
        prob = torch.sigmoid(-m.float()[:, None] / temps.float()[:, :, None])
        x = (
            torch.rand(prob.shape, device=v.device, generator=gen, dtype=torch.float32)
            < prob
        ).float()
        x[:, 0] = (m < 0).float()
        z = (reg.z - y).float()[:, None] + x @ v.float()
        h = m.float()[:, None] + z @ v.float().mT
        initial = 0.5 * z.square().sum(2) + (x * m.float()[:, None]).sum(2)
        sol, gain = _pivots(x, h, reg.gram, self._steps, self._compiled)
        top = (initial - gain).topk(8, largest=False).indices
        pool = sol.gather(1, top[:, :, None].expand(-1, -1, self._width))
        if not ((pool == 0) | (pool == 1)).all():
            raise ValueError("nonbinary proposal")
        residual = (reg.z - y)[:, None] + pool.double() @ v
        value = 0.5 * residual.square().sum(2) + (pool * m[:, None]).sum(2)
        trial = pool[torch.arange(len(pool), device=v.device), value.argmin(1)]
        return reg.fixed.scatter(1, reg.ids, trial)

    @torch.no_grad()
    def step(self, w, *, warm_start=None, offset=0.0):
        start = perf_counter()
        if not isinstance(w, torch.Tensor) or w.shape != self._shape:
            raise ValueError("w shape mismatch")
        raw = _real(w, self._v.device)
        return self._solve(raw.reshape(self._d.shape), None, warm_start, offset, start)

    @torch.no_grad()
    def replace(self, indices, values, *, warm_start=None, offset=0.0):
        start = perf_counter()
        if self._state is None:
            raise ValueError("call step first")
        raw = self._state[0]
        if not isinstance(indices, torch.Tensor) or indices.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("expected integer tensor indices")
        if (
            not isinstance(values, torch.Tensor)
            or indices.shape != values.shape
            or indices.numel() > raw.numel()
        ):
            raise ValueError("invalid patch size")
        ids = indices.detach().to(raw.device, dtype=torch.long, copy=True)
        vals = _real(values, raw.device)
        if (
            ids.ndim != len(self._shape)
            or ids.shape != vals.shape
            or ids.shape[:-1] != self._shape[:-1]
            or vals.dtype != raw.dtype
        ):
            raise ValueError("invalid replacements")
        ids = ids.reshape(len(raw), -1)
        if (
            (ids < 0).any()
            or (ids >= raw.size(1)).any()
            or (ids.sort(1).values.diff(dim=1) == 0).any()
        ):
            raise ValueError("out of range or repeated indices")
        return self._solve(
            raw.scatter(1, ids, vals.reshape_as(ids)), ids, warm_start, offset, start
        )

    def _solve(self, raw, patch, warm, offset, start):
        dev = self._v.device
        bias = _offset(offset).to(dev)
        if bias.shape not in ((), self._shape[:-1]) or not bias.isfinite().all():
            raise ValueError("invalid offset")
        if not raw.abs().amax() <= 2**18:
            raise ValueError("nonfinite or oversized costs")
        pool = []
        t = 0
        if self._state:
            pool.append(self._state[2])
            t = self._state[3]
        if warm is not None:
            if (
                not isinstance(warm, torch.Tensor)
                or warm.shape != self._shape
                or warm.is_complex()
                or not ((warm == 0) | (warm == 1)).all()
            ):
                raise ValueError("invalid warm start")
            pool.append(warm.reshape_as(raw).to(dev, torch.float32))
        seed = (self._seed + t * 100000) % 2**63
        with torch.autocast(device_type=dev.type, enabled=False):
            region, mode = self._region(raw, patch)
            proposal = self._round(region, raw, seed)
            if self._spiky:
                pool.append((raw < 0).float())
            pool.extend((proposal, torch.zeros_like(proposal)))
            candidates = torch.stack(pool, 1)
            bits, scores = self._audit.choose(
                raw,
                candidates,
                bias.expand(len(raw)),
                (self._center.double(), self._common)
                if self._common is not None and region.field.dtype == torch.float64
                else None,
            )
            if not scores.isfinite().all():
                raise ValueError("energy overflow")
            host = bits.reshape(self._shape).byte().to("cpu", copy=True)
            energy = scores.reshape(self._shape[:-1]).to("cpu", copy=True)
        info = {
            "strategy": "flux",
            "backend": "triton" if self._compiled else "torch",
            "mode": mode,
            "iteration": t,
            "seed": seed,
            "setup_seconds": self.setup_time,
        }
        answer = Answer(host, energy, info, perf_counter() - start)
        self._state = raw, region, bits, t + 1
        return answer
