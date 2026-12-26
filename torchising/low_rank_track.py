"""Opt-in stateful FM minimization with fixed factors and changing linear terms."""

import math
from time import perf_counter

import torch

from .low_rank_active import _project
from .low_rank_adaptive import _winner
from .recommend import Answer, _real
from .verification import _candidates, _extreme, _offset_scores


def _copy(a, device):
    if (
        not isinstance(a, torch.Tensor)
        or a.layout != torch.strided
        or a.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("expected dense float32/float64 tensors")
    return a.detach().to(
        device=device, copy=True, memory_format=torch.contiguous_format
    )


def _walk(v, w, x, r, seed):
    """A batch of cyclic guided sweeps restricted to the current boundary."""
    from ._low_rank_moves import run

    b, n, _ = v.shape
    t = 2 * n
    rng = torch.Generator(device=v.device).manual_seed(seed)
    picks = torch.randint(
        n, (b, r, t, 2), generator=rng, dtype=torch.int32, device=v.device
    )
    picks[..., 0] = (picks[:, :, :1, 0] + torch.arange(t, device=v.device)) % n
    u = torch.rand((b, r, t), device=v.device, generator=rng, dtype=v.dtype)
    scale = (v.square().sum(2) + w.abs()).mean(1, keepdim=True).clamp_min(1e-25)
    temp = 0.25 * torch.exp(torch.linspace(0, -6, t, dtype=v.dtype, device=v.device))
    threshold = u.clamp_min_(1e-30).log_().mul_(temp * scale[..., None])
    out = x[:, None].expand(-1, r, -1).contiguous()
    with torch.cuda.device(v.device):
        run(out, out @ v, v, w, picks, threshold, -1, 8)
    return out


class FactorTracker:
    """Track one [N,K] or [B,N,K] CUDA minimization. Call step(new_w) in order.

    A step returns CPU bits and float64 energies. Coefficients are copied.
    Use a separate object for each independent stream. No concurrent steps.
    This is a heuristic, without an error certificate or sampling guarantee.
    """

    @torch.no_grad()
    def __init__(self, V, *, seed=0, device="cuda"):
        start = perf_counter()
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("bad seed")
        if not isinstance(V, torch.Tensor) or V.ndim not in (2, 3) or not V.numel():
            raise ValueError("expected nonempty tensor [N,K] or [B,N,K]")
        n, k = V.shape[-2:]
        b = V.numel() // (n * k)
        if n < 16 or n > 2**20 or k > 32 or V.numel() > 2**26 or b > 32:
            raise ValueError("outside tracker workspace")
        device = torch.device(device)
        if (
            device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device)[0] < 8
        ):
            raise ValueError("requires CUDA SM80+")
        if torch.cuda.mem_get_info(device)[0] < 2**28 + 64 * V.numel() + 128 * b * n:
            raise MemoryError("insufficient CUDA workspace")
        self._shape = V.shape[:-1]
        self._seed = seed
        self._v = _copy(V, device).reshape(b, n, k)
        self._a = self._v.float()
        self._diag = self._a.square().sum(2)
        if not (self._diag.amax() <= 2**20):
            raise ValueError("invalid or oversized factor norms")
        self._extreme = _extreme(self._v, None)
        # Approximate the weighted Hessian by its trace times the fixed
        # normalized covariance. Leave diffuse factors on the scalar path.
        with torch.autocast(device_type="cuda", enabled=False):
            g = self._a.mT @ self._a
            norm = self._diag.sum(1).clamp_min(1e-20)
            g = g * (k / norm)[:, None, None]
        self._basis = None
        if (
            (g - torch.eye(k, device=device, dtype=g.dtype)).square().sum((1, 2)) > 0.36
        ).any():
            values, basis = torch.linalg.eigh(g.cpu().double())
            self._basis = (
                basis.float().to(device),
                values.clamp_min(0.04).float().to(device),
            )
        # Retain the conservative all-pairs absolute bound. A narrow gap
        # or cancellation still goes through the standard integrated guard.
        mass = self._v.abs().sum(1, dtype=torch.double)
        self._bound = 0.5 * mass.square().sum(1)
        torch.cuda.synchronize(device)
        self._state = None
        self._reuse = True
        self.setup_time = perf_counter() - start

    def _predict(self, w):
        a, diag = self._a, self._diag
        h = w - 0.5 * diag
        scale = (w.abs() + diag).mean(1, keepdim=True).clamp_min(1e-20)
        b, n, k = a.shape
        width = min(n, max(256, 16 * k))
        y = a.new_zeros(b, k)
        passes = 8
        if self._reuse and self._state is not None:
            previous, price, field = self._state[:3]
            margin = h + field
            changes = ((margin < 0) != ((previous - 0.5 * diag + field) < 0)).sum(1)
            shift = (w - previous).abs().mean(1) / scale.flatten()
            if ((shift < 0.08) & (changes < n * 0.06)).all():
                y = price
                passes = (
                    0 if self._state[4] % 4 and (changes <= width // 4).all() else 2
                )
                if not passes:
                    return margin, y, field, passes
        for i in range(passes):
            temp = scale * (0.2 * math.exp(-4 * (i + 8 - passes) / 7))
            p = torch.sigmoid(-(h + _project(y, a.mT)) / temp)
            curvature = 1 + (diag * p * (1 - p)).sum(1, keepdim=True) / (k * temp)
            residual = _project(p, a) - y
            if self._basis is not None:
                basis, values = self._basis
                correction = _project(residual, basis) / (1 + (curvature - 1) * values)
                delta = _project(correction, basis.mT)
            else:
                delta = residual / curvature
            y = y + 0.85 * delta
        field = _project(y, a.mT)
        return h + field, y, field, passes

    def _select(self, w, pool):
        from ._active_score import scores

        v = self._v
        if self._extreme or _extreme(None, w):
            return _winner(v, w, pool)
        e, _ = scores(v, w, pool)
        order = e.topk(2, largest=False)
        best, runner = order.values.unbind(1)
        # Larger than the tile guard depth even for the maximum supported
        # dimensions. Reuse is only an early clearance test.
        bound = (self._bound + w.abs().sum(1, dtype=torch.double)) * torch.finfo(
            torch.double
        ).eps
        safety = bound * max(2**22, 1e10 / v.size(1) ** 2)
        clear = (
            (runner - best > bound * 512) & (best.abs() > safety) & e.isfinite().all(1)
        )
        if not clear.all():
            return _winner(v, w, pool)
        return pool[torch.arange(len(pool), device=v.device), order.indices[:, 0]], best

    @torch.no_grad()
    def step(self, w, *, warm_start=None, offset=0.0):
        start = perf_counter()
        dev = self._v.device
        if not isinstance(w, torch.Tensor) or w.shape != self._shape:
            raise ValueError("expected w matching V")
        b, n, k = self._a.shape
        raw = _copy(w, dev).reshape(b, n)
        bias = _real(offset)
        if bias.shape not in ((), self._shape[:-1]):
            raise ValueError("invalid offset")
        bias = bias.expand(b).to(dev)
        if not (raw.abs().amax() <= 2**18):
            raise ValueError("invalid or oversized linear terms")
        pool = []
        iteration = 0
        if self._state is not None:
            pool.append(self._state[3])
            iteration = self._state[4]
        if warm_start is not None:
            x = _candidates(warm_start)
            if (
                x.shape != self._shape
                or x.is_complex()
                or not ((x == 0) | (x == 1)).all()
            ):
                raise ValueError("warm start must match w and be binary")
            pool.append(x.reshape(b, n).to(dev, torch.float32))
        seed = (self._seed + iteration * 100000) % 2**63
        with torch.autocast(device_type="cuda", enabled=False):
            work = raw.float()
            margin, y, field, passes = self._predict(work)
            width = min(n, max(256, 16 * k))
            from ._active_score import scores as project_scores

            x = (margin < 0).float()
            reused = False
            if passes == 0:
                ids, fixed, z, radius = self._state[5:]
                # A cached exterior is valid for proposal generation only
                # while its signs stay fixed and its margins remain separated.
                signed = (1 - 2 * fixed) * margin
                signed.scatter_(1, ids, torch.inf)
                reused = bool((signed.amin(1) >= radius * 0.5).all())
            if not reused:
                ranks = margin.abs().topk(width, largest=False)
                ids = ranks.indices
                radius = ranks.values[:, -1].clone()
                fixed = x.scatter(1, ids, 0.0)
                _, partials = project_scores(self._v, raw, fixed[:, None])
                z = partials[:, 0].sum(1)
            a = self._v.gather(1, ids[:, :, None].expand(-1, -1, k))
            linear = raw.gather(1, ids).double() + _project(z, a.double().mT)
            initial = x.gather(1, ids)
            moves = _walk(a.float(), linear.float(), initial, 32, seed)
            # Local scores only propose one trial. The complete trial and
            # every incumbent are compared separately on full coefficients.
            local = torch.cat((initial[:, None], moves), 1)
            if not ((local == 0) | (local == 1)).all():
                raise ValueError("nonbinary restricted proposal")
            local_scores, _ = project_scores(a, linear, local)
            proposal = local[torch.arange(b, device=dev), local_scores.argmin(1)]
            pool.append(fixed.scatter(1, ids, proposal))
            pool.append(torch.zeros_like(x))
            bits, energy = self._select(raw, torch.stack(pool, 1))
            total = _offset_scores(
                self._v, raw, bits[:, None], energy[:, None], bias[:, None]
            )
            if not total.isfinite().all():
                raise ValueError("nonfinite result")
            host = bits.reshape(self._shape).cpu()
            scores = total.reshape(self._shape[:-1]).cpu()
        meta = {
            "seed": seed,
            "iteration": iteration,
            "dual_passes": passes,
            "width": width,
            "reused_projection": reused,
            "spectral": self._basis is not None,
            "strategy": "track",
            "setup_seconds": self.setup_time,
        }
        answer = Answer(host, scores, meta, perf_counter() - start)
        self._state = (work, y, field, bits, iteration + 1, ids, fixed, z, radius)
        return answer
