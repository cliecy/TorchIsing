"""Opt-in price-guided rounding with a limited-memory compensation walk."""

from time import perf_counter

import numpy as np
import torch
from torchising.low_rank_adaptive import _winner
from torchising.recommend import Answer, solve
from torchising.verification import _extreme, _offset_scores, rerank_candidates


def _price(v, w):
    # Work about x=1/2. Remove the predictable column-space component
    # only to set the continuation scale. It stays in every actual margin.
    k = v.shape[2]
    vt = v.transpose(0, 2, 1)
    ident = np.eye(k)
    q = np.einsum("bnk,bnk->bn", v, v)
    f = w + 0.5 * ((v @ v.sum(1)[:, :, None])[:, :, 0] - q)
    y = np.linalg.solve(vt @ v + 0.01 * ident, -vt @ f[:, :, None])
    rms = np.sqrt(((f + (v @ y)[:, :, 0]) ** 2).mean(1, keepdims=True))
    scale = np.maximum(rms, q.mean(1, keepdims=True) * 1e-5)
    for i in range(11):
        t = scale * (0.62**i)
        p = 1 / (1 + np.exp(np.clip((f + (v @ y)[:, :, 0]) / t, -36, 36)))
        H = ident + (vt * (p * (1 - p) / t)[:, None]) @ v
        y += 0.90 * np.linalg.solve(H, vt @ (p - 0.5)[:, :, None] - y)
    return f + (v @ y)[:, :, 0], y[:, :, 0], scale


def _walk(x, h, G, steps, joint):
    b, r, m = x.shape
    progress = x.new_zeros(b, r)
    if x.is_cuda:
        from ._axis_moves import hops
        with torch.cuda.device(x.device):
            hops[(b * r,)](
                x,
                h.contiguous(),
                G.contiguous(),
                progress,
                r,
                m,
                steps,
                joint,
                num_warps=2,
                enable_fp_fusion=False,
            )
        return x, progress
    best = x.clone()
    high = progress.clone()
    locks = torch.zeros_like(x)
    diag = G.diagonal(dim1=1, dim2=2)[:, None]
    rows = torch.arange(b)[:, None]
    for t in range(steps):
        sign = 1 - 2 * x
        gain = (-sign * h - 0.5 * diag).masked_fill(locks > t, -torch.inf)
        value, first = gain.max(2)
        second = first
        if joint:
            frontier = gain.clone()
            for _ in range(3):
                a, i = frontier.max(2)
                index = i[:, :, None]
                adj = gain - sign * sign.gather(2, index) * G[rows, i]
                bval, l = adj.scatter_(2, index, -torch.inf).max(2)
                use = a + bval > value
                first = torch.where(use, i, first)
                second = torch.where(use, l, second)
                value = torch.maximum(value, a + bval)
                frontier.scatter_(2, index, -torch.inf)
        for l, enabled in ((first, True), (second, first != second)):
            idx = l[:, :, None]
            delta = (
                sign.gather(2, idx) * enabled[:, :, None]
                if torch.is_tensor(enabled)
                else sign.gather(2, idx)
            )
            h += delta * G[rows, l]
            x.scatter_add_(2, idx, delta)
            locks.scatter_(2, idx, t + 5.0)
        progress += value
        best = torch.where((progress > high)[:, :, None], x, best)
        high = torch.maximum(progress, high)
    return best, high


def _tensor(x, dev):
    if not isinstance(x, (torch.Tensor, np.ndarray, int, float, np.number)):
        raise TypeError("expected real array or scalar")
    a = torch.as_tensor(x, device="cpu")
    if a.dtype == torch.bool or a.is_complex() or a.layout != torch.strided:
        raise ValueError("invalid dtype")
    if (
        not a.is_floating_point()
        and a.element_size() >= 8
        and any(abs(int(t)) > 2**53 for t in a.reshape(-1).tolist())
    ):
        raise ValueError("oversized integer")
    a = (
        torch.as_tensor(x, dtype=torch.float64, device=dev)
        .detach()
        .clone()
        .contiguous()
    )
    if not a.isfinite().all():
        raise ValueError("nonfinite input")
    return a


class PreparedAxis:
    """One sequential optimization. Snapshot inputs. step() returns a CPU Answer."""

    @torch.no_grad()
    def __init__(
        self, V, w, *, seed=0, device="cpu", offset=0.0, warm_start=None, maximize=False
    ):
        start = perf_counter()
        if type(seed) != int or not 0 <= seed < 2**63 or type(maximize) != bool:
            raise ValueError("invalid seed or direction")
        if not isinstance(V, (torch.Tensor, np.ndarray)) or V.ndim not in (2, 3):
            raise ValueError("expected [N,K] or [B,N,K]")
        n, k = V.shape[-2:]
        self.single = V.ndim == 2
        b = 1 if self.single else V.shape[0]
        dev = torch.device(device)
        if not (
            1 <= b <= 16
            and 1 <= n <= 8192
            and 1 <= k <= 64
            and dev.type in ("cpu", "cuda")
        ):
            raise ValueError("outside supported shape or device")
        if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8:
            raise ValueError("CUDA SM80+ required")
        v = _tensor(V, "cpu").reshape(b, n, k)
        c = _tensor(w, "cpu")
        bias = _tensor(offset, "cpu")
        if c.shape != V.shape[:-1] or bias.shape not in ((), V.shape[:-2]):
            raise ValueError("wrong linear or offset shape")
        self.bias = bias.expand(b).to(dev)
        self.seed = seed
        self.maximize = maximize
        self.iteration = 0
        self._joint = True
        self._width = 256
        self._replicas = 192 if dev.type == "cuda" else 24
        self._steps = 28
        self.x = torch.zeros((b, n), device=dev)
        if warm_start is not None:
            if not isinstance(warm_start, (torch.Tensor, np.ndarray)):
                raise ValueError("warm start must be a tensor or ndarray")
            x = torch.as_tensor(warm_start)
            if x.shape != c.shape or x.is_complex() or not ((x == 0) | (x == 1)).all():
                raise ValueError("invalid warm start")
            self.x = x.detach().reshape(b, n).to(dev, torch.float32, copy=True)
        c = c.reshape(b, n)
        self.v, self.w = v.to(dev), c.to(dev)
        self.mode = "default"
        if n <= 10 and b * (1 << n) * n * k <= 6000000:
            self.mode = "enumerate"
        elif not maximize and n >= 512 and k <= 48 and not _extreme(v, c):
            norms = v.square().sum(2).mean(1)
            if (
                (norms > 2**-16) & (norms < 2**16) & (c.abs().amax(1) < norms * 1e4)
            ).all():
                m, y, q = _price(v.numpy(), c.numpy())
                self.margin, self.price, self.temp = [
                    torch.from_numpy(a).to(dev) for a in (m, y, q)
                ]
                self.mode = "price"
        self.setup_time = perf_counter() - start

    def _round(self, seed):
        v = self.v
        _b, _n, k = v.shape
        r = self._replicas
        width = self._width
        generator = torch.Generator(device=v.device).manual_seed(seed)
        # Widen subsequent searches with a changing set of near-boundary sites.
        rank = self.margin.abs()
        if self.iteration:
            jitter = torch.rand(rank.shape, device=v.device, generator=generator)
            rank = rank * (0.25 + jitter)
        ids = rank.topk(width, largest=False).indices
        a = v.gather(1, ids[:, :, None].expand(-1, -1, k))
        h = self.margin.gather(1, ids)
        fixed = (self.margin < 0).float().scatter_(1, ids, 0.0)
        base = ((fixed.double() - 0.5)[:, None] @ v) - self.price[:, None]
        gram = (a @ a.mT).float()
        temps = torch.logspace(-2.5, -1, r, device=v.device) * self.temp
        prob = torch.sigmoid(-h[:, None] / temps[:, :, None]).float()
        x = (
            torch.rand(prob.shape, device=v.device, generator=generator) < prob
        ).float()
        x[:, 0] = (h < 0).float()
        z = base.float() + x @ a.float()
        field = h.float()[:, None] + z @ a.float().mT
        initial = 0.5 * z.square().sum(2) + (x * h.float()[:, None]).sum(2)
        best, improvement = _walk(x, field, gram, self._steps, self._joint)
        choices = (initial - improvement).topk(min(8, r), largest=False).indices
        finalists = best.gather(1, choices[:, :, None].expand(-1, -1, width))
        return (
            fixed[:, None]
            .expand(-1, choices.size(1), -1)
            .scatter(2, ids[:, None].expand_as(finalists), finalists)
        )

    @torch.no_grad()
    def step(self):
        start = perf_counter()
        seed = (self.seed + self.iteration * 100000) % (2**63)
        b, n, _ = self.v.shape
        dev = self.v.device
        with torch.autocast(device_type=dev.type, enabled=False):
            if self.mode == "price":
                candidates = self._round(seed)
            elif self.mode == "enumerate":
                j = torch.arange(n, device=dev)
                candidates = (
                    ((torch.arange(1 << n, device=dev)[:, None] >> j) & 1)
                    .float()
                    .expand(b, -1, -1)
                )
            else:
                a = solve(
                    V=self.v,
                    linear=self.w,
                    maximize=self.maximize,
                    device=dev,
                    seed=seed,
                    warm_start=self.x,
                )
                candidates = a.best_solution.to(dev)[:, None]
            pool = torch.cat(
                [
                    self.x[:, None],
                    torch.zeros_like(self.x[:, None]),
                    torch.ones_like(self.x[:, None]),
                    candidates,
                ],
                1,
            )
            if self.maximize:
                ans = rerank_candidates(pool, maximize=True, V=self.v, linear=self.w)
                x, raw = ans.best_solution, ans.best_energy
            else:
                x, raw = _winner(self.v, self.w, pool)
            energies = _offset_scores(
                self.v, self.w, x[:, None], raw[:, None], self.bias[:, None]
            )[:, 0]
            if not energies.isfinite().all():
                raise ValueError("energy overflow")
            bits = x.to("cpu", copy=True)
            scores = energies.to("cpu", copy=True)
        meta = {
            "strategy": "axis",
            "route": self.mode,
            "seed": seed,
            "setup_seconds": self.setup_time,
        }
        result = Answer(
            bits[0] if self.single else bits,
            scores[0] if self.single else scores,
            meta,
            perf_counter() - start,
        )
        self.x = x
        self.iteration += 1
        return result
