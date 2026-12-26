"""Two-stage, snapshot-bound FM minimization. CUDA is optional until requested."""

from time import perf_counter

import numpy as np
import torch

from .low_rank_azimuth import PreparedAzimuth, _cpu_walk, _rank, _starts
from .recommend import Answer
from .verification import _offset_scores

_LANES = 512


class _Bank:
    """Keep static inputs on device. No shared or pointer-keyed caches."""

    def __init__(self, p, device):
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device)[0] < 8
        ):
            raise RuntimeError("CUDA refinement requires SM80+ and Triton")
        with torch.cuda.device(device):
            self.dev = torch.device("cuda", torch.cuda.current_device())
            self.v = torch.as_tensor(p.v, device=self.dev)
            self.price = torch.as_tensor(p.price, device=self.dev)
            self.margin = torch.as_tensor(p.m, device=self.dev, dtype=torch.float32)
            self.start = torch.as_tensor(p.start, device=self.dev, dtype=torch.float32)
            self.rows = torch.arange(len(p.v), device=self.dev)[:, None]
            self.temp = torch.as_tensor(p.scale, device=self.dev, dtype=torch.float32)
            self.grid = torch.logspace(
                -2.7, -0.95, _LANES, device=self.dev, dtype=torch.float32
            )
            self.grid = self.grid[None, :, None] * self.temp[:, None, :]

    def propose(self, incumbent, seed, iteration):
        from ._meridian_walk import walk

        with torch.cuda.device(self.dev), torch.autocast("cuda", enabled=False):
            rng = torch.Generator(device=self.dev).manual_seed(seed)
            m = self.margin
            b, _n = m.shape
            old = torch.as_tensor(incumbent, device=self.dev, dtype=torch.float32)
            # Reopen the boundary, keeping disagreements in the same pocket
            # on alternate rounds so that parents can exchange whole blocks.
            key = m.abs()
            if iteration:
                key = key * (
                    0.16
                    + torch.rand(m.shape, generator=rng, device=self.dev, dtype=m.dtype)
                )
                if iteration % 2:
                    key = key.masked_fill(old != self.start, -1)
            ids = key.topk(256, largest=False, sorted=False).indices
            a = self.v[self.rows, ids]
            h = m.gather(1, ids)
            parents = torch.stack((self.start, old), dim=1)
            index = ids[:, None].expand(-1, 2, -1)
            fixed = parents.scatter(2, index, 0.0)
            base = (fixed.double() @ self.v - self.price[:, None]).float()
            aa = a.float()
            gram = aa @ aa.mT
            # Half the lanes are logistic roundings. The other half mix the
            # two parents and randomly inject bits sampled from the same dual.
            prob = torch.sigmoid(-h[:, None] / self.grid)
            u = torch.rand(prob.shape, device=self.dev, dtype=m.dtype, generator=rng)
            v = torch.rand(prob.shape, device=self.dev, dtype=m.dtype, generator=rng)
            starts = parents.gather(2, index)
            cross = torch.where(v < 0.5, starts[:, 0:1], starts[:, 1:2])
            mixed = torch.where(v < 0.27, (1 - u < prob).float(), cross)
            mixed[:, ::3] = (1 - u[:, ::3] < prob[:, ::3]).float()
            z = torch.stack(((u < prob).float(), mixed), 1)
            z[:, :, 0] = starts
            z = z.view(b, 2 * _LANES, 256)
            residual = (z @ aa).view(b, 2, _LANES, -1) + base[:, :, None]
            residual = residual.flatten(1, 2)
            field = residual @ aa.mT + h[:, None]
            cost = 0.5 * residual.square().sum(2) + (h[:, None] * z).sum(2)
            walk[(b * 2 * _LANES,)](
                z,
                field,
                gram,
                cost,
                2 * _LANES,
                36,
                num_warps=1,
                enable_fp_fusion=False,
            )
            # Marginal energies of banks with different exteriors are not
            # comparable. Only shortlist within each, then rescore on host.
            lane = cost.view(b, 2, _LANES).topk(2, largest=False).indices
            chosen = z.view(b, 2, _LANES, 256).gather(
                2, lane[..., None].expand(-1, -1, -1, 256)
            )
            return ids.cpu().numpy(), chosen.byte().cpu().numpy()


class PreparedMeridian:
    """Minimize a binary FM with one immutable model per sequential run."""

    def __init__(
        self, V, w, *, seed=0, offset=0.0, warm_start=None, device="cuda", first="cpu"
    ):
        start = perf_counter()
        dev = torch.device(device)
        if (
            first not in ("cpu", "cuda")
            or dev.type not in ("cpu", "cuda")
            or (first == "cuda" and dev.type != "cuda")
        ):
            raise ValueError("invalid first step or continuation device")
        p = PreparedAzimuth(V, w, seed=seed, offset=offset, warm_start=warm_start)
        if dev.type == "cuda" and p.v.shape[1] < 256:
            raise ValueError("CUDA bank needs at least 256 variables")
        self._p = p
        self._dev = dev
        self._first = first
        self._warm = warm_start is not None
        self._bank = _Bank(p, dev) if first == "cuda" else None
        self._iteration = 0
        self.setup_seconds = perf_counter() - start

    def _host(self, seed):
        p = self._p
        rows = np.arange(len(p.v))[:, None]
        ids, a, h, base = p.initial
        z = _starts(
            h,
            p.scale,
            p.x[rows, ids],
            p.start[rows, ids],
            np.random.default_rng(seed),
            14,
        )
        proposal = p.start.copy()
        proposal[rows, ids] = _cpu_walk(a, h, base, z, 11)
        return [proposal]

    def _gpu(self, seed):
        p = self._p
        if self._bank is None:
            self._bank = _Bank(p, self._dev)
        anchor2 = p.x if self._iteration or self._warm else p.start
        ids, local = self._bank.propose(anchor2, seed, self._iteration)
        pool = []
        rows = np.arange(len(p.v))[:, None]
        for i, anchor in enumerate((p.start, anchor2)):
            for j in range(2):
                x = anchor.copy()
                x[rows, ids] = local[:, i, j]
                pool.append(x)
        return pool

    @torch.no_grad()
    def step(self):
        start = perf_counter()
        p = self._p
        t = self._iteration
        seed = (p.seed + t * 100000) % (2**63)
        gpu = (self._first == "cuda" or t > 0) and self._dev.type == "cuda"
        if t and not gpu:
            result = p.step()
            result.solver_metadata.update(
                strategy="meridian", setup_seconds=self.setup_seconds
            )
            self._iteration += 1
            return result
        pool = [p.x] + (self._gpu(seed) if gpu else self._host(seed))
        if t == 0:
            pool.extend((p.start, np.zeros_like(p.x), np.ones_like(p.x)))
        x, raw = _rank(p.v, p.w, p.c, pool)
        energy = _offset_scores(
            torch.from_numpy(p.v),
            torch.from_numpy(p.w),
            torch.from_numpy(x[:, None]),
            torch.from_numpy(raw[:, None]),
            p.bias[:, None],
        )[:, 0]
        if not energy.isfinite().all():
            raise ValueError("nonfinite objective")
        y = torch.from_numpy(x).byte()
        p.x = x
        p.initial = None
        p.iteration = self._iteration = t + 1
        meta = {
            "strategy": "meridian",
            "backend": "cuda" if gpu else "cpu",
            "seed": seed,
            "step": t + 1,
            "setup_seconds": self.setup_seconds,
        }
        return Answer(
            y[0] if p.single else y,
            energy[0] if p.single else energy,
            meta,
            perf_counter() - start,
        )

    def run(self, rounds=2):
        if type(rounds) != int or rounds < 1:
            raise ValueError("invalid rounds")
        for _ in range(rounds):
            yield self.step()
