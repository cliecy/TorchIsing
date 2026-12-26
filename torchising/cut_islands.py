"""Adaptive elite-population search for integral signed cuts."""

from operator import index
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from .cut_latency import QuickCut
from .cut_valley import _batch, _verify
from .sparse_gpu_search import CutResult, _graph


class IslandCut:
    """Anytime CUDA maximization. Each step returns a verified CPU incumbent.

    Use fresh objects for independent runs. Integral coefficients only.
    Each mode manages a bounded population of distinct elite cuts.
    """

    def __init__(self, indices, weights, *, n, device="cuda", mode="wide"):
        t = perf_counter()
        if mode not in ("deep", "drift", "swell", "wide"):
            raise ValueError("unknown island strategy")
        self._n = index(n)
        self._raw = i, j, w = tuple(
            np.require(a, requirements=["C", "A"])
            for a in _graph(indices, weights, n, None)
        )
        if not np.equal(w, np.trunc(w)).all() or np.abs(w).sum() > 2**50:
            raise ValueError("expected integers with absolute sum <= 2^50")
        self._q = QuickCut((i, j), w, n=n, device=device)
        self._mode = mode
        self._pool = []
        self._turn = 0
        self._lock = Lock()
        self._strength = np.bincount(i, np.abs(w), minlength=n) + np.bincount(
            j, np.abs(w), minlength=n
        )
        self._order = np.argsort(-self._strength)
        self._rank = torch.as_tensor(
            np.argsort(self._order).astype("i"), device=self._q._device
        )
        self.preprocessing_time = perf_counter() - t
        self.last_move = None

    def _parents(self, rng):
        pool = np.stack([x for _, x in self._pool])
        leader = 0 if rng.random() < 0.75 else int(rng.integers(min(len(pool), 6)))
        pool[[0, leader]] = pool[[leader, 0]]
        diff = pool ^ pool[0]
        # Align spin complements using weighted overlap rather than bit count.
        pool[(diff @ self._strength) > self._strength.sum() / 2] ^= 1
        return pool

    def _population(self, rng, seed, pool):
        if self._mode == "wide":
            return self._tide(rng, seed, pool)
        if self._mode == "drift":
            return self._drift(rng, seed, pool)
        parents = None
        fixed = 0
        if len(pool) and self._turn % 5:
            ids = rng.integers(len(pool), size=96)
            ids[:32] = 0
            parents = pool[ids]
            if self._turn % 3:
                # Complement-aligned majority recombination in half the lanes.
                a, b = pool[rng.integers(len(pool), size=(2, 48))]
                parents[48:] = np.where(a == b, a, parents[48:])
            else:
                fixed = min(self._n, max(2, int(2 * np.sqrt(self._n))))
                rows = np.arange(32, 96)
                cols = (rng.random((4, len(rows))) ** 2 * fixed).astype(int)
                parents[rows, self._order[cols]] ^= 1
        depth = 512 if not self._turn else (3072 if self._turn < 7 else 6144)
        hot = 0.32 if parents is None else float(rng.choice([0.28, 0.36, 0.43]))
        select = depth // 32
        if self._mode == "swell" and self._turn >= 5:
            depth = 12288
            select = depth // 64
        return _batch(
            self._q,
            seed,
            depth,
            128,
            hot,
            parents,
            k=20,
            rank=self._rank,
            fixed=fixed,
            cross=True,
            select=select,
        )

    def _tide(self, rng, seed, pool):
        # Rank by local support shared by a random subfamily. A different
        # fraction of that backbone is protected in each generation.
        steps = 512 if not self._turn else (3072 if self._turn < 6 else 6144)
        r = 256
        if not len(pool) or self._turn % 9 == 0:
            return _batch(
                self._q,
                seed,
                steps,
                r,
                0.32,
                k=24,
                rank=self._rank,
                cross=True,
                select=steps // 32,
            )
        family = pool[rng.choice(len(pool), size=5)]
        family[:2] = pool[0]
        agreement = np.abs(2.0 * family.mean(axis=0) - 1.0)
        key = agreement * (self._strength**0.35) * rng.uniform(0.5, 1.5, self._n)
        order = np.argsort(-key)
        rank = torch.as_tensor(np.argsort(order).astype("i"), device=self._q._device)
        frac = float(rng.choice([0.0, 0.01, 0.05, 0.15, 0.3]))
        fixed = int(self._n * frac)
        parents = pool[rng.integers(len(pool), size=r)]
        parents[: r // 2] = pool[0]
        parents[r // 2 : 3 * r // 4] = family.sum(axis=0) >= 3
        if fixed:
            parents[:, order[:fixed]] = pool[0, order[:fixed]]
        hot = float(rng.choice([0.32, 0.39, 0.46, 0.56]))
        return _batch(
            self._q,
            seed,
            steps,
            r,
            hot,
            parents,
            k=24,
            rank=rank,
            fixed=fixed,
            cross=True,
            select=steps // 32,
        )

    def _drift(self, rng, seed, pool):
        # Exchange with elites selected by weighted disagreement.
        turn = self._turn
        depth = 512 if not turn else (3072 if turn < 6 else 8192)
        if not turn or turn % 11 == 0:
            return _batch(
                self._q,
                seed,
                depth,
                128,
                0.32,
                k=20,
                rank=self._rank,
                select=depth // 32,
                cross=True,
            )
        d = (pool ^ pool[0]) @ self._strength
        radius = rng.uniform(0.12, 0.45) * self._strength.sum()
        picks = np.argsort(np.abs(d - radius))[:4]
        mates = pool[rng.choice(picks, size=(2, 128))]
        parents = np.where(mates[0] == mates[1], mates[0], pool[0])
        parents[:48] = pool[0]
        parents[48:80] = mates[0, :32]
        h = min(self._n, max(1, int(2 * np.sqrt(self._n))))
        fixed = 0
        if turn % 4 == 1:
            fixed = h
            # Each group with the same temperature retains a different
            # pattern of flips among high strength vertices.
            pivots = self._order[(rng.random((8, 3)) ** 2 * h).astype(int)]
            parents[:, self._order[:h]] = pool[0, self._order[:h]]
            for k in range(1, 8):
                parents[k::8, pivots[k, : 1 + k % 3]] ^= 1
        elif turn % 4 == 2:
            fixed = int(rng.uniform(0.005, 0.15) * self._n)
        hot = float(rng.choice([0.30, 0.39, 0.48, 0.57]))
        return _batch(
            self._q,
            seed,
            depth,
            128,
            hot,
            parents,
            k=20,
            rank=self._rank,
            fixed=fixed,
            select=depth // 64,
            cross=True,
        )

    @torch.no_grad()
    def step(self, seed=0):
        start = perf_counter()
        seed = index(seed) % 2**32
        rng = np.random.default_rng(seed)
        with self._lock:
            parents = self._parents(rng) if self._pool else []
            batch = self._population(rng, seed, parents)
            pool = self._pool.copy()
            for x, v in zip(*batch):
                if x.shape != (self._n,) or not ((x == 0) | (x == 1)).all():
                    raise ArithmeticError("invalid candidate")
                score = _verify(self._raw, x, v)
                if score != v:
                    raise ArithmeticError("integral cut mismatch")
                for k, (s, y) in enumerate(pool):
                    d = np.count_nonzero(x != y)
                    if min(d, self._n - d) < max(1, self._n // 150):
                        if s < score:
                            pool[k] = (score, x.copy())
                        break
                else:
                    pool.append((score, x.copy()))
                pool.sort(key=lambda t: -t[0])
                del pool[32:]
            self._pool = pool
            self._turn += 1
            self.last_move = self._mode
            score, x = pool[0]
            return CutResult(
                torch.from_numpy(x.copy()),
                torch.tensor(score, dtype=torch.float64, device="cpu"),
                perf_counter() - start,
                self.preprocessing_time,
            )
