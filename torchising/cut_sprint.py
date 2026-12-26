"""Opt-in short signed Max-Cut search with a native path opening."""

import ctypes as C
from functools import cache
from operator import index
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from ._cut_chains import Boundary
from ._sparse_score import cut_score
from .cut_latency import QuickCut
from .sparse_anytime import _opening
from .sparse_gpu_search import CutResult, _graph


@cache
def _functions():
    from . import _sprint

    lib = C.CDLL(_sprint.__file__)
    plan, scan = lib.sprint_plan, lib.sprint_scan
    plan.argtypes = [C.c_int] * 2 + [C.c_void_p] * 11
    scan.argtypes = [C.c_int] * 3 + [C.c_void_p] * 8
    plan.restype = scan.restype = C.c_int
    return plan, scan


def _ptr(*arrays):
    return [a.ctypes.data for a in arrays]


def _plan(n, raw):
    i, j, w = raw
    if np.abs(w).sum() >= 2**29 or not np.equal(w, np.trunc(w)).all():
        return None
    centers = np.empty(n, np.int32)
    order = np.empty(n, np.int32)
    adj = np.zeros((n, 4), np.int32)
    fields = np.zeros((n, 4))
    links = np.empty(n)
    ends = np.empty((len(i), 2), np.int32)
    inside = np.empty(len(i))
    sizes = np.empty(3, np.int32)
    status = _functions()[0](
        n,
        len(i),
        *_ptr(i, j, w, centers, order, adj, fields, links, ends, inside, sizes),
    )
    if status < 0:
        raise MemoryError("path planning failed")
    if not status:
        return None
    h, k, m = sizes
    return (
        centers[:h],
        order[:k],
        (adj[:k], fields[:k], links[:k], ends[:m], inside[:m]),
    )


class SprintCut:
    """Return a verified incumbent on each step. Create a fresh instance per run.

    Bounded integral path problems start on one CPU thread. Larger boundaries
    continue on CUDA, or set device='cpu' for CPU-only path enumeration.
    Other graphs require CUDA and use QuickCut kernels. No hard deadline.
    """

    def __init__(self, indices, weights, *, n, device="cuda", mask=None):
        t = perf_counter()
        self._n = n = index(n)
        dev = torch.device(device)
        if dev.type not in ("cuda", "cpu") or not 0 < n <= 32768:
            raise ValueError("expected CPU or CUDA and 1..32768 vertices")
        self._raw = tuple(
            np.require(a, requirements=["C", "A"])
            for a in _graph(indices, weights, n, mask)
        )
        try:
            self._paths = _plan(n, self._raw)
        except ImportError:
            self._paths = None
        self._quick = None
        self._device = dev
        self._turn = self._done = 0
        self._total = None
        self._boundary = None
        self._best = None
        self._score = -np.inf
        self._lock = Lock()
        if self._paths is None:
            if dev.type == "cpu":
                raise ValueError("CPU path solver unavailable for this graph or build")
        else:
            self._total = 1 << max(0, len(self._paths[0]) - 1)
        self.preprocessing_time = perf_counter() - t

    @property
    def complete(self):
        """True only after exact enumeration of the entire boundary."""
        return self._done == self._total

    def _cpu(self, seed):
        centers, order, data = self._paths
        if self._done == 0:
            rng = np.random.default_rng(seed)
            self._stride = int(rng.integers(1, 2**30)) | 1
            self._shift = int(rng.integers(self._total))
        count = min(self._total - self._done, 128 if not self._done else 512)
        # Odd stride permutes the power-of-two domain. Pin the first bit
        # to zero since global complement leaves every crossing unchanged.
        seq = np.arange(self._done, self._done + count, dtype=np.int64)
        code = (((seq * self._stride + self._shift) & (self._total - 1)) * 2).astype(
            np.int32
        )
        scores = np.empty(count, np.int32)
        trace = np.empty(len(order), np.uint8)
        k = _functions()[1](
            len(order), len(data[-1]), count, *_ptr(*data, code, scores, trace)
        )
        if k < 0:
            raise MemoryError("path scan failed")
        x = np.empty(self._n, np.uint8)
        x[order] = trace
        x[centers] = (int(code[k]) >> np.arange(len(centers))) & 1
        return x, float(scores[k]), self._done + count

    def _path_step(self, seed):
        if self._device.type == "cpu" or not self._turn or not len(self._paths[1]):
            x, v, done = self._cpu(seed)
        else:
            if self._boundary is None:
                dev = self._device.index
                if dev is None:
                    dev = torch.cuda.current_device()
                with torch.cuda.device(dev):
                    b = Boundary(self._paths, dev, seed)
                # Continue the native permutation without repeating its prefix.
                b.mult, b.shift, b.done = self._stride, self._shift, self._done
                self._boundary = b
            b = self._boundary
            b.done = self._done
            with torch.cuda.device(b.device):
                x, v = b.solve(np.random.default_rng(seed), self._best)
                torch.cuda.synchronize(b.device)
            done = b.done
        i, j, w = self._raw
        if not ((x == 0) | (x == 1)).all() or w[x[i] != x[j]].sum() != v:
            raise ArithmeticError("invalid path witness")
        if v > self._score:
            self._score, self._best = v, x.copy()
        self._done = done

    def _open(self):
        # Round under the conditional expectation of independent random
        # remaining bits. Scale only proposals, score the original rows.
        i, j, w = self._raw
        active = i != j
        i, j = i[active], j[active]
        u = w[active]
        u = np.ldexp(u, -int(np.frexp(np.abs(u).max(initial=0.0))[1]))
        b = np.bincount(i, u, minlength=self._n) + np.bincount(j, u, minlength=self._n)
        b = b.astype(np.float64, copy=False)
        v = -2 * u
        x = np.empty(self._n, np.uint8)
        if _opening()(self._n, len(i), *_ptr(i, j, v, b), 1, x.ctypes.data):
            raise RuntimeError("cut opening failed")
        self._score = cut_score(w[active][x[i] != x[j]], 0.0)[0]
        self._best = x

    def step(self, seed=0):
        """Advance one batch. Runtime and preparation time are seconds."""
        start = perf_counter()
        with self._lock:
            seed = index(seed) % 2**32
            if self._paths is None and not self._turn:
                self._open()
            elif self._paths is None:
                if self._quick is None:
                    i, j, w = self._raw
                    self._quick = QuickCut((i, j), w, n=self._n, device=self._device)
                q = self._quick
                effort = (688, 2450, 10000)[min(self._turn - 1, 2)]
                q._search(
                    seed=seed,
                    replicas=q._replicas,
                    sweeps=max(16, 4 * int(effort / (4 * q._cost))),
                    crossover=self._turn > 1,
                    inherit=self._turn > 1 and q._stall % 3 != 2,
                )
                if q._total > self._score:
                    self._best = q._bits.numpy()
                    self._score = q._total
            elif not self.complete:
                self._path_step(seed)
            self._turn += 1
            return CutResult(
                torch.from_numpy(self._best.copy()),
                torch.tensor(self._score, dtype=torch.float64, device="cpu"),
                perf_counter() - start,
                self.preprocessing_time,
            )
