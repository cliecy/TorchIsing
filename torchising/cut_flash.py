"""Optional signed Max-Cut with a randomized CPU opening."""

import ctypes as C
from functools import cache
from operator import index
from time import perf_counter

import numpy as np
import torch

from ._sparse_score import cut_score
from .cut_latency import QuickCut
from .cut_sprint import SprintCut, _ptr
from .sparse_gpu_search import CutResult


@cache
def _kernel():
    from . import _flash

    fn = C.CDLL(_flash.__file__).flash_open
    fn.argtypes = [
        C.c_int,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_uint,
        C.c_int,
        C.c_void_p,
    ]
    fn.restype = C.c_int
    return fn


class FlashCut(SprintCut):
    """Open on one CPU thread before staged CUDA search on general graphs.

    As in SprintCut, only path enumeration supports device="cpu".
    The first step needs no GPU for CPU inputs. See docs/cut_flash.md.
    """

    _rounds = 144

    def _open(self):
        try:
            super()._open()
        except ImportError as exc:
            raise RuntimeError("FlashCut fallback requires the _opening extension") from exc

    def _start(self, seed):
        i, j, w = self._raw
        if (
            len(w) > 1000000
            or np.abs(w).sum() >= 2**29
            or not np.equal(w, np.trunc(w)).all()
        ):
            self._open()
            return
        try:
            fn = _kernel()
        except ImportError:
            self._open()
            return
        x = np.empty(self._n, np.uint8)
        if fn(self._n, len(w), *_ptr(i, j, w), seed, self._rounds, x.ctypes.data):
            raise RuntimeError("CPU cut opening failed")
        self._score = cut_score(w[x[i] != x[j]], 0.0)[0]
        self._best = x

    def _advance(self, seed):
        if self._quick is None:
            i, j, w = self._raw
            q = QuickCut((i, j), w, n=self._n, device=self._device)
            # Reheat three quarters of the lanes from the CPU incumbent.
            spins = self._best.astype(np.float32) * 2 - 1
            q._pool = torch.as_tensor(spins[:, None], device=q._device)
            self._quick = q
        q = self._quick
        effort = (500, 1330, 2760, 10400)[min(self._turn - 1, 3)]
        q._search(
            seed=seed,
            replicas=q._replicas,
            sweeps=max(16, 4 * int(effort / (4 * q._cost))),
            crossover=self._turn > 1,
            inherit=q._stall % 3 != 2,
            hot=0.56 if self._turn == 1 else 0.40,
        )
        if q._total > self._score:
            self._score, self._best = q._total, q._bits.numpy()

    def step(self, seed=0):
        start = perf_counter()
        if self._paths is not None:
            return super().step(seed)
        with self._lock:
            seed = index(seed) % 2**32
            if self._turn:
                self._advance(seed)
            else:
                self._start(seed)
            self._turn += 1
            return CutResult(
                torch.from_numpy(self._best.copy()),
                torch.tensor(self._score, dtype=torch.float64, device="cpu"),
                perf_counter() - start,
                self.preprocessing_time,
            )
