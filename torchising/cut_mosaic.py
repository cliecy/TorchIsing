"""Stagnation-triggered independent population restarts."""

from operator import index
from threading import Lock
from time import perf_counter

from .cut_islands import IslandCut
from .sparse_gpu_search import CutResult


class MosaicCut:
    """Alternate depth and width on a shared prepared graph.

    A run starts from fresh random replicas. After seven consecutive
    batches without a strict local improvement, discard the entire live
    archive and switch policy. Keep the historical best outside the live
    population so that a restart can explore a lower-scoring basin.
    """

    def __init__(self, indices, weights, *, n, device="cuda"):
        self._live = IslandCut(indices, weights, n=n, device=device, mode="swell")
        self._best = None
        self._stall = 0
        self.last_move = None
        self._lock = Lock()
        self.preprocessing_time = self._live.preprocessing_time

    def step(self, seed=0):
        """Return the best verified CPU cut through this synchronous batch."""
        start = perf_counter()
        with self._lock:
            seed = index(seed) % 2**32
            p = self._live
            if self._stall >= 7:
                p._mode = "wide" if p._mode == "swell" else "swell"
                p._turn = self._stall = 0
                p._pool = []
            old = p._pool[0][0] if p._pool else None
            result = p.step(seed)
            self.last_move = p._mode
            score = result.best_energy.item()
            self._stall = 0 if old is None or score > old else self._stall + 1
            if self._best is None or score > self._best.best_energy.item():
                self._best = result
            return CutResult(
                self._best.best_solution.clone(),
                self._best.best_energy.clone(),
                perf_counter() - start,
                self.preprocessing_time,
            )
