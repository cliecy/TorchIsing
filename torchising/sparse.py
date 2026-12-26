"""Sparse CPU search on unique, single-count binary interactions."""

from ctypes import CDLL, c_int, c_uint64, c_void_p
from functools import cache
from time import perf_counter
from operator import index
import numpy as np
import torch
from . import Result


# Must match Edge in sparse.c.
EDGE = np.dtype([("to", np.int32), ("weight", np.float64)], align=True)
MODES = ("single", "pairs", "shuffle", "hybrid")


@cache
def kernel():
    try:
        from . import _native
    except ImportError as exc:
        raise RuntimeError(
            "Reinstall with a C compiler for sparse CPU support"
        ) from exc
    lib = CDLL(_native.__file__)
    lib.sparse_csr.argtypes = [c_int] * 3 + [c_void_p] * 5
    lib.sparse_csr.restype = None
    lib.sparse_sa.argtypes = [c_int] * 6 + [c_uint64] + [c_void_p] * 9
    lib.sparse_sa.restype = c_int
    return lib


def pointers(*arrays):
    return [a.ctypes.data for a in arrays]


class SparseModel:
    """A validated sparse objective that many ``solve`` calls can share.

    Takes the same objective as ``solve_sparse``. The inputs are checked and
    copied here, so changing them later has no effect. The first ``solve`` on the
    CPU builds the adjacency lists, and the first ``colored`` solve on each device
    colors the graph and copies it there. Later calls reuse both.

    For equal options and seed, results match ``solve_sparse`` exactly.
    """

    def __init__(self, indices, values, *, linear, maximize=False, offset=0.0):
        b = np.array(linear, dtype=np.float64, order="C")
        v = np.array(values, dtype=np.float64, order="C")
        if (
            b.ndim != 1
            or not b.size
            or v.ndim != 1
            or not np.isfinite(b).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("expected finite linear and interaction vectors")
        n, m = len(b), len(v)
        if n >= 2**31 or m >= 2**30:
            raise ValueError("index range exceeded")
        ii, jj = indices

        def endpoint(raw):
            a = np.asarray(raw)
            if a.shape != (m,) or (
                m and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n)
            ):
                raise ValueError("invalid edge indices")
            return np.array(a, dtype=np.int32, order="C")

        i, j = endpoint(ii), endpoint(jj)
        if np.any(i == j):
            raise ValueError("put diagonal terms in linear")
        keys = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j)
        if len(np.unique(keys)) != m:
            raise ValueError(
                "repeated undirected edges: sum the values of (i,j) and (j,i)"
            )
        self.maximize = bool(maximize)
        self.offset = float(offset)
        self._edges = i, j, v
        self._linear = b
        self._csr = None
        self._colored = {}

    def solve(self, *, num_replicas=8, sweeps=None, seed=0, mode=None, device="cpu"):
        """Search once. Options and defaults are those of ``solve_sparse``.

        ``runtime`` covers this call only, not the construction of the model.
        """
        return self._solve(perf_counter(), num_replicas, sweeps, seed, mode, device)

    def _solve(self, start, num_replicas, sweeps, seed, mode, device):
        dev = torch.device(device)
        if mode is None:
            mode = "hybrid" if dev.type == "cpu" else "colored"
        if sweeps is None:
            sweeps = 160 if mode == "hybrid" else 80
        if dev.type not in ("cpu", "mps", "cuda") or (
            mode != "colored" and dev.type != "cpu"
        ):
            raise ValueError("Only colored mode supports CUDA and MPS")
        r, t, seed = map(index, (num_replicas, sweeps, seed))
        if min(r, t) < 1 or max(r, t) >= 2**31 or mode not in (*MODES, "colored"):
            raise ValueError(
                "expected positive replicas and sweeps and mode single, pairs, shuffle, hybrid or colored"
            )
        i, j, v = self._edges
        b = self._linear
        n, m = len(b), len(v)
        maximize = self.maximize
        if mode == "colored":
            from .colored import colored, prepare

            graph = self._colored.get(dev)
            if graph is None:
                graph = self._colored[dev] = prepare(i, j, v, b, dev)
            return colored(graph, r, t, seed, maximize, self.offset, start, dev)
        lib = kernel()
        sign = 1 if maximize else -1
        if self._csr is None:
            ptr, adj = np.zeros(n + 1, np.int32), np.empty(2 * m, EDGE)
            lib.sparse_csr(n, m, sign, *pointers(i, j, v, ptr, adj))
            self._csr = ptr, adj
        x = np.empty((r, n), dtype=np.uint8)
        e = np.empty(r, dtype=np.float64)
        stats = np.zeros(4, dtype=np.int64)
        prep = perf_counter() - start
        if lib.sparse_sa(
            n,
            m,
            r,
            t,
            sign,
            MODES.index(mode),
            seed,
            *pointers(i, j, v, b, *self._csr, x, e, stats),
        ):
            raise MemoryError("could not allocate sparse workspace")
        order = np.argsort(-e if maximize else e)
        sol = torch.from_numpy(x[order])
        scores = torch.from_numpy(e[order] + self.offset)
        trials = (min(t, 4) - 1) * m * r if mode != "single" else 0
        if stats[2]:
            trials = 0
        return Result(
            sol[0],
            scores[0],
            sol,
            scores,
            perf_counter() - start,
            prep,
            int(stats[0] + stats[1] + stats[3]),
            0 if stats[2] else int(r * n * t + trials + n * stats[3]),
            seed,
            dict(
                device="cpu",
                backend="sparse",
                mode=mode,
                parity_certificate=bool(stats[2]),
                tabu_moves=int(stats[3]),
                pair_trials=trials,
                pair_moves=int(stats[1]),
                maximize=maximize,
            ),
        )


def solve_sparse(
    indices,
    values,
    *,
    linear,
    maximize=False,
    offset=0.0,
    num_replicas=8,
    sweeps=None,
    seed=0,
    mode=None,
    device="cpu",
):
    """Minimize or maximize linear @ x + sum(values[p] * x[i[p]] * x[j[p]]) + offset.

    Every undirected edge must appear once, so (i, j) and (j, i) may not both be
    present. All modes raise ValueError for repeated edges. Sum repeated values
    first, as shown in docs/algorithms.md. Put diagonal terms in ``linear``.

    ``best_energy`` is proven optimal only when
    ``solver_metadata["parity_certificate"]`` is True. ``colored`` anneals and
    scores in FP32. The other modes use FP64.

    To solve one objective repeatedly, build a ``SparseModel`` once instead.
    """
    start = perf_counter()
    model = SparseModel(
        indices, values, linear=linear, maximize=maximize, offset=offset
    )
    return model._solve(start, num_replicas, sweeps, seed, mode, device)
