"""Experimental elite-domain search for signed zero-field Max-Cut."""

from copy import copy
from functools import cache
from operator import index
from time import perf_counter

import numpy as np
import torch

from ._cut_chains import Boundary, _paths
from .cut_latency import QuickCut
from ._sparse_score import cut_score
from .sparse_gpu_search import CutResult, _pointers

# Keep chosen separator spins immutable through an initial fraction of a
# sweep schedule. All replicas finish with fully unconstrained moves.
_PINNED = r"""
extern "C" __global__ void anneal(const int *ptr,const int *adj,const float *w,
    const int *order,float *x,int R,unsigned seed,int start,int count,int hubs,
    const int *clock,int local,int steps,float scale,float hot,int inherited,
    const int *rank,int fixed){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int tiles=R/32, small=(count-hubs)*R;
    int block=int(blockIdx.x)-(small+255)/256;
    bool split=block>=0;
    if (!split && k>=small)return;
    int a=order[start+(split?count-hubs+block/tiles:k/R)];
    int t=threadIdx.x;
    int r=split?(block%tiles)*32+t%32:k%R;
    int p=a*R+r;
    int step=*clock+local;
    float f=float(step)/steps;
    float lane=(r%8)/7.f;
    float initial=r<inherited ? hot*(0.38f+0.44f*lane) : hot*(0.72f+0.51f*lane);
    float temp=scale*(initial*(1.f-f)+0.035f*f);
    float u=(mix(p ^ mix(seed + (step+1)*0x9e3779b9u)) >> 8)*(1.f/16777216.f);
    float h=0;
    for(long long e=(long long)ptr[a]+(split?t/32:0);e<ptr[a+1];e+=split?8:1)
        h+=w[e]*x[adj[e]*R+r];
    if(split){
        __shared__ float part[256];
        part[t]=h;
        __syncthreads();
        if(t>=32)return;
        #pragma unroll
        for(int j=32;j<256;j+=32)h+=part[t+j];
    }
    if(f<0.6f && r<inherited && rank[a]<fixed)return;
    float gain=x[p]*h;
    if(gain>0 || (step<steps-4 && temp>0.f && u<(gain==0?0.5f:__expf(gain/temp))))x[p]=-x[p];
}
"""


@cache
def _pin(device):
    import cupy as cp

    from .sparse_gpu_search import _SOURCE

    return cp.RawModule(code=_SOURCE + _PINNED).get_function("anneal")


def _score(raw, bits):
    i, j, w = raw
    return cut_score(w[bits[i] != bits[j]], 0.)[0]


def _verify(raw, bits, value):
    exact = _score(raw, bits)
    if not np.isfinite([value, exact]).all() or abs(value - exact) > 1e-9 * max(
        1, abs(exact)
    ):
        raise ArithmeticError("raw cut mismatch")
    return exact


def _contract(raw, parents, release, rng=None):
    """Gauge each parent against the first, keeping only unanimous bonds."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    i, j, w = raw
    ref = parents[0]
    n = len(ref)
    key = np.packbits(parents ^ ref, axis=0)[0]
    lock = (key[i] == key[j]) & ~(release[i] | release[j]) & (w != 0)
    if rng is not None:
        # A random bipartition and one outgoing edge per leaf avoid
        # contracting the entire backbone into one high-degree component.
        center = rng.random(n) < rng.uniform(0.3, 0.7)
        lock &= center[i] != center[j]
        candidates = np.flatnonzero(lock)
        rng.shuffle(candidates)
        leaf = np.where(center[i], j, i)
        chosen = candidates[np.unique(leaf[candidates], return_index=True)[1]]
        lock[:] = False
        lock[chosen] = True
    g = csr_matrix((np.ones(lock.sum(), bool), (i[lock], j[lock])), shape=(n, n))
    count, label = connected_components(g, directed=False)
    a, b = label[i], label[j]
    cut = ref[i] != ref[j]
    offset = cut_score(w[cut], 0.)[0]
    weights = np.where(cut, -w, w)
    mask = a != b
    g = csr_matrix(
        (weights[mask], (np.minimum(a, b)[mask], np.maximum(a, b)[mask])),
        shape=(count, count),
    )
    g.eliminate_zeros()
    c = g.tocoo()
    return count, label, offset, (c.row, c.col, c.data)


def _batch(
    p,
    seed,
    steps,
    r,
    hot,
    parents=None,
    k=12,
    rank=None,
    fixed=0,
    cross=False,
    select=0,
):
    """GPU population anneal and FP64 ranking on unmerged edges."""
    import cupy as cp

    n = p._n
    seed = np.uint32(seed)
    with (
        torch.cuda.device(p._device),
        cp.cuda.Device(p._device),
        torch.cuda.stream(torch.cuda.Stream(device=p._device)),
        cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
    ):
        init, heat, advance, combine, evaluate = p._kernels[2:]
        if rank is not None:
            heat = _pin(p._device)
        x = torch.empty((n, r), device=p._device, dtype=torch.float32)
        tick = torch.zeros(1, device=p._device, dtype=torch.int32)
        init(
            ((n * r + 255) // 256,),
            (256,),
            (*_pointers(x), np.int32(n), np.int32(r), seed),
        )
        inherited = 0
        if parents is not None:
            inherited = len(parents)
            source = (
                torch.as_tensor(parents, device=p._device, dtype=torch.float32)
                .mul_(2)
                .sub_(1)
            )
            x[:, :inherited] = source.T
        base = (*_pointers(*p._data[:3], p._data[4], x), np.int32(r), seed)
        launches = [
            (
                ((int(num - hubs) * r + 255) // 256 + int(hubs) * ((r + 31) // 32),),
                base + (pos, num, hubs, *_pointers(tick)),
            )
            for pos, num, hubs in p._groups
        ]
        stream = cp.cuda.get_current_stream()
        stream.begin_capture()
        try:
            for t in range(4):
                tail = (
                    np.int32(t),
                    np.int32(steps),
                    p._scale,
                    np.float32(hot),
                    np.int32(inherited),
                )
                if rank is not None:
                    tail += (*_pointers(rank), np.int32(fixed))
                for grid, args in launches:
                    heat(grid, (256,), args + tail)
            advance((1,), (1,), _pointers(tick))
        finally:
            graph = stream.end_capture()
        if select:
            lanes = torch.arange(8, device=p._device)
            tiles = min(128, max(1, (p._m + 255) // 256))
            work = torch.empty((r, tiles), device=p._device, dtype=torch.float64)
        for t in range(4, steps + 1, 4):
            graph.launch(stream)
            if select and t % select == 0 and t < steps:
                evaluate(
                    (tiles, r),
                    (256,),
                    (
                        *_pointers(*p._edges, x),
                        np.int32(p._m),
                        np.int32(r),
                        *_pointers(work),
                    ),
                )
                # Rank only lanes running the same cooling curve. Duplicate
                # the better half with separate future acceptance streams.
                scores = work.sum(1).view(-1, 8)
                keep = scores.topk(r // 16, dim=0).indices
                selected = (keep * 8 + lanes).reshape(-1)
                x.copy_(x.index_select(1, selected.repeat(2)))

        def raw_values(spins):
            tiles = min(128, max(1, (p._m + 255) // 256))
            part = torch.empty((r, tiles), device=p._device, dtype=torch.float64)
            evaluate(
                (tiles, r),
                (256,),
                (
                    *_pointers(*p._edges, spins),
                    np.int32(p._m),
                    np.int32(r),
                    *_pointers(part),
                ),
            )
            return part.sum(1)

        scores = raw_values(x)
        if cross:
            tree = torch.empty_like(x, dtype=torch.int32)
            gain = torch.empty_like(x, dtype=torch.float64)
            dest = torch.empty_like(x)
            prev = x
            for stage in range((r - 1).bit_length()):
                args = (
                    *_pointers(*p._data[:3], prev, dest, tree, gain),
                    np.int32(n),
                    np.int32(r),
                    np.int32(1 << stage),
                )
                for phase in range(4):
                    combine(((n * r + 255) // 256,), (256,), args + (np.int32(phase),))
                # The proposed child uses normalized FP32 gains. Only
                # accept it after an independent unmerged FP64 comparison.
                proposed = raw_values(dest)
                prev = torch.where(proposed >= scores, dest, prev)
                scores = torch.maximum(scores, proposed)
            x = prev
        values, idx = scores.topk(k)
        bits = x.index_select(1, idx).T.contiguous().gt(0).byte().cpu().numpy()
        values = values.cpu().numpy()
    return bits, values


class ValleyCut:
    """Experimental, stateful zero-field signed Max-Cut search on CUDA.

    Construct with CPU endpoint and weight vectors. Active rows add, self
    loops are inert. Uses the QuickCut input limits. A step is one synchronous
    batch, returning a copy of the best CPU bits and the FP64 raw cut.
    No deadline guarantee. One caller per instance. Use a fresh object per
    trial. The optional modes are controls for the accompanying experiment.
    """

    def __init__(self, indices, weights, *, n, mode="valley", device="cuda", mask=None):
        if mode not in ("valley", "ablate", "thermal"):
            raise ValueError("unknown mode")
        self.q = QuickCut(indices, weights, n=n, device=device, mask=mask)
        self.mode = mode
        self.n = n = self.q._n
        self.raw = self.q._raw
        self.pool = []
        self.turn = self.stall = 0
        self.stats = {}
        self.boundary = None
        self.paths = (
            _paths(self.raw, n, weights=self.q._weights) if mode == "valley" else None
        )
        i, j, w = self.raw
        d = np.where(i != j, np.abs(w), 0.0)
        strength = np.bincount(i, d, minlength=n) + np.bincount(j, d, minlength=n)
        self.order = np.argsort(-strength)
        self.rank = torch.as_tensor(
            np.argsort(self.order).astype("i"), device=self.q._device
        )

    @property
    def complete(self):
        """True only when the path solver has covered every boundary code."""
        return self.boundary is not None and self.boundary.done == self.boundary.total

    def _insert(self, bits, value):
        if bits.shape != (self.n,) or not np.all((bits == 0) | (bits == 1)):
            raise ValueError("invalid solution")
        exact = _verify(self.raw, bits, value)
        if len(self.pool) >= 24 and exact <= self.pool[-1][0]:
            return
        for k, (s, x) in enumerate(self.pool):
            d = np.count_nonzero(x != bits)
            if min(d, self.n - d) < max(1, self.n // 100):
                if s >= exact:
                    return
                del self.pool[k]
                break
        self.pool.append((exact, bits.copy()))
        self.pool.sort(key=lambda pair: -pair[0])
        del self.pool[24:]

    def _seed(self, rng, r):
        parents = np.array([bits for _, bits in self.pool])
        picks = rng.integers(0, len(parents), r)
        picks[: r // 3] = 0
        return parents[picks]

    def _islands(self, rng, r):
        # Align complementary assignments using all bits. Swap the separator
        # of a donor into the recipient, then move one or several pivots.
        x = self._seed(rng, r)
        x ^= (np.count_nonzero(x != x[0], axis=1) > self.n // 2).astype("B")[:, None]
        h = min(self.n, max(2, int(2 * np.sqrt(self.n))))
        core = self.order[:h]
        rows = np.arange(r // 3, r)
        x[rows[:, None], core] = x[rng.permutation(rows)[:, None], core]
        for t in (1, 2, 4, 8):
            group = rows[rng.random(len(rows)) < 1 / t]
            pivots = (rng.random(len(group)) ** 2 * h).astype(int)
            x[group, core[pivots]] ^= 1
        return x, h

    def _stars(self, rng, seed):
        size = min(len(self.pool), int(rng.integers(4, 9)))
        picks = [0, *rng.choice(range(1, len(self.pool)), size - 1, replace=False)]
        parents = np.array([self.pool[k][1] for k in picks])
        n, label, offset, (a, b, w) = _contract(
            (*self.raw[:2], self.q._weights), parents, np.zeros(self.n, bool), rng
        )
        self.stats["domains"] = n
        if n < 2 or not len(w):
            return
        try:
            sub = QuickCut((a, b), w, n=n, device=f"cuda:{self.q._device}")
        except ValueError as exc:
            if "64 first-fit" in str(exc):
                return
            raise
        z = np.zeros((128, n), np.uint8)
        ys, scores = _batch(sub, seed, 768, 128, 0.39, z, k=12, select=48)
        lifted = parents[0] ^ ys[:, label]
        for x, score in zip(lifted, scores):
            self._insert(x, offset + score)
        # Give quotient winners an unconstrained refinement even if
        # they were slightly worse than the current full-size archive.
        return lifted[np.arange(128) % len(lifted)]

    def _advance(self, rng, seed):
        r = 128
        if not self.turn:
            self.stats["move"] = "initial"
            return _batch(self.q, seed, 64, r, 0.4, k=4)
        # Escalate only when the retained incumbent stops improving.
        # Interleave a fresh population, a pivot exchange and domain search.
        phase = self.stall % 9
        if phase == 7 and self.mode != "ablate":
            warm = self._stars(rng, seed ^ 0xB77B48)
            if warm is not None:
                self.stats["move"] = "stars"
                return _batch(
                    self.q,
                    seed,
                    384,
                    r,
                    0.30,
                    warm,
                    rank=self.rank,
                    cross=True,
                    select=32,
                )
        depth = 448 if self.turn == 1 else (2048 if self.turn < 8 else 4096)
        temp = 0.4 if phase % 3 != 2 else 0.49
        fixed = 0
        if self.turn == 1 or phase in (4, 8):
            parents = None
            temp = 0.32
            self.stats["move"] = "fresh"
        elif phase == 5 and self.mode != "ablate":
            parents, fixed = self._islands(rng, r)
            self.stats["move"] = "pivot"
        else:
            parents = self._seed(rng, r)
            self.stats["move"] = "inherit"
        select = 0 if self.mode == "ablate" else depth // 16
        return _batch(
            self.q,
            seed,
            depth,
            r,
            temp,
            parents,
            rank=self.rank,
            fixed=fixed,
            select=select,
            cross=True,
        )

    @torch.no_grad()
    def step(self, seed=0):
        """Advance using a fresh integer seed interpreted modulo 2**32."""
        # Stage the archive, counters and boundary cursor together. Existing
        # archive arrays and boundary tensors are only read during a step.
        trial = copy(self)
        trial.pool = self.pool.copy()
        trial.boundary = copy(self.boundary)
        result = trial._step(seed)
        self.pool, self.boundary = trial.pool, trial.boundary
        self.turn, self.stall, self.stats = trial.turn, trial.stall, trial.stats
        return result

    def _step(self, seed):
        start = perf_counter()
        seed = index(seed) % 2**32
        rng = np.random.default_rng(seed)
        self.stats = {}
        old = self.pool[0][0] if self.pool else -np.inf
        if self.paths is not None:
            if self.boundary is None:
                self.boundary = Boundary(self.paths, self.q._device, seed)
            if not self.complete:
                x, v = self.boundary.solve(rng, self.pool[0][1] if self.pool else None)
                self._insert(x, v)
                self.stats.update(
                    move="paths", covered=self.boundary.done, total=self.boundary.total
                )
        else:
            bits, values = self._advance(rng, seed)
            for x, v in zip(bits, values):
                self._insert(x, v)
        best, x = self.pool[0]
        self.stall = self.stall + 1 if best <= old else 0
        self.turn += 1
        return CutResult(
            torch.from_numpy(x.copy()),
            torch.tensor(best, dtype=torch.float64, device="cpu"),
            perf_counter() - start,
            0.0,
        )
