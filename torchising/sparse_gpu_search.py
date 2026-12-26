"""Experimental sparse signed cut search. No changes to solve_sparse.

Requires CUDA, SciPy and CuPy. Inputs are CPU arrays with zero-based endpoints.
"""

from dataclasses import dataclass
from functools import cache
from operator import index
from time import perf_counter

import numpy as np
import torch

from ._sparse_score import cut_proposals
from .verification import _check_integers


@dataclass(frozen=True)
class CutResult:
    best_solution: torch.Tensor
    best_energy: torch.Tensor
    runtime: float
    preprocessing_time: float


def _graph(indices, weights, n, mask):
    n = index(n)
    i, j = (np.asarray(t).copy() for t in indices)
    _check_integers(weights)
    w = np.asarray(weights)
    if w.dtype.kind == "f" and w.dtype.itemsize > 8:
        raise ValueError("expected at most binary64 weights")
    if not 0 < n < 2**31 or w.ndim != 1 or w.dtype.kind not in "iuf" or w.size >= 2**30:
        raise ValueError(
            "expected positive n and a real weight vector within index range"
        )
    for a in (i, j):
        if a.shape != w.shape or (
            a.size and (a.dtype.kind not in "iu" or a.max() >= n or a.min() < 0)
        ):
            raise ValueError("invalid endpoints")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype.kind != "b" or mask.shape != w.shape:
            raise ValueError("mask must be a boolean vector matching weights")
        i, j, w = i[mask], j[mask], w[mask]
    w = w.astype(np.float64)
    if not np.isfinite(np.abs(w).sum()):
        raise ValueError("expected finite active weights with finite absolute sum")
    return i.astype(np.int32), j.astype(np.int32), w


def _partition(ptr, adj):
    # First-fit coloring. Only earlier neighbors constrain the next color.
    ptr, adj = ptr.tolist(), adj.tolist()
    flags = [0] * (len(ptr) - 1)
    groups = []
    for a in range(len(flags)):
        used = 0
        for b in adj[ptr[a] : ptr[a + 1]]:
            used |= flags[b]
        flags[a] = (used + 1) & ~used
        c = flags[a].bit_length() - 1
        if c == len(groups):
            groups.append([])
        groups[c].append(a)
    return groups


_SOURCE = r"""
__device__ unsigned mix(unsigned x){
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Replica is the fastest varying index. A color has no internal edge,
// so each vertex reads only rows that remain immutable for this launch.
extern "C" __global__ void sweep(const int *ptr, const int *adj, const float *w,
    const int *order, float *x, float *y, int R, unsigned seed,
    int start, int count, int hubs, int phase, float parameter, unsigned step, int *clock, int sweeps, float scale){
    if (phase == 2){
        int t = step + *clock;
        float f = float(t) / sweeps;
        float temp = scale*(parameter*(1.f-f) + 0.035f*f);
        parameter = (t < sweeps-4 && temp > 0.f) ? 1.f/temp : 0.f;
        step = t+1;
    }
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    // Long rows get a block per 32 replicas. Remaining rows use one
    // lane per replica. Both paths update vertices of the same color.
    int tiles = (R+31)/32;
    int small = (count-hubs)*R;
    int block = int(blockIdx.x) - (small+255)/256;
    bool split = block >= 0;
    if (!split && k >= small) return;
    int a = order[start+(split ? count-hubs+block/tiles : k/R)];
    int r = split ? (block%tiles)*32 + threadIdx.x%32 : k%R;
    int p = a*R+r;
    float u = (mix(p ^ mix(seed + step*0x9e3779b9u)) >> 8)*(1.f/16777216.f);
    if (phase == 0){
        sincosf(6.2831853f*u, &y[p], &x[p]);
        return;
    }
    float hx = 0, hy = 0;
    int t = threadIdx.x;
    if (r<R){
        for (long long e=(long long)ptr[a]+(split?t/32:0); e<ptr[a+1]; e+=split?8:1){
            int q = adj[e]*R+r;
            hx -= w[e]*x[q];
            if (phase == 1) hy -= w[e]*y[q];
        }
    }
    if (split){
        __shared__ float ax[256], ay[256];
        ax[t]=hx; ay[t]=hy;
        __syncthreads();
        if (t>=32 || r>=R) return;
        #pragma unroll
        for (int j=32; j<256; j+=32){
            hx += ax[t+j];
            if (phase == 1) hy += ay[t+j];
        }
    }
    if (phase == 1){
        hy *= parameter;
        float norm = hx*hx+hy*hy;
        if (norm > 1e-30f){
            float f = rsqrtf(norm);
            x[p] = hx*f; y[p] = hy*f;
        }
    } else {
        float gain = -x[p]*hx;
        if (gain > 0 || (parameter > 0 && u < __expf(gain*parameter)))
            x[p] = -x[p];
    }
}

extern "C" __global__ void advance(int *clock){
    *clock += 8;
}

// Pair r with (r XOR stride) and contract each connected component of their
// disagreement. All links decrease, and only roots can be hooked.
__device__ int root(int *parent, int a){
    int b;
    while ((b = atomicAdd(parent+a,0)) != a) a = b;
    return a;
}
extern "C" __global__ void combine(const int *ptr, const int *adj, const float *w,
    const float *x, float *output, int *parent, double *gain, int n, int R, int stride, int phase){
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n*R) return;
    int a = k/R, r = k%R, p = k;
    if (!phase){
        int partner = r^stride;
        // Compare against the partner and its global complement to
        // generate two different children per pair without a sign bias.
        float sign = (r&stride) ? -1.f : 1.f;
        parent[k] = partner>=R || x[p] == sign*x[a*R+partner] ? -1 : k;
        output[p] = x[p];
        gain[k] = 0;
        return;
    }
    if (phase == 1){
        if (atomicAdd(parent+k,0)<0) return;
        for (int e=ptr[a]; e<ptr[a+1]; ++e){
            int q = adj[e]*R+r;
            if (q >= k || atomicAdd(parent+q,0)<0) continue;
            while (true){
                int u = root(parent,k), v = root(parent,q);
                if (u==v) break;
                int hi = max(u,v);
                if (atomicCAS(parent+hi,hi,min(u,v))==hi) break;
            }
        }
        return;
    }
    if (parent[k]<0) return;
    int u = k;
    while (parent[u] != u) u = parent[u];
    if (phase == 2){
        // Only boundary edges change. Each has exactly one disagreeing end.
        double total = 0;
        for (int e=ptr[a]; e<ptr[a+1]; ++e)
            if (parent[adj[e]*R+r]<0)
                total += w[e]*x[p]*x[adj[e]*R+r];
        if (total) atomicAdd(gain+u,total);
    } else if (gain[u] > 0) output[p] = -x[p];
}

// Score on the original unmerged FP64 edges. One block per candidate and tile.
extern "C" __global__ void evaluate(const int *i,const int *j,const double *w,
    const float *x, int m, int R, double *partial){
    __shared__ double sums[256];
    int t = threadIdx.x, r = blockIdx.y;
    double s = 0;
    for (int e=blockIdx.x*256+t; e<m; e+=gridDim.x*256)
        if(x[i[e]*R+r] != x[j[e]*R+r]) s += w[e];
    sums[t] = s;
    __syncthreads();
    for (int d=128; d; d>>=1){
        if (t<d) sums[t] += sums[t+d];
        __syncthreads();
    }
    if (!t) partial[r*gridDim.x+blockIdx.x] = sums[0];
}
"""


@cache
def _kernels(device):
    import cupy as cp

    module = cp.RawModule(code=_SOURCE)
    return (
        module.get_function("sweep"),
        module.get_function("evaluate"),
        module.get_function("combine"),
        module.get_function("advance"),
    )


def _pointers(*tensors):
    return tuple(np.uint64(t.data_ptr()) for t in tensors)


class PreparedCut:
    """Prepare raw CPU edges for repeated runs on one CUDA device.

    Parallel edges (including reversed edges) add, loops never contribute,
    and only rows with mask=True participate. Endpoints must always be valid.
    Search uses scaled FP32. Ranking and final CPU check use the raw FP64 weights.
    """

    def __init__(self, indices, weights, *, n, mask=None, device="cuda"):
        start = perf_counter()
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("expected a CUDA device")
        self.n = index(n)
        self._raw = i, j, w = _graph(indices, weights, n, mask)
        w = cut_proposals(i, j, w)
        import cupy as cp
        from scipy.sparse import csr_matrix

        self.device = (
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        # Normalize before summing to keep the FP32 field in range.
        v = np.where(i == j, 0.0, w)
        v = np.ldexp(v, -int(np.frexp(np.abs(v).max(initial=0))[1]))
        graph = csr_matrix((np.r_[v, v], (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        graph.eliminate_zeros()
        groups = _partition(graph.indptr, graph.indices)
        self.scale = np.sqrt(np.sum(graph.data**2) / n)
        self.groups = []
        pos = 0
        degrees = np.diff(graph.indptr)
        for k, group in enumerate(groups):
            vertices = np.asarray(group, dtype=np.int32)
            long = degrees[vertices] > 32
            groups[k] = np.r_[vertices[~long], vertices[long]]
            self.groups.append(
                (np.int32(pos), np.int32(len(group)), np.int32(long.sum()))
            )
            pos += len(group)
        order = np.concatenate(groups).astype(np.int32)
        with torch.cuda.device(self.device), cp.cuda.Device(self.device):
            if torch.cuda.get_device_capability(self.device)[0] < 6:
                raise RuntimeError("requires CUDA compute capability 6.0 or newer")
            self.kernels = _kernels(self.device)
            self._data = tuple(
                torch.as_tensor(a, device=self.device)
                for a in (
                    graph.indptr.astype(np.int32),
                    graph.indices.astype(np.int32),
                    graph.data.astype(np.float32),
                    order,
                    i,
                    j,
                    w,
                )
            )
            torch.cuda.synchronize(self.device)
        self.preprocessing_time = perf_counter() - start

    @torch.no_grad()
    def solve(
        self,
        *,
        seed=0,
        replicas=64,
        relax=0,
        sweeps=640,
        hot=0.4,
        crossover=True,
        maximize=True,
        offset=0.0,
    ):
        """Return a synchronized CPU binary vector and its signed cut plus offset.

        Use up to 32767 replicas and a 32-bit seed. Optional 2D coordinate
        descent (relax) precedes colored Metropolis sweeps followed by a
        component crossover tournament. hot scales the initial temperature
        relative to RMS local field. The final four sweeps quench.
        """
        start = perf_counter()
        import cupy as cp

        R, relax, sweeps, seed = map(index, (replicas, relax, sweeps, seed))
        _check_integers(offset)
        offset = float(offset)
        if (
            R < 1
            or R >= 32768
            or self.n * 2 * R >= 2**31
            or min(relax, sweeps) < 0
            or relax + sweeps >= 2**31
            or not np.isfinite(offset)
            or not 0 < hot <= 100
        ):
            raise ValueError("invalid replica, iteration count or offset")
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device),
            torch.cuda.stream(torch.cuda.Stream(device=self.device)),
            cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
        ):
            x = torch.empty((self.n, R), device=self.device, dtype=torch.float32)
            y = torch.empty_like(x)
            sweep, evaluate, combine, advance = self.kernels
            clock = torch.zeros(1, device=self.device, dtype=torch.int32)
            schedule = (*_pointers(clock), np.int32(sweeps), np.float32(self.scale))
            ptr, adj, weights, order = self._data[:4]
            cw = weights if maximize else -weights
            args = (
                *_pointers(ptr, adj, cw, order, x, y),
                np.int32(R),
                np.uint32(seed % 2**32),
            )
            launch = [
                (
                    (
                        (int(size - hubs) * R + 255) // 256
                        + int(hubs) * ((R + 31) // 32),
                    ),
                    args + (pos, size, hubs),
                )
                for pos, size, hubs in self.groups
            ]
            sweep(
                ((x.numel() + 255) // 256,),
                (256,),
                args
                + (
                    np.int32(0),
                    np.int32(self.n),
                    np.int32(0),
                    np.int32(0),
                    np.float32(0),
                    np.uint32(0),
                )
                + schedule,
            )
            for t in range(relax):
                params = (
                    np.int32(1),
                    np.float32(min(1.0, 2.0 * (1.0 - t / relax))),
                    np.uint32(t + 1),
                )
                for grid, a in launch:
                    sweep(grid, (256,), a + params + schedule)
            x.ge_(0).mul_(2).sub_(1)

            def anneal(t):
                params = (np.int32(2), np.float32(hot), np.uint32(t))
                for grid, a in launch:
                    sweep(grid, (256,), a + params + schedule)

            # Replay eight sweeps at a time to amortize Python and launch overhead.
            batches = sweeps // 8 if sweeps >= 64 else 0
            if batches:
                stream = cp.cuda.get_current_stream()
                stream.begin_capture()
                try:
                    for t in range(8):
                        anneal(t)
                    advance((1,), (1,), _pointers(clock))
                finally:
                    graph = stream.end_capture()
                for _ in range(batches):
                    graph.launch(stream)
            for t in range(sweeps - 8 * batches):
                anneal(t)
            if crossover and R > 1:
                # Preserve the original population for raw FP64 ranking even if
                # field rounding misorders near-ties in the tournament.
                parent = torch.empty_like(x, dtype=torch.int32)
                gains = torch.empty_like(x, dtype=torch.float64)
                previous = x
                buffers = (torch.empty_like(x), y)
                for stage in range((R - 1).bit_length()):
                    merged = buffers[stage % 2]
                    stride = 1 << stage
                    base = (
                        *_pointers(
                            *self._data[:2], cw, previous, merged, parent, gains
                        ),
                        np.int32(self.n),
                        np.int32(R),
                    )
                    for phase in range(4):
                        combine(
                            ((self.n * R + 255) // 256,),
                            (256,),
                            base + (np.int32(stride), np.int32(phase)),
                        )
                    previous = merged
                x = torch.cat((x, previous), dim=1)
                R *= 2
            i, j, w = self._raw
            tiles = min(256, max(1, (len(w) + 255) // 256))
            scores = torch.empty((R, tiles), device=self.device, dtype=torch.float64)
            evaluate(
                (tiles, R),
                (256,),
                (
                    *_pointers(*self._data[4:], x),
                    np.int32(len(w)),
                    np.int32(R),
                    *_pointers(scores),
                ),
            )
            scores = scores.sum(1)
            best = (scores.argmax() if maximize else scores.argmin()).item()
            bits = (x[:, best] > 0).byte().cpu()
            torch.cuda.synchronize(self.device)
        b = bits.numpy()
        from ._sparse_score import cut_score

        value, total = cut_score(w[b[i] != b[j]], offset)
        proposed = scores[best].item()
        if (
            not np.isfinite(total)
            or not np.isfinite(proposed)
            or abs(value - proposed) > 1e-9 * max(1, abs(value))
        ):
            raise ArithmeticError("cut verification failed")
        return CutResult(
            bits,
            torch.tensor(total, dtype=torch.float64, device="cpu"),
            perf_counter() - start,
            0.0,
        )


def solve_maxcut(indices, weights, *, n, mask=None, device="cuda", **options):
    """Prepare and solve once. See PreparedCut.solve for search parameters."""
    start = perf_counter()
    cut = PreparedCut(indices, weights, n=n, mask=mask, device=device)
    result = cut.solve(**options)
    return CutResult(
        result.best_solution,
        result.best_energy,
        perf_counter() - start,
        cut.preprocessing_time,
    )
