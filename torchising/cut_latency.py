"""Opt-in CUDA kernels for short, repeated signed Max-Cut searches."""

from functools import cache
from operator import index
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from .sparse_gpu_search import _SOURCE, CutResult, _graph, _pointers
from ._sparse_score import cut_proposals, cut_score
from .verification import _check_integers

_CODE = r"""
// One active edge produces two arcs. No sort or deduplication is needed.
extern "C" __global__ void csr(const int *i,const int *j,const float *w,
    int m,int *cursor,int *adj,float *weight){
    int e = blockIdx.x*blockDim.x+threadIdx.x;
    if (e>=m || i[e]==j[e]) return;
    int a=atomicAdd(cursor+i[e],1), b=atomicAdd(cursor+j[e],1);
    adj[a]=j[e]; adj[b]=i[e]; weight[a]=weight[b]=w[e];
}

// Compute first-fit colors in parallel batches. A color depends only on
// earlier vertices. Iterations converge by induction along this order.
extern "C" __global__ void color(int n, const int *ptr,const int *adj,
    int *offset, int *order){
    extern __shared__ unsigned char colors[];
    __shared__ int bins[130], cursor[130];
    int t=threadIdx.x;
    if (t<130) bins[t]=0;
    for(int v=t; v<n; v+=blockDim.x) colors[v]=0;
    __syncthreads();
    for(int start=0;start<n;start+=blockDim.x){
        int v=start+t;
        while(true){
            int c=0;
            if(v<n){
                unsigned long long seen=0;
                for(int p=ptr[v];p<ptr[v+1];++p){
                    int u=adj[p];
                    if(u<v) seen |= 1ull<<(colors[u]&63);
                }
                c=__ffsll(~seen)-1;
                if(c<0)c=64;
            }
            bool change=v<n && c!=colors[v];
            __syncthreads();
            if(change) colors[v]=c;
            if(!__syncthreads_or(change)) break;
        }
        if(v<n) atomicAdd(&bins[2*colors[v]+(ptr[v+1]-ptr[v]>32)],1);
    }
    __syncthreads();
    if(t==0){
        int sum=0;
        for(int c=0;c<130;++c){
            cursor[c]=offset[c]=sum;
            sum+=bins[c];
        }
    }
    __syncthreads();
    for(int v=t;v<n;v+=blockDim.x)
        order[atomicAdd(&cursor[2*colors[v]+(ptr[v+1]-ptr[v]>32)],1)]=v;
}

extern "C" __global__ void advance4(int *clock){ *clock+=4; }

extern "C" __global__ void init(float *x, int n, int R, unsigned seed){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n*R)x[k]=(mix(k^mix(seed))&1)?1.f:-1.f;
}

extern "C" __global__ void heat(const int *ptr,const int *adj,const float *w,
    const int *order,float *x,int R,unsigned seed,int start,int count,int hubs,
    const int *clock,int local,int steps,float scale,float hot,int inherited){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int tiles=(R+31)/32, small=(count-hubs)*R;
    int block=int(blockIdx.x)-(small+255)/256;
    bool split=block>=0;
    if (!split && k>=small)return;
    int a=order[start+(split?count-hubs+block/tiles:k/R)];
    int t=threadIdx.x;
    int r=split?(block%tiles)*32+t%32:k%R;
    int p=a*R+r;
    int step=*clock+local;
    float f=float(step)/steps;
    // Offset the cooling curves across lanes for heterogeneous couplings.
    float lane=(r%8)/7.f;
    float initial=r<inherited ? hot*(0.38f+0.44f*lane) : hot*(0.72f+0.51f*lane);
    float temp=scale*(initial*(1.f-f)+0.035f*f);
    float u=(mix(p ^ mix(seed + (step+1)*0x9e3779b9u)) >> 8)*(1.f/16777216.f);
    float h=0;
    if(r<R){
        for(long long e=(long long)ptr[a]+(split?t/32:0);e<ptr[a+1];e+=split?8:1)
            h+=w[e]*x[adj[e]*R+r];
    }
    if(split){
        __shared__ float part[256];
        part[t]=h;
        __syncthreads();
        if(t>=32||r>=R)return;
        #pragma unroll
        for(int j=32;j<256;j+=32)h+=part[t+j];
    }
    float gain=x[p]*h;
    if(gain>0 || (step<steps-4 && temp>0.f && u<__expf(gain/temp)))x[p]=-x[p];
}
"""


@cache
def _kernels(device):
    import cupy as cp

    module = cp.RawModule(code=_SOURCE + _CODE)
    return tuple(
        module.get_function(name)
        for name in ("csr", "color", "init", "heat", "advance4", "combine", "evaluate")
    )


class QuickCut:
    """Stateful short-to-long CUDA Max-Cut search, with a verified CPU incumbent.

    Pass raw CPU edge vectors and vertex count. Repetitions add, loops have
    no effect, and only edges selected by an optional bool mask are active.
    Weights may be signed. Search uses FP32, ranking uses original FP64 rows.
    Limited to 32768 vertices and 64 first-fit colors. Requires CuPy and
    NVIDIA compute capability >= 6. Create a fresh instance for each trial.
    """

    def __init__(self, indices, weights, *, n, mask=None, device="cuda", offset=0.0):
        start = perf_counter()
        self._n = n = index(n)
        dev = torch.device(device)
        if dev.type != "cuda" or not 0 < n <= 32768:
            raise ValueError("expected CUDA and 1..32768 vertices")
        _check_integers(offset)
        self._offset = float(offset)
        if not np.isfinite(self._offset):
            raise ValueError("expected finite offset")
        self._raw = i, j, w = _graph(indices, weights, n, mask)
        self._weights = w = cut_proposals(i, j, w)
        import cupy as cp

        self._device = (
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        m = self._m = len(w)
        v = np.where(i == j, 0.0, w)
        v = np.ldexp(v, -int(np.frexp(np.abs(v).max(initial=0))[1]))
        self._scale = np.float32(np.sqrt(2 * (v @ v) / n))
        with (
            torch.cuda.device(self._device),
            cp.cuda.Device(self._device),
            cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
        ):
            if torch.cuda.get_device_capability(self._device)[0] < 6:
                raise RuntimeError("requires CUDA compute capability 6 or newer")
            self._kernels = _kernels(self._device)
            csr, color = self._kernels[:2]

            def alloc(size, dtype=torch.int32):
                return torch.empty(size, device=self._device, dtype=dtype)

            def put(a):
                return torch.as_tensor(a, device=self._device)

            self._edges = put(i), put(j), put(w)
            degree = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
            if np.any(i == j):
                degree -= 2 * np.bincount(i[i == j], minlength=n)
            ptr = put(np.r_[np.int32(0), np.cumsum(degree, dtype=np.int32)])
            cursor = ptr.clone()
            adj, weight = alloc(2 * m), alloc(2 * m, torch.float32)
            val = put(v.astype(np.float32))
            if m:
                csr(
                    ((m + 255) // 256,),
                    (256,),
                    (
                        *_pointers(*self._edges[:2], val),
                        np.int32(m),
                        *_pointers(cursor, adj, weight),
                    ),
                )
            offsets, order = alloc(130), alloc(n)
            color(
                (1,),
                (512,),
                (np.int32(n), *_pointers(ptr, adj, offsets, order)),
                shared_mem=n,
            )
            self._data = ptr, adj, weight, offsets, order
            limits = offsets.cpu().numpy()
            if limits[128] != n:
                raise ValueError("requires at most 64 first-fit colors")
            self._colors = int(np.searchsorted(limits[::2], n))
            self._groups = [
                (limits[k], limits[k + 2] - limits[k], limits[k + 2] - limits[k + 1])
                for k in range(0, 2 * self._colors, 2)
            ]

        self._pool = None
        self._score = -np.inf
        self._lock = Lock()
        self._turn = 0
        self._stall = 0
        # Color launches dominate at small sizes. More edges shift cost to
        # memory traffic. These are workload estimates, not deadline promises.
        self._cost = max(self._colors, 5, m / 6000)
        self._replicas = 128 if n <= 8192 and m <= 40000 else 64
        self.preprocessing_time = perf_counter() - start

    def step(self, seed=0):
        """Advance one complete batch and return the best cut so far.

        The first call prioritizes latency. Later calls spend progressively
        more sweeps on reannealing and component fusion. Times in seconds
        exclude construction. Seed is reduced modulo 2**32.
        """
        start = perf_counter()
        with self._lock:
            effort = (688 if self._cost <= 12 else 416, 4784, 15040)[min(self._turn, 2)]
            steps = max(16, 4 * int(effort / (4 * self._cost)))
            first = self._turn == 0
            # After two unsuccessful reheats, refresh the population.
            warm = not first and self._stall % 3 != 2
            self._search(
                seed=seed,
                replicas=self._replicas,
                sweeps=steps,
                crossover=not first,
                inherit=warm,
            )
            self._turn += 1
            return CutResult(
                self._bits.clone(),
                torch.tensor(self._total, dtype=torch.float64, device="cpu"),
                perf_counter() - start,
                0.0,
            )

    @torch.no_grad()
    def _search(
        self,
        *,
        seed=0,
        replicas=64,
        sweeps=128,
        crossover=False,
        hot=0.4,
        inherit=False,
    ):
        import cupy as cp

        R = index(replicas)
        seed = np.uint32(index(seed) % 2**32)
        steps = index(sweeps)
        if not 1 <= R <= 1024 or not 1 <= steps < 2**30 or not 0 < hot <= 1:
            raise ValueError("invalid search options")
        with (
            torch.cuda.device(self._device),
            cp.cuda.Device(self._device),
            torch.cuda.stream(torch.cuda.Stream(device=self._device)),
            cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
        ):
            init, heat, advance, combine, evaluate = self._kernels[2:]
            x = torch.empty((self._n, R), device=self._device, dtype=torch.float32)
            tick = torch.zeros(1, device=self._device, dtype=torch.int32)
            init(
                ((x.numel() + 255) // 256,),
                (256,),
                (*_pointers(x), np.int32(self._n), np.int32(R), seed),
            )
            inherited = 0
            if inherit and self._pool is not None:
                inherited = R * 3 // 4
                x[:, :inherited] = self._pool
            base = (*_pointers(*self._data[:3], self._data[4], x), np.int32(R), seed)
            launches = [
                (
                    (
                        (int(count - hubs) * R + 255) // 256
                        + int(hubs) * ((R + 31) // 32),
                    ),
                    base + (pos, count, hubs, *_pointers(tick)),
                )
                for pos, count, hubs in self._groups
            ]

            def sweep(t):
                tail = (
                    np.int32(t),
                    np.int32(steps),
                    self._scale,
                    np.float32(hot),
                    np.int32(inherited),
                )
                for grid, args in launches:
                    heat(grid, (256,), args + tail)

            batches = steps // 4 if steps >= 16 else 0
            if batches:
                stream = cp.cuda.get_current_stream()
                stream.begin_capture()
                try:
                    for t in range(4):
                        sweep(t)
                    advance((1,), (1,), _pointers(tick))
                finally:
                    graph = stream.end_capture()
                for _ in range(batches):
                    graph.launch(stream)
            for t in range(steps - batches * 4):
                sweep(t)
            if crossover:
                parents = torch.empty_like(x, dtype=torch.int32)
                gain = torch.empty_like(x, dtype=torch.float64)
                buffers = torch.empty_like(x), torch.empty_like(x)
                previous = x
                for stage in range((R - 1).bit_length()):
                    dest = buffers[stage % 2]
                    args = (
                        *_pointers(*self._data[:3], previous, dest, parents, gain),
                        np.int32(self._n),
                        np.int32(R),
                        np.int32(1 << stage),
                    )
                    for phase in range(4):
                        combine(
                            ((self._n * R + 255) // 256,),
                            (256,),
                            args + (np.int32(phase),),
                        )
                    previous = dest
                x = torch.cat([x, previous], 1)
                R *= 2
            tiles = min(128, max(1, (self._m + 255) // 256))
            scores = torch.empty((R, tiles), device=self._device, dtype=torch.float64)
            evaluate(
                (tiles, R),
                (256,),
                (
                    *_pointers(*self._edges, x),
                    np.int32(self._m),
                    np.int32(R),
                    *_pointers(scores),
                ),
            )
            scores = scores.sum(1)
            best = scores.argmax()
            winner = x.index_select(1, best.view(1))
            b = winner.view(-1).gt(0).byte().cpu()
            value = scores.max().item()
        i, j, w = self._raw
        bits = b.numpy()
        exact, total = cut_score(w[bits[i] != bits[j]], self._offset)
        if (
            not np.isfinite(value)
            or not np.isfinite(total)
            or abs(value - exact) > 1e-9 * max(1, abs(exact))
        ):
            raise ArithmeticError("FP64 mismatch")
        if exact > self._score or (exact == self._score and total > self._total):
            self._total = total
            self._score = exact
            self._pool = winner
            self._bits = b
            self._stall = 0
        else:
            self._stall += 1
