"""Condition a small vertex separator and maximize over disjoint paths."""

from functools import cache

import numpy as np
import torch

from .sparse_gpu_search import _pointers

# Each lane solves one boundary assignment. Zero joining weights let us
# concatenate independent paths. The second pass backtracks just the winner.
_SOURCE = r"""
extern "C" __global__ void dp(
    const int *adj, const double *w, const double *links, const int *ends,
    const double *inside, int n, int m, const unsigned long long *code,
    double *score, unsigned char *path, int traceback){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned long long c=code[k];
    double a=0,b=0;
    for(int i=0;i<n;i++){
        double z=links[i];
        double x=fmax(a,b+z), y=fmax(a+z,b);
        if(traceback) path[i]=(b+z>a)+2*(b>a+z);
        #pragma unroll
        for(int j=4*i;j<4*i+4;j++){
            if((c>>adj[j])&1) x+=w[j]; else y+=w[j];
        }
        a=x; b=y;
    }
    if(traceback){
        int bit=b>a;
        for(int i=n-1;i>=0;i--){
            int p=(path[i]>>bit)&1;
            path[i]=bit;
            bit=p;
        }
    }
    double value=fmax(a,b);
    for(int e=0;e<m;e++){
        if(((c>>ends[e*2])^(c>>ends[e*2+1]))&1) value+=inside[e];
    }
    score[k]=value;
}
"""


@cache
def _kernel(device):
    import cupy as cp

    return cp.RawKernel(_SOURCE, "dp")


def _paths(raw, n, *, weights=None):
    """Return a path decomposition, or None if the fast DP doesn't apply."""
    i, j, w = raw
    use = (i != j) & (w != 0)
    # Keep the original structural decomposition after parallel folding.
    if weights is not None:
        w = weights
    i, j, w = i[use], j[use], w[use]
    degree = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    centers = np.flatnonzero(degree > 4)
    if not 1 <= len(centers) <= 60 or len(centers) > n // 4:
        return
    centers = centers[np.argsort(-degree[centers])]
    which = np.full(n, -1, np.int32)
    which[centers] = np.arange(len(centers))
    left = which[i] >= 0
    right = which[j] >= 0
    chain = ~left & ~right
    a, b = i[chain], j[chain]
    degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    if degree.max() > 2:
        return
    graph = [[] for _ in range(n)]
    for u, v, z in zip(a.tolist(), b.tolist(), w[chain].tolist()):
        graph[u].append((v, z))
        graph[v].append((u, z))
    order = []
    links = []
    seen = bytearray(n)
    for v in np.flatnonzero((which < 0) & (degree < 2)).tolist():
        link = 0.0
        while not seen[v]:
            seen[v] = 1
            order.append(v)
            links.append(link)
            for u, z in graph[v]:
                if not seen[u]:
                    v, link = u, z
                    break
            else:
                break
    # A residual cycle or a parallel pair cannot be treated as an open chain.
    if len(order) + len(centers) != n:
        return
    order = np.asarray(order)
    touch = left ^ right
    leaf = np.where(left, j, i)[touch]
    hub = which[np.where(left, i, j)[touch]]
    if np.bincount(leaf, minlength=n).max() > 4:
        return
    rank = np.zeros(n, dtype=np.int32)
    rank[order] = np.arange(len(order))
    perm = np.argsort(leaf)
    col = np.zeros(len(leaf), np.int32)
    col[perm] = np.arange(len(leaf)) - np.searchsorted(leaf[perm], leaf[perm])
    adj = np.zeros((len(order), 4), np.int32)
    weights = np.zeros((len(order), 4), np.float64)
    adj[rank[leaf], col] = hub
    weights[rank[leaf], col] = w[touch]
    internal = left & right
    ends = np.stack((which[i[internal]], which[j[internal]]), axis=1)
    return centers, order, (adj, weights, np.array(links), ends, w[internal])


class Boundary:
    """Enumerate an affine permutation of the hub bits, interleaving local moves."""

    def __init__(self, paths, device, seed):
        self.centers, self.order, data = paths
        self.device = device
        self.data = tuple(torch.as_tensor(t, device=device) for t in data)
        self.total = 1 << (len(self.centers) - 1)
        self.done = 0
        rng = np.random.default_rng(seed)
        self.mult = int(rng.integers(1, 2**60)) | 1
        self.shift = int(rng.integers(self.total))

    def solve(self, rng, best):
        import cupy as cp

        h = len(self.centers)
        n = len(self.order)
        count = min(self.total - self.done, 32768 if self.done else 4096)
        masks = np.arange(self.done, self.done + count, dtype=np.uint64)
        masks = (masks * np.uint64(self.mult) + np.uint64(self.shift)) & np.uint64(
            self.total - 1
        )
        if self.done and best is not None:
            x = best[self.centers]
            code = np.uint64(sum(int(b ^ x[0]) << k for k, b in enumerate(x[1:])))
            delta = np.left_shift(
                np.uint64(1), rng.integers(h - 1, size=(5, 4096), dtype=np.uint64)
            )
            delta[0, : h - 1] = np.uint64(1) << np.arange(h - 1, dtype=np.uint64)
            masks = np.r_[
                masks, code ^ np.bitwise_xor.accumulate(delta, axis=0).ravel()
            ]
        masks = np.pad(masks, (0, -len(masks) % 128), mode="edge")
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device),
            cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
        ):
            c = torch.as_tensor((masks << 1).view("i8"), device=self.device)
            scores = torch.empty(len(c), dtype=torch.float64, device=self.device)
            trace = torch.empty(n, dtype=torch.uint8, device=self.device)
            args = (*_pointers(*self.data), np.int32(n), np.int32(len(self.data[-1])))
            dp = _kernel(self.device)
            dp(
                (len(c) // 128,),
                (128,),
                args + (*_pointers(c, scores, trace), np.int32(0)),
            )
            pick = int(scores.argmax().item())
            dp(
                (1,),
                (1,),
                args + (*_pointers(c[pick:], scores[pick:], trace), np.int32(1)),
            )
            bits = np.empty(n + h, np.uint8)
            bits[self.order] = trace.cpu().numpy()
            bits[self.centers] = ((int(masks[pick]) << 1) >> np.arange(h)) & 1
            self.done += count
            return bits, scores[pick].item()
