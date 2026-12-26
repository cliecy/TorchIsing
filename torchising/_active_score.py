"""Blocked binary FM scoring without subtracting self-interactions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge(left, left_pairs, right, right_pairs):
    return left + right, left_pairs + right_pairs + left * right


@triton.jit
def _partials(
    V,
    W,
    X,
    Sums,
    Within,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
):
    p = tl.program_id(0)
    br = p // M
    b = br // R
    i = (p % M) * T + tl.arange(0, T)
    j = tl.arange(0, H)
    x = tl.load(X + br * N + i, i < N, 0.0).to(tl.float64)
    v = tl.load(
        V + (b * N + i[:, None]) * K + j[None, :],
        (i[:, None] < N) & (j[None, :] < K),
        0.0,
    ).to(tl.float64)
    proj, pairs = tl.reduce(
        (x[:, None] * v, tl.full((T, H), 0.0, tl.float64)), 0, _merge
    )
    w = tl.load(W + b * N + i, i < N, 0.0).to(tl.float64)
    tl.store(Sums + p * K + j, proj, j < K)
    tl.store(Within + p, tl.sum(x * w, 0) + tl.sum(pairs, 0))


@triton.jit
def _finish(Sums, Within, Result, K: tl.constexpr, M: tl.constexpr, T: tl.constexpr):
    br = tl.program_id(0)
    j = tl.program_id(1)
    i = tl.arange(0, T)
    z = tl.load(Sums + (br * M + i) * K + j, i < M, 0.0)
    _, cross = tl.reduce((z, tl.full((T,), 0.0, tl.float64)), 0, _merge)
    tl.store(Result + br * (K + 1) + j, cross)
    if j == 0:
        cost = tl.load(Within + br * M + i, i < M, 0.0)
        tl.store(Result + br * (K + 1) + K, tl.sum(cost, 0))


def scores(v, w, x):
    b, r, n = x.shape
    k = v.shape[-1]
    tile = 128
    groups = triton.cdiv(n, tile)
    sums = x.new_empty((b * r, groups, k), dtype=torch.float64)
    within = x.new_empty((b * r, groups), dtype=torch.float64)
    out = x.new_empty((b, r, k + 1), dtype=torch.float64)
    with torch.cuda.device(x.device):
        _partials[(b * r * groups,)](
            v, w, x, sums, within, n, k, r, groups, triton.next_power_of_2(k), tile
        )
        _finish[(b * r, k)](
            sums, within, out, k, groups, triton.next_power_of_2(groups)
        )
    return out.sum(2), sums.reshape(b, r, groups, k)
