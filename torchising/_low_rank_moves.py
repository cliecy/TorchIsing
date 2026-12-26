"""One warp per FM trajectory. Replay only the suffix after the best move."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partner(pivot, slot, N: tl.constexpr, C: tl.constexpr):
    raw = pivot + slot * (N // C if N >= C else 1)
    if N < C:
        return raw % N
    return tl.where(raw >= N, raw - N, raw)


@triton.jit
def _search(
    X,
    Z,
    V,
    W,
    Ids,
    Threshold,
    Log,
    Counts,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    WIDTH: tl.constexpr,
):
    p = tl.program_id(0)
    base = (p // R) * N
    x = X + p * N
    k = tl.arange(0, B)
    z = tl.load(Z + p * K + k, k < K, 0.0)
    score = 0.0
    best = 0.0
    end = 0
    count = 0
    for t in range(S):
        s = p * S + t
        i = tl.load(Ids + s * WIDTH)
        vi = tl.load(V + (base + i) * K + k, k < K, 0.0)
        bit = tl.load(x + i)
        d = 1.0 - 2.0 * bit
        gain = D * d * (tl.load(W + base + i) + tl.sum(vi * (z - bit * vi), 0))
        dz = d * vi
        if C > 0:
            c = tl.arange(0, C)
            pivot = tl.load(Ids + s * WIDTH + 1)
            # One random rotation of a stratified sample across the ring.
            j = _partner(pivot, c, N, C)
            vj = tl.load(V + (base + j[:, None]) * K + k[None, :], k[None, :] < K, 0.0)
            bits = tl.load(x + j)
            field = tl.load(W + base + j) + tl.sum(
                vj * ((z + dz)[None, :] - bits[:, None] * vj), 1
            )
            extra = D * (1.0 - 2.0 * bits) * field
            value, slot = tl.max(
                tl.where(j == i, -float("inf"), extra), 0, return_indices=True
            )
            pair = value > 0.0
            if C == 1:
                pair = value > -float("inf")
            # Decode exactly one address from the logged slot, as in replay.
            # A sum over per-lane predicates is unsafe for addresses and bits.
            other = _partner(pivot, slot, N, C)
            other_bit = tl.load(x + other)
            change = tl.where(pair, 1.0 - 2.0 * other_bit, 0.0)
            dz += change * tl.sum(tl.where((c == slot)[:, None], vj, 0.0), 0)
            gain += tl.where(pair, value, 0.0)
        ok = gain >= tl.load(Threshold + s)
        action = tl.where(ok, 1, 0)
        tl.store(x + i, 1.0 - bit, ok)
        if C > 0:
            tl.store(x + other, 1.0 - other_bit, ok & pair)
            action = tl.where(ok & pair, 2 + slot, action)
        tl.store(Log + s, action)
        z += tl.where(ok, dz, 0.0)
        score += tl.where(ok, gain, 0.0)
        end = tl.where(score > best, t + 1, end)
        best = tl.maximum(score, best)
        count += ok.to(tl.int32)
        tl.debug_barrier()
    tl.store(Counts + p, count)
    for t in range(S - end):
        s = p * S + S - 1 - t
        action = tl.load(Log + s).to(tl.int32)
        i = tl.load(Ids + s * WIDTH)
        tl.store(x + i, 1.0 - tl.load(x + i), action > 0)
        if C > 0:
            pivot = tl.load(Ids + s * WIDTH + 1)
            j2 = _partner(pivot, tl.maximum(0, action - 2), N, C)
            tl.store(x + j2, 1.0 - tl.load(x + j2, action >= 2, 0.0), action >= 2)
        tl.debug_barrier()


def run(x, z, v, w, ids, threshold, sign, partners):
    b, r, length, width = ids.shape
    _, n, k = v.shape
    log = ids.new_empty((b, r, length), dtype=torch.uint8)
    counts = ids.new_empty((b, r))
    _search[(b * r,)](
        x,
        z,
        v,
        w,
        ids,
        threshold,
        log,
        counts,
        n,
        k,
        r,
        length,
        sign,
        triton.next_power_of_2(k),
        partners,
        width,
        num_warps=1,
        # In a butterfly reduction, contracting only the local product
        # with a shuffled, rounded peer product can change the last bit
        # across lanes. All lanes must agree on partner, gain and rollback.
        enable_fp_fusion=False,
    )
    return counts


@triton.jit
def _support(
    X,
    V,
    H,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    ROUNDS: tl.constexpr,
):
    p = tl.program_id(0)
    batch = p // R
    i = tl.arange(0, M)
    j = tl.arange(0, B)
    v = tl.load(
        V + (batch * N + i[:, None]) * K + j[None, :],
        (i[:, None] < N) & (j[None, :] < K),
        0.0,
    )
    h = tl.load(H + batch * N + i, i < N, 0.0)
    x = tl.load(X + p * N + i, i < N, 0.0)
    for _ in range(ROUNDS):
        z = tl.sum(x[:, None] * v, 0)
        x = (tl.sum(v * z[None, :], 1) + h > 0.0).to(tl.float32)
    tl.store(Y + p * N + i, x, i < N)


def support(x, v, h, rounds):
    b, r, n = x.shape
    k = v.shape[-1]
    y = torch.empty_like(x)
    _support[(b * r,)](
        x,
        v,
        h,
        y,
        n,
        k,
        r,
        triton.next_power_of_2(n),
        triton.next_power_of_2(k),
        rounds,
        num_warps=8,
    )
    return y
