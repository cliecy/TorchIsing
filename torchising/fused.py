import triton
import triton.language as tl


@triton.jit
def anneal(
    X,
    Z,
    V,
    W,
    I,
    U,
    T,
    Log,
    Counts,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    LOW: tl.constexpr,
):
    p = tl.program_id(0)
    batch = p // R
    j = tl.arange(0, B)
    z = tl.load(Z + p * K + j, j < K, 0.0)
    x = X + p * N
    score = 0.0
    best = 0.0
    end = 0
    count = 0
    for t in range(S):
        a = p * S + t
        i = tl.load(I + a)
        h = batch * N + i
        v = tl.load(V + h * K + j, j < K, 0.0)
        bit = tl.load(x + i)
        d = 1.0 - 2.0 * bit
        if LOW:
            field = tl.load(W + h) + tl.sum(v * (z - bit * v), 0)
        else:
            field = 2.0 * tl.sum(tl.where(j == i, z, 0.0), 0) + d * tl.load(W + h)
        gain = D * d * field
        ok = (gain >= 0.0) | (
            tl.load(U + a) < tl.exp(tl.minimum(0.0, gain / tl.load(T + t)))
        )
        tl.store(Log + a, tl.where(ok, i, -1))
        tl.store(x + i, tl.where(ok, 1.0 - bit, bit))
        z += tl.where(ok, d, 0.0) * v
        score += tl.where(ok, gain, 0.0)
        end = tl.where(score > best, t + 1, end)
        best = tl.maximum(best, score)
        count += ok.to(tl.int32)
        tl.debug_barrier()
    tl.store(Counts + p, count)
    for t in range(S - end):
        i = tl.load(Log + p * S + S - 1 - t)
        if i >= 0:
            tl.store(x + i, 1.0 - tl.load(x + i))
        tl.debug_barrier()
