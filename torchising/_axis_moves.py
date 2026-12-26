"""One restricted trajectory per program. No writes through random indices."""

import triton
import triton.language as tl


@triton.jit
def hops(
    X,
    Field,
    G,
    Improvement,
    R: tl.constexpr,
    M: tl.constexpr,
    STEPS: tl.constexpr,
    JOINT: tl.constexpr,
):
    p = tl.program_id(0)
    j = tl.arange(0, M)
    mat = G + (p // R) * M * M
    x = tl.load(X + p * M + j)
    h = tl.load(Field + p * M + j)
    d = tl.load(mat + j * M + j)
    release = tl.full((M,), 0, tl.int32)
    best = x
    progress = 0.0
    high = 0.0
    for t in range(STEPS):
        sign = 1.0 - 2.0 * x
        gain = -sign * h - 0.5 * d
        eligible = tl.where(release <= t, gain, -float("inf"))
        score, first = tl.max(eligible, 0, return_indices=True)
        second = first
        if JOINT:
            # Look ahead from several anchors. Other anchors remain valid partners.
            frontier = eligible
            for _ in tl.static_range(3):
                a, i = tl.max(frontier, 0, return_indices=True)
                di = tl.sum(tl.where(j == i, sign, 0.0), 0)
                adjusted = eligible - sign * di * tl.load(mat + i * M + j)
                b, l = tl.max(
                    tl.where(j != i, adjusted, -float("inf")), 0, return_indices=True
                )
                take = a + b > score
                first = tl.where(take, i, first)
                second = tl.where(take, l, second)
                score = tl.maximum(a + b, score)
                frontier = tl.where(j == i, -float("inf"), frontier)
        di = tl.sum(tl.where(j == first, sign, 0.0), 0)
        h += di * tl.load(mat + first * M + j)
        if JOINT:
            dj = tl.sum(tl.where((j == second) & (j != first), sign, 0.0), 0)
            h += dj * tl.load(mat + second * M + j)
        take = (j == first) | (j == second)
        x = tl.where(take, 1.0 - x, x)
        release = tl.where(take, t + 5, release)
        progress += score
        best = tl.where(progress > high, x, best)
        high = tl.maximum(progress, high)
    tl.store(X + p * M + j, best)
    tl.store(Improvement + p, high)
