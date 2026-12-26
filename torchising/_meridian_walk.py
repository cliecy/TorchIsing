"""Restricted FM pivot search. One warp, four simultaneous pivot groups."""

import triton
import triton.language as tl


@triton.jit
def walk(X, H, G, Cost, LANES: tl.constexpr, STEPS: tl.constexpr):
    # Group sites by j mod 4, then test every site as the second pivot.
    # Each group contributes its own leader even after a long tabu sequence.
    p = tl.program_id(0)
    j = tl.arange(0, 256)
    x = tl.load(X + p * 256 + j)
    field = tl.load(H + p * 256 + j)
    gram = G + (p // LANES) * 65536
    diag = 0.5 * tl.load(gram + 257 * j)
    ready = tl.full((256,), 0, tl.int32)
    best = x
    total = 0.0
    low = 0.0
    tenure = 3 + (p % 7)
    for t in range(STEPS):
        delta = 1.0 - 2.0 * x
        cost = tl.where(ready <= t, delta * field + diag, float("inf"))
        # Compare single and joint pivots by conditional cost. All candidate
        # positions come from reductions on a fixed-size vector.
        score = float("inf")
        i = 0
        l = 0
        for group in tl.static_range(4):
            leader, a = tl.min(
                tl.where((j % 4) == group, cost, float("inf")), 0, return_indices=True
            )
            d = tl.sum(tl.where(j == a, delta, 0.0), 0)
            adjusted = cost + d * delta * tl.load(gram + 256 * a + j)
            extra, partner = tl.min(
                tl.where(j == a, 0.0, adjusted), 0, return_indices=True
            )
            better = leader + extra < score
            i = tl.where(better, a, i)
            l = tl.where(better, partner, l)
            score = tl.minimum(score, leader + extra)
        first = tl.sum(tl.where(j == i, delta, 0.0), 0)
        second = tl.sum(tl.where((j == l) & (l != i), delta, 0.0), 0)
        field += first * tl.load(gram + 256 * i + j) + second * tl.load(
            gram + 256 * l + j
        )
        chosen = (j == i) | (j == l)
        x = tl.where(chosen, 1.0 - x, x)
        ready = tl.where(chosen, t + tenure, ready)
        total += score
        best = tl.where(total < low, x, best)
        low = tl.minimum(low, total)
    tl.store(X + p * 256 + j, best)
    tl.store(Cost + p, tl.load(Cost + p) + low)
