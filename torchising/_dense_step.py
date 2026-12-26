"""Fused momentum, inelastic walls and optional sign projection."""

import triton
import triton.language as tl


@triton.jit
def step(X, P, Y, F, H, count, n, r, spring, discrete: tl.constexpr):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = j < count
    x = tl.load(X + j, mask, 0.0)
    p = tl.load(P + j, mask, 0.0)
    f = tl.load(F + j, mask, 0.0) + tl.load(H + j // (n * r) * n + j % n, mask, 0.0)
    p += f - spring * x
    x += p
    tl.store(P + j, tl.where(tl.abs(x) > 1.0, 0.0, p), mask)
    tl.store(X + j, tl.maximum(-1.0, tl.minimum(1.0, x)), mask)
    if discrete:
        tl.store(Y + j, tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0)), mask)
