"""Runtime number of candidates, one load of V per tile."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N", "G", "R"])
def partial(V, X, Out, N, K: tl.constexpr, H: tl.constexpr, T: tl.constexpr, G, R):
    p = tl.program_id(0)
    b = p // G
    i = (p % G) * T + tl.arange(0, T)
    j = tl.arange(0, H)
    v = tl.load(
        V + (b * N + i[:, None]) * K + j[None, :],
        (i[:, None] < N) & (j[None, :] < K),
        0.0,
    ).to(tl.float64)
    for r in range(R):
        x = tl.load(X + (b * R + r) * N + i, i < N, 0.0).to(tl.float64)
        z = tl.sum(v * x[:, None], 0)
        tl.store(Out + ((b * R + r) * G + p % G) * K + j, z, j < K)
