import triton
import triton.language as tl


@triton.jit
def walk(S, Z, A, H, Noise, n: tl.constexpr, width: tl.constexpr, steps: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, width)
    valid = i < n
    row = r * n + i
    s = tl.load(S + row, valid, 0.0).to(tl.float32)
    z = tl.load(Z + row, valid, 0.0).to(tl.float32) + tl.load(H + i, valid, 0.0)
    noise = tl.load(Noise + row, valid, 0.0)
    expiry = tl.full((width,), 0, tl.int32)
    best = s
    high = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0.0, tl.float32)
    tenure = tl.minimum(n - 1, 3 + (r * 7) % 39)
    for t in range(steps):
        gain = -s * z
        # Diversify only the initial kicks. Score moves without the noise.
        priority = gain + tl.where(t < 3, noise * (0.05 + 0.03 * (r % 8)), 0.0)
        _, j = tl.max(
            tl.where(valid & (expiry <= t), priority, -float("inf")),
            0,
            return_indices=True,
        )
        total += tl.sum(tl.where(i == j, gain, 0.0), 0)
        change = tl.sum(tl.where(i == j, -2.0 * s, 0.0), 0)
        z += change * tl.load(A + j * n + i, valid, 0.0).to(tl.float32)
        s = tl.where(i == j, -s, s)
        expiry = tl.where(i == j, t + tenure + 1, expiry)
        best = tl.where(total > high, s, best)
        high = tl.maximum(high, total)
    tl.store(S + row, best, valid)
