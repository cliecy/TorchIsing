"""One block per trajectory, using a sign and a release time per variable."""

import torch
import triton
import triton.language as tl


@triton.jit
def _move(
    S,
    Z,
    F,
    V,
    D,
    Fields,
    Best,
    Sol,
    t,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    L: tl.constexpr,
    TENURE: tl.constexpr,
):
    p = tl.program_id(0)
    b = p // R
    j = tl.arange(0, M)
    k = tl.arange(0, L)
    ok = j < N
    state = tl.load(S + p * N + j, ok, 0.0)
    s = tl.where(state > 0, 1.0, -1.0)
    f = tl.load(F + b * N + j, ok, 0.0)
    z = tl.load(Z + p * K + k, k < K, 0.0)
    shift = tl.sum(s * f, 0)
    value = tl.sum(z * z, 0) - 2 * tl.abs(shift)
    best = tl.load(Best + p)
    tl.store(Best + p, tl.minimum(value, best))
    tl.store(Sol + p * N + j, tl.where(shift > 0, -s, s), ok & (value < best))

    # E(s) = ||z||^2 - 2 |s.f| after minimizing over both orientations.
    # A move can switch orientation, so compare the absolute fields anew.
    dot = tl.load(Fields + p * N + j, ok, 0.0)
    d = tl.load(D + b * N + j, ok, 0.0)
    gain = dot * s - d + 0.5 * (tl.abs(shift - 2 * s * f) - tl.abs(shift))
    scores = tl.where(ok & (tl.abs(state) <= t + 1), gain, -float("inf"))
    largest = tl.max(scores, 0)
    i = tl.min(tl.where(scores == largest, j, M), 0)
    # A single scalar slot updates both the state and its projection.
    # Bounded input geometry and N > tenure ensure a finite eligible slot.
    bit = tl.load(S + p * N + i)
    a = tl.load(V + (b * N + i) * K + k, k < K, 0.0)
    take = (largest > 0) | (TENURE > 0)
    tl.store(Z + p * K + k, z + tl.where(bit > 0, -2.0, 2.0) * a, take & (k < K))
    tl.store(S + p * N + i, tl.where(bit > 0, -1.0, 1.0) * (t + 2 + TENURE), take)


def walk(v, field, seed, replicas, rounds, steps, tenure):
    b, n, k = v.shape
    g = torch.Generator(device=v.device).manual_seed(seed)
    a = torch.randn((b, replicas, n), device=v.device, generator=g, dtype=torch.float32)
    # Seed a subset in the field direction. Multiplying by K/N assumes
    # unit mean squared row norm and a well-spread spectrum.
    a[:, : replicas // 4] -= (
        field[:, None] / field.square().mean(1).sqrt().clamp_min(1e-4)[:, None, None]
    )
    for _ in range(rounds):
        a -= ((a.sign() @ v) @ v.mT) * (k / n)
    s = (a > 0).float().mul_(2).sub_(1)
    del a
    best = v.new_full((b, replicas), float("inf"))
    sol = torch.empty_like(s)
    d = v.square().sum(-1)
    f = 2 * field
    z = s @ v
    for t in range(steps):
        if t and t % 32 == 0:
            z = s.sign() @ v
        dots = z @ v.mT
        _move[(b * replicas,)](
            s,
            z,
            f,
            v,
            d,
            dots,
            best,
            sol,
            t,
            n,
            k,
            replicas,
            triton.next_power_of_2(n),
            triton.next_power_of_2(k),
            tenure,
            num_warps=4,
            enable_fp_fusion=False,
        )
    # Preserve several trajectories for final original-coefficient scoring.
    winners = best.topk(min(4, replicas), largest=False).indices
    return (sol.gather(1, winners[:, :, None].expand(-1, -1, n)) > 0).float()
