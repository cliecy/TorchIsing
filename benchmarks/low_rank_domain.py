"""Support for self-contained regression tests."""


import hashlib


import numpy as np
import torch

from torchising.low_rank_search import solve_low_rank_search

# Original input, trial label and actual failing call. Only the last seed
# drives the search. This is a direct reproducer, separate from validation.
FAILURES = [
    (9147702, 26014103, 27514103),
    (9147700, 26014106, 26814106),
    (9147700, 26014116, 27514116),
    (9147701, 26014122, 26414122),
    (9147702, 26014123, 27814123),
]

# B, N, K, replicas, proposals, refresh, strategy, host precision, warm, noise
LONG = {
    "rank4": (8, 1024, 4, 16, 8192, 4096, "auto", "f", False, 0),
    "rank8": (8, 1024, 8, 16, 8192, 4096, "auto", "d", False, 1e-4),
}


def inputs(spec, seed):
    b, n, k, _, _, _, _, dtype, warm, noise = spec
    g = np.random.default_rng(seed)
    v = np.empty((b, n, k), dtype)
    w = np.empty((b, n), np.float64)
    for j in range(b):
        a = g.standard_normal((n, k)) / np.sqrt(k)
        w[j] = 0.5 * ((a * a).sum(1) - (a * a.sum(0)).sum(1))
        v[j] = a
    if noise:
        w += noise * g.standard_normal(w.shape)
    o = np.arange(b, dtype=dtype) + 0.25
    start = g.integers(2, size=(b, 2, n), dtype=np.uint8) if warm else None
    return v, w.astype(dtype), o, start


def audit(v, w, o, x):
    # Sequential FP64 exclusive prefixes, independent of product guards.
    if not ((x == 0) | (x == 1)).all():
        raise ValueError("nonbinary result")
    bits = x.astype(np.float64)
    result = np.empty(bits.shape[:-1])
    for row, candidates in enumerate(bits):
        z = candidates[:, :, None] * v[row]
        pair = (z[:, 1:] * z[:, :-1].cumsum(1)).sum((1, 2))
        result[row] = pair + candidates @ w[row].astype(np.float64) + o[row]
    return result


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def check(data, spec, seed, device):
    v, w, o, warm = data
    b, n, _, r, steps, refresh, strategy, *_ = spec
    try:
        out = solve_low_rank_search(
            torch.from_numpy(v),
            torch.from_numpy(w),
            offset=torch.from_numpy(o),
            maximize=False,
            device=device,
            num_replicas=r,
            steps=steps,
            order="cyclic",
            refresh=refresh,
            init_rounds=0,
            seed=seed,
            dtype=torch.float32,
            strategy=strategy,
            warm_start=None if warm is None else torch.from_numpy(warm),
        )
        x = out.solutions.cpu().numpy()
        e = out.energies.cpu().numpy()
        if x.shape != (b, r, n) or e.shape != (b, r) or not np.isfinite(e).all():
            raise ValueError("invalid output shape or energy")
        expected = audit(v, w, o, x)
        np.testing.assert_allclose(e, expected, atol=1e-9, rtol=1e-11)
        np.testing.assert_array_equal(out.best_solution.cpu().numpy(), x[:, 0])
        np.testing.assert_array_equal(out.best_energy.cpu().numpy(), e[:, 0])
        if (np.diff(e) < 0).any():
            raise ValueError("unsorted")
        if warm is not None and (e[:, 0] > audit(v, w, o, warm).min(1) + 1e-9).any():
            raise ValueError("lost warm start")
        backend = out.solver_metadata["backend"]
        if backend != ("triton" if device == "cuda" else "torch"):
            raise ValueError(f"unexpected backend {backend}")
        return {
            "bits": digest(np.packbits(x.astype(np.uint8))),
            "energies": digest(e),
            "best": expected[:, 0].tolist(),
            "max_error": float(abs(e - expected).max()),
            "accepted": out.accepted_moves,
            "backend": backend,
        }
    except (AssertionError, ValueError, RuntimeError) as ex:
        return {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}
