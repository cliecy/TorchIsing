"""Optional CPU candidates for recommend.solve on low-rank FM minimization.

Use solve(V=V, linear=w, device="cpu", strategy=curvature_candidates).
The native extension is required for the fallback. No default route changes.
"""

from importlib.util import find_spec

import numpy as np
import torch

from . import solve_low_rank


def _proposal(v, w):
    """Smoothed box dual with low-dimensional curvature and a rounding check."""
    k = v.shape[1]
    h = w - 0.5 * np.einsum("ij,ij->i", v, v)
    scale = np.abs(h).mean()
    # Near spin balance, the relaxation can put nearly every bit at 1/2.
    # Thresholding is unstable there. Send the row directly to discrete SA.
    if scale == 0 or np.linalg.norm(h + v @ (0.5 * v.sum(0))) <= 0.1 * np.linalg.norm(
        h
    ):
        return None, True
    y = np.zeros(k)
    eye = np.eye(k)
    best, lower, bits = np.inf, -np.inf, None
    for fraction in (0.2, 0.1, 0.05, 0.025, 0.012, 0.006, 0.003, 0.002):
        temperature = scale * fraction
        p = 1 / (1 + np.exp(np.clip((h + v @ y) / temperature, -40, 40)))
        curvature = eye + (v.T * (p * (1 - p) / temperature)) @ v
        y += np.linalg.solve(curvature, p @ v - y)
        margin = h + v @ y
        lower = max(lower, np.minimum(margin, 0).sum() - 0.5 * (y @ y))
        x = (margin < 0).astype(np.float64)
        projection = x @ v
        value = h @ x + 0.5 * (projection @ projection)
        if value < best:
            best, bits = value, x
    # This FP64 gap only schedules work. It cannot certify a solution.
    gap = best - lower
    return bits, not (best < 0 and 0 <= gap <= 0.005 * abs(best))


class NativeUnavailable(RuntimeError):
    """A discrete fallback row needs the optional CPU extension."""


def _anneal(v, w, seed):
    if not find_spec("torchising._native"):
        raise NativeUnavailable("uncertain curvature row requires torchising._native")
    return solve_low_rank(
        v,
        w,
        device="cpu",
        backend="native",
        dtype=torch.float64,
        order="random",
        steps=8 * w.size(-1),
        num_replicas=1,
        seed=seed,
    ).best_solution


def curvature_candidates(*, V, linear, offset, seed, maximize, budget):
    """Candidate hook for recommend.solve, which validates, adds warm starts
    and reranks using the original objective. Both budgets use the same work.
    """
    if maximize or V.size(-1) > 32 or V.device.type != "cpu":
        raise ValueError("expected CPU minimization with at most 32 factors")
    n, k = V.shape[-2:]
    v = V.reshape(-1, n, k)
    w = linear.reshape(-1, n)
    rows, fallback = [], []
    for i, (a, b) in enumerate(zip(v, w)):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                x, uncertain = _proposal(
                    a.detach().double().numpy(), b.detach().double().numpy()
                )
        except (FloatingPointError, np.linalg.LinAlgError):
            x, uncertain = None, True
        rows.append(torch.from_numpy(x) if x is not None else torch.zeros_like(b))
        if uncertain:
            fallback.append(i)
    proposal = torch.stack(rows)
    pool = [torch.zeros_like(w), torch.ones_like(w), proposal]
    if fallback:
        extra = torch.zeros_like(w)
        extra[fallback] = _anneal(v[fallback], w[fallback], seed).to(w.dtype)
        pool.append(extra)
    return torch.stack(pool, dim=1).reshape(*linear.shape[:-1], len(pool), n)
