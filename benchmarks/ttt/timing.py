"""Black-box timing independent of solver clocks and reference generation."""

from time import perf_counter

import numpy as np
import torch

from .problems import value


def measure(
    solver, data, maximize, target, seed, budget_ms, *, once=False, clock=perf_counter
):
    """Time completed, externally verified answers. once is for cold probes."""
    sign = 1 if maximize else -1
    tol = lambda a: 2e-5 + 2e-5 * np.abs(a)
    deadline = budget_ms / 1000

    def encode(x):
        return None if x is None else np.packbits(x.astype(np.uint8)).tobytes().hex()

    best = witness = first_bits = None
    calls = timely = 0
    first = last = None
    status, reason = "miss", None
    costs = {"prep_s": 0.0, "internal_s": 0.0, "verify_s": 0.0}
    start = clock()
    try:
        while True:
            out = solver(*data, maximize=maximize, seed=seed + calls)
            calls += 1
            returned = clock()
            x = out.bits[:, 0]
            e = value(data, x)
            reported = out.energies[:, 0]
            if (
                reported.shape != e.shape
                or not np.isfinite(e).all()
                or not np.isfinite(reported).all()
                or (np.abs(e - reported) > tol(e)).any()
            ):
                raise ValueError("unverified energy")
            candidate = sign * e if best is None else np.maximum(best, sign * e)
            hit = (candidate - sign * target >= -tol(target)).all()
            candidate_bits = (
                x.copy()
                if best is None
                else np.where((sign * e > best)[:, None], x, witness)
            )
            end = clock()
            last = end - start
            costs["verify_s"] += end - returned
            for key in ("prep_s", "internal_s"):
                costs[key] += out.info.get(key, 0.0)
            if last > deadline and not once:
                break
            best, witness = candidate, candidate_bits
            timely += 1
            if hit and first is None:
                first = last
                first_bits = witness
                status = "hit"
            if once or clock() - start >= deadline:
                break
    except Exception as err:  # noqa: BLE001 - retain failed trials
        status = (
            "oom"
            if isinstance(err, (MemoryError, torch.OutOfMemoryError))
            else "invalid"
            if isinstance(err, ValueError)
            else "error"
        )
        reason = repr(err)
        first = first_bits = None
    return dict(
        first_bits=encode(first_bits),
        deadline_bits=encode(witness),
        status=status,
        error=reason,
        calls=calls,
        timely=timely,
        first_s=first,
        elapsed_s=clock() - start,
        last_s=last,
        **costs,
        energy=None if best is None else (best * sign).tolist(),
        margin=None if best is None else float(np.min(best - sign * target)),
        censor_s=deadline if status == "miss" and not once else None,
    )
