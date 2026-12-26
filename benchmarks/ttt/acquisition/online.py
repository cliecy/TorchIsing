"""Support for self-contained regression tests."""


from time import perf_counter

import numpy as np


from torchising.fmqa import optimize
from torchising.fmqa_ridge import optimize_ridge

from ..adapters import adapter
BUDGET = 64


def trial(score, n, rank, method, seed):
    trace = []
    paid = 0.0
    start = perf_counter()

    def call(x):
        nonlocal paid
        if len(trace) >= BUDGET or x.shape != (n,) or not ((x == 0) | (x == 1)).all():
            raise ValueError("invalid query or exhausted budget")
        a = perf_counter()
        response = float(score(x))
        paid += perf_counter() - a
        if not np.isfinite(response):
            raise ValueError("invalid objective")
        trace.append(
            [np.packbits(x).tobytes().hex(), response, perf_counter() - start, paid]
        )
        return response

    try:
        if method.startswith("ridge"):
            _, explore, width = method.split("/")
            best = optimize_ridge(
                call, n, seed=seed, exploration=float(explore), width=int(width)
            )["best"]
        else:
            solver = (
                adapter("original", "cpu", 8, 8)
                if method in ("fmqa", "guided")
                else None
            )
            out = optimize(
                call,
                n,
                solver,
                rank=rank,
                seed=seed,
                hill=method == "hill",
                merge=method == "merge",
                guided=method == "guided",
            )
            best = out["best"]
        elapsed = perf_counter() - start
        if len(trace) != BUDGET or len({t[0] for t in trace}) != BUDGET:
            raise ValueError("missing or duplicate calls")
        return {
            "trace": trace,
            "best": np.packbits(np.array(best)).tobytes().hex(),
            "wall": elapsed,
            "paid": paid,
            "failure": None,
        }
    except Exception as e:  # noqa: BLE001 - account for failed runs
        return {
            "trace": trace,
            "wall": perf_counter() - start,
            "paid": paid,
            "failure": repr(e),
        }
