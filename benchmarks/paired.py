"""Small synthetic, paired, one-call checks on an installed TorchIsing."""
import argparse
from importlib.metadata import version
from importlib.util import find_spec
import json
import math
import platform
from time import perf_counter

import numpy as np
import torch

from torchising.dense_anytime import solve_dense_anytime
from torchising.dense_plus import solve_dense_plus
from torchising.layout_guard import optimize_guarded_layout, train_guarded_layout
from torchising.layout_search import optimize_layout
from torchising.low_rank_edge import Edge
from torchising.low_rank_flux import Flux
from torchising.recommend import prepare_sparse, solve


def checked(result, n, evaluate):
    x = result.best_solution.detach().cpu().numpy()
    if x.shape != (n,) or not np.isin(x, [0, 1]).all():
        raise ValueError("invalid binary solution")
    value = float(evaluate(x.astype(float)))
    if not math.isfinite(value) or not math.isclose(
        value, float(result.best_energy), rel_tol=1e-11, abs_tol=1e-9
    ):
        raise ValueError("original objective mismatch")
    return value


def cut(rng, seed, device, info):
    n = 256
    i, j = np.triu_indices(n, 1)
    edges = rng.choice(len(i), 4*n, replace=False)
    i, j = i[edges], j[edges]
    w = rng.choice([-4, -1, 1, 4], len(i))

    def run(name):
        linear = np.zeros(n)
        np.add.at(linear, i, w)
        np.add.at(linear, j, w)
        with prepare_sparse((i, j), -2*w, linear=linear, maximize=True, strategy=name) as job:
            return checked(job.step(seed), n, lambda x: w[x[i] != x[j]].sum())

    return ("elite", "sparse_plus"), run


def dense(rng, seed, device, info):
    n = 512
    a = rng.integers(-32, 33, (n, n)) / 16

    def run(name):
        q = torch.from_numpy(a.copy())
        kw = dict(seed=seed, device=device, offset=0.25)
        if name == "anytime":
            result = next(solve_dense_anytime(q, stabilize=True, selective=True, **kw))
        elif name == "plus":
            result = solve_dense_plus(q, effort="balanced", **kw)
        else:
            result = solve(Q=q, strategy="baseline", budget=name, **kw)
            info["backend"] = result.solver_metadata.get("backend")
        return checked(result, n, lambda x: x @ a @ x + 0.25)

    return (("short", "long") if device == "cpu" else ("plus", "anytime")), run


def factor(rng, seed, device, info):
    weak = info["generator"] == "weak"
    n, k = (8192, 16) if weak else (2048, 8)
    v = rng.standard_normal((n, k)).astype("f") / 4
    w = rng.standard_normal(n).astype("f")
    if weak:
        w = .5*((v*v).sum(1) - v @ v.sum(0)) + .003*w
    methods = {"flux": Flux, "edge": Edge}

    def evaluate(x):
        z = v * x[:, None]
        return x @ w + (z[1:] * z[:-1].cumsum(0)).sum() + 0.25

    def run(name):
        job = methods[name](torch.tensor(v), device=device, seed=seed)
        result = job.step(torch.tensor(w), offset=0.25)
        info["boundary"] = result.solver_metadata.get("boundary")
        return checked(result, n, evaluate)

    return tuple(methods), run


def layout(rng, seed, device, info):
    coords = np.indices((4, 4)).reshape(2, -1).T
    kernel = np.exp(-((coords[:, None] - coords)**2).sum(2) / 2)

    def field(demand):
        return lambda x: (demand * (1 - np.exp(-x @ kernel))).mean() - 0.55*x.mean()

    sources = [field(rng.uniform(.85, 1.15, 16)) for _ in range(3)]
    demand = rng.uniform(.85, 1.15, 16)
    target = field(demand)
    start = perf_counter()
    prior, calls = train_guarded_layout(sources, 4, random_masks=128, seed=seed)
    info.update(source_calls=calls, training_ms=1000*(perf_counter()-start))

    def run(name):
        history = {}

        def observe(x):
            info["target_calls"] = info.get("target_calls", 0) + 1
            history[tuple(x)] = target(x)
            return history[tuple(x)]

        if name == "guard":
            result = optimize_guarded_layout(observe, prior, seed=seed)
            info["transfer"] = result["transfer"]
        else:
            result = optimize_layout(observe, prior.base, seed=seed, beam=True)
        x = np.array(result["best"])
        value = (demand @ (1 - np.exp(-kernel @ x)) - .55*x.sum()) / 16
        if not (len(history) == info["target_calls"] == result["calls"] == 64
                and np.isin(x, [0, 1]).all()
                and history[tuple(x)] == result["value"] == max(history.values())
                and math.isclose(value, result["value"], abs_tol=1e-12)):
            raise ValueError("invalid observations")
        return float(value)

    return ("beam", "guard"), run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["cut", "dense", "factor", "layout"])
    p.add_argument("--device", required=True, choices=["cpu", "cuda"])
    p.add_argument("--weak", action="store_true", help="weak-field factor generator")
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--ms", type=float)
    p.add_argument("--target", type=float)
    args = p.parse_args()
    if args.pairs < 1 or args.seed < 0 or args.seed + args.pairs > 2**63:
        p.error("invalid seed range or pair count")
    if args.ms is not None and not 0 < args.ms < math.inf:
        p.error("expected finite positive deadline")
    if args.target is not None and not math.isfinite(args.target):
        p.error("expected finite target")
    if args.weak and args.case != "factor":
        p.error("--weak requires factor")
    gpu = args.device == "cuda"
    if gpu and (args.case in ("cut", "layout") or not torch.cuda.is_available()):
        p.error("CUDA unavailable or CPU-only generator, use --device cpu")
    torch.set_num_threads(1)
    native = all(find_spec("torchising._"+k) for k in ("native", "breakout"))
    if args.case == "cut" and not native:
        p.error("cut requires native and breakout extensions, rebuild with C/C++")
    maximize = args.case in ("layout", "cut")
    if not native and args.case == "dense" and not gpu:
        import sys
        print("Native modules missing, check the reported CPU backend", file=sys.stderr)
    print(json.dumps(dict(kind="environment", **vars(args), python=platform.python_version(),
                          arch=platform.machine(), torch=torch.__version__, numpy=np.__version__,
                          torchising=version("torchising"), threads=torch.get_num_threads(),
                          native_and_breakout=native, maximize=maximize,
                          gpu=torch.cuda.get_device_name() if gpu else None)))
    failed = False
    for pair in range(args.pairs):
        seed = args.seed + pair
        info = {"generator": "weak" if args.weak else args.case}
        make = {"cut": cut, "dense": dense, "factor": factor, "layout": layout}[args.case]
        names, run = make(np.random.default_rng(seed), seed, args.device, info)
        shared = info.copy()
        for order, name in enumerate(names[::-1] if pair % 2 else names):
            info.clear()
            info.update(shared)
            row = dict(kind="trial", method=name, seed=seed, order=order, first_pair=pair == 0)
            if gpu:
                torch.cuda.synchronize()
            start = perf_counter()
            try:
                value = run(name)
                if gpu:
                    torch.cuda.synchronize()
                ms = 1000*(perf_counter()-start)
                timely = args.ms is None or ms <= args.ms
                row.update(ms=ms, score=value, status="ok" if timely else "late")
                if args.target is not None:
                    meets = value >= args.target if maximize else value <= args.target
                    row.update(quality=meets, hit=timely and meets)
            except Exception as exc:
                failed = True
                row.update(ms=1000*(perf_counter()-start), status="error",
                           error=type(exc).__name__, message=str(exc))
                if args.target is not None:
                    row["hit"] = False
            print(json.dumps({**row, **info}, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
