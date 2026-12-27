"""Small synthetic, paired, one-call checks on an installed TorchIsing."""
import argparse
from importlib.metadata import version
from importlib.util import find_spec
import json
import math
import platform
import sys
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


def _snapshot(info, x, value):
    if info is not None and info.get("_capture"):
        # Own the checked host bits before solver teardown. Encode after timing.
        info["_solution"] = x.astype(np.uint8, copy=True)
    return value


def checked(result, n, evaluate, *, integer=False, info=None):
    x = result.best_solution.detach().cpu().numpy()
    if x.shape != (n,) or not np.isin(x, [0, 1]).all():
        raise ValueError("invalid binary solution")
    value = float(evaluate(x.astype(float)))
    reported = float(result.best_energy)
    matches = value == reported if integer else math.isclose(
        value, reported, rel_tol=1e-11, abs_tol=1e-9
    )
    if not math.isfinite(value) or not matches:
        raise ValueError("original objective mismatch")
    return _snapshot(info, x, value)


def load_cut(path):
    """Read a user-owned integer COO graph without deserializing objects."""
    with np.load(path, allow_pickle=False) as data:
        n, i, j, w = (data[key] for key in ("n", "i", "j", "w"))
    if n.ndim or n.dtype.kind not in "iu" or not 1 <= int(n) <= 1_000_000:
        raise ValueError("expected integer vertex count in 1..1000000")
    n = int(n)
    if (not 1 <= w.size <= 2_000_000
            or any(a.shape != (w.size,) or a.dtype.kind not in "iu" for a in (i, j, w))
            or min(int(i.min()), int(j.min())) < 0
            or max(int(i.max()), int(j.max())) >= n):
        raise ValueError("expected matching integer vectors and zero-based endpoints")
    # Bound the sum of absolute converted QUBO terms by 2**53.
    if sum(abs(int(v)) for v in w) > 2**51:
        raise ValueError("excess integer weight mass")
    i, j, w = (a.astype(np.int64) for a in (i, j, w))
    keys = np.minimum(i, j)*n + np.maximum(i, j)
    if (i == j).any() or len(np.unique(keys)) != len(i):
        raise ValueError("expected unique undirected edges and no loops")
    return n, i, j, w


def cut(rng, seed, device, info, graph=None):
    if graph is None:
        n = 256
        i, j = np.triu_indices(n, 1)
        edges = rng.choice(len(i), 4*n, replace=False)
        i, j = i[edges], j[edges]
        w = rng.choice([-4, -1, 1, 4], len(i))
    else:
        n, i, j, w = graph
        info.update(generator="local", vertices=n, edges=len(w))

    def run(name):
        linear = np.zeros(n)
        np.add.at(linear, i, w)
        np.add.at(linear, j, w)
        with prepare_sparse((i, j), -2*w, linear=linear, maximize=True, strategy=name) as job:
            return checked(job.step(seed), n, lambda x: w[x[i] != x[j]].sum(), integer=True, info=info)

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
        return checked(result, n, lambda x: x @ a @ x + 0.25, info=info)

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
        return checked(result, n, evaluate, info=info)

    return tuple(methods), run


def _layout_training_seed(seed):
    # Demand uses the parent. The paired optimizers already use children 0 and 1.
    return np.random.SeedSequence(seed, spawn_key=(2,))


def layout(rng, seed, device, info):
    coords = np.indices((4, 4)).reshape(2, -1).T
    kernel = np.exp(-((coords[:, None] - coords)**2).sum(2) / 2)

    def field(demand):
        return lambda x: (demand * (1 - np.exp(-x @ kernel))).mean() - 0.55*x.mean()

    sources = [field(rng.uniform(.85, 1.15, 16)) for _ in range(3)]
    demand = rng.uniform(.85, 1.15, 16)
    target = field(demand)
    training_seed = _layout_training_seed(seed)
    info["generator"] = "layout-v2"
    start = perf_counter()
    prior, calls = train_guarded_layout(sources, 4, random_masks=128, seed=training_seed)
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
        return _snapshot(info, x, float(value))

    return ("beam", "guard"), run


def _trial(run, name, gpu, args, maximize):
    if gpu:
        setup = perf_counter()
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        except Exception as exc:
            return dict(status="device_error", stage="prepare",
                        error=type(exc).__name__, message=str(exc),
                        prepare_ms=1000 * (perf_counter() - setup))

    row = {}
    start = perf_counter()
    try:
        value = run(name)
    except Exception as exc:
        row.update(status="error", error=type(exc).__name__, message=str(exc))
    if gpu:
        submitted = perf_counter()
        try:
            torch.cuda.synchronize()
        except Exception as exc:
            end = perf_counter()
            row.update(status="device_error", stage="synchronize",
                       sync_error=type(exc).__name__, sync_message=str(exc),
                       run_ms=1000 * (submitted - start), sync_ms=1000 * (end - submitted),
                       ms=1000 * (end - start))
            return row
    ms = 1000 * (perf_counter() - start)
    row["ms"] = ms
    if gpu:
        try:
            row["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        except Exception as exc:
            row.update(status="device_error", stage="memory",
                       memory_error=type(exc).__name__, memory_message=str(exc))
            return row
    if "error" in row:
        if args.target is not None:
            row["hit"] = False
        return row
    timely = args.ms is None or ms <= args.ms
    row.update(score=value, status="ok" if timely else "late")
    if args.target is not None:
        meets = value >= args.target if maximize else value <= args.target
        row.update(quality=meets, hit=timely and meets)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["cut", "dense", "factor", "layout"])
    p.add_argument("--device", required=True, choices=["cpu", "cuda"])
    p.add_argument("--graph", help="local integer cut NPZ with n, i, j, w")
    p.add_argument("--weak", action="store_true", help="weak-field factor generator")
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--ms", type=float)
    p.add_argument("--target", type=float)
    p.add_argument("--save-bits", action="store_true",
                   help="include checked synthetic solutions in stdout JSONL")
    args = p.parse_args()
    capture = vars(args).pop("save_bits")
    if capture and args.graph is not None:
        p.error("--save-bits is limited to synthetic inputs")
    if args.pairs < 1 or args.seed < 0 or args.seed + args.pairs > 2**63:
        p.error("invalid seed range or pair count")
    if args.ms is not None and not 0 < args.ms < math.inf:
        p.error("expected finite positive deadline")
    if args.target is not None and not math.isfinite(args.target):
        p.error("expected finite target")
    if args.weak and args.case != "factor":
        p.error("--weak requires factor")
    graph = None
    if args.graph is not None:
        if args.case != "cut":
            p.error("--graph requires cut")
        try:
            graph = load_cut(args.graph)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(str(exc))
        args.graph = "local"  # do not record a user path
    gpu = args.device == "cuda"
    if gpu and (args.case in ("cut", "layout") or not torch.cuda.is_available()):
        p.error("CUDA unavailable or CPU-only generator, use --device cpu")
    torch.set_num_threads(1)
    native = all(find_spec("torchising._"+k) for k in ("native", "breakout"))
    if args.case == "cut" and not native:
        p.error("cut requires native and breakout extensions, rebuild with C/C++")
    maximize = args.case in ("layout", "cut")
    if not native and args.case == "dense" and not gpu:
        print("Native modules missing, check the reported CPU backend", file=sys.stderr)
    archive = {"bits_format": "synthetic-v1"} if capture else {}
    if args.case == "layout":
        archive["layout_stream"] = "mask-child-2"
    print(json.dumps(dict(kind="environment", **vars(args), **archive, python=platform.python_version(),
                          arch=platform.machine(), torch=torch.__version__, numpy=np.__version__,
                          torchising=version("torchising"), threads=torch.get_num_threads(),
                          native_and_breakout=native, maximize=maximize,
                          gpu=torch.cuda.get_device_name() if gpu else None)))
    failed = aborted = False
    for pair in range(args.pairs):
        seed = args.seed + pair
        if aborted:
            # CUDA cases have fixed arm names across seeds. Do not generate
            # any more inputs or touch the device after a failed drain.
            for order, name in enumerate(names[::-1] if pair % 2 else names):
                print(json.dumps(dict(kind="trial", method=name, seed=seed, order=order,
                                      first_pair=False, status="not_run",
                                      reason="previous device error")), flush=True)
            continue
        info = {"generator": "weak" if args.weak else args.case}
        make = {"cut": cut, "dense": dense, "factor": factor, "layout": layout}[args.case]
        options = {} if graph is None else {"graph": graph}
        names, run = make(np.random.default_rng(seed), seed, args.device, info, **options)
        shared = info.copy()
        for order, name in enumerate(names[::-1] if pair % 2 else names):
            info.clear()
            info.update(shared)
            row = dict(kind="trial", method=name, seed=seed, order=order, first_pair=pair == 0)
            if aborted:
                if capture:
                    info.clear()
                row.update(status="not_run", reason="previous device error")
            else:
                if capture:
                    info["_capture"] = True
                row.update(_trial(run, name, gpu, args, maximize))
                if capture:
                    info.pop("_capture")
                    x = info.pop("_solution", None)
                    if row["status"] in ("ok", "late"):
                        row.update(nbits=len(x), bits=np.packbits(x, bitorder="big").tobytes().hex())
                aborted = row["status"] == "device_error"
                failed |= aborted or row["status"] == "error"
                if sys.platform == "linux":
                    import resource
                    row["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            print(json.dumps({**row, **info}, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
