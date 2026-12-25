"""Separate FP32 rounding, accumulated drift, trajectory divergence and scaling.

trace   follow one FP32 trajectory and recompute every gain in FP64
free    let FP32 and FP64 run apart from the same start, proposals and thresholds
scale   multiply objectives by 0.1, 1 and 10 and score them unscaled
sparse  the same scales on the sparse solvers, with certificates reported apart
device  compare Metal or CUDA answers with the local native CPU kernel
"""

import argparse, ctypes, json, os, subprocess, sysconfig, tempfile
from functools import cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
import torchising as ti
from torchising.dispatch import cpu as kernel
from .unseen import panel

SIZES = (128, 512)
SHAPES = [("dense", 0), ("fm", 8), ("fm", 64)]
STEPS = (2_000, 20_000, 200_000)
SCALES = (0.1, 1.0, 10.0)
REPLICAS = 16


def problem(kind, n, k, values, seed):
    """Original FP64 inputs (A, w). Dense problems have w=None. All are minimized.

    "hot" is the float problem with its objective scaled by 0.01. Many more moves
    are accepted under the fixed temperatures, which stresses accumulated drift.
    """
    if values == "hot":
        A, w = problem(kind, n, k, "float", seed)
        return (A * 0.01, None) if w is None else (A * 0.1, w * 0.01)
    g = np.random.default_rng([n, k, values == "float", seed])
    if kind == "dense":
        q = g.normal(size=(n, n)) if values == "float" else g.integers(-3, 4, (n, n))
        return q.astype(float), None
    if values == "float":
        return g.normal(size=(n, k)), g.normal(size=n)
    return g.integers(-2, 3, (n, k)).astype(float), g.integers(-2, 3, n).astype(float)


def objective(A, w, x):
    """Score rows of x in FP64 against the original inputs."""
    x = np.asarray(x, float)
    if w is None:
        return ((x @ A) * x).sum(-1)
    return x @ w + 0.5 * (((x @ A) ** 2).sum(-1) - x @ (A * A).sum(1))


def prepared(A, w, dtype):
    """Inputs as the public solver prepares them, in the given dtype."""
    a = torch.as_tensor(A, dtype=dtype)
    if w is None:
        a = (a + a.mT).mul_(0.5)
        return a.contiguous(), a.diagonal().contiguous()
    return a, torch.as_tensor(w, dtype=dtype)


def streams(seed, r, n, s):
    """The start, proposals and thresholds the public solver draws in FP32."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(2, (1, r, n), generator=g, dtype=torch.uint8)[0]
    ids = torch.randint(n, (1, r, s), generator=g, dtype=torch.int32)[0]
    u = torch.rand((1, r, s), generator=g, dtype=torch.float32)[0]
    return x, ids, u, torch.logspace(0, -3, s, dtype=torch.float32)


def anneal(a, w, low, draws, dtype):
    """Run the shipped CPU kernel on explicit streams. Returns states and moves."""
    x, ids, u, temp = draws
    a, w, u, temp = (t.to(dtype).contiguous() for t in (a, w, u, temp))
    x = x.to(dtype)
    z = (x @ a).contiguous()
    ids = ids.clone()
    r, s = ids.shape
    counts = torch.zeros(r, dtype=torch.int32)
    args = (x, z, a, w, ids, u, temp, counts)
    n, k = a.shape
    kernel(dtype)(*(t.data_ptr() for t in args), n, k, r, s, -1, int(low), r)
    return x.numpy().astype(np.uint8), counts.numpy()


@cache
def tracer():
    folder = Path(tempfile.mkdtemp(prefix="torchising-trace-"))
    lib = folder / "trace.so"
    cc = os.environ.get("CC", sysconfig.get_config_var("CC") or "cc").split()[0]
    source = Path(__file__).with_name("precision.c")
    subprocess.run(
        [cc, "-O3", "-fPIC", "-shared", str(source), "-o", str(lib), "-lm"], check=True
    )
    fn = ctypes.CDLL(str(lib)).trace
    fn.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 5 + [ctypes.c_void_p] * 3
    fn.restype = ctypes.c_int
    return fn


def follow(A, w, seed, steps):
    """Trace replica zero and check it against the kernel and the public API."""
    low = w is not None
    n = len(A)
    a32, w32 = prepared(A, w, torch.float32)
    a64, w64 = prepared(A, w, torch.float64)
    draws = streams(seed, 1, n, steps)
    x, ids, u, temp = draws
    state = x.float().contiguous()
    z = (state @ a32).contiguous()
    ids = ids.clone()
    gains = np.empty((steps, 4))
    flags = np.empty(steps, np.uint8)
    info = np.empty(4)
    tensors = (state, z, a32, w32, a32.double(), w32.double(), a64, w64, ids, u, temp)
    moves = tracer()(
        *(t.data_ptr() for t in tensors),
        n, a32.shape[1], steps, -1, int(low),
        *(v.ctypes.data for v in (gains, flags, info)),
    )  # fmt: skip
    assert moves >= 0
    traced = state.numpy().astype(np.uint8)
    direct, counts = anneal(a32, w32, low, draws, torch.float32)
    solver = ti.SimulatedAnnealing("cpu", 1, steps, seed, "native")
    api = solver.solve_low_rank(A, w) if low else solver.solve(A)
    assert moves == counts[0] == api.accepted_moves
    assert np.array_equal(traced, direct)
    assert np.array_equal(traced, api.solutions.numpy().astype(np.uint8))
    return gains, flags, info, temp.numpy().astype(float), traced[0], moves


def quantiles(v):
    return [float(q) for q in np.quantile(np.abs(v), [0.5, 0.99, 1])]


def trace_row(task):
    kind, n, k, values, steps, seed = task
    A, w = problem(kind, n, k, values, seed)
    gains, flags, info, temp, x, moves = follow(A, w, seed, steps)
    fast, clean, rounded, original = gains.T
    parts = dict(
        total=fast - original,
        step=clean - rounded,
        drift=fast - clean,
        inputs=rounded - original,
    )
    row = dict(kind=kind, n=n, k=k, values=values, steps=steps, seed=seed)
    row |= dict(accepted=moves, verified=True)
    # Quantiles are the median, 99th percentile and maximum absolute error.
    row["error"] = {p: quantiles(e) for p, e in parts.items()}
    row["error_over_temp"] = {p: quantiles(e / temp) for p, e in parts.items()}
    tenth = steps // 10
    row["drift_first_last_tenth"] = [
        float(np.abs(parts["drift"][s]).max()) for s in (slice(tenth), slice(-tenth, None))
    ]
    for bit, name in enumerate(("step_and_drift", "rounded", "original")):
        if name != "step_and_drift":
            wrong = np.flatnonzero(flags >> bit & 1)
            row[f"disagree_{name}"] = len(wrong)
            row[f"first_{name}"] = int(wrong[0]) if len(wrong) else None
        else:
            row["disagree_drift_only"] = int((flags & 1).sum())
    # A zero gain is always accepted, so a sign flip near zero changes a choice.
    row["disagree_sign"] = int((((fast >= 0) != (original >= 0)) & (flags >> 2 & 1)).sum())
    row["final_projection_drift"] = float(info[0])
    row["incumbent_regret"] = float(info[1] - info[2])
    row["score_drift"] = float(info[3] - info[2])
    row["energy"] = float(objective(A, w, x))
    row["bits"] = np.packbits(x).tobytes().hex()
    return row


def pick(A, w, states):
    """FP64 energies, plus the winner after FP32 rescoring as the API does it."""
    a, linear = prepared(A, w, torch.float32)
    y = torch.as_tensor(states, dtype=torch.float32)
    if w is None:
        e = ((y @ a) * y).sum(-1)
    else:
        e = 0.5 * ((y @ a).square().sum(-1) - (y * a.square().sum(-1)).sum(-1))
        e = e + (y * linear).sum(-1)
    exact = objective(A, w, states)
    return exact, float(exact[int(e.argmin())])


def free_row(task):
    kind, n, k, values, steps, seed = task
    A, w = problem(kind, n, k, values, seed)
    low = w is not None
    draws = streams(seed, REPLICAS, n, steps)
    a32, w32 = prepared(A, w, torch.float32)
    a64, w64 = prepared(A, w, torch.float64)
    row = dict(kind=kind, n=n, k=k, values=values, steps=steps, seed=seed)
    runs = dict(
        fp32=(a32, w32, draws, torch.float32),
        fp64_rounded=(a32.double(), w32.double(), draws, torch.float64),
        fp64=(a64, w64, draws, torch.float64),
        fp64_reseeded=(a64, w64, streams(seed + 10_000, REPLICAS, n, steps), torch.float64),
    )
    states = {}
    for name, (a, linear, d, dtype) in runs.items():
        states[name], moves = anneal(a, linear, low, d, dtype)
        exact = objective(A, w, states[name])
        row[name] = dict(best=float(exact.min()), mean=float(exact.mean()))
        row[name]["accepted"] = int(moves.sum())
    row["fp32"]["returned"] = pick(A, w, states["fp32"])[1]
    row["same_replicas"] = int((states["fp32"] == states["fp64"]).all(1).sum())
    row["bits"] = np.packbits(states["fp32"]).tobytes().hex()
    row["bits64"] = np.packbits(states["fp64"]).tobytes().hex()
    return row


def scale_row(task):
    kind, n, k, values, steps, seed = task
    A, w = problem(kind, n, k, values, seed)
    row = dict(kind=kind, n=n, k=k, values=values, steps=steps, seed=seed)
    for c in SCALES:
        # Scaling the FM objective by c scales factors by sqrt(c).
        B = A * c if w is None else A * np.sqrt(c)
        for name, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            a, linear = prepared(B, None if w is None else w * c, dtype)
            draws = streams(seed, REPLICAS, n, steps)
            x, moves = anneal(a, linear, w is not None, draws, dtype)
            exact = objective(A, w, x)
            row[f"{name}@{c:g}"] = dict(
                best=float(exact.min()), mean=float(exact.mean()), accepted=int(moves.sum())
            )
    return row


def sparse_problems():
    """Frustrated and consistent graphs with integer weights, plus float weights."""
    for case in panel("precision-sparse", ("sparse", "ea", "float"), 2):
        if len(case[1]) >= 100:
            yield case[0], case[1], case[2], case[3]
    for n in (144, 576):
        name, b, (i, j, v), _, _ = next(
            c for c in panel("precision-sparse", ("ea",), 1) if len(c[1]) == n
        )
        # Every bond follows hidden signs, so a certificate exists.
        s = np.random.default_rng(n).choice([-1, 1], n)
        w = -(s[i] * s[j])
        b = (np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)).astype(float)

        def check(x, i=i, j=j, w=w):
            return int(w[x[i] != x[j]].sum())

        yield f"consistent-{n}", b, (i, j, -2.0 * w), check


def sparse_row(task):
    name, seed = task
    _, b, (i, j, v), check = next(c for c in sparse_problems() if c[0] == name)
    row = dict(case=name, n=len(b), seed=seed)
    for mode in ("hybrid", "colored"):
        for c in SCALES:
            out = ti.solve_sparse(
                (i, j), v * c, linear=b * c, maximize=True, seed=seed, mode=mode, device="cpu"
            )
            x = out.best_solution.numpy().astype(np.uint8)
            row[f"{mode}@{c:g}"] = dict(
                score=check(x),
                certified=bool(out.solver_metadata.get("parity_certificate", False)),
            )
    return row


def device_row(task, device):
    kind, n, k, values, steps, seed = task
    A, w = problem(kind, n, k, values, seed)
    row = dict(kind=kind, n=n, k=k, values=values, steps=steps, seed=seed)
    states = {}
    for dev in ("cpu", device):
        solver = ti.SimulatedAnnealing(dev, REPLICAS, steps, seed)
        out = solver.solve(A) if w is None else solver.solve_low_rank(A, w)
        x = out.solutions.cpu().numpy().astype(np.uint8)
        exact = objective(A, w, x)
        states[dev] = sorted(map(bytes, x))
        row[dev] = dict(
            backend=out.solver_metadata["backend"],
            returned=float(exact[0]),
            best=float(exact.min()),
            mean=float(exact.mean()),
            accepted=out.accepted_moves,
        )
    row["same_replicas"] = sum(a == b for a, b in zip(states["cpu"], states[device]))
    return row


def grid(steps, seeds, values=("float", "integer")):
    return [
        (kind, n, k, v, s, seed)
        for s in sorted(steps, reverse=True)
        for kind, k in sorted(SHAPES, key=lambda t: -t[1])
        for n in sorted(SIZES, reverse=True)
        for v in values
        for seed in seeds
    ]


def quiet():
    torch.set_num_threads(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["trace", "free", "scale", "sparse", "device"])
    p.add_argument("--device", choices=["mps", "cuda"])
    p.add_argument("--steps", type=int, nargs="+", default=STEPS)
    p.add_argument("--seeds", type=int, nargs="+", default=range(10))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--one", nargs=4, metavar=("KIND", "N", "K", "VALUES"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.command == "sparse":
        tasks = [(c[0], s) for c in sparse_problems() for s in a.seeds]
    elif a.one:
        kind, n, k, values = a.one
        tasks = [(kind, int(n), int(k), values, t, s) for t in a.steps for s in a.seeds]
    else:
        tasks = grid(a.steps, a.seeds)
        if a.command != "scale" and max(STEPS) in a.steps:
            tasks += grid([max(STEPS)], a.seeds, ["hot"])
    quiet()
    if a.command == "device":
        rows = (device_row(t, a.device) for t in tasks)
    else:
        fn = dict(trace=trace_row, free=free_row, scale=scale_row, sparse=sparse_row)
        pool = get_context("spawn").Pool(a.workers, quiet)
        rows = pool.imap(fn[a.command], tasks)
    lines = []
    for row in rows:
        lines.append(json.dumps(row))
        if not a.out:
            print(json.dumps(row, indent=1))
    if a.out:
        a.out.write_text("\n".join(lines) + "\n")
        print(a.command, len(lines), "rows")
