"""Standalone installed-wheel checks. See README.md for modes and limits."""

import argparse
import importlib.metadata as md
import importlib.util
import itertools
import json
import math
import os
import sys
import time
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["cpu", "cuda", "cupy", "memory"], default="cpu")
parser.add_argument(
    "--suite",
    choices=["all", "core", "routes", "dense", "geometry", "scaled"],
    default="all",
)
parser.add_argument("--require-native", action="store_true")
args = parser.parse_args()
gpu = args.mode != "cpu"
if not gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
report = {"mode": args.mode, "suite": args.suite, "checks": {}, "versions": {}}


class Failure(Exception):
    pass


def need(ok, reason):
    if not ok:
        raise Failure(reason)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise Failure("invalid input accepted")


def setup():
    global t, np
    import numpy as np
    import torch as t
    import torchising as ti

    t.set_num_threads(1)
    need(not sys.flags.optimize, "disable Python optimization")
    dist = md.distribution("torchising")
    need(
        Path(ti.__file__).resolve()
        == Path(dist.locate_file("torchising/__init__.py")).resolve(),
        "wheel shadowed or editable",
    )
    report["versions"].update(
        torch=t.__version__, numpy=np.__version__, torchising=dist.version
    )
    native = {
        n: importlib.util.find_spec("torchising._" + n) is not None
        for n in ["native", "breakout", "structure", "flow", "opening", "sprint", "dense_bins", "flash"]
    }
    report["native"] = native
    if args.require_native:
        need(all(native.values()), "native extensions missing")
        for name in native:
            importlib.import_module("torchising._" + name)
    if gpu:
        need(args.suite != "geometry", "geometry is CPU only")
        need(
            t.cuda.is_available() and t.cuda.device_count() == 1,
            "expose exactly one CUDA device",
        )
        if args.mode == "cupy":
            import cupy

            report["versions"]["cupy"] = cupy.__version__
            need(cupy.cuda.runtime.getDeviceCount() == 1, "CuPy device mismatch")
        else:
            import triton

            report["versions"]["triton"] = triton.__version__
            need(t.cuda.get_device_capability()[0] >= 8, "SM80 required")
        t.cuda.synchronize()
    if args.mode in ("cupy", "memory"):
        need(args.suite == "all", "suite not applicable")


def fm_and_proof():
    from torchising.low_rank_bound import solve_low_rank_bound as bound
    from torchising.low_rank_bound import verify_low_rank_bound as verify
    from torchising.recommend import solve
    from torchising.sparse_flow import solve_sparse_flow, verify_sparse_flow

    a = 400000.5
    v = [[a, 1, -a], [a, 1 + 2**-16, a]]
    w = [-900000.0, -2.0]

    def energy(x):
        return sum(F(c) * k for c, k in zip(w, x)) + x[0] * x[1] * sum(
            F(p) * F(q) for p, q in zip(*v)
        )

    for residual in [0, -(2**-17), 2**-17]:
        off = 900001.0 - 2**-16 + residual
        opt = min(energy(x) for x in itertools.product(range(2), repeat=2)) + F(off)
        r = solve(V=v, linear=w, device="cpu", warm_start=[1, 1], offset=off)
        need(
            energy(r.best_solution.tolist()) + F(off)
            == opt
            == residual
            == r.best_energy.item(),
            "FM residual",
        )
        c = bound(v, w, offset=off)
        need(c.optimal and c.upper == opt and verify(v, w, c, offset=off), "FM proof")
        need(
            not verify(v, w, replace(c, upper=c.upper + 1), offset=off),
            "corrupt FM proof",
        )
    for scalar in [np.array, t.tensor]:
        reject(
            lambda scalar=scalar: bound(
                [[2**27], [2**27]],
                [scalar(-(2**53) - 1), float(-(2**53))],
                warm_start=[0, 1],
                rounds=0,
                polish=0,
            )
        )
    d = {"indices": ([], []), "values": [], "linear": [-1]}
    for field in ["solutions", "energies"]:
        r = solve_sparse_flow(**d)
        need(verify_sparse_flow(r, **d) == -1, "flow objective")
        setattr(r, field, getattr(r, field).clone().zero_())
        reject(lambda r=r, d=d: verify_sparse_flow(r, **d))
    if report["native"]["flow"]:
        d = {"indices": ([0], [1]), "values": [4], "linear": [-1, -2], "maximize": True}
        r = solve_sparse_flow(**d)
        need(verify_sparse_flow(r, **d) == 1, "flow score")
        r.solver_metadata["flows"][0][0] = [1, 1, 1]
        reject(lambda: verify_sparse_flow(r, **d))
    return {"edge_flow": report["native"]["flow"]}


def rank4():
    from torchising.low_rank_search import solve_low_rank_search

    dev = args.mode
    backend = "triton" if gpu else "torch"
    d = 2**-13
    v = t.zeros(1, 8, 4, dtype=t.double)
    v[0, 2, 0], v[0, 2, 2], v[0, 3, 0], v[0, 3, 2] = 1 + d, 1, 1 - d, -1
    w = t.tensor([[-8.0, 3 * 2**-27, 2**-25, 2**-27, 0, 0, 0, 0]], dtype=t.double)
    warm = t.tensor([[[0.0, 1, 1, 1, 0, 0, 0, 0]]])

    def run(a, b, x, seed, steps):
        r = solve_low_rank_search(
            a,
            b,
            device=dev,
            backend=backend,
            seed=seed,
            steps=steps,
            init_rounds=0,
            num_replicas=x.shape[1],
            warm_start=x,
            strategy="guided",
        )
        need(
            r.solver_metadata["backend"] == backend and r.solutions.device.type == dev,
            "unexpected rank4 backend",
        )
        bits = r.solutions.cpu().double()
        need(
            bits.shape == x.shape and ((bits == 0) | (bits == 1)).all(),
            "rank4 candidate domain",
        )

        def cost(y):
            z = y[..., None] * a[:, None]
            return (z[:, :, 1:] * z[:, :, :-1].cumsum(2)).sum((2, 3)) + (
                y * b[:, None]
            ).sum(2)

        e = cost(bits)
        need(t.equal(e, r.energies.cpu()) and (e.diff() >= 0).all(), "rank4 energies")
        need(
            t.equal(bits[:, 0], r.best_solution.cpu())
            and t.equal(e[:, 0], r.best_energy.cpu())
            and (e[:, 0] <= cost(x).amin(1)).all(),
            "rank4 warm/best",
        )
        return bits

    first = run(v, w, warm, 5, 1)
    if gpu:
        need(first.tolist() == [[[1.0, 1, 0, 1, 0, 0, 0, 0]]], "near-tie move")
    gen = t.Generator().manual_seed(781)
    n = 1024 if gpu else 24
    a = t.randint(-16, 17, (2, n, 4), generator=gen).double() / 16
    b = t.randint(-8, 9, (2, n), generator=gen).double() / 16
    x = t.randint(2, (2, 8, n), generator=gen).float()
    need(t.equal(run(a, b, x, 29, 2 * n), run(a, b, x, 29, 2 * n)), "rank4 replay")
    return backend


def sparse():
    from torchising.sparse_anytime import SparseAnytime

    reject(lambda: SparseAnytime(([0], [0]), [1.0], linear=[1.0]))
    edges = report["native"]["breakout"] and report["native"]["native"]
    for sign in [-1, 1]:
        weights = [-2.0, 3.0, -0.5] if edges else []
        with SparseAnytime(
            ([0, 1, 0][: len(weights)], [1, 0, 1][: len(weights)]),
            weights,
            linear=[sign * 1e16, sign * 1.0, 0.0],
            maximize=sign > 0,
            offset=-sign * 1e16,
        ) as job:
            last = -math.inf
            for seed in (2**63 - 1, 0, 3):
                r = job.step(seed)
                a, b, _c = r.best_solution.tolist()
                y = math.fsum(
                    [
                        -sign * 1e16,
                        sign * 1e16 * a,
                        sign * b,
                        *(z * a * b for z in weights),
                    ]
                )
                need(
                    y == r.best_energy.item() and sign * y >= last and a == b == 1,
                    "sparse score or state",
                )
                last = sign * y
                r.best_solution.fill_(9)
    return {"parallel_native": edges}


CASES = [
    ([1, 1, 1, 1, 2], [1e16, 1.0, -1e16, 4.0, 2.0]),
    ([1, 1, 1, 1, 2, 3], [1e16, 1.0, -1e16, 0.0, 2.0, 1.0]),
    ([1, 2, 1, 1, 2], [1e16, 1.0, -1e16, 4.0, 2.0]),
]


def cuts():
    from torchising.cut_valley import ValleyCut, _score

    for j, w in CASES:
        raw = np.zeros(len(j), dtype=np.int32), np.array(j), np.array(w)

        def cost(x, j=j, w=w):
            return math.fsum(c for k, c in zip(j, w) if x[0] != x[k])

        pool = list(itertools.product([0, 1], repeat=5))
        if not gpu:
            for x in pool:
                need(_score(raw, np.array(x)) == cost(x), "parallel cut residual")
            from torchising._sparse_score import cut_proposals

            folded = cut_proposals(*raw)
            for x in pool:
                need(
                    math.fsum(c for k, c in zip(j, folded) if x[0] != x[k]) == cost(x),
                    "parallel folding",
                )
        else:
            job = ValleyCut(raw[:2], w, n=5)
            need(job.rank.is_cuda, "cut not on CUDA")
            with patch("torchising.cut_valley._verify", side_effect=ArithmeticError):
                try:
                    job.step(0)
                except ArithmeticError:
                    pass
                else:
                    raise Failure("missing verification")
            need(
                not job.complete and not job.pool and job.turn == 0,
                "failed step committed",
            )
            for seed in [0, 2**32]:
                r = job.step(seed)
                need(
                    job.complete
                    and cost(r.best_solution.tolist())
                    == r.best_energy.item()
                    == max(map(cost, pool)),
                    "cut replay",
                )
                r.best_solution.fill_(0)


def rollback():
    # Exercise the real public commit boundary with a failing host proposal.
    from torchising.cut_valley import ValleyCut

    job = object.__new__(ValleyCut)
    job.n = 3
    job.pool = []
    job.stats = {}
    job.paths = job.boundary = None
    job.turn = job.stall = 0
    job.raw = np.array([0, 1]), np.array([1, 2]), np.array([1.0, -2.0])
    bits = np.array([[0, 1, 1], [0, 0, 0]], dtype=np.uint8)
    with patch.object(ValleyCut, "_advance", return_value=(bits, [1.0, 42.0])):
        try:
            job.step(0)
        except ArithmeticError:
            pass
        else:
            raise Failure("bad batch accepted")
    need(
        not job.pool and job.turn == job.stall == 0 and not job.stats,
        "partial cut committed",
    )


def grouping():
    # Policy-only CPU test. Do not present this as a GPU result.
    from torchising.low_rank_portfolio import PreparedPortfolio
    from torchising.low_rank_radial import PreparedRadial

    for cls in [PreparedRadial, PreparedPortfolio]:
        job = cls(t.zeros(2, 512, 24), t.ones(2, 512), device="cpu")
        job.plan = ["active", "radial"]
        job._refine = False
        with patch.object(
            job, "_initial", side_effect=lambda ids, v, w, old, seed: old[:, None]
        ) as spy:
            job.step()
        need(
            [c.args[0] for c in spy.call_args_list] == [[0], [1]],
            "active/radial coalesced",
        )


def panel():
    from torchising import low_rank_adaptive as ad
    from torchising.low_rank_portfolio import PreparedPortfolio
    from torchising.low_rank_radial import PreparedRadial

    v = (
        t.randn(2, 512, 24, generator=t.Generator().manual_seed(0), dtype=t.double)
        / 24**0.5
    )
    v[1, ::10] *= 4
    v = (v * 2**18).round() / 2**18
    b = t.ones(2, 512, dtype=t.double)
    b[0] = 0.01 - 0.5 * ((v[0] * v[0].sum(0)).sum(1) - v[0].square().sum(1))
    b = (b * 2**16).round() / 2**16

    def scores(x):
        a = (v * 2**18).long() * x.long()[:, :, None]
        return (
            (a[:, 1:] * a[:, :-1].cumsum(1)).sum((1, 2))
            + ((b * 2**16).long() * x.long()).sum(1) * 2**20
        ).tolist()

    routes = {}
    for cls in (PreparedRadial, PreparedPortfolio):
        warm = (b < 0).int()
        last = scores(warm)
        job = cls(
            v, b, device=args.mode, warm_start=warm, offset=[-2.0, 2**60], seed=19
        )
        for step in range(2):
            with patch.object(
                ad, "solve_low_rank_active", wraps=ad.solve_low_rank_active
            ) as active:
                r = job.step()
            m = r.solver_metadata
            need(t.device(m["device"]).type == args.mode, "unexpected panel device")
            if not step:
                routes[cls.__name__] = m["routes"]
                if gpu:
                    need(
                        m["routes"] == ["active", "radial"]
                        and active.call_count == 1
                        and t.equal(active.call_args.args[0].cpu(), v[:1]),
                        "active group hijacked",
                    )
                    need(
                        "full-space guided" in m["proposal_paths"],
                        "missing guided proposal",
                    )
                    if cls is PreparedPortfolio:
                        need(m["search_race"], "no CUDA race")
            x = r.best_solution
            need(x.shape == b.shape and ((x == 0) | (x == 1)).all(), "FM domain")
            raw = scores(x)
            need(all(y <= z for y, z in zip(raw, last)), "FM incumbent regressed")
            need(
                [float(F(y, 2**36) + F(c)) for y, c in zip(raw, [-2.0, 2**60])]
                == r.best_energy.tolist(),
                "FM row order or score",
            )
            last = raw
            x.fill_(8)
            r.best_energy.zero_()
    return routes


def dense():
    for sign in [-1, 1]:
        q = t.diag(t.tensor([sign * 1e16, sign], dtype=t.double))
        bias = -sign * 1e16
        if gpu:
            from torchising.dense_anytime import DenseAnytime

            job = DenseAnytime(q, offset=bias, maximize=sign > 0)
            need(job.model.weight.is_cuda, "dense not on CUDA")
            it = job.run(seed=27, warm_start=[1, 1])
            t.cuda.synchronize()
            q.zero_()
            for _ in range(3):
                x, e = next(it)
                need(x.tolist() == [1, 1] and e == sign, "dense checkpoint")
                x.zero_()
        else:
            from torchising._dense_exact import ExactDense

            obj = ExactDense(q, None, t.tensor(bias, dtype=t.double))
            x, key = obj.best(t.tensor([[1, 0], [1, 1], [0, 0]]), sign > 0)
            need(x.tolist() == [1, 1] and obj.value(key) == sign, "dense cancellation")


def geometry():
    from torchising.low_rank_geometry import prepare_geometry, verify_geometry_batch

    v = [[1, 0], [0, 2], [0, 0], [-1, 0.5], [0.25, -0.5]]
    c, d = (F(1, 8), -1), (1, 0)
    ticks = [0, 1, -7, 1, 2**65]
    path = prepare_geometry(v, c, d, offset=-3)
    batch = path.query(ticks, denominator=2)
    bits = path.decode(batch.ids)

    def valid(request, rows):
        return verify_geometry_batch(
            v, c, d, path, request, batch, offset=-3, denominator=2, bits=rows
        )

    need(valid(ticks, bits) and not valid(ticks[::-1], bits), "geometry order")
    reject(lambda: path.decode(batch.ids.astype(float)))
    for k, x, num in zip(ticks, bits, batch.numerators):

        def objective(row, k=k):
            return (
                sum(
                    (
                        c[i]
                        + F(k, 2) * d[i]
                        + sum(F(a[i]) * int(y) for a, y in zip(v, row))
                    )
                    ** 2
                    for i in range(2)
                )
                / 2
                - 3
            )

        need(
            objective(x)
            == F(int(num), batch.denominator)
            == max(map(objective, itertools.product(range(2), repeat=len(v)))),
            "geometry objective",
        )
    bits[0, 0] ^= 1
    need(not valid(ticks, bits), "geometry bits")


def scaled():
    failed = []
    for n, power in [(9, -10), (32, -54)]:
        u = 2.0**power
        for sign in [-1, 1]:
            q = t.zeros(n, n, dtype=t.double)
            q[0, 0], q[1, 1] = sign * 1e16 * u, sign * u
            bias = -q[0, 0]
            x = t.ones(2, n)
            x[0, 1] = 0
            truth = float(F(q[0, 0].item()) + F(q[1, 1].item()) + F(bias.item()))
            if gpu:
                from torchising.dense_anytime import DenseAnytime

                job = DenseAnytime(q, offset=bias, maximize=sign > 0)
                need(job.model.weight.is_cuda, "scaled not on CUDA")
                pool = x.cuda()
                with patch.object(
                    job.model, "_sample", side_effect=[pool[:1], pool[1:]]
                ):
                    it = job.run(seed=13)
                    first, e = next(it)
                    need(e == 0 and first[1] == 0, "scaled first checkpoint")
                    winner, score = next(it)
            else:
                from torchising._dense_exact import ScreenedDense

                model = ScreenedDense(q, None, bias, q.abs().sum().item())
                prior = model.best(x[:1], sign > 0)
                winner, key = model.best(x[1:], sign > 0, prior)
                score = model.value(key)
            if winner.tolist() != x[1].tolist() or score != truth:
                failed.append(f"N={n} sign={sign}")
    need(not failed, "scaled finalist " + ", ".join(failed))


def memory():
    from torchising.low_rank_search import solve_low_rank_search

    rows = []
    for n in (1024, 1024, 2048, 4096, 8192):
        gen = t.Generator().manual_seed(781)
        v = t.randint(-4, 5, (n, 4), generator=gen).float() / 8
        w = t.ones(n)
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        base = t.cuda.memory_allocated()
        start = time.perf_counter()
        r = solve_low_rank_search(
            v,
            w,
            device="cuda",
            backend="triton",
            strategy="guided",
            num_replicas=8,
            steps=64,
            init_rounds=0,
            seed=19,
        )
        t.cuda.synchronize()
        peak = t.cuda.max_memory_allocated() - base
        need(
            r.solutions.is_cuda
            and r.solver_metadata["backend"] == "triton"
            and peak > 0,
            "memory backend",
        )
        rows.append(
            {
                "n": n,
                "peak_bytes": peak,
                "bytes_per_n": peak / n,
                "ms": round(1000 * (time.perf_counter() - start), 3),
            }
        )
        del r
    return {
        "first_call": rows[0],
        "samples": rows[1:],
        "last_doubling_ratio": rows[-1]["peak_bytes"] / rows[-2]["peak_bytes"],
        "below_one_fp32_square_at_max_n": rows[-1]["peak_bytes"]
        < 4 * rows[-1]["n"] ** 2,
    }


def test(fn):
    start = time.perf_counter()
    item = {}
    report["checks"][fn.__name__] = item
    try:
        item["result"] = fn()
        if gpu and fn != setup:
            t.cuda.synchronize()
        item["ok"] = True
    except Exception as exc:  # noqa: BLE001 - sanitize errors at CLI boundary
        item.update(
            ok=False, error=str(exc) if isinstance(exc, Failure) else type(exc).__name__
        )
        if (
            isinstance(exc, ModuleNotFoundError)
            and exc.name
            and all(part.isidentifier() for part in exc.name.split("."))
        ):
            item["module"] = exc.name
    item["ms"] = round((time.perf_counter() - start) * 1000, 3)
    return item["ok"]


if __name__ == "__main__":
    start_all = time.perf_counter()
    if test(setup):
        if args.mode == "cupy":
            test(cuts)
        elif args.mode == "memory":
            test(memory)
        else:
            if args.suite in ("all", "core"):
                if not gpu:
                    test(fm_and_proof)
                    test(sparse)
                test(rank4)
            if args.suite in ("all", "routes"):
                if not gpu:
                    test(cuts)
                    test(grouping)
                    test(rollback)
                test(panel)
            if args.suite in ("all", "dense"):
                test(dense)
            if args.suite in ("all", "scaled"):
                test(scaled)
            if not gpu and args.suite in ("all", "geometry"):
                test(geometry)
    report["ok"] = all(x["ok"] for x in report["checks"].values())
    report["total_ms"] = round(1000 * (time.perf_counter() - start_all), 3)
    print(json.dumps(report, allow_nan=False))
    sys.exit(0 if report["ok"] else 1)
