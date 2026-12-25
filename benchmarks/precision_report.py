"""Audit archived precision runs and print the tables used in the docs."""

import gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import precision as P
from .budget_report import read

ROOT = Path("experiments/precision")


def load(name):
    plain = ROOT / f"{name}.jsonl"
    return read(plain if plain.exists() else ROOT / f"{name}.jsonl.gz")


def rescore(row, field, replicas):
    A, w = P.problem(*(row[f] for f in ("kind", "n", "k", "values", "seed")))
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(row[field]), np.uint8))
    x = bits[: replicas * row["n"]].reshape(replicas, row["n"])
    return P.objective(A, w, x)


def cells(rows, *fields):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[f] for f in fields)].append(r)
    return dict(sorted(out.items(), key=str))


def table(head, rows):
    print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r) + " |")


def sci(x):
    return "0" if x == 0 else f"{x:.1e}"


def shape(r):
    return f"dense {r['n']}" if r["kind"] == "dense" else f"FM {r['n']} rank {r['k']}"


def trace():
    rows = load("trace")
    lines = []
    for r in rows:
        assert r["verified"]
        assert np.isclose(rescore(r, "bits", 1)[0], r["energy"], rtol=1e-12)
    for (_, steps, *_), g in cells(rows, "values", "steps", "kind", "n", "k").items():
        total = steps * len(g)
        worst = lambda part, q: max(r["error"][part][q] for r in g)
        firsts = [r["first_original"] for r in g if r["first_original"] is not None]
        lines.append([
            g[0]["values"], shape(g[0]), steps, round(np.mean([r["accepted"] for r in g])),
            sci(worst("step", 2)), sci(worst("drift", 2)), sci(worst("inputs", 2)),
            sci(max(r["error_over_temp"]["total"][2] for r in g)),
            f"{sum(r['disagree_rounded'] for r in g)}/{sum(r['disagree_original'] for r in g)} of {total:,}",
            min(firsts) if firsts else "none",
            sci(max(r["incumbent_regret"] for r in g)),
        ])  # fmt: skip
    table(["Input", "Problem", "Steps", "Mean moves", "Max step error", "Max drift",
           "Max input rounding", "Max error / T", "Changed choices (rounded/original)",
           "First change", "Max incumbent regret"], lines)  # fmt: skip


def free():
    rows = load("free")
    lines = []
    for r in rows:
        for field, name in (("bits", "fp32"), ("bits64", "fp64")):
            e = rescore(r, field, P.REPLICAS)
            assert np.isclose(e.min(), r[name]["best"], rtol=1e-12)
            assert np.isclose(e.mean(), r[name]["mean"], rtol=1e-12)

    def relative(r, a, b, field):
        # Positive means a is worse than b, as every problem is minimized.
        return (r[a][field] - r[b][field]) / max(1e-300, abs(r["fp64"]["best"]))

    for (_, steps, *_), g in cells(rows, "values", "steps", "kind", "n", "k").items():
        best = [relative(r, "fp32", "fp64", "best") for r in g]
        mean = [relative(r, "fp32", "fp64", "mean") for r in g]
        noise = [relative(r, "fp64_reseeded", "fp64", "mean") for r in g]
        signs = [0 if abs(b) < 1e-12 else np.sign(b) for b in best]
        loss = max((r["fp32"]["returned"] - r["fp32"]["best"]) / abs(r["fp64"]["best"]) for r in g)
        lines.append([
            g[0]["values"], shape(g[0]), steps,
            f"{sum(r['same_replicas'] for r in g)}/{P.REPLICAS * len(g)}",
            f"{signs.count(-1)}/{signs.count(0)}/{signs.count(1)}",
            sci(np.mean(mean)), " to ".join(sci(v) for v in interval_raw(mean)),
            sci(max(best)), sci(np.std(noise)), sci(loss),
        ])  # fmt: skip
    table(["Input", "Problem", "Steps", "Identical replicas", "Best FP32 better/tie/worse",
           "Mean relative loss", "95% interval", "Worst best-of-16 loss",
           "Reseeding SD", "Max FP32 ranking loss"], lines)  # fmt: skip
    w = max(rows, key=lambda r: relative(r, "fp32", "fp64", "best"))
    print("\nWorst case:", relative(w, "fp32", "fp64", "best"))
    print(
        f"python -m benchmarks.precision free --one {w['kind']} {w['n']} {w['k']} "
        f"{w['values']} --steps {w['steps']} --seeds {w['seed']}"
    )


def interval_raw(v, draws=10_000):
    v = np.asarray(v)
    g = np.random.default_rng(0)
    return np.quantile(v[g.integers(len(v), size=(draws, len(v)))].mean(1), [0.025, 0.975])


def scale():
    rows = load("scale")
    lines = []
    for _, g in cells(rows, "values", "steps", "kind", "n", "k").items():
        line = [g[0]["values"], shape(g[0]), g[0]["steps"]]
        for c in ("0.1", "10"):
            for dtype in ("fp32", "fp64"):
                d = [(r[f"{dtype}@{c}"]["best"] - r[f"{dtype}@1"]["best"])
                     / abs(r["fp64@1"]["best"]) for r in g]  # fmt: skip
                lo, hi = interval_raw(d)
                line.append(f"{np.mean(d):+.2%} [{lo:+.2%}, {hi:+.2%}]")
        line += ["/".join(str(round(np.mean([r[f"fp32@{c}"]["accepted"] for r in g]) / P.REPLICAS))
                          for c in ("0.1", "1", "10"))]  # fmt: skip
        lines.append(line)
    table(["Input", "Problem", "Steps", "0.1x FP32", "0.1x FP64", "10x FP32", "10x FP64",
           "Moves per replica 0.1/1/10"], lines)  # fmt: skip


def sparse():
    rows = load("sparse")
    lines = []
    for (case,), g in cells(rows, "case").items():
        line = [case]
        for mode in ("hybrid", "colored"):
            for c in ("0.1", "1", "10"):
                m = np.mean([r[f"{mode}@{c}"]["score"] for r in g])
                cert = sum(r[f"{mode}@{c}"]["certified"] for r in g)
                line.append(f"{m:.3f}" + (f" ({cert} certified)" if cert else ""))
        lines.append(line)
    table(["Case (maximized)"] + [f"{m} {c}x" for m in ("hybrid", "colored")
          for c in ("0.1", "1", "10")], lines)  # fmt: skip


def device():
    lines = []
    for d in ("mps", "cuda"):
        for (values, steps), g in cells(load(f"device-{d}"), "values", "steps").items():
            loss = [(r[d]["returned"] - r["cpu"]["returned"]) / abs(r["cpu"]["returned"]) for r in g]
            signs = [0 if abs(v) < 1e-12 else np.sign(v) for v in loss]
            lines.append([
                d, "/".join({r[d]["backend"] for r in g}), values, steps, len(g),
                f"{sum(r['same_replicas'] for r in g)}/{P.REPLICAS * len(g)}",
                f"{signs.count(-1)}/{signs.count(0)}/{signs.count(1)}", sci(max(loss)),
            ])  # fmt: skip
    table(["Device", "Backend", "Input", "Steps", "Runs", "Replicas equal to CPU",
           "Answer better/tie/worse", "Worst relative loss"], lines)  # fmt: skip


if __name__ == "__main__":
    if "--archive" in sys.argv:
        for path in ROOT.glob("*.jsonl"):
            data = gzip.compress(path.read_bytes(), mtime=0)
            path.with_name(path.name + ".gz").write_bytes(data)
            path.unlink()
    for part in (trace, free, scale, sparse, device):
        print(f"\n## {part.__name__}")
        part()
