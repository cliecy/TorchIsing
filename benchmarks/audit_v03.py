"""Verify the released trial counts and summarize paired warm timings."""

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/v0.3-cuda")


def load(name):
    return list(map(json.loads, (ROOT / (name + ".jsonl")).read_text().splitlines()))


rng = np.random.default_rng(2026)


def group(rows, field, value):
    g = sorted([r for r in rows if r[field] == value], key=lambda r: r["seed"])
    assert [r["seed"] for r in g] == list(range(30))
    return g


for n in (1024, 1536, 2048, 4096, 8192):
    rows = group(load("wide-async"), "n", n)
    times = np.array(
        [[r[name]["ms"] for r in rows] for name in ("baseline021", "torchising")]
    )
    trials = rng.integers(30, size=(10000, 30))
    old, new = np.median(times[:, trials], axis=-1)
    a, b = np.median(times, axis=1)
    print(n, round(a / b, 2), np.round(np.percentile(old / new, [2.5, 97.5]), 2))
for kind in ("planted", "random"):
    rows = group(load("quality"), "kind", kind)
    for method in ("plain", "polished"):
        scores = [r[method]["energy"] for r in rows]
        assert all(r["polished"]["energy"] <= r["plain"]["energy"] for r in rows)
        print(
            kind,
            method,
            np.mean(scores),
            np.median([r[method]["ms"] for r in rows]),
            sum(r[method]["energy"] == r["optimum"] for r in rows)
            if kind == "planted"
            else "unknown",
        )
