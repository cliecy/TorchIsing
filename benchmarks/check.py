"""Audit paired results. Run from checkout root, optionally with a new data directory."""

import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/v0.2-devices")


def load(name):
    return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))


def paired(device):
    rows = load("devices-" + device)
    data = {(r["case"], r["seed"]): (r["energy"], r["accepted"]) for r in rows}
    assert len(data) == len(rows) == 40
    assert all(r["energy"] == [r["opt"]] for r in rows if r["case"] == "dense16")
    return data


assert paired("cpu") == paired("mps") == paired("cuda")
print("Device parity passed for 40 paired cases")
rows = load("holdout")
assert (
    len(rows)
    == len({(r["method"], r["n"], r["instance"], r["seed"]) for r in rows})
    == 1200
)
for n in (16, 128):
    for method in ("native", "sequential"):
        for i in range(5):

            def samples(m):
                group = [
                    r
                    for r in rows
                    if r["n"] == n and r["instance"] == i and r["method"] == m
                ]
                assert sorted(r["seed"] for r in group) == list(range(1, 31))
                return group

            ours, base = samples(method), samples("ocean")

            def latency(group):
                return st.median(r["ms"] for r in group)

            def score(group):
                return st.mean(r["energy"] for r in group)

            gap = score(ours) - score(base)
            ratio = latency(base) / latency(ours)
            print(
                f"N={n} instance={1900 + i} {method} Ocean/ours={ratio:.3f} mean delta={gap:+.3f}",
                "REVIEW" if gap > 0 or ratio < 1 else "",
            )
            if n == 16:
                assert all(r["energy"] == r["opt"] for r in ours + base)
