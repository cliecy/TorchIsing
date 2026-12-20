"""Audit fresh-seed comparisons and write a per-instance scorecard."""

from pathlib import Path
import csv, json, gzip, sys
import statistics as st
import numpy as np
from collections import defaultdict
from .public_data import instances
from .unseen import panel

ROOT = Path("experiments/validation")
METHODS = ["hybrid", "ocean", "jij"]


def audit(dataset):
    ROOT.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for m in METHODS:
        file = Path(f"public-{m}-{dataset}.jsonl")
        path = ROOT / (file.name + ".gz")
        if "--archive" in sys.argv:
            path.write_bytes(gzip.compress(file.read_bytes(), mtime=0))
        for r in map(json.loads, gzip.decompress(path.read_bytes()).splitlines()):
            assert r["method"] == m + "_fresh"
            groups[r["case"], m].append(r)
    data = []
    for name, b, edges, check, sha in panel() if dataset == "unseen" else instances():
        family = (
            name.split("-")[0]
            if dataset == "unseen"
            else ("G-set" if name.startswith("G") else "OR-Library")
        )
        out = dict(
            panel=dataset, family=family, case=name, n=len(b), edges=len(edges[0])
        )
        for m in METHODS:
            rows = sorted(groups.pop((name, m)), key=lambda r: r["seed"])
            assert [r["seed"] for r in rows] == list(range(101, 111))
            for r in rows:
                assert r["sha256"] == sha and "error" not in r and r["n"] == len(b), (
                    name,
                    m,
                    r.get("error"),
                )
                x = np.unpackbits(np.frombuffer(bytes.fromhex(r["bits"]), np.uint8))[
                    : len(b)
                ]
                assert x.size == len(b) and check(x) == r["score"]
            for field in ["score", "ms"]:
                vals = [r[field] for r in rows]
                mean, sd = st.mean(vals), st.stdev(vals)
                half = sd * 2.262157 / np.sqrt(10)
                for label, num in zip(
                    ["mean", "median", "sd", "lo95", "hi95"],
                    [mean, st.median(vals), sd, mean - half, mean + half],
                ):
                    out[f"{m}_{field}_{label}"] = round(float(num), 6)
            if m == "hybrid":
                out["certified"] = int(rows[0]["details"]["parity_certificate"])
                out["tabu_steps"] = int(rows[0]["details"]["tabu_moves"])
                out["pair_trials"] = int(rows[0]["details"]["pair_trials"])
            else:
                out[m + "_ratio"] = round(
                    out[m + "_ms_median"] / out["hybrid_ms_median"], 5
                )
                out[m + "_delta"] = round(
                    out["hybrid_score_mean"] - out[m + "_score_mean"], 5
                )
        out["faster"] = int(min(out["ocean_ratio"], out["jij_ratio"]) > 1)
        out["delta"] = min(out["ocean_delta"], out["jij_delta"])
        out["pass"] = int(out["faster"] and out["delta"] >= 0)
        data.append(out)
    assert not groups
    assert len(data) == (120 if dataset == "unseen" else 176)
    return data


def summarize(data):
    for m in METHODS[1:]:
        diff = np.array([r[m + "_delta"] for r in data])
        ratios = np.array([r[m + "_ratio"] for r in data])
        print(
            m,
            "W/T/L",
            sum(diff > 0),
            sum(diff == 0),
            sum(diff < 0),
            "median ratio",
            round(np.median(ratios), 2),
            "faster",
            sum(ratios > 1),
        )
    for family in list(dict.fromkeys(r["family"] for r in data)) + ["all"]:
        rows = [r for r in data if family == "all" or r["family"] == family]
        print(
            family,
            "pass",
            sum(r["pass"] for r in rows),
            "/",
            len(rows),
            "faster",
            sum(r["faster"] for r in rows),
            "strict",
            sum(r["delta"] > 0 for r in rows),
            "tied",
            sum(r["delta"] == 0 for r in rows),
            "certified",
            sum(r["certified"] for r in rows),
        )
    print("review", ", ".join(r["case"] for r in data if not r["pass"]))


if __name__ == "__main__":
    allrows = []
    for dataset in ["fresh", "unseen"]:
        rows = audit(dataset)
        summarize(rows)
        allrows += rows
    with (ROOT / "scorecard.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=allrows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(allrows)
