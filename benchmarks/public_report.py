"""Archive and audit all public trial records and regenerate comparison tables."""

from collections import defaultdict
from pathlib import Path
import gzip, json, csv, sys, statistics as st
import numpy as np
from .public_data import instances

ROOT = Path("experiments/public")
DEV = "base ti shuffle long plus extended hybrid ocean jij".split()
TEST = "base shuffle plus extended hybrid ocean jij ocean80 jij80".split()


def archive():
    ROOT.mkdir(exist_ok=True, parents=True)
    for path in sorted(Path().glob("public-*.jsonl")):
        if path.stem.endswith(("-fresh", "-unseen")):
            continue
        (ROOT / (path.name + ".gz")).write_bytes(
            gzip.compress(path.read_bytes(), mtime=0)
        )


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report():
    raw = defaultdict(list)
    for path in ROOT.glob("public-*.jsonl.gz"):
        with gzip.open(path, "rt") as f:
            for r in map(json.loads, f):
                raw[r["case"], r["method"]].append(r)
    summary = []
    comparisons = []
    paired = 0
    manifest = {}
    total = 0
    for ordinal, (case, b, edges, check, sha) in enumerate(instances()):
        dev = ordinal % 5 == 0
        n = len(b)
        manifest[case.split("-")[0]] = sha
        scores = {}
        times = {}
        methods = (DEV if dev else TEST) + (
            ["dense", "refine"] if n <= 8192 else ["cuda", "mps"]
        )
        for m in methods:
            group = sorted(raw.pop((case, m)), key=lambda r: r["seed"])
            assert [r["seed"] for r in group] == list(range(1, 11)), (case, m)
            for r in group:
                assert "error" not in r and r["sha256"] == sha and r["n"] == n, (
                    case,
                    m,
                    r.get("error"),
                )
                bits = np.unpackbits(
                    np.frombuffer(bytes.fromhex(r["bits"]), dtype=np.uint8)
                )[:n]
                assert len(bits) == n and check(bits) == r["score"], (case, m)
            total += len(group)
            scores[m] = [r["score"] for r in group]
            times[m] = [r["ms"] for r in group]
            row = dict(
                case=case,
                split="dev" if dev else "test",
                n=n,
                edges=len(edges[0]),
                method=m,
            )
            for key, vals in (("score", scores[m]), ("ms", times[m])):
                mean = st.mean(vals)
                sd = st.stdev(vals)
                margin = 2.262157 * sd / len(vals) ** 0.5
                for label, value in zip(
                    ("mean", "median", "sd", "lo95", "hi95"),
                    [mean, st.median(vals), sd, mean - margin, mean + margin],
                ):
                    row[key + "_" + label] = round(value, 6)
            summary.append(row)
        if n > 8192:
            assert scores["cuda"] == scores["mps"]
        else:
            assert all(a >= b for a, b in zip(scores["refine"], scores["dense"]))
            paired += sum(a > b for a, b in zip(scores["refine"], scores["dense"]))
        if dev:
            continue
        for solver, external in [
            ("base", ["ocean", "jij"]),
            ("shuffle", ["ocean", "jij"]),
            ("plus", ["ocean80", "jij80"]),
            ("extended", ["ocean80", "jij80"]),
            ("hybrid", ["ocean80", "jij80"]),
        ]:
            result = dict(
                case=case,
                n=n,
                method=solver,
                mean_score=st.mean(scores[solver]),
                median_ms=round(st.median(times[solver]), 5),
            )
            for competitor, key in zip(external, ["ocean", "jij"]):
                result[key + "_delta"] = round(
                    st.mean(scores[solver]) - st.mean(scores[competitor]), 5
                )
                result[key + "_time_ratio"] = round(
                    st.median(times[competitor]) / st.median(times[solver]), 5
                )
            comparisons.append(result)
    assert not raw
    save("summary.csv", summary)
    save("comparison.csv", comparisons)
    (ROOT / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("verified trials", total, "strict GPU improvements", paired)
    for m in ("base", "shuffle", "plus", "extended", "hybrid"):
        cases = [r for r in comparisons if r["method"] == m]
        assert len(cases) == 140
        for c in ("ocean", "jij"):
            delta = np.array([r[c + "_delta"] for r in cases])
            speed = np.array([r[c + "_time_ratio"] for r in cases])
            print(
                m,
                c,
                "score W/T/L",
                sum(delta > 0),
                sum(delta == 0),
                sum(delta < 0),
                "faster",
                sum(speed > 1),
                "median ratio",
                round(float(np.median(speed)), 2),
            )
        for family in ("G", "bqp", ""):
            sub = [r for r in cases if r["case"].startswith(family)]
            missed = [
                r["case"]
                for r in sub
                if min(r["ocean_delta"], r["jij_delta"]) < 0
                or min(r["ocean_time_ratio"], r["jij_time_ratio"]) <= 1
            ]
            print(
                m,
                family,
                len(sub) - len(missed),
                "/",
                len(sub),
                "misses",
                ",".join(missed)
                if not family and m in ("plus", "extended", "hybrid")
                else "",
            )


if __name__ == "__main__":
    if "--archive" in sys.argv:
        archive()
    report()
