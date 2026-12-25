"""Select tuned settings, audit equal-time runs and write summary tables."""

import argparse, csv, gzip, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from . import budget as B

RIVALS = ("ocean", "jij")
LABELS = ("short", "medium", "long")


def read(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return [json.loads(line) for line in raw.splitlines()]


def history():
    """Archived scorecard, pre-registered targets and the 35 known losses."""
    with open("experiments/validation/scorecard.csv") as f:
        rows = {r["case"]: r for r in csv.DictReader(f)}
    targets = {
        c: max(float(r[m + "_score_mean"]) for m in B.METHODS) for c, r in rows.items()
    }
    losses = [c for c, r in rows.items() if float(r["delta"]) < 0]
    assert len(rows) == 296 and len(losses) == 35
    assert sum(rows[c]["family"] == "G-set" for c in losses) == 22
    return rows, targets, losses


def audit(rows, known):
    """Recompute every candidate from its bit string against the original objective."""
    for r in rows:
        name, b, _, check, sha = known[r["case"]]
        assert r["sha256"] == sha and r["n"] == len(b), r["case"]
        previous = -np.inf
        for ms, score, bits in r.get("found", ()):
            x = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8))[: len(b)]
            exact = check(x)
            # Integer objectives must match exactly. Floating sums may differ in
            # the last bits between platforms, for scores and for their order.
            slack = 0 if isinstance(exact, int) else 1e-9 * max(1.0, abs(exact))
            assert x.size == len(b) and abs(exact - score) <= slack, r["case"]
            assert score > previous - slack, r["case"]
            assert 0 < ms <= r["deadlines"][-1] + 1e-3
            previous = score


def outcome(row, limit):
    """Status and best candidate fully returned by one deadline."""
    if "error" in row:
        return dict(status="error", score=None)
    scores = [s for ms, s, _ in row["found"] if ms <= limit]
    over = row["overtime"][row["deadlines"].index(limit)]
    status = "ok" if scores else "timeout"
    return dict(status=status, score=max(scores, default=None), overtime=over)


def reached(score, target):
    # The tolerance only absorbs rounding in floating-point objectives.
    return score is not None and score >= target - 1e-9 * max(1.0, abs(target))


def first_hit(row, target):
    """Return (ms, observed). A miss is right-censored at the last deadline."""
    for ms, score, _ in row.get("found", ()):
        if reached(score, target):
            return ms, True
    return row["deadlines"][-1], False


def expand(rows, cells):
    """Map (method, case, seed, label) to an outcome and check that none is missing."""
    out = {}
    for r in rows:
        limits = cells[r["case"]]
        for t in r["deadlines"]:
            k = r["method"], r["case"], r["seed"], LABELS[limits.index(t)]
            assert k not in out, k
            out[k] = outcome(r, t)
    return out


def interval(values, draws=10_000):
    """Percentile bootstrap of the mean over instances."""
    v = np.asarray(values, float)
    g = np.random.default_rng(0)
    means = [
        v[g.integers(len(v), size=(500, len(v)))].mean(1) for _ in range(draws // 500)
    ]
    return [round(float(q), 4) for q in np.quantile(np.concatenate(means), [0.025, 0.975])]


def compare(out, cases, seeds, targets, label):
    """Per-instance paired results for one budget."""
    table = []
    for c in cases:
        row = dict(case=c, budget=label, target=targets[c])
        for m in B.METHODS:
            got = [out[m, c, s, label] for s in seeds]
            valid = [o["score"] for o in got if o["status"] == "ok"]
            row[m + "_ok"] = len(valid)
            row[m + "_timeout"] = sum(o["status"] == "timeout" for o in got)
            row[m + "_error"] = sum(o["status"] == "error" for o in got)
            row[m + "_mean"] = round(float(np.mean(valid)), 9) if valid else None
            row[m + "_hits"] = sum(reached(o["score"], targets[c]) for o in got)
        for m in RIVALS:
            pairs = [
                (out["hybrid", c, s, label]["score"], out[m, c, s, label]["score"])
                for s in seeds
            ]
            diff = [a - b for a, b in pairs if a is not None and b is not None]
            row[m + "_pairs"] = len(diff)
            mean = float(np.mean(diff)) if diff else None
            if diff and abs(mean) <= 1e-9 * max(1.0, abs(targets[c])):
                mean = 0.0
            row[m + "_delta"] = None if mean is None else round(mean, 9)
        table.append(row)
    return table


def summarize(table, seeds):
    """Unit-free summaries. Raw score gaps are never averaged across instances."""
    n = len(table) * len(seeds)
    s = dict(instances=len(table), runs_per_method=n)
    for m in B.METHODS:
        for field in ("ok", "timeout", "error", "hits"):
            s[f"{m}_{field}"] = sum(r[f"{m}_{field}"] for r in table)
        assert s[m + "_ok"] + s[m + "_timeout"] + s[m + "_error"] == n
    for m in RIVALS:
        signs = [np.sign(r[m + "_delta"]) for r in table if r[m + "_delta"] is not None]
        s[m + "_wtl"] = [signs.count(1), signs.count(0), signs.count(-1)]
        s[m + "_unpaired"] = len(table) - len(signs)
        if signs:
            s[m + "_net"] = round(float(np.mean(signs)), 4)
            s[m + "_net_ci"] = interval(signs)
        gap = [(r["hybrid_hits"] - r[m + "_hits"]) / len(seeds) for r in table]
        s[m + "_hit_gap"] = round(float(np.mean(gap)), 4)
        s[m + "_hit_gap_ci"] = interval(gap)
    return s


def family(case, rows=None):
    if rows and case in rows:
        return rows[case]["family"]
    return case.removeprefix("frozen-").split("-")[0]


def select(rows, settings):
    """Apply the pre-registered selection rule to the tuning runs."""
    top = defaultdict(lambda: -np.inf)
    for r in rows:
        assert "error" not in r, r
        top[r["case"]] = max([top[r["case"]]] + [s for _, s, _ in r["found"]])
    chosen, spent = {}, Counter()
    for cls in settings["classes"]:
        chosen[cls["name"]] = {}
        for m in B.METHODS:
            picks = []
            for limit in cls["budgets_ms"]:
                gaps = {c: [] for c in B.CANDIDATES[m]}
                for r in rows:
                    if r["method"] == m and r["size"] == cls["name"]:
                        score, best = outcome(r, limit)["score"], top[r["case"]]
                        gap = 1 if score is None else (best - score) / max(1, abs(best))
                        gaps[r["config"]].append(gap)
                assert len({len(g) for g in gaps.values()}) == 1
                picks.append(min(gaps, key=lambda c: np.mean(gaps[c])))
            chosen[cls["name"]][m] = picks
    for r in rows:
        spent[r["method"]] += r["deadlines"][-1] + (r["overtime"][-1] or 0)
        if r["certified_ms"] is not None:
            spent[r["method"]] += r["certified_ms"] - r["deadlines"][-1]
    return chosen, {m: round(t / 1000, 1) for m, t in spent.items()}


def failures(table):
    """List every case TorchIsing loses or answers late, by arm, budget and family."""
    out = defaultdict(lambda: defaultdict(list))
    for r in table:
        bad = [m for m in RIVALS if (r[m + "_delta"] or 0) < 0]
        if r["hybrid_timeout"] or r["hybrid_error"]:
            bad.append("no solution")
        if bad:
            out[f"{r['arm']} {r['budget']}"][r["family"]].append(
                f"{r['case']} ({', '.join(bad)})"
            )
    return out


def survival(rows, targets, methods=B.METHODS):
    """Kaplan-Meier style counts: hits, censored runs and median time to target."""
    out = {}
    for m in methods:
        hits = [first_hit(r, targets[r["case"]]) for r in rows if r["method"] == m]
        out[m] = dict(hit=sum(o for _, o in hits), censored=sum(not o for _, o in hits))
    return out


def report(panel, files, out_dir):
    settings = B.protocol()
    known = {c[0]: c for c in B.cases(panel, settings)}
    cells = {n: B.size_class(c, settings)["budgets_ms"] for n, c in known.items()}
    a, b = settings["evaluation_seeds"]
    seeds = range(a, b + 1)
    rows = [r for f in files for r in read(f)]
    audit(rows, known)
    archive = None
    if panel == "historical":
        archive, targets, losses = history()
        dev = {c[0] for k, c in enumerate(B.instances()) if k % 5 == 0}
        groups = {"all": list(known), "regression": losses}
        groups["outside development"] = [c for c in known if c not in dev]
    else:
        targets = defaultdict(lambda: -np.inf)
        for r in rows:
            if r["arm"] == "reference":
                assert r["seed"] not in seeds and "error" not in r
                best = max([s for _, s, _ in r["found"]], default=-np.inf)
                targets[r["case"]] = max(targets[r["case"]], best)
        assert set(targets) == set(known) and min(targets.values()) > -np.inf
        new = [c for c in known if family(c) in B.NEW_FAMILIES]
        groups = {"all": list(known), "new families": new}
        groups["known families"] = [c for c in known if c not in new]
    names = list(dict.fromkeys(family(c, archive) for c in known))
    groups |= {f: [c for c in known if family(c, archive) == f] for f in names}
    result, table = {}, []
    for arm in ("default", "tuned"):
        mine = [r for r in rows if r["arm"] == arm]
        out = expand(mine, cells)
        assert len(out) == len(known) * len(seeds) * 3 * len(LABELS), (arm, len(out))
        long = [r for r in mine if cells[r["case"]][-1] in r["deadlines"]]
        result[arm] = {"time_to_target": survival(long, targets)}
        times = defaultdict(list)
        for r in long:
            times[r["case"], r["method"]].append(first_hit(r, targets[r["case"]]))
        for label in LABELS:
            part = compare(out, known, seeds, targets, label)
            for r in part:
                r.update(arm=arm, family=family(r["case"], archive))
                if label == "long":
                    for m in B.METHODS:
                        # An upper-median hit time exists only if over half hit.
                        t = sorted(x if o else np.inf for x, o in times[r["case"], m])
                        mid = t[len(t) // 2]
                        r[m + "_median_hit_ms"] = mid if np.isfinite(mid) else None
            table += part
            index = {r["case"]: r for r in part}
            result[arm][label] = {
                g: summarize([index[c] for c in cs], seeds) for g, cs in groups.items()
            }
            over = {}
            for m in B.METHODS:
                late = [o["overtime"] for k, o in out.items() if k[0] == m and k[3] == label]
                late = [x for x in late if x is not None]
                over[m] = round(float(np.median(late)), 3) if late else None
            result[arm][label]["median overtime ms"] = over
    result["failures"] = failures(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{panel}-summary.json").write_text(json.dumps(result, indent=1) + "\n")
    head = ["arm", "budget", "family", "case", "target"]
    head += [k for r in table for k in r if k not in head]
    with (out_dir / f"{panel}-scorecard.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(head)), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    return result


def show(result):
    lost = result.pop("failures")
    for arm, parts in result.items():
        print(f"\n### {arm}\n\ntime to target: {json.dumps(parts['time_to_target'])}\n")
        print("| Budget | Group | N | No solution TI/Oc/OJ | Hit rate TI/Oc/OJ | vs Ocean W/T/L | net [95%] | vs OpenJij W/T/L | net [95%] |")
        print("|---|---|---:|---|---|---|---|---|---|")
        for label in LABELS:
            for g, s in parts[label].items():
                if g == "median overtime ms":
                    continue
                n = s["runs_per_method"]
                none = "/".join(f"{1 - s[m + '_ok'] / n:.1%}" for m in B.METHODS)
                hit = "/".join(f"{s[m + '_hits'] / n:.1%}" for m in B.METHODS)
                line = [label, g, s["instances"], none, hit]
                for m in RIVALS:
                    line.append("/".join(map(str, s[m + "_wtl"])))
                    line.append(f"{s.get(m + '_net')} {s.get(m + '_net_ci')}")
                print("| " + " | ".join(map(str, line)) + " |")
    print("\n### Cases with a lower mean or missing answers\n")
    for setting, families in lost.items():
        for name, names in families.items():
            print(f"- {setting}, {name}: {', '.join(names)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["select", "historical", "frozen"])
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=B.ROOT)
    a = p.parse_args()
    if a.command == "select":
        settings = B.protocol()
        rows = [r for f in a.files for r in read(f)]
        audit(rows, {c[0]: c for c in B.development()})
        chosen, spent = select(rows, settings)
        settings |= dict(tuned=chosen, tuning_seconds=spent)
        text = json.dumps(settings, indent=2) + "\n"
        (B.ROOT / "protocol.json").write_text(text)
        print(json.dumps(dict(tuned=chosen, spent=spent), indent=1))
    else:
        show(report(a.command, a.files, a.out))
