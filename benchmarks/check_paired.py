"""Verify synthetic-v1 paired JSONL with NumPy only. Never rerun a solver."""
import argparse
import json
import math
import re
from collections import Counter

import numpy as np


def require(ok, field):
    if not ok:
        raise ValueError(field)


def unique(items):
    d = dict(items)
    require(len(d) == len(items), "duplicate JSON field")
    return d


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def unpack(bits, n):
    size = (n + 7) // 8
    require(isinstance(bits, str) and len(bits) == 2*size
            and re.fullmatch("[0-9a-f]+", bits), "packed length or encoding")
    data = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8), bitorder="big")
    require(not data[n:].any(), "nonzero padding")
    return np.flatnonzero(data[:n])


def objective(case, seed, selected, n):
    rng = np.random.default_rng(seed)
    if case == "cut":
        a, b = np.triu_indices(n, 1)
        edges = rng.choice(len(a), 4*n, replace=False)
        weights = rng.choice([-4, -1, 1, 4], len(edges))
        active = set(selected)
        return sum(int(w) for j, w in zip(edges, weights)
                   if (a[j] in active) != (b[j] in active))
    if case == "dense":
        q = rng.integers(-32, 33, (n, n))
        return q[np.ix_(selected, selected)].sum()/16 + .25
    if case == "layout":
        demand = rng.uniform(.85, 1.15, (4, n))[-1]  # three source draws first
        def coverage(i):
            mass = math.fsum(math.exp(-((i//4-j//4)**2 + (i%4-j%4)**2)/2)
                             for j in selected)
            return -math.expm1(-mass)
        return (math.fsum(d*coverage(i) for i, d in enumerate(demand))
                - .55*len(selected))/n
    v = rng.standard_normal((n, 16 if case == "weak" else 8)).astype("f") / 4
    w = rng.standard_normal(n).astype("f")
    if case == "weak":
        w = .5*((v*v).sum(1) - v @ v.sum(0)) + .003*w
    z = v[selected].astype(np.longdouble)
    return float((np.sum(z.sum(0)**2) - np.sum(z*z))/2
                 + w[selected].sum(dtype=np.longdouble) + .25)


def check_diagnostics(r, gpu):
    """A recorded device fault must never coexist with an ordinary result."""
    stage = r.get("stage") if r["status"] == "device_error" else None
    expected = {
        None: set(),
        "prepare": {"prepare_ms"},
        "synchronize": {"run_ms", "sync_ms", "sync_error", "sync_message"},
        "memory": {"memory_error", "memory_message"},
    }
    diagnostics = set().union(*expected.values())
    require(stage in expected and diagnostics.intersection(r) == expected[stage],
            "inconsistent device diagnostics")
    require("reason" not in r, "unexpected reason")
    if not gpu:
        require("torch_peak_allocated_bytes" not in r, "unexpected GPU peak")
    if "process_peak_rss_kib" in r:
        require(type(r["process_peak_rss_kib"]) is int and r["process_peak_rss_kib"] >= 0,
                "process peak")
    if r["status"] in ("ok", "late"):
        require("error" not in r and "message" not in r, "successful row with error")
    for prefix in ("", "sync_", "memory_"):
        key, msg = prefix + "error", prefix + "message"
        if key in r or msg in r:
            require(isinstance(r.get(key), str) and r[key] and isinstance(r.get(msg), str),
                    "incomplete error")


def check(stream):
    rows = (json.loads(line, object_pairs_hook=unique) for line in stream)
    e = next(rows, {})
    require(e["kind"] == "environment" and e["bits_format"] == "synthetic-v1"
            and e["graph"] is None, "expected synthetic archive")
    require(e["case"] in ("dense", "factor", "cut", "layout"), "case")
    case, gpu = e["case"], e["device"] == "cuda"
    require(e["device"] in ("cpu", "cuda") and not (gpu and case in ("cut", "layout"))
            and type(e["weak"]) is bool and (not e["weak"] or case == "factor"), "case")
    maximize = case in ("cut", "layout")
    generator = "weak" if e["weak"] else case
    n, arms = {"cut": (256, ("elite", "sparse_plus")), "layout": (16, ("beam", "guard")),
               "dense": (512, ("plus", "anytime") if gpu else ("short", "long")),
               "factor": (2048, ("flux", "edge")), "weak": (8192, ("flux", "edge"))}[generator]
    row_generator = generator
    if "layout_stream" in e:
        require(case == "layout" and e["layout_stream"] == "mask-child-2", "layout stream")
        row_generator = "layout-v2"
    start, pairs, limit, target = (e[k] for k in ("seed", "pairs", "ms", "target"))
    require(e["maximize"] is maximize and type(start) is type(pairs) is int
            and start >= 0 and pairs > 0 and start+pairs <= 2**63
            and (limit is None or number(limit) and limit > 0)
            and (target is None or number(target)), "protocol")
    counts = Counter()
    aborted = False
    shared = None
    for i in range(2*pairs):
        r = next(rows, None)
        require(r is not None, "missing row")
        seed = start + i//2
        status = r["status"]
        require(r["kind"] == "trial" and type(r["seed"]) is type(r["order"]) is int
                and r["seed"] == seed and r["order"] == i%2 and r["first_pair"] is (i < 2)
                and r["method"] == arms[(i//2+i)%2], "pair order")
        counts[status] += 1
        require(status in ("ok", "late", "error", "device_error", "not_run"), "status")
        if aborted:
            require(status == "not_run" and set(r) == {
                "kind", "seed", "method", "order", "first_pair", "status", "reason"
            } and r["reason"] == "previous device error", "expected not_run")
            continue
        require(status != "not_run" and r["generator"] == row_generator, "generator")
        check_diagnostics(r, gpu)
        if case == "layout":
            if "target_calls" in r:
                require(type(r["target_calls"]) is int and 1 <= r["target_calls"] <= 64,
                        "target calls")
            cost = r["source_calls"], r["training_ms"]
            require(type(cost[0]) is int and 3 * 137 <= cost[0] <= 3 * (1 + 4 * 136 + 128) and cost[0] % 3 == 0 and number(cost[1]) and cost[1] >= 0
                    and (i%2 == 0 or cost == shared), "shared training")
            shared = cost
        if status == "device_error":
            aborted = True
            field = {"prepare": "error", "synchronize": "sync_error", "memory": "memory_error"}[r["stage"]]
            require(gpu and r[field] and "torch_peak_allocated_bytes" not in r, "device error")
            if r["stage"] == "prepare":
                require("ms" not in r and number(r["prepare_ms"]) and r["prepare_ms"] >= 0, "prepare")
            if r["stage"] == "synchronize":
                require(number(r["run_ms"]) and number(r["sync_ms"])
                        and min(r["run_ms"], r["sync_ms"]) >= 0
                        and math.isclose(r["ms"], r["run_ms"] + r["sync_ms"]), "sync")
        else:
            require("stage" not in r, "unexpected stage")
            if gpu:
                require(type(r["torch_peak_allocated_bytes"]) is int
                        and r["torch_peak_allocated_bytes"] >= 0, "peak")
        if r.get("stage") != "prepare":
            require(number(r["ms"]) and r["ms"] >= 0, "time")
        if status in ("error", "device_error"):
            require(not {"score", "quality", "bits", "nbits"}.intersection(r), "failed solution")
            if status == "error" and target is not None:
                require(r["hit"] is False, "error hit")
            else:
                require("hit" not in r, "invalid hit")
            require(aborted or (r["error"] and isinstance(r["message"], str)), "missing error")
            continue
        require(not {"error", "stage", "reason"}.intersection(r)
                and type(r["nbits"]) is int and r["nbits"] == n, "solution")
        timely = limit is None or r["ms"] <= limit
        require(status == ("ok" if timely else "late"), "deadline")
        if case == "layout":
            require(r["target_calls"] == 64, "target calls")
        expected = objective(generator, seed, unpack(r["bits"], n), n)
        score = r["score"]
        require(number(score) and (score == expected if case in ("cut", "dense") else
                math.isclose(score, expected, rel_tol=1e-11, abs_tol=1e-9)), "score")
        if target is None:
            require("quality" not in r and "hit" not in r, "unexpected target")
        else:
            meets = score >= target if maximize else score <= target
            require(r["quality"] is meets and r["hit"] is (timely and meets), "quality/hit")
    require(not any(True for _ in rows), "extra row")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=argparse.FileType("r", encoding="utf-8"))
    try:
        print(json.dumps(check(parser.parse_args().archive)))
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
