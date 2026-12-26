"""Support for self-contained regression tests."""


import numpy as np

BUDGET = 64
TOL = 1.0e-10


def require(condition, what):
    if not condition:
        raise ValueError(what)


def admittance(seed, n, robust):
    """Independent characteristic admittance propagation, FP64."""
    d = np.random.default_rng(seed).uniform(45, 125, n)

    def prepare(audit):
        grid = np.linspace(450, 850, 81)
        if audit:
            grid = grid[:-1] + 2.5
        widths = d[:, None]
        if robust:
            rng = np.random.default_rng([seed, 456 if audit else 123])
            widths = widths * (1 + rng.normal(0, 0.03, (n, 32)))
        freq = 2 * np.pi * widths[..., None] / grid
        return [1j * np.tan(index * freq) for index in (1.45, 2.30)]

    phases = [prepare(flag) for flag in (False, True)]

    def score(x, audit=False):
        y = 1.52
        for j in reversed(range(n)):
            index = 2.30 if x[j] else 1.45
            t = phases[audit][x[j]][j]
            y = index * (y + index * t) / (index + y * t)
        return float(np.mean(abs((1 - y) / (1 + y)) ** 2))

    return score


def unpack(key, n):
    require(len(key) * 4 == n, "malformed design")
    return np.unpackbits(np.frombuffer(bytes.fromhex(key), dtype=np.uint8))


def replay(row, n, check, targets):
    trace = row["trace"]
    require(len(trace) == len({t[0] for t in trace}) == BUDGET, "query budget")
    y = np.asarray([t[1] for t in trace])
    recalculated = np.asarray([check(t[0]) for t in trace])
    gap = abs(y - recalculated).max()
    require(gap <= TOL, "invalid true response")
    require(row["best"] == trace[y.argmax()][0], "wrong returned design")
    for col, limit in ((2, "wall"), (3, "paid")):
        times = [0] + [t[col] for t in trace] + [row[limit]]
        require(
            np.isfinite(times).all() and (np.diff(times) >= 0).all(), "invalid clock"
        )
    require(all(t[3] <= t[2] for t in trace), "paid clock")
    initial = float(y[:24].max())
    events = {}
    for name, target in dict(targets, original=initial + 0.15 * (1 - initial)).items():
        hit = np.flatnonzero(y >= target - (0 if name == "original" else TOL))
        i = int(hit[0]) if len(hit) else None
        events[name] = {
            "threshold": target,
            "call": i + 1 if i is not None else None,
            "wall": trace[i][2] if i is not None else None,
            "paid": trace[i][3] if i is not None else None,
        }
    return {
        "events": events,
        "initial": initial,
        "value": float(y.max()),
        "gap": float(gap),
        "audit": float(check(row["best"], True)),
    }
