"""Synthetic Ising checks only. No measured matrices or target scores."""

import argparse

import numpy as np


def fixture(n, kind, seed=3898):
    t = np.arange(n)
    d = np.minimum(t, n - t)
    row = np.rint(np.cos(1.7 * d) / (1 + d) ** 0.2 * 1024).astype("f") / 1024
    row[0] = 128
    row[2] = row[-2] = 0
    if kind == "chiral":
        row[1] += np.float32(2**-16)
    h = np.zeros(n, "f")
    if kind == "phase":
        h = np.random.default_rng(seed).integers(-512, 513, n).astype("f") / 1024
    a = np.zeros((n, n), "f")
    for i in range(n):
        a[i, i:] = row[: n - i]
    if kind == "defect":
        a[-3, -1] = np.float32(2**-30)
    return a, h, 7.125 - 128 * n


def audit(a, h, o, x):
    if x.shape != h.shape or not np.all((x == -1) | (x == 1)):
        raise ValueError("invalid spins")
    y = x.astype(np.int64)
    # Under the size cap the integral absolute mass is below 2**55.
    q = np.ldexp(a, 30).astype("i8")
    g = np.ldexp(h, 30).astype("i8")
    return (int(y @ (q @ y) + y @ g) + int(o * 2**30)) / 2**30


def run(n, ring):
    if not 16 <= n <= 4096:
        raise ValueError("choose 16..4096 spins")
    for kind in ("cancel", "phase", "defect", "chiral"):
        a, h, o = fixture(n, kind)
        x = np.where(np.cos(np.arange(n) * 1.7) > 0, 1, -1)
        print(kind, "example energy", audit(a, h, o, x))
        if not ring:
            continue
        from ringopt.orbit import Orbit

        params = {"model": "ising", "field": h, "offset": o}
        try:
            model = Orbit.from_matrix(a, **params)
        except ValueError as exc:
            if kind not in ("defect", "chiral"):
                raise
            print("rejected", exc)
            continue
        if kind in ("defect", "chiral"):
            raise RuntimeError("accepted ineligible input")
        direct = Orbit(a[0], **params)
        count = 0
        for (x, v), (y, w) in zip(model.run(), direct.run(), strict=True):
            if not np.array_equal(x, y) or v != w or audit(a, h, o, x) != v:
                raise RuntimeError("witness mismatch")
            count += 1
        if not count:
            raise RuntimeError("no candidate")
        print("matching matrix and kernel returns", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ring", action="store_true")
    p.add_argument("--n", type=int, default=128)
    args = p.parse_args()
    run(args.n, args.ring)
