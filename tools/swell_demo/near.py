"""Small reproducer for a stride-sensitive residual proposal. No GPU or timers."""

import argparse

import numpy as np


def make(weak_sample):
    n = 4096
    t = np.arange(n)
    d = np.minimum(t, n - t)
    row = np.rint(4096 * np.cos(0.83 * d) / (1 + d) ** 0.25) / 4096
    if weak_sample:
        row[::32] = 2.0**-10
    row[0] = 0
    a = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        a[i, i:] = row[: n - i]
    # A tiny non-grid entry breaks translation symmetry but leaves row zero intact.
    a[-7, -4] += 2.0**-35
    bits = np.where((t % 7) < 3, 1, -1)
    return a, np.stack([np.roll(bits, j) for j in range(6)]).astype("i1")


def demo(product):
    for weak in (False, True):
        a, pool = make(weak)
        sample = np.abs(a[::32, ::32]).max(1)
        peak = np.partition(sample, 63)[63]
        power = np.frexp(peak)[1] + 1
        unit = np.ldexp(1.0, power - 28)
        bad = 0
        for i in range(0, len(a), 128):
            x = a[i : i + 128]
            bad += int(
                np.count_nonzero(
                    (np.abs(x) > 2.0**power) | (np.rint(x / unit) * unit != x)
                )
            )
        print("weak sample", weak, "proposal exceptions", bad)
        if (bad > 64) != weak:
            raise RuntimeError("unexpected split")
        if product:
            from fractions import Fraction

            import torch
            from torchising._dense_grid import certified
            from torchising._dense_residual import score

            from torchising._dense_exact import ScreenedDense
            from torchising._dense_layers import layered

            m = torch.from_numpy(a)
            h = m.new_zeros(len(a))
            got = score(m, h, torch.from_numpy(pool), split_terms=True)
            if certified(m, h) or (got is None) != weak:
                raise RuntimeError("unexpected certificate or residual branch")
            if got is None:
                got = layered(m, h, torch.from_numpy(pool))
                print("two integer layers")
            else:
                print("sparse residual")
            q = np.ldexp(a, 35).astype("i8")
            values = [int(x @ (q @ x)) for x in pool]
            if got != [v << (1074 - 35) for v in values]:
                raise RuntimeError("integer mismatch")
            s = ScreenedDense(m, h, m.new_tensor(0.0), float(np.abs(a).sum()))
            x, key = s.best(torch.from_numpy(pool), False)
            if (s.promotions, s.residuals, s.certifications) != (1, 1, 0):
                raise RuntimeError("unexpected selection path")
            if key != Fraction(min(values), 1 << 35) or not np.array_equal(
                x.numpy(), pool[values.index(min(values))]
            ):
                raise RuntimeError("selection mismatch")
            del m, q, s
        del a


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--product", action="store_true")
    demo(p.parse_args().product)
