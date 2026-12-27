"""Independent dyadic binary FM examples for the installed wheel."""

import numpy as np


def make(seed, n=1536, k=24, kind="weak", b=8):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((b, n, k), dtype=np.float32)
    v *= np.float32(4096 / k**0.5)
    np.rint(v, out=v)
    v *= 2.0**-12
    if kind == "paired":
        v[:, 1::2] = -v[:, 0 : n - 1 : 2]
    elif kind == "outlier":
        v[-1, 0] *= 16
    elif kind == "shift":
        v[:, :, 0] += 0.25

    def noise(scale):
        z = rng.standard_normal((b, n), dtype=np.float32)
        return np.rint(z * np.float32(scale * 2**20)) * np.float32(2**-20)

    scale = 1 if kind in ("normal", "shift") else 0.002
    w = noise(scale)
    if kind == "zero":
        w.fill(0)
    if kind == "paired":
        w = (
            np.rint(np.einsum("bnk,bnk->bn", v, v, dtype=float) * 2**19).astype("f")
            * 2**-20
        )
        w += noise(2**-19)
    bias = np.arange(b, dtype=float) * 0.25 - 1
    seq = [w]
    for t in range(1, 6):
        if t == 3:
            z = noise(0.75)
        elif t == 5:
            z = noise(0.002)
        else:
            z = seq[-1] + noise(0.00025)
        seq.append(z)
    return v, seq, bias


def score(v, w, x, bias):
    """Independent integer accumulation for the grid generated here."""
    values = []
    for a, h, s, c in zip(v, w, x, bias, strict=True):
        if not np.isin(s, [0, 1]).all():
            raise ValueError("not binary")
        z = (a[s == 1] * 4096).astype(np.int64)
        u = z.sum(axis=0)
        pair = (sum(int(t) ** 2 for t in u) - int(np.sum(z * z))) // 2
        linear = int((h[s == 1].astype(float) * 2**24).sum())
        values.append((linear + pair) * 2.0**-24 + c)
    return np.array(values)


if __name__ == "__main__":
    import torch
    from torchising.low_rank_ridge import Ridge

    v, seq, bias = make(519639)
    job = Ridge(torch.from_numpy(v), device="cpu", seed=193)
    for w in seq:
        ans = job.step(torch.from_numpy(w), offset=torch.from_numpy(bias))
        y = score(v, w, ans.best_solution.numpy(), bias)
        np.testing.assert_array_equal(y, ans.best_energy.numpy())
        print(float(y.mean()))
