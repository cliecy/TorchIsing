"""Synthetic diagnostic. Uses the installed, unmodified simulated-bifurcation."""

import argparse, platform, json
from importlib.metadata import version, PackageNotFoundError
from unittest.mock import patch
import numpy as np
import torch
try:
    installed = version("simulated-bifurcation")
except PackageNotFoundError:
    installed = None
if installed != "2.0.0":
    raise SystemExit("Optional diagnostic requires simulated-bifurcation==2.0.0")

import simulated_bifurcation as sb
from simulated_bifurcation.optimizer.symplectic_integrator import (
    SymplecticIntegrator as SI,
)


def ring(seed, n=4096):
    r = np.random.default_rng(seed)
    w, p = r.uniform(0.15, 2.7), r.uniform(0.14, 0.32)
    i = np.arange(n)
    d = np.minimum(i, n - i)
    a = np.rint(
        (np.cos(w * d) + 0.65 * np.cos(np.sqrt(2) * w * d)) / (1 + d) ** p * 2**26
    ).astype("f") * np.float32(2**-26)
    a[0] = 0
    q = np.zeros((n, n), "f")
    for i in range(n):
        q[i, i:] = a[: n - i]
    return q


def model(q, h, sign, device):
    a = torch.as_tensor(q, device=device)
    b = torch.as_tensor(h, device=device)
    if sign == -1:
        a, b = -a, -b
    j = -2 * a
    if h.any():
        n = len(h)
        k = 32 * ((n + 511) // 512)
        t = j.new_zeros((n + k, n + k))
        t[:n, :n] = j
        t[n:, :n] = -b / k
        t[:n, n:] = (-b / k)[:, None]
        j = t
    return sb.Ising(j, device=device, dtype=torch.float32), a.double(), b.double()


def configure(dt, steps):
    sb.reset_env()
    if dt is not None:
        sb.set_env(time_step=dt, pressure_slope=1 / (steps * dt))


def run(m, seed, steps, mode, agents=64):
    torch.manual_seed(seed)
    return m.minimize(
        agents=agents,
        max_steps=steps,
        mode=mode,
        heated=False,
        early_stopping=False,
        verbose=False,
    )


def rank(pool, a, b):
    s = pool.T[:, : len(b)].double()
    s = torch.where((s @ b > 0)[:, None], -s, s)
    values = ((s @ a) * s).sum(1) + s @ b
    idx = values.argmin().reshape(1)
    return s.index_select(0, idx)[0], values.index_select(0, idx)[0]


def env():
    return dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=platform.python_version(),
        numpy=np.__version__,
        sb=version("simulated-bifurcation"),
        params=sb.get_env(),
    )


def demo(device, dt, steps, mode, seed, n):
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable, rerun with --device cpu")
    if n < 2 or steps < 1 or (dt is not None and not 0 < dt < float("inf")):
        raise SystemExit("expected n >= 2, steps >= 1, finite positive dt")
    configure(dt, steps)
    q = ring(seed, n)
    m, a, b = model(q, np.zeros(n, "f"), 1, device)
    print(
        json.dumps(
            dict(
                **env(),
                device=device,
                n=n,
                steps=steps,
                mode=mode,
                seed=seed,
                agents=64,
                torch_seed=427029,
            )
        )
    )
    original = SI.step
    records = []

    def inspect(self, *args, **kw):
        original(self, *args, **kw)
        records.append(
            torch.stack(
                [
                    f(t).sum()
                    for t in (self.position, self.momentum)
                    for f in (torch.isnan, torch.isinf)
                ]
            )
        )

    with patch.object(SI, "step", inspect):
        pool = run(m, 427029, steps, mode)
    prev = None
    for i, v in enumerate(torch.stack(records).tolist(), 1):
        if v != prev:
            print(i, "position NaN/Inf, momentum NaN/Inf", v)
        prev = v
    x, y = rank(pool, a, b)
    s = x.cpu().numpy()
    print(
        "all minus",
        int((pool == -1).all(0).sum()),
        "finite spins",
        bool(pool.isfinite().all()),
        "score",
        float(y),
    )
    if not np.isin(s, [-1, 1]).all() or float(y) != float(
        np.einsum("ij,i,j->", q, s, s, dtype=float)
    ):
        raise ValueError("invalid spins or original objective mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dt", type=float)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--mode", default="ballistic", choices=["ballistic", "discrete"])
    p.add_argument("--seed", type=int, default=982071)
    p.add_argument("--n", type=int, default=4096)
    torch.set_num_threads(1)
    demo(**vars(p.parse_args()))
