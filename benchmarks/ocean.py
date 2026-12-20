"""CPU FP64 comparison from dense NumPy Q to best sample."""

import time, json, sys
from pathlib import Path
import dimod
from dwave.samplers import SimulatedAnnealingSampler
import numpy as np
import torch
import torchising as ti

torch.set_num_threads(1)
sampler = SimulatedAnnealingSampler()
holdout = "--holdout" in sys.argv
path = Path("holdout.jsonl" if holdout else "ocean.jsonl")
done = (
    {
        (r["n"], r["instance"], r["seed"], r["method"])
        for r in map(json.loads, path.read_text().splitlines())
    }
    if path.exists()
    else set()
)
for n in (16, 128):
    for instance in range(5):
        q = (
            np.random.default_rng((1900 if holdout else 900) + instance)
            .integers(-2, 3, (n, n))
            .astype(np.float64)
        )
        opt = None
        if n == 16:
            bits = ((np.arange(65536)[:, None] >> np.arange(n)) & 1).astype(float)
            opt = float(((bits @ q) * bits).sum(1).min())
        for seed in range(31):
            methods = ["native", "ocean", "ocean_random"]
            if holdout:
                methods.append("sequential")
            for name in methods[seed % len(methods) :] + methods[: seed % len(methods)]:
                if (n, instance, seed, name) in done:
                    continue
                t = time.perf_counter()
                if name in ("native", "sequential"):
                    out = ti.SimulatedAnnealing(
                        "cpu",
                        64,
                        512,
                        seed,
                        backend="native",
                        dtype=torch.float64,
                        order="sequential" if name == "sequential" else "random",
                    ).solve(q)
                    x = out.best_solution.numpy()
                    e = out.best_energy.item()
                else:
                    model = dimod.BinaryQuadraticModel.from_qubo(q)
                    sample = sampler.sample(
                        model,
                        num_reads=64,
                        num_sweeps=512 // n,
                        beta_range=(1.0, 1000.0),
                        randomize_order=name == "ocean_random",
                        seed=seed,
                    ).first
                    x = np.array([sample.sample[i] for i in range(n)])
                    e = float(sample.energy)
                ms = (time.perf_counter() - t) * 1000
                assert x @ q @ x == e
                if seed:
                    with path.open("a") as f:
                        print(
                            json.dumps(
                                dict(
                                    n=n,
                                    instance=instance,
                                    seed=seed,
                                    method=name,
                                    energy=e,
                                    opt=opt,
                                    ms=ms,
                                )
                            ),
                            file=f,
                        )
