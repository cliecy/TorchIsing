"""Batched, synchronous black-box adapters."""

from time import perf_counter

import numpy as np
import torch

import torchising as ti
from torchising.fmqa import Population, Samples, evaluate


def expand(v, w):
    q = (v @ v.transpose(0, 2, 1)) * 0.5
    i = np.arange(w.shape[1])
    q[:, i, i] = w
    return q


def adapter(name, device="cpu", replicas=16, sweeps=4):
    if name in ("population", "warm", "reset", "diverse", "local", "guided"):
        mode = {"population": "off", "warm": "keep"}.get(name, "reset")
        return Population(warm=mode, device=device)
    if name in ("hill", "merge"):
        name = "random"
    if name == "original_guided":
        name = "original"
    if name == "search_guided":
        name = "search"
    if name == "ocean":
        import dimod
        from dwave.samplers import SimulatedAnnealingSampler

        sampler = SimulatedAnnealingSampler()
    if name == "search":
        from torchising.low_rank_search import solve_low_rank_search

    def solve(v, w, offset, maximize, seed):
        start = perf_counter()
        b, n = w.shape
        if name == "random":
            x = np.random.default_rng(seed).integers(2, size=(b, replicas, n))
            e = evaluate(v, w, offset, x)
            order = np.argsort(-e if maximize else e)
            return Samples(
                np.take_along_axis(x, order[..., None], 1),
                np.take_along_axis(e, order, 1),
            )
        if name == "ocean":
            sign = -1 if maximize else 1
            bits, energies = [], []
            prep = 0.0
            for j in range(b):
                a = perf_counter()
                i, k = np.triu_indices(n, 1)
                pairs = (v[j] @ v[j].T)[i, k]
                model = dimod.BinaryQuadraticModel.from_numpy_vectors(
                    sign * w[j], (i, k, sign * pairs), sign * offset[j], dimod.BINARY
                )
                prep += perf_counter() - a
                result = sampler.sample(
                    model, num_reads=replicas, num_sweeps=sweeps, seed=seed + j
                )
                order = np.argsort(result.record.energy)
                bits.append(
                    result.record.sample[order][:, np.argsort(result.variables)]
                )
                energies.append(result.record.energy[order] * sign)
            return Samples(np.array(bits), np.array(energies), {"prep_s": prep})
        kw = {"device": device, "seed": seed, "maximize": maximize, "offset": offset}
        if name == "search":
            result = solve_low_rank_search(v, w, **kw)
            expand_s = 0.0
        else:
            kw.update(
                num_replicas=replicas,
                steps=sweeps * n,
                dtype=torch.float64 if device == "cpu" else torch.float32,
            )
            if name == "dense":
                q = expand(v, w)
                expand_s = perf_counter() - start
                result = ti.solve(q, **kw)
            elif name == "original":
                expand_s = 0.0
                result = ti.solve_low_rank(v, w, **kw)
            else:
                raise ValueError(name)
        if device == "cuda":
            torch.cuda.synchronize()
        return Samples(
            result.solutions.cpu().numpy(),
            result.energies.cpu().numpy(),
            {
                "prep_s": expand_s + result.preprocessing_time,
                "internal_s": result.runtime,
                "backend": result.solver_metadata.get("backend"),
            },
        )

    return solve
