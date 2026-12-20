"""Run one or more methods in rotating order, keeping all completed trials."""

import sys, time, json
from pathlib import Path
import numpy as np
from .public_data import instances


def run(methods, split):
    fresh = split in ("fresh", "unseen")
    from .unseen import panel

    source = panel if split == "unseen" else instances
    external = {"ocean", "jij", "ocean80", "jij80"}
    if set(methods) & external:
        import dimod
        from dwave.samplers import SimulatedAnnealingSampler

        ocean = SimulatedAnnealingSampler()
    if set(methods) & {"jij", "jij80"}:
        import openjij

        jij = openjij.SASampler()
    if set(methods) - external:
        import torchising as ti
    paths = {m: Path(f"public-{m}-{split}.jsonl") for m in methods}
    done = {
        (r["case"], r["seed"], m)
        for m, path in paths.items()
        if path.exists()
        for r in map(json.loads, path.read_text().splitlines())
    }
    for ordinal, (name, b, edges, check, sha) in enumerate(source()):
        if not fresh and (ordinal % 5 == 0) != (split == "dev"):
            continue
        i, j, v = edges
        for seed in range(101, 111) if fresh else range(1, 11):
            offset = (seed + ordinal) % len(methods)
            for method in methods[offset:] + methods[:offset]:
                if (name, seed, method) in done:
                    continue
                row = dict(
                    case=name,
                    n=len(b),
                    edges=len(i),
                    seed=seed,
                    method=method,
                    sha256=sha,
                )
                start = time.perf_counter()
                try:
                    if method in external:
                        model = dimod.BinaryQuadraticModel.from_numpy_vectors(
                            -b, (i, j, -v), 0.0, dimod.BINARY
                        )
                        sampler = ocean if method.startswith("ocean") else jij
                        result = sampler.sample(
                            model,
                            num_reads=8,
                            num_sweeps=160
                            if fresh
                            else (80 if method.endswith("80") else 20),
                            seed=seed,
                        )
                        best = int(result.record.energy.argmin())
                        x = result.record.sample[best].copy()
                        score = -float(result.record.energy[best])
                        if result.variables != range(len(b)):
                            order = np.asarray(result.variables)
                            x = x[np.argsort(order)]
                    else:
                        out = ti.solve_sparse(
                            (i, j),
                            v,
                            linear=b,
                            maximize=True,
                            num_replicas=8,
                            sweeps={
                                "long": 48,
                                "plus": 80,
                                "extended": 160,
                                "hybrid": 160,
                            }.get(method, 20),
                            seed=seed,
                            mode={
                                "base": "single",
                                "ti": "pairs",
                                "hybrid": "hybrid",
                            }.get(method, "shuffle"),
                        )
                        x = out.best_solution.numpy()
                        score = out.best_energy.item()
                    row["ms"] = 1000 * (time.perf_counter() - start)
                    if fresh:
                        row["method"] += "_fresh"
                    if method == "hybrid":
                        row["details"] = out.solver_metadata
                    assert check(x) == score, (check(x), score)
                    row["score"] = score
                    row["bits"] = np.packbits(x.astype(np.uint8)).tobytes().hex()
                except Exception as exc:
                    row["error"] = repr(exc)
                    print(name, method, row["error"], flush=True)
                with paths[method].open("a") as f:
                    print(json.dumps(row), file=f)
        print(name, flush=True)


if __name__ == "__main__":
    run(sys.argv[2:], sys.argv[1])
