"""Paired sparse GPU trials beyond the fused dense width."""

import json, time, sys
from pathlib import Path
import numpy as np
from .public_data import instances
import torchising as ti

dev = sys.argv[1]
path = Path(f"public-{dev}.jsonl")
done = (
    {(r["case"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
    if path.exists()
    else set()
)
for case, b, (i, j, v), check, sha in instances():
    if len(b) <= 8192:
        continue
    for seed in range(11):
        if (case, seed) in done:
            continue
        start = time.perf_counter()
        out = ti.solve_sparse((i, j), v, linear=b, maximize=True, device=dev, seed=seed)
        x = out.best_solution.cpu().numpy()
        e = out.best_energy.item()
        ms = 1000 * (time.perf_counter() - start)
        assert check(x) == e, (case, seed, e, check(x))
        if seed:
            with path.open("a") as f:
                print(
                    json.dumps(
                        dict(
                            case=case,
                            n=len(b),
                            method=dev,
                            seed=seed,
                            sha256=sha,
                            score=e,
                            ms=ms,
                            bits=np.packbits(x.astype(np.uint8)).tobytes().hex(),
                        )
                    ),
                    file=f,
                )
    print(case, flush=True)
