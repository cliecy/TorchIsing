"""Fixed dense v0.3 configuration with and without extra local descent."""

import json, time
from pathlib import Path
import numpy as np
import torch
import torchising as ti
from .public_data import instances

torch.set_num_threads(1)
path = Path("public-gpu.jsonl")
done = (
    {
        (r["case"], r["seed"], r["method"])
        for r in map(json.loads, path.read_text().splitlines())
    }
    if path.exists()
    else set()
)
for case, b, (i, j, v), check, sha in instances():
    n = len(b)
    if n > 8192:
        print("Outside fused width", case, n, flush=True)
        continue
    for seed in range(11):
        for polish in [True, False] if seed % 2 else [False, True]:
            method = "refine" if polish else "dense"
            if (case, seed, method) in done:
                continue
            row = dict(case=case, n=n, method=method, seed=seed, sha256=sha)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            try:
                q = np.zeros((n, n), dtype=np.float32)
                q[i, j] = v
                np.fill_diagonal(q, b)
                result = ti.solve(
                    q, device="cuda", maximize=True, seed=seed, polish=polish
                )
                x = result.best_solution.cpu().numpy()
                score = result.best_energy.item()
                row.update(
                    ms=1000 * (time.perf_counter() - t),
                    peak=torch.cuda.max_memory_allocated(),
                    moves=result.solver_metadata["polish_moves"],
                )
                assert check(x) == score, (score, check(x))
                row.update(
                    score=score, bits=np.packbits(x.astype(np.uint8)).tobytes().hex()
                )
                del result, q
            except Exception as exc:
                row["error"] = repr(exc)
                print(case, method, repr(exc), flush=True)
            if seed:
                with path.open("a") as f:
                    print(json.dumps(row), file=f)
    print(case, flush=True)
