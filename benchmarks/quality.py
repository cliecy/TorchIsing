"""Measure the additional work and quality of polishing, outside parity trials."""

from pathlib import Path
import json, time
import torch
import torchising as ti

path = Path("quality.jsonl")
done = (
    {(r["kind"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
    if path.exists()
    else set()
)
n = 1536
for kind in ["planted", "random"]:
    for seed in range(-1, 30):
        if (kind, seed) in done:
            continue
        g = torch.Generator().manual_seed(2026 + seed)
        q = torch.randint(-2, 3, (n, n), generator=g).float()
        optimum = None
        if kind == "planted":
            w = q.triu(1).abs()
            w = w + w.T
            gauge = 2 * torch.randint(2, (n,), generator=g).float() - 1
            signed = w * gauge[:, None] * gauge
            q = -signed
            q.diagonal().copy_(signed.sum(1))
            target = (gauge.double() + 1) / 2
            optimum = float(target @ q.double() @ target)
        q = q.cuda()
        row = dict(kind=kind, seed=seed, optimum=optimum)
        for limit in [0, n] if seed % 2 else [n, 0]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = ti.solve(q, device="cuda", seed=seed, polish=limit)
            x = out.best_solution.cpu()
            e = out.best_energy.item()
            ms = (time.perf_counter() - start) * 1000
            y = x.cuda().double()
            assert (y @ q.double() @ y).item() == e
            if optimum is not None:
                assert e >= optimum
            row["polished" if limit else "plain"] = dict(
                energy=e, ms=ms, moves=out.solver_metadata["polish_moves"]
            )
        assert row["polished"]["energy"] <= row["plain"]["energy"]
        if seed >= 0:
            with path.open("a") as f:
                print(json.dumps(row), file=f)
