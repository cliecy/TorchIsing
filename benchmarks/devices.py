"""Compare identical integer objectives and proposal streams, host to host."""

import sys, json, time
from pathlib import Path
import torch
import torchising as ti

torch.set_num_threads(1)
for device in sys.argv[1:]:
    path = Path(f"devices-{device}.jsonl")
    done = (
        {
            (row["case"], row["seed"])
            for row in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    for case, b, n, k in [
        ("dense16", 1, 16, 16),
        ("dense256", 1, 256, 256),
        ("fm512", 1, 512, 8),
        ("batch", 32, 128, 8),
    ]:
        g = torch.Generator().manual_seed(354)
        a = torch.randint(-2, 3, (b, n, k), generator=g).float()
        w = torch.randint(-2, 3, (b, n), generator=g).float()
        q = a.double()
        if n != k:
            q = q @ q.mT / 2
            q.diagonal(dim1=1, dim2=2).copy_(w)
        opt = None
        if n == 16:
            bits = ((torch.arange(65536)[:, None] >> torch.arange(n)) & 1).double()
            opt = float(((bits @ q[0]) * bits).sum(1).min())
        for seed in range(-1, 10):
            if (case, seed) in done:
                continue
            start = time.perf_counter()
            sa = ti.SimulatedAnnealing(device, 64, 512, seed)
            out = sa.solve(a) if n == k else sa.solve_low_rank(a, w)
            x = out.best_solution.cpu().double()[:, None]
            e = out.best_energy.cpu().tolist()
            ms = (time.perf_counter() - start) * 1000
            assert (x @ q @ x.mT).flatten().tolist() == e
            if seed >= 0:
                with path.open("a") as f:
                    print(
                        json.dumps(
                            dict(
                                case=case,
                                seed=seed,
                                ms=ms,
                                energy=e,
                                accepted=out.accepted_moves,
                                opt=opt,
                                torch=torch.__version__,
                                **out.solver_metadata,
                            )
                        ),
                        file=f,
                    )
