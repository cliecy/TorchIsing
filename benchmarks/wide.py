"""Paired CUDA timing against an archived copy of the published release."""

import json, time, torch, triton, baseline021, torchising
from pathlib import Path

path = Path("wide-async.jsonl")
done = (
    {(r["n"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
    if path.exists()
    else set()
)
for n in (1024, 1536, 2048, 4096, 8192):
    g = torch.Generator().manual_seed(32 + n)
    q = torch.randint(-2, 3, (n, n), generator=g, dtype=torch.int8).float().cuda()
    for seed in range(-1, 30):
        if (n, seed) in done:
            continue
        pair = {}
        states = []
        for module in (
            [baseline021, torchising] if seed % 2 else [torchising, baseline021]
        ):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            out = module.SimulatedAnnealing("cuda", 64, 2000, seed).solve(q)
            x = out.best_solution.cpu()
            e = out.best_energy.item()
            ms = (time.perf_counter() - start) * 1000
            pair[module.__name__] = dict(
                ms=ms,
                extra_bytes=torch.cuda.max_memory_allocated() - base,
                prep_ms=out.preprocessing_time * 1000,
                backend=out.solver_metadata["backend"],
            )
            states.append((out.solutions.cpu(), out.energies.cpu(), out.accepted_moves))
            del out
        assert states[0][2] == states[1][2]
        assert all(torch.equal(states[0][i], states[1][i]) for i in (0, 1))
        y = x.cuda().double()
        assert (y @ q.double() @ y).item() == e
        if seed >= 0:
            with path.open("a") as f:
                print(
                    json.dumps(
                        dict(
                            n=n,
                            seed=seed,
                            energy=e,
                            accepted=states[0][2],
                            torch=torch.__version__,
                            triton=triton.__version__,
                            **pair,
                        )
                    ),
                    file=f,
                )
        if seed == 0:
            print(n, pair, flush=True)
