"""Run on an idle CUDA device. Resume by keeping runs.jsonl."""

import json, time, pathlib
import torch, triton
from .v0 import IsingMachineSolver, TorchFM
from torchising import SimulatedAnnealing

path = pathlib.Path("runs.jsonl")
done = (
    {
        (d["n"], d["seed"], d["backend"])
        for d in map(json.loads, path.read_text().splitlines())
    }
    if path.exists()
    else set()
)
torch.set_num_threads(1)
r, s = 64, 512
for n, b in [(16, 1), (512, 1), (128, 16)]:
    torch.manual_seed(349)
    models = [TorchFM(n, 8).cuda() for _ in range(b)]
    with torch.no_grad():
        for model in models:
            model.factor_matrix.random_(-2, 3)
            model.lin.weight.random_(-2, 3)
            model.lin.bias.zero_()
    v = torch.stack([m.factor_matrix.detach() for m in models])
    w = torch.stack([m.lin.weight.detach().flatten() for m in models])
    for seed in range(-1, 10):
        for name in (
            ["v0", "torch", "triton"] if seed % 2 else ["triton", "torch", "v0"]
        ):
            if (n, seed, name) in done:
                continue
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            if name == "v0":
                ans = [
                    IsingMachineSolver(r, s, seed=seed + j).solve(m)
                    for j, m in enumerate(models)
                ]
                x = torch.stack([torch.from_numpy(a[0][0]) for a in ans])
                e = [a[1][0] for a in ans]
            else:
                out = SimulatedAnnealing(
                    "cuda", r, s, seed, backend=name
                ).solve_low_rank(v, w, True)
                x = out.best_solution.cpu()
                e = out.best_energy.tolist()
                del out
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated() - base
            q = v.double() @ v.double().mT / 2
            q.diagonal(dim1=1, dim2=2).copy_(w)
            y = x.cuda().double()[:, None]
            assert (y @ q @ y.mT).flatten().tolist() == e
            if n == 16:
                bits = (
                    (
                        torch.arange(65536, device="cuda")[:, None]
                        >> torch.arange(16, device="cuda")
                    )
                    & 1
                ).double()
                opt = float(((bits @ q[0]) * bits).sum(1).max())
            if seed >= 0:
                with path.open("a") as f:
                    print(
                        json.dumps(
                            dict(
                                n=n,
                                b=b,
                                seed=seed,
                                backend=name,
                                ms=ms,
                                extra_bytes=peak,
                                energy=e,
                                opt=opt if n == 16 else None,
                                torch=torch.__version__,
                                triton=triton.__version__,
                                cuda=torch.version.cuda,
                                gpu=torch.cuda.get_device_name(),
                            )
                        ),
                        file=f,
                    )
