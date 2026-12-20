from time import perf_counter
import torch
from statistics import median

g = torch.Generator().manual_seed(33)
for kind in ["cpu", "pinned", "cuda"]:
    samples = []
    if kind == "cuda":
        g = torch.Generator(device="cuda").manual_seed(33)
    for _ in range(40):
        opts = dict(
            device="cuda" if kind == "cuda" else "cpu",
            pin_memory=kind == "pinned",
            generator=g,
        )
        t = perf_counter()
        x = torch.randint(2, (64, 2048), dtype=torch.uint8, **opts).to(
            "cuda", torch.float32, non_blocking=True
        )
        i = torch.randint(2048, (64, 2000), dtype=torch.int32, **opts).to(
            "cuda", non_blocking=True
        )
        u = torch.rand((64, 2000), **opts).to("cuda", non_blocking=True)
        torch.cuda.synchronize()
        samples.append(1000 * (perf_counter() - t))
    print(kind, median(samples))
