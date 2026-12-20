"""Warm end-to-end MPS call latency on fixed integer workloads (solve call only)."""

import statistics as st
import time
import torch
import torchising as ti

torch.set_num_threads(1)
CASES = [
    ("dense16", 1, 16, 16),
    ("dense64", 1, 64, 64),
    ("dense256", 1, 256, 256),
    ("dense512", 1, 512, 512),
    ("dense1024", 1, 1024, 1024),
    ("fm512_rank8", 1, 512, 8),
    ("fm128_rank64", 1, 128, 64),
    ("batch32_fm128_rank8", 32, 128, 8),
    ("batch8_dense256", 8, 256, 256),
]
if not torch.backends.mps.is_available():
    raise SystemExit("MPS is not available")
for case, b, n, k in CASES:
    g = torch.Generator().manual_seed(354)
    a = torch.randint(-2, 3, (b, n, k), generator=g).float()
    w = torch.randint(-2, 3, (b, n), generator=g).float()
    low = n != k
    sa = ti.SimulatedAnnealing("mps", 64, 512, 0)
    (sa.solve_low_rank(a, w) if low else sa.solve(a))
    times = []
    for seed in range(16):
        st0 = time.perf_counter()
        sa = ti.SimulatedAnnealing("mps", 64, 512, seed)
        out = sa.solve_low_rank(a, w) if low else sa.solve(a)
        times.append((time.perf_counter() - st0) * 1000)
    energy = out.best_energy.cpu()
    energy = energy[0].item() if b == 1 else energy.mean().item()
    print(
        f"{case:22s} median_ms={st.median(times):8.3f} "
        f"energy={energy:10.2f} accepted={out.accepted_moves} "
        f"backend={out.solver_metadata['backend']}"
    )
