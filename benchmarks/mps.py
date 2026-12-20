"""Warm end-to-end MPS call latency on fixed integer workloads (construction through host winner retrieval)."""

from unittest.mock import patch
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
if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
    raise SystemExit("This benchmark requires MPS with torch.mps.compile_shader")
for case, b, n, k in CASES:
    g = torch.Generator().manual_seed(354)
    a = torch.randint(-2, 3, (b, n, k), generator=g).float()
    w = torch.randint(-2, 3, (b, n), generator=g).float()
    low = n != k
    times = {"legacy": [], "cooperative": []}
    for seed in range(-1, 16):
        results = {}
        for mode in list(times) if seed % 2 else reversed(times):
            limit = 0 if mode == "legacy" else ti.COOP_LIMIT
            with patch.object(ti, "COOP_LIMIT", limit):
                torch.mps.synchronize()
                start = time.perf_counter()
                sa = ti.SimulatedAnnealing("mps", 64, 512, seed, backend="metal")
                out = sa.solve_low_rank(a, w) if low else sa.solve(a)
                winner = out.best_solution.cpu()
                score = out.best_energy.cpu()
                elapsed = (time.perf_counter() - start) * 1000
            if seed >= 0:
                times[mode].append(elapsed)
            results[mode] = (winner, score, out.accepted_moves)
        old, new = results.values()
        if not (
            torch.equal(old[0], new[0])
            and torch.equal(old[1], new[1])
            and old[2] == new[2]
        ):
            raise AssertionError(f"Metal mismatch in {case}, seed={seed}")
    print(
        f"{case:22s} legacy_ms={st.median(times['legacy']):8.3f} "
        f"cooperative_ms={st.median(times['cooperative']):8.3f} matched=16/16"
    )
