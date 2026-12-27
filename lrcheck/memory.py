"""Linux CPU smoke comparison for active search in two fresh processes."""

import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def peak():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("Linux VmHWM required")


def measure(rows):
    import runpy
    import numpy as np
    import torch
    from torchising.low_rank_active import solve_low_rank_active

    torch.set_num_threads(1)
    sample = runpy.run_path(str(Path(__file__).with_name("sample.py")))
    v, seq, bias = sample["make"](103, n=512, b=8)
    args = torch.from_numpy(v), torch.from_numpy(seq[0])
    offset = torch.from_numpy(bias)
    before = peak()
    calls = []
    bits = []
    for seed in range(11):
        start = perf_counter()
        ans = solve_low_rank_active(
            *args, offset=offset, device="cpu", prefix=True, memory_rows=rows,
            seed=seed, return_fp64=True,
        )
        ms = (perf_counter() - start) * 1000
        x = ans.best_solution.numpy()
        y = sample["score"](v, seq[0], x, bias)
        np.testing.assert_array_equal(y, ans.best_energy.numpy())
        calls.append(ms)
        bits.append(np.packbits(x.astype(np.uint8)).tobytes().hex())
    return dict(memory_rows=rows, baseline_kib=before, growth_kib=peak() - before,
                first_ms=calls[0], repeat_ms=calls[1:], bits=bits)


def compare():
    results = [
        json.loads(subprocess.check_output(
            [sys.executable, "-I", __file__, mode], text=True
        )) for mode in ("full", "chunk")
    ]
    a, b = (r.pop("bits") for r in results)
    print(json.dumps(dict(runs=results, equal_bits=[x == y for x, y in zip(a, b, strict=True)])))


if __name__ == "__main__":
    if sys.argv[1:] in (["full"], ["chunk"]):
        print(json.dumps(measure(None if sys.argv[1] == "full" else 2)))
    elif len(sys.argv) == 1:
        compare()
    else:
        raise SystemExit("usage: python -I lrcheck/memory.py")
