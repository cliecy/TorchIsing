"""Time solve_sparse against repeated solves of one SparseModel.

python -m benchmarks.sparse_model bqp2500-1 G1 G58 bqp250-1
"""

import argparse
from statistics import median
from time import perf_counter
import torch
import torchising as ti
from .public_data import instances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("| Case | Search | `solve_sparse` | `SparseModel.solve` | Time saved |")
    print("|---|---|---:|---:|---:|")
    for name, b, (i, j, v), *_ in instances():
        if name not in args.cases:
            continue
        problem = dict(linear=b, maximize=True)
        model = ti.SparseModel((i, j), v, **problem)
        model.solve(sweeps=1)
        for reads, sweeps in ((8, 160), (1, 160), (1, 40)):
            cold, warm = [], []
            for seed in range(args.repeats):
                options = dict(num_replicas=reads, sweeps=sweeps, seed=seed)
                start = perf_counter()
                a = ti.solve_sparse((i, j), v, **problem, **options)
                middle = perf_counter()
                c = model.solve(**options)
                end = perf_counter()
                assert torch.equal(a.solutions, c.solutions)
                cold.append(1000 * (middle - start))
                warm.append(1000 * (end - middle))
            x, y = median(cold), median(warm)
            print(
                f"| {name} | {reads}×{sweeps} | {x:.2f} ms | {y:.2f} ms | {1 - y / x:.0%} |"
            )


if __name__ == "__main__":
    main()
