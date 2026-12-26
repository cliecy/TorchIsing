"""Installed package examples. Add --cuda for CuPy on one visible GPU."""

import sys
from torchising.sparse_structure import (
    SparseStructure,
    solve_sparse_structure,
    verify_structure,
)
from torchising.cut_latency import QuickCut


def main():
    args = dict(indices=([0, 1], [1, 2]), values=[-7, 4], linear=[1, 1, -3], offset=2)
    result = solve_sparse_structure(**args, seed=17)
    print("Verified minimum", verify_structure(result, **args))
    with SparseStructure(**args, width=-1) as graph:
        for seed in (17, 18):
            print("Incumbent", graph.step(seed).best_energy.item())
    if "--cuda" in sys.argv:
        from math import fsum

        i, j, w = [0, 1, 2, 1], [1, 2, 0, 0], [4.0, -2.0, 1.0, -1.0]
        search = QuickCut((i, j), w, n=3)
        for seed in (12, 13):
            ans = search.step(seed)
            x = ans.best_solution.tolist()
            assert ans.best_energy.item() == fsum(
                c for u, v, c in zip(i, j, w) if x[u] != x[v]
            )
            print("Cut", x, ans.best_energy.item())


if __name__ == "__main__":
    main()
