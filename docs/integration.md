# Choosing a solver

Use the original `torchising.solve` for existing applications. To opt into
automatic selection, import `solve` from `torchising.recommend`. It minimizes
by default. Set `maximize=True` to reverse the direction. Pass one model.

| Input | Objective before adding offset | Example |
| --- | --- | --- |
| Q | Binary xᵀQx, both triangles count | [CPU example](../examples/frontier_start.py) |
| J and linear | Spins ±1, sᵀJs + linearᵀs | [Dense and factor routes](../examples/recommend.py) |
| V and linear | Binary linear term plus pairwise row dot products for i < j | [Factor search](../examples/factor_routes.py) |
| indices, values and linear | Binary linear term and one contribution per COO edge | [Sparse search](../examples/sparse_routes.py) |

Use a nonnegative integer seed below 2⁶³. Inspect `solver_metadata` for
the chosen route. `budget="short"` and `"long"` select effort levels.
Measure time to a verified result including setup, transfers and synchronization.
A late answer misses the deadline even if it improves the score.

For repeated searches on fixed inputs, try PreparedPortfolio for low-rank
models or SparseAnytime for CPU graphs with native extensions. Keep input
storage unchanged during reuse. Rebuild after changes. For fixed factors
and changing linear terms see FactorTracker in [these examples](../examples/frontier_tasks.py).
These are separate interfaces. The same file shows a black-box callback and
a low-rank bound. Check the certificate and whether the gap closed before
claiming optimality. Heuristics can miss the optimum. Near ties and extreme
scales warrant independent checks on the original coefficients.

The existing sparse APIs keep their signatures. Unsafe integer conversions
and nonfinite offsets can now raise errors. Correcting cancellation can
change reported totals and the order of close candidates.
