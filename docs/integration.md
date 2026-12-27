# Choosing a solver

Use the original `torchising.solve` for existing applications. To opt into
automatic selection, import `solve` from `torchising.recommend`. It minimizes
by default. Set `maximize=True` to reverse the direction. Pass one model.

| Input | Objective before adding offset | Example |
| --- | --- | --- |
| Q | Binary xᵀQx, both triangles count | [CPU example](../examples/frontier_start.py) |
| J and linear | Spins ±1, sᵀJs + linearᵀs | [Spin convention](algorithms.md#objectives-and-conventions) |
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

## What ships and what to reuse

The [core API](../README.md#api-overview) and optional Python solvers
ship together. Import optional modules explicitly. Run the
[examples](../examples/README.md) from a matching checkout.
[Standalone tools](source-tools.md) require source. Only some need a separate build.

| Task | First call | Reuse and limits |
|---|---|---|
| One matrix or spin model | `torchising.solve(Q)` or `torchising.solve_ising(J, h)` | CPU fallback uses PyTorch. For repeated CUDA work see checkpoints below. |
| Fixed binary FM | `torchising.solve_low_rank(V, w)` | For repeated minimization keep a PreparedPortfolio. Rebuild when inputs change. |
| Changing w only | [Flux](flux.md) with `device="cpu"` | Reuse the tracker. [Ridge](flux_ridge.md) adds optional corrections, unrelated to black-box ridge fitting. |
| Sparse binary COO | `torchising.solve_sparse((i,j), v, linear=b)` | CPU hybrid requires native code. Use unique undirected pairs and put diagonal terms in b. CPU colored mode needs no extension but uses FP32 and degree ≤128. |
| Verified minimum | [FM bound example](../examples/frontier_tasks.py) | Verify against the original input. A positive gap leaves optimality open. Nonempty sparse flow needs the flow extension. |
| Measured binary reward | [Anchor](../examples/binary_anchor.py) maximizes a finite scalar | Charge callbacks even on failure. A fresh run repeats costs. [Layout transfer](../examples/compact_layout.md) needs independently trained, aligned layouts. |

For a cut, maximize the weights of crossing edges. This differs from a
binary COO product. Recheck original rows. Use [paired trials](paired.md)
to compare turnaround and quality separately.

## Dense checkpoints

Run `python -I examples/dense_checkpoints.py` after installing this checkout.
It verifies a CPU solution against the original asymmetric QUBO and offset.
Add `--cuda` for all three explicit CUDA paths on SM80+ with compatible
PyTorch and Triton. Use a single square matrix with 1 to 8192 rows.
Omit `h` for binary variables. Supply it for spins, even for a zero field.

* To reduce host transfers, set `selective=True` on DenseAnytime or
  solve_dense_anytime. The default is false. Every candidate is still
  scored in FP64. Only a safely separated winner can take the shortcut.
  Ambiguity or cancellation keeps the existing fallback, which can score
  finalists exactly using the represented coefficients.
* For one strong first result try [DenseRamp](dense_ramp.md) with
  `short=False`. To continue with local flips try [DenseWalk](dense_walk.md).
  Use their `checkpoints` methods to access these schedules. Calling
  inherited `run` does not select the walk.

A second improvement need not beat a stronger first answer. In a historical warmed RTX 5090
development comparison with independent CPU verification, no method
delivered by 5 ms. At 20 ms a prepared middle walk improved its own
incumbent in all 150 pairs but lost to the long ramp in 149. At 50 ms
the long walk won 127, tied 17 and lost 6 against the long ramp. Only
five matrices per family were sampled. These observations are specific to
that setup, do not measure this checkout and exclude the separate SIMD audit. Count late returns as
misses. Compilation, transfer and exact fallback may dominate a short run.

## Fixed or changing factor models

Run `python -I examples/factor_updates.py` to check both use cases on CPU.
These explicit entry points leave the automatic router unchanged.

* For one fixed minimization, [Azimuth](azimuth.md) starts on CPU.
  [Axis](axis.md) can explore compensating moves on correlated rows.
  Compare first answers before paying for repeated searches.
* [Meridian](meridian.md) defaults to a CPU answer followed by CUDA steps.
  Set `device="cpu"` for the whole run on CPU. Use `first="cuda"` only
  with a compatible SM80+ GPU and Triton. Include upload and compilation
  when comparing cold starts with warmed continuation.
* If only the linear terms change, [Flux](flux.md) can reuse a fixed V.
  Pass `device="cpu"` for CPU runs. Large jumps can force a full rebuild,
  and every update still scores and returns a complete solution. Compare
  solutions on the same updated objective. A previous score no longer applies.

Short deadlines can expire before the first answer. Local search may stagnate
or miss improvements on nearly dependent factors. See [FM verification](fm_verification.md)
for exact fallback limits. This checks scores, not global optimality.

## Signed graph cuts

[SprintCut](cut_sprint.md) can return a CPU opening before initializing
CUDA. Its CPU-only mode requires the optional native path solver and a
supported graph. For longer CUDA runs [IslandCut](cut_islands.md) maintains
a population across calls. [MosaicCut](cut_mosaic.md) can restart it after stalls.
Both CUDA population policies require compatible CuPy. Short runs can end
before any restart. All three maximize the original sum of crossing edge
weights. Measure construction, synchronization and edge-by-edge verification
before the cutoff. Keep late answers separate from timely results.

The [standalone integer tool](../tools/forest/README.md) uses an explicit
Linux C++17 build outside the Python package. Choose Chain for incremental
annealing or CutChain for optional two-parent fusion. The minimum cut
optimizes a lower bound on improvement, not the original global objective.

For small-separator integer cuts and an anchored QUBO reduction see [block certificates](cut_blocks.md).

[FlashCut](cut_flash.md) has an optional CPU opening. Wide weights or missing
`_flash` require `_opening` for the general opening. Without either, that
step raises RuntimeError. Run `python -I review/gate/gate.py --require-native`
from the checkout after installation to import all eight extensions. CPU
checks do not exercise CUDA continuation.

Source-only tools include [bounded block proofs](../tools/cube/README.md)
and [grouped ridge checks](../research/selection_channels/README.md).

### Repeated layouts and independent checks

For aligned row-major square layouts, train on separate source tasks and
count their evaluations separately. An optional feature table for sides
2–4 costs 976 × 2^(side²) bytes plus build scratch (61 MiB at side 4).
For a single solve, omit `geometry` to skip table construction. For repeated
solves, include the initial build in cold costs and charge all target calls
on every run. Different BLAS rounding can change near ties.

Build `GuardedGeometry(side)` yourself in the same trusted process and reuse
it unchanged. Frozen attributes and read-only NumPy arrays guard against
accidental writes only. See the [reuse precautions](../examples/guarded_layout.md#reusing-geometry).

```python
from torchising.layout_guard import (
    GuardedGeometry, optimize_guarded_layout, train_guarded_layout,
)

prior, training_calls = train_guarded_layout(
    [lambda x: x[:3].sum()], side=3, random_masks=32, seed=17
)
table = GuardedGeometry(3)
result = optimize_guarded_layout(lambda x: x[:4].sum(), prior,
                                 geometry=table, seed=42)
print(training_calls, result["calls"], result["value"])
```

See [integer layers](dense_layers.md) for dense finalist verification.
The [ring checks](../tools/swell_demo/README.md) and
[GP batch suggestions](../gpq/README.md) require a source checkout.
