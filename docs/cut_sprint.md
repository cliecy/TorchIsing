# SprintCut

Opt-in signed Max-Cut for CPU edge arrays. Build with the native C++
extensions enabled. Install the sparse-gpu extra for CUDA continuation.

```python
from torchising.cut_sprint import SprintCut

search = SprintCut(([0, 1, 2], [1, 2, 0]), [4, -2, 3], n=3)
for seed in range(4):
    result = search.step(seed)
    print(result.best_energy.item(), result.best_solution.tolist())
    if search.complete:
        break
```

Indices are zero-based, with 1 to 32768 vertices. An optional boolean
mask selects rows. Each crossing row counts once, duplicates add and
loops contribute zero. Results contain CPU bits and an FP64 score.
Use a new object per independent trial. Each step returns a snapshot.
Wall-clock budgets must include construction and all steps through return.
There is no hard deadline. The first step needs no CUDA context.

For integral inputs with absolute weight sum below 2^29 the optional
native planner removes up to 30 high-degree vertices, linearizes disjoint
paths and pins an additional vertex per residual cycle as needed. Each
path vertex may have up to four incident boundary rows. The opening scans
up to 128 boundary assignments together, fixing the first boundary bit by
complement symmetry. A two-state path DP maximizes the two possible final
bits at each position. The winning trace supplies the assignment. Later
batches continue the same odd-stride permutation on CUDA or, with explicit
device="cpu", on CPU. Empty residuals stay on CPU. Only complete enumeration
sets complete=True. That flag describes the computation and is not a
standalone proof. Enumeration is exponential in boundary size.

If planning fails, the default route opens by conditional expectation
on CPU, then lazily builds QuickCut for CUDA search and component fusion.
A first answer can be weak. CUDA steps inherit QuickCut's device, numeric
and coloring limits and may fail even after a CPU result. Explicit CPU
mode rejects graphs outside the native path route. No default API changes.

Run `python -I examples/sprint_cut.py` from the checkout after installing
the wheel. This example needs the optional `_sprint` module. The general
opening requires `_opening`. Without those extensions the package remains
importable, but the respective searches are unavailable. The default
device requests CUDA continuation, even though the first answer is on CPU.
Use a new object when changing the graph. Each path step may repeat a score.

For an optional randomized CPU opening see [FlashCut](cut_flash.md).
