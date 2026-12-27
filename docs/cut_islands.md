# IslandCut

This optional CUDA heuristic maximizes the sum of integral weights of
crossing rows. Supply CPU arrays and install CUDA-enabled PyTorch and
compatible CuPy. No external initial states or trained parameters are used.

```python
from torchising.cut_islands import IslandCut

search = IslandCut(([0, 1, 2], [1, 2, 0]), [1, 2, -3], n=3)
for seed in range(5):
    result = search.step(seed)
    print(result.best_energy.item(), result.best_solution.tolist())
```

Rows add, including reversed and repeated pairs. Loops never score.
Use up to 32768 vertices, 64 first-fit colors and total absolute weight
at most 2^50. QuickCut's other input and device limits apply. Each step
returns a fresh CPU copy of the best assignment so far and its FP64 score
checked on original rows. No optimality certificate or deadline guarantee.
Use a fresh object per trial and vary the integer seed (taken modulo 2^32)
between steps. GPU tie ordering can vary.

The search reuses QuickCut's coloring and ValleyCut's CUDA batch engine.
Eight cooling curves select survivors separately. The CPU archive compares
a cut with both orientations of its peers, aligns parents by absolute
weighted degree and retains up to 32 elites. GPU proposals use FP32 fields,
select on FP64 scores and include disagreement-component crossover.
Constraints on inherited spins are released before final cooling.

* `mode="deep"` alternates three-parent votes, hub perturbations and restarts.
* `mode="swell"` extends the same policy to 12288 sweeps per mature batch.
* `mode="wide"` (default) uses 256 replicas and a randomized consensus backbone.
* `mode="drift"` samples mates near a random overlap distance and temporarily
  fixes different hub assignments for each temperature group.

These are long-search settings. Measure end-to-end latency including graph
construction and synchronization when comparing to shorter solvers.

From the repository root, run `python -I examples/island_cut.py` to generate
a graph and check a baseline on CPU. Add `--cuda` to run the search and
rescore each returned cut. Construction requires CUDA and CuPy, even for
the first answer. Importing the module requires neither. For CUDA 12 with
a compatible PyTorch installation use `python -m pip install '.[sparse-gpu]'`.
The dense population workspace grows with vertex and replica counts.
Short deadlines may expire before the first answer. Compare a fresh
[SprintCut](cut_sprint.md) on the same edges before choosing a method.

See [MosaicCut](cut_mosaic.md) for an explicit restart policy.
