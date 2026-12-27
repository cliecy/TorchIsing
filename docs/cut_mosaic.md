# MosaicCut

Use CUDA PyTorch and CuPy with the same graph and integer limits as
[IslandCut](cut_islands.md). This optional policy keeps the highest
verified score across independent population restarts.

```python
from torchising.cut_mosaic import MosaicCut
p = MosaicCut(([0,1,2],[1,2,0]), [1,-2,3], n=3)
for seed in range(12):
    r = p.step(seed)
    print(p.last_move, r.best_energy.item(), r.best_solution.tolist())
```

Each synchronous step runs one batch. Vary seeds between calls. After
seven batches without strict improvement of the current population's best,
the next call starts a fresh population, alternating swell and wide.
The prepared graph is shared. The historical best never seeds the next
population. The result is a CPU copy. This is a heuristic without a deadline
or optimality guarantee. A restart can discard useful local progress.

Prepare CPU endpoint arrays and signed integer weights, one row per
edge. Repeated and reversed edges add, loops score zero. Use a fresh
object per independent trial. For continuous search without this restart
policy use IslandCut. Reserve time for several populations, graph setup,
CUDA initialization, first kernel compilation and synchronized returns.
Short runs may never restart. No advantage at a fixed budget is assured.
For the example, independently check the original edge list after a step:

```python
x = r.best_solution.tolist()
assert r.best_energy.item() == sum(
    w for i, j, w in [(0, 1, 1), (1, 2, -2), (2, 0, 3)] if x[i] != x[j]
)
```
