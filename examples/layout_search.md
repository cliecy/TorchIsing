# Transfer optimization for aligned square layouts

Use this opt-in module when independently scored source designs are
available and a bit is a known row-major grid cell. It maximizes a finite
scalar callback with a prior learned from source rewards and a local
linear fit to paid target residuals. It does not solve an Ising model.
Keep the default black-box baselines when no aligned training data exist.

```python
from torchising.layout_search import fit_layout, optimize_layout

# X has shape (designs, side**2). Y contains a reward per row, or
# one column per aligned source instance with comparable reward scale.
prior = fit_layout(X, Y)
result = optimize_layout(target, prior, seed=7)
print(result["best"], result["value"], result["calls"])
```

Run `python -m examples.layout_training` for a synthetic example that
generates training responses, counts them separately and optimizes a
new target. The helper `train_layout(sources, side=8)` accepts independent
source callbacks and returns a prior and the extra training call count.
It explores one greedy chain, up to three one- and two-bit neighborhoods
and 2,048 random masks. Source costs can far exceed the 64 target calls.
Do not use the target or evaluation labels to construct the prior.

The default starts with 24 random unique designs, tries rotations and
reflections of the best average source mask in two batches of four,
then tests single changes, nearby exchanges and combinations of successful
edits for eight batches. The score bonus measures uncertainty heuristically.
The measured incumbent alone is returned. Expect poor transfer if
orientation or boundaries matter differently, if coordinates are shuffled,
or if source and target differ materially. Dense linear algebra takes
cubic time in the site count. Use modest grids. Existing APIs are unchanged.

Pass `beam=True` to jointly rescore disjoint pairs from the best 14
edits under each of two rankings, one with an uncertainty bonus and
one without. This adds computation and can change results in either
direction. It does not change the number of calls or the source prior.

The training helper is exported by `torchising.layout_search`. Each callback
receives a fresh one-dimensional NumPy mask. A successful run returns a
dictionary containing a list of bits, its observed scalar value and the
number of distinct target calls. Exceptions propagate and already executed
calls still cost budget. The budget counts evaluations, not elapsed time.
