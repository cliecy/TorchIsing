# Compact transfer for small square grids

Use separate source tasks with identical grid indexing, approximately
orientation-independent local interactions and comparable scalar rewards.
This is direct binary black-box maximization. It does not fit an FM
or solve an Ising Hamiltonian. No defaults or package entry points change.

```python
from torchising.layout_compact import (
    fit_compact_layout, optimize_compact_layout, source_designs,
)

# Four source functions and one unseen target, all independently evaluated.
X = source_designs(side=8, count=1000)
Y = [[source(row.copy()) for source in sources] for row in X]
prior = fit_compact_layout(X, Y)
result = optimize_compact_layout(target, prior, seed=4, aligned=True)
print(result["calls"], result["value"], result["best"])
```

Run `python -m examples.compact_layout` for a complete demonstration
with synthetic callbacks. Source queries are extra. A thousand designs
on four sources cost 4,000 calls. For a smaller bank use count=200,
or provide your own separately acquired binary designs and measurements.
Passing a vector of rewards is equivalent to providing one source.

The fitted prior stores a regression and a short list of layouts found
by searching its predictions. The target always pays for uniform random
initial measurements before consulting that prior. Two batches try
prototype masks. Later batches update a model of local residuals, look
ahead through promising swaps and avoid redundant probe directions.
All four candidates are fixed before their batch starts. Only a measured
design can be returned. The default uses 24 + 10 × 4 unique calls.

Set `aligned=True` only if the physical correspondence is known.
The default checks correlation with observed rewards after accounting
for site count. Below 0.66 it falls back to history-only local ridge
with separate evidence for additions and removals. The test cannot
identify a permutation or guarantee safety on unrelated tasks.
When correspondence is known to be absent use a pure black-box search.
The dense regression and neighborhood scoring are meant for modest
grids. The procedure trades additional computation for query quality.

With the installed wheel, run `python -I examples/compact_layout.py` from
the checkout. The example pays 800 source calls (200 masks on four
independent sources) and 64 target calls. Fitting and prototype search
also cost CPU time. The optional module shares grid features with
[layout search](layout_search.md), the agreement check with
[guarded transfer](guarded_layout.md), and the existing local ridge code.
Neither other entry point needs a compact prior. Use a side of at least
three for generated designs and keep the budget within the binary domain.
