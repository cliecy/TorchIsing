# Guarded transfer for small square grids

Use this opt-in maximizer when binary sites have a proposed common
row-major layout, scalar rewards are finite and comparable, and
independent source measurements are available. The prior requires
a family with roughly rotation- and reflection-symmetric behavior.

```python
from torchising.layout_guard import fit_guarded_layout, optimize_guarded_layout

# X contains independent binary masks, one per row.
# Y contains one scalar per row or one column per source field.
prior = fit_guarded_layout(X, Y)
out = optimize_guarded_layout(target, prior, seed=11)
print(out["value"], out["best"], out["calls"], out["transfer"])
```

From the checkout after installation, run
`python -I examples/guarded_layout.py` for an example with source
callbacks, including a separate count of source evaluations. Fit only
on independent tasks. Those calls can exceed the online budget by orders
of magnitude. Supply a sequence of source callables to
`train_guarded_layout` or reuse historical designs with
`fit_guarded_layout`.

The default pays for 24 distinct uniform target observations, followed
by ten batches of four. Each batch is fixed before scoring any of its
members. The initial partial correlation between observed and predicted
reward, after removing a quadratic trend in site count from each,
decides once whether to transfer. Below 0.55 the method uses local
ridge and favors sites it has not probed. Otherwise it tries grid
symmetries, estimates residual site effects discounted by local density
and composes promising edits. Within each batch the estimated variance
is reduced along directions already selected. This is a heuristic
confidence measure. The returned mask always has a paid observation.

Use small grids because fitting and online linear solves are dense.
The gate may reject helpful priors or accept harmful ones. It cannot
learn a missing map. Use plain black-box methods when a correspondence
is known to be absent. This optimizer does not train a factorization
machine or solve Ising models. Existing package defaults are unchanged.

Import the training helper from `torchising.layout_guard`. The returned
dictionary also includes `agreement` and a Boolean `transfer`. Each callback
gets a fresh one-dimensional NumPy mask. With `initial >= 6` and `rounds >= 1`
a successful run pays for exactly `initial + 4*rounds` distinct target masks,
which must fit the binary domain. Failed calls are not refunded. The source
cost is separate and the evaluation count gives no wall-clock guarantee.
Unknown or permuted coordinates can pass the gate by chance. Avoid transfer
in that setting.

## Reusing geometry

The single-run example skips the table. For repeated searches on the same
row-major grid (side 2–4), [build the table](../docs/integration.md#repeated-layouts-and-independent-checks)
with `GuardedGeometry(side)` in your own trusted process. Count that first
build separately from source training. Reuse only the unchanged object.
Every target measurement still costs a call.

Do not use borrowed, modified or deserialized tables. Rebuild if in doubt.
Freezing attributes and marking arrays read-only cannot verify integrity.
Never use private arrays to infer or alter proposals. A damaged table can
change the search or cause an error after paid calls have already occurred.
