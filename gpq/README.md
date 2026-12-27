# Experimental binary proposals

For modest binary histories only, higher rewards are better. Install the base
TorchIsing CPU build, NumPy and SciPy. This module adds no solver dispatch.
Run the synthetic checks with `python -m gpq.test_suggest`.

```python
import numpy as np
from gpq.suggest import propose
rng = np.random.default_rng(9)
x = np.unique(rng.integers(2, size=(24, 32)), axis=0)
y = x.sum(axis=1) - 0.07 * (x[:, ::2].sum(1) - 5)**2
four = propose(x, y, rng=rng, fantasy=True)
```

Evaluate all four before appending them to history. Reuse the same RNG across batches.
With fantasy=True the EI threshold can rise to a selected point’s predicted
mean within the batch. This never supplies an extra observed reward. The candidate set must
contain four unobserved points. Histories should be short, finite and
distinct. Width 3 through 256. Floating point estimates can lose distinctions
between nearly tied scores. No global optimization or GP calibration guarantee.

For spins s and t, d = s·t, use K=(1-r)d/n + r(d²-n)/(n(n-1)).
This is the dot product of normalized first and second order Walsh features.
At fixed fitted parameters the standardized posterior mean is
b+h·s+sᵀJs with zero diagonal J. With s=2x-1 this gives the exact
algebraic QUBO Q=4J+diag(2h−4J1) and offset b−sum(h)+sum(J).
Two flips change the sum of their separate gains by 8 Jᵢⱼ sᵢ sⱼ.
With shortlist=True the shortlist keeps 4n pairs by this mean gain, which can omit high EI
points. The other proposals come from posterior mean, a soft Hamming
penalty and three conditional draws via simulated Gaussian residuals.
TorchIsing approximately maximizes these models. Only the caller can
evaluate the real objective. A parallel expected-improvement heuristic
reranks distinct suggestions. It uses posterior-mean fantasies.
Fitting costs cubic time in the history length, with dense n by n models.

Related background is [Baptista and Poloczek, ICML 2018](https://proceedings.mlr.press/v80/baptista18a.html).
Our independent design uses kernel regression and native CPU annealing.
It is not the authors' implementation of BOCS.

## Running and accounting

From the source root use a fresh virtual environment with CPU PyTorch,
then run `python -m pip install . scipy` and `python -m gpq.test_suggest`.
The example stays in the checkout, outside the wheel. For an installed
package check, copy just the gpq directory to a fresh directory and run
the module from its parent. Running from the checkout root can load the
unbuilt local TorchIsing sources even after a wheel install.

```sh
# From the source root, with the installed environment active
work=$(mktemp -d) && cp -R gpq "$work/" && (cd "$work" && python -m gpq.test_suggest)
```

The project [MIT license](../LICENSE) applies.

Charge any independent training data separately. Count each initial
target measurement and each subsequent evaluation, including retries,
against the target budget. The proposal routine only reads history.
A batch needs four evaluations, so stop before requesting a batch if
fewer remain. Include fitting and CPU search in elapsed costs.
For a matched comparison keep initial observations, query budgets,
fantasy and shortlist settings fixed and toggle `include_solver`.
Removing solver proposals also changes the pool, RNG consumption and
compute cost. Equal query counts do not imply equal runtime or isolate
a single cause of a quality change.
