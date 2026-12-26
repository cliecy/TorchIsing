# DenseRamp

Optional CUDA SM80+ search for a single dense problem of order 1–8192.
It enables selective transfer internally. No additional SIMD audit is
required beyond the usual DenseAnytime dependencies.

```python
from torchising.dense_ramp import DenseRamp

problem = DenseRamp(Q, h=h, offset=offset, maximize=False)
run = problem.checkpoints(seed=17, short=True)
first = next(run)
second = next(run)
```

Omit h for binary QUBO. For spins use a vector, including for zero field.
Construction snapshots the input and pays for upload and stabilization.
Use short=False for a stronger first restart. Each call to checkpoints starts
an independent search. Closing the iterator stops at a checkpoint. No hard
deadline applies, especially on compilation or near-tied dense scores.

The short ramp releases the spring faster when the existing signed power
probe detects a strong negative mode. Both ramps increase the force and spring
by the same factor. The probe is heuristic and can miss modes. As in
DenseAnytime, approximate search never changes original objective scoring.
For nearby ambiguous finalists, the exact integer sum of one anchor is reused.
Each delta includes every changed row, then changed columns excluding those
rows, and the field difference. This also works for asymmetric coefficients.
Wide changes or sparse row screening use the original exact path.
