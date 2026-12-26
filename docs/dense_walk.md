# DenseWalk

Opt-in CUDA search built on DenseRamp. Same single signed Ising (supply h)
or QUBO (omit h) convention, constants, direction and SM80+ requirement.

```python
from torchising.dense_walk import DenseWalk

problem = DenseWalk(Q, h=h, offset=offset, maximize=False)
it = problem.checkpoints(seed=17, effort="middle")
first, second = next(it), next(it)
```

Each iterator has a private incumbent. The first ramp uses 96 steps for
short (default), 160 for middle or 288 for long. Even-numbered returns
attempt a tabu walk from the incumbent. Thirty-two trajectories diversify
their first three moves and vary tabu tenure. Each flip updates a cached
approximate local field. Each trajectory retains its best visited state
by accumulated estimated gain. Verification compares the resulting pool
with the previous incumbent on the original objective. Subsequent odd
returns restart the long ramp. The middle setting limits its first walk to
192 moves, other walks use 384. A return can repeat the incumbent. Stop
by closing the iterator. Work settings do not enforce time limits.

Exact fallback uses full scoring below order 2048 to avoid first-use
indexed transfer costs and DenseRamp's proximity check otherwise. Exact
work or compilation can dominate runtime. No SIMD library is required.
