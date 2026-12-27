# Algorithms and Implementation

This document explains TorchIsing's objective conventions, kernel designs, local-search refinements, and numerical/memory tradeoffs across dense, low-rank, and sparse backends.

## Objectives and conventions

- **QUBO (`solve`, `solve_qubo`, `solve_batch`)**: evaluates $x^\top Q x + \text{offset}$ for $x \in \{0, 1\}^N$, including both off-diagonal triangles. A symmetric input splits every pair coefficient equally; a triangular input stores it once. Diagonal entries are linear terms since $x_i^2 = x_i$.
- **Ising (`solve_ising`)**: evaluates $s^\top J s + h^\top s + \text{offset}$ for $s = 2x - 1 \in \{-1, +1\}^N$. Diagonal entries contribute constants. Single problem only.
- **Low-rank FM (`solve_low_rank`, `solve_fm`)**: evaluates $w^\top x + \sum_{i<j} (v_i \cdot v_j) x_i x_j + \text{offset}$ from factor tensor `V` of shape `[N, K]` (or `[B, N, K]`) and linear vector `w` of shape `[N]` (or `[B, N]`). This is exact for the supplied factors; arbitrary dense `Q` is not approximated automatically.
- **Sparse QUBO (`solve_sparse`)**: evaluates $b^\top x + \sum_{p} v_p x_{i_p} x_{j_p} + \text{offset}$ on undirected edges `(i, j)` with weights `v` and linear vector `b`. Each undirected pair contributes once. For a symmetric matrix `Q`, pass `Q[i, j] + Q[j, i]` as edge weights and the diagonal as `linear`.
- **Sign and reporting**: `solve_fm` maximizes by default and includes `lin.bias`; all other entry points minimize by default. Returned `solutions` are sorted replica incumbents (duplicates allowed). `runtime` measures seconds inside the core call including preprocessing and device synchronization, excluding wrapper conversions.

## Dense and low-rank simulated annealing

### Factor cache and incremental moves

For dense QUBO, each replica maintains the projected field $z = Q x \in \mathbb{R}^N$. Flipping variable $i$ with $d = 1 - 2x_i$ changes the objective by $d(2 z_i + Q_{ii} d)$ (equivalently $2 d z_i + Q_{ii}$), and accepting adds $d Q_i$ to $z$.

For low-rank factorization machines, TorchIsing avoids materializing the $N \times N$ interaction matrix. Each replica caches the projection $z = \sum_i x_i v_i \in \mathbb{R}^K$ and subtracts the self-interaction before flipping $i$:

$$\Delta E_i = d \bigl(w_i + v_i \cdot (z - x_i v_i)\bigr), \qquad d = 1 - 2x_i$$

On acceptance, the kernel updates $z \leftarrow z + d v_i$. After $O(NK)$ initialization, every proposal takes $O(K)$ arithmetic instead of $O(N)$.

Temperatures decay geometrically from `1.0` to `0.001` across `steps` individual proposals per replica (`torch.logspace(0, -3, steps)`). Scale inputs accordingly.

### Kernel fusion and reverse replay

All three specialized backends fuse the entire annealing loop into a single launch per call, eliminating per-step Python/PyTorch dispatch overhead:

- **CPU native C** ([`torchising/native.c`](../torchising/native.c), [`torchising/loop.h`](../torchising/loop.h)): FP32 and FP64 loops invoked directly via `ctypes`.
- **Apple Metal (MPS)** ([`torchising/coop.h`](../torchising/coop.h), [`torchising/dispatch.py`](../torchising/dispatch.py)): FP32 cooperative threadgroup-per-replica kernel for widths $K \le 4096$ (compiled once per bucket: 64, 256, 1024, 4096). Replica `z` lives in `threadgroup` memory, lane zero evaluates the proposal (preserving sequential low-rank summation order), and accepted updates are split across the group's lanes. Widths above 4096 fall back to the single-thread Metal kernel sharing `loop.h`.
- **NVIDIA CUDA (Triton)** ([`torchising/fused.py`](../torchising/fused.py)): FP32 kernel assigning one program per replica with 1 warp for $K \le 1024$, 4 warps for $1025 \le K \le 4096$, and 8 warps for $4097 \le K \le 8192$. Initial binary states are generated as `uint8` on CPU and copied asynchronously from pinned host memory to keep identical host RNG streams across devices.

Rather than copying the entire $N$-element incumbent vector whenever a replica reaches a new best score, all three specialized kernels log accepted variable indices and track the best step `end`. After the loop completes, they undo accepted moves from `S - 1` down to `end` in reverse order, avoiding $O(N)$ incumbent copies per step. The eager PyTorch fallback (`backend="torch"`) still copies $O(N)$ entries per step.

### Dense steepest-descent polish (`polish=True`)

When `polish=True` (or a positive integer limit) is passed for dense QUBO or Ising problems, [`torchising/polish.py`](../torchising/polish.py) runs up to `limit` (default `N`) steepest improving single-bit flips per replica starting from each annealed incumbent:

1. Compute all single-bit gains $\Delta_j = \text{sign} \cdot (2 d_j z_j + Q_{jj})$ with $d_j = 1 - 2x_j$.
2. Pick the maximum gain; stop when no strictly improving flip exists.
3. Flip the selected bit and add $d_i Q_i$ to $z$ in $O(N)$ time.

On CUDA, [`descend`](../torchising/fused.py) runs this loop inside a single Triton kernel with a parallel maximum reduction; CPU and MPS use vectorized tensor operations. An endpoint is kept only if rescoring in the run's own precision shows a strict improvement. `solver_metadata["polish_moves"]` counts every flip performed over all replicas, including flips of endpoints that were then discarded. It measures work, not retained improvements. Low-rank solvers remain matrix-free and do not support `polish`.

## Sparse QUBO solvers

### Repeated edges

Every mode requires each undirected edge once and raises `ValueError` when `(i, j)` is repeated in either direction. Before the unreleased version following 0.4.0, `mode="single"` skipped this check and summed repeats. Merge them first:

```python
import numpy as np

pairs, where = np.unique(np.sort(np.c_[i, j], 1), axis=0, return_inverse=True)
values = np.bincount(where.ravel(), v)
result = ti.solve_sparse(pairs.T, values, linear=b)
```

Pair moves count an edge's interaction exactly once, so summing silently would hide a modeling error in some modes and give wrong gains in others.

### CPU CSR hybrid search (`mode="hybrid"`, default)

Implemented in [`torchising/sparse.c`](../torchising/sparse.c) and wrapped by [`torchising/sparse.py`](../torchising/sparse.py) in FP64:

- **CSR representation and incremental fields**: builds a compact compressed sparse row adjacency list in $O(n + m)$ time and space after input validation (duplicate-edge checks cost $O(m \log m)$). Each replica caches local fields $h_i = b_i + \sum_j v_{ij} x_j$; flipping $i$ changes the objective by $d_i h_i$ and updates only adjacent fields in $O(\deg(i))$. One full sweep takes $O(n + m)$ worst case, and incumbents are saved at sweep boundaries.
- **Sufficient parity optimality certificate**: before annealing, `consistent` checks whether all coefficients are bounded integers and $2 b_i + \sum_j v_{ij} = 0$ at every vertex. Substituting $x = (1 + s) / 2$ reduces the objective to signed spin pairs plus a constant. A BFS traversal attempts to assign spin parities satisfying every bond simultaneously. On success, the assignment provably attains the pairwise upper bound and returns immediately with `solver_metadata["parity_certificate"] = True` and zero SA sweeps.
- **Shuffled visits and RMS cooling**: each replica generates a Fisher–Yates permutation using inline SplitMix64 (`draw`) and cools linearly relative to interaction RMS $\sqrt{0.5 \sum_p v_p^2 / n}$, quenching to zero temperature on the final two sweeps. For $n \ge 512$, integer negative gains in $[-32, -1]$ reuse a per-sweep bitmask cache for `exp(gain / temp)`.
- **Adjacent pair moves**: on the three sweeps prior to the final sweep, the solver scans all edges $(a, c)$ and evaluates the joint gain $d_a h_a + d_c h_c + d_a d_c (\text{sign} \cdot v_{ac})$ (counting the shared interaction once, which requires unique edges). Profitable joint flips are applied immediately.
- **Small-instance tabu intensification**: for $4 \le n \le 512$, only the best replica runs up to $n$ tabu flips ($O(n^2)$ candidate scans) with tenure $1 + \lfloor\sqrt{n}\rfloor$ and aspiration for moves improving the incumbent.

Available CPU sparse modes:

| Mode | Behavior |
|---|---|
| `single` | Cyclic single-bit sweeps, no pair moves, no parity check or tabu |
| `pairs` | Cyclic sweeps with late adjacent pair moves and final quench |
| `shuffle` | Per-replica shuffled sweeps with late pair moves and final quench |
| `hybrid` (default) | Parity certificate + `shuffle` + integer `exp` cache + tabu for $4 \le n \le 512$ |

### GPU independent-set solver (`mode="colored"`)

Implemented in [`torchising/colored.py`](../torchising/colored.py) for `device="cuda"` or `device="mps"` (default 80 sweeps, FP32):

- Greedily colors the graph into independent sets so no two vertices in the same color group share an edge.
- Updates all vertices in a color group simultaneously in vectorized PyTorch ops across all replicas.
- Supports maximum degree up to 128 using padded neighbor tables of size $O(n \cdot d_{\max})$ and pre-generated uniform noise of size $O(R \cdot T \cdot n)$.
- Rounds coefficients to FP32 before annealing **and** for the returned energies, on every device including CPU. Integer weights above $2^{24}$ are therefore scored inexactly. Rescore with FP64 coefficients when this matters.
- Can be slower than CPU CSR on small graphs due to dispatch overhead and padding.

## Precision, memory, and limitations

- **Memory**: for dense/low-rank solvers with $R$ replicas and $S$ steps, per-instance storage is $O(NK + R(N + K + S))$, including host-generated random streams and device acceptance history. Very long runs can exhaust memory.
- **FP32 rounding and drift**: incremental updates of $z$ accumulate rounding error in FP32. The [audit](benchmarks.md#fp32-precision-and-objective-scale) followed 128- and 512-variable problems for up to 200,000 steps. Small-integer inputs had zero error. Standard-normal inputs had errors up to about $2 \times 10^{-4}$ and no changed accept decision along the traced paths. A stress input that accepts far more moves changed 12 decisions in 12 million, without a systematic quality loss. Validate other sizes, coefficient ranges and longer runs in FP64 on CPU.
- **Objective scale**: dense and low-rank kernels always cool from 1 to 0.001, so multiplying an objective changes the search. In the audit FP32 and FP64 shifted together, which makes this a temperature effect, not a precision effect. Sparse solvers scale temperature with the interactions and were unaffected, except that multiplying by 0.1 makes integer weights fractional and disables the parity certificate.
- **Optimality**: except when `parity_certificate` is `True` on eligible sparse instances, TorchIsing is a heuristic solver with no general optimality guarantee.

### Binary anchor search

Run [the example](../examples/binary_anchor.py) with an installed package.
Import `optimize_anchor` from `torchising.binary_anchor`. A callback takes
one fresh length-n integer bit vector and returns one finite scalar to maximize.
Negate a cost for minimization. LocalRidge proposes additions and removals,
occasionally combining promising edits. The result contains the first measured
maximum (`best`, a length-n list), its `value` and `calls`.

Allow `initial + 4 * rounds` distinct evaluations per run (24 + 40 by
default), at most 2ⁿ. A callback error or nonfinite reward aborts the run.
Count all attempted calls externally, including failures. A new invocation
starts over and can pay for the same inputs again. Use deterministic,
well-scaled rewards and moderate dimensions (quadratic storage). Strong
interactions can defeat local predictions. There is no guaranteed hit.

### Ordered binary rewards

After installation run `python -I examples/binary_periodic.py` in the checkout.
Use `torchising.binary_periodic.optimize_periodic` for deterministic scalar
maximization on modest, ordered bit vectors where runs of length 1–6 are
plausible. It spends up to three four-query rounds on these patterns, then
ranks neighbors by overlap kernels. Unrelated or shuffled bits can waste
that budget. Supply well-scaled rewards for the floating-point fit.
The budget is initial + 4 × rounds distinct calls per run (64 by default,
at most 2ⁿ). A failed query still costs a call. Retry starts from scratch.
Only measured values can win. No guarantee of finding the optimum.
