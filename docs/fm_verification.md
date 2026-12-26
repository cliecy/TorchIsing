# Verifying large binary FM pools

The public API and ordering rules are unchanged. For example, from a checkout
with the usual TorchIsing dependencies installed, run

```python
import torch
from torchising.verification import rerank_candidates

v = torch.ones(8193, 16)
x = torch.ones(128, 8193, dtype=torch.uint8)
x[::2, 0] = 0
x[1::2, -1] = 0
r = rerank_candidates(x, V=v, maximize=False, offset=-536805376)
assert r.indices.tolist() == list(range(128))
assert r.energies.eq(0).all()
```

Run `python -m pytest tests/test_fm_stream.py` for regression checks including
the single-thread B8, N131072, K8/32 CPU examples. Set OMP_NUM_THREADS,
MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before starting Python.

## When a score is ambiguous

Ordinary pools retain the FP64 prefix scorer and the existing error, overlap
and best-only screens. No new tolerance or tie breaking is used. The CPU
fallback below runs for extreme scales, unresolved comparisons and severe
offset cancellation. A CUDA input then incurs host transfers. It can be slow.

Each batch row is processed separately. Pack binary strings losslessly, group
identical candidates and restore every copy, including those outside the
adjacent pair that triggered verification. Accumulate the positions selected
by *every* surviving candidate once. For each candidate, add the positions
it selects outside that intersection. If the two sets have column sums A
and B and squared norms D and E (summed over selected rows), the pair sum is

    (sum_j (A_j + B_j)^2 - D - E) / 2.

This identity includes the cross terms between sets and across tiles. It is
evaluated in integers. For binary64, binary32, lower precision binary inputs
and integers, multiply each value conceptually by 2^1074, so every value is
integral. Multiply linear terms and any included offset by 2^2148. Decode
the mantissas into 24-bit limbs and group signed sums and products by
exponent. A bin has at most 32768 terms, each product strictly below 2^48
in magnitude. Even a full bin fits signed int64. Double mixed limb products
only after promotion to Python integers. The diagonal difference is even.
Round once to binary64 after the integer reduction. No dense Gram matrix,
per-factor Python integer table or host-side compiler is needed.

The constant is excluded from ranking. As before, a raw nonzero score rounding
to zero, overflow or an unresolvable required FP64 ordering raises ValueError.
When a caller explicitly requests only a winner and supplies winner storage,
integer keys resolve collisions at the top. Equal exact keys are still ties.
This fallback does not certify optimizer quality or change proposal precision.

## Resource policy

Previously the ambiguous path charged the union of selected positions times
the number of distinct suspects times K against 8,000,000 cells. Extreme
inputs charged B R N K, even for identical candidates. These product limits
were proxies for a large Python table. The following limits now apply.

* At most 32768 scalar entries in each factor tile, at most 32 columns.
  Each projection histogram contains at most 32 × 2046 int64 entries.
  Only a constant number of limb, exponent, product and histogram arrays are
  live. Small tiles below 128 entries use Python integers directly.
* Each exact pass has a cumulative work cap of 2^29 selected factor entries.
  Each row costs K times the common selected count plus K times the sum of
  residual selected counts over distinct candidates. Linear work is at most
  one extra scalar per selected row. Offset repair is a separate pass.
* Admission to an exact pass additionally requires R N ≤ 2^26 per affected
  row, R ≤ 8,000,000 and at most 2^19 distinct strings to recompute in
  that row. A very wide sparse pool that previously fit by union count alone
  can now be rejected. Oversized work raises ValueError without truncation.
  Duplicate, mask and index storage is O(R N + R) per affected row. One
  unpacked mask uses at most 64 MiB. The common and residual selected indices
  together use at most 512 MiB of int64 payload. These are component bounds,
  not total process RSS. There are O(R) result keys and lookup entries,
  plus the existing input, output and ordinary FP64 screening workspace.
* Repeated exact calls during optimization each have their own budget.
  These limits bound work per pass, not elapsed time. Large disjoint pools,
  many different exponents and repeated host transfers are expensive.
