# Exact grid certificate for dense finalists

No API change. The dense screen only runs this check when a promotion
would otherwise call the integer scorer. It retains the order and unbiased
comparison, including prior precedence. The certificate is never cached. Owned snapshots may reuse up to
128 exact keys from one shortlist. As before, a prepared snapshot and the prior
belong to one immutable problem. Never mutate solver internals.

For n binary or spin variables, at most C=n²+n entries (n² without a
field) contribute. Each term is an original binary64 entry times a sign
or zero. No symmetrization is used. Take p from frexp(max absolute entry)
and b=53-ceil(log2 C). Check every entry for bit-exact round trip through
the lattice u=2^(p-b) using power-of-two scaling. A passing entry is an
integer multiple of u with magnitude at most 2^b units. Even if all signs
agree, every intermediate of a conventional FP64 dot product and reductions
is at most C*2^b <= 2^53 units. Thus every partial result is representable,
including split reductions and fused multiply-add. The exponent limits
keep all nonzero certified terms and partial sums normal and finite.
Even a tiny input flushed during scaling fails the raw bit comparison.
This assumes standard PyTorch IEEE double CPU/CUDA operations, no reduced
precision emulation or fast-math replacement. Search precision is unrelated.

The trace and offset are excluded and kept in the original exact constant.
Promoted scores return to the same integer units before stable selection.
Unsupported shapes/layouts, non-grid entries, or exponent limits use existing
fallback and validation. This sufficient test can reject exact problems.
Temporary blocks are capped at 2^21 entries. There is no preflight cost on
ordinary calls without promotions. No global optimum or latency guarantee.

## Optional compiled fallback

The optional _dense_bins extension uses memcpy on contiguous native-endian
binary64 words. Like the NumPy path it splits each signed significand at
bit 27, with at most 2^18 contributions per exponent. Each signed subtotal
has magnitude below 2^45. All shifts for recombining signed subtotals
are in Python unbounded integers. Small arrays and missing extension use
the original NumPy path. No compiler or native binary is required at runtime.

Optional CPU span scan reads each binary64 word once. For a nonzero normal
with unbiased exponent e and trailing zeros z in its 53-bit significand,
the highest occupied bit is e and the lowest is e-52+z. The combined
range from minimum to maximum must fit b bits. The same exponent limits
apply. Signed zeros contribute nothing. No scan result is reused.

When the field is identically zero, C can omit all n field terms. The
portable check still tests every field bit even if a reduction flushes
subnormals. This matters for power-of-two n, especially 8192.

## Sparse exceptions on promoted pools

The joint helper retains its original default. If the whole grid fails, a second, lazy check can mask up to 64 directed
entries across matrix and field. It tries pools of at most 128 finalists
for n >= 256, excluding active-row scoring and small native CPU pools
(fewer than four). Sampling only proposes a scale. Every on-grid term is
checked, with the same partial-sum bound using n²+n terms. On CUDA for
n >= 4, adding and subtracting 1.5 × 2^52 grid units rounds within one
binade. Signed zero contributes nothing. The residual grid exponent is
clamped before subtracting the bit budget, so conversion to 2^-1074 units
always shifts left. Each off-grid word contributes its signed integer
times x_i x_j or x_j, without folding opposite directions.

Larger exception sets and unsupported layouts fall back to integer bins.
Nonfinite coefficients are invalid. Equal keys retain input order with
the incumbent first. No certification is performed on import. Count
first-use device operations and failed grid checks in end-to-end latency.
A failed check can add work. To exercise CPU paths from an installed
wheel, run `python -I -m pytest --import-mode=importlib tests/test_dense_residual.py`
and `python -I examples/dense_checkpoints.py` from the checkout.

For the prepared scorer, see [split field and snapshot limits](dense_residual.md#split-linear-term-and-prepared-snapshots).
