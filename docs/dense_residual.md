# Promoted dense scores with sparse off-grid terms

This internal fallback follows a failed full-grid check on an ambiguous
shortlist, with no API change. It skips sparse active-row scoring and
orders below 256. Small CPU pools with native bins stay on the old path.
Neither the grid choice nor any exception list is retained.

A sampled scale proposes a power p only. Every original coefficient and
field term is then checked. Put b=53-ceil(log2(n²+n)) and u=2^(p-b).
For each binary64 word the absolute bit pattern must be at most the one
for 2^p and the round trip through integral units of u must preserve all
bits. Replace every exception by zero before multiplying. The masked dot
products and partial sums use at most n²+n signed terms of at most 2^b
units. Thus every intermediate is an integer of magnitude at most 2^53
in those units. The bounded exponent range [-800,800] keeps every nonzero
grid value and partial sum normal. Standard IEEE binary64 CPU or CUDA
arithmetic is required. Only exact grid sums are converted to Python
integers in units of 2^-1074.

For each removed word, decode its original exponent and significand into
the same integer units. Multiply by the actual candidate sign or bit
product at its directed index, and add using unbounded integers. The
screen retains its original stable ordering and separate exact constant.
More than 64 exceptions, unsupported layouts, or more than 128 candidates
fall back to the original scorer. Matrix scratch is limited to row blocks
of at most 2^20 entries. This is a sufficient test. It does not guarantee
fast scoring for arbitrary near ties or change global search quality.

## Split linear term and prepared snapshots

DenseStream and its derivatives use the split scorer on promoted pools.
No new call parameters are needed. For example, call
`next(DenseStream(J, h=h, offset=c).run(seed=7))` on CUDA.

If joint certification fails, try certifying J alone. Recompute the dot
without the field and decode the resulting binary64 words in exact units.
Otherwise check every matrix entry blockwise as above with count n²,
using the actual maximum exponent for well-scaled matrices and the sampled
proposal for outliers. At most 4096 directed exceptions are gathered by
index. Beyond that use the original exact fallback. The direct internal
helper's default remains the 64-exception joint check. For the split path
the full field and all removed entries use integer exponent bins. Bitwise
sign changes preserve subnormals and zero products are explicitly masked.
Each bin call contains at most 8192 terms (below the 2^18 bound).
The offset and spin trace remain separate until final rounding.

Only the prepared tensor snapshot opts into reusing promoted keys across
all paths. Publish a single replacement tuple after scoring, with at most
128 immutable bit strings and integer keys. Re-evaluate ties in the current
pool order. A different thread identifier, CUDA stream, device, tensor
identity, pointer or version invalidates the lookup. Inference tensors
without versions bypass it. No coefficient certificate or candidate
tensor is retained. The public constructor copies input tensors. Internal
solver storage is immutable by contract. Do not edit it via .data,
external aliases or concurrent writes. Rebuild the solver to change the
problem. This cache does not synchronize producer streams or make
concurrent solver mutation safe.
