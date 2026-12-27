# Two exact binary layers for promoted dense finalists

No API or dependency change. Existing DenseStream and derived solvers
try this only after a promotion, failed full-grid certificate and rejected
split residual proposal. Sparse active-row paths and small native CPU
pools still bypass the proposal. For example use
`next(DenseStream(J, h=h, offset=c).run(seed=7))` on supported CUDA.

Let p be the frexp exponent of the absolute maximum, b equal to
53 minus ceil(log2(n²)), U=2^(p-b), V=U/2^b. For n from 256 to 8192
we have b at most 37. Use separate eager IEEE binary64 operations.
Adding and subtracting 1.5 times 2^52 U rounds to the U lattice since
the shifted magnitude stays inside a binade of spacing U and subtraction
is exact. The remainder is exact by Sterbenz when the rounded value is
nonzero (otherwise subtract zero). Round this remainder to V in the same
way. Require bitwise reconstruction of the input except negative zero.
A rounded sum of V multiples is itself a V multiple. Thus accepted
original words were already V multiples and their remainder is exact
on the V lattice. Flushed subnormals cannot pass the word comparison.

Each layer term is at most 2^b units. All intermediate signed partial
sums therefore fit in 53 bits. The exponent guard keeps nonzero grid
values and sums normal. Combine both integers in units of 2^-1074
before adding the exact field bins. Constant, trace, stable winner
ordering and snapshot cache policy are unchanged. No band or certificate
is cached. Slabs have at most 2^19 words with two projections per slab,
at most 128 rows of spins or bits per call. No new streams. Failure
to certify any slab discards all partials and uses the legacy integer
path. This extra work may cost time on unstructured wide-range data.

Cold calls include setup. Very wide exponent spreads can still require
full exact scoring. No speedup is guaranteed.
