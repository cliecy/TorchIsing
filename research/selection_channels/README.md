# Optional grouped ridge subset certificate checker

Uses the same input, fixed intercept, arithmetic and inclusion conventions as
`research/selection_bound`. Run the small exhaustive and corruption checks with
`python -m unittest research.selection_channels.test_synthetic`.
No change to the original verifier or solver defaults. Requires NumPy only.

Call `verify_overlay(stream, raw, cost, replacement, limit)` with a complete
original partition and exact statistics from `research.selection_bound.moments`.
Each leaf invokes `replacement(i)` once in selected-first order, starting at
zero. Return None to check its original payload, or (m, cert) to check an
alternative on the same support region. Authenticate both sources separately.
The result is the upper bound on gain in unnormalized SSE units and node
count. Round division by validation row count upward and compare strictly
against a conservative threshold. An exception gives no certificate.

For k responses, m divides k. Partition responses contiguously and equally.
Each free row holds m triples (D,E,λ) followed by k entries of y and k of v,
all binary64. If an optional feature is selected, its entire reduced training
gradient G is zero. Otherwise the coefficient row X is zero. Consequently the
cross term −2λ X·G vanishes in *each* group. Complete squares group by group
as in the original proof. Use one common decision per feature and charge its
cost once, adding the larger of

    sum_group ||y_group||² / D_group − cost
    sum_group ||v_group||² / E_group

plus the corresponding quadratic terms for every group. This gives matrices
P_j and linear terms g_j on disjoint sets of responses. Adding the nonnegative
squares ||L_jᵀ X_j − T_j||² yields residual matrices R_j=P_j−L_j L_jᵀ and
errors e_j=g_j−L_j T_j. Bound the total remainder by

    450 max_j ||R_j||_∞ + 44 sqrt(sum_j ||e_j||²_F).

Indeed the squared norms of all feasible X_j sum to at most 450. Apply the
symmetric row-sum bound and Cauchy–Schwarz across the concatenated errors.
Cholesky and linear solves only propose factors. Reject failed factorizations
and nonfinite intermediates. No assumption of an exact factorization is made.
Use the same binary64 error contract as the original checker. Positive norm
sums have at most 32 terms per feature, include outward inflation before and
after division, and residuals span at most 64×32 entries. All matrix products
and additions use the original enclosure routines.


Optional exact change of response coordinates. A replacement can instead
return (m, cert, A) with m>1 and signed int8 matrix A satisfying AᵀA=16I.
The check uses int64 dot products of at most 32 terms of magnitude ≤16384.
Then U=A/4 is exactly orthogonal. On each free row XU and GU the same
all-zero alternatives hold. Right multiplication of the reduced response
terms b and d by U preserves the gain, the coefficient norm and the shared
feature cost. The matrix products use enclosures, even though the entries of
U are exact. The offset c summed over responses is invariant. This is an
optional alternative inside one leaf. It changes neither the feature
partition nor the input, threshold or trained predictor being bounded.

From the repository root run `python -m research.selection_channels.demo`.
See the [arithmetic assumptions](../selection_bound/README.md) and
[中文说明](使用说明.md). Bounds cover the stated mathematical model under
these assumptions. Floating-point training can produce a different score.
