# Upper certificates for row selection

This offline checker does not train a predictor or query a callback. Its only
runtime dependency is NumPy. From the source root run
`python -m unittest research.selection_bound.test_verify`. Use
`research.selection_bound.score_upper(stream, train, targets, validation, labels, classes)`
on a binary tree stream. For example, with just one optional column,
`io.BytesIO(b'B\x00LL')` checks both possibilities directly. It returns an
upper score and a node count. A rejected tree proves nothing. There is no
default solver integration. MIT, see the top-level LICENSE.

The input consists of up to 900 training rows and 450 validation rows, up to
64 integer columns in [0,16], divided by 16, and integer one-hot class indices.
Append one mandatory intercept. For the training design A and response Y
put H = AᵀA + 2I, b = AᵀY. Let Q = ZᵀZ, d = ZᵀT for validation data Z,T.
The moments are exact binary fractions of modest size. The score, multiplied
by the number of validation rows, is

    gain(W) = <2d-QW,W> - cost * (# optional rows selected).

The chosen rows solve the training normal equations, with zeros elsewhere.
The ridge penalty includes the intercept. Since the zero predictor costs
at most 900, every feasible W satisfies ||W||²_F ≤ 450.

## Proof of a leaf

Let I contain the intercept and forced inclusions, F the remaining undecided
rows. Ignore excluded rows. Write X = W_F. Eliminate

    W_I = H_II^-1 (b_I - H_IF X).

Substitution yields gain c + <2d'-Q'X,X> less the cost of new inclusions
and free gradients G = H'X - b'. Here c already includes the cost of I.
For each row either X_i = 0 or G_i = 0, even if the prediction has
multiple channels. For any D,E > 0, real λ and vectors y,v per row, replace
the negative cost of that decision by the following upper bound:

    -2λ<X_i,G_i> + D||X_i||² - 2<y,X_i> + E||G_i||² - 2<v,G_i>
       + max(||y||²/D - cost, ||v||²/E).

The cross term vanishes. If included, complete the D square. If excluded,
complete the E square. This works even when both vectors vanish. The result
is a quadratic C + 2<g,X> - <PX,X>. For **any** L,T add the nonnegative
square ||LᵀX-T||². What remains is at most

    C + ||T||² + 450 ||P-LLᵀ||_∞ + 44 ||g-LT||_F.

Here ∞ is the largest absolute row sum, bounding the spectral norm for a
symmetric matrix. The linear coefficient uses 2√450 < 44. We use approximate
Cholesky and triangular solutions for convenience. Their residuals are
checked. No positive definiteness test or optimizer convergence claim
is needed to justify an accepted bound.

The file is a preorder partition. A byte B and a zero-based byte index
split one still-free row into selected then excluded, each with its own
subtree. A byte L is followed by one little-endian binary64 row
(D,E,λ,y...,v...) per free feature in ascending order. No rows follow a
fully fixed L. Both children are mandatory. The verifier rejects truncation,
extra bytes, repeated splits, nonfinite entries and over-budget trees.
A syntactically changed tree can be another valid proof. Authenticate the
file separately, and compare the **recomputed** upper bound to the target.

## Arithmetic contract

Use CPU IEEE binary64, round to nearest, gradual underflow, ordinary
sum-of-products (FMA allowed), correctly rounded elementary operations
including square root and no fast-math. The checker uses direct einsum
contractions for validated products. It does not assume an accurate LAPACK
inverse. If R is an approximate inverse, verify ||I-RH_II||_∞ < 1/2.
Then each column of the mapping error has max norm at most twice
the max absolute coordinate of R times the residual (multiply first).
This follows by a geometric series. Widths propagate entrywise.

For unit roundoff u=2^-53, a dot product with at most 128 terms has
absolute rounding error ≤ γ256 times the sum of absolute products,
γk = ku/(1-ku), plus an additive underflow allowance. Using 2^-44
instead covers rounding the positive majorant too. Sums of at most
8192 terms use 2e-12. The single-operation bound uses 2^-51 relative
to the rounded result. Positive radius arithmetic is inflated by 1e-12
(for at most 128-term products, or 8192-term totals) with 1e-280
absolute padding. The nonnegative row norm sums have ≤32 terms.
The final residual sums have ≤64 rows or ≤2048 entries and additional
slack. Nonfinite/overflow failures reject, they never certify a branch.
This is a numerical enclosure under the stated contract, not a proof
about all floating-point backends or arbitrary approximate training solves.
