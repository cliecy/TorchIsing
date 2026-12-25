import itertools
from importlib.util import find_spec
from shutil import which
import numpy as np
import pytest
import torch
from benchmarks import precision as P

pytestmark = pytest.mark.skipif(
    not find_spec("torchising._native") or not which("cc"),
    reason="requires C extension and compiler",
)


@pytest.mark.parametrize("kind,k", [("dense", 0), ("fm", 3)])
def test_reference_against_enumeration(kind, k):
    """The FP64 reference must match a plain pairwise sum on every state."""
    n = 10
    A, w = P.problem(kind, n, k, "float", 4)
    states = np.array(list(itertools.product((0, 1), repeat=n)))
    Q = A if w is None else np.triu(A @ A.T, 1) + np.diag(w)
    plain = [sum(Q[i, j] for i in range(n) for j in range(n) if x[i] and x[j]) for x in states]
    np.testing.assert_allclose(P.objective(A, w, states), plain, atol=1e-10)
    # Each traced FP64 gain equals the energy change it stands for.
    gains, flags, info, _, x, _ = P.follow(A, w, 4, 200)
    start, ids, _, _ = P.streams(4, 1, n, 200)
    state = start[0].numpy().copy()
    for t, i in enumerate(ids[0].tolist()):
        flipped = state.copy()
        flipped[i] ^= 1
        before, after = P.objective(A, w, np.array([state, flipped]))
        assert gains[t, 3] == pytest.approx(before - after, abs=1e-10)
        if flags[t] >> 3 & 1:
            state = flipped
    first = P.objective(A, w, start[0].numpy())
    assert first - info[2] == pytest.approx(P.objective(A, w, x), abs=1e-9)
    best, _ = P.anneal(*P.prepared(A, w, torch.float64), w is not None,
                       P.streams(4, 64, n, 2000), torch.float64)
    assert P.objective(A, w, best).min() == pytest.approx(min(plain))


@pytest.mark.parametrize("values", ["float", "integer"])
@pytest.mark.parametrize("kind,k", P.SHAPES)
def test_trace_follows_kernel(kind, k, values):
    # follow() asserts equal moves and states against the kernel and the API.
    row = P.trace_row((kind, 128, k, values, 3000, 2))
    assert row["verified"] and row["accepted"] > 0
    if values == "integer":
        assert row["error"]["total"] == [0, 0, 0] and row["disagree_original"] == 0


def test_scaled_objectives_are_equivalent():
    A, w = P.problem("fm", 12, 3, "float", 1)
    x = np.random.default_rng(1).integers(0, 2, (50, 12))
    np.testing.assert_allclose(
        P.objective(A * np.sqrt(10), w * 10, x), 10 * P.objective(A, w, x), atol=1e-9
    )
