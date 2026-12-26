import pytest
import torch

from torchising.recommend import prepare_sparse, solve
from torchising.sparse import solve_sparse
from torchising.verification import verify_candidates, rerank_candidates


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "strategy", ["elite", "sparse_plus", "baseline", "auto", "colored"]
)
def test_sparse_joint_sum(sign, strategy):
    if strategy != "colored":
        pytest.importorskip("torchising._native")
        if strategy in ("elite", "sparse_plus"):
            pytest.importorskip("torchising._breakout")
    kw = dict(
        indices=([], []),
        values=[],
        linear=[sign * 1e16, sign * 1.0],
        offset=-sign * 1e16,
        maximize=sign > 0,
    )
    if strategy in ("elite", "sparse_plus"):
        with prepare_sparse(**kw, strategy=strategy) as g:
            for seed in (1, 2):
                assert g.step(seed).best_energy.item() == sign
    if strategy == "colored":
        r = solve_sparse(**kw, mode="colored", seed=1)
    else:
        r = solve(**kw, strategy=strategy, seed=1)
    assert r.best_solution.tolist() == [1, 1]
    assert r.best_energy.item() == sign


@pytest.mark.parametrize("sign", [-1, 1])
def test_duplicate_reversed_and_batched_terms(sign):
    kw = dict(
        indices=([0, 1, 0], [1, 0, 1]),
        values=[sign * 1e16, sign * 1.0, -sign * 1e16],
        linear=[0.0, 0.0],
        offset=[-sign * 0.25, sign * 0.25],
    )
    bits = torch.tensor([[[1, 1], [0, 1]], [[1, 1], [0, 1]]])
    y = verify_candidates(bits, **kw)
    assert y[:, 0].tolist() == [sign * 0.75, sign * 1.25]
    assert torch.equal(rerank_candidates(bits, maximize=sign > 0, **kw).energies, y)


def test_nonintegral_prepared_snapshot():
    pytest.importorskip("torchising._breakout")
    b = [1e12, 0.0001]
    with prepare_sparse(([], []), [], linear=b, offset=-1e12, maximize=True) as graph:
        b[1] = 9
        assert graph.step(1).best_energy.item() == 0.0001


@pytest.mark.parametrize("seed", [7, 2**63 - 2, 2**63 - 1])
def test_long_seed_ring(seed, monkeypatch):
    pytest.importorskip("torchising._breakout")
    pytest.importorskip("torchising._native")
    from torchising.sparse_plus import SparsePlus

    original = SparsePlus._step
    seen = []

    def capture(self, k):
        seen.append(k)
        return original(self, k)

    monkeypatch.setattr(SparsePlus, "_step", capture)
    result = solve(
        indices=([0], [1]),
        values=[1],
        linear=[1, 2],
        strategy="sparse_plus",
        budget="long",
        seed=seed,
    )
    assert seen == [(seed + k) % 2**63 for k in range(3)]
    assert result.best_energy.item() == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_offset_resolves_subtotal_tie(sign):
    kw = dict(
        indices=([], []),
        values=[],
        linear=[sign * 1e16, sign * 1.0],
        offset=-sign * 1e16,
        maximize=sign > 0,
    )
    for pool in ([[1, 0], [1, 1]], [[1, 1], [1, 0]]):
        result = rerank_candidates(pool, **kw)
        assert result.best_solution.tolist() == [1, 1]
        assert result.best_energy.item() == sign
        assert solve(**kw, strategy=lambda **_: pool).best_energy.item() == sign
    # Conversely, a large offset can conceal a clear subtotal winner.
    kw.update(offset=sign * 1e20, linear=[sign, sign])
    assert rerank_candidates([[1, 0], [1, 1]], **kw).best_solution.tolist() == [1, 1]


@pytest.mark.parametrize("sign", [-1, 1])
def test_plus_resolves_subtotal_tie(sign):
    import numpy as np

    pytest.importorskip("torchising._breakout")
    pytest.importorskip("torchising._native")
    with prepare_sparse(
        ([], []),
        [],
        linear=[sign * 1e16, sign * 1.0],
        offset=-sign * 1e16,
        maximize=sign > 0,
        strategy="sparse_plus",
    ) as graph:
        for bit in (0, 1, 0):
            graph._consider(np.array([1, bit], dtype=np.uint8))
        assert graph._best.tolist() == [1, 1]
