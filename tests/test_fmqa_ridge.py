import numpy as np
import pytest

from benchmarks.ttt.acquisition.online import trial
from benchmarks.ttt.acquisition.verify import admittance, replay, unpack
from benchmarks.ttt.extension import robust
from benchmarks.ttt.problems import film
from torchising.fmqa_ridge import LocalRidge, optimize_ridge


def test_updates_match_batch_solution():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(7, 9))
    y = rng.normal(size=7)
    model = LocalRidge(x, y)
    d = rng.normal(size=(8, 9))
    g = rng.normal(size=8)
    model.update(d, g)
    a = np.vstack((x - x.mean(0), d))
    b = np.r_[y - y.mean(), g]
    lengths = np.linalg.norm(a, axis=1).clip(min=1)
    a /= lengths[:, None]
    b /= lengths
    precision = a.T @ a + 0.25 * np.eye(9)
    np.testing.assert_allclose(
        model.theta, np.linalg.solve(precision, a.T @ b), atol=1e-12
    )
    np.testing.assert_allclose(model.inverse, np.linalg.inv(precision), atol=1e-12)


@pytest.mark.parametrize("width", [1, 8])
def test_query_once(width):
    seen = set()

    def objective(bits):
        key = tuple(bits.tolist())
        assert key not in seen
        seen.add(key)
        return bits.sum()

    result = optimize_ridge(objective, 4, initial=1, queries=3, rounds=5, width=width)
    assert len(seen) == 16
    assert result == {"value": 4.0, "calls": 16, "best": [1, 1, 1, 1]}


@pytest.mark.parametrize(
    "options", [{"queries": 0}, {"width": -1}, {"exploration": np.nan}, {"initial": 30}]
)
def test_invalid(options):
    with pytest.raises(ValueError):
        optimize_ridge(np.sum, 6, **options)
    with pytest.raises(ValueError):
        optimize_ridge(lambda _: np.nan, 6)


@pytest.mark.parametrize("factory", [film, robust])
def test_replay_independent(factory):
    row = trial(factory(281, 8), 8, 4, "ridge/5/8", 17)
    scorer = admittance(281, 8, factory is robust)

    def check(bits, audit=False):
        return scorer(unpack(bits, 8), audit)

    result = replay(row, 8, check, {"32": -1.0, "64": 2.0})
    assert result["events"]["32"]["call"] == 1
    assert result["events"]["64"]["call"] is None
    row["trace"][1][1] += 1.0
    with pytest.raises(ValueError, match="invalid true"):
        replay(row, 8, check, {})
