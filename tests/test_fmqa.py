import numpy as np
import pytest
import torch

from benchmarks.ttt.adapters import adapter, expand
from benchmarks.ttt.problems import film, instance, value
from benchmarks.ttt.timing import measure
from torchising.fmqa import Population, Samples, evaluate, fit, optimize


@pytest.mark.parametrize("name", ["dense", "original", "population", "random"])
@pytest.mark.parametrize("maximize", [False, True])
def test_original_coefficients(name, maximize):
    data = instance(1, 3, 17, 5)
    out = adapter(name)(*data, maximize, 3)
    assert out.bits.shape[0] == 3
    for x, e in zip(out.bits.transpose(1, 0, 2), out.energies.T):
        dense = np.einsum("bi,bij,bj->b", x, expand(*data[:2]), x) + data[2]
        np.testing.assert_allclose(e, dense, atol=1e-11)
        np.testing.assert_allclose(value(data, x), dense, atol=1e-11)
    assert (np.diff(out.energies, axis=1) * (1 if maximize else -1) <= 1e-10).all()


def test_batched_fit():
    x = np.random.default_rng(8).integers(2, size=(2, 30, 4))
    y = np.stack([x[0, :, 0] * x[0, :, 1], np.ones(30)])
    model = fit(x, y, 2, 10, epochs=200)
    assert np.mean((evaluate(*model, x) - y) ** 2) < 0.002
    with pytest.raises(ValueError):
        fit(x, y * np.nan, 1, 1)


def test_reset_and_projection_refresh():
    v, w, c = instance(2, 2, 12, 3)
    pop = Population(steps=1, warm="reset")
    before = pop(v, w, c, False, 41)
    # Equivalent basis for one problem and reversed strong field for the other.
    u = np.concatenate([-v, np.zeros_like(v)], axis=2)
    h = w.copy()
    u[1] = 0
    h[1] *= -100
    h[0] += 0.01
    after = pop(u, h, c, False, 42)
    assert after.info["reused"] == 16
    elites = before.bits[:, :16]
    e = evaluate(u, h, c, elites)
    neighbors = np.abs(elites[0, :, None, :] - np.eye(12))
    optimal = np.minimum(
        e[0],
        evaluate(u[:1], h[:1], c[:1], neighbors.reshape(1, -1, 12))
        .reshape(16, 12)
        .min(1),
    )
    for score in optimal:
        assert np.isclose(after.energies[0], score).any()
    assert pop(u, h, c, True, 43).info["reused"] == 0


def test_budget_domain_duplicate_repair():
    def same(*a, **kw):
        return Samples(np.zeros((1, 4, 3)), np.zeros((1, 4)))

    kw = {"rounds": 2, "queries": 3, "initial": 2, "epochs": 1}
    out = optimize(np.sum, 3, same, **kw)
    assert len({r[0] for r in out["trace"]}) == 8
    assert out["value"] == 3
    assert out["history"][0]["duplicates"] == 3
    assert out["trace"][0][:2] == optimize(np.sum, 3, **kw)["trace"][0][:2]
    with pytest.raises(ValueError):
        optimize(np.sum, 2, same, **kw)
    with pytest.raises(ValueError):
        optimize(lambda x: np.inf, 3, same, **kw)


def test_clock_and_batch():
    data = np.zeros((2, 1, 1)), np.ones((2, 1)), np.zeros(2)

    def call(*a, seed, **kw):
        bits = np.array([seed, 1 - seed]).reshape(2, 1, 1)
        return Samples(bits, bits[..., 0], {"internal_s": 1.0e-6})

    def timed(end):
        clock = iter([0, 0.001, 0.002, 0.003, 0.004, end, end])
        return measure(
            call,
            data,
            True,
            np.ones(2),
            0,
            5,
            once=False,
            clock=lambda: next(clock, end),
        )

    late = timed(0.006)
    assert late["first_s"] is None and late["censor_s"] == 0.005
    assert late["energy"] == [0, 1]
    hit = timed(0.005)
    assert hit["first_s"] == 0.005 and hit["status"] == "hit"


@pytest.mark.parametrize("error", ["invalid", "oom", "error"])
def test_invalid(error):
    data = instance(2, 2, 4, 2)

    def bad(*a, **kw):
        if error == "invalid":
            return Samples(np.ones((2, 1, 4)), np.full((2, 1), np.nan))
        raise torch.OutOfMemoryError() if error == "oom" else RuntimeError()

    assert measure(bad, data, False, np.zeros(2), 0, 10)["status"] == error


def test_film_independent_transfer_matrix():
    d = np.random.default_rng(5).uniform(45, 125, 4)
    bits = [1, 0, 1, 1]
    values = []
    for wave in np.linspace(450, 850, 81):
        m = np.eye(2)
        for width, index in zip(d, np.where(bits, 2.3, 1.45)):
            angle = 2 * np.pi * width * index / wave
            a, b = np.cos(angle), 1j * np.sin(angle)
            m = m @ np.array([[a, b / index], [b * index, a]])
        p, q = m @ [1, 1.52]
        values.append(abs((p - q) / (p + q)) ** 2)
    assert film(5, 4)(bits) == pytest.approx(np.mean(values))


@pytest.mark.parametrize("method", ["hill", "guided", "original_guided"])
def test_adaptive_designs(method):
    solver = None if method == "hill" else adapter(method)
    result = optimize(
        np.sum,
        6,
        solver,
        seed=39,
        initial=8,
        queries=4,
        rounds=5,
        epochs=4,
        hill=method == "hill",
        guided=method != "hill",
    )
    assert len({v[0] for v in result["trace"]}) == 28
    assert result["value"] == sum(result["best"])


def test_packed_witness():
    data = instance(137, 5, 9, 4)
    result = measure(
        adapter("population"), data, False, np.full(5, 1.0e6), 45, 1000, once=True
    )
    bits = np.unpackbits(
        np.frombuffer(bytes.fromhex(result["first_bits"]), np.uint8), count=45
    )
    np.testing.assert_allclose(value(data, bits.reshape(5, 9)), result["energy"])


def test_merge_sweep():
    out = optimize(np.sum, 8, seed=37, initial=1, queries=4, rounds=6, merge=True)
    assert len({r[0] for r in out["trace"]}) == 25
    assert any(r["combined"] for r in out["history"])
    assert out["value"] == 8


def test_censored_stats():
    from benchmarks.ttt.report import interval, quantile

    assert quantile([0.01, None, 0.02, None], 0.5) == 0.02
    assert quantile([0.01, None, 0.02, None], 0.95) is None
    assert interval([(2, 1), (2, 3), (3, 4)])[0] == 3


def test_robust_replay():
    from benchmarks.ttt.extension import robust

    obj = robust(281, 4)
    bits = np.array([1, 0, 0, 1])
    assert 0 < obj(bits) < 1
    assert obj(bits) != obj(bits, True)
    assert obj(bits) == robust(281, 4)(bits)


def test_digit_encoding():
    pytest.importorskip("sklearn")
    from benchmarks.ttt.feasibility import independent
    from benchmarks.ttt.problems import digits

    score, check = digits(281, 64), independent(281)
    for bits in [np.zeros(64), np.arange(64) % 2, np.ones(64)]:
        for audit in [False, True]:
            assert score(bits, audit) == pytest.approx(check(bits, audit), abs=1.0e-11)
