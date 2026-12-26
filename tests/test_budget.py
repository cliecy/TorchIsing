from importlib.util import find_spec

import numpy as np
import pytest
from benchmarks import budget as B
from benchmarks import budget_report as R

CASE = (
    "toy",
    np.array([1.0, 1.0]),
    (np.array([0]), np.array([1]), np.array([-3.0])),
    lambda x: int(x[0]) + int(x[1]) - 3 * int(x[0]) * int(x[1]),
    "sha",
)


class Clock:
    """Advance only when a fake solver call says so. Units are ms."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now / 1000


def fake(monkeypatch, calls, build_ms=0):
    clock = Clock()
    todo = iter(calls)

    def prepare(method, b, edges, config):
        clock.now += build_ms

        def step(seed):
            ms, value = next(todo)[:2]
            clock.now += ms
            if isinstance(value, Exception):
                raise value
            x, certified = value
            return CASE[3](x), np.array(x, np.uint8), certified

        return step

    monkeypatch.setattr(B, "prepare", prepare)
    return clock


def go(monkeypatch, calls, limits, build_ms=0):
    clock = fake(monkeypatch, calls, build_ms)
    return B.trial("hybrid", CASE, {}, limits, 1, clock)


ZERO, ONE = ([0, 0], False), ([1, 0], False)


def test_exactly_on_time_counts(monkeypatch):
    r = go(monkeypatch, [(64, ZERO), (64, ONE)], [64, 128])
    assert [f[:2] for f in r["found"]] == [[64, 0], [128, 1]]
    assert r["calls"] == [1, 2]
    assert r["overtime"] == [64, None]
    assert [R.outcome(r, t)["score"] for t in (64, 128)] == [0, 1]
    assert R.first_hit(r, 1) == (128, True)


def test_late_answer_is_not_used(monkeypatch):
    r = go(monkeypatch, [(5, ZERO), (6, ONE)], [10])
    assert R.outcome(r, 10) == dict(status="ok", score=0, overtime=pytest.approx(1))
    assert R.first_hit(r, 1) == (10, False)


def test_no_solution(monkeypatch):
    # Building time counts, so the only call returns after the deadline.
    r = go(monkeypatch, [(6, ONE)], [10], build_ms=5)
    assert r["found"] == [] and r["calls"] == [0]
    assert R.outcome(r, 10) == dict(
        status="timeout", score=None, overtime=pytest.approx(1)
    )


def test_never_reaches_target(monkeypatch):
    r = go(monkeypatch, [(4, ZERO)] * 3, [4, 10])
    assert len(r["found"]) == 1
    assert R.first_hit(r, 1) == (10, False)


def test_early_certificate_stops(monkeypatch):
    r = go(monkeypatch, [(2, ([1, 0], True))], [1, 10, 100])
    assert r["certified_ms"] == 2 and r["calls"] == [0, 1, 1]
    assert [R.outcome(r, t)["status"] for t in (1, 10, 100)] == ["timeout", "ok", "ok"]
    assert R.first_hit(r, 1) == (2, True)


def test_errors_are_recorded(monkeypatch):
    r = go(monkeypatch, [(1, ZERO), (1, RuntimeError("boom"))], [10])
    assert "boom" in r["error"] and R.outcome(r, 10)["status"] == "error"
    r = go(monkeypatch, [(1, ([2, 0], False))] * 9, [5])
    assert "invalid assignment" in r["error"]


def test_audit_detects_tampering(monkeypatch):
    r = go(monkeypatch, [(5, ONE), (6, ONE)], [10])
    R.audit([r], {"toy": CASE})
    r["found"][0][1] = 7
    with pytest.raises(AssertionError):
        R.audit([r], {"toy": CASE})


def test_counts_and_pairs(monkeypatch):
    rows = []
    for m, calls in dict(
        hybrid=[(5, ONE), (6, ONE)], ocean=[(5, ZERO), (6, ONE)], jij=[(11, ONE)]
    ).items():
        rows.append(go(monkeypatch, calls, [10]) | dict(method=m))
    monkeypatch.setattr(R, "LABELS", ("long",))
    out = R.expand(rows, {"toy": [10]})
    table = R.compare(out, ["toy"], [1], {"toy": 1}, "long")
    s = R.summarize(table, [1])
    assert s["ocean_wtl"] == [1, 0, 0] and s["ocean_hit_gap"] == 1
    assert s["jij_unpaired"] == 1 and s["jij_timeout"] == 1
    assert (s["hybrid_hits"], s["ocean_hits"], s["jij_hits"]) == (1, 0, 0)


def test_known_losses():
    _, targets, losses = R.history()
    assert {"G5", "bqp100-7", "ea-144-0"} <= set(losses)
    assert len(targets) == 296


@pytest.mark.parametrize("method", ["ocean", "jij"])
def test_reuse_matches_cold_calls(method):
    """Keeping the model and schedule must not change a comparator's samples."""
    dimod = pytest.importorskip("dimod")
    case = next(B.panel("reuse-test", ("sparse",), 1))
    _, b, (i, j, v), check, _ = case
    if method == "ocean":
        sampler = pytest.importorskip("dwave.samplers").SimulatedAnnealingSampler()
    else:
        sampler = pytest.importorskip("openjij").SASampler()
    model = dimod.BinaryQuadraticModel.from_numpy_vectors(
        -b, (i, j, -v), 0.0, dimod.BINARY
    )
    step = B.prepare(method, b, (i, j, v), B.CANDIDATES[method]["8x40"])
    for seed in (3, 4):
        cold = sampler.sample(model, num_reads=8, num_sweeps=40, seed=seed)
        score, x, _ = step(seed)
        assert score == -cold.record.energy.min() == check(x)
        first = cold.record.sample[int(cold.record.energy.argmin())]
        order = np.argsort(np.asarray(cold.variables))
        np.testing.assert_array_equal(x, first[order])


@pytest.mark.parametrize("method", B.METHODS)
def test_every_candidate_runs(method):
    if method != "hybrid":
        pytest.importorskip("openjij")
        pytest.importorskip("dwave.samplers")
    case = next(B.panel("reuse-test", ("float",), 1))
    assert len(B.CANDIDATES[method]) == 12
    B.trial(method, case, B.CANDIDATES[method]["8x40"], [1], 1)  # Import libraries.
    for config in B.CANDIDATES[method].values():
        r = B.trial(method, case, config, [60], 1)
        if method == "hybrid" and not find_spec("torchising._native"):
            assert "C compiler for sparse CPU support" in r["error"]
            assert not r.get("found")
        else:
            assert "error" not in r and r["found"]


def test_new_families():
    g = np.random.default_rng(5)
    for name, b, (i, j, v), check, _ in B.panel("other", B.NEW_FAMILIES, 1, "t-"):
        x = g.integers(0, 2, len(b))
        assert check(x) == pytest.approx(b @ x + v @ (x[i] * x[j]))
        assert name.startswith("t-")


def test_frozen_panel_follows_protocol(tmp_path, monkeypatch):
    """Any protocol edit yields new instances, and edge order never hides a copy."""
    monkeypatch.setattr(B, "ROOT", tmp_path)
    (tmp_path / "protocol.json").write_text("{}")
    first = B.frozen_tag()
    (tmp_path / "protocol.json").write_text('{"a": 1}')
    assert B.frozen_tag() != first
    name, b, (i, j, v), check, sha = next(B.panel(first, ("sparse",), 1))
    turned = (name, b, (j[::-1], i[::-1], v[::-1]), check, sha)
    assert B.canonical((name, b, (i, j, v), check, sha)) == B.canonical(turned)
