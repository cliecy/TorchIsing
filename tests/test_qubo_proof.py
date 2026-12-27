import random
import sys
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

import pytest

from torchising.cut_blocks import BlockLimit

# Resolve checkout-only examples after selecting the installed package under -I.
sys.path.append(str(Path(__file__).resolve().parents[1]))
try:
    from examples import qubo_proof as qp
finally:
    sys.path.pop()


def dense(n):
    i, j = zip(*combinations(range(n), 2))
    return {"indices": (i, j), "values": [2] * len(i), "linear": [1] * n, "offset": -17}


def test_random_exhaustive():
    rng = random.Random(7253901)
    for n in range(9):
        for _ in range(5):
            i, j = ([rng.randrange(n) for _ in range(3 * n)] for _ in range(2))
            w = rng.choices([-5, -1, 0, 4], k=len(i))
            b = rng.choices([-7, 0, 1], k=n)
            vals = [
                13
                + sum(c * t for c, t in zip(b, x))
                + sum(c * x[u] * x[v] for u, v, c in zip(i, j, w))
                for x in product(range(2), repeat=n)
            ]
            for direction in [False, True]:
                d = {
                    "indices": (i, j),
                    "values": w,
                    "linear": b,
                    "offset": 13,
                    "maximize": direction,
                }
                a = qp.solve(**d)
                assert a.route == "blocks"
                assert qp.verify(a, **d) == ((max if direction else min)(vals), a.bits)


def test_tie_isolates_and_tampering():
    d = {"indices": ([0, 1], [1, 0]), "values": [3, -3], "linear": [0] * 4, "offset": 3}
    a = qp.solve(**d)
    assert qp.verify(a, **d) == (3, a.bits)
    for bad in [
        replace(a, route="cube"),
        replace(a, route="other"),
        replace(a, value=3.0),
        replace(a, bits=bytes(v ^ 1 for v in a.bits)),
        replace(a, proof=replace(a.proof, digest="")),
    ]:
        with pytest.raises(ValueError):
            qp.verify(bad, **d)
    for change in [
        {"offset": 4},
        {"maximize": True},
        {"values": [4, -4]},
        {"linear": [0, 1, 0, 0]},
    ]:
        with pytest.raises(ValueError):
            qp.verify(a, **(d | change))


def test_only_planning_limits_trigger_fallback(monkeypatch):
    def wrong_route(**kw):
        pytest.fail("unexpected retry")

    monkeypatch.setattr(qp.exact, "solve_qubo", wrong_route)
    with pytest.raises(BlockLimit, match="30 vertices"):
        qp.solve(**dense(30))
    d = dense(3)
    for change in [
        {"values": [1.5] * 3},
        {"linear": [True] * 3},
        {"maximize": 1},
        {"offset": 2**48},
        {"indices": ([0, 1, 3], [1, 2, 0])},
    ]:
        with pytest.raises(ValueError):
            qp.solve(**(d | change))

    def fail(*args, **kwargs):
        raise BlockLimit("replay failed")

    monkeypatch.setattr(qp.qubo_blocks, "verify_qubo", fail)
    with pytest.raises(BlockLimit, match="replay"):
        qp.solve(**d)
    for error in [MemoryError, ArithmeticError, RuntimeError]:

        def crash(error=error, **kwargs):
            raise error

        monkeypatch.setattr(qp.qubo_blocks, "solve_qubo", crash)
        with pytest.raises(error):
            qp.solve(**d)


def test_dense_fallback():
    # Q = (sum x)^2 - 17. The anchor makes a 22-vertex clique.
    d = dense(21)
    if not Path(qp.exact.__file__).with_name("core.so").exists():
        with pytest.raises(OSError):
            qp.solve(**d)
        return
    for direction in [True, False]:
        q = dict(d, maximize=direction)
        a = qp.solve(**q)
        assert a.route == "cube"
        assert qp.verify(a, **q) == (424 if direction else -17, bytes([direction]) * 21)
        for bad in [
            replace(a, route="blocks"),
            replace(a, value=a.value + 1),
            replace(a, proof=replace(a.proof, tree=a.proof.tree[:-1])),
        ]:
            with pytest.raises(ValueError):
                qp.verify(bad, **q)
        with pytest.raises(ValueError):
            qp.verify(a, **dict(q, maximize=not direction))


def test_second_limit_propagates(monkeypatch):
    def refuse(**kwargs):
        raise BlockLimit("work or tree")

    monkeypatch.setattr(qp.exact, "solve_qubo", refuse)
    with pytest.raises(BlockLimit, match="work or tree"):
        qp.solve(**dense(29))


@pytest.mark.parametrize("sign", [-1, 1])
def test_mass_boundary(sign):
    q = dict(indices=([], []), values=[], linear=[sign * 2**48])
    a = qp.solve(**q)
    assert qp.verify(a, **q) == (min(0, sign * 2**48), bytes([int(sign < 0)]))
    with pytest.raises(ValueError):
        qp.solve(**q, offset=1)
    with pytest.raises(ValueError):
        qp.verify(replace(a, proof=b"untrusted"), **q)


def squares(*sizes, isolates=0):
    # Disjoint squared counts share the anchor after reduction.
    edges = []
    n = 0
    for size in sizes:
        edges.extend(combinations(range(n, n + size), 2))
        n += size
    return dict(indices=tuple(zip(*edges)), values=[2] * len(edges),
                linear=[1] * n + [0] * isolates, offset=-17)


def test_oversized_later_block(monkeypatch):
    def unexpected():
        pytest.fail("loaded native code before checking all blocks")

    monkeypatch.setattr(qp.exact, "_lib", unexpected)
    q = squares(1, 30)
    with pytest.raises(BlockLimit, match="30 vertices"):
        qp.solve(**q)
    forged = qp.Answer("cube", bytes(31), -17, qp.exact.Proof(bytes(32), 0, b"", ""))
    with pytest.raises(BlockLimit, match="30 vertices"):
        qp.verify(forged, **q)


def test_reduced_block_limits_and_replay(monkeypatch):
    q = squares(21, 29, 1, isolates=2)
    if not Path(qp.exact.__file__).with_name("core.so").exists():
        with pytest.raises(OSError):
            qp.solve(**q)
        return
    for maximize in (False, True):
        q["maximize"] = maximize
        a = qp.solve(**q)
        assert a.route == "cube"
        value, bits = qp.verify(a, **q)
        assert bits[:51] == bytes([maximize]) * 51
        assert value == (-17 + 21**2 + 29**2 + 1 if maximize else -17)
        with pytest.raises(ValueError):
            qp.verify(a, **dict(q, maximize=not maximize))
        # A cancelling pair between groups does not merge the blocks.
        i, j = q["indices"]
        joined = dict(q, indices=(i + (0, 21), j + (21, 0)),
                      values=q["values"] + [1, -1])
        assert qp.solve(**joined).value == value
        joined["values"][-1] = 1
        with pytest.raises(BlockLimit):
            qp.verify(a, **joined)
        with pytest.raises(BlockLimit):
            qp.solve(**joined)

    args, *_ = qp.qubo_blocks._reduce(**q)
    _, _, digest, _ = qp.exact._problem(**args)
    p = a.proof
    for tree in (p.tree[:-1], p.tree + b"x", bytes(qp.exact.MAX_TREE + 1)):
        binding = qp.exact._binding(digest, p.bits, p.value, tree)
        bad = replace(p, tree=tree, binding=binding)
        with pytest.raises(ValueError):
            qp.verify(replace(a, proof=bad), **q)

    # Restrict the whole proof to the first frame. No per-block reset.
    first = 4 + int.from_bytes(p.tree[:4], "little")
    with monkeypatch.context() as m:
        m.setattr(qp.exact, "MAX_TREE", first)
        with pytest.raises(BlockLimit):
            qp.solve(**q)
        with pytest.raises(ValueError):
            qp.verify(a, **q)
    monkeypatch.setattr(qp.exact, "MAX_WORK", 1)
    with pytest.raises(ValueError):
        qp.verify(a, **q)


def test_global_limits_no_retry(monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("invalid input reached cube")

    monkeypatch.setattr(qp.exact, "solve_qubo", unexpected)
    q = squares(21, 21)
    for bad in (dict(linear=[1] * 2048), dict(offset=2**48),
                dict(values=[2**100] * len(q["values"])),
                dict(indices=([0] * 20000, [1] * 20000), values=[1] * 20000)):
        with pytest.raises(ValueError):
            qp.solve(**(q | bad))


def test_shared_work_budget(monkeypatch):
    if not Path(qp.exact.__file__).with_name("core.so").exists():
        with pytest.raises(OSError):
            qp.exact.solve(2, ([0], [1]), [-1])
        return
    # Two negative bridges each close at the root, spending one node each.
    args = (3, ([0, 1], [1, 2]), [-1, -1])
    with pytest.raises(BlockLimit):
        qp.exact.solve(*args, limit=1)
    proof = qp.exact.solve(*args, limit=2)
    assert qp.exact.verify(proof, *args) == 0
    monkeypatch.setattr(qp.exact, "MAX_WORK", 1)
    with pytest.raises(ValueError):
        qp.exact.verify(proof, *args)
