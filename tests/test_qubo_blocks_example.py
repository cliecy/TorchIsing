from itertools import product
import pytest
import numpy as np
from pathlib import Path
from runpy import run_path

_example = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "qubo_blocks.py"))
solve_qubo = _example["solve_qubo"]
verify_qubo = _example["verify_qubo"]


def test_qubo_anchor():
    rng = np.random.default_rng(97431)
    for n in range(9):
        for _ in range(8):
            i, j = rng.integers(max(1, n), size=(2, n * 3))
            v = rng.integers(-13, 14, len(i))
            b = rng.integers(-10, 11, n)
            vals = [
                17
                + sum(int(c) * t for c, t in zip(b, x))
                + sum(int(c) * x[a] * x[z] for a, z, c in zip(i, j, v))
                for x in product((0, 1), repeat=n)
            ]
            for direction in (True, False):
                d = dict(
                    indices=(i, j), values=v, linear=b, offset=17, maximize=direction
                )
                proof = solve_qubo(**d)
                assert verify_qubo(proof, **d)[0] == (max if direction else min)(vals)
                with pytest.raises(ValueError):
                    verify_qubo(proof, **(d | dict(offset=18)))
    for bad in (True, 1.5, 2**48 + 1):
        with pytest.raises(ValueError):
            solve_qubo(([], []), [], linear=[bad])


def test_signed_limit_and_anchor():
    from dataclasses import replace
    d = dict(indices=([0, 0], [0, 1]), values=[-2, 7],
             linear=[-1, 3], offset=-(2**48 - 13))
    p = solve_qubo(**d)
    assert verify_qubo(p, **d)[0] == d["offset"] - 3
    with pytest.raises(ValueError):
        verify_qubo(replace(p, bits=p.bits[:-1] + bytes([1-p.bits[-1]])), **d)
    with pytest.raises(ValueError):
        verify_qubo(p, **d, maximize=True)
    with pytest.raises(ValueError):
        solve_qubo(**(d | dict(offset=d["offset"]-1)))
