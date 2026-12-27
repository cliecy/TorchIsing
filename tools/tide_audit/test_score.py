"""Only run native checks with a trusted, explicitly built library."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tools.tide_audit.score import SpinAudit


@pytest.fixture(scope="module")
def score():
    lib = Path(__file__).with_name("tide.so")
    if not lib.is_file() or lib.is_symlink():
        pytest.skip("build tools/tide_audit/tide.so first")
    try:
        return SpinAudit(lib)
    except RuntimeError:
        pytest.skip("AVX2/FMA unavailable")


@pytest.mark.parametrize("n", [1, 3, 7, 8, 9, 15, 16, 17, 33, 513])
def test_edges(score, n):
    r = np.random.default_rng(18)
    a = np.empty(4*n*n+1, 'u1')[1:].view('f').reshape(n, n)
    a[:] = r.integers(-50, 50, a.shape) / 128
    x = r.choice([-1, 1], n)
    h = r.standard_normal(n, dtype='f')
    for data in (a, a.T, a.copy()):
        ref = x @ data.astype('d') @ x + x @ h.astype('d') + 1.125
        assert score(data, x, h, 1.125) == ref
        assert score(data, x, h, 1.125) == ref


def test_cancellation(score):
    a = np.zeros((17, 17), 'f')
    a[0, [0, 1, 16]] = [2**100, 1, -2**100]
    h = np.zeros(17, 'f')
    h[:3] = [2**90, 0.25, -2**90]
    assert score(a, np.ones(17), h, -1.125) == 0.125
    a[0, 16] = 0
    assert score(a, np.ones(17), h, -2.**100) == 1.25


def test_invalid(score):
    a = np.eye(8, dtype='f')
    x = np.ones(8)
    for args in [(a[:0,:0], []), (a, x[:-1]), (a, x*0), (a.astype('d'), x),
                 (a, x, x), (a, x, None, np.nan), (a, x, None, 2**54+1),
                 (a, x, np.full(8, np.inf, 'f')), (a*np.nan, x), (a, np.nan*x)]:
        with pytest.raises(ValueError):
            score(*args)


def test_unsupported():
    with patch("tools.tide_audit.score.ct.CDLL") as load:
        load.return_value.tide_available.return_value = 0
        with pytest.raises(RuntimeError, match="AVX2"):
            SpinAudit(__file__)
        load.return_value.tide_quadratic.assert_not_called()


def test_ties_and_subnormals(score):
    a = np.zeros((9, 9), "f")
    a[0, 8] = 0.5
    x = np.ones(9)
    assert score(a, x, offset=2**52, exact=True) == 2**52
    a[1, 0] = np.nextafter(np.float32(0), np.float32(1))
    assert score(a, x, offset=2**52, exact=True) == 2**52 + 1
    a[0, 8] = np.finfo("f").max
    a[8, 0] = -a[0, 8]
    assert score(a, x) == float(a[1, 0])
    with pytest.raises(ValueError):
        score(np.ma.array(a, mask=True), x)
