import numpy as np
import pytest
import simd


def test_dispatch(monkeypatch):
    a = np.arange(289, dtype="f").reshape(17, 17)
    x = np.arange(17, dtype="d") - 5
    for fn in (simd._native, None):
        monkeypatch.setattr(simd, "_native", fn)
        for q in (a, a.T, a.astype("d") + 2.0**-30):
            assert simd.simd(q, x) == x @ q @ x
        with pytest.raises(ValueError):
            simd.simd(a, x[:-1])
