from fractions import Fraction
import numpy as np
import pytest
from torchising import _dense_exact as de


def test_bins(monkeypatch):
    native = de._native_bins
    if native is None:
        pytest.skip("optional extension absent")
    x = (
        np.random.default_rng(987)
        .integers(2**64, size=4096, dtype=np.uint64)
        .view(np.float64)
    )
    x[~np.isfinite(x)] = 5e-324
    assert de._units(x) == sum(map(Fraction, x)) * de._UNIT
    for bad in (
        x[::2],
        x.astype(np.dtype("d").newbyteorder("S")),
        np.zeros(2, "f"),
        np.zeros(de._BLOCK + 1),
        np.full(1025, np.nan),
        np.full(1025, np.inf),
    ):
        with pytest.raises((ValueError, BufferError)):
            native(bad)
    cases = [
        np.full(de._BLOCK, v)
        for v in (np.finfo(float).max, -1.9999999999999998, -5e-324)
    ]
    out = list(map(de._units, cases))
    monkeypatch.setattr(de, "_native_bins", None)
    assert out == list(map(de._units, cases))


def test_span(monkeypatch):
    import torch
    from torchising import _dense_grid as grid

    if grid._span is None:
        pytest.skip("optional extension absent")
    gen = torch.Generator().manual_seed(476)
    for n in (9, 513):
        q = torch.randint(-1024, 1024, (n, n), generator=gen).double()
        for value in (
            0.0,
            1.0,
            2.0**-26,
            2.0**-50,
            5e-324,
            2.0**-850,
            2.0**900,
            float("nan"),
        ):
            q[0, 1] = value
            native = grid.certified(q, None)
            with monkeypatch.context() as mp:
                mp.setattr(grid, "_span", None)
                assert native == grid.certified(q, None)
    for v in [
        np.zeros(8, "f"),
        np.zeros(8, dtype=np.dtype("d").newbyteorder("S")),
        np.zeros(8)[::2],
    ]:
        with pytest.raises((ValueError, BufferError)):
            grid._span(v)
