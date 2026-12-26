import pytest

from torchising.dense_plus import solve_dense_plus
from torchising.recommend import solve


def test_dense_plus_contract():
    with pytest.raises(ValueError, match="CUDA"):
        solve_dense_plus([[1]], device="cpu")
    with pytest.raises(ValueError, match="CUDA"):
        solve(Q=[[1]], strategy="dense_plus", device="cpu")
    for kwargs in (
        dict(J=[[1]]),
        dict(Q=[[1]], linear=[1]),
        dict(V=[[1]], linear=[1]),
        dict(Q=[[1]], warm_start=[0]),
    ):
        with pytest.raises(ValueError, match="requires Q"):
            solve(**kwargs, strategy="dense_plus", device="cpu")
