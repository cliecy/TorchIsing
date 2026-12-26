import pytest
import torch

from torchising import low_rank_radial as rd


def panel():
    gen = torch.Generator().manual_seed(518)
    v = torch.randn(4, 1024, 32, generator=gen, dtype=torch.double) / 32**0.5
    w = torch.randn(4, 1024, generator=gen, dtype=torch.double)
    v[:, ::12] *= 4
    v[1, 0] *= 10
    v[2, 0] = v[2, 1]
    v[3, :, 1] = v[3, :, 0]
    return v, w


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed(device):
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("SM80+")
        pytest.importorskip("triton")
    v, w = panel()
    warm = (w < 0).double()
    offset = torch.arange(4, dtype=torch.double) - 2

    def score(bits):
        chosen = bits.double()[..., None] * v
        return (w * bits).sum(1) + (
            chosen[:, 1:] * chosen[:, :-1].cumsum(1)
        ).sum((1, 2)) + offset

    previous = score(warm)
    job = rd.PreparedRadial(v, w, device=device, warm_start=warm, offset=offset)
    for out in job.run(3):
        x = out.best_solution
        assert ((x == 0) | (x == 1)).all()
        torch.testing.assert_close(score(x), out.best_energy)
        assert (out.best_energy <= previous + 1e-10).all()
        previous = out.best_energy
        if device == "cuda" and out.solver_metadata["step"] == 1:
            assert "full-space guided" in out.solver_metadata["proposal_paths"]
            assert "FP64 prefix + guided" in out.solver_metadata["proposal_paths"]
            assert "directional tail repair" in out.solver_metadata["proposal_paths"]


def test_no_extension(monkeypatch):
    monkeypatch.setattr(rd, "find_spec", lambda name: None)
    v, w = panel()
    out = rd.solve_low_rank_radial(v, w, device="cpu")
    assert out.solver_metadata["proposal_paths"] == ["FP64 prefix"] * 2
    bad = torch.zeros_like(w)
    bad[0, 1] = 1.00000001
    with pytest.raises(ValueError):
        rd.PreparedRadial(v, w, device="cpu", warm_start=bad)


def test_cancellation():
    a = 400000.5
    v = [[a, 1, -a], [a, 1+2**-16, a]]
    out = rd.solve_low_rank_radial(v, [-900000., -2.], offset=900001.-2**-17,
                                   device="cpu")
    assert out.best_energy == 2**-17
    with pytest.raises(ValueError):
        rd.solve_low_rank_radial(v, [torch.tensor(-2**53-1), 1.], device="cpu")
