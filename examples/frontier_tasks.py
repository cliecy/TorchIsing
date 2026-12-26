"""Standalone CPU examples. Add --cuda for fixed-factor and dense streams."""
import argparse
import torch
from torchising.fmqa import optimize, Population
from torchising.low_rank_bound import solve_low_rank_bound, verify_low_rank_bound
from torchising.recommend import solve


def main(cuda):
    torch.set_num_threads(1)
    # Each observation is an actual call. Replace with your own objective.
    def observe(x):
        return -float((x.sum() - 4)**2 + (x[0] - x[1])**2)

    r = optimize(observe, 12, Population(), initial=10, queries=2, rounds=2,
                 epochs=8, seed=21, rank=3)
    assert len(r["trace"]) == 14
    print("black box", r["value"], len(r["trace"]))
    v, w = [[1, 0], [1, 1]], [-2, -1]
    proof = solve_low_rank_bound(v, w)
    assert verify_low_rank_bound(v, w, proof)
    print("FM bound", proof.upper, proof.optimal)
    answer = solve(indices=([0, 1], [1, 2]), values=[2, -4], linear=[1, 0, 3],
                   offset=-1, device="cpu", seed=7)
    a, b, c = answer.best_solution.tolist()
    assert answer.best_energy.item() == a + 3*c + 2*a*b - 4*b*c - 1
    print("COO", answer.best_energy.item())
    if cuda:
        from torchising.low_rank_track import FactorTracker
        from torchising.dense_anytime import solve_dense_anytime
        g = torch.Generator().manual_seed(247)
        V = torch.randn(1024, 8, generator=g, dtype=torch.double) / 8**.5
        w = torch.randn(1024, generator=g, dtype=torch.double)
        tracker = FactorTracker(V, seed=17)
        for price in (w, w + .001):
            r = tracker.step(price)
            x = r.best_solution.double()
            z = V*x[:, None]
            torch.testing.assert_close(price@x + (z[1:]*z.cumsum(0)[:-1]).sum(), r.best_energy)
            print("tracker", r.best_energy.item(), r.solver_metadata["dual_passes"])
        q = torch.tensor([[-1., 2.], [0., -3.]], dtype=torch.double)
        r = next(solve_dense_anytime(q, seed=17, stabilize=True))
        x = r.best_solution.double()
        assert (x@q@x).item() == r.best_energy
        print("stabilized", r.best_energy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    main(parser.parse_args().cuda)
