"""Run from an installed package. Add --cuda only with Triton, CuPy and SciPy."""
import argparse
from importlib.util import find_spec

import torch

from torchising.low_rank_portfolio import PreparedPortfolio
from torchising.recommend import solve


def main(cuda):
    torch.set_num_threads(1)
    device = "cuda" if cuda else "cpu"
    g = torch.Generator().manual_seed(41)
    v = torch.randn(1024, 32, generator=g, dtype=torch.double) / 32**0.5
    w = torch.randn(1024, generator=g, dtype=torch.double)
    job = PreparedPortfolio(v, w, offset=-2., device=device, seed=17)
    for i, answer in enumerate(job.run(3), 1):
        x = answer.best_solution.double()
        a = v * x[:, None]
        score = w @ x + (a[1:] * a[:-1].cumsum(0)).sum() - 2.
        torch.testing.assert_close(score, answer.best_energy)
        print("FM", i, score.item(), answer.solver_metadata.get("routes"))

    q = torch.tensor([[-1., 1.], [0., -2.]], dtype=torch.double)
    result = solve(Q=q, device="cpu", seed=7)
    x = result.best_solution.double()
    torch.testing.assert_close(x @ q @ x, result.best_energy)
    print("QUBO", x.tolist(), result.best_energy.item())

    edges = ([0, 1], [1, 2])
    weights = [2, -4]
    problem = dict(indices=edges, values=weights, linear=[1, 0, 3], offset=-1)
    if find_spec("torchising._flow"):
        from torchising.sparse_flow import solve_sparse_flow, verify_sparse_flow

        proof = solve_sparse_flow(**problem)
        score = verify_sparse_flow(proof, **problem)
        assert score == proof.best_energy.item()
        print("COO verified", score)
    if all(find_spec("torchising." + name) for name in ("_native", "_breakout", "_opening")):
        from torchising.sparse_anytime import SparseAnytime

        with SparseAnytime(**problem) as search:
            for seed in (7, 8):
                result = search.step(seed)
                a, b, c = result.best_solution.tolist()
                assert result.best_energy.item() == a + 3*c + 2*a*b - 4*b*c - 1
                print("COO heuristic", result.best_energy.item())
    if cuda:
        from torchising.cut_valley import ValleyCut
        from torchising.dense_anytime import DenseAnytime

        it = DenseAnytime(q).run(seed=17, guard_ms=5)
        for _ in range(2):
            answer = next(it)
            x = answer.best_solution.double()
            assert (x @ q @ x).item() == answer.best_energy
            print("Dense", answer.best_energy)
        cut = ValleyCut(edges, weights, n=3)
        answer = cut.step(17)
        a, b, c = answer.best_solution.tolist()
        assert answer.best_energy.item() == 2*(a != b) - 4*(b != c)
        print("Max-Cut", answer.best_energy.item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    main(parser.parse_args().cuda)
