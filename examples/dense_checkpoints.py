"""Run on CPU, or pass --cuda for three optional checkpoint searches."""

import argparse
import torch

from torchising.recommend import solve


def main(cuda):
    q = torch.randn(64, 64, generator=torch.Generator().manual_seed(17),
                    dtype=torch.double)
    offset = 0.375

    def check(name, result):
        x = result.best_solution.cpu().double()
        assert x.shape == (len(q),) and ((x == 0) | (x == 1)).all()
        score = x @ q @ x + offset
        torch.testing.assert_close(score, torch.as_tensor(result.best_energy, dtype=q.dtype))
        print(name, score.item())

    answer = solve(Q=q, offset=offset, seed=7, device="cpu")
    check("CPU", answer)
    if not cuda:
        return

    from torchising.dense_anytime import solve_dense_anytime
    from torchising.dense_ramp import DenseRamp
    from torchising.dense_walk import DenseWalk

    def inspect(name, run):
        try:
            for _ in range(2):
                check(name, next(run))
        finally:
            run.close()

    inspect("Selective", solve_dense_anytime(q, offset=offset, seed=7, selective=True))
    inspect("Ramp", DenseRamp(q, offset=offset).checkpoints(seed=7, short=True))
    inspect("Walk", DenseWalk(q, offset=offset).checkpoints(seed=7, effort="middle"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    main(parser.parse_args().cuda)
