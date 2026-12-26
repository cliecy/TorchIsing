"""Run with python -m examples.recommend from the checkout."""

import torch

from torchising.recommend import solve


def main():
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1024, 1024, generator=g, dtype=torch.float64)
    for strategy in ("auto", "baseline"):
        answer = solve(q, seed=19, offset=-2.75, maximize=True, strategy=strategy)
        x = answer.best_solution.double()
        torch.testing.assert_close(answer.best_energy, x @ q @ x - 2.75)
        print(answer.solver_metadata, answer.best_energy.item())


if __name__ == "__main__":
    main()
