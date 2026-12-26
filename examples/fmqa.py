"""From the repository root run python -m examples.fmqa."""

from benchmarks.ttt.problems import film
from torchising.fmqa import Population, optimize

if __name__ == "__main__":
    objective = film(seed=281, n=24)
    for name, solver in (
        ("random", None),
        ("FM + population", Population(warm="reset")),
    ):
        result = optimize(
            objective, 24, solver, seed=51, rank=4, guided=solver is not None
        )
        initial = max(t[1] for t in result["trace"][:24])
        print(
            f"{name}   initial {initial:.4f}   final {result['value']:.4f}   "
            f"{len(result['trace'])} true calls   {1000 * result['elapsed_s']:.1f} ms"
        )
