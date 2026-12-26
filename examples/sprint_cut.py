"""Check a small signed cut against its edges and exhaustive enumeration."""
from itertools import product
from importlib.util import find_spec

from torchising.cut_sprint import SprintCut


def main():
    if find_spec("torchising._sprint") is None:
        print("SprintCut path search requires the optional C++ extension.")
        return
    i, j = [0, 1, 1, 2, 2, 3], [1, 0, 2, 3, 2, 0]
    w = [4, -2, -3, 0, 7, 5]

    def score(bits):
        return sum(c for a, b, c in zip(i, j, w) if bits[a] != bits[b])

    job = SprintCut((i, j), w, n=4, device="cpu")
    result = job.step(7)
    bits = result.best_solution.tolist()
    assert job.complete and set(bits) <= {0, 1}
    assert score(bits) == result.best_energy.item()
    assert score(bits) == max(map(score, product((0, 1), repeat=4)))
    print(bits, score(bits))


if __name__ == "__main__":
    main()
