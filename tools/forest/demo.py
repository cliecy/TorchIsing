"""Independent edge replay and small exhaustive check for both directions."""
from itertools import product

from .cut import CutChain


def main():
    i = [0, 1, 0, 2, 1, 2, 3, 4]
    j = [1, 0, 2, 3, 3, 4, 4, 4]
    w = [127, -127, -3, 4, 0, 1, -6, 5]

    def score(bits):
        return sum(c for a, b, c in zip(i, j, w) if bits[a] != bits[b])

    for maximize in (False, True):
        sign = 1 if maximize else -1
        with CutChain(5, (i, j), w, seed=9, maximize=maximize) as search:
            first, bits = search.step()
            assert score(bits) == first
            x, y = [0, 1, 1, 0, 1], [0, 0, 1, 1, 0]
            value, child, bound = search.combine(x, y)
            assert score(child) == value and set(child) <= {0, 1}
            assert sign * (value - score(x)) >= bound >= max(
                0, sign * (score(y) - score(x))
            )
            optimum = (max if maximize else min)(map(score, product((0, 1), repeat=5)))
            assert sign * value <= sign * optimum
            print("maximize", maximize, "child", value, "optimum", optimum)


if __name__ == "__main__":
    main()
