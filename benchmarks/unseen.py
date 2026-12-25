"""Generated panels: the archived one (defaults), development and frozen ones."""

import hashlib
import numpy as np


FAMILIES = ("dense", "sparse", "sk", "ea", "fm", "cut")
NEW_FAMILIES = ("community", "float")


def panel(tag="new-panel-01", families=FAMILIES, reps=4, prefix=""):
    """Yield cases seeded by ``tag``. The defaults reproduce the archived panel."""
    for family in families:
        for level, n in enumerate((32, 64, 128, 256, 512)):
            if family == "ea":
                n = (6, 8, 12, 16, 24)[level] ** 2
            for rep in range(reps):
                case = f"{family}-{n}-{rep}"
                seed = int.from_bytes(
                    hashlib.sha256((tag + "/" + case).encode()).digest()[:8],
                    "little",
                )
                g = np.random.default_rng(seed)
                i, j = np.triu_indices(n, 1)
                b = g.integers(-10, 11, n)
                if family in ("sparse", "cut", "float"):
                    keep = g.random(len(i)) < min(0.25, 8 / (n - 1))
                    i, j = i[keep], j[keep]
                if family == "community":
                    # Expected degree about 8 inside a block of 16 and 2 across.
                    block = g.permutation(n) // 16
                    inside = block[i] == block[j]
                    keep = g.random(len(i)) < np.where(inside, 0.5, 2 / n)
                    i, j = i[keep], j[keep]
                if family == "ea":
                    grid = np.arange(n).reshape(int(np.sqrt(n)), -1)
                    i = np.tile(grid.ravel(), 2)
                    j = np.r_[np.roll(grid, 1, 0).ravel(), np.roll(grid, 1, 1).ravel()]
                if family in ("sk", "ea", "cut", "community"):
                    # A weighted cut, equivalent to a zero-field signed Ising model.
                    w = (
                        g.choice([-1, 1], len(i))
                        if family in ("sk", "ea")
                        else g.integers(1, 11, len(i))
                    )
                    v = -2 * w
                    b = np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)

                    def check(x, i=i, j=j, w=w):
                        return int(w[x[i] != x[j]].sum())
                elif family == "fm":
                    f = g.integers(-2, 3, (n, 8))
                    v = (f @ f.T)[i, j]

                    def check(x, f=f, b=b):
                        y = x.astype(np.int64)
                        return int(
                            y @ b + (((y @ f) ** 2).sum() - y @ (f * f).sum(1)) // 2
                        )
                elif family == "float":
                    b, v = g.normal(size=n), g.normal(size=len(i))

                    def check(x, i=i, j=j, v=v, b=b):
                        return float(x @ b + v @ (x[i] * x[j]))

                else:
                    v = g.integers(-10, 11, len(i))

                    def check(x, i=i, j=j, v=v, b=b):
                        return int(x @ b + v @ (x[i] * x[j]))

                mask = v != 0
                linear = b.astype("<f8")
                edges = (
                    i[mask].astype("<i4"),
                    j[mask].astype("<i4"),
                    v[mask].astype("<f8"),
                )
                sha = hashlib.sha256(
                    b"".join(u.tobytes() for u in (linear, *edges))
                ).hexdigest()
                yield prefix + case, linear, edges, check, sha
