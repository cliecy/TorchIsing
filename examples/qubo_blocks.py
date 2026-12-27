"""Optional integer QUBO reduction for cut_blocks. Run python -m examples.qubo_blocks."""

import numpy as np
from torchising.cut_blocks import solve_cut_blocks, verify_cut_blocks


def _reduce(indices, values, linear, maximize, offset):
    def integer(x):
        if type(x) is not int and not (
            isinstance(x, np.integer) and x.dtype.kind in "iu"
        ):
            raise ValueError("integer required")
        return int(x)

    n = len(linear)
    i, j = indices
    if (
        n > 2047
        or len(values) > 20000
        or len(i) != len(values)
        or len(j) != len(values)
    ):
        raise ValueError("size")
    b = [integer(x) for x in linear]
    off = integer(offset)
    mass = abs(off) + sum(map(abs, b))
    fields = [2 * x for x in b]
    raw = []
    u, v, w = [], [], []
    for a, z, c in zip(i, j, values, strict=True):
        a, z, c = map(integer, (a, z, c))
        if not 0 <= a < n or not 0 <= z < n:
            raise ValueError("index")
        mass += abs(c)
        raw.append((a, z, c))
        fields[a] += c
        fields[z] += c
        u.append(a)
        v.append(z)
        w.append(-c)
    if mass > 2**48:
        raise ValueError("coefficient mass")
    for a, c in enumerate(fields):
        if c:
            u.append(a)
            v.append(n)
            w.append(c)
    if len(w) > 20000:
        raise ValueError("too many edges after reduction")
    return (
        dict(n=n + 1, indices=(u, v), weights=w, maximize=maximize, offset=2 * off),
        b,
        raw,
        off,
    )


def solve_qubo(indices, values, *, linear, maximize=False, offset=0):
    """Return a cut proof for twice the QUBO objective."""
    args, *_ = _reduce(indices, values, linear, maximize, offset)
    return solve_cut_blocks(**args)


def verify_qubo(proof, indices, values, *, linear, maximize=False, offset=0):
    """Return the original integer objective and decoded binary assignment."""
    args, b, raw, off = _reduce(indices, values, linear, maximize, offset)
    doubled = verify_cut_blocks(proof, **args)
    x = bytes(t ^ proof.bits[-1] for t in proof.bits[:-1])
    value = (
        off
        + sum(c * t for c, t in zip(b, x, strict=True))
        + sum(c * x[a] * x[z] for a, z, c in raw)
    )
    if doubled != 2 * value:
        raise ValueError("reduction mismatch")
    return value, x


if __name__ == "__main__":
    d = dict(indices=([0, 1], [1, 2]), values=[-7, 4], linear=[1, 1, -3], offset=2)
    score, bits = verify_qubo(solve_qubo(**d), **d)
    print(score, list(bits))
