"""Optional grouped-response upper bounds for ridge subset selection.

Use exactly the data and arithmetic contract of research.selection_bound.
No proposal code, experiments or external solvers required.
"""
import numpy as np

from research.selection_bound.verify import Ball, reduced, require, upper


def grouped_upper(raw, inc, free, cost, count, cert, basis=None):
    """Unnormalized upper bound for one leaf, with equal contiguous groups."""
    k = raw[1].shape[1]
    n = len(free)
    require(type(count) is int and 1 <= count <= k <= 32 and k % count == 0)
    require(isinstance(cert, np.ndarray) and cert.dtype == np.float64)
    require(cert.shape == (n, 3*count+2*k) and np.isfinite(cert).all())
    require(type(cost) is float and cost >= 0 and np.isfinite(cost))
    if basis is not None:
        require(isinstance(basis, np.ndarray) and basis.dtype == np.int8)
        require(basis.shape == (k,k))
        integers = basis.astype(np.int64)
        require(np.array_equal(integers.T @ integers, 16*np.eye(k, dtype=np.int64)))
        require(count > 1 and n > 0)
    if count == 1 or n == 0:
        return upper(raw, inc, free, cost, cert)
    c, h, b, q, d = reduced(raw, inc, free, cost)
    if basis is not None:
        # Exact dyadic orthogonal transformation, with enclosure propagation.
        change = Ball(basis.astype(np.float64)/4)
        b, d = b @ change, d @ change
    width = k//count
    multipliers = cert[:, :3*count].reshape(n, count, 3)
    require(np.all(multipliers[:, :, :2] > 0))
    y, v = np.split(cert[:, 3*count:], 2, axis=1)

    def squared(x, index):
        divisor = np.repeat(multipliers[:, :, index], width, axis=1)
        # Pad products before division and pad the final positive sum.
        a = np.nextafter(x*x*(1+1e-12)+1e-280, np.inf)
        a = np.nextafter(a/divisor, np.inf)
        return np.nextafter(a.sum(1)*(1+1e-12)+1e-280, np.inf)

    yes = np.nextafter(squared(y, 0)-cost, np.inf)
    c = c + Ball(np.maximum(yes, squared(v, 1))).total()
    largest = 0.
    errors = []
    for j in range(count):
        cols = slice(j*width, (j+1)*width)
        D, E, lam = [Ball(col[:, None]) for col in multipliers[:, j].T]
        B = Ball(b.x[:, cols], b.r[:, cols])
        G = Ball(d.x[:, cols], d.r[:, cols])
        Y, V = Ball(y[:, cols]), Ball(v[:, cols])
        P = q + lam*h + (lam*h).T - np.diag(D.x[:, 0]) - h.T @ (E*h)
        g = G + lam*B - Y - h.T @ (V+E*B)
        L = Ball(np.linalg.cholesky(P.x))
        T = Ball(np.linalg.solve(L.x, g.x))
        c = c + ((E*B+2*V)*B).total() + (T*T).total()
        err = (P-L@L.T).mag()
        largest = max(largest, float(err.sum(1).max()))
        errors.append((g-L@T).mag())
    delta = np.hstack(errors)
    value = (c + 450*Ball(largest)*(1+1e-12)
             + 44*float(np.sqrt((delta*delta).sum()+1e-280))*(1+1e-11)).upper()
    require(np.isfinite(value))
    return value


def verify_overlay(stream, raw, cost, replacement, limit=65535, *, observe=None):
    """Verify a full old-format tree with optional replacement leaf arrays.

    replacement(index) returns None or (count, cert). Leaves are numbered
    from zero, selected child first. Old bytes are always consumed.
    """
    h, b, q, d = raw
    n = len(h)-1
    require(0 <= n <= 64 and h.shape == q.shape == (n+1, n+1))
    require(b.shape == d.shape and b.shape[0] == n+1 and 1 <= b.shape[1] <= 32)
    require(all(a.dtype == np.float64 and np.isfinite(a).all() for a in raw))
    require(np.array_equal(h, h.T) and np.array_equal(q, q.T))
    require(type(cost) is float and cost >= 0 and np.isfinite(cost))
    require(type(limit) is int and limit > 0)
    nodes = leaves = 0

    def read(size):
        data = stream.read(size)
        require(len(data) == size)
        return data

    def walk(inc, free):
        nonlocal nodes, leaves
        nodes += 1
        require(nodes <= limit)
        tag = read(1)
        if tag == b"B":
            i = read(1)[0]
            require(i in free)
            rem = [j for j in free if j != i]
            return max(walk(inc+[i], rem), walk(inc, rem))
        require(tag == b"L")
        columns = 3+2*b.shape[1]
        data = read(8*columns*len(free))
        row = replacement(leaves)
        leaves += 1
        if row is None:
            cert = np.frombuffer(data, "<f8").reshape(len(free), columns)
            value = upper(raw, inc, free, cost, cert)
        else:
            value = grouped_upper(raw, inc, free, cost, *row)
        if observe is not None:
            observe(leaves-1, value)
        return value

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result = walk([n], list(range(n)))
        require(not stream.read(1))
        return result, nodes
