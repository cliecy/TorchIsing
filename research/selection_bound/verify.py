"""Independent, bounded-memory checker for row-selection upper bounds.

Requires finite IEEE binary64 (gradual underflow, no fast math).
The normal equations and validation moments must be exact binary64
data. The caller establishes H >= 2I and ||W||_F**2 <= 450.
No search module imports. See README.md for the derivation.
"""
import numpy as np


def require(test):
    if not test:
        raise ValueError("invalid certificate or unsupported input")


def dot(a, b):
    # Explicit sum of products. Avoid vendor GEMM precision choices.
    require(a.shape[1] <= 128)
    return np.einsum("ik,kj->ij", a, b, optimize=False)


def box(x):
    return x if isinstance(x, Ball) else Ball(x)


class Ball:
    """Entrywise enclosures, with radii computed using nonnegative sums."""

    __array_priority__ = 1000

    def __init__(self, x, radius=0):
        self.x = np.asarray(x, dtype=np.float64)
        self.r = np.broadcast_to(np.asarray(radius, dtype=np.float64), self.x.shape)

    @staticmethod
    def rounded(x, r):
        return Ball(x, (r + 1e-280) * (1 + 1e-12))

    def __add__(self, other):
        b = box(other)
        x = self.x + b.x
        return Ball.rounded(x, self.r + b.r + abs(x) * 2**-51)

    __radd__ = __add__

    def __neg__(self):
        return Ball(-self.x, self.r)

    def __sub__(self, other):
        return self + (-box(other))

    def __mul__(self, other):
        b = box(other)
        x = self.x * b.x
        return Ball.rounded(x, self.r * (abs(b.x) + b.r)
                            + abs(self.x) * b.r + abs(x) * 2**-51)

    __rmul__ = __mul__

    def __matmul__(self, other):
        b = box(other)
        x = dot(self.x, b.x)
        r = dot(self.r, abs(b.x) + b.r) + dot(abs(self.x), b.r)
        return Ball.rounded(x, r + 2**-44 * dot(abs(self.x), abs(b.x)))

    @property
    def T(self):
        return Ball(self.x.T, self.r.T)

    def mag(self):
        return np.nextafter(abs(self.x) + self.r, np.inf)

    def total(self):
        # At most 8192 terms.
        require(self.x.size <= 8192)
        return Ball.rounded(self.x.sum(), (self.r + 2e-12 * abs(self.x)).sum())

    def upper(self):
        return float(np.nextafter(self.x + self.r, np.inf))


def solve_box(h, b):
    """Enclose H^-1 B using the residual and a Neumann bound."""
    r = np.linalg.inv(h)
    x = r @ b
    err = (Ball(np.eye(len(h))) - Ball(r) @ h).mag()
    require(err.sum(axis=1).max() < 0.25)
    correction = Ball(r) @ (Ball(b) - Ball(h) @ x)
    # ||err||_inf < 1/2, hence ||(RH)^-1||_inf < 2.
    return Ball(x, 2 * correction.mag().max(axis=0))


def reduced(raw, inc, free, cost):
    h, b, q, d = raw
    ids = inc + free
    m, n = len(inc), len(free)
    reduced_h = h[np.ix_(ids, ids)]
    rhs = np.hstack((b[inc], -reduced_h[:m, m:]))
    mapping = solve_box(reduced_h[:m, :m], rhs)
    block = np.vstack((mapping.x, np.hstack((np.zeros((n, b.shape[1])), np.eye(n)))))
    radius = np.vstack((mapping.r, np.zeros_like(block[m:])))
    r = Ball(block[:, :b.shape[1]], radius[:, :b.shape[1]])
    t = Ball(block[:, b.shape[1]:], radius[:, b.shape[1]:])
    validation = Ball(q[np.ix_(ids, ids)])
    d0 = Ball(d[ids])
    c = ((2*d0 - validation @ r)*r).total() - Ball(cost)*(m-1)
    h0 = Ball(reduced_h[m:])
    return c, h0 @ t, Ball(b[free]) - h0 @ r, t.T @ validation @ t, t.T @ (d0-validation @ r)


def upper(raw, inc, free, cost, cert):
    """Upper bound on validation gain minus cost (unnormalized)."""
    c, h, b, q, d = reduced(raw, inc, free, cost)
    if not free:
        return c.upper()
    k = b.x.shape[1]
    require(cert.shape == (len(free), 3+2*k) and np.isfinite(cert).all())
    D, E, lam = [Ball(col[:, None]) for col in cert[:, :3].T]
    require(np.all(cert[:, :2] > 0))
    y, v = Ball(cert[:, 3:3+k]), Ball(cert[:, 3+k:])
    # Either G=0 or X=0. Use separate row constants for the two cases.
    yes = np.nextafter((y.x*y.x).sum(1)*(1+1e-12)+1e-280, np.inf)
    no = np.nextafter((v.x*v.x).sum(1)*(1+1e-12)+1e-280, np.inf)
    a = np.nextafter(yes / cert[:, 0], np.inf)
    z = np.nextafter(no / cert[:, 1], np.inf)
    row = np.maximum(np.nextafter(a-cost, np.inf), z)
    p = q + lam*h + (lam*h).T - np.diag(D.x[:, 0]) - h.T @ (E*h)
    g = d + lam*b - y - h.T @ (v+E*b)
    c = c + ((E*b+2*v)*b).total() + Ball(row).total()
    # Complete a square. L and T are only suggestions, checked by residuals.
    L = np.linalg.cholesky(p.x)
    T = Ball(np.linalg.solve(L, g.x))
    c = c + (T*T).total()
    err = (p - Ball(L) @ L.T).mag()
    delta = (g - Ball(L) @ T).mag()
    value = (c + 450*Ball(err.sum(1)).mag().max()*(1+1e-12)
             + 44*float(np.sqrt((delta*delta).sum()+1e-280))*(1+1e-11)).upper()
    require(np.isfinite(value))
    return value


def verify(stream, raw, cost=1.6875, limit=4095):
    """Verify a preorder binary partition. Intercept is last, always selected."""
    h, b, q, d = raw
    n = len(h)-1
    require(0 <= n <= 64 and h.shape == q.shape == (n+1, n+1))
    require(b.shape == d.shape and b.shape[0] == n+1 and 1 <= b.shape[1] <= 32)
    require(all(a.dtype == np.float64 and np.isfinite(a).all() for a in raw))
    require(np.array_equal(h,h.T) and np.array_equal(q,q.T))
    require(type(cost) is float and cost >= 0 and np.isfinite(cost))
    nodes = 0

    def walk(inc, free):
        nonlocal nodes
        nodes += 1
        require(nodes <= limit)
        tag = stream.read(1)
        if tag == b'B':
            i = int.from_bytes(stream.read(1), 'little')
            require(i in free)
            rem = [j for j in free if j != i]
            return max(walk(inc+[i], rem), walk(inc, rem))
        require(tag == b'L')
        columns = 3+2*b.shape[1]
        length = len(free)*columns*8
        buf = stream.read(length)
        require(len(buf) == length)
        cert = np.frombuffer(buf, dtype='<f8').reshape(len(free), columns)
        return upper(raw, inc, free, cost, cert)

    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        result = walk([n], list(range(n)))
        require(not stream.read(1))
        return result, nodes
