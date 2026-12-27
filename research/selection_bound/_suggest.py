"""Proposal heuristics only. No objective data or score oracle.

For fixed row gates z, use the saddle surrogate with terms
  -2 l_i <X_i,G_i> - D_i(1-z_i)/z_i ||X_i||²
  - E_i z_i/(1-z_i) ||G_i||² - cost z_i.
A log-det barrier is used on the quadratic P and log barriers on
D, E, z and 1-z. Eliminate X via shared normal equations. Scores
and convergence are never trusted by the checker.
"""
import numpy as np


def child(red, j, take, cost):
    """Eliminate one more coefficient row by a rank-one substitution."""
    c,h,b,q,d = red
    keep = np.arange(len(h)) != j
    ix = np.ix_(keep, keep)
    if not take:
        return c,h[ix],b[keep],q[ix],d[keep]
    r = b[j]/h[j,j]
    t = -h[keep,j]/h[j,j]
    a = q[keep,j]
    return (c + (2*d[j]-q[j,j]*r) @ r - cost,
            h[ix]+np.outer(h[keep,j],t), b[keep]-np.outer(h[keep,j],r),
            q[ix]+np.outer(t,a)+np.outer(a+q[j,j]*t,t),
            d[keep]-np.outer(a,r)+np.outer(t,d[j]-q[j,j]*r))


def solve(c, H, b, Q, d, target, parent, cost):
    """Primal-dual proposal only. The independent checker decides validity."""
    n = len(b)
    null = H.diagonal() == 2
    s = np.diag(H) ** (-0.5)
    H = H * s[:, None] * s
    Q = Q * s[:, None] * s
    b = b * s[:, None]
    d = d * s[:, None]
    j = np.arange(n)

    def init():
        l = np.full(n, 0.1)
        A = Q + 0.2 * H
        D = np.full(n, np.linalg.eigvalsh(A)[0] * 0.35)
        E = np.full(n, 0.05 / np.linalg.eigvalsh(H)[-1])
        z = np.full(n, 0.5)
        return np.r_[D, E, l, z]

    def main(x, mu):
        D, E, l, z = x.reshape(4, n)
        u = 1 - z
        L = l[:, None] * H
        A = Q + L + L.T
        P = A - np.diag(D) - H @ (E[:, None] * H)
        R = np.linalg.inv(P)
        aa = u / z
        bb = z / u
        T = A + np.diag(D * aa) + H @ ((E * bb)[:, None] * H)
        V = np.linalg.inv(T)

        W = V @ (d + l[:, None]*b + H @ ((E * bb)[:, None] * b))
        G = H @ W - b
        ww = (W * W).sum(1)
        gg = (G * G).sum(1)
        wg = (W * G).sum(1)
        # Recover dual vectors and the unconstrained quadratic supremum.
        y = D[:, None] * W / z[:, None]
        v = E[:, None] * G / u[:, None]
        ub = c + ((2 * d - Q @ W) * W).sum() - 2 * l @ wg + D @ ww + E @ gg - 2 * ((y * W).sum() + (v * G).sum()) + np.maximum((y * y).sum(1) / D - cost, (v * v).sum(1) / E).sum()
        cert = np.column_stack((D / s ** 2, E * s ** 2, l, y / s[:, None], v * s[:, None]))
        if ub < target:
            return x, ub, cert, None
        M = H @ R
        N = M @ H
        # Barrier gradient for D, E, lambda (min), z (max).
        gradX = np.r_[-aa * ww + mu * (R.diagonal() - 1 / D), -bb * gg + mu * (N.diagonal() - 1 / E), -2 * wg - 2 * mu * M.diagonal(), D * ww / z ** 2 - E * gg / u ** 2 - cost + mu * (1 / z - 1 / u)]
        X = D * ww / z ** 3 + E * gg / u ** 3 + mu * 0.5 * (1 / z ** 2 + 1 / u ** 2)
        hess = np.zeros((4 * n, 4 * n))
        hess[:3 * n, :3 * n] = mu * np.block([[R * R, M.T ** 2, -2 * R * M.T], [M ** 2, N * N, -2 * N * M], [-2 * R * M, -2 * N * M.T, 2 * (R * N + M * M.T)]])
        hess.flat[::4 * n + 1] += np.r_[mu / D ** 2, mu / E ** 2, np.zeros(n), -2 * X]
        hess[j, j + 3 * n] = hess[j + 3 * n, j] = ww / z ** 2
        hess[j + n, j + 3 * n] = hess[j + 3 * n, j + n] = -gg / u ** 2
        U = 2 * np.vstack([-aa[:, None] * W, 0 * W, -G, (D / z ** 2)[:, None] * W])
        B = 2 * np.vstack([0 * G, -bb[:, None] * G, -W, -(E / u ** 2)[:, None] * G])
        # Eliminate weight increments using the common inverse V.
        HV = H @ V
        Ruv = np.tile(HV, (4, 4)) * (B @ U.T)
        hess += 0.5 * (np.tile(V, (4, 4)) * (U @ U.T) + np.tile(HV @ H, (4, 4)) * (B @ B.T) + Ruv + Ruv.T)
        dx = np.linalg.solve(hess, -gradX)
        m = HV.diagonal()
        av = V.diagonal()
        bv = (HV @ H).diagonal()
        det = av * bv - m * m
        # Heuristic conditional losses with other fractional gates fixed.
        off = ww / av - bb * E * (gg - 2 * m / av * wg + (m / av) ** 2 * ww) / (1 - bb * E * det / av) - cost * z
        on = gg / bv - aa * D * (ww - 2 * m / bv * wg + (m / bv) ** 2 * gg) / (1 - aa * D * det / bv) + cost * u
        priority = np.maximum(0.001, on) * np.maximum(0.001, off)
        dD, dE, dl, dz = dx.reshape(4, n)
        step = min(1, 0.96 / max(1e-09, max(-dD / D), max(-dE / E), max(-dz / z), max(dz / u)))
        dp = dl[:, None] * H + H * dl - np.diag(dD) - H @ (dE[:, None] * H)
        for _ in range(100):
            try:
                np.linalg.cholesky(P + 1.01 * step * dp)
                break
            except np.linalg.LinAlgError:
                step *= 0.65
        else:
            raise ValueError('no feasible step')

        return x + step*dx, ub, cert, priority

    if parent is None:
        x = init()
        schedule = [(.3,5), (.05,5), (.008,5), (.001,6)]
    else:
        old, keep = parent
        D,E,l,z = old[:,keep]
        # A zero training column has H_ii = 2. Prevent barrier drift.
        D[null],E[null],l[null],z[null] = 1.,.1,2.,.005
        x = np.concatenate((D*s**2,E/s**2,l,z))
        schedule = [(.008,5), (.001,5)]
    best = np.inf
    for mu, steps in schedule:
        for _ in range(steps):
            new, ub, cert, priority = main(x, mu)
            if ub < best:
                best = ub
                output = best, cert, priority
            if best < target:
                return (*output,None)
            x = new
        if mu == .008:
            warm = np.stack((x[:n]/s**2,x[n:2*n]*s**2,x[2*n:3*n],x[-n:]))
    return (*output,warm)
