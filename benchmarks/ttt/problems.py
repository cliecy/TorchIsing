"""Fixed, solver-independent inputs and reference objectives."""


import numpy as np


def instance(seed, b, n, k):
    rng = np.random.default_rng([seed, b, n, k])
    v = rng.normal(size=(b, n, k)) / (n*k)**0.25
    w = rng.normal(size=(b, n)) * 0.35
    offset = rng.uniform(-2, 2, size=b)
    return v, w, offset


def value(data, x):
    """Original FP64 coefficients. Sum each pair once via prefix sums."""
    v, w, offset = data
    x = np.asarray(x, dtype=np.float64)
    if x.shape != w.shape or not np.all((x == 0) | (x == 1)):
        raise ValueError("expected one binary row per model")
    z = v*x[..., None]
    return offset + (x*w).sum(1) + np.einsum("bnk,bnk->b", z[:,1:], z[:,:-1].cumsum(1))


def reference(data, maximize):
    """Three cyclic best-response sweeps from zeros. No solver sees this state."""
    v, w, _ = data
    x = np.zeros_like(w)
    z = np.zeros_like(v[:,0])
    for _ in range(3):
        for i in range(w.shape[1]):
            a = v[:,i]
            z -= x[:, i, None]*a
            x[:, i] = ((z*a).sum(1)+w[:,i])*(1 if maximize else -1) > 0
            z += x[:, i, None]*a
    return value(data,x)


def film(seed, n):
    """Normal incidence power reflectance of an ideal lossless dielectric stack."""
    rng = np.random.default_rng(seed)
    thickness_nm = rng.uniform(45, 125, n)
    grid = np.linspace(450, 850, 81)
    def score(x, audit=False):
        indices = np.r_[1., np.where(x, 2.3, 1.45), 1.52]
        wavelength = (grid[1:]+grid[:-1])/2 if audit else grid
        r = 0.
        for j in range(n, -1, -1):
            a, b = indices[j:j+2]
            interface = (a-b)/(a+b)
            if j < n:
                r = r*np.exp(4j*np.pi*b*thickness_nm[j]/wavelength)
            r = (interface+r)/(1+interface*r)
        return float(np.mean(np.abs(r)**2))
    return score


def digits(seed, n):
    """Feature selection on scikit-learn's packaged handwritten digits."""
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    assert n == x.shape[1]
    order = np.random.default_rng(seed).permutation(len(x))
    x, y = x[order]/16., np.eye(10)[y[order]]
    x = np.column_stack([x, np.ones(len(x))])
    train = x[:900]
    gram = train.T @ train + 2*np.eye(n+1)
    rhs = train.T @ y[:900]
    def score(bits, audit=False):
        idx = np.flatnonzero(np.r_[bits,1])
        beta = np.linalg.solve(gram[np.ix_(idx,idx)],rhs[idx])
        test = slice(1350,None) if audit else slice(900,1350)
        error = x[test][:,idx]@beta-y[test]
        return float(1.-(error**2).sum(1).mean()-0.24*np.mean(bits))
    return score
