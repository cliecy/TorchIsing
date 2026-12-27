"""Offline upper certificates for ridge feature selection."""
import numpy as np

from .verify import verify, require


def moments(train, targets, validation, labels, classes):
    """Exact binary64 sufficient statistics for the supported integer data.

    Input pixels are integers in [0,16]. The last column (intercept)
    is appended here. Labels are integer indices in range(classes).
    """
    require(type(classes) is int and 1 <= classes <= 32)

    def design(a, y, max_rows):
        a, y = np.asarray(a), np.asarray(y)
        require(a.ndim == 2 and a.shape[1] <= 64 and 0 < len(a) <= max_rows)
        require(y.shape == (len(a),))
        for data, bound in [(a, 17), (y, classes)]:
            require(data.dtype.kind in 'iu' and np.all((0 <= data) & (data < bound)))
        return np.column_stack((a.astype(float)/16, np.ones(len(a)))), np.eye(classes)[y]

    x, y = design(train, targets, 900)
    z, t = design(validation, labels, 450)
    require(x.shape[1] == z.shape[1])
    return x.T @ x + 2*np.eye(x.shape[1]), x.T @ y, z.T @ z, z.T @ t


def score_upper(stream, train, targets, validation, labels, classes, cost=1.6875,
                limit=4095):
    """Check all supports. Cost is in unnormalized SSE units per feature."""
    raw = moments(train, targets, validation, labels, classes)
    gain, nodes = verify(stream, raw, cost, limit)
    return float(np.nextafter(gain / len(labels), np.inf)), nodes
