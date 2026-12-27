"""Offline proposal generator. Only score_upper can accept a proof."""
import argparse
import heapq
import io
from pathlib import Path

import numpy as np

from . import moments, score_upper
from ._suggest import child, solve
from .verify import require


def reduce_fixed(raw, inc, free, cost):
    """Substitute the forced normal equations, including the intercept."""
    h, b, q, d = raw
    inv = np.linalg.inv(h[np.ix_(inc, inc)])
    r = inv @ b[inc]
    t = -inv @ h[np.ix_(inc, free)]
    ii = np.ix_(inc, inc)
    ff = np.ix_(free, free)
    fi = np.ix_(free, inc)
    c = ((2*d[inc] - q[ii] @ r)*r).sum() - (len(inc)-1)*cost
    return (c, h[ff]+h[fi]@t, b[free]-h[fi]@r,
            q[ff]+t.T@q[ii]@t+q[fi]@t+t.T@q[fi].T,
            d[free]-q[fi]@r+t.T@(d[inc]-q[ii]@r))


def suggest(red, goal, parent, cost):
    for guess in ([parent, None] if parent is not None else [None]):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                result = solve(*red, goal, guess, cost)
            if all(np.all(np.isfinite(a)) for a in result if a is not None):
                return result
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            pass
    # Conservative proposal even if the interior steps fail.
    n, k = red[2].shape
    coeffs = np.zeros((n, 3+2*k))
    coeffs[:, :3] = [1., 2.**-17, 1.]
    return np.inf, coeffs, np.ones(n), None


def propose(train, targets, validation, labels, classes, *,
            cost=1.6875, limit=255, stop_below=None):
    """Return a byte stream covering all supports. Never return an answer mask.

    stop_below is a heuristic stopping goal on the normalized score. It
    is not a verified bound. Use a separate check and compare afterwards.
    """
    require(type(limit) is int and 1 <= limit <= 65535)
    require(type(cost) is float and np.isfinite(cost) and cost >= 0.)
    raw = moments(train, targets, validation, labels, classes)
    goal = -np.inf
    if stop_below is not None:
        require(np.isfinite(stop_below))
        goal = float(stop_below)*len(labels)
    n = len(raw[0])-1
    null = raw[0].diagonal() == 2
    queue, records = [], {}

    def visit(path, inc, free, red, parent):
        if not free:
            records[path] = b'L'
            return
        estimate, coeffs, priority, warm = suggest(red, goal, parent, cost)
        coeffs[null[free]] = 0.
        coeffs[null[free], :3] = [100., 25., 2000.]
        records[path] = b'L'+coeffs.astype('<f8').tobytes()
        if estimate >= goal:
            j = int(np.argmax(priority))
            heapq.heappush(queue, (-estimate, path, inc, free, j, warm))

    root = list(range(n))
    visit(1, [n], root, reduce_fixed(raw, [n], root, cost), None)
    while queue and len(records)+2 <= limit:
        _, path, inc, free, j, warm = heapq.heappop(queue)
        red = reduce_fixed(raw, inc, free, cost)
        i = free[j]
        rem = free[:j]+free[j+1:]
        parent = None if warm is None else (warm, np.arange(len(free)) != j)
        visit(2*path, inc+[i], rem, child(red, j, True, cost), parent)
        visit(2*path+1, inc, rem, child(red, j, False, cost), parent)
        records[path] = b'B'+bytes([i])

    out = io.BytesIO()

    def emit(path):
        record = records.pop(path)
        out.write(record)
        if record[0] == ord('B'):
            emit(2*path)
            emit(2*path+1)

    emit(1)
    return out.getvalue()


def demo():
    rng = np.random.default_rng(304)
    x = rng.integers(0, 17, size=(72, 4))
    y = (x[:, 0]+x[:, 1] > 16).astype(int)
    return x[:48], y[:48], x[48:], y[48:], 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='NPZ with integer arrays; default: synthetic demo')
    p.add_argument('--classes', type=int, default=2)
    p.add_argument('--cost', type=float, default=1.6875)
    p.add_argument('--limit', type=int, default=31)
    p.add_argument('--stop-below', type=float)
    p.add_argument('--save', type=Path)
    p.add_argument('--check', type=Path)
    args = p.parse_args()
    if args.input:
        with np.load(args.input, allow_pickle=False) as z:
            inputs = z['train'], z['targets'], z['validation'], z['labels'], args.classes
    else:
        inputs = demo()
    if args.check:
        with args.check.open('rb') as stream:
            bound, count = score_upper(stream, *inputs, cost=args.cost, limit=args.limit)
    else:
        tree = propose(*inputs, cost=args.cost, limit=args.limit, stop_below=args.stop_below)
        bound, count = score_upper(io.BytesIO(tree), *inputs, cost=args.cost, limit=args.limit)
        if args.save:
            with args.save.open('xb') as f:
                f.write(tree)
    print('checked nodes', count, 'upper score', repr(bound))


if __name__ == '__main__':
    main()
