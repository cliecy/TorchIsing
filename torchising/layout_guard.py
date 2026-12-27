"""Opt-in black-box maximization over modest square grids with a source prior."""

from dataclasses import dataclass
from math import isqrt

import numpy as np

from .fmqa_ridge import LocalRidge
from .layout_search import LayoutPrior, _features, _grid, fit_layout, train_layout


@dataclass(frozen=True)
class GuardedPrior:
    """Frozen coefficients from independently scored masks."""

    base: LayoutPrior
    shape: tuple[float, ...]


def fit_guarded_layout(designs, responses):
    """Use identical site order and comparable scores across all source tasks.

    Provide binary rows and one finite scalar reward per row, or one reward
    column per source. Higher rewards are preferred.
    """
    base = fit_layout(designs, responses)
    d2 = _grid(len(base.template))
    x = np.asarray(designs)
    y = np.asarray(responses, dtype=float).reshape(len(x), -1).mean(1)
    phi = np.vstack([_geometry(x[k : k + 256], d2) for k in range(0, len(x), 256)])
    shape = np.linalg.solve(phi.T @ phi + 0.002 * np.eye(phi.shape[1]), phi.T @ y)
    if not np.isfinite(shape).all():
        raise ValueError("nonfinite coefficients")
    return GuardedPrior(base, tuple(map(float, shape)))


def _fallback(data, buy, rounds):
    # Prefer first probes on untried sites. Combine favorable finite differences.
    n = len(next(iter(data)))
    visited = np.zeros(n, bool)
    ridge = LocalRidge(np.array(list(data)), np.array(list(data.values())))
    carry = None
    eye = np.eye(n, dtype=int)
    for j in range(rounds):
        parent = max(data, key=data.get)
        best = np.array(parent)
        order = ridge.order(best, 0)
        order = order[np.argsort(visited[order], kind="stable")]
        available = []
        for i in order:
            if tuple((best ^ eye[i]).tolist()) not in data:
                available.append(i)
                if len(available) == 8:
                    break
        choices = []
        if carry is not None and tuple(carry) not in data:
            choices.append(carry)
        if not j and len(available) > 1:
            merged = best.copy()
            merged[available] ^= 1
            if tuple(merged) not in data:
                choices.append(merged)
        count = 4 - len(choices)
        choices.extend(best ^ eye[available])
        batch = buy(choices)
        d = batch - best
        diff = np.array([data[tuple(k)] - data[parent] for k in batch])
        effect = np.linalg.lstsq(d, diff, rcond=None)[0]
        good = (1 - 2 * best) * effect > 1e-10
        carry = best ^ good if good.sum() > 1 else None
        visited[available[:count]] = True
        ridge.update(d, diff)


def optimize_guarded_layout(
    objective, prior, *, seed=0, initial=24, rounds=10, geometry=None
):
    """Pay initial + 4*rounds unique calls. Reject unreliable transfer once.

    The initial scalar responses determine whether to use the supplied
    prior or revert to history-only local ridge. Assumes row-major ordering
    on a square lattice. This test cannot guarantee detection of a mismatch.

    For repeated solves with side 2 through 4, build a GuardedGeometry(side)
    once and pass geometry= to reuse fixed features. A single solve normally
    costs less without preparation. Neither mode reuses objective results.
    """
    n = len(prior.base.template)
    if geometry is not None and (
        not isinstance(geometry, GuardedGeometry) or geometry.side**2 != n
    ):
        raise ValueError("geometry does not match the prior")
    d2 = _grid(n)
    if (
        type(initial) is not int
        or initial < 6
        or type(rounds) is not int
        or rounds < 1
        or initial + rounds * 4 > 2**n
    ):
        raise ValueError("invalid budget")
    template = np.asarray(prior.base.template)
    shape = np.asarray(prior.shape, dtype=float)
    coef = np.asarray(prior.base.coefficients, dtype=float)
    if (
        template.shape != (n,)
        or not np.isin(template, [0, 1]).all()
        or shape.shape != (61,)
        or coef.shape != (21,)
        or not np.isfinite(shape).all()
        or not np.isfinite(coef).all()
    ):
        raise ValueError("invalid prior")
    data = {}
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])

    def buy(choices, size=4):
        batch = {}
        for z in choices:
            key = tuple(z.tolist())
            if key not in data:
                batch[key] = None
            if len(batch) == size:
                break
        while len(batch) < size:
            key = tuple(rng.integers(2, size=n).tolist())
            if key not in data:
                batch[key] = None
        for key in batch:
            value = float(objective(np.array(key)))
            if not np.isfinite(value):
                raise ValueError("expected finite reward")
            data[key] = value
        return np.array(list(batch))

    x = buy([], initial)
    score = _agreement(x, np.array(list(data.values())), _features(x, d2) @ coef)
    if score < 0.55:
        _fallback(data, buy, rounds)
    else:
        side = isqrt(n)
        grid = template.astype(int).reshape(side, side)
        pool = [np.rot90(g, k).ravel() for k in range(4) for g in (grid, grid.T)]
        if geometry is None and rounds > 2:
            geometry = _Geometry(d2)
        for j in range(rounds):
            if j < 2:
                buy(pool)
            else:
                buy(
                    _batch(
                        np.array(list(data)),
                        np.array(list(data.values())),
                        d2,
                        shape,
                        geometry,
                    )
                )
    best = max(data, key=data.get)
    return {
        "best": list(map(int, best)),
        "value": data[best],
        "calls": len(data),
        "agreement": score,
        "transfer": score >= 0.55,
    }


def _batch(x, y, d2, coef, geometry):
    k = y.argmax()
    best = x[k]
    eye = np.eye(len(best), dtype=int)
    w = geometry._weight

    def embedding(rows):
        return rows / (0.2 + rows @ w)

    # Estimate residual utility per site after discounting crowding.
    r = y - geometry._features(x) @ coef
    z = embedding(x)
    z = z - z[k]
    a = z - z.mean(0)
    b = r - r.mean()
    cov = np.linalg.inv(a.T @ a + 0.12 * np.eye(a.shape[1]))
    slope = cov @ a.T @ b
    root = np.linalg.cholesky(cov)

    center = embedding(best[None])

    def predict(q):
        d = embedding(q) - center
        return geometry._features(q) @ coef + d @ slope, d @ root

    i, j = np.where((d2 <= 6) & (best[:, None] > best))
    opts = np.vstack([best ^ eye, best ^ eye[i] ^ eye[j]])
    m, e = predict(opts)
    noise = np.std(b)
    u = np.linalg.norm(e, axis=1) * noise
    opts, valid = _combine(opts, best, x, m, m + 0.12 * u)
    m, e = predict(opts)
    # Condition on the planned directions only. The mean stays fixed
    # until all four real measurements have arrived.
    chosen = []
    var = (e * e).sum(1)
    updates = []
    for j in range(min(4, int(valid.sum()))):
        score = m + (0.01 + j * 0.065) * noise * np.sqrt(np.maximum(0, var))
        score[~valid] = -np.inf
        i = score.argmax()
        chosen.append(opts[i])
        valid[i] = False
        col = e @ e[i]
        for u in updates:
            col -= u * u[i]
        u = col / np.sqrt(0.2 + max(0, var[i]))
        var -= u * u
        updates.append(u)
    return chosen


def _combine(opts, best, history, mean, optimistic):
    # Big endian preserves the original lexicographic order, including ties.
    packed = np.packbits(opts, axis=1)
    width = packed.shape[1]
    parent = int.from_bytes(np.packbits(best), "big")
    extra = set()
    for merit in (mean, optimistic):
        edits = [
            int.from_bytes(v, "big") ^ parent for v in packed[np.argsort(-merit)[:16]]
        ]
        for mask in edits[:8]:
            for edit in edits:
                if not mask & edit:
                    mask |= edit
                    extra.add((parent ^ mask).to_bytes(width, "big"))
                    if mask.bit_count() >= 7:
                        break
    codes = np.unique(
        np.frombuffer(packed.tobytes() + b"".join(extra), dtype=f"V{width}")
    )
    seen = np.packbits(history, axis=1).view(codes.dtype)
    valid = ~np.isin(codes, seen, assume_unique=True)
    rows = np.unpackbits(
        codes.view(np.uint8).reshape(-1, width), axis=1, count=len(best)
    )
    return rows.astype(int), valid


class _Geometry:
    """Fixed spatial weights, shared by all calls within a solve."""

    def __init__(self, d2):
        n = len(d2)
        self._d2 = d2
        self.stream = n * n * 13 * 8 > 512 * 1024
        if self.stream:
            # Avoid materializing thirteen spatial kernels on large grids.
            self._weight = np.exp(-d2 / 2)
            return
        side = isqrt(n)
        xy = np.indices((side, side)).reshape(2, -1)
        i, j = xy[:, :, None] - xy[:, None, :]
        self._weights = np.array(
            [np.exp(-0.5 * d2 / width**2) for width in (0.6, 1.0, 1.8)]
        )
        self._weight = self._weights[1]
        self.sums = self._weights.sum(2)
        kernels = []
        for scale in (0.86, 1.42):
            w = np.exp(-0.5 * d2 / scale**2)
            kernels.append([w, w * i, w * j, w * (i * i - j * j), w * i * j])
        self.kernels = np.array(kernels)
        self.edge = self.kernels[:, 0].sum(2)[:, None, :]

    def _features(self, rows, *, tail=False):
        if self.stream:
            return _geometry(rows, self._d2)
        x = rows.astype(float, copy=False)

        def project(w):
            if not tail:
                return x @ w
            # Many BLAS kernels accumulate the odd final row differently.
            # Compute each mask in that position without a Python row loop.
            triples = np.repeat(x[:, None, :], 3, axis=1)
            return (triples @ w[..., None, :, :])[..., 2, :]

        phi = np.empty((len(x), 61))
        n = x.sum(1)
        phi[:, 0] = 1
        phi[:, 1] = n
        phi[:, 2] = n * n / (x.shape[1] / 2)
        crowd = project(self._weights)
        other = crowd - x
        for j, v in enumerate(
            (
                np.exp(-crowd),
                np.log1p(crowd),
                x * other,
                x / (1 + other),
                x * self.sums[:, None, :],
                x * np.exp(-other),
            )
        ):
            phi[:, 3 + j : 21 : 6] = v.sum(2).T
        z, u, v, p, q = project(self.kernels).transpose(1, 0, 2, 3)
        moment = u**2 + v**2
        twist = p**2 + 4 * q**2
        offset = 21
        modifiers = (self.edge, 1 / self.edge, moment, twist, self.edge * z)
        for val in (np.exp(-z), 1 / (1 + z)):
            for a in (val, val * x):
                for b in modifiers:
                    phi[:, offset::20] = (a * b).sum(2).T
                    offset += 1
        return phi


@dataclass(frozen=True, eq=False, init=False)
class GuardedGeometry:
    """Optional target-independent table for repeated searches on small grids.

    Pass as geometry= to optimize_guarded_layout. Uses 976 * 2**(side**2)
    bytes for feature rows (61 MiB at side 4), plus build scratch. Does not
    retain a prior, query or reward. Account for construction separately
    from source training and target calls, including it in cold runs. Use the unprepared path if the local
    BLAS rounds differently for different batch sizes and ties matter.

    Example for a prior trained on sixteen sites::

        geometry = GuardedGeometry(4)
        first = optimize_guarded_layout(fn1, prior, geometry=geometry)
        second = optimize_guarded_layout(fn2, prior, geometry=geometry)

    """

    def __init__(self, side):
        if type(side) is not int or not 2 <= side <= 4:
            raise ValueError("geometry tables support sides 2 through 4")
        object.__setattr__(self, "side", side)
        n = side**2
        geo = _Geometry(_grid(n))
        object.__setattr__(self, "_weight", geo._weight.copy())
        self._weight.flags.writeable = False
        object.__setattr__(self, "_bits", 1 << np.arange(n))
        object.__setattr__(self, "_table", np.empty((2, 1 << n, 61)))
        for start in range(0, 1 << n, 1024):
            stop = min(start + 1024, 1 << n)
            masks = (np.arange(start, stop)[:, None] & self._bits) != 0
            self._table[0, start:stop] = geo._features(masks)
            self._table[1, start:stop] = geo._features(masks, tail=True)
        self._table.flags.writeable = False
        self._bits.flags.writeable = False

    def _features(self, rows):
        keys = rows @ self._bits
        result = self._table[0, keys]
        if len(rows) % 2:
            result[-1] = self._table[1, keys[-1]]
        return result


# Compact search and fitting stream the scales to bound temporary storage.
def _geometry(x, d2):
    # Symmetry-invariant local context. Include boundary and directional imbalance.
    x = x.astype(float)
    phi = [_features(x, d2)]
    side = isqrt(x.shape[1])
    xy = np.indices((side, side)).reshape(2, -1)
    i, j = xy[:, :, None] - xy[:, None, :]
    for scale in (0.86, 1.42):
        w = np.exp(-0.5 * d2 / scale**2)
        z = x @ w
        edge = w.sum(1)
        moment = (x @ (w * i)) ** 2 + (x @ (w * j)) ** 2
        twist = (x @ (w * (i * i - j * j))) ** 2 + 4 * (x @ (w * i * j)) ** 2
        for v in (np.exp(-z), 1 / (1 + z)):
            for a in (v, v * x):
                phi.extend(
                    [
                        (a * b).sum(1, keepdims=True)
                        for b in (edge, 1 / edge, moment, twist, edge * z)
                    ]
                )
    return np.hstack(phi)


def _agreement(x, y, p):
    a = x.sum(1)
    design = np.column_stack([np.ones(len(a)), a, a * a])
    t = np.column_stack([p, y])
    t = t - design @ np.linalg.lstsq(design, t, rcond=None)[0]
    s = np.linalg.norm(t, axis=0)
    return float(t[:, 0] @ t[:, 1] / max(1.0e-16, s.prod()))


def train_guarded_layout(sources, side=8, *, random_masks=2048, seed=90714):
    """Collect independent source measurements once, with explicit accounting."""
    designs = []
    rewards = [[] for _ in sources]

    def record(source, index):
        def score(bits):
            if index == 0:
                designs.append(bits.copy())
            value = float(source(bits))
            rewards[index].append(value)
            return value

        return score

    callbacks = [record(f, i) for i, f in enumerate(sources)]
    _, calls = train_layout(callbacks, side, random_masks=random_masks, seed=seed)
    return fit_guarded_layout(designs, np.array(rewards).T), calls
