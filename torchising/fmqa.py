"""Opt-in binary factorization-machine optimization and closed-loop design.

All solver callbacks take batched NumPy arrays V, w, offset plus maximize
and seed, and return Samples sorted best first for each instance.
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


@dataclass
class Samples:
    bits: np.ndarray
    energies: np.ndarray
    info: dict = field(default_factory=dict)


def evaluate(v, w, offset, x):
    """FM predictions for B models and R designs per model."""
    return (
        offset[:, None]
        + ((x @ v) ** 2).sum(-1) * 0.5
        + (x @ (w - 0.5 * (v * v).sum(-1))[..., None])[..., 0]
    )


def fit(x, y, rank, seed, epochs=48):
    """Independent batched FMs, standardized responses, full-batch Adam."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 3
        or y.shape != x.shape[:2]
        or not x.size
        or not np.isin(x, [0, 1]).all()
        or not np.isfinite(y).all()
        or min(rank, epochs) < 1
    ):
        raise ValueError(
            "need binary [batch,samples,n], finite [batch,samples] and positive rank, epochs"
        )
    b, m, n = x.shape
    mean = y.mean(1)
    scale = y.std(1).clip(min=1.0e-10)
    target = (y - mean[:, None]) / scale[:, None]
    rng = np.random.default_rng(seed)
    params = np.zeros((b, n + 1, rank + 1))
    v, w, bias = params[:, :n, 1:], params[:, :n, 0], params[:, n, 0]
    v[:] = rng.normal(size=v.shape) * 0.1 / np.sqrt(rank)
    grad = np.zeros_like(params)
    first = np.zeros_like(params)
    second = np.zeros_like(params)
    for step in range(1, epochs + 1):
        z = x @ v
        err = (evaluate(v, w, bias, x) - target) / m
        linear = x.transpose(0, 2, 1) @ err[..., None]
        grad[:, :n, 1:] = (
            x.transpose(0, 2, 1) @ (err[..., None] * z) - linear * v + 0.003 * v
        )
        grad[:, :n, 0] = linear[..., 0] + 0.003 * w
        grad[:, n, 0] = err.sum(1)
        first *= 0.9
        first += 0.1 * grad
        second *= 0.999
        second += 0.001 * grad**2
        params -= (
            (0.03 * np.sqrt(1 - 0.999**step) / (1 - 0.9**step))
            * first
            / (np.sqrt(second) + 1.0e-8)
        )
    return v * np.sqrt(scale[:, None, None]), w * scale[:, None], bias * scale + mean


def _similarity(a, b):
    """Cosine on linear and unique pair coefficients, invariant to factor rotations."""

    def inner(one, two):
        v, w = one
        u, h = two
        pairs = ((v.transpose(0, 2, 1) @ u) ** 2).sum((1, 2)) - (
            (v * v).sum(2) * (u * u).sum(2)
        ).sum(1)
        return (w * h).sum(1) + 0.5 * pairs

    return inner(a, b) / np.sqrt((inner(a, a) * inner(b, b)).clip(min=1.0e-60))


class Population:
    """Batched projected fixed-point and best-flip search. Use one object per stream.

    warm='keep' carries elites across fits. 'reset' also discards rows whose
    coefficient cosine drops below threshold. Row identities must be stable.
    """

    def __init__(self, replicas=32, steps=24, warm="off", threshold=0.4, device="cpu"):
        if min(replicas, steps) < 1 or warm not in ("off", "keep", "reset"):
            raise ValueError("invalid population settings")
        self.replicas, self.steps, self.warm = replicas, steps, warm
        self.threshold, self.device = threshold, device
        self.previous = None

    def __call__(self, v, w, offset, maximize, seed):
        import torch

        start = perf_counter()
        v, w, offset = (np.asarray(t, float) for t in (v, w, offset))
        if (
            v.ndim != 3
            or not v.size
            or w.shape != v.shape[:2]
            or offset.shape != (len(v),)
            or any(not np.isfinite(t).all() for t in (v, w, offset))
        ):
            raise ValueError("need finite V[B,N,K], w[B,N], offset[B]")
        b, n = w.shape
        r = self.replicas
        x = np.random.default_rng(seed).integers(2, size=(b, r, n), dtype=np.uint8)
        reuse = np.zeros(b, bool)
        if self.warm != "off" and self.previous is not None:
            old_v, old_w, elites, direction = self.previous
            if w.shape == old_w.shape and direction == maximize:
                reuse[:] = True
                if self.warm == "reset":
                    reuse = _similarity((old_v, old_w), (v, w)) >= self.threshold
                x[reuse, : r // 2] = elites[reuse]
        sign = 1 if maximize else -1

        def tensor(a):
            return torch.as_tensor(a, device=self.device, dtype=torch.float64)

        a, h, t = tensor(v), tensor(w)[:, None], tensor(x)
        # Projection must always use the *new* factors, even for reused bits.
        z = t @ a
        norm = a.square().sum(2)[:, None]
        if t.is_cuda:
            torch.cuda.synchronize(t.device)
        prep = perf_counter() - start
        # Convex tangent maximization is monotone for positive Gram interactions.
        if maximize:
            for _ in range(5):
                t = (z @ a.mT + h - 0.5 * norm > 0).double()
                z = t @ a
        rows = torch.arange(b, device=t.device)[:, None]
        for _ in range(self.steps):
            gain = sign * (1 - 2 * t) * (h + z @ a.mT - t * norm)
            delta, i = gain.max(-1)
            flip = (delta > 1.0e-12).double() * (
                1 - 2 * t.gather(2, i[..., None]).squeeze(2)
            )
            t.scatter_add_(2, i[..., None], flip[..., None])
            z += flip[..., None] * a[rows, i]
        x = t.cpu().numpy()
        e = evaluate(v, w, offset, x)
        order = np.argsort(-sign * e, axis=1, kind="stable")
        x = np.take_along_axis(x, order[..., None], axis=1)
        if self.warm != "off":
            self.previous = (
                v.copy(),
                w.copy(),
                x[:, : r // 2].astype(np.uint8),
                maximize,
            )
        return Samples(
            x,
            np.take_along_axis(e, order, axis=1),
            {"prep_s": prep, "reused": int(reuse.sum()) * (r // 2)},
        )


def _select(rng, pool, seen, count, diverse):
    """Deduplicate and optionally trade rank against nearest Hamming distance."""
    candidates = list(dict.fromkeys(tuple(map(int, row)) for row in pool))
    fresh = [key for key in candidates if key not in seen]
    stats = {
        "duplicates": len(pool) - len(candidates),
        "seen": len(candidates) - len(fresh),
        "repairs": max(0, count - len(fresh)),
    }
    chosen = []
    if diverse and fresh:
        a = np.asarray(fresh)
        ranks = np.linspace(1, 0, len(a))
        distances = np.ones(len(a))
        for _ in range(min(len(a), count)):
            i = int(np.argmax(ranks + 2 * distances))
            chosen.append(fresh[i])
            distances = np.minimum(distances, (a != a[i]).mean(1))
            ranks[i] = -np.inf
    else:
        chosen = fresh[:count]
    n = pool.shape[1]
    while len(chosen) < count:
        key = tuple(rng.integers(2, size=n).tolist())
        if key not in seen and key not in chosen:
            chosen.append(key)
    return chosen, stats


def _guided(x, y, model, seen, count):
    """Transfer single-bit measurements to nearby incumbents.

    A measured edge supplies a local finite difference. Discount it by the
    distance of its midpoint to the incumbent and average with the FM.
    Include one multi-bit trial to test whether favorable effects combine.
    """
    best = x[y.argmax()]
    n = len(best)
    v, w, _ = model
    direction = 1 - 2 * best
    predicted = direction * (w[0] + v[0] @ (best @ v[0]) - best * (v[0] ** 2).sum(1))
    # Distances via a small sample Gram matrix instead of [m,m,n].
    size = x.sum(1)
    d = size[:, None] + size[None, :] - 2 * (x @ x.T)
    i, j = np.nonzero(np.triu(d == 1, 1))
    axis = np.argmax(x[i] != x[j], 1)
    weight = 4 / (1 + np.minimum(d[i, y.argmax()], d[j, y.argmax()]))
    effect = (y[i] - y[j]) * (x[i, axis] - x[j, axis]) * direction[axis]
    corrected = (predicted + np.bincount(axis, weight * effect, minlength=n)) / (
        1 + np.bincount(axis, weight, minlength=n)
    )
    order = np.argsort(-corrected)
    singles = []
    trial = best.copy()
    for idx in order:
        trial[idx] = 1 - best[idx]
        if tuple(trial) not in seen:
            singles.append(int(idx))
        trial[idx] = best[idx]
        if len(singles) >= max(count, 4):
            break
    choices = [[i] for i in singles]
    if len(singles) > 1:
        choices.insert(
            1, singles[: min(4, max(2, int((corrected[singles] > 0).sum())))]
        )
    chosen = []
    for changes in choices:
        trial = best.copy()
        trial[changes] = 1 - best[changes]
        key = tuple(map(int, trial))
        if key not in seen:
            chosen.append(key)
    return chosen[:count]


def optimize(
    objective,
    n,
    solver=None,
    *,
    rank=8,
    initial=24,
    queries=4,
    rounds=10,
    epochs=48,
    seed=0,
    diverse=False,
    local=False,
    guided=False,
    hill=False,
    merge=False,
):
    """Maximize a scalar callable on binary arrays. None selects random sampling.

    The trace contains every evaluated design, response and cumulative time.
    local reserves half the batch for surrogate-screened changes to the
    true incumbent. guided uses measured one-bit effects for all but one
    proposal. hill with solver=None samples random unseen neighbors.
    merge with solver=None tests shuffled flips and combines successes.
    No objective values are used without charging a query.
    """
    start = perf_counter()
    if (
        min(n, initial, queries, rounds, rank, epochs) < 1
        or initial + queries * rounds > 2**n
    ):
        raise ValueError("positive budgets must fit the binary domain")
    init_rng, repair_rng = map(
        np.random.default_rng, np.random.SeedSequence(seed).spawn(2)
    )
    if (
        (guided and local)
        or (hill and merge)
        or ((hill or merge) and solver is not None)
        or ((guided or local) and solver is None)
    ):
        raise ValueError("incompatible proposal options")
    seen, trace, history = {}, [], []
    call_s = 0.0

    def observe(keys):
        nonlocal call_s
        for key in keys:
            a = perf_counter()
            y = float(objective(np.asarray(key)))
            call_s += perf_counter() - a
            if not np.isfinite(y):
                raise ValueError("nonfinite objective")
            seen[key] = y
            trace.append(("".join(map(str, key)), y, perf_counter() - start))

    observe(_select(init_rng, np.empty((0, n)), seen, initial, False)[0])
    remaining, combination = [], None
    for j in range(rounds):
        x, y = np.array(list(seen), float), np.array(list(seen.values()))
        info = {}
        if solver is None:
            pool = np.empty((0, n))
            if hill:
                pool = np.abs(x[y.argmax()] - np.eye(n)[repair_rng.permutation(n)])
            if merge:
                parent = x[y.argmax()].astype(int)
                proposals = (
                    []
                    if combination is None or tuple(combination) in seen
                    else [combination]
                )
                info["combined"] = bool(proposals)
                tried = set()
                while len(proposals) < queries and len(tried) < n:
                    if not remaining:
                        remaining = repair_rng.permutation(n).tolist()
                    i = remaining.pop()
                    if i in tried:
                        continue
                    tried.add(i)
                    child = parent.copy()
                    child[i] ^= 1
                    if tuple(child) not in seen:
                        proposals.append(child)
                pool = np.asarray(proposals).reshape(-1, n)
            keys, _ = _select(repair_rng, pool, seen, queries, False)
        else:
            a = perf_counter()
            model = fit(x[None], y[None], rank, seed + j, epochs)
            info["fit_s"] = perf_counter() - a
            info["train_rmse"] = float(
                np.mean((evaluate(*model, x[None])[0] - y) ** 2) ** 0.5
            )
            a = perf_counter()
            out = solver(*model, maximize=True, seed=seed + 1000 + j)
            info.update(out.info)
            info["solve_s"] = perf_counter() - a
            pool = out.bits[0]
            if pool.ndim != 2 or pool.shape[1] != n or not np.isin(pool, [0, 1]).all():
                raise ValueError("invalid solver pool")
            chosen = []
            if guided:
                chosen = _guided(x, y, model, seen, queries - 1)
            if local:
                neighbors = np.abs(x[y.argmax()] - np.eye(n))
                order = np.argsort(-evaluate(*model, neighbors[None])[0])
                chosen = [
                    tuple(map(int, row))
                    for row in neighbors[order]
                    if tuple(row) not in seen
                ][: queries // 2]
            extra, stats = _select(
                repair_rng,
                pool,
                seen.keys() | set(chosen),
                queries - len(chosen),
                diverse,
            )
            keys = chosen + extra
            info.update(
                stats, predicted=evaluate(*model, np.array(keys)[None])[0].tolist()
            )
        info["hamming"] = float(
            np.mean(np.min((np.array(keys)[:, None] != x).mean(2), axis=1))
        )
        observe(keys)
        if merge:
            gains = [
                np.asarray(key) != parent
                for key in keys
                if seen[key] > y.max()
                and np.count_nonzero(np.asarray(key) != parent) == 1
            ]
            combination = parent ^ np.any(gains, axis=0) if len(gains) > 1 else None
        history.append(info)
    best = max(seen, key=seen.get)
    return {
        "best": list(best),
        "value": seen[best],
        "trace": trace,
        "history": history,
        "objective_s": call_s,
        "elapsed_s": perf_counter() - start,
    }
