"""Bounded dyadic reductions for the ambiguous part of FM verification."""

import numpy as np
import torch

# Binary64 finite values are multiples of 1 / UNIT. Count work after sharing
# identical candidates and their common selected positions. Bound scratch
# independently of that count, including when a single vector is very wide.
UNIT = 1 << 1074
TILE = 1 << 15
WORK = 1 << 29


def _scaled(value):
    num, den = value.as_integer_ratio()
    return num * (UNIT // den)


def _sum_bins(bins, shift, stride=1):
    return sum(int(bins[e]) << (shift + stride * int(e)) for e in np.flatnonzero(bins))


def _moments(tile, diagonal):
    """Column sums in UNIT and total squared norm in UNIT**2, both exact."""
    if tile.numel() > TILE:
        raise ValueError("FM moment tile overflow")
    if tile.numel() < 128:
        cols = [[_scaled(x) for x in col] for col in tile.T.tolist()]
        return [sum(col) for col in cols], (
            sum(x * x for col in cols for x in col) if diagonal else 0
        )

    # Decode the payload rather than scaling via floating-point arithmetic.
    # Include the implicit leading bit only for normal numbers.
    if not tile.is_floating_point():
        raw = tile.numpy()
        negative = raw < 0
        unsigned = raw.astype(np.uint64)
        # Unsigned negation also handles the most negative signed int64.
        mant = np.where(negative, -unsigned, unsigned)
        exp = np.zeros(tile.shape, dtype=np.intp)
        p, shift = 63, 1074
    else:
        if tile.dtype == torch.float32:
            raw = tile.numpy()
            data = raw.view(np.uint32)
            p, limit, shift = 23, 255, 924
        else:
            raw = tile.double().numpy()
            data = raw.view(np.uint64)
            p, limit, shift = 52, 2047, -1
        negative = np.signbit(raw)
        exp = ((data >> p) & limit).astype(np.intp)
        if exp.max() == limit:
            raise ValueError("nonfinite FM coefficient")
        mant = data & ((1 << p) - 1)
        mant[exp != 0] += 1 << p
        np.maximum(exp, 1, out=exp)
        base = int(exp.min())
        exp -= base
        shift += base
    count = int(exp.max()) + 1
    ids = exp + np.arange(tile.size(1)) * count
    projected = [0] * tile.size(1)
    squares = 0
    # 2**15 terms of strictly less than 2**48 each fit signed int64.
    # Aggregate cross-limb products separately, double only in Python.
    parts = []
    for start in range(0, p + 1, 24):
        part = ((mant >> start) & ((1 << 24) - 1)).astype(np.int64)
        part[negative] *= -1
        bins = np.zeros(count * len(projected), dtype=np.int64)
        np.add.at(bins, ids, part)
        for j, column in enumerate(bins.reshape(-1, count)):
            projected[j] += _sum_bins(column, shift + start)
        if diagonal:
            parts.append((start, part))
            for other, limb in parts:
                bins = np.zeros(count, dtype=np.int64)
                np.add.at(bins, exp, part * limb)
                squares += _sum_bins(
                    bins, 2 * shift + start + other + (start != other), 2
                )
    return projected, squares


def _accumulate(matrix, indices, diagonal):
    width = matrix.size(1)
    sums = [0] * width
    norm = 0
    for start in range(0, len(indices), TILE // width):
        ix = torch.as_tensor(
            indices[start : start + TILE // width], device=matrix.device
        )
        col, sq = _moments(matrix.index_select(0, ix).detach().cpu(), diagonal)
        sums = [a + b for a, b in zip(sums, col)]
        norm += sq
    return sums, norm


def _unique(bits):
    # Packed lexicographic keys avoid sorting N independent CUDA columns.
    packed = np.packbits(bits.detach().bool().cpu().numpy(), axis=1)
    _, first, inverse = np.unique(
        packed.view(f"V{packed.shape[1]}").ravel(),
        return_index=True,
        return_inverse=True,
    )
    return np.unpackbits(packed[first], axis=1, count=bits.shape[1]), inverse.ravel()


def _keys(v, w, pool, shared, constant):
    """2*pair = square of the projection minus the selected diagonal."""

    def linear(ix):
        if w is None:
            return 0
        return _accumulate(w[:, None], ix, False)[0][0] * UNIT

    bias = 0 if constant is None else _scaled(constant.item())
    common_cost = linear(shared) + bias * UNIT
    extra_ids = [np.flatnonzero(x) for x in pool]
    keys = [common_cost + linear(ix) for ix in extra_ids]
    if len(shared) or any(len(ix) for ix in extra_ids):
        for start in range(0, v.size(-1), 32):
            factors = v[:, start : start + 32]
            base, norm = _accumulate(factors, shared, True)
            for i, ix in enumerate(extra_ids):
                extra, sq = _accumulate(factors, ix, True)
                total = sum((a + b) ** 2 for a, b in zip(base, extra))
                keys[i] += (total - norm - sq) // 2
    return keys


def scores(
    v, w, bits, *, best_only=None, winners=None, constant=None, suspect=None, out=None
):
    """Compute exact scores, or replace only suspect scores and their copies."""
    b, r, n = bits.shape
    if out is None:
        out = torch.empty((b, r), device=bits.device, dtype=torch.float64)
    if constant is not None:
        constant = torch.as_tensor(constant, dtype=torch.float64).expand(b)
    if suspect is None:
        for t in (v, w):
            if (
                t is not None
                and t.is_floating_point()
                and not torch.isfinite(torch.stack(torch.aminmax(t))).all()
            ):
                raise ValueError("nonfinite FM coefficient")
    remaining = WORK
    rows = range(b) if suspect is None else suspect.any(1).nonzero().flatten().tolist()
    for row in rows:
        if r * n > 2**26 or r > 8_000_000:
            raise ValueError("FM exact verification candidate workspace exceeded")
        dest = slice(None)
        if constant is not None and suspect is not None:
            dest = suspect[row]
        pool, inverse = _unique(bits[row, dest])
        if suspect is not None and constant is None:
            live = np.zeros(len(pool), dtype=bool)
            live[inverse[suspect[row].cpu().numpy()]] = True
            mask = live[inverse]
            inverse = (live.cumsum() - 1)[inverse[mask]]
            pool = pool[live]
            dest = torch.as_tensor(mask, device=out.device)
        if len(pool) > 2**19:
            raise ValueError("FM exact verification unique candidate limit exceeded")
        common = pool.all(0)
        pool[:, common] = 0
        shared = np.flatnonzero(common)
        count = len(shared) + int(pool.sum())
        remaining -= count * v.size(-1)
        if remaining < 0:
            raise ValueError("FM exact verification work limit exceeded")

        keys = _keys(
            v[row],
            None if w is None else w[row],
            pool,
            shared,
            None if constant is None else constant[row],
        )
        try:
            values = [k / (UNIT * UNIT) for k in keys]
        except OverflowError as exc:
            raise ValueError("FM score outside FP64 range") from exc
        seen = {}
        collisions = set()
        for key, value in zip(keys, values):
            if key and value == 0:
                raise ValueError("FM score underflow")
            if seen.setdefault(value, key) != key:
                collisions.add(value)
        target = max if best_only else min
        if (
            constant is None
            and collisions
            and (best_only is None or target(values) in collisions)
        ):
            if winners is None or best_only is None:
                raise ValueError("distinct FM scores indistinguishable in FP64")
            win = target(keys)
            eligible = np.fromiter((k == win for k in keys), dtype=bool)
            if suspect is None:
                first = int(np.flatnonzero(eligible[inverse])[0])
            else:
                chosen = int(np.flatnonzero(eligible)[0])
                first = int(np.flatnonzero(mask)[np.flatnonzero(inverse == chosen)[0]])
            winners[row] = first
        out[row, dest] = torch.as_tensor(np.asarray(values)[inverse], device=out.device)
        if (
            winners is not None
            and row in winners
            and suspect is not None
            and out[row, winners[row]] != target(out[row].tolist())
        ):
            del winners[row]
    return out
