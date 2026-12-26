"""Independent raw-objective verification. No solver transforms or cached fields."""

from typing import NamedTuple
import math

import numpy as np
import torch


class Ranking(NamedTuple):
    solutions: torch.Tensor
    energies: torch.Tensor
    indices: torch.Tensor
    valid: torch.Tensor

    @property
    def best_solution(self):
        return self.solutions[..., 0, :]

    @property
    def best_energy(self):
        return self.energies[..., 0]


def _check_integers(value):
    """Check leaves before a heterogeneous sequence infers a common dtype."""
    if isinstance(value, (tuple, list)):
        for leaf in value:
            _check_integers(leaf)
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iu" or value.itemsize < 8:
            return
        with np.errstate(invalid="ignore"):
            invalid = not np.array_equal(
                value, value.astype(np.float64).astype(value.dtype)
            )
    elif isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex() or value.element_size() < 8:
            return
        return _check_integers(value.detach().cpu().numpy())
    elif isinstance(value, (int, np.integer)):
        n = int(value)
        invalid = n.bit_length() > 1024 or (
            n.bit_length() > 53 and n % (1 << (n.bit_length() - 53)) != 0
        )
    else:
        return
    if invalid:
        raise ValueError("integer coefficient is not exactly representable in FP64")


def _candidates(x):
    if isinstance(x, torch.Tensor):
        return x
    if torch.as_tensor(x).is_complex():
        raise ValueError("complex candidates")
    return torch.as_tensor(x, dtype=torch.float64)


def _split_spin(matrix):
    """Remove the spin-independent trace without changing caller storage."""
    _check_integers(matrix)
    if torch.as_tensor(matrix).is_complex():
        raise ValueError("complex coefficients")
    a = torch.as_tensor(matrix, dtype=torch.float64)
    if a.ndim not in (2, 3) or a.size(-1) != a.size(-2) or not a.numel():
        raise ValueError("expected nonempty square spin matrix")
    diagonal = a.diagonal(dim1=-2, dim2=-1)
    if not diagonal.any():
        return a, a.new_zeros(a.shape[:-2])
    try:
        trace = [math.fsum(row) for row in diagonal.reshape(-1, a.size(-1)).tolist()]
    except OverflowError as exc:
        raise ValueError("spin trace overflow") from exc
    clean = a.clone()
    clean.diagonal(dim1=-2, dim2=-1).zero_()
    return clean, a.new_tensor(trace).reshape(a.shape[:-2])


def _exact_factor_scores(v, w, bits, *, best_only=None, winners=None, constant=None):
    """High dynamic range fallback. Integer prefixes count each pair once.

    Scale binary64 inputs by a common power of two. Products and additions
    then use Python integers until the final conversion. No Gram matrix.
    """
    b, r, n = bits.shape
    if b * r * n * v.size(-1) > 8_000_000:
        raise ValueError("extreme-scale FM exceeds exact verification workspace")
    result = []
    try:
        for row in range(b):
            factors = v[row].tolist()
            costs = w[row].tolist() if w is not None else [0.0] * n
            scale = max(t.as_integer_ratio()[1] for a in factors for t in a)
            scale = max(scale, max(t.as_integer_ratio()[1] for t in costs))

            bias = 0 if constant is None else constant
            scale = max(scale, bias.as_integer_ratio()[1])

            def scaled(t):
                num, den = t.as_integer_ratio()
                return num * (scale // den)

            f = [[scaled(t) for t in a] for a in factors]
            linear = [scaled(t) * scale for t in costs]
            values = []
            keys = []
            seen = {}
            collisions = set()
            for x in bits[row].tolist():
                prefix = [0] * len(f[0])
                score = scaled(bias) * scale
                for i, take in enumerate(x):
                    if take:
                        score += linear[i]
                        for j, t in enumerate(f[i]):
                            score += prefix[j] * t
                            prefix[j] += t
                value = score / (scale * scale)
                if score and value == 0:
                    raise ValueError("FM score underflow")
                if seen.setdefault(value, score) != score:
                    collisions.add(value)
                keys.append(score)
                values.append(value)
            if (
                constant is None
                and collisions
                and (
                    best_only is None
                    or (max if best_only else min)(values) in collisions
                )
            ):
                if winners is None or best_only is None:
                    raise ValueError("distinct FM scores indistinguishable in FP64")
                winners[row] = (max if best_only else min)(
                    range(r), key=keys.__getitem__
                )
            result.append(values)
    except OverflowError as exc:
        raise ValueError("FM score outside FP64 range") from exc
    return torch.tensor(result, device=bits.device, dtype=torch.float64)


def _offset_scores(v, w, bits, raw, bias):
    """Add FM constants after ranking, with one rounding for severe cancellation."""
    result = raw + bias
    risk = bias.isfinite() & (bias != 0) & (result.abs() <= bias.abs() * 2**-10)
    if not risk.any():
        return result
    n = bits.shape[-1]
    pool = bits.to(raw.device).reshape(-1, bits.shape[-2], n)
    b, r, _ = pool.shape

    def original(t):
        return (
            t
            if isinstance(t, torch.Tensor)
            else torch.as_tensor(t, dtype=torch.float64)
        )

    factors = original(v).expand(b, n, -1)
    costs = None if w is None else original(w).expand(b, n)
    masks = risk.reshape(b, r)
    offsets = bias.expand_as(raw).reshape(b, r)
    remaining = 8_000_000
    for i in masks.any(1).nonzero().flatten().tolist():
        mask = masks[i]
        unique, inverse = torch.unique(pool[i, mask], dim=0, return_inverse=True)
        remaining -= unique.numel() * factors.size(-1)
        if remaining < 0:
            raise ValueError(
                "FM offset cancellation exceeds exact verification workspace"
            )
        exact = _exact_factor_scores(
            factors[i : i + 1],
            None if costs is None else costs[i : i + 1],
            unique[None],
            constant=offsets[i, 0].item(),
        )
        result.reshape(b, r)[i, mask] = exact[0, inverse]
    return result


def _extreme(v, w):
    # Screen both absolute scale and exponent spread before forming products.
    for t in (v, w):
        if t is None:
            continue
        # Promote before abs and scalar comparisons (signed minima, bool, half).
        mag = (t if t.dtype in (torch.float32, torch.float64) else t.double()).abs()
        peak = mag.amax()
        # A single normal draw near zero in a large tensor is common.
        # Test column scales there, not individual near-zero samples.
        if t.numel() > 4096:
            mag = mag.amax(dim=-2 if t.ndim == 3 else -1)
        if (peak >= 2**20) | (
            (mag > 0) & (mag < (peak * 2**-20).clamp_min(2**-40))
        ).any():
            return True
    return False


def _guard_scores(v, w, bits, scores, partials=None, *, best_only=None, winners=None):
    """Screen cancellation and adjacent gaps before ranking, excluding offsets."""
    b, n, k = v.shape
    # Absolute sum over all pair products is at most half the squared
    # column L1 norms. Account for prefix and reduction depths separately.
    f = v.to(bits.device, dtype=torch.float64 if not v.is_floating_point() else v.dtype)
    mass = f.abs().sum(1, dtype=torch.double)
    bound = mass.square().sum(1, keepdim=True) * 0.5
    depth = 2 * n + k + 4
    if partials is not None:
        # Each 128-row tile contributes at most 128*sum(v²)/2 internally.
        # Tile projection rounding propagates against the other tile sums.
        # Per-tile projection error multiplies the sum of all OTHER tiles.
        # Also bound the finish reduction separately by its absolute mass.
        within = (
            64 * torch.linalg.vector_norm(f, dim=(1, 2), dtype=torch.float64).square()
        )
        other = (partials.sum(2, keepdim=True) - partials).abs().amax(2)
        finish = partials.abs().sum(2).square().sum(2) * 0.5
        bound = torch.minimum(
            bound, within[:, None] + (mass[:, None] * other).sum(2) + finish
        )
        depth = 4 * (n.bit_length() + k.bit_length() + 1)
    if w is not None:
        bound += w.to(bits.device).double().abs().sum(1, keepdim=True)
    error = bound * (depth * torch.finfo(torch.float64).eps)
    # Also protect individual, badly cancelled scores even without a runner-up.
    scale = torch.maximum(
        error * 1e4, bound * (torch.finfo(torch.float64).eps * 1e10 / n**2)
    )
    suspect = (error > 0) & (scores.abs() <= scale) & bits.any(2).bool()
    contenders = None
    if best_only is not None:
        signed = -scores if best_only else scores
        contenders = signed - error <= (signed + error).amin(1, keepdim=True)
        suspect &= contenders
    if scores.size(1) > 1:
        ordered, ids = scores.sort(1)
        uncertainty = error.expand_as(scores).gather(1, ids)
        gap = uncertainty[:, 1:] + uncertainty[:, :-1]
        close = (gap > 0) & (ordered.diff(dim=1) <= gap)
        if contenders is not None:
            live = contenders.gather(1, ids)
            close &= live[:, 1:] & live[:, :-1]
        if close.any():
            i, j = close.nonzero(as_tuple=True)
            left, right = ids[i, j], ids[i, j + 1]
            distinct = (bits[i, left] != bits[i, right]).any(1)
            i, left, right = i[distinct], left[distinct], right[distinct]
            suspect[i, left] = True
            suspect[i, right] = True
    if suspect.any():
        remaining = 8_000_000
        for i in suspect.any(1).nonzero().flatten().tolist():
            # Empty and singleton bit strings have no pair products.
            if (bits[i, suspect[i]].sum(1) <= 1).all():
                continue
            # Sorting can place only one copy next to a distinct competitor.
            # Score each suspect bit string once and update every copy.
            unique, inverse = torch.unique(bits[i], dim=0, return_inverse=True)
            chosen = inverse[suspect[i]].unique()
            pool = unique[chosen]
            used = pool.any(0).bool()
            count = int(used.sum())
            if count * len(pool) * k > remaining:
                raise ValueError(
                    "ambiguous FM scores exceed exact verification workspace"
                )
            remaining -= count * len(pool) * k
            values = scores.new_zeros(len(unique))
            exact = {}
            if count:
                values[chosen] = _exact_factor_scores(
                    v[i : i + 1, used.to(v.device)],
                    None if w is None else w[i : i + 1, used.to(w.device)],
                    pool[None, :, used],
                    best_only=best_only,
                    winners=exact if winners is not None else None,
                )[0]
            mask = torch.isin(inverse, chosen)
            scores[i, mask] = values[inverse[mask]]
            if exact:
                winner = chosen[exact[0]]
                top = scores[i].max() if best_only else scores[i].min()
                if values[winner] == top:
                    winners[i] = int((inverse == winner).nonzero()[0, 0])
    return scores


def _cross(y, f):
    """Sum selected rows against exclusive prefixes, without subtracting squares."""
    b, r, n = y.shape
    k = f.size(-1)
    carry = y.new_zeros(b, r, k)
    total = y.new_zeros(b, r)
    width = max(1, 2**21 // (b * r * k))
    for start in range(0, n, width):
        sl = slice(start, start + width)
        z = y[:, :, sl, None] * f[:, None, sl, :]
        sums = z.cumsum(2)
        total += (carry * sums[:, :, -1]).sum(-1)
        total += (sums[:, :, :-1] * z[:, :, 1:]).sum((-1, -2))
        carry += sums[:, :, -1]
    return total


@torch.no_grad()
def verify_candidates(
    solutions,
    *,
    Q=None,
    J=None,
    V=None,
    indices=None,
    values=None,
    linear=None,
    offset=0.0,
    mask=None,
    block=1024,
    chunk=64,
    _best_only=None,
    _winners=None,
    _unbiased=None,
):
    """Return FP64 scores [R] or [B,R]. False mask slots score NaN.

    Provide exactly one of Q, J (spin), V (FM), indices (binary COO).
    linear adds h/w in the original domain. COO terms count once per entry.
    Shared or batched coefficients, shared COO topology. Compute on solutions'
    device (use CPU candidates for MPS). Preserve caller precision on input.
    """
    x = _candidates(solutions)
    dev = x.device
    if x.ndim not in (2, 3) or not x.numel() or x.is_complex() or min(block, chunk) < 1:
        raise ValueError("expected real nonempty [R,N] or [B,R,N] and positive blocks")
    single = x.ndim == 2
    shape = x.shape[:-1]
    if single:
        x = x[None]
    b, r, n = x.shape
    if sum(t is not None for t in (Q, J, V, indices)) != 1 or (indices is None) != (
        values is None
    ):
        raise ValueError("choose one objective and pair indices with values")
    active = (
        torch.ones(shape, dtype=torch.bool, device=dev)
        if mask is None
        else torch.as_tensor(mask, device=dev)
    )
    if active.shape != shape or active.dtype != torch.bool:
        raise ValueError("expected boolean candidate mask")
    active = active.reshape(b, r)
    domain = x.double() if J is not None and x.dtype == torch.uint8 else x
    if not (
        ((domain == 1) | (domain == (-1 if J is not None else 0))).all(-1) | ~active
    ).all():
        raise ValueError("invalid candidate domain")

    def raw(t):
        # Homogeneous FM integer tensors retain their exact prefix path.
        if not (
            V is not None and isinstance(t, torch.Tensor) and (t is V or t is linear)
        ):
            _check_integers(t)
        if torch.as_tensor(t).is_complex():
            raise ValueError("complex coefficient")
        return (
            torch.as_tensor(t)
            if isinstance(t, torch.Tensor)
            else torch.as_tensor(t, dtype=torch.float64)
        )

    def fp(t):
        return t.to(device=dev, dtype=torch.float64)

    def batch(t, dims):
        if t.shape == dims:
            return t.expand(b, *dims)
        if t.shape != (b, *dims):
            raise ValueError("coefficient shape mismatch")
        return t

    bias = fp(batch(raw(offset), ()))
    original_w = None if linear is None else batch(raw(linear), (n,))
    w = None if original_w is None else fp(original_w)
    if indices is not None:
        i, j = (torch.as_tensor(a) for a in indices)
        m = i.numel()
        for a in (i, j):
            if a.shape != (m,) or (
                m
                and (
                    a.is_floating_point()
                    or a.is_complex()
                    or a.dtype == torch.bool
                    or a.long().min() < 0
                    or a.long().max() >= n
                )
            ):
                raise ValueError("invalid endpoints")
        a = batch(raw(values), (m,))
    else:
        a = raw(next(t for t in (Q, J, V) if t is not None))
        if a.ndim < 2 or not a.numel():
            raise ValueError("expected nonempty matrix")
        m = n if V is None else a.size(-1)
        a = batch(a, (n, m))
    if J is not None:
        a, trace = _split_spin(a)
        bias = bias + trace.to(dev)
    if V is not None and _extreme(a, w):
        bits = x.masked_fill(~active[..., None], 0)
        out = _exact_factor_scores(
            a, original_w, bits, best_only=_best_only, winners=_winners
        )
        out = _offset_scores(a, original_w, bits, out, bias[:, None])
        if not out.isfinite().all():
            raise ValueError("nonfinite objective")
        return out.masked_fill(~active, float("nan")).reshape(shape)
    out = torch.empty((b, r), device=dev, dtype=torch.float64)
    for start in range(0, r, chunk):
        rows = slice(start, start + chunk)
        y = fp(x[:, rows]).masked_fill(~active[:, rows, None], 0)
        e = y.new_zeros(b, y.size(1))
        if w is not None:
            e += (y * w[:, None]).sum(-1)
        for k in range(0, m, block):
            sl = slice(k, k + block)
            if indices is not None:
                u, v = (t[sl].to(dev, torch.long) for t in (i, j))
                e += (
                    y.index_select(-1, u) * y.index_select(-1, v) * fp(a[:, None, sl])
                ).sum(-1)
            elif V is not None:
                e += _cross(y, fp(a[:, :, sl]))
            else:
                e += ((y @ fp(a[:, :, sl])) * y[:, :, sl]).sum(-1)
        out[:, rows] = e
    if V is not None:
        out = _guard_scores(
            a,
            w,
            x.masked_fill(~active[..., None], 0),
            out,
            best_only=_best_only,
            winners=_winners,
        )
    if indices is not None:
        # Only transfer cancellation-prone rows to the scalar summation path.
        from ._sparse_score import selected_sum

        coeff = fp(a)
        mass = coeff.abs().sum(-1)
        if w is not None:
            mass += w.abs().sum(-1)
        if not mass.isfinite().all():
            raise ValueError("unsafe sparse mass")
        risky = (
            (mass[:, None] >= 2**52)
            | (out.abs() <= mass[:, None] / 8)
            | ((out + bias[:, None]).abs() <= (mass + bias.abs())[:, None] / 8)
        )
        raw_scores = out.clone() if _unbiased is not None else None
        if raw_scores is not None and r > 1:
            sorted_e, ids = out.sort()
            overlaps = sorted_e.diff().abs() <= (mass[:, None] * (n + m + 2) * 2**-50)
            close = torch.zeros_like(active)
            close[:, :-1] |= overlaps
            close[:, 1:] |= overlaps
            risky |= torch.zeros_like(active).scatter_(1, ids, close)
        out += bias[:, None]
        for row in (risky & active).any(1).nonzero().flatten().tolist():
            weights = coeff[row].cpu().numpy()
            costs = w[row].cpu().numpy() if w is not None else np.zeros(n)
            if (
                mass[row] <= 2**52
                and np.equal(weights, np.trunc(weights)).all()
                and np.equal(costs, np.trunc(costs)).all()
            ):
                continue
            u, v = i.long().cpu().numpy(), j.long().cpu().numpy()
            for col in (risky[row] & active[row]).nonzero().flatten().tolist():
                bits = x[row, col].cpu().bool().numpy()
                constant = bias[row].item()
                out[row, col] = selected_sum(u, v, weights, costs, bits, constant)
                if raw_scores is not None:
                    raw_scores[row, col] = (
                        selected_sum(u, v, weights, costs, bits, 0.0)
                        if constant
                        else out[row, col]
                    )
        if raw_scores is not None:
            _unbiased.append(
                raw_scores.masked_fill_(~active, float("nan")).reshape(shape)
            )
    elif V is not None and not (type(offset) in (float, int) and offset == 0):
        out = _offset_scores(a, original_w, x, out, bias[:, None])
    else:
        out += bias[:, None]
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite objective")
    return out.masked_fill_(~active, float("nan")).reshape(shape)


def rerank_candidates(solutions, *, maximize=False, **objective):
    """Stable exact FP64 order. Masked entries last. No tolerance bucketing."""
    x = _candidates(solutions)
    offset = objective.pop("offset", 0.0)
    trace = 0.0
    if objective.get("J") is not None:
        objective["J"], trace = _split_spin(objective["J"])
        trace = trace.to(x.device)
    winners = {}
    sparse = objective.get("indices") is not None
    if sparse:
        raw = []
        scores = verify_candidates(x, offset=offset, _unbiased=raw, **objective)
        e = raw[0]
    else:
        e = verify_candidates(x, _winners=winners, **objective)
    _check_integers(offset)
    if torch.as_tensor(offset).is_complex():
        raise ValueError("complex offset")
    bias = torch.as_tensor(offset, device=e.device, dtype=torch.float64)
    if bias.shape not in ((), e.shape[:-1], (1,) if e.ndim == 1 else ()):
        raise ValueError("invalid offset shape")
    bias = bias + trace
    bias = bias.reshape(-1, 1) if e.ndim == 2 else bias.reshape(())
    if objective.get("V") is not None and not (
        type(offset) in (int, float) and offset == 0
    ):
        scores = _offset_scores(objective["V"], objective.get("linear"), x, e, bias)
    elif not sparse:
        scores = e + bias
    if not scores[e.isfinite()].isfinite().all():
        raise ValueError("nonfinite objective")
    valid = e.isfinite()
    if not valid.any(-1).all():
        raise ValueError("no valid candidate")
    order = e.masked_fill(~valid, -torch.inf if maximize else torch.inf).argsort(
        dim=-1, descending=maximize, stable=True
    )
    if sparse and bias.any() and e.size(-1) > 1:
        # A second rounding after cancellation can distinguish candidates
        # whose correctly rounded constant-free subtotals coincide.
        secondary = scores.argsort(dim=-1, descending=maximize, stable=True)
        primary = e.masked_fill(~valid, -torch.inf if maximize else torch.inf)
        order = secondary.gather(
            -1,
            primary.gather(-1, secondary).argsort(
                dim=-1, descending=maximize, stable=True
            ),
        )
    for row, winner in winners.items():
        ids = order.reshape(-1, order.size(-1))[row]
        ids.copy_(torch.cat((ids.new_tensor([winner]), ids[ids != winner])))
    return Ranking(
        x.gather(-2, order[..., None].expand_as(x)),
        scores.gather(-1, order),
        order,
        valid.gather(-1, order),
    )
