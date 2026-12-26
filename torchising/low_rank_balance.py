"""Opt-in vector balancing for weak-field binary FM minimization."""

from time import perf_counter

import numpy as np
import torch

from . import Result
from .dispatch import resolve, sync
from .low_rank_active import _scores
from .verification import _check_integers, _offset_scores


def _raw(a, dev):
    _check_integers(a)
    if torch.as_tensor(a).is_complex():
        raise ValueError("expected real coefficients")
    return torch.as_tensor(a, device=dev, dtype=torch.float64).contiguous()


def _problem(V, w, dev):
    v, c = _raw(V, dev), _raw(w, dev)
    if v.ndim not in (2, 3) or not v.numel() or c.shape != v.shape[:-1]:
        raise ValueError("expected [N,K] or [B,N,K] factors with matching linear terms")
    single = v.ndim == 2
    if single:
        v, c = v[None], c[None]
    # Exclude the diagonal with exclusive sums, even on strongly unequal rows.
    field = c.clone()

    def prior(a):
        return (a[:, 1:] * a.cumsum(1)[:, :-1]).sum(2) * 0.5

    field[:, 1:] += prior(v)
    field[:, :-1] += prior(v.flip(1)).flip(1)
    if not (field.isfinite().all() & v.isfinite().all() & c.isfinite().all()):
        raise ValueError("nonfinite coefficients or field overflow")
    return (torch.zeros_like(v) if v.size(1) == 1 else v), c, field, single


def _geometry(v, field):
    norm = v.square().sum(2)
    scale = norm.mean(1)
    ratio = (
        (field / scale[:, None].clamp_min(torch.finfo(v.dtype).tiny))
        .square()
        .mean(1)
        .sqrt()
    )
    return norm, scale, ratio


@torch.no_grad()
def balance_eligible(V, w):
    """Conservative CPU routing hint for weak fields. Require every row.

    This is an empirical test, never an assertion of exact spin symmetry.
    """
    v, c, r, _ = _problem(V, w, torch.device("cpu"))
    b, n, k = v.shape
    if k > 16 or n < max(256, 32 * k):
        return False
    _, close = _groups(v)
    if (close.sum(1) >= n / 8).any():
        return False
    diag, scale, ratio = _geometry(v, r)
    gram = (v.mT @ v) / (scale[:, None, None] * n)
    participation = 1 / gram.square().sum((1, 2))
    return bool(
        (
            (ratio <= 0.0002)
            & (scale > 0)
            & (diag.amax(1) <= 6 * scale)
            & (participation >= 0.75 * k)
        ).all()
    )


def _directions(v, r, g, replicas, rounds):
    b, n, k = v.shape
    noise = torch.randn((b, replicas, n), device=v.device, dtype=v.dtype, generator=g)
    # Give half the trials a field preference, even for very small nonzero r.
    peak = r.abs().amax(1, keepdim=True).clamp_min(torch.finfo(v.dtype).tiny)
    bias = r / peak
    noise[:, : replicas // 2] -= bias[:, None] * 2.0
    noise[:, 0] = -bias
    if rounds:
        if k < min(n, 65):
            gram = v.mT @ v
            eye = torch.eye(k, dtype=v.dtype, device=v.device)
            # Precondition once, then update continuous thresholds using
            # the actual projection of each rounded sign vector.
            gram = gram + eye * 1.0e-4 * gram.diagonal(dim1=1, dim2=2).mean(1)[
                :, None, None
            ].clamp_min(1.0e-8)
            right = torch.linalg.solve(gram, v.mT)
        else:
            right = v.mT / (v.square().sum((1, 2))[:, None, None].clamp_min(1.0e-8))
        for _ in range(rounds):
            s = torch.sign(noise)
            noise -= ((s @ v) @ right) * 1.15
    return (noise > 0).to(v.dtype).mul_(2).sub_(1)


def _walk(v, r, s, g, steps, pairs, anchors):
    b, replicas, n = s.shape
    diag = 0.5 * v.square().sum(2)[:, None]
    rows = torch.arange(b, device=v.device)[:, None, None]
    for t in range(steps + pairs):
        z = s @ v
        gain = ((z @ v.mT).mul_(0.5).add_(r[:, None])).mul_(s).sub_(diag)
        best, i = gain.max(-1, keepdim=True)
        if t >= steps:
            # Draw anchors without constructing a pair table. Each conditional
            # second flip scans the full population against the shifted field.
            h = torch.randint(n, (b, replicas, anchors), device=v.device, generator=g)
            if anchors > 1:
                h[:, :, :1] = i
            signed = s.gather(2, h)[..., None] * v[rows, h]
            cross = (signed.flatten(1, 2) @ v.mT).view(b, replicas, anchors, n)
            pair = cross.mul_(s[:, :, None]).neg_().add_(gain[:, :, None])
            pair.scatter_(3, h[..., None], -torch.inf)
            extra, j = pair.max(-1)
            whole, idx = (extra + gain.gather(2, h)).max(-1, keepdim=True)
            take = (whole > best) & (whole > 0)
            q = j.gather(2, idx)
            s.scatter_(2, q, torch.where(take, -s.gather(2, q), s.gather(2, q)))
            i = torch.where(take, h.gather(2, idx), i)
            best = torch.maximum(best, whole)
        current = s.gather(2, i)
        s.scatter_(2, i, torch.where(best > 0, -current, current))
    return s


def _merge(s, v, r, final=False):
    # Match two sets of projected residuals. Evaluate the two relative
    # orientations and account for the best global sign via |field|.
    size, width, length = s.shape
    z = s @ v
    norms = z.square().sum(-1)
    f = 4 * (s * r[:, None]).sum(-1)
    base = norms[0::2, :, None] + norms[1::2, None, :]
    cross = 2 * (z[0::2] @ z[1::2].mT)
    left, right = f[0::2, :, None], f[1::2, None, :]
    plus = base + cross - (left + right).abs()
    minus = base - cross - (left - right).abs()
    ranks = torch.cat([plus, minus], 2).flatten(1)
    index = ranks.topk(min(width, 8) if final else width, largest=False).indices
    batch = torch.arange(size // 2, device=v.device)[:, None]
    lhs = s[0::2][batch, index // (2 * width)]
    rhs = s[1::2][batch, index % width]
    rhs *= 1 - 2 * ((index // width) % 2)[:, :, None]
    return torch.cat([lhs, rhs], 2)


def _beam(a, r, g, replicas, rounds, steps, pairs, anchors, blocks, warm):
    b, n, k = a.shape
    while blocks > 1 and n < blocks * max(4, k):
        blocks //= 2
    length = (n + blocks - 1) // blocks
    pad = blocks * length - n
    v = torch.nn.functional.pad(a, (0, 0, 0, pad)).view(b * blocks, length, k)
    field = torch.nn.functional.pad(r, (0, pad)).view(b * blocks, length)
    s = _directions(v, field, g, replicas, rounds)
    if warm is not None and replicas > 1:
        s[:, 1] = torch.nn.functional.pad(2 * warm - 1, (0, pad)).view(
            b * blocks, length
        )
    _walk(v, field, s, g, steps, pairs, anchors)
    while blocks > 1:
        s = _merge(s, v, field, blocks == 2)
        blocks //= 2
        v = v.view(b * blocks, -1, k)
        field = field.view(b * blocks, -1)
    return s[:, :, :n]


def _groups(v):
    """Sort on the widest axis then test actual vector distances."""
    a = v.detach().cpu().numpy()
    axis = np.ptp(a, axis=1).argmax(1)
    projection = a[np.arange(len(a)), :, axis]
    order = np.argsort(projection, axis=1, kind="stable")
    # Break projection ties on all coordinates. Otherwise shuffled integer
    # factors sharing one coordinate can interleave different exact groups.
    tied = (np.diff(np.take_along_axis(projection, order, axis=1), axis=1) == 0).any(1)
    if tied.any():
        keys = np.concatenate(
            [a[tied].transpose(2, 0, 1), projection[tied][None]], axis=0
        )
        order[tied] = np.lexsort(keys, axis=-1)
    ordered = a[np.arange(len(a))[:, None], order]
    diff = np.diff(ordered, axis=1)
    norm = np.einsum("bnk,bnk->b", a, a) / a.shape[1]
    close = np.einsum("bnk,bnk->bn", diff, diff) <= 1e-6 * norm[:, None]
    return order, close


def _counts(v, c, field, order, close, width):
    # Group-specific alternatives are prefixes ordered by cost. For exact
    # duplicates every count has an optimal representative of this form.
    b, n, k = v.shape
    sizes = n - close.sum(1)
    groups = 1 << (int(max(sizes)) - 1).bit_length()
    labels = (~close).cumsum(1)
    labels = np.pad(labels, ((0, 0), (1, 0)))
    ids = np.empty_like(order)
    np.put_along_axis(ids, order, labels, axis=1)
    arr = v.detach().cpu().numpy()
    linear = c.detach().cpu().numpy()
    price = field.detach().cpu().numpy()
    # Use original linear costs in exact groups, spin costs in approximate ones.
    sorted_v = arr[np.arange(b)[:, None], order]
    exact = ~(close & (np.diff(sorted_v, axis=1) != 0).any(2)).any(1)
    idx = np.lexsort((np.where(exact[:, None], linear, price), ids), axis=1)
    rows = np.arange(b)[:, None]
    counts = np.zeros((b, groups), dtype=np.int64)
    np.add.at(counts, (rows, ids), 1)
    starts = counts.cumsum(1) - counts
    rank = np.empty_like(ids)
    np.put_along_axis(rank, idx, np.arange(n)[None, :] - starts[rows, labels], axis=1)
    length = min(int(counts.max()) + 1, width)
    t = np.arange(length)
    options = np.minimum(t, counts[:, :, None])
    # For very large multiplicities keep the center and both endpoints.
    large = counts >= length
    if large.any():
        options[large] = np.rint(counts[large, None] * t / (length - 1)).astype(int)
        options[large, length // 2] = counts[large] // 2
    data = np.concatenate([arr, price[:, :, None] * 4], axis=2)
    prefix = np.pad(data[rows, idx].cumsum(1), ((0, 0), (1, 0), (0, 0)))
    initial = prefix[rows, starts] + prefix[rows, starts + counts]
    table = (
        2 * prefix[rows[:, :, None], starts[:, :, None] + options] - initial[:, :, None]
    )
    table[..., k][t > counts[:, :, None]] = np.inf
    dev = v.device
    z = torch.as_tensor(table, device=dev)
    trace = []
    while z.shape[1] > 1:
        z = z.flatten(0, 1)
        left, right = z[::2], z[1::2]
        partial = z[:, :, :k].square().sum(2) + z[:, :, k]
        cost = (
            2 * (left[:, :, :k] @ right[:, :, :k].mT)
            + partial[::2, :, None]
            + partial[1::2, None, :]
        )
        size = z.shape[1]
        keep = min(width, size**2) if len(z) > 2 * b else min(8, size**2)
        cut = cost.flatten(1).topk(keep, largest=False).indices
        l, r = cut // size, cut % size
        trace.append(torch.stack((l, r), 2).view(b, -1, keep, 2))
        batch = torch.arange(len(left), device=dev)[:, None]
        z = (left[batch, l] + right[batch, r]).view(b, -1, keep, k + 1)
    first = z[:, 0, :, :k].square().sum(2) + z[:, 0, :, k]
    slots = first.topk(min(8, first.shape[1]), largest=False).indices
    slots = torch.where(first.gather(1, slots).isfinite(), slots, slots[:, :1])[:, None]
    for links in reversed(trace):
        slots = (
            links.gather(2, slots[..., None].expand(-1, -1, -1, 2))
            .transpose(2, 3)
            .flatten(1, 2)
        )
    take = torch.as_tensor(options, device=dev).gather(2, slots).transpose(1, 2)
    ids = torch.as_tensor(ids, device=dev)
    selected = take.gather(2, ids[:, None].expand(-1, take.size(1), -1))
    center = torch.as_tensor(counts // 2, device=dev).gather(1, ids)
    return (
        torch.cat([center[:, None], selected], 1)
        > torch.as_tensor(rank, device=dev)[:, None]
    )


def _guard(v, c, field, a, r, seed, mode, replicas, rounds, steps, blocks):
    order, close = _groups(v)
    b, n, k = v.shape
    rows = np.flatnonzero(close.sum(1) >= n / 8)
    if not len(rows):
        return None, [], []
    compact = rows[n - close[rows].sum(1) <= 256]
    out = []

    def retain(selected, bits):
        full = a.new_zeros(b, bits.size(1), n)
        full[torch.as_tensor(selected, device=a.device)] = bits.to(a.dtype)
        out.append(full)

    if mode in ("counts", "auto") and len(compact):
        states = a.new_zeros(b, 9, n)
        for part in range(0, len(compact), 8):
            chosen = compact[part : part + 8]
            ids = torch.as_tensor(chosen, device=a.device)
            bits = _counts(
                v[ids],
                c[ids],
                field[ids],
                order[chosen],
                close[chosen],
                64 if a.is_cuda else 32,
            )
            states[ids, : bits.size(1)] = bits.to(a.dtype)
        out.append(states)
    if mode in ("shuffle", "auto"):
        g = torch.Generator(device=a.device).manual_seed(seed ^ 119)
        ids = torch.as_tensor(rows, device=a.device)
        perm = torch.rand(len(rows), n, device=a.device, generator=g).argsort(1)
        s = _beam(
            a[ids].gather(1, perm[:, :, None].expand(-1, -1, k)),
            r[ids].gather(1, perm),
            g,
            replicas,
            rounds,
            steps,
            0,
            4,
            blocks,
            None,
        )
        bits = torch.empty_like(s).scatter_(2, perm[:, None].expand_as(s), s) > 0
        retain(rows, torch.cat([bits, ~bits], 1))
    return (torch.cat(out, 1) if out else None), rows.tolist(), compact.tolist()


@torch.no_grad()
def solve_low_rank_balance(
    V,
    w,
    *,
    offset=0.0,
    warm_start=None,
    seed=0,
    device="auto",
    dtype=torch.float32,
    num_replicas=None,
    rounds=4,
    steps=8,
    pairs=0,
    blocks=32,
    anchors=4,
    guard="auto",
):
    """Return one winner per FM in Result. Binary minimization only.

    Search dtype governs proposals. All retained states are ranked on the
    original factors in FP64 before adding the offset. This is an optimizer.
    Set blocks to a power of two up to 64. Fewer blocks are used on short
    inputs. Replica width defaults to 96 (32 on CPU through rank 8).
    pairs adds optional local two-flip rounds. The output energy is FP64.
    guard="auto" adds count and shuffled candidates on clustered instances.
    Use "counts" or "shuffle" for one correction or "off" to bypass both.
    Detection sorts a host copy of the factors. No symmetry is assumed.
    """
    start = perf_counter()
    dev = resolve(device, dtype)
    auto_width = num_replicas is None
    if auto_width:
        num_replicas = 96
    if (
        guard not in ("off", "shuffle", "counts", "auto")
        or dev.type not in ("cpu", "cuda")
        or dtype not in (torch.float32, torch.float64)
        or any(
            type(t) is not int or t < 0
            for t in (num_replicas, rounds, steps, pairs, anchors, seed)
        )
        or seed >= 2**63
        or type(blocks) is not int
        or not 1 <= blocks <= 64
        or blocks & (blocks - 1)
        or not 1 <= num_replicas <= 256
        or not 1 <= anchors <= 32
    ):
        raise ValueError("invalid balance settings")
    with torch.autocast(device_type=dev.type, enabled=False):
        v, c, field, single = _problem(V, w, dev)
        b, n, k = v.shape
        if auto_width and dev.type == "cpu" and k <= 8:
            num_replicas = 32
        diag, scale, ratio = _geometry(v, field)
        off = _raw(offset, dev)
        if off.shape not in ((), (b,)) or not (
            off.isfinite().all() & diag.isfinite().all() & scale.isfinite().all()
        ):
            raise ValueError("invalid offset or scale")
        pool = [
            torch.zeros_like(c),
            torch.ones_like(c),
            (c < 0).double(),
            (field < 0).double(),
        ]
        if warm_start is not None:
            x = _raw(warm_start, dev)
            if (
                x.shape != ((n,) if single else (b, n))
                or not ((x == 0) | (x == 1)).all()
            ):
                raise ValueError("invalid binary warm start")
            pool.append(x.reshape(b, n))
        g = torch.Generator(device=dev).manual_seed(seed)
        divisor = torch.maximum(scale, field.abs().amax(1)).clamp_min(
            torch.finfo(v.dtype).tiny
        )
        a = (v / divisor.sqrt()[:, None, None]).to(dtype)
        r = (field / divisor[:, None]).to(dtype)
        sync(dev)
        ready = perf_counter()
        if n <= 8:
            # A tiny exponential fallback, bounded independently of the batch.
            numbers = torch.arange(1 << n, device=dev)
            x = ((numbers[:, None] >> torch.arange(n, device=dev)) & 1).to(dtype)
            candidates = x.expand(b, -1, -1)
        else:
            s = _beam(
                a,
                r,
                g,
                num_replicas,
                rounds,
                steps,
                pairs,
                anchors,
                blocks,
                pool[-1] if warm_start is not None else None,
            )
            x = (s > 0).to(dtype)
            candidates = torch.cat([torch.stack(pool, 1).to(dtype), x, 1 - x], 1)
        detected, compact = [], []
        if guard != "off" and n > 8:
            extra, detected, compact = _guard(
                v, c, field, a, r, seed, guard, num_replicas, rounds, steps, blocks
            )
            if extra is not None:
                candidates = torch.cat([candidates, extra], 1)
        winners = {}
        scores = _scores(v, c, candidates, best_only=False, winners=winners)
        best, slot = scores.min(1)
        for row, winner in winners.items():
            slot[row] = winner
        sol = candidates[torch.arange(b, device=dev), slot]
        e = (
            best
            if type(offset) in (int, float) and offset == 0
            else _offset_scores(
                v, c, sol[:, None], best[:, None], off.expand(b)[:, None]
            ).flatten()
        )
        if not (scores.isfinite().all() & e.isfinite().all()):
            raise ValueError("FM scoring overflow")
        info = dict(
            strategy="balance",
            backend="torch",
            device=str(dev),
            optimizer=True,
            guard=guard,
            clustered_rows=detected,
            compact_rows=compact,
            field_ratio=[x if np.isfinite(x) else None for x in ratio.tolist()],
            replicas=num_replicas,
            rounds=rounds,
            blocks=blocks,
            steps=steps,
            pairs=pairs,
        )
        if single:
            sol, e = sol[0], e[0]
        sync(dev)
        return Result(
            sol,
            e,
            sol.unsqueeze(-2),
            e.unsqueeze(-1),
            perf_counter() - start,
            ready - start,
            0,
            0,
            seed,
            info,
        )
