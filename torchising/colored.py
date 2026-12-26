"""Independent-set updates for bounded-degree graphs.

Coefficients, annealing and the returned energies are FP32 on every device.
Integers above 2**24 and most decimal fractions are rounded before scoring.
Rescore ``solutions`` with the original FP64 coefficients when that matters.
"""

from time import perf_counter
import numpy as np
import torch
from . import Result
from .dispatch import sync


def partition(n, i, j, v):
    neighbors = [[] for _ in range(n)]
    for a, b, w in zip(i.tolist(), j.tolist(), v.tolist()):
        neighbors[a].append((b, w))
        neighbors[b].append((a, w))
    degree = max(map(len, neighbors))
    if degree > 128:
        raise ValueError(
            "colored backend supports degree <=128. Use CPU CSR for higher degrees."
        )
    colors = [-1] * n
    groups = []
    for a, row in enumerate(neighbors):
        used = {colors[b] for b, _ in row}
        c = 0
        while c in used:
            c += 1
        if c == len(groups):
            groups.append([])
        colors[a] = c
        groups[c].append(a)
    for nodes in groups:
        width = max(1, max(len(neighbors[a]) for a in nodes))
        idx = np.zeros((len(nodes), width), np.int64)
        weights = np.zeros_like(idx, dtype=np.float32)
        for k, a in enumerate(nodes):
            for p, (b, w) in enumerate(neighbors[a]):
                idx[k, p] = b
                weights[k, p] = w
        yield np.asarray(nodes), idx, weights


@torch.no_grad()
def colored(i, j, v, b, r, t, seed, maximize, offset, start, dev):
    n = len(b)

    def tensor(a):
        return torch.as_tensor(a, device=dev)

    linear = tensor(b.astype(np.float32))
    groups = []
    for nodes, idx, val in partition(n, i, j, v):
        nodes = tensor(nodes)
        groups.append((nodes, tensor(idx), tensor(val), linear[nodes]))
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(2, (r, n), dtype=torch.float32, generator=generator).to(dev)
    noise = torch.rand((t, r, n), generator=generator).to(dev)
    sign = 1 if maximize else -1
    scale = float(np.linalg.norm(v) / np.sqrt(2 * n))
    best = x.clone()
    high = torch.zeros(r, device=dev)
    score = high.clone()
    counts = torch.zeros(r, dtype=torch.int64, device=dev)
    sync(dev)
    prep = perf_counter() - start
    for step in range(t):
        temp = scale * max(0.0, 0.48 - 0.54 * step / t)
        pos = 0
        for nodes, idx, val, bias in groups:
            # No two vertices in this color share an edge.
            d = 1 - 2 * x[:, nodes]
            gain = sign * d * (bias + (x[:, idx] * val).sum(-1))
            accept = gain > 0
            if temp > 0:
                u = noise[step, :, pos : pos + len(nodes)]
                accept = accept | (u < (gain / temp).clamp_max(0).exp())
            pos += len(nodes)
            x[:, nodes] += d * accept
            counts += accept.sum(-1)
            score += (gain * accept).sum(-1)
        best = torch.where((score > high)[:, None], x, best)
        high = torch.maximum(score, high)
    edge_i = tensor(i.astype(np.int64))
    edge_j = tensor(j.astype(np.int64))
    scores = (
        (best * linear).sum(-1)
        + (best[:, edge_i] * best[:, edge_j] * tensor(v.astype(np.float32))).sum(-1)
        + float(offset)
    )
    if offset:
        # Preserve colored's FP32 output and ordinary score path. When the
        # offset cancels the subtotal, sum original terms before rounding.
        from ._sparse_score import selected_sum

        mass = np.abs(b).sum() + np.abs(v).sum() + abs(float(offset))
        risk = ~scores.isfinite() | (scores.abs() <= mass / 8)
        for row in risk.nonzero().flatten().tolist():
            value = selected_sum(i, j, v, b, best[row].cpu().numpy(), float(offset))
            scores[row] = value
    scores, order = scores.sort(descending=maximize)
    ans = best[order]
    count = int(counts.sum())
    sync(dev)
    return Result(
        ans[0],
        scores[0],
        ans,
        scores,
        perf_counter() - start,
        prep,
        count,
        r * n * t,
        seed,
        dict(device=str(dev), backend="colored", colors=len(groups), maximize=maximize),
    )
