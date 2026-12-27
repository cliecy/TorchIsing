"""Opt-in exact signed integer cut, without fields. No native extension."""

from dataclasses import dataclass
import hashlib
import numpy as np


class BlockLimit(RuntimeError):
    """No proof within the planning or table limits."""


@dataclass(frozen=True)
class CutProof:
    digest: str
    bits: bytes
    value: int
    # Per block: anchor, optional second pin (-1 if absent), remaining order.
    orders: tuple


def _problem(n, indices, weights, maximize, offset):
    if type(n) is not int or not 0 <= n <= 2048 or type(maximize) is not bool:
        raise ValueError("size or direction")
    if type(offset) is not int or abs(offset) > 2**50:
        raise ValueError("offset")
    i, j = indices
    m = len(weights)
    if m > 20000 or len(i) != m or len(j) != m:
        raise ValueError("edge count")

    def number(a):
        if type(a) is not int and not (
            isinstance(a, np.integer) and a.dtype.kind in "iu"
        ):
            raise ValueError("integer required")
        return int(a)

    sign = 1 if maximize else -1
    raw = []
    edges = {}
    mass = abs(offset)
    for a, b, w in zip(i, j, weights, strict=True):
        a, b, w = map(number, (a, b, w))
        if len(raw) >= m:
            raise ValueError("length mismatch")
        mass += abs(w)
        if not (0 <= a < n and 0 <= b < n and mass <= 2**50):
            raise ValueError("endpoint or mass")
        raw.append((a, b, w))
        if a != b:
            key = min(a, b), max(a, b)
            edges[key] = edges.get(key, 0) + sign * w
    if len(raw) != m:
        raise ValueError("length mismatch")
    digest = hashlib.sha256(repr((n, raw, maximize, offset)).encode()).hexdigest()
    return raw, {k: v for k, v in edges.items() if v}, digest, sign


def _blocks(edges):
    import networkx as nx

    graph = nx.Graph()
    graph.add_edges_from(edges)
    # Sort the edge partitions so replay is independent of DFS order.
    return sorted(
        tuple(sorted((min(a, b), max(a, b)) for a, b in block))
        for block in nx.biconnected_component_edges(graph)
    )


def _plan(adj, fixed, fill, fuel):
    graph = {v: adj[v] - fixed for v in adj if v not in fixed}
    order = []
    cost = 0
    width = 0
    while graph:
        fuel[0] -= len(graph)
        if fuel[0] < 0:
            raise BlockLimit("ordering budget")
        d = min(map(len, graph.values()))
        if d > 18:
            return None
        cand = [v for v in graph if len(graph[v]) <= min(18, d + 2 if fill else d)]
        if fill:

            def key(v):
                s = graph[v]
                return sum(len(s - graph[z]) - 1 for z in s), len(s), v

            v = min(cand[:32], key=key)
        else:
            v = cand[0]
        nb = graph.pop(v)
        width = max(width, len(nb))
        cost += 1 << len(nb)
        if cost > 4000000:
            return None
        order.append(v)
        for u in nb:
            graph[u].update(nb)
            graph[u].difference_update((v, u))
    return width, cost, tuple(order)


def _choose(block, fuel):
    adj = {}
    for a, b in block:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    high = sorted(adj, key=lambda a: (-len(adj[a]), a))
    for pin in (-1, high[1]):
        plans = []
        for anchor in dict.fromkeys([high[0], min(adj)]):
            if anchor == pin:
                continue
            for fill in (False, True):
                sol = _plan(adj, {anchor, pin}, fill, fuel)
                if sol:
                    plans.append((*sol, anchor))
                if sol and sol[0] <= 3:
                    break
            if plans and plans[-1][0] <= 3:
                break
        if plans:
            _, _, order, anchor = min(plans)
            return anchor, pin, order
    raise BlockLimit("width or entries")


def _eliminate(block, edges, order, fixed, budget, replay):
    rank = {v: k for k, v in enumerate(order)}
    buckets = {v: [] for v in order}
    constant = 0
    for a, b in block:
        w = edges[a, b]
        if a in fixed and b in fixed:
            constant += w * (fixed[a] ^ fixed[b])
            continue
        if a in fixed:
            b, a = a, b
        if b in fixed:
            ids = (a,)
            val = [w, 0] if fixed[b] else [0, w]
        else:
            ids = tuple(sorted((a, b), key=rank.get))
            val = [0, w, w, 0]
        buckets[ids[0]].append((ids, np.array(val, np.int64)))
    live = sum(arr.nbytes for bucket in buckets.values() for _, arr in bucket)
    trace = []
    for v in order:
        factors = buckets.pop(v)
        scope = sorted({v}.union(*(f[0] for f in factors)), key=rank.get)
        d = len(scope) - 1
        if d > 18:
            raise BlockLimit("width")
        size = 1 << d
        budget[0] -= size
        budget[1] -= size * (1 + sum(len(ids) for ids, _ in factors))
        if min(budget) < 0:
            raise BlockLimit("table budget")
        # Simultaneous payload of input factors, prior decisions and
        # workspace (including vectorized replay indices and temporaries).
        if live + size * 96 > 48 * 1024**2:
            raise BlockLimit("live array budget")
        live += (8 if d else 0) * size + (0 if replay else size)
        live -= sum(arr.nbytes for _, arr in factors)
        if replay:
            # Flat masks, first variable is the low bit. No traceback.
            masks = np.arange(2 * size, dtype=np.int32)
            val = np.zeros(2 * size, np.int64)
            for ids, arr in factors:
                idx = np.zeros_like(masks)
                for k, u in enumerate(ids):
                    idx |= ((masks >> scope.index(u)) & 1) << k
                val += arr[idx]
            message = np.maximum(val[::2], val[1::2])
        else:
            table = np.zeros((2,) * (d + 1), np.int64)
            for ids, arr in factors:
                table += arr.reshape(tuple(2 if z in ids else 1 for z in scope))
            trace.append((v, scope[1:], table[1] > table[0]))
            message = np.maximum(table[0], table[1])
        if d:
            buckets[scope[1]].append((scope[1:], message))
        else:
            constant += int(message.item())
    bits = dict(fixed)
    for v, rest, choice in reversed(trace):
        bits[v] = int(choice[tuple(bits[u] for u in rest)])
    return constant, bits


def _evaluate(block, edges, plan, budget, replay):
    vertices = {a for e in block for a in e}
    if type(plan) != tuple or len(plan) != 3:
        raise ValueError("plan")
    a, p, order = plan
    if (
        type(a) != int
        or type(p) != int
        or type(order) != tuple
        or len(order) > len(vertices)
        or any(type(v) != int for v in order)
        or a not in vertices
        or p == a
        or (p != -1 and p not in vertices)
        or sorted(order) != sorted(vertices - {a, p})
    ):
        raise ValueError("coverage")
    cases = [{a: 0}] if p == -1 else [{a: 0, p: k} for k in (0, 1)]
    return max(
        (_eliminate(block, edges, order, f, budget, replay) for f in cases),
        key=lambda r: r[0],
    )


def solve_cut_blocks(n, indices, weights, *, maximize=True, offset=0):
    """Return CutProof or raise BlockLimit. See verify_cut_blocks."""
    raw, edges, digest, sign = _problem(n, indices, weights, maximize, offset)
    budget = [4000000, 80000000]
    fuel = [6000000]
    orders = []
    links = [[] for _ in range(n)]
    total = 0
    for block in _blocks(edges):
        plan = _choose(block, fuel)
        orders.append(plan)
        bound, local = _evaluate(block, edges, plan, budget, False)
        total += bound
        for a, b in block:
            t = local[a] ^ local[b]
            links[a].append((b, t))
            links[b].append((a, t))
    bits = [-1] * n
    for v in range(n):
        if bits[v] >= 0:
            continue
        stack = [v]
        bits[v] = 0
        while stack:
            a = stack.pop()
            for b, t in links[a]:
                if bits[b] < 0:
                    bits[b] = bits[a] ^ t
                    stack.append(b)
    value = offset + sum(w * (bits[a] ^ bits[b]) for a, b, w in raw)
    if value != offset + sign * total:
        raise ArithmeticError("inconsistent reconstruction")
    return CutProof(digest, bytes(bits), value, tuple(orders))


def verify_cut_blocks(proof, n, indices, weights, *, maximize=True, offset=0):
    """Recompute the bound and witness score. No trust in producer's order."""
    raw, edges, digest, sign = _problem(n, indices, weights, maximize, offset)
    if (
        type(proof) != CutProof
        or type(proof.digest) != str
        or proof.digest != digest
        or type(proof.bits) != bytes
        or len(proof.bits) != n
        or any(x > 1 for x in proof.bits)
        or type(proof.value) != int
        or type(proof.orders) != tuple
    ):
        raise ValueError("invalid certificate")
    blocks = _blocks(edges)
    if (
        len(proof.orders) != len(blocks)
        or {e for b in blocks for e in b} != set(edges)
        or sum(map(len, blocks)) != len(edges)
    ):
        raise ValueError("partition")
    budget = [4000000, 80000000]
    total = sum(
        _evaluate(b, edges, p, budget, True)[0] for b, p in zip(blocks, proof.orders)
    )
    score = offset + sum(w * (proof.bits[a] ^ proof.bits[b]) for a, b, w in raw)
    if score != proof.value or score != offset + sign * total:
        raise ValueError("gap")
    return score
