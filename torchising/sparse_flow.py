"""Exact integer binary search by signed switching, conditioning and min-cut."""

import ctypes as C
import hashlib
from functools import cache
from operator import index
from time import perf_counter

import numpy as np
import torch

from . import Result
from .sparse_structure import _inputs, _score


class FlowLimit(RuntimeError):
    """No certified answer within the specified resources."""


def _problem(indices, values, linear, maximize, offset):
    if len(linear) > 100000 or len(values) > 400000:
        raise ValueError("graph too large")
    i, j, w, b, off, sign = _inputs(indices, values, linear, maximize, offset)
    n = len(b)
    keys = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j)
    if (i == j).any() or len(np.unique(keys)) != len(i):
        raise ValueError("self loop or duplicate edge")
    h = hashlib.sha256(f"flow1/{n}/{len(i)}/{off}/{sign}/".encode())
    for a in (i, j, w, b):
        h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
    return i, j, w, b, off, sign, h.hexdigest()


def _parts(i, j, w, n):
    # A maximum-weight spanning forest gives the initial switching signs.
    parent = list(range(n))
    size = [1] * n
    parity = [0] * n

    def root(a):
        bit = 0
        while parent[a] != a:
            bit ^= parity[a]
            a = parent[a]
        return a, bit

    edges = np.flatnonzero(w)
    for k in edges[np.argsort(-np.abs(w[edges]), kind="stable")]:
        a, p = root(int(i[k]))
        z, q = root(int(j[k]))
        if a != z:
            if size[a] < size[z]:
                a, z = z, a
            parent[z] = a
            parity[z] = p ^ q ^ int(w[k] < 0)
            size[a] += size[z]
    groups = {}
    for k in edges:
        groups.setdefault(root(int(i[k]))[0], []).append(k)
    for keys in groups.values():
        nodes = np.unique(np.r_[i[keys], j[keys]])
        a = np.searchsorted(nodes, i[keys]).astype(np.int32)
        z = np.searchsorted(nodes, j[keys]).astype(np.int32)
        g = np.array([root(int(x))[1] for x in nodes], np.int64)
        yield nodes, a, z, w[keys], g


def _cover(a, z, w, g, limit):
    bad = (g[a] ^ g[z]) != (w < 0)
    fixed = []
    while bad.any():
        if len(fixed) >= limit:
            raise FlowLimit("conflict cover limit")
        v = int(np.bincount(np.r_[a[bad], z[bad]]).argmax())
        fixed.append(v)
        bad &= (a != v) & (z != v)
    return fixed


def _plans(i, j, w, b, limit):
    remaining = 1000000
    branches = 16384
    for nodes, a, z, c, g in _parts(i, j, w, len(b)):
        fixed = _cover(a, z, c, g, limit)
        count = 1 << len(fixed)
        remaining -= count * (len(nodes) + len(a))
        branches -= count
        if min(remaining, branches) < 0:
            raise FlowLimit("proof size limit")
        free = np.ones(len(nodes), bool)
        free[fixed] = False
        mask = free[a] & free[z]
        yield nodes, a, z, c, g, fixed, free, a[mask], z[mask], np.abs(c[mask])


def _network(plan, b, branch):
    nodes, a, z, c, g, fixed, free, u, v, caps = plan
    base = g.copy()
    for k, f in enumerate(fixed):
        base[f] = (branch >> k) & 1
    # x=base + d*y. Fixed spins have d=0. Encode h*y_i*y_j
    # as h*y_i minus the cost of cutting the directed arc i -> j.
    d = (1 - 2 * base) * free
    linear = b[nodes]
    constant = _score(a, z, c, linear, base)
    np.add.at(linear, a, c * base[z])
    np.add.at(linear, z, c * base[a])
    linear *= d
    np.add.at(linear, u, caps)
    n = len(nodes)
    ids = np.arange(n, dtype=np.int32)
    pos = linear > 0
    top = constant + int(linear[pos].sum())
    return (
        base,
        d,
        top,
        np.r_[u, np.where(pos, n, ids)],
        np.r_[v, np.where(pos, ids, n + 1)],
        np.r_[caps, np.abs(linear)],
    )


@cache
def _kernel():
    try:
        from . import _flow
    except ImportError as exc:
        raise RuntimeError("rebuild with a C++ compiler") from exc
    fn = C.CDLL(_flow.__file__).flow_cut
    fn.argtypes = [C.c_int] * 2 + [C.c_void_p] * 6
    fn.restype = C.c_int
    return fn


def _cut(n, u, v, cap, budget):
    if (
        u.dtype != np.int32
        or v.dtype != np.int32
        or cap.dtype != np.int64
        or not (u.shape == v.shape == cap.shape)
        or any(not a.flags.c_contiguous for a in (u, v, cap))
    ):
        raise ValueError("invalid native buffers")
    flow = np.empty_like(cap)
    side = np.empty(n, np.uint8)
    rc = _kernel()(
        n + 2, len(u), *(x.ctypes.data for x in (u, v, cap, flow, side, budget))
    )
    if rc > 0:
        raise FlowLimit("flow work limit")
    if rc:
        raise RuntimeError("flow backend failure")
    return side, flow


def solve_sparse_flow(
    indices,
    values,
    *,
    linear,
    maximize=False,
    offset=0,
    max_fixed=8,
    time_limit=None,
    work=50000000,
):
    """Return a Result with a JSON-compatible proof, or raise FlowLimit (soft clock)."""
    start = perf_counter()
    max_fixed = index(max_fixed)
    work = index(work)
    if not 0 <= max_fixed <= 14 or not 0 < work <= 500000000:
        raise ValueError("invalid limits")
    if time_limit is not None and not 0 <= time_limit < float("inf"):
        raise ValueError("invalid time")
    deadline = float("inf") if time_limit is None else start + time_limit

    def check():
        if perf_counter() >= deadline:
            raise FlowLimit("deadline")

    check()
    i, j, w, b, off, sign, digest = _problem(indices, values, linear, maximize, offset)
    x = (b > 0).astype(np.uint8)
    budget = np.array([work], np.int64)
    proof = []
    prep = perf_counter() - start
    clock = perf_counter()
    for plan in _plans(i, j, w, b, max_fixed):
        prep += perf_counter() - clock
        nodes = plan[0]
        best = None
        flows = []
        for branch in range(1 << len(plan[5])):
            check()
            clock = perf_counter()
            base, d, top, u, v, cap = _network(plan, b, branch)
            prep += perf_counter() - clock
            if best is not None and top <= best:
                flows.append(None)
                continue
            side, flow = _cut(len(nodes), u, v, cap, budget)
            value = top - int(flow[u == len(nodes)].sum())
            candidate = base + d * side
            if value != _score(*plan[1:4], b[nodes], candidate):
                raise ArithmeticError("cut mismatch")
            if best is None or value > best:
                best = value
                x[nodes] = candidate
            flows.append(flow.tolist())
        proof.append(flows)
        clock = perf_counter()
    bits = torch.from_numpy(x[None])
    scores = torch.tensor([off + sign * _score(i, j, w, b, x)], dtype=torch.float64)
    meta = {
        "backend": "flow",
        "device": "cpu",
        "maximize": bool(maximize),
        "sha256": digest,
        "flows": proof,
        "optimal": True,
        "work": work - int(budget[0]),
    }
    check()
    return Result(
        bits[0], scores[0], bits, scores, perf_counter() - start, prep, 0, 0, 0, meta
    )


def verify_sparse_flow(result, indices, values, *, linear, maximize=False, offset=0):
    """Check all branch bounds without invoking the optimizer or native extension."""
    i, j, w, b, off, sign, digest = _problem(indices, values, linear, maximize, offset)
    meta = getattr(result, "solver_metadata", None)
    # Closed schema for flow1. In particular, no unbound offset or bounds.
    if (
        type(meta) is not dict
        or meta.keys()
        != {"backend", "device", "sha256", "maximize", "optimal", "work", "flows"}
        or type(meta["backend"]) is not str
        or meta["backend"] != "flow"
        or type(meta["device"]) is not str
        or meta["device"] != "cpu"
        or type(meta["sha256"]) is not str
        or meta["sha256"] != digest
        or meta["optimal"] is not True
        or meta["maximize"] is not bool(maximize)
        or type(meta["work"]) is not int
        or not 0 <= meta["work"] <= 500000000
        or type(meta["flows"]) is not list
    ):
        raise ValueError("wrong proof or problem")
    rows = meta["flows"]
    # Reject malformed views before indexing, comparison or conversion.
    n = len(b)
    for field, shape, dtype in (
        ("best_solution", (n,), torch.uint8),
        ("solutions", (1, n), torch.uint8),
        ("best_energy", (), torch.float64),
        ("energies", (1,), torch.float64),
    ):
        t = getattr(result, field, None)
        if (
            type(t) is not torch.Tensor
            or t.is_nested
            or t.layout != torch.strided
            or t.device.type != "cpu"
            or t.dtype != dtype
            or tuple(t.shape) != shape
            or t.is_neg()
        ):
            raise ValueError(f"invalid {field}")
    if (
        not torch.equal(result.best_solution, result.solutions[0])
        or not torch.equal(result.best_energy, result.energies[0])
        or not torch.isfinite(result.best_energy).item()
    ):
        raise ValueError("inconsistent result")
    x = result.best_solution.detach().numpy()
    if x.max() > 1:
        raise ValueError("invalid assignment")
    isolated = np.ones(len(b), bool)
    count = 0
    edges = 0
    for nodes, a, z, c, g, fixed, free, u, v, caps in _plans(i, j, w, b, 14):
        if not isolated[nodes].all():
            raise ValueError("component overlap")
        if ((c * (1 - 2 * g[a]) * (1 - 2 * g[z]) < 0) & free[a] & free[z]).any():
            raise ValueError("uncovered edge")
        edges += len(c)
        isolated[nodes] = False
        if (
            count >= len(rows)
            or type(rows[count]) is not list
            or len(rows[count]) != 1 << len(fixed)
        ):
            raise ValueError("incomplete branches")
        target = _score(a, z, c, b[nodes], x[nodes])
        for mask, row in enumerate(rows[count]):
            # Independent expansion: compute each singleton difference from
            # its two original endpoint values, then charge outgoing arcs.
            y = g.copy()
            for k, f in enumerate(fixed):
                y[f] = (mask >> k) & 1
            delta = 1 - 2 * y
            h = b[nodes] * delta
            np.add.at(h, z, c * y[a] * delta[z])
            np.add.at(h, a, c * y[z] * delta[a])
            h[~free] = 0
            weights = c[free[a] & free[z]] * delta[u] * delta[v]
            if (weights < 0).any():
                raise ValueError("uncovered conflict")
            np.add.at(h, u, weights)
            bound = _score(a, z, c, b[nodes], y) + int(h.clip(min=0).sum())
            if row is not None:
                if (
                    type(row) is not list
                    or len(row) != len(u) + len(nodes)
                    or any(type(t) is not int or not 0 <= t <= 2**50 for t in row)
                ):
                    raise ValueError("invalid flow")
                flow = np.asarray(row, np.int64)
                pair, term = flow[: len(u)], flow[len(u) :]
                if (pair > weights).any() or (term > np.abs(h)).any():
                    raise ValueError("capacity")
                balance = np.where(h > 0, term, -term)
                np.add.at(balance, u, -pair)
                np.add.at(balance, v, pair)
                if balance.any():
                    raise ValueError("conservation")
                bound -= int(term[h > 0].sum())
            if bound > target:
                raise ValueError("unproved branch")
        count += 1
    total = off + sign * _score(i, j, w, b, x)
    if (
        edges != np.count_nonzero(w)
        or count != len(rows)
        or (b[isolated] * x[isolated] != b[isolated].clip(min=0)).any()
        or total != result.best_energy.item()
    ):
        raise ValueError("invalid proof")
    return total
