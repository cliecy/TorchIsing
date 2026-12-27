"""Small dense cut blocks. Explicit CPU-only experiment, no default dispatch."""

import ctypes as C
from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path
import numpy as np
from torchising.cut_blocks import _blocks, _problem, BlockLimit
from examples.qubo_blocks import _reduce

MAX_TREE = 500000
MAX_WORK = 8000000


@dataclass(frozen=True)
class Proof:
    bits: bytes
    value: int
    tree: bytes
    binding: str


@cache
def _lib():
    lib = C.CDLL(str(Path(__file__).with_name("core.so")))
    i, p = C.c_int, C.c_void_p
    lib.produce.argtypes = [i, p, p, i, p, p]
    lib.check.argtypes = [i, p, C.c_char_p, i, p, C.c_int64]
    return lib


def _binding(digest, bits, value, tree):
    return hashlib.sha256(f"{digest}/{value}/".encode() + bits + tree).hexdigest()


def _vectors(indices, values, linear=None):
    def check(a, cap):
        if (
            type(a) not in (tuple, list, range, np.ndarray)
            or (type(a) == np.ndarray and a.ndim != 1)
            or len(a) > cap
        ):
            raise ValueError("bounded one-dimensional sequences required")

    check(indices, 2)
    if len(indices) != 2:
        raise ValueError("endpoint pair")
    for a in (*indices, values):
        check(a, 20000)
    if linear is not None:
        check(linear, 2047)


def _run(n, indices, weights, maximize, offset, proof, limit):
    _vectors(indices, weights)
    raw, edges, digest, sign = _problem(n, indices, weights, maximize, offset)
    if type(limit) != int or not 1 <= limit <= MAX_WORK:
        raise ValueError("work limit")
    fuel = C.c_int(limit)
    reading = proof is not None
    if reading:
        if (
            type(proof) != Proof
            or type(proof.bits) != bytes
            or len(proof.bits) != n
            or any(b > 1 for b in proof.bits)
            or type(proof.value) != int
            or abs(proof.value) > 2**50
            or type(proof.tree) != bytes
            or len(proof.tree) > MAX_TREE
            or type(proof.binding) != str
            or proof.binding != _binding(digest, proof.bits, proof.value, proof.tree)
        ):
            raise ValueError("bad proof")
        bits = proof.bits
        pos = 0
    else:
        links = [[] for _ in range(n)]
        buf = bytearray(MAX_TREE)
        pos = 0
    blocks = _blocks(edges)
    if sum(map(len, blocks)) != len(edges) or {
        e for block in blocks for e in block
    } != set(edges):
        raise ValueError("partition")
    for block in blocks:
        degree = {}
        for a, b in block:
            for z in (a, b):
                degree[z] = degree.get(z, 0) + abs(edges[a, b])
        order = sorted(degree, key=lambda z: (-degree[z], z))
        m = len(order)
        if m > 30:
            raise BlockLimit("block too large")
        rank = {a: k for k, a in enumerate(order)}
        w = np.zeros((m, m), np.int64)
        for a, b in block:
            w[rank[a], rank[b]] = w[rank[b], rank[a]] = edges[a, b]
        if reading:
            size = int.from_bytes(proof.tree[pos : pos + 4], "little")
            pos += 4
            if not 0 < size <= len(proof.tree) - pos:
                raise ValueError("frame")
            score = sum(edges[a, b] * (bits[a] ^ bits[b]) for a, b in block)
            if not _lib().check(
                m,
                w.ctypes.data,
                proof.tree[pos : pos + size],
                size,
                C.byref(fuel),
                score,
            ):
                raise ValueError("incomplete bound")
        else:
            if pos + 4 >= MAX_TREE:
                raise BlockLimit("tree")
            mask = C.c_uint()
            size = _lib().produce(
                m,
                w.ctypes.data,
                C.byref(C.c_char.from_buffer(buf, pos + 4)),
                MAX_TREE - pos - 4,
                C.byref(fuel),
                C.byref(mask),
            )
            if size <= 0:
                raise BlockLimit("work or tree")
            buf[pos : pos + 4] = size.to_bytes(4, "little")
            pos += 4
            for a, b in block:
                t = ((mask.value >> rank[a]) ^ (mask.value >> rank[b])) & 1
                links[a].append((b, t))
                links[b].append((a, t))
        pos += size
    if not reading:
        x = [-1] * n
        for root in range(n):
            if x[root] >= 0:
                continue
            x[root] = 0
            stack = [root]
            while stack:
                a = stack.pop()
                for b, t in links[a]:
                    if x[b] < 0:
                        x[b] = x[a] ^ t
                        stack.append(b)
                    elif x[b] != x[a] ^ t:
                        raise ArithmeticError("inconsistent phases")
        bits = bytes(x)
    value = offset + sum(w * (bits[a] ^ bits[b]) for a, b, w in raw)
    if reading:
        if pos != len(proof.tree) or proof.value != value:
            raise ValueError("trailing bytes or wrong score")
        return value
    tree = bytes(buf[:pos])
    return Proof(bits, value, tree, _binding(digest, bits, value, tree))


def solve(n, indices, weights, *, maximize=True, offset=0, limit=MAX_WORK):
    return _run(n, indices, weights, maximize, offset, None, limit)


def verify(proof, n, indices, weights, *, maximize=True, offset=0):
    if type(proof) != Proof:
        raise ValueError("missing proof")
    return _run(n, indices, weights, maximize, offset, proof, MAX_WORK)


def solve_qubo(indices, values, *, linear, maximize=False, offset=0):
    _vectors(indices, values, linear)
    args, *_ = _reduce(indices, values, linear, maximize, offset)
    return solve(**args)


def verify_qubo(proof, indices, values, *, linear, maximize=False, offset=0):
    _vectors(indices, values, linear)
    args, b, raw, off = _reduce(indices, values, linear, maximize, offset)
    doubled = verify(proof, **args)
    x = bytes(t ^ proof.bits[-1] for t in proof.bits[:-1])
    value = (
        off
        + sum(c * t for c, t in zip(b, x, strict=True))
        + sum(c * x[a] * x[z] for a, z, c in raw)
    )
    if doubled != 2 * value:
        raise ValueError("wrong reduction")
    return value, x
