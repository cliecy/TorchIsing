"""Run python -m examples.qubo_proof from the source root."""

from dataclasses import dataclass

import numpy as np

from examples import qubo_blocks
from tools.cube import exact
from torchising.cut_blocks import BlockLimit, CutProof, _blocks, _problem


@dataclass(frozen=True)
class Answer:
    route: str
    bits: bytes
    value: int
    proof: CutProof | exact.Proof


def _input(indices, values, linear, maximize, offset):
    # Keep the same bounded, repeatable input across attempts and replay.
    def vector(a, cap):
        if (
            type(a) not in (tuple, list, range, np.ndarray)
            or (type(a) is np.ndarray and a.ndim != 1)
            or len(a) > cap
        ):
            raise ValueError("expected bounded vector")
        return tuple(a)

    if type(indices) not in (tuple, list) or len(indices) != 2:
        raise ValueError("expected endpoint pair")
    return {
        "indices": tuple(vector(a, 20000) for a in indices),
        "values": vector(values, 20000),
        "linear": vector(linear, 2047),
        "maximize": maximize,
        "offset": offset,
    }


def _check_cube_blocks(data):
    # A small graph fits automatically. Otherwise check every reduced block
    # before loading native code, even if the oversized block is last.
    if len(data["linear"]) + 1 <= 30:
        return
    args, *_ = qubo_blocks._reduce(**data)
    _, edges, _, _ = _problem(**args)
    for block in _blocks(edges):
        if len({v for edge in block for v in edge}) > 30:
            raise BlockLimit("cube requires at most 30 vertices per reduced block")


def solve(indices, values, *, linear, maximize=False, offset=0):
    """Return a verified integer Answer. A refusal never returns an incumbent."""
    data = _input(indices, values, linear, maximize, offset)
    try:
        proof = qubo_blocks.solve_qubo(**data)
    except BlockLimit:
        _check_cube_blocks(data)
        # Submit the entire instance once so all blocks share one budget.
        proof = exact.solve_qubo(**data)
        route, engine = "cube", exact
    else:
        route, engine = "blocks", qubo_blocks
    value, bits = engine.verify_qubo(proof, **data)
    return Answer(route, bits, value, proof)


def verify(answer, indices, values, *, linear, maximize=False, offset=0):
    """Replay the named proof against the receiver's original QUBO."""
    if (
        type(answer) is not Answer
        or type(answer.route) is not str
        or type(answer.bits) is not bytes
        or type(answer.value) is not int
    ):
        raise ValueError("invalid answer")
    data = _input(indices, values, linear, maximize, offset)
    if answer.route == "blocks":
        engine = qubo_blocks
    elif answer.route == "cube":
        _check_cube_blocks(data)
        engine = exact
    else:
        raise ValueError("invalid route")
    value, bits = engine.verify_qubo(answer.proof, **data)
    if bits != answer.bits or value != answer.value:
        raise ValueError("inconsistent solution")
    return value, bits


if __name__ == "__main__":
    q = {
        "indices": ([0, 1], [1, 2]),
        "values": [-7, 4],
        "linear": [1, 1, -3],
        "offset": 2,
    }
    result = solve(**q)
    score, x = verify(result, **q)
    print(result.route, score, list(x))
