"""Opt-in fixed-factor minimization with selective disjoint compensation."""

from fractions import Fraction

from ._flux_stream import Blocked, StreamingAudit
from .low_rank_edge import Edge


class _PulseAudit(StreamingAudit):
    def __init__(self, v, compiled=False):
        super().__init__(v, compiled)
        self._check_norm(v)

    def _check_norm(self, v):
        # Flux checks proposal norms in float32. Here the stored half-norm
        # uses double with <=32 squares and additions. Resolve the rounding
        # band exactly, including tiny components lost by squaring.
        limit = 2**19
        if self.diag.amax() >= limit * (1 - 2**-44):
            for rows, norms in zip(v.flatten(0, 1).split(4096), self.diag.flatten().split(4096)):
                for row in rows[norms >= limit * (1 - 2**-44)].tolist():
                    if sum(Fraction(x)**2 for x in row) > 2**20:
                        raise ValueError("oversized factors")


class Pulse(Blocked, Edge):
    """Reuse immutable fields, keeping Flux's cheap path outside soft boundaries."""

    _audit_type = _PulseAudit
    _soft_only = True
    _secondary_steps = 32
    _center_field = None

    def _field(self, y):
        # Both objects are immutable for their lifetime. Only the previous
        # committed region can supply a cached unshifted price projection.
        if y is self._center:
            if self._center_field is None:
                self._center_field = super()._field(y)
            return self._center_field
        if self._state is not None:
            previous = self._state[1]
            if y is previous.price:
                return previous.field
        return super()._field(y)

    def _solve(self, *args):
        ans = super()._solve(*args)
        ans.solver_metadata["strategy"] = "pulse"
        return ans
