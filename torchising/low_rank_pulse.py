"""Opt-in fixed-factor minimization with selective disjoint compensation."""

from ._flux_stream import Blocked
from .low_rank_edge import Edge


class Pulse(Blocked, Edge):
    """Reuse immutable fields, keeping Flux's cheap path outside soft boundaries."""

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
