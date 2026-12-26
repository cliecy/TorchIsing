"""Opt-in stabilized ramps with mode-dependent spring release."""

import torch

from ._dense_exact import ExactDense, _units, _BLOCK
from .dense_anytime import DenseAnytime
from .dense_stream import Incumbent


class DenseRamp(DenseAnytime):
    """Reuse a snapshot, with independent searches on each call to checkpoints."""

    def __init__(self, Q, *, h=None, offset=0.0, maximize=False, device="cuda"):
        super().__init__(
            Q,
            h=h,
            offset=offset,
            maximize=maximize,
            device=device,
            stabilize=True,
            selective=True,
        )
        screen = self.model._exact
        screen.exact = _RelinkExact(screen.matrix, screen.field, screen.offset)

        # Keep the detected negative-mode cap below four after scaling.
        # Rescale force and spring together (a larger integration step).
        m = self.model
        self._power = 1.3 if hasattr(m, "_spring_scale") else 0.65
        gain = 1.18
        m.weight.mul_(gain)
        m.bias.mul_(gain)
        m._spring_scale = gain * getattr(m, "_spring_scale", 1.0)

    def checkpoints(self, *, seed=0, short=False):
        """Use short=True for a cheaper first answer. No deadline is guaranteed."""
        if type(short) is not bool or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("invalid short or seed")
        m = self.model
        best = None
        i = 0
        while True:
            with torch.cuda.device(m.device), torch.autocast("cuda", enabled=False):
                if i == 0 and short:
                    pool = m._sample(seed, (32, 96, 192), spring_power=self._power)
                elif (i + int(short)) % 2:
                    pool = self._neighbors(best.best_solution, seed + i)
                else:
                    pool = m._sample(seed + i, (64, 288 if i == 0 else 240, 384))
                best = m._check(pool, best)
                value = m._exact.value(best.best_energy)
            yield Incumbent(best.best_solution.clone(), value)
            i += 1


class _RelinkExact(ExactDense):
    """For close finalists, score only changed rows and remaining changed columns."""

    def _score(self, candidates, active=None):
        if active is not None or len(candidates) < 2:
            return super()._score(candidates, active)
        bits = candidates.cpu()
        if (
            bits.ndim != 2
            or bits.shape[1] != self.n
            or bits.is_complex()
            or not ((bits == 1) | (bits == (-1 if self.field is not None else 0))).all()
        ):
            raise ValueError("invalid candidate")
        bits = bits.to(torch.int8)
        x = bits.numpy()
        diff = x[1:] != x[0]
        if diff.sum() * 8 > self.n:
            return super()._score(bits)
        _, totals = super()._score(bits[:1])
        for mask, candidate in zip(diff, x[1:]):
            changed = mask.nonzero()[0]
            if not len(changed):
                totals.append(totals[0])
                continue
            delta = 0
            if self.field is not None:
                h = self.field.detach().cpu().numpy()
                delta = _units(h * candidate) - _units(h * x[0])
            step = _BLOCK // self.n
            for start in range(0, len(changed), step):
                ids = changed[start : start + step]
                ix = torch.as_tensor(ids, device=self.matrix.device)
                rows = self.matrix.index_select(0, ix).detach().cpu().numpy()
                cols = self.matrix.T.index_select(0, ix).detach().cpu().numpy()
                cols[:, mask] = 0
                for block in (rows, cols):
                    delta += _units(block * candidate[ids, None] * candidate)
                    delta -= _units(block * x[0, ids, None] * x[0])
            totals.append(totals[0] + delta)
        return bits, totals
