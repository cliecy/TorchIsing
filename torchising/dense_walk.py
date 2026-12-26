"""Short tabu continuations of stabilized dense search."""

import torch
from .dense_ramp import DenseRamp
from ._dense_exact import ExactDense
from .dense_stream import Incumbent


class DenseWalk(DenseRamp):
    """Independent runs on a snapshot. Search fields approximate, scoring unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from ._walk_kernel import walk

        self.kernel = walk
        m = self.model
        if m.n < 2048:
            screen = m._exact
            screen.exact = ExactDense(screen.matrix, screen.field, screen.offset)

    @torch.no_grad()
    def _walk(self, x, seed, moves):
        m = self.model
        s = x.to(m.device, torch.float16)
        if not m.spin:
            s = s * 2 - 1
        s = s.expand(32, -1).clone(memory_format=torch.contiguous_format)
        g = torch.Generator(device=m.device).manual_seed(seed)
        noise = torch.rand(s.shape, generator=g, device=m.device)
        self.kernel[(len(s),)](
            s,
            s @ m.weight,
            m.weight,
            m.bias,
            noise,
            m.n,
            1 << (m.n - 1).bit_length(),
            moves,
        )
        return s if m.spin else (s + 1) / 2

    def checkpoints(self, *, seed=0, effort="short"):
        if (
            type(seed) is not int
            or not 0 <= seed < 2**63
            or effort not in ("short", "middle", "long")
        ):
            raise ValueError("invalid seed or effort")
        m = self.model
        best = None
        i = 0
        while True:
            with torch.cuda.device(m.device), torch.autocast("cuda", enabled=False):
                if i == 0 and effort != "long":
                    pool = m._sample(
                        seed,
                        (32, 96 if effort == "short" else 160, 192),
                        spring_power=self._power,
                    )
                elif i % 2:
                    pool = self._walk(
                        best.best_solution,
                        seed + i,
                        192 if effort == "middle" and i == 1 else 384,
                    )
                else:
                    pool = m._sample(seed + i, (64, 288, 384))
                best = m._check(pool, best)
                value = m._exact.value(best.best_energy)
            yield Incumbent(best.best_solution.clone(), value)
            i += 1
