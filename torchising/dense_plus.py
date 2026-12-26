"""One-call dense CUDA search with an optional reusable problem snapshot."""

from importlib.util import find_spec

import torch

from .dense_stream import DenseStream, Incumbent, dense_best

# replicas, ballistic steps, residual-guided tail steps, maximum greedy flips
PLANS = {
    "fast": (32, 80, 0, 128),
    "balanced": (64, 160, 16, 192),
    "quality": (128, 224, 32, 384),
}


class DensePlus:
    """Prepare once for independent calls on one CUDA stream."""

    def __init__(self, Q, *, h=None, offset=0.0, maximize=False, device="cuda"):
        if type(maximize) is not bool:
            raise ValueError("expected boolean direction")
        dev = torch.device(device)
        if (
            dev.type != "cuda"
            or not torch.cuda.is_available()
            or (dev.index or 0) >= torch.cuda.device_count()
            or not find_spec("triton")
        ):
            raise ValueError("dense_plus requires CUDA SM80+ and Triton")
        self.model = DenseStream(
            Q, h=h, offset=offset, maximize=maximize, device=device, low_latency=True
        )

    @torch.no_grad()
    def _pool(self, seed, plan):
        m = self.model
        r, t, tail, k = plan
        n = m.n
        g = torch.Generator(device=m.device).manual_seed(seed)
        x = torch.empty((r, n), device=m.device, dtype=torch.float16).uniform_(
            -0.1, 0.1, generator=g
        )
        p = torch.empty_like(x, dtype=torch.float32).uniform_(-0.1, 0.1, generator=g)
        # Independent initial phase and amplitude strata in one matrix product.
        p[r // 2 :].mul_(2.0)
        f = torch.empty_like(x)
        grid = ((x.numel() + 255) // 256,)
        for i in range(t):
            torch.mm(x, m.weight, out=f)
            m.advance[grid](x, p, f, m.bias, x.numel(), n, 1.0 - i / t)
        s = (x >= 0).half().mul_(2).sub_(1)
        if tail:
            # Preserve the initial endpoints. Give the least stable half a
            # discrete tail and let the other half continue ballistically.
            torch.mm(s, m.weight, out=f)
            residual = (-(f + m.bias) * s).clamp_min_(0).sum(1)
            discrete = (residual > residual.median())[:, None]
            p.mul_(0.5)
            for _ in range(tail):
                drive = torch.where(discrete, x.sign(), x)
                torch.mm(drive, m.weight, out=f)
                m.advance[grid](x, p, f, m.bias, x.numel(), n, 0.05)
            s = torch.cat((s, (x >= 0).half().mul_(2).sub_(1)))
        z = s @ m.weight
        m.relax[(len(s),)](s, z, m.weight, m.bias, n, 1 << (n - 1).bit_length(), k)
        # Approximate screening within independent groups protects different
        # trajectories from being crowded out by clones of the same winner.
        z = s @ m.weight
        merit = ((z.float() + 2 * m.bias) * s).sum(1)
        groups = 8 if tail else 4
        idx = merit.reshape(groups, -1).topk(2, dim=1).indices
        idx += torch.arange(groups, device=m.device)[:, None] * (len(s) // groups)
        finalists = s.index_select(0, idx.flatten())
        return finalists if m.spin else finalists.add_(1).mul_(0.5)

    def solve(self, *, seed=0, effort="balanced"):
        """Return the host winner of the FP64-verified finalist pool."""
        if (
            type(seed) is not int
            or not 0 <= seed < 2**63
            or not isinstance(effort, str)
            or effort not in PLANS
        ):
            raise ValueError("invalid seed or effort")
        m = self.model
        with torch.cuda.device(m.device), torch.autocast("cuda", enabled=False):
            pool = self._pool(seed, PLANS[effort])
            if m._exact is not None:
                x, key = m._check(pool)
                return Incumbent(x, m._exact.value(key))
            return dense_best(pool, m.objective, m.maximize)


def solve_dense_plus(
    Q, *, h=None, offset=0.0, maximize=False, seed=0, effort="balanced", device="cuda"
) -> Incumbent:
    """Search a single QUBO or, with h supplied, Ising instance.

    Effort controls work, never a deadline. Returns CPU int8 and Python float.
    """
    return DensePlus(Q, h=h, offset=offset, maximize=maximize, device=device).solve(
        seed=seed, effort=effort
    )
