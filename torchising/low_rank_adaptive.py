"""Opt-in row-wise FM optimization. No shared cache or benchmark inputs."""

from importlib.util import find_spec
from time import perf_counter

import numpy as np
import torch

from .low_rank_active import _scores, solve_low_rank_active
from .low_rank_fit import curvature_candidates
from .recommend import Answer, _cuda_problem, _real, solve
from .verification import _candidates, _offset_scores

_REASONS = {
    "guard": "degenerate, unsafe scale or unsupported geometry",
    "walk": "diffuse high rank and small spin field",
    "aligned": "diffuse spectrum with aligned columns and small spin field",
    "active": "diffuse spectrum with measurable spin field",
    "radial": "dispersed row lengths with moderate linear costs",
    "tail": "diffuse low rank and small spin field",
    "curvature": "general linear or anisotropic geometry",
}


def _routes(v, w, gpu):
    """Do not let one nearly redundant column veto an otherwise diffuse walk."""
    _, n, k = v.shape
    diag = v.square().sum(2)
    q = diag.mean(1)
    total = v.sum(1)
    field = w + 0.5 * ((v @ total.unsqueeze(2)).squeeze(2) - diag)
    eta = field.square().mean(1).sqrt() / q
    gram = (v.mT @ v) / (q * n)[:, None, None]
    spread = 1 / (k * gram.square().sum((1, 2)))
    mass = gram.diagonal(dim1=1, dim2=2)
    cross = gram.square()
    cross.diagonal(dim1=1, dim2=2).zero_()
    correlated = (cross > 0.25 * mass[:, :, None] * mass[:, None]).any((1, 2))
    energy = diag / q[:, None]
    radial = energy.square().mean(1)
    distinct = (v.sum(-1).abs().sort(1).values.diff(dim=1) > 0).all(1)
    safe = (
        distinct
        & (q >= 2**-16)
        & (q <= 2**16)
        & (energy.amax(1) < 56)
        & (w.abs().amax(1) < q * 1e5)
    )
    wide = safe & (spread > 0.72) & (total.square().sum(1) < 0.02 * q * n * n)
    flags = torch.stack(
        (
            safe,
            wide,
            correlated,
            eta <= 0.002,
            eta <= 0.05,
            radial >= 2.5,
            w.square().mean(1).sqrt() <= 2.5 * q,
        ),
        1,
    )
    plan = []
    for valid, diffuse, aligned, weak, near, tail, moderate in flags.tolist():
        if not valid:
            plan.append("guard")
        elif gpu and diffuse and weak:
            plan.append("aligned" if aligned else "walk")
        elif gpu and diffuse and near:
            plan.append("active")
        elif gpu and diffuse and tail and moderate:
            plan.append("radial")
        elif not gpu and diffuse and weak and k <= 16:
            plan.append("tail")
        elif k <= 32:
            plan.append("curvature")
        else:
            plan.append("guard")
    return plan, q, field


def _short_moves(a, field, bits):
    """Correct a small residual using the shortest available increments."""
    v = a.detach().numpy()
    f = field.detach().numpy()
    s = 2 * bits.numpy().astype("d") - 1
    z = s @ v
    h = s @ f
    d = np.einsum("ij,ij->i", v, v)
    idx = np.argpartition(d, 192)[:192]
    u = s[idx].copy()
    best = u.copy()
    sign = -1 if h > 0 else 1
    value = z @ z - 4 * abs(h)
    d, v, f = d[idx], v[idx], f[idx]
    release = np.zeros(len(u), int)
    for t in range(128):
        gain = (v @ z) * u - d + np.abs(h - 2 * f * u) - abs(h)
        gain[release > t] = -np.inf
        i = gain.argmax()
        z -= 2 * u[i] * v[i]
        h -= 2 * u[i] * f[i]
        release[i] = t + 5
        u[i] *= -1
        new = z @ z - 4 * abs(h)
        if new < value:
            best = u.copy()
            value, sign = new, -1 if h > 0 else 1
    s[idx] = best
    return torch.from_numpy(sign * s > 0)


def _repair(v, field, x, seed):
    """Explore perturbations concentrated on weakly constrained coordinates."""
    import triton

    from ._high_rank_walk import _move

    b, n, k = v.shape
    r = 48
    gen = torch.Generator(device=v.device).manual_seed(seed)
    d = v.square().sum(2)
    a = 2 * x - 1
    f = 2 * field
    loss = d - (((a[:, None] @ v) @ v.mT).squeeze(1) + f) * a
    prob = 0.12 * torch.exp(-loss.clamp_min(0) / (0.2 * d.mean(1)[:, None]))
    mask = (
        torch.rand((b, r, n), device=v.device, generator=gen, dtype=v.dtype)
        < prob[:, None]
    )
    mask[:, 0] = False
    s = torch.where(mask, -a[:, None], a[:, None]).contiguous()
    best = v.new_full((b, r), torch.inf)
    sol = torch.empty_like(s)
    z = s @ v
    for t in range(80):
        if t and t % 32 == 0:
            z = s.sign() @ v
        _move[(b * r,)](
            s,
            z,
            f,
            v,
            d,
            z @ v.mT,
            best,
            sol,
            t,
            n,
            k,
            r,
            triton.next_power_of_2(n),
            triton.next_power_of_2(k),
            4,
            num_warps=4,
            enable_fp_fusion=False,
        )
    idx = best.topk(4, largest=False).indices
    return (sol.gather(1, idx[:, :, None].expand(-1, -1, n)) > 0).float()


def _winner(v, w, bits):
    if not ((bits == 0) | (bits == 1)).all():
        raise ValueError("nonbinary FM candidate")
    winners = {}
    scores = _scores(v, w, bits, best_only=False, winners=winners)
    if not scores.isfinite().all():
        raise ValueError("nonfinite FM score")
    idx = scores.argmin(1)
    for row, j in winners.items():
        idx[row] = j
    rows = torch.arange(len(bits), device=bits.device)
    return bits[rows, idx], scores[rows, idx]


class PreparedLowRank:
    """A single, stateful optimization run. Create a new object for each trial.

    Keep inputs unchanged during use. A step returns a CPU recommend.Answer
    and retains a private incumbent. Subsequent steps focus on unsettled rows.
    """

    _requires_native = True
    _initial_groups = {"aligned": "walk", "radial": "active", "tail": "curvature"}

    @torch.no_grad()
    def __init__(
        self,
        V,
        w,
        *,
        seed=0,
        offset=0.0,
        warm_start=None,
        maximize=False,
        device="auto",
    ):
        start = perf_counter()
        if type(seed) is not int or not 0 <= seed < 2**63 or type(maximize) is not bool:
            raise ValueError("invalid seed or direction")
        dev = torch.device("cuda" if str(device) == "auto" else device)
        if dev.type not in ("cuda", "cpu"):
            raise ValueError("expected cpu, cuda or auto")
        self.seed = seed
        self.iteration = 0
        self._refine = True
        self._delegate = None
        self.warm = warm_start
        # Early size check protects the existing large-model path.
        shape = getattr(V, "shape", ())
        b = shape[0] if len(shape) == 3 else 1
        eligible = (
            not maximize
            and len(shape) in (2, 3)
            and 1 <= b <= 16
            and 512 <= shape[-2] <= 8192
            and 1 <= shape[-1] <= 48
            and getattr(w, "shape", None) == shape[:-1]
            and all(
                torch.as_tensor(t).dtype in (torch.float32, torch.float64)
                for t in (V, w)
            )
        )
        if not eligible:
            self._delegate = {
                "V": V,
                "linear": w,
                "offset": offset,
                "maximize": maximize,
                "device": device,
            }
        else:
            n, k = shape[-2:]
            gpu = (
                dev.type == "cuda"
                and b <= 8
                and n <= 2048
                and 20 <= k <= 48
                and n >= 16 * k
                and not _cuda_problem(dev, b * n * 512)
            )
            self.device = dev if gpu else torch.device("cpu")
            self.single = len(shape) == 2
            bias = _real(offset)
            if bias.shape not in ((), shape[:-2]):
                raise ValueError("invalid offset shape")
            self.bias = bias.expand(b).to(self.device)
            self.v = (
                torch.as_tensor(V, dtype=torch.double, device=self.device)
                .reshape(b, n, k)
                .contiguous()
            )
            self.w = (
                torch.as_tensor(w, dtype=torch.double, device=self.device)
                .reshape(b, n)
                .contiguous()
            )
            if not (self.v.isfinite().all() & self.w.isfinite().all()):
                raise ValueError("nonfinite coefficients")
            self.plan, self.scale, self.field = _routes(self.v, self.w, gpu)
            self.x = torch.zeros((b, n), dtype=torch.float32, device=self.device)
            if warm_start is not None:
                warm = _candidates(warm_start)
                if (
                    warm.shape != shape[:-1]
                    or warm.is_complex()
                    or not ((warm == 0) | (warm == 1)).all()
                ):
                    raise ValueError("invalid warm start")
                self.x.copy_(warm.reshape(b, n))
            self.e = self.scale.new_empty(b)
            self.pending = list(range(b))
            self.uncertain = set(self.pending)
            self.stalls = [0] * b
            needs_cpu = any(s in ("curvature", "tail") for s in self.plan)
            if self._requires_native and needs_cpu and not find_spec(
                "torchising._native"
            ):
                raise RuntimeError("adaptive CPU search requires torchising._native")
        self.setup_time = perf_counter() - start

    def _initial(self, ids, v, w, old, seed):
        if self.plan[ids[0]] == "guard":
            result = solve(V=v, linear=w, seed=seed, warm_start=old, device="cpu")
            return result.best_solution[:, None].to(v.device, torch.float32)
        if self.plan[ids[0]] in ("tail", "curvature"):
            pool = curvature_candidates(
                V=v.cpu(),
                linear=w.cpu(),
                offset=0.0,
                seed=seed,
                maximize=False,
                budget="short",
            )
            # A three-slot pool means the dual/rounding check passed on
            # every row. An extra slot contains only uncertain SA proposals.
            for j, i in enumerate(ids):
                if self.plan[i] == "curvature" and (
                    pool.size(1) == 3 or not pool[j, 3].any()
                ):
                    self.uncertain.discard(i)
            return pool.to(v.device, torch.float32)
        if self.plan[ids[0]] in ("active", "radial"):
            return solve_low_rank_active(
                v, w, device=v.device, seed=seed, return_fp64=True
            ).best_solution[:, None]
        from ._high_rank_walk import walk

        scale = self.scale[ids, None]
        return walk(
            (v / scale[:, :, None].sqrt()).float(),
            (self.field[ids] / scale).float(),
            seed,
            replicas=384,
            rounds=2,
            steps=96,
            tenure=4,
        )

    @torch.no_grad()
    def step(self):
        start = perf_counter()
        seed = (self.seed + 100000 * self.iteration) % (2**63)
        if self._delegate is not None:
            ans = solve(**self._delegate, seed=seed, warm_start=self.warm)
            self.warm = ans.best_solution.clone()
            self.iteration += 1
            ans.solver_metadata.update(
                requested_strategy="adaptive",
                adaptive_step=self.iteration,
                setup_seconds=self.setup_time,
                adaptive_fallback="direction, shape or type outside adaptive scope",
            )
            ans.runtime = perf_counter() - start
            return ans
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self._advance(seed, start)

    def _advance(self, seed, start):
        todo = self.pending
        groups = {}
        for i in todo:
            kind = self._initial_groups.get(self.plan[i], self.plan[i])
            groups.setdefault(kind, []).append(i)
        improved = torch.zeros(len(self.x), device=self.device, dtype=torch.bool)
        refined = []
        for kind, ids in groups.items():
            v, w, old = self.v[ids], self.w[ids], self.x[ids]
            pool = self._initial(ids, v, w, old, seed)
            bits = torch.cat(
                (
                    old[:, None],
                    torch.ones_like(old[:, None]),
                    torch.zeros_like(old[:, None]),
                    pool,
                ),
                1,
            )
            x, e = _winner(v, w, bits)
            if self._refine and kind != "guard":
                x, e = self._polish(kind, ids, v, w, x, e, seed, refined)
            if self.iteration:
                improved[ids] = e < self.e[ids]
            self.x[ids] = x
            self.e[ids] = e
        flags = improved.tolist()
        for i in todo:
            self.stalls[i] = 0 if flags[i] or not self.iteration else self.stalls[i] + 1
        self.pending = [
            i
            for i in todo
            if self.stalls[i] < 2
            and i in self.uncertain
            and self.plan[i] not in ("active", "guard")
        ]
        scores = _offset_scores(
            self.v, self.w, self.x[:, None], self.e[:, None], self.bias[:, None]
        ).flatten()
        if not scores.isfinite().all():
            raise ValueError("energy overflow")
        bits = self.x.to("cpu", copy=True)
        scores = scores.to("cpu", copy=True)
        self.iteration += 1
        meta = {
            "strategy": "adaptive",
            "routes": self.plan.copy(),
            "reasons": [_REASONS[s] for s in self.plan],
            "visited": todo.copy(),
            "refined": refined,
            "pending": self.pending.copy(),
            "step": self.iteration,
            "seed": seed,
            "device": str(self.device),
            "setup_seconds": self.setup_time,
        }
        return Answer(
            bits[0] if self.single else bits,
            scores[0] if self.single else scores,
            meta,
            perf_counter() - start,
        )

    def _polish(self, kind, ids, v, w, x, e, seed, refined):
        if kind == "walk":
            z = ((2 * x.double() - 1)[:, None] @ v).squeeze(1)
            residual = z.square().sum(-1) / self.scale[ids]
            uncertain = (residual > residual.median()).tolist()
            selected = [
                j
                for j, i in enumerate(ids)
                if len(ids) == 1 or uncertain[j] or self.plan[i] == "aligned"
            ]
            self.uncertain.difference_update(
                i for j, i in enumerate(ids) if j not in selected
            )
        else:
            selected = [
                j for j, i in enumerate(ids) if self.plan[i] in ("tail", "radial")
            ]
        if not selected:
            return x, e
        rows = [ids[j] for j in selected]
        refined.extend(rows)
        a, c, inc = v[selected], w[selected], x[selected]
        if kind == "curvature":
            trial = torch.stack(
                [_short_moves(self.v[i], self.field[i], y) for i, y in zip(rows, inc)]
            )[:, None].float()
        elif kind in ("active", "radial"):
            q = self.scale[rows, None]
            trial = _repair(
                (a / q[:, :, None].sqrt()).float(),
                (self.field[rows] / q).float(),
                inc,
                seed,
            )
        else:
            trial = self._initial(rows, a, c, inc, seed ^ 0x13579)
        x[selected], e[selected] = _winner(a, c, torch.cat((inc[:, None], trial), 1))
        return x, e

    def run(self, rounds=2):
        """Yield up to rounds synchronous best-so-far returns."""
        if type(rounds) is not int or rounds < 1:
            raise ValueError("expected a positive round count")
        for _ in range(rounds):
            if self._delegate is None and not self.pending:
                break
            yield self.step()


def solve_low_rank_adaptive(
    V, w, *, seed=0, offset=0.0, warm_start=None, maximize=False, device="auto"
):
    """Solve once with within-call row aggregation. See PreparedLowRank."""
    start = perf_counter()
    result = PreparedLowRank(
        V,
        w,
        seed=seed,
        offset=offset,
        warm_start=warm_start,
        maximize=maximize,
        device=device,
    ).step()
    result.runtime = perf_counter() - start
    return result
