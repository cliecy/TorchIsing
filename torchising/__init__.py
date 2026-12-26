import warnings
from importlib.util import find_spec
from dataclasses import dataclass
from time import perf_counter
import torch
from .dispatch import (
    choose,
    fallback_reason,
    resolve,
    sync,
    cpu,
    metal,
    metal_coop,
    coop_group,
    COOP_LIMIT,
)


@dataclass
class Result:
    best_solution: torch.Tensor
    best_energy: torch.Tensor
    solutions: torch.Tensor
    energies: torch.Tensor
    runtime: float
    preprocessing_time: float
    accepted_moves: int
    attempted_moves: int
    random_seed: int
    solver_metadata: dict


class SimulatedAnnealing:
    def __init__(
        self,
        device="auto",
        num_replicas=64,
        steps=2000,
        seed=0,
        backend="auto",
        dtype=torch.float32,
        order="random",
        polish=0,
    ):
        if (
            min(num_replicas, steps) < 1
            or order not in ("random", "sequential")
            or backend not in ("auto", "metal", "native", "torch", "triton")
            or dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("invalid annealing configuration")
        self.auto = str(device) == "auto" and backend == "auto"
        if str(device) == "auto":
            device = {"native": "cpu", "metal": "mps", "triton": "cuda"}.get(
                backend, device
            )
        self.device = resolve(device, dtype)
        self.r = num_replicas
        self.steps = steps
        if type(polish) not in (int, bool) or polish < 0 or polish >= 2**31:
            raise ValueError("polish must be a nonnegative integer")
        self.polish = polish
        self.order = order
        self.seed = seed
        self.backend = backend
        self.dtype = dtype

    def _target(self, a):
        # Keep accelerator-resident inputs in place. Small host problems
        # measured on M4 Pro benefit from avoiding Metal dispatch.
        if self.auto and self.device.type == "mps" and find_spec("torchising._native"):
            matrix = torch.as_tensor(a)
            if (
                matrix.device.type == "cpu"
                and matrix.ndim in (2, 3)
                and (matrix.ndim == 2 or matrix.shape[0] == 1)
                and matrix.shape[-2] <= 512
                and matrix.shape[-1] <= 512
                and self.r <= 64
                and self.steps <= 2048
            ):
                return torch.device("cpu")
        return self.device

    def solve(self, Q, maximize=False, offset=0.0):
        return self._run(Q, None, maximize, offset)

    solve_qubo = solve
    solve_batch = solve

    def solve_low_rank(self, V, w, maximize=False, offset=0.0):
        if w is None:
            raise ValueError("missing linear coefficients")
        return self._run(V, w, maximize, offset)

    def solve_fm(self, model, maximize=True):
        return self.solve_low_rank(
            model.factor_matrix,
            model.lin.weight.flatten(),
            maximize,
            0.0 if model.lin.bias is None else model.lin.bias.reshape(()),
        )

    def solve_ising(self, J, h, maximize=False, offset=0.0):
        target = self._target(J)
        J = torch.as_tensor(J, device=target, dtype=self.dtype)
        h = torch.as_tensor(h, device=target, dtype=self.dtype)
        if J.ndim != 2 or J.size(0) != J.size(1) or h.shape != J.shape[:1]:
            raise ValueError("expected square J and vector h")
        out = self.solve(
            4 * J + torch.diag(2 * h - 2 * (J + J.T).sum(1)),
            maximize,
            offset + J.sum() - h.sum(),
        )
        out.solutions = 2 * out.solutions - 1
        out.best_solution = out.solutions[0]
        return out

    @torch.no_grad()
    def _run(self, A, w, maximize, offset):
        start = perf_counter()

        target = self._target(A)

        # Fused kernels consume raw scalar buffers. An enclosing training
        # autocast context must never narrow the projection allocation.
        with torch.autocast(device_type=target.type, enabled=False):
            return self._execute(A, w, maximize, offset, start, target)

    def _execute(self, A, w, maximize, offset, start, target):
        def cast(a):
            return torch.as_tensor(a, dtype=self.dtype, device=target).contiguous()

        a = cast(A)
        single = a.ndim == 2
        if single:
            a = a[None]
        if a.ndim != 3 or not a.numel():
            raise ValueError("expected nonempty matrix or stack")
        b, n, k = a.shape
        dev = a.device
        low = w is not None
        if low:
            if self.polish:
                raise ValueError("polish currently requires dense QUBO or Ising input")
            w = cast(w)
            if single:
                w = w[None]
            if w.shape != (b, n):
                raise ValueError("linear term shape mismatch")
        else:
            if n != k:
                raise ValueError("expected square Q")
            a = (a + a.mT).mul_(0.5)
            w = a.diagonal(dim1=1, dim2=2).contiguous()
        bias = cast(offset).expand(b)[:, None]
        r, s = self.r, self.steps
        async_copy = dev.type == "cuda"
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        rng = dict(generator=g, device="cpu", pin_memory=async_copy)
        x = torch.randint(2, (b, r, n), **rng, dtype=torch.uint8).to(
            dev, self.dtype, non_blocking=async_copy
        )
        z = x @ a
        if self.order == "sequential":
            ids = (
                torch.arange(s, device=dev, dtype=torch.int32)
                .remainder_(n)
                .expand(b, r, s)
                .clone()
            )
        else:
            ids = torch.randint(n, (b, r, s), **rng, dtype=torch.int32).to(
                dev, non_blocking=async_copy
            )
        u = torch.rand((b, r, s), **rng, dtype=self.dtype).to(
            dev, non_blocking=async_copy
        )
        temp = torch.logspace(0, -3, s, device=dev, dtype=self.dtype)
        sign = 1 if maximize else -1
        counts = torch.zeros((b, r), device=dev, dtype=torch.int32)
        sync(dev)
        prep = perf_counter() - start
        size = max(a.numel(), x.numel(), z.numel(), ids.numel())
        backend = choose(self.backend, dev, self.dtype, k, size)
        reason = None
        if backend == "torch" and self.backend == "auto":
            reason, fixable = fallback_reason(dev, self.dtype, k, size)
            if fixable:
                warnings.warn(
                    f"Using slower eager PyTorch on {dev.type}: {reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if backend in ("native", "metal"):
            args = (x, z, a, w, ids, u, temp, counts)
            dims = (n, k, r, s, sign, int(low))
            if backend == "metal":
                if k <= COOP_LIMIT:
                    group = coop_group(k, b * r)
                    metal_coop(k)(
                        *args, *dims, threads=b * r * group, group_size=group
                    )
                else:
                    metal()(*args, *dims, threads=b * r)
            else:
                cpu(self.dtype)(*(t.data_ptr() for t in args), *dims, b * r)
        elif backend == "triton":
            from .fused import anneal

            with torch.cuda.device(dev):
                anneal[(b * r,)](
                    x,
                    z,
                    a,
                    w,
                    ids,
                    u,
                    temp,
                    torch.empty_like(ids),
                    counts,
                    n,
                    k,
                    r,
                    s,
                    sign,
                    1 << (k - 1).bit_length(),
                    low,
                    num_warps=1 if k <= 1024 else (4 if k <= 4096 else 8),
                )
        else:
            rows = torch.arange(b, device=dev)[:, None]
            cols = torch.arange(r, device=dev)
            score = x.new_zeros(b, r)
            best = score.clone()
            incumbent = x.clone()
            for t in range(s):
                i = ids[:, :, t].long()
                bit = x[rows, cols, i]
                d = 1 - 2 * bit
                v = a[rows, i]
                linear = w[rows, i]
                field = (
                    linear + (v * (z - bit[..., None] * v)).sum(-1)
                    if low
                    else 2 * z[rows, cols, i] + linear * d
                )
                gain = sign * d * field
                ok = (gain >= 0) | (u[:, :, t] < (gain / temp[t]).clamp_max(0).exp())
                counts += ok
                dx = d * ok
                x[rows, cols, i] = bit + dx
                z += dx[..., None] * v
                score += gain * ok
                incumbent = torch.where((score > best)[..., None], x, incumbent)
                best = torch.maximum(best, score)
            x = incumbent
        polish_moves = 0
        limit = n if self.polish is True else int(self.polish)
        if limit:
            from .polish import improve

            x, e, polish_moves = improve(x, a, w, sign, limit, backend)
            e = e + bias
        else:
            e = (
                0.5
                * ((x @ a).square().sum(-1) - (x * a.square().sum(-1)[:, None]).sum(-1))
                + (x * w[:, None]).sum(-1)
                if low
                else ((x @ a) * x).sum(-1)
            ) + bias
        e, order = e.sort(descending=maximize)
        x = x.gather(1, order[..., None].expand_as(x))
        total = int(counts.sum())
        sync(dev)

        def unpack(y):
            return y[0] if single else y

        return Result(
            unpack(x[:, 0]),
            unpack(e[:, 0]),
            unpack(x),
            unpack(e),
            perf_counter() - start,
            prep,
            total,
            b * r * s,
            self.seed,
            dict(
                polish_moves=polish_moves,
                polish_limit=limit,
                order=self.order,
                backend=backend,
                fallback_reason=reason,
                device=str(dev),
                maximize=maximize,
            ),
        )


def solve(Q, *, maximize=False, offset=0.0, **options):
    """Solve a single QUBO or a batch on the best available device."""
    return SimulatedAnnealing(**options).solve(Q, maximize, offset)


def solve_low_rank(V, w, *, maximize=False, offset=0.0, **options):
    """Solve a single FM or a batch directly from factors and linear terms."""
    return SimulatedAnnealing(**options).solve_low_rank(V, w, maximize, offset)


def solve_fm(model, *, maximize=True, **options):
    """Maximize a TorchFM-compatible model including its bias."""
    return SimulatedAnnealing(**options).solve_fm(model, maximize)


def solve_ising(J, h, *, maximize=False, offset=0.0, **options):
    """Solve a spin objective with spins in {-1,+1}."""
    return SimulatedAnnealing(**options).solve_ising(J, h, maximize, offset)

from .sparse import SparseModel as SparseModel, solve_sparse as solve_sparse
