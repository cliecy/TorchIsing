from dataclasses import dataclass
from time import perf_counter
import torch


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
        device="cpu",
        num_replicas=64,
        steps=2000,
        seed=0,
        backend="torch",
        dtype=torch.float32,
    ):
        if (
            min(num_replicas, steps) < 1
            or backend not in ("torch", "triton")
            or dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("invalid annealing configuration")
        self.device = device
        self.r = num_replicas
        self.steps = steps
        self.seed = seed
        self.backend = backend
        self.dtype = dtype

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
        J = torch.as_tensor(J, device=self.device, dtype=self.dtype)
        h = torch.as_tensor(h, device=self.device, dtype=self.dtype)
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

        def cast(a):
            return torch.as_tensor(a, dtype=self.dtype, device=self.device).contiguous()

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
            w = cast(w)
            if single:
                w = w[None]
            if w.shape != (b, n):
                raise ValueError("linear term shape mismatch")
        else:
            if n != k:
                raise ValueError("expected square Q")
            a = (a + a.mT) * 0.5
            w = a.diagonal(dim1=1, dim2=2)
        bias = cast(offset).expand(b)[:, None]
        r, s = self.r, self.steps
        g = torch.Generator().manual_seed(self.seed)
        x = torch.randint(2, (b, r, n), generator=g).to(dev, self.dtype)
        z = x @ a
        ids = torch.randint(n, (b, r, s), generator=g, dtype=torch.int32).to(dev)
        u = torch.rand((b, r, s), generator=g, dtype=self.dtype).to(dev)
        temp = torch.logspace(0, -3, s, device=dev, dtype=self.dtype)
        sign = 1 if maximize else -1
        counts = torch.zeros((b, r), device=dev, dtype=torch.int32)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        prep = perf_counter() - start
        if self.backend == "triton":
            if not low or dev.type != "cuda" or self.dtype != torch.float32 or k > 1024:
                raise ValueError("Triton requires CUDA FP32 factors with rank <=1024")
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
                    num_warps=1,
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
        e = (
            0.5 * ((x @ a).square().sum(-1) - (x * a.square().sum(-1)[:, None]).sum(-1))
            + (x * w[:, None]).sum(-1)
            if low
            else ((x @ a) * x).sum(-1)
        ) + bias
        e, order = e.sort(descending=maximize)
        x = x.gather(1, order[..., None].expand_as(x))
        total = int(counts.sum())
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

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
            dict(backend=self.backend, device=str(dev), maximize=maximize),
        )
