"""Opt-in dense simulated bifurcation. No changes to SA dispatch."""

from time import perf_counter

import torch

from . import Result
from .polish import improve
from .verification import _split_spin, rerank_candidates


def _double(x, device):
    if torch.as_tensor(x).is_complex():
        raise ValueError("expected real coefficients")
    return torch.as_tensor(x, device=device, dtype=torch.float64)


def ising_to_qubo(J, h, offset=0.0, *, device=None):
    """Map s=2x-1, including the full asymmetric matrix and constant."""
    dev = torch.as_tensor(J).device if device is None else device
    a = _double(J, dev)
    if a.ndim not in (2, 3) or a.size(-1) != a.size(-2) or not a.numel():
        raise ValueError("expected square matrix or batch")
    field = _double(h, dev).expand(a.shape[:-1])
    a, trace = _split_spin(a)
    constant = _double(offset, dev).expand(a.shape[:-2]) + trace
    return 4 * a + torch.diag_embed(
        2 * (field - a.sum(-1) - a.sum(-2))
    ), constant + a.sum((-1, -2)) - field.sum(-1)


@torch.no_grad()
def solve_dense_search(
    Q,
    *,
    h=None,
    maximize=False,
    offset=0.0,
    device=None,
    num_replicas=64,
    steps=120,
    seed=0,
    mode="ballistic",
    polish=128,
):
    """Search x'Qx or, when h is supplied, s'Qs+h's. Add offset in both cases.

    Defaults to input device. CUDA uses Triton. Dynamics are a heuristic,
    with zero SA proposals. Return original-domain FP64-ranked Result.
    """
    start = perf_counter()
    dev = torch.device(device) if device is not None else torch.as_tensor(Q).device
    if (
        dev.type not in ("cuda", "cpu")
        or mode not in ("ballistic", "discrete")
        or steps < 0
        or num_replicas < 1
        or polish < 0
    ):
        raise ValueError("invalid dense search configuration")
    with torch.autocast(dev.type, enabled=False):
        raw = _double(Q, dev)
        if raw.ndim not in (2, 3) or not raw.numel() or raw.size(-1) != raw.size(-2):
            raise ValueError("expected square matrix or batch")
        spin = h is not None
        objective = {"J": raw, "linear": h} if spin else {"Q": raw}
        q = ising_to_qubo(raw, h, offset, device=dev)[0] if spin else raw
        single = q.ndim == 2
        if single:
            q = q[None]
        b, n, _ = q.shape
        if dev.type == "cuda" and (
            max(q.numel(), b * n * num_replicas) >= 2**31 or (polish and n > 8192)
        ):
            raise ValueError("CUDA index or polish width limit exceeded")
        r = num_replicas
        direction = 1 if maximize else -1
        # The off-diagonal coupling and row sums (field) have the
        # same factor 1/4 after replacing x by (s+1)/2.
        norm = q.abs().amax((-1, -2), keepdim=True)
        scaled = q / torch.where(norm > 0, norm, 1.0)
        a = (scaled + scaled.mT) * 0.5
        field = a.sum(-1)
        coupling = a.clone()
        coupling.diagonal(dim1=-2, dim2=-1).zero_()
        rms = ((coupling.square().sum((-1, -2)) + field.square().sum(-1)) / n).sqrt()
        scale = direction * 0.5 / torch.where(rms > 0, rms, 1.0)
        weight = (coupling * scale[:, None, None]).float().contiguous()
        bias = (field * scale[:, None]).float().contiguous()
        generator = torch.Generator(device=dev).manual_seed(seed)
        x = torch.empty((b, r, n), device=dev, dtype=torch.float32).uniform_(
            -0.1, 0.1, generator=generator
        )
        p = torch.empty_like(x).uniform_(-0.1, 0.1, generator=generator)
        discrete = mode == "discrete"
        y = x.sign() if discrete else x
        cuda = dev.type == "cuda"
        if cuda:
            from ._dense_step import step

            torch.cuda.synchronize(dev)
        prep = perf_counter() - start
        for t in range(steps):
            force = y @ weight
            spring = 1.0 - t / steps
            if cuda:
                with torch.cuda.device(x.device):
                    step[((x.numel() + 255) // 256,)](
                        x, p, y, force, bias, x.numel(), n, r, spring, discrete
                    )
            else:
                p += force + bias[:, None] - spring * x
                x += p
                p.masked_fill_(x.abs() > 1, 0)
                x.clamp_(-1, 1)
                if discrete:
                    y = x.sign()
        bits = (x >= 0).float()
        moves = 0
        if polish:
            norm = a.abs().amax((-1, -2), keepdim=True)
            matrix = (a / torch.where(norm > 0, norm, 1.0)).float().contiguous()
            bits, _, moves = improve(
                bits,
                matrix,
                matrix.diagonal(dim1=-2, dim2=-1).contiguous(),
                direction,
                polish,
                "triton" if cuda else "torch",
            )
        if single:
            bits = bits[0]
        if cuda:
            torch.cuda.synchronize(dev)
        verify_start = perf_counter()
        ranked = rerank_candidates(
            2 * bits - 1 if spin else bits,
            maximize=maximize,
            offset=offset,
            **objective,
        )
        if cuda:
            torch.cuda.synchronize(dev)
        return Result(
            ranked.best_solution,
            ranked.best_energy,
            ranked.solutions,
            ranked.energies,
            perf_counter() - start,
            prep,
            0,
            0,
            seed,
            {
                "verification_time": perf_counter() - verify_start,
                "algorithm": mode,
                "steps": steps,
                "polish_moves": moves,
            },
        )
