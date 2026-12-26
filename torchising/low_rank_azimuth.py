"""CPU-first binary FM minimization with optional eager CUDA continuation."""

from time import perf_counter

import numpy as np
import torch

from .recommend import Answer
from .verification import _guard_scores, _offset_scores


def _host(t):
    if isinstance(t, torch.Tensor):
        if (
            t.layout != torch.strided
            or t.device.type != "cpu"
            or t.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("expected dense CPU float32 or float64 coefficients")
        t = t.detach().resolve_neg().numpy()
    if not isinstance(t, np.ndarray) or t.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 arrays")
    if not np.isfinite(t).all():
        raise ValueError("nonfinite coefficients")
    return np.array(t, dtype="d", order="C", copy=True)


def _dot(v, y):
    return (v @ y[..., None])[..., 0]


def _price(v, c, q):
    """Solve in coordinates about V.T @ (1/2), avoiding weak-field cancellation."""
    b, _n, k = v.shape
    vt = v.transpose(0, 2, 1)
    center = 0.5 * v.sum(1)
    field = c + _dot(v, center)
    eye = np.eye(k)
    gram = vt @ v
    start = np.linalg.solve(gram + 0.01 * eye, -(vt @ field[..., None]))[..., 0]
    margin = field + _dot(v, start)
    unit = q.mean(1, keepdims=True)
    temp = np.maximum(
        np.sqrt((margin**2).mean(1, keepdims=True)), 1.0e-5 * np.maximum(unit, 1.0e-12)
    )
    y = start
    best = y.copy()
    # The nonsmooth dual gap at a thresholded solution is half the squared
    # projection residual. Keep the strongest price through the cooling path.
    bound = np.full(b, -np.inf)
    for i in range(7):
        m = field + _dot(v, y)
        lower = np.minimum(m, 0).sum(1) - 0.5 * ((y + center) ** 2).sum(1)
        improve = lower > bound
        best[improve] = y[improve]
        bound = np.maximum(bound, lower)
        if i == 6:
            break
        t = temp * (0.45 ** (i + 1))
        p = 1 / (1 + np.exp(np.clip(m / t, -36, 36)))
        # Use a symmetric rank-k update. Only curvature is approximated.
        z = np.multiply(v, np.sqrt(p * (1 - p) / t)[..., None], dtype="f")
        h = z.transpose(0, 2, 1) @ z
        # Guard the ridge against loss of definiteness of the float32 Gram.
        ridge = 1 + np.trace(h, axis1=1, axis2=2) * 2.0e-6
        y = (
            y
            + 0.92
            * np.linalg.solve(
                h + ridge[:, None, None] * eye, vt @ (p - 0.5)[..., None] - y[..., None]
            )[..., 0]
        )
    return field + _dot(v, best), best + center, temp


def _prefix(v, c, m, x):
    """Evaluate all threshold cuts in O(NK) after sorting a single row."""
    ids = m.argsort()
    z = v[ids].cumsum(0)
    values = c[ids].cumsum() + 0.5 * np.einsum("ij,ij->i", z, z)
    stop = values.argmin()
    x.fill(0)
    if values[stop] < 0:
        x[ids[: stop + 1]] = 1


def _pocket(v, m, price, x, width, rng=None):
    b = len(v)
    key = abs(m)
    if rng is not None:
        key *= 0.2 + rng.random(m.shape)
    ids = np.argpartition(key, width - 1, axis=1)[:, :width]
    rows = np.arange(b)[:, None]
    a = v[rows, ids]
    base = x.copy()
    base[rows, ids] = 0
    residual = (base[:, None] @ v)[:, 0] - price
    return ids, a, m[rows, ids], residual


def _starts(m, scale, old, x, rng, r):
    # Reserve deterministic lanes alongside stochastic thresholds.
    t = np.geomspace(0.003, 0.08, r)[None, :, None] * scale[:, None]
    z = (m[:, None] < t * rng.logistic(size=(len(m), r, m.shape[1]))).astype("d")
    z[:, 0] = x
    z[:, 1] = old
    return z


def _cpu_walk(a, h, base, z, steps):
    """Greedy compensation after one pivot. Save the best visited prefix."""
    b, r, _ = z.shape
    rows = np.arange(b)[:, None]
    lanes = np.arange(r)
    at = a.transpose(0, 2, 1)
    gram = a @ at
    residual = base[:, None] + z @ a
    grad = h[:, None] + residual @ at
    diag = 0.5 * np.diagonal(gram, axis1=1, axis2=2)[:, None]
    cost = 0.5 * (residual**2).sum(2) + (h[:, None] * z).sum(2)
    best = cost.copy()
    bits = z.copy()
    lock = np.zeros_like(z, dtype=np.int16)
    for j in range(steps):
        sign = 1 - 2 * z
        gain = sign * grad + diag
        gain[lock > j] = np.inf
        i = gain.argmin(2)
        pick = rows, lanes, i
        d = sign[pick]
        cost += gain[pick]
        col = gram[rows, i] * d[:, :, None]
        grad += col
        z[pick] += d
        lock[pick] = j + 5
        gain += sign * col
        gain[pick] = np.inf
        second = rows, lanes, gain.argmin(2)
        e = sign[second] * (gain[second] < 0)
        z[second] += e
        grad += gram[rows, second[2]] * e[:, :, None]
        cost += np.minimum(gain[second], 0)
        lock[second] = np.where(e != 0, j + 5, lock[second])
        save = cost < best
        bits[save] = z[save]
        best = np.minimum(cost, best)
    return bits[np.arange(b), best.argmin(1)]


def _cuda_walk(a, h, base, scale, old, x, seed, device):
    """A wider pivot bank in eager Torch. Upload only the restricted problem."""
    a, h, base, scale, old, x = [
        torch.as_tensor(t, device=device, dtype=torch.float32)
        for t in (a, h, base, scale, old, x)
    ]
    b = len(a)
    generator = torch.Generator(device=device).manual_seed(seed)
    t = torch.logspace(-2.7, -1, 384, device=device) * scale
    prob = torch.sigmoid(-h[:, None] / t[:, :, None])
    z = (torch.rand(prob.shape, generator=generator, device=device) < prob).float()
    z[:, 0] = x
    z[:, 1] = old
    gram = a @ a.mT
    residual = base[:, None] + z @ a
    grad = h[:, None] + residual @ a.mT
    diag = 0.5 * gram.diagonal(dim1=1, dim2=2)[:, None]
    cost = 0.5 * residual.square().sum(2, keepdim=True) + (z * h[:, None]).sum(
        2, keepdim=True
    )
    bits = z.clone()
    best = cost
    lock = torch.zeros_like(z)
    rows = torch.arange(b, device=device)[:, None]
    for j in range(24):
        sign = 1 - 2 * z
        gain = (sign * grad + diag).masked_fill_(lock > j, torch.inf)
        one, first = gain.min(2, keepdim=True)
        d = sign.gather(2, first)
        col = gram[rows, first.squeeze(2)] * d
        extra = (gain + col * sign).scatter_(2, first, torch.inf)
        two, second = extra.min(2, keepdim=True)
        take = two < 0
        e = sign.gather(2, second) * take
        z.scatter_(2, first, z.gather(2, first) + d)
        z.scatter_(2, second, z.gather(2, second) + e)
        lock.scatter_(2, first, float(j + 5))
        lock.scatter_(2, second, take.float() * (j + 5))
        grad += col + gram[rows, second.squeeze(2)] * e
        cost = cost + one + two.clamp_max(0)
        bits = torch.where(cost < best, z, bits)
        best = torch.minimum(cost, best)
    return bits[rows[:, 0], best.squeeze(2).argmin(1)].double().cpu().numpy()


def _rank(v, w, c, pool):
    bits = np.stack(pool, axis=1)
    z = bits @ v
    if not ((bits == 0) | (bits == 1)).all():
        raise ValueError("invalid proposal")
    raw = 0.5 * np.einsum("brk,brk->br", z, z) + _dot(bits, c)
    # A singleton contains no interaction, even when the diagonal correction
    # would round away a small nonzero linear term.
    single = bits.sum(2) == 1
    if single.any():
        i, j = np.nonzero(single)
        raw[i, j] = w[i, bits[i, j].argmax(1)]
    ids = {}
    scores = _guard_scores(
        torch.from_numpy(v),
        torch.from_numpy(w),
        torch.from_numpy(bits),
        torch.from_numpy(raw),
        best_only=False,
        winners=ids,
    ).numpy()
    which = scores.argmin(1)
    for i, j in ids.items():
        which[i] = j
    rows = np.arange(len(v))
    return bits[rows, which], scores[rows, which]


class PreparedAzimuth:
    """A serialized FM minimization run. The first step uses CPU only.

    Supply host float arrays, [N,K] or [B,N,K], plus w of shape [...,N].
    refine_device chooses the backend for subsequent steps only.
    """

    def __init__(
        self, V, w, *, offset=0.0, seed=0, warm_start=None, refine_device="cpu"
    ):
        start = perf_counter()
        if type(seed) != int or not 0 <= seed < 2**63:
            raise ValueError("invalid seed")
        if not isinstance(V, (np.ndarray, torch.Tensor)) or V.ndim not in (2, 3):
            raise ValueError("expected [N,K] or [B,N,K]")
        n, k = V.shape[-2:]
        self.single = V.ndim == 2
        b = 1 if self.single else V.shape[0]
        if not (
            1 <= b <= 16 and 1 <= k <= 64 and 32 <= n <= 8192 and b * n * k <= 2**22
        ):
            raise ValueError("outside the medium-size FM domain")
        if not isinstance(w, (torch.Tensor, np.ndarray)) or w.shape != V.shape[:-1]:
            raise ValueError("wrong linear shape")
        self.device = torch.device(refine_device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("invalid refinement device")
        self.v = v = _host(V).reshape(b, n, k)
        self.w = _host(w).reshape(b, n)
        if np.abs(v).max() > 4096 or np.abs(self.w).max() > 2**24:
            raise ValueError("coefficient too large")
        if isinstance(offset, np.floating):
            offset = np.asarray(offset)
        if type(offset) in (int, float):
            if type(offset) == int and abs(offset) > 2**53:
                raise ValueError("oversized offset")
            offset = np.array(offset, dtype="d")
        if not isinstance(offset, (torch.Tensor, np.ndarray)) or offset.shape not in (
            (),
            V.shape[:-2],
        ):
            raise ValueError("wrong offset shape")
        bias = _host(offset)
        self.bias = torch.from_numpy(bias).expand(b)
        self.x = np.zeros((b, n))
        if warm_start is not None:
            if (
                not isinstance(warm_start, (torch.Tensor, np.ndarray))
                or warm_start.shape != w.shape
            ):
                raise ValueError("warm start shape")
            if isinstance(warm_start, torch.Tensor):
                if (
                    warm_start.device.type != "cpu"
                    or warm_start.layout != torch.strided
                ):
                    raise ValueError("expected a dense CPU warm start")
                warm_start = warm_start.detach().resolve_neg().numpy()
            if np.iscomplexobj(warm_start) or not np.all(
                (warm_start == 0) | (warm_start == 1)
            ):
                raise ValueError("invalid warm start")
            self.x[:] = warm_start.reshape(b, n)
        self.seed = seed
        self.iteration = 0
        q = np.einsum("bnk,bnk->bn", v, v)
        self.c = self.w - 0.5 * q
        self.unit = q.mean(1)
        if ((self.unit < 1.0e-10) & (self.unit != 0)).any() or (
            self.unit > 1.0e6
        ).any():
            raise ValueError("degenerate or poorly scaled factors")
        self.m, self.price, self.scale = _price(v, self.c, q)
        self.start = (self.m < 0).astype("d")
        residual = (self.start[:, None] @ v)[:, 0] - self.price
        self.repaired = (residual**2).sum(1) > self.unit * k
        for j in np.flatnonzero(self.repaired):
            _prefix(v[j], self.c[j], self.m[j], self.start[j])
        self.initial = _pocket(self.v, self.m, self.price, self.start, min(n, 128))
        self.setup = perf_counter() - start

    @torch.no_grad()
    def step(self):
        """Advance once and return independent CPU uint8 bits and FP64 energy."""
        begin = perf_counter()
        b, n, _k = self.v.shape
        seed = (self.seed + self.iteration * 100000) % (2**63)
        rng = np.random.default_rng(seed)
        later = self.iteration > 0
        gpu = later and self.device.type == "cuda"

        # Alternate between reopening the dual solution and local improvement
        # about the incumbent. Change no exterior bit within a local search.
        anchor = self.x if self.iteration % 2 else self.start
        ids, a, h, base = (
            _pocket(
                self.v, self.m, self.price, anchor, min(n, 384 if gpu else 256), rng
            )
            if later
            else self.initial
        )
        rows = np.arange(b)[:, None]
        old = self.x[rows, ids]
        x0 = self.start[rows, ids]
        proposal = anchor.copy()
        if gpu:
            with torch.autocast("cuda", enabled=False):
                sub = _cuda_walk(a, h, base, self.scale, old, x0, seed, self.device)
        else:
            z = _starts(h, self.scale, old, x0, rng, 16 if later else 10)
            sub = _cpu_walk(a, h, base, z, 22 if later else 14)
        proposal[rows, ids] = sub
        pool = [self.x, proposal]
        if not later:
            pool.extend((self.start, np.zeros_like(self.x), np.ones_like(self.x)))
        bits, raw = _rank(self.v, self.w, self.c, pool)
        energy = _offset_scores(
            torch.from_numpy(self.v),
            torch.from_numpy(self.w),
            torch.from_numpy(bits[:, None]),
            torch.from_numpy(raw[:, None]),
            self.bias[:, None],
        )[:, 0]
        if not energy.isfinite().all():
            raise ValueError("nonfinite objective")
        x = torch.from_numpy(bits).to(torch.uint8)
        self.x = bits
        self.initial = None
        self.iteration += 1
        meta = {
            "strategy": "azimuth",
            "backend": "cuda" if gpu else "cpu",
            "seed": seed,
            "step": self.iteration,
            "setup_seconds": self.setup,
            "prefix_rows": np.flatnonzero(self.repaired).tolist(),
        }
        return Answer(
            x[0] if self.single else x,
            energy[0] if self.single else energy,
            meta,
            perf_counter() - begin,
        )

    def run(self, rounds=2):
        if type(rounds) != int or rounds < 1:
            raise ValueError("invalid rounds")
        for _ in range(rounds):
            yield self.step()


def solve_low_rank_azimuth(V, w, *, offset=0.0, seed=0, warm_start=None):
    """Single CPU-first delivery. Use PreparedAzimuth for continuation."""
    start = perf_counter()
    result = PreparedAzimuth(
        V, w, offset=offset, seed=seed, warm_start=warm_start
    ).step()
    result.runtime = perf_counter() - start
    return result
