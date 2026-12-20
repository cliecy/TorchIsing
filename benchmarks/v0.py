import torch, numpy as np
from abc import ABC, abstractmethod
from torch import nn
class TorchFM(nn.Module):
    def __init__(self, n=None, k=None):
        super().__init__()
        self.factor_matrix = nn.Parameter(torch.randn(n, k), requires_grad=True)
        self.lin = nn.Linear(n, 1)

    def forward(self, x):
        out_1 = torch.matmul(x, self.factor_matrix).pow(2).sum(1, keepdim=True)
        out_2 = torch.matmul(x.pow(2), self.factor_matrix.pow(2)).sum(1, keepdim=True)
        out_inter = 0.5 * (out_1 - out_2)
        out_lin = self.lin(x)
        out = out_inter + out_lin
        return out
    
    def to_qubo(self):
        # Preserve the public padded matrix and separate intercept.
        q = np.pad(_build_qubo_matrix(self), ((0, 1), (0, 1)))
        f_E = self.lin.bias.detach().cpu().numpy().flatten()
        return (q, f_E)


class BaseQuboSolver(ABC):
    @abstractmethod
    def solve(self, model: TorchFM):
        pass


def _build_qubo_matrix(model: TorchFM):
    """QUBO matrix Q such that the surrogate objective is x^T Q x.

    Shared by every solver so they all optimise the exact same objective.
    """
    V = model.factor_matrix.detach().cpu().numpy()
    W = model.lin.weight.detach().cpu().numpy().flatten()
    Q = 0.5 * (V @ V.T)
    np.fill_diagonal(Q, W)
    return Q


def _build_qubo_tensor(model: TorchFM, device=None, dtype=torch.float32):
    """Same QUBO matrix as :func:`_build_qubo_matrix`, built on a device."""
    param = next(model.parameters())
    device = device or param.device
    V = model.factor_matrix.detach().to(device=device, dtype=dtype)
    W = model.lin.weight.detach().to(device=device, dtype=dtype).flatten()
    Q = 0.5 * (V @ V.T)
    idx = torch.arange(Q.shape[0], device=device)
    Q = Q.clone()
    Q[idx, idx] = W
    return Q


class IsingMachineSolver(BaseQuboSolver):
    """Local Ising-machine style QUBO solver on the model's device (MPS / CUDA / CPU).

    Maximises x^T Q x over x in {0,1}^n with vectorised multi-start simulated
    annealing: all restarts are kept in a single (n_restarts, n) tensor so the
    whole annealing loop runs on the device with no host round-trips.
    No external solver or licence is required.
    """

    def __init__(self, n_restarts=64, n_steps=2000, t_init=1.0, t_final=1e-3, seed=0, device=None):
        self.n_restarts = n_restarts
        self.n_steps = n_steps
        self.t_init = t_init
        self.t_final = t_final
        self.seed = seed
        self.device = torch.device(device) if device is not None else None

    def solve(self, model: TorchFM):
        device = self.device or next(model.parameters()).device
        Q = _build_qubo_tensor(model, device=device)
        return self.solve_matrix(Q)

    def solve_matrix(self, Q):
        """Maximize a symmetric quadratic objective, including explicit penalties."""
        device = self.device or Q.device
        Q = Q.detach().to(device=device, dtype=torch.float32)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1] or not Q.shape[0]:
            raise ValueError("Q must be a nonempty square matrix")
        Q = (Q + Q.T) * 0.5
        n = Q.shape[0]
        R = self.n_restarts
        # CPU generator keeps the random stream identical across devices (MPS has no Generator)
        rng = torch.Generator(device="cpu").manual_seed(int(self.seed))

        x = torch.randint(0, 2, (R, n), generator=rng).to(device=device, dtype=torch.float32)
        qx = x @ Q
        energy = (x * qx).sum(dim=1)
        best_x = x.clone()
        best_e = energy.clone()
        diag = Q.diagonal().contiguous()

        for step in range(self.n_steps):
            T = self.t_init * (self.t_final / self.t_init) ** (step / max(1, self.n_steps - 1))
            k = torch.randint(0, n, (R,), generator=rng).to(device)
            kcol = k.unsqueeze(1)
            xk = x.gather(1, kcol).squeeze(1)
            qxk = qx.gather(1, kcol).squeeze(1)
            qkk = diag.index_select(0, k)
            # E(x) = sum_ij Q_ij x_i x_j; flipping bit k changes
            # E by (1 - 2 x_k) * (2 (Q x)_k + Q_kk (1 - 2 x_k)).
            delta = (1.0 - 2.0 * xk) * (2.0 * qxk + qkk * (1.0 - 2.0 * xk))
            noise = torch.rand(R, generator=rng).to(device)
            accept = (delta >= 0.0) | (noise < torch.exp(torch.clamp(delta / max(T, 1e-12), max=0.0)))

            new_xk = torch.where(accept, 1.0 - xk, xk)
            dx = new_xk - xk
            qx = qx + dx.unsqueeze(1) * Q.index_select(1, k).transpose(0, 1)
            x = x.scatter(1, kcol, new_xk.unsqueeze(1))
            energy = (x * qx).sum(dim=1)

            better = energy > best_e
            best_x = torch.where(better.unsqueeze(1), x, best_x)
            best_e = torch.where(better, energy, best_e)

        e_max, idx = best_e.max(dim=0)
        solutions = best_x[idx].cpu().numpy().reshape(1, -1)
        energies = np.array([float(e_max.cpu())])
        return solutions, energies

