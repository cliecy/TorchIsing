"""Support for self-contained regression tests."""


import simulated_bifurcation as sb
import torch


class External:
    def __init__(self, a, h, c, aux=0):
        raw = a.cuda()
        self.spin = h is not None
        self.objective = {"offset": torch.tensor(c, device="cuda", dtype=torch.double)}
        if self.spin:
            field = h.cuda()
            self.objective.update(J=raw, linear=field)
            j = -2 * raw.float()
        else:
            self.objective.update(Q=raw)
            j = -0.5 * raw.float()
            field = 0.25 * (raw.sum(0) + raw.sum(1))
        self.aux = aux
        if aux:
            # Exchangeable auxiliary spins reduce the norm of the
            # field column. Their optimal signs agree for fixed s.
            self.field = field.float()
            n = len(j)
            padded = j.new_zeros(n + aux, n + aux)
            padded[:n, :n] = j
            padded[:n, n:] = -self.field[:, None] / aux
            padded[n:, :n] = -self.field[None, :] / aux
            j, field = padded, None
        self.model = sb.Ising(j, field, dtype=torch.float32, device="cuda")

    def sample(self, seed, stage, dt=1.0):
        r, t, _ = stage
        torch.manual_seed(seed)
        sb.set_env(time_step=dt, pressure_slope=1.0 / (dt * t))
        y = self.model.minimize(
            agents=r, max_steps=t, early_stopping=False, verbose=False
        ).T
        return self.decode(y)

    def decode(self, y):
        # The package samples signs. Ignore auxiliary votes and choose
        # the lower-field orientation of the physical spins.
        if self.aux:
            y = y[:, : -self.aux]
            y = y * torch.where((y @ self.field) > 0, -1.0, 1.0)[:, None]
        return y if self.spin else (y + 1) / 2
