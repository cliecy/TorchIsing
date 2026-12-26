"""Synthetic exploratory CPU cases, independent of confirmation inputs."""


import torch


def sample(family, seed, n=8192):
    g = torch.Generator().manual_seed(seed)

    def draw(*s):
        return torch.randn(s, generator=g, dtype=torch.double)

    b = 1 if family == "fit" else 3
    v = draw(b, n, 8) / 8**0.5
    w = draw(b, n)
    if family == "fit":
        h = draw(8, 14) / 8**0.5
        y = draw(n, 3) @ draw(3, 14) / 3**0.5 + 0.15 * draw(n, 14)
        for _ in range(7):
            v[0] -= 0.12 * (v[0] @ h - y) @ h.T
    else:
        w[0] = 0.5 * (v[0].square().sum(1) - v[0] @ v[0].sum(0))
        v[1] *= torch.logspace(-2, 2, 8)
        v[2, :, 1] = v[2, :, 0] + 0.00002 * v[2, :, 1]
    return v, w
