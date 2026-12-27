import unittest, itertools
import numpy as np
import torch
from importlib.metadata import version, PackageNotFoundError

try:
    if version("simulated-bifurcation") != "2.0.0":
        raise unittest.SkipTest("requires simulated-bifurcation 2.0.0")
except PackageNotFoundError:
    raise unittest.SkipTest("optional simulated-bifurcation missing")

from .demo import model, rank, configure, run, sb


class TestSigns(unittest.TestCase):
    def test_all(self):
        n = 7
        rng = np.random.default_rng(893310)
        q = np.triu(rng.integers(-5, 6, (n, n)), 1).astype("f")
        pool = np.array(list(itertools.product([-1, 1], repeat=n)), dtype="f")
        for h in (np.zeros(n, "f"), rng.integers(-6, 7, n).astype("f")):
            for sign in (1, -1):
                m, a, b = model(q, h, sign, "cpu")
                j = m.as_simulated_bifurcation_tensor().numpy().astype(float)
                energy = lambda x: float(x @ q @ x + h @ x)
                for s in pool:
                    y = np.r_[s, np.ones(len(j) - n)]
                    self.assertEqual(-0.5 * y @ j @ y, sign * energy(s))
                x, v = rank(torch.tensor(pool.T), a, b)
                self.assertEqual(float(v), min(sign * energy(s) for s in pool))
                self.assertEqual(float(v), sign * energy(x.numpy()))
                configure(0.25, 160)
                z = run(m, 3902, 160, "discrete")
                x, v = rank(z, a, b)
                self.assertEqual(float(v), sign * energy(x.numpy()))
        configure(None, 160)
        self.assertEqual(sb.get_env()["time_step"], 0.1)
