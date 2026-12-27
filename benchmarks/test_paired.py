"""Offline checks for the local graph adapter. Run from the source root."""
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np

import torch

from .paired import checked, load_cut


class IntegerGraph(unittest.TestCase):
    def test_one_unit_error(self):
        result = SimpleNamespace(best_solution=torch.tensor([0, 1]), best_energy=2**49)
        with self.assertRaises(ValueError):
            checked(result, 2, lambda x: 2**49 + 1, integer=True)

    def test_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.npz"
            data = dict(n=4, i=[0, 2], j=[1, 1], w=[-2, 3])
            np.savez(path, **data)
            n, i, j, w = load_cut(path)
            self.assertEqual(n, 4)
            self.assertEqual(w.tolist(), [-2, 3])
            for change in (dict(n=0), dict(w=[1.0, 2.0]), dict(i=[0]),
                           dict(i=[1, 2]), dict(j=[4, 1]), dict(i=[0, 1], j=[1, 0]),
                           dict(w=np.array([0, 2**64-1], dtype=np.uint64)),
                           dict(w=np.array([1, 2], dtype=object))):
                np.savez(path, **(data | change))
                with self.assertRaises(ValueError):
                    load_cut(path)
