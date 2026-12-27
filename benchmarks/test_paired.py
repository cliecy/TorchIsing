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


class CudaAccounting(unittest.TestCase):
    def simulate(self, fail_run=False, fail_sync=0, available=True, fail_peak=False, deadline=5):
        import contextlib
        import io
        import json
        from unittest.mock import patch
        from . import paired

        clock = 0
        calls = []
        syncs = 0

        def sync():
            nonlocal clock, syncs
            syncs += 1
            clock += 0.008
            if syncs == fail_sync:
                raise RuntimeError("drain failed")

        def dense(rng, seed, device, info):
            def run(name):
                nonlocal clock
                calls.append((seed, name))
                clock += 0.001
                if fail_run and len(calls) == 1:
                    raise ValueError("after submit")
                return -2
            return ("a", "b"), run

        out = io.StringIO()
        argv = "paired dense --device cuda --pairs 2 --seed 7 --ms 5 --target 0".split()
        argv[argv.index("--ms")+1] = str(deadline)
        with (patch.object(paired, "dense", dense),
              patch.object(paired, "perf_counter", lambda: clock),
              patch.object(paired.torch, "cuda") as cuda,
              patch.object(paired.sys, "argv", argv),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO())):
            cuda.is_available.return_value = available
            cuda.get_device_name.return_value = "mock"
            cuda.synchronize.side_effect = sync
            cuda.max_memory_allocated.return_value = 42
            if fail_peak:
                cuda.max_memory_allocated.side_effect = RuntimeError("stats unavailable")
            if not available:
                with self.assertRaises(SystemExit):
                    paired.main()
                cuda.synchronize.assert_not_called()
                self.assertFalse(calls)
                return
            rc = paired.main()
        rows = list(map(json.loads, out.getvalue().splitlines()))[1:]
        self.assertEqual([(r["seed"], r["method"]) for r in rows],
                         [(7, "a"), (7, "b"), (8, "b"), (8, "a")])
        return rc, rows, calls

    def test_submitted_failure(self):
        rc, rows, calls = self.simulate(True)
        self.assertEqual((rc, len(calls)), (1, 4))
        self.assertEqual(rows[0]["message"], "after submit")
        self.assertAlmostEqual(rows[0]["ms"], 9)
        self.assertFalse(rows[0]["hit"])
        self.assertEqual(rows[1]["status"], "late")
        self.assertTrue(rows[1]["quality"])
        self.assertFalse(rows[1]["hit"])

    def test_abort(self):
        for run_error in (False, True):
            rc, rows, calls = self.simulate(run_error, 2)
            self.assertEqual((rc, len(calls)), (1, 1))
            self.assertAlmostEqual(rows[0]["ms"], 9)
            self.assertEqual(rows[0]["sync_message"], "drain failed")
            if run_error:
                self.assertEqual(rows[0]["message"], "after submit")
            self.assertEqual([r["status"] for r in rows[1:]], ["not_run"] * 3)
            for r in rows:
                self.assertNotIn("torch_peak_allocated_bytes", r)
                self.assertNotIn("hit", r)

    def test_preflight_and_memory(self):
        self.simulate(available=False)
        for opts in (dict(fail_sync=1), dict(fail_peak=True)):
            rc, rows, calls = self.simulate(**opts)
            self.assertEqual(rc, 1)
            self.assertEqual(rows[0]["status"], "device_error")
            self.assertEqual(rows[-1]["status"], "not_run")
            self.assertLessEqual(len(calls), 1)

    def test_success(self):
        rc, rows, calls = self.simulate(deadline=12)
        self.assertEqual((rc, len(calls)), (0, 4))
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertTrue(row["hit"])
            self.assertEqual(row["torch_peak_allocated_bytes"], 42)
            self.assertAlmostEqual(row["ms"], 9)
