"""CPU-only archive checks including synthetic CUDA failure injection."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import paired
from .check_paired import check, unpack


def driver(*args, code=0):
    out = io.StringIO()
    with patch.object(paired.sys, "argv", ["paired", *args]), contextlib.redirect_stdout(out):
        if paired.main() != code:
            raise AssertionError("unexpected driver exit")
    return list(map(json.loads, out.getvalue().splitlines()))


def verify(rows):
    return check(map(json.dumps, rows))


class Archive(unittest.TestCase):
    def test_cpu(self):
        for args in (["layout"], ["dense"], ["factor"], ["factor", "--weak"]):
            args += ["--device", "cpu", "--seed", "581392"]
            rows = driver(*args)
            self.assertNotIn("bits_format", rows[0])
            self.assertTrue(all("bits" not in r for r in rows))
            saved = driver(*args, "--save-bits")
            self.assertEqual(verify(saved), {"ok": 2})
            self.assertEqual([r["score"] for r in rows[1:]], [r["score"] for r in saved[1:]])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            driver("cut", "--device", "cpu", "--graph", "unused", "--save-bits")

    def test_archive(self):
        rows = driver("dense", "--device", "cpu", "--pairs", "2", "--seed", "581393",
                      "--save-bits", "--target", "0", "--ms", "1e-15")
        self.assertEqual(verify(rows), {"late": 4})
        for field, value in dict(method="long", order=1, seed=1, nbits=511, bits="aa",
                                 score=1, status="ok", quality=False, hit=True, ms=-1).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify([rows[0], rows[1] | {field: value}, *rows[2:]])
        for bad in [rows[:-1], rows + rows[-1:], [rows[0] | dict(maximize=True), *rows[1:]]]:
            with self.assertRaises(ValueError):
                verify(bad)
        # Changing actual content without changing length still requires a matching score.
        with self.assertRaises(ValueError):
            verify([rows[0], rows[1] | dict(bits="00"*64), *rows[2:]])
        self.assertEqual(unpack("8080", 9).tolist(), [0, 8])
        with self.assertRaises(ValueError):
            unpack("8081", 9)

    def test_owned_bits(self):
        # Empty and singleton masks can tie. Save the actual chosen index.
        host = torch.tensor([0, 1, 0])
        before = torch.get_rng_state()
        info = {"_capture": True}
        result = type("Result", (), dict(best_solution=host, best_energy=0))
        paired.checked(result, 3, lambda x: 0, info=info)
        host.zero_()
        self.assertEqual(info["_solution"].tolist(), [0, 1, 0])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_failure(self):
        def fake(rng, seed, device, info):
            def run(name):
                paired._snapshot(info, np.zeros(512), .25)
                if name == "plus":
                    raise RuntimeError("submitted")
                return .25
            return ("plus", "anytime"), run

        with patch.object(paired, "dense", fake), patch.object(torch, "cuda") as cuda:
            cuda.get_device_name.return_value = "mock"
            cuda.max_memory_allocated.return_value = 10
            args = ["dense", "--device", "cuda", "--pairs", "2", "--target", "0", "--save-bits"]
            rows = driver(*args, code=1)
            self.assertEqual(verify(rows), {"error": 2, "ok": 2})
            with self.assertRaises(ValueError):
                verify([rows[0], rows[1] | dict(bits="00"), *rows[2:]])
            for count in (0, 1, 3):
                cuda.synchronize.side_effect = [None]*count + [RuntimeError("device")]
                rows = driver(*args, code=1)
                self.assertEqual(verify(rows)["not_run"], 3-count//2)
                with self.assertRaises(ValueError):
                    verify([*rows[:-1], rows[-1] | dict(ms=0)])
            cuda.synchronize.side_effect = None
            cuda.max_memory_allocated.side_effect = RuntimeError("memory")
            self.assertEqual(verify(driver(*args, code=1)), {"device_error": 1, "not_run": 3})

    def test_contradictory_records(self):
        rows = driver("layout", "--device", "cpu", "--save-bits")
        for change in (dict(sync_error="RuntimeError", sync_message="failed"),
                       dict(memory_error="RuntimeError"), dict(message="failed"),
                       dict(torch_peak_allocated_bytes=1), dict(target_calls=64.0),
                       dict(score=None), dict(score=float("nan"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify([rows[0], rows[1] | change, rows[2]])
        for calls in (3, 1108, 99999):
            with self.assertRaises(ValueError):
                verify([rows[0], *(r | dict(source_calls=calls) for r in rows[1:])])

    def test_layout_streams(self):
        args = ["layout", "--device", "cpu", "--seed", "47", "--save-bits"]
        with patch.object(paired, "train_guarded_layout", wraps=paired.train_guarded_layout) as train:
            current = driver(*args)
        seed = train.call_args.kwargs["seed"]
        self.assertEqual(seed.spawn_key, (2,))
        expected = np.random.SeedSequence(47).spawn(3)[2]
        np.testing.assert_array_equal(np.random.default_rng(seed).random(64),
                                      np.random.default_rng(expected).random(64))
        self.assertEqual(verify(current), {"ok": 2})
        self.assertEqual(current[0]["layout_stream"], "mask-child-2")
        self.assertEqual(current[1]["generator"], "layout-v2")
        with patch.object(paired, "_layout_training_seed", lambda s: s):
            old = driver(*args)
        del old[0]["layout_stream"]
        for r in old[1:]:
            r["generator"] = "layout"
        self.assertEqual(verify(old), {"ok": 2})
        for bad in ([old[0], *current[1:]], [current[0], *old[1:]],
                    [current[0] | {"layout_stream": "unknown"}, *current[1:]]):
            with self.assertRaises(ValueError):
                verify(bad)
