"""Proof generation tests with independent synthetic objectives."""
import io
import itertools
import unittest

import numpy as np

from . import score_upper
from .prove import demo, propose


def exact_small(inputs, cost):
    x, y, v, t, k = inputs
    best = -np.inf
    for mask in itertools.product((False, True), repeat=x.shape[1]):
        subset = np.flatnonzero(mask + (True,))
        a = np.column_stack((x/16, np.ones(len(x))))[:, subset]
        z = np.column_stack((v/16, np.ones(len(v))))[:, subset]
        b = np.linalg.lstsq(np.vstack((a, np.eye(len(subset))*np.sqrt(2))),
                            np.vstack((np.eye(k)[y], np.zeros((len(subset), k)))),
                            rcond=None)[0]
        loss = ((z @ b - np.eye(k)[t])**2).sum() + cost*sum(mask)
        best = max(best, 1-loss/len(v))
    return best


class Generation(unittest.TestCase):
    def test_full_and_truncated(self):
        inputs = demo()
        for cost in (.0, .125, 1.6875):
            best = exact_small(inputs, cost)
            for limit in (1, 7, 31):
                proof = propose(*inputs, cost=cost, limit=limit)
                upper, count = score_upper(io.BytesIO(proof), *inputs, cost=cost)
                self.assertEqual(count,limit)
                self.assertGreaterEqual(upper,best)
                if limit==31:
                    self.assertLess(upper-best,1e-7)

    def test_null_columns_and_stop(self):
        x,y,v,t,k = demo()
        x[:,0] = 0
        inputs = x,y,v,t,k
        proof = propose(*inputs, cost=.25, stop_below=100.)
        upper, count = score_upper(io.BytesIO(proof),*inputs,cost=.25)
        self.assertEqual(count,1)
        self.assertGreaterEqual(upper,exact_small(inputs,.25))
        with self.assertRaises(ValueError):
            propose(*inputs,cost=-1.)
