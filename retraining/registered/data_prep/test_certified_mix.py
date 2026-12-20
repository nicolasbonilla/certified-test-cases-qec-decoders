# -*- coding: utf-8 -*-
"""Pure tests of certified_mix.py (plain Python lists and stubs; no torch).  Run: python -B test_certified_mix.py"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certified_mix as cm  # noqa: E402


class StubGen(object):
    """Mimics QCDataGeneratorTorch.generate_batch: basis by step parity; rows tagged ('gen', basis, step, r)."""

    def __init__(self, timing=False):
        self.timing = timing
        self.calls = 0
        self.some_flag = "inner-attr"

    def generate_batch(self, step, batch_size, return_timing=False, profile_generator_subphases=False):
        self.calls += 1
        b = "X" if step % 2 == 0 else "Z"
        X = [("gen", b, step, r) for r in range(batch_size)]
        Y = [("genY", b, step, r) for r in range(batch_size)]
        if return_timing:
            return X, Y, {"generator_total_s": 0.0}
        return X, Y


def pool(nx=7, nz=3):
    return {"X": ([("fixX", i) for i in range(nx)], [("fixXY", i) for i in range(nx)]),
            "Z": ([("fixZ", i) for i in range(nz)], [("fixZY", i) for i in range(nz)])}


class TestMix(unittest.TestCase):
    def test_fraction_and_basis(self):
        g = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.05, seed=1)
        for step in range(20):
            X, Y = g.generate_batch(step=step, batch_size=100)
            b = "X" if step % 2 == 0 else "Z"
            fixed = [r for r in X if r[0].startswith("fix")]
            self.assertEqual(len(fixed), 5)
            self.assertTrue(all(r[0] == "fix" + b for r in fixed))
            # inputs and targets replaced at the same rows with the same example
            for x, y in zip(X, Y):
                if x[0].startswith("fix"):
                    self.assertEqual(y, ("fix" + b + "Y", x[1]))
                else:
                    self.assertEqual(x[1:], y[1:])
                    self.assertEqual(x[1], b)

    def test_deterministic_per_seed(self):
        a = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.1, seed=7)
        b = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.1, seed=7)
        c = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.1, seed=8)
        outs_a = [a.generate_batch(s, 64) for s in range(10)]
        outs_b = [b.generate_batch(s, 64) for s in reversed(range(10))][::-1]   # order of calls is irrelevant
        outs_c = [c.generate_batch(s, 64) for s in range(10)]
        self.assertEqual(outs_a, outs_b)
        self.assertNotEqual(outs_a, outs_c)

    def test_zero_fraction_is_identity(self):
        inner = StubGen()
        g = cm.CertifiedMixGenerator(inner, pool(), frac=0.0, seed=1)
        self.assertEqual(g.generate_batch(3, 50), StubGen().generate_batch(3, 50))

    def test_more_slots_than_examples(self):
        g = cm.CertifiedMixGenerator(StubGen(), pool(nx=7, nz=3), frac=0.5, seed=2)
        X, _ = g.generate_batch(1, 20)            # Z batch, k = 10 > 3 examples
        fixed = [r[1] for r in X if r[0] == "fixZ"]
        self.assertEqual(len(fixed), 10)
        self.assertEqual(set(fixed), {0, 1, 2})
        counts = [fixed.count(i) for i in range(3)]
        self.assertTrue(max(counts) - min(counts) <= 1)   # whole permutations first

    def test_timing_tuple_and_kwargs_forwarded(self):
        g = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.1, seed=1)
        out = g.generate_batch(step=0, batch_size=30, return_timing=True, profile_generator_subphases=False)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[2], {"generator_total_s": 0.0})

    def test_attribute_forwarding(self):
        g = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.1, seed=1)
        self.assertEqual(g.some_flag, "inner-attr")
        with self.assertRaises(AttributeError):
            g.does_not_exist

    def test_pool_not_mutated_and_missing_basis(self):
        p = pool()
        snap = repr(p)
        g = cm.CertifiedMixGenerator(StubGen(), {"X": p["X"]}, frac=0.2, seed=3)
        X1, _ = g.generate_batch(1, 40)            # Z step, no Z pool: unchanged batch
        self.assertEqual(X1, StubGen().generate_batch(1, 40)[0])
        g.generate_batch(0, 40)
        self.assertEqual(repr(p), snap)

    def test_uniform_use_over_many_steps(self):
        g = cm.CertifiedMixGenerator(StubGen(), pool(nx=7, nz=3), frac=0.04, seed=11)
        for s in range(0, 4000, 2):                # X steps only
            g.generate_batch(s, 100)
        u = g.use_count["X"]
        mean = sum(u) / len(u)
        self.assertEqual(sum(u), 2000 * 4)
        self.assertTrue(all(abs(v - mean) < 0.1 * mean for v in u), u)

    def test_select_pure_and_bounds(self):
        self.assertEqual(cm.select(1, 5, 100, "X", 7, 0.05), cm.select(1, 5, 100, "X", 7, 0.05))
        pos, idx = cm.select(1, 5, 100, "X", 7, 0.05)
        self.assertEqual(len(pos), 5)
        self.assertEqual(len(set(pos)), 5)
        self.assertTrue(all(0 <= p < 100 for p in pos) and all(0 <= i < 7 for i in idx))
        with self.assertRaises(ValueError):
            cm.select(1, 5, 100, "X", 7, 1.5)
        self.assertEqual(cm.select(1, 5, 100, "X", 0, 0.5), ([], []))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            cm.CertifiedMixGenerator(StubGen(), {"Y": ([1], [1])}, frac=0.1, seed=1)
        with self.assertRaises(ValueError):
            cm.CertifiedMixGenerator(StubGen(), {"X": ([1, 2], [1])}, frac=0.1, seed=1)
        with self.assertRaises(ValueError):
            cm.CertifiedMixGenerator(StubGen(), pool(), frac=-0.1, seed=1)

    def test_last_selection_recorded(self):
        g = cm.CertifiedMixGenerator(StubGen(), pool(), frac=0.1, seed=1)
        X, _ = g.generate_batch(4, 50)
        sel = g.last_selection
        self.assertEqual(sel["basis"], "X")
        for p, i in zip(sel["positions"], sel["examples"]):
            self.assertEqual(X[p], ("fixX", i))


if __name__ == "__main__":
    unittest.main(verbosity=1)
