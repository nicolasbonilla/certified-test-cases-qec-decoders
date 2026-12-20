# -*- coding: utf-8 -*-
"""Pure tests (lists and stubs, no torch, no numpy) of certified_mix_v2, noise_mix, eval_fp16.round_half and
nvidia_patches' text patches.  Run: python -B test_certified_mix_v2.py"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certified_mix_v2 as cm  # noqa: E402
import eval_fp16  # noqa: E402
import noise_mix  # noqa: E402
import nvidia_patches  # noqa: E402

PRES = {"X": [[1, 1], [0, 2]], "Z": [[0, 3], [1, 1]]}     # stand-ins for presence channels 2, 3


def row(tag, b, i):
    return [tag, i] + PRES[b]


class StubGen(object):
    def __init__(self):
        self.flag = "inner"

    def generate_batch(self, step, batch_size, return_timing=False, profile_generator_subphases=False):
        b = "X" if step % 2 == 0 else "Z"
        X = [row("gen", b, (step, r)) for r in range(batch_size)]
        Y = [("genY", b, step, r) for r in range(batch_size)]
        return (X, Y, {"t": 0}) if return_timing else (X, Y)


def pool(nx=40, nz=30):
    return {b: ([row("fix" + b, b, i) for i in range(n)], [("fixY" + b, i) for i in range(n)])
            for b, n in (("X", nx), ("Z", nz))}


class TestV2(unittest.TestCase):
    def test_ranks_disjoint(self):
        g0 = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.05, seed=3, rank=0, world_size=2)
        g1 = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.05, seed=3, rank=1, world_size=2)
        for step in range(30):
            g0.generate_batch(step, 200)
            g1.generate_batch(step, 200)
            a, b = g0.last_selection["examples"], g1.last_selection["examples"]
            self.assertEqual(len(a), 10)
            self.assertEqual(len(b), 10)
            self.assertFalse(set(a) & set(b), (step, a, b))      # 2k = 20 <= n

    def test_fraction_exact_over_run_with_schedule(self):
        sched = lambda s: 512 if s < 80 else 2048           # noqa: E731
        plan = cm.ExposurePlan(0.02, sched, world_size=2)
        total = sum(sched(s) * 2 for s in range(500))
        got = sum(plan.k_world(s) for s in range(500))
        self.assertEqual(got, int(0.02 * total + 1e-9))
        g = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.02, seed=1, rank=1, world_size=2,
                                       batch_of_step=sched)
        n_fixed = 0
        for s in range(200):
            X, _ = g.generate_batch(s, sched(s))
            n_fixed += sum(1 for r in X if r[0].startswith("fix"))
        g0 = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.02, seed=1, rank=0, world_size=2,
                                        batch_of_step=sched)
        for s in range(200):
            X, _ = g0.generate_batch(s, sched(s))
            n_fixed += sum(1 for r in X if r[0].startswith("fix"))
        self.assertEqual(n_fixed, sum(plan.k_world(s) for s in range(200)))

    def test_expected_exposures(self):
        e = cm.expected_exposures(0.02, 10_000_000, 150, 120)
        self.assertAlmostEqual(e["X"], 200000 / 2 / 150)
        self.assertEqual(e["fixed_rows"], 200000)

    def test_deterministic_and_basis(self):
        a = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.1, seed=7)
        b = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.1, seed=7)
        for s in range(12):
            X1, Y1 = a.generate_batch(s, 50)
            X2, Y2 = b.generate_batch(s, 50)
            self.assertEqual((X1, Y1), (X2, Y2))
            bb = "X" if s % 2 == 0 else "Z"
            for x, y in zip(X1, Y1):
                if x[0].startswith("fix"):
                    self.assertEqual(x[0], "fix" + bb)
                    self.assertEqual(y, ("fixY" + bb, x[1]))

    def test_direct_batch_mixes_and_counts(self):
        g = cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.1, seed=7)
        X, _ = g.generate_direct_batch(0, 50)
        self.assertEqual(sum(1 for r in X if r[0].startswith("fix")), 5)
        self.assertEqual(sum(g.use_count["X"]), 5)
        self.assertEqual(g.flag, "inner")

    def test_layout_check(self):
        bad = {"X": ([["fixX", 0, [9, 9], [9, 9]]], [("y", 0)])}
        g = cm.CertifiedMixGeneratorV2(StubGen(), bad, frac=0.5, seed=1)
        with self.assertRaises(ValueError):
            g.generate_batch(0, 4)

    def test_rank_bounds(self):
        with self.assertRaises(ValueError):
            cm.CertifiedMixGeneratorV2(StubGen(), pool(), frac=0.1, seed=1, rank=2, world_size=2)


class TestNoiseMix(unittest.TestCase):
    def test_p_constant_over_pairs_and_deterministic(self):
        for s in range(0, 200, 2):
            self.assertEqual(noise_mix.p_for_step(5, s), noise_mix.p_for_step(5, s + 1))
        seq1 = [noise_mix.p_for_step(5, s) for s in range(400)]
        seq2 = [noise_mix.p_for_step(5, s) for s in range(400)]
        self.assertEqual(seq1, seq2)
        self.assertEqual(set(seq1), set(noise_mix.P_MIX))
        self.assertNotEqual(seq1, [noise_mix.p_for_step(6, s) for s in range(400)])

    def test_mix_dicts_scale_like_nvidia(self):
        cfg = {"a": 0.002, "b": 0.0002}
        m = noise_mix.mix_noise_dicts(cfg, 0.003)
        self.assertEqual(m[0.006]["a"], 0.002 * (0.006 / 0.003))
        self.assertEqual(m[0.003]["b"], 0.0002 * (0.003 / 0.003))

    def test_mixed_generator_routes(self):
        class G(object):
            def __init__(self, p):
                self.p = p

            def generate_batch(self, step, batch_size):
                return ([self.p] * batch_size, [0] * batch_size)
        mg = noise_mix.MixedNoiseGenerator({p: G(p) for p in noise_mix.P_MIX}, seed=9)
        for s in range(20):
            X, _ = mg.generate_batch(s, 3)
            self.assertEqual(X[0], noise_mix.p_for_step(9, s))


class TestFp16AndPatches(unittest.TestCase):
    def test_round_half(self):
        self.assertEqual(eval_fp16.round_half(1.0), 1.0)
        self.assertEqual(eval_fp16.round_half(1.0 + 2 ** -11), 1.0)            # tie -> even
        self.assertEqual(eval_fp16.round_half(1.0 + 3 * 2 ** -11), 1.0 + 2 ** -9)
        self.assertEqual(eval_fp16.round_half(0.1), 0.0999755859375)

    def test_seed_patch_text(self):
        src = ("    import random\n    if dist.rank == 0:\n        base_seed = random.randint(0, 2**31 - 1)\n"
               "    else:\n        base_seed = 0\n\n    if dist.rank == 0:\n"
               "        print(f\"🎲 Random base seed for this session: {base_seed}\")\n")
        new = nvidia_patches.patch_train_seed(src)
        self.assertIn('int(os.environ["PREDECODER_BASE_SEED"])', new)
        self.assertIn("torch.manual_seed(_patch_s)", new)
        self.assertNotIn("random.randint(0, 2**31 - 1)", new)

    def test_generator_patch_text(self):
        src = ("        seed = int(base_seed) + int(self.global_rank) * 1_000_000 + int(seed_offset)\n"
               "        trainX, trainY = sim.generate_batch(batch_size=int(batch_size))\n")
        new = nvidia_patches.patch_generator_seed(src)
        self.assertIn("self._patch_seed = seed", new)
        self.assertIn("seed=int(self._patch_seed + int(step))", new)

    def test_generator_patch_hashed_text(self):
        src = ("        seed = int(base_seed) + int(self.global_rank) * 1_000_000 + int(seed_offset)\n"
               "        trainX, trainY = sim.generate_batch(batch_size=int(batch_size))\n")
        new = nvidia_patches.patch_generator_seed_hashed(src)
        self.assertIn("self._patch_key = '%d/%d/%d'", new)
        self.assertIn("seed=_p2s", new)
        self.assertIs(nvidia_patches.PATCHES[1][1], nvidia_patches.patch_generator_seed_hashed)

    def test_batch_patch_text(self):
        src = "    merged.batch_schedule.initial = 512\n"
        self.assertIn("2048", nvidia_patches.patch_batch_schedule(src))


if __name__ == "__main__":
    unittest.main(verbosity=1)
