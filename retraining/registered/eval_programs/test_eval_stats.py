# -*- coding: utf-8 -*-
"""Pure tests of stats.py (stdlib functions only; the numpy ones are tested on Kaggle).  python -B test_eval_stats.py"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as ST  # noqa: E402


class T(unittest.TestCase):
    def test_binom(self):
        self.assertAlmostEqual(ST.binom_cdf(0, 10, 0.5), 0.5 ** 10)
        self.assertAlmostEqual(ST.binom_sf(10, 10, 0.5), 0.5 ** 10)
        self.assertAlmostEqual(ST.binom_cdf(5, 10, 0.5) + ST.binom_sf(6, 10, 0.5), 1.0)
        self.assertAlmostEqual(sum(ST.binom_pmf(k, 2000, 0.01) for k in range(2001)), 1.0, places=9)

    def test_mcnemar(self):
        r = ST.mcnemar_exact(0, 10)
        self.assertAlmostEqual(r["p_one_sided_model_better"], 0.5 ** 10)
        self.assertAlmostEqual(r["p_two_sided"], 2 * 0.5 ** 10)
        self.assertLess(r["midp_two_sided"], r["p_two_sided"])
        self.assertEqual(ST.mcnemar_exact(0, 0)["p_two_sided"], 1.0)
        self.assertAlmostEqual(ST.mcnemar_exact(5, 5)["p_two_sided"], 1.0)

    def test_clopper_pearson(self):
        lo, up = ST.clopper_pearson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(up, 1 - 0.025 ** (1 / 10), places=6)     # 0.30850
        lo, up = ST.clopper_pearson(10, 10)
        self.assertAlmostEqual(lo, 0.025 ** (1 / 10), places=6)
        _, u1 = ST.clopper_pearson(3, 50, 0.975, one_sided_upper=True)
        _, u2 = ST.clopper_pearson(3, 50, 0.95)
        self.assertAlmostEqual(u1, u2, places=9)                          # one-sided 97.5 % = two-sided 95 % upper

    def test_wilson(self):
        lo, up = ST.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(up, 0.7634, places=3)

    def test_newcombe(self):
        lo, up = ST.newcombe_paired(30, 10, 5, 55)
        th = (10 - 5) / 100
        self.assertTrue(lo < th < up)
        lo2, up2 = ST.newcombe_paired(30, 5, 10, 55)
        self.assertAlmostEqual(lo, -up2, places=9)
        self.assertAlmostEqual(up, -lo2, places=9)

    def test_ler_ratio_upper(self):
        self.assertEqual(ST.ler_ratio_upper(100, 0, 0), 1.0)
        u = ST.ler_ratio_upper(2000, 300, 300, 0.975)
        self.assertTrue(1.0 < u < 1.1)
        self.assertTrue(ST.ler_ratio_upper(2000, 200, 400, 0.975) < 1.0)
        self.assertTrue(ST.ler_ratio_upper(2000, 400, 200, 0.975) > 1.05)

    def test_mh(self):
        r = ST.mh_discordant_onesided([(1, 9), (0, 10)])
        self.assertEqual((r["b"], r["c"]), (1, 19))
        self.assertLess(r["p_one_sided"], 0.001)

    def test_sign_and_holm(self):
        self.assertAlmostEqual(ST.sign_test_onesided(6, 0, 0), 0.5 ** 6)
        self.assertAlmostEqual(ST.sign_test_onesided(5, 0, 1), 7 * 0.5 ** 6)
        self.assertEqual(ST.holm([0.001, 0.02, 0.04], 0.05), [True, True, True])
        self.assertEqual(ST.holm([0.03, 0.02, 0.04], 0.05), [False, False, False])

    def test_power_claim_h2b(self):
        # §5.1: with E = 2,600 A0 errors per list and six lists, at a true ratio 1 with m = E discordants, the
        # upper 97.5 % limit is below 1.05 (the approximate claim, checked on the expected counts).
        E, lists = 2600, 6
        nb = E * lists // 2
        u = ST.ler_ratio_upper(nb, (E * lists - nb) // 2, (E * lists - nb) // 2, 0.975)
        self.assertLess(u, 1.05)
        self.assertTrue(math.isfinite(u))


if __name__ == "__main__":
    unittest.main(verbosity=1)
