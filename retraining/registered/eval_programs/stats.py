# -*- coding: utf-8 -*-
"""
stats.py -- the statistics of the frozen plan v3 (PLAN_REENTRENAMIENTO_BORRADOR_v3.md, sha256 bfac9242...cdd23), §4-§5.
PURE STDLIB (math, random): testable on the laptop.

  binom_sf / binom_cdf            exact binomial tails (log-space, any n)
  mcnemar_exact(b, c)             paired counts b = only model wrong, c = only reference wrong; exact two-sided and
                                  one-sided p (H: model better = b < c) and the mid-p versions
  clopper_pearson(k, n, conf)     exact interval for a proportion
  wilson(k, n, conf)              Wilson score interval (used by Newcombe)
  newcombe_paired(n11, n10, n01, n00, conf)
                                  Newcombe (1998) method 10 interval for the difference of two paired proportions
                                  p1 - p2 = (n10 - n01)/n  (Fagerland et al. 2014 recommend it)
  ler_ratio_upper(n_both, n_a, n_b, conf)
                                  §5.1: LER(A)/LER(B) = (n_both + n_a)/(n_both + n_b), upper limit by the exact
                                  conditional method (Clopper-Pearson on pi = n_a/(n_a + n_b), n_both fixed)
  mh_discordant_onesided(strata)  §5 H2a/H2c: Mantel-Haenszel test for matched pairs over strata = exact conditional
                                  binomial on the summed discordant counts (for 1:1 matched pairs the MH statistic
                                  reduces to sum(b) vs sum(c)); one-sided "A has fewer errors"
  sign_flip_test(deltas, n_perm, seed)
                                  §5 H1: one-sided sign-flip permutation test of the mean of the non-tied deltas
  bootstrap_mean_ci(deltas, n_boot, seed, conf)
  sign_test_onesided(wins, losses, ties)   seed-level robustness, ties counted against
  holm(pvalues, alpha)             kept for descriptive families (§4 E2 points)
"""
from __future__ import annotations

import math


def _logcomb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_pmf(k, n, p):
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(_logcomb(n, k) + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k, n, p):
    """P(X <= k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(0, k + 1)))


def binom_sf(k, n, p):
    """P(X >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(k, n + 1)))


def mcnemar_exact(b, c):
    """b: discordant pairs where the model is wrong and the reference right; c: the reverse."""
    m = b + c
    if m == 0:
        return {"m": 0, "p_two_sided": 1.0, "p_one_sided_model_better": 1.0, "midp_two_sided": 1.0,
                "midp_one_sided_model_better": 1.0}
    p_less = binom_cdf(b, m, 0.5)                    # P(X <= b): small when the model has few "only wrong"
    p_less_mid = p_less - 0.5 * binom_pmf(b, m, 0.5)
    lo = min(b, c)
    two = min(1.0, 2.0 * binom_cdf(lo, m, 0.5))
    two_mid = min(1.0, 2.0 * (binom_cdf(lo, m, 0.5) - 0.5 * binom_pmf(lo, m, 0.5)))
    return {"m": m, "p_two_sided": two, "p_one_sided_model_better": p_less, "midp_two_sided": two_mid,
            "midp_one_sided_model_better": p_less_mid}


def _bisect(f, lo, hi, it=200):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k, n, conf=0.95, one_sided_upper=False):
    """Exact interval; with one_sided_upper=True returns (0, upper) at one-sided level conf."""
    if n == 0:
        return (0.0, 1.0)
    a = 1.0 - conf if one_sided_upper else (1.0 - conf) / 2.0
    up = 1.0 if k == n else _bisect(lambda q: binom_cdf(k, n, q) <= a, k / n, 1.0)
    if one_sided_upper:
        return (0.0, up)
    lo = 0.0 if k == 0 else 1.0 - _bisect(lambda q: binom_cdf(n - k, n, q) <= a, (n - k) / n, 1.0)
    return (lo, up)


def wilson(k, n, conf=0.95):
    if n == 0:
        return (0.0, 1.0)
    z = _z(1.0 - (1.0 - conf) / 2.0)
    ph = k / n
    den = 1.0 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, cen - half), min(1.0, cen + half))


def _z(q):
    """Inverse standard normal CDF by bisection on erf (stdlib)."""
    return _bisect(lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) >= q, -40.0, 40.0)


def newcombe_paired(n11, n10, n01, n00, conf=0.95):
    """Newcombe (1998) method 10 for theta = p1 - p2, p1 = (n11 + n10)/n, p2 = (n11 + n01)/n."""
    n = n11 + n10 + n01 + n00
    if n == 0:
        return (-1.0, 1.0)
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = wilson(n11 + n10, n, conf)
    l2, u2 = wilson(n11 + n01, n, conf)
    th = p1 - p2
    a, b, c, d = n11, n10, n01, n00
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > n / 2.0:
            num = num - n / 2.0
        elif num < 0:
            num = num
        else:
            num = 0.0
        phi = num / math.sqrt(den)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (max(-1.0, th - dl), min(1.0, th + du))


def ler_ratio_upper(n_both, n_a, n_b, conf=0.975):
    """Upper one-sided limit (level conf) of LER(A)/LER(B), paired shots; n_a = only A wrong, n_b = only B wrong."""
    m = n_a + n_b
    if n_both + n_b == 0:
        return float("inf")
    if m == 0:
        return 1.0
    pu = clopper_pearson(n_a, m, conf, one_sided_upper=True)[1]
    den = n_both + m * (1.0 - pu)
    return float("inf") if den <= 0 else (n_both + m * pu) / den


def mh_discordant_onesided(strata):
    """strata: list of (b, c), b = only A wrong, c = only reference wrong.  One-sided p that A has fewer errors."""
    b = sum(int(s[0]) for s in strata)
    c = sum(int(s[1]) for s in strata)
    r = mcnemar_exact(b, c)
    return {"b": b, "c": c, "p_one_sided": r["p_one_sided_model_better"], "midp_one_sided": r["midp_one_sided_model_better"]}


def sign_flip_test(deltas, n_perm=100000, seed=20261201):
    """One-sided (mean > 0) sign-flip permutation test over the non-tied deltas; returns (p, n_nontied, mean)."""
    import numpy as np
    x = np.asarray([d for d in deltas if d != 0], dtype=np.float64)
    g = len(x)
    if g == 0:
        return {"p": 1.0, "n_nontied": 0, "mean": 0.0}
    obs = float(x.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    done = 0
    while done < n_perm:
        k = min(10000, n_perm - done)
        s = rng.choice((-1.0, 1.0), size=(k, g))
        cnt += int(((s * x).mean(axis=1) >= obs - 1e-15).sum())
        done += k
    return {"p": (cnt + 1) / (n_perm + 1), "n_nontied": g, "mean": obs}


def bootstrap_mean_ci(deltas, n_boot=10000, seed=20261201, conf=0.95):
    import numpy as np
    x = np.asarray(deltas, dtype=np.float64)
    if len(x) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    a = (1.0 - conf) / 2.0
    return (float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a)))


def sign_test_onesided(wins, losses, ties):
    """Seed-level sign test, ties counted against (as losses)."""
    n = wins + losses + ties
    return binom_sf(wins, n, 0.5)


def holm(pvalues, alpha=0.05):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    rej = [False] * len(pvalues)
    m = len(pvalues)
    for r, i in enumerate(order):
        if pvalues[i] <= alpha / (m - r):
            rej[i] = True
        else:
            break
    return rej
