#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
f_stats.py -- the statistics of MEASUREMENT F (PLAN_MEDIDA_F.md section 4) and the sentences F.01 to F.05, applied
mechanically.  STANDARD LIBRARY ONLY (no scipy, no numpy, no mpmath): a reader can run it anywhere.

WHAT IS COMPUTED, from the four counts of a table (one basis at one p, or the two bases of a p together)
    n00 both right, n10 pipeline wrong only, n01 matcher wrong only, n11 both wrong;  N = n00 + n10 + n01 + n11

  * the logical errors of the pipeline  E_P = n10 + n11  and of the matcher  E_M = n01 + n11, the two rates E_P / N
    and E_M / N, each with its EXACT 95 % binomial interval (Clopper-Pearson: two-sided, 2.5 % in each tail);
  * the EXACT two-sided binomial test of n10 against n01 (the sign test on the discordant pairs): under the null
    hypothesis each discordant shot is 'pipeline wrong only' with probability 1/2;
        p-value = min(1, 2 * P(X <= min(n10, n01))),   X ~ Binomial(n10 + n01, 1/2)
    (for probability 1/2 the distribution is symmetric, so this is also the sum of the probabilities of all outcomes
    not more probable than the observed one);
  * the ratio of the two rates and its interval: see ratio_with_interval(), which says exactly how.

HOW "EXACT" IS EVALUATED
  The sign test is computed in exact integer arithmetic (a sum of binomial coefficients over 2^m) whenever the number
  of discordant shots is at most SIGN_EXACT_MAX, and converted to a double at the end.  The Clopper-Pearson limits
  are the roots of the exact binomial tail equations; the tails are summed in double precision from the observed
  count outwards (terms decrease there, so the sum is stable), the binomial coefficient is a compensated sum of
  logarithms (math.fsum) for counts up to LOG_COMB_SUM_MAX and lgamma beyond, and the root is found by bisection down
  to the last bit.  The tests compare them with closed forms (0 of n, n of n), with an independent sum that uses
  math.comb, and with scipy and mpmath where those happen to be installed.  Relative accuracy: about 1e-10 or better
  for counts up to LOG_COMB_SUM_MAX (the case of every table of this measurement), about 1e-7 beyond.

THE THREE PAIRS OF DISCORDANT COUNTS (plan section 2, "What follows from the sample, fixed now"; second text)
  three_pairs() gives, for one p (two bases together): (i) the final n10, n01 (double precision on the discordant
  shots); (ii) the screen's alone; (iii) the final ones plus, per direction, the changes implied for the concordant
  in-margin shots (the changes observed in the re-evaluated sample, scaled by the inverse of the sampled fraction).
  Its docstring says exactly how.  "F.01 or F.02 is said for a p only if the test rejects, in the same direction, for
  all three pairs; otherwise F.03 is said, with the three p-values."

THE SENTENCES (section 4, "Sentences fixed now, per p (two bases together)")
  sentences_for_p() gives F.01 to F.04 for one p, crossing() gives F.05 over the values of p.  The level of the test
  is 0.05 / 4 = 0.0125 per p; the test "rejects" when its p-value is BELOW that level.  The ratio and its interval
  are those of pair (i); the interval is CONDITIONAL on the number of discordant shots and on the number of shots on
  which both are wrong, and is called conditional wherever it is printed.  ONLY the test of the two bases together
  decides a sentence: a test per basis, and the two looser readings of F.05, are DESCRIPTIVE, NOT A SENTENCE.
"""
from __future__ import annotations

import functools
import math

CONF = 0.95
ALPHA_PER_P = 0.05 / 4.0
DESCRIPTIVE = "descriptive, not a sentence"
CONDITIONAL = ("conditional on the number of discordant shots and on the number of shots on which both are wrong "
               "(their own sampling variation is not in it)")
SIGN_EXACT_MAX = 200000          # discordant shots up to which the sign test is exact integer arithmetic
LOG_COMB_SUM_MAX = 20000         # min(k, n - k) up to which log C(n, k) is a compensated sum of logarithms
_TAIL_EPS = 1e-18


# ----------------------------------------------------------------------------
# binomial tails
# ----------------------------------------------------------------------------

@functools.lru_cache(maxsize=4096)
def log_comb(n, k):
    """log of the binomial coefficient C(n, k)."""
    n, k = int(n), int(k)
    if k < 0 or k > n:
        raise ValueError("C(%d, %d) is not defined here" % (n, k))
    k = min(k, n - k)
    if k == 0:
        return 0.0
    if k <= LOG_COMB_SUM_MAX:
        return math.fsum(math.log((n - k + j) / j) for j in range(1, k + 1))
    return math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)


def _log_pmf(k, n, p):
    return log_comb(n, k) + k * math.log(p) + (n - k) * math.log1p(-p)


def _sum_down(k, n, p):
    """sum_{i = 0..k} pmf(i), summed from i = k downwards.  Used when k <= (n + 1) p: the terms decrease."""
    if k < 0:
        return 0.0
    lt = _log_pmf(k, n, p)
    if lt < -745.0:
        return 0.0
    t = math.exp(lt)
    s = t
    r = (1.0 - p) / p
    i = k
    while i > 0:
        rho = (i / (n - i + 1.0)) * r
        t *= rho
        s += t
        i -= 1
        if rho < 1.0 and t * rho <= (1.0 - rho) * s * _TAIL_EPS:
            break
    return s


def _sum_up(k, n, p):
    """sum_{i = k..n} pmf(i), summed from i = k upwards.  Used when k >= (n + 1) p: the terms decrease."""
    if k > n:
        return 0.0
    lt = _log_pmf(k, n, p)
    if lt < -745.0:
        return 0.0
    t = math.exp(lt)
    s = t
    r = p / (1.0 - p)
    i = k
    while i < n:
        rho = ((n - i) / (i + 1.0)) * r
        t *= rho
        s += t
        i += 1
        if rho < 1.0 and t * rho <= (1.0 - rho) * s * _TAIL_EPS:
            break
    return s


def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    k, n = int(k), int(n)
    if n < 0 or not (0.0 <= p <= 1.0):
        raise ValueError("binomial with n=%r, p=%r" % (n, p))
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    if k <= (n + 1.0) * p:
        return min(1.0, _sum_down(k, n, p))
    return max(0.0, 1.0 - _sum_up(k + 1, n, p))


def binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)  (note: 'greater or EQUAL')."""
    k, n = int(k), int(n)
    if n < 0 or not (0.0 <= p <= 1.0):
        raise ValueError("binomial with n=%r, p=%r" % (n, p))
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if k >= (n + 1.0) * p:
        return min(1.0, _sum_up(k, n, p))
    return max(0.0, 1.0 - _sum_down(k - 1, n, p))


def _bisect(f, increasing):
    """The root in [0, 1] of a monotone f, to the last bit of a double."""
    lo, hi = 0.0, 1.0
    for _ in range(2200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if (f(mid) < 0.0) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k, n, conf=CONF):
    """The exact (Clopper-Pearson) two-sided interval for a binomial proportion: (lower, upper) with
        P(X >= k | lower) = (1 - conf) / 2      (lower = 0 when k = 0)
        P(X <= k | upper) = (1 - conf) / 2      (upper = 1 when k = n)
    conf = 0.95 gives 2.5 % in each tail.  n = 0 gives (0, 1)."""
    k, n = int(k), int(n)
    if n < 0 or k < 0 or k > n:
        raise ValueError("k of n with k=%r, n=%r" % (k, n))
    if not (0.0 < conf < 1.0):
        raise ValueError("the confidence must be between 0 and 1")
    if n == 0:
        return 0.0, 1.0
    a = (1.0 - conf) / 2.0
    if k == 0:
        lo = 0.0
    elif k == n:
        lo = math.exp(math.log(a) / n)
    else:
        lo = _bisect(lambda p: binom_sf(k, n, p) - a, True)
    if k == n:
        hi = 1.0
    elif k == 0:
        hi = -math.expm1(math.log(a) / n)
    else:
        hi = _bisect(lambda p: binom_cdf(k, n, p) - a, False)
    return lo, hi


# ----------------------------------------------------------------------------
# the sign test on the discordant pairs
# ----------------------------------------------------------------------------

def sign_test(n10, n01):
    """The exact two-sided binomial test of n10 against n01 (module docstring).  Returns
    {'n10', 'n01', 'discordant', 'p_value', 'method'}.  With no discordant shot the p-value is 1 (nothing to test)."""
    n10, n01 = int(n10), int(n01)
    if n10 < 0 or n01 < 0:
        raise ValueError("negative counts")
    m = n10 + n01
    lo = min(n10, n01)
    out = {"n10": n10, "n01": n01, "discordant": m}
    if m == 0:
        out.update({"p_value": 1.0, "method": "no discordant shot: nothing to test"})
        return out
    if m <= SIGN_EXACT_MAX:
        c = 1
        s = 1
        for i in range(lo):
            c = c * (m - i) // (i + 1)
            s += c
        num, den = 2 * s, 1 << m
        out.update({"p_value": 1.0 if num >= den else num / den,
                    "method": "exact integer arithmetic: 2 * sum_{i <= min(n10, n01)} C(n10 + n01, i) / 2^(n10 + n01)"})
        return out
    out.update({"p_value": min(1.0, 2.0 * binom_cdf(lo, m, 0.5)),
                "method": "2 * P(X <= min(n10, n01)), the tail summed in double precision (more than %d discordant "
                          "shots)" % (SIGN_EXACT_MAX,)})
    return out


# ----------------------------------------------------------------------------
# the ratio of the two rates
# ----------------------------------------------------------------------------

def ratio_with_interval(n10, n01, n11, conf=CONF):
    """The ratio of the two logical error rates and its interval, EXACTLY AS FOLLOWS (PLAN_MEDIDA_F.md section 4:
    "the ratio of the two rates with a 95 % interval obtained from the exact interval for n10 / (n10 + n01)").

    Counts on the same N shots: n10 = pipeline wrong only, n01 = matcher wrong only, n11 = both wrong (the
    concordant-wrong shots).  The pipeline made E_P = n10 + n11 logical errors and the matcher E_M = n01 + n11.

      ratio      R = (E_P / N) / (E_M / N) = (n10 + n11) / (n01 + n11)          (N cancels)
                 not defined when E_M = 0.
      interval   m = n10 + n01 is the number of discordant shots.  Given m, n10 is Binomial(m, theta) with
                 theta = the probability that a discordant shot is 'pipeline wrong only'.  [theta_L, theta_U] is the
                 exact (Clopper-Pearson) interval for theta from n10 of m, at the level conf, two-sided.  With m AND
                 n11 HELD AT THEIR OBSERVED VALUES, the ratio as a function of theta is
                     R(theta) = (theta * m + n11) / ((1 - theta) * m + n11),
                 which increases with theta, and R(n10 / m) = R.  The interval reported is
                     [ R(theta_L), R(theta_U) ];
                 its upper end is infinite when (1 - theta_U) * m + n11 = 0 (only when n01 = 0 and n11 = 0).

    So the concordant-wrong shots enter as the same constant n11 in the numerator and in the denominator: the more
    of them, the closer to 1 both the ratio and its interval.  What the interval covers is the split of the
    discordant shots; it is conditional on m and on n11 (their own sampling variation is not in it), which is what
    "obtained from the exact interval for n10 / (n10 + n01)" gives and nothing more.  With m = 0 there is no
    discordant shot and no interval is given.

    Returns {'value', 'interval', 'upper_is_infinite', 'theta', 'theta_interval', 'conf', 'note',
    'interval_is'}; a value that is not defined, or infinite, is None (JSON has no infinity) and the note says
    which.  'interval_is' holds the word CONDITIONAL and what it is conditional on (plan section 4)."""
    n10, n01, n11 = int(n10), int(n01), int(n11)
    if min(n10, n01, n11) < 0:
        raise ValueError("negative counts")
    m = n10 + n01
    e_p, e_m = n10 + n11, n01 + n11
    out = {"value": None, "interval": None, "upper_is_infinite": False, "theta": None, "theta_interval": None,
           "conf": conf, "note": None, "pipeline_errors": e_p, "matcher_errors": e_m, "discordant": m,
           "interval_is": CONDITIONAL}
    notes = []
    if e_m > 0:
        out["value"] = e_p / e_m
    elif e_p > 0:
        notes.append("the ratio is infinite: PyMatching alone made no logical error and the pipeline made %d" % (e_p,))
    else:
        notes.append("the ratio is not defined: neither made a logical error")
    if m == 0:
        notes.append("no discordant shot: no interval is given")
        out["note"] = "; ".join(notes)
        return out
    th_lo, th_hi = clopper_pearson(n10, m, conf)
    out["theta"] = n10 / m
    out["theta_interval"] = [th_lo, th_hi]

    def r_of(theta):
        den = (1.0 - theta) * m + n11
        if den <= 0.0:
            return None
        return (theta * m + n11) / den

    lo, hi = r_of(th_lo), r_of(th_hi)
    if hi is None:
        out["upper_is_infinite"] = True
        notes.append("the upper end of the interval is infinite (no shot on which the matcher alone was wrong, and "
                     "none on which both were)")
    out["interval"] = [lo, hi]
    out["note"] = "; ".join(notes) if notes else None
    return out


# ----------------------------------------------------------------------------
# one table
# ----------------------------------------------------------------------------

def _rate(k, n, conf):
    lo, hi = clopper_pearson(k, n, conf)
    return {"errors": int(k), "shots": int(n), "rate": (k / n) if n > 0 else None, "interval": [lo, hi],
            "conf": conf, "method": "Clopper-Pearson, two-sided (%.4g %% in each tail)" % (50.0 * (1.0 - conf),)}


def table_statistics(counts, conf=CONF, alpha=ALPHA_PER_P):
    """Everything section 4 asks of one table.  counts: {'both_right', 'pipeline_wrong_only', 'matcher_wrong_only',
    'both_wrong'}.  Returns a dict (JSON-ready: no NaN, no infinity)."""
    n00, n10 = int(counts["both_right"]), int(counts["pipeline_wrong_only"])
    n01, n11 = int(counts["matcher_wrong_only"]), int(counts["both_wrong"])
    if min(n00, n10, n01, n11) < 0:
        raise ValueError("negative counts")
    n = n00 + n10 + n01 + n11
    test = sign_test(n10, n01)
    test["alpha"] = alpha
    test["rejects"] = bool(n10 + n01 > 0 and test["p_value"] < alpha)
    test["direction"] = "more" if n10 > n01 else ("fewer" if n10 < n01 else "as many")
    return {"shots": n,
            "counts": {"both_right": n00, "pipeline_wrong_only": n10, "matcher_wrong_only": n01, "both_wrong": n11},
            "pipeline": _rate(n10 + n11, n, conf), "matcher": _rate(n01 + n11, n, conf),
            "n10": n10, "n01": n01, "n11": n11, "sign_test": test,
            "ratio": ratio_with_interval(n10, n01, n11, conf)}


# ----------------------------------------------------------------------------
# the sentences
# ----------------------------------------------------------------------------

def fmt_number(x, digits=3):
    if x is None:
        return "not defined"
    return "%.*g" % (int(digits), float(x))


def fmt_ratio(stats):
    r = stats["ratio"]
    if r["value"] is None:
        value = "infinite" if (r["pipeline_errors"] > 0 and r["matcher_errors"] == 0) else "not defined"
    else:
        value = fmt_number(r["value"])
    if r["interval"] is None:
        return "%s (no interval: no discordant shot)" % (value,)
    lo, hi = r["interval"]
    return "%s (%g %% conditional interval %s to %s)" % (value, 100.0 * r["conf"], fmt_number(lo),
                                                          "infinity" if hi is None else fmt_number(hi))


def round_half_up(x):
    """The nearest integer of a non-negative number held as a double; a half goes up (0.5 -> 1, 2.5 -> 3).  NOT used
    for pair (iii): a quotient of integers is rounded there in integers (scaled_round_half_up), because the double
    nearest to an exact half can lie just below it."""
    return int(math.floor(float(x) + 0.5))


def scaled_round_half_up(c, n_in, s):
    """c * n_in / s rounded to the nearest integer, a half upwards, EXACTLY, in integer arithmetic:
        floor(c * n_in / s + 1/2) = (2 * c * n_in + s) // (2 * s).
    (reports/44, N2: c = 21, n_in = 903, s = 98 is exactly 193.5 and must give 194; in doubles 21 * (903 / 98) is
    193.49999999999997.)  s = 0 gives 0 (nothing to scale)."""
    c, n_in, s = int(c), int(n_in), int(s)
    if min(c, n_in, s) < 0:
        raise ValueError("negative counts")
    if s == 0:
        return 0
    return (2 * c * n_in + s) // (2 * s)


def _pair(ident, name, n10, n01, alpha):
    t = sign_test(n10, n01)
    return {"id": ident, "name": name, "n10": int(n10), "n01": int(n01), "p_value": t["p_value"],
            "method": t["method"], "alpha": alpha, "rejects": bool(n10 + n01 > 0 and t["p_value"] < alpha),
            "direction": "more" if n10 > n01 else ("fewer" if n10 < n01 else "as many")}


def three_pairs(final, screen, sample, alpha=ALPHA_PER_P):
    """The three pairs (n10, n01) of one p, two bases together, and what they decide (plan section 2, "What follows
    from the sample, fixed now").  n10 = shots on which only the pipeline is wrong, n01 = only the matcher.

    final   (n10, n01) of the measurement: double precision on the shots that the screen found discordant, the
            screen elsewhere.
    screen  (n10, n01) by the screen alone, before any re-evaluation.
    sample  what the re-evaluation of the CONCORDANT shots with a screen decision inside the margin showed:
              'in_margin'    N_in  such shots at this p (closed blocks, two bases)
              'reevaluated'  s     of them re-evaluated in double precision (the sample fixed by a hash, 1 in 10;
                                   all of them, s = N_in, when they are fewer than 20,000 at this p)
              'to_n10'       c10   of the s whose outcome changed from 'both right' to 'pipeline wrong only'
              'to_n01'       c01   of the s whose outcome changed from 'both wrong' to 'matcher wrong only'
            (a concordant shot can change in no other way: the matcher's prediction does not depend on precision).

    THE THREE PAIRS
      (i)   final:            n10, n01 as measured.
      (ii)  the screen's:     n10, n01 by the screen alone.
      (iii) with the changes: the sampled fraction is s / N_in; its inverse is N_in / s.  Per direction the changes
            observed in the sample are scaled by it:
                A10 = c10 * N_in / s,      A01 = c01 * N_in / s
            (= the c observed among the s re-evaluated + c * (N_in - s) / s implied for the N_in - s that were NOT
            re-evaluated; with s = N_in it is c itself).  None of these shots was moved in the final counts, so
                n10(iii) = n10(i) + round(A10),   n01(iii) = n01(i) + round(A01),
            each A rounded to the NEAREST INTEGER for the test, a half upwards, EXACTLY: the rounding is done in
            integers, round(A) = (2 * c * N_in + s) // (2 * s) (scaled_round_half_up), not on a double.  The
            unrounded A = (c * N_in) / s is kept and printed.
            N_in = 0 gives A = 0.  N_in > 0 with s = 0 cannot be scaled: pair (iii) is then 'not available' and
            neither F.01 nor F.02 can be said.

    THE RULE.  Each pair gets the exact two-sided sign test at the level alpha (0.05 / 4).  The decision of the p is
      'more'   (sentence F.01) only if ALL THREE reject and n10 > n01 in all three;
      'fewer'  (sentence F.02) only if ALL THREE reject and n10 < n01 in all three;
      'not significant' (sentence F.03, said with the three p-values) otherwise.

    Returns {'pairs': [(i), (ii), (iii)], 'decision', 'p_values', 'alpha', 'sample', 'why'}; pair (iii) also holds
    'added_n10', 'added_n01' (unrounded), their rounded values and the two parts of each."""
    n10_f, n01_f = int(final[0]), int(final[1])
    n10_s, n01_s = int(screen[0]), int(screen[1])
    n_in, s = int(sample.get("in_margin", 0)), int(sample.get("reevaluated", 0))
    c10, c01 = int(sample.get("to_n10", 0)), int(sample.get("to_n01", 0))
    if min(n10_f, n01_f, n10_s, n01_s, n_in, s, c10, c01) < 0 or c10 + c01 > s or s > n_in:
        raise ValueError("the sample does not add up: N_in %d, re-evaluated %d, changed %d and %d" % (n_in, s, c10, c01))
    p1 = _pair("(i)", "final: double precision on the discordant shots, the screen elsewhere", n10_f, n01_f, alpha)
    p2 = _pair("(ii)", "the screen's alone", n10_s, n01_s, alpha)
    name3 = ("final plus, per direction, the changes of the concordant in-margin shots: those observed in the sample "
             "scaled by the inverse of the sampled fraction")
    if n_in > 0 and s == 0:
        p3 = {"id": "(iii)", "name": name3, "n10": None, "n01": None, "p_value": None, "alpha": alpha,
              "rejects": False, "direction": None, "available": False,
              "note": "%d concordant in-margin shots and none re-evaluated: the changes cannot be scaled" % (n_in,)}
    else:
        scale = (n_in / s) if s > 0 else 0.0
        # the unrounded values, for printing: ONE division of two exact integers (correctly rounded); the values
        # used by the test are rounded in integer arithmetic, so an exact half always goes up (reports/44, N2)
        a10 = ((c10 * n_in) / s) if s > 0 else 0.0
        a01 = ((c01 * n_in) / s) if s > 0 else 0.0
        r10, r01 = scaled_round_half_up(c10, n_in, s), scaled_round_half_up(c01, n_in, s)
        p3 = _pair("(iii)", name3, n10_f + r10, n01_f + r01, alpha)
        p3.update({"available": True, "inverse_of_the_sampled_fraction": scale if s > 0 else None,
                   "added_n10": a10, "added_n01": a01, "added_n10_rounded": r10, "added_n01_rounded": r01,
                   "observed_in_the_sample": {"to_n10": c10, "to_n01": c01},
                   "implied_for_the_shots_not_reevaluated": {"to_n10": a10 - c10, "to_n01": a01 - c01,
                                                             "shots_not_reevaluated": n_in - s}})
    pairs = [p1, p2, p3]
    all_reject = all(q["rejects"] for q in pairs)
    if all_reject and all(q["direction"] == "more" for q in pairs):
        decision = "more"
    elif all_reject and all(q["direction"] == "fewer" for q in pairs):
        decision = "fewer"
    else:
        decision = "not significant"

    def one(q):
        if q["p_value"] is None:
            return "%s not available" % (q["id"],)
        return "%s n10 = %d against n01 = %d, p-value %.4g, %s" % (q["id"], q["n10"], q["n01"], q["p_value"],
                                                                 ("rejects (%s)" % (q["direction"],))
                                                                 if q["rejects"] else "does not reject")
    why = ("sign test at the level %.4g on the three pairs: %s: %s"
           % (alpha, "; ".join(one(q) for q in pairs),
              {"more": "all three reject with n10 > n01", "fewer": "all three reject with n10 < n01"}.get(
                  decision, "the three do not all reject in the same direction")))
    return {"pairs": pairs, "decision": decision, "p_values": [q["p_value"] for q in pairs], "alpha": alpha,
            "sample": {"in_margin": n_in, "reevaluated": s, "to_n10": c10, "to_n01": c01}, "why": why}


def _fmt_p(x):
    return "not available" if x is None else "%.4g" % (float(x),)


def sentences_for_p(p, stats, pairs, cut_by=None, shots_planned=None, d=9):
    """F.01 to F.04 for one p (two bases together).  stats: table_statistics() of the FINAL counts of the two bases
    together.  pairs: three_pairs() of this p.  cut_by: None, or what cut this p ('its time limit', ...).  Returns a
    list of {'id', 'p', 'applies', 'text', 'why'}: one of F.01, F.02, F.03 applies when at least one shot was made,
    and F.04 when the p was cut.

    F.01 / F.02 need the sign test to reject, in the same direction, for ALL THREE pairs (three_pairs); otherwise
    F.03, said with the three p-values.  The counts "... against ..." are the logical errors of the pipeline and of
    the matcher by the final counts; the ratio and its CONDITIONAL interval are those of pair (i)."""
    ptxt = "%g" % (float(p),)
    n = int(stats["shots"])
    e_p, e_m = int(stats["pipeline"]["errors"]), int(stats["matcher"]["errors"])
    if [pairs["pairs"][0]["n10"], pairs["pairs"][0]["n01"]] != [int(stats["n10"]), int(stats["n01"])]:
        raise ValueError("pair (i) is not the final counts of the table")
    out = []
    which = None
    if n > 0:
        which = {"more": "F.01", "fewer": "F.02"}.get(pairs["decision"], "F.03")
    why = "no shot was made at this p" if n == 0 else pairs["why"]
    for ident, word in (("F.01", "more"), ("F.02", "fewer")):
        text = None
        if which == ident:
            text = ("at p = %s, d = %d, the Fast pipeline made %s logical errors than PyMatching alone on the same "
                    "shots: %d against %d in %d shots; ratio %s" % (ptxt, int(d), word, e_p, e_m, n, fmt_ratio(stats)))
        out.append({"id": ident, "p": float(p), "applies": which == ident, "text": text, "why": why})
    text = None
    if which == "F.03":
        pv = pairs["p_values"]
        text = ("at p = %s, the difference is not significant at this sample size: %d against %d in %d shots (sign "
                "test on the three pairs of discordant counts, p-values: final %s; the screen's alone %s; with the "
                "changes implied by the sample %s)" % (ptxt, e_p, e_m, n, _fmt_p(pv[0]), _fmt_p(pv[1]), _fmt_p(pv[2])))
    out.append({"id": "F.03", "p": float(p), "applies": which == "F.03", "text": text, "why": why})
    text = None
    if cut_by:
        planned = "" if shots_planned is None else " of the %d planned" % (int(shots_planned),)
        text = "p = %s: %d shots made%s; cut by %s" % (ptxt, n, planned, cut_by)
    out.append({"id": "F.04", "p": float(p), "applies": bool(cut_by), "text": text,
                "why": "cut by %s" % (cut_by,) if cut_by else "this p was not cut by the clock"})
    return out


def crossing(rows, d=9):
    """F.05: 'if the pipeline is worse at the lower values of p and better or equal at the higher ones, the paper may
    say that the two rates cross between two named values of p, in this sample, at d = 9'.

    rows: one per p, {'p', 'stats', 'pairs'} (stats = table_statistics of the final counts of the two bases
    together; pairs = three_pairs of that p), in any order.

    THE READING (adopted by the plan's second text, section 6): 'worse' means that F.01 holds, 'better or equal'
    that n10 is not above n01.  Applied here in its strictest form, the only one that makes the sentence apply:
        'worse' at a p            = sentence F.01 holds there (the sign test rejects at 0.05 / 4 with n10 > n01 for
                                    ALL THREE pairs of that p);
        'better or equal' at a p  = n10 <= n01 there in EVERY one of the three pairs (a pair that is not available
                                    does not count as better or equal; a difference that is merely 'not
                                    significant' with n10 > n01 does NOT count either);
        every p has at least one shot; with the values of p sorted from the highest to the lowest there is ONE place
        where 'better or equal' above turns into 'worse' below, at least one p on each side.
    Plan section 4: "If F.05 is used and the difference at the higher p is not significant, the sentence says so: it
    is then a change of sign in the sample."  When the sentence applies and F.02 does not hold at one or more of the
    values of p on the upper side, the text names them and says exactly that.
    Two looser readings are reported next to it and are DESCRIPTIVE, NOT A SENTENCE ('by_counts': worse = n10 > n01
    in the final counts; 'by_sentences': worse = F.01, better or equal = F.02 or F.03); they never make the sentence
    apply.  Returns {'id', 'applies', 'text', 'between', 'pattern', 'readings', 'why', 'not_significant_above'}."""
    rows = sorted(rows, key=lambda r: -float(r["p"]))
    pattern = []
    for r in rows:
        st, pr = r["stats"], r["pairs"]
        n10, n01, n = int(st["n10"]), int(st["n01"]), int(st["shots"])
        decision = pr["decision"]
        le_all = all(q.get("n10") is not None and q["n10"] <= q["n01"] for q in pr["pairs"])
        pattern.append({"p": float(r["p"]), "shots": n, "n10": n10, "n01": n01, "decision": decision,
                        "three_pairs": [[q.get("n10"), q.get("n01")] for q in pr["pairs"]],
                        "worse_strict": n > 0 and decision == "more",
                        "better_or_equal_strict": n > 0 and le_all,
                        "worse_by_counts": n > 0 and n10 > n01,
                        "better_or_equal_by_counts": n > 0 and n10 <= n01,
                        "better_or_equal_by_sentences": n > 0 and decision != "more"})

    def split(worse_key, better_key):
        if len(pattern) < 2 or any(q["shots"] <= 0 for q in pattern):
            return None
        for j in range(1, len(pattern)):
            if all(q[better_key] for q in pattern[:j]) and all(q[worse_key] for q in pattern[j:]):
                return [pattern[j]["p"], pattern[j - 1]["p"]]
        return None

    strict = split("worse_strict", "better_or_equal_strict")
    readings = {"strict (the one applied)": strict,
                "by_counts (%s)" % (DESCRIPTIVE,): split("worse_by_counts", "better_or_equal_by_counts"),
                "by_sentences (%s)" % (DESCRIPTIVE,): split("worse_strict", "better_or_equal_by_sentences")}
    text = None
    weak = []
    if strict is not None:
        lo, hi = strict
        weak = [q["p"] for q in pattern if q["p"] >= hi and q["decision"] != "fewer"]
        text = ("in this sample, at d = %d, the two logical error rates cross between p = %g and p = %g: the Fast "
                "pipeline made more logical errors than PyMatching alone at every p of the table from %g down, and "
                "fewer or as many at every p from %g up; no crossing point is given beyond that bracket and no curve "
                "is fitted" % (int(d), lo, hi, lo, hi))
        if weak:
            text += ("; the difference at p = %s is not significant: on that side this is a change of sign in the "
                     "sample, not a significant difference" % (", ".join("%g" % (x,) for x in weak),))
    if any(q["shots"] <= 0 for q in pattern):
        why = "at least one value of p has no shot"
    elif strict is None:
        why = ("the pattern 'more logical errors (F.01) at the lower values of p, fewer or as many (n10 <= n01 in the "
               "three pairs) at the higher ones' does not hold")
    else:
        why = "F.01 holds at every p <= %g and n10 <= n01 at every p >= %g" % (strict[0], strict[1])
    return {"id": "F.05", "applies": strict is not None, "text": text, "between": strict, "pattern": pattern,
            "readings": readings, "why": why, "not_significant_above": weak}
