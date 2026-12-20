#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rate_sums.py -- the sums of PLAN_SESION_3.md section 4 (rule 5, second condition), the grid, p* and the
p^5 fit of the sampled logical error rate (information).  numpy and the standard library only.

  F(p) = sum over distinct certified sets W of  prod_{i in W} p_i(p)  *  prod_{j not in W} (1 - p_j(p))
  computed in log space:  log P_W = sum_{i in W} log p_i + L_all - sum_{i in W} log1p(-p_i),
  L_all = sum over ALL mechanisms of the basis of log1p(-p_j) (math.fsum), and F by logsumexp.
  The mechanism probabilities p_j(p) are those of the circuit's own noise model at p (the undecomposed
  model of circuit.dem_plain, rebuilt at every grid value; mechanism_logs below), mapped to the index of the
  reference model (p = 0.006, the index convention of sessions 2 and 3).
  These are probabilities IN THE CIRCUIT'S DETECTOR ERROR MODEL (stim, approximate_disjoint_errors=True:
  the disjoint Pauli terms of PAULI_CHANNEL_1/2 become independent mechanisms; the mechanisms are
  independent), not of the circuit's channels themselves, which that model approximates at order p^2
  (round 2 of the review, R1-m3).  They are exact inside that model.
  Grid: 61 values log-spaced from 1e-5 to 1e-2, p_k = 10^(-5 + 3 k / 60), k = 0..60 (p_20 = 1e-4).
  p* = the largest grid value with F_pipe(p) >= F_PM(p).  Rule 5(b) holds iff p* > 1e-4, i.e. iff the
  index of p* is above 20.
  Precision of 2026-11-19 (PLAN_SESION_3.md section 6, the coordinator's, the author informed): at each grid
  value a set counts on either side only if it is evaluated and certified at that value (the matchers and
  R4.4 built at that p).  rule5b_each_grid_value gives p* and the verdict from the grid values DECIDED
  (s3_section4.run_section4_grid); rule5b, with the sets certified at p = 0.006 / 0.003 counted at every
  grid value, is kept for the curves given as information.
"""
from __future__ import annotations

import math

import numpy as np

GRID_POINTS = 61
GRID_LOG10_LO, GRID_LOG10_HI = -5.0, -2.0
RULE5B_THRESHOLD = 1e-4
RULE5B_THRESHOLD_INDEX = 20
# PLAN_SESION_3.md section 4 asks that "both sides are lower bounds" be said wherever p* is printed; its
# precision of 2026-11-19 and round 2 of the review (R1-m3) say what that statement rests on
SUMS_NOTE = ("PLAN_SESION_3.md section 4: both sides are lower bounds of the two logical error rates.  At each grid "
             "value only the sets evaluated and certified with the matcher at that value are counted (precision of "
             "2026-11-19, section 6): a set counts there only if R4.4 (its analogue on the PyMatching side) holds with "
             "the matcher at that value AND that matcher's own decoding fails as its side needs, so each sum is a "
             "lower bound at that value.  Pipeline side: the cases demonstrated at 0.006 or 0.003 in section 1 "
             "(plan section 4) and their translations in time; a translation enters if it is a hit in my copy at "
             "0.006, 0.003 or some grid value and its R4.3 holds (one whose R4.3 was not reached within the time or "
             "the budget is left out, counted: F_pipe can only be undercounted).  PyMatching side: every 5-subset "
             "of family A's minimum-weight paths and every translation, with no filter.  Probabilities in the "
             "circuit's detector error model (stim, approximate_disjoint_errors=True, mechanisms independent)")
INFO_CURVES_NOTE = ("information only: the sets certified at p = 0.006 / 0.003 counted at every grid value; neither p "
                    "is a grid value, so these sums are lower bounds only where each counted set is certified at that "
                    "value; rule 5(b) comes from the grid values (rule5b_each_grid_value)")


def grid():
    """The 61 grid values of PLAN_SESION_3.md section 4."""
    step = (GRID_LOG10_HI - GRID_LOG10_LO) / (GRID_POINTS - 1)
    return [10.0 ** (GRID_LOG10_LO + step * k) for k in range(GRID_POINTS)]


def mechanism_logs(probs_ref_order):
    """(log p_j, log1p(-p_j), L_all) for a vector of mechanism probabilities in the reference order."""
    p = np.asarray(probs_ref_order, dtype=np.float64)
    if p.ndim != 1 or not np.all((p > 0.0) & (p < 1.0)):
        raise ValueError("mechanism probabilities must lie strictly between 0 and 1")
    lp = np.log(p)
    l1m = np.log1p(-p)
    return lp, l1m, math.fsum(float(x) for x in l1m)


def log_prob_of_set(lp, l1m, L_all, members):
    """log of prod_{i in W} p_i prod_{j not in W} (1 - p_j) for the set W = members (distinct indices)."""
    idx = [int(i) for i in members]
    if len(set(idx)) != len(idx):
        raise ValueError("a set must list distinct mechanisms")
    return math.fsum([float(lp[i]) for i in idx] + [L_all] + [-float(l1m[i]) for i in idx])


def logsumexp(values):
    vals = [float(v) for v in values]
    if not vals:
        return float("-inf")
    m = max(vals)
    if m == float("-inf"):
        return m
    return m + math.log(math.fsum(math.exp(v - m) for v in vals))


def F_curve(log_probs_per_point):
    """log_probs_per_point: for each grid point, the list of log P_W of the sets.  Returns (F list, log F list)."""
    logF = [logsumexp(v) for v in log_probs_per_point]
    return [math.exp(x) if x > -745.0 else 0.0 for x in logF], logF


def p_star(grid_values, logF_pipe, logF_pm):
    """(index, value) of the largest grid value with F_pipe >= F_PM (compared in log space), or (None, None).
    The comparison of logs is the comparison of the sums (log is increasing; -inf for an empty sum)."""
    best = None
    for k in range(len(grid_values)):
        if logF_pipe[k] >= logF_pm[k]:
            best = k
    if best is None:
        return None, None
    return best, grid_values[best]


def rule5b(grid_values, logF_pipe, logF_pm, n_pipe_sets, n_pm_sets):
    """The verdict of rule 5(b) with the readings recorded in reports/12 (Programmer 2): no certified
    pipeline set -> does not hold (nothing outweighs anything); no certified PyMatching set -> not decided
    (the comparison has no second side).  Else holds iff the index of p* is above 20 (p* > 1e-4)."""
    k, v = p_star(grid_values, logF_pipe, logF_pm)
    out = {"p_star_index": k, "p_star": v, "threshold": RULE5B_THRESHOLD, "threshold_index": RULE5B_THRESHOLD_INDEX,
           "n_pipeline_sets": int(n_pipe_sets), "n_pymatching_sets": int(n_pm_sets), "note": INFO_CURVES_NOTE}
    if n_pipe_sets == 0:
        out.update({"holds": False, "reason": "no certified fault set on the pipeline side"})
    elif n_pm_sets == 0:
        out.update({"holds": None, "reason": "no certified fault set on the PyMatching side: the comparison is not "
                                             "decided"})
    elif k is None:
        out.update({"holds": False, "reason": "F_pipe < F_PM at every grid value"})
    else:
        out.update({"holds": bool(k > RULE5B_THRESHOLD_INDEX),
                    "reason": "p* = %.6g (grid index %d); rule 5(b) needs p* > 1e-4 (index > 20)" % (v, k)})
    return out


def classify_value(e):
    """The comparison at one DECIDED grid value e = {"log_F_pipe", "log_F_PM", "n_pipe", "n_pm"} (the sums and the
    numbers of sets certified at that value, both bases):
      'ge'        both sides have a certified set and F_pipe >= F_PM;
      'lt'        the PyMatching side has a certified set and F_pipe < F_PM (or the pipeline side has none);
      'no_pm'     no PyMatching set is certified there but a pipeline set is: no comparison (as rule5b treats
                  a side without any set: F_PM = 0 is not a rate);
      'both_zero' no set on either side: the guard -- 0 >= 0 is NOT counted as F_pipe >= F_PM; no comparison."""
    n_pipe, n_pm = int(e["n_pipe"]), int(e["n_pm"])
    if n_pipe == 0 and n_pm == 0:
        return "both_zero"
    if n_pm == 0:
        return "no_pm"
    if n_pipe > 0 and float(e["log_F_pipe"]) >= float(e["log_F_PM"]):
        return "ge"
    return "lt"


def rule5b_each_grid_value(grid_values, points, needed_indices=None):
    """Rule 5(b) with the precision of 2026-11-19: points = {k: {"log_F_pipe", "log_F_PM", "n_pipe", "n_pm"}} for
    the grid values DECIDED (evaluated for both bases); every other value of needed_indices (default: all 61)
    is undecided and counted.
      p* = the largest decided value classified 'ge' (classify_value); 'exact' when every value above it is
      decided and 'lt', else 'at least' (a value above it is undecided or has no comparison: the true p* may
      be higher, never lower).
      holds: True iff p* exists and lies above 1e-4 (index > 20; with 'at least' this still decides);
             False iff every value above index 20 is decided and 'lt';
             None (not decided) otherwise."""
    needed = list(range(len(grid_values))) if needed_indices is None else sorted(int(k) for k in needed_indices)
    cls = dict((k, classify_value(points[k])) for k in needed if k in points)
    undecided = [k for k in needed if k not in points]
    ge = [k for k in needed if cls.get(k) == "ge"]
    best = ge[-1] if ge else None
    above_best = [k for k in needed if best is None or k > best]
    exact = all(cls.get(k) == "lt" for k in above_best)
    above20 = [k for k in needed if k > RULE5B_THRESHOLD_INDEX]
    out = {"p_star_index": best, "p_star": None if best is None else grid_values[best],
           "p_star_is": None if best is None else ("exact" if exact else "at least"),
           "threshold": RULE5B_THRESHOLD, "threshold_index": RULE5B_THRESHOLD_INDEX,
           "n_values": len(needed), "n_decided": len(cls), "n_undecided": len(undecided),
           "undecided_indices": undecided,
           "counts": dict((c, sum(1 for v in cls.values() if v == c)) for c in ("ge", "lt", "no_pm", "both_zero")),
           "indices_no_comparison": sorted(k for k, v in cls.items() if v in ("no_pm", "both_zero")),
           "note": SUMS_NOTE}
    if best is not None and best > RULE5B_THRESHOLD_INDEX:
        out.update({"holds": True, "reason": "p* %s %.6g (grid index %d) > 1e-4: F_pipe >= F_PM with the sets "
                                             "certified at that value" % ("=" if exact else ">=", grid_values[best], best)})
    elif all(cls.get(k) == "lt" for k in above20):
        out.update({"holds": False, "reason": "F_pipe < F_PM at every grid value above 1e-4 (all decided)%s"
                                              % ("" if best is None else "; p* %s %.6g (index %d)"
                                                 % ("=" if exact else ">=", grid_values[best], best))})
    else:
        n_u = sum(1 for k in above20 if k not in cls)
        n_n = sum(1 for k in above20 if cls.get(k) in ("no_pm", "both_zero"))
        out.update({"holds": None, "reason": "not decided: no value above 1e-4 has F_pipe >= F_PM, and of those values "
                                             "%d are undecided and %d have no comparison (no PyMatching set certified "
                                             "there)" % (n_u, n_n)})
    return out


def fit_power_law(ps, rates, shots, exponent=5.0):
    """Information: least-squares fits in log space of the sampled logical error rates.  Fixed exponent:
    log A = mean(log rate - exponent log p); free exponent: slope and intercept.  Points with no error are
    left out (and counted).  Also the 95 % Wilson interval of every rate."""
    pts = [(float(p), float(r), int(n)) for p, r, n in zip(ps, rates, shots)]
    used = [(p, r) for p, r, _n in pts if r > 0.0]
    out = {"exponent": float(exponent), "points": [], "points_without_errors": int(sum(1 for _p, r, _n in pts if r <= 0.0))}
    for p, r, n in pts:
        z = 1.959963984540054
        den = 1.0 + z * z / n
        c = (r + z * z / (2 * n)) / den
        h = z * math.sqrt(max(r * (1 - r) / n + z * z / (4.0 * n * n), 0.0)) / den
        out["points"].append({"p": p, "rate": r, "shots": n, "wilson95": [max(0.0, c - h), min(1.0, c + h)]})
    if used:
        la = [math.log(r) - exponent * math.log(p) for p, r in used]
        logA = math.fsum(la) / len(la)
        out["A_fixed_exponent"] = math.exp(logA)
        out["fixed_exponent_relative_residuals"] = [r / (math.exp(logA) * p ** exponent) - 1.0 for p, r in used]
    if len(used) >= 2:
        x = np.array([math.log(p) for p, _r in used])
        y = np.array([math.log(r) for _p, r in used])
        slope, intercept = np.polyfit(x, y, 1)
        out["free_exponent"] = float(slope)
        out["free_intercept_A"] = float(math.exp(intercept))
    return out
