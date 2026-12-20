#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_stats.py -- the statistics and the MECHANICAL decisions of MEASUREMENT G (PLAN_MEDIDA_G.md sections 2, 4 and 5).
STANDARD LIBRARY ONLY.  The exact binomial arithmetic is that of f_stats.py (the sign test in exact integers, the
Clopper-Pearson interval, the ratio with its conditional interval, the integer rounding of r(c)): reused by import,
unchanged.

  count_groups()      the counts of one arithmetic A on the shots of E, exactly as plan section 2 words them:
                        n10_A = shots on which the matcher is right and the screen's pipeline is wrong, on which P_A
                                is wrong;
                        n01_A = shots on which the matcher is wrong (the rest of D, and W), on which P_A is right;
                        c_A   = shots of S on which P_A is wrong
  r_of_c()            r(c) = (2 c N_in + s) // (2 s) in integers; if s = 0, r(c) = 0
  five_pairs()        (a) = (n10_64, n01_64); (b) = (n10_64 + r(c_64), n01_64); (c) = (n10_V, n01_V);
                      (d) = (n10_V + r(c_V), n01_V); (e) = the screen's own pair; each with the exact two-sided sign
                      test; "rejects" = its p-value is STRICTLY below 0.05 / 4
  decide()            what the outcome of an order is called: G.01, G.02, G.03 or G.07 (plan section 4), with the
                      words the plan fixes (the cut, "in our implementation only", "by the plan this is not a
                      confirmation", the opposite, the pairs that did not reject)
  run_verdict()       the exit code of a run and the cause of its stop, from what the measurement and the vendor
                      step left (plan section 5); what each order has (the vendor's outcomes or not; a failed check)
  power_*()           the power of plan section 2, recomputed exactly "for a number of discordant shots fixed at its
                      expected value and a share of shots on which both are wrong equal to F's at the same p, or at
                      p = 0.0015 for orders 3 and 4" (POWER_SCENARIOS; plan_power_table)
"""
from __future__ import annotations

from fractions import Fraction

import f_stats as FS
import g_core as G

ALPHA = G.ALPHA
CONF = G.CONF
PAIR_IDS = ("a", "b", "c", "d", "e")
PAIR_NAMES = {
    "a": "(a) my copy in double precision on the shots re-evaluated: (n10_64, n01_64)",
    "b": "(b) the same plus r(c_64), what the sample implies for the shots not re-evaluated: (n10_64 + r(c_64), n01_64)",
    "c": "(c) the vendor's outcome on the shots given to it: (n10_V, n01_V)",
    "d": "(d) the same plus r(c_V): (n10_V + r(c_V), n01_V)",
    "e": "(e) the screen's own pair",
}
OUR_PAIRS = ("a", "b", "e")                 # the pairs that need nothing of NVIDIA's code
WORDS_OURS_ONLY = "in our implementation only; NVIDIA's code did not complete"
WORDS_ORDER4 = "our implementation of the Accurate model was never compared with the vendor's code at d = 9"
WORDS_NOT_A_CONFIRMATION = "by the plan this is not a confirmation"
WORDS_NOT_EVIDENCE = "this is not evidence of no excess and not evidence of one"
WORDS_FEWER_NOT_ESTABLISHED = ("the result is said of our implementation; the errors of NVIDIA's program on the N - R "
                               "shots it was not given are not known, so that 'fewer' is not established for it")
WORDS_G07_COUNTS_AS_G02 = "for what the paper may say of F, G.07 counts as G.02"


# ----------------------------------------------------------------------------
# the counts of one arithmetic on the shots of E
# ----------------------------------------------------------------------------

def count_groups(shots):
    """shots: an iterable of (kind, matcher_wrong, pipeline_wrong) for ONE arithmetic A (my double precision, or one
    of NVIDIA's runs), one item per shot of E (each shot ONCE: its first row).  kind is g_core.KIND_*: what the
    SCREEN said of the shot.  Returns
        n10    shots of kind D10 (the matcher right, the screen's pipeline wrong) on which P_A is wrong
        n01    shots on which the matcher is wrong (kinds D01 and W) on which P_A is right
        y      shots on which the matcher is wrong (kinds D01 and W): all of them are in E
        n11    y - n01: shots on which the matcher is wrong and P_A is wrong too
        d10    shots of kind D10;  d01, w: shots of those kinds;  s: shots of kind S;  c: shots of S with P_A wrong
        t      shots of kind T (technical test only; they enter no pair)
    Raises ValueError when a kind contradicts the matcher's outcome (D10 and S: the matcher is right; D01 and W: the
    matcher is wrong): the rows would not be the shots."""
    out = {"n10": 0, "n01": 0, "y": 0, "n11": 0, "d10": 0, "d01": 0, "w": 0, "s": 0, "c": 0, "t": 0, "shots": 0}
    for kind, mw, pw in shots:
        kind, mw, pw = int(kind), bool(mw), bool(pw)
        out["shots"] += 1
        if kind == G.KIND_D10:
            if mw:
                raise ValueError("a shot of kind D10 on which the matcher is wrong")
            out["d10"] += 1
            out["n10"] += 1 if pw else 0
        elif kind in (G.KIND_D01, G.KIND_W):
            if not mw:
                raise ValueError("a shot of kind D01 or W on which the matcher is right")
            out["d01" if kind == G.KIND_D01 else "w"] += 1
            out["y"] += 1
            out["n01"] += 0 if pw else 1
        elif kind == G.KIND_S:
            if mw:
                raise ValueError("a shot of kind S on which the matcher is wrong")
            out["s"] += 1
            out["c"] += 1 if pw else 0
        elif kind == G.KIND_T:
            out["t"] += 1
        else:
            raise ValueError("unknown kind of shot %r" % (kind,))
    out["n11"] = out["y"] - out["n01"]
    return out


def add_counts(a, b):
    """The sum of two count_groups() dicts (two bases, or the blocks of a basis)."""
    return dict((key, int(a.get(key, 0)) + int(b.get(key, 0))) for key in set(a) | set(b))


def r_of_c(c, n_in, s):
    """Plan section 2: r(c) = (2 c N_in + s) // (2 s), in integers; if s = 0, r(c) = 0."""
    c, n_in, s = int(c), int(n_in), int(s)
    if min(c, n_in, s) < 0 or c > s or s > n_in:
        raise ValueError("the sample does not add up: N_in %d, s %d, c %d" % (n_in, s, c))
    return FS.scaled_round_half_up(c, n_in, s)


# ----------------------------------------------------------------------------
# the five pairs
# ----------------------------------------------------------------------------

def one_pair(ident, n10, n01, alpha=ALPHA, extra=None):
    t = FS.sign_test(n10, n01)
    out = {"id": ident, "name": PAIR_NAMES[ident], "available": True, "n10": int(n10), "n01": int(n01),
           "p_value": t["p_value"], "method": t["method"], "alpha": alpha,
           "rejects": bool(n10 + n01 > 0 and t["p_value"] < alpha),
           "direction": "more" if n10 > n01 else ("fewer" if n10 < n01 else "as many")}
    out.update(extra or {})
    return out


def missing_pair(ident, why, alpha=ALPHA):
    return {"id": ident, "name": PAIR_NAMES[ident], "available": False, "n10": None, "n01": None, "p_value": None,
            "alpha": alpha, "rejects": False, "direction": None, "why": why}


def five_pairs(c64, cv, screen_pair, n_in, s, alpha=ALPHA):
    """The five pairs of one order, the two bases together (plan section 2).
      c64          {'n10', 'n01', 'c'}: count_groups() of my double-precision copy
      cv           the same for the vendor's outcome, or None when the order has no vendor's outcomes (then pairs
                   (c) and (d) do not exist)
      screen_pair  (n10, n01) by the screen alone
      n_in         N_in: the shots on which both are right and the screen has a decision inside the margin
      s            the shots of S: those of the N_in that the hash put in the 1-in-10 sample (all re-evaluated)
    Returns {'pairs': {id: pair}, 'r64', 'rV', 'n_in', 's', 'no_shot_was_sampled'}."""
    n_in, s = int(n_in), int(s)
    r64 = r_of_c(c64["c"], n_in, s)
    note = {"r": r64, "c": int(c64["c"]), "n_in": n_in, "s": s}
    pairs = {"a": one_pair("a", c64["n10"], c64["n01"], alpha),
             "b": one_pair("b", int(c64["n10"]) + r64, c64["n01"], alpha, note),
             "e": one_pair("e", screen_pair[0], screen_pair[1], alpha)}
    rv = None
    if cv is None:
        why = "the order has no vendor's outcomes"
        pairs["c"], pairs["d"] = missing_pair("c", why, alpha), missing_pair("d", why, alpha)
    else:
        rv = r_of_c(cv["c"], n_in, s)
        pairs["c"] = one_pair("c", cv["n10"], cv["n01"], alpha)
        pairs["d"] = one_pair("d", int(cv["n10"]) + rv, cv["n01"], alpha,
                              {"r": rv, "c": int(cv["c"]), "n_in": n_in, "s": s})
    return {"pairs": pairs, "r64": r64, "rV": rv, "n_in": n_in, "s": s, "alpha": alpha,
            "no_shot_was_sampled": bool(s == 0),
            "note": ("no shot was sampled (s = 0): r(c) = 0, and pairs (b) and (d) equal (a) and (c)"
                     if s == 0 else None)}


def verdict_of(pairs, ids, direction=None):
    """'more' when every pair of ids exists and rejects with n10 > n01; 'fewer' when every one rejects with
    n10 < n01; 'not significant' otherwise.  Returns (word, the pairs named with it).

    The pairs named (plan section 4, G.02 and G.03: "the pairs are named") are EVERY pair that did not reject in
    the direction that counts: `direction` when it is given ('more' for orders 1, 2 and 3, whose outcome was
    predicted); for order 4 (no direction predicted) the one direction in which the rejecting pairs agree.  When
    the rejecting pairs disagree in direction and none is given, the pairs that did not reject at all are named, and
    the directions of all of them are said."""
    qs = [pairs["pairs"][i] for i in ids]
    for word in ("more", "fewer"):
        if all(q["available"] and q["rejects"] and q["direction"] == word for q in qs):
            return word, []
    rejecting = sorted(set(q["direction"] for q in qs if q["available"] and q["rejects"]))
    if direction is None and len(rejecting) == 1:
        direction = rejecting[0]
    if direction is not None:
        return "not significant", [q["id"] for q in qs
                                   if not (q["available"] and q["rejects"] and q["direction"] == direction)]
    weak = [q["id"] for q in qs if not (q["available"] and q["rejects"])]
    if len(rejecting) > 1:
        weak.append("the pairs reject in different directions: %s" % (
            ", ".join("(%s) %s" % (q["id"], q["direction"] if q["rejects"] else "does not reject") for q in qs),))
    return "not significant", weak


def directions_text(pairs, ids):
    """Every pair of ids with what it did: '(a) rejects with n10 > n01, (c) does not reject, ...'."""
    out = []
    for i in ids:
        q = pairs["pairs"][i]
        if not q["available"]:
            out.append("(%s) does not exist" % (i,))
        elif q["rejects"]:
            out.append("(%s) rejects with n10 %s n01" % (i, ">" if q["direction"] == "more" else "<"))
        else:
            out.append("(%s) does not reject" % (i,))
    return ", ".join(out)


def pair_text(q):
    if not q["available"]:
        return "(%s) does not exist: %s" % (q["id"], q.get("why"))
    return "(%s) n10 = %d against n01 = %d, p-value %.4g, %s" % (
        q["id"], q["n10"], q["n01"], q["p_value"],
        ("rejects (%s)" % (q["direction"],)) if q["rejects"] else "does not reject")


# ----------------------------------------------------------------------------
# what the outcome of an order is called (plan section 4), decided mechanically
# ----------------------------------------------------------------------------

def decide(k, status, run_exit_code, stop_kind, has_vendor, check_failed, pairs, cut_by=None, shots_made=None,
           shots_planned=None, checks_known=True):
    """The outcome of order k.

      status          the order's status in the checkpoint: 'complete', 'cut', or anything else
      run_exit_code   the exit code of the RUN (run_verdict): 0, 14, 10, 11, 15
      stop_kind       why the run stopped (g_core.STOP_*), None when it did not
      has_vendor      the order has the vendor's outcomes (plan section 2)
      check_failed    a check that stops failed on this order's rows
      pairs           five_pairs() of the order, or None when its counts cannot be made
      shots_made      the shots of its closed blocks; an order CUT BEFORE ITS FIRST BLOCK (0 shots) gets G.07 "no shot
                      was made" (plan section 7, reading 21) and never goes to NVIDIA's code
      checks_known    False when the checks on the order's rows were not all made because the vendor step was cut
                      short (V_NONE after a kill): then no count of our implementation is given with its G.07, since
                      the plan gives them only "if ... no check failed" (plan section 7, reading 21)

    THE RULES, in this order (plan sections 4 and 5):
      1. the run ended with exit 15 or 11, a DEFECT or an unexpected error (whatever exit code it gave), or with an
         exit 10 that is not a cap, a signal or a kill from outside: G.07 for every order, and nothing else;
      2. the order is neither complete nor cut: G.07;
      3. after exit 10 by a cap, a signal or a kill from outside: an order that is complete or cut AND has the
         vendor's outcomes keeps its sentences (rule 5); every other order gets G.07;
      4. the run ended with 0 or 14 and the order has no vendor's outcomes: orders 1 and 2 get G.07; orders 3 and 4
         get G.03 for pairs (a), (b) and (e) with the words "in our implementation only; NVIDIA's code did not
         complete";
      5. with the vendor's outcomes: orders 1 and 2: G.01 "confirmed" only if the test rejects with n10 > n01 for
         ALL FIVE pairs (a cut order: with the cut said), otherwise G.02 "not confirmed" (and "the opposite" when
         all five reject with n10 < n01); orders 3 and 4: G.03 "more", "fewer" or "not significant".
    In every G.07 in which only the vendor's outcomes are missing and no check failed, the counts of pairs (a), (b)
    and (e) are given as counts of our implementation, with the words "by the plan this is not a confirmation".
    Returns a dict (JSON-ready)."""
    k = int(k)
    kind = G.role_kind(k)
    code = int(run_exit_code)
    out = {"order": k, "role_kind": kind, "outcome": None, "word": None, "why": None, "rule": None,
           "predicted": {1: "more", 2: "more", 3: "more"}.get(k),
           "pairs_used": [], "pairs_not_rejecting": [], "words": [], "cut_said": None, "opposite": False,
           "in_our_implementation_only": False, "counts_of_our_implementation_given": False,
           "supports_a_sentence": False, "g07_counts_as_g02_for_f": False}
    counts_ok = pairs is not None and not check_failed and bool(checks_known)

    def no_result(rule, why, counts=False):
        out.update({"outcome": "G.07", "word": "no result", "rule": rule, "why": why})
        out["g07_counts_as_g02_for_f"] = kind == "confirmation"
        if kind == "confirmation":
            out["words"].append(WORDS_G07_COUNTS_AS_G02)
        if counts and counts_ok:
            out["counts_of_our_implementation_given"] = True
            out["pairs_used"] = list(OUR_PAIRS)
            out["words"].append(WORDS_NOT_A_CONFIRMATION)
        return out

    bad_kinds = (G.STOP_DEFECT, G.STOP_ERROR, G.STOP_DIED, G.STOP_UNKNOWN, G.STOP_REFUSED, G.STOP_RULE2,
                 G.STOP_SCREEN, G.STOP_RULE1)
    if code in (G.EXIT_SCREEN, G.EXIT_RULE1) or stop_kind in bad_kinds:
        return no_result(1, "the run ended with exit %d (%s)%s: G.07 for every order of the run, and nothing else"
                         % (code, G.EXIT_MEANING.get(code, "unknown"),
                            "" if not stop_kind else "; the cause: %s" % (stop_kind,)))
    if code == G.EXIT_STOPPED and stop_kind not in G.STOPS_THAT_KEEP_SENTENCES:
        return no_result(1, "the run ended with exit 10 by %s, which is not a cap, a signal or a kill from outside: "
                            "G.07 for every order of the run" % (stop_kind or G.STOP_UNKNOWN,))
    if code not in (G.EXIT_OK, G.EXIT_CUT, G.EXIT_STOPPED):
        return no_result(1, "the run ended with the exit code %d, which the plan does not know" % (code,))
    if check_failed:
        return no_result(1, "a check that stops failed on the rows of this order")
    if status not in ("complete", "cut"):
        return no_result(2, "the order is neither complete nor cut (status: %s)" % (status,))
    if shots_made is not None and int(shots_made) == 0:
        return no_result(2, "the order was cut before its first block was closed: no shot was made (plan section 7, "
                            "reading 21)")
    if pairs is None:
        return no_result(2, "the counts of the order cannot be made from what the run left")
    direction = None if k == 4 else "more"           # orders 1, 2 and 3: the direction predicted; order 4: none
    if not has_vendor:
        if code == G.EXIT_STOPPED:
            return no_result(3, "after exit 10 by %s an order keeps its sentences only if it has the vendor's "
                                "outcomes; this one has none" % (stop_kind,), counts=True)
        if kind == "confirmation":
            return no_result(4, "the order has no vendor's outcomes (orders 1 and 2 need them)", counts=True)
        word, weak = verdict_of(pairs, OUR_PAIRS, direction)
        out.update({"outcome": "G.03", "word": word, "rule": 4, "pairs_used": list(OUR_PAIRS),
                    "pairs_not_rejecting": weak, "in_our_implementation_only": True, "supports_a_sentence": True,
                    "why": "only the vendor's outcomes are missing and no check failed: G.03 is said for pairs (a), "
                           "(b) and (e)"})
        out["words"].append(WORDS_OURS_ONLY)
        if k == 4:
            out["words"].append(WORDS_ORDER4)
        if word == "not significant":
            out["words"].append(WORDS_NOT_EVIDENCE)
        return out
    # 5. the order is complete or cut and has the vendor's outcomes
    word, weak = verdict_of(pairs, PAIR_IDS, direction)
    out.update({"rule": 5, "pairs_used": list(PAIR_IDS), "pairs_not_rejecting": weak, "supports_a_sentence": True})
    if status == "cut":
        out["cut_said"] = ("the number of shots fixed in advance%s was not reached: the order was cut by %s at %s "
                           "shots" % ("" if shots_planned is None else " (%d)" % (int(shots_planned),),
                                      cut_by or "its time limit", "N" if shots_made is None else int(shots_made)))
    if kind == "confirmation":
        if word == "more":
            out.update({"outcome": "G.01", "word": "confirmed",
                        "why": "the order is %s, has the vendor's outcomes, and the test rejects with n10 > n01 for "
                               "all five pairs" % (status,)})
        else:
            out.update({"outcome": "G.02", "word": "not confirmed", "opposite": word == "fewer",
                        "why": ("the test rejects with n10 < n01 for all five pairs: the confirmatory measurement "
                                "found the opposite" if word == "fewer" else
                                "the test does not reject with n10 > n01 for all five pairs")})
        return out
    out.update({"outcome": "G.03", "word": word,
                "why": {"more": "the test rejects with n10 > n01 for all five pairs",
                        "fewer": "the test rejects with n10 < n01 for all five pairs"}.get(
                            word, "the five pairs do not all reject in one direction")})
    if word == "not significant":
        out["words"].append(WORDS_NOT_EVIDENCE)
    if word == "fewer":
        out["words"].append(WORDS_FEWER_NOT_ESTABLISHED)
    return out


# ----------------------------------------------------------------------------
# the exit code of a run, from what its steps left (plan section 5)
# ----------------------------------------------------------------------------

# what the vendor step left for one order (g_vendor.py writes it; g_summary.py reads it)
V_OK = "ok"                      # the comparison finished every check on every row: the order has the vendor's outcomes
V_INCOMPLETE = "incomplete"      # NVIDIA's code did not complete, or did not return exactly the rows: no outcomes
V_HARD = "hard"                  # a check that stops failed (rule 1a, rule 1b, stop rule 2): exit 11
V_DEFECT = "defect"              # the program contradicts itself
V_ERROR = "error"                # an unexpected error of the comparison
V_CAP = "cap"                    # the cap of passes of NVIDIA's module left no room for the order's rows
V_NONE = "none"                  # nothing was left for this order


def run_verdict(ck_exit_code, ck_state, ck_stop_kind, eligible_orders, vendor_status, vendor_phase_ended,
                process_exit_code=None, screen_record=False, vendor_check_failed=None):
    """The exit code of a run and the cause of its stop.

      ck_exit_code, ck_state, ck_stop_kind   what the measurement's checkpoint says (state 'running' or no exit code:
                                             the measurement did not end by itself)
      eligible_orders      the orders that were complete or cut when the measurement ended (they go to NVIDIA's code)
      vendor_status        {order: V_*} for those orders
      vendor_phase_ended   the run script reached the end of the vendor step (it writes a mark then)
      process_exit_code    how the measurement's process ended, when the run script saw it
      screen_record        a record of a disagreement of the screen exists
      vendor_check_failed  {order: bool}: the comparison recorded a failed check that stops (its HARD lines), whatever
                           status it ended with -- a HARD line is never masked by a DEFECT or an ERROR found later in
                           the same comparison: it is exit 11

    Returns {'exit_code', 'stop_kind', 'reason', 'has_vendor': {order: bool}, 'check_failed': {order: bool}}.
    The rules: exit 15 and exit 11 of the measurement stand.  A failed check on NVIDIA's rows is exit 11.  A defect
    or an unexpected error of the comparison is exit 10 with that cause (no sentence for any order).  A measurement
    that ended with 0 or 14 whose vendor step was cut short without a mark (the notebook was killed) is exit 10 by a
    kill from outside.  An order whose rows did not fit under the cap of NVIDIA's module makes exit 10 by that cap.
    NVIDIA's code not completing (V_INCOMPLETE) changes no exit code: the order has no vendor's outcomes."""
    ended = ck_state != "running" and ck_exit_code is not None
    if screen_record:
        code, kind = G.EXIT_SCREEN, G.STOP_SCREEN
    elif not ended:
        code, kind = G.EXIT_STOPPED, G.F.stop_kind_of_an_open_checkpoint(process_exit_code)
    else:
        code = int(ck_exit_code)
        kind = {G.EXIT_SCREEN: G.STOP_SCREEN, G.EXIT_RULE1: G.STOP_RULE2}.get(code)
        if code == G.EXIT_STOPPED:
            kind = ck_stop_kind or G.STOP_UNKNOWN
        elif code not in (G.EXIT_OK, G.EXIT_CUT, G.EXIT_SCREEN, G.EXIT_RULE1):
            code, kind = G.EXIT_STOPPED, G.STOP_UNKNOWN
    orders = [int(k) for k in eligible_orders]
    st = dict((k, (vendor_status or {}).get(k) or (vendor_status or {}).get(str(k)) or V_NONE) for k in orders)
    vcf = vendor_check_failed or {}
    has = dict((k, st[k] == V_OK) for k in orders)
    failed = dict((k, st[k] == V_HARD or bool(vcf.get(k) or vcf.get(str(k)))) for k in orders)
    reason = None
    measured = code in (G.EXIT_OK, G.EXIT_CUT) or (code == G.EXIT_STOPPED and kind in (G.STOP_CAP_F64,
                                                                                    G.STOP_CAP_SCREENED))
    if code in (G.EXIT_SCREEN, G.EXIT_RULE1):
        reason = "the measurement ended with exit %d" % (code,)
    elif any(failed.values()):
        code, kind = G.EXIT_RULE1, G.STOP_RULE1
        also = [k for k in orders if st[k] in (V_DEFECT, V_ERROR)]
        reason = "a check that stops failed on NVIDIA's rows of order(s) %s%s" % (
            ", ".join(str(k) for k in orders if failed[k]),
            "" if not also else "; and a defect or an unexpected error in the vendor step of order(s) %s"
            % (", ".join(str(k) for k in also),))
    elif any(st[k] == V_DEFECT for k in orders):
        code, kind = G.EXIT_STOPPED, G.STOP_DEFECT
        reason = "DEFECT in the vendor step of order(s) %s" % (", ".join(str(k) for k in orders if st[k] == V_DEFECT),)
    elif any(st[k] == V_ERROR for k in orders):
        code, kind = G.EXIT_STOPPED, G.STOP_ERROR
        reason = "ERROR: an unexpected error in the vendor step of order(s) %s" % (
            ", ".join(str(k) for k in orders if st[k] == V_ERROR),)
    elif measured and orders and not vendor_phase_ended and any(st[k] in (V_NONE,) for k in orders):
        code, kind = G.EXIT_STOPPED, G.STOP_KILLED
        reason = ("the measurement ended, but the vendor step left no result for order(s) %s and no mark of its end: "
                  "the notebook was killed from outside during it"
                  % (", ".join(str(k) for k in orders if st[k] == V_NONE),))
    elif any(st[k] == V_CAP for k in orders):
        if code != G.EXIT_STOPPED:
            code, kind = G.EXIT_STOPPED, G.STOP_CAP_NVIDIA
        reason = "the cap of passes of NVIDIA's module left no room for the rows of order(s) %s" % (
            ", ".join(str(k) for k in orders if st[k] == V_CAP),)
    return {"exit_code": int(code), "stop_kind": kind, "reason": reason, "has_vendor": has, "check_failed": failed,
            "vendor_status": st, "measurement_ended_by_itself": bool(ended)}


# ----------------------------------------------------------------------------
# the statistics of one table (reused from F: rates, exact intervals, sign test, ratio with its conditional interval)
# ----------------------------------------------------------------------------

def table_statistics(counts, conf=CONF, alpha=ALPHA):
    """f_stats.table_statistics at G's level: the four counts {'both_right', 'pipeline_wrong_only',
    'matcher_wrong_only', 'both_wrong'} of one basis or of the two bases together."""
    return FS.table_statistics(counts, conf, alpha)


def four_counts(n_shots, c):
    """The four counts of N shots for one arithmetic from its count_groups(): n10, n01, n11 = y - n01, and the rest
    both right."""
    n10, n01, n11 = int(c["n10"]), int(c["n01"]), int(c["y"]) - int(c["n01"])
    n00 = int(n_shots) - n10 - n01 - n11
    if min(n00, n10, n01, n11) < 0:
        raise ValueError("the counts do not fit in %d shots: %r" % (n_shots, c))
    return {"both_right": n00, "pipeline_wrong_only": n10, "matcher_wrong_only": n01, "both_wrong": n11}


# ----------------------------------------------------------------------------
# the power of plan section 2, recomputed exactly
# ----------------------------------------------------------------------------

# measurement F at d = 9 (reports/46): shots made, n10, n01, n11 (both wrong)
F_COUNTS = {0.0015: {"shots": 6600000, "n10": 322, "n01": 211, "n11": 65},
            0.001: {"shots": 15600000, "n10": 161, "n01": 68, "n11": 20}}


def critical_low(m, alpha=ALPHA):
    """The largest l such that the exact two-sided sign test of (l, m - l) rejects at the level alpha (its p-value
    2 * P(X <= l), X ~ Binomial(m, 1/2), is strictly below alpha); -1 when no split of m rejects."""
    m = int(m)
    if m <= 0:
        return -1
    den = 1 << m
    c, s, l = 1, 0, -1
    for i in range(m // 2 + 1):
        s += c
        if 2 * s >= den or Fraction(2 * s, den) >= Fraction(alpha).limit_denominator(10 ** 12):
            break
        if 2 * i < m:                      # (i, m - i) with i < m - i: a real split
            l = i
        c = c * (m - i) // (i + 1)
    return l


def power_fixed_m(m, q, alpha=ALPHA, direction="more"):
    """The probability that the sign test rejects in the given direction when the number of discordant shots is m
    and each is 'pipeline wrong only' with probability q: for 'more', P(n01 <= l) = P(n10 >= m - l); for 'fewer',
    P(n10 <= l); l = critical_low(m, alpha)."""
    m = int(m)
    l = critical_low(m, alpha)
    if l < 0:
        return 0.0
    if direction == "more":
        return FS.binom_sf(m - l, m, float(q))
    if direction == "fewer":
        return FS.binom_cdf(l, m, float(q))
    raise ValueError("direction must be 'more' or 'fewer'")


def expected_discordant(matcher_errors, both_wrong_share, ratio):
    """With E_M expected errors of the matcher, a share beta of them on which the pipeline is wrong too, and a true
    ratio R of the two error rates: n01 = (1 - beta) E_M, n10 = (R - beta) E_M (so that (n10 + n11) / (n01 + n11) =
    R with n11 = beta E_M).  Exact rationals.  Returns (n10, n01)."""
    e, beta, r = Fraction(matcher_errors), Fraction(both_wrong_share), Fraction(ratio)
    n10, n01 = (r - beta) * e, (1 - beta) * e
    if n10 < 0 or n01 < 0:
        raise ValueError("no such counts: ratio %s with a both-wrong share %s" % (ratio, both_wrong_share))
    return n10, n01


def power_scenario(matcher_errors, both_wrong_share, ratio, alpha=ALPHA, direction="more"):
    """Plan section 2: the power "for a number of discordant shots fixed at its expected value": m = n10 + n01
    rounded to the nearest integer (a half upwards), q = n10 / (n10 + n01)."""
    n10, n01 = expected_discordant(matcher_errors, both_wrong_share, ratio)
    tot = n10 + n01
    m = int((2 * tot.numerator + tot.denominator) // (2 * tot.denominator))
    q = float(n10 / tot) if tot > 0 else 0.5
    return {"expected_n10": float(n10), "expected_n01": float(n01), "m": m, "q": q,
            "critical_low": critical_low(m, alpha), "direction": direction, "alpha": alpha,
            "power": power_fixed_m(m, q, alpha, direction)}


def _f_ratio(p):
    f = F_COUNTS[p]
    return Fraction(f["n10"] + f["n11"], f["n01"] + f["n11"])


def _f_share(p):
    f = F_COUNTS[p]
    return Fraction(f["n11"], f["n01"] + f["n11"])


def _f_matcher_errors(p, shots):
    f = F_COUNTS[p]
    return Fraction((f["n01"] + f["n11"]) * int(shots), f["shots"])


def _f_lower_end(p):
    f = F_COUNTS[p]
    return Fraction(FS.ratio_with_interval(f["n10"], f["n01"], f["n11"], CONF)["interval"][0])


def power_scenarios():
    """Every number of the power paragraph of plan section 2, as (key, order, what the plan says, the scenario's
    inputs).  The share of shots on which both are wrong is F's at the same p (p = 0.0015 for orders 3 and 4)."""
    b15, b10 = _f_share(0.0015), _f_share(0.001)
    e1, e2 = _f_matcher_errors(0.0015, 6000000), _f_matcher_errors(0.001, 14000000)
    e4 = _f_matcher_errors(0.0015, 6000000)
    return [
        ("order1_F_ratio", 1, "about 0.97", (e1, b15, _f_ratio(0.0015), "more")),
        ("order2_F_ratio", 2, "above 0.99", (e2, b10, _f_ratio(0.001), "more")),
        ("order1_lower_end_of_F", 1, "about 0.55", (e1, b15, _f_lower_end(0.0015), "more")),
        ("order2_lower_end_of_F", 2, "about 0.9", (e2, b10, _f_lower_end(0.001), "more")),
        ("order3_rate_7e-6_ratio_1.5", 3, "about 0.45", (Fraction(56), b15, Fraction(3, 2), "more")),
        ("order3_rate_4e-6_ratio_1.5", 3, "about 0.25", (Fraction(32), b15, Fraction(3, 2), "more")),
        ("order3_rate_1e-5_ratio_1.5", 3, "about 0.7", (Fraction(80), b15, Fraction(3, 2), "more")),
        ("order3_rate_7e-6_ratio_1.3", 3, "about 0.2", (Fraction(56), b15, Fraction(13, 10), "more")),
        ("order4_ratio_1.3", 4, "about 0.8", (e4, b15, Fraction(13, 10), "more")),
        ("order4_ratio_1.2", 4, "about one half", (e4, b15, Fraction(6, 5), "more")),
        ("order4_ratio_0.8", 4, "about one half", (e4, b15, Fraction(4, 5), "fewer")),
    ]


def plan_power_table(alpha=ALPHA):
    """{key: {'order', 'plan_says', 'power', 'm', 'q', ...}} for every scenario of plan section 2."""
    out = {}
    for key, k, says, (e_m, beta, ratio, direction) in power_scenarios():
        sc = power_scenario(e_m, beta, ratio, alpha, direction)
        sc.update({"order": k, "plan_says": says, "matcher_errors_expected": float(e_m),
                   "both_wrong_share": float(beta), "ratio": float(ratio)})
        out[key] = sc
    return out


# The values that the pure self-checks recompute (plan section 2: "recomputed by the pure self-checks before the
# run ... and corrected by a dated entry if a number differs"), to four decimals; the plan's section 7 gives them.
POWER_RECOMPUTED = {
    "order1_F_ratio": 0.9812, "order1_lower_end_of_F": 0.5336,
    "order2_F_ratio": 0.9997, "order2_lower_end_of_F": 0.8850,
    "order3_rate_7e-6_ratio_1.5": 0.5451, "order3_rate_4e-6_ratio_1.5": 0.2234,
    "order3_rate_1e-5_ratio_1.5": 0.7141, "order3_rate_7e-6_ratio_1.3": 0.1512,
    "order4_ratio_1.3": 0.8431, "order4_ratio_1.2": 0.4470, "order4_ratio_0.8": 0.5912,
}


def power_of_order(k, table=None):
    """The scenarios of one order, for the summary (what is reported with G.02 and G.03)."""
    table = plan_power_table() if table is None else table
    return dict((key, v) for key, v in table.items() if int(v["order"]) == int(k))
