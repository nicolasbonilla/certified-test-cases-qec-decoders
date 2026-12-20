#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
f_summary.py -- F_SUMMARY.txt and f_results.json of MEASUREMENT F, made from the checkpoint (f_checkpoint.json) and
the ledger (f_ledger.json) WHATEVER HAPPENED to the session.  STANDARD LIBRARY ONLY: it only reads files, adds
counts and calls f_stats.py; it runs no network, no sampler and no matcher.

    summarize(out_dir, ...)      writes both files into out_dir; returns the exit code of the session
    exit_code_of(checkpoint)     the exit code that a checkpoint stands for (10 when the session did not end by
                                 itself: the checkpoint still says 'running', or cannot be read)
    build_results(ck, ledger)    the dict of f_results.json (used by the tests on made-up checkpoints)

WHAT IS REPORTED (PLAN_MEDIDA_F.md, second text, section 4), per p and basis and for the two bases together: the
shots made, the four counts (those of double precision on the discordant shots, those of the screen elsewhere), the
two logical error rates with exact 95 % binomial intervals, n10, n01 and the exact two-sided sign test, the ratio of
the two rates with its CONDITIONAL interval (f_stats.ratio_with_interval), the re-evaluation counts and the shots
whose outcome changed, the times, the seeds (per block), the hashes; per p the THREE PAIRS of discordant counts of
plan section 2 (f_stats.three_pairs: final; the screen's alone; final plus the changes implied by the sample); and
the sentences F.01 to F.05 with 'applies', 'does not apply' or 'NOT SAID'.  The tests per basis are descriptive, not
a sentence.  ONLY BLOCKS THAT WERE CLOSED COUNT: a block that was screened but whose double-precision passes did not
come back is listed apart and enters no number.

WHAT MAY BE SAID AFTER A STOP is fixed by the plan (section 5) and applied here mechanically
(f_core.may_say_sentences): after exit 15 no sentence for any p; after exit 10 BY ONE OF THE PLAN'S THREE CAUSES
(the cap of double-precision passes, a signal, the notebook killed from outside) a p whose status is 'complete' or
'cut' keeps its sentences and the p that was in progress has none; after exit 10 by any other cause (a defect that
the program found in its own bookkeeping, an unexpected error, a cause that is not recorded) no sentence for any
p, as after exit 15 (reports/44, N1).  The cause is read from the checkpoint ('stop' -> 'kind', written by
f_measure.py); a checkpoint that still says 'running' stands for a kill from outside, unless the run script saw
the program's process end by itself (--measure-rc, or the row '02_measure' that the script writes into steps.tsv
when the step ends), which is an unexpected error.  A record of a disagreement of the screen
(F_SCREEN_DISAGREES.json) next to a checkpoint that does not say 15 decides: exit 15.  The summary says which case
it is.  F.05, which speaks of all the values of p, is said only when every p of the table may say its own.  Nothing
is resumed or repeated.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import f_core as C  # noqa: E402
import f_stats as S  # noqa: E402

NOT_SAID = (
    "anything about other distances, other models, other noise models or the vendor's deployed arithmetic (the "
    "vendor's 16-bit runner is not what is measured: rule 1 compared it with my copy at p = 0.006 and 0.003 only)",
    "that the certified failing sets cause the difference (the measurement does not identify the faults of a shot)",
    "any extrapolation in p or in d; no crossing point beyond a bracket between two values of p; no fitted curve",
    "(i) that this measurement meets, decides or redefines criterion (b) of rule 5, whose outcome stays as the "
    "paper's appendix gives it",
    "(ii) that it was foreseen by REGLAS_DE_PARADA.md or is a stage of the audit",
    "(iii) that every forward pass of the Fast network was counted against the cap",
    "(iv) anything drawn from a single shot: no shot of this measurement is turned into a fault set, a candidate, a "
    "hit or a certified case, and none seeds a search, in this paper",
    "(v) that a number published by the vendor is contradicted: its tables stop at p = 0.003, and three of the four "
    "values of p here lie below them",
)
SAID_WITH_THE_RESULT = (
    "the counts are those of my copy (double precision on the shots that the screen found discordant, single "
    "precision elsewhere), not of the vendor's 16-bit runner",
    "the interval of the ratio is conditional on the number of discordant shots and on the number of shots on which "
    "both are wrong",
    "the tests per basis are descriptive: only the test of the two bases together decides a sentence",
    "a cut depends on the clock and on how many shots had to wait for double precision (the discordant ones and the "
    "sampled in-margin ones), never on which of the two decoders erred; the sign test, conditional on the number of "
    "discordant shots, stays exact; the intervals of the two rates assume a number of shots fixed in advance and are "
    "nominal to that extent",
    "the 20,000 shots of rule 1 are not pooled with these",
    "one run: the measurement is not resumed and not repeated; Stim gives the same shots for a seed only on the same "
    "kind of machine (the SHA-256 of every block's shots is stored)",
)
RULE_AFTER_A_STOP = ("After exit 15 no sentence is said for any p.  After exit 10 (the cap of double-precision "
                     "passes, a signal, the notebook killed from outside), a p whose status is \"complete\" or "
                     "\"cut\" keeps its sentences, and the p that was in progress has none.  Nothing is resumed or "
                     "repeated.  [An exit 10 of ANY OTHER cause -- a defect found by the program in its own "
                     "bookkeeping, an unexpected error, a cause that is not recorded -- is treated as exit 15: no "
                     "sentence for any p.]")
CONTEXT = ("This measurement was decided and planned AFTER all the results of sessions 1 to 6 were seen, and because "
           "of them.  It is a separate study with its own rules, its own plan and its own count: it does not raise "
           "the cap of rule 3 and adds no candidate to the searches.  The passes of the Fast network made here (the "
           "port check and stop rule 2 included) are counted in the ledger of this measurement, not in the ledger of "
           "rule 3; the two ledgers are never added.  The independent reader's gate: reports/44 (run only with "
           "conditions).")


def exit_code_of(ck_path):
    try:
        ck = C.read_json(ck_path)
    except (OSError, ValueError):
        return C.EXIT_STOPPED
    code = ck.get("exit_code")
    if ck.get("state") == "running" or code is None:
        return C.EXIT_STOPPED
    try:
        return int(code)
    except (TypeError, ValueError):
        return C.EXIT_STOPPED


def stop_kind_of(ck, ended=None, process_exit_code=None):
    """Why the session of a checkpoint stopped (one of f_core.STOP_*), or None when it did not stop (exit 0 or 14).
    A checkpoint that still says 'running' was left by a notebook killed from outside -- unless the run script saw
    the program's process end by itself (process_exit_code; f_core.stop_kind_of_an_open_checkpoint): that is an
    unexpected error.  A checkpoint written without a kind is read by the text of its reason; what cannot be
    recognised is STOP_UNKNOWN (no sentence)."""
    code = ck.get("exit_code")
    if ended is None:
        ended = ck.get("state") != "running" and code is not None
    if not ended:
        return C.stop_kind_of_an_open_checkpoint(process_exit_code)
    try:
        code = int(code)
    except (TypeError, ValueError):
        return C.STOP_UNKNOWN
    if code == C.EXIT_SCREEN:
        return C.STOP_SCREEN
    if code == C.EXIT_RULE2:
        return C.STOP_RULE2
    if code in (C.EXIT_OK, C.EXIT_CUT):
        return None
    stop = ck.get("stop")
    if not isinstance(stop, dict) or not stop:
        return C.STOP_UNKNOWN
    by_reason = C.stop_kind_from_reason(stop.get("reason"))
    if by_reason in (C.STOP_DEFECT, C.STOP_ERROR):
        # a reason that starts with "DEFECT" or "ERROR" gives no sentence for any p, whatever kind is written
        # next to it (the program never writes the two apart; this is the careful side)
        return by_reason
    return stop.get("kind") or by_reason


def _zero():
    return dict((c, 0) for c in C.CATS)


def _add_counts(a, b):
    for c in C.CATS:
        a[c] += int(b[c])


def _merge(a, b):
    for key, v in (b or {}).items():
        a[key] = a.get(key, 0) + int(v)


def _max(a, b):
    vals = [v for v in (a, b) if isinstance(v, (int, float))]
    return max(vals) if vals else None


def aggregate_blocks(blocks):
    """Totals of a list of CLOSED blocks."""
    out = {"blocks": 0, "shots": 0, "counts": _zero(), "counts_by_the_screen": _zero(),
           "screen_in_margin_shots": 0, "in_margin_concordant": 0, "zero_syndrome_shots": 0,
           "reevaluated": {"discordant": 0, "sample": 0}, "changed": {"discordant": 0, "sample": 0},
           "discordant_moves": {}, "sample_moves": {},
           "agreement_with_the_screen": {"delta_near_max": None, "delta_all_max": None,
                                         "decisions_differing_inside_the_margin": 0,
                                         "decisions_differing_outside_the_margin": 0,
                                         "shots_with_a_differing_decision": 0, "shots": 0},
           "seconds_screened": 0.0, "seeds": []}
    for b in blocks:
        if b.get("status") != "complete":
            continue
        out["blocks"] += 1
        out["shots"] += int(b["shots"])
        _add_counts(out["counts"], b["counts"])
        _add_counts(out["counts_by_the_screen"], b["counts_by_the_screen"])
        out["screen_in_margin_shots"] += int(b.get("screen_in_margin_shots", 0))
        out["in_margin_concordant"] += int(b.get("in_margin_concordant", 0))
        out["zero_syndrome_shots"] += int(b.get("zero_syndrome_shots", 0))
        for key in ("discordant", "sample"):
            out["reevaluated"][key] += int(b["reevaluated"][key])
            out["changed"][key] += int(b["changed"][key])
        _merge(out["discordant_moves"], b["changed"].get("discordant_moves"))
        _merge(out["sample_moves"], b["changed"].get("sample_moves"))
        ag = b.get("agreement_with_the_screen")
        if ag:
            tot = out["agreement_with_the_screen"]
            tot["delta_near_max"] = _max(tot["delta_near_max"], ag.get("delta_near_max"))
            tot["delta_all_max"] = _max(tot["delta_all_max"], ag.get("delta_all_max"))
            for key in ("decisions_differing_inside_the_margin", "decisions_differing_outside_the_margin",
                        "shots_with_a_differing_decision", "shots"):
                tot[key] += int(ag.get(key, 0) or 0)
        out["seconds_screened"] += float((b.get("seconds") or {}).get("screened", 0.0) or 0.0)
        out["seeds"].append(int(b["seed"]))
    if sum(out["counts"].values()) != out["shots"] or sum(out["counts_by_the_screen"].values()) != out["shots"]:
        raise AssertionError("the four counts do not add up to the shots: %r, %r, %d shots"
                             % (out["counts"], out["counts_by_the_screen"], out["shots"]))
    return out


def sample_report(agg_both, rest, sample_all_below, sample_denominator, conf=C.CONF):
    """Plan section 2: of the concordant shots with a screen decision inside the margin, the sample that was
    re-evaluated, the number whose outcome changed, and what that implies for those not re-evaluated."""
    n_in = int(agg_both["in_margin_concordant"])
    s_hash, c_hash = int(agg_both["reevaluated"]["sample"]), int(agg_both["changed"]["sample"])
    moves = dict(agg_both["sample_moves"])
    rest = rest or {}
    all_of_them = bool(rest.get("needed")) and n_in < int(sample_all_below)
    s, c = s_hash, c_hash
    if all_of_them:
        s += int(rest.get("reevaluated", 0))
        c += int(rest.get("changed", 0))
        _merge(moves, rest.get("moves"))
    lo, hi = S.clopper_pearson(min(c, s), s, conf) if s > 0 else (0.0, 1.0)
    left = n_in - s
    c10 = int(moves.get("both_right>pipeline_wrong_only", 0))
    c01 = int(moves.get("both_wrong>matcher_wrong_only", 0))
    out = {"concordant_shots_with_a_screen_decision_inside_the_margin": n_in,
           "rule": ("all of them (fewer than %d at this p)" % (int(sample_all_below),) if all_of_them else
                    "the sample fixed by a hash of the shot, 1 in %d" % (int(sample_denominator),)),
           "reevaluated": s, "of_which_by_the_hash_sample": s_hash, "outcome_changed": c, "moves": moves,
           "fraction_changed": (c / s) if s > 0 else None, "fraction_changed_interval": [lo, hi], "conf": conf,
           "not_reevaluated": left,
           # the two ways a concordant shot can change (the matcher's prediction does not depend on precision)
           "to_n10": c10,       # both right by the screen, pipeline wrong only in double precision
           "to_n01": c01,       # both wrong by the screen, matcher wrong only in double precision
           "changes_of_another_kind (must be 0)": c - c10 - c01,
           "implied_for_the_shots_not_reevaluated": None,
           "note": "the counts of these shots stay those of the screen (plan section 2); what their changes imply for "
                   "n10 and n01 is pair (iii) of 'three_pairs'; the shots outside the margin are not re-evaluated "
                   "unless discordant: for them the agreement rests on the port check and on the differences "
                   "measured on the re-evaluated shots, not on a proof"}
    if left < 0:
        out["implied_for_the_shots_not_reevaluated"] = "MORE RE-EVALUATED THAN COUNTED: a block was not closed"
    elif left == 0:
        out["implied_for_the_shots_not_reevaluated"] = {"expected_changed": 0.0, "upper": 0.0,
                                                        "text": "every such shot was re-evaluated"}
    elif s > 0:
        out["implied_for_the_shots_not_reevaluated"] = {
            "expected_changed": left * c / s, "upper": left * hi,
            "text": "if the %d not re-evaluated change at the rate of the sample: about %.3g of them (at most %.4g "
                    "with the upper end of the exact %g %% interval of that rate)"
                    % (left, left * c / s, left * hi, 100.0 * conf)}
    else:
        out["implied_for_the_shots_not_reevaluated"] = {"expected_changed": None, "upper": float(left),
                                                        "text": "no shot of the sample: nothing is known about the "
                                                                "%d not re-evaluated" % (left,)}
    return out


def build_results(ck, ledger=None, meta=None):
    """The dict of f_results.json from a checkpoint (and the ledger file, when it could be read)."""
    meta = dict(meta or {})
    cfg = ck.get("config") or {}
    conf = float(cfg.get("conf", C.CONF))
    alpha = float(cfg.get("alpha_per_p", C.ALPHA_PER_P))
    bases = list(cfg.get("bases") or C.BASES)
    d = int(cfg.get("d", C.D))
    code = ck.get("exit_code")
    ended = ck.get("state") != "running" and code is not None
    code = int(code) if ended else C.EXIT_STOPPED
    # how the program's process ended, when the run script saw it (None: not known, e.g. a summary made by hand)
    process_rc = meta.get("exit_code_of_the_programs_process")
    stop_kind = stop_kind_of(ck, ended, process_rc)
    record_of_15 = bool(meta.get("a_record_of_a_disagreement_of_the_screen_exists"))
    if record_of_15 and code != C.EXIT_SCREEN:
        # F_SCREEN_DISAGREES.json is written BEFORE the checkpoint is closed: a session killed between the two
        # leaves a checkpoint that does not say 15.  The record decides, as in vm/run_measure_f.sh: exit 15.
        code, stop_kind = C.EXIT_SCREEN, C.STOP_SCREEN
    out = {
        "what": "results of measurement F (PLAN_MEDIDA_F.md): sampled logical error rates of the Fast pipeline and "
                "of PyMatching alone on the same shots, d = T = %d" % (d,),
        "context": CONTEXT,
        "exit_code": code, "exit_meaning": C.EXIT_MEANING.get(code, "unknown"),
        "session_ended_by_itself": bool(ended),
        "state_of_the_checkpoint": ck.get("state"), "stop": ck.get("stop"),
        "rule_after_a_stop (plan section 5)": RULE_AFTER_A_STOP,
        # why the session stopped, and -- for exit 10 -- which of its two kinds this is (reports/44, N1)
        "stop_kind": stop_kind,
        "exit_10_is_of_the_kind_that_keeps_the_sentences_of_a_finished_p": (
            bool(stop_kind in C.STOPS_THAT_KEEP_SENTENCES) if code == C.EXIT_STOPPED else None),
        "exit_code_of_the_programs_process (as the run script saw it)": process_rc,
        "exit_code_of_the_checkpoint": ck.get("exit_code"),
        "a_record_of_a_disagreement_of_the_screen_exists": record_of_15,
        "p_whose_sentences_may_be_said": [], "p_without_sentences": {},
        # the clocks of the session (seconds per double-precision pass, time of one block, the end of the step)
        "clocks": ck.get("clocks"),
        "plan": {"file": C.PLAN_NAME, "sha256_pinned": C.PLAN_F_SHA256, "sha256_found": ck.get("plan_sha256_found")},
        "hashes": {"code": ck.get("code"), "weights_sha256": ck.get("weights_sha256")},
        "network": ck.get("network"), "versions": ck.get("versions"), "screen": ck.get("screen"),
        "double_precision": ck.get("double_precision"), "rule2": ck.get("rule2"), "port_check": ck.get("port_check"),
        "config": cfg, "run_options": ck.get("run_options"),
        "numbers_as_planned": ck.get("numbers_as_planned"), "differences_from_plan": ck.get("differences_from_plan"),
        "level_of_the_test_per_p": alpha, "confidence_of_the_intervals": conf,
        "session": meta, "started_utc": ck.get("started_utc"), "updated_utc": ck.get("updated_utc"),
        "timing_seconds": ck.get("timing"), "throughput": ck.get("throughput"),
        "per_p": {}, "sentences": [], "ledger": ledger, "changed_shots": ck.get("changed_shots") or [],
        "changed_shots_not_listed": ck.get("changed_shots_not_listed", 0),
        "flags": list(ck.get("flags") or []), "not_said": list(NOT_SAID),
        "said_with_the_result": list(SAID_WITH_THE_RESULT),
    }
    rows = []
    silent = {}
    for key in ck.get("order_of_ps") or sorted(ck.get("ps") or {}):
        ps = ck["ps"][key]
        p = float(ps["p"])
        per = {"order": int(ps["order"]), "p": p, "status": ps.get("status"), "cut_by": ps.get("cut_by"),
               "max_shots_per_basis": int(ps["max_shots_per_basis"]), "limit_min": ps.get("limit_min"),
               "seconds": ps.get("seconds"), "started_utc": ps.get("started_utc"), "ended_utc": ps.get("ended_utc"),
               "circuit_sha256": ps.get("circuit_sha256"), "matcher": ps.get("matcher"),
               "sample_rule_of_the_run": ps.get("sample_rule"), "rest": ps.get("rest"),
               # the numbers that the cut of this p was decided with (the clock, the passes waiting, the measured
               # seconds per pass, the time of one block): written by f_measure.run_p for every p that is cut
               "cut_detail": ps.get("cut_detail"),
               "blocks": ps.get("blocks") or [], "blocks_not_counted": ps.get("blocks_not_counted") or []}
        both = aggregate_blocks(per["blocks"])
        for basis in bases:
            agg = aggregate_blocks([b for b in per["blocks"] if b.get("basis") == basis])
            agg["statistics"] = S.table_statistics(agg["counts"], conf, alpha)
            agg["statistics_by_the_screen_alone (information)"] = S.table_statistics(agg["counts_by_the_screen"],
                                                                                    conf, alpha)
            # plan section 4: "The tests per basis are descriptive: only the test of the two bases together decides
            # a sentence."
            agg["the_tests_of_one_basis_are"] = S.DESCRIPTIVE
            agg["statistics"]["sign_test"]["this_test_is"] = S.DESCRIPTIVE
            agg["first_and_last_seed"] = [min(agg["seeds"]), max(agg["seeds"])] if agg["seeds"] else None
            del agg["seeds"]
            per[basis] = agg
        del both["seeds"]
        both["statistics"] = S.table_statistics(both["counts"], conf, alpha)
        both["statistics_by_the_screen_alone (information)"] = S.table_statistics(both["counts_by_the_screen"],
                                                                                 conf, alpha)
        per["both"] = both
        per["shots_planned"] = len(bases) * per["max_shots_per_basis"]
        per["sample"] = sample_report(both, ps.get("rest"), cfg.get("sample_all_below", C.SAMPLE_ALL_BELOW),
                                      cfg.get("sample_denominator", C.SAMPLE_DENOMINATOR), conf)
        per["shots_per_second"] = (both["shots"] / both["seconds_screened"]) if both["seconds_screened"] > 0 else None
        # the three pairs of discordant counts (plan section 2, "What follows from the sample")
        sm = per["sample"]
        final_pair = (both["counts"]["pipeline_wrong_only"], both["counts"]["matcher_wrong_only"])
        screen_pair = (both["counts_by_the_screen"]["pipeline_wrong_only"],
                       both["counts_by_the_screen"]["matcher_wrong_only"])
        try:
            pairs = S.three_pairs(final_pair, screen_pair,
                                  {"in_margin": sm["concordant_shots_with_a_screen_decision_inside_the_margin"],
                                   "reevaluated": sm["reevaluated"], "to_n10": sm["to_n10"], "to_n01": sm["to_n01"]},
                                  alpha)
        except ValueError as exc:
            # the sample of this p does not add up (a session that stopped inside the p): pair (iii) cannot be made
            pairs = S.three_pairs(final_pair, screen_pair,
                                  {"in_margin": 1, "reevaluated": 0, "to_n10": 0, "to_n01": 0}, alpha)
            pairs["note"] = "pair (iii) is not available: %s" % (exc,)
        per["three_pairs"] = pairs
        cut_by = per["cut_by"] if per["status"] == "cut" else None
        sentences = S.sentences_for_p(p, both["statistics"], pairs, cut_by=cut_by,
                                      shots_planned=per["shots_planned"], d=d)
        # what may be said after a stop (plan section 5); after exit 10 it depends on WHY the session stopped
        may, why = C.may_say_sentences(code, per["status"], stop_kind)
        per["sentences_may_be_said"] = bool(may)
        per["sentences_may_be_said_why"] = why
        for s in sentences:
            s["said"] = bool(may and s["applies"])
            if not may:
                s.update({"applies": False, "text": None, "why": "NOT SAID: " + why, "not_said": True})
        if may:
            out["p_whose_sentences_may_be_said"].append(C.pk(p))
        else:
            silent[C.pk(p)] = why
        per["sentences"] = sentences
        out["sentences"].extend(sentences)
        rows.append({"p": p, "stats": both["statistics"], "pairs": pairs})
        out["per_p"][C.pk(p)] = per
    out["p_without_sentences"] = silent
    out["p_in_the_plans_order"] = list(out["per_p"])       # (a JSON file written with sorted keys loses this order)
    if not rows:
        f05 = {"id": "F.05", "applies": False, "text": None, "between": None, "pattern": [], "readings": {},
               "why": "no value of p", "not_significant_above": []}
    elif silent:
        # F.05 speaks of every value of p: it is said only when each of them may say its own sentences
        f05 = {"id": "F.05", "applies": False, "text": None, "between": None, "pattern": [], "readings": {},
               "not_significant_above": [], "not_said": True,
               "why": "NOT SAID: F.05 speaks of all the values of p, and %s" % (
                   "; ".join("p = %s: %s" % kv for kv in sorted(silent.items())),)}
    else:
        f05 = S.crossing(rows, d=d)
    out["F.05"] = f05
    out["sentences"].append({"id": "F.05", "p": None, "applies": f05["applies"], "text": f05["text"],
                             "why": f05["why"], "said": bool(f05["applies"]),
                             "not_said": bool(f05.get("not_said"))})
    return out


# ----------------------------------------------------------------------------
# the text
# ----------------------------------------------------------------------------

def _g(x, digits=4):
    return "-" if x is None else ("%.*g" % (int(digits), float(x)))


def _interval(iv, digits=4):
    if not iv:
        return "-"
    return "%s to %s" % (_g(iv[0], digits), "infinity" if iv[1] is None else _g(iv[1], digits))


def _table(per, bases):
    cols = ["both"] + list(bases)
    names = {"both": "two bases together"}
    lines = ["  %-38s %s" % ("", "  ".join("%24s" % (names.get(c, "basis " + c),) for c in cols))]

    def row(label, fn):
        lines.append("  %-38s %s" % (label, "  ".join("%24s" % (fn(per[c]),) for c in cols)))

    row("shots made", lambda a: "%d" % (a["shots"],))
    row("both right", lambda a: "%d" % (a["counts"]["both_right"],))
    row("pipeline wrong only (n10)", lambda a: "%d" % (a["counts"]["pipeline_wrong_only"],))
    row("matcher wrong only (n01)", lambda a: "%d" % (a["counts"]["matcher_wrong_only"],))
    row("both wrong (n11)", lambda a: "%d" % (a["counts"]["both_wrong"],))
    row("logical errors, pipeline", lambda a: "%d" % (a["statistics"]["pipeline"]["errors"],))
    row("  rate", lambda a: _g(a["statistics"]["pipeline"]["rate"]))
    row("  exact 95 % interval", lambda a: _interval(a["statistics"]["pipeline"]["interval"]))
    row("logical errors, PyMatching alone", lambda a: "%d" % (a["statistics"]["matcher"]["errors"],))
    row("  rate", lambda a: _g(a["statistics"]["matcher"]["rate"]))
    row("  exact 95 % interval", lambda a: _interval(a["statistics"]["matcher"]["interval"]))
    row("sign test n10 against n01, p-value", lambda a: _g(a["statistics"]["sign_test"]["p_value"]))
    row("ratio of the two rates", lambda a: _g(a["statistics"]["ratio"]["value"]))
    row("  its 95 % CONDITIONAL interval", lambda a: _interval(a["statistics"]["ratio"]["interval"]))
    row("discordant shots re-evaluated", lambda a: "%d" % (a["reevaluated"]["discordant"],))
    row("  of which the outcome changed", lambda a: "%d" % (a["changed"]["discordant"],))
    row("by the screen alone: n10 / n01", lambda a: "%d / %d" % (a["counts_by_the_screen"]["pipeline_wrong_only"],
                                                               a["counts_by_the_screen"]["matcher_wrong_only"]))
    lines.append("  (the columns 'basis X' and 'basis Z', their sign tests included, are %s: only the two bases "
                 "together decide; the ratio's interval is %s)" % (S.DESCRIPTIVE, S.CONDITIONAL))
    return lines


def _pairs_lines(pairs):
    """The three pairs of discordant counts of one p (plan section 2), as text."""
    lines = ["  the three pairs of discordant counts (plan section 2: F.01 or F.02 is said only if the sign test "
             "rejects, in the same direction, for all three):"]
    labels = {"(i)": "final", "(ii)": "the screen's alone", "(iii)": "final + the changes implied by the sample"}
    for q in pairs["pairs"]:
        if q.get("p_value") is None:
            lines.append("    %-5s %-42s not available (%s)" % (q["id"], labels.get(q["id"], ""), q.get("note")))
            continue
        extra = ""
        if q["id"] == "(iii)":
            imp = q["implied_for_the_shots_not_reevaluated"]
            extra = ("   [added to n10: %s, rounded to %d (observed in the sample %d + implied for the %d not "
                     "re-evaluated %s); added to n01: %s, rounded to %d (observed %d + implied %s)]"
                     % (_g(q["added_n10"], 6), q["added_n10_rounded"], q["observed_in_the_sample"]["to_n10"],
                        imp["shots_not_reevaluated"], _g(imp["to_n10"], 6), _g(q["added_n01"], 6),
                        q["added_n01_rounded"], q["observed_in_the_sample"]["to_n01"], _g(imp["to_n01"], 6)))
        lines.append("    %-5s %-42s n10 = %d, n01 = %d; p-value %s; %s%s"
                     % (q["id"], labels.get(q["id"], ""), q["n10"], q["n01"], _g(q["p_value"]),
                        ("rejects (%s)" % (q["direction"],)) if q["rejects"] else "does not reject", extra))
    lines.append("    decision for this p: %s" % ({"more": "MORE logical errors of the pipeline (F.01)",
                                                  "fewer": "FEWER logical errors of the pipeline (F.02)"}.get(
        pairs["decision"], "not significant (F.03): the three do not all reject in the same direction"),))
    if pairs.get("note"):
        lines.append("    NOTE: %s" % (pairs["note"],))
    return lines


def summary_text(res):
    L = []
    add = L.append
    meta = res.get("session") or {}
    add("MEASUREMENT F (PLAN_MEDIDA_F.md) -- SUMMARY")
    add("status            : %s" % (meta.get("status") or "-",))
    add("reason            : %s" % (meta.get("reason") or "-",))
    add("exit code         : %s (%s)%s" % (res["exit_code"], res["exit_meaning"],
                                           "" if res["session_ended_by_itself"] else
                                           "   THE SESSION DID NOT END BY ITSELF: what follows is what its checkpoint holds"))
    rc = res.get("exit_code_of_the_programs_process (as the run script saw it)")
    if rc is not None:
        add("program's process : ended with exit code %s, as the run script saw it (124 and 137: the step's time limit "
            "or a kill)" % (rc,))
    if res.get("a_record_of_a_disagreement_of_the_screen_exists") and res.get("exit_code_of_the_checkpoint") != C.EXIT_SCREEN:
        add("NOTE              : the checkpoint does not say 15 (it says %r), but a record of a disagreement of the "
            "screen exists (%s): the record decides -- exit 15" % (res.get("exit_code_of_the_checkpoint"),
                                                                    C.DISAGREES_NAME))
    stop = res.get("stop")
    if stop:
        add("stopped           : %s" % (str(stop.get("reason"))[:3000],))
    if res["exit_code"] not in (C.EXIT_OK, C.EXIT_CUT):
        add("cause of the stop : %s" % (res.get("stop_kind") or C.STOP_UNKNOWN,))
    plan = res["plan"]
    add("plan              : %s; SHA-256 found %s; pinned in src/f_core.py %s; equal: %s"
        % (plan["file"], plan["sha256_found"] or meta.get("plan_sha") or "-", plan["sha256_pinned"],
           "yes" if (plan["sha256_found"] or meta.get("plan_sha")) == plan["sha256_pinned"] else "NO OR NOT CHECKED"))
    add("rules file        : SHA-256 %s" % (meta.get("rules_sha") or "-",))
    code = (res["hashes"].get("code") or {})
    add("code              : hash of src/ and vm/ %s" % (meta.get("code_hash") or code.get("hash_of_src_and_vm") or "-",))
    add("weights           : SHA-256 %s" % (res["hashes"].get("weights_sha256") or "-",))
    v = res.get("versions") or {}
    add("versions          : Python %s; numpy %s; stim %s; pymatching %s; torch %s"
        % (str(v.get("python", "-")).split()[0] if v.get("python") else "-", v.get("numpy", "-"), v.get("stim", "-"),
           v.get("pymatching", "-"), v.get("torch", "-")))
    scr = res.get("screen") or {}
    add("graphics card     : %s; the screen ran on: %s%s" % (meta.get("gpu") or scr.get("gpu_name") or "-",
                                                             scr.get("device", "-"),
                                                             "" if scr.get("on_gpu") else "  (NOT a graphics card)"))
    dp = res.get("double_precision") or {}
    add("double precision  : my copy (pipeline.run_network, mode f64); %s passes; run in: %s%s"
        % (dp.get("passes", "-"), dp.get("mode", "-"),
           "" if not dp.get("fallback") else "; FALLBACK: %s" % (str(dp.get("fallback"))[:300],)))
    add("numbers as planned: %s" % ("yes" if res.get("numbers_as_planned") else
                                    "NO -- %s" % (", ".join(res.get("differences_from_plan") or []) or "unknown",)))
    add("minutes           : %s" % (meta.get("minutes") or "-",))
    add("")
    add(CONTEXT)
    add("")
    r2 = res.get("rule2")
    if r2:
        add("STOP RULE 2 (zero syndrome): %s" % ("A CORRECTION IS PROPOSED: everything stops" if r2.get("fires") else
                                                 "no decision equals 1 (my copy in double precision and the screen, "
                                                 "both bases)",))
    else:
        add("STOP RULE 2 (zero syndrome): not reached")
    pc = res.get("port_check")
    if pc:
        add("PORT CHECK at d = %s: %s; %s inputs; largest difference over all decisions %s (limit %s), near the "
            "threshold %s (limit %s); decisions differing outside the margin %s, inside %s; logits not finite %s"
            % (res["config"].get("d", "-"), "passed" if pc.get("passed") else "FAILED: THE SCREEN DISAGREES WITH MY COPY",
               pc.get("inputs"), _g(pc.get("largest_difference_over_all_decisions")),
               _g((pc.get("limits") or {}).get("delta_all")), _g(pc.get("largest_difference_near_the_threshold")),
               _g((pc.get("limits") or {}).get("delta_near")), pc.get("decisions_differing_outside_the_margin"),
               pc.get("decisions_differing_inside_the_margin"), pc.get("non_finite_screen_logits")))
    else:
        add("PORT CHECK: not reached")
    add("")
    add("WHAT THE PLAN LETS THE RESULT SAY (section 4; per p, the two bases together; the sign test rejects when its")
    add("p-value is below 0.05 / 4 = %s; F.01 or F.02 needs it to reject, in the same direction, for the three pairs of"
        % (_g(res["level_of_the_test_per_p"]),))
    add("discordant counts of plan section 2; intervals: exact, two-sided, 2.5 % in each tail)")
    add("  After a stop (plan section 5): %s" % (RULE_AFTER_A_STOP,))
    silent = res.get("p_without_sentences") or {}
    if res["exit_code"] == C.EXIT_SCREEN:
        add("  EXIT 15: NO SENTENCE IS SAID FOR ANY p.  The counts below are what was measured before the stop; "
            "nothing is said of them.")
    elif res["exit_code"] == C.EXIT_STOPPED:
        kind = res.get("stop_kind") or C.STOP_UNKNOWN
        if kind in C.STOPS_THAT_KEEP_SENTENCES:
            add("  EXIT 10, THE CAUSE: %s -- one of the three causes after which a finished p keeps its sentences.  "
                "The sentences are said for p = %s (complete or cut); NO sentence for p = %s.  Nothing is resumed "
                "or repeated." % (kind, ", ".join(res.get("p_whose_sentences_may_be_said") or []) or "none",
                                  ", ".join(sorted(silent)) or "none"))
        else:
            add("  EXIT 10, THE CAUSE: %s -- NOT one of the three causes after which a finished p keeps its sentences "
                "(the cap of double-precision passes, a signal, the notebook killed from outside).  NO SENTENCE IS "
                "SAID FOR ANY p, exactly as after exit 15.  The counts below are what was written before the stop; "
                "nothing is said of them.  Nothing is resumed or repeated." % (kind,))
    elif silent:
        add("  NO sentence for p = %s." % (", ".join(sorted(silent)),))
    for s in res["sentences"]:
        where = "" if s.get("p") is None else " p = %g" % (s["p"],)
        if s["applies"]:
            add("  %s%s  applies: %s" % (s["id"], where, s["text"]))
        elif s.get("not_said"):
            add("  %s%s  %s" % (s["id"], where, s["why"]))
        else:
            add("  %s%s  does not apply (%s)" % (s["id"], where, s["why"]))
    f05 = res.get("F.05") or {}
    if f05.get("readings"):
        add("  F.05, the readings (only the strict one can make the sentence apply; the other two are %s): %s"
            % (S.DESCRIPTIVE,
               "; ".join("%s: %s" % (k, "no" if v is None else "between p = %g and p = %g" % (v[0], v[1]))
                         for k, v in sorted(f05["readings"].items()))))
    add("")
    add("THE COUNTS (those of double precision on the discordant shots, those of the screen elsewhere)")
    bases = list(res["config"].get("bases") or C.BASES)
    for key in res.get("p_in_the_plans_order") or list(res["per_p"]):
        per = res["per_p"][key]
        add("")
        state = per["status"]
        if state == "cut":
            state = "CUT BY %s" % (per["cut_by"],)
        add("p = %s (order %d): %s; %d shots made of %d planned; %s min of %s; %s shots per second while screening"
            % (key, per["order"], state, per["both"]["shots"], per["shots_planned"],
               _g(None if per["seconds"] is None else per["seconds"] / 60.0, 4), _g(per["limit_min"]),
               _g(per["shots_per_second"], 4)))
        if not per.get("sentences_may_be_said", True):
            add("  NO SENTENCE IS SAID FOR THIS p: %s" % (per.get("sentences_may_be_said_why"),))
        cd = per.get("cut_detail")
        if cd:
            # the numbers that the cut was decided with (reports/44, N4): none of them is a count by decoder
            add("  THE CUT, with the numbers that decided it: cut by %s; before %s block %s; this p had used %s s of "
                "its %s s; to the end of the step %s s; to the session's deadline %s s; passes waiting for double "
                "precision %s, at %s s per pass measured (%s passes timed) = %s s; one more block %s s; reserve %s s; "
                "so one more block needed %s s"
                % (cd.get("cut_by"), (cd.get("block_not_started") or {}).get("basis"),
                   (cd.get("block_not_started") or {}).get("block"), _g(cd.get("seconds_of_this_p_used"), 6),
                   _g(cd.get("limit_seconds_of_this_p"), 6), _g(cd.get("seconds_to_the_end_of_the_step"), 6),
                   _g(cd.get("seconds_to_the_deadline_of_the_session"), 6), cd.get("passes_waiting"),
                   _g(cd.get("seconds_per_pass"), 4), cd.get("passes_timed_so_far"),
                   _g(cd.get("seconds_the_passes_waiting_stand_for"), 6), _g(cd.get("seconds_of_one_block"), 6),
                   _g(cd.get("reserve_s"), 6), _g(cd.get("seconds_needed_to_start_one_more_block"), 6)))
        elif per.get("status") == "cut":
            add("  THE CUT: cut by %s; THE NUMBERS THAT DECIDED IT ARE NOT IN THE CHECKPOINT" % (per.get("cut_by"),))
        L.extend(_table(per, bases))
        L.extend(_pairs_lines(per["three_pairs"]))
        sm = per["sample"]
        add("  concordant shots with a screen decision inside the margin of rule 1b: %d; re-evaluated: %d (%s); "
            "outcome changed: %d" % (sm["concordant_shots_with_a_screen_decision_inside_the_margin"], sm["reevaluated"],
                                     sm["rule"], sm["outcome_changed"]))
        imp = sm["implied_for_the_shots_not_reevaluated"]
        add("    not re-evaluated: %d; %s" % (sm["not_reevaluated"], imp["text"] if isinstance(imp, dict) else imp))
        if sm["moves"]:
            add("    the changes: %s" % (", ".join("%s: %d" % kv for kv in sorted(sm["moves"].items())),))
        if per["both"]["discordant_moves"]:
            add("    discordant shots whose outcome changed: %s"
                % (", ".join("%s: %d" % kv for kv in sorted(per["both"]["discordant_moves"].items())),))
        ag = per["both"]["agreement_with_the_screen"]
        add("  the screen against double precision on the %d re-evaluated shots of the closed blocks: largest "
            "difference over all decisions %s, near the threshold %s; decisions that differ inside the margin %d, "
            "outside %d" % (ag["shots"], _g(ag["delta_all_max"]), _g(ag["delta_near_max"]),
                            ag["decisions_differing_inside_the_margin"], ag["decisions_differing_outside_the_margin"]))
        for basis in bases:
            a = per[basis]
            add("  basis %s: %d blocks closed; seeds %s; zero-syndrome shots %d"
                % (basis, a["blocks"], "-" if not a["first_and_last_seed"] else "%d to %d" % tuple(a["first_and_last_seed"]),
                   a["zero_syndrome_shots"]))
        if per["blocks_not_counted"]:
            add("  BLOCKS SCREENED BUT NOT COUNTED (they enter no number above): %d -- %s"
                % (len(per["blocks_not_counted"]),
                   "; ".join("%s block %s: %s" % (b.get("basis"), b.get("block"), b.get("why"))
                             for b in per["blocks_not_counted"][:6])))
    add("")
    add("THE LEDGER OF THE MEASUREMENT (f_ledger.json; NOT the ledger of rule 3, which is not read or written)")
    led = res.get("ledger")
    if isinstance(led, dict):
        tot, caps = led.get("totals") or {}, led.get("caps") or {}
        add("  screened shots: %s of the cap %s; double-precision passes: %s of the cap %s (of which the measurement "
            "%s); screen passes apart, not in the cap: %s"
            % (tot.get("screened_shots"), caps.get("screened_shots"), tot.get("double_precision_passes"),
               caps.get("double_precision_passes"), tot.get("double_precision_passes_of_the_measurement"),
               tot.get("screen_passes_apart_not_in_the_cap")))
        for key in sorted(led.get("screened") or {}):
            add("  p of order %s (%s): screened %s; double precision %s"
                % (key, _g((led.get("p_of_order") or {}).get(key)),
                   ", ".join("%s %s" % kv for kv in sorted((led["screened"][key]).items())),
                   "; ".join("%s: %s" % (b, ", ".join("%s %s" % kv for kv in sorted(kinds.items())))
                             for b, kinds in sorted((led.get("f64") or {}).get(key, {}).items()))))
        add("  the port check and stop rule 2, in this ledger too (plan section 3): %s"
            % (", ".join("%s %s" % kv for kv in sorted((led.get("apart") or {}).items())),))
        if (led.get("prior") or {}).get("source"):
            add("  carried from an earlier run that screened nothing: %s double-precision passes"
                % ((led.get("prior") or {}).get("f64"),))
    else:
        add("  the ledger file could not be read: %s" % (led,))
    ck_clocks = res.get("clocks")
    if isinstance(ck_clocks, dict):
        add("")
        add("THE CLOCKS OF THE SESSION (what a cut is decided with: the clock and numbers of passes, never a count by "
            "decoder)")
        add("  seconds per double-precision pass, measured: %s (%s passes timed in %s s); one block: %s s to screen, "
            "%s passes; no new block while the passes waiting stand for more than %s s; a block must be finished %s s "
            "before the end of the step; launches of the screen that fell back to the synchronous path: %s"
            % (_g(ck_clocks.get("seconds_per_double_precision_pass"), 4), ck_clocks.get("passes_timed"),
               _g(ck_clocks.get("seconds_of_those_passes"), 6), _g(ck_clocks.get("seconds_to_screen_one_block"), 6),
               ck_clocks.get("passes_of_one_block"), _g(ck_clocks.get("backlog_wait_s"), 6),
               _g(ck_clocks.get("step_end_reserve_s"), 6),
               ck_clocks.get("launches_of_the_screen_that_fell_back_to_the_synchronous_path")))
    add("")
    add("SAID WITH THE RESULT (plan sections 2 and 4)")
    for text in res.get("said_with_the_result") or []:
        add("  - " + text)
    add("")
    add("NOT SAID, WHATEVER THE OUTCOME (plan section 4)")
    for text in res["not_said"]:
        add("  - " + text)
    flags = list(res.get("flags") or []) + list(meta.get("flags") or [])
    add("")
    add("FLAGS")
    if flags:
        for text in flags:
            add("  - " + str(text))
    else:
        add("  none")
    if res.get("changed_shots"):
        add("")
        add("SHOTS WHOSE OUTCOME CHANGED IN DOUBLE PRECISION (%d listed in f_results.json%s)"
            % (len(res["changed_shots"]), "" if not res.get("changed_shots_not_listed") else
               "; %d more not listed" % (res["changed_shots_not_listed"],)))
    steps = meta.get("steps")
    if steps:
        add("")
        add("STEPS (name, exit code, seconds)")
        for row in steps:
            add("  " + "  ".join(str(x) for x in row))
    add("")
    add("Per block (seed, SHA-256 of its shots, the four counts by the screen and after the re-evaluation, the shots")
    add("re-evaluated and changed): f_results.json, 'per_p' -> p -> 'blocks'.")
    return "\n".join(L) + "\n"


def _read_lines(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    except (OSError, TypeError):
        return []


STEPS_NAME = "steps.tsv"                 # written by vm/run_measure_f.sh into the output folder: name, exit code, seconds
MEASURE_STEP = "02_measure"              # the name of the measurement's step there


def _int_or_none(x):
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return None


def summarize(out_dir, status=None, reason=None, rules_sha=None, plan_sha=None, code_hash=None, gpu=None,
              minutes=None, steps_tsv=None, flags_path=None, process_exit_code=None):
    """Writes F_SUMMARY.txt and f_results.json into out_dir from what is there.  Returns the session's exit code.
    process_exit_code: the exit code of the measurement's process as the run script saw it (None when not known);
    it only tells, for a checkpoint that still says 'running', a kill from outside from a program that ended by
    itself (f_core.stop_kind_of_an_open_checkpoint)."""
    steps = [ln.split("\t") for ln in _read_lines(steps_tsv)] if steps_tsv else []
    process_rc = _int_or_none(process_exit_code)
    if process_rc is None:
        # the run script writes the exit code of each step into steps.tsv WHEN THE STEP ENDS: the row of the
        # measurement says the same to a summary made later, by hand, from what the session left (a notebook killed
        # from outside leaves no such row)
        for row in (steps or [ln.split("\t") for ln in _read_lines(os.path.join(out_dir, STEPS_NAME))]):
            if len(row) >= 2 and row[0] == MEASURE_STEP:
                process_rc = _int_or_none(row[1])
    meta = {"status": status, "reason": reason, "rules_sha": rules_sha, "plan_sha": plan_sha, "code_hash": code_hash,
            "gpu": gpu, "minutes": minutes, "flags": _read_lines(flags_path) if flags_path else [],
            "steps": steps,
            "exit_code_of_the_programs_process": process_rc,
            "a_record_of_a_disagreement_of_the_screen_exists": os.path.isfile(os.path.join(out_dir, C.DISAGREES_NAME)),
            "written_utc": C.now_utc()}
    ck_path = os.path.join(out_dir, C.CHECKPOINT_NAME)
    code = exit_code_of(ck_path)
    try:
        ledger = C.read_json(os.path.join(out_dir, C.LEDGER_NAME))
    except (OSError, ValueError) as exc:
        ledger = "not readable (%s: %s)" % (type(exc).__name__, exc)
    try:
        ck = C.read_json(ck_path)
    except (OSError, ValueError) as exc:
        text = ("MEASUREMENT F (PLAN_MEDIDA_F.md) -- SUMMARY\nstatus            : %s\nreason            : %s\n"
                "exit code         : %d (%s)\nNo checkpoint could be read (%s: %s): the measurement did not start, and "
                "no shot was made.\n\n%s\n" % (status or "-", reason or "-", code, C.EXIT_MEANING.get(code, "?"),
                                               type(exc).__name__, exc, CONTEXT))
        C.write_text(os.path.join(out_dir, C.SUMMARY_NAME), text)
        C.write_json_strict(os.path.join(out_dir, C.RESULTS_NAME), C.json_safe(
            {"what": "results of measurement F: no checkpoint, nothing was measured", "exit_code": code,
             "exit_meaning": C.EXIT_MEANING.get(code, "?"), "session": meta, "ledger": ledger, "per_p": {},
             "sentences": [], "context": CONTEXT}))
        sys.stdout.write(text)
        return code
    try:
        res = build_results(ck, ledger, meta)
        text = summary_text(res)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        text = ("MEASUREMENT F (PLAN_MEDIDA_F.md) -- SUMMARY\nstatus            : %s\nreason            : %s\n"
                "exit code         : %d (%s)\nTHE SUMMARY COULD NOT BE MADE FROM THE CHECKPOINT (a defect; the checkpoint "
                "%s is kept as it is and nothing of it may be said as a result):\n%s\n%s\n"
                % (status or "-", reason or "-", C.EXIT_STOPPED, C.EXIT_MEANING[C.EXIT_STOPPED], C.CHECKPOINT_NAME, tb,
                   CONTEXT))
        C.write_text(os.path.join(out_dir, C.SUMMARY_NAME), text)
        C.write_json_strict(os.path.join(out_dir, C.RESULTS_NAME), C.json_safe(
            {"what": "results of measurement F: the summary could not be made from the checkpoint",
             "exit_code": C.EXIT_STOPPED, "exit_meaning": C.EXIT_MEANING[C.EXIT_STOPPED], "error": tb,
             "exit_code_of_the_checkpoint": code, "session": meta, "ledger": ledger, "context": CONTEXT}))
        sys.stdout.write(text)
        return C.EXIT_STOPPED
    C.write_json_strict(os.path.join(out_dir, C.RESULTS_NAME), C.json_safe(res))
    C.write_text(os.path.join(out_dir, C.SUMMARY_NAME), text)
    sys.stdout.write(text)
    sys.stdout.flush()
    return int(res["exit_code"])
