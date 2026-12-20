#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_summary.py -- G_SUMMARY.txt and g_results.json of ONE RUN of MEASUREMENT G (G-A, G-B, G-C, or the technical test
G-T), made from what the run left WHATEVER HAPPENED: the checkpoint of the measurement (g_checkpoint.json), the
ledger (g_ledger.json), and what the vendor step left (g_vendor_state.json, g_vendor_k<order>.json,
g_config_k<order>.json).  STANDARD LIBRARY ONLY: it reads files, adds counts and calls g_stats.py / f_stats.py; it
runs no network, no sampler, no matcher and nothing of NVIDIA.

    summarize(out_dir, ...)      writes both files into out_dir; returns the exit code of the RUN
    exit_code_of(checkpoint)     the exit code that the measurement's checkpoint stands for
    build_results(...)           the dict of g_results.json (used by the tests on made-up files)

WHAT IS REPORTED (PLAN_MEDIDA_G.md section 4), per order and basis and for the two bases together: everything F's
section 4 lists (shots made; the four counts; the two rates with exact 95 % intervals; n10, n01 and the exact
two-sided sign test; the ratio with its CONDITIONAL interval), for the pairs (a) to (e); the vendor's outcomes against
mine on every row (G.04); every start; times; seeds; the SHA-256 of every block; the hashes of the plan (first and
final text) and of the code; the versions of PyTorch, CUDA and the card compared with session 1.  ONLY CLOSED BLOCKS
COUNT.  The tests per basis are descriptive.

WHAT EACH OUTCOME IS CALLED is decided mechanically by g_stats.decide(), and the exit code of the run by
g_stats.run_verdict() (plan sections 4 and 5).  THE TECHNICAL TEST (plan section 5) reports only: that the chain ran;
the result of every stopping check; the rows per second of each of NVIDIA's five runs; its ledger.  No count of
logical errors by decoder.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import f_stats as FS  # noqa: E402
import g_core as G  # noqa: E402
import g_stats as GS  # noqa: E402
import g_vendor as GV  # noqa: E402  (standard library only at import)

STEPS_NAME = "steps.tsv"
MEASURE_STEP = "03_measure"
SCOPE_ORDER4 = ("at d = 9, below this model's receptive field of 13, where the vendor's model card claims no "
                "performance")
CONTEXT = ("Measurement G was decided and planned AFTER the results of measurement F were seen, and because of them, "
           "by the same author with the same programs; everything was fixed before any of its shots.  F is "
           "exploratory; G1 (orders 1 and 2) is a confirmation of its two sentences F.01, G2 (order 3) a prediction "
           "at a second distance, G3 (order 4) a pre-specified comparison for the Accurate model without a predicted "
           "direction.  Neither F nor G is a stage of the audit or part of the rules written in advance.  G adds no "
           "candidate to the searches: its passes, NVIDIA's module included, are counted in ledgers of its own, one "
           "per run, given side by side with the others and never added.  Gate: reports/48.")
NOT_SAID = (
    "anything about the Accurate model beyond order 4, other noise models, other distances than those measured for "
    "each model, or values of p other than those measured",
    "that the certified failing sets cause the excess",
    "any extrapolation or fitted law in p or d, or that the excess grows or persists with the distance",
    "that a number published by the vendor is contradicted (its tables stop at p = 0.003)",
    "that G meets, decides or redefines criterion (b) of rule 5; that G or F is a stage of the audit; that every "
    "forward pass of the Fast network was counted against the cap",
    "'the vendor's deployed arithmetic' beyond what was run (its code as shipped, its released 16-bit runner, one "
    "type of graphics card, the rows passed); 'the shots that decide' without saying who chose them; 'the vendor's "
    "pipeline made ... errors in N shots' as an equality",
    "NO SHOT BECOMES A CASE: the detection events kept for the shots re-evaluated exist only as the input of "
    "NVIDIA's code and for the deposit; no certificate is computed on any of them, none is turned into a fault set, "
    "no statistic of their syndromes is reported",
)
SAID_WITH_THE_RESULT = (
    "n01 is exact for each arithmetic over all N shots (every shot on which the matcher is wrong is re-evaluated); "
    "n10 is a lower bound (a shot on which only that arithmetic errs and the screen does not is seen only through "
    "the 1-in-10 sample): a rejection with n10 > n01 in (a) or (c) cannot be produced by the shots that were not "
    "re-evaluated; a rejection with n10 < n01 can, and rests on the sample through (b) and (d)",
    "NVIDIA's unmodified program was run only on the shots given to it; its count of errors on the N shots is a "
    "lower bound; whether it really compiled cannot be checked from outside",
    "the configuration with which NVIDIA's program ran is its shipped configuration of p = 0.003 with the 25 noise "
    "parameters set by the vendor's own single-strength rule at the measured p (it ships none below p = 0.003)",
    "the interval of the ratio is conditional on the number of discordant shots and on the number of shots on which "
    "both are wrong, per order, not adjusted for the four tests; the tests per basis are descriptive",
    "the margin of rule 1b used at d = 11 is that of d = 9, and for the Accurate model at d = 9 that measured at "
    "d = 13; a cut depends on the clock and on the number of passes waiting, never on which decoder erred",
    "one run of each of G-A, G-B and G-C: nothing is resumed, repeated or extended; no further sampled measurement "
    "is added to the paper after G",
)


def exit_code_of(ck_path):
    try:
        ck = G.read_json(ck_path)
    except (OSError, ValueError):
        return G.EXIT_STOPPED
    code = ck.get("exit_code")
    if ck.get("state") == "running" or code is None:
        return G.EXIT_STOPPED
    try:
        return int(code)
    except (TypeError, ValueError):
        return G.EXIT_STOPPED


def stop_kind_of_checkpoint(ck):
    """The cause of the stop that the measurement wrote; a reason that starts with DEFECT or ERROR gives that cause
    whatever kind is written next to it."""
    stop = ck.get("stop")
    if not isinstance(stop, dict) or not stop:
        return None
    by_reason = G.F.stop_kind_from_reason(stop.get("reason"))
    if by_reason in (G.STOP_DEFECT, G.STOP_ERROR):
        return by_reason
    return stop.get("kind") or by_reason


def eligible_orders(ck):
    """The orders that go to NVIDIA's code: complete or cut with at least one shot made, after a measurement that
    ended with 0 or 14, or with 10 by the cap of double-precision passes or of screened shots (as
    g_measure.vendor_orders; an order cut before its first block is not sent: plan section 7, reading 21)."""
    code = ck.get("exit_code")
    if ck.get("state") == "running" or code is None:
        return []
    kind = stop_kind_of_checkpoint(ck)
    if int(code) not in (G.EXIT_OK, G.EXIT_CUT) and not (int(code) == G.EXIT_STOPPED
                                                        and kind in (G.STOP_CAP_F64, G.STOP_CAP_SCREENED)):
        return []
    return [int(key) for key in ck.get("order_of_ps") or []
            if ck["ps"][key].get("status") in ("complete", "cut") and G.shots_made_of(ck["ps"][key]) > 0]


def refused_start(ck, ledger):
    """A start refused before any block (plan section 5: "a refused start ... is not a run and may be sent again"):
    the measurement stopped with the cause REFUSED, no block of the table was closed or screened, and the ledger is
    not that of a spent run.  Returns None, or the sentence to print."""
    if stop_kind_of_checkpoint(ck) != G.STOP_REFUSED or int(ck.get("exit_code") or 0) != G.EXIT_STOPPED:
        return None
    for ps in (ck.get("ps") or {}).values():
        if (ps.get("blocks") or ps.get("blocks_not_counted") or G.shots_made_of(ps) > 0
                or ps.get("status") not in ("not started", None)):
            return None
    if isinstance(ledger, dict) and ledger.get("spent"):
        return None
    reason = str((ck.get("stop") or {}).get("reason") or "")
    if "already made" in reason or "was already made" in reason:
        return ("A REFUSED START: this run was already made; its outcome is in the summary of the start that made it.  "
                "No outcome is decided here (plan section 5)")
    return ("A REFUSED START: not a run (plan section 5: a start that drew no shot of the table and handed no row to "
            "NVIDIA's code is not a run and may be sent again); no outcome is decided here")


# ----------------------------------------------------------------------------
# totals of the closed blocks
# ----------------------------------------------------------------------------

def _zero4():
    return dict((c, 0) for c in G.CATS)


def aggregate(blocks, technical=False):
    out = {"blocks": 0, "shots": 0, "counts": _zero4(), "counts_by_the_screen": _zero4(),
           "groups": GS.count_groups([]), "screen_in_margin_shots": 0, "in_margin_both_right": 0,
           "zero_syndrome_shots": 0, "reevaluated": {"discordant": 0, "both_wrong": 0, "sample": 0, "technical": 0},
           "changed": {}, "agreement_with_the_screen": {"delta_near_max": None, "delta_all_max": None,
                                                        "decisions_differing_inside_the_margin": 0,
                                                        "decisions_differing_outside_the_margin": 0, "shots": 0},
           "seconds_screened": 0.0, "seeds": []}
    if technical:
        out["in_margin_both_right"] = None
    for b in blocks:
        if b.get("status") != "complete":
            continue
        out["blocks"] += 1
        out["shots"] += int(b["shots"])
        if not technical:
            for c in G.CATS:
                out["counts"][c] += int(b["counts"][c])
                out["counts_by_the_screen"][c] += int(b["counts_by_the_screen"][c])
            out["groups"] = GS.add_counts(out["groups"], b.get("groups") or {})
            for key, v in (b.get("changed") or {}).items():
                out["changed"][key] = out["changed"].get(key, 0) + int(v)
        out["screen_in_margin_shots"] += int(b.get("screen_in_margin_shots") or 0)
        if not technical:          # the technical test records no count of shots on which both decoders are right
            out["in_margin_both_right"] += int(b.get("in_margin_both_right") or 0)
        out["zero_syndrome_shots"] += int(b.get("zero_syndrome_shots") or 0)
        for key in out["reevaluated"]:
            out["reevaluated"][key] += int((b.get("reevaluated") or {}).get(key, 0))
        ag = b.get("agreement_with_the_screen")
        if ag:
            tot = out["agreement_with_the_screen"]
            for key in ("delta_near_max", "delta_all_max"):
                vals = [v for v in (tot[key], ag.get(key)) if isinstance(v, (int, float))]
                tot[key] = max(vals) if vals else None
            for key in ("decisions_differing_inside_the_margin", "decisions_differing_outside_the_margin", "shots"):
                tot[key] += int(ag.get(key, 0) or 0)
        out["seconds_screened"] += float((b.get("seconds") or {}).get("screened", 0.0) or 0.0)
        out["seeds"].append(int(b["seed"]))
    if not technical:
        if sum(out["counts"].values()) != out["shots"] or sum(out["counts_by_the_screen"].values()) != out["shots"]:
            raise AssertionError("the four counts do not add up to the shots: %r, %r, %d shots"
                                 % (out["counts"], out["counts_by_the_screen"], out["shots"]))
        g, c = out["groups"], out["counts"]
        if (g["n10"], g["n01"], g["n11"]) != (c["pipeline_wrong_only"], c["matcher_wrong_only"], c["both_wrong"]):
            raise AssertionError("the four counts %r and the counts of the pairs %r do not agree" % (c, g))
    out["first_and_last_seed"] = [min(out["seeds"]), max(out["seeds"])] if out["seeds"] else None
    del out["seeds"]
    return out


def f_side_by_side(p):
    """G.06: F's result at the same p, for the description side by side (never pooled)."""
    f = GS.F_COUNTS.get(p)
    if not f:
        return None
    r = FS.ratio_with_interval(f["n10"], f["n01"], f["n11"], G.CONF)
    return {"shots": f["shots"], "n10": f["n10"], "n01": f["n01"], "n11": f["n11"], "ratio": r["value"],
            "interval": r["interval"], "what": "measurement F (exploratory) at the same p; no pooled estimate"}


def stopping_checks(vendor):
    """The result of every stopping check of one order, from what the comparison left: [(check, result)], result
    'passed', 'FAILED (...)' or 'not made'."""
    out = []
    if not isinstance(vendor, dict):
        return [("every check on NVIDIA's rows", "not made (the comparison left no result)")]

    def put(name, value):
        if value is None:
            out.append((name, "not made"))
        elif value is True or value == 0:
            out.append((name, "passed"))
        else:
            out.append((name, "FAILED (%s)" % ("rows or decisions: %s" % (value,) if value is not False else "differs",)))

    for b in G.BASES:
        B = (vendor.get("bases") or {}).get(b) or {}
        R = (vendor.get("runs") or {}).get(b) or {}
        put("basis %s, rule 1a: NVIDIA's circuit is mine" % (b,), B.get("circuit_is_mine"))
        put("basis %s, rule 1a: its network input is mine on every row" % (b,), B.get("rows_whose_network_input_differs"))
        put("basis %s, rule 1a: PyMatching alone (driver) is mine on every row" % (b,),
            B.get("rows_whose_pymatching_alone_differs"))
        for name in G.VARIANTS:
            put("basis %s, rule 1a: %s, its network input is, on every row, the one compared with mine" % (b, name),
                (R.get(name) or {}).get("network_input_identical_to_the_saved_one"))
        f = R.get("fp64") or {}
        put("basis %s, rule 1a: double precision, every decision" % (b,), f.get("decisions_differing_from_my_double_precision"))
        put("basis %s, rule 1a: double precision, the residual" % (b,), f.get("rows_whose_residual_differs"))
        put("basis %s, rule 1a: double precision, the prediction" % (b,), f.get("rows_whose_prediction_differs"))
        put("basis %s, rule 1a: double precision, the logits to one millionth" % (b,),
            f.get("rows_whose_logits_differ_by_more_than_one_millionth"))
        for name in ("asshipped", "asshipped_nocompile"):
            r = R.get(name) or {}
            put("basis %s, rule 1b: %s, no decision differs outside the margin" % (b, name),
                r.get("of_which_outside_the_margin"))
        for name in G.VARIANTS:
            put("basis %s, rule 2: %s, no correction on the zero-syndrome row" % (b, name),
                (R.get(name) or {}).get("decisions_equal_to_1_on_the_zero_syndrome_rows"))
        for tag in G.RUNNERS:
            r = R.get("runner_" + tag) or {}
            put("basis %s, rule 1a: PyMatching alone of the unmodified program (%s) is mine" % (b, tag),
                r.get("rows_whose_pymatching_alone_differs"))
            put("basis %s, rule 2: the unmodified program (%s) leaves the zero-syndrome row alone" % (b, tag),
                r.get("zero_syndrome_rows_with_a_correction"))
        put("basis %s, rule 1b: the vendor's outcome is mine on every shot with no decision inside the margin" % (b,),
            (R.get(G.VENDOR_RUN) or {}).get("shots_without_a_decision_inside_the_margin_whose_outcome_differs"))
    return out


# ----------------------------------------------------------------------------
# the results
# ----------------------------------------------------------------------------

def _read(path):
    try:
        return G.read_json(path)
    except (OSError, ValueError):
        return None


def build_results(ck, ledger=None, vendor_state=None, vendor_results=None, config_records=None, meta=None,
                  screen_record=False):
    """The dict of g_results.json.  vendor_results: {order: the content of g_vendor_k<order>.json or None};
    vendor_state: the content of g_vendor_state.json; config_records: {order: g_config_k<order>.json or None}."""
    meta = dict(meta or {})
    cfg = ck.get("config") or {}
    run = ck.get("run")
    technical = bool(ck.get("technical_test"))
    alpha, conf = float(cfg.get("alpha", G.ALPHA)), float(cfg.get("conf", G.CONF))
    vendor_state = vendor_state or {"orders": {}, "phase_ended": False}
    vendor_results = dict((int(k), v) for k, v in (vendor_results or {}).items())
    config_records = dict((int(k), v) for k, v in (config_records or {}).items())
    elig = eligible_orders(ck)
    vstatus, vfailed = {}, {}
    # the exit codes of the steps as steps.tsv recorded them: if the note of my own program's exit code could not be
    # written (a full disk), the step's own row still says it (reports/54, m-b); the time limit is then not known,
    # so a 124 or 137 found only here counts as an error of the program (the reading that gives a sentence less often)
    step_rc = {}
    for row in meta.get("steps") or []:
        if len(row) >= 2:
            step_rc[str(row[0]).strip()] = str(row[1]).strip()
    for k in elig:
        res = vendor_results.get(k)
        rec = dict((vendor_state.get("orders") or {}).get(str(k)) or {})
        for key, step, ok in (("file_rc", "04a_file_k%d" % (k,), ("0",)), ("reserve_rc", "04b_reserve_k%d" % (k,), ("0", "3")),
                              ("compare_rc", "04d_compare_k%d" % (k,), ("0",))):
            v = step_rc.get(step)
            if v is not None and key not in rec and v not in ok:
                rec[key] = v
        # THE ONE RULE (g_vendor.status_of_one): the same function that the run script's own reading uses
        vstatus[k] = GV.status_of_one(rec, res if isinstance(res, dict) else None, vendor_state)
        vfailed[k] = bool(isinstance(res, dict) and (res.get("check_failed") or res.get("hard")))
    verdict = GS.run_verdict(ck.get("exit_code"), ck.get("state"), stop_kind_of_checkpoint(ck), elig, vstatus,
                             bool(vendor_state.get("phase_ended")), meta.get("exit_code_of_the_measurements_process"),
                             bool(screen_record), vendor_check_failed=vfailed)
    code, kind = verdict["exit_code"], verdict["stop_kind"]
    refused = refused_start(ck, ledger) if not elig else None
    versions = dict(ck.get("versions") or {})
    cards = [((p.get("screen") or {}).get("gpu_name")) for p in ck.get("parts") or []]
    cuda = [(((p.get("screen") or {}).get("settings") or {}).get("cuda_runtime")) for p in ck.get("parts") or []]
    versions["compared_with_session_1"] = {
        "session_1": {"torch": G.SESSION1_TORCH, "card": G.SESSION1_CARD},
        "this_run": {"torch": versions.get("torch"), "cards": cards, "cuda": cuda},
        "torch_differs": (versions.get("torch") != G.SESSION1_TORCH) if versions.get("torch") else None,
        "card_differs": (not all(c and G.SESSION1_CARD in str(c) for c in cards)) if cards else None,
        "note": "a difference is said in the paper (plan section 4)"}
    out = {
        "what": "results of run %s of measurement G (PLAN_MEDIDA_G.md)%s"
                % (G.run_label(run), ": THE TECHNICAL TEST of plan section 5; no count by decoder is reported"
                   if technical else ""),
        "run": run, "technical_test": technical, "context": CONTEXT,
        "exit_code": code, "exit_meaning": G.EXIT_MEANING.get(code, "unknown"), "stop_kind": kind,
        "reason_of_the_exit_code": verdict.get("reason"), "verdict": verdict,
        "refused_start": refused, "a_run": refused is None,
        "exit_code_of_the_measurement": ck.get("exit_code"), "state_of_the_checkpoint": ck.get("state"),
        "stop_of_the_measurement": ck.get("stop"),
        "plan": {"file": G.PLAN_NAME, "sha256_pinned": G.PLAN_G_SHA256, "sha256_found": ck.get("plan_sha256_found"),
                 "sha256_of_the_first_text": G.PLAN_G_FIRST_TEXT_SHA256},
        "hashes": {"code": ck.get("code")}, "networks": ck.get("networks"), "versions": versions,
        "parts": ck.get("parts"), "config": cfg, "run_options": ck.get("run_options"),
        "numbers_as_planned": ck.get("numbers_as_planned"), "differences_from_plan": ck.get("differences_from_plan"),
        "level_of_the_test": alpha, "confidence_of_the_intervals": conf, "session": meta,
        "started_utc": ck.get("started_utc"), "updated_utc": ck.get("updated_utc"),
        "timing_seconds": ck.get("timing"), "clocks": ck.get("clocks"), "throughput": ck.get("throughput"),
        "orders": {}, "order_list": [], "ledger": ledger, "vendor_state": vendor_state,
        "starts": (ledger or {}).get("starts") if isinstance(ledger, dict) else None,
        "flags": list(ck.get("flags") or []), "not_said": list(NOT_SAID),
        "said_with_the_result": list(SAID_WITH_THE_RESULT),
        "changed_shots": [] if technical else (ck.get("changed_shots") or []),
        "changed_shots_not_listed": ck.get("changed_shots_not_listed", 0),
    }
    power = GS.plan_power_table(alpha)
    for key in ck.get("order_of_ps") or sorted(ck.get("ps") or {}):
        ps = ck["ps"][key]
        k = int(ps["order"])
        p = float(ps["p"])
        blocks = ps.get("blocks") or []
        per = {"order": k, "role": ps.get("role"), "role_kind": G.role_kind(k), "model": ps.get("model"),
               "d": ps.get("d"), "p": p, "margin": ps.get("margin"), "status": ps.get("status"),
               "cut_by": ps.get("cut_by"), "cut_detail": ps.get("cut_detail"),
               "shots_planned": 2 * int(ps["max_shots_per_basis"]), "limit_min": ps.get("limit_min"),
               "seconds": ps.get("seconds"), "started_utc": ps.get("started_utc"), "ended_utc": ps.get("ended_utc"),
               "circuit_sha256": ps.get("circuit_sha256"), "matcher": ps.get("matcher"),
               "sample_rule": ps.get("sample_rule"), "blocks": blocks,
               "blocks_not_counted": ps.get("blocks_not_counted") or [],
               "added_configuration": config_records.get(k),
               "goes_to_nvidias_code": k in elig, "vendor_status": vstatus.get(k, GS.V_NONE)}
        vend = vendor_results.get(k)
        per["vendor"] = vend
        per["stopping_checks"] = stopping_checks(vend) if (k in elig or vend is not None) else []
        both = aggregate(blocks, technical)
        per["both"] = both
        per["shots_made"] = both["shots"]
        per["shots_per_second"] = (both["shots"] / both["seconds_screened"]) if both["seconds_screened"] > 0 else None
        for basis in cfg.get("bases") or G.BASES:
            per[basis] = aggregate([b for b in blocks if b.get("basis") == basis], technical)
        if technical:
            out["orders"][str(k)] = per
            out["order_list"].append(str(k))
            continue
        for which in list(cfg.get("bases") or G.BASES) + ["both"]:
            agg = per[which]
            agg["statistics"] = GS.table_statistics(agg["counts"], conf, alpha)
            agg["statistics_by_the_screen_alone"] = GS.table_statistics(agg["counts_by_the_screen"], conf, alpha)
            if which != "both":
                agg["the_tests_of_one_basis_are"] = FS.DESCRIPTIVE
        has = bool(verdict["has_vendor"].get(k))
        failed = bool(verdict["check_failed"].get(k))
        g = both["groups"]
        n_in, s = int(both["in_margin_both_right"]), int(g["s"])
        cv = None
        others = {}
        if has and isinstance(vend, dict) and isinstance(vend.get("counts"), dict):
            cboth = vend["counts"].get("both") or {}
            cv = cboth.get(G.VENDOR_RUN)
            for rn in G.AS_SHIPPED_RUNS:
                if rn != G.VENDOR_RUN and rn in cboth:
                    try:
                        others[rn] = {"c": GS.one_pair("c", cboth[rn]["n10"], cboth[rn]["n01"], alpha),
                                      "d": GS.one_pair("d", cboth[rn]["n10"] + GS.r_of_c(cboth[rn]["c"], n_in, s),
                                                       cboth[rn]["n01"], alpha),
                                      "what": "pairs (c) and (d) with %s in place of the vendor's outcome: a "
                                              "description, not a pair of the test" % (rn,)}
                    except ValueError as exc:
                        others[rn] = {"error": str(exc)}
        if cv is None:
            # "has the vendor's outcomes" needs the vendor's counts: without them pairs (c) and (d) do not exist
            has = False
        try:
            pairs = GS.five_pairs(g, cv, (both["counts_by_the_screen"]["pipeline_wrong_only"],
                                          both["counts_by_the_screen"]["matcher_wrong_only"]), n_in, s, alpha)
        except ValueError as exc:
            pairs = None
            per["pairs_error"] = str(exc)
        per["pairs"] = pairs
        per["pairs_c_and_d_with_the_three_other_as_shipped_runs"] = others
        per["n_in"], per["s"] = n_in, s
        per["shots_given_to_nvidias_code"] = int(g["d10"]) + int(g["y"]) + int(g["s"])
        # the five pairs per basis (plan section 4: reported per order and basis; DESCRIPTIVE, they decide nothing)
        per["pairs_per_basis"] = {}
        for basis in cfg.get("bases") or G.BASES:
            ab = per[basis]
            cvb = None
            if has and isinstance(vend, dict):
                cvb = (((vend.get("counts") or {}).get("per_basis") or {}).get(basis) or {}).get(G.VENDOR_RUN)
            try:
                per["pairs_per_basis"][basis] = GS.five_pairs(
                    ab["groups"], cvb, (ab["counts_by_the_screen"]["pipeline_wrong_only"],
                                        ab["counts_by_the_screen"]["matcher_wrong_only"]),
                    int(ab["in_margin_both_right"]), int(ab["groups"]["s"]), alpha)
                per["pairs_per_basis"][basis]["what"] = FS.DESCRIPTIVE
            except ValueError as exc:
                per["pairs_per_basis"][basis] = {"error": str(exc)}
        if refused:
            per["decision"] = {"order": k, "role_kind": G.role_kind(k), "outcome": None, "word": "not a run",
                               "why": refused, "rule": None, "pairs_used": [], "pairs_not_rejecting": [],
                               "words": [], "cut_said": None, "opposite": False, "in_our_implementation_only": False,
                               "counts_of_our_implementation_given": False, "supports_a_sentence": False,
                               "g07_counts_as_g02_for_f": False, "predicted": None}
        else:
            per["decision"] = GS.decide(k, per["status"], code, kind, has, failed, pairs, cut_by=per["cut_by"],
                                        shots_made=both["shots"], shots_planned=per["shots_planned"],
                                        checks_known=(k not in elig) or vstatus.get(k) != GS.V_NONE)
        per["power_stated_by_the_plan"] = GS.power_of_order(k, power)
        per["f_at_the_same_p"] = f_side_by_side(p) if k in (1, 2) else None
        per["texts"] = order_texts(per)
        out["orders"][str(k)] = per
        out["order_list"].append(str(k))
    if technical:
        orders = [out["orders"][key] for key in out["order_list"]]
        ran = bool(orders) and all(o["status"] == "complete" and o["vendor_status"] == GS.V_OK for o in orders)
        failed_checks = [k for k, v in verdict["check_failed"].items() if v]
        out["technical_test_result"] = {
            "the_chain_ran": ran, "a_check_of_rule_1_or_2_failed": bool(failed_checks or code in (G.EXIT_RULE1,)),
            "orders_with_a_failed_check": failed_checks,
            "what_it_means": ("the chain ran and every stopping check passed" if ran and not failed_checks else
                              ("A CHECK OF RULE 1 OR 2 FAILED IN THE TECHNICAL TEST: G does not run; the difference "
                               "is reported as rule 1 requires and a new text of the plan is read before anything "
                               "runs" if (failed_checks or code == G.EXIT_RULE1) else
                               "THE CHAIN DID NOT RUN TO ITS END: the author is told (plan section 5)"))}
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


def _five(pairs, ids=GS.PAIR_IDS):
    return "; ".join(GS.pair_text(pairs["pairs"][i]) for i in ids)


def order_texts(per):
    """The sentences of one order, as the plan fixes what is reported with each outcome (section 4)."""
    dec, both, k, p = per["decision"], per["both"], per["order"], per["p"]
    st = both["statistics"]
    g = both["groups"]
    n = both["shots"]
    e_p, e_m = int(g["n10"]) + int(g["n11"]), int(g["y"])
    model = G.MODELS[per["model"]]["label"]
    where = "at p = %g, d = %d" % (p, int(per["d"]))
    scope = ("; %s" % (SCOPE_ORDER4,)) if k == 4 else ""
    ours = ("the %s pipeline, in our implementation, made %d logical errors and PyMatching alone %d on the same %d "
            "shots; ratio %s" % (model, e_p, e_m, n, FS.fmt_ratio(st)))
    r_shots = per["shots_given_to_nvidias_code"]
    out = {"headline": None, "ours": ours, "vendor_sentence": None, "g04": None, "in_place_of_g01": None,
           "extra": []}
    vend = per.get("vendor") if isinstance(per.get("vendor"), dict) else None
    pairs = per.get("pairs")
    cut = (" [CUT: %s]" % (dec["cut_said"],)) if dec.get("cut_said") else ""
    if vend and vend.get("vendor_outcome_against_mine"):
        v = vend["vendor_outcome_against_mine"]
        inside = vend.get("decisions_differing_inside_the_margin_by_run") or {}
        out["g04"] = ("G.04, order %d: on %d of the %d shots (their first rows) that were handed to it in its own "
                      "offline file format, NVIDIA's unmodified program, started through its launcher, returned the "
                      "same logical outcome as our implementation; on %d it did not (listed in g_vendor_k%d.json; "
                      "copies of a shot are listed apart); decisions of NVIDIA's module that differ from ours, all "
                      "inside the margin: %s.  Not 'validated'"
                      % (k, v.get("same", 0), v.get("rows_of_shots", 0), v.get("different", 0), k,
                         ", ".join("%s %d" % kv for kv in sorted(inside.items())) or "none"))
    if pairs and pairs["pairs"]["c"]["available"]:
        c = pairs["pairs"]["c"]
        out["vendor_sentence"] = (
            "on the %d of these shots that were given to it (all those on which our implementation's pipeline and "
            "the matcher differed, all those on which the matcher was wrong, and one in ten of the others with a "
            "decision inside the margin), NVIDIA's unmodified program was wrong on %d shots on which PyMatching "
            "alone was right and right on %d of the %d shots on which PyMatching alone was wrong; it was not run on "
            "the other %d shots, so that its count of errors on the %d shots is a lower bound"
            % (r_shots, c["n10"], c["n01"], e_m, n - r_shots, n))
    why_not_nvidia = None
    if per.get("goes_to_nvidias_code") and per.get("vendor_status") != GS.V_OK:
        reasons = (vend or {}).get("incomplete") or (vend or {}).get("errors") or (vend or {}).get("defect") or []
        why_not_nvidia = ("why the order has no vendor's outcomes (%s): %s"
                          % (per.get("vendor_status"), str(reasons[0])[:600] if reasons else
                             "the vendor step left no result for it (g_vendor_state.json says what it saw)"))
    if dec["outcome"] is None:
        out["headline"] = "order %d: NO OUTCOME: %s" % (k, dec["why"])
    elif dec["outcome"] == "G.01":
        out["headline"] = ("G.01, order %d: CONFIRMED%s: %s, %s; sign test of the five pairs: %s"
                           % (k, cut, where, ours, _five(pairs)))
    elif dec["outcome"] == "G.02":
        pw = per.get("power_stated_by_the_plan") or {}
        key = "order%d_F_ratio" % (k,)
        out["headline"] = ("G.02, order %d: NOT CONFIRMED%s%s: %s, %s; sign test of the five pairs: %s; pairs that "
                           "did not reject with n10 > n01: %s; the power that the plan gave the test under F's ratio: "
                           "%s (recomputed exactly: %s).  The paper may not explain a failed confirmation by sample "
                           "size"
                           % (k, cut, " -- THE CONFIRMATORY MEASUREMENT FOUND THE OPPOSITE" if dec["opposite"] else "",
                              where, ours, _five(pairs), ", ".join(str(x) for x in dec["pairs_not_rejecting"]) or "none",
                              (pw.get(key) or {}).get("plan_says"), _g((pw.get(key) or {}).get("power"))))
        out["in_place_of_g01"] = ("a pre-specified measurement made to confirm an exploratory observation of an "
                                  "excess at p = %g did not confirm it" % (p,))
    elif dec["outcome"] == "G.03":
        pw = per.get("power_stated_by_the_plan") or {}
        out["headline"] = ("G.03, order %d: %s%s%s%s: %s, %s%s; sign test: %s%s"
                           % (k, dec["word"].upper(), cut,
                              " (the outcome predicted)" if dec["word"] == dec.get("predicted") else "",
                              " -- IN OUR IMPLEMENTATION ONLY" if dec["in_our_implementation_only"] else "",
                              where, ours, scope, _five(pairs, dec["pairs_used"]),
                              "" if not dec["pairs_not_rejecting"] else "; pairs that did not reject%s: %s"
                              % (" with n10 > n01" if k == 3 else " in the direction of the others",
                                 ", ".join(str(x) for x in dec["pairs_not_rejecting"]))))
        if dec["in_our_implementation_only"] and why_not_nvidia:
            out["extra"].append(why_not_nvidia)
        out["extra"].append("the power stated in plan section 2, with the guess it rests on: %s"
                            % ("; ".join("%s: the plan says %s, recomputed %s" % (key2, v["plan_says"], _g(v["power"]))
                                         for key2, v in sorted(pw.items())),))
        if dec["word"] == "more" and not dec["in_our_implementation_only"] and out["vendor_sentence"]:
            out["extra"].append("with 'more' the vendor's sentence of G.01 is given (below)")
    else:
        out["headline"] = "G.07, order %d: NO RESULT: %s" % (k, dec["why"])
        if G.role_kind(k) == "confirmation":
            out["in_place_of_g01"] = ("a pre-specified measurement made to confirm an exploratory observation of an "
                                      "excess at p = %g gave no result" % (p,))
        if why_not_nvidia:
            out["extra"].append(why_not_nvidia)
        if dec["counts_of_our_implementation_given"] and pairs:
            out["extra"].append("counts of our implementation (%s): %s; %s"
                                % (GS.WORDS_NOT_A_CONFIRMATION, ours, _five(pairs, GS.OUR_PAIRS)))
    for w in dec["words"]:
        out["extra"].append(w)
    return out


def _table(per, bases):
    cols = ["both"] + list(bases)
    names = {"both": "two bases together"}
    lines = ["  %-44s %s" % ("", "  ".join("%22s" % (names.get(c, "basis " + c),) for c in cols))]

    def row(label, fn):
        lines.append("  %-44s %s" % (label, "  ".join("%22s" % (fn(per[c]),) for c in cols)))

    row("shots made", lambda a: "%d" % (a["shots"],))
    row("both right", lambda a: "%d" % (a["counts"]["both_right"],))
    row("pipeline wrong only (n10_64)", lambda a: "%d" % (a["counts"]["pipeline_wrong_only"],))
    row("matcher wrong only (n01_64)", lambda a: "%d" % (a["counts"]["matcher_wrong_only"],))
    row("both wrong", lambda a: "%d" % (a["counts"]["both_wrong"],))
    row("logical errors, pipeline (our impl.)", lambda a: "%d" % (a["statistics"]["pipeline"]["errors"],))
    row("  rate", lambda a: _g(a["statistics"]["pipeline"]["rate"]))
    row("  exact 95 % interval", lambda a: _interval(a["statistics"]["pipeline"]["interval"]))
    row("logical errors, PyMatching alone", lambda a: "%d" % (a["statistics"]["matcher"]["errors"],))
    row("  rate", lambda a: _g(a["statistics"]["matcher"]["rate"]))
    row("  exact 95 % interval", lambda a: _interval(a["statistics"]["matcher"]["interval"]))
    row("sign test n10 against n01, p-value", lambda a: _g(a["statistics"]["sign_test"]["p_value"]))
    row("ratio of the two rates", lambda a: _g(a["statistics"]["ratio"]["value"]))
    row("  its 95 % CONDITIONAL interval", lambda a: _interval(a["statistics"]["ratio"]["interval"]))
    row("by the screen alone: n10 / n01", lambda a: "%d / %d" % (a["counts_by_the_screen"]["pipeline_wrong_only"],
                                                               a["counts_by_the_screen"]["matcher_wrong_only"]))
    row("shots of D / of W / of S re-evaluated", lambda a: "%d / %d / %d" % (a["reevaluated"]["discordant"],
                                                                          a["reevaluated"]["both_wrong"],
                                                                          a["reevaluated"]["sample"]))
    row("N_in (both right, decision in margin)", lambda a: "%d" % (a["in_margin_both_right"],))
    row("c_64 (shots of S with P64 wrong)", lambda a: "%d" % (a["groups"]["c"],))
    lines.append("  (the columns per basis, their sign tests included, are %s; the ratio's interval is %s)"
                 % (FS.DESCRIPTIVE, FS.CONDITIONAL))
    return lines


def _header(res, L):
    add = L.append
    meta = res.get("session") or {}
    add("status            : %s" % (meta.get("status") or "-",))
    add("reason            : %s" % (meta.get("reason") or "-",))
    add("exit code (run)   : %s (%s)" % (res["exit_code"], res["exit_meaning"]))
    if res["exit_code"] not in (G.EXIT_OK, G.EXIT_CUT):
        add("cause of the stop : %s%s" % (res.get("stop_kind") or G.STOP_UNKNOWN,
                                         "" if not res.get("reason_of_the_exit_code")
                                         else " -- %s" % (res["reason_of_the_exit_code"],)))
    stop = res.get("stop_of_the_measurement")
    if stop:
        add("the measurement   : exit %s: %s" % (res.get("exit_code_of_the_measurement"),
                                                 str(stop.get("reason"))[:3000]))
    plan = res["plan"]
    found = plan["sha256_found"] or meta.get("plan_sha")
    add("plan              : %s; SHA-256 of the final text found %s; pinned in src/g_core.py %s; equal: %s"
        % (plan["file"], found or "-", plan["sha256_pinned"],
           "yes" if found == plan["sha256_pinned"] else "NO OR NOT CHECKED"))
    add("                    SHA-256 of its first text: %s" % (plan["sha256_of_the_first_text"],))
    add("rules file        : SHA-256 %s" % (meta.get("rules_sha") or "-",))
    code = (res["hashes"].get("code") or {})
    add("code              : hash of src/ and vm/ %s" % (meta.get("code_hash") or code.get("hash_of_src_and_vm") or "-",))
    v = res.get("versions") or {}
    cmp1 = v.get("compared_with_session_1") or {}
    add("versions          : Python %s; numpy %s; stim %s; pymatching %s; torch %s"
        % (str(v.get("python", "-")).split()[0] if v.get("python") else "-", v.get("numpy", "-"), v.get("stim", "-"),
           v.get("pymatching", "-"), v.get("torch", "-")))
    add("against session 1 : PyTorch %s then, %s now (%s); card %s then, %s now (%s); CUDA now %s"
        % (G.SESSION1_TORCH, v.get("torch", "-"),
           {True: "DIFFERENT: to be said in the paper", False: "the same"}.get(cmp1.get("torch_differs"), "not known"),
           G.SESSION1_CARD, ", ".join(str(c) for c in (cmp1.get("this_run") or {}).get("cards") or []) or "-",
           {True: "DIFFERENT: to be said in the paper", False: "the same"}.get(cmp1.get("card_differs"), "not known"),
           ", ".join(str(c) for c in (cmp1.get("this_run") or {}).get("cuda") or []) or "-"))
    add("graphics card     : %s" % (meta.get("gpu") or "-",))
    add("numbers as planned: %s" % ("yes" if res.get("numbers_as_planned") else
                                    "NO -- %s" % (", ".join(res.get("differences_from_plan") or []) or "unknown",)))
    add("minutes           : %s" % (meta.get("minutes") or "-",))
    add("")
    add(CONTEXT)
    add("")
    for part in res.get("parts") or []:
        r2, pc = part.get("rule2"), part.get("port_check")
        add("PART %s, d = %s (orders %s; weights %s; margin of rule 1b %s)"
            % (part.get("model"), part.get("d"), ", ".join(str(x) for x in part.get("orders") or []),
               part.get("weights_sha256"), _g(part.get("margin"), 17)))
        add("  stop rule 2 (my copy and the screen, before the shots): %s"
            % ("not reached" if not r2 else ("A CORRECTION ON THE ZERO SYNDROME: everything stops" if r2.get("fires")
                                             else "no decision equals 1 (%d cases)" % (len(r2.get("cases") or []),))))
        if pc:
            add("  port check: %s; %s inputs; largest difference over all decisions %s (limit %s), near the threshold "
                "%s (limit %s); decisions differing outside the margin %s, inside %s"
                % ("passed" if pc.get("passed") else "FAILED: THE SCREEN DISAGREES WITH MY COPY", pc.get("inputs"),
                   _g(pc.get("largest_difference_over_all_decisions")), _g((pc.get("limits") or {}).get("delta_all")),
                   _g(pc.get("largest_difference_near_the_threshold")), _g((pc.get("limits") or {}).get("delta_near")),
                   pc.get("decisions_differing_outside_the_margin"), pc.get("decisions_differing_inside_the_margin")))
        else:
            add("  port check: not reached")
    add("")
    add("NVIDIA'S SET-UP (plan section 2: ONE configuration file added per order; no file of NVIDIA's code changed)")
    for key in res["order_list"]:
        rec = res["orders"][key].get("added_configuration")
        if not rec:
            add("  order %s: no record of an added configuration" % (key,))
            continue
        add("  order %s: %s, SHA-256 %s; commit %s; checks passed: %s"
            % (key, rec.get("file"), rec.get("sha256"), rec.get("nvidia_commit"),
               "; ".join(sorted(name for name, ok in (rec.get("checks") or {}).items() if ok)) or "NONE"))


def _ledger_lines(res, L):
    add = L.append
    add("")
    add("THE LEDGER OF THIS RUN (g_ledger.json; given side by side with those of rule 3, of F and of the other runs "
        "of G, never added)")
    led = res.get("ledger")
    if not isinstance(led, dict):
        add("  the ledger file could not be read: %s" % (led,))
        return
    tot, caps = led.get("totals") or {}, led.get("caps") or {}
    add("  screened shots: %s of the cap %s; screen passes apart (stop rule 2 and the port checks): %s; "
        "double-precision passes: %s of the cap %s (of which the shots of E: %s)"
        % (tot.get("screened_shots"), caps.get("screened_shots"), tot.get("screen_passes_apart_not_in_the_cap"),
           tot.get("double_precision_passes"), caps.get("double_precision_passes"),
           tot.get("double_precision_passes_of_the_measurement")))
    add("  passes of NVIDIA's module: %s of the cap %s (reserved before the dumps, 5 per row and basis and the "
        "warm-up rows: %s; counted AFTER they were made, rows that the driver repeated by itself: %s)"
        % (tot.get("passes_of_nvidias_module"), caps.get("passes_of_nvidias_module"),
           tot.get("passes_of_nvidias_module_reserved_before_the_dumps"),
           tot.get("passes_of_nvidias_module_counted_after_they_were_made")))
    for item in led.get("nvidia_counted_after") or []:
        add("  A ROW REPEATED BY NVIDIA'S DRIVER, counted after it was made (it stops nothing and takes no sentence "
            "away): order %s, %s passes%s" % (item.get("order"), item.get("passes"),
                                              "; BEYOND THE CAP" if item.get("beyond_the_cap") else ""))
    add("  spent (a later start of this run refuses): %s%s"
        % ("yes" if led.get("spent") else "no", "" if not led.get("spent_why") else " -- " + "; ".join(led["spent_why"])))
    add("")
    add("EVERY START KNOWN TO THIS LEDGER (the result's report lists every start of the notebook)")
    for s in led.get("starts") or []:
        add("  %s%s" % ("; ".join("%s: %s" % kv for kv in sorted(s.items()) if kv[0] != "this_start"),
                        "   <- THIS START" if s.get("this_start") else ""))


def _tail(res, L):
    add = L.append
    if not res.get("technical_test"):
        add("")
        add("SAID WITH THE RESULT (plan sections 2 and 4)")
        for text in res.get("said_with_the_result") or []:
            add("  - " + text)
        add("")
        add("NOT SAID, WHATEVER THE OUTCOME (plan section 4)")
        for text in res["not_said"]:
            add("  - " + text)
    meta = res.get("session") or {}
    flags = list(res.get("flags") or []) + list(meta.get("flags") or [])
    add("")
    add("FLAGS")
    for text in flags or ["none"]:
        add("  - " + str(text))
    if meta.get("steps"):
        add("")
        add("STEPS (name, exit code, seconds)")
        for row in meta["steps"]:
            add("  " + "  ".join(str(x) for x in row))


def technical_text(res):
    """The report of the technical test G-T (plan section 5): that the chain ran; the result of every stopping
    check; the rows per second of each of NVIDIA's five runs; its ledger.  NO COUNT BY DECODER."""
    L = ["MEASUREMENT G (PLAN_MEDIDA_G.md) -- THE TECHNICAL TEST G-T (plan section 5)"]
    add = L.append
    _header(res, L)
    tt = res.get("technical_test_result") or {}
    add("")
    add("RESULT OF THE TECHNICAL TEST: %s" % (tt.get("what_it_means"),))
    add("  (it shows only that the chain runs and that the checks pass; the decoders' outcomes on its shots are not "
        "reported and are not part of G: NO COUNT OF LOGICAL ERRORS BY DECODER is given here)")
    for key in res["order_list"]:
        per = res["orders"][key]
        add("")
        add("order %s (%s, d = %s, p = %s): measurement %s; %d shots through the chain (%d double-precision passes); "
            "NVIDIA's rows: %s"
            % (key, per["model"], per["d"], _g(per["p"]), per["status"], per["shots_made"],
               sum(per["both"]["reevaluated"].values()),
               {GS.V_OK: "the five runs returned every row and every check was made",
                GS.V_INCOMPLETE: "NVIDIA'S CODE DID NOT COMPLETE", GS.V_HARD: "A CHECK THAT STOPS FAILED",
                GS.V_DEFECT: "DEFECT", GS.V_ERROR: "AN UNEXPECTED ERROR", GS.V_CAP: "THE CAP LEFT NO ROOM",
                GS.V_NONE: "nothing was left"}.get(per["vendor_status"], per["vendor_status"])))
        vend = per.get("vendor") if isinstance(per.get("vendor"), dict) else {}
        for text in (vend.get("hard") or []):
            add("  HARD: " + text)
        for text in (vend.get("incomplete") or [])[:20]:
            add("  incomplete: " + text)
        for text in (vend.get("defect") or []) + (vend.get("errors") or []):
            add("  DEFECT OR ERROR: " + str(text)[:1500])
        add("  the result of every stopping check:")
        for name, result in per.get("stopping_checks") or []:
            add("    %-92s %s" % (name, result))
        add("  rows per second of each of NVIDIA's five runs (%s rows per basis):" % (vend.get("n_rows", "-"),))
        for name, v in sorted((vend.get("rows_per_second") or {}).items()):
            add("    %-70s %s" % (name, _g(v, 5)))
    _ledger_lines(res, L)
    _tail(res, L)
    return "\n".join(L) + "\n"


def summary_text(res):
    if res.get("technical_test"):
        return technical_text(res)
    L = ["MEASUREMENT G (PLAN_MEDIDA_G.md) -- SUMMARY OF RUN %s" % (G.run_label(res.get("run")),)]
    add = L.append
    _header(res, L)
    add("")
    add("WHAT EACH OUTCOME IS CALLED (plan section 4; decided mechanically; the exact two-sided sign test rejects when "
        "its p-value is strictly below 0.05 / 4 = %s)" % (_g(res["level_of_the_test"]),))
    code, kind = res["exit_code"], res.get("stop_kind")
    if res.get("refused_start"):
        add("  %s.  Nothing of this start is an outcome of G; what it wrote is given below as it stands." %
            (res["refused_start"],))
    elif code in (G.EXIT_SCREEN, G.EXIT_RULE1) or (code == G.EXIT_STOPPED and kind not in G.STOPS_THAT_KEEP_SENTENCES):
        add("  THE RUN ENDED WITH EXIT %d (%s): G.07, 'NO RESULT', FOR EVERY ORDER OF THIS RUN, AND NOTHING ELSE.  What "
            "the program had written is given below as it stands and supports no sentence.  Nothing is resumed or "
            "repeated." % (code, kind or G.EXIT_MEANING.get(code)))
    elif code == G.EXIT_STOPPED:
        add("  THE RUN ENDED WITH EXIT 10 BY %s: an order that is complete or cut and has the vendor's outcomes keeps "
            "its sentences; every other order of the run gets G.07." % (kind,))
    for key in res["order_list"]:
        per = res["orders"][key]
        t = per["texts"]
        add("  " + t["headline"])
        if t.get("in_place_of_g01"):
            add("      in the place where G.01 would have stood: \"%s\"" % (t["in_place_of_g01"],))
        dec = per["decision"]
        # with G.01 and G.02 ("With G.02: the same counts") and with G.03 "more", the vendor's sentence is given
        if t.get("vendor_sentence") and not dec["in_our_implementation_only"] and (
                dec["outcome"] in ("G.01", "G.02") or (dec["outcome"] == "G.03" and dec["word"] == "more")):
            add("      for the vendor's code: " + t["vendor_sentence"])
        if dec["outcome"] == "G.03" and dec["word"] == "fewer" and not dec["in_our_implementation_only"]:
            add("      for NVIDIA's program: pair %s; %s" % (GS.pair_text(per["pairs"]["pairs"]["c"]),
                                                               GS.WORDS_FEWER_NOT_ESTABLISHED))
        for text in t.get("extra") or []:
            add("      " + text)
        if t.get("g04"):
            add("      " + t["g04"])
    add("")
    add("THE COUNTS (my double precision on every shot of D and W, the screen elsewhere)")
    bases = list(res["config"].get("bases") or G.BASES)
    for key in res["order_list"]:
        per = res["orders"][key]
        add("")
        state = per["status"]
        if state == "cut":
            state = "CUT BY %s" % (per["cut_by"],)
        add("order %s (%s; %s model, d = %s, p = %s): %s; %d shots made of the %d FIXED in advance; %s min of %s; %s "
            "shots per second while screening"
            % (key, per.get("role"), G.MODELS[per["model"]]["label"], per["d"], _g(per["p"]), state, per["shots_made"],
               per["shots_planned"], _g(None if per["seconds"] is None else per["seconds"] / 60.0, 4),
               _g(per["limit_min"]), _g(per["shots_per_second"], 4)))
        dec = per["decision"]
        if dec["outcome"] == "G.07":
            add("  OUTCOME G.07 ('no result'): the numbers of this order are given as they stand and SUPPORT NO "
                "SENTENCE%s" % ("" if not dec.get("counts_of_our_implementation_given") else
                                " (pairs (a), (b) and (e) are given above as counts of our implementation: %s)"
                                % (GS.WORDS_NOT_A_CONFIRMATION,)))
        elif dec["outcome"] is None:
            add("  NO OUTCOME (%s): the numbers below are given as they stand and support no sentence" % (dec["word"],))
        cd = per.get("cut_detail")
        if cd:
            add("  THE CUT, with the numbers that decided it (none is a count by decoder): cut by %s; this order had "
                "used %s s of its %s s; to the end of the step %s s; passes waiting %s at %s s per pass; one more "
                "block %s s; reserve %s s"
                % (cd.get("cut_by"), _g(cd.get("seconds_of_this_p_used"), 6), _g(cd.get("limit_seconds_of_this_p"), 6),
                   _g(cd.get("seconds_to_the_end_of_the_step"), 6), cd.get("passes_waiting"),
                   _g(cd.get("seconds_per_pass"), 4), _g(cd.get("seconds_of_one_block"), 6), _g(cd.get("reserve_s"), 6)))
        L.extend(_table(per, bases))
        pairs = per.get("pairs")
        if pairs:
            add("  the five pairs (two bases together; N_in = %d, s = %d, r(c_64) = %s, r(c_V) = %s%s):"
                % (pairs["n_in"], pairs["s"], pairs["r64"], "-" if pairs["rV"] is None else pairs["rV"],
                   "; NO SHOT WAS SAMPLED: r(c) = 0" if pairs["no_shot_was_sampled"] else ""))
            for i in GS.PAIR_IDS:
                add("    " + GS.pair_text(pairs["pairs"][i]))
        else:
            add("  the five pairs could not be made: %s" % (per.get("pairs_error"),))
        for basis in bases:
            pb = (per.get("pairs_per_basis") or {}).get(basis) or {}
            if "pairs" in pb:
                add("  basis %s alone (%s; N_in = %d, s = %d): %s"
                    % (basis, FS.DESCRIPTIVE, pb["n_in"], pb["s"], "; ".join(GS.pair_text(pb["pairs"][i])
                                                                      for i in GS.PAIR_IDS)))
            elif pb.get("error"):
                add("  basis %s alone: the pairs could not be made: %s" % (basis, pb["error"]))
        for rn, o in sorted((per.get("pairs_c_and_d_with_the_three_other_as_shipped_runs") or {}).items()):
            if "c" in o:
                add("    with %s in place of the vendor's outcome (a description): %s; %s"
                    % (rn, GS.pair_text(o["c"]), GS.pair_text(o["d"])))
        add("  NVIDIA's code: %s; shots given to it: %d of the %d"
            % ({GS.V_OK: "THE ORDER HAS THE VENDOR'S OUTCOMES", GS.V_INCOMPLETE: "NVIDIA's code did not complete: no "
                "vendor's outcomes", GS.V_HARD: "A CHECK THAT STOPS FAILED (exit 11)", GS.V_DEFECT: "DEFECT",
                GS.V_ERROR: "an unexpected error of the comparison", GS.V_CAP: "the cap of passes of NVIDIA's module "
                "left no room: no vendor's outcomes", GS.V_NONE: "nothing was left for this order"}.get(
                    per["vendor_status"], per["vendor_status"]),
               per["shots_given_to_nvidias_code"], per["shots_made"]))
        vend = per.get("vendor") if isinstance(per.get("vendor"), dict) else {}
        for text in (vend.get("hard") or []):
            add("    HARD: " + text)
        for text in (vend.get("incomplete") or [])[:12]:
            add("    incomplete: " + text)
        for text in (vend.get("defect") or []) + (vend.get("errors") or []):
            add("    DEFECT OR ERROR: " + str(text)[:1500])
        if vend:
            lst = vend.get("listed") or {}
            add("    shots on which the four as-shipped runs do not agree: %d listed; copies of a shot that disagree "
                "inside a run (the first row decides): %d listed"
                % (len(lst.get("four_runs_disagree") or []), len(lst.get("copies_disagree") or [])))
        ag = per["both"]["agreement_with_the_screen"]
        add("  the screen against my double precision on the %d shots re-evaluated: largest difference over all "
            "decisions %s, near the threshold %s; decisions that differ inside the margin %d, outside %d"
            % (ag["shots"], _g(ag["delta_all_max"]), _g(ag["delta_near_max"]),
               ag["decisions_differing_inside_the_margin"], ag["decisions_differing_outside_the_margin"]))
        for basis in bases:
            a = per[basis]
            add("  basis %s: %d blocks closed; seeds %s" % (basis, a["blocks"], "-" if not a["first_and_last_seed"]
                                                           else "%d to %d" % tuple(a["first_and_last_seed"])))
        if per["blocks_not_counted"]:
            add("  BLOCKS SCREENED BUT NOT COUNTED (they enter no number above): %d" % (len(per["blocks_not_counted"]),))
        f = per.get("f_at_the_same_p")
        if f:
            add("  G.06 (a description; no pooled estimate, no fitted curve): the ratio here %s; in measurement F "
                "(exploratory) at the same p: %s (95 %% conditional interval %s), %d against %d discordant shots in "
                "%d shots" % (FS.fmt_ratio(per["both"]["statistics"]), _g(f["ratio"]), _interval(f["interval"]),
                              f["n10"], f["n01"], f["shots"]))
    _ledger_lines(res, L)
    _tail(res, L)
    add = L.append
    add("")
    add("Per block (seed, SHA-256 of its shots, the counts by the screen and after the re-evaluation, what was stored "
        "for its shots of E): g_results.json, 'orders' -> order -> 'blocks'.")
    return "\n".join(L) + "\n"


def _read_lines(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    except (OSError, TypeError):
        return []


def _int_or_none(x):
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return None


def summarize(out_dir, status=None, reason=None, rules_sha=None, plan_sha=None, code_hash=None, gpu=None,
              minutes=None, steps_tsv=None, flags_path=None, process_exit_code=None):
    """Writes G_SUMMARY.txt and g_results.json into out_dir from what is there.  Returns the exit code of the run."""
    steps = [ln.split("\t") for ln in _read_lines(steps_tsv or os.path.join(out_dir, STEPS_NAME))]
    process_rc = _int_or_none(process_exit_code)
    if process_rc is None:
        for row in steps:
            if len(row) >= 2 and row[0] == MEASURE_STEP:
                process_rc = _int_or_none(row[1])
    meta = {"status": status, "reason": reason, "rules_sha": rules_sha, "plan_sha": plan_sha, "code_hash": code_hash,
            "gpu": gpu, "minutes": minutes, "flags": _read_lines(flags_path) if flags_path else [], "steps": steps,
            "exit_code_of_the_measurements_process": process_rc, "written_utc": G.now_utc()}
    ck_path = os.path.join(out_dir, G.CHECKPOINT_NAME)
    ledger = _read(os.path.join(out_dir, G.LEDGER_NAME))
    if ledger is None:
        ledger = "not readable"
    ck = _read(ck_path)
    title = "MEASUREMENT G (PLAN_MEDIDA_G.md) -- SUMMARY"
    if ck is None:
        spent = isinstance(ledger, dict) and bool(ledger.get("spent"))
        already = "already made" in str(reason or "")
        if spent:
            what = ("No checkpoint could be read, BUT THE LEDGER OF THIS FOLDER IS THAT OF A SPENT RUN (%s): this start "
                    "is a run, its outcome is G.07 for every order ('no result'), and it is not sent again (plan "
                    "section 5)" % ("; ".join(ledger.get("spent_why") or []) or "spent",))
        elif already:
            what = ("No checkpoint was written: this start was REFUSED because the run was already made (one-run rule, "
                    "plan section 5).  Its outcome is in the summary of the start that made it; nothing is decided "
                    "here")
        else:
            what = ("No checkpoint could be read: the measurement did not start, and %s.  A start of this kind is not "
                    "a run and may be sent again (plan section 5)"
                    % ("the ledger of this folder (%s) records no shot of the table and no row handed to NVIDIA's code"
                       % (G.LEDGER_NAME,) if isinstance(ledger, dict) else
                       "no ledger was written in this folder, so no shot of the table was reserved and no row was "
                       "handed to NVIDIA's code"))
        text = ("%s\nstatus            : %s\nreason            : %s\nexit code (run)   : %d (%s)\n%s.\n\n%s\n"
                % (title, status or "-", reason or "-", G.EXIT_STOPPED, G.EXIT_MEANING[G.EXIT_STOPPED], what, CONTEXT))
        G.write_text(os.path.join(out_dir, G.SUMMARY_NAME), text)
        G.write_json_strict(os.path.join(out_dir, G.RESULTS_NAME), G.json_safe(
            {"what": "results of measurement G: no checkpoint could be read", "exit_code": G.EXIT_STOPPED,
             "stop_kind": G.STOP_UNKNOWN if spent else G.STOP_REFUSED, "a_run": spent, "text": what,
             "session": meta, "ledger": ledger, "orders": {}, "context": CONTEXT}))
        sys.stdout.write(text)
        return G.EXIT_STOPPED
    orders = [int(key) for key in ck.get("order_of_ps") or []]
    try:
        res = build_results(
            ck, ledger, GV.read_state(out_dir),
            dict((k, GV.read_result(out_dir, k)) for k in orders),
            dict((k, _read(os.path.join(out_dir, GV.file_names(k)["config"]))) for k in orders), meta,
            screen_record=os.path.isfile(os.path.join(out_dir, G.DISAGREES_NAME)))
        text = summary_text(res)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        text = ("%s\nstatus            : %s\nreason            : %s\nexit code (run)   : %d (%s)\nTHE SUMMARY COULD NOT "
                "BE MADE FROM WHAT THE RUN LEFT (a DEFECT: G.07, 'no result', for every order of this run; the files "
                "are kept as they are and nothing of them may be said as a result):\n%s\n%s\n"
                % (title, status or "-", reason or "-", G.EXIT_STOPPED, G.EXIT_MEANING[G.EXIT_STOPPED], tb, CONTEXT))
        G.write_text(os.path.join(out_dir, G.SUMMARY_NAME), text)
        G.write_json_strict(os.path.join(out_dir, G.RESULTS_NAME), G.json_safe(
            {"what": "results of measurement G: the summary could not be made (a defect)", "exit_code": G.EXIT_STOPPED,
             "stop_kind": G.STOP_DEFECT, "error": tb, "session": meta, "ledger": ledger, "context": CONTEXT}))
        sys.stdout.write(text)
        return G.EXIT_STOPPED
    G.write_json_strict(os.path.join(out_dir, G.RESULTS_NAME), G.json_safe(res))
    G.write_text(os.path.join(out_dir, G.SUMMARY_NAME), text)
    sys.stdout.write(text)
    sys.stdout.flush()
    return int(res["exit_code"])
