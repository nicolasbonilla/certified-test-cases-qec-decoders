#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
session3.py -- the session driver of PLAN_SESION_3.md (written 2026-11-18, before anything of it ran).
One command per step of vm/run_session3.sh, in the plan's order:

  check-inputs  the small files of sessions 1 and 2 (SHA-256 pinned in s3_common.py) and their cross-checks
  section1      rule 4 for the 490 hits of session 2 (plan section 1): re-evaluated from their member lists
                in my copy (double precision, both p); R4.4 for ALL 490 at both p first; then R4.3 in the
                plan's order (the 8 three-fault hits, then the 482 four-fault hits, each group in session 2's
                evaluation order: family A basis X, A Z, B X, B Z, C X, C Z, by record) within the R4.3
                budget (4 hours; hits not reached are "not decided"; round 2: also when less than 10 min
                are left of the step's own time limit, recorded); R4.2 read from confirm_hits.csv;
                per hit and p: demonstrated / not demonstrated (failing steps) / not decided; the
                symptom weight and observable flip of every hit must equal session 2's flagged list.
                R4.3 is the rigorous certificate (section 6, 2026-11-19: tanh by MPFR through gmpy2, else
                mpmath interval arithmetic; the version that assumes 1e-13 for numpy's tanh and exp is
                information).  With the fallback (mpmath), one budget for all of R4.3 in the session
                (s3_r43_shared_budget.json) and the 4-fault hits come after the transferred hits: the first
                run certifies the 3-fault hits only; "section1 --r43-rest", after the transfer, the rest
  transfer      sections 2 and 3: every demonstrated 3-fault case and the first 40 demonstrated 4-fault
                cases (session 2's evaluation order, both bases together) mapped to d' = 11 and 13 (T = d')
                at the level of circuit faults (transfer.py; the final round goes to the final round,
                section 6); the images evaluated in my copy with the Fast model (d' = 11, 13) and with the
                Accurate model (d' = 13), R4.3 and R4.4 on every transferred hit; the hits' syndromes
                written for reference_dump.py --shots-file (one file per model and distance, only when there
                is at least one transferred hit).  Round 3: R4.3 ends at the step's own time limit as in
                section 1 (the images not reached are 'not decided', recorded in r43_cut_by_step_limit); the
                files for NVIDIA's module are written for every transferred hit all the same
  section4      plan section 4 (s3_section4.py): the fault sets of both sides and the grid universe (round 3:
                every translation decoded in my copy at 0.006, 0.003 and the 61 grid values; R4.3 for those that
                are a hit at one of them; R4.3 ends at the step's time limit, recorded), and, as information,
                F_pipe and F_PM with the sets certified at 0.006 and 0.003
  section4-grid plan section 4 with its precision of 2026-11-19 (s3_section4.py): at each of the 61 grid
                values, highest first, every set evaluated and certified with the matcher at that value;
                F_pipe, F_PM, p* and rule 5(b) from the values decided; then the sampled logical error rate of
                PyMatching alone (information)
  summarize     s3_summary.py: R4.2 at d' read from confirm_hits.py's summaries, rules 5(a), 5(b), 5(c),
                session3_summary.json and SESSION3_SUMMARY.txt

The rule-3 ledgers (one per model, s3_rule3_ledger_<model>.json in --out) count every forward pass of a
network on a fault set (my double-precision pass and each of the two interval passes of R4.3, the rigorous
one and the 1e-13 one kept as information, count 1; the rows of
a file for NVIDIA's module are reserved, times the 5 passes NVIDIA's runs make, before the file is
written), on top of the evaluations of sessions 1 and 2 (Fast 121,908; Accurate 0), and never let a
model pass 500,000.  Every step resumes exactly from its checkpoint when run again with the same code,
weights, inputs and arguments.

Exit codes: 0 = step done; 4 = stop rule 2 fired in my copy (nothing evaluated); 5 = a certificate module
contradicted itself (a defect: the session stops); 6 = not finished (time limit or signal; the checkpoint
is written; running the step again resumes); 2 = refused (inputs, checkpoint of other code) or usage;
1 = error.  summarize: 0 = no demonstrated case, 20 = at least one demonstrated case and no condition of
rule 5, 21 = at least one condition of rule 5 holds, 11 = NVIDIA's module showed a real difference or a
correction on the zero syndrome (rules 1 and 2: everything stops).
Nothing from NVIDIA is imported.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time
import traceback

import numpy as np

import s3_common as C
import transfer as tr
from _util import log, package_versions, read_json, write_json

SECTION1_FILE = "section1_results.json"
TRANSFER_FILE = "transfer_results.json"
MODELS_AT = (("fast", 11), ("fast", 13), ("accurate", 13))      # sections 2 and 3


def _nets(args, keys):
    nets = {}
    for key in keys:
        path = args.fast if key == "fast" else args.accurate
        if not path or not os.path.isfile(path):
            raise C.InputError("the %s weight file is not given or not found (%r)" % (key, path))
        nets[key] = C.load_model(path, key, C.FAST_SHA256 if key == "fast" else C.ACCURATE_SHA256)
    return nets


def _write(out_dir, name, obj):
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, name), obj)


# ----------------------------------------------------------------------------
# section 1
# ----------------------------------------------------------------------------

def _compare_with_flagged(hits, ev, where):
    """Round 2 (R2-D7): the re-evaluation against what session 2 wrote in its flagged list for the same member
    list.  The symptom weight and the observable flip depend only on the members and on the mechanisms they
    index: a difference means the indices do not name the same mechanisms -> InputError (the session stops).
    The residual weight and the decision margin depend on my copy's pass too: differences are counted
    (information); the margin is compared to FLAGGED_MARGIN_REL_TOL, since flagged.csv has 9 significant digits."""
    bad, n_res, n_margin, worst = [], 0, 0, 0.0
    for h in hits:
        b, k = where[h["id"]]
        e, f = ev[b], h["session2_flagged"]
        if int(e["dets"][k].sum()) != f["symptom_weight"] or int(e["obs"][k]) != f["obs"]:
            bad.append("%s (symptom weight %d / %d, obs %d / %d)" % (h["id"], int(e["dets"][k].sum()), f["symptom_weight"],
                                                                     int(e["obs"][k]), f["obs"]))
        if int(e["residual"][k].sum()) != f["residual_weight"]:
            n_res += 1
        m3, m2 = float(e["margin"][k]), f["margin_f64"]
        rel = abs(m3 - m2) / max(abs(m2), 1e-300)
        worst = max(worst, rel)
        if abs(m3 - m2) > C.FLAGGED_MARGIN_REL_TOL * abs(m2) + 1e-12:
            n_margin += 1
    if bad:
        raise C.InputError("the re-evaluated symptom weight or observable flip differs from session 2's flagged list "
                           "for %d hits (first: %s): the member indices would not mean the same mechanisms"
                           % (len(bad), "; ".join(bad[:5])))
    return {"symptom_weight_and_obs_equal_for_all": True, "residual_weight_differs": n_res,
            "margin_differs_beyond_9_digits": n_margin, "largest_relative_margin_difference": worst,
            "margin_tolerance": "relative %g plus 1e-12 (flagged.csv writes %%.9g)" % (C.FLAGGED_MARGIN_REL_TOL,)}


def run_section1(args):
    clock = C.Clock(args.time_limit_min)
    inputs = C.load_session2(args.s1_dir, args.s2_dir)
    nets = _nets(args, ["fast"])
    net = nets["fast"]
    led = C.ledger(args.out, "fast", args.s3_prior_dir)
    budget = float(args.r43_budget_min)
    # PLAN_SESION_3.md section 6 (2026-11-19, R4.3): the rigorous library; with the fallback, one budget for all
    # of R4.3 in the session, and the 4-fault hits at d = 9 come after the transferred hits ("section1 --r43-rest")
    backend = C.r43_backend()
    fallback = bool(backend is not None and backend.fallback)
    rest = bool(getattr(args, "r43_rest", False))
    if rest and not fallback:
        raise C.InputError("--r43-rest is only for the fallback of R4.3 (mpmath interval arithmetic); the library in "
                           "use is %r" % (None if backend is None else backend.name,))
    if fallback:
        # coordinator fix R2-R3-m2 (2026-11-19): with the fallback the budget is shared by the whole session
        # (section 6), so it is the plan's 240 minutes whatever cap the session put on step 02; step 02's own time
        # limit already ends R4.3 there (R43_STEP_RESERVE_MIN), and section 1 then certifies only the 3-fault hits
        budget = float(C.R43_BUDGET_MIN)
    shared = C.R43SharedBudget(args.out, budget) if fallback else None
    res = {"step": "section1", "plan": "PLAN_SESION_3.md section 1", "complete": False, "versions": package_versions(),
           "code_fingerprint": C.code_fp(), "weights_sha256": net.sha256, "input_sha256": inputs["input_sha256"],
           "r43_budget_min": budget, "plan_r43_budget_min": C.R43_BUDGET_MIN,
           "r43_budget_as_planned": budget == C.R43_BUDGET_MIN, "r43_cut_by_step_limit": None,
           "r43_backend": C.r43_backend_info(), "r43_fallback": fallback,
           "r43_phase": "rest" if rest else ("first" if fallback else "all"),
           "ledger_prior": C.prior_evaluations("fast", args.s3_prior_dir)[1], "zero_syndrome": {}, "hits": []}
    for b in C.BASES:
        n_on, z = C.zero_syndrome(net, C.PLAN_D, b)
        res["zero_syndrome"][b] = z
        if n_on:
            res["stop_reason"] = "STOP RULE 2: my copy proposes a correction on the zero syndrome (d=9, basis %s)" % (b,)
            _write(args.out, SECTION1_FILE, res)
            return C.EXIT_RULE2
    codes = C.Codes()
    for b in C.BASES:
        st = codes.state(C.PLAN_D, b)
        if st.circuit_sha256 != inputs["circuit_sha256"][b] or st.n_mech != int(inputs["num_mechanisms"][b]):
            raise C.InputError("basis %s: my circuits (%r, %d mechanisms) are not session 2's (%r, %r): the member lists "
                               "would not mean the same" % (b, st.circuit_sha256, st.n_mech, inputs["circuit_sha256"][b],
                                                            inputs["num_mechanisms"][b]))
    # the budget is not part of the fingerprint: a resume whose budget the session cap cut differently goes on
    # counting the R4.3 seconds already spent; every budget used is recorded
    fp = C.fingerprint(step="section1", code=C.code_fp(), weights=net.sha256, inputs=inputs["input_sha256"])
    ck = C.Checkpoint(os.path.join(args.out, "section1_checkpoint.json"), fp, restart=args.restart)
    ck.extra.setdefault("r43_budgets_min", []).append(budget)
    hits = inputs["hits"]
    ev, where = {}, {}
    try:
        # round 2 (R2-D2): the re-evaluation is inside the try, so a time limit or a signal here ends the step
        # with exit code 6 (checkpoint written) instead of escaping main()
        for b in C.BASES:
            hb = [h for h in hits if h["basis"] == b]
            ev[b] = C.my_copy(net, codes.state(C.PLAN_D, b), [tuple(h["members"]) for h in hb], led, clock)
            for k, h in enumerate(hb):
                where[h["id"]] = (b, k)
        res["comparison_with_session2_flagged_list"] = _compare_with_flagged(hits, ev, where)
        # R4.4 for all 490 hits at both p, before R4.3 (plan section 1, "Order")
        for h in hits:
            b, k = where[h["id"]]
            for p in C.PLAN_PS:
                key = "r44:%s:%s" % (h["id"], C.pk(p))
                if key not in ck.items:
                    clock.check()
                    ck.items[key] = C.r44(codes.oracle(C.PLAN_D, b, p), ev[b], k)
                    ck.maybe_save()
        ck.save()
        log("section 1: R4.4 done for %d hits at both p" % (len(hits),))
        # R4.3 in the plan's order, within the budget.  Round 2 (R2-D2): R4.3 also ends (the hits not reached are
        # "not decided", as the plan says of its budget, and the session goes on) when less than
        # R43_STEP_RESERVE_MIN minutes are left of this step's own time limit, or if that limit is reached inside
        # the loop (also inside a certificate); this is recorded in r43_cut_by_step_limit.  A signal still ends
        # the step (exit code 6).  With the fallback (section 6): the shared budget, and in the first run only the
        # 3-fault hits (the 4-fault hits are "deferred" to 'section1 --r43-rest', after the transfer).
        spent = float(ck.extra.get("r43_seconds", 0.0))
        cut = None
        deferred = []
        for h in hits:
            key = "r43:%s" % (h["id"],)
            if key in ck.items:
                continue
            if fallback and not rest and h["n_faults"] != 3:
                deferred.append(h["id"])
                continue
            if fallback:
                if shared.exhausted():
                    break
            elif spent >= 60.0 * budget:
                break
            if clock.remaining_min() < C.R43_STEP_RESERVE_MIN:
                cut = ("less than %g min were left of the step's time limit (%g min) after %.1f s of R4.3"
                       % (C.R43_STEP_RESERVE_MIN, clock.limit, spent))
                break
            b, k = where[h["id"]]
            t0 = time.time()
            try:
                clock.check()
                # round 3 (R2-R2r2-m3): the budget is enforced inside the certificate too (with MPFR: the seconds
                # left of this section's budget; with the fallback: the shared budget)
                item = C.r43("fast", codes.state(C.PLAN_D, b), ev[b], k, led, budget=shared,
                             category="d9_3fault" if h["n_faults"] == 3 else "d9_4fault", clock=clock,
                             budget_left_s=None if fallback else 60.0 * budget - spent)
            except C.Stop as exc:
                if exc.kind != "time":
                    raise
                spent += time.time() - t0
                ck.extra["r43_seconds"] = spent
                cut = "the step's time limit was reached inside R4.3 (%s) after %.1f s of R4.3" % (exc.reason, spent)
                break
            spent += time.time() - t0
            ck.extra["r43_seconds"] = spent
            ck.items[key] = item
            ck.maybe_save()
        ck.save()
        res["r43_cut_by_step_limit"] = cut
        res["r43_deferred_by_fallback_order"] = len(deferred)
        if shared is not None:
            res["r43_shared_budget"] = shared.info()
        if cut:
            log("section 1: R4.3 ended by the step's time limit: %s; the hits not reached are 'not decided'" % (cut,))
        if deferred:
            log("section 1: fallback of R4.3: %d 4-fault hits deferred after the transfer (section1 --r43-rest)"
                % (len(deferred),))
    except C.Stop as exc:
        ck.save()
        res.update({"stop_reason": exc.reason, "ledger": C.ledger_text(led)})
        # the rest of the fallback keeps the complete file of the first run (the later steps read it)
        _write(args.out, "section1_rest_stopped.json" if rest else SECTION1_FILE, res)
        log("section 1 stopped (%s); the checkpoint is written" % (exc.reason,))
        return C.EXIT_NOT_FINISHED
    counts = collections.Counter()
    for order, h in enumerate(hits):
        b, k = where[h["id"]]
        e = ev[b]
        rec = dict((key, h[key]) for key in ("id", "basis", "record", "members", "n_faults", "family", "session2", "r42"))
        rec["order"] = order
        r43v = ck.items.get("r43:%s" % (h["id"],))
        if r43v is None:
            if fallback and not rest and h["n_faults"] != 3:
                why = ("deferred: with the fallback of R4.3 (mpmath interval arithmetic) PLAN_SESION_3.md section 6 puts "
                       "the 4-fault hits at d = 9 after the transferred hits (section1 --r43-rest)")
            elif res["r43_cut_by_step_limit"]:
                why = "not reached: R4.3 was ended by the step's time limit (r43_cut_by_step_limit)"
            elif fallback:
                why = "not reached within R4.3's budget, shared by the whole session with the fallback (section 6)"
            else:
                why = "not reached within the R4.3 budget"
            r43v = {"holds": None, "reason": why}
            rec["r43"] = r43v
            r43v = None
        else:
            rec["r43"] = r43v
        rec["session2_flagged"] = h["session2_flagged"]
        rec["reevaluation"], rec["r44"], rec["per_p"] = {}, {}, {}
        rec["pre_L"] = int(e["pre_L"][k])
        rec["residual_weight"] = int(e["residual"][k].sum())
        rec["symptom_weight"] = int(e["dets"][k].sum())
        rec["decision_margin_f64"] = float(e["margin"][k])
        for p in C.PLAN_PS:
            q = C.pk(p)
            pp = e["per_p"][q]
            hit = bool(pp["hit"][k])
            s2 = h["session2"][q]
            rec["reevaluation"][q] = {"hit": hit, "pipeline_correct": not bool(pp["pipeline_wrong"][k]),
                                      "pymatching_alone_correct": not bool(pp["pymatching_alone_wrong"][k]),
                                      "agrees_with_session2": (not bool(pp["pipeline_wrong"][k])) == s2["pipeline_f64_correct"]
                                      and (not bool(pp["pymatching_alone_wrong"][k])) == s2["pymatching_alone_correct"]}
            if not rec["reevaluation"][q]["agrees_with_session2"]:
                counts["reevaluation_disagrees_with_session2"] += 1
            v44 = ck.items["r44:%s:%s" % (h["id"], q)]
            rec["r44"][q] = v44
            steps = [("re-evaluation: a hit at this p in my copy", hit), ("R4.2", h["r42"][q]),
                     ("R4.3", rec["r43"].get("holds")), ("R4.4", v44.get("holds") if v44.get("decided") else None)]
            v = C.verdict(steps)
            if r43v is None:
                v["note"] = rec["r43"]["reason"]
            rec["per_p"][q] = v
            counts["%s|%d|%s|%s" % (b, h["n_faults"], q, v["verdict"])] += 1
            for s in v["failing_steps"]:
                counts["%s|%d|%s|failing:%s" % (b, h["n_faults"], q, s)] += 1
            for s in v["undecided_steps"]:                       # round 2 (R2-D6)
                counts["%s|%d|%s|undecided:%s" % (b, h["n_faults"], q, s)] += 1
        demo = [q for q in rec["per_p"] if rec["per_p"][q]["verdict"] == "demonstrated"]
        rec["demonstrated_at"] = demo
        rec["demonstrated_at_some_p"] = bool(demo)
        rec["demonstrated_at_both_p"] = len(demo) == len(C.PLAN_PS)
        res["hits"].append(rec)
    hs = res["hits"]
    res.update({
        "complete": True, "ledger": C.ledger_text(led), "oracles": codes.oracle_info(),
        "r43_seconds": float(ck.extra.get("r43_seconds", 0.0)), "r43_budgets_min": ck.extra.get("r43_budgets_min"),
        "r43_certified": sum(1 for r in hs if r["r43"].get("holds") is True),
        "r43_failed": sum(1 for r in hs if r["r43"].get("holds") is False),
        "r43_not_reached": sum(1 for r in hs if r["r43"].get("holds") is None),
        "r43_numpy_1e13_information": C.numpy_1e13_counts([r["r43"] for r in hs]),
        "counts": dict(counts),
        "demonstrated_at_some_p": sum(1 for r in hs if r["demonstrated_at_some_p"]),
        "demonstrated_at_both_p": sum(1 for r in hs if r["demonstrated_at_both_p"]),
        "demonstrated_3_fault_at_some_p": sum(1 for r in hs if r["demonstrated_at_some_p"] and r["n_faults"] == 3),
        "demonstrated_4_fault_at_some_p": sum(1 for r in hs if r["demonstrated_at_some_p"] and r["n_faults"] == 4),
        "minutes": clock.minutes(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    _write(args.out, SECTION1_FILE, res)
    log("section 1: demonstrated at some p %d (3 faults %d, 4 faults %d); R4.3 certified %d, failed %d, not reached %d"
        % (res["demonstrated_at_some_p"], res["demonstrated_3_fault_at_some_p"], res["demonstrated_4_fault_at_some_p"],
           res["r43_certified"], res["r43_failed"], res["r43_not_reached"]))
    return C.EXIT_OK


# ----------------------------------------------------------------------------
# sections 2 and 3
# ----------------------------------------------------------------------------

def select_cases(section1_hits):
    """Plan section 2: every demonstrated 3-fault case and the first 40 demonstrated 4-fault cases, in
    session 2's evaluation order (the hits are already in the plan's order; 'demonstrated' = at some p)."""
    ordered = sorted(section1_hits, key=lambda r: r["order"])
    three = [r for r in ordered if r["n_faults"] == 3 and r["demonstrated_at_some_p"]]
    four = [r for r in ordered if r["n_faults"] == 4 and r["demonstrated_at_some_p"]][:C.N_FOUR_FAULT_TRANSFERRED]
    return three + four


def _eval_item(st, ev, k, members):
    item = {"members": list(members), "pre_L": int(ev["pre_L"][k]), "residual_weight": int(ev["residual"][k].sum()),
            "symptom_weight": int(ev["dets"][k].sum()), "decision_margin_f64": float(ev["margin"][k]), "per_p": {}}
    for p in C.PLAN_PS:
        pp = ev["per_p"][C.pk(p)]
        item["per_p"][C.pk(p)] = {"hit": bool(pp["hit"][k]), "pipeline_correct": not bool(pp["pipeline_wrong"][k]),
                                  "pymatching_alone_correct": not bool(pp["pymatching_alone_wrong"][k])}
    item["hit_at_some_p"] = any(v["hit"] for v in item["per_p"].values())
    return item


def run_transfer(args):
    clock = C.Clock(args.time_limit_min)
    s1 = read_json(os.path.join(args.out, SECTION1_FILE))
    if not s1.get("complete"):
        raise C.InputError("section 1 is not complete (%s): sections 2 and 3 need its demonstrated cases" % (SECTION1_FILE,))
    inputs = C.load_session2(args.s1_dir, args.s2_dir)
    nets = _nets(args, ["fast", "accurate"])
    leds = dict((k, C.ledger(args.out, k, args.s3_prior_dir)) for k in nets)
    cases = select_cases(s1["hits"])
    backend = C.r43_backend()
    shared = C.R43SharedBudget(args.out, C.R43_BUDGET_MIN) if (backend is not None and backend.fallback) else None
    res = {"step": "transfer", "plan": "PLAN_SESION_3.md sections 2 and 3", "complete": False,
           "code_fingerprint": C.code_fp(), "weights_sha256": dict((k, n.sha256) for k, n in nets.items()),
           "cases_selected": [c["id"] for c in cases], "n_three_fault_cases": sum(1 for c in cases if c["n_faults"] == 3),
           "n_four_fault_cases": sum(1 for c in cases if c["n_faults"] == 4), "zero_syndrome": {}, "cases": [],
           "nvidia_files": [], "r43_backend": C.r43_backend_info(),
           "four_fault_hits_deferred_at_selection": int(s1.get("r43_deferred_by_fallback_order") or 0)}
    for key, d2 in MODELS_AT:
        for b in C.BASES:
            n_on, z = C.zero_syndrome(nets[key], d2, b)
            res["zero_syndrome"]["%s_d%d_%s" % (key, d2, b)] = z
            if n_on:
                res["stop_reason"] = "STOP RULE 2: my copy (%s) proposes a correction on the zero syndrome (d=%d, basis %s)" \
                                     % (key, d2, b)
                _write(args.out, TRANSFER_FILE, res)
                return C.EXIT_RULE2
    fp = C.fingerprint(step="transfer", code=C.code_fp(), weights=res["weights_sha256"], inputs=inputs["input_sha256"],
                       cases=res["cases_selected"])
    ck = C.Checkpoint(os.path.join(args.out, "transfer_checkpoint.json"), fp, restart=args.restart)
    codes = C.Codes()
    try:
        for d2 in C.TRANSFER_DS:
            for b in C.BASES:
                cb = [c for c in cases if c["basis"] == b and "image:%s:d%d" % (c["id"], d2) not in ck.items]
                if not cb:
                    continue
                clock.check()
                src, dst = codes.frame(C.PLAN_D, b), codes.frame(d2, b)
                results = [tr.image_of_set(src, dst, c["members"]) for c in cb]
                _bad, listed_dst = tr.confirm_with_explanation(dst, results)
                listed_src = None
                try:
                    listed_src = tr.listed_locations(src, [m for c in cb for m in c["members"]])
                except Exception as exc:
                    log("information: the source explanation failed: %r" % (exc,))
                for c, r in zip(cb, results):
                    rr = tr.strip_private(r)
                    try:
                        rr["alternatives_information"] = (tr.alternatives_information(src, dst, r, listed_src, listed_dst)
                                                          if listed_src is not None else None)
                    except Exception as exc:
                        rr["alternatives_information"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
                    ck.items["image:%s:d%d" % (c["id"], d2)] = rr
                ck.save()
                log("transfer d=%d basis %s: %d of %d images possible" % (d2, b, sum(1 for r in results if r["possible"]),
                                                                        len(results)))
        # Round 3 (R2-R2r2-M2, R1-R1r2-M1): R4.3 ends gracefully at this step's own time limit, as in section 1
        # (R2-D2): no certificate is started when less than TRANSFER_R43_RESERVE_MIN minutes are left, and a time
        # limit reached inside a certificate is caught.  The images not reached keep their evaluation and R4.4 and
        # get R4.3 'not reached' (so their verdicts are 'not decided', counted); the files for NVIDIA's module are
        # written for every transferred hit as usual (R4.2 does not need R4.3) and the step finishes.  After the
        # cut only a signal stops the step (exit code 6).
        sig = clock.signal_only()
        cut = None
        # coordinator fix R2-R3-m1 (2026-11-19): a resume retries the images an earlier cut left without R4.3, and the
        # text of an earlier cut is not kept as if it were this run's
        ck.extra.pop("r43_cut_by_step_limit", None)
        for key, d2 in MODELS_AT:
            for b in C.BASES:
                todo = [c for c in cases if c["basis"] == b and ck.items["image:%s:d%d" % (c["id"], d2)].get("possible")]
                pending = [c for c in todo if "eval:%s:d%d:%s" % (key, d2, c["id"]) not in ck.items
                           or (((ck.items["eval:%s:d%d:%s" % (key, d2, c["id"])] or {}).get("r43") or {})
                               .get("cut_by_step_limit"))]
                if not pending:
                    continue
                st = codes.state(d2, b)
                sets = [tuple(ck.items["image:%s:d%d" % (c["id"], d2)]["members"]) for c in pending]
                ev = C.my_copy(nets[key], st, sets, leds[key], sig)
                for k, c in enumerate(pending):
                    sig.check()
                    item = _eval_item(st, ev, k, sets[k])
                    if item["hit_at_some_p"]:
                        if cut is None and clock.remaining_min() < C.TRANSFER_R43_RESERVE_MIN:
                            cut = ("less than %g min were left of the step's time limit (%g min)"
                                   % (C.TRANSFER_R43_RESERVE_MIN, clock.limit))
                        if cut is None:
                            try:
                                item["r43"] = C.r43(key, st, ev, k, leds[key], budget=shared,
                                                    category="transfer_%s_d%d" % (key, d2), clock=clock)
                            except C.Stop as exc:
                                if exc.kind != "time":
                                    raise
                                cut = "the step's time limit was reached inside R4.3 (%s)" % (exc.reason,)
                        if "r43" not in item:
                            item["r43"] = {"holds": None, C.R43_INFO_KEY: None, "cut_by_step_limit": True,
                                           "reason": "not reached: step 03's time limit (%s)" % (cut,)}
                        if item["r43"].get("cut_by_step_limit"):
                            # coordinator fix R2-R3-m1 (2026-11-19): once R4.3 is cut, this image's verdict is 'not
                            # decided' whatever R4.4 gives, so R4.4 (with its oracles, the slow part) is skipped: the
                            # rest of the step is then only my copy, and the files for NVIDIA's module are still
                            # written before the step's timeout (R4.2 needs only the hit, not R4.3 or R4.4)
                            item["r44"] = {}
                            item["r44_not_computed"] = ("R4.3 was cut by step 03's time limit, so the verdict is 'not "
                                                        "decided' whatever R4.4 gives; R4.4 was skipped")
                        else:
                            item["r44"] = dict((C.pk(p), C.r44(codes.oracle(d2, b, p), ev, k)) for p in C.PLAN_PS)
                    ck.items["eval:%s:d%d:%s" % (key, d2, c["id"])] = item
                    ck.maybe_save()
                ck.save()
                codes.clear_caches()
        if cut is not None:
            ck.extra["r43_cut_by_step_limit"] = cut
            log("transfer: R4.3 ended by the step's time limit: %s; the images not reached are 'not decided'" % (cut,))
        res["r43_cut_by_step_limit"] = ck.extra.get("r43_cut_by_step_limit")
        res["r43_not_reached_by_step_limit"] = sum(
            1 for kk, it in ck.items.items() if kk.startswith("eval:") and ((it or {}).get("r43") or {}).get("cut_by_step_limit"))
        res["nvidia_files"] = write_nvidia_files(args, codes, cases, ck, leds)
        ck.save()
    except C.Stop as exc:
        ck.save()
        res.update({"stop_reason": exc.reason, "ledger": dict((k, C.ledger_text(v)) for k, v in leds.items())})
        _write(args.out, TRANSFER_FILE, res)
        return C.EXIT_NOT_FINISHED
    reasons = collections.Counter()
    for c in cases:
        entry = {"id": c["id"], "basis": c["basis"], "n_faults": c["n_faults"], "members_d9": c["members"],
                 "demonstrated_at_d9": c["demonstrated_at"], "images": {}}
        for d2 in C.TRANSFER_DS:
            img = ck.items["image:%s:d%d" % (c["id"], d2)]
            e = {"image": img, "evaluation": {}}
            if not img.get("possible"):
                reasons["d%d|not possible|%s" % (d2, tr.reason_class(img.get("reason")))] += 1
            else:
                reasons["d%d|possible" % (d2,)] += 1
                for key, dd in MODELS_AT:
                    if dd == d2:
                        e["evaluation"][key] = ck.items.get("eval:%s:d%d:%s" % (key, d2, c["id"]))
            entry["images"]["d%d" % (d2,)] = e
        res["cases"].append(entry)
    res.update({"complete": True, "counts": dict(reasons), "oracles": codes.oracle_info(),
                "ledger": dict((k, C.ledger_text(v)) for k, v in leds.items()), "minutes": clock.minutes(),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if shared is not None:
        res["r43_shared_budget"] = shared.info()
    for key, d2 in MODELS_AT:
        n = sum(1 for c in res["cases"] if ((c["images"]["d%d" % d2]["evaluation"].get(key) or {}).get("hit_at_some_p")))
        res["transferred_hits_%s_d%d" % (key, d2)] = n
    _write(args.out, TRANSFER_FILE, res)
    return C.EXIT_OK


def write_nvidia_files(args, codes, cases, ck, leds):
    """The transferred hits' syndromes for reference_dump.py --shots-file and confirm_hits.py (the format of
    search_multi.py's <tag>_hits_for_nvidia.npz/.json): one file per (model, d'), only the bases with hits,
    rows repeated to a common count of at least 256.  'record' = position of the hit in its basis's list."""
    out = []
    for key, d2 in MODELS_AT:
        tag = "nvidia_%s_d%d" % (key, d2)
        per_b = {}
        for b in C.BASES:
            lst = []
            for c in cases:
                if c["basis"] != b:
                    continue
                item = ck.items.get("eval:%s:d%d:%s" % (key, d2, c["id"]))
                if item and item.get("hit_at_some_p"):
                    lst.append((c["id"], item["members"]))
            if lst:
                per_b[b] = lst
        npz = os.path.join(args.out, tag + ".npz")
        if not per_b:
            for path in (npz, os.path.join(args.out, tag + ".json")):
                if os.path.isfile(path):
                    os.replace(path, path + ".stale.%d" % (int(time.time()),))
            continue
        bases = [b for b in C.BASES if b in per_b]
        n_rows = max([C.NVIDIA_MIN_ROWS] + [len(v) for v in per_b.values()])
        flag = "nvidia_reserved:%s" % (tag,)
        if not ck.extra.get(flag):
            leds[key].start(n_rows * len(bases) * len(C.PLAN_PS) * C.NVIDIA_PASSES_PER_ROW)
            ck.extra[flag] = n_rows * len(bases) * len(C.PLAN_PS) * C.NVIDIA_PASSES_PER_ROW
            ck.save()
        arrays = {"bases": np.array(bases)}
        meta = {"bases": bases, "n_rows": n_rows, "model": key, "distance": d2, "rounds": d2, "hits_per_basis": {},
                "hits_sent_per_basis": {}, "truncated": {}, "rows": {},
                "ledger_reserved_evaluations": ck.extra.get(flag),
                "note": "row r of a basis is distinct hit r mod k (k transferred hits); 'record' is the position of the "
                        "hit in its basis's list; 'case' is the session-2 hit it is the image of"}
        for b in bases:
            st = codes.state(d2, b)
            sets = [tuple(m) for _cid, m in per_b[b]]
            dets, obs = C.dets_obs(st, sets)
            idx = np.arange(n_rows) % len(sets)
            arrays["dets_" + b] = np.ascontiguousarray(dets[idx])
            arrays["obs_" + b] = np.ascontiguousarray(obs[idx].reshape(-1, 1))
            arrays["row_record_" + b] = np.asarray(idx, dtype=np.int64)
            meta["hits_per_basis"][b] = len(sets)
            meta["hits_sent_per_basis"][b] = len(sets)
            meta["truncated"][b] = False
            meta["rows"][b] = [{"record": r, "members": list(m), "case": cid} for r, (cid, m) in enumerate(per_b[b])]
        with open(npz + ".tmp", "wb") as f:
            np.savez(f, **arrays)
        os.replace(npz + ".tmp", npz)
        from _util import sha256_file
        meta["file"] = os.path.basename(npz)
        meta["file_sha256"] = sha256_file(npz)
        write_json(os.path.join(args.out, tag + ".json"), meta)
        out.append({"tag": tag, "model": key, "distance": d2, "npz": npz, "json": os.path.join(args.out, tag + ".json"),
                    "bases": bases, "n_rows": n_rows, "hits_per_basis": meta["hits_per_basis"]})
        log("file for NVIDIA's module: %s (%s; %d rows per basis)" % (npz, ", ".join(bases), n_rows))
    return out


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

def run_check_inputs(args):
    inputs = C.load_session2(args.s1_dir, args.s2_dir)
    hs = inputs["hits"]
    print("session-2 inputs: %d hits (%s); three-fault hits %d; SHA-256 checked: %d files"
          % (len(hs), ", ".join("%s %d" % (b, sum(1 for h in hs if h["basis"] == b)) for b in C.BASES),
             sum(1 for h in hs if h["n_faults"] == 3), len(inputs["input_sha256"])))
    for key in ("fast", "accurate"):                     # round 2 (R2-D3): refuses an unusable earlier ledger here
        prior, info = C.prior_evaluations(key, args.s3_prior_dir)
        e = info["earlier_session3_ledger"]
        print("rule 3, %s model: prior %d (sessions 1-2 %d%s)"
              % (key, prior, info["sessions_1_2"], "" if e is None else
                 "; earlier session-3 run %d from %s, SHA-256 %s" % (info["earlier_session3_evaluations"], e["file"],
                                                                     e["sha256"])))
    print("RESULT: INPUTS OK")
    return C.EXIT_OK


def build_parser():
    ap = argparse.ArgumentParser(description="Session 3 of Idea A (PLAN_SESION_3.md).")
    ap.add_argument("command", choices=("check-inputs", "section1", "transfer", "section4", "section4-grid", "summarize"))
    ap.add_argument("--out", required=True, help="the output folder of session 3 (all steps)")
    ap.add_argument("--s1-dir", required=True, help="session1_inputs/ of the code dataset")
    ap.add_argument("--s2-dir", required=True, help="session2_inputs/ of the code dataset")
    ap.add_argument("--fast", default=None, help="the Fast .safetensors file")
    ap.add_argument("--accurate", default=None, help="the Accurate .safetensors file")
    ap.add_argument("--time-limit-min", type=float, default=0.0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--r43-budget-min", type=float, default=C.R43_BUDGET_MIN,
                    help="section1: the R4.3 budget (the plan's 240 minutes; a smaller value is recorded)")
    ap.add_argument("--r43-rest", action="store_true",
                    help="section1, with the fallback of R4.3 only: the 4-fault hits deferred by the first run, after the "
                         "transfer (PLAN_SESION_3.md section 6, 2026-11-19)")
    ap.add_argument("--ler-shots", type=int, default=C.LER_SHOTS,
                    help="section4-grid: shots per p and basis of PyMatching alone's sampled rate (information)")
    ap.add_argument("--s3-prior-dir", default=None,
                    help="optional: session3_prior/ with the rule-3 ledgers of the last earlier session-3 run (R2-D3)")
    ap.add_argument("--restart", action="store_true", help="move this step's checkpoint aside (the ledgers keep counting)")
    # summarize
    ap.add_argument("--status", default="", help="summarize: the session status written by the run script")
    ap.add_argument("--reason", default="")
    ap.add_argument("--rules-sha", default="")
    ap.add_argument("--plan-sha", default="")
    ap.add_argument("--code-hash", default="")
    ap.add_argument("--confirm-root", default=None, help="summarize: the folder holding confirm_<tag>/ of each file")
    ap.add_argument("--steps-tsv", default=None)
    ap.add_argument("--flags", default=None)
    ap.add_argument("--gpu", default="")
    ap.add_argument("--minutes", default="")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    C.install_sigterm()
    try:
        if args.command == "check-inputs":
            return run_check_inputs(args)
        if args.command == "section1":
            return run_section1(args)
        if args.command == "transfer":
            return run_transfer(args)
        if args.command == "section4":
            import s3_section4
            return s3_section4.run_section4(args)
        if args.command == "section4-grid":
            import s3_section4
            return s3_section4.run_section4_grid(args)
        import s3_summary
        return s3_summary.run_summarize(args)
    except C.InputError as exc:
        log("REFUSED: %s" % (exc,))
        print("RESULT: REFUSED: %s" % (exc,))
        return C.EXIT_USAGE
    except C.Stop as exc:                                # round 2 (R2-D2): a stop outside a step's own handler
        log("STOPPED (%s): %s" % (exc.kind, exc.reason))
        print("RESULT: NOT FINISHED: %s" % (exc.reason,))
        return C.EXIT_NOT_FINISHED
    except C.CertificateDefect as exc:
        log("DEFECT OF A CERTIFICATE MODULE: %s" % (exc,))
        print("RESULT: DEFECT: %s" % (exc,))
        try:
            write_json(os.path.join(args.out, "DEFECT_%s.json" % (args.command,)), {"defect": str(exc)})
        except Exception:
            pass
        return C.EXIT_DEFECT
    except AssertionError as exc:
        traceback.print_exc()
        if "BUDGET GUARD" in str(exc):
            print("RESULT: BUDGET GUARD OF RULE 3: %s" % (exc,))
        return C.EXIT_ERROR


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(C.EXIT_ERROR)
