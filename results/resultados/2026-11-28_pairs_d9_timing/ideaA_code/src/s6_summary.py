#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_summary.py -- the end of session 6 (PLAN_SESION_6.md sections 4, 5 and 6, third text of 2026-11-22, written
before anything of it ran).  It reads only files and evaluates nothing (no network, no matcher): R4.2 from
confirm_hits.py's summary, R4.3 and R4.4 (with the matcher's guarantee) from s6_rule4.py's results, the verdict per
(hit of the list, p), every item of plan section 5, and the fifteen sentences that section 5 fixes in advance,
applied mechanically (s6_core.readings; each has an identifier S5.01 ... S5.15).  Writes session6_summary.json
(strict JSON) and SESSION6_SUMMARY.txt.

  a hit of the list is a CERTIFIED FAILING SET at p (plan section 4) iff, at p: it is a hit in my copy in double
      precision (the re-evaluation of rule 4; the search's double-precision record when R4.3 did not reach it), R4.2
      holds (confirmed as shipped by NVIDIA's module: all four as-shipped runs), R4.3 holds (rigorous certificate) and
      R4.4 holds (decided).  Verdicts per (hit, p): 'certified', 'not certified' (with the failing steps), 'not
      decided' (with the steps not decided).  A hit beyond the list (after the first 128 of its basis) gets no
      certificate: it is counted by size and is a failing set of my copy only.
  NOTHING IS CONCLUDED WHEN THE SESSION STOPPED: with a stop code (11 a failed hard check of R4.2, or stop rule 2;
      15 the screen disagrees; 13 a defect; or the code the run script stopped with), no sentence about what was
      found is evaluated (the sentence about a failed hard check is written when that is the reason).
  exit code (plan section 6): 11, 15, 13 or the run script's stop code; 21 at least one certified failing set; 14 the
      steps ended with something incomplete (the search cut, or a certificate not completed); 20 hits, none
      certified; 0 all steps ran and no hit.
"""
from __future__ import annotations

import collections
import json
import os
import time

import s3_common as C
import s4_summary as SUM4
import s6_core as K
from _util import read_json

SUMMARY_JSON, SUMMARY_TXT = "session6_summary.json", "SESSION6_SUMMARY.txt"
RULE4_DIR = "rule4"
PORT_CHECK_FILE = "port_check_d%d.json"
EARLIER_R42_DIR = "earlier_run"          # inside nvidia_d17/: the files of R4.2 of an earlier run, when they travelled
VERDICT_STEPS = ("a hit at this p in my copy (double precision)", "R4.2 (NVIDIA's module as shipped)", "R4.3", "R4.4")
WORD = {"demonstrated": "certified", "not demonstrated": "not certified", "not decided": "not decided"}
write_json = K.write_json_strict


def _load(path):
    try:
        return read_json(path)
    except Exception:
        return None


def gather(out, d=K.D):
    """Every file the summary reads (None when absent)."""
    sd, tag, nd, rd = K.search_dir(out, d), K.search_tag(d), K.nvidia_dir(out, d), os.path.join(out, RULE4_DIR)
    j = lambda *parts: _load(os.path.join(*parts))
    return {
        "distance": int(d), "ledger": j(out, K.LEDGER_NAME), "passes": j(out, K.PASSES_NAME),
        "inputs_check": j(out, "inputs_check.json"), "port_check": j(out, PORT_CHECK_FILE % (int(d),)),
        "port_check_decision": j(out, "port_check_decision.json"),
        "search": j(sd, "%s_summary.json" % (tag,)), "hits_file": j(sd, "%s_hits.json" % (tag,)),
        "list_file": j(sd, "%s_list.json" % (tag,)), "pm_fail": j(sd, "%s_pm_fail.json" % (tag,)),
        "nvidia_meta": j(sd, "%s_hits_for_nvidia.json" % (tag,)), "defect": j(sd, "%s_DEFECT.json" % (tag,)),
        "screen_disagrees": j(sd, "%s_SCREEN_DISAGREES.json" % (tag,)),
        "nvidia_plan": j(nd, "nvidia_plan.json"), "r42_outcome": j(nd, "r42_outcome.json"),
        "manifest": j(nd, "ref_nvidia", "MANIFEST.json"), "confirm": j(nd, "confirm_nvidia", "confirm_summary.json"),
        "earlier_r42": {"meta": j(nd, EARLIER_R42_DIR, "hits_for_nvidia.json"),
                        "confirm": j(nd, EARLIER_R42_DIR, "confirm_summary.json"),
                        "outcome": j(nd, EARLIER_R42_DIR, "r42_outcome.json"),
                        "plan": j(nd, EARLIER_R42_DIR, "nvidia_plan.json")},
        "r43": j(rd, "r43_results.json"), "r44": j(rd, "r44_results.json"), "r43_starts": j(rd, "r43_starts.json"),
        "rule4_defects": [x for x in (j(rd, "DEFECT_r43.json"), j(rd, "DEFECT_r44.json")) if x]}


def list_of(g):
    """({basis: list}, the hits in the order of R4.3 and R4.4, hits beyond the list per basis and by size)."""
    lf = g.get("list_file") or {}
    per = lf.get("per_basis") or {}
    lists = dict((b, K.first_hits(list(per.get(b) or []), int(lf.get("limit") or K.LIST_LIMIT))) for b in K.BASES)
    order = K.alternating_order(lists, int(lf.get("chunk") or K.ORDER_CHUNK))
    return lists, order, dict(lf.get("hits_beyond_the_list") or {}), dict(lf.get("hits_beyond_the_list_by_size") or {})


def _same_rows(meta_a, meta_b):
    """The two files of hits for NVIDIA's module list the same hits (record and members, per basis)."""
    def rows(m):
        return dict((b, [(int(r["record"]), sorted(int(x) for x in r["members"])) for r in lst])
                    for b, lst in ((m or {}).get("rows") or {}).items())
    return bool(meta_a) and bool(meta_b) and rows(meta_a) == rows(meta_b)


def r42_source(g):
    """(the file of hits sent, the comparison's summary, the plan, the outcome record, where they come from): this
    run's R4.2 when it left a comparison or an outcome; else the files of an earlier run that travelled, when they
    are for the same list; else this run's (possibly absent) files."""
    if g.get("confirm") is not None or g.get("r42_outcome") is not None:
        return g.get("nvidia_meta"), g.get("confirm"), g.get("nvidia_plan"), g.get("r42_outcome"), "this run"
    e = g.get("earlier_r42") or {}
    if e.get("confirm") is not None or e.get("outcome") is not None:
        if _same_rows(e.get("meta"), g.get("nvidia_meta")):
            return e.get("meta"), e.get("confirm"), e.get("plan"), e.get("outcome"), "an earlier run (its files travelled)"
        return g.get("nvidia_meta"), None, g.get("nvidia_plan"), None, \
            "none: the files of an earlier run are for another list and are not used"
    return g.get("nvidia_meta"), None, g.get("nvidia_plan"), None, "none"


def verdicts(d, order, g):
    """One record per hit of the list, in the order of R4.3 and R4.4.
    R4.2 (plan section 4, third text; reports/36, M1): "no (hit, p) counts as held before R4.2 has the outcome (a)".
    The step R4.2 of a (hit, p) is what the comparison found ONLY when the recorded outcome of R4.2 is 'ran'
    (s6_core.r42_step); with any other outcome, or none, it is 'not decided' for every hit, and what the comparison
    found on the cases that did run is kept apart, as information ('r42_information')."""
    meta, confirm, nplan, oc, _src = r42_source(g)
    outcome = (oc or {}).get("outcome")
    r42v = SUM4.r42_lookup(meta, confirm, nplan)
    r43_items = dict((e["id"], e) for e in ((g.get("r43") or {}).get("items") or []))
    r44_items = (g.get("r44") or {}).get("items") or {}
    out = []
    for h in order:
        hid = K.hit_id(d, h)
        e43 = r43_items.get(hid) or {}
        r43 = e43.get("r43") or {"holds": None, "reason": "R4.3 did not run (no results)"}
        rev = e43.get("reevaluation")
        per = {}
        for q in K.PS_KEYS:
            if rev is not None:
                hit_q, hit_src = bool(((rev.get("per_p") or {}).get(q) or {}).get("hit")), "my copy, re-evaluated in rule 4"
            else:
                hit_q = bool((((h.get("per_p") or {}).get(q)) or {}).get("HIT"))
                hit_src = "the search's double-precision record (R4.3 did not re-evaluate this hit)"
            found42, why_found = r42v(str(h["basis"]), int(h["record"]), h["members"], q)
            v42, why42 = K.r42_step(outcome, found42, why_found)
            v44d = (r44_items.get(hid) or {}).get(q) or {"holds": None, "decided": False, "reason": "R4.4 did not run"}
            v44 = v44d.get("holds") if v44d.get("decided") else None
            v = C.verdict([(VERDICT_STEPS[0], hit_q), (VERDICT_STEPS[1], v42), (VERDICT_STEPS[2], r43.get("holds")),
                           (VERDICT_STEPS[3], v44)])
            v["verdict"] = WORD[v["verdict"]]
            v["steps"] = {"hit": hit_q, "R4.2": v42, "R4.3": r43.get("holds"), "R4.4": v44}
            v["notes"] = {"hit_from": hit_src, "R4.2": why42,
                          "R4.3": None if r43.get("holds") is not None else r43.get("reason"),
                          "R4.4": None if v44 is not None else v44d.get("reason")}
            # what the comparison says of this (hit, p), whatever the outcome of R4.2: information, never the step
            v["r42_information"] = {"confirmed_as_shipped": found42, "note": why_found,
                                    "is_the_step_r42": outcome == K.R42_RAN}
            got = [x for x in (v42, r43.get("holds"), v44) if x is not None]
            v["certificates_disagree"] = bool(got) and (True in got) and (False in got)
            a2 = v44d.get("a2") or {}
            v["a2_verdict"] = a2.get("verdict")
            v["a2"] = dict((k, a2.get(k)) for k in ("verdict", "scope", "w_min", "half_w_min", "W_right", "W_wrong",
                                                    "ratio_right", "n_events", "n_events_carrier", "reason", "error")
                           if k in a2) or None
            per[q] = v
        cert = [q for q in K.PS_KEYS if per[q]["verdict"] == "certified"]
        out.append({"id": hid, "distance": int(d), "basis": h["basis"], "record": int(h["record"]),
                    "family": h["family"], "n_faults": int(h["n_faults"]), "members": [int(m) for m in h["members"]],
                    "positions_on_path_1": h.get("positions_on_path_1"), "parent_record": h.get("parent_record"),
                    "per_p": per, "certified_at": cert, "certified": bool(cert), "r43_holds": r43.get("holds"),
                    "r43_min_margin_over_radius": r43.get("min_margin_over_radius"),
                    "r43_min_abs_centre": r43.get("min_abs_centre"), "r43_max_radius": r43.get("max_radius"),
                    "margin_f64": h.get("margin_f64"), "symptom_weight": h.get("symptom_weight"),
                    "residual_weight": h.get("residual_weight")})
    return out


def _first_words(text, n=6):
    return " ".join(str(text or "no reason given").split()[:n])


def stop_code(g, run_script_code=None):
    """(the code with which the session STOPPED or None, why, whether a hard check of R4.2 failed): 11 a failed hard
    check of R4.2 or stop rule 2; 15 the screen disagrees (the port check or the search); 13 a defect; otherwise the
    run script's own stop code when it gives one."""
    s, pc = g.get("search") or {}, g.get("port_check") or {}
    oc = (g.get("r42_outcome") or {}).get("outcome")
    if (g.get("confirm") or {}).get("hard") or oc == K.R42_HARD:
        return 11, "a hard check of R4.2 failed (NVIDIA's module against my copy)", True
    rule2 = bool(s.get("rule2_violated")) or bool(pc.get("zero_syndrome_gives_a_correction"))
    for b in (pc.get("bases") or {}).values():
        z = b.get("zero_syndrome_decisions_on") or {}
        if int(z.get("my_copy_f64") or 0) > 0 or (int(z.get("screen") or 0) > 0 and not int(b.get("non_finite_screen_logits") or 0)):
            rule2 = True
    if rule2:
        return 11, "stop rule 2: the zero syndrome gives a correction", False
    if s.get("exit_code") == 15 or g.get("screen_disagrees") or (pc and pc.get("limits_passed") is False):
        return 15, "the screen disagrees with my copy", False
    if g.get("rule4_defects") or g.get("defect") or s.get("exit_code") == 5 or (g.get("nvidia_plan") or {}).get("defect"):
        return 13, "a defect of a check or of a certificate module", False
    try:
        rc = int(run_script_code) if run_script_code not in (None, "") else None
    except (TypeError, ValueError):
        rc = None
    if rc in K.STOP_CODES:
        return rc, K.EXIT_TEXT.get(rc), False
    return None, None, False


def incomplete_reasons(g, n_list, r42_from):
    """What did not complete (plan section 6, exit code 14)."""
    out = []
    s = g.get("search")
    counted = sum(int(((g.get("ledger") or {}).get(k) or {}).get(K.U_SCREEN, 0) or 0) for k in ("by_use", "by_use_in_prior"))
    if not s:
        out.append("the search %s" % ("did not run" if not counted else
                                      "left no summary although the ledger counts %d screened candidates (killed before "
                                      "it wrote one): its hits are not known" % (counted,)))
        return out
    if not s.get("all_families_ended"):
        out.append("the search did not evaluate every family (%s)" % (s.get("cut") or s.get("stop_reason") or s.get("error")
                                                                      or "no reason recorded",))
    if s.get("exit_code") not in (0, 8):
        out.append("the search step ended with its exit code %s" % (s.get("exit_code"),))
    if g.get("hits_file") is None:
        out.append("the search wrote no hit file: whether there are hits is not known")
    if not isinstance(s.get("checks"), dict):
        out.append("the checks after the families did not run (%s)" % (s.get("checks"),))
    if n_list:
        oc = (r42_source(g)[3] or {}).get("outcome")
        if oc != K.R42_RAN:
            out.append("R4.2 is not decided (%s; its files: %s)" % (oc or "no outcome recorded", r42_from))
        for name in ("r43", "r44"):
            res = g.get(name)
            label = "R4.3" if name == "r43" else "R4.4"
            if not res:
                out.append("%s did not run" % (label,))
            elif not res.get("complete"):
                out.append("%s did not complete every hit of the list (%s)" % (label, res.get("cut") or "see its results"))
    return out


def r42_information(items):
    """{'held', 'not_held', 'not_compared'}: over the (hit, p) of the list, what the comparison with NVIDIA's module
    says of each (confirmed as shipped / not confirmed / not compared), whatever the outcome of R4.2.  When the
    outcome is not 'ran' this is information only (plan section 4, third text): it certifies nothing."""
    out = {"held": 0, "not_held": 0, "not_compared": 0}
    for it in items:
        for v in it["per_p"].values():
            f = (v.get("r42_information") or {}).get("confirmed_as_shipped")
            out["held" if f is True else ("not_held" if f is False else "not_compared")] += 1
    return out


def facts_for_readings(g, items, stopped):
    """The facts that s6_core.readings applies the sentences to, from the files alone."""
    s = g.get("search") or {}
    fams = {}
    for f, per in (s.get("families") or {}).items():
        any_b = next(iter(per.values()), {}) if per else {}
        fams[f] = {"size": any_b.get("size"), "kind": any_b.get("kind"), "population": any_b.get("population"),
                   "planned": any_b.get("planned"),
                   "bases": dict((b, dict((k, v.get(k)) for k in ("evaluated", "ended", "hits", "hits_p", "k_null",
                                                                  "interval"))) for b, v in per.items())}
    cert = []
    fail, und = collections.Counter(), collections.Counter()
    for it in items:
        if it["certified"]:
            cert.append({"id": it["id"], "size": it["n_faults"], "family": it["family"], "basis": it["basis"],
                         "ps": list(it["certified_at"]),
                         "a2": dict((q, it["per_p"][q].get("a2_verdict")) for q in it["certified_at"])})
        for q, v in it["per_p"].items():
            for st in v["failing_steps"]:
                fail["%s at p=%s" % (st.split(" (")[0], q)] += 1
            for st in v["undecided_steps"]:
                und["%s at p=%s" % (st.split(" (")[0], q)] += 1
    _meta, confirm, nplan, oc, _src = r42_source(g)
    bs = s.get("by_size") or {}
    inside = sum(int((r or {}).get("inside_margin") or 0) for r in (s.get("bases") or {}).values())
    alone = sum(int((r or {}).get("decided_by_the_screen_alone") or 0) for r in (s.get("bases") or {}).values())
    # the screen's own count of the candidates with a decision inside the margin (what sent them to double precision);
    # 'inside' above is the count by the stored margin (reports/36, m8: both are given, each named)
    screen_inside = ((s.get("screen_report") or {}).get("total") or {}).get("screen_decision_inside_the_margin")
    r42_ran = (oc or {}).get("outcome") == K.R42_RAN
    return {"stopped": stopped, "screen_inside_margin": screen_inside, "searched": bool(s) and g.get("hits_file") is not None and int(s.get("evaluated_total") or 0) > 0,
            "bases": list((s.get("bases") or {}).keys()) or list(K.BASES), "families": fams,
            "hits_total": int(s.get("hits_total") or 0), "hits_by_size": dict(bs.get("hits") or {}),
            "candidates": int(s.get("evaluated_total") or 0), "inside_margin": inside,
            "decided_by_the_screen_alone": alone, "certified": cert,
            "not_certified": {"failing_steps": dict(fail), "undecided_steps": dict(und)},
            "r42": {"outcome": (oc or {}).get("outcome"), "reasons": (oc or {}).get("reasons"),
                    "hits_compared": (confirm or {}).get("hits_examined"), "rows_per_basis": (nplan or {}).get("n_rows"),
                    "information": None if r42_ran else r42_information(items)},
            "pm_alone_fails_by_size": dict(bs.get("pm_fail") or {}), "both_fail_by_size": dict(bs.get("both") or {}),
            "screen_hits_not_reevaluated_by_size": dict(bs.get("screen_hit_not_reevaluated") or {})}


def summarize(out, args, d=K.D):
    """Writes session6_summary.json and SESSION6_SUMMARY.txt into out; returns (exit code, summary dict)."""
    g = gather(out, d)
    s = g.get("search") or {}
    _lists, order, beyond, beyond_size = list_of(g)
    items = verdicts(d, order, g)
    run_script_code = getattr(args, "stop_code", None)
    stopped, why_stopped, hard = stop_code(g, run_script_code)
    certified = [it for it in items if it["certified"]]
    hits_total = int(s.get("hits_total") or 0)
    r42_from = r42_source(g)[4]
    incomplete = incomplete_reasons(g, len(items), r42_from)
    facts = facts_for_readings(g, items, None if stopped is None else
                               {"code": stopped, "why": why_stopped, "hard_check_failed": hard})
    reading = K.readings(facts)
    if stopped is not None:
        code = stopped
    elif certified:
        code = K.EXIT_CERTIFIED
    elif incomplete:
        code = K.EXIT_INCOMPLETE
    else:
        code = K.EXIT_HITS if hits_total else K.EXIT_NO_HIT
    by_size = collections.Counter(it["n_faults"] for it in certified)
    fam_size = collections.Counter("%s, %d faults, basis %s" % (it["family"], it["n_faults"], it["basis"]) for it in certified)
    p_by_size = dict((k_, sorted(set(q for it in certified if it["n_faults"] == k_ for q in it["certified_at"]),
                                 key=K.PS_KEYS.index)) for k_ in sorted(by_size))
    und, fail, why = collections.Counter(), collections.Counter(), collections.Counter()
    a2_cert, a2_all = collections.Counter(), collections.Counter()
    disagree = []
    for it in items:
        for q, v in it["per_p"].items():
            for st in v["failing_steps"]:
                fail["%s at p=%s" % (st, q)] += 1
            for st in v["undecided_steps"]:
                und["%s at p=%s" % (st, q)] += 1
                key = st.split(" ")[0]
                why["%s: %s" % (key, _first_words((v["notes"] or {}).get(key)))] += 1
            if v["certificates_disagree"]:
                disagree.append({"id": it["id"], "p": q, "steps": v["steps"]})
            if v.get("a2_verdict") is not None:
                a2_all[str(v["a2_verdict"])] += 1
                if v["verdict"] == "certified":
                    a2_cert[str(v["a2_verdict"])] += 1
    led = g.get("ledger") or {}
    table = K.ledger_rows(led.get("by_use"), led.get("by_use_in_prior"), led.get("table")) if led else None
    apart = (g.get("passes") or {}).get("counts") or {}
    _meta, confirm, nplan, oc, _src = r42_source(g)
    S = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": K.PLAN_NAME,
         "status": getattr(args, "status", ""), "reason": getattr(args, "reason", ""),
         "mode": getattr(args, "mode", "") or "session",
         "rules_sha256": getattr(args, "rules_sha", ""), "plan_sha256": getattr(args, "plan_sha", ""),
         "plan_sha256_pinned_in_the_code": K.PLAN6_SHA256, "code_hash_of_src_and_vm": getattr(args, "code_hash", ""),
         "gpu": getattr(args, "gpu", ""), "minutes": getattr(args, "minutes", ""),
         "declared_earlier_runs": getattr(args, "declared", ""), "exit_code": code, "exit_meaning": K.EXIT_TEXT.get(code),
         "stopped_with": stopped, "why_stopped": why_stopped, "run_script_stop_code": run_script_code or None,
         "distance": int(d), "hits_total": hits_total, "hits_by_size": (s.get("by_size") or {}).get("hits"),
         "hits_on_the_list": len(items), "hits_beyond_the_list": beyond, "hits_beyond_the_list_by_size": beyond_size,
         "certified_failing_sets": len(certified),
         "certified_by_size": dict((int(k_), int(v)) for k_, v in by_size.items()),
         "certified_p_by_size": p_by_size, "certified_by_family_size_and_basis": dict(fam_size),
         "certified_at_both_p": sum(1 for it in certified if len(it["certified_at"]) == len(K.PS_KEYS)),
         "smallest_size_of_a_hit": min([int(k_) for k_, v in ((s.get("by_size") or {}).get("hits") or {}).items() if int(v) > 0]
                                       or [0]) or None,
         "smallest_size_of_a_certified_set": min(by_size) if by_size else None,
         "readings": reading, "incomplete": incomplete,
         "search": dict((k, s.get(k)) for k in (
             "exit_code", "finished", "all_families_ended", "cut", "stop_reason", "allowance_ended", "time_cut",
             "numbers_as_planned", "differences_from_plan", "resume", "start_plan", "evaluated_total",
             "evaluated_in_this_run", "families", "by_size", "list", "path1", "samples", "f64_allowance",
             "screen_report", "checks", "zero_syndrome", "timing", "world_timing", "seconds", "versions", "error",
             "weights_sha256", "checkpoint_fingerprint", "no_screen")),
         "bases": dict((b, dict((k, v) for k, v in (r or {}).items() if k != "per_family"))
                       for b, r in (s.get("bases") or {}).items()),
         "smallest_margin": {"of_a_candidate": dict((b, (r or {}).get("smallest_margin")) for b, r in (s.get("bases") or {}).items()),
                             "of_a_hit": dict((b, (r or {}).get("smallest_margin_of_a_hit")) for b, r in (s.get("bases") or {}).items())},
         "port_check": g.get("port_check"), "port_check_decision": g.get("port_check_decision"),
         "certificates_disagree": disagree, "failing_steps": dict(fail), "undecided_steps": dict(und),
         "not_decided_by_reason": dict(why),
         "not_decided_hits": sum(1 for it in items if not it["certified"]
                                 and any(v["verdict"] == "not decided" for v in it["per_p"].values())),
         "matcher_guarantee": {"of_certified_sets": dict(a2_cert), "of_every_decided_hit_and_p": dict(a2_all)},
         "r42": {"files_from": r42_from, "outcome": oc, "plan": nplan,
                 # plan section 4, third text: R4.2 counts as held for a (hit, p) only when its outcome is 'ran'; what
                 # the comparison found on the cases that did run is information
                 "counts_for_the_certificates": (oc or {}).get("outcome") == K.R42_RAN,
                 "comparison_information": r42_information(items),
                 "confirm": dict((k, (confirm or {}).get(k)) for k in (
                     "exit_code", "verdict", "hard", "incomplete", "errors", "flags", "hits_examined",
                     "hits_confirmed_as_shipped", "margin", "no_zero_row")),
                 "manifest": dict((k, (g.get("manifest") or {}).get(k)) for k in (
                     "device", "deployed_tier", "compiled_mode_confirmed", "exact_tier_complete", "nvidia_commit",
                     "no_zero_row", "shots_file_sha256", "problems"))},
         "r43": dict((k, v) for k, v in (g.get("r43") or {}).items() if k != "items"),
         "r43_starts": g.get("r43_starts"),
         "r44": dict((k, v) for k, v in (g.get("r44") or {}).items() if k != "items"),
         "ledger": led, "ledger_table": table,
         "ledger_planned": {"prior": K.PRIOR_S6, "session3": K.S3_FAST_TOTAL, "part_a": K.PART_A_COUNTED,
                            "part_b": K.PART_B_COUNTED, "planned_total": K.PLANNED_TOTAL, "reserve_1": K.RESERVE_1,
                            "reserve_2": K.RESERVE_2, "cap": K.RULE3_CAP},
         "passes_counted_apart": apart, "passes_counted_apart_sum": int(sum(int(v) for v in apart.values())),
         "inputs_check": g.get("inputs_check"),
         "defects": {"rule4": g.get("rule4_defects"), "search": g.get("defect"),
                     "screen_disagrees": g.get("screen_disagrees")},
         "hits_of_the_list": items}
    write_json(os.path.join(out, SUMMARY_JSON), S)
    text = render(S, args)
    with open(os.path.join(out, SUMMARY_TXT), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return code, S


def _js(o):
    return json.dumps(o, sort_keys=True, default=str)


def _dsum(dd):
    dd = dd or {}
    if not dd.get("n"):
        return "none"
    return "n %s, largest %.3g, 99.9%% %.3g, median %.3g" % (dd.get("n"), float(dd.get("largest") or 0.0),
                                                           float(dd.get("q999") or 0.0), float(dd.get("median") or 0.0))


def render(S, args):
    L = []
    add = L.append
    se = S.get("search") or {}
    add("IDEA A -- SESSION 6 SUMMARY (PLAN_SESION_6.md: the Fast model at d = 17, sets of five to eight faults on one "
        "minimum-weight logical path per basis; rule 4 on the hits of the list)")
    add("written (UTC): %s" % (S["written_utc"],))
    add("status       : %s" % (S["status"] or "?",))
    if S["reason"]:
        add("reason       : %s" % (S["reason"],))
    add("mode         : %s" % (S["mode"],))
    add("minutes used : %s; graphics card: %s" % (S["minutes"], S["gpu"]))
    add("REGLAS_DE_PARADA.md SHA-256: %s" % (S["rules_sha256"],))
    add("PLAN_SESION_6.md    SHA-256: %s (pinned in src/s6_core.py: %s)" % (S["plan_sha256"], S["plan_sha256_pinned_in_the_code"]))
    add("code: hash of src/ and vm/ %s" % (S["code_hash_of_src_and_vm"],))
    add("earlier runs of session 6 declared by the run script: %s" % (S["declared_earlier_runs"],))
    ic = S.get("inputs_check") or {}
    for k, v in sorted((ic.get("inputs_sha256") or {}).items()):
        add("input %s: SHA-256 %s" % (k, v))
    if ic:
        add("libraries: %s" % (_js(ic.get("versions")),))
    steps_tsv = getattr(args, "steps_tsv", None)
    if steps_tsv and os.path.isfile(steps_tsv):
        add("")
        add("STEPS AND TIMES (name, exit code, seconds; 124 = the step's time limit fired, 137 = killed after it, 125 = not "
            "started: the session cap; several rows 04_r43 = R4.3 started again inside its limit after its memory guard)")
        with open(steps_tsv, "r", encoding="utf-8") as f:
            for line in f:
                add("  " + line.rstrip("\n").replace("\t", "    "))
    add("")
    add("WHAT THE PLAN LETS THE RESULT SAY (section 5, read in advance; each sentence has its identifier and is applied "
        "mechanically; 'applies' / 'does not apply')")
    rd = S["readings"]
    if rd.get("not_decided"):
        add("  NOT DECIDED: %s" % (rd["not_decided"],))
    for sen in rd.get("sentences") or []:
        add("  %s %s [%s]: %s" % (sen["id"], sen["name"], "applies" if sen["applies"] else "does not apply", sen["text"]))
    add("  hits in all %s (by number of faults %s); on the list %s; beyond the list %s (by size %s); CERTIFIED FAILING "
        "SETS %s; smallest size of a hit: %s; of a certified set: %s"
        % (S["hits_total"], _js(S["hits_by_size"]), S["hits_on_the_list"], _js(S["hits_beyond_the_list"]),
           _js(S["hits_beyond_the_list_by_size"]), S["certified_failing_sets"], S["smallest_size_of_a_hit"],
           S["smallest_size_of_a_certified_set"]))
    if S["incomplete"]:
        add("INCOMPLETE: " + "; ".join(S["incomplete"]))
    add("")
    add("THE SEARCH AT d' = %s" % (S["distance"],))
    add("  exit code %s; ended %s; all families ended %s; cut: %s; nothing more is screened because: %s; cut by its time "
        "limit (not continued by a later run): %s; numbers as planned %s; start: %s; %s s"
        % (se.get("exit_code"), se.get("finished"), se.get("all_families_ended"), se.get("cut"), se.get("allowance_ended"),
           se.get("time_cut"), se.get("numbers_as_planned"), se.get("resume"), se.get("seconds")))
    if se.get("error"):
        add("  ERROR: %s" % (se["error"],))
    for b, p1 in sorted((se.get("path1") or {}).items()):
        add("  path 1 basis %s: %s; weight %s; computed again: %s; rounds of its detectors %s"
            % (b, p1.get("mechanisms"), p1.get("weight"), p1.get("comparison"), p1.get("rounds")))
    for b, r in sorted((S.get("bases") or {}).items()):
        add("  basis %s: circuits %s; %s mechanisms; %s candidates; hits %s; PyMatching alone fails %s (both fail %s); a "
            "decision inside the margin %s; decided by the screen alone %s"
            % (b, _js(r.get("circuit_sha256")), r.get("num_mechanisms"), r.get("evaluated"), r.get("hits_any_p"),
               r.get("pymatching_alone_fails_any_p"), r.get("both_fail_any_p"), r.get("inside_margin"),
               r.get("decided_by_the_screen_alone")))
    for f, per in (se.get("families") or {}).items():
        for b, fs in sorted((per or {}).items()):
            add("  family %s basis %s (%s, size %s): %s evaluated of %s (population %s; %s); hits at either p %s, per p %s; "
                "PyMatching alone fails %s, both fail %s; screen hits not re-evaluated %s; over completed batches %s%s%s"
                % (f, b, fs.get("kind"), fs.get("size"), fs.get("evaluated"), fs.get("planned"), fs.get("population"),
                   fs.get("end"), fs.get("hits"), _js(fs.get("hits_p")), fs.get("pymatching_alone_fails"),
                   fs.get("both_fail"), fs.get("screen_hits_not_reevaluated"),
                   _js(fs.get("hit_fraction_over_completed_batches")),
                   "" if fs.get("k_null") is None else "; no hit: at most %s failing subsets possible at 95 %%" % (fs["k_null"],),
                   "" if not fs.get("interval") else "; exact 95 %% interval (hypergeometric) %s" % (fs["interval"],)))
    bs = se.get("by_size") or {}
    add("  by number of faults: candidates %s; hits %s; PyMatching alone fails %s; both fail %s; screen hits not "
        "re-evaluated %s" % (_js(bs.get("candidates")), _js(bs.get("hits")), _js(bs.get("pm_fail")), _js(bs.get("both")),
                             _js(bs.get("screen_hit_not_reevaluated"))))
    add("  the samples: %s" % (_js(se.get("samples")),))
    add("  smallest margin (|logit| of a decision): %s" % (_js(S.get("smallest_margin")),))
    sc = se.get("screen_report") or {}
    tot = sc.get("total") or {}
    add("  screen: re-evaluated %s (screen hits %s, inside the margin %s, the 1 %% sample %s); screened, not re-evaluated "
        "%s; allowance %s" % (tot.get("reevaluated"), tot.get("screen_hit"), tot.get("screen_decision_inside_the_margin"),
                             tot.get("sample_1_percent"), _js(sc.get("screened_not_reevaluated")), _js(se.get("f64_allowance"))))
    add("      Delta_near (limit 1e-3): %s; Delta_all (limit 0.01): %s" % (_dsum(sc.get("delta_near")), _dsum(sc.get("delta_all"))))
    pc = S.get("port_check") or {}
    add("  port check: %s" % (("not made in this start: %s" % (_js(S.get("port_check_decision")),)) if not pc else
                              "passed %s; %s" % (pc.get("passed"), "; ".join(
                                  "basis %s: %s inputs, Delta_near largest %s, Delta_all largest %s, %s violating a limit"
                                  % (b, v.get("inputs"), (v.get("delta_near") or {}).get("largest"),
                                     (v.get("delta_all") or {}).get("largest"), v.get("inputs_violating_a_limit"))
                                  for b, v in sorted((pc.get("bases") or {}).items())))))
    ch = se.get("checks")
    add("  checks after the families (subsets of path 1 of the stated size, all of A5 and A6, no index drawn twice, R7 "
        "from hits of A8; two paths on 200 per basis and on every hit of the list): %s"
        % (_js(dict((b, {"plan_checks": (c.get("plan_checks") or {}).get("passed"),
                         "two_paths": dict((kk, vv) for kk, vv in (c.get("two_paths") or {}).items() if kk != "hit_records_checked")})
                    for b, c in ch.items())) if isinstance(ch, dict) else ch,))
    if se.get("timing"):
        add("  the search's parts (s): %s" % (_js(dict((k, round(float(v), 1)) for k, v in se["timing"].items())),))
    add("")
    add("RULE 4 (plan section 4): R4.2, then R4.3 and R4.4 by number of faults, 25 from X then 25 from Z in turn")
    r42 = S.get("r42") or {}
    cf, npl, oc = r42.get("confirm") or {}, r42.get("plan") or {}, r42.get("outcome") or {}
    add("  R4.2 (files from: %s): outcome: %s%s; rows %s per basis (%s), reserved in the ledger before the dump: %s%s; "
        "comparison: exit code %s; %s; confirmed as shipped %s of %s"
        % (r42.get("files_from"), oc.get("outcome"), "" if not oc.get("reasons") else " (%s)" % ("; ".join(oc["reasons"]),),
           npl.get("n_rows"), npl.get("bases"), npl.get("ledger_reserved"),
           "" if not npl.get("repeat_r42") else " (THE REPEAT OF R4.2)", cf.get("exit_code"), cf.get("verdict"),
           cf.get("hits_confirmed_as_shipped"), cf.get("hits_examined")))
    ci = r42.get("comparison_information") or {}
    if not r42.get("counts_for_the_certificates") and (ci.get("held") or ci.get("not_held")):
        add("        R4.2 is 'not decided' for EVERY hit of the list (plan section 4: an incomplete run of NVIDIA's code "
            "certifies nothing; no (hit, p) counts as held).  Information only, on the cases that did run: the comparison "
            "confirmed %s (hit, p) as shipped, did not confirm %s; %s (hit, p) were not compared"
            % (ci.get("held"), ci.get("not_held"), ci.get("not_compared")))
    for t in (cf.get("hard") or [])[:20]:
        add("        HARD (a failed hard check: a defect, the session stops): %s" % (t,))
    for t in (cf.get("incomplete") or [])[:6]:
        add("        incomplete: %s" % (t,))
    r43, r44 = S.get("r43") or {}, S.get("r44") or {}
    be = r43.get("backend") or {}
    add("  R4.3: %s hits; certified %s, failed %s, not decided %s (not reached %s, no pass left %s); certificates made "
        "again %s; %.0f s of certificates of the %s min; by number of faults %s; seconds per certificate %s%s"
        % (r43.get("n_hits"), r43.get("certified"), r43.get("failed"), r43.get("not_decided"), r43.get("not_reached"),
           r43.get("no_pass_left"), r43.get("certificates_made_again"), float(r43.get("certificate_seconds") or 0.0),
           r43.get("budget_min"), _js(r43.get("by_number_of_faults")), _js(r43.get("seconds_per_certificate")),
           "" if not r43.get("cut") else "; CUT: %s" % (r43["cut"],)))
    add("        rigorous library: %s %s; gmpy2 pinned %s (installed version is the pin: %s); the fallback: %s; starts of "
        "the step (memory guard): %s" % (be.get("name"), be.get("version"), be.get("gmpy2_pin"),
                                         be.get("gmpy2_is_the_pinned_version"), be.get("fallback"),
                                         len((S.get("r43_starts") or {}).get("starts") or [])))
    add("  R4.4: max events %s; %s (hit, p): holds %s, does not hold %s, not decided %s (more events %s, not reached %s)%s"
        % (r44.get("max_events"), r44.get("n_hit_p"), r44.get("holds"), r44.get("does_not_hold"), r44.get("not_decided"),
           r44.get("not_decided_more_events"), r44.get("not_reached"), "" if not r44.get("cut") else "; CUT: %s" % (r44["cut"],)))
    a2 = r44.get("a2") or {}
    add("  the matcher's guarantee W_min/2, after R4.4's certificates (%s): verdicts %s; not reached inside R4.4's limit: "
        "%s; errors: %s; of the certified (set, p): %s"
        % (a2.get("backend"), _js(a2.get("verdicts")), a2.get("not_reached"), a2.get("errors"),
           _js((S.get("matcher_guarantee") or {}).get("of_certified_sets"))))
    for k, v in sorted((a2.get("per_graph") or {}).items()):
        add("        %s: W_min %s (%s edges); components joining X and Z detectors %s; restricted weights %s"
            % (k, v.get("w_min"), v.get("w_min_edges"), v.get("components_joining_X_and_Z_detectors"), v.get("restricted_weights")))
    add("  CERTIFIED %s (at both p %s): by number of faults %s (p: %s); by family, size and basis %s"
        % (S["certified_failing_sets"], S["certified_at_both_p"], _js(S["certified_by_size"]),
           _js(S["certified_p_by_size"]), _js(S["certified_by_family_size_and_basis"])))
    add("  the certificates disagree on %d (hit, p)%s" % (len(S["certificates_disagree"]),
                                                           "" if not S["certificates_disagree"] else
                                                           ": " + _js(S["certificates_disagree"][:10])))
    add("  not decided: %s hits; steps not decided %s; by reason %s; failing steps %s"
        % (S["not_decided_hits"], _js(S["undecided_steps"]), _js(S["not_decided_by_reason"]), _js(S["failing_steps"])))
    for it in (S.get("hits_of_the_list") or [])[:60]:
        add("    %s %s family %s, %d faults, members %s%s: %s" % (
            it["id"], "CERTIFIED at %s" % (",".join(it["certified_at"]),) if it["certified"] else "", it["family"],
            it["n_faults"], it["members"],
            "" if it.get("parent_record") is None else " (from the A8 hit of record %s)" % (it["parent_record"],),
            "; ".join("p=%s %s%s%s" % (q, v["verdict"], (" (%s)" % ", ".join(v["failing_steps"] or v["undecided_steps"]))
                                       if v["verdict"] != "certified" else "",
                                       "" if v.get("a2_verdict") is None else " [right class %s W_min/2]" % (v["a2_verdict"],))
                      for q, v in sorted(it["per_p"].items()))))
    add("")
    add("RULE 3 LEDGER OF THE FAST MODEL (cap 500,000; every forward pass of my copy and NVIDIA's rows on the hits)")
    led, lp, tb = S.get("ledger") or {}, S["ledger_planned"], S.get("ledger_table") or {}
    if led:
        add("  prior %s (session 3: %s; session 5, part A: %s; part B: %s; earlier runs of session 6: %s) + started in this "
            "run %s = %s of %s"
            % (led.get("prior_evaluations"), lp["session3"], lp["part_a"], lp["part_b"],
               int(led.get("prior_evaluations") or 0) - lp["prior"], led.get("evaluations_started"),
               tb.get("total_of_rule_3"), tb.get("cap")))
        add("  session 6 counted %s: ordinary passes %s of the %s planned (guard of every run but the repeat of R4.2); the "
            "repeat of R4.2 %s (its guard: %s for the session); the rows of the port check and of the search hold %s of %s"
            % (tb.get("counted_by_the_session"), tb.get("ordinary_passes"), tb.get("ordinary_guard"),
               tb.get("repeat_r42_passes"), tb.get("repeat_guard"), tb.get("search_side_counted"), tb.get("search_side_rows")))
        add("  THE FINAL SPLIT OF THE RESERVES (the one that counts, plan section 4; the record of the repeat of R4.2 below "
            "gives the split at the moment its rows were reserved): above the planned total: %s; drawn from reserve 1 "
            "(%s): %s; from reserve 2 (%s): %s%s"
            % (tb.get("above_planned"), lp["reserve_1"], tb.get("reserve_1_used"), lp["reserve_2"], tb.get("reserve_2_used"),
               "" if not tb.get("reserve_2_touched") else
               "  -- RESERVE 2 WAS TOUCHED: the deposit's script is not run at its third level on any set of session 5, "
               "part B, or of this session, and the paper says so (plan section 2)"))
        for row in tb.get("rows") or []:
            if row["planned"] or row["this_run"] or row["earlier_runs"]:
                add("    %-90s planned %6s; this run %6s; earlier runs %6s%s"
                    % (row["use"][:90], row["planned"], row["this_run"], row["earlier_runs"],
                       "" if not row["beyond_this_row"] else "; beyond this row %s" % (row["beyond_this_row"],)))
        add("  records kept in the ledger (R4.2; the one further run): %s" % (_js(dict((k, v) for k, v in (led.get("records") or {}).items())),))
    else:
        add("  no ledger was written (the session stopped before its input checks)")
    add("  counted apart (stop rule 2, confirm_hits.py's own pass, what NVIDIA's records say ran): %s; their sum: %s; "
        "with the ledger's %s: %s"
        % (_js(S.get("passes_counted_apart")), S.get("passes_counted_apart_sum"), tb.get("counted_by_the_session"),
           (S.get("passes_counted_apart_sum") or 0) + int(tb.get("counted_by_the_session") or 0)))
    add("")
    add("FLAGS")
    flags = []
    fpath = getattr(args, "flags", None)
    if fpath and os.path.isfile(fpath):
        with open(fpath, "r", encoding="utf-8") as f:
            flags = [ln.rstrip("\n") for ln in f if ln.strip()]
    for ln in flags:
        add("  " + ln)
    if not flags:
        add("  (none)")
    add("")
    add("Exit code of this summary: %s (%s).  0 no hit; 20 hits, none certified; 21 a certified failing set; 14 something "
        "incomplete; 10 stopped early; 11 rule 1 or 2; 13 a defect; 15 the screen disagrees with my copy"
        % (S["exit_code"], S["exit_meaning"]))
    add("Nothing was shut down or deleted by the session.  Nothing was published.")
    return "\n".join(L) + "\n"
