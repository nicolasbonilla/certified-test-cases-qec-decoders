#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5b_summary.py -- the end of PART B of session 5 (PLAN_SESION_5.md sections 4 and 5, written 2026-11-21 before
anything of it ran).  It reads only files and evaluates nothing (no network, no matcher; A2 was computed inside the
R4.4 step): R4.2 from confirm_hits.py's summary of each distance, R4.3 and R4.4 (with A2) from s5b_rule4.py's results,
the verdict per (hit of the list, p), every item of plan section 5 per distance, and the sentences that section 5
fixes in advance, evaluated mechanically (s5b_core.readings).  Writes session5b_summary.json and SESSION5B_SUMMARY.txt.

  a hit of the list is a CERTIFIED FAILING SET at p (plan section 4) iff, at p: it is a hit in my copy in double
      precision (the re-evaluation of rule 4; the search's double-precision record when R4.3 did not reach it), R4.2
      holds (confirmed as shipped by NVIDIA's module: all four as-shipped runs), R4.3 holds (rigorous certificate) and
      R4.4 holds (decided).  Verdicts per (hit, p): 'certified', 'not certified' (with the failing steps), 'not decided'
      (with the steps not decided).  A hit beyond the list (after the first 300 of its basis and distance) gets no
      certificate: it is counted.
  NOTHING IS CONCLUDED WHEN THE SESSION STOPPED: with a stop code (11 a real difference on NVIDIA's module -- a failed
      hard check of R4.2 -- or stop rule 2; 15 the screen disagrees; 13 a defect; or the code the run script stopped
      with), no sentence of section 5 is evaluated ('NOT DECIDED').
  exit code: 11, 15, 13 or the run script's stop code; 21 at least one certified failing set; 20 hits, none
      certified; 14 no hit known but a search did not end or wrote no hit file; 0 every search ended and found no hit.
"""
from __future__ import annotations

import collections
import json
import os
import time

import s3_common as C
import s4_summary as SUM4
import s5b_core as K
from _util import read_json, write_json

SUMMARY_JSON, SUMMARY_TXT = "session5b_summary.json", "SESSION5B_SUMMARY.txt"
LEDGER_NAME, PASSES_NAME = "s5b_rule3_ledger_fast.json", "s5b_passes_counted_apart.json"
RULE4_DIR = "rule4"
EXIT_TEXT = {0: "every search ended and found no hit", 20: "hits, none certified",
             21: "AT LEAST ONE CERTIFIED FAILING SET (R4.2, R4.3 and R4.4 hold at the same p)",
             14: "incomplete: no hit is known, but a search did not end or wrote no hit file",
             11: "a real difference on NVIDIA's module (a hard check of R4.2) or stop rule 2: everything stops",
             13: "a defect of a check or of a certificate module", 15: "the 32-bit screen disagrees with my copy",
             10: "stopped early (a refused start, a failed self-check, a port check or a search could not run)"}
STOP_CODES = (10, 11, 13, 15)
VERDICT_STEPS = ("a hit at this p in my copy (double precision)", "R4.2 (NVIDIA's module as shipped)", "R4.3", "R4.4")
WORD = {"demonstrated": "certified", "not demonstrated": "not certified", "not decided": "not decided"}


def _load(path):
    try:
        return read_json(path)
    except Exception:
        return None


def search_dir(out, d):
    return os.path.join(out, "search_d%d" % (int(d),))          # search5.search_dir (not imported: no torch here)


def tag_of(d):
    return "s5b_fast_d%d" % (int(d),)


def gather(out):
    """Every file the summary reads (None when absent)."""
    g = {"distances": {}, "ledger": _load(os.path.join(out, LEDGER_NAME)),
         "passes": _load(os.path.join(out, PASSES_NAME)), "inputs_check": _load(os.path.join(out, "inputs_check.json")),
         "r43": _load(os.path.join(out, RULE4_DIR, "r43_results.json")),
         "r44": _load(os.path.join(out, RULE4_DIR, "r44_results.json")),
         "r43_starts": _load(os.path.join(out, RULE4_DIR, "r43_starts.json")),
         "rule4_defects": [x for x in (_load(os.path.join(out, RULE4_DIR, "DEFECT_r43.json")),
                                       _load(os.path.join(out, RULE4_DIR, "DEFECT_r44.json"))) if x]}
    for d in K.DISTANCES:
        sd, tag, nd = search_dir(out, d), tag_of(d), os.path.join(out, "nvidia_d%d" % (d,))
        g["distances"][d] = {
            "search": _load(os.path.join(sd, "%s_summary.json" % (tag,))),
            "hits_file": _load(os.path.join(sd, "%s_hits.json" % (tag,))),
            "list_file": _load(os.path.join(sd, "%s_list.json" % (tag,))),
            "pm_fail": _load(os.path.join(sd, "%s_pm_fail.json" % (tag,))),
            "nvidia_meta": _load(os.path.join(sd, "%s_hits_for_nvidia.json" % (tag,))),
            "defect": _load(os.path.join(sd, "%s_DEFECT.json" % (tag,))),
            "screen_disagrees": _load(os.path.join(sd, "%s_SCREEN_DISAGREES.json" % (tag,))),
            "port_check": _load(os.path.join(out, "port_check_d%d.json" % (d,))),
            "nvidia_plan": _load(os.path.join(nd, "nvidia_plan.json")),
            "manifest": _load(os.path.join(nd, "ref_nvidia", "MANIFEST.json")),
            "confirm": _load(os.path.join(nd, "confirm_nvidia", "confirm_summary.json"))}
    return g


def list_of(gd):
    """(the list of one distance in the order of the list, hits beyond the list per basis)."""
    lf = gd.get("list_file") or {}
    per = lf.get("per_basis") or {}
    lst, _b = K.distance_list(dict((b, list(per.get(b) or [])) for b in K.BASES), K.LIST_LIMIT)
    return lst, dict((b, int((lf.get("hits_beyond_the_list") or {}).get(b) or 0)) for b in K.BASES)


def verdicts(d, lst, gd, r43_items, r44_items):
    """One record per hit of the list of distance d, in the order of the list."""
    r42v = SUM4.r42_lookup(gd.get("nvidia_meta"), gd.get("confirm"), gd.get("nvidia_plan"))
    out = []
    for h in lst:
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
                hit_src = "the search's double-precision record (R4.3 did not reach this hit)"
            v42, why42 = r42v(str(h["basis"]), int(h["record"]), h["members"], q)
            v44d = (r44_items.get(hid) or {}).get(q) or {"holds": None, "decided": False, "reason": "R4.4 did not run"}
            v44 = v44d.get("holds") if v44d.get("decided") else None
            v = C.verdict([(VERDICT_STEPS[0], hit_q), (VERDICT_STEPS[1], v42), (VERDICT_STEPS[2], r43.get("holds")),
                           (VERDICT_STEPS[3], v44)])
            v["verdict"] = WORD[v["verdict"]]
            v["steps"] = {"hit": hit_q, "R4.2": v42, "R4.3": r43.get("holds"), "R4.4": v44}
            v["notes"] = {"hit_from": hit_src, "R4.2": why42,
                          "R4.3": None if r43.get("holds") is not None else r43.get("reason"),
                          "R4.4": None if v44 is not None else v44d.get("reason")}
            got = [x for x in (v42, r43.get("holds"), v44) if x is not None]
            v["certificates_disagree"] = bool(got) and (True in got) and (False in got)
            v["a2"] = v44d.get("a2")
            per[q] = v
        cert = [q for q in K.PS_KEYS if per[q]["verdict"] == "certified"]
        item = {"id": hid, "distance": int(d), "basis": h["basis"], "record": int(h["record"]), "family": h["family"],
                "n_faults": int(h["n_faults"]), "members": [int(m) for m in h["members"]], "per_p": per,
                "certified_at": cert, "certified": bool(cert), "r43_holds": r43.get("holds"),
                "r43_min_margin_over_radius": r43.get("min_margin_over_radius"), "r43_min_abs_centre": r43.get("min_abs_centre"),
                "r43_max_radius": r43.get("max_radius"), "margin_f64": h.get("margin_f64"),
                "symptom_weight": h.get("symptom_weight"), "residual_weight": h.get("residual_weight")}
        for k in ("case", "placement", "boundary_distance"):
            if h.get(k) is not None:
                item[k] = h[k]
        out.append(item)
    return out


def _first_words(text, n=6):
    return " ".join(str(text or "no reason given").split()[:n])


def distance_report(d, gd, items, beyond, ledger=None):
    """Plan section 5 for one distance.  ledger: the ledger's dict (review round 1, m4: a search killed before it
    wrote its summary still screened what the ledger counted for it; it is then not 'never searched')."""
    s = gd.get("search") or {}
    counted = sum(int(((ledger or {}).get(k) or {}).get("search_screen_d%d" % (int(d),), 0) or 0)
                  for k in ("by_use", "by_use_in_prior"))
    bases = s.get("bases") or {}
    cert = [it for it in items if it["certified"]]
    by_size = collections.Counter(it["n_faults"] for it in cert)
    p_by_size = dict((k, sorted(set(q for it in cert if it["n_faults"] == k for q in it["certified_at"]),
                                key=K.PS_KEYS.index)) for k in sorted(by_size))
    fam_size = collections.Counter("%s, %d faults" % (K.FAM_TEXT[it["family"]], it["n_faults"]) for it in cert)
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
            a2 = v.get("a2") or {}
            if a2:
                a2_all[str(a2.get("verdict"))] += 1
                if v["verdict"] == "certified":
                    a2_cert[str(a2.get("verdict"))] += 1
    hits_total = s.get("hits_total")
    r = {"distance": int(d), "searched": (bool(s) and int(s.get("evaluated_total") or 0) > 0) or counted > 0,
         "candidates_counted_in_the_ledger": int(counted),
         "search_exit_code": s.get("exit_code"), "search_ended": bool(s.get("finished")) and s.get("exit_code") in (0, 8),
         "cut": s.get("cut"), "stop_reason": s.get("stop_reason"), "allowance_ended": s.get("allowance_ended"),
         "time_cut": s.get("time_cut"),
         "numbers_as_planned": s.get("numbers_as_planned"), "resume": s.get("resume"), "seeds": s.get("seeds"),
         "candidates": int(s.get("evaluated_total") or 0),
         "candidates_per_family_basis_weight": dict((b, dict((f, ((bases.get(b) or {}).get("per_family") or {}).get(f, {}).get("by_weight"))
                                                             for f in K.FAMILIES)) for b in K.BASES),
         "families": s.get("families"),
         "hits": int(hits_total or 0),
         "hits_known": gd.get("hits_file") is not None or (not s and counted == 0),
         "hits_per_family_basis_weight": dict((b, dict((f, ((bases.get(b) or {}).get("per_family") or {}).get(f, {}).get("hits_by_weight"))
                                                       for f in K.FAMILIES)) for b in K.BASES),
         "hits_on_the_list": len(items), "hits_beyond_the_list": beyond,
         "certified": len(cert), "certified_by_size": dict((int(k), int(v)) for k, v in by_size.items()),
         "certified_p_by_size": p_by_size, "certified_by_family_and_weight": dict(fam_size),
         "certified_at_both_p": sum(1 for it in cert if len(it["certified_at"]) == len(K.PS_KEYS)),
         "smallest_weight_of_a_certified_set": min(by_size) if by_size else None,
         "hit_fraction_by_weight_over_completed_batches": dict(
             (f, dict((b, ((bases.get(b) or {}).get("per_family") or {}).get(f, {}).get("hit_fraction_by_weight_over_completed_batches"))
                      for b in K.BASES)) for f in ("A", "D")),
         "d_by_time_shift": dict((b, ((bases.get(b) or {}).get("per_family") or {}).get("D", {}).get("by_time_shift")) for b in K.BASES),
         "d_by_distance_from_the_nearest_boundary": dict(
             (b, ((bases.get(b) or {}).get("per_family") or {}).get("D", {}).get("by_distance_from_the_nearest_boundary")) for b in K.BASES),
         "smallest_margin": {"of_a_candidate": dict((b, (bases.get(b) or {}).get("smallest_margin")) for b in K.BASES),
                             "of_a_hit": dict((b, (bases.get(b) or {}).get("smallest_margin_of_a_hit")) for b in K.BASES),
                             "r43_smallest_abs_centre_of_a_certified_set": min(
                                 [it["r43_min_abs_centre"] for it in cert if it.get("r43_min_abs_centre") is not None] or [None],
                                 key=lambda x: float("inf") if x is None else x),
                             "r43_smallest_margin_over_radius_of_a_certified_set": min(
                                 [it["r43_min_margin_over_radius"] for it in cert if it.get("r43_min_margin_over_radius") is not None]
                                 or [None], key=lambda x: float("inf") if x is None else x)},
         "certificates_disagree": disagree, "failing_steps": dict(fail), "undecided_steps": dict(und),
         "not_decided_by_reason": dict(why),
         "not_decided_hits": sum(1 for it in items if not it["certified"]
                                 and any(v["verdict"] == "not decided" for v in it["per_p"].values())),
         "a2": {"of_certified_sets": dict(a2_cert), "of_every_decided_hit_and_p": dict(a2_all)},
         "pymatching_alone_fails": dict((b, (bases.get(b) or {}).get("pymatching_alone_fails_any_p")) for b in K.BASES),
         "both_fail": dict((b, (bases.get(b) or {}).get("both_fail_any_p")) for b in K.BASES),
         "pm_fail_file_candidates": ((gd.get("pm_fail") or {}).get("per_basis")),
         "screen_report": s.get("screen_report"), "f64_allowance": s.get("f64_allowance"), "checks": s.get("checks"),
         "zero_syndrome": s.get("zero_syndrome"), "port_check": gd.get("port_check"), "timing": s.get("timing"),
         "world": s.get("world"), "path_finder": s.get("path_finder"), "seconds": s.get("seconds"),
         "circuit_sha256": dict((b, (bases.get(b) or {}).get("circuit_sha256")) for b in K.BASES),
         "num_mechanisms": dict((b, (bases.get(b) or {}).get("num_mechanisms")) for b in K.BASES),
         "nvidia_ran": gd.get("confirm") is not None, "nvidia_plan": gd.get("nvidia_plan"),
         "nvidia_confirm": dict((k, (gd.get("confirm") or {}).get(k)) for k in (
             "exit_code", "verdict", "hard", "incomplete", "errors", "flags", "hits_examined",
             "hits_confirmed_as_shipped", "margin", "no_zero_row")),
         "nvidia_manifest": dict((k, (gd.get("manifest") or {}).get(k)) for k in (
             "device", "deployed_tier", "compiled_mode_confirmed", "exact_tier_complete", "nvidia_commit", "no_zero_row",
             "shots_file_sha256", "problems")),
         "error": s.get("error")}
    return r


def stop_code(g, run_script_code=None):
    """The code with which the session STOPPED, or None: 11 a failed hard check of R4.2 or stop rule 2; 15 the screen
    disagrees (a port check or a search); 13 a defect; otherwise the run script's own stop code when it gives one."""
    ds = g["distances"].values()
    if any((gd.get("confirm") or {}).get("hard") for gd in ds):
        return 11

    def rule2(pc):
        for b in ((pc or {}).get("bases") or {}).values():
            z = b.get("zero_syndrome_decisions_on") or {}
            if int(z.get("my_copy_f64") or 0) > 0:
                return True
            if int(z.get("screen") or 0) > 0 and not int(b.get("non_finite_screen_logits") or 0):
                return True
        return False

    if any((gd.get("search") or {}).get("rule2_violated") or rule2(gd.get("port_check")) for gd in ds):
        return 11
    if any((gd.get("search") or {}).get("exit_code") == 15 or gd.get("screen_disagrees")
           or (gd.get("port_check") is not None and gd["port_check"].get("passed") is False) for gd in ds):
        return 15
    if g["rule4_defects"] or any(gd.get("defect") or (gd.get("search") or {}).get("exit_code") == 5
                                 or (gd.get("nvidia_plan") or {}).get("defect") for gd in ds):
        return 13
    try:
        rc = int(run_script_code) if run_script_code not in (None, "") else None
    except (TypeError, ValueError):
        rc = None
    return rc if rc in STOP_CODES else None


def incomplete_reasons(g, reports):
    out = []
    for d in K.DISTANCES:
        gd, r = g["distances"][d], reports[d]
        s = gd.get("search")
        if not gd.get("port_check"):
            out.append("d' = %d: the port check did not run" % (d,))
        if not s:
            out.append("d' = %d: the search %s" % (d, "did not run" if not r["candidates_counted_in_the_ledger"] else
                                                 "left no summary although the ledger counts %d screened candidates for it "
                                                 "(killed before it wrote one): its hits are not known"
                                                 % (r["candidates_counted_in_the_ledger"],)))
            continue
        if not r["search_ended"]:
            out.append("d' = %d: the search did not end (%s)" % (d, s.get("stop_reason") or s.get("error") or "no exit code"))
        elif r["cut"]:
            out.append("d' = %d: the search was cut (%s): counted and said" % (d, r["cut"]))
        if gd.get("hits_file") is None and (s.get("families") or s.get("evaluated_total")):
            out.append("d' = %d: the search wrote no hit file: whether there are hits is not known" % (d,))
        if not isinstance(s.get("checks"), dict):
            out.append("d' = %d: the checks after the search did not run (%s)" % (d, s.get("checks")))
        if r["hits_on_the_list"]:
            if not gd.get("confirm"):
                out.append("d' = %d: R4.2: NVIDIA's module did not run on the hits, or its comparison wrote no summary" % (d,))
            elif gd["confirm"].get("incomplete") or gd["confirm"].get("errors"):
                out.append("d' = %d: R4.2: the comparison with NVIDIA's module is incomplete" % (d,))
    n_list = sum(reports[d]["hits_on_the_list"] for d in K.DISTANCES)
    if n_list:
        for name in ("r43", "r44"):
            res = g.get(name)
            if not res:
                out.append("%s did not run" % (name.upper().replace("R4", "R4."),))
            elif not res.get("complete"):
                out.append("%s did not reach every hit of the list (%s)" % (name.upper().replace("R4", "R4."), res.get("cut")))
    return out


def summarize(out, args):
    """Writes session5b_summary.json and SESSION5B_SUMMARY.txt into out; returns (exit code, summary dict)."""
    g = gather(out)
    r43_items = dict((e["id"], e) for e in ((g["r43"] or {}).get("items") or []))
    r44_items = (g["r44"] or {}).get("items") or {}
    reports, all_items = {}, []
    for d in K.DISTANCES:
        lst, beyond = list_of(g["distances"][d])
        items = verdicts(d, lst, g["distances"][d], r43_items, r44_items)
        reports[d] = distance_report(d, g["distances"][d], items, beyond, g["ledger"])
        reports[d]["hits_of_the_list"] = items
        all_items.extend(items)
    run_script_code = getattr(args, "stop_code", None)
    stopped = stop_code(g, run_script_code)
    certified = [it for it in all_items if it["certified"]]
    hits_total = sum(reports[d]["hits"] for d in K.DISTANCES)
    incomplete = incomplete_reasons(g, reports)
    unknown = any((not reports[d]["search_ended"]) or (not reports[d]["hits_known"]) for d in K.DISTANCES)
    if stopped is not None:
        code = stopped
        reading = {"not_decided": "the session stopped (exit %d: %s): no sentence of PLAN_SESION_5.md section 5 is "
                                  "evaluated" % (stopped, EXIT_TEXT.get(stopped, "stopped"))}
    else:
        code = 21 if certified else (20 if hits_total else (14 if unknown else 0))
        reading = K.readings(reports)
    led = g["ledger"] or {}
    S = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": K.PLAN_NAME + " (part B)",
         "status": getattr(args, "status", ""), "reason": getattr(args, "reason", ""),
         "rules_sha256": getattr(args, "rules_sha", ""), "plan_sha256": getattr(args, "plan_sha", ""),
         "plan_sha256_pinned_in_the_code": K.PLAN5_SHA256, "code_hash_of_src_and_vm": getattr(args, "code_hash", ""),
         "gpu": getattr(args, "gpu", ""), "minutes": getattr(args, "minutes", ""),
         "declared_earlier_runs": getattr(args, "declared", ""), "exit_code": code, "exit_meaning": EXIT_TEXT.get(code),
         "stopped_with": stopped, "run_script_stop_code": run_script_code or None,
         "hits_total": hits_total, "hits_on_the_list": len(all_items), "certified_failing_sets": len(certified),
         "smallest_weight_of_a_certified_set": min([it["n_faults"] for it in certified]) if certified else None,
         "readings": reading, "incomplete": incomplete, "per_distance": dict((str(d), reports[d]) for d in K.DISTANCES),
         "ledger": led, "ledger_table": K.by_use_table(led.get("by_use"), led.get("by_use_in_prior")) if led else None,
         "ledger_planned": {"prior_of_part_b": K.PRIOR_B, "session3": K.S3_FAST_TOTAL, "part_a_reserved": K.PART_A_RESERVED,
                            "planned_total": K.PLANNED_TOTAL, "planned_part_b": K.planned_part_b(),
                            "not_planned": K.NOT_PLANNED, "cap": K.RULE3_CAP, "planned_use": [list(r) for r in K.PLANNED_USE]},
         "passes_counted_apart": (g["passes"] or {}).get("counts"), "inputs_check": g["inputs_check"],
         "r43": dict((k, v) for k, v in (g["r43"] or {}).items() if k != "items"),
         "r43_starts": g["r43_starts"],
         "r44": dict((k, v) for k, v in (g["r44"] or {}).items() if k != "items"),
         "defects": {"rule4": g["rule4_defects"],
                     "searches": dict((str(d), g["distances"][d].get("defect")) for d in K.DISTANCES),
                     "screen_disagrees": dict((str(d), g["distances"][d].get("screen_disagrees")) for d in K.DISTANCES)}}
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
    add("IDEA A -- SESSION 5, PART B SUMMARY (PLAN_SESION_5.md sections 2-7: the Fast model's search at d' = 13, 17, 21; "
        "rule 4 on the hits of the list)")
    add("written (UTC): %s" % (S["written_utc"],))
    add("status       : %s" % (S["status"] or "?",))
    if S["reason"]:
        add("reason       : %s" % (S["reason"],))
    add("minutes used : %s; graphics card: %s" % (S["minutes"], S["gpu"]))
    add("REGLAS_DE_PARADA.md SHA-256: %s" % (S["rules_sha256"],))
    add("PLAN_SESION_5.md    SHA-256: %s (pinned in src/s5b_core.py: %s)" % (S["plan_sha256"], S["plan_sha256_pinned_in_the_code"]))
    add("code: hash of src/ and vm/ %s" % (S["code_hash_of_src_and_vm"],))
    add("earlier runs of part B declared by the run script: %s" % (S["declared_earlier_runs"],))
    for k, v in sorted((((S.get("inputs_check") or {}).get("inputs_sha256")) or {}).items()):
        add("input %s: SHA-256 %s" % (k, v))
    steps_tsv = getattr(args, "steps_tsv", None)
    if steps_tsv and os.path.isfile(steps_tsv):
        add("")
        add("STEPS AND TIMES (name, exit code, seconds; 124 = the step's time limit fired, 137 = killed after it, 125 = not "
            "started: the session cap; several rows 06_r43 = R4.3 started again inside its limit after its memory guard)")
        with open(steps_tsv, "r", encoding="utf-8") as f:
            for line in f:
                add("  " + line.rstrip("\n").replace("\t", "    "))
    add("")
    add("WHAT THE PLAN LETS THE RESULT SAY (section 5, read in advance; evaluated mechanically)")
    rd = S["readings"]
    if rd.get("not_decided"):
        add("  NOT DECIDED: %s" % (rd["not_decided"],))
    else:
        for d in K.DISTANCES:
            for s in (rd["per_distance"].get(d) or rd["per_distance"].get(str(d)) or []):
                if s["applies"] or s["id"].startswith("certified_") or s["id"] == "four_faults_keep_sufficing":
                    add("  d' = %d: %s" % (d, s["text"]))
        for s in rd["across"]:
            add("  %s" % (s["text"],))
        for t in rd["always"]:
            add("  %s" % (t,))
    add("  hits in all %s; on the list %s; CERTIFIED FAILING SETS %s; smallest weight of a certified set: %s"
        % (S["hits_total"], S["hits_on_the_list"], S["certified_failing_sets"], S["smallest_weight_of_a_certified_set"]))
    if S["incomplete"]:
        add("INCOMPLETE: " + "; ".join(S["incomplete"]))
    for d in K.DISTANCES:
        r = S["per_distance"][str(d)]
        add("")
        add("DISTANCE d' = %d (T = %d)" % (d, d))
        add("  search: exit code %s; ended %s; cut: %s; the allowance of the distance ended: %s; cut by its time limit "
            "(not continued by a later run): %s; numbers as planned %s; start: %s; %s s"
            % (r["search_exit_code"], r["search_ended"], r["cut"], r["allowance_ended"], r["time_cut"],
               r["numbers_as_planned"], r["resume"], r["seconds"]))
        if r.get("error"):
            add("  ERROR: %s" % (r["error"],))
        add("  circuits (SHA-256 per p) and mechanisms: %s; %s" % (_js(r["circuit_sha256"]), _js(r["num_mechanisms"])))
        add("  seeds: %s" % (_js(r["seeds"]),))
        fams = r.get("families") or {}
        for f in K.FAMILIES:
            for b in K.BASES:
                fs = (fams.get(f) or {}).get(b) or {}
                add("  family %s basis %s: %s evaluated of budget %s (%s); by weight %s; hits by weight %s"
                    % (K.FAM_TEXT[f], b, fs.get("evaluated"), fs.get("budget"), fs.get("end"),
                       _js((r["candidates_per_family_basis_weight"].get(b) or {}).get(f)),
                       _js((r["hits_per_family_basis_weight"].get(b) or {}).get(f))))
                st = fs.get("stats") or {}
                if f == "T" and st:
                    add("      images possible %s of %s; not possible by reason %s" % (st.get("images_possible"), st.get("cases"),
                                                                                      _js(st.get("not_possible_by_reason"))))
                if f == "D" and st:
                    add("      placements in the domains %s (T's own removed %s); looked at %s, given %s, duplicates skipped "
                        "%s, not possible by reason %s; depth %s; generation %.0f s"
                        % (st.get("placements_in_the_domains"), st.get("t_placements_removed"), st.get("placements_looked_at"),
                           st.get("placements_given"), st.get("duplicates_skipped"), _js(st.get("not_possible_by_reason")),
                           _js(st.get("depth")), float(st.get("generation_seconds") or 0.0)))
                if f == "A":
                    pf = (r.get("path_finder") or {}).get(b) or {}
                    if pf:
                        add("      W_min %s; paths kept %s (at W_min %s, above %s); largest weight used %s; dropped %s + %s; "
                            "%s runs, %s distinct paths" % (pf.get("w_min"), pf.get("kept_paths"), pf.get("kept_at_w_min"),
                                                           pf.get("kept_above_w_min"), st.get("largest_weight_used"),
                                                           pf.get("paths_dropped_no_mechanism"),
                                                           pf.get("paths_dropped_repeated_edge"), pf.get("runs"),
                                                           pf.get("distinct_paths_found")))
                if f == "B" and st:
                    add("      steps made %s of at most %s; chains %s; budget %s (the plan's %s + moved in %s); kept moves %s"
                        % (st.get("steps_completed"), st.get("max_steps"), st.get("seeds"), st.get("budget"),
                           st.get("budget_of_the_plan"), _js(st.get("budget_moved_in")), st.get("kept_moves")))
        add("  hits %s (on the list %s; beyond the list %s); PyMatching alone fails %s (both fail %s): every one is in "
            "<tag>_pm_fail.json with its members" % (r["hits"], r["hits_on_the_list"], _js(r["hits_beyond_the_list"]),
                                                     _js(r["pymatching_alone_fails"]), _js(r["both_fail"])))
        add("  CERTIFIED %s (at both p %s): by weight %s (p: %s); by family and weight %s; smallest weight %s"
            % (r["certified"], r["certified_at_both_p"], _js(r["certified_by_size"]), _js(r["certified_p_by_size"]),
               _js(r["certified_by_family_and_weight"]), r["smallest_weight_of_a_certified_set"]))
        for f in ("A", "D"):
            add("  family %s, fraction of candidates that are hits, by weight, over completed batches: %s"
                % (K.FAM_TEXT[f], _js(r["hit_fraction_by_weight_over_completed_batches"].get(f))))
        add("  family D', candidates and hits by time shift: %s" % (_js(r["d_by_time_shift"]),))
        add("  family D', candidates and hits by distance from the nearest boundary: %s"
            % (_js(r["d_by_distance_from_the_nearest_boundary"]),))
        add("  smallest margin: %s" % (_js(r["smallest_margin"]),))
        add("  the certificates disagree on %d (hit, p)%s" % (len(r["certificates_disagree"]),
                                                               "" if not r["certificates_disagree"] else
                                                               ": " + _js(r["certificates_disagree"][:10])))
        add("  not decided: %s hits; steps not decided %s; by reason %s; failing steps %s"
            % (r["not_decided_hits"], _js(r["undecided_steps"]), _js(r["not_decided_by_reason"]), _js(r["failing_steps"])))
        add("  A2 (the matcher's guarantee, right class): certified sets %s; every decided (hit, p) %s"
            % (_js(r["a2"]["of_certified_sets"]), _js(r["a2"]["of_every_decided_hit_and_p"])))
        sc = r.get("screen_report") or {}
        tot = sc.get("total") or {}
        add("  screen: re-evaluated %s (screen hits %s, inside the margin %s, the 1 %% sample %s); screened, not "
            "re-evaluated %s; allowance %s" % (tot.get("reevaluated"), tot.get("screen_hit"),
                                              tot.get("screen_decision_inside_the_margin"), tot.get("sample_1_percent"),
                                              _js(sc.get("screened_not_reevaluated")), _js(r.get("f64_allowance"))))
        add("      Delta_near (limit 1e-3): %s; Delta_all (limit 0.01): %s" % (_dsum(sc.get("delta_near")), _dsum(sc.get("delta_all"))))
        pc = r.get("port_check") or {}
        add("  port check: %s" % ("not run" if not pc else "passed %s; %s" % (pc.get("passed"), "; ".join(
            "basis %s: %s inputs, Delta_near largest %s, Delta_all largest %s, %s violating a limit"
            % (b, v.get("inputs"), (v.get("delta_near") or {}).get("largest"), (v.get("delta_all") or {}).get("largest"),
               v.get("inputs_violating_a_limit")) for b, v in sorted((pc.get("bases") or {}).items())))))
        add("  checks after the search (two paths: 200 per basis and every hit of the list; D': 500 per basis and every "
            "D' hit of the list): %s" % (_js(dict((b, dict((k, dict((kk, vv) for kk, vv in (v or {}).items() if kk != "hit_records_checked"))
                                                           for k, v in c.items())) for b, c in r["checks"].items())
                                             if isinstance(r.get("checks"), dict) else r.get("checks")),))
        cf, npl = r.get("nvidia_confirm") or {}, r.get("nvidia_plan") or {}
        add("  R4.2: NVIDIA's code ran: %s; rows %s per basis (%s), reserved in the ledger before the dump: %s; comparison: "
            "exit code %s; %s; confirmed as shipped %s of %s" % (r["nvidia_ran"], npl.get("n_rows"), npl.get("bases"),
                                                                npl.get("ledger_reserved"), cf.get("exit_code"),
                                                                cf.get("verdict"), cf.get("hits_confirmed_as_shipped"),
                                                                cf.get("hits_examined")))
        for t in (cf.get("hard") or [])[:20]:
            add("        HARD (a failed hard check: a defect, the session stops): %s" % (t,))
        for t in (cf.get("incomplete") or [])[:6]:
            add("        incomplete: %s" % (t,))
        if r.get("timing"):
            add("  the search's parts (s): %s" % (_js(dict((k, round(float(v), 1)) for k, v in r["timing"].items())),))
        for it in r["hits_of_the_list"][:40]:
            add("    %s %s family %s, %d faults, members %s%s: %s" % (
                it["id"], "CERTIFIED at %s" % (",".join(it["certified_at"]),) if it["certified"] else "",
                K.FAM_TEXT[it["family"]], it["n_faults"], it["members"],
                (" (pattern %s, placement %s)" % (it.get("case"), _js(it.get("placement")))) if it.get("case") else "",
                "; ".join("p=%s %s%s" % (q, v["verdict"], (" (%s)" % ", ".join(v["failing_steps"] or v["undecided_steps"]))
                                         if v["verdict"] != "certified" else "") for q, v in sorted(it["per_p"].items()))))
    add("")
    add("RULE 4 (plan section 4): R4.2, then R4.3 and R4.4 by distance 21, 17, 13 in rotation, 25 hits at a time")
    r43, r44 = S.get("r43") or {}, S.get("r44") or {}
    be = r43.get("backend") or {}
    add("  R4.3: %s hits; certified %s, failed %s, not decided %s (not reached %s); %.0f s of certificates of the %s min; "
        "per distance %s; seconds per certificate %s%s"
        % (r43.get("n_hits"), r43.get("certified"), r43.get("failed"), r43.get("not_decided"), r43.get("not_reached"),
           float(r43.get("certificate_seconds") or 0.0), r43.get("budget_min"), _js(r43.get("per_distance")),
           _js(r43.get("seconds_per_certificate")), "" if not r43.get("cut") else "; CUT: %s" % (r43["cut"],)))
    add("        rigorous library: %s %s; gmpy2 pinned %s (installed version is the pin: %s); the fallback: %s; starts of "
        "the step (memory guard): %s" % (be.get("name"), be.get("version"), be.get("gmpy2_pin"),
                                         be.get("gmpy2_is_the_pinned_version"), be.get("fallback"),
                                         len((S.get("r43_starts") or {}).get("starts") or [])))
    add("        checks on every hit made in the R4.3 step: %s" % (_js(r43.get("checks_on_every_hit")),))
    add("  R4.4: max events %s; %s (hit, p): holds %s, does not hold %s, not decided %s (more events %s, not reached %s)%s"
        % (r44.get("max_events"), r44.get("n_hit_p"), r44.get("holds"), r44.get("does_not_hold"), r44.get("not_decided"),
           r44.get("not_decided_more_events"), r44.get("not_reached"), "" if not r44.get("cut") else "; CUT: %s" % (r44["cut"],)))
    a2 = r44.get("a2") or {}
    add("  A2 inside R4.4, after its certificates (%s): verdicts %s; not reached inside R4.4's limit: %s; errors: %s"
        % (a2.get("backend"), _js(a2.get("verdicts")), a2.get("not_reached"), a2.get("errors")))
    for k, v in sorted((a2.get("per_graph") or {}).items()):
        add("        %s: W_min %s (%s edges); components joining X and Z detectors %s; restricted weights %s"
            % (k, v.get("w_min"), v.get("w_min_edges"), v.get("components_joining_X_and_Z_detectors"), v.get("restricted_weights")))
    add("")
    add("RULE 3 LEDGER OF THE FAST MODEL (cap 500,000; every forward pass of my copy and NVIDIA's rows on the hits)")
    led, lp, tb = S.get("ledger") or {}, S["ledger_planned"], S.get("ledger_table") or {}
    if led:
        tot = int(led.get("prior_evaluations") or 0) + int(led.get("evaluations_started") or 0)
        add("  prior %s (session 3: %s; reserved for part A: %s; earlier runs of part B: %s) + started in this run %s = %s "
            "of %s; left %s" % (led.get("prior_evaluations"), lp["session3"], lp["part_a_reserved"],
                                int(led.get("prior_evaluations") or 0) - lp["prior_of_part_b"], led.get("evaluations_started"),
                                tot, led.get("cap"), int(led.get("cap") or 0) - tot))
        add("  planned for part B %s (the plan's total %s minus part A's %s); counted in this run %s, in earlier runs %s; "
            "beyond a planned ROW %s (the total is enforced: the %s passes not planned cannot be used)"
            % (lp["planned_part_b"], lp["planned_total"], lp["part_a_reserved"], tb.get("counted_this_run"),
               tb.get("counted_earlier_runs"), tb.get("beyond_the_plan"), lp["not_planned"]))
        for row in tb.get("rows") or []:
            if row["planned"] or row["this_run"] or row["earlier_runs"]:
                add("    %-22s d' = %-4s planned %7s; this run %7s; earlier runs %7s%s"
                    % (row["use"], row["distance"], row["planned"], row["this_run"], row["earlier_runs"],
                       "" if not row["beyond_the_plan"] else "; beyond this row %s" % (row["beyond_the_plan"],)))
    else:
        add("  no ledger was written (the session stopped before its input checks)")
    add("  counted apart (stop rule 2, confirm_hits.py's own pass, what NVIDIA's records say ran): %s"
        % (_js(S.get("passes_counted_apart")),))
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
    add("Exit code of this summary: %s (%s).  0 no hit; 14 incomplete; 20 hits, none certified; 21 a certified failing "
        "set; 11 a real difference or stop rule 2; 13 a defect; 15 the 32-bit screen disagrees with my copy"
        % (S["exit_code"], S["exit_meaning"]))
    add("Nothing was shut down or deleted by the session.  Nothing was published.")
    return "\n".join(L) + "\n"
