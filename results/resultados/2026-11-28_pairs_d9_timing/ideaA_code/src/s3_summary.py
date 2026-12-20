#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s3_summary.py -- the end of session 3: R4.2 at d' (read from confirm_hits.py's summaries of the
transferred hits), the verdicts of rule 5 exactly as PLAN_SESION_3.md states them, session3_summary.json and
SESSION3_SUMMARY.txt (every count of the plan, every verdict, the SHA-256 of PLAN_SESION_3.md and
REGLAS_DE_PARADA.md, the code hashes).  It reads only files; it evaluates nothing.

  demonstrated image at p (model m, distance d'): a hit at p in my copy, R4.3, R4.4 at p, and R4.2 at p
      (confirmed as shipped by NVIDIA's module at d'; "not decided" when NVIDIA's module did not run)
  rule 5(c) holds iff a 3-fault case is demonstrated at d = 9 (section 1) AND a 3-fault image is
      demonstrated with the Fast model at d = 11 AND one at d = 13 (each at some p, R4.2-R4.4 at the same p;
      not necessarily the same case)
  rule 5(a) holds iff at least one d = 13 image is a demonstrated case for the Accurate model
  rule 5(b) comes from section 4's grid step (p* > 1e-4 with, at each grid value, only the sets evaluated and
      certified at that value: PLAN_SESION_3.md section 6, 2026-11-19; p* "at least" when values above it are
      undecided); the curves with the sets certified at 0.006 / 0.003 are printed as information
  R4.3 everywhere is the rigorous certificate (section 6, 2026-11-19); the version that assumes 1e-13 for
      numpy's tanh and exp is printed as information
  Each verdict is True, False, or None ("not decided": a needed step did not run or could not decide); the
  d = 9 part of rule 5(c) follows the same rule as the parts at d' (round 2, R2-D1).
  Round 3 (R2-R2r2-M5): a 'no' of rule 5(a), or of the d' parts of rule 5(c), needs the plan's set of transferred
  cases to be complete on the final section 1 (selection_completeness); otherwise it is 'not decided', with the
  reason printed next to the verdict.
"""
from __future__ import annotations

import collections
import json
import os
import time

import rate_sums as rs
import s3_common as C
from _util import read_json, write_json

MODELS_AT = (("fast", 11), ("fast", 13), ("accurate", 13))


def _load(path):
    try:
        return read_json(path)
    except Exception:
        return None


def _r42_maps(tres, confirm_root):
    """{(model, d, case id): {p key: True / False / None}}, and the list of confirmations' states."""
    out, states = {}, []
    for nf in (tres or {}).get("nvidia_files") or []:
        tag = nf["tag"]
        meta = _load(nf["json"]) or {}
        cs = _load(os.path.join(confirm_root or "", "confirm_" + tag, "confirm_summary.json")) if confirm_root else None
        st = {"tag": tag, "model": nf["model"], "distance": nf["distance"], "ran": cs is not None,
              "exit_code": (cs or {}).get("exit_code"), "verdict": (cs or {}).get("verdict"),
              "hard": (cs or {}).get("hard") or [], "incomplete": ((cs or {}).get("incomplete") or [])[:20],
              "errors": ((cs or {}).get("errors") or [])[:20], "hits_examined": (cs or {}).get("hits_examined"),
              "hits_confirmed_as_shipped": (cs or {}).get("hits_confirmed_as_shipped")}
        states.append(st)
        rec2case = {}
        for b, rows in (meta.get("rows") or {}).items():
            for r in rows:
                rec2case[(b, int(r["record"]))] = r["case"]
        for b, rows in (meta.get("rows") or {}).items():
            for r in rows:
                cid = r["case"]
                val = dict((C.pk(p), None) for p in C.PLAN_PS)
                if cs is not None:
                    for it in (cs.get("hits") or {}).get(b) or []:
                        if rec2case.get((b, int(it["record"]))) == cid:
                            for q in val:
                                e = (it.get("per_p") or {}).get(q)
                                val[q] = None if e is None else e.get("confirmed_as_shipped")
                out[(nf["model"], int(nf["distance"]), cid)] = val
    return out, states


def _image_verdicts(tres, r42):
    """Per (model, d') the list of images that are hits, with their verdict per p."""
    out = dict(("%s_d%d" % (m, d), []) for m, d in MODELS_AT)
    for c in (tres or {}).get("cases") or []:
        for m, d in MODELS_AT:
            e = ((c.get("images") or {}).get("d%d" % (d,)) or {}).get("evaluation") or {}
            item = e.get(m)
            if not item or not item.get("hit_at_some_p"):
                continue
            per = {}
            for q in (C.pk(p) for p in C.PLAN_PS):
                v44 = (item.get("r44") or {}).get(q) or {}
                steps = [("a hit at this p in my copy", bool(item["per_p"][q]["hit"])),
                         ("R4.2 (NVIDIA's module at d')", r42.get((m, d, c["id"]), {}).get(q)),
                         ("R4.3", (item.get("r43") or {}).get("holds")),
                         ("R4.4", v44.get("holds") if v44.get("decided") else None)]
                per[q] = C.verdict(steps)
            demo = [q for q in per if per[q]["verdict"] == "demonstrated"]
            out["%s_d%d" % (m, d)].append({"case": c["id"], "n_faults": c["n_faults"], "members": item["members"],
                                           "per_p": per, "demonstrated_at": demo,
                                           "r43_holds": (item.get("r43") or {}).get("holds"),
                                           "r43_holds_with_numpy_1e-13": (item.get("r43") or {}).get(C.R43_INFO_KEY),
                                           "r43_reason": (item.get("r43") or {}).get("reason"),
                                           "r43_min_margin_over_radius": (item.get("r43") or {}).get("min_margin_over_radius")})
    return out


def _exists(items, pred=lambda it: True):
    """True if an item is demonstrated at some p; False if every item is 'not demonstrated' at every p (or
    there is none); None otherwise."""
    items = [it for it in items if pred(it)]
    if any(it["demonstrated_at"] for it in items):
        return True
    if all(all(v["verdict"] == "not demonstrated" for v in it["per_p"].values()) for it in items):
        return False
    return None


def _and3(vals):
    if all(v is True for v in vals):
        return True
    if any(v is False for v in vals):
        return False
    return None


def d9_three_fault_part(s1):
    """The d = 9 part of rule 5(c): True / False / None with the same rule as the images at d' (_exists): None
    when section 1 did not finish, or when no 3-fault hit is demonstrated and one is 'not decided' at some p
    (round 2, R2-D1)."""
    if not (s1 and s1.get("complete")):
        return None
    return _exists([{"demonstrated_at": h["demonstrated_at"], "per_p": h["per_p"]}
                    for h in s1["hits"] if h["n_faults"] == 3])


def _undecided_only(h):
    """Demonstrated at no p and 'not decided' at some p: it could still be a demonstrated case."""
    return (not h.get("demonstrated_at")) and any(v.get("verdict") == "not decided" for v in (h.get("per_p") or {}).values())


def selection_completeness(s1, tres):
    """Round 3 (R2-R2r2-M5): were the cases transferred in step 03 the plan's cases (section 2: every demonstrated
    3-fault case and the first 40 demonstrated 4-fault cases, in session 2's order), as the FINAL section 1 reads?
    Returns {"complete", "three_fault_complete", "reasons", "selected_now", "selected_in_step_03"}.  Not complete
    when the selection recomputed on the final section1_results.json (session3.select_cases) differs from the one
    step 03 transferred, when a 3-fault hit is demonstrated at no p and 'not decided' at some p, or when a 4-fault
    hit before the 40th demonstrated one (session 2's order) is demonstrated at no p and 'not decided' at some p:
    each of these could be a case the plan transfers.  "three_fault_complete" looks at the 3-fault cases only
    (rule 5(c) needs 3-fault cases)."""
    import session3
    hits = (s1 or {}).get("hits") or []
    nf = dict((h["id"], h["n_faults"]) for h in hits)
    want = [c["id"] for c in session3.select_cases(hits)]
    got = list((tres or {}).get("cases_selected") or [])
    out = {"complete": True, "three_fault_complete": True, "reasons": [], "selected_now": len(want),
           "selected_in_step_03": len(got)}
    w3 = [i for i in want if nf.get(i) == 3]
    g3 = [i for i in got if nf.get(i) == 3]
    if w3 != g3:
        out["three_fault_complete"] = False
        out["reasons"].append("the 3-fault cases transferred (%d) are not the demonstrated 3-fault cases of the final "
                              "section 1 (%d)" % (len(g3), len(w3)))
    if want != got:
        out["complete"] = False
        out["reasons"].append("the cases transferred in step 03 (%d) are not the plan's selection on the final section 1 "
                              "(%d; with the fallback of R4.3 the 4-fault hits had no R4.3 yet when step 03 selected)"
                              % (len(got), len(want)))
    ordered = sorted(hits, key=lambda h: h.get("order", 0))
    u3 = [h["id"] for h in ordered if h["n_faults"] == 3 and _undecided_only(h)]
    if u3:
        out["three_fault_complete"] = False
        out["reasons"].append("%d 3-fault hits are demonstrated at no p and 'not decided' at some p (%s)"
                              % (len(u3), ", ".join(u3[:8])))
    n_demo, u4 = 0, []
    for h in ordered:
        if h["n_faults"] != 4:
            continue
        if n_demo >= C.N_FOUR_FAULT_TRANSFERRED:
            break
        if h.get("demonstrated_at"):
            n_demo += 1
        elif _undecided_only(h):
            u4.append(h["id"])
    if u4:
        out["complete"] = False
        out["reasons"].append("%d 4-fault hits before the 40th demonstrated one (session 2's order) are demonstrated at "
                              "no p and 'not decided' at some p (first: %s)" % (len(u4), ", ".join(u4[:5])))
    out["complete"] = bool(out["complete"] and out["three_fault_complete"])
    return out


def run_summarize(args):
    out = args.out
    s1 = _load(os.path.join(out, "section1_results.json"))
    tres = _load(os.path.join(out, "transfer_results.json"))
    s4 = _load(os.path.join(out, "section4_results.json"))
    r42, conf_states = _r42_maps(tres, args.confirm_root)
    images = _image_verdicts(tres, r42)
    S = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": args.status, "reason": args.reason,
         "rules_sha256": args.rules_sha, "plan_sha256": args.plan_sha, "code_hash_of_src_and_vm": args.code_hash,
         "code_fingerprint": C.code_fp(), "gpu": args.gpu, "minutes": args.minutes,
         "section1_complete": bool(s1 and s1.get("complete")), "transfer_complete": bool(tres and tres.get("complete")),
         "section4_complete": bool(s4 and s4.get("complete")), "confirmations": conf_states, "images": images}
    d9_three = d9_three_fault_part(s1)
    if s1 and s1.get("complete"):
        S["section1"] = dict((k, s1.get(k)) for k in ("demonstrated_at_some_p", "demonstrated_at_both_p",
                                                      "demonstrated_3_fault_at_some_p", "demonstrated_4_fault_at_some_p",
                                                      "r43_certified", "r43_failed", "r43_not_reached", "r43_seconds",
                                                      "r43_budget_min", "r43_budget_as_planned", "r43_cut_by_step_limit",
                                                      "r43_numpy_1e13_information", "r43_backend", "r43_fallback",
                                                      "r43_phase", "r43_deferred_by_fallback_order", "r43_shared_budget",
                                                      "comparison_with_session2_flagged_list", "counts", "ledger"))
    c11 = _exists(images["fast_d11"], lambda it: it["n_faults"] == 3) if tres and tres.get("complete") else None
    c13 = _exists(images["fast_d13"], lambda it: it["n_faults"] == 3) if tres and tres.get("complete") else None
    rule5a = _exists(images["accurate_d13"]) if tres and tres.get("complete") else None
    # round 3 (R2-R2r2-M5): a 'no' needs the plan's set of transferred cases to be complete; otherwise 'not decided'
    sel = selection_completeness(s1, tres) if (s1 and s1.get("complete") and tres and tres.get("complete")) else None
    S["selection_of_the_transferred_cases"] = sel
    why_a = why_c = None
    if sel is not None and not sel["three_fault_complete"] and (c11 is False or c13 is False):
        why_c = "not decided instead of no: " + "; ".join(sel["reasons"])
        c11 = None if c11 is False else c11
        c13 = None if c13 is False else c13
    if sel is not None and not sel["complete"] and rule5a is False:
        rule5a = None
        why_a = "not decided instead of no: " + "; ".join(sel["reasons"])
    rule5c = _and3([d9_three, c11, c13])         # round 2 (R2-D1): _and3 gives False whenever one part is False
    if not (s4 and s4.get("complete")):
        rule5b = {"holds": None, "reason": "section 4 (step 07) did not finish"}
    elif not s4.get("grid_values"):
        rule5b = {"holds": None, "reason": "the grid step of section 4 (step 08) did not run"}
    else:
        rule5b = s4.get("rule5b") or {"holds": None, "reason": "the grid step wrote no verdict"}
    S["r43_shared_budget"] = _load(os.path.join(out, C.R43_SHARED_BUDGET_FILE))
    hard = [h for st in conf_states for h in st["hard"]]
    S["rule5"] = {"a": rule5a, "b": rule5b.get("holds"), "b_detail": rule5b, "c": rule5c,
                  "c_parts": {"three_fault_case_demonstrated_at_d9": d9_three, "at_d11_fast": c11, "at_d13_fast": c13},
                  "a_reason": why_a, "c_reason": why_c}
    S["real_difference_on_nvidia_module"] = hard
    if hard:
        code = 11
    elif any(v is True for v in (rule5a, rule5b.get("holds"), rule5c)):
        code = 21
    elif s1 and s1.get("complete") and s1.get("demonstrated_at_some_p"):
        code = 20
    else:
        code = 0
    S["exit_code"] = code
    leds = {}
    for k in ("fast", "accurate"):
        lj = _load(os.path.join(out, "s3_rule3_ledger_%s.json" % (k,)))
        if lj:
            leds[k] = {"session3_started": lj.get("evaluations_started"), "prior": lj.get("prior_evaluations"),
                       "total": int(lj.get("evaluations_started", 0)) + int(lj.get("prior_evaluations", 0)),
                       "cap": lj.get("cap")}
    S["ledgers"] = leds
    pri = {}
    for k in ("fast", "accurate"):                     # round 2 (R2-D3): where each prior comes from
        try:
            pri[k] = C.prior_evaluations(k, args.s3_prior_dir)[1]
        except Exception as exc:
            pri[k] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    S["ledger_priors"] = pri
    write_json(os.path.join(out, "session3_summary.json"), S)
    text = render(S, s1, tres, s4, args)
    with open(os.path.join(out, "SESSION3_SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return code


def _yn(v):
    return {True: "YES", False: "no"}.get(v, "NOT DECIDED")


def render(S, s1, tres, s4, args):
    L = []
    add = L.append
    add("IDEA A -- SESSION 3 SUMMARY (PLAN_SESION_3.md: rule 4 for the hits of session 2, rule 5)")
    add("written (UTC): %s" % (S["written_utc"],))
    add("status       : %s" % (S["status"] or "?",))
    if S["reason"]:
        add("reason       : %s" % (S["reason"],))
    add("minutes used : %s; graphics card: %s" % (S["minutes"], S["gpu"]))
    add("REGLAS_DE_PARADA.md SHA-256: %s" % (S["rules_sha256"],))
    add("PLAN_SESION_3.md    SHA-256: %s" % (S["plan_sha256"],))
    add("code: hash of src/ and vm/ %s; fingerprint of the numerical code %s" % (S["code_hash_of_src_and_vm"],
                                                                                 S["code_fingerprint"]))
    if args.steps_tsv and os.path.isfile(args.steps_tsv):
        add("")
        add("STEPS (name, exit code, seconds; 124 = time limit, 125 = not started, session cap)")
        with open(args.steps_tsv, "r", encoding="utf-8") as f:
            for line in f:
                add("  " + line.rstrip("\n").replace("\t", "    "))
    add("")
    add("RULE 5 (what is worth an article; each YES / no / NOT DECIDED)")
    r5 = S["rule5"]
    add("  5(a) a demonstrated case in the Accurate model (d = 13)                     : %s" % (_yn(r5["a"]),))
    if r5.get("a_reason"):
        add("       (%s)" % (r5["a_reason"],))
    bd = r5["b_detail"] or {}
    add("  5(b) p* > 1e-4 at d = 9 (sets certified at each grid value, plan section 4) : %s  (p* %s %s; %s)"
        % (_yn(r5["b"]), ">=" if bd.get("p_star_is") == "at least" else "=", bd.get("p_star"), bd.get("reason")))
    if bd.get("n_values") is not None:
        add("       grid values decided %s of %s (undecided %s); %s" % (bd.get("n_decided"), bd.get("n_values"),
                                                                       bd.get("n_undecided"), json.dumps(bd.get("counts"))))
    add("       note: %s" % ((s4 or {}).get("sums_note") or bd.get("note") or "-",))
    cp = r5["c_parts"]
    add("  5(c) a 3-fault case demonstrated at d = 9, 11 and 13                        : %s  (d=9 %s, d=11 %s, d=13 %s)"
        % (_yn(r5["c"]), _yn(cp["three_fault_case_demonstrated_at_d9"]), _yn(cp["at_d11_fast"]), _yn(cp["at_d13_fast"])))
    if r5.get("c_reason"):
        add("       (%s)" % (r5["c_reason"],))
    if S["real_difference_on_nvidia_module"]:
        add("  STOP: NVIDIA's module showed a real difference or a correction on the zero syndrome (rules 1, 2):")
        for h in S["real_difference_on_nvidia_module"][:20]:
            add("      HARD: %s" % (h,))
    add("")
    add("SECTION 1: RULE 4 FOR THE 490 HITS OF SESSION 2 (Fast, d = 9, T = 9)")
    if s1 and s1.get("complete"):
        add("  demonstrated at some p: %s (3 faults %s, 4 faults %s); at both p: %s"
            % (s1["demonstrated_at_some_p"], s1["demonstrated_3_fault_at_some_p"], s1["demonstrated_4_fault_at_some_p"],
               s1["demonstrated_at_both_p"]))
        add("  R4.3: certified %s, failed %s, not reached %s; %.1f s used of the budget of %s min (plan: %s min)"
            % (s1["r43_certified"], s1["r43_failed"], s1["r43_not_reached"], float(s1.get("r43_seconds") or 0.0),
               s1.get("r43_budget_min"), s1.get("plan_r43_budget_min")))
        if s1.get("r43_cut_by_step_limit"):
            add("  R4.3 ENDED BY THE STEP'S OWN TIME LIMIT (the hits not reached are 'not decided'): %s"
                % (s1["r43_cut_by_step_limit"],))
        be = s1.get("r43_backend") or {}
        if be.get("name"):
            add("  R4.3 is the rigorous certificate (plan section 6, 2026-11-19): tanh enclosed at every interval end by %s "
                "%s%s with directed rounding; no assumption about numpy's tanh or exp%s"
                % (be.get("name"), be.get("version"), "" if not be.get("mpfr_version") else " (MPFR %s)" % (be["mpfr_version"],),
                   "; gmpy2 pinned %s, installed version is the pin: %s" % (be.get("gmpy2_pin"),
                                                                           be.get("gmpy2_is_the_pinned_version"))
                   if be.get("name") == "gmpy2" else ""))
        else:
            add("  NO RIGOROUS LIBRARY COULD BE USED: every R4.3 is 'not decided' (%s)" % (be.get("error"),))
        # round 3 (R1-R1r2-m3): what else R4.3 rests on
        add("  R4.3 also rests on three facts about the exact GELU (its minimum lies in [-0.80, -0.70]; that minimum is "
            ">= -0.1705; |g'| <= 0.03 on [-0.80, -0.70]), proven in the self-checks of step 01 by mpmath interval "
            "arithmetic on [-2, 0] with analytic arguments for x <= -2 and x >= 0")
        if be.get("failures_before_it"):
            add("  libraries that could not be used: %s" % (json.dumps(be["failures_before_it"]),))
        if s1.get("r43_fallback"):
            add("  THE FALLBACK (mpmath interval arithmetic) WAS USED: one R4.3 budget for the whole session, in the order "
                "3-fault hits at d = 9, transferred hits (Fast 11, 13), Accurate 13, 4-fault hits at d = 9, translations; "
                "phase of this file: %s; 4-fault hits deferred after the transfer: %s"
                % (s1.get("r43_phase"), s1.get("r43_deferred_by_fallback_order")))
        info13 = s1.get("r43_numpy_1e13_information") or {}
        add("  information (the version that assumes 1e-13 for numpy's tanh and exp): holds %s, fails %s; rigorous holds "
            "and it fails %s; rigorous fails and it holds %s" % (info13.get("holds_with_it"), info13.get("fails_with_it"),
                                                                 info13.get("rigorous_holds_1e13_fails"),
                                                                 info13.get("rigorous_fails_1e13_holds")))
        cmp2 = s1.get("comparison_with_session2_flagged_list") or {}
        add("  against session 2's flagged list: symptom weight and observable flip equal for all hits: %s; residual "
            "weight differs %s; decision margin differs beyond its 9 written digits %s"
            % (cmp2.get("symptom_weight_and_obs_equal_for_all"), cmp2.get("residual_weight_differs"),
               cmp2.get("margin_differs_beyond_9_digits")))
        cnt = s1.get("counts") or {}
        for b in C.BASES:
            for n in (3, 4):
                for q in (C.pk(p) for p in C.PLAN_PS):
                    parts = ["%s %s" % (v, cnt.get("%s|%d|%s|%s" % (b, n, q, v), 0))
                             for v in ("demonstrated", "not demonstrated", "not decided")]
                    fails = sorted((k.split("failing:")[1], v) for k, v in cnt.items()
                                   if k.startswith("%s|%d|%s|failing:" % (b, n, q)))
                    undec = sorted((k.split("undecided:")[1], v) for k, v in cnt.items()
                                   if k.startswith("%s|%d|%s|undecided:" % (b, n, q)))
                    add("    basis %s, %d faults, p=%s: %s%s%s" % (
                        b, n, q, "; ".join(parts),
                        ("  [failing steps: %s]" % ", ".join("%s %d" % f for f in fails)) if fails else "",
                        ("  [steps not decided: %s]" % ", ".join("%s %d" % u for u in undec)) if undec else ""))
        add("  re-evaluation disagreeing with session 2 (a hit, p): %s" % (cnt.get("reevaluation_disagrees_with_session2", 0),))
        rad = [h["r43"].get("max_radius") for h in s1["hits"] if h["r43"].get("max_radius") is not None]
        rat = [h["r43"].get("min_margin_over_radius") for h in s1["hits"] if h["r43"].get("min_margin_over_radius") is not None]
        if rad:
            add("  R4.3: largest radius %.3g; smallest |centre| / radius %.3g" % (max(rad), min(rat)))
        ds = collections.Counter(v.get("delta_source") for h in s1["hits"] for v in h["r44"].values())
        add("  R4.4 delta from: %s" % ("; ".join("%s (%d)" % kv for kv in ds.items()),))
        add("  the 3-fault hits:")
        for h in s1["hits"]:
            if h["n_faults"] == 3:
                add("    %s members %s: %s" % (h["id"], h["members"], "; ".join(
                    "p=%s %s%s" % (q, v["verdict"], (" (%s)" % ", ".join(v["failing_steps"] or v["undecided_steps"]))
                                   if v["verdict"] != "demonstrated" else "") for q, v in sorted(h["per_p"].items()))))
    else:
        add("  NOT COMPLETE")
    add("")
    add("SECTIONS 2 AND 3: THE TRANSFER TO d' = 11 AND 13, AND THE ACCURATE MODEL AT d = 13")
    if tres and tres.get("complete"):
        add("  cases transferred: %s with 3 faults, %s with 4 faults" % (tres["n_three_fault_cases"], tres["n_four_fault_cases"]))
        for k, v in sorted((tres.get("counts") or {}).items()):
            add("    %s: %s" % (k, v))
        for key in ("fast_d11", "fast_d13", "accurate_d13"):
            its = S["images"][key]
            add("  %s: transferred hits %d (3 faults %d); demonstrated at some p %d (3 faults %d); R4.3 holds %d, "
                "not decided %d (information: the 1e-13 version holds %d)"
                % (key, len(its), sum(1 for i in its if i["n_faults"] == 3), sum(1 for i in its if i["demonstrated_at"]),
                   sum(1 for i in its if i["demonstrated_at"] and i["n_faults"] == 3),
                   sum(1 for i in its if i["r43_holds"] is True), sum(1 for i in its if i["r43_holds"] is None),
                   sum(1 for i in its if i["r43_holds_with_numpy_1e-13"] is True)))
        if tres.get("four_fault_hits_deferred_at_selection"):
            add("  with the fallback of R4.3 the 4-fault hits at d = 9 come after the transfer: %s of them had no R4.3 "
                "when the cases were selected, so no 4-fault case could be selected" % (tres["four_fault_hits_deferred_at_selection"],))
        if tres.get("r43_cut_by_step_limit"):
            add("  R4.3 AT d' ENDED BY STEP 03'S TIME LIMIT (round 3): %s; images not reached: %s (their verdicts are 'not "
                "decided'; NVIDIA's module still ran on every transferred hit)"
                % (tres["r43_cut_by_step_limit"], tres.get("r43_not_reached_by_step_limit")))
        sel = S.get("selection_of_the_transferred_cases")
        if sel is not None:
            add("  the transferred cases against the plan's selection on the final section 1 (round 3): complete %s "
                "(3-fault cases complete %s)%s" % (sel["complete"], sel["three_fault_complete"],
                                                   "" if not sel["reasons"] else "; " + "; ".join(sel["reasons"])))
        for st in S["confirmations"]:
            add("  NVIDIA's module on %s: ran %s; exit code %s; confirmed as shipped %s of %s; %s"
                % (st["tag"], st["ran"], st["exit_code"], st["hits_confirmed_as_shipped"], st["hits_examined"], st["verdict"]))
        if not S["confirmations"]:
            add("  NVIDIA's module: not run (no transferred hit)")
    else:
        add("  NOT COMPLETE")
    add("")
    add("SECTION 4: F_pipe AND F_PM ON THE 61-POINT GRID (d = 9)")
    if s4 and s4.get("complete"):
        add("  information, sets certified at 0.006 or 0.003: pipeline %s, PyMatching %s (at both p: %s, %s)"
            % (s4["n_pipeline_sets_certified"], s4["n_pymatching_sets_certified"], s4["n_pipeline_sets_certified_at_both_p"],
               s4["n_pymatching_sets_certified_at_both_p"]))
        for side in ("pipeline", "pymatching"):
            for b, v in sorted((s4.get(side) or {}).items()):
                short = dict((k2, v2) for k2, v2 in v.items() if k2 != "translations_not_possible")
                short["translations_not_possible_listed_in_section4_results"] = len(v.get("translations_not_possible") or [])
                add("    %s basis %s: %s" % (side, b, json.dumps(short, sort_keys=True)))
        add("  grid universe (sets evaluated at every grid value): %s" % (json.dumps(s4.get("grid_universe"), sort_keys=True),))
        # round 3 (R1-R1r2-M2, R1-R1r2-M1): no filter by 0.006 / 0.003 on the pipeline side; the cuts of step 07
        add("  translations that entered the grid universe through grid values only (not a hit at 0.006 or 0.003): %s"
            % ("; ".join("%s %s" % (b, (s4.get("pipeline") or {}).get(b, {}).get(
                "entered_the_grid_universe_through_grid_values_only")) for b in C.BASES),))
        if s4.get("r43_cut_by_step_limit"):
            add("  R4.3 OF THE TRANSLATIONS ENDED BY STEP 07'S TIME LIMIT: %s; %s translations that are a hit somewhere "
                "were not reached and are left out of the grid universe (counted; F_pipe can only be undercounted)"
                % (s4["r43_cut_by_step_limit"], s4.get("translations_cut_by_step_limit")))
        if s4.get("r43_budget_spent_before_every_translation_was_reached"):
            add("  R4.3 of the translations: the budget shared by the session (fallback) was spent first; %s translations "
                "that are a hit somewhere have no R4.3 (left out, counted)" % (s4.get("translations_hit_somewhere_without_r43"),))
        if s4.get("grid_check_cut_by_step_limit"):
            add("  THE CHECK OF THE TRANSLATIONS AT THE GRID VALUES WAS CUT BY STEP 07'S TIME LIMIT: %s (those not found to "
                "be a hit are left out, counted)" % (s4["grid_check_cut_by_step_limit"],))
        if s4.get("stopped_after_the_grid_universe"):
            add("  step 07 was stopped after its grid universe was written (%s): only the information curves are missing"
                % (s4["stopped_after_the_grid_universe"],))
        gv = s4.get("grid_values")
        rb = s4.get("rule5b") or {}
        add("  RULE 5(b) (each grid value, sets evaluated and certified there): %s  (p* %s %s, index %s; %s)"
            % (_yn(rb.get("holds")), ">=" if rb.get("p_star_is") == "at least" else "=", rb.get("p_star"),
               rb.get("p_star_index"), rb.get("reason")))
        add("  note next to p*: %s" % (s4.get("sums_note") or "both sides are lower bounds of the two logical error rates",))
        if gv:
            add("  grid values: %s of %s decided, %s undecided%s (highest first); comparisons %s; certified sets whose "
                "PyMatching decoding disagrees: %s" % (rb.get("n_decided"), rb.get("n_values"), rb.get("n_undecided"),
                                                       "" if not gv.get("stopped") else " (stopped: %s)" % (gv["stopped"],),
                                                       json.dumps(rb.get("counts")),
                                                       gv.get("certified_but_pymatching_decoding_disagrees")))
            pstar_k = rb.get("p_star_index")
            for r in gv.get("rows") or []:
                if r["k"] not in (60, 55, 50, 45, 40, 35, 30, 25, 21, 20, 10, 0) and r["k"] != pstar_k:
                    continue
                if not r.get("decided"):
                    add("    p=%.3g (index %d): undecided %s" % (r["p"], r["k"], json.dumps(
                        dict((b, (r["per_basis"].get(b) or {}).get("error")) for b in C.BASES))))
                    continue
                pb = r.get("per_basis") or {}
                add("    p=%.3g (index %d): %s; pipeline sets certified %d of %d, PyMatching sets %d of %d; log F_pipe %.4g, "
                    "log F_PM %.4g" % (r["p"], r["k"], r.get("comparison"), r["n_pipe"],
                                       sum(int((pb.get(b) or {}).get("n_pipe_universe") or 0) for b in C.BASES),
                                       r["n_pm"], sum(int((pb.get(b) or {}).get("n_pm_universe") or 0) for b in C.BASES),
                                       r["log_F_pipe"], r["log_F_PM"]))
            # round 3 (R2-R2r2-m7): every grid value with an error, and the values not reached
            if gv.get("n_errors"):
                add("  GRID VALUES WITH AN ERROR (each is undecided): %s; by kind %s"
                    % (gv.get("n_errors"), json.dumps(gv.get("errors_by_kind"), sort_keys=True)))
                for e in gv.get("errors") or []:
                    add("    p=%.3g (index %s) basis %s: %s: %s" % (float(e.get("p") or 0.0), e.get("k"), e.get("basis"),
                                                                   e.get("kind"), e.get("error")))
            nr = gv.get("values_not_reached") or []
            if nr:
                add("  grid values not reached within step 08's time (undecided): %d, indices %s" % (len(nr), nr))
            add("  the marks of every set at every grid value are in section4_results.json (grid_values.rows, %s)"
                % ("universe_keys" if gv.get("universe_keys") else "-",))
            fa = gv.get("information_family_A_only_against_F_PM") or {}
            add("  information, family A only (the like-for-like side) against F_PM at each grid value: %s  (p* %s %s)"
                % (_yn(fa.get("holds")), ">=" if fa.get("p_star_is") == "at least" else "=", fa.get("p_star")))
        else:
            add("  the grid step (step 08) did not run: rule 5(b) is not decided")
        cv = s4.get("curves") or {}
        g = s4["grid"]
        if cv.get("not_computed") or cv.get("incomplete"):
            add("  information curves: %s" % (cv.get("not_computed") or cv.get("incomplete"),))
        for name in ("information_sets_certified_at_some_p", "information_sets_certified_at_both_p"):
            c = cv.get(name) or {}
            v = c.get("rule5b") or {}
            add("  %s: %s (p* = %s; %s)" % (name.replace("_", " "), _yn(v.get("holds")), v.get("p_star"), v.get("reason")))
            if c.get("log_F_pipe") and name.endswith("some_p"):
                for k in (0, 20, 40, 60):
                    add("    p=%.3g: log F_pipe %.4g, log F_PM %.4g" % (g[k], c["log_F_pipe"][k], c["log_F_PM"][k]))
        add("    (%s)" % (rs.INFO_CURVES_NOTE,))
        fam = cv.get("information_pipeline_by_family") or {}
        if fam:
            at = fam.get("at_p_1e-4") or {}
            add("  information (round 2, R1-m2), F_pipe by family at p = 1e-4: %s"
                % ("; ".join("%s: %s sets, log F %s" % (f, (at.get(f) or {}).get("n_sets"), (at.get(f) or {}).get("log_F_pipe"))
                             for f in ("A", "B", "C")),))
            fa = fam.get("family_A_only_against_F_PM") or {}
            add("  information, family A only against F_PM, sets certified at 0.006 / 0.003: %s  (p* = %s; %s)"
                % (_yn(fa.get("holds")), fa.get("p_star"), fa.get("reason")))
            add("    %s" % (fam.get("note"),))
        li = s4.get("ler_information") or {}
        for b, v in sorted((li.get("per_basis") or {}).items()):
            add("  information, PyMatching alone sampled, basis %s: %s; fit A p^5: A = %s, free exponent %s"
                % (b, ", ".join("p=%g %d/%d" % (r["p"], r["errors"], r["shots"]) for r in v["rows"]),
                   (v.get("fit") or {}).get("A_fixed_exponent"), (v.get("fit") or {}).get("free_exponent")))
        if li.get("stopped"):
            add("  information, sampled rate: stopped (%s)" % (li["stopped"],))
    else:
        add("  NOT COMPLETE")
    sb = S.get("r43_shared_budget")
    if sb:
        add("")
        add("R4.3 WITH THE FALLBACK: ONE BUDGET FOR THE WHOLE SESSION (PLAN_SESION_3.md section 6, 2026-11-19)")
        add("  budget %s min; spent per part (s): %s; certificates per part: %s; left %.0f s"
            % (sb.get("budget_min"), json.dumps(sb.get("spent_s"), sort_keys=True),
               json.dumps(sb.get("certificates"), sort_keys=True),
               60.0 * float(sb.get("budget_min") or 0.0) - sum(float(v) for v in (sb.get("spent_s") or {}).values())))
    add("")
    add("RULE 3 LEDGERS (session 3 + before; cap 500,000 per model)")
    for k, v in sorted(S["ledgers"].items()):
        add("  %s: %s in session 3 + %s before = %s of %s" % (k, v["session3_started"], v["prior"], v["total"], v["cap"]))
    for k, v in sorted((S.get("ledger_priors") or {}).items()):
        e = v.get("earlier_session3_ledger") if isinstance(v, dict) else None
        if v.get("error"):
            add("  %s: the prior could not be read again here: %s" % (k, v["error"]))
        elif e:
            add("  %s: 'before' = sessions 1-2 %s + an earlier session-3 run %s (session3_prior/: %s, SHA-256 %s)"
                % (k, v.get("sessions_1_2"), v.get("earlier_session3_evaluations"), os.path.basename(e["file"]), e["sha256"]))
        else:
            add("  %s: 'before' = sessions 1-2 only (%s); no earlier session-3 run was added" % (k, v.get("sessions_1_2")))
    add("")
    add("FLAGS")
    flags = []
    if args.flags and os.path.isfile(args.flags):
        with open(args.flags, "r", encoding="utf-8") as f:
            flags = [ln.rstrip("\n") for ln in f if ln.strip()]
    for ln in flags:
        add("  " + ln)
    if not flags:
        add("  (none)")
    add("")
    add("Exit code of this summary: %s (0 no demonstrated case; 20 demonstrated cases, no condition of rule 5; 21 a "
        "condition of rule 5 holds; 11 a real difference on NVIDIA's module)" % (S["exit_code"],))
    add("Nothing was shut down or deleted by the session.")
    return "\n".join(L) + "\n"
