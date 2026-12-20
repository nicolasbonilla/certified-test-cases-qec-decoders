#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s4_summary.py -- the end of session 4 (PLAN_SESION_4.md sections 3 and 4, written 2026-11-20 before anything of
session 4 ran): R4.2 read from confirm_hits.py's summary, R4.3 and R4.4 from s4_rule4.py's results, the verdict
per (hit, p), rule 5(a), the status of rule 3, session4_summary.json and SESSION4_SUMMARY.txt with every count of
plan section 4.  It reads only files; it evaluates nothing (no network, no matcher).

  a hit is a DEMONSTRATED CASE at p (plan section 3) iff, at p: it is a hit in my copy in double precision (the
      re-evaluation of the rule-4 step; the search's double-precision record when R4.3 did not reach it), R4.2
      holds (confirmed as shipped by NVIDIA's module: all four as-shipped runs), R4.3 holds (rigorous certificate)
      and R4.4 holds (decided).  Verdicts per (hit, p): 'demonstrated', 'not demonstrated' (with the failing
      steps), 'not decided' (with the steps not decided), as s3_common.verdict.
  rule 5(a) (plan section 4) holds iff at least one demonstrated case exists in the Accurate model at d = 13:
      True; False when no hit is demonstrated, none is 'not decided' and the search is exhausted (every family
      ended, or the cap of rule 3 reached); otherwise None ('not decided', with the reason).
  rule 3 (plan section 5): every family ended below the cap with no demonstrated case -> the search fixed by the
      plan is exhausted and rule 3 stops the search in the Accurate model (the unused part of the cap is never
      spent later); the cap reached -> rule 3 stops it as it says; a search cut by its time limit is not
      exhausted and a later run continues it (plan section 1).  The cap reached is said in two ways (review round
      3, R1-R1-r2-m1): the guard of rule 3 stopped a family (the search's 'cap_cut': "the last family in the
      order was cut"), or every family ended on its own (budget used, candidates exhausted, steps made) exactly as
      the ledger reached the cap (the plan's budgets add up to the allowance, so this is the expected course: no
      family was stopped by the guard).
  NOTHING IS CONCLUDED WHEN THE SESSION STOPPED (review round 2, R2-R2-r1-M1): when a stop code applies (11 a
      real difference or stop rule 2, 15 the screen disagrees, 13 a defect, or the code the run script stopped
      with, --stop-code), rule 3 and rule 5(a) are 'NOT DECIDED' (the plan: a defect stops the session; the
      consequence of rule 3 cannot be undone).  The search also counts as exhausted only when its checks after the
      families (two paths, and family D's injection where D evaluated) PASSED for every basis and its hit file
      exists; a search killed during those checks is not exhausted (a later run makes them without new candidates).
  exit code (of this command): 11 a real difference or stop rule 2 (NVIDIA's module, my copy or the port);
      15 the 32-bit screen disagrees with my copy; 13 a defect; 21 rule 5(a) holds; 20 hits, none demonstrated;
      14 the search wrote no hit file after it had started counting candidates, so whether there are hits is NOT
      KNOWN (review round 3, R2-R2-r2-m2; the run script ends with 14 then too), or the search's step limit fired
      (coordinator 2026-11-20: plan section 5 read literally, the search is then not exhausted); 0 no hit.  The run script also
      gives 14 for other incomplete steps, and 10 (stopped early).
"""
from __future__ import annotations

import collections
import json
import os
import time

import s3_common as C
from _util import read_json, write_json

TAG = "s4_accurate_d13"                 # search4.DEFAULT_TAG (not imported: this module needs no torch)
BASES = ("X", "Z")
PS_KEYS = ("0.006", "0.003")
FAMILIES = ("S", "T", "D", "A", "B")
FAM_CODE = {"S": 0, "T": 1, "D": 2, "A": 3, "B": 4}
SEARCH_DIR, RULE4_DIR = "search", "rule4"
REF_DIR, CONFIRM_DIR = "ref_nvidia", "confirm_nvidia"
PORT_CHECK_FILE, NVIDIA_PLAN_FILE = "port_check.json", "nvidia_plan.json"
LEDGER_NAME, PASSES_NAME = "s4_rule3_ledger_accurate.json", "s4_passes_not_candidates.json"
SUMMARY_JSON, SUMMARY_TXT = "session4_summary.json", "SESSION4_SUMMARY.txt"
STEP_MEANING = ("STEPS (name, exit code, seconds; 124 = the step's time limit fired (a search that then ended on its own "
                "is said in the FLAGS, with its own exit code), 137 = killed after it, 125 = not started: the session "
                "cap of 540 min; several rows 04_r43 = R4.3 started again inside its limit after its memory guard "
                "stopped it with exit code 6, each start in rule4/r43_starts.json)")
EXIT_TEXT = {0: "no hit", 20: "hits, none demonstrated", 21: "RULE 5(a) HOLDS: a demonstrated case in the Accurate model",
             14: "incomplete: the search wrote no hit file after it had started counting candidates (whether there are "
                 "hits is NOT KNOWN), or the search's step limit was reached (plan section 5: not exhausted)",
             11: "a real difference or stop rule 2 (REGLAS_DE_PARADA.md: everything stops)",
             13: "a defect of a check or of a certificate module", 15: "the 32-bit screen disagrees with my copy",
             10: "stopped early (a refused start, a failed self-check, the port check or the search could not run)"}
STOP_CODES = (10, 11, 13, 15)          # the session stopped: rule 3 and rule 5(a) are not decided (round 2)
VERDICT_STEPS = ("a hit at this p in my copy (double precision)", "R4.2 (NVIDIA's module as shipped)", "R4.3",
                 "R4.4")


def _load(path):
    try:
        return read_json(path)
    except Exception:
        return None


def _hid(h):
    return "%s:%d" % (h["basis"], int(h["record"]))


def _eval_key(h):
    return (FAM_CODE[str(h["family"])], BASES.index(str(h["basis"])), int(h["record"]))


def gather(out, tag=TAG):
    """Every file the summary reads (None when absent)."""
    sd = os.path.join(out, SEARCH_DIR)
    rd = os.path.join(out, RULE4_DIR)
    g = {"search": _load(os.path.join(sd, "%s_summary.json" % (tag,))),
         "hits_file": _load(os.path.join(sd, "%s_hits.json" % (tag,))),
         "nvidia_meta": _load(os.path.join(sd, "%s_hits_for_nvidia.json" % (tag,))),
         "search_defect": _load(os.path.join(sd, "%s_DEFECT.json" % (tag,))),
         "screen_disagrees": _load(os.path.join(sd, "%s_SCREEN_DISAGREES.json" % (tag,))),
         "ledger": _load(os.path.join(sd, LEDGER_NAME)), "passes": _load(os.path.join(sd, PASSES_NAME)),
         "port_check": _load(os.path.join(out, PORT_CHECK_FILE)), "nvidia_plan": _load(os.path.join(out, NVIDIA_PLAN_FILE)),
         "manifest": _load(os.path.join(out, REF_DIR, "MANIFEST.json")),
         "confirm": _load(os.path.join(out, CONFIRM_DIR, "confirm_summary.json")),
         "r43": _load(os.path.join(rd, "r43_results.json")), "r44": _load(os.path.join(rd, "r44_results.json")),
         "rule4_defects": [x for x in (_load(os.path.join(rd, "DEFECT_r43.json")), _load(os.path.join(rd, "DEFECT_r44.json")))
                           if x]}
    g["hits"] = dict((b, list(((g["hits_file"] or {}).get("hits") or {}).get(b) or [])) for b in BASES)
    return g


# ----------------------------------------------------------------------------
# R4.2 from confirm_hits.py
# ----------------------------------------------------------------------------

def r42_lookup(nvidia_meta, confirm, nvidia_plan=None):
    """A function (basis, record, members, p key) -> (True / False / None, reason or None) giving R4.2 of a hit."""
    sent = {}
    truncated = {}
    for b, rows in ((nvidia_meta or {}).get("rows") or {}).items():
        truncated[b] = bool(((nvidia_meta or {}).get("truncated") or {}).get(b))
        for r in rows:
            sent[(b, int(r["record"]))] = sorted(int(m) for m in r["members"])
    got = {}
    for b, lst in ((confirm or {}).get("hits") or {}).items():
        for it in lst:
            got[(b, int(it["record"]))] = it

    def value(basis, record, members, q):
        key = (basis, int(record))
        if key not in sent:
            if nvidia_meta and truncated.get(basis):
                return None, ("not sent to NVIDIA's module: beyond the first %s hits of basis %s in evaluation order "
                              "(PLAN_SESION_4.md section 3)" % (len((nvidia_meta.get("rows") or {}).get(basis) or []), basis))
            return None, "not sent to NVIDIA's module (no file of hits was written for it)"
        if sorted(int(m) for m in members) != sent[key]:
            return None, "the file for NVIDIA's module lists other members for this record (inconsistent)"
        if confirm is None:
            return None, "NVIDIA's module (R4.2) did not run, or its comparison wrote no summary"
        it = got.get(key)
        if it is None:
            return None, "not in the comparison's list of hits"
        if it.get("members") is not None and sorted(int(m) for m in it["members"]) != sent[key]:
            return None, "the comparison lists other members for this record (inconsistent)"
        e = (it.get("per_p") or {}).get(q)
        if e is None:
            return None, "NVIDIA's module was not examined at p=%s (incomplete)" % (q,)
        v = e.get("confirmed_as_shipped")
        if v is None:
            return None, "a run of NVIDIA's at p=%s is missing or not as shipped (incomplete)" % (q,)
        return bool(v), None

    return value


# ----------------------------------------------------------------------------
# verdicts
# ----------------------------------------------------------------------------

def verdicts(hits_by_basis, r43_res, r44_res, r42_value):
    """[{id, basis, record, family, n_faults, members, case, placement, per_p {q: verdict}, demonstrated_at, ...}]
    in evaluation order."""
    r43_items = dict((e["id"], e) for e in ((r43_res or {}).get("items") or []))
    r44_items = (r44_res or {}).get("items") or {}
    flat = []
    for b in BASES:
        for h in hits_by_basis.get(b) or []:
            flat.append(h)
    flat.sort(key=_eval_key)
    out = []
    for h in flat:
        hid = _hid(h)
        e43 = r43_items.get(hid) or {}
        r43 = e43.get("r43") or {"holds": None, "reason": "R4.3 did not run (no results)"}
        rev = e43.get("reevaluation")
        per = {}
        for q in PS_KEYS:
            if rev is not None:
                hit_q, hit_src = bool(((rev.get("per_p") or {}).get(q) or {}).get("hit")), "my copy, re-evaluated in rule 4"
            else:
                hit_q = bool((((h.get("per_p") or {}).get(q)) or {}).get("HIT"))
                hit_src = "the search's double-precision record (R4.3 did not reach this hit)"
            v42, why42 = r42_value(str(h["basis"]), int(h["record"]), h["members"], q)
            v44d = (r44_items.get(hid) or {}).get(q) or {"holds": None, "decided": False,
                                                           "reason": "R4.4 did not run (no results)"}
            v44 = v44d.get("holds") if v44d.get("decided") else None
            steps = [(VERDICT_STEPS[0], hit_q), (VERDICT_STEPS[1], v42), (VERDICT_STEPS[2], r43.get("holds")),
                     (VERDICT_STEPS[3], v44)]
            v = C.verdict(steps)
            v["notes"] = {"hit_from": hit_src, "R4.2": why42, "R4.3": None if r43.get("holds") is not None else r43.get("reason"),
                          "R4.4": None if v44 is not None else v44d.get("reason")}
            per[q] = v
        demo = [q for q in PS_KEYS if per[q]["verdict"] == "demonstrated"]
        item = {"id": hid, "basis": h["basis"], "record": int(h["record"]), "family": h["family"],
                "n_faults": int(h["n_faults"]), "members": [int(m) for m in h["members"]], "per_p": per,
                "demonstrated_at": demo, "demonstrated_at_some_p": bool(demo), "demonstrated_at_both_p": len(demo) == len(PS_KEYS),
                "r43_holds": r43.get("holds"), "r43_min_margin_over_radius": r43.get("min_margin_over_radius"),
                "r43_max_radius": r43.get("max_radius"), "r43_holds_with_numpy_1e-13": r43.get(C.R43_INFO_KEY),
                "margin_f64": h.get("margin_f64"), "symptom_weight": h.get("symptom_weight"),
                "residual_weight": h.get("residual_weight")}
        if h.get("case") is not None:
            item["case"] = h["case"]
            item["placement"] = h.get("placement")
        out.append(item)
    return out


def counts(items, search):
    """Per family and basis: evaluated, hits, demonstrated (some p, both p), not demonstrated, not decided, and the
    failing / undecided steps."""
    fams = (search or {}).get("families") or {}
    out = {}
    for f in FAMILIES:
        out[f] = {}
        for b in BASES:
            mine = [it for it in items if it["family"] == f and it["basis"] == b]
            fs = (fams.get(f) or {}).get(b) or {}
            c = {"evaluated": fs.get("evaluated"), "budget": fs.get("budget"), "end": fs.get("end"), "hits": len(mine),
                 "demonstrated_at_some_p": sum(1 for it in mine if it["demonstrated_at_some_p"]),
                 "demonstrated_at_both_p": sum(1 for it in mine if it["demonstrated_at_both_p"]),
                 "not_demonstrated_at_every_p": sum(1 for it in mine if all(v["verdict"] == "not demonstrated"
                                                                          for v in it["per_p"].values())),
                 "not_decided": sum(1 for it in mine if not it["demonstrated_at_some_p"]
                                    and any(v["verdict"] == "not decided" for v in it["per_p"].values())),
                 "failing_steps": {}, "undecided_steps": {}}
            fail = collections.Counter()
            und = collections.Counter()
            for it in mine:
                for q, v in it["per_p"].items():
                    for s in v["failing_steps"]:
                        fail["%s at p=%s" % (s, q)] += 1
                    for s in v["undecided_steps"]:
                        und["%s at p=%s" % (s, q)] += 1
            c["failing_steps"], c["undecided_steps"] = dict(fail), dict(und)
            out[f][b] = c
    return out


def checks_state(search):
    """(passed, text): the checks after the families (plan sections 1-2: the two paths on every basis; family D's
    fault injection on every basis where family D evaluated candidates) PASSED for every basis of the search.  A
    search killed during them (or skipped by a signal) has not passed them (review round 2, R2-R2-r1-M1)."""
    checks = (search or {}).get("checks")
    if not isinstance(checks, dict):
        return False, "the checks after the families (two paths, family D's injection) did not run (%s)" % (checks,)
    bases = list(((search.get("configuration") or {}).get("bases")) or []) or sorted((search.get("bases") or {}).keys()) \
        or sorted(checks.keys())
    fams = search.get("families") or {}
    missing = []
    for b in bases:
        c = checks.get(b) or {}
        tp = c.get("two_paths") or {}
        evaluated = int((((search.get("bases") or {}).get(b)) or {}).get("evaluated") or 0)
        if not (tp.get("passed") is True or (evaluated == 0 and tp.get("checked") == 0)):
            missing.append("the two paths of basis %s" % (b,))
        d_ev = int((((fams.get("D") or {}).get(b)) or {}).get("evaluated") or 0)
        fd = c.get("family_d_injection")
        if d_ev > 0 or fd is not None:
            if not ((fd or {}).get("passed") is True or (d_ev == 0 and (fd or {}).get("checked") == 0)):
                missing.append("family D's injection of basis %s" % (b,))
    if missing:
        return False, "the checks after the families did not all pass (%s)" % ("; ".join(missing),)
    return True, None


def cap_cut_of(search):
    """Whether the guard of rule 3 stopped a family (review round 3, R1-R1-r2-m1).  The search's summary records it
    ('cap_cut'); a summary without the key gets the same rule: the stop reason is the cap, or the cap is reached
    while some family did not end."""
    search = search or {}
    if "cap_cut" in search:
        return bool(search.get("cap_cut"))
    return (search.get("stop_reason") == "cap of rule 3"
            or bool(search.get("cap_reached") and not search.get("all_families_ended")))


def families_not_ended(search):
    """'<family> <basis>' of every family of the search's summary that did not end, in the plan's order ([] when the
    summary lists no families)."""
    fams = (search or {}).get("families") or {}
    if not fams:
        return []
    bases = list((((search or {}).get("configuration") or {}).get("bases")) or BASES)
    return ["%s %s" % (f, b) for f in FAMILIES for b in bases if not (((fams.get(f) or {}).get(b)) or {}).get("done")]


def search_state(search, hits_file_present=True):
    """(exhausted, text) for rule 3 (plan section 5).  Exhausted (cap reached, or every family ended) only when the
    checks after the families passed for every basis and the search wrote its hit file (review round 2).  At the
    cap, the text says '(the last family in the order was cut)' only when the guard of rule 3 stopped a family;
    when every family ended on its own exactly at the cap it says so (review round 3, R1-R1-r2-m1)."""
    if not search:
        return False, "the search did not run (no summary): nothing is decided about rule 3"
    if search.get("error") and not search.get("families"):
        return False, "the search was refused or stopped before its families (%s)" % (search.get("error"),)
    led = search.get("ledger") or {}
    ended = bool(search.get("cap_reached")) or bool(search.get("finished") and search.get("all_families_ended"))
    if ended:
        ok, why = checks_state(search)
        if ok and not hits_file_present:
            ok, why = False, "the search wrote no hit file"
        if not ok:
            return False, ("NOT DECIDED: the search ended (%s), but %s: rule 3 is not applied in this run; a later run "
                           "of session 4 makes the checks without new candidates (plan section 1, earlier runs)"
                           % ("the cap of rule 3 was reached" if search.get("cap_reached") else "every family ended", why))
    if search.get("cap_reached"):
        if cap_cut_of(search):
            left = families_not_ended(search)
            return True, ("THE LEDGER OF RULE 3 REACHED THE CAP OF %s and its guard stopped the search (the last family "
                          "in the order was cut%s): rule 3 stops the search in the Accurate model as it says"
                          % (led.get("cap"), "" if not left else "; not ended: %s" % (", ".join(left),)))
        return True, ("THE LEDGER OF RULE 3 REACHED THE CAP OF %s exactly as every family ended on its own (budget "
                      "used, candidates exhausted or steps made; %s counted in all: the prior %s and %s in this run's "
                      "folder; no family was stopped by the guard): rule 3 stops the search in the Accurate model as "
                      "it says"
                      % (led.get("cap"), led.get("total_counted"), led.get("prior_evaluations"),
                         led.get("evaluations_started")))
    if search.get("finished") and search.get("all_families_ended"):
        return True, ("every family ended below the cap (%s of %s counted, %s left): the search fixed by "
                      "PLAN_SESION_4.md is exhausted; without a demonstrated case rule 3 stops the search in the "
                      "Accurate model, and the unused part of the cap is never spent later (plan section 5)"
                      % (led.get("total_counted"), led.get("cap"), led.get("allowance_left")))
    return False, ("the search is NOT exhausted (%s): rule 3 does not stop the Accurate model; a later run of session "
                   "4 continues it (plan section 1, earlier runs)"
                   % (search.get("stop_reason") or search.get("error") or "it did not finish: no exit code in its summary",))


def rule5a(items, exhausted):
    if any(it["demonstrated_at_some_p"] for it in items):
        return True, None
    und = [it["id"] for it in items if any(v["verdict"] == "not decided" for v in it["per_p"].values())]
    if und:
        return None, ("not decided: %d hits are 'not decided' at some p (first: %s); they may be demonstrated in a later "
                      "run without new candidates (plan section 1)" % (len(und), ", ".join(und[:5])))
    if not exhausted:
        return None, "not decided: the search is not exhausted (a later run of session 4 continues it)"
    return False, None


def stop_code(g, run_script_code=None):
    """The code with which the session STOPPED, or None (review round 2, R2-R2-r1-M1): 11 a real difference on
    NVIDIA's module or stop rule 2 (my copy or the port); 15 the 32-bit screen disagrees with my copy (the port
    check of step 01 or the search); 13 a defect (of the search, of the file for NVIDIA's module, of a rule-4 step);
    otherwise the code the run script stopped with (10, 11, 13, 15; --stop-code), when it gives one."""
    s = g["search"] or {}
    pc = g["port_check"] or {}
    conf = g["confirm"] or {}
    if conf.get("hard"):
        return 11

    def rule2_in_port_check(b):
        # as session4.cmd_port_check: my copy's correction is rule 2; the port's counts only when its logits are all
        # finite (a non-finite port disagrees with my copy: 15, below)
        z = b.get("zero_syndrome_decisions_on") or {}
        if int(z.get("my_copy_f64") or 0) > 0:
            return True
        return int(z.get("screen") or 0) > 0 and not int(b.get("non_finite_screen_logits") or 0)

    if s.get("rule2_violated") or any(rule2_in_port_check(b) for b in (pc.get("bases") or {}).values()):
        return 11
    if s.get("exit_code") == 15 or g["screen_disagrees"] or (pc and pc.get("passed") is False):
        return 15
    if g["search_defect"] or g["rule4_defects"] or s.get("exit_code") == 5 or (g.get("nvidia_plan") or {}).get("defect"):
        return 13
    try:
        rc = int(run_script_code) if run_script_code not in (None, "") else None
    except (TypeError, ValueError):
        rc = None
    if rc in STOP_CODES:
        return rc
    return None


def hits_not_known(g):
    """True when the search wrote no hit file after it had started counting candidates (its ledger exists, or its
    summary lists its families): whether there are hits is then NOT KNOWN (they may be in its checkpoint).  One
    rule for the exit code, the text and the list of what is incomplete (review round 2, R2-R2-r1-m5; round 3,
    R2-R2-r2-m2)."""
    s = g.get("search") or {}
    return g.get("hits_file") is None and bool(s.get("families") or g.get("ledger"))


STEP_LIMIT_RULE3 = ("NOT DECIDED: the search's step limit was reached (timeout's exit code %d for step 02 in steps.tsv); "
                    "plan section 5 says 'If the search's step limit is reached, ... the search is then not exhausted', "
                    "read literally even when the search ended on its own after the signal (coordinator, 2026-11-20): "
                    "rule 3 is not applied in this run; a later run of session 4 continues it (plan section 1, earlier "
                    "runs)")
STEP_LIMIT_REASON = "the search's step limit was reached (timeout's exit code %d): the search is not exhausted"


def step_limit_fired(steps_tsv, name="02_search"):
    """timeout's exit code (124, or 137 after its kill) when the LAST line of step <name> in steps.tsv says that the
    step's limit fired; None otherwise, or when there is no steps.tsv (coordinator, 2026-11-20: plan section 5 read
    literally; reports/16_session4_implementation_notes.md R3.2(1) and Round 4).  The last line decides: a rerun of
    step 02 on a machine that keeps the folder appends its own line."""
    if not steps_tsv or not os.path.isfile(steps_tsv):
        return None
    last = None
    with open(steps_tsv, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0].strip() == name:
                last = parts[1].strip()
    return int(last) if last in ("124", "137") else None


def session_code(g, items, r5a, run_script_code=None, fired=None):
    c = stop_code(g, run_script_code)
    if c is not None:
        return c
    if r5a is True:
        return 21
    if items:
        return 20
    if hits_not_known(g) or fired is not None:
        # review round 3, R2-R2-r2-m2: 'no hit' (0) would contradict the text; the run script ends with 14 too.
        # Coordinator 2026-11-20: also when the search's step limit fired (not exhausted, plan section 5)
        return 14
    return 0


def incomplete_reasons(g, items):
    out = []
    s = g["search"]
    if not g["port_check"]:
        out.append("the port check of step 01 did not run")
    if not s:
        out.append("the search did not run")
        return out
    if not s.get("finished"):
        out.append("the search did not finish (%s)" % (s.get("stop_reason") or s.get("error"),))
    if hits_not_known(g):
        # it had started counting candidates (its ledger exists): review round 2, R2-R2-r1-m5
        out.append("the search wrote no hit file: whether there are hits is not known (they may be in its checkpoint)")
    ok, why = checks_state(s)
    if not ok:
        out.append(why)
    r43 = g.get("r43") or {}
    if items and (r43.get("family_d_injection") or {}).get("unchecked"):
        out.append("family D's injection: %s" % ((r43.get("family_d_injection") or {}).get("unchecked"),))
    if items:
        if not g["confirm"]:
            out.append("R4.2: NVIDIA's module did not run on the hits, or its comparison wrote no summary")
        elif g["confirm"].get("incomplete") or g["confirm"].get("errors"):
            out.append("R4.2: the comparison with NVIDIA's module is incomplete (exit code %s)" % (g["confirm"].get("exit_code"),))
        if (g["nvidia_meta"] or {}).get("truncated") and any((g["nvidia_meta"].get("truncated") or {}).values()):
            out.append("R4.2: hits beyond the first 2,000 of a basis were not sent to NVIDIA's module (plan section 3)")
        if not g["r43"]:
            out.append("R4.3 did not run")
        elif not g["r43"].get("complete"):
            out.append("R4.3 did not reach every hit (%s)" % (g["r43"].get("cut"),))
        if not g["r44"]:
            out.append("R4.4 did not run")
        elif not g["r44"].get("complete"):
            out.append("R4.4 did not reach every (hit, p) (%s)" % (g["r44"].get("cut"),))
        if g["r44"] and g["r44"].get("not_decided_more_events"):
            out.append("R4.4: %s (hit, p) have more than %s events (not decided)" % (g["r44"]["not_decided_more_events"],
                                                                                   g["r44"].get("max_events")))
    return out


# ----------------------------------------------------------------------------
# the summary
# ----------------------------------------------------------------------------

def summarize(out, args, tag=TAG):
    """Writes session4_summary.json and SESSION4_SUMMARY.txt into out; returns (exit code, summary dict)."""
    g = gather(out, tag)
    r42v = r42_lookup(g["nvidia_meta"], g["confirm"], g["nvidia_plan"])
    items = verdicts(g["hits"], g["r43"], g["r44"], r42v)
    run_script_code = getattr(args, "stop_code", None)
    fired = step_limit_fired(getattr(args, "steps_tsv", None))
    stopped = stop_code(g, run_script_code)
    if stopped is not None:
        # review round 2, R2-R2-r1-M1: the session stopped: nothing is concluded about rule 3 or rule 5(a)
        why = "the session stopped (exit %d: %s)" % (stopped, EXIT_TEXT.get(stopped, "stopped"))
        exhausted, rule3_text = False, "NOT DECIDED: %s; rule 3 is not applied" % (why,)
        r5a, r5a_reason = None, "not decided: %s" % (why,)
    else:
        exhausted, rule3_text = search_state(g["search"], hits_file_present=g["hits_file"] is not None)
        if fired is not None and exhausted:
            # coordinator 2026-11-20: plan section 5 read literally (the step limit was reached: not exhausted)
            exhausted, rule3_text = False, STEP_LIMIT_RULE3 % (fired,)
        r5a, r5a_reason = rule5a(items, exhausted)
    code = session_code(g, items, r5a, run_script_code, fired=fired)
    demo = [it for it in items if it["demonstrated_at_some_p"]]
    S = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": "PLAN_SESION_4.md",
         "status": getattr(args, "status", ""), "reason": getattr(args, "reason", ""),
         "rules_sha256": getattr(args, "rules_sha", ""), "plan_sha256": getattr(args, "plan_sha", ""),
         "plan_sha256_pinned_in_the_code": getattr(args, "plan_pin", ""),
         "code_hash_of_src_and_vm": getattr(args, "code_hash", ""), "gpu": getattr(args, "gpu", ""),
         "minutes": getattr(args, "minutes", ""), "declared_earlier_runs": getattr(args, "declared", ""),
         "exit_code": code, "exit_meaning": EXIT_TEXT.get(code),
         "stopped_with": stopped, "run_script_stop_code": run_script_code or None,
         "rule5": {"a": r5a, "a_reason": r5a_reason,
                   "b_and_c": "not re-evaluated in session 4 (decided in session 3 for the Fast model; plan section 4)"},
         "rule3": {"search_exhausted": exhausted, "text": rule3_text},
         "hits_file_present": g["hits_file"] is not None, "search_summary_present": g["search"] is not None,
         "hits_not_known": hits_not_known(g),
         "hits_total": len(items), "demonstrated_cases": len(demo),
         "demonstrated_at_both_p": sum(1 for it in demo if it["demonstrated_at_both_p"]),
         "smallest_number_of_faults_of_a_demonstrated_case": min([it["n_faults"] for it in demo]) if demo else None,
         "counts_per_family_and_basis": counts(items, g["search"]), "hits": items,
         "incomplete": ([STEP_LIMIT_REASON % (fired,)] if fired is not None else []) + incomplete_reasons(g, items),
         "search_step_limit_fired": fired}
    s = g["search"] or {}
    S["search"] = dict((k, s.get(k)) for k in ("exit_code", "finished", "stop_reason", "cap_reached", "cap_cut",
                                               "all_families_ended",
                                               "resume", "numbers_as_planned", "differences_from_plan", "hits_total",
                                               "evaluated_total", "evaluated_in_this_run", "rule2_violated", "error",
                                               "code_fingerprint", "weights_sha256", "margin", "budget_total", "seconds",
                                               "batch", "input_sha256", "prior_info", "checks", "screen", "cases",
                                               "family_t_check", "zero_syndrome", "versions"))
    S["search"]["families"] = s.get("families")
    S["search"]["bases"] = s.get("bases")
    S["search"]["path_finder"] = s.get("path_finder")
    S["search"]["world"] = s.get("world")
    S["search"]["timing"] = s.get("timing")
    S["screen_report"] = s.get("screen_report")
    S["port_check"] = g["port_check"]
    S["ledger"] = g["ledger"]
    S["passes_not_candidates"] = (g["passes"] or {}).get("counts")
    S["nvidia"] = {"plan": g["nvidia_plan"], "hits_file": dict((k, (g["nvidia_meta"] or {}).get(k)) for k in (
        "file", "file_sha256", "bases", "n_rows", "hits_per_basis", "hits_sent_per_basis", "truncated", "note")),
        "manifest": dict((k, (g["manifest"] or {}).get(k)) for k in ("device", "variants", "shots", "calib_shots",
                                                                     "deployed_tier", "compiled_mode_confirmed",
                                                                     "exact_tier_complete", "nvidia_commit", "no_zero_row",
                                                                     "shots_file_sha256", "problems")),
        "confirm": dict((k, (g["confirm"] or {}).get(k)) for k in ("exit_code", "verdict", "hard", "incomplete", "errors",
                                                                   "flags", "hits_examined", "hits_confirmed_as_shipped",
                                                                   "margin", "no_zero_row", "zero_syndrome_row",
                                                                   "lp_mode"))}
    S["r43"] = dict((k, v) for k, v in (g["r43"] or {}).items() if k != "items")
    S["r44"] = dict((k, v) for k, v in (g["r44"] or {}).items() if k != "items")
    S["defects"] = {"search": g["search_defect"], "rule4": g["rule4_defects"],
                    "screen_disagrees": g["screen_disagrees"]}
    write_json(os.path.join(out, SUMMARY_JSON), S)
    text = render(S, args)
    with open(os.path.join(out, SUMMARY_TXT), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return code, S


def _yn(v):
    return {True: "YES", False: "no"}.get(v, "NOT DECIDED")


def _dsum(d):
    d = d or {}
    if not d.get("n"):
        return "none"
    return "n %s, largest %.3g, 99.9%% %.3g, median %.3g" % (d.get("n"), float(d.get("largest") or 0.0),
                                                           float(d.get("q999") or 0.0), float(d.get("median") or 0.0))


def render(S, args):
    L = []
    add = L.append
    s = S["search"]
    add("IDEA A -- SESSION 4 SUMMARY (PLAN_SESION_4.md: the Accurate model's own search at d = 13, T = 13; rule 4 on its "
        "hits; rule 5(a))")
    add("written (UTC): %s" % (S["written_utc"],))
    add("status       : %s" % (S["status"] or "?",))
    if S["reason"]:
        add("reason       : %s" % (S["reason"],))
    add("minutes used : %s; graphics card: %s" % (S["minutes"], S["gpu"]))
    add("REGLAS_DE_PARADA.md SHA-256: %s" % (S["rules_sha256"],))
    add("PLAN_SESION_4.md    SHA-256: %s (pinned in src/session4.py: %s)" % (S["plan_sha256"], S["plan_sha256_pinned_in_the_code"]))
    add("code: hash of src/ and vm/ %s; fingerprint of the search's code %s" % (S["code_hash_of_src_and_vm"],
                                                                               s.get("code_fingerprint")))
    add("earlier runs of session 4 declared by the run script: %s" % (S["declared_earlier_runs"],))
    steps_tsv = getattr(args, "steps_tsv", None)
    if steps_tsv and os.path.isfile(steps_tsv):
        add("")
        add(STEP_MEANING)
        with open(steps_tsv, "r", encoding="utf-8") as f:
            for line in f:
                add("  " + line.rstrip("\n").replace("\t", "    "))
    add("")
    add("RULE 5(a): a demonstrated case in the Accurate model (d = 13): %s" % (_yn(S["rule5"]["a"]),))
    if S["rule5"]["a_reason"]:
        add("  (%s)" % (S["rule5"]["a_reason"],))
    add("  demonstrated cases: %s (at both p: %s); smallest number of faults of a demonstrated case: %s"
        % (S["demonstrated_cases"], S["demonstrated_at_both_p"], S["smallest_number_of_faults_of_a_demonstrated_case"]))
    add("  rule 5(b) and 5(c): %s" % (S["rule5"]["b_and_c"],))
    add("RULE 3: %s" % (S["rule3"]["text"],))
    if S["incomplete"]:
        add("INCOMPLETE: " + "; ".join(S["incomplete"]))
    add("")
    add("THE SEARCH (plan sections 1-2)")
    if not s.get("exit_code") and s.get("exit_code") != 0:
        add("  the search's summary has no exit code of its own (it did not run, or it was killed before its end)")
    add("  exit code %s; finished %s; stop reason %s; cap reached %s (a family stopped by its guard %s); all families "
        "ended %s; start: %s" % (s.get("exit_code"), s.get("finished"), s.get("stop_reason"), s.get("cap_reached"),
                                 s.get("cap_cut"), s.get("all_families_ended"), s.get("resume")))
    add("  numbers as the plan fixes them: %s%s; weights %s; margin %s" % (
        s.get("numbers_as_planned"), "" if s.get("numbers_as_planned") is not False else
        " (differs in %s)" % (s.get("differences_from_plan"),), s.get("weights_sha256"), s.get("margin")))
    for b, z in sorted(((s.get("zero_syndrome") if isinstance(s.get("zero_syndrome"), dict) else {}) or {}).items()):
        add("  stop rule 2, basis %s: decisions equal to 1 on the zero syndrome: my copy %s, the port %s"
            % (b, ((z or {}).get("my_copy_f64") or {}).get("n_decisions_on"), ((z or {}).get("port") or {}).get("n_decisions_on")))
    cnt = S["counts_per_family_and_basis"]
    fams = s.get("families") or {}
    for f in FAMILIES:
        for b in BASES:
            fs = (fams.get(f) or {}).get(b) or {}
            c = (cnt.get(f) or {}).get(b) or {}
            add("  family %s basis %s: %s evaluated of budget %s (%s); hits %s; demonstrated %s (both p %s); not "
                "demonstrated %s; not decided %s" % (f, b, fs.get("evaluated"), fs.get("budget"), fs.get("end"),
                                                    c.get("hits"), c.get("demonstrated_at_some_p"),
                                                    c.get("demonstrated_at_both_p"), c.get("not_demonstrated_at_every_p"),
                                                    c.get("not_decided")))
            if c.get("failing_steps"):
                add("      failing steps: %s" % (json.dumps(c["failing_steps"], sort_keys=True),))
            if c.get("undecided_steps"):
                add("      steps not decided: %s" % (json.dumps(c["undecided_steps"], sort_keys=True),))
            st = fs.get("stats") or {}
            if f == "T" and st:
                add("      images possible %s of %s; not possible by reason %s" % (st.get("images_possible"), st.get("cases"),
                                                                              json.dumps(st.get("not_possible_by_reason"),
                                                                                         sort_keys=True)))
            if f == "D" and st:
                add("      cases reached %s of %s (not reached %s, completed %s); placements in the domains reached %s, "
                    "looked at %s, possible %s, family T's own skipped %s; generation %.0f s"
                    % (st.get("cases_reached"), st.get("cases"), st.get("cases_not_reached"), st.get("cases_completed"),
                       st.get("placements_in_the_domains_reached"), st.get("placements_looked_at"),
                       st.get("placements_possible"), st.get("t_placements_skipped"),
                       float(st.get("generation_seconds") or 0.0)))
                add("      placements not possible, by reason: %s" % (json.dumps(st.get("not_possible_by_reason"),
                                                                              sort_keys=True),))
            if f == "A":
                pf = (s.get("path_finder") or {}).get(b) or {}
                if pf:
                    add("      W_min %s; paths kept %s (at W_min %s, above %s); largest weight taken %s, used %s; paths "
                        "dropped (no mechanism %s, a repeated edge or mechanism %s); %s runs, %s distinct paths found "
                        "(%s at W_min); %.0f s" % (pf.get("w_min"), pf.get("kept_paths"), pf.get("kept_at_w_min"),
                                                   pf.get("kept_above_w_min"), pf.get("largest_weight_taken"),
                                                   st.get("largest_weight_used"), pf.get("paths_dropped_no_mechanism"),
                                                   pf.get("paths_dropped_repeated_edge"), pf.get("runs"),
                                                   pf.get("distinct_paths_found"), pf.get("distinct_paths_found_at_w_min"),
                                                   float(pf.get("seconds") or 0.0)))
            if f == "B" and st:
                add("      steps made %s of at most %s; seeds %s; budget %s (the plan's %s + moved in %s); kept moves %s"
                    % (st.get("steps_completed"), st.get("max_steps"), st.get("seeds"), st.get("budget"),
                       st.get("budget_of_the_plan"), json.dumps(st.get("budget_moved_in"), sort_keys=True),
                       st.get("kept_moves")))
    for b, r in sorted((s.get("bases") or {}).items()):
        add("  basis %s: %s evaluated; hits %s; both fail %s; a decision inside the margin %s; per p %s"
            % (b, r.get("evaluated"), r.get("hits_any_p"), r.get("both_fail_any_p"), r.get("inside_margin"),
               json.dumps(r.get("per_p"), sort_keys=True)))
        for f in FAMILIES:
            pf = (r.get("per_family") or {}).get(f) or {}
            if pf.get("hits"):
                add("    family %s hits by size: %s" % (f, json.dumps(pf.get("hits_by_size"), sort_keys=True)))
    add("")
    add("THE 32-BIT SCREEN (plan section 2)")
    sc = S.get("screen_report") or {}
    add("  %s" % (sc.get("statement") or "no screen report",))
    tot = sc.get("total") or {}
    add("  re-evaluated in double precision %s: screen hits %s, a screen decision inside the margin %s, the 1 %% sample "
        "%s; screen hits that are not hits in double precision %s"
        % (tot.get("reevaluated"), tot.get("screen_hit"), tot.get("screen_decision_inside_the_margin"),
           tot.get("sample_1_percent"), tot.get("screen_hits_not_hits_in_double_precision")))
    add("  Delta_near (|logit_64| < 1; limit 1e-3): %s" % (_dsum(sc.get("delta_near")),))
    add("  Delta_all (all decisions; limit 0.01): %s" % (_dsum(sc.get("delta_all")),))
    for b, r in sorted((s.get("bases") or {}).items()):
        for f in FAMILIES:
            pf = (r.get("per_family") or {}).get(f) or {}
            if pf.get("reevaluated"):
                add("    basis %s family %s: re-evaluated %s; Delta_near %s; Delta_all %s"
                    % (b, f, pf.get("reevaluated"), _dsum(pf.get("delta_near")), _dsum(pf.get("delta_all"))))
    scr = (s.get("screen") or sc.get("screen") or {})
    add("  the screen: %s, %s, on the graphics card %s (%s); TensorFloat-32 probe exact %s"
        % (scr.get("what"), scr.get("dtype"), scr.get("on_gpu"), scr.get("gpu_name"), scr.get("tf32_probe_exact")))
    pc = S.get("port_check") or {}
    if pc:
        add("  step 01's port check: passed %s; %s" % (pc.get("passed"), "; ".join(
            "basis %s: %s inputs, Delta_near largest %s, Delta_all largest %s, %s violating a limit"
            % (b, v.get("inputs"), (v.get("delta_near") or {}).get("largest"), (v.get("delta_all") or {}).get("largest"),
               v.get("inputs_violating_a_limit")) for b, v in sorted((pc.get("bases") or {}).items()))))
    else:
        add("  step 01's port check: not run")
    if (S.get("defects") or {}).get("screen_disagrees"):
        add("  SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY: %s"
            % (json.dumps(S["defects"]["screen_disagrees"].get("candidates", [])[:1], default=str)[:1500],))
    add("")
    add("RULE 4 ON THE HITS (plan section 3)")
    nv = S["nvidia"]
    hf = nv.get("hits_file") or {}
    if not S["hits_total"] and not S.get("hits_file_present"):
        # review round 2, R2-R2-r1-m5: without the hit file, whether there are hits is not known once the search had
        # started counting candidates (its ledger exists); before that there can be none.  Round 3 (R2-R2-r2-m2): the
        # same rule as the exit code (hits_not_known)
        if not S.get("hits_not_known"):
            add("  no hit file: the search counted no candidate (%s); NVIDIA's code was not run, R4.3 and R4.4 were not "
                "run" % (s.get("stop_reason") or s.get("error") or "it did not run",))
        else:
            add("  the search wrote no hit file (it did not finish: %s): whether there are hits is NOT KNOWN (they may "
                "be in its checkpoint); NVIDIA's code was not run, R4.3 and R4.4 were not run"
                % (s.get("stop_reason") or s.get("error") or "killed before writing it",))
    elif not S["hits_total"]:
        add("  no hit: NVIDIA's code was not downloaded or run, R4.3 and R4.4 were not run")
    else:
        add("  R4.2: file for NVIDIA's module %s (SHA-256 %s): bases %s, %s rows, hits %s, sent %s, truncated %s"
            % (hf.get("file"), hf.get("file_sha256"), hf.get("bases"), hf.get("n_rows"), json.dumps(hf.get("hits_per_basis")),
               json.dumps(hf.get("hits_sent_per_basis")), json.dumps(hf.get("truncated"))))
        man = nv.get("manifest") or {}
        cf = nv.get("confirm") or {}
        add("        NVIDIA's dump: deployed tier %s, compiled mode confirmed %s, exact tier complete %s, no zero row %s, "
            "commit %s" % (man.get("deployed_tier"), man.get("compiled_mode_confirmed"), man.get("exact_tier_complete"),
                           man.get("no_zero_row"), man.get("nvidia_commit")))
        add("        comparison: exit code %s; %s; confirmed as shipped %s of %s; zero-syndrome row: %s"
            % (cf.get("exit_code"), cf.get("verdict"), cf.get("hits_confirmed_as_shipped"), cf.get("hits_examined"),
               cf.get("zero_syndrome_row")))
        for t in (cf.get("hard") or [])[:20]:
            add("        HARD: %s" % (t,))
        for t in (cf.get("incomplete") or [])[:10]:
            add("        incomplete: %s" % (t,))
        r43 = S.get("r43") or {}
        be = r43.get("backend") or {}
        add("  R4.3: %s hits; certified %s, failed %s, not decided %s (not reached %s); %.0f s of certificates of the %s "
            "min budget%s" % (r43.get("n_hits"), r43.get("certified"), r43.get("failed"), r43.get("not_decided"),
                              r43.get("not_reached"), float(r43.get("certificate_seconds") or 0.0), r43.get("budget_min"),
                              "" if not r43.get("cut") else "; CUT: %s" % (r43["cut"],)))
        add("        order: %s" % (r43.get("order"),))
        add("        rigorous library: %s %s%s; gmpy2 pinned %s (installed version is the pin: %s); the fallback: %s"
            % (be.get("name"), be.get("version"), "" if not be.get("mpfr_version") else " (MPFR %s)" % (be["mpfr_version"],),
               be.get("gmpy2_pin"), be.get("gmpy2_is_the_pinned_version"), be.get("fallback")))
        add("        information (the version that assumes 1e-13 for numpy's tanh and exp): %s"
            % (json.dumps(dict((k, v) for k, v in (r43.get("numpy_1e13_information") or {}).items() if k != "note")),))
        add("        two paths: %s; checked in the R4.3 step: %s" % ((r43.get("two_path") or {}).get("search_coverage"),
                                                                    (r43.get("two_path") or {}).get("checked_in_this_step")))
        fdi = r43.get("family_d_injection") or {}
        if fdi:
            add("        family D's fault injection on the D hits the search did not check (plan section 1): %s"
                % (json.dumps(dict((k, v) for k, v in fdi.items() if k != "per_basis"), sort_keys=True, default=str),))
        add("        the re-evaluation differs from the search's record (information): %s"
            % (json.dumps(r43.get("reevaluation_differs_from_the_search (information)")),))
        r44 = S.get("r44") or {}
        mem = r44.get("memory") or {}
        add("  R4.4: max events %s (memory available %s bytes, needed %s: condition holds %s); %s (hit, p): holds %s, does "
            "not hold %s, not decided %s (more events %s, not reached %s)%s"
            % (r44.get("max_events"), mem.get("memory_available_bytes"), mem.get("memory_needed_bytes"),
               mem.get("condition_holds"), r44.get("n_hit_p"), r44.get("holds"), r44.get("does_not_hold"),
               r44.get("not_decided"), r44.get("not_decided_more_events"), r44.get("not_reached"),
               "" if not r44.get("cut") else "; CUT: %s" % (r44["cut"],)))
        add("  the hits (evaluation order; the first 60):")
        for it in S["hits"][:60]:
            add("    %s %s family %s, %d faults, members %s%s: %s" % (
                it["id"], "DEMONSTRATED at %s" % (",".join(it["demonstrated_at"]),) if it["demonstrated_at"] else "",
                it["family"], it["n_faults"], it["members"],
                (" (case %s, placement %s)" % (it.get("case"), json.dumps(it.get("placement")))) if it.get("case") else "",
                "; ".join("p=%s %s%s" % (q, v["verdict"], (" (%s)" % ", ".join(v["failing_steps"] or v["undecided_steps"]))
                                         if v["verdict"] != "demonstrated" else "") for q, v in sorted(it["per_p"].items()))))
    add("")
    add("RULE 3 LEDGER OF THE ACCURATE MODEL (cap 500,000)")
    led = S.get("ledger") or {}
    pri = s.get("prior_info") or {}
    if led:
        add("  prior %s (session 3: %s; earlier runs of session 4: %s) + started in this run's folder %s = %s of %s"
            % (led.get("prior_evaluations"), pri.get("session3_prior"), pri.get("earlier_session4_evaluations"),
               led.get("evaluations_started"), int(led.get("prior_evaluations") or 0) + int(led.get("evaluations_started") or 0),
               led.get("cap")))
        e4 = pri.get("earlier_session4_ledger")
        if e4:
            add("  earlier session-4 ledger: %s (SHA-256 %s): prior %s + started %s" % (os.path.basename(str(e4.get("file"))),
                                                                                    e4.get("sha256"), e4.get("prior_evaluations"),
                                                                                    e4.get("evaluations_started")))
        if pri.get("note"):
            add("  note: %s" % (pri["note"],))
    else:
        add("  no ledger was written (the search did not start counting)")
    add("  passes that are not candidates (counted apart, never in the ledger): %s"
        % (json.dumps(S.get("passes_not_candidates"), sort_keys=True),))
    add("")
    add("INPUTS AND TIMES")
    for k, v in sorted(((s.get("input_sha256") or {})).items()):
        add("  input %s: SHA-256 %s" % (k, v))
    w = s.get("world") or {}
    if w:
        add("  set-up of the search (s): %s" % (json.dumps(dict((k, round(float(v), 1)) for k, v in (w.get("timing") or {}).items()),
                                                           sort_keys=True),))
        for b, t in sorted((w.get("tables") or {}).items()):
            add("  explanation table basis %s: %s locations, %s ambiguous, %.0f s" % (b, t.get("distinct_locations"),
                                                                                     t.get("ambiguous_locations"),
                                                                                     float(t.get("seconds") or 0.0)))
    if s.get("timing"):
        add("  the search's parts (s): %s" % (json.dumps(dict((k, round(float(v), 1)) for k, v in s["timing"].items()),
                                                         sort_keys=True),))
    add("  the search step in all: %s s" % (s.get("seconds"),))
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
    add("Exit code of this summary: %s (%s).  0 no hit; 14 incomplete (no hit file after the search had started "
        "counting, so whether there are hits is not known; or the search's step limit was reached); 20 hits, none demonstrated; 21 rule 5(a) holds; 11 a real difference or stop "
        "rule 2; 13 a defect; 15 the 32-bit screen disagrees with my copy" % (S["exit_code"], S["exit_meaning"]))
    add("Nothing was shut down or deleted by the session.  Nothing was published.")
    return "\n".join(L) + "\n"
