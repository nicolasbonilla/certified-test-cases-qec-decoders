#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s7_summary.py -- the summary and the exit code of each part of session 7 (PLAN_SESION_7.md sections 5 and 6, sixth
text of 2026-11-25).  It ONLY READS FILES and applies the rules of s7_core.py: no network, no matcher, and the
standard library only, so that the whole summary can be checked anywhere on made-up files (tests/test_session7.py
--pure).

  part A   reads <out>/candidates/ (the gate, the results of the 148 candidates, the hits), <out>/rule4/ (R4.3, R4.4),
           and the ledger; writes session7a_summary.json and SESSION7A_SUMMARY.txt
  part B   reads part A's files in session7_prior/ (they travelled with the code dataset) and its own R4.2 files in
           <out>/nvidia_d21/; writes session7b_summary.json and SESSION7B_SUMMARY.txt, with 'certified at p = 0.006'
           per hit

Exit code (plan section 6): part A: 0 no hit; 20 hits, none with the two proofs; 21 at least one hit with the two
proofs; 14 something not decided; 10, 11, 13 a stop.  Part B: 20 none certified; 21 at least one certified at
p = 0.006; 14 R4.2 not decided; 10, 11, 13 a stop.
"""
from __future__ import annotations

import json
import os
import time

import s7_core as K

write_json = K.write_json_strict


def _load(*parts):
    try:
        with open(os.path.join(*parts), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _lines(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    except Exception:
        return []


def gather(out, part, prior_dir=None, inputs_dir=None):
    """Every file the summary reads (None when absent).  In part B the files of part A come from prior_dir."""
    part = str(part)
    if part == "b":
        a = lambda name, *sub: _load(prior_dir, name) if prior_dir else None
    else:
        a = lambda name, *sub: _load(out, *(sub + (name,)))
    nd = K.nvidia_dir(out)
    g = {"part": part, "ledger": _load(out, K.LEDGER_NAME),
         "inputs_check": _load(out, "inputs_check.json"),
         "gate": a(K.GATE_FILE, "candidates"), "results": a(K.RESULTS_FILE, "candidates"),
         "hits": a(K.HITS_FILE, "candidates"), "r43": a("r43_results.json", "rule4"), "r44": a("r44_results.json", "rule4"),
         "r43_starts": _load(out, "rule4", "r43_starts.json"),
         "defects": [x for x in (_load(out, "DEFECT_candidates.json"), _load(out, "rule4", "DEFECT_r43.json"),
                                 _load(out, "rule4", "DEFECT_r44.json"), _load(out, "DEFECT_b_plan.json")) if x],
         "summary_a": _load(prior_dir, K.SUMMARY_A_JSON) if (part == "b" and prior_dir) else None,
         "nvidia_meta": _load(nd, "%s_hits_for_nvidia.json" % (K.NVIDIA_TAG,)), "nvidia_plan": _load(nd, "nvidia_plan.json"),
         "r42_outcome": _load(nd, "r42_outcome.json"), "manifest": _load(nd, "ref_nvidia", "MANIFEST.json"),
         "confirm": _load(nd, "confirm_nvidia", "confirm_summary.json"),
         "candidates_file": _load(inputs_dir, K.CANDIDATES_FILE) if inputs_dir else None}
    return g


def candidates_of(g):
    """The 148 candidates of the file (s7_core.load_candidates); when the file is not at hand, the evaluated ones."""
    if g.get("candidates_file") is not None:
        try:
            return K.load_candidates(g["candidates_file"])[0]
        except Exception:
            pass
    return [{"id": r["id"], "family": r["family"], "basis": r["basis"], "positions": r["positions"],
             "n_faults": r["n_faults"], "prediction": r["prediction"], "source": r.get("source"),
             "file_index": r["file_index"], "record": r["record"]} for r in ((g.get("results") or {}).get("results") or [])]


def stop_of(g, code_text):
    """(the code with which the run STOPPED or None, why): the run script's own stop code (10, 11, 13) when it gives
    one; else 11 when the files show stop rule 2 or a failed hard check of R4.2, 13 when they show a defect."""
    try:
        rc = int(code_text) if code_text not in (None, "") else None
    except (TypeError, ValueError):
        rc = None
    oc = (g.get("r42_outcome") or {}).get("outcome")
    if (g.get("confirm") or {}).get("hard") or oc == K.R42_HARD:
        return 11, "a hard check of R4.2 failed (NVIDIA's module against my copy): a defect, everything stops (rule 1)"
    if ((g.get("gate") or {}).get("rule2") or {}).get("fires"):
        return 11, "stop rule 2: the zero syndrome gives a correction in my copy at d = 21"
    if g.get("defects") or (g.get("nvidia_plan") or {}).get("defect"):
        return 13, "a defect (%s)" % ("; ".join(str((x or {}).get("defect"))[:300] for x in g.get("defects") or [])
                                      or (g.get("nvidia_plan") or {}).get("defect"),)
    if rc in K.STOP_CODES:
        return rc, {10: "stopped early", 11: "stopped by rule 1 or 2", 13: "a defect"}[rc]
    return None, None


def _median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def margins_of(results):
    """Per family: the smallest |logit| of a decision over its candidates (smallest, median) and how many candidates
    have one inside the margin of rule 1b (0.01438...), where NVIDIA's 16-bit arithmetic may decide otherwise."""
    out = {}
    for f in K.FAMILIES:
        ms = [float(r["margin_f64"]) for r in results if r["family"] == f]
        hs = [float(r["margin_f64"]) for r in results if r["family"] == f and r["hit"]]
        out[f] = {"candidates": len(ms), "smallest": min(ms) if ms else None, "median": _median(ms),
                  "inside_the_margin_of_rule_1b": sum(1 for m in ms if m <= K.MARGIN_FAST),
                  "hits": len(hs), "smallest_over_the_hits": min(hs) if hs else None,
                  "hits_inside_the_margin_of_rule_1b": sum(1 for m in hs if m <= K.MARGIN_FAST)}
    return out


def build(out, part, args=None, prior_dir=None, inputs_dir=None):
    """The summary of one part as a dict (see the module docstring) and its exit code."""
    part = str(part)
    g = gather(out, part, prior_dir=prior_dir, inputs_dir=inputs_dir)
    get = lambda name: getattr(args, name, "") if args is not None else ""
    stop_code, stop_why = stop_of(g, get("stop_code"))
    cands = candidates_of(g)
    res_doc = g.get("results") or {}
    results = list(res_doc.get("results") or [])
    by_id = dict((r["id"], r) for r in results)
    complete = bool(res_doc.get("complete")) and len(results) == K.N_CANDIDATES
    hits = K.rule4_order(list((g.get("hits") or {}).get("hits") or []))
    r43, r44 = g.get("r43") or {}, g.get("r44") or {}
    r43_items = dict((e["id"], e) for e in (r43.get("items") or []))
    r42 = None
    if part == "b":
        r42 = {"outcome": (g.get("r42_outcome") or {}).get("outcome"), "meta": g.get("nvidia_meta"),
               "confirm": g.get("confirm")}
    vs = K.verdicts(hits, r43_items, r44.get("items") or {}, r42)
    tables = K.family_tables(cands, by_id, vs)
    sent_ids = set()
    for b, rows in (((g.get("nvidia_meta") or {}).get("rows")) or {}).items():
        sent_ids.update(K.hit_id(K.D, {"basis": b, "record": r["record"]}) for r in rows)
    vs_sent = [v for v in vs if v["id"] in sent_ids]
    led = g.get("ledger") or {}
    # plan section 3: rows that the driver of NVIDIA's code passed again by itself, counted AFTER they were made
    after_rec = (led.get("records") or {}).get(K.AFTER_RECORD_KEY) or {}
    after = {"rows_counted_after_being_made": int((led.get("by_use") or {}).get(K.U_AFTER, 0))
             + int((led.get("by_use_in_prior") or {}).get(K.U_AFTER, 0)),
             "rows_that_could_not_be_counted": int(after_rec.get("rows_that_could_not_be_counted") or 0),
             "record": after_rec or None}
    after["any"] = bool(after["rows_counted_after_being_made"] or after["rows_that_could_not_be_counted"])
    if part == "b":
        code = K.exit_code_b(stop_code, vs_sent, counted_after=after["any"])
    else:
        code = K.exit_code_a(stop_code, complete, vs)
    patterns = K.source_patterns(g.get("candidates_file")) if g.get("candidates_file") else {}
    sources = K.per_source(cands, by_id, patterns)
    refuted = [v for v in vs if v.get("r42_does_not_hold")]
    undecided = []
    if part != "b":
        if not complete and not stop_code:
            undecided.append("the candidates step evaluated %d of the %d candidates (%s)"
                             % (len(results), K.N_CANDIDATES, res_doc.get("stopped") or "it did not end"))
        for v in vs:
            for q in v["not_decided_at"]:
                n = v["per_p"][q]["notes"]
                undecided.append("%s (%s, %d faults) at p = %s: %s" % (v["id"], v["candidate"], v["n_faults"], q,
                                 "; ".join("%s: %s" % (k, str(n[k])[:200]) for k in ("R4.3", "R4.4") if n.get(k))))
    else:
        for v in vs_sent:
            if v["per_p"][K.PB_KEY].get("certified") == "not decided":
                undecided.append("%s (%s): %s" % (v["id"], v["candidate"], str(v["per_p"][K.PB_KEY]["notes"].get("R4.2"))[:300]))
        if not vs_sent and not stop_code:
            undecided.append("no hit was sent to NVIDIA's module")
    gate = g.get("gate") or {}
    rounds = dict((b, ((((gate.get("bases") or {}).get(b) or {}).get("path_1") or {}).get("rounds"))) for b in K.BASES)
    hard = part == "b" and stop_code == 11
    facts = {"part": part, "stopped": None if stop_code is None else {"code": stop_code, "why": stop_why,
                                                                      "hard_check_failed": hard},
             "tables": tables, "verdicts": vs, "r42": r42,
             "n_patterns": len(set(patterns.values())) if patterns else None,
             "rows_compared": (int((g.get("nvidia_meta") or {}).get("n_rows") or 0)
                               * len((g.get("nvidia_meta") or {}).get("bases") or [])) or None,
             "hits_compared": len(vs_sent),
             "path_rounds": rounds if all(rounds.get(b) is not None for b in K.BASES) else None,
             "a2_verdicts": (r44.get("a2") or {}).get("verdicts"), "a2_not_reached": (r44.get("a2") or {}).get("not_reached")}
    S = {"session": 7, "part": part.upper(), "plan": K.PLAN_NAME, "plan_sha256_pinned": K.PLAN7_SHA256,
         "counted_after_being_made": after,
         "what_this_session_is": "not a search by enumeration or by sampling: 148 fault sets fixed in advance, each with "
                                 "the outcome predicted for it; for rule 3 it is counted like a search (every forward "
                                 "pass is in the ledger)",
         "per_source": sources, "source_patterns": facts["n_patterns"],
         "reported_apart_r42_does_not_hold": [{"id": v["id"], "candidate": v["candidate"], "family": v["family"],
                                               "n_faults": v["n_faults"], "basis": v["basis"]} for v in refuted],
         "totals_over_the_families": "n_hits, hits_with_the_two_proofs and hits_certified_at_p0.006 add the four "
                                     "families, controls included: bookkeeping, not quoted (plan S7.01)",
         "plan_sha256_of_the_file": get("plan_sha") or None, "rules_sha256": get("rules_sha") or None,
         "code_hash": get("code_hash") or None, "status": get("status") or None, "reason": get("reason") or None,
         "minutes": get("minutes") or None, "machine": get("gpu") or None, "declared_earlier_runs": get("declared") or None,
         "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "exit_code": int(code), "exit_meaning": (K.EXIT_TEXT_B if part == "b" else K.EXIT_TEXT_A).get(int(code)),
         "stopped": facts["stopped"], "distance": K.D, "rounds": K.T, "ps": list(K.PS),
         "inputs_sha256": (g.get("inputs_check") or {}).get("inputs_sha256") or dict(K.INPUT_FILES),
         "candidates_file_sha256": K.INPUT_FILES[K.CANDIDATES_FILE],
         "gate": {"passed": gate.get("passed"), "rule2": gate.get("rule2"),
                  "bases": dict((b, {"circuit_sha256": ((gate.get("bases") or {}).get(b) or {}).get("circuit_sha256"),
                                     "num_mechanisms": ((gate.get("bases") or {}).get(b) or {}).get("num_mechanisms"),
                                     "path_1": (((gate.get("bases") or {}).get(b) or {}).get("path_1") or {}).get("mechanisms"),
                                     "path_1_rounds": rounds.get(b),
                                     "path_1_ends (information)":
                                         (((gate.get("bases") or {}).get(b) or {}).get("path_1") or {}).get("ends (information)"),
                                     "path_1_computed_again (information)":
                                         (((gate.get("bases") or {}).get(b) or {}).get("path_1_computed_again (information)")
                                          or {}).get("comparison")}) for b in K.BASES)},
         "candidates": {"planned": K.N_CANDIDATES, "evaluated": len(results), "complete": complete,
                        "not_evaluated_family": {K.NOT_EVALUATED_FAMILY: K.NOT_EVALUATED_COUNT}},
         "tables": tables, "margins": margins_of(results), "margin_of_rule_1b": K.MARGIN_FAST,
         "hits": vs, "n_hits": len(vs),
         "hits_with_the_two_proofs": sum(1 for v in vs if v["two_proofs_at"]),
         "hits_certified_at_p0.006": sum(1 for v in vs if v["certified_at_p0.006"]),
         "not_decided": undecided,
         "r43": dict((k, r43.get(k)) for k in ("n_hits", "certified", "failed", "not_decided", "not_reached", "no_pass_left",
                                               "certificates_made_again", "cut", "certificate_seconds", "step_seconds",
                                               "backend", "gmpy2_pin", "budget_min", "seconds_per_certificate",
                                               "checks_on_every_hit")) if r43 else None,
         "r44": dict((k, r44.get(k)) for k in ("n_hits", "n_hit_p", "holds", "does_not_hold", "not_decided",
                                               "not_decided_more_events", "not_reached", "max_events", "cut",
                                               "step_seconds", "a2")) if r44 else None,
         "r43_starts": len((g.get("r43_starts") or {}).get("starts") or []) or None,
         "r42": None if part != "b" else {
             "outcome": r42["outcome"], "reasons": (g.get("r42_outcome") or {}).get("reasons"), "p": K.P_PART_B,
             "hits_sent": len(vs_sent), "rows_per_basis": (g.get("nvidia_meta") or {}).get("n_rows"),
             "bases": (g.get("nvidia_meta") or {}).get("bases"),
             "rows_reserved": (g.get("nvidia_plan") or {}).get("ledger_reserved"),
             "nvidia_commit": K.NVIDIA_COMMIT, "comparison_exit_code": (g.get("confirm") or {}).get("exit_code"),
             "comparison_hard": (g.get("confirm") or {}).get("hard"), "dump_problems": (g.get("manifest") or {}).get("problems")},
         "ledger": K.ledger_rows(led.get("by_use"), led.get("by_use_in_prior"), led.get("table")) if led else None,
         "ledger_records": led.get("records") if led else None,
         "counted_apart": ("nothing: every forward pass of this session was counted in the ledger before it was made "
                           "(plan section 3)" if not after["any"] else
                           "NOT 'nothing': %d row(s) were counted AFTER being made, against reserve 1 of session 6, and "
                           "%d could not be counted (plan section 3)" % (after["rows_counted_after_being_made"],
                                                                         after["rows_that_could_not_be_counted"])),
         "part_b_records_say": (g.get("nvidia_plan") or {}).get("records_say") if part == "b" else None,
         "steps": [ln.split("\t") for ln in _lines(get("steps_tsv"))] if get("steps_tsv") else [],
         "flags": _lines(get("flags")) if get("flags") else [],
         "readings": K.readings(facts)}
    return int(code), S


def _table_lines(tables):
    L = ["  family     basis  cand  eval  hits (p=0.006 / 0.003)  two proofs (0.006 / 0.003)  not dec.  cert. 0.006  "
         "R4.2 ran, does not hold  control fails too  PM alone wrong  pipeline wrong"]
    for f in K.FAMILIES:
        for b in K.BASES + ("all",):
            c = tables[f][b]
            L.append("  %-9s  %-5s  %4d  %4d  %4d (%4d / %4d)      %4d (%4d / %4d)          %4d      %4d          %4d"
                     "                     %4d               %4d            %4d"
                     % (f, b, c["candidates"], c["evaluated"], c["hits"], c["hits_p0.006"], c["hits_p0.003"],
                        c["two_proofs"], c["two_proofs_p0.006"], c["two_proofs_p0.003"], c["not_decided"],
                        c["certified_p0.006"], c["r42_does_not_hold"], c["hits_whose_control_fails"],
                        c["pymatching_alone_wrong"], c["pipeline_wrong"]))
    L.append("  ('R4.2 ran, does not hold': failing sets of our double-precision copy, with the two proofs, that NVIDIA's "
             "code as shipped does not reproduce: reported apart, never in S7.03.  'control fails too': failing sets of "
             "P21-E1 / P21-E2 whose control set fails: counted apart.  Each family is given apart; nothing is added up "
             "over the families.)")
    return L


def _source_lines(S):
    L = ["PER SOURCE (plan S7.01): the outcome of its control (six faults), of its seven-fault set and of its "
         "eight-fault set; the %s sources are %s distinct patterns of six edges (edges counted from the source's own "
         "boundary), so 'x of 41' is not 41 independent tests:" % (len(S.get("per_source") or []), S.get("source_patterns"))]
    for r in S.get("per_source") or []:
        L.append("  %-12s basis %s  pattern %-22s control: %-13s seven: %-13s eight: %-13s%s"
                 % (r["source"], r["basis"], " ".join(str(x) for x in (r.get("pattern") or [])) or "?", r["control"],
                    r["seven"], r["eight"], "  <- its control fails: counted apart" if r["control"] == K.PREDICT_FAILS else ""))
    return L


def text_of(S):
    part = S["part"]
    L = ["IDEA A -- SESSION 7, PART %s -- SUMMARY (Fast model, d = T = 21; %s)" % (part, K.PLAN_NAME)]
    af = S.get("counted_after_being_made") or {}
    if af.get("any"):
        L.append("PASSES COUNTED AFTER BEING MADE (PLAN_SESION_7.md section 3): the program that runs NVIDIA's code passed "
                 "rows again by itself, which nobody could reserve beforehand: %d row(s) were written to the ledger AFTER "
                 "they were made, against reserve 1 of session 6 (2,692; reserve 2 is not touched)%s.  %s"
                 % (af.get("rows_counted_after_being_made") or 0,
                    "" if not af.get("rows_that_could_not_be_counted") else
                    "; %d MORE COULD NOT BE COUNTED (they are in the ledger's record, not in its total)"
                    % (af["rows_that_could_not_be_counted"],),
                    # the sentence about 14 only when the code IS 14 (plan section 6: 11 and 13 keep their own code)
                    "The exit code of part B is therefore 14, whatever R4.2 found." if S["exit_code"] == 14 else
                    "The exit code of part B is %d all the same (%s): a stop keeps its own code (plan section 6)."
                    % (S["exit_code"], S.get("exit_meaning"))))
    L += ["status       : %s" % (S.get("status"),), "reason       : %s" % (S.get("reason") or "-",),
          "exit code    : %d (%s)" % (S["exit_code"], S.get("exit_meaning") if not (af.get("any") and S["exit_code"] == 14)
                                     else "passes were counted after being made (plan section 3): 14 whatever R4.2 found; "
                                          "hits certified at p = 0.006: %s" % (S.get("hits_certified_at_p0.006"),)),
          "this session : %s" % (S.get("what_this_session_is"),),
         "plan SHA-256 : %s (pinned in src/s7_core.py: %s)" % (S.get("plan_sha256_of_the_file"), S["plan_sha256_pinned"]),
         "rules SHA-256: %s" % (S.get("rules_sha256"),), "code hash    : %s" % (S.get("code_hash"),),
         "candidates   : %s  SHA-256 %s" % (K.CANDIDATES_FILE, S["candidates_file_sha256"]),
         "minutes      : %s; machine: %s; earlier runs declared: %s" % (S.get("minutes"), S.get("machine"),
                                                                       S.get("declared_earlier_runs")), ""]
    L.append("INPUTS (SHA-256): " + "; ".join("%s %s" % (k, str(v)[:16]) for k, v in sorted((S.get("inputs_sha256") or {}).items())))
    gt = S["gate"]
    for b in K.BASES:
        gb = gt["bases"][b]
        L.append("GATE basis %s: circuits %s; mechanisms %s; path 1: %s; rounds of its detectors %s; it starts and ends "
                 "at (information) %s; computed again (information): %s"
                 % (b, json.dumps(gb["circuit_sha256"], sort_keys=True) if gb["circuit_sha256"] else None,
                    gb["num_mechanisms"], "a chain of %d mechanisms, recorded as the exact minimum-weight path with its "
                    "weight equal to the stored W_min" % (len(gb["path_1"]),) if gb["path_1"] else "not checked in this run",
                    gb["path_1_rounds"], json.dumps(gb.get("path_1_ends (information)"), sort_keys=True),
                    gb["path_1_computed_again (information)"]))
    r2 = gt.get("rule2") or {}
    L.append("STOP RULE 2 (the zero syndrome at d = 21, my copy in double precision): %s"
             % ("decisions equal to 1: %s" % (json.dumps(r2.get("decisions_on"), sort_keys=True),) if r2 else
                "not recorded in the files this summary reads"))
    c = S["candidates"]
    L += ["", "CANDIDATES: %d of %d evaluated, once each, in double precision (complete: %s); the family %s of the file "
              "(%d sets at d = 17) is NOT evaluated" % (c["evaluated"], c["planned"], c["complete"], K.NOT_EVALUATED_FAMILY,
                                                        K.NOT_EVALUATED_COUNT)]
    L += _table_lines(S["tables"])
    L.append("  (hits / two proofs: at some p, then at each p; a hit: the pipeline is wrong and PyMatching alone is right)")
    for f in K.FAMILIES:
        m = S["margins"][f]
        L.append("  margins %-9s: smallest |logit| of a decision over its %d candidates %s (median %s); inside the margin of "
                 "rule 1b (%.6g): %d candidates, %d hits" % (f, m["candidates"], m["smallest"], m["median"],
                                                             S["margin_of_rule_1b"], m["inside_the_margin_of_rule_1b"],
                                                             m["hits_inside_the_margin_of_rule_1b"]))
    L += [""] + _source_lines(S)
    L += ["", "HITS (%d), in the order of rule 4 (number of faults, basis X then Z, order of the file); the number adds "
              "the four families, controls included: bookkeeping, not quoted:" % (S["n_hits"],)]
    for v in S["hits"]:
        bits = []
        for q in K.PS_KEYS:
            p = v["per_p"][q]
            t = "p=%s: hit %s, R4.3 %s, R4.4 %s, two proofs %s, W_min/2 %s" % (q, p["hit"], p["R4.3"], p["R4.4"],
                                                                                 p["two_proofs"], p["a2_verdict"])
            if q == K.PB_KEY and part == "B":
                t += ", R4.2 %s, CERTIFIED AT p = 0.006: %s" % (p.get("R4.2"), p.get("certified"))
            bits.append(t)
        L.append("  %s  %-22s %d faults at %s (predicted: %s) | %s | margin %.6g"
                 % (v["id"], v["candidate"], v["n_faults"], v["positions_on_path_1"], v["prediction"], " | ".join(bits),
                    float(v["margin_f64"] if v["margin_f64"] is not None else float("nan"))))
    if not S["hits"]:
        L.append("  none")
    if S.get("reported_apart_r42_does_not_hold"):
        L += ["", "REPORTED APART (plan section 4): failing sets of our double-precision copy, with the two proofs, that "
                  "NVIDIA's code as shipped does not reproduce (R4.2 ran and does not hold).  They are not certified, "
                  "they are not 'the two proofs, R4.2 not decided', and they never enter S7.03 or the list of S7.05:"]
        L += ["  %s  %s  (%s, %d faults, basis %s)" % (r["id"], r["candidate"], r["family"], r["n_faults"], r["basis"])
              for r in S["reported_apart_r42_does_not_hold"]]
    if S.get("r43"):
        r = S["r43"]
        L += ["", "R4.3: %s hits; certified %s, failed %s, not decided %s (not reached %s, no pass left %s); certificates "
                  "made again %s; %s s of certificates; library %s; cut: %s"
                  % (r.get("n_hits"), r.get("certified"), r.get("failed"), r.get("not_decided"), r.get("not_reached"),
                     r.get("no_pass_left"), r.get("certificates_made_again"), r.get("certificate_seconds"),
                     (r.get("backend") or {}).get("name"), r.get("cut"))]
    if S.get("r44"):
        r = S["r44"]
        a2 = r.get("a2") or {}
        L.append("R4.4: %s (hit, p); holds %s, does not hold %s, not decided %s (more than %s events: %s; not reached: %s); "
                 "cut: %s" % (r.get("n_hit_p"), r.get("holds"), r.get("does_not_hold"), r.get("not_decided"),
                              r.get("max_events"), r.get("not_decided_more_events"), r.get("not_reached"), r.get("cut")))
        L.append("the right class of the raw syndrome against W_min / 2 (part A's module of session 5): verdicts %s; not "
                 "reached inside R4.4's limit: %s; errors: %s" % (json.dumps(a2.get("verdicts") or {}, sort_keys=True),
                                                                  a2.get("not_reached"), a2.get("errors")))
    if S.get("r42"):
        r = S["r42"]
        L += ["", "R4.2 (part B; NVIDIA's code at commit %s, unmodified, on the hits with the two proofs at p = 0.006 only): "
                  "OUTCOME: %s%s; hits sent %s; rows per basis %s (%s); rows reserved in the ledger %s"
                  % (r["nvidia_commit"], r["outcome"], "" if not r.get("reasons") else " (%s)" % ("; ".join(r["reasons"]),),
                     r["hits_sent"], r["rows_per_basis"], r["bases"], r["rows_reserved"])]
        L.append("  hits certified at p = 0.006 (R4.2, R4.3 and R4.4 hold): %d; with the two proofs: %d (both numbers add "
                 "the four families: bookkeeping, not quoted).  At p = 0.003 no set of this session can be more than 'the "
                 "two proofs'.  Part B made no certificate of R4.3 or R4.4."
                 % (S["hits_certified_at_p0.006"], S["hits_with_the_two_proofs"]))
    if S["not_decided"]:
        L += ["", "NOT DECIDED (%d), and why:" % (len(S["not_decided"]),)] + ["  " + t for t in S["not_decided"][:200]]
    led = S.get("ledger")
    if led:
        L += ["", "LEDGER OF RULE 3 (Fast model), by use:"]
        for r in led["rows"]:
            L.append("  at most %5d | earlier run %5d | this run %5d | %s" % (r["at_most"], r["earlier_run"], r["this_run"],
                                                                            r["use"]))
        L.append("  prior %d + session 7: %d (this run %d) = %d; never above %d; the cap %d; the two reserves of session 6 "
                 "(%s) touched: %s" % (led["prior"], led["counted_by_session_7"], led["counted_in_this_run"],
                                       led["total_of_rule_3"], led["never_above"], led["cap"],
                                       led["reserves_of_session_6"], led["reserves_touched"]))
        L.append("  counted before being made: %d; counted AFTER being made (against reserve 1 of session 6): %d; reserve 2 "
                 "touched: %s" % (led["counted_before_being_made"], led["counted_after_being_made"], led["reserve_2_touched"]))
        if not af.get("any"):
            L.append("  counted apart: nothing (stop rule 2, the comparison's own pass of my copy and NVIDIA's warm-up "
                     "rows are in the ledger; every pass was counted before it was made)")
        else:
            L.append("  NOT every pass was counted before it was made: see the first lines of this summary (%s)"
                     % (json.dumps((af.get("record") or {}).get("what"), sort_keys=True)[:1200],))
    if S.get("part_b_records_say"):
        rs = S["part_b_records_say"]
        L.append("  part B, reserved before the dump %s; passes that the records show beyond the reserve: %s"
                 % (json.dumps(rs.get("reserved_by_use"), sort_keys=True), rs.get("passes_beyond_the_reserve")))
    if S["steps"]:
        L += ["", "TIMES (step, exit code, seconds): " + "; ".join(" ".join(x) for x in S["steps"])]
    if S["flags"]:
        L += ["", "FLAGS:"] + ["  " + t for t in S["flags"]]
    rd = S["readings"]
    L += ["", "THE SENTENCES OF PLAN SECTION 5, APPLIED MECHANICALLY:"]
    if rd.get("not_decided"):
        L.append("  " + rd["not_decided"])
    for s in rd["sentences"]:
        L.append("  %s [%s] %s: %s" % (s["id"], "applies" if s["applies"] else "does not apply", s["name"], s["text"]))
    L += ["", "Nothing was shut down or deleted."]
    return "\n".join(L) + "\n"


def summarize(out, args, part, prior_dir=None, inputs_dir=None, quiet=False):
    """Writes the two summary files of the part (and prints the text unless quiet) and returns (exit code, the
    summary)."""
    code, S = build(out, part, args=args, prior_dir=prior_dir, inputs_dir=inputs_dir)
    b = str(part) == "b"
    write_json(os.path.join(out, K.SUMMARY_B_JSON if b else K.SUMMARY_A_JSON), S)
    text = text_of(S)
    with open(os.path.join(out, K.SUMMARY_B_TXT if b else K.SUMMARY_A_TXT), "w", encoding="utf-8") as f:
        f.write(text)
    if not quiet:
        print(text)
    return code, S
