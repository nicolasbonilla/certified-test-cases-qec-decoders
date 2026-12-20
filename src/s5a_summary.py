#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5a_summary.py -- the summary of PART A of session 5: SESSION5A_SUMMARY.txt and session5a_summary.json, with every
number that PLAN_SESION_5.md section 1 says is reported.  It only READS the files the steps wrote (standard library;
nothing is evaluated here):

    inputs_check.json, probe.json                    step 00
    a1/a1_results.json                               A1: the numbers per (d, basis), whether the exact value equals
                                                     d, one minimum logical error as a list of mechanisms
    a23/a2_results.json, a23/a3_results.json         A2: W_min(p), the condition on the matching graph, the class
                                                     weights, ratios and verdicts per model, distance, weight and
                                                     family;  A3: the 26 + 9 pairs and the 61 grid values
    a4/a4_results.json                               A4: every set, in the plan's order; those not reached, counted
    a5/a5_results.json                               A5: every level, with its failing lines
    s5a_rule3_ledger_fast.json, s5a_passes.json      the ledger of the Fast model and the passes counted apart
    steps.tsv, flags.txt                             what the run script recorded

Exit code of summarize(): 13 when a DEFECT file exists (or the run script stopped with 13); 14 when something is
incomplete (a step did not run or did not finish, an analysis is 'not done', sets or grid values not reached); 0
otherwise.  A call of A1 that is "not decided" is an outcome of A1, not an incomplete step (plan: "the paper states
it as found, including 'not decided'"); it is listed.
"""
from __future__ import annotations

import os

import s5a_inputs as I

SUMMARY_JSON, SUMMARY_TXT = "session5a_summary.json", "SESSION5A_SUMMARY.txt"
DEFECT_FILES = (("a23", "DEFECT_a23.json"), ("a4", "DEFECT_a4.json"), ("a5", "DEFECT_a5.json"))
EXIT_DONE, EXIT_DEFECT, EXIT_INCOMPLETE = 0, 13, 14


def _load(out, *parts):
    path = os.path.join(out, *parts)
    if not os.path.isfile(path):
        return None
    try:
        return I.read_json(path)
    except (OSError, ValueError):
        return {"unreadable": path}


def _steps(path):
    rows = []
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 3:
                    rows.append({"step": parts[0], "exit_code": parts[1], "seconds": parts[2]})
    return rows


def _lines(path):
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    return []


def _fmt(v, spec="%.6f"):
    return "-" if v is None else (spec % (v,))


def a2_headline(a2):
    """Per model, distance, class and p: the counts of the three verdicts for the right class (the rows 'all' of the
    table of s5a_radius.aggregate)."""
    out = []
    for r in (a2 or {}).get("table") or []:
        if r["n_faults"] == "all":
            out.append(r)
    return out


def build(out, args=None):
    g = lambda name, default="": (getattr(args, name, default) if args is not None else default)
    inputs = _load(out, "inputs_check.json")
    probe = _load(out, "probe.json")
    a1 = _load(out, "a1", "a1_results.json")
    a2 = _load(out, "a23", "a2_results.json")
    a3 = _load(out, "a23", "a3_results.json")
    a4 = _load(out, "a4", "a4_results.json")
    a5 = _load(out, "a5", "a5_results.json")
    ledger = _load(out, "s5a_rule3_ledger_fast.json")
    passes = _load(out, "s5a_passes.json")
    defects = {}
    for folder, name in DEFECT_FILES:
        d = _load(out, folder, name)
        if d is not None:
            defects[name] = d
    incomplete = []
    if inputs is None:
        incomplete.append("step 00 did not write inputs_check.json: the inputs were not checked")
    if a1 is None:
        incomplete.append("A1 did not run")
    elif not a1.get("complete"):
        incomplete.append("A1 did not make every call (%d not started; stopped: %s)"
                          % (len(a1.get("not_started") or []), a1.get("stopped")))
    if a2 is None:
        incomplete.append("A2 did not run")
    elif not a2.get("complete"):
        incomplete.append("A2 did not finish (%s; graphs whose oracle refused them: %d)"
                          % (a2.get("cut"), len(a2.get("graphs_not_done") or [])))
    if a2 is not None and int((a2.get("checks") or {}).get("not_additive") or 0) > 0:
        # with 'restricted' true the carrier part and the other part must add up: a row that does not contradicts
        # the restriction (review round 1, m6)
        incomplete.append("A2: %d rows whose carrier part and other part do not add up to the whole-graph weights "
                          "although the graph was found 'restricted': those verdicts are not to be used until it is "
                          "understood" % (int(a2["checks"]["not_additive"]),))
    if a3 is None:
        incomplete.append("A3 did not run")
    elif not a3.get("complete"):
        incomplete.append("A3 did not finish (%s; %d grid values not reached; %d graphs of the grid whose oracle "
                          "refused them)" % (a3.get("cut"), len(a3.get("grid_values_not_reached") or []),
                                             len(a3.get("grid_graphs_not_done") or [])))
    if a4 is None:
        incomplete.append("A4 did not run")
    elif not a4.get("done"):
        incomplete.append("A4 is NOT DONE: %s" % (a4.get("not_done_reason"),))
    elif not a4.get("complete"):
        c = a4.get("counts") or {}
        # sets that are in no record at all: the step was killed inside a set (review round 1, m2)
        never = len(a4.get("order") or []) - len(a4.get("items") or {})
        incomplete.append("A4 did not reach every set (not reached %s, not done %s, never started and in no record %d; "
                          "%s)" % (c.get("not reached"), c.get("not done"), never,
                                   a4.get("cut") or "the step ended inside a set"))
    if a5 is None:
        incomplete.append("A5 did not run")
    elif not a5.get("complete"):
        nd = [k for k in (a5.get("order") or []) if ((a5.get("calls") or {}).get(k) or {}).get("status") == "not done"]
        incomplete.append("A5: not done: %s" % (", ".join(nd) or "a level did not run",))
    a1_undecided = []
    for name, c in sorted(((a1 or {}).get("calls") or {}).items()):
        if c.get("status") != "decided":
            a1_undecided.append("%s: %s" % (name, c.get("reason")))
        for part, v in sorted((c.get("parts") or {}).items()):
            if v.get("status") != "decided":
                a1_undecided.append("%s (%s): %s" % (name, part, v.get("reason")))
    stop_code = str(g("stop_code") or "").strip()
    if defects or stop_code == "13":
        code = EXIT_DEFECT
    elif incomplete or stop_code:
        code = EXIT_INCOMPLETE
    else:
        code = EXIT_DONE
    S = {"session": "5, part A", "plan": "PLAN_SESION_5.md section 1", "written_utc": I.utc_now(),
         "status": g("status"), "reason": g("reason"), "run_script_stop_code": stop_code or None, "exit_code": code,
         "plan_sha256": g("plan_sha") or (inputs or {}).get("plan_sha256"), "plan_sha256_pinned_in_the_code": I.PLAN5_SHA256,
         "rules_sha256": g("rules_sha") or (inputs or {}).get("rules_sha256"), "code_hash_of_src_and_vm": g("code_hash"),
         "minutes": g("minutes"), "declared_earlier_runs": g("declared"),
         "steps": _steps(g("steps_tsv", None)), "flags": _lines(g("flags", None)),
         "defects": defects, "incomplete": incomplete, "a1_not_decided": a1_undecided,
         "inputs": inputs, "probe": probe, "ledger_file": ledger, "passes": passes,
         "a1": None if a1 is None else {"summary": a1.get("summary"), "complete": a1.get("complete"),
                                        "limits_min": a1.get("limits_min"), "rc2_options": a1.get("rc2_options"),
                                        "search_kwargs": a1.get("search_kwargs"), "minutes": a1.get("minutes"),
                                        "memory_limit_bytes": a1.get("memory_limit_bytes")},
         "a2": None if a2 is None else {"graphs": a2.get("graphs"), "table": a2.get("table"), "checks": a2.get("checks"),
                                        "rows": len(a2.get("rows") or []), "complete": a2.get("complete"),
                                        "max_events": a2.get("max_events"), "minutes": a2.get("minutes"),
                                        "three_fault_sets_of_the_fast_model": [
                                            r for r in (a2.get("rows") or []) if r.get("model") == "fast"
                                            and r.get("n_faults") == 3 and r.get("class") == "certified"]},
         "a3": None if a3 is None else {"rows": a3.get("rows"), "grid_rows": len(a3.get("grid_rows") or []),
                                        "grid_values_done": len(a3.get("grid_values_done") or []),
                                        "grid_values_not_reached": a3.get("grid_values_not_reached"),
                                        "checks": a3.get("checks"), "complete": a3.get("complete"),
                                        "pairs_expected": a3.get("pairs_expected"), "minutes": a3.get("minutes")},
         "a4": None if a4 is None else dict((k, a4.get(k)) for k in ("done", "complete", "counts", "not_reached", "cut", "order",
                                                                      "defect", "not_done_reason", "selection", "items",
                                                                      "python_flint", "r43_backend", "earlier_run")),
         "a5": None if a5 is None else dict((k, a5.get(k)) for k in ("complete", "defect", "calls", "order",
                                                                      "accurate_sample", "minutes")),
         "what_is_in_the_other_files": "every row of A2 is in a23/a2_results.json; every grid row of A3 in "
                                       "a23/a3_results.json; every call of A1 with its solution in a1/a1_results.json"}
    return code, S


def text(S):
    L = []
    add = L.append
    add("IDEA A -- SESSION 5, PART A -- SUMMARY (no graphics card; no new fault set evaluated by either network)")
    add("status       : %s" % (S["status"],))
    add("reason       : %s" % (S["reason"] or "-",))
    add("exit code    : %s  (0 every analysis ran to its end; 14 something is incomplete; 13 a defect)" % (S["exit_code"],))
    add("plan SHA-256 : %s  (pinned in src/s5a_inputs.py: %s)" % (S["plan_sha256"], S["plan_sha256_pinned_in_the_code"]))
    add("rules SHA-256: %s" % (S["rules_sha256"],))
    add("code hash    : %s;  minutes: %s;  earlier runs of part A declared: %s" % (S["code_hash_of_src_and_vm"], S["minutes"],
                                                                                 S["declared_earlier_runs"]))
    if S["defects"]:
        add("")
        add("DEFECTS (the session stopped; nothing is claimed for the sets concerned until they are understood):")
        for name, d in sorted(S["defects"].items()):
            add("  %s: %s" % (name, str(d.get("defect"))[:1500]))
    if S["incomplete"]:
        add("")
        add("INCOMPLETE:")
        for t in S["incomplete"]:
            add("  - %s" % (t,))
    add("")
    add("STEPS (name, exit code, seconds):")
    for r in S["steps"]:
        add("  %-28s %5s %8s" % (r["step"], r["exit_code"], r["seconds"]))
    if S["flags"]:
        add("")
        add("FLAGS:")
        for t in S["flags"]:
            add("  - %s" % (t,))
    inp = S["inputs"] or {}
    c = inp.get("counts") or {}
    add("")
    add("INPUTS (plan section 0): %d files of sessions 2-4 pinned; the deposit's copy %s files, manifest %s"
        % (len(inp.get("input_sha256") or {}), (inp.get("release") or {}).get("files"),
           (inp.get("release") or {}).get("manifest_sha256")))
    add("  certified sets: Fast d=9 %s (%s three-fault, %s at both p), d=11 %s, d=13 %s; Accurate d=13 %s; two proofs "
        "only: %s translations at d=9, %s Accurate sets (%s more at one p only)"
        % (c.get("fast_d9_certified"), c.get("fast_d9_certified_three_faults"), c.get("fast_d9_certified_at_both_p"),
           c.get("fast_d11_certified"), c.get("fast_d13_certified"), c.get("accurate_d13_certified"),
           c.get("fast_d9_two_proofs_translations"), c.get("accurate_d13_two_proofs"),
           c.get("accurate_d13_two_proofs_at_one_p_only")))
    # ---- A1
    add("")
    add("A1. FAULT DISTANCE OF THE CIRCUITS (p = 0.006, T = d; each call in its own process, 12 GB and its time limit)")
    a1 = S["a1"]
    if a1 is None:
        add("  not run")
    else:
        add("  %-8s %-16s %-18s %-12s %-14s %s" % ("d basis", "matcher's edges", "graph-like (plain)", "heuristic",
                                                   "exact minimum", "exact = d"))
        for key in sorted(a1["summary"] or {}, key=lambda k: (a1["summary"][k]["d"], a1["summary"][k]["basis"])):
            r = a1["summary"][key]
            if "exact_minimum" in r:
                add("  %-8s %-16s %-18s %-12s %-14s %s"
                    % ("%d %s" % (r["d"], r["basis"]), r["matcher_model_edges"], r["plain_model_graphlike_mechanisms"],
                       r["heuristic_upper_bound"],
                       r["exact_minimum"] if r["exact_minimum"] is not None else "not decided",
                       {True: "yes", False: "NO", None: "not decided"}[r["exact_equals_d"]]))
                if r.get("exact_minimum_withdrawn") is not None:
                    add("           WITHDRAWN: RC2's value %s is above a checked upper bound (%s): not a minimum; reported "
                        "as 'not decided'" % (r["exact_minimum_withdrawn"], r.get("smallest_upper_bound")))
            else:
                add("  %-8s %-16s (only the matcher's model at this distance)" % ("%d %s" % (r["d"], r["basis"]),
                                                                                  r["matcher_model_edges"]))
        for t in S["a1_not_decided"]:
            add("  not decided: %s" % (str(t)[:400],))
        for key in sorted(a1["summary"] or {}):
            r = a1["summary"][key]
            if r.get("one_minimum_logical_error"):
                add("  one minimum logical error at %s (mechanism indices of the undecomposed model): %s"
                    % (key, [e["mechanism"] for e in r["one_minimum_logical_error"]]))
    # ---- A2
    add("")
    add("A2. THE MATCHER'S GUARANTEE (exact W_min(p); verdict of the RIGHT class on the observable-carrying part)")
    a2 = S["a2"]
    if a2 is None:
        add("  not run")
    else:
        add("  %-8s %-7s %-14s %-14s %-6s %-11s %s" % ("d basis", "p", "W_min", "boundary path", "edges",
                                                       "cross-type", "W_min attained by"))
        for key in sorted(a2["graphs"] or {}, key=lambda k: (int(k[1:].split("_")[0]), k)):
            for p, v in sorted((a2["graphs"][key].get("per_p") or {}).items(), reverse=True):
                add("  %-8s %-7s %-14s %-14s %-6s %-11s %s%s"
                    % (key[1:].replace("_", " "), p, _fmt(v.get("w_min")), _fmt(v.get("boundary_path_weight")),
                       v.get("boundary_path_edges"), v.get("cross_type_components"), v.get("attained_by"),
                       "" if v.get("restricted") else "  (WHOLE-GRAPH WEIGHTS ONLY)"))
        add("  checks: %s" % (a2.get("checks"),))
        add("  %-9s %-3s %-17s %-6s %5s %7s %7s %7s %8s   %s" % ("model", "d", "class", "p", "n", "below", "equal", "above",
                                                                 "undecid.", "ratio W(right)/W_min: min / median / max"))
        for r in a2_headline(a2):
            q = r.get("ratio_right") or {}
            add("  %-9s %-3s %-17s %-6s %5d %7d %7d %7d %8d   %s / %s / %s"
                % (r["model"], r["d"], r["class"], r["p"], r["n"], r["below"], r["equal within delta"], r["above"],
                   r["not_decided"], _fmt(q.get("min"), "%.4f"), _fmt(q.get("median"), "%.4f"), _fmt(q.get("max"), "%.4f")))
        add("  (per number of faults and family: the 'table' of session5a_summary.json; every set: a23/a2_results.json)")
        for r in a2.get("three_fault_sets_of_the_fast_model") or []:
            add("  three faults: %-18s p=%-6s W(right) %s  ratio %s  %s%s"
                % (r["id"], r["p"], _fmt(r.get("W_right"), "%.6f"), _fmt(r.get("ratio_right"), "%.4f"), r.get("verdict"),
                   "" if r.get("scope") == "carrier" else "  [whole graph]"))
    # ---- A3
    add("")
    add("A3. THE RECORDED FAILURES OF PYMATCHING ALONE (no network evaluated)")
    a3 = S["a3"]
    if a3 is None:
        add("  not run")
    else:
        add("  %d of %s pairs (set, p); grid: %d values done, %d not reached, %d rows"
            % (len(a3["rows"] or []), a3["pairs_expected"], a3["grid_values_done"],
               len(a3["grid_values_not_reached"] or []), a3["grid_rows"]))
        for r in a3["rows"] or []:
            wh = r.get("whole") or {}
            add("  %-16s p=%-6s whole W(right) %s W(wrong) %s | carrier W(right) %s (ratio %s) W(wrong) %s (ratio %s) | "
                "PyMatching predicts %s (fails: %s) | %s | subset of a stored path: %s"
                % (r["id"], r["p"], _fmt(wh.get("W_right"), "%.4f"), _fmt(wh.get("W_wrong"), "%.4f"),
                   _fmt(r.get("W_right"), "%.4f"), _fmt(r.get("ratio_right"), "%.4f"), _fmt(r.get("W_wrong"), "%.4f"),
                   _fmt(r.get("ratio_wrong"), "%.4f"), r.get("pymatching_prediction"), r.get("pymatching_alone_fails"),
                   r.get("exact_weights_say"), r.get("subset_of_a_stored_logical_path")))
        if (a3.get("checks") or {}).get("prediction_differs_from_the_flagged_list"):
            add("  NOTE: PyMatching's prediction here is right although the flagged list says it failed: %s"
                % (a3["checks"]["prediction_differs_from_the_flagged_list"],))
    # ---- A4
    add("")
    add("A4. INDEPENDENT RE-EVALUATION IN BALL ARITHMETIC (Arb through python-flint, 128 bits)")
    a4 = S["a4"]
    if a4 is None:
        add("  not run")
    elif not a4.get("done"):
        add("  NOT DONE: %s" % (a4.get("not_done_reason"),))
    else:
        cn = a4.get("counts") or {}
        add("  python-flint %s; R4.3's interval recomputed with %s %s"
            % ((a4.get("python_flint") or {}).get("python_flint"), (a4.get("r43_backend") or {}).get("name"),
               (a4.get("r43_backend") or {}).get("version")))
        add("  sets: holds %s, does not hold %s, DEFECT %s, not reached %s, not done %s, never started %d (adopted from an "
            "earlier run: %s)"
            % (cn.get("holds"), cn.get("does not hold"), cn.get("DEFECT"), cn.get("not reached"), cn.get("not done"),
               len(a4.get("order") or []) - len(a4.get("items") or {}), cn.get("adopted")))
        add("  seven drawn positions among the 580 other certified sets: %s" % ((a4.get("selection") or {}).get("drawn_positions"),))
        for o in a4.get("order") or []:
            v = (a4.get("items") or {}).get(o["id"]) or {}
            ck = v.get("check") or {}
            add("  %2d %-24s %-14s decisions %s; largest radius %s; largest |mid - f64| %s; smallest |mid| %s"
                % (o["position"] + 1, o["id"], v.get("status", "not reached"), ck.get("n_decisions", "-"),
                   _fmt(ck.get("largest_radius"), "%.3g"), _fmt(ck.get("largest_abs_midpoint_minus_f64"), "%.3g"),
                   _fmt(ck.get("smallest_abs_midpoint"), "%.6g")))
    # ---- A5
    add("")
    add("A5. THE DEPOSIT'S VERIFICATION SCRIPT (a test of the script, not a new result)")
    a5 = S["a5"]
    if a5 is None:
        add("  not run")
    else:
        for name in a5.get("order") or []:
            cc = (a5.get("calls") or {}).get(name) or {}
            rep = cc.get("report") or {}
            add("  %-16s %-9s %s%s" % (name, cc.get("status"), cc.get("text"),
                                       "" if not rep else "  [report: %s; sets compared %s, not reproduced %s, not "
                                                          "computed %s]" % (rep.get("verdict"), rep.get("n_sets"),
                                                                            rep.get("n_sets_not_reproduced"),
                                                                            rep.get("n_sets_not_computed"))))
            for ln in (cc.get("fail_lines") or [])[:15]:
                add("      %s" % (ln[:300],))
            if cc.get("n_fail_lines", 0) > 15:
                add("      ... %d more lines starting with [FAIL] (a5/%s.log)" % (cc["n_fail_lines"] - 15, name))
    # ---- the ledger
    add("")
    add("RULE 3, FAST MODEL (part A's own ledger; part B's prior is %d whatever part A did)" % (I.PART_B_PRIOR,))
    p = S["passes"]
    if p is None:
        add("  no pass of the Fast network was made or counted (no ledger file): prior %d, part A used 0 of %d"
            % (I.FAST_PRIOR, I.PART_A_RESERVED_TOTAL))
    else:
        add("  prior %s + started in this run %s = %s of %s; part A in all its runs: %s of its %s (A4 %s of %s, A5 %s of "
            "%s; unattributed %s)"
            % (p.get("prior_of_this_run"), p.get("started_in_this_run"), p.get("total_of_the_fast_model"), p.get("cap"),
               p.get("part_a_all_runs"), p.get("reserved_total"), (p.get("fast_all_runs") or {}).get("A4"),
               (p.get("reserved") or {}).get("A4"), (p.get("fast_all_runs") or {}).get("A5"),
               (p.get("reserved") or {}).get("A5"), p.get("unattributed")))
        add("  counted apart (sets of the Accurate model, in no ledger): A4 %s, A5 %s"
            % ((p.get("accurate_apart_all_runs") or {}).get("A4"), (p.get("accurate_apart_all_runs") or {}).get("A5")))
    add("")
    add("Nothing was shut down or deleted.  No candidate was searched; NVIDIA's code was not downloaded or run.")
    return "\n".join(L) + "\n"


def summarize(out, args=None):
    code, S = build(out, args)
    I.write_json(os.path.join(out, SUMMARY_JSON), S)
    body = text(S)
    with open(os.path.join(out, SUMMARY_TXT), "w", encoding="utf-8") as f:
        f.write(body)
    print(body)
    return code, S
