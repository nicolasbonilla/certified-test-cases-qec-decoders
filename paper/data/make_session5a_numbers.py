#!/usr/bin/env python3
"""make_session5a_numbers.py -- the numbers of part A of session 5 that the paper quotes, read from the session's
own result files (nothing is recomputed here except tallies of the per-set rows, which are compared with the
session's own table).

    python -I -B make_session5a_numbers.py <.../ideaA_results_small/work/session5a> <output folder>

Writes session5a_numbers.md and guarantee_table.csv in the output folder.
"""
import collections
import csv
import json
import os
import sys


def load(folder, *rel):
    with open(os.path.join(folder, *rel), "r", encoding="utf-8") as f:
        return json.load(f)


def main(src, out):
    s = load(src, "session5a_summary.json")
    a2r = load(src, "a23", "a2_results.json")
    L = []
    say = L.append
    say("# Session 5, part A: the numbers the paper quotes")
    say("")
    say("Source: `%s` (session exit code %s, status %s, %s minutes; plan SHA-256 `%s`)."
        % (src.replace(os.sep, "/"), s["exit_code"], s["status"], s["minutes"], s["plan_sha256"]))
    say("Defects: %s. Flags: %s. Incomplete: %s." % (s["defects"] or "none", s["flags"] or "none", s["incomplete"] or "none"))
    say("")

    # ---- A1 ----
    say("## A1. Fault distance (p = 0.006, T = d)")
    say("")
    say("```")
    say(json.dumps(s["a1"]["summary"], indent=1, sort_keys=True)[:6000])
    say("```")
    say("")
    say("Not decided: %s" % (json.dumps(s["a1_not_decided"], sort_keys=True),))
    say("Limits (minutes): %s; memory limit %d bytes." % (json.dumps(s["a1"]["limits_min"], sort_keys=True),
                                                         s["a1"]["memory_limit_bytes"]))
    say("")

    # ---- A2: graphs ----
    say("## A2. W_min(p) of each graph")
    say("")
    say("| graph | p | W_min | boundary path weight | edges | attained by | components joining the two check types |")
    say("|---|---|---|---|---|---|---|")
    graphs = s["a2"]["graphs"]
    items = graphs.items() if isinstance(graphs, dict) else graphs
    for name, g in sorted(items):
        for p in sorted(g["per_p"], reverse=True):
            q = g["per_p"][p]
            say("| %s | %s | %.6f | %.6f | %s | %s | %s |"
                % (name, p, q.get("w_min", 2 * q["half_w_min"]), q["boundary_path_weight"], q["boundary_path_edges"],
                   q["attained_by"], q["components_joining_X_and_Z_detectors"]))
    say("")
    say("Checks of A2: `%s`" % (json.dumps(s["a2"]["checks"], sort_keys=True),))
    say("")

    # ---- A2: the table, and a tally of the per-set rows against it ----
    say("## A2. Verdict of the right class (carrier), per model, distance, class, p, number of faults, family")
    say("")
    say("| model | d | class | p | faults | family | n | below | equal | above | not decided | ratio min | median | max |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    table = s["a2"]["table"]
    rows_csv = []
    for t in table:
        rr = t.get("ratio_right") or {}
        say("| %s | %s | %s | %s | %s | %s | %d | %d | %d | %d | %d | %s | %s | %s |"
            % (t["model"], t["d"], t["class"], t["p"], t["n_faults"], t["family"], t["n"], t["below"],
               t["equal within delta"], t["above"], t["not_decided"],
               "%.4f" % rr["min"] if rr.get("n") else "-", "%.4f" % rr["median"] if rr.get("n") else "-",
               "%.4f" % rr["max"] if rr.get("n") else "-"))
        rows_csv.append([t["model"], t["d"], t["class"], t["p"], t["n_faults"], t["family"], t["n"], t["below"],
                         t["equal within delta"], t["above"], t["not_decided"],
                         rr.get("min", ""), rr.get("median", ""), rr.get("max", "")])
    with open(os.path.join(out, "guarantee_table.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "d", "class", "p", "n_faults", "family", "n", "below", "equal", "above", "not_decided",
                    "ratio_min", "ratio_median", "ratio_max"])
        w.writerows(rows_csv)
    say("")
    rows = a2r["rows"]
    tally = collections.Counter()
    scopes = collections.Counter()
    lemma = collections.Counter()
    for r in rows:
        tally[(r.get("model"), r.get("d"), r.get("class"), str(r.get("p")), str(r.get("verdict")))] += 1
        scopes[str(r.get("scope"))] += 1
        lemma[str(r.get("lemma_holds"))] += 1
    say("Tally of the %d per-set rows of `a23/a2_results.json` (model, d, class, p, verdict -> count):" % (len(rows),))
    say("")
    say("```")
    for k in sorted(tally, key=lambda k: tuple(str(x) for x in k)):
        say("%-9s d=%-3s %-17s p=%-6s %-8s %d" % (k[0], k[1], k[2], k[3], k[4], tally[k]))
    say("```")
    say("")
    say("Scopes of the rows: %s. `lemma_holds` of the rows: %s." % (dict(scopes), dict(lemma)))
    bad = []
    for t in table:
        if t["n_faults"] != "all" or t["family"] != "all":
            continue
        for word in ("below", "above"):
            got = tally[(t["model"], t["d"], t["class"], str(t["p"]), word)]
            if got != t[word]:
                bad.append((t["model"], t["d"], t["class"], t["p"], word, t[word], got))
    say("Rows of the table with faults = all and family = all against this tally: %s."
        % ("all equal" if not bad else "DIFFERENT: %r" % (bad,)))
    say("")
    say("Three-fault sets of the Fast model:")
    say("")
    say("```")
    say(json.dumps(s["a2"]["three_fault_sets_of_the_fast_model"], sort_keys=True, indent=0)[:5000])
    say("```")
    say("")

    # ---- A3 ----
    a3 = s["a3"]
    say("## A3. The recorded failures of PyMatching alone")
    say("")
    r3 = a3["rows"]
    say("Pairs (set, p): %d of %d expected; grid values done %s, not reached %s, grid rows %s; checks `%s`."
        % (len(r3), a3["pairs_expected"], a3["grid_values_done"], a3["grid_values_not_reached"], a3["grid_rows"],
           json.dumps(a3["checks"], sort_keys=True)))
    say("exact_weights_say: %s." % (dict(collections.Counter(r["exact_weights_say"] for r in r3)),))
    say("pymatching_alone_fails: %s; verdict of the right class (carrier): %s; of the wrong class: %s."
        % (dict(collections.Counter(str(r["pymatching_alone_fails"]) for r in r3)),
           dict(collections.Counter(str(r["verdict"]) for r in r3)),
           dict(collections.Counter(str(r["verdict_wrong"]) for r in r3))))
    say("ratio W(right)/W_min on the carrier: min %.4f, max %.4f; W(wrong)/W_min: min %.4f, max %.4f."
        % (min(r["ratio_right"] for r in r3), max(r["ratio_right"] for r in r3),
           min(r["ratio_wrong"] for r in r3), max(r["ratio_wrong"] for r in r3)))
    say("by session, d, number of faults: %s."
        % (dict(collections.Counter("s%s d%s %s faults" % (r["session"], r["d"], r["n_faults"]) for r in r3)),))
    say("subset of a stored logical path: %s."
        % (dict(collections.Counter(str(r["subset_of_a_stored_logical_path"]) for r in r3)),))
    say("")

    # ---- A4 ----
    a4 = s["a4"]
    say("## A4. Independent re-evaluation in ball arithmetic")
    say("")
    say("Counts: `%s`." % (json.dumps(a4["counts"], sort_keys=True),))
    say("python-flint: `%s`." % (json.dumps(a4["python_flint"], sort_keys=True)[:600],))
    say("Selection: `%s`." % (json.dumps(a4["selection"], sort_keys=True)[:900],))
    its = a4["items"].items() if isinstance(a4["items"], dict) else a4["items"]
    rad, mid, dif, dec = [], [], [], 0
    for _name, it in its:
        c = it["check"]
        rad.append(float(c["largest_radius"]))
        mid.append((float(c["smallest_abs_midpoint"]), it["id"]))
        dif.append(float(c["largest_abs_midpoint_minus_f64"]))
        dec += int(c["n_decisions"])
        assert c["n_wrong_side"] == 0 and c["n_contains_zero"] == 0 and c["n_side_ok"] == c["n_decisions"], it["id"]
    say("Sets: %d; decisions checked in all: %d (every one on the certified side, no ball contains zero)." % (len(rad), dec))
    say("Largest ball radius of a decision logit: %.3g; largest |midpoint - double precision|: %.3g; smallest "
        "|midpoint|: %.6g (%s)." % (max(rad), max(dif), min(mid)[0], min(mid)[1]))
    say("")

    # ---- A5 ----
    say("## A5. The deposit's verification script")
    say("")
    a5 = s["a5"]
    say("Accurate sample: `%s`." % (json.dumps(a5.get("accurate_sample"), sort_keys=True),))
    for name in sorted(a5["calls"]):
        c = a5["calls"][name]
        last = [x for x in c.get("last_lines", []) if x.startswith("LEVEL")]
        say("- %s: return code %s, %.0f s; %s" % (name, c["process"]["returncode"], c["process"]["seconds"],
                                                 last[-1] if last else "(no LEVEL line kept)"))
    say("")

    # ---- the ledger ----
    say("## Rule 3")
    say("")
    say("```")
    say(json.dumps(s["passes"], sort_keys=True, indent=1)[:2500])
    say("```")
    with open(os.path.join(out, "session5a_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("written: session5a_numbers.md (%d lines), guarantee_table.csv (%d rows)" % (len(L), len(rows_csv)))
    print("table against the tally of the rows:", "all equal" if not bad else bad)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
