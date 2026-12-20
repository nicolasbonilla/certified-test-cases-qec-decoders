#!/usr/bin/env python3
"""The numbers of measurement G for the paper, from the small results of each run (g_results.json), with independent
re-checks: the counts of the closed blocks add up to the order's counts; the exact two-sided sign test is recomputed
from n10 and n01 with fractions; the level, the five pairs and the outcome agree with the summary; the ledgers.

    python -I -B paper/data/make_measure_g_numbers.py RESULTS_DIR [RESULTS_DIR ...]

RESULTS_DIR: kaggle/resultados/<date>_medidaG_<x> (the folder that holds ideaA_results_small/).  Writes, next to this
file, measure_g_numbers.md and measure_g_rates.csv (one row per order, the columns of measure_f_rates.csv and more).
Standard library only; reads JSON, computes nothing heavy."""
import csv
import json
import os
import sys
from fractions import Fraction
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = Fraction(1, 80)            # 0.05 / 4
PROBLEMS = []


def problem(text):
    PROBLEMS.append(text)


def sign_p(n10, n01):
    m, lo = n10 + n01, min(n10, n01)
    if m == 0:
        return Fraction(1)
    return min(Fraction(1), Fraction(2 * sum(comb(m, i) for i in range(lo + 1)), 2 ** m))


def main(dirs):
    rows, md = [], ["# Measurement G: numbers for the paper", "",
                    "Written by `paper/data/make_measure_g_numbers.py` from: " + ", ".join("`%s`" % d for d in dirs), ""]
    for d in dirs:
        path = os.path.join(d, "ideaA_results_small", "g_results.json")
        r = json.load(open(path, encoding="utf-8"))
        run = r["run"]
        md += ["## Run G-%s" % run, "",
               "- exit code %s (%s); stop %s; plan %s; code %s; numbers as planned: %s; flags: %s"
               % (r["exit_code"], r["exit_meaning"], r.get("stop_kind"), r["plan"]["sha256_found"],
                  (r["session"] or {}).get("code_hash"), r["numbers_as_planned"], r["flags"] or "none")]
        if r["plan"]["sha256_found"] != r["plan"]["sha256_pinned"]:
            problem("G-%s: the plan found is not the pinned one" % run)
        led = r["ledger"] if isinstance(r["ledger"], dict) else {}
        t = led.get("totals") or {}
        md.append("- ledger: %s screened shots; %s double-precision passes (of which the shots of E %s); %s passes of "
                  "NVIDIA's module (%s counted after they were made); spent: %s"
                  % (t.get("screened_shots"), t.get("double_precision_passes"),
                     t.get("double_precision_passes_of_the_measurement"), t.get("passes_of_nvidias_module"),
                     t.get("passes_of_nvidias_module_counted_after_they_were_made"), led.get("spent")))
        for key in r["order_list"]:
            o = r["orders"][key]
            k = int(o["order"])
            st = o["both"]["statistics"]
            c = o["both"]["counts"]
            # the closed blocks add up to the order's counts
            add = {"both_right": 0, "pipeline_wrong_only": 0, "matcher_wrong_only": 0, "both_wrong": 0}
            shots = 0
            for b in o["blocks"]:
                if b.get("status") == "complete":
                    shots += int(b["shots"])
                    for q in add:
                        add[q] += int(b["counts"][q])
            if add != c or shots != o["shots_made"]:
                problem("order %d: the blocks add up to %r and %d shots, the order says %r and %d"
                        % (k, add, shots, c, o["shots_made"]))
            n10, n01, n11 = c["pipeline_wrong_only"], c["matcher_wrong_only"], c["both_wrong"]
            ep, em = n10 + n11, n01 + n11
            if (ep, em) != (st["pipeline"]["errors"], st["matcher"]["errors"]):
                problem("order %d: errors %r against the statistics %r" % (k, (ep, em),
                                                                         (st["pipeline"]["errors"], st["matcher"]["errors"])))
            pr = o["pairs"]["pairs"]
            five = []
            for i in "abcde":
                q = pr[i]
                if not q["available"]:
                    five.append("(%s) does not exist" % (i,))
                    continue
                pv = sign_p(q["n10"], q["n01"])
                rej = pv < ALPHA
                if abs(float(pv) - float(q["p_value"])) > 1e-12 * max(float(pv), 1e-300) + 1e-300 or rej != q["rejects"]:
                    problem("order %d pair (%s): p-value %r recomputed %r" % (k, i, q["p_value"], float(pv)))
                five.append("(%s) %d against %d, p = %.3g%s" % (i, q["n10"], q["n01"], float(pv),
                                                                 ", rejects (%s)" % q["direction"] if rej else ""))
            dec = o["decision"]
            vend = o.get("vendor") or {}
            vo = vend.get("vendor_outcome_against_mine") or {}
            ratio = st["ratio"]
            md += ["", "### Order %d (%s; %s model, d = %d, p = %g): %s, %s"
                   % (k, o["role"], o["model"], o["d"], o["p"], dec["outcome"], dec["word"]),
                   "- status %s; %d shots of the %d fixed in advance; %.1f min of %s"
                   % (o["status"], o["shots_made"], o["shots_planned"], (o["seconds"] or 0) / 60.0, o["limit_min"]),
                   "- counts (two bases): both right %d, pipeline wrong only %d, matcher wrong only %d, both wrong %d"
                   % (c["both_right"], n10, n01, n11),
                   "- logical errors: pipeline %d (rate %.4g, %.4g to %.4g), PyMatching alone %d (rate %.4g, %.4g to %.4g)"
                   % (ep, st["pipeline"]["rate"], st["pipeline"]["interval"][0], st["pipeline"]["interval"][1],
                      em, st["matcher"]["rate"], st["matcher"]["interval"][0], st["matcher"]["interval"][1]),
                   "- ratio %.4g, 95 %% conditional interval %.4g to %.4g" % (ratio["value"], ratio["interval"][0],
                                                                            ratio["interval"][1]),
                   "- five pairs: " + "; ".join(five),
                   "- N_in %d, s %d; shots given to NVIDIA's code %d; vendor's outcome same as ours on %s of %s (different %s)"
                   % (o["n_in"], o["s"], o["shots_given_to_nvidias_code"], vo.get("same"), vo.get("rows_of_shots"),
                      vo.get("different")),
                   "- decisions of NVIDIA's module differing from ours, all inside the margin: %s"
                   % (vend.get("decisions_differing_inside_the_margin_by_run"),)]
            for basis in ("X", "Z"):
                pb = (o.get("pairs_per_basis") or {}).get(basis) or {}
                if "pairs" in pb:
                    qa = pb["pairs"]["a"]
                    md.append("- basis %s alone (descriptive): (a) %d against %d, p = %.3g"
                              % (basis, qa["n10"], qa["n01"], qa["p_value"]))
            f = o.get("f_at_the_same_p")
            if f:
                md.append("- F at the same p (exploratory): ratio %.4g (%.4g to %.4g), %d against %d in %d shots"
                          % (f["ratio"], f["interval"][0], f["interval"][1], f["n10"], f["n01"], f["shots"]))
            rows.append({"run": run, "order": k, "model": o["model"], "d": o["d"], "p": o["p"],
                         "shots": o["shots_made"], "shots_planned": o["shots_planned"], "err_pipeline": ep,
                         "err_matcher": em, "n10": n10, "n01": n01, "n11": n11, "sign_p": "%.6g" % float(sign_p(n10, n01)),
                         "rate_pipeline": "%.6g" % st["pipeline"]["rate"],
                         "rate_pipeline_lo": "%.6g" % st["pipeline"]["interval"][0],
                         "rate_pipeline_hi": "%.6g" % st["pipeline"]["interval"][1],
                         "rate_matcher": "%.6g" % st["matcher"]["rate"],
                         "rate_matcher_lo": "%.6g" % st["matcher"]["interval"][0],
                         "rate_matcher_hi": "%.6g" % st["matcher"]["interval"][1],
                         "ratio": "%.6g" % ratio["value"], "ratio_lo": "%.6g" % ratio["interval"][0],
                         "ratio_hi": "%.6g" % ratio["interval"][1], "decision": "%s %s" % (dec["outcome"], dec["word"]),
                         "vendor_same": vo.get("same"), "vendor_rows": vo.get("rows_of_shots")})
        md.append("")
    md += ["## Problems found", ""] + (["- " + p for p in PROBLEMS] or ["none"]) + [""]
    with open(os.path.join(HERE, "measure_g_numbers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(HERE, "measure_g_rates.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))
    return 1 if PROBLEMS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
