#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_numbers.py -- paper/data/numbers_for_text.md, floor.csv, pm_sampled.csv and the per-set CSV files, from
STORED results only.  Standard library only; no simulation, no network pass, no decoder.

Usage: python -I -B make_numbers.py <kaggle_dir> <paper_dir> <dir of make_fig_case_data.py>
"""
import collections
import csv
import json
import math
import os
import re
import sys

REL = {
    "S1": "resultados/2026-11-17_154931/ideaA_results_small/work/session1",
    "S2": "resultados/2026-11-18_144215_sesion2/ideaA_results_small/work/session2",
    "S3": "resultados/2026-11-19_211645_sesion3/ideaA_results_small/work/session3",
    "S4a": "resultados/2026-11-20_182753_sesion4/ideaA_results_small/work/session4",
    "S4": "resultados/2026-11-20_225137_sesion4/ideaA_results_small/work/session4",
    "P4": "dataset_code/session4_prior",
}
PS = ("0.006", "0.003")


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def quantile(sorted_vals, q):
    """Linear interpolation between order statistics (the 'inclusive' rule: position q (n - 1))."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def five(vals):
    s = sorted(vals)
    return {"n": len(s), "min": s[0], "q25": quantile(s, 0.25), "median": quantile(s, 0.5),
            "q75": quantile(s, 0.75), "max": s[-1]} if s else {"n": 0}


def f5(d, fmt="%.4f"):
    if not d.get("n"):
        return "n = 0"
    return ("n = %d; min " + fmt + ", Q1 " + fmt + ", median " + fmt + ", Q3 " + fmt + ", max " + fmt) % (
        d["n"], d["min"], d["q25"], d["median"], d["q75"], d["max"])


def prod(xs):
    r = 1.0
    for x in xs:
        r *= x
    return r


def main(argv):
    K, paper, figdir = argv[1], argv[2], argv[3]
    sys.path.insert(0, figdir)
    import make_fig_case_data as M
    P = dict((k, os.path.join(K, *v.split("/"))) for k, v in REL.items())
    data_dir = os.path.join(paper, "data")
    os.makedirs(data_dir, exist_ok=True)
    out = []                                             # lines of the markdown file
    dig = []                                             # short digest printed at the end

    def H(s):
        out.append("")
        out.append(s)
        out.append("")

    def L(s=""):
        out.append(s)

    # ------------------------------------------------------------------ load
    hits2 = jload(os.path.join(P["S2"], "search_fast_d9", "fast_d9_T9_multi_hits.json"))
    sum2 = jload(os.path.join(P["S2"], "search_fast_d9", "fast_d9_T9_multi_summary.json"))
    conf2 = jload(os.path.join(P["S2"], "confirm_hits", "confirm_summary.json"))
    sec1 = jload(os.path.join(P["S3"], "section1_results.json"))
    sec4 = jload(os.path.join(P["S3"], "section4_results.json"))
    s4 = jload(os.path.join(P["S4"], "session4_summary.json"))
    srch4 = jload(os.path.join(P["S4"], "search", "s4_accurate_d13_summary.json"))
    srch4a = jload(os.path.join(P["S4a"], "search", "s4_accurate_d13_summary.json"))
    conf4 = jload(os.path.join(P["S4"], "confirm_nvidia", "confirm_summary.json"))
    r43_4 = jload(os.path.join(P["S4"], "rule4", "r43_results.json"))
    ck44 = jload(os.path.join(P["P4"], "r44_checkpoint.json"))
    cmp1 = dict((m, jload(os.path.join(P["S1"], m, "compare_summary.json")))
                for m in ("compare_fast_d9", "compare_accurate_d13"))
    paths9 = dict((b, jload(os.path.join(P["S2"], "search_fast_d9", "fast_d9_T9_multi_%s_paths.json" % b))) for b in "XZ")
    details = hits2["details_of_the_first_200_per_basis"]
    h1 = sec1["hits"]
    by_id1 = dict((h["id"], h) for h in h1)

    out.append("# Numbers for the text, from stored results only")
    L()
    L("Written by `make_numbers.py` (standard library; nothing simulated, decoded or evaluated). Every number is "
      "followed by the file and field it comes from. Paths are relative to `L_decoder_audit/kaggle/`:")
    L()
    for k in ("S1", "S2", "S3", "S4a", "S4", "P4"):
        L("- **%s** = `%s`" % (k, REL[k]))
    L()
    L("Scripts (copies of the scratch originals): `paper/data/make_numbers.py` (this file, `floor.csv`, `pm_sampled.csv`, "
      "`radius_ratios.csv`, `pm_alone_failures.csv`) and `paper/data/make_tab_three.py` (`paper/tables/tab_three.tex`, "
      "`paper/data/tab_three.csv`); both import `paper/figs/make_fig_case_data.py` for the closed-form geometry of "
      "`circuit.py`. Usage: `python -I -B <script> <.../L_decoder_audit/kaggle> <.../paper> <.../paper/figs>`.")
    L()
    L("Files written next to this one: `floor.csv`, `pm_sampled.csv` (section h), `radius_ratios.csv` (section e, one "
      "row per certified (set, p)), `pm_alone_failures.csv` (section g), `tab_three.csv` (the rows of "
      "`paper/tables/tab_three.tex`, with the stored text of every fault and its detectors).")
    L()
    L("Quantiles use linear interpolation between order statistics (position q(n-1)). "
      "\"Certified\" = verdict `demonstrated` of the stored record (the three certificates hold).")

    # ================================================================== (a)
    H("## a. Leading term of the floor (Fast, d = 9)")
    prob = {"X": {}, "Z": {}}
    for r in details:
        for m in r["members"]:
            prob[r["basis"]][m["index"]] = m["probability"]
    L("Member probabilities: S2 `search_fast_d9/fast_d9_T9_multi_hits.json`, "
      "`details_of_the_first_200_per_basis[*].members[*].probability` (stored for p = 0.003 and 0.006 only; "
      "%d distinct mechanisms in X, %d in Z)." % (len(prob["X"]), len(prob["Z"])))
    L()
    three = sorted([r for r in details if len(r["members"]) == 3], key=lambda r: (r["basis"], r["record"]))
    L("Three-fault sets (all eight certified at both p: S3 `section1_results.json`, `hits[*].per_p`):")
    L()
    L("| set | prod q at p = 0.003 | prod q at p = 0.006 | prod (q/p) at 0.003 | prod (q/p) at 0.006 |")
    L("|---|---|---|---|---|")
    tot = dict((p, {"X": 0.0, "Z": 0.0}) for p in PS)
    A3 = dict((p, {"X": 0.0, "Z": 0.0}) for p in PS)
    for r in three:
        b = r["basis"]
        cells = []
        for p in ("0.003", "0.006"):
            pr = prod(m["probability"][p] for m in r["members"])
            tot[p][b] += pr
            A3[p][b] += pr / float(p) ** 3
        L("| %s:%d | %.4e | %.4e | %.5f | %.5f |" % (
            b, r["record"], prod(m["probability"]["0.003"] for m in r["members"]),
            prod(m["probability"]["0.006"] for m in r["members"]),
            prod(m["probability"]["0.003"] / 0.003 for m in r["members"]),
            prod(m["probability"]["0.006"] / 0.006 for m in r["members"])))
    L()
    for p in ("0.003", "0.006"):
        L("- p = %s: sum of products X %.4e, Z %.4e, **total %.4e**; A_3 = sum of prod(q_e/p): X %.5f, Z %.5f, "
          "**total %.5f**." % (p, tot[p]["X"], tot[p]["Z"], tot[p]["X"] + tot[p]["Z"], A3[p]["X"], A3[p]["Z"],
                               A3[p]["X"] + A3[p]["Z"]))
    dig.append("a: sum prod q (8 three-fault sets) p=0.003 %.3e (X %.3e, Z %.3e); p=0.006 %.3e; A_3 = %.4f (0.003), %.4f (0.006)"
               % (tot["0.003"]["X"] + tot["0.003"]["Z"], tot["0.003"]["X"], tot["0.003"]["Z"],
                  tot["0.006"]["X"] + tot["0.006"]["Z"], A3["0.003"]["X"] + A3["0.003"]["Z"],
                  A3["0.006"]["X"] + A3["0.006"]["Z"]))
    L("- These are the products of the members' probabilities alone, without the factor prod(1 - q_j) over the other "
      "mechanisms that the stored floor contains (`rate_sums.py:7-9`). q_e/p is not exactly constant in p "
      "(e.g. 1.19718 at 0.003 and 1.19436 at 0.006 for the commonest mechanism), hence two values of A_3.")
    # four-fault sets
    four = [h for h in h1 if h["n_faults"] == 4]
    det_keys = set((r["basis"], r["record"]) for r in details)
    n_det = sum(1 for h in four if (h["basis"], h["record"]) in det_keys)
    cov = [h for h in four if all(m in prob[h["basis"]] for m in h["members"])]
    L()
    L("Four-fault sets: %d in S3 `section1_results.json` (`hits[*]` with `n_faults` = 4). Member probabilities are "
      "stored for **%d of the %d**: %d have their own detailed record in S2, and for %d more every member also "
      "appears in some detailed record of the same basis." % (len(four), len(cov), len(four), n_det, len(cov) - n_det))
    L()
    L("| p | basis | four-fault sets certified at p | of which with stored probabilities | sum of prod q | A_4 = sum of prod(q/p) |")
    L("|---|---|---|---|---|---|")
    a4tot = {}
    for p in ("0.003", "0.006"):
        a4tot[p] = [0, 0, 0.0, 0.0]
        for b in "XZ":
            cert = [h for h in four if h["basis"] == b and h["per_p"][p]["verdict"] == "demonstrated"]
            have = [h for h in cert if all(m in prob[b] for m in h["members"])]
            s = sum(prod(prob[b][m][p] for m in h["members"]) for h in have)
            a = sum(prod(prob[b][m][p] / float(p) for m in h["members"]) for h in have)
            L("| %s | %s | %d | %d | %.4e | %.4f |" % (p, b, len(cert), len(have), s, a))
            a4tot[p][0] += len(cert); a4tot[p][1] += len(have); a4tot[p][2] += s; a4tot[p][3] += a
        L("| %s | both | %d | %d | %.4e | %.4f |" % (p, a4tot[p][0], a4tot[p][1], a4tot[p][2], a4tot[p][3]))
    dig.append("a: four-fault: probabilities stored for %d of %d; p=0.003: sum prod q %.3e over %d of %d certified, A_4 >= %.3f"
               % (len(cov), len(four), a4tot["0.003"][2], a4tot["0.003"][1], a4tot["0.003"][0], a4tot["0.003"][3]))
    L()
    L("The four-fault sums are lower bounds of the full four-fault term (sets without stored probabilities are left out).")
    # cross-check with the stored floor
    rows = sorted(sec4["grid_values"]["rows"], key=lambda r: r["k"])
    r0 = rows[0]
    n3 = collections.Counter((s["basis"], s.get("kind")) for s in sec4["pipeline_sets"]
                             if len(s["members"]) == 3 and s.get("in_grid_universe"))
    L()
    L("Cross-check with the stored floor at the lowest grid value p = %g (S3 `section4_results.json`, "
      "`grid_values.rows[k=0].per_basis`): F_X = %.4e, F_Z = %.4e, so F/p^3 = %.4f (X) and %.4f (Z), against "
      "A_3 = %.4f (X) and %.4f (Z) from the eight sets at p = 0.003. The stored floor also counts the time "
      "translations and the factor prod(1 - q): three-fault sets in its universe by (basis, kind): %s "
      "(`pipeline_sets[*]` with three members and `in_grid_universe`)."
      % (r0["p"], math.exp(r0["per_basis"]["X"]["log_F_pipe"]), math.exp(r0["per_basis"]["Z"]["log_F_pipe"]),
         math.exp(r0["per_basis"]["X"]["log_F_pipe"]) / r0["p"] ** 3,
         math.exp(r0["per_basis"]["Z"]["log_F_pipe"]) / r0["p"] ** 3, A3["0.003"]["X"], A3["0.003"]["Z"],
         ", ".join("%s/%s: %d" % (k[0], k[1], v) for k, v in sorted(n3.items()))))
    r50 = rows[50]
    L("- At the grid value nearest to 0.003, p = %.6g (k = 50): stored floor F_X + F_Z = %.3e; "
      "A_3 p^3 with A_3 = %.4f gives %.3e, %.1e times the stored floor, which also contains the factor "
      "prod(1 - q_j) over all the other mechanisms."
      % (r50["p"], math.exp(r50["per_basis"]["X"]["log_F_pipe"]) + math.exp(r50["per_basis"]["Z"]["log_F_pipe"]),
         A3["0.003"]["X"] + A3["0.003"]["Z"], (A3["0.003"]["X"] + A3["0.003"]["Z"]) * r50["p"] ** 3,
         (A3["0.003"]["X"] + A3["0.003"]["Z"]) * r50["p"] ** 3
         / (math.exp(r50["per_basis"]["X"]["log_F_pipe"]) + math.exp(r50["per_basis"]["Z"]["log_F_pipe"]))))

    a3 = A3["0.003"]["X"] + A3["0.003"]["Z"]
    L("- With the lower bound A_4 >= %.1f (p = 0.003), the four-fault term A_4 p^4 equals the three-fault term "
      "A_3 p^3 at p = A_3/A_4 <= %.2e. At p = 0.003 the sums of products are %.3e (three faults) and at least %.3e "
      "(four faults); at p = 0.006, %.3e and at least %.3e."
      % (a4tot["0.003"][3], a3 / a4tot["0.003"][3], tot["0.003"]["X"] + tot["0.003"]["Z"], a4tot["0.003"][2],
         tot["0.006"]["X"] + tot["0.006"]["Z"], a4tot["0.006"][2]))
    dig.append("a: p^4 term overtakes p^3 at p <= %.2e (A_4 >= %.1f)" % (a3 / a4tot["0.003"][3], a4tot["0.003"][3]))

    # ================================================================== (b)
    H("## b. Fast, d = 9: the 490 certified sets")
    L("Source: S3 `section1_results.json`, `hits[*]` (490; 480 certified at both p).")
    L()
    cal9 = cmp1["compare_fast_d9"]["largest_calibration_difference"]["fast_d9_T9"]
    mar9 = cmp1["compare_fast_d9"]["margins"]["fast_d9_T9"]
    mg = sorted(h["decision_margin_f64"] for h in h1)
    hmin = min(h1, key=lambda h: h["decision_margin_f64"])
    L("- Decision margin (`decision_margin_f64`, smallest |logit| over the 2,097 decisions): smallest **%.6g** (%s), "
      "median **%.4f**; %s." % (mg[0], hmin["id"], quantile(mg, 0.5), f5(five(mg))))
    L("- Margin > %.5f (largest 16-bit calibration difference; S1 `compare_fast_d9/compare_summary.json`, "
      "`largest_calibration_difference.fast_d9_T9` = %.6g): **%d of 490**. Margin > %.5f (margin of rule 1b; same "
      "file, `margins.fast_d9_T9`): **%d of 490**." % (cal9, cal9, sum(1 for x in mg if x > cal9), mar9,
                                                       sum(1 for x in mg if x > mar9)))
    both = [h for h in h1 if h["demonstrated_at_both_p"]]
    mgb = sorted(h["decision_margin_f64"] for h in both)
    L("- The same for the 480 certified at both p: smallest %.6g, median %.4f; above %.5f: %d; above %.5f: %d."
      % (mgb[0], quantile(mgb, 0.5), cal9, sum(1 for x in mgb if x > cal9), mar9, sum(1 for x in mgb if x > mar9)))
    mgap = sorted((h["r43"]["min_gap"], h["id"]) for h in h1)
    L("- Certified margin m(F) = smallest (|centre| - radius) of the interval certificate (`r43.min_gap`): "
      "smallest %.6g (%s), median %.4f; largest radius %.3g (`r43.max_radius`)."
      % (mgap[0][0], mgap[0][1], quantile([x[0] for x in mgap], 0.5), max(h["r43"]["max_radius"] for h in h1)))
    gaps = []
    nev = []
    for h in h1:
        for p in PS:
            if h["per_p"][p]["verdict"] != "demonstrated":
                continue
            v = h["r44"][p]
            gaps.append((v["gap_s"], v["gap_s"] / v["delta_s"], h["id"], p, "raw symptom"))
            gaps.append((v["gap_sp"], v["gap_sp"] / v["delta_sp"], h["id"], p, "residual"))
            nev.append((v["n_events_s"], v["n_events_sp"], h["id"], p))
    g0 = min(gaps)
    g1 = min(gaps, key=lambda x: x[1])
    L("- Exact-weight certificate (`r44[p].gap_s`, `gap_sp`, `delta_s`, `delta_sp`) over the %d certified (set, p): "
      "smallest gap **%.6f** (%s, p = %s, %s; gap/delta = %.3g); smallest gap/delta **%.3g** (%s, p = %s, %s; gap %.6f). "
      "Largest delta %.3g." % (len(nev), g0[0], g0[2], g0[3], g0[4], g0[1], g1[1], g1[2], g1[3], g1[4], g1[0],
                              max(max(h["r44"][p]["delta_s"], h["r44"][p]["delta_sp"]) for h in h1 for p in PS
                                  if h["per_p"][p]["verdict"] == "demonstrated")))
    e0 = max(nev)
    e1 = max(nev, key=lambda x: x[1])
    L("- Largest number of detection events of a certified set (`r44[p].n_events_s`): **%d** (%s); of a residual "
      "(`n_events_sp`): %d (%s). Distribution of the number of events over the 490: %s."
      % (e0[0], e0[2], e1[1], e1[2],
         ", ".join("%d: %d" % kv for kv in sorted(collections.Counter(h["symptom_weight"] for h in h1).items()))))
    dig.append("b: Fast 490 margins: min %.3g (%s), median %.4f; > %.4f: %d; > %.5f: %d; min gap %.4f (gap/delta %.3g), min gap/delta %.3g; max events %d"
               % (mg[0], hmin["id"], quantile(mg, 0.5), cal9, sum(1 for x in mg if x > cal9), mar9,
                  sum(1 for x in mg if x > mar9), g0[0], g0[1], g1[1], e0[0]))

    # ================================================================== (c)
    H("## c. Accurate, d = 13: the 584 certified sets")
    cert4 = [h for h in s4["hits"] if h.get("demonstrated_at_both_p")]
    cal13 = cmp1["compare_accurate_d13"]["largest_calibration_difference"]["accurate_d13_T13"]
    mar13 = cmp1["compare_accurate_d13"]["margins"]["accurate_d13_T13"]
    m4 = sorted(h["margin_f64"] for h in cert4)
    L("Source: S4 `session4_summary.json`, `hits[*]` with `demonstrated_at_both_p` (%d sets: %s)."
      % (len(cert4), ", ".join("family %s, %d faults: %d" % (k[0], k[1], v) for k, v in sorted(
          collections.Counter((h["family"], h["n_faults"]) for h in cert4).items()))))
    L()
    L("- `margin_f64`: %s." % f5(five(m4)))
    L("- Margin > %.5f (largest 16-bit calibration difference; S1 `compare_accurate_d13/compare_summary.json`, "
      "`largest_calibration_difference.accurate_d13_T13`): **%d of %d**. Margin > %.5f (margin of rule 1b; "
      "`margins.accurate_d13_T13`): **%d of %d**." % (cal13, sum(1 for x in m4 if x > cal13), len(m4), mar13,
                                                     sum(1 for x in m4 if x > mar13), len(m4)))
    for fam in ("D", "A"):
        mm = sorted(h["margin_f64"] for h in cert4 if h["family"] == fam)
        L("  - family %s: %s; above %.5f: %d; above %.5f: %d." % (fam, f5(five(mm)), cal13,
                                                              sum(1 for x in mm if x > cal13), mar13,
                                                              sum(1 for x in mm if x > mar13)))
    r43by = dict((it["id"], it) for it in r43_4["items"])
    mg4 = sorted((r43by[h["id"]]["r43"]["min_gap"], h["id"]) for h in cert4)
    L("- Certified margin m(F) (S4 `rule4/r43_results.json`, `items[*].r43.min_gap`): smallest %.6g (%s), "
      "%s; smallest |centre|/radius %.4g (`r43_min_margin_over_radius`)."
      % (mg4[0][0], mg4[0][1], f5(five([x[0] for x in mg4])), min(h["r43_min_margin_over_radius"] for h in cert4)))
    dig.append("c: Accurate 584 margins: %s; > %.4f: %d; > %.5f: %d" % (f5(five(m4)), cal13,
                                                                      sum(1 for x in m4 if x > cal13), mar13,
                                                                      sum(1 for x in m4 if x > mar13)))

    items_c = {}
    for key, v in ck44["items"].items():
        items_c[(key.split(":", 1)[1].rsplit(":", 1)[0], key.rsplit(":", 1)[1])] = v
    g4, ev4 = [], []
    for h in cert4:
        for p in PS:
            v = items_c[(h["id"], p)]
            g4.append((v["gap_s"], v["gap_s"] / v["delta_s"], h["id"], p, "raw symptom"))
            g4.append((v["gap_sp"], v["gap_sp"] / v["delta_sp"], h["id"], p, "residual"))
            ev4.append((v["n_events_s"], v["n_events_sp"], h["id"]))
    ga, gb = min(g4), min(g4, key=lambda x: x[1])
    L("- Exact-weight certificate (P4 `r44_checkpoint.json`, `items[\"r44:<id>:<p>\"]`; both p for all 584, %d "
      "items): smallest gap **%.6f** (%s, p = %s, %s; gap/delta = %.3g); smallest gap/delta **%.3g** (%s, p = %s, "
      "%s). Largest number of detection events of a certified set: %d (%s); of a residual: %d."
      % (len(ev4), ga[0], ga[2], ga[3], ga[4], ga[1], gb[1], gb[2], gb[3], gb[4], max(ev4)[0], max(ev4)[2],
         max(x[1] for x in ev4)))

    # ================================================================== (d)
    H("## d. The vendor's runs as shipped")
    VAR = ("mine_f64", "nvidia_fp64", "asshipped", "asshipped_nocompile", "runner_compile1", "runner_compile0")
    L("Variants (`confirm_hits.py`): `nvidia_fp64` = the vendor's module in double precision; `asshipped` = its "
      "16-bit module with compilation; `asshipped_nocompile` = 16-bit without compilation; `runner_compile1/0` = the "
      "vendor's unmodified program with and without compilation. A flag is True when the set is a failure of that "
      "variant with PyMatching alone right (the OUTCOME); decision-by-decision differences are stored only as "
      "totals per run.")
    L()
    # Fast
    rows2 = []
    with open(os.path.join(P["S2"], "confirm_hits", "confirm_hits.csv"), encoding="utf-8", newline="") as f:
        rows2 = list(csv.DictReader(f))
    sets2 = collections.defaultdict(dict)
    for r in rows2:
        sets2[(r["basis"], int(r["record"]))][r["p"]] = r
    n_all = sum(1 for k, v in sets2.items() if all(all(r[c] == "True" for c in VAR) for r in v.values()))
    n_some = sum(1 for k, v in sets2.items() if any(r["confirmed_as_shipped"] == "True" for r in v.values()))
    n_bothp = sum(1 for k, v in sets2.items() if all(r["confirmed_as_shipped"] == "True" for r in v.values()))
    disagree = sum(1 for r in rows2 if len(set(r[c] for c in VAR)) > 1)
    dd = [(name, rn, rv.get("decisions_differing_from_my_f64")) for name, case in conf2["cases"].items()
          for rn, rv in case["runs"].items() if "decisions_differing_from_my_f64" in rv]
    L("**Fast, d = 9 (S2 `confirm_hits/confirm_hits.csv`, %d rows = %d sets x 2 values of p; `confirm_summary.json`).**"
      % (len(rows2), len(sets2)))
    L()
    L("- Outcome: confirmed as shipped at some p **%d of %d** (`hits_confirmed_as_shipped` = %d), at both p %d; all six "
      "variants True at both p for %d sets; rows in which the variants disagree with one another: **%d**."
      % (n_some, len(sets2), conf2["hits_confirmed_as_shipped"], n_bothp, n_all, disagree))
    L("- Decisions: `cases[*].runs[*].decisions_differing_from_my_f64` = %s in all %d (case, variant) entries "
      "(`fp64`, `asshipped`, `asshipped_nocompile` at both p and both bases). **All 490 sets have 16-bit decisions "
      "identical to the double-precision ones in every vendor variant.** Largest logit difference of the vendor's "
      "double precision: %.3g." % (sorted(set(x[2] for x in dd)), len(dd),
                                 max(rv.get("largest_logit_difference", 0.0) for case in conf2["cases"].values()
                                     for rv in case["runs"].values())))
    # Accurate
    L()
    L("**Accurate, d = 13 (S4 `confirm_nvidia/confirm_summary.json`, `confirm_hits.csv`): the first 2,000 failing "
      "sets of each basis in the order of the search (4,000 sets; all 584 certified ones are among them).**")
    L()
    L("| case | variant | decisions differing from double precision | inside the margin | outside | pipeline failures of 2,000 |")
    L("|---|---|---|---|---|---|")
    for name in sorted(conf4["cases"]):
        for rn in ("fp64", "asshipped", "asshipped_nocompile", "runner_compile1", "runner_compile0", "mine_f64"):
            rv = conf4["cases"][name]["runs"][rn]
            L("| %s | %s | %s | %s | %s | %s |" % (name, rn, rv.get("decisions_differing_from_my_f64", "-"),
                                               rv.get("of_which_inside_the_margin", "-"),
                                               rv.get("of_which_outside_the_margin", "-"), rv.get("pipeline_failures")))
    hits4 = dict(("%s:%d" % (b, h["record"]), h) for b, lst in conf4["hits"].items() for h in lst)
    differ = [i for i, h in hits4.items() if any(len(set(pp[c] for c in VAR)) > 1 for pp in h["per_p"].values())]
    cert_ids = set(h["id"] for h in cert4)
    cert_in = [i for i in cert_ids if i in hits4]
    cert_all_true = [i for i in cert_in if all(all(pp[c] for c in VAR) for pp in hits4[i]["per_p"].values())]
    n_safe = sum(1 for h in cert4 if h["margin_f64"] > mar13)
    tot_diff = max(conf4["cases"][n]["runs"]["asshipped"]["decisions_differing_from_my_f64"] for n in conf4["cases"])
    L()
    L("- Outcome: `hits_confirmed_as_shipped` = %d of %d. Sets whose variants disagree at some p: **%s**. Of the 584 "
      "certified sets, %d are in the file and all six variants are True at both p for %d."
      % (conf4["hits_confirmed_as_shipped"], conf4["hits_examined"], ", ".join(sorted(differ)), len(cert_in),
         len(cert_all_true)))
    L("- Decisions: the only run with differing decisions is `asshipped` (16 bits, compiled) in basis X: %d decisions, "
      "all inside the margin (|logit| of double precision <= %.5f, `confirm_hits.py:305-313`), the same count at both "
      "p (the network's output does not depend on p). `asshipped_nocompile` and `fp64`: 0 in both bases; basis Z: 0 "
      "in every variant. The file does not say in which rows the %d decisions lie (per-row decisions are on Kaggle: "
      "`work/session4/ref_nvidia/accurate_d13_T13_p0.0060/X/asshipped/decisions_packed.npy`)."
      % (tot_diff, mar13, tot_diff))
    L("- What follows for the 584 certified sets: a differing decision needs a double-precision |logit| <= %.5f, so "
      "the **%d sets with margin above %.5f have 16-bit decisions identical to the double-precision ones in every "
      "vendor variant**. For the other %d (margin <= %.5f; %d in basis X, %d in basis Z) identity holds in "
      "`asshipped_nocompile` and `fp64`; in `asshipped` it holds for all those of basis Z and cannot be decided "
      "locally for those of basis X: the two uncertified sets below hold at least 2 of the %d differing decisions, "
      "so at most %d certified sets of basis X contain one."
      % (mar13, n_safe, mar13, len(cert4) - n_safe, mar13,
         sum(1 for h in cert4 if h["margin_f64"] <= mar13 and h["basis"] == "X"),
         sum(1 for h in cert4 if h["margin_f64"] <= mar13 and h["basis"] == "Z"), tot_diff, tot_diff - 2))
    dig.append("d: Fast: all 490 identical decisions in every variant; Accurate: %d decisions differ (asshipped compiled, X only); "
               "%d of 584 surely identical (margin > %.5f); outcome differs for %s" % (tot_diff, n_safe, mar13, sorted(differ)))
    L()
    L("**The two sets X:96870 and X:98108** (S4 `confirm_nvidia/confirm_hits.csv`; `session4_summary.json`, `hits[*]`; "
      "`rule4/r43_results.json`; P4 `r44_checkpoint.json`, `items[\"r44:<id>:<p>\"]`):")
    L()
    crow = collections.defaultdict(dict)
    with open(os.path.join(P["S4"], "confirm_nvidia", "confirm_hits.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if (r["basis"], r["record"]) in (("X", "96870"), ("X", "98108")):
                crow["%s:%s" % (r["basis"], r["record"])][r["p"]] = r
    s4by = dict((h["id"], h) for h in s4["hits"])
    for i in ("X:96870", "X:98108"):
        h = s4by[i]
        L("- **%s**: family %s, %d faults, members %s, `margin_f64` = %.6g, %d detection events, residual of %d."
          % (i, h["family"], h["n_faults"], h["members"], h["margin_f64"], h["symptom_weight"], h["residual_weight"]))
        for p in ("0.003", "0.006"):
            r = crow[i][p]
            L("  - p = %s: %s; `confirmed_as_shipped` %s, `copies_agree` %s."
              % (p, ", ".join("%s %s" % (c, r[c]) for c in VAR), r["confirmed_as_shipped"], r["copies_agree"]))
        r43 = r43by[i].get("r43") or {}
        if r43.get("holds") is None:
            L("  - R4.3 (interval certificate): **not reached** (%s)." % (r43.get("reason"),))
        else:
            L("  - R4.3 (interval certificate): holds = **%s**; smallest |centre| %.6g, `min_gap` %.6g, largest radius "
              "%.3g, |centre|/radius >= %.4g; %d decisions certified positive, %d uncertain."
              % (r43["holds"], r43["min_abs_centre"], r43["min_gap"], r43["max_radius"], r43["min_margin_over_radius"],
                 r43["n_certified_positive"], r43["n_uncertain"]))
        for p in ("0.003", "0.006"):
            v = ck44["items"].get("r44:%s:%s" % (i, p))
            if v is None:
                L("  - R4.4 at p = %s: no item in the local checkpoint." % p)
            else:
                L("  - R4.4 (exact weights) at p = %s: holds = **%s**; raw symptom right %.4f against wrong %.4f; residual "
                  "wrong %.4f against right %.4f; `pre_L` = %d." % (p, v["holds"], v["W_s_right"], v["W_s_wrong"],
                                                                 v["W_sp_wrong"], v["W_sp_right"], v["pre_L"]))
        L("  - Verdict of the session (`per_p[*]`): %s."
          % "; ".join("p = %s: %s (failing: %s; undecided: %s)" % (p, h["per_p"][p]["verdict"],
                                                                 h["per_p"][p]["failing_steps"],
                                                                 h["per_p"][p]["undecided_steps"]) for p in ("0.003", "0.006")))
    p13 = jload(os.path.join(P["S4a"], "search", "s4_accurate_d13_X_paths.json"))["kept"]
    L("- Both are subsets of the exact minimum-weight path of basis X (S4a `search/s4_accurate_d13_X_paths.json`, "
      "`kept[0].mechanisms`, weight %.4f): %s."
      % (p13[0]["weight"], ", ".join("%s %s" % (i, set(s4by[i]["members"]) <= set(p13[0]["mechanisms"]))
                                     for i in ("X:96870", "X:98108"))))
    L("- X:96870 is X:98108 plus mechanism 4242; both have the same smallest |logit| and the same residual events. "
      "In both, the runs WITH compilation (`asshipped`, `runner_compile1`) return the right outcome and the runs "
      "without compilation, the vendor's double precision and the audit's copy return the failure.")

    # ================================================================== (e)
    H("## e. The matcher's provable radius: W(s, right) against W_min(p)/2")
    L("Lemma used: for an exact minimum-weight matcher, W(s, right) < W_min/2 implies that it is right, because "
      "W(s, right) + W(s, wrong) >= W_min for every syndrome (two solutions of different class differ by a logical "
      "operator), with equality when s is the syndrome of a subset of a minimum-weight logical path.")
    L()
    L("**d = 9.** Stored exact minimum at p = 0.006 (Dijkstra on the matcher's graph): S2 "
      "`search_fast_d9/fast_d9_T9_multi_{X,Z}_paths.json`, `w_min` = %.6f (X), %.6f (Z); 9 edges; one path per basis."
      % (paths9["X"]["w_min"], paths9["Z"]["w_min"]))
    L()
    wmin9 = {}
    L("| basis | p | family-A sets | W_right + W_wrong over them (min .. max) | min over all 490 raw symptoms | min over the residuals | 5-subsets of the path (S3 section 4) | stored W_min |")
    L("|---|---|---|---|---|---|---|---|")
    pm_sets = sec4["pymatching_sets"]
    for b in "XZ":
        for p in PS:
            fa = [h["r44"][p]["W_s_right"] + h["r44"][p]["W_s_wrong"] for h in h1
                  if h["basis"] == b and h["family"] == "A" and h["r44"][p].get("decided")]
            al = [h["r44"][p]["W_s_right"] + h["r44"][p]["W_s_wrong"] for h in h1
                  if h["basis"] == b and h["r44"][p].get("decided")]
            sp = [h["r44"][p]["W_sp_right"] + h["r44"][p]["W_sp_wrong"] for h in h1
                  if h["basis"] == b and h["r44"][p].get("decided")
                  and math.isfinite(h["r44"][p]["W_sp_right"]) and math.isfinite(h["r44"][p]["W_sp_wrong"])]
            pm = [s["per_p"][p]["r44_analogue"]["W_s_right"] + s["per_p"][p]["r44_analogue"]["W_s_wrong"]
                  for s in pm_sets if s["basis"] == b and s.get("kind") == "subset" and p in s.get("per_p", {})]
            wmin9[(b, p)] = min(fa + pm)
            stored = ("%.6f" % paths9[b]["w_min"]) if p == "0.006" else "not stored"
            L("| %s | %s | %d | %.6f .. %.6f | %.6f | %.6f | %d sets, %.6f .. %.6f | %s |"
              % (b, p, len(fa), min(fa), max(fa), min(al), min(sp), len(pm), min(pm), max(pm), stored))
    L()
    L("- At p = 0.006 the sums over the family-A sets and over the 5-subsets reproduce the stored W_min "
      "(differences: X %.2e, Z %.2e)." % (abs(wmin9[("X", "0.006")] - paths9["X"]["w_min"]),
                                         abs(wmin9[("Z", "0.006")] - paths9["Z"]["w_min"])))
    L("- At p = 0.003 the sums give the weight, at 0.003, of the path that is minimal at 0.006: **%.6f (X), %.6f (Z)**. "
      "Every stored sum is >= W_min(0.003), so this is an UPPER bound of W_min(0.003); it equals W_min(0.003) if that "
      "path is still minimal at 0.003, which no stored number shows (the path finder ran at p = 0.006 only: "
      "`params.graph_p`). No stored raw symptom or residual gives a smaller sum." % (wmin9[("X", "0.003")],
                                                                                   wmin9[("Z", "0.003")]))
    # ratios d = 9
    g9 = M.geometry(9)
    wedge9 = dict(((b, p), sec1["oracles"]["d9_%s_p%s" % (b, p)]["discretisation"]["min_weight"]) for b in "XZ" for p in PS)

    def split(events, matching, basis, g, T):
        """(events of the basis type, events of the other type, pairs of the other type, parity of those pairs)."""
        kind = dict((k, M.detector_info(k, g, T, basis)["kind"]) for k in events)
        n_b = sum(1 for k in events if kind[k] == basis)
        other = [m for m in matching if kind[m[0]] != basis]
        bad = sum(1 for m in other if m[2] != 0 or (m[1] >= 0 and kind[m[1]] == basis))
        return n_b, len(events) - n_b, len(other), bad

    rat9 = []
    for h in h1:
        for p in PS:
            if h["per_p"][p]["verdict"] != "demonstrated":
                continue
            v = h["r44"][p]
            b = h["basis"]
            n_b, n_o, pairs_o, bad = split(v["events_s"], v["matching_s"][v["right_class_s"]], b, g9, 9)
            wm = wmin9[(b, p)]
            rat9.append({"d": 9, "id": h["id"], "basis": b, "p": p, "family": h["family"], "n_faults": h["n_faults"],
                         "W_right": v["W_s_right"], "W_wrong": v["W_s_wrong"], "W_min": wm,
                         "ratio": v["W_s_right"] / wm, "events_basis_type": n_b, "events_other_type": n_o,
                         "pairs_other_type": pairs_o, "min_edge_weight": wedge9[(b, p)],
                         "component_upper_bound": v["W_s_right"] - pairs_o * wedge9[(b, p)],
                         "ratio_component_upper_bound": (v["W_s_right"] - pairs_o * wedge9[(b, p)]) / wm,
                         "inconsistent_other_pairs": bad})

    def kinds_of(events, basis, g, T):
        eb = frozenset(k for k in events if M.detector_info(k, g, T, basis)["kind"] == basis)
        return eb, frozenset(events) - eb

    def fin(x):
        return float("inf") if x is None else float(x)

    def classw(right_class, w_right, w_wrong):
        return (fin(w_right), fin(w_wrong)) if right_class == 0 else (fin(w_wrong), fin(w_right))

    def propagate(obs):
        """obs: (E_b, E_o, W0, W1) of every stored syndrome of one basis and p.  The two detector types do not
        interact, so W_c = B[E_b][c] + O[E_o].  A syndrome with events of one type only fixes B or O; the others
        follow by subtraction.  Returns (B, O, number of violations of the identity where both are known)."""
        B, O = {}, {}
        for eb, eo, w0, w1 in obs:
            if eb and not eo:
                B[eb] = (w0, w1)
            elif eo and not eb and math.isfinite(w0):
                O[eo] = w0
        changed = True
        while changed:
            changed = False
            for eb, eo, w0, w1 in obs:
                if not eb or not eo:
                    continue
                if eb in B and eo not in O:
                    for w, bb in ((w0, B[eb][0]), (w1, B[eb][1])):
                        if math.isfinite(w) and math.isfinite(bb):
                            O[eo] = w - bb
                            changed = True
                            break
                elif eo in O and eb not in B:
                    B[eb] = (w0 - O[eo], w1 - O[eo])
                    changed = True
        bad = 0
        for eb, eo, w0, w1 in obs:
            if eb in B and eo in O:
                for c, w in ((0, w0), (1, w1)):
                    if math.isfinite(w) and math.isfinite(B[eb][c]) and abs(w - B[eb][c] - O[eo]) > 1e-6:
                        bad += 1
        return B, O, bad

    def annotate(rat, getv, Bmap, g, T):
        for r in rat:
            v = getv(r)
            eb, eo = kinds_of(v["events_s"], r["basis"], g, T)
            exact = None
            if not eo:
                exact = r["W_right"]
            elif not eb:
                exact = 0.0
            elif eb in Bmap[(r["basis"], r["p"])]:
                exact = Bmap[(r["basis"], r["p"])][eb][v["right_class_s"]]
            r["component_exact"] = exact
            r["ratio_component_exact"] = None if exact is None else exact / r["W_min"]
            if exact is not None:
                r["status"] = "inside (exact)" if exact < 0.5 * r["W_min"] else "outside (exact)"
            elif r["component_upper_bound"] < 0.5 * r["W_min"]:
                r["status"] = "inside (upper bound)"
            else:
                r["status"] = "not determined"

    def status_lines(rat, tag, bad):
        for p in PS:
            rr = [r for r in rat if r["p"] == p]
            c = collections.Counter(r["status"] for r in rr)
            ex = [r["ratio_component_exact"] for r in rr if r["component_exact"] is not None]
            pure = sum(1 for r in rr if r["events_other_type"] == 0)
            L("- %s, p = %s: the exact weight of the basis-type component is derivable for **%d of %d** (%d with "
              "events of the basis type only, %d by subtraction); its ratio to W_min: %s. Classification against "
              "W_min/2: **inside %d** (exact) + %d (by the upper bound), **outside %d** (exact), not determined %d."
              % (tag, p, len(ex), len(rr), pure, len(ex) - pure, f5(five(ex)), c["inside (exact)"],
                 c["inside (upper bound)"], c["outside (exact)"], c["not determined"]))
        L("- Subtraction: a stored syndrome whose events are all of one type fixes the weight of that part; the "
          "other part of any stored syndrome that shares it follows from W = W(basis type) + W(other type). "
          "Violations of this identity where both parts are known: %d." % bad)

    def ratio_table(rat, label):
        L("| %s | p | certified (set, p) | ratio < 0.5 | ratio >= 0.5 | min | Q1 | median | Q3 | max |" % label)
        L("|---|---|---|---|---|---|---|---|---|---|")
        for p in PS:
            for b in ("X", "Z", "both"):
                rr = [r["ratio"] for r in rat if r["p"] == p and (b == "both" or r["basis"] == b)]
                if not rr:
                    continue
                f = five(rr)
                L("| %s | %s | %d | %d | %d | %.4f | %.4f | %.4f | %.4f | %.4f |"
                  % (b, p, f["n"], sum(1 for x in rr if x < 0.5), sum(1 for x in rr if x >= 0.5), f["min"], f["q25"],
                     f["median"], f["q75"], f["max"]))

    obs9 = collections.defaultdict(list)
    for h in h1:
        for p in PS:
            v = h["r44"][p]
            if not v.get("decided"):
                continue
            eb, eo = kinds_of(v["events_s"], h["basis"], g9, 9)
            obs9[(h["basis"], p)].append((eb, eo) + classw(v["right_class_s"], v["W_s_right"], v["W_s_wrong"]))
            eb, eo = kinds_of(v["events_sp"], h["basis"], g9, 9)
            obs9[(h["basis"], p)].append((eb, eo) + classw(v["right_class_sp"], v["W_sp_right"], v["W_sp_wrong"]))
    for st in pm_sets:
        for p in PS:
            ra = st.get("per_p", {}).get(p, {}).get("r44_analogue")
            if ra and ra.get("decided"):
                eb, eo = kinds_of(st["grid_input"]["events_s"], st["basis"], g9, 9)
                obs9[(st["basis"], p)].append((eb, eo) + classw(st["grid_input"]["obs"], ra["W_s_right"], ra["W_s_wrong"]))
    B9, bad9 = {}, 0
    for key in obs9:
        B9[key], _o, _bad = propagate(obs9[key])
        bad9 += _bad
    annotate(rat9, lambda r: by_id1[r["id"]]["r44"][r["p"]], B9, g9, 9)
    L()
    L("Ratio W(s, right)/W_min(p) for every certified (set, p) (S3 `section1_results.json`, `hits[*].r44[p].W_s_right`; "
      "W_min as above: stored at 0.006, the upper bound at 0.003, so the ratios at 0.003 are LOWER bounds of the true "
      "ratios):")
    L()
    ratio_table(rat9, "basis (d = 9)")
    L()

    def comp_lines(rat, tag):
        for p in PS:
            rr = [r for r in rat if r["p"] == p]
            if not rr:
                continue
            pure = [r for r in rr if r["events_other_type"] == 0]
            mixed = [r for r in rr if r["events_other_type"] > 0]
            L("- %s, p = %s: %d of %d certified sets have events of the basis type only (the component IS the whole "
              "symptom: %d of them below 0.5); %d also have events of the other type, for which only the upper bound "
              "W_right - (pairs of the other type) x (lightest edge, %.4f X / %.4f Z) is derivable: with it %d of the "
              "%d are below 0.5 (against %d with the whole W_right). In all: **%d of %d below 0.5 with the whole "
              "weight, %d with the bound on the component**."
              % (tag, p, len(pure), len(rr), sum(1 for r in pure if r["ratio"] < 0.5), len(mixed),
                 rr[0]["min_edge_weight"] if rr[0]["basis"] == "X" else [r for r in rr if r["basis"] == "X"][0]["min_edge_weight"],
                 [r for r in rr if r["basis"] == "Z"][0]["min_edge_weight"],
                 sum(1 for r in mixed if r["ratio_component_upper_bound"] < 0.5), len(mixed),
                 sum(1 for r in mixed if r["ratio"] < 0.5), sum(1 for r in rr if r["ratio"] < 0.5), len(rr),
                 sum(1 for r in rr if r["ratio_component_upper_bound"] < 0.5)))

    L("The logical-carrying component. In a memory experiment of basis B only the detectors of B-type checks can carry "
      "the observable, and the matcher's graph has no edge between the two types (S1 `compare_table.txt`, row "
      "`error model`: `cross-type components=0`). The stored records give the total weights and, in "
      "`r44[p].matching_s`, WHICH events are paired, but **no weight per pair**: the weight of the component alone is "
      "not stored. What is derivable: the type of every event (detector index, `circuit.py:379-409`), the number of "
      "pairs of the other type in the stored optimal pairing, and the lightest edge of the graph "
      "(S3 `section1_results.json`, `oracles.*.discretisation.min_weight`; for d = 13, S4a `session4_summary.json`, "
      "`r44.oracles.*.discretisation.min_weight`), hence an upper bound of the component.")
    L()
    comp_lines(rat9, "d = 9")
    status_lines(rat9, "d = 9", bad9)
    b3 = [r["ratio"] for r in rat9 if r["p"] == "0.003" and r["ratio"] < 0.5]
    L("- Sensitivity at p = 0.003 (W_min is an upper bound there): the largest ratio below 0.5 is %.4f, so the %d "
      "sets counted below 0.5 with the whole weight stay below for any W_min(0.003) >= %.1f %% of the value used."
      % (max(b3), len(b3), 100.0 * max(b3) / 0.5))
    L("- Consistency: pairs of the other type that carry the observable or mix types in the stored pairings: %d (must be 0)."
      % sum(r["inconsistent_other_pairs"] for r in rat9))
    for p in PS:
        z = [r for r in rat9 if r["id"] == "Z:11602" and r["p"] == p][0]
        L("- **Z:11602 at p = %s**: W_right = %.4f, W_wrong = %.4f, W_min%s = %.4f, W_min/2 = %.4f; ratio %.4f "
          "(%s 0.5). %d events of Z type and %d of X type, %d X-type pair; lightest edge %.4f, so the component "
          "weighs at most %.4f: ratio at most %.4f (**%s 0.5**)."
          % (p, z["W_right"], z["W_wrong"], "" if p == "0.006" else " (upper bound)", z["W_min"], z["W_min"] / 2,
             z["ratio"], "below" if z["ratio"] < 0.5 else "above", z["events_basis_type"], z["events_other_type"],
             z["pairs_other_type"], z["min_edge_weight"], z["component_upper_bound"],
             z["ratio_component_upper_bound"], "below" if z["ratio_component_upper_bound"] < 0.5 else "above"))
        L("  - exact weight of the Z-type component: %s."
          % ("not derivable from the stored records (no stored syndrome has the same Z-type or the same X-type events alone)"
             if z["component_exact"] is None else "%.4f, ratio %.4f (%s)" % (z["component_exact"],
                                                                          z["ratio_component_exact"], z["status"])))
    t3 = [r for r in rat9 if r["n_faults"] == 3]
    L("- The eight three-fault sets (ratio whole / bound on the component): "
      + "; ".join("%s p=%s %.3f / %.3f [%s]" % (r["id"], r["p"], r["ratio"], r["ratio_component_upper_bound"],
                                                r["status"] if r["component_exact"] is None
                                                else "%s %.3f" % (r["status"], r["ratio_component_exact"]))
                  for r in sorted(t3, key=lambda r: (r["basis"], int(r["id"].split(":")[1]), r["p"]))) + ".")
    # d = 13
    L()
    wst = dict((b, srch4a["path_finder"][b]["w_min"]) for b in "XZ")
    L("**d = 13.** Stored exact minimum at p = 0.006: S4a `search/s4_accurate_d13_summary.json`, `path_finder.{X,Z}.w_min` "
      "= %.6f (X), %.6f (Z); 13 edges; family A used %d (X) and %d (Z) distinct paths of weight up to %.4f and %.4f "
      "(`kept_paths`, S4 `families.A.*.stats.largest_weight_used`)."
      % (wst["X"], wst["Z"], srch4a["path_finder"]["X"]["kept_paths"], srch4a["path_finder"]["Z"]["kept_paths"],
         srch4["families"]["A"]["X"]["stats"]["largest_weight_used"],
         srch4["families"]["A"]["Z"]["stats"]["largest_weight_used"]))
    L()
    items = {}
    for key, v in ck44["items"].items():
        _, i, p = key.split(":", 1)[0], key.split(":", 1)[1].rsplit(":", 1)[0], key.rsplit(":", 1)[1]
        items[(i, p)] = v
    wmin13 = {}
    L("| basis | p | family-A items in the local checkpoint | W_right + W_wrong (min .. max; distinct values) | items at the minimum | min over all items (raw) | min over the residuals | stored W_min |")
    L("|---|---|---|---|---|---|---|---|")
    for b in "XZ":
        for p in PS:
            fa, al, sp = [], [], []
            for (i, pp), v in items.items():
                if pp != p or not i.startswith(b + ":") or not v.get("decided"):
                    continue
                s = v["W_s_right"] + v["W_s_wrong"]
                if math.isfinite(s):
                    al.append(s)
                    if s4by[i]["family"] == "A":
                        fa.append(s)
                s2 = v["W_sp_right"] + v["W_sp_wrong"]
                if math.isfinite(s2):
                    sp.append(s2)
            wmin13[(b, p)] = min(fa)
            L("| %s | %s | %d | %.6f .. %.6f; %d | %d | %.6f | %.6f | %s |"
              % (b, p, len(fa), min(fa), max(fa), len(set(round(x, 6) for x in fa)),
                 sum(1 for x in fa if x - min(fa) < 1e-6), min(al), min(sp),
                 ("%.6f" % wst[b]) if p == "0.006" else "not stored"))
    L()
    L("- Source: P4 `r44_checkpoint.json` (%d items = (set, p) decided in the first run of session 4; it holds both "
      "values of p for all 584 certified sets). Near-minimum paths exist, so the sums of family-A sets take several "
      "values; the MINIMUM is taken. At p = 0.006 it reproduces the stored W_min (differences: X %.2e, Z %.2e). "
      "At p = 0.003 the minimum, **%.6f (X), %.6f (Z)**, is again an upper bound of W_min(0.003) (the lightest, at "
      "0.003, of the paths that family A used), exact if one of them is still minimal there."
      % (len(ck44["items"]), abs(wmin13[("X", "0.006")] - wst["X"]), abs(wmin13[("Z", "0.006")] - wst["Z"]),
         wmin13[("X", "0.003")], wmin13[("Z", "0.003")]))
    g13 = M.geometry(13)
    orc = jload(os.path.join(P["S4a"], "session4_summary.json"))["r44"]["oracles"]   # the first run stored all four
    wedge13 = dict(((b, p), orc["%s_p%s" % (b, p)]["discretisation"]["min_weight"]) for b in "XZ" for p in PS)
    rat13 = []
    missing = 0
    for h in cert4:
        for p in PS:
            v = items.get((h["id"], p))
            if v is None:
                missing += 1
                continue
            b = h["basis"]
            n_b, n_o, pairs_o, bad = split(v["events_s"], v["matching_s"][v["right_class_s"]], b, g13, 13)
            wm = wmin13[(b, p)]
            rat13.append({"d": 13, "id": h["id"], "basis": b, "p": p, "family": h["family"], "n_faults": h["n_faults"],
                          "W_right": v["W_s_right"], "W_wrong": v["W_s_wrong"], "W_min": wm,
                          "ratio": v["W_s_right"] / wm, "events_basis_type": n_b, "events_other_type": n_o,
                          "pairs_other_type": pairs_o, "min_edge_weight": wedge13[(b, p)],
                          "component_upper_bound": v["W_s_right"] - pairs_o * wedge13[(b, p)],
                          "ratio_component_upper_bound": (v["W_s_right"] - pairs_o * wedge13[(b, p)]) / wm,
                          "inconsistent_other_pairs": bad, "holds": v.get("holds")})
    L()
    L("Ratio W(s, right)/W_min(p) for the 584 certified sets at both p (%d (set, p); missing in the local checkpoint: %d):"
      % (len(rat13), missing))
    L()
    ratio_table(rat13, "basis (d = 13)")
    L()
    for fam in ("D", "A"):
        for p in PS:
            rr = [r["ratio"] for r in rat13 if r["family"] == fam and r["p"] == p]
            L("- family %s, p = %s: %s; below 0.5: %d of %d." % (fam, p, f5(five(rr)), sum(1 for x in rr if x < 0.5), len(rr)))
    obs13 = collections.defaultdict(list)
    for (i, pp), v in items.items():
        if not v.get("decided"):
            continue
        b = i.split(":")[0]
        eb, eo = kinds_of(v["events_s"], b, g13, 13)
        obs13[(b, pp)].append((eb, eo) + classw(v["right_class_s"], v["W_s_right"], v["W_s_wrong"]))
        eb, eo = kinds_of(v["events_sp"], b, g13, 13)
        obs13[(b, pp)].append((eb, eo) + classw(v["right_class_sp"], v["W_sp_right"], v["W_sp_wrong"]))
    B13, bad13 = {}, 0
    for key in obs13:
        B13[key], _o, _bad = propagate(obs13[key])
        bad13 += _bad
    annotate(rat13, lambda r: items[(r["id"], r["p"])], B13, g13, 13)
    comp_lines(rat13, "d = 13")
    status_lines(rat13, "d = 13", bad13)
    b13 = [r["ratio"] for r in rat13 if r["p"] == "0.003" and r["ratio"] < 0.5]
    L("- Sensitivity at p = 0.003: the largest ratio below 0.5 is %.4f; the %d sets stay below 0.5 for any "
      "W_min(0.003) >= %.1f %% of the value used." % (max(b13), len(b13), 100.0 * max(b13) / 0.5))
    ab = sorted(set((r["id"], r["family"]) for r in rat13 if r["ratio"] >= 0.5))
    L("- The sets with ratio >= 0.5 (whole weight): %s." % ", ".join("%s (family %s, pattern %s)"
                                                                    % (i, f, s4by[i].get("case")) for i, f in ab))
    L("- Consistency: inconsistent pairs of the other type: %d (must be 0). R4.4 `holds` False among these items: %d."
      % (sum(r["inconsistent_other_pairs"] for r in rat13), sum(1 for r in rat13 if r["holds"] is not True)))
    cols = ["d", "id", "basis", "p", "family", "n_faults", "W_right", "W_wrong", "W_min", "ratio", "events_basis_type",
            "events_other_type", "pairs_other_type", "min_edge_weight", "component_upper_bound",
            "ratio_component_upper_bound", "component_exact", "ratio_component_exact", "status"]
    with open(os.path.join(data_dir, "radius_ratios.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rat9 + rat13:
            w.writerow([("%.10g" % r[c]) if isinstance(r[c], float) else ("" if r[c] is None else r[c]) for c in cols])
    L()
    L("Every (set, p) is listed in `paper/data/radius_ratios.csv` (%d rows)." % (len(rat9) + len(rat13)))
    dig.append("e: d=9 W_min 0.006 X %.4f Z %.4f (stored, reproduced); 0.003 upper bound X %.4f Z %.4f; below 0.5: p=0.006 %d of %d, p=0.003 %d of %d"
               % (wmin9[("X", "0.006")], wmin9[("Z", "0.006")], wmin9[("X", "0.003")], wmin9[("Z", "0.003")],
                  sum(1 for r in rat9 if r["p"] == "0.006" and r["ratio"] < 0.5), sum(1 for r in rat9 if r["p"] == "0.006"),
                  sum(1 for r in rat9 if r["p"] == "0.003" and r["ratio"] < 0.5), sum(1 for r in rat9 if r["p"] == "0.003")))
    dig.append("e: d=13 W_min 0.006 X %.4f Z %.4f; 0.003 upper bound X %.4f Z %.4f; below 0.5: p=0.006 %d of %d, p=0.003 %d of %d"
               % (wmin13[("X", "0.006")], wmin13[("Z", "0.006")], wmin13[("X", "0.003")], wmin13[("Z", "0.003")],
                  sum(1 for r in rat13 if r["p"] == "0.006" and r["ratio"] < 0.5), sum(1 for r in rat13 if r["p"] == "0.006"),
                  sum(1 for r in rat13 if r["p"] == "0.003" and r["ratio"] < 0.5), sum(1 for r in rat13 if r["p"] == "0.003")))

    # ================================================================== (f)
    H("## f. Accurate sets per pattern; fraction of path subsets that fail")
    L("Certified sets per pattern (S4 `session4_summary.json`, `hits[*]` with `demonstrated_at_both_p`; `case` = the "
      "d = 9 set of session 2 that was placed, `placement` = its translation):")
    L()
    L("| family | pattern (d = 9 set) | basis | faults | certified sets | residual weight: number of sets | placements dt (min..max) |")
    L("|---|---|---|---|---|---|---|")
    pat = collections.defaultdict(list)
    for h in cert4:
        pat[(h["family"], h.get("case") if h["family"] == "D" else "-", h["basis"], h["n_faults"])].append(h)
    prow = []
    for k in sorted(pat, key=lambda k: (k[0] != "D", k[2], -len(pat[k]))):
        hs = pat[k]
        rw = collections.Counter(h["residual_weight"] for h in hs)
        dts = [h["placement"]["dt"] for h in hs if h.get("placement")]
        L("| %s | %s | %s | %d | %d | %s | %s |" % (k[0], k[1], k[2], k[3], len(hs),
                                                ", ".join("%d: %d" % kv for kv in sorted(rw.items())),
                                                ("%d..%d" % (min(dts), max(dts))) if dts else "-"))
        prow.append((k, len(hs), dict(rw)))
    nD = len([k for k in pat if k[0] == "D"])
    rwall = collections.Counter(h["residual_weight"] for h in cert4)
    L()
    L("- Family D: **%d patterns**, %d sets; family A: %d sets (path subsets). Residual weight over all 584: %s "
      "(one event: %d = %.1f %%). Per family: D %s; A %s."
      % (nD, sum(1 for h in cert4 if h["family"] == "D"), sum(1 for h in cert4 if h["family"] == "A"),
         ", ".join("%d: %d" % kv for kv in sorted(rwall.items())), rwall.get(1, 0), 100.0 * rwall.get(1, 0) / len(cert4),
         ", ".join("%d: %d" % kv for kv in sorted(collections.Counter(h["residual_weight"] for h in cert4 if h["family"] == "D").items())),
         ", ".join("%d: %d" % kv for kv in sorted(collections.Counter(h["residual_weight"] for h in cert4 if h["family"] == "A").items()))))
    top = sorted(((len(v), k) for k, v in pat.items() if k[0] == "D"), reverse=True)
    L("- The two largest patterns: %s (%d sets) and %s (%d sets): %d of the %d family-D sets."
      % (top[0][1][1], top[0][0], top[1][1][1], top[1][0], top[0][0] + top[1][0], sum(x[0] for x in top)))
    dstats = srch4["families"]["D"]
    L("- Family D reached %d + %d of the 283 + 207 patterns (S4 `search/s4_accurate_d13_summary.json`, "
      "`families.D.*.stats.cases_reached`), %d + %d placements evaluated; failing placements 150 + 181."
      % (dstats["X"]["stats"]["cases_reached"], dstats["Z"]["stats"]["cases_reached"], dstats["X"]["evaluated"],
         dstats["Z"]["evaluated"]))
    L()
    L("Family A at d = 13, subsets of the (near-)minimum-weight logical paths (S4 `search/s4_accurate_d13_summary.json`, "
      "`bases.{X,Z}.per_family.A.by_size` and `.hits_by_size`; a hit = failing set of the double-precision copy at "
      "some p). Certification status from S4 `session4_summary.json`, `hits[*]` of family A:")
    L()
    L("| size | evaluated X | hits X | evaluated Z | hits Z | evaluated | hits | fraction | certified | not certified (a step fails) | undecided |")
    L("|---|---|---|---|---|---|---|---|---|---|---|")
    stA = collections.Counter()
    for h in s4["hits"]:
        if h["family"] != "A":
            continue
        if h.get("demonstrated_at_both_p"):
            stA[(h["n_faults"], "cert")] += 1
        elif any(h["per_p"][p]["verdict"] == "not demonstrated" for p in h["per_p"]):
            stA[(h["n_faults"], "not")] += 1
        else:
            stA[(h["n_faults"], "und")] += 1
    te = th = 0
    for size in ("3", "4", "5", "6"):
        ex = srch4["bases"]["X"]["per_family"]["A"]["by_size"][size]
        ez = srch4["bases"]["Z"]["per_family"]["A"]["by_size"][size]
        hx = srch4["bases"]["X"]["per_family"]["A"]["hits_by_size"][size]
        hz = srch4["bases"]["Z"]["per_family"]["A"]["hits_by_size"][size]
        te += ex + ez
        th += hx + hz
        L("| %s | %d | %d | %d | %d | %d | %d | %.2f %% | %d | %d | %d |"
          % (size, ex, hx, ez, hz, ex + ez, hx + hz, 100.0 * (hx + hz) / (ex + ez), stA[(int(size), "cert")],
             stA[(int(size), "not")], stA[(int(size), "und")]))
    L("| all | | | | | %d | %d | %.2f %% | %d | %d | %d |"
      % (te, th, 100.0 * th / te, sum(v for k, v in stA.items() if k[1] == "cert"),
         sum(v for k, v in stA.items() if k[1] == "not"), sum(v for k, v in stA.items() if k[1] == "und")))
    L()
    L("- No subset of size 3 or 4 fails; %.1f %% of the 5-subsets and %.1f %% of the 6-subsets evaluated fail in double "
      "precision. \"Undecided\" = a certificate was not reached within the time limits (not refuted)."
      % (100.0 * (srch4["bases"]["X"]["per_family"]["A"]["hits_by_size"]["5"] + srch4["bases"]["Z"]["per_family"]["A"]["hits_by_size"]["5"])
         / (srch4["bases"]["X"]["per_family"]["A"]["by_size"]["5"] + srch4["bases"]["Z"]["per_family"]["A"]["by_size"]["5"]),
         100.0 * (srch4["bases"]["X"]["per_family"]["A"]["hits_by_size"]["6"] + srch4["bases"]["Z"]["per_family"]["A"]["hits_by_size"]["6"])
         / (srch4["bases"]["X"]["per_family"]["A"]["by_size"]["6"] + srch4["bases"]["Z"]["per_family"]["A"]["by_size"]["6"])))
    L()
    L("Family A at d = 9, subsets of the single minimum-weight path of each basis (9 edges) (S2 "
      "`search_fast_d9/fast_d9_T9_multi_summary.json`, `bases.{X,Z}.per_family.A.by_size`; hits and certification "
      "from S3 `section1_results.json`, `hits[*]` with `family` = \"A\"):")
    L()
    L("| size | evaluated X | hits X | evaluated Z | hits Z | evaluated | hits | fraction | certified at both p | at one p only |")
    L("|---|---|---|---|---|---|---|---|---|---|")
    fa9 = [h for h in h1 if h["family"] == "A"]
    for size in ("2", "3", "4"):
        ex = sum2["bases"]["X"]["per_family"]["A"]["by_size"][size]
        ez = sum2["bases"]["Z"]["per_family"]["A"]["by_size"][size]
        hx = sum(1 for h in fa9 if h["basis"] == "X" and h["n_faults"] == int(size))
        hz = sum(1 for h in fa9 if h["basis"] == "Z" and h["n_faults"] == int(size))
        cb = sum(1 for h in fa9 if h["n_faults"] == int(size) and h["demonstrated_at_both_p"])
        co = sum(1 for h in fa9 if h["n_faults"] == int(size) and h["demonstrated_at_some_p"] and not h["demonstrated_at_both_p"])
        L("| %s | %d | %d | %d | %d | %d | %d | %.1f %% | %d | %d |" % (size, ex, hx, ez, hz, ex + ez, hx + hz,
                                                                    100.0 * (hx + hz) / (ex + ez), cb, co))
    n4 = sum(1 for h in fa9 if h["n_faults"] == 4)
    inpath = sum(1 for h in fa9 if set(h["members"]) <= set(paths9[h["basis"]]["exact_path_mechanisms"]))
    L()
    L("- **%d of the 252 four-subsets of the two minimum-weight paths (%.1f %%) are failing sets** (`per_family.A.hits` = "
      "%d + %d); all %d are certified at one p at least. Members inside the stored path "
      "(`fast_d9_T9_multi_{X,Z}_paths.json`, `exact_path_mechanisms`): %d of %d."
      % (n4, 100.0 * n4 / 252, sum2["bases"]["X"]["per_family"]["A"]["hits"], sum2["bases"]["Z"]["per_family"]["A"]["hits"],
         len(fa9), inpath, len(fa9)))
    oth = [h for h in h1 if h["family"] != "A" and set(h["members"]) <= set(paths9[h["basis"]]["exact_path_mechanisms"])]
    L("- Sets of the other families whose members all lie on the stored path: %d." % len(oth))
    dig.append("f: Accurate: %d family-D patterns (331 sets), 253 family-A; residual one event %d of 584; d=13 family A hits/evaluated: size5 %d/%d, size6 %d/%d, all %d/%d; d=9: %d of 252 four-subsets"
               % (nD, rwall.get(1, 0),
                  srch4["bases"]["X"]["per_family"]["A"]["hits_by_size"]["5"] + srch4["bases"]["Z"]["per_family"]["A"]["hits_by_size"]["5"],
                  srch4["bases"]["X"]["per_family"]["A"]["by_size"]["5"] + srch4["bases"]["Z"]["per_family"]["A"]["by_size"]["5"],
                  srch4["bases"]["X"]["per_family"]["A"]["hits_by_size"]["6"] + srch4["bases"]["Z"]["per_family"]["A"]["hits_by_size"]["6"],
                  srch4["bases"]["X"]["per_family"]["A"]["by_size"]["6"] + srch4["bases"]["Z"]["per_family"]["A"]["by_size"]["6"],
                  th, te, n4))

    # ================================================================== (g)
    H("## g. Failures of PyMatching alone that are recorded individually")
    L("The flagged lists hold only candidates that are hits, both-fail, inside the margin (and, at d = 13, the 1 % "
      "sample); a failure of PyMatching alone on a candidate outside those classes is counted in the summaries but "
      "not listed. One line per (set, p) at which PyMatching alone fails:")
    L()
    pm_rows = []
    f2 = os.path.join(P["S2"], "search_fast_d9", "fast_d9_T9_multi_flagged.csv")
    with open(f2, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for p in PS:
                if r["pm_alone_ok_p" + p] == "0":
                    mem = [int(x) for x in r["members"].split()]
                    pm_rows.append({"d": 9, "basis": r["basis"], "record": int(r["record"]), "family": r["family"],
                                    "size": len(mem), "members": r["members"], "p": p,
                                    "pipeline_ok": r["pipeline_f64_ok_p" + p] == "1",
                                    "subset_of_family_A_path": set(mem) <= set(paths9[r["basis"]]["exact_path_mechanisms"]),
                                    "on_path": len(set(mem) & set(paths9[r["basis"]]["exact_path_mechanisms"]))})
    paths13 = dict((b, jload(os.path.join(P["S4a"], "search", "s4_accurate_d13_%s_paths.json" % b))["kept"]) for b in "XZ")
    f4 = os.path.join(P["S4"], "search", "s4_accurate_d13_flagged.csv")
    with open(f4, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for p in PS:
                if r["pm_alone_ok_p" + p] == "0":
                    mem = [int(x) for x in r["members"].split()]
                    pm_rows.append({"d": 13, "basis": r["basis"], "record": int(r["record"]), "family": r["family"],
                                    "size": len(mem), "members": r["members"], "p": p,
                                    "pipeline_ok": r["pipeline_ok_p" + p] == "1",
                                    "subset_of_family_A_path": any(set(mem) <= set(k["mechanisms"]) for k in paths13[r["basis"]]),
                                    "on_path": max(len(set(mem) & set(k["mechanisms"])) for k in paths13[r["basis"]])})
    tot9 = sum(sum2["bases"][b]["per_p"][p]["pymatching_alone_failures"] for b in "XZ" for p in ("0.003", "0.006"))
    tot13 = sum(srch4["bases"][b]["per_p"][p]["pymatching_alone_failures"] for b in "XZ" for p in ("0.003", "0.006"))
    n9 = sum(1 for r in pm_rows if r["d"] == 9)
    n13 = sum(1 for r in pm_rows if r["d"] == 13)
    L("- d = 9 (S2 `search_fast_d9/fast_d9_T9_multi_flagged.csv`): **%d of the %d** (set, p) failures counted in "
      "`bases.*.per_p.*.pymatching_alone_failures` are listed; pipeline right in %d of them."
      % (n9, tot9, sum(1 for r in pm_rows if r["d"] == 9 and r["pipeline_ok"])))
    L("- d = 13 (S4 `search/s4_accurate_d13_flagged.csv`): **%d of the %d** listed; pipeline right in %d of them."
      % (n13, tot13, sum(1 for r in pm_rows if r["d"] == 13 and r["pipeline_ok"])))
    L()
    for dname, sm, kb in (("d = 9", sum2, "both_fail_f64"), ("d = 13", srch4, "both_fail")):
        cells, tf, tb = [], 0, 0
        for b in "XZ":
            for p in ("0.003", "0.006"):
                pp = sm["bases"][b]["per_p"][p]
                cells.append("%s p = %s: %d (both fail %d)" % (b, p, pp["pymatching_alone_failures"], pp[kb]))
                tf += pp["pymatching_alone_failures"]
                tb += pp[kb]
        L("- %s, all candidates (`bases.{X,Z}.per_p`): %s; in all %d (set, p), both fail in %d, pipeline right in **%d**."
          % (dname, "; ".join(cells), tf, tb, tf - tb))
    L()
    L("| d | basis | record | family | size | members | p | pipeline | members on a stored family-A path |")
    L("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(pm_rows, key=lambda r: (r["d"], r["basis"], r["record"], r["p"])):
        onp = ("all (a subset of the path)" if r["subset_of_family_A_path"]
               else "%s%d of %d" % ("" if r["d"] == 9 else "at most ", r["on_path"], r["size"]))
        L("| %d | %s | %d | %s | %d | %s | %s | %s | %s |" % (r["d"], r["basis"], r["record"], r["family"], r["size"],
                                                        r["members"], r["p"],
                                                        "right" if r["pipeline_ok"] else "wrong (both fail)", onp))
    L()
    c9 = collections.Counter((r["size"], r["family"]) for r in pm_rows if r["d"] == 9)
    c13 = collections.Counter((r["size"], r["family"]) for r in pm_rows if r["d"] == 13)
    L("- d = 9 by (size, family): %s; subsets of the family-A path: %d of %d lines (%d distinct sets of %d)."
      % (", ".join("%d faults/%s: %d" % (k[0], k[1], v) for k, v in sorted(c9.items())),
         sum(1 for r in pm_rows if r["d"] == 9 and r["subset_of_family_A_path"]), n9,
         len(set((r["basis"], r["record"]) for r in pm_rows if r["d"] == 9 and r["subset_of_family_A_path"])),
         len(set((r["basis"], r["record"]) for r in pm_rows if r["d"] == 9))))
    L("- d = 13 by (size, family): %s; subsets of one of the stored paths (S4a `search/s4_accurate_d13_{X,Z}_paths.json`, "
      "`kept[*].mechanisms`; the last column gives the largest overlap with one path): %d of %d lines."
      % (", ".join("%d faults/%s: %d" % (k[0], k[1], v) for k, v in sorted(c13.items())),
         sum(1 for r in pm_rows if r["d"] == 13 and r["subset_of_family_A_path"]), n13))
    L("- Smallest size listed: d = 9: %d faults; d = 13: %d faults."
      % (min(r["size"] for r in pm_rows if r["d"] == 9), min(r["size"] for r in pm_rows if r["d"] == 13)))
    with open(os.path.join(data_dir, "pm_alone_failures.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        cols = ["d", "basis", "record", "family", "size", "members", "p", "pipeline_ok", "subset_of_family_A_path"]
        w.writerow(cols)
        for r in sorted(pm_rows, key=lambda r: (r["d"], r["basis"], r["record"], r["p"])):
            w.writerow([r[c] for c in cols])
    L("- The same lines: `paper/data/pm_alone_failures.csv`. In S3 the PyMatching side of section 4 also certifies "
      "that all 252 five-subsets of the two d = 9 paths are failures of PyMatching alone at both p "
      "(`n_pymatching_sets_certified_at_both_p` = %d)." % sec4["n_pymatching_sets_certified_at_both_p"])
    dig.append("g: PM-alone failures listed: d=9 %d of %d (pipeline right in %d; path subsets %d); d=13 %d of %d (pipeline right in %d)"
               % (n9, tot9, sum(1 for r in pm_rows if r["d"] == 9 and r["pipeline_ok"]),
                  sum(1 for r in pm_rows if r["d"] == 9 and r["subset_of_family_A_path"]), n13, tot13,
                  sum(1 for r in pm_rows if r["d"] == 13 and r["pipeline_ok"])))

    # ================================================================== (h)
    H("## h. Data files for the floor and for the sampled rates")
    with open(os.path.join(data_dir, "floor.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["k", "p", "F_X", "F_Z", "n_X", "n_Z", "F_PM_X", "F_PM_Z", "n_PM_X", "n_PM_Z"])
        for r in rows:
            x, z = r["per_basis"]["X"], r["per_basis"]["Z"]
            w.writerow([r["k"], "%.12g" % r["p"], "%.10e" % math.exp(x["log_F_pipe"]), "%.10e" % math.exp(z["log_F_pipe"]),
                        x["n_pipe"], z["n_pipe"], "%.10e" % math.exp(x["log_F_PM"]), "%.10e" % math.exp(z["log_F_PM"]),
                        x["n_pm"], z["n_pm"]])
    L("- `paper/data/floor.csv`: 61 rows, k = 0..60, p = 10^(-5 + 3k/60). F_X, F_Z = exp of S3 `section4_results.json`, "
      "`grid_values.rows[*].per_basis.{X,Z}.log_F_pipe` (natural logarithm, `rate_sums.py:7-9`); n_X, n_Z = `n_pipe`, "
      "the sets counted at that value (certified with the matcher of that p; universe 296 + 219). The last four "
      "columns are the PyMatching side of the same rows (`log_F_PM`, `n_pm`: the 5-subsets of the family-A paths).")
    r20 = rows[20]
    L("- Examples: p = 1e-5: F_X = %.3e, F_Z = %.3e (n = %d, %d); p = 1e-4: F_X = %.3e, F_Z = %.3e; p = 1e-3: "
      "F_X = %.3e, F_Z = %.3e; p = 1e-2: F_X = %.3e, F_Z = %.3e (n = %d, %d). Largest F_X + F_Z on the grid: %.3e at p = %.4g."
      % (math.exp(rows[0]["per_basis"]["X"]["log_F_pipe"]), math.exp(rows[0]["per_basis"]["Z"]["log_F_pipe"]),
         rows[0]["per_basis"]["X"]["n_pipe"], rows[0]["per_basis"]["Z"]["n_pipe"],
         math.exp(r20["per_basis"]["X"]["log_F_pipe"]), math.exp(r20["per_basis"]["Z"]["log_F_pipe"]),
         math.exp(rows[40]["per_basis"]["X"]["log_F_pipe"]), math.exp(rows[40]["per_basis"]["Z"]["log_F_pipe"]),
         math.exp(rows[60]["per_basis"]["X"]["log_F_pipe"]), math.exp(rows[60]["per_basis"]["Z"]["log_F_pipe"]),
         rows[60]["per_basis"]["X"]["n_pipe"], rows[60]["per_basis"]["Z"]["n_pipe"],
         max(math.exp(r["per_basis"]["X"]["log_F_pipe"]) + math.exp(r["per_basis"]["Z"]["log_F_pipe"]) for r in rows),
         max(rows, key=lambda r: math.exp(r["per_basis"]["X"]["log_F_pipe"]) + math.exp(r["per_basis"]["Z"]["log_F_pipe"]))["p"]))
    ler = sec4["ler_information"]["per_basis"]
    with open(os.path.join(data_dir, "pm_sampled.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["basis", "p", "shots", "errors", "rate", "wilson95_lo", "wilson95_hi", "seed", "free_exponent",
                    "free_intercept_A", "A_fixed_exponent_5", "fixed_exponent_relative_residual"])
        for b in "XZ":
            fit = ler[b]["fit"]
            for i, r in enumerate(ler[b]["rows"]):
                pt = [q for q in fit["points"] if q["p"] == r["p"]][0]
                w.writerow([b, r["p"], r["shots"], r["errors"], "%.10g" % r["rate"], "%.10g" % pt["wilson95"][0],
                            "%.10g" % pt["wilson95"][1], r["seed"], "%.12g" % fit["free_exponent"],
                            "%.12g" % fit["free_intercept_A"], "%.12g" % fit["A_fixed_exponent"],
                            "%.6g" % fit["fixed_exponent_relative_residuals"][i]])
    L("- `paper/data/pm_sampled.csv`: PyMatching alone, d = 9, sampled (S3 `section4_results.json`, "
      "`ler_information.per_basis.{X,Z}.rows` and `.fit`): "
      + "; ".join("%s: %s" % (b, ", ".join("p = %g: %d/%d" % (r["p"], r["errors"], r["shots"]) for r in ler[b]["rows"]))
                  for b in "XZ") + ".")
    L("- Free power-law fit rate = A p^k of the three points: X k = **%.4f**, A = %.4e; Z k = **%.4f**, A = %.4e. "
      "Fixed exponent 5: A = %.4e (X), %.4e (Z), relative residuals %s (X), %s (Z)."
      % (ler["X"]["fit"]["free_exponent"], ler["X"]["fit"]["free_intercept_A"], ler["Z"]["fit"]["free_exponent"],
         ler["Z"]["fit"]["free_intercept_A"], ler["X"]["fit"]["A_fixed_exponent"], ler["Z"]["fit"]["A_fixed_exponent"],
         ", ".join("%+.1f %%" % (100 * x) for x in ler["X"]["fit"]["fixed_exponent_relative_residuals"]),
         ", ".join("%+.1f %%" % (100 * x) for x in ler["Z"]["fit"]["fixed_exponent_relative_residuals"])))
    fx = ler["X"]["fit"]
    L("- Free fit of basis X extrapolated: %.3e at p = 1e-5 and %.3e at p = 1e-4, against the floor F_X = %.3e and %.3e."
      % (fx["free_intercept_A"] * 1e-5 ** fx["free_exponent"], fx["free_intercept_A"] * 1e-4 ** fx["free_exponent"],
         math.exp(rows[0]["per_basis"]["X"]["log_F_pipe"]), math.exp(r20["per_basis"]["X"]["log_F_pipe"])))
    dig.append("h: floor.csv 61 rows; F_X(1e-4) %.3e F_Z(1e-4) %.3e; free exponents X %.3f Z %.3f"
               % (math.exp(r20["per_basis"]["X"]["log_F_pipe"]), math.exp(r20["per_basis"]["Z"]["log_F_pipe"]),
                  ler["X"]["fit"]["free_exponent"], ler["Z"]["fit"]["free_exponent"]))

    # ================================================================== (i)
    H("## i. Session 1: logical errors on the test shots")
    L("S1 `compare_fast_d9/compare_table.txt` and `compare_accurate_d13/compare_table.txt`: rows "
      "`PyMatching alone (test shots)` (`logical errors=`) and `my post-processing + matcher on NVIDIA's decisions` "
      "(`pipeline logical errors=`), per variant of the vendor's module.")
    L()
    L("| model | p | basis | test shots | PyMatching alone | pipeline `asshipped` (16 bits, compiled) | `asshipped_nocompile` | `fp32` | `fp64` |")
    L("|---|---|---|---|---|---|---|---|---|")
    summ = collections.defaultdict(lambda: collections.defaultdict(int))
    for m in ("compare_fast_d9", "compare_accurate_d13"):
        tab = collections.defaultdict(dict)
        with open(os.path.join(P["S1"], m, "compare_table.txt"), encoding="utf-8") as f:
            for line in f:
                c = re.split(r"\s{2,}", line.strip())
                if len(c) < 6:
                    continue
                case, basis, tier, check = c[0], c[1], c[2], c[3]
                mm = re.match(r"^(\w+?)_d(\d+)_T\d+_p([0-9.]+)$", case)
                if not mm:
                    continue
                key = (mm.group(1), "%g" % float(mm.group(3)), basis)
                det = c[6] if len(c) > 6 else ""
                if check.startswith("PyMatching alone (test shots)"):
                    tab[key]["shots"] = int(c[4])
                    tab[key]["pm"] = int(re.search(r"logical errors=(\d+)", det).group(1))
                elif check.startswith("my post-processing + matcher on NVIDIA's decisions"):
                    g = re.search(r"pipeline logical errors=(\d+) of (\d+) test shots", det)
                    if g:
                        tab[key][tier] = int(g.group(1))
        for key in sorted(tab, key=lambda k: (k[0], -float(k[1]), k[2])):
            t = tab[key]
            L("| %s | %s | %s | %d | %d | %s | %s | %s | %s |" % (key[0], key[1], key[2], t.get("shots", 0), t.get("pm", -1),
                                                            t.get("asshipped", "-"), t.get("asshipped_nocompile", "-"),
                                                            t.get("fp32", "-"), t.get("fp64", "-")))
            for kk in ("shots", "pm", "asshipped", "asshipped_nocompile", "fp64"):
                if kk in t:
                    summ[(key[0], key[1])][kk] += t[kk]
    L()
    for key in sorted(summ, key=lambda k: (k[0], -float(k[1]))):
        t = summ[key]
        L("- %s, p = %s, both bases (%d shots): PyMatching alone **%d**; pipeline %d (`asshipped`), %d "
          "(`asshipped_nocompile`), %d (`fp64`)." % (key[0], key[1], t["shots"], t["pm"], t.get("asshipped", -1),
                                                   t.get("asshipped_nocompile", -1), t.get("fp64", -1)))
        dig.append("i: %s p=%s: PM %d vs pipeline %d (asshipped) / %d (fp64) of %d shots"
                   % (key[0], key[1], t["pm"], t.get("asshipped", -1), t.get("fp64", -1), t["shots"]))

    with open(os.path.join(data_dir, "numbers_for_text.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(dig))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
