#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_explore_tables.py -- the tables of the EXPLORATORY analyses made after unblinding (not registered).

Reads runs/explore/explore_after_unblinding.json (written by eval_programs_extra/explore_after_unblinding.py) and
writes, next to the tables of the registered measurements but never mixed with them:
    paper/retraining/tables/tab_rt_explore_w.tex      the fallback rule on the fine-tuned models
    paper/retraining/tables/tab_rt_explore_l2sp.tex   A3-L2SP at p = 0.001 and 0.0015 (only when it is measured)
It prints the numbers of each table, for the sentences of the paper.

    python -B paper/retraining/make_explore_tables.py [--in runs/explore/explore_after_unblinding.json]
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
POINTS = ("0.001", "0.0015", "0.003", "0.006")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def num(n):
    s = "{:,}".format(int(n)).replace(",", r"\,")
    return "$%s$" % s if "\\" in s else s


def ratio(d):
    lo, up = d["ratio_ci95"]
    return "%.3f (%.3f--%.3f)" % (d["ratio_first_over_second"], lo, up)


def write(name, src, sha, lines):
    head = ("%% tables/%s.tex -- written by paper/retraining/make_explore_tables.py; do not edit by hand.\n"
            "%% EXPLORATORY (after unblinding, not registered).  Source %s, SHA-256 %s; written %s\n"
            % (name, src, sha, time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())))
    with open(os.path.join(HERE, "tables", name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print("written tables/%s.tex" % name)


def table_w(R, src, sha):
    W = R["W_fallback_rule_on_models"]
    if not all(W[p].get("measured") and {"A2", "A3"} <= set(W[p]["arms"]) for p in POINTS):
        print("W: A0, A2 and A3 are not measured at the four points; no table")
        return
    rows = []
    for p in POINTS:
        w, E = W[p], W[p]["errors"]
        rows.append(" & ".join(["$%s$" % p, num(E["PM"]), num(E["A0"]), num(E["A0+W"]), num(E["A2"]), num(E["A2+W"]),
                                num(E["A3"]), num(E["A3+W"]), ratio(w["A2+W_vs_A0+W"]), ratio(w["A3+W_vs_A0+W"])])
                    + r" \\")
        print("W p=%s: PM %d, A0 %d, A0+W %d, A2 %d, A2+W %d, A3 %d, A3+W %d; A2+W/A0+W %s (below in %d seeds); "
              "A3+W/A0+W %s (below in %d seeds); A2+W/PM %s; A3+W/PM %s"
              % (p, E["PM"], E["A0"], E["A0+W"], E["A2"], E["A2+W"], E["A3"], E["A3+W"], ratio(w["A2+W_vs_A0+W"]),
                 w["seeds_plusW_below_A0W"]["A2"], ratio(w["A3+W_vs_A0+W"]), w["seeds_plusW_below_A0W"]["A3"],
                 ratio(w["A2+W_vs_PM"]), ratio(w["A3+W_vs_PM"])))
        for a in ("A1", "A4", "A5"):
            if a in w["arms"]:
                print("   %s %d, %s+W %d; %s+W/A0+W %s" % (a, E[a], a, E[a + "+W"], a, ratio(w[a + "+W_vs_A0+W"])))
    cap = (r"\textbf{Exploratory, after unblinding (not registered): the fallback rule applied to fine-tuned "
           r"models.} Logical errors at $d=9$ on the registered shot lists of Table~\ref{tab:rt_e2}, pooled over the "
           r"six seeds. ``+W'': PyMatching alone whenever the model's residual has at most one detection event, read "
           r"from the bit that the frozen E2 program stores for every model and shot; A0+W is the registered rule on "
           r"the released model. Ratios are of logical error rates on the same shots, with the two-sided $95\%$ exact "
           r"conditional interval. No test, no $\alpha$; nothing in the hypotheses or outcome sentences depends on "
           r"this table.")
    lines = [r"\begin{table*}[tbp]", r"\caption{%s}" % cap, r"\label{tab:rt_explore_w}", r"\footnotesize",
             r"\begin{ruledtabular}", r"\begin{tabular}{lrrrrrrrll}",
             r"$p$ & PyMatching alone & A0 & A0+W & A2 & A2+W & A3 & A3+W & A2+W / A0+W & A3+W / A0+W \\", r"\hline"]
    lines += rows + [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    write("tab_rt_explore_w", src, sha, lines)


def table_l(R, src, sha):
    L = R["L_l2sp_low_p"]
    pts = [p for p in ("0.001", "0.0015") if L[p]["seeds"]]
    if not pts:
        print("L: A3-L2SP is not measured at p = 0.001 or 0.0015 yet; no table")
        return
    rows = []
    for p in pts:
        l, E = L[p], L[p]["errors"]
        sd = sorted(int(s) for s in l["seeds"])      # consecutive seeds as a range: the table fits the page width
        seeds = "%d--%d" % (sd[0], sd[-1]) if len(sd) > 2 and sd == list(range(sd[0], sd[-1] + 1)) \
            else ", ".join(str(s) for s in sd)
        rows.append(" & ".join(["$%s$" % p, seeds, num(l["shots"]), num(E["PM"]),
                                num(E["A0"]), num(E["A3"]), num(E["A3-L2SP"]), ratio(l["A3-L2SP_vs_A3"]),
                                ratio(l["A3-L2SP_vs_A0"]), ratio(l["A3_vs_A0"])]) + r" \\")
        print("L p=%s seeds %s shots %d: PM %d, A0 %d, A0+W %d, A3 %d, A3-L2SP %d, A3-L2SP+W %d; L2SP/A3 %s; "
              "L2SP/A0 %s; A3/A0 %s; L2SP/PM %s; L2SP+W/A0+W %s"
              % (p, l["seeds"], l["shots"], E["PM"], E["A0"], E["A0+W"], E["A3"], E["A3-L2SP"], E["A3-L2SP+W"],
                 ratio(l["A3-L2SP_vs_A3"]), ratio(l["A3-L2SP_vs_A0"]), ratio(l["A3_vs_A0"]),
                 ratio(l["A3-L2SP_vs_PM"]), ratio(l["A3-L2SP+W_vs_A0+W"])))
        for s in l["seeds"]:
            ps = l["per_seed"][str(s)]
            print("   seed %d: A0 %d, A3 %d, A3-L2SP %d" % (s, ps["A0"], ps["A3"], ps["A3-L2SP"]))
    cap = (r"\textbf{Exploratory, after unblinding (not registered): A3-L2SP at the two lowest $p$.} Logical errors "
           r"at $d=9$ on the registered shot lists of the seeds named, pooled over them; the registration measures "
           r"the variants at $p=0.003$ and $0.006$ only. Ratios are of logical error rates on the same shots, with "
           r"the two-sided $95\%$ exact conditional interval; the last column gives A3 against A0 on the same seeds. "
           r"No test, no $\alpha$; nothing in the hypotheses or outcome sentences depends on this table.")
    lines = [r"\begin{table*}[tbp]", r"\caption{%s}" % cap, r"\label{tab:rt_explore_l2sp}", r"\footnotesize",
             r"\begin{ruledtabular}", r"\begin{tabular}{llrrrrrlll}",
             r"$p$ & Seeds & Shots & PyMatching alone & A0 & A3 & A3-L2SP & A3-L2SP / A3 & A3-L2SP / A0 & A3 / A0 \\",
             r"\hline"]
    lines += rows + [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    write("tab_rt_explore_l2sp", src, sha, lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default=os.path.join(ROOT, "runs", "explore", "explore_after_unblinding.json"))
    a = ap.parse_args(argv)
    R = json.load(open(a.src, encoding="utf-8"))
    if "EXPLORATORY" not in R.get("status", "") or not R.get("ledger_checked"):
        sys.exit("REFUSED: not an output of explore_after_unblinding.py run with --eval-ledger")
    src = os.path.relpath(a.src, ROOT).replace(os.sep, "/")
    sha = sha256(a.src)
    table_w(R, src, sha)
    table_l(R, src, sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
