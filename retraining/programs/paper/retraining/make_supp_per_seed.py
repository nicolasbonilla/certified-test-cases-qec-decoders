#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
make_supp_per_seed.py -- writes supp_e2_per_seed.tex, a section of the Supplemental Material with every per-seed value
of E2 (registration Section 5.6: every measured point, all per-seed values).  It only formats
data/e2_per_seed.csv, which make_retraining_tables.py writes; it computes nothing.  The Holm column of the CSV is not
registered and is not printed.

    python -B make_supp_per_seed.py          (in paper/retraining/, after make_retraining_tables.py)
"""
import csv
import hashlib
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "e2_per_seed.csv")
DST = os.path.join(HERE, "supp_e2_per_seed.tex")
ROWS_PER_TABLE = 48
ARM_NAME = {"A3L2SP": "A3-L2SP", "A3PCT": "A3-PCT", "WISE": "WiSE-FT"}
ARM_ORDER = ["A1", "A2", "A3", "A4", "A5", "A3L2SP", "A3PCT", "WISE"]


def sci(x, digits=3):
    """1.23e-05 -> $1.23\times10^{-5}$; numbers of ordinary size stay plain."""
    x = float(x)
    if x == 0:
        return "0"
    s = "%.*e" % (digits - 1, x)
    m, e = s.split("e")
    e = int(e)
    if -3 <= e <= 0:
        return ("%.*f" % (digits - 1 - e, x))
    return r"$%s\times10^{%d}$" % (m, e)


def pval(x):
    x = float(x)
    if x >= 0.001:
        return "%.3f" % x
    return sci(x, 2)


def thousands(n):
    s = "%d" % int(n)
    if len(s) <= 4:
        return s
    parts = []
    while s:
        parts.append(s[-3:])
        s = s[:-3]
    return "$" + r"\,".join(reversed(parts)) + "$"


def parse(row):
    lab, lst = row["label"], row["list"]
    arm, rest = lab.split("_", 1)
    m = re.match(r"^s(\d+)_d(\d+)_p([0-9.]+)$", lst)
    if not m:
        raise SystemExit("STOPPED: unexpected list name %r" % lst)
    seed = rest.replace("_rep", " (second venue)")
    return {"arm": arm, "seed": seed, "d": int(m.group(2)), "p": m.group(3), "row": row}


def main():
    with io.open(SRC, encoding="utf-8", newline="") as f:
        rows = [parse(r) for r in csv.DictReader(f)]
    order = {a: i for i, a in enumerate(ARM_ORDER)}
    rows.sort(key=lambda r: (r["d"], float(r["p"]), order.get(r["arm"], 99), r["arm"], r["seed"]))
    sha = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
    out = ["% supp_e2_per_seed.tex -- written by make_supp_per_seed.py from data/e2_per_seed.csv",
           "%% (SHA-256 %s, %d rows); do not edit by hand.  For the Supplemental Material." % (sha, len(rows)),
           r"\section{Fine-tuning study: logical error rates of every model and shot list}",
           r"\label{app:rt_per_seed}",
           r"Tables~\ref{tab:rt_per_seed_1}--\ref{tab:rt_per_seed_%d} give, for every fine-tuned model and every "
           r"registered shot list measured, the sampled logical error rate of the model and of the released model A0 "
           r"on the same shots, the shots on which only one of the two is wrong, the exact McNemar test (two-sided; "
           r"mid-$p$ as secondary) and Newcombe's paired $95\%%$ interval of the difference of the two rates. The "
           r"values are descriptive; the registered tests are in the main text."
           % ((len(rows) + ROWS_PER_TABLE - 1) // ROWS_PER_TABLE)]
    for k in range(0, len(rows), ROWS_PER_TABLE):
        chunk = rows[k:k + ROWS_PER_TABLE]
        t = k // ROWS_PER_TABLE + 1
        out += [r"\begin{table*}[p]",
                r"\caption{\textbf{Fine-tuning study, E2 per model and shot list%s.} LER: sampled logical error rate. "
                r"Model only: shots on which A0 is right and the model wrong (E4); A0 only: the reverse. "
                r"Interval: Newcombe's paired $95\%%$ interval of LER(model) $-$ LER(A0).}"
                % ("" if t == 1 else " (continued)"),
                r"\label{tab:rt_per_seed_%d}" % t,
                r"\scriptsize",
                r"\begin{ruledtabular}",
                r"\begin{tabular}{llrlrllrrlll}",
                r"Model & Seed & $d$ & $p$ & Shots & LER & LER A0 & Model only & A0 only & McNemar $p$ & "
                r"mid-$p$ & Interval \\",
                r"\hline"]
        for r in chunk:
            c = r["row"]
            out.append(" & ".join([
                ARM_NAME.get(r["arm"], r["arm"]), r["seed"], str(r["d"]), "$%s$" % r["p"], thousands(c["shots"]),
                sci(c["ler"]), sci(c["ler_A0"]), thousands(c["negative_flips_E4"]), thousands(c["positive_flips"]),
                pval(c["mcnemar_p_two_sided"]), pval(c["mcnemar_midp_two_sided"]),
                "%s to %s" % (sci(c["newcombe95_lo"], 2), sci(c["newcombe95_hi"], 2))]) + r" \\")
        out += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    with io.open(DST, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("supp_e2_per_seed.tex written (%d rows, %d table(s))" % (len(rows), (len(rows) + ROWS_PER_TABLE - 1) // ROWS_PER_TABLE))


if __name__ == "__main__":
    main()
