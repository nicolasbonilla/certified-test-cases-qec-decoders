#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_tab_three.py -- paper/tables/tab_three.tex and paper/data/tab_three.csv from STORED results only.
Standard library only; no simulation, no network, no decoder.

Reads  kaggle/resultados/2026-11-18_144215_sesion2/.../search_fast_d9/fast_d9_T9_multi_hits.json
       (details_of_the_first_200_per_basis: members, representative faults, probabilities, weights, margin).
Uses   make_fig_case_data.py (the closed-form geometry of circuit.py and the parsers of the stored text).

Usage: python -I -B make_tab_three.py <kaggle_dir> <paper_dir> <dir of make_fig_case_data.py>
"""
import csv
import json
import os
import re
import sys


def sci(v, digits=2):
    s = ("%." + str(digits) + "e") % v
    mant, exp = s.split("e")
    return "$%s\\times10^{%d}$" % (mant, int(exp))


def main(argv):
    kaggle, paper, figdir = argv[1], argv[2], argv[3]
    sys.path.insert(0, figdir)
    import make_fig_case_data as M
    f_hits = os.path.join(kaggle, M.S2_REL, "search_fast_d9", "fast_d9_T9_multi_hits.json")
    with open(f_hits, encoding="utf-8") as f:
        hits = json.load(f)
    details = [r for r in hits["details_of_the_first_200_per_basis"] if len(r["members"]) == 3]
    details.sort(key=lambda r: (r["basis"], r["record"]))
    g = M.geometry(M.D)
    rows = []
    for rec in details:
        basis = rec["basis"]
        flat = M.flattened_instructions(M.D, M.T, basis)
        label = "%s:%d" % (basis, rec["record"])
        for k, m in enumerate(rec["members"]):
            fa = M.parse_fault(m["representative_circuit_fault"], g, basis, flat)
            if fa["gate"] != "PAULI_CHANNEL_2":
                raise SystemExit("%s: a representative fault that is not a term of PAULI_CHANNEL_2" % (label,))
            layer = int(re.search(r"after CNOT layer (\d) of 4", fa["stage (derived)"]).group(1))
            parts_tex, parts_txt = [], []
            for p in sorted(fa["paulis"], key=lambda p: 0 if p["role"] == "data" else 1):
                if p["role"] == "data":
                    parts_tex.append("%s_{(%d,%d)}" % (p["pauli"], p["x"], p["y"]))
                    parts_txt.append("%s on data qubit %d at (%d,%d)" % (p["pauli"], p["qubit"], p["x"], p["y"]))
                else:
                    c = p["role"][0]
                    parts_tex.append("%s_{\\mathrm{a}%s(%d,%d)}" % (p["pauli"], c, p["x"], p["y"]))
                    parts_txt.append("%s on the ancilla (qubit %d) of the %s check at (%d,%d)"
                                     % (p["pauli"], p["qubit"], c, p["x"], p["y"]))
            dets = [M.parse_det(t, g, basis) for t in m["detectors"]]
            rows.append({
                "set": label, "basis": basis, "record": rec["record"], "n_events": rec["symptom_weight"],
                "n_residual": rec["residual_weight"], "margin_f64": rec["margin_f64"], "pre_L": rec["pre_L_f64"],
                "n_decisions_on": rec["n_decisions_on"], "k": k + 1, "mechanism": m["index"],
                "stored_fault": m["representative_circuit_fault"], "fault": "; ".join(parts_txt),
                "fault_tex": "$" + "\\,".join(parts_tex) + "$",
                "round": fa["round_of_the_fault (derived)"], "cnot_layer": layer, "n_detectors": len(dets),
                "detectors": " ".join("%s(%d,%d)@%d" % (d["kind"], d["x"], d["y"], d["round"]) for d in dets),
                "q_0.003": m["probability"]["0.003"], "q_0.006": m["probability"]["0.006"],
            })
    os.makedirs(os.path.join(paper, "tables"), exist_ok=True)
    os.makedirs(os.path.join(paper, "data"), exist_ok=True)
    cols = ["set", "basis", "record", "n_events", "n_residual", "margin_f64", "pre_L", "n_decisions_on", "k",
            "mechanism", "stored_fault", "fault", "round", "cnot_layer", "n_detectors", "detectors", "q_0.003",
            "q_0.006"]
    with open(os.path.join(paper, "data", "tab_three.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([("%.17g" % r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    L = []
    # the table is written from fast_d9_T9_multi_hits.json (details_of_the_first_200_per_basis); the same rows, with
    # the stored text of each fault and its detectors, go to paper/data/tab_three.csv; the file needs nothing beyond
    # the preamble of main.tex and is read with \input{tables/tab_three}
    L.append("\\begin{table*}[t]")
    L.append("\\caption{\\textbf{The eight certified three-fault failing sets of the Fast pipeline at $d=9$.} Each is")
    L.append("certified at $p=0.003$ and at $p=0.006$. The columns $|s|$ and $|s'|$ give the numbers of detection events "
             "of the set and")
    L.append("of the residual syndrome that the pre-decoder leaves; $m$ is the smallest $|z_v|$ over the $2\\,097$ decisions,")
    L.append("in double precision. Each mechanism is shown by the circuit fault that Stim's explanation of the detector error")
    L.append("model returns as its representative; the column ``Mechanism'' gives the index of the mechanism in the")
    L.append("undecomposed model of the basis at $p=0.006$. The representative is a Pauli term of the two-qubit channel that")
    L.append("follows a controlled-NOT: $P_{(x,y)}$ on the data qubit at $(x,y)$")
    L.append("and $P_{\\mathrm{a}C(x,y)}$ on the ancilla of the $C$-type check at $(x,y)$, in the coordinates of")
    L.append("Fig.~\\ref{fig:case} (the data qubit of row $i$ and column $j$ sits at $(2i+1,2j+1)$). The fault acts after")
    L.append("the stated layer (1 to 4) of controlled-NOT gates of the stated round of checks (0 to 8). The last two columns")
    L.append("give $n_{\\mathrm{det}}$, the number of detectors that the mechanism flips, and $q$, its probability at $p=0.003$.}")
    L.append("\\label{tab:three}")
    L.append("\\footnotesize")
    L.append("\\begin{ruledtabular}")
    L.append("\\begin{tabular}{lcccclrccc}")
    L.append("Set & $|s|$ & $|s'|$ & $m$ & Fault & Representative Pauli fault & Mechanism & Round, layer & "
             "$n_{\\mathrm{det}}$ & $q$ at $p=0.003$ \\\\")
    L.append("\\hline")
    prev = None
    for r in rows:
        first = r["set"] != prev
        if first and prev is not None:
            L[-1] = L[-1] + "[2pt]"
        prev = r["set"]
        head = ("%s & %d & %d & %.3f" % (r["set"], r["n_events"], r["n_residual"], r["margin_f64"])) if first else " & & &"
        L.append("%s & %d & %s & %d & %d, %d & %d & %s \\\\"
                 % (head, r["k"], r["fault_tex"], r["mechanism"], r["round"], r["cnot_layer"], r["n_detectors"],
                    sci(r["q_0.003"])))
    L.append("\\end{tabular}")
    L.append("\\end{ruledtabular}")
    L.append("\\end{table*}")
    with open(os.path.join(paper, "tables", "tab_three.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    for r in rows:
        print("%-8s |s|=%d |s'|=%d m=%.4f  k=%d mech %-5d %-62s r%d L%d ndet=%d q3=%.4e q6=%.4e"
              % (r["set"], r["n_events"], r["n_residual"], r["margin_f64"], r["k"], r["mechanism"], r["fault"],
                 r["round"], r["cnot_layer"], r["n_detectors"], r["q_0.003"], r["q_0.006"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
