#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_fig_case3d_pairs.py -- the stored minimum-weight PAIRINGS of the worked example, for fig_case3d.tex.

READ-ONLY reshaping, standard library only (json, csv, os, sys).  No simulation, no decoder, no network.
It reads fig_case_source.json (written by make_fig_case_data.py from the stored results of sessions 2 and 3)
and writes fig_case3d_pairs.csv: one row per pair of the LIGHTER of the two stored matchings of
  set "s"   the raw syndrome s(F)        session 3, r44.matching_s[c],  c = the class of smaller exact weight
  set "sp"  the residual syndrome s'     session 3, r44.matching_sp[c], c = the class of smaller exact weight
(r44 stores one optimal pairing per logical class, at index c = 0, 1; the lighter class is the one that any
exact minimum-weight matcher returns: for a certified set, the right class on s and the wrong class on s').
Each stored pair is [detector a, detector b or -1 (the boundary), observable flip of the pair].

What is stored and what is not
  * stored: which events are paired, whether a pair flips the observable, the exact weight of each class;
  * NOT stored: the edges (paths) that realise a pair.  fig_case3d.tex therefore draws arcs, not paths.
  * derived here, flagged in the column "side": the side of the patch on which a boundary pair is drawn.
    For a detector of the memory basis the two boundaries where a chain can end are those without checks
    of that type: columns y = 0 and y = 2d for Z (Z_L is column 0, circuit.py:21, 156), rows x = 0 and
    x = 2d for X (X_L is row 0).  A chain that ends on the side of the logical operator acts on one of its
    qubits and flips the observable; a chain that ends on the opposite side does not.  So observable flip 1
    is drawn towards the logical operator ("logical") and 0 towards the opposite side ("far").
    The end point is the point of that side with the same other coordinate: it is schematic.
    For a detector of the other type (no observable) the nearer of its two boundaries is used ("nearest").

Columns of fig_case3d_pairs.csv:
  set, a, kind, xa, ya, ta, b, xb, yb, tb, obs, side
  (a, b: detector indices, b = -1 for the boundary; kind: X or Z, the type of detector a; x, y: coordinates
  of circuit.py; t: detector round; obs: observable flip of the pair; side: pair | logical | far | nearest)

Usage:  python -I -B make_fig_case3d_pairs.py <figs_dir>
        (after  python -I -B make_fig_case_data.py <kaggle_dir> <figs_dir> [CASE]  for another case)
"""
import csv
import json
import os
import sys


def lighter(r, which):
    """index (= logical class) of the lighter stored matching of the raw syndrome ('s') or the residual ('sp')"""
    right = int(r["right_class_" + which])
    w_right, w_wrong = float(r["W_%s_right" % which]), float(r["W_%s_wrong" % which])
    if w_right == w_wrong:
        raise SystemExit("the two classes of %s have equal stored weight: no pairing is singled out" % which)
    c = right if w_right < w_wrong else 1 - right
    m = r["matching_" + which][c]
    if sum(int(t[2]) for t in m) % 2 != c:
        raise SystemExit("matching_%s[%d] does not have observable parity %d" % (which, c, c))
    return c, m


def main():
    figs = sys.argv[1] if len(sys.argv) > 1 else "."
    with open(os.path.join(figs, "fig_case_source.json"), encoding="utf-8") as f:
        src = json.load(f)
    d, basis = int(src["d"]), src["basis"]
    info = {}
    for e in src["parsed"]["symptom"] + src["parsed"]["residual"]:
        info[int(e["det"])] = e
    r44 = src["stored_session3"]["r44"]
    ps = sorted(r44.keys())
    rows = []
    for name in ("s", "sp"):
        c, pairs = lighter(r44[ps[0]], name)
        for p in ps[1:]:             # the drawing shows one pairing: it must be the same at every stored p
            if lighter(r44[p], name) != (c, pairs):
                raise SystemExit("the lighter stored pairing of %s differs between the values of p" % name)
        for a, b, obs in pairs:
            ea = info[int(a)]
            xa, ya, ta, ka = ea["x"], ea["y"], ea["round"], ea["kind"]
            if int(b) >= 0:
                eb = info[int(b)]
                rows.append([name, a, ka, xa, ya, ta, b, eb["x"], eb["y"], eb["round"], obs, "pair"])
                continue
            if ka == basis:          # boundary pair in the sector of the observable
                if basis == "Z":     # chains end on y = 0 (Z_L side) or y = 2d
                    xb, yb = xa, (0 if obs else 2 * d)
                else:                # X memory: chains end on x = 0 (X_L side) or x = 2d
                    xb, yb = (0 if obs else 2 * d), ya
                side = "logical" if obs else "far"
            else:                    # the other sector: the nearer boundary, schematic
                if ka == "Z":
                    xb, yb = xa, (0 if ya <= d else 2 * d)
                else:
                    xb, yb = (0 if xa <= d else 2 * d), ya
                side = "nearest"
            rows.append([name, a, ka, xa, ya, ta, -1, xb, yb, ta, obs, side])
    out = os.path.join(figs, "fig_case3d_pairs.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "a", "kind", "xa", "ya", "ta", "b", "xb", "yb", "tb", "obs", "side"])
        w.writerows(rows)
    print("case %s: wrote %s (%d pairs)" % (src["case"], out, len(rows)))
    for r in rows:
        print("  ", r)


if __name__ == "__main__":
    main()
