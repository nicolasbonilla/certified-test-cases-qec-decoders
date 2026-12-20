# -*- coding: utf-8 -*-
"""
kaggle_a5v3.py -- A5 controls v3, matched on weight AND on the diagonal motif (review 71, N-7).  Kaggle CPU; our
code only.  v2 controls are kept.

Per case and member m, candidates are mechanisms with the same round, NVIDIA time slot and fault kind as m and the
same DIAGONAL flag (diagonal = the mechanism has exactly the detectors of a single data-qubit error between rounds 0
and 1 on the main diagonal (i,i) for X memory / the adjacent diagonal (i,i+1) for Z memory).  Diagonal members are
replaced by another diagonal mechanism (any i, excluding the case's own); others by a non-diagonal one within 4
coordinate units.  Target weight difference (control - case) is fixed per case by its index in the sorted labels:
-1, 0, +1 cyclically (balanced); a draw is kept only with that exact difference, the set non-empty and not certified,
pipeline AND PyMatching alone right at p = 0.003 and 0.006 (f64), and A0 decision margin >= 0.05.  Up to 60 rounds of
400 draws; if the exact difference is not reached, the case is listed (no relaxation).
Seeds: random.Random("A5v3/20261130/<label>/<round>/<draw>").

Usage: python kaggle_a5v3.py SRC DATA_DIR WEIGHTS OUT_DIR PHASE_A2_PATH
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

SRC, DATA_DIR, WEIGHTS, OUTDIR, A2PATH = sys.argv[1:6]
_argv = sys.argv
sys.argv = [A2PATH, SRC, DATA_DIR, WEIGHTS, OUTDIR]
spec = importlib.util.spec_from_file_location("a2", A2PATH)
A2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A2)            # defines helpers only (its main() runs under __main__)
sys.argv = _argv
import numpy as np  # noqa: E402

C, M, P = A2.C, A2.M, A2.P
D = T = 9
SEED = 20261130
PS = ("0.003", "0.006")
T0 = time.time()


def log(m):
    print("[A5v3 %7.1fs] %s" % (time.time() - T0, m), flush=True)


def main():
    sets = json.load(open(os.path.join(DATA_DIR, "certified_fast_d9.json"), encoding="utf-8"))["sets"]
    net = M.load_net(WEIGHTS)
    g = C.geometry(D)
    coord = {q: (2 * (q // D) + 1, 2 * (q % D) + 1) for q in range(g.n_data)}
    for k in range(g.h):
        coord[int(g.x_ids[k])] = tuple(int(v) for v in g.x_coords[k])
        coord[int(g.z_ids[k])] = tuple(int(v) for v in g.z_coords[k])
    labels = sorted(s["label"] for s in sets)
    wdiff = {lab: (-1, 0, 1)[i % 3] for i, lab in enumerate(labels)}
    cert = {(s["basis"], frozenset(s["members"])) for s in sets}
    out = {"controls": [], "unmatched": [], "table": []}
    for b in ("X", "Z"):
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        inj = C.FaultInjector(circ)
        tab = A2.slot_table(inj.insts)
        lay = C.detector_layout(D, T, b)
        where = {(int(lay["kind"][k]), int(lay["x"][k]), int(lay["y"][k]), int(lay["round"][k])): k
                 for k in range(mechs.num_detectors)}
        by_dets = defaultdict(list)
        for i in range(mechs.n):
            by_dets[mechs.dets[i]].append(i)
        H = g.hx if b == "X" else g.hz
        sc = g.x_coords if b == "X" else g.z_coords
        diag = set()
        for i_ in range(D):
            j_ = i_ if b == "X" else i_ + 1
            if j_ < D:
                q = i_ * D + j_
                dets = tuple(sorted(where[(0 if b == "X" else 1, int(sc[s][0]), int(sc[s][1]), 1)]
                                    for s in range(g.h) if H[s, q]))
                diag.update(by_dets.get(dets, []))
        rep = {}
        for i in range(mechs.n):
            loc = inj.by_key.get(mechs.key(i))
            if loc is not None and mechs.dets[i]:
                key = A2.loc_key(tab, loc, inj.insts)
                rep[i] = (key, A2.fault_kind(key, g.n_data), coord[key[2]])
        cat = defaultdict(list)
        for i, (key, kind, xy) in rep.items():
            cat[(key[0], key[1], kind, i in diag)].append((i, xy))
        mt = {p: P.build_matcher(C.build_circuit(D, T, b, p=float(p)))[0] for p in PS}
        bs = [s for s in sets if s["basis"] == b]
        pending, acc = list(bs), {}
        for rnd in range(60):
            if not pending:
                break
            draws = []
            for s in pending:
                own = set(s["members"])
                lists = []
                for m in s["members"]:
                    key, kind, xy = rep[m]
                    pool = cat[(key[0], key[1], kind, m in diag)]
                    if m in diag:
                        cl = sorted(i for i, _ in pool if i not in own)
                    else:
                        cl = sorted(i for i, xy2 in pool if i not in own and max(abs(xy2[0] - xy[0]), abs(xy2[1] - xy[1])) <= 4)
                    lists.append(cl)
                if any(not cl for cl in lists):
                    continue
                target = len(s["syndrome"]) + wdiff[s["label"]]
                for dr in range(400):
                    rng = random.Random("A5v3/%d/%s/%d/%d" % (SEED, s["label"], rnd, dr))
                    ch = []
                    for cl in lists:
                        opts = [i for i in cl if i not in ch]
                        if not opts:
                            break
                        ch.append(rng.choice(opts))
                    if len(ch) != len(lists):
                        continue
                    dv, ov = C.symptom_xor(mechs, ch)
                    if int(dv.sum()) != target or not dv.any() or (b, frozenset(ch)) in cert:
                        continue
                    draws.append((s, ch, dv, int(ov[0]), rnd, dr))
                    break
            if draws:
                dets = np.array([x[2] for x in draws], dtype=np.uint8)
                obs = np.array([x[3] for x in draws], dtype=np.uint8)
                rn = P.run_network(net, dets, D, T, b, mode="f64")
                good = rn["margin_dec"] >= 0.05
                for p in PS:
                    fin = (rn["pre_L"] ^ P.pm_decode(mt[p], rn["residual"])).astype(np.uint8)
                    good &= (fin == obs) & (P.pm_decode(mt[p], dets) == obs)
                for (s, ch, dv, ob, rr, dr), gd, mg in zip(draws, good, rn["margin_dec"]):
                    if gd and s["label"] not in acc:
                        acc[s["label"]] = True
                        out["controls"].append({
                            "label": "A5v3:" + s["label"], "source_case": s["label"], "basis": b, "members": ch,
                            "member_faults": [{"index": i, "detectors": list(mechs.dets[i]), "nv_key": rep[i][0],
                                               "kind": rep[i][1], "diagonal": i in diag,
                                               "desc": inj.describe(mechs, i)} for i in ch],
                            "syndrome": np.flatnonzero(dv).tolist(), "logical_flip": ob, "round": rr, "draw": dr,
                            "margin_dec": float(mg), "not_failing": True})
                        out["table"].append({"case": s["label"], "basis": b, "w_case": len(s["syndrome"]),
                                             "w_control": int(dv.sum()), "target_diff": wdiff[s["label"]],
                                             "diag_case": sum(m in diag for m in s["members"]),
                                             "diag_control": sum(i in diag for i in ch)})
            pending = [s for s in pending if s["label"] not in acc]
            if rnd % 10 == 0 or not pending:
                log("basis %s round %d: accepted %d pending %d" % (b, rnd, len(acc), len(pending)))
        out["unmatched"] += [s["label"] for s in pending]
    tb = out["table"]
    out["summary"] = {"controls": len(out["controls"]), "unmatched": out["unmatched"],
                      "weight_diff_hist": dict(Counter(r["w_control"] - r["w_case"] for r in tb)),
                      "diag_members_case_vs_control_equal": sum(r["diag_case"] == r["diag_control"] for r in tb),
                      "controls_with_a_diagonal_member": sum(r["diag_control"] > 0 for r in tb),
                      "mean_weight_case": float(np.mean([r["w_case"] for r in tb])) if tb else None,
                      "mean_weight_control": float(np.mean([r["w_control"] for r in tb])) if tb else None}
    json.dump(out, open(os.path.join(OUTDIR, "a5v3_controls_d9.json"), "w", encoding="utf-8"))
    log("summary %s" % json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
