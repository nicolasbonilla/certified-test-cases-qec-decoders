# -*- coding: utf-8 -*-
"""
kaggle_shift_test.py -- SHIFT TEST of the 490 certified Fast d=9 sets (review 71, critical #1).  Kaggle CPU; our
validated implementation only (release/src: f64 network, the runner's PyMatching 2.4.0 matcher).

A set is shifted by (dt, dx, dy): every member mechanism is replaced by the mechanism of the undecomposed DEM of
circuit.build_circuit(9, 9, basis, p=0.006) whose detector set is the member's detector set moved by dt rounds and
(dx, dy) coordinate units, kind of each detector kept.  A shift is VALID for a set when every moved detector exists
(rounds 0..8, same stabiliser type at the moved coordinate; the readout layer is never entered) and every moved
detector set is a mechanism of the model ("maps mechanisms to mechanisms").  Spatial shifts: (dx, dy) even, with
(dx + dy)/2 even (keeps the bulk X/Z pattern), |dx|, |dy| <= 16.  For each valid shifted set: pipeline (f64) and
PyMatching alone at p = 0.003 and 0.006; "still failing" = pipeline wrong and PyMatching alone right.
Also recorded: whether each moved mechanism has the same fault kind (time slot and Pauli pattern of its Stim
representative) and the same probability as the original.

Also: verification of the review-71 statement (mechanisms 1169 / 2035; diagonal data errors; 87 %), by geometry.

Usage: python kaggle_shift_test.py SRC DATA_JSON WEIGHTS OUT_JSON
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict

SRC, DATA, WEIGHTS, OUT = sys.argv[1:5]
sys.path.insert(0, SRC)
import numpy as np  # noqa: E402

import circuit as C  # noqa: E402
import model as M  # noqa: E402
import pipeline as P  # noqa: E402

D = T = 9
PS = ("0.003", "0.006")
T0 = time.time()
LOG = []


def log(m):
    line = "[S %7.1fs] %s" % (time.time() - T0, m)
    print(line, flush=True)
    LOG.append(line)


def main():
    data = json.load(open(DATA, encoding="utf-8"))
    sets = data["sets"]
    net = M.load_net(WEIGHTS)
    g = C.geometry(D)
    out = {"by_kind": {}, "per_shift": {}, "statement": {}, "examples_valid": {}}
    rows_all = []
    for b in ("X", "Z"):
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        inj = C.FaultInjector(circ)
        lay = C.detector_layout(D, T, b)
        place = {}
        where = {}
        for k in range(mechs.num_detectors):
            key = (int(lay["kind"][k]), int(lay["x"][k]), int(lay["y"][k]), int(lay["round"][k]))
            place[k] = key
            where[key] = k
        by_dets = defaultdict(list)
        for i in range(mechs.n):
            by_dets[mechs.dets[i]].append(i)

        def kind_of(i):
            loc = inj.by_key.get(mechs.key(i))
            if loc is None:
                return None
            k, paulis = inj.location_fault(loc)
            return (inj.insts[k].name, "".join(sorted(l for l, _q in paulis)), len(paulis))

        kind_cache = {}

        def kind(i):
            if i not in kind_cache:
                kind_cache[i] = kind_of(i)
            return kind_cache[i]

        def shift_mech(i, dt, dx, dy):
            new = []
            for k in mechs.dets[i]:
                kk, x, y, t = place[k]
                if t >= T:                      # readout layer: never moved into or out of
                    return None
                t2 = t + dt
                if t2 < 0 or t2 >= T:
                    return None
                k2 = where.get((kk, x + dx, y + dy, t2))
                if k2 is None:
                    return None
                new.append(k2)
            cands = by_dets.get(tuple(sorted(new)), [])
            if not cands:
                return None
            same = [c for c in cands if kind(c) == kind(i)]
            return (same or cands)[0]

        # ---- statement check (geometry): single data-qubit error between round 0 and round 1 on a diagonal ----
        H = g.hx if b == "X" else g.hz            # X memory: Z data errors flip X stabilisers
        stab_kind = 0 if b == "X" else 1
        diag = {}
        for i_ in range(D):
            j_ = i_ if b == "X" else i_ + 1
            if j_ >= D:
                continue
            q = i_ * D + j_
            dets = []
            for s in range(g.h):
                if H[s, q]:
                    xy = tuple(int(v) for v in (g.x_coords if b == "X" else g.z_coords)[s])
                    dets.append(where[(stab_kind, xy[0], xy[1], 1)])
            for c in by_dets.get(tuple(sorted(dets)), []):
                diag[c] = (i_, j_)
        bs = [s for s in sets if s["basis"] == b]
        cnt = Counter(m for s in bs for m in s["members"])
        top = cnt.most_common(1)[0]
        cov = sum(1 for s in bs if any(m in diag for m in s["members"]))
        pos = Counter(diag[m] for s in bs for m in s["members"] if m in diag)
        out["statement"][b] = {"cases": len(bs), "top_mechanism": top[0], "top_cases": top[1],
                               "top_is_diagonal_data_error": top[0] in diag, "top_position": diag.get(top[0]),
                               "top_detectors": [place[k] for k in mechs.dets[top[0]]],
                               "top_desc": inj.describe(mechs, top[0]), "top_probability_0.006": mechs.prob[top[0]],
                               "cases_with_a_diagonal_data_error": cov,
                               "diagonal_positions_counts": {str(k): v for k, v in sorted(pos.items())},
                               "diagonal_mechanisms": {str(m): diag[m] for m in sorted(diag)},
                               "max_detector_round_hist": dict(Counter(max(place[k][3] for k in s["syndrome"])
                                                                       for s in bs))}
        log("statement %s: %s" % (b, json.dumps({k: v for k, v in out["statement"][b].items()
                                                  if k not in ("diagonal_mechanisms",)}, default=str)))

        # ---- shifts ----
        shifts = []
        for dt in range(0, T):
            for dx in range(-16, 17, 2):
                for dy in range(-16, 17, 2):
                    if ((dx + dy) // 2) % 2 != 0:
                        continue
                    if (dt, dx, dy) == (0, 0, 0):
                        shifts.append((0, 0, 0))
                        continue
                    shifts.append((dt, dx, dy))
        todo = []
        for s in bs:
            for sh in shifts:
                mm = [shift_mech(i, *sh) for i in s["members"]]
                if any(m is None for m in mm) or len(set(mm)) != len(mm):
                    continue
                kmatch = all(kind(a) == kind(c) for a, c in zip(s["members"], mm))
                pmatch = all(abs(mechs.prob[a] - mechs.prob[c]) <= 1e-12 * max(1.0, mechs.prob[a])
                             for a, c in zip(s["members"], mm))
                todo.append((s["label"], sh, mm, kmatch, pmatch))
        log("basis %s: %d valid shifted sets (incl. %d unshifted)" % (b, len(todo), sum(1 for t in todo if t[1] == (0, 0, 0))))
        matchers = {p: P.build_matcher(C.build_circuit(D, T, b, p=float(p)))[0] for p in PS}
        B = 2048
        for s0 in range(0, len(todo), B):
            chunk = todo[s0:s0 + B]
            dets = np.zeros((len(chunk), mechs.num_detectors), dtype=np.uint8)
            obs = np.zeros(len(chunk), dtype=np.uint8)
            for r, (_l, _sh, mm, _k, _p) in enumerate(chunk):
                dv, ov = C.symptom_xor(mechs, mm)
                dets[r] = dv
                obs[r] = ov[0]
            rn = P.run_network(net, dets, D, T, b, mode="f64")
            res = {}
            for p in PS:
                fin = (rn["pre_L"] ^ P.pm_decode(matchers[p], rn["residual"])).astype(np.uint8)
                pm = P.pm_decode(matchers[p], dets)
                res[p] = ((fin != obs) & (pm == obs), pm == obs, dets.sum(1) == 0)
            for r, (lab, sh, mm, km, pmt) in enumerate(chunk):
                rows_all.append((b, lab, sh, km, pmt, bool(res["0.003"][0][r]), bool(res["0.006"][0][r]),
                                 bool(res["0.003"][2][r])))
            if (s0 // B) % 10 == 0:
                log("basis %s: %d/%d evaluated" % (b, min(len(todo), s0 + B), len(todo)))

    # ---- summaries ----
    def summ(rows):
        n = len(rows)
        return {"n": n, "cases": len({(r[0], r[1]) for r in rows}),
                "fail_0.003": sum(r[5] for r in rows), "fail_0.006": sum(r[6] for r in rows),
                "fail_either": sum(r[5] or r[6] for r in rows),
                "frac_0.003": round(sum(r[5] for r in rows) / n, 4) if n else None,
                "frac_0.006": round(sum(r[6] for r in rows) / n, 4) if n else None,
                "kind_match": sum(r[3] for r in rows), "prob_match": sum(r[4] for r in rows),
                "empty_syndrome": sum(r[7] for r in rows)}

    groups = {"unshifted": [r for r in rows_all if r[2] == (0, 0, 0)],
              "a_time_only": [r for r in rows_all if r[2][0] > 0 and r[2][1:] == (0, 0)],
              "b_space_only": [r for r in rows_all if r[2][0] == 0 and r[2][1:] != (0, 0)],
              "c_time_and_space": [r for r in rows_all if r[2][0] > 0 and r[2][1:] != (0, 0)]}
    for k, v in groups.items():
        out["by_kind"][k] = {"all": summ(v), "X": summ([r for r in v if r[0] == "X"]),
                             "Z": summ([r for r in v if r[0] == "Z"]),
                             "same_kind_and_prob_only": summ([r for r in v if r[3] and r[4]])}
    per_dt = {}
    for dt in range(T):
        per_dt["dt=%d_space0" % dt] = summ([r for r in rows_all if r[2] == (dt, 0, 0)])
        per_dt["dt=%d_anyspace" % dt] = summ([r for r in rows_all if r[2][0] == dt])
    out["per_dt"] = per_dt
    per_sp = {}
    for r in rows_all:
        if r[2][0] == 0:
            per_sp.setdefault("%d,%d" % r[2][1:], []).append(r)
    out["per_space_shift_dt0"] = {k: summ(v) for k, v in sorted(per_sp.items(), key=lambda kv: tuple(map(int, kv[0].split(","))))}
    # per case: fraction of its valid shifts that still fail at some certified p
    pc = defaultdict(lambda: [0, 0])
    for r in rows_all:
        if r[2] != (0, 0, 0):
            pc[(r[0], r[1])][0] += 1
            pc[(r[0], r[1])][1] += int(r[5] or r[6])
    fr = [v[1] / v[0] for v in pc.values() if v[0]]
    out["per_case_fraction_failing_over_its_shifts"] = {
        "cases_with_shifts": len(fr), "cases_with_no_failing_shift": sum(1 for f in fr if f == 0),
        "cases_failing_at_all_shifts": sum(1 for f in fr if f == 1),
        "median": sorted(fr)[len(fr) // 2] if fr else None}
    out["log"] = LOG
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    log("by_kind: %s" % json.dumps({k: v["all"] for k, v in out["by_kind"].items()}))
    log("per_dt: %s" % json.dumps({k: (v["n"], v["frac_0.003"], v["frac_0.006"]) for k, v in per_dt.items()}))


if __name__ == "__main__":
    main()
