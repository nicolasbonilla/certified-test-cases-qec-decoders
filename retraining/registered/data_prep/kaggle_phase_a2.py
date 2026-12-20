# -*- coding: utf-8 -*-
"""
kaggle_phase_a2.py -- PHASE A, version 2 (after review 68).  Kaggle only; our code (release/src) only.

1. Certified d=9 cases: member detectors, observables, Stim representative circuit fault, NVIDIA fault key (as v1),
   plus (A-9) EVERY circuit fault Stim merges into each member mechanism (explain with
   reduce_to_one_representative_error=False), each translated to an NVIDIA key.
2. (B-5) A5 controls v2, MATCHED to the cases.  For each case and each member m, candidates are mechanisms whose
   representative fault has the same round, the same NVIDIA time slot and the same fault kind (cx / prep / meas /
   idle_cnot / idle_spam / data_prep) as m, with the faulted qubit within 4 coordinate units (two plaquettes) of
   m's, excluding the case's own members.  A drawn set (random.Random("A5v2/20261130/<label>/<round>/<draw>")) is
   kept only if its syndrome weight is within +-1 of the case's, it is not empty and not a certified set, and then
   (our implementation, f64 network, the runner's PyMatching 2.4.0 matcher) pipeline AND PyMatching alone are right
   at p = 0.003 and 0.006 AND the network's decision margin is >= 0.05.  Up to 60 rounds of 200 draws per case.
3. (A-12) Member detectors of every d >= 11 certified case (DEM of circuit.build_circuit(d, d, basis, p=0.006)),
   checked by XOR against the stored syndrome.
Writes members_all.json (for overlap_groups_d9.py) and phase_a2.json (for phase B2).

Usage: python kaggle_phase_a2.py SRC DATA_DIR WEIGHTS OUT_DIR
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict

SRC, DATA_DIR, WEIGHTS, OUTDIR = sys.argv[1:5]
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import stim  # noqa: E402

import circuit as C  # noqa: E402
import model as M  # noqa: E402
import pipeline as P  # noqa: E402

D = T = 9
SEED = 20261130
WSHA = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
PS = ("0.003", "0.006")
MARGIN_MIN = 0.05
ROUNDS, DRAWS = 60, 200
T0 = time.time()
LOG = []


def log(msg):
    line = "[A2 %7.1fs] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    LOG.append(line)


def slot_table(insts):
    tick_to_tt = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5}
    tab, rnd, ticks, after_det = {}, 0, 0, False
    for k, inst in enumerate(insts):
        nm = inst.name
        if nm in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            after_det = True
            continue
        if after_det:
            rnd, ticks, after_det = rnd + 1, 0, False
        if nm == "TICK":
            ticks += 1
            continue
        if nm in C._NOISE_GATES:
            tab[k] = (rnd, tick_to_tt.get(ticks), ticks, nm)
    return tab


def loc_key(tab, loc, insts):
    """NVIDIA key of one circuit error location (any location, not only representatives)."""
    if loc.flipped_measurement is not None:
        raise AssertionError("measurement flip location")
    fr = loc.stack_frames
    if len(fr) != 1:
        raise AssertionError("expected one stack frame")
    k = int(fr[0].instruction_offset)
    r, tt, ticks, nm = tab[k]
    if tt is None:
        raise AssertionError("no time slot at instruction %d" % k)
    paulis = [(C._pauli_letter(g.gate_target), int(g.gate_target.value)) for g in loc.flipped_pauli_product]
    if nm == "PAULI_CHANNEL_2":
        tg = [int(g.gate_target.value) for g in loc.instruction_targets.targets_in_range]
        c, t = tg
        lt = {q: l for l, q in paulis}
        if not set(lt) <= {c, t}:
            raise AssertionError("Pauli outside the pair")
        return [r, tt, c, lt.get(c, "I") + lt.get(t, "I"), t]
    if len(paulis) != 1:
        raise AssertionError("single-qubit channel with %d Paulis" % len(paulis))
    return [r, tt, paulis[0][1], paulis[0][0], -1]


def fault_kind(key, n_data):
    r, tt, q, et, q2 = key
    if len(et) == 2:
        return "cx"
    anc = q >= n_data
    if tt == 0:
        return "prep" if anc else "data_prep"
    if tt == 5:
        return "meas" if anc else "idle_spam"
    return "idle_cnot"


def main():
    res = {"versions": {"python": sys.version.split()[0], "stim": stim.__version__,
                        "pymatching": pymatching.__version__, "numpy": np.__version__},
           "checks": {}, "records": [], "controls": []}
    data = json.load(open(os.path.join(DATA_DIR, "certified_fast_d9.json"), encoding="utf-8"))
    sets = data["sets"]
    net = M.load_net(WEIGHTS, expect_sha256=WSHA)
    g = C.geometry(D)
    coord = {}
    for q in range(g.n_data):
        coord[q] = (2 * (q // D) + 1, 2 * (q % D) + 1)
    for k in range(g.h):
        coord[int(g.x_ids[k])] = tuple(int(v) for v in g.x_coords[k])
        coord[int(g.z_ids[k])] = tuple(int(v) for v in g.z_coords[k])
    res["structure"] = {"data_ids": g.data_ids.tolist(), "x_ids": g.x_ids.tolist(), "z_ids": g.z_ids.tolist(),
                        "cnot_layers": C.cnot_layers(D)}
    matchers = {(b, p): P.build_matcher(C.build_circuit(D, T, b, p=float(p)))[0] for b in ("X", "Z") for p in PS}

    def evaluate(basis, det_rows, obs):
        det_rows = np.ascontiguousarray(np.asarray(det_rows, dtype=np.uint8))
        obs = np.asarray(obs, dtype=np.uint8)
        r = P.run_network(net, det_rows, D, T, basis, mode="f64")
        per = {}
        for p in PS:
            final = (r["pre_L"] ^ P.pm_decode(matchers[(basis, p)], r["residual"])).astype(np.uint8)
            per[p] = (final == obs, P.pm_decode(matchers[(basis, p)], det_rows) == obs)
        return [{"margin_dec": float(r["margin_dec"][i]),
                 **{p: {"pipeline_correct": bool(per[p][0][i]), "pymatching_alone_correct": bool(per[p][1][i])}
                    for p in PS}} for i in range(det_rows.shape[0])]

    members_all = {"d9": [], "dge11": []}
    cert_sets = {(s["basis"], frozenset(s["members"])) for s in sets}
    match_rows = []
    for b in ("X", "Z"):
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        mechs.assert_unique()
        inj = C.FaultInjector(circ)
        tab = slot_table(inj.insts)
        # representative key, kind and position of every mechanism
        rep = {}
        for i in range(mechs.n):
            loc = inj.by_key.get(mechs.key(i))
            if loc is None or not mechs.dets[i]:
                continue
            key = loc_key(tab, loc, inj.insts)
            rep[i] = (key, fault_kind(key, g.n_data), coord[key[2]])
        log("basis %s: %d mechanisms, %d with a representative key" % (b, mechs.n, len(rep)))
        by_cat = defaultdict(list)
        for i, (key, kind, xy) in rep.items():
            by_cat[(key[0], key[1], kind)].append((i, xy))

        def minfo(i):
            key, kind, xy = rep[i]
            return {"index": int(i), "dets": list(mechs.dets[i]), "obs": int(bool(mechs.obs[i])),
                    "probability_0.006": float(mechs.prob[i]), "nv_key": key, "kind": kind,
                    "desc": inj.describe(mechs, i)}

        bsets = [s for s in sets if s["basis"] == b]
        for s in bsets:
            mi = [minfo(i) for i in s["members"]]
            dv, ov = C.symptom_xor(mechs, s["members"])
            ok = np.flatnonzero(dv).tolist() == list(s["syndrome"]) and int(ov[0]) == int(s["logical_flip"])
            res["records"].append({"id": s["label"], "kind": "certified", "basis": b, "n_faults": s["n_faults"],
                                   "members": s["members"], "member_info": mi, "syndrome": list(s["syndrome"]),
                                   "logical_flip": int(s["logical_flip"]), "xor_ok": ok,
                                   "stored_residual": s["residual"], "stored_pre_L": s["predecoder_frame"],
                                   "certified_at": s["certified_at"]})
            members_all["d9"].append({"id": s["label"], "basis": b, "members": s["members"],
                                      "member_dets": [m["dets"] for m in mi],
                                      "member_keys": [m["nv_key"] for m in mi]})

        # ---------------- A5 v2: matched controls ----------------
        accepted = {}
        pending = list(bsets)
        for rnd in range(ROUNDS):
            if not pending:
                break
            draws = []
            for s in pending:
                w0 = len(s["syndrome"])
                own = set(s["members"])
                cand_lists = []
                for m in s["members"]:
                    key, kind, xy = rep[m]
                    cl = sorted(i for i, xy2 in by_cat[(key[0], key[1], kind)]
                                if i not in own and max(abs(xy2[0] - xy[0]), abs(xy2[1] - xy[1])) <= 4)
                    cand_lists.append(cl)
                if any(not cl for cl in cand_lists):
                    continue
                for dr in range(DRAWS):
                    rng = random.Random("A5v2/%d/%s/%d/%d" % (SEED, s["label"], rnd, dr))
                    ch = []
                    for cl in cand_lists:
                        opts = [i for i in cl if i not in ch]
                        if not opts:
                            break
                        ch.append(rng.choice(opts))
                    if len(ch) != len(s["members"]):
                        continue
                    dv, ov = C.symptom_xor(mechs, ch)
                    w = int(dv.sum())
                    if w == 0 or abs(w - w0) > 1 or (b, frozenset(ch)) in cert_sets:
                        continue
                    draws.append((s, ch, dv, int(ov[0]), rnd, dr))
                    break
            if draws:
                ev = evaluate(b, np.array([x[2] for x in draws]), [x[3] for x in draws])
                for (s, ch, dv, ob, rr, dr), e in zip(draws, ev):
                    good = e["margin_dec"] >= MARGIN_MIN and all(
                        e[p]["pipeline_correct"] and e[p]["pymatching_alone_correct"] for p in PS)
                    if good and s["label"] not in accepted:
                        accepted[s["label"]] = True
                        mi = [minfo(i) for i in ch]
                        res["controls"].append({
                            "id": "A5v2:" + s["label"], "kind": "A5_control", "basis": b,
                            "source_case": s["label"], "round": rr, "draw": dr, "n_faults": len(ch),
                            "members": ch, "member_info": mi, "syndrome": np.flatnonzero(dv).tolist(),
                            "logical_flip": ob, "recomputed": e, "not_failing": True})
                        src = [rep[m] for m in s["members"]]
                        match_rows.append({"case": s["label"], "basis": b, "w_case": len(s["syndrome"]),
                                           "w_control": int(dv.sum()),
                                           "case_cats": [[k[0], k[1], kd] for k, kd, _ in src],
                                           "control_cats": [[m["nv_key"][0], m["nv_key"][1], m["kind"]] for m in mi]})
            pending = [s for s in pending if s["label"] not in accepted]
            if rnd % 5 == 0 or not pending:
                log("basis %s A5v2 round %d: drawn %d, accepted %d, pending %d"
                    % (b, rnd, len(draws), len(accepted), len(pending)))
        res["checks"]["a5v2_not_generated_%s" % b] = [s["label"] for s in pending]

        # ---------------- A-9: all circuit faults merged into each member mechanism ----------------
        need = sorted({m["index"] for r in res["records"] + res["controls"] if r["basis"] == b
                       for m in r["member_info"]})
        filt = stim.DetectorErrorModel("\n".join(
            "error(0.001) " + " ".join(["D%d" % x for x in mechs.dets[i]] + (["L0"] if mechs.obs[i] else []))
            for i in need))
        ex = inj.flat.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=False)
        alts = {}
        keyidx = {mechs.key(i): i for i in need}
        for e in ex:
            dset, oset = set(), set()
            for term in e.dem_error_terms:
                t = term.dem_target
                if t.is_relative_detector_id():
                    dset ^= {int(t.val)}
                elif t.is_logical_observable_id():
                    oset ^= {int(t.val)}
            i = keyidx.get((tuple(sorted(dset)), tuple(sorted(oset))))
            if i is None:
                continue
            ks = []
            for loc in e.circuit_error_locations:
                try:
                    kk = loc_key(tab, loc, inj.insts)
                except Exception:  # noqa: BLE001
                    continue
                if kk not in ks:
                    ks.append(kk)
            alts[i] = ks
        for r in res["records"] + res["controls"]:
            if r["basis"] != b:
                continue
            for m in r["member_info"]:
                m["alt_keys"] = alts.get(m["index"], [])
        nalt = [len(alts.get(i, [])) for i in need]
        log("basis %s: A-9 alternatives for %d mechanisms; histogram %s"
            % (b, len(need), dict(sorted(Counter(nalt).items()))))

    res["checks"]["a5v2_match_table"] = match_rows
    res["checks"]["certified_xor_ok"] = sum(r["xor_ok"] for r in res["records"])

    # ---------------- A-12: d >= 11 member detectors ----------------
    for fname in ("certified_fast_d11.json", "certified_fast_d13.json", "certified_fast_d13_search.json",
                  "certified_fast_d17.json", "certified_fast_d21.json"):
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            log("missing %s" % fname)
            continue
        dd = json.load(open(path, encoding="utf-8"))
        d = int(dd["distance"])
        Tr = int(dd.get("rounds") or d)
        n_ok = n_bad = 0
        for b in ("X", "Z"):
            bs = [s for s in dd["sets"] if s["basis"] == b]
            if not bs:
                continue
            try:
                mechs = C.mechanisms_from_dem(C.dem_plain(C.build_circuit(d, Tr, b, p=0.006)))
            except Exception:  # noqa: BLE001
                log("DEM failed for %s %s: %s" % (fname, b, traceback.format_exc()[-300:]))
                continue
            for s in bs:
                dv, _ov = C.symptom_xor(mechs, s["members"])
                ok = np.flatnonzero(dv).tolist() == list(s["syndrome"])
                n_ok += int(ok)
                n_bad += int(not ok)
                if ok:
                    members_all["dge11"].append({"id": "%s:%s" % (fname, s["label"]), "file": fname,
                                                 "distance": d, "rounds": Tr, "basis": b, "members": s["members"],
                                                 "member_dets": [list(mechs.dets[i]) for i in s["members"]],
                                                 "syndrome": list(s["syndrome"])})
        res["checks"]["dge11_%s" % fname] = {"distance": d, "rounds": Tr, "xor_ok": n_ok, "xor_bad": n_bad,
                                             "mechanism_index_text": dd.get("mechanism_index")}
        log("%s: d=%d T=%d xor ok %d bad %d" % (fname, d, Tr, n_ok, n_bad))

    res["log"] = LOG
    with open(os.path.join(OUTDIR, "members_all.json"), "w", encoding="utf-8") as fh:
        json.dump(members_all, fh)
    with open(os.path.join(OUTDIR, "phase_a2.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    log("phase A2 written: %d records, %d controls" % (len(res["records"]), len(res["controls"])))


if __name__ == "__main__":
    main()
