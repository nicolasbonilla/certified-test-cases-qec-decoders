# -*- coding: utf-8 -*-
"""
kaggle_phase_a.py -- PHASE A of the training-data preparation (runs on Kaggle only; our code, no NVIDIA code
except one optional import of NVIDIA's MemoryCircuit for a structural comparison).

For every certified Fast d=9 case and every member mechanism:
  * rebuild Stim's undecomposed detector error model of circuit.build_circuit(9, 9, basis, p=0.006) and check that
    the stored member detectors / observable equal the model's mechanism at the stored index, and that the XOR of
    the members equals the stored syndrome and logical flip;
  * take Stim's representative circuit fault (circuit.FaultInjector: explain_detector_error_model_errors on the
    flattened circuit, reduce_to_one_representative_error=True), check its description against the stored one,
    check by fault injection that it produces the mechanism's detectors and observable;
  * translate it to NVIDIA's fault key (round, time slot, qubit, Pauli string, second qubit), the key of
    qec/precompute_dem.py generate_all_errors_local + replicate_metadata_across_rounds (commit 2747f529):
    time slot 0 = before the first CX layer (preparation), 1..4 = after CX layer 1..4, 5 = after the last layer
    (ancilla measurement errors and data idles of the measurement window).
A5 controls (task 4): for every case, a random set of the same size, each member replaced by a mechanism drawn
uniformly (random.Random("A5/20261130/<label>/<attempt>")) among the mechanisms whose first detector lies in the
same round and within 2 coordinate units (one plaquette) in x and y of the original member's first detector,
excluding the case's own members; accepted only if (our implementation, f64 network, PyMatching 2.4.0 matcher of
the runner) the pipeline AND PyMatching alone are both right at p = 0.003 and at p = 0.006, the syndrome is not
empty and the set is not a certified set; otherwise the next attempt (at most 40).
The certified cases are evaluated with the same function as a sanity check of the set-up.

Usage: python kaggle_phase_a.py SRC_DIR DATA_JSON SPLIT_JSON WEIGHTS NVIDIA_CODE_DIR OUT_JSON
"""
from __future__ import annotations

import json
import random
import sys
import time
import traceback
from collections import defaultdict

SRC, DATA, SPLIT, WEIGHTS, NVCODE, OUT = sys.argv[1:7]
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import stim  # noqa: E402

import circuit as C  # noqa: E402
import model as M  # noqa: E402
import pipeline as P  # noqa: E402

D = T = 9
SEED = 20261130
MAX_ATTEMPTS = 40
WSHA = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
PS = ("0.003", "0.006")
T0 = time.time()
LOG = []


def log(msg):
    line = "[A %7.1fs] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    LOG.append(line)


def slot_table(insts):
    """flattened instruction index -> (round, NVIDIA time slot, ticks in round) for every noise instruction."""
    tick_to_tt = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5}
    tab = {}
    rnd, ticks, after_det = 0, 0, False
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


def nv_key(inj, tab, loc):
    k, paulis = inj.location_fault(loc)
    r, tt, ticks, nm = tab[k]
    if tt is None:
        raise AssertionError("noise instruction %d at tick %d has no NVIDIA time slot" % (k, ticks))
    if nm == "PAULI_CHANNEL_2":
        tg = [int(g.gate_target.value) for g in loc.instruction_targets.targets_in_range]
        if len(tg) != 2 or tt not in (1, 2, 3, 4):
            raise AssertionError("two-qubit fault at %d: targets %r slot %r" % (k, tg, tt))
        c, t = tg
        lt = {q: l for l, q in paulis}
        if not set(lt) <= {c, t}:
            raise AssertionError("Pauli product %r outside the CX pair %r" % (paulis, tg))
        return [r, tt, c, lt.get(c, "I") + lt.get(t, "I"), t], k, paulis
    if len(paulis) != 1:
        raise AssertionError("single-qubit channel with %d Paulis" % len(paulis))
    l, q = paulis[0]
    return [r, tt, q, l, -1], k, paulis


def main():
    res = {"versions": {"python": sys.version.split()[0], "stim": stim.__version__,
                        "pymatching": pymatching.__version__, "numpy": np.__version__},
           "checks": {}, "records": [], "controls": [], "structure": {}}
    data = json.load(open(DATA, encoding="utf-8"))
    split = json.load(open(SPLIT, encoding="utf-8"))["cases"]
    sets = data["sets"]
    net = M.load_net(WEIGHTS, expect_sha256=WSHA)
    log("versions %s; net loaded" % res["versions"])
    g = C.geometry(D)
    res["structure"] = {"data_ids": g.data_ids.tolist(), "x_ids": g.x_ids.tolist(), "z_ids": g.z_ids.tolist(),
                        "cnot_layers": C.cnot_layers(D)}
    matchers = {}
    for b in ("X", "Z"):
        for p in PS:
            matchers[(b, p)] = P.build_matcher(C.build_circuit(D, T, b, p=float(p)))[0]

    def evaluate(basis, det_rows, obs):
        det_rows = np.ascontiguousarray(np.asarray(det_rows, dtype=np.uint8))
        obs = np.asarray(obs, dtype=np.uint8)
        out = []
        per = {}
        r = P.run_network(net, det_rows, D, T, basis, mode="f64")     # the network does not depend on p
        for p in PS:
            final = (r["pre_L"] ^ P.pm_decode(matchers[(basis, p)], r["residual"])).astype(np.uint8)  # = run_pipeline
            pm = P.pm_decode(matchers[(basis, p)], det_rows)
            per[p] = (final == obs, pm == obs, r["margin_dec"])
        for i in range(det_rows.shape[0]):
            out.append({p: {"pipeline_correct": bool(per[p][0][i]), "pymatching_alone_correct": bool(per[p][1][i]),
                            "margin_dec": float(per[p][2][i])} for p in PS})
        return out

    # optional: NVIDIA's own MemoryCircuit vs ours (same detector error model?)
    try:
        sys.path.append(NVCODE)
        from qec.noise_model import NoiseModel  # noqa: E402
        from qec.surface_code.memory_circuit import MemoryCircuit  # noqa: E402
        cmp = {}
        for b in ("X", "Z"):
            nm = NoiseModel.from_config_dict(C.noise_from_single_p(0.006))
            mc = MemoryCircuit(distance=D, idle_error=0.006, sqgate_error=0.006, tqgate_error=0.006,
                               spam_error=0.004, n_rounds=T, basis=b, code_rotation="XV", noise_model=nm)
            mc.set_error_rates()
            nvc = stim.Circuit(mc.circuit)
            ours = C.build_circuit(D, T, b, p=0.006)
            cmp[b] = {"dem_plain_equal": C.dem_plain(nvc) == C.dem_plain(ours),
                      "num_detectors": [nvc.num_detectors, ours.num_detectors]}
        res["checks"]["nvidia_memorycircuit_vs_ours"] = cmp
        log("NVIDIA MemoryCircuit vs ours: %s" % cmp)
    except Exception:  # noqa: BLE001
        res["checks"]["nvidia_memorycircuit_vs_ours"] = {"error": traceback.format_exc()[-1200:]}
        log("NVIDIA MemoryCircuit comparison failed (informational): %s" % traceback.format_exc()[-400:])

    cert_member_sets = {(s["basis"], frozenset(s["members"])) for s in sets}
    agree = defaultdict(int)
    for b in ("X", "Z"):
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        mechs.assert_unique()
        inj = C.FaultInjector(circ)
        tab = slot_table(inj.insts)
        layout = C.detector_layout(D, T, b)
        log("basis %s: %d mechanisms, %d explained, %d noise instructions; last noise round %d"
            % (b, mechs.n, len(inj.by_key), len(tab), max(v[0] for v in tab.values())))

        def member_info(idx, stored=None):
            key = mechs.key(idx)
            info = {"index": int(idx), "dets": list(key[0]), "obs": int(bool(key[1])),
                    "probability_0.006": float(mechs.prob[idx])}
            if stored is not None:
                info["stored_dets_equal"] = (list(stored["detectors"]) == list(key[0])
                                             and bool(stored["flips_observable"]) == bool(key[1]))
                info["stored_desc"] = stored.get("representative_circuit_fault")
            loc = inj.by_key.get(key)
            if loc is None:
                info["explained"] = False
                return info
            info["explained"] = True
            nk, k, paulis = nv_key(inj, tab, loc)
            info["nv_key"] = nk
            info["desc"] = inj.describe(mechs, idx)
            if stored is not None and info["stored_desc"] is not None:
                info["desc_equals_stored"] = info["desc"] == info["stored_desc"]
            dd, oo = inj.measure([(k, paulis)])
            info["injection_reproduces_mechanism"] = (np.flatnonzero(dd).tolist() == list(key[0])
                                                      and int(oo[0]) == info["obs"])
            return info

        bsets = [s for s in sets if s["basis"] == b]
        rows, obs_l = [], []
        for s in bsets:
            mi = [member_info(i, st) for i, st in zip(s["members"], s["member_faults"])]
            dv, ov = C.symptom_xor(mechs, s["members"])
            rec = {"id": s["label"], "kind": "certified", "basis": b, "split": split.get(s["label"]),
                   "n_faults": s["n_faults"], "members": s["members"], "member_info": mi,
                   "syndrome": list(s["syndrome"]), "logical_flip": int(s["logical_flip"]),
                   "xor_equals_stored_syndrome": np.flatnonzero(dv).tolist() == list(s["syndrome"]),
                   "xor_obs_equals_logical_flip": int(ov[0]) == int(s["logical_flip"])}
            res["records"].append(rec)
            rows.append(dv)
            obs_l.append(int(ov[0]))
        ev = evaluate(b, np.array(rows), obs_l)
        for s, e, rec in zip(bsets, ev, [r for r in res["records"] if r["basis"] == b]):
            rec["recomputed_per_p"] = e
            for p in PS:
                st = s["per_p"].get(p)
                if st is None:
                    continue
                agree["n"] += 1
                agree["pipeline"] += int(st["pipeline_correct"] == e[p]["pipeline_correct"])
                agree["pymatching"] += int(st["pymatching_alone_correct"] == e[p]["pymatching_alone_correct"])
        log("basis %s: %d certified cases recorded and re-evaluated" % (b, len(bsets)))

        # ---------------- A5 controls ----------------
        anchor = {}
        by_round = defaultdict(list)
        for i in range(mechs.n):
            ds = mechs.dets[i]
            if not ds:
                continue
            d0 = ds[0]
            r_, x_, y_ = int(layout["round"][d0]), int(layout["x"][d0]), int(layout["y"][d0])
            anchor[i] = (r_, x_, y_)
            by_round[r_].append((i, x_, y_))
        pending = list(bsets)
        attempts_used = {}
        for attempt in range(MAX_ATTEMPTS):
            if not pending:
                break
            draws = []
            for s in pending:
                rng = random.Random("A5/%d/%s/%d" % (SEED, s["label"], attempt))
                chosen = []
                own = set(s["members"])
                ok = True
                for m in s["members"]:
                    r_, x_, y_ = anchor[m]
                    cands = sorted(i for (i, xi, yi) in by_round[r_]
                                   if abs(xi - x_) <= 2 and abs(yi - y_) <= 2 and i not in own and i not in chosen)
                    if not cands:
                        ok = False
                        break
                    chosen.append(rng.choice(cands))
                if not ok:
                    continue
                dv, ov = C.symptom_xor(mechs, chosen)
                if not dv.any() or (b, frozenset(chosen)) in cert_member_sets:
                    continue
                draws.append((s, chosen, dv, int(ov[0])))
            if draws:
                ev = evaluate(b, np.array([x[2] for x in draws]), [x[3] for x in draws])
                for (s, chosen, dv, ob), e in zip(draws, ev):
                    good = all(e[p]["pipeline_correct"] and e[p]["pymatching_alone_correct"] for p in PS)
                    if good and s["label"] not in attempts_used:
                        attempts_used[s["label"]] = attempt
                        res["controls"].append({
                            "id": "A5:" + s["label"], "kind": "A5_control", "basis": b, "source_case": s["label"],
                            "split": split.get(s["label"]), "attempt": attempt, "n_faults": len(chosen),
                            "members": chosen, "member_info": [member_info(i) for i in chosen],
                            "syndrome": np.flatnonzero(dv).tolist(), "logical_flip": ob,
                            "recomputed_per_p": e, "not_failing": True})
            pending = [s for s in pending if s["label"] not in attempts_used]
            log("basis %s A5 attempt %d: drawn %d, accepted so far %d, pending %d"
                % (b, attempt, len(draws), len(attempts_used), len(pending)))
        res["checks"]["a5_not_generated_%s" % b] = [s["label"] for s in pending]
        res["checks"]["a5_attempt_histogram_%s" % b] = dict(sorted(
            {a: sum(1 for v in attempts_used.values() if v == a) for a in set(attempts_used.values())}.items()))

    recs = res["records"]
    allm = [m for r in recs for m in r["member_info"]]
    res["checks"]["certified"] = {
        "cases": len(recs),
        "xor_equals_stored_syndrome": sum(r["xor_equals_stored_syndrome"] for r in recs),
        "xor_obs_equals_logical_flip": sum(r["xor_obs_equals_logical_flip"] for r in recs),
        "members": len(allm),
        "members_with_stored_detectors": sum("stored_dets_equal" in m for m in allm),
        "stored_detectors_equal_model": sum(bool(m.get("stored_dets_equal")) for m in allm),
        "members_explained": sum(m["explained"] for m in allm),
        "members_with_stored_desc": sum(m.get("stored_desc") is not None for m in allm),
        "desc_equals_stored": sum(bool(m.get("desc_equals_stored")) for m in allm),
        "injection_reproduces_mechanism": sum(bool(m.get("injection_reproduces_mechanism")) for m in allm),
        "recomputed_vs_stored_per_p": dict(agree),
    }
    ctl = res["controls"]
    res["checks"]["controls"] = {
        "generated": len(ctl), "members": sum(len(c["members"]) for c in ctl),
        "members_explained": sum(m["explained"] for c in ctl for m in c["member_info"]),
        "injection_reproduces_mechanism": sum(bool(m.get("injection_reproduces_mechanism"))
                                              for c in ctl for m in c["member_info"]),
        "by_split": {sp: sum(c["split"] == sp for c in ctl) for sp in ("train", "val", "test")},
        "min_margin_dec": min((c["recomputed_per_p"][p]["margin_dec"] for c in ctl for p in PS), default=None)}
    log("checks: %s" % json.dumps({k: v for k, v in res["checks"].items() if k in ("certified", "controls")}))
    res["log"] = LOG
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    log("phase A written")


if __name__ == "__main__":
    main()
