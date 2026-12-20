#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s7_eval.py -- what part A of session 7 does with the real circuits and the network before rule 4 (PLAN_SESION_7.md
sections 1 to 3, fourth text of 2026-11-25, written before anything of it ran).  Nothing from NVIDIA is imported.

  read_inputs()        what the six pinned inputs say, checked against the numbers of the plan
  build_world()        the gate on the circuits: per basis the state at d = T = 21 (search4.build_state: the circuits
                       at both p, the undecomposed model at p = 0.006, the matchers); the four circuits must have the
                       SHA-256 that session 5, part B, recorded and the models 185,029 / 185,028 mechanisms (else
                       InputError: refused, exit 10 of the session); path 1 of each basis, the STORED list, must be a
                       chain of 21 mechanisms from boundary to boundary whose sum has an empty syndrome and flips the
                       observable (else search4.Defect: exit 13).  All of it before any pass of the network.
                       As information only (never a stop: the plan defines the positions on the stored list): path 1
                       computed again by the plain Dijkstra and compared with the stored list.
  zero_syndrome()      stop rule 2 at d = 21: the zero syndrome through my copy in double precision, one pass per
                       basis, each counted in the ledger of rule 3 before it is made (third text of the plan)
  evaluate()           the 148 candidates, ONE double-precision pass each (pipeline.run_network in the mode f64, the
                       way search_multi.evaluate_sets does it; no single-precision screen), each counted in the ledger
                       of rule 3 BEFORE it is made; PyMatching alone and the pipeline at both p; the results are
                       written after every batch, and a candidate that the results file already holds (same members)
                       is never evaluated again
  write_outputs()      s7_candidates_results.json, s7_candidates.csv, s7_hits.json (the hits in the order of rule 4)
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

import circuit
import pipeline
import s3_common as C
import s5b_core as K5
import s7_core as K
import search4 as S4
import search_multi as sm
from _util import log, read_json, sha256_file

InputError = C.InputError
Defect = S4.Defect
write_json = K.write_json_strict
BATCH = 8                                # candidates per call of the network (each counted before the call)
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED, EXIT_HITS = 0, 1, 2, 4, 5, 6, 8


# ----------------------------------------------------------------------------
# the inputs of plan section 1
# ----------------------------------------------------------------------------

def check_inputs(inputs_dir):
    """{name: sha256} of the six pinned inputs; InputError when one is missing or is not the pinned file."""
    out = {}
    for name, want in sorted(K.INPUT_FILES.items()):
        path = os.path.join(str(inputs_dir), name)
        if not os.path.isfile(path):
            raise InputError("%s is missing (the code dataset must carry %s/, PLAN_SESION_7.md section 1)"
                             % (path, K.INPUTS_DIR_NAME))
        got = sha256_file(path)
        if got != want:
            raise InputError("%s has SHA-256 %s, not the pinned %s" % (path, got, want))
        out[name] = got
    return out


def read_inputs(inputs_dir):
    """What the inputs say, checked against the plan (InputError / Refused on a difference): rule 1 PASS and the Fast
    margin; the four circuits at d = 21 and the numbers of mechanisms (session 5, part B); path 1 of each basis
    (kept[0].mechanisms, 21 distinct mechanisms, the exact path); the candidates (s7_core.load_candidates).
    Returns {'session1', 'd21' {basis: {...}}, 'paths' {basis: {'mechanisms', 'weight', 'edges'}}, 'candidates'
    [...], 'candidates_info'}."""
    j = lambda name: read_json(os.path.join(str(inputs_dir), name))
    out = {}
    cs = j(K.RULE1_FILE)
    m = (cs.get("margins") or {}).get("fast_d9_T9")
    if cs.get("rule1") != "PASS" or m is None or float(m) != float(K.MARGIN_FAST):
        raise InputError("%s: RULE 1 %r, margin %r (the plan's margin is %r)" % (K.RULE1_FILE, cs.get("rule1"), m, K.MARGIN_FAST))
    out["session1"] = {"rule1": cs.get("rule1"), "margin": float(m)}
    s21 = j(K.SUMMARY_5B_FILE)
    if int(s21.get("distance") or 0) != K.D or str(s21.get("weights_sha256")) != K.FAST_SHA256:
        raise InputError("%s is not the search of the Fast model at d' = %d" % (K.SUMMARY_5B_FILE, K.D))
    out["d21"] = {}
    for b in K.BASES:
        sb = (s21.get("bases") or {}).get(b) or {}
        if dict(sb.get("circuit_sha256") or {}) != K.CIRCUITS_D21[b] or int(sb.get("num_mechanisms") or -1) != K.N_MECH_D21[b] \
                or int(sb.get("num_detectors") or -1) != K.N_DET_D21:
            raise InputError("%s, basis %s: circuits %r, %r mechanisms, %r detectors; the code pins %r, %d and %d"
                             % (K.SUMMARY_5B_FILE, b, sb.get("circuit_sha256"), sb.get("num_mechanisms"),
                                sb.get("num_detectors"), K.CIRCUITS_D21[b], K.N_MECH_D21[b], K.N_DET_D21))
        out["d21"][b] = {"circuit_sha256": dict(sb["circuit_sha256"]), "num_mechanisms": int(sb["num_mechanisms"]),
                         "num_detectors": int(sb["num_detectors"])}
    out["d21"]["versions"] = s21.get("versions")
    out["paths"] = {}
    for b in K.BASES:
        pf = j(K.PATH_FILES[b])
        kept = (pf.get("kept") or [{}])[0]
        mechs = [int(x) for x in (kept.get("mechanisms") or [])]
        if len(mechs) != K.PATH_LEN or len(set(mechs)) != K.PATH_LEN or int(kept.get("order_found", -1)) != 0 \
                or min(mechs) < 0 or max(mechs) >= K.N_MECH_D21[b]:
            raise InputError("%s: kept[0] is not a path of %d distinct mechanisms of the model (%r)"
                             % (K.PATH_FILES[b], K.PATH_LEN, mechs))
        # plan section 1 (fourth text): "the pinned path file must say that path 1 is the exact minimum-weight path,
        # with its weight equal to the stored W_min (the argument of section 0 needs a minimum-weight path)"
        w_min = ((s21.get("path_finder") or {}).get(b) or {}).get("w_min")
        if pf.get("path_1_is_the_exact_path") is not True or kept.get("weight") is None or pf.get("w_min") is None \
                or float(kept["weight"]) != float(pf["w_min"]) or w_min is None or float(kept["weight"]) != float(w_min):
            raise InputError("%s: path 1 is not recorded as the exact minimum-weight path with its weight equal to the "
                             "stored W_min (path_1_is_the_exact_path %r; weight %r; W_min of the path file %r, of %s %r)"
                             % (K.PATH_FILES[b], pf.get("path_1_is_the_exact_path"), kept.get("weight"), pf.get("w_min"),
                                K.SUMMARY_5B_FILE, w_min))
        out["paths"][b] = {"mechanisms": mechs, "weight": float(kept["weight"]), "w_min": float(w_min),
                           "edges": [int(e) for e in (kept.get("edges") or [])],
                           "path_1_is_the_exact_path": True}
    out["candidates"], out["candidates_info"] = K.load_candidates(j(K.CANDIDATES_FILE))
    return out


def search_stub(said):
    """What s5b_rule4.States checks a state against (the 'bases' of a search's summary): the pinned circuits and
    numbers of mechanisms at d = 21.  No 'checks': rule 4 then makes the two-path check on every hit itself."""
    return {"bases": dict((b, {"circuit_sha256": dict(said["d21"][b]["circuit_sha256"]),
                               "num_mechanisms": int(said["d21"][b]["num_mechanisms"])}) for b in K.BASES),
            "source": "the pins of PLAN_SESION_7.md section 1 (%s)" % (K.SUMMARY_5B_FILE,)}


# ----------------------------------------------------------------------------
# the gate on the circuits and on path 1 (before any pass)
# ----------------------------------------------------------------------------

def describe_mechanism(st, m):
    """Where a mechanism lies: its detectors with their round, check type and position (circuit.detector_layout)."""
    lay = st.layout
    dets = []
    for k in st.ref.dets[int(m)]:
        k = int(k)
        dets.append({"detector": k, "round": int(lay["round"][k]), "type": "X" if int(lay["kind"][k]) == 0 else "Z",
                     "x": int(lay["x"][k]), "y": int(lay["y"][k]), "readout": bool(lay["readout"][k])})
    return {"mechanism": int(m), "probability": float(st.ref.prob[int(m)]),
            "flips_the_observable": bool(len(st.ref.obs[int(m)]) > 0), "detectors": dets}


def path_gate(st, path, path_len=K.PATH_LEN):
    """Plan section 1 on the STORED path 1 of one basis.  Returns the report; raises Defect when the path is not a
    chain of 21 mechanisms from boundary to boundary whose sum has an empty syndrome and flips the observable (two
    checks: s7_core.chain_check on the model's own lists, and circuit.symptom_xor).  path_len: 21 (another value
    only in the self-checks at a smaller distance)."""
    path = [int(m) for m in path]
    rep = K.chain_check([st.ref.dets[m] for m in path], [st.ref.obs[m] for m in path], int(path_len))
    dd, oo = circuit.symptom_xor(st.ref, path)
    rep["symptom_xor"] = {"events": int(dd.sum()), "observable_flip": int(oo[0])}
    if dd.any() or int(oo[0]) != 1:
        rep["ok"] = False
        rep["problems"].append("circuit.symptom_xor of the path gives %d events and observable flip %d"
                               % (int(dd.sum()), int(oo[0])))
    rep["mechanisms"] = path
    if not rep["ok"]:
        raise Defect("basis %s: the stored path 1 is not a chain of %d mechanisms from boundary to boundary whose sum has "
                     "an empty syndrome and flips the observable: %s (PLAN_SESION_7.md section 1: the session stops "
                     "before any pass)" % (st.basis, int(path_len), "; ".join(rep["problems"])))
    rep["where"] = [describe_mechanism(st, m) for m in path]
    rep["rounds"] = sorted(set(d["round"] for w in rep["where"] for d in w["detectors"]))
    # information only (review m12): where path 1 starts and ends -- the boundary edges at positions 0 and 20
    end = lambda w: "; ".join("%s check at (%d, %d), round %d" % (d["type"], d["x"], d["y"], d["round"])
                              for d in w["detectors"]) or "no detector"
    rep["ends (information)"] = {"position_0": end(rep["where"][0]), "position_%d" % (len(path) - 1,): end(rep["where"][-1])}
    return rep


def path_again(st, stored):
    """INFORMATION ONLY: path 1 computed again (the exact minimum-weight path of the plain Dijkstra on the matcher's
    graph at p = 0.006, each edge mapped to its undecomposed mechanism: session 6's procedure) and compared with the
    stored list.  Never raises: the plan defines the positions on the stored list, which is pinned."""
    t0 = time.time()
    try:
        g = sm.matcher_graph(st.matchers[st.ref_p], st.ndet)
        graph = sm.DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
        fm = S4.find_near_min_paths(graph, g["w"], 0, 1, 0, K5.A_PERTURBATION, K5.A_REL_TOL)
        weight, _order, walk = fm["kept"][0]
        km, _cnt = sm.map_paths_to_mechanisms([walk], g["keys"], st.key_to_mechs, st.probs[st.ref_p])
        found = [int(m) for m in km[0]] if km else None
        a = [int(m) for m in stored]
        if found is None:
            cmp_ = "the path computed again could not be mapped to mechanisms"
        elif found == a:
            cmp_ = "equal"
        elif found == a[::-1]:
            cmp_ = "the same mechanisms in the reverse order"
        elif sorted(found) == sorted(a):
            cmp_ = "the same mechanisms in another order"
        else:
            cmp_ = "a different set of mechanisms"
        return {"comparison": cmp_, "weight": float(weight), "mechanisms": found, "seconds": time.time() - t0,
                "meaning": "information only (the candidates are positions on the STORED list)"}
    except Exception as exc:
        return {"comparison": "could not be computed (%s: %s)" % (type(exc).__name__, str(exc)[:300]),
                "seconds": time.time() - t0, "meaning": "information only"}


def build_world(said, check_pins=True, d=K.D, T=K.T, recompute=True, paths=None, states=None):
    """The gate on the circuits (module docstring).  said: read_inputs().  Returns {'states': {basis: state}, 'paths':
    {basis: [mechanisms]}, 'report': {...}}.  Raises InputError (a pin differs) or Defect (path 1 is not a chain).
    check_pins=False, d, T, paths (their length is then the length asked of the chain), states (already built): for
    the self-checks, never in the session."""
    world = {"states": {}, "paths": {}, "report": {"distance": int(d), "rounds": int(T), "bases": {}}}
    for b in K.BASES:
        t0 = time.time()
        st = (states or {}).get(b) or S4.build_state(int(d), int(T), b, K.PS, K.REF_P)
        rep = {"circuit_sha256": dict(st.circuit_sha256), "num_mechanisms": int(st.n_mech), "num_detectors": int(st.ndet),
               "seconds_to_build": time.time() - t0}
        log("d=%d basis %s: %d detectors, %d mechanisms (%.1f s)" % (st.d, b, st.ndet, st.n_mech, time.time() - t0))
        if check_pins:
            want = said["d21"][b]
            if dict(st.circuit_sha256) != dict(want["circuit_sha256"]) or int(st.n_mech) != int(want["num_mechanisms"]):
                raise InputError("basis %s: circuits %r and %d mechanisms at d = %d; session 5, part B, recorded %r and "
                                 "%d: every mechanism index of the candidates would name another mechanism; the session "
                                 "stops before any pass (PLAN_SESION_7.md section 1)"
                                 % (b, st.circuit_sha256, st.n_mech, st.d, want["circuit_sha256"], want["num_mechanisms"]))
            rep["pins_hold"] = True
        path = [int(m) for m in ((paths or {}).get(b) if paths is not None else said["paths"][b]["mechanisms"])]
        # Defect when it is not the chain of the plan (21 mechanisms; the given length only in a self-check)
        rep["path_1"] = path_gate(st, path, K.PATH_LEN if paths is None else len(path))
        rep["path_1_computed_again (information)"] = path_again(st, path) if recompute else None
        log("basis %s: path 1 is a chain of %d mechanisms from boundary to boundary, empty syndrome, flips the "
            "observable; rounds of its detectors %s; it starts and ends at %s; computed again: %s"
            % (b, len(path), rep["path_1"]["rounds"], rep["path_1"]["ends (information)"],
               (rep["path_1_computed_again (information)"] or {}).get("comparison")))
        world["states"][b], world["paths"][b] = st, path
        world["report"]["bases"][b] = rep
    world["report"]["passed"] = True
    return world


# ----------------------------------------------------------------------------
# stop rule 2, the candidates
# ----------------------------------------------------------------------------

def zero_syndrome(net, world, ledger):
    """Stop rule 2 at the start: the zero syndrome through my copy in double precision at (d, T), one pass per basis,
    each counted IN THE LEDGER of rule 3 before it is made (use 'rule2_zero_syndrome'; plan section 3, third text:
    in session 6 these passes were counted apart).  Returns ({basis: record}, fires)."""
    out, fires = {}, False
    for b in K.BASES:
        st = world["states"][b]
        ledger.count(K.U_RULE2, 1)                                # on disk before the pass
        n_on, rec = C.zero_syndrome(net, st.d, b)
        out[b] = rec
        fires = fires or int(n_on) > 0
    return out, fires


def evaluate_batch(net, st, sets):
    """My copy in double precision on a list of sets (sorted tuples of mechanisms) and PyMatching at both p: the
    fields of search_multi.evaluate_sets (which is written for sets of 2 to 4), with search4.dets_obs4 for the
    symptoms.  Nothing is counted here: the caller counts every pass BEFORE calling."""
    dets, obs = S4.dets_obs4(st, [tuple(s) for s in sets], K.MAX_SIZE)
    o = pipeline.run_network(net, dets, st.d, st.T, st.basis, mode="f64", batch=len(sets))
    n_off, sym_w, res_w, score = sm.score_parts(st, dets, o["dec_packed"], o["residual"])
    N = len(sets)
    base = np.zeros((N, len(st.ps)), dtype=np.uint8)
    fin = np.zeros((N, len(st.ps)), dtype=np.uint8)
    for j, p in enumerate(st.ps):
        base[:, j] = pipeline.pm_decode(st.matchers[p], dets)
        fin[:, j] = o["pre_L"] ^ pipeline.pm_decode(st.matchers[p], o["residual"])
    return {"dets": dets, "obs": obs, "residual": o["residual"], "pre_L": o["pre_L"], "n_dec_on": o["n_dec_on"],
            "dec_packed": o["dec_packed"], "nvox": int(st.nvox),
            "margin": o["margin_dec"], "max_dec": o["max_dec"], "n_off": n_off, "sym_w": sym_w, "res_w": res_w,
            "score": score, "base": base, "fin": fin}


def result_record(c, members, ev, r, ps):
    """The stored result of one candidate (plan section 5; the brief's list): its identity, its members, its
    detection events, the residual events, the frame, the number of accepted proposals, the decision margin,
    PyMatching alone and the pipeline per p, hit per p."""
    obs = int(ev["obs"][r])
    per_p = {}
    for j, p in enumerate(ps):
        base, fin = int(ev["base"][r, j]), int(ev["fin"][r, j])
        per_p[K.pk(p)] = {"pymatching_alone": base, "pipeline": fin, "pymatching_alone_correct": base == obs,
                          "pipeline_f64_correct": fin == obs, "HIT": (fin != obs) and (base == obs),
                          "both_wrong": (fin != obs) and (base != obs)}
    hit = K.is_hit(per_p)
    return {"id": c["id"], "family": c["family"], "basis": c["basis"], "file_index": int(c["file_index"]),
            "record": int(c["record"]), "n_faults": int(c["n_faults"]), "positions": [int(x) for x in c["positions"]],
            "members": sorted(int(m) for m in members), "members_in_path_order": [int(m) for m in members],
            "prediction": c["prediction"], "source": c.get("source"),
            "obs": obs, "symptom_weight": int(ev["sym_w"][r]),
            "events_s": [int(x) for x in np.flatnonzero(ev["dets"][r])],
            "residual_weight": int(ev["res_w"][r]), "events_sp": [int(x) for x in np.flatnonzero(ev["residual"][r])],
            "pre_L": int(ev["pre_L"][r]), "n_accepted_proposals": int(ev["n_dec_on"][r]),
            "n_decisions_off_symptom": int(ev["n_off"][r]), "score_s": int(ev["score"][r]),
            "margin_f64": float(ev["margin"][r]), "largest_decision_logit": float(ev["max_dec"][r]),
            # the thresholded outputs of the network on this candidate (review m11): which proposals were accepted at
            # d = 21 can then be read later without another pass.  _util.pack_bits of the 4 x T x d x d voxels, as hex
            "dec_packed_hex": np.asarray(ev["dec_packed"][r], dtype=np.uint8).tobytes().hex(),
            "dec_packed_voxels": int(ev["nvox"]),
            "per_p": per_p, "hit": hit, "outcome": K.PREDICT_FAILS if hit else K.PREDICT_NOT,
            "prediction_holds": (K.PREDICT_FAILS if hit else K.PREDICT_NOT) == c["prediction"]}


def load_results(path):
    """{candidate id: result} of an earlier start of the step in the same folder ({} when the file is absent)."""
    if not os.path.isfile(path):
        return {}
    return dict((str(r["id"]), r) for r in (read_json(path).get("results") or []))


def write_outputs(out_dir, candidates, results, complete, extra=None):
    """s7_candidates_results.json (every evaluated candidate, in the order of the file), s7_candidates.csv, and
    s7_hits.json (the hits in the order of rule 4: number of faults, basis X then Z, order of the file)."""
    os.makedirs(out_dir, exist_ok=True)
    done = [results[c["id"]] for c in candidates if c["id"] in results]
    hits = K.rule4_order([K.hit_record(r) for r in done if r["hit"]])
    doc = {"plan": K.PLAN_NAME, "plan_sha256": K.PLAN7_SHA256, "candidates_file_sha256": K.INPUT_FILES[K.CANDIDATES_FILE],
           "distance": K.D, "rounds": K.T, "ps": list(K.PS), "n_candidates": len(candidates), "n_evaluated": len(done),
           "complete": bool(complete and len(done) == len(candidates)), "n_hits": len(hits),
           "precision": "double precision (pipeline.run_network, mode f64); one pass per candidate; no single-precision "
                        "screen", "results": done}
    doc.update(extra or {})
    write_json(os.path.join(out_dir, K.RESULTS_FILE), doc)
    write_json(os.path.join(out_dir, K.HITS_FILE),
               {"plan_sha256": K.PLAN7_SHA256, "candidates_file_sha256": K.INPUT_FILES[K.CANDIDATES_FILE],
                "distance": K.D, "complete": doc["complete"], "n_hits": len(hits),
                "order_text": "number of faults, basis X then Z, order of the file (PLAN_SESION_7.md section 4)",
                "order": [K.hit_id(K.D, h) for h in hits], "hits": hits})
    head = ["id", "family", "basis", "file_index", "n_faults", "positions_on_path_1", "members", "prediction", "outcome",
            "prediction_holds", "obs", "detection_events", "residual_events", "frame_pre_L", "accepted_proposals",
            "decision_margin_f64"]
    for q in K.PS_KEYS:
        head += ["pymatching_alone_ok_p" + q, "pipeline_ok_p" + q, "hit_p" + q]
    tmp = os.path.join(out_dir, K.CSV_FILE + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in done:
            row = [r["id"], r["family"], r["basis"], r["file_index"], r["n_faults"], " ".join(str(x) for x in r["positions"]),
                   " ".join(str(x) for x in r["members"]), r["prediction"], r["outcome"], int(r["prediction_holds"]),
                   r["obs"], r["symptom_weight"], r["residual_weight"], r["pre_L"], r["n_accepted_proposals"],
                   "%.9g" % (r["margin_f64"],)]
            for q in K.PS_KEYS:
                row += [int(r["per_p"][q]["pymatching_alone_correct"]), int(r["per_p"][q]["pipeline_f64_correct"]),
                        int(r["per_p"][q]["HIT"])]
            w.writerow(row)
    os.replace(tmp, os.path.join(out_dir, K.CSV_FILE))
    return doc, hits


def evaluate(net, world, candidates, ledger, out_dir, clock=None, batch=BATCH, extra=None):
    """The candidates, basis X then Z, inside a basis in the order of the file, `batch` at a time.  Every pass is
    counted in the ledger (use 'candidates_f64') BEFORE it is made; a candidate already in the results file of this
    folder with the same members is NOT evaluated again (evaluated once).  The results are written after every batch.
    Returns (complete, results {id: record}, why it stopped or None).  C.Stop (a signal, the time limit) is caught:
    what was evaluated is written and complete is False."""
    path = os.path.join(out_dir, K.RESULTS_FILE)
    results = load_results(path)
    why = None
    t0 = time.time()
    try:
        for b in K.BASES:
            st = world["states"][b]
            todo = []
            for c in candidates:
                if c["basis"] != b:
                    continue
                members = K.members_of(world["paths"][b], c["positions"])
                old = results.get(c["id"])
                if old is not None and [int(m) for m in old.get("members") or []] == sorted(members):
                    continue
                todo.append((c, members))
            for s in range(0, len(todo), int(batch)):
                part = todo[s:s + int(batch)]
                if clock is not None:
                    clock.check()
                ledger.count(K.U_CAND, len(part))                 # on disk before the passes
                ev = evaluate_batch(net, st, [tuple(sorted(m)) for _c, m in part])
                for r, (c, members) in enumerate(part):
                    if int(ev["sym_w"][r]) < 1:
                        raise Defect("candidate %s has an empty syndrome: it is not a set of faults of the plan" % (c["id"],))
                    results[c["id"]] = result_record(c, members, ev, r, st.ps)
                write_outputs(out_dir, candidates, results, False, extra)
            log("basis %s: %d candidates evaluated in this start (%.0f s since the start of the step)"
                % (b, len(todo), time.time() - t0))
    except C.Stop as exc:
        why = "stopped by a %s: %s" % (exc.kind, exc.reason)
    complete = why is None and all(c["id"] in results for c in candidates)
    write_outputs(out_dir, candidates, results, complete, dict(extra or {}, stopped=why, seconds=time.time() - t0))
    return complete, results, why
