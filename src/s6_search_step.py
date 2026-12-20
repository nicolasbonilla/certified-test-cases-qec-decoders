#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_search_step.py -- the steps of session 6 around its candidate machinery (PLAN_SESION_6.md sections 0, 3 and 7,
third text of 2026-11-22, written before anything of it ran): the inputs of plan section 0, the port check of 100
inputs per basis, the whole search step (search6.Search6 for the families; then the hit files, the list of section 4,
every candidate in the small results, the checks after the families, the reports).

THIS FILE IS NOT IN THE FINGERPRINT OF A RESUMED SEARCH (plan section 7 a): it holds the port check, the checks after
the search and the reports, not what produces or evaluates a candidate (search6.py, s6_families.py).  A later start
with a correction here reads the stored candidates and hits and screens nothing (plan section 7 b).
Nothing from NVIDIA is imported.  The network must be the Fast weights (SHA-256 pinned).

  check_inputs(dir), read_inputs(dir)   the five pinned inputs: their SHA-256 and what they must say (rule 1 PASS and
                                        the margin; the prior 132,857 + 312,935 = 445,792; the four circuits and the
                                        numbers of mechanisms at d' = 17; path 1 of each basis and its weight)
  open_ledger(cfg, sha)                 the ledger of rule 3 of this run (s6_ledger.py), with the guards across runs
  port_check6(...)                      plan section 3: 30 shots at each p, 20 subsets of five to eight mechanisms of
                                        path 1 (five of each size), 19 symptoms of five to eight random mechanisms
                                        and the zero syndrome, per basis; both passes of every input counted BEFORE
                                        they are made; a start that screens nothing makes none (plan section 7 c)
  run_search6(net, screen, cfg)         the search step -> (exit code, summary).  Exit codes as sessions 4 and 5:
                                        0 ended, no hit; 8 hits; 6 not finished (time limit, signal, or a start that
                                        screens nothing while families are left); 4 stop rule 2; 15 the screen
                                        disagrees; 5 a defect of a check (path 1, the checks after the families, the
                                        two paths); 2 refused; 1 another error
Outputs of the search step in cfg['out']: <tag>_summary.json, <tag>_SUMMARY.txt, <tag>_hits.json, <tag>_list.json,
<tag>_candidates.csv (EVERY candidate), <tag>_samples.json (the indices drawn), <tag>_pm_fail.json,
<tag>_path1.json, <tag>_hits_for_nvidia.npz/.json (only with hits), <tag>_checkpoint.npz,
<tag>_<B>_decisions.<run>.bin, <tag>_SCREEN_DISAGREES.json or <tag>_DEFECT.json.
"""
from __future__ import annotations

import collections
import csv
import json
import os
import time
import traceback

import search6 as S6          # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before anything initialises cuBLAS
import numpy as np

import encode
import model
import s3_common as C
import s5b_core as K5
import s6_core as K
import s6_families as F
import s6_ledger as L
import screen_torch
import search4 as S4
import search5 as S5
from _util import log, package_versions, read_json, sha256_file

InputError = C.InputError
Defect = S4.Defect
Refused = K.Refused
pk = K.pk
_now = S4._now
write_json = K.write_json_strict


# ----------------------------------------------------------------------------
# the inputs of plan section 0
# ----------------------------------------------------------------------------

def check_inputs(inputs_dir):
    """{name: sha256} of the five pinned inputs; InputError when one is missing or is not the pinned file."""
    out = {}
    for name, want in sorted(K.INPUT_FILES.items()):
        path = os.path.join(str(inputs_dir), name)
        if not os.path.isfile(path):
            raise InputError("%s is missing (the code dataset must carry %s/, PLAN_SESION_6.md section 0)"
                             % (path, K.INPUTS_DIR_NAME))
        got = sha256_file(path)
        if got != want:
            raise InputError("%s has SHA-256 %s, not %s (the file an earlier session wrote on Kaggle)" % (path, got, want))
        out[name] = got
    return out


def read_inputs(inputs_dir):
    """What the five inputs say, checked against the numbers of the plan (InputError on a difference): rule 1 PASS
    and the Fast margin (session 1); the prior of rule 3 (session 5, part B: 132,857 + 312,935 = 445,792, these
    weights, the cap); the SHA-256 of the four circuits at d' = 17, the numbers of mechanisms and W_min (session 5,
    part B); path 1 of each basis (kept[0] of the two path files), its weight and its edges."""
    j = lambda name: read_json(os.path.join(str(inputs_dir), name))
    out = {}
    cs = j("compare_fast_d9_summary.json")
    m = (cs.get("margins") or {}).get("fast_d9_T9")
    if cs.get("rule1") != "PASS" or m is None or float(m) != float(K.MARGIN_FAST):
        raise InputError("compare_fast_d9_summary.json: RULE 1 %r, margin %r (the plan's margin is %r)"
                         % (cs.get("rule1"), m, K.MARGIN_FAST))
    out["session1"] = {"rule1": cs.get("rule1"), "margin": float(m)}
    led = j("s5b_rule3_ledger_fast.json")
    p_old, started = int(led.get("prior_evaluations", -1)), int(led.get("evaluations_started", -1))
    if p_old != K.S3_FAST_TOTAL + K.PART_A_COUNTED or started != K.PART_B_COUNTED or p_old + started != K.PRIOR_S6 \
            or int(led.get("cap", -1)) != K.RULE3_CAP or str(led.get("weights_sha256")) != K.FAST_SHA256:
        raise InputError("s5b_rule3_ledger_fast.json does not give the prior of rule 3 of the plan (132,857 + 312,935 = "
                         "445,792 passes of the Fast weights under the cap 500,000): prior %r, started %r, cap %r, "
                         "weights %r" % (led.get("prior_evaluations"), led.get("evaluations_started"), led.get("cap"),
                                         led.get("weights_sha256")))
    out["ledger_5b"] = {"prior_evaluations": p_old, "evaluations_started": started, "total": p_old + started}
    s17 = j("s5b_fast_d17_summary.json")
    out["d17"] = {}
    for b in K.BASES:
        sb = (s17.get("bases") or {}).get(b) or {}
        w = ((s17.get("path_finder") or {}).get(b) or {}).get("w_min")
        if dict(sb.get("circuit_sha256") or {}) != K.CIRCUITS_D17[b] or int(sb.get("num_mechanisms") or -1) != K.N_MECH_D17[b] \
                or w is None or float(w) != float(K.PATH1_WEIGHT[b]):
            raise InputError("s5b_fast_d17_summary.json, basis %s: circuits %r, %r mechanisms, W_min %r; the code pins %r, "
                             "%d and %r" % (b, sb.get("circuit_sha256"), sb.get("num_mechanisms"), w, K.CIRCUITS_D17[b],
                                            K.N_MECH_D17[b], K.PATH1_WEIGHT[b]))
        out["d17"][b] = {"circuit_sha256": sb.get("circuit_sha256"), "num_mechanisms": sb.get("num_mechanisms"),
                         "num_detectors": sb.get("num_detectors"), "w_min": float(w)}
    if int(s17.get("distance") or 0) != K.D or str(s17.get("weights_sha256")) != K.FAST_SHA256:
        raise InputError("s5b_fast_d17_summary.json is not the search of the Fast model at d' = 17")
    out["d17"]["versions"] = s17.get("versions")
    out["paths"] = {}
    for b in K.BASES:
        pf = j(K.PATH_FILES[b])
        kept = (pf.get("kept") or [{}])[0]
        mechs = [int(x) for x in (kept.get("mechanisms") or [])]
        if mechs != list(K.PATH1[b]) or float(kept.get("weight", -1.0)) != float(K.PATH1_WEIGHT[b]) \
                or not pf.get("path_1_is_the_exact_path") or int(kept.get("order_found", -1)) != 0:
            raise InputError("%s: kept[0] is not path 1 of the plan (mechanisms %r, weight %r; the plan: %r, %r)"
                             % (K.PATH_FILES[b], mechs, kept.get("weight"), list(K.PATH1[b]), K.PATH1_WEIGHT[b]))
        out["paths"][b] = {"mechanisms": mechs, "weight": float(kept["weight"]),
                           "edges": [int(e) for e in (kept.get("edges") or [])]}
    return out


def load_inputs(cfg, weights_sha):
    """The pinned inputs (plan section 0).  With check_pins: the weights must be the Fast model's, the five files
    must be the pinned ones and say what the plan says; the stored edges of path 1 are passed to the comparison
    (information).  Raises InputError."""
    out = {"input_sha256": {}, "inputs": None}
    if cfg["check_pins"] and str(weights_sha) != K.FAST_SHA256:
        raise InputError("the weights have SHA-256 %s, not the Fast model's %s: session 6 evaluates the Fast model only"
                         % (weights_sha, K.FAST_SHA256))
    idir = cfg.get("inputs_dir")
    if idir:
        if cfg["check_pins"]:
            out["input_sha256"] = check_inputs(idir)
            out["inputs"] = read_inputs(idir)
            cfg.setdefault("extra", {})["stored_path_edges"] = dict((b, out["inputs"]["paths"][b]["edges"])
                                                                   for b in K.BASES)
    elif cfg["check_pins"]:
        raise InputError("no inputs: %s/ (inputs_dir) must be given (PLAN_SESION_6.md section 0)" % (K.INPUTS_DIR_NAME,))
    return out


def open_ledger(cfg, weights_sha):
    """(Ledger6, prior info) of session 6 for this run: the prior 445,792 plus the earlier runs of session 6, with
    every guard across runs (s6_ledger.read_prior), then the ledger file cfg['ledger_path']."""
    return L.open_ledger(cfg["ledger_path"], weights_sha, prior_dir=cfg.get("prior_dir"),
                         declared_runs=cfg.get("earlier_runs"), table=cfg["ledger_table"])


# ----------------------------------------------------------------------------
# the port check (plan section 3)
# ----------------------------------------------------------------------------

def port_check_size(cfg):
    """Inputs per basis: 30 + 30 shots, 5 path subsets of each size, 19 random sets, the zero syndrome (100)."""
    n_sizes = int(cfg["max_size"]) - int(cfg["min_size"]) + 1
    return (2 * int(cfg["port_check_shots"]) + n_sizes * int(cfg["port_check_path_subsets_per_size"])
            + int(cfg["port_check_random_sets"]) + 1)


def port_check_inputs6(st, path, cfg, basis):
    """The inputs of one basis (plan section 3), with ONE generator numpy default_rng(seed) (20266051 X, 20266052 Z),
    in this order:
      30 shots sampled from the circuit at p = 0.006 and 30 at p = 0.003 (Stim's detector sampler, seeds
          10 seed + 1 and 10 seed + 2, as sessions 4 and 5);
      20 subsets of five to eight mechanisms of path 1, five of each size: for k = 5, 6, 7, 8 in this order,
          rng.choice(C(17, k), size=5, replace=False) indices of the list of the subsets of size k;
      19 symptoms of five to eight random mechanisms of the model: the size rng.integers(5, 9), then the members
          rng.choice(number of mechanisms, size, replace=False);
      the zero syndrome.
    These inputs are not candidates and are not stored as such.  Returns (dets (N, ndet) uint8, kinds [str])."""
    seed = int(cfg["port_check_seeds"][basis])
    rng = np.random.default_rng(seed)
    lo, hi = int(cfg["min_size"]), int(cfg["max_size"])
    shots = int(cfg["port_check_shots"])
    parts, kinds = [], []
    for j, p in enumerate(st.ps):
        dd, _oo = st.circuits[p].compile_detector_sampler(seed=10 * seed + j + 1).sample(shots, separate_observables=True)
        parts.append(np.asarray(dd, dtype=np.uint8).reshape(shots, st.ndet))
        kinds += ["shot p=%g" % (p,)] * shots
    sets, set_kinds = [], []
    per = int(cfg["port_check_path_subsets_per_size"])
    for k in range(lo, hi + 1):
        table = F.subset_table(path, k)
        if per > len(table):
            raise ValueError("the port check asks for %d subsets of size %d of a path that has %d" % (per, k, len(table)))
        for i in rng.choice(len(table), size=per, replace=False):
            sets.append(F.canonical(table[int(i)]))
            set_kinds.append("path subset of %d" % (k,))
    for _ in range(int(cfg["port_check_random_sets"])):
        k = min(int(rng.integers(lo, hi + 1)), st.n_mech)
        sets.append(tuple(sorted(int(v) for v in rng.choice(st.n_mech, size=k, replace=False))))
        set_kinds.append("random set of %d" % (k,))
    if sets:
        dd, _oo = S4.dets_obs4(st, sets, hi)
        parts.append(dd)
        kinds += set_kinds
    parts.append(np.zeros((1, st.ndet), dtype=np.uint8))
    kinds.append("zero syndrome")
    return np.concatenate(parts, axis=0), kinds


def _kind_group(kind):
    return kind.split(" of ")[0] if (kind.startswith("path subset") or kind.startswith("random set")) else kind


def port_check6(net, screen, ledger, world, cfg, fp_data=None, out_path=None):
    """The port check of this start (plan section 3): the port against my copy on 100 inputs per basis, with the
    limits of the search (Delta_near <= 1e-3, Delta_all <= 0.01, no decision that differs while its screen logit is
    outside the Fast margin, no screen logit that is not finite).  Both passes of every input are counted in the
    ledger BEFORE they are made.  Refused (s6_core.Refused, nothing counted) when the ledger does not leave room for
    the whole check.  Returns the report (also written to out_path: the record that the search of this start asks
    for, search6.Search6.port_check_made)."""
    d = int(cfg["d"])
    margin = float(cfg["margin"])
    bases = [b for b in cfg["bases"] if b in world.states]
    need = 2 * port_check_size(cfg) * len(bases)
    if ledger.allowance() < need:
        raise Refused("the ledger of rule 3 leaves %d passes to the rows of the port check and of the search; the port "
                      "check needs %d: it is not made, and a start that makes no port check screens nothing "
                      "(PLAN_SESION_6.md section 7 c, d)" % (ledger.allowance(), need))
    report = {"plan": "PLAN_SESION_6.md section 3, the port check at d' = %d" % (d,), "distance": d, "passed": True,
              "margin": margin, "limits": {"delta_near": float(cfg["delta_near_limit"]),
                                           "delta_all": float(cfg["delta_all_limit"]), "near": float(cfg["near_threshold"])},
              "screen": screen.info(), "bases": {}, "started_utc": _now(), "fingerprint_data": fp_data,
              "start_id": cfg.get("start_id"), "inputs_per_basis": port_check_size(cfg)}
    for basis in bases:
        st = world.states[basis]
        t0 = time.time()
        dets, kinds = port_check_inputs6(st, world.path1[basis], cfg, basis)
        x = encode.encode(dets, st.d, st.T, basis)
        ledger.count(K.U_PC_SCREEN, len(dets))
        l32 = screen.logits(x)
        t1 = time.time()
        ledger.count(K.U_PC_F64, len(dets))
        l64 = model.forward_batched(net, x, mode="f64")
        dm = st.decmask.reshape(-1)
        nonfinite = int((~np.isfinite(np.asarray(l32))).sum())
        cmp = screen_torch.compare_logits(l32, l64, dm, margin, float(cfg["near_threshold"]))
        bad = screen_torch.violations(cmp, float(cfg["delta_near_limit"]), float(cfg["delta_all_limit"]))
        b = {"inputs": int(len(dets)), "seed": int(cfg["port_check_seeds"][basis]), "circuit_sha256": st.circuit_sha256,
             "num_mechanisms": st.n_mech, "delta_near": screen_torch.delta_summary(cmp["delta_near"]),
             "delta_all": screen_torch.delta_summary(cmp["delta_all"]),
             "decisions_differing_outside_the_margin": int(cmp["flips_outside"].sum()),
             "decisions_differing_inside_the_margin": int(cmp["flips_inside"].sum()),
             "inputs_with_a_screen_decision_inside_the_margin": int(cmp["in_margin32"].sum()),
             "non_finite_screen_logits": nonfinite, "inputs_violating_a_limit": int(bad.sum()),
             "kinds": dict(collections.Counter(_kind_group(k) for k in kinds)),
             "seconds_screen": t1 - t0, "seconds_my_copy": time.time() - t1,
             "violations": [{"input": int(i), "kind": kinds[int(i)], "delta_near": float(cmp["delta_near"][i]),
                             "delta_all": float(cmp["delta_all"][i]), "flips_outside": int(cmp["flips_outside"][i]),
                             "first_differences": screen_torch.first_differences(
                                 np.asarray(l32)[int(i)], l64[int(i)], dm, margin, (4, st.T, st.d, st.d))}
                            for i in np.flatnonzero(bad)[:20]]}
        zero = len(kinds) - 1
        b["zero_syndrome_decisions_on"] = {"screen": int((np.asarray(l32).reshape(len(kinds), -1)[zero][dm] >= 0).sum()),
                                           "my_copy_f64": int((l64.reshape(len(kinds), -1)[zero][dm] >= 0).sum())}
        report["bases"][basis] = b
        if bad.any() or nonfinite > 0:
            report["passed"] = False
        log("port check d'=%d basis %s: %d inputs; largest Delta_near %s, Delta_all %s; %d inputs violate a limit; %d "
            "screen logits not finite" % (d, basis, len(dets), b["delta_near"]["largest"], b["delta_all"]["largest"],
                                          int(bad.sum()), nonfinite))
    report["limits_passed"] = bool(report["passed"])
    report["zero_syndrome_gives_a_correction"] = any(
        int(v["zero_syndrome_decisions_on"]["screen"]) > 0 or int(v["zero_syndrome_decisions_on"]["my_copy_f64"]) > 0
        for v in report["bases"].values())
    if report["zero_syndrome_gives_a_correction"]:
        report["passed"] = False                     # stop rule 2 (the caller stops the session): never a passed check
    report["finished_utc"] = _now()
    report["statement"] = "the screen's soundness rests on measured differences, not on a proof"
    if out_path:
        write_json(out_path, report)
    return report


# ----------------------------------------------------------------------------
# reports of the search
# ----------------------------------------------------------------------------

def _opt(v):
    return None if int(v) < 0 else int(v)


def hit_records6(search):
    """{basis: [record of every hit (in double precision), in evaluation order]}: members, family, where it lies on
    path 1, the index of its subset, per p, margin, flags, Delta; for R7 the A8 hit it comes from."""
    out = {}
    for b in search.bases:
        s = search.stores[b]
        st = search.states[b]
        fl = search.flags_of(b)
        path = search.path1[b]
        lst = []
        for r in np.flatnonzero(fl["hit"]):
            r = int(r)
            key = s.key(r)
            item = {"distance": int(search.d), "basis": b, "record": r, "family": S6.FAM_NAME[int(s.family[r])],
                    "members": list(key), "n_faults": len(key), "positions_on_path_1": list(F.positions_of(path, key)),
                    "subset_index": int(s.subset_index[r]), "draw": _opt(s.draw[r]), "parent_record": _opt(s.parent[r]),
                    "removed": _opt(s.removed[r]), "symptom_weight": int(s.sym_w[r]), "obs": int(s.obs[r]),
                    "residual_weight": int(s.res_w[r]), "pre_L": int(s.pre_L[r]), "score_s": int(s.score[r]),
                    "margin_f64": float(s.margin[r]), "reevaluated": bool(s.flags[r] & S6.FLAG_REEVALUATED),
                    "delta_near": float(s.delta_near[r]), "delta_all": float(s.delta_all[r]),
                    "per_p": dict((pk(p), {"pymatching_alone_correct": bool(fl["base_ok"][r, j]),
                                           "pipeline_f64_correct": bool(fl["ok"][r, j]), "HIT": bool(fl["hit_p"][r, j])})
                                  for j, p in enumerate(st.ps))}
            lst.append(item)
        out[b] = lst
    return out


def pm_fail_records6(search):
    """Plan section 3: EVERY candidate on which PyMatching alone fails at some p -- both fail, or PyMatching alone
    fails and the pipeline is right -- with its members.  The pipeline's outcome comes from double precision when the
    candidate was re-evaluated and from the screen otherwise (said per record)."""
    out = {}
    for b in search.bases:
        s = search.stores[b]
        st = search.states[b]
        fl = search.flags_of(b)
        lst = []
        for r in np.flatnonzero(fl["pm_fail"]):
            r = int(r)
            ree = bool(s.flags[r] & S6.FLAG_REEVALUATED)
            lst.append({"distance": int(search.d), "basis": b, "record": r, "family": S6.FAM_NAME[int(s.family[r])],
                        "members": list(s.key(r)), "n_faults": len(s.key(r)), "symptom_weight": int(s.sym_w[r]),
                        "obs": int(s.obs[r]), "residual_weight": int(s.res_w[r]), "margin": float(s.margin[r]),
                        "pipeline_outcome_from": "double precision" if ree else "the 32-bit screen (not re-evaluated)",
                        "per_p": dict((pk(p), {"pymatching_alone_correct": bool(fl["base_ok"][r, j]),
                                               "pipeline_correct": bool(fl["ok"][r, j]),
                                               "both_fail": bool(fl["both_p"][r, j])})
                                      for j, p in enumerate(st.ps))})
        out[b] = lst
    return out


def _why(flags):
    """The first cause, in the plan's priority, for which a candidate asked for double precision; '' for none."""
    if flags & S6.FLAG_SCREEN_HIT:
        return K.CAUSE_SCREEN_HIT
    if flags & S6.FLAG_SCREEN_IN_MARGIN:
        return K.CAUSE_IN_MARGIN
    if flags & S6.FLAG_SAMPLE:
        return K.CAUSE_SAMPLE
    return ""


def write_candidates_csv(search, path):
    """Plan section 3: the small results hold EVERY candidate -- basis, family, members, size, the index of its
    subset, the outcome of the pipeline and of PyMatching alone at each p, the score s, the smallest |logit| of a
    decision and its precision, and whether it was re-evaluated and why.  One row per candidate, in evaluation order
    (basis X then Z; inside a basis the record)."""
    ps0 = search.states[search.bases[0]].ps
    head = ["basis", "record", "family", "size", "members", "positions_on_path_1", "subset_index", "draw",
            "parent_record", "removed", "obs", "symptom_weight", "residual_weight", "n_decisions_on",
            "n_decisions_off_symptom", "pre_L", "score_s", "smallest_abs_logit_of_a_decision", "its_precision",
            "screen_smallest_abs_logit", "reevaluated", "why", "screen_hit", "screen_decision_inside_the_margin",
            "sample_1_percent", "screened_not_reevaluated", "batch_not_completed", "delta_near", "delta_all"]
    for p in ps0:
        head += ["pm_alone_ok_p%g" % (p,), "pipeline_ok_p%g" % (p,), "screen_pipeline_ok_p%g" % (p,), "hit_p%g" % (p,)]
    head += ["hit", "both_fail", "pymatching_alone_fails"]
    n_rows = 0
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(head)
        for b in search.bases:
            s = search.stores[b]
            fl = search.flags_of(b)
            pth = search.path1[b]
            where = dict((int(m), i) for i, m in enumerate(pth))
            for r in range(s.n):
                key = s.key(r)
                f = int(s.flags[r])
                ree = bool(f & S6.FLAG_REEVALUATED)
                o = int(s.obs[r])
                row = [b, r, S6.FAM_NAME[int(s.family[r])], len(key), " ".join(str(m) for m in key),
                       " ".join(str(v) for v in sorted(where.get(int(m), -1) for m in key)), int(s.subset_index[r]),
                       "" if s.draw[r] < 0 else int(s.draw[r]), "" if s.parent[r] < 0 else int(s.parent[r]),
                       "" if s.removed[r] < 0 else int(s.removed[r]), o, int(s.sym_w[r]), int(s.res_w[r]),
                       int(s.n_dec_on[r]), int(s.n_off[r]), int(s.pre_L[r]), int(s.score[r]),
                       "%.9g" % (float(s.margin[r]),), "double precision" if ree else "the 32-bit screen",
                       "%.9g" % (float(s.screen_margin[r]),), int(ree), _why(f), int(bool(f & S6.FLAG_SCREEN_HIT)),
                       int(bool(f & S6.FLAG_SCREEN_IN_MARGIN)), int(bool(f & S6.FLAG_SAMPLE)),
                       int(bool(f & S6.FLAG_NOT_REEVALUATED)), int(bool(f & S6.FLAG_INCOMPLETE_BATCH)),
                       "" if not ree else "%.6g" % (float(s.delta_near[r]),),
                       "" if not ree else "%.6g" % (float(s.delta_all[r]),)]
                for j in range(len(ps0)):
                    row += [int(fl["base_ok"][r, j]), int(fl["ok"][r, j]), int(int(s.screen_fin[r, j]) == o),
                            int(fl["hit_p"][r, j])]
                row += [int(fl["hit"][r]), int(fl["both"][r]), int(fl["pm_fail"][r])]
                w.writerow(row)
                n_rows += 1
    os.replace(tmp, path)
    return n_rows


def write_list_for_nvidia6(search, lists):
    """The syndromes of the hits of the LIST for reference_dump.py --shots-file --no-zero-row and confirm_hits.py
    (session 4's format): hit rows ONLY; every basis with hits has n_rows = max(256, hits of a basis) rows (row r is
    hit r mod k, the hits in the order of the list of that basis).  Returns the meta dict, or None without hits."""
    cfg = search.cfg
    bases = [b for b in search.bases if lists.get(b)]
    if not bases:
        return None
    _b, n_rows, passes = K.nvidia_rows(dict((b, len(lists[b])) for b in bases), int(cfg["nvidia_min_rows"]), len(cfg["ps"]))
    arrays = {"bases": np.array(bases)}
    meta = {"bases": bases, "n_rows": n_rows, "model": "fast", "distance": int(cfg["d"]), "rounds": int(cfg["T"]),
            "hits_per_basis": {}, "hits_sent_per_basis": {}, "truncated": {}, "rows": {},
            "ledger_passes_to_reserve": passes,
            "note": "hit rows only (no zero syndrome, no calibration row); row r of a basis is hit r mod k of the list "
                    "of that basis (PLAN_SESION_6.md section 4: the first %d hits by number of faults, then record); "
                    "'record' is the hit's record in the search; 'truncated' is always false here: the hits beyond the "
                    "list are not on the list and are counted in <tag>_list.json" % (int(cfg["list_limit"]),)}
    for b in bases:
        st = search.states[b]
        recs = [int(h["record"]) for h in lists[b]]
        sets = [tuple(h["members"]) for h in lists[b]]
        dets, obs = S4.dets_obs4(st, sets, int(cfg["max_size"]))
        idx = np.arange(n_rows) % len(sets)
        arrays["dets_" + b] = np.ascontiguousarray(dets[idx])
        arrays["obs_" + b] = np.ascontiguousarray(obs[idx].reshape(-1, 1))
        arrays["row_record_" + b] = np.asarray(recs, dtype=np.int64)[idx]
        meta["hits_per_basis"][b] = len(sets)
        meta["hits_sent_per_basis"][b] = len(sets)
        meta["truncated"][b] = False
        meta["rows"][b] = [{"record": int(h["record"]), "members": list(h["members"]), "family": h["family"]}
                           for h in lists[b]]
    path = os.path.join(search.out, "%s_hits_for_nvidia.npz" % (search.tag,))
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)
    meta["file"] = os.path.basename(path)
    meta["file_sha256"] = sha256_file(path)
    write_json(os.path.join(search.out, "%s_hits_for_nvidia.json" % (search.tag,)), meta)
    return dict((k, meta[k]) for k in ("file", "file_sha256", "bases", "n_rows", "hits_per_basis", "ledger_passes_to_reserve"))


def family_report6(search, basis, fl):
    """Plan section 5 for one basis: per family the candidates, the hits at either p and at each p, the candidates on
    which PyMatching alone fails and on which both fail, the screen hits that were not re-evaluated, the candidates
    in completed batches and the hit fraction over them, the Delta statistics; for a sample the largest number K of
    failing subsets that a sample without a hit leaves possible at 95 % and the exact interval for a complete
    sample."""
    cfg = search.cfg
    s = search.stores[basis]
    st = search.states[basis]
    n = s.n
    comp = fl["complete_batch"]
    out = {}
    for f in search.families:
        m = s.family[:n] == S6.FAM_CODE[f]
        fs = search.fstate[f][basis]
        kind, size = cfg["kinds"][f], int(cfg["sizes"][f])
        pop = F.comb(len(search.path1[basis]), size)
        planned = search.budget_of(f, basis)
        ev, hits = int(m.sum()), int((fl["hit"] & m).sum())
        den = int((m & comp).sum())
        num = int((m & comp & fl["hit"]).sum())
        r = {"size": size, "kind": kind, "population": pop, "planned": planned, "evaluated": ev,
             "ended": bool(fs.get("done")), "end": fs.get("end"), "stats": fs.get("stats"),
             "hits": hits, "hits_p": dict((pk(p), int((fl["hit_p"][:, j] & m).sum())) for j, p in enumerate(st.ps)),
             "in_completed_batches": den,
             "hit_fraction_over_completed_batches": {"hits": num, "candidates": den,
                                                     "fraction": (float(num) / den) if den else None},
             "reevaluated": int((fl["reevaluated"] & m).sum()),
             "screened_not_reevaluated": int((((s.flags[:n] & S6.FLAG_NOT_REEVALUATED) > 0) & m).sum()),
             "screen_hits_not_reevaluated": int((fl["screen_hit_not_reevaluated"] & m).sum()),
             "pymatching_alone_fails": int((fl["pm_fail"] & m).sum()), "both_fail": int((fl["both"] & m).sum()),
             "inside_margin": int(((s.margin[:n] <= float(cfg["margin"])) & m).sum()),
             "delta_near": screen_torch.delta_summary(s.delta_near[:n][m]),
             "delta_all": screen_torch.delta_summary(s.delta_all[:n][m]), "k_null": None, "interval": None,
             "seed": None if kind != "sample" else int(cfg["sample_seeds"][f][basis])}
        if kind == "sample" and ev > 0:
            complete = bool(fs.get("done")) and ev == planned
            r["complete_sample"] = complete
            if complete:
                # a uniform sample without replacement of ev of the pop subsets (plan section 5): exact numbers.  A
                # sample without a hit is given with the number K and NO interval (third text: the two would be two
                # different bounds both called 95 %; reports/36, m2); a sample with hits, with its exact interval
                if hits == 0:
                    r["k_null"] = K.largest_k_null(pop, ev)
                else:
                    r["interval"] = list(K.hypergeom_interval(pop, ev, hits))
            else:
                r["note"] = "the sample was cut: it is given without an interval (plan section 5)"
        out[f] = r
    return out


def fill_summary6(search, summary, stop_reason):
    cfg = search.cfg
    all_ended = all(search.fstate[f][b].get("done") for f in search.families for b in search.bases)
    ended = all_ended or bool(search.allowance_ended)
    cut = None
    if not all_ended:
        cut = stop_reason or search.allowance_ended or search.time_cut or "the search did not end"
    summary.update({"finished": bool(ended), "stop_reason": stop_reason, "all_families_ended": bool(all_ended),
                    "allowance_ended": search.allowance_ended, "cut": cut, "time_cut": search.time_cut,
                    "families": {}, "bases": {}})
    margin = float(cfg["margin"])
    by_size = {"hits": collections.Counter(), "pm_fail": collections.Counter(), "both": collections.Counter(),
               "screen_hit_not_reevaluated": collections.Counter(), "candidates": collections.Counter()}
    for b in search.bases:
        st = search.states[b]
        s = search.stores[b]
        n = s.n
        fl = search.flags_of(b)
        inside = s.margin[:n] <= margin
        sizes = (s.members[:n] >= 0).sum(axis=1)
        for name, mask in (("hits", fl["hit"]), ("pm_fail", fl["pm_fail"]), ("both", fl["both"]),
                           ("screen_hit_not_reevaluated", fl["screen_hit_not_reevaluated"]),
                           ("candidates", np.ones(n, dtype=bool))):
            for k_, c_ in collections.Counter(int(v) for v in sizes[mask]).items():
                by_size[name][k_] += c_
        r = {"num_mechanisms": st.n_mech, "num_detectors": st.ndet, "circuit_sha256": st.circuit_sha256,
             "evaluated": int(n), "hits_any_p": int(fl["hit"].sum()), "both_fail_any_p": int(fl["both"].sum()),
             "pymatching_alone_fails_any_p": int(fl["pm_fail"].sum()), "inside_margin": int(inside.sum()),
             "reevaluated": int(fl["reevaluated"].sum()),
             "decided_by_the_screen_alone": int((~fl["reevaluated"]).sum()),
             "in_completed_batches": int(fl["complete_batch"].sum()),
             "per_family": family_report6(search, b, fl), "per_p": {}}
        for j, p in enumerate(st.ps):
            r["per_p"][pk(p)] = {"pymatching_alone_failures": int((~fl["base_ok"][:, j]).sum()),
                                 "pipeline_failures": int((~fl["ok"][:, j]).sum()),
                                 "HITS (in double precision: pipeline fails, PyMatching alone succeeds)": int(fl["hit_p"][:, j].sum()),
                                 "both_fail": int(fl["both_p"][:, j].sum())}
        if n:
            r["score_s"] = {"max": int(s.score[:n].max()), "min": int(s.score[:n].min()), "mean": float(s.score[:n].mean())}
            r["smallest_margin"] = float(s.margin[:n].min())
            hr = np.flatnonzero(fl["hit"])
            r["smallest_margin_of_a_hit"] = float(s.margin[hr].min()) if len(hr) else None
        summary["bases"][b] = r
    for f in search.families:
        summary["families"][f] = dict((b, summary["bases"][b]["per_family"][f]) for b in search.bases)
    summary["by_size"] = dict((name, dict((str(k_), int(v)) for k_, v in sorted(c.items()))) for name, c in by_size.items())
    summary["evaluated_total"] = int(sum(search.stores[b].n for b in search.bases))
    summary["evaluated_in_this_run"] = int(search.evaluated_this_call)
    summary["ledger"] = search.ledger.report()
    summary["f64_allowance"] = {"allowance": int(cfg["f64_allowance"]), "reserve": int(cfg["f64_reserve"]),
                                "used": search.ledger.used(search.use_f64),
                                "used_in_this_run": search.ledger.used(search.use_f64, with_prior=False),
                                "left": search.f64_left()}
    summary["passes_counted_apart"] = search.passes.counts()
    summary["timing"] = dict(search.timing)
    summary["screen_report"] = S5.screen_report(search)
    summary["samples"] = {"info": search.sample_info,
                          "drawn": dict((f, dict((b, len(v)) for b, v in per.items())) for f, per in search.samples.items())}
    summary["hits_total"] = int(sum(summary["bases"][b]["hits_any_p"] for b in search.bases))


def write_text_summary6(path, s):
    L_ = ["SESSION 6: THE FAST MODEL'S SEARCH AT d' = %s (PLAN_SESION_6.md sections 1 and 3) -- %s" % (s.get("distance"),
                                                                                                  s.get("tag"))]
    L_.append("exit code %s; ended: %s; stop reason: %s; all families ended: %s; nothing more is screened because: %s; "
              "cut by its time limit (never continued): %s"
              % (s.get("exit_code"), s.get("finished"), s.get("stop_reason"), s.get("all_families_ended"),
                 s.get("allowance_ended"), s.get("time_cut")))
    L_.append("numbers as the plan fixes them: %s%s" % (s.get("numbers_as_planned"), "" if s.get("numbers_as_planned") else
                                                        "  (differs in: %s)" % (", ".join(s.get("differences_from_plan") or []),)))
    L_.append("weights SHA-256: %s; margin %s; start: %s" % (s.get("weights_sha256"), s.get("margin"), s.get("resume")))
    led = s.get("ledger") or {}
    L_.append("rule 3 (Fast model): prior %s, started in this run %s, left for the search %s; double precision of the "
              "search: %s" % (led.get("prior_evaluations"), led.get("evaluations_started"), led.get("left_for_the_search"),
                              json.dumps(s.get("f64_allowance"), sort_keys=True)))
    for b, p1 in sorted((s.get("path1") or {}).items()):
        L_.append("path 1 basis %s: %s; weight %s; comparison with the stored list: %s; rounds %s"
                  % (b, p1.get("mechanisms"), p1.get("weight"), p1.get("comparison"), p1.get("rounds")))
    zs = s.get("zero_syndrome")
    for b, z in sorted(zs.items() if isinstance(zs, dict) else []):
        L_.append("stop rule 2, basis %s: decisions equal to 1 on the zero syndrome: my copy %s, the port %s"
                  % (b, ((z or {}).get("my_copy_f64") or {}).get("n_decisions_on"), ((z or {}).get("port") or {}).get("n_decisions_on")))
    for f, per in (s.get("families") or {}).items():
        for b, fs in sorted((per or {}).items()):
            L_.append("family %s basis %s: %s of %s evaluated (%s); hits %s (%s)"
                      % (f, b, fs.get("evaluated"), fs.get("planned"), fs.get("end"), fs.get("hits"),
                         json.dumps(fs.get("hits_p"), sort_keys=True)))
    for b, r in sorted((s.get("bases") or {}).items()):
        L_.append("basis %s: %s evaluated; HITS %s; PyMatching alone fails %s (both fail %s); inside the margin %s"
                  % (b, r.get("evaluated"), r.get("hits_any_p"), r.get("pymatching_alone_fails_any_p"),
                     r.get("both_fail_any_p"), r.get("inside_margin")))
    sc = s.get("screen_report") or {}
    L_.append("screen: re-evaluated %s (screen hits %s, inside the margin %s, 1 %% sample %s); screened, not re-evaluated: "
              "%s; Delta_near largest %s, Delta_all largest %s"
              % ((sc.get("total") or {}).get("reevaluated"), (sc.get("total") or {}).get("screen_hit"),
                 (sc.get("total") or {}).get("screen_decision_inside_the_margin"),
                 (sc.get("total") or {}).get("sample_1_percent"), json.dumps(sc.get("screened_not_reevaluated"), sort_keys=True),
                 (sc.get("delta_near") or {}).get("largest"), (sc.get("delta_all") or {}).get("largest")))
    L_.append("HITS IN ALL: %s (by number of faults %s); on the list of section 4: %s (each is only a candidate for a "
              "certified set: rule 4 asks for the demonstration)"
              % (s.get("hits_total"), json.dumps((s.get("by_size") or {}).get("hits"), sort_keys=True),
                 json.dumps((s.get("list") or {}).get("per_basis"), sort_keys=True)))
    if s.get("error"):
        L_.append("ERROR: %s" % (s["error"],))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L_) + "\n")
    return L_


# ----------------------------------------------------------------------------
# the checks after the families (plan section 3)
# ----------------------------------------------------------------------------

def plan_checks(search):
    """PLAN_SESION_6.md section 3, 'checks after the families, before rule 4', made on what is STORED (whatever
    produced it): every candidate of A5 to A8 and of R7 is a subset of path 1 of the stated size (and its stored
    index is the index of that subset); A5 has 6,188 and A6 12,376 distinct sets per basis when they ended (and,
    ended or not, they are the first ones in the order of enumeration); no index of a sample is drawn twice (and the
    candidates of a sample are the subsets with the indices drawn, in the order drawn); every candidate of R7 is a
    hit of A8 (in double precision) less one mechanism.  A failure is a defect (Defect: exit 5 of the step, 13 of the
    session).  Returns the counts."""
    cfg = search.cfg
    out = {}
    for b in search.bases:
        s = search.stores[b]
        n = s.n
        path = search.path1[b]
        on = set(path)
        fl = search.flags_of(b)
        keys = [s.key(r) for r in range(n)]
        problems = []
        if len(set(keys)) != n:
            problems.append("a set is stored twice")
        for r in range(n):
            fam = S6.FAM_NAME.get(int(s.family[r]))
            key = keys[r]
            if fam not in cfg["sizes"] or len(key) != int(cfg["sizes"][fam]) or not set(key) <= on or list(key) != sorted(key):
                problems.append("record %d (family %s, %r) is not a subset of path 1 of the stated size" % (r, fam, key))
            elif int(s.subset_index[r]) != F.subset_index(path, key):
                problems.append("record %d: its stored index %d is not the index of its subset" % (r, int(s.subset_index[r])))
            if len(problems) > 20:
                break
        rep = {"evaluated": int(n), "families": {}}
        for fam in search.families:
            rows = [int(r) for r in np.flatnonzero(s.family[:n] == S6.FAM_CODE[fam])]
            fs = search.fstate[fam][b]
            kind, size = cfg["kinds"][fam], int(cfg["sizes"][fam])
            pop = F.comb(len(path), size)
            frep = {"evaluated": len(rows), "ended": bool(fs.get("done")), "population": pop}
            idxs = [int(s.subset_index[r]) for r in rows]
            if kind == "all":
                if idxs != list(range(len(rows))):
                    problems.append("family %s: its candidates are not the first %d subsets in the order of enumeration"
                                    % (fam, len(rows)))
                if fs.get("done") and (len(rows) != pop or len(set(keys[r] for r in rows)) != pop):
                    problems.append("family %s ended with %d sets (%d distinct), not all %d"
                                    % (fam, len(rows), len(set(keys[r] for r in rows)), pop))
                frep["distinct"] = len(set(keys[r] for r in rows))
            elif kind == "sample":
                drawn = [int(i) for i in ((search.samples.get(fam) or {}).get(b) or [])]
                if len(drawn) != int(cfg["sample_n"][fam]) or len(set(drawn)) != len(drawn) \
                        or any(not (0 <= i < pop) for i in drawn):
                    problems.append("family %s: the %d drawn indices are not %d distinct indices of the %d subsets"
                                    % (fam, len(drawn), int(cfg["sample_n"][fam]), pop))
                else:
                    pos = [int(s.draw[r]) for r in rows]
                    if pos != sorted(set(pos)) or any(not (0 <= d_ < len(drawn)) or drawn[d_] != i for d_, i in zip(pos, idxs)):
                        problems.append("family %s: its candidates are not the subsets with the drawn indices, in the "
                                        "order drawn" % (fam,))
                    skipped = int(((fs.get("stats") or {}).get("duplicates_skipped")) or 0)
                    if fs.get("done") and len(rows) + skipped != len(drawn):
                        problems.append("family %s ended with %d candidates and %d duplicates skipped, not the %d drawn"
                                        % (fam, len(rows), skipped, len(drawn)))
                frep["drawn"] = len(drawn)
            else:
                parent = cfg["r7_parent"]
                pcode = S6.FAM_CODE[parent]
                bad = 0
                for r in rows:
                    p_ = int(s.parent[r])
                    ok = (0 <= p_ < n and int(s.family[p_]) == pcode and bool(fl["hit"][p_]) and len(keys[p_]) == size + 1
                          and set(keys[r]) < set(keys[p_]) and (set(keys[p_]) - set(keys[r])) == {int(s.removed[r])})
                    bad += 0 if ok else 1
                if bad:
                    problems.append("family %s: %d candidates are not a hit of %s less one mechanism" % (fam, bad, parent))
                if len(rows) > int(cfg["r7_max"]):
                    problems.append("family %s has %d candidates, more than its ceiling %d" % (fam, len(rows), int(cfg["r7_max"])))
                frep["parent_hits"] = int((fl["hit"] & (s.family[:n] == pcode)).sum())
            rep["families"][fam] = frep
        if problems:
            raise Defect("basis %s: THE CHECKS AFTER THE FAMILIES FAILED (PLAN_SESION_6.md section 3): %s"
                         % (b, "; ".join(problems[:8])))
        rep["passed"] = True
        out[b] = rep
    return out


# ----------------------------------------------------------------------------
# the whole search step
# ----------------------------------------------------------------------------

def load_hits(out, d=K.D):
    return read_json(os.path.join(S6.search_dir(out, d), "%s_hits.json" % (S6.tag_of(d),)))["hits"]


def samples_record(search, d):
    """The content of <tag>_samples.json: the indices drawn for the samples (plan section 1), in the order drawn."""
    return {"distance": int(d), "what": "the indices drawn for the samples (plan section 1), in the order drawn: index "
                                        "i is subset i of the list of all subsets of that size of path 1 in the order "
                                        "of itertools.combinations over the path in path order",
            "info": search.sample_info, "path1": dict((b, list(search.path1[b])) for b in search.bases),
            "indices": search.samples}


def candidates_after_a_stop(search, summary, out, tag):
    """Plan section 3: "The small results hold every candidate".  When the session stops during the families (exit
    15, a defect, an error) the candidates evaluated so far are only in the checkpoint, which is not in the small
    results: the candidate file and the drawn indices are written here as well, each in its own try (reports/36,
    m5).  The file holds the batches that were completed and stored; the batch that was being evaluated at the stop
    was counted in the ledger and is not in it."""
    try:
        summary["candidates_file_rows"] = write_candidates_csv(search, os.path.join(out, "%s_candidates.csv" % (tag,)))
        summary["candidates_file_note"] = "written after a stop during the families: the stored candidates only"
    except Exception as exc:
        log("the candidate file could not be written after the stop: %r" % (exc,))
    try:
        write_json(os.path.join(out, "%s_samples.json" % (tag,)), samples_record(search, search.d))
    except Exception as exc:
        log("the drawn indices could not be written after the stop: %r" % (exc,))


def run_search6(net, screen, cfg, world=None):
    """PLAN_SESION_6.md sections 1 and 3 on the loaded Fast network (model.load_net) and its port
    (screen_torch.TorchScreen).  world: a built search6.World6 (the self-checks; None: it is built here).  Returns
    (exit code, summary); see the module docstring for the exit codes and the outputs."""
    t_begin = time.time()
    try:
        S6.validate_config(cfg)
    except ValueError as exc:
        return S6.EXIT_USAGE, {"error": str(exc)}
    out, tag, d = cfg["out"], cfg["tag"], int(cfg["d"])
    os.makedirs(out, exist_ok=True)
    code_fp = S6.code_fp6()
    diffs = S6.differences_from_plan(cfg)
    summary_path = os.path.join(out, "%s_summary.json" % (tag,))
    text_path = os.path.join(out, "%s_SUMMARY.txt" % (tag,))
    summary = {"tag": tag, "distance": d, "plan": "PLAN_SESION_6.md sections 1 and 3", "numbers_as_planned": not diffs,
               "differences_from_plan": diffs,
               "configuration": dict((k, cfg[k]) for k in S6.PLAN_KEYS if k not in ("circuits", "ledger_table")),
               "weights_sha256": str(net.sha256), "margin": float(cfg["margin"]), "code_fingerprint": code_fp,
               "versions": package_versions(), "screen": screen.info(), "started_utc": _now(), "rule2_violated": False,
               "zero_syndrome": {}, "finished": False, "stop_reason": None, "hits_total": None,
               "no_screen": bool(cfg.get("no_screen")), "extra": dict((k, v) for k, v in (cfg.get("extra") or {}).items()
                                                                     if k != "stored_path_edges")}

    def finish(code, **kw):
        summary.update(kw)
        summary["exit_code"] = int(code)
        summary["finished_utc"] = _now()
        summary["seconds"] = time.time() - t_begin
        write_json(summary_path, summary)
        for line in write_text_summary6(text_path, summary):
            print(line)
        return code, summary

    write_json(summary_path, summary)
    if not getattr(screen, "on_gpu", False):
        log("WARNING: the 32-bit screen runs on the processor (no graphics card): the CPU fallback, said in the summary")
    try:
        inputs = load_inputs(cfg, net.sha256)
        ledger, prior_info = open_ledger(cfg, net.sha256)
    except (InputError, Refused, RuntimeError) as exc:
        return finish(S6.EXIT_USAGE, error="refused: %s" % (exc,))
    summary["input_sha256"] = inputs["input_sha256"]
    summary["prior_info"] = prior_info
    passes = S4.PassCounter(cfg["passes_path"])
    # ---- the circuits, the pins and path 1, before anything is counted -----------------------------------------
    try:
        if world is None:
            world = S6.World6(cfg).build()
    except InputError as exc:
        return finish(S6.EXIT_USAGE, error="refused: %s" % (exc,))
    except Defect as exc:
        write_json(os.path.join(out, "%s_DEFECT.json" % (tag,)), {"defect": str(exc), "when": "before the search (path 1)"})
        return finish(S6.EXIT_DEFECT, error="DEFECT before the search: %s" % (exc,))
    summary["path1"] = dict((b, dict((k, v) for k, v in world.path_info[b].items() if k != "lines"))
                            for b in cfg["bases"])
    summary["world_timing"] = dict(world.timing)
    write_json(os.path.join(out, "%s_path1.json" % (tag,)), summary["path1"])
    # ---- what this start does with the search (plan section 7) -------------------------------------------------
    search = S6.Search6(net, screen, cfg, world, ledger, passes, code_fp=code_fp)
    search.t_start = t_begin
    try:
        summary["resume"] = search.open()
    except (InputError, Refused, RuntimeError) as exc:
        return finish(S6.EXIT_USAGE, error="refused: %s" % (exc,))
    summary["start_plan"] = dict((k, v) for k, v in search.plan.items() if k != "meta")
    summary["checkpoint_fingerprint"] = {"both": search.fingerprint, "data": search.fp_data, "code": search.fp_code}
    summary["batch"] = search.batch
    # ---- stop rule 2 at the start: my copy in double precision and the port (counted apart) --------------------
    if not search.plan["screens"]:
        summary["zero_syndrome"] = "NOT CHECKED: this start screens nothing (it makes no pass of the network here)"
    elif cfg["check_rule2"]:
        mine_fires = port_fires = port_bad = False
        for basis in cfg["bases"]:
            z = S4.zero_syndrome4(net, screen, d, cfg["T"], basis)
            passes.add("rule2_zero_syndrome_f64_d%d" % (d,), 1)
            passes.add("rule2_zero_syndrome_port_d%d" % (d,), 1)
            summary["zero_syndrome"][basis] = z
            mine_fires = mine_fires or int(z["my_copy_f64"]["n_decisions_on"]) > 0
            port_fires = port_fires or int(z["port"]["n_decisions_on"]) > 0
            port_bad = port_bad or int(z.get("port_non_finite") or 0) > 0
        passes.save()
        summary["rule2_violated"] = bool(mine_fires or (port_fires and not port_bad))
        if summary["rule2_violated"]:
            return finish(S6.EXIT_RULE2, stop_reason="STOP RULE 2: the zero syndrome produces a correction (my copy or the "
                                                     "port) at d' = %d; nothing was searched" % (d,))
        if port_bad:
            det = {"message": S6.SCREEN_STOP, "exit_code": S6.EXIT_SCREEN_DISAGREES, "when": "stop rule 2, before the search",
                   "what": "the port gives screen logits that are not finite on the zero syndrome (my copy is finite)",
                   "candidates": [dict(basis=b, zero_syndrome_port=summary["zero_syndrome"][b]["port"])
                                  for b in cfg["bases"] if summary["zero_syndrome"][b].get("port_non_finite")],
                   "screen": screen.info(), "utc": _now()}
            write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)), det)
            return finish(S6.EXIT_SCREEN_DISAGREES, error=S6.SCREEN_STOP, disagreement=det,
                          stop_reason="the port's zero-syndrome logits are not finite; nothing was searched")
    else:
        summary["zero_syndrome"] = "NOT CHECKED (self-check configuration)"
    write_json(summary_path, summary)
    stage = "the families"
    try:
        try:
            stop_reason = search.run()
        except S6.ScreenDisagreement as exc:
            search._screen_stopped = True
            try:
                search.save_checkpoint(stopped_by=S6.SCREEN_STOP)
            except Exception as exc2:
                log("the checkpoint could not be marked after exit 15 (%r): the older one is moved aside" % (exc2,))
                try:
                    if os.path.isfile(search.ckpt_path):
                        os.replace(search.ckpt_path, search.ckpt_path + ".exit15_not_resumable")
                except Exception as exc3:
                    log("the older checkpoint could not be moved aside: %r" % (exc3,))
            try:
                write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)), exc.details)
                log(S6.SCREEN_STOP + ": " + json.dumps(exc.details.get("candidates", [])[:1], default=S4._jsonable)[:2000])
            except Exception as exc2:
                log("the details of the disagreement could not be written: %r" % (exc2,))
            try:
                fill_summary6(search, summary, S6.SCREEN_STOP)
            except Exception as exc2:
                log("the summary could not be filled after exit 15: %r" % (exc2,))
            candidates_after_a_stop(search, summary, out, tag)
            return finish(S6.EXIT_SCREEN_DISAGREES, error=S6.SCREEN_STOP, finished=False, disagreement=exc.details)
        if os.path.isfile(search.ckpt_path) or sum(search.stores[b].n for b in search.bases):
            search.save_checkpoint()
        fill_summary6(search, summary, stop_reason)
        write_json(summary_path, summary)
        stage = "the hit files"
        hits = hit_records6(search)
        lists, beyond, beyond_size = {}, {}, {}
        for b in search.bases:
            lists[b] = K.first_hits(hits[b], int(cfg["list_limit"]))
            beyond[b] = len(hits[b]) - len(lists[b])
            beyond_size[b] = dict((str(k_), v) for k_, v in sorted(K.beyond_by_size(hits[b], lists[b]).items()))
        order = K.alternating_order(lists, int(cfg["order_chunk"]), bases=tuple(search.bases))
        summary["list"] = {"limit": int(cfg["list_limit"]), "per_basis": dict((b, len(lists[b])) for b in search.bases),
                           "hits_beyond_the_list": beyond, "hits_beyond_the_list_by_size": beyond_size,
                           "total": len(order)}
        write_json(os.path.join(out, "%s_hits.json" % (tag,)),
                   {"distance": d, "hits_total": summary["hits_total"], "hits": hits,
                    "per_basis": dict((b, len(v)) for b, v in hits.items())})
        write_json(os.path.join(out, "%s_list.json" % (tag,)),
                   {"distance": d, "plan": "PLAN_SESION_6.md section 4: per basis the first %d hits by (number of faults, "
                                           "record of the search); R4.3 and R4.4 by number of faults and, inside one "
                                           "number of faults, %d from X then %d from Z in turn"
                                           % (int(cfg["list_limit"]), int(cfg["order_chunk"]), int(cfg["order_chunk"])),
                    "limit": int(cfg["list_limit"]), "chunk": int(cfg["order_chunk"]), "per_basis": lists,
                    "order": [K.hit_id(d, h) for h in order], "hits_beyond_the_list": beyond,
                    "hits_beyond_the_list_by_size": beyond_size, "search_ended": summary["finished"],
                    "all_families_ended": summary["all_families_ended"], "search_cut": summary["cut"]})
        pmf = pm_fail_records6(search)
        write_json(os.path.join(out, "%s_pm_fail.json" % (tag,)),
                   {"distance": d, "what": "every candidate on which PyMatching alone fails at some p (both fail, or "
                                           "PyMatching alone fails and the pipeline is right), with its members",
                    "per_basis": dict((b, len(v)) for b, v in pmf.items()), "candidates": pmf})
        summary["pm_fail_total"] = int(sum(len(v) for v in pmf.values()))
        summary["candidates_file_rows"] = write_candidates_csv(search, os.path.join(out, "%s_candidates.csv" % (tag,)))
        write_json(os.path.join(out, "%s_samples.json" % (tag,)), samples_record(search, d))
        summary["nvidia_shots"] = write_list_for_nvidia6(search, lists) if order else None
        write_json(summary_path, summary)
        stage = "the checks after the search"
        summary["checks"] = {}
        quick = stop_reason is not None and str(stop_reason).startswith("signal")
        if cfg["verify_after"] and not quick:
            pc = plan_checks(search)
            for b in search.bases:
                rows = [int(h["record"]) for h in lists[b]]
                summary["checks"][b] = {"plan_checks": pc[b], "two_paths": search.verify_two_paths(b, rows)}
            try:
                summary["path1_faults (information)"] = dict(
                    (b, [search.states[b].injector().describe(search.states[b].ref, int(m)) for m in search.path1[b]])
                    for b in search.bases)
            except Exception as exc:
                summary["path1_faults (information)"] = "not written (%s: %s)" % (type(exc).__name__, str(exc)[:200])
        else:
            summary["checks"] = "skipped (%s)" % ("signal" if quick else "verify_after false",)
    except Defect as exc:
        return _stop_inside6(search, summary, finish, out, tag, stage, S6.EXIT_DEFECT, exc, None)
    except Exception as exc:
        return _stop_inside6(search, summary, finish, out, tag, stage, S6.EXIT_ERROR, exc, traceback.format_exc())
    search.passes.save()
    summary["passes_counted_apart"] = search.passes.counts()
    summary["ledger"] = search.ledger.report()
    if summary["hits_total"]:
        return finish(S6.EXIT_HITS)
    return finish(S6.EXIT_OK if summary["finished"] else S6.EXIT_NOT_FINISHED)


def _stop_inside6(search, summary, finish, out, tag, stage, code, exc, tb):
    """A Defect (code 5) or another exception (code 1) raised after the ledger was opened: during the families the
    checkpoint is saved (its stored candidates were fully evaluated; the batch being evaluated was counted and is
    lost: conservative) and the summary and the hits found so far are written for information (the session stops)."""
    kind = "DEFECT" if code == S6.EXIT_DEFECT else "ERROR"
    text = "%s during %s: %s: %s" % (kind, stage, type(exc).__name__, str(exc)[:3000])
    log(text)
    if tb:
        log(tb)
    if getattr(search, "_screen_stopped", False):
        code, kind = S6.EXIT_SCREEN_DISAGREES, "SCREEN"
        text = "%s (and then %s)" % (S6.SCREEN_STOP, text)
        try:
            write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)),
                       {"message": S6.SCREEN_STOP, "exit_code": S6.EXIT_SCREEN_DISAGREES, "candidates": [],
                        "what": "the screen disagreed with my copy; its details could not be written: %s" % (text,)})
        except Exception as exc2:
            log("the details of the disagreement could not be written: %r" % (exc2,))
    if code == S6.EXIT_DEFECT:
        try:
            write_json(os.path.join(out, "%s_DEFECT.json" % (tag,)), {"defect": str(exc), "when": "during the search (%s)"
                                                                      % (stage,)})
        except Exception as exc2:
            log("the defect file could not be written: %r" % (exc2,))
    if stage == "the families":
        try:
            search.save_checkpoint(stopped_by="%s: %s" % (kind.lower(), str(exc)[:300]))
        except Exception as exc2:
            log("the checkpoint could not be written after the %s: %r" % (kind.lower(), exc2))
        try:
            fill_summary6(search, summary, "%s: %s" % (kind.lower(), str(exc)[:300]))
            summary["finished"] = False
            hits = hit_records6(search)
            write_json(os.path.join(out, "%s_hits_after_a_stop.json" % (tag,)),
                       {"hits_total": summary["hits_total"], "hits": hits,
                        "note": "written after a %s during the families, for information: the session stops (exit %d); "
                                "these hits go to rule 4 only in a later run" % (kind.lower(), code)})
        except Exception as exc2:
            log("the summary or the hits could not be written after the %s: %r" % (kind.lower(), exc2))
    if stage in ("the families", "the hit files"):
        candidates_after_a_stop(search, summary, out, tag)       # the small results hold every stored candidate
    try:
        search.passes.save()
        summary["passes_counted_apart"] = search.passes.counts()
    except Exception as exc2:
        log("the passes could not be saved: %r" % (exc2,))
    extra = {"error": text}
    if tb:
        extra["traceback"] = tb[-6000:]
    return finish(code, **extra)
