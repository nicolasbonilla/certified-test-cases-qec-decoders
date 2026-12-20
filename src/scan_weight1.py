#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scan_weight1.py -- exhaustive single-fault scan of "pre-decoder + PyMatching".

"Decision" below has the meaning of stop rule 1 (REGLAS_DE_PARADA.md): an output voxel that
changes the result of NVIDIA's program (encode.decision_voxel_mask; 2,097 per shot at d = 9).
The d*d voxels per shot that the program reads without effect are reported, never counted.

For one checkpoint and one distance, in this order:
  0. STOP RULE 2 FIRST (seconds, before anything else): the zero syndrome through my copy,
     for every basis.  If any decision equals 1 the evidence is written and the
     program exits with code 4 without scanning.
  then, for each basis:
  1. builds the memory circuit (circuit.py) for every p and lists every error mechanism of
     the undecomposed detector error model (one per distinct symptom; index = position);
  2. checks on a SAMPLE of mechanisms (default 500; 'all' is possible) that the two
     independent paths from a mechanism to its detection events agree (XOR of model
     symptoms against fault injection).  The self-checks already do this for every
     mechanism at d = 3 and for samples at d = 5.  The result is cached, so a resumed run
     does not repeat it;
  3. runs every single mechanism through my pipeline in double precision, with a
     checkpoint file every few minutes (an interrupted run resumes from it);
  4. decodes with PyMatching for every p given (the network does not depend on p; the
     matcher does) and classifies: pipeline fails / PyMatching alone fails / both;
  5. runs my 16-bit emulation ONLY for the flagged mechanisms: those that fail somewhere
     and those with a decision within the margin of stop rule 1b (read from the
     summary of compare_reference.py; the rounding model of the emulation comes from there
     too).  The emulation is information; a finding must be confirmed with NVIDIA's own
     code on a graphics card (stop rule 4).

Exit codes: 0 = scan finished (findings, if any, are in the summary);
            4 = stop rule 2 fired; 1 = error; 2 = usage.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

import circuit
import encode
import model
import pipeline
from _util import (code_fingerprint, log, package_versions, parse_float_list, parse_str_list, read_json,
                   sha256_text, unpack_bits, write_json)

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2 = 0, 1, 2, 4
DEFAULT_MARGIN = 0.1        # used to flag fragile mechanisms when no margin of rule 1b is available


def _det_text(k, layout):
    kind = "X" if int(layout["kind"][k]) == 0 else "Z"
    if bool(layout["readout"][k]):
        return "D%d(readout %s-stab %d)" % (k, kind, int(layout["stab"][k]))
    return "D%d(%s-stab %d @(%d,%d), round %d)" % (
        k, kind, int(layout["stab"][k]), int(layout["x"][k]), int(layout["y"][k]), int(layout["round"][k]))


def _decision_text(bits, d, T, basis=None, limit=40):
    """One line per voxel the runner reads whose thresholded output is 1.  With a basis, the
    voxels the runner reads without effect (not decisions) are marked as such."""
    used = encode.used_voxel_mask(d, T).reshape(-1)
    ronly = encode.read_only_voxel_mask(d, T, basis).reshape(-1) if basis else None
    out = []
    for f in np.flatnonzero(bits):
        c, t, i, j = np.unravel_index(int(f), (4, T, d, d))
        if not used[f]:
            continue
        text = encode.describe_voxel(int(c), int(t), int(i), int(j), d)
        if ronly is not None and ronly[f]:
            text += " [read by the runner without effect: not a decision]"
        out.append(text)
        if len(out) >= limit:
            out.append("...")
            break
    return out


def _save_ckpt(path, fingerprint, done, arrays):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, fingerprint=np.array(fingerprint), done=np.array(int(done)), **arrays)
    os.replace(tmp, path)


def zero_syndrome_check(net, d, T, basis, lp_mode, lp_bias):
    """Stop rule 2 on my copy: the all-zero syndrome through the network.  The rule counts the
    DECISIONS equal to 1 (voxels that change the runner's output).  A 1 on one of the d*d
    voxels the runner reads without effect, or on a voxel it never reads, is reported only."""
    h = (d * d - 1) // 2
    nvox = 4 * T * d * d
    used = encode.used_voxel_mask(d, T).reshape(-1)
    zero = np.zeros((1, 2 * T * h), dtype=np.uint8)
    res = {}
    for mode in ["f64"] + ([lp_mode] if lp_mode else []):
        o = pipeline.run_network(net, zero, d, T, basis, mode=mode, bias_mode=lp_bias, keep_logits=1)
        bits = unpack_bits(o["dec_packed"], nvox)[0]
        lg = o["logits"][0].reshape(-1)
        res[mode] = {
            "n_decisions_on": int(o["n_dec_on"][0]),
            "n_read_only_cells_on": int(o["n_readonly_on"][0]),
            "n_never_read_cells_on": int((bits.astype(bool) & ~used).sum()),
            "largest_decision_logit": float(o["max_dec"][0]),
            "largest_logit_any_voxel": float(lg.max()),
            "smallest_abs_decision_logit": float(o["margin_dec"][0]),
            "residual_weight": int(o["residual"].sum()),
            "pre_L": int(o["pre_L"][0]),
            "read_voxels_on": _decision_text(bits, d, T, basis),
        }
        log("basis %s: zero syndrome, mode %s: decisions equal to 1: %d; read-only cells equal to 1: %d; "
            "largest decision logit %.6g"
            % (basis, mode, res[mode]["n_decisions_on"], res[mode]["n_read_only_cells_on"],
               res[mode]["largest_decision_logit"]))
    return res


def scan_basis(net, d, T, basis, ps, args, out_dir, tag, lp_mode, lp_bias, margin, code_fp):
    t_basis = time.time()
    h = (d * d - 1) // 2
    ndet = 2 * T * h
    nvox = 4 * T * d * d
    layout = circuit.detector_layout(d, T, basis)
    result = {"basis": basis, "d": d, "T": T, "ps": list(ps)}

    # ---- 1. circuits and mechanisms ---------------------------------------------------
    circuits = {}
    mechs = {}
    for p in ps:
        circuits[p] = circuit.build_circuit(d, T, basis, p=p)
        mechs[p] = circuit.mechanisms_from_dem(circuit.dem_plain(circuits[p]))
        mechs[p].assert_unique()
    ref = mechs[ps[0]]
    index_of = dict((ref.key(i), i) for i in range(ref.n))
    probs = {ps[0]: ref.prob.copy()}
    for p in ps[1:]:
        if set(mechs[p].keys()) != set(index_of.keys()):
            raise RuntimeError("the set of symptoms differs between p=%g and p=%g" % (ps[0], p))
        arr = np.zeros(ref.n, dtype=np.float64)
        for i in range(mechs[p].n):
            arr[index_of[mechs[p].key(i)]] = mechs[p].prob[i]
        probs[p] = arr
    n = ref.n if args.limit <= 0 else min(ref.n, args.limit)
    batch = args.batch if args.batch else model.auto_batch(T, d, max(l.out_ch for l in net.layers))
    log("basis %s: %d detectors, %d error mechanisms (distinct single-fault symptoms)%s; %d per forward call"
        % (basis, ndet, ref.n, "" if n == ref.n else "; LIMITED to the first %d" % (n,), batch))
    circuit_hash = sha256_text(str(circuits[ps[0]]))
    result.update({"num_detectors": ndet, "num_mechanisms": ref.n, "num_scanned": n,
                   "circuit_sha256": dict(("%g" % (p,), sha256_text(str(circuits[p]))) for p in ps)})

    # ---- 2. two independent paths, on a sample; cached ---------------------------------
    injector = {"obj": None}

    def get_injector():
        if injector["obj"] is None:
            t_i = time.time()
            injector["obj"] = circuit.FaultInjector(circuits[ps[0]])
            log("basis %s: fault injector built in %.1f s" % (basis, time.time() - t_i))
        return injector["obj"]

    tp_path = os.path.join(out_dir, "%s_%s_twopath.json" % (tag, basis))
    tp_fp = sha256_text("|".join([code_fp, circuit_hash, str(args.verify_injection)]))
    tp = None
    if os.path.isfile(tp_path) and not args.restart:
        try:
            old = read_json(tp_path)
            if old.get("fingerprint") == tp_fp and old.get("passed") is True:
                tp = old
                log("basis %s: two-path check already passed on %d mechanisms (kept)" % (basis, old.get("checked", 0)))
        except Exception:
            tp = None
    if tp is None:
        t0 = time.time()
        if args.verify_injection == "0":
            tp = {"fingerprint": tp_fp, "passed": None, "checked": 0, "seconds": 0.0, "mode": "skipped"}
        else:
            if args.verify_injection == "all" or int(args.verify_injection) >= ref.n:
                idx = list(range(ref.n))
                mode = "all"
            else:
                k = int(args.verify_injection)
                idx = sorted(int(v) for v in np.random.default_rng(20261114).choice(ref.n, size=k, replace=False))
                mode = "sample of %d" % (k,)
            # verify_two_paths raises AssertionError with the details at the first disagreement
            n_checked = circuit.verify_two_paths(circuits[ps[0]], ref, [[i] for i in idx],
                                                 injector=get_injector(), progress=log)
            tp = {"fingerprint": tp_fp, "passed": True, "checked": int(n_checked),
                  "seconds": time.time() - t0, "mode": mode}
            log("basis %s: two-path check passed on %d mechanisms (%s) in %.1f s"
                % (basis, n_checked, mode, time.time() - t0))
        write_json(tp_path, tp)
    result["two_path_check"] = dict((k, tp.get(k)) for k in ("passed", "checked", "seconds", "mode"))

    # ---- 3. the scan (double precision), with checkpoints ------------------------------
    fingerprint = sha256_text("|".join([code_fp, circuit_hash, str(net.sha256), basis, str(d), str(T), str(n)]))
    ckpt = os.path.join(out_dir, "%s_%s.ckpt.npz" % (tag, basis))
    nbytes = (nvox + 7) // 8
    arrays = {
        "res64": np.zeros((n, ndet), dtype=np.uint8), "pre64": np.zeros(n, dtype=np.uint8),
        "non64": np.zeros(n, dtype=np.int32), "margin": np.zeros(n, dtype=np.float64),
        "maxused": np.zeros(n, dtype=np.float64), "dec64": np.zeros((n, nbytes), dtype=np.uint8),
    }
    done = 0
    if os.path.isfile(ckpt) and not args.restart:
        z = np.load(ckpt, allow_pickle=False)
        if str(z["fingerprint"]) != fingerprint:
            stale = "%s.stale.%s" % (ckpt, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
            os.replace(ckpt, stale)
            log("basis %s: the checkpoint belongs to other code, weights or arguments; it was moved to %s and "
                "the scan starts again" % (basis, stale))
        else:
            done = int(z["done"])
            for key in arrays:
                arrays[key][...] = z[key]
            log("basis %s: resuming from the checkpoint at mechanism %d of %d" % (basis, done, n))
    t_scan = time.time()
    last_ckpt = t_scan
    last_log = t_scan
    start_done = done
    for lo in range(done, n, batch):
        hi = min(n, lo + batch)
        dets = ref.dense_dets(range(lo, hi))
        o64 = pipeline.run_network(net, dets, d, T, basis, mode="f64", batch=batch)
        arrays["res64"][lo:hi] = o64["residual"]
        arrays["pre64"][lo:hi] = o64["pre_L"]
        arrays["non64"][lo:hi] = o64["n_dec_on"]            # decisions equal to 1
        arrays["margin"][lo:hi] = o64["margin_dec"]         # min |logit| over the decisions
        arrays["maxused"][lo:hi] = o64["max_dec"]           # largest logit over the decisions
        arrays["dec64"][lo:hi] = o64["dec_packed"]
        done = hi
        now = time.time()
        if now - last_log > 20.0 or done == n:
            last_log = now
            rate = (now - t_scan) / max(1, done - start_done)
            log("basis %s: %d / %d mechanisms, %.4f s each, about %.1f min left"
                % (basis, done, n, rate, rate * (n - done) / 60.0))
        if now - last_ckpt > 60.0 * args.checkpoint_min and done < n:
            last_ckpt = now
            _save_ckpt(ckpt, fingerprint, done, arrays)
            log("basis %s: checkpoint written at %d" % (basis, done))
    _save_ckpt(ckpt, fingerprint, done, arrays)
    result["scan_seconds_this_run"] = time.time() - t_scan
    result["seconds_per_mechanism"] = (time.time() - t_scan) / max(1, n - start_done)

    # ---- 4. matching and classification -----------------------------------------------
    dets_all = ref.dense_dets(range(n))
    obs_all = ref.dense_obs(range(n))[:, 0]
    raw_w = dets_all.sum(axis=1).astype(np.int64)
    res_w = arrays["res64"].sum(axis=1).astype(np.int64)
    result["raw_weight_histogram"] = np.bincount(raw_w).tolist()
    result["residual_weight_histogram_f64"] = np.bincount(res_w).tolist()
    result["mechanisms_with_nonzero_residual_f64"] = int((res_w > 0).sum())
    result["mechanisms_with_residual_heavier_than_syndrome_f64"] = int((res_w > raw_w).sum())
    result["mechanisms_without_any_decision_f64"] = int((arrays["non64"] == 0).sum())
    result["smallest_margin_f64"] = float(arrays["margin"].min())
    result["margin_used_for_flagging"] = float(margin)
    result["mechanisms_with_a_decision_inside_the_margin"] = int((arrays["margin"] <= margin).sum())
    result["mechanisms_with_margin_below"] = dict(
        ("%g" % (thr,), int((arrays["margin"] < thr).sum())) for thr in (1e-3, 1e-2, 1e-1))

    matchers = {}
    table = {}
    per_p = {}
    abnormal = np.zeros(n, dtype=bool)
    for p in ps:
        matchers[p], _ = pipeline.build_matcher(circuits[p])
        base = pipeline.pm_decode(matchers[p], dets_all)
        pm64 = pipeline.pm_decode(matchers[p], arrays["res64"])
        fin64 = arrays["pre64"] ^ pm64
        base_ok = base == obs_all
        ok64 = fin64 == obs_all
        table[p] = {"base": base, "fin64": fin64, "base_ok": base_ok, "ok64": ok64}
        abnormal |= ~ok64 | ~base_ok
        per_p["%g" % (p,)] = {
            "baseline_failures": int((~base_ok).sum()),
            "pipeline_failures_f64": int((~ok64).sum()),
            "WITNESSES_f64 (pipeline fails, PyMatching alone succeeds)": int((~ok64 & base_ok).sum()),
            "both_fail_f64": int((~ok64 & ~base_ok).sum()),
            "witness_indices_f64": np.flatnonzero(~ok64 & base_ok)[:2000].tolist(),
            "baseline_failure_indices": np.flatnonzero(~base_ok)[:2000].tolist(),
        }
        log("basis %s p=%g: PyMatching alone fails on %d single faults; pipeline (f64) fails on %d; "
            "pipeline fails where PyMatching alone succeeds: %d"
            % (basis, p, per_p["%g" % (p,)]["baseline_failures"], per_p["%g" % (p,)]["pipeline_failures_f64"],
               per_p["%g" % (p,)]["WITNESSES_f64 (pipeline fails, PyMatching alone succeeds)"]))

    # ---- 5. 16-bit emulation of the flagged mechanisms (information) -------------------
    lp_idx = np.zeros(0, dtype=np.int64)
    lp = None
    if lp_mode and args.lp_scope != "none":
        if args.lp_scope == "all":
            lp_idx = np.arange(n, dtype=np.int64)
        else:
            lp_idx = np.flatnonzero(abnormal | (arrays["margin"] <= margin)).astype(np.int64)
        if len(lp_idx) > args.lp_max:
            order = np.argsort(arrays["margin"][lp_idx], kind="stable")
            keep = set(int(v) for v in lp_idx[order[:args.lp_max]]) | set(int(v) for v in np.flatnonzero(abnormal)[:args.lp_max])
            log("basis %s: %d mechanisms are flagged; the emulation is run on %d of them (the failures and the "
                "smallest margins)" % (basis, len(lp_idx), len(keep)))
            result["lp_truncated_from"] = int(len(lp_idx))
            lp_idx = np.array(sorted(keep), dtype=np.int64)
        if len(lp_idx):
            t_lp = time.time()
            lp = pipeline.run_network(net, dets_all[lp_idx], d, T, basis, mode=lp_mode, bias_mode=lp_bias, batch=batch)
            b64 = unpack_bits(arrays["dec64"][lp_idx], nvox)
            blp = unpack_bits(lp["dec_packed"], nvox)
            decm = encode.decision_voxel_mask(d, T, basis).reshape(-1)
            lp["decdiff"] = ((b64 != blp) & decm[None, :]).sum(axis=1)
            result["lp"] = {
                "mode": lp_mode, "bias_mode": lp_bias, "mechanisms": int(len(lp_idx)), "seconds": time.time() - t_lp,
                "decisions_differ_from_f64": int((lp["decdiff"] > 0).sum()),
                "residual_differs_from_f64": int((lp["residual"] != arrays["res64"][lp_idx]).any(axis=1).sum()),
            }
            for p in ps:
                pmlp = pipeline.pm_decode(matchers[p], lp["residual"])
                finlp = lp["pre_L"] ^ pmlp
                oklp = finlp == obs_all[lp_idx]
                table[p]["finlp"] = finlp
                table[p]["oklp"] = oklp
                e = per_p["%g" % (p,)]
                e["emulated_mechanisms"] = int(len(lp_idx))
                e["pipeline_failures_%s (among the emulated)" % (lp_mode,)] = int((~oklp).sum())
                e["WITNESSES_%s (among the emulated)" % (lp_mode,)] = int((~oklp & table[p]["base_ok"][lp_idx]).sum())
                e["witness_indices_%s" % (lp_mode,)] = lp_idx[~oklp & table[p]["base_ok"][lp_idx]][:2000].tolist()
                e["final_prediction_differs_f64_vs_%s" % (lp_mode,)] = int((finlp != table[p]["fin64"][lp_idx]).sum())
                abnormal[lp_idx[~oklp]] = True
    result["per_p"] = per_p
    lp_pos = dict((int(i), k) for k, i in enumerate(lp_idx))

    # ---- 6. outputs -------------------------------------------------------------------
    details = []
    for i in np.flatnonzero(abnormal)[:200]:
        i = int(i)
        bits = unpack_bits(arrays["dec64"][i:i + 1], nvox)[0]
        k = lp_pos.get(i)
        item = {
            "index": i,
            "probability": dict(("%g" % (p,), float(probs[p][i])) for p in ps),
            "detectors": [_det_text(q, layout) for q in ref.dets[i]],
            "flips_observable": bool(obs_all[i]),
            "decisions_f64": _decision_text(bits, d, T, basis),
            "pre_L_f64": int(arrays["pre64"][i]),
            "residual_f64": [_det_text(int(q), layout) for q in np.flatnonzero(arrays["res64"][i])],
            "margin_f64": float(arrays["margin"][i]),
            "per_p": dict(("%g" % (p,), {
                "pymatching_alone_correct": bool(table[p]["base_ok"][i]),
                "pipeline_f64_correct": bool(table[p]["ok64"][i]),
                "pipeline_lp_correct": (bool(table[p]["oklp"][k]) if (lp is not None and k is not None) else None),
            }) for p in ps),
        }
        try:
            item["representative_circuit_fault"] = get_injector().describe(ref, i)
        except Exception as exc:
            item["representative_circuit_fault"] = "unavailable: %r" % (exc,)
        details.append(item)
    result["abnormal_count"] = int(abnormal.sum())
    result["abnormal_details_first_200"] = details

    indptr = np.zeros(ref.n + 1, dtype=np.int64)
    for i in range(ref.n):
        indptr[i + 1] = indptr[i] + len(ref.dets[i])
    indices = np.array([q for i in range(ref.n) for q in ref.dets[i]], dtype=np.int32)
    np.savez(os.path.join(out_dir, "%s_%s_mechanisms.npz" % (tag, basis)),
             det_indptr=indptr, det_indices=indices,
             flips_observable=ref.dense_obs()[:, 0],
             **dict(("prob_p%g" % (p,), probs[p]) for p in ps))
    save = {"obs": obs_all, "raw_weight": raw_w, "residual_weight_f64": res_w,
            "pre_L_f64": arrays["pre64"], "n_decisions_on_f64": arrays["non64"], "margin_f64": arrays["margin"],
            "max_decision_logit_f64": arrays["maxused"], "decisions_f64_packed": arrays["dec64"],
            "residual_f64": arrays["res64"], "lp_indices": lp_idx}
    if lp is not None:
        save["lp_decisions_differ"] = lp["decdiff"]
        save["lp_residual"] = lp["residual"]
        save["lp_pre_L"] = lp["pre_L"]
    for p in ps:
        save["baseline_pred_p%g" % (p,)] = table[p]["base"]
        save["final_f64_p%g" % (p,)] = table[p]["fin64"]
        if lp is not None:
            save["final_lp_p%g" % (p,)] = table[p]["finlp"]
    np.savez(os.path.join(out_dir, "%s_%s_results.npz" % (tag, basis)), **save)

    csv_path = os.path.join(out_dir, "%s_%s_abnormal.csv" % (tag, basis))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["index", "detectors", "flips_observable", "raw_weight", "residual_weight_f64", "pre_L_f64",
                "n_decisions_on_f64", "margin_f64"]
        for p in ps:
            head += ["prob_p%g" % (p,), "pm_alone_ok_p%g" % (p,), "pipeline_f64_ok_p%g" % (p,), "pipeline_lp_ok_p%g" % (p,)]
        w.writerow(head)
        for i in np.flatnonzero(abnormal):
            i = int(i)
            k = lp_pos.get(i)
            row = [i, " ".join(str(q) for q in ref.dets[i]), int(obs_all[i]), int(raw_w[i]), int(res_w[i]),
                   int(arrays["pre64"][i]), int(arrays["non64"][i]), "%.9g" % (float(arrays["margin"][i]),)]
            for p in ps:
                row += ["%.6g" % (float(probs[p][i]),), int(table[p]["base_ok"][i]), int(table[p]["ok64"][i]),
                        (int(table[p]["oklp"][k]) if (lp is not None and k is not None) else "")]
            w.writerow(row)
    result["files"] = {"mechanisms": "%s_%s_mechanisms.npz" % (tag, basis),
                       "results": "%s_%s_results.npz" % (tag, basis),
                       "abnormal_csv": os.path.basename(csv_path), "checkpoint": os.path.basename(ckpt),
                       "two_path": os.path.basename(tp_path)}
    result["seconds"] = time.time() - t_basis
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exhaustive single-fault scan of pre-decoder + PyMatching.")
    ap.add_argument("--weights", required=True, help="one .safetensors checkpoint")
    ap.add_argument("--expect-sha256", default=None, help="fail unless the checkpoint has this SHA-256")
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=None, help="n_rounds (default: d)")
    ap.add_argument("--bases", default="X,Z")
    ap.add_argument("--ps", default="0.006,0.003")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="prefix of the output files (default: <model>_d<d>_T<T>)")
    ap.add_argument("--compare-summary", default=None,
                    help="compare_summary.json of compare_reference.py: the margin of stop rule 1b and the rounding "
                         "model of the 16-bit emulation are read from it")
    ap.add_argument("--margin", type=float, default=None,
                    help="|logit| below which a decision counts as fragile (default: the margin of rule 1b "
                         "from --compare-summary, else %g)" % (DEFAULT_MARGIN,))
    ap.add_argument("--lp-mode", default=None, choices=("fp16", "bf16", "f32", "none"),
                    help="emulation run for the flagged mechanisms (default: from --compare-summary, else fp16)")
    ap.add_argument("--lp-bias", default=None, choices=model.BIAS_MODES,
                    help="rounding model of the emulation (default: from --compare-summary, else fused)")
    ap.add_argument("--lp-scope", default="flagged", choices=("flagged", "all", "none"),
                    help="mechanisms the emulation is run on")
    ap.add_argument("--lp-max", type=int, default=5000, help="at most this many emulated mechanisms per basis")
    ap.add_argument("--batch", type=int, default=0, help="mechanisms per forward call (0 = automatic)")
    ap.add_argument("--checkpoint-min", type=float, default=3.0)
    ap.add_argument("--verify-injection", default="500",
                    help="two-path check: 'all', a number of randomly chosen mechanisms, or 0 to skip")
    ap.add_argument("--limit", type=int, default=0, help="debug: scan only the first N mechanisms")
    ap.add_argument("--restart", action="store_true", help="ignore existing checkpoints (they are overwritten)")
    ap.add_argument("--any-shape", action="store_true", help="accept a checkpoint that is not a released shape (tests)")
    args = ap.parse_args(argv)

    if args.verify_injection != "all" and not args.verify_injection.isdigit():
        print("ERROR: --verify-injection must be 'all' or a non-negative integer")
        return EXIT_USAGE
    if not os.path.isfile(args.weights):
        print("ERROR: weights file not found: %s" % (args.weights,))
        return EXIT_USAGE
    d = int(args.d)
    T = int(args.rounds) if args.rounds is not None else d
    bases = [b.upper() for b in parse_str_list(args.bases)]
    ps = parse_float_list(args.ps)
    if not bases or any(b not in ("X", "Z") for b in bases) or not ps:
        print("ERROR: --bases must be X and/or Z and --ps must list at least one value")
        return EXIT_USAGE
    os.makedirs(args.out, exist_ok=True)
    net = model.load_net(args.weights, require_release_shape=not args.any_shape, expect_sha256=args.expect_sha256)
    key = {"1": "fast", "4": "accurate"}.get(str(net.metadata.get("model_id", "")).strip(), "model")
    tag = args.tag if args.tag else "%s_d%d_T%d" % (key, d, T)

    # margin and rounding model: command line first, then the comparison summary, then defaults
    lp_mode, lp_bias, margin, margin_source = args.lp_mode, args.lp_bias, args.margin, "command line"
    if args.compare_summary:
        try:
            cs = read_json(args.compare_summary)
            em = (cs.get("emulation") or {}).get(key) or {}
            if lp_mode is None and em.get("mode") in ("fp16", "bf16"):
                lp_mode = em["mode"]
            if lp_bias is None and em.get("bias_mode") in model.BIAS_MODES:
                lp_bias = em["bias_mode"]
            m = (cs.get("margins") or {}).get("%s_d%d_T%d" % (key, d, T))
            if margin is None and m is not None:
                margin, margin_source = float(m), "stop rule 1b margin from %s" % (args.compare_summary,)
        except Exception as exc:
            log("WARNING: could not read %s (%r); defaults are used" % (args.compare_summary, exc))
    if lp_mode is None:
        lp_mode = "fp16"
    if lp_bias is None:
        lp_bias = "fused"
    if margin is None:
        margin, margin_source = DEFAULT_MARGIN, "default (no margin of rule 1b available)"
    if lp_mode == "none":
        lp_mode = None
    code_fp = code_fingerprint(extra=("scan_weight1.py",))
    log("scan %s: %s (sha256 %s), %d convolutions, receptive field %d"
        % (tag, args.weights, net.sha256, len(net.layers), net.receptive_field))
    log("fragility margin %.6g (%s); emulation %s with %s bias, scope %s"
        % (margin, margin_source, lp_mode, lp_bias, args.lp_scope))
    if d < net.receptive_field:
        log("NOTE: d=%d is below the receptive field %d of this model: the model card makes no claim there"
            % (d, net.receptive_field))
    summary = {
        "tag": tag, "weights": os.path.abspath(args.weights), "weights_sha256": net.sha256,
        "weights_metadata": net.metadata, "d": d, "T": T, "ps": ps, "bases": {}, "zero_syndrome": {},
        "lp_mode": lp_mode, "lp_bias": lp_bias, "lp_scope": args.lp_scope,
        "margin": margin, "margin_source": margin_source, "code_fingerprint": code_fp,
        "versions": package_versions(), "argv": list(sys.argv), "rule2_violated": False, "finished": False,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    summary_path = os.path.join(args.out, "%s_summary.json" % (tag,))

    # ---- 0. stop rule 2, before anything else -------------------------------------------
    code = EXIT_OK
    for basis in bases:
        zres = zero_syndrome_check(net, d, T, basis, lp_mode, lp_bias)
        summary["zero_syndrome"][basis] = zres
        if zres["f64"]["n_decisions_on"] > 0:
            summary["rule2_violated"] = True
            code = EXIT_RULE2
            log("basis %s: STOP RULE 2: the zero syndrome produces a correction: %r"
                % (basis, zres["f64"]["read_voxels_on"][:10]))
        elif lp_mode and zres[lp_mode]["n_decisions_on"] > 0:
            log("basis %s: WARNING: under my %s emulation the zero syndrome produces a correction" % (basis, lp_mode))
        if zres["f64"]["n_read_only_cells_on"] > 0:
            # REGLAS_DE_PARADA.md: these cells are reported; they neither count nor stop the probe
            summary["zero_syndrome_read_only_cells_on"] = True
            log("basis %s: REPORTED, NOT A STOP: on the zero syndrome %d of the %d cells the runner reads without "
                "effect are equal to 1 (they cannot change the runner's output)"
                % (basis, zres["f64"]["n_read_only_cells_on"], d * d))
    write_json(summary_path, summary)

    if code == EXIT_OK:
        for basis in bases:
            res = scan_basis(net, d, T, basis, ps, args, args.out, tag, lp_mode, lp_bias, margin, code_fp)
            summary["bases"][basis] = res
            write_json(summary_path, summary)
    summary["finished"] = code == EXIT_OK
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(summary_path, summary)

    print("")
    print("SINGLE-FAULT SCAN %s" % (tag,))
    for basis in bases:
        z = summary["zero_syndrome"][basis]["f64"]
        r = summary["bases"].get(basis, {})
        print("  basis %s: zero-syndrome decisions equal to 1 (f64) = %d (read-only cells equal to 1: %d); "
              "%s mechanisms; two-path check: %s"
              % (basis, z["n_decisions_on"], z["n_read_only_cells_on"], r.get("num_mechanisms", "not scanned"),
                 (r.get("two_path_check") or {}).get("mode", "-")))
        for pk, e in sorted(r.get("per_p", {}).items()):
            print("    p=%s: PyMatching alone fails %d | pipeline fails %d | pipeline fails and PyMatching alone succeeds %d"
                  % (pk, e["baseline_failures"], e["pipeline_failures_f64"],
                     e["WITNESSES_f64 (pipeline fails, PyMatching alone succeeds)"]))
    if code == EXIT_RULE2:
        print("RESULT: STOP RULE 2 FIRED (the zero syndrome produces a correction); see %s" % (summary_path,))
    else:
        print("RESULT: SCAN COMPLETE; summary in %s" % (summary_path,))
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
