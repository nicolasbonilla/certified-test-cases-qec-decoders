#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
confirm_hits.py -- confirmation step 2 of PLAN_SESION_2.md section 2: the hits of search_multi.py
through NVIDIA's own module, compared with my copy.

It runs ONLY when the search marked at least one hit (the author's yes of 2026-11-17,
reports/08_si_del_autor_2026-11-17.md: NVIDIA's program, unmodified, at the pinned commit, in the
private Kaggle notebook of session 2, only on the hits).  NVIDIA's code is run by
reference_dump.py --shots-file <tag>_hits_for_nvidia.npz (its module in double precision and in its
16-bit arithmetic on the graphics card, with and without torch.compile, and its unmodified program
twice, on exactly the hits' syndromes).  THIS script imports nothing from NVIDIA: it reads the
dump's arrays (numpy, allow_pickle=False) and recomputes my copy (model.py, pipeline.py).

For every case (p) and basis of the dump:
  * the dump's test shots must be the rows of the hits file, the observables too; NVIDIA's circuit
    must be my circuit; NVIDIA's network input must be mine on every row; PyMatching alone (the
    driver's, with NVIDIA's detector error model) must be mine;
  * every run of NVIDIA's module (fp64, asshipped = 16 bits with torch.compile, asshipped_nocompile =
    16 bits without): my post-processing on NVIDIA's own decisions must give NVIDIA's residual and
    pre_L, my matcher on NVIDIA's residual NVIDIA's prediction, and the decisions must be
    (logits >= 0).  Decisions compared with my double precision: in fp64 any difference is a REAL
    DIFFERENCE (rule 1a); in 16 bits a difference outside the margin of rule 1b is a REAL DIFFERENCE,
    one inside is reported.  The zero syndrome (auxiliary shot 0) must give no decision equal to 1
    (rule 2);
  * NVIDIA's unmodified program (compile1, compile0): its observables must be the hits'; its final
    prediction and its PyMatching-alone prediction are read;
  * per hit and p, in each run: does "the pipeline is wrong and PyMatching alone is right" hold (on
    every copy of the hit; copies that disagree are flagged)?

A hit is CONFIRMED AS SHIPPED at p when it holds in all four as-shipped runs (asshipped,
asshipped_nocompile, runner compile1, runner compile0), each run in NVIDIA's deployed 16-bit
arithmetic and, for the compiled ones, confirmed as compiled as session 1 required.  Even then it is
only a candidate for a case: rule 4 asks for steps 3 and 4 of the plan (a certificate independent
of rounding, and independence from the matcher's tie-breaking), written only after a hit exists.

Never read as "done" (round 3): a p of the search (--ps) without a finished case of NVIDIA's module
(step 04 cut by its time limit, or the case crashed), the problems reference_dump.py recorded in its
MANIFEST, and a file of the dump that is absent (a run of NVIDIA's that did not finish; NOT a
difference of NVIDIA's module) are all listed as incomplete; a hit not confirmed at another p is then
"not decided" (None), never "does not hold" (False).

My copy is computed ONCE per basis, on the DISTINCT hits of the file (the network output does not
depend on p, and the padded copies of a hit are identical: this is checked), and mapped back to
every row; only the matcher is run for each p.

Session 4 (PLAN_SESION_4.md section 3, added 2026-11-20): --no-zero-row, for a dump made with
reference_dump.py --no-zero-row, does not ask for the zero-syndrome row (NVIDIA's code ran on the hits
only; stop rule 2 on NVIDIA's module stands from session 1, and session 4 checks it on my copy and on
its 32-bit port); the dump must say so ("no_zero_row" in MANIFEST.json, no auxiliary row in any basis),
otherwise the comparison is incomplete and flagged.  --no-emulation skips my 16-bit emulation, which is
information only (a count of decisions that differ from it), to save time when there are many hits.
Without these switches nothing changes for sessions 2 and 3.

Exit codes: 30 = at least one hit confirmed as shipped at some p;
            0  = done, no hit confirmed as shipped;
            7  = incomplete (a run is missing, failed, not in deployed arithmetic or not confirmed as
                 compiled; a p of --ps without a finished case; a file of the dump absent; a
                 problem recorded by reference_dump.py) and no hit confirmed;
            1  = a real difference, an inconsistency of NVIDIA's arrays or stop rule 2 on NVIDIA's
                 module (read the summary: REGLAS_DE_PARADA.md says a real difference stops
                 everything);
            9  = the comparison could not be completed because of a program error (an unexpected
                 exception: list 'errors'); no hit confirmed.  NOT a difference of NVIDIA's module;
            2  = usage.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import stim

import circuit
import encode
import model
import pipeline
from _util import code_fingerprint, log, package_versions, read_json, sha256_file, unpack_bits, write_json

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_INCOMPLETE, EXIT_PROGRAM_ERROR, EXIT_CONFIRMED = 0, 1, 2, 7, 9, 30
DEPLOYED = ("asshipped", "asshipped_nocompile")
VARIANTS = ("fp64",) + DEPLOYED
RUNNERS = (("compile1", True), ("compile0", False))
AS_SHIPPED_RUNS = ("asshipped", "asshipped_nocompile", "runner_compile1", "runner_compile0")
LOGIT_ATOL, LOGIT_RTOL = 1e-6, 1e-6            # as compare_reference.py
DEFAULT_MARGIN = 0.01438                       # PLAN_SESION_2.md section 0


class Hard(Exception):
    """A real difference, an inconsistency of NVIDIA's arrays, or stop rule 2 on NVIDIA's module."""


class Missing(Exception):
    """A file of the dump is absent: a run of NVIDIA's did not finish (e.g. it failed on the graphics
    card and on the CPU).  NOT a difference of NVIDIA's module: the case is listed as incomplete
    (round 3, R2-R2-r2-2)."""


def _np_load(path):
    if not os.path.isfile(path):
        raise Missing("the dump lacks %s: a run of NVIDIA's did not finish" % (path,))
    return np.load(path, allow_pickle=False)


def _run_statuses(binfo):
    """The status of each of NVIDIA's hooked runs of one basis in case.json, for a message (never raises)."""
    out = []
    for v in VARIANTS:
        try:
            s = binfo["variants"][v]["status"]
        except Exception:
            s = "missing"
        out.append("%s=%s" % (v, s))
    return ", ".join(out)


def _holds(pipe_ok, pm_ok, idx):
    """(holds on every copy, all copies agree) for the rows idx of one hit."""
    h = (~pipe_ok[idx]) & pm_ok[idx]
    agree = bool(np.all(pipe_ok[idx] == pipe_ok[idx][0]) and np.all(pm_ok[idx] == pm_ok[idx][0]))
    return bool(h.all()), agree


def confirm(net, dump, hits_npz, out, margin, lp_mode=None, lp_bias="separate", hits_json=None, ps=None,
            no_zero_row=False):
    """The comparison.  Returns (exit code, summary dict); writes confirm_summary.json,
    confirm_table.txt and confirm_hits.csv into out.  ps: the p of the search (None = not checked);
    a p without a finished case of NVIDIA's module makes the comparison incomplete, and a hit not
    confirmed elsewhere is then 'not decided' (None), never 'does not hold' (False).
    no_zero_row (session 4): the dump has no zero-syndrome row and none is asked for."""
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    expected_pk = None if ps is None else list(dict.fromkeys("%g" % (float(p),) for p in ps))
    S = {"dump": os.path.abspath(dump), "hits_file": os.path.abspath(hits_npz), "margin": float(margin),
         "lp_mode": lp_mode, "lp_bias": lp_bias, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "code_fingerprint": code_fingerprint(extra=("confirm_hits.py",)), "versions": package_versions(),
         "expected_ps": expected_pk, "cases": {}, "hard": [], "errors": [], "incomplete": [], "flags": [], "hits": {}}
    if no_zero_row:
        S["no_zero_row"] = True
        S["zero_syndrome_row"] = ("not asked: NVIDIA's code ran on the hits only (PLAN_SESION_4.md section 3); stop "
                                  "rule 2 on NVIDIA's module stands from session 1")
    S["hits_file_sha256"] = sha256_file(hits_npz)
    with np.load(hits_npz, allow_pickle=False) as z:
        bases = [str(b) for b in np.asarray(z["bases"]).tolist()]
        rows = dict((b, {"dets": np.asarray(z["dets_" + b]).astype(np.uint8),
                         "obs": np.asarray(z["obs_" + b]).reshape(-1).astype(np.uint8),
                         "rec": np.asarray(z["row_record_" + b]).astype(np.int64)}) for b in bases)
    members = {}
    if hits_json and os.path.isfile(hits_json):
        hj = read_json(hits_json)
        for b, lst in (hj.get("rows") or {}).items():
            members[b] = dict((int(it["record"]), list(it["members"])) for it in lst)
    man = read_json(os.path.join(dump, "MANIFEST.json"))
    S["manifest"] = dict((k, man.get(k)) for k in ("device", "variants", "shots", "calib_shots", "deployed_tier",
                                                   "compiled_mode_confirmed", "exact_tier_complete", "nvidia_commit",
                                                   "shots_file", "shots_file_sha256", "problems"))
    if man.get("shots_file_sha256") not in (None, S["hits_file_sha256"]):
        S["hard"].append("the dump was made from another hits file (SHA-256 %s, this one %s)"
                         % (man.get("shots_file_sha256"), S["hits_file_sha256"]))
    if not man.get("shots_file_sha256"):
        S["hard"].append("the dump does not say it was made with --shots-file: its shots are not the hits")
    if no_zero_row and man.get("no_zero_row") is not True:
        S["incomplete"].append("--no-zero-row was asked, but the dump does not say it was made with "
                               "reference_dump.py --no-zero-row")
        S["flags"].append("THE DUMP DOES NOT SAY THAT NVIDIA'S CODE RAN ON THE HITS ONLY (no 'no_zero_row' in MANIFEST.json)")
    cases = list(man.get("cases") or [])
    if not cases:
        S["incomplete"].append("the dump holds no finished case")
    # what reference_dump.py itself recorded as missing or failed (a crashed case, a run that did not
    # finish, a compiled mode not confirmed): never read as "done"
    for prob in (man.get("problems") or []):
        S["incomplete"].append("reference_dump.py recorded a problem: %s" % (prob,))
    examined_pk = set()          # the p of the cases that NVIDIA's module finished (MANIFEST 'cases')
    outcome = {}                 # (basis, p key) -> {run name -> (pipe_ok, pm_ok, counts_as_shipped)}
    net_cache = {}               # (basis, d, T) -> my copy on the distinct hits, mapped back to every row

    def my_network(basis, d, T):
        """My copy (double precision, and the 16-bit emulation when asked) on the DISTINCT hits of
        one basis, computed once (it does not depend on p) and mapped back to every row."""
        key = (basis, int(d), int(T))
        if key in net_cache:
            return net_cache[key]
        dets, obs, rec = rows[basis]["dets"], rows[basis]["obs"], rows[basis]["rec"]
        _u, first, inv = np.unique(rec, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        if not (np.array_equal(dets[first][inv], dets) and np.array_equal(obs[first][inv], obs)):
            raise RuntimeError("basis %s: in the hits file, two rows of the same hit differ" % (basis,))
        ud = np.ascontiguousarray(dets[first])
        nu = int(ud.shape[0])
        nvox_ = 4 * int(T) * int(d) * int(d)
        o = pipeline.run_network(net, ud, int(d), int(T), basis, mode="f64", keep_logits=nu)
        c = {"inv": inv, "n_distinct": nu, "pre_L": o["pre_L"], "residual": o["residual"],
             "bits": unpack_bits(o["dec_packed"], nvox_).astype(bool)[inv],
             "lg": o["logits"].reshape(nu, nvox_)[inv], "emu_bits": None}
        if lp_mode:
            e = pipeline.run_network(net, ud, int(d), int(T), basis, mode=lp_mode, bias_mode=lp_bias)
            c["emu_bits"] = unpack_bits(e["dec_packed"], nvox_).astype(bool)[inv]
        net_cache[key] = c
        return c

    for case in cases:
        cdir = os.path.join(dump, case)
        try:
            info = read_json(os.path.join(cdir, "case.json"))
        except Exception as exc:
            S["incomplete"].append("case %s: case.json unreadable (%r)" % (case, exc))
            continue
        p = float(info["p"])
        d, T = int(info["distance"]), int(info["n_rounds"])
        pk = "%g" % (p,)
        examined_pk.add(pk)
        nvox = 4 * T * d * d
        for basis in bases:
            key = "%s/%s" % (case, basis)
            R = {"p": p, "basis": basis, "runs": {}}
            S["cases"][key] = R
            binfo = None
            try:
                binfo = (info.get("bases") or {}).get(basis)
                if binfo is None:
                    S["incomplete"].append("%s: the dump has no basis %s" % (case, basis))
                    continue
                if no_zero_row and int(binfo.get("n_aux", 0) or 0) != 0:
                    S["incomplete"].append("%s: --no-zero-row was asked, but the dump holds %s auxiliary rows"
                                           % (key, binfo.get("n_aux")))
                    S["flags"].append("%s: NVIDIA'S CODE RAN ON %s ROWS THAT ARE NOT HITS" % (key, binfo.get("n_aux")))
                bdir = os.path.join(cdir, basis)
                dets, obs = rows[basis]["dets"], rows[basis]["obs"]
                n = int(dets.shape[0])
                nv_dets = _np_load(os.path.join(bdir, "dets.npy")).astype(np.uint8)
                nv_obs = _np_load(os.path.join(bdir, "obs.npy")).reshape(-1).astype(np.uint8)
                if nv_dets.shape != dets.shape or not np.array_equal(nv_dets, dets) or not np.array_equal(nv_obs, obs):
                    raise Hard("%s: the dump's test shots are not the rows of the hits file" % (key,))
                c_path = os.path.join(bdir, "circuit_nvidia_raw.txt")
                if not os.path.isfile(c_path):
                    raise Missing("the dump lacks %s: a run of NVIDIA's did not finish" % (c_path,))
                with open(c_path, "r", encoding="utf-8") as f:
                    ref_c = stim.Circuit(f.read())
                mine_c = circuit.build_circuit(d, T, basis, p=p)
                if mine_c != ref_c:
                    alt = circuit.build_circuit(d, T, basis, noise=info["noise_model"]) if info.get("noise_model") else None
                    if alt is not None and alt == ref_c:
                        mine_c = alt
                        S["flags"].append("%s: NVIDIA's circuit is my circuit built from its 25 noise parameters, not "
                                          "from the single-p mapping of p=%g" % (key, p))
                    else:
                        raise Hard("CIRCUIT MISMATCH %s: NVIDIA's circuit is not my circuit; the hits' syndromes would "
                                   "not mean the same thing" % (key,))
                matcher = pipeline.build_matcher(mine_c)[0]
                tx = _np_load(os.path.join(bdir, "trainX_all.npy"))
                if tx.shape != (n, 4, T, d, d) or not np.array_equal(encode.encode(dets, d, T, basis), tx):
                    raise Hard("INPUT MISMATCH %s: NVIDIA's network input differs from mine" % (key,))
                mc = my_network(basis, d, T)
                my_final = (mc["pre_L"] ^ pipeline.pm_decode(matcher, mc["residual"])).astype(np.uint8)[mc["inv"]]
                my_base = pipeline.pm_decode(matcher, dets)
                nv_base = _np_load(os.path.join(bdir, "pm_baseline_pred.npy")).reshape(-1).astype(np.uint8)
                if not np.array_equal(my_base, nv_base):
                    raise Hard("MATCHER MISMATCH %s: PyMatching alone differs between the driver and my copy on %d rows"
                               % (key, int((my_base != nv_base).sum())))
                pm_ok = nv_base == obs
                R["runs"]["mine_f64"] = {"status": "ok", "pipeline_failures": int((my_final != obs).sum()),
                                         "distinct_rows_computed": mc["n_distinct"]}
                outc = outcome.setdefault((basis, pk), {})
                outc["mine_f64"] = (my_final == obs, pm_ok, None)
                decm = encode.decision_voxel_mask(d, T, basis).reshape(-1)
                my_bits = mc["bits"]
                my_lg = mc["lg"]
                emu_bits = mc["emu_bits"]
                for name in VARIANTS:
                    st = (binfo.get("variants") or {}).get(name)
                    if not st or st.get("status") != "ok":
                        R["runs"][name] = {"status": (st or {}).get("status", "missing"), "error": (st or {}).get("error")}
                        S["incomplete"].append("%s: NVIDIA's run %s did not finish (%s)" % (key, name, R["runs"][name]["status"]))
                        continue
                    vd = os.path.join(bdir, name)
                    dec = _np_load(os.path.join(vd, "decisions_packed.npy"))
                    res = _np_load(os.path.join(vd, "residual.npy")).astype(np.uint8)
                    pre = _np_load(os.path.join(vd, "preL.npy")).reshape(-1).astype(np.uint8)
                    pm = _np_load(os.path.join(vd, "pm_residual_pred.npy")).reshape(-1).astype(np.uint8)
                    fin = _np_load(os.path.join(vd, "final_pred.npy")).reshape(-1).astype(np.uint8)
                    lg = _np_load(os.path.join(vd, "logits_first.npy"))
                    aux_dec = None if no_zero_row else _np_load(os.path.join(vd, "aux_decisions_packed.npy"))
                    if dec.shape != (n, (nvox + 7) // 8) or res.shape != dets.shape or pre.shape != (n,) \
                            or pm.shape != (n,) or fin.shape != (n,):
                        raise Hard("%s %s: arrays of unexpected shape" % (key, name))
                    nv_bits = unpack_bits(dec, nvox)
                    pre_m, res_m = pipeline.postprocess(dets, nv_bits.reshape(n, 4, T, d, d), d, T, basis)
                    if not (np.array_equal(pre_m, pre) and np.array_equal(res_m, res)):
                        raise Hard("POST-PROCESSING MISMATCH %s %s: my post-processing of NVIDIA's decisions does not "
                                   "give NVIDIA's residual and pre_L" % (key, name))
                    if not np.array_equal(pipeline.pm_decode(matcher, res), pm):
                        raise Hard("MATCHER MISMATCH %s %s: my matcher on NVIDIA's residual differs" % (key, name))
                    if not np.array_equal(pre ^ pm, fin):
                        raise Hard("%s %s: NVIDIA's final prediction is not pre_L XOR PyMatching(residual)" % (key, name))
                    k = int(min(lg.shape[0], n))
                    thr = (lg[:k].astype(np.float64) >= 0.0).reshape(k, nvox).astype(np.uint8)
                    if not np.array_equal(thr, nv_bits[:k]):
                        raise Hard("%s %s: NVIDIA's decisions are not (logits >= 0)" % (key, name))
                    nvb = nv_bits.astype(bool)
                    diff = (nvb != my_bits) & decm[None, :]
                    absl = np.abs(my_lg)
                    out_m = diff & (absl > float(margin))
                    in_m = diff & (absl <= float(margin))
                    run = {"status": "ok", "logits_dtype": st.get("logits_dtype"),
                           "deployed_arithmetic": st.get("deployed_arithmetic"),
                           "torch_compile_confirmed": st.get("torch_compile_confirmed"),
                           "decisions_differing_from_my_f64": int(diff.sum()),
                           "of_which_outside_the_margin": int(out_m.sum()), "of_which_inside_the_margin": int(in_m.sum()),
                           "pipeline_failures": int((fin != obs).sum())}
                    if emu_bits is not None and name in DEPLOYED:
                        run["decisions_differing_from_my_16_bit_emulation (information)"] = int(
                            ((nvb != emu_bits) & decm[None, :]).sum())
                    if name == "fp64":
                        if k < n:
                            raise Hard("%s fp64: the dump holds the logits of only %d of %d rows" % (key, k, n))
                        dl = np.abs(lg[:n].astype(np.float64).reshape(n, nvox) - my_lg)
                        tol = LOGIT_ATOL + LOGIT_RTOL * np.abs(lg[:n].astype(np.float64).reshape(n, nvox))
                        run["largest_logit_difference"] = float(dl.max()) if dl.size else 0.0
                        if (dl > tol).any():
                            raise Hard("REAL DIFFERENCE (rule 1a) %s: NVIDIA's double-precision logits differ from mine "
                                       "by up to %.3e" % (key, float(dl.max())))
                        if diff.any():
                            raise Hard("REAL DIFFERENCE (rule 1a) %s: %d decisions of NVIDIA's double precision differ "
                                       "from mine" % (key, int(diff.sum())))
                    elif out_m.any():
                        raise Hard("REAL DIFFERENCE (rule 1b) %s %s: %d decisions differ from my double precision "
                                   "outside the margin %.6g" % (key, name, int(out_m.sum()), float(margin)))
                    elif in_m.any():
                        S["flags"].append("%s %s: %d decisions differ from my double precision inside the margin "
                                          "(reported)" % (key, name, int(in_m.sum())))
                    if aux_dec is not None:
                        zb = unpack_bits(aux_dec[0:1], nvox)[0].astype(bool)
                        run["zero_syndrome_decisions_equal_to_1"] = int((zb & decm).sum())
                        if run["zero_syndrome_decisions_equal_to_1"]:
                            raise Hard("STOP RULE 2 %s %s: NVIDIA's module proposes a correction on the zero syndrome"
                                       % (key, name))
                    else:
                        run["zero_syndrome_decisions_equal_to_1"] = None      # session 4: not asked (--no-zero-row)
                    shipped = None
                    if name in DEPLOYED:
                        shipped = bool(st.get("deployed_arithmetic")) and (
                            name != "asshipped" or st.get("torch_compile_confirmed") is True)
                        run["counts_as_shipped"] = shipped
                        if not shipped:
                            S["incomplete"].append("%s %s: not in NVIDIA's deployed arithmetic, or the compiled mode is "
                                                   "not confirmed" % (key, name))
                    R["runs"][name] = run
                    outc["nvidia_" + name if name == "fp64" else name] = (fin == obs, pm_ok, shipped)
                for tag, want_on in RUNNERS:
                    rname = "runner_" + tag
                    r = (info.get("runner_unmodified") or {}).get(tag)
                    if not r or r.get("status") != "ok":
                        R["runs"][rname] = {"status": (r or {}).get("status", "missing"), "error": (r or {}).get("error")}
                        S["incomplete"].append("%s: NVIDIA's unmodified program (%s) did not finish" % (key, tag))
                        continue
                    rdir = os.path.join(cdir, "runner_unmodified_%s" % (tag,))
                    obs_r = _np_load(os.path.join(rdir, "%s_observables.npy" % (basis,))).reshape(-1).astype(np.uint8)
                    base_r = _np_load(os.path.join(rdir, "%s_pymatching_predictions.npy" % (basis,))).reshape(-1).astype(np.uint8)
                    fin_r = _np_load(os.path.join(rdir, "%s_ising_decoding_pymatching_predictions.npy" % (basis,))
                                     ).reshape(-1).astype(np.uint8)
                    res_r = _np_load(os.path.join(rdir, "%s_predecoder_residual_detectors.npy" % (basis,)))
                    if obs_r.shape != (n,) or not np.array_equal(obs_r, obs):
                        raise Hard("%s %s: the unmodified program's observables are not the hits'" % (key, rname))
                    if base_r.shape != (n,) or fin_r.shape != (n,):
                        raise Hard("%s %s: arrays of unexpected shape" % (key, rname))
                    shipped = r.get("compile_reported_on") is want_on
                    run = {"status": "ok", "method": r.get("method"), "compile_reported_on": r.get("compile_reported_on"),
                           "counts_as_shipped": shipped, "pipeline_failures": int((fin_r != obs).sum()),
                           "pymatching_alone_differs_from_the_driver": int((base_r != nv_base).sum())}
                    hooked = "asshipped" if tag == "compile1" else "asshipped_nocompile"
                    if os.path.isfile(os.path.join(bdir, hooked, "residual.npy")) and res_r.shape == dets.shape:
                        run["residual_rows_differing_from_hooked_%s (information)" % (hooked,)] = int(
                            (res_r.astype(np.uint8) != np.load(os.path.join(bdir, hooked, "residual.npy"),
                                                               allow_pickle=False).astype(np.uint8)).any(axis=1).sum())
                    if not shipped:
                        S["incomplete"].append("%s %s: NVIDIA's log line does not confirm torch.compile=%s"
                                               % (key, rname, "on" if want_on else "off"))
                    R["runs"][rname] = run
                    outc[rname] = (fin_r == obs, base_r == obs, shipped)
            except Hard as exc:
                S["hard"].append(str(exc))
                log("HARD: %s" % (exc,))
            except Missing as exc:
                # a run that did not finish is NOT a difference of NVIDIA's module: incomplete (exit 7)
                S["incomplete"].append("%s: %s (status of NVIDIA's runs of this basis in case.json: %s)"
                                       % (key, exc, _run_statuses(binfo)))
                log("INCOMPLETE: %s: %s" % (key, exc))
            except Exception as exc:
                # a program error is NOT a difference of NVIDIA's module: listed apart (exit 9)
                S["errors"].append("%s: program error %s: %s" % (key, type(exc).__name__, exc))
                log("PROGRAM ERROR: %s: %r" % (key, exc))

    # ---- every p of the search must have a finished case of NVIDIA's module (round 3, R2-R2-r2-1) ----
    if expected_pk is not None:
        for pk in expected_pk:
            if pk not in examined_pk:
                S["incomplete"].append("no finished case of NVIDIA's module at p=%s (step 04 was cut by its time "
                                       "limit, or that case crashed: see the problems recorded by reference_dump.py); "
                                       "the hits are not judged at that p" % (pk,))

    # ---- per hit ------------------------------------------------------------------------------
    any_confirmed = False
    csv_path = os.path.join(out, "confirm_hits.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["basis", "record", "members", "p", "mine_f64", "nvidia_fp64"] + list(AS_SHIPPED_RUNS)
                   + ["confirmed_as_shipped", "copies_agree"])
        for basis in bases:
            rec = rows[basis]["rec"]
            uniq = list(dict.fromkeys(int(r) for r in rec))
            S["hits"][basis] = []
            for h in uniq:
                idx = np.flatnonzero(rec == h)
                item = {"record": h, "members": members.get(basis, {}).get(h), "copies": int(len(idx)), "per_p": {}}
                for (b2, pk), runs in sorted(outcome.items()):
                    if b2 != basis:
                        continue
                    e = {}
                    agree_all = True
                    for rn, (pipe_ok, pmok, _sh) in runs.items():
                        holds, agree = _holds(pipe_ok, pmok, idx)
                        e[rn] = holds
                        agree_all = agree_all and agree
                        if not agree:
                            S["flags"].append("basis %s p=%s hit %d: the %d copies give different results in run %s"
                                              % (basis, pk, h, len(idx), rn))
                    present = [rn for rn in AS_SHIPPED_RUNS if rn in runs and runs[rn][2] is True]
                    if any(not e[rn] for rn in present):
                        conf = False            # an as-shipped run in which the hit does not hold
                    elif len(present) == len(AS_SHIPPED_RUNS):
                        conf = True
                    else:
                        conf = None
                    e["confirmed_as_shipped"] = conf
                    e["copies_agree"] = agree_all
                    item["per_p"][pk] = e
                    any_confirmed = any_confirmed or conf is True
                    w.writerow([basis, h, " ".join(str(m) for m in (item["members"] or [])), pk,
                                e.get("mine_f64"), e.get("nvidia_fp64")] + [e.get(rn) for rn in AS_SHIPPED_RUNS]
                               + [conf, agree_all])
                vals = [v["confirmed_as_shipped"] for v in item["per_p"].values()]
                # a p of the search at which NVIDIA's module was not examined for this basis: a hit not
                # confirmed at another p is "not decided" (None), never "does not hold" (False)
                not_examined = [pk for pk in (expected_pk or []) if pk not in item["per_p"]]
                if not_examined:
                    item["p_not_examined_by_nvidia"] = not_examined
                item["confirmed_as_shipped_at_some_p"] = (True if any(v is True for v in vals) else
                                                          (None if any(v is None for v in vals) or not vals
                                                           or not_examined else False))
                S["hits"][basis].append(item)
    S["hits_examined"] = int(sum(len(v) for v in S["hits"].values()))
    S["hits_confirmed_as_shipped"] = int(sum(1 for v in S["hits"].values() for it in v
                                             if it["confirmed_as_shipped_at_some_p"] is True))
    if S["hard"]:
        code, verdict = EXIT_ERROR, ("A REAL DIFFERENCE, AN INCONSISTENCY OF NVIDIA'S ARRAYS OR STOP RULE 2 ON NVIDIA'S "
                                     "MODULE: see 'hard' (REGLAS_DE_PARADA.md: a real difference stops everything)")
    elif any_confirmed:
        code, verdict = EXIT_CONFIRMED, ("AT LEAST ONE HIT HOLDS IN ALL FOUR OF NVIDIA'S AS-SHIPPED RUNS: still only a "
                                         "candidate for a case (rule 4 asks for steps 3 and 4 of the plan)"
                                         + ("; the comparison also had program errors on other cases (see 'errors')"
                                            if S["errors"] else ""))
    elif S["errors"]:
        code, verdict = EXIT_PROGRAM_ERROR, ("INCOMPLETE: THE COMPARISON COULD NOT BE COMPLETED, A PROGRAM ERROR (see "
                                             "'errors'; not a difference of NVIDIA's module); no hit confirmed")
    elif S["incomplete"]:
        code, verdict = EXIT_INCOMPLETE, ("INCOMPLETE: a run of NVIDIA's (or every run at a p of the search) is missing "
                                          "or not as shipped; no hit confirmed")
    else:
        code, verdict = EXIT_OK, "NO HIT HOLDS IN NVIDIA'S AS-SHIPPED RUNS"
    S["verdict"] = verdict
    S["exit_code"] = code
    S["seconds"] = time.time() - t0
    S["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(os.path.join(out, "confirm_summary.json"), S)
    L = ["CONFIRMATION OF THE HITS WITH NVIDIA'S MODULE (PLAN_SESION_2.md section 2, step 2)",
         "verdict: %s (exit code %d)" % (verdict, code),
         "hits examined: %d; confirmed as shipped at some p: %d" % (S["hits_examined"], S["hits_confirmed_as_shipped"]),
         "margin of rule 1b used: %.9g" % (float(margin),)]
    for t in S["hard"]:
        L.append("HARD: " + t)
    for t in S["errors"][:40]:
        L.append("PROGRAM ERROR: " + t)
    for t in S["incomplete"][:40]:
        L.append("incomplete: " + t)
    for t in S["flags"][:40]:
        L.append("flag: " + t)
    for basis in bases:
        for it in S["hits"].get(basis, [])[:50]:
            L.append("basis %s hit record %d members %s: %s" % (
                basis, it["record"], it["members"],
                "; ".join(["p=%s: %s" % (pk, ", ".join("%s=%s" % (k, v) for k, v in sorted(e.items())))
                           for pk, e in sorted(it["per_p"].items())]
                          + ["p=%s: not examined by NVIDIA's module" % (pk,)
                             for pk in it.get("p_not_examined_by_nvidia", [])])))
    with open(os.path.join(out, "confirm_table.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    for line in L:
        print(line)
    return code, S


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare the hits through NVIDIA's module (a reference dump made with "
                                             "--shots-file) with my copy.")
    ap.add_argument("--dump", required=True, help="output folder of reference_dump.py --shots-file")
    ap.add_argument("--hits-npz", required=True, help="<tag>_hits_for_nvidia.npz of search_multi.py")
    ap.add_argument("--hits-json", default=None, help="<tag>_hits_for_nvidia.json (members of every hit)")
    ap.add_argument("--weights", required=True, help="the Fast .safetensors file (my copy)")
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare-summary", default=None,
                    help="session 1's compare_summary.json: the margin of rule 1b and the emulation are read from it")
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--ps", default=None,
                    help="the p of the search, separated by commas (run_session2.sh passes 0.006,0.003): a p without a "
                         "finished case of NVIDIA's module makes the comparison INCOMPLETE, never 'no hit holds'")
    ap.add_argument("--any-shape", action="store_true", help="accept a checkpoint that is not a released shape (tests)")
    ap.add_argument("--no-zero-row", action="store_true",
                    help="session 4: the dump was made with reference_dump.py --no-zero-row; the zero-syndrome row is "
                         "not asked for (without the switch nothing changes)")
    ap.add_argument("--no-emulation", action="store_true",
                    help="session 4: skip my 16-bit emulation (information only) to save time with many hits")
    args = ap.parse_args(argv)
    ps = None
    if args.ps is not None:
        try:
            ps = [float(t) for t in args.ps.split(",") if t.strip()]
        except ValueError:
            ps = []
        if not ps:
            print("ERROR: --ps must be numbers separated by commas (got %r)" % (args.ps,))
            return EXIT_USAGE
    for path in (args.weights, args.hits_npz, os.path.join(args.dump, "MANIFEST.json")):
        if not os.path.isfile(path):
            print("ERROR: not found: %s" % (path,))
            return EXIT_USAGE
    net = model.load_net(args.weights, require_release_shape=not args.any_shape, expect_sha256=args.expect_sha256)
    margin, lp_mode, lp_bias = None, None, "separate"
    if args.compare_summary:
        try:
            cs = read_json(args.compare_summary)
            m = (cs.get("margins") or {}).get("fast_d9_T9")
            if m is not None:
                margin = float(m)
            em = (cs.get("emulation") or {}).get("fast") or {}
            if em.get("mode") in ("fp16", "bf16"):
                lp_mode = em["mode"]
            if em.get("bias_mode") in model.BIAS_MODES:
                lp_bias = em["bias_mode"]
        except Exception as exc:
            log("WARNING: could not read %s (%r)" % (args.compare_summary, exc))
    if margin is None:
        margin = float(args.margin) if args.margin is not None else DEFAULT_MARGIN
    if lp_mode is None:
        lp_mode = "fp16"
    if args.no_emulation:
        lp_mode = None                       # session 4: the emulation is information only; skipped when asked
    code, _s = confirm(net, args.dump, args.hits_npz, args.out, margin, lp_mode=lp_mode, lp_bias=lp_bias,
                       hits_json=args.hits_json, ps=ps, no_zero_row=args.no_zero_row)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(EXIT_PROGRAM_ERROR)          # a program error, not a difference of NVIDIA's module
