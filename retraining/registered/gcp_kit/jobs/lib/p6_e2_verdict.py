# -*- coding: utf-8 -*-
"""
p6_e2_verdict.py -- verdict of the GPU equivalence check of the E2 programs on NVIDIA L4 (preregistration Section 6.2).

PASS only if
  (1) e2_ler_fast.py on the L4s reproduces, bit for bit, the frozen e2_ler.py model-role outputs "A0copy" of the
      frozen test lists (kaggle/resultados/2026-12-01_eval_test_gpu_v4): e2_equivalence.py
      says identical (every per-shot array, stopping points, event sums, per-point summaries), AND
  (2) for every (distance, basis) the GPU engine was really used ('cudnn', not the CPU fallback) and passed the frozen
      calibration rule: max |logit_engine - logit_f64| < tau/4 on 2,048 shots, with 0 shots differing from pure f64.
Second verdict, "frozen_program_L4_verdict" (required): the frozen e2_ler.py --role model on L4
reproduces A0copy bit for bit, with the same engine and calibration conditions; PASS lets the frozen program evaluate
on L4 (the frozen program on another GPU type than the T4).
Reported, not part of the verdicts: throughput (shots/s) of both programs on ~10^6 shots at d = 9, p = 0.003, the
bit-for-bit agreement of the two programs on that longer list, and the throughput probe (probe.json: 1 vs 2 processes,
threads, GPU and CPU utilisation).

Usage: p6_e2_verdict.py --equiv EQ.json --fast-summary S.json [--big-equiv E.json --big-a0-summary A.json
       --big-fast-summary F.json] [--frozen-equiv E.json --frozen-summary S.json] [--probe P.json] --env env.json
       --out e2_equiv.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

EXPECTED_CHECKS = ("d9_X", "d9_Z", "d13_X", "d13_Z")


def jl(p):
    return json.load(open(p, encoding="utf-8")) if p and os.path.exists(p) else None


def rate(summary, key):
    if not summary or key not in summary.get("points", {}):
        return None
    pt = summary["points"][key]
    return {"shots": pt["shots"], "seconds": pt["seconds"],
            "shots_per_s": round(pt["shots"] / pt["seconds"], 1) if pt["seconds"] else None}


def engine_checks(summary, reasons, what):
    checks = (summary or {}).get("agreement_checks", {})
    for k in EXPECTED_CHECKS:
        c = checks.get(k)
        if c is None:
            reasons.append("%s: no calibration for %s" % (what, k)); continue
        cal = c.get("calibration") or {}
        if c.get("engine") != "cudnn":
            reasons.append("%s: %s ran on engine %r, not the GPU engine" % (what, k, c.get("engine")))
        if not (cal.get("ok") and cal.get("max_abs_delta", 1.0) < cal.get("tau", 0.0) / 4.0):
            reasons.append("%s: %s calibration fails the tau/4 rule: %r" % (what, k, cal))
        if c.get("differ", 1) != 0:
            reasons.append("%s: %s: %s of 2,048 shots differ from pure f64" % (what, k, c.get("differ")))
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equiv", required=True); ap.add_argument("--fast-summary", required=True)
    ap.add_argument("--big-equiv"); ap.add_argument("--big-a0-summary"); ap.add_argument("--big-fast-summary")
    ap.add_argument("--frozen-equiv"); ap.add_argument("--frozen-summary"); ap.add_argument("--probe")
    ap.add_argument("--env"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eq, fs = jl(a.equiv), jl(a.fast_summary)
    rep = {"what": "GPU equivalence of e2_ler_fast.py on NVIDIA L4 (preregistration Section 6.2)",
           "env": jl(a.env)}
    reasons = []
    if eq is None or fs is None:
        reasons.append("equivalence or fast-program summary missing (program refused or crashed: see stdout files)")
    else:
        rep["equivalence_vs_frozen_A0copy"] = eq
        if not eq.get("identical"):
            reasons.append("e2_ler_fast on L4 differs from the frozen outputs")
        rep["calibration_and_agreement"] = engine_checks(fs, reasons, "fast")
        rep["f64_rechecks_by_basis"] = fs.get("f64_rechecks_by_basis")
    rep["verdict"] = "PASS" if not reasons else "FAIL"
    rep["reasons"] = reasons
    key = "s1101_d9_p0.003"
    big_a0, big_fast = jl(a.big_a0_summary), jl(a.big_fast_summary)
    rep["throughput_d9_p0.003_TEST_ONLY_scale_0.5"] = {
        "frozen_e2_ler_role_a0": rate(big_a0, key), "e2_ler_fast": rate(big_fast, key),
        "note": "seconds include start-up and the calibration; the list is the first half of seed 1101's registered list"}
    big_eq = jl(a.big_equiv)
    rep["longer_list_fast_vs_frozen_identical"] = None if big_eq is None else big_eq.get("identical")
    fe, fsum = jl(a.frozen_equiv), jl(a.frozen_summary)
    rep["frozen_program_on_L4_vs_T4_outputs_identical"] = None if fe is None else fe.get("identical")
    fr = []
    if fe is None or fsum is None:
        fr.append("frozen program on L4: equivalence or summary missing (see frozen_model_l4_stdout_a<attempt>.txt)")
    else:
        if not fe.get("identical"):
            fr.append("frozen e2_ler.py on L4 differs from the T4 outputs A0copy")
        rep["frozen_calibration_and_agreement"] = engine_checks(fsum, fr, "frozen")
        rep["frozen_f64_rechecks"] = fsum.get("f64_rechecks")
    rep["frozen_program_L4_verdict"] = "PASS" if not fr else "FAIL"
    rep["frozen_program_L4_reasons"] = fr
    rep["throughput_probe"] = jl(a.probe)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, sort_keys=True, default=str)
    print("E2_EQUIV_VERDICT=%s %s" % (rep["verdict"], "; ".join(reasons)))
    print("E2_FROZEN_L4_VERDICT=%s %s" % (rep["frozen_program_L4_verdict"], "; ".join(fr)))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
