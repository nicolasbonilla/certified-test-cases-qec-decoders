# -*- coding: utf-8 -*-
"""
p6_compare.py -- verdict of the resume gate (preregistration Section 8.4).  Compares three runs of the same arm and seed:
  A  uninterrupted,  A2  uninterrupted again (run-to-run determinism),  B  killed after a checkpoint and resumed.
PASS only if A2 == A and B == A bit for bit: training weights, EMA weights, Lion state, fixed metric (BCE hex and
logits sha256), NVIDIA's final validation BCE.  Otherwise it reports the maximum absolute weight difference, the
tensor where it is largest, the first micro-step where the per-update traces part, and every operation that PyTorch
flagged as lacking a deterministic implementation.  Nothing is hidden: the full JSON goes to the job's output.

Usage: p6_compare.py --a DIR --a2 DIR --b DIR --out resume_test.json
       (each DIR holds ckpt/final/{FINAL.json, ema_fp32.pt, train_fp32.pt} and out/{p6_trace.jsonl, ...})
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jlines(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def final_of(d):
    p = os.path.join(d, "ckpt", "final", "FINAL.json")
    return jload(p) if os.path.exists(p) else None


def key_facts(f):
    h = f["hashes"]
    return {"train_tensors_sha256": h["train_tensors_sha256"], "ema_tensors_sha256": h["ema_tensors_sha256"],
            "optimizer_sha256": h["optimizer_sha256"], "fixed_metric_bce_hex": f["fixed_metric"]["bce_hex"],
            "fixed_metric_logits_sha256": f["fixed_metric"]["logits_sha256"],
            "fixed_metric_batch_sha256": f["fixed_metric"]["batch_sha256"],
            "last_validation_bce_hex": f.get("last_validation_bce_hex"), "g": f["g"],
            "global_step": f["global_step"], "scaler": f.get("scaler"),
            "scheduler_last_epoch": f.get("scheduler_last_epoch")}


def weight_diff(d1, d2, name):
    import torch
    s1 = torch.load(os.path.join(d1, "ckpt", "final", name), map_location="cpu", weights_only=True)
    s2 = torch.load(os.path.join(d2, "ckpt", "final", name), map_location="cpu", weights_only=True)
    worst, rows = (None, -1.0), []
    for k in sorted(set(s1) | set(s2)):
        if k not in s1 or k not in s2 or s1[k].shape != s2[k].shape:
            rows.append({"tensor": k, "problem": "missing or shape differs"})
            continue
        diff = (s1[k].double() - s2[k].double()).abs()
        mx = float(diff.max()) if diff.numel() else 0.0
        n = int((diff > 0).sum())
        rows.append({"tensor": k, "max_abs_diff": mx, "n_differing": n, "numel": int(diff.numel())})
        if mx > worst[1]:
            worst = (k, mx)
    return {"file": name, "max_abs_diff": worst[1], "tensor_with_max": worst[0], "per_tensor": rows}


def trace_map(d):
    """last record per micro-step g, and the g values recorded twice with different content (killed + recomputed)"""
    recs = jlines(os.path.join(d, "out", "p6_trace.jsonl"))
    last, dup_conflicts, seen = {}, [], {}
    for r in recs:
        g = r["g"]
        if g in seen and seen[g] != r:
            dup_conflicts.append({"g": g, "first": seen[g], "again": r})
        seen.setdefault(g, r)
        last[g] = r
    return last, dup_conflicts


def first_trace_divergence(t1, t2):
    for g in sorted(set(t1) & set(t2)):
        if t1[g] != t2[g]:
            return {"g": g, "x": t1[g], "y": t2[g]}
    return None


def ckpt_hashes(d):
    return {r["g"]: r["weights_sha256"] for r in jlines(os.path.join(d, "out", "p6_checkpoints.jsonl"))}


def nondet(d):
    out = {}
    for p in glob.glob(os.path.join(d, "out", "nondeterminism_rank*.txt")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                k, _, where = line.rstrip("\n").partition("\t")
                out.setdefault(k, where)
    return out


def compare_pair(x, y, fx, fy):
    kx, ky = key_facts(fx), key_facts(fy)
    same = {k: kx[k] == ky[k] for k in kx}
    res = {"identical": all(same.values()), "fields_equal": same}
    if not (same["train_tensors_sha256"] and same["ema_tensors_sha256"]):
        res["weights"] = [weight_diff(x, y, "train_fp32.pt"), weight_diff(x, y, "ema_fp32.pt")]
    tx, _ = trace_map(x)
    ty, _ = trace_map(y)
    res["first_trace_divergence"] = first_trace_divergence(tx, ty)
    hx, hy = ckpt_hashes(x), ckpt_hashes(y)
    common = sorted(set(hx) & set(hy))
    res["checkpoints_compared"] = len(common)
    res["first_checkpoint_weight_divergence_g"] = next((g for g in common if hx[g] != hy[g]), None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--a2", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-resumes", type=int, default=1, help="resume events B must show (gate: 2)")
    ap.add_argument("--kills", type=int, default=None, help="kills actually done on B (gate: must equal 2)")
    a = ap.parse_args()
    fa, fa2, fb = final_of(a.a), final_of(a.a2), final_of(a.b)
    rep = {"what": "resume gate: uninterrupted (A, A2) vs killed-and-resumed (B), same arm and seed",
           "complete": {"A": fa is not None, "A2": fa2 is not None, "B": fb is not None}}
    ev_b = jlines(os.path.join(a.b, "out", "p6_events.jsonl"))
    resumes = [e for e in ev_b if e.get("event") == "resumed"]
    rep["B_resume_events"] = resumes
    nd = {}
    for d in (a.a, a.a2, a.b):
        nd.update(nondet(d))
    rep["ops_flagged_nondeterministic_by_pytorch"] = nd
    _, dup_b = trace_map(a.b)
    rep["B_steps_recomputed_after_kill_that_differ"] = dup_b[:20]
    if not all(rep["complete"].values()):
        rep["verdict"] = "INVALID"
        rep["reason"] = "a run did not finish (see its log)"
    elif len(resumes) < a.expect_resumes or (a.kills is not None and a.kills < a.expect_resumes):
        rep["verdict"] = "INVALID"
        rep["reason"] = ("run B shows %d resume event(s) and %s kill(s); %d of each are required"
                         % (len(resumes), a.kills, a.expect_resumes))
    elif any(int(e.get("g", 0)) >= int(fa["g"]) for e in resumes):
        rep["verdict"] = "INVALID"
        rep["reason"] = "a resume happened at the end of the run (micro-step >= %s): mid-run resume not tested" % fa["g"]
    else:
        rep["A_vs_A2"] = compare_pair(a.a, a.a2, fa, fa2)
        rep["A_vs_B"] = compare_pair(a.a, a.b, fa, fb)
        if not rep["A_vs_A2"]["identical"]:
            rep["verdict"] = "FAIL"
            rep["reason"] = ("two uninterrupted runs differ: training itself is not bitwise reproducible here; "
                             "resume cannot be exact (see weights max_abs_diff and the flagged ops)")
        elif not rep["A_vs_B"]["identical"] or dup_b:
            rep["verdict"] = "FAIL"
            rep["reason"] = "the resumed run differs from the uninterrupted one (state not fully restored)"
        else:
            rep["verdict"] = "PASS"
            rep["reason"] = ("B (killed twice, resumed from micro-steps %s, the steps after each checkpoint "
                             "recomputed) equals A and A2 bit for bit" % [e.get("g") for e in resumes])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, sort_keys=True, default=str)
    print("RESUME_GATE_VERDICT=%s  %s" % (rep["verdict"], rep.get("reason", "")))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
