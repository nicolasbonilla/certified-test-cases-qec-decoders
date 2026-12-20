# -*- coding: utf-8 -*-
"""
p6_verify_final.py -- is a training run DONE?  (preregistration Section 8.6; standard library only, no torch)

A run counts as DONE only if its final record verifies, whatever the exit code of the trainer (NVIDIA's own
end-of-run LER check runs after our final record and may crash; a segmentation fault there has been seen):
  * <final_dir>/FINAL.json exists, format p6-final/1;
  * ema_fp32.pt, train_fp32.pt AND ema_fp16.safetensors are listed with their SHA-256 and the files match (a smoke test
    that discarded its weights passes --discarded KERNEL_STATUS.json: the hashes recorded before deletion must match);
  * identity: arm, seed, f, N and venue in the fingerprint equal the expected ones;
  * study configuration: world size 2, determinism on, lr 3e-5, fp16 AMP on, per-GPU batch 2,048 from step 0,
    shared_gpu / backend consistent with the venue (gcp-l4x1-shared = shared + gloo; kaggle-t4x2, gcp-l4x2 = nccl);
  * with --expected EXPECTED_HASHES.json (the registered values): the patch-diff hash, the code-package
    manifest hash and, for arms with fixed examples, the pool hash equal the registered ones;
  * g (micro-steps per GPU) = floor(N / (2,048 x 2)) for a one-epoch run; a validation BCE was recorded.
Usage: p6_verify_final.py FINAL_DIR [--arm A3 --seed 1100 --frac 0.0500 --n-samples 20000000 --venue kaggle-t4x2]
                                    [--expected EXPECTED_HASHES.json] [--discarded KERNEL_STATUS.json] [--out v.json]
Exit 0 = DONE, 1 = not done (reasons printed and written).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

FILES = ("ema_fp32.pt", "train_fp32.pt", "ema_fp16.safetensors")
VENUE_MODE = {"gcp-l4x1-shared": (True, "gloo"), "kaggle-t4x2": (False, "nccl"), "gcp-l4x2": (False, "nccl")}
POOL_KIND = {"A3": "certified", "A4": "certified", "A3L2SP": "certified", "A3PCT": "certified", "A5": "a5v3"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def verify(final_dir, arm=None, seed=None, frac=None, n_samples=None, venue=None, world=2, per_gpu_batch=2048,
           expected=None, discarded=None):
    reasons, info = [], {}
    p = os.path.join(final_dir, "FINAL.json")
    if not os.path.isfile(p):
        return False, ["no FINAL.json in %s" % final_dir], info
    try:
        rec = json.load(open(p, encoding="utf-8"))
    except ValueError as e:
        return False, ["FINAL.json unreadable: %r" % (e,)], info
    if rec.get("format") != "p6-final/1":
        reasons.append("unexpected format %r" % rec.get("format"))
    files = (rec.get("hashes") or {}).get("files_sha256") or {}
    discarded = discarded or {}
    for name in FILES:
        want = files.get(name)
        if want is None:
            reasons.append("%s not listed in FINAL.json" % name)
            continue
        if str(want).startswith("EXPORT FAILED"):
            reasons.append("%s: %s" % (name, want))
            continue
        fp = os.path.join(final_dir, name)
        if os.path.isfile(fp):
            if sha256_file(fp) != want:
                reasons.append("%s SHA-256 differs from FINAL.json" % name)
        elif discarded.get(name) != want:
            reasons.append("%s missing (and not a discarded smoke-test file with the recorded hash)" % name)
    strict = (rec.get("fingerprint") or {}).get("strict") or {}
    run = strict.get("run") or {}
    for key, val in (("arm", arm), ("seed", seed), ("frac", frac), ("n_samples", n_samples), ("venue", venue)):
        if val is not None and str(run.get(key)) != str(val):
            reasons.append("fingerprint %s = %r, expected %r" % (key, run.get(key), val))
    if strict.get("world_size") != int(world):
        reasons.append("world size %r, expected %d" % (strict.get("world_size"), world))
    if strict.get("deterministic") is not True:
        reasons.append("determinism switches were not on")
    if abs(float(strict.get("lr", -1)) - 3e-5) > 1e-12:
        reasons.append("lr %r, expected 3e-5" % strict.get("lr"))
    if strict.get("enable_fp16") is not True:
        reasons.append("fp16 AMP was not on")
    if strict.get("batch_schedule") != [per_gpu_batch, per_gpu_batch]:
        reasons.append("batch schedule %r, expected [%d, %d]" % (strict.get("batch_schedule"), per_gpu_batch,
                                                                  per_gpu_batch))
    v = venue or run.get("venue")
    if v in VENUE_MODE:
        sh, be = VENUE_MODE[v]
        if strict.get("shared_gpu") is not sh or strict.get("backend") != be:
            reasons.append("venue %s needs shared_gpu=%s and backend %s; the run had %r / %r"
                           % (v, sh, be, strict.get("shared_gpu"), strict.get("backend")))
    if expected:
        for key in ("patch_diff_sha256", "code_manifest_sha256"):
            if expected.get(key) and run.get(key) != expected[key]:
                reasons.append("%s %r differs from the registered %s" % (key, run.get(key), expected[key]))
        kind = POOL_KIND.get(str(run.get("arm")))
        if kind and run.get("pool_arrays_sha256") != (expected.get("pool_arrays_sha256") or {}).get(kind):
            reasons.append("pool hash differs from the registered one (%s)" % kind)
    if n_samples is not None:
        want_g = int(n_samples) // (int(per_gpu_batch) * int(world))
        if int(rec.get("g", -1)) != want_g:
            reasons.append("g = %r micro-steps, expected %d" % (rec.get("g"), want_g))
    if rec.get("last_validation_bce_hex") is None:
        reasons.append("no validation BCE recorded")
    info = {"g": rec.get("g"), "global_step": rec.get("global_step"),
            "last_validation_bce": (float.fromhex(rec["last_validation_bce_hex"])
                                    if rec.get("last_validation_bce_hex") else None),
            "ema_tensors_sha256": (rec.get("hashes") or {}).get("ema_tensors_sha256"),
            "files_sha256": files, "nondeterminism_flagged": sorted({k for r in rec.get("ranks", [])
                                                                     for k in (r.get("nondeterminism") or {})})}
    return not reasons, reasons, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("final_dir")
    for k in ("arm", "seed", "frac", "n-samples", "venue", "expected", "discarded"):
        ap.add_argument("--" + k, default=None)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--per-gpu-batch", type=int, default=2048)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    exp = json.load(open(a.expected, encoding="utf-8")) if a.expected else None
    dis = None
    if a.discarded and os.path.exists(a.discarded):
        dis = json.load(open(a.discarded, encoding="utf-8")).get("smoke_weights_discarded_sha256")
    ok, reasons, info = verify(a.final_dir, a.arm, a.seed, a.frac, a.n_samples, a.venue, a.world, a.per_gpu_batch,
                               exp, dis)
    rep = {"done": ok, "reasons": reasons, "info": info}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
    print("P6_FINAL_VERIFIED=%s %s" % ("yes" if ok else "no", "; ".join(reasons)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
