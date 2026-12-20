# -*- coding: utf-8 -*-
"""Pure tests (temp dir, no torch) of p6_verify_final.py, the DONE rule of the preregistration.  Run: python -B test_p6_verify_final.py"""
import copy
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p6_verify_final as vf  # noqa: E402

EXP = {"patch_diff_sha256": "p" * 64, "code_manifest_sha256": "c" * 64,
       "pool_arrays_sha256": {"certified": "a" * 64, "a5v3": "b" * 64}}


def make(d, files=(("ema_fp32.pt", b"E"), ("train_fp32.pt", b"T"), ("ema_fp16.safetensors", b"H")), **over):
    sha = {}
    for n, b in files:
        open(os.path.join(d, n), "wb").write(b)
        sha[n] = hashlib.sha256(b).hexdigest()
    run = {"arm": "A3", "seed": "1101", "frac": "0.0500", "n_samples": "20000000", "venue": "gcp-l4x1-shared",
           "patch_diff_sha256": "p" * 64, "code_manifest_sha256": "c" * 64, "pool_arrays_sha256": "a" * 64}
    strict = {"run": run, "world_size": 2, "deterministic": True, "lr": 3e-5, "enable_fp16": True,
              "batch_schedule": [2048, 2048], "shared_gpu": True, "backend": "gloo"}
    rec = {"format": "p6-final/1", "g": 4882, "global_step": 2430, "last_validation_bce_hex": (0.0034).hex(),
           "hashes": {"files_sha256": sha}, "fingerprint": {"strict": strict}, "ranks": []}
    for k, v in over.items():
        if k in strict:
            strict[k] = v
        elif k in run:
            run[k] = v
        else:
            rec[k] = v
    json.dump(rec, open(os.path.join(d, "FINAL.json"), "w"))
    return sha


def check(name, cond):
    print("%-62s %s" % (name, "ok" if cond else "FAIL"))
    return cond


def main():
    ok = True
    args = ("A3", "1101", "0.0500", "20000000", "gcp-l4x1-shared")
    with tempfile.TemporaryDirectory() as d:
        make(d)
        ok &= check("a complete, consistent run is DONE", vf.verify(d, *args, expected=EXP)[0])
        for name, over in (("world size 1 refused", {"world_size": 1}), ("determinism off refused", {"deterministic": False}),
                           ("lr 1e-4 refused", {"lr": 1e-4}), ("fp16 off refused", {"enable_fp16": False}),
                           ("NCCL on the shared venue refused", {"backend": "nccl"}),
                           ("other patch diff refused", {"patch_diff_sha256": "x" * 64}),
                           ("other code package refused", {"code_manifest_sha256": "x" * 64}),
                           ("other pool refused", {"pool_arrays_sha256": "x" * 64}),
                           ("wrong step count refused", {"g": 4000}), ("other seed refused", {"seed": "1102"})):
            make(d, **over)
            ok &= check(name, not vf.verify(d, *args, expected=EXP)[0])
        make(d)
        os.remove(os.path.join(d, "ema_fp16.safetensors"))
        ok &= check("missing fp16 export refused", not vf.verify(d, *args, expected=EXP)[0])
        sha = make(d)
        disc = {n: sha[n] for n in sha}
        for n in sha:
            os.remove(os.path.join(d, n))
        ok &= check("smoke test: discarded weights with recorded hashes are DONE",
                    vf.verify(d, *args, expected=EXP, discarded=disc)[0])
        bad = copy.deepcopy(disc)
        bad["ema_fp32.pt"] = "0" * 64
        ok &= check("smoke test: a wrong recorded hash is refused",
                    not vf.verify(d, *args, expected=EXP, discarded=bad)[0])
        make(d)
        open(os.path.join(d, "train_fp32.pt"), "wb").write(b"X")
        ok &= check("a changed weight file is refused", not vf.verify(d, *args, expected=EXP)[0])
    print("p6_verify_final: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
