#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PRIVATE Kaggle notebook (CPU only): the input of the rule for f (preregistration Sections 4.3 and 4.5) that needs an
evaluation --
"A3's training-split fix rate (fp16 EMA, E1 definition)" -- for the two pilot A3 models (seed 1100, f = 1 % and 5 %).
It runs the FROZEN eval_programs/e1_certified.py unchanged, collection d9_train only, on each model's
fp16-rounded EMA weights (final/ema_fp16.safetensors written by the training run; the program rounds to fp16 again,
which is the identity on them).  Pilot models are not results.
Inputs: the two pilot A3 training kernels' outputs (kernel_sources) and the study inputs dataset (code tarball).
Output: /kaggle/working/pilot_e1/e1_<job>.json and PILOT_E1.json (fixed / n per model).  Never raises.
The orchestrator fills the two job ids below.
"""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import traceback

JOBS = ["__JOB_F1__", "__JOB_F5__"]          # train-a3-s1100-f1, train-a3-s1100-f5
T0 = time.time()
RES = "/kaggle/working/pilot_e1"
CODE = "/tmp/p6/code"
os.makedirs(RES, exist_ok=True)
os.makedirs(CODE, exist_ok=True)
OUT = {"jobs": JOBS, "rule_input": "A3 training-split fix rate (fp16 EMA, E1 definition), preregistration Section 4.3"}


def log(m):
    line = "[%6.2f min] %s" % ((time.time() - T0) / 60, m)
    print(line, flush=True)
    open(os.path.join(RES, "log.txt"), "a").write(line + "\n")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def find(name, under="/kaggle/input"):
    return [os.path.join(r, name) for r, _d, fs in os.walk(under) if name in fs]


def main():
    tb = find("p6_code.tar.gz")
    with tarfile.open(tb[0], "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(CODE, filter="data")
        else:
            tf.extractall(CODE)
    rc = subprocess.run(["sha256sum", "--quiet", "-c", "STAGE_MANIFEST.sha256"], cwd=CODE).returncode
    OUT["code_manifest_ok"] = rc == 0
    if rc != 0:
        raise RuntimeError("code package differs from its manifest")
    pins = {}
    for line in open(os.path.join(CODE, "audit/gcp_kit/jobs/requirements_p6.txt"), encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            pins[line.split("==")[0].lower()] = line
    need = [pins[k] for k in ("numpy", "scipy", "stim", "pymatching", "gmpy2", "safetensors")]
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "-q"] + need, capture_output=True, text=True)
    OUT["pip"] = {"packages": need, "rc": r.returncode}
    import importlib.metadata as md            # record what actually ran (Kaggle's CPU torch is not pinned)
    OUT["versions"] = {"python": sys.version.split()[0]}
    for k in ("numpy", "scipy", "stim", "PyMatching", "gmpy2", "safetensors", "torch"):
        try:
            OUT["versions"][k] = md.version(k)
        except md.PackageNotFoundError:
            OUT["versions"][k] = None
    A = os.path.join(CODE, "audit")
    for job in JOBS:
        cands = [p for p in find("ema_fp16.safetensors") if ("/%s/" % job.replace("train-", "ideaa-p6-train-")) in p
                 or job in p]
        rec = {"job": job, "weights": cands}
        if len(cands) != 1:
            rec["error"] = "expected one ema_fp16.safetensors for %s, found %d" % (job, len(cands))
            OUT[job] = rec
            continue
        fin = json.load(open(os.path.join(os.path.dirname(cands[0]), "FINAL.json"), encoding="utf-8"))
        rec["weights_sha256"] = sha256(cands[0])
        rec["listed_in_FINAL"] = fin["hashes"]["files_sha256"].get("ema_fp16.safetensors") == rec["weights_sha256"]
        out = os.path.join(RES, "e1_%s.json" % job)
        cmd = [sys.executable, "-B", "-u", os.path.join(A, "eval_programs/e1_certified.py"), "--src",
               os.path.join(A, "release/src"), "--prep", os.path.join(A, "data_prep"), "--weights", cands[0],
               "--label", job, "--data-dir", os.path.join(A, "release/data"),
               "--split", os.path.join(A, "data_prep/split_d9_v2.json"),
               "--h1", os.path.join(A, "data_prep/h1_certified_sample.json"),
               "--overlap", os.path.join(A, "data_prep/overlap_report_d9.json"), "--out", out,
               "--collections", "d9_train"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        open(os.path.join(RES, "e1_%s_stdout.txt" % job), "w").write((p.stdout or "") + (p.stderr or ""))
        rec["rc"] = p.returncode
        if p.returncode == 0 and os.path.exists(out):
            s = json.load(open(out, encoding="utf-8")).get("summary", {}).get("d9_train", {})
            rec.update({"n": s.get("n"), "fixed": s.get("fixed"), "proof_not_concluded": s.get("proof_not_concluded")})
        OUT[job] = rec
        log("%s: %s" % (job, json.dumps({k: rec.get(k) for k in ("rc", "n", "fixed", "proof_not_concluded")})))


if __name__ == "__main__":
    try:
        main()
        OUT["status"] = "DONE"
    except Exception:  # noqa: BLE001
        OUT["status"] = "FAILED"
        OUT["error"] = traceback.format_exc()[-1500:]
    finally:
        json.dump(OUT, open(os.path.join(RES, "PILOT_E1.json"), "w"), indent=1, default=str)
        log("END %s" % OUT.get("status"))
