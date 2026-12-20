#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PRIVATE Kaggle notebook (GPU T4 x2): ONE training run of the study, through EXACTLY the code path of
the Google Cloud job: it unpacks the same code tarball (p6_code.tar.gz, built by gcp_kit/stage_tools.py, checked
against its STAGE_MANIFEST.sha256), rebuilds the same data folder (checked against DATA_MANIFEST.sha256), installs
the pinned versions of gcp_kit/jobs/requirements_p6.txt with pip (Kaggle has internet; differences from the pins are
recorded, never hidden), and then runs gcp_kit/jobs/train/job.sh unchanged with P6_PY_EXTERNAL=1 and
P6_VENUE=kaggle-t4x2.  Same patches (P1, P2h, P3, F1/F2, P4h, P4v, P5h, P6R), same determinism switches, same
checkpoint, trace and FINAL.json outputs.

A run is DONE only if its final record verifies (job.sh -> p6_verify_final.py), whatever the exit code of NVIDIA's
own end-of-run LER step.  After a verified run the intermediate *.ckpt files are removed from the output (their
sidecar JSON with the SHA-256 stay); the final weights (ema_fp32.pt, train_fp32.pt, ema_fp16.safetensors) stay in
this PRIVATE kernel's output.  SMOKE runs remove every weight file after verification (models discarded).

The orchestrator (orchestrator/p6_queue.py) writes a copy of this file per run with the four values below filled in.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

P6_JOB = "__P6_JOB__"                 # e.g. train-a3-s1100-f5
P6_ATTEMPT = "__P6_ATTEMPT__"         # 1, 2 (one retry at most)
P6_N_SAMPLES = "__P6_N_SAMPLES__"     # 20000000 for every study run (preregistration Section 4.4)
P6_SMOKE = "__P6_SMOKE__"             # "1": tiny test, weights discarded; "0": study run
P6_EXPECTED_CODE_MANIFEST = "__P6_EXPECTED_CODE_MANIFEST__"   # registered sha256 of STAGE_MANIFEST.sha256

T0 = time.time()
RES = "/kaggle/working/p6run"
W = "/tmp/p6"
CODE_DIR, DATA_DIR = os.path.join(W, "code"), os.path.join(W, "data")
CKPT_DIR, OUT_DIR = os.path.join(RES, "ckpt"), os.path.join(RES, "out")
for d in (RES, CODE_DIR, DATA_DIR, CKPT_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)
STATUS = {"job": P6_JOB, "attempt": P6_ATTEMPT, "n_samples": P6_N_SAMPLES, "smoke": P6_SMOKE == "1",
          "venue": "kaggle-t4x2"}


def log(m):
    line = "[%7.2f min] %s" % ((time.time() - T0) / 60, m)
    print(line, flush=True)
    with open(os.path.join(RES, "kernel_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(status=None):
    if status:
        STATUS["status"] = status
    STATUS["elapsed_min"] = round((time.time() - T0) / 60, 2)
    with open(os.path.join(RES, "KERNEL_STATUS.json"), "w", encoding="utf-8") as f:
        json.dump(STATUS, f, indent=1, default=str)


def sh(cmd, timeout=None, env=None, cwd=None, out=None):
    try:
        p = subprocess.run(cmd, timeout=timeout, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
        o, rc = p.stdout or "", p.returncode
    except subprocess.TimeoutExpired:
        o, rc = "[TIMEOUT]", -999
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(o)
    return rc, o


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def find_all(name):
    return [os.path.join(r, name) for r, _d, fs in os.walk("/kaggle/input") if name in fs]


def unpack_code():
    tb = find_all("p6_code.tar.gz")
    if tb:
        STATUS["code_tarball_sha256"] = sha256(tb[0])
        with tarfile.open(tb[0], "r:gz") as tf:
            for m in tf.getmembers():
                if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                    raise RuntimeError("unsafe tar member %r" % m.name)
            if hasattr(tarfile, "data_filter"):
                tf.extractall(CODE_DIR, filter="data")
            else:
                tf.extractall(CODE_DIR)
    else:                                  # Kaggle may have unpacked the archive itself
        man = find_all("STAGE_MANIFEST.sha256")
        if not man:
            raise RuntimeError("code package not found in /kaggle/input")
        shutil.rmtree(CODE_DIR)
        shutil.copytree(os.path.dirname(man[0]), CODE_DIR)
    STATUS["code_manifest_sha256"] = sha256(os.path.join(CODE_DIR, "STAGE_MANIFEST.sha256"))
    if STATUS["code_manifest_sha256"] != P6_EXPECTED_CODE_MANIFEST:      # inputs are locked to the registered package
        raise RuntimeError("code package %s is not the registered one %s" % (STATUS["code_manifest_sha256"],
                                                                            P6_EXPECTED_CODE_MANIFEST))


def assemble_data():
    man = find_all("DATA_MANIFEST.sha256")
    if not man:
        raise RuntimeError("DATA_MANIFEST.sha256 not found in /kaggle/input")
    shutil.copyfile(man[0], os.path.join(DATA_DIR, "DATA_MANIFEST.sha256"))
    with open(man[0], encoding="utf-8") as f:
        rows = [l.split("  ", 1) for l in f.read().splitlines() if l.strip()]
    for sha, rel in rows:
        cands = [p for p in find_all(os.path.basename(rel)) if sha256(p) == sha]
        if not cands:
            raise RuntimeError("no copy of %s with sha256 %s under /kaggle/input" % (rel, sha))
        dst = os.path.join(DATA_DIR, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(cands[0], dst)
    STATUS["data_manifest_sha256"] = sha256(os.path.join(DATA_DIR, "DATA_MANIFEST.sha256"))


def install_pins():
    req = os.path.join(CODE_DIR, "audit", "gcp_kit", "jobs", "requirements_p6.txt")
    base = [sys.executable, "-m", "pip", "install", "--no-input", "--extra-index-url",
            "https://download.pytorch.org/whl/cu128"]
    rc, o = sh(base + ["-r", req], timeout=2400, out=os.path.join(OUT_DIR, "pip_install_full.txt"))
    STATUS["pip_full_rc"] = rc
    deviations = []
    if rc != 0:
        # gmpy2 is only needed by the evaluation programs, never by training: the one allowed fallback, recorded
        red = os.path.join(W, "requirements_p6_no_gmpy2.txt")
        with open(req, encoding="utf-8") as f, open(red, "w", encoding="utf-8") as g:
            g.writelines(l for l in f if not l.lower().startswith("gmpy2"))
        rc, o = sh(base + ["-r", red], timeout=2400, out=os.path.join(OUT_DIR, "pip_install_fallback.txt"))
        STATUS["pip_fallback_rc"] = rc
        deviations.append("gmpy2 not installed (evaluation-only package)")
        if rc != 0:
            raise RuntimeError("pinned training stack could not be installed (see out/pip_install_*.txt)")
    import importlib.metadata as md               # versions from package metadata ("@ file://" freeze lines are safe)
    have = {}
    for dist in md.distributions():                # sys.path order: the FIRST one found is the one Python imports
        name = dist.metadata.get("Name") or ""
        have.setdefault(re.sub(r"[-_.]+", "-", name).lower(), dist.version)
    # A stale dist-info (e.g. numpy 1.26.4 next to the installed 2.1.3) can shadow the installed version in the
    # metadata listing. The versions that matter are the ones a fresh interpreter actually imports: check those.
    probe = ("import json,importlib;r={}\n"
             "for m,k in [('numpy','numpy'),('scipy','scipy'),('torch','torch'),('stim','stim'),"
             "('pymatching','pymatching'),('safetensors','safetensors'),('omegaconf','omegaconf')]:\n"
             "    try:\n        x=importlib.import_module(m);r[k]=[str(getattr(x,'__version__','?')),getattr(x,'__file__','?')]\n"
             "    except Exception as e:\n        r[k]=['IMPORT-ERROR '+type(e).__name__,'']\n"
             "print(json.dumps(r))")
    prc, pout = sh([sys.executable, "-c", probe], timeout=600)
    try:
        imported = json.loads(pout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        imported = {}
    STATUS["imported_versions"] = imported
    for k, (ver, path) in imported.items():
        if ver.startswith("IMPORT-ERROR"):
            have[k] = ver
        else:
            have[k] = ver.split("+")[0] if k != "torch" else ver   # torch pin carries its +cu128 suffix
    pins = {}
    with open(req, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "==" in line:
                k, v = line.split("==", 1)
                pins[re.sub(r"[-_.]+", "-", k).lower()] = v.strip()
    diff = {k: {"pinned": v, "installed": have.get(k)} for k, v in pins.items() if have.get(k) != v}
    for k, v in diff.items():
        deviations.append("%s: pinned %s, installed %s" % (k, v["pinned"], v["installed"]))
    STATUS["pin_deviations"] = deviations
    STATUS["installed_versions"] = {k: have.get(k) for k in sorted(pins)}
    with open(os.path.join(OUT_DIR, "pip_pins_check.json"), "w", encoding="utf-8") as f:
        json.dump({"python": sys.version.split()[0], "deviations": deviations, "differences": diff}, f, indent=1)
    critical = [k for k in diff if k in ("torch", "cuquantum-python-cu12", "custabilizer-cu12", "cupy-cuda12x",
                                         "numpy", "stim", "pymatching", "hydra-core", "omegaconf",
                                         "nvidia-cudnn-cu12", "nvidia-nccl-cu12", "scipy", "safetensors",
                                         "cuda-bindings", "nvmath-python")]
    if critical:
        raise RuntimeError("training-relevant pins not met: %s" % critical)
    log("pinned stack installed; deviations: %s" % deviations)


def main():
    save("RUNNING")
    _, smi = sh(["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"])
    STATUS["gpus"] = [l.strip() for l in smi.splitlines() if l.strip()]
    log("GPUs %s; python %s" % (STATUS["gpus"], sys.version.split()[0]))
    if len(STATUS["gpus"]) != 2:
        save("STOP: the study needs world size 2 (T4 x2), got %d GPU(s)" % len(STATUS["gpus"]))
        return
    unpack_code()
    assemble_data()
    install_pins()
    env = dict(os.environ)
    env.update({"P6_JOB": P6_JOB, "P6_ATTEMPT": P6_ATTEMPT, "CKPT_DIR": CKPT_DIR, "OUT_DIR": OUT_DIR,
                "DATA_DIR": DATA_DIR, "CODE_DIR": CODE_DIR, "P6_PY_EXTERNAL": "1", "P6_PY": sys.executable,
                "P6_VENUE": "kaggle-t4x2", "P6_N_SAMPLES": P6_N_SAMPLES, "PYTHONDONTWRITEBYTECODE": "1"})
    if P6_SMOKE == "1":
        env["P6_CKPT_EVERY_UPDATES"] = "10"
    job = os.path.join(CODE_DIR, "audit", "gcp_kit", "jobs", "train", "job.sh")
    t = time.time()
    rc, _ = sh(["bash", job], env=env, cwd=CODE_DIR, out=os.path.join(OUT_DIR, "job_stdout_attempt%s.txt" % P6_ATTEMPT))
    STATUS["job_rc"] = rc
    STATUS["job_minutes"] = round((time.time() - t) / 60, 1)
    vf = os.path.join(OUT_DIR, "verify_final.json")
    ver = json.load(open(vf, encoding="utf-8")) if os.path.exists(vf) else {"done": False, "reasons": ["no verify file"]}
    STATUS["verified"] = bool(ver.get("done")) and rc == 0
    STATUS["verify"] = ver
    log("job rc=%s verified=%s" % (rc, STATUS["verified"]))
    if STATUS["verified"]:
        removed = []
        for p in sorted(glob.glob(os.path.join(CKPT_DIR, "*.ckpt"))):   # sidecar *.ckpt.json kept
            os.remove(p)
            removed.append(os.path.basename(p))
        STATUS["intermediate_checkpoints_removed"] = len(removed)
        if P6_SMOKE == "1":
            gone = {}
            for p in glob.glob(os.path.join(CKPT_DIR, "final", "*")):
                if p.endswith((".pt", ".safetensors")):
                    gone[os.path.basename(p)] = sha256(p)
                    os.remove(p)
            STATUS["smoke_weights_discarded_sha256"] = gone
    save("DONE" if STATUS["verified"] else "FAILED")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        log("EXCEPTION:\n" + traceback.format_exc())
        save("FAILED: %s" % traceback.format_exc().strip().splitlines()[-1][:300])
    finally:
        log("END")
