#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PRIVATE Kaggle notebook (CPU only): conversion of the A5 v3 controls (data_prep/a5v3_controls_d9.json, 397 sets) to
NVIDIA's training format (trainX, trainY), by the SAME route as the v2 conversion (report 70;
kaggle/notebook_training_data_prep_v2): phase A (ours) -> phase B2 (NVIDIA's code at 2747f529, kaggle_phase_b2.py,
registered, unchanged) -> phase C (ours, kaggle_phase_c.py, registered, unchanged).  NOTHING IS TRAINED.

Only phase A is new ("phase A3", embedded below): for the A5 v3 controls it rebuilds exactly the record format that
kaggle_phase_a2.py writes for the v2 controls (member detectors, observable, probability, NVIDIA key, fault kind,
Stim description) with A2's own helpers, re-checks every stored field (detectors, key, kind, description), checks the
XOR of the members against the stored syndrome and logical flip, and adds the A-9 alternatives (every circuit fault
merged into a member mechanism) with the same Stim call as phase A2.
Checks (as v2): phase B2 -> input equal on all four channels to NVIDIA's transform of the stored syndrome, logical flip
of NVIDIA's frame equal, target leaves zero residual and the right pre_L through NVIDIA's evaluation module; released
model through the same module.  Phase C -> target through our residual; A0 right at p = 0.003 and 0.006 on every
control by both routes.
Inputs are checked against the SHA-256 registered on OSF before use.  Outputs: /kaggle/working/a5v3_convert (small
JSON / npz, no weights).  Never raises; end state in STATUS.txt.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

T0 = time.time()
COMMIT = "2747f529d7056e20ec3d70870a107801fdc7fa3c"
REPO_URL = "https://github.com/NVIDIA/Ising-Decoding.git"
RES = "/kaggle/working/a5v3_convert"
WORK = "/tmp/a5v3conv"
REPO = os.path.join(WORK, "Ising-Decoding")
CODE = os.path.join(REPO, "code")
WEIGHT_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
EXPECTED = {  # SHA-256 registered in osf_registration/2026-12-01*/MANIFEST.sha256
    "_util.py": "ef4b951b24ea23730c0650612410b35677b0049efc1c4b8de9737598d9977ae7",
    "circuit.py": "323500578fd9c5cbc632aec328e2c898239b8f2a4431b38714e85ec8fb4581cc",
    "encode.py": "1431a21a663d809f48299caffade43b31f02124f687081dd2439766f53b0819a",
    "model.py": "cea492bf3a6ebf7ff68e69a1bb3f77487af6547980968297fe91cf287a3e6543",
    "pipeline.py": "8f392081baf5cfd7f0b0bf4bcac74b33253772edd1058d13667b4120abd920cd",
    "st_reader.py": "3b475e4a4766341ba339cc668114085a98a8d7015a88befa8777e4dc77d48682",
    "kaggle_phase_a2.py": "7410c5cac9a237f8fb134f6700122c0688a3551b0787557d8bf30d7aa4dfa9ea",
    "kaggle_phase_b2.py": "13067013541bfa3228ecb27f9b0a8018caa138160928670b1eec3ba0c9ea658d",
    "kaggle_phase_c.py": "23ec44ab13ab18f68591f1108c1076987938a9d63e88b38651cfc61fa3181839",
    "eval_fp16.py": "57076e50cea305ea42e1082aa21140f134857865e1bac17c69cd3fed72d03b5a",
    "a5v3_controls_d9.json": "7849202935d49974aabd9bdb7cf0e565f662499150fc11f712ad746a87fa438b",
    "split_d9_v2.json": "604c827c82453d5d3d54b0e1fcae56f175abf3978cd9bd96c89b64b5b2a6e5a9",
    WEIGHT_NAME: "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05",
}
os.makedirs(RES, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
SUMMARY = {"commit": COMMIT, "claim": "data preparation only: NVIDIA-format targets of the A5 v3 controls"}

PHASE_A3 = r'''
# phase A3 (A5 v3 controls): records in phase_a2.json's format, built with kaggle_phase_a2.py's own helpers.
import importlib.util, json, os, sys, time
from collections import Counter
SRC, A2PATH, CTL, OUT = sys.argv[1:5]
_argv = sys.argv
sys.argv = [A2PATH, SRC, os.path.dirname(CTL), "unused", os.path.dirname(OUT)]
spec = importlib.util.spec_from_file_location("a2", A2PATH)
A2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A2)             # helpers only; its main() runs under __main__ only
sys.argv = _argv
import numpy as np
import stim
C = A2.C
D = T = 9
T0 = time.time()
def log(m):
    print("[A3 %7.1fs] %s" % (time.time() - T0, m), flush=True)
ctl = json.load(open(CTL, encoding="utf-8"))["controls"]
g = C.geometry(D)
res = {"versions": {"python": sys.version.split()[0], "stim": stim.__version__, "numpy": np.__version__},
       "checks": Counter(), "records": [], "controls": [], "problems": []}
for b in ("X", "Z"):
    circ = C.build_circuit(D, T, b, p=0.006)
    mechs = C.mechanisms_from_dem(C.dem_plain(circ))
    mechs.assert_unique()
    inj = C.FaultInjector(circ)
    tab = A2.slot_table(inj.insts)
    mine = [c for c in ctl if c["basis"] == b]
    for c in mine:
        mi, bad = [], []
        for mf in c["member_faults"]:
            i = int(mf["index"])
            loc = inj.by_key.get(mechs.key(i))
            key = A2.loc_key(tab, loc, inj.insts)
            kind = A2.fault_kind(key, g.n_data)
            info = {"index": i, "dets": list(mechs.dets[i]), "obs": int(bool(mechs.obs[i])),
                    "probability_0.006": float(mechs.prob[i]), "nv_key": key, "kind": kind,
                    "desc": inj.describe(mechs, i)}
            if info["dets"] != list(mf["detectors"]):
                bad.append("member %d detectors differ" % i)
            if list(key) != list(mf["nv_key"]):
                bad.append("member %d NVIDIA key differs" % i)
            if kind != mf["kind"]:
                bad.append("member %d kind differs" % i)
            if info["desc"] != mf["desc"]:
                bad.append("member %d description differs" % i)
            mi.append(info)
        dv, ov = C.symptom_xor(mechs, c["members"])
        if np.flatnonzero(dv).tolist() != list(c["syndrome"]):
            bad.append("XOR of members differs from the stored syndrome")
        if int(ov[0]) != int(c["logical_flip"]):
            bad.append("XOR logical flip differs")
        res["checks"]["controls"] += 1
        res["checks"]["members"] += len(mi)
        res["checks"]["controls_all_fields_equal"] += int(not bad)
        if bad:
            res["problems"].append({"label": c["label"], "problems": bad})
        res["controls"].append({"id": c["label"], "kind": "A5_control", "basis": b, "n_faults": len(c["members"]),
                                "members": list(c["members"]), "member_info": mi, "syndrome": list(c["syndrome"]),
                                "logical_flip": int(c["logical_flip"]), "source_case": c["source_case"]})
    # A-9: every circuit fault merged into each member mechanism (same call as kaggle_phase_a2.py)
    need = sorted({m["index"] for r in res["controls"] if r["basis"] == b for m in r["member_info"]})
    filt = stim.DetectorErrorModel("\n".join(
        "error(0.001) " + " ".join(["D%d" % x for x in mechs.dets[i]] + (["L0"] if mechs.obs[i] else []))
        for i in need))
    ex = inj.flat.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=False)
    alts, keyidx = {}, {mechs.key(i): i for i in need}
    for e in ex:
        dset, oset = set(), set()
        for term in e.dem_error_terms:
            t = term.dem_target
            if t.is_relative_detector_id():
                dset ^= {int(t.val)}
            elif t.is_logical_observable_id():
                oset ^= {int(t.val)}
        i = keyidx.get((tuple(sorted(dset)), tuple(sorted(oset))))
        if i is None:
            continue
        ks = []
        for loc in e.circuit_error_locations:
            try:
                kk = A2.loc_key(tab, loc, inj.insts)
            except Exception:
                continue
            if kk not in ks:
                ks.append(kk)
        alts[i] = ks
    for r in res["controls"]:
        if r["basis"] == b:
            for m in r["member_info"]:
                m["alt_keys"] = alts.get(m["index"], [])
    log("basis %s: %d controls; A-9 alternatives for %d mechanisms; histogram %s" % (
        b, len(mine), len(need), dict(sorted(Counter(len(alts.get(i, [])) for i in need).items()))))
res["checks"] = dict(res["checks"])
json.dump(res, open(OUT, "w", encoding="utf-8"))
json.dump({"versions": res["versions"], "checks": res["checks"], "problems": res["problems"]},
          open(OUT.replace(".json", "_checks.json"), "w", encoding="utf-8"), indent=1)
log("checks %s; problems %d" % (res["checks"], len(res["problems"])))
'''


def mins():
    return (time.time() - T0) / 60.0


def log(msg):
    line = "[%7.2f min] %s" % (mins(), msg)
    print(line, flush=True)
    with open(os.path.join(RES, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save():
    SUMMARY["elapsed_min"] = round(mins(), 2)
    with open(os.path.join(RES, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(SUMMARY, f, indent=1, default=str)


def status(text):
    with open(os.path.join(RES, "STATUS.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    SUMMARY["status"] = text
    save()


def sh(cmd, timeout=600, cwd=None, env=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", env=env)
        return p.returncode, p.stdout or ""
    except subprocess.TimeoutExpired as e:
        return -999, ((e.stdout or "") if isinstance(e.stdout, str) else "") + "\n[TIMEOUT %ss]" % timeout
    except Exception as e:  # noqa: BLE001
        return -998, "[EXC] %r" % (e,)


def tail(t, n=60):
    return "\n".join(t.strip().splitlines()[-n:])


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def find_verified(name):
    """the copy of `name` under /kaggle/input whose SHA-256 is the registered one (several datasets hold copies)"""
    seen = []
    for root, _d, files in os.walk("/kaggle/input"):
        if name in files:
            p = os.path.join(root, name)
            s = sha256(p)
            seen.append((p, s))
            if s == EXPECTED[name]:
                return p, seen
    return None, seen


ENV = dict(os.environ)


def run_phase(tag, cmd, timeout):
    rc, out = sh(cmd, timeout=timeout, cwd=WORK, env=ENV)
    with open(os.path.join(RES, "%s_log.txt" % tag), "w", encoding="utf-8") as f:
        f.write(out[-120000:])
    log("%s rc=%s" % (tag, rc))
    return rc


def main():
    status("RUNNING")
    rc, out = sh([sys.executable, "-m", "pip", "install", "--no-input", "-q", "stim==1.16.0", "pymatching==2.4.0",
                  "omegaconf", "hydra-core", "safetensors", "tensorboard", "torchinfo"], timeout=1200)
    log("pip: rc=%s %s" % (rc, tail(out, 3)))
    _, v = sh([sys.executable, "-c", "import sys,stim,pymatching,numpy,torch;print(sys.version.split()[0],"
               "stim.__version__,pymatching.__version__,numpy.__version__,torch.__version__)"])
    _, ncpu = sh(["nproc"])
    SUMMARY["versions"] = v.strip()
    log("versions %s; nproc %s" % (v.strip(), ncpu.strip()))
    sh(["git", "clone", "--quiet", REPO_URL, REPO], timeout=900)
    sh(["git", "-C", REPO, "checkout", "--quiet", "--detach", COMMIT])
    _, head = sh(["git", "-C", REPO, "rev-parse", "HEAD"])
    SUMMARY["repo_head"] = head.strip()
    if head.strip() != COMMIT:
        status("STOP: clone at %s" % head.strip())
        return
    inp, seen = {}, {}
    for n in EXPECTED:
        inp[n], seen[n] = find_verified(n)
    SUMMARY["inputs"] = inp
    if not all(inp.values()):
        SUMMARY["inputs_seen"] = seen
        status("STOP: input missing or not matching its registered SHA-256: %s" % [k for k, v in inp.items() if not v])
        return
    # our modules must be importable from one directory (phase A2 / C put SRC first on sys.path)
    src = os.path.join(WORK, "src")
    os.makedirs(src, exist_ok=True)
    for n in ("_util.py", "circuit.py", "encode.py", "model.py", "pipeline.py", "st_reader.py"):
        shutil.copyfile(inp[n], os.path.join(src, n))
    prep = os.path.dirname(inp["eval_fp16.py"])
    ENV.update({"OMP_NUM_THREADS": ncpu.strip() or "4", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
    py = [sys.executable, "-B", "-u"]

    a3 = os.path.join(WORK, "phase_a3_a5v3.py")
    with open(a3, "w", encoding="utf-8") as f:
        f.write(PHASE_A3)
    SUMMARY["phase_a3_script_sha256"] = sha256(a3)
    a3json = os.path.join(WORK, "phase_a3.json")
    if run_phase("phase_a3", py + [a3, src, inp["kaggle_phase_a2.py"], inp["a5v3_controls_d9.json"], a3json],
                 3 * 3600):
        status("STOP: phase A3 failed")
        return
    shutil.copyfile(a3json.replace(".json", "_checks.json"), os.path.join(RES, "phase_a3_checks.json"))
    A3 = json.load(open(os.path.join(RES, "phase_a3_checks.json"), encoding="utf-8"))
    SUMMARY["phase_a3"] = A3["checks"]
    save()

    b2out = os.path.join(WORK, "b2out")
    os.makedirs(b2out, exist_ok=True)
    if run_phase("phase_b2", py + [inp["kaggle_phase_b2.py"], CODE, REPO, a3json, inp["split_d9_v2.json"],
                                   inp[WEIGHT_NAME], b2out, WORK], 4 * 3600):
        status("STOP: phase B2 failed")
        return
    ren = {"nvidia_targets_a5v2_controls_d9.npz": "nvidia_targets_a5v3_controls_d9.npz",  # B2's fixed file names
           "nvidia_targets_d9_v2.json": "nvidia_targets_a5v3_d9.json",
           "conversion_failures_d9_v2.json": "conversion_failures_a5v3_d9.json",
           "phase_b2_checks.json": "phase_b2_checks_a5v3.json"}
    for a, b in ren.items():
        shutil.copyfile(os.path.join(b2out, a), os.path.join(RES, b))
    import numpy as np
    zc = np.load(os.path.join(b2out, "nvidia_targets_certified_d9_v2.npz"))
    SUMMARY["certified_rows_in_this_run"] = int(len(zc["case_id"]))          # must be 0: controls only
    B2 = json.load(open(os.path.join(RES, "phase_b2_checks_a5v3.json"), encoding="utf-8"))["checks"]
    SUMMARY["phase_b2_summary"] = B2.get("summary")
    SUMMARY["phase_b2_A9"] = B2.get("A9")
    SUMMARY["phase_b2_A7_noise"] = B2.get("A7_noise")
    save()

    if run_phase("phase_c", py + [inp["kaggle_phase_c.py"], src, prep, a3json,
                                  os.path.join(b2out, "nvidia_targets_d9_v2.json"),
                                  os.path.join(WORK, "phase_c_inputs.npz"), inp["split_d9_v2.json"],
                                  inp[WEIGHT_NAME], os.path.join(RES, "phase_c_checks_a5v3.json")], 3 * 3600):
        status("STOP: phase C failed")
        return
    C = json.load(open(os.path.join(RES, "phase_c_checks_a5v3.json"), encoding="utf-8"))
    SUMMARY["phase_c"] = {k: C.get(k) for k in ("A4_our_route", "A5", "B7")}
    SUMMARY["phase_c_disagreements"] = len(C.get("A5_disagreements", []))
    z = np.load(os.path.join(RES, "nvidia_targets_a5v3_controls_d9.npz"))
    SUMMARY["output"] = {"file": "nvidia_targets_a5v3_controls_d9.npz",
                         "sha256": sha256(os.path.join(RES, "nvidia_targets_a5v3_controls_d9.npz")),
                         "rows": int(len(z["case_id"])), "trainX": list(z["trainX"].shape), "trainY": list(z["trainY"].shape)}
    n = A3["checks"].get("controls", 0)
    s = (B2.get("summary") or {}).get("A5_control", {})
    a4, a5 = C.get("A4_our_route", {}), C.get("A5", {})
    crit = {
        "phase_a3_all_fields_equal": A3["checks"].get("controls_all_fields_equal") == n == 397,
        "b2_converted_and_pass": s.get("converted") == s.get("pass") == n,
        "b2_input_equal_all_channels": s.get("input_equal_all_channels") == n,
        "b2_module_input_equal": s.get("module_input_equal") == n,
        "b2_obs_equal": s.get("obs_equal") == n,
        "b2_target_residual_zero_nvidia": s.get("target_residual_zero_nvidia") == n,
        "b2_target_preL_equal_nvidia": s.get("target_preL_equal_nvidia") == n,
        "b2_no_p0_columns": s.get("members_on_p0_columns") == 0,
        "c_target_residual_zero_our": a4.get("A5_control_residual_zero") == n,
        "c_target_preL_equal_our": a4.get("A5_control_preL_equal") == n,
        "c_a0_right_both_p_both_routes": all(a5.get("A5_control_p%s_ok_%s" % (p, r)) == n
                                             for p in ("0.003", "0.006") for r in ("our_f64", "nvidia_fp32")),
        "output_rows": SUMMARY["output"]["rows"] == n,
        "no_certified_rows": SUMMARY["certified_rows_in_this_run"] == 0,
    }
    SUMMARY["criteria"] = crit
    SUMMARY["verdict"] = "PASS" if all(crit.values()) else "FAIL"
    log("verdict %s %s" % (SUMMARY["verdict"], json.dumps(crit)))
    status("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        log("UNEXPECTED EXCEPTION:\n" + traceback.format_exc())
        status("STOP: unexpected exception")
    finally:
        bad = [os.path.join(r, f) for r, _d, fs in os.walk("/kaggle/working") for f in fs
               if f.endswith((".pt", ".pth", ".safetensors", ".ckpt", ".bin"))]
        log("weight-like files under /kaggle/working: %s" % bad)
        log("END")
