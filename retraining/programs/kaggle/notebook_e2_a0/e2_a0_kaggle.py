#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PRIVATE Kaggle notebook (GPU T4 x2): E2 "role a0" of the preregistration of 2026-12-05 (Section 6.2).

What it does.  The released model A0 builds its own registered shot lists and its per-shot outputs with the FROZEN
eval_programs/e2_ler.py (`--role a0`), taken byte-identical from the registered code package: p6_code.tar.gz of the
private dataset KAGGLE_ACCOUNT/ideaa-p6-study-inputs, whose STAGE_MANIFEST.sha256 must have the registered SHA-256
(EXPECTED_HASHES.json "code_manifest_sha256").  Every file of the package is checked against that manifest, and
e2_ler.py, eval_common.py and eval_fp16.py also against the hashes of the registration's Section 11; any difference
stops the session before anything is computed.  A0's weights come from the private dataset
KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights and are checked by SHA-256; they are never copied to the output.

One session runs the whole lists of SESSIONS[SESSION]: ONE e2_ler.py process per list (--seeds <s> --points <d>:<p>),
two at a time, one per T4 (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=0 or 1), each list into its own --out
folder.  Arguments: --role a0 --label A0 --chunk 65536 --scale 1.0 (the registered values, also the defaults)
[--correlated].  A list's outputs do not depend on which other lists run in the same process (own sampler per list).

BLIND (preregistration Section 8.11).  This script prints and logs ONLY step names, exit codes, elapsed time, GPU type,
program/package/version information and the SHA-256 of output files.  e2_ler.py prints one result line per list on its
stdout: that stdout goes to SEALED_DO_NOT_OPEN/<list>/e2_stdout.txt and is never printed or read here.  No count, rate,
list length or shot number is printed or written outside SEALED_DO_NOT_OPEN/.  The post-run checks read the sealed
lists.json / summary_A0.json only to compute pass/fail booleans (format, registered target, engine, f64 agreement).
Per-list times (start, end, elapsed) go ONLY to SEALED_DO_NOT_OPEN/<list>/timing.json: the manifest keeps per list
only non-time fields (key, process, status, exit code, check booleans, file hashes), and the per-list log lines
(key, process, exit code, status) are printed unstamped, in key order, only after both processes have ended.

No resume.  e2_ler.py writes lists.json only when its run ends, so a list runs whole inside one session: it starts
only if elapsed + E x slowdown + max(MIN_MARGIN_H, (START_MARGIN - 1) x E x slowdown) <= DEADLINE_H, where E is the
expected hours of THAT list and slowdown = elapsed / expected over the lists already completed by either process
(>= 1).  DEADLINE_H = min(HARD_DEADLINE_H, QUOTA_H - 0.5).  A list still running GRACE_S after DEADLINE_H is stopped,
kept under SEALED_DO_NOT_OPEN/<list>.NOT_DONE and recorded as not done (re-run whole in a later session).

Only the lines `SESSION = <k>` and `QUOTA_H = <h>` (and the kernel id in kernel-metadata.json) differ between
sessions; orchestrator/tools/push_e2_a0.py writes them into build/session<k>/ and prints the push command.
"""
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback

SESSION = 1                     # the ONLY line that changes between sessions (orchestrator/tools/push_e2_a0.py)
QUOTA_H = None                  # Kaggle GPU quota left at push, written by push_e2_a0.py; deadline <= QUOTA_H - 0.5

# Correlated PyMatching on the same shots (Section 6.7: alignment item, descriptive, may be dropped; e2_ler.py
# --correlated).  It does not change the shot lists, the chunk hashes or the registered per-shot arrays (pipe, pm, w,
# empty, event sums); it adds the array 'corr'.  It is model-independent, so A0's run is the only cheap place for it.
# The earlier T4 test of role a0 (kaggle/notebook_eval_test_gpu) ran with it; the measured T4 rates include it.
CORRELATED = True

# Whole lists per session and GPU (keys = e2_ler.list_key).  Each process runs its lists in this order.
SESSIONS = {
    1: {"gpu0": ["s1101_d9_p0.006", "s1101_d9_p0.003", "s1101_d9_p0.001"],
        "gpu1": ["s1101_d9_p0.0015", "s1102_d9_p0.0015"]},
    2: {"gpu0": ["s1102_d9_p0.006", "s1102_d9_p0.003", "s1102_d9_p0.001"],
        "gpu1": ["s1103_d9_p0.0015", "s1104_d9_p0.0015"]},
    3: {"gpu0": ["s1103_d9_p0.006", "s1103_d9_p0.003", "s1103_d9_p0.001"],
        "gpu1": ["s1104_d9_p0.006", "s1104_d9_p0.003", "s1104_d9_p0.001"]},
    4: {"gpu0": ["s1105_d9_p0.006", "s1105_d9_p0.003", "s1105_d9_p0.001"],
        "gpu1": ["s1105_d9_p0.0015", "s1106_d9_p0.0015"]},
    5: {"gpu0": ["s1106_d9_p0.006", "s1106_d9_p0.003", "s1106_d9_p0.001"],
        "gpu1": ["s1101_d11_p0.003", "s1102_d11_p0.003", "s1103_d11_p0.003",
                 "s1101_d13_p0.003", "s1102_d13_p0.003", "s1103_d13_p0.003"]},
    # 6-8: PROVISIONAL (d = 17 and 21 never ran in the frozen program; re-plan from the d = 11/13 times of session 5)
    6: {"gpu0": ["s1101_d17_p0.003", "s1102_d17_p0.003"],
        "gpu1": ["s1101_d21_p0.003"]},
    7: {"gpu0": ["s1102_d21_p0.003"],
        "gpu1": ["s1103_d21_p0.003"]},
    8: {"gpu0": ["s1103_d17_p0.003"],
        "gpu1": []},
}

# Planning ESTIMATES in hours per list, including the per-process set-up (matcher, calibration and f64 agreement check
# per basis).  From the registration's sizing (Section 6.2) and the measured T4 rates of the frozen program (Section 9
# item 9: ~1,300-1,500 shots/s at d = 9, p <= 0.003; ~290 at p = 0.006).  d >= 11: extrapolated, very uncertain.
EXPECTED_H = {(9, "0.006"): 0.25, (9, "0.003"): 0.6, (9, "0.0015"): 3.4, (9, "0.001"): 6.0,
              (11, "0.003"): 0.8, (13, "0.003"): 1.5, (17, "0.003"): 3.5, (21, "0.003"): 7.0}
HARD_DEADLINE_H = 10.75         # stop any list still running (Kaggle stops a session at 12 h; push --timeout 41400 s)
DEADLINE_H = min(HARD_DEADLINE_H, QUOTA_H - 0.5) if QUOTA_H is not None else HARD_DEADLINE_H
START_MARGIN = 1.2              # a list starts only if elapsed + E x slowdown x START_MARGIN <= DEADLINE_H, where E is
MIN_MARGIN_H = 0.25             # the expected hours of THAT list (margin at least MIN_MARGIN_H)
GRACE_S = 300                   # a list ending within 5 min after the deadline still counts; then it is stopped

REGISTERED = {                  # preregistration Section 11 and EXPECTED_HASHES.json
    "code_manifest_sha256": "0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d",
    "audit/eval_programs/e2_ler.py": "f21a8d93d0fa9b99d965af925592f1581af56fc853388e244e0ad28069054be3",
    "audit/eval_programs/eval_common.py": "a35c4d59c06a0e46e83098223f2ba5bf5bed2f648fbb092f3da95aedd326a0ed",
    "audit/data_prep/eval_fp16.py": "57076e50cea305ea42e1082aa21140f134857865e1bac17c69cd3fed72d03b5a",
    "weights_sha256": "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05",
}
WEIGHTS_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
KNOWN_TARBALL_SHA256 = "a6951263a192c173915d6e96577658e14b1dc7842eb307547de3c36cf26ae08b"  # ledger, 2026-12-05 (info)
IMPORT_DIRS = ("audit/eval_programs", "audit/release/src", "audit/data_prep")   # e2_ler.py's sys.path
# Stim platform check: the A0 test lists built by the frozen e2_ler.py on Kaggle T4 on 2026-12-01 (in the registered
# package; the same Stim output was re-drawn identically on L4, Section 6.2 verdict 2).  Their first chunk per basis is
# re-drawn here and compared by SHA-256 (pass/fail only).
STIM_REF = "audit/kaggle/resultados/2026-12-01_eval_test_gpu_v4/eval_test_gpu/e2/lists.json"
PINS = {"stim": "1.16.0", "pymatching": "2.4.0"}
THREADS_PER_PROCESS = 2         # OMP/MKL/OPENBLAS_NUM_THREADS per e2_ler.py process (coordinator decision Q2)

RES = "/kaggle/working/e2a0_s%d" % SESSION
SEALED = os.path.join(RES, "SEALED_DO_NOT_OPEN")
DIAG = os.path.join(RES, "diagnostics")
WORK = "/tmp/e2a0"
CODE = os.path.join(WORK, "code")
CHECK_CWD = os.path.join(WORK, "cwd_checks")    # empty working folder of every pre-check subprocess
T0 = time.time()
LOCK = threading.Lock()
MAN = {"what": "E2 role a0 (preregistration 2026-12-05, Section 6.2), frozen eval_programs/e2_ler.py on Kaggle T4 x2",
       "session": SESSION, "venue": "kaggle-t4x2", "program": "audit/eval_programs/e2_ler.py (frozen)",
       "accelerated_program_used": False, "correlated": CORRELATED, "lists": {}}


# ------------------------------------------------------------------------------------------------------------ helpers
def utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_h():
    return (time.time() - T0) / 3600.0


DEFERRED = []                   # per-list lines: printed only after both processes have ended (no per-list times)


def defer(m):
    with LOCK:
        DEFERRED.append(m)


def log(m, stamp=True):
    line = ("[%7.2f min] %s" % ((time.time() - T0) / 60.0, m)) if stamp else m
    with LOCK:
        print(line, flush=True)
        with open(os.path.join(RES, "kernel_log.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def save():
    with LOCK:
        MAN["elapsed_h"] = round(elapsed_h(), 3)
        tmp = os.path.join(RES, "SESSION_MANIFEST.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(MAN, f, indent=1, sort_keys=True, default=str)
        os.replace(tmp, os.path.join(RES, "SESSION_MANIFEST.json"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sh(cmd, out, timeout=None, env=None):
    """run; stdout+stderr to the file `out` (never printed); returns (rc, text).  Runs in an EMPTY folder, so the
    working directory (first on sys.path for `python -c`) holds nothing importable."""
    os.makedirs(CHECK_CWD, exist_ok=True)
    if os.listdir(CHECK_CWD):
        raise RuntimeError("STOP: %s is not empty" % CHECK_CWD)
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                           timeout=timeout, env=env, cwd=CHECK_CWD)
        o, rc = p.stdout or "", p.returncode
    except subprocess.TimeoutExpired:
        o, rc = "[TIMEOUT]", -999
    with open(out, "w", encoding="utf-8") as f:
        f.write(o)
    return rc, o


def find_all(name):
    return [os.path.join(r, name) for r, _d, fs in os.walk("/kaggle/input") if name in fs]


def parse_key(key):
    m = re.match(r"^s(\d+)_d(\d+)_p([0-9.]+)$", key)
    if not m:
        raise RuntimeError("bad list key %r" % key)
    return int(m.group(1)), int(m.group(2)), m.group(3)


def child_env(gpu=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME")}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    if gpu is not None:
        t = str(MAN["threads_per_process"])
        env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": t, "MKL_NUM_THREADS": t,
                    "OPENBLAS_NUM_THREADS": t})
    return env


# ------------------------------------------------------------------------------------------------------- set-up steps
def step_gpus():
    rc, o = sh(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,uuid", "--format=csv,noheader"],
               os.path.join(DIAG, "nvidia_smi.txt"), timeout=120)
    gpus = [[x.strip() for x in l.split(",")] for l in o.splitlines() if l.strip()]
    MAN["gpus_nvidia_smi"] = gpus
    try:
        cpu = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
        names = sorted(set(l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("model name")))
        flags = next((l for l in cpu.splitlines() if l.startswith("flags")), "")
        MAN["cpu"] = {"model": names, "logical_cpus": os.cpu_count(), "avx2": " avx2" in flags,
                      "avx512f": " avx512f" in flags}
    except Exception:  # noqa: BLE001
        MAN["cpu"] = {"logical_cpus": os.cpu_count()}
    MAN["threads_per_process"] = THREADS_PER_PROCESS
    MAN["python"] = sys.version.split()[0]
    log("step gpus: rc=%s; %s" % (rc, "; ".join("GPU%s %s" % (g[0], g[1]) for g in gpus if len(g) > 1)))
    if rc != 0 or len(gpus) != 2 or not all(len(g) > 1 and "T4" in g[1] for g in gpus):
        raise RuntimeError("STOP: this session needs exactly two Tesla T4 GPUs")


def step_code():
    tbs = find_all("p6_code.tar.gz")
    if os.path.isdir(CODE):
        shutil.rmtree(CODE)
    os.makedirs(CODE)
    if tbs:
        MAN["code_tarball_sha256"] = sha256(tbs[0])
        MAN["code_tarball_is_known_upload"] = MAN["code_tarball_sha256"] == KNOWN_TARBALL_SHA256
        with tarfile.open(tbs[0], "r:gz") as tf:
            for m in tf.getmembers():
                if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                    raise RuntimeError("STOP: unsafe member in the code tarball")
            if hasattr(tarfile, "data_filter"):
                tf.extractall(CODE, filter="data")
            else:
                tf.extractall(CODE)
    else:                                               # Kaggle may have unpacked the archive itself
        cands = [m for m in find_all("STAGE_MANIFEST.sha256") if sha256(m) == REGISTERED["code_manifest_sha256"]]
        if not cands:
            raise RuntimeError("STOP: registered code package not found in /kaggle/input")
        shutil.rmtree(CODE)
        shutil.copytree(os.path.dirname(cands[0]), CODE)
        MAN["code_tarball_sha256"] = None
    man_path = os.path.join(CODE, "STAGE_MANIFEST.sha256")
    MAN["code_manifest_sha256"] = sha256(man_path)
    if MAN["code_manifest_sha256"] != REGISTERED["code_manifest_sha256"]:
        raise RuntimeError("STOP: code package manifest %s is not the registered %s"
                           % (MAN["code_manifest_sha256"], REGISTERED["code_manifest_sha256"]))
    rows = {}
    with open(man_path, encoding="utf-8") as f:
        for line in f.read().splitlines():
            if line.strip():
                h, rel = line.split("  ", 1)
                rows[rel] = h
    bad = [rel for rel, h in rows.items() if not os.path.isfile(os.path.join(CODE, *rel.split("/")))
           or sha256(os.path.join(CODE, *rel.split("/"))) != h]
    if bad:
        raise RuntimeError("STOP: %d file(s) of the code package differ from STAGE_MANIFEST.sha256, e.g. %s"
                           % (len(bad), bad[:3]))
    for rel in ("audit/eval_programs/e2_ler.py", "audit/eval_programs/eval_common.py", "audit/data_prep/eval_fp16.py"):
        if rows.get(rel) != REGISTERED[rel]:
            raise RuntimeError("STOP: %s in the package is not the registered file" % rel)
    extra = []                                          # nothing outside the manifest on e2_ler.py's import path
    for d in IMPORT_DIRS:
        for r, _ds, fs in os.walk(os.path.join(CODE, *d.split("/"))):
            for fn in fs:
                rel = os.path.relpath(os.path.join(r, fn), CODE).replace(os.sep, "/")
                if rel not in rows:
                    extra.append(rel)
    if extra:
        raise RuntimeError("STOP: files outside the manifest on the import path: %s" % extra[:5])
    MAN["code_files_verified"] = len(rows)
    MAN["program_sha256"] = {k: rows[k] for k in ("audit/eval_programs/e2_ler.py", "audit/eval_programs/eval_common.py",
                                                  "audit/data_prep/eval_fp16.py")}
    MAN["module_sha256_release_src"] = {k: v for k, v in rows.items() if k.startswith("audit/release/src/")}
    log("step code: package manifest %s = registered; %d files verified; e2_ler.py %s; eval_common.py %s"
        % (MAN["code_manifest_sha256"], len(rows), rows["audit/eval_programs/e2_ler.py"],
           rows["audit/eval_programs/eval_common.py"]))


def step_weights():
    cands = [p for p in find_all(WEIGHTS_NAME) if sha256(p) == REGISTERED["weights_sha256"]]
    if not cands:
        raise RuntimeError("STOP: A0 weights with the registered SHA-256 not found in /kaggle/input")
    MAN["weights"] = {"file": WEIGHTS_NAME, "sha256": REGISTERED["weights_sha256"]}
    log("step weights: A0 %s sha256 %s" % (WEIGHTS_NAME, REGISTERED["weights_sha256"]))
    return cands[0]


def step_pins():
    rc, _ = sh([sys.executable, "-m", "pip", "install", "--no-input", "-q"] + ["%s==%s" % kv for kv in PINS.items()],
               os.path.join(DIAG, "pip_install.txt"), timeout=1800)
    probe = ("import json,importlib,sys\nr={'python':sys.version.split()[0]}\n"
             "for m in ('stim','pymatching','numpy','scipy','torch'):\n"
             "    try:\n        x=importlib.import_module(m);r[m]=str(getattr(x,'__version__','?'))\n"
             "    except Exception as e:\n        r[m]='IMPORT-ERROR '+type(e).__name__\n"
             "try:\n    import torch;r['torch_cuda']=torch.version.cuda;r['cudnn']=torch.backends.cudnn.version()\n"
             "except Exception:\n    pass\nprint('VERSIONS='+json.dumps(r))\n")
    prc, o = sh([sys.executable, "-B", "-c", probe], os.path.join(DIAG, "versions_probe.txt"), timeout=600,
                env=child_env())
    line = [l for l in o.splitlines() if l.startswith("VERSIONS=")]
    MAN["versions"] = json.loads(line[-1][len("VERSIONS="):]) if line else {}
    MAN["pip_rc"] = rc
    log("step pins: pip rc=%s; versions %s" % (rc, json.dumps(MAN["versions"], sort_keys=True)))
    for k, v in PINS.items():
        if MAN["versions"].get(k) != v:
            raise RuntimeError("STOP: %s %s installed, %s required" % (k, MAN["versions"].get(k), v))


def step_gpu_probe():
    probe = ("import json,torch\np=torch.cuda.get_device_properties(0)\n"
             "print('GPU='+json.dumps({'name':torch.cuda.get_device_name(0),'uuid':str(getattr(p,'uuid','')),"
             "'mem_gb':round(p.total_memory/2**30,1),'cc':'%d.%d'%(p.major,p.minor)}))\n")
    MAN["gpu_by_process"] = {}
    for g in (0, 1):
        rc, o = sh([sys.executable, "-B", "-c", probe], os.path.join(DIAG, "gpu_probe_%d.txt" % g), timeout=600,
                   env=child_env(g))
        line = [l for l in o.splitlines() if l.startswith("GPU=")]
        info = json.loads(line[-1][4:]) if line else {"error": "rc=%s" % rc}
        MAN["gpu_by_process"]["gpu%d" % g] = dict(info, CUDA_VISIBLE_DEVICES=str(g))
        log("step gpu probe: process gpu%d (CUDA_VISIBLE_DEVICES=%d) sees %s" % (g, g, info.get("name", info)))
        if "T4" not in str(info.get("name", "")):
            raise RuntimeError("STOP: process gpu%d does not see a Tesla T4" % g)


def step_registered_lists():
    ep = os.path.join(CODE, "audit", "eval_programs")
    code = ("import sys,json\nsys.path.insert(0,%r)\nimport e2_ler as E\nr=[]\n"
            "for pt in E.POINTS:\n    for s in pt.get('seeds',E.SEEDS):\n"
            "        r.append({'key':E.list_key(s,pt),'seed':s,'d':pt['d'],'p':pt['p'],'rule':pt['rule'],"
            "'target':pt['target']})\n"
            "print('REG='+json.dumps({'chunk':E.CHUNK,'seeds':list(E.SEEDS),'lists':r}))\n") % ep
    rc, o = sh([sys.executable, "-B", "-c", code], os.path.join(DIAG, "registered_lists.txt"), timeout=600,
               env=child_env())
    line = [l for l in o.splitlines() if l.startswith("REG=")]
    if rc != 0 or not line:
        raise RuntimeError("STOP: could not read POINTS from the registered e2_ler.py (rc=%s)" % rc)
    reg = json.loads(line[-1][4:])
    if reg["chunk"] != 65536 or reg["seeds"] != [1101, 1102, 1103, 1104, 1105, 1106]:
        raise RuntimeError("STOP: e2_ler.py constants are not the registered ones")
    by_key = {x["key"]: x for x in reg["lists"]}
    mine = SESSIONS[SESSION]["gpu0"] + SESSIONS[SESSION]["gpu1"]
    allk = [k for s in SESSIONS.values() for k in s["gpu0"] + s["gpu1"]]
    if len(mine) != len(set(mine)) or any(k not in by_key for k in mine):
        raise RuntimeError("STOP: session %d names a list that is not registered or names one twice" % SESSION)
    MAN["registered_lists_total"] = len(by_key)
    MAN["session_table_names_every_registered_list"] = set(allk) == set(by_key)
    # a list named in two sessions = a re-run of a list an earlier session marked NOT_DONE (checked by push_e2_a0.py)
    MAN["session_table_rerun_entries"] = sorted(k for k in set(allk) if allk.count(k) > 1)
    log("step registered lists: %d registered lists in e2_ler.POINTS; this session runs %d whole lists; "
        "session table names every registered list: %s; re-run entries: %s"
        % (len(by_key), len(mine), MAN["session_table_names_every_registered_list"],
           MAN["session_table_rerun_entries"]))
    return by_key


def step_stim_check():
    src = os.path.join(CODE, "audit", "release", "src")
    ep = os.path.join(CODE, "audit", "eval_programs")
    ref = os.path.join(CODE, *STIM_REF.split("/"))
    code = ("import sys,json,hashlib\nsys.path[:0]=[%r,%r]\nimport numpy as np\nimport circuit as C\nimport e2_ler as E\n"
            "L=json.load(open(%r,encoding='utf-8'))\nok=True\nn=0\n"
            "for key,v in sorted(L['lists'].items()):\n"
            "    d,p,s=int(v['d']),str(v['p']),int(v['seed'])\n"
            "    for i,b in enumerate(('X','Z')):\n"
            "        ok=ok and E.sampler_seed(s,p,b,d)==int(v['sampler_seeds'][b])\n"
            "        smp=C.build_circuit(d,d,b,p=float(p)).compile_detector_sampler(seed=int(v['sampler_seeds'][b]))\n"
            "        dets,obs=smp.sample(int(L['chunk']),separate_observables=True)\n"
            "        dets=np.ascontiguousarray(dets,dtype=np.uint8);obs=np.asarray(obs[:,0],dtype=np.uint8)\n"
            "        h=hashlib.sha256(np.packbits(dets,axis=1).tobytes()+np.packbits(obs).tobytes()).hexdigest()\n"
            "        ok=ok and h==v['chunk_sha256'][i];n+=1\n"
            "print('STIMCHECK='+json.dumps({'pass':bool(ok),'chunks':n}))\n") % (src, ep, ref)
    rc, o = sh([sys.executable, "-B", "-c", code], os.path.join(DIAG, "stim_check.txt"), timeout=1800,
               env=child_env())
    line = [l for l in o.splitlines() if l.startswith("STIMCHECK=")]
    res = json.loads(line[-1][len("STIMCHECK="):]) if line else {"pass": False, "rc": rc}
    res["pass"] = bool(res.get("pass")) and res.get("chunks") == 10      # 5 reference lists x 2 bases, exactly
    MAN["stim_platform_check"] = dict(res, reference=STIM_REF)
    log("step stim check: rc=%s; 10 re-drawn reference chunks identical: %s" % (rc, res.get("pass")))
    if not res["pass"]:
        raise RuntimeError("STOP: Stim on this machine does not reproduce the reference chunks")


# ------------------------------------------------------------------------------------------------ one list, checked
def post_check(key, out, reg):
    """pass/fail booleans only; reads the sealed files, prints nothing from them."""
    c = {}
    try:
        L = json.load(open(os.path.join(out, "lists.json"), encoding="utf-8"))
        e = L["lists"].get(key, {})
        c["lists_json_one_list"] = sorted(L["lists"]) == [key]
        c["chunk_65536"] = int(L.get("chunk", 0)) == 65536
        c["no_test_scale"] = "TEST_ONLY_scale" not in L
        c["registered_seed_point_rule_target"] = (e.get("seed") == reg["seed"] and e.get("d") == reg["d"] and
                                                  e.get("p") == reg["p"] and e.get("rule") == reg["rule"] and
                                                  float(e.get("target", -1)) == float(reg["target"]))
        c["chunk_hashes_consistent"] = (len(e.get("chunk_sha256", [])) == 2 * int(e.get("n_chunks", -1)) and
                                        int(e.get("shots", -1)) == 2 * 65536 * int(e.get("n_chunks", -1)))
    except Exception as exc:  # noqa: BLE001
        c["lists_json_readable"] = False
        c["lists_json_error"] = type(exc).__name__
    c["npz_present"] = os.path.isfile(os.path.join(out, "A0__%s.npz" % key))
    try:
        S = json.load(open(os.path.join(out, "summary_A0.json"), encoding="utf-8"))
        ag = S.get("agreement_checks", {})
        c["role_a0_label_A0"] = S.get("role") == "a0" and S.get("model") == "A0"
        c["weights_sha256_registered"] = S.get("model_info", {}).get("file_sha256") == REGISTERED["weights_sha256"]
        c["engine_cudnn_both_bases"] = len(ag) == 2 and all(v.get("engine") == "cudnn" for v in ag.values())
        c["calibration_ok_both_bases"] = len(ag) == 2 and all((v.get("calibration") or {}).get("ok") is True
                                                              for v in ag.values())
        c["f64_agreement_zero_differ"] = len(ag) == 2 and all(v.get("differ") == 0 for v in ag.values())
        c["correlated_ran"] = (not CORRELATED) or ("correlated_error" not in S)     # descriptive item only
    except Exception as exc:  # noqa: BLE001
        c["summary_readable"] = False
        c["summary_error"] = type(exc).__name__
    required = ("lists_json_one_list", "chunk_65536", "no_test_scale", "registered_seed_point_rule_target",
                "chunk_hashes_consistent", "npz_present", "role_a0_label_A0", "weights_sha256_registered",
                "engine_cudnn_both_bases", "calibration_ok_both_bases", "f64_agreement_zero_differ")
    c["required_ok"] = all(c.get(k) is True for k in required)
    return c


def run_list(g, key, reg, weights, deadline):
    s, d, p = parse_key(key)
    out = os.path.join(SEALED, key)
    if os.path.exists(out):
        raise RuntimeError("output folder of %s exists already" % key)
    os.makedirs(out)
    ep = os.path.join(CODE, "audit", "eval_programs")
    cmd = [sys.executable, "-B", "-u", os.path.join(ep, "e2_ler.py"), "--role", "a0",
           "--src", os.path.join(CODE, "audit", "release", "src"), "--prep", os.path.join(CODE, "audit", "data_prep"),
           "--weights", weights, "--label", "A0", "--out", out, "--seeds", str(s), "--points", "%d:%s" % (d, p),
           "--chunk", "65536", "--scale", "1.0"] + (["--correlated"] if CORRELATED else [])
    cwd = os.path.join(WORK, "cwd_gpu%d" % g)
    os.makedirs(cwd, exist_ok=True)
    rec = {"seed": s, "d": d, "p": p, "process": "gpu%d" % g, "gpu": MAN["gpu_by_process"]["gpu%d" % g],
           "program": "audit/eval_programs/e2_ler.py", "program_sha256": MAN["program_sha256"]["audit/eval_programs/e2_ler.py"],
           "code_manifest_sha256": MAN["code_manifest_sha256"], "threads": MAN["threads_per_process"],
           "args": [a.replace(CODE, "<CODE>").replace(weights, "<A0 weights>").replace(RES, "<RES>") for a in cmd[3:]],
           "status": "running"}                        # NO per-list time here (it would hint at the list length)
    with LOCK:
        MAN["lists"][key] = rec
    save()
    timing = {"list": key, "process": "gpu%d" % g, "start_utc": utc()}
    t = time.time()
    with open(os.path.join(out, "e2_stdout.txt"), "w", encoding="utf-8") as fo, \
            open(os.path.join(DIAG, "%s.stderr.txt" % key), "w", encoding="utf-8") as fe:
        pr = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=child_env(g), cwd=cwd, start_new_session=True)
        try:                                            # grace: a list ending within GRACE_S after the deadline counts
            rc = pr.wait(timeout=max(1.0, deadline + GRACE_S - time.time()))
        except subprocess.TimeoutExpired:
            for sig, wait_s in ((signal.SIGTERM, 60), (signal.SIGKILL, 60)):
                try:
                    os.killpg(pr.pid, sig)
                    pr.wait(timeout=wait_s)
                    break
                except Exception:  # noqa: BLE001
                    continue
            rc = "killed_at_deadline"
    el = time.time() - t
    upd = {"rc": rc}
    if rc == 0:
        upd["checks"] = post_check(key, out, reg)
        upd["status"] = "ok" if upd["checks"]["required_ok"] else "failed_checks"
    else:
        upd["status"] = "killed_at_deadline" if rc == "killed_at_deadline" else "failed_rc"
    if upd["status"] != "ok":                           # never merged; kept sealed for the record
        os.replace(out, out + ".NOT_DONE")
        out = out + ".NOT_DONE"
    timing.update({"end_utc": utc(), "elapsed_h": round(el / 3600.0, 4)})
    with open(os.path.join(out, "timing.json"), "w", encoding="utf-8") as f:   # per-list time: SEALED only
        json.dump(timing, f, indent=1)
    upd["files_sha256"] = {os.path.relpath(os.path.join(r, fn), RES).replace(os.sep, "/"): sha256(os.path.join(r, fn))
                           for r, _d, fs in os.walk(out) for fn in sorted(fs)}
    with LOCK:                                          # the other process's thread may be saving the manifest
        rec.update(upd)
    save()
    defer("list %s: process gpu%d, exit code %s, status %s" % (key, g, rc, upd["status"]))
    return upd["status"] == "ok", el


SLOW = {"exp_h": 0.0, "el_h": 0.0}      # completed lists of BOTH processes (they share the machine's CPUs)


def gpu_worker(g, keys, by_key, weights):
    deadline = T0 + DEADLINE_H * 3600.0
    for key in keys:
        _s, d, p = parse_key(key)
        exp = EXPECTED_H[(d, p)]                        # expected hours of THE list about to start
        with LOCK:
            slow = max(1.0, SLOW["el_h"] / SLOW["exp_h"]) if SLOW["exp_h"] > 0 else 1.0
        need = exp * slow + max(MIN_MARGIN_H, (START_MARGIN - 1.0) * exp * slow)
        if elapsed_h() + need > DEADLINE_H:
            with LOCK:
                MAN["lists"][key] = {"process": "gpu%d" % g, "status": "not_started_insufficient_time"}
            save()
            defer("list %s: process gpu%d, not started (insufficient time left in this session)" % (key, g))
            continue
        try:
            ok, el = run_list(g, key, by_key[key], weights, deadline)
        except Exception:  # noqa: BLE001
            with LOCK:
                MAN["lists"].setdefault(key, {})["status"] = "failed_notebook_error"
                MAN["lists"][key]["error"] = traceback.format_exc().strip().splitlines()[-1][:300]
            save()
            defer("list %s: process gpu%d, notebook error (see SESSION_MANIFEST.json)" % (key, g))
            continue
        if ok:
            with LOCK:
                SLOW["exp_h"] += exp
                SLOW["el_h"] += el / 3600.0


# --------------------------------------------------------------------------------------------------------------- main
def main():
    for d in (RES, SEALED, DIAG, WORK):
        os.makedirs(d, exist_ok=True)
    MAN["start_utc"] = utc()
    MAN["status"] = "RUNNING"
    MAN["session_table"] = SESSIONS[SESSION]
    MAN["deadline"] = {"quota_h_at_push": QUOTA_H, "hard_deadline_h": HARD_DEADLINE_H, "deadline_h": DEADLINE_H,
                       "grace_s": GRACE_S, "start_margin": START_MARGIN, "min_margin_h": MIN_MARGIN_H}
    save()
    log("E2 role a0, session %d (frozen e2_ler.py; Kaggle T4 x2; outputs sealed)" % SESSION)
    step_gpus()
    step_code()
    weights = step_weights()
    step_pins()
    step_gpu_probe()
    by_key = step_registered_lists()
    step_stim_check()
    save()
    ths = [threading.Thread(target=gpu_worker, args=(g, SESSIONS[SESSION]["gpu%d" % g], by_key, weights))
           for g in (0, 1)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    st = [MAN["lists"].get(k, {}).get("status") for k in SESSIONS[SESSION]["gpu0"] + SESSIONS[SESSION]["gpu1"]]
    MAN["status"] = "DONE" if st and all(x == "ok" for x in st) else "PARTIAL"
    MAN["lists_ok"] = sorted(k for k, v in MAN["lists"].items() if v.get("status") == "ok")
    MAN["lists_not_ok"] = sorted(k for k, v in MAN["lists"].items() if v.get("status") != "ok")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        MAN["status"] = "STOPPED: %s" % traceback.format_exc().strip().splitlines()[-1][:300]
        try:
            log("STOPPED: %s" % MAN["status"])
        except Exception:  # noqa: BLE001
            print("STOPPED", flush=True)
    finally:
        try:
            MAN["end_utc"] = utc()
            bad = [os.path.join(r, f) for r, _d, fs in os.walk("/kaggle/working") for f in fs
                   if f.endswith((".pt", ".pth", ".safetensors", ".ckpt", ".bin"))]
            MAN["weight_like_files_in_output"] = len(bad)
            for p in bad:                               # NVIDIA weights are never part of the output
                os.remove(p)
            save()
            for m in sorted(DEFERRED):                  # per-list lines only now, unstamped, in key order
                log(m, stamp=False)
            rows = []
            for r, _d, fs in os.walk(RES):
                for fn in sorted(fs):
                    p = os.path.join(r, fn)
                    if fn not in ("FILES.sha256", "kernel_log.txt"):     # the log is still being written
                        rows.append("%s  %s" % (sha256(p), os.path.relpath(p, RES).replace(os.sep, "/")))
            with open(os.path.join(RES, "FILES.sha256"), "w", encoding="utf-8") as f:
                f.write("\n".join(sorted(rows, key=lambda x: x[66:])) + "\n")
            for row in sorted(rows, key=lambda x: x[66:]):
                log("sha256 %s" % row)
            log("session status: %s" % MAN["status"])
            log("END")
        except Exception:  # noqa: BLE001
            print("END (final bookkeeping failed)", flush=True)
