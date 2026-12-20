#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ideaA_session7b.py -- entry file of the PRIVATE Kaggle notebook that runs PART B of session 7 of "Idea A"
(PLAN_SESION_7.md section 4: NVIDIA's code, unmodified, at the pinned commit, on the hits of part A that satisfy the
two proofs, at d = 21 and p = 0.006 ONLY).  Part B evaluates NO candidate.  It is the entry file of part A with the
names of part B (the same functions; only the constants below differ).

It holds no secret, no token and no password, and it downloads no weight file.  It needs:
  * the accelerator "GPU T4" (ONE Tesla T4, or newer; an older card is refused: rule 1(b)): NVIDIA's own module needs
    it for its deployed 16-bit arithmetic on the hits;
  * Internet on: pip installs stim and pymatching (vm/setup.sh, part base); then, in step 03 of vm/run_session7b.sh,
    omegaconf and hydra-core (and safetensors if missing), and NVIDIA's public repository is cloned at the pinned
    commit; NVIDIA's module runs on the hits ONLY (no zero-syndrome row, no calibration row);
  * two PRIVATE datasets of the same account attached as data sources:
      - the weight files (the Fast file is found under /kaggle/input by its published name);
      - the project code: REGLAS_DE_PARADA.md, PLAN_SESION_7.md, SESSION7_EARLIER_RUNS.txt (1 for part B), src/, vm/,
        session7_inputs/ and session7_prior/ (the files of part A: its ledger of rule 3, its hit list, the results
        of its candidates, of R4.3 and of R4.4, with SHA256SUMS.txt; kaggle/PASOS_KAGGLE_S7.md).

What it does, in this order: the machine (no graphics card, or one older than a T4: it says so and stops cleanly);
the code copied to /kaggle/working/ideaA_code; the author's acceptance of stop rule 1; the Fast weight file found;
vm/setup.sh (part base); vm/run_session7b.sh; and ALWAYS the SMALL results folder /kaggle/working/ideaA_results_small/
and ideaA_results_small.tar.gz (STATUS.txt, SESSION7B_SUMMARY.txt, the result files, logs, hashes).  NVIDIA's code
and the weight file never leave the notebook: nothing of them is copied to the results.

It never raises and never calls sys.exit: every stop is a clean end with the reason in STATUS.txt.  Kaggle's status
"complete" means "the notebook ended", nothing more: read STATUS.txt and SESSION7B_SUMMARY.txt.  Nothing is shut
down or deleted by this file.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import zipfile

PART = "b"                            # this notebook runs part B (one Tesla T4)
NEEDS_GPU = True
T0 = time.time()
KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"
CODE_DIR = os.path.join(KAGGLE_WORKING, "ideaA_code")
RESULTS_DIR = os.path.join(KAGGLE_WORKING, "ideaA_results_small")
RESULTS_ARCHIVE = os.path.join(KAGGLE_WORKING, "ideaA_results_small.tar.gz")
PRIOR_ARCHIVE = os.path.join(KAGGLE_WORKING, "ideaA_session7_prior.tar.gz")       # written by part A only
WORK_CANDIDATES = ("/kaggle/temp/ideaA_work", "/tmp/ideaA_work", os.path.join(KAGGLE_WORKING, "ideaA_work"))
WORK_MIN_FREE_GB = 8.0
SESSION_CAP_MIN = 540                 # REGLAS_DE_PARADA.md: no step runs past 9 hours
SETUP_LIMIT_MIN = 15
COLLECT_LIMIT_MIN = 20
MIN_CAPABILITY = (7, 5)
COLLECT_MAX_BYTES = 50000000
COLLECT_EXCLUDE = ("*_checkpoint.json", "*.stale.*")
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
SESSION_DIR_NAME = "session7b"                              # vm/run_session7b.sh OUT
RUN_SCRIPT = "run_session7b.sh"
SUMMARY_NAME = "SESSION7B_SUMMARY.txt"
SUMMARY_JSON = "session7b_summary.json"
PLAN_NAME = "PLAN_SESION_7.md"
DECLARATION_NAME = "SESSION7_EARLIER_RUNS.txt"
LEDGER_NAME = "s7_rule3_ledger_fast.json"               # src/s7_core.py LEDGER_NAME
PRIOR_DIR_NAME = "session7_prior"                       # src/s7_core.py PRIOR_DIR_NAME
CODE_FOLDERS = ("src", "vm", "session7_inputs", PRIOR_DIR_NAME)         # the last one: the files of part A, required
OPTIONAL_CODE_FOLDERS = ()
REQUIRED_CODE_FILES = (
    "REGLAS_DE_PARADA.md", PLAN_NAME, DECLARATION_NAME, "vm/setup.sh", "vm/" + RUN_SCRIPT,
    "vm/collect_small_results.py", "src/rules_gate.py", "src/session7.py", "src/s7_core.py", "src/s7_ledger.py",
    "src/s7_eval.py", "src/s7_rule4.py", "src/s7_summary.py", "src/s6_core.py", "src/s6_rule4.py",
    "src/s5a_radius.py", "src/s5b_core.py", "src/s5b_rule4.py", "src/search5.py", "src/session4.py", "src/s4_rule4.py",
    "src/search4.py", "src/screen_torch.py", "src/search_multi.py", "src/scan_weight1.py", "src/transfer.py",
    "src/s3_common.py", "src/certify_interval.py", "src/exact_matching.py", "src/confirm_hits.py",
    "src/reference_dump.py", "src/compare_reference.py", "src/encode.py", "src/pipeline.py", "src/model.py",
    "src/circuit.py", "src/st_reader.py", "src/_util.py", "src/tests/run_all.py", "src/tests/test_session7.py",
    "session7_inputs/s7_candidates.json", "session7_inputs/s5b_fast_d21_X_paths.json",
    "session7_inputs/s5b_fast_d21_Z_paths.json", "session7_inputs/s5b_fast_d21_summary.json",
    "session7_inputs/s6_rule3_ledger_fast.json", "session7_inputs/compare_fast_d9_summary.json",
    PRIOR_DIR_NAME + "/" + LEDGER_NAME, PRIOR_DIR_NAME + "/s7_hits.json",
    PRIOR_DIR_NAME + "/s7_candidates_results.json", PRIOR_DIR_NAME + "/r43_results.json",
    PRIOR_DIR_NAME + "/r44_results.json",
)
PRIOR_FILES = ()                      # part B packs its LEDGER with its results (ledger_of_part_B/): write_prior_archive
EXIT_MEANING = {
    20: "PART B FINISHED: R4.2 ran; no hit is certified at p = 0.006 (read SESSION7B_SUMMARY.txt)",
    21: "PART B FINISHED: AT LEAST ONE FAILING SET CERTIFIED AT p = 0.006 (R4.2, R4.3 and R4.4 hold; read "
        "SESSION7B_SUMMARY.txt)",
    14: "PART B ENDED WITH SOMETHING NOT DECIDED: R4.2 is not decided (outcome (c): the sets stay at 'the two proofs'), "
        "OR rows were counted in the ledger AFTER being made (the first lines of SESSION7B_SUMMARY.txt say so)",
    10: "PART B STOPPED: a refused start, a failed self-check, or no hit with the two proofs at p = 0.006",
    11: "PART B STOPPED BY RULE 1: a failed hard check on NVIDIA's module; everything stops",
    13: "PART B STOPPED: A DEFECT (the syndrome of a hit is not the one part A certified; read the DEFECT files)",
}

_LOG_LINES = []
_PROBE = r'''
import json
import sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["gpus"] = []
    if out["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            cap = torch.cuda.get_device_capability(i)
            mem = torch.cuda.get_device_properties(i).total_memory
            out["gpus"].append({"index": i, "name": torch.cuda.get_device_name(i),
                                "capability": [int(cap[0]), int(cap[1])], "memory_gb": round(mem / 2.0 ** 30, 1)})
except Exception as exc:
    out["torch_error"] = "%s: %s" % (type(exc).__name__, exc)
print("PROBE_JSON " + json.dumps(out))
'''


def say(text=""):
    line = "[entry %s +%6.1f min] %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), (time.time() - T0) / 60.0, text)
    _LOG_LINES.append(line)
    try:
        print(line)
        sys.stdout.flush()
    except Exception:
        pass


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def free_gb(path):
    try:
        return shutil.disk_usage(path).free / 2.0 ** 30
    except Exception:
        return None


def walk_limited(root, max_depth=6):
    root = os.path.abspath(root)
    base = root.rstrip(os.sep).count(os.sep)
    for folder, dirnames, filenames in os.walk(root):
        if folder.count(os.sep) - base >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        yield folder, dirnames, sorted(filenames)


def machine_report():
    info = {"python": sys.version.replace("\n", " "), "platform": platform.platform(), "logical_cpus": os.cpu_count()}
    say("===== the machine =====")
    say("Python %s; %s; %s logical CPUs" % (sys.version.split()[0], info["platform"], info["logical_cpus"]))
    try:
        with open("/proc/meminfo", "r") as f:
            for ln in f:
                if ln.startswith(("MemTotal", "MemAvailable")):
                    say("memory: " + " ".join(ln.split()))
    except Exception:
        pass
    probe = {}
    try:
        out = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=600)
        for ln in out.stdout.splitlines():
            if ln.startswith("PROBE_JSON "):
                probe = json.loads(ln[len("PROBE_JSON "):])
        if not probe:
            probe = {"torch_error": "the probe printed nothing usable: %s" % ((out.stderr or out.stdout).strip()[-400:],)}
    except Exception as exc:
        probe = {"torch_error": "%s: %s" % (type(exc).__name__, exc)}
    info.update(probe)
    info.setdefault("gpus", [])
    if "torch_error" in info:
        say("PyTorch: NOT usable in this image: %s" % (info["torch_error"],))
    else:
        say("PyTorch %s; a graphics card is visible to PyTorch: %s" % (info.get("torch"), info.get("cuda_available")))
        for g in info["gpus"]:
            say("graphics card %d: %s, capability %d.%d, %.1f GB" % (g["index"], g["name"], g["capability"][0],
                                                                    g["capability"][1], g["memory_gb"]))
    for path in (KAGGLE_WORKING, "/kaggle/temp", "/tmp"):
        if os.path.isdir(path):
            gb = free_gb(path)
            say("free disk space in %s: %s GB" % (path, "%.1f" % (gb,) if gb is not None else "unknown"))
    return info


def machine_refusal(info):
    if "torch_error" in info:
        return "PyTorch cannot be used in this image (%s)" % (info["torch_error"],)
    if not NEEDS_GPU:
        return None
    if not info.get("cuda_available") or not info["gpus"]:
        return ("NO GRAPHICS CARD is visible to PyTorch.  Part B confirms the hits with NVIDIA's 16-bit arithmetic on "
                "it.  kernel-metadata.json: \"enable_gpu\": true and \"machine_shape\": \"NvidiaTeslaT4\"")
    g = info["gpus"][0]
    if tuple(g["capability"]) < MIN_CAPABILITY:
        return "THE GRAPHICS CARD IS OLDER THAN A T4: %s (capability %d.%d)" % (g["name"], g["capability"][0], g["capability"][1])
    return None


def describe_input():
    lines = []
    if not os.path.isdir(KAGGLE_INPUT):
        return ["%s does not exist" % (KAGGLE_INPUT,)]
    for folder, _d, filenames in walk_limited(KAGGLE_INPUT, max_depth=4):
        lines.append("%s/  (%d files)" % (folder, len(filenames)))
        for name in filenames[:40]:
            lines.append("    " + name)
        if len(lines) > 400:
            break
    return lines


def locate_code():
    tree = zips = None
    if os.path.isdir(KAGGLE_INPUT):
        for folder, _d, filenames in walk_limited(KAGGLE_INPUT):
            if "REGLAS_DE_PARADA.md" not in filenames or PLAN_NAME not in filenames:
                continue
            if (os.path.isfile(os.path.join(folder, "vm", RUN_SCRIPT))
                    and os.path.isfile(os.path.join(folder, "src", "session7.py"))
                    and all(os.path.isdir(os.path.join(folder, name)) for name in CODE_FOLDERS)):
                tree = tree or folder
            elif all((name + ".zip") in filenames for name in CODE_FOLDERS):
                zips = zips or folder
    if tree:
        return "tree", tree
    if zips:
        return "zips", zips
    return None, None


def _copy_folder(kind, folder, name):
    target = os.path.join(CODE_DIR, name)
    if kind == "tree":
        shutil.copytree(os.path.join(folder, name), target, dirs_exist_ok=True, copy_function=shutil.copyfile,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        with zipfile.ZipFile(os.path.join(folder, name + ".zip")) as z:
            members = [n for n in z.namelist() if not n.endswith("/")]
            nested = bool(members) and all(n.startswith(name + "/") for n in members)
            os.makedirs(target, exist_ok=True)
            z.extractall(CODE_DIR if nested else target)


def copy_code(kind, folder):
    os.makedirs(CODE_DIR, exist_ok=True)
    for name in sorted(os.listdir(folder)):          # every file at the top of the code dataset (plans, declarations)
        if os.path.isfile(os.path.join(folder, name)) and not name.endswith(".zip"):
            shutil.copyfile(os.path.join(folder, name), os.path.join(CODE_DIR, name))
    for name in CODE_FOLDERS:
        _copy_folder(kind, folder, name)
    for name in OPTIONAL_CODE_FOLDERS:               # copied only when the code dataset carries it
        if os.path.isdir(os.path.join(folder, name)):
            _copy_folder("tree", folder, name)
        elif os.path.isfile(os.path.join(folder, name + ".zip")):
            _copy_folder("zips", folder, name)
    for path, dirnames, filenames in os.walk(CODE_DIR):
        for d in dirnames:
            try:
                os.chmod(os.path.join(path, d), 0o755)
            except OSError:
                pass
        for f in filenames:
            try:
                os.chmod(os.path.join(path, f), 0o644)
            except OSError:
                pass
    return [rel for rel in REQUIRED_CODE_FILES if not os.path.isfile(os.path.join(CODE_DIR, *rel.split("/")))]


def code_hashes():
    lines = []
    for path, dirnames, filenames in os.walk(CODE_DIR):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            full = os.path.join(path, f)
            lines.append("%s  %s" % (sha256_file(full), os.path.relpath(full, CODE_DIR).replace(os.sep, "/")))
    return sorted(lines, key=lambda ln: ln.split("  ", 1)[1])


def priors_from_code():
    """What the code says about the plan and rule 3 (read as text, for STATUS.txt; nothing is imported here)."""
    out = {}
    try:
        with open(os.path.join(CODE_DIR, "src", "s7_core.py"), "r", encoding="utf-8") as f:
            text = f.read()
        m = re.search(r'^PLAN7_SHA256 = "([0-9a-f]{64})"', text, re.M)
        out["PLAN7_SHA256"] = m.group(1) if m else None
        m = re.search(r"^S6_PRIOR, S6_COUNTED = (\d+), (\d+)", text, re.M)
        out["prior"] = (int(m.group(1)) + int(m.group(2))) if m else None
    except Exception as exc:
        out["error"] = repr(exc)
    try:
        with open(os.path.join(CODE_DIR, DECLARATION_NAME), "r", encoding="utf-8") as f:
            out["declaration"] = " | ".join(ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#"))
    except Exception as exc:
        out["declaration"] = "UNREADABLE (%r)" % (exc,)
    out["session7_prior"] = []
    sp = os.path.join(CODE_DIR, PRIOR_DIR_NAME)
    if os.path.isdir(sp):
        for name in sorted(os.listdir(sp)):
            full = os.path.join(sp, name)
            if not os.path.isfile(full):
                continue
            extra = ""
            if name == LEDGER_NAME:
                try:
                    with open(full, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    extra = "prior %s + started %s, " % (d.get("prior_evaluations"), d.get("evaluations_started"))
                except Exception as exc:
                    extra = "unreadable (%r), " % (exc,)
            out["session7_prior"].append("%s: %sSHA-256 %s" % (name, extra, sha256_file(full)))
    return out


def locate_weight(name):
    hits = []
    if os.path.isdir(KAGGLE_INPUT):
        for folder, _d, filenames in walk_limited(KAGGLE_INPUT):
            if name in filenames:
                hits.append(os.path.join(folder, name))
    return hits


def choose_work():
    best = None
    for cand in WORK_CANDIDATES:
        try:
            os.makedirs(cand, exist_ok=True)
            with open(os.path.join(cand, "ENTRY_WORK_FOLDER.txt"), "w", encoding="utf-8") as f:
                f.write("work folder examined by the Kaggle entry file (write test)\n")
        except Exception as exc:
            say("work folder %s cannot be used: %r" % (cand, exc))
            continue
        gb = free_gb(cand) or 0.0
        say("work folder candidate %s: %.1f GB free" % (cand, gb))
        if gb >= WORK_MIN_FREE_GB:
            return cand
        if best is None or gb > best[1]:
            best = (cand, gb)
    return best[0] if best else None


def _stat_fields(pid):
    try:
        with open("/proc/%d/stat" % (int(pid),), "r") as f:
            data = f.read()
        rest = data[data.rindex(")") + 2:].split()
        return rest[0], int(rest[1]), rest[19]
    except Exception:
        return None


def descendants(pid):
    kids = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    for name in names:
        if name.isdigit():
            st = _stat_fields(int(name))
            if st is not None:
                kids.setdefault(st[1], []).append(int(name))
    out, stack = [], [int(pid)]
    while stack:
        for child in kids.get(stack.pop(), []):
            out.append(child)
            stack.append(child)
    return out


def kill_tree(proc, grace_s=60.0):
    started = {}

    def remember(pid):
        st = _stat_fields(pid)
        if st is not None and pid not in started:
            started[pid] = st[2]

    def still_there(pid):
        st = _stat_fields(pid)
        return st is not None and st[2] == started.get(pid) and st[0] not in ("Z", "X")

    remember(proc.pid)
    for p in descendants(proc.pid):
        remember(p)
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 20.0)):
        for p in descendants(proc.pid):
            remember(p)
        for p in list(started):
            if still_there(p):
                try:
                    os.kill(p, sig)
                except Exception:
                    pass
        t_end = time.time() + wait_s
        while time.time() < t_end:
            proc.poll()
            if not any(still_there(p) for p in list(started)):
                return
            time.sleep(1.0)


def run_logged(title, cmd, env, deadline, log_name):
    say("START %s: %s  (stopped at the latest %.0f min after the start of this file)" % (title, " ".join(cmd),
                                                                                        (deadline - T0) / 60.0))
    reached = {"deadline": False}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env, cwd=CODE_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, encoding="utf-8", errors="replace", bufsize=1)

    def watchdog():
        while proc.poll() is None:
            if time.time() > deadline:
                reached["deadline"] = True
                kill_tree(proc)
                return
            time.sleep(5.0)

    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()
    with open(os.path.join(RESULTS_DIR, log_name), "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            line = line.rstrip("\n")
            lf.write(line + "\n")
            lf.flush()
            try:
                print(line)
                sys.stdout.flush()
            except Exception:
                pass
    code = proc.wait()
    watcher.join(timeout=120)
    say("END   %s: exit code %s%s" % (title, code, " (STOPPED AT ITS TIME LIMIT)" if reached["deadline"] else ""))
    return code, reached["deadline"]


def write_status(state):
    state["seconds_total"] = time.time() - T0
    state["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    acc = state.get("rules_accepted")
    accepted_text = "yes" if acc is True else ("NO" if acc is False else "NOT CHECKED (stopped before the check)")
    pri = state.get("priors") or {}
    pin = pri.get("PLAN7_SHA256")
    lines = [
        "IDEA A, SESSION 7, PART %s ON KAGGLE -- STATUS" % (PART.upper(),),
        "status            : %s" % (state.get("status"),),
        "reason            : %s" % (state.get("reason") or "-",),
        "session exit code : %s   (%s; None = the run script did not run)"
        % (state.get("session_exit_code"), "; ".join("%d = %s" % kv for kv in sorted(EXIT_MEANING.items()))),
        "set-up exit code  : %s" % (state.get("setup_exit_code"),),
        "minutes           : %.1f" % (state["seconds_total"] / 60.0,),
        "machine           : %s" % (state.get("gpu_text"),),
        "Python / PyTorch  : %s / %s" % (state.get("python_version"), state.get("torch_version")),
        "rules file SHA-256: %s" % (state.get("rules_sha256"),),
        "rules accepted    : %s   (%s)" % (accepted_text, state.get("rules_acceptance_line")),
        "plan file SHA-256 : %s   (%s of the code dataset; pinned in src/s7_core.py: %s; equal: %s)"
        % (state.get("plan_sha256"), PLAN_NAME, pin,
           {True: "yes", False: "NO (the run refuses to start)"}.get(
               (state.get("plan_sha256") == pin) if (pin and state.get("plan_sha256")) else None, "NOT CHECKED")),
        "rule 3, Fast model: prior %s before session 7 (src/s7_core.py; checked there against the pinned ledger of "
        "session 6); session 7 may count 3,543 in all and never passes 496,708" % (pri.get("prior"),),
        "earlier runs      : declared in %s: %s" % (DECLARATION_NAME, pri.get("declaration")),
        "session7_prior/   : %s" % ("; ".join(pri.get("session7_prior") or []) or "not in the code dataset",),
        "ledger of part B  : %s" % (state.get("prior_archive") or "-",),
        "outputs           : written to %s" % (state.get("work"),),
        "",
        "Kaggle's own status 'complete' only says that the notebook ended.  What the run found is in",
        "%s (in this folder, when the run script ran)." % (SUMMARY_NAME,),
        "Nothing was shut down or deleted.",
    ]
    write_text(os.path.join(RESULTS_DIR, "STATUS.txt"), "\n".join(lines) + "\n")
    write_text(os.path.join(RESULTS_DIR, "STATUS.json"), json.dumps(state, indent=2, sort_keys=True, default=repr) + "\n")
    return lines


def write_archive(state):
    try:
        write_text(os.path.join(RESULTS_DIR, "entry_log.txt"), "\n".join(_LOG_LINES) + "\n")
        tmp = RESULTS_ARCHIVE + ".tmp"
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(RESULTS_DIR, arcname=os.path.basename(RESULTS_DIR))
        os.replace(tmp, RESULTS_ARCHIVE)
        print("[entry] small results: %s (%.1f MB)" % (RESULTS_ARCHIVE, os.path.getsize(RESULTS_ARCHIVE) / 2.0 ** 20))
        print("[entry] STATUS: %s" % (state.get("status"),))
        sys.stdout.flush()
    except Exception:
        try:
            print("[entry] the archive of the small results could not be written:\n" + traceback.format_exc())
        except Exception:
            pass


def write_prior_archive(state):
    """PART B PACKS ITS LEDGER WITH ITS RESULTS (PLAN_SESION_7.md section 4, "Each part runs once"): the ledger of rule
    3 of this run is copied into the small results, under ledger_of_part_B/, with its SHA-256.  When it reserved part
    B's passes ('nvidia_rows' in its 'by_use'), the coordinator copies it into kaggle/dataset_code/session7_prior/ the
    moment the results are downloaded (kaggle/PASOS_KAGGLE_S7.md, B4); a later start finds it and refuses only once a
    version of the code dataset carries that copy."""
    if PART != "a":
        work = state.get("work")
        src = os.path.join(work, SESSION_DIR_NAME, LEDGER_NAME) if work else None
        if not src or not os.path.isfile(src):
            state["prior_archive"] = ("no ledger of part B was written (the run stopped before it opened its ledger: "
                                      "nothing was counted)")
            return
        dest = os.path.join(RESULTS_DIR, "ledger_of_part_B")
        os.makedirs(dest, exist_ok=True)
        shutil.copyfile(src, os.path.join(dest, LEDGER_NAME))
        sha = sha256_file(src)
        try:
            with open(src, "r", encoding="utf-8") as f:
                d = json.load(f)
            counted = "prior %s + started %s; by use %s; records %s" % (
                d.get("prior_evaluations"), d.get("evaluations_started"), json.dumps(d.get("by_use"), sort_keys=True),
                sorted((d.get("records") or {}).keys()))
        except Exception as exc:
            counted = "unreadable (%r)" % (exc,)
        write_text(os.path.join(dest, "README.txt"),
                   "The ledger of rule 3 of PART B of session 7 (SHA-256 %s; %s).\nONLY IF it reserved part B's passes "
                   "('nvidia_rows' in its 'by_use'): copy %s into kaggle/dataset_code/session7_prior/ (over part A's "
                   "ledger) the moment these results are downloaded (kaggle/PASOS_KAGGLE_S7.md, B4); each part runs "
                   "once.  The copy has an effect only once a version of the code dataset carries it: a later start then "
                   "finds this ledger and refuses.  A ledger that reserved nothing is NOT copied (part B may then be sent "
                   "once more).\n" % (sha, counted, LEDGER_NAME))
        state["prior_archive"] = "the ledger of part B is in the small results: ledger_of_part_B/%s (SHA-256 %s; %s)" % (
            LEDGER_NAME, sha, counted)
        say("the ledger of part B: %s" % (state["prior_archive"],))
        return
    work = state.get("work")
    root = os.path.join(work, SESSION_DIR_NAME) if work else None
    ledger = os.path.join(root, LEDGER_NAME) if root else None
    if not ledger or not os.path.isfile(ledger):
        state["prior_archive"] = "not written (the run did not start counting: no ledger of rule 3)"
        return
    present = [(os.path.join(root, *parts), name) for parts, name in PRIOR_FILES if os.path.isfile(os.path.join(root, *parts))]
    sums = "".join("%s  %s\n" % (sha256_file(p), n) for p, n in present)
    try:
        tmp = PRIOR_ARCHIVE + ".tmp"
        stage = os.path.join(KAGGLE_WORKING, "ideaA_session7_prior")
        os.makedirs(stage, exist_ok=True)
        for p, n in present:
            shutil.copyfile(p, os.path.join(stage, n))
        write_text(os.path.join(stage, "SHA256SUMS.txt"), sums)
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(stage, arcname="ideaA_session7_prior")
        os.replace(tmp, PRIOR_ARCHIVE)
        state["prior_archive"] = "%s: %s" % (PRIOR_ARCHIVE, ", ".join(n for _p, n in present))
    except Exception as exc:
        state["prior_archive"] = "could not be written: %s: %s" % (type(exc).__name__, exc)


def finish(state):
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        work = state.get("work")
        collector = os.path.join(CODE_DIR, "vm", "collect_small_results.py")
        if work and os.path.isdir(work) and os.path.isfile(collector):
            # only the output folder of the run and the set-up logs: NVIDIA's clone (under the work folder) is not walked
            cmd = [sys.executable, collector, "--root", "session7b=" + os.path.join(work, SESSION_DIR_NAME),
                   "--root", "setup_logs=" + os.path.join(work, "logs"), "--dest", RESULTS_DIR,
                   "--max-bytes", str(int(COLLECT_MAX_BYTES))]
            for pat in COLLECT_EXCLUDE:
                cmd += ["--exclude", pat]
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0 * COLLECT_LIMIT_MIN)
                for ln in (out.stdout + out.stderr).splitlines()[-30:]:
                    say(ln)
                state["collector_exit_code"] = out.returncode
            except Exception as exc:
                state["collector_error"] = "%s: %s" % (type(exc).__name__, exc)
                say("the small results could not be collected: %s" % (state["collector_error"],))
        try:
            write_prior_archive(state)
        except Exception:
            say("the archive for part B failed:\n" + traceback.format_exc())
        summary = None
        if work:
            for name in (SUMMARY_NAME, SUMMARY_JSON):
                path = os.path.join(work, SESSION_DIR_NAME, name)
                if os.path.isfile(path):
                    with open(path, "r", encoding="utf-8", errors="replace") as f:
                        text = f.read()
                    write_text(os.path.join(RESULTS_DIR, name), text)
                    if name == SUMMARY_NAME:
                        summary = text
        lines = write_status(state)
        if summary:
            say("===== %s =====" % (SUMMARY_NAME,))
            for ln in summary.splitlines():
                say(ln)
        say("===== STATUS =====")
        for ln in lines:
            say(ln)
    except Exception:
        say("the small results folder could not be completed:\n" + traceback.format_exc())
    write_archive(state)


def stop_cleanly(state, status, reason):
    state["status"] = status
    state["reason"] = reason
    say("STOP (clean): %s" % (status,))
    say("REASON: %s" % (reason,))


def main():
    state = {"status": "ENTRY FILE DID NOT FINISH", "reason": None, "session_exit_code": None, "setup_exit_code": None,
             "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)), "work": None, "part": PART.upper()}
    try:
        try:
            sys.stdout.reconfigure(errors="backslashreplace")
        except Exception:
            pass
        os.makedirs(RESULTS_DIR, exist_ok=True)
        say("Idea A, session 7, part %s: entry file of the private Kaggle notebook" % (PART.upper(),))
        info = machine_report()
        state["machine"] = info
        state["python_version"] = sys.version.split()[0]
        state["torch_version"] = info.get("torch")
        state["gpu_text"] = ("%s (CUDA compute capability %d.%d)" % (info["gpus"][0]["name"], info["gpus"][0]["capability"][0],
                                                                      info["gpus"][0]["capability"][1])
                             if info["gpus"] else "no graphics card visible to PyTorch%s" % ("" if NEEDS_GPU else
                                                                                           " (none is needed in part A)",))
        refusal = machine_refusal(info)
        if refusal:
            stop_cleanly(state, "NOT STARTED: the machine cannot be used", refusal)
            return state
        say("===== the code dataset under %s =====" % (KAGGLE_INPUT,))
        kind, folder = locate_code()
        if kind is None:
            for ln in describe_input():
                say("    " + ln)
            stop_cleanly(state, "NOT STARTED: the code dataset of session 7 was not found",
                         "no folder under %s holds REGLAS_DE_PARADA.md and %s with %s (or their .zip files).  Is the "
                         "NEW version of the code dataset attached (with %s/, the files of part A), and was it sent with "
                         "--dir-mode zip?" % (KAGGLE_INPUT, PLAN_NAME, ", ".join(n + "/" for n in CODE_FOLDERS),
                                              PRIOR_DIR_NAME))
            return state
        say("code found in %s (%s)" % (folder, "folders" if kind == "tree" else "zip files"))
        missing = copy_code(kind, folder)
        state["code_source"] = folder
        if missing:
            stop_cleanly(state, "NOT STARTED: the code dataset is incomplete",
                         "these files are missing in the copy %s: %s" % (CODE_DIR, ", ".join(missing)))
            return state
        hashes = code_hashes()
        write_text(os.path.join(RESULTS_DIR, "code_files_sha256.txt"), "\n".join(hashes) + "\n")
        state["plan_sha256"] = sha256_file(os.path.join(CODE_DIR, PLAN_NAME))
        state["priors"] = priors_from_code()
        say("code copied to %s (%d files); %s SHA-256 %s (pinned in src/s7_core.py: %s)"
            % (CODE_DIR, len(hashes), PLAN_NAME, state["plan_sha256"], state["priors"].get("PLAN7_SHA256")))
        say("===== the author's acceptance of stop rule 1 (REGLAS_DE_PARADA.md of the code dataset) =====")
        gate_json = os.path.join(RESULTS_DIR, "rules_gate_entry.json")
        gate_env = dict(os.environ)
        gate_env["PYTHONIOENCODING"] = "utf-8"
        out = subprocess.run([sys.executable, os.path.join(CODE_DIR, "src", "rules_gate.py"),
                              "--rules", os.path.join(CODE_DIR, "REGLAS_DE_PARADA.md"), "--out", gate_json],
                             capture_output=True, encoding="utf-8", errors="replace", timeout=300, env=gate_env)
        for ln in (out.stdout + out.stderr).splitlines():
            say(ln)
        try:
            with open(gate_json, "r", encoding="utf-8") as f:
                gate = json.load(f)
        except Exception:
            gate = {}
        state.update({"rules_sha256": gate.get("rules_sha256"), "rules_accepted": gate.get("accepted"),
                      "rules_acceptance_line": gate.get("acceptance_line")})
        if out.returncode != 0:
            stop_cleanly(state, "NOT STARTED: REGLAS_DE_PARADA.md does not record the author's acceptance of the rule "
                                "text this code implements",
                         "rules_gate.py ended with code %s (%s).  Nothing was installed and no step was run"
                         % (out.returncode, gate.get("reason")))
            return state
        say("===== the weights dataset under %s =====" % (KAGGLE_INPUT,))
        hits = locate_weight(FAST_NAME)
        if not hits:
            for ln in describe_input():
                say("    " + ln)
            stop_cleanly(state, "NOT STARTED: the Fast weight file was not found",
                         "%s is not under %s.  Is the weights dataset attached?" % (FAST_NAME, KAGGLE_INPUT))
            return state
        state["weights"] = {"fast": hits[0]}
        say("weight file (fast): %s, %d bytes" % (hits[0], os.path.getsize(hits[0])))
        work = choose_work()
        if work is None:
            stop_cleanly(state, "NOT STARTED: no writable work folder", "none of %r can be used" % (WORK_CANDIDATES,))
            return state
        state["work"] = work
        try:
            socket.create_connection(("pypi.org", 443), timeout=20).close()
        except Exception as exc:
            stop_cleanly(state, "NOT STARTED: no Internet access",
                         "pypi.org cannot be reached (%r).  \"enable_internet\": true in kernel-metadata.json" % (exc,))
            return state
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "IDEA_A_SESSION_T0": str(int(T0)),
                    "SESSION_CAP_MIN": str(SESSION_CAP_MIN), "FAST_WEIGHTS": hits[0],
                    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                    "PIP_ROOT_USER_ACTION": "ignore"})
        if NEEDS_GPU:
            # NVIDIA's code runs with the machine's own cuBLAS setting: nothing is set for it here
            env.update({"REQUIRE_GPU": "1", "CUDA_VISIBLE_DEVICES": "0"})
        cap_end = T0 + 60.0 * SESSION_CAP_MIN
        code, late = run_logged("vm/setup.sh (Kaggle mode, part base)", ["bash", os.path.join(CODE_DIR, "vm", "setup.sh")],
                                env, min(cap_end, T0 + 60.0 * SETUP_LIMIT_MIN), "setup_console.log")
        state["setup_exit_code"] = code
        if code != 0 or late:
            stop_cleanly(state, "NOT STARTED: the set-up failed",
                         "vm/setup.sh ended with exit code %s%s; see setup_console.log" % (code, " (time limit)" if late else ""))
            return state
        env.pop("IDEA_A_SETUP_PART", None)
        code, late = run_logged("vm/" + RUN_SCRIPT, ["bash", os.path.join(CODE_DIR, "vm", RUN_SCRIPT)], env,
                                cap_end, "session_console.log")
        state["session_exit_code"] = code
        if late:
            state["status"] = "RUN STOPPED BY THE 9-HOUR CAP OF THE ENTRY FILE"
            state["reason"] = "the run script was still running %d min after the start" % (SESSION_CAP_MIN,)
        else:
            state["status"] = EXIT_MEANING.get(code, "THE RUN ENDED ABNORMALLY (exit code %s; read session_console.log)" % (code,))
        return state
    except BaseException:
        state["status"] = "ENTRY FILE FAILED"
        state["reason"] = traceback.format_exc()
        say("the entry file failed:\n" + state["reason"])
        return state
    finally:
        finish(state)


if __name__ == "__main__":
    main()
