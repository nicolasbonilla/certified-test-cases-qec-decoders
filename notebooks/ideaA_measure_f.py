#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ideaA_measure_f.py -- entry file of the PRIVATE Kaggle notebook that runs MEASUREMENT F of "Idea A"
(PLAN_MEDIDA_F.md, second text: at d = T = 9, Fast model, bases X and Z, p = 0.003, 0.002, 0.0015 and 0.001, the
logical errors of the pipeline and of PyMatching alone on the same sampled shots).  ONE RUN: the measurement is not
resumed and not repeated.  It is the entry file of session 6 with the names of
this measurement and without what the measurement does not have (no modes, no rule 4, nothing of NVIDIA's code).

It holds no secret and no credential of any kind, and it downloads no weight file.  It needs:
  * the accelerator "GPU T4" (ONE Tesla T4, or newer; an older card is refused).  The 32-bit screen of the
    measurement runs on the graphics card;
  * Internet on: pip installs stim 1.16.0 and pymatching 2.4.0 (vm/setup.sh, part base).  NOTHING ELSE is downloaded:
    NVIDIA's repository is not cloned and NVIDIA's code is not run by this measurement;
  * two PRIVATE datasets of the same account attached as data sources:
      - the weight files (the Fast file is found under /kaggle/input by its published name; the other weight file is
        never opened);
      - the project code: REGLAS_DE_PARADA.md, PLAN_MEDIDA_F.md, src/ and vm/ (as folders, or as .zip files when
        Kaggle did not unpack them); OPTIONALLY f_prior/ with the f_ledger.json of an earlier run of the measurement
        (only if the author decides on a later run: kaggle/PASOS_KAGGLE_F.md).

What it does, in this order:
  1. FIRST THING: prints the graphics card, the Python and PyTorch versions and the free disk space.  No graphics
     card, or one older than a T4: it says so and stops cleanly;
  2. finds the code under /kaggle/input (read-only) and copies it to /kaggle/working/ideaA_code;
  3. checks the author's acceptance of stop rule 1 in the REGLAS_DE_PARADA.md of that copy (src/rules_gate.py,
     unchanged since session 1).  Not so: it stops cleanly; nothing is installed;
  4. finds the Fast weight file by its published name (not opened here) and runs vm/setup.sh in its Kaggle mode with
     IDEA_A_SETUP_PART=base (stim and pymatching only);
  5. runs vm/run_measure_f.sh (no step runs past 9 hours counted from the start of THIS file).  The work folder is
     under /kaggle/working, so the checkpoint (written after every block of 100,000 shots) and the ledger of the
     measurement are in the notebook's output at every moment.  WHILE IT RUNS, every 10 minutes, the small files are
     copied to /kaggle/working/ideaA_results_small/ and ideaA_results_small.tar.gz is written again: a notebook
     killed from outside still leaves what it did;
  6. ALWAYS, whatever happened: writes the SMALL results folder /kaggle/working/ideaA_results_small/ and
     ideaA_results_small.tar.gz (F_SUMMARY.txt, f_results.json, STATUS.txt, the checkpoint, the ledger, the port
     check, the logs, the hashes of the code).  Only that archive needs to be downloaded.

It never raises and never calls sys.exit: every stop is a clean end with the reason in STATUS.txt.  Kaggle's status
"complete" means "the notebook ended", nothing more: read STATUS.txt and F_SUMMARY.txt.  Nothing is shut down or
deleted by this file.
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

T0 = time.time()
KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"
CODE_DIR = os.path.join(KAGGLE_WORKING, "ideaA_code")
RESULTS_DIR = os.path.join(KAGGLE_WORKING, "ideaA_results_small")
RESULTS_ARCHIVE = os.path.join(KAGGLE_WORKING, "ideaA_results_small.tar.gz")
# the work folder is under /kaggle/working FIRST: what the measurement writes is small, and it must be in the
# notebook's output at every moment (the other candidates only if that one cannot be written)
WORK_CANDIDATES = (os.path.join(KAGGLE_WORKING, "ideaA_work"), "/kaggle/temp/ideaA_work", "/tmp/ideaA_work")
WORK_MIN_FREE_GB = 2.0
SESSION_CAP_MIN = 540                 # REGLAS_DE_PARADA.md: no step runs past 9 hours
SETUP_LIMIT_MIN = 15
COLLECT_LIMIT_MIN = 10
SNAPSHOT_EVERY_S = 600.0              # while the measurement runs: the small files and the archive, again
MIN_CAPABILITY = (7, 5)
COLLECT_MAX_BYTES = 50000000
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
OUT_DIR_NAME = "measure_f"                                 # vm/run_measure_f.sh OUT
SUMMARY_NAME = "F_SUMMARY.txt"
RESULTS_NAME = "f_results.json"
PLAN_NAME = "PLAN_MEDIDA_F.md"
LIVE_FILES = ("f_checkpoint.json", "f_ledger.json", "f_port_check.json", "F_SCREEN_DISAGREES.json", "flags.txt",
              "steps.tsv", SUMMARY_NAME, RESULTS_NAME)
CODE_FOLDERS = ("src", "vm")
OPTIONAL_CODE_FOLDERS = ("f_prior",)           # only if the author decides on a later run (kaggle/PASOS_KAGGLE_F.md)
REQUIRED_CODE_FILES = (
    "REGLAS_DE_PARADA.md", PLAN_NAME, "vm/setup.sh", "vm/run_measure_f.sh", "vm/collect_small_results.py",
    "src/rules_gate.py", "src/f_core.py", "src/f_stats.py", "src/f_ledger.py", "src/f_reeval.py", "src/f_measure.py",
    "src/f_summary.py", "src/screen_torch.py", "src/scan_weight1.py", "src/s5b_core.py", "src/encode.py",
    "src/pipeline.py", "src/model.py", "src/circuit.py", "src/st_reader.py", "src/_util.py", "src/tests/run_all.py",
    "src/tests/test_measure_f.py", "src/tests/test_screen_torch.py", "src/tests/test_pipeline.py",
    "src/tests/test_integration.py", "src/tests/test_circuit.py", "src/tests/test_encode.py", "src/tests/test_model.py",
    "src/tests/test_st_reader.py",
)
EXIT_MEANING = {
    0: "MEASUREMENT FINISHED: all four values of p ran to their number of shots",
    14: "MEASUREMENT FINISHED; AT LEAST ONE VALUE OF p WAS CUT BY THE CLOCK (it is given with the shots made)",
    10: "MEASUREMENT STOPPED EARLY: a refused start, a failed self-check, the cap of double-precision passes, a kill, "
        "a defect or an error (plan section 5: after the cap of double-precision passes, a signal or a kill from "
        "outside, a p that is 'complete' or 'cut' keeps its sentences and the p in progress has none; after a "
        "defect or an unexpected error NO sentence is said for any p; F_SUMMARY.txt says which of the two it is, "
        "'EXIT 10, THE CAUSE'; nothing is resumed or repeated)",
    11: "MEASUREMENT STOPPED BY RULE 2: the zero syndrome gives a correction; no shot was sampled",
    15: "MEASUREMENT STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (the port check, or a re-evaluated shot): no "
        "sentence is said for any p; nothing is resumed or repeated",
}

_LOG_LINES = []
_PROBE = r'''
import json
import sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda_build"] = torch.version.cuda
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
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=120)
            info["nvidia_smi"] = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
            for ln in info["nvidia_smi"]:
                say("graphics card (nvidia-smi): " + ln)
        except Exception as exc:
            say("graphics card (nvidia-smi): could not be run: %r" % (exc,))
    else:
        say("graphics card: the command nvidia-smi does not exist on this machine")
    say("Python %s; %s; %s logical CPUs" % (sys.version.split()[0], info["platform"], info["logical_cpus"]))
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


def gpu_refusal(info):
    if "torch_error" in info:
        return "PyTorch cannot be used in this image (%s)" % (info["torch_error"],)
    if not info.get("cuda_available") or not info["gpus"]:
        return ("NO GRAPHICS CARD is visible to PyTorch.  The 32-bit screen of the measurement runs on the graphics "
                "card.  kernel-metadata.json: \"enable_gpu\": true and \"machine_shape\": \"NvidiaTeslaT4\"; or push "
                "with --accelerator NvidiaTeslaT4")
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
            if (os.path.isfile(os.path.join(folder, "vm", "run_measure_f.sh"))
                    and os.path.isfile(os.path.join(folder, "src", "f_measure.py"))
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
    for name in ("REGLAS_DE_PARADA.md", PLAN_NAME):
        if os.path.isfile(os.path.join(folder, name)):
            shutil.copyfile(os.path.join(folder, name), os.path.join(CODE_DIR, name))
    for name in CODE_FOLDERS:
        _copy_folder(kind, folder, name)
    for name in OPTIONAL_CODE_FOLDERS:              # copied only when the code dataset carries it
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


def pins_from_code():
    """What the code says about the plan (read as text, for STATUS.txt; nothing is imported here): the plan's pin
    (src/f_core.py, the ONE constant) and the caps of the measurement's own ledger; and the ledger of an earlier run
    when it travels with the code (f_prior/)."""
    out = {}
    try:
        with open(os.path.join(CODE_DIR, "src", "f_core.py"), "r", encoding="utf-8") as f:
            text = f.read()
        m = re.search(r'^PLAN_F_SHA256 = "([0-9a-f]{64})"', text, re.M)
        out["PLAN_F_SHA256"] = m.group(1) if m else None
        for name in ("CAP_SCREENED", "CAP_F64", "BLOCK_SHOTS"):
            m = re.search(r"^%s = (\d+)" % (name,), text, re.M)
            out[name] = int(m.group(1)) if m else None
    except Exception as exc:
        out["error"] = repr(exc)
    out["f_prior"] = []
    sp = os.path.join(CODE_DIR, "f_prior")
    if os.path.isdir(sp):
        for name in sorted(os.listdir(sp)):
            full = os.path.join(sp, name)
            if os.path.isfile(full):
                out["f_prior"].append("%s: SHA-256 %s" % (name, sha256_file(full)))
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


def kill_tree(proc, grace_s=200.0):
    """SIGTERM to the whole tree, then SIGKILL.  The grace is long: after the signal the measurement closes the
    blocks already screened (at most 90 s) and writes its checkpoint."""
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


def snapshot(state):
    """While the measurement runs: the small files of its output folder, copied under ideaA_results_small/live/, and
    the archive written again (atomically).  Never raises."""
    try:
        work = state.get("work")
        out = os.path.join(work, OUT_DIR_NAME) if work else None
        if not out or not os.path.isdir(out):
            return
        live = os.path.join(RESULTS_DIR, "live")
        os.makedirs(live, exist_ok=True)
        for name in LIVE_FILES:
            src = os.path.join(out, name)
            if os.path.isfile(src) and os.path.getsize(src) <= COLLECT_MAX_BYTES:
                shutil.copyfile(src, os.path.join(live, name + ".tmp"))
                os.replace(os.path.join(live, name + ".tmp"), os.path.join(live, name))
        logs = os.path.join(out, "logs")
        if os.path.isdir(logs):
            os.makedirs(os.path.join(live, "logs"), exist_ok=True)
            for name in sorted(os.listdir(logs)):
                src = os.path.join(logs, name)
                if os.path.isfile(src) and os.path.getsize(src) <= COLLECT_MAX_BYTES:
                    shutil.copyfile(src, os.path.join(live, "logs", name))
        write_text(os.path.join(live, "README.txt"),
                   "Copies made WHILE the measurement was running (the last one at %s, %.0f min after the start): the "
                   "checkpoint after the last closed block, the ledger, the logs.  If STATUS.txt next to this folder "
                   "does not say how the session ended, the notebook was killed from outside and these files are what "
                   "it left: src/f_measure.py summarize --out <a folder holding f_checkpoint.json and f_ledger.json> "
                   "writes the summary from them (standard library only).\n"
                   % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), (time.time() - T0) / 60.0))
        state["last_snapshot_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_status(dict(state, status="THE NOTEBOOK IS STILL RUNNING, OR WAS KILLED FROM OUTSIDE (this file was "
                                        "written during the run; read live/README.txt)"))
        write_archive(state, quiet=True)
    except Exception:
        try:
            print("[entry] a snapshot failed:\n" + traceback.format_exc())
        except Exception:
            pass


def run_logged(title, cmd, env, deadline, log_name, state=None, snapshots=False):
    say("START %s: %s  (stopped at the latest %.0f min after the start of this file)" % (title, " ".join(cmd),
                                                                                        (deadline - T0) / 60.0))
    reached = {"deadline": False}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env, cwd=CODE_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, encoding="utf-8", errors="replace", bufsize=1)

    def watchdog():
        t_snap = time.time() + SNAPSHOT_EVERY_S
        while proc.poll() is None:
            if time.time() > deadline:
                reached["deadline"] = True
                kill_tree(proc)
                return
            if snapshots and state is not None and time.time() >= t_snap:
                snapshot(state)
                t_snap = time.time() + SNAPSHOT_EVERY_S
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
    watcher.join(timeout=300)
    say("END   %s: exit code %s%s" % (title, code, " (STOPPED AT ITS TIME LIMIT)" if reached["deadline"] else ""))
    return code, reached["deadline"]


def write_status(state):
    state["seconds_total"] = time.time() - T0
    state["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    acc = state.get("rules_accepted")
    accepted_text = "yes" if acc is True else ("NO" if acc is False else "NOT CHECKED (stopped before the check)")
    pins = state.get("pins") or {}
    pin = pins.get("PLAN_F_SHA256")
    lines = [
        "IDEA A, MEASUREMENT F ON KAGGLE -- STATUS",
        "status            : %s" % (state.get("status"),),
        "reason            : %s" % (state.get("reason") or "-",),
        "session exit code : %s   (%s; None = the measurement did not run)"
        % (state.get("session_exit_code"), "; ".join("%d = %s" % kv for kv in sorted(EXIT_MEANING.items()))),
        "set-up exit code  : %s" % (state.get("setup_exit_code"),),
        "minutes           : %.1f" % (state["seconds_total"] / 60.0,),
        "graphics card     : %s" % (state.get("gpu_text"),),
        "Python / PyTorch  : %s / %s" % (state.get("python_version"), state.get("torch_version")),
        "rules file SHA-256: %s" % (state.get("rules_sha256"),),
        "rules accepted    : %s   (%s)" % (accepted_text, state.get("rules_acceptance_line")),
        "plan file SHA-256 : %s   (%s of the code dataset; pinned in src/f_core.py: %s; equal: %s)"
        % (state.get("plan_sha256"), PLAN_NAME, pin,
           {True: "yes", False: "NO (the measurement refuses to start)"}.get(
               (state.get("plan_sha256") == pin) if (pin and state.get("plan_sha256")) else None, "NOT CHECKED")),
        "own ledger        : f_ledger.json of the measurement; caps %s screened shots and %s double-precision passes "
        "(src/f_core.py).  The ledger of the searches is not read or written by this measurement"
        % (pins.get("CAP_SCREENED"), pins.get("CAP_F64")),
        "earlier run       : %s" % ("; ".join(pins.get("f_prior") or []) or
                                    "none (no f_prior/ in the code dataset: this is the one run the plan foresees)",),
        "work folder       : %s   (the checkpoint and the ledger are in %s/%s)"
        % (state.get("work"), state.get("work"), OUT_DIR_NAME),
        "last copy made while running: %s" % (state.get("last_snapshot_utc") or "-",),
        "",
        "Kaggle's own status 'complete' only says that the notebook ended.  What the measurement found is in",
        "%s and %s (in this folder, when the measurement ran)." % (SUMMARY_NAME, RESULTS_NAME),
        "Nothing was shut down or deleted.",
    ]
    write_text(os.path.join(RESULTS_DIR, "STATUS.txt"), "\n".join(lines) + "\n")
    write_text(os.path.join(RESULTS_DIR, "STATUS.json"), json.dumps(state, indent=2, sort_keys=True, default=repr) + "\n")
    return lines


def write_archive(state, quiet=False):
    try:
        write_text(os.path.join(RESULTS_DIR, "entry_log.txt"), "\n".join(_LOG_LINES) + "\n")
        tmp = RESULTS_ARCHIVE + ".tmp"
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(RESULTS_DIR, arcname=os.path.basename(RESULTS_DIR))
        os.replace(tmp, RESULTS_ARCHIVE)
        if not quiet:
            print("[entry] small results: %s (%.1f MB)" % (RESULTS_ARCHIVE, os.path.getsize(RESULTS_ARCHIVE) / 2.0 ** 20))
            print("[entry] STATUS: %s" % (state.get("status"),))
            sys.stdout.flush()
    except Exception:
        try:
            print("[entry] the archive of the small results could not be written:\n" + traceback.format_exc())
        except Exception:
            pass


def finish(state):
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        work = state.get("work")
        collector = os.path.join(CODE_DIR, "vm", "collect_small_results.py")
        if work and os.path.isdir(work) and os.path.isfile(collector):
            cmd = [sys.executable, collector, "--root", "work=" + work, "--dest", RESULTS_DIR,
                   "--max-bytes", str(int(COLLECT_MAX_BYTES))]
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0 * COLLECT_LIMIT_MIN)
                for ln in (out.stdout + out.stderr).splitlines()[-30:]:
                    say(ln)
                state["collector_exit_code"] = out.returncode
            except Exception as exc:
                state["collector_error"] = "%s: %s" % (type(exc).__name__, exc)
                say("the small results could not be collected: %s" % (state["collector_error"],))
        summary = None
        if work:
            for name in (SUMMARY_NAME, RESULTS_NAME, "f_ledger.json", "f_checkpoint.json"):
                path = os.path.join(work, OUT_DIR_NAME, name)
                if os.path.isfile(path):
                    shutil.copyfile(path, os.path.join(RESULTS_DIR, name))
                    if name == SUMMARY_NAME:
                        with open(path, "r", encoding="utf-8", errors="replace") as f:
                            summary = f.read()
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
             "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)), "work": None}
    try:
        try:
            sys.stdout.reconfigure(errors="backslashreplace")
        except Exception:
            pass
        os.makedirs(RESULTS_DIR, exist_ok=True)
        say("Idea A, measurement F: entry file of the private Kaggle notebook")
        info = machine_report()
        state["machine"] = info
        state["python_version"] = sys.version.split()[0]
        state["torch_version"] = info.get("torch")
        state["gpu_text"] = ("%s (CUDA compute capability %d.%d)" % (info["gpus"][0]["name"], info["gpus"][0]["capability"][0],
                                                                      info["gpus"][0]["capability"][1])
                             if info["gpus"] else "none visible to PyTorch")
        refusal = gpu_refusal(info)
        if refusal:
            stop_cleanly(state, "NOT STARTED: no usable graphics card", refusal)
            return state
        say("===== the code dataset under %s =====" % (KAGGLE_INPUT,))
        kind, folder = locate_code()
        if kind is None:
            for ln in describe_input():
                say("    " + ln)
            stop_cleanly(state, "NOT STARTED: the code dataset of measurement F was not found",
                         "no folder under %s holds REGLAS_DE_PARADA.md and %s with src/ and vm/ (or their .zip files).  "
                         "Is the NEW version of the code dataset attached, and was it sent with --dir-mode zip?"
                         % (KAGGLE_INPUT, PLAN_NAME))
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
        state["pins"] = pins_from_code()
        say("code copied to %s (%d files); %s SHA-256 %s (pinned in src/f_core.py: %s)"
            % (CODE_DIR, len(hashes), PLAN_NAME, state["plan_sha256"], state["pins"].get("PLAN_F_SHA256")))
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
        if not os.path.abspath(work).startswith(KAGGLE_WORKING):
            say("NOTE: the work folder is NOT under %s: the checkpoint reaches the notebook's output only through the "
                "copies made every %d minutes and at the end" % (KAGGLE_WORKING, int(SNAPSHOT_EVERY_S / 60)))
        try:
            socket.create_connection(("pypi.org", 443), timeout=20).close()
        except Exception as exc:
            stop_cleanly(state, "NOT STARTED: no Internet access",
                         "pypi.org cannot be reached (%r).  \"enable_internet\": true in kernel-metadata.json" % (exc,))
            return state
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "IDEA_A_SESSION_T0": str(int(T0)),
                    "SESSION_CAP_MIN": str(SESSION_CAP_MIN), "REQUIRE_GPU": "1", "FAST_WEIGHTS": hits[0],
                    "CUDA_VISIBLE_DEVICES": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                    "PIP_ROOT_USER_ACTION": "ignore"})
        cap_end = T0 + 60.0 * SESSION_CAP_MIN
        code, late = run_logged("vm/setup.sh (Kaggle mode, part base)", ["bash", os.path.join(CODE_DIR, "vm", "setup.sh")],
                                env, min(cap_end, T0 + 60.0 * SETUP_LIMIT_MIN), "setup_console.log")
        state["setup_exit_code"] = code
        if code != 0 or late:
            stop_cleanly(state, "NOT STARTED: the set-up failed",
                         "vm/setup.sh ended with exit code %s%s; see setup_console.log" % (code, " (time limit)" if late else ""))
            return state
        env.pop("IDEA_A_SETUP_PART", None)
        code, late = run_logged("vm/run_measure_f.sh", ["bash", os.path.join(CODE_DIR, "vm", "run_measure_f.sh")], env,
                                cap_end, "session_console.log", state=state, snapshots=True)
        state["session_exit_code"] = code
        if late:
            state["status"] = "MEASUREMENT STOPPED BY THE 9-HOUR CAP OF THE ENTRY FILE"
            state["reason"] = ("the script was still running %d min after the start; what the checkpoint holds is in "
                               "the small results" % (SESSION_CAP_MIN,))
        else:
            state["status"] = EXIT_MEANING.get(code, "MEASUREMENT ENDED ABNORMALLY (exit code %s; read session_console.log)" % (code,))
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
