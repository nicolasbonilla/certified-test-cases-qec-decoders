#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ideaA_session1.py -- entry file of the PRIVATE Kaggle notebook that runs session 1 of "Idea A".

It holds no secret, no token and no password, and it downloads no weight file.  It needs:
  * the accelerator "GPU T4 x2" (a T4 or newer; an older card is refused) and Internet on
    (pip installs four packages; NVIDIA's public repository is cloned at the pinned commit);
  * two PRIVATE datasets of the same account attached as data sources:
      - the two weight files (found under /kaggle/input by their published names);
      - the project code: REGLAS_DE_PARADA.md, src/ and vm/ (as folders, or as src.zip and
        vm.zip when Kaggle did not unpack them).

What it does, in this order:
  1. FIRST THING: prints the graphics card, the Python and PyTorch versions of the image and
     the free disk space.  No graphics card, or one older than a T4 (CUDA compute capability
     below 7.5, both numbers compared): it says so and stops cleanly.
  2. finds the code under /kaggle/input (read-only) and copies it to /kaggle/working/ideaA_code;
  3. checks the author's acceptance of stop rule 1 in the REGLAS_DE_PARADA.md of that copy
     (src/rules_gate.py: the acceptance line in its one accepted form, and that the rule text
     without that line is the text pinned in the code).  Not so: it says what the check
     expected and what it found, and stops cleanly; nothing is installed.  Up to this check
     the notebook has only shown the machine and copied the code;
  4. finds the two weight files under /kaggle/input by their published names (they are not
     opened here) and runs vm/setup.sh in its Kaggle mode ("hosted": only the missing
     packages, NVIDIA's clone);
  5. runs vm/run_session1.sh (the session; it never lets a step run past 9 hours counted from
     the start of THIS file);
  6. ALWAYS, whatever happened: writes the SMALL results folder
         /kaggle/working/ideaA_results_small/        and  ideaA_results_small.tar.gz
     with the summaries, tables, logs, hashes and package versions (no large array).  The
     large outputs (dumps, caches, scan arrays) are written elsewhere (/kaggle/temp), and
     kept, when there is room, as a few plain .tar files under
     /kaggle/working/ideaA_large_outputs/ so that nothing has to be recomputed to look at
     them.  Only the small archive needs to be downloaded.

It never raises and never calls sys.exit: Kaggle keeps the output files of a run that ends
normally, so every stop is a clean end with the reason in ideaA_results_small/STATUS.txt.
The word "complete" in Kaggle's status therefore means "the notebook ended", NOT "the stop
rules passed": read STATUS.txt and SESSION1_SUMMARY.txt.
Nothing is shut down or deleted by this file.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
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
LARGE_DIR = os.path.join(KAGGLE_WORKING, "ideaA_large_outputs")
# Where the large outputs go: the first of these that can be created and has room.
# /kaggle/temp and /tmp are not kept by Kaggle after the run; /kaggle/working is.
WORK_CANDIDATES = ("/kaggle/temp/ideaA_work", "/tmp/ideaA_work", os.path.join(KAGGLE_WORKING, "ideaA_work"))
WORK_MIN_FREE_GB = 12.0
SESSION_CAP_MIN = 540                 # REGLAS_DE_PARADA.md: no step runs past 9 hours
SETUP_LIMIT_MIN = 45
COLLECT_LIMIT_MIN = 20
KEEP_LARGE_OUTPUTS = True             # also keep the large outputs, as .tar files, in the notebook output
LARGE_OUTPUTS_MAX_GB = 14.0           # /kaggle/working holds 20 GB
MIN_CAPABILITY = (7, 5)               # REGLAS_DE_PARADA.md: a T4 or newer, capability 7.5 or higher
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
ACC_NAME = "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
REQUIRED_CODE_FILES = (
    "REGLAS_DE_PARADA.md", "vm/setup.sh", "vm/run_session1.sh", "vm/collect_small_results.py",
    "src/rules_gate.py", "src/reference_dump.py", "src/compare_reference.py", "src/scan_weight1.py",
    "src/encode.py", "src/pipeline.py", "src/model.py", "src/circuit.py", "src/st_reader.py", "src/_util.py",
    "src/tests/run_all.py",
)

_LOG_LINES = []

# A short program run in a process of its own, so that THIS process never holds the graphics card.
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
                                "capability": [int(cap[0]), int(cap[1])],
                                "memory_gb": round(mem / 2.0 ** 30, 1)})
        try:
            out["cudnn"] = torch.backends.cudnn.version()
        except Exception as exc:
            out["cudnn"] = "unavailable: %r" % (exc,)
except Exception as exc:
    out["torch_error"] = "%s: %s" % (type(exc).__name__, exc)
print("PROBE_JSON " + json.dumps(out))
'''


def say(text=""):
    """One line to the notebook log (Kaggle keeps it) and to the entry log of the small results."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = "[entry %s +%6.1f min] %s" % (stamp, (time.time() - T0) / 60.0, text)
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
    """os.walk, sorted, at most max_depth levels below root."""
    root = os.path.abspath(root)
    base = root.rstrip(os.sep).count(os.sep)
    for folder, dirnames, filenames in os.walk(root):
        if folder.count(os.sep) - base >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        yield folder, dirnames, sorted(filenames)


# ----------------------------------------------------------------------------
# 1. the machine
# ----------------------------------------------------------------------------

def machine_report():
    """Prints, first thing, the graphics card, Python, PyTorch and the free disk space.
    Returns a dict; 'gpus' is the list PyTorch sees (empty when there is none)."""
    info = {"python": sys.version.replace("\n", " "), "python_executable": sys.executable,
            "platform": platform.platform(), "logical_cpus": os.cpu_count()}
    say("===== the machine =====")
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=120)
            info["nvidia_smi"] = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
            for ln in info["nvidia_smi"]:
                say("graphics card (nvidia-smi: index, name, memory, driver): " + ln)
            if not info["nvidia_smi"]:
                say("graphics card (nvidia-smi): it lists no card (%s)" % (out.stderr.strip()[:200],))
        except Exception as exc:
            info["nvidia_smi_error"] = repr(exc)
            say("graphics card (nvidia-smi): could not be run: %r" % (exc,))
    else:
        info["nvidia_smi"] = None
        say("graphics card: the command nvidia-smi does not exist on this machine")
    say("Python %s (%s); %s; %s logical CPUs" % (sys.version.split()[0], sys.executable, info["platform"],
                                              info["logical_cpus"]))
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
        say("PyTorch %s (built for CUDA %s; cuDNN %s); a graphics card is visible to PyTorch: %s"
            % (info.get("torch"), info.get("torch_cuda_build"), info.get("cudnn"), info.get("cuda_available")))
        for g in info["gpus"]:
            say("graphics card %d seen by PyTorch: %s, CUDA compute capability %d.%d, %.1f GB"
                % (g["index"], g["name"], g["capability"][0], g["capability"][1], g["memory_gb"]))
    info["free_disk_gb"] = {}
    for path in (KAGGLE_WORKING, "/kaggle/temp", "/tmp", KAGGLE_INPUT):
        if os.path.isdir(path):
            gb = free_gb(path)
            info["free_disk_gb"][path] = gb
            say("free disk space in %s: %s GB" % (path, "%.1f" % (gb,) if gb is not None else "unknown"))
        else:
            say("free disk space in %s: the folder does not exist" % (path,))
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    info["memory_gb"] = round(int(ln.split()[1]) / 2.0 ** 20, 1)
                    say("memory: %.1f GB" % (info["memory_gb"],))
    except Exception:
        pass
    return info


def gpu_refusal(info):
    """None when graphics card 0 is a T4 or newer; otherwise the clear reason for stopping."""
    if "torch_error" in info:
        return "PyTorch cannot be used in this image (%s), so the graphics card cannot be examined" % (info["torch_error"],)
    if not info.get("cuda_available") or not info["gpus"]:
        return ("NO GRAPHICS CARD is visible to PyTorch.  Stop rule 1b needs NVIDIA's 16-bit arithmetic on a graphics "
                "card.  In kernel-metadata.json: \"enable_gpu\": true and \"machine_shape\": \"NvidiaTeslaT4\"; or "
                "push with --accelerator NvidiaTeslaT4; or in the notebook's settings choose the accelerator 'GPU T4 x2'")
    g = info["gpus"][0]
    if tuple(g["capability"]) < MIN_CAPABILITY:
        return ("THE GRAPHICS CARD IS OLDER THAN A T4: %s has CUDA compute capability %d.%d and the session needs "
                "%d.%d or higher (a T4 is 7.5).  NVIDIA's compile step does not work on older cards, so stop rule 1b "
                "could not be completed.  Choose the accelerator 'GPU T4 x2' (machine_shape NvidiaTeslaT4)"
                % (g["name"], g["capability"][0], g["capability"][1], MIN_CAPABILITY[0], MIN_CAPABILITY[1]))
    return None


# ----------------------------------------------------------------------------
# 2. the code and the weight files under /kaggle/input
# ----------------------------------------------------------------------------

def describe_input():
    lines = []
    if not os.path.isdir(KAGGLE_INPUT):
        return ["%s does not exist" % (KAGGLE_INPUT,)]
    for folder, _dirnames, filenames in walk_limited(KAGGLE_INPUT, max_depth=4):
        lines.append("%s/  (%d files)" % (folder, len(filenames)))
        for name in filenames[:40]:
            lines.append("    " + name)
        if len(lines) > 400:
            lines.append("    ...")
            break
    return lines


def locate_code():
    """('tree', folder) when folder holds REGLAS_DE_PARADA.md, src/ and vm/; ('zips', folder) when it
    holds REGLAS_DE_PARADA.md, src.zip and vm.zip; (None, None) when neither is found."""
    tree = zips = None
    if os.path.isdir(KAGGLE_INPUT):
        for folder, _dirnames, filenames in walk_limited(KAGGLE_INPUT):
            if "REGLAS_DE_PARADA.md" not in filenames:
                continue
            if (os.path.isfile(os.path.join(folder, "vm", "run_session1.sh"))
                    and os.path.isfile(os.path.join(folder, "src", "compare_reference.py"))):
                tree = tree or folder
            elif "src.zip" in filenames and "vm.zip" in filenames:
                zips = zips or folder
    if tree:
        return "tree", tree
    if zips:
        return "zips", zips
    return None, None


def copy_code(kind, folder):
    """The code, from the read-only input folder to CODE_DIR.  Returns the list of missing files."""
    os.makedirs(CODE_DIR, exist_ok=True)
    shutil.copyfile(os.path.join(folder, "REGLAS_DE_PARADA.md"), os.path.join(CODE_DIR, "REGLAS_DE_PARADA.md"))
    for name in ("src", "vm"):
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
    for path, dirnames, filenames in os.walk(CODE_DIR):          # the input folder is read-only; the copy need not be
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


def locate_weight(name):
    hits = []
    if os.path.isdir(KAGGLE_INPUT):
        for folder, _dirnames, filenames in walk_limited(KAGGLE_INPUT):
            if name in filenames:
                hits.append(os.path.join(folder, name))
    return hits


def choose_work():
    """The folder of the large outputs: the first candidate that can be created and has room."""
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


# ----------------------------------------------------------------------------
# running the two shell scripts
# ----------------------------------------------------------------------------

def _stat_fields(pid):
    """(state, parent pid, start time) of a process from /proc/PID/stat, or None when it is gone.
    After the "(name)" field come: state, ppid, pgrp, session, ... and, 20th, the start time."""
    try:
        with open("/proc/%d/stat" % (int(pid),), "r") as f:
            data = f.read()
        rest = data[data.rindex(")") + 2:].split()
        return rest[0], int(rest[1]), rest[19]
    except Exception:
        return None


def descendants(pid):
    """Every live descendant of pid (children, their children, ...), read from /proc."""
    kids = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    for name in names:
        if not name.isdigit():
            continue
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
    """Stops a child and everything it started (also processes that left its process group or
    its session): SIGTERM to the whole tree, then SIGKILL to what is left.  A process is
    signalled only while its start time is the one recorded when it was listed, so that a
    process number reused by something else is never touched."""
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
    """Runs cmd with its output copied line by line to the notebook log and to the small results.
    At the deadline (seconds since 1970) the command and everything it started are stopped.
    Returns (exit code, True if the deadline was reached)."""
    say("START %s: %s  (stopped at the latest %.0f min after the start of this file)"
        % (title, " ".join(cmd), (deadline - T0) / 60.0))
    reached = {"deadline": False}
    log_path = os.path.join(RESULTS_DIR, log_name)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env, cwd=CODE_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, encoding="utf-8", errors="replace",
                            bufsize=1)

    def watchdog():
        while proc.poll() is None:
            if time.time() > deadline:
                reached["deadline"] = True
                kill_tree(proc)
                return
            time.sleep(5.0)

    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()
    with open(log_path, "a", encoding="utf-8") as lf:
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


# ----------------------------------------------------------------------------
# 6. the small results folder, written whatever happened
# ----------------------------------------------------------------------------

def write_status(state):
    """STATUS.txt and STATUS.json of the small results folder.  Returns the lines of STATUS.txt."""
    state["seconds_total"] = time.time() - T0
    state["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if state.get("rules_accepted") is True:
        accepted_text = "yes"
    elif state.get("rules_accepted") is False:
        accepted_text = "NO"
    elif state.get("rules_gate"):
        accepted_text = "NO RESULT (rules_gate.py %s, and no result of it could be read)" % (state.get("rules_gate"),)
    else:
        accepted_text = "NOT CHECKED (stopped before the check)"
    status_lines = [
        "IDEA A, SESSION 1 ON KAGGLE -- STATUS",
        "status            : %s" % (state.get("status"),),
        "reason            : %s" % (state.get("reason") or "-",),
        "session exit code : %s   (0 = finished, nothing flagged; 3 = finished with flags; 10 = stopped by a stop "
        "rule or a failed step, which includes 'stop rule 1 not passed for the Fast model, or the cap of rule 1b "
        "fired: fault scan not run'; 11 = ended with stop rule 1 not passed for the Accurate model (incomplete or "
        "not evaluated), the fault scan of the Fast model was run; None = the session did not run)"
        % (state.get("session_exit_code"),),
        "set-up exit code  : %s" % (state.get("setup_exit_code"),),
        "minutes           : %.1f" % (state["seconds_total"] / 60.0,),
        "graphics card     : %s" % (state.get("gpu_text"),),
        "Python / PyTorch  : %s / %s" % (state.get("python_version"), state.get("torch_version")),
        "rules file SHA-256: %s" % (state.get("rules_sha256"),),
        "rules accepted    : %s   (%s)" % (accepted_text, state.get("rules_acceptance_line")),
        "rule text (block) : SHA-256 %s; identical to the text pinned in the code: %s"
        % (state.get("rules_block_text_sha256"),
           {True: "yes", False: "NO"}.get(state.get("rules_block_text_is_pinned"), "NOT CHECKED")),
        "large outputs     : written to %s; in the notebook output: %s" % (state.get("work"), state.get("large_outputs")),
        "",
        "Kaggle's own status 'complete' only says that the notebook ended.  Whether the stop rules passed is in",
        "SESSION1_SUMMARY.txt (in this folder, when the session ran).",
        "Nothing was shut down or deleted.",
    ]
    write_text(os.path.join(RESULTS_DIR, "STATUS.txt"), "\n".join(status_lines) + "\n")
    write_text(os.path.join(RESULTS_DIR, "STATUS.json"), json.dumps(state, indent=2, sort_keys=True, default=repr) + "\n")
    return status_lines


def write_archive(state):
    """The entry log, and the small results folder as ONE file (ideaA_results_small.tar.gz)."""
    try:
        write_text(os.path.join(RESULTS_DIR, "entry_log.txt"), "\n".join(_LOG_LINES) + "\n")
        tmp = RESULTS_ARCHIVE + ".tmp"
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(RESULTS_DIR, arcname=os.path.basename(RESULTS_DIR))
        os.replace(tmp, RESULTS_ARCHIVE)
        print("[entry] small results: %s (%.1f MB) and the folder %s" % (
            RESULTS_ARCHIVE, os.path.getsize(RESULTS_ARCHIVE) / 2.0 ** 20, RESULTS_DIR))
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
            try:
                out = subprocess.run([sys.executable, collector, "--root", "work=" + work, "--dest", RESULTS_DIR],
                                     capture_output=True, text=True, timeout=60.0 * COLLECT_LIMIT_MIN)
                for ln in (out.stdout + out.stderr).splitlines()[-30:]:
                    say(ln)
                state["collector_exit_code"] = out.returncode
            except Exception as exc:
                state["collector_error"] = "%s: %s" % (type(exc).__name__, exc)
                say("the small results could not be collected: %s" % (state["collector_error"],))
        else:
            say("no session output to collect (work folder: %s)" % (work,))
        summary = None
        if work:
            path = os.path.join(work, "session1", "SESSION1_SUMMARY.txt")
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    summary = f.read()
                write_text(os.path.join(RESULTS_DIR, "SESSION1_SUMMARY.txt"), summary)
        status_lines = write_status(state)
        if summary:
            say("===== SESSION1_SUMMARY.txt =====")
            for ln in summary.splitlines():
                say(ln)
        say("===== STATUS =====")
        for ln in status_lines:
            say(ln)
    except Exception:
        say("the small results folder could not be completed:\n" + traceback.format_exc())
    # the small results are safe in one file BEFORE the (long, optional) archiving of the large outputs
    write_archive(state)
    try:
        keep_large(state)
        write_status(state)
    except Exception:
        say("the large outputs could not be archived:\n" + traceback.format_exc())
    write_archive(state)


def keep_large(state):
    """The large outputs of the session as a few plain .tar files in the notebook output, so that they
    can be looked at later without recomputing.  Skipped when they already are under /kaggle/working,
    when there is no room, or when KEEP_LARGE_OUTPUTS is False.  Nothing is deleted."""
    work = state.get("work")
    session = os.path.join(work, "session1") if work else None
    if not KEEP_LARGE_OUTPUTS or not session or not os.path.isdir(session):
        state["large_outputs"] = "not archived (switched off, or the session wrote nothing)"
        return
    if os.path.abspath(work).startswith(os.path.abspath(KAGGLE_WORKING) + os.sep):
        state["large_outputs"] = "already under /kaggle/working: %s" % (session,)
        say("large outputs: they already are in the notebook output (%s)" % (session,))
        return
    folders = sorted(d for d in os.listdir(session) if os.path.isdir(os.path.join(session, d)))
    total = 0
    for d in folders:
        for path, _dirnames, filenames in os.walk(os.path.join(session, d)):
            for f in filenames:
                try:
                    total += os.path.getsize(os.path.join(path, f))
                except OSError:
                    pass
    gb = total / 2.0 ** 30
    room = free_gb(KAGGLE_WORKING) or 0.0
    if gb > LARGE_OUTPUTS_MAX_GB or gb + 1.0 > room:
        state["large_outputs"] = ("not archived: %.1f GB of large outputs, %.1f GB free in %s (limit %.1f GB)"
                                  % (gb, room, KAGGLE_WORKING, LARGE_OUTPUTS_MAX_GB))
        say("large outputs: " + state["large_outputs"])
        return
    os.makedirs(LARGE_DIR, exist_ok=True)
    written = []
    for d in folders:
        target = os.path.join(LARGE_DIR, d + ".tar")
        with tarfile.open(target + ".tmp", "w") as tar:
            tar.add(os.path.join(session, d), arcname=d)
        os.replace(target + ".tmp", target)
        written.append("%s (%.2f GB)" % (target, os.path.getsize(target) / 2.0 ** 30))
        say("large outputs: wrote %s" % (written[-1],))
    state["large_outputs"] = written


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def stop_cleanly(state, status, reason):
    state["status"] = status
    state["reason"] = reason
    say("")
    say("STOP (clean): %s" % (status,))
    say("REASON: %s" % (reason,))


def main():
    state = {"status": "ENTRY FILE DID NOT FINISH", "reason": None, "session_exit_code": None,
             "setup_exit_code": None, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)),
             "work": None}
    try:
        try:
            sys.stdout.reconfigure(errors="backslashreplace")
        except Exception:
            pass
        os.makedirs(RESULTS_DIR, exist_ok=True)
        say("Idea A, session 1: entry file of the private Kaggle notebook")

        # ---- 1. the machine, first thing -----------------------------------------------
        info = machine_report()
        state["machine"] = info
        state["python_version"] = sys.version.split()[0]
        state["torch_version"] = info.get("torch")
        if info["gpus"]:
            g = info["gpus"][0]
            state["gpu_text"] = "%s (CUDA compute capability %d.%d)" % (g["name"], g["capability"][0], g["capability"][1])
        else:
            state["gpu_text"] = "none visible to PyTorch"
        refusal = gpu_refusal(info)
        if refusal:
            stop_cleanly(state, "NOT STARTED: no usable graphics card", refusal)
            return state
        if len(info["gpus"]) > 1:
            say("%d graphics cards are present; the session uses the first one only (CUDA_VISIBLE_DEVICES=0), as "
                "NVIDIA's program is run with GPUS=1" % (len(info["gpus"]),))

        # ---- 2. the code (the weight files are looked up after the acceptance check) ----
        say("===== the code dataset under %s =====" % (KAGGLE_INPUT,))
        kind, folder = locate_code()
        if kind is None:
            for ln in describe_input():
                say("    " + ln)
            stop_cleanly(state, "NOT STARTED: the code dataset was not found",
                         "no folder under %s holds REGLAS_DE_PARADA.md together with src/ and vm/ (or src.zip and "
                         "vm.zip).  Is the code dataset attached, and was it created with --dir-mode zip?"
                         % (KAGGLE_INPUT,))
            return state
        say("code found in %s (%s)" % (folder, "folders" if kind == "tree" else "src.zip and vm.zip"))
        missing = copy_code(kind, folder)
        state["code_source"] = folder
        state["code_dir"] = CODE_DIR
        if missing:
            stop_cleanly(state, "NOT STARTED: the code dataset is incomplete",
                         "these files are missing in the copy %s: %s" % (CODE_DIR, ", ".join(missing)))
            return state
        hashes = code_hashes()
        write_text(os.path.join(RESULTS_DIR, "code_files_sha256.txt"), "\n".join(hashes) + "\n")
        say("code copied to %s (%d files; their SHA-256 are in code_files_sha256.txt)" % (CODE_DIR, len(hashes)))

        # ---- 3. the author's acceptance of stop rule 1, before anything is installed ----
        # (REGLAS_DE_PARADA.md: before this check the notebook only shows the machine and copies
        #  the code; it installs nothing and runs no step)
        say("===== the author's acceptance of stop rule 1 (REGLAS_DE_PARADA.md of the code dataset) =====")
        gate_json = os.path.join(RESULTS_DIR, "rules_gate_entry.json")
        gate_env = dict(os.environ)
        gate_env["PYTHONIOENCODING"] = "utf-8"       # the gate quotes lines of the rules, which hold accented letters
        state["rules_gate"] = "was started"
        out = subprocess.run([sys.executable, os.path.join(CODE_DIR, "src", "rules_gate.py"),
                              "--rules", os.path.join(CODE_DIR, "REGLAS_DE_PARADA.md"), "--out", gate_json],
                             capture_output=True, encoding="utf-8", errors="replace", timeout=300, env=gate_env)
        state["rules_gate"] = "ended with exit code %s" % (out.returncode,)
        for ln in (out.stdout + out.stderr).splitlines():
            say(ln)
        try:
            with open(gate_json, "r", encoding="utf-8") as f:
                gate = json.load(f)
        except Exception:
            gate = {}
        state["rules_sha256"] = gate.get("rules_sha256")
        state["rules_accepted"] = gate.get("accepted")
        state["rules_acceptance_line"] = gate.get("acceptance_line")
        state["rules_block_text_sha256"] = gate.get("block_text_sha256")
        state["rules_block_text_is_pinned"] = gate.get("block_text_is_the_pinned_text")
        if out.returncode != 0:
            stop_cleanly(state, "NOT STARTED: REGLAS_DE_PARADA.md does not record the author's acceptance of the "
                                "rule text this code implements",
                         "the last line of the 'Segundo cambio' block of REGLAS_DE_PARADA.md (in the code dataset) "
                         "must be the author's acceptance in the one form src/rules_gate.py accepts (it replaces the "
                         "line that says the acceptance is pending), and the block without that line must be the "
                         "text pinned there; rules_gate.py ended with code %s; what it expected and what it found: "
                         "%s.  Nothing was installed and no step of the session was run"
                         % (out.returncode, gate.get("reason")))
            return state

        # ---- the two weight files: found by their published names, not opened here ---------
        say("===== the weights dataset under %s =====" % (KAGGLE_INPUT,))
        weights = {}
        for key, name in (("fast", FAST_NAME), ("accurate", ACC_NAME)):
            hits = locate_weight(name)
            if not hits:
                for ln in describe_input():
                    say("    " + ln)
                stop_cleanly(state, "NOT STARTED: a weight file was not found",
                             "%s is not under %s.  Is the weights dataset attached?" % (name, KAGGLE_INPUT))
                return state
            weights[key] = hits[0]
            say("weight file (%s): %s, %d bytes%s" % (key, hits[0], os.path.getsize(hits[0]),
                                                      "" if len(hits) == 1 else "; %d copies found, the first is used" % (len(hits),)))
        state["weights"] = weights

        # ---- 4. set-up in Kaggle mode ----------------------------------------------------
        work = choose_work()
        if work is None:
            stop_cleanly(state, "NOT STARTED: no writable work folder", "none of %r can be used" % (WORK_CANDIDATES,))
            return state
        state["work"] = work
        say("large outputs go to %s; small results to %s" % (work, RESULTS_DIR))
        try:
            socket.create_connection(("github.com", 443), timeout=20).close()
        except Exception as exc:
            stop_cleanly(state, "NOT STARTED: no Internet access",
                         "github.com cannot be reached (%r).  The set-up needs Internet (pip, and the clone of NVIDIA's "
                         "public repository): \"enable_internet\": true in kernel-metadata.json" % (exc,))
            return state
        env = dict(os.environ)
        env.update({
            "IDEA_A_SETUP_MODE": "hosted",
            "IDEA_A_WORK": work,
            "IDEA_A_PYTHON": sys.executable,
            "IDEA_A_SESSION_T0": str(int(T0)),
            "SESSION_CAP_MIN": str(SESSION_CAP_MIN),
            "REQUIRE_GPU": "1",
            "FAST_WEIGHTS": weights["fast"],
            "ACCURATE_WEIGHTS": weights["accurate"],
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_ROOT_USER_ACTION": "ignore",
        })
        cap_end = T0 + 60.0 * SESSION_CAP_MIN
        code, late = run_logged("vm/setup.sh (Kaggle mode)", ["bash", os.path.join(CODE_DIR, "vm", "setup.sh")], env,
                                min(cap_end, T0 + 60.0 * SETUP_LIMIT_MIN + (time.time() - T0)), "setup_console.log")
        state["setup_exit_code"] = code
        if code != 0 or late:
            stop_cleanly(state, "NOT STARTED: the set-up failed",
                         "vm/setup.sh ended with exit code %s%s; see setup_console.log in the small results"
                         % (code, " after reaching its time limit of %d min" % (SETUP_LIMIT_MIN,) if late else ""))
            return state

        # ---- 5. the session ----------------------------------------------------------------
        code, late = run_logged("vm/run_session1.sh", ["bash", os.path.join(CODE_DIR, "vm", "run_session1.sh")], env,
                                cap_end, "session_console.log")
        state["session_exit_code"] = code
        if late:
            state["status"] = "SESSION STOPPED BY THE 9-HOUR CAP OF THE ENTRY FILE"
            state["reason"] = "the session script was still running %d min after the start" % (SESSION_CAP_MIN,)
        elif code == 0:
            state["status"] = "SESSION FINISHED, nothing flagged"
        elif code == 3:
            state["status"] = "SESSION FINISHED WITH FLAGS (read SESSION1_SUMMARY.txt)"
        elif code == 10:
            state["status"] = ("SESSION STOPPED by a stop rule or a failed step; 'stop rule 1 not passed for the "
                               "Fast model, or the cap of rule 1b fired: fault scan not run' is one of these (read "
                               "SESSION1_SUMMARY.txt)")
        elif code == 11:
            state["status"] = ("SESSION ENDED, STOP RULE 1 NOT PASSED FOR THE ACCURATE MODEL (incomplete or not "
                               "evaluated); the fault scan of the Fast model was run (read SESSION1_SUMMARY.txt)")
        else:
            state["status"] = "SESSION ENDED ABNORMALLY (exit code %s; read session_console.log)" % (code,)
        return state
    except BaseException:                       # nothing may escape: the output files must be kept
        state["status"] = "ENTRY FILE FAILED"
        state["reason"] = traceback.format_exc()
        say("the entry file failed:\n" + state["reason"])
        return state
    finally:
        finish(state)


if __name__ == "__main__":
    main()
