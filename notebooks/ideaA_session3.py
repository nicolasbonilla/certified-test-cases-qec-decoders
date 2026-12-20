#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ideaA_session3.py -- entry file of the PRIVATE Kaggle notebook that runs session 3 of "Idea A"
(PLAN_SESION_3.md: rule 4 for the 490 hits of session 2; the transfer to d = 11 and 13 and the Accurate model
at d = 13; the rate comparison of rule 5(b)).

It holds no secret, no token and no password, and it downloads no weight file.  It needs:
  * the accelerator "GPU T4 x2" (a T4 or newer; an older card is refused).  The work of session 3 runs on the
    CPU; the graphics card is needed only to run NVIDIA's own module on the transferred hits in its deployed
    16-bit arithmetic (the author's yes of 2026-11-18, reports/11_si_del_autor_2026-11-18.md);
  * Internet on: pip installs stim and pymatching (and mpmath if the image lacks it), and gmpy2==2.2.1, the
    correctly rounded library of R4.3 (vm/run_session3.sh; PLAN_SESION_3.md section 6, 2026-11-19; if it cannot
    be installed, the session uses mpmath's interval arithmetic instead, slower).  ONLY if section 2 or 3
    finds transferred hits (vm/run_session3.sh, steps 04-06): pip also installs omegaconf and hydra-core (and
    safetensors if missing), NVIDIA's public repository is cloned at the pinned commit, and NVIDIA's module
    runs on those hits plus one all-zero syndrome (rule 2);
  * two PRIVATE datasets of the same account attached as data sources:
      - the weight files (both are found under /kaggle/input by their published names);
      - the project code: REGLAS_DE_PARADA.md, PLAN_SESION_3.md, src/, vm/, session1_inputs/ and session2_inputs/
        (as folders, or as .zip files when Kaggle did not unpack them); OPTIONALLY session3_prior/, only when a
        session-3 run is repeated: the rule-3 ledgers of the last earlier run (kaggle/PASOS_KAGGLE_S3.md).

What it does, in this order:
  1. FIRST THING: prints the graphics card, the Python and PyTorch versions and the free disk space.  No graphics
     card, or one older than a T4: it says so and stops cleanly;
  2. finds the code under /kaggle/input (read-only) and copies it to /kaggle/working/ideaA_code;
  3. checks the author's acceptance of stop rule 1 in the REGLAS_DE_PARADA.md of that copy (src/rules_gate.py,
     unchanged since session 1).  Not so: it stops cleanly; nothing is installed.  Up to this check the notebook
     has only shown the machine and copied the code;
  4. finds the two weight files by their published names (not opened here) and runs vm/setup.sh in its Kaggle
     mode with IDEA_A_SETUP_PART=base (stim and pymatching only; no clone of NVIDIA's repository);
  5. runs vm/run_session3.sh (no step runs past 9 hours counted from the start of THIS file);
  6. ALWAYS, whatever happened: writes the SMALL results folder /kaggle/working/ideaA_results_small/ and
     ideaA_results_small.tar.gz (summaries, result files, logs, hashes; the checkpoints are listed, not copied)
     and keeps the whole output folder of the session as one .tar under /kaggle/working/ideaA_large_outputs/ when
     there is room.  Only the small archive needs to be downloaded.

It never raises and never calls sys.exit: every stop is a clean end with the reason in STATUS.txt.  Kaggle's
status "complete" means "the notebook ended", nothing more: read STATUS.txt and SESSION3_SUMMARY.txt.  Nothing
is shut down or deleted by this file.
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
LARGE_DIR = os.path.join(KAGGLE_WORKING, "ideaA_large_outputs")
WORK_CANDIDATES = ("/kaggle/temp/ideaA_work", "/tmp/ideaA_work", os.path.join(KAGGLE_WORKING, "ideaA_work"))
WORK_MIN_FREE_GB = 8.0
SESSION_CAP_MIN = 540                 # REGLAS_DE_PARADA.md: no step runs past 9 hours
SETUP_LIMIT_MIN = 30
COLLECT_LIMIT_MIN = 20
LARGE_OUTPUTS_MAX_GB = 14.0           # /kaggle/working holds 20 GB
MIN_CAPABILITY = (7, 5)
COLLECT_MAX_BYTES = 50000000
COLLECT_EXCLUDE = ("*_checkpoint.json", "*.stale.*")
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
ACC_NAME = "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
SESSION_DIR_NAME = "session3"
SUMMARY_NAME = "SESSION3_SUMMARY.txt"
PLAN_NAME = "PLAN_SESION_3.md"
CODE_FOLDERS = ("src", "vm", "session1_inputs", "session2_inputs")
OPTIONAL_CODE_FOLDERS = ("session3_prior",)   # round 2 of the review (R2-D3): only when a session-3 run is repeated
REQUIRED_CODE_FILES = (
    "REGLAS_DE_PARADA.md", PLAN_NAME, "vm/setup.sh", "vm/run_session3.sh", "vm/collect_small_results.py",
    "src/rules_gate.py", "src/session3.py", "src/s3_common.py", "src/s3_section4.py", "src/s3_summary.py",
    "src/transfer.py", "src/rate_sums.py", "src/certify_interval.py", "src/exact_matching.py", "src/search_multi.py",
    "src/scan_weight1.py", "src/confirm_hits.py", "src/reference_dump.py", "src/encode.py", "src/pipeline.py",
    "src/model.py", "src/circuit.py", "src/st_reader.py", "src/_util.py", "src/tests/run_all.py",
    "src/tests/test_session3.py", "src/tests/test_certify_interval.py", "src/tests/test_exact_matching.py",
    "session1_inputs/compare_fast_d9_summary.json", "session1_inputs/compare_accurate_d13_summary.json",
    "session2_inputs/fast_d9_T9_multi_hits_for_nvidia.json", "session2_inputs/fast_d9_T9_multi_flagged.csv",
    "session2_inputs/fast_d9_T9_multi_summary.json", "session2_inputs/fast_d9_T9_multi_X_paths.json",
    "session2_inputs/fast_d9_T9_multi_Z_paths.json", "session2_inputs/fast_d9_T9_multi_rule3_ledger.json",
    "session2_inputs/confirm_hits.csv", "session2_inputs/confirm_summary.json",
)
EXIT_MEANING = {
    0: "SESSION FINISHED: all steps ran; no hit of session 2 is a demonstrated case",
    20: "SESSION FINISHED: at least one demonstrated case; no condition of rule 5 holds",
    21: "SESSION FINISHED: AT LEAST ONE CONDITION OF RULE 5 HOLDS (read SESSION3_SUMMARY.txt)",
    14: "SESSION ENDED WITH INCOMPLETE STEPS: some verdicts are 'not decided' (read the flags in SESSION3_SUMMARY.txt)",
    10: "SESSION STOPPED: a refused start, a failed self-check, or section 1 did not finish (on Kaggle a new push "
        "does NOT resume)",
    11: "SESSION STOPPED BY RULE 1 OR 2: a real difference or a correction on the zero syndrome (NVIDIA's module or "
        "my copy); REGLAS_DE_PARADA.md: everything stops; read the HARD lines",
    13: "SESSION STOPPED: A CERTIFICATE MODULE OF RULE 4 CONTRADICTED ITSELF (a defect; read DEFECT_*.json)",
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
        return ("NO GRAPHICS CARD is visible to PyTorch.  Transferred hits must be confirmed with NVIDIA's 16-bit "
                "arithmetic on a graphics card.  kernel-metadata.json: \"enable_gpu\": true and \"machine_shape\": "
                "\"NvidiaTeslaT4\"; or push with --accelerator NvidiaTeslaT4")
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
            if (os.path.isfile(os.path.join(folder, "vm", "run_session3.sh"))
                    and os.path.isfile(os.path.join(folder, "src", "session3.py"))
                    and os.path.isdir(os.path.join(folder, "session1_inputs"))
                    and os.path.isdir(os.path.join(folder, "session2_inputs"))):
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


def priors_from_code():
    """The priors of rule 3 written in src/s3_common.py (read as text, for STATUS.txt; not imported here)."""
    out = {}
    try:
        with open(os.path.join(CODE_DIR, "src", "s3_common.py"), "r", encoding="utf-8") as f:
            text = f.read()
        for name in ("FAST_PRIOR_EVALUATIONS", "ACCURATE_PRIOR_EVALUATIONS"):
            m = re.search(r"^%s = (\d+)" % (name,), text, re.M)
            out[name] = int(m.group(1)) if m else None
    except Exception as exc:
        out["error"] = repr(exc)
    # round 2 (R2-D3): the ledgers of an earlier session-3 run, when session3_prior/ travels with the code (the
    # session itself checks them and adds them to the prior; here they are only listed, for STATUS.txt)
    out["session3_prior"] = []
    sp = os.path.join(CODE_DIR, "session3_prior")
    if os.path.isdir(sp):
        for name in sorted(os.listdir(sp)):
            full = os.path.join(sp, name)
            if not (os.path.isfile(full) and name.endswith(".json")):
                continue
            try:
                with open(full, "r", encoding="utf-8") as f:
                    d = json.load(f)
                out["session3_prior"].append("%s: prior %s + started %s (SHA-256 %s)"
                                             % (name, d.get("prior_evaluations"), d.get("evaluations_started"),
                                                sha256_file(full)))
            except Exception as exc:
                out["session3_prior"].append("%s: unreadable (%r)" % (name, exc))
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
    lines = [
        "IDEA A, SESSION 3 ON KAGGLE -- STATUS",
        "status            : %s" % (state.get("status"),),
        "reason            : %s" % (state.get("reason") or "-",),
        "session exit code : %s   (%s; None = the session did not run)"
        % (state.get("session_exit_code"), "; ".join("%d = %s" % kv for kv in sorted(EXIT_MEANING.items()))),
        "set-up exit code  : %s" % (state.get("setup_exit_code"),),
        "minutes           : %.1f" % (state["seconds_total"] / 60.0,),
        "graphics card     : %s" % (state.get("gpu_text"),),
        "Python / PyTorch  : %s / %s" % (state.get("python_version"), state.get("torch_version")),
        "rules file SHA-256: %s" % (state.get("rules_sha256"),),
        "rules accepted    : %s   (%s)" % (accepted_text, state.get("rules_acceptance_line")),
        "rule text (block) : SHA-256 %s; identical to the text pinned in the code: %s"
        % (state.get("rules_block_text_sha256"),
           {True: "yes", False: "NO"}.get(state.get("rules_block_text_is_pinned"), "NOT CHECKED")),
        "plan file SHA-256 : %s   (%s of the code dataset)" % (state.get("plan_sha256"), PLAN_NAME),
        "prior evaluations : Fast %s, Accurate %s   (rule 3, sessions 1 and 2; src/s3_common.py, checked there "
        "against session 2's ledger)" % (pri.get("FAST_PRIOR_EVALUATIONS"), pri.get("ACCURATE_PRIOR_EVALUATIONS")),
        "earlier session 3 : %s" % ("; ".join(pri.get("session3_prior") or []) or
                                    "none (no session3_prior/ in the code dataset: nothing is added to the prior)",),
        "large outputs     : written to %s; in the notebook output: %s" % (state.get("work"), state.get("large_outputs")),
        "",
        "Kaggle's own status 'complete' only says that the notebook ended.  What the session found is in",
        "%s (in this folder, when the session ran)." % (SUMMARY_NAME,),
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


def keep_large(state):
    work = state.get("work")
    session = os.path.join(work, SESSION_DIR_NAME) if work else None
    if not session or not os.path.isdir(session):
        state["large_outputs"] = "not archived (the session wrote nothing)"
        return
    total = 0
    for path, _d, filenames in os.walk(session):
        for f in filenames:
            try:
                total += os.path.getsize(os.path.join(path, f))
            except OSError:
                pass
    gb = total / 2.0 ** 30
    room = free_gb(KAGGLE_WORKING) or 0.0
    if gb > LARGE_OUTPUTS_MAX_GB or gb + 1.0 > room:
        state["large_outputs"] = "not archived: %.1f GB of outputs, %.1f GB free in %s" % (gb, room, KAGGLE_WORKING)
        say("large outputs: " + state["large_outputs"])
        return
    os.makedirs(LARGE_DIR, exist_ok=True)
    target = os.path.join(LARGE_DIR, SESSION_DIR_NAME + ".tar")
    with tarfile.open(target + ".tmp", "w") as tar:
        tar.add(session, arcname=SESSION_DIR_NAME)
    os.replace(target + ".tmp", target)
    state["large_outputs"] = ["%s (%.2f GB)" % (target, os.path.getsize(target) / 2.0 ** 30)]
    say("large outputs: wrote %s" % (state["large_outputs"][0],))


def finish(state):
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        work = state.get("work")
        collector = os.path.join(CODE_DIR, "vm", "collect_small_results.py")
        if work and os.path.isdir(work) and os.path.isfile(collector):
            cmd = [sys.executable, collector, "--root", "work=" + work, "--dest", RESULTS_DIR,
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
        summary = None
        if work:
            path = os.path.join(work, SESSION_DIR_NAME, SUMMARY_NAME)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    summary = f.read()
                write_text(os.path.join(RESULTS_DIR, SUMMARY_NAME), summary)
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
    try:
        keep_large(state)
        write_status(state)
    except Exception:
        say("the large outputs could not be archived:\n" + traceback.format_exc())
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
        say("Idea A, session 3: entry file of the private Kaggle notebook")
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
            stop_cleanly(state, "NOT STARTED: the code dataset of session 3 was not found",
                         "no folder under %s holds REGLAS_DE_PARADA.md and %s with src/, vm/, session1_inputs/ and "
                         "session2_inputs/ (or their .zip files).  Is the NEW version of the code dataset attached, and "
                         "was it sent with --dir-mode zip?" % (KAGGLE_INPUT, PLAN_NAME))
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
        say("code copied to %s (%d files); %s SHA-256 %s" % (CODE_DIR, len(hashes), PLAN_NAME, state["plan_sha256"]))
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
                      "rules_acceptance_line": gate.get("acceptance_line"),
                      "rules_block_text_sha256": gate.get("block_text_sha256"),
                      "rules_block_text_is_pinned": gate.get("block_text_is_the_pinned_text")})
        if out.returncode != 0:
            stop_cleanly(state, "NOT STARTED: REGLAS_DE_PARADA.md does not record the author's acceptance of the rule "
                                "text this code implements",
                         "rules_gate.py ended with code %s (%s).  Nothing was installed and no step was run"
                         % (out.returncode, gate.get("reason")))
            return state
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
            say("weight file (%s): %s, %d bytes" % (key, hits[0], os.path.getsize(hits[0])))
        state["weights"] = weights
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
                    "SESSION_CAP_MIN": str(SESSION_CAP_MIN), "REQUIRE_GPU": "1", "FAST_WEIGHTS": weights["fast"],
                    "ACCURATE_WEIGHTS": weights["accurate"], "CUDA_VISIBLE_DEVICES": "0",
                    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                    "PIP_ROOT_USER_ACTION": "ignore"})
        cap_end = T0 + 60.0 * SESSION_CAP_MIN
        code, late = run_logged("vm/setup.sh (Kaggle mode, part base)", ["bash", os.path.join(CODE_DIR, "vm", "setup.sh")],
                                env, min(cap_end, time.time() + 60.0 * SETUP_LIMIT_MIN), "setup_console.log")
        state["setup_exit_code"] = code
        if code != 0 or late:
            stop_cleanly(state, "NOT STARTED: the set-up failed",
                         "vm/setup.sh ended with exit code %s%s; see setup_console.log" % (code, " (time limit)" if late else ""))
            return state
        env.pop("IDEA_A_SETUP_PART", None)
        code, late = run_logged("vm/run_session3.sh", ["bash", os.path.join(CODE_DIR, "vm", "run_session3.sh")], env,
                                cap_end, "session_console.log")
        state["session_exit_code"] = code
        if late:
            state["status"] = "SESSION STOPPED BY THE 9-HOUR CAP OF THE ENTRY FILE"
            state["reason"] = "the session script was still running %d min after the start" % (SESSION_CAP_MIN,)
        else:
            state["status"] = EXIT_MEANING.get(code, "SESSION ENDED ABNORMALLY (exit code %s; read session_console.log)" % (code,))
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
