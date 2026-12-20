#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ideaA_pairs_d9.py -- entry file of a PRIVATE Kaggle notebook of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (every
pair of mechanisms at d = 9, Fast model).  NOT a stage of the audit.  Nothing of NVIDIA's code is cloned or run; the
weight file is read in place under /kaggle/input and never copied.

  MODE "timing": blocks X-0 and Z-0 of the fixed order (Z-0 only if it fits), to measure the throughput; its results
                 are not part of the enumeration; its passes go into the study's ledger.
  MODE "full"  : the enumeration, resumed from the state of the earlier notebooks attached as inputs (kernel_sources).

Steps: the machine (a T4 or newer, else a clean stop); the code dataset copied to /kaggle/working/ideaA_code; the
author's acceptance of stop rule 1 (src/rules_gate.py, as every audit session); vm/setup.sh (hosted, part base: stim
and pymatching); src/pq_run.py, whose output folder /kaggle/working/pairs_out is in the notebook's output at every
moment (state and ledger written after every block).  It never raises: the end is in STATUS.txt.
"""
from __future__ import annotations

import json
import os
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

MODE = "dual"                  # amendment 1: src/pq_dual.py, one worker per card (single-card path if one card)
NOTEBOOK = "ideaa-pairs-d9-run3"
SESSION_CAP_MIN = 19.0 if MODE == "timing" else 525.0        # the driver is stopped at the latest here
DRIVER_DEADLINE_MIN = 16.5 if MODE == "timing" else 505.0     # no block is started that cannot end before this

T0 = time.time()
KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"
CODE_DIR = os.path.join(KAGGLE_WORKING, "ideaA_code")
OUT_DIR = os.path.join(KAGGLE_WORKING, "pairs_out")
SMALL_DIR = os.path.join(KAGGLE_WORKING, "pairs_small")
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
PLAN_NAME = "PLAN_ESTUDIO_PAREJAS_D9.md"
AMENDMENT_NAME = "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md"
AMENDMENT3_NAME = "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md"
REQUIRED = ("REGLAS_DE_PARADA.md", PLAN_NAME, AMENDMENT_NAME, AMENDMENT3_NAME, "src/pq_dual.py", "vm/setup.sh", "src/rules_gate.py",
            "src/pq_core.py", "src/pq_run.py",
            "src/search4.py", "src/search_multi.py", "src/screen_torch.py", "src/f_reeval.py", "src/pipeline.py",
            "src/encode.py", "src/model.py", "src/circuit.py", "src/scan_weight1.py", "src/_util.py")
LOG = []


def say(text=""):
    line = "[entry %s +%6.1f min] %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), (time.time() - T0) / 60.0,
                                         text)
    LOG.append(line)
    try:
        print(line)
        sys.stdout.flush()
    except Exception:
        pass


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def walk(root, max_depth=6):
    base = root.rstrip(os.sep).count(os.sep)
    for folder, dirnames, filenames in os.walk(root):
        if folder.count(os.sep) - base >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        yield folder, dirnames, sorted(filenames)


def machine():
    info = {"logical_cpus": os.cpu_count()}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=120)
        info["nvidia_smi"] = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except Exception as exc:
        info["nvidia_smi"] = ["not available: %r" % (exc,)]
    probe = ("import json,torch;g=[];a=torch.cuda.is_available()\n"
             "if a:\n  g=[{'name':torch.cuda.get_device_name(i),'cap':list(torch.cuda.get_device_capability(i))} "
             "for i in range(torch.cuda.device_count())]\n"
             "print('PROBE '+json.dumps({'torch':torch.__version__,'cuda':a,'gpus':g}))")
    try:
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=600)
        for ln in out.stdout.splitlines():
            if ln.startswith("PROBE "):
                info.update(json.loads(ln[6:]))
    except Exception as exc:
        info["torch_error"] = repr(exc)
    for ln in info.get("nvidia_smi", []):
        say("graphics card: " + ln)
    say("logical CPUs %s; torch %s; cards %s" % (info["logical_cpus"], info.get("torch"), info.get("gpus")))
    return info


def locate_code():
    tree = zips = None
    for folder, _d, files in walk(KAGGLE_INPUT):
        if PLAN_NAME not in files or "REGLAS_DE_PARADA.md" not in files:
            continue
        if os.path.isfile(os.path.join(folder, "src", "pq_run.py")) and os.path.isdir(os.path.join(folder, "vm")):
            tree = tree or folder
        elif "src.zip" in files and "vm.zip" in files:
            zips = zips or folder
    return ("tree", tree) if tree else (("zips", zips) if zips else (None, None))


def copy_code(kind, folder):
    os.makedirs(CODE_DIR, exist_ok=True)
    for name in ("REGLAS_DE_PARADA.md", PLAN_NAME, AMENDMENT_NAME, AMENDMENT3_NAME):
        if os.path.isfile(os.path.join(folder, name)):
            shutil.copyfile(os.path.join(folder, name), os.path.join(CODE_DIR, name))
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
    return [r for r in REQUIRED if not os.path.isfile(os.path.join(CODE_DIR, *r.split("/")))]


def find_priors():
    """Folders under /kaggle/input that hold a state and a ledger of this study (earlier notebooks' outputs)."""
    out = []
    for folder, _d, files in walk(KAGGLE_INPUT, max_depth=7):
        # only the driver's own output folder (with its blocks/), never the small copy pairs_small/
        if "pq_state.json" in files and "pq_ledger.json" in files and os.path.isdir(os.path.join(folder, "blocks")):
            out.append(folder)
    return out


def run_logged(title, cmd, env, deadline, log_name):
    say("START %s (stopped at the latest %.1f min after the start)" % (title, (deadline - T0) / 60.0))
    proc = subprocess.Popen(cmd, env=env, cwd=CODE_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, encoding="utf-8", errors="replace",
                            bufsize=1)
    late = {"v": False}

    def watchdog():
        while proc.poll() is None:
            if time.time() > deadline:
                late["v"] = True
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    pass
                t_end = time.time() + 150.0
                while proc.poll() is None and time.time() < t_end:
                    time.sleep(1.0)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
                return
            time.sleep(5.0)

    threading.Thread(target=watchdog, daemon=True).start()
    os.makedirs(SMALL_DIR, exist_ok=True)
    with open(os.path.join(SMALL_DIR, log_name), "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            try:
                print(line.rstrip("\n"))
                sys.stdout.flush()
            except Exception:
                pass
    code = proc.wait()
    say("END %s: exit code %s%s" % (title, code, " (STOPPED AT ITS TIME LIMIT)" if late["v"] else ""))
    return code, late["v"]


def finish(state):
    try:
        os.makedirs(SMALL_DIR, exist_ok=True)
        for name in ("PQ_SUMMARY.txt", "pq_summary.json", "pq_state.json", "pq_ledger.json", "pq_failing_pairs_f64.json",
                     "PQ_STOPPED.json", "PQ_CROSSCHECK.json"):
            p = os.path.join(OUT_DIR, name)
            if os.path.isfile(p):
                shutil.copyfile(p, os.path.join(SMALL_DIR, name))
        state["seconds_total"] = time.time() - T0
        write_text(os.path.join(SMALL_DIR, "STATUS.json"), json.dumps(state, indent=2, sort_keys=True, default=repr))
        write_text(os.path.join(SMALL_DIR, "STATUS.txt"),
                   "PAIRS AT d = 9 (%s), notebook %s\nstatus: %s\nreason: %s\ndriver exit code: %s\nminutes: %.1f\n"
                   "The study's state and ledger are in /kaggle/working/pairs_out (attach this notebook's output to "
                   "the next one to resume).\n" % (MODE, NOTEBOOK, state.get("status"), state.get("reason"),
                                                  state.get("driver_exit_code"), state["seconds_total"] / 60.0))
        write_text(os.path.join(SMALL_DIR, "entry_log.txt"), "\n".join(LOG) + "\n")
        with tarfile.open(os.path.join(KAGGLE_WORKING, "pairs_small.tar.gz"), "w:gz") as tar:
            tar.add(SMALL_DIR, arcname="pairs_small")
    except Exception:
        print("[entry] the small results could not be written:\n" + traceback.format_exc())


def main():
    state = {"status": "ENTRY FILE DID NOT FINISH", "mode": MODE, "notebook": NOTEBOOK}
    try:
        say("separate study PLAN_ESTUDIO_PAREJAS_D9.md, mode %s, notebook %s" % (MODE, NOTEBOOK))
        info = machine()
        state["machine"] = info
        gpus = info.get("gpus") or []
        if not info.get("cuda") or not gpus or tuple(gpus[0]["cap"]) < (7, 5):
            state.update(status="NOT STARTED: no T4 (or newer) graphics card", reason=repr(gpus))
            return state
        kind, folder = locate_code()
        if kind is None:
            state.update(status="NOT STARTED: the code dataset of the study was not found")
            return state
        missing = copy_code(kind, folder)
        if missing:
            state.update(status="NOT STARTED: the code dataset is incomplete", reason=", ".join(missing))
            return state
        say("code copied from %s (%s)" % (folder, kind))
        gate_json = os.path.join(SMALL_DIR, "rules_gate_entry.json")
        os.makedirs(SMALL_DIR, exist_ok=True)
        env0 = dict(os.environ, PYTHONIOENCODING="utf-8")
        out = subprocess.run([sys.executable, os.path.join(CODE_DIR, "src", "rules_gate.py"), "--rules",
                              os.path.join(CODE_DIR, "REGLAS_DE_PARADA.md"), "--out", gate_json],
                             capture_output=True, encoding="utf-8", errors="replace", timeout=300, env=env0)
        for ln in (out.stdout + out.stderr).splitlines():
            say(ln)
        if out.returncode != 0:
            state.update(status="NOT STARTED: REGLAS_DE_PARADA.md does not record the author's acceptance")
            return state
        weights = [os.path.join(f, FAST_NAME) for f, _d, files in walk(KAGGLE_INPUT) if FAST_NAME in files]
        if not weights:
            state.update(status="NOT STARTED: the Fast weight file was not found under /kaggle/input")
            return state
        say("weight file (read in place, never copied): %s" % (weights[0],))
        try:
            socket.create_connection(("pypi.org", 443), timeout=20).close()
        except Exception as exc:
            state.update(status="NOT STARTED: no Internet access (pip)", reason=repr(exc))
            return state
        os.makedirs(OUT_DIR, exist_ok=True)
        work = os.path.join(KAGGLE_WORKING, "ideaA_work")
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "IDEA_A_SESSION_T0": str(int(T0)),
                    "SESSION_CAP_MIN": str(int(SESSION_CAP_MIN)), "REQUIRE_GPU": "1", "FAST_WEIGHTS": weights[0],
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                    "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_ROOT_USER_ACTION": "ignore"})
        cap_end = T0 + 60.0 * SESSION_CAP_MIN
        code, late = run_logged("vm/setup.sh (hosted, part base)", ["bash", os.path.join(CODE_DIR, "vm", "setup.sh")],
                                env, min(cap_end, T0 + 60.0 * 12), "setup_console.log")
        state["setup_exit_code"] = code
        if code != 0 or late:
            state.update(status="NOT STARTED: the set-up failed (setup_console.log)")
            return state
        env.pop("IDEA_A_SETUP_PART", None)
        priors = find_priors()
        say("states of earlier notebooks found: %s" % (priors or "none",))
        env.pop("CUDA_VISIBLE_DEVICES", None)                     # the launcher gives one card to each worker
        cmd = [sys.executable, "-B", os.path.join(CODE_DIR, "src", "pq_dual.py"), "--out", OUT_DIR,
               "--weights", weights[0], "--plan", os.path.join(CODE_DIR, PLAN_NAME),
               "--amendment", os.path.join(CODE_DIR, AMENDMENT_NAME), "--amendment3", os.path.join(CODE_DIR, AMENDMENT3_NAME),
               "--rules", os.path.join(CODE_DIR, "REGLAS_DE_PARADA.md"), "--notebook", NOTEBOOK,
               "--deadline-epoch", "%.0f" % (T0 + 60.0 * DRIVER_DEADLINE_MIN,)]
        for p in priors:
            cmd += ["--prior", p]
        code, late = run_logged("src/pq_dual.py", cmd, env, cap_end, "driver_console.log")
        state["driver_exit_code"] = code
        state["status"] = ("STOPPED BY THE CAP OF THE ENTRY FILE" if late else
                           {0: "the driver ended normally", 5: "DEFECT", 6: "stopped by a signal", 10: "REFUSED",
                            11: "STOP RULE 2", 15: "STOPPED: THE SCREEN DISAGREES WITH DOUBLE PRECISION",
                            16: "STOPPED: THE CROSS-CHECK OF THE TWO CARDS FAILED (no new block)"}.get(
                               code, "ended abnormally (exit %s)" % (code,)))
        return state
    except BaseException:
        state.update(status="ENTRY FILE FAILED", reason=traceback.format_exc())
        say(state["reason"])
        return state
    finally:
        finish(state)


if __name__ == "__main__":
    main()
