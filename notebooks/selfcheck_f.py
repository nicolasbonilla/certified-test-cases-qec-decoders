#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selfcheck_f.py -- runs ONLY the self-checks of MEASUREMENT F (src/tests/test_measure_f.py) and those of the modules
it stands on (src/tests/run_all.py with their names) on a Kaggle machine WITHOUT a graphics card, with the packages
the session installs, to see them pass BEFORE the measurement is sent to the queue of the graphics cards
(PLAN_MEDIDA_F.md section 5: "Before the session is sent to the graphics card, its self-checks run on their own in a
notebook without one, with a random network of the Fast architecture and small numbers of shots, and must pass
there").

It runs NOTHING of the plan: no port check with the released weights, no shot of the measurement, nothing counted in
the ledger of the measurement; NVIDIA's code is not downloaded.  The self-checks use seeded RANDOM networks (one with
the channels of the Fast model, one small); the released Fast weight file is only read (its structure), never run.

What it does:
  1. finds the code under /kaggle/input and copies what the session copies (the files at its top, src/, vm/) to a
     work folder outside /kaggle/working;
  2. compares the SHA-256 of PLAN_MEDIDA_F.md with the pin of the code, and checks the shell syntax of
     vm/run_measure_f.sh (bash -n);
  3. runs vm/setup.sh in its Kaggle mode (part base), as the session's entry file does;
  4. runs  python src/tests/run_all.py <the tests of the weight reader, my copy of the network, the encoding, the
     circuit, the pipeline, the integration and the 32-bit screen>  and  python src/tests/test_measure_f.py ;
  5. writes /kaggle/working/selfcheck_base.log and selfcheck_f.log (the whole output of each) and
     /kaggle/working/SELFCHECK_RESULT.txt: the result, the minutes each took, the SHA-256 of the key files, the hash
     of src/ and vm/ as the session computes it (so that the code that was checked can be told from another), and the
     THROUGHPUT measured on this machine's processor (shots per second with the screen on the processor: for
     information only; the session's screen runs on the graphics card).
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile

INPUT = "/kaggle/input"
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
PLAN_NAME = "PLAN_MEDIDA_F.md"
FOLDERS = ("src", "vm")
KEY_FILES = (PLAN_NAME, "REGLAS_DE_PARADA.md", "vm/run_measure_f.sh", "vm/setup.sh", "src/f_core.py", "src/f_stats.py",
             "src/f_ledger.py", "src/f_reeval.py", "src/f_measure.py", "src/f_summary.py",
             "src/tests/test_measure_f.py", "src/screen_torch.py", "src/scan_weight1.py", "src/pipeline.py",
             "src/encode.py", "src/model.py", "src/circuit.py", "src/st_reader.py", "src/_util.py", "src/s5b_core.py",
             "src/tests/run_all.py")
BASE_TESTS = ("test_st_reader", "test_model", "test_encode", "test_circuit", "test_pipeline", "test_integration",
              "test_screen_torch")
BASE_LIMIT_IN_THE_SESSION_MIN = 6.0         # vm/run_measure_f.sh LIMIT_01_BASE
F_LIMIT_IN_THE_SESSION_MIN = 10.0           # vm/run_measure_f.sh LIMIT_01_F
OUT = "/kaggle/working"
T0 = time.time()


def say(text=""):
    print("[selfcheck +%7.1fs] %s" % (time.time() - T0, text), flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_code():
    """('tree' or 'zips', folder) of the code dataset under /kaggle/input, or (None, None)."""
    tree = zips = None
    for folder, dirs, files in os.walk(INPUT):
        if folder[len(INPUT):].count(os.sep) > 6:
            dirs[:] = []
            continue
        if "REGLAS_DE_PARADA.md" not in files or PLAN_NAME not in files:
            continue
        if (os.path.isfile(os.path.join(folder, "vm", "run_measure_f.sh"))
                and os.path.isfile(os.path.join(folder, "src", "tests", "test_measure_f.py"))):
            tree = tree or folder
        elif all((name + ".zip") in files for name in FOLDERS):
            zips = zips or folder
    if tree:
        return "tree", tree
    if zips:
        return "zips", zips
    return None, None


def copy_folder(kind, src_folder, name, code):
    target = os.path.join(code, name)
    if kind == "tree":
        shutil.copytree(os.path.join(src_folder, name), target, dirs_exist_ok=True, copy_function=shutil.copyfile,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        with zipfile.ZipFile(os.path.join(src_folder, name + ".zip")) as z:
            members = [n for n in z.namelist() if not n.endswith("/")]
            nested = bool(members) and all(n.startswith(name + "/") for n in members)
            os.makedirs(target, exist_ok=True)
            z.extractall(code if nested else target)


def find_weight():
    for folder, _dirs, files in os.walk(INPUT):
        if FAST_NAME in files:
            return os.path.join(folder, FAST_NAME)
    return None


def run(title, cmd, env, cwd, log_path, limit_min):
    say("===== %s =====" % (title,))
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        try:
            p = subprocess.run(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               timeout=60 * limit_min)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "time limit of %d min" % (limit_min,)
    minutes = (time.time() - t0) / 60.0
    say("%s: exit code %s in %.1f min (log: %s)" % (title, rc, minutes, log_path))
    return rc, minutes


def read_lines(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError as exc:
        return ["(could not read %s: %r)" % (path, exc)]


def show(log_path):
    lines = read_lines(log_path)
    say("----- the INFO, FAIL and NOTE lines of the tests -----")
    for ln in lines:
        if ln.startswith(("INFO", "FAIL", "NOTE", "skip", "SKIP", "Traceback", "AssertionError")) or "Error" in ln[:60]:
            say("    | " + ln[:700])
    say("----- the end of the tests' output -----")
    for ln in lines[-40:]:
        if ln.startswith(("pass", "FAIL", "tests passed", "failed:", "RESULT", "NOTE", "---")):
            say("    | " + ln[:700])


def main():
    result = {"result": "NOT RUN", "reason": ""}
    lines = []
    try:
        kind, code_src = find_code()
        if kind is None:
            result["reason"] = ("the code of measurement F was not found under %s (the code dataset must hold %s, "
                                "vm/run_measure_f.sh and src/tests/test_measure_f.py, as folders or as src.zip and "
                                "vm.zip)" % (INPUT, PLAN_NAME))
            return result, lines
        work_root = None
        for cand in ("/kaggle/temp", "/tmp"):
            try:
                os.makedirs(cand, exist_ok=True)
                probe = os.path.join(cand, "ideaA_selfcheck_probe")
                with open(probe, "w") as f:
                    f.write("x")
                os.remove(probe)
                work_root = cand
                break
            except OSError:
                continue
        if work_root is None:
            result["reason"] = "no writable work folder"
            return result, lines
        code = os.path.join(work_root, "ideaA_code")
        work = os.path.join(work_root, "ideaA_selfcheck_work")
        os.makedirs(code, exist_ok=True)
        os.makedirs(work, exist_ok=True)
        for name in sorted(os.listdir(code_src)):
            full = os.path.join(code_src, name)
            if os.path.isfile(full) and not name.endswith(".zip"):
                shutil.copyfile(full, os.path.join(code, name))
        for name in FOLDERS:
            copy_folder(kind, code_src, name, code)
        for path, dirnames, filenames in os.walk(code):
            for d in dirnames:
                os.chmod(os.path.join(path, d), 0o755)
            for f in filenames:
                os.chmod(os.path.join(path, f), 0o644)
        say("code: %s (%s) -> %s" % (code_src, "folders" if kind == "tree" else "zip files", code))
        for rel in KEY_FILES:
            p = os.path.join(code, *rel.split("/"))
            lines.append("%s  %s" % (sha256_file(p) if os.path.isfile(p) else "MISSING", rel))
            say("  " + lines[-1])
        try:
            v = subprocess.run(["bash", "-c", "cd \"$1\" && find src vm -type f \\( -name '*.py' -o -name '*.sh' \\) -print0 | "
                                              "LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1", "_", code],
                               capture_output=True, text=True, timeout=300)
            code_hash = v.stdout.strip() or "(not computed: %s)" % (v.stderr.strip()[-200:],)
        except Exception as exc:
            code_hash = "(not computed: %r)" % (exc,)
        lines.append("hash of src/ and vm/ as vm/run_measure_f.sh computes it: %s" % (code_hash,))
        say(lines[-1])
        # the plan's pin, and the shell syntax of the run script
        plan_path = os.path.join(code, PLAN_NAME)
        plan_sha = sha256_file(plan_path) if os.path.isfile(plan_path) else "MISSING"
        try:
            v = subprocess.run([sys.executable, os.path.join(code, "src", "f_measure.py"), "plan-pin"],
                               capture_output=True, text=True, timeout=120)
            pin = (v.stdout.strip().splitlines() or ["(nothing printed: %s)" % (v.stderr.strip()[-200:],)])[-1]
        except Exception as exc:
            pin = "(not read: %r)" % (exc,)
        pin_ok = plan_sha == pin
        lines.append("%s: SHA-256 %s; pinned in src/f_core.py: %s; equal: %s"
                     % (PLAN_NAME, plan_sha, pin, "yes" if pin_ok else "NO (the session would refuse to start)"))
        say(lines[-1])
        try:
            v = subprocess.run(["bash", "-n", os.path.join(code, "vm", "run_measure_f.sh")], capture_output=True,
                               text=True, timeout=120)
            sh_ok = v.returncode == 0
            sh_text = "OK" if sh_ok else "ERROR: %s" % (v.stderr.strip()[-300:],)
        except Exception as exc:
            sh_ok, sh_text = False, "could not be checked: %r" % (exc,)
        lines.append("vm/run_measure_f.sh, shell syntax (bash -n): %s" % (sh_text,))
        say(lines[-1])
        weight = find_weight()
        say("Fast weight file: %s (only read: its structure; it makes no forward pass here)" % (weight,))
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                    "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_ROOT_USER_ACTION": "ignore",
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        rc, _m = run("vm/setup.sh (Kaggle mode, part base)", ["bash", os.path.join(code, "vm", "setup.sh")], env, code,
                     os.path.join(OUT, "selfcheck_setup.log"), 15)
        if rc != 0:
            for ln in read_lines(os.path.join(OUT, "selfcheck_setup.log"))[-40:]:
                say("    | " + ln)
            result["reason"] = "vm/setup.sh ended with %s" % (rc,)
            return result, lines
        env.pop("IDEA_A_SETUP_PART", None)
        probe = ("import os, sys\n"
                 "out = ['python ' + sys.version.split()[0], 'logical CPUs %s' % (os.cpu_count(),)]\n"
                 "for name in ('torch', 'numpy', 'stim', 'pymatching', 'scipy', 'mpmath'):\n"
                 "    try:\n"
                 "        m = __import__(name)\n"
                 "        out.append('%s %s' % (name, getattr(m, '__version__', None)))\n"
                 "    except Exception as exc:\n"
                 "        out.append('%s NOT IMPORTABLE (%s)' % (name, type(exc).__name__))\n"
                 "try:\n"
                 "    import torch\n"
                 "    out.append('cuda available: %s' % (torch.cuda.is_available(),))\n"
                 "except Exception:\n"
                 "    pass\n"
                 "print('; '.join(out))\n")
        try:
            v = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300, env=env)
            versions = (v.stdout.strip().splitlines() or ["(nothing printed: %s)" % (v.stderr.strip()[-300:],)])[-1]
        except Exception as exc:
            versions = "(the probe failed: %r)" % (exc,)
        say("versions: " + versions)
        lines.append("versions: " + versions)
        tenv = dict(env)
        if weight:
            tenv["IDEA_A_FAST_WEIGHTS"] = weight
        log_b = os.path.join(OUT, "selfcheck_base.log")
        rc_b, min_b = run("src/tests/run_all.py " + " ".join(BASE_TESTS),
                          [sys.executable, os.path.join(code, "src", "tests", "run_all.py")] + list(BASE_TESTS),
                          tenv, code, log_b, 30)
        show(log_b)
        log_f = os.path.join(OUT, "selfcheck_f.log")
        rc_f, min_f = run("src/tests/test_measure_f.py", [sys.executable, os.path.join(code, "src", "tests", "test_measure_f.py")],
                          tenv, code, log_f, 60)
        show(log_f)
        lines.append("src/tests/run_all.py (%s): exit code %s in %.1f min (the session gives it %.0f min)"
                     % (", ".join(BASE_TESTS), rc_b, min_b, BASE_LIMIT_IN_THE_SESSION_MIN))
        lines.append("src/tests/test_measure_f.py: exit code %s in %.1f min (the session gives it %.0f min; the tests "
                     "put the screen on the processor there too)" % (rc_f, min_f, F_LIMIT_IN_THE_SESSION_MIN))
        for name, minutes, limit in (("the modules it stands on", min_b, BASE_LIMIT_IN_THE_SESSION_MIN),
                                     ("measurement F", min_f, F_LIMIT_IN_THE_SESSION_MIN)):
            if minutes > 0.6 * limit:
                lines.append("WARNING: the self-checks of %s took more than 60 %% of the %.0f minutes that the session "
                             "gives them: say so before launching the session" % (name, limit))
                say(lines[-1])
        info = [ln for ln in read_lines(log_f) if ln.startswith("INFO")]
        thr = [ln for ln in info if "throughput" in ln]
        lines.append("")
        lines.append("THROUGHPUT ON THIS MACHINE'S PROCESSOR (for information; the session's screen runs on the graphics card):")
        lines.extend(["  " + ln for ln in thr] or ["  (the tests printed no throughput line: see selfcheck_f.log)"])
        lines.append("")
        lines.append("The INFO lines of src/tests/test_measure_f.py:")
        lines.extend(["  " + ln[:600] for ln in info] or ["  (none)"])
        ok = rc_b == 0 and rc_f == 0 and pin_ok and sh_ok
        result["result"] = "PASSED" if ok else "FAILED"
        result["reason"] = ("exit codes: run_all.py %s, test_measure_f.py %s; the plan is the pinned one: %s; shell "
                            "syntax of the run script: %s" % (rc_b, rc_f, "yes" if pin_ok else "NO", sh_text))
        return result, lines
    except BaseException as exc:                 # the result file is written whatever happens
        import traceback
        traceback.print_exc()
        result["result"] = "THE CHECK ITSELF FAILED"
        result["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return result, lines


if __name__ == "__main__":
    res, info = main()
    text = ["SELF-CHECKS OF MEASUREMENT F ON A MACHINE WITHOUT A GRAPHICS CARD",
            "result : %s" % (res["result"],), "reason : %s" % (res["reason"],),
            "minutes: %.1f" % ((time.time() - T0) / 60.0,),
            "Nothing of the plan was run: no port check with the released weights, no shot of the measurement, nothing "
            "counted in the ledger of the measurement; NVIDIA's code was not downloaded; the networks of the tests are "
            "seeded random ones.", ""] + info
    try:
        with open(os.path.join(OUT, "SELFCHECK_RESULT.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(text) + "\n")
    except OSError as exc:
        say("the result file could not be written: %r" % (exc,))
    say("RESULT: %s (%s)" % (res["result"], res["reason"]))
