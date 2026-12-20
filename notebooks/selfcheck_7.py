#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selfcheck_7.py -- runs ONLY the self-checks of session 7 (src/tests/test_session7.py --all) and those of session 6
(src/tests/test_session6.py, unchanged: they exercise the modules of rule 4 that session 7 calls as they are) on a
Kaggle machine WITHOUT a graphics card, with the packages the session installs, to see them pass BEFORE either part
of session 7 is sent (PLAN_SESION_7.md section 6: "Before either part is sent, its self-checks run on their own in a
notebook without a graphics card, with a random network, and must pass there").

It runs NOTHING of the plan: no candidate, no certificate on a hit of the real network, and NVIDIA's code is not
downloaded.  The self-checks use a seeded RANDOM network of the Fast model's architecture on the real circuits (at
d = 21 and d = 9); the real Fast weight file is NOT given to the tests of session 7 and no forward pass of it is made
(the tests of session 6 only read its structure, as in session 6).  Nothing that the rule-3 ledger counts is run, so
nothing is counted.

What it does:
  1. finds the code under /kaggle/input and copies what part A copies (the files at its top, src/, vm/,
     session7_inputs/, session6_inputs/) to a work folder outside /kaggle/working;
  2. runs vm/setup.sh in its Kaggle mode (part base), as the entry files do, then installs gmpy2==2.2.1 as step 00
     of vm/run_session7a.sh does;
  3. runs  python src/tests/test_session7.py --all  (pure + the real circuits at d = 21 and d = 9 + the timing of
     W_min at d = 21) and  python src/tests/test_session6.py ;
  4. writes /kaggle/working/selfcheck_7.log and selfcheck_6.log (the whole output of each) and
     /kaggle/working/SELFCHECK_RESULT.txt: the result, the minutes each took, the SHA-256 of the key files and the
     hash of src/ and vm/ as the run scripts compute it (so that the code that was checked can be told from another).
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time

INPUT = "/kaggle/input"
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FOLDERS = ("src", "vm", "session7_inputs", "session6_inputs")
KEY_FILES = ("PLAN_SESION_7.md", "REGLAS_DE_PARADA.md", "SESSION7_EARLIER_RUNS.txt", "vm/run_session7a.sh",
             "vm/run_session7b.sh", "src/s7_core.py", "src/s7_ledger.py", "src/s7_eval.py", "src/s7_rule4.py",
             "src/s7_summary.py", "src/session7.py", "src/tests/test_session7.py", "src/tests/test_session6.py",
             "src/s6_rule4.py", "src/s6_core.py", "src/s5b_rule4.py", "src/search4.py", "src/search_multi.py",
             "src/certify_interval.py", "src/exact_matching.py", "src/s5a_radius.py", "src/confirm_hits.py",
             "src/reference_dump.py", "src/pipeline.py", "src/model.py", "src/circuit.py",
             "session7_inputs/s7_candidates.json", "session7_inputs/s5b_fast_d21_X_paths.json",
             "session7_inputs/s5b_fast_d21_Z_paths.json", "session7_inputs/s5b_fast_d21_summary.json",
             "session7_inputs/s6_rule3_ledger_fast.json", "session7_inputs/compare_fast_d9_summary.json")
PIN_GMPY2 = "2.2.1"
S7_LIMIT_IN_THE_SESSION_MIN = 20.0          # vm/run_session7a.sh: step 01 has 30 minutes, of which at most 10 for session 6's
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
    for folder, dirs, files in os.walk(INPUT):
        if folder[len(INPUT):].count(os.sep) > 6:
            dirs[:] = []
            continue
        if ("REGLAS_DE_PARADA.md" in files and os.path.isfile(os.path.join(folder, "vm", "run_session7a.sh"))
                and os.path.isfile(os.path.join(folder, "src", "tests", "test_session7.py"))):
            return folder
    return None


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


def tail(path, n):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as exc:
        return ["(could not read %s: %r)" % (path, exc)]
    return lines[-n:]


def show(log_path):
    say("----- the INFO, FAIL and NOTE lines of the tests -----")
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f.read().splitlines():
                if ln.startswith(("INFO", "FAIL", "NOTE", "skip", "SKIP", "Traceback", "AssertionError")) or "Error" in ln[:60]:
                    say("    | " + ln[:700])
    except OSError:
        pass
    say("----- the end of the tests' output -----")
    for ln in tail(log_path, 40):
        if ln.startswith(("pass", "FAIL", "tests passed", "failed:", "RESULT", "NOTE", "---")):
            say("    | " + ln[:700])


def info_lines(log_path):
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            return [ln[:900] for ln in f.read().splitlines() if ln.startswith("INFO")]
    except OSError:
        return []


def main():
    result = {"result": "NOT RUN", "reason": ""}
    lines = []
    try:
        code_src = find_code()
        if code_src is None:
            result["reason"] = ("the code of session 7 was not found under %s (the code dataset must hold vm/run_session7a.sh "
                                "and src/tests/test_session7.py)" % (INPUT,))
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
            if os.path.isfile(full):
                shutil.copyfile(full, os.path.join(code, name))
        for name in FOLDERS:
            if not os.path.isdir(os.path.join(code_src, name)):
                result["reason"] = "the code dataset has no folder %s/" % (name,)
                return result, lines
            shutil.copytree(os.path.join(code_src, name), os.path.join(code, name), dirs_exist_ok=True,
                            copy_function=shutil.copyfile, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for path, dirnames, filenames in os.walk(code):
            for d in dirnames:
                os.chmod(os.path.join(path, d), 0o755)
            for f in filenames:
                os.chmod(os.path.join(path, f), 0o644)
        say("code: %s -> %s" % (code_src, code))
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
        lines.append("hash of src/ and vm/ as vm/run_session7a.sh and vm/run_session7b.sh compute it: %s" % (code_hash,))
        say(lines[-1])
        weight = find_weight()
        say("Fast weight file: %s (given to the tests of session 6 only, which read its structure and make no pass)" % (weight,))
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                    "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_ROOT_USER_ACTION": "ignore"})
        rc, _m = run("vm/setup.sh (Kaggle mode, part base)", ["bash", os.path.join(code, "vm", "setup.sh")], env, code,
                     os.path.join(OUT, "selfcheck_setup.log"), 15)
        if rc != 0:
            for ln in tail(os.path.join(OUT, "selfcheck_setup.log"), 40):
                say("    | " + ln)
            result["reason"] = "vm/setup.sh ended with %s" % (rc,)
            return result, lines
        env.pop("IDEA_A_SETUP_PART", None)
        constraints = os.path.join(work, "logs", "constraints_hosted.txt")
        cmd = [sys.executable, "-m", "pip", "install"]
        if os.path.isfile(constraints):
            cmd += ["--constraint", constraints]
        cmd += ["gmpy2==" + PIN_GMPY2]
        rc, _m = run("gmpy2==%s (step 00 of part A)" % (PIN_GMPY2,), cmd, env, code,
                     os.path.join(OUT, "selfcheck_gmpy2.log"), 10)
        say("gmpy2 install: %s (part A goes on with a fallback when this fails; so does this check)" % (rc,))
        probe = ("import sys\n"
                 "out = ['python ' + sys.version.split()[0]]\n"
                 "for name in ('torch', 'numpy', 'stim', 'pymatching', 'gmpy2', 'mpmath'):\n"
                 "    try:\n"
                 "        m = __import__(name)\n"
                 "        v = getattr(m, '__version__', None)\n"
                 "        if v is None and name == 'gmpy2':\n"
                 "            v = m.version()\n"
                 "        out.append('%s %s' % (name, v))\n"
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
        env7 = dict(env)
        env7["IDEA_A_S7_INPUTS"] = os.path.join(code, "session7_inputs")
        env7.pop("IDEA_A_FAST_WEIGHTS", None)           # the released weights are never given to the tests of session 7
        log7 = os.path.join(OUT, "selfcheck_7.log")
        rc7, min7 = run("src/tests/test_session7.py --all", [sys.executable, os.path.join(code, "src", "tests", "test_session7.py"),
                                                           "--all"], env7, code, log7, 90)
        show(log7)
        env6 = dict(env)
        env6["IDEA_A_S6_INPUTS"] = os.path.join(code, "session6_inputs")
        if weight:
            env6["IDEA_A_FAST_WEIGHTS"] = weight
        log6 = os.path.join(OUT, "selfcheck_6.log")
        rc6, min6 = run("src/tests/test_session6.py", [sys.executable, os.path.join(code, "src", "tests", "test_session6.py")],
                        env6, code, log6, 40)
        show(log6)
        lines.append("src/tests/test_session7.py --all: exit code %s in %.1f min (step 01 of part A runs it with --real, "
                     "without the timing of W_min, and gives it about %.0f min)" % (rc7, min7, S7_LIMIT_IN_THE_SESSION_MIN))
        lines.append("src/tests/test_session6.py      : exit code %s in %.1f min (step 01 of part A gives it 10 min)" % (rc6, min6))
        lines += ["what the tests of session 7 measured:"] + ["  " + ln for ln in info_lines(log7)]
        if min7 > 0.75 * S7_LIMIT_IN_THE_SESSION_MIN:
            lines.append("WARNING: the self-checks of session 7 took more than three quarters of the %.0f minutes that step "
                         "01 of part A leaves them (this run also timed W_min at d = 21, which step 01 does not): say so "
                         "before launching part A" % (S7_LIMIT_IN_THE_SESSION_MIN,))
            say(lines[-1])
        if min6 > 7.5:
            lines.append("WARNING: the self-checks of session 6 took more than three quarters of the 10 minutes that step 01 "
                         "of part A gives them: say so before launching part A")
            say(lines[-1])
        ok = rc7 == 0 and rc6 == 0
        result["result"] = "PASSED" if ok else "FAILED"
        result["reason"] = "exit codes: test_session7.py --all %s, test_session6.py %s" % (rc7, rc6)
        return result, lines
    except BaseException as exc:                 # the result file is written whatever happens
        import traceback
        traceback.print_exc()
        result["result"] = "THE CHECK ITSELF FAILED"
        result["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return result, lines


if __name__ == "__main__":
    res, info = main()
    text = ["SELF-CHECKS OF SESSION 7 (PLAN_SESION_7.md; AND OF SESSION 6) ON A MACHINE WITHOUT A GRAPHICS CARD",
            "result : %s" % (res["result"],), "reason : %s" % (res["reason"],),
            "minutes: %.1f" % ((time.time() - T0) / 60.0,),
            "Nothing of the plan was run: no candidate, no certificate on a hit of the real network; a RANDOM network "
            "only; NVIDIA's code was not downloaded; nothing is counted in the rule-3 ledger.", ""] + info
    try:
        with open(os.path.join(OUT, "SELFCHECK_RESULT.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(text) + "\n")
    except OSError as exc:
        say("the result file could not be written: %r" % (exc,))
    say("RESULT: %s (%s)" % (res["result"], res["reason"]))
