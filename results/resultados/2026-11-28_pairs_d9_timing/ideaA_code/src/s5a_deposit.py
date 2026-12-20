#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5a_deposit.py -- A5 of PLAN_SESION_5.md (section 1): the verification script of the public deposit is run on the
deposited data files, as a test of the script.

The deposit travels in the code dataset as release_candidate/ (a copy of release/, made and pinned by
kaggle/package_release_candidate.py; step 00 checks it file by file against its manifest, s5a_inputs.check_release).
Its script is called as its own head says:

    python verify/verify.py --level {0,1,2} [--weights-fast PATH] [--weights-accurate PATH]
                            [--only-model fast|accurate] [--sample-accurate N --seed S] --report REPORT.json
    exit code 0 = everything selected passed; 1 = at least one mismatch; 2 = the level could not run

Four calls, each in its own process with a wall-clock limit (s5a_distance.run_limited; no memory limit: the plan
gives none for A5), with the working directory at the deposit's copy and "each level with its default options
otherwise" (plan):
    level 0                                 python -I -B verify/verify.py --level 0
    level 1                                 python -B verify/verify.py --level 1
    level 2, the Fast model (502 sets)      ... --level 2 --only-model fast --weights-fast F
    level 2, the Accurate model (50 sets)   ... --level 2 --only-model accurate --weights-accurate A
                                                --sample-accurate 50 --seed 20261122
Level 2 is split by model so that its passes are written in the ledger BEFORE it starts on a model (plan, A5): 1,506
for the Fast model (the table of plan section 2 reserves 3 per set; the script makes 2), and, apart, 100 for the
Accurate model (50 sets x the 2 passes the script makes).  The reports go to <out>/a5/ (nothing is written inside
the deposit's copy; Python is run with -B so that it leaves no __pycache__ there).

WHAT EACH OUTCOME MEANS (plan, A5)
    exit code 0     the level passed
    exit code 2     "not done" (the level could not run); nothing is claimed
    exit code 1     reported with its failing lines (the lines of the script's output that start with "[FAIL]", and
                    the failed checks and sets of its report).  A line saying that a SET's syndrome, decisions or
                    certificate is not reproduced is a DEFECT: the session stops and nothing is claimed for that set.
                    In the script's report that is an entry of "sets" with result FAIL that is not marked
                    "not_computed" (a set whose process was lost is not a set that was compared).
    time limit      "not done: killed at its time limit"
    exit code 1     WITHOUT A REPORT: the script failed to run (an uncaught error ends Python with exit code 1): the
                    level is "not done", and the passes of the next level are not spent (plan section 1, "Precisions
                    of part A": after level 1 fails to run, level 2 is not started on either model)
The limits (minutes) are an implementation choice inside the 58 minutes the run script gives this step (A5's 60 minus
its reserve): level 0: 5; level 1: 19; level 2 Fast: 21; level 2 Accurate: 12.  Time a call does not use is given to
the calls after it (all inside A5's own step).
"""
from __future__ import annotations

import json
import os
import sys
import time

import s5a_distance
import s5a_inputs as I

A5_DIR = "a5"
RESULTS_NAME = "a5_results.json"
# 5 + 19 + 21 + 12 = 57 minutes: inside the 58 that the run script gives the Python step (A5's 60 minus 2)
CALLS = (("level0", 0, None, 5), ("level1", 1, None, 19), ("level2_fast", 2, "fast", 21),
         ("level2_accurate", 2, "accurate", 12))
RESERVE_S = 20.0
MAX_LISTED = 60
STATUS_PASS, STATUS_MISMATCH, STATUS_NOT_DONE, STATUS_DEFECT = "pass", "mismatch", "not done", "DEFECT"


def planned_minutes():
    return sum(c[3] for c in CALLS)


def command(python, level, model, report, fast=None, accurate=None):
    """The command line of one call (relative to the deposit's copy, which is the working directory)."""
    cmd = [python] + (["-I", "-B"] if int(level) == 0 else ["-B"]) + [I.RELEASE_VERIFY_SCRIPT, "--level", str(int(level))]
    if int(level) == 2:
        cmd += ["--only-model", model]
        if model == "fast":
            cmd += ["--weights-fast", fast]
        else:
            cmd += ["--weights-accurate", accurate, "--sample-accurate", str(I.A5_ACCURATE_SAMPLE), "--seed",
                    str(I.A5_ACCURATE_SEED)]
    return cmd + ["--report", report]


def fail_lines(log_path, limit=MAX_LISTED):
    """The lines of the script's output that start with '[FAIL]' (the first 'limit', and how many there are)."""
    out, n = [], 0
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("[FAIL]"):
                    n += 1
                    if len(out) < int(limit):
                        out.append(line.rstrip("\n")[:900])
    except OSError:
        pass
    return out, n


def tail(log_path, n=12):
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n")[:400] for ln in f.readlines()[-int(n):]]
    except OSError:
        return []


def digest_report(path, limit=MAX_LISTED):
    """What the summary keeps of a report of the script: its verdict and counts, the failed checks, the failed sets
    (those 'not computed' apart), the versions it recorded, and the sample of the Accurate model when it drew one.
    None when the file is missing or unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            rep = json.load(f)
    except (OSError, ValueError):
        return None
    sets = rep.get("sets") or []
    failed = [e for e in sets if e.get("result") != "PASS"]
    not_computed = [e for e in failed if e.get("not_computed")]
    not_reproduced = [e for e in failed if not e.get("not_computed")]
    keep = lambda e: dict((k, v) for k, v in e.items() if isinstance(v, (str, int, float, bool, type(None))))
    return {"deposit_check": rep.get("deposit_check"), "verdict": rep.get("verdict"), "summary": rep.get("summary"),
            "python": rep.get("python"), "packages": rep.get("packages"), "seconds": rep.get("seconds"),
            "failed_checks": [{"group": r.get("group"), "check": r.get("check"), "detail": str(r.get("detail"))[:600]}
                              for r in (rep.get("checks") or []) if r.get("status") == "FAIL"][:int(limit)],
            "n_failed_checks": sum(1 for r in (rep.get("checks") or []) if r.get("status") == "FAIL"),
            "n_sets": len(sets), "n_sets_passed": len(sets) - len(failed),
            "n_sets_not_computed": len(not_computed), "n_sets_not_reproduced": len(not_reproduced),
            "sets_not_reproduced": [keep(e) for e in not_reproduced[:int(limit)]],
            "sets_not_computed": [str(e.get("label")) for e in not_computed[:int(limit)]],
            "sample_of_the_accurate_model": rep.get("sample_of_the_accurate_model")}


def classify(run, report, lines, n_lines):
    """(status, defect, text) of one call from its process record, its report digest and its '[FAIL]' lines."""
    if run.get("returncode") is None:
        return STATUS_NOT_DONE, False, "the script could not be started (%s)" % (run.get("error"),)
    if run["timed_out"]:
        return STATUS_NOT_DONE, False, "killed at its time limit of %.1f min" % (run["wall_limit_s"] / 60.0,)
    if run.get("stopped_by"):
        return STATUS_NOT_DONE, False, "killed because the step was stopped (%s)" % (run["stopped_by"],)
    rc = int(run["returncode"])
    # a set that was compared and is not reproduced is a defect whatever the exit code
    if report is not None:
        n_bad = int(report["n_sets_not_reproduced"])
    else:
        n_bad = sum(1 for ln in lines if ln.startswith("[FAIL] set ") and '"not_computed": true' not in ln)
    if n_bad > 0:
        if report is not None and report.get("sets_not_reproduced"):
            first = report["sets_not_reproduced"][0]
            what = "first: set %s of %s: %s" % (first.get("label"), first.get("file"), json.dumps(
                dict((k, v) for k, v in sorted(first.items()) if k not in ("label", "file", "result")), sort_keys=True)[:700])
        else:
            what = "first: %s" % (([ln for ln in lines if ln.startswith("[FAIL] set ")] or ["(no line kept)"])[0][:700],)
        return STATUS_DEFECT, True, ("%d set(s) whose syndrome, decisions or certificate the script does not reproduce "
                                     "(exit code %d); %s" % (n_bad, rc, what))
    if rc == 0:
        if report is not None and report.get("verdict") != "PASS":
            return STATUS_MISMATCH, False, "exit code 0 but the report's verdict is %r" % (report.get("verdict"),)
        return STATUS_PASS, False, "the level passed"
    if rc == 2:
        return STATUS_NOT_DONE, False, "the level could not run (exit code 2)"
    if rc == 1 and report is None:
        return STATUS_NOT_DONE, False, "exit code 1 without a report: the script failed to run (see last_lines)"
    if rc == 1:
        return STATUS_MISMATCH, False, ("at least one mismatch (exit code 1): %d line(s) starting with [FAIL]; no "
                                        "compared set is unreproduced" % (n_lines,))
    return STATUS_NOT_DONE, False, "the script ended with exit code %d (not one of its three)" % (rc,)


def run_a5(out_dir, release_dir, fast, accurate, time_limit_min, ledger, python=None, log=None, precheck=None):
    """The four calls of A5.  ledger: the part-A ledger of session5a.py (start(category, k), apart(category, k));
    precheck: a callable returning None, or the reason why level 2 cannot run in this interpreter (gmpy2 or mpmath
    missing), so that nothing is counted for a level that cannot start.  Writes <out>/a5/a5_results.json after
    every call.  Returns (exit code, results): 0 every call was made and none is 'not done'; 5 a defect; 6 a call is
    'not done' or the step was stopped."""
    say = log or (lambda t: None)
    python = python or sys.executable
    work = os.path.join(out_dir, A5_DIR)
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, RESULTS_NAME)
    t0 = time.time()
    limit_s = 60.0 * float(time_limit_min) if float(time_limit_min or 0) > 0 else float("inf")
    res = {"plan": "PLAN_SESION_5.md section 1, A5", "release_dir": release_dir, "calls": {}, "order": [c[0] for c in CALLS],
           "limits_min": dict((c[0], c[3]) for c in CALLS), "complete": False, "defect": None,
           "accurate_sample": {"n": I.A5_ACCURATE_SAMPLE, "seed": I.A5_ACCURATE_SEED,
                               "rule": "the script's own option --sample-accurate N --seed S"}}

    def save():
        res["minutes"] = (time.time() - t0) / 60.0
        res["written_utc"] = I.utc_now()
        I.write_json(path, res)

    script = os.path.join(release_dir, *I.RELEASE_VERIFY_SCRIPT.split("/"))
    spare_s = 0.0
    level1_could_not_run = False
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    env.pop("PYTHONPATH", None)
    for name, level, model, own_min in CALLS:
        rec = {"level": level, "model": model, "limit_min": own_min}
        res["calls"][name] = rec
        skip = None
        if not os.path.isfile(script):
            skip = "the deposit's copy holds no %s" % (I.RELEASE_VERIFY_SCRIPT,)
        elif s5a_distance.stop_requested():
            skip = "the step was stopped (%s)" % (s5a_distance.stop_requested(),)
        elif level == 2 and level1_could_not_run:
            skip = ("level 1 could not run (exit code 2, or exit code 1 without a report), so level 2, which needs "
                    "more, was not started and its passes were not spent")
        elif level == 2 and not os.path.isfile(str((fast if model == "fast" else accurate) or "")):
            skip = "the %s weight file is not given or not found" % (model,)
        elif level == 2 and precheck is not None and precheck():
            skip = precheck()
        left_s = limit_s - (time.time() - t0) - RESERVE_S
        wall_s = min(60.0 * own_min + spare_s, left_s)
        if skip is None and left_s < 30.0:
            skip = "the step's time limit leaves %.0f s" % (max(left_s, 0.0),)
        if skip is None and level == 2:
            try:
                if model == "fast":
                    k = I.A5_FAST_SETS * I.A5_PASSES_RESERVED_PER_FAST_SET
                    ledger.start("A5", k)
                    rec["passes_written_in_the_ledger_before_the_start"] = k
                else:
                    k = I.A5_ACCURATE_SAMPLE * I.A5_PASSES_MADE_PER_SET
                    ledger.apart("A5", k)
                    rec["passes_counted_apart_before_the_start"] = k
            except Exception as exc:
                if type(exc).__name__ != "BudgetRefused":
                    raise
                skip = "the ledger of part A refused the passes of this level: %s" % (exc,)
        if skip is not None:
            rec.update({"status": STATUS_NOT_DONE, "text": "not started: %s" % (skip,), "started": False})
            say("A5 %s: NOT DONE (%s)" % (name, skip))
            save()
            continue
        report = os.path.join(work, "%s_report.json" % (name,))
        log_path = os.path.join(work, "%s.log" % (name,))
        for old in (report, log_path):
            if os.path.isfile(old):
                os.replace(old, "%s.previous.%d" % (old, int(time.time())))
        cmd = command(python, level, model, report, fast=fast, accurate=accurate)
        rec.update({"started": True, "command": " ".join(cmd), "limit_min_used": wall_s / 60.0})
        say("A5 %s: start (limit %.1f min): %s" % (name, wall_s / 60.0, " ".join(cmd)))
        run = s5a_distance.run_limited(cmd, wall_s, log_path=log_path, cwd=release_dir, env=env)
        spare_s = max(0.0, wall_s - run["seconds"])
        digest = digest_report(report)
        lines, n_lines = fail_lines(log_path)
        status, defect, text = classify(run, digest, lines, n_lines)
        rec.update({"process": run, "report": digest, "report_file": os.path.basename(report) if digest else None,
                    "fail_lines": lines, "n_fail_lines": n_lines, "status": status, "defect": defect, "text": text,
                    "last_lines": tail(log_path)})
        if level == 1 and (run.get("returncode") == 2 or (run.get("returncode") == 1 and digest is None)):
            level1_could_not_run = True                # exit 2, or exit 1 without a report: level 1 failed to run
        say("A5 %s: %s -- %s (%.1f s)" % (name, status, text, run["seconds"]))
        save()
        if defect:
            res["defect"] = "%s: %s" % (name, text)
            save()
            return 5, res
    statuses = [res["calls"][c[0]]["status"] for c in CALLS]
    res["complete"] = all(s in (STATUS_PASS, STATUS_MISMATCH) for s in statuses)
    save()
    return (0 if res["complete"] else 6), res
