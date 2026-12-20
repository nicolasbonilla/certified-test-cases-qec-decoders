# -*- coding: utf-8 -*-
"""
study_watchdog.py -- restarts the study's two unattended programs if they are not running (after a reboot, a crash).

Run every 10 minutes by the Windows scheduled task "P6StudyWatchdog" (pythonw, no window).  It never touches the
registered files; it only starts orchestrator/tools/run_with_capacity_retry.py (the wrapper of the registered queue,
exactly as orchestrator/tools/restart_wrapper_safely.ps1 starts it) and orchestrator/tools/auto_dispatch.py.

It does nothing when:  orchestrator/WATCHDOG_OFF.txt exists;  the program is already running;  for the wrapper:
orchestrator/HALT.txt exists (a human looks first), orchestrator/QUEUE_FINISHED.txt exists (the queue has ended
for good), a p6_queue.py or run_job.sh process is alive, or the wrapper was
already restarted 8 times in the last 24 h;  for the dispatcher: orchestrator/AUTO_DISPATCH_STOP.txt exists.
Every action is appended to orchestrator/logs/watchdog.log.  Standard library only.
"""
import datetime as dt
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORCH = os.path.join(ROOT, "orchestrator")
LOGS = os.path.join(ORCH, "logs")
WINBIN = os.path.join(ORCH, "tools", "winbin")
PY = os.path.join(os.path.dirname(sys.executable), "python.exe")
NO_WINDOW = 0x08000000
# CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW.  Not DETACHED_PROCESS (2026-12-10): a detached program has no console,
# so each console child it starts (the queue, bash, gcloud, the Kaggle tools) opened its own VISIBLE window on the
# desktop, and closing such a window ends that child (rc 0xC000013A: the queue at 2026-12-10 13:34Z).  With
# CREATE_NO_WINDOW alone the started program owns one hidden console, which all its children inherit.
DETACHED = 0x00000200 | NO_WINDOW
WLOG = os.path.join(LOGS, "watchdog.log")


def now():
    return dt.datetime.now(dt.timezone.utc)


def note(m):
    with open(WLOG, "a", encoding="utf-8") as f:
        f.write("%s %s\n" % (now().strftime("%Y-%m-%d %H:%MZ"), m))


def command_lines():
    p = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                       creationflags=NO_WINDOW)
    if p.returncode != 0:
        raise RuntimeError("process list failed")
    return [l for l in p.stdout.splitlines() if l.strip()]


def restarts_last_day():
    if not os.path.exists(WLOG):
        return 0
    n, limit = 0, now() - dt.timedelta(hours=24)
    for l in open(WLOG, encoding="utf-8", errors="replace"):
        if "wrapper started" in l:
            try:
                t = dt.datetime.strptime(l[:17], "%Y-%m-%d %H:%MZ").replace(tzinfo=dt.timezone.utc)
            except ValueError:
                continue
            n += t > limit
    return n


def start(args, cwd, out, err, pidfile, mode="w"):
    env = dict(os.environ)
    for k in [k for k in env if k.upper() == "NODEFAULTCURRENTDIRECTORYINEXEPATH"]:
        del env[k]          # os.environ holds upper-case names on Windows: a pop of the mixed-case name removed nothing
                            # (2026-12-11: a window started from a shell that sets it found the WSL stub of bash)
    env["PATH"] = WINBIN + os.pathsep + env.get("PATH", "")
    with open(out, mode) as fo, open(err, mode) as fe:
        p = subprocess.Popen(args, cwd=cwd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, env=env,
                             creationflags=DETACHED, close_fds=True)
    with open(pidfile, "w", encoding="ascii") as f:
        f.write("%d\n" % p.pid)
    return p.pid


def stale_golive_off(off):
    """True if WATCHDOG_OFF.txt was written by more_zones_golive.sh (which stops the wrapper for a smoke run and
    restarts it itself), that script is no longer alive (reboot, closed session) and the file is at least 60 minutes
    old (the smoke VM's maximum run time is 54 minutes, so no VM of it is left)."""
    try:
        with open(off, encoding="utf-8", errors="replace") as f:
            txt = f.read()
        age_min = (dt.datetime.now().timestamp() - os.path.getmtime(off)) / 60.0
    except OSError:
        return False
    if not txt.startswith("more_zones_golive.sh") or age_min < 60:
        return False
    return not any("more_zones_golive" in c or "more_zones_smoke" in c for c in command_lines())


PAUSE_MARK = "PLANNED PAUSE by orchestrator/tools/eval_runner.py"
GCP_STUDY_RUNS = 36


def gcp_runs_verified():
    """Verified Google Cloud training runs of the study (jobs train-*-ws2s, without the pilot seed 1100): the same
    count as eval_runner.gcp_study_runs_verified, from the queue ledger; 0 if it cannot be read."""
    import json
    import re
    jobs = set()
    try:
        with open(os.path.join(ORCH, "ledger.jsonl"), encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"verified"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                j = str(r.get("job"))
                if r.get("event") == "verified" and re.match(r"^train-.*-ws2s$", j) and "-s1100-" not in j:
                    jobs.add(j)
    except OSError:
        return 0
    return len(jobs)


def stale_planned_pause(halt, cl):
    """True if HALT.txt is ONLY the one-line pause file of eval_runner.py (an evaluation window between two training
    jobs), that program is no longer alive (reboot, crash) and the file was last written or touched at least 120
    minutes ago (the program touches it before every launch and its attempts run at most about 75 minutes, so no VM
    of it is left).  A file with any further line (a real halt appended by the queue) is never moved."""
    try:
        with open(halt, encoding="utf-8", errors="replace") as f:
            lines = [l for l in f.read().splitlines() if l.strip()]
        age_min = (dt.datetime.now().timestamp() - os.path.getmtime(halt)) / 60.0
    except OSError:
        return False
    return (len(lines) == 1 and lines[0].startswith(PAUSE_MARK) and age_min >= 120
            and not any("eval_runner.py" in c for c in cl))


def main():
    off = os.path.join(ORCH, "WATCHDOG_OFF.txt")
    if os.path.exists(off):
        if not stale_golive_off(off):
            return
        os.replace(off, os.path.join(LOGS, "WATCHDOG_OFF_stale_%s.txt" % now().strftime("%Y%m%dT%H%M%SZ")))
        note("WATCHDOG_OFF.txt left by more_zones_golive.sh (script gone, file over 60 min old) moved to logs")
    cl = command_lines()
    has = lambda s: any(s in c for c in cl)
    halt = os.path.join(ORCH, "HALT.txt")
    if os.path.exists(halt) and stale_planned_pause(halt, cl):
        os.replace(halt, os.path.join(LOGS, "HALT_planned_pause_stale_%s.txt" % now().strftime("%Y%m%dT%H%M%SZ")))
        note("pause file of eval_runner.py (program gone, untouched for 120 min) moved to logs: training resumes")
    # nobody books then: price differences of extra-zone attempts (eval_runner.py and eval_loop.py book by themselves
    # while they run and the wrapper is gone)
    if not has("run_with_capacity_retry") and not has("eval_runner.py") and not has("eval_loop.py"):
        try:
            sys.path.insert(0, os.path.join(ORCH, "tools"))
            import more_zones as mz
            mz.book_surcharges(log=note)
        except Exception as e:  # noqa: BLE001
            note("more_zones booking skipped: %r" % (e,))
    if not has("run_with_capacity_retry"):
        if os.path.exists(os.path.join(ORCH, "HALT.txt")):
            pass
        elif os.path.exists(os.path.join(ORCH, "QUEUE_FINISHED.txt")):
            pass        # 2026-12-13: every training run is verified, the queue has nothing left to start
        elif has("p6_queue.py run") or any("run_job.sh" in c and "--job e2m-" not in c and "--job wiseft-" not in c
                                            for c in cl):   # an evaluation job's run_job.sh is not the queue's
            note("wrapper not running but a queue or run_job process is alive: nothing done")
        elif restarts_last_day() >= 8:
            pass
        else:
            stamp = now().strftime("%Y%m%dT%H%M%SZ")
            for ext in ("log", "err"):
                src = os.path.join(LOGS, "study_run." + ext)
                if os.path.exists(src):
                    os.replace(src, os.path.join(LOGS, "study_run_before_%s.%s" % (stamp, ext)))
            pid = start([PY, "-B", os.path.join("..", "run_with_capacity_retry.py")], WINBIN,
                        os.path.join(LOGS, "study_run.log"), os.path.join(LOGS, "study_run.err"),
                        os.path.join(LOGS, "study_run.pid"))
            note("wrapper started, pid %d" % pid)
    if not has("auto_dispatch.py") and not os.path.exists(os.path.join(ORCH, "AUTO_DISPATCH_STOP.txt")):
        pid = start([PY, "-B", os.path.join("orchestrator", "tools", "auto_dispatch.py")], ROOT,
                    os.path.join(LOGS, "auto_dispatch.stdout.log"), os.path.join(LOGS, "auto_dispatch.err"),
                    os.path.join(LOGS, "auto_dispatch.pid"))
        note("dispatcher started, pid %d" % pid)
    # hand-over of 2026-12-13 (orchestrator/work/p1_last_batch): its relay moves EVAL_LOOP_ON.txt aside for a while.
    # If the relay is gone (a restart of the PC) and no loop runs, the marker goes back and the normal loop starts.
    saved = os.path.join(ORCH, "work", "p1_last_batch", "EVAL_LOOP_ON.txt.saved")
    marker = os.path.join(ORCH, "EVAL_LOOP_ON.txt")
    if os.path.exists(saved) and not os.path.exists(marker) and not has("relay_p1.py") and not has("eval_loop.py"):
        os.replace(saved, marker)
        note("EVAL_LOOP_ON.txt put back (the relay of orchestrator/work/p1_last_batch is gone and no loop runs)")
    # the evaluation loop (eval_loop.py: E2 batches after the last Google Cloud training run).  Started only when a
    # person switched it on (EVAL_LOOP_ON.txt), nothing waits for a person (EVAL_HALT.txt) and all Google Cloud
    # training runs are verified; the program checks its own conditions again and ends at once if they do not hold.
    if (os.path.exists(os.path.join(ORCH, "EVAL_LOOP_ON.txt")) and not os.path.exists(os.path.join(ORCH, "EVAL_HALT.txt"))
            and not has("eval_loop.py") and not has("eval_runner.py") and gcp_runs_verified() >= GCP_STUDY_RUNS):
        pid = start([PY, "-B", os.path.join("..", "eval_loop.py"), "run"], WINBIN,
                    os.path.join(LOGS, "eval_loop.log"), os.path.join(LOGS, "eval_loop.err"),
                    os.path.join(LOGS, "eval_loop_start.pid"), mode="a")
        note("evaluation loop started, pid %d" % pid)
    # the pair study of the fine-tuned models (orchestrator/work/pairs/pairs_conductor.py, 2026-12-13): started only
    # while a person keeps CONDUCTOR_ON.txt in that folder and after unblinding; the program sleeps until the start
    # time of its conductor.json and keeps every check of its own.
    pairs = os.path.join(ORCH, "work", "pairs")
    if (os.path.exists(os.path.join(pairs, "CONDUCTOR_ON.txt")) and os.path.exists(os.path.join(ORCH, "UNBLINDED.txt"))
            and not has("pairs_conductor.py")):
        pid = start([PY, "-B", os.path.join("orchestrator", "work", "pairs", "pairs_conductor.py"), "loop"], ROOT,
                    os.path.join(pairs, "conductor.stdout.log"), os.path.join(pairs, "conductor.err"),
                    os.path.join(pairs, "conductor_start.pid"), mode="a")
        note("pair-study conductor started, pid %d" % pid)
    # the Kaggle sessions of 2026-12-19 (orchestrator/work/saturday/saturday_eval.py, 2026-12-16): started only while
    # SATURDAY_ON.txt is in that folder; the program sleeps until its start time and keeps every check of the tools.
    sat = os.path.join(ORCH, "work", "saturday")
    if os.path.exists(os.path.join(sat, "SATURDAY_ON.txt")) and not has("saturday_eval.py"):
        pid = start([PY, "-B", os.path.join("orchestrator", "work", "saturday", "saturday_eval.py"), "loop"], ROOT,
                    os.path.join(sat, "stdout.log"), os.path.join(sat, "stderr.log"),
                    os.path.join(sat, "start.pid"), mode="a")
        note("Saturday's Kaggle program started, pid %d" % pid)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        try:
            note("watchdog error: %s: %s" % (type(exc).__name__, str(exc)[:200]))
        except Exception:  # noqa: BLE001
            pass
