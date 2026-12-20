#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_runner.py -- runs Google Cloud evaluation-side jobs unattended in a WINDOW between two training jobs.

Not a registered program and not a launch-deciding file.  It only (1) writes and removes the pause file
orchestrator/HALT.txt, (2) stops the training wrapper and queue between two jobs, (3) calls the existing launchers
exactly as a person would type them -- `eval_queue.py launch --smoke-a0 --execute`, `eval_queue.py smoke-verdict`,
`wiseft_queue.py launch/collect --execute` -- so every refusal, money check (cost_guard.py through the registered
run_job.sh) and blindness rule is theirs, and (4) books the price difference of attempts in extra zones
(more_zones.py).  The single GPU is never shared: the launchers refuse while the training queue has an unresolved
Google Cloud push, a queue process or a training VM.

How the pause works: the wrapper (run_with_capacity_retry.py, unchanged) looks for HALT.txt before every start of
the queue and ends if it exists, and the watchdog starts no wrapper while it exists; that covers a stop after an
attempt without capacity (training then pauses in the middle of a job and resumes from its checkpoint).  At a job
boundary the registered queue goes on to the next job within seconds, so this program watches the queue ledger twice a
second and, as soon as the job in progress has its `verified` row, ends the wrapper and the queue -- unless the queue
wrote the next push row more than a few seconds ago (run_job.sh may then be creating a VM): in that case it waits for
the next job.  A push row written in those seconds is closed with close_unlaunched_push.py (which refuses if a launch
row, a VM or a status object exists); if it cannot be closed the window is given up and training goes on.
The pause file is removed when this program ends, after no evaluation VM is left.  It is touched before every launch;
the watchdog removes it if this program is gone and the file was not touched for 120 minutes.  A real HALT written
into the file by the queue is never removed.

  python -B orchestrator/tools/eval_runner.py status
  python -B orchestrator/tools/eval_runner.py start  --tasks smoke,wiseft     starts `window` detached (hidden, own log)
  python -B orchestrator/tools/eval_runner.py window --tasks smoke,wiseft [--max-wait-h 6] [--max-window-h 2.5]

Tasks: smoke  = the job's smoke test (A0 evaluated by the job like a model; must equal A0's own file bit for bit);
       wiseft = the three WiSE-FT models (preregistration Section 4.6), then collect;
       probe  = the throughput probe named by PROBE_JOB, once (released model only; not a study job; added
                2026-12-11: first gcp_kit/jobs/e2_conc_probe/job.sh, run 20:55Z; now e2_conc_probe2; its lines go
                to PROBE_LOG).
A task already done is skipped.  No new attempt is started after --max-window-h; a running attempt is never cut.
Exit: 0 all tasks done; 5 window given up (training resumed); 6 a task stopped (see the log); 2 refused.
"""
import argparse
import datetime as dt
import os
import re
import subprocess
import sys
import threading
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
ORCH = os.path.dirname(TOOLS)
ROOT = os.path.dirname(ORCH)
LOGS = os.path.join(ORCH, "logs")
HALT = os.path.join(ORCH, "HALT.txt")
EVAL_HALT = os.path.join(ORCH, "EVAL_HALT.txt")
PIDFILE = os.path.join(LOGS, "eval_runner.pid")
MARK = "PLANNED PAUSE by orchestrator/tools/eval_runner.py"
BY = "orchestrator/tools/eval_runner.py (evaluation window)"
STOCKOUT_PAUSE_S = 180
PUSH_GRACE_S = 6            # a push row older than this: run_job.sh may be creating a VM, the queue is not stopped
GCP_STUDY_RUNS = 36
sys.path.insert(0, TOOLS)
import eval_queue as Q      # noqa: E402
import wiseft_queue as W    # noqa: E402
import more_zones as mz     # noqa: E402


def utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def log(m):
    print("[%s] %s" % (utc(), m), flush=True)


def pid_alive(pid):
    r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True, timeout=60)
    return (" %d " % pid) in r.stdout


def other_runner_alive():
    try:
        pid = int(open(PIDFILE, encoding="ascii").read().strip())
    except (OSError, ValueError):
        return False
    return pid != os.getpid() and pid_alive(pid)


def train_note(text):
    """One `note` row in the training queue's ledger (only called while no queue process is alive)."""
    try:
        sys.path.insert(0, ORCH)
        import p6_queue as q
        q.ledger_append("note", job="(all)", by=BY, note=text)
    except Exception as e:  # noqa: BLE001
        log("note row not written (%r): %s" % (e, text))


def read_ledger(path):
    """The queue ledger; None if a row could not be parsed (read again a moment later)."""
    try:
        return Q.read_jsonl(path)
    except Exception:  # noqa: BLE001
        return None


def row_age_s(r):
    try:
        t = dt.datetime.strptime(r.get("time_utc"), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return 1e9
    return (dt.datetime.now(dt.timezone.utc) - t).total_seconds()


# ------------------------------------------------------------------------------------------------ what is left
def smoke_state(ctx):
    """(done, verdict, job) of the last smoke job OF THE JOB SCRIPT ON DISK NOW (eval_queue.smoke_status): done = every
    smoke pair has a verified marker; verdict = PASS/FAIL/None.  A changed job script has no smoke job yet."""
    ss = Q.smoke_status(ctx, Q.eval_state(ctx))
    return ss["all_done"], ss["verdict"], ss["job"]


def other_open_eval_jobs(ctx):
    st = Q.eval_state(ctx)
    return sorted(j for j, x in st["jobs"].items() if not x["closed"] and x["pushes"] and not j.startswith("e2m-smoke"))


def wiseft_left(ctx):
    labels = W.state(ctx)[2]
    return [s for s in W.SEEDS if "WISE_%d" % s not in labels]


def tasks_left(ctx, tasks):
    left = []
    for t in tasks:
        if t == "smoke" and smoke_state(ctx)[1] != "PASS":
            left.append(t)
        if t == "wiseft" and wiseft_left(ctx):
            left.append(t)
        if t == "probe" and not probe_launched(ctx):
            left.append(t)
    return left


def end_rows(ctx, event, prefix):
    return [r for r in Q.read_jsonl(ctx.eval_ledger) if r.get("event") == event and str(r.get("job", "")).startswith(prefix)]


def gcp_study_runs_verified(ctx):
    rows = read_ledger(ctx.train_ledger) or []
    return len({r.get("job") for r in rows if r.get("event") == "verified"
                and re.match(r"^train-.*-ws2s$", str(r.get("job"))) and "-s1100-" not in str(r.get("job"))})


# ------------------------------------------------------------------------------------------------ the pause file
def pause_state():
    """'ours' = HALT.txt is exactly this program's one line; 'missing'; 'other' = anything else (a real halt)."""
    try:
        txt = open(HALT, encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "other"
    lines = [l for l in txt.splitlines() if l.strip()]
    return "ours" if len(lines) == 1 and lines[0].startswith(MARK) else "other"


def write_pause(tasks, max_window_h):
    with open(HALT, "x", encoding="utf-8") as f:
        f.write("%s at %s: training pauses after the job in progress (or after an attempt without capacity) so that "
                "evaluation-side jobs (%s) use the single GPU; nothing went wrong.  The same program removes this file "
                "when its window ends (no new attempt after %.1f h).  If that program is gone, the watchdog moves this "
                "file to orchestrator/logs/ after 120 minutes.\n" % (MARK, utc(), ",".join(tasks), max_window_h))


def remove_pause():
    st = pause_state()
    if st == "other":
        try:
            lines = open(HALT, encoding="utf-8", errors="replace").read().splitlines(keepends=True)
        except OSError:
            lines = []
        if lines and lines[0].startswith(MARK) and "".join(lines[1:]).strip():
            tmp = HALT + ".tmp"                         # a real halt was appended: take out our own line only
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("".join(lines[1:]))
            os.replace(tmp, HALT)
            log("a real HALT was written into the pause file: our line removed, the rest is LEFT for a person")
        else:
            log("HALT.txt is not the pause file of this program: left in place")
        return
    if st == "ours":
        for _ in range(8):
            try:
                os.replace(HALT, os.path.join(LOGS, "HALT_planned_pause_ended_%s.txt" % stamp()))
                break
            except OSError:
                time.sleep(3)
        else:
            log("the pause file could not be moved (the watchdog moves it after 120 minutes)")
            return
        log("pause file removed: the watchdog restarts the training wrapper")
    try:                                               # do not wait for the next 10-minute pass of the watchdog
        subprocess.run(["schtasks", "/Run", "/TN", "P6StudyWatchdog"], capture_output=True, text=True, timeout=60)
    except Exception as e:  # noqa: BLE001
        log("could not trigger the watchdog task (it runs by itself within 10 minutes): %r" % (e,))


# ------------------------------------------------------------------------------------------------ stopping training
def training_pids():
    """PIDs of the wrapper, the queue, run_job.sh and a VM-creating gcloud call of the TRAINING side on this PC;
    None if the list cannot be read."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|bash|sh|gcloud)[.]exe$' "
          "-and $_.CommandLine -match 'run_with_capacity_retry[.]py|p6_queue[.]py run|run_job[.]sh|compute instances "
          "create' -and $_.CommandLine -notmatch 'eval_runner|close_unlaunched_push|e2m-|wiseft-|e2-conc-probe' } | "
          "ForEach-Object { $_.ProcessId }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=120)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return None
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]


def stop_training_processes():
    """Ends the wrapper with its children, then anything of the training side that is left.  True if none is left;
    False (nothing more is done) if the process list cannot be read."""
    pids = training_pids()
    if pids is None:
        return False
    try:
        w = int(open(os.path.join(LOGS, "study_run.pid"), encoding="ascii", errors="replace").read().strip())
    except (OSError, ValueError):
        w = None
    if w in pids:
        subprocess.run(["taskkill", "/PID", str(w), "/T", "/F"], capture_output=True, text=True, timeout=60)
    for _ in range(4):
        pids = training_pids()
        if pids == []:
            return True
        for p in pids or []:
            subprocess.run(["taskkill", "/PID", str(p), "/T", "/F"], capture_output=True, text=True, timeout=60)
        time.sleep(2)
    return training_pids() == []


def close_pushed_not_launched(ctx, job):
    """The queue wrote the push row of the next job in the seconds before it was stopped: close that attempt with the
    tool written for this case.  A refusal that may pass (unreadable listing) is tried three times."""
    att = [int(r.get("attempt") or 0) for r in (read_ledger(ctx.train_ledger) or [])
           if r.get("event") == "push" and r.get("job") == job]
    if not att:
        return False
    for k in range(3):
        r = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, "close_unlaunched_push.py"), job, str(att[-1]),
                            "the queue was stopped by eval_runner.py right after the previous job was verified, for an "
                            "evaluation window, when it had just written this push row", "--by", BY, "--execute"],
                           capture_output=True, text=True, timeout=900)
        out = r.stdout or ""
        log("close_unlaunched_push %s attempt %d (try %d): rc=%s %s"
            % (job, att[-1], k + 1, r.returncode, " | ".join(out.strip().splitlines()[-4:])[:500]))
        if r.returncode == 0:
            return True
        if "has a launch row" in out or ": True (must be False)" in out or "has a status object" in out:
            return False                                # something of the attempt exists: the queue must resume it
        time.sleep(60)
    return False


def pause_training(ctx, max_wait_h):
    """Waits for the job in progress and stops the training side between two jobs.
    'idle' = no training process and no unresolved Google Cloud push; 'open_push' = an attempt is open and could not
    be closed (a VM exists or may exist); 'timeout'; 'unreadable' = the process list cannot be read; 'real_halt' = the
    queue wrote a real HALT meanwhile."""
    led = ctx.train_ledger
    rows = read_ledger(led)
    if rows is None:
        return "unreadable"
    n0, size = len(rows), os.path.getsize(led)
    t_end = time.time() + max_wait_h * 3600.0
    gone, real, stop = threading.Event(), threading.Event(), threading.Event()

    def side_watch():                                   # slow checks, kept out of the half-second loop
        while not stop.wait(60):
            st = pause_state()
            if st == "other":
                real.set()
                return
            if st == "missing":                         # e.g. archived with a halt the wrapper resolved by itself
                try:
                    write_pause(["(rewritten)"], 0.0)
                    log("the pause file had been removed: written again")
                except OSError:
                    pass
            if training_pids() == []:
                gone.set()
                return
    threading.Thread(target=side_watch, daemon=True).start()
    stopped = False
    try:
        while time.time() < t_end and not stopped:
            if real.is_set():
                return "real_halt"
            if gone.is_set():                           # the wrapper ended by itself (pause file after a stockout, ...)
                break
            s = os.path.getsize(led)
            if s != size:
                rows = read_ledger(led)
                if rows is None:
                    time.sleep(0.2)
                    continue                            # size not updated: read again
                size = s
                for i in range(n0, len(rows)):
                    if rows[i].get("event") != "verified":
                        continue
                    pushes = [x for x in rows[i + 1:] if x.get("event") == "push"]
                    if pushes and row_age_s(pushes[0]) > PUSH_GRACE_S:
                        log("verified row of %s seen too late (the next push is %.0f s old): waiting for the next job"
                            % (rows[i].get("job"), row_age_s(pushes[0])))
                        n0 = i + 1
                        continue
                    st = pause_state()
                    if st == "other":
                        return "real_halt"
                    if st == "missing":
                        try:
                            write_pause(["(rewritten)"], 0.0)
                        except OSError:
                            return "real_halt"
                    log("verified row of %s seen: stopping the training wrapper and queue" % rows[i].get("job"))
                    if not stop_training_processes():
                        return "unreadable"
                    stopped = True
                    break
            if not stopped:
                time.sleep(0.5)
        if not stopped and not gone.is_set():
            return "timeout"
    finally:
        stop.set()
    time.sleep(5)
    if training_pids() != []:
        return "unreadable"
    for job in Q.training_queue_active(ctx):
        close_pushed_not_launched(ctx, job)
    act = Q.training_queue_active(ctx)
    if act:
        log("unresolved Google Cloud push(es) remain: %s" % act)
        return "open_push"
    return "idle"


# ------------------------------------------------------------------------------------------------ tasks
BOOK_LOCK = threading.Lock()


def book(tag="", quiet=False):
    """Price differences of attempts in extra zones (more_zones.py).  One caller at a time: the background thread and
    the main thread must never book the same waiting row twice.  (The watchdog does not book while this program runs.)"""
    with BOOK_LOCK:
        try:
            mz.book_surcharges(log=lambda m: log("more_zones%s: %s" % (tag, m)))
        except (Exception, SystemExit) as e:  # noqa: BLE001
            if not quiet:
                log("more_zones booking failed%s: %r" % (tag, e))


def before_launch():
    """Before EVERY launch: the pause file must still be this program's (it is touched: the watchdog's 120 minutes
    count from here); waiting price differences are booked and only then the zone list is decided."""
    if pause_state() != "ours":
        log("the pause file is no longer this program's one line: no further launch")
        return False
    os.utime(HALT, None)
    book()
    try:
        how = mz.apply_env(os.environ)
        log("zones for the next attempt: %s" % (how,))
    except (Exception, SystemExit) as e:  # noqa: BLE001
        os.environ.pop("P6_SETTINGS", None)
        log("extra zones not used (%r): registered zones only" % (e,))
    return True


def task_smoke(ctx, t_end):
    while True:
        done, verdict, job = smoke_state(ctx)
        if verdict == "PASS":
            log("smoke: PASS already recorded (%s)" % job)
            return True
        if done:
            rc = Q.main(["smoke-verdict", "--job", job, "--execute"])
            log("smoke verdict of %s: rc=%s (0 = identical to A0's own file)" % (job, rc))
            return rc == 0
        if time.time() > t_end:
            log("smoke: window over before the pair was done")
            return False
        other = other_open_eval_jobs(ctx)
        if other:
            log("smoke: another evaluation job is open (%s): the launcher would serve it first; stopped" % other)
            return False
        if not before_launch():
            return False
        n0 = len(end_rows(ctx, "e2_model_attempt_end", "e2m-smoke"))
        rc = Q.main(["launch", "--smoke-a0", "--execute", "--provisioning", "standard"])   # short: no preemption risk
        book()
        ends = end_rows(ctx, "e2_model_attempt_end", "e2m-smoke")
        if len(ends) == n0:
            if rc == 0 and smoke_state(ctx)[0]:
                continue                                # the call collected an earlier attempt
            log("smoke: the launcher started no attempt (rc=%s): stopped" % rc)
            return False
        s = ends[-1].get("status")
        log("smoke: %s attempt %s ended '%s'" % (ends[-1].get("job"), ends[-1].get("attempt"), s))
        if s == "no_vm_stockout":
            time.sleep(STOCKOUT_PAUSE_S)
        elif s not in ("done", "preempted"):
            log("smoke: status '%s' is left for a person" % s)
            return False


def task_wiseft(ctx, t_end):
    while True:
        if not wiseft_left(ctx):
            log("wiseft: the three models are recorded")
            return True
        if time.time() > t_end:
            log("wiseft: window over before the models were recorded")
            return False
        if not before_launch():
            return False
        n0 = len(end_rows(ctx, "wiseft_attempt_end", "wiseft-"))
        rc = W.main(["launch", "--execute", "--provisioning", "standard"])                 # short: no preemption risk
        book()
        ends = end_rows(ctx, "wiseft_attempt_end", "wiseft-")
        if len(ends) == n0:
            log("wiseft: the launcher started no attempt (rc=%s): stopped" % rc)
            return False
        job, att, s = ends[-1].get("job"), ends[-1].get("attempt"), ends[-1].get("status")
        log("wiseft: %s attempt %s ended '%s'" % (job, att, s))
        if s == "done":
            rc = W.main(["collect", "--job", job, "--attempt", str(att), "--execute"])
            if wiseft_left(ctx):
                log("wiseft: collect rc=%s but model(s) of seed(s) %s are not recorded: stopped" % (rc, wiseft_left(ctx)))
                return False
        elif s == "no_vm_stockout":
            time.sleep(STOCKOUT_PAUSE_S)
        elif s not in ("preempted", "failed"):          # the launcher itself caps relaunches after a VM
            log("wiseft: status '%s' is left for a person" % s)
            return False


PROBE_JOB, PROBE_MACHINE, PROBE_HOURS, PROBE_TRIES = "e2-conc-probe2", "g2-standard-8", 2.0, 3
PROBE_LOG = os.path.join(LOGS, "conc_probe2.log")


def probe_launched(ctx):
    return [k for k in range(1, PROBE_TRIES + 1) if Q.launched_in_cost_ledger(ctx, PROBE_JOB, k)]


def task_probe(ctx, t_end):
    """The throughput probe staged as job PROBE_JOB, ONCE (released model only, on the list of the
    registered equivalence evidence; it reads and writes no study output and no error count).  Launched through the
    registered run_job.sh like every job.  A try that had a VM is never repeated; without a VM, at most three tries."""
    for att in range(1, PROBE_TRIES + 1):
        if probe_launched(ctx):
            log("probe: an attempt already has a launch row: not repeated")
            return True
        if time.time() > t_end:
            log("probe: window over before a VM could be created")
            return False
        vms = Q.list_p6_vms(ctx)
        if vms is None or vms:
            log("probe: p6 VM(s) exist or the VM list cannot be read (%s): stopped" % (vms,))
            return False
        if not before_launch():
            return False
        argv = ["bash", "run_job.sh", "--job", PROBE_JOB, "--attempt", str(att), "--hours", "%.2f" % PROBE_HOURS,
                "--machine-type", PROBE_MACHINE, "--provisioning", "standard", "--watch"]
        log("probe: launching: %s" % " ".join(argv))
        with open(PROBE_LOG, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n==== %s attempt %d %s ====\n" % (PROBE_JOB, att, utc()))
            f.flush()
            p = subprocess.run(argv, cwd=ctx.kit, stdout=f, stderr=subprocess.STDOUT, text=True)
        book()
        had_vm = Q.launched_in_cost_ledger(ctx, PROBE_JOB, att)
        log("probe: attempt %d ended: run_job.sh rc=%s, had a VM: %s" % (att, p.returncode, had_vm))
        if had_vm:
            with open(PROBE_LOG, encoding="utf-8", errors="replace") as f:
                tail = f.read().split("==== %s attempt %d " % (PROBE_JOB, att))[-1]
            for l in tail.splitlines():
                if "[p6-job] q" in l or "[p6-job] r" in l or "STOP:" in l:
                    log("probe: %s" % l.strip()[:300])
            return True
        time.sleep(STOCKOUT_PAUSE_S)
    log("probe: no VM could be created in %d tries" % PROBE_TRIES)
    return False


TASKS = {"smoke": task_smoke, "wiseft": task_wiseft, "probe": task_probe}


def wait_no_eval_vm(ctx, max_min=100):
    """The pause must outlive every evaluation VM (an attempt that ended 'unknown' may have left one; such a VM
    deletes itself at its maximum run time, at most about 75 minutes)."""
    t_end = time.time() + max_min * 60.0
    told = False
    while time.time() < t_end:
        vms = Q.list_p6_vms(ctx)
        if vms is not None and not [n for n, _j in vms if n.startswith(("p6-e2m", "p6-wiseft", "p6-e2-conc"))]:
            return True
        if not told:
            log("an evaluation VM exists or the VM list cannot be read (%s): the pause is kept until it is gone" % (vms,))
            told = True
        time.sleep(60)
    log("still not clear after %d minutes: the pause is ended anyway" % max_min)
    return False


# ------------------------------------------------------------------------------------------------ commands
def cmd_window(a):
    import study_watchdog as wd
    ctx = Q.Ctx()
    tasks = [t for t in a.tasks.split(",") if t]
    if any(t not in TASKS for t in tasks) or not tasks:
        log("unknown task in %r (known: %s)" % (a.tasks, ", ".join(TASKS)))
        return 2
    if other_runner_alive():
        log("another eval_runner.py is running: refused")
        return 2
    if os.path.exists(HALT) or os.path.exists(EVAL_HALT):
        log("HALT.txt or EVAL_HALT.txt exists: refused")
        return 2
    n_rest = wd.restarts_last_day()
    if n_rest >= 6:
        log("the watchdog already restarted the wrapper %d times in 24 h (its cap is 8): refused" % n_rest)
        return 2
    n_ver = gcp_study_runs_verified(ctx)
    if n_ver >= GCP_STUDY_RUNS - 2:
        log("%d of %d Google Cloud runs are verified: the queue is about to move to Kaggle; refused (use the launchers "
            "directly after the Google Cloud training)" % (n_ver, GCP_STUDY_RUNS))
        return 2
    left = tasks_left(ctx, tasks)
    if not left:
        log("nothing to do: %s already done" % ",".join(tasks))
        return 0
    with open(PIDFILE, "w", encoding="ascii") as f:
        f.write("%d\n" % os.getpid())
    entered = False
    stop = threading.Event()

    def booker():                                       # price differences of attempts in extra zones, within seconds
        while not stop.wait(30):
            book(quiet=True)
    try:
        write_pause(left, a.max_window_h)
        log("pause file written; tasks: %s; %d Google Cloud runs verified; waiting for the job in progress (at most "
            "%.1f h)" % (left, n_ver, a.max_wait_h))
        why = pause_training(ctx, a.max_wait_h)
        if why != "idle":
            log("window given up (%s): training goes on" % why)
            return 5
        entered = True
        train_note("training queue stopped between two jobs by eval_runner.py for an evaluation window (%s); the "
                   "wrapper is restarted by the watchdog when the window ends" % ",".join(left))
        threading.Thread(target=booker, daemon=True).start()
        t_end = time.time() + a.max_window_h * 3600.0
        ok = True
        for t in left:
            log("task %s starts" % t)
            try:
                good = TASKS[t](ctx, t_end)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                log("task %s raised %s: %s" % (t, type(e).__name__, str(e)[:300]))
                good = False
            log("task %s: %s" % (t, "DONE" if good else "NOT DONE"))
            ok = ok and good
            if os.path.exists(EVAL_HALT):
                log("EVAL_HALT.txt exists: no further task")
                break
            if pause_state() != "ours":
                break
        return 0 if ok else 6
    finally:
        stop.set()
        if entered:
            wait_no_eval_vm(ctx)
            if training_pids() == []:
                book(" (end)")
                train_note("evaluation window of eval_runner.py ended; training resumes")
        remove_pause()
        try:
            os.remove(PIDFILE)
        except OSError:
            pass
        log("window ended")


def cmd_start(a):
    import study_watchdog as wd
    if other_runner_alive():
        print("another eval_runner.py is running: refused")
        return 2
    s = stamp()
    pid = wd.start([wd.PY, "-B", os.path.abspath(__file__), "window", "--tasks", a.tasks,
                    "--max-wait-h", str(a.max_wait_h), "--max-window-h", str(a.max_window_h)], wd.WINBIN,
                   os.path.join(LOGS, "eval_runner_%s.log" % s), os.path.join(LOGS, "eval_runner_%s.err" % s),
                   os.path.join(LOGS, "eval_runner_start.pid"))
    print("eval_runner window started, pid %d, log orchestrator/logs/eval_runner_%s.log" % (pid, s))
    return 0


def cmd_status(a):
    ctx = Q.Ctx()
    done, verdict, job = smoke_state(ctx)
    print("smoke: job %s, pair done %s, verdict %s" % (job, done, verdict))
    print("wiseft: seeds without a recorded model: %s" % wiseft_left(ctx))
    print("training: unresolved Google Cloud pushes %s; training processes %s; Google Cloud runs verified %d of %d"
          % (Q.training_queue_active(ctx), training_pids(), gcp_study_runs_verified(ctx), GCP_STUDY_RUNS))
    print("pause file: %s; EVAL_HALT: %s; runner alive: %s; other open evaluation jobs: %s"
          % (pause_state(), os.path.exists(EVAL_HALT), other_runner_alive(), other_open_eval_jobs(ctx)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("status", "start", "window"))
    ap.add_argument("--tasks", default="smoke,wiseft")
    ap.add_argument("--max-wait-h", type=float, default=6.0)
    ap.add_argument("--max-window-h", type=float, default=2.5)
    a = ap.parse_args()
    return {"status": cmd_status, "start": cmd_start, "window": cmd_window}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
