#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_loop.py -- after the LAST Google Cloud training run: launches the E2 batches of eval_queue.py one after another,
unattended, until nothing is available.

Not a registered program and not a launch-deciding file.  It decides nothing about WHAT is evaluated, in which order,
on which VM type or for how much money: every batch, refusal, money check (cost_guard.py through the registered
run_job.sh) and blindness rule is eval_queue.py's, called exactly as a person would type it:
    eval_queue.py launch --execute --skip-process-check --provisioning auto
It adds only what a person at the keyboard would do:
  * wait until the conditions below hold; call the launcher again when an attempt has ended; pause after an attempt
    without capacity; stop when the launcher stops for a human (orchestrator/EVAL_HALT.txt);
  * after a restart of this PC while a VM was being followed (a push row without an end row): follow that VM again
    with the registered `run_job.sh --watch-only` and write the attempt's end row the way eval_queue.py writes it;
  * when a VM ended WITHOUT writing its status (time limit, hard preemption, lost VM: its status object still says
    "running"): take the outcome that run_job.sh wrote in gcp_kit/ledger.csv (preempted / timeout / unknown) and write
    it as the attempt's end row, so that the launcher collects the attempt and applies its own rules (a time-out
    without a new pair stops for a human; at most two attempts with a VM per batch).  Any other status it does not
    know stops for a human.  (Left alone, the launcher would relaunch such an attempt again and again.)
  * use the extra European zones under the rules of more_zones.py (asked before every launch), and book the price
    differences when the training wrapper -- which books them while it runs -- is not alive.

It acts only while ALL of these hold:
  * orchestrator/EVAL_LOOP_ON.txt exists (a person switches the loop on with that file and off by deleting it);
  * orchestrator/EVAL_HALT.txt does not exist;
  * all 36 Google Cloud training runs of the study are verified and the training queue has no unresolved Google Cloud
    push.  The queue then starts no further Google Cloud VM: what is left for it is the cross-venue training on
    Kaggle, which is why the launcher is called with --skip-process-check (its other refusals stay: an unresolved
    Google Cloud push, a training VM, the VM limit);
  * the smoke test of the E2 job has its PASS verdict;
  * no evaluation window (eval_runner.py) is running and its pause file does not exist.

  python -B orchestrator/tools/eval_loop.py status
  python -B orchestrator/tools/eval_loop.py run [--max-h 12] [--idle-min 10]

`run` is started by the watchdog (study_watchdog.py) when it is not running; it ends at once, with one line, when the
conditions do not hold.  While nothing is available (pairs wait for A0's lists or for models) it looks again every
--idle-min minutes.  Exit: 0 conditions not met / time over; 6 stopped for a person (see the log); 2 refused.
"""
import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
import threading
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import eval_runner as R     # noqa: E402

Q, mz, log = R.Q, R.mz, R.log
MARKER = os.path.join(R.ORCH, "EVAL_LOOP_ON.txt")
PIDFILE = os.path.join(R.LOGS, "eval_loop.pid")     # information only: who is alive is read from the process list
BY = "orchestrator/tools/eval_loop.py"
LAUNCH = ["launch", "--execute", "--skip-process-check", "--provisioning", "auto"]
STANDARD_FLAG = os.path.join(R.ORCH, "EVAL_STANDARD_ON.txt")   # while this file exists the launcher is called with
#                                 --provisioning standard (a person's choice after repeated Spot preemptions); deleting
#                                 the file gives the launcher its own choice back ("auto")


def provisioning_now():
    return "standard" if os.path.exists(STANDARD_FLAG) else "auto"


def launch_argv():
    return LAUNCH[:-1] + [provisioning_now()]
MAX_REFUSALS = 6            # launcher or plan calls in a row that started nothing: then a person looks
REFUSAL_PAUSE_S = 300
STOCKOUT_PAUSE_S = (180, 600)   # after an attempt without capacity: 3 minutes for the first ten in a row, then 10
FRESH_PUSH_S = 1200         # a push row younger than this without a launch row may still be on its way to a VM
KNOWN_END = tuple(Q.VM_STATUSES) + ("no_vm", "no_vm_stockout", "guard_refused")
LOST_VM = ("preempted", "timeout", "unknown")       # what run_job.sh writes for a VM that did not report its end


def procs():
    """[(pid, command line)] of every process; None if the list cannot be read."""
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                           creationflags=0x08000000)
    except Exception:  # noqa: BLE001
        return None
    if p.returncode != 0:
        return None
    out = []
    for l in p.stdout.splitlines():
        a, _t, b = l.partition("\t")
        if a.strip().isdigit() and b.strip():
            out.append((int(a), b))
    return out


def alive(ps, *needles):
    """Other processes (not this one, not its parent) whose command line holds every needle; None if unreadable."""
    if ps is None:
        return None
    me = (os.getpid(), os.getppid())
    return [pid for pid, c in ps if pid not in me and all(n in c for n in needles)]


def loop_alive(ps):
    return alive(ps, "eval_loop.py", " run")


def window_alive(ps):
    return alive(ps, "eval_runner.py")


def wrapper_alive(ps=None):
    r = alive(procs() if ps is None else ps, "run_with_capacity_retry")
    return None if r is None else bool(r)


def book(tag=""):
    """Price differences of attempts in extra zones.  The training wrapper books them while it runs (also those of
    evaluation attempts), so this program books only when the wrapper is known to be gone (more_zones.py also lets
    only one program book at a time).  A row left waiting keeps the extra zones off, never the reverse."""
    if wrapper_alive() is False:
        R.book(tag, quiet=True)


def not_ready(ctx, ps):
    """Reasons why the loop must not act now ([] = go)."""
    why = []
    if not os.path.exists(MARKER):
        why.append("orchestrator/EVAL_LOOP_ON.txt does not exist")
    if os.path.exists(R.EVAL_HALT):
        why.append("orchestrator/EVAL_HALT.txt exists")
    n = R.gcp_study_runs_verified(ctx)
    if n < R.GCP_STUDY_RUNS:
        why.append("%d of %d Google Cloud training runs verified" % (n, R.GCP_STUDY_RUNS))
    act = Q.training_queue_active(ctx)
    if act:
        why.append("the training queue has unresolved Google Cloud push(es): %s" % act)
    if R.smoke_state(ctx)[1] != "PASS":
        why.append("the smoke test of the E2 job has no PASS verdict")
    w = window_alive(ps)
    if w is None:
        why.append("the process list cannot be read")
    elif w or R.pause_state() == "ours":
        why.append("an evaluation window (eval_runner.py) is running or its pause file exists")
    return why


def launcher_args():
    """The launcher's options for `launch --execute --skip-process-check --provisioning auto` (its defaults)."""
    return argparse.Namespace(cmd="launch", reason=None, smoke_a0=False, execute=True, max_batch_hours=13.0,
                              provisioning=provisioning_now(), gpu_quota=1, settings_override=None, deviation=None,
                              skip_gcloud=False, skip_process_check=True, no_p3_reserve=False, job=None, attempt=None,
                              download_sealed=False, session=None, pairs=None, root=Q.DEFAULT_ROOT)


def cost_rows(ctx, job, att, event):
    """The rows of gcp_kit/ledger.csv of this attempt with this event."""
    if not os.path.exists(ctx.gcp_ledger):
        return []
    with open(ctx.gcp_ledger, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("event") == event and r.get("job_id") == job
                and str(r.get("attempt")) == str(att)]


def cost_end_outcome(ctx, job, att):
    rows = cost_rows(ctx, job, att, "end")
    return (rows[-1].get("outcome") or "").strip() if rows else None


def halt(ctx, reason):
    Q.halt(ctx, "%s (%s)" % (reason, BY))
    log("STOPPED FOR A PERSON: %s" % reason)
    return False


def settle_status(ctx, job, att, s):
    """The status to act on after an attempt's end row; None after a halt.  See the module text ("WITHOUT writing its
    status")."""
    if s in KNOWN_END:
        return s
    oc = cost_end_outcome(ctx, job, att)
    if oc in LOST_VM:
        Q.append_eval(ctx, "e2_model_attempt_end", job=job, attempt=att, rc=None, status=oc, tail="", written_by=BY,
                      note="the VM's status object says %r: the VM ended without writing its status; outcome taken "
                           "from the end row of gcp_kit/ledger.csv (run_job.sh)" % s)
        log("%s attempt %s: status object %r, run_job.sh recorded '%s': end row corrected" % (job, att, s, oc))
        return oc
    halt(ctx, "%s attempt %s ended with status %r and gcp_kit/ledger.csv says %r: not a case this program handles"
         % (job, att, s, oc))
    return None


def status_object(ctx, job, att):
    """True / False: the bucket has a status object of this attempt; None if it could not be found out."""
    try:
        rc, out = Q.run(Q.gcloud_argv(ctx, "storage", "ls", "gs://%s/jobs/%s/status/attempt-%d.txt"
                                      % (Q.bucket(ctx), job, int(att))), timeout=180)
    except Exception:  # noqa: BLE001
        return None
    if rc == 0:
        return True
    return False if ("matched no objects" in out or "No URLs matched" in out) else None


def push_age_s(ctx, job, att):
    rows = [r for r in Q.read_jsonl(ctx.eval_ledger) if r.get("event") == "e2_model_push" and r.get("job") == job
            and int(r.get("attempt", -1)) == int(att)]
    try:
        t = dt.datetime.strptime(rows[-1]["time_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except (IndexError, KeyError, TypeError, ValueError):
        return 0.0                                          # unknown age: treated as fresh (wait)
    return (dt.datetime.now(dt.timezone.utc) - t).total_seconds()


def finish_watch(ctx, job, att):
    """A push row without an end row: this PC stopped following the VM (restart, sleep, closed window).  Follow it
    again and write the end row the way eval_queue.cmd_launch does.  True = done; None = not now (try again later);
    False = stopped for a person."""
    vms = Q.list_p6_vms(ctx)
    ps = procs()
    if vms is None or ps is None:
        log("%s attempt %d has no end row, and the VM list or the process list cannot be read: later" % (job, att))
        return None
    name = "p6-%s-a%d" % (job, att)
    if alive(ps, "run_job.sh", "--job %s " % job):
        log("%s attempt %d: a run_job.sh of this job is alive (someone follows or launches it): later" % (job, att))
        return None
    if not cost_rows(ctx, job, att, "launch"):
        # no launch row: closed as "no VM" only when nothing at all shows that a VM was created
        if any(n == name for n, _j in vms):
            return halt(ctx, "%s attempt %d: VM %s exists without a launch row in gcp_kit/ledger.csv" % (job, att, name))
        if push_age_s(ctx, job, att) < FRESH_PUSH_S:
            log("%s attempt %d: push row younger than %d minutes and no launch row yet: later" % (job, att, FRESH_PUSH_S // 60))
            return None
        so = status_object(ctx, job, att)
        if so is None:
            log("%s attempt %d: the bucket could not be asked for a status object: later" % (job, att))
            return None
        if so or os.path.exists(os.path.join(ctx.kit, ".run", name + ".start")):
            return halt(ctx, "%s attempt %d: a VM was created (status object: %s; state file gcp_kit/.run/%s.start: %s) "
                             "but gcp_kit/ledger.csv has no launch row: its cost is not counted, a person must book it"
                        % (job, att, so, name, os.path.exists(os.path.join(ctx.kit, ".run", name + ".start"))))
        Q.append_eval(ctx, "e2_model_attempt_end", job=job, attempt=att, rc=None, status="no_vm", tail="", written_by=BY,
                      note="push row without an end row after a restart; no launch row, no VM, no status object, no "
                           "state file of this attempt")
        log("%s attempt %d: nothing shows a VM of it: closed as an attempt without a VM" % (job, att))
        return True
    out, rc = "", None
    if not cost_rows(ctx, job, att, "end"):
        log("%s attempt %d was launched and has no end row: following the VM again (run_job.sh --watch-only)" % (job, att))
        rc, out = Q.run(["bash", "run_job.sh", "--job", job, "--attempt", str(att), "--watch-only"], cwd=ctx.kit,
                        env=dict(os.environ))
        if not cost_rows(ctx, job, att, "end"):
            return halt(ctx, "%s attempt %d: run_job.sh --watch-only (rc=%s) wrote no end row in gcp_kit/ledger.csv"
                        % (job, att, rc))
    status = Q.attempt_outcome(True, Q.gcp_status(ctx, job, att), out)
    for _ in range(3):                      # "unknown" is also what a bucket that cannot be read gives: ask again
        if status != "unknown":
            break
        time.sleep(60)
        status = Q.attempt_outcome(True, Q.gcp_status(ctx, job, att), out)
    note = "end row written after a restart of the PC (the launcher that followed this VM was gone)"
    if status not in Q.VM_STATUSES:
        oc = cost_end_outcome(ctx, job, att)
        if oc not in LOST_VM:
            return halt(ctx, "%s attempt %d: status object %r and gcp_kit/ledger.csv outcome %r: not a case this "
                             "program handles" % (job, att, status, oc))
        note += "; the VM's status object says %r, outcome taken from the end row of gcp_kit/ledger.csv" % status
        status = oc
    Q.append_eval(ctx, "e2_model_attempt_end", job=job, attempt=att, rc=rc, status=status,
                  tail="\n".join(out.splitlines()[-12:])[-600:], written_by=BY, note=note)
    log("%s attempt %d: end row written, status '%s'" % (job, att, status))
    return True


def last_end(ctx, job, att):
    rows = [r for r in R.end_rows(ctx, "e2_model_attempt_end", "e2m-") if r.get("job") == job
            and str(r.get("attempt")) == str(att)]
    return rows[-1] if rows else None


def n_rows(ctx, event):
    return len([r for r in Q.read_jsonl(ctx.eval_ledger) if r.get("event") == event])


def cmd_run(a):
    ctx = Q.Ctx()
    ps = procs()
    la = loop_alive(ps)
    if la is None or la:
        print("[%s] another eval_loop.py is running, or the process list cannot be read: refused" % R.utc())
        return 2
    why = not_ready(ctx, ps)
    if why:
        print("[%s] not acting: %s" % (R.utc(), "; ".join(why)))
        return 0
    with open(PIDFILE, "w", encoding="ascii") as f:
        f.write("%d\n" % os.getpid())
    stop = threading.Event()

    def booker():
        while not stop.wait(60):
            book()
    threading.Thread(target=booker, daemon=True).start()
    t_end = time.time() + a.max_h * 3600.0
    refusals = stockouts = waits = 0
    told_idle = None
    log("loop started (conditions hold); launcher call: eval_queue.py %s" % " ".join(launch_argv()))

    def refused(what):
        """Counts a call that started nothing; True = the cap is reached and the loop stops for a person."""
        nonlocal refusals
        refusals += 1
        log("%s (%d in a row)" % (what, refusals))
        if os.path.exists(R.EVAL_HALT):
            return True
        if refusals >= MAX_REFUSALS:
            halt(ctx, "%d calls in a row started nothing; the last: %s" % (refusals, what))
            return True
        time.sleep(REFUSAL_PAUSE_S)
        return False
    try:
        while time.time() < t_end:
            why = not_ready(ctx, procs())
            if why:
                log("conditions no longer hold: %s" % "; ".join(why))
                return 6 if os.path.exists(R.EVAL_HALT) else 0
            if Q.kind_in_force() != Q.JOB_KIND:              # read at start only (eval_queue.py, Section 13 switch)
                log("the E2 job in force is now %s (this process started with %s): ending, the watchdog starts the "
                    "loop again with it" % (Q.kind_in_force(), Q.JOB_KIND))
                return 0
            try:
                res = Q.plan_next(ctx, launcher_args())
            except (Exception, SystemExit) as e:  # noqa: BLE001
                if refused("the plan could not be made (%s: %s)" % (type(e).__name__, str(e)[:200])):
                    return 6
                continue
            act = res["action"]
            if not act:
                note = "; ".join(res["notes"]) or "nothing to do"
                if note != told_idle:
                    log("nothing to launch now: %s" % note)
                    told_idle = note
                refusals = 0
                stop.wait(a.idle_min * 60.0)
                continue
            told_idle = None
            kind, job, att = act["kind"], act["job"], act["attempt"]
            if kind == "watch":
                r = finish_watch(ctx, job, att)
                if r is False:
                    return 6
                if r is None:
                    waits += 1
                    if waits % 12 == 0:
                        log("still waiting to close %s attempt %s (%d tries)" % (job, att, waits))
                    time.sleep(REFUSAL_PAUSE_S)
                else:
                    waits = 0
                continue
            if kind == "relaunch":                           # never on top of an attempt whose end is not understood
                prev = last_end(ctx, job, int(att) - 1)
                if prev is not None and prev.get("status") not in KNOWN_END:
                    if settle_status(ctx, job, int(att) - 1, prev.get("status")) is None:
                        return 6
                    continue
            if kind in ("new", "relaunch"):
                if Q.list_p6_vms(ctx) is None:               # no network: not the launcher's refusal to count
                    waits += 1
                    if waits % 12 == 1:
                        log("the VM list cannot be read (network?): waiting")
                    time.sleep(REFUSAL_PAUSE_S)
                    continue
                waits = 0
                book()
                try:
                    how = mz.apply_env(os.environ)
                    log("zones for the next attempt: %s" % (how,))
                except (Exception, SystemExit) as e:  # noqa: BLE001
                    os.environ.pop("P6_SETTINGS", None)
                    log("extra zones not used (%r): registered zones only" % (e,))
            n0, c0 = n_rows(ctx, "e2_model_attempt_end"), n_rows(ctx, "e2_model_collected")
            try:
                rc = Q.main(launch_argv())
            except (Exception, SystemExit) as e:  # noqa: BLE001
                rc = "%s: %s" % (type(e).__name__, str(e)[:200])
            book()
            if os.path.exists(R.EVAL_HALT):
                log("the launcher stopped for a person (%s %s)" % (job, act.get("why") or ""))
                return 6
            if kind == "halt":
                halt(ctx, "the launcher planned a halt for %s but wrote no EVAL_HALT.txt (rc=%s)" % (job, rc))
                return 6
            if kind == "collect":
                if rc != 0 or n_rows(ctx, "e2_model_collected") == c0:
                    halt(ctx, "collect of %s attempt %s did not complete (rc=%s)" % (job, att, rc))
                    return 6
                refusals = 0
                continue
            ends = R.end_rows(ctx, "e2_model_attempt_end", "e2m-")
            if n_rows(ctx, "e2_model_attempt_end") == n0:      # refused before any attempt (a clash, a failed step)
                if refused("the launcher started no attempt (rc=%s)" % (rc,)):
                    return 6
                continue
            refusals = 0
            e_job, e_att, s = ends[-1].get("job"), ends[-1].get("attempt"), ends[-1].get("status")
            log("%s attempt %s ended '%s' (launcher rc=%s)" % (e_job, e_att, s, rc))
            s = settle_status(ctx, e_job, e_att, s)
            if s is None:
                return 6
            if s == "no_vm_stockout":
                stockouts += 1
                time.sleep(STOCKOUT_PAUSE_S[0] if stockouts <= 10 else STOCKOUT_PAUSE_S[1])
            else:
                stockouts = 0
        log("time over (--max-h %.1f): ending; the watchdog starts the loop again" % a.max_h)
        return 0
    finally:
        stop.set()
        book(" (end)")
        try:
            os.remove(PIDFILE)
        except OSError:
            pass
        log("loop ended")


def cmd_status(a):
    ctx = Q.Ctx()
    ps = procs()
    why = not_ready(ctx, ps)
    print("loop alive: %s; window alive: %s; wrapper alive: %s" % (loop_alive(ps), window_alive(ps), wrapper_alive(ps)))
    print("conditions: %s" % ("all hold" if not why else "; ".join(why)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("status", "run"))
    ap.add_argument("--max-h", type=float, default=12.0)
    ap.add_argument("--idle-min", type=float, default=10.0)
    a = ap.parse_args(argv)
    return {"status": cmd_status, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
