# -*- coding: utf-8 -*-
"""
run_with_capacity_retry.py -- runs `p6_queue.py run --execute` and handles ONE situation the queue does not: Google
Cloud has no NVIDIA L4 capacity in any zone, so run_job.sh ends without creating a VM.  As soon as the queue's
ledger shows such an attempt end (stockout message in the tail, and no launch row for that job/attempt in
gcp_kit/ledger.csv), this wrapper stops the queue (before it tries to download outputs that cannot exist), closes the
attempt in the append-only ledger with a 'failed' row ("no VM was created") and the failures_reset row that the
preregistered reset rule allows (cause "infrastructure", written reason), waits, and starts the queue again.
It also retries (up to --max-transient times in a row) when the queue exits with an error before writing any
ledger entry, e.g. a gcloud call that timed out while the queue was still deciding what to launch: nothing was
pushed or created in that case.
One halt is also handled: the pilot E1 job (launched by the queue on a Spot VM) halts the queue when its output is
missing; if no VM of that job was ever created (no launch row, no status object), the wrapper records an
infrastructure failures_reset, archives HALT.txt with the reason (HALT_resolved_<time>_pilot_e1_no_vm.txt) and retries.
Every other outcome (DONE, a real failure, any other halt) is left exactly to the queue and, for halts, to a human.
Not a launch-deciding file: it only runs the registered queue and appends to its ledger.  On this Windows PC start it from orchestrator/tools/winbin (bash.exe/gcloud.exe launchers;
NoDefaultCurrentDirectoryInExePath unset) so that the queue's `bash` is Git bash, not System32's WSL bash:
    python -B ../run_with_capacity_retry.py [--pause-min 15] [--max-cycles 300]
"""
import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "orchestrator"))
import p6_queue as q  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import more_zones as mz  # noqa: E402

STOCKOUT = "ninguna zona tiene tarjetas libres"
HALT = os.path.join(ROOT, "orchestrator", "HALT.txt")
GLEDGER = os.path.join(ROOT, "gcp_kit", "ledger.csv")
BY = "orchestrator/tools/run_with_capacity_retry.py (coordinator)"


def utc():
    return dt.datetime.utcnow().strftime("%Y-%m-%d %H:%MZ")


def launched(job, attempt):
    if not os.path.exists(GLEDGER):
        return False
    with open(GLEDGER, encoding="utf-8") as f:
        return any(r.get("event") == "launch" and r.get("job_id") == job and str(r.get("attempt")) == str(attempt)
                   for r in csv.DictReader(f))


PILOT_JOB = "pilot-e1-ws2s"           # p6_queue.run_pilot_e1 on Google Cloud: run_job.sh with the default (Spot) VM


def pilot_no_vm():
    """True only if the halt is the pilot E1's and no VM of the pilot job was ever created: no launch row in
    gcp_kit/ledger.csv and no status object in the bucket (run_job.sh writes status/attempt-N.txt for every VM)."""
    if not os.path.exists(HALT) or "pilot E1 not usable" not in open(HALT, encoding="utf-8").read():
        return False
    with open(GLEDGER, encoding="utf-8") as f:
        if any(r.get("job_id") == PILOT_JOB for r in csv.DictReader(f)):
            return False
    for _ in range(3):                     # a listing that times out is retried; if it never answers, a human decides
        try:
            rc, out = q.gsutil("ls", "gs://%s/jobs/%s/status/" % (q.bucket(), PILOT_JOB), timeout=180)
        except Exception:  # noqa: BLE001
            time.sleep(30)
            continue
        if rc == 0 and out.strip():
            return False                   # a status object exists: a VM ran
        if rc == 0 or "matched no objects" in out or "One or more URLs matched no objects" in out:
            return True
        time.sleep(30)                     # any other error: try again
    return False


def resolve_pilot_no_vm(pause_min):
    """The registered queue launches the pilot E1 job once per run and halts when its output is missing.  When no VM
    was created (no L4 capacity in any zone), record an infrastructure failures_reset, archive HALT.txt with the
    reason and retry after a pause.  Any other halt is left to a human."""
    reason = ("pilot E1 (%s): no VM was created (no launch row in gcp_kit/ledger.csv, no status object in the "
              "bucket); Google Cloud reported ZONE_RESOURCE_POOL_EXHAUSTED for p6-pilot-e1-ws2s-a1 in its audit log at "
              "the first occurrence (2026-12-06 18:07Z). Not a numerical or training outcome." % PILOT_JOB)
    q.ledger_append("failures_reset", job="pilot_e1", cause="infrastructure", reason=reason, by=BY)
    dst = os.path.join(ROOT, "orchestrator", "HALT_resolved_%s_pilot_e1_no_vm.txt" % dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"))
    with open(HALT, encoding="utf-8") as f:
        txt = f.read()
    with open(dst, "w", encoding="utf-8") as f:
        f.write(txt.rstrip("\n") + "\nRESOLVED by %s: %s\n" % (BY, reason))
    os.remove(HALT)
    print("[%s] pilot E1 found no capacity (no VM created): reset recorded, HALT archived; retry in %.0f min"
          % (utc(), pause_min), flush=True)
    time.sleep(pause_min * 60)


FLAG_NAME = "RESUME_GATE_PASS_shared.json"
PARKED_DIR = "gate/parked_2026-12-06_standard_vms"
FLAG_MD5 = "knKJQVU5LNNp89qJ2BL6eg=="       # the resume-gate PASS record, moved unchanged on 2026-12-06
KEEP_SPOT_STOCKOUTS = 6                       # a job with Spot progress waits this many stockouts before standard


def _md5(uri):
    rc, out = q.gsutil("ls", "-L", uri, timeout=180)
    if rc != 0:
        return None
    for line in out.splitlines():
        if "Hash (MD5)" in line:
            return line.split(":", 1)[1].strip()
    return None


def spot_enabled():
    return _md5("gs://%s/gate/%s" % (q.bucket(), FLAG_NAME)) == FLAG_MD5


def set_spot(enable, job, why):
    """The registered queue picks Spot only while the runtime flag gate/RESUME_GATE_PASS_shared.json exists
    (p6_queue.run_training).  Enable = copy the parked, unchanged record back; disable = remove the flag (the parked
    copy stays).  Every change is noted in the ledger."""
    b = q.bucket()
    flag, parked = "gs://%s/gate/%s" % (b, FLAG_NAME), "gs://%s/%s/%s" % (b, PARKED_DIR, FLAG_NAME)
    if _md5(parked) != FLAG_MD5:
        print("[%s] parked flag missing or changed: provisioning left as it is" % utc(), flush=True)
        return False
    if enable:
        rc, out = q.gsutil("cp", parked, flag, timeout=300)
        ok = rc == 0 and _md5(flag) == FLAG_MD5
    else:
        rc, out = q.gsutil("rm", flag, timeout=300)
        ok = rc == 0 or "matched no objects" in out
    if ok:
        q.ledger_append("note", job=job, by=BY, note="provisioning for the next attempt: %s (%s). Mechanism: the "
                        "runtime flag gate/%s %s (osf_registration/DEVIATIONS_LOG.md, 2026-12-06)."
                        % ("Spot" if enable else "standard", why, FLAG_NAME,
                           "restored unchanged from %s" % PARKED_DIR if enable else "removed; parked copy kept"))
        print("[%s] next attempt of %s on %s VMs (%s)" % (utc(), job, "Spot" if enable else "standard", why), flush=True)
    return ok


MIN_SPOT_PROGRESS_G = 1220      # about a quarter of the 4,882 micro-batches: less progress is not worth keeping on Spot


def spot_progress(job):
    """True if a Spot VM of this job was launched AND its newest checkpoint holds at least MIN_SPOT_PROGRESS_G
    micro-batches; with less, restarting on a standard VM (from the released weights) loses little."""
    with open(GLEDGER, encoding="utf-8") as f:
        if not any(r.get("event") == "launch" and r.get("job_id") == job and r.get("provisioning") == "spot"
                   for r in csv.DictReader(f)):
            return False
    rc, out = q.gsutil("ls", "gs://%s/jobs/%s/ckpt/" % (q.bucket(), job), timeout=180)
    gs = [int(m) for m in __import__("re").findall(r"p6_g0*(\d+)\.ckpt\b", out)] if rc == 0 else []
    return bool(gs) and max(gs) >= MIN_SPOT_PROGRESS_G


def vm_never_started(job, att):
    """A VM was created for this attempt (launch row) but the attempt ended neither 'done' nor 'preempted' in its
    status object (missing, or still 'running'/'starting'), no VM of the job exists any more, and the job has no final
    record: Compute Engine removed the VM before its scripts could record the end (seen 2026-12-06: Spot VM preempted
    0.4 s after creation, no status object; 2026-12-07: Spot VM preempted 2 min after creation, status left unfinished).
    The job's checkpoints, if any, are intact; the next Spot attempt resumes them."""
    if not launched(job, att):
        return False
    b = q.bucket()
    rc, out = q.gsutil("cat", "gs://%s/jobs/%s/status/attempt-%d.txt" % (b, job, att), timeout=180)
    if rc == 0:
        if out.strip().split()[:1] in (["done"], ["preempted"]):
            return False                               # a normal end: the queue handles it
    elif not ("matched no objects" in out or "One or more URLs matched no objects" in out
              or "No URLs matched" in out):
        return False                                   # listing error: leave it to the queue / a human
    rc2, out2 = q.gsutil("ls", "gs://%s/jobs/%s/ckpt/final/FINAL.json" % (b, job), timeout=180)
    if rc2 == 0 and out2.strip():
        return False                                   # a final record exists: let the queue download it
    return q.gcp_vm_alive(job) is False


def close_never_started(job, att):
    with open(GLEDGER, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t0 = next((r["time_utc"] for r in rows
               if r.get("event") == "launch" and r.get("job_id") == job and str(r.get("attempt")) == str(att)), None)
    if any(r.get("event") == "end" and r.get("job_id") == job and str(r.get("attempt")) == str(att) for r in rows):
        t0 = None                                       # run_job.sh already closed it in cost_guard's ledger
    hours = 0.05
    if t0:
        try:                                            # conservative: count all the time since creation
            hours = max(0.01, (dt.datetime.utcnow() - dt.datetime.strptime(t0, "%Y-%m-%dT%H:%M:%SZ")).total_seconds() / 3600)
        except ValueError:
            pass
    if t0: subprocess.run([sys.executable, "-B", os.path.join(ROOT, "gcp_kit", "cost_guard.py"), "end", "--job-id", job,
                    "--attempt", str(att), "--hours", "%.2f" % hours, "--outcome", "unknown", "--note",
                    "VM removed before start-up (no status object); hours counted from creation to now (upper bound); "
                    "closed by %s" % BY], cwd=os.path.join(ROOT, "gcp_kit"), capture_output=True, text=True)
    q.ledger_append("failed", job=job, attempt=att, venue="gcp-l4x1-shared",
                    reasons=["VM removed by Compute Engine before its scripts recorded the end (status neither done nor "
                             "preempted, no VM left, no final record); the job's checkpoints are kept"], by=BY)
    q.ledger_append("failures_reset", job=job, cause="infrastructure",
                    reason="Attempt %d: the VM ended without a recorded end (status neither done nor preempted; no VM "
                           "of the job exists; no final record); not a training outcome." % att, by=BY)


def resolve_download_halt(pause_min):
    """HALT 'download of <job> failed three times' after an attempt whose VM ended without a recorded end (see
    vm_never_started): record the attempt as lost (infrastructure), archive HALT.txt with the reason, retry."""
    if not os.path.exists(HALT):
        return False
    txt = open(HALT, encoding="utf-8").read()
    if "download of " not in txt or "failed three times" not in txt:
        return False
    job = txt.split("download of ", 1)[1].split(" ", 1)[0]
    pushes = [r for r in q.ledger() if r.get("event") == "push" and r.get("job") == job]
    if not pushes:
        return False
    att = int(pushes[-1].get("attempt") or 0)
    if not vm_never_started(job, att):
        return False
    close_never_started(job, att)
    dst = os.path.join(ROOT, "orchestrator", "HALT_resolved_%s_%s_a%d_end_not_recorded.txt"
                       % (dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"), job, att))
    with open(dst, "w", encoding="utf-8") as f:
        f.write(txt.rstrip("\n") + "\nRESOLVED by %s: attempt %d's VM ended without a recorded end (status neither "
                "done nor preempted, no VM left, no final record); recorded as lost; the next attempt resumes the "
                "checkpoints.\n" % (BY, att))
    os.remove(HALT)
    print("[%s] %s attempt %d: VM ended without a recorded end; HALT resolved; retry in %.0f min"
          % (utc(), job, att, pause_min), flush=True)
    time.sleep(pause_min * 60)
    return True


ZONES_STATE = [None]


def zones_step():
    """More zones when the registered ones have no capacity (orchestrator/tools/more_zones.py; osf_registration/
    DEVIATIONS_LOG.md, 2026-12-09).  Before every start of the queue: book the price difference of ended attempts that
    ran in an extra region (cost_guard.py manual), then set or remove P6_SETTINGS for the queue started next.  A
    problem here never stops the queue: on any doubt the registered zones are used."""
    zones_book()
    try:
        use, why = mz.apply_env()            # refuses while any surcharge row is still waiting to be booked
    except Exception as e:  # noqa: BLE001
        os.environ.pop("P6_SETTINGS", None)
        use, why = False, "decision failed: %r" % (e,)
    if ZONES_STATE[0] != (use, why.split(" (")[0]):
        what = "registered, then extra European zones" if use else "registered only"
        print("[%s] zones for the next attempts: %s -- %s" % (utc(), what, why), flush=True)
        try:      # a ledger note at every wrapper start and at every change (the queue ignores notes)
            q.ledger_append("note", job="(all)", by=BY, note="zones for the next attempts: %s (%s). Mechanism: "
                            "P6_SETTINGS and orchestrator/tools/more_zones.py (osf_registration/DEVIATIONS_LOG.md, "
                            "2026-12-09)." % (what, why))
        except Exception as e:  # noqa: BLE001
            print("[%s] more_zones: ledger note skipped: %r" % (utc(), e), flush=True)
        ZONES_STATE[0] = (use, why.split(" (")[0])
    return use


def zones_book():
    """Books the price difference of attempts that run or ran in an extra region (more_zones.book_surcharges: a bound
    at launch, a settle at the end).  Cheap when nothing is waiting; never raises."""
    try:
        mz.book_surcharges(log=lambda m: print("[%s] %s" % (utc(), m), flush=True))
    except Exception as e:  # noqa: BLE001
        print("[%s] more_zones: surcharge step skipped: %r" % (utc(), e), flush=True)


CREATE_FAIL = "no se pudo crear la VM"      # run_job.sh: a create call failed with something other than a stockout


def close_create_error(job, att, tail):
    """With the extra zones in use, a VM creation that fails for a reason other than a stockout (and creates no VM)
    turns the extra zones off instead of halting the study: the attempt is closed like one that found no capacity,
    orchestrator/MORE_ZONES_OFF.txt is written with the error, and the next attempt uses the registered zones only.
    The same error with the registered zones alone is left to the queue, as before."""
    with open(mz.OFF, "w", encoding="utf-8") as f:
        f.write("Written by %s at %s: VM creation failed for %s attempt %d while the extra zones were in use "
                "(no VM was created). Tail of run_job.sh:\n%s\nDelete this file only after a person has read the error.\n"
                % (BY, utc(), job, att, tail))
    q.ledger_append("failed", job=job, attempt=att, venue="gcp-l4x1-shared",
                    reasons=["VM creation failed while the extra zones were in use (not a stockout): no VM was created"],
                    by=BY)
    q.ledger_append("failures_reset", job=job, cause="infrastructure",
                    reason="Attempt %d: run_job.sh could not create the VM ('%s') while the extra zones of "
                           "more_zones.json were in use; no VM was created; the extra zones are switched off "
                           "(orchestrator/MORE_ZONES_OFF.txt); not a training outcome." % (att, CREATE_FAIL), by=BY)


def kill_tree(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()
    try:
        p.wait(timeout=60)
    except Exception:  # noqa: BLE001
        pass


def main():
    try:
        return _main()
    finally:
        zones_book()          # nothing is left unbooked when the wrapper ends, whatever the reason


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause-min", type=float, default=5)   # 15 until 2026-12-06; a stockout costs nothing
    ap.add_argument("--max-cycles", type=int, default=300)
    ap.add_argument("--max-transient", type=int, default=12)
    ap.add_argument("--no-alternate", dest="alternate", action="store_false",
                    help="do not switch between standard and Spot VMs on stockouts")
    a = ap.parse_args()
    transient = 0
    try:      # a runtime flag that is not the parked record (e.g. left by a smoke run that died before putting the
        #       state back) is removed: standard VMs until this wrapper restores the parked record itself
        m = _md5("gs://%s/gate/%s" % (q.bucket(), FLAG_NAME))
        if m is not None and m != FLAG_MD5:
            rc, out = q.gsutil("rm", "gs://%s/gate/%s" % (q.bucket(), FLAG_NAME), timeout=300)
            print("[%s] runtime flag gate/%s was not the parked record (MD5 %s): removed (rc=%s)"
                  % (utc(), FLAG_NAME, m, rc), flush=True)
            q.ledger_append("note", job="(all)", by=BY, note="runtime flag gate/%s held a record that is not the "
                            "parked one (MD5 %s): removed at wrapper start; standard VMs until the parked record is "
                            "restored (osf_registration/DEVIATIONS_LOG.md, 2026-12-06 and 2026-12-09)." % (FLAG_NAME, m))
    except Exception as e:  # noqa: BLE001
        print("[%s] runtime flag check skipped: %r" % (utc(), e), flush=True)
    streak = {}            # consecutive stockouts per job (switches happen only right after a stockout: no VM running)
    for cycle in range(1, a.max_cycles + 1):
        if pilot_no_vm():
            resolve_pilot_no_vm(a.pause_min)
        try:
            resolve_download_halt(a.pause_min)
        except Exception as e:  # noqa: BLE001
            print("[%s] could not check the halt automatically: %r" % (utc(), e), flush=True)
        if os.path.exists(HALT):
            print("[%s] HALT present, nothing started: %s" % (utc(), open(HALT, encoding="utf-8").read().strip()), flush=True)
            return 4
        zones_step()
        start_n = len(q.ledger())
        print("[%s] cycle %d: p6_queue.py run --execute" % (utc(), cycle), flush=True)
        p = subprocess.Popen([sys.executable, "-B", os.path.join(ROOT, "orchestrator", "p6_queue.py"), "run", "--execute"])
        stock = None
        nostart = None
        createfail = None
        fresh_job = None
        checked = set()
        while p.poll() is None:
            time.sleep(10)
            zones_book()      # a bound within seconds of a launch in an extra region, a settle within seconds of its end
            new = q.ledger()[start_n:]
            # Standard first for every NEW job: right after a 'verified' row, if Spot is enabled and the queue has
            # not pushed the next job yet, stop the queue (it is between jobs), disable Spot and start it again.
            if a.alternate and fresh_job is None:
                for i, r in enumerate(new):
                    if r.get("event") == "verified" and not any(x.get("event") == "push" for x in new[i + 1:]):
                        fresh_job = r.get("job")
                        break
            if fresh_job:
                kill_tree(p)
                break
            for r in new:
                if r.get("event") != "gcp_attempt_end":
                    continue
                job, att = r.get("job"), int(r.get("attempt") or 0)
                if STOCKOUT in str(r.get("tail", "")) and not launched(job, att):
                    stock = (job, att)
                    break
                if (CREATE_FAIL in str(r.get("tail", "")) and os.environ.get("P6_SETTINGS")
                        and not launched(job, att)):
                    createfail = (job, att, str(r.get("tail", "")))
                    break
                if (job, att) not in checked:
                    checked.add((job, att))
                    try:
                        if vm_never_started(job, att):
                            nostart = (job, att)
                            break
                    except Exception:  # noqa: BLE001
                        pass
            if stock or nostart or createfail:
                kill_tree(p)
                break
        zones_book()
        if fresh_job:
            pushed_after = [x for x in q.ledger()[start_n:] if x.get("event") == "push"]
            if pushed_after:
                # the queue had already pushed the next job when it was stopped: wait, then either leave it to the
                # queue's resume path (a VM exists or was launched) or close the attempt that created no VM
                time.sleep(60)
                x = pushed_after[-1]
                job2, att2 = x.get("job"), int(x.get("attempt") or 0)
                if not launched(job2, att2) and q.gcp_vm_alive(job2) is False:
                    q.ledger_append("failed", job=job2, attempt=att2, venue="gcp-l4x1-shared",
                                    reasons=["queue stopped by the wrapper between jobs before run_job.sh created a "
                                             "VM; no VM was created"], by=BY)
                    q.ledger_append("failures_reset", job=job2, cause="tooling",
                                    reason="Attempt %d: the wrapper stopped the queue right after the previous job was "
                                           "verified, before any VM existed; not a training outcome." % att2, by=BY)
            if not pushed_after and spot_enabled():
                set_spot(False, fresh_job, "the previous job is verified; the next job starts on a standard VM first "
                                           "(Spot only if no standard capacity)")
            print("[%s] %s verified: queue restarted for the next job" % (utc(), fresh_job), flush=True)
            continue
        if nostart:
            job, att = nostart
            close_never_started(job, att)
            print("[%s] %s attempt %d: VM removed before start-up; closed in the ledger; retry in %.0f min"
                  % (utc(), job, att, a.pause_min), flush=True)
            time.sleep(a.pause_min * 60)
            continue
        if createfail:
            job, att, tail = createfail
            alive = None
            for _ in range(3):                      # an unreadable listing is asked again before giving up
                alive = q.gcp_vm_alive(job)
                if alive is not None:
                    break
                time.sleep(20)
            if alive is False:
                close_create_error(job, att, tail)
                print("[%s] %s attempt %d: VM creation failed with the extra zones in use (no VM); extra zones "
                      "switched off (MORE_ZONES_OFF.txt), attempt closed in the ledger; retry in %.0f min"
                      % (utc(), job, att, a.pause_min), flush=True)
            else:
                print("[%s] %s attempt %d: VM creation reported an error but a VM may exist: left to the queue's "
                      "resume path; retry in %.0f min" % (utc(), job, att, a.pause_min), flush=True)
            time.sleep(a.pause_min * 60)
            continue
        if not stock:
            rc = p.returncode
            if pilot_no_vm():
                resolve_pilot_no_vm(a.pause_min)
                continue
            try:
                if resolve_download_halt(a.pause_min):
                    continue
            except Exception as e:  # noqa: BLE001
                print("[%s] could not check the halt automatically: %r" % (utc(), e), flush=True)
            if os.path.exists(HALT):
                print("[%s] queue halted (rc=%s): left for a human" % (utc(), rc), flush=True)
                return 4
            if rc != 0 and len(q.ledger()) == start_n and transient < a.max_transient:
                # The queue stopped with an error before writing anything to its ledger (e.g. a gcloud call timed
                # out while it was still deciding what to launch): nothing was pushed or created, so retry later.
                transient += 1
                print("[%s] queue ended rc=%s before any ledger entry (transient %d/%d); retry in %.0f min"
                      % (utc(), rc, transient, a.max_transient, a.pause_min), flush=True)
                time.sleep(a.pause_min * 60)
                continue
            print("[%s] queue ended rc=%s" % (utc(), rc), flush=True)
            return rc
        transient = 0
        job, att = stock
        q.ledger_append("failed", job=job, attempt=att, venue="gcp-l4x1-shared",
                        reasons=["no NVIDIA L4 capacity in %s: no VM was created"
                                 % ("any registered zone (europe-west4) or extra European zone (more_zones.json)"
                                    if os.environ.get("P6_SETTINGS") else "any zone of europe-west4")], by=BY)
        q.ledger_append("failures_reset", job=job, cause="infrastructure",
                        reason="Attempt %d: no L4 capacity in any zone (run_job.sh: '%s'); no VM was created; not a "
                               "training outcome." % (att, STOCKOUT), by=BY)
        print("[%s] no capacity for %s attempt %d: closed in the ledger; retry in %.0f min" % (utc(), job, att, a.pause_min),
              flush=True)
        # Use whichever VM type has capacity: alternate standard/Spot for a job that has not started; a job with Spot
        # progress stays on Spot (a standard VM would restart it from the released weights, vm_startup.sh) unless
        # Spot has had no capacity for KEEP_SPOT_STOCKOUTS tries in a row.
        if a.alternate:
            prov = next((r.get("provisioning") for r in reversed(q.ledger()) if r.get("event") == "push"
                         and r.get("job") == job and int(r.get("attempt") or 0) == att), None)
            streak[job] = streak.get(job, 0) + 1
            try:
                if spot_progress(job):
                    if prov == "spot" and streak[job] >= KEEP_SPOT_STOCKOUTS:
                        set_spot(False, job, "Spot had no capacity %d times in a row; the run restarts from the "
                                             "released weights on a standard VM" % streak[job])
                        streak[job] = 0
                    elif prov != "spot":
                        set_spot(True, job, "this job has Spot progress to resume")
                elif prov == "standard":
                    set_spot(True, job, "no standard capacity in any zone")
                elif prov == "spot":
                    set_spot(False, job, "no Spot capacity in any zone")
            except Exception as e:  # noqa: BLE001  never let the policy stop the queue
                print("[%s] provisioning switch skipped: %r" % (utc(), e), flush=True)
        time.sleep(a.pause_min * 60)
    return 5


if __name__ == "__main__":
    sys.exit(main())
