#!/usr/bin/env python3
"""Close, in the queue ledger, a GCP attempt that was pushed but never launched.

Not a registered program and not a launch-deciding file: it only appends to the queue ledger, with the same two rows
the wrapper writes when it stops the queue before a VM exists (run_with_capacity_retry.py, cause "tooling").

Case: the queue process ended right after writing the `push` row of an attempt, before run_job.sh created a VM.  On
its next start the registered queue treats the attempt as launched, waits for its VM, then tries three times (30 min
apart) to download outputs that do not exist and halts.  Nothing of that attempt exists, so it is closed here.

Refuses unless ALL of these hold:
  * the newest `push` row of JOB is attempt ATTEMPT, and no gcp_attempt_end / failed / verified row follows it;
  * gcp_kit/ledger.csv has no launch row for (JOB, ATTEMPT)  -> cost_guard never saw a VM;
  * no VM of the job exists (the listing must answer, twice, 20 s apart);
  * the bucket has no status object for the attempt;
  * no wrapper, queue or run_job.sh process is alive.

usage: python -B close_unlaunched_push.py JOB ATTEMPT "what happened" [--by WHO] [--execute]
"""
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ORCH = os.path.dirname(HERE)
ROOT = os.path.dirname(ORCH)
sys.path.insert(0, ORCH)
import p6_queue as q  # noqa: E402

BY = "orchestrator/tools/close_unlaunched_push.py (run by hand)"
GLEDGER = os.path.join(ROOT, "gcp_kit", "ledger.csv")


def procs_alive():
    # this program's own command line (and its shells) can hold those names inside the reason text: leave it out.
    # A gcloud call that is still creating a VM counts: the VM listing below must come after it.
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|bash|sh|gcloud)[.]exe$' "
          "-and $_.CommandLine -notmatch 'close_unlaunched_push|eval_runner' -and $_.CommandLine -match "
          "'run_with_capacity_retry[.]py|p6_queue[.]py run|run_job[.]sh|compute instances create' } | Measure-Object | "
          "ForEach-Object { $_.Count }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=120)
    return int((r.stdout or "").strip() or "-1")


def main():
    global BY
    argv = list(sys.argv[1:])
    if "--by" in argv:                                  # who runs it, for the ledger rows (default: by hand)
        i = argv.index("--by")
        BY = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv if a != "--execute"]
    execute = "--execute" in argv
    if len(args) != 3:
        print(__doc__)
        return 2
    job, att, what = args[0], int(args[1]), args[2].strip()
    rows = q.ledger()
    idx = [i for i, r in enumerate(rows) if r.get("event") == "push" and r.get("job") == job]
    problems = []
    if not idx:
        problems.append("no push row for the job")
    else:
        i = idx[-1]
        if int(rows[i].get("attempt") or 0) != att:
            problems.append("the newest push of the job is attempt %s" % rows[i].get("attempt"))
        after = [r.get("event") for r in rows[i + 1:] if r.get("job") == job
                 and r.get("event") in ("gcp_attempt_end", "failed", "verified", "failures_reset")]
        if after:
            problems.append("rows after the push: %s" % after)
    with open(GLEDGER, encoding="utf-8") as f:
        if any(r.get("event") == "launch" and r.get("job_id") == job and str(r.get("attempt")) == str(att)
               for r in csv.DictReader(f)):
            problems.append("gcp_kit/ledger.csv has a launch row for the attempt")
    for k in range(2):
        alive = q.gcp_vm_alive(job)
        if alive is not False:
            problems.append("VM listing %d: %r (must be False)" % (k + 1, alive))
            break
        if k == 0:
            time.sleep(20)
    rc, out = q.gsutil("cat", "gs://%s/jobs/%s/status/attempt-%d.txt" % (q.bucket(), job, att), timeout=180)
    if rc == 0:
        problems.append("the bucket has a status object for the attempt: %s" % out.strip()[:60])
    elif not ("matched no objects" in out or "No URLs matched" in out):
        problems.append("status object: listing error %s" % out.strip()[-120:])
    n = procs_alive()
    if n != 0:
        problems.append("%d wrapper/queue/run_job process(es) alive (must be 0)" % n)
    if problems:
        print("REFUSED:")
        for p in problems:
            print("  - " + p)
        return 20
    print("checks ok: %s attempt %d was pushed and never launched" % (job, att))
    if not execute:
        print("dry run (add --execute to write the two ledger rows)")
        return 0
    q.ledger_append("failed", job=job, attempt=att, venue="gcp-l4x1-shared",
                    reasons=["queue process ended right after the push row, before run_job.sh created a VM; no VM "
                             "was created (no launch row in gcp_kit/ledger.csv, no VM of the job, no status object)"],
                    by=BY)
    q.ledger_append("failures_reset", job=job, cause="tooling",
                    reason="Attempt %d: %s; no VM existed; not a training outcome." % (att, what), by=BY)
    print("closed in the ledger: failed + failures_reset (tooling)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
