# -*- coding: utf-8 -*-
"""
preemption_note.py JOB [--write] -- the full attempt history of one Google Cloud training job, built only from
gcp_kit/ledger.csv (launch/end rows with status) and the queue ledger (push rows), as a ledger `note` row that
corrects the `preemptions` field of the job's `verified` row (that field counts only the last queue process, because
run_with_capacity_retry.py restarts the queue after every stockout).  Without --write it only prints the note.
Not a launch-deciding file; it only appends a note row to the append-only queue ledger.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "orchestrator"))
import p6_queue as q  # noqa: E402

BY = "orchestrator/tools/preemption_note.py (coordinator)"


def history(job):
    ends, launches = {}, set()
    with open(os.path.join(ROOT, "gcp_kit", "ledger.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("job_id") != job:
                continue
            a = int(r.get("attempt") or 0)
            if r.get("event") == "launch":
                launches.add(a)
            elif r.get("event") == "end":
                ends[a] = (r.get("time_utc", "")[:16] + "Z", r.get("outcome") or "unknown",
                           r.get("provisioning") or "?")
    pushed = sorted({int(r.get("attempt") or 0) for r in q.ledger() if r.get("event") == "push" and r.get("job") == job})
    return pushed, launches, ends


def note_text(job):
    pushed, launches, ends = history(job)
    done = [a for a in sorted(ends) if ends[a][1] == "done"]
    pre = [a for a in sorted(ends) if ends[a][1] == "preempted"]
    novm = [a for a in pushed if a not in launches]
    parts = ["attempt %d %s %s (%s)" % (a, ends[a][2], ends[a][1], ends[a][0]) for a in sorted(ends)]
    # vm_startup.sh: a Spot attempt pulls the job's checkpoints (resume); a standard-VM training attempt pulls none
    # and starts from the released weights.  So a VM attempt resumed iff it is Spot and an earlier VM attempt exists.
    vms = sorted(ends)
    resumed = [a for i, a in enumerate(vms) if i > 0 and ends[a][2] == "spot"]
    fresh = [a for i, a in enumerate(vms) if i > 0 and ends[a][2] == "standard"]
    tail = ""
    if fresh:
        tail = (" Attempt(s) %s ran on a standard VM and started from the released weights (vm_startup.sh pulls no "
                "checkpoint there), discarding the earlier progress." % ", ".join(map(str, fresh)))
    return ("Attempt history (gcp_kit/ledger.csv + queue pushes); the verified row's preemptions field counts only the "
            "last queue process. %s; attempts %s created no VM (no L4 capacity). Preempted %d time(s); resumed from "
            "checkpoints %d time(s);%s finished in attempt %s."
            % ("; ".join(parts) or "no VM rows", ", ".join(map(str, novm)) or "none", len(pre), len(resumed), tail,
               done[-1] if done else "none"))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    job = sys.argv[1]
    txt = note_text(job)
    print(txt)
    if "--write" in sys.argv:
        q.ledger_append("note", job=job, by=BY, note=txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
