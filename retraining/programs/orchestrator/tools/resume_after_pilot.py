# -*- coding: utf-8 -*-
"""
resume_after_pilot.py ATTEMPT -- after the hand-launched pilot E1 attempt ATTEMPT ended 'done'
(osf_registration/DEVIATIONS_LOG.md, 2026-12-06): (1) appends a failures_reset (cause tooling) and a 'push' row for
pilot_e1 so that the registered queue does NOT launch attempt 1 again but downloads the job's output and applies its
own acceptance checks (run_pilot_e1); (2) archives HALT.txt with the reason; (3) restarts the queue wrapper
(run_with_capacity_retry.py) from orchestrator/tools/winbin.  It never reads or prints any E1 number.
Not a launch-deciding file.
"""
import datetime as dt
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "orchestrator"))
import p6_queue as q  # noqa: E402

BY = "orchestrator/tools/resume_after_pilot.py (coordinator)"


def main():
    att = int(sys.argv[1])
    rc, out = q.gsutil("cat", "gs://%s/jobs/pilot-e1-ws2s/status/attempt-%d.txt" % (q.bucket(), att), timeout=300)
    if rc != 0 or not out.strip().startswith("done"):
        print("REFUSED: pilot attempt %d status is not 'done' (%r)" % (att, out.strip()[:80]))
        return 3
    st = q.state()
    if st["pilot_e1"] is not None:
        print("pilot E1 already accepted in the ledger; nothing to do")
        return 0
    reason = ("Pilot E1: the queue's fixed 0.5 h limit for gcp_kit/jobs/pilot_e1/job.sh stopped attempt 1 before E1 "
              "finished (tooling). The same registered job was run by hand as attempt %d with --hours 3.0 and ended "
              "'done' (osf_registration/DEVIATIONS_LOG.md, 2026-12-06)." % att)
    q.ledger_append("failures_reset", job="pilot_e1", cause="tooling", reason=reason, by=BY)
    q.ledger_append("push", job="pilot_e1", gpu=True, venue="gcp-l4x1-shared", expected_hours=3.0,
                    note="recorded by the coordinator for the hand-launched attempt %d; the queue must not launch "
                         "attempt 1 again and only downloads and checks the output" % att, attempt=att, by=BY)
    halt = os.path.join(ROOT, "orchestrator", "HALT.txt")
    if os.path.exists(halt):
        dst = os.path.join(ROOT, "orchestrator", "HALT_resolved_%s_pilot_e1_time_limit.txt"
                           % dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"))
        txt = open(halt, encoding="utf-8").read()
        with open(dst, "w", encoding="utf-8") as f:
            f.write(txt.rstrip("\n") + "\nRESOLVED by %s: %s\n" % (BY, reason))
        os.remove(halt)
    lg = os.path.join(ROOT, "orchestrator", "logs")
    stamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    for ext in ("log", "err"):
        p = os.path.join(lg, "study_run.%s" % ext)
        if os.path.exists(p):
            os.replace(p, os.path.join(lg, "study_run_before_%s.%s" % (stamp, ext)))
    wb = os.path.join(ROOT, "orchestrator", "tools", "winbin")
    env = dict(os.environ)
    env.pop("NoDefaultCurrentDirectoryInExePath", None)
    env["PATH"] = wb + os.pathsep + env.get("PATH", "")
    flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0      # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen([sys.executable, "-B", os.path.join("..", "run_with_capacity_retry.py")], cwd=wb, env=env,
                         stdout=open(os.path.join(lg, "study_run.log"), "w"),
                         stderr=open(os.path.join(lg, "study_run.err"), "w"), creationflags=flags)
    with open(os.path.join(lg, "study_run.pid"), "w") as f:
        f.write(str(p.pid))
    print("queue wrapper restarted, pid %d" % p.pid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
