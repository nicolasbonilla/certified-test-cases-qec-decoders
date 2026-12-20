#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
launch_check.py -- launch-time self-check of the registered launch-deciding files (preregistration Section 8.7).

Before any STUDY run is uploaded or launched (run_job.sh, stage_inputs.sh, orchestrator/p6_queue.py), every file that
decides launches but lives outside the code package must still have the SHA-256 registered in
osf_registration/2026-12-05_preregistration/MANIFEST.sha256 -- including orchestrator/STUDY_VENUE.txt (gate G2's input) and
EXPECTED_HASHES.json.  A file that differs, or is missing from the MANIFEST, refuses the launch.  (The code package
itself is checked by its own registered hash, EXPECTED_HASHES.json; gate G1 checks this MANIFEST's hash against the
registration file.)  Standard library only; never calls gcloud.

Usage:  launch_check.py            exit 0 = all files as registered, 3 = refused (the differing files are printed)
"""
from __future__ import annotations

import hashlib
import os
import re
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KIT)
MANIFEST = os.path.join(ROOT, "osf_registration", "2026-12-05_preregistration", "MANIFEST.sha256")
FILES = ("gcp_kit/study_gates.py", "gcp_kit/launch_check.py", "gcp_kit/run_job.sh", "gcp_kit/stage_inputs.sh",
         "gcp_kit/common.sh", "gcp_kit/cost_guard.py", "gcp_kit/vm_startup.sh", "gcp_kit/vm_shutdown.sh",
         "gcp_kit/study_settings.env", "gcp_kit/stage_tools.py", "orchestrator/p6_queue.py",
         "kaggle/notebook_p6_train/p6_train_kaggle.py", "kaggle/notebook_p6_pilot_e1/p6_pilot_e1.py",
         "osf_registration/2026-12-05_preregistration/EXPECTED_HASHES.json", "orchestrator/STUDY_VENUE.txt",
         "gcp_kit/jobs/lib/p6_verify_final.py")   # the local DONE check the queue uses


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def registered(manifest=MANIFEST):
    reg = {}
    for line in open(manifest, encoding="utf-8"):
        sha, _, rest = line.strip().partition("  ")
        if re.fullmatch(r"[0-9a-f]{64}", sha):
            reg[rest.split("  ")[0].strip()] = sha
    return reg


def check(root=ROOT, manifest=MANIFEST, files=FILES):
    if not os.path.exists(manifest):
        return False, ["registered MANIFEST missing"]
    reg, bad = registered(manifest), []
    for rel in files:
        p = os.path.join(root, *rel.split("/"))
        if rel not in reg:
            bad.append("%s: not in the registered MANIFEST" % rel)
        elif not os.path.exists(p):
            bad.append("%s: missing" % rel)
        elif sha256_file(p) != reg[rel]:
            bad.append("%s: differs from the registered SHA-256" % rel)
    return not bad, bad


def main():
    ok, bad = check()
    if ok:
        print("launch check: %d launch-deciding files as registered" % len(FILES))
        return 0
    print("launch check REFUSED: " + "; ".join(bad))
    return 3


if __name__ == "__main__":
    sys.exit(main())
