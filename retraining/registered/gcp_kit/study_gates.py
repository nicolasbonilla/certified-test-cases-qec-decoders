#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
study_gates.py -- the study's launch gates, shared by gcp_kit/run_job.sh, gcp_kit/stage_inputs.sh and
orchestrator/p6_queue.py (preregistration Section 8.7).  Standard library only; never calls gcloud.

A STUDY run is a training job id  train-a<arm>-s<seed>[-f<pct>][-ws2s][-rep]  with arm 1-5, 3l2sp or 3pct.
Gates (all must hold before a study run is uploaded or launched):
  G1 registration: osf_registration/REGISTERED.txt holds an OSF URL AND the SHA-256 of the registered
     MANIFEST.sha256 (so the URL belongs to this registration's package, not any osf.io page);
  G2 venue: orchestrator/STUDY_VENUE.txt names the study venue (kaggle-t4x2 or gcp-l4x1-shared); a run's venue
     (job id -ws2s -> gcp-l4x1-shared; Kaggle -> kaggle-t4x2; plain GCP id -> gcp-l4x2) must equal it, except
     replication runs (-rep), which must be on the other venue;
  G3 per-seed lock: orchestrator/VENUE_LOCK.json, written at a seed's first study push; never changes;
  G4 f: seed 1100 = the pilot (A1, A2, A3 with f 1 % or 5 % only); seeds 1101-1106 and the variants use the f in
     orchestrator/F_CHOSEN.json (written by the rule for f, preregistration Section 4.3); variants (A3L2SP, A3PCT) only seeds 1101-1103;
  G5 Spot (Google Cloud only): training on Spot VMs needs a resume-gate PASS record of the same mode (shared/nccl)
     whose code manifest equals the staged one; otherwise only --provisioning standard.
Usage:
  study_gates.py parse JOB
  study_gates.py check --job JOB --venue VENUE [--provisioning spot|standard] [--gate-pass FILE] [--staged-manifest-sha H]
  study_gates.py lock  --job JOB --venue VENUE
Exit 0 = allowed, 3 = refused (reason printed), 2 = usage error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KIT)
REGISTERED = os.path.join(ROOT, "osf_registration", "REGISTERED.txt")
PKG_MANIFEST = os.path.join(ROOT, "osf_registration", "2026-12-05_preregistration", "MANIFEST.sha256")
ORCH = os.path.join(ROOT, "orchestrator")
STUDY_VENUE = os.path.join(ORCH, "STUDY_VENUE.txt")
VENUE_LOCK = os.path.join(ORCH, "VENUE_LOCK.json")
F_CHOSEN = os.path.join(ORCH, "F_CHOSEN.json")
VENUES = ("kaggle-t4x2", "gcp-l4x1-shared", "gcp-l4x2")
JOB_RE = re.compile(r"^train-a(1|2|3|4|5|3l2sp|3pct)-s(1[0-9]{3})(?:-f([0-9]+))?(-ws2s)?(-rep)?$")
ARM_NAME = {"1": "A1", "2": "A2", "3": "A3", "4": "A4", "5": "A5", "3l2sp": "A3L2SP", "3pct": "A3PCT"}
FIXED_ARMS = ("A3", "A4", "A5", "A3L2SP", "A3PCT")


def parse(job):
    m = JOB_RE.match(job)
    if not m:
        return None
    arm = ARM_NAME[m.group(1)]
    return {"job": job, "arm": arm, "seed": int(m.group(2)),
            "frac": (int(m.group(3)) / 100.0) if m.group(3) else 0.0,
            "shared": bool(m.group(4)), "replication": bool(m.group(5))}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def registration_ok():
    if not os.path.exists(REGISTERED):
        return False, "%s missing (create it after the registration on OSF)" % REGISTERED
    txt = open(REGISTERED, encoding="utf-8", errors="replace").read()
    url = re.search(r"https?://(www\.)?osf\.io/[A-Za-z0-9]+/?", txt)
    sha = re.search(r"\b([0-9a-f]{64})\b", txt)
    if not url:
        return False, "no OSF URL in %s" % REGISTERED
    if not os.path.exists(PKG_MANIFEST):
        return False, "the registered package MANIFEST is missing"
    want = sha256_file(PKG_MANIFEST)
    if not sha or sha.group(1) != want:
        return False, ("%s must also hold the SHA-256 of the registered MANIFEST.sha256 (%s): the URL must belong "
                       "to this registration" % (REGISTERED, want))
    return True, url.group(0)


def study_venue():
    if not os.path.exists(STUDY_VENUE):
        return None
    v = open(STUDY_VENUE, encoding="utf-8").read().split()
    return v[0] if v and v[0] in VENUES else None


def check(job, venue, provisioning="spot", gate_pass=None, staged_sha=None):
    p = parse(job)
    if p is None:
        return False, "not a study training id: %s" % job
    ok, why = registration_ok()
    if not ok:
        return False, "G1 " + why
    sv = study_venue()
    if sv is None:
        return False, "G2 %s missing or not one of %s" % (STUDY_VENUE, VENUES)
    if venue not in VENUES:
        return False, "G2 unknown venue %s" % venue
    if p["shared"] != (venue == "gcp-l4x1-shared"):
        return False, "G2 job id and venue disagree (-ws2s <-> gcp-l4x1-shared)"
    if p["replication"]:
        if venue == sv:
            return False, "G2 replication runs belong on the venue other than the study venue %s" % sv
        if p["arm"] not in ("A2", "A3") or p["seed"] not in (1101, 1102):
            return False, "G2 the replication subset is A2 and A3 at seeds 1101 and 1102 (preregistration Section 8.8)"
    else:
        if venue != sv:
            return False, "G2 study runs are on %s only" % sv
        lock = json.load(open(VENUE_LOCK, encoding="utf-8")) if os.path.exists(VENUE_LOCK) else {}
        if str(p["seed"]) in lock and lock[str(p["seed"])] != venue:
            return False, "G3 seed %d is locked to %s" % (p["seed"], lock[str(p["seed"])])
    if p["seed"] == 1100:
        if p["arm"] not in ("A1", "A2", "A3") or (p["arm"] == "A3" and p["frac"] not in (0.01, 0.05)) \
                or (p["arm"] != "A3" and p["frac"] != 0.0) or p["replication"]:
            return False, "G4 the pilot (seed 1100) is A1, A2, A3 f 1 %, A3 f 5 % (preregistration Section 4.5)"
    else:
        if p["seed"] not in range(1101, 1107):
            return False, "G4 seed %d is not a study seed" % p["seed"]
        if p["arm"] in ("A3L2SP", "A3PCT") and p["seed"] not in (1101, 1102, 1103):
            return False, "G4 variants run on seeds 1101-1103 only (preregistration Section 4.6)"
        if p["arm"] in FIXED_ARMS:
            if not os.path.exists(F_CHOSEN):
                return False, "G4 %s missing: the rule for f has not been applied" % F_CHOSEN
            f = float(json.load(open(F_CHOSEN, encoding="utf-8"))["f"])
            if abs(p["frac"] - f) > 1e-9:
                return False, "G4 f = %s in the job id, the rule chose %s" % (p["frac"], f)
        elif p["frac"] != 0.0:
            return False, "G4 %s takes no fixed examples" % p["arm"]
    if venue.startswith("gcp") and provisioning == "spot":
        mode = "shared" if p["shared"] else "nccl"
        if not gate_pass or not os.path.exists(gate_pass):
            return False, "G5 no resume-gate PASS record (%s); use --provisioning standard" % mode
        g = json.load(open(gate_pass, encoding="utf-8"))
        if g.get("verdict") != "PASS" or g.get("mode") != mode:
            return False, "G5 the resume-gate record is not a PASS in mode %s" % mode
        if staged_sha and g.get("code_manifest_sha256") != staged_sha:
            return False, "G5 the resume gate passed on a different code package than the one staged"
    return True, "allowed"


def lock(job, venue):
    p = parse(job)
    if p is None or p["replication"]:
        return
    d = json.load(open(VENUE_LOCK, encoding="utf-8")) if os.path.exists(VENUE_LOCK) else {}
    if str(p["seed"]) not in d:
        d[str(p["seed"])] = venue
        d.setdefault("_history", []).append({"seed": p["seed"], "venue": venue, "job": job,
                                             "time_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        os.makedirs(ORCH, exist_ok=True)
        tmp = VENUE_LOCK + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, sort_keys=True)
        os.replace(tmp, VENUE_LOCK)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse"); p.add_argument("job")
    p = sub.add_parser("check"); p.add_argument("--job", required=True); p.add_argument("--venue", required=True)
    p.add_argument("--provisioning", default="spot"); p.add_argument("--gate-pass", default=None)
    p.add_argument("--staged-manifest-sha", default=None)
    p = sub.add_parser("lock"); p.add_argument("--job", required=True); p.add_argument("--venue", required=True)
    a = ap.parse_args()
    if a.cmd == "parse":
        r = parse(a.job)
        print(json.dumps(r))
        return 0 if r else 3
    if a.cmd == "lock":
        lock(a.job, a.venue)
        return 0
    ok, why = check(a.job, a.venue, a.provisioning, a.gate_pass, a.staged_manifest_sha)
    print(("ALLOWED: " if ok else "REFUSED: ") + why)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
