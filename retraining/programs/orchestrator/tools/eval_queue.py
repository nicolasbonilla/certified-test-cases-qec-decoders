#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_queue.py -- local launcher of E2 of the FINE-TUNED models on Google Cloud: the accelerated
eval_programs/e2_ler_fast.py on one NVIDIA L4 (preregistration Section 6.2), through the job
gcp_kit/jobs/e2_model/job.sh and the registered, unchanged gcp_kit/stage_inputs.sh and gcp_kit/run_job.sh.
Design note: gcp_kit/jobs/e2_model/DESIGN.md.  Standard library only; never reads ~/.kaggle or any credential file.

It PRINTS every command; it runs them only with --execute.

  python orchestrator/tools/eval_queue.py status
  python orchestrator/tools/eval_queue.py plan [--max-batch-hours 13] [--provisioning auto|standard|spot]
                                               [--gpu-quota 1|2] [--skip-gcloud]
  python orchestrator/tools/eval_queue.py launch --execute [same options]       the next action (one batch or relaunch)
  python orchestrator/tools/eval_queue.py collect --job e2m-b001 --attempt 1 [--download-sealed] --execute
  python orchestrator/tools/eval_queue.py claim-kaggle --session NAME --pairs A1_1101:s1101_d9_p0.001,... --execute
  python orchestrator/tools/eval_queue.py launch --smoke-a0 --execute     FIRST: A0 run by the job as if it were a
  python orchestrator/tools/eval_queue.py smoke-verdict --job e2m-smoke01 --execute    model; must equal A0's own file

Inputs (read only): orchestrator/ledger.jsonl (verified training runs: weights SHA-256 of ema_fp16.safetensors), the
latest `e2_a0_merged` row of orchestrator/eval_ledger.jsonl (A0's merged lists from merge_e2_a0.py, checked against
that row and PROVENANCE.json), gcp_kit/ledger.csv and gcp_kit/cost_guard.py (spend, 95 % stop, prices).
Writes: ONLY appends to orchestrator/eval_ledger.jsonl (never orchestrator/ledger.jsonl), job specs under
orchestrator/eval_jobs/<job>/, downloads under runs/e2_model/, and orchestrator/EVAL_HALT.txt when a human is needed.

Refuses to launch when: EVAL_HALT.txt exists; the training queue is active (an unresolved Google Cloud push in
ledger.jsonl, or a p6_queue.py / run_with_capacity_retry.py process on this PC); any training VM exists
(`gcloud compute instances list`, labels p6-job=train-*/pilot-*); the number of p6 VMs is not below the GPU quota
(default 1; 2 only with --gpu-quota 2, a settings copy whose only change is MAX_CONCURRENT_VMS="2" and a
DEVIATIONS_LOG.md entry, because the registered study_settings.env says 1); the batch's hard cost bound does not fit
under the 95 % stop (cost_guard.py, the same formula run_job.sh enforces).

BLIND (Section 8.11): it prints labels, list keys, statuses, hashes and PLANNING estimates computed from the registered
sizing (never from lists.json, whose chunk counts reflect A0's error counts).  It reads sealed files only to hash them
and to hash each list record; it never prints their content.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.dirname(os.path.dirname(TOOLS))

# ---- registered values (preregistration Section 11; EXPECTED_HASHES.json); job.sh carries the same ---------------
REGISTERED = {
    "code_manifest_sha256": "0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d",
    "audit/eval_programs/e2_ler_fast.py": "4fc6b08a633f833e361db60ffde35923e2f2eab67dec60448f8eddee813b0501",
    "audit/eval_programs/e2_ler.py": "f21a8d93d0fa9b99d965af925592f1581af56fc853388e244e0ad28069054be3",
    "audit/eval_programs/eval_common.py": "a35c4d59c06a0e46e83098223f2ba5bf5bed2f648fbb092f3da95aedd326a0ed",
    "audit/data_prep/eval_fp16.py": "57076e50cea305ea42e1082aa21140f134857865e1bac17c69cd3fed72d03b5a",
    "audit/gcp_kit/jobs/requirements_p6.txt": "a6598b77a4d1416454b76f186efa400bf5fb2b3fd8fcdd9e86f8707bcf4f27fa",
}
# eval shim (osf_registration/DEVIATIONS_LOG.md, 2026-12-06): eval_shim/sitecustomize.py, reviewed, LF line endings; the
# frozen loader needs metadata model_id, which the study's fine-tuned files lack; job.sh embeds the same bytes
EVAL_SHIM_SHA256 = "975f8812ef83a4678d3fae73b8366673950f1de05af549d515b73e4534bdc0e6"
SEALED = "SEALED_DO_NOT_OPEN"
MACHINE = "g2-standard-8"
STUDY_VENUE = "gcp-l4x1-shared"
MAIN_SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
VAR_SEEDS = (1101, 1102, 1103)
REP_SEEDS = (1101, 1102)

# PLANNING estimates, L4 hours per (d, p) list with the accelerated program (incl. ~3 min of process start, calibration
# and f64 agreement check).  d = 9: Section 6.2 sizing (1.2e5, 2.2e6, 1.7e7, 3e7 shots) at the measured 2,234 shots/s
# (Section 6.2), p = 0.006 slower (many f64 rechecks: about 290 vs 1,400 shots/s on T4, Section 9 item 9).  d >= 11
# (1e6 shots): kaggle/notebook_e2_a0/DESIGN.md's T4 extrapolations (0.8/1.5/3.5/7.0 h) / 1.6 (L4 fast vs T4 frozen):
# NOT measured beyond d = 13.  Never computed from lists.json.
# 2026-12-17: the two long d = 9 lists from the measured hours of e2m-b017 to b020 (7.2 to 8.6 h per batch, half of the
# reserved hours with the old 2.20 and 3.80 h); the 1.30 below and the 1.20 of the time limit are unchanged.
EST_L4_H = {(9, "0.006"): 0.10, (9, "0.003"): 0.33, (9, "0.0015"): 1.45, (9, "0.001"): 2.50,
            (11, "0.003"): 0.50, (13, "0.003"): 0.95, (17, "0.003"): 2.20, (21, "0.003"): 4.40}
UNCERTAINTY = {9: 1.30, 11: 1.30, 13: 1.30, 17: 2.0, 21: 2.0}   # --hours = setup + sum(est x factor)
SETUP_H = 0.40                    # boot, offline venv install, hash checks, downloads (estimate)
# Job mode.  These four values change only together, with a dated note of the registration (Section 6.2: "any
# further speed-up ... must reproduce the frozen outputs on A0 and be registered as a dated note"), and a new batch
# is refused until the smoke test of THAT job script has its PASS verdict (smoke_status).
# Going back to one pair at a time: JOB_KIND = "e2_model" alone (its job script keeps its own PASS smoke verdict).
# Probe of 2026-12-11 (job e2-conc-probe, runs/e2_conc_probe/): once started, the L4 itself is the limit (about
# 3,700 shots/s at d = 9, p = 0.003); one pair at a time reaches 3,286, two at once 3,704 (x 1.127), three no more.
JOB_KIND = "e2_model_lanes"       # gcp_kit/jobs/<JOB_KIND>/job.sh; "e2_model" = one pair at a time (Section 6.2)
THREADS_PER_WORKER = 2            # threads per worker when pairs run at once (the probe's best: 2 processes x 2)
THREADS_ONE_PAIR = 4              # Section 6.2: one pair at a time (also inside the lanes job: a pair at d != 9)
PAIRS_AT_ONCE_D9 = 2              # pairs evaluated at once when every pair of a job is at d = 9
D9_SPEEDUP = 1.10                 # planning only (measured: 1.127 once started, 1.186 with start-up on the probe list)
# Section 13: "Every deviation note is registered on OSF as a linked, dated update before the affected step is run."
# The job above is therefore used only once orchestrator/E2_TWO_AT_ONCE_ON.txt exists and names the SHA-256 of that
# job script: the coordinator writes the file when the author has said that the dated note of the script, with its
# result, is on OSF (the file holds the time and the author's words). Without it the job of 2026-12-10 is used (one
# pair at a time, the registered setting), which needs no note. The file is read when the program starts.
PREPARED_KIND = JOB_KIND


def two_at_once_on(root=None):
    """True if <root>/orchestrator/E2_TWO_AT_ONCE_ON.txt names the SHA-256 of gcp_kit/jobs/<PREPARED_KIND>/job.sh."""
    root = root or DEFAULT_ROOT
    try:
        with open(os.path.join(root, "gcp_kit", "jobs", PREPARED_KIND, "job.sh"), "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(root, "orchestrator", "E2_TWO_AT_ONCE_ON.txt"), encoding="utf-8") as f:
            return sha in f.read()
    except (OSError, UnicodeDecodeError):
        return False


def kind_in_force(root=None):
    """The job kind a program that starts now uses: PREPARED_KIND if it is the registered way or its note is recorded
    as registered on OSF, else "e2_model"."""
    return PREPARED_KIND if (PREPARED_KIND == "e2_model" or two_at_once_on(root)) else "e2_model"


JOB_KIND = kind_in_force()
SMOKE_LABEL ="A0SMOKE" if JOB_KIND == "e2_model" else "A0LANES"   # a new label: the old smoke pair is not skipped
SHORT_PAIR_H = 1.0                # coordinator decision A (2026-12-06): a batch whose pairs are each expected <= 1.0 h
                                  # (d = 9 p = 0.006/0.003, d = 11/13) runs on SPOT; each pair is uploaded as soon as it
                                  # passes, so a preemption loses at most one short pair
SPOT_FALLBACK_STOCKOUTS = 2       # ... and falls back to a standard VM after 2 consecutive no-capacity tries
LONG_SPOT_MAX_LAMBDA = 0.5        # longer pairs: standard while Spot preemptions exceed 0.5 per VM-hour; below that,
                                  # Spot only if expected cheaper (recommend_provisioning)
MAX_PAIR_FAILURES = 2             # a pair that failed twice stops the launcher (EVAL_HALT.txt)
POINT_RANK = {"0.006": 0, "0.003": 1, "0.0015": 2, "0.001": 3}
P1_POINT_RANK = {"0.001": 0, "0.0015": 1, "0.003": 2, "0.006": 3}   # within a tier of P1: longer lists first
# P1 in the order in which the registered tests become complete (order of work only; every pair is still evaluated and
# its output does not depend on the order). Section 5.5: the guards need A3 at p = 0.001, 0.003 and 0.006 ("All must
# hold for H1, H2a and H2c to count"); H2b uses A3 at p = 0.003 and 0.006; H2a adds A3 at p = 0.0015; H2c adds A2 at
# p = 0.001 and 0.0015; A2 at p = 0.003 and 0.006 is in no registered test (descriptive).
P1_TIER = {("A3", "0.003"): 0, ("A3", "0.006"): 0, ("A3", "0.001"): 1, ("A3", "0.0015"): 2,
           ("A2", "0.001"): 3, ("A2", "0.0015"): 3, ("A2", "0.003"): 4, ("A2", "0.006"): 4}
CLASS_TIER = {"P2": 10, "P3": 20, "P4": 30, "P5": 40}      # a batch never takes a later tier while an earlier one waits (build_batch)
STOCKOUT = "ninguna zona tiene tarjetas libres"
GUARD_NO = "cost_guard dice NO"
TRAIN_VM_PREFIXES = ("train-", "pilot-", "ws2shared", "resume", "speedtest", "e2-equiv")


class Ctx(object):
    """All paths in one place (unit tests point it at a synthetic folder)."""

    def __init__(self, root=DEFAULT_ROOT):
        self.root = os.path.abspath(root)
        self.kit = os.path.join(self.root, "gcp_kit")
        self.orch = os.path.join(self.root, "orchestrator")
        self.train_ledger = os.path.join(self.orch, "ledger.jsonl")
        self.eval_ledger = os.path.join(self.orch, "eval_ledger.jsonl")
        self.eval_halt = os.path.join(self.orch, "EVAL_HALT.txt")
        self.jobs_dir = os.path.join(self.orch, "eval_jobs")
        self.runs = os.path.join(self.root, "runs", "e2_model")
        self.job_sh = os.path.join(self.kit, "jobs", JOB_KIND, "job.sh")
        self.e2 = os.path.join(self.root, "eval_programs", "e2_ler.py")
        self.gcp_ledger = os.path.join(self.kit, "ledger.csv")
        self.deviations = os.path.join(self.root, "osf_registration", "DEVIATIONS_LOG.md")
        self.settings = os.path.join(self.kit, "study_settings.env")


class Refused(Exception):
    pass


# ======================================================================================== small helpers
def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def record_sha(rec):
    """hash of one list record of lists.json (job.sh computes the same)."""
    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_eval(ctx, event, **kw):
    if os.path.basename(ctx.eval_ledger) == "ledger.jsonl":
        raise Refused("evaluation records go to orchestrator/eval_ledger.jsonl, never to ledger.jsonl")
    row = {"time_utc": now(), "event": event, "by": "orchestrator/tools/eval_queue.py"}
    row.update(kw)
    with open(ctx.eval_ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    print("[eval_ledger] %s %s" % (event, json.dumps(kw, sort_keys=True)[:240]))
    return row


def load_env(path):
    env = {}
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for raw in lines:
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, rest = line.split("=", 1)
            rest = rest.strip()
            env[k.strip()] = rest[1:rest.find(rest[0], 1)] if rest[:1] in "\"'" else rest.split("#")[0].strip()
    return env


def kit_cfg(ctx):
    return load_env(os.path.join(ctx.kit, "config.env"))


def bucket(ctx):
    return kit_cfg(ctx)["BUCKET"]


def gcloud_argv(ctx, *args):
    c = kit_cfg(ctx)
    return ["gcloud", "--configuration=%s" % c["GCLOUD_CONFIG"], "--project=%s" % c["PROJECT_ID"], "--quiet"] + list(args)


def run(argv, cwd=None, timeout=None, env=None):
    p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def show(argv, cwd=None, env_extra=None):
    pre = "".join("%s=%s " % (k, shlex.quote(v)) for k, v in (env_extra or {}).items())
    where = "(in %s) " % os.path.relpath(cwd) if cwd else ""
    return where + pre + " ".join(shlex.quote(a) for a in argv)


# ======================================================================================== registered lists
def registered_lists(ctx):
    """{key: (seed, d, p)} from the frozen e2_ler.py (its hash is checked first)."""
    if sha256_file(ctx.e2) != REGISTERED["audit/eval_programs/e2_ler.py"]:
        raise Refused("eval_programs/e2_ler.py is not the registered file")
    with open(ctx.e2, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    c = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("SEEDS", "POINTS", "CHUNK"):
                c[node.targets[0].id] = ast.literal_eval(node.value)
    if c.get("CHUNK") != 65536:
        raise Refused("e2_ler.py CHUNK is not 65,536")
    return {"s%d_d%d_p%s" % (s, pt["d"], pt["p"]): (s, pt["d"], pt["p"])
            for pt in c["POINTS"] for s in pt.get("seeds", c["SEEDS"])}


# ======================================================================================== models
JOB_RE = re.compile(r"^train-(a1|a2|a3|a4|a5|a3l2sp|a3pct)-s(\d{4})(?:-f(\d+))?-(ws2s|rep)$")
ARM_NAME = {"a1": "A1", "a2": "A2", "a3": "A3", "a4": "A4", "a5": "A5", "a3l2sp": "A3L2SP", "a3pct": "A3PCT"}


def parse_job(job):
    m = JOB_RE.match(job or "")
    if not m:
        return None
    arm, seed, kind = ARM_NAME[m.group(1)], int(m.group(2)), m.group(4)
    return {"arm": arm, "seed": seed, "frac": m.group(3), "rep": kind == "rep"}


def models(ctx):
    """label -> model.  Only VERIFIED training runs (Section 8.6) and WiSE-FT models recorded in eval_ledger.jsonl."""
    b = bucket(ctx)
    done = {}
    for r in read_jsonl(ctx.train_ledger):
        if r.get("event") == "verified":
            done[r.get("job")] = r
    out = {}
    for job, r in sorted(done.items()):
        pj = parse_job(job)
        if not pj or pj["seed"] == 1100:                 # pilot models are not results (Section 4.5)
            continue
        wsha = ((r.get("info") or {}).get("files_sha256") or {}).get("ema_fp16.safetensors")
        if not wsha or not re.match(r"^[0-9a-f]{64}$", wsha):
            continue
        if pj["rep"]:
            if r.get("venue") != "kaggle-t4x2" or pj["arm"] not in ("A2", "A3") or pj["seed"] not in REP_SEEDS:
                continue
            kind, label = "rep", "%s_%d_rep" % (pj["arm"], pj["seed"])
            local = os.path.join(ctx.root, *str(r.get("path", "")).replace("\\", "/").split("/"),
                                 "p6run", "ckpt", "final", "ema_fp16.safetensors")
            uri = "gs://%s/eval_inputs/models/%s/ema_fp16.safetensors" % (b, job)
        else:
            if r.get("venue") != STUDY_VENUE:
                continue
            if pj["arm"] in ("A3L2SP", "A3PCT"):
                if pj["seed"] not in VAR_SEEDS:
                    continue
                kind = "variant"
            else:
                if pj["seed"] not in MAIN_SEEDS:
                    continue
                kind = "main"
            label = "%s_%d" % (pj["arm"], pj["seed"])
            local = None
            uri = "gs://%s/jobs/%s/ckpt/final/ema_fp16.safetensors" % (b, job)
        out[label] = {"label": label, "arm": pj["arm"], "seed": pj["seed"], "kind": kind, "model_job": job,
                      "weights_sha256": wsha, "weights_uri": uri, "local_weights": local}
    for r in read_jsonl(ctx.eval_ledger):                # WiSE-FT (Section 4.6): written by its own (future) job
        if r.get("event") != "wiseft_model":
            continue
        lab, seed, uri, sha = r.get("label"), r.get("seed"), str(r.get("uri", "")), r.get("sha256")
        if (lab == "WISE_%s" % seed and seed in VAR_SEEDS and uri.startswith("gs://%s/" % b)
                and re.match(r"^[0-9a-f]{64}$", str(sha)) and re.match(r"^[a-z0-9][a-z0-9-]{0,60}$", str(r.get("source_job", "")))):
            # 2026-12-14: the job script keeps each model's weights in a folder named after `model_job`, and the
            # three WiSE-FT models come from ONE job (wiseft-b001).  With the bare job name the three files went to
            # one folder, the last one fetched replaced the others, and the script (which checks the SHA-256 before
            # every pair) refused the pairs of the other two models.  No pair ever ran with other weights than its
            # own.  The name is therefore made unique per model here; the job script is unchanged.
            out[lab] = {"label": lab, "arm": "WISE", "seed": seed, "kind": "wiseft",
                        "model_job": "%s-s%d" % (r["source_job"], seed),
                        "weights_sha256": sha, "weights_uri": uri, "local_weights": None}
    return out


# ======================================================================================== the registered pairs
EXPLORE_FLAG = "EXPLORE_L2SP_LOWP_ON.txt"          # in orchestrator/: switches class P5 on (2026-12-14)
EXPLORE_NOTE = "E2 of A3-L2SP at p = 0.001 and 0.0015"     # words of the heading of its entry in DEVIATIONS_LOG.md


def explore_on(ctx):
    """True when the exploratory pairs of class P5 are switched on: the flag file exists and the log has the entry."""
    try:
        return (os.path.isfile(os.path.join(ctx.orch, EXPLORE_FLAG))
                and EXPLORE_NOTE in open(ctx.deviations, encoding="utf-8").read())
    except OSError:
        return False


def is_explore_pair(label, key):
    """A pair of class P5: NOT registered (exploratory, decided after unblinding on 2026-12-14)."""
    return str(label).startswith("A3L2SP_") and bool(re.search(r"_d9_p0\.(001|0015)$", str(key)))


def required_pairs(mods, reg, explore=False):
    """Every (model, list) pair the registration asks of E2 on fine-tuned models, with a priority class.
    P1 core: A3, A2 x 6 seeds, d = 9, 4 points (H2a, H2c, H2b, guards, A0+W comparison; Sections 5.2-5.5, 7).
    P2 short: d = 9, p = 0.006 and 0.003 of A1, A4, A5 (Section 5.6), of the variants and WiSE-FT (Section 4.6) and of
       the cross-venue models (Section 8.8 (c)).
    P3 dist: A2, A3 x seeds 1101-1103 at d = 11, 13, 17, 21, p = 0.003 (Section 6.2).
    P4 long: d = 9, p = 0.0015 and 0.001 of A1, A4, A5 (Section 5.6, descriptive).
    With explore=True only (never for the tables of the registered measurements):
    P5 exploratory, NOT registered: d = 9, p = 0.0015 and 0.001 of A3-L2SP, after every registered pair."""
    pairs = []
    arm_rank = {"A3": 0, "A2": 1, "A5": 2, "A4": 3, "A1": 4, "A3L2SP": 5, "A3PCT": 6, "WISE": 7}
    kind_rank = {"main": 0, "variant": 1, "wiseft": 2, "rep": 3}
    for lab, m in sorted(mods.items()):
        s = m["seed"]
        for key, (ks, d, p) in reg.items():
            if ks != s:
                continue
            cls = None
            if m["kind"] == "main" and d == 9:
                if m["arm"] in ("A2", "A3"):
                    cls, order = "P1", (0, P1_TIER[(m["arm"], p)], P1_POINT_RANK[p], s)
                elif p in ("0.006", "0.003"):
                    cls, order = "P2", (1, 0, s, arm_rank[m["arm"]], POINT_RANK[p])
                else:
                    cls, order = "P4", (3, arm_rank[m["arm"]], s, POINT_RANK[p])
            elif m["kind"] == "main" and d >= 11 and m["arm"] in ("A2", "A3") and s in VAR_SEEDS:
                cls, order = "P3", (2, d, s, arm_rank[m["arm"]])
            elif m["kind"] in ("variant", "wiseft", "rep") and d == 9 and p in ("0.006", "0.003"):
                cls, order = "P2", (1, kind_rank[m["kind"]], s, arm_rank.get(m["arm"], 9), POINT_RANK[p])
            elif explore and is_explore_pair(lab, key):
                cls, order = "P5", (4, s, POINT_RANK[p])
            if cls:
                pairs.append({"label": lab, "key": key, "seed": s, "d": d, "p": p, "cls": cls, "order": order,
                              "tier": order[1] if cls == "P1" else CLASS_TIER[cls], "est_h": EST_L4_H[(d, p)]})
    return sorted(pairs, key=lambda x: (x["order"], x["label"], x["key"]))


# ======================================================================================== A0's merged lists
def a0_state(ctx, verify_files=True):
    """The latest e2_a0_merged row, checked against its files.  None if no merge exists yet."""
    rows = [r for r in read_jsonl(ctx.eval_ledger) if r.get("event") == "e2_a0_merged"]
    if not rows:
        return None
    r = rows[-1]
    out = r["out"] if os.path.isabs(r["out"]) else os.path.join(ctx.root, r["out"])
    prov_p = os.path.join(out, "PROVENANCE.json")
    lists_p = os.path.join(out, SEALED, "lists.json")
    if verify_files:
        if sha256_file(prov_p) != r.get("provenance_sha256"):
            raise Refused("PROVENANCE.json of %s differs from its e2_a0_merged row" % out)
        if sha256_file(lists_p) != r.get("lists_json_sha256"):
            raise Refused("lists.json of %s differs from its e2_a0_merged row" % out)
    prov = json.load(open(prov_p, encoding="utf-8"))
    L = json.load(open(lists_p, encoding="utf-8"))            # read only to hash each record; nothing printed
    if int(L.get("chunk", 0)) != 65536 or "TEST_ONLY_scale" in L:
        raise Refused("merged lists.json is not a registered study lists file")
    keys, rec = {}, {}
    for key in r.get("lists_merged", []):
        rel = "%s/A0__%s.npz" % (SEALED, key)
        h = (prov.get("output_files_sha256") or {}).get(rel)
        if not h or key not in L["lists"]:
            raise Refused("merged list %s has no A0 file or record" % key)
        if verify_files and sha256_file(os.path.join(out, SEALED, "A0__%s.npz" % key)) != h:
            raise Refused("A0 file of %s differs from PROVENANCE.json" % key)
        keys[key] = h
        rec[key] = record_sha(L["lists"][key])
    lsha = r["lists_json_sha256"]
    return {"out": out, "lists_sha": lsha, "prov_sha": r.get("provenance_sha256"), "npz": keys, "record": rec,
            "prefix": "gs://%s/eval_inputs/e2_a0/%s" % (bucket(ctx), lsha[:16]), "lists_path": lists_p}


# ======================================================================================== evaluation state
def eval_state(ctx):
    st = {"done": {}, "claimed": {}, "jobs": {}, "a0_uploaded": set(), "weights_uploaded": set(), "pair_fail": {},
          "n_jobs": 0}
    for r in read_jsonl(ctx.eval_ledger):
        e = r.get("event")
        if e == "e2_model_pair_done":
            st["done"]["%s:%s" % (r["label"], r["key"])] = r
        elif e == "e2_model_pair_failed":
            k = "%s:%s" % (r["label"], r["key"])
            st["pair_fail"][k] = st["pair_fail"].get(k, 0) + 1
        elif e == "e2_model_kaggle_claim":
            for p in r.get("pairs", []):
                st["claimed"][p] = r.get("session")
        elif e == "e2_model_kaggle_release":
            for p in r.get("pairs", []):
                st["claimed"].pop(p, None)
        elif e == "e2_model_a0_inputs_uploaded":
            st["a0_uploaded"].add((r.get("prefix"), r.get("lists_json_sha256")))
        elif e == "e2_model_weights_uploaded":
            st["weights_uploaded"].add((r.get("uri"), r.get("sha256")))
        elif e == "e2_model_push":
            j = st["jobs"].setdefault(r["job"], {"pushes": {}, "ends": {}, "collected": {}, "closed": False})
            j["pushes"][int(r["attempt"])] = r
            j["spec_pairs"] = r.get("pairs", [])
            j["spec_path"] = r.get("spec_path")
        elif e == "e2_model_attempt_end":
            st["jobs"].setdefault(r["job"], {"pushes": {}, "ends": {}, "collected": {}, "closed": False})["ends"][int(r["attempt"])] = r
        elif e == "e2_model_collected":
            st["jobs"].setdefault(r["job"], {"pushes": {}, "ends": {}, "collected": {}, "closed": False})["collected"][int(r["attempt"])] = r
        elif e == "e2_model_job_closed":
            st["jobs"].setdefault(r["job"], {"pushes": {}, "ends": {}, "collected": {}, "closed": False})["closed"] = True
    st["n_jobs"] = len(st["jobs"])
    return st


def open_pairs(st):
    s = set()
    for j in st["jobs"].values():
        if not j["closed"]:
            s.update(j.get("spec_pairs", []))
    return s


VM_STATUSES = ("done", "failed", "preempted", "timeout", "unknown")     # an attempt that had a VM
MAX_VM_ATTEMPTS = 2               # review M4: at most 2 attempts with a VM per batch; then a human decides


MAX_CONNECTION_CUTS = 20          # attempts per batch that may end because the connection to Google was cut
CONNECTION_CUT = ("gcloud crashed (ConnectionError)", "RemoteDisconnected", "ConnectionResetError", "Connection aborted",
                  "gcloud crashed (SSLError)", "gcloud crashed (ReadTimeout)", "gcloud crashed (TransportError)",
                  "gcloud crashed (ServerNotFoundError)", "gcloud crashed (TimeoutError)")


def connection_cut(tail):
    """True for a 'no_vm' attempt whose gcloud call lost the connection (2026-12-17: a passing cut is retried, not left
    for a person).  A VM created just before the cut cannot be doubled: the launcher counts the p6 VMs first."""
    return any(x in (tail or "") for x in CONNECTION_CUT)


def next_job_action(st):
    """The first open job that needs something: (job, action, attempt, detail) or None.
    actions: watch | collect | relaunch | halt.  Review M4: every attempt that had a VM is collected first (markers are
    probed in the bucket, so a timed-out VM's finished pairs count); a 'timeout' or 'unknown' attempt stops for a human
    unless it produced at least one new verified pair; at most MAX_VM_ATTEMPTS attempts with a VM per batch."""
    for job in sorted(st["jobs"]):
        j = st["jobs"][job]
        if j["closed"] or not j["pushes"]:
            continue
        last = max(j["pushes"])
        end = j["ends"].get(last)
        if end is None:
            return job, "watch", last, "attempt %d has no end row: follow it with run_job.sh --watch-only" % last
        s = end.get("status")
        if s in VM_STATUSES and last not in j["collected"]:
            return job, "collect", last, "attempt %d ended %s" % (last, s)
        if s == "guard_refused":
            return job, "halt", last, "cost_guard refused attempt %d: the 95 %% stop is reached (Section 10 rule: the " \
                                      "remaining pairs go to Kaggle T4 with the frozen e2_ler.py)" % last
        bad = [p for p in j.get("spec_pairs", [])          # a pair that is done is not a failing pair (2026-12-14)
               if p not in st["done"] and st["pair_fail"].get(p, 0) >= MAX_PAIR_FAILURES]
        if bad:
            return job, "halt", last, "pair(s) failed %d times: %s" % (MAX_PAIR_FAILURES, bad)
        if s == "done":                                    # review (7): a done attempt leaves no pair open silently
            col = j["collected"].get(last) or {}
            return job, "halt", last, ("attempt %d ended done but %s: a human must look (markers in runs/e2_model/"
                                       "markers/, verify_marker reasons in the e2_model_pair_failed rows)"
                                       % (last, "marker(s) failed verification: %s" % col.get("failed")
                                          if col.get("failed") else "not every pair has a verified marker"))
        new_done = (j["collected"].get(last) or {}).get("done") or []
        if s in ("timeout", "unknown") and not new_done:
            return job, "halt", last, ("attempt %d ended '%s' and produced no new verified pair: not relaunched (the "
                                       "hours or the job may be wrong; read out/vm_attempt%d.log and STATUS files, then "
                                       "decide)" % (last, s, last))
        vm_att = [a for a, e in j["ends"].items() if e.get("status") in VM_STATUSES]
        if len(vm_att) >= MAX_VM_ATTEMPTS:
            return job, "halt", last, "%d attempts with a VM for this batch (cap %d): a human decides" % (
                len(vm_att), MAX_VM_ATTEMPTS)
        novm = [e for e in j["ends"].values() if e.get("status") == "no_vm"]
        n_cut = sum(1 for e in novm if connection_cut(e.get("tail")))
        if len(novm) - n_cut >= 2:
            return job, "halt", last, "two attempts created no VM for a reason other than a stockout (see the tails)"
        if n_cut >= MAX_CONNECTION_CUTS:
            return job, "halt", last, "%d attempts of this batch lost the connection to Google before a VM existed" % n_cut
        return job, "relaunch", last + 1, "attempt %d ended %s" % (last, s)
    return None


# ======================================================================================== money and Spot
def load_cost_guard(ctx):
    spec = importlib.util.spec_from_file_location("p6_cost_guard_eval", os.path.join(ctx.kit, "cost_guard.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from pathlib import Path
    return mod, mod.Cfg(Path(os.path.join(ctx.kit, "config.env")))


def lanes_apply(pairs):
    """True if the job script evaluates these pairs several at once (it does so only when all are at d = 9)."""
    return JOB_KIND != "e2_model" and PAIRS_AT_ONCE_D9 > 1 and bool(pairs) and all(p["d"] == 9 for p in pairs)


def run_hours(pairs):
    each = [p["est_h"] * UNCERTAINTY[p["d"]] for p in pairs]
    h = sum(each)
    if lanes_apply(pairs):          # all lanes busy: 1 / D9_SPEEDUP of the time; never less than the longest pair,
        h = max(h, max(each) * PAIRS_AT_ONCE_D9) / D9_SPEEDUP      # which shares the GPU with the other lanes
    return round(SETUP_H + h, 2)


class Money(object):
    """cost_guard.py's own numbers (spend so far from its ledger, the 95 % stop, the fixed reserve, prices and the hard
    bound of an attempt), loaded once.  run_job.sh applies the same check again at launch."""

    def __init__(self, ctx):
        self.cg, self.cfg = load_cost_guard(ctx)
        s = self.cg.spend_so_far(self.cfg)
        self.region = self.cfg.env["REGION"]
        self.spend, self.spend_with_reserve, self.stop = s["spend"], s["spend_with_reserve"], self.cfg.stop_eur
        self.headroom = round(self.stop - self.spend_with_reserve, 2)
        self.hourly_std = self.cg.hourly_price(self.cfg, self.region, MACHINE, "standard", None, safety=False)
        self.hourly_spot = self.cg.hourly_price(self.cfg, self.region, MACHINE, "spot", None, safety=False)
        self.prices_problems = self.cg.prices_problems(self.cfg, dt.date.today())

    def est(self, hours, prov):
        return self.cg.estimate(self.cfg, self.region, MACHINE, prov, None, hours)

    def report(self, hours, prov):
        return {"spend": self.spend, "headroom": self.headroom, "stop": self.stop, "est": self.est(hours, prov),
                "prices_problems": self.prices_problems}


def spot_rate(ctx, window_h=72.0, now_t=None):
    """Spot preemptions per VM-hour over the last window_h hours of gcp_kit/ledger.csv (launch/end rows)."""
    if not os.path.exists(ctx.gcp_ledger):
        return None, 0.0, 0
    now_t = now_t or dt.datetime.now(dt.timezone.utc)
    with open(ctx.gcp_ledger, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    spot = {}
    for r in rows:
        if r.get("event") == "launch" and r.get("provisioning") == "spot":
            t = dt.datetime.strptime(r["time_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            if (now_t - t).total_seconds() <= window_h * 3600:
                spot[(r["job_id"], r["attempt"])] = None
    hours, pre = 0.0, 0
    for r in rows:
        k = (r.get("job_id"), r.get("attempt"))
        if r.get("event") == "end" and k in spot and spot[k] is None:
            spot[k] = r
            try:
                hours += float(r.get("measured_hours") or 0)
            except ValueError:
                pass
            pre += r.get("outcome") == "preempted"
    if hours < 1.0:
        return None, hours, pre
    return pre / hours, hours, pre


def recommend_provisioning(pairs, lam, hourly_std, hourly_spot):
    """Expected cost of the batch on Spot (each list must run uninterrupted; a preemption loses the list in progress
    and costs a new set-up) vs a standard VM.  Spot only if every list is short and Spot is clearly cheaper."""
    L = [p["est_h"] for p in pairs]
    if lanes_apply(pairs):      # pairs at once: PAIRS_AT_ONCE_D9 lists run together and a preemption loses them all
        Ls = sorted(L, reverse=True)
        L = [sum(Ls[i:i + PAIRS_AT_ONCE_D9]) / D9_SPEEDUP for i in range(0, len(Ls), PAIRS_AT_ONCE_D9)]
    std = (sum(L) + SETUP_H) * hourly_std
    if lam is None or lam <= 0:
        return "standard", {"reason": "no recent Spot data", "standard_eur": round(std, 2)}
    wall = SETUP_H + sum((math.exp(lam * x) - 1.0) / lam + (math.exp(lam * x) - 1.0) * SETUP_H for x in L)
    spot = wall * hourly_spot
    det = {"lambda_per_h": round(lam, 3), "spot_expected_vm_h": round(wall, 2), "spot_eur": round(spot, 2),
           "standard_eur": round(std, 2), "longest_list_h": max(L) if L else 0}
    if spot < 0.9 * std:
        det["reason"] = "Spot expected >= 10 % cheaper at this preemption rate"
        return "spot", det
    det["reason"] = "Spot not clearly cheaper at this preemption rate"
    return "standard", det


def pair_kind(p):
    return "short" if p["est_h"] <= SHORT_PAIR_H else "long"


def policy_provisioning(batch, lam, hourly_std, hourly_spot):
    """Coordinator decision A: Spot for a batch of short pairs (each <= 1.0 h); for longer pairs standard while
    preemptions exceed 0.5/h, else Spot only if expected cheaper."""
    if batch and all(pair_kind(p) == "short" for p in batch):
        return "spot", {"reason": "every pair <= %.1f h (decision A): Spot, each pair uploaded as it passes; standard "
                                  "after %d consecutive no-capacity tries" % (SHORT_PAIR_H, SPOT_FALLBACK_STOCKOUTS)}
    if lam is None or lam > LONG_SPOT_MAX_LAMBDA:
        return "standard", {"reason": "pairs longer than %.1f h and Spot preemptions %s per hour (> %.1f or unknown)"
                                      % (SHORT_PAIR_H, "n/a" if lam is None else "%.2f" % lam, LONG_SPOT_MAX_LAMBDA)}
    return recommend_provisioning(batch, lam, hourly_std, hourly_spot)


def relaunch_provisioning(j):
    """The provisioning of the job's last push, except: a Spot job whose last SPOT_FALLBACK_STOCKOUTS attempts all found
    no capacity falls back to a standard VM (decision A)."""
    att = sorted(j["pushes"])
    last = j["pushes"][att[-1]].get("provisioning", "standard")
    if last != "spot":
        return last, None
    tail = att[-SPOT_FALLBACK_STOCKOUTS:]
    if len(tail) == SPOT_FALLBACK_STOCKOUTS and all(j["ends"].get(x, {}).get("status") == "no_vm_stockout" and
                                                    j["pushes"][x].get("provisioning") == "spot" for x in tail):
        return "standard", ("%d consecutive Spot attempts found no capacity: fallback to a standard VM"
                            % SPOT_FALLBACK_STOCKOUTS)
    return "spot", None


# ======================================================================================== the batch
def candidates(ctx, mods, reg, a0, st):
    """Pairs not done, not claimed by a Kaggle session, not in an open job, with A0's list and the weights at hand."""
    done, claimed, busy = set(st["done"]), set(st["claimed"]), open_pairs(st)
    local_ok = {}
    for lab, m in mods.items():           # Kaggle-trained models: the local copy must have the ledger's SHA-256
        if m["kind"] == "rep":
            lw = m["local_weights"]
            local_ok[lab] = bool(lw and os.path.isfile(lw) and sha256_file(lw) == m["weights_sha256"])
    out = []
    for p in required_pairs(mods, reg, explore_on(ctx)):
        k = "%s:%s" % (p["label"], p["key"])
        if k in done or k in claimed or k in busy:
            continue
        p["available"] = bool(a0 and p["key"] in a0["npz"]) and local_ok.get(p["label"], True)
        out.append(p)
    return out


def build_batch(cands, max_hours, headroom_fn, p3_reserve_eur=0.0):
    """Take available pairs in priority order while the estimated compute stays within max_hours and the hard bound
    fits (headroom_fn(pairs) -> True if it fits; for pairs of class P4 the bound must also leave p3_reserve_eur).
    A pair of a later tier is not taken while an available pair of an earlier tier is left out of this batch for being
    of the other kind (short / long): that earlier work goes first, in the next batch. A batch of class P1 holds only
    pairs of P1 (the tables compute the registered tests when every pair of P1 is done). Where the job script runs the
    d = 9 pairs two at once, a batch is all d = 9 or has none (one other pair would make the whole job run one at a
    time)."""
    batch, kind, held = [], None, None
    for p in cands:
        if not p.get("available"):
            continue
        tier = p.get("tier", 0)
        if kind is None:
            kind = pair_kind(p)              # a batch is all short (Spot) or all long pairs (decision A)
        elif pair_kind(p) != kind:
            held = tier if held is None else min(held, tier)
            continue
        if held is not None and tier > held:
            break
        if batch and batch[0].get("cls") == "P1" and p.get("cls") != "P1":
            break                            # the tables need every pair of P1: its last pairs do not wait for others
        if batch and lanes_apply(batch) != lanes_apply([p]):
            break
        trial = batch + [p]
        if batch and sum(x["est_h"] for x in trial) / (D9_SPEEDUP if lanes_apply(trial) else 1.0) > max_hours:
            break
        reserve = p3_reserve_eur if any(x["cls"] in ("P4", "P5") for x in trial) else 0.0
        if not headroom_fn(trial, reserve):
            break
        batch = trial
    return batch


def p3_reserve(cands, hourly_std):
    rest = [p for p in cands if p["cls"] == "P3"]
    return round(sum(p["est_h"] for p in rest) * hourly_std + (SETUP_H * hourly_std if rest else 0.0), 2)


def spec_for(ctx, job, batch, mods, a0):
    pairs = []
    for p in batch:
        m = mods[p["label"]]
        pairs.append({"label": p["label"], "key": p["key"], "seed": p["seed"], "model_job": m["model_job"],
                      "weights_uri": m["weights_uri"], "weights_sha256": m["weights_sha256"],
                      "a0_npz_sha256": a0["npz"][p["key"]], "list_record_sha256": a0["record"][p["key"]]})
    spec = {"format": "p6-e2-model-job/1", "job": job, "program": "audit/eval_programs/e2_ler_fast.py",
            "registered": dict(REGISTERED),
            "threads_per_worker": THREADS_ONE_PAIR if JOB_KIND == "e2_model" else THREADS_PER_WORKER,
            "eval_shim_sha256": EVAL_SHIM_SHA256,
            "a0": {"prefix": a0["prefix"], "lists_json_sha256": a0["lists_sha"],
                   "npz_sha256": {p["key"]: a0["npz"][p["key"]] for p in batch}},
            "pairs": pairs, "created_utc": now()}
    if JOB_KIND != "e2_model":
        spec["pairs_at_once_d9"] = PAIRS_AT_ONCE_D9
    return spec


# ======================================================================================== launch preconditions
def training_queue_active(ctx):
    """Unresolved Google Cloud pushes of the training queue (orchestrator/ledger.jsonl, as p6_queue.state())."""
    pushed = {}
    for r in read_jsonl(ctx.train_ledger):
        e, j = r.get("event"), r.get("job")
        if e == "push":
            pushed[j] = r
        elif e in ("verified", "smoke_verified", "failed", "pilot_e1_done"):
            pushed.pop(j, None)
    return sorted(j for j, r in pushed.items() if r.get("venue") == STUDY_VENUE or str(j).startswith("pilot"))


def queue_processes():
    """Command lines of running p6_queue.py / run_with_capacity_retry.py processes; None if unreadable."""
    try:
        if os.name == "nt":
            rc, out = run(["powershell", "-NoProfile", "-Command",
                           "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"], timeout=120)
        else:
            rc, out = run(["ps", "-eo", "args"], timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if rc != 0:
        return None
    return [l.strip() for l in out.splitlines()
            if ("p6_queue.py" in l or "run_with_capacity_retry.py" in l) and "eval_queue.py" not in l]


def list_p6_vms(ctx):
    """[(name, p6-job label)] of every p6 VM; None if the listing failed."""
    try:
        rc, out = run(gcloud_argv(ctx, "compute", "instances", "list", "--filter=labels.p6-job:*",
                                  "--format=value(name,labels.p6-job)"), timeout=300)
    except Exception:  # noqa: BLE001
        return None
    if rc != 0:
        return None
    vms = []
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 2 and f[0].startswith("p6-"):
            vms.append((f[0], f[1]))
    return vms


def vm_problems(vms, gpu_quota, max_concurrent):
    """Refusal reasons from a VM listing (pure function, unit-tested)."""
    if vms is None:
        return ["cannot list Google Cloud VMs (gcloud compute instances list failed)"]
    probs = []
    train = [n for n, j in vms if j.startswith(TRAIN_VM_PREFIXES)]
    if train:
        probs.append("a training-queue VM is running: %s" % train)
    limit = min(gpu_quota, max_concurrent)
    if len(vms) >= limit:
        probs.append("%d p6 VM(s) exist; limit %d (GPU quota %d, MAX_CONCURRENT_VMS %d)"
                     % (len(vms), limit, gpu_quota, max_concurrent))
    return probs


def settings_override_ok(ctx, path):
    """A copy of study_settings.env whose ONLY change is MAX_CONCURRENT_VMS="2"."""
    a = open(ctx.settings, encoding="utf-8").read().splitlines()
    b = open(path, encoding="utf-8").read().splitlines()
    if len(a) != len(b):
        return False
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    return len(diff) == 1 and diff[0][0].startswith("MAX_CONCURRENT_VMS=") and \
        re.match(r'^MAX_CONCURRENT_VMS="2"(\s|$)', diff[0][1]) is not None


def preflight(ctx, a, skip_gcloud=False):
    probs = []
    if os.path.exists(ctx.eval_halt):
        probs.append("orchestrator/EVAL_HALT.txt exists: %s" % open(ctx.eval_halt, encoding="utf-8").read().strip()[:300])
    act = training_queue_active(ctx)
    if act:
        probs.append("the training queue has unresolved Google Cloud push(es): %s" % act)
    if not a.skip_process_check:
        procs = queue_processes()
        if procs is None:
            probs.append("cannot read the process list (use --skip-process-check only if you checked by hand)")
        elif procs:
            probs.append("a training-queue process runs on this PC: %s" % [p[:120] for p in procs])
    max_conc = int(load_env(a.settings_override or ctx.settings).get("MAX_CONCURRENT_VMS", "1"))
    if a.gpu_quota == 2:
        if not a.settings_override or not settings_override_ok(ctx, a.settings_override):
            probs.append("--gpu-quota 2 needs --settings-override: a copy of gcp_kit/study_settings.env whose only change "
                         "is MAX_CONCURRENT_VMS=\"2\" (the registered file says 1; run_job.sh counts every p6 VM)")
        dev = a.deviation or ""
        if not dev or not os.path.exists(ctx.deviations) or dev not in open(ctx.deviations, encoding="utf-8").read():
            probs.append("--gpu-quota 2 needs --deviation \"<heading text>\" of an entry in osf_registration/DEVIATIONS_LOG.md "
                         "(Section 8.7 registers at most one VM at a time)")
    if not skip_gcloud:
        probs += vm_problems(list_p6_vms(ctx), a.gpu_quota, max_conc)
    if not os.path.isfile(ctx.job_sh):
        probs.append("gcp_kit/jobs/%s/job.sh missing" % JOB_KIND)
    elif not getattr(a, "smoke_a0", False):
        ss = smoke_status(ctx, eval_state(ctx))
        if not ss["pass_current"] and not next_job_action(eval_state(ctx)):
            probs.append("no PASS smoke verdict for the current job script gcp_kit/jobs/%s/job.sh (%s...): run "
                         "`launch --smoke-a0 --execute` and `smoke-verdict` first" % (JOB_KIND, ss["job_sh_sha256"][:12]))
        if JOB_KIND != "e2_model" and not next_job_action(eval_state(ctx)):    # Section 6.2: "registered as a dated note
            note = open(ctx.deviations, encoding="utf-8").read() if os.path.exists(ctx.deviations) else ""     # before"
            if not ss["job_sh_sha256"] or ss["job_sh_sha256"] not in note:
                probs.append("no dated note for this job script: osf_registration/DEVIATIONS_LOG.md must name "
                             "gcp_kit/jobs/%s/job.sh with its SHA-256 (%s) before a fine-tuned model is evaluated with it "
                             "(Section 6.2, any further speed-up)" % (JOB_KIND, ss["job_sh_sha256"]))
    shim = os.path.join(ctx.root, "eval_shim", "sitecustomize.py")
    if not os.path.isfile(shim) or sha256_file(shim) != EVAL_SHIM_SHA256:
        probs.append("eval_shim/sitecustomize.py missing or not the reviewed file (975f8812...)")
    elif EVAL_SHIM_SHA256 not in open(ctx.job_sh, encoding="utf-8").read():
        probs.append("job.sh does not carry the reviewed eval shim hash")
    return probs


# ======================================================================================== commands
# A command is a dict: desc, argv, cwd (None = here), env (extra environment or None), row (eval_ledger row appended
# after it succeeds, or None).  argv[0] == "<write>" writes the job spec.
def C(desc, argv, cwd=None, env=None, row=None):
    return {"desc": desc, "argv": argv, "cwd": cwd, "env": env, "row": row}


def run_commands(ctx, job, att, hours, prov, a):
    env = {"P6_SETTINGS": os.path.abspath(a.settings_override)} if (a.gpu_quota == 2 and a.settings_override) else None
    return [C("launch (registered run_job.sh: cost_guard bound, max-run-duration, VM count)",
              ["bash", "run_job.sh", "--job", job, "--attempt", str(att), "--hours", "%.2f" % hours,
               "--machine-type", MACHINE, "--provisioning", prov, "--watch"], ctx.kit, env)]


def plan_next(ctx, a):
    """Decides the next action and returns it with its commands (nothing runs here)."""
    reg = registered_lists(ctx)
    mods = models(ctx)
    a0 = a0_state(ctx)
    st = eval_state(ctx)
    act = next_job_action(st)
    b = bucket(ctx)
    res = {"models": mods, "a0": a0, "state": st, "action": None, "commands": [], "notes": []}
    if act:
        job, what, att, why = act
        res["action"] = {"kind": what, "job": job, "attempt": att, "why": why}
        if what == "relaunch":
            j = st["jobs"][job]
            spec = json.load(open(os.path.join(ctx.root, j["spec_path"]), encoding="utf-8"))
            left = []
            for p in spec["pairs"]:
                if "%s:%s" % (p["label"], p["key"]) not in st["done"]:
                    _s, d, pp = reg[p["key"]]
                    left.append({"d": d, "p": pp, "est_h": EST_L4_H[(d, pp)]})
            hours = run_hours(left)
            prov, why_fb = relaunch_provisioning(j)
            if why_fb:
                res["notes"].append(why_fb)
            if a.provisioning in ("standard", "spot"):
                prov = a.provisioning
            m = Money(ctx)
            res["action"].update({"hours": hours, "provisioning": prov, "money": m.report(hours, prov),
                                  "pairs_left": len(left), "spec_path": j["spec_path"]})
            res["commands"] = run_commands(ctx, job, att, hours, prov, a)
        elif what == "collect":
            res["commands"] = [C("collect the attempt", [sys.executable, "-B", os.path.abspath(__file__), "collect",
                                                         "--job", job, "--attempt", str(att), "--execute"])]
        elif what == "watch":
            res["commands"] = [C("follow the VM and close the attempt in cost_guard",
                                 ["bash", "run_job.sh", "--job", job, "--attempt", str(att), "--watch-only"], ctx.kit)]
        return res
    if a0 is None:
        res["notes"].append("no e2_a0_merged row yet: A0's lists are not merged (kaggle/notebook_e2_a0, merge_e2_a0.py)")
        return res
    if getattr(a, "smoke_a0", False):
        return plan_smoke(ctx, a, reg, a0, st, res)
    cands = candidates(ctx, mods, reg, a0, st)
    m = Money(ctx)
    reserve = 0.0 if a.no_p3_reserve else p3_reserve(cands, m.hourly_std)
    def fits(pairs, extra):
        if a.provisioning == "auto":                                     # the bound of the provisioning it will get
            bp = "spot" if all(pair_kind(x) == "short" for x in pairs) else "standard"
        else:
            bp = a.provisioning
        return m.est(run_hours(pairs), bp)["max_cost_eur"] + extra <= m.headroom
    batch = build_batch(cands, a.max_batch_hours, fits, reserve)
    res["candidates"], res["p3_reserve_eur"] = cands, reserve
    if not batch:
        avail = [p for p in cands if p.get("available")]
        if avail:
            res["notes"].append("the next available pair does not fit under the 95 %% stop (headroom %.2f EUR, reserve for "
                                "the d >= 11 lists %.2f EUR): Section 10 rule, the remaining %d available pair(s) go to "
                                "Kaggle T4 with the frozen e2_ler.py (claim-kaggle)" % (m.headroom, reserve, len(avail)))
        else:
            res["notes"].append("nothing available now (%d pair(s) wait for A0's lists or for models)" % len(cands))
        return res
    lam, sh, npre = spot_rate(ctx)
    if a.provisioning == "auto":
        prov, det = policy_provisioning(batch, lam, m.hourly_std, m.hourly_spot)
    else:
        prov, det = a.provisioning, {"reason": "set by --provisioning"}
    det.update({"spot_window_h": 72, "spot_hours_in_window": round(sh, 2), "preemptions_in_window": npre})
    job = "e2m-b%03d" % (st["n_jobs"] + 1)
    hours = run_hours(batch)
    spec = spec_for(ctx, job, batch, mods, a0)
    spec_local = os.path.join(ctx.jobs_dir, job, "E2_JOB.json")
    res["action"] = {"kind": "new", "job": job, "attempt": 1, "hours": hours, "provisioning": prov,
                     "provisioning_detail": det, "money": m.report(hours, prov), "batch": batch, "spec": spec,
                     "spec_path": os.path.relpath(spec_local, ctx.root), "p3_reserve_eur": reserve}
    cmds = []
    if (a0["prefix"], a0["lists_sha"]) not in st["a0_uploaded"]:
        srcs = [a0["lists_path"]] + [os.path.join(a0["out"], SEALED, "A0__%s.npz" % k) for k in sorted(a0["npz"])]
        cmds.append(C("upload A0's lists.json and A0 files (private bucket; the sealed per-list timing files are NOT "
                      "uploaded)", gcloud_argv(ctx, "storage", "cp") + srcs + [a0["prefix"] + "/"],
                      row={"event": "e2_model_a0_inputs_uploaded", "prefix": a0["prefix"],
                           "lists_json_sha256": a0["lists_sha"], "npz_sha256": a0["npz"],
                           "merged_out": os.path.relpath(a0["out"], ctx.root)}))
    for lab in sorted({p["label"] for p in batch}):
        mm = res["models"][lab]
        if mm["kind"] == "rep" and (mm["weights_uri"], mm["weights_sha256"]) not in st["weights_uploaded"]:
            cmds.append(C("upload the cross-venue model %s (Kaggle-trained; private bucket only)" % lab,
                          gcloud_argv(ctx, "storage", "cp", mm["local_weights"], mm["weights_uri"]),
                          row={"event": "e2_model_weights_uploaded", "uri": mm["weights_uri"],
                               "sha256": mm["weights_sha256"], "model_job": mm["model_job"]}))
    cmds.append(C("write the job spec locally", ["<write>", spec_local]))
    cmds.append(C("upload the job spec", gcloud_argv(ctx, "storage", "cp", spec_local,
                                                     "gs://%s/jobs/%s/spec/E2_JOB.json" % (b, job))))
    cmds.append(C("stage the job script (registered stage_inputs.sh, unchanged)",
                  ["bash", "stage_inputs.sh", "--job", "%s:%s" % (job, JOB_KIND)], ctx.kit))
    cmds += run_commands(ctx, job, 1, hours, prov, a)
    res["commands"] = cmds
    return res


A0_WEIGHTS_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
A0_WEIGHTS_SHA = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"


def plan_smoke(ctx, a, reg, a0, st, res):
    """ONE pair: the released model A0 evaluated by the job exactly like a fine-tuned model, on the shortest merged
    list (d = 9, p = 0.006).  Its per-shot arrays must equal A0's own file bit for bit (decisions are f64-exact): a test
    of the job's wiring on the study machine before any fine-tuned model is evaluated.  A0 only: nothing blind."""
    keys = sorted(k for k in a0["npz"] if reg[k][1] == 9 and reg[k][2] == "0.006")
    if not keys:
        res["notes"].append("smoke: no merged d = 9, p = 0.006 list yet")
        return res
    key = keys[0]
    smoke_keys = [key]
    if JOB_KIND != "e2_model":      # pairs at once: two medium and two short lists, so that lanes overlap for real
        mid = sorted(k for k in a0["npz"] if reg[k][1] == 9 and reg[k][2] == "0.003")
        if len(mid) < 2 or len(keys) < 2:
            res["notes"].append("smoke: fewer than two merged lists at d = 9, p = 0.003 or 0.006")
            return res
        smoke_keys = [mid[0], keys[0], mid[1], keys[1]]
    n = sum(1 for j in st["jobs"] if j.startswith("e2m-smoke"))
    job = "e2m-smoke%02d" % (n + 1)
    b = bucket(ctx)
    mods = {SMOKE_LABEL: {"label": SMOKE_LABEL, "model_job": "released-a0", "weights_sha256": A0_WEIGHTS_SHA,
                          "weights_uri": "gs://%s/data/nvidia/%s" % (b, A0_WEIGHTS_NAME), "kind": "smoke"}}
    batch = [{"label": SMOKE_LABEL, "key": k, "seed": reg[k][0], "d": reg[k][1], "p": reg[k][2], "cls": "SMOKE",
              "est_h": EST_L4_H[(reg[k][1], reg[k][2])]} for k in smoke_keys]
    m = Money(ctx)
    prov = a.provisioning if a.provisioning != "auto" else "spot"     # short pair (decision A)
    hours = run_hours(batch)
    spec_local = os.path.join(ctx.jobs_dir, job, "E2_JOB.json")
    res["models"] = mods
    res["action"] = {"kind": "new", "job": job, "attempt": 1, "hours": hours, "provisioning": prov,
                     "provisioning_detail": {"reason": "smoke test (short)"}, "money": m.report(hours, prov),
                     "batch": batch, "spec": spec_for(ctx, job, batch, mods, a0),
                     "spec_path": os.path.relpath(spec_local, ctx.root), "p3_reserve_eur": 0.0}
    cmds = []
    if (a0["prefix"], a0["lists_sha"]) not in st["a0_uploaded"]:
        srcs = [a0["lists_path"]] + [os.path.join(a0["out"], SEALED, "A0__%s.npz" % k) for k in sorted(a0["npz"])]
        cmds.append(C("upload A0's lists.json and A0 files (private bucket)", gcloud_argv(ctx, "storage", "cp") + srcs +
                      [a0["prefix"] + "/"], row={"event": "e2_model_a0_inputs_uploaded", "prefix": a0["prefix"],
                                                 "lists_json_sha256": a0["lists_sha"], "npz_sha256": a0["npz"],
                                                 "merged_out": os.path.relpath(a0["out"], ctx.root)}))
    cmds.append(C("write the job spec locally", ["<write>", spec_local]))
    cmds.append(C("upload the job spec", gcloud_argv(ctx, "storage", "cp", spec_local,
                                                     "gs://%s/jobs/%s/spec/E2_JOB.json" % (b, job))))
    cmds.append(C("stage the job script", ["bash", "stage_inputs.sh", "--job", "%s:%s" % (job, JOB_KIND)], ctx.kit))
    cmds += run_commands(ctx, job, 1, hours, prov, a)
    res["commands"] = cmds
    return res


def cmd_smoke_verdict(ctx, a):
    """A0SMOKE's per-shot file vs A0's own file: prints only whether each array is identical."""
    st = eval_state(ctx)
    j = st["jobs"].get(a.job)
    if not j or not a.job.startswith("e2m-smoke"):
        raise Refused("not a smoke job: %s" % a.job)
    spec = json.load(open(os.path.join(ctx.root, j["spec_path"]), encoding="utf-8"))
    a0 = a0_state(ctx)
    missing = ["%s:%s" % (sp["label"], sp["key"]) for sp in spec["pairs"]
               if "%s:%s" % (sp["label"], sp["key"]) not in st["done"]]
    if missing:
        raise Refused("smoke pair(s) without a verified marker yet: %s" % missing)
    plan = []
    for sp in spec["pairs"]:
        rdir = os.path.join(ctx.runs, "smoke", a.job) if len(spec["pairs"]) == 1 else \
            os.path.join(ctx.runs, "smoke", a.job, sp["key"])
        argv = gcloud_argv(ctx, "storage", "rsync", "-r", "gs://%s/eval_results/e2_model/%s__%s"
                           % (bucket(ctx), sp["label"], sp["key"]), rdir)
        print("+ " + show(argv))
        plan.append((sp, rdir, argv))
    if not a.execute:
        print("(nothing run: add --execute)")
        return 0
    import numpy as np
    same_all, ok = {}, True
    for sp, rdir, argv in plan:
        os.makedirs(rdir, exist_ok=True)
        rc, out = run(argv, timeout=1800)
        if rc != 0:
            raise Refused("download failed: %s" % out[-300:])
        z = np.load(os.path.join(rdir, SEALED, "%s__%s.npz" % (sp["label"], sp["key"])))
        r = np.load(os.path.join(a0["out"], SEALED, "A0__%s.npz" % sp["key"]))
        same = {k: bool(np.array_equal(z[k], r[k]))
                for k in ("pipe", "pm", "w", "empty", "shots", "raw_events", "res_events")}
        same_all[sp["key"]] = same
        ok = ok and all(same.values())
        print("smoke %s %s: per-shot arrays identical to A0's own file: %s %s"
              % (a.job, sp["key"], all(same.values()), json.dumps(same, sort_keys=True)))
    first = spec["pairs"][0]["key"]
    row = {"job": a.job, "key": first, "identical": same_all[first], "verdict": "PASS" if ok else "FAIL",
           "job_sh_sha256": smoke_job_sha(j)}
    if len(spec["pairs"]) > 1:
        row["identical_by_key"] = same_all
    append_eval(ctx, "e2_model_smoke_verdict", **row)
    return 0 if ok else 3


def smoke_job_sha(j):
    """SHA-256 of the job script of a job's LAST push row (the attempt whose pairs were collected)."""
    if not j or not j.get("pushes"):
        return None
    return j["pushes"][max(j["pushes"])].get("job_sh_sha256")


def smoke_status(ctx, st):
    """The last smoke job OF THE JOB SCRIPT ON DISK NOW (JOB_KIND) and its verdict: a changed job script has no
    smoke job yet, so it evaluates no model before its own smoke test."""
    jobs = sorted(j for j in st["jobs"] if j.startswith("e2m-smoke"))
    here = sha256_file(ctx.job_sh) if os.path.isfile(ctx.job_sh) else ""
    cur = [j for j in jobs if smoke_job_sha(st["jobs"][j]) == here]      # smoke jobs of the script on disk now
    job = cur[-1] if cur else None
    verdicts = [r for r in read_jsonl(ctx.eval_ledger)
                if r.get("event") == "e2_model_smoke_verdict" and job and r.get("job") == job]
    verdict = verdicts[-1].get("verdict") if verdicts else None
    spec_pairs = st["jobs"][job].get("spec_pairs", []) if job else []
    return {"job": job, "all_done": bool(spec_pairs) and all(p in st["done"] for p in spec_pairs),
            "verdict": verdict, "job_sh_sha256": here, "pass_current": verdict == "PASS"}


def print_plan(ctx, res):
    act = res["action"]
    for n in res["notes"]:
        print("NOTE: " + n)
    if not act:
        return
    print("NEXT: %s %s attempt %s" % (act["kind"], act["job"], act["attempt"]) + (" -- " + act["why"] if act.get("why") else ""))
    if act["kind"] in ("new", "relaunch"):
        m = act["money"]
        print("  run_job --hours %.2f (planning estimate x uncertainty + set-up; max-run-duration = x 1.20), %s VM"
              % (act["hours"], act["provisioning"]))
        print("  cost_guard: spend %.2f EUR -> headroom %.2f EUR under the 95 %% stop (%.2f, after the fixed reserve); "
              "this attempt: estimate %.2f EUR, hard bound %.2f EUR" % (m["spend"], m["headroom"], m["stop"],
                                                                     m["est"]["est_cost_eur"], m["est"]["max_cost_eur"]))
        for pb in m["prices_problems"]:
            print("  WARNING: %s" % pb)
        if act.get("provisioning_detail"):
            print("  provisioning: %s" % json.dumps(act["provisioning_detail"], sort_keys=True))
    if act["kind"] == "new":
        print("  reserve kept for the d >= 11 lists (class P3) when P4 pairs are taken: %.2f EUR" % act["p3_reserve_eur"])
        print("  pairs (label, list, class, planning hours):")
        for p in act["batch"]:
            print("    %-14s %-18s %s %.2f h" % (p["label"], p["key"], p["cls"], p["est_h"]))
    print("COMMANDS (run only with --execute):")
    for c in res["commands"]:
        print("  # " + c["desc"])
        print("  " + show(c["argv"], c["cwd"], c["env"]))


def cmd_status(ctx, a):
    reg = registered_lists(ctx)
    mods = models(ctx)
    a0 = a0_state(ctx)
    st = eval_state(ctx)
    req = required_pairs(mods, reg, explore_on(ctx))
    busy = open_pairs(st)
    print("E2 job in force: gcp_kit/jobs/%s/job.sh (prepared: %s; orchestrator/E2_TWO_AT_ONCE_ON.txt names its script: %s)"
          % (JOB_KIND, PREPARED_KIND, two_at_once_on(ctx.root)))
    print("verified models usable for evaluation: %d (%s)" % (len(mods), ", ".join(sorted(mods)) or "-"))
    print("A0 merged lists: %s" % ("none" if a0 is None else "%d of %d registered (lists.json %s...)" %
                                   (len(a0["npz"]), len(reg), a0["lists_sha"][:16])))
    by = {}
    for p in req:
        k = "%s:%s" % (p["label"], p["key"])
        s = ("done" if k in st["done"] else "kaggle" if k in st["claimed"] else "open_job" if k in busy else
             "ready" if (a0 and p["key"] in a0["npz"]) else "waits_for_A0")
        by.setdefault(p["cls"], {}).setdefault(s, 0)
        by[p["cls"]][s] += 1
    for c in sorted(by):
        print("  %s: %s" % (c, json.dumps(by[c], sort_keys=True)))
    for job, j in sorted(st["jobs"].items()):
        last = max(j["pushes"]) if j["pushes"] else None
        print("  job %s: attempts %s, last end %s, closed %s" % (job, sorted(j["pushes"]),
              (j["ends"].get(last) or {}).get("status"), j["closed"]))
    try:
        m = Money(ctx)
        print("money: spend %.2f EUR, headroom under the 95 %% stop %.2f EUR (standard %.4f EUR/h, Spot %.4f EUR/h)"
              % (m.spend, m.headroom, m.hourly_std, m.hourly_spot))
        for pb in m.prices_problems:
            print("  WARNING: %s" % pb)
    except Exception as exc:  # noqa: BLE001
        print("money: unreadable (%s)" % exc)
    lam, sh, npre = spot_rate(ctx)
    print("Spot, last 72 h: %d preemption(s) in %.2f Spot VM-hours -> %s per hour" % (
        npre, sh, "n/a" if lam is None else "%.2f" % lam))
    if os.path.exists(ctx.eval_halt):
        print("EVAL_HALT.txt: " + open(ctx.eval_halt, encoding="utf-8").read().strip())
    return 0


def cmd_plan(ctx, a):
    res = plan_next(ctx, a)
    print_plan(ctx, res)
    if res["action"] and res["action"]["kind"] in ("new", "relaunch"):
        probs = preflight(ctx, a, skip_gcloud=a.skip_gcloud)
        if probs:
            print("A LAUNCH NOW WOULD BE REFUSED:")
            for p in probs:
                print("  - " + p)
    return 0


def halt(ctx, reason):
    with open(ctx.eval_halt, "a", encoding="utf-8") as f:
        f.write("%s %s\n" % (now(), reason))
    append_eval(ctx, "e2_model_halt", reason=reason)
    print("STOPPED FOR A HUMAN: %s (remove orchestrator/EVAL_HALT.txt after fixing)" % reason)
    return 4


def gcp_status(ctx, job, att):
    rc, out = run(gcloud_argv(ctx, "storage", "cat", "gs://%s/jobs/%s/status/attempt-%d.txt" % (bucket(ctx), job, att)),
                  timeout=180)
    return out.split()[0] if rc == 0 and out.strip() else "unknown"


def launched_in_cost_ledger(ctx, job, att):
    if not os.path.exists(ctx.gcp_ledger):
        return False
    with open(ctx.gcp_ledger, encoding="utf-8", newline="") as f:
        return any(r.get("event") == "launch" and r.get("job_id") == job and str(r.get("attempt")) == str(att)
                   for r in csv.DictReader(f))


def attempt_outcome(launched, status, out):
    """Status of an attempt for the ledger (pure function, unit-tested)."""
    if launched:
        return status
    if GUARD_NO in out:
        return "guard_refused"
    return "no_vm_stockout" if STOCKOUT in out else "no_vm"


def cmd_launch(ctx, a):
    res = plan_next(ctx, a)
    print_plan(ctx, res)
    act = res["action"]
    if not act:
        return 0
    if act["kind"] == "halt":
        return halt(ctx, "%s: %s" % (act["job"], act["why"])) if a.execute else 4
    if not a.execute:
        print("(nothing run: add --execute)")
        return 0
    if act["kind"] == "collect":
        return cmd_collect(ctx, argparse.Namespace(job=act["job"], attempt=act["attempt"], execute=True,
                                                   download_sealed=False))
    if act["kind"] == "watch":
        print("Follow it first: " + show(res["commands"][0]["argv"], res["commands"][0]["cwd"]))
        return 4
    probs = preflight(ctx, a)
    if probs:
        print("REFUSED:")
        for p in probs:
            print("  - " + p)
        return 3
    job, att = act["job"], act["attempt"]
    spec_abs = os.path.join(ctx.root, act["spec_path"])
    for c in res["commands"]:
        argv = c["argv"]
        if argv[0] == "<write>":
            os.makedirs(os.path.dirname(argv[1]), exist_ok=True)
            if os.path.exists(argv[1]):
                raise Refused("spec %s already exists (job ids are never reused)" % argv[1])
            with open(argv[1], "w", encoding="utf-8", newline="\n") as f:
                json.dump(act["spec"], f, indent=1, sort_keys=True)
            print("wrote %s (sha256 %s)" % (os.path.relpath(argv[1], ctx.root), sha256_file(argv[1])))
            continue
        if argv[0] == "bash" and "run_job.sh" in argv:
            pairs = ["%s:%s" % (p["label"], p["key"]) for p in json.load(open(spec_abs, encoding="utf-8"))["pairs"]]
            stn = eval_state(ctx)                          # review (7): claims re-checked right before the push row
            other_open = set()
            for jn, jj in stn["jobs"].items():
                if jn != job and not jj["closed"]:
                    other_open.update(jj.get("spec_pairs", []))
            clash = [p for p in pairs if p in stn["claimed"] or p in other_open]
            if clash:
                raise Refused("pair(s) claimed for Kaggle or in another open job since planning: %s (nothing launched)"
                              % clash)
            append_eval(ctx, "e2_model_push", job=job, attempt=att, hours=act["hours"], provisioning=act["provisioning"],
                        machine_type=MACHINE, spec_path=act["spec_path"].replace("\\", "/"),
                        spec_sha256=sha256_file(spec_abs), job_sh_sha256=sha256_file(ctx.job_sh), pairs=pairs,
                        a0_lists_json_sha256=json.load(open(spec_abs, encoding="utf-8"))["a0"]["lists_json_sha256"],
                        est_cost_eur=act["money"]["est"]["est_cost_eur"],
                        max_cost_eur=act["money"]["est"]["max_cost_eur"], gpu_quota=a.gpu_quota,
                        settings_override=bool(c["env"]), deviation=a.deviation)
            env = dict(os.environ)
            env.update(c["env"] or {})
            print("+ " + show(argv, c["cwd"], c["env"]))
            rc, out = run(argv, cwd=c["cwd"], env=env)
            launched = launched_in_cost_ledger(ctx, job, att)
            status = attempt_outcome(launched, gcp_status(ctx, job, att) if launched else None, out)
            tail = "\n".join(out.splitlines()[-12:])
            append_eval(ctx, "e2_model_attempt_end", job=job, attempt=att, rc=rc, status=status, tail=tail[-600:])
            if status in VM_STATUSES:            # every attempt that had a VM is collected (markers probed)
                return cmd_collect(ctx, argparse.Namespace(job=job, attempt=att, execute=True, download_sealed=False))
            return 3 if status == "guard_refused" else 0
        print("+ " + show(argv, c["cwd"]))
        rc, out = run(argv, cwd=c["cwd"], timeout=3600)
        if rc != 0:
            print(out[-1500:])
            raise Refused("step failed (%s): nothing launched" % c["desc"])
        if c["row"]:
            row = dict(c["row"])
            ev = row.pop("event")
            append_eval(ctx, ev, **row)
    return 0


def verify_marker(M, spec_pair, a0_lists_sha):
    """PAIR_DONE.json of the VM vs the spec and the registration (pure function, unit-tested)."""
    probs = []
    at_once = M.get("pairs_at_once", 1)       # the one-at-a-time job writes no such field
    if JOB_KIND == "e2_model":
        ok_at_once = "pairs_at_once" not in M
    else:                                     # several at once only for a list at d = 9
        ok_at_once = at_once == 1 or (at_once == PAIRS_AT_ONCE_D9 and "_d9_" in spec_pair["key"])
    if not ok_at_once:
        probs.append("pairs_at_once")
    threads = THREADS_ONE_PAIR if at_once == 1 else THREADS_PER_WORKER
    for k, want in (("label", spec_pair["label"]), ("key", spec_pair["key"]), ("weights_sha256", spec_pair["weights_sha256"]),
                    ("a0_npz_sha256", spec_pair["a0_npz_sha256"]), ("list_record_sha256", spec_pair["list_record_sha256"]),
                    ("program_sha256", REGISTERED["audit/eval_programs/e2_ler_fast.py"]),
                    ("code_manifest_sha256", REGISTERED["code_manifest_sha256"]), ("a0_lists_json_sha256", a0_lists_sha),
                    ("gpu", "NVIDIA L4"), ("threads_per_worker", threads), ("accelerated_program_used", True),
                    ("eval_shim_sha256", EVAL_SHIM_SHA256),
                    ("all_checks_pass", True)):
        if M.get(k) != want:
            probs.append(k)
    if (M.get("engine") or {}) != {"X": "cudnn", "Z": "cudnn"}:
        probs.append("engine")
    if not M.get("checks") or not all(v is True for v in M["checks"].values()):
        probs.append("checks")
    for need in ("%s/%s__%s.npz" % (SEALED, spec_pair["label"], spec_pair["key"]),
                 "%s/summary_%s.json" % (SEALED, spec_pair["label"]), "%s/e2_stdout.txt" % SEALED):
        if need not in (M.get("files_sha256") or {}):
            probs.append("file " + need)
    return probs


def cmd_collect(ctx, a):
    """Downloads jobs/<job>/out (identity, statuses), then PROBES the bucket for every spec pair's PAIR_DONE.json (so
    pairs finished before a timeout or preemption count), verifies each marker and records it.  Review m7: a session
    manifest without the recorded spec hash fails."""
    job, att = a.job, int(a.attempt)
    st = eval_state(ctx)
    j = st["jobs"].get(job)
    if not j:
        raise Refused("job %s was never pushed by eval_queue.py" % job)
    spec_p = os.path.join(ctx.root, j["spec_path"])
    spec = json.load(open(spec_p, encoding="utf-8"))
    b = bucket(ctx)
    dest = os.path.join(ctx.runs, job, "attempt%d" % att)
    cmd = gcloud_argv(ctx, "storage", "rsync", "-r", "gs://%s/jobs/%s/out" % (b, job), dest + ".partial")
    print("+ " + show(cmd))
    if not a.execute:
        print("(nothing run: add --execute)")
        return 0
    if os.path.isdir(dest) and os.listdir(dest):
        raise Refused("refusing to download into a non-empty folder: %s" % os.path.relpath(dest, ctx.root))
    os.makedirs(dest + ".partial", exist_ok=True)
    rc, out = run(cmd, timeout=3600)
    if os.path.isdir(dest):
        os.rmdir(dest)
    os.rename(dest + ".partial", dest)
    man_p = os.path.join(dest, "SESSION_MANIFEST_attempt%d.json" % att)
    M = json.load(open(man_p, encoding="utf-8")) if os.path.exists(man_p) else None
    if M is not None and M.get("spec_sha256") != sha256_file(spec_p):
        return halt(ctx, "%s attempt %d: the session manifest does not carry the spec hash recorded at push" % (job, att))
    by = {"%s:%s" % (r["label"], r["key"]): r for r in (M or {}).get("pairs", [])}
    done_now, failed_now = [], []
    for sp in spec["pairs"]:
        k = "%s:%s" % (sp["label"], sp["key"])
        if k in st["done"]:
            continue
        mdir = os.path.join(ctx.runs, "markers", "%s__%s" % (sp["label"], sp["key"]))
        os.makedirs(mdir, exist_ok=True)
        mp = os.path.join(mdir, "PAIR_DONE.json")
        rc, out = run(gcloud_argv(ctx, "storage", "cp", "gs://%s/eval_results/e2_model/%s__%s/PAIR_DONE.json"
                                  % (b, sp["label"], sp["key"]), mp), timeout=600)
        if rc == 0 and os.path.exists(mp):
            MK = json.load(open(mp, encoding="utf-8"))
            probs = verify_marker(MK, sp, spec["a0"]["lists_json_sha256"])
            if probs:
                failed_now.append((k, "marker_checks:" + ",".join(probs)))
                continue
            append_eval(ctx, "e2_model_pair_done", label=sp["label"], key=sp["key"], job=MK.get("job"),
                        attempt=MK.get("attempt"), marker_sha256=sha256_file(mp), files_sha256=MK["files_sha256"],
                        weights_sha256=MK["weights_sha256"], list_record_sha256=MK["list_record_sha256"],
                        a0_lists_json_sha256=MK["a0_lists_json_sha256"], program="audit/eval_programs/e2_ler_fast.py",
                        gpu=MK.get("gpu"), engine=MK.get("engine"), venue="gcp-l4x1",
                        **({"exploratory": True} if is_explore_pair(sp["label"], sp["key"]) else {}))
            done_now.append(k)
            if a.download_sealed:
                rdir = os.path.join(ctx.runs, "results", "%s__%s" % (sp["label"], sp["key"]))
                rc2, _o = run(gcloud_argv(ctx, "storage", "rsync", "-r", "gs://%s/eval_results/e2_model/%s__%s"
                                          % (b, sp["label"], sp["key"]), rdir), timeout=3600)
                ok = rc2 == 0 and all(os.path.isfile(os.path.join(rdir, *rel.split("/"))) and
                                      sha256_file(os.path.join(rdir, *rel.split("/"))) == h
                                      for rel, h in MK["files_sha256"].items())
                print("  sealed copy of %s: %s" % (k, "verified" if ok else "NOT verified"))
            continue
        r = by.get(k)
        if r is not None and r.get("status") not in ("done", "done_earlier"):
            fails = [n for n, v in ((r.get("checks") or {}).get("checks") or {}).items() if v is not True]
            failed_now.append((k, "%s exit=%s %s" % (r["status"], r.get("exit_code"), ",".join(fails))))
    for k, why in failed_now:
        lab, key = k.split(":", 1)
        append_eval(ctx, "e2_model_pair_failed", label=lab, key=key, job=job, attempt=att, reason=why[:300])
    append_eval(ctx, "e2_model_collected", job=job, attempt=att, manifest_sha256=sha256_file(man_p) if M is not None
                else None, session_status=(M or {}).get("status", "MISSING"), done=done_now,
                failed=[k for k, _ in failed_now])
    st2 = eval_state(ctx)
    if all("%s:%s" % (p["label"], p["key"]) in st2["done"] for p in spec["pairs"]):
        append_eval(ctx, "e2_model_job_closed", job=job, attempt=att)
    print("collected %s attempt %d: %d pair(s) newly done, %d failed" % (job, att, len(done_now), len(failed_now)))
    return 0


def cmd_claim_kaggle(ctx, a):
    reg = registered_lists(ctx)
    mods = models(ctx)
    st = eval_state(ctx)
    want = {"%s:%s" % (p["label"], p["key"]) for p in required_pairs(mods, reg)}
    pairs = [x.strip() for x in a.pairs.split(",") if x.strip()]
    bad = [p for p in pairs if p not in want or p in st["done"] or p in st["claimed"] or p in open_pairs(st)]
    if bad:
        raise Refused("not claimable (unknown, done, claimed or in an open Google Cloud job): %s" % bad)
    print("claim for Kaggle session %s (frozen e2_ler.py --role model on T4): %s" % (a.session, pairs))
    if a.execute:
        append_eval(ctx, "e2_model_kaggle_claim", session=a.session, pairs=pairs, program="eval_programs/e2_ler.py (frozen)",
                    program_sha256=REGISTERED["audit/eval_programs/e2_ler.py"])
    return 0


def cmd_release_kaggle(ctx, a):
    """Review M2: release the claims of a Kaggle session that produced no output (pairs not done)."""
    st = eval_state(ctx)
    pairs = sorted(p for p, sess in st["claimed"].items() if sess == a.session and p not in st["done"])
    if not pairs:
        raise Refused("session %s holds no open claim" % a.session)
    if not (a.reason or "").strip():
        raise Refused("release-kaggle needs --reason")
    print("release the claims of session %s: %s" % (a.session, pairs))
    if a.execute:
        append_eval(ctx, "e2_model_kaggle_release", session=a.session, pairs=pairs, reason=a.reason.strip())
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("status", "plan", "launch", "collect", "claim-kaggle", "release-kaggle",
                                    "smoke-verdict"))
    ap.add_argument("--reason", default=None)
    ap.add_argument("--smoke-a0", action="store_true", help="plan/launch the one-pair A0 smoke job instead of a batch")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--max-batch-hours", type=float, default=13.0)
    ap.add_argument("--provisioning", choices=("auto", "standard", "spot"), default="auto")
    ap.add_argument("--gpu-quota", type=int, choices=(1, 2), default=1)
    ap.add_argument("--settings-override", default=None)
    ap.add_argument("--deviation", default=None)
    ap.add_argument("--skip-gcloud", action="store_true", help="plan only: do not list VMs")
    ap.add_argument("--skip-process-check", action="store_true")
    ap.add_argument("--no-p3-reserve", action="store_true")
    ap.add_argument("--job")
    ap.add_argument("--attempt", type=int)
    ap.add_argument("--download-sealed", action="store_true")
    ap.add_argument("--session")
    ap.add_argument("--pairs")
    ap.add_argument("--root", default=DEFAULT_ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    ctx = Ctx(a.root)
    try:
        if a.cmd == "status":
            return cmd_status(ctx, a)
        if a.cmd == "plan":
            return cmd_plan(ctx, a)
        if a.cmd == "launch":
            return cmd_launch(ctx, a)
        if a.cmd == "collect":
            if not a.job or not a.attempt:
                raise Refused("collect needs --job and --attempt")
            return cmd_collect(ctx, a)
        if a.cmd == "smoke-verdict":
            if not a.job:
                raise Refused("smoke-verdict needs --job")
            return cmd_smoke_verdict(ctx, a)
        if a.cmd == "release-kaggle":
            if not a.session:
                raise Refused("release-kaggle needs --session")
            return cmd_release_kaggle(ctx, a)
        if a.cmd == "claim-kaggle":
            if not a.session or not a.pairs:
                raise Refused("claim-kaggle needs --session and --pairs")
            return cmd_claim_kaggle(ctx, a)
    except Refused as exc:
        print("REFUSED: %s" % exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
