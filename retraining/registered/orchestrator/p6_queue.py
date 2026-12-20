#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
p6_queue.py -- local orchestrator of the study's training runs, on EITHER study venue:
  kaggle-t4x2      Kaggle T4 x2 (world size 2), private notebooks pushed with the official CLI (`python -m kaggle`);
  gcp-l4x1-shared  Google Cloud g2-standard-8, world size 2 as two ranks sharing one L4 (patch P7), through
                   gcp_kit/stage_inputs.sh and gcp_kit/run_job.sh (one VM at a time).
The study venue is orchestrator/STUDY_VENUE.txt (written once, before registration, after the shared-GPU smoke test;
preregistration Section 8.1); the replication runs of the cross-venue check (Section 8.8) go to the other venue.  Standard library only; never reads ~/.kaggle.

Commands
  dry-run [--venue V] [--quota-remaining H] [--with-quota]   the whole plan of launches and expected hours; launches NOTHING
  status                                                     what the ledger says
  prepare-inputs [--execute]      Kaggle only: build the private input dataset (refused after the first study push)
  smoke --execute                 ONE short Kaggle test of the training path (not a study run; models discarded);
                                  on Google Cloud the equivalent is the job ws2shared_smoke (run_job.sh)
  run --execute                   the queue, one GPU job at a time, polling every 15 minutes
  reset-failures --job TAG --cause infrastructure|tooling --reason TEXT
                                  after a halt, the ONLY human override (Section 8.7): clears a job's failure count
                                  for a written infrastructure or tooling cause, never a numerical or training outcome;
                                  attempt numbers keep growing, failed attempts stay in the ledger and are reported,
                                  and their weights are never evaluated

Order: pilot seed 1100 = A1, A2, A3 f 1 %, A3 f 5 % (Section 4.5) -> the pilot E1 (frozen e1_certified.py, d9_train,
both pilot A3 models) -> the rule for f -> seeds 1101..1106, each seed's arms A1..A5 -> the variants A3L2SP and A3PCT,
seeds 1101-1103 (Section 4.6) -> the replication runs on the other venue (A2, A3 at
seeds 1101, 1102).  WiSE-FT is an evaluation-side step (gcp_kit/jobs/lib/p6_wiseft.py), not a training run.

Safety
  * Every study launch passes gcp_kit/study_gates.py: registration (OSF URL + the registered MANIFEST's SHA-256),
    study venue, per-seed venue lock, f from F_CHOSEN.json, and on Google Cloud the resume gate for Spot.
  * One GPU job at a time.  Kaggle: `kaggle quota` before every push; pushed only if remaining >= 1.25 x expected
    hours (else wait for the refresh; unreadable quota -> 30 h per week minus what was pushed).  Google Cloud:
    cost_guard.py (inside run_job.sh) bounds every attempt.
  * A run is DONE only if its output verifies (gcp_kit/jobs/lib/p6_verify_final.py with the registered hashes of
    osf_registration/2026-12-05_preregistration/EXPECTED_HASHES.json).  A run that fails is retried once; a second failure,
    a download that fails three times, or a status that stays unreadable for 2 h stops the queue (orchestrator/HALT.txt).
  * A job already pushed is never pushed again after a restart: the orchestrator resumes watching it.
  * Every event goes to orchestrator/ledger.jsonl (append-only; the state is always re-derived from it).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KIT = os.path.join(ROOT, "gcp_kit")
LEDGER = os.path.join(HERE, "ledger.jsonl")
HALT = os.path.join(HERE, "HALT.txt")
F_CHOSEN = os.path.join(HERE, "F_CHOSEN.json")
EXPECTED = os.path.join(ROOT, "osf_registration", "2026-12-05_preregistration", "EXPECTED_HASHES.json")
KERNEL_TEMPLATE = os.path.join(ROOT, "kaggle", "notebook_p6_train", "p6_train_kaggle.py")
E1_TEMPLATE = os.path.join(ROOT, "kaggle", "notebook_p6_pilot_e1", "p6_pilot_e1.py")
VERIFY_LIB = os.path.join(KIT, "jobs", "lib", "p6_verify_final.py")
GATES_LIB = os.path.join(KIT, "study_gates.py")
STAGE_TOOLS = os.path.join(KIT, "stage_tools.py")
RUNS = os.path.join(ROOT, "runs")
WEIGHTS_LOCAL = os.path.join(ROOT, "downloads", "nvidia_weights", "fast",
                             "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors")

USER = "KAGGLE_ACCOUNT"                                   # owner of every earlier private kernel (kaggle/*)
INPUTS_DATASET = USER + "/ideaa-p6-study-inputs"
WEIGHTS_DATASET = USER + "/ideaa-nvidia-ising-weights"   # existing private dataset (released weights)
N_STUDY = 20_000_000                                      # preregistration Section 4.4: N = 2x10^7 for the pilot and the study
N_SMOKE = 30 * 2 * 2048 * 2                               # 30 update attempts
POLL_S = 15 * 60
KERNEL_TIMEOUT_S = 8 * 3600
WEEKLY_QUOTA_H = 30.0
SAFETY = 1.25
MAX_PREEMPTIONS = 8

# Expected hours of one study run (ESTIMATES from measured short windows; preregistration Sections 8.3 and 9):
#   Kaggle T4 x2: 3,299 samples/s (Kaggle smoke test, 60 micro-batches, 2026-12-05) -> 1.68 h + 0.3 h;
#   Google Cloud, two ranks on one L4: 2,790 samples/s for both ranks (shared-GPU smoke test, 72 micro-batches; an
#   earlier smoke run: 2,830) -> 1.99 h + 0.3 h.  A3PCT adds a teacher forward pass (about +1/3 of the training loop).
RATE = {"kaggle-t4x2": 3299.0, "gcp-l4x1-shared": 2790.0}
OVERHEAD_H = 0.30
OTHER = {"kaggle-t4x2": "gcp-l4x1-shared", "gcp-l4x1-shared": "kaggle-t4x2"}


def expected_hours(venue, n=N_STUDY, arm=None):
    loop = n / RATE[venue] / 3600.0 * (4.0 / 3.0 if arm == "A3PCT" else 1.0)   # PCT: teacher forward (estimate)
    return round(loop + OVERHEAD_H, 2)


def load_lib(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GATES = load_lib(GATES_LIB, "study_gates")


def job_id(arm, seed, frac=None, venue="kaggle-t4x2", replication=False):
    j = "train-a%s-s%d" % (arm[1:].lower(), seed)
    if frac:
        j += "-f%d" % int(round(frac * 100))
    if venue == "gcp-l4x1-shared":
        j += "-ws2s"
    if replication:
        j += "-rep"
    return j


def slug(job):
    return "ideaa-p6-" + job


PILOT = [("A1", 1100, None), ("A2", 1100, None), ("A3", 1100, 0.01), ("A3", 1100, 0.05)]
MAIN_SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
MAIN_ARMS = ("A1", "A2", "A3", "A4", "A5")
VARIANT_SEEDS = (1101, 1102, 1103)
VARIANTS = ("A3L2SP", "A3PCT")
NOFRAC = ("A1", "A2")


def main_runs(f):
    return [(a, s, None if a in NOFRAC else f) for s in MAIN_SEEDS for a in MAIN_ARMS]


def variant_runs(f):
    return [(a, s, f) for s in VARIANT_SEEDS for a in VARIANTS]


def replication_runs(f):
    return [(a, s, None if a in NOFRAC else f) for s in (1101, 1102) for a in ("A2", "A3")]


# ======================================================================================== the rule for f (preregistration 4.3)
F_RULE_TEXT = ("preregistration Section 4.3: \"f = the largest of {1 %, 5 %} for which A3's NVIDIA random-noise validation BCE at "
               "p = 0.003 (identical validation stream) is within 2 % of A1's and A3's training-split fix rate "
               "(fp16 EMA, E1 definition) is ≥ 90 %; if neither passes, f = 1 %. A4 and A5 use the same f.\"")


def choose_f(bce_a1, bce_a3, fixed_a3, n_a3):
    """bce_a3, fixed_a3, n_a3: dicts keyed by 0.01 and 0.05.  Returns (f, detail).  Fixed reading (preregistration Section 4.3):
    "within 2 % of A1's" = |BCE(A3) - BCE(A1)| <= 0.02 x BCE(A1); "fix rate" = fixed / n on d9_train (n = 294), a proof
    that does not conclude counting as not fixed (E1 definition).  No other reading is computed."""
    det = {"rule": F_RULE_TEXT, "reading": "|BCE(A3) - BCE(A1)| <= 0.02 * BCE(A1)", "bce_A1": bce_a1, "per_f": {}}
    chosen = 0.01
    for f in (0.05, 0.01):                                     # "the largest ... for which"
        rel = (bce_a3[f] - bce_a1) / bce_a1
        fix = fixed_a3[f] / float(n_a3[f])
        ok = abs(rel) <= 0.02 and fix >= 0.90
        det["per_f"][str(f)] = {"bce_A3": bce_a3[f], "rel_diff": rel, "within_2pct": abs(rel) <= 0.02,
                                "fix_rate": fix, "fixed": fixed_a3[f], "n": n_a3[f], "fix_rate_ok": fix >= 0.90,
                                "passes": ok}
    for f in (0.05, 0.01):
        if det["per_f"][str(f)]["passes"]:
            chosen = f
            break
    det["chosen"] = chosen
    return chosen, det


# ======================================================================================== ledger and state
def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ledger_append(event, **kw):
    rec = {"time_utc": now(), "event": event}
    rec.update(kw)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
    print("[ledger] %s %s" % (event, json.dumps(kw, sort_keys=True, default=str)[:300]), flush=True)


def ledger():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def state():
    st = {"done": {}, "failed": {}, "pushed": {}, "f": None, "pilot_e1": None, "inputs": None, "smoke": None,
          "study_pushes": 0, "attempts": {}, "ignored_resets": []}
    for r in ledger():
        e, j = r["event"], r.get("job")
        if e == "push":
            st["pushed"][j] = r
            st["attempts"][j] = max(st["attempts"].get(j, 0), int(r.get("attempt") or 0))
            if r.get("study"):
                st["study_pushes"] += 1
        elif e in ("verified", "smoke_verified"):
            st["done"][j] = r
            st["pushed"].pop(j, None)
            if e == "smoke_verified":
                st["smoke"] = r
        elif e == "failed":
            st["failed"].setdefault(j, []).append(r)
            st["pushed"].pop(j, None)
        elif e == "failures_reset":   # preregistration Section 8.7: only for a written infrastructure or tooling cause
            if r.get("cause") in RESET_CAUSES and str(r.get("reason", "")).strip():
                st["failed"].pop(j, None)                # (append-only ledger: earlier rows stay untouched)
            else:
                st["ignored_resets"].append(r)           # e.g. a row without a cause field
        elif e == "f_rule":
            st["f"] = float(r["f"])
        elif e == "pilot_e1_done":
            st["pilot_e1"] = r
        elif e == "inputs_ready":
            st["inputs"] = r
    return st


RESET_CAUSES = ("infrastructure", "tooling")      # never a numerical or training outcome (preregistration Section 8.7)


def next_attempt(st, tag):
    """Attempt numbers grow with every push of the job (never reused after a failure, a reset or a restart)."""
    return st["attempts"].get(tag, 0) + 1


def empty_dest(dest):
    if os.path.isdir(dest) and os.listdir(dest):
        halt("refusing to download into a non-empty folder: %s" % os.path.relpath(dest, ROOT))


def launch_selfcheck():
    rc, out = run_cmd([sys.executable, "-B", os.path.join(KIT, "launch_check.py")], timeout=120)
    if rc != 0:
        halt(out.strip()[-400:])


def halt(reason):
    with open(HALT, "a", encoding="utf-8") as f:
        f.write("%s %s\n" % (now(), reason))
    ledger_append("halt", reason=reason)
    print("STOPPED FOR A HUMAN: %s  (remove orchestrator/HALT.txt after fixing)" % reason)
    sys.exit(4)


def expected_hashes():
    if not os.path.exists(EXPECTED):
        halt("registered hashes missing: %s" % EXPECTED)
    return json.load(open(EXPECTED, encoding="utf-8"))


# ======================================================================================== tools
def run_cmd(cmd, cwd=None, timeout=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    out = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "outdated" not in l)
    return p.returncode, out


def kaggle(*args, cwd=None, timeout=600):
    return run_cmd([sys.executable, "-m", "kaggle"] + list(args), cwd=cwd, timeout=timeout)


def gsutil(*args, timeout=1800):
    """read-only and copy operations on the private bucket, with the kit's pinned configuration and project"""
    cfg = load_env(os.path.join(KIT, "config.env"))
    return run_cmd(["gcloud", "--configuration=%s" % cfg["GCLOUD_CONFIG"], "--project=%s" % cfg["PROJECT_ID"],
                    "--quiet", "storage"] + list(args), timeout=timeout)


def load_env(path):
    env = {}
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, rest = line.split("=", 1)
            rest = rest.strip()
            env[k.strip()] = rest[1:rest.find(rest[0], 1)] if rest[:1] in "\"'" else rest.split("#")[0].strip()
    return env


def bucket():
    return load_env(os.path.join(KIT, "config.env"))["BUCKET"]


def read_quota():
    try:
        rc, out = kaggle("quota", timeout=120)
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"^GPU\s+([\d.]+)h\s+([\d.]+)h\s+([\d.]+)h\s+(\S+)", out, flags=re.M)
    if rc != 0 or not m:
        return None
    ref = dt.datetime.fromisoformat(m.group(4)).replace(tzinfo=dt.timezone.utc)
    return {"used": float(m.group(1)), "remaining": float(m.group(2)), "total": float(m.group(3)), "refresh": ref}


def week_start(t):
    """Saturday 00:00 UTC on or before t (Kaggle reported refreshAt 2026-12-05T00:00:00, a Saturday)."""
    d = t.replace(hour=0, minute=0, second=0, microsecond=0)
    return d - dt.timedelta(days=(d.weekday() - 5) % 7)


def fallback_remaining():
    t = dt.datetime.now(dt.timezone.utc)
    ws = week_start(t)
    used = sum(r.get("expected_hours", 0.0) for r in ledger() if r["event"] == "push" and r.get("venue") ==
               "kaggle-t4x2" and r.get("gpu") and
               dt.datetime.fromisoformat(r["time_utc"].replace("Z", "+00:00")) >= ws)
    return WEEKLY_QUOTA_H - used, ws + dt.timedelta(days=7)


def wait_for_quota(need_h):
    while True:
        q = read_quota()
        rem, ref = (q["remaining"], q["refresh"]) if q else fallback_remaining()
        if rem >= need_h * SAFETY:
            return q
        ledger_append("quota_wait", remaining_h=rem, need_h=round(need_h * SAFETY, 2), refresh=str(ref),
                      source="cli" if q else "fallback 30 h/week")
        time.sleep(max(POLL_S, min(6 * 3600, (ref - dt.datetime.now(dt.timezone.utc)).total_seconds() + 120)))


# ======================================================================================== Kaggle venue
def write_metadata(folder, kslug, title, code_file, gpu, datasets, kernels=()):
    md = {"id": "%s/%s" % (USER, kslug), "title": title, "code_file": code_file, "language": "python",
          "kernel_type": "script", "is_private": True, "enable_gpu": bool(gpu), "enable_tpu": False,
          "enable_internet": True, "dataset_sources": list(datasets), "competition_sources": [],
          "kernel_sources": list(kernels), "model_sources": []}
    if gpu:
        md["machine_shape"] = "NvidiaTeslaT4"
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:  # no BOM
        f.write(json.dumps(md))


def build_train_kernel(job, attempt, n, smoke):
    kslug = ("ideaa-p6-smoke-" + job[len("train-"):]) if smoke else slug(job)
    folder = os.path.join(HERE, "kernels", kslug, "attempt%d" % attempt)
    os.makedirs(folder, exist_ok=True)
    src = open(KERNEL_TEMPLATE, encoding="utf-8").read()
    for k, v in (("__P6_JOB__", job), ("__P6_ATTEMPT__", str(attempt)), ("__P6_N_SAMPLES__", str(n)),
                 ("__P6_SMOKE__", "1" if smoke else "0"),
                 ("__P6_EXPECTED_CODE_MANIFEST__", expected_hashes()["code_manifest_sha256"])):
        if src.count(k) != 1:
            raise RuntimeError("kernel template placeholder %s not found exactly once" % k)
        src = src.replace(k, v)
    with open(os.path.join(folder, "p6_train_kaggle.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    write_metadata(folder, kslug, "IdeaA p6 " + kslug[len("ideaa-p6-"):], "p6_train_kaggle.py", True,
                   [INPUTS_DATASET, WEIGHTS_DATASET])
    return kslug, folder, hashlib.sha256(src.encode()).hexdigest()


def kaggle_push(folder, gpu):
    args = ["kernels", "push", "-p", "."]                      # from inside the folder, as every earlier push
    if gpu:
        args += ["--accelerator", "NvidiaTeslaT4", "--timeout", str(KERNEL_TIMEOUT_S)]
    rc, out = kaggle(*args, cwd=folder)
    if rc != 0 or "successfully pushed" not in out:
        raise RuntimeError("push failed: %s" % out[-500:])
    return out.strip()


def kernel_wait(kslug):
    unknown = 0
    while True:
        try:
            rc, out = kaggle("kernels", "status", "%s/%s" % (USER, kslug), timeout=120)
        except Exception:  # noqa: BLE001
            rc, out = 1, ""
        m = re.search(r'status "?(?:KernelWorkerStatus\.)?([A-Z_]+)', out)
        s = m.group(1) if m else "UNKNOWN"
        if s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCEL_REQUESTED"):
            return s
        unknown = unknown + 1 if s == "UNKNOWN" else 0
        if unknown >= 8:
            halt("status of %s unreadable for 2 h" % kslug)
        time.sleep(POLL_S)


def download_retry(fn, what):
    for k in range(3):
        try:
            fn()
            return
        except Exception as e:  # noqa: BLE001
            ledger_append("download_retry", what=what, attempt=k + 1, error=repr(e)[:300])
            time.sleep(30 * 60 if k < 2 else 0)
    halt("download of %s failed three times (the trained model may exist: nothing is retrained)" % what)


def kaggle_download(kslug, dest):
    empty_dest(dest)
    def fn():                                   # into a fresh side folder, renamed to dest only when complete
        tmp = dest + ".downloading"
        if os.path.exists(tmp):
            os.rename(tmp, "%s.incomplete-%d" % (dest, int(time.time())))   # kept, never mixed in
        os.makedirs(tmp)
        rc, out = kaggle("kernels", "output", "%s/%s" % (USER, kslug), "-p", tmp, timeout=1800)
        if rc != 0:
            raise RuntimeError(out[-300:])
        if os.path.isdir(dest):
            os.rmdir(dest)                      # empty (checked above)
        os.rename(tmp, dest)
    download_retry(fn, kslug)


# ======================================================================================== Google Cloud venue
def gcp_gate_pass_exists():
    rc, _ = gsutil("ls", "gs://%s/gate/RESUME_GATE_PASS_shared.json" % bucket(), timeout=120)
    return rc == 0


def gcp_attempt_status(job, attempt):
    rc, out = gsutil("cat", "gs://%s/jobs/%s/status/attempt-%d.txt" % (bucket(), job, attempt), timeout=120)
    return out.split()[0] if rc == 0 and out.strip() else "unknown"


def gcp_run(job, attempt, hours, prov):
    rc, out = run_cmd(["bash", "stage_inputs.sh", "--job", "%s:train" % job], cwd=KIT, timeout=1800)
    if rc != 0:
        raise RuntimeError("stage_inputs refused or failed: %s" % out[-400:])
    rc, out = run_cmd(["bash", "run_job.sh", "--job", job, "--attempt", str(attempt), "--hours", "%.2f" % hours,
                       "--machine-type", "g2-standard-8", "--provisioning", prov, "--watch"], cwd=KIT)
    return rc, out


def gcp_vm_alive(job):
    """True while a p6 VM of this job exists (read-only listing of stdout only; names p6-<job>-a<N>).
    Returns None when the listing could not be read."""
    cfg = load_env(os.path.join(KIT, "config.env"))
    try:
        p = subprocess.run(["gcloud", "--configuration=%s" % cfg["GCLOUD_CONFIG"], "--project=%s" % cfg["PROJECT_ID"],
                            "--quiet", "compute", "instances", "list", "--filter=labels.p6-job=%s" % job,
                            "--format=value(name)"], capture_output=True, text=True, timeout=300)
    except Exception:  # noqa: BLE001
        return None
    if p.returncode != 0:
        return None
    pat = re.compile(r"^p6-%s-a[0-9]+$" % re.escape(job))
    return any(pat.match(l.strip()) for l in p.stdout.splitlines())


def gcp_wait_vm_gone(job, tag, attempt=None):
    """After a restart, never read the status (or relaunch) while the
    job's VM may still be training; wait until no VM of this job exists. Every VM has a max-run-duration and
    deletes itself, so the wait ends; after 8 unreadable listings in a row the queue halts for a human."""
    unreadable, first = 0, True
    while True:
        alive = gcp_vm_alive(job)
        if alive is None:
            unreadable += 1
            if unreadable >= 8:
                halt("cannot list Google Cloud VMs for %s (8 tries); check gcloud and rerun" % job)
        elif not alive:
            break
        else:
            unreadable = 0
            if first:
                ledger_append("gcp_resume_wait", job=tag, note="a VM of this job still exists; waiting for it to end")
                first = False
        time.sleep(POLL_S)
    if attempt is not None:                       # close the attempt in cost_guard's ledger (optional)
        try:
            run_cmd(["bash", "run_job.sh", "--job", job, "--attempt", str(attempt), "--watch-only"], cwd=KIT,
                    timeout=1800)
        except Exception as e:  # noqa: BLE001
            ledger_append("gcp_resume_close_failed", job=tag, error=repr(e)[:200])


def gcp_download(job, dest):
    empty_dest(dest)

    def fn():
        os.makedirs(os.path.join(dest, "final"), exist_ok=True)
        for src, d in (("out", "out"), ("ckpt/final", "final")):
            rc, out = gsutil("rsync", "-r", "gs://%s/jobs/%s/%s" % (bucket(), job, src), os.path.join(dest, d))
            if rc != 0:
                raise RuntimeError(out[-300:])
    download_retry(fn, job)


# ======================================================================================== one training run
def verify_run(final_dir, arm, seed, frac, n, venue, discarded=None):
    vf = load_lib(VERIFY_LIB, "p6vf")
    return vf.verify(final_dir, arm, seed, ("%.4f" % frac) if frac else "0.0000", n, venue,
                     expected=expected_hashes(), discarded=discarded)


def run_training(arm, seed, frac, venue, replication=False, n=N_STUDY, smoke=False):
    job = job_id(arm, seed, frac, venue, replication)
    tag = ("smoke:" + job) if smoke else job
    st = state()
    if not smoke:
        ok, why = GATES.check(job, venue, provisioning="standard")    # the Spot part is checked by run_job.sh
        if not ok:
            halt("gate: %s" % why)
        launch_selfcheck()
    eh = expected_hours(venue, n, arm)
    resuming = tag in st["pushed"]                               # pushed before a restart: watch it, never re-push
    if len(st["failed"].get(tag, [])) >= 2:
        halt("%s failed twice" % job)
    attempts = int(st["pushed"][tag].get("attempt") or 0) if resuming else next_attempt(st, tag)
    dest = os.path.join(RUNS, ("smoke-" if smoke else "") + job, "attempt%d" % attempts)
    if venue == "kaggle-t4x2":
        if not st["inputs"]:
            halt("the private input dataset was not prepared (prepare-inputs --execute)")
        kslug = ("ideaa-p6-smoke-" + job[len("train-"):]) if smoke else slug(job)
        q0 = None
        if not resuming:
            q0 = wait_for_quota(eh if not smoke else 1.0 / SAFETY)
            kslug, folder, code_sha = build_train_kernel(job, attempts, n, smoke)
            msg = kaggle_push(folder, gpu=True)
            if not smoke:
                GATES.lock(job, venue)
            ledger_append("push", job=tag, kernel=kslug, attempt=attempts, gpu=True, venue=venue, study=not smoke,
                          expected_hours=eh, quota_used_before=q0["used"] if q0 else None, kernel_code_sha256=code_sha,
                          n_samples=n, arm=arm, seed=seed, frac=frac, cli=msg[-200:])
        status = kernel_wait(kslug)
        q1 = read_quota()
        kaggle_download(kslug, dest)
        ks = os.path.join(dest, "p6run", "KERNEL_STATUS.json")
        kst = json.load(open(ks, encoding="utf-8")) if os.path.exists(ks) else {}
        final_dir = os.path.join(dest, "p6run", "ckpt", "final")
        discarded = kst.get("smoke_weights_discarded_sha256") if smoke else None
        extra = {"kaggle_status": status, "pin_deviations": kst.get("pin_deviations"), "job_rc": kst.get("job_rc"),
                 "gpu_hours_used": (q1["used"] - q0["used"]) if (q0 and q1 and q1["refresh"] == q0["refresh"])
                 else None}
        kst_ok = kst.get("status") == "DONE"
    else:
        prov = "spot" if gcp_gate_pass_exists() else "standard"
        attempt, preemptions = attempts, 0
        while True:
            if not resuming:
                if not smoke:
                    GATES.lock(job, venue)
                ledger_append("push", job=tag, attempt=attempt, gpu=True, venue=venue, study=not smoke,
                              expected_hours=eh, provisioning=prov, n_samples=n, arm=arm, seed=seed, frac=frac)
                rc, out = gcp_run(job, attempt, eh, prov)
                ledger_append("gcp_attempt_end", job=tag, attempt=attempt, rc=rc, tail=out[-300:])
            else:
                gcp_wait_vm_gone(job, tag, attempt)      # a pushed attempt may still be running after a restart
            resuming = False
            s = gcp_attempt_status(job, attempt)
            if s == "preempted" and prov == "spot" and preemptions < MAX_PREEMPTIONS:
                attempt, preemptions = attempt + 1, preemptions + 1   # next number; resumes from the checkpoint
                continue
            break
        gcp_download(job, dest)
        final_dir = os.path.join(dest, "final")
        discarded, kst_ok = None, s == "done"
        extra = {"gcp_status": s, "provisioning": prov, "last_attempt": attempt, "preemptions": preemptions}
    ok, reasons, info = verify_run(final_dir, arm, seed, frac, n, venue, discarded)
    if not kst_ok:
        reasons = ["job status not DONE"] + reasons
        ok = False
    if ok:
        ledger_append("smoke_verified" if smoke else "verified", job=tag, attempt=attempts, venue=venue, info=info,
                      path=os.path.relpath(dest, ROOT), **extra)
        return True
    ledger_append("failed", job=tag, attempt=attempts, venue=venue, reasons=reasons, **extra)
    if smoke:
        halt("smoke test failed: %s" % reasons)
    if len(state()["failed"].get(tag, [])) >= 2:
        halt("%s failed twice: %s" % (job, reasons))
    return run_training(arm, seed, frac, venue, replication, n, smoke)          # the one retry


# ======================================================================================== pilot E1 and the rule for f
def run_pilot_e1(venue):
    jobs = [job_id("A3", 1100, 0.01, venue), job_id("A3", 1100, 0.05, venue)]
    st = state()
    launch_selfcheck()
    if venue == "kaggle-t4x2":
        folder = os.path.join(HERE, "kernels", "ideaa-p6-pilot-e1")
        os.makedirs(folder, exist_ok=True)
        src = open(E1_TEMPLATE, encoding="utf-8").read().replace("__JOB_F1__", jobs[0]).replace("__JOB_F5__", jobs[1])
        with open(os.path.join(folder, "p6_pilot_e1.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        write_metadata(folder, "ideaa-p6-pilot-e1", "IdeaA p6 pilot e1", "p6_pilot_e1.py", False, [INPUTS_DATASET],
                       ["%s/%s" % (USER, slug(j)) for j in jobs])
        if "pilot_e1" not in st["pushed"]:
            msg = kaggle_push(folder, gpu=False)
            ledger_append("push", job="pilot_e1", kernel="ideaa-p6-pilot-e1", gpu=False, venue=venue,
                          expected_hours=0.0, cli=msg[-200:])
        kernel_wait("ideaa-p6-pilot-e1")
        dest = os.path.join(RUNS, "pilot_e1")
        kaggle_download("ideaa-p6-pilot-e1", dest)
        p = os.path.join(dest, "pilot_e1", "PILOT_E1.json")
    else:
        job = "pilot-e1-ws2s"
        if "pilot_e1" not in st["pushed"]:
            ledger_append("push", job="pilot_e1", gpu=True, venue=venue, expected_hours=0.5)
            rc, out = run_cmd(["bash", "stage_inputs.sh", "--job", "%s:pilot_e1" % job], cwd=KIT, timeout=1800)
            if rc != 0:
                halt("stage_inputs refused the pilot E1 job: %s" % out[-300:])
            run_cmd(["bash", "run_job.sh", "--job", job, "--attempt", "1", "--hours", "0.5", "--machine-type",
                     "g2-standard-8", "--watch"], cwd=KIT)
        dest = os.path.join(RUNS, "pilot_e1")
        download_retry(lambda: gsutil("rsync", "-r", "gs://%s/jobs/%s/out" % (bucket(), job), dest), job)
        p = os.path.join(dest, "PILOT_E1.json")
    res = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    problems = []
    for j in jobs:
        r = res.get(j, {})
        run = st["done"].get(j, {})
        want = ((run.get("info") or {}).get("files_sha256") or {}).get("ema_fp16.safetensors")
        if r.get("rc") != 0:
            problems.append("%s: E1 exit code %r" % (j, r.get("rc")))
        if r.get("n") != 294:
            problems.append("%s: n = %r, expected 294 (d9_train)" % (j, r.get("n")))
        if not isinstance(r.get("fixed"), int):
            problems.append("%s: no fixed count" % j)
        if not want or r.get("weights_sha256") != want:
            problems.append("%s: evaluated weights %r are not the run's recorded ema_fp16 %r" % (
                j, r.get("weights_sha256"), want))
    if res.get("status") != "DONE" or problems:
        ledger_append("failed", job="pilot_e1", result=res, problems=problems)
        halt("pilot E1 not usable: %s" % problems)
    ledger_append("pilot_e1_done", job="pilot_e1", result={j: {k: res[j].get(k) for k in (
        "n", "fixed", "proof_not_concluded", "weights_sha256", "rc")} for j in jobs}, versions=res.get("versions"))


def apply_f_rule(venue):
    st = state()
    bce = {}
    for arm, seed, frac in PILOT:
        j = job_id(arm, seed, frac, venue)
        r = st["done"].get(j)
        if not r:
            halt("pilot run %s not verified" % j)
        bce[j] = r["info"]["last_validation_bce"]
    e1 = st["pilot_e1"]["result"]
    j1, j5 = job_id("A3", 1100, 0.01, venue), job_id("A3", 1100, 0.05, venue)
    f, det = choose_f(bce[job_id("A1", 1100, None, venue)], {0.01: bce[j1], 0.05: bce[j5]},
                      {0.01: e1[j1]["fixed"], 0.05: e1[j5]["fixed"]}, {0.01: e1[j1]["n"], 0.05: e1[j5]["n"]})
    rec = {"f": f, "time_utc": now(), "detail": det}
    tmp = F_CHOSEN + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    os.replace(tmp, F_CHOSEN)                                    # read by study_gates.py (both venues)
    ledger_append("f_rule", f=f, detail=det)
    return f


def run(execute):
    if not execute:
        print("run needs --execute (use dry-run to see the plan)")
        return 2
    if os.path.exists(HALT):
        print("HALT.txt present: %s" % open(HALT, encoding="utf-8").read())
        return 4
    venue = GATES.study_venue()
    if venue not in OTHER:
        halt("orchestrator/STUDY_VENUE.txt must name kaggle-t4x2 or gcp-l4x1-shared (preregistration Section 8.1)")
    for arm, seed, frac in PILOT:
        if job_id(arm, seed, frac, venue) not in state()["done"]:
            run_training(arm, seed, frac, venue)
    if state()["pilot_e1"] is None:
        run_pilot_e1(venue)
    f = state()["f"] if state()["f"] is not None else apply_f_rule(venue)
    for arm, seed, fr in main_runs(f) + variant_runs(f):
        if job_id(arm, seed, fr, venue) not in state()["done"]:
            run_training(arm, seed, fr, venue)
    rv = OTHER[venue]
    for arm, seed, fr in replication_runs(f):
        if job_id(arm, seed, fr, rv, True) not in state()["done"]:
            run_training(arm, seed, fr, rv, replication=True)
    ledger_append("queue_finished")
    return 0


# ======================================================================================== Kaggle inputs dataset
def prepare_inputs(execute):
    if state()["study_pushes"] > 0:
        print("REFUSED: the inputs are locked after the first study push (preregistration Section 8.2)")
        return 3
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    work = os.path.join(HERE, "work", "inputs_" + ts)
    ds = os.path.join(work, "dataset")
    steps = [
        [sys.executable, "-B", STAGE_TOOLS, "nvidia", "--out", os.path.join(work, "code", "nvidia")],
        [sys.executable, "-B", os.path.join(ROOT, "data_prep", "test_nvidia_patches_p6.py"),
         os.path.join(work, "code", "nvidia", "Ising-Decoding")],
        [sys.executable, "-B", STAGE_TOOLS, "ours", "--root", ROOT, "--out", os.path.join(work, "code")],
        [sys.executable, "-B", STAGE_TOOLS, "tar", "--src", os.path.join(work, "code"), "--out",
         os.path.join(ds, "p6_code.tar.gz")],
        [sys.executable, "-B", STAGE_TOOLS, "data", "--root", ROOT, "--weights", WEIGHTS_LOCAL, "--out",
         os.path.join(work, "data")],
    ]
    print("prepare-inputs: build in %s, then a PRIVATE Kaggle dataset %s (never --public)" % (work, INPUTS_DATASET))
    for cmd in steps:
        print("  + " + " ".join(cmd))
    print("  + check: the code manifest equals the registered one (EXPECTED_HASHES.json)")
    print("  + python -m kaggle datasets create -p <dataset>   (or: datasets version -p <dataset> -m <msg>)")
    if not execute:
        print("(nothing done: add --execute)")
        return 0
    os.makedirs(ds, exist_ok=True)
    for cmd in steps:
        if subprocess.run(cmd).returncode != 0:
            halt("prepare-inputs step failed: %s" % " ".join(cmd))
    man = hashlib.sha256(open(os.path.join(work, "code", "STAGE_MANIFEST.sha256"), "rb").read()).hexdigest()
    if man != expected_hashes()["code_manifest_sha256"]:
        halt("the code package built now (%s) is not the registered one (%s)"
             % (man, expected_hashes()["code_manifest_sha256"]))
    for p in glob.glob(os.path.join(work, "data", "p6", "*")):
        shutil.copyfile(p, os.path.join(ds, os.path.basename(p)))
    shutil.copyfile(os.path.join(work, "data", "DATA_MANIFEST.sha256"), os.path.join(ds, "DATA_MANIFEST.sha256"))
    with open(os.path.join(ds, "dataset-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"title": "IdeaA p6 study inputs", "id": INPUTS_DATASET,
                            "subtitle": "Private inputs of the study's training runs",
                            "description": "PRIVATE. Code tarball (NVIDIA Ising-Decoding at 2747f529, Apache-2.0, "
                                           "and our files) and converted case data. No NVIDIA weights.",
                            "licenses": [{"name": "other"}], "keywords": []}))
    rc, out = kaggle("datasets", "list", "--mine", timeout=120)
    exists = INPUTS_DATASET in out
    rc, out = kaggle(*(["datasets", "version", "-p", ds, "-m", "inputs " + ts] if exists else
                       ["datasets", "create", "-p", ds]), timeout=1800)
    if rc != 0:
        halt("dataset upload failed: %s" % out[-300:])
    ledger_append("inputs_ready", dataset=INPUTS_DATASET, code_manifest_sha256=man,
                  tarball_sha256=hashlib.sha256(open(os.path.join(ds, "p6_code.tar.gz"), "rb").read()).hexdigest(),
                  folder=os.path.relpath(work, ROOT), created=not exists)
    return 0


# ======================================================================================== dry run / status
def dry_run(venue, quota_remaining, with_quota):
    sv = GATES.study_venue()
    venue = venue or sv or "kaggle-t4x2"
    q = read_quota() if (with_quota and venue == "kaggle-t4x2") else None
    rem = q["remaining"] if q else quota_remaining
    ok_reg, why = GATES.registration_ok()
    print("PLAN (nothing is launched).  Study venue: %s%s; replication venue: %s.  World size 2, one GPU job at a time."
          % (venue, "" if sv else " (STUDY_VENUE.txt not written yet: shown as an example)", OTHER[venue]))
    print("Gates: registration -> %s; F_CHOSEN: %s; HALT: %s" % (
        "OK " + why if ok_reg else "MISSING (" + why + ")", os.path.exists(F_CHOSEN), os.path.exists(HALT)))
    rows = [("pilot", a, s, f, venue, False) for a, s, f in PILOT]
    rows += [("pilot_e1", None, None, None, venue, False), ("f_rule", None, None, None, venue, False)]
    rows += [("main", a, s, f, venue, False) for a, s, f in main_runs("f*")]
    rows += [("variant", a, s, f, venue, False) for a, s, f in variant_runs("f*")]
    rows += [("replication", a, s, f, OTHER[venue], True) for a, s, f in replication_runs("f*")]
    left, week, tot, n_gpu, by_venue = rem, 1, 0.0, 0, {}
    print("%-4s %-5s %-12s %-30s %-16s %6s %8s" % ("#", "week", "item", "job", "venue", "hours", "cum. h"))
    for i, (kind, a, s, f, v, rep) in enumerate(rows, 1):
        if kind in ("pilot_e1", "f_rule"):
            print("%-4d %-5s %-12s %-30s %-16s %6s %8.2f" % (i, week, kind, "-", v, "0 GPU" if kind == "f_rule"
                                                              or v == "kaggle-t4x2" else "~0.5", tot))
            continue
        eh = expected_hours(v, arm=a)
        if v == "kaggle-t4x2":
            if left < eh * SAFETY:
                week, left = week + 1, WEEKLY_QUOTA_H
            left -= eh
        j = job_id(a, s, 0.05 if f == "f*" else f, v, rep)
        if f == "f*":
            j = j.replace("-f5", "-f*")
        tot += eh
        n_gpu += 1
        by_venue[v] = by_venue.get(v, 0.0) + eh
        print("%-4d %-5s %-12s %-30s %-16s %6.2f %8.2f" % (i, week if v == "kaggle-t4x2" else "-", kind, j, v, eh, tot))
    print("WiSE-FT (preregistration Section 4.6): evaluation-side, after the A3 runs of seeds 1101-1103 (no training).")
    print("TOTAL: %d GPU runs, %.1f GPU hours (estimates): %s." % (
        n_gpu, tot, ", ".join("%s %.1f h" % kv for kv in sorted(by_venue.items()))))
    if "kaggle-t4x2" in by_venue:
        print("Kaggle: %.1f h at <= %.0f h/week -> about %d week(s) if the study is on Kaggle."
              % (by_venue["kaggle-t4x2"], WEEKLY_QUOTA_H, week))
    return 0


def status():
    st = state()
    ok_reg, why = GATES.registration_ok()
    print(json.dumps({"done": sorted(st["done"]), "running": sorted(st["pushed"]),
                      "failed": {k: len(v) for k, v in st["failed"].items()}, "f": st["f"],
                      "pilot_e1": bool(st["pilot_e1"]), "study_venue": GATES.study_venue(),
                      "inputs": bool(st["inputs"]), "smoke": bool(st["smoke"]), "halt": os.path.exists(HALT),
                      "registration": why if ok_reg else None}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dry-run")
    p.add_argument("--venue", choices=sorted(OTHER), default=None)
    p.add_argument("--quota-remaining", type=float, default=WEEKLY_QUOTA_H)
    p.add_argument("--with-quota", action="store_true", help="read the remaining Kaggle quota with `kaggle quota`")
    sub.add_parser("status")
    p = sub.add_parser("prepare-inputs"); p.add_argument("--execute", action="store_true")
    p = sub.add_parser("smoke"); p.add_argument("--execute", action="store_true")
    p.add_argument("--venue", choices=["kaggle-t4x2"], default="kaggle-t4x2",
                   help="Kaggle only; on Google Cloud the smoke test is the job ws2shared_smoke (run_job.sh)")
    p = sub.add_parser("run"); p.add_argument("--execute", action="store_true")
    p = sub.add_parser("reset-failures"); p.add_argument("--job", required=True)
    p.add_argument("--cause", choices=RESET_CAUSES, required=True); p.add_argument("--reason", required=True)
    a = ap.parse_args()
    if a.cmd == "reset-failures":
        if len(a.reason.strip()) < 20:
            print("refused: write the infrastructure or tooling cause (at least a sentence)")
            return 2
        ledger_append("failures_reset", job=a.job, cause=a.cause, reason=a.reason.strip(), by="human (CLI)")
        print("failures of %s reset (%s): %s" % (a.job, a.cause, a.reason.strip()))
        return 0
    if a.cmd == "dry-run":
        return dry_run(a.venue, a.quota_remaining, a.with_quota)
    if a.cmd == "status":
        return status()
    if a.cmd == "prepare-inputs":
        return prepare_inputs(a.execute)
    if a.cmd == "smoke":
        if not a.execute:
            print("smoke would run %s on %s (N = %d, weights discarded); add --execute"
                  % (job_id("A3", 1100, 0.05, a.venue), a.venue, N_SMOKE))
            return 0
        if a.venue == "kaggle-t4x2":
            q = read_quota()
            if q is None or q["remaining"] < 1.0:
                print("smoke refused: Kaggle GPU quota unreadable or below 1 h (%s)" % q)
                return 3
        return 0 if run_training("A3", 1100, 0.05, a.venue, n=N_SMOKE, smoke=True) else 1
    return run(a.execute)


if __name__ == "__main__":
    sys.exit(main())
