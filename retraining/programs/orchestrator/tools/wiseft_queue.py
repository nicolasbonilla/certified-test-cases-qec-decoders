#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wiseft_queue.py -- launcher of the WiSE-FT model construction (preregistration Section 4.6; job gcp_kit/jobs/wiseft/job.sh).
Prints every command; runs them only with --execute.  Same refusals as eval_queue.py (no training VM, training queue
idle, VM limit, EVAL_HALT.txt) and the same money check (cost_guard.py through run_job.sh).

  python orchestrator/tools/wiseft_queue.py plan
  python orchestrator/tools/wiseft_queue.py launch --execute          (Spot by decision A: ~0.5 h, short; standard after
                                                                       2 no-capacity tries: --provisioning standard)
  python orchestrator/tools/wiseft_queue.py collect --job wiseft-b001 --attempt 1 --execute

Inputs: the verified A3 runs of seeds 1101-1103 in orchestrator/ledger.jsonl (ema_fp32.pt and ema_fp16.safetensors
SHA-256 from the verified row).  Collect verifies each seed's WISEFT_DONE.json, downloads the chosen fp16 model to
runs/wiseft/s<seed>/ (private; never public) and appends a `wiseft_model` row to orchestrator/eval_ledger.jsonl, which
eval_queue.py (E2 on L4) and kaggle_eval.py (Kaggle dataset, E1) read.  Nothing of the validation BCE or of the chosen
mixing weight is printed (they stay in the sealed wiseft.json).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_queue as Q  # noqa: E402

SEEDS = (1101, 1102, 1103)


def a3_runs(ctx):
    done = {}
    for r in Q.read_jsonl(ctx.train_ledger):
        if r.get("event") == "verified":
            done[r.get("job")] = r
    out = {}
    for job, r in done.items():
        pj = Q.parse_job(job)
        if pj and pj["arm"] == "A3" and not pj["rep"] and pj["seed"] in SEEDS and r.get("venue") == Q.STUDY_VENUE:
            fs = (r.get("info") or {}).get("files_sha256") or {}
            if fs.get("ema_fp32.pt") and fs.get("ema_fp16.safetensors"):
                out[pj["seed"]] = {"job": job, "frac": "%.4f" % (int(pj["frac"]) / 100.0), "fs": fs}
    return out


def state(ctx):
    pushes, ends, labels, rejected, models_by_job = {}, {}, set(), set(), {}
    for r in Q.read_jsonl(ctx.eval_ledger):
        if r.get("event") == "wiseft_push":
            pushes.setdefault(r["job"], {})[int(r["attempt"])] = r
        elif r.get("event") == "wiseft_attempt_end":
            ends.setdefault(r["job"], {})[int(r["attempt"])] = r
        elif r.get("event") == "wiseft_model":
            labels.add(r.get("label"))
            models_by_job.setdefault(r.get("source_job"), []).append(r)
        elif r.get("event") == "wiseft_rejected":
            rejected.add(r.get("job"))
    return pushes, ends, labels, rejected, models_by_job


MAX_VM_ATTEMPTS = 2


def job_decision(job, pushes, ends, models_by_job):
    """review M4: relaunch only after an attempt with no VM, or a preempted/failed one that is under the cap; a 'timeout'
    or 'unknown' attempt stops for a human unless a WiSE-FT model of this job was recorded after it was pushed."""
    last = max(pushes[job])
    e = ends.get(job, {}).get(last)
    if e is None:
        return "watch", last
    st = e.get("status")
    if st in ("timeout", "unknown"):
        t_push = pushes[job][last].get("time_utc", "")
        if not any(r.get("time_utc", "") > t_push for r in models_by_job.get(job, [])):
            return "halt:attempt %d of %s ended '%s' and no new WiSE-FT model was recorded since: collect, read the " \
                   "VM log, then decide (not relaunched)" % (last, job, st), last
    vm = [a for a, x in ends.get(job, {}).items() if x.get("status") in Q.VM_STATUSES]
    if st in Q.VM_STATUSES and len(vm) >= MAX_VM_ATTEMPTS:
        return "halt:%s had %d attempts with a VM (cap %d): a human decides" % (job, len(vm), MAX_VM_ATTEMPTS), last
    return "relaunch", last + 1


def plan(ctx, a):
    b = Q.bucket(ctx)
    runs = a3_runs(ctx)
    pushes, ends, labels, rejected, models_by_job = state(ctx)
    todo = [s for s in SEEDS if "WISE_%d" % s not in labels]
    res = {"notes": [], "commands": [], "job": None}
    missing = [s for s in todo if s not in runs]
    if missing:
        res["notes"].append("A3 run of seed(s) %s not verified yet" % missing)
        return res
    if not todo:
        res["notes"].append("all three WiSE-FT models are recorded")
        return res
    open_jobs = [j for j in pushes if j not in rejected and
                 not any(e.get("status") == "done" for e in ends.get(j, {}).values())]
    if open_jobs:
        j = sorted(open_jobs)[-1]
        what, att = job_decision(j, pushes, ends, models_by_job)
        if what == "watch":
            res["notes"].append("%s attempt %d has no end row: bash run_job.sh --job %s --attempt %d --watch-only"
                                % (j, att, j, att))
            return res
        if what.startswith("halt:"):
            res["notes"].append("STOP FOR A HUMAN: " + what[5:])
            res["halt"] = what[5:]
            return res
        res["job"], res["attempt"], res["spec_path"] = j, att, pushes[j][max(pushes[j])]["spec_path"]
    else:
        j = "wiseft-b%03d" % (len(pushes) + 1)
        spec = {"format": "p6-wiseft-job/1", "job": j, "seeds": [
            {"seed": s, "a3_job": runs[s]["job"], "frac": runs[s]["frac"],
             "ema_fp32_uri": "gs://%s/jobs/%s/ckpt/final/ema_fp32.pt" % (b, runs[s]["job"]),
             "ema_fp32_sha256": runs[s]["fs"]["ema_fp32.pt"],
             "ema_fp16_uri": "gs://%s/jobs/%s/ckpt/final/ema_fp16.safetensors" % (b, runs[s]["job"]),
             "ema_fp16_sha256": runs[s]["fs"]["ema_fp16.safetensors"]} for s in todo]}
        sp = os.path.join(ctx.jobs_dir, j, "WISEFT_JOB.json")
        res.update({"job": j, "attempt": 1, "spec": spec, "spec_path": os.path.relpath(sp, ctx.root)})
        res["commands"] += [Q.C("write the spec", ["<write>", sp]),
                            Q.C("upload the spec", Q.gcloud_argv(ctx, "storage", "cp", sp,
                                                                 "gs://%s/jobs/%s/spec/WISEFT_JOB.json" % (b, j))),
                            Q.C("stage the job script", ["bash", "stage_inputs.sh", "--job", "%s:wiseft" % j], ctx.kit)]
    prov = a.provisioning
    if prov == "auto":
        tail = [ends.get(res["job"], {}).get(x, {}).get("status") for x in sorted(pushes.get(res["job"], {}))][-2:]
        prov = "standard" if tail == ["no_vm_stockout", "no_vm_stockout"] else "spot"
    res["provisioning"], res["hours"] = prov, 1.0
    res["commands"] += Q.run_commands(ctx, res["job"], res["attempt"], 1.0, prov, a)
    return res


def cmd_plan(ctx, a, execute=False):
    res = plan(ctx, a)
    for n in res["notes"]:
        print("NOTE: " + n)
    if res.get("halt"):
        return Q.halt(ctx, "wiseft: " + res["halt"]) if execute else 4
    if not res["commands"]:
        return 0
    print("NEXT: %s attempt %d on a %s VM (--hours 1.0)" % (res["job"], res["attempt"], res["provisioning"]))
    for c in res["commands"]:
        print("  # " + c["desc"])
        print("  " + Q.show(c["argv"], c["cwd"], c["env"]))
    probs = Q.preflight(ctx, a, skip_gcloud=a.skip_gcloud and not execute)
    if probs:
        print("A LAUNCH NOW WOULD BE REFUSED:" if not execute else "REFUSED:")
        for p in probs:
            print("  - " + p)
        if execute:
            return 3
    if not execute:
        print("(nothing run: add --execute)")
        return 0
    for c in res["commands"]:
        argv = c["argv"]
        if argv[0] == "<write>":
            os.makedirs(os.path.dirname(argv[1]), exist_ok=True)
            if os.path.exists(argv[1]):
                raise Q.Refused("spec exists already: %s" % argv[1])
            with open(argv[1], "w", encoding="utf-8", newline="\n") as f:
                json.dump(res["spec"], f, indent=1, sort_keys=True)
            continue
        if "run_job.sh" in argv:
            sp = os.path.join(ctx.root, res["spec_path"])
            Q.append_eval(ctx, "wiseft_push", job=res["job"], attempt=res["attempt"], provisioning=res["provisioning"],
                          spec_path=res["spec_path"].replace("\\", "/"), spec_sha256=Q.sha256_file(sp),
                          job_sh_sha256=Q.sha256_file(os.path.join(ctx.kit, "jobs", "wiseft", "job.sh")))
            env = dict(os.environ)
            env.update(c["env"] or {})
            rc, out = Q.run(argv, cwd=c["cwd"], env=env)
            launched = Q.launched_in_cost_ledger(ctx, res["job"], res["attempt"])
            st = Q.attempt_outcome(launched, Q.gcp_status(ctx, res["job"], res["attempt"]) if launched else None, out)
            Q.append_eval(ctx, "wiseft_attempt_end", job=res["job"], attempt=res["attempt"], rc=rc, status=st,
                          tail="\n".join(out.splitlines()[-8:])[-500:])
            return 0
        rc, out = Q.run(argv, cwd=c["cwd"], timeout=3600)
        if rc != 0:
            print(out[-1200:])
            raise Q.Refused("step failed: %s" % c["desc"])
    return 0


def cmd_collect(ctx, a):
    b = Q.bucket(ctx)
    pushes, _ends, labels, _rej, _m = state(ctx)
    if a.job not in pushes:
        raise Q.Refused("unknown job %s" % a.job)
    spec = json.load(open(os.path.join(ctx.root, pushes[a.job][max(pushes[a.job])]["spec_path"]), encoding="utf-8"))
    for x in spec["seeds"]:
        s, lab = x["seed"], "WISE_%d" % x["seed"]
        if lab in labels:
            continue
        d = os.path.join(ctx.root, "runs", "wiseft", "s%d" % s)
        src = "gs://%s/eval_inputs/models/wiseft-s%d/%s" % (b, s, a.job)
        argv = Q.gcloud_argv(ctx, "storage", "rsync", "-r", src, d)
        print("+ " + Q.show(argv))
        if not a.execute:
            continue
        os.makedirs(d, exist_ok=True)
        rc, out = Q.run(argv, timeout=1800)
        mp = os.path.join(d, "WISEFT_DONE.json")
        if rc != 0 or not os.path.exists(mp):
            print("seed %d: not done yet" % s)
            continue
        M = json.load(open(mp, encoding="utf-8"))
        okf = all(os.path.isfile(os.path.join(d, *k.split("/"))) and Q.sha256_file(os.path.join(d, *k.split("/"))) == h
                  for k, h in M.get("files_sha256", {}).items())
        ok = (okf and M.get("all_checks_pass") is True and M.get("label") == lab and M.get("a3_ema_fp32_sha256") ==
              x["ema_fp32_sha256"] and M.get("a3_ema_fp16_sha256") == x["ema_fp16_sha256"] and M.get("wise_fp16_sha256"))
        if not ok:
            Q.append_eval(ctx, "wiseft_rejected", job=a.job, seed=s, reason="WISEFT_DONE.json does not verify")
            print("seed %d: marker does NOT verify: rejected (the next WiSE-FT job writes a new output folder)" % s)
            continue
        local = os.path.join(d, "%s__ema_fp16.safetensors" % lab)
        Q.append_eval(ctx, "wiseft_model", label=lab, seed=s, source_job=a.job,
                      uri="%s/%s__ema_fp16.safetensors" % (src, lab), sha256=M["wise_fp16_sha256"],
                      local_path=os.path.relpath(local, ctx.root).replace("\\", "/"), marker_sha256=Q.sha256_file(mp),
                      a3_job=x["a3_job"])
        print("seed %d: %s recorded" % (s, lab))         # review m6: no hash printed
    if not a.execute:
        print("(nothing run: add --execute)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "launch", "collect"))
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--provisioning", choices=("auto", "standard", "spot"), default="auto")
    ap.add_argument("--gpu-quota", type=int, choices=(1, 2), default=1)
    ap.add_argument("--settings-override", default=None)
    ap.add_argument("--deviation", default=None)
    ap.add_argument("--skip-gcloud", action="store_true")
    ap.add_argument("--skip-process-check", action="store_true")
    ap.add_argument("--job")
    ap.add_argument("--attempt", type=int)
    ap.add_argument("--root", default=Q.DEFAULT_ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    ctx = Q.Ctx(a.root)
    try:
        if a.cmd == "plan":
            return cmd_plan(ctx, a)
        if a.cmd == "launch":
            return cmd_plan(ctx, a, execute=a.execute)
        if not a.job:
            raise Q.Refused("collect needs --job")
        return cmd_collect(ctx, a)
    except Q.Refused as exc:
        print("REFUSED: %s" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
