# -*- coding: utf-8 -*-
"""
p6_speed.py -- parse NVIDIA trainer logs into throughput numbers, the same way as the T4 measurement
(kaggle/notebook_train_feasibility/train_feasibility.py, run_training) so that L4 and T4 numbers are comparable.

  parse      one run log -> JSON (training epochs and validation passes kept apart)
  summarize  several parsed runs + the environment record -> speedtest.json with ratios to the T4 reference
"""
from __future__ import annotations

import argparse
import json
import re
import sys

RE_TRAIN = re.compile(r"train_epoch_generator: Completed (\d+) batches in ([\d.]+)s \(([\d.]+)ms/batch\), "
                      r"avg_loss=(\S+)")
RE_VAL = re.compile(r"\[Validation\] Completed (\d+) batches in ([\d.]+)s \(([\d.]+)ms/batch\)")
RE_EFF = re.compile(r"\[Epoch (\d+)\] Effective batch size: (\d+) \((\d+) . (\d+) . (\d+)\)")

# Kaggle T4 feasibility measurement, feas_results/summary.json (Kaggle T4 x2, driver 580.178.04, torch 2.11.0+cu128, 2026-11-30):
# training epoch 1 (per-GPU batch 2048, 73,728 samples) of each run; epoch 0 used per-GPU batch 512.
T4_REFERENCE = {
    "source": "kaggle/resultados/2026-11-30_195632_train_feasibility/feas_results/summary.json",
    "main_amp_1gpu": {"epoch1_bs2048_samples_per_s": 1642.0, "epoch1_steps": 36, "epoch1_seconds": 44.9,
                      "epoch0_bs512_samples_per_s": 912.5, "wall_s": 197.4, "overhead_s": 51.2},
    "main_2gpu_amp": {"epoch1_bs2048_samples_per_s": 2751.0, "epoch1_steps": 18, "epoch1_seconds": 26.8,
                      "epoch0_bs512_samples_per_s": 1599.3, "wall_s": 166.4, "overhead_s": 83.0},
    "main_fp32_1gpu": {"epoch1_bs2048_samples_per_s": 290.6, "epoch1_steps": 36, "epoch1_seconds": 253.7},
}


def parse_log(text, gpus, samples_per_epoch):
    effs = {int(m.group(1)): {"effective": int(m.group(2)), "per_gpu": int(m.group(3)), "accumulate": int(m.group(4)),
                              "world": int(m.group(5))} for m in RE_EFF.finditer(text)}
    train = []
    for i, m in enumerate(RE_TRAIN.finditer(text)):
        steps, secs = int(m.group(1)), float(m.group(2))
        bs = effs.get(i, {}).get("per_gpu") or (samples_per_epoch // max(1, steps * gpus))
        samples = steps * bs * gpus
        train.append({"epoch": i, "steps": steps, "seconds": secs, "ms_per_batch": float(m.group(3)),
                      "per_gpu_batch": bs, "samples": samples,
                      "samples_per_s": round(samples / secs, 1) if secs > 0 else None, "avg_loss": m.group(4)})
    val = [{"steps": int(m.group(1)), "seconds": float(m.group(2))} for m in RE_VAL.finditer(text)]
    errs = [l for l in text.splitlines() if re.search(r"(?i)traceback|out of memory|cuda error|RuntimeError|Killed", l)]
    return {"train_epochs": train, "validation": val, "effective_batch": effs, "error_lines": errs[:20]}


def cmd_parse(a):
    with open(a.log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    d = parse_log(text, a.gpus, a.samples_per_epoch)
    d.update({"name": a.name, "gpus": a.gpus, "samples_per_epoch": a.samples_per_epoch, "rc": a.rc,
              "wall_s": a.wall_s, "settings": json.loads(a.settings) if a.settings else {}})
    d["train_seconds_total"] = round(sum(e["seconds"] for e in d["train_epochs"]), 1)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    print(json.dumps({k: d[k] for k in ("name", "rc", "train_epochs")}, default=str))
    return 0


def cmd_summarize(a):
    runs = {}
    for p in a.runs:
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        runs[r["name"]] = r
    env = json.load(open(a.env, encoding="utf-8")) if a.env else {}
    ratios = {}
    for name, ref in (("t4ref_amp_1gpu", "main_amp_1gpu"), ("t4ref_amp_2gpu", "main_2gpu_amp"),
                      ("t4ref_fp32_1gpu", "main_fp32_1gpu")):
        r = runs.get(name)
        if r and len(r["train_epochs"]) >= 2 and r["train_epochs"][1]["samples_per_s"]:
            l4 = r["train_epochs"][1]["samples_per_s"]
            ratios[name] = {"l4_epoch1_samples_per_s": l4,
                            "t4_epoch1_samples_per_s": T4_REFERENCE[ref]["epoch1_bs2048_samples_per_s"],
                            "s_ratio": round(l4 / T4_REFERENCE[ref]["epoch1_bs2048_samples_per_s"], 3)}
    study = runs.get("study_settings")
    if study and study["train_epochs"]:
        e = study["train_epochs"][-1]
        ratios["study_settings"] = {"samples_per_s": e["samples_per_s"],
                                    "hours_for_N_2e7_training_loop_only": round(2e7 / e["samples_per_s"] / 3600, 3)
                                    if e["samples_per_s"] else None}
    out = {"what": "L4 throughput of NVIDIA's training loop, same settings as the Kaggle T4 feasibility measurement",
           "env": env, "runs": runs, "t4_reference": T4_REFERENCE, "comparison": ratios,
           "note": "epoch 1 (per-GPU batch 2048) is the number comparable with the T4 x2 reference of 2,751 samples/s; it is a "
                   "short window (18-36 steps) exactly as on the T4, so it includes the same warm-up effects"}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps(ratios, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--log", required=True); p.add_argument("--name", required=True)
    p.add_argument("--gpus", type=int, required=True); p.add_argument("--samples-per-epoch", type=int, required=True)
    p.add_argument("--rc", type=int, default=0); p.add_argument("--wall-s", type=float, default=0.0)
    p.add_argument("--settings", default=""); p.add_argument("--out", required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--runs", nargs="+", required=True); p.add_argument("--env", default="")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    return cmd_parse(a) if a.cmd == "parse" else cmd_summarize(a)


if __name__ == "__main__":
    sys.exit(main())
