# -*- coding: utf-8 -*-
"""
certify_new_driver.py -- runs eval_programs_extra/certify_new_failures.py for fine-tuned models (registration
Section 7, R4: new failures "with their weights and certificates").  Written before unblinding; it REFUSES to run
before orchestrator/UNBLINDED.txt exists, because it reads stored outputs of the frozen e3_search.py e3a.

For a model M it takes, from the inputs file of the tables (paper/retraining/inputs.json, key "e3a"), the E3a output
of M and of A0, forms the new failures (rows of the registered list that fail for M and not for A0, per basis),
checks that the weight file it will use has the SHA-256 that M's E3a output recorded, and calls the program.

  python -B paper/retraining/certify_new_driver.py plan
  python -B paper/retraining/certify_new_driver.py run --labels A3_1101,A3_1102 [--python EXE] [--workers 2] [--hours 6]
Outputs: runs/certify_new/<label>/{indices.json, certify_new_<label>.json, stdout.txt}; an existing complete output
is never overwritten.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
UNBLINDED = os.path.join(ROOT, "orchestrator", "UNBLINDED.txt")
PROGRAM = os.path.join(ROOT, "eval_programs_extra", "certify_new_failures.py")
LIST = os.path.join(ROOT, "kaggle", "resultados", "2026-12-01_e3a_list", "e3a", "e3a_list_d9.npz")
LIST_SHA256 = "fbbef6a16c322237e5d8acdb1a514fbb974f347032b0d24dd81df78a5b67cb5a"
A0_WEIGHTS = os.path.join(ROOT, "downloads", "nvidia_weights", "fast",
                          "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors")
DATA = os.path.join(ROOT, "release", "data", "certified_fast_d9.json")
SHIM = os.path.join(ROOT, "eval_shim")
OUTDIR = os.path.join(ROOT, "runs", "certify_new")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_inputs(path):
    d = json.load(io.open(path, encoding="utf-8"))
    return {lab: os.path.join(ROOT, p) for lab, p in d.get("e3a", {}).items()}


def weights_of(label, want_sha):
    """the local weight file of the model whose SHA-256 is the one its E3a output recorded."""
    cands = sorted(glob.glob(os.path.join(ROOT, "kaggle", "dataset_eval_models", "build", "*",
                                          "%s__ema_fp16.safetensors" % label)), reverse=True)
    for c in cands:
        if sha(c) == want_sha:
            return c
    return None


def new_indices(e3a_model, e3a_a0):
    m = json.load(io.open(e3a_model, encoding="utf-8"))
    a = json.load(io.open(e3a_a0, encoding="utf-8"))
    if m["list_file_sha256"] != LIST_SHA256 or a["list_file_sha256"] != LIST_SHA256:
        raise SystemExit("REFUSED: an E3a output was not computed on the registered list")
    idx = {"source": {"definition": "rows of the registered list failing for the model and not for A0 "
                                    "(failing_indices of the two outputs of the frozen e3_search.py e3a)",
                      "e3a_model": os.path.relpath(e3a_model, ROOT).replace("\\", "/"),
                      "e3a_model_sha256": sha(e3a_model),
                      "e3a_a0": os.path.relpath(e3a_a0, ROOT).replace("\\", "/"), "e3a_a0_sha256": sha(e3a_a0),
                      "list_file_sha256": LIST_SHA256}}
    for b in ("X", "Z"):
        fm, fa = set(m["bases"][b]["failing_indices"]), set(a["bases"][b]["failing_indices"])
        idx[b] = sorted(fm - fa)
        idx["source"]["counts_" + b] = {"model_failing": len(fm), "a0_failing": len(fa), "new": len(fm - fa),
                                        "a0_failing_fixed_by_model": len(fa - fm)}
    return idx, m["model_info"]["file_sha256"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run"))
    ap.add_argument("--inputs", default=os.path.join(HERE, "inputs.json"))
    ap.add_argument("--labels", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--hours", type=float, default=6.0)
    a = ap.parse_args(argv)
    if not os.path.exists(UNBLINDED):
        print("REFUSED: orchestrator/UNBLINDED.txt does not exist (this tool reads stored E3a outputs)")
        return 1
    e3a = load_inputs(a.inputs)
    if "A0" not in e3a:
        print("REFUSED: no E3a output of A0 in %s" % os.path.relpath(a.inputs, ROOT))
        return 1
    if a.cmd == "plan":
        for lab in sorted(e3a):
            if lab == "A0":
                continue
            done = os.path.join(OUTDIR, lab, "certify_new_%s.json" % lab)
            state = "no output yet"
            if os.path.exists(done):
                state = "output: complete=%s" % json.load(io.open(done, encoding="utf-8")).get("complete")
            print("%-12s E3a output on disk: %s; %s" % (lab, os.path.exists(e3a[lab]), state))
        return 0
    if sha(LIST) != LIST_SHA256:
        print("REFUSED: the list file on disk is not the registered one")
        return 1
    rc_all = 0
    for lab in [x for x in a.labels.split(",") if x]:
        if lab not in e3a or lab == "A0":
            print("%s: no E3a output in the inputs file; skipped" % lab)
            rc_all = 2
            continue
        out_dir = os.path.join(OUTDIR, lab)
        out = os.path.join(out_dir, "certify_new_%s.json" % lab)
        if os.path.exists(out) and json.load(io.open(out, encoding="utf-8")).get("complete"):
            print("%s: complete output exists; kept" % lab)
            continue
        idx, wsha = new_indices(e3a[lab], e3a["A0"])
        w = weights_of(lab, wsha)
        if w is None:
            print("%s: no local weight file with the SHA-256 recorded by its E3a output; skipped" % lab)
            rc_all = 2
            continue
        os.makedirs(out_dir, exist_ok=True)
        idx["source"]["weights_sha256"] = wsha
        ipath = os.path.join(out_dir, "indices.json")
        with io.open(ipath, "w", encoding="utf-8", newline="\n") as f:
            json.dump(idx, f, indent=1, sort_keys=True)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONSTARTUP", "PYTHONHOME")}
        env.update({"PYTHONPATH": SHIM, "PYTHONDONTWRITEBYTECODE": "1"})     # the eval shim (note of 2026-12-06)
        cmd = [a.python, "-B", "-u", PROGRAM, "--src", os.path.join(ROOT, "release", "src"),
               "--prep", os.path.join(ROOT, "data_prep"), "--evalp", os.path.join(ROOT, "eval_programs"),
               "--weights", w, "--label", lab, "--a0-weights", A0_WEIGHTS, "--data", DATA, "--list", LIST,
               "--indices", ipath, "--out", out, "--workers", str(a.workers), "--hours", str(a.hours)]
        with open(os.path.join(out_dir, "stdout.txt"), "w") as fo:
            rc = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, env=env, cwd=out_dir).returncode
        ok = os.path.exists(out) and json.load(io.open(out, encoding="utf-8")).get("complete")
        print("%s: rc=%d complete=%s (new failures X %d, Z %d)" % (lab, rc, ok, len(idx["X"]), len(idx["Z"])))
        rc_all = rc_all or rc
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
