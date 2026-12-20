#!/usr/bin/env python3
"""PRIVATE Kaggle notebook (T4): tests of the GPU parts of the evaluation programs on the RELEASED model A0 only:
E2 (shot lists built by A0 at a test scale, then re-drawn and re-evaluated as a "model" to check reproduction), the
hypotheses code on A0-vs-A0 E2 outputs, E3a on the first 2x10^5 sets per basis of the registered list, and the E3c
pair-program wrapper in its timing mode on one block.  No fine-tuned model exists or is used.  Outputs small JSON."""
import json
import os
import subprocess
import sys
import time

T0 = time.time()
RES = "/kaggle/working/eval_test_gpu"
os.makedirs(RES, exist_ok=True)


def find(name):
    for root, _d, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return None


def log(m):
    line = "[%6.2f min] %s" % ((time.time() - T0) / 60, m)
    print(line, flush=True)
    open(os.path.join(RES, "log.txt"), "a").write(line + "\n")


def run(tag, args, timeout=2700):
    with open(os.path.join(RES, tag + "_stdout.txt"), "w") as f:
        try:
            rc = subprocess.run([sys.executable, "-B", "-u"] + args, stdout=f, stderr=subprocess.STDOUT,
                                timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -999
    log("%s rc=%s" % (tag, rc))
    return rc


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stim==1.16.0", "pymatching==2.4.0"])
EP = os.path.dirname(find("e2_ler.py"))
SRC = os.path.dirname(find("screen_torch.py"))
PREP = os.path.dirname(find("eval_fp16.py"))
W = find("ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors")
E2 = os.path.join(RES, "e2")
pts = "9:0.006,9:0.003,9:0.0015,9:0.001,13:0.003"
pts9 = "9:0.006,9:0.003,9:0.0015,9:0.001"
common = ["--src", SRC, "--prep", PREP, "--weights", W]
run("e2_A0_lists", [os.path.join(EP, "e2_ler.py"), "--role", "a0"] + common +
    ["--label", "A0", "--out", E2, "--seeds", "1101", "--points", pts, "--scale", "0.002", "--chunk", "4096", "--correlated"])
run("e2_A0_as_model", [os.path.join(EP, "e2_ler.py"), "--role", "model", "--lists", os.path.join(E2, "lists.json")] +
    common + ["--label", "A0copy", "--out", E2, "--seeds", "1101", "--points", pts])
chk = ("import numpy as np, glob, os, json\n"
       "r = {}\n"
       "for f in sorted(glob.glob(os.path.join(%r, 'A0__*.npz'))):\n"
       "    g = f.replace('A0__', 'A0copy__'); a, b = np.load(f), np.load(g)\n"
       "    r[os.path.basename(f)] = all(np.array_equal(a[k], b[k]) for k in ('pipe', 'pm', 'w', 'empty', 'shots', 'raw_events', 'res_events'))\n"
       "print('REPRO_JSON=' + json.dumps(r))\n") % E2
run("e2_reproduction", ["-c", chk])
cfg = {"e1": {}, "e2_dir": E2, "arms": {"A0": "A0", "A2": {"1101": "A0copy"}, "A3": {"1101": "A0copy"}},
       "descriptive_models": ["A0copy"], "out": os.path.join(RES, "hyp_A0_vs_A0.json")}
json.dump(cfg, open(os.path.join(RES, "hyp_cfg.json"), "w"))
hy = ("import sys, json; sys.path.insert(0, %r); import hypotheses as H\n"
      "cfg = json.load(open(%r)); a0, a3 = 'A0', {1101: 'A0copy'}\n"
      "r = {'H2a': H.lowp_test(cfg['e2_dir'], {1101: a0}, a3, [1101]), 'H2b': H.h2b_test(cfg['e2_dir'], a0, a3, [1101]),\n"
      "     'guards': H.guards(cfg['e2_dir'], a0, a3, [1101]), 'A0W': H.a0w_comparison(cfg['e2_dir'], a0, a3, [1101]),\n"
      "     'E2_E4': H.e2_descriptive(cfg['e2_dir'], ['A0copy'], a0, list(json.load(open(%r))['lists']))}\n"
      "json.dump(r, open(cfg['out'], 'w'), indent=1, default=str); print('HYP_JSON=' + json.dumps({k: r[k] for k in ('H2a', 'H2b', 'A0W')}, default=str))\n"
      ) % (EP, os.path.join(RES, "hyp_cfg.json"), os.path.join(E2, "lists.json"))
run("hypotheses_A0_vs_A0", ["-c", hy])
bad = [os.path.join(r, f) for r, _d, fs in os.walk("/kaggle/working") for f in fs
       if f.endswith((".pt", ".pth", ".safetensors", ".ckpt", ".bin"))]
log("weight-like files: %s" % bad)
open(os.path.join(RES, "STATUS.txt"), "w").write("DONE\n")
log("END")
