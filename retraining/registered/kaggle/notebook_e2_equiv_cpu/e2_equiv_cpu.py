#!/usr/bin/env python3
"""PRIVATE Kaggle notebook (CPU): amendment 2 -- the accelerated E2 (e2_ler_fast.py) re-run, without a GPU (f64), on the
frozen A0 test lists of the frozen E2 test (output of ideaa-eval-test-gpu v4), compared bit for bit with the frozen
model-role outputs (A0copy); plus a CPU profile of the non-network stages.  A0 only.  Outputs small JSON."""
import os
import subprocess
import sys
import time

T0 = time.time()
RES = "/kaggle/working/e2_equiv"
os.makedirs(RES, exist_ok=True)


def find(name):
    for root, _d, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return None


def run(tag, args):
    with open(os.path.join(RES, tag + "_stdout.txt"), "w") as f:
        rc = subprocess.run([sys.executable, "-B", "-u"] + args, stdout=f, stderr=subprocess.STDOUT).returncode
    open(os.path.join(RES, "log.txt"), "a").write("[%6.1f min] %s rc=%s\n" % ((time.time() - T0) / 60, tag, rc))
    return rc


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stim==1.16.0", "pymatching==2.4.0"])
EP = os.path.dirname(find("e2_ler_fast.py"))
SRC = os.path.dirname(find("screen_torch.py"))
PREP = os.path.dirname(find("eval_fp16.py"))
W = find("ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors")
LISTS = find("lists.json")
FROZEN = os.path.dirname(LISTS)
FAST = os.path.join(RES, "fast")
run("profile_cpu", [os.path.join(EP, "e2_profile_cpu.py"), SRC, os.path.join(RES, "profile_cpu.json")])
run("e2_fast_cpu", [os.path.join(EP, "e2_ler_fast.py"), "--lists", LISTS, "--a0-dir", FROZEN, "--a0-label", "A0",
                    "--src", SRC, "--prep", PREP, "--weights", W, "--label", "A0fast", "--out", FAST,
                    "--seeds", "1101", "--points", "9:0.006,9:0.003,9:0.0015,9:0.001,13:0.003", "--no-gpu"])
run("equivalence", [os.path.join(EP, "e2_equivalence.py"), FROZEN, "A0copy", FAST, "A0fast", LISTS,
                    os.path.join(RES, "equivalence.json")])
open(os.path.join(RES, "STATUS.txt"), "w").write("DONE\n")
