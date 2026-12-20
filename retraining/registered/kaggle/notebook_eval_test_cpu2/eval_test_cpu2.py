#!/usr/bin/env python3
"""PRIVATE Kaggle notebook (CPU): tests of the evaluation programs (eval_programs/) on the RELEASED model A0 only and on
synthetic data.  No fine-tuned model exists or is used.  Outputs: /kaggle/working/eval_test_cpu2 (small JSON/text)."""

import os
import subprocess
import sys
import time

T0 = time.time()
RES = "/kaggle/working/eval_test_cpu2"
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


def run(tag, args, timeout=4 * 3600):
    with open(os.path.join(RES, tag + "_stdout.txt"), "w") as f:
        try:
            rc = subprocess.run([sys.executable, "-B", "-u"] + args, stdout=f, stderr=subprocess.STDOUT,
                                timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -999
    log("%s rc=%s" % (tag, rc))
    return rc


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stim==1.16.0", "pymatching==2.4.0", "gmpy2==2.2.1",
                "mpmath==1.3.0"])
EP = os.path.dirname(find("e1_certified.py"))
SRC = os.path.dirname(find("screen_torch.py"))
PREP = os.path.dirname(find("eval_fp16.py"))
DATA = os.path.dirname(find("certified_fast_d17.json"))
W = find("ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors")
common = ["--src", SRC, "--prep", PREP, "--weights", W, "--label", "A0"]
run("e3_singles_A0", [os.path.join(EP, "e3_search.py"), "singles"] + common + ["--out", os.path.join(RES, "e3_singles_A0.json")])
run("e3b_A0", [os.path.join(EP, "e3_search.py"), "e3b"] + common +
    ["--data", find("certified_fast_d9.json"), "--out", os.path.join(RES, "e3b_A0.json")])
run("e3a_A0_cpu", [os.path.join(EP, "e3_search.py"), "e3a"] + common +
    ["--list", find("e3a_list_d9.npz"), "--limit", "50000", "--out", os.path.join(RES, "e3a_A0_cpu.json")])
run("e6_synthetic", ["-c", "import sys, json; sys.path[:0] = [%r, %r]; import e6_hardware as E; "
                     "print(json.dumps(E.synthetic_self_test(5, 5, 'X'))); print(json.dumps(E.synthetic_self_test(3, 3, 'Z')))"
                     % (SRC, EP)])
open(os.path.join(RES, "STATUS.txt"), "w").write("DONE\n")
log("END")
