#!/usr/bin/env python3
"""PRIVATE Kaggle notebook (CPU): tests of the evaluation programs (eval_programs/) on the RELEASED model A0 only and on
synthetic data.  No fine-tuned model exists or is used.  Outputs: /kaggle/working/eval_test_cpu (small JSON/text)."""

import os
import subprocess
import sys
import time

T0 = time.time()
RES = "/kaggle/working/eval_test_cpu"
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
run("stats_tests", [os.path.join(EP, "test_eval_stats.py")])
run("hypotheses_synthetic", [os.path.join(EP, "test_hypotheses_synthetic.py"), os.path.join(RES, "synthetic")])
run("numpy_stats", ["-c", "import sys; sys.path.insert(0, %r); import stats as S, json; "
                    "print(json.dumps({'all_plus_20': S.sign_flip_test([1.0]*20, 100000, 20261201), "
                    "'balanced': S.sign_flip_test([1.0, -1.0]*10, 100000, 20261201), "
                    "'boot': S.bootstrap_mean_ci([1.0, 0.0]*50, 10000, 20261201)}))" % EP])
run("e1_A0", [os.path.join(EP, "e1_certified.py")] + common +
    ["--data-dir", DATA, "--split", find("split_d9_v2.json"), "--h1", find("h1_certified_sample.json"),
     "--overlap", find("overlap_report_d9.json"), "--out", os.path.join(RES, "e1_A0.json")])
run("e1_A0_controls_proofs", [os.path.join(EP, "e1_certified.py")] + common +
    ["--data-dir", DATA, "--split", find("split_d9_v2.json"), "--h1", find("h1_certified_sample.json"),
     "--overlap", find("overlap_report_d9.json"), "--a5v3", find("a5v3_controls_d9.json"),
     "--collections", "controls_a5v3", "--limit", "24", "--out", os.path.join(RES, "e1_A0_controls.json")])
run("e3_singles_A0", [os.path.join(EP, "e3_search.py"), "singles"] + common + ["--out", os.path.join(RES, "e3_singles_A0.json")])
run("e3b_A0", [os.path.join(EP, "e3_search.py"), "e3b"] + common +
    ["--data", find("certified_fast_d9.json"), "--out", os.path.join(RES, "e3b_A0.json")])
run("e6_synthetic", ["-c", "import sys, json; sys.path[:0] = [%r, %r]; import e6_hardware as E; "
                     "print(json.dumps(E.synthetic_self_test(5, 5, 'X'))); print(json.dumps(E.synthetic_self_test(3, 3, 'Z')))"
                     % (SRC, EP)])
open(os.path.join(RES, "STATUS.txt"), "w").write("DONE\n")
log("END")
