# -*- coding: utf-8 -*-
"""build_notebook.py -- writes e1_a0w_kaggle.py from notebook_template.py: embeds eval_programs_extra/e1_a0w.py
(base64 + SHA-256) and the SHA-256 of every local input the notebook must find unchanged on Kaggle.
Run from anywhere: python -B build_notebook.py.  It never pushes."""
import base64
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # L_decoder_audit
INPUTS = {
    "eval_programs/e1_certified.py": "eval_programs/e1_certified.py",
    "eval_programs/eval_common.py": "eval_programs/eval_common.py",
    "data_prep/eval_fp16.py": "data_prep/eval_fp16.py",
    "data_prep/split_d9_v2.json": "data_prep/split_d9_v2.json",
    "data_prep/h1_certified_sample.json": "data_prep/h1_certified_sample.json",
    "data_prep/overlap_report_d9.json": "data_prep/overlap_report_d9.json",
    "weights/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors":
        "downloads/nvidia_weights/fast/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors",
}
for m in ("circuit", "encode", "model", "pipeline", "st_reader", "_util"):
    INPUTS["release/src/%s.py" % m] = "release/src/%s.py" % m
for f in ("certified_fast_d9.json", "certified_fast_d11.json", "certified_fast_d13.json",
          "certified_fast_d13_search.json", "certified_fast_d17.json", "certified_fast_d21.json"):
    INPUTS["release/data/" + f] = "release/data/" + f


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    prog = open(os.path.join(ROOT, "eval_programs_extra", "e1_a0w.py"), "rb").read()
    exp = {k: sha(os.path.join(ROOT, v)) for k, v in sorted(INPUTS.items())}
    t = open(os.path.join(HERE, "notebook_template.py"), encoding="utf-8").read()
    t = t.replace("__PROGRAM_SHA256__", hashlib.sha256(prog).hexdigest())
    t = t.replace("__PROGRAM_B64__", base64.b64encode(prog).decode("ascii"))
    t = t.replace("__EXPECTED__", json.dumps(exp, indent=1))
    open(os.path.join(HERE, "e1_a0w_kaggle.py"), "w", encoding="utf-8", newline="\n").write(t)
    print(json.dumps({"program_sha256": hashlib.sha256(prog).hexdigest(), "inputs": exp}, indent=1))


if __name__ == "__main__":
    main()
