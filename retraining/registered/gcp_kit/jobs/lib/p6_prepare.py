# -*- coding: utf-8 -*-
"""
p6_prepare.py -- inputs of one training run.  Runs inside the Google Cloud VM (or the Kaggle kernel), in the job's
Python environment.

  repo         copy NVIDIA's tree (from the code tarball), check every file against the git blob SHA-1 of commit
               2747f529 (tree listing staged with it), apply the patches, write the full diff and its sha256.
               --mode study : P1, P2h, P3 (nvidia_patches.py, registered) + F1/F2, P4h/P4v/P5h/P6R (nvidia_patches_p6.py)
               --mode t4ref : F1/F2 exactly as the Kaggle T4 feasibility measurement (nothing else; preregistration
                              Section 9, item 1)
  weights      released Fast safetensors -> fp32 .pt for NVIDIA's loader (as train_feasibility.py step 3), with the
               SHA-256 check of the released file and the fp16 -> fp32 -> fp16 round-trip check.
  pool         the fixed examples of an arm: A3/A4 = certified cases of the training split (split_d9_v2.json, 294);
               A5 = matched controls of training cases (a5v3_controls_d9.json; needs their converted NVIDIA targets).
  fingerprint  the run's identity (arm, seed, N, f, patch/pool/weights/code hashes) used to refuse a wrong resume.
Prints one JSON line "P6_PREPARE_JSON=..." per command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

WEIGHT_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
WEIGHT_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
COMMIT = "2747f529d7056e20ec3d70870a107801fdc7fa3c"
ARMS = {  # preregistration Sections 4.1-4.2
    "A1": {"noise": "nvidia", "pool": None},
    "A2": {"noise": "mix", "pool": None},
    "A3": {"noise": "mix", "pool": "certified"},
    "A4": {"noise": "nvidia", "pool": "certified"},
    "A5": {"noise": "mix", "pool": "a5v3"},
    "A3L2SP": {"noise": "mix", "pool": "certified"},     # variants on A3's data (preregistration Section 4.6)
    "A3PCT": {"noise": "mix", "pool": "certified"},
}
# Registered pool hashes (in full; preregistration Section 4.3): a pool that differs stops the run
EXPECTED_POOL_SHA256 = {
    "certified": "0c056d9d9e1a17babb4f31f1f3d08b2b59befa687e463edb6644cae1a4468320",   # 294 training cases (170 X, 124 Z)
    "a5v3": "acb39144fa1670ee7b3472cca5d2cd00036345c6711b836efa7c585a2e1a9279",        # 207 controls (110 X, 97 Z)
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_blob_sha1(path):
    with open(path, "rb") as f:
        b = f.read()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def emit(d):
    print("P6_PREPARE_JSON=" + json.dumps(d, sort_keys=True), flush=True)


def cmd_repo(a):
    tree = json.load(open(a.tree, encoding="utf-8"))
    blobs = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    bad, checked = [], 0
    for rel, sha in blobs.items():
        p = os.path.join(a.src, rel)
        if os.path.islink(p) or not os.path.isfile(p):
            continue                                     # symlinks / files absent from the archive: listed below
        checked += 1
        if git_blob_sha1(p) != sha:
            bad.append(rel)
    missing = [rel for rel in blobs if not os.path.lexists(os.path.join(a.src, rel))]
    if bad or not checked:
        emit({"cmd": "repo", "ok": False, "reason": "files differ from commit %s" % COMMIT, "bad": bad[:50]})
        return 3
    if os.path.exists(a.dst):
        emit({"cmd": "repo", "ok": False, "reason": "destination exists (each launch uses a fresh copy): " + a.dst})
        return 3
    shutil.copytree(a.src, a.dst, symlinks=True)
    sys.path.insert(0, a.data_prep)
    import nvidia_patches_p6
    if a.mode == "study":
        import nvidia_patches
        diff = nvidia_patches_p6.apply_study(a.dst, nvidia_patches)
    elif a.mode == "t4ref":
        diff = nvidia_patches_p6.apply_feasibility_only(a.dst)
    else:
        emit({"cmd": "repo", "ok": False, "reason": "unknown mode " + a.mode})
        return 2
    with open(a.out_diff, "w", encoding="utf-8", newline="\n") as f:
        f.write(diff)
    d = {"cmd": "repo", "ok": True, "mode": a.mode, "commit": COMMIT, "files_checked_against_commit": checked,
         "files_listed_but_absent": len(missing), "patch_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
         "patch_files_sha256": {n: sha256_file(os.path.join(a.data_prep, n))
                                for n in ("nvidia_patches.py", "nvidia_patches_p6.py", "noise_mix.py",
                                          "certified_mix_v2.py") if os.path.exists(os.path.join(a.data_prep, n))}}
    emit(d)
    return 0


def cmd_weights(a):
    import torch
    from safetensors.torch import load_file
    sha = sha256_file(a.safetensors)
    if sha != WEIGHT_SHA256:
        emit({"cmd": "weights", "ok": False, "reason": "released weight file sha256 differs", "sha256": sha})
        return 3
    sd16 = load_file(a.safetensors)
    sd32 = {k: v.float().contiguous() for k, v in sd16.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(sd32, a.out)
    back = torch.load(a.out, map_location="cpu", weights_only=True)
    exact = set(back) == set(sd16) and all(torch.equal(back[k], sd16[k].float()) for k in sd16)
    exact16 = all(torch.equal(back[k].half(), sd16[k]) for k in sd16)
    emit({"cmd": "weights", "ok": bool(exact and exact16), "released_sha256": sha, "fp32_pt_sha256": sha256_file(a.out),
          "n_tensors": len(sd16), "roundtrip_fp32_exact": bool(exact), "roundtrip_fp16_exact": bool(exact16)})
    return 0 if (exact and exact16) else 3


def cmd_pool(a):
    import numpy as np
    spec = ARMS[a.arm]
    if spec["pool"] is None:
        emit({"cmd": "pool", "ok": True, "arm": a.arm, "pool": None})
        return 0
    split = json.load(open(a.split, encoding="utf-8"))
    train_ids = {cid for cid, part in split["cases"].items() if part == "train"}
    if spec["pool"] == "certified":
        z = np.load(a.certified_npz, allow_pickle=False)
        keep = [i for i, cid in enumerate(z["case_id"].tolist()) if cid in train_ids]
        src_sha = sha256_file(a.certified_npz)
    else:
        if not (a.controls_npz and os.path.exists(a.controls_npz)):
            emit({"cmd": "pool", "ok": False, "arm": a.arm,
                  "reason": "A5 needs the NVIDIA targets of its matched controls (nvidia_targets_a5v3_controls_d9.npz); "
                            "the file is missing"})
            return 3
        ctl = json.load(open(a.controls_json, encoding="utf-8"))["controls"]
        src_of = {c["label"]: c["source_case"] for c in ctl}
        z = np.load(a.controls_npz, allow_pickle=False)
        keep = [i for i, lab in enumerate(z["case_id"].tolist()) if src_of.get(lab) in train_ids]
        src_sha = sha256_file(a.controls_npz)
    ids = z["case_id"][keep]
    out = {"case_id": ids, "basis": z["basis"][keep], "trainX": z["trainX"][keep], "trainY": z["trainY"][keep]}
    np.savez(a.out, **out)                                # uncompressed: byte-stable for the hash below
    h = hashlib.sha256()
    for k in ("case_id", "basis", "trainX", "trainY"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(out[k]).tobytes())
    counts = {b: int((out["basis"] == b).sum()) for b in ("X", "Z")}
    if h.hexdigest() != EXPECTED_POOL_SHA256[spec["pool"]]:
        emit({"cmd": "pool", "ok": False, "arm": a.arm, "reason": "pool arrays differ from the registered hash",
              "pool_arrays_sha256": h.hexdigest(), "expected": EXPECTED_POOL_SHA256[spec["pool"]]})
        return 3
    emit({"cmd": "pool", "ok": True, "arm": a.arm, "kind": spec["pool"], "source_sha256": src_sha,
          "pool_arrays_sha256": h.hexdigest(), "n": int(len(ids)), "per_basis": counts})
    return 0


def cmd_fingerprint(a):
    d = {"nvidia_commit": COMMIT}
    for kv in a.kv:
        k, _, v = kv.partition("=")
        d[k] = v
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(d, f, sort_keys=True, indent=1)
    emit({"cmd": "fingerprint", "ok": True, "fingerprint": d})
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("repo")
    p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p.add_argument("--tree", required=True); p.add_argument("--data-prep", required=True)
    p.add_argument("--mode", choices=["study", "t4ref"], required=True); p.add_argument("--out-diff", required=True)
    p = sub.add_parser("weights")
    p.add_argument("--safetensors", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--arm", choices=sorted(ARMS), required=True); p.add_argument("--split", required=True)
    p.add_argument("--certified-npz", required=True); p.add_argument("--controls-npz", default="")
    p.add_argument("--controls-json", default=""); p.add_argument("--out", required=True)
    p = sub.add_parser("fingerprint")
    p.add_argument("--out", required=True); p.add_argument("kv", nargs="*")
    a = ap.parse_args()
    return {"repo": cmd_repo, "weights": cmd_weights, "pool": cmd_pool, "fingerprint": cmd_fingerprint}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
