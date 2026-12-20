#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage_tools.py -- builds, checks and lists what stage_inputs.sh puts in the private bucket.
Every file it stages is checked against the registered MANIFEST (osf_registration/2026-12-05_preregistration).
Standard library only.  It never calls gcloud; uploads are done by stage_inputs.sh through the G() wrapper.

  list     (read-only) every item that would be staged, with its local SHA-256 and, for registered files, the hash in
           the registered MANIFEST; exit 1 if any registered file differs or is missing.        [used by PRINT_ONLY=1]
  nvidia   fetch NVIDIA Ising-Decoding at the pinned commit file by file (GitHub tree listing + raw files) and check
           every file against its git blob SHA-1 from the commit tree.
  ours     copy our files: (a) every file listed in the registered MANIFEST (hash must match: frozen), (b) the
           study's job files (NEW_FILES: data_prep patches, gcp_kit/jobs, ...): each must match the registered
           MANIFEST, else refused.
           The tree listing of NVIDIA's commit is written canonically (sorted keys), so the package hash is stable.
  data     released Fast weights (SHA-256 22db7ad2...0a05) and the converted case data, plus DATA_MANIFEST.sha256.
  tar      deterministic tar.gz of the code folder (sorted, mtime 0, owner 0) with STAGE_MANIFEST.sha256 inside.
  wheels   after `pip download`: SHA256SUMS, PYVERSION, a check that every pinned requirement has a wheel.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request

COMMIT = "2747f529d7056e20ec3d70870a107801fdc7fa3c"
REPO = "NVIDIA/Ising-Decoding"
WEIGHT_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
WEIGHT_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
REG_MANIFEST = "osf_registration/2026-12-05_preregistration/MANIFEST.sha256"
# files of the registered MANIFEST that are NOT part of the code package (run control on the PC, evidence, notebooks
# pushed to Kaggle as kernels, data staged separately); everything else in the MANIFEST goes into audit/
NOT_IN_PACKAGE = ("gcp_kit/", "orchestrator/", "osf_registration/", "kaggle/notebook_p6_train/",
                  "kaggle/notebook_p6_pilot_e1/", "kaggle/notebook_a5v3_convert/",
                  "data_prep/a5v3_conversion_2026-12-04/")
NEW_FILES = ("data_prep/nvidia_patches_p6.py", "data_prep/test_nvidia_patches_p6.py",
             "gcp_kit/jobs/requirements_p6.txt", "gcp_kit/jobs/lib/jobs_lib.sh", "gcp_kit/jobs/lib/p6_resume.py",
             "gcp_kit/jobs/lib/p6_prepare.py", "gcp_kit/jobs/lib/p6_speed.py", "gcp_kit/jobs/lib/p6_compare.py",
             "gcp_kit/jobs/lib/test_p6_resume_io.py", "gcp_kit/jobs/speedtest/job.sh", "gcp_kit/jobs/train/job.sh",
             "gcp_kit/jobs/resume_test/job.sh", "gcp_kit/jobs/e2_equiv/job.sh", "gcp_kit/jobs/lib/p6_e2_verdict.py",
             "gcp_kit/jobs/lib/p6_verify_final.py", "gcp_kit/jobs/lib/p6_stream_ref.py",
             "gcp_kit/jobs/ws2shared_smoke/job.sh", "gcp_kit/jobs/pilot_e1/job.sh", "gcp_kit/jobs/lib/p6_wiseft.py",
             "gcp_kit/jobs/lib/test_p6_verify_final.py", "gcp_kit/study_settings.env", "gcp_kit/study_gates.py")
# every file above (and the new data) must match the registered MANIFEST
# data used by the training jobs: (project path, bucket path under data/)
DATA_FILES = (("data_prep/nvidia_targets_certified_d9_v2.npz", "p6/nvidia_targets_certified_d9_v2.npz"),
              ("data_prep/split_d9_v2.json", "p6/split_d9_v2.json"),
              ("data_prep/a5v3_controls_d9.json", "p6/a5v3_controls_d9.json"),
              ("data_prep/a5v3_conversion_2026-12-04/a5v3_convert/nvidia_targets_a5v3_controls_d9.npz",
               "p6/nvidia_targets_a5v3_controls_d9.npz"))
OPTIONAL_DATA = ()
# data of the matched controls (also checked against the registered MANIFEST below)
NEW_DATA_SHA256 = {
    "data_prep/a5v3_conversion_2026-12-04/a5v3_convert/nvidia_targets_a5v3_controls_d9.npz":
        "01289f57005b80690e4556e30e166496eee0153b3a09d20d65854dcb69b0ac65",   # Kaggle ideaa-a5v3-convert v1, PASS
}


def _manifest_entries(root):
    """[(path, sha256)] of the registered MANIFEST; a line marked [group...] names a listing file (itself hashed) whose
    "sha256  path" lines are expanded; trailing markers such as "[hash only: ...]" are ignored."""
    out = []
    p = os.path.join(root, REG_MANIFEST)
    if not os.path.exists(p):
        return out
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        sha, _, rest = line.partition("  ")
        path = rest.split("  ")[0].strip()
        if not (re.fullmatch(r"[0-9a-f]{64}", sha) and path):
            continue
        if "[group" in rest:
            g = os.path.join(root, path)
            if not os.path.exists(g) or sha256_file(g) != sha:
                out.append((path, "GROUP-CHANGED"))
                continue
            for gl in open(g, encoding="utf-8"):
                gs, _, gp = gl.strip().partition("  ")
                if re.fullmatch(r"[0-9a-f]{64}", gs) and gp.strip():
                    out.append((gp.strip(), gs))
            continue
        out.append((path, sha))
    return out


def read_registered(root):
    """{path: sha256} of every file in the registered MANIFEST (groups expanded)."""
    return {path: sha for path, sha in _manifest_entries(root)}
UA = {"User-Agent": "p6-stage-tools"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def blob_sha1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def read_manifests(root):
    """{project-relative path: registered sha256} of the files that go into the code package: every entry of the
    registered MANIFEST except NEW_FILES (staged separately below) and the paths in NOT_IN_PACKAGE."""
    reg = {}
    for path, sha in _manifest_entries(root):
        if path in NEW_FILES or path.startswith(NOT_IN_PACKAGE):
            continue
        if path in reg and reg[path] != sha:
            reg[path] = "CONFLICT"
        else:
            reg[path] = sha
    return reg


def safe_rel(p):
    p = p.replace("\\", "/")
    if p.startswith("/") or ".." in p.split("/") or ":" in p:
        raise ValueError("unsafe path %r" % p)
    return p


# ------------------------------------------------------------------------------------------------ list
def cmd_list(a):
    root = os.path.abspath(a.root)
    reg = read_manifests(root)
    bad = 0
    print("== code tarball (code/p6_code.tar.gz) ==")
    print("  nvidia/Ising-Decoding/  NVIDIA code at %s, fetched by `stage_tools.py nvidia`, each file checked "
          "against its git blob SHA-1" % COMMIT)
    n_ok = 0
    for path, sha in sorted(reg.items()):
        p = os.path.join(root, path)
        if sha == "CONFLICT":
            print("  CONFLICT between manifests: %s" % path); bad += 1; continue
        if not os.path.exists(p):
            print("  MISSING (registered) %s" % path); bad += 1; continue
        got = sha256_file(p)
        if got != sha:
            print("  CHANGED (registered %s..., now %s...) %s" % (sha[:12], got[:12], path)); bad += 1
        else:
            n_ok += 1
    print("  audit/<registered files>: %d files listed in the registered MANIFEST, %d match their registered SHA-256"
          % (len(reg), n_ok))
    reg3 = read_registered(root)
    for path in NEW_FILES:
        p = os.path.join(root, path)
        got = sha256_file(p) if os.path.exists(p) else "MISSING"
        st = ("registered OK" if reg3.get(path) == got else
              "NOT IN the registered MANIFEST" if path not in reg3 else "CHANGED vs registered")
        bad += 0 if st.endswith("OK") else 1
        print("  audit/%-48s %s  %s" % (path, got, st))
    print("== data/ ==")
    w = a.weights
    if w and os.path.exists(w):
        got = sha256_file(w)
        st = "OK" if got == WEIGHT_SHA256 else "WRONG HASH"
        bad += 0 if st == "OK" else 1
        print("  nvidia/%s  %s  %s (NVIDIA Open Model License: private bucket only)" % (WEIGHT_NAME, got, st))
    else:
        print("  nvidia/%s  MISSING locally (%s)" % (WEIGHT_NAME, w)); bad += 1
    for src, dst in DATA_FILES + OPTIONAL_DATA:
        p = os.path.join(root, src)
        if not os.path.exists(p):
            opt = (src, dst) in OPTIONAL_DATA
            print("  %-48s %s" % (dst, "not present (optional)" if opt
                                  else "MISSING")); bad += 0 if opt else 1
            continue
        got = sha256_file(p)
        r = reg.get(src) or NEW_DATA_SHA256.get(src)
        r3 = read_registered(root).get(src)
        st = ("registered OK" if reg.get(src) == got else "registered OK" if (r3 == got and r == got)
              else "NOT REGISTERED" if r is None else "CHANGED vs registered")
        bad += 0 if st.endswith("OK") else 1
        print("  %-48s %s  %s" % (dst, got, st))
    print("== wheels/ ==  pip download of gcp_kit/jobs/requirements_p6.txt (Python %s, manylinux x86_64) + "
          "SHA256SUMS + PYVERSION" % a.pyver)
    print("== jobs/<JOB>/job.sh ==  copies of gcp_kit/jobs/<kind>/job.sh")
    print("RESULT: %s" % ("OK" if bad == 0 else "%d PROBLEM(S)" % bad))
    return 0 if bad == 0 else 1


# ------------------------------------------------------------------------------------------------ nvidia
def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def cmd_nvidia(a):
    out = os.path.abspath(a.out)
    repo = os.path.join(out, "Ising-Decoding")
    if os.path.exists(repo):
        print("destination exists: %s" % repo); return 2
    tree_raw = http_get("https://api.github.com/repos/%s/git/trees/%s?recursive=1" % (REPO, COMMIT))
    tree = json.loads(tree_raw)
    if tree.get("truncated"):
        print("tree listing truncated: refuse"); return 3
    blobs = [e for e in tree["tree"] if e["type"] == "blob"]
    links = [e["path"] for e in tree["tree"] if e.get("mode") == "120000"]
    os.makedirs(repo)
    with open(os.path.join(out, "tree_%s.json" % COMMIT[:8]), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(tree, sort_keys=True, separators=(",", ":")))   # canonical: the code-package hash is stable
    bad = []
    for e in blobs:
        rel = safe_rel(e["path"])
        if e.get("mode") == "120000":
            continue
        data = http_get("https://raw.githubusercontent.com/%s/%s/%s" % (REPO, COMMIT, rel))
        if blob_sha1(data) != e["sha"]:
            bad.append(rel); continue
        dst = os.path.join(repo, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        if e.get("mode") == "100755":
            os.chmod(dst, 0o755)
    rec = {"commit": COMMIT, "files": len(blobs), "symlinks_skipped": links, "blob_sha1_mismatch": bad,
           "license": "Apache-2.0 (LICENSE file of the repository, included)"}
    with open(os.path.join(out, "NVIDIA_VERIFY.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: (v if k != "symlinks_skipped" else len(v)) for k, v in rec.items()}))
    return 0 if not bad else 3


# ------------------------------------------------------------------------------------------------ ours
def cmd_ours(a):
    root = os.path.abspath(a.root)
    dst = os.path.join(os.path.abspath(a.out), "audit")
    reg = read_manifests(root)
    staged, bad = [], []
    for path, sha in sorted(reg.items()):
        src = os.path.join(root, path)
        if sha == "CONFLICT" or not os.path.exists(src) or sha256_file(src) != sha:
            bad.append(path); continue
        d = os.path.join(dst, *safe_rel(path).split("/"))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(src, d)
        staged.append({"path": path, "sha256": sha, "status": "registered"})
    reg3 = read_registered(root)
    for path in NEW_FILES:
        src = os.path.join(root, path)
        if not os.path.exists(src) or reg3.get(path) != sha256_file(src):
            bad.append(path); continue                      # must match the registered MANIFEST
        d = os.path.join(dst, *path.split("/"))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(src, d)
        if path.endswith(".sh"):
            os.chmod(d, 0o755)
        staged.append({"path": path, "sha256": sha256_file(src), "status": "registered, study file"})
    with open(os.path.join(dst, "STAGED_FILES.json"), "w", encoding="utf-8") as f:
        json.dump({"staged": staged, "problems": bad}, f, indent=1)
    print("staged %d files (%d registered, %d new); problems: %s" % (
        len(staged), sum(s["status"] == "registered" for s in staged),
        sum(s["status"] != "registered" for s in staged), bad))
    return 0 if not bad else 3


# ------------------------------------------------------------------------------------------------ data
def cmd_data(a):
    root = os.path.abspath(a.root)
    out = os.path.abspath(a.out)
    reg = read_manifests(root)
    lines, bad = [], []
    if sha256_file(a.weights) != WEIGHT_SHA256:
        print("released weights: wrong SHA-256"); return 3
    os.makedirs(os.path.join(out, "nvidia"), exist_ok=True)
    shutil.copyfile(a.weights, os.path.join(out, "nvidia", WEIGHT_NAME))
    lines.append("%s  nvidia/%s" % (WEIGHT_SHA256, WEIGHT_NAME))
    for src, dst in DATA_FILES + OPTIONAL_DATA:
        p = os.path.join(root, src)
        if not os.path.exists(p):
            if (src, dst) not in OPTIONAL_DATA:
                bad.append(src)
            continue
        got = sha256_file(p)
        if (reg.get(src) or NEW_DATA_SHA256.get(src)) not in (None, got):
            bad.append(src); continue
        d = os.path.join(out, *dst.split("/"))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(p, d)
        lines.append("%s  %s" % (got, dst))
    with open(os.path.join(out, "DATA_MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("data: %d files; problems: %s" % (len(lines), bad))
    return 0 if not bad else 3


# ------------------------------------------------------------------------------------------------ tar
def cmd_tar(a):
    src = os.path.abspath(a.src)
    files = []
    for dp, dns, fns in os.walk(src):
        dns[:] = sorted(d for d in dns if d != "__pycache__")
        for fn in sorted(fns):
            if fn.endswith(".pyc") or fn == "STAGE_MANIFEST.sha256":
                continue
            files.append(os.path.relpath(os.path.join(dp, fn), src).replace(os.sep, "/"))
    files.sort()
    man = "".join("%s  %s\n" % (sha256_file(os.path.join(src, f)), f) for f in files)
    with open(os.path.join(src, "STAGE_MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        f.write(man)
    files.append("STAGE_MANIFEST.sha256")
    with open(a.out, "wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:  # no name, no time
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
                for rel in sorted(files):
                    p = os.path.join(src, rel)
                    ti = tarfile.TarInfo(rel)
                    ti.size = os.path.getsize(p)
                    ti.mtime = 0
                    ti.uid = ti.gid = 0
                    ti.uname = ti.gname = ""
                    ti.mode = 0o755 if rel.endswith(".sh") else 0o644
                    with open(p, "rb") as f:
                        tf.addfile(ti, f)
    print(json.dumps({"tarball": a.out, "files": len(files), "sha256": sha256_file(a.out),
                      "manifest_sha256": hashlib.sha256(man.encode()).hexdigest()}))
    return 0


# ------------------------------------------------------------------------------------------------ wheels
def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def cmd_wheels(a):
    d = os.path.abspath(a.dir)
    whl = sorted(f for f in os.listdir(d) if f.endswith(".whl"))
    have = {_norm(f.split("-")[0]): f for f in whl}
    missing = []
    with open(a.req, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            name = re.split(r"[=<>!~;\[ ]", line, 1)[0]
            if _norm(name) not in have:
                missing.append(name)
    shutil.copyfile(a.req, os.path.join(d, "requirements_p6.txt"))
    with open(os.path.join(d, "PYVERSION"), "w", encoding="utf-8", newline="\n") as f:
        f.write(a.pyver + "\n")
    lines = ["%s  %s" % (sha256_file(os.path.join(d, f)), f) for f in whl + ["requirements_p6.txt", "PYVERSION"]]
    with open(os.path.join(d, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    total = sum(os.path.getsize(os.path.join(d, f)) for f in whl)
    print(json.dumps({"wheels": len(whl), "bytes": total, "pinned_without_wheel": missing}))
    return 0 if not missing else 3


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--root", required=True); p.add_argument("--weights", default="")
    p.add_argument("--pyver", default="3.12")
    p = sub.add_parser("nvidia"); p.add_argument("--out", required=True)
    p = sub.add_parser("ours"); p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("data"); p.add_argument("--root", required=True); p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("tar"); p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("wheels"); p.add_argument("--dir", required=True); p.add_argument("--req", required=True)
    p.add_argument("--pyver", required=True)
    a = ap.parse_args()
    return {"list": cmd_list, "nvidia": cmd_nvidia, "ours": cmd_ours, "data": cmd_data, "tar": cmd_tar,
            "wheels": cmd_wheels}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
