#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
account2.py -- the Kaggle steps of an A0 session of E2 that runs under the SECOND Kaggle account
(osf_registration/DEVIATIONS_LOG.md, entry of 2026-12-12): what auto_dispatch.py does for the first account, done by
hand, one command at a time.  Standard library only.

    python -B orchestrator/tools/account2.py check          # the account answers, its GPU quota, and the state of
                                                            # its private copies of the inputs
    python -B orchestrator/tools/account2.py data-stage     # build the two folders of the private copies from the
                                                            # local originals (nothing is sent)
    python -B orchestrator/tools/account2.py data-create    # create them as PRIVATE datasets of the second account
                                                            # (only those that do not exist yet)
    python -B orchestrator/tools/account2.py data-verify    # download them, compare every file by SHA-256 with the
                                                            # staged originals, record the result
    python -B orchestrator/tools/account2.py a0-push K      # push the session built by
                                                            #   push_e2_a0.py K --account2-token-file FILE
                                                            # and record it (event e2_a0_push_account2)
    python -B orchestrator/tools/account2.py a0-status K    # one word
    python -B orchestrator/tools/account2.py a0-collect K   # download, check, rename to attempt1
    python -B orchestrator/tools/account2.py a0-wait K      # quiet: ends when the session has ended

and of a T4 evaluation session of fine-tuned models (whole E2 lists; kaggle_eval.py builds, records and collects it):

    python -B orchestrator/tools/account2.py models-stage   # folder of the private copy of the latest recorded
                                                            # version of the models dataset (nothing is sent)
    python -B orchestrator/tools/account2.py models-create  # send it: a new PRIVATE dataset, or its next version
    python -B orchestrator/tools/account2.py models-verify  # download it, compare every file by SHA-256, record
    python -B orchestrator/tools/account2.py eval-build --tasks e2:A2_1104:s1104_d9_p0.001,...
                                                            # (also e3a:LABEL of a fine-tuned model, 2026-12-13)
                                                            # kaggle_eval.py t4 --account2 with the quota read here
    python -B orchestrator/tools/account2.py eval-push    --eval-session S    # push it, record it
    python -B orchestrator/tools/account2.py eval-status  --eval-session S    # one word
    python -B orchestrator/tools/account2.py eval-wait    --eval-session S    # quiet: ends when the session has ended
    python -B orchestrator/tools/account2.py eval-collect --eval-session S    # download, then kaggle_eval.py collect
    python -B orchestrator/tools/account2.py eval-pull    --eval-session S    # the kernel source, when collect asks

    --token-file FILE   the second account's access token; default <home>/.kaggle_cuenta2/access_token (or .txt)

Rules of this program
  * The token file is never opened: its PATH is handed to the Kaggle CLI in KAGGLE_API_TOKEN.
  * The account's name is asked from the CLI and lives in memory only.  Every line printed or logged has ACCOUNT2 in
    its place; nothing this program writes to a ledger holds it.  The only files that hold it are the Kaggle
    metadata files of the private working folders (kernel-metadata.json of a built session, dataset-metadata.json
    of a staged copy), which Kaggle needs and which are in no deposit.
  * The inputs of a session under the second account are that account's OWN private datasets
    (push_e2_a0.ACCOUNT2_DATASET_SLUGS):
      - a copy, file for file, of the first account's inputs dataset (code tarball and converted case data; no
        NVIDIA weights);
      - the one released weight file that role a0 loads, unmodified, with a copy of the NVIDIA Open Model License
        Agreement and the "Notice" text file that Section 3 of the Agreement asks for when a copy of the Model is
        given to another recipient.
    They are created private (this program has no option that makes anything public), and no session is pushed
    before data-verify has downloaded them, found every file equal to the staged original by SHA-256, read from
    Kaggle that they are private, and recorded it (event account2_datasets_verified).
  * A download is accepted through the checks of auto_dispatch.step_a0, by that program's own functions: exactly one
    SESSION_MANIFEST.json and one FILES.sha256, every listed file with its SHA-256, the manifest of the session
    asked for, status DONE and no list marked not ok.  SEALED_DO_NOT_OPEN is not opened.
  * A session is pushed once: a kernel that already exists, or whose status cannot be read, is not pushed.
  * The unattended loop of the first account does not see these sessions (their rows have another event name).
  * An evaluation session reads the account's own private copy of the models dataset (the fine-tuned models, derived
    from NVIDIA's released model, with LICENSE_NOTE.txt and a copy of the Agreement, and the lists file of the
    released model).  It is pushed only if that copy was downloaded and found equal, file by file, to its staged
    folder, and holds every file the session reads with the SHA-256 of the session's own tables.  The pairs it takes
    are claimed in the common rows, so Google Cloud and the first account never run them; one GPU session at a time
    under this account (A0 sessions included).  Sizes of files are never printed (the lists file is sealed content).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(TOOLS))
sys.path.insert(0, TOOLS)
import auto_dispatch as AD      # noqa: E402  (files_ok, manifest: the checks of a download)
import push_e2_a0 as P          # noqa: E402  (account2_env, account2_name, read_quota, ACCOUNT2_EVENT, ACCOUNT2_LABEL)
import eval_queue as Q          # noqa: E402  (Ctx: the folders of the evaluation tools)
import kaggle_eval as K         # noqa: E402  (builds, records and collects an evaluation session; --account2)

PY = sys.executable
LOG = os.path.join(ROOT, "orchestrator", "logs", "account2.log")
ENDED = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED")
WAIT_EVERY_S = 600
VERIFIED_EVENT = "account2_datasets_verified"
THIRD = P.ACCOUNT2_LABEL == "ACCOUNT3"        # P6_EXTRA_ACCOUNT=3: the same program for the third account (2026-12-14)
WORK = os.path.join(ROOT, "orchestrator", "work",                           # private working folder, in no deposit
                    "account3_datasets" if THIRD else "account2_datasets")
INPUTS_SRC = os.path.join(ROOT, "orchestrator", "work", "inputs_20261205_102850", "dataset")   # ledger: inputs_ready
WEIGHTS_SRC = os.path.join(ROOT, "downloads", "nvidia_weights", "fast")
LICENSE_SRC = os.path.join(ROOT, "downloads", "nvidia_weights", "license",
                           "nvidia-open-model-license-agreements-24-10-2025.pdf")
LICENSE_SHA256 = "4d2fb590aa9b30c47f2058bff17291df7fa2aa0c1bd775a20703da9bb267cfab"   # nvidia.com, 2026-12-12
NOTICE_NAME = "Notice.txt"
NOTICE_TEXT = "Licensed by NVIDIA Corporation under the NVIDIA Open Model License\n"   # Agreement, Section 3
META = "dataset-metadata.json"
MODELS_SLUG = K.DATASET.split("/", 1)[1]          # the models dataset: same name under the second account
MODELS_SENT_EVENT = "account2_models_sent"
MODELS_EVENT = "account2_models_verified"


def utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Account(object):
    def __init__(self, token_file):
        self.env = P.account2_env(token_file)
        self.name = P.account2_name(self.env)
        if THIRD:                                 # never the second account's token under the third account's label
            t2 = os.path.join(os.path.expanduser("~"), ".kaggle_cuenta2", "access_token")
            if os.path.isfile(t2) and P.account2_name(P.account2_env(t2)).lower() == self.name.lower():
                P.refuse("P6_EXTRA_ACCOUNT=3 but the token file is the second account's")

    def mask(self, text):
        return re.sub(re.escape(self.name), P.ACCOUNT2_LABEL, text or "", flags=re.I)

    def kaggle(self, *args, cwd=None, timeout=1800):
        """(rc, text with the account's name masked); rc None = timed out."""
        try:
            p = subprocess.run([PY, "-m", "kaggle"] + list(args), cwd=cwd or ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout, env=self.env)
        except subprocess.TimeoutExpired:
            return None, "TIMEOUT after %d s" % timeout
        out = "\n".join(l for l in ((p.stdout or "") + (p.stderr or "")).splitlines() if "outdated" not in l)
        return p.returncode, self.mask(out)

    def kernel(self, k):
        return "%s/ideaa-e2-a0-s%d" % (self.name, k)

    def eval_kernel(self, s):
        return "%s/ideaa-evalm-%s" % (self.name, s)

    def status(self, k):
        return self.kernel_status(self.kernel(k))

    def eval_status(self, s):
        return self.kernel_status(self.eval_kernel(s))

    def kernel_status(self, ref):
        """'COMPLETE', 'RUNNING', ...; 'NOT_FOUND' when Kaggle says there is no such kernel; None if unreadable."""
        rc, out = self.kaggle("kernels", "status", ref, timeout=300)
        m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out or "")
        if m:
            return m.group(1), out
        if rc is not None and (re.search(r"\b404\b|not found", out or "", re.I)
                               or ("Cannot access kernel" in (out or "") and "kernels.get' was denied" in (out or ""))):
            return "NOT_FOUND", out                    # CLI 2.2.4 answers a private kernel that does not exist so
        return None, out


def say(acc, text):
    if THIRD:
        text = text.replace("second account", "third account")
    line = "[%s] %s" % (utc(), acc.mask(text) if acc else text)
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def last_line(out):
    ls = [l for l in (out or "").splitlines() if l.strip()]
    return ls[-1][:240] if ls else ""


def default_token_file():
    base = os.path.join(os.path.expanduser("~"), ".kaggle_cuenta3" if THIRD else ".kaggle_cuenta2")
    for n in ("access_token", "access_token.txt"):
        if os.path.isfile(os.path.join(base, n)):
            return os.path.join(base, n)
    return os.path.join(base, "access_token")


def ledger_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------------------------- the private copies of inputs
def notebook_values():
    """What the notebook of role a0 looks for in its inputs (read from its literals, never written)."""
    return P.literals(P.NB, ("REGISTERED", "WEIGHTS_NAME", "KNOWN_TARBALL_SHA256"))


def staged(work):
    """{dataset slug: {file name: SHA-256}} of the staged folders, without the metadata file; None if not staged."""
    out = {}
    for slug in P.ACCOUNT2_DATASET_SLUGS:
        d = os.path.join(work, slug)
        if not os.path.isfile(os.path.join(d, META)):
            return None
        out[slug] = {n: sha256(os.path.join(d, n)) for n in sorted(os.listdir(d)) if n != META}
    return out


def unpacked(folder, files):
    """A staged folder as Kaggle keeps it when it unpacks a .tar.gz archive on arrival (it does so with the code
    package): ({name: SHA-256} with every archive replaced by its files under <archive name without .tar.gz>/,
    {archive: number of files}).  (None, None) when an archive cannot be read or holds anything but folders and regular
    files with plain relative names."""
    out, packs = {}, {}
    for n, h in files.items():
        if not n.endswith(".tar.gz"):
            out[n] = h
            continue
        try:
            with tarfile.open(os.path.join(folder, n), "r:gz") as tf:
                count = 0
                for m in tf.getmembers():
                    parts = m.name.split("/")
                    if m.isdir():
                        continue
                    key = n[:-len(".tar.gz")] + "/" + m.name
                    if not m.isfile() or m.name.startswith("/") or ".." in parts or "" in parts or key in out:
                        return None, None
                    out[key] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                    count += 1
                packs[n] = count
        except (tarfile.TarError, OSError, EOFError):
            return None, None
    return out, packs


def brief(names):
    """A list of names for a message: how many, and the first five."""
    names = sorted(names)
    return "%d %s%s" % (len(names), names[:5], " ..." if len(names) > 5 else "")


def datasets_verified(ledger, work):
    """True when the ledger has a verification row whose file hashes are those of the folders staged now."""
    now = staged(work)
    want = {P.ACCOUNT2_LABEL + "/" + s: now[s] for s in now} if now else None
    return bool(want) and any(r.get("event") == VERIFIED_EVENT and r.get("private") is True
                              and r.get("datasets") == want for r in ledger_rows(ledger))


def dataset_state(acc, slug):
    """'ready', 'exists' (not ready yet), 'missing', or None when Kaggle's answer cannot be read."""
    rc, out = acc.kaggle("datasets", "status", "%s/%s" % (acc.name, slug), timeout=300)
    if rc == 0:
        return ("ready" if "ready" in (out or "").lower() else "exists"), out
    if rc is not None and re.search(r"\b40[34]\b|not found|denied", out or "", re.I):
        return "missing", out
    return None, out


def write_meta(folder, acc, slug, title, subtitle, description):
    with open(os.path.join(folder, META), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"title": title, "id": "%s/%s" % (acc.name, slug), "subtitle": subtitle,
                            "description": description, "licenses": [{"name": "other"}], "keywords": []}))


def cmd_data_stage(acc, a):
    nb = notebook_values()
    wname = nb["WEIGHTS_NAME"]
    tarball = os.path.join(a.inputs_src, "p6_code.tar.gz")
    weights = os.path.join(a.weights_src, wname)
    if not os.path.isfile(tarball) or sha256(tarball) != nb["KNOWN_TARBALL_SHA256"]:
        print("REFUSED: p6_code.tar.gz of the inputs folder is not the tarball of the first account's dataset")
        return 2
    listed = {}
    man = os.path.join(a.inputs_src, "DATA_MANIFEST.sha256")
    for line in (open(man, encoding="utf-8").read().splitlines() if os.path.isfile(man) else []):
        if line.strip():
            listed[line.split()[1].split("/")[-1]] = line.split()[0]
    names = [n for n in sorted(os.listdir(a.inputs_src)) if n != META]
    wrong = [n for n in names if n in listed and sha256(os.path.join(a.inputs_src, n)) != listed[n]]
    unlisted = [n for n in names if n not in listed and n not in ("p6_code.tar.gz", "DATA_MANIFEST.sha256")]
    if not listed or wrong or unlisted or wname in names:
        print("REFUSED: the inputs folder does not agree with its DATA_MANIFEST.sha256 (wrong %s, unlisted %s) or "
              "holds a weight file" % (wrong, unlisted))
        return 2
    if not os.path.isfile(weights) or sha256(weights) != nb["REGISTERED"]["weights_sha256"]:
        print("REFUSED: the local released weight file is missing or has not the registered SHA-256")
        return 2
    if not os.path.isfile(a.license_src) or sha256(a.license_src) != LICENSE_SHA256:
        print("REFUSED: the copy of the NVIDIA Open Model License Agreement is missing or is not the file read on "
              "2026-12-12")
        return 2
    if os.path.exists(a.work):
        print("REFUSED: %s exists already (remove it by hand to stage again)" % os.path.relpath(a.work, ROOT))
        return 2
    s_in, s_w = P.ACCOUNT2_DATASET_SLUGS
    d = os.path.join(a.work, s_in)
    os.makedirs(d)
    for n in names:
        shutil.copyfile(os.path.join(a.inputs_src, n), os.path.join(d, n))
    write_meta(d, acc, s_in, "IdeaA p6 study inputs", "Private inputs of the study's training runs",
               "PRIVATE copy, file for file, of the study's inputs dataset. Code tarball (NVIDIA Ising-Decoding at "
               "2747f529, Apache-2.0, and our files) and converted case data. No NVIDIA weights.")
    d = os.path.join(a.work, s_w)
    os.makedirs(d)
    shutil.copyfile(weights, os.path.join(d, wname))
    shutil.copyfile(a.license_src, os.path.join(d, os.path.basename(a.license_src)))
    with open(os.path.join(d, NOTICE_NAME), "w", encoding="utf-8", newline="\n") as f:
        f.write(NOTICE_TEXT)
    write_meta(d, acc, s_w, "IdeaA a0 released weights", "Private copy of one released NVIDIA model file",
               "PRIVATE. Do not make public. One model file of nvidia/Ising-Decoder-SurfaceCode-1-Fast, unmodified, "
               "with a copy of the NVIDIA Open Model License Agreement and the Notice file that the Agreement asks "
               "for. Used only to run the study's sessions; removed when the study ends.")
    for slug, files in staged(a.work).items():
        for n, h in files.items():
            print("staged %-26s %s  %s" % (slug, h, n))
    say(acc, "the two private copies are staged in %s (nothing sent)" % os.path.relpath(a.work, ROOT))
    return 0


def cmd_data_create(acc, a):
    if staged(a.work) is None:
        print("REFUSED: nothing staged (data-stage)")
        return 2
    for slug in P.ACCOUNT2_DATASET_SLUGS:
        folder = os.path.join(a.work, slug)
        md = json.load(open(os.path.join(folder, META), encoding="utf-8"))
        if md.get("id") != "%s/%s" % (acc.name, slug):
            print("REFUSED: %s is staged for another account" % slug)
            return 2
    for slug in P.ACCOUNT2_DATASET_SLUGS:
        st, out = dataset_state(acc, slug)
        if st in ("ready", "exists"):
            print("private copy %s exists already (%s): not created again" % (slug, st))
            continue
        if st is None:
            say(acc, "private copy %s: Kaggle's answer could not be read (%s); nothing created" % (slug, last_line(out)))
            return 3
        rc, out = acc.kaggle("datasets", "create", "-p", os.path.join(a.work, slug), timeout=1800)
        if rc != 0 or "your private dataset is being created" not in (out or "").lower():
            say(acc, "private copy %s NOT created: %s" % (slug, last_line(out)))
            return 3
        say(acc, "private copy %s created under the second account" % slug)
    return 0


def cmd_data_verify(acc, a):
    st = staged(a.work)
    if st is None:
        print("REFUSED: nothing staged (data-stage)")
        return 2
    scratch = os.path.join(a.work, "_verify")
    kept_unpacked = {}
    for slug in P.ACCOUNT2_DATASET_SLUGS:
        ref = "%s/%s" % (acc.name, slug)
        state, out = dataset_state(acc, slug)
        if state != "ready":
            print("private copy %s is not ready (%s): try again later" % (slug, state or last_line(out)))
            return 1
        tmp = os.path.join(scratch, slug)
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        try:
            rc, out = acc.kaggle("datasets", "download", ref, "-p", tmp, "--unzip", "--force", timeout=1800)
            got = {os.path.relpath(os.path.join(r, n), tmp).replace(os.sep, "/"): sha256(os.path.join(r, n))
                   for r, _d, fs in os.walk(tmp) for n in fs}
            want, packs = st[slug], {}
            alt, alt_packs = unpacked(os.path.join(a.work, slug), st[slug])
            if alt is not None and alt_packs and not any(n in got for n in alt_packs):
                want, packs = alt, alt_packs             # Kaggle keeps the archive unpacked: compare its files
            if rc != 0 or got != want:
                say(acc, "private copy %s DIFFERS from the staged originals (rc=%s): missing %s, extra %s, changed %s"
                    % (slug, rc, brief(set(want) - set(got)), brief(set(got) - set(want)),
                       brief(n for n in got if n in want and got[n] != want[n])))
                return 3
            if packs:
                kept_unpacked[P.ACCOUNT2_LABEL + "/" + slug] = packs
            rc, out = acc.kaggle("datasets", "metadata", ref, "-p", tmp, timeout=300)
            mf = os.path.join(tmp, META)
            text = open(mf, encoding="utf-8", errors="replace").read() if os.path.isfile(mf) else ""
            m = re.search(r'"is_?private"\s*:\s*(true|false)', text, re.I)
            if rc != 0 or not m or m.group(1).lower() != "true":
                say(acc, "private copy %s: Kaggle does not report it as private (%s)"
                    % (slug, m.group(1) if m else "no answer: " + last_line(out)))
                return 3
        finally:
            shutil.rmtree(tmp, ignore_errors=True)       # the downloaded copy and Kaggle's metadata file
    row = {"event": VERIFIED_EVENT, "account": "second", "private": True,
           "datasets": {P.ACCOUNT2_LABEL + "/" + s: st[s] for s in P.ACCOUNT2_DATASET_SLUGS},
           "compared_with": "the staged local originals, file by file, SHA-256" + (
               "; an archive that Kaggle keeps unpacked: every file of the copy against the file of the same name in "
               "the staged archive, same set of files" if kept_unpacked else ""),
           "unpacked_by_kaggle": kept_unpacked,          # {dataset: {archive: number of files compared}}
           "recorded_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(a.ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    say(acc, "the two private copies equal the staged originals, file by file, and are private (recorded)%s"
        % "".join("; Kaggle keeps %s unpacked: its %d files equal those of the staged archive" % (n, c)
                  for packs in kept_unpacked.values() for n, c in sorted(packs.items())))
    return 0


# ------------------------------------------------------------------------------------------------------ commands
def cmd_check(acc, a):
    print("second account: the Kaggle CLI answers under it (name not shown)")
    q = P.read_quota(acc.env)
    print("GPU quota remaining: %s" % ("%.2f h" % q if q is not None else "could not be read"))
    bad = 0
    for slug in P.ACCOUNT2_DATASET_SLUGS:
        st, out = dataset_state(acc, slug)
        bad += 0 if st == "ready" else 1
        print("private copy %-28s %s" % (slug, st or "unreadable (%s)" % last_line(out)[:120]))
    ver = datasets_verified(a.ledger, a.work)
    print("copies compared with the staged originals and recorded: %s" % ("yes" if ver else "NO"))
    return 1 if (bad or q is None or not ver) else 0


def cmd_a0_push(acc, a):
    k = a.session
    folder = os.path.join(a.build_root, "session%d" % k)
    row_file = os.path.join(a.build_root, "session%d.push_row.json" % k)
    meta = os.path.join(folder, "kernel-metadata.json")
    if not (os.path.isfile(row_file) and os.path.isfile(meta)):
        print("REFUSED: session %d is not built (push_e2_a0.py %d --account2-token-file FILE)" % (k, k))
        return 2
    row = json.load(open(row_file, encoding="utf-8"))
    md = json.load(open(meta, encoding="utf-8"))
    if row.get("event") != P.ACCOUNT2_EVENT or row.get("account") != "second":
        print("REFUSED: the built session %d is of the first account" % k)
        return 2
    if md.get("is_private") is not True or md.get("id") != acc.kernel(k):
        print("REFUSED: kernel-metadata.json is not private or names another kernel than %s/ideaa-e2-a0-s%d"
              % (P.ACCOUNT2_LABEL, k))
        return 2
    if md.get("dataset_sources") != P.datasets_of(acc.name, True):
        print("REFUSED: the built session %d does not read the second account's own private copies; rebuild" % k)
        return 2
    if not datasets_verified(a.ledger, a.work):
        print("REFUSED: the second account's private copies are not verified against the staged originals "
              "(data-stage, data-create, data-verify)")
        return 2
    if any(r.get("event") in ("e2_a0_push", P.ACCOUNT2_EVENT) and int(r.get("session", -1)) == k
           for r in ledger_rows(a.ledger)):
        print("REFUSED: session %d already has a push row" % k)
        return 2
    built, _pushed, closed = eval_sessions(a.ledger)
    if any(s not in closed for s in built):
        print("REFUSED: an evaluation session of the second account is open (%s): one GPU session at a time"
              % sorted(s for s in built if s not in closed))
        return 2
    st, out = acc.status(k)
    if st != "NOT_FOUND":
        print("REFUSED: the kernel of session %d already exists (%s) or its status is unreadable (%s): not pushed"
              % (k, st, last_line(out)))
        return 2
    rc, out = acc.kaggle("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", "--timeout",
                         str(P.PUSH_TIMEOUT_S), cwd=folder, timeout=1800)
    if rc is None:
        say(acc, "A0 session %d (second account): the push timed out, state unknown; NOT recorded" % k)
        return 3
    if "successfully pushed" not in (out or "").lower():
        say(acc, "A0 session %d (second account): push not accepted: %s" % (k, last_line(out)))
        return 3
    p = subprocess.run([PY, "-B", os.path.join(TOOLS, "push_e2_a0.py"), str(k), "--account2-token-file",
                        a.token_file, "--record-push", "--build-root", a.build_root, "--runs-root", a.runs_root,
                        "--ledger", a.ledger], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=600)
    if p.returncode != 0:
        say(acc, "A0 session %d (second account) PUSHED but recording failed: %s" % (k, last_line(p.stdout)))
        return 3
    if "not valid dataset sources" in out.lower():
        say(acc, "A0 session %d (second account) pushed and recorded, but Kaggle reported dataset sources not "
                 "valid: it does not find the second account's private copies" % k)
        return 3
    say(acc, "A0 session %d pushed and recorded (second account)" % k)
    return 0


def cmd_a0_status(acc, a):
    st, out = acc.status(a.session)
    print("A0 session %d (second account): %s" % (a.session, st or "unreadable (%s)" % last_line(out)))
    return 0 if st else 1


def cmd_a0_collect(acc, a):
    k = a.session
    if not any(r.get("event") == P.ACCOUNT2_EVENT and int(r.get("session", -1)) == k for r in ledger_rows(a.ledger)):
        print("REFUSED: session %d has no push row of the second account" % k)
        return 2
    base = os.path.join(a.runs_root, "session%d" % k)
    final = os.path.join(base, "attempt1")
    if os.path.exists(final):
        print("REFUSED: %s exists already" % os.path.relpath(final, ROOT))
        return 2
    st, out = acc.status(k)
    if st != "COMPLETE":
        print("A0 session %d (second account) is %s: nothing downloaded" % (k, st or "unreadable"))
        return 1
    part = os.path.join(base, "attempt1.partial")
    if os.path.exists(part):
        shutil.rmtree(part)
    os.makedirs(part)
    rc, out = acc.kaggle("kernels", "output", acc.kernel(k), "-p", part, timeout=3600)
    M = AD.manifest(part)
    if rc != 0 or M is None or not AD.files_ok(part):
        say(acc, "A0 session %d (second account): download incomplete or FILES.sha256 mismatch (rc=%s); "
                 "run a0-collect again" % (k, rc))
        return 1
    if int(M.get("session", -1)) != k:
        say(acc, "A0 session %d (second account): the download holds the manifest of session %r; left in "
                 "attempt1.partial" % (k, M.get("session")))
        return 3
    if M.get("status") != "DONE" or M.get("lists_not_ok"):
        say(acc, "A0 session %d (second account): status %r, lists not ok %r; left in attempt1.partial "
                 "(re-schedule by hand)" % (k, M.get("status"), M.get("lists_not_ok")))
        return 3
    os.rename(part, final)
    say(acc, "A0 session %d downloaded and checked (second account)" % k)
    return 0


def cmd_a0_wait(acc, a):
    unread = 0
    while True:
        st, out = acc.status(a.session)
        if st in ENDED:
            print("AVISO: A0 session %d (second account) ended: %s" % (a.session, st), flush=True)
            return 0 if st == "COMPLETE" else 3
        unread = unread + 1 if st is None else 0
        if unread >= 12:                               # two hours without a readable status
            print("ALARMA: A0 session %d (second account): status unreadable for two hours (%s)"
                  % (a.session, last_line(out)), flush=True)
            return 3
        time.sleep(WAIT_EVERY_S)


# ------------------------------------------------------- evaluation sessions (whole E2 lists of fine-tuned models)
def ctx_of(a):
    """The project folder the evaluation tools work in; None when --ledger is not its evaluation ledger."""
    ctx = Q.Ctx(a.root)
    same = os.path.normcase(os.path.abspath(ctx.eval_ledger)) == os.path.normcase(os.path.abspath(a.ledger))
    return ctx if same else None


def append_row(ledger, row):
    row = dict(row, recorded_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    with open(ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def eval_sessions(ledger):
    """The evaluation sessions of the second account: ({session: built row}, pushed names, closed names)."""
    built, pushed, closed = {}, set(), set()
    for r in ledger_rows(ledger):
        e = r.get("event")
        if e == "kaggle_eval_built" + K.SUFFIX2:
            built[r["session"]] = r
        elif e == "kaggle_eval_push" + K.SUFFIX2:
            pushed.add(r["session"])
        elif e in ("kaggle_eval_collected" + K.SUFFIX2, "kaggle_eval_abandoned" + K.SUFFIX2):
            closed.add(r["session"])
    return built, pushed, closed


def models_row(ledger):
    """The latest recorded version of the first account's models dataset (kaggle_eval.py dataset-recorded)."""
    rows = [r for r in ledger_rows(ledger) if r.get("event") == "kaggle_eval_dataset"]
    return rows[-1] if rows else None


def models_dir(work, version):
    return os.path.join(work, MODELS_SLUG, "v%d" % version)


def models_staged(work, version):
    """{file name: SHA-256} of the staged copy of that dataset version, without the metadata file; None if not staged."""
    d = models_dir(work, version)
    if not os.path.isfile(os.path.join(d, META)):
        return None
    return {n: sha256(os.path.join(d, n)) for n in sorted(os.listdir(d)) if n != META}


def own_models_row(r):
    """True for a row about the models copy of the account this program works for (ACCOUNT2, or ACCOUNT3 with
    P6_EXTRA_ACCOUNT=3): the rows of the two accounts share their event names and differ in the field `dataset`."""
    return r.get("dataset", "ACCOUNT2/" + MODELS_SLUG) == P.ACCOUNT2_LABEL + "/" + MODELS_SLUG


def models_copy(ledger, work):
    """What this account's private copy of the models dataset holds now: (dataset version, {file: SHA-256}) of
    the last copy that was downloaded and found equal to its staged folder; (None, None) when the last thing sent was
    not compared yet, or when the staged folder changed since."""
    cur = (None, None)
    for r in ledger_rows(ledger):
        if not own_models_row(r):
            continue
        if r.get("event") == MODELS_SENT_EVENT:
            cur = (None, None)
        elif r.get("event") == MODELS_EVENT and r.get("private") is True:
            cur = (int(r["dataset_version"]), r.get("files") or {})
    if cur[0] is not None and models_staged(work, cur[0]) != cur[1]:
        return None, None
    return cur


def copy_lacks(files, need):
    """The files of `need` ({name: SHA-256}) that the private copy does not hold with that SHA-256."""
    return sorted(n for n, h in need.items() if not h or (files or {}).get(n) != h)


def is_private(acc, ref, tmp):
    """True only when Kaggle's own metadata of the dataset says it is private."""
    rc, out = acc.kaggle("datasets", "metadata", ref, "-p", tmp, timeout=300)
    mf = os.path.join(tmp, META)
    text = open(mf, encoding="utf-8", errors="replace").read() if os.path.isfile(mf) else ""
    m = re.search(r'"is_?private"\s*:\s*(true|false)', text, re.I)
    return rc == 0 and bool(m) and m.group(1).lower() == "true"


def cmd_models_stage(acc, a):
    row = models_row(a.ledger)
    if not row:
        print("REFUSED: no recorded version of the models dataset (kaggle_eval.py dataset, dataset-recorded)")
        return 2
    ver = int(row["version"])
    src = a.models_src or os.path.join(a.root, *str(row.get("folder", "")).split("/"))
    sums = row.get("sha256sums") or {}
    names = sorted(n for n in os.listdir(src) if n != META) if os.path.isdir(src) else []
    listed = [n for n in names if n != "SHA256SUMS"]
    wrong = [n for n in listed if sha256(os.path.join(src, n)) != sums.get(n)]
    if not sums or wrong or sorted(listed) != sorted(sums) or "SHA256SUMS" not in names:
        print("REFUSED: the folder of dataset version %d does not hold exactly the files of its ledger row (changed or "
              "unlisted %s, missing %s)" % (ver, brief(wrong), brief(set(sums) - set(listed))))
        return 2
    if not os.path.isfile(a.license_src) or sha256(a.license_src) != LICENSE_SHA256:
        print("REFUSED: the copy of the NVIDIA Open Model License Agreement is missing or is not the file read on "
              "2026-12-12")
        return 2
    d = models_dir(a.work, ver)
    if os.path.exists(d):
        print("REFUSED: version %d is staged already (%s)" % (ver, os.path.relpath(d, a.work)))
        return 2
    os.makedirs(d)
    for n in names:
        shutil.copyfile(os.path.join(src, n), os.path.join(d, n))
    shutil.copyfile(a.license_src, os.path.join(d, os.path.basename(a.license_src)))
    write_meta(d, acc, MODELS_SLUG, "IdeaA p6 eval models", "Private copy of the study's fine-tuned models",
               "PRIVATE. Do not make public. Copy, file for file, of version %d of the study's models dataset: "
               "fine-tuned models derived from nvidia/Ising-Decoder-SurfaceCode-1-Fast (Licensed by NVIDIA Corporation "
               "under the NVIDIA Open Model License; LICENSE_NOTE.txt and a copy of the Agreement are inside) and the "
               "lists file of the released model. Used only to run the study's sessions; removed when the study ends."
               % ver)
    say(acc, "the private copy of the models dataset, version %d, is staged (%d files; nothing sent)"
        % (ver, len(names) + 1))
    return 0


def cmd_models_create(acc, a):
    row = models_row(a.ledger)
    ver = int(row["version"]) if row else None
    if ver is None or models_staged(a.work, ver) is None:
        print("REFUSED: the latest recorded version of the models dataset is not staged (models-stage)")
        return 2
    d = models_dir(a.work, ver)
    if json.load(open(os.path.join(d, META), encoding="utf-8")).get("id") != "%s/%s" % (acc.name, MODELS_SLUG):
        print("REFUSED: the copy is staged for another account")
        return 2
    if any(r.get("event") == MODELS_SENT_EVENT and own_models_row(r) and int(r.get("dataset_version", -1)) == ver
           for r in ledger_rows(a.ledger)):
        print("version %d was sent already: not sent again (models-verify)" % ver)
        return 0
    st, out = dataset_state(acc, MODELS_SLUG)
    if st is None:
        say(acc, "private copy of the models dataset: Kaggle's answer could not be read (%s); nothing sent"
            % last_line(out))
        return 3
    if st == "missing":
        how = "new private dataset"
        rc, out = acc.kaggle("datasets", "create", "-p", d, timeout=3600)
        ok = rc == 0 and "your private dataset is being created" in (out or "").lower()
    else:
        how = "next version"
        rc, out = acc.kaggle("datasets", "version", "-p", d, "-q", "-m", "v%d" % ver, timeout=3600)
        ok = rc == 0 and "dataset version is being created" in (out or "").lower()
    if not ok:
        say(acc, "private copy of the models dataset, version %d, NOT sent: %s" % (ver, last_line(out)))
        return 3
    append_row(a.ledger, {"event": MODELS_SENT_EVENT, "account": "second", "dataset_version": ver, "how": how,
                          "dataset": P.ACCOUNT2_LABEL + "/" + MODELS_SLUG})
    say(acc, "private copy of the models dataset, version %d, sent to %s (%s)" % (ver, P.ACCOUNT2_LABEL, how))
    return 0


def cmd_models_verify(acc, a):
    row = models_row(a.ledger)
    ver = int(row["version"]) if row else None
    want = models_staged(a.work, ver) if ver is not None else None
    if want is None or not any(r.get("event") == MODELS_SENT_EVENT and own_models_row(r)
                               and int(r.get("dataset_version", -1)) == ver for r in ledger_rows(a.ledger)):
        print("REFUSED: the latest recorded version of the models dataset is not staged and sent (models-stage, "
              "models-create)")
        return 2
    ref = "%s/%s" % (acc.name, MODELS_SLUG)
    state, out = dataset_state(acc, MODELS_SLUG)
    if state != "ready":
        print("the private copy of the models dataset is not ready (%s): try again later" % (state or last_line(out)))
        return 1
    tmp = os.path.join(a.work, "_verify", MODELS_SLUG)
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    try:
        rc, out = acc.kaggle("datasets", "download", ref, "-p", tmp, "--unzip", "--force", timeout=3600)
        got = {os.path.relpath(os.path.join(r, n), tmp).replace(os.sep, "/"): sha256(os.path.join(r, n))
               for r, _d, fs in os.walk(tmp) for n in fs}
        if rc != 0 or got != want:
            say(acc, "the private copy of the models dataset DIFFERS from the staged version %d (rc=%s): missing %s, "
                     "extra %s, changed %s (Kaggle may still serve the version before: try again later)"
                % (ver, rc, brief(set(want) - set(got)), brief(set(got) - set(want)),
                   brief(n for n in got if n in want and got[n] != want[n])))
            return 3
        if not is_private(acc, ref, tmp):
            say(acc, "the private copy of the models dataset: Kaggle does not report it as private")
            return 3
    finally:
        shutil.rmtree(tmp, ignore_errors=True)           # the downloaded copy and Kaggle's metadata file
    append_row(a.ledger, {"event": MODELS_EVENT, "account": "second", "private": True, "dataset_version": ver,
                          "dataset": P.ACCOUNT2_LABEL + "/" + MODELS_SLUG, "files": want,
                          "compared_with": "the staged local copy of that dataset version, file by file, SHA-256"})
    say(acc, "the private copy of the models dataset equals the staged version %d, file by file, and is private "
             "(recorded)" % ver)
    return 0


def cmd_eval_build(acc, a):
    ctx = ctx_of(a)
    if ctx is None or not a.tasks:
        print("REFUSED: give --tasks e2:LABEL:KEY,e3a:LABEL,... (and --ledger must be the evaluation ledger of --root)")
        return 2
    row = models_row(a.ledger) or {}
    ver, files = models_copy(a.ledger, a.work)
    labels = sorted({t.strip().split(":")[1] for t in a.tasks.split(",") if t.count(":") >= 1})   # e2:L:KEY, e3a:L
    need = {"%s__ema_fp16.safetensors" % lab: (row.get("models") or {}).get(lab) for lab in labels}
    lists = row.get("lists") or {}
    need[lists.get("file") or "the lists file"] = lists.get("sha256")
    lacks = copy_lacks(files, need) if ver is not None else ["no compared copy"]
    if not labels or lacks:
        print("REFUSED: the second account's private copy of the models dataset does not serve these tasks (%s): "
              "models-stage, models-create, models-verify" % brief(lacks))
        return 2
    if not datasets_verified(a.ledger, a.work):
        print("REFUSED: the second account's private copies of the inputs are not verified (data-verify)")
        return 2
    q = P.read_quota(acc.env)
    if q is None:
        print("REFUSED: the second account's GPU quota could not be read")
        return 2
    argv = ["t4", "--account2", "--tasks", a.tasks, "--quota-h", "%.2f" % q, "--dataset-ready", "--build",
            "--root", a.root]
    rc = K.main(argv + (["--session", a.eval_session] if a.eval_session else []))
    say(acc, "evaluation session for the second account: the build ended with rc=%s (quota read: %.2f h)" % (rc, q))
    return rc


def cmd_eval_push(acc, a):
    ctx, s = ctx_of(a), a.eval_session
    built, pushed, closed = eval_sessions(a.ledger)
    row = built.get(s)
    if ctx is None or not row or s in pushed or s in closed:
        print("REFUSED: %s is not a built, unpushed, open evaluation session of the second account" % s)
        return 2
    folder = os.path.join(ctx.root, *row["folder"].split("/"))
    script, meta = os.path.join(folder, "eval_models_kaggle.py"), os.path.join(folder, "kernel-metadata.json")
    if not os.path.isfile(script) or not os.path.isfile(meta) or sha256(script) != row["script_sha256"]:
        print("REFUSED: the built script is missing or changed after the build")
        return 2
    md = json.load(open(meta, encoding="utf-8"))
    slug, srcs, owners = "ideaa-evalm-%s" % s, [P.ACCOUNT2_DATASET_SLUGS[0], MODELS_SLUG], (K.ACCOUNT2, acc.name)
    if (md.get("is_private") is not True or row.get("account") != "second"
            or row.get("kernel") != "%s/%s" % (K.ACCOUNT2, slug)
            or md.get("id") not in ["%s/%s" % (o, slug) for o in owners]
            or md.get("dataset_sources") not in [["%s/%s" % (o, x) for x in srcs] for o in owners]):
        print("REFUSED: kernel-metadata.json is not private, or does not name this session's kernel and the second "
              "account's own private copies")
        return 2
    if not datasets_verified(a.ledger, a.work):
        print("REFUSED: the second account's private copies of the inputs are not verified (data-verify)")
        return 2
    need = {m["file"]: m["sha256"] for m in (row.get("models_table") or {}).values()}
    if row.get("lists_table"):
        need[row["lists_table"]["file"]] = row["lists_table"]["sha256"]
    ver, files = models_copy(a.ledger, a.work)
    lacks = copy_lacks(files, need) if ver is not None else ["no compared copy"]
    if not need or lacks:
        print("REFUSED: the second account's private copy of the models dataset does not hold what this session reads "
              "(%s)" % brief(lacks))
        return 2
    st, out = acc.eval_status(s)
    if st != "NOT_FOUND":
        print("REFUSED: the kernel of %s already exists (%s) or its status is unreadable (%s): not pushed"
              % (s, st, last_line(out)))
        return 2
    q = P.read_quota(acc.env)
    probs, _q = K.preconditions_t4(ctx, argparse.Namespace(quota_h=q), row["expected_h"], own_session=s, account2=True)
    probs += K.e2_pair_problems(ctx, row["e2_pairs"], own_session=s)
    if probs:
        for p in probs:
            print("REFUSED: " + p)
        return 2
    md["id"] = "%s/%s" % (acc.name, slug)                 # the name enters the private build folder only here
    md["dataset_sources"] = ["%s/%s" % (acc.name, x) for x in srcs]
    with open(meta, "w", encoding="utf-8", newline="\n") as f:
        json.dump(md, f)
    rc, out = acc.kaggle("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", "--timeout",
                         str(K.PUSH_TIMEOUT_S), cwd=folder, timeout=1800)
    if rc is None:
        say(acc, "evaluation session %s (second account): the push timed out, state unknown; NOT recorded" % s)
        return 3
    if "successfully pushed" not in (out or "").lower():
        say(acc, "evaluation session %s (second account): push not accepted: %s" % (s, last_line(out)))
        return 3
    if K.main(["recorded", "--account2", "--session", s, "--quota-h", "%.2f" % q, "--root", a.root]) != 0:
        say(acc, "evaluation session %s (second account) PUSHED but recording failed" % s)
        return 3
    if "not valid dataset sources" in out.lower():
        say(acc, "evaluation session %s (second account) pushed and recorded, but Kaggle reported dataset sources not "
                 "valid: it does not find the second account's private copies" % s)
        return 3
    say(acc, "evaluation session %s pushed and recorded (second account)" % s)
    return 0


def cmd_eval_status(acc, a):
    st, out = acc.eval_status(a.eval_session)
    print("evaluation session %s (second account): %s" % (a.eval_session, st or "unreadable (%s)" % last_line(out)))
    return 0 if st else 1


def cmd_eval_wait(acc, a):
    unread = 0
    while True:
        st, out = acc.eval_status(a.eval_session)
        if st in ENDED:
            print("AVISO: evaluation session %s (second account) ended: %s" % (a.eval_session, st), flush=True)
            return 0 if st == "COMPLETE" else 3
        unread = unread + 1 if st is None else 0
        if unread >= 12:                               # two hours without a readable status
            print("ALARMA: evaluation session %s (second account): status unreadable for two hours (%s)"
                  % (a.eval_session, last_line(out)), flush=True)
            return 3
        time.sleep(WAIT_EVERY_S)


def eval_open(a):
    """(ctx, session) of a pushed evaluation session of the second account that is not closed; else (None, None)."""
    ctx, s = ctx_of(a), a.eval_session
    built, pushed, closed = eval_sessions(a.ledger)
    if ctx is None or s not in built or s not in pushed or s in closed:
        print("REFUSED: %s is not a pushed, open evaluation session of the second account" % s)
        return None, None
    return ctx, s


def cmd_eval_collect(acc, a):
    ctx, s = eval_open(a)
    if ctx is None:
        return 2
    att = os.path.join(ctx.root, "runs", "kaggle_eval", s, "attempt1")
    if not os.path.exists(att):
        st, out = acc.eval_status(s)
        if st != "COMPLETE":
            print("evaluation session %s (second account) is %s: nothing downloaded" % (s, st or "unreadable"))
            return 1
        part = att + ".partial"
        if os.path.exists(part):
            shutil.rmtree(part)                          # an incomplete earlier download
        os.makedirs(part)
        rc, out = acc.kaggle("kernels", "output", acc.eval_kernel(s), "-p", part, timeout=3600)
        have = [f for _d, _s, fs in os.walk(part) for f in fs]
        if rc != 0 or "SESSION_MANIFEST.json" not in have or "FILES.sha256" not in have:
            say(acc, "evaluation session %s (second account): download incomplete (rc=%s); kept as .partial, run "
                     "eval-collect again" % (s, rc))
            return 1
        os.rename(part, att)
    argv = ["collect", "--account2", "--session", s, "--path", os.path.relpath(att, ctx.root), "--root", a.root]
    pulled = os.path.join(ctx.root, "runs", "kaggle_eval", s, "pulled")
    if os.path.isfile(os.path.join(pulled, "eval_models_kaggle.py")):
        argv += ["--pulled-path", os.path.relpath(pulled, ctx.root)]
    rc = K.main(argv)
    say(acc, "evaluation session %s (second account): collect ended with rc=%s" % (s, rc))
    return rc


def cmd_eval_pull(acc, a):
    """The kernel's source as Kaggle holds it, for `collect --pulled-path` (kaggle_eval.py asks for it when the
    notebook could not hash its own file).  Kaggle's metadata file, which names the account, is not kept."""
    ctx, s = eval_open(a)
    if ctx is None:
        return 2
    pulled = os.path.join(ctx.root, "runs", "kaggle_eval", s, "pulled")
    if os.path.exists(pulled):
        shutil.rmtree(pulled)
    os.makedirs(pulled)
    rc, out = acc.kaggle("kernels", "pull", acc.eval_kernel(s), "-p", pulled, timeout=900)
    code = [n for n in os.listdir(pulled) if n.endswith(".py")]
    for n in os.listdir(pulled):
        if n not in code[:1]:
            os.remove(os.path.join(pulled, n))
    if len(code) == 1 and code[0] != "eval_models_kaggle.py":      # the CLI names the file after the kernel
        os.rename(os.path.join(pulled, code[0]), os.path.join(pulled, "eval_models_kaggle.py"))
    ok = rc == 0 and len(code) == 1
    say(acc, "evaluation session %s (second account): kernel source %s" % (s, "pulled" if ok else "NOT pulled (%s)"
                                                                            % last_line(out)))
    return 0 if ok else 3


COMMANDS = {"check": cmd_check, "data-stage": cmd_data_stage, "data-create": cmd_data_create,
            "data-verify": cmd_data_verify, "a0-push": cmd_a0_push, "a0-status": cmd_a0_status,
            "a0-collect": cmd_a0_collect, "a0-wait": cmd_a0_wait, "models-stage": cmd_models_stage,
            "models-create": cmd_models_create, "models-verify": cmd_models_verify, "eval-build": cmd_eval_build,
            "eval-push": cmd_eval_push, "eval-status": cmd_eval_status, "eval-wait": cmd_eval_wait,
            "eval-collect": cmd_eval_collect, "eval-pull": cmd_eval_pull}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=sorted(COMMANDS))
    ap.add_argument("session", nargs="?", type=int)
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--build-root", default=os.path.join(P.NB_DIR, "build"))
    ap.add_argument("--runs-root", default=P.RUNS)
    ap.add_argument("--ledger", default=P.EVAL_LEDGER)
    ap.add_argument("--work", default=WORK, help="folder of the staged private copies")
    ap.add_argument("--inputs-src", default=INPUTS_SRC)
    ap.add_argument("--weights-src", default=WEIGHTS_SRC)
    ap.add_argument("--license-src", default=LICENSE_SRC)
    ap.add_argument("--root", default=ROOT, help="project folder of the evaluation tools")
    ap.add_argument("--models-src", default=None, help="models-stage: folder of the recorded dataset version")
    ap.add_argument("--tasks", default=None, help="eval-build: e2:LABEL:KEY,...")
    ap.add_argument("--eval-session", default=None, help="eval-*: the session's name (eval-build: optional)")
    a = ap.parse_args(argv)
    a.token_file = a.token_file or default_token_file()
    if a.cmd.startswith("a0-") and a.session is None:
        print("REFUSED: give the session number")
        return 2
    if a.cmd.startswith("eval-") and a.cmd != "eval-build" and not a.eval_session:
        print("REFUSED: give --eval-session")
        return 2
    acc = Account(a.token_file)
    return COMMANDS[a.cmd](acc, a)


if __name__ == "__main__":
    sys.exit(main())
