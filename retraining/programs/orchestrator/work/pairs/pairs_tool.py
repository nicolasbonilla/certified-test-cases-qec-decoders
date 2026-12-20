#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pairs_tool.py -- PRIVATE helper (in no deposit): the Kaggle steps of the exhaustive pair study at d = 9 (E3c) of a
fine-tuned model, under the first or the second Kaggle account.  The notebooks are built by
kaggle/notebook_pairs_d9_model/build_pairs_model.py; this program only sends, waits, downloads and compares.
Standard library only.

    python -B pairs_tool.py quota --account N
    python -B pairs_tool.py code-stage | code-create | code-verify
            the second account's PRIVATE copy of the code dataset of the pair study (kaggle/pairs_d9_code)
    python -B pairs_tool.py push NAME --account N --hours H      # H: quota hours the session may use
    python -B pairs_tool.py status NAME --account N              # one word
    python -B pairs_tool.py wait NAME --account N                # quiet: ends when the session has ended
    python -B pairs_tool.py result NAME --account N              # downloads the small results; prints the status
    python -B pairs_tool.py state-move NAME --from N --to M --slug S
            downloads pairs_state.tar.gz of notebook NAME (account N), creates the PRIVATE dataset S of account M
            with that one file, downloads it again and compares it

Rules
  * Nothing is pushed before orchestrator/UNBLINDED.txt exists (the pair study of a fine-tuned model is a result).
  * Private only: this program has no option that makes anything public, and a copy counts only after Kaggle's own
    metadata says it is private.
  * No account name is printed or written to the rows: ACCOUNT1 / ACCOUNT2 stand in their place.  The second
    account's token file is never opened (its path goes to the Kaggle CLI).
  * A session is pushed once, only if the account's remaining GPU quota is at least --factor (1.25) times --hours.
  * A state is moved as ONE file and accepted only if the copy downloaded from the other account has the same
    SHA-256; the notebook that reads it refuses a state without the marker of its own model.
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
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "orchestrator", "tools"))
import account2 as A2           # noqa: E402  (Account, dataset_state, is_private, write_meta, models_copy)
import push_e2_a0 as P          # noqa: E402  (USER, read_quota, EVAL_LEDGER)

PY = sys.executable
ROWS = os.path.join(HERE, "pairs_sessions.jsonl")
LOG = os.path.join(HERE, "pairs_tool.log")
BUILD = os.path.join(ROOT, "kaggle", "notebook_pairs_d9_model", "build")
RUNS = os.path.join(ROOT, "runs", "pairs_d9_model")
UNBLINDED = os.path.join(ROOT, "orchestrator", "UNBLINDED.txt")
CODE_SRC = os.path.join(ROOT, "kaggle", "pairs_d9_code")
CODE_SLUG = "ideaa-pairs-d9-code"
CODE_STAGED = os.path.join(A2.WORK, CODE_SLUG)
REGISTERED_SRC = os.path.join(ROOT, "release", "src_pairs_d9")
STATES = os.path.join(HERE, "state_datasets")
STATE_ARCHIVE = "pairs_state.tar.gz"
MARKER = "pairs_out/MODEL_OF_THIS_RUN.json"
META = "dataset-metadata.json"
ENDED = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED")
LABELS = {1: "ACCOUNT1", 2: P.ACCOUNT2_LABEL}     # with P6_EXTRA_ACCOUNT=3 in the environment "2" is the third account:
#   its token file, its private working folder and ACCOUNT3 in every row and message (as in account2.py); the field
#   "account": "second" of a row or of BUILD.json then means "an account other than the first"


def utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Account1(object):
    """The first account: the Kaggle CLI's own credentials.  Same calls as account2.Account."""
    def __init__(self):
        self.env = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.env.pop("KAGGLE_API_TOKEN", None)
        self.name = P.USER
        p = subprocess.run([PY, "-m", "kaggle", "config", "view"], capture_output=True, text=True, timeout=120,
                           env=self.env)
        m = re.search(r"^- username: (\S+)\s*$", p.stdout or "", flags=re.M)
        if p.returncode != 0 or not m or m.group(1).lower() != self.name.lower():
            sys.exit("REFUSED: the Kaggle CLI's own credentials are not those of the first account")

    def mask(self, text):
        return re.sub(re.escape(self.name), LABELS[1], text or "", flags=re.I)

    kaggle = A2.Account.kaggle
    kernel_status = A2.Account.kernel_status


def account(n):
    acc = Account1() if n == 1 else A2.Account(A2.default_token_file())
    # The Kaggle CLI writes a session's log file with the platform's default encoding; on Windows that fails on any
    # character outside cp1252 ("'charmap' codec can't encode"), and the download stops.  UTF-8 mode avoids it.
    acc.env = dict(acc.env, PYTHONUTF8="1")
    acc.n = n
    acc.label = LABELS[n]
    return acc


def say(acc, text):
    line = "[%s] %s" % (utc(), acc.mask(text) if acc else text)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def rows():
    if not os.path.isfile(ROWS):
        return []
    with open(ROWS, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def add_row(row):
    with open(ROWS, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(row, recorded_utc=utc()), sort_keys=True) + "\n")


def tree(folder, skip=(META,)):
    """{relative name: SHA-256} of every file below folder."""
    out = {}
    for r, ds, fs in os.walk(folder):
        ds[:] = sorted(d for d in ds if d != "__pycache__")
        for n in sorted(fs):
            rel = os.path.relpath(os.path.join(r, n), folder).replace(os.sep, "/")
            if rel not in skip and not n.endswith(".pyc"):
                out[rel] = sha256(os.path.join(r, n))
    return out


def unzip_names(got_dir, got):
    """A downloaded dataset in which Kaggle kept the folders packed (src.zip, vm.zip): the same table with every
    such archive replaced by its files under <name>/.  The archive may hold the names with or without that prefix."""
    out = {}
    for rel, h in got.items():
        if not rel.endswith(".zip") or "/" in rel:
            out[rel] = h
            continue
        base = rel[:-4]
        with zipfile.ZipFile(os.path.join(got_dir, rel)) as z:
            members = [n for n in z.namelist() if not n.endswith("/")]
            nested = bool(members) and all(n.startswith(base + "/") for n in members)
            for n in members:
                if n.endswith(".pyc") or "__pycache__" in n:
                    continue
                out[n if nested else base + "/" + n] = hashlib.sha256(z.read(n)).hexdigest()
    return out


def wait_ready(acc, slug, minutes=20):
    end = time.time() + 60 * minutes
    while True:
        st, out = A2.dataset_state(acc, slug)
        if st == "ready" or time.time() > end:
            return st, out
        time.sleep(30)


def listed_files(acc, ref):
    """The names of every file Kaggle lists for a dataset (all pages); None when a page could not be read."""
    names, tok = set(), None
    for _ in range(200):
        args = ["datasets", "files", ref, "--page-size", "200"] + (["--page-token", tok] if tok else [])
        rc, out = acc.kaggle(*args, timeout=300)
        if rc != 0:
            return None
        tok, table = None, False
        for line in (out or "").splitlines():
            m = re.match(r"\s*Next Page Token = (\S+)", line)
            if m:
                tok = m.group(1)
            elif re.match(r"\s*-{3,}", line):
                table = True
            elif table and line.strip():
                names.add(line.split()[0])
        if not tok:
            return names
    return None


def files_one_by_one(acc, ref, names, dest, workers=2, pause=1.0):
    """{name: SHA-256} of files of a dataset, each downloaded on its own: for a dataset whose files Kaggle lists
    but which it does not serve as one download (2026-12-19: 404 on the whole download of a dataset of 606 files).
    A file that could not be downloaded in three attempts is left out, so the comparison with the files sent fails.
    Meant for a few dozen files: on 2026-12-19 Kaggle answered 429 (too many requests) after about 600 files
    downloaded this way in 25 minutes, for a quarter of an hour."""
    from concurrent.futures import ThreadPoolExecutor

    def one(job):
        i, name = job
        d = os.path.join(dest, "f%05d" % i)
        for _ in range(3):
            time.sleep(pause)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            rc, _out = acc.kaggle("datasets", "download", ref, "-f", name, "-p", d, "--force", timeout=600)
            got = [n for n in os.listdir(d) if n != META]
            if rc == 0 and len(got) == 1:
                p = os.path.join(d, got[0])
                if got[0].endswith(".zip") and not name.endswith(".zip"):
                    with zipfile.ZipFile(p) as z:
                        inner = [n for n in z.namelist() if not n.endswith("/")]
                        if len(inner) == 1:
                            return name, hashlib.sha256(z.read(inner[0])).hexdigest()
                else:
                    return name, sha256(p)
            time.sleep(5)
        return name, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return {n: h for n, h in ex.map(one, list(enumerate(names))) if h}


def recorded_block_digests(arch):
    """{member name: SHA-256} of the block files, as recorded in the pq_state.json files of a state archive.  The
    pair program writes the SHA-256 of every block file into its state file and compares each block file with it
    before it uses the block (pq_run.py, pq_dual.py)."""
    import posixpath
    rec = {}
    with tarfile.open(arch, "r:gz") as tar:
        for m in tar.getmembers():
            if m.isfile() and posixpath.basename(m.name) == "pq_state.json":
                st = json.load(tar.extractfile(m))
                for b in st.get("blocks", []) if isinstance(st, dict) else []:
                    if isinstance(b, dict) and b.get("file") and b.get("file_sha256"):
                        rec[posixpath.join(posixpath.dirname(m.name), b["file"].replace("\\", "/"))] = b["file_sha256"]
    return rec


# ------------------------------------------------------------------------------ the code dataset, second account
def cmd_code_stage(a):
    acc = account(2)
    for n in ("pq_core.py", "pq_run.py", "pq_dual.py"):
        if sha256(os.path.join(CODE_SRC, "src", n)) != sha256(os.path.join(REGISTERED_SRC, n)):
            print("REFUSED: kaggle/pairs_d9_code/src/%s differs from the registered release/src_pairs_d9/%s" % (n, n))
            return 2
    if os.path.exists(CODE_STAGED):
        print("REFUSED: %s exists already" % os.path.relpath(CODE_STAGED, ROOT))
        return 2
    shutil.copytree(CODE_SRC, CODE_STAGED, copy_function=shutil.copyfile,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", META))
    A2.write_meta(CODE_STAGED, acc, CODE_SLUG, "IdeaA pairs d9 code", "Private code of the pair study at d = 9",
                  "PRIVATE copy, file for file, of the code dataset of the exhaustive pair study at d = 9: the plan "
                  "files and the programs. No model weights.")
    say(acc, "code copy staged in %s: %d files (nothing sent)" % (os.path.relpath(CODE_STAGED, ROOT),
                                                                    len(tree(CODE_STAGED))))
    return 0


def cmd_code_create(a):
    acc = account(2)
    if not os.path.isfile(os.path.join(CODE_STAGED, META)):
        print("REFUSED: nothing staged (code-stage)")
        return 2
    st, out = A2.dataset_state(acc, CODE_SLUG)
    if st != "missing":
        print("the code copy exists already or Kaggle's answer is unreadable (%s): nothing created" % st)
        return 0 if st in ("ready", "exists") else 3
    rc, out = acc.kaggle("datasets", "create", "-p", CODE_STAGED, "--dir-mode", "zip", timeout=1800)
    if rc != 0 or "your private dataset is being created" not in (out or "").lower():
        say(acc, "code copy NOT created: %s" % A2.last_line(out))
        return 3
    say(acc, "code copy created as a private dataset of %s" % acc.label)
    return 0


def cmd_code_verify(a):
    acc = account(2)
    want = tree(CODE_STAGED) if os.path.isdir(CODE_STAGED) else None
    if not want:
        print("REFUSED: nothing staged (code-stage)")
        return 2
    st, out = wait_ready(acc, CODE_SLUG)
    if st != "ready":
        print("the code copy is not ready (%s): try again later" % (st or A2.last_line(out)))
        return 1
    ref = "%s/%s" % (acc.name, CODE_SLUG)
    tmp = os.path.join(HERE, "_verify_code")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        rc, out = acc.kaggle("datasets", "download", ref, "-p", tmp, "--unzip", "--force", timeout=1800)
        raw = tree(tmp)
        got = unzip_names(tmp, raw)
        form = "folders" if got == raw else "packed folders (src.zip, vm.zip)"
        if rc != 0 or got != want:
            say(acc, "code copy DIFFERS from the staged files (rc=%s): missing %s, extra %s, changed %s"
                % (rc, A2.brief(set(want) - set(got)), A2.brief(set(got) - set(want)),
                   A2.brief(n for n in got if n in want and got[n] != want[n])))
            return 3
        private = A2.is_private(acc, ref, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not private:
        say(acc, "code copy: Kaggle does not report it as private")
        return 3
    add_row({"event": "pairs_code_copy_verified", "account": "second", "private": True, "files": want, "form": form,
             "dataset": LABELS[2] + "/" + CODE_SLUG})
    say(acc, "code copy equals the staged files, file by file (%d files, kept as %s), and is private (recorded)"
        % (len(want), form))
    return 0


def code_copy_verified():
    want = tree(CODE_STAGED) if os.path.isdir(CODE_STAGED) else None
    return bool(want) and any(r.get("event") == "pairs_code_copy_verified" and r.get("private") is True
                              and r.get("dataset") == LABELS[2] + "/" + CODE_SLUG
                              and r.get("files") == want for r in rows())


# -------------------------------------------------------------------------------------------------- sessions
def built(name, acc):
    """(folder, BUILD.json, kernel-metadata.json) of a built notebook of this account, or a refusal text."""
    folder = os.path.join(BUILD, name)
    try:
        b = json.load(open(os.path.join(folder, "BUILD.json"), encoding="utf-8"))
        md = json.load(open(os.path.join(folder, "kernel-metadata.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return "notebook %s is not built" % name
    if b.get("account") != {1: "first", 2: "second"}[acc.n]:
        return "notebook %s was built for the other account" % name
    if (md.get("id") != "%s/%s" % (acc.name, name) or md.get("is_private") is not True
            or md.get("machine_shape") != "NvidiaTeslaT4" or md.get("enable_gpu") is not True):
        return "kernel-metadata.json of %s: wrong id, not private, or not two T4 cards" % name
    if hashlib.sha256(open(os.path.join(folder, "ideaA_pairs_d9.py"), "rb").read()).hexdigest() != b.get("entry_sha256"):
        return "the entry file of %s changed since it was built" % name
    return folder, b, md


def cmd_quota(a):
    acc = account(a.account)
    q = P.read_quota(acc.env)
    print("%s GPU quota remaining: %s" % (acc.label, "%.2f h" % q if q is not None else "could not be read"))
    return 0 if q is not None else 1


def cmd_push(a):
    acc = account(a.account)
    x = built(a.name, acc)
    if isinstance(x, str):
        print("REFUSED: " + x)
        return 2
    folder, b, md = x
    if not os.path.isfile(UNBLINDED):
        print("REFUSED: orchestrator/UNBLINDED.txt does not exist (no pair session of a fine-tuned model before it)")
        return 2
    if a.hours is None or not 0.2 <= a.hours <= 11.5:
        print("REFUSED: give --hours (0.2 .. 11.5): the quota hours the session may use")
        return 2
    cap_h = 19.0 / 60 if b["mode"] == "timing" else (b["driver_min"] + 20.0) / 60
    if a.hours + 1e-9 < cap_h - 0.3:
        print("REFUSED: --hours %.2f is far below the session's own cap (%.2f h)" % (a.hours, cap_h))
        return 2
    if any(r.get("event") == "pairs_push" and r.get("name") == a.name for r in rows()):
        print("REFUSED: %s already has a push row" % a.name)
        return 2
    if acc.n == 2:
        if not code_copy_verified():
            print("REFUSED: the copy of the code dataset of %s is not verified (code-stage/create/verify)" % acc.label)
            return 2
        _v, files = A2.models_copy(P.EVAL_LEDGER, A2.WORK)
        if (files or {}).get(b["weights_file"]) != b["weights_sha256"]:
            print("REFUSED: the verified copy of the models dataset of %s lacks %s" % (acc.label, b["weights_file"]))
            return 2
    for slug in b.get("prior_dataset") or []:
        if not any(r.get("event") == "pairs_state_verified" and r.get("slug") == slug and r.get("to") == acc.label
                   and r.get("label") == b["label"] for r in rows()):
            print("REFUSED: the state dataset %s of model %s is not verified under %s (state-move)"
                  % (slug, b["label"], acc.label))
            return 2
    for prior in b.get("prior") or []:
        st, out = acc.kernel_status("%s/%s" % (acc.name, prior))
        if st != "COMPLETE":
            print("REFUSED: the earlier notebook %s is %s, not COMPLETE" % (prior, st or "unreadable"))
            return 2
    q = P.read_quota(acc.env)
    if q is None or q < a.factor * a.hours or q - a.committed < cap_h:
        print("REFUSED: %s reports %s h of GPU quota; needed: %.2f x %.2f h = %.2f h reported, and %.2f h (the "
              "session's own cap) after the %.2f h already committed"
              % (acc.label, "%.2f" % q if q is not None else "an unreadable number of", a.factor, a.hours,
                 a.factor * a.hours, cap_h, a.committed))
        return 2
    ref = "%s/%s" % (acc.name, a.name)
    st, out = acc.kernel_status(ref)
    if st != "NOT_FOUND":
        print("REFUSED: the kernel %s exists already (%s) or its status is unreadable: not pushed" % (a.name, st))
        return 2
    timeout_s = int(3600 * cap_h) + (660 if b["mode"] == "timing" else 2400)
    rc, out = acc.kaggle("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", "--timeout", str(timeout_s),
                         cwd=folder, timeout=1800)
    if rc is None:
        say(acc, "%s (%s): the push timed out, state unknown; NOT recorded" % (a.name, acc.label))
        return 3
    if "successfully pushed" not in (out or "").lower():
        busy = "session count" in (out or "").lower()
        say(acc, "%s (%s): push not accepted%s: %s" % (a.name, acc.label, " (both GPU slots are in use)" if busy
                                                       else "", A2.last_line(out)))
        return 4 if busy else 3
    add_row({"event": "pairs_push", "name": a.name, "account": acc.label, "label": b["label"], "mode": b["mode"],
             "driver_min": b.get("driver_min"), "prior": b.get("prior"), "prior_dataset": b.get("prior_dataset"),
             "entry_sha256": b["entry_sha256"], "hours_expected": a.hours, "cap_h": round(cap_h, 3),
             "quota_before_h": q, "committed_h": a.committed,
             "push_timeout_s": timeout_s})
    if "not valid dataset sources" in out.lower() or "not valid kernel sources" in out.lower():
        say(acc, "%s (%s) pushed and recorded, but Kaggle reported sources that are not valid: %s"
            % (a.name, acc.label, A2.last_line(out)))
        return 3
    say(acc, "%s pushed and recorded (%s, quota before %.2f h)" % (a.name, acc.label, q))
    return 0


def cmd_status(a):
    acc = account(a.account)
    st, out = acc.kernel_status("%s/%s" % (acc.name, a.name))
    print(st or "UNREADABLE")
    return 0 if st else 1


def cmd_wait(a):
    acc = account(a.account)
    bad = 0
    while True:
        st, out = acc.kernel_status("%s/%s" % (acc.name, a.name))
        if st in ENDED or st == "NOT_FOUND":
            say(acc, "%s (%s) ended: %s" % (a.name, acc.label, st))
            return 0 if st == "COMPLETE" else 3
        bad = bad + 1 if st is None else 0
        if bad >= 12:
            say(acc, "%s (%s): status unreadable 12 times in a row" % (a.name, acc.label))
            return 1
        time.sleep(a.every)


def fetch(acc, name, pattern, dest):
    os.makedirs(dest, exist_ok=True)
    rc, out = acc.kaggle("kernels", "output", "%s/%s" % (acc.name, name), "-p", dest, "--file-pattern", pattern,
                         "--page-size", "200", "--force", "--quiet", timeout=3600)
    return rc, out


def cmd_result(a):
    acc = account(a.account)
    dest = os.path.join(RUNS, a.name)
    rc, out = fetch(acc, a.name, r"^pairs_small\.tar\.gz$", dest)
    small = os.path.join(dest, "pairs_small.tar.gz")
    if rc != 0 or not os.path.isfile(small):
        say(acc, "%s (%s): the small results could not be downloaded: %s" % (a.name, acc.label, A2.last_line(out)))
        return 3
    with tarfile.open(small, "r:gz") as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")
            if not (m.isdir() or m.isfile()) or m.name.startswith("/") or ".." in parts:
                print("REFUSED: unexpected member in pairs_small.tar.gz")
                return 3
        tar.extractall(dest)
    st = json.load(open(os.path.join(dest, "pairs_small", "STATUS.json"), encoding="utf-8"))
    sm_file = os.path.join(dest, "pairs_small", "pq_summary.json")
    sm = json.load(open(sm_file, encoding="utf-8")) if os.path.isfile(sm_file) else {}
    left = sm.get("blocks_without_record")           # two-card sessions: {"card 0": n, "card 1": n}
    add_row({"event": "pairs_result", "name": a.name, "account": acc.label, "status": st.get("status"),
             "driver_exit_code": st.get("driver_exit_code"), "minutes": round(st.get("seconds_total", 0) / 60.0, 1),
             "mode": st.get("mode"), "blocks_recorded": sm.get("blocks_recorded"),
             "blocks_without_record": sum(left.values()) if isinstance(left, dict) else None,
             "pairs_small_sha256": sha256(small)})
    say(acc, "%s (%s): %s; driver exit code %s; %.1f min; small results in %s"
        % (a.name, acc.label, st.get("status"), st.get("driver_exit_code"), st.get("seconds_total", 0) / 60.0,
           os.path.relpath(os.path.join(dest, "pairs_small"), ROOT)))
    return 0


# -------------------------------------------------------------------------------- a state, from one account to the other
def cmd_state_move(a):
    if a.src == a.to or not re.fullmatch(r"[a-z0-9-]{8,50}", a.slug or ""):
        print("REFUSED: --from and --to must differ; --slug is 8-50 characters of a-z, 0-9 and '-'")
        return 2
    if not os.path.isfile(UNBLINDED):
        print("REFUSED: orchestrator/UNBLINDED.txt does not exist")
        return 2
    src, dst = account(a.src), account(a.to)
    x = built(a.name, src)
    if isinstance(x, str):
        print("REFUSED: " + x)
        return 2
    _folder, b, _md = x
    st, out = src.kernel_status("%s/%s" % (src.name, a.name))
    if st != "COMPLETE":
        print("REFUSED: notebook %s is %s, not COMPLETE" % (a.name, st or "unreadable"))
        return 2
    stage = os.path.join(STATES, a.slug)
    arch = os.path.join(stage, STATE_ARCHIVE)
    if not os.path.isfile(arch):
        tmp = os.path.join(STATES, "_download_" + a.slug)
        shutil.rmtree(tmp, ignore_errors=True)
        rc, out = fetch(src, a.name, r"^pairs_state\.tar\.gz$", tmp)
        got = os.path.join(tmp, STATE_ARCHIVE)
        if rc != 0 or not os.path.isfile(got):
            say(src, "%s: the state file could not be downloaded: %s" % (a.name, A2.last_line(out)))
            return 3
        with tarfile.open(got, "r:gz") as tar:
            names = tar.getnames()
            mk = json.load(tar.extractfile(MARKER)) if MARKER in names else {}
        if (mk.get("weights_sha256") != b["weights_sha256"] or "pairs_out/pq_state.json" not in names
                or "pairs_out/pq_ledger.json" not in names or not any(n.startswith("pairs_out/blocks/") for n in names)):
            say(src, "%s: the state file is not a complete state of model %s (marker, state, ledger, blocks)"
                % (a.name, b["label"]))
            return 3
        os.makedirs(stage, exist_ok=True)
        shutil.move(got, arch)
        shutil.rmtree(tmp, ignore_errors=True)
        A2.write_meta(stage, dst, a.slug, a.slug.replace("-", " "), "Private state of a pair study session",
                      "PRIVATE. The output folder of one session of the pair study at d = 9, as one file, moved "
                      "here so that the next session continues it.")
    else:
        md = json.load(open(os.path.join(stage, META), encoding="utf-8"))
        if md.get("id") != "%s/%s" % (dst.name, a.slug):
            print("REFUSED: %s is staged for the other account" % a.slug)
            return 2
    want = sha256(arch)
    st, out = A2.dataset_state(dst, a.slug)
    if st == "missing":
        rc, out = dst.kaggle("datasets", "create", "-p", stage, timeout=1800)
        if rc != 0 or "your private dataset is being created" not in (out or "").lower():
            say(dst, "state dataset %s NOT created under %s: %s" % (a.slug, dst.label, A2.last_line(out)))
            return 3
    elif st is None:
        say(dst, "state dataset %s: Kaggle's answer could not be read" % a.slug)
        return 3
    st, out = wait_ready(dst, a.slug)
    if st != "ready":
        say(dst, "state dataset %s is not ready yet (%s): run the same command again" % (a.slug, st))
        return 1
    ref = "%s/%s" % (dst.name, a.slug)
    tmp = os.path.join(STATES, "_verify_" + a.slug)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        rc, out = dst.kaggle("datasets", "download", ref, "-p", tmp, "--unzip", "--force", timeout=1800)
        raw, partial = tree(tmp), False
        if raw == {STATE_ARCHIVE: want}:
            form, same = "one file", True
        else:                                      # Kaggle unpacked the archive on arrival: compare its files
            with tarfile.open(arch, "r:gz") as tar:
                inside = {m.name: hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                          for m in tar.getmembers() if m.isfile()}
            if rc != 0 and not raw:
                # The whole download was not served (a state of several hundred files).  Compared instead: the names
                # of all files; the SHA-256 of every file outside the block folders, among them the state files, which
                # record the SHA-256 of each block file; that record against the block files sent (here, locally); and
                # the SHA-256 of the block files without such a record and of a sample of the others.  The pair
                # program compares every block file with the record of its state file before it uses the block.
                names = listed_files(dst, ref)
                if names is None:
                    say(dst, "state dataset %s: its files could not be listed now: run the same command again" % a.slug)
                    return 1
                blocks = sorted(n for n in inside if "/blocks/" in n)
                rest = sorted(n for n in inside if "/blocks/" not in n)
                rec = recorded_block_digests(arch)
                loose = [n for n in blocks if n not in rec]
                kept = [n for n in blocks if n in rec]
                sample = rest + loose + kept[::max(1, len(kept) // 12)][:12]
                local = all(rec[n] == inside[n] for n in kept) and len(loose) <= 12 and len(sample) <= 80
                got = files_one_by_one(dst, ref, sample, tmp) if (names == set(inside) and local) else {}
                same = bool(got) and all(got.get(n) == inside[n] for n in sample)
                form = ("names of all %d files; SHA-256 of %d files: the %d outside the block folders (the state files "
                        "among them), the %d block files without a record in a state file and %d of the %d with one; "
                        "the record of every other block file equals the file sent; the whole download was not served"
                        % (len(inside), len(sample), len(rest), len(loose), len(sample) - len(rest) - len(loose),
                           len(kept)))
                rc, partial = (0 if same else rc), True
            else:
                got = {n.split("/", 1)[1] if n.startswith("pairs_state/") else n: h for n, h in raw.items()}
                form, same = "folders (unpacked by Kaggle)", got == inside
        private = A2.is_private(dst, ref, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if rc != 0 or not same or not private:
        say(dst, "state dataset %s under %s: download rc=%s, equal to the file sent: %s, private: %s"
            % (a.slug, dst.label, rc, same, private))
        return 3
    add_row({"event": "pairs_state_verified", "slug": a.slug, "from": src.label, "to": dst.label, "notebook": a.name,
             "label": b["label"], "state_sha256": want, "private": True, "form": form})
    say(dst, "state of %s (model %s) is now the private dataset %s of %s, %s (%s) (recorded)"
        % (a.name, b["label"], a.slug, dst.label,
           "compared with the file sent as follows" if partial else "equal to the file sent", form))
    return 0


COMMANDS = {"quota": cmd_quota, "code-stage": cmd_code_stage, "code-create": cmd_code_create,
            "code-verify": cmd_code_verify, "push": cmd_push, "status": cmd_status, "wait": cmd_wait,
            "result": cmd_result, "state-move": cmd_state_move}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=sorted(COMMANDS))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--account", type=int, choices=(1, 2))
    ap.add_argument("--from", dest="src", type=int, choices=(1, 2))
    ap.add_argument("--to", type=int, choices=(1, 2))
    ap.add_argument("--slug", default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--factor", type=float, default=1.25, help="reported quota >= factor x hours (Section 8.7)")
    ap.add_argument("--committed", type=float, default=0.0,
                    help="push: hours of this account that sessions still running or of higher priority will use "
                         "(Kaggle takes a session's hours off the reported quota only when it ends)")
    ap.add_argument("--every", type=int, default=300, help="wait: seconds between two looks")
    a = ap.parse_args(argv)
    if a.cmd in ("push", "status", "wait", "result", "quota") and a.account is None:
        print("REFUSED: give --account 1 or 2")
        return 2
    if a.cmd in ("push", "status", "wait", "result", "state-move") and not a.name:
        print("REFUSED: give the notebook's name")
        return 2
    if a.cmd == "state-move" and (a.src is None or a.to is None):
        print("REFUSED: give --from and --to")
        return 2
    if a.factor < 1.0:
        print("REFUSED: --factor below 1")
        return 2
    return COMMANDS[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
