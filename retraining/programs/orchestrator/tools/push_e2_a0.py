#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
push_e2_a0.py -- prepares, checks and PRINTS (never runs) the Kaggle push command of session k of E2 role a0
(kaggle/notebook_e2_a0, see its DESIGN.md).  Standard library only.  Never reads ~/.kaggle or any credential file;
the only Kaggle call is the read-only `python -m kaggle quota` (skipped with --quota-h or --no-quota-read).

  python orchestrator/tools/push_e2_a0.py --plan                 # every session, its lists and expected hours
  python orchestrator/tools/push_e2_a0.py 1                      # builds kaggle/notebook_e2_a0/build/session1/
                                                                 # (SESSION = 1, QUOTA_H = quota read now) + prints
  python orchestrator/tools/push_e2_a0.py 1 --quota-h 29.5       # quota read by hand from `python -m kaggle quota`
  python orchestrator/tools/push_e2_a0.py 1 --record-push        # AFTER a successful push: appends the push row
                                                                 # to orchestrator/eval_ledger.jsonl
  python orchestrator/tools/push_e2_a0.py 6 --account2-token-file FILE [--record-push]
                                                                 # the session runs under the SECOND Kaggle account
                                                                 # (DEVIATIONS_LOG.md, entry of 2026-12-12)

Second account.  FILE holds that account's access token; this program never opens it: it hands the PATH to the
Kaggle CLI in KAGGLE_API_TOKEN (the CLI reads a path given there before it looks at the first account's own token).
The account's name is asked from the CLI (`config view`), goes only into the built kernel-metadata.json, and is
never printed and never written to a ledger: rows and messages say ACCOUNT2.  Its push row has the event
`e2_a0_push_account2`, which the unattended loop (auto_dispatch.py, first account) does not read, so that loop
neither watches nor downloads such a session (orchestrator/tools/account2.py does).  A session has rows of one
account only.  Such a session reads its inputs from the second account's own private datasets
(ACCOUNT2_DATASET_SLUGS), which account2.py makes from the local originals and compares file by file; the notebook
checks the code package and the released weights by SHA-256 at its start, as in every session.

Refuses (exit 2) unless: kernel-metadata.json has "is_private": true (the JSON boolean), a GPU, machine_shape
NvidiaTeslaT4, the owner and the two private datasets of the study; the remaining GPU quota (when known) is at least
HARD_DEADLINE_H + 0.5 h; the push timeout exceeds the notebook's deadline + grace + 0.5 h; CORRELATED is True in the
template and in every built session; the notebook's REGISTERED hashes equal EXPECTED_HASHES.json and the table of the
registration's Section 11 (and the local files); the local eval_programs/e2_ler.py is the registered file; the
SESSIONS table names every registered list of e2_ler.POINTS, nothing else, and names a list in two sessions only when a
downloaded manifest of the earlier session marks it not done (and none marks it ok).
"""
import argparse
import ast
import datetime as dt
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NB_DIR = os.path.join(ROOT, "kaggle", "notebook_e2_a0")
NB = os.path.join(NB_DIR, "e2_a0_kaggle.py")
META = os.path.join(NB_DIR, "kernel-metadata.json")
E2 = os.path.join(ROOT, "eval_programs", "e2_ler.py")
PREREG_DIR = os.path.join(ROOT, "osf_registration", "2026-12-05_preregistration")
EXPECTED = os.path.join(PREREG_DIR, "EXPECTED_HASHES.json")
PREREG = os.path.join(PREREG_DIR, "PREREGISTRATION.md")
EVAL_LEDGER = os.path.join(ROOT, "orchestrator", "eval_ledger.jsonl")     # NEVER orchestrator/ledger.jsonl
RUNS = os.path.join(ROOT, "runs", "e2_a0")
E2_SHA256 = "f21a8d93d0fa9b99d965af925592f1581af56fc853388e244e0ad28069054be3"     # preregistration Section 11
USER = "KAGGLE_ACCOUNT"
DATASETS = ["KAGGLE_ACCOUNT/ideaa-p6-study-inputs", "KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights"]
SETUP_H = 0.3                     # pip, package and hash checks, Stim check (estimate)
PUSH_TIMEOUT_S = 41400            # 11.5 h; the notebook stops itself at DEADLINE_H (<= 10.75 h) + grace
SAFETY = 1.25                     # preregistration Section 8.7: push only if remaining quota >= 1.25 x expected hours
ACCOUNT2_EVENT = "e2_a0_push_account2"   # push row of a session under the second account (never "e2_a0_push")
ACCOUNT2_LABEL = "ACCOUNT2"       # written and printed in place of the second account's name
# 2026-12-14: a third account of the author's group is used in the same way (DEVIATIONS_LOG.md, entry of that day).
# With P6_EXTRA_ACCOUNT=3 in the environment every row and message of such a session says ACCOUNT3; the event names
# and the field "account": "second" stay (they mean "an account other than the first"), so every reader of the
# ledger sees these sessions as it sees those of the second account.
if os.environ.get("P6_EXTRA_ACCOUNT") == "3":
    ACCOUNT2_LABEL = "ACCOUNT3"
# The second account's OWN private datasets (made and compared by orchestrator/tools/account2.py): a copy of the
# first account's inputs dataset, and the one released weight file that role a0 loads, with NVIDIA's Agreement and
# Notice file.  The notebook finds its inputs by file name and SHA-256, whatever dataset holds them.
ACCOUNT2_DATASET_SLUGS = ["ideaa-p6-study-inputs", "ideaa-a0-released-weights"]
QUOTA_MARGIN_H = 0.5              # coordinator: remaining quota >= HARD_DEADLINE_H + 0.5 h


def refuse(msg):
    print("REFUSED: " + msg)
    sys.exit(2)


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def literals(path, names):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = [n for n in names if n not in out]
    if missing:
        refuse("%s: no literal %s" % (path, missing))
    return out


def registered_keys():
    if sha256(E2) != E2_SHA256:
        refuse("eval_programs/e2_ler.py is not the registered file")
    c = literals(E2, ("SEEDS", "POINTS", "CHUNK"))
    if c["CHUNK"] != 65536:
        refuse("e2_ler.py CHUNK is not 65,536")
    return ["s%d_d%d_p%s" % (s, pt["d"], pt["p"]) for pt in c["POINTS"] for s in pt.get("seeds", c["SEEDS"])]


def check_registered_hashes(reg):
    """the notebook's REGISTERED dict vs EXPECTED_HASHES.json, the Section 11 table and the local files."""
    exp = json.load(open(EXPECTED, encoding="utf-8"))
    if reg.get("code_manifest_sha256") != exp["code_manifest_sha256"]:
        refuse("notebook code_manifest_sha256 differs from EXPECTED_HASHES.json")
    if reg.get("weights_sha256") != exp["released_weights_sha256"]:
        refuse("notebook weights_sha256 differs from EXPECTED_HASHES.json")
    text = open(PREREG, encoding="utf-8").read()
    for rel, local in (("eval_programs/e2_ler.py", "eval_programs/e2_ler.py"),
                       ("eval_programs/eval_common.py", "eval_programs/eval_common.py"),
                       ("data_prep/eval_fp16.py", "data_prep/eval_fp16.py")):
        m = re.search(r"\|\s*`%s`\s*\|\s*([0-9a-f]{64})\s*\|" % re.escape(rel), text)
        if not m:
            refuse("no Section 11 row for %s" % rel)
        if reg.get("audit/" + rel) != m.group(1) or sha256(os.path.join(ROOT, *local.split("/"))) != m.group(1):
            refuse("%s: notebook hash, Section 11 and the local file do not all agree" % rel)
    m = re.search(r"\|\s*Released weights \(A0\)\s*\|[^|]*\|\s*([0-9a-f]{64})\s*\|", text)
    if not m or m.group(1) != reg.get("weights_sha256"):
        refuse("weights hash differs from Section 11")
    m = re.search(r"\|\s*Code package manifest\s*\|[^|]*\|\s*([0-9a-f]{64})\s*\|", text)
    if not m or m.group(1) != reg.get("code_manifest_sha256"):
        refuse("code package manifest hash differs from Section 11")


def account2_env(token_file):
    """Environment of a Kaggle CLI call under the second account.  The token file is never opened here."""
    if not token_file or not os.path.isfile(token_file):
        refuse("--account2-token-file: the file does not exist")
    return dict(os.environ, KAGGLE_API_TOKEN=os.path.abspath(token_file), PYTHONIOENCODING="utf-8")


def account2_name(env):
    """The second account's name as the Kaggle CLI reports it.  Never printed, never written to a ledger."""
    try:
        p = subprocess.run([sys.executable, "-m", "kaggle", "config", "view"], capture_output=True, text=True,
                           timeout=120, env=env)
    except Exception:  # noqa: BLE001
        refuse("the Kaggle CLI could not be asked for the second account (config view)")
    m = re.search(r"^- username: (\S+)\s*$", p.stdout or "", flags=re.M)
    if p.returncode != 0 or not m or m.group(1) == "None":
        refuse("the Kaggle CLI names no account for the given token file")
    if m.group(1).lower() == USER.lower():
        refuse("the given token file belongs to the FIRST account: nothing is built")
    return m.group(1)


def datasets_of(owner, second=False):
    """dataset_sources of a session: the first account's two datasets, or the second account's own private copies."""
    return ["%s/%s" % (owner, s) for s in ACCOUNT2_DATASET_SLUGS] if second else list(DATASETS)


def check_meta(md, k, owner=USER, shown=None, second=False):
    want_id = "%s/ideaa-e2-a0-s%d" % (owner, k)
    shown_id = "%s/ideaa-e2-a0-s%d" % (shown or owner, k)
    if md.get("is_private") is not True:
        refuse("kernel-metadata.json: is_private is not true")
    if md.get("enable_gpu") is not True or md.get("machine_shape") != "NvidiaTeslaT4" or md.get("enable_tpu"):
        refuse("kernel-metadata.json: needs enable_gpu true and machine_shape NvidiaTeslaT4")
    if md.get("id") != want_id or md.get("title") != "IdeaA e2 a0 s%d" % k:
        refuse("kernel-metadata.json: id/title must be %s / IdeaA e2 a0 s%d" % (shown_id, k))
    if (md.get("dataset_sources") != datasets_of(owner, second) or md.get("kernel_sources")
            or md.get("competition_sources")):
        refuse("kernel-metadata.json: dataset_sources must be exactly %s" % datasets_of(shown or owner, second))
    if md.get("code_file") != "e2_a0_kaggle.py" or md.get("kernel_type") != "script":
        refuse("kernel-metadata.json: code_file e2_a0_kaggle.py, kernel_type script")


def downloaded_status(runs_root):
    """{session: {list: status}} from COMPLETE downloads runs/e2_a0/session<j>/attempt<n>/ (never *.partial)."""
    st = {}
    for d in glob.glob(os.path.join(runs_root, "session*", "attempt*")):
        if d.endswith(".partial") or not os.path.isdir(d):
            continue
        for r, _ds, fs in os.walk(d):
            if "SESSION_MANIFEST.json" in fs:
                M = json.load(open(os.path.join(r, "SESSION_MANIFEST.json"), encoding="utf-8"))
                for key, rec in M.get("lists", {}).items():
                    st.setdefault(int(M.get("session", -1)), {}).setdefault(key, []).append(rec.get("status"))
    return st


def plan(nb, k_build=None, runs_root=RUNS):
    keys = registered_keys()
    tab = nb["SESSIONS"]
    named = [x for s in sorted(tab) for x in tab[s]["gpu0"] + tab[s]["gpu1"]]
    if set(named) != set(keys):
        refuse("SESSIONS must name every registered list and nothing else (missing %s, unregistered %s)"
               % (sorted(set(keys) - set(named)), sorted(set(named) - set(keys))))
    for s in tab:
        own = tab[s]["gpu0"] + tab[s]["gpu1"]
        if len(own) != len(set(own)):
            refuse("session %d names a list twice" % s)
    if k_build is not None:                              # re-runs: allowed only after a NOT_DONE in an earlier session
        st = downloaded_status(runs_root)
        for key in tab[k_build]["gpu0"] + tab[k_build]["gpu1"]:
            earlier = [s for s in sorted(tab) if s < k_build and key in tab[s]["gpu0"] + tab[s]["gpu1"]]
            if any("ok" in v.get(key, []) for v in st.values()):
                refuse("list %s is already ok in a downloaded session" % key)
            for s in earlier:
                if not st.get(s, {}).get(key) or "ok" in st[s][key]:
                    refuse("list %s is also in session %d, whose downloaded manifest does not mark it not done"
                           % (key, s))
            later = [s for s in sorted(tab) if s > k_build and key in tab[s]["gpu0"] + tab[s]["gpu1"]]
            if later:
                refuse("list %s is also in a later session %s; a re-run goes AFTER the session that failed it"
                       % (key, later))
    rows = []
    for k in sorted(tab):
        per = []
        for g in ("gpu0", "gpu1"):
            h = 0.0
            for key in tab[k][g]:
                m = re.match(r"^s(\d+)_d(\d+)_p([0-9.]+)$", key)
                h += nb["EXPECTED_H"][(int(m.group(2)), m.group(3))]
            per.append(h)
        rows.append((k, per, SETUP_H + max(per)))
    return rows, sorted(x for x in set(named) if named.count(x) > 1)


def read_quota(env=None):
    """remaining GPU hours from `python -m kaggle quota` (as orchestrator/p6_queue.py parses it), else None.
    env: the environment of the second account (account2_env), None for the first."""
    try:
        p = subprocess.run([sys.executable, "-m", "kaggle", "quota"], capture_output=True, text=True, timeout=120,
                           env=env)
    except Exception:  # noqa: BLE001
        return None
    # the refreshAt column may be empty (Kaggle CLI 2.2.4): only used, remaining and total are required
    m = re.search(r"^\s*GPU\s+([\d.]+)\s*h\s+([\d.]+)\s*h\s+([\d.]+)\s*h\b", p.stdout or "", flags=re.M)
    return float(m.group(2)) if (p.returncode == 0 and m) else None


def open_t4_eval_sessions(ledger):
    """T4 sessions of kaggle_eval.py that were built and are not yet collected or abandoned (they may run)."""
    built, closed = {}, set()
    if os.path.isfile(ledger):
        for l in open(ledger, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("event") == "kaggle_eval_built" and r.get("mode") == "t4":
                built[r["session"]] = r
            elif r.get("event") in ("kaggle_eval_collected", "kaggle_eval_abandoned"):
                closed.add(r.get("session"))
    return sorted(s for s in built if s not in closed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", type=int)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--quota-h", type=float, default=None, help="remaining Kaggle GPU hours, read by hand")
    ap.add_argument("--no-quota-read", action="store_true", help="do not call `python -m kaggle quota`")
    ap.add_argument("--record-push", action="store_true", help="after a successful push: append its row")
    ap.add_argument("--account2-token-file", default=None,
                    help="the session runs under the second Kaggle account; FILE holds its access token (never opened)")
    ap.add_argument("--build-root", default=os.path.join(NB_DIR, "build"))
    ap.add_argument("--runs-root", default=RUNS)
    ap.add_argument("--ledger", default=EVAL_LEDGER)
    a = ap.parse_args()
    if os.path.basename(a.ledger) == "ledger.jsonl":
        refuse("E2 records go to orchestrator/eval_ledger.jsonl, never to ledger.jsonl")
    nb = literals(NB, ("SESSION", "QUOTA_H", "SESSIONS", "EXPECTED_H", "CORRELATED", "HARD_DEADLINE_H", "GRACE_S",
                       "REGISTERED"))
    check_registered_hashes(nb["REGISTERED"])
    if nb["CORRELATED"] is not True:
        refuse("CORRELATED must be True (coordinator decision Q1, all sessions)")
    for b in glob.glob(os.path.join(a.build_root, "session*", "e2_a0_kaggle.py")):
        if literals(b, ("CORRELATED",))["CORRELATED"] is not True:
            refuse("%s: CORRELATED differs from the template" % b)
    if PUSH_TIMEOUT_S / 3600.0 < nb["HARD_DEADLINE_H"] + nb["GRACE_S"] / 3600.0 + 0.5:
        refuse("push timeout %d s does not exceed the deadline + grace + 0.5 h" % PUSH_TIMEOUT_S)
    rows, reruns = plan(nb, None, a.runs_root)
    if a.plan or a.session is None:
        tot = 0.0
        for k, per, h in rows:
            tot += h
            print("session %d: gpu0 %.2f h, gpu1 %.2f h -> about %.2f session-h (quota needed before push: %.2f h)"
                  % (k, per[0], per[1], h, max(h * SAFETY, nb["HARD_DEADLINE_H"] + QUOTA_MARGIN_H)))
            for g in ("gpu0", "gpu1"):
                print("    %s: %s" % (g, ", ".join(nb["SESSIONS"][k][g]) or "-"))
        print("total about %.1f session-h (estimates; sessions 6-8 provisional); re-run entries: %s" % (tot, reruns))
        if a.session is None:
            return 0
    k = a.session
    if k not in nb["SESSIONS"]:
        refuse("no session %d in SESSIONS" % k)
    second = a.account2_token_file is not None
    event = ACCOUNT2_EVENT if second else "e2_a0_push"
    other_event = "e2_a0_push" if second else ACCOUNT2_EVENT
    recorded = [json.loads(l) for l in open(a.ledger, encoding="utf-8") if l.strip()] if os.path.isfile(a.ledger) else []
    if any(r.get("event") == other_event and int(r.get("session", -1)) == k for r in recorded):
        refuse("session %d has a push row of the %s account: a session runs under one account only"
               % (k, "first" if second else "second"))
    busy = [] if second else open_t4_eval_sessions(a.ledger)   # one GPU session at a time on the first account
    if busy:                                                   # (review 2026-12-07, M3); its T4 sessions do not
        refuse("a T4 evaluation session (orchestrator/tools/kaggle_eval.py) is built and not collected/abandoned: %s"
               % busy)                                         # use the second account's quota
    folder = os.path.join(a.build_root, "session%d" % k)
    row_file = os.path.join(a.build_root, "session%d.push_row.json" % k)     # outside the pushed folder
    if a.record_push:
        if not os.path.isfile(row_file):
            refuse("no %s: build the session first" % row_file)
        row = json.load(open(row_file, encoding="utf-8"))
        if row["script_sha256"] != sha256(os.path.join(folder, "e2_a0_kaggle.py")):
            refuse("the built script changed after its push row was written; rebuild")
        if row.get("event") != event:
            refuse("the built session is of the other account (its row says %r): give the same options as at the "
                   "build" % row.get("event"))
        if any(r.get("script_sha256") == row["script_sha256"] and r.get("event") in ("e2_a0_push", ACCOUNT2_EVENT)
               for r in recorded):
            refuse("this push is already recorded in %s" % a.ledger)
        row["recorded_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(a.ledger, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        print("appended to %s: %s" % (a.ledger, json.dumps(row, sort_keys=True)))
        return 0
    plan(nb, k, a.runs_root)                             # re-run rules for this session
    md = json.load(open(META, encoding="utf-8"))
    check_meta(md, 1)                                    # the template folder is session 1
    if nb["SESSION"] != 1 or nb["QUOTA_H"] is not None:
        refuse("the template e2_a0_kaggle.py must keep SESSION = 1 and QUOTA_H = None")
    need = max([r for r in rows if r[0] == k][0][2] * SAFETY, nb["HARD_DEADLINE_H"] + QUOTA_MARGIN_H)
    env2 = account2_env(a.account2_token_file) if second else None
    owner = account2_name(env2) if second else USER
    shown = ACCOUNT2_LABEL if second else USER
    q = a.quota_h if a.quota_h is not None else (None if a.no_quota_read else read_quota(env2))
    if q is not None and q < need:
        refuse("remaining Kaggle GPU quota %.2f h < %.2f h (max of 1.25 x expected and HARD_DEADLINE_H + 0.5)"
               % (q, need))
    os.makedirs(folder, exist_ok=True)
    src = open(NB, encoding="utf-8").read()
    new, n1 = re.subn(r"(?m)^SESSION = 1 ", "SESSION = %d " % k, src)
    new, n2 = re.subn(r"(?m)^QUOTA_H = None ", "QUOTA_H = %s " % (repr(round(q, 2)) if q is not None else "None"), new)
    if n1 != 1 or n2 != 1:
        refuse("the lines 'SESSION = 1 ' / 'QUOTA_H = None ' were not found exactly once in the template")
    with open(os.path.join(folder, "e2_a0_kaggle.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(new)
    md = dict(md, id="%s/ideaa-e2-a0-s%d" % (owner, k), title="IdeaA e2 a0 s%d" % k,
              dataset_sources=datasets_of(owner, second))
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(md))
    built = literals(os.path.join(folder, "e2_a0_kaggle.py"), ("SESSION", "QUOTA_H", "CORRELATED"))
    if built["SESSION"] != k or built["QUOTA_H"] != (round(q, 2) if q is not None else None) or not built["CORRELATED"]:
        refuse("built script does not carry SESSION = %d / QUOTA_H / CORRELATED" % k)
    check_meta(json.load(open(os.path.join(folder, "kernel-metadata.json"), encoding="utf-8")), k, owner, shown,
               second)
    h = [r for r in rows if r[0] == k][0][2]
    slug = "%s/ideaa-e2-a0-s%d" % (shown, k)
    script_sha = sha256(os.path.join(folder, "e2_a0_kaggle.py"))
    deadline = min(nb["HARD_DEADLINE_H"], q - 0.5) if q is not None else nb["HARD_DEADLINE_H"]
    row = {"event": event, "session": k, "kernel": slug, "private": True, "accelerator": "NvidiaTeslaT4",
           "venue": "kaggle-t4x2", "program": "eval_programs/e2_ler.py (frozen)", "program_sha256": E2_SHA256,
           "code_manifest_sha256": nb["REGISTERED"]["code_manifest_sha256"], "script_sha256": script_sha,
           "lists": nb["SESSIONS"][k], "correlated": True, "expected_session_h": round(h, 2),
           "quota_remaining_h_at_build": q, "deadline_h": deadline, "push_timeout_s": PUSH_TIMEOUT_S,
           "built_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if second:
        row["account"] = "second"
        row["datasets"] = datasets_of(ACCOUNT2_LABEL, True)
    with open(row_file, "w", encoding="utf-8", newline="\n") as f:
        json.dump(row, f, sort_keys=True)
    print("E2 role a0, session %d -- kernel %s (PRIVATE), script sha256 %s" % (k, slug, script_sha))
    print("lists: gpu0 = %s" % (", ".join(nb["SESSIONS"][k]["gpu0"]) or "-"))
    print("       gpu1 = %s" % (", ".join(nb["SESSIONS"][k]["gpu1"]) or "-"))
    print("expected about %.2f session-h; notebook deadline %.2f h (+%d s grace)" % (h, deadline, nb["GRACE_S"]))
    if q is None:
        print("!" * 100)
        print("!!! PRECONDITION NOT CHECKED: Kaggle quota could not be read. Run `python -m kaggle quota` and push ONLY")
        print("!!! if the remaining GPU hours are >= %.2f h; better: rebuild with --quota-h <remaining>." % need)
        print("!" * 100)
    else:
        print("quota remaining %.2f h >= required %.2f h: ok" % (q, need))
    print("no other Kaggle GPU session (study training or another E2 session) may be running or queued.")
    if second:
        print("SECOND ACCOUNT: push, status and download go through orchestrator/tools/account2.py (a0-push %d, "
              "a0-status %d, a0-collect %d); the commands below show what it runs, with the account's name replaced "
              "by %s and KAGGLE_API_TOKEN set to the token file's path." % (k, k, k, ACCOUNT2_LABEL))
    print()
    print("cd \"%s\"" % folder)
    print("python -m kaggle kernels push -p . --accelerator NvidiaTeslaT4 --timeout %d" % PUSH_TIMEOUT_S)
    print()
    print("after a successful push, record it (append-only %s):" % os.path.relpath(a.ledger, ROOT))
    print("python \"%s\" %d --record-push" % (os.path.abspath(__file__), k))
    print("row: %s" % json.dumps(row, sort_keys=True))
    print()
    print("check after 15 minutes:  python -m kaggle kernels status %s" % slug)
    part = os.path.join(a.runs_root, "session%d" % k, "attempt<n>.partial")
    print("when COMPLETE: download into a NEW side folder, rename it only when complete (do not open SEALED_DO_NOT_OPEN/):")
    print("python -m kaggle kernels output %s -p \"%s\"" % (slug, part))
    print("then, if the command exited 0 and e2a0_s%d/SESSION_MANIFEST.json and FILES.sha256 are present:" % k)
    print("Rename-Item \"%s\" \"attempt<n>\"" % part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
