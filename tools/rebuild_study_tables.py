#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
rebuild_study_tables.py -- writes the tables of the fine-tuning study again from the deposited files alone, and
compares them with the deposited tables.

    python -I -B tools/rebuild_study_tables.py ROOT SCRATCH [--keep]

ROOT is the folder that holds retraining/; SCRATCH a folder that does not exist yet (it is created and, without
--keep, removed at the end when every table is equal).  Nothing in ROOT is changed.

What it does
  1  lays the four parts of retraining/ over one folder, SCRATCH/work, at the paths the files had in the working
     folder: registered/ (the frozen evaluation programs), records/ (the ledgers), programs/ (the table program
     and its input for the table of deviations) and results/ (the evaluation outputs, inputs.json, the record of
     when the results were opened), and the log of deviations at osf_registration/.  A path that two parts hold
     with different bytes is reported (gcp_kit/prices.json: the registered copy and the one in use later).
  2  sets the deposited tables and numbers aside (SCRATCH/deposited)
  3  runs programs/paper/retraining/make_retraining_tables.py there, which reads inputs.json and writes
     paper/retraining/tables/*.tex and paper/retraining/data/numbers.json
  4  runs the two programs of the exploratory analyses in the same way (eval_programs_extra/
     explore_after_unblinding.py, which reads the outputs per shot, then paper/retraining/make_explore_tables.py)
  5  compares every rebuilt file with the deposited one.  Left out of the comparison: the comment line of a table
     that gives the time of writing, the entries of a JSON file that are times of writing, and the folder in
     which the files lie (the deposit writes it <working folder>).

Exit code 0 when every file is equal, 1 otherwise.  The run needs the packages of requirements-verify.txt and
about ten minutes on a laptop; no graphics card.
"""
from __future__ import annotations

import filecmp
import json
import os
import re
import shutil
import subprocess
import sys

PART = "retraining"
LAYERS = ("registered", "records", "programs", "results")
GENERATOR = "paper/retraining/make_retraining_tables.py"
EXPLORE_PROGRAM = "eval_programs_extra/explore_after_unblinding.py"
EXPLORE_TABLES = "paper/retraining/make_explore_tables.py"
EXPLORE_JSON = "runs/explore/explore_after_unblinding.json"
TABLES = "paper/retraining/tables"
DATA = "paper/retraining/data"
REGISTRATION_DOCS = ("DEVIATIONS_LOG.md", "ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md")
RX_TIME = re.compile(r"written \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC")


def lay(root, work):
    """Copies the four parts over work/.  Returns (files copied, [paths held twice with different bytes])."""
    n, clash = 0, []
    for layer in LAYERS:
        top = os.path.join(root, PART, layer)
        if not os.path.isdir(top):
            continue
        for dp, _dn, fn in os.walk(top):
            for f in fn:
                src = os.path.join(dp, f)
                rel = os.path.relpath(src, top)
                dst = os.path.join(work, rel)
                if os.path.exists(dst):
                    if not filecmp.cmp(src, dst, shallow=False):
                        clash.append(rel.replace(os.sep, "/"))
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
                n += 1
    for name in REGISTRATION_DOCS:          # the table of deviations is written from the log
        src = os.path.join(root, PART, "registration", name)
        dst = os.path.join(work, "osf_registration", name)
        if os.path.isfile(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            n += 1
    return n, clash


def table_text(path):
    """A table without the comment lines that give a time of writing."""
    with open(path, encoding="utf-8") as f:
        return "".join(ln for ln in f if not (ln.startswith("%") and RX_TIME.search(ln)))


def plain(x, work):
    """A JSON value without the entries that are times of writing, the folder of the files written
    <working folder> and both kinds of path separator written alike."""
    if isinstance(x, dict):
        return {k: plain(v, work) for k, v in x.items()
                if not re.search(r"(?i)written|generated|time_utc|created", k)}
    if isinstance(x, list):
        return [plain(v, work) for v in x]
    if isinstance(x, str):
        y = x.replace("\\", "/")
        w = work.replace("\\", "/")
        if y.lower().startswith(w.lower()):
            y = "<working folder>" + y[len(w):]
        return y if (y != x or "<working folder>" in x) else x
    return x


def same(a, b, work):
    if filecmp.cmp(a, b, shallow=False):
        return True
    if a.endswith(".tex"):
        return table_text(a) == table_text(b)
    if a.endswith(".json"):
        with open(a, encoding="utf-8") as fa, open(b, encoding="utf-8") as fb:
            return plain(json.load(fa), work) == plain(json.load(fb), work)
    return False


def compare(old, new, work):
    """[(file, verdict)] over the files of two folders."""
    out = []
    names = sorted(set(os.listdir(old)) | set(os.listdir(new)))
    for n in names:
        a, b = os.path.join(old, n), os.path.join(new, n)
        if not os.path.isfile(a):
            out.append((n, "only rebuilt"))
        elif not os.path.isfile(b):
            out.append((n, "only deposited"))
        else:
            out.append((n, "equal" if same(a, b, work) else "DIFFERENT"))
    return out


def run(args, work, log):
    p = subprocess.run([sys.executable, "-B"] + args, cwd=work, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    with open(log, "a", encoding="utf-8") as f:
        f.write("=== %s\n%s\n--- stderr ---\n%s\n" % (" ".join(args), p.stdout or "", p.stderr or ""))
    return p.returncode


def main(argv):
    keep = "--keep" in argv
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) != 2 or any(a.startswith("--") and a != "--keep" for a in argv):
        print(__doc__)
        return 2
    root, scratch = os.path.abspath(pos[0]), os.path.abspath(pos[1])
    if not os.path.isdir(os.path.join(root, PART)):
        print("STOPPED: %s holds no %s/" % (root, PART))
        return 2
    if os.path.exists(scratch):
        print("STOPPED: %s exists already (nothing is ever overwritten)" % scratch)
        return 2
    work = os.path.join(scratch, "work")
    n, clash = lay(root, work)
    print("laid %d files over %s" % (n, work))
    for c in clash:
        print("  NOTE: two parts hold %s with different bytes (the first one was kept)" % c)
    kept = os.path.join(scratch, "deposited")
    for rel in (TABLES, DATA):
        src = os.path.join(work, *rel.split("/"))
        if not os.path.isdir(src):
            print("STOPPED: the deposit holds no %s" % rel)
            return 2
        dst = os.path.join(kept, os.path.basename(rel))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        os.makedirs(src)
    log = os.path.join(scratch, "programs_output.txt")
    rc = run([GENERATOR], work, log)
    print("the table program ended with exit code %d (its output: %s)" % (rc, log))
    if rc != 0:
        print("STOPPED: the table program did not end normally")
        return 1
    bad = 0
    old_json = os.path.join(work, *EXPLORE_JSON.split("/"))
    if os.path.isfile(old_json) and os.path.isfile(os.path.join(work, *EXPLORE_PROGRAM.split("/"))):
        kept_json = os.path.join(kept, os.path.basename(EXPLORE_JSON))
        shutil.move(old_json, kept_json)
        with open(os.path.join(work, "paper", "retraining", "inputs.json"), encoding="utf-8") as f:
            e2_dir = json.load(f)["e2_dir"]
        rc = run([EXPLORE_PROGRAM, "--dir", e2_dir, "--dir", "runs/e2_model/results", "--eval-ledger",
                  "orchestrator/eval_ledger.jsonl", "--out", EXPLORE_JSON], work, log)
        rc = rc or run([EXPLORE_TABLES], work, log)
        print("the two programs of the exploratory analyses ended with exit code %d" % rc)
        if rc != 0:
            print("STOPPED: a program of the exploratory analyses did not end normally")
            return 1
        ok = same(kept_json, old_json, work)
        bad += not ok
        print("%s: %s" % (EXPLORE_JSON, "equal" if ok else "DIFFERENT"))
    for rel in (TABLES, DATA):
        res = compare(os.path.join(kept, os.path.basename(rel)), os.path.join(work, *rel.split("/")), work)
        eq = sum(1 for _n, v in res if v == "equal")
        print("%s: %d files, %d equal" % (rel, len(res), eq))
        for name, v in res:
            if v != "equal":
                bad += 1
                print("  %s: %s" % (name, v))
    if bad:
        print("TABLES: %d file(s) differ; the folder %s is kept" % (bad, scratch))
        return 1
    print("TABLES: PASS (every table and numbers.json rebuilt from the deposited files equal the deposited ones)")
    if not keep:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
