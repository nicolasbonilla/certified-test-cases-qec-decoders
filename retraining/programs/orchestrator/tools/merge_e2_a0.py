#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_e2_a0.py -- merges the downloaded outputs of the E2 role-a0 sessions (kaggle/notebook_e2_a0) into ONE sealed
folder in the layout the frozen programs expect:

  <out>/PROVENANCE.json                                  unsealed: which session, program, GPU built each list; hashes
  <out>/SEALED_DO_NOT_OPEN/lists.json                    all lists (= --lists of e2_ler.py --role model / e2_ler_fast.py)
  <out>/SEALED_DO_NOT_OPEN/A0__<list>.npz                (= --a0-dir of e2_ler_fast.py; e2_dir of hypotheses.py)
  <out>/SEALED_DO_NOT_OPEN/per_list/<list>__{summary_A0.json,e2_stdout.txt,lists.json,timing.json}

BLIND: the sealed files are only copied, hash-checked and (lists.json) merged; per-list times stay sealed; it prints
only counts, list keys and SHA-256 values.  It appends one 'e2_a0_merged' row to orchestrator/eval_ledger.jsonl.

  python orchestrator/tools/merge_e2_a0.py --out runs/e2_a0/merged runs/e2_a0/session1/attempt1 runs/e2_a0/session2/attempt1 ...
  [--require-all]   refuse unless every registered list of e2_ler.POINTS is present (use for the final merge)

Refuses: a session folder still named *.partial; a session whose code package, program, correlated flag (must be
true) or pinned versions (stim 1.16.0, PyMatching 2.4.0) differ; a list whose manifest lacks any of lists.json,
A0__<list>.npz, summary_A0.json, e2_stdout.txt or whose files differ from their manifest SHA-256; a list ok in two
sessions; a non-empty output folder.  Only lists with status "ok" are taken.  Standard library only.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from push_e2_a0 import EVAL_LEDGER, registered_keys  # noqa: E402  (also checks the local e2_ler.py hash)

CODE_MANIFEST = "0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d"
E2_SHA256 = "f21a8d93d0fa9b99d965af925592f1581af56fc853388e244e0ad28069054be3"
PINS = {"stim": "1.16.0", "pymatching": "2.4.0"}
SEALED = "SEALED_DO_NOT_OPEN"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def refuse(msg):
    print("REFUSED: " + msg)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="downloaded session folders (each holds e2a0_s<k>/SESSION_MANIFEST.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--ledger", default=EVAL_LEDGER)
    a = ap.parse_args()
    if os.path.basename(a.ledger) == "ledger.jsonl":
        refuse("E2 records go to orchestrator/eval_ledger.jsonl, never to ledger.jsonl")
    reg = registered_keys()
    if os.path.exists(a.out) and os.listdir(a.out):
        refuse("output folder is not empty")
    found, prov, flags = {}, {}, set()
    for sd in a.sessions:
        if os.path.normpath(sd).endswith(".partial"):
            refuse("%s is an incomplete download (*.partial)" % sd)
        mans = [os.path.join(r, "SESSION_MANIFEST.json") for r, _d, fs in os.walk(sd) if "SESSION_MANIFEST.json" in fs]
        if len(mans) != 1:
            refuse("%s: expected one SESSION_MANIFEST.json, found %d" % (sd, len(mans)))
        res = os.path.dirname(mans[0])
        M = json.load(open(mans[0], encoding="utf-8"))
        if M.get("code_manifest_sha256") != CODE_MANIFEST:
            refuse("%s: code package is not the registered one" % sd)
        if (M.get("program_sha256") or {}).get("audit/eval_programs/e2_ler.py") != E2_SHA256:
            refuse("%s: program is not the registered e2_ler.py" % sd)
        if M.get("correlated") is not True:
            refuse("%s: correlated flag is not true" % sd)
        ver = M.get("versions") or {}
        if any(ver.get(k) != v for k, v in PINS.items()):
            refuse("%s: pinned versions differ (%s)" % (sd, {k: ver.get(k) for k in PINS}))
        flags.add((M.get("correlated"), tuple(ver.get(k) for k in sorted(PINS))))
        for key, rec in sorted(M.get("lists", {}).items()):
            if rec.get("status") != "ok":
                continue
            if key in found:
                refuse("list %s is ok in two sessions (%s and %s)" % (key, found[key], res))
            if key not in reg:
                refuse("list %s is not registered" % key)
            fh = rec.get("files_sha256", {})
            for fn in ("lists.json", "A0__%s.npz" % key, "summary_A0.json", "e2_stdout.txt"):
                if "%s/%s/%s" % (SEALED, key, fn) not in fh:
                    refuse("%s: %s is not in the session manifest" % (key, fn))
            for rel, h in fh.items():
                if sha256(os.path.join(res, *rel.split("/"))) != h:
                    refuse("%s: %s differs from its session manifest" % (sd, rel))
            found[key] = res
            prov[key] = {"session": M.get("session"), "session_folder": os.path.abspath(res),
                         "process": rec.get("process"), "gpu": rec.get("gpu"), "program": rec.get("program"),
                         "program_sha256": rec.get("program_sha256"), "code_manifest_sha256": rec.get("code_manifest_sha256"),
                         "venue": M.get("venue"), "args": rec.get("args"), "source_files_sha256": fh,
                         "versions": ver, "correlated": M.get("correlated")}      # no per-list times (sealed)
    if len(flags) > 1:
        refuse("sessions differ in correlated flag or pinned versions")
    missing = [k for k in reg if k not in found]
    if a.require_all and missing:
        refuse("missing registered lists: %s" % missing)
    sealed = os.path.join(a.out, SEALED)
    os.makedirs(os.path.join(sealed, "per_list"), exist_ok=True)
    merged = {"lists": {}, "chunk": 65536}
    for key in sorted(found):
        src = os.path.join(found[key], SEALED, key)
        L = json.load(open(os.path.join(src, "lists.json"), encoding="utf-8"))
        if int(L.get("chunk", 0)) != 65536 or "TEST_ONLY_scale" in L or sorted(L["lists"]) != [key]:
            refuse("%s: lists.json is not a registered single-list file" % key)
        merged["lists"][key] = L["lists"][key]
        shutil.copyfile(os.path.join(src, "A0__%s.npz" % key), os.path.join(sealed, "A0__%s.npz" % key))
        for fn in ("summary_A0.json", "e2_stdout.txt", "lists.json", "timing.json"):
            if os.path.isfile(os.path.join(src, fn)):
                shutil.copyfile(os.path.join(src, fn), os.path.join(sealed, "per_list", "%s__%s" % (key, fn)))
    with open(os.path.join(sealed, "lists.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=1)
    outs = {}
    for r, _d, fs in os.walk(a.out):
        for fn in sorted(fs):
            p = os.path.join(r, fn)
            outs[os.path.relpath(p, a.out).replace(os.sep, "/")] = sha256(p)
    with open(os.path.join(a.out, "PROVENANCE.json"), "w", encoding="utf-8") as f:
        json.dump({"what": "E2 role a0 outputs merged from Kaggle T4 sessions (frozen e2_ler.py)", "lists": prov,
                   "output_files_sha256": outs, "missing_registered_lists": missing}, f, indent=1, sort_keys=True)
    row = {"event": "e2_a0_merged", "time_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "out": os.path.abspath(a.out), "sessions": [os.path.abspath(s) for s in a.sessions],
           "lists_merged": sorted(found), "missing_registered_lists": missing, "require_all": a.require_all,
           "lists_json_sha256": outs["%s/lists.json" % SEALED],
           "provenance_sha256": sha256(os.path.join(a.out, "PROVENANCE.json"))}
    with open(a.ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    print("merged %d list(s) into %s; missing registered lists: %d %s" % (len(found), a.out, len(missing), missing))
    print("%s/lists.json sha256 %s; row appended to %s" % (SEALED, outs["%s/lists.json" % SEALED], a.ledger))
    return 0


if __name__ == "__main__":
    sys.exit(main())
