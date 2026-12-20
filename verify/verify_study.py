#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_study.py -- checks the part of the deposit that holds the registered fine-tuning study (retraining/) against
its registration.  It needs Python only and reads nothing outside the deposit.

    python -I -B verify/verify_study.py [ROOT] [--audit DIR] [--account-name NAME]

ROOT is the folder that holds retraining/ (default: the folder above verify/); DIR the folder that holds the audit
part, for the registered files that the audit part already holds (default: ROOT).

  1  retraining/registration/MANIFEST.sha256 has the SHA-256 that the registration (https://osf.io/r4m7a/) names
  2  every file named by that manifest, its four group listings expanded, has one row in
     retraining/REGISTERED_FILES.tsv with the registered digest, and no row names any other file
  3  every such file is in the deposit with the digest of its row; where the row says "identical" that digest is the
     registered one
  4  the files that a rule changed (the author's Kaggle account written KAGGLE_ACCOUNT, rule K1; another Kaggle
     account written OTHER_KAGGLE_ACCOUNT, rule K2; paths of the
     author's machine written <working folder> or <home>, rule L1; an e-mail address in a record written
     <e-mail address>, rule M1) are listed in retraining/FILTERED_FILES.tsv with the digest of the stored file,
     which for a registered file is the registered digest
  5  with --account-name NAME: the registered files changed by rule K1 alone are the registered files again, byte
     for byte, once the name is written back (the name is used in memory only)
  6  no weight file is in retraining/, and no file listed in retraining/NOT_DEPOSITED.tsv

Exit code 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys

REGISTERED_MANIFEST_SHA256 = "71e5e39eea67de72cd8df60b49c1c6f8b55be8f2d47f9924d6ca4c0f6e001508"
PART = "retraining"
TOKEN = b"KAGGLE_ACCOUNT"
WEIGHT_EXT = {".pt", ".pth", ".safetensors", ".ckpt", ".onnx", ".bin", ".engine"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def listing(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            m = re.match(r"^([0-9a-f]{64})  (.+?)(  \[group: \d+ files\])?$", line)
            if m:
                rows.append((m.group(1), m.group(2), bool(m.group(3))))
    return rows


def table(path):
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    return [line.split("\t") for line in lines[1:] if line]


def main(argv):
    name = argv[argv.index("--account-name") + 1] if "--account-name" in argv else None
    audit = argv[argv.index("--audit") + 1] if "--audit" in argv else None
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in
                                                                        ("--account-name", "--audit"))]
    root = os.path.abspath(pos[0]) if pos else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    audit = os.path.abspath(audit) if audit else root
    top = os.path.join(root, PART)
    results = []

    def check(ok, text, detail=""):
        results.append(bool(ok))
        print("%s  %s%s" % ("PASS" if ok else "FAIL", text, ("  [" + detail + "]") if detail and not ok else ""))

    def place_path(place):
        base = root if place.startswith(PART + "/") else audit
        return os.path.join(base, *place.split("/"))

    man = os.path.join(top, "registration", "MANIFEST.sha256")
    check(os.path.isfile(man) and sha(man) == REGISTERED_MANIFEST_SHA256,
          "the manifest of the registration has the registered SHA-256")
    rows = {r[0]: r for r in table(os.path.join(top, "REGISTERED_FILES.tsv"))}
    entries = {}
    for dig, path, group in listing(man):
        entries[path] = dig
    for dig, path, group in listing(man):
        if group and path in rows:
            for d2, p2, _g in listing(place_path(rows[path][1])):
                entries.setdefault(p2, d2)
    missing = [p for p in entries if p not in rows]
    wrong = [p for p in entries if p in rows and rows[p][2] != entries[p]]
    extra = [p for p in rows if p not in entries]
    check(not (missing or wrong or extra), "the %d registered files each have one row with the registered digest, and "
          "no row names another file" % len(entries),
          "%d without a row, %d with another digest, %d rows of other files" % (len(missing), len(wrong), len(extra)))
    absent, differ, not_identical = [], [], []
    for p, r in rows.items():
        full = place_path(r[1])
        if not os.path.isfile(full):
            absent.append(p)
        elif sha(full) != r[3]:
            differ.append(p)
        elif r[4] == "identical" and r[3] != r[2]:
            not_identical.append(p)
    check(not (absent or differ or not_identical), "every registered file is in the deposit with the digest of its "
          "row (%d identical to the registered file, %d changed by a rule)"
          % (sum(1 for r in rows.values() if r[4] == "identical"), sum(1 for r in rows.values() if r[4] != "identical")),
          "%d absent, %d with another digest, %d said identical and are not: %s"
          % (len(absent), len(differ), len(not_identical), ", ".join((absent + differ + not_identical)[:4])))
    filtered = {r[0]: r for r in table(os.path.join(top, "FILTERED_FILES.tsv"))}
    bad = [p for p, r in filtered.items() if not os.path.isfile(place_path(p)) or sha(place_path(p)) != r[2]]
    unlisted = [p for p, r in rows.items() if r[4] != "identical" and r[1].startswith(PART + "/")
                and (r[1] not in filtered or filtered[r[1]][1] != r[2])]
    check(not (bad or unlisted), "the %d files changed by a rule are listed with the digest of the stored file, "
          "which for a registered file is the registered digest" % len(filtered),
          "%d rows do not match their file, %d registered files not listed so: %s"
          % (len(bad), len(unlisted), ", ".join((bad + unlisted)[:4])))
    k1 = [r for r in rows.values() if r[4] == "K1"]
    if name:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", name) or len(name) != len(TOKEN):
            check(False, "--account-name: the name given can be the one that was replaced")
        else:
            back = [r[0] for r in k1
                    if hashlib.sha256(read_bytes(place_path(r[1])).replace(TOKEN, name.encode("ascii"))).hexdigest()
                    != r[2]]
            check(not back, "the %d registered files changed by rule K1 alone are the registered files again, byte "
                  "for byte, with the name written back" % len(k1), "%d are not: %s" % (len(back), ", ".join(back[:4])))
    else:
        print("INFO  %d registered files were changed by rule K1 alone; with --account-name NAME they are compared "
              "with the registration byte for byte" % len(k1))
    weights = [os.path.join(dp, f) for dp, _dn, fn in os.walk(top) for f in fn
               if os.path.splitext(f)[1].lower() in WEIGHT_EXT]
    listed = [r[0] for r in table(os.path.join(top, "NOT_DEPOSITED.tsv"))
              if os.path.isfile(os.path.join(top, "records", *r[0].split("/")))
              or os.path.isfile(os.path.join(top, "results", *r[0].split("/")))]
    check(not (weights or listed), "no weight file is in retraining/", "%d found" % (len(weights) + len(listed)))
    print("STUDY PART: %s (%d checks passed, %d failed)" % ("PASS" if all(results) else "FAIL",
                                                           sum(results), len(results) - sum(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
