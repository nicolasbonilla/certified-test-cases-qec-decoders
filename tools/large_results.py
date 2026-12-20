#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
large_results.py -- the six stored result files that are too large to keep as plain files in the Git
repository.  Standard library only; no network.

The files listed in results/LARGE_FILES.tsv (179 MB of JSON) are kept in the repository as ONE compressed
archive, results/LARGE_FILES.zip (5 MB), with the same paths inside.  As plain files they are ignored by Git
(.gitignore).  Without them, level 0 of verify/verify.py runs, passes, and says which checks it skipped;
after "unpack" it runs every check.

    python -I -B tools/large_results.py status              which of the files are here as plain files
    python -I -B tools/large_results.py unpack [archive]    put them in place from the archive (seconds)
    python -I -B tools/large_results.py pack [archive]      (the author) write the archive from the plain files

"unpack" checks the SHA-256 of every file against results/LARGE_FILES.tsv before writing it, and writes
nothing that is not listed there.  "pack" writes the members in the order of the list, with a fixed date, so
that the same files give the same archive.
"""
import hashlib
import os
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST = os.path.join(ROOT, "results", "LARGE_FILES.tsv")
ARCHIVE = os.path.join(ROOT, "results", "LARGE_FILES.zip")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def listed():
    rows = []
    with open(LIST, encoding="utf-8") as f:
        for line in f.read().splitlines()[1:]:
            if line.strip():
                rel, size, digest = line.split("\t")
                rows.append((rel, int(size), digest))
    return rows


def local(rel):
    return os.path.join(ROOT, *rel.split("/"))


def status():
    absent = 0
    for rel, size, digest in listed():
        if not os.path.isfile(local(rel)):
            print("absent   %s (%.1f MB)" % (rel, size / 1e6))
            absent += 1
        elif sha256_file(local(rel)) != digest:
            print("WRONG    %s: its SHA-256 is not the listed one" % rel)
            return 1
        else:
            print("present  %s (%.1f MB)" % (rel, size / 1e6))
    if absent:
        print("%d files absent: python -I -B tools/large_results.py unpack" % absent)
    return 1 if absent else 0


def unpack(archive):
    want = dict((rel, digest) for rel, _, digest in listed())
    done = 0
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        for rel in sorted(want):
            if rel not in names:
                print("not in the archive: %s" % rel)
                continue
            os.makedirs(os.path.dirname(local(rel)), exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(local(rel)), suffix=".part")
            with os.fdopen(fd, "wb") as out, z.open(rel) as src:
                shutil.copyfileobj(src, out, 1 << 20)
            if sha256_file(tmp) != want[rel]:
                os.remove(tmp)
                print("REFUSED  %s: the SHA-256 of the archived file is not the listed one" % rel)
                return 1
            os.replace(tmp, local(rel))
            print("written  %s" % rel)
            done += 1
    print("%d of %d files in place" % (done, len(want)))
    return 0 if done == len(want) else 1


def pack(archive):
    rows = listed()
    for rel, _, digest in rows:
        if not os.path.isfile(local(rel)) or sha256_file(local(rel)) != digest:
            print("cannot pack: %s is absent or is not the listed file" % rel)
            return 1
    with zipfile.ZipFile(archive, "w") as z:
        for rel, _, _ in rows:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(local(rel), "rb") as src, z.open(info, "w", force_zip64=True) as out:
                shutil.copyfileobj(src, out, 1 << 20)
            print("packed   %s" % rel)
    print("wrote %s (%.1f MB), SHA-256 %s" % (os.path.relpath(archive, ROOT).replace("\\", "/"),
                                             os.path.getsize(archive) / 1e6, sha256_file(archive)))
    return 0


def main(argv):
    command = argv[1] if len(argv) > 1 else ""
    archive = argv[2] if len(argv) > 2 else ARCHIVE
    if command == "status":
        return status()
    if command == "unpack":
        return unpack(archive)
    if command == "pack":
        return pack(archive)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
