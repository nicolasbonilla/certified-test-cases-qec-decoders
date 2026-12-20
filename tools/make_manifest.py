#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_manifest.py -- writes the three lists of digests of the deposit.  Standard library only.

    python -I -B tools/make_manifest.py

    rules/SHA256SUMS          the rules and the plans (computed from the files of rules/, never typed by hand)
    results/LARGE_FILES.tsv   the stored result files of LARGE_BYTES or more: path, bytes, SHA-256.  As plain
                              files they are NOT tracked by Git (.gitignore lists them); the repository holds
                              them compressed in results/LARGE_FILES.zip (tools/large_results.py)
    MANIFEST.sha256           every other file of the deposit

Run it after any change to the tree and before every commit; verify/verify.py --level 0 compares the tree
with these lists.  data/MANIFEST.sha256 is written by tools/build_data.py, not here.

A large file that is not on disk (a clone of the Git repository before "large_results.py unpack") keeps the
line it already has in results/LARGE_FILES.tsv: this script cannot recompute it and does not drop it.
If a large file changes, write the archive again (large_results.py pack) BEFORE running this script.
"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LARGE_BYTES = 10 * 1000 * 1000
SKIP_DIRS = (".git", "__pycache__", "reports", ".pytest_cache")
LARGE_LIST = "results/LARGE_FILES.tsv"
LARGE_HEADER = "path\tbytes\tsha256\n"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_files():
    out = []
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = sorted(d for d in dn if d not in SKIP_DIRS)
        for f in sorted(fn):
            out.append(os.path.relpath(os.path.join(dp, f), ROOT).replace("\\", "/"))
    return out


def read_large():
    """{path: (bytes, sha256)} of the list already written, if any."""
    rows = {}
    path = os.path.join(ROOT, *LARGE_LIST.split("/"))
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f.read().splitlines()[1:]:
                if line.strip():
                    rel, size, digest = line.split("\t")
                    rows[rel] = (int(size), digest)
    return rows


def write(rel, text):
    with open(os.path.join(ROOT, *rel.split("/")), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    files = tree_files()
    # 1. the rules and the plans
    rules = sorted(f for f in files if f.startswith("rules/") and f.endswith(".md"))
    order = sorted(rules, key=lambda f: (not f.endswith("REGLAS_DE_PARADA.md"), f))
    write("rules/SHA256SUMS", "".join("%s  %s\n" % (sha256_file(os.path.join(ROOT, *f.split("/"))), f[len("rules/"):])
                                      for f in order))
    # 2. the large result files
    large = read_large()
    for f in files:
        p = os.path.join(ROOT, *f.split("/"))
        if f.startswith("results/") and (f in large or os.path.getsize(p) >= LARGE_BYTES):
            large[f] = (os.path.getsize(p), sha256_file(p))
    write(LARGE_LIST, LARGE_HEADER + "".join("%s\t%d\t%s\n" % (f, large[f][0], large[f][1]) for f in sorted(large)))
    # 3. everything else
    files = tree_files()
    listed = [f for f in files if f not in large and f != "MANIFEST.sha256"]
    write("MANIFEST.sha256", "".join("%s  %s\n" % (sha256_file(os.path.join(ROOT, *f.split("/"))), f) for f in listed))
    here = [f for f in large if os.path.isfile(os.path.join(ROOT, *f.split("/")))]
    size = sum(os.path.getsize(os.path.join(ROOT, *f.split("/"))) for f in listed)
    print("rules/SHA256SUMS: %d files" % len(rules))
    print("%s: %d files, %.1f MB (%d of them on disk)" % (LARGE_LIST, len(large), sum(v[0] for v in large.values()) / 1e6, len(here)))
    print("MANIFEST.sha256: %d files, %.1f MB" % (len(listed), size / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
