#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_small_results.py -- gather the SMALL results of a session into one folder, apart from
the large outputs, so that only that folder has to be downloaded.

    python vm/collect_small_results.py --root LABEL=PATH [--root LABEL=PATH ...] --dest DIR

For every file under each root:
  * a text file of a result type (summaries, tables, logs, step stamps: .json .txt .csv .tsv
    .log .rc .md .sh .yaml .yml) no larger than --max-bytes is COPIED to DEST/LABEL/<same
    relative path>;
  * every other file (arrays .npy / .npz, shot files, circuit and error-model texts, caches,
    oversized text) is NOT copied: its path, size and SHA-256 are listed in
    DEST/LARGE_FILES_NOT_COPIED.tsv, so that the large outputs can be identified later.
It writes DEST/FILES_COPIED.tsv (SHA-256, bytes, path of every copied file) and
DEST/COLLECT_SUMMARY.json (counts and bytes per root).
--exclude PATTERN (repeatable; added 2026-11-19 for session 3, default none, so sessions 1 and 2 behave as
before): a file whose NAME matches the shell pattern (fnmatch) is not copied even when it is a small text
file; it is listed in LARGE_FILES_NOT_COPIED.tsv with its SHA-256 (session 3 uses it for its checkpoints;
what the verdicts rest on is also in its result files: since round 2 of the review, R2-D4, section 4 also
copies every translation's R4.3 and R4.4 summaries and the reasons of the translations that are not possible
into section4_results.json).
--exclude-path PATTERN (repeatable; added 2026-11-27 for the technical test of measurement G, default none, so every
earlier session behaves as before): a file whose path RELATIVE TO ITS ROOT matches the shell pattern is not copied
either; it is listed in the same way (G-T leaves out everything NVIDIA's code wrote, nvidia_k*/*, and the logs of
its dumps, logs/04c_*: they hold counts of logical errors by decoder, which the technical test does not report).

It only reads and copies: nothing is moved, changed or deleted.  Standard library only.
On Kaggle the entry file calls it at the end of the session; on another machine:
    python vm/collect_small_results.py --root session1=$HOME/ideaA_work/session1 \
        --root setup_logs=$HOME/ideaA_work/logs --dest $HOME/ideaA_results_small
Exit code: 0 = done; 2 = usage error.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import time

SMALL_SUFFIXES = (".json", ".txt", ".csv", ".tsv", ".log", ".rc", ".md", ".sh", ".yaml", ".yml")
SKIP_DIR_NAMES = ("__pycache__", ".git", "venv")
DEFAULT_MAX_BYTES = 5000000


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _inside(path, folder):
    path = os.path.abspath(path)
    folder = os.path.abspath(folder)
    return path == folder or path.startswith(folder + os.sep)


def collect(roots, dest, max_bytes=DEFAULT_MAX_BYTES, log=None, exclude=(), exclude_paths=()):
    """roots: list of (label, path).  exclude: shell patterns of file names never copied (listed instead).
    exclude_paths: shell patterns of paths relative to their root ('nvidia_k*/*'), never copied (listed instead).
    Returns the summary dict (also written to dest)."""
    exclude = tuple(exclude or ())
    exclude_paths = tuple(exclude_paths or ())
    t0 = time.time()
    os.makedirs(dest, exist_ok=True)
    copied, large, problems = [], [], []
    per_root = {}
    for label, root in roots:
        stats = {"path": os.path.abspath(root), "exists": os.path.isdir(root), "files_copied": 0, "bytes_copied": 0,
                 "files_not_copied": 0, "bytes_not_copied": 0}
        per_root[label] = stats
        if not stats["exists"]:
            continue
        for folder, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in SKIP_DIR_NAMES and not _inside(os.path.join(folder, d), dest))
            for name in sorted(filenames):
                src = os.path.join(folder, name)
                if _inside(src, dest) or os.path.islink(src) or not os.path.isfile(src):
                    continue
                rel = os.path.relpath(src, root).replace(os.sep, "/")
                shown = "%s/%s" % (label, rel)
                try:
                    size = os.path.getsize(src)
                    excluded = (any(fnmatch.fnmatch(name, pat) for pat in exclude)
                                or any(fnmatch.fnmatch(rel, pat) for pat in exclude_paths))
                    small = name.lower().endswith(SMALL_SUFFIXES) and size <= max_bytes and not excluded
                    digest = sha256_file(src)
                    if small:
                        target = os.path.join(dest, label, rel.replace("/", os.sep))
                        os.makedirs(os.path.dirname(target), exist_ok=True)
                        shutil.copyfile(src, target)
                        copied.append((digest, size, shown))
                        stats["files_copied"] += 1
                        stats["bytes_copied"] += size
                    else:
                        if excluded:
                            reason = "excluded by --exclude (kept with the large outputs)"
                        elif name.lower().endswith(SMALL_SUFFIXES):
                            reason = "text file larger than %d bytes" % (max_bytes,)
                        else:
                            reason = "not a small result type"
                        large.append((digest, size, shown, reason))
                        stats["files_not_copied"] += 1
                        stats["bytes_not_copied"] += size
                except OSError as exc:
                    problems.append("%s: %s" % (shown, exc))
        if log is not None:
            log("collected %s: %d small files copied (%d bytes), %d other files listed with their SHA-256 (%d bytes)"
                % (label, stats["files_copied"], stats["bytes_copied"], stats["files_not_copied"],
                   stats["bytes_not_copied"]))
    with open(os.path.join(dest, "FILES_COPIED.tsv"), "w", encoding="utf-8") as f:
        f.write("sha256\tbytes\tpath\n")
        for digest, size, shown in copied:
            f.write("%s\t%d\t%s\n" % (digest, size, shown))
    with open(os.path.join(dest, "LARGE_FILES_NOT_COPIED.tsv"), "w", encoding="utf-8") as f:
        f.write("sha256\tbytes\tpath\treason\n")
        for digest, size, shown, reason in large:
            f.write("%s\t%d\t%s\t%s\n" % (digest, size, shown, reason))
    summary = {
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "destination": os.path.abspath(dest), "max_bytes_of_a_copied_file": int(max_bytes),
        "copied_suffixes": list(SMALL_SUFFIXES), "excluded_patterns": list(exclude),
        "excluded_path_patterns": list(exclude_paths), "roots": per_root,
        "files_copied": len(copied), "bytes_copied": int(sum(s for _d, s, _p in copied)),
        "files_not_copied": len(large), "bytes_not_copied": int(sum(s for _d, s, _p, _r in large)),
        "problems": problems, "seconds": time.time() - t0,
        "note": "nothing was moved, changed or deleted; the files not copied stay where they were",
    }
    with open(os.path.join(dest, "COLLECT_SUMMARY.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Copy the small results of a session into one folder; list the rest.")
    ap.add_argument("--root", action="append", required=True, metavar="LABEL=PATH",
                    help="a folder to collect from, with the name of its sub-folder in the destination (repeatable)")
    ap.add_argument("--dest", required=True, help="the small results folder (created if needed)")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
                    help="largest text file that is copied (default %d)" % (DEFAULT_MAX_BYTES,))
    ap.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                    help="a file name pattern never copied, only listed (repeatable; default none)")
    ap.add_argument("--exclude-path", action="append", default=[], metavar="PATTERN",
                    help="a pattern of the path relative to its root never copied, only listed (repeatable; default "
                         "none; added 2026-11-27 for the technical test of measurement G)")
    args = ap.parse_args(argv)
    roots = []
    for item in args.root:
        if "=" not in item:
            print("ERROR: --root expects LABEL=PATH, got %r" % (item,))
            return 2
        label, path = item.split("=", 1)
        label = label.strip()
        if not label or "/" in label or os.sep in label or label in (".", ".."):
            print("ERROR: bad label in --root %r" % (item,))
            return 2
        roots.append((label, path))

    def say(text):
        print("[collect] " + text)
        sys.stdout.flush()

    summary = collect(roots, args.dest, max_bytes=args.max_bytes, log=say, exclude=args.exclude,
                      exclude_paths=args.exclude_path)
    say("small results in %s: %d files, %d bytes; %d other files (%d bytes) listed in LARGE_FILES_NOT_COPIED.tsv"
        % (summary["destination"], summary["files_copied"], summary["bytes_copied"], summary["files_not_copied"],
           summary["bytes_not_copied"]))
    for line in summary["problems"]:
        say("problem: " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
