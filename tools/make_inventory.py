#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_inventory.py -- writes docs/INVENTORY.md: one line for every program, rule or plan, stored run, figure source
and reference report of this deposit, taken from the files themselves (the first sentence of a program's own
description, the title of a plan and its SHA-256, the top-level content of a run folder).  Standard library only.

    python -I -B tools/make_inventory.py            # rewrite docs/INVENTORY.md
    python -I -B tools/make_inventory.py --check    # exit 1 if docs/INVENTORY.md is not what this would write

The hand-written guides (docs/MODULE_MAP.md, docs/RULES_AND_PLANS.md, results/README.md, docs/FIGURE_PROVENANCE.md)
explain the main items; this file is the complete list, so that nothing in the deposit is undocumented.  Run it
before tools/make_manifest.py (the manifest covers docs/INVENTORY.md).
"""
import ast
import hashlib
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "INVENTORY.md")
CODE_DIRS = [("src", "audit code as it ran"), ("src_pairs_d9", "code of the separate study of all pairs at d = 9"),
             ("vm", "the ordered steps of each session (shell)"), ("notebooks", "entry files of the hosted notebooks"),
             ("examples", "small programs: one test case step by step, a decoder on all of them"),
             ("tools", "tools of this deposit"), ("verify", "the verification script"), ("tests", "tests"),
             ("paper/data", "programs that write the paper's number files")]


def read(p):
    with io.open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def clean(s, n=260):
    s = " ".join(s.replace("|", "/").split())
    s = re.sub(r"^[\w./-]+\.(py|sh)\s+--\s+", "", s)             # "name.py -- text" -> "text"
    if len(s) > n:
        cut = s.rfind(". ", 0, n)
        s = s[:cut + 1] if cut > 80 else s[:n].rsplit(" ", 1)[0] + " ..."
    return s


def describe(path):
    """The file's own first words about itself."""
    txt = read(path)
    if path.endswith(".py"):
        try:
            d = ast.get_docstring(ast.parse(txt))
        except SyntaxError:
            d = None
        if d:
            return clean(d)
    lines = []
    for l in txt.splitlines()[:40]:
        s = l.strip()
        if s.startswith("#!") or set(s) <= set("#=- "):
            if lines:
                break
            continue
        if s.startswith("#"):
            lines.append(s.lstrip("#").strip())
        elif lines:
            break
    return clean(" ".join(lines)) if lines else "(the file carries no description of itself)"


def walk(folder, exts):
    base = os.path.join(ROOT, *folder.split("/"))
    out = []
    for r, ds, fs in os.walk(base):
        ds[:] = sorted(d for d in ds if d not in ("__pycache__", ".git", "reference_reports"))
        for f in sorted(fs):
            if f.endswith(exts):
                out.append(os.path.relpath(os.path.join(r, f), ROOT).replace(os.sep, "/"))
    return out


def size(n):
    return "%d B" % n if n < 1024 else ("%.1f kB" % (n / 1024.0) if n < 1 << 20 else "%.1f MB" % (n / float(1 << 20)))


def build():
    L = ["# Inventory of the deposit", "",
         "Written by `tools/make_inventory.py` from the files themselves; do not edit by hand. Each program is described "
         "by the first words of its own header, each rule or plan by its title and SHA-256, each stored run by what its "
         "folder holds. The guides `docs/MODULE_MAP.md`, `docs/RULES_AND_PLANS.md`, `results/README.md` and "
         "`docs/FIGURE_PROVENANCE.md` explain the main items; this is the complete list.", ""]
    # ---- programs
    L += ["## Programs", ""]
    for folder, what in CODE_DIRS:
        files = walk(folder, (".py", ".sh"))
        if not files:
            continue
        L += ["### `%s/` (%s; %d files)" % (folder, what, len(files)), "", "| file | its own description |", "|---|---|"]
        L += ["| `%s` | %s |" % (f, describe(os.path.join(ROOT, *f.split("/")))) for f in files]
        L.append("")
    # ---- rules and plans
    rd = os.path.join(ROOT, "rules")
    if os.path.isdir(rd):
        sums = {}
        sp = os.path.join(rd, "SHA256SUMS")
        if os.path.isfile(sp):
            for l in read(sp).splitlines():
                m = re.match(r"^([0-9a-f]{64})\s+\*?(\S+)$", l.strip())
                if m:
                    sums[m.group(2)] = m.group(1)
        files = sorted(f for f in os.listdir(rd) if f.endswith(".md"))
        L += ["## Rules and plans (`rules/`, %d files)" % len(files), "",
              "| file | title | SHA-256 of the file | in `rules/SHA256SUMS` |", "|---|---|---|---|"]
        for f in files:
            p = os.path.join(rd, f)
            title = next((l.strip().lstrip("#").strip() for l in read(p).splitlines() if l.strip()), "")
            h = sha256(p)
            L.append("| `rules/%s` | %s | `%s` | %s |" % (f, clean(title, 200), h, "same" if sums.get(f) == h else
                                                           ("DIFFERENT" if f in sums else "not listed")))
        L.append("")
    # ---- stored runs
    rr = os.path.join(ROOT, "results", "resultados")
    if os.path.isdir(rr):
        runs = sorted(os.listdir(rr))
        L += ["## Stored runs (`results/resultados/`, %d folders)" % len(runs), "",
              "| folder | files | size | top level |", "|---|---|---|---|"]
        for r in runs:
            n = tot = 0
            for a, _d, fs in os.walk(os.path.join(rr, r)):
                for f in fs:
                    n += 1
                    tot += os.path.getsize(os.path.join(a, f))
            top = sorted(os.listdir(os.path.join(rr, r)))
            L.append("| `%s` | %d | %s | %s |" % (r, n, size(tot), ", ".join("`%s`" % t for t in top[:8]) +
                                                  (" ..." if len(top) > 8 else "")))
        L.append("")
    # ---- figures
    pd = os.path.join(ROOT, "paper")
    main = os.path.join(pd, "main.tex")
    if os.path.isfile(main):
        supp = os.path.join(pd, "supplement_record.tex")
        used = []
        for u in re.findall(r"\\input\{(figs/[^}]+|tables/[^}]+)\}", read(main) + (read(supp) if os.path.isfile(supp) else "")):
            if u not in used:
                used.append(u)
        L += ["## Figure and table sources read by `paper/main.tex` or `paper/supplement_record.tex` (%d)" % len(used), "",
              "| source | its own first comment |", "|---|---|"]
        for u in used:
            p = os.path.join(pd, *(u if u.endswith(".tex") else u + ".tex").split("/"))
            if not os.path.isfile(p):
                L.append("| `paper/%s` | MISSING |" % u)
                continue
            com = [l.strip().lstrip("%").strip() for l in read(p).splitlines()[:12] if l.strip().startswith("%")]
            L.append("| `paper/%s.tex` | %s |" % (u[:-4] if u.endswith(".tex") else u, clean(" ".join(com), 240) or "(no comment)"))
        others = sorted(f for f in os.listdir(os.path.join(pd, "figs")) if f.endswith(".tex")
                        and "figs/" + f[:-4] not in used and "figs/" + f not in used) if os.path.isdir(os.path.join(pd, "figs")) else []
        if others:
            L += ["", "In `paper/figs/` and read by neither document: %s." % ", ".join("`%s`" % f for f in others)]
        L.append("")
    # ---- reference reports
    vr = os.path.join(ROOT, "verify", "reference_reports")
    if os.path.isdir(vr):
        files = sorted(f for f in os.listdir(vr) if f != "README.md")
        L += ["## Reference reports of the verification script (`verify/reference_reports/`, %d files)" % len(files), "",
              "| file | size |", "|---|---|"]
        L += ["| `%s` | %s |" % (f, size(os.path.getsize(os.path.join(vr, f)))) for f in files]
        L.append("")
    return "\n".join(L).rstrip() + "\n"


def main():
    text = build()
    if "--check" in sys.argv[1:]:
        same = os.path.isfile(OUT) and read(OUT) == text
        print("docs/INVENTORY.md is %s" % ("up to date" if same else "NOT what tools/make_inventory.py writes"))
        return 0 if same else 1
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("docs/INVENTORY.md written: %d lines" % text.count("\n"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
