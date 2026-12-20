#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_make_retraining_tables.py -- synthetic end-to-end test of make_retraining_tables.py.  Reads no result of the
study: everything it evaluates is fabricated by the generator's --synthetic mode under paper/retraining/synthetic/.
About 15-20 s on the author's PC (the frozen hypotheses.py loads every synthetic shot list from disk).

Checks
  1. the frozen eval_programs/hypotheses.py and stats.py have their registered SHA-256 (else the generator refuses);
  2. without orchestrator/UNBLINDED.txt the real mode refuses and writes no table and no numbers file;
  3. the input guards: a real run refuses synthetic inputs, a synthetic run refuses inputs not flagged SYNTHETIC;
  4. three synthetic scenarios give the outcomes the frozen code must give (as eval_programs/test_hypotheses_synthetic.py):
       effect -> R1, identity (A3 = A2 = A0) -> R1' (H1 not testable), collapse (A3 outputs nothing) -> R5;
  5. every output of a synthetic run is labelled SYNTHETIC (tables, numbers.tex values, numbers.json, CSV, and the
     frozen program's own output files) and lies under paper/retraining/synthetic/;
  6. the effect scenario writes every registered table, and every \\RT{key} used in retraining_section.tex is filled;
  7. the H1 numbers in numbers.json equal a direct call of the frozen hypotheses.h1_test on the same synthetic E1 files;
  8. --deviations-only writes one item per entry of osf_registration/DEVIATIONS_LOG.md.
Usage: python -B paper/retraining/test_make_retraining_tables.py
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GEN = os.path.join(HERE, "make_retraining_tables.py")
SYN = os.path.join(HERE, "synthetic")
TABLES = ["tab_rt_runs", "tab_rt_h1", "tab_rt_h2", "tab_rt_guards", "tab_rt_e1", "tab_rt_e2", "tab_rt_secondary",
          "tab_rt_dge11", "tab_rt_e3", "tab_rt_e3b", "tab_rt_variants", "tab_rt_crossvenue"]
# \RT keys of the section that only a real run can fill (none at present: the effect scenario fills all of them)
ALLOWED_UNFILLED = set()

FAIL = []


def check(cond, what):
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        FAIL.append(what)


def run(*args):
    return subprocess.run([sys.executable, "-B", GEN] + list(args), cwd=ROOT, capture_output=True, text=True)


def main():
    t0 = time.time()
    sys.path.insert(0, HERE)
    import make_retraining_tables as M

    # 1. frozen code
    H, ST = M.load_frozen()
    check(True, "frozen hypotheses.py and stats.py have the registered SHA-256")

    # 2. real mode refuses before unblinding
    if os.path.exists(M.UNBLINDED):
        print("SKIP real-mode refusal: orchestrator/UNBLINDED.txt exists (after unblinding)")
    else:
        before = set(os.listdir(HERE))
        r = run()
        check(r.returncode != 0 and "REFUSED" in (r.stderr + r.stdout), "real mode refuses without UNBLINDED.txt")
        check(set(os.listdir(HERE)) == before and not os.path.exists(os.path.join(HERE, "tables"))
              and not os.path.exists(os.path.join(HERE, "data", "numbers.json")),
              "real mode wrote no table and no numbers file")

    # 4. scenarios
    expect = {"effect": "R1", "identity": "R1'", "collapse": "R5"}
    for sc, code in expect.items():
        r = run("--synthetic", "--scenario", sc)
        check(r.returncode == 0, "synthetic %s runs (rc %d) %s" % (sc, r.returncode, r.stderr[-300:]))
        m = re.search(r"outcome (\S+);", r.stdout)
        check(bool(m) and m.group(1) == code, "synthetic %s: outcome %s (expected %s)" % (sc, m and m.group(1), code))

    # 3. input guards (direct calls: they only read the inputs file and paths)
    ip = os.path.join(SYN, "effect", "inputs.json")
    try:
        M.Inputs(ip, False)
        check(False, "a real run refuses synthetic inputs")
    except SystemExit as e:
        check("REFUSED" in str(e), "a real run refuses synthetic inputs")
    bad = os.path.join(SYN, "effect", "inputs_not_flagged.json")
    d = json.load(open(ip, encoding="utf-8"))
    d["SYNTHETIC"] = False
    json.dump(d, open(bad, "w", encoding="utf-8"))
    try:
        M.Inputs(bad, True)
        check(False, "a synthetic run refuses inputs not flagged SYNTHETIC")
    except SystemExit as e:
        check("REFUSED" in str(e), "a synthetic run refuses inputs not flagged SYNTHETIC")
    os.remove(bad)

    # 5. labels and location
    for sc in expect:
        base = os.path.join(SYN, sc)
        unlabelled = []
        for sub in ("tables", "data"):
            for fn in os.listdir(os.path.join(base, sub)):
                txt = open(os.path.join(base, sub, fn), encoding="utf-8").read()
                if "SYNTHETIC" not in txt[:300]:
                    unlabelled.append(fn)
                if fn.endswith(".tex") and sub == "tables" and "[SYNTHETIC DATA, NOT RESULTS]" not in txt:
                    unlabelled.append(fn + " (caption)")
        check(not unlabelled, "%s: every output labelled SYNTHETIC %s" % (sc, unlabelled or ""))
        nt = open(os.path.join(base, "data", "numbers.tex"), encoding="utf-8").read()
        vals = re.findall(r"\\csname RT@[^\\]+\\endcsname\{(.*)\}$", nt, flags=re.M)
        check(vals and all(v.startswith(r"\RTsynmark{}") for v in vals),
              "%s: every numbers.tex value carries the SYNTH mark (%d values)" % (sc, len(vals)))
        nj = json.load(open(os.path.join(base, "data", "numbers.json"), encoding="utf-8"))
        check(nj.get("SYNTHETIC") is True, "%s: numbers.json flagged SYNTHETIC" % sc)
    check(not os.path.exists(os.path.join(HERE, "tables")) or os.path.exists(M.UNBLINDED),
          "synthetic runs wrote nothing outside paper/retraining/synthetic/ (no paper/retraining/tables)")

    # 6. tables and section keys
    eff = os.path.join(SYN, "effect")
    missing = [t for t in TABLES if not os.path.exists(os.path.join(eff, "tables", t + ".tex"))]
    check(not missing, "effect: every registered table written %s" % (missing or ""))
    sec = open(os.path.join(HERE, "retraining_section.tex"), encoding="utf-8").read()
    used = set(re.findall(r"\\RT\{([^}]+)\}", "\n".join(l for l in sec.splitlines() if not l.lstrip().startswith("%"))))
    nt = open(os.path.join(eff, "data", "numbers.tex"), encoding="utf-8").read()
    have = set(re.findall(r"\\csname RT@([^\\]+)\\endcsname", nt))
    unfilled = sorted(used - have - ALLOWED_UNFILLED)
    check(not unfilled, "every \\RT key of retraining_section.tex is written by the generator %s" % (unfilled or ""))
    tabs_used = set(re.findall(r"\\RTtable\{([^}]+)\}", sec))
    both = set(TABLES) | {"tab_rt_explore_w", "tab_rt_explore_l2sp"}         # the last two: make_explore_tables.py
    check(tabs_used == both, "the section inputs exactly the generated tables %s" % (sorted(tabs_used ^ both) or ""))

    # 7. independent recomputation of H1 through the frozen function
    inp = json.load(open(os.path.join(eff, "inputs.json"), encoding="utf-8"))
    e1 = {lab: json.load(open(os.path.join(ROOT, p), encoding="utf-8")) for lab, p in inp["e1"].items()
          if re.match(r"^A[23]_\d{4}$", lab)}
    h1 = H.h1_test(e1, {s: "A2_%d" % s for s in M.SEEDS}, {s: "A3_%d" % s for s in M.SEEDS})
    nj = json.load(open(os.path.join(eff, "data", "numbers.json"), encoding="utf-8"))["numbers"]["H1"]
    check(abs(h1["p"] - nj["p"]) < 1e-15 and h1["non_tied"] == nj["non_tied"]
          and abs(h1["mean_delta"] - nj["mean_delta"]) < 1e-15, "H1 in numbers.json equals hypotheses.h1_test")

    # 8. deviations
    r = run("--deviations-only")
    log = open(M.DEV_LOG, encoding="utf-8").read()
    n_entries = len(re.findall(r"^## \d{4}-\d{2}-\d{2}", log, flags=re.M))
    dv = open(os.path.join(HERE, "deviations.tex"), encoding="utf-8").read()
    tb = open(os.path.join(HERE, "deviations_table.tex"), encoding="utf-8").read()
    body = "\n".join(x.split(r"\end{tabular}", 1)[0] for x in tb.split(r"\hline")[1:])     # every part of the table
    entries, _sha = M.parse_deviations(M.DEV_LOG)
    rows = json.load(open(M.DEV_ROWS, encoding="utf-8"))["rows"]
    n_table = sum(1 for x in rows if x.get("table") is True)
    n_rest = n_entries - n_table
    printed = re.findall(r"(?m)^(\d+) & \d{4}-\d{2}-\d{2} & ", body)
    check(r.returncode == 0 and len(rows) == n_entries and printed == [str(i) for i in range(1, n_table + 1)],
          "deviations_table.tex has one numbered row per log entry marked for the table (%d of %d)" % (n_table, n_entries))
    check(all(x["done"].strip() in body for x in rows if x["table"])
          and not any(x["done"].strip() in body for x in rows if not x["table"]),
          "the table prints the rows marked for it and none of the others")
    text = " ".join(l for l in dv.splitlines() if not l.startswith("%"))
    check(r"\item" not in text and r"\begin" not in text and len(text.split()) < 70
          and ("%s change" % M.NUMBER_WORDS[n_table]) in text,
          "deviations.tex is one short paragraph that names the number of changes")
    intro = tb.split(r"\begin{table*}", 1)[0]
    check(n_rest == 0 or all(("%s further note" % M.NUMBER_WORDS[n_rest].capitalize()) in t for t in (text, intro)),
          "the paragraph and the table's section both count the notes that are not printed (%d)" % n_rest)
    tmp = os.path.join(HERE, "_rows_test.json")

    def stops(changed):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"rows": changed}, f)
        try:
            M.load_deviation_rows(entries, tmp)
        except SystemExit as e:
            return "STOPPED" in str(e)
        finally:
            os.remove(tmp)
        return False

    check(stops(rows[:-1]) and stops(rows[1:] + rows[:1]) and stops([dict(rows[0], done="")] + rows[1:])
          and stops([dict(rows[0], done="50 % & more")] + rows[1:]),
          "a missing row, rows out of order, an empty cell and a raw LaTeX character all stop the program")
    check(stops([{k: v for k, v in rows[0].items() if k != "table"}] + rows[1:])
          and stops([dict(rows[0], table="yes")] + rows[1:]),
          "a row that does not say whether the table prints it stops the program")
    for word in ("session", "SHA-256", "UTC", ".py"):
        check(word not in body, "the table of changes holds no '%s'" % word)

    print("%d checks failed; %.1f s" % (len(FAIL), time.time() - t0))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
