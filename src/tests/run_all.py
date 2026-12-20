#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py -- runs every self-check of the researcher's own pipeline.

    python src/tests/run_all.py            (from anywhere; needs numpy, stim, pymatching)
    python src/tests/run_all.py --session3 (also the self-checks of session 3; they need mpmath too)
    python src/tests/run_all.py --session4 (also those of sessions 3 and 4; session 4's need torch too)

No test framework is needed.  Every function named test_* in the test_*.py files of
this folder is called once.  Prints one line per test and a final RESULT line.
Exit code 0 = all passed, 1 = at least one failed.  Nothing from NVIDIA is imported.
Round 3 of the review of session 3 (R2-R2r2-m1): without --session3 (or IDEA_A_SELFTEST=3) the list is exactly
the one of session 2, so vm/run_session1.sh and vm/run_session2.sh run the self-checks they ran; vm/run_session3.sh
passes --session3.  Naming a session-3 module on the command line also runs it.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for p in (SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

MODULES = ["test_rules_gate", "test_st_reader", "test_model", "test_encode", "test_circuit", "test_pipeline",
           "test_integration", "test_search_multi"]       # test_search_multi: session 2 (added 2026-11-17)
# session 3 (added 2026-11-19; run only with --session3 or IDEA_A_SELFTEST=3 since round 3 of its review)
S3_MODULES = ["test_certify_interval", "test_exact_matching",  # rule 4 certificates (programmer 1)
              "test_session3"]                                 # the driver (programmer 2)
# session 4 (added 2026-11-20; run only with --session4 or IDEA_A_SELFTEST=4, which also run the session-3 list, so
# step 01 of session 4 runs every self-check, old and new; without the flag the lists of sessions 1-3 are unchanged)
S4_MODULES = ["test_screen_torch", "test_search4",             # the 32-bit screen and the search (programmer 1)
              "test_session4"]                                 # the driver, rule 4, the summary (programmer 2)


def modules_for(argv, env):
    """(modules to run, names given on the command line) for the arguments argv and the environment env."""
    args = list(argv)
    sel = str(env.get("IDEA_A_SELFTEST", "")).strip()
    s4 = "--session4" in args or sel == "4"
    s3 = "--session3" in args or sel == "3" or s4
    only = set(a for a in args if a not in ("--session3", "--session4"))
    if any(m in only for m in S4_MODULES):
        s3 = s4 = True
    if any(m in only for m in S3_MODULES):
        s3 = True
    if s4:
        return MODULES + S3_MODULES + S4_MODULES, only
    return (MODULES + S3_MODULES if s3 else list(MODULES)), only


def main():
    modules, only = modules_for(sys.argv[1:], os.environ)
    t_all = time.time()
    n_pass = n_fail = 0
    failures = []
    for modname in modules:
        if only and modname not in only:
            continue
        try:
            mod = importlib.import_module(modname)
        except Exception:
            n_fail += 1
            failures.append((modname, "<import>"))
            print("FAIL  %-55s import error" % (modname,))
            traceback.print_exc()
            sys.stdout.flush()
            continue
        names = sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n)))
        for name in names:
            t0 = time.time()
            try:
                getattr(mod, name)()
            except Exception:
                n_fail += 1
                failures.append((modname, name))
                print("FAIL  %-55s %6.2fs" % (modname + "." + name, time.time() - t0))
                traceback.print_exc()
            else:
                n_pass += 1
                print("pass  %-55s %6.2fs" % (modname + "." + name, time.time() - t0))
            sys.stdout.flush()
    print("-" * 78)
    print("tests passed: %d   failed: %d   total time: %.1fs" % (n_pass, n_fail, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join("%s.%s" % f for f in failures))
    print("RESULT: %s" % ("OK" if n_fail == 0 and n_pass > 0 else "FAILED"))
    return 0 if (n_fail == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
