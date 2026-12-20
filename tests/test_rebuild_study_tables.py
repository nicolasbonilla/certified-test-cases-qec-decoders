#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of tools/rebuild_study_tables.py on a small invented deposit (no file of the project is read).  The table
program of the invented deposit is a few lines that write one table and one file of numbers, with a time of writing
and the folder it runs in, as the real one does.

    python -I -B -m unittest discover -s tests -p test_rebuild_study_tables.py     (from the folder of the deposit)
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rebuild_study_tables as T  # noqa: E402

GENERATOR = '''import datetime, json, os
ledger = open("orchestrator/ledger.jsonl", encoding="utf-8").read().splitlines()
log = open("osf_registration/DEVIATIONS_LOG.md", encoding="utf-8").read()
count = json.load(open("runs/e2/out.json", encoding="utf-8"))["errors"]
now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M")
os.makedirs("paper/retraining/tables", exist_ok=True)
os.makedirs("paper/retraining/data", exist_ok=True)
with open("paper/retraining/tables/tab_one.tex", "w", encoding="utf-8", newline="\\n") as f:
    f.write("% written " + now + " UTC\\n")
    f.write("errors & %d \\\\\\\\\\n" % count)
    f.write("rows of the ledger & %d \\\\\\\\\\n" % len(ledger))
    f.write("entries of the log & %d \\\\\\\\\\n" % log.count("## "))
with open("paper/retraining/data/numbers.json", "w", encoding="utf-8", newline="\\n") as f:
    json.dump({"written_utc": now, "errors": count, "inputs": os.path.join(os.getcwd(), "runs", "e2", "out.json")}, f)
'''


def tree_digest(top):
    h = hashlib.sha256()
    for dp, dn, fn in os.walk(top):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            h.update(os.path.relpath(p, top).replace(os.sep, "/").encode("utf-8"))
            with open(p, "rb") as g:
                h.update(g.read())
    return h.hexdigest()


class Deposit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rebuild_test_")
        self.root = os.path.join(self.tmp, "deposit")
        self.scratch = os.path.join(self.tmp, "scratch")
        self.put("retraining/programs/paper/retraining/make_retraining_tables.py", GENERATOR)
        self.put("retraining/records/orchestrator/ledger.jsonl", '{"event": "a"}\n{"event": "b"}\n')
        self.put("retraining/registration/DEVIATIONS_LOG.md", "# log\n\n## first\n\n## second\n")
        self.put("retraining/results/runs/e2/out.json", '{"errors": 41}')
        self.put("retraining/results/paper/retraining/tables/tab_one.tex",
                 "% written 2026-01-01 00:00 UTC\nerrors & 41 \\\\\nrows of the ledger & 2 \\\\\n"
                 "entries of the log & 2 \\\\\n")
        self.put("retraining/results/paper/retraining/data/numbers.json", json.dumps(
            {"written_utc": "2026-01-01 00:00", "errors": 41, "inputs": "<working folder>/runs/e2/out.json"}))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def put(self, rel, text):
        p = os.path.join(self.root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(text.encode("utf-8"))

    def run_tool(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = T.main([self.root, self.scratch] + list(extra))
        return rc, out.getvalue()

    def test_equal_tables_pass_and_the_deposit_is_untouched(self):
        before = tree_digest(self.root)
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn("TABLES: PASS", text)
        self.assertIn("paper/retraining/tables: 1 files, 1 equal", text)
        self.assertIn("paper/retraining/data: 1 files, 1 equal", text)
        self.assertEqual(tree_digest(self.root), before)
        self.assertFalse(os.path.exists(self.scratch))          # removed when every file is equal

    def test_keep_leaves_the_scratch_folder(self):
        rc, _text = self.run_tool("--keep")
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(os.path.join(self.scratch, "work", "paper", "retraining", "tables",
                                                    "tab_one.tex")))

    def test_a_changed_number_in_a_deposited_table_is_reported(self):
        self.put("retraining/results/paper/retraining/tables/tab_one.tex",
                 "% written 2026-01-01 00:00 UTC\nerrors & 40 \\\\\nrows of the ledger & 2 \\\\\n"
                 "entries of the log & 2 \\\\\n")
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn("tab_one.tex: DIFFERENT", text)
        self.assertNotIn("TABLES: PASS", text)
        self.assertTrue(os.path.isdir(self.scratch))             # kept for the reader to look at

    def test_a_changed_number_in_the_deposited_numbers_is_reported(self):
        self.put("retraining/results/paper/retraining/data/numbers.json", json.dumps(
            {"written_utc": "2026-01-01 00:00", "errors": 42, "inputs": "<working folder>/runs/e2/out.json"}))
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn("numbers.json: DIFFERENT", text)

    def test_a_changed_output_is_reported(self):
        self.put("retraining/results/runs/e2/out.json", '{"errors": 40}')
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn("tab_one.tex: DIFFERENT", text)
        self.assertIn("numbers.json: DIFFERENT", text)

    def test_a_deposited_table_that_is_not_rebuilt_is_reported(self):
        self.put("retraining/results/paper/retraining/tables/tab_two.tex", "errors & 1 \\\\\n")
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn("tab_two.tex: only deposited", text)

    def test_a_table_program_that_fails_stops_the_run(self):
        self.put("retraining/programs/paper/retraining/make_retraining_tables.py", "raise SystemExit(3)\n")
        rc, text = self.run_tool()
        self.assertEqual(rc, 1, text)
        self.assertIn("did not end normally", text)
        self.assertNotIn("TABLES: PASS", text)

    def test_an_existing_scratch_folder_is_refused(self):
        os.makedirs(self.scratch)
        rc, text = self.run_tool()
        self.assertEqual(rc, 2)
        self.assertIn("exists already", text)
        self.assertEqual(os.listdir(self.scratch), [])

    def test_a_folder_without_the_study_is_refused(self):
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = T.main([empty, self.scratch])
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(self.scratch))

    def test_a_path_held_twice_with_different_bytes_is_named(self):
        self.put("retraining/registered/gcp_kit/prices.json", '{"a": 1}')
        self.put("retraining/records/gcp_kit/prices.json", '{"a": 2}')
        rc, text = self.run_tool("--keep")
        self.assertEqual(rc, 0, text)
        self.assertIn("NOTE: two parts hold gcp_kit/prices.json with different bytes", text)
        with open(os.path.join(self.scratch, "work", "gcp_kit", "prices.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"a": 1})             # the registered one is laid first and kept


class Comparison(unittest.TestCase):
    def test_times_and_the_folder_are_left_out_and_nothing_else(self):
        work = os.path.join("C:" + os.sep, "x", "work")
        a = {"written_utc": "1", "n": 3, "p": os.path.join(work, "runs", "f.json"), "l": [{"time_utc": "t", "v": 1}]}
        b = {"written_utc": "2", "n": 3, "p": "<working folder>/runs/f.json", "l": [{"time_utc": "u", "v": 1}]}
        self.assertEqual(T.plain(a, work), T.plain(b, work))
        b["n"] = 4
        self.assertNotEqual(T.plain(a, work), T.plain(b, work))
        b["n"] = 3
        b["l"][0]["v"] = 2
        self.assertNotEqual(T.plain(a, work), T.plain(b, work))


if __name__ == "__main__":
    unittest.main()
