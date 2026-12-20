#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of rule K1 of tools/assemble_release.py: the name of a Kaggle account replaced by one word in every text
file of a folder.  Standard library only (unittest); a second.

    python -I -B -m unittest discover -s tests -v

They work on a small folder written here, with an invented name.  The texts are built in pieces, so that this
file does not contain what level 0 of verify/verify.py searches for.

What they establish:
  - the name is replaced in every text file, and nothing else changes: writing the name back gives the bytes
    of before (line ends included);
  - the list of changed files gets one row per file: the SHA-256 before and after for a file changed by this
    rule alone; for a file that an earlier rule had changed, the SHA-256 of its stored file is kept and the rule
    is extended;
  - rules/SHA256SUMS is written again from the files; a second pass changes nothing; a dry run writes nothing;
  - the tool REFUSES what it cannot undo or cannot judge: the name in other capitals, the word already next to
    the name, the name in a file that is not text or in a file name, a row that is not the file, no name given.
"""
import hashlib
import importlib.util
import os
import shutil
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "some-" + "user1"
WORD = "KAGGLE_" + "ACCOUNT"
DATASET = "/kaggle/input/data" + "sets/" + NAME + "/ide" + "aa-weights/file.bin"
NOTEBOOK = NAME + "/ide" + "aa-session-1"


def load():
    spec = importlib.util.spec_from_file_location("assemble_release", os.path.join(ROOT, "tools", "assemble_release.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class RuleK1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = load()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        mark = self.tool.MARK
        self.files = {
            "results/run/a.log": ("first line\r\nweights: %s\r\nlast line without an end" % DATASET).encode("utf-8"),
            "docs/b.md": ("notebook `%s`, again `%s`\nnothing here\nand %s\n" % (NOTEBOOK, NOTEBOOK, DATASET)).encode("utf-8"),
            "rules/PLAN_X.md": ("# plan\n(private notebook `%s`)\n" % NOTEBOOK).encode("utf-8"),
            "rules/PLAN_Y.md": b"# another plan, no owner in it\n",
            "results/run/c.log": ("net.0.weight   F16   (1, 1)   1%s\nweights: %s\n" % (mark, DATASET)).encode("utf-8"),
            "results/run/untouched.json": b'{"x": 1}\n',
        }
        for rel, raw in self.files.items():
            self.write(rel, raw)
        self.write("rules/SHA256SUMS", ("%s  PLAN_X.md\n%s  PLAN_Y.md\n" % (
            digest(self.files["rules/PLAN_X.md"]), digest(self.files["rules/PLAN_Y.md"]))).encode("utf-8"))
        # c.log was changed by an earlier rule: its row keeps the SHA-256 of a stored file that is not here
        self.stored_c = "c" * 64
        self.rows = {"results/run/c.log": [self.stored_c, digest(self.files["results/run/c.log"]), 1, "R1"]}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, rel):
        return os.path.join(self.tmp, *rel.split("/"))

    def write(self, rel, raw):
        os.makedirs(os.path.dirname(self.path(rel)), exist_ok=True)
        with open(self.path(rel), "wb") as f:
            f.write(raw)

    def read(self, rel):
        with open(self.path(rel), "rb") as f:
            return f.read()

    def test_the_name_is_replaced_and_can_be_written_back(self):
        changed = self.tool.account_pass(self.tmp, NAME, False, self.rows)
        self.assertEqual(sorted(changed), ["docs/b.md", "results/run/a.log", "results/run/c.log", "rules/PLAN_X.md"])
        for rel, raw in self.files.items():
            new = self.read(rel)
            self.assertNotIn(NAME.encode(), new.lower(), rel)
            self.assertEqual(new.replace(WORD.encode(), NAME.encode()), raw, rel)       # nothing else changed
            self.assertEqual(new == raw, rel not in changed, rel)
        self.assertEqual(self.tool.files_with_account_name(self.tmp, NAME), [])

    def test_the_rows_of_the_list(self):
        self.tool.account_pass(self.tmp, NAME, False, self.rows)
        for rel, lines in (("results/run/a.log", 1), ("docs/b.md", 2), ("rules/PLAN_X.md", 1)):
            self.assertEqual(self.rows[rel], [digest(self.files[rel]), digest(self.read(rel)), lines, "K1"], rel)
        # the file of the earlier rule: the stored SHA-256 is kept, one more line, both rules
        self.assertEqual(self.rows["results/run/c.log"], [self.stored_c, digest(self.read("results/run/c.log")), 2, "R1+K1"])
        self.assertNotIn("results/run/untouched.json", self.rows)
        self.assertNotIn("rules/PLAN_Y.md", self.rows)
        self.tool.write_filtered(self.tmp, self.rows)
        self.assertEqual(self.tool.read_filtered(self.tmp), self.rows)

    def test_the_digests_of_the_rules_are_written_again(self):
        self.tool.account_pass(self.tmp, NAME, False, self.rows)
        want = "%s  PLAN_X.md\n%s  PLAN_Y.md\n" % (digest(self.read("rules/PLAN_X.md")), digest(self.files["rules/PLAN_Y.md"]))
        self.assertEqual(self.read("rules/SHA256SUMS").decode("utf-8"), want)

    def test_a_second_pass_changes_nothing(self):
        self.tool.account_pass(self.tmp, NAME, False, self.rows)
        before = dict((rel, self.read(rel)) for rel in self.files)
        rows = dict((k, list(v)) for k, v in self.rows.items())
        self.assertEqual(self.tool.account_pass(self.tmp, NAME, False, self.rows), [])
        self.assertEqual(self.rows, rows)
        self.assertEqual(dict((rel, self.read(rel)) for rel in self.files), before)

    def test_a_dry_run_writes_nothing(self):
        changed = self.tool.account_pass(self.tmp, NAME, True, self.rows)
        self.assertEqual(len(changed), 4)
        for rel, raw in self.files.items():
            self.assertEqual(self.read(rel), raw, rel)

    def refused(self, rel, raw):
        self.write(rel, raw)
        with self.assertRaises(RuntimeError):
            self.tool.account_pass(self.tmp, NAME, False, self.rows)
        os.remove(self.path(rel))

    def test_refusals(self):
        self.refused("docs/capitals.md", ("owner " + NAME.upper() + "\n").encode("utf-8"))
        self.refused("docs/both.md", ("owner %s and the word %s\n" % (NAME, WORD)).encode("utf-8"))
        self.refused("docs/picture.bin", b"\x00\x01" + NAME.encode() + b"\x00")
        self.refused("docs/%s.md" % NAME, b"the name is in the name of this file\n")
        # a row that does not describe the file it names
        self.rows["results/run/a.log"] = ["0" * 64, "1" * 64, 1, "R1"]
        with self.assertRaises(RuntimeError):
            self.tool.account_pass(self.tmp, NAME, False, self.rows)
        # nothing was written by the refused passes: the name is still where it was
        self.assertEqual(self.read("rules/PLAN_X.md"), self.files["rules/PLAN_X.md"])
        for bad in (None, "", "ab", WORD, "two words"):
            with self.assertRaises(RuntimeError):
                self.tool.account_pattern(bad)

    def test_a_file_named_like_a_credential_is_not_opened(self):
        self.write("docs/my-token.txt", ("owner %s\n" % NAME).encode("utf-8"))
        self.assertNotIn("docs/my-token.txt", [rel for rel, _ in self.tool.files_with_account_name(self.tmp, NAME)])

    def test_the_tree_holds_the_word_only(self):
        """In the deposit itself every owner is the word: the list has rows of this rule, and each is the file."""
        rows = self.tool.read_filtered(ROOT)
        k1 = [rel for rel, row in rows.items() if "K1" in row[3].split("+")]
        self.assertGreater(len(k1), 0)
        for rel in k1:
            with open(os.path.join(ROOT, *rel.split("/")), "rb") as f:
                raw = f.read()
            self.assertIn(WORD.encode(), raw, rel)
            self.assertEqual(digest(raw), rows[rel][1], rel)


if __name__ == "__main__":
    unittest.main()
