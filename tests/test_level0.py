#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of level 0 of verify/verify.py.  Standard library only (unittest); about half a minute.

    python -I -B -m unittest discover -s tests -v

What they establish:
  - level 0 passes on the tree as it is, and on a copy as a Git clone holds it (large result files not unpacked);
  - level 0 FAILS when it should: a data file altered, a number of the paper altered, a forbidden file
    added, a path of a personal machine added, an account name added, a rule file altered (a check that cannot
    fail checks nothing);
  - the command line refuses what it must with exit code 2, without importing any package: level 2 without
    the weight files or with another file, --sample-accurate without --seed.

Levels 1 and 2 are NOT run here: they need numpy, stim and pymatching (and, for level 2, the weight files).
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFY = os.path.join(ROOT, "verify", "verify.py")
SKIP = {".git", "__pycache__", "reports", ".pytest_cache"}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(script, *args):
    return subprocess.run([sys.executable, "-I", "-B", script] + list(args), capture_output=True, text=True)


def large_paths():
    with open(os.path.join(ROOT, "results", "LARGE_FILES.tsv"), encoding="utf-8") as f:
        return set(line.split("\t")[0] for line in f.read().splitlines()[1:] if line.strip())


def copy_without_large_files(dst):
    """The tree as a clone of the Git repository holds it."""
    large = large_paths()

    def ignore(folder, names):
        rel = os.path.relpath(folder, ROOT).replace("\\", "/")
        out = [n for n in names if n in SKIP]
        out += [n for n in names if (n if rel == "." else rel + "/" + n) in large]
        return out

    shutil.copytree(ROOT, dst, ignore=ignore)


class Quiet(object):
    """Silences the lines that a check prints."""

    def __enter__(self):
        self.old = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, *exc):
        sys.stdout.close()
        sys.stdout = self.old


def statuses(rep, group=None):
    return [r["status"] for r in rep.rows if group is None or r["group"] == group]


class WholeLevel(unittest.TestCase):
    def test_level0_passes_on_the_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = os.path.join(tmp, "level0.json")
            r = run(VERIFY, "--level", "0", "--report", report)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:])
            with open(report, encoding="utf-8") as f:
                out = json.load(f)
        self.assertEqual(out["verdict"], "PASS")
        self.assertEqual(out["summary"]["FAIL"], 0)
        self.assertGreater(out["summary"]["PASS"], 100)


class RepositoryCopy(unittest.TestCase):
    """One copy of the tree without the large result files, shared by the tests below; each test that alters
    a file puts it back."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root = os.path.join(cls.tmp, "copy")
        copy_without_large_files(cls.root)
        cls.mod = load(os.path.join(cls.root, "verify", "verify.py"), "verify_copy")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def path(self, rel):
        return os.path.join(self.root, *rel.split("/"))

    def altered(self, rel, old, new):
        """Context: the file with one piece of text replaced; restored afterwards."""
        test = self

        class Ctx(object):
            def __enter__(self):
                # the paper is the main text and its Supplemental Material: the piece may stand in either
                self.rel = rel
                if rel == "paper/main.tex":
                    with open(test.path(rel), "rb") as f:
                        if old not in f.read().decode("utf-8"):
                            self.rel = "paper/supplement_record.tex"
                with open(test.path(self.rel), "rb") as f:
                    self.raw = f.read()
                text = self.raw.decode("utf-8")
                test.assertIn(old, text)
                with open(test.path(self.rel), "wb") as f:
                    f.write(text.replace(old, new, 1).encode("utf-8"))

            def __exit__(self, *exc):
                with open(test.path(self.rel), "wb") as f:
                    f.write(self.raw)

        return Ctx()

    def check(self, name, *args):
        rep = self.mod.Report(0)
        with Quiet():
            getattr(self.mod, name)(rep, *args)
        return rep

    def test_level0_passes_without_the_large_result_files(self):
        report = os.path.join(self.tmp, "level0.json")
        r = run(self.path("verify/verify.py"), "--level", "0", "--report", report)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:])
        with open(report, encoding="utf-8") as f:
            out = json.load(f)
        self.assertEqual(out["verdict"], "PASS")
        self.assertEqual(out["summary"]["FAIL"], 0)
        if large_paths() and not any(os.path.isfile(self.path(p)) for p in large_paths()):
            self.assertGreater(out["summary"]["SKIP"], 0)            # it says what it could not check

    def test_checks_pass_before_any_alteration(self):
        cert = self.mod.load_certified()
        for name, args in (("check_exclusions", ()), ("check_rules_and_code", ()), ("check_data", (cert,)), ("check_paper", (cert,))):
            self.assertNotIn("FAIL", statuses(self.check(name, *args)), name)

    def test_the_study_part_absent_is_said_and_present_is_checked(self):
        """retraining/ (the registered fine-tuning study) is checked by verify/verify_study.py where it is present."""
        top = self.path("retraining")
        if os.path.isdir(top):                                      # a deposit that holds the study: it must pass
            self.assertNotIn("FAIL", statuses(self.check("check_study")))
            return
        self.assertEqual(statuses(self.check("check_study")), ["SKIP"])
        try:
            os.makedirs(os.path.join(top, "registration"))          # a folder with that name and nothing right in it
            with open(os.path.join(top, "registration", "MANIFEST.sha256"), "wb") as f:
                f.write(b"0" * 64 + b"  some/file.py\n")
            self.assertIn("FAIL", statuses(self.check("check_study")))
            for name in ("REGISTERED_FILES.tsv", "FILTERED_FILES.tsv", "NOT_DEPOSITED.tsv"):
                with open(os.path.join(top, name), "wb") as f:
                    f.write(b"header\n")
            rep = self.check("check_study")
            self.assertIn("FAIL", statuses(rep))                     # the manifest is not the registered one
            self.assertGreaterEqual(len(rep.rows), 5)                # one row per check of verify_study.py
            self.assertTrue(all(r["group"] == "fine-tuning study" for r in rep.rows))
        finally:
            shutil.rmtree(top, ignore_errors=True)

    def test_an_altered_data_file_fails(self):
        with self.altered("data/certified_fast_d9.json", '"members": [803, 986, 1182]', '"members": [803, 986, 1183]'):
            self.assertIn("FAIL", statuses(self.check("check_manifests")))
            self.assertIn("FAIL", statuses(self.check("check_rebuild")))

    def test_an_inconsistent_set_fails(self):
        cert = self.mod.load_certified()
        s = cert["certified_fast_d9.json"]["sets"][0]
        self.assertEqual(self.mod.set_errors(s, 9), [])
        s["syndrome"] = s["syndrome"][:-1]                          # no longer the sum of the members' detectors
        self.assertTrue(self.mod.set_errors(s, 9))
        s = cert["certified_accurate_d13.json"]["sets"][0]
        s["per_p"]["0.003"]["vendor_runs"]["asshipped"] = False     # "certified" without the first certificate
        self.assertTrue(self.mod.set_errors(s, 13))
        s = cert["certified_fast_d11.json"]["sets"][0]
        s["per_p"]["0.006"]["exact_weights"]["raw"]["gap"] = -1.0   # the inequality no longer holds
        self.assertTrue(self.mod.set_errors(s, 11))
        self.assertIn("FAIL", statuses(self.check("check_data", cert)))

    def test_an_altered_number_of_the_paper_fails(self):
        cert = self.mod.load_certified()
        # (2026-11-28: the sentence of the second draft, "we certify 584 sets", is not in the twelfth draft)
        with self.altered("paper/main.tex", "584 failing sets are certified at $d=13$", "585 failing sets are certified at $d=13$"):
            self.assertIn("FAIL", statuses(self.check("check_paper", cert)))
        # stages 4 to 6 and the sampled measurements (added 2026-11-28)
        with self.altered("paper/main.tex", "184 & 184 (172)", "184 & 184 (171)"):
            self.assertIn("FAIL", statuses(self.check("check_paper", cert)))
        with self.altered("paper/main.tex", "& 302 & 181 &", "& 302 & 180 &"):
            self.assertIn("FAIL", statuses(self.check("check_paper", cert)))
        with self.altered("paper/main.tex", "4 & $176\\,027$ & 333 & 331", "4 & $176\\,027$ & 333 & 330"):
            self.assertIn("FAIL", statuses(self.check("check_paper", cert)))

    def test_a_forbidden_file_fails(self):
        for name in ("results/x.safetensors", "results/other.zip", "results/resultados/ref_nvidia/case.json", "kaggle.json"):
            p = self.path(name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write("{}")
            try:
                self.assertIn("FAIL", statuses(self.check("check_exclusions")), name)
            finally:
                os.remove(p)
                if name.startswith("results/resultados/ref_nvidia/"):
                    os.rmdir(os.path.dirname(p))

    def test_arrays_are_allowed_in_the_study_part_only_and_by_name(self):
        for rel, member, want in (("retraining/results/x.npz", "pipe.npy", False), ("results/x.npz", "pipe.npy", True),
                                  ("retraining/results/x.npz", "net.0." + "weight.npy", True),
                                  ("retraining/results/x.tar.gz", "pipe.npy", True)):
            p = self.path(rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with zipfile.ZipFile(p, "w") as z:
                z.writestr(member, b"0")
            try:
                self.assertEqual("FAIL" in statuses(self.check("check_exclusions")), want, (rel, member))
            finally:
                os.remove(p)

    def test_personal_data_and_weight_statistics_fail(self):
        """Each text is built in pieces, so that this file does not contain what it tests for."""
        planted = {
            "a path of a personal machine (Windows)": "see C:" + "\\Users\\" + "someone\\file.txt\n",
            "a path of a personal machine (home folder)": "read from /ho" + "me/someone/work/file.txt\n",
            "another e-mail address": "write to someone" + "@" + "example.org\n",
            "a string shaped like an access token": "key hf" + "_" + "A" * 30 + "\n",
            "a row of statistics of a weight tensor": "    net.0." + "weight   F16   (128, 4, 3, 3, 3)   13824   -1.5   2.5   2.5\n",
            "a row of statistics of a layer": "        |     net.3" + "        128   128      4.5      1.25          525.5\n",
        }
        p = self.path("docs/note.md")
        for what, text in planted.items():
            with open(p, "w", encoding="utf-8") as f:
                f.write("a line before\n" + text + "a line after\n")
            try:
                self.assertIn("FAIL", statuses(self.check("check_exclusions")), what)
            finally:
                os.remove(p)

    def test_an_account_name_fails(self):
        """The owner of a Kaggle dataset or notebook must be the word of rule K1 (texts built in pieces)."""
        p = self.path("docs/note.md")
        word = "KAGGLE_" + "ACCOUNT"
        for owner, want in (("some-owner", True), (word, False)):
            for text in ("read /kaggle/input/data" + "sets/%s/ide" % owner + "aa-weights/file.json\n",
                         "read /kaggle/input/note" + "books/%s/another-name/file.json\n" % owner,
                         "the private notebook `%s/ide" % owner + "aa-session-9`\n"):
                with open(p, "w", encoding="utf-8") as f:
                    f.write("a line before\n" + text + "a line after\n")
                try:
                    self.assertEqual("FAIL" in statuses(self.check("check_exclusions")), want, text)
                finally:
                    os.remove(p)

    def test_a_file_of_rule_k1_altered_fails(self):
        """A plan and a test file deposited with the account name replaced: once altered, neither the list of
        changed files nor the digests that the sessions recorded hold."""
        word = "KAGGLE_" + "ACCOUNT"
        with self.altered("rules/PLAN_SESION_2.md", word, word + " "):
            self.assertIn("FAIL", statuses(self.check("check_rules_and_code")))
            self.assertIn("FAIL", statuses(self.check("check_results")))
        with self.altered("src/tests/test_session7.py", word, word + " "):
            self.assertIn("FAIL", statuses(self.check("check_rules_and_code")))

    def test_another_name_does_not_give_the_stored_files_back(self):
        self.assertNotIn("FAIL", statuses(self.check("check_results")))
        self.mod.ACCOUNT_NAME[0] = "not-the-name"
        try:
            self.assertIn("FAIL", statuses(self.check("check_results")))
        finally:
            self.mod.ACCOUNT_NAME[0] = None

    def test_later_code_in_src_fails(self):
        p = self.path("src/written_later.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write("# not part of the code that ran\n")
        try:
            self.assertIn("FAIL", statuses(self.check("check_rules_and_code")))
        finally:
            os.remove(p)

    def test_an_altered_rule_file_fails(self):
        with self.altered("rules/PLAN_SESION_4.md", "written 2026-11-20", "written 2026-11-19"):
            self.assertIn("FAIL", statuses(self.check("check_rules_and_code")))

    def test_formatting_of_numbers(self):
        m = self.mod
        self.assertEqual(m.ti(97756), "97\\,756")
        self.assertEqual(m.ti(371), "371")
        self.assertEqual(m.sci(2.76e4, 2), "2.8\\times10^{4}")
        self.assertEqual(m.sci(7.99e-8, 1), "8\\times10^{-8}")
        self.assertEqual(m.short_e(1e-5, 2), "1.00e-5")
        self.assertEqual(m.squeeze("a \n  b"), "a b")


class CommandLine(unittest.TestCase):
    """Exit code 2 = the level could not run.  None of these imports numpy, stim or pymatching."""

    def test_level2_without_weight_files(self):
        r = run(VERIFY, "--level", "2", "--report", os.devnull)
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("CANNOT RUN", r.stdout)

    def test_level2_refuses_another_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = os.path.join(tmp, "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors")
            with open(fake, "wb") as f:
                f.write(b"not the weights")
            r = run(VERIFY, "--level", "2", "--only-model", "fast", "--weights-fast", fake, "--report", os.devnull)
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("REFUSES TO RUN", r.stdout)

    def test_sample_needs_a_seed(self):
        r = run(VERIFY, "--level", "2", "--sample-accurate", "50", "--report", os.devnull)
        self.assertEqual(r.returncode, 2, r.stdout)

    def test_sample_larger_than_the_file(self):
        r = run(VERIFY, "--level", "2", "--sample-accurate", "5000", "--seed", "1", "--report", os.devnull)
        self.assertEqual(r.returncode, 2, r.stdout)

    def test_account_name_that_is_not_a_name(self):
        r = run(VERIFY, "--level", "0", "--account-name", "x", "--report", os.devnull)
        self.assertEqual(r.returncode, 2, r.stdout)

    def test_unknown_data_folder(self):
        r = run(VERIFY, "--level", "0", "--data", os.path.join(ROOT, "no_such_folder"), "--report", os.devnull)
        self.assertEqual(r.returncode, 2, r.stdout)

    def test_selection_of_models(self):
        mod = load(VERIFY, "verify_tree")

        class Args(object):
            only_model = None

        self.assertEqual(len(mod.selected_files(Args)), 4)
        Args.only_model = "fast"
        self.assertEqual(mod.selected_files(Args), ["certified_fast_d9.json", "certified_fast_d11.json", "certified_fast_d13.json"])
        Args.only_model = "accurate"
        self.assertEqual(mod.selected_files(Args), ["certified_accurate_d13.json"])


if __name__ == "__main__":
    unittest.main()
