#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of tools/assemble_study.py and verify/verify_study.py on a small invented working folder (no file of the
project is read).  The account name, the path of a machine and the other words that the tool must refuse are put
together from pieces here, so that this file itself holds none of them.

    python -I -B -m unittest discover -s tests -p test_study.py        (from the folder of the deposit)
"""
import contextlib
import hashlib
import io
import os
import shutil
import sys
import tarfile
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "verify"))
import assemble_study as S  # noqa: E402
import verify_study as V  # noqa: E402

NAME = "some-" + "user-abcd"                    # 14 characters, as the word that replaces it
BS = chr(92)
HOME = "C:" + BS + BS + "Users" + BS + BS + "Someone"
WORK = HOME + BS + BS + "Downloads" + BS + BS + "Proyecto" + "_SQD_ML" + BS + BS + "Quantum_for_AI" + BS + BS + "L_decoder" + "_audit"
REG = "osf_registration/2026-12-05_preregistration"


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="study_test_")
        self.src = os.path.join(self.tmp, "work")
        self.out = os.path.join(self.tmp, "out")
        self.reg = {}                                   # registered path -> registered bytes
        w = self.put
        plain = b"print('a')\n"
        named = ('{"owner": "%s", "n": 1}\n' % NAME).encode()
        both = ('{"note": "no file in %s", "kernel": "%s/x"}\n' % (WORK + BS + BS + "runs", NAME)).encode()
        prices_registered = b'{"retrieved": "2026-12-05"}\n'
        for rel, data in (("code/a.py", plain), ("code/b.json", named), ("logs/c.jsonl", both)):
            w(rel, data)
            self.reg[rel] = data
        self.reg["gcp_kit/prices.json"] = prices_registered
        w("osf_registration/2026-12-04_addendum3/files/gcp_kit/prices.json", prices_registered)
        # two registered files that the audit part already holds: one identical, one changed there by rule K1
        x = b'{"x": 1}\n'
        r_stored = ("owner %s\n" % NAME).encode()
        r_deposited = r_stored.replace(NAME.encode(), b"KAGGLE_ACCOUNT")
        w("release/data/x.json", x)
        w("release/results/resultados/run1/r.json", r_deposited)
        w("release/results/FILTERED_FILES.tsv", ("\t".join(S.AR.FILTERED_HEADER) + "\n" + "\t".join(
            ["results/resultados/run1/r.json", sha(r_stored), sha(r_deposited), "1", "K1"]) + "\n").encode())
        group = ("%s  release/data/x.json\n%s  kaggle/resultados/run1/r.json\n" % (sha(x), sha(r_stored))).encode()
        w(REG + "/groups/g.sha256", group)
        self.reg[REG + "/groups/g.sha256"] = group
        lines = ["# SHA-256  path"]
        for rel, data in sorted(self.reg.items()):
            lines.append("%s  %s%s" % (sha(data), rel, "  [group: 2 files]" if rel.endswith("g.sha256") else ""))
        lines.append("[NOT INCLUDED] code of others")
        man = ("\n".join(lines) + "\n").encode()
        self.man_sha = sha(man)
        w("osf_registration/PARA_SUBIR/MANIFEST.sha256", man)
        w(REG + "/MANIFEST.sha256", man)
        w("osf_registration/PARA_SUBIR/PREREGISTRATION.md", b"# plan\n")
        w("osf_registration/PARA_SUBIR/EXPECTED_HASHES.json", b"{}\n")
        w("osf_registration/REGISTERED.txt", ("https://example.org/r\n%s\n" % self.man_sha).encode())
        for rel in S.REGISTRATION_DOCS:
            w(rel, b"# text\n")
        for rel in S.RECORD_FILES:
            w(rel, b"record\n")
        w("gcp_kit/prices.json", b'{"retrieved": "2026-12-06"}\n')          # the working copy changed later
        for rel in S.PROGRAMS:
            w(rel, b"# program\n")
        w("runs/train-a1-s1/attempt1/out/log.txt", b"step 1\n")
        w("runs/train-a1-s1/attempt1/final/w.pt", b"\0weights")
        w("runs/other-folder/x.txt", b"x\n")
        self.words = os.path.join(self.tmp, "private_words.txt")
        with open(self.words, "wb") as f:                  # the private list: invented words only
            f.write(b"# invented\nzebra\nwalrus\\s+tusk\nallow: zebra-crossing\nlook: \\bgiraffe\\b\n")
        self._old = V.REGISTERED_MANIFEST_SHA256
        V.REGISTERED_MANIFEST_SHA256 = self.man_sha

    def tearDown(self):
        V.REGISTERED_MANIFEST_SHA256 = self._old
        shutil.rmtree(self.tmp, ignore_errors=True)

    def put(self, rel, data):
        p = os.path.join(self.src, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)

    def run_tool(self, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                rc = S.main([self.src, self.out, "--account-name", NAME, "--private-words", self.words]
                            + list(extra))
            except RuntimeError as e:
                rc, _ = 2, buf.write("STOPPED: %s\n" % e)
        return rc, buf.getvalue()

    def verify(self, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = V.main([self.out, "--audit", os.path.join(self.src, "release")] + list(extra))
        return rc, buf.getvalue()

    def dep(self, rel):
        return os.path.join(self.out, "retraining", *rel.split("/"))

    def table(self, name):
        return {r[0]: r for r in V.table(self.dep(name))}

    # ---- the ordinary case
    def test_plan_writes_nothing(self):
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)
        self.assertIn("plan only", text)
        self.assertFalse(os.path.exists(self.out))

    def test_write_and_verify(self):
        rc, text = self.run_tool("--write")
        self.assertEqual(rc, 0, text)
        reg = self.table("REGISTERED_FILES.tsv")
        self.assertEqual(len(reg), 7)                      # 4 files + the group listing + its 2 files
        self.assertEqual(reg["code/a.py"][4], "identical")
        self.assertEqual(reg["code/b.json"][4], "K1")
        self.assertEqual(reg["logs/c.jsonl"][4], "L1+K1")
        self.assertEqual(reg["release/data/x.json"][1], "data/x.json")
        self.assertEqual(reg["kaggle/resultados/run1/r.json"][1:5:3], ["results/resultados/run1/r.json", "K1"])
        for path, data in self.reg.items():
            self.assertEqual(reg[path][2], sha(data))
        b = S.read_bytes(self.dep("registered/code/b.json"))
        self.assertNotIn(NAME.encode(), b)
        self.assertEqual(b.replace(b"KAGGLE_ACCOUNT", NAME.encode()), self.reg["code/b.json"])
        c = S.read_bytes(self.dep("registered/logs/c.jsonl"))
        self.assertIn(b"<working folder>", c)
        self.assertNotIn(b"Users", c)
        self.assertEqual(len(c.split(b"\n")), len(self.reg["logs/c.jsonl"].split(b"\n")))
        rc, text = self.verify()
        self.assertEqual(rc, 0, text)
        rc, text = self.verify("--account-name", NAME)
        self.assertEqual(rc, 0, text)
        self.assertIn("2 registered files changed by rule K1 alone are the registered files again", text)
        rc, text = self.verify("--account-name", "other-" + "user-abc")
        self.assertEqual(rc, 1, text)

    def test_the_frozen_copy_is_the_registered_file(self):
        self.run_tool("--write")
        self.assertEqual(S.read_bytes(self.dep("registered/gcp_kit/prices.json")), self.reg["gcp_kit/prices.json"])
        self.assertIn(b"2026-12-06", S.read_bytes(self.dep("records/gcp_kit/prices.json")))
        self.assertIn("frozen copy", self.table("REGISTERED_FILES.tsv")["gcp_kit/prices.json"][5])

    def test_weights_are_listed_and_not_copied(self):
        rc, text = self.run_tool("--write")
        self.assertIn("weight files not deposited: 1", text)
        self.assertTrue(os.path.isfile(self.dep("records/runs/train-a1-s1/attempt1/out/log.txt")))
        self.assertFalse(os.path.exists(self.dep("records/runs/train-a1-s1/attempt1/final/w.pt")))
        row = self.table("NOT_DEPOSITED.tsv")["runs/train-a1-s1/attempt1/final/w.pt"]
        self.assertEqual(row[2], sha(b"\0weights"))
        self.assertIn("other-folder", text)                # a folder of runs/ in no list is named, not dropped
        self.assertFalse(os.path.exists(self.dep("records/runs/other-folder")))

    def test_nothing_is_overwritten(self):
        self.assertEqual(self.run_tool("--write")[0], 0)
        rc, text = self.run_tool("--write")
        self.assertEqual(rc, 2, text)
        self.assertIn("exists already", text)

    # ---- refusals
    def refused(self, needle, *extra):
        rc, text = self.run_tool("--write", *extra)
        self.assertEqual(rc, 1, text)
        self.assertIn(needle, text)
        self.assertIn("nothing was written", text)
        self.assertFalse(os.path.exists(self.out))

    def test_a_registered_file_without_its_digest(self):
        self.put("code/a.py", b"print('changed')\n")
        self.refused("code/a.py: no source with the registered digest")

    def test_words_of_the_private_list(self):
        for word in ("zebra", "ZEBRA", "walrus  tusk"):
            self.put(S.PROGRAMS[0], ("# ok\n# the %s here\n" % word).encode())
            self.refused("a word of the private list, line(s) 2")
        self.put(S.PROGRAMS[0], b"giraffe = 1\n# a zebra-crossing and a walrus\n")
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)                      # an allowed form, and a form that is only named
        self.assertIn("a 'look:' form of the private list is in 1 file", text)

    def test_other_account_names_are_replaced_everywhere(self):
        """Rule K2: the names of the 'account:' lines, in any capitals and as whole names only; a name that is left
        (here inside a longer word) is refused."""
        with open(self.words, "ab") as f:
            f.write(b"account: second-owner\n")
        self.put(S.RECORD_FILES[2], b"read /input/datasets/second-owner/code and Second-Owner/models\n")
        rc, text = self.run_tool("--write")
        self.assertEqual(rc, 0, text)
        with open(os.path.join(self.out, S.PART, "records", *S.RECORD_FILES[2].split("/")), "rb") as f:
            self.assertEqual(f.read(), b"read /input/datasets/OTHER_KAGGLE_ACCOUNT/code and OTHER_KAGGLE_ACCOUNT/models\n")
        with open(os.path.join(self.out, S.PART, "FILTERED_FILES.tsv"), encoding="utf-8") as f:
            self.assertIn("\tK2\n", f.read())
        self.assertNotIn("second-owner", text.lower())
        shutil.rmtree(self.out)
        self.put(S.RECORD_FILES[2], b"a longer word: xsecond-owner2\n")
        self.refused("a word of the private list, line(s) 1")

    def test_the_private_list_is_needed_and_stays_outside(self):
        with self.assertRaises(RuntimeError):
            S.Study(self.src, self.out, NAME, None)
        inside = os.path.join(self.src, "release", "words.txt")
        shutil.copyfile(self.words, inside)
        with self.assertRaises(RuntimeError):
            S.Study(self.src, self.out, NAME, inside)
        empty = os.path.join(self.tmp, "empty.txt")
        with open(empty, "wb") as f:
            f.write(b"# nothing\nlook: x\n")
        with self.assertRaises(RuntimeError):
            S.Study(self.src, self.out, NAME, empty)

    def test_personal_data_left_after_the_rules(self):
        self.put(S.PROGRAMS[0], ("# mail someone" + "@" + "gmail.com\n").encode())
        self.refused("an e-mail address")                    # anywhere but in a record: refused
        self.put(S.PROGRAMS[0], b"# program\n")
        self.put(S.RECORD_FILES[2], ("run by someone" + "@" + "gmail.com and robot" + "@" + "p.iam.gserviceaccount.com\n").encode())
        rc, text = self.run_tool("--write")                  # in a record: rule M1
        self.assertEqual(rc, 0, text)
        self.assertEqual(S.read_bytes(self.dep("records/" + S.RECORD_FILES[2])),
                         ("run by <e-mail address> and robot" + "@" + "p.iam.gserviceaccount.com\n").encode())
        with open(os.path.join(self.out, "retraining", "FILTERED_FILES.tsv"), encoding="utf-8") as f:
            self.assertIn("\tM1\n", f.read())
        shutil.rmtree(self.out)
        self.put(S.RECORD_FILES[2], b"record\n")
        self.put(S.RECORD_FILES[0], b"account 0A1B2C-" + b"3D4E5F-" + b"6A7B8C\n")
        self.refused("billing-account identifier")
        self.put(S.RECORD_FILES[0], ("see " + HOME + BS + BS + "x and /c/" + "Users/Someone/y\n").encode())
        rc, text = self.run_tool("--write")
        self.assertEqual(rc, 0, text)
        self.assertEqual(S.read_bytes(self.dep("records/" + S.RECORD_FILES[0])), ("see <home>" + BS + BS
                         + "x and <home>/y\n").encode())

    def test_the_account_name_in_other_capitals_or_in_a_binary_file(self):
        self.put(S.RECORD_FILES[1], NAME.upper().encode() + b"\n")
        self.refused("other capitals")
        self.put(S.RECORD_FILES[1], b"\0\1" + NAME.encode())
        self.refused("still holds the account name")

    def test_credentials_and_weights_cannot_be_listed(self):
        st = S.Study(self.src, self.out, NAME, self.words)
        st.add("records", "gcp_kit/config.env", "records/gcp_kit/config.env")
        st.add("records", "x/api-key.txt", "records/x/api-key.txt")
        st.add("records", "runs/a/model.safetensors", "records/runs/a/model.safetensors")
        st.add("records", "runs/a/SEALED_DO_NOT_OPEN/e.json", "records/runs/a/e.json")
        self.assertEqual(len(st.problems), 4)
        self.assertEqual(st.items, [])

    def test_results_need_the_unblinding_file(self):
        self.put("paper/retraining/inputs.json", b"{}\n")
        self.put("runs/e2_final/d/SEALED_DO_NOT_OPEN/A0__l.npz", b"\0npz")
        self.put("runs/e2_final/d/PROVENANCE.json", b"{}\n")
        rc, text = self.run_tool()
        self.assertEqual(rc, 0, text)                      # without --results the outputs are not even listed
        self.refused("refused", "--results")
        self.put("orchestrator/UNBLINDED.txt", b"all training runs ended\n")
        self.put("orchestrator/F_CHOSEN.json", b"{}\n")
        rc, text = self.run_tool("--write", "--results")
        self.assertEqual(rc, 0, text)
        self.assertTrue(os.path.isfile(self.dep("results/runs/e2_final/d/SEALED_DO_NOT_OPEN/A0__l.npz")))
        self.assertTrue(os.path.isfile(self.dep("results/paper/retraining/inputs.json")))
        self.assertTrue(os.path.isfile(self.dep("results/orchestrator/UNBLINDED.txt")))   # when they were opened
        self.assertTrue(os.path.isfile(self.dep("results/orchestrator/F_CHOSEN.json")))   # the pilot's outcome

    def test_an_archive_is_left_out_or_refused(self):
        """The rules do not read inside an archive: one whose files lie next to it is left out, any other is refused."""
        self.put("paper/retraining/inputs.json", b"{}\n")
        self.put("orchestrator/UNBLINDED.txt", b"all training runs ended\n")
        self.put("orchestrator/F_CHOSEN.json", b"{}\n")
        self.put("runs/e6/out/a.txt", b"one\n")
        folder = os.path.join(self.src, "runs", "e6")
        archive = os.path.join(folder, "out.tar.gz")
        with tarfile.open(archive, "w:gz") as t:
            t.add(os.path.join(folder, "out"), arcname="out")
        rc, text = self.run_tool("--write", "--results")
        self.assertEqual(rc, 0, text)
        self.assertTrue(os.path.isfile(self.dep("results/runs/e6/out/a.txt")))
        self.assertFalse(os.path.exists(self.dep("results/runs/e6/out.tar.gz")))
        with open(self.dep("NOT_DEPOSITED.tsv"), encoding="utf-8") as f:
            self.assertIn("runs/e6/out.tar.gz", f.read())
        shutil.rmtree(self.out)
        os.remove(os.path.join(folder, "out", "a.txt"))
        self.refused("runs/e6/out.tar.gz: an archive is in the list", "--results")

    def test_every_file_named_by_the_inputs_is_deposited(self):
        self.put("orchestrator/UNBLINDED.txt", b"all training runs ended\n")
        self.put("orchestrator/F_CHOSEN.json", b"{}\n")
        self.put("runs/e2_final/d/PROVENANCE.json", b"{}\n")
        self.put("elsewhere/extra.json", b"{}\n")
        self.put("elsewhere2/sub/x.json", b"{}\n")
        named = (b'{"format": "p6-retraining-inputs/1", "e2_dir": "runs/e2_final/d", '
                 b'"f_chosen": "orchestrator/F_CHOSEN.json", "e1": {"A3_1101": "elsewhere/extra.json"}}\n')
        self.put("paper/retraining/inputs.json", named)
        self.refused("names elsewhere/extra.json, which is in no list", "--results")
        self.put("paper/retraining/inputs.json", named.replace(b"elsewhere/extra.json", b"elsewhere2"))
        self.refused("names the folder elsewhere2, of which nothing is in this deposit", "--results")
        self.put("paper/retraining/inputs.json", named.replace(b"elsewhere/extra.json", b"runs/e2_final/d/PROVENANCE.json"))
        rc, text = self.run_tool("--write", "--results")
        self.assertEqual(rc, 0, text)

    # ---- the check finds an altered deposit
    def test_verify_fails_on_an_altered_deposit(self):
        self.run_tool("--write")
        with open(self.dep("registered/code/a.py"), "ab") as f:
            f.write(b"# more\n")
        rc, text = self.verify()
        self.assertEqual(rc, 1, text)
        self.assertIn("FAIL  every registered file", text)

    def test_verify_fails_on_a_weight_file_or_a_missing_row(self):
        self.run_tool("--write")
        with open(self.dep("records/runs/train-a1-s1/attempt1/final.pt"), "wb") as f:
            f.write(b"w")
        self.assertEqual(self.verify()[0], 1)
        os.remove(self.dep("records/runs/train-a1-s1/attempt1/final.pt"))
        self.assertEqual(self.verify()[0], 0)
        p = self.dep("REGISTERED_FILES.tsv")
        lines = S.read_bytes(p).decode("utf-8").split("\n")
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write("\n".join(line for line in lines if not line.startswith("code/a.py\t")))
        rc, text = self.verify()
        self.assertEqual(rc, 1, text)
        self.assertIn("1 without a row", text)


if __name__ == "__main__":
    unittest.main()
