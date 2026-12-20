#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_account2.py -- tests of the second-account mode of push_e2_a0.py and of account2.py.  No Kaggle call is made:
the account is a fake, and every folder and ledger is a temporary one.  The notebook template and the registration
are read (never written), as push_e2_a0.py always does.

    python -B orchestrator/tools/test_account2.py
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import account2 as A2          # noqa: E402
import auto_dispatch as AD     # noqa: E402
import push_e2_a0 as P         # noqa: E402

NAME = "SomeOne-77"             # the fake second account
PUSHES = ("e2_a0_push", "e2_a0_push_account2")
WNAME = "released_model.safetensors"


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Fake(object):
    """Stands for account2.Account: no Kaggle call."""

    def __init__(self):
        self.name, self.env = NAME, {}
        self.st = "NOT_FOUND"
        self.push_answer = (0, "Kernel version 1 successfully pushed.  Please check progress at ...")
        self.output = None          # function(folder) that fills a download
        self.calls = []
        self.data = {}              # dataset slug -> "ready" | "pending" (absent: Kaggle knows no such dataset)
        self.create_answer = (0, "Your private Dataset is being created. Please check progress at https://x/%s/y" % NAME)
        self.served = None          # function(slug, folder) that fills a dataset download
        self.private = "true"
        self.version_answer = (0, "Dataset version is being created. Please check progress at https://x/%s/y" % NAME)
        self.pulled = None          # function(folder) that fills a `kernels pull`

    def mask(self, text):
        return A2.Account.mask(self, text)

    def kernel(self, k):
        return "%s/ideaa-e2-a0-s%d" % (self.name, k)

    def eval_kernel(self, s):
        return "%s/ideaa-evalm-%s" % (self.name, s)

    def status(self, k):
        return self.st, "status text"

    def eval_status(self, s):
        return self.st, "status text"

    def kaggle(self, *args, cwd=None, timeout=1800):
        self.calls.append(args)
        if args[:2] == ("kernels", "push"):
            return self.push_answer
        if args[:2] == ("kernels", "output"):
            self.output(args[args.index("-p") + 1])
            return 0, "Output file downloaded"
        if args[:2] == ("kernels", "pull"):
            self.pulled(args[args.index("-p") + 1])
            return 0, "Source code downloaded"
        if args[:2] == ("datasets", "version"):
            return self.version_answer
        if args[0] == "datasets":
            owner, slug = (args[2].split("/") + [None])[:2] if args[1] != "create" else (None, None)
            if args[1] == "status":
                assert owner == NAME, args
                if slug not in self.data:
                    return 1, "403 - Forbidden - Permission 'datasets.get' was denied"
                if self.data[slug] is None:
                    return None, "TIMEOUT after 300 s"
                return 0, self.data[slug]
            if args[1] == "create":
                folder = args[args.index("-p") + 1]
                made = json.load(open(os.path.join(folder, "dataset-metadata.json"), encoding="utf-8"))["id"]
                if self.create_answer[0] == 0:
                    self.data[made.split("/")[1]] = "ready"
                return self.create_answer
            if args[1] == "download":
                self.served(slug, args[args.index("-p") + 1])
                return 0, "Dataset URL: https://x/%s/%s" % (NAME, slug)
            if args[1] == "metadata":
                with open(os.path.join(args[args.index("-p") + 1], "dataset-metadata.json"), "w") as f:
                    f.write('{"id": "%s/%s", "isPrivate": %s}' % (NAME, slug, self.private))
                return 0, "Downloaded metadata to ..."
        raise AssertionError("unexpected Kaggle call %r" % (args,))


def download(session=6, status="DONE", not_ok=(), break_hash=False):
    def fill(folder):
        d = os.path.join(folder, "e2a0_s%d" % session)
        os.makedirs(d)
        with open(os.path.join(d, "x.bin"), "wb") as f:
            f.write(b"data")
        with open(os.path.join(d, "SESSION_MANIFEST.json"), "w", encoding="utf-8") as f:
            json.dump({"session": session, "status": status, "lists": {}, "lists_not_ok": list(not_ok)}, f)
        h = hashlib.sha256(b"other" if break_hash else b"data").hexdigest()
        with open(os.path.join(d, "FILES.sha256"), "w", encoding="utf-8", newline="\n") as f:
            f.write("%s  x.bin\n" % h)
    return fill


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="acc2_")
        self.build = os.path.join(self.tmp, "build")
        self.runs = os.path.join(self.tmp, "runs")
        self.ledger = os.path.join(self.tmp, "eval_ledger.jsonl")
        self.token = os.path.join(self.tmp, "access_token")
        self.work = os.path.join(self.tmp, "work")
        with open(self.token, "w") as f:
            f.write("not-a-token")
        os.makedirs(self.runs)
        # invented originals: an inputs folder with its manifest, one weight file, a licence file
        self.inputs = os.path.join(self.tmp, "inputs")
        self.weights = os.path.join(self.tmp, "weights")
        self.license = os.path.join(self.tmp, "agreement.pdf")
        os.makedirs(self.inputs)
        os.makedirs(self.weights)
        files = {"p6_code.tar.gz": b"tarball", "cases.npz": b"cases", "split.json": b"split"}
        for n, b in files.items():
            with open(os.path.join(self.inputs, n), "wb") as f:
                f.write(b)
        with open(os.path.join(self.inputs, "DATA_MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
            f.write("%s  nvidia/%s\n%s  p6/cases.npz\n%s  p6/split.json\n"
                    % (digest(b"weights"), WNAME, digest(b"cases"), digest(b"split")))
        with open(os.path.join(self.inputs, "dataset-metadata.json"), "w") as f:
            f.write('{"id": "first-account/ideaa-p6-study-inputs"}')
        with open(os.path.join(self.weights, WNAME), "wb") as f:
            f.write(b"weights")
        with open(self.license, "wb") as f:
            f.write(b"agreement")
        self.saved = (P.account2_name, P.read_quota, A2.LOG, A2.notebook_values, A2.LICENSE_SHA256)
        P.account2_name = lambda env: NAME
        P.read_quota = lambda env=None: 30.0
        A2.LOG = os.path.join(self.tmp, "account2.log")
        A2.notebook_values = lambda: {"REGISTERED": {"weights_sha256": digest(b"weights")}, "WEIGHTS_NAME": WNAME,
                                      "KNOWN_TARBALL_SHA256": digest(b"tarball")}
        A2.LICENSE_SHA256 = digest(b"agreement")

    def tearDown(self):
        P.account2_name, P.read_quota, A2.LOG, A2.notebook_values, A2.LICENSE_SHA256 = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def push_tool(self, *args):
        """(exit code, printed text) of push_e2_a0.main with the temporary folders."""
        argv = ["push_e2_a0.py"] + list(args) + ["--build-root", self.build, "--runs-root", self.runs,
                                                  "--ledger", self.ledger]
        buf, old = io.StringIO(), sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(buf):
                try:
                    rc = P.main()
                except SystemExit as e:
                    rc = e.code
        finally:
            sys.argv = old
        return rc, buf.getvalue()

    def rows(self):
        if not os.path.isfile(self.ledger):
            return []
        return [json.loads(l) for l in open(self.ledger, encoding="utf-8") if l.strip()]

    def pushes(self):
        return [r for r in self.rows() if r.get("event") in PUSHES]

    def args(self, k=6):
        return A2.argparse.Namespace(session=k, token_file=self.token, build_root=self.build, runs_root=self.runs,
                                     ledger=self.ledger, work=self.work, inputs_src=self.inputs,
                                     weights_src=self.weights, license_src=self.license)

    def call(self, fn, acc, k=6):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fn(acc, self.args(k))
        return rc, buf.getvalue()

    def serve_staged(self, change=None, extra=None):
        """A dataset download that returns the staged files (one of them changed, or one more, on demand)."""
        def fill(slug, folder):
            src = os.path.join(self.work, slug)
            for n in os.listdir(src):
                if n != "dataset-metadata.json":
                    shutil.copyfile(os.path.join(src, n), os.path.join(folder, n))
                    if n == change:
                        with open(os.path.join(folder, n), "ab") as f:
                            f.write(b"!")
            if extra:
                with open(os.path.join(folder, extra), "wb") as f:
                    f.write(b"more")
        return fill

    def verified_copies(self, acc):
        """stage, create and verify the private copies with the fake account."""
        self.assertEqual(self.call(A2.cmd_data_stage, acc)[0], 0)
        self.assertEqual(self.call(A2.cmd_data_create, acc)[0], 0)
        acc.served = self.serve_staged()
        rc, text = self.call(A2.cmd_data_verify, acc)
        self.assertEqual(rc, 0, text)
        acc.calls = []


class TestBuild(Base):
    def test_second_account_build_names_the_account_only_in_the_metadata(self):
        rc, text = self.push_tool("6", "--account2-token-file", self.token)
        self.assertEqual(rc, 0, text)
        md = json.load(open(os.path.join(self.build, "session6", "kernel-metadata.json"), encoding="utf-8"))
        self.assertEqual(md["id"], NAME + "/ideaa-e2-a0-s6")
        self.assertIs(md["is_private"], True)
        self.assertEqual(md["dataset_sources"], [NAME + "/ideaa-p6-study-inputs", NAME + "/ideaa-a0-released-weights"])
        raw = open(os.path.join(self.build, "session6.push_row.json"), encoding="utf-8").read()
        row = json.loads(raw)
        self.assertEqual(row["event"], "e2_a0_push_account2")
        self.assertEqual(row["kernel"], "ACCOUNT2/ideaa-e2-a0-s6")
        self.assertEqual(row["account"], "second")
        self.assertEqual(row["datasets"], ["ACCOUNT2/ideaa-p6-study-inputs", "ACCOUNT2/ideaa-a0-released-weights"])
        self.assertNotIn(NAME.lower(), raw.lower())
        self.assertNotIn(NAME.lower(), text.lower())
        self.assertIn("account2.py", text)

    def test_first_account_build_is_as_before(self):
        rc, text = self.push_tool("6")
        self.assertEqual(rc, 0, text)
        row = json.load(open(os.path.join(self.build, "session6.push_row.json"), encoding="utf-8"))
        self.assertEqual(row["event"], "e2_a0_push")
        self.assertEqual(row["kernel"], P.USER + "/ideaa-e2-a0-s6")
        self.assertNotIn("account", row)
        self.assertNotIn("datasets", row)
        md = json.load(open(os.path.join(self.build, "session6", "kernel-metadata.json"), encoding="utf-8"))
        self.assertEqual(md["id"], P.USER + "/ideaa-e2-a0-s6")
        self.assertEqual(md["dataset_sources"], P.DATASETS)          # the first account's two datasets, unchanged

    def test_record_once_and_only_with_the_options_of_the_build(self):
        self.assertEqual(self.push_tool("6", "--account2-token-file", self.token)[0], 0)
        rc, text = self.push_tool("6", "--record-push")              # the first account's way: refused
        self.assertEqual(rc, 2, text)
        self.assertIn("other account", text)
        self.assertEqual(self.rows(), [])
        rc, text = self.push_tool("6", "--account2-token-file", self.token, "--record-push")
        self.assertEqual(rc, 0, text)
        self.assertEqual([r["event"] for r in self.rows()], ["e2_a0_push_account2"])
        self.assertNotIn(NAME.lower(), open(self.ledger, encoding="utf-8").read().lower())
        rc, text = self.push_tool("6", "--account2-token-file", self.token, "--record-push")
        self.assertEqual(rc, 2, text)
        self.assertIn("already recorded", text)
        self.assertEqual(len(self.rows()), 1)

    def test_a_session_runs_under_one_account_only(self):
        with open(self.ledger, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"event": "e2_a0_push", "session": 5, "script_sha256": "x"}) + "\n")
            f.write(json.dumps({"event": "e2_a0_push_account2", "session": 6, "script_sha256": "y"}) + "\n")
        rc, text = self.push_tool("5", "--account2-token-file", self.token)
        self.assertEqual(rc, 2, text)
        self.assertIn("push row of the first account", text)
        rc, text = self.push_tool("6")
        self.assertEqual(rc, 2, text)
        self.assertIn("push row of the second account", text)
        self.assertFalse(os.path.exists(self.build))

    def test_the_token_file_must_exist_and_be_of_another_account(self):
        rc, text = self.push_tool("6", "--account2-token-file", os.path.join(self.tmp, "none"))
        self.assertEqual(rc, 2, text)
        P.account2_name = self.saved[0]                              # the real function, with a fake CLI answer

        class R(object):
            returncode, stdout = 0, "Configuration values from X\n- username: %s\n- auth_method: ACCESS_TOKEN\n" % P.USER
        old = P.subprocess.run
        P.subprocess.run = lambda *a, **k: R()
        try:
            rc, text = self.push_tool("6", "--account2-token-file", self.token)
        finally:
            P.subprocess.run = old
        self.assertEqual(rc, 2, text)
        self.assertIn("FIRST account", text)
        self.assertFalse(os.path.exists(os.path.join(self.build, "session6", "kernel-metadata.json")))


class TestPrivateCopies(Base):
    def setUp(self):
        Base.setUp(self)
        self.acc = Fake()

    def test_stage_copies_the_inputs_and_one_weight_file_with_the_agreement_and_the_notice(self):
        rc, text = self.call(A2.cmd_data_stage, self.acc)
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.acc.calls, [])                         # nothing is sent
        got = A2.staged(self.work)
        self.assertEqual(got["ideaa-p6-study-inputs"],
                         {"p6_code.tar.gz": digest(b"tarball"), "cases.npz": digest(b"cases"),
                          "split.json": digest(b"split"),
                          "DATA_MANIFEST.sha256": A2.sha256(os.path.join(self.inputs, "DATA_MANIFEST.sha256"))})
        self.assertEqual(got["ideaa-a0-released-weights"],
                         {WNAME: digest(b"weights"), "agreement.pdf": digest(b"agreement"),
                          "Notice.txt": digest(b"Licensed by NVIDIA Corporation under the NVIDIA Open Model License\n")})
        for slug in P.ACCOUNT2_DATASET_SLUGS:
            md = json.load(open(os.path.join(self.work, slug, "dataset-metadata.json"), encoding="utf-8"))
            self.assertEqual(md["id"], "%s/%s" % (NAME, slug))
            self.assertIn("PRIVATE", md["description"])
        self.assertNotIn(NAME.lower(), text.lower())
        rc, text = self.call(A2.cmd_data_stage, self.acc)            # never over a staged folder
        self.assertEqual(rc, 2, text)

    def test_stage_refuses_originals_that_are_not_the_known_ones(self):
        for path in (os.path.join(self.inputs, "p6_code.tar.gz"), os.path.join(self.inputs, "cases.npz"),
                     os.path.join(self.weights, WNAME), self.license):
            old = open(path, "rb").read()
            with open(path, "wb") as f:
                f.write(old + b"?")
            rc, text = self.call(A2.cmd_data_stage, self.acc)
            self.assertEqual(rc, 2, path + "\n" + text)
            self.assertFalse(os.path.exists(self.work), path)
            with open(path, "wb") as f:
                f.write(old)
        with open(os.path.join(self.inputs, "stray.bin"), "wb") as f:   # a file the manifest does not list
            f.write(b"x")
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 2)
        os.remove(os.path.join(self.inputs, "stray.bin"))
        shutil.copyfile(os.path.join(self.weights, WNAME), os.path.join(self.inputs, WNAME))   # a weight file there
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 2)
        self.assertFalse(os.path.exists(self.work))

    def test_create_is_private_and_only_for_what_does_not_exist(self):
        self.assertEqual(self.call(A2.cmd_data_create, self.acc)[0], 2)      # nothing staged
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 0)
        self.acc.data = {"ideaa-p6-study-inputs": "pending"}                # exists already, not ready
        rc, text = self.call(A2.cmd_data_create, self.acc)
        self.assertEqual(rc, 0, text)
        created = [c for c in self.acc.calls if c[:2] == ("datasets", "create")]
        self.assertEqual(created, [("datasets", "create", "-p", os.path.join(self.work, "ideaa-a0-released-weights"))])
        for c in self.acc.calls:
            self.assertFalse({"--public", "-u"} & set(c), c)
        self.assertNotIn(NAME.lower(), text.lower())
        self.assertNotIn(NAME.lower(), open(A2.LOG, encoding="utf-8").read().lower())
        self.acc.calls = []
        self.assertEqual(self.call(A2.cmd_data_create, self.acc)[0], 0)      # both exist: nothing created
        self.assertEqual([c for c in self.acc.calls if c[1] == "create"], [])

    def test_create_stops_on_an_unreadable_answer_or_a_refusal(self):
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 0)
        self.acc.data = {"ideaa-p6-study-inputs": None}                     # Kaggle does not answer
        self.assertEqual(self.call(A2.cmd_data_create, self.acc)[0], 3)
        self.assertEqual([c for c in self.acc.calls if c[1] == "create"], [])
        self.acc.data = {}
        self.acc.create_answer = (0, "Dataset creation error: something about %s" % NAME)
        rc, text = self.call(A2.cmd_data_create, self.acc)
        self.assertEqual(rc, 3, text)
        self.assertEqual(len([c for c in self.acc.calls if c[1] == "create"]), 1)   # stopped at the first one
        self.assertNotIn(NAME.lower(), text.lower())

    def test_create_refuses_folders_staged_for_another_account(self):
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 0)
        other = Fake()
        other.name = "Another-1"
        self.assertEqual(self.call(A2.cmd_data_create, other)[0], 2)
        self.assertEqual(other.calls, [])

    def test_verify_compares_every_file_and_records_without_the_name(self):
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 0)
        self.acc.served = self.serve_staged()
        self.assertEqual(self.call(A2.cmd_data_verify, self.acc)[0], 1)      # not created yet: not ready
        self.assertEqual(self.call(A2.cmd_data_create, self.acc)[0], 0)
        for served in (self.serve_staged(change="p6_code.tar.gz"), self.serve_staged(change=WNAME),
                       self.serve_staged(extra="stray.bin")):
            self.acc.served = served
            rc, text = self.call(A2.cmd_data_verify, self.acc)
            self.assertEqual(rc, 3, text)
            self.assertEqual(self.rows(), [])
        self.acc.served, self.acc.private = self.serve_staged(), "false"
        rc, text = self.call(A2.cmd_data_verify, self.acc)                   # equal files, but not private
        self.assertEqual(rc, 3, text)
        self.assertEqual(self.rows(), [])
        self.assertFalse(A2.datasets_verified(self.ledger, self.work))
        self.acc.private = "true"
        rc, text = self.call(A2.cmd_data_verify, self.acc)
        self.assertEqual(rc, 0, text)
        row = self.rows()[-1]
        self.assertEqual(row["event"], "account2_datasets_verified")
        self.assertIs(row["private"], True)
        self.assertEqual(sorted(row["datasets"]), ["ACCOUNT2/ideaa-a0-released-weights", "ACCOUNT2/ideaa-p6-study-inputs"])
        self.assertEqual(row["datasets"]["ACCOUNT2/ideaa-a0-released-weights"][WNAME], digest(b"weights"))
        self.assertTrue(A2.datasets_verified(self.ledger, self.work))
        for txt in (text, open(self.ledger, encoding="utf-8").read(), open(A2.LOG, encoding="utf-8").read()):
            self.assertNotIn(NAME.lower(), txt.lower())
        self.assertEqual(os.listdir(os.path.join(self.work, "_verify")), [])   # no downloaded copy is kept
        with open(os.path.join(self.work, "ideaa-p6-study-inputs", "cases.npz"), "ab") as f:
            f.write(b"!")                                            # the staged folder changed after the row
        self.assertFalse(A2.datasets_verified(self.ledger, self.work))

    def test_verify_compares_the_files_of_an_archive_that_kaggle_keeps_unpacked(self):
        members = {"STAGE_MANIFEST.sha256": b"manifest", "audit/a.py": b"print(1)\n", "audit/sub/b.json": b"{}"}
        tb = os.path.join(self.inputs, "p6_code.tar.gz")
        with tarfile.open(tb, "w:gz") as tf:                        # a real archive as the code package
            for n, b in members.items():
                ti = tarfile.TarInfo(n)
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
        known = A2.sha256(tb)
        A2.notebook_values = lambda: {"REGISTERED": {"weights_sha256": digest(b"weights")}, "WEIGHTS_NAME": WNAME,
                                      "KNOWN_TARBALL_SHA256": known}
        self.assertEqual(self.call(A2.cmd_data_stage, self.acc)[0], 0)
        self.assertEqual(self.call(A2.cmd_data_create, self.acc)[0], 0)

        def serve(change=None, extra=None, drop=None, archive_too=False):
            """A download in which the archive arrives as its files under p6_code/ (as Kaggle keeps it)."""
            def fill(slug, folder):
                src = os.path.join(self.work, slug)
                for n in os.listdir(src):
                    if n == "dataset-metadata.json":
                        continue
                    if n != "p6_code.tar.gz" or archive_too:
                        shutil.copyfile(os.path.join(src, n), os.path.join(folder, n))
                    if n == "p6_code.tar.gz":
                        for m, b in members.items():
                            if m != drop:
                                p = os.path.join(folder, "p6_code", *m.split("/"))
                                os.makedirs(os.path.dirname(p), exist_ok=True)
                                with open(p, "wb") as f:
                                    f.write(b + (b"!" if m == change else b""))
                        if extra:
                            with open(os.path.join(folder, "p6_code", extra), "wb") as f:
                                f.write(b"more")
            return fill

        for served in (serve(change="audit/a.py"), serve(extra="stray.py"), serve(drop="audit/sub/b.json"),
                       serve(archive_too=True)):
            self.acc.served = served
            rc, text = self.call(A2.cmd_data_verify, self.acc)
            self.assertEqual(rc, 3, text)
            self.assertEqual(self.rows(), [])
        self.acc.served = serve()
        rc, text = self.call(A2.cmd_data_verify, self.acc)
        self.assertEqual(rc, 0, text)
        row = self.rows()[-1]
        self.assertEqual(row["unpacked_by_kaggle"], {"ACCOUNT2/ideaa-p6-study-inputs": {"p6_code.tar.gz": 3}})
        self.assertEqual(row["datasets"]["ACCOUNT2/ideaa-p6-study-inputs"]["p6_code.tar.gz"], known)
        self.assertIn("archive", row["compared_with"])
        self.assertTrue(A2.datasets_verified(self.ledger, self.work))
        self.assertNotIn(NAME.lower(), (text + open(self.ledger, encoding="utf-8").read()).lower())
        self.assertEqual(os.listdir(os.path.join(self.work, "_verify")), [])


class TestSteps(Base):
    def setUp(self):
        Base.setUp(self)
        self.assertEqual(self.push_tool("6", "--account2-token-file", self.token)[0], 0)
        self.acc = Fake()
        self.verified_copies(self.acc)

    def test_push_records_and_masks(self):
        rc, text = self.call(A2.cmd_a0_push, self.acc)
        self.assertEqual(rc, 0, text)
        self.assertEqual([r["event"] for r in self.pushes()], ["e2_a0_push_account2"])
        self.assertIn("A0 session 6 pushed and recorded (second account)", text)
        push = [c for c in self.acc.calls if c[:2] == ("kernels", "push")][0]
        self.assertEqual(push, ("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", "--timeout",
                                str(P.PUSH_TIMEOUT_S)))
        rc, text = self.call(A2.cmd_a0_push, self.acc)               # never twice
        self.assertEqual(rc, 2, text)
        self.assertEqual(len(self.pushes()), 1)
        for txt in (text, open(A2.LOG, encoding="utf-8").read(), open(self.ledger, encoding="utf-8").read()):
            self.assertNotIn(NAME.lower(), txt.lower())

    def test_no_push_before_the_private_copies_are_verified(self):
        os.remove(self.ledger)                                       # no verification row
        rc, text = self.call(A2.cmd_a0_push, self.acc)
        self.assertEqual(rc, 2, text)
        self.assertIn("not verified", text)
        self.assertEqual(self.acc.calls, [])
        self.assertEqual(self.rows(), [])

    def test_no_push_of_a_session_that_reads_other_datasets(self):
        meta = os.path.join(self.build, "session6", "kernel-metadata.json")
        md = json.load(open(meta, encoding="utf-8"))
        md["dataset_sources"] = P.DATASETS                           # the first account's datasets
        with open(meta, "w", encoding="utf-8") as f:
            json.dump(md, f)
        rc, text = self.call(A2.cmd_a0_push, self.acc)
        self.assertEqual(rc, 2, text)
        self.assertEqual(self.acc.calls, [])
        self.assertEqual(self.pushes(), [])

    def test_no_push_when_the_kernel_exists_or_cannot_be_read(self):
        for st in ("RUNNING", "COMPLETE", None):
            self.acc.st = st
            rc, text = self.call(A2.cmd_a0_push, self.acc)
            self.assertEqual(rc, 2, text)
        self.assertEqual(self.acc.calls, [])
        self.assertEqual(self.pushes(), [])

    def test_a_push_that_kaggle_did_not_accept_is_not_recorded(self):
        self.acc.push_answer = (1, "403 - Forbidden for %s" % NAME)
        rc, text = self.call(A2.cmd_a0_push, self.acc)
        self.assertEqual(rc, 3, text)
        self.assertEqual(self.pushes(), [])
        self.assertNotIn(NAME.lower(), text.lower())
        self.assertIn("ACCOUNT2", text)

    def test_a_session_of_the_first_account_is_not_pushed_here(self):
        shutil.rmtree(self.build)
        self.assertEqual(self.push_tool("6")[0], 0)                  # built for the first account
        rc, text = self.call(A2.cmd_a0_push, self.acc)
        self.assertEqual(rc, 2, text)
        self.assertEqual(self.acc.calls, [])

    def collectable(self):
        self.assertEqual(self.call(A2.cmd_a0_push, self.acc)[0], 0)
        self.acc.st = "COMPLETE"

    def test_collect_accepts_a_complete_and_checked_download(self):
        self.collectable()
        self.acc.output = download()
        rc, text = self.call(A2.cmd_a0_collect, self.acc)
        self.assertEqual(rc, 0, text)
        self.assertIn("A0 session 6 downloaded and checked (second account)", text)
        final = os.path.join(self.runs, "session6", "attempt1")
        self.assertTrue(os.path.isfile(os.path.join(final, "e2a0_s6", "SESSION_MANIFEST.json")))
        self.assertFalse(os.path.exists(final + ".partial"))
        rc, text = self.call(A2.cmd_a0_collect, self.acc)            # never over an accepted download
        self.assertEqual(rc, 2, text)

    def test_collect_refuses_what_the_unattended_loop_refuses(self):
        self.collectable()
        final = os.path.join(self.runs, "session6", "attempt1")
        for fill, want in ((download(break_hash=True), 1), (download(session=7), 3), (download(status="PARTIAL"), 3),
                           (download(not_ok=["s1101_d17_p0.003"]), 3)):
            self.acc.output = fill
            rc, text = self.call(A2.cmd_a0_collect, self.acc)
            self.assertEqual(rc, want, text)
            self.assertFalse(os.path.exists(final), text)
        self.acc.st = "RUNNING"
        self.acc.output = download()
        rc, text = self.call(A2.cmd_a0_collect, self.acc)
        self.assertEqual(rc, 1, text)
        self.assertFalse(os.path.exists(final))

    def test_collect_needs_a_push_row_of_the_second_account(self):
        self.acc.st = "COMPLETE"
        self.acc.output = download()
        rc, text = self.call(A2.cmd_a0_collect, self.acc)
        self.assertEqual(rc, 2, text)
        self.assertFalse(os.path.exists(os.path.join(self.runs, "session6")))


class TestTheLoopOfTheFirstAccount(Base):
    def test_it_does_not_see_a_session_of_the_second_account(self):
        asked = []
        saved = (AD.CFG.eval_ledger, AD.kernel_status, AD.CFG.root)
        AD.CFG.eval_ledger = self.ledger
        AD.CFG.root = self.tmp
        AD.kernel_status = lambda slug: asked.append(slug) or "RUNNING"
        try:
            with open(self.ledger, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"event": "account2_datasets_verified", "account": "second"}) + "\n")
                f.write(json.dumps({"event": "e2_a0_push_account2", "session": 6, "account": "second"}) + "\n")
            AD.step_a0(5)
            self.assertEqual(asked, [])                              # nothing of the first account is pushed: no read
            with open(self.ledger, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"event": "e2_a0_push", "session": 5, "recorded_utc": "2026-12-12T06:55:00Z"}) + "\n")
                f.write(json.dumps({"event": "e2_a0_push_account2", "session": 7, "account": "second"}) + "\n")
            AD.step_a0(5)
            self.assertEqual(asked, ["ideaa-e2-a0-s5"])              # its own latest session, not 6 or 7
        finally:
            AD.CFG.eval_ledger, AD.kernel_status, AD.CFG.root = saved


class TestEvaluationSessions(unittest.TestCase):
    """A T4 evaluation session of fine-tuned models under the second account: its private copy of the models dataset,
    the build through kaggle_eval.py --account2, push, collect.  Synthetic project folder; no Kaggle call."""
    TASKS = "e2:A2_1101:s1101_d9_p0.001,e2:A2_1102:s1102_d9_p0.0015"
    SESS = "s2t001"

    def setUp(self):
        import eval_queue as Q
        import kaggle_eval as K
        import test_eval_queue as T
        self.Q, self.K = Q, K
        self.S = T.Synthetic()
        shutil.copy(os.path.join(A2.ROOT, "kaggle", "notebook_eval_models", "eval_models_kaggle.py"),
                    self.S.p("kaggle/notebook_eval_models/eval_models_kaggle.py"))
        self.ledger = self.S.ctx().eval_ledger
        self.work = os.path.join(self.S.root, "work2")
        self.license = os.path.join(self.S.root, "agreement.pdf")
        with open(self.license, "wb") as f:
            f.write(b"agreement")
        self.saved = (P.account2_name, P.read_quota, A2.LOG, A2.LICENSE_SHA256, A2.datasets_verified)
        P.account2_name = lambda env: NAME
        self.quota = 30.0
        P.read_quota = lambda env=None: self.quota
        A2.LOG = os.path.join(self.S.root, "account2.log")
        A2.LICENSE_SHA256 = digest(b"agreement")
        A2.datasets_verified = lambda ledger, work: True       # the copies of the inputs: TestPrivateCopies
        self.assertEqual(self.k("dataset", "--build"), 0)       # the first account's dataset, version 1
        self.assertEqual(self.k("dataset-recorded", "--folder", "kaggle/dataset_eval_models/build/v1"), 0)
        self.acc = Fake()
        self.change = self.extra = None
        self.acc.served = self.serve

    def tearDown(self):
        P.account2_name, P.read_quota, A2.LOG, A2.LICENSE_SHA256, A2.datasets_verified = self.saved
        self.S.close()

    def k(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.K.main(list(argv) + ["--root", self.S.root])

    def run2(self, fn, **kw):
        a = A2.argparse.Namespace(ledger=self.ledger, work=self.work, root=self.S.root, license_src=self.license,
                                  models_src=None, tasks=None, eval_session=self.SESS, token_file="x")
        for key, v in kw.items():
            setattr(a, key, v)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fn(self.acc, a)
        return rc, buf.getvalue()

    def rows(self, event=None):
        return [r for r in self.Q.read_jsonl(self.ledger) if event is None or r.get("event") == event]

    def serve(self, slug, folder):
        ver = [r for r in self.rows("account2_models_sent")][-1]["dataset_version"]
        src = A2.models_dir(self.work, ver)
        for n in os.listdir(src):
            if n != "dataset-metadata.json":
                shutil.copyfile(os.path.join(src, n), os.path.join(folder, n))
                if n == self.change:
                    with open(os.path.join(folder, n), "ab") as f:
                        f.write(b"!")
        if self.extra:
            with open(os.path.join(folder, self.extra), "wb") as f:
                f.write(b"more")

    def copy_ready(self):
        for fn in (A2.cmd_models_stage, A2.cmd_models_create, A2.cmd_models_verify):
            rc, text = self.run2(fn)
            self.assertEqual(rc, 0, text)
        self.acc.calls = []

    def no_name(self, *texts):
        for txt in texts + (open(self.ledger, encoding="utf-8").read(), open(A2.LOG, encoding="utf-8").read()):
            self.assertNotIn(NAME.lower(), txt.lower())

    def test_the_copy_of_the_models_is_staged_sent_once_and_compared(self):
        v1 = self.S.p("kaggle/dataset_eval_models/build/v1/x").rsplit(os.sep, 1)[0]
        bad = os.path.join(self.S.root, "tampered")
        shutil.copytree(v1, bad)
        with open(os.path.join(bad, "A2_1101__ema_fp16.safetensors"), "ab") as f:
            f.write(b"!")
        self.assertEqual(self.run2(A2.cmd_models_stage, models_src=bad)[0], 2)      # not the files of the ledger row
        self.assertEqual(self.run2(A2.cmd_models_verify)[0], 2)                     # nothing staged
        rc, text = self.run2(A2.cmd_models_stage)
        self.assertEqual(rc, 0, text)
        d = A2.models_dir(self.work, 1)
        sums = self.rows("kaggle_eval_dataset")[-1]["sha256sums"]
        self.assertEqual(sorted(os.listdir(d)), sorted(list(sums) + ["SHA256SUMS", "agreement.pdf",
                                                                      "dataset-metadata.json"]))
        self.assertEqual(json.load(open(os.path.join(d, "dataset-metadata.json")))["id"], NAME + "/" + A2.MODELS_SLUG)
        self.assertEqual(self.run2(A2.cmd_models_stage)[0], 2)                      # staged already
        self.assertEqual(self.run2(A2.cmd_models_verify)[0], 2)                     # not sent yet
        rc, text = self.run2(A2.cmd_models_create)
        self.assertEqual(rc, 0, text)
        self.assertEqual([c[:2] for c in self.acc.calls if c[1] in ("create", "version")], [("datasets", "create")])
        rc, text = self.run2(A2.cmd_models_create)                                  # never twice
        self.assertEqual((rc, len(self.rows("account2_models_sent"))), (0, 1), text)
        self.assertEqual(len([c for c in self.acc.calls if c[1] in ("create", "version")]), 1)
        self.assertEqual(A2.models_copy(self.ledger, self.work), (None, None))      # sent, not compared yet
        for attr, val in (("change", "A2_1101__ema_fp16.safetensors"), ("extra", "more.bin")):
            setattr(self, attr, val)
            self.assertEqual(self.run2(A2.cmd_models_verify)[0], 3)
            setattr(self, attr, None)
        self.acc.private = "false"
        self.assertEqual(self.run2(A2.cmd_models_verify)[0], 3)
        self.acc.private = "true"
        self.assertEqual(self.rows("account2_models_verified"), [])
        rc, text = self.run2(A2.cmd_models_verify)
        self.assertEqual(rc, 0, text)
        ver, files = A2.models_copy(self.ledger, self.work)
        self.assertEqual((ver, files), (1, A2.models_staged(self.work, 1)))
        self.assertFalse(os.listdir(os.path.join(self.work, "_verify")))            # the download is not kept
        self.no_name(text)
        # a later version of the dataset: the next version of the same private dataset, unknown until compared
        last = {k: v for k, v in self.rows("kaggle_eval_dataset")[-1].items() if k not in ("event", "time_utc", "by")}
        self.Q.append_eval(self.S.ctx(), "kaggle_eval_dataset", **dict(last, version=2))
        self.assertEqual(self.run2(A2.cmd_models_stage)[0], 0)
        self.assertEqual(self.run2(A2.cmd_models_create)[0], 0)
        self.assertEqual([c[1] for c in self.acc.calls if c[1] in ("create", "version")], ["create", "version"])
        self.assertEqual(A2.models_copy(self.ledger, self.work), (None, None))
        self.assertEqual(self.run2(A2.cmd_models_verify)[0], 0)
        self.assertEqual(A2.models_copy(self.ledger, self.work)[0], 2)
        with open(os.path.join(A2.models_dir(self.work, 2), "LICENSE_NOTE.txt"), "ab") as f:
            f.write(b"!")                                                           # the staged folder changed since
        self.assertEqual(A2.models_copy(self.ledger, self.work), (None, None))

    def test_the_models_copy_of_one_account_does_not_count_for_the_other(self):
        """The second and the third account share the event names; a row counts only for the account of its `dataset`
        field (2026-12-14: before, the third account would have been refused a copy 'sent already' by the second)."""
        self.assertEqual(self.run2(A2.cmd_models_stage)[0], 0)
        self.assertEqual(self.run2(A2.cmd_models_create)[0], 0)
        self.assertEqual(self.run2(A2.cmd_models_verify)[0], 0)
        self.assertEqual(A2.models_copy(self.ledger, self.work)[0], 1)              # the second account's copy
        work3 = os.path.join(self.S.root, "work3")
        old = P.ACCOUNT2_LABEL
        P.ACCOUNT2_LABEL = "ACCOUNT3"
        try:
            self.assertEqual(A2.models_copy(self.ledger, work3), (None, None))      # nothing of the third account yet
            self.assertEqual(self.run2(A2.cmd_models_verify, work=work3)[0], 2)     # not staged, not sent
            self.assertEqual(self.run2(A2.cmd_models_stage, work=work3)[0], 0)
            self.assertEqual(A2.models_copy(self.ledger, work3), (None, None))      # staged, equal files: still nothing
            self.assertEqual(self.run2(A2.cmd_models_verify, work=work3)[0], 2)     # the other account's 'sent' row
            n = len([c for c in self.acc.calls if c[1] in ("create", "version")])
            rc, text = self.run2(A2.cmd_models_create, work=work3)
            self.assertEqual(rc, 0, text)
            self.assertEqual(len([c for c in self.acc.calls if c[1] in ("create", "version")]), n + 1)   # really sent
            self.assertEqual(A2.models_copy(self.ledger, work3), (None, None))      # sent, not compared yet
            self.assertEqual(self.run2(A2.cmd_models_verify, work=work3)[0], 0)
            self.assertEqual(A2.models_copy(self.ledger, work3)[0], 1)
            self.assertEqual([r["dataset"].split("/")[0] for r in self.rows("account2_models_verified")],
                             ["ACCOUNT2", "ACCOUNT3"])
        finally:
            P.ACCOUNT2_LABEL = old
        self.assertEqual(A2.models_copy(self.ledger, self.work)[0], 1)              # the second account's is untouched

    def test_build_is_of_the_second_account_only_and_claims_its_pairs(self):
        rc, text = self.run2(A2.cmd_eval_build, tasks=self.TASKS, eval_session=None)
        self.assertEqual(rc, 2, text)                                               # no compared copy
        self.copy_ready()
        self.assertEqual(self.run2(A2.cmd_eval_build, tasks="e2:A0:s1101_d9_p0.001", eval_session=None)[0], 2)
        self.assertEqual(self.k("t4", "--account2", "--tasks", self.TASKS, "--quota-h", "30", "--build"), 2)
        for bad in ("e3a:A0", "e1:A3_1101", "e3b:A3_1101", "e2:A3_1101_T4d:s1101_d9_p0.003"):
            self.assertEqual(self.k("t4", "--account2", "--tasks", bad, "--quota-h", "30", "--build",
                                    "--dataset-ready"), 2, bad)      # E2 pairs and E3a of fine-tuned models only
        self.assertEqual(self.k("t4", "--account2", "--tasks", self.TASKS, "--build", "--dataset-ready"), 3)  # quota
        self.assertEqual(self.rows("kaggle_eval_built_account2"), [])
        rc, text = self.run2(A2.cmd_eval_build, tasks=self.TASKS, eval_session=None)
        self.assertEqual(rc, 0, text)
        row = self.rows("kaggle_eval_built_account2")[-1]
        self.assertEqual((row["session"], row["kernel"], row["account"], row["mode"]),
                         (self.SESS, "ACCOUNT2/ideaa-evalm-s2t001", "second", "t4"))
        self.assertEqual(sorted(row["e2_pairs"]), ["A2_1101:s1101_d9_p0.001", "A2_1102:s1102_d9_p0.0015"])
        md = json.load(open(self.S.p(row["folder"] + "/kernel-metadata.json"), encoding="utf-8"))
        self.assertEqual((md["id"], md["is_private"], md["enable_gpu"]), ("ACCOUNT2/ideaa-evalm-s2t001", True, True))
        self.assertEqual(md["dataset_sources"], ["ACCOUNT2/ideaa-p6-study-inputs", "ACCOUNT2/ideaa-p6-eval-models"])
        st = self.Q.eval_state(self.S.ctx())
        self.assertTrue(all(st["claimed"].get(p) == self.SESS for p in row["e2_pairs"]))
        # the first account does not see the session, keeps its own one-at-a-time rule, and never takes its pairs
        self.assertNotIn(self.SESS, self.K.sessions(self.S.ctx())["built"])
        self.assertIn(self.SESS, self.K.sessions(self.S.ctx(), True)["built"])
        self.assertEqual(self.rows("kaggle_eval_built"), [])
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30"), 0)
        first = self.rows("kaggle_eval_built")[-1]
        self.assertFalse(set(first["e2_pairs"]) & set(row["e2_pairs"]))
        self.assertTrue(first["kernel"].startswith(self.K.USER + "/"))
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30", "--session", "t002"), 3)
        # one evaluation session at a time under the second account too
        rc, text = self.run2(A2.cmd_eval_build, tasks="e2:A2_1102:s1102_d9_p0.001", eval_session=None)
        self.assertEqual(rc, 3, text)
        self.assertEqual(self.k("abandon", "--account2", "--session", self.SESS, "--reason", "test"), 0)
        self.assertFalse(set(row["e2_pairs"]) & set(self.Q.eval_state(self.S.ctx())["claimed"]))
        self.no_name(text)

    def test_e3a_of_a_fine_tuned_model_runs_under_the_second_account_and_a_task_runs_once(self):
        self.copy_ready()
        rc, text = self.run2(A2.cmd_eval_build, tasks="e3a:A0", eval_session=None)       # the released model: never
        self.assertEqual(rc, 2, text)
        self.assertEqual(self.rows("kaggle_eval_built_account2"), [])
        rc, text = self.run2(A2.cmd_eval_build, tasks="e3a:A3_1101,e3a:A2_1101,e2:A2_1101:s1101_d9_p0.001",
                             eval_session=None)
        self.assertEqual(rc, 0, text)
        row = self.rows("kaggle_eval_built_account2")[-1]
        self.assertEqual(sorted(row["task_ids"]), ["e2__A2_1101__s1101_d9_p0.001", "e3a__A2_1101", "e3a__A3_1101"])
        self.assertEqual((row["e2_pairs"], row["account"], row["mode"]), (["A2_1101:s1101_d9_p0.001"], "second", "t4"))
        self.assertEqual(sorted(row["models_table"]), ["A2_1101", "A3_1101"])
        md = json.load(open(self.S.p(row["folder"] + "/kernel-metadata.json"), encoding="utf-8"))
        self.assertEqual(md["dataset_sources"], ["ACCOUNT2/ideaa-p6-study-inputs", "ACCOUNT2/ideaa-p6-eval-models"])
        self.assertTrue(md["is_private"])
        # the first account builds no task that is in an open session of the second account ...
        self.assertEqual(self.k("t4", "--session", "t001", "--tasks", "e3a:A3_1101", "--build", "--dataset-ready",
                                "--quota-h", "30"), 2)
        self.assertEqual(self.rows("kaggle_eval_built"), [])
        # ... and its automatic choice leaves those tasks out
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30"), 0)
        first = self.rows("kaggle_eval_built")[-1]
        self.assertFalse(set(row["task_ids"]) & set(first["task_ids"]))
        self.assertEqual(self.k("abandon", "--session", first["session"], "--reason", "test"), 0)
        # the other way round: a task in an open session of the first account is not built for the second
        self.assertEqual(self.k("abandon", "--account2", "--session", self.SESS, "--reason", "test"), 0)
        self.assertEqual(self.k("t4", "--session", "t002", "--tasks", "e3a:A3_1102", "--build", "--dataset-ready",
                                "--quota-h", "30"), 0)
        rc, text = self.run2(A2.cmd_eval_build, tasks="e3a:A3_1102", eval_session=None)
        self.assertEqual(rc, 2, text)
        self.assertEqual(len(self.rows("kaggle_eval_built_account2")), 1)
        rc, text = self.run2(A2.cmd_eval_build, tasks="e3a:A3_1101", eval_session=None)  # free again: built
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.rows("kaggle_eval_built_account2")[-1]["task_ids"], ["e3a__A3_1101"])
        self.no_name(text)

    def test_e3a_of_the_second_account_is_collected_as_a_common_task_row(self):
        self.copy_ready()
        rc, text = self.run2(A2.cmd_eval_build, tasks="e3a:A3_1101", eval_session=None)
        self.assertEqual(rc, 0, text)
        row = self.rows("kaggle_eval_built_account2")[-1]
        rc, text = self.run2(A2.cmd_eval_push)
        self.assertEqual(rc, 0, text)
        self.acc.st = "COMPLETE"
        tid = "e3a__A3_1101"
        table = json.loads(open(self.S.p(row["folder"] + "/eval_models_kaggle.py"), encoding="utf-8").read()
                           .split("TASKS = ", 1)[1].split("\nMODELS = ", 1)[0].replace("None", "null"))

        def fill(folder):
            res = os.path.join(folder, "evalm_" + self.SESS)
            f = os.path.join(res, "SEALED_DO_NOT_OPEN", tid, "e3a_A3_1101.json")
            os.makedirs(os.path.dirname(f))
            with open(f, "w") as h:
                h.write("{}")
            tasks = {tid: {"kind": "e3a", "label": "A3_1101", "status": "ok", "weights_sha256": "w",
                           "files_sha256": {"SEALED_DO_NOT_OPEN/%s/e3a_A3_1101.json" % tid: self.Q.sha256_file(f)}}}
            M = {"session": self.SESS, "code_manifest_sha256": self.Q.REGISTERED["code_manifest_sha256"],
                 "script_sha256_runtime": row["script_sha256"], "task_table": table, "tasks": tasks,
                 "models_table": row["models_table"], "lists_table": row["lists_table"],
                 "lists_json_sha256": row["lists_table"]["sha256"], "status": "DONE"}
            with open(os.path.join(res, "SESSION_MANIFEST.json"), "w", encoding="utf-8") as h:
                json.dump(M, h)
            with open(os.path.join(res, "FILES.sha256"), "w") as h:
                h.write("x\n")

        self.acc.output = fill
        rc, text = self.run2(A2.cmd_eval_collect)
        self.assertEqual(rc, 0, text)
        done = [r for r in self.rows("kaggle_eval_task_done") if r["task"] == tid]
        self.assertEqual([(r["session"], r["kind"], r["label"]) for r in done], [(self.SESS, "e3a", "A3_1101")])
        col = self.rows("kaggle_eval_collected_account2")
        self.assertEqual((len(col), col[0]["ok"], col[0]["not_ok"]), (1, [tid], []))
        self.assertEqual(self.rows("kaggle_eval_collected"), [])
        self.assertEqual(self.rows("e2_model_pair_done"), [])
        # done once: neither account builds it again
        self.assertEqual(self.k("t4", "--session", "t001", "--tasks", "e3a:A3_1101", "--build", "--dataset-ready",
                                "--quota-h", "30"), 2)
        rc, text2 = self.run2(A2.cmd_eval_build, tasks="e3a:A3_1101", eval_session=None)
        self.assertEqual(rc, 2, text2)
        self.no_name(text, text2)

    def built(self):
        self.copy_ready()
        rc, text = self.run2(A2.cmd_eval_build, tasks=self.TASKS, eval_session=None)
        self.assertEqual(rc, 0, text)
        return self.rows("kaggle_eval_built_account2")[-1]

    def test_push_only_when_everything_holds_and_the_name_stays_in_the_build_folder(self):
        row = self.built()
        meta = self.S.p(row["folder"] + "/kernel-metadata.json")
        pushes = lambda: [c for c in self.acc.calls if c[:2] == ("kernels", "push")]      # noqa: E731
        self.acc.st = "RUNNING"                                                       # the kernel exists already
        self.assertEqual(self.run2(A2.cmd_eval_push)[0], 2)
        self.acc.st = "NOT_FOUND"
        self.quota = 5.0                                                              # not enough quota
        self.assertEqual(self.run2(A2.cmd_eval_push)[0], 2)
        self.quota = 30.0
        self.Q.append_eval(self.S.ctx(), "e2_a0_push_account2", session=6, account="second")
        rc, text = self.run2(A2.cmd_eval_push)                                        # an A0 session may still run
        self.assertEqual(rc, 2, text)
        self.S.p("runs/e2_a0/session6/attempt1/x")                                    # makes the folder: downloaded
        note = os.path.join(A2.models_dir(self.work, 1), "LICENSE_NOTE.txt")
        keep = open(note, "rb").read()
        with open(note, "ab") as f:
            f.write(b"!")                                                             # the staged copy changed
        self.assertEqual(self.run2(A2.cmd_eval_push)[0], 2)
        with open(note, "wb") as f:
            f.write(keep)
        self.assertEqual(self.run2(A2.cmd_eval_push, eval_session="s2t009")[0], 2)    # no such session
        self.assertEqual(pushes(), [])
        self.assertNotIn(NAME, open(meta, encoding="utf-8").read())
        rc, text = self.run2(A2.cmd_eval_push)
        self.assertEqual(rc, 0, text)
        self.assertEqual(pushes(), [("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", "--timeout",
                                     str(self.K.PUSH_TIMEOUT_S))])
        md = json.load(open(meta, encoding="utf-8"))
        self.assertEqual(md["id"], NAME + "/ideaa-evalm-s2t001")
        self.assertEqual(md["dataset_sources"], [NAME + "/ideaa-p6-study-inputs", NAME + "/ideaa-p6-eval-models"])
        push = self.rows("kaggle_eval_push_account2")
        self.assertEqual([(r["session"], r["account"], r["quota_h_at_push"]) for r in push], [(self.SESS, "second", 30.0)])
        self.assertEqual(self.rows("kaggle_eval_push"), [])                           # the first account's loop is blind
        self.assertEqual(self.run2(A2.cmd_eval_push)[0], 2)                           # never twice
        self.assertEqual(len(pushes()), 1)
        self.no_name(text)

    def test_collect_records_the_pairs_through_the_reviewed_tool(self):
        row = self.built()
        self.assertEqual(self.run2(A2.cmd_eval_collect)[0], 2)                        # not pushed
        self.assertEqual(self.run2(A2.cmd_eval_push)[0], 0)
        self.acc.st = "RUNNING"
        self.assertEqual(self.run2(A2.cmd_eval_collect)[0], 1)
        self.acc.st = "COMPLETE"
        tid = sorted(row["task_ids"])[0]
        lab, key = tid.split("__")[1:3]
        table = json.loads(open(self.S.p(row["folder"] + "/eval_models_kaggle.py"), encoding="utf-8").read()
                           .split("TASKS = ", 1)[1].split("\nMODELS = ", 1)[0].replace("None", "null"))

        def output(with_sums):
            def fill(folder):
                res = os.path.join(folder, "evalm_" + self.SESS)
                f = os.path.join(res, "SEALED_DO_NOT_OPEN", tid, "x.json")
                os.makedirs(os.path.dirname(f))
                with open(f, "w") as h:
                    h.write("{}")
                tasks = {tid: {"kind": "e2", "label": lab, "key": key, "status": "ok", "weights_sha256": "w",
                               "files_sha256": {"SEALED_DO_NOT_OPEN/%s/x.json" % tid: self.Q.sha256_file(f)}}}
                M = {"session": self.SESS, "code_manifest_sha256": self.Q.REGISTERED["code_manifest_sha256"],
                     "script_sha256_runtime": row["script_sha256"], "task_table": table, "tasks": tasks,
                     "models_table": row["models_table"], "lists_table": row["lists_table"],
                     "lists_json_sha256": row["lists_table"]["sha256"], "status": "PARTIAL"}
                with open(os.path.join(res, "SESSION_MANIFEST.json"), "w", encoding="utf-8") as h:
                    json.dump(M, h)
                if with_sums:
                    with open(os.path.join(res, "FILES.sha256"), "w") as h:
                        h.write("x\n")
            return fill

        self.acc.output = output(False)
        self.assertEqual(self.run2(A2.cmd_eval_collect)[0], 1)                        # incomplete download
        self.assertTrue(os.path.isdir(self.S.p("runs/kaggle_eval/s2t001/attempt1.partial/x").rsplit(os.sep, 1)[0]))
        self.acc.output = output(True)
        rc, text = self.run2(A2.cmd_eval_collect)
        self.assertEqual(rc, 0, text)
        done = [r for r in self.rows("e2_model_pair_done") if r.get("job") == "kaggle:" + self.SESS]
        self.assertEqual([(r["label"], r["key"], r["gpu"]) for r in done], [(lab, key, "Tesla T4")])
        col = self.rows("kaggle_eval_collected_account2")
        self.assertEqual((len(col), col[0]["ok"], len(col[0]["released"])), (1, [tid], 1))
        self.assertEqual(self.rows("kaggle_eval_collected"), [])
        st = self.Q.eval_state(self.S.ctx())
        self.assertEqual({p for p, s in st["claimed"].items() if s == self.SESS}, {"%s:%s" % (lab, key)})
        self.assertEqual(self.run2(A2.cmd_eval_collect)[0], 2)                        # closed
        self.no_name(text)

    def test_pull_keeps_only_the_source(self):
        self.built()
        self.assertEqual(self.run2(A2.cmd_eval_push)[0], 0)

        def pulled(folder):
            for n, b in (("ideaa-evalm-s2t001.py", b"code"), ("kernel-metadata.json", NAME.encode())):
                with open(os.path.join(folder, n), "wb") as f:
                    f.write(b)
        self.acc.pulled = pulled
        rc, text = self.run2(A2.cmd_eval_pull)
        self.assertEqual(rc, 0, text)
        self.assertEqual(os.listdir(self.S.p("runs/kaggle_eval/s2t001/pulled/x").rsplit(os.sep, 1)[0]),
                         ["eval_models_kaggle.py"])
        self.no_name(text)


class TestOneGpuSessionAtATime(Base):
    def test_no_a0_session_is_pushed_while_an_evaluation_session_of_the_account_is_open(self):
        self.assertEqual(self.push_tool("6", "--account2-token-file", self.token)[0], 0)
        acc = Fake()
        self.verified_copies(acc)
        with open(self.ledger, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"event": "kaggle_eval_built_account2", "session": "s2t001", "mode": "t4"}) + "\n")
        rc, text = self.call(A2.cmd_a0_push, acc)
        self.assertEqual(rc, 2, text)
        self.assertIn("one GPU session at a time", text)
        self.assertEqual([c for c in acc.calls if c[:2] == ("kernels", "push")], [])
        with open(self.ledger, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"event": "kaggle_eval_collected_account2", "session": "s2t001"}) + "\n")
        rc, text = self.call(A2.cmd_a0_push, acc)
        self.assertEqual(rc, 0, text)


if __name__ == "__main__":
    unittest.main()
