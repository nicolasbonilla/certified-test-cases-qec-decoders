# -*- coding: utf-8 -*-
"""
test_auto_dispatch.py -- synthetic tests of orchestrator/tools/auto_dispatch.py.  Every external call (run(): the Kaggle
CLI and the tools; kernel_status) is mocked; every ledger lives in a temporary folder (test_eval_queue.Synthetic); the
real orchestrator ledgers are never touched.  One test (or more) per review item.

    python -B orchestrator/tools/test_auto_dispatch.py
"""
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import auto_dispatch as AD  # noqa: E402
import eval_queue as Q  # noqa: E402
import test_eval_queue as T  # noqa: E402


class FakeRun(object):
    """rules: list of (substring that must appear in the joined command, handler(cmd, cwd) -> (rc, out))."""

    def __init__(self):
        self.rules, self.calls = [], []

    def on(self, sub, handler):
        self.rules.insert(0, (sub, handler))

    def __call__(self, cmd, cwd=None, timeout=1800):
        j = " ".join(cmd)
        self.calls.append(j)
        for sub, h in self.rules:
            if sub in j:
                return h(cmd, cwd)
        raise AssertionError("unexpected command: %s" % j)

    def called(self, sub):
        return [c for c in self.calls if sub in c]


class Base(unittest.TestCase):
    def setUp(self):
        self.S = T.Synthetic()
        self.root = self.S.root
        AD.CFG = AD.Cfg(self.root)
        AD.UNREADABLE.clear()
        AD.ASSUME_RUNNING.clear()
        AD.STATUS_CACHE.clear()
        AD.SPLIT_REFUSED.clear()
        self.fr = FakeRun()
        self.fr.on("kaggle_eval.py e1-split", lambda c, w: (0, "split"))    # split_upfront (2026-12-08)
        self._run, self._ks = AD.run, AD.kernel_status
        AD.run = self.fr
        self.status = {}
        AD.kernel_status = lambda slug: self.status.get(slug, "NOT_FOUND")
        self.ctx = Q.Ctx(self.root)

    def tearDown(self):
        AD.run, AD.kernel_status = self._run, self._ks
        self.S.close()

    def ev(self, event, **kw):
        Q.append_eval(self.ctx, event, **kw)

    def stopped(self, fn, *a):
        with self.assertRaises(AD.Stopped):
            fn(*a)
        self.assertTrue(os.path.exists(AD.CFG.stop))

    def dataset_row(self, models):
        self.ev("kaggle_eval_dataset", version=1, models={m: "0" * 64 for m in models}, lists=None, folder="x")


class TestCollect(Base):
    def push_session(self, s="c001"):
        self.ev("kaggle_eval_push", session=s, mode="cpu", kernel="%s/ideaa-evalm-%s" % (AD.USER, s))
        self.status["ideaa-evalm-%s" % s] = "COMPLETE"

    def output(self, status="DONE", with_sums=True):
        def h(cmd, cwd):
            part = cmd[cmd.index("-p") + 1]
            T.write(os.path.join(part, "evalm_c001", "SESSION_MANIFEST.json"), json.dumps({"status": status}))
            if with_sums:
                T.write(os.path.join(part, "evalm_c001", "FILES.sha256"), "")
            return 0, "Output file downloaded"
        return h

    def test_B1_session_with_tasks_not_done_stops(self):
        self.push_session()
        self.fr.on("kernels output", self.output(status="PARTIAL"))
        self.fr.on("kaggle_eval.py collect", lambda c, w: (0, "session c001: 0 task(s) recorded, 1 not done, 0 claim(s)"))
        self.stopped(AD.step_collect)

    def test_B1_done_session_is_collected(self):
        self.push_session()
        self.fr.on("kernels output", self.output())
        self.fr.on("kaggle_eval.py collect", lambda c, w: (0, "session c001: 1 task(s) recorded, 0 not done, 0 claim(s)"))
        AD.step_collect()
        self.assertFalse(os.path.exists(AD.CFG.stop))

    def test_M6_incomplete_download_kept_partial(self):
        self.push_session()
        self.fr.on("kernels output", self.output(with_sums=False))
        AD.step_collect()
        base = os.path.join(self.root, "runs", "kaggle_eval", "c001")
        self.assertTrue(os.path.isdir(os.path.join(base, "attempt1.partial")))
        self.assertFalse(os.path.exists(os.path.join(base, "attempt1")))
        self.assertFalse(self.fr.called("kaggle_eval.py collect"))

    def rl_session(self, hours_ago, s="c001"):
        t = (AD.now() - dt.timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.ev("kaggle_eval_push", session=s, mode="cpu", kernel="%s/ideaa-evalm-%s" % (AD.USER, s), time_utc=t)
        self.status["ideaa-evalm-%s" % s] = "RATE_LIMITED"
        AD.OUTPUT_PROBE.clear()

    def test_R3_rate_limited_old_session_is_probed_and_collected(self):
        self.rl_session(5)
        self.fr.on("kernels output", self.output())
        self.fr.on("kaggle_eval.py collect", lambda c, w: (0, "session c001: 1 task(s) recorded, 0 not done, 0 claim(s)"))
        AD.step_collect()
        self.assertTrue(self.fr.called("kaggle_eval.py collect"))
        self.assertFalse(os.path.exists(AD.CFG.stop))

    def test_R5_e1_session_probed_only_after_10_8_h(self):
        self.rl_session(5)
        self.ev("kaggle_eval_built", session="c001", mode="cpu", task_ids=["e1__A1_1101"])
        AD.step_collect()
        self.assertFalse(self.fr.called("kernels output"))
        AD.OUTPUT_PROBE.clear()
        self.rl_session(11, s="c002")
        self.ev("kaggle_eval_built", session="c002", mode="cpu", task_ids=["e1__A3_1101__p1"])
        self.fr.on("kernels output", lambda c, w: (1, "no output"))
        AD.step_collect()
        self.assertEqual([c for c in self.fr.called("kernels output") if "c002" in c] != [], True)
        self.assertFalse([c for c in self.fr.called("kernels output") if "evalm-c001" in c])

    def test_R3_rate_limited_young_session_not_probed(self):
        self.rl_session(1)
        AD.step_collect()
        self.assertFalse(self.fr.called("kernels output"))

    def test_R3_probe_without_output_retries_after_an_hour_only(self):
        self.rl_session(5)
        self.fr.on("kernels output", lambda c, w: (1, "no output"))
        AD.step_collect()
        AD.step_collect()                                               # same hour: not probed again
        self.assertEqual(len(self.fr.called("kernels output")), 1)
        self.assertFalse(os.path.exists(os.path.join(self.root, "runs", "kaggle_eval", "c001", "attempt1.partial")))
        self.assertFalse(self.fr.called("kaggle_eval.py collect"))
        AD.OUTPUT_PROBE["ideaa-evalm-c001"] = AD.now() - dt.timedelta(minutes=61)
        AD.step_collect()
        self.assertEqual(len(self.fr.called("kernels output")), 2)

    # ---- E1 parts (2026-12-08, c006): a FULL E1 stopped at the deadline becomes parts; anything else still stops
    def e1_output(self, tid, status, label="A3_1101"):
        def h(cmd, cwd):
            part = cmd[cmd.index("-p") + 1]
            M = {"status": "PARTIAL", "task_table": {"p0": [{"id": tid, "kind": "e1", "label": label}], "p1": []},
                 "tasks": {tid: {"kind": "e1", "label": label, "status": status}}}
            T.write(os.path.join(part, "evalm_c001", "SESSION_MANIFEST.json"), json.dumps(M))
            T.write(os.path.join(part, "evalm_c001", "FILES.sha256"), "")
            return 0, "Output file downloaded"
        return h

    def e1_collect(self, tid, status, split_label=None):
        def h(cmd, cwd):                                   # what kaggle_eval.py collect appends
            self.ev("kaggle_eval_collected", session="c001", ok=[], not_ok=[tid], not_ok_status={tid: status},
                    status="PARTIAL")
            if split_label:
                self.ev("e1_split_decided", label=split_label, parts=[{"part": "p1", "collections": ["h1"]}],
                        reason="auto")
            return 0, "session c001: 0 task(s) recorded, 1 not done, 0 claim(s) released, 0 duplicate(s) not recorded"
        return h

    def test_E1_killed_full_e1_with_split_goes_on(self):
        self.push_session()
        self.fr.on("kernels output", self.e1_output("e1__A3_1101", "killed_at_deadline"))
        self.fr.on("kaggle_eval.py collect", self.e1_collect("e1__A3_1101", "killed_at_deadline", "A3_1101"))
        AD.step_collect()
        self.assertFalse(os.path.exists(AD.CFG.stop))
        self.assertIn("recorded as split", open(AD.CFG.logfile, encoding="utf-8").read())

    def test_E1_killed_full_e1_without_split_stops(self):
        self.push_session()
        self.fr.on("kernels output", self.e1_output("e1__A3_1101", "killed_at_deadline"))
        self.fr.on("kaggle_eval.py collect", self.e1_collect("e1__A3_1101", "killed_at_deadline"))
        self.stopped(AD.step_collect)

    def test_E1_killed_part_stops(self):
        self.push_session()
        self.fr.on("kernels output", self.e1_output("e1__A3_1101__p2", "killed_at_deadline"))
        self.fr.on("kaggle_eval.py collect", self.e1_collect("e1__A3_1101__p2", "killed_at_deadline", "A3_1101"))
        self.stopped(AD.step_collect)

    def test_E1_full_e1_failed_otherwise_stops(self):
        self.push_session()
        self.fr.on("kernels output", self.e1_output("e1__A3_1101", "failed_rc"))
        self.fr.on("kaggle_eval.py collect", self.e1_collect("e1__A3_1101", "failed_rc", "A3_1101"))
        self.stopped(AD.step_collect)

    def test_m3_killed_full_e1_needs_partial_status_and_only_those_tasks(self):
        self.push_session()

        def out(cmd, cwd):                                 # one more task not ok than the collected row says
            part = cmd[cmd.index("-p") + 1]
            M = {"status": "PARTIAL", "task_table": {"p0": [{"id": "e1__A3_1101"}, {"id": "x"}], "p1": []},
                 "tasks": {"e1__A3_1101": {"kind": "e1", "label": "A3_1101", "status": "killed_at_deadline"},
                           "x": {"kind": "e3b", "label": "A0", "status": "failed_rc"}}}
            T.write(os.path.join(part, "evalm_c001", "SESSION_MANIFEST.json"), json.dumps(M))
            T.write(os.path.join(part, "evalm_c001", "FILES.sha256"), "")
            return 0, "Output file downloaded"
        self.fr.on("kernels output", out)
        self.fr.on("kaggle_eval.py collect", self.e1_collect("e1__A3_1101", "killed_at_deadline", "A3_1101"))
        self.stopped(AD.step_collect)

    def test_m3_pad_exceeded_still_logged(self):
        self.push_session()

        def out(cmd, cwd):
            r = self.e1_output("e1__A3_1101", "killed_at_deadline")(cmd, cwd)
            part = cmd[cmd.index("-p") + 1]
            p = os.path.join(part, "evalm_c001", "SESSION_MANIFEST.json")
            M = json.load(open(p, encoding="utf-8"))
            M["pad_exceeded"] = True
            T.write(p, json.dumps(M))
            return r
        self.fr.on("kernels output", out)
        self.fr.on("kaggle_eval.py collect", self.e1_collect("e1__A3_1101", "killed_at_deadline", "A3_1101"))
        AD.step_collect()
        self.assertFalse(os.path.exists(AD.CFG.stop))
        self.assertIn("PAD EXCEEDED", open(AD.CFG.logfile, encoding="utf-8").read())

    def test_m2_split_notes_logged_once(self):
        self.dataset_row(["A3_1101", "A2_1101", "A2_1102"])
        self.ev("e1_split_decided", label="A3_1101", parts=[{"part": "p1", "collections": ["h1", "d9_train", "d9_val",
                                                                                            "d9_test"]},
                                                          {"part": "p2", "collections": ["d11", "d13_c", "d13_heldout",
                                                                                         "d13_seen", "d21", "d17"]}])
        for s, p in (("c001", "p1"), ("c002", "p2")):
            self.ev("kaggle_eval_built", session=s, mode="cpu", task_ids=["e1__A3_1101__%s" % p],
                    e1_parts={"e1__A3_1101__%s" % p: [x["collections"] for x in [
                        {"collections": ["h1", "d9_train", "d9_val", "d9_test"]},
                        {"collections": ["d11", "d13_c", "d13_heldout", "d13_seen", "d21", "d17"]}]][p == "p2"]})
        self.ev("kaggle_eval_collected", session="c001", ok=["e1__A3_1101__p1"], not_ok=[], not_ok_status={})
        self.ev("kaggle_eval_task_done", task="e1__A3_1101__p1", kind="e1", label="A3_1101")
        self.ev("kaggle_eval_collected", session="c002", ok=[], not_ok=["e1__A3_1101__p2"],
                not_ok_status={"e1__A3_1101__p2": "killed_at_deadline"})
        self.ev("kaggle_eval_collected", session="c003", ok=[], not_ok=["e1__A2_1101"],
                not_ok_status={"e1__A2_1101": "failed_rc"})
        AD.step_e1_notes()
        AD.step_e1_notes()                                              # logged once
        log = open(AD.CFG.logfile, encoding="utf-8").read()
        self.assertEqual(log.count("e1__A3_1101__p2 (killed_at_deadline) not done; nothing more can be built"), 1)
        self.assertEqual(log.count("E1 of A2_1101 ended failed_rc and is not rebuilt automatically"), 1)
        self.assertNotIn("merge pending", log)
        self.ev("kaggle_eval_task_done", task="e1__A3_1101__p2", kind="e1", label="A3_1101")    # (later, done)
        AD.step_e1_notes()
        AD.step_e1_notes()
        log = open(AD.CFG.logfile, encoding="utf-8").read()
        self.assertEqual(log.count("E1 of A3_1101: all parts done, merge pending (python -B orchestrator/tools/"
                                   "merge_e1_parts.py --label A3_1101)"), 1)
        self.ev("e1_parts_merged", task="e1__A3_1101", label="A3_1101")
        AD.NOTED.clear()
        AD.step_e1_notes()
        self.assertEqual(open(AD.CFG.logfile, encoding="utf-8").read().count("merge pending"), 1)
        self.assertFalse(os.path.exists(AD.CFG.stop))

    def test_E1_split_with_real_kaggle_eval(self):
        """the real kaggle_eval.py collect (not mocked) records the split; auto_dispatch goes on; the next automatic
        CPU build is the first part."""
        import kaggle_eval as K
        nb = os.path.join(T.ROOT, "kaggle", "notebook_eval_models", "eval_models_kaggle.py")
        os.makedirs(os.path.join(self.root, "kaggle", "notebook_eval_models"), exist_ok=True)
        shutil.copy(nb, os.path.join(self.root, "kaggle", "notebook_eval_models", "eval_models_kaggle.py"))
        k = lambda *a: K.main(list(a) + ["--root", self.root])  # noqa: E731
        self.assertEqual(k("dataset", "--build"), 0)
        self.assertEqual(k("dataset-recorded", "--folder", "kaggle/dataset_eval_models/build/v1"), 0)
        self.ev("kaggle_eval_task_done", task="e1__A2_1101", kind="e1", label="A2_1101", key=None, session="x",
                files_sha256={}, path="x")
        self.assertEqual(k("cpu", "--session", "c001", "--build", "--dataset-ready"), 0)
        built = [r for r in Q.read_jsonl(self.ctx.eval_ledger) if r.get("event") == "kaggle_eval_built"][-1]
        self.assertEqual(built["task_ids"], ["e1__A3_1101"])
        self.assertEqual(k("recorded", "--session", "c001"), 0)
        self.status["ideaa-evalm-c001"] = "COMPLETE"
        table = json.loads(open(os.path.join(self.root, built["folder"], "eval_models_kaggle.py"), encoding="utf-8")
                           .read().split("TASKS = ", 1)[1].split("\nMODELS = ", 1)[0].replace("None", "null"))

        def out(cmd, cwd):
            part = cmd[cmd.index("-p") + 1]
            M = {"session": "c001", "code_manifest_sha256": Q.REGISTERED["code_manifest_sha256"],
                 "script_sha256_runtime": built["script_sha256"], "task_table": table, "status": "PARTIAL",
                 "tasks": {"e1__A3_1101": {"kind": "e1", "label": "A3_1101", "status": "killed_at_deadline",
                                           "files_sha256": {}}},
                 "models_table": built["models_table"], "lists_table": None}
            T.write(os.path.join(part, "evalm_c001", "SESSION_MANIFEST.json"), json.dumps(M))
            T.write(os.path.join(part, "evalm_c001", "FILES.sha256"), "")
            return 0, "Output file downloaded"

        def real(cmd, cwd):
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = K.main(cmd[cmd.index("collect"):] + ["--root", self.root])
            return rc, buf.getvalue()
        self.fr.on("kernels output", out)
        self.fr.on("kaggle_eval.py collect", real)
        AD.step_collect()
        self.assertFalse(os.path.exists(AD.CFG.stop))
        dec = [r for r in Q.read_jsonl(self.ctx.eval_ledger) if r.get("event") == "e1_split_decided"]
        self.assertEqual([d["label"] for d in dec], ["A3_1101"])
        self.assertEqual(k("cpu", "--session", "c002", "--build", "--dataset-ready"), 0)
        built = [r for r in Q.read_jsonl(self.ctx.eval_ledger) if r.get("event") == "kaggle_eval_built"][-1]
        self.assertEqual(built["task_ids"], ["e1__A3_1101__p1"])

    def test_m1_no_automatic_pull(self):
        self.push_session()
        self.fr.on("kernels output", self.output())
        self.fr.on("kaggle_eval.py collect", lambda c, w: (2, "REFUSED: ... run `python -m kaggle kernels pull x`"))
        self.stopped(AD.step_collect)
        self.assertFalse(self.fr.called("kernels pull"))


class TestModels(Base):
    def build_handler(self, labels, ver=2):
        def h(cmd, cwd):
            rel = "kaggle/dataset_eval_models/build/v%d" % ver
            T.write(os.path.join(self.root, rel, "MODELS_MANIFEST.json"),
                    json.dumps({"models": {l: {} for l in labels}}))
            T.write(os.path.join(self.root, rel, "dataset-metadata.json"), json.dumps({"id": AD.DATASET}))
            return 0, "built %s (9 files). Push it yourself" % rel.replace("/", os.sep)
        return h

    def test_B2_missing_label_not_packaged_stops_before_push(self):
        expected = sorted(Q.models(self.ctx))
        self.dataset_row(expected[1:])                                 # one verified label not in the dataset
        self.fr.on("kaggle_eval.py dataset --build", self.build_handler(expected[2:]))   # ... and not packaged
        self.stopped(AD.step_models)
        self.assertFalse(self.fr.called("datasets version"))

    def test_M2_version_needs_being_created(self):
        expected = sorted(Q.models(self.ctx))
        self.dataset_row(expected[1:])
        self.fr.on("kaggle_eval.py dataset --build", self.build_handler(expected))
        self.fr.on("datasets version", lambda c, w: (0, "something else"))
        self.stopped(AD.step_models)
        self.assertFalse(self.fr.called("dataset-recorded"))

    def test_M1_dataset_upload_timeout_stops(self):
        expected = sorted(Q.models(self.ctx))
        self.dataset_row(expected[1:])
        self.fr.on("kaggle_eval.py dataset --build", self.build_handler(expected))
        self.fr.on("datasets version", lambda c, w: (None, "TIMEOUT"))
        self.stopped(AD.step_models)

    def test_M3_and_m2_not_ready_is_not_a_stop(self):
        self.dataset_row(sorted(Q.models(self.ctx)))
        self.fr.on("datasets status", lambda c, w: (0, "already exists\n"))     # m2: "already" is not "ready"
        AD.step_models()
        self.assertFalse(self.fr.called("kaggle_eval.py cpu"))
        self.fr.on("datasets status", lambda c, w: (1, "ConnectionError: timed out"))   # M3: network error tolerated
        AD.step_models()
        self.fr.on("datasets status", lambda c, w: (0, "ready"))
        self.fr.on("kaggle_eval.py cpu", lambda c, w: (2, "REFUSED: Kaggle does not report the dataset x ready (y)"))
        AD.step_models()
        self.assertFalse(os.path.exists(AD.CFG.stop))


class TestCpu(Base):
    def test_M4_slots_counted_and_name(self):
        for s, st in (("c001", "RUNNING"), ("c002", "QUEUED"), ("c003", "COMPLETE")):
            self.ev("kaggle_eval_push", session=s, mode="cpu", kernel="%s/ideaa-evalm-%s" % (AD.USER, s))
            self.status["ideaa-evalm-%s" % s] = st
        AD.ASSUME_RUNNING.update({"c000": AD.now() + dt.timedelta(hours=1), "c099": AD.now() - dt.timedelta(hours=1)})
        self.assertEqual(AD.cpu_running(), 3)
        self.ev("kaggle_eval_built", session="c007", mode="cpu", task_ids=[])
        self.assertEqual(AD.next_session_name(), "c008")
        AD.ASSUME_RUNNING["c010"] = AD.now() + dt.timedelta(hours=1)
        AD.ASSUME_RUNNING["c011"] = AD.now() + dt.timedelta(hours=1)
        AD.fill_cpu_slots()                                             # 5 busy: nothing is built
        self.assertFalse(self.fr.called("kaggle_eval.py cpu"))

    def built(self, s, with_row=True, text="built kaggle/notebook_eval_models/build/%s. Push"):
        def h(cmd, cwd):
            folder = os.path.join(self.root, "kaggle", "notebook_eval_models", "build", s)
            T.write(os.path.join(folder, "kernel-metadata.json"), json.dumps({"is_private": True}))
            if with_row:
                self.ev("kaggle_eval_built", session=s, mode="cpu", task_ids=["e1__A3_1101"])
            return 0, text % s
        return h

    def test_m9_build_without_record_stops(self):
        self.fr.on("kaggle_eval.py cpu", self.built("c001", with_row=False))
        self.stopped(AD.fill_cpu_slots)
        self.assertFalse(self.fr.called("kernels push"))

    def test_M5_invalid_sources_record_then_stop(self):
        self.fr.on("kaggle_eval.py cpu", self.built("c001"))
        self.fr.on("kernels push", lambda c, w: (0, "Kernel version 1 successfully pushed. not valid dataset sources: x"))
        self.fr.on("kaggle_eval.py recorded", lambda c, w: (0, ""))
        self.stopped(AD.fill_cpu_slots)
        self.assertTrue(self.fr.called("kaggle_eval.py recorded"))

    def test_M1_push_timeout_stops_without_record(self):
        self.fr.on("kaggle_eval.py cpu", self.built("c001"))
        self.fr.on("kernels push", lambda c, w: (None, "TIMEOUT"))
        self.stopped(AD.fill_cpu_slots)
        self.assertFalse(self.fr.called("kaggle_eval.py recorded"))

    def test_M4_abandon_rc_checked(self):
        self.fr.on("kaggle_eval.py cpu", self.built("c001"))
        self.fr.on("kernels push", lambda c, w: (1, "409 maximum session count reached"))
        self.fr.on("kaggle_eval.py abandon", lambda c, w: (2, "REFUSED"))
        self.stopped(AD.fill_cpu_slots)


class TestA0(Base):
    def a0_pushed(self, k=2):
        self.ev("e2_a0_push", session=k)
        self.status["ideaa-e2-a0-s%d" % k] = "COMPLETE"

    def output(self, k, session=None, corrupt=False):
        def h(cmd, cwd):
            part = cmd[cmd.index("-p") + 1]
            res = os.path.join(part, "e2a0_s%d" % k)
            T.write(os.path.join(res, "SESSION_MANIFEST.json"), json.dumps(
                {"session": k if session is None else session, "status": "DONE", "lists_not_ok": []}))
            T.write(os.path.join(res, "x.txt"), "abc")
            h_ = hashlib.sha256(b"abc").hexdigest() if not corrupt else "0" * 64
            T.write(os.path.join(res, "FILES.sha256"), "%s  x.txt\n%s  SESSION_MANIFEST.json\n" % (
                h_, AD.sha256(os.path.join(res, "SESSION_MANIFEST.json"))))
            return 0, "downloaded"
        return h

    def test_m10_manifest_of_another_session_stops(self):
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2, session=3))
        self.stopped(AD.step_a0, 5)

    def test_m10_hash_mismatch_retries(self):
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2, corrupt=True))
        AD.step_a0(5)
        self.assertFalse(os.path.exists(os.path.join(self.root, "runs", "e2_a0", "session2", "attempt1")))
        self.assertFalse(self.fr.called("push_e2_a0.py"))

    def build_a0(self, text):
        def h(cmd, cwd):
            if "--record-push" in cmd:
                return 0, "appended"
            folder = os.path.join(self.root, "kaggle", "notebook_e2_a0", "build", "session3")
            T.write(os.path.join(folder, "kernel-metadata.json"), json.dumps({"is_private": True}))
            return 0, text
        return h

    def test_B3_quota_must_be_confirmed(self):
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2))
        self.fr.on("push_e2_a0.py", self.build_a0("!!! PRECONDITION NOT CHECKED: Kaggle quota could not be read."))
        AD.step_a0(5)
        self.assertFalse(self.fr.called("kernels push"))
        self.fr.on("push_e2_a0.py", self.build_a0("quota remaining 20.00 h >= required 11.25 h: ok\n"))
        self.fr.on("kernels push", lambda c, w: (0, "Kernel version 1 successfully pushed."))
        AD.step_a0(5)
        self.assertTrue(self.fr.called("kernels push"))
        self.assertTrue(self.fr.called("--record-push"))

    def test_B4_gpu_busy_blocks(self):
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2))
        T.write(os.path.join(self.root, "orchestrator", "ledger.jsonl"), json.dumps(
            {"event": "push", "job": "train-a3-s1101-f5-rep", "venue": "kaggle-t4x2"}) + "\n", "a")
        AD.step_a0(5)
        self.assertFalse(self.fr.called("push_e2_a0.py"))
        self.assertTrue(AD.gpu_busy())

    def test_B4_open_t4_session_blocks(self):
        self.ev("kaggle_eval_built", session="t001", mode="t4", task_ids=[])
        self.assertTrue(any("T4" in p for p in AD.gpu_busy()))

    def test_M1_next_kernel_must_not_exist(self):
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2))
        self.status["ideaa-e2-a0-s3"] = None                           # unreadable: not "does not exist"
        self.fr.on("kernels status", lambda c, w: (1, "HTTP 500 Server Error"))
        AD.step_a0(5)
        self.assertFalse(self.fr.called("push_e2_a0.py"))

    def test_R4_rate_limited_next_session_never_pushed(self):
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2))
        self.status["ideaa-e2-a0-s3"] = "RATE_LIMITED"
        self.fr.on("push_e2_a0.py", self.build_a0("quota remaining 20.00 h >= required 11.25 h: ok\n"))
        self.fr.on("kernels push", lambda c, w: (0, "Kernel version 1 successfully pushed."))
        AD.step_a0(5)
        self.assertFalse(self.fr.called("push_e2_a0.py"))
        self.assertFalse(self.fr.called("kernels push"))

    def test_R4_rate_limited_a0_session_probed_after_3h(self):
        t = (AD.now() - dt.timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.ev("e2_a0_push", session=2, recorded_utc=t)
        self.status["ideaa-e2-a0-s2"] = "RATE_LIMITED"
        self.status["ideaa-e2-a0-s3"] = "RATE_LIMITED"
        AD.OUTPUT_PROBE.clear()
        self.fr.on("kernels output", self.output(2))
        AD.step_a0(5)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "runs", "e2_a0", "session2", "attempt1")))
        self.assertFalse(self.fr.called("kernels push"))

    def test_N1_permission_denied_means_absent_only_if_never_pushed(self):
        # Kaggle CLI 2.2.4 answers a private kernel that does not exist with "Cannot access kernel ... Permission
        # 'kernels.get' was denied" (observed 2026-12-07 on ideaa-e2-a0-s4)
        self.a0_pushed(2)
        self.fr.on("kernels output", self.output(2))
        self.status["ideaa-e2-a0-s3"] = None
        self.fr.on("kernels status", lambda c, w: (1, "Cannot access kernel 'KAGGLE_ACCOUNT/ideaa-e2-a0-s3' "
                                                      "(Permission 'kernels.get' was denied). The most likely cause"))
        self.fr.on("push_e2_a0.py", self.build_a0("quota remaining 20.00 h >= required 11.25 h: ok\n"))
        self.fr.on("kernels push", lambda c, w: (0, "Kernel version 1 successfully pushed."))
        AD.step_a0(5)
        self.assertTrue(self.fr.called("kernels push"))


class TestLoopSafety(Base):
    def test_M7_lock_single_instance_and_stale(self):
        self.assertTrue(AD.acquire_lock())
        self.assertFalse(AD.acquire_lock())                             # this PID is alive
        AD.release_lock()
        T.write(AD.CFG.lock, "999999999 x\n")
        real = AD.pid_alive
        AD.pid_alive = lambda pid: False
        try:
            self.assertTrue(AD.acquire_lock())                          # stale lock replaced
        finally:
            AD.pid_alive = real
            AD.release_lock()

    def test_M7_stop_file_checked_every_cycle(self):
        T.write(AD.CFG.stop, "x")
        with self.assertRaises(AD.Stopped):
            AD.cycle(5)

    def test_M8_exception_stops(self):
        real = AD.step_notes
        AD.step_notes = lambda: (_ for _ in ()).throw(ValueError("boom"))
        try:
            self.assertEqual(AD.main(["--once", "--root", self.root, "--assume-running", ""]), 3)
        finally:
            AD.step_notes = real
        self.assertIn("ValueError", open(AD.CFG.stop, encoding="utf-8").read())
        self.assertFalse(os.path.exists(AD.CFG.lock))

    def test_M8_run_never_raises_on_timeout(self):
        AD.run = self._run
        rc, out = AD.run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=1)
        self.assertIsNone(rc)
        rc, out = AD.run([sys.executable, "-c", "print('\\u2248 ok')"])
        self.assertEqual(rc, 0)

    def test_m5_broken_ledger_line_stops(self):
        T.write(self.ctx.eval_ledger, "{broken\n", "a")
        self.stopped(AD.rows, self.ctx.eval_ledger)

    def test_m6_status_unreadable_two_hours_stops(self):
        AD.kernel_status = self._ks
        self.fr.on("kernels status", lambda c, w: (1, "ConnectionError"))
        self.assertIsNone(AD.kernel_status("ideaa-evalm-c001"))
        AD.UNREADABLE["ideaa-evalm-c001"] = AD.now() - dt.timedelta(hours=3)
        self.stopped(AD.kernel_status, "ideaa-evalm-c001")
        AD.UNREADABLE.clear()
        self.fr.on("kernels status", lambda c, w: (1, "404 Client Error: Not Found"))
        self.assertEqual(AD.kernel_status("ideaa-e2-a0-s9"), "NOT_FOUND")
        AD.STATUS_CACHE.clear()                                         # next cycle
        self.fr.on("kernels status", lambda c, w: (0, 'x has status "KernelWorkerStatus.RUNNING"'))
        self.assertEqual(AD.kernel_status("ideaa-e2-a0-s9"), "RUNNING")

    def test_R1_429_is_rate_limited_not_unreadable_and_status_cached(self):
        AD.kernel_status = self._ks
        AD.STATUS_CACHE.clear()
        self.fr.on("kernels status", lambda c, w: (1, "429 Client Error: Too Many Requests for url: https://x"))
        AD.RATE_LIMITED_THIS_CYCLE[0] = None
        self.assertEqual(AD.kernel_status("ideaa-evalm-c001"), "RATE_LIMITED")
        self.assertTrue(AD.RATE_LIMITED_THIS_CYCLE[0])
        AD.RATE_LIMITED_THIS_CYCLE[0] = None
        self.assertNotIn("ideaa-evalm-c001", AD.UNREADABLE)
        self.assertFalse(os.path.exists(AD.CFG.stop))
        self.fr.on("kernels status", lambda c, w: (0, 'x has status "KernelWorkerStatus.RUNNING"'))
        n0 = len(self.fr.called("kernels status"))
        self.assertEqual(AD.kernel_status("ideaa-evalm-c002"), "RUNNING")
        self.assertEqual(AD.kernel_status("ideaa-evalm-c002"), "RUNNING")
        self.assertEqual(len(self.fr.called("kernels status")) - n0, 1)    # read once per cycle
        AD.STATUS_CACHE.clear()

    def test_R2_rate_limited_cycle_pauses_without_stop(self):
        real = AD.step_notes

        def boom():
            raise AD.RateLimited("429 Client Error: Too Many Requests")
        AD.step_notes = boom
        try:
            self.assertEqual(AD.main(["--once", "--root", self.root, "--assume-running", ""]), 0)
        finally:
            AD.step_notes = real
        self.assertFalse(os.path.exists(AD.CFG.stop))
        self.assertFalse(os.path.exists(AD.CFG.lock))
        self.assertIn("rate limit", open(AD.CFG.logfile, encoding="utf-8").read())

    def test_S1_split_upfront_only_new_a3_a4_labels(self):
        AD.SPLIT_REFUSED.clear()
        self.dataset_row(["A1_1102", "A3_1101", "A3_1102", "A4_1102", "A4_1103"])
        self.ev("e1_split_decided", label="A3_1101", parts=[])
        self.ev("kaggle_eval_built", session="c050", mode="cpu", task_ids=["e1__A4_1103"])
        self.fr.on("kaggle_eval.py e1-split", lambda c, w: (0, "split"))
        AD.split_upfront()
        got = sorted(c.split("--label ")[1].split()[0] for c in self.fr.called("e1-split"))
        self.assertEqual(got, ["A3_1102", "A4_1102"])
        self.fr.on("kaggle_eval.py e1-split", lambda c, w: (2, "REFUSED: x"))
        self.ev("e1_split_decided", label="A3_1102", parts=[])
        n0 = len(self.fr.called("e1-split"))
        AD.split_upfront()
        AD.split_upfront()                                              # a refusal is tried once per process
        self.assertEqual(len(self.fr.called("e1-split")) - n0, 1)
        self.assertFalse(os.path.exists(AD.CFG.stop))
        AD.SPLIT_REFUSED.clear()

    def test_m3_preemption_note_rc_checked(self):
        T.write(self.ctx.train_ledger, json.dumps({"event": "verified", "job": "train-a1-s1101-ws2s"}) + "\n", "a")
        self.fr.on("preemption_note.py", lambda c, w: (1, "error"))
        self.stopped(AD.step_notes)

    def test_B3_quota_regex_empty_refresh(self):
        import push_e2_a0 as PA
        real = PA.subprocess.run

        class P(object):
            returncode, stdout = 0, "type  used  remaining  total  refreshAt\nGPU   3.20h  26.80h  30.00h\n"
        PA.subprocess.run = lambda *a, **k: P()
        try:
            self.assertEqual(PA.read_quota(), 26.8)
        finally:
            PA.subprocess.run = real

    def test_real_ledgers_untouched(self):
        real = os.path.join(T.ROOT, "orchestrator", "eval_ledger.jsonl")
        self.assertNotEqual(os.path.abspath(AD.CFG.eval_ledger), os.path.abspath(real))


if __name__ == "__main__":
    unittest.main(verbosity=2)
