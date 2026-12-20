# -*- coding: utf-8 -*-
"""
test_eval_queue.py -- synthetic unit tests of orchestrator/tools/eval_queue.py and of the Python blocks embedded in
gcp_kit/jobs/e2_model/job.sh (spec validation, A0 list records, post-run checks, PAIR_DONE.json), so that the contract
between the launcher and the VM job is checked without any cloud call, GPU or real result.  Every file used here is
synthetic (random bytes, invented hashes); nothing of the study is read except the frozen e2_ler.py (constants only),
cost_guard.py and study_settings.env/prices.json (copied into a temporary folder).

    python -B orchestrator/tools/test_eval_queue.py
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import eval_queue as Q  # noqa: E402

JOB_SH = os.path.join(ROOT, "gcp_kit", "jobs", "e2_model", "job.sh")
# The job mode the launcher is shipped with (checked in TestLanesJob); every other class tests the launcher in the
# one-pair-at-a-time mode, pinned here, so that its expectations do not depend on the mode in use.
SHIPPED = (Q.PREPARED_KIND, Q.THREADS_PER_WORKER, Q.PAIRS_AT_ONCE_D9, Q.D9_SPEEDUP,
           "A0SMOKE" if Q.PREPARED_KIND == "e2_model" else "A0LANES")
IN_FORCE = (Q.JOB_KIND, Q.SMOKE_LABEL)        # what a program started now uses (the Section 13 switch of eval_queue.py)
Q.JOB_KIND,Q.THREADS_PER_WORKER, Q.PAIRS_AT_ONCE_D9, Q.D9_SPEEDUP, Q.SMOKE_LABEL = "e2_model", 4, 1, 1.0, "A0SMOKE"
H64 = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731


def heredocs(path):
    """Python blocks of job.sh in order (between <<'PY' and PY)."""
    out, cur = [], None
    for line in open(path, encoding="utf-8").read().splitlines():
        if cur is None and re.search(r"<<'PY'", line):
            cur = []
        elif cur is not None and line == "PY":
            out.append("\n".join(cur) + "\n")
            cur = None
        elif cur is not None:
            cur.append(line)
    return out


def write(p, text, mode="w"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, mode, **({} if "b" in mode else {"encoding": "utf-8", "newline": "\n"})) as f:
        f.write(text)


class Synthetic(object):
    """A throw-away project folder with synthetic ledgers, A0 merge and models."""

    def __init__(self, a0_keys=None):
        self.root = tempfile.mkdtemp(prefix="evalq_")
        r = self.root
        shutil.copy(os.path.join(ROOT, "eval_programs", "e2_ler.py"), self.p("eval_programs/e2_ler.py"))
        for f in ("cost_guard.py", "study_settings.env"):
            shutil.copy(os.path.join(ROOT, "gcp_kit", f), self.p("gcp_kit/" + f))
        prices = json.load(open(os.path.join(ROOT, "gcp_kit", "prices.json"), encoding="utf-8"))
        prices["retrieved"] = dt.date.today().isoformat()
        write(self.p("gcp_kit/prices.json"), json.dumps(prices))
        write(self.p("gcp_kit/config.env"), 'GCLOUD_CONFIG="cfgtest"\nPROJECT_ID="proj-test"\nBUCKET="bk-test"\n'
                                              'BQ_BILLING_TABLE=""\n')
        write(self.p("gcp_kit/jobs/e2_model/job.sh"), "#!/bin/bash\n# %s\n" % Q.EVAL_SHIM_SHA256)
        shutil.copy(os.path.join(ROOT, "eval_shim", "sitecustomize.py"), self.p("eval_shim/sitecustomize.py"))
        write(self.p("osf_registration/DEVIATIONS_LOG.md"), "## 2026-12-12 â€” two evaluation VMs\n")
        rows = []
        gcp_jobs = ["train-%s-s%d%s-ws2s" % (arm, s, "" if arm in ("a1", "a2") else "-f5")
                    for s in Q.MAIN_SEEDS for arm in ("a1", "a2", "a3", "a4", "a5")]
        gcp_jobs += ["train-%s-s%d-f5-ws2s" % (arm, s) for s in Q.VAR_SEEDS for arm in ("a3l2sp", "a3pct")]
        for job in gcp_jobs:                       # synthetic local copies: content = the job name (sha = H64(job))
            write(self.p("runs/%s/attempt1/final/ema_fp16.safetensors" % job), job.encode(), "wb")
            write(self.p("runs/%s/attempt1/final/FINAL.json" % job), json.dumps(
                {"hashes": {"files_sha256": {"ema_fp16.safetensors": H64(job), "ema_fp32.pt": H64(job + "32")}}}))
            rows.append(self.verified(job, "gcp-l4x1-shared"))
        for s in Q.REP_SEEDS:
            for arm in ("a2", "a3"):
                job = "train-%s-s%d%s-rep" % (arm, s, "" if arm == "a2" else "-f5")
                w = os.urandom(64)
                write(self.p("runs/%s/attempt1/p6run/ckpt/final/ema_fp16.safetensors" % job), w, "wb")
                write(self.p("runs/%s/attempt1/p6run/ckpt/final/FINAL.json" % job), json.dumps(
                    {"hashes": {"files_sha256": {"ema_fp16.safetensors": hashlib.sha256(w).hexdigest()}}}))
                rows.append(self.verified(job, "kaggle-t4x2", sha=hashlib.sha256(w).hexdigest(),
                                          path="runs\\%s\\attempt1" % job))
        rows.append(self.verified("train-a3-s1100-f5-ws2s", "gcp-l4x1-shared"))          # pilot: never evaluated
        write(self.p("orchestrator/ledger.jsonl"), "".join(json.dumps(x) + "\n" for x in rows))
        write(self.p("gcp_kit/ledger.csv"), "")
        self.reg = Q.registered_lists(Q.Ctx(r))
        self.a0_keys = a0_keys if a0_keys is not None else [k for k, v in self.reg.items() if v[0] in (1101, 1102) and v[1] == 9]
        self.merge(self.a0_keys)

    def p(self, rel):
        full = os.path.join(self.root, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        return full

    @staticmethod
    def verified(job, venue, sha=None, path=None):
        return {"event": "verified", "job": job, "venue": venue, "path": path or "runs\\%s\\attempt1" % job,
                "info": {"files_sha256": {"ema_fp16.safetensors": sha or H64(job), "ema_fp32.pt": H64(job + "32")}}}

    def merge(self, keys):
        out = self.p("runs/e2_a0/merged/x").rsplit(os.sep, 1)[0]
        sealed = os.path.join(out, Q.SEALED)
        os.makedirs(sealed, exist_ok=True)
        lists = {"chunk": 65536, "lists": {}}
        files = {}
        for k in keys:
            s, d, p = self.reg[k]
            lists["lists"][k] = {"seed": s, "d": d, "p": p, "n_chunks": 2, "chunk_sha256": [H64(k + str(i)) for i in range(4)]}
            # a tiny synthetic A0 file: pm bits of 2 x 2 x 65,536 shots
            import numpy as np
            n = 4 * 65536
            pm = np.packbits(np.random.RandomState(1).randint(0, 2, n).astype(bool))
            np.savez_compressed(os.path.join(sealed, "A0__%s.npz" % k), pipe=pm, pm=pm, w=pm, empty=pm,
                                corr=np.zeros(0, np.uint8), shots=n, raw_events=0, res_events=0)
            files["%s/A0__%s.npz" % (Q.SEALED, k)] = Q.sha256_file(os.path.join(sealed, "A0__%s.npz" % k))
        write(os.path.join(sealed, "lists.json"), json.dumps(lists, indent=1))
        lsha = Q.sha256_file(os.path.join(sealed, "lists.json"))
        files["%s/lists.json" % Q.SEALED] = lsha
        write(os.path.join(out, "PROVENANCE.json"), json.dumps({"output_files_sha256": files}))
        row = {"event": "e2_a0_merged", "out": out, "lists_merged": sorted(keys), "lists_json_sha256": lsha,
               "provenance_sha256": Q.sha256_file(os.path.join(out, "PROVENANCE.json"))}
        write(self.p("orchestrator/eval_ledger.jsonl"), json.dumps(row) + "\n", "a")

    def ctx(self):
        return Q.Ctx(self.root)

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


def args(**kw):
    d = dict(max_batch_hours=13.0, provisioning="standard", gpu_quota=1, settings_override=None, deviation=None,
             skip_gcloud=True, skip_process_check=True, no_p3_reserve=False, execute=False)
    d.update(kw)
    return argparse.Namespace(**d)


class TestLauncher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = Synthetic()

    @classmethod
    def tearDownClass(cls):
        cls.S.close()

    def test_models_and_pairs(self):
        mods = Q.models(self.S.ctx())
        self.assertEqual(len(mods), 30 + 6 + 4)
        self.assertNotIn("A3_1100", mods)                         # pilot models are not results
        self.assertEqual(mods["A3_1101"]["weights_uri"], "gs://bk-test/jobs/train-a3-s1101-f5-ws2s/ckpt/final/ema_fp16.safetensors")
        self.assertEqual(mods["A3_1101_rep"]["weights_uri"], "gs://bk-test/eval_inputs/models/train-a3-s1101-f5-rep/ema_fp16.safetensors")
        pairs = Q.required_pairs(mods, self.S.reg)
        n = {}
        for p in pairs:
            n[p["cls"]] = n.get(p["cls"], 0) + 1
        self.assertEqual(n, {"P1": 48, "P2": 36 + 12 + 8, "P3": 24, "P4": 36})
        self.assertEqual(pairs[0]["cls"], "P1")
        self.assertTrue(all(p["seed"] == int(p["key"][1:5]) for p in pairs))   # a model only on its own seed's lists

    def test_first_batch_is_the_short_guard_lists_of_A3(self):
        res = Q.plan_next(self.S.ctx(), args(provisioning="auto"))
        act = res["action"]
        self.assertEqual(act["kind"], "new")
        self.assertEqual(act["job"], "e2m-b001")
        got = [(p["label"], p["key"]) for p in act["batch"]]
        self.assertEqual(got, [("A3_1101", "s1101_d9_p0.003"), ("A3_1102", "s1102_d9_p0.003"),
                               ("A3_1101", "s1101_d9_p0.006"), ("A3_1102", "s1102_d9_p0.006")])   # Section 5.5 first
        self.assertEqual(act["provisioning"], "spot")              # short pairs
        sp = act["spec"]
        self.assertEqual(sp["registered"], Q.REGISTERED)
        self.assertEqual(sp["pairs"][0]["weights_sha256"], H64("train-a3-s1101-f5-ws2s"))
        self.assertTrue(any(c["argv"][:1] == ["bash"] and "run_job.sh" in c["argv"] for c in res["commands"]))
        self.assertTrue(any("e2_model" in " ".join(c["argv"]) for c in res["commands"] if "stage_inputs.sh" in c["argv"]))

    def test_short_batch_is_spot_and_homogeneous(self):
        mods = Q.models(self.S.ctx())
        st = Q.eval_state(self.S.ctx())
        a0 = Q.a0_state(self.S.ctx())
        cands = [p for p in Q.candidates(self.S.ctx(), mods, self.S.reg, a0, st) if Q.pair_kind(p) == "short"]
        b = Q.build_batch(cands, 13.0, lambda pairs, extra: True)
        self.assertTrue(b and all(Q.pair_kind(p) == "short" for p in b))
        self.assertEqual(Q.policy_provisioning(b, 1.42, 0.9246, 0.5657)[0], "spot")
        mixed = Q.build_batch(Q.candidates(self.S.ctx(), mods, self.S.reg, a0, st), 40.0, lambda pairs, extra: True)
        self.assertTrue(mixed and len({Q.pair_kind(p) for p in mixed}) == 1)

    def test_order_of_work_follows_the_registered_tests(self):
        """Batch after batch, as if every batch ended well: the pairs of P1 are taken in the order in which the
        registered tests become complete, and nothing of a later class is taken while a pair of P1 waits."""
        mods = Q.models(self.S.ctx())
        st = Q.eval_state(self.S.ctx())
        a0 = Q.a0_state(self.S.ctx())
        cands = Q.candidates(self.S.ctx(), mods, self.S.reg, a0, st)
        left = [p for p in cands if p.get("available")]
        n_p1 = sum(1 for p in left if p["cls"] == "P1")
        self.assertEqual(n_p1, 16)                                 # A2, A3 x seeds 1101, 1102 x 4 points
        seen, batches = [], []
        while left:
            b = Q.build_batch(left, 13.0, lambda pairs, extra: True)
            self.assertTrue(b)
            self.assertEqual(len({Q.pair_kind(p) for p in b}), 1)
            batches.append(b)
            seen += b
            ids = {id(p) for p in b}
            left = [p for p in left if id(p) not in ids]
        self.assertEqual(len(seen), len([p for p in cands if p.get("available")]))      # every pair is taken once
        first = [(p["label"][:2], p["p"]) for p in batches[0]]
        self.assertEqual(sorted(set(first)), [("A3", "0.003"), ("A3", "0.006")])          # H2b lists and guards
        p1 = [p for p in seen if p["cls"] == "P1"]
        self.assertEqual(seen[:len(p1)][-1]["cls"], "P1")
        done_at = {}                                               # index of the last pair each test needs
        need = {"guards (5.5)": [("A3", "0.001"), ("A3", "0.003"), ("A3", "0.006")],
                "H2a": [("A3", "0.001"), ("A3", "0.0015")],
                "H2c": [("A3", "0.001"), ("A3", "0.0015"), ("A2", "0.001"), ("A2", "0.0015")]}
        for name, sets in need.items():
            done_at[name] = max(i for i, p in enumerate(seen)
                                if p["cls"] == "P1" and (p["label"][:2], p["p"]) in sets)
        self.assertLess(done_at["guards (5.5)"], done_at["H2a"])
        self.assertLess(done_at["H2a"], done_at["H2c"])
        last_registered = done_at["H2c"]
        self.assertTrue(all(p["cls"] == "P1" for p in seen[:last_registered + 1]))        # no other class before
        tiers = [p["tier"] for p in seen[:last_registered + 1]]
        self.assertEqual(tiers, sorted(tiers))
        for b in batches:                                          # a batch of P1 holds nothing else
            self.assertEqual(len({p["cls"] == "P1" for p in b}), 1)
        last_p1 = max(i for i, b in enumerate(batches) if b[0]["cls"] == "P1")
        self.assertEqual(sorted({(p["label"][:2], p["p"]) for p in batches[last_p1]}), [("A2", "0.003"), ("A2", "0.006")])
        self.assertTrue(all(b[0]["cls"] == "P1" for b in batches[:last_p1 + 1]))          # P1 first, whole

    def test_budget_trims_and_reserve(self):
        mods = Q.models(self.S.ctx())
        st = Q.eval_state(self.S.ctx())
        a0 = Q.a0_state(self.S.ctx())
        cands = Q.candidates(self.S.ctx(), mods, self.S.reg, a0, st)
        one = Q.build_batch(cands, 13.0, lambda pairs, extra: len(pairs) <= 1)
        self.assertEqual(len(one), 1)
        none = Q.build_batch(cands, 13.0, lambda pairs, extra: False)
        self.assertEqual(none, [])
        p4 = [p for p in cands if p["cls"] == "P4"]
        got = Q.build_batch(p4, 13.0, lambda pairs, extra: 10.0 + extra <= 20.0, p3_reserve_eur=50.0)
        self.assertEqual(got, [])                                  # P4 waits while the d >= 11 reserve is not free
        got = Q.build_batch(p4, 13.0, lambda pairs, extra: 10.0 + extra <= 20.0, p3_reserve_eur=5.0)
        self.assertTrue(got)

    def test_spot_recommendation(self):
        short = [{"est_h": 0.33, "d": 9}, {"est_h": 0.95, "d": 13}]
        longl = [{"est_h": 2.2, "d": 9}, {"est_h": 3.8, "d": 9}]
        self.assertEqual(Q.policy_provisioning(short, 1.42, 0.9246, 0.5657)[0], "spot")
        self.assertEqual(Q.policy_provisioning(short, None, 0.9246, 0.5657)[0], "spot")
        self.assertEqual(Q.policy_provisioning(longl, 1.42, 0.9246, 0.5657)[0], "standard")
        self.assertEqual(Q.policy_provisioning(longl, None, 0.9246, 0.5657)[0], "standard")
        self.assertEqual(Q.policy_provisioning(longl, 0.05, 0.9246, 0.5657)[0], "spot")
        self.assertEqual(Q.policy_provisioning(longl, 0.45, 0.9246, 0.5657)[0], "standard")
        j = {"pushes": {1: {"provisioning": "spot"}, 2: {"provisioning": "spot"}},
             "ends": {1: {"status": "no_vm_stockout"}, 2: {"status": "no_vm_stockout"}}}
        self.assertEqual(Q.relaunch_provisioning(j)[0], "standard")
        j["ends"][2] = {"status": "preempted"}
        self.assertEqual(Q.relaunch_provisioning(j)[0], "spot")
        j = {"pushes": {1: {"provisioning": "spot"}}, "ends": {1: {"status": "no_vm_stockout"}}}
        self.assertEqual(Q.relaunch_provisioning(j)[0], "spot")

    def test_spot_rate_from_cost_ledger(self):
        S = Synthetic(a0_keys=[])
        try:
            t = dt.datetime.now(dt.timezone.utc)
            f = lambda h: (t - dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
            hdr = "time_utc,event,job_id,attempt,provisioning,measured_hours,outcome\n"
            rows = [(f(10), "launch", "j", "1", "spot", "", ""), (f(9), "end", "j", "1", "spot", "1.0", "preempted"),
                    (f(8), "launch", "j", "2", "spot", "", ""), (f(6), "end", "j", "2", "spot", "1.5", "done"),
                    (f(5), "launch", "k", "1", "standard", "", ""), (f(3), "end", "k", "1", "standard", "2.0", "done"),
                    (f(200), "launch", "old", "1", "spot", "", ""), (f(199), "end", "old", "1", "spot", "1.0", "preempted")]
            write(S.p("gcp_kit/ledger.csv"), hdr + "".join(",".join(r) + "\n" for r in rows))
            lam, hours, pre = Q.spot_rate(S.ctx(), 72.0)
            self.assertEqual((pre, hours), (1, 2.5))
            self.assertAlmostEqual(lam, 0.4)
        finally:
            S.close()

    def test_vm_and_queue_checks(self):
        self.assertTrue(Q.vm_problems([("p6-train-a1-s1101-ws2s-a1", "train-a1-s1101-ws2s")], 2, 2))
        self.assertTrue(Q.vm_problems([("p6-e2m-b001-a1", "e2m-b001")], 1, 1))
        self.assertEqual(Q.vm_problems([("p6-e2m-b001-a1", "e2m-b001")], 2, 2), [])
        self.assertTrue(Q.vm_problems([("p6-e2m-b001-a1", "e2m-b001")], 2, 1))       # registered settings still say 1
        self.assertEqual(Q.vm_problems([], 1, 1), [])
        self.assertTrue(Q.vm_problems(None, 1, 1))
        S = Synthetic(a0_keys=[])
        try:
            write(S.p("orchestrator/ledger.jsonl"), json.dumps({"event": "push", "job": "train-a5-s1106-f5-ws2s",
                                                                "venue": "gcp-l4x1-shared"}) + "\n", "a")
            self.assertEqual(Q.training_queue_active(S.ctx()), ["train-a5-s1106-f5-ws2s"])
            write(S.p("orchestrator/ledger.jsonl"), json.dumps(Synthetic.verified("train-a5-s1106-f5-ws2s",
                                                                                  "gcp-l4x1-shared")) + "\n", "a")
            self.assertEqual(Q.training_queue_active(S.ctx()), [])
            write(S.p("orchestrator/ledger.jsonl"), json.dumps({"event": "push", "job": "train-a3-s1101-f5-rep",
                                                                "venue": "kaggle-t4x2"}) + "\n", "a")
            self.assertEqual(Q.training_queue_active(S.ctx()), [])                    # Kaggle pushes do not block
            probs = Q.preflight(S.ctx(), args(gpu_quota=2), skip_gcloud=True)
            self.assertTrue(any("settings-override" in p for p in probs) and any("deviation" in p for p in probs))
            ov = S.p("tmp/settings2.env")
            write(ov, open(S.p("gcp_kit/study_settings.env"), encoding="utf-8").read().replace(
                'MAX_CONCURRENT_VMS="1"', 'MAX_CONCURRENT_VMS="2"'))
            self.assertTrue(Q.settings_override_ok(S.ctx(), ov))
            a2 = args(gpu_quota=2, settings_override=ov, deviation="two evaluation VMs")
            # interlock (2026-12-11): a new batch needs the PASS smoke verdict of the job script that is on disk now
            probs = Q.preflight(S.ctx(), a2, skip_gcloud=True)
            self.assertTrue(len(probs) == 1 and "no PASS smoke verdict" in probs[0], probs)
            self.assertEqual(Q.preflight(S.ctx(), args(gpu_quota=2, settings_override=ov, deviation="two evaluation VMs",
                                                       smoke_a0=True), skip_gcloud=True), [])   # the smoke itself may run
            sha = Q.sha256_file(S.ctx().job_sh)
            for row in ({"event": "e2_model_push", "job": "e2m-smoke01", "attempt": 1, "job_sh_sha256": sha,
                         "pairs": ["A0SMOKE:s1101_d9_p0.006"], "spec_path": "x"},
                        {"event": "e2_model_pair_done", "label": "A0SMOKE", "key": "s1101_d9_p0.006"},
                        {"event": "e2_model_job_closed", "job": "e2m-smoke01"}):
                write(S.p("orchestrator/eval_ledger.jsonl"), json.dumps(row) + "\n", "a")
            ss = Q.smoke_status(S.ctx(), Q.eval_state(S.ctx()))
            self.assertEqual((ss["job"], ss["all_done"], ss["verdict"], ss["pass_current"]), ("e2m-smoke01", True, None, False))
            write(S.p("orchestrator/eval_ledger.jsonl"), json.dumps(
                {"event": "e2_model_smoke_verdict", "job": "e2m-smoke01", "verdict": "PASS"}) + "\n", "a")
            self.assertTrue(Q.smoke_status(S.ctx(), Q.eval_state(S.ctx()))["pass_current"])
            self.assertEqual(Q.preflight(S.ctx(), a2, skip_gcloud=True), [])
            write(S.ctx().job_sh, "# changed\n", "a")            # another job script: its own smoke test first
            ss = Q.smoke_status(S.ctx(), Q.eval_state(S.ctx()))
            self.assertEqual((ss["job"], ss["verdict"], ss["pass_current"]), (None, None, False))
            self.assertTrue(any("no PASS smoke verdict" in x for x in Q.preflight(S.ctx(), a2, skip_gcloud=True)))
            write(S.ctx().job_sh, "#!/bin/bash\n# %s\n" % Q.EVAL_SHIM_SHA256)
            self.assertEqual(Q.preflight(S.ctx(), a2, skip_gcloud=True), [])
            write(ov, open(ov, encoding="utf-8").read().replace('ZONES="', 'ZONES="x '))
            self.assertFalse(Q.settings_override_ok(S.ctx(), ov))
        finally:
            S.close()

    def test_connection_cut_is_retried_not_left_for_a_person(self):
        cut = {"status": "no_vm", "tail": "ERROR: gcloud crashed (ConnectionError): ('Connection aborted.', x)"}
        other = {"status": "no_vm", "tail": "ERROR: quota"}

        def action(*ends):
            j = {"pushes": {i + 1: {} for i in range(len(ends))}, "ends": {i + 1: e for i, e in enumerate(ends)},
                 "collected": {}, "closed": False, "spec_pairs": []}
            return Q.next_job_action({"jobs": {"e2m-b001": j}, "done": {}, "pair_fail": {}})[1]
        self.assertEqual(action(cut, cut), "relaunch")
        self.assertEqual(action(cut, other, cut), "relaunch")
        self.assertEqual(action(other, other), "halt")
        self.assertEqual(action(cut, other, other), "halt")
        self.assertEqual(action(*[cut] * Q.MAX_CONNECTION_CUTS), "halt")

    def test_job_state_machine(self):
        S = Synthetic(a0_keys=[])
        try:
            c = S.ctx()
            sp = S.p("orchestrator/eval_jobs/e2m-b001/E2_JOB.json")
            write(sp, json.dumps({"pairs": [{"label": "A3_1101", "key": "s1101_d9_p0.003"}]}))
            Q.append_eval(c, "e2_model_push", job="e2m-b001", attempt=1, pairs=["A3_1101:s1101_d9_p0.003"],
                          spec_path="orchestrator/eval_jobs/e2m-b001/E2_JOB.json", provisioning="standard")
            self.assertEqual(Q.next_job_action(Q.eval_state(c))[1], "watch")
            Q.append_eval(c, "e2_model_attempt_end", job="e2m-b001", attempt=1, status="no_vm_stockout", rc=2)
            act = Q.next_job_action(Q.eval_state(c))
            self.assertEqual((act[1], act[2]), ("relaunch", 2))
            self.assertIn("A3_1101:s1101_d9_p0.003", Q.open_pairs(Q.eval_state(c)))
            Q.append_eval(c, "e2_model_push", job="e2m-b001", attempt=2, pairs=["A3_1101:s1101_d9_p0.003"],
                          spec_path="orchestrator/eval_jobs/e2m-b001/E2_JOB.json", provisioning="standard")
            Q.append_eval(c, "e2_model_attempt_end", job="e2m-b001", attempt=2, status="failed", rc=0)
            self.assertEqual(Q.next_job_action(Q.eval_state(c))[1], "collect")
            Q.append_eval(c, "e2_model_pair_failed", label="A3_1101", key="s1101_d9_p0.003", job="e2m-b001", attempt=2)
            Q.append_eval(c, "e2_model_collected", job="e2m-b001", attempt=2)
            self.assertEqual(Q.next_job_action(Q.eval_state(c))[1], "relaunch")
            Q.append_eval(c, "e2_model_pair_failed", label="A3_1101", key="s1101_d9_p0.003", job="e2m-b001", attempt=3)
            self.assertEqual(Q.next_job_action(Q.eval_state(c))[1], "halt")             # the same pair failed twice
            Q.append_eval(c, "e2_model_job_closed", job="e2m-b001", attempt=2)
            self.assertIsNone(Q.next_job_action(Q.eval_state(c)))
            # review M4: a timeout without a new verified pair stops; with one it may relaunch; at most 2 VM attempts
            for att, st_, done in ((1, "timeout", []),):
                Q.append_eval(c, "e2_model_push", job="e2m-b002", attempt=att, pairs=["A2_1101:s1101_d9_p0.001"],
                              spec_path="orchestrator/eval_jobs/e2m-b001/E2_JOB.json", provisioning="standard")
                Q.append_eval(c, "e2_model_attempt_end", job="e2m-b002", attempt=att, status=st_, rc=0)
            self.assertEqual(Q.next_job_action(Q.eval_state(c))[1], "collect")
            Q.append_eval(c, "e2_model_collected", job="e2m-b002", attempt=1, done=[])
            act = Q.next_job_action(Q.eval_state(c))
            self.assertEqual(act[1], "halt")
            self.assertIn("no new verified pair", act[3])
            Q.append_eval(c, "e2_model_job_closed", job="e2m-b002", attempt=1)
            Q.append_eval(c, "e2_model_push", job="e2m-b003", attempt=1, pairs=["A2_1101:s1101_d9_p0.0015"],
                          spec_path="orchestrator/eval_jobs/e2m-b001/E2_JOB.json", provisioning="standard")
            Q.append_eval(c, "e2_model_attempt_end", job="e2m-b003", attempt=1, status="unknown", rc=0)
            Q.append_eval(c, "e2_model_collected", job="e2m-b003", attempt=1, done=["A2_1101:s1101_d9_p0.0015"])
            self.assertEqual(Q.next_job_action(Q.eval_state(c))[1:3], ("relaunch", 2))
            Q.append_eval(c, "e2_model_push", job="e2m-b003", attempt=2, pairs=["A2_1101:s1101_d9_p0.0015"],
                          spec_path="orchestrator/eval_jobs/e2m-b001/E2_JOB.json", provisioning="standard")
            Q.append_eval(c, "e2_model_attempt_end", job="e2m-b003", attempt=2, status="preempted", rc=0)
            Q.append_eval(c, "e2_model_collected", job="e2m-b003", attempt=2, done=["x"])
            act = Q.next_job_action(Q.eval_state(c))
            self.assertEqual(act[1], "halt")                                         # cap: 2 attempts with a VM
            # review (7): a 'done' attempt whose marker failed verification stops for a human
            Q.append_eval(c, "e2_model_push", job="e2m-b004", attempt=1, pairs=["A4_1101:s1101_d9_p0.001"],
                          spec_path="orchestrator/eval_jobs/e2m-b001/E2_JOB.json", provisioning="standard")
            Q.append_eval(c, "e2_model_attempt_end", job="e2m-b004", attempt=1, status="done", rc=0)
            Q.append_eval(c, "e2_model_collected", job="e2m-b004", attempt=1, done=[], failed=["A4_1101:s1101_d9_p0.001"])
            act = [x for x in [Q.next_job_action(Q.eval_state(c))] if x and x[0] == "e2m-b003"]
            st_ = Q.eval_state(c)
            st_["jobs"]["e2m-b003"]["closed"] = True
            act = Q.next_job_action(st_)
            self.assertEqual((act[0], act[1]), ("e2m-b004", "halt"))
            self.assertIn("failed verification", act[3])
            # release-kaggle (M2)
            Q.append_eval(c, "e2_model_kaggle_claim", session="k9", pairs=["A1_1101:s1101_d9_p0.001"])
            self.assertEqual(Q.main(["release-kaggle", "--session", "k9", "--root", S.root]), 2)    # needs a reason
            self.assertEqual(Q.main(["release-kaggle", "--session", "k9", "--reason", "no output", "--execute",
                                     "--root", S.root]), 0)
            self.assertNotIn("A1_1101:s1101_d9_p0.001", Q.eval_state(c)["claimed"])
            self.assertEqual(Q.attempt_outcome(False, None, "... cost_guard dice NO (codigo 3)"), "guard_refused")
            self.assertEqual(Q.attempt_outcome(False, None, "ninguna zona tiene tarjetas libres ahora"), "no_vm_stockout")
            self.assertEqual(Q.attempt_outcome(True, "preempted", ""), "preempted")
            c.eval_ledger = S.p("orchestrator/ledger.jsonl")
            with self.assertRaises(Q.Refused):
                Q.append_eval(c, "x")
        finally:
            S.close()

    def test_kaggle_claims_are_excluded(self):
        S = Synthetic()
        try:
            c = S.ctx()
            Q.append_eval(c, "e2_model_kaggle_claim", session="t4-s1", pairs=["A3_1101:s1101_d9_p0.001"])
            mods, st, a0 = Q.models(c), Q.eval_state(c), Q.a0_state(c)
            keys = {"%s:%s" % (p["label"], p["key"]) for p in Q.candidates(c, mods, S.reg, a0, st)}
            self.assertNotIn("A3_1101:s1101_d9_p0.001", keys)
            self.assertIn("A3_1101:s1101_d9_p0.0015", keys)
        finally:
            S.close()


class TestJobContract(unittest.TestCase):
    """The Python blocks of job.sh run on synthetic files: the spec eval_queue writes is accepted, a wrong one is
    refused; the post-run checks pass on well-formed synthetic outputs; eval_queue accepts the resulting marker."""

    @classmethod
    def setUpClass(cls):
        cls.S = Synthetic()
        cls.blocks = heredocs(JOB_SH)
        cls.tmp = tempfile.mkdtemp(prefix="evalq_job_")
        res = Q.plan_next(cls.S.ctx(), args())
        cls.spec = res["action"]["spec"]
        cls.a0 = res["a0"]

    @classmethod
    def tearDownClass(cls):
        cls.S.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def py(self, idx, *argv):
        f = os.path.join(self.tmp, "block%d.py" % idx)
        write(f, self.blocks[idx])
        return subprocess.run([sys.executable, "-B", f] + [str(x) for x in argv], capture_output=True, text=True)

    def test_blocks_found(self):
        self.assertEqual(len(self.blocks), 9)

    def validate(self, spec):
        sp = os.path.join(self.tmp, "E2_JOB.json")
        write(sp, json.dumps(spec))
        reg = Q.REGISTERED
        return self.py(1, sp, spec["job"], "bk-test", os.path.join(ROOT, "eval_programs"),
                       os.path.join(self.tmp, "pairs.tsv"), os.path.join(self.tmp, "a0.env"),
                       reg["code_manifest_sha256"], reg["audit/eval_programs/e2_ler_fast.py"],
                       reg["audit/eval_programs/e2_ler.py"], reg["audit/eval_programs/eval_common.py"],
                       reg["audit/data_prep/eval_fp16.py"], reg["audit/gcp_kit/jobs/requirements_p6.txt"],
                       Q.EVAL_SHIM_SHA256)

    def test_spec_accepted_and_refused(self):
        r = self.validate(self.spec)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = open(os.path.join(self.tmp, "pairs.tsv"), encoding="utf-8").read().splitlines()
        self.assertEqual(len(rows), len(self.spec["pairs"]))
        bad = json.loads(json.dumps(self.spec))
        bad["registered"]["audit/eval_programs/e2_ler_fast.py"] = "0" * 64
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = json.loads(json.dumps(self.spec))
        bad["pairs"][0]["key"] = "s1101_d9_p0.002"
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = json.loads(json.dumps(self.spec))
        bad["threads_per_worker"] = 8
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = json.loads(json.dumps(self.spec))
        bad["eval_shim_sha256"] = "0" * 64
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = json.loads(json.dumps(self.spec))
        bad["pairs"][0]["weights_uri"] = "gs://other-bucket/x"
        self.assertNotEqual(self.validate(bad).returncode, 0)

    def test_smoke_spec_accepted(self):
        res = Q.plan_next(self.S.ctx(), args(smoke_a0=True))
        act = res["action"]
        self.assertEqual((act["job"], len(act["batch"])), ("e2m-smoke01", 1))
        sp = act["spec"]["pairs"][0]
        self.assertTrue(sp["key"].endswith("_d9_p0.006"))
        self.assertEqual(sp["weights_sha256"], Q.A0_WEIGHTS_SHA)
        self.assertTrue(sp["weights_uri"].startswith("gs://bk-test/data/nvidia/"))
        self.assertEqual(self.validate(act["spec"]).returncode, 0)

    def test_list_records_and_time_limits(self):
        self.assertEqual(self.validate(self.spec).returncode, 0)
        r = self.py(2, self.a0["lists_path"], os.path.join(self.tmp, "pairs.tsv"), os.path.join(self.tmp, "tmax.tsv"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotRegex(r.stdout, r"\b(n_chunks|shots)\b")           # nothing about list lengths is printed

    def test_post_checks_and_marker(self):
        import numpy as np
        sp = self.spec["pairs"][1]                                         # A3_1101, a d = 9 list
        lab, key = sp["label"], sp["key"]
        d = os.path.join(self.tmp, "run", "%s__%s" % (lab, key))
        sd = os.path.join(d, Q.SEALED)
        os.makedirs(sd, exist_ok=True)
        os.makedirs(os.path.join(d, "diagnostics"), exist_ok=True)
        a0f = os.path.join(self.a0["out"], Q.SEALED, "A0__%s.npz" % key)
        z = np.load(a0f)
        n = int(z["shots"])
        np.savez_compressed(os.path.join(sd, "%s__%s.npz" % (lab, key)), pipe=z["pm"], pm=z["pm"], w=z["pm"],
                            empty=z["pm"], corr=np.zeros(0, np.uint8), shots=n, raw_events=0, res_events=0)
        ag = {"d9_%s" % b: {"shots": 2048, "differ": 0, "engine": "cudnn", "calibration": {"ok": True}} for b in "XZ"}
        summ = {"program": "e2_ler_fast.py", "role": "model", "model": lab, "agreement_checks": ag,
                "model_info": {"file_sha256": sp["weights_sha256"], "was_fp16_exact": True,
                               "fp16_rounded_weights_sha256": "ab" * 32},
                "points": {key: {"shots": n}}, "f64_rechecks_by_basis": {"X": 0, "Z": 0}, "shots_by_basis": {"X": 1, "Z": 1}}
        write(os.path.join(sd, "summary_%s.json" % lab), json.dumps(summ))
        write(os.path.join(sd, "e2_stdout.txt"), "[E2fast] %s %s: {}\n" % (lab, key))
        write(os.path.join(sd, "timing.json"), "{}")
        write(os.path.join(d, "diagnostics", "e2_stderr.txt"), "")
        r = self.py(6, d, lab, key, "9", sp["weights_sha256"], a0f, self.a0["lists_path"], "0", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        write(os.path.join(d, "PAIR_CHECKS.json"), r.stdout)
        r2 = self.py(7, d, lab, key, sp["model_job"], sp["weights_sha256"], sp["a0_npz_sha256"],
                     self.spec["a0"]["lists_json_sha256"], sp["list_record_sha256"], Q.REGISTERED["audit/eval_programs/e2_ler_fast.py"],
                     Q.REGISTERED["code_manifest_sha256"], "NVIDIA L4", "GPU-x", "img", "580", "e2m-b001", "1", "a" * 64,
                     "b" * 64, "4", Q.EVAL_SHIM_SHA256)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        M = json.load(open(os.path.join(d, "PAIR_DONE.json"), encoding="utf-8"))
        self.assertEqual(Q.verify_marker(M, sp, self.spec["a0"]["lists_json_sha256"]), [])
        self.assertFalse(any(k.endswith("timing.json") for k in M["files_sha256"]))      # review (5)
        self.assertNotIn("elapsed_s", json.dumps({k: v for k, v in M.items() if k != "files_sha256"}))
        # the same outputs with a wrong engine, a non-zero exit code or another weights hash fail
        summ["agreement_checks"]["d9_Z"]["engine"] = "f64"
        write(os.path.join(sd, "summary_%s.json" % lab), json.dumps(summ))
        self.assertNotEqual(self.py(6, d, lab, key, "9", sp["weights_sha256"], a0f, self.a0["lists_path"], "0", "0").returncode, 0)
        summ["agreement_checks"]["d9_Z"]["engine"] = "cudnn"
        write(os.path.join(sd, "summary_%s.json" % lab), json.dumps(summ))
        self.assertNotEqual(self.py(6, d, lab, key, "9", sp["weights_sha256"], a0f, self.a0["lists_path"], "1", "0").returncode, 0)
        self.assertNotEqual(self.py(6, d, lab, key, "9", "c" * 64, a0f, self.a0["lists_path"], "0", "0").returncode, 0)
        bad = dict(M, gpu="Tesla T4")
        self.assertIn("gpu", Q.verify_marker(bad, sp, self.spec["a0"]["lists_json_sha256"]))


class TestKaggleAndWiseft(unittest.TestCase):
    """kaggle_eval.py (dataset B, sessions C/D) and wiseft_queue.py (E) on the synthetic folder; nothing is pushed."""

    def setUp(self):
        import kaggle_eval as K
        import wiseft_queue as W
        self.K, self.W = K, W
        self.S = Synthetic()
        nb = os.path.join(ROOT, "kaggle", "notebook_eval_models", "eval_models_kaggle.py")
        os.makedirs(self.S.p("kaggle/notebook_eval_models/x").rsplit(os.sep, 1)[0], exist_ok=True)
        shutil.copy(nb, self.S.p("kaggle/notebook_eval_models/eval_models_kaggle.py"))
        shutil.copy(os.path.join(ROOT, "gcp_kit", "jobs", "wiseft", "job.sh"), self.S.p("gcp_kit/jobs/wiseft/job.sh"))

    def tearDown(self):
        self.S.close()

    def k(self, *argv):
        return self.K.main(list(argv) + ["--root", self.S.root])

    def built_row(self, sess):
        rows = [r for r in Q.read_jsonl(self.S.ctx().eval_ledger) if r.get("event") == "kaggle_eval_built"
                and r["session"] == sess]
        return rows[-1]

    def dataset(self):
        self.assertEqual(self.k("dataset", "--build"), 0)
        self.assertEqual(self.k("dataset-recorded", "--folder", "kaggle/dataset_eval_models/build/v1"), 0)

    def test_dataset_sessions_and_claims(self):
        self.assertEqual(self.k("dataset", "--public"), 2)                        # refused outright
        self.assertEqual(self.k("dataset", "--build"), 0)
        folder = "kaggle/dataset_eval_models/build/v1"
        man = json.load(open(self.S.p(folder + "/MODELS_MANIFEST.json"), encoding="utf-8"))
        self.assertEqual(len(man["models"]), 40)
        self.assertNotIn("A3_1100", man["models"])
        self.assertTrue(re.match(r"^e2_lists__[0-9a-f]{16}\.dat$", man["lists"]["file"]))   # m2: not previewed
        self.assertEqual(Q.sha256_file(self.S.p(folder + "/" + man["lists"]["file"])), man["lists"]["sha256"])
        self.assertNotIn("isPrivate", json.load(open(self.S.p(folder + "/dataset-metadata.json"), encoding="utf-8")))
        self.assertEqual(self.k("dataset-recorded", "--folder", folder), 0)
        real = self.K.dataset_ready                                                # no Kaggle CLI call in tests
        self.K.dataset_ready = lambda a: (bool(a.dataset_ready), "test: not ready")
        try:
            self.assertEqual(self.k("cpu", "--build"), 2)                          # m5: dataset not reported ready
        finally:
            self.K.dataset_ready = real
        # CPU: ONE E1 task per session (B1), A3/A2 first
        self.assertEqual(self.k("cpu", "--build", "--dataset-ready"), 0)
        row = self.built_row("c001")
        self.assertEqual(len(row["task_ids"]), 1)
        self.assertTrue(re.match(r"^e1__A[23]_1101$", row["task_ids"][0]))
        self.assertEqual(self.k("cpu", "--build", "--dataset-ready", "--session", "c009",
                                "--tasks", "e1:A1_1101,e3b:A1_1101"), 2)
        meta = json.load(open(self.S.p("kaggle/notebook_eval_models/build/c001/kernel-metadata.json"), encoding="utf-8"))
        self.assertTrue(meta["is_private"] and not meta["enable_gpu"])
        self.assertEqual(self.k("recorded", "--session", "c001"), 0)
        self.assertNotEqual(self.k("recorded", "--session", "c001"), 0)          # never twice
        # T4: the claim is written at build (M1); E2 long lists of A1/A4/A5 from the end of the order
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30"), 0)
        row = self.built_row("t001")
        self.assertTrue(row["task_ids"][0].startswith("e2__A1_1102"))
        self.assertTrue(row["e2_pairs"] and all(re.match(r"^A[145]_\d{4}:s\d{4}_d9_p0\.00(1|15)$", p) for p in row["e2_pairs"]))
        st = Q.eval_state(self.S.ctx())
        self.assertTrue(all(st["claimed"].get(p) == "t001" for p in row["e2_pairs"]))
        # M3: no second T4 session while t001 is open; quota re-read at `recorded`
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30", "--session", "t002"), 3)
        self.assertEqual(self.k("recorded", "--session", "t001", "--quota-h", "5"), 3)
        # M1: eval_queue never offers a claimed pair to Google Cloud; claim-kaggle refuses it
        cands = Q.candidates(self.S.ctx(), Q.models(self.S.ctx()), self.S.reg, Q.a0_state(self.S.ctx()), st)
        self.assertFalse({"%s:%s" % (c["label"], c["key"]) for c in cands} & set(row["e2_pairs"]))
        self.assertEqual(Q.main(["claim-kaggle", "--session", "x", "--pairs", row["e2_pairs"][0], "--root", self.S.root]), 2)
        # M2: abandon releases the claims; then a new T4 session may be built
        self.assertEqual(self.k("abandon", "--session", "t001"), 2)               # a reason is required
        self.assertEqual(self.k("abandon", "--session", "t001", "--reason", "never pushed (test)"), 0)
        st = Q.eval_state(self.S.ctx())
        self.assertFalse(set(row["e2_pairs"]) & set(st["claimed"]))
        self.assertEqual(self.k("t4", "--session", "t005", "--tasks", "e1:A3_1101_T4d,e2:A3_1101_T4d:s1101_d9_p0.003",
                                "--build", "--dataset-ready", "--quota-h", "30"), 2)          # (3): E1 alone only
        self.assertEqual(self.k("t4", "--session", "t002", "--tasks", "e3a:A0,e3a:A3_1101,e2:A3_1101_T4d:s1101_d9_p0.003",
                                "--build", "--dataset-ready", "--quota-h", "30"), 0)
        self.assertEqual(self.built_row("t002")["e2_pairs"], [])                   # check (d) pairs are never claimed
        # the built notebook imports, validates, uses the frozen program only, pads CPU sessions
        import importlib.util
        spec = importlib.util.spec_from_file_location("nb_t002", self.S.p("kaggle/notebook_eval_models/build/t002/eval_models_kaggle.py"))
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        nb.validate_session()
        t = [x for v in nb.TASKS.values() for x in v if x["kind"] == "e2"][0]
        c = nb.commands(t, "/w.safetensors", "/lists.dat", "/out")[0]
        self.assertEqual(c[c.index("--role") + 1], "model")
        self.assertNotIn("e2_ler_fast.py", " ".join(c))

    def test_abandon_pushed_needs_force_and_e1_t4_alone(self):
        self.dataset()
        self.assertEqual(self.k("t4", "--session", "t001", "--tasks", "e1:A3_1101_T4d", "--build", "--dataset-ready",
                                "--quota-h", "30"), 0)
        import importlib.util
        spec = importlib.util.spec_from_file_location("nb_e1t4", self.S.p("kaggle/notebook_eval_models/build/t001/eval_models_kaggle.py"))
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        nb.validate_session()
        self.assertTrue(nb.e1_alone())                                             # padded like a CPU session
        nb.TASKS["p1"] = [{"id": "e3a__A0", "kind": "e3a", "label": "A3_1101_T4d"}]
        with self.assertRaises(RuntimeError):
            nb.validate_session()
        self.assertEqual(self.k("recorded", "--session", "t001", "--quota-h", "30"), 0)
        self.assertEqual(self.k("abandon", "--session", "t001", "--reason", "x"), 2)            # pushed: needs --force
        self.assertEqual(self.k("abandon", "--session", "t001", "--reason", "kernel status: error, no output",
                                "--force"), 0)
        sys.path.insert(0, HERE)
        import push_e2_a0 as PA
        self.assertEqual(PA.open_t4_eval_sessions(self.S.ctx().eval_ledger), [])
        self.assertEqual(self.k("t4", "--session", "t002", "--tasks", "e3a:A0", "--build", "--dataset-ready",
                                "--quota-h", "30"), 0)
        self.assertEqual(PA.open_t4_eval_sessions(self.S.ctx().eval_ledger), ["t002"])          # (8)

    def test_a0_session_open_blocks_t4(self):
        self.dataset()
        Q.append_eval(self.S.ctx(), "e2_a0_push", session=4)                     # pushed, not merged
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30"), 3)
        Q.append_eval(self.S.ctx(), "e2_a0_merged", out="x", sessions=["C:/p/runs/e2_a0/session4/attempt1"],
                      lists_merged=[], lists_json_sha256="0" * 64, provenance_sha256="0" * 64)
        rows = Q.read_jsonl(self.S.ctx().eval_ledger)                             # restore the usable merge row last
        good = [r for r in rows if r.get("event") == "e2_a0_merged" and r.get("out") != "x"][0]
        good = {k: v for k, v in good.items() if k not in ("time_utc", "by", "event")}
        Q.append_eval(self.S.ctx(), "e2_a0_merged", **good)
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30"), 0)

    def test_short_session_quota_and_reserve_for_training_runs(self):
        K = self.K
        self.assertAlmostEqual(K.t4_quota_need(9.4), 11.75)                       # long sessions: the first rule
        self.assertAlmostEqual(K.t4_quota_need(9.0), 11.25)
        self.assertAlmostEqual(K.t4_quota_need(6.0), 8.5)                         # short ones: 1.25 x expected + 1.0
        self.assertAlmostEqual(K.t4_quota_need(0.85), 2.0625)
        self.dataset()
        tasks = "e2:A2_1101:s1101_d9_p0.001,e2:A2_1102:s1102_d9_p0.0015"          # the GPUs carry 6.0 h and 3.4 h
        t4 = lambda *more: self.k("t4", "--tasks", tasks, "--build", "--dataset-ready", *more)   # noqa: E731
        self.assertEqual(t4("--quota-h", "8.4"), 3)                               # 8.5 h are needed
        # a training run of the queue pushed and not resolved: refused, also with too small a reserve
        with open(self.S.ctx().train_ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "push", "job": "train-a2-s1102-rep", "venue": "kaggle-t4x2"}) + "\n")
        self.assertEqual(t4("--quota-h", "30"), 3)
        self.assertEqual(t4("--quota-h", "30", "--reserve-h", "2.5"), 3)
        # with its hours left aside, the session counts on the rest only
        self.assertEqual(t4("--quota-h", "11", "--reserve-h", "2.6"), 3)          # 8.4 h left for the session
        self.assertEqual(t4("--quota-h", "11.2", "--reserve-h", "2.6"), 0)
        row = self.built_row("t001")
        self.assertEqual((row["quota_h_at_build"], row["quota_reserve_h"]), (8.6, 2.6))
        src = open(self.S.p(row["folder"] + "/eval_models_kaggle.py"), encoding="utf-8").read()
        self.assertIn("\nQUOTA_H = 8.6\n", src)                                   # its deadline: 8.6 - 0.5 = 8.1 h
        # the push is recorded only with the same reserve
        self.assertEqual(self.k("recorded", "--session", "t001", "--quota-h", "11.2"), 3)
        self.assertEqual(self.k("recorded", "--session", "t001", "--quota-h", "11.2", "--reserve-h", "2.6"), 0)
        push = [r for r in Q.read_jsonl(self.S.ctx().eval_ledger) if r.get("event") == "kaggle_eval_push"][-1]
        self.assertEqual((push["quota_h_at_push"], push["quota_reserve_h"]), (8.6, 2.6))

    def test_collect_records_once_and_releases(self):
        self.dataset()
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30"), 0)
        row = self.built_row("t001")
        self.assertEqual(self.k("recorded", "--session", "t001", "--quota-h", "30"), 0)
        e2 = [x for x in row["task_ids"] if x.startswith("e2__")]
        res = self.S.p("runs/kaggle_eval/t001/attempt1/evalm_t001")
        tasks = {}
        for i, tid in enumerate(e2[:2]):                                             # two ok tasks, the rest not done
            f = os.path.join(res, "SEALED_DO_NOT_OPEN", tid, "x.json")
            write(f, "{}")
            lab, key = tid.split("__")[1:3]
            tasks[tid] = {"kind": "e2", "label": lab, "key": key, "status": "ok", "weights_sha256": "w",
                          "files_sha256": {"SEALED_DO_NOT_OPEN/%s/x.json" % tid: Q.sha256_file(f)}}
        task_table = json.loads(open(self.S.p(row["folder"] + "/eval_models_kaggle.py"), encoding="utf-8").read()
                                .split("TASKS = ", 1)[1].split("\nMODELS = ", 1)[0].replace("None", "null"))
        M = {"session": "t001", "code_manifest_sha256": Q.REGISTERED["code_manifest_sha256"],
             "script_sha256_runtime": row["script_sha256"], "task_table": task_table, "tasks": tasks,
             "models_table": row["models_table"], "lists_table": row["lists_table"],
             "lists_json_sha256": row["lists_table"]["sha256"], "status": "PARTIAL"}
        lab0, key0 = e2[1].split("__")[1:3]
        Q.append_eval(self.S.ctx(), "e2_model_pair_done", label=lab0, key=key0, job="other")   # already done elsewhere
        write(os.path.join(res, "SESSION_MANIFEST.json"), json.dumps(dict(M, script_sha256_runtime="f" * 64)))
        self.assertEqual(self.k("collect", "--session", "t001", "--path", "runs/kaggle_eval/t001/attempt1"), 2)  # m3
        write(os.path.join(res, "SESSION_MANIFEST.json"), json.dumps(dict(M, script_sha256_runtime=None)))
        self.assertEqual(self.k("collect", "--session", "t001", "--path", "runs/kaggle_eval/t001/attempt1"), 2)  # (1)
        pulled = self.S.p("runs/kaggle_eval/t001/pulled/eval_models_kaggle.py")
        shutil.copy(self.S.p(row["folder"] + "/eval_models_kaggle.py"), pulled)
        self.assertEqual(self.k("collect", "--session", "t001", "--path", "runs/kaggle_eval/t001/attempt1",
                                "--pulled-path", "runs/kaggle_eval/t001/pulled"), 0)
        rows = Q.read_jsonl(self.S.ctx().eval_ledger)
        done = [r for r in rows if r.get("event") == "e2_model_pair_done" and r.get("job") == "kaggle:t001"]
        self.assertEqual(len(done), 1)                                               # the duplicate is not recorded
        self.assertTrue(done[0]["list_record_sha256"] and done[0]["a0_lists_json_sha256"])
        st = Q.eval_state(self.S.ctx())
        left = {k for k, sess in st["claimed"].items() if sess == "t001"}
        self.assertTrue(left and left <= set(st["done"]))                           # only done pairs stay claimed
        self.assertNotEqual(self.k("collect", "--session", "t001", "--path", "runs/kaggle_eval/t001/attempt1"), 0)

    def test_collect_marks_the_exploratory_pairs(self):
        """A pair of class P5 measured on Kaggle carries "exploratory", as its Google Cloud rows do; a registered pair of
        the same session does not (assemble_inputs.py leaves the marked rows out of the registered tables)."""
        self.dataset()
        self.assertEqual(self.k("t4", "--build", "--dataset-ready", "--quota-h", "30", "--tasks",
                                "e2:A3L2SP_1101:s1101_d9_p0.001,e2:A1_1106:s1106_d9_p0.0015"), 0)
        row = self.built_row("t001")
        self.assertEqual(self.k("recorded", "--session", "t001", "--quota-h", "30"), 0)
        res, tasks = self.S.p("runs/kaggle_eval/t001/attempt1/evalm_t001"), {}
        for tid in row["task_ids"]:
            f = os.path.join(res, "SEALED_DO_NOT_OPEN", tid, "x.json")
            write(f, "{}")
            lab, key = tid.split("__")[1:3]
            tasks[tid] = {"kind": "e2", "label": lab, "key": key, "status": "ok", "weights_sha256": "w",
                          "files_sha256": {"SEALED_DO_NOT_OPEN/%s/x.json" % tid: Q.sha256_file(f)}}
        task_table = json.loads(open(self.S.p(row["folder"] + "/eval_models_kaggle.py"), encoding="utf-8").read()
                                .split("TASKS = ", 1)[1].split("\nMODELS = ", 1)[0].replace("None", "null"))
        write(os.path.join(res, "SESSION_MANIFEST.json"), json.dumps({
            "session": "t001", "code_manifest_sha256": Q.REGISTERED["code_manifest_sha256"],
            "script_sha256_runtime": row["script_sha256"], "task_table": task_table, "tasks": tasks,
            "models_table": row["models_table"], "lists_table": row["lists_table"],
            "lists_json_sha256": row["lists_table"]["sha256"], "status": "DONE"}))
        self.assertEqual(self.k("collect", "--session", "t001", "--path", "runs/kaggle_eval/t001/attempt1"), 0)
        done = {r["label"]: r for r in Q.read_jsonl(self.S.ctx().eval_ledger) if r.get("event") == "e2_model_pair_done"
                and r.get("job") == "kaggle:t001"}
        self.assertEqual(sorted(done), ["A1_1106", "A3L2SP_1101"])
        self.assertIs(done["A3L2SP_1101"].get("exploratory"), True)
        self.assertNotIn("exploratory", done["A1_1106"])

    def test_notebook_blindness_rules(self):
        src = open(self.S.p("kaggle/notebook_eval_models/eval_models_kaggle.py"), encoding="utf-8").read()
        tail = src[src.index('if __name__ == "__main__":'):]
        self.assertNotRegex(tail, r'log\([^)]*\)\s*$')                              # every final log line is unstamped
        self.assertEqual(len(re.findall(r"log\(.*stamp=False\)", tail)), 5)
        self.assertIn("pad_cpu_session()", tail)
        self.assertIn('if MODE == "t4" and elapsed_h()', src)                       # no time-based decision in CPU mode
        import importlib.util
        spec = importlib.util.spec_from_file_location("nb_tpl", self.S.p("kaggle/notebook_eval_models/eval_models_kaggle.py"))
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        nb.MODELS = {"A1_1101": {"file": "f", "sha256": "0" * 64}}
        nb.TASKS = {"p0": [{"id": "e1__A1_1101", "kind": "e1", "label": "A1_1101", "collections": None},
                           {"id": "e3b__A1_1101", "kind": "e3b", "label": "A1_1101"}], "p1": []}
        with self.assertRaises(RuntimeError):
            nb.validate_session()

    def test_wiseft_plan_and_spec(self):
        a = self.W.main(["plan", "--skip-gcloud", "--skip-process-check", "--root", self.S.root])
        self.assertEqual(a, 0)
        ns = argparse.Namespace(provisioning="auto", gpu_quota=1, settings_override=None)
        res = self.W.plan(self.S.ctx(), ns)
        self.assertEqual(res["job"], "wiseft-b001")
        self.assertEqual(res["provisioning"], "spot")
        self.assertEqual([x["seed"] for x in res["spec"]["seeds"]], [1101, 1102, 1103])
        self.assertEqual(res["spec"]["seeds"][0]["ema_fp32_sha256"], H64("train-a3-s1101-f5-ws2s32"))
        blocks = heredocs(self.S.p("gcp_kit/jobs/wiseft/job.sh"))
        tmp = self.S.p("tmp/w")
        os.makedirs(tmp, exist_ok=True)
        write(os.path.join(tmp, "spec.json"), json.dumps(res["spec"]))
        write(os.path.join(tmp, "b.py"), blocks[0])
        r = subprocess.run([sys.executable, "-B", os.path.join(tmp, "b.py"), os.path.join(tmp, "spec.json"), "wiseft-b001",
                            "bk-test", os.path.join(tmp, "seeds.tsv")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        pushes = {"wiseft-b001": {1: {"time_utc": "2026-12-12T00:00:00Z"}}}
        ends = {"wiseft-b001": {1: {"status": "timeout"}}}
        self.assertTrue(self.W.job_decision("wiseft-b001", pushes, ends, {})[0].startswith("halt:"))
        later = {"wiseft-b001": [{"time_utc": "2026-12-12T01:00:00Z"}]}
        self.assertEqual(self.W.job_decision("wiseft-b001", pushes, ends, later)[0], "relaunch")
        pushes["wiseft-b001"][2] = {"time_utc": "2026-12-12T02:00:00Z"}
        ends["wiseft-b001"][2] = {"status": "preempted"}
        self.assertTrue(self.W.job_decision("wiseft-b001", pushes, ends, later)[0].startswith("halt:"))   # cap 2
        bad = json.loads(json.dumps(res["spec"]))
        bad["seeds"][0]["frac"] = "0.0300"
        write(os.path.join(tmp, "spec.json"), json.dumps(bad))
        r = subprocess.run([sys.executable, "-B", os.path.join(tmp, "b.py"), os.path.join(tmp, "spec.json"), "wiseft-b001",
                            "bk-test", os.path.join(tmp, "seeds.tsv")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


# ================================================================================================== E1 parts (2026-12-08)
E1_REAL = os.path.join(ROOT, "eval_programs", "e1_certified.py")


def e1_synthetic_package(base, seed=7):
    """A synthetic 'code package' (STAGE_MANIFEST.sha256 + audit/...) holding the REAL frozen e1_certified.py and
    SYNTHETIC inputs in the registered formats: every collection of a main E1, d = 9 split parts and held-out strata
    interleaved in the file order, both bases interleaved, H1 sets overlapping training cases, a d = 13 set in both d = 13
    files (counted once), the excluded d = 13 X:21410.  Returns (package folder, its manifest SHA-256)."""
    import random
    rnd = random.Random(seed)
    code = os.path.join(base, "code")
    au = lambda rel: os.path.join(code, "audit", *rel.split("/"))  # noqa: E731
    os.makedirs(os.path.dirname(au("eval_programs/e1_certified.py")), exist_ok=True)
    shutil.copy(E1_REAL, au("eval_programs/e1_certified.py"))
    perp = lambda: {"0.003": {"certified": rnd.random() < 0.9}, "0.006": {"certified": True}}  # noqa: E731
    mem = lambda: sorted(rnd.sample(range(400), rnd.choice((3, 4, 6, 8))))  # noqa: E731
    sets9, split, heldout = [], {}, {}
    for k in range(60):
        b = rnd.choice("XZ")
        lab = "%s:%d" % (b, 100 + k)
        sets9.append({"label": lab, "basis": b, "members": mem(), "per_p": perp()})
        part = rnd.choice(("train", "train", "val", "test"))
        split[lab] = part
        if part != "train":
            heldout[lab] = {"max_shared_with_train": rnd.choice((0, 1, 2))}
    train = [s for s in sets9 if split[s["label"]] == "train"]
    h1 = {"bases": {}}
    for b in "XZ":
        smp = []
        for k in range(15):
            m = mem()
            if k % 4 == 0:                                   # shares a mechanism with a training case
                tb = [s for s in train if s["basis"] == b] or train
                m = sorted(set(m[1:]) | {tb[k % len(tb)]["members"][0]})
            smp.append({"order_position": 3 * k + (b == "Z"), "members": m, "per_p": perp()})
        h1["bases"][b] = {"h1_sample": smp}
    files, dge = {}, []
    for d, fname, n in ((11, "certified_fast_d11.json", 4), (13, "certified_fast_d13.json", 9),
                        (13, "certified_fast_d13_search.json", 5), (17, "certified_fast_d17.json", 6),
                        (21, "certified_fast_d21.json", 4)):
        ss = []
        for k in range(n):
            b = rnd.choice("XZ")
            lab = "%s:%d" % (b, 21410 if (fname == "certified_fast_d13.json" and k == 0) else 500 + k)
            if lab == "Z:21410":
                lab = "X:21410"
                b = "X"
            ss.append({"label": lab, "basis": b, "members": mem(), "per_p": perp()})
            if d == 13:
                cls = ("no_d9_image", "image_of_heldout_d9", "image_of_training_d9")[k % 3] if k else "no_d9_image"
                dge.append({"id": "%s:%s" % (fname, lab), "class": cls})
        files[fname] = {"distance": d, "sets": ss}
    dup = dict(files["certified_fast_d13.json"]["sets"][1])           # the same set in both d = 13 files
    dup["label"] = "%s:999" % dup["basis"]
    files["certified_fast_d13_search.json"]["sets"].insert(1, dup)
    files["certified_fast_d9.json"] = {"sets": sets9}
    for fname, obj in files.items():
        write(au("release/data/" + fname), json.dumps(obj))
    write(au("data_prep/split_d9_v2.json"), json.dumps({"cases": split, "heldout_overlap": heldout}))
    write(au("data_prep/h1_certified_sample.json"), json.dumps(h1))
    write(au("data_prep/overlap_report_d9.json"), json.dumps({"dge11": dge}))
    rows = []
    for r, _d, fs in os.walk(os.path.join(code, "audit")):
        for fn in fs:
            p = os.path.join(r, fn)
            rows.append("%s  %s" % (Q.sha256_file(p), os.path.relpath(p, code).replace(os.sep, "/")))
    write(os.path.join(code, "STAGE_MANIFEST.sha256"), "\n".join(sorted(rows, key=lambda x: x[66:])) + "\n")
    return code, Q.sha256_file(os.path.join(code, "STAGE_MANIFEST.sha256"))


class _FakePool(object):
    """in-process stand-in for multiprocessing.Pool (map keeps the input order, as Pool.map)."""

    def __init__(self, n, initializer=None, initargs=()):
        if initializer:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, it, chunksize=1):
        return [f(x) for x in it]


def run_real_e1_main(code, out, label, weights_sha, collections=None):
    """REAL e1_certified.main() (a fresh copy of the frozen module) on the synthetic package: only the network part
    is replaced (evaluate_one: a deterministic synthetic verdict per item, same record shape; _init: model_info;
    Pool: in-process).  build_items, the sort, pool.map's order, the summary and the output file are the program's own."""
    import contextlib
    import importlib.util
    import io
    import types
    spec = importlib.util.spec_from_file_location("e1_certified_test_copy", E1_REAL)
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)

    def fake_init(src, prep, weights):
        E._G["info"] = {"file": "%s__ema_fp16.safetensors" % label, "file_sha256": weights_sha,
                        "fp16_rounded_weights_sha256": "ab" * 32, "was_fp16_exact": True}

    def fake_eval(item):
        h = int(hashlib.sha256((label + item["id"]).encode()).hexdigest()[:8], 16)
        out_ = {k: item[k] for k in ("id", "collection", "basis", "d", "stratum", "group", "overlap") if k in item}
        out_["certified_ps"] = item["certified_ps"]
        out_["pipeline_right"] = {p: bool((h >> i) % 4) for i, p in enumerate(item["certified_ps"])}
        out_["candidate_fixed"] = bool(item["certified_ps"]) and all(out_["pipeline_right"].values())
        out_["fixed"] = False
        if not out_["candidate_fixed"]:
            out_["reason"] = "pipeline still wrong at a certified p"
            return out_
        out_["r43"] = {"holds": bool(h % 5), "n_uncertain": h % 3, "seconds": round((h % 997) / 100.0, 2)}
        out_["r44r"] = {p: {"holds": bool(h % 7), "detail": "synthetic"} for p in item["certified_ps"]}
        out_["fixed"] = out_["r43"]["holds"] and all(v["holds"] for v in out_["r44r"].values())
        out_["reason"] = "fixed (both proofs)" if out_["fixed"] else "proof did not conclude or failed (listed)"
        return out_

    E._init, E.evaluate_one = fake_init, fake_eval
    E.mp = types.SimpleNamespace(Pool=_FakePool, cpu_count=lambda: 2)
    au = lambda rel: os.path.join(code, "audit", *rel.split("/"))  # noqa: E731
    argv = ["--src", code, "--prep", code, "--weights", "w.safetensors", "--label", label,
            "--data-dir", au("release/data"), "--split", au("data_prep/split_d9_v2.json"),
            "--h1", au("data_prep/h1_certified_sample.json"), "--overlap", au("data_prep/overlap_report_d9.json"),
            "--out", out]
    if collections:
        argv += ["--collections", ",".join(collections)]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    keep = list(sys.path)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            E.main(argv)
    finally:
        sys.path[:] = keep
    return json.load(open(out, encoding="utf-8"))


def strip_merge(o):
    return {k: v for k, v in o.items() if k not in ("seconds", "merged_from_parts")}


class TestE1Parts(unittest.TestCase):
    """E1 split into parts (2026-12-08): the merged file equals a REAL full run of e1_certified.main() on synthetic
    items (except `seconds` and the added key); kaggle_eval builds, records and collects parts; a killed part is
    visible and never merged; a killed full E1 is rebuilt as parts."""

    @classmethod
    def setUpClass(cls):
        import kaggle_eval as K
        import merge_e1_parts as M
        cls.K, cls.M = K, M
        cls.tmp = tempfile.mkdtemp(prefix="evalq_e1parts_")
        cls.code, cls.man_sha = e1_synthetic_package(cls.tmp)
        cls.wsha = H64("train-a3-s1101-f5-ws2s")
        cls.full = run_real_e1_main(cls.code, os.path.join(cls.tmp, "full", "e1_A3_1101.json"), "A3_1101", cls.wsha)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.M.PACKAGE_MANIFEST_SHA256 = self.man_sha

    def tearDown(self):
        self.M.PACKAGE_MANIFEST_SHA256 = self.M.CODE_MANIFEST_SHA256

    def parts_for(self, split, tag):
        out = []
        for name, cols in split:
            d = run_real_e1_main(self.code, os.path.join(self.tmp, tag, name, "e1_A3_1101.json"), "A3_1101", self.wsha,
                                 list(cols))
            out.append({"task": "e1__A3_1101__%s" % name, "collections": list(cols), "data": d})
        return out

    def merged(self, parts):
        e1, code, paths = self.M.frozen_program(self.code)
        items = self.M.full_items(e1, paths, None)
        return self.M.merge_outputs("A3_1101", parts, items, list(self.K.MAIN_E1), code)

    def test_synthetic_full_run_is_meaningful(self):
        self.assertEqual({k.split("|")[0] for k in self.full["summary"]}, set(self.K.MAIN_E1))
        self.assertIn("h1|without the 30 overlap sets", self.full["summary"])
        self.assertTrue(any(r.get("overlap") for r in self.full["results"] if r["collection"] == "h1"))
        self.assertTrue(any("r43" in r for r in self.full["results"]) and any(r["fixed"] for r in self.full["results"]))
        ids = [r["id"] for r in self.full["results"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(any(i.endswith("X:21410") for i in ids))                   # excluded (§2.4)
        self.assertEqual(sum(1 for i in ids if i.endswith(":999")), 0)               # the duplicate counted once

    def test_merge_equals_full_run_default_split(self):
        parts = self.parts_for(self.K.E1_SPLIT_MAIN, "default")
        m = self.merged(parts)
        self.assertEqual(strip_merge(m), strip_merge(self.full))
        self.assertEqual(json.dumps(m["results"]), json.dumps(self.full["results"]))      # same order, same records
        self.assertEqual(json.dumps(m["summary"]), json.dumps(self.full["summary"]))
        self.assertEqual(list(m)[:6], list(self.full))                                    # main()'s key order
        self.assertAlmostEqual(m["seconds"], round(sum(p["data"]["seconds"] for p in parts), 1))

    def test_merge_equals_full_run_interleaved_split(self):
        """parts whose items interleave inside one (d, basis) block of the full run's order: the order then comes only
        from build_items + the stable sort, never from concatenating parts."""
        split = (("p1", ("d9_train", "d13_seen", "d21")), ("p2", ("h1", "d9_val", "d13_c")),
                 ("p3", ("d9_test", "d11", "d13_heldout", "d17")))
        parts = self.parts_for(split, "interleaved")
        where = {r["id"]: p["task"] for p in parts for r in p["data"]["results"]}
        blocks = {}
        for r in self.full["results"]:
            blocks.setdefault((r["d"], r["basis"]), []).append(where[r["id"]])
        self.assertTrue(any(len(set(v)) > 1 and v != sorted(v) for v in blocks.values()))   # truly interleaved
        concat = [r["id"] for p in parts for r in p["data"]["results"]]
        self.assertNotEqual(concat, [r["id"] for r in self.full["results"]])                 # naive merge would be wrong
        m = self.merged(parts)
        self.assertEqual(strip_merge(m), strip_merge(self.full))
        self.assertEqual(json.dumps(m["results"]), json.dumps(self.full["results"]))

    def test_merge_refusals(self):
        parts = self.parts_for(self.K.E1_SPLIT_MAIN, "refuse")
        with self.assertRaises(self.M.Refused):
            self.merged(parts[:2])                                                          # a part missing
        with self.assertRaises(self.M.Refused):
            self.merged(parts + [dict(parts[2], task="e1__A3_1101__p4")])                    # overlap
        bad = json.loads(json.dumps(parts))
        bad[1]["data"]["model_info"]["file_sha256"] = "c" * 64
        with self.assertRaises(self.M.Refused):
            self.merged(bad)                                                                 # other weights
        bad = json.loads(json.dumps(parts))
        bad[0]["data"]["results"][0], bad[0]["data"]["results"][1] = bad[0]["data"]["results"][1], bad[0]["data"]["results"][0]
        with self.assertRaises(self.M.Refused):
            self.merged(bad)                                                                 # not the registered order
        bad = json.loads(json.dumps(parts))
        bad[2]["data"]["model"] = "A2_1101"
        with self.assertRaises(self.M.Refused):
            self.merged(bad)                                                                 # another label
        bad = json.loads(json.dumps(parts))
        bad[0]["collections"] = ["h1", "d9_train", "d9_val"]                                 # declared != run
        bad[1]["collections"] = bad[1]["collections"] + ["d9_test"]
        with self.assertRaises(self.M.Refused):
            self.merged(bad)
        manifest = os.path.join(self.code, "STAGE_MANIFEST.sha256")
        self.M.PACKAGE_MANIFEST_SHA256 = "0" * 64
        with self.assertRaises(self.M.Refused):
            self.M.frozen_program(self.code)                                                 # not the registered package
        self.assertTrue(os.path.isfile(manifest))


class TestE1PartsKaggle(unittest.TestCase):
    """kaggle_eval.py e1-split / cpu --tasks e1:L:pK / collect, auto choice and merge_e1_parts.py end to end on the
    synthetic folder (outputs by the REAL e1_certified.main() on synthetic items)."""

    def setUp(self):
        import kaggle_eval as K
        import merge_e1_parts as M
        self.K, self.M = K, M
        self.S = Synthetic()
        nb = os.path.join(ROOT, "kaggle", "notebook_eval_models", "eval_models_kaggle.py")
        os.makedirs(self.S.p("kaggle/notebook_eval_models/x").rsplit(os.sep, 1)[0], exist_ok=True)
        shutil.copy(nb, self.S.p("kaggle/notebook_eval_models/eval_models_kaggle.py"))
        self.code, man = e1_synthetic_package(self.S.p("synthpkg/x").rsplit(os.sep, 1)[0])
        self.M.PACKAGE_MANIFEST_SHA256 = man
        self.wsha = H64("train-a3-s1101-f5-ws2s")
        self.assertEqual(self.k("dataset", "--build"), 0)
        self.assertEqual(self.k("dataset-recorded", "--folder", "kaggle/dataset_eval_models/build/v1"), 0)

    def tearDown(self):
        self.M.PACKAGE_MANIFEST_SHA256 = self.M.CODE_MANIFEST_SHA256
        self.S.close()

    def k(self, *argv):
        return self.K.main(list(argv) + ["--root", self.S.root])

    def rows(self, event):
        return [r for r in Q.read_jsonl(self.S.ctx().eval_ledger) if r.get("event") == event]

    def built(self, sess):
        return [r for r in self.rows("kaggle_eval_built") if r["session"] == sess][-1]

    def build_part(self, sess, part):
        self.assertEqual(self.k("cpu", "--session", sess, "--tasks", "e1:A3_1101:%s" % part, "--build",
                                "--dataset-ready"), 0)
        self.assertEqual(self.k("recorded", "--session", sess), 0)
        return self.built(sess)

    def session_output(self, sess, statuses):
        """SESSION_MANIFEST + sealed outputs of a built session; statuses {task id: status}; ok tasks get the REAL
        e1_certified.main() output for their collections."""
        row = self.built(sess)
        res = self.S.p("runs/kaggle_eval/%s/attempt1/evalm_%s/x" % (sess, sess)).rsplit(os.sep, 1)[0]
        table = json.loads(open(self.S.p(row["folder"] + "/eval_models_kaggle.py"), encoding="utf-8").read()
                           .split("TASKS = ", 1)[1].split("\nMODELS = ", 1)[0].replace("None", "null"))
        tasks = {}
        for t in table["p0"]:
            st = statuses.get(t["id"], "ok")
            d = os.path.join(res, "SEALED_DO_NOT_OPEN", t["id"] + ("" if st == "ok" else ".NOT_DONE"))
            fh = {}
            if st == "ok":
                run_real_e1_main(self.code, os.path.join(d, "e1_A3_1101.json"), "A3_1101", self.wsha, t.get("collections"))
                write(os.path.join(d, "stdout.txt"), "synthetic\n")
                fh = {"SEALED_DO_NOT_OPEN/%s/%s" % (t["id"], fn): Q.sha256_file(os.path.join(d, fn))
                      for fn in ("e1_A3_1101.json", "stdout.txt")}
            tasks[t["id"]] = {"kind": "e1", "label": t["label"], "key": None, "collections": t.get("collections"),
                              "process": "p0", "status": st, "weights_sha256": self.wsha, "files_sha256": fh}
        M = {"session": sess, "code_manifest_sha256": Q.REGISTERED["code_manifest_sha256"],
             "program_sha256": {"audit/eval_programs/e1_certified.py": self.M.E1_SHA256},
             "script_sha256_runtime": row["script_sha256"], "task_table": table, "tasks": tasks,
             "models_table": row["models_table"], "lists_table": row["lists_table"],
             "status": "DONE" if all(v["status"] == "ok" for v in tasks.values()) else "PARTIAL"}
        write(os.path.join(res, "SESSION_MANIFEST.json"), json.dumps(M))
        return self.k("collect", "--session", sess, "--path", "runs/kaggle_eval/%s/attempt1" % sess)

    def merge(self, *extra):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.M.main(["--label", "A3_1101", "--code", os.path.relpath(self.code, self.S.root), "--root",
                              self.S.root] + list(extra))
        return rc, buf.getvalue()

    def test_split_build_collect_merge(self):
        Q.append_eval(self.S.ctx(), "kaggle_eval_task_done", task="e1__A2_1101", kind="e1", label="A2_1101", key=None,
                      session="x", files_sha256={}, path="x")                          # A2_1101 done: A3_1101 is next
        self.assertEqual(self.k("cpu", "--session", "c001", "--tasks", "e1:A3_1101:p1", "--build", "--dataset-ready"), 2)
        self.assertEqual(self.k("e1-split", "--label", "A3_1101"), 2)                         # a reason is required
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "test"), 0)
        dec = self.rows("e1_split_decided")[-1]
        self.assertEqual([(p["part"], tuple(p["collections"])) for p in dec["parts"]], list(self.K.E1_SPLIT_MAIN))
        self.assertEqual(sorted(dec["required"]), sorted(self.K.MAIN_E1))
        self.assertEqual(self.k("cpu", "--session", "c001", "--tasks", "e1:A3_1101", "--build", "--dataset-ready"), 2)
        self.assertEqual(self.k("cpu", "--session", "c001", "--tasks", "e1:A3_1101:p9", "--build", "--dataset-ready"), 2)
        sess = {}
        for i, (part, cols) in enumerate(self.K.E1_SPLIT_MAIN):
            row = self.build_part("c%03d" % (i + 1), part)
            tid = "e1__A3_1101__%s" % part
            self.assertEqual(row["task_ids"], [tid])
            self.assertEqual(row["e1_parts"], {tid: list(cols)})
            sess[part] = "c%03d" % (i + 1)
        self.assertEqual(self.k("cpu", "--session", "c009", "--tasks", "e1:A3_1101:p1", "--build", "--dataset-ready"), 2)
        # the built notebook of a part: valid, passes --collections, its post-check accepts the part's own output
        import importlib.util
        spec = importlib.util.spec_from_file_location("nb_part", self.S.p("kaggle/notebook_eval_models/build/c002/"
                                                                           "eval_models_kaggle.py"))
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        nb.validate_session()
        t = nb.TASKS["p0"][0]
        c = nb.commands(t, "/w.safetensors", None, "/out")[0]
        self.assertEqual(c[c.index("--collections") + 1], ",".join(self.K.E1_SPLIT_MAIN[1][1]))
        outd = self.S.p("tmp/postcheck/x").rsplit(os.sep, 1)[0]
        run_real_e1_main(self.code, os.path.join(outd, "e1_A3_1101.json"), "A3_1101", self.wsha, t["collections"])
        self.assertTrue(nb.post_check(t, outd, None)["required_ok"])
        # auto choice: A3_1101's parts are all running -> the next label's full E1
        S = self.K.sessions(self.S.ctx())
        tasks, _h = self.K.auto_cpu(self.K.dataset_state(self.S.ctx()), S["done"], S["open_tasks"], 9.5, S)
        self.assertEqual([x["id"] for x in tasks], ["e1__A2_1102"])
        # p2 stopped at the deadline: visible, not merged, never rebuilt automatically
        for part in ("p1", "p3"):
            self.assertEqual(self.session_output(sess[part], {}), 0)
        self.assertEqual(self.session_output(sess["p2"], {"e1__A3_1101__p2": "killed_at_deadline"}), 0)
        col = [r for r in self.rows("kaggle_eval_collected") if r["session"] == sess["p2"]][-1]
        self.assertEqual(col["not_ok_status"], {"e1__A3_1101__p2": "killed_at_deadline"})
        done = [r for r in self.rows("kaggle_eval_task_done") if r["task"] == "e1__A3_1101__p1"][-1]
        self.assertEqual((done["part"], done["collections"]), ("p1", list(self.K.E1_SPLIT_MAIN[0][1])))
        rc, out = self.merge()
        self.assertEqual(rc, 2)
        self.assertIn("part e1__A3_1101__p2 NOT DONE: killed_at_deadline", out)
        self.assertFalse(self.rows("e1_parts_merged"))
        S = self.K.sessions(self.S.ctx())
        tasks, _h = self.K.auto_cpu(self.K.dataset_state(self.S.ctx()), S["done"], S["open_tasks"], 9.5, S)
        self.assertEqual([x["id"] for x in tasks], ["e1__A2_1102"])                       # p2 not retried
        self.assertEqual(len(self.rows("e1_split_decided")), 1)                          # no automatic re-split of a part
        # a human re-splits what p2 had, with NEW part names; parts done (p1, p3) are kept
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "again"), 2)  # default: parts exist
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "x", "--parts",
                                "p2=d11+d13_c+d13_heldout+d13_seen+d21"), 2)              # p2: name used before
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "x", "--parts",
                                "p4=d11+d13_c+d13_heldout+d13_seen"), 2)                  # d21 not covered
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "x", "--parts",
                                "p4=d11+d13_c+d13_heldout+d13_seen;p5=d21+d17"), 2)       # d17 done in p3
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "p2 stopped at the deadline", "--parts",
                                "p4=d11+d13_c+d13_heldout+d13_seen;p5=d21"), 0)
        S = self.K.sessions(self.S.ctx())
        tasks, _h = self.K.auto_cpu(self.K.dataset_state(self.S.ctx()), S["done"], S["open_tasks"], 9.5, S)
        self.assertEqual([x["id"] for x in tasks], ["e1__A3_1101__p4"])
        self.assertEqual(self.k("cpu", "--session", "c004", "--build", "--dataset-ready"), 0)     # automatic choice
        self.assertEqual(self.built("c004")["task_ids"], ["e1__A3_1101__p4"])
        self.assertEqual(self.k("recorded", "--session", "c004"), 0)
        self.assertEqual(self.k("cpu", "--session", "c005", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.built("c005")["task_ids"], ["e1__A3_1101__p5"])
        self.assertEqual(self.k("recorded", "--session", "c005"), 0)
        self.assertEqual(self.session_output("c004", {}), 0)
        rc, out = self.merge()
        self.assertEqual(rc, 2)                                                           # p5 still running
        self.assertIn("part e1__A3_1101__p5 NOT DONE: running", out)
        self.assertEqual(self.session_output("c005", {}), 0)
        rc, out = self.merge()
        self.assertEqual(rc, 0, out)
        # blind: only check names, part ids, the path and the SHA-256 (no result, count, summary or time)
        for line in out.splitlines():
            self.assertRegex(line, r"^(check [a-z0-9_]+: PASS|merged parts: [e1_A-Z0-9p, ]+|output: \S+|sha256: [0-9a-f]{64}"
                                   r"|hypotheses\.py config: .*|\[eval_ledger\] e1_parts_merged .*)$")
        self.assertNotRegex(out, r"\"summary\"|\"fixed\"|\"seconds\"|\"n\"|\"results\"")
        row = self.rows("e1_parts_merged")[-1]
        self.assertEqual(row["parts"], ["e1__A3_1101__p1", "e1__A3_1101__p3", "e1__A3_1101__p4", "e1__A3_1101__p5"])
        (rel, osha), = row["files_sha256"].items()
        f = os.path.join(self.S.root, *row["path"].split("/"), *rel.split("/"))
        self.assertEqual(rel, "SEALED_DO_NOT_OPEN/e1__A3_1101/e1_A3_1101.json")
        self.assertEqual(Q.sha256_file(f), osha)
        merged = json.load(open(f, encoding="utf-8"))
        full = run_real_e1_main(self.code, self.S.p("tmp/full/e1_A3_1101.json"), "A3_1101", self.wsha)
        self.assertEqual(strip_merge(merged), strip_merge(full))                          # what a full run writes
        self.assertEqual(json.dumps(merged["results"]), json.dumps(full["results"]))
        self.assertEqual([p["task"] for p in merged["merged_from_parts"]["parts"]], row["parts"])
        self.assertTrue(all(Q.sha256_file(self.S.p(p["file"])) == p["sha256"] for p in merged["merged_from_parts"]["parts"]))
        # downstream: the frozen hypotheses.py H1 test gives the same record from the merged file as from a full run
        import importlib.util
        spec = importlib.util.spec_from_file_location("hypotheses_test_copy", os.path.join(ROOT, "eval_programs",
                                                                                           "hypotheses.py"))
        HY = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(HY)
        a2 = run_real_e1_main(self.code, self.S.p("tmp/a2/e1_A2_1101.json"), "A2_1101", H64("train-a2-s1101-ws2s"))
        h_m = HY.h1_test({"A3_1101": merged, "A2_1101": a2}, {1101: "A2_1101"}, {1101: "A3_1101"})
        h_f = HY.h1_test({"A3_1101": full, "A2_1101": a2}, {1101: "A2_1101"}, {1101: "A3_1101"})
        self.assertEqual(h_m, h_f)
        self.assertGreater(h_m["groups"], 0)
        # the label's E1 is done: never offered again, never merged twice, no part built any more
        S = self.K.sessions(self.S.ctx())
        self.assertIn("e1__A3_1101", S["done"])
        tasks, _h = self.K.auto_cpu(self.K.dataset_state(self.S.ctx()), S["done"], S["open_tasks"], 9.5, S)
        self.assertNotIn("A3_1101", " ".join(x["id"] for x in tasks))
        self.assertEqual(self.merge()[0], 2)
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "x", "--parts", "p6=d17"), 2)
        self.assertEqual(self.k("cpu", "--session", "c009", "--tasks", "e1:A3_1101:p4", "--build", "--dataset-ready"), 2)

    def test_tampered_part_refused(self):
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "test"), 0)
        for i, (part, _c) in enumerate(self.K.E1_SPLIT_MAIN):
            self.build_part("c%03d" % (i + 1), part)
            self.assertEqual(self.session_output("c%03d" % (i + 1), {}), 0)
        row = [r for r in self.rows("kaggle_eval_task_done") if r["task"] == "e1__A3_1101__p3"][-1]
        f = os.path.join(self.S.root, *row["path"].split("/"), "SEALED_DO_NOT_OPEN", "e1__A3_1101__p3", "stdout.txt")
        write(f, "changed\n")
        rc, out = self.merge()
        self.assertEqual(rc, 2)
        self.assertIn("check files_sha256_verified: FAIL", out)
        write(f, "synthetic\n")
        self.assertEqual(self.merge()[0], 0)
        # review m5: a merge stopped after its file but before its ledger row can simply be run again
        row = self.rows("e1_parts_merged")[-1]
        (rel, osha), = row["files_sha256"].items()
        out_f = os.path.join(self.S.root, *row["path"].split("/"), *rel.split("/"))
        led = self.S.ctx().eval_ledger
        lines = [l for l in open(led, encoding="utf-8").read().splitlines() if '"e1_parts_merged"' not in l]
        write(led, "\n".join(lines) + "\n", "w")                                         # (synthetic ledger only)
        self.assertEqual(self.merge()[0], 0)
        self.assertEqual(self.rows("e1_parts_merged")[-1]["files_sha256"], {rel: osha})
        self.assertEqual(Q.sha256_file(out_f), osha)
        self.assertFalse(os.path.exists(out_f + ".tmp"))
        lines = [l for l in open(led, encoding="utf-8").read().splitlines() if '"e1_parts_merged"' not in l]
        write(led, "\n".join(lines) + "\n", "w")
        write(out_f, "{}")                                                                # another file there: refused
        rc, out = self.merge()
        self.assertEqual(rc, 2)
        self.assertIn("check existing_output_identical: FAIL", out)
        self.assertFalse(self.rows("e1_parts_merged"))

    def test_killed_full_e1_becomes_parts(self):
        Q.append_eval(self.S.ctx(), "kaggle_eval_task_done", task="e1__A2_1101", kind="e1", label="A2_1101", key=None,
                      session="x", files_sha256={}, path="x")                          # A2 done: A3 is next
        self.assertEqual(self.k("cpu", "--session", "c001", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.built("c001")["task_ids"], ["e1__A3_1101"])
        self.assertNotIn("e1_parts", self.built("c001"))                                  # full E1 row unchanged
        self.assertEqual(self.k("recorded", "--session", "c001"), 0)
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "x"), 2)    # full E1 running
        self.assertEqual(self.session_output("c001", {"e1__A3_1101": "killed_at_deadline"}), 0)
        dec = self.rows("e1_split_decided")
        self.assertEqual(len(dec), 1)
        self.assertIn("killed_at_deadline", dec[0]["reason"])
        self.assertEqual([p["part"] for p in dec[0]["parts"]], ["p1", "p2", "p3"])
        for i in range(3):
            self.assertEqual(self.k("cpu", "--session", "c%03d" % (i + 2), "--build", "--dataset-ready"), 0)
            self.assertEqual(self.built("c%03d" % (i + 2))["task_ids"], ["e1__A3_1101__p%d" % (i + 1)])
        self.assertEqual(self.k("cpu", "--session", "c005", "--build", "--dataset-ready"), 0)
        self.assertNotIn("A3_1101", self.built("c005")["task_ids"][0])
        # a full E1 that failed otherwise (not the deadline) is not split automatically (unchanged behaviour)
        self.assertEqual(self.k("recorded", "--session", "c005"), 0)
        tid = self.built("c005")["task_ids"][0]
        self.assertEqual(self.session_output("c005", {tid: "failed_rc"}), 0)
        self.assertEqual(len(self.rows("e1_split_decided")), 1)
        col = [r for r in self.rows("kaggle_eval_collected") if r["session"] == "c005"][-1]
        self.assertEqual(col["not_ok_status"], {tid: "failed_rc"})
        # review B1: ... and it is not retried whole automatically; by hand only with --rebuild-failed (recorded)
        S = self.K.sessions(self.S.ctx())
        tasks, _h = self.K.auto_cpu(self.K.dataset_state(self.S.ctx()), S["done"], S["open_tasks"], 9.5, S)
        self.assertNotEqual([x["id"] for x in tasks], [tid])
        spec = tid.replace("__", ":")
        self.assertEqual(self.k("cpu", "--session", "c006", "--tasks", spec, "--build", "--dataset-ready"), 2)
        self.assertEqual(self.k("cpu", "--session", "c006", "--tasks", spec, "--build", "--dataset-ready",
                                "--rebuild-failed"), 0)
        self.assertEqual(self.built("c006")["rebuild_of_not_ok"], [tid])
        self.assertNotIn("rebuild_of_not_ok", self.built("c005"))

    def test_B1_old_collected_row_without_status(self):
        """c006 was collected before 2026-12-08: its row has not_ok but no not_ok_status.  The status is read from its
        SESSION_MANIFEST.json; the full E1 is not rebuilt (auto or by hand) until a split is recorded."""
        Q.append_eval(self.S.ctx(), "kaggle_eval_task_done", task="e1__A2_1101", kind="e1", label="A2_1101", key=None,
                      session="x", files_sha256={}, path="x")
        self.assertEqual(self.k("cpu", "--session", "c001", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.built("c001")["task_ids"], ["e1__A3_1101"])
        self.assertEqual(self.k("recorded", "--session", "c001"), 0)
        write(self.S.p("runs/kaggle_eval/c001/attempt1/evalm_c001/SESSION_MANIFEST.json"), json.dumps(
            {"session": "c001", "status": "PARTIAL", "tasks": {"e1__A3_1101": {"status": "killed_at_deadline"}}}))
        Q.append_eval(self.S.ctx(), "kaggle_eval_collected", session="c001", ok=[], not_ok=["e1__A3_1101"],
                      duplicates_not_recorded=[], released=[], status="PARTIAL")          # the old row's fields
        S = self.K.sessions(self.S.ctx())
        self.assertEqual(S["not_ok"], {"e1__A3_1101": "killed_at_deadline"})
        self.assertEqual(self.k("cpu", "--session", "c002", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.built("c002")["task_ids"], ["e1__A2_1102"])                  # A3_1101 not retried
        self.assertEqual(self.k("cpu", "--session", "c003", "--tasks", "e1:A3_1101", "--dataset-ready"), 2)
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "c001 killed (old row)"), 0)
        self.assertEqual(self.k("cpu", "--session", "c003", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.built("c003")["task_ids"], ["e1__A3_1101__p1"])

    def test_m1_abandoned_part_not_rebuilt_automatically(self):
        Q.append_eval(self.S.ctx(), "kaggle_eval_task_done", task="e1__A2_1101", kind="e1", label="A2_1101", key=None,
                      session="x", files_sha256={}, path="x")
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "test"), 0)
        self.build_part("c001", "p1")                                                     # pushed, then abandoned
        self.assertEqual(self.k("abandon", "--session", "c001", "--reason", "error, no output", "--force"), 0)
        self.assertEqual(self.k("cpu", "--session", "c002", "--tasks", "e1:A3_1101:p2", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.k("abandon", "--session", "c002", "--reason", "never pushed"), 0)   # ran nothing
        S = self.K.sessions(self.S.ctx())
        self.assertEqual(S["not_ok"].get("e1__A3_1101__p1"), "abandoned after push")
        self.assertNotIn("e1__A3_1101__p2", S["not_ok"])
        self.assertEqual(self.k("cpu", "--session", "c003", "--build", "--dataset-ready"), 0)
        self.assertEqual(self.built("c003")["task_ids"], ["e1__A3_1101__p2"])              # p1 skipped, p2 rebuilt
        self.assertEqual(self.k("cpu", "--session", "c004", "--tasks", "e1:A3_1101:p1", "--dataset-ready"), 2)
        self.assertEqual(self.k("cpu", "--session", "c004", "--tasks", "e1:A3_1101:p1", "--dataset-ready",
                                "--rebuild-failed"), 0)

    def test_M1_part_sessions_padded_to_the_deadline(self):
        import importlib.util
        import types
        self.assertEqual(self.k("e1-split", "--label", "A3_1101", "--reason", "test"), 0)
        self.assertEqual(self.k("cpu", "--session", "c001", "--tasks", "e1:A3_1101:p3", "--build", "--dataset-ready"), 0)
        spec = importlib.util.spec_from_file_location("nb_pad", self.S.p("kaggle/notebook_eval_models/build/c001/"
                                                                          "eval_models_kaggle.py"))
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        tgt = nb.pad_target_h()
        kill_h = nb.DEADLINE_H + (nb.GRACE_S + 2 * 60) / 3600.0                        # last moment a kill can end
        self.assertGreater(tgt, kill_h)                                                 # finished == stopped in length
        self.assertLess(tgt, self.K.PUSH_TIMEOUT_S / 3600.0 - 0.5)                       # far from the push timeout
        self.assertLess(tgt, 12.0 - 1.0)                                                # and from Kaggle's 12 h
        slept = []
        nb.time = types.SimpleNamespace(time=lambda: nb.T0 + 3600.0, sleep=slept.append)   # a part done after 1 h
        nb.MAN["tasks"] = {"e1__A3_1101__p3": {"status": "ok"}}
        nb.pad_cpu_session()
        self.assertAlmostEqual(slept[0], (tgt - 1.0) * 3600.0)
        self.assertEqual((nb.MAN["pad_target_h"], nb.MAN["pad_exceeded"]), (tgt, False))
        nb.TASKS = {"p0": [{"id": "e1__A3_1101", "kind": "e1", "label": "A3_1101", "collections": None}], "p1": []}
        self.assertEqual(nb.pad_target_h(), tgt)                                        # full E1: same pad (2nd review)
        nb.TASKS = {"p0": [{"id": "e3b__A0", "kind": "e3b", "label": "A0"}], "p1": []}
        self.assertEqual(nb.pad_target_h(), nb.PAD_TARGET_H)


class TestEvalShim(unittest.TestCase):
    """A synthetic weight file with metadata {"p6": "x"} and no model_id (A0's tensors, rewritten header, in a temporary
    folder that is deleted): the frozen loader refuses it without the shim, reads it with the shim (PYTHONPATH), the file's
    bytes are unchanged, A0 itself is untouched; the embedded copies of the shim are byte-identical; the job's and the
    notebook's self-checks pass on it."""
    A0 = os.path.join(ROOT, "downloads", "nvidia_weights", "fast", Q.A0_WEIGHTS_NAME)
    SHIM = os.path.join(ROOT, "eval_shim", "sitecustomize.py")

    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(cls.A0):
            raise unittest.SkipTest("local released weights not present")
        cls.tmp = tempfile.mkdtemp(prefix="evalq_shim_")
        raw = open(cls.A0, "rb").read()
        n = int.from_bytes(raw[:8], "little")
        hdr = json.loads(raw[8:8 + n])
        hdr["__metadata__"] = {"p6": "x"}                      # the study export's marker, no model_id
        h = json.dumps(hdr, separators=(",", ":")).encode()
        h += b" " * ((8 - len(h) % 8) % 8)
        cls.p6file = os.path.join(cls.tmp, "p6_synthetic.safetensors")
        with open(cls.p6file, "wb") as f:
            f.write(len(h).to_bytes(8, "little") + h + raw[8 + n:])
        cls.p6sha = Q.sha256_file(cls.p6file)
        shutil.copy(cls.SHIM, os.path.join(cls.tmp, "sitecustomize.py"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def load(self, path, shim):
        code = ("import sys,json; sys.path[:0]=[%r,%r,%r]\nimport eval_common as EC, st_reader\n"
                "try:\n    net,info=EC.load_eval_net(%r); r={'ok':True,'sha':info['file_sha256'],'layers':len(net.layers)}\n"
                "except Exception as e:\n    r={'ok':False,'err':type(e).__name__}\n"
                "r['md']=st_reader.read_safetensors(%r).metadata; print('R='+json.dumps(r))\n") % (
            os.path.join(ROOT, "release", "src"), os.path.join(ROOT, "data_prep"), os.path.join(ROOT, "eval_programs"),
            path, path)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        if shim:
            env["PYTHONPATH"] = self.tmp
        p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, cwd=self.tmp)
        line = [l for l in p.stdout.splitlines() if l.startswith("R=")]
        self.assertTrue(line, p.stdout + p.stderr)
        return json.loads(line[-1][2:])

    def test_shim_hash_and_embedded_copies(self):
        self.assertEqual(Q.sha256_file(self.SHIM), Q.EVAL_SHIM_SHA256)
        t = open(JOB_SH, encoding="utf-8").read()
        blk = t.split("<<'P6SHIM'\n", 1)[1].split("\nP6SHIM\n", 1)[0] + "\n"
        self.assertEqual(hashlib.sha256(blk.encode()).hexdigest(), Q.EVAL_SHIM_SHA256)
        self.assertIn('env PYTHONPATH="$SHIM_DIR"', t)
        self.assertNotIn("env -u PYTHONPATH", t)
        import importlib.util
        spec = importlib.util.spec_from_file_location("nb_shim", os.path.join(ROOT, "kaggle", "notebook_eval_models",
                                                                             "eval_models_kaggle.py"))
        nb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nb)
        self.assertEqual(hashlib.sha256(nb.EVAL_SHIM_SOURCE.encode()).hexdigest(), Q.EVAL_SHIM_SHA256)
        self.assertEqual(nb.child_env()["PYTHONPATH"], nb.SHIM_DIR)
        self.assertEqual(nb.child_env(0)["PYTHONPATH"], nb.SHIM_DIR)
        for f in (JOB_SH, os.path.join(ROOT, "kaggle", "notebook_eval_models", "eval_models_kaggle.py")):
            code = "\n".join(l for l in open(f, encoding="utf-8").read().splitlines() if not l.lstrip().startswith("#"))
            self.assertIsNone(re.search(r'(PY|python|executable)[^\n]*[\s\[,]"?-[IE]"?[\s,\]]', code), f)   # no -I/-E

    def test_p6_file_needs_and_gets_the_shim(self):
        r = self.load(self.p6file, shim=False)
        self.assertFalse(r["ok"])                                  # the frozen loader alone refuses it
        r = self.load(self.p6file, shim=True)
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["sha"], r["layers"]), (self.p6sha, 4))
        self.assertEqual(r["md"].get("model_id"), "1")
        self.assertEqual(Q.sha256_file(self.p6file), self.p6sha)   # bytes on disk unchanged

    def test_a0_untouched(self):
        r = self.load(self.A0, shim=True)
        self.assertTrue(r["ok"])
        self.assertEqual(r["sha"], Q.A0_WEIGHTS_SHA)
        self.assertNotIn("p6_eval_shim", r["md"])

    def test_job_selfcheck_block_on_the_p6_file(self):
        blk = heredocs(JOB_SH)[5]
        self.assertIn("load_eval_net", blk)
        f = os.path.join(self.tmp, "selfcheck.py")
        write(f, blk)
        out = os.path.join(self.tmp, "sc.json")
        args = [sys.executable, "-B", f, os.path.join(ROOT, "release", "src"), os.path.join(ROOT, "data_prep"),
                os.path.join(ROOT, "eval_programs"), self.p6file, self.p6sha, out]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.assertNotEqual(subprocess.run(args, capture_output=True, env=env, cwd=self.tmp).returncode, 0)
        env["PYTHONPATH"] = self.tmp
        r = subprocess.run(args, capture_output=True, text=True, env=env, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(json.load(open(out))["checks"]["shim_active_in_this_process"])


LANES_DIR = os.path.join(ROOT, "gcp_kit", "jobs", "e2_model_lanes")
LANES_SH = os.path.join(LANES_DIR, "job.sh")


@unittest.skipUnless(os.path.isfile(LANES_SH), "gcp_kit/jobs/e2_model_lanes/job.sh not written yet")
class TestLanesJob(unittest.TestCase):
    """The job that evaluates several pairs at once (2026-12-11): it is the smoke-tested job plus the listed changes;
    its spec block accepts the spec eval_queue writes in that mode and refuses any other threads / pairs-at-once
    value; the launcher's planning in that mode."""

    @classmethod
    def setUpClass(cls):
        t = open(LANES_SH, encoding="utf-8").read()
        cls.text = t
        cls.threads = int(re.search(r"^THREADS_PER_WORKER=(\d+)", t, re.M).group(1))
        cls.lanes = int(re.search(r"^LANES_D9=(\d+)", t, re.M).group(1))
        cls.tmp = tempfile.mkdtemp(prefix="evalq_lanes_")
        cls.S = Synthetic()
        cls.keep = (Q.JOB_KIND, Q.THREADS_PER_WORKER, Q.PAIRS_AT_ONCE_D9, Q.D9_SPEEDUP, Q.SMOKE_LABEL)
        Q.JOB_KIND, Q.THREADS_PER_WORKER, Q.PAIRS_AT_ONCE_D9, Q.D9_SPEEDUP, Q.SMOKE_LABEL = \
            "e2_model_lanes", cls.threads, cls.lanes, 1.5, "A0LANES"
        write(cls.S.p("gcp_kit/jobs/e2_model_lanes/job.sh"), "#!/bin/bash\n# lanes %s\n" % Q.EVAL_SHIM_SHA256)

    @classmethod
    def tearDownClass(cls):
        Q.JOB_KIND, Q.THREADS_PER_WORKER, Q.PAIRS_AT_ONCE_D9, Q.D9_SPEEDUP, Q.SMOKE_LABEL = cls.keep
        cls.S.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_written_by_its_program(self):
        r = subprocess.run([sys.executable, "-B", os.path.join(LANES_DIR, "make_job_lanes.py"), "--lanes", str(self.lanes),
                            "--threads", str(self.threads), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(heredocs(LANES_SH)), len(heredocs(JOB_SH)))
        blk = self.text.split("<<'P6SHIM'\n", 1)[1].split("\nP6SHIM\n", 1)[0] + "\n"
        self.assertEqual(hashlib.sha256(blk.encode()).hexdigest(), Q.EVAL_SHIM_SHA256)
        for old, new in zip(heredocs(JOB_SH)[2:5], heredocs(LANES_SH)[2:5]):      # A0 records, remote_done, record
            self.assertEqual(old, new)
        self.assertEqual(heredocs(JOB_SH)[6], heredocs(LANES_SH)[6])               # the per-pair checks: untouched

    def validate(self, spec, threads=None, lanes=None):
        sp = os.path.join(self.tmp, "E2_JOB.json")
        write(sp, json.dumps(spec))
        f = os.path.join(self.tmp, "spec_block.py")
        write(f, heredocs(LANES_SH)[1])
        reg = Q.REGISTERED
        return subprocess.run([sys.executable, "-B", f, sp, spec["job"], "bk-test", os.path.join(ROOT, "eval_programs"),
                               os.path.join(self.tmp, "pairs.tsv"), os.path.join(self.tmp, "a0.env"),
                               reg["code_manifest_sha256"], reg["audit/eval_programs/e2_ler_fast.py"],
                               reg["audit/eval_programs/e2_ler.py"], reg["audit/eval_programs/eval_common.py"],
                               reg["audit/data_prep/eval_fp16.py"], reg["audit/gcp_kit/jobs/requirements_p6.txt"],
                               Q.EVAL_SHIM_SHA256, str(threads or self.threads), str(lanes or self.lanes)],
                              capture_output=True, text=True)

    def test_spec_and_planning_in_lanes_mode(self):
        c = self.S.ctx()
        self.assertTrue(c.job_sh.replace("\\", "/").endswith("gcp_kit/jobs/e2_model_lanes/job.sh"))
        res = Q.plan_next(c, args(smoke_a0=True))
        act = res["action"]
        self.assertEqual(len(act["batch"]), 4)
        self.assertEqual({p["label"] for p in act["batch"]}, {"A0LANES"})
        self.assertEqual(sorted(p["p"] for p in act["batch"]), ["0.003", "0.003", "0.006", "0.006"])
        spec = act["spec"]
        self.assertEqual((spec["threads_per_worker"], spec["pairs_at_once_d9"]), (self.threads, self.lanes))
        r = self.validate(spec)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotEqual(self.validate(spec, threads=self.threads % 4 + 1).returncode, 0)
        self.assertNotEqual(self.validate(spec, lanes=self.lanes + 1).returncode, 0)
        old = json.loads(json.dumps(spec))
        del old["pairs_at_once_d9"]
        self.assertNotEqual(self.validate(old).returncode, 0)
        self.assertTrue(any("stage_inputs.sh" in x["argv"] and x["argv"][-1].endswith(":e2_model_lanes")
                            for x in res["commands"]))
        # planning hours: all lanes busy -> 1 / speed-up of the one-at-a-time sum; a single long pair gains nothing
        d9 = [{"d": 9, "p": "0.0015", "est_h": 2.2}] * 4
        self.assertAlmostEqual(Q.run_hours(d9), round(Q.SETUP_H + 4 * 2.2 * 1.3 / 1.5, 2))
        one = [{"d": 9, "p": "0.001", "est_h": 3.8}]
        self.assertAlmostEqual(Q.run_hours(one), round(Q.SETUP_H + 3.8 * 1.3 * self.lanes / 1.5, 2))
        mixed = d9 + [{"d": 11, "p": "0.003", "est_h": 0.5}]
        self.assertAlmostEqual(Q.run_hours(mixed), round(Q.SETUP_H + (4 * 2.2 + 0.5) * 1.3, 2))    # one lane: d = 11
        # the marker: several at once -> the job's threads and its number of lanes; one at a time -> 4 threads
        pair, lsha = spec["pairs"][0], spec["a0"]["lists_json_sha256"]
        self.assertIn("_d9_", pair["key"])
        vm = lambda **m: Q.verify_marker(m, pair, lsha)   # noqa: E731
        got = vm(threads_per_worker=self.threads, pairs_at_once=self.lanes)
        self.assertNotIn("threads_per_worker", got)
        self.assertNotIn("pairs_at_once", got)
        got = vm(threads_per_worker=4, pairs_at_once=1)
        self.assertNotIn("threads_per_worker", got)
        self.assertNotIn("pairs_at_once", got)
        if self.threads != 4:
            self.assertIn("threads_per_worker", vm(threads_per_worker=4, pairs_at_once=self.lanes))
            self.assertIn("threads_per_worker", vm(threads_per_worker=self.threads, pairs_at_once=1))
        self.assertIn("pairs_at_once", vm(threads_per_worker=self.threads, pairs_at_once=self.lanes + 1))
        d11 = dict(pair, key=pair["key"].replace("_d9_", "_d11_"))
        self.assertIn("pairs_at_once", Q.verify_marker({"threads_per_worker": self.threads,
                                                        "pairs_at_once": self.lanes}, d11, lsha))
        # Spot or standard for long lists: lists that run together are lost together
        longl = [{"est_h": 2.2, "d": 9}, {"est_h": 3.8, "d": 9}]
        prov, det = Q.recommend_provisioning(longl, 0.05, 0.9246, 0.5657)
        self.assertAlmostEqual(det["longest_list_h"], (2.2 + 3.8) / 1.5)
        self.assertAlmostEqual(det["standard_eur"], round(((2.2 + 3.8) / 1.5 + Q.SETUP_H) * 0.9246, 2))

    def test_dated_note_interlock(self):
        c = self.S.ctx()
        sha = Q.sha256_file(c.job_sh)
        for row in ({"event": "e2_model_push", "job": "e2m-smoke09", "attempt": 1, "job_sh_sha256": sha,
                     "pairs": ["A0LANES:s1101_d9_p0.006"], "spec_path": "x"},
                    {"event": "e2_model_pair_done", "label": "A0LANES", "key": "s1101_d9_p0.006"},
                    {"event": "e2_model_job_closed", "job": "e2m-smoke09"},
                    {"event": "e2_model_smoke_verdict", "job": "e2m-smoke09", "verdict": "PASS"}):
            write(self.S.p("orchestrator/eval_ledger.jsonl"), json.dumps(row) + "\n", "a")
        self.assertTrue(Q.smoke_status(c, Q.eval_state(c))["pass_current"])
        keep = open(c.deviations, encoding="utf-8").read() if os.path.exists(c.deviations) else None
        try:
            write(c.deviations, "# Deviations\n\n## some other entry\n- e2_model_lanes/job.sh without its hash\n")
            probs = Q.preflight(c, args(), skip_gcloud=True)
            self.assertTrue(len(probs) == 1 and "no dated note" in probs[0] and sha in probs[0], probs)
            self.assertEqual(Q.preflight(c, args(smoke_a0=True), skip_gcloud=True), [])      # the smoke needs no note
            write(c.deviations, "\n## 2026-12-12 note\n- `gcp_kit/jobs/e2_model_lanes/job.sh`, SHA-256 %s\n" % sha, "a")
            self.assertEqual(Q.preflight(c, args(), skip_gcloud=True), [])
            write(c.job_sh, "# changed\n", "a")                                             # another text: both again
            probs = Q.preflight(c, args(), skip_gcloud=True)
            self.assertTrue(any("no PASS smoke verdict" in x for x in probs) and any("no dated note" in x for x in probs))
        finally:
            write(c.job_sh, "#!/bin/bash\n# lanes %s\n" % Q.EVAL_SHIM_SHA256)
            if keep is None:
                os.remove(c.deviations)
            else:
                write(c.deviations, keep)

    def test_a_batch_is_all_d9_or_has_none(self):
        def pair(d, tier, est=0.3):
            return {"available": True, "d": d, "est_h": est, "cls": "P2" if d == 9 else "P3", "tier": tier}
        yes = lambda pairs, extra: True
        got = Q.build_batch([pair(9, 10), pair(9, 10), pair(11, 20), pair(9, 30)], 13.0, yes)
        self.assertEqual([p["d"] for p in got], [9, 9])            # the d = 11 pair would switch the job to one at a time
        got = Q.build_batch([pair(11, 20), pair(13, 20), pair(9, 30)], 13.0, yes)
        self.assertEqual([p["d"] for p in got], [11, 13])
        kind = Q.JOB_KIND
        try:
            Q.JOB_KIND = "e2_model"                                # one pair at a time: mixing costs nothing
            got = Q.build_batch([pair(9, 10), pair(11, 20)], 13.0, yes)
            self.assertEqual([p["d"] for p in got], [9, 11])
        finally:
            Q.JOB_KIND = kind

    def test_job_text_threads(self):
        self.assertIn("\nTHREADS_ONE_PAIR=4 ", self.text)
        self.assertEqual(self.text.count('if [ "$LANES" = 1 ]; then THREADS_PER_WORKER="$THREADS_ONE_PAIR"; fi'), 1)
        a = self.text.index('if [ "$LANES" = 1 ]; then THREADS_PER_WORKER')
        self.assertLess(self.text.index("job spec refused"), a)          # the spec is checked with the lanes value
        self.assertLess(a, self.text.index("( lane ) &"))                # and the lanes start after the switch

    def test_shipped_mode_matches_the_job_on_disk(self):
        kind, threads, lanes, speedup, label = SHIPPED
        self.assertIn(kind, ("e2_model", "e2_model_lanes"))
        self.assertEqual(Q.THREADS_ONE_PAIR, 4)
        if kind == "e2_model_lanes":
            self.assertEqual((threads, lanes, label), (self.threads, self.lanes, "A0LANES"))
            self.assertTrue(1.0 <= speedup <= 1.127)                     # never more than measured once started
        else:
            self.assertEqual(label, "A0SMOKE")
        self.assertIn(IN_FORCE[0], ("e2_model", kind))
        self.assertEqual(IN_FORCE[0], Q.kind_in_force())
        self.assertEqual(IN_FORCE[1], "A0SMOKE" if IN_FORCE[0] == "e2_model" else "A0LANES")

    def test_two_at_once_is_used_only_with_its_switch_file(self):
        """Section 13: the job is used only once the file written after the note is on OSF names its script."""
        root = tempfile.mkdtemp(prefix="evalq_switch_")
        keep = Q.PREPARED_KIND
        try:
            Q.PREPARED_KIND = "e2_model_lanes"
            job = os.path.join(root, "gcp_kit", "jobs", "e2_model_lanes", "job.sh")
            write(job, "#!/bin/bash\n# a job script\n")
            sha = Q.sha256_file(job)
            on = os.path.join(root, "orchestrator", "E2_TWO_AT_ONCE_ON.txt")
            self.assertFalse(Q.two_at_once_on(root))
            self.assertEqual(Q.kind_in_force(root), "e2_model")                 # no file: the registered way
            write(on, "the note of another script: %s\n" % H64("another"))
            self.assertEqual(Q.kind_in_force(root), "e2_model")
            write(on, "2026-12-12T10:00:00Z, the author: the note is on OSF. Job script %s\n" % sha)
            self.assertTrue(Q.two_at_once_on(root))
            self.assertEqual(Q.kind_in_force(root), "e2_model_lanes")
            write(job, "#!/bin/bash\n# a changed job script\n")                 # the file does not cover a changed script
            self.assertEqual(Q.kind_in_force(root), "e2_model")
            Q.PREPARED_KIND = "e2_model"
            self.assertEqual(Q.kind_in_force(root), "e2_model")
        finally:
            Q.PREPARED_KIND = keep
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
