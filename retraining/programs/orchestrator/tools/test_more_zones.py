# -*- coding: utf-8 -*-
"""Synthetic tests for more_zones.py (no network, no ledger write):  python -B orchestrator/tools/test_more_zones.py"""
import csv
import datetime as dt
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import more_zones as mz  # noqa: E402

FIELDS = ["time_utc", "event", "job_id", "attempt", "vm_name", "zone", "region", "machine_type", "provisioning",
          "accelerator", "image", "est_hours", "max_run_hours", "est_cost_eur", "max_cost_eur", "measured_hours",
          "measured_cost_eur", "billed_cost_eur", "outcome", "prices_retrieved", "note"]
REG = {"standard": 0.8972, "spot": 0.5383}
DAY = dt.date(2026, 12, 17)


def ledger(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def launch(job, att, zone, prov="standard", maxh=2.75, maxc=2.59, region="europe-west4", machine="g2-standard-8"):
    return {"event": "launch", "job_id": job, "attempt": att, "zone": zone, "region": region, "machine_type": machine,
            "provisioning": prov, "max_run_hours": maxh, "max_cost_eur": maxc}


def end(job, att, zone, prov="standard", hours=2.0, cost=1.85, region="europe-west4", machine="g2-standard-8"):
    return {"event": "end", "job_id": job, "attempt": att, "zone": zone, "region": region, "machine_type": machine,
            "provisioning": prov, "measured_hours": hours, "measured_cost_eur": cost}


def manual(kind, job, att, eur):
    return {"event": "manual", "measured_cost_eur": eur, "note": "%s job=%s attempt=%s zone=x" % (kind, job, att)}


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.c = mz.conf()
        self.reg = os.path.join(self.d, "study_settings.env")
        self.ov = os.path.join(self.d, "copy.env")
        shutil.copyfile(mz.REGISTERED, self.reg)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def probs(self):
        return mz.override_problems(self.reg, self.ov, self.c, today=DAY)

    def test_copy_differs_only_in_zones(self):
        mz.make_override(self.reg, self.ov, self.c)
        self.assertEqual(self.probs(), [])
        a, b = open(self.reg, encoding="utf-8").read().split("\n"), open(self.ov, encoding="utf-8").read().split("\n")
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        self.assertEqual(len(a), len(b))
        self.assertEqual(len(diff), 1)
        self.assertTrue(diff[0][1].startswith('ZONES="europe-west4-a europe-west4-b europe-west4-c us-central1-a '))
        self.assertEqual(diff[0][1].count('"'), 2)
        self.assertEqual(diff[0][0].split('"')[2], diff[0][1].split('"')[2])        # the comment is kept

    def test_smoke_copy_has_the_extra_zones_only(self):
        mz.make_smoke_copy(self.reg, self.ov, self.c)
        self.assertEqual(mz.copy_problems(self.reg, self.ov, mz.extra_zones(self.c), self.c), [])
        self.assertTrue(mz.copy_problems(self.reg, self.ov, mz.all_zones(self.c), self.c))
        self.assertNotIn("europe-west4", " ".join(mz.extra_zones(self.c)))

    def test_the_real_files_are_the_pinned_ones(self):
        self.assertEqual(mz.override_problems(today=DAY), [])
        self.assertEqual(mz.sha256_file(mz.CONF), mz.CONF_SHA256)
        self.assertEqual(mz.sha256_file(mz.OVERRIDE), mz.OVERRIDE_SHA256)
        self.assertEqual(mz.copy_problems(mz.REGISTERED, mz.SMOKE_COPY, mz.extra_zones(self.c), self.c), [])

    def test_any_other_change_is_refused(self):
        mz.make_override(self.reg, self.ov, self.c)
        txt = open(self.ov, encoding="utf-8").read()
        for bad in (txt.replace('MAX_CONCURRENT_VMS="1"', 'MAX_CONCURRENT_VMS="2"'),
                    txt.replace('BUDGET_EUR="269.43"', 'BUDGET_EUR="369.43"'),
                    txt.replace("europe-west4-a europe-west4-b", "europe-west4-b europe-west4-a"),
                    txt.replace(" europe-west3-b", " europe-west3-b asia-east1-a"),
                    txt.replace(" europe-west1-b", ""),
                    txt.replace("europe-west4-a europe-west4-b", "europe-west4-a  europe-west4-b"),     # two spaces
                    txt.replace("europe-west4-a europe-west4-b", "europe-west4-a\teurope-west4-b"),
                    txt.replace("# tried in this order", "# tried in that order"),
                    txt + "\nEXTRA=1"):
            self.assertNotEqual(bad, txt)
            with open(self.ov, "w", encoding="utf-8", newline="") as f:
                f.write(bad)
            self.assertTrue(self.probs(), bad[:60])
        os.remove(self.ov)
        self.assertTrue(self.probs())

    def test_stale_prices_and_bad_conf_are_refused(self):
        self.assertEqual(mz.conf_problems(self.c, dt.date(2026, 12, 31)), [])
        self.assertTrue(mz.conf_problems(self.c, dt.date(2027, 1, 1)))
        self.assertTrue(mz.conf_problems(self.c, dt.date(2026, 12, 16)))
        bad = dict(self.c, extra=self.c["extra"] + [dict(self.c["extra"][0])])
        self.assertTrue(mz.conf_problems(bad, DAY))

    def test_price_part(self):
        c = self.c
        self.assertEqual(mz.price_part(c, "europe-west1", "standard", 2.0, "g2-standard-8", 1.85, REG), 0.09)
        self.assertEqual(mz.price_part(c, "europe-west3", "spot", 1.0, "g2-standard-8", 0.6, REG), 0.09)
        self.assertEqual(mz.price_part(c, "europe-west3", "standard", 0.0, "g2-standard-8", 0.05, REG), 0.0)
        self.assertEqual(mz.price_part(c, "asia-east1", "standard", 1.0, "g2-standard-8", 1.0, REG), 0.11)   # dearest
        self.assertEqual(mz.price_part(c, "europe-west3", "standard", 1.0, "g2-standard-16", 1.25, REG), 0.16)  # ratio
        self.assertEqual(mz.price_part(c, "europe-west1", "standard", 5.0, "g2-standard-8", 5.0,
                                       {"standard": 2.0, "spot": 2.0}), 0.0)
        # the worst case of one training attempt in the dearest region stays below 1 EUR per attempt before transfer
        self.assertEqual(mz.price_part(c, "europe-west3", "standard", 3.55, "g2-standard-8", 0, REG), 0.39)

    def test_bound_then_settle(self):
        p = os.path.join(self.d, "ledger.csv")
        ledger(p, [launch("train-x", 7, "europe-west1-b"), end("train-x", 7, "europe-west1-b"),
                   manual(mz.BOUND, "train-x", 7, 0.27),                      # its bound is booked: settle waits
                   launch("train-x", 71, "europe-west1-c"),                   # running: bound (7 must not hide 71)
                   launch("train-y", 1, "europe-west4-c"), end("train-y", 1, "europe-west4-c"),     # registered region
                   launch("train-z", 2, "europe-west3-b", prov="spot"),
                   end("train-z", 2, "europe-west3-b", prov="spot", hours=1.0),
                   end("train-z", 2, "europe-west3-b", prov="spot", hours=1.0),                     # doubled end row
                   launch("train-w", 3, "europe-west2-a"), end("train-w", 3, "europe-west2-a"),
                   manual(mz.BOUND, "train-w", 3, 0.36), manual(mz.SETTLE, "train-w", 3, -0.06),    # fully booked
                   {"event": "manual", "measured_cost_eur": 0.05, "note": "zone network test"}])
        items, problems = mz.pending_bookings(p, self.c, REG)
        self.assertEqual(problems, [])
        self.assertEqual([e for e, _ in items], [0.42, 0.53, 0.12, -0.14])
        self.assertTrue(items[0][1].startswith("more-zones bound job=train-x attempt=71 "))
        self.assertTrue(items[1][1].startswith("more-zones bound job=train-z attempt=2 "))
        self.assertTrue(items[2][1].startswith("more-zones settle job=train-x attempt=7 "))
        self.assertTrue(items[3][1].startswith("more-zones settle job=train-z attempt=2 "))
        for _, note in items:
            self.assertNotIn(",", note)
            self.assertIsNotNone(mz.NOTE_RE.match(note))
        # net for train-z after both rows = measured difference (0.09) + transfer (0.30)
        self.assertAlmostEqual(items[1][0] + items[3][0], 0.39)
        self.assertEqual(mz.decide(headroom=100.0, ledger=p)[0], False)        # something waits: registered zones only

    def test_unpriceable_rows_stay_pending(self):
        p = os.path.join(self.d, "ledger.csv")
        ledger(p, [launch("train-q", 1, "europe-west3-a", maxh=""), end("train-q", 1, "europe-west3-a", hours="")])
        items, problems = mz.pending_bookings(p, self.c, REG)
        self.assertEqual(items, [])
        self.assertEqual(len(problems), 2)
        self.assertEqual(mz.decide(headroom=100.0, ledger=p)[0], False)

    def test_decide_and_env(self):
        off, mz.OFF = mz.OFF, os.path.join(self.d, "OFF.txt")
        p = os.path.join(self.d, "ledger.csv")
        ledger(p, [launch("train-y", 1, "europe-west4-c"), end("train-y", 1, "europe-west4-c")])
        try:
            self.assertEqual(mz.decide(headroom=100.0, ledger=p)[0], True)
            self.assertEqual(mz.decide(headroom=5.99, ledger=p)[0], False)
            real = mz.pending_bookings
            mz.pending_bookings = lambda *a, **k: ([], [])
            try:
                env = {"P6_SETTINGS": "x"}
                self.assertEqual(mz.apply_env(env, headroom=5.0)[0], False)
                self.assertNotIn("P6_SETTINGS", env)
                self.assertEqual(mz.apply_env(env, headroom=100.0)[0], True)
                self.assertTrue(env["P6_SETTINGS"].endswith("/orchestrator/tools/study_settings_more_zones.env"))
                self.assertNotIn("\\", env["P6_SETTINGS"])
                open(mz.OFF, "w").close()
                self.assertEqual(mz.apply_env(env, headroom=100.0)[0], False)
                self.assertNotIn("P6_SETTINGS", env)
            finally:
                mz.pending_bookings = real
        finally:
            mz.OFF = off

    def test_failures_fail_closed(self):
        off, mz.OFF = mz.OFF, os.path.join(self.d, "OFF.txt")
        real_h, real_p = mz.headroom_eur, mz.pending_bookings
        try:
            def boom():
                raise SystemExit(2)
            mz.headroom_eur = boom
            mz.pending_bookings = lambda *a, **k: ([], [])
            env = {"P6_SETTINGS": "x"}
            self.assertFalse(mz.apply_env(env)[0])
            self.assertNotIn("P6_SETTINGS", env)

            def boom2(*a, **k):
                raise OSError("ledger locked")
            mz.pending_bookings = boom2
            env = {"P6_SETTINGS": "x"}
            self.assertFalse(mz.apply_env(env, headroom=100.0)[0])
            self.assertNotIn("P6_SETTINGS", env)
        finally:
            mz.headroom_eur, mz.pending_bookings, mz.OFF = real_h, real_p, off


if __name__ == "__main__":
    unittest.main(verbosity=1)
