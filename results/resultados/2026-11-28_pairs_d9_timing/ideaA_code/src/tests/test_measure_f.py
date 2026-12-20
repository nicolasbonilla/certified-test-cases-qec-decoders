#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_measure_f.py -- the self-checks of MEASUREMENT F (PLAN_MEDIDA_F.md section 5: "Before the session is sent to the
graphics card, its self-checks run on their own in a notebook without one, with a random network of the Fast
architecture and small numbers of shots, and must pass there").

    python src/tests/test_measure_f.py            every test (needs numpy, stim, pymatching, torch)
    python src/tests/test_measure_f.py --pure     the tests named test_pure_*: the STANDARD LIBRARY only, seconds
    python src/tests/test_measure_f.py NAME ...   the named tests

TWO TIERS
  test_pure_*   the standard library: the pin and the table, the seed formula, the block schedule and its alternation,
                the four counts add up, the sample fixed by a hash, the statistics on made-up counts with known
                answers (Clopper-Pearson of 0 of n and n of n, hand-computed sign tests, the ratio and its interval;
                scipy and mpmath are used as a cross-check WHEN they happen to be installed, never needed), the
                sentences F.01 to F.05 on made-up outcomes (more, fewer, not significant, cut, a crossing), the caps
                of the ledger and its refusal of an earlier run, the summary and the exit code from made-up
                checkpoints, the text of the run script.  None of them imports numpy, stim, torch or pymatching.
  test_real_*   need the real numpy, stim, pymatching and torch (Kaggle): the same seed gives the same shots; on a
                sample the measurement's own prediction of every shot equals pipeline.run_pipeline in double
                precision (random network of the Fast architecture, d = 9, the screen on the processor), which is
                also where the throughput on the processor is measured (for information); whole runs end to end at
                d = 9 with a small random network (the four counts add up, the ledger, the two ways of running the
                double-precision passes give the same blocks, a cut by the clock, the stops with exit 15, 11 and 10).
                Where a library is missing these tests FAIL (they are not skipped).

THE RELEASED FAST NETWORK MAKES NO FORWARD PASS HERE: the networks are seeded random ones (f_reeval.build_net,
kind 'random'); IDEA_A_FAST_WEIGHTS, when the run script gives it, is only read (its structure).
Prints one line per test and a final RESULT line; exit code 0 = all passed.  Nothing from NVIDIA is imported.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_HEAVY = ("numpy", "torch", "stim", "pymatching")
_HEAVY_BEFORE = [m for m in _HEAVY if m in sys.modules]

import f_core as C  # noqa: E402
import f_ledger as L  # noqa: E402
import f_stats as S  # noqa: E402
import f_summary as SUM  # noqa: E402
import f_measure as M  # noqa: E402

_HEAVY_AFTER = [m for m in _HEAVY if m in sys.modules]


def _close(a, b, rel=1e-9, abs_tol=0.0):
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def _tmp():
    return tempfile.mkdtemp(prefix="measure_f_test_")


def _strict_json(path):
    def refuse(name):
        raise AssertionError("%s holds %s, which is not JSON" % (path, name))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=refuse)


# ----------------------------------------------------------------------------
# independent references (slow, simple)
# ----------------------------------------------------------------------------

def _ref_pmf(i, n, p):
    if p <= 0.0:
        return 1.0 if i == 0 else 0.0
    if p >= 1.0:
        return 1.0 if i == n else 0.0
    return math.exp(math.log(math.comb(n, i)) + i * math.log(p) + (n - i) * math.log1p(-p))


def _ref_ge(k, n, p):
    if k > n - k:
        return math.fsum(_ref_pmf(i, n, p) for i in range(k, n + 1))
    return 1.0 - math.fsum(_ref_pmf(i, n, p) for i in range(0, k))      # the short side (no cancellation near 0.025)


def _ref_le(k, n, p):
    return math.fsum(_ref_pmf(i, n, p) for i in range(0, k + 1))


def _ref_sign(n10, n01):
    m, lo = n10 + n01, min(n10, n01)
    if m == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(lo + 1)) / 2.0 ** m)


# ----------------------------------------------------------------------------
# PURE tests
# ----------------------------------------------------------------------------

def test_pure_nothing_heavy_is_imported_by_the_pure_modules():
    """f_core, f_ledger, f_stats, f_summary and f_measure import the standard library only at their top: the
    summary can be written, and these tests run, where nothing of the audit is installed."""
    new = [m for m in _HEAVY_AFTER if m not in _HEAVY_BEFORE]
    assert not new, "importing the pure modules imported %r" % (new,)
    assert M.np is None or "numpy" in _HEAVY_BEFORE or any(n.startswith("test_real_") for n in _RAN), \
        "f_measure imported numpy before a real test asked for it"


def test_pure_the_plan_pin_and_the_table():
    assert C.PLAN_NAME == "PLAN_MEDIDA_F.md"
    assert C.PLAN_F_SHA256 == "1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03"     # the second text
    assert C.FAST_SHA256 == "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
    assert (C.D, C.T, C.BASES, C.BLOCK_SHOTS) == (9, 9, ("X", "Z"), 100000)
    assert [(r[0], r[1], r[2], r[3]) for r in C.TABLE] == [(1, 0.003, 1000000, 30), (2, 0.002, 3000000, 60),
                                                         (3, 0.0015, 6000000, 110), (4, 0.001, 20000000, 260)]
    assert sum(2 * r[2] for r in C.TABLE) == C.CAP_SCREENED == 60000000 and C.CAP_F64 == 400000
    assert sum(r[3] for r in C.TABLE) == 460                      # of the 536 minutes of the session's steps
    assert (C.BACKLOG_WAIT_S, C.STEP_END_RESERVE_S) == (150.0, 120.0)
    assert (C.PORT_CHECK_SHOTS, C.SAMPLE_DENOMINATOR, C.SAMPLE_ALL_BELOW) == (100, 10, 20000)
    assert (C.DELTA_NEAR_LIMIT, C.DELTA_ALL_LIMIT, C.NEAR_THRESHOLD) == (1e-3, 1e-2, 1.0)
    assert C.MARGIN_FAST == 0.014380839148401492 and C.ALPHA_PER_P == 0.05 / 4 == S.ALPHA_PER_P and C.CONF == S.CONF
    assert (C.STIM_VERSION, C.PYMATCHING_VERSION) == ("1.16.0", "2.4.0")
    assert (C.EXIT_OK, C.EXIT_CUT, C.EXIT_STOPPED, C.EXIT_RULE2, C.EXIT_SCREEN) == (0, 14, 10, 11, 15)
    # the pin is ONE constant: the other programs read it from f_core
    for name in ("f_measure.py", "f_summary.py", "f_ledger.py", "f_stats.py", "f_reeval.py"):
        with open(os.path.join(SRC, name), "r", encoding="utf-8") as f:
            assert C.PLAN_F_SHA256 not in f.read(), "%s repeats the plan's SHA-256" % (name,)
    plan = os.path.join(ROOT, C.PLAN_NAME)
    if os.path.isfile(plan):
        ok, sha = C.plan_check(plan)
        assert ok and sha == C.PLAN_F_SHA256, "the plan next to src/ has SHA-256 %s, the code pins %s" % (sha, C.PLAN_F_SHA256)
        with open(plan, "r", encoding="utf-8") as f:
            text = f.read()
        assert "20277000 + 100000 x k + 50000 x b + i" in text and "60,000,000 screened shots" in text
        assert "at most 400,000 double-precision" in text and "1 in 10; all of them if they are fewer than 20,000 per p" in text
        for words in ("F.01 or F.02 is said for a p only if the test rejects, in the same direction, for all three pairs",
                      "After exit 15 no sentence is said for any p", "keeps its sentences, and the p that was in progress has none",
                      "No block is\nstarted that could not be finished", "the port check uses the seeds 20266910 to 20266941",
                      "the steps of the session add up to 536 minutes", "the self-checks now use a base of their own"):
            assert words in text, "the plan next to src/ lacks %r: is it the second text?" % (words,)
    else:
        print("INFO %s is not next to src/ here: its SHA-256 is checked by the run script" % (C.PLAN_NAME,))
    assert C.plan_check(os.path.join(ROOT, "no-such-file")) == (False, None)
    cfg = M.make_config(out="x", net_spec={"kind": "random"})
    assert C.differences_from_plan(cfg) == []
    assert C.differences_from_plan(M.make_config(block_shots=5, check_versions=False)) == ["block_shots", "check_versions"]


def test_pure_the_seed_formula():
    # the plan's second text: base 20277000 (the first text's 20267000 is void: self-checks drew blocks with it)
    assert C.SEED_BASE == 20277000 and C.SEED_BASE_OF_THE_FIRST_TEXT == 20267000
    assert C.block_seed(1, 0, 0) == 20277000 + 100000 == 20377000
    assert C.block_seed(1, 1, 0) == 20427000 and C.block_seed(2, 0, 7) == 20477007
    assert C.block_seed(3, 1, 59) == 20277000 + 300000 + 50000 + 59 == 20627059
    assert C.block_seed(4, 1, 199) == 20727199
    for k in range(1, 5):
        for b in (0, 1):
            for i in (0, 1, 17, 199):
                assert C.block_seed(k, b, i) == 20277000 + 100000 * k + 50000 * b + i
    blocks = C.planned_blocks()
    seeds = [s for (_k, _p, _b, _i, s) in blocks]
    assert len(blocks) == 2 * (10 + 30 + 60 + 200) == 600 and len(set(seeds)) == 600
    port = [C.port_check_seed(k, b) for k in range(1, 5) for b in (0, 1)]
    assert port == [20266910, 20266911, 20266920, 20266921, 20266930, 20266931, 20266940, 20266941]
    assert not set(port) & set(seeds)
    # no block of the measurement was drawn before: none of its seeds is a seed of the first text's blocks 0 and 1
    # (the ones the self-checks of 2026-11-25 sampled), nor any other block of the first text
    old = set(C.block_seed(k, b, i, C.SEED_BASE_OF_THE_FIRST_TEXT) for (k, _p, b, i, _s) in blocks)
    assert not old & set(seeds) and min(seeds) == 20377000 and max(seeds) == 20727199
    assert C.measurement_seed_range() == (min(old), max(seeds)) == (20367000, 20727199)
    # the self-checks have bases of their own: no block and no port check of theirs can coincide with the
    # measurement's, whatever order of p, basis and block they use
    lo, hi = C.measurement_seed_range()
    for k in (1, 2, 4, 9, 40):
        for b in (0, 1):
            for i in (0, 199, 49999):
                s = C.block_seed(k, b, i, C.SELFCHECK_SEED_BASE)
                assert not (lo <= s <= hi) and s not in port
    own_port = [C.port_check_seed(k, b, C.SELFCHECK_PORT_CHECK_SEED_BASE) for k in range(1, 10) for b in (0, 1)]
    assert not set(own_port) & (set(port) | set(seeds) | old)
    assert C.selfcheck_seeds_are_apart(C.SELFCHECK_SEED_BASE, C.SELFCHECK_PORT_CHECK_SEED_BASE)
    for bad in ((C.SEED_BASE, C.SELFCHECK_PORT_CHECK_SEED_BASE), (C.SEED_BASE_OF_THE_FIRST_TEXT, C.SELFCHECK_PORT_CHECK_SEED_BASE),
                (C.SELFCHECK_SEED_BASE, C.PORT_CHECK_SEED_BASE), (C.SEED_BASE + 100000, C.SELFCHECK_PORT_CHECK_SEED_BASE),
                (C.SEED_BASE - 300000, C.SELFCHECK_PORT_CHECK_SEED_BASE)):
        assert not C.selfcheck_seeds_are_apart(*bad), bad
    # f_measure refuses a network that is not the released file with the measurement's seeds
    for kw in ({}, {"seed_base": C.SELFCHECK_SEED_BASE}, {"port_check_seed_base": C.SELFCHECK_PORT_CHECK_SEED_BASE}):
        try:
            M.validate_config(M.make_config(out="x", net_spec={"kind": "random"}, **kw))
        except ValueError as exc:
            assert "must not draw the shots of the measurement" in str(exc)
        else:
            raise AssertionError("a self-check with the plan's seeds must be refused (%r)" % (kw,))
    assert M.validate_config(M.make_config(out="x", net_spec={"kind": "random"}, seed_base=C.SELFCHECK_SEED_BASE,
                                           port_check_seed_base=C.SELFCHECK_PORT_CHECK_SEED_BASE))
    assert M.validate_config(M.make_config(out="x", net_spec={"kind": "file", "path": "w", "sha256": C.FAST_SHA256}))
    for bad in ((0, 0, 0), (1, 2, 0), (1, 0, -1), (1, 0, 50000)):
        try:
            C.block_seed(*bad)
        except C.PlanError:
            pass
        else:
            raise AssertionError("block_seed%r must be refused" % (bad,))


def test_pure_the_block_schedule_and_its_alternation():
    assert list(C.block_schedule(3)) == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    assert [C.blocks_per_basis(r[2]) for r in C.TABLE] == [10, 30, 60, 200]
    blocks = C.planned_blocks()
    assert [b[0] for b in blocks] == [1] * 20 + [2] * 60 + [3] * 120 + [4] * 400        # the plan's order of p
    assert sum(C.BLOCK_SHOTS for _ in blocks) == 60000000
    for k in range(1, 5):
        mine = [(b, i) for (kk, _p, b, i, _s) in blocks if kk == k]
        assert [b for b, _i in mine] == [0, 1] * (len(mine) // 2)                       # X, Z, X, Z, ...
        assert [i for _b, i in mine] == [q // 2 for q in range(len(mine))]
        for cut in range(len(mine) + 1):                  # a cut after any block: X has as many blocks as Z, or one more
            x = sum(1 for b, _i in mine[:cut] if b == 0)
            z = cut - x
            assert x - z in (0, 1)
    try:
        C.blocks_per_basis(250000)
    except C.PlanError:
        pass
    else:
        raise AssertionError("a maximum that is not a whole number of blocks must be refused")
    assert C.validate_table(C.TABLE, C.BLOCK_SHOTS, C.CAP_SCREENED) == 60000000
    try:
        C.validate_table(C.TABLE, C.BLOCK_SHOTS, C.CAP_SCREENED - 1)
    except C.PlanError:
        pass
    else:
        raise AssertionError("a table above the cap must be refused")


def _simulate_a_step(spp, screen_s, passes_per_block, end, max_blocks=100000):
    """A step with made-up clocks: blocks that take screen_s seconds to screen and send passes_per_block shots to
    double precision, one process that makes a pass every spp seconds, the two rules of f_core applied before every
    block.  Returns (blocks started, the time at which the last pass is back)."""
    pc = C.PassClock(initial=spp)
    bc = C.BlockClock(initial_seconds=screen_s)
    t, work, blocks = 0.0, 0.0, 0                     # work: the seconds the passes now waiting stand for
    while blocks < max_blocks:
        if C.must_wait_for_backlog(int(round(work / spp)), pc.seconds_per_pass()):
            wait = work - C.BACKLOG_WAIT_S              # the process works; nothing is screened meanwhile
            t, work = t + wait, C.BACKLOG_WAIT_S
        if not C.may_start_block(t, end, int(math.ceil(work / spp)), pc.seconds_per_pass(),
                                 bc.seconds(pc.seconds_per_pass())):
            break
        t += screen_s
        work = max(0.0, work - screen_s) + passes_per_block * spp
        blocks += 1
        bc.add(screen_s, passes_per_block)
        pc.add(passes_per_block * spp, passes_per_block)
    return blocks, t + work


def test_pure_no_block_that_could_not_be_finished():
    """Plan section 2: 'No block is started that could not be finished, with the double-precision passes then
    waiting, before the end of its step'; reports/44, B1: the backlog is bounded by time, not by a number.  Pure
    functions of made-up clocks and of NUMBERS of passes: nothing here knows which decoder erred."""
    # the running measure of the seconds per pass: the larger of the mean so far and the mean of the last five jobs
    pc = C.PassClock(initial=0.2)
    assert pc.seconds_per_pass() == 0.2                          # before any pass: the prudent initial value
    pc.add(10.0, 200)
    assert pc.seconds_per_pass() == 0.05
    pc.add(40.0, 200)                                            # a slow job
    assert pc.seconds_per_pass() == 0.125
    for _ in range(5):
        pc.add(40.0, 200)                                        # the process has slowed down: seen at once
    assert pc.seconds_per_pass() == 0.2 and pc.total_passes == 1400
    for _ in range(5):
        pc.add(2.0, 200)                                         # a fast spell is not trusted: the mean so far stays
    assert _close(pc.seconds_per_pass(), 260.0 / 2400.0, 1e-12) and pc.seconds_per_pass() > 0.1
    pc.add(5.0, 0)
    pc.add(-1.0, 7)
    assert pc.total_passes == 2400                               # nonsense is not counted
    # what one more block costs: the largest of the last five
    bc = C.BlockClock()
    assert bc.screen_seconds() == C.DEFAULT_BLOCK_SECONDS == 300.0 and bc.passes() == 0 and bc.seconds(0.1) == 300.0
    bc.add(40.0, 180, 1900)
    bc.add(35.0, 200, 1700)
    assert bc.screen_seconds() == 40.0 and bc.passes() == 200 and bc.passes(all_of_them=True) == 1900
    assert _close(bc.seconds(0.1), 60.0, 1e-12) and _close(bc.seconds(0.1, all_of_them=True), 230.0, 1e-12)
    for _ in range(5):
        bc.add(30.0, 100)
    assert bc.screen_seconds() == 30.0 and bc.passes() == 100 == bc.passes(all_of_them=True)
    # the backlog is bounded by TIME: 2,000 passes do not wait at 0.05 s each, 1,000 passes wait at 0.2 s each
    assert C.backlog_seconds(2000, 0.05) == 100.0 and not C.must_wait_for_backlog(2000, 0.05)
    assert C.must_wait_for_backlog(1000, 0.2) and C.must_wait_for_backlog(4000, 0.05)
    assert not C.must_wait_for_backlog(0, 5.0) and C.must_wait_for_backlog(10, 1.0, limit_s=5.0)
    # no block that could not be finished: now + waiting x seconds per pass + one block + 120 s <= the end of the step
    end = 30000.0
    assert C.may_start_block(0.0, end, 0, 0.1, 60.0) and C.may_start_block(123.0, None, 10 ** 9, 9.0, 1e9)
    # 500 passes waiting at 0.1 s = 50 s; one block 60 s; reserve 120 s: 230 s are needed
    assert C.may_start_block(end - 231.0, end, 500, 0.1, 60.0) and not C.may_start_block(end - 229.0, end, 500, 0.1, 60.0)
    assert C.may_start_block(end - 231.0, end, 500, 0.1, 60.0, reserve_s=120.0)
    assert not C.may_start_block(end - 231.0, end, 500, 0.1, 60.0, reserve_s=125.0)
    # the case of the review (B1): 3,000 passes waiting at 0.22 s each, eight minutes before the end -- no block
    assert not C.may_start_block(end - 480.0, end, 3000, 0.22, 40.0 + 180 * 0.22)
    # the same number of passes waiting decides the same, whatever shots they are: the functions take no count by
    # decoder (their arguments are a clock, an end, a number of passes, two durations)
    import inspect
    for fn in (C.may_start_block, C.must_wait_for_backlog, C.backlog_seconds):
        assert not [a for a in inspect.signature(fn).parameters if "n10" in a or "n01" in a or "wrong" in a]
    # whole steps with made-up clocks: whatever the speed of the passes, every pass is back at least 120 s before
    # the end of the step, so a run cannot end in the step's time limit because of the final wait
    for spp, screen_s, passes in ((0.05, 40.0, 180), (0.22, 40.0, 180), (0.5, 35.0, 800), (2.0, 30.0, 300),
                                  (0.07, 35.0, 5000), (0.0376, 31.0, 770)):
        blocks, done = _simulate_a_step(spp, screen_s, passes, end)
        assert blocks >= 1, (spp, screen_s, passes)
        assert done <= end - C.STEP_END_RESERVE_S + 1e-6, (spp, screen_s, passes, done)
        assert _simulate_a_step(spp, screen_s, passes, 100.0) == (0, 0.0)     # no time for one block: none is started
    fast, _t = _simulate_a_step(0.0376, 31.0, 770, end)
    slow, _t = _simulate_a_step(0.5, 31.0, 770, end)
    assert fast > slow >= 1                                      # slow passes cost blocks, never the run
    # what may be said after a stop (plan section 5)
    assert C.may_say_sentences(0, "complete")[0] and C.may_say_sentences(14, "cut")[0] and C.may_say_sentences(14, "complete")[0]
    for status in ("complete", "cut", "stopped", "running", "not started"):
        ok, why = C.may_say_sentences(15, status)
        assert not ok and "after exit 15" in why and "no sentence is said for any p" in why
        assert not C.may_say_sentences(11, status)[0]
    # EXIT 10 HAS TWO KINDS (reports/44, N1).  The plan names three causes after which a finished p keeps its
    # sentences: the cap of double-precision passes, a signal, the notebook killed from outside
    every_status = ("complete", "cut", "stopped", "running", "not started")
    assert C.STOPS_THAT_KEEP_SENTENCES == (C.STOP_CAP_F64, C.STOP_SIGNAL, C.STOP_KILLED)
    assert C.STOPS_THAT_KEEP_SENTENCES == ("the cap of double-precision passes", "a signal",
                                           "the notebook killed from outside")
    for kind in C.STOPS_THAT_KEEP_SENTENCES:
        for status in ("complete", "cut"):
            ok, why = C.may_say_sentences(10, status, kind)
            assert ok and "keeps its sentences" in why and kind in why and why.startswith("after exit 10")
        for status in ("stopped", "running", "not started"):
            ok, why = C.may_say_sentences(10, status, kind)
            assert not ok and why.startswith("after exit 10") and "in progress" in why
    # after ANY OTHER exit 10 -- a defect, an unexpected error, a cause that is not recorded or not given -- NO
    # sentence is said for ANY p, exactly as after exit 15
    others = (C.STOP_DEFECT, C.STOP_ERROR, C.STOP_DIED, C.STOP_REFUSED, C.STOP_CAP_SCREENED, C.STOP_UNKNOWN,
              C.STOP_SCREEN, C.STOP_RULE2, None, "", "anything else")
    for kind in others:
        assert kind not in C.STOPS_THAT_KEEP_SENTENCES
        for status in every_status:
            ok, why = C.may_say_sentences(10, status, kind)
            assert not ok and why.startswith("after exit 10"), (kind, status, why)
            assert "no sentence is said for any p, as after exit 15" in why and "keeps its sentences only after" in why
    for status in every_status:
        assert not C.may_say_sentences(10, status)[0]             # a cause that is not given is not one of the three
    assert "a defect" in C.may_say_sentences(10, "complete", C.STOP_DEFECT)[1]
    assert "an unexpected error" in C.may_say_sentences(10, "cut", C.STOP_ERROR)[1]
    # the cause does not matter for the other exit codes
    for kind in C.STOPS_THAT_KEEP_SENTENCES + others:
        assert C.may_say_sentences(0, "complete", kind)[0] and C.may_say_sentences(14, "cut", kind)[0]
        assert not C.may_say_sentences(15, "complete", kind)[0] and not C.may_say_sentences(11, "cut", kind)[0]
    # the cause of a stop from the text of its reason (for a checkpoint that holds no 'kind'): the texts are those
    # that f_measure.py writes
    for reason, kind in (("DEFECT: the rows of the two evaluations do not correspond", C.STOP_DEFECT),
                         ("DEFECT (found while closing the blocks already screened after a stop): x", C.STOP_DEFECT),
                         ("ERROR:\nTraceback (most recent call last):", C.STOP_ERROR),
                         ("ERROR while closing the blocks already screened:\nTraceback", C.STOP_ERROR),
                         ("ERROR: the program ended without a result", C.STOP_ERROR),
                         ("REFUSED: another plan", C.STOP_REFUSED),
                         ("THE CAP OF DOUBLE-PRECISION PASSES IS REACHED: 400000", C.STOP_CAP_F64),
                         ("THE CAP OF DOUBLE-PRECISION PASSES IS REACHED before the shots: x", C.STOP_CAP_F64),
                         ("stopped by signal 15 (the time limit of the step, or a kill from outside)", C.STOP_SIGNAL),
                         ("THE CAP OF SCREENED SHOTS IS REACHED: x", C.STOP_UNKNOWN),
                         ("a text that nobody wrote", C.STOP_UNKNOWN), ("", C.STOP_UNKNOWN), (None, C.STOP_UNKNOWN)):
        assert C.stop_kind_from_reason(reason) == kind, (reason, C.stop_kind_from_reason(reason))
    # a DEFECT that quotes the cap or a signal in its text is still a defect (the start of the text decides)
    assert C.stop_kind_from_reason("DEFECT: after THE CAP OF DOUBLE-PRECISION PASSES ...") == C.STOP_DEFECT
    assert C.stop_kind_from_reason("ERROR: stopped by signal") == C.STOP_ERROR
    # a checkpoint that still says 'running': a kill from outside -- unless the run script saw the program's process
    # end by itself (any exit code that is not a signal or a kill), which is an unexpected error
    assert C.stop_kind_of_an_open_checkpoint() == C.stop_kind_of_an_open_checkpoint(None) == C.STOP_KILLED
    for rc in (124, 137, 143, 129, 130, "124", "137"):
        assert C.stop_kind_of_an_open_checkpoint(rc) == C.STOP_KILLED, rc
    for rc in (0, 1, 2, 10, 11, 14, 15, 125, 134, 139, "1", -11):
        assert C.stop_kind_of_an_open_checkpoint(rc) == C.STOP_DIED, rc
    assert C.stop_kind_of_an_open_checkpoint("not a number") == C.STOP_KILLED     # nothing is known: as None
    assert C.STOP_DIED not in C.STOPS_THAT_KEEP_SENTENCES and C.STOP_DIED.startswith("an unexpected error")
    # the program gives a cause to every stop it decides: a Stop cannot be made without one
    try:
        M.Stop(10, "a stop without a cause")
    except TypeError:
        pass
    else:
        raise AssertionError("f_measure.Stop must be given the cause of the stop")
    st = M.Stop(10, "stopped by signal 15", C.STOP_SIGNAL)
    assert (st.code, st.reason, st.kind) == (10, "stopped by signal 15", C.STOP_SIGNAL)
    with open(os.path.join(SRC, "f_measure.py"), "r", encoding="utf-8") as f:
        src = f.read()
    raised = src.count("raise Stop(")
    assert raised >= 5 and src.count("C.STOP_CAP_F64)") + src.count("C.STOP_SIGNAL)") + src.count("C.STOP_CAP_SCREENED)") >= raised
    for words in ('"DEFECT: %s" % (exc,), C.STOP_DEFECT', 'traceback.format_exc(), C.STOP_ERROR',
                  "m.finish(code, reason, kind)", '"reason": reason, "kind": kind'):
        assert words in src, "f_measure.py lacks %r" % (words,)


def test_pure_the_four_counts_add_up():
    assert C.CATS == ("both_right", "pipeline_wrong_only", "matcher_wrong_only", "both_wrong")
    assert [C.outcome_index(pw, mw) for pw in (False, True) for mw in (False, True)] == [0, 2, 1, 3]
    screen = [99000, 600, 300, 100]
    # nothing changes in double precision
    assert C.apply_reevaluation(screen, [0, 600, 300, 0], [0, 600, 300, 0]) == screen
    # 5 'pipeline wrong only' become 'both right' (the pipeline is right in double precision), 2 'matcher wrong
    # only' become 'both wrong'
    out = C.apply_reevaluation(screen, [0, 600, 300, 0], [5, 595, 298, 2])
    assert out == [99005, 595, 298, 102] and sum(out) == sum(screen) == 100000
    for bad in (([0, 599, 300, 0], [0, 599, 300, 0]),       # not EVERY discordant shot re-evaluated
                ([0, 600, 300, 0], [0, 600, 299, 0]),       # a shot lost
                ([1, 600, 300, 0], [1, 600, 300, 0]),       # a concordant shot counted again
                ([0, 600, 300, 0], [0, 601, 300, 0])):      # a shot too many
        try:
            C.apply_reevaluation(screen, *bad)
        except C.PlanError:
            pass
        else:
            raise AssertionError("apply_reevaluation%r must be refused" % (bad,))
    assert C.counts_vec(C.counts_dict(out)) == out
    blocks = [_block(1, 0.003, "X", 0, [990, 6, 3, 1], [990, 6, 3, 1]), _block(1, 0.003, "X", 1, [985, 9, 4, 2], [986, 8, 4, 2])]
    agg = SUM.aggregate_blocks(blocks)
    assert agg["shots"] == 2000 == sum(agg["counts"].values()) == sum(agg["counts_by_the_screen"].values())
    assert agg["counts"] == {"both_right": 1976, "pipeline_wrong_only": 14, "matcher_wrong_only": 7, "both_wrong": 3}
    broken = _block(1, 0.003, "X", 2, [990, 6, 3, 1], [990, 6, 3, 1])
    broken["counts"]["both_right"] += 1
    try:
        SUM.aggregate_blocks([broken])
    except AssertionError:
        pass
    else:
        raise AssertionError("counts that do not add up to the shots must be refused")


def test_pure_the_sample_fixed_by_a_hash_of_the_shot():
    import hashlib
    text = "PLAN_MEDIDA_F|sample|k=3|b=1|i=42|j=99999"
    want = int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")
    assert C.sample_digest(3, 1, 42, 99999) == want
    assert C.in_sample(3, 1, 42, 99999) == (want < (1 << 64) // 10)
    a = [C.in_sample(1, 0, 0, j) for j in range(20000)]
    assert a == [C.in_sample(1, 0, 0, j) for j in range(20000)]                 # fixed: the same every time
    frac = sum(a) / 20000.0
    assert abs(frac - 0.1) < 5.0 * math.sqrt(0.1 * 0.9 / 20000.0), "the sample holds %.4f of the shots, not 1 in 10" % (frac,)
    assert a != [C.in_sample(1, 0, 1, j) for j in range(20000)]                 # another block: another sample
    assert a != [C.in_sample(1, 1, 0, j) for j in range(20000)] and a != [C.in_sample(2, 0, 0, j) for j in range(20000)]
    assert all(C.in_sample(1, 0, 0, j, 1) for j in range(50))                   # 1 in 1: every shot


def test_pure_clopper_pearson_known_answers():
    a = 0.025
    for n in (1, 10, 100, 12345, 20000000):                 # 0 of n and n of n: closed forms
        lo, hi = S.clopper_pearson(0, n)
        assert lo == 0.0 and _close(hi, 1.0 - a ** (1.0 / n), 1e-8), (n, hi)     # 1e-8: the subtraction on this line
        lo, hi = S.clopper_pearson(n, n)
        assert hi == 1.0 and _close(lo, a ** (1.0 / n), 1e-12), (n, lo)
    assert abs(S.clopper_pearson(0, 10)[1] - 0.3085) < 5e-5 and abs(S.clopper_pearson(0, 100)[1] - 0.036217) < 1e-6
    assert abs(S.clopper_pearson(0, 20000000)[1] * 20000000 - 3.68888) < 1e-4       # the 'rule of 3.69 / n'
    # values found in every table of the method
    lo, hi = S.clopper_pearson(5, 10)
    assert abs(lo - 0.1871) < 1e-4 and abs(hi - 0.8129) < 1e-4
    lo, hi = S.clopper_pearson(1, 10)
    assert abs(lo - 0.0025) < 1e-4 and abs(hi - 0.4450) < 1e-4
    assert S.clopper_pearson(0, 0) == (0.0, 1.0)
    # the defining equations, with an independent sum (math.comb)
    for k, n in ((1, 10), (5, 10), (3, 20), (17, 50), (1, 1000), (250, 1000), (999, 1000), (28, 20000), (607, 20000)):
        lo, hi = S.clopper_pearson(k, n)
        assert 0.0 < lo < k / n < hi < 1.0
        assert abs(_ref_ge(k, n, lo) - a) < 1e-10, (k, n, lo, _ref_ge(k, n, lo))
        assert abs(_ref_le(k, n, hi) - a) < 1e-10, (k, n, hi, _ref_le(k, n, hi))
        lo2, hi2 = S.clopper_pearson(n - k, n)              # the symmetry k <-> n - k
        assert _close(lo2, 1.0 - hi, 1e-9) and _close(hi2, 1.0 - lo, 1e-9)
    # another level: 98.75 % (0.625 % in each tail)
    lo, hi = S.clopper_pearson(7, 40, 0.9875)
    assert abs(_ref_ge(7, 40, lo) - 0.00625) < 1e-11 and abs(_ref_le(7, 40, hi) - 0.00625) < 1e-11
    # the sizes of the measurement: a few hundred errors in tens of millions of shots (the tails against a direct
    # sum that uses lgamma; its own accuracy is about 1e-7)
    for k, n in ((232, 40000000), (5600, 2000000), (30000, 12000000)):
        lo, hi = S.clopper_pearson(k, n)
        assert lo < k / n < hi

        def lg(i, p):
            return math.exp(math.lgamma(n + 1.0) - math.lgamma(i + 1.0) - math.lgamma(n - i + 1.0)
                            + i * math.log(p) + (n - i) * math.log1p(-p))
        assert abs((1.0 - math.fsum(lg(i, lo) for i in range(0, k))) - a) < 2e-6, (k, n)
        assert abs(math.fsum(lg(i, hi) for i in range(0, k + 1)) - a) < 2e-6, (k, n)
    # the tails themselves
    for k, n, p in ((0, 10, 0.3), (3, 10, 0.3), (10, 10, 0.3), (7, 30, 0.05), (29, 30, 0.9), (150, 400, 0.4)):
        assert abs(S.binom_cdf(k, n, p) - _ref_le(k, n, p)) < 1e-12 and abs(S.binom_sf(k, n, p) - _ref_ge(k, n, p)) < 1e-12
    assert S.binom_cdf(-1, 5, 0.5) == 0.0 and S.binom_cdf(5, 5, 0.5) == 1.0 and S.binom_sf(0, 5, 0.5) == 1.0
    assert S.binom_sf(6, 5, 0.5) == 0.0
    # cross-checks with libraries that are NOT needed (used when they happen to be installed)
    try:
        from scipy import stats as _st
    except Exception:
        print("INFO scipy is not installed here: the cross-check of the intervals with scipy is not made (it is not needed)")
    else:
        for k, n in ((5, 10), (28, 20000), (607, 20000), (232, 40000000), (5600, 2000000)):
            lo, hi = S.clopper_pearson(k, n)
            assert _close(lo, float(_st.beta.ppf(0.025, k, n - k + 1)), 1e-6), (k, n)
            assert _close(hi, float(_st.beta.ppf(0.975, k + 1, n - k)), 1e-6), (k, n)
        print("INFO scipy cross-check of the Clopper-Pearson limits: agreed")
    try:
        import mpmath as _mp
    except Exception:
        print("INFO mpmath is not installed here: the cross-check of the intervals with mpmath is not made (it is not needed)")
    else:
        _mp.mp.dps = 40
        for k, n in ((5, 10), (17, 50), (30, 40)):
            lo, hi = S.clopper_pearson(k, n)
            assert abs(float(_mp.betainc(k, n - k + 1, 0, lo, regularized=True)) - 0.025) < 1e-11, (k, n)
            assert abs(float(_mp.betainc(k + 1, n - k, 0, hi, regularized=True)) - 0.975) < 1e-11, (k, n)
        print("INFO mpmath cross-check of the Clopper-Pearson limits: agreed")


def test_pure_the_sign_test_known_answers():
    # by hand: 8 against 2 -> 2 * (C(10,0) + C(10,1) + C(10,2)) / 2^10 = 2 * 56 / 1024
    assert S.sign_test(8, 2)["p_value"] == 112.0 / 1024.0 == 0.109375 == S.sign_test(2, 8)["p_value"]
    assert S.sign_test(10, 0)["p_value"] == 2.0 / 1024.0 and S.sign_test(5, 5)["p_value"] == 1.0
    assert S.sign_test(0, 0)["p_value"] == 1.0 and S.sign_test(1, 0)["p_value"] == 1.0 and S.sign_test(0, 7)["p_value"] == 2.0 / 128.0
    # 20 against 5: 2 * (1 + 25 + 300 + 2300 + 12650 + 53130) / 2^25
    assert S.sign_test(20, 5)["p_value"] == 2.0 * 68406.0 / 33554432.0
    # 18 against 6: 2 * 190051 / 2^24 = 0.02266 (below 0.05, NOT below 0.05 / 4); 17 against 7: 2 * 536155 / 2^24
    assert S.sign_test(18, 6)["p_value"] == 2.0 * 190051.0 / 16777216.0
    assert S.sign_test(17, 7)["p_value"] == 2.0 * 536155.0 / 16777216.0
    assert 0.0125 < S.sign_test(18, 6)["p_value"] < 0.05
    for m in range(0, 17):                                 # every split of up to 16 discordant shots
        for n10 in range(m + 1):
            assert _close(S.sign_test(n10, m - n10)["p_value"], _ref_sign(n10, m - n10), 1e-14), (n10, m)
    for n10, n01 in ((300, 250), (528, 607), (5000, 4800), (40, 3)):
        exact = S.sign_test(n10, n01)
        assert exact["method"].startswith("exact integer arithmetic")
        saved = S.SIGN_EXACT_MAX
        S.SIGN_EXACT_MAX = 0                               # the other way of computing it (double-precision tail)
        try:
            other = S.sign_test(n10, n01)
        finally:
            S.SIGN_EXACT_MAX = saved
        assert not other["method"].startswith("exact") and _close(exact["p_value"], other["p_value"], 1e-9), (n10, n01)
    try:
        from scipy import stats as _st
    except Exception:
        print("INFO scipy is not installed here: the cross-check of the sign test with scipy is not made (it is not needed)")
    else:
        for n10, n01 in ((8, 2), (18, 6), (528, 607), (28, 25), (5000, 4800)):
            assert _close(S.sign_test(n10, n01)["p_value"],
                          float(_st.binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue), 1e-9), (n10, n01)
        print("INFO scipy cross-check of the sign test: agreed")


def test_pure_the_ratio_and_its_interval():
    n10, n01, n11 = 30, 10, 5
    r = S.ratio_with_interval(n10, n01, n11)
    assert r["value"] == 35.0 / 15.0 and r["pipeline_errors"] == 35 and r["matcher_errors"] == 15 and r["discordant"] == 40
    th_lo, th_hi = r["theta_interval"]
    assert abs(_ref_ge(30, 40, th_lo) - 0.025) < 1e-11 and abs(_ref_le(30, 40, th_hi) - 0.025) < 1e-11
    assert (th_lo, th_hi) == S.clopper_pearson(30, 40) and r["theta"] == 0.75

    def r_of(theta, m=40, c=5):
        return (theta * m + c) / ((1.0 - theta) * m + c)
    assert _close(r["interval"][0], r_of(th_lo), 1e-14) and _close(r["interval"][1], r_of(th_hi), 1e-14)
    assert _close(r_of(0.75), r["value"], 1e-14)            # the ratio is R(n10 / m)
    assert r["interval"][0] < r["value"] < r["interval"][1] and not r["upper_is_infinite"]
    # the concordant-wrong shots: the more of them, the closer to 1 the ratio and its interval
    big = S.ratio_with_interval(30, 10, 500)
    assert 1.0 < big["value"] < r["value"]
    assert big["interval"][1] - big["interval"][0] < r["interval"][1] - r["interval"][0]
    assert big["theta_interval"] == r["theta_interval"]     # the interval of the split does not depend on n11
    # the numbers of rule 1's test shots at p = 0.006 could be 528 against 607 only with n11: e.g. n11 = 400
    q = S.ratio_with_interval(128, 207, 400)
    assert _close(q["value"], 528.0 / 607.0, 1e-14) and q["interval"][0] < q["value"] < q["interval"][1] < 1.0
    # edges
    e = S.ratio_with_interval(0, 0, 7)
    assert e["value"] == 1.0 and e["interval"] is None and "no discordant shot" in e["note"]
    e = S.ratio_with_interval(0, 0, 0)
    assert e["value"] is None and e["interval"] is None and "not defined" in e["note"]
    e = S.ratio_with_interval(5, 0, 0)
    assert e["value"] is None and e["upper_is_infinite"] and e["interval"][1] is None and e["interval"][0] > 0.0
    assert "infinite" in e["note"]
    e = S.ratio_with_interval(0, 5, 0)
    assert e["value"] == 0.0 and e["interval"][0] == 0.0 and 0.0 < e["interval"][1] < float("inf")
    e = S.ratio_with_interval(3, 0, 2)
    assert e["value"] == 2.5 == e["interval"][1] and not e["upper_is_infinite"]
    st = S.table_statistics({"both_right": 19955, "pipeline_wrong_only": 30, "matcher_wrong_only": 10, "both_wrong": 5})
    assert st["shots"] == 20000 and st["pipeline"]["errors"] == 35 and st["matcher"]["errors"] == 15
    assert st["pipeline"]["rate"] == 35 / 20000.0 and tuple(st["pipeline"]["interval"]) == S.clopper_pearson(35, 20000)
    assert tuple(st["matcher"]["interval"]) == S.clopper_pearson(15, 20000) and st["ratio"]["value"] == r["value"]
    assert st["sign_test"]["p_value"] == S.sign_test(30, 10)["p_value"] and st["sign_test"]["alpha"] == 0.0125
    assert "2.5 % in each tail" in st["pipeline"]["method"]
    json.dumps(st, allow_nan=False)
    json.dumps(S.table_statistics({"both_right": 0, "pipeline_wrong_only": 0, "matcher_wrong_only": 0, "both_wrong": 0}),
               allow_nan=False)


def _stats(n10, n01, n11=20, n=100000):
    return S.table_statistics({"both_right": n - n10 - n01 - n11, "pipeline_wrong_only": n10,
                               "matcher_wrong_only": n01, "both_wrong": n11})


def _applies(sentences):
    return [s["id"] for s in sentences if s["applies"]]


NO_SAMPLE = {"in_margin": 0, "reevaluated": 0, "to_n10": 0, "to_n01": 0}


def _pairs(stats, screen=None, sample=None):
    """three_pairs of a made-up table.  By default the screen's pair is the final one and no concordant in-margin
    shot exists, so the three pairs are the same."""
    final = (stats["n10"], stats["n01"])
    return S.three_pairs(final, final if screen is None else screen, dict(NO_SAMPLE) if sample is None else sample)


def _sent(p, stats, screen=None, sample=None, **kw):
    return S.sentences_for_p(p, stats, _pairs(stats, screen, sample), **kw)


def test_pure_the_three_pairs_and_their_rule():
    """Plan section 2, 'What follows from the sample, fixed now': three pairs (n10, n01); F.01 or F.02 only if the
    sign test rejects, in the same direction, for all three; otherwise F.03 with the three p-values."""
    # --- how pair (iii) is made: the changes observed in the sample, scaled by the inverse of the sampled fraction
    t = S.three_pairs((60, 20), (62, 21), {"in_margin": 5000, "reevaluated": 500, "to_n10": 1, "to_n01": 0})
    p1, p2, p3 = t["pairs"]
    assert [q["id"] for q in t["pairs"]] == ["(i)", "(ii)", "(iii)"]
    assert (p1["n10"], p1["n01"]) == (60, 20) and (p2["n10"], p2["n01"]) == (62, 21)
    # 500 of 5,000 re-evaluated: the inverse of the sampled fraction is 10; 1 change observed -> 10 in all (the 1
    # observed + 9 implied for the 4,500 not re-evaluated); none of them was moved in the final counts
    assert p3["inverse_of_the_sampled_fraction"] == 10.0 and p3["added_n10"] == 10.0 and p3["added_n01"] == 0.0
    assert p3["observed_in_the_sample"] == {"to_n10": 1, "to_n01": 0}
    assert p3["implied_for_the_shots_not_reevaluated"] == {"to_n10": 9.0, "to_n01": 0.0, "shots_not_reevaluated": 4500}
    assert (p3["n10"], p3["n01"]) == (70, 20) and (p3["added_n10_rounded"], p3["added_n01_rounded"]) == (10, 0)
    assert t["decision"] == "more" and all(q["rejects"] and q["direction"] == "more" for q in t["pairs"])
    assert t["p_values"] == [S.sign_test(60, 20)["p_value"], S.sign_test(62, 21)["p_value"], S.sign_test(70, 20)["p_value"]]
    assert t["alpha"] == 0.0125 and t["sample"] == {"in_margin": 5000, "reevaluated": 500, "to_n10": 1, "to_n01": 0}
    # all of them re-evaluated (fewer than 20,000 at that p): the changes are the observed ones themselves
    t = S.three_pairs((60, 20), (60, 20), {"in_margin": 300, "reevaluated": 300, "to_n10": 4, "to_n01": 1})
    assert (t["pairs"][2]["n10"], t["pairs"][2]["n01"]) == (64, 21) and t["pairs"][2]["added_n10"] == 4.0
    assert t["pairs"][2]["implied_for_the_shots_not_reevaluated"] == {"to_n10": 0.0, "to_n01": 0.0, "shots_not_reevaluated": 0}
    # no concordant in-margin shot: pair (iii) is pair (i)
    t = S.three_pairs((60, 20), (61, 20), dict(NO_SAMPLE))
    assert (t["pairs"][2]["n10"], t["pairs"][2]["n01"]) == (60, 20) and t["pairs"][2]["added_n10"] == 0.0
    # counts that are not integers: each rounded to the NEAREST integer for the test (a half goes up); the
    # unrounded value is kept
    assert [S.round_half_up(x) for x in (0.0, 0.49, 0.5, 1.4, 1.5, 2.5, 3.49999, 7.0)] == [0, 0, 1, 1, 2, 3, 3, 7]
    t = S.three_pairs((40, 40), (40, 40), {"in_margin": 25, "reevaluated": 10, "to_n10": 1, "to_n01": 3})
    p3 = t["pairs"][2]
    assert p3["added_n10"] == 2.5 and p3["added_n10_rounded"] == 3 and p3["added_n01"] == 7.5 and p3["added_n01_rounded"] == 8
    assert (p3["n10"], p3["n01"]) == (43, 48)
    t = S.three_pairs((40, 40), (40, 40), {"in_margin": 14, "reevaluated": 10, "to_n10": 1, "to_n01": 0})
    assert _close(t["pairs"][2]["added_n10"], 1.4, 1e-12) and t["pairs"][2]["n10"] == 41
    # THE ROUNDING IS EXACT (reports/44, N2): it is made in integers, floor(c x N_in / s + 1/2) =
    # (2 c N_in + s) // (2 s).  The case of the review: 21 x 903 / 98 is exactly 193.5 and must go UP to 194; in
    # doubles 21 x (903 / 98) is 193.49999999999997, which the first version of the code rounded to 193
    assert 2 * 21 * 903 == 387 * 98                              # 193.5 exactly
    assert int(math.floor(21 * (903 / 98) + 0.5)) == 193         # the off-by-one of the first version
    assert S.scaled_round_half_up(21, 903, 98) == 194
    for c10, c01 in ((21, 0), (0, 21), (21, 21)):
        t = S.three_pairs((40, 40), (40, 40), {"in_margin": 903, "reevaluated": 98, "to_n10": c10, "to_n01": c01})
        p3 = t["pairs"][2]
        assert (p3["added_n10_rounded"], p3["added_n01_rounded"]) == (194 if c10 else 0, 194 if c01 else 0), p3
        assert (p3["n10"], p3["n01"]) == (40 + (194 if c10 else 0), 40 + (194 if c01 else 0))
        assert (p3["added_n10"], p3["added_n01"]) == (193.5 if c10 else 0.0, 193.5 if c01 else 0.0)   # unrounded: kept
    # against exact fractions: every small case (the halves among them), and sizes like those of the measurement
    from fractions import Fraction
    cases = [(c, n_in, s) for s in range(1, 15) for n_in in range(s, 61) for c in range(0, s + 1)]
    cases += [(21, 903, 98), (1, 3, 2), (1, 1, 2), (3, 7, 2), (1, 19999, 2000), (7, 19999, 2), (3, 59999999, 6000000),
              (123, 400001, 40000), (399999, 59999999, 400000), (5, 10 ** 15 + 1, 10)]
    halves = 0
    for c, n_in, s in cases:
        exact = Fraction(c * n_in, s)
        want = math.floor(exact + Fraction(1, 2))
        assert S.scaled_round_half_up(c, n_in, s) == want, (c, n_in, s, want)
        halves += 1 if (exact - math.floor(exact)) == Fraction(1, 2) else 0
        if halves and (exact - math.floor(exact)) == Fraction(1, 2):
            assert want == math.floor(exact) + 1                 # a half goes up, always
    assert halves > 100
    assert S.scaled_round_half_up(0, 0, 0) == 0 and S.scaled_round_half_up(5, 7, 0) == 0     # nothing to scale
    for bad in ((-1, 5, 2), (1, -5, 2), (1, 5, -2)):
        try:
            S.scaled_round_half_up(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError("negative counts must be refused: %r" % (bad,))
    # --- the rule, on made-up counts where the three DISAGREE
    # (a) the final counts reject (20 against 5, p = 0.0041), the screen's alone do not (19 against 6, p = 0.0146)
    a = S.three_pairs((20, 5), (19, 6), dict(NO_SAMPLE))
    assert [q["rejects"] for q in a["pairs"]] == [True, False, True] and a["decision"] == "not significant"
    # (b) final and screen reject, but the sample implies 10 more shots on the other side: 20 against 15 does not
    b = S.three_pairs((20, 5), (21, 5), {"in_margin": 1000, "reevaluated": 100, "to_n10": 0, "to_n01": 1})
    assert (b["pairs"][2]["n10"], b["pairs"][2]["n01"]) == (20, 15)
    assert [q["rejects"] for q in b["pairs"]] == [True, True, False] and b["decision"] == "not significant"
    # (c) all three reject, but NOT in the same direction: the sample implies 90 more shots 'pipeline wrong only'
    c = S.three_pairs((20, 60), (20, 60), {"in_margin": 1000, "reevaluated": 100, "to_n10": 9, "to_n01": 0})
    assert (c["pairs"][2]["n10"], c["pairs"][2]["n01"]) == (110, 60)
    assert [q["rejects"] for q in c["pairs"]] == [True, True, True]
    assert [q["direction"] for q in c["pairs"]] == ["fewer", "fewer", "more"] and c["decision"] == "not significant"
    # (d) the screen's pair in the other direction
    d = S.three_pairs((60, 20), (20, 60), dict(NO_SAMPLE))
    assert d["decision"] == "not significant" and "do not all reject in the same direction" in d["why"]
    # (e) in-margin shots exist and none was re-evaluated: pair (iii) is not available, nothing can be said
    e = S.three_pairs((60, 20), (60, 20), {"in_margin": 40, "reevaluated": 0, "to_n10": 0, "to_n01": 0})
    assert e["pairs"][2]["available"] is False and e["p_values"][2] is None and e["decision"] == "not significant"
    # (f) the three agree: 'fewer'
    f = S.three_pairs((20, 60), (21, 62), {"in_margin": 1000, "reevaluated": 100, "to_n10": 0, "to_n01": 1})
    assert f["decision"] == "fewer" and (f["pairs"][2]["n10"], f["pairs"][2]["n01"]) == (20, 70)
    for bad in ({"in_margin": 10, "reevaluated": 11, "to_n10": 0, "to_n01": 0},
                {"in_margin": 10, "reevaluated": 5, "to_n10": 4, "to_n01": 2},
                {"in_margin": -1, "reevaluated": 0, "to_n10": 0, "to_n01": 0}):
        try:
            S.three_pairs((1, 1), (1, 1), bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a sample that does not add up must be refused: %r" % (bad,))
    # --- the sentences follow the rule: F.03 with the three p-values where the three disagree
    st = _stats(20, 5)
    for pairs in (a, b):
        sent = S.sentences_for_p(0.001, st, pairs)
        assert _applies(sent) == ["F.03"]
        text = [s for s in sent if s["id"] == "F.03"][0]["text"]
        want = ("at p = 0.001, the difference is not significant at this sample size: 40 against 25 in 100000 shots "
                "(sign test on the three pairs of discordant counts, p-values: final %.4g; the screen's alone %.4g; "
                "with the changes implied by the sample %.4g)" % tuple(pairs["p_values"]))
        assert text == want, text
    assert "final 0.004077; the screen's alone 0.01463; with the changes implied by the sample 0.004077" in \
        [s for s in S.sentences_for_p(0.001, st, a) if s["id"] == "F.03"][0]["text"]
    assert _applies(S.sentences_for_p(0.001, _stats(20, 60), c)) == ["F.03"]
    assert _applies(S.sentences_for_p(0.001, _stats(60, 20), d)) == ["F.03"]
    sent = S.sentences_for_p(0.001, _stats(60, 20), e)
    assert _applies(sent) == ["F.03"] and "with the changes implied by the sample not available" in sent[2]["text"]
    assert _applies(S.sentences_for_p(0.001, _stats(20, 60), f)) == ["F.02"]
    try:
        S.sentences_for_p(0.001, _stats(21, 5), a)             # pair (i) must be the final counts of the table
    except ValueError:
        pass
    else:
        raise AssertionError("pairs of another table must be refused")


def test_pure_the_sentences_f01_to_f04():
    # more: the test rejects at 0.05 / 4 with n10 > n01 (here the three pairs are the same)
    sent = _sent(0.003, _stats(60, 20))
    assert _applies(sent) == ["F.01"]
    text = [s for s in sent if s["id"] == "F.01"][0]["text"]
    # the ratio and its interval are those of pair (i); the interval is CALLED conditional wherever it is given
    assert text.startswith("at p = 0.003, d = 9, the Fast pipeline made more logical errors than PyMatching alone on "
                           "the same shots: 80 against 40 in 100000 shots; ratio 2 (95 % conditional interval "), text
    assert "conditional on the number of discordant shots" in _stats(60, 20)["ratio"]["interval_is"]
    # fewer
    sent = _sent(0.002, _stats(20, 60))
    assert _applies(sent) == ["F.02"]
    text = [s for s in sent if s["id"] == "F.02"][0]["text"]
    assert "made fewer logical errors than PyMatching alone" in text
    assert "40 against 80 in 100000 shots; ratio 0.5 (95 % conditional interval " in text
    # not significant: 18 against 6 has p-value 0.0227, below 0.05 but NOT below 0.05 / 4
    st = _stats(18, 6, 5)
    assert 0.0125 < st["sign_test"]["p_value"] < 0.05 and not st["sign_test"]["rejects"]
    sent = _sent(0.0015, st)
    assert _applies(sent) == ["F.03"]
    assert [s for s in sent if s["id"] == "F.03"][0]["text"] == (
        "at p = 0.0015, the difference is not significant at this sample size: 23 against 11 in 100000 shots (sign "
        "test on the three pairs of discordant counts, p-values: final 0.02266; the screen's alone 0.02266; with the "
        "changes implied by the sample 0.02266)")
    # the level is 0.05 / 4: 20 against 5 (p-value 0.0041) rejects, 19 against 6 (p-value 0.0146) does not
    assert S.sign_test(19, 6)["p_value"] > 0.0125 > S.sign_test(20, 5)["p_value"]
    assert _applies(_sent(0.001, _stats(20, 5))) == ["F.01"]
    assert _applies(_sent(0.001, _stats(19, 6))) == ["F.03"]
    assert _applies(_sent(0.001, _stats(0, 0))) == ["F.03"]          # no discordant shot: not significant
    assert _applies(_sent(0.001, _stats(7, 7))) == ["F.03"]
    # F.01 needs ALL THREE pairs: the same final counts with a screen's pair that does not reject give F.03
    assert _applies(_sent(0.001, _stats(20, 5), screen=(19, 6))) == ["F.03"]
    assert _applies(_sent(0.001, _stats(20, 5), screen=(22, 5))) == ["F.01"]
    # cut: the sentence of the p and F.04 with the shots made and the words of the plan
    sent = _sent(0.001, _stats(60, 20), cut_by="its time limit", shots_planned=40000000)
    assert _applies(sent) == ["F.01", "F.04"]
    text = [s for s in sent if s["id"] == "F.04"][0]["text"]
    assert text == "p = 0.001: 100000 shots made of the 40000000 planned; cut by its time limit"
    # cut before any shot: only F.04
    sent = _sent(0.001, _stats(0, 0, 0, 0), cut_by="its time limit", shots_planned=40000000)
    assert _applies(sent) == ["F.04"] and "0 shots made" in [s for s in sent if s["id"] == "F.04"][0]["text"]
    assert [s["id"] for s in sent] == ["F.01", "F.02", "F.03", "F.04"]
    for s in sent:
        assert (s["text"] is not None) == s["applies"] and s["why"]


def test_pure_the_sentence_f05():
    more, fewer, equal, weak_more, none = _stats(60, 20), _stats(20, 60), _stats(30, 30), _stats(18, 6), _stats(0, 0, 0, 0)
    ps = (0.003, 0.002, 0.0015, 0.001)

    def rows_of(stats, screens=None):
        screens = screens or [None] * len(stats)
        return [{"p": p, "stats": st, "pairs": _pairs(st, sc)} for p, st, sc in zip(ps, stats, screens)]

    def cross(*stats, **kw):
        return S.crossing(rows_of(stats, kw.get("screens")))

    strict, counts, sentences = ("strict (the one applied)", "by_counts (descriptive, not a sentence)",
                                 "by_sentences (descriptive, not a sentence)")
    c = cross(fewer, equal, more, more)                    # better or equal at 0.003 and 0.002, worse at 0.0015 and 0.001
    assert c["applies"] and c["between"] == [0.0015, 0.002] and "cross between p = 0.0015 and p = 0.002" in c["text"]
    assert "no curve" in c["text"] and c["readings"][strict] == [0.0015, 0.002]
    assert sorted(c["readings"]) == sorted([strict, counts, sentences])   # the looser two are labelled descriptive
    # plan section 4: "If F.05 is used and the difference at the higher p is not significant, the sentence says so:
    # it is then a change of sign in the sample."  At 0.002 the counts are equal (30 against 30): said
    assert c["not_significant_above"] == [0.002]
    assert c["text"].endswith("; the difference at p = 0.002 is not significant: on that side this is a change of "
                              "sign in the sample, not a significant difference"), c["text"]
    assert S.crossing(list(reversed(rows_of((fewer, equal, more, more)))))["between"] == [0.0015, 0.002]
    c = cross(fewer, fewer, fewer, more)                   # significant on both sides: nothing is added
    assert c["applies"] and c["between"] == [0.001, 0.0015] and c["not_significant_above"] == []
    assert "change of sign" not in c["text"] and c["text"].endswith("no curve is fitted")
    c = cross(equal, equal, more, more)                    # not significant at both higher values: both are named
    assert c["applies"] and c["not_significant_above"] == [0.003, 0.002] and "at p = 0.003, 0.002 is not significant" in c["text"]
    # worse at the lowest p by the counts only (18 against 6 is not significant at 0.05 / 4): the strict reading says no
    c = cross(fewer, equal, more, weak_more)
    assert not c["applies"] and c["text"] is None and c["readings"][counts] == [0.0015, 0.002]
    # 'not significant' with more errors at a HIGHER p is not 'better or equal' in the strict reading
    c = cross(fewer, weak_more, more, more)
    assert not c["applies"] and c["readings"][sentences] == [0.0015, 0.002]
    # 'worse' is F.01, and F.01 needs the three pairs: final counts that reject with a screen's pair that does not
    c = cross(fewer, equal, _stats(20, 5), more, screens=[None, None, (19, 6), None])
    assert not c["applies"] and c["pattern"][2]["decision"] == "not significant" and c["readings"][counts] == [0.0015, 0.002]
    # 'better or equal' needs n10 <= n01 in EVERY one of the three pairs: 30 against 30, but 31 against 30 by the screen
    c = cross(fewer, equal, more, more, screens=[None, (31, 30), None, None])
    assert not c["applies"] and c["readings"][counts] == [0.0015, 0.002] and c["readings"][sentences] == [0.0015, 0.002]
    assert not cross(more, more, more, more)["applies"]    # no crossing: worse everywhere
    assert not cross(fewer, fewer, equal, fewer)["applies"]    # no crossing: never worse
    assert not cross(more, fewer, more, more)["applies"]   # worse, better, worse: not the pattern
    assert not cross(more, more, fewer, fewer)["applies"]  # the other way round (worse at the HIGHER values)
    c = cross(fewer, equal, more, none)                    # a p without any shot
    assert not c["applies"] and "no shot" in c["why"]
    assert S.crossing([{"p": 0.003, "stats": more, "pairs": _pairs(more)}])["applies"] is False


def _small_ledger(folder, **kw):
    args = {"table": ((1, 0.003, 300, 1), (2, 0.002, 300, 1)), "cap_screened": 1000, "cap_f64": 100}
    args.update(kw)
    return L.start(os.path.join(folder, C.LEDGER_NAME), **args)


def test_pure_the_caps_of_the_ledger():
    folder = _tmp()
    try:
        path = os.path.join(folder, C.LEDGER_NAME)
        led = L.start(path)                                  # the plan's numbers; written at once, before any pass
        d = _strict_json(path)
        assert d["caps"] == {"screened_shots": 60000000, "double_precision_passes": 400000,
                             "screened_shots_per_p_and_basis": {"1": 1000000, "2": 3000000, "3": 6000000, "4": 20000000}}
        assert d["totals"]["screened_shots"] == 0 and d["totals"]["double_precision_passes"] == 0 and d["writes"] == 1
        assert "NOT the ledger of rule 3" in d["what"]
        for _ in range(10):
            led.reserve_screened(1, "X", 100000)
        assert _strict_json(path)["screened"]["1"] == {"X": 1000000, "Z": 0}      # on disk BEFORE the block is made
        try:
            led.reserve_screened(1, "X", 100000)             # the eleventh block of p = 0.003, basis X
        except L.CapReached:
            pass
        else:
            raise AssertionError("more than the table's maximum per basis must be refused")
        assert _strict_json(path)["screened"]["1"]["X"] == 1000000 and led.screened_total() == 1000000
        os.remove(path)
        led = _small_ledger(folder)
        for k, b in ((1, "X"), (1, "Z"), (2, "X")):
            led.reserve_screened(k, b, 300)
        try:
            led.reserve_screened(2, "Z", 300)                # 900 + 300 > 1000: the cap of all screened shots
        except L.CapReached:
            pass
        else:
            raise AssertionError("more screened shots than the cap must be refused")
        led.reserve_screened(2, "Z", 100)
        assert led.screened_total() == 1000 == _strict_json(path)["totals"]["screened_shots"] and led.screened_left() == 0
        # the cap of double-precision passes counts every pass: the port check and rule 2 too
        led.add_apart("rule2_f64", 2)
        led.add_apart("port_check_f64", 28)
        led.add_apart("port_check_screen", 5000)             # screen passes apart: listed, not in a cap
        led.reserve_f64(1, "X", {"discordant": 50, "sample": 15})
        led.reserve_f64(2, "Z", {"rest": 5})
        assert led.f64_total() == 100 and led.f64_left() == 0 and led.f64_measurement() == 70
        before = _strict_json(path)
        for attempt in (lambda: led.reserve_f64(1, "X", {"discordant": 1}), lambda: led.reserve_f64(2, "X", {"sample": 1}),
                        lambda: led.add_apart("port_check_f64", 1)):
            try:
                attempt()
            except L.CapReached:
                pass
            else:
                raise AssertionError("a double-precision pass above the cap must be refused")
        assert _strict_json(path) == before                  # a refusal writes nothing
        assert before["f64"]["1"]["X"] == {"discordant": 50, "sample": 15, "rest": 0}
        assert before["totals"]["double_precision_passes"] == 100 and before["totals"]["screen_passes_apart_not_in_the_cap"] == 5000
        for attempt in (lambda: led.reserve_f64(1, "X", {"other": 1}), lambda: led.reserve_screened(9, "X", 1),
                        lambda: led.reserve_screened(1, "Y", 1), lambda: led.add_apart("nvidia", 1)):
            try:
                attempt()
            except (ValueError, KeyError):
                pass
            else:
                raise AssertionError("an unknown row of the ledger must be refused")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_pure_the_ledger_refuses_a_second_run():
    folder, other = _tmp(), _tmp()
    try:
        path = os.path.join(folder, C.LEDGER_NAME)
        led = _small_ledger(folder)
        led.add_apart("rule2_f64", 2)
        led.add_apart("port_check_f64", 8)
        led.add_apart("port_check_screen", 8)
        # a run that stopped before its first block: a new start in the same folder carries its passes
        led2 = _small_ledger(folder)
        assert led2.f64_total() == 10 and led2.screened_total() == 0 and led2.d["prior"]["f64"] == 10
        assert led2.d["prior"]["apart"]["port_check_screen"] == 8
        assert any(name.startswith(C.LEDGER_NAME + ".earlier.") for name in os.listdir(folder))
        led2.add_apart("port_check_f64", 5)
        led3 = _small_ledger(folder)                         # and again: nothing is counted twice
        assert led3.f64_total() == 15
        # the ledger of an earlier run given as prior (it travelled with the code)
        prior = os.path.join(other, C.LEDGER_NAME)
        shutil.copyfile(path, prior)
        os.remove(path)
        led4 = _small_ledger(folder, prior_path=prior)
        assert led4.f64_total() == 15 and led4.d["prior"]["source"]
        # once a shot of the measurement was screened, no second run: nothing is repeated after results are seen
        led4.reserve_screened(1, "X", 300)
        for kw in ({}, {"prior_path": prior}):
            try:
                _small_ledger(folder, **kw)
            except L.LedgerRefused as exc:
                assert "No p is added, repeated or extended" in str(exc)
            else:
                raise AssertionError("a second run after screened shots must be refused")
        shutil.copyfile(path, prior)
        os.remove(path)
        try:
            _small_ledger(folder, prior_path=prior)
        except L.LedgerRefused:
            pass
        else:
            raise AssertionError("a prior ledger with screened shots must be refused")
        with open(prior, "w", encoding="utf-8") as f:
            f.write("{ not json")
        try:
            _small_ledger(folder, prior_path=prior)
        except L.LedgerRefused:
            pass
        else:
            raise AssertionError("an unreadable prior ledger must be refused")
        assert not os.path.isfile(path)                      # a refused start writes no ledger
        # reports/44, m8: an earlier run present BOTH in the output folder and as prior is carried ONCE
        for name in os.listdir(folder):
            os.remove(os.path.join(folder, name))
        first = _small_ledger(folder)
        first.add_apart("rule2_f64", 2)
        first.add_apart("port_check_f64", 8)                 # a run that stopped after its port check: 10 passes
        shutil.copyfile(path, prior)                         # the same ledger travels as prior too
        again = _small_ledger(folder, prior_path=prior)
        assert again.f64_total() == 10, "the same earlier run was carried twice: %d" % (again.f64_total(),)
        assert len(again.d["prior"]["source"]) == 1 and len(again.d["prior"]["carried_sha256"]) == 1
        # ... also when the ledger in the folder already carries the prior one (a second start with the same prior)
        again.add_apart("port_check_f64", 5)                 # 15 so far: 10 carried + 5 of this start
        third = _small_ledger(folder, prior_path=prior)
        assert third.f64_total() == 15, "a ledger already carried inside another was added again: %d" % (third.f64_total(),)
        assert len(third.d["prior"]["carried_sha256"]) == 2  # the SHA-256 of both earlier ledgers are kept
        # two DIFFERENT earlier runs are both carried
        other_run = os.path.join(other, "another.json")
        os.remove(path)
        lone = _small_ledger(folder)
        lone.add_apart("port_check_f64", 7)
        shutil.copyfile(path, other_run)
        os.remove(path)
        lone2 = _small_ledger(folder)
        lone2.add_apart("rule2_f64", 2)
        both = _small_ledger(folder, prior_path=other_run)
        assert both.f64_total() == 9
        # the port check and stop rule 2 are in this ledger (plan section 3), through the screen and through my copy
        d = _strict_json(path)
        assert sorted(d["apart"]) == ["port_check_f64", "port_check_screen", "rule2_f64", "rule2_screen"] == sorted(L.APART)
        assert d["prior"]["apart"]["port_check_f64"] == 7 and d["prior"]["apart"]["rule2_f64"] == 2
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(other, ignore_errors=True)


def test_pure_no_file_of_rule_3_is_named_and_nothing_of_nvidia_is_run():
    """Plan section 3: 'The ledger of rule 3 is not read, written or changed by any program of this measurement';
    section 2: 'NVIDIA's code is not run'.  No program of the measurement names a ledger file of rule 3, the module
    that runs NVIDIA's code, or a clone."""
    names = ["f_core.py", "f_stats.py", "f_ledger.py", "f_reeval.py", "f_measure.py", "f_summary.py"]
    paths = [os.path.join(SRC, n) for n in names] + [os.path.join(ROOT, "vm", "run_measure_f.sh")]
    for path in paths:
        if not os.path.isfile(path):
            assert path.endswith(".sh"), "%s is missing" % (path,)
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for word in ("rule3_ledger", "reference_dump", "confirm_hits", "git clone", "Ising-Decoding", "s6_ledger",
                     "IDEA_A_SETUP_PART=nvidia"):
            assert word not in text, "%s names %r" % (os.path.basename(path), word)


def _block(k, p, basis, i, screen, final, n_in=0, samp=0, ch_d=0, ch_s=0, moves_d=None, moves_s=None):
    shots = sum(screen)
    b = C.BASES.index(basis)
    return {"order": k, "p": p, "basis": basis, "basis_index": b, "block": i, "seed": C.block_seed(k, b, i),
            "shots": shots, "shots_sha256": "made-up", "status": "complete",
            "counts_by_the_screen": C.counts_dict(screen), "counts": C.counts_dict(final), "zero_syndrome_shots": 3,
            "screen_in_margin_shots": n_in + 2, "in_margin_concordant": n_in,
            "reevaluated": {"discordant": screen[1] + screen[2], "sample": samp},
            "changed": {"discordant": ch_d, "sample": ch_s, "discordant_moves": moves_d or {},
                        "sample_moves": moves_s or {}},
            "agreement_with_the_screen": {"delta_near_max": 1.2e-5, "delta_all_max": 8.6e-5,
                                          "decisions_differing_inside_the_margin": ch_d + ch_s,
                                          "decisions_differing_outside_the_margin": 0,
                                          "shots_with_a_differing_decision": ch_d + ch_s,
                                          "shots": screen[1] + screen[2] + samp},
            "started_utc": "2026-11-26T00:00:00Z", "closed_utc": "2026-11-26T00:00:40Z",
            "seconds": {"screened": 30.0, "until_closed": 40.0}, "shots_per_second": shots / 30.0}


def _made_up_checkpoint(folder):
    cfg = M.make_config(out=folder, net_spec={"kind": "random", "seed": 1})
    ck = M.new_checkpoint(cfg)
    assert ck["numbers_as_planned"] and ck["state"] == "running" and ck["order_of_ps"] == ["1", "2", "3", "4"]
    p1, p2, p3, p4 = (ck["ps"][k] for k in ("1", "2", "3", "4"))
    # p = 0.003: more errors of the pipeline; one discordant shot of basis X changed in double precision
    p1["blocks"] = [
        _block(1, 0.003, "X", 0, [99000, 600, 300, 100], [99001, 599, 300, 100], n_in=5000, samp=500, ch_d=1, ch_s=2,
               moves_d={"pipeline_wrong_only>both_right": 1},
               moves_s={"both_right>pipeline_wrong_only": 1, "both_wrong>matcher_wrong_only": 1}),
        _block(1, 0.003, "Z", 0, [99100, 500, 300, 100], [99100, 500, 300, 100], n_in=5200, samp=520)]
    p1.update({"status": "complete", "seconds": 600.0, "in_margin_concordant_screened": 10200,
               "rest": {"needed": False, "reevaluated": 0, "changed": 0, "moves": {}}})
    # p = 0.002: fewer
    p2["blocks"] = [_block(2, 0.002, "X", 0, [99900, 30, 60, 10], [99900, 30, 60, 10], n_in=3000, samp=300),
                    _block(2, 0.002, "Z", 0, [99900, 30, 60, 10], [99900, 30, 60, 10], n_in=3000, samp=300)]
    p2.update({"status": "complete", "seconds": 700.0, "rest": {"needed": False, "reevaluated": 0, "changed": 0, "moves": {}}})
    # p = 0.0015: cut by its time limit after one block of basis X; fewer than 20,000 inside the margin: all of them
    p3["blocks"] = [_block(3, 0.0015, "X", 0, [99990, 4, 3, 3], [99990, 4, 3, 3], n_in=2000, samp=200)]
    p3.update({"status": "cut", "cut_by": M.CUT_BY_LIMIT, "seconds": 6600.0,
               "rest": {"needed": True, "reevaluated": 1800, "changed": 3, "moves": {"both_right>pipeline_wrong_only": 3}}})
    p3["blocks_not_counted"] = [{"basis": "Z", "block": 0, "why": "made up", "shots": 100000}]
    # p = 0.001: cut before its first block
    p4.update({"status": "cut", "cut_by": M.CUT_BY_LIMIT, "seconds": 0.0})
    ck.update({"state": "finished", "exit_code": C.EXIT_CUT, "weights_sha256": "made-up", "plan_sha256_found": C.PLAN_F_SHA256,
               "rule2": {"fires": False}, "port_check": {"passed": True, "inputs": 800, "limits": {"delta_all": 0.01, "delta_near": 0.001},
                                                           "largest_difference_over_all_decisions": 8e-5,
                                                           "largest_difference_near_the_threshold": 1e-5,
                                                           "decisions_differing_outside_the_margin": 0,
                                                           "decisions_differing_inside_the_margin": 3, "non_finite_screen_logits": 0}})
    return ck


def test_pure_the_summary_from_a_made_up_checkpoint():
    folder = _tmp()
    try:
        ck = _made_up_checkpoint(folder)
        # the numbers that decided a cut, and the clocks of the session, as f_measure.run_p and save_checkpoint write
        # them (reports/44, N4): p = 0.0015 holds them; p = 0.001 does not (a checkpoint without them says so)
        detail = {"cut_by": M.CUT_BY_LIMIT, "utc": "2026-11-26T03:20:00Z", "block_not_started": {"basis": "Z", "block": 0},
                  "clock_epoch": 1795749600.0, "step_end_epoch": 1795771200.0, "deadline_epoch": 1795770720.0,
                  "seconds_of_this_p_used": 6601.5, "limit_seconds_of_this_p": 6600.0,
                  "seconds_to_the_end_of_the_step": 21600.0, "seconds_to_the_deadline_of_the_session": 21120.0,
                  "passes_waiting": 730, "seconds_per_pass": 0.0412, "passes_timed_so_far": 51234,
                  "seconds_the_passes_waiting_stand_for": 30.076, "seconds_of_one_block": 71.3, "reserve_s": 120.0,
                  "seconds_needed_to_start_one_more_block": 221.376, "rule": "made up"}
        clocks = {"seconds_per_double_precision_pass": 0.0412, "passes_timed": 51234, "seconds_of_those_passes": 2110.8,
                  "seconds_to_screen_one_block": 41.2, "passes_of_one_block": 730, "step_end_epoch": 1795771200.0,
                  "deadline_epoch": 1795770720.0, "backlog_wait_s": 150.0, "step_end_reserve_s": 120.0,
                  "launches_of_the_screen_that_fell_back_to_the_synchronous_path": 0, "what": "made up"}
        ck["ps"]["3"]["cut_detail"] = dict(detail)
        ck["clocks"] = dict(clocks)
        C.write_json_strict(os.path.join(folder, C.CHECKPOINT_NAME), C.json_safe(ck))
        led = L.start(os.path.join(folder, C.LEDGER_NAME))
        led.add_apart("port_check_f64", 800)
        led.reserve_screened(1, "X", 100000)
        led.reserve_f64(1, "X", {"discordant": 900, "sample": 500})
        steps = os.path.join(folder, "steps.tsv")
        C.write_text(steps, "00_weights_fast\t0\t3\n02_measure\t14\t27000\n")
        flags = os.path.join(folder, "flags.txt")
        C.write_text(flags, "a flag of the run script\n")
        code = SUM.summarize(folder, status="THE STEPS ENDED", reason="made up", rules_sha="r", plan_sha=C.PLAN_F_SHA256,
                             code_hash="c", gpu="Tesla T4", minutes="450 of 540", steps_tsv=steps, flags_path=flags)
        assert code == C.EXIT_CUT == SUM.exit_code_of(os.path.join(folder, C.CHECKPOINT_NAME))
        res = _strict_json(os.path.join(folder, C.RESULTS_NAME))
        with open(os.path.join(folder, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            text = f.read()
        assert res["exit_code"] == 14 and res["session_ended_by_itself"]
        assert res["p_in_the_plans_order"] == ["0.003", "0.002", "0.0015", "0.001"] and sorted(res["per_p"]) == sorted(res["p_in_the_plans_order"])
        # exit 14: every p is complete or cut and keeps its sentences
        assert res["p_whose_sentences_may_be_said"] == res["p_in_the_plans_order"] and res["p_without_sentences"] == {}
        assert "After exit 15 no sentence is said for any p" in res["rule_after_a_stop (plan section 5)"]
        a = res["per_p"]["0.003"]
        assert a["both"]["shots"] == 200000 and a["X"]["shots"] == a["Z"]["shots"] == 100000 and a["shots_planned"] == 2000000
        assert a["both"]["counts"] == {"both_right": 198101, "pipeline_wrong_only": 1099, "matcher_wrong_only": 600, "both_wrong": 200}
        assert a["both"]["counts_by_the_screen"]["pipeline_wrong_only"] == 1100
        st = a["both"]["statistics"]
        assert st["n10"] == 1099 and st["n01"] == 600 and st["pipeline"]["errors"] == 1299 and st["matcher"]["errors"] == 800
        assert st["sign_test"]["rejects"] and _close(st["ratio"]["value"], 1299.0 / 800.0, 1e-14)
        assert a["both"]["reevaluated"] == {"discordant": 1700, "sample": 1020} and a["both"]["changed"] == {"discordant": 1, "sample": 2}
        assert a["X"]["first_and_last_seed"] == [20377000, 20377000] and a["Z"]["first_and_last_seed"] == [20427000, 20427000]
        assert len(a["blocks"]) == 2 and a["blocks"][0]["seed"] == 20377000 and a["blocks"][0]["counts_by_the_screen"]["both_right"] == 99000
        sm = a["sample"]
        assert sm["concordant_shots_with_a_screen_decision_inside_the_margin"] == 10200 and sm["reevaluated"] == 1020
        assert sm["outcome_changed"] == 2 and sm["not_reevaluated"] == 9180 and "1 in 10" in sm["rule"]
        assert sm["to_n10"] == 1 and sm["to_n01"] == 1 and sm["changes_of_another_kind (must be 0)"] == 0
        # the three pairs of plan section 2: final; the screen's alone; final + the changes of the sample scaled by
        # the inverse of the sampled fraction (10,200 / 1,020 = 10: one change each way -> 10 each way)
        tp = a["three_pairs"]
        assert [(q["n10"], q["n01"]) for q in tp["pairs"]] == [(1099, 600), (1100, 600), (1109, 610)]
        assert tp["pairs"][2]["added_n10"] == 10.0 and tp["pairs"][2]["added_n01"] == 10.0 and tp["decision"] == "more"
        assert tp["pairs"][2]["implied_for_the_shots_not_reevaluated"] == {"to_n10": 9.0, "to_n01": 9.0, "shots_not_reevaluated": 9180}
        assert all(q["rejects"] and q["direction"] == "more" for q in tp["pairs"])
        t2 = res["per_p"]["0.002"]["three_pairs"]
        assert [(q["n10"], q["n01"]) for q in t2["pairs"]] == [(60, 120)] * 3 and t2["decision"] == "fewer"
        t3 = res["per_p"]["0.0015"]["three_pairs"]             # all 2,000 in-margin shots re-evaluated: 3 joined n10
        assert [(q["n10"], q["n01"]) for q in t3["pairs"]] == [(4, 3), (4, 3), (7, 3)] and t3["decision"] == "not significant"
        assert t3["p_values"] == [1.0, 1.0, 2.0 * 176.0 / 1024.0]
        # the tests of one basis are descriptive, and the ratio's interval is called conditional
        assert a["X"]["the_tests_of_one_basis_are"] == "descriptive, not a sentence" == a["Z"]["statistics"]["sign_test"]["this_test_is"]
        assert "this_test_is" not in a["both"]["statistics"]["sign_test"]
        assert a["both"]["statistics"]["ratio"]["interval_is"].startswith("conditional on the number of discordant shots")
        imp = sm["implied_for_the_shots_not_reevaluated"]
        assert _close(imp["expected_changed"], 9180 * 2 / 1020.0, 1e-12)
        assert _close(imp["upper"], 9180 * S.clopper_pearson(2, 1020)[1], 1e-12)
        s3 = res["per_p"]["0.0015"]["sample"]                 # fewer than 20,000: all of them, the rest included
        assert s3["reevaluated"] == 2000 and s3["not_reevaluated"] == 0 and s3["outcome_changed"] == 3 and "all of them" in s3["rule"]
        assert res["per_p"]["0.0015"]["Z"]["shots"] == 0 and res["per_p"]["0.001"]["both"]["shots"] == 0
        applies = dict(((s["id"], s["p"]), s["applies"]) for s in res["sentences"])
        assert applies[("F.01", 0.003)] and not applies[("F.02", 0.003)] and not applies[("F.04", 0.003)]
        assert applies[("F.02", 0.002)] and applies[("F.03", 0.0015)] and applies[("F.04", 0.0015)]
        assert applies[("F.04", 0.001)] and not any(applies[(i, 0.001)] for i in ("F.01", "F.02", "F.03"))
        assert applies[("F.05", None)] is False and len(res["sentences"]) == 17
        assert all(s["said"] == s["applies"] and not s.get("not_said") for s in res["sentences"])
        for word in ("F.01 p = 0.003  applies: at p = 0.003, d = 9, the Fast pipeline made more logical errors",
                     "1299 against 800 in 200000 shots; ratio 1.62 (95 % conditional interval ",
                     "F.02 p = 0.002  applies", "F.03 p = 0.0015  applies",
                     "7 against 6 in 100000 shots (sign test on the three pairs of discordant counts, p-values: final 1; "
                     "the screen's alone 1; with the changes implied by the sample 0.3438)",
                     "cut by its time limit", "F.05  does not apply", "THE LEDGER OF THE MEASUREMENT",
                     "NOT the ledger of rule 3", "a flag of the run script", "BLOCKS SCREENED BUT NOT COUNTED",
                     "decided and planned AFTER all the results of sessions 1 to 6", "NOT SAID, WHATEVER THE OUTCOME",
                     "02_measure  14  27000", "numbers as planned: yes", "Tesla T4",
                     "the three pairs of discordant counts (plan section 2", "(iii)", "n10 = 1109, n01 = 610",
                     "added to n10: 10, rounded to 10 (observed in the sample 1 + implied for the 9180 not re-evaluated 9)",
                     "its 95 % CONDITIONAL interval", "are descriptive, not a sentence: only the two bases together decide",
                     "After a stop (plan section 5): After exit 15 no sentence is said for any p.",
                     "SAID WITH THE RESULT", "the 20,000 shots of rule 1 are not pooled with these",
                     "the port check and stop rule 2, in this ledger too (plan section 3): port_check_f64 800",
                     "criterion (b) of rule 5", "reports/44"):
            assert word in text, "the summary lacks %r" % (word,)
        assert "INFORMATION ONLY" not in text and "NOT SAID:" not in text and "NO SENTENCE IS SAID" not in text
        assert res["ledger"]["totals"]["double_precision_passes"] == 2200
        # the numbers that decided a cut and the clocks (reports/44, N4): in f_results.json and in the text, for
        # every p that was cut
        assert res["per_p"]["0.0015"]["cut_detail"] == detail and res["clocks"] == clocks
        assert res["per_p"]["0.001"]["cut_detail"] is None and res["per_p"]["0.003"]["cut_detail"] is None
        assert res["stop_kind"] is None and res["exit_10_is_of_the_kind_that_keeps_the_sentences_of_a_finished_p"] is None
        for word in ("THE CUT, with the numbers that decided it: cut by its time limit; before Z block 0; this p had "
                     "used 6601.5 s of its 6600 s; to the end of the step 21600 s; to the session's deadline 21120 s; "
                     "passes waiting for double precision 730, at 0.0412 s per pass measured (51234 passes timed) = "
                     "30.076 s; one more block 71.3 s; reserve 120 s; so one more block needed 221.376 s",
                     "THE CUT: cut by its time limit; THE NUMBERS THAT DECIDED IT ARE NOT IN THE CHECKPOINT",
                     "THE CLOCKS OF THE SESSION (what a cut is decided with: the clock and numbers of passes, never a "
                     "count by decoder)",
                     "seconds per double-precision pass, measured: 0.0412 (51234 passes timed in 2110.8 s); one block: "
                     "41.2 s to screen, 730 passes; no new block while the passes waiting stand for more than 150 s; a "
                     "block must be finished 120 s before the end of the step; launches of the screen that fell back "
                     "to the synchronous path: 0"):
            assert word in text, "the summary lacks %r" % (word,)
        assert text.count("  THE CUT") == 2                       # one line for each p that was cut, none for the others
        assert "cause of the stop" not in text and "EXIT 10" not in text
        # a crossing: fewer or as many at 0.003 and 0.002, more at 0.0015 and 0.001
        ck2 = _made_up_checkpoint(folder)
        ck2["ps"]["1"]["blocks"] = [_block(1, 0.003, "X", 0, [99000, 300, 600, 100], [99000, 300, 600, 100])]
        ck2["ps"]["3"]["blocks"] = [_block(3, 0.0015, "X", 0, [99000, 600, 300, 100], [99000, 600, 300, 100])]
        ck2["ps"]["3"]["rest"] = None
        ck2["ps"]["4"]["blocks"] = [_block(4, 0.001, "X", 0, [99000, 600, 300, 100], [99000, 600, 300, 100])]
        res2 = SUM.build_results(ck2, None, {})
        assert res2["F.05"]["applies"] and res2["F.05"]["between"] == [0.0015, 0.002]
        text2 = SUM.summary_text(res2)
        assert "cross between p = 0.0015 and p = 0.002" in text2 and "change of sign" not in text2
        assert "the other two are descriptive, not a sentence" in text2
        json.dumps(C.json_safe(res2), allow_nan=False)
        # the same with a difference that is not significant at p = 0.002 (45 against 45): the sentence says so
        ck2["ps"]["2"]["blocks"] = [_block(2, 0.002, "X", 0, [99900, 45, 45, 10], [99900, 45, 45, 10])]
        res3 = SUM.build_results(ck2, None, {})
        assert res3["F.05"]["applies"] and res3["F.05"]["not_significant_above"] == [0.002]
        assert ("the difference at p = 0.002 is not significant: on that side this is a change of sign in the sample"
                in SUM.summary_text(res3))
        # the three pairs decide: at p = 0.0015 the final counts reject (600 against 300) but if the screen's alone
        # do not, F.01 is not said there, and then there is no crossing either
        ck2["ps"]["3"]["blocks"] = [_block(3, 0.0015, "X", 0, [99000, 600, 300, 100], [99000, 600, 300, 100])]
        ck2["ps"]["3"]["blocks"][0]["counts_by_the_screen"] = C.counts_dict([99000, 450, 450, 100])
        res4 = SUM.build_results(ck2, None, {})
        s4 = dict((s["id"], s) for s in res4["per_p"]["0.0015"]["sentences"])
        assert s4["F.03"]["applies"] and not s4["F.01"]["applies"] and "the screen's alone 1;" in s4["F.03"]["text"]
        assert not res4["F.05"]["applies"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_pure_the_exit_code_of_a_session_whatever_happened():
    folder = _tmp()
    try:
        path = os.path.join(folder, C.CHECKPOINT_NAME)
        assert SUM.exit_code_of(path) == C.EXIT_STOPPED == 10         # no checkpoint: the measurement did not start
        assert SUM.summarize(folder, status="STOPPED", reason="nothing ran") == 10
        with open(os.path.join(folder, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            assert "No checkpoint could be read" in f.read()
        assert _strict_json(os.path.join(folder, C.RESULTS_NAME))["exit_code"] == 10
        ck = _made_up_checkpoint(folder)
        for state, code, want in (("finished", 0, 0), ("finished", 14, 14), ("stopped", 10, 10), ("stopped", 11, 11),
                                  ("stopped", 15, 15), ("running", None, 10), ("running", 0, 10), ("finished", None, 10)):
            ck["state"], ck["exit_code"] = state, code
            C.write_json_strict(path, C.json_safe(ck))
            assert SUM.exit_code_of(path) == want, (state, code)
        # WHAT MAY BE SAID AFTER A STOP (plan section 5).  A session killed from outside while p = 0.0015 was in
        # progress: the checkpoint still says 'running' (exit 10); the summary is made from it all the same.  The
        # two p that were complete keep their sentences; the p in progress and the p not started have none.
        ck["state"], ck["exit_code"] = "running", None
        ck["ps"]["3"].update({"status": "running", "cut_by": None})
        ck["ps"]["4"].update({"status": "not started", "cut_by": None})
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder, status="KILLED", reason="from outside") == 10
        res = _strict_json(os.path.join(folder, C.RESULTS_NAME))
        assert not res["session_ended_by_itself"] and res["exit_code"] == 10
        assert res["per_p"]["0.003"]["both"]["shots"] == 200000                # what it did is there
        assert res["p_whose_sentences_may_be_said"] == ["0.003", "0.002"]
        assert sorted(res["p_without_sentences"]) == ["0.001", "0.0015"]
        by = dict(((s["id"], s["p"]), s) for s in res["sentences"])
        assert by[("F.01", 0.003)]["applies"] and by[("F.01", 0.003)]["said"] and by[("F.02", 0.002)]["applies"]
        for ident in ("F.01", "F.02", "F.03", "F.04"):
            for p in (0.0015, 0.001):
                s = by[(ident, p)]
                assert not s["applies"] and not s["said"] and s["text"] is None and s["not_said"]
                assert s["why"].startswith("NOT SAID: after exit 10")
        assert "in progress" in by[("F.03", 0.0015)]["why"]
        assert res["per_p"]["0.0015"]["sentences_may_be_said"] is False and res["per_p"]["0.003"]["sentences_may_be_said"] is True
        assert res["per_p"]["0.0015"]["both"]["shots"] == 100000              # its counts are reported; no sentence
        f05 = by[("F.05", None)]
        assert not f05["applies"] and f05["not_said"] and f05["why"].startswith("NOT SAID: F.05 speaks of all the values of p")
        with open(os.path.join(folder, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            text = f.read()
        for word in ("THE SESSION DID NOT END BY ITSELF", "cause of the stop : the notebook killed from outside",
                     "EXIT 10, THE CAUSE: the notebook killed from outside -- one of the three causes after which a "
                     "finished p keeps its sentences.  The sentences are said for p = 0.003, 0.002 (complete or cut); "
                     "NO sentence for p = 0.001, 0.0015.  Nothing is resumed or repeated.",
                     "F.01 p = 0.003  applies:", "F.03 p = 0.0015  NOT SAID: after exit 10",
                     "NO SENTENCE IS SAID FOR THIS p: after exit 10", "F.05  NOT SAID: F.05 speaks of all the values of p"):
            assert word in text, "the summary after exit 10 lacks %r" % (word,)
        assert "INFORMATION ONLY" not in text and "F.03 p = 0.0015  applies" not in text
        assert "NO SENTENCE IS SAID FOR ANY p" not in text and "program's process" not in text
        assert res["stop_kind"] == C.STOP_KILLED
        assert res["exit_10_is_of_the_kind_that_keeps_the_sentences_of_a_finished_p"] is True

        def none_for_any_p(res, text, cause):
            """After exit 10 by a cause that is not one of the plan's three: as after exit 15."""
            assert res["exit_code"] == 10 and res["stop_kind"] == cause, (res["exit_code"], res["stop_kind"], cause)
            assert res["exit_10_is_of_the_kind_that_keeps_the_sentences_of_a_finished_p"] is False
            assert res["p_whose_sentences_may_be_said"] == [] and len(res["p_without_sentences"]) == 4
            assert len(res["sentences"]) == 17 and not any(s["applies"] or s["said"] or s["text"] for s in res["sentences"])
            assert all(s["why"].startswith("NOT SAID:") for s in res["sentences"])
            assert all(not per["sentences_may_be_said"] for per in res["per_p"].values())
            assert res["per_p"]["0.003"]["both"]["counts"]["pipeline_wrong_only"] == 1099      # the counts stay reported
            for word in ("EXIT 10, THE CAUSE: %s -- NOT one of the three causes after which a finished p keeps its "
                         "sentences" % (cause,), "NO SENTENCE IS SAID FOR ANY p, exactly as after exit 15.",
                         "cause of the stop : %s" % (cause,),
                         "F.01 p = 0.003  NOT SAID: after exit 10 by %s no sentence is said for any p, as after exit 15"
                         % (cause,), "NO SENTENCE IS SAID FOR THIS p: after exit 10 by"):
                assert word in text, "the summary after exit 10 by %s lacks %r" % (cause, word)
            assert "  applies:" not in text and "the sentences are said for p" not in text.lower()

        def read_both():
            with open(os.path.join(folder, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
                return _strict_json(os.path.join(folder, C.RESULTS_NAME)), f.read()

        # THE SAME CHECKPOINT ('running'), and how the program's process ended as the run script saw it: the step's
        # limit or a kill (124, 137) is a kill from outside; a process that ended by itself (a crash, 139; an
        # error, 1; even one of the plan's codes, 10, without having closed its checkpoint) is an unexpected error
        for rc in (124, 137, "137", 143):
            assert SUM.summarize(folder, process_exit_code=rc) == 10
            res, text = read_both()
            assert res["stop_kind"] == C.STOP_KILLED and res["p_whose_sentences_may_be_said"] == ["0.003", "0.002"]
            assert "program's process : ended with exit code %s" % (rc,) in text
        for rc in (139, 1, 10, 0):
            assert SUM.summarize(folder, process_exit_code=rc) == 10
            res, text = read_both()
            none_for_any_p(res, text, C.STOP_DIED)
            assert "THE SESSION DID NOT END BY ITSELF" in text
        assert M.main(["summarize", "--out", folder, "--measure-rc", "139"]) == 10       # as the run script calls it
        none_for_any_p(*(read_both() + (C.STOP_DIED,)))
        assert M.main(["summarize", "--out", folder, "--measure-rc", "124"]) == 10
        assert read_both()[0]["p_whose_sentences_may_be_said"] == ["0.003", "0.002"]
        assert M.main(["summarize", "--out", folder]) == 10
        assert read_both()[0]["stop_kind"] == C.STOP_KILLED
        # a summary made LATER BY HAND from what the session left says the same: the run script wrote how the step
        # of the measurement ended into steps.tsv (a notebook killed from outside leaves no such row)
        steps_file = os.path.join(folder, SUM.STEPS_NAME)
        C.write_text(steps_file, "00_weights_fast\t0\t3\n01_selfcheck_f\t0\t200\n")
        assert SUM.summarize(folder) == 10 and read_both()[0]["stop_kind"] == C.STOP_KILLED
        C.write_text(steps_file, "00_weights_fast\t0\t3\n02_measure\t139\t4000\n")
        assert M.main(["summarize", "--out", folder]) == 10
        none_for_any_p(*(read_both() + (C.STOP_DIED,)))
        assert SUM.summarize(folder, steps_tsv=steps_file) == 10
        none_for_any_p(*(read_both() + (C.STOP_DIED,)))
        assert SUM.summarize(folder, process_exit_code=137) == 10                   # what the script passes comes first
        assert read_both()[0]["stop_kind"] == C.STOP_KILLED
        C.write_text(steps_file, "02_measure\t124\t30000\n")
        assert SUM.summarize(folder) == 10 and read_both()[0]["p_whose_sentences_may_be_said"] == ["0.003", "0.002"]
        os.remove(steps_file)
        if os.path.isfile(os.path.join(ROOT, "vm", "run_measure_f.sh")):           # the names are the script's
            with open(os.path.join(ROOT, "vm", "run_measure_f.sh"), "r", encoding="utf-8") as f:
                script = f.read()
            assert "run_step %s " % (SUM.MEASURE_STEP,) in script and '>> "${OUT}/%s"' % (SUM.STEPS_NAME,) in script
        # a record of a disagreement of the screen next to a checkpoint that was not closed: the record decides, 15
        C.write_json_strict(os.path.join(folder, C.DISAGREES_NAME), {"message": M.SCREEN_STOP})
        assert SUM.summarize(folder, process_exit_code=137) == 15
        res, text = read_both()
        assert res["exit_code"] == 15 and res["p_whose_sentences_may_be_said"] == [] and res["stop_kind"] == C.STOP_SCREEN
        assert not any(s["applies"] for s in res["sentences"]) and "EXIT 15: NO SENTENCE IS SAID FOR ANY p." in text
        assert "the checkpoint does not say 15 (it says None)" in text and "  applies:" not in text
        os.remove(os.path.join(folder, C.DISAGREES_NAME))
        # THE SESSION ENDED BY ITSELF WITH EXIT 10: the cause is in the checkpoint ('stop' -> 'kind', and the text of
        # the reason).  The cap of double-precision passes and a signal: a finished p keeps its sentences
        ck["state"], ck["exit_code"] = "stopped", 10
        ck["ps"]["3"]["status"] = "stopped"
        cap_text = "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED: 400000 of 400000.  PLAN_MEDIDA_F.md section 3: the session stops and says so"
        sig_text = "stopped by signal 15 (the time limit of the step, or a kill from outside)"
        for stop, cause in (({"exit_code": 10, "reason": cap_text, "kind": C.STOP_CAP_F64}, C.STOP_CAP_F64),
                            ({"exit_code": 10, "reason": sig_text, "kind": C.STOP_SIGNAL}, C.STOP_SIGNAL),
                            ({"exit_code": 10, "reason": cap_text}, C.STOP_CAP_F64),         # no kind: by the reason
                            ({"exit_code": 10, "reason": sig_text}, C.STOP_SIGNAL)):
            ck["stop"] = stop
            C.write_json_strict(path, C.json_safe(ck))
            assert SUM.summarize(folder, process_exit_code=10) == 10
            res, text = read_both()
            assert res["session_ended_by_itself"] and res["stop_kind"] == cause
            assert res["exit_10_is_of_the_kind_that_keeps_the_sentences_of_a_finished_p"] is True
            assert res["p_whose_sentences_may_be_said"] == ["0.003", "0.002"]
            assert sorted(res["p_without_sentences"]) == ["0.001", "0.0015"]
            for word in ("EXIT 10, THE CAUSE: %s -- one of the three causes after which a finished p keeps its sentences."
                         % (cause,), "The sentences are said for p = 0.003, 0.002 (complete or cut); NO sentence for "
                         "p = 0.001, 0.0015.", "F.01 p = 0.003  applies:", "F.02 p = 0.002  applies:",
                         "F.03 p = 0.0015  NOT SAID: after exit 10 the p that was in progress has no sentence"):
                assert word in text, "the summary after exit 10 by %s lacks %r" % (cause, word)
            assert "NO SENTENCE IS SAID FOR ANY p" not in text
        # A DEFECT OR AN UNEXPECTED ERROR IS EXIT 10 TOO (reports/44, N1): NO sentence for ANY p, as after exit 15 --
        # with the kind in the checkpoint, without it (by the start of the reason), with no record of the stop at
        # all, and when the two contradict each other
        defect = "DEFECT: the rows of the two evaluations do not correspond"
        error = "ERROR:\nTraceback (most recent call last):\n  ...\nZeroDivisionError: division by zero"
        for stop, cause in (({"exit_code": 10, "reason": defect, "kind": C.STOP_DEFECT}, C.STOP_DEFECT),
                            ({"exit_code": 10, "reason": defect}, C.STOP_DEFECT),
                            ({"exit_code": 10, "reason": error, "kind": C.STOP_ERROR}, C.STOP_ERROR),
                            ({"exit_code": 10, "reason": error}, C.STOP_ERROR),
                            ({"exit_code": 10, "reason": defect, "kind": C.STOP_SIGNAL}, C.STOP_DEFECT),
                            ({"exit_code": 10, "reason": sig_text, "kind": C.STOP_DEFECT}, C.STOP_DEFECT),
                            ({"exit_code": 10, "reason": "REFUSED: an earlier run", "kind": C.STOP_REFUSED}, C.STOP_REFUSED),
                            ({"exit_code": 10, "reason": "THE CAP OF SCREENED SHOTS IS REACHED: x",
                              "kind": C.STOP_CAP_SCREENED}, C.STOP_CAP_SCREENED),
                            ({"exit_code": 10, "reason": "a text that nobody wrote"}, C.STOP_UNKNOWN),
                            ({"exit_code": 10, "reason": None}, C.STOP_UNKNOWN),
                            (None, C.STOP_UNKNOWN)):
            ck["stop"] = stop
            C.write_json_strict(path, C.json_safe(ck))
            assert SUM.summarize(folder) == 10
            res, text = read_both()
            assert res["session_ended_by_itself"]
            none_for_any_p(res, text, cause)
        # exit 10 with every p complete or cut (a signal after the last block): each keeps its sentences ...
        ck["ps"]["3"].update({"status": "cut", "cut_by": M.CUT_BY_LIMIT})
        ck["ps"]["4"].update({"status": "cut", "cut_by": M.CUT_BY_STEP_END})
        ck["stop"] = {"exit_code": 10, "reason": sig_text, "kind": C.STOP_SIGNAL}
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder) == 10
        res = _strict_json(os.path.join(folder, C.RESULTS_NAME))
        assert res["p_whose_sentences_may_be_said"] == res["p_in_the_plans_order"] and res["p_without_sentences"] == {}
        by = dict(((s["id"], s["p"]), s) for s in res["sentences"])
        assert by[("F.03", 0.0015)]["applies"] and by[("F.04", 0.0015)]["applies"] and by[("F.04", 0.001)]["applies"]
        assert "the end of the session's step" in by[("F.04", 0.001)]["text"]
        # ... and after a defect none of them does, although every p is complete or cut
        ck["stop"] = {"exit_code": 10, "reason": defect, "kind": C.STOP_DEFECT}
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder) == 10
        none_for_any_p(*(read_both() + (C.STOP_DEFECT,)))
        # exit 0 and 14 have no cause of a stop, and nothing of the above touches them
        ck["state"], ck["exit_code"], ck["stop"] = "finished", 14, None
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder, process_exit_code=14) == 14
        res, text = read_both()
        assert res["stop_kind"] is None and res["exit_10_is_of_the_kind_that_keeps_the_sentences_of_a_finished_p"] is None
        assert res["p_whose_sentences_may_be_said"] == res["p_in_the_plans_order"] and "cause of the stop" not in text
        assert "EXIT 10" not in text and "NO SENTENCE IS SAID" not in text
        ck["state"], ck["exit_code"] = "stopped", 10
        # the screen disagreed: exit 15 -- NO sentence for ANY p, whatever its status
        ck["state"], ck["exit_code"] = "stopped", 15
        ck["stop"] = {"exit_code": 15, "reason": M.SCREEN_STOP}
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder) == 15
        res = _strict_json(os.path.join(folder, C.RESULTS_NAME))
        assert res["p_whose_sentences_may_be_said"] == [] and len(res["p_without_sentences"]) == 4
        assert len(res["sentences"]) == 17 and not any(s["applies"] or s["said"] or s["text"] for s in res["sentences"])
        assert all(s["why"].startswith("NOT SAID:") for s in res["sentences"])
        assert res["per_p"]["0.003"]["both"]["counts"]["pipeline_wrong_only"] == 1099      # the counts stay reported
        with open(os.path.join(folder, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            text = f.read()
        assert "EXIT 15: NO SENTENCE IS SAID FOR ANY p." in text and "  applies:" not in text
        assert "F.01 p = 0.003  NOT SAID: after exit 15 (the screen disagrees with my copy) no sentence is said for any p" in text
        # stop rule 2: nothing was sampled, nothing is said
        ck["state"], ck["exit_code"], ck["stop"] = "stopped", 11, {"exit_code": 11, "reason": "rule 2"}
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder) == 11
        assert _strict_json(os.path.join(folder, C.RESULTS_NAME))["p_whose_sentences_may_be_said"] == []
        ck["state"], ck["exit_code"], ck["stop"] = "stopped", 15, {"exit_code": 15, "reason": M.SCREEN_STOP}
        # a checkpoint whose counts do not add up: no result is made of it
        ck["ps"]["1"]["blocks"][0]["counts"]["both_right"] += 1
        C.write_json_strict(path, C.json_safe(ck))
        assert SUM.summarize(folder) == 10
        with open(os.path.join(folder, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            assert "COULD NOT BE MADE" in f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write("{ broken")
        assert SUM.exit_code_of(path) == 10
        # json_safe: what strict JSON cannot hold becomes text
        safe = C.json_safe({"a": float("nan"), "b": [float("inf"), 1.5, (1, 2)], 3: None})
        assert safe == {"a": "nan", "b": ["inf", 1.5, [1, 2]], "3": None}
        assert M.main(["plan-pin"]) == 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_pure_the_run_script_and_the_notebooks():
    sh = os.path.join(ROOT, "vm", "run_measure_f.sh")
    assert os.path.isfile(sh), "vm/run_measure_f.sh is missing"
    with open(sh, "r", encoding="utf-8") as f:
        text = f.read()
    assert "\r" not in text, "vm/run_measure_f.sh has Windows line ends: bash would refuse it"
    for word in ('"${SRC}/f_measure.py" plan-pin', 'PLAN_FILE="${AUDIT_DIR}/PLAN_MEDIDA_F.md"', C.FAST_SHA256, C.FAST_NAME,
                 'FAST_SIZE="%d"' % (C.FAST_SIZE,), "rules_gate.py", 'export CUBLAS_WORKSPACE_CONFIG=":4096:8"',
                 "MIN_GPU_CAPABILITY_MAJOR=7", "MIN_GPU_CAPABILITY_MINOR=5", "tests/test_measure_f.py", "summarize",
                 "--deadline-epoch", "SESSION_CAP_MIN", "stop_session 15", "stop_session 11", "exit 14",
                 '--step-end-epoch "${STEP_END}"', "STEP_END=$(( $(date +%s) + 60 * L_MEASURE ))",
                 # reports/44, N3: the end of the step that the program is told is never later than the real limit
                 "CAP_END=$(( T_SESSION + 60 * ( SESSION_CAP_MIN - LIMIT_SUMMARY ) ))",
                 'if [ "${CAP_END}" -lt "${STEP_END}" ]; then\n  STEP_END="${CAP_END}"\nfi',
                 "budget=$(( $(remaining_min) - LIMIT_SUMMARY ))",
                 "remaining_min() { echo $(( SESSION_CAP_MIN - ( $(date +%s) - T_SESSION ) / 60 )); }",
                 # reports/44, N1: the two kinds of exit 10, and how the program's process ended
                 'rc_args=(--measure-rc "${MEASURE_RC}")', '${rc_args[@]+"${rc_args[@]}"}',
                 "after exit 10 by any other cause (a defect, an unexpected error) no sentence is said for any p",
                 "'EXIT 10, THE CAUSE'",
                 "after exit 15 no sentence is said for any p", "keeps its sentences"):
        assert word in text, "vm/run_measure_f.sh lacks %r" % (word,)
    assert "information only" not in text
    assert "the real limit fires a moment later, never sooner" not in text
    # THE RESERVE IS 120 s IN EVERY CASE (reports/44, N3).  The arithmetic of the script, redone here with made-up
    # clocks (the lines asserted above are the ones copied): STEP_END is computed at the second 'now1'; run_step
    # reads the clock again at 'now2' >= now1 and starts the program then or later, under the limit
    # min(L_MEASURE, minutes left by the session cap).  Whatever minute boundary falls between the two readings,
    # the limit never fires before STEP_END.
    cap_min, summary_min, limit_measure = 540, 5, 500

    def at_now1(t_session, now1):
        budget = cap_min - (now1 - t_session) // 60 - summary_min
        l_measure = min(limit_measure, max(budget, 1))
        first_version = now1 + 60 * l_measure
        return l_measure, first_version, min(first_version, t_session + 60 * (cap_min - summary_min))

    def real_limit(t_session, now2, l_measure):
        budget = cap_min - (now2 - t_session) // 60 - summary_min
        if budget < 1:
            return None                                          # run_step skips the step: nothing runs
        return now2 + 60 * max(1, min(l_measure, budget))

    t_session, worst_before, worst_now, tried = 1795700000, 0, None, 0
    for minutes in list(range(0, 50)) + [120, 300, 480, 533, 534]:
        for second in (0, 1, 30, 58, 59):
            now1 = t_session + 60 * minutes + second
            l_measure, first_version, step_end = at_now1(t_session, now1)
            for delay in (0, 1, 2, 3, 30, 59, 60, 61, 119, 120, 121, 600):
                real = real_limit(t_session, now1 + delay, l_measure)
                if real is None:
                    continue
                tried += 1
                assert step_end <= real, (minutes, second, delay, step_end, real)
                worst_now = (real - step_end) if worst_now is None else min(worst_now, real - step_end)
                worst_before = max(worst_before, first_version - real)
    assert tried > 2000 and worst_now == 0                      # tight: never later, and not earlier than needed
    assert worst_before >= 59                                   # the first version: the limit up to a minute EARLIER
    # the case of the review: the session cap binds the step (more than 35 min before it) and a minute boundary
    # falls between the two readings of the clock -- before, the limit fired 59 s before STEP_END
    now1 = t_session + 60 * 36 + 59
    l_measure, first_version, step_end = at_now1(t_session, now1)
    assert l_measure == 499 and first_version - real_limit(t_session, now1 + 1, l_measure) == 59
    assert step_end == real_limit(t_session, now1 + 1, l_measure) == t_session + 60 * 535
    # and when the cap does not bind (the step starts within 35 min) nothing changes: STEP_END is 500 min from now
    l_measure, first_version, step_end = at_now1(t_session, t_session + 60 * 20 + 59)
    assert l_measure == 500 and step_end == first_version == t_session + 60 * 20 + 59 + 60 * 500
    assert C.PLAN_F_SHA256 not in text, "the run script repeats the plan's SHA-256 (it reads it from f_core.py)"
    kag = os.path.dirname(ROOT)
    nb, sc = os.path.join(kag, "notebook_f"), os.path.join(kag, "notebook_f_selfcheck")
    if not (os.path.isdir(nb) and os.path.isdir(sc)):
        print("INFO the notebook folders are not next to the code here (Kaggle): their text is checked on the laptop")
        return
    with open(os.path.join(nb, "kernel-metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["id"] == "KAGGLE_ACCOUNT/ideaa-measure-f" and meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["enable_internet"] is True and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == ["KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights", "KAGGLE_ACCOUNT/ideaa-decoder-audit-code"]
    assert os.path.isfile(os.path.join(nb, meta["code_file"]))
    with open(os.path.join(sc, "kernel-metadata.json"), "r", encoding="utf-8") as f:
        meta2 = json.load(f)
    assert meta2["id"] == "KAGGLE_ACCOUNT/ideaa-f-selfcheck" and meta2["is_private"] is True and meta2["enable_gpu"] is False
    assert meta2["dataset_sources"] == meta["dataset_sources"] and os.path.isfile(os.path.join(sc, meta2["code_file"]))
    for folder, m in ((nb, meta), (sc, meta2)):
        with open(os.path.join(folder, m["code_file"]), "r", encoding="utf-8") as f:
            src = f.read()
        compile(src, m["code_file"], "exec")
        assert "run_measure_f.sh" in src and "test_measure_f.py" in src
        for word in ("api-key", "KAGGLE_KEY", "token =", "password", "rule3_ledger", "Ising-Decoding", "reference_dump"):
            assert word not in src, "%s names %r" % (m["code_file"], word)


# ----------------------------------------------------------------------------
# REAL tests: numpy, stim, pymatching, torch (Kaggle); seeded random networks, never the released weights
# ----------------------------------------------------------------------------

SMALL_NET = {"kind": "random", "seed": 20261125, "shapes": [4, 12, 12, 4]}
FAST_LIKE_NET = {"kind": "random", "seed": 20261125}           # the channels of the Fast model: 4, 128, 128, 128, 4
_REAL = {}


def _real():
    """The numerical modules (f_measure.heavy): a missing library is an error, not a skip."""
    if not _REAL:
        g = M.heavy()
        _REAL.update({"np": g["np"], "stim": g["stim"], "pymatching": g["pymatching"], "screen_torch": g["screen_torch"],
                      "circuit": g["circuit"], "encode": g["encode"], "model": g["model"], "pipeline": g["pipeline"],
                      "f_reeval": g["f_reeval"]})
    return _REAL


def _cfg(folder, **kw):
    # two blocks of 400 shots per basis and p; sub-batches of 160, 160 and 80 shots (the first two are split over two
    # threads for pipeline.postprocess, the last one is not); every run of these tests screens with the same shapes.
    # THE SEEDS ARE THE SELF-CHECKS' OWN (reports/44, m3; plan section 6, fact (b)): no block and no port check of a
    # self-check can coincide with one of the measurement, and f_measure refuses a random network with the plan's.
    args = {"out": folder, "net_spec": dict(SMALL_NET), "device": "cpu", "check_plan": False,
            "table": [[1, 0.003, 800, 60], [2, 0.002, 800, 60]], "block_shots": 400, "port_check_shots": 20,
            "sub_batch": 160, "post_threads": 2, "f64_workers": 0, "trace": True, "cap_screened": 60000000,
            "seed_base": C.SELFCHECK_SEED_BASE, "port_check_seed_base": C.SELFCHECK_PORT_CHECK_SEED_BASE}
    args.update(kw)
    return M.make_config(**args)


def _seed(k, b, i):
    """The seed of a block of the SELF-CHECKS (never a block of the measurement)."""
    return C.block_seed(k, b, i, C.SELFCHECK_SEED_BASE)


def _blocks_of(ck):
    return [b for key in ck["order_of_ps"] for b in ck["ps"][key]["blocks"]]


def _check_a_finished_run(folder, cfg, code_want):
    """What every run must leave: the checkpoint, the ledger, the summary; the four counts add up everywhere."""
    ck = _strict_json(os.path.join(folder, C.CHECKPOINT_NAME))
    led = _strict_json(os.path.join(folder, C.LEDGER_NAME))
    assert ck["exit_code"] == code_want, (ck["exit_code"], ck.get("stop"))
    assert "seed_base" in ck["differences_from_plan"] and "port_check_seed_base" in ck["differences_from_plan"]
    lo, hi = C.measurement_seed_range()
    n_re = 0
    for b in _blocks_of(ck):
        assert sum(b["counts"].values()) == b["shots"] == sum(b["counts_by_the_screen"].values()) == cfg["block_shots"]
        assert b["seed"] == _seed(b["order"], b["basis_index"], b["block"]) and len(b["shots_sha256"]) == 64
        assert not (lo <= b["seed"] <= hi), "a self-check drew a block of the measurement (seed %d)" % (b["seed"],)
        scr = b["counts_by_the_screen"]
        assert b["reevaluated"]["discordant"] == scr["pipeline_wrong_only"] + scr["matcher_wrong_only"]
        assert b["changed"]["discordant"] <= b["reevaluated"]["discordant"] and b["changed"]["sample"] <= b["reevaluated"]["sample"]
        assert b["in_margin_concordant"] <= b["screen_in_margin_shots"] <= b["shots"]
        n_re += b["reevaluated"]["discordant"] + b["reevaluated"]["sample"]
    rest = sum(int((ck["ps"][k].get("rest") or {}).get("reevaluated", 0)) for k in ck["order_of_ps"])
    assert led["totals"]["double_precision_passes_of_the_measurement"] == n_re + rest
    for key in ck["order_of_ps"]:
        made = dict((bb, sum(b["shots"] for b in ck["ps"][key]["blocks"] if b["basis"] == bb)) for bb in C.BASES)
        assert made == ck["ps"][key]["shots_made"]
        for bb in C.BASES:                                   # the ledger counts every block that was started
            assert led["screened"][key][bb] >= made[bb]
    assert SUM.summarize(folder, status="self-check") == code_want
    res = _strict_json(os.path.join(folder, C.RESULTS_NAME))
    for per in res["per_p"].values():
        for which in ("both", "X", "Z"):
            assert sum(per[which]["counts"].values()) == per[which]["shots"]
            json.dumps(per[which]["statistics"], allow_nan=False)
    assert len(res["sentences"]) == 4 * len(ck["order_of_ps"]) + 1
    return ck, led, res


def test_real_the_pins_of_the_earlier_sessions():
    r = _real()
    import s5b_core
    assert s5b_core.MARGIN_FAST == C.MARGIN_FAST                        # the margin of rule 1b of the Fast model
    st = r["screen_torch"]
    assert (st.DELTA_NEAR_LIMIT, st.DELTA_ALL_LIMIT, st.NEAR_THRESHOLD) == (C.DELTA_NEAR_LIMIT, C.DELTA_ALL_LIMIT, C.NEAR_THRESHOLD)
    assert r["encode"].DECISIONS_PER_SHOT[(9, 9)] == 2097
    v = M.versions()
    print("INFO versions: stim %s, pymatching %s, numpy %s, torch %s" % (v["stim"], v["pymatching"], v["numpy"], v["torch"]))
    assert v["stim"] == C.STIM_VERSION and v["pymatching"] == C.PYMATCHING_VERSION, \
        "the plan fixes Stim %s and PyMatching %s" % (C.STIM_VERSION, C.PYMATCHING_VERSION)
    np = r["np"]
    m32 = M.margin_as_float32(C.MARGIN_FAST)
    vals = [m32]
    for _ in range(4):
        vals.append(np.nextafter(vals[-1], np.float32(np.inf)))
    lo = m32
    for _ in range(4):
        lo = np.nextafter(lo, np.float32(-np.inf))
        vals.append(lo)
    a = np.concatenate([np.array(vals, dtype=np.float32),
                        np.random.default_rng(5).uniform(0.0, 0.03, size=20000).astype(np.float32)])
    assert a.dtype == np.float32 and np.array_equal(a.astype(np.float64) <= C.MARGIN_FAST, a <= m32)
    assert bool((a <= m32).any()) and bool((a > m32).any())
    path = os.environ.get("IDEA_A_FAST_WEIGHTS")
    if path and os.path.isfile(path):
        real = r["model"].load_net(path, require_release_shape=True, expect_sha256=C.FAST_SHA256)
        assert len(real.layers) == 4 and real.sha256 == C.FAST_SHA256 and os.path.getsize(path) == C.FAST_SIZE
        assert tuple([real.layers[0].in_ch] + [l.out_ch for l in real.layers]) == r["f_reeval"].FAST_SHAPES
        print("INFO the released Fast weight file: 4 convolutions, channels 4-128-128-128-4, SHA-256 as pinned; NO "
              "forward pass was made with it")
    else:
        print("INFO the released Fast weight file is not given (IDEA_A_FAST_WEIGHTS): its structure is checked by the run script")
    net = r["f_reeval"].build_net(FAST_LIKE_NET)
    assert tuple([net.layers[0].in_ch] + [l.out_ch for l in net.layers]) == r["f_reeval"].FAST_SHAPES and net.is_fp16_exact()
    assert net.sha256 != C.FAST_SHA256 and r["f_reeval"].build_net(FAST_LIKE_NET).layers[1].W.tobytes() == net.layers[1].W.tobytes()


def test_real_the_same_seed_gives_the_same_shots():
    r = _real()
    np = r["np"]
    for b, basis in enumerate(C.BASES):
        circ = r["circuit"].build_circuit(9, 9, basis, p=0.003)
        seed = _seed(1, b, 0)                                # a seed of the self-checks: never a block of the measurement
        d1, o1 = M.sample_block(circ, seed, 3000)
        d2, o2 = M.sample_block(circ, seed, 3000)
        assert d1.shape == (3000, 720) and o1.shape == (3000,) and d1.dtype == np.uint8 and o1.dtype == np.uint8
        assert set(np.unique(d1).tolist()) <= {0, 1} and set(np.unique(o1).tolist()) <= {0, 1}
        assert np.array_equal(d1, d2) and np.array_equal(o1, o2) and M.shots_sha256(d1, o1) == M.shots_sha256(d2, o2)
        d3, o3 = M.sample_block(circ, _seed(1, b, 1), 3000)
        assert not np.array_equal(d1, d3) and M.shots_sha256(d1, o1) != M.shots_sha256(d3, o3)
        again = r["circuit"].build_circuit(9, 9, basis, p=0.003)         # the circuit built again: the same shots
        d4, o4 = M.sample_block(again, seed, 3000)
        assert np.array_equal(d1, d4) and np.array_equal(o1, o4)
        assert 1.0 < float(d1.sum(axis=1).mean()) < 200.0
        flipped = d1.copy()
        flipped[0, 0] ^= 1
        assert M.shots_sha256(flipped, o1) != M.shots_sha256(d1, o1)


def test_real_every_shot_as_pipeline_run_pipeline_in_double_precision():
    """Plan section 5: 'the pipeline's prediction of a shot equals that of pipeline.run_pipeline in double precision
    on a sample'.  A whole block per basis at p = 0.003, d = 9, through the measurement's own code with a random
    network OF THE FAST ARCHITECTURE and the screen on the processor; every shot is then decoded again by
    pipeline.run_pipeline(mode='f64').  Also: the throughput on this machine, for information."""
    r = _real()
    np, pipeline = r["np"], r["pipeline"]
    folder = _tmp()
    try:
        shots = 192
        cfg = _cfg(folder, net_spec=dict(FAST_LIKE_NET), table=[[1, 0.003, shots, 60]], block_shots=shots,
                   port_check_shots=4, sub_batch=64, sample_all_below=10 ** 9)
        keep = {}
        t0 = time.time()
        code = M.run_measure(cfg, keep)
        seconds = time.time() - t0
        m = keep["measurement"]
        ck, _led, _res = _check_a_finished_run(folder, cfg, C.EXIT_OK)
        assert code == C.EXIT_OK and ck["ps"]["1"]["status"] == "complete" and len(ck["ps"]["1"]["blocks"]) == 2
        net = r["f_reeval"].build_net(FAST_LIKE_NET)
        n_margin = n_changed = 0
        for b, basis in enumerate(C.BASES):
            circ = r["circuit"].build_circuit(9, 9, basis, p=0.003)
            matcher, _dem = pipeline.build_matcher(circ)
            dets, obs = M.sample_block(circ, _seed(1, b, 0), shots)
            ref = pipeline.run_pipeline(net, matcher, dets, 9, 9, basis, mode="f64")
            base = pipeline.pm_decode(matcher, dets)
            tr = sorted([t for t in m.trace if t["what"] == "screened" and t["basis"] == basis], key=lambda t: t["s"])
            p32 = np.concatenate([t["p32"] for t in tr])
            m_pred = np.concatenate([t["m"] for t in tr])
            inm = np.concatenate([t["inm"] for t in tr])
            assert np.array_equal(np.concatenate([t["obs"] for t in tr]), obs), "the shots are not those of the seed"
            assert np.array_equal(m_pred, base), "PyMatching alone: the measurement and pipeline.pm_decode differ"
            # the screen: equal to double precision on every shot without a screen decision inside the margin
            differ = p32 != ref["final"]
            assert not bool((differ & ~inm).any()), "a shot outside the margin has another prediction in double precision"
            # the shots that went to double precision: the measurement's double-precision prediction is run_pipeline's
            p64 = p32.copy()
            for t in m.trace:
                if t["basis"] != basis or t["what"] not in ("reevaluated", "rest"):
                    continue
                pw64 = (t["cat64"] % 2).astype(np.uint8)
                p64[t["j"]] = obs[t["j"]] ^ pw64
                assert np.array_equal((t["cat32"] % 2).astype(np.uint8), (p32[t["j"]] != obs[t["j"]]).astype(np.uint8))
            # with sample_all_below huge, EVERY shot inside the margin or discordant was re-evaluated
            assert np.array_equal(p64, ref["final"]), "a prediction of the measurement is not pipeline.run_pipeline's"
            pw, mw = ref["final"] != obs, base != obs
            rec = [x for x in ck["ps"]["1"]["blocks"] if x["basis"] == basis][0]
            scr = np.bincount((p32 != obs).astype(np.int64) + 2 * mw.astype(np.int64), minlength=4).tolist()
            assert C.counts_vec(rec["counts_by_the_screen"]) == scr
            # the block's counts: double precision on the shots that the SCREEN found discordant, the screen elsewhere
            disc32 = (p32 != obs) != mw
            want = np.bincount(np.where(disc32, pw, p32 != obs).astype(np.int64) + 2 * mw.astype(np.int64), minlength=4).tolist()
            assert C.counts_vec(rec["counts"]) == want and sum(want) == shots
            assert rec["screen_in_margin_shots"] == int(inm.sum()) and rec["in_margin_concordant"] == int((inm & ~disc32).sum())
            samp = [j for j in np.flatnonzero(inm & ~disc32).tolist() if C.in_sample(1, b, 0, j)]
            assert rec["reevaluated"] == {"discordant": int(disc32.sum()), "sample": len(samp)}
            n_margin += int(inm.sum())
            n_changed += int(differ.sum())
        thr = ck["throughput"]["shots_per_second"]
        per_pass = (ck.get("port_check") or {}).get("seconds_per_double_precision_pass")
        print("INFO %d shots per basis at d = 9, p = 0.003, random network of the Fast architecture: every prediction equals "
              "pipeline.run_pipeline in double precision; %d shots had a screen decision inside the margin, %d of them "
              "another prediction in double precision" % (shots, n_margin, n_changed))
        print("INFO throughput on this machine (screen on %s, FOR INFORMATION): %.1f shots per second while screening; "
              "double precision %.3f s per pass; the whole small run %.0f s"
              % (ck["screen"]["device"], thr, per_pass if per_pass is not None else float("nan"), seconds))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_real_a_small_run_end_to_end_and_both_ways_of_running_double_precision():
    r = _real()
    np = r["np"]
    f1, f2, f3 = _tmp(), _tmp(), _tmp()
    try:
        # (1) the double-precision passes in a separate process; "fewer than 20,000": all of them
        cfg1 = _cfg(f1, f64_workers=1, f64_threads=1, sample_all_below=10 ** 9)
        keep1 = {}
        assert M.run_measure(cfg1, keep1) == C.EXIT_OK
        ck1, led1, res1 = _check_a_finished_run(f1, cfg1, C.EXIT_OK)
        info = ck1["double_precision"]
        print("INFO double precision ran in: %s (asked: a separate process)%s"
              % (info["mode"], "" if not info["fallback"] else "; FALLBACK: %s" % (info["fallback"],)))
        assert info["mode"] == "worker" and not info["fallback"], "the separate process of double precision did not work"
        assert ck1["numbers_as_planned"] is False and "block_shots" in ck1["differences_from_plan"]
        assert any("NOT THE FAST MODEL" in f for f in ck1["flags"])
        assert ck1["rule2"]["fires"] is False and ck1["port_check"]["passed"] and ck1["port_check"]["inputs"] == 2 * 2 * 20
        assert led1["apart"] == {"rule2_screen": 2, "rule2_f64": 2, "port_check_screen": 80, "port_check_f64": 80}
        assert led1["screened"] == {"1": {"X": 800, "Z": 800}, "2": {"X": 800, "Z": 800}}
        for key in ("1", "2"):
            ps = ck1["ps"][key]
            assert ps["status"] == "complete" and ps["cut_by"] is None and ps["shots_made"] == {"X": 800, "Z": 800}
            assert [(b["basis"], b["block"]) for b in ps["blocks"]] == [("X", 0), ("Z", 0), ("X", 1), ("Z", 1)]
            assert [b["seed"] for b in ps["blocks"]] == [_seed(int(key), bb, i) for i in (0, 1) for bb in (0, 1)]
            assert ps["rest"]["needed"] and "all of them" in ps["sample_rule"]
            sm = res1["per_p"][C.pk(ps["p"])]["sample"]
            assert sm["not_reevaluated"] == 0 and sm["reevaluated"] == sm["concordant_shots_with_a_screen_decision_inside_the_margin"]
            assert ps["in_margin_concordant_screened"] == sum(b["in_margin_concordant"] for b in ps["blocks"])
            assert len(set(ps["circuit_sha256"].values())) == 2
        n_in = sum(b["in_margin_concordant"] for b in _blocks_of(ck1))
        print("INFO small random network: %d of %d shots have a screen decision inside the margin and are concordant; %d "
              "discordant; %d outcomes changed in double precision"
              % (n_in, 3200, sum(b["reevaluated"]["discordant"] for b in _blocks_of(ck1)),
                 sum(b["changed"]["discordant"] + b["changed"]["sample"] for b in _blocks_of(ck1))
                 + sum(ck1["ps"][k]["rest"]["changed"] for k in ("1", "2"))))
        # (2) the same run with the passes made in the calling process: the same blocks
        cfg2 = _cfg(f2, f64_workers=0, sample_all_below=10 ** 9)
        assert M.run_measure(cfg2, {}) == C.EXIT_OK
        ck2, led2, _res2 = _check_a_finished_run(f2, cfg2, C.EXIT_OK)
        assert ck2["double_precision"]["mode"] == "inline"
        same = ("order", "basis", "block", "seed", "shots", "shots_sha256", "zero_syndrome_shots")      # the shots
        assert [[b[k] for k in same] for b in _blocks_of(ck1)] == [[b[k] for k in same] for b in _blocks_of(ck2)]
        by_screen = ("counts_by_the_screen", "screen_in_margin_shots", "in_margin_concordant")
        # the screen is a float32 matrix product on this machine's processor: the same shapes give the same logits
        # in two runs on every machine seen so far, but nothing promises it to the last bit; if they differ here, the
        # comparison of the two ways of running double precision has nothing to stand on and is not made (said)
        reproducible = ([[b[k] for k in by_screen] for b in _blocks_of(ck1)]
                        == [[b[k] for k in by_screen] for b in _blocks_of(ck2)])
        if reproducible:
            keys = ("counts", "reevaluated", "changed")
            assert [[b[k] for k in keys] for b in _blocks_of(ck1)] == [[b[k] for k in keys] for b in _blocks_of(ck2)]
            assert led1["f64"] == led2["f64"] and led1["screened"] == led2["screened"]
            for key in ("1", "2"):
                assert ck1["ps"][key]["rest"]["by_basis"] == ck2["ps"][key]["rest"]["by_basis"]
            print("INFO the two ways of running the double-precision passes (a separate process, the calling process) "
                  "gave the same blocks, the same re-evaluated shots and the same changed outcomes")
        else:
            print("INFO THE SCREEN WAS NOT REPRODUCIBLE TO THE LAST BIT BETWEEN TWO RUNS ON THIS PROCESSOR: the two "
                  "ways of running double precision could not be compared block by block (each run was checked on "
                  "its own)")
        # (3) 20,000 or more inside the margin (here: 1 or more): the sample of 1 in 10 only, by the hash of the shot
        cfg3 = _cfg(f3, f64_workers=0, sample_all_below=1)
        keep3 = {}
        assert M.run_measure(cfg3, keep3) == C.EXIT_OK
        ck3, led3, res3 = _check_a_finished_run(f3, cfg3, C.EXIT_OK)
        tr = keep3["measurement"].trace
        assert not any(t["what"] == "rest" for t in tr)
        for key in ("1", "2"):
            ps = ck3["ps"][key]
            if ps["in_margin_concordant_screened"] >= 1:
                assert ps["rest"] == {"needed": False, "reevaluated": 0, "changed": 0, "moves": {}, "by_basis": {},
                                      "agreement_with_the_screen": []} and "1 in 10" in ps["sample_rule"]
            for rec in ps["blocks"]:
                scr = [t for t in tr if t["what"] == "screened" and t["k"] == int(key) and t["basis"] == rec["basis"]
                       and t["i"] == rec["block"]]
                scr.sort(key=lambda t: t["s"])
                assert [t["s"] for t in scr] == [0, 160, 320] and [len(t["p32"]) for t in scr] == [160, 160, 80]
                p32 = np.concatenate([t["p32"] for t in scr])
                mm = np.concatenate([t["m"] for t in scr])
                oo = np.concatenate([t["obs"] for t in scr])
                inm = np.concatenate([t["inm"] for t in scr])
                disc = (p32 != oo) != (mm != oo)
                want = sorted(np.flatnonzero(disc).tolist()
                              + [j for j in np.flatnonzero(inm & ~disc).tolist() if C.in_sample(int(key), rec["basis_index"], rec["block"], j)])
                got = [t for t in tr if t["what"] == "reevaluated" and t["k"] == int(key) and t["basis"] == rec["basis"]
                       and t["i"] == rec["block"]]
                assert (got[0]["j"].tolist() if got else []) == want
                assert rec["reevaluated"]["sample"] == len(want) - int(disc.sum())
        if reproducible and ([[b[k] for k in by_screen] for b in _blocks_of(ck3)]
                             == [[b[k] for k in by_screen] for b in _blocks_of(ck1)]):
            # the counts do not depend on which concordant shots are re-evaluated: they stay those of the screen
            assert [b["counts"] for b in _blocks_of(ck3)] == [b["counts"] for b in _blocks_of(ck1)]
            assert (led3["totals"]["double_precision_passes_of_the_measurement"]
                    <= led1["totals"]["double_precision_passes_of_the_measurement"])
        with open(os.path.join(f3, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            text = f.read()
        assert "numbers as planned: NO" in text and "F.05" in text and "exit code         : 0" in text
    finally:
        for f in (f1, f2, f3):
            shutil.rmtree(f, ignore_errors=True)


def test_real_the_separate_process_of_double_precision_and_its_fallback():
    r = _real()
    np, fr = r["np"], r["f_reeval"]
    net = fr.build_net(SMALL_NET)
    circ = r["circuit"].build_circuit(9, 9, "X", p=0.003)
    dets, _obs = M.sample_block(circ, _seed(9, 0, 7), 60)    # a seed of the self-checks
    want = fr.reevaluate(net, 9, 9, "X", dets)
    assert want["pre_L"].shape == (60,) and want["residual"].shape == (60, 720) and want["logits"].shape == (60, 2916)
    ref = r["pipeline"].run_network(net, dets, 9, 9, "X", mode="f64", keep_logits=60)
    assert np.array_equal(want["pre_L"], ref["pre_L"]) and np.array_equal(want["residual"], ref["residual"])
    empty = fr.reevaluate(net, 9, 9, "X", dets[:0])
    assert empty["pre_L"].shape == (0,) and empty["logits"].shape == (0, 2916)
    lines = []
    re = fr.Reevaluator(SMALL_NET, 9, 9, workers=1, blas_threads=1, net=net, log=lines.append)
    try:
        assert re.start() == "worker", "the separate process could not be started: %r" % (re.fallback_reason,)
        re.submit(("a",), "X", dets[:25])
        re.submit(("b",), "X", dets[25:])
        assert re.pending_passes() == 60 and re.pending_jobs() == 2
        got = {}
        t_end = time.time() + 600.0
        while len(got) < 2 and time.time() < t_end:
            for job_id, res in re.collect(wait=True):
                got[job_id] = res
        assert sorted(got) == [("a",), ("b",)] and re.pending_passes() == 0 and re.mode == "worker", (re.mode, re.fallback_reason)
        for job_id, sl in ((("a",), slice(0, 25)), (("b",), slice(25, 60))):
            assert np.array_equal(got[job_id]["pre_L"], want["pre_L"][sl]) and np.array_equal(got[job_id]["residual"], want["residual"][sl])
            assert np.allclose(got[job_id]["logits"], want["logits"][sl], rtol=0.0, atol=1e-9)
        # the process dies: the jobs still waiting are computed in the calling process, with the same function
        re.proc.terminate()
        re.proc.join(30.0)
        re.submit(("c",), "X", dets[:10])
        back = re.collect(wait=True)
        assert [j for j, _res in back] == [("c",)] and re.mode == "inline" and re.fallback_reason
        assert np.array_equal(back[0][1]["residual"], want["residual"][:10]) and np.array_equal(back[0][1]["pre_L"], want["pre_L"][:10])
        re.submit(("d",), "X", dets[10:20])                  # from now on: in the calling process
        back = re.collect()
        assert [j for j, _res in back] == [("d",)] and np.array_equal(back[0][1]["residual"], want["residual"][10:20])
        assert re.info()["passes"] == 80 and lines
    finally:
        re.close()


def test_real_a_p_is_cut_by_the_clock_and_only_between_blocks():
    _real()
    f1, f2, f3, f4, f5 = _tmp(), _tmp(), _tmp(), _tmp(), _tmp()
    try:
        # the limit of the first p is over before its first block: it is cut with no shot; the second p runs whole
        cfg = _cfg(f1, table=[[1, 0.003, 400, 0.0], [2, 0.002, 400, 60]])
        assert M.run_measure(cfg, {}) == C.EXIT_CUT
        ck, led, res = _check_a_finished_run(f1, cfg, C.EXIT_CUT)
        assert ck["ps"]["1"]["status"] == "cut" and ck["ps"]["1"]["cut_by"] == M.CUT_BY_LIMIT and ck["ps"]["1"]["blocks"] == []
        assert ck["ps"]["2"]["status"] == "complete" and led["screened"] == {"1": {"X": 0, "Z": 0}, "2": {"X": 400, "Z": 400}}
        # the numbers that decided the cut are kept for EVERY p that is cut (reports/44, N4), and the summary has them
        cd = ck["ps"]["1"]["cut_detail"]
        assert cd["cut_by"] == M.CUT_BY_LIMIT and cd["block_not_started"] == {"basis": "X", "block": 0}
        assert cd["limit_seconds_of_this_p"] == 0.0 and cd["seconds_of_this_p_used"] >= 0.0 and cd["passes_waiting"] == 0
        assert cd["seconds_to_the_end_of_the_step"] is None and cd["seconds_per_pass"] > 0.0 and cd["reserve_s"] == 120.0
        assert not ck["ps"]["2"].get("cut_detail")
        assert res["per_p"]["0.003"]["cut_detail"] == cd and res["per_p"]["0.002"]["cut_detail"] is None
        assert res["clocks"] == ck["clocks"]
        with open(os.path.join(f1, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            text = f.read()
        assert "THE CUT, with the numbers that decided it: cut by its time limit; before X block 0" in text
        assert "THE NUMBERS THAT DECIDED IT ARE NOT IN THE CHECKPOINT" not in text and "THE CLOCKS OF THE SESSION" in text
        applies = dict(((s["id"], s["p"]), s) for s in res["sentences"])
        assert applies[("F.04", 0.003)]["applies"] and applies[("F.04", 0.003)]["text"] == "p = 0.003: 0 shots made of the 800 planned; cut by its time limit"
        assert not applies[("F.04", 0.002)]["applies"] and not applies[("F.05", None)]["applies"]
        assert sum(1 for i in ("F.01", "F.02", "F.03") if applies[(i, 0.002)]["applies"]) == 1
        assert not any(applies[(i, 0.003)]["applies"] for i in ("F.01", "F.02", "F.03"))
        # a limit that ends inside the p: the block in progress is finished, no other is started; X then has one
        # block more than Z, or as many
        cfg = _cfg(f2, table=[[1, 0.003, 40000, 1.5 / 60.0]], block_shots=200)       # 1.5 s for up to 400 blocks
        assert M.run_measure(cfg, {}) == C.EXIT_CUT
        ck, led, _res = _check_a_finished_run(f2, cfg, C.EXIT_CUT)
        ps = ck["ps"]["1"]
        nx = sum(1 for b in ps["blocks"] if b["basis"] == "X")
        nz = sum(1 for b in ps["blocks"] if b["basis"] == "Z")
        assert ps["status"] == "cut" and ps["cut_by"] == M.CUT_BY_LIMIT and 1 <= nx + nz < 400 and nx - nz in (0, 1)
        assert not ps["blocks_not_counted"] and led["screened"]["1"] == {"X": 200 * nx, "Z": 200 * nz}
        assert [(b["basis"], b["block"]) for b in ps["blocks"]] == [(C.BASES[q % 2], q // 2) for q in range(nx + nz)]
        cd = ps["cut_detail"]                                    # the block that was not started is the next one
        assert cd["cut_by"] == M.CUT_BY_LIMIT and cd["block_not_started"] == {"basis": C.BASES[(nx + nz) % 2], "block": (nx + nz) // 2}
        assert abs(cd["limit_seconds_of_this_p"] - 1.5) < 1e-9 and cd["seconds_of_this_p_used"] >= 1.5 - 1e-6
        print("INFO a limit of 1.5 s: %d block(s) of 200 shots were made (the block in progress is always finished)" % (nx + nz,))
        # the session's own deadline is over: every p is cut by the clock, nothing is screened
        cfg = _cfg(f3, deadline_epoch=time.time() - 1.0)
        assert M.run_measure(cfg, {}) == C.EXIT_CUT
        ck, led, _res = _check_a_finished_run(f3, cfg, C.EXIT_CUT)
        assert all(ck["ps"][k]["cut_by"] == M.CUT_BY_SESSION and not ck["ps"][k]["blocks"] for k in ("1", "2"))
        assert all(ck["ps"][k]["cut_detail"]["cut_by"] == M.CUT_BY_SESSION
                   and ck["ps"][k]["cut_detail"]["seconds_to_the_deadline_of_the_session"] < 0.0 for k in ("1", "2"))
        assert led["totals"]["screened_shots"] == 0 and led["apart"]["port_check_f64"] == 80
        # the end of the step is too near for one block (before any block is timed a block is taken to cost 300 s,
        # plus 120 s of reserve): NO block is started -- the run ends by itself with 14, not in the step's limit
        cfg = _cfg(f4, step_end_epoch=time.time() + 400.0)
        assert M.run_measure(cfg, {}) == C.EXIT_CUT
        ck, led, res = _check_a_finished_run(f4, cfg, C.EXIT_CUT)
        for k in ("1", "2"):
            ps = ck["ps"][k]
            assert ps["status"] == "cut" and ps["cut_by"] == M.CUT_BY_STEP_END and not ps["blocks"]
            assert ps["cut_detail"]["seconds_of_one_block"] == C.DEFAULT_BLOCK_SECONDS and ps["cut_detail"]["passes_waiting"] == 0
            assert ps["cut_detail"]["seconds_to_the_end_of_the_step"] <= 400.0
            assert ps["cut_detail"]["cut_by"] == M.CUT_BY_STEP_END and ps["cut_detail"]["reserve_s"] == 120.0
            assert ps["cut_detail"]["seconds_needed_to_start_one_more_block"] == 420.0       # 0 waiting + 300 + 120
            assert res["per_p"][C.pk(ps["p"])]["cut_detail"] == ps["cut_detail"]
        with open(os.path.join(f4, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            text = f.read()
        assert text.count("THE CUT, with the numbers that decided it: cut by the end of the session's step") == 2
        assert "passes waiting for double precision 0, at " in text and "one more block 300 s; reserve 120 s; so one more block needed 420 s" in text
        assert led["totals"]["screened_shots"] == 0
        f04 = [s for s in res["sentences"] if s["id"] == "F.04" and s["applies"]]
        assert len(f04) == 2 and all("the end of the session's step" in s["text"] for s in f04)
        # a step that ends late enough: the same rule lets every block start, and the clocks are recorded
        cfg = _cfg(f5, step_end_epoch=time.time() + 36000.0)
        assert M.run_measure(cfg, {}) == C.EXIT_OK
        ck, _led, _res = _check_a_finished_run(f5, cfg, C.EXIT_OK)
        clocks = ck["clocks"]
        assert clocks["step_end_epoch"] == cfg["step_end_epoch"] and clocks["backlog_wait_s"] == 150.0
        assert clocks["step_end_reserve_s"] == 120.0 and 0.0 < clocks["seconds_to_screen_one_block"] < 300.0
        assert clocks["seconds_per_double_precision_pass"] > 0.0
        assert clocks["launches_of_the_screen_that_fell_back_to_the_synchronous_path"] == 0      # (not a graphics card)
        print("INFO the clocks of a small run: %.4f s per double-precision pass (%d passes timed), %.2f s to screen a "
              "block of 400 shots" % (clocks["seconds_per_double_precision_pass"], clocks["passes_timed"],
                                      clocks["seconds_to_screen_one_block"]))
    finally:
        for f in (f1, f2, f3, f4, f5):
            shutil.rmtree(f, ignore_errors=True)


def test_real_the_stops_with_exit_15_11_and_10():
    _real()
    folders = [_tmp() for _ in range(6)]
    try:
        # exit 15: the port check finds a difference above its limits (here the limits are 0: any difference)
        cfg = _cfg(folders[0], delta_near_limit=0.0, delta_all_limit=0.0)
        assert M.run_measure(cfg, {}) == C.EXIT_SCREEN == 15
        ck = _strict_json(os.path.join(folders[0], C.CHECKPOINT_NAME))
        led = _strict_json(os.path.join(folders[0], C.LEDGER_NAME))
        assert ck["state"] == "stopped" and ck["exit_code"] == 15 and ck["port_check"]["passed"] is False
        assert M.SCREEN_STOP in ck["stop"]["reason"] and os.path.isfile(os.path.join(folders[0], C.DISAGREES_NAME))
        assert ck["stop"]["kind"] == C.STOP_SCREEN and ck["stop"]["a_finished_p_keeps_its_sentences"] is False
        assert led["totals"]["screened_shots"] == 0 and led["apart"]["port_check_f64"] == 80       # no shot of the measurement
        assert all(not ck["ps"][k]["blocks"] and ck["ps"][k]["status"] == "not started" for k in ("1", "2"))
        assert SUM.summarize(folders[0]) == 15
        with open(os.path.join(folders[0], C.SUMMARY_NAME), "r", encoding="utf-8") as f:
            assert "FAILED: THE SCREEN DISAGREES WITH MY COPY" in f.read()
        # exit 11: stop rule 2 (a network whose zero syndrome gives corrections), before the port check
        cfg = _cfg(folders[1], net_spec=dict(SMALL_NET, bias=0.6))
        assert M.run_measure(cfg, {}) == C.EXIT_RULE2 == 11
        ck = _strict_json(os.path.join(folders[1], C.CHECKPOINT_NAME))
        led = _strict_json(os.path.join(folders[1], C.LEDGER_NAME))
        assert ck["exit_code"] == 11 and ck["rule2"]["fires"] and ck["port_check"] is None
        assert ck["stop"]["kind"] == C.STOP_RULE2
        assert led["apart"] == {"rule2_screen": 2, "rule2_f64": 2, "port_check_screen": 0, "port_check_f64": 0}
        assert SUM.summarize(folders[1]) == 11
        # exit 10: the cap of double-precision passes (room for the port check, rule 2 and ONE pass more)
        cfg = _cfg(folders[2], cap_f64=83, sample_denominator=1, sample_all_below=0)
        code = M.run_measure(cfg, {})
        ck = _strict_json(os.path.join(folders[2], C.CHECKPOINT_NAME))
        led = _strict_json(os.path.join(folders[2], C.LEDGER_NAME))
        assert led["totals"]["double_precision_passes"] <= 83
        if code == C.EXIT_STOPPED:
            assert "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED" in ck["stop"]["reason"] and ck["state"] == "stopped"
            # the cause of the stop is written down: one of the three after which a finished p keeps its sentences
            assert ck["stop"]["kind"] == C.STOP_CAP_F64 and ck["stop"]["a_finished_p_keeps_its_sentences"] is True
            lost = [b for k in ("1", "2") for b in ck["ps"][k]["blocks_not_counted"]]
            assert len(lost) == 1 and "cap of double-precision passes" in lost[0]["why"]
            assert ck["ps"][str(lost[0]["order"])]["status"] == "stopped"
            for b in _blocks_of(ck):                         # the blocks closed before the stop are whole
                assert sum(b["counts"].values()) == b["shots"]
            assert SUM.summarize(folders[2]) == 10
        else:
            assert led["totals"]["double_precision_passes_of_the_measurement"] <= 1, "the cap was passed"
            print("INFO the cap of double-precision passes was not reached in this small run (at most one pass was needed)")
        # exit 10: refused starts -- another plan file, an earlier run that screened shots, other versions
        other = os.path.join(folders[3], "PLAN_MEDIDA_F.md")
        C.write_text(other, "another plan\n")
        cfg = _cfg(folders[3], check_plan=True, plan_path=other)
        assert M.run_measure(cfg, {}) == C.EXIT_STOPPED
        ck = _strict_json(os.path.join(folders[3], C.CHECKPOINT_NAME))
        assert "REFUSED" in ck["stop"]["reason"] and "f_core.PLAN_F_SHA256" in ck["stop"]["reason"]
        assert ck["stop"]["kind"] == C.STOP_REFUSED and ck["stop"]["a_finished_p_keeps_its_sentences"] is False
        assert not os.path.isfile(os.path.join(folders[3], C.LEDGER_NAME))               # before any pass, before the ledger
        cfg = _cfg(folders[4])
        assert M.run_measure(cfg, {}) == C.EXIT_OK
        assert M.run_measure(_cfg(folders[4]), {}) == C.EXIT_STOPPED                     # the same folder again: refused
        ck = _strict_json(os.path.join(folders[4], C.CHECKPOINT_NAME))
        assert "No p is added, repeated or extended" in ck["stop"]["reason"]
        led = _strict_json(os.path.join(folders[4], C.LEDGER_NAME))
        assert led["totals"]["screened_shots"] == 3200                                   # the first run's ledger is untouched
        assert any(n.startswith("f_checkpoint.earlier.") for n in os.listdir(folders[4]))   # and so is its checkpoint
        cfg = _cfg(folders[5], stim_version="0.0.0")
        assert M.run_measure(cfg, {}) == C.EXIT_STOPPED
        assert "PLAN_MEDIDA_F.md section 2 fixes 0.0.0" in _strict_json(os.path.join(folders[5], C.CHECKPOINT_NAME))["stop"]["reason"]
        # exit 10: a network that is not the released file with the SEEDS OF THE MEASUREMENT is refused before
        # anything is sampled (a self-check can never draw a block of the measurement)
        for kw in ({"seed_base": C.SEED_BASE}, {"port_check_seed_base": C.PORT_CHECK_SEED_BASE},
                   {"seed_base": C.SEED_BASE_OF_THE_FIRST_TEXT}):
            out = _tmp()
            folders.append(out)
            assert M.run_measure(_cfg(out, **kw), {}) == C.EXIT_STOPPED
            ck = _strict_json(os.path.join(out, C.CHECKPOINT_NAME))
            assert "must not draw the shots of the measurement" in ck["stop"]["reason"] and ck["port_check"] is None
            assert not os.path.isfile(os.path.join(out, C.LEDGER_NAME))
        # after exit 10 and 15 the summary applies the plan's rule (here: no p was complete or cut)
        res = SUM.build_results(_strict_json(os.path.join(folders[2], C.CHECKPOINT_NAME)), None, {})
        if res["exit_code"] == C.EXIT_STOPPED:
            assert not any(s["applies"] for s in res["sentences"] if s["p"] == 0.003 or s["p"] is None)
        res = SUM.build_results(_strict_json(os.path.join(folders[0], C.CHECKPOINT_NAME)), None, {})
        assert res["exit_code"] == 15 and res["p_whose_sentences_may_be_said"] == [] and not any(s["applies"] for s in res["sentences"])
        # THE TWO KINDS OF EXIT 10, END TO END (reports/44, N1).  The first p runs whole; then, before the second p,
        # the program finds a defect / meets an unexpected error / receives a signal (each made up here by replacing
        # run_p for the second p only).  All three end with exit 10 and write their cause into the checkpoint.  After
        # the defect and after the error NO sentence is said for any p, although the first p is complete; after the
        # signal the first p keeps its sentences and the second has none.
        original_run_p = M.Measurement.run_p
        for what, cause, starts in (("defect", C.STOP_DEFECT, "DEFECT: "), ("error", C.STOP_ERROR, "ERROR:"),
                                    ("signal", C.STOP_SIGNAL, "stopped by signal 15")):
            out = _tmp()
            folders.append(out)

            def run_p(self, row, _what=what):
                if int(row[0]) == 2:
                    if _what == "defect":
                        raise M.Defect("made up by the self-check")
                    if _what == "error":
                        raise ZeroDivisionError("made up by the self-check")
                    M._STOP["signal"] = 15
                    try:
                        self._check_signal()
                    finally:
                        M._STOP["signal"] = None
                return original_run_p(self, row)

            M.Measurement.run_p = run_p
            try:
                code = M.run_measure(_cfg(out), {})
            finally:
                M.Measurement.run_p = original_run_p
                M._STOP["signal"] = None
            assert code == C.EXIT_STOPPED == 10, (what, code)
            ck = _strict_json(os.path.join(out, C.CHECKPOINT_NAME))
            assert ck["exit_code"] == 10 and ck["state"] == "stopped", (what, ck["exit_code"], ck["state"])
            assert ck["stop"]["kind"] == cause and ck["stop"]["reason"].startswith(starts), (what, ck["stop"])
            assert ck["stop"]["a_finished_p_keeps_its_sentences"] is (cause == C.STOP_SIGNAL)
            assert ck["ps"]["1"]["status"] == "complete" and ck["ps"]["2"]["status"] in ("not started", "stopped")
            assert len(ck["ps"]["1"]["blocks"]) == 4 and not ck["ps"]["2"]["blocks"]
            assert SUM.summarize(out, process_exit_code=10) == 10
            res = _strict_json(os.path.join(out, C.RESULTS_NAME))
            with open(os.path.join(out, C.SUMMARY_NAME), "r", encoding="utf-8") as f:
                text = f.read()
            assert res["stop_kind"] == cause and res["per_p"]["0.003"]["both"]["shots"] == 1600     # the counts are there
            assert "EXIT 10, THE CAUSE: %s" % (cause,) in text
            if cause == C.STOP_SIGNAL:
                assert res["p_whose_sentences_may_be_said"] == ["0.003"] and sorted(res["p_without_sentences"]) == ["0.002"]
                assert sum(1 for s in res["sentences"] if s["p"] == 0.003 and s["applies"] and s["said"]) >= 1
                assert not any(s["applies"] for s in res["sentences"] if s["p"] != 0.003)
                assert "one of the three causes after which a finished p keeps its sentences" in text
            else:
                assert res["p_whose_sentences_may_be_said"] == [] and len(res["p_without_sentences"]) == 2
                assert not any(s["applies"] or s["said"] or s["text"] for s in res["sentences"])
                assert "NO SENTENCE IS SAID FOR ANY p, exactly as after exit 15" in text and "  applies:" not in text
        print("INFO exit 10 by a defect and by an unexpected error: no sentence for any p; exit 10 by a signal: the p "
              "that was complete keeps its sentences")
    finally:
        for f in folders:
            shutil.rmtree(f, ignore_errors=True)


# ----------------------------------------------------------------------------
# runner (tests/run_all.py is unchanged and does not list this file)
# ----------------------------------------------------------------------------

_RAN = []


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    pure = "--pure" in args
    only = set(a for a in args if not a.startswith("--"))
    names = sorted(n for n, f in globals().items() if n.startswith("test_") and callable(f))
    if pure:
        names = [n for n in names if n.startswith("test_pure_")]
    if only:
        names = [n for n in names if n in only]
    names.sort(key=lambda n: (0 if n.startswith("test_pure_") else 1, n))
    t_all = time.time()
    n_pass = n_fail = 0
    failures = []
    for name in names:
        t0 = time.time()
        _RAN.append(name)
        try:
            globals()[name]()
        except Exception:
            n_fail += 1
            failures.append(name)
            print("FAIL  %-88s %7.2fs" % ("test_measure_f." + name, time.time() - t0))
            traceback.print_exc()
        else:
            n_pass += 1
            print("pass  %-88s %7.2fs" % ("test_measure_f." + name, time.time() - t0))
        sys.stdout.flush()
    print("-" * 78)
    print("tests passed: %d   failed: %d   total time: %.1fs" % (n_pass, n_fail, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join(failures))
    print("RESULT: %s" % ("OK" if n_fail == 0 and n_pass > 0 else "FAILED"))
    return 0 if (n_fail == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
