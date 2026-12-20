#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_measure_g.py -- the self-checks of MEASUREMENT G (PLAN_MEDIDA_G.md section 5: "Before any run is sent, and AFTER
the reading of the code, its self-checks run on their own in a notebook without a graphics card, with a random network
and their own seeds, and must pass there; they include F's, the pairs (a) to (e) on made-up outcomes with known
answers, the exact power of section 2, and the writing and reading back of the file given to NVIDIA's code").

    python src/tests/test_measure_g.py --pure     the tests named test_pure_*: the STANDARD LIBRARY only, seconds
    python src/tests/test_measure_g.py --real     the tests named test_real_* (numpy, stim, pymatching, torch)
    python src/tests/test_measure_g.py --all      every test (the default)
    python src/tests/test_measure_g.py --quick    the pure tests and the real tests of the list QUICK (inside a run)
    python src/tests/test_measure_g.py NAME ...   the named tests

(F's own self-checks are src/tests/test_measure_f.py; the self-check notebook runs both files.)

  test_pure_*   the plan's pin and its byte-identical copy (the SHA-256 of the plan is PRINTED), the table, the
                models, the minutes (at most 540 per run), the seeds and their disjointness from every range the plan
                lists, the sample, the counts of the pairs on made-up shots (W included: n01 is exact), r(c), the five
                pairs, EVERY branch of G.01 / G.02 / G.03 / G.07 (a cut order, a missing vendor's outcome, a failed
                check, each kind of stop), the exit code of a run, the exact power of plan section 2, the caps of the
                ledgers and the one-run rule, the rows of the file handed to NVIDIA's code, the text of the added
                configuration, the summary on made-up files (the technical test prints no count by decoder), the run
                script and the notebooks.  None of them imports numpy, stim, torch or pymatching.
  test_real_*   need numpy, stim, pymatching and torch (Kaggle): whole small runs with seeded RANDOM networks at d = 9
                and d = 11 and with a six-convolution network (the shape of the Accurate model), the screen on the
                processor; what is stored for every shot of E against pipeline.run_network in double precision; the
                file for NVIDIA's code written, a STAND-IN for the dump made from my own copy, and the comparison read
                back, with every stopping check made to fail in turn; the stops.  Where a library is missing these
                tests FAIL (they are not skipped).

NO RELEASED NETWORK MAKES A FORWARD PASS HERE, nothing of NVIDIA is imported, and every seed is the self-checks' own.
Prints one line per test and a final RESULT line; exit code 0 = all passed.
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
import types
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)                       # kaggle/dataset_code
PROJECT = os.path.dirname(os.path.dirname(ROOT))  # the project folder (only on the author's computer)
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_HEAVY = ("numpy", "torch", "stim", "pymatching")
_HEAVY_BEFORE = [m for m in _HEAVY if m in sys.modules]

import f_core as C  # noqa: E402
import f_stats as FS  # noqa: E402
import g_core as G  # noqa: E402
import g_ledger as GL  # noqa: E402
import g_stats as GS  # noqa: E402
import g_summary as _SUMMARY  # noqa: E402
import g_vendor as GV  # noqa: E402
import g_dump as GD  # noqa: E402
import g_measure as GM  # noqa: E402

_HEAVY_AFTER = [m for m in _HEAVY if m in sys.modules]
QUICK = ("test_real_the_pins_of_the_earlier_sessions", "test_real_a_small_run_the_file_and_the_comparison_at_d9")
SUM = None                                         # set below: g_summary with its print swallowed


def _tmp():
    return tempfile.mkdtemp(prefix="measure_g_test_")


class _Quiet(object):
    """g_summary.summarize prints the summary it writes; the tests read the files, so the print is swallowed."""

    @staticmethod
    def summarize(*a, **kw):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return _SUMMARY.summarize(*a, **kw)

    def __getattr__(self, name):
        return getattr(_SUMMARY, name)


SUM = _Quiet()


def _strict_json(path):
    def refuse(name):
        raise AssertionError("%s holds %s, which is not JSON" % (path, name))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=refuse)


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


# ----------------------------------------------------------------------------
# PURE tests
# ----------------------------------------------------------------------------

def test_pure_nothing_heavy_is_imported_by_the_pure_modules():
    new = [m for m in _HEAVY_AFTER if m not in _HEAVY_BEFORE]
    assert not new, "importing the pure modules of G imported %r" % (new,)
    assert GV.np is None or "numpy" in _HEAVY_BEFORE or any(n.startswith("test_real_") for n in _RAN)


def test_pure_the_plan_pin_and_its_copy():
    """The SHA-256 of PLAN_MEDIDA_G.md is computed here from its bytes and PRINTED; the test fails when the pin of
    g_core.py and the file differ, or when the copy in kaggle/dataset_code/ is not byte-identical to the plan of the
    project."""
    copy = os.path.join(ROOT, G.PLAN_NAME)
    assert os.path.isfile(copy), "%s is missing next to src/ and vm/" % (G.PLAN_NAME,)
    sha_copy = C.sha256_file(copy)
    print("INFO SHA-256 of %s (the copy next to src/ and vm/): %s" % (G.PLAN_NAME, sha_copy))
    print("INFO pinned in src/g_core.py (PLAN_G_SHA256):              %s" % (G.PLAN_G_SHA256,))
    original = os.path.join(PROJECT, G.PLAN_NAME)
    if os.path.isfile(original):
        with open(original, "rb") as f:
            a = f.read()
        with open(copy, "rb") as f:
            b = f.read()
        print("INFO SHA-256 of %s (the plan of the project):          %s" % (G.PLAN_NAME, C.sha256_file(original)))
        if a != b:
            n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            line = a[:n].count(b"\n") + 1
            raise AssertionError("the copy is not byte-identical to the plan of the project: %d and %d bytes; first "
                                 "difference at byte %d (line %d): plan %r, copy %r"
                                 % (len(a), len(b), n, line, a[max(0, n - 30):n + 30], b[max(0, n - 30):n + 30]))
    else:
        print("INFO the plan of the project is not on this machine: only the copy is checked against the pin")
    assert sha_copy == G.PLAN_G_SHA256, "the plan has SHA-256 %s, the code pins %s" % (sha_copy, G.PLAN_G_SHA256)
    assert G.plan_check(copy) == (True, sha_copy) and G.plan_check(copy + ".none") == (False, None)
    assert G.PLAN_G_FIRST_TEXT_SHA256 == "140d4ba1d68c3e4a94abf162bc622a6a49ba503033a7faacfa81c4121aad6a73"
    with open(copy, "r", encoding="utf-8") as f:
        text = f.read()
    for word in ("20900000 + 100000 x k + 50000 x b + i", "20890000 + 10 x k + b", "0.05 / 4 = 0.0125",
                 "r(c) = (2 c N_in + s) // (2 s)", "PLAN_MEDIDA_G|sample|k=..|b=..|i=..|j=..", G.NVIDIA_COMMIT,
                 "readings fixed by the implementer before any shot"):
        assert word in text, "the plan does not hold %r" % (word,)


def test_pure_the_table_the_models_and_the_minutes():
    rows = G.plan_orders()
    assert [(o["order"], o["run"], o["model"], o["d"], o["p"], o["shots_per_basis"], o["limit_min"]) for o in rows] == [
        (1, "A", "fast", 9, 0.0015, 3000000, 115.0), (2, "A", "fast", 9, 0.001, 7000000, 265.0),
        (3, "B", "fast", 11, 0.0015, 4000000, 360.0), (4, "C", "accurate", 9, 0.0015, 3000000, 360.0)]
    assert [o["order"] for o in G.plan_orders("A")] == [1, 2] and [o["order"] for o in G.plan_orders("B")] == [3]
    assert [o["order"] for o in G.plan_orders("C")] == [4] and len(G.technical_orders()) == 4
    assert all(o["shots_per_basis"] == 64 and o["run"] == "T" for o in G.technical_orders())
    assert G.ALPHA == 0.0125 == 0.05 / 4 and G.CONF == 0.95
    assert G.MODELS["fast"]["margin"] == 0.014380839148401492 == C.MARGIN_FAST
    assert G.MODELS["accurate"]["margin"] == 0.014029439426623824
    assert G.MODELS["fast"]["model_id"] == 1 and G.MODELS["accurate"]["model_id"] == 4
    assert G.MODELS["accurate"]["sha256"] == "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
    assert G.MODELS["accurate"]["size"] == 3596688 and G.MODELS["fast"]["sha256"] == C.FAST_SHA256
    assert [G.role_kind(k) for k in (1, 2, 3, 4)] == ["confirmation", "confirmation", "comparison", "comparison"]
    # the minutes of every step add up to 510 of at most 540 in each run (plan section 2)
    for run, dump in (("A", 60), ("B", 80), ("C", 80)):
        m = G.MINUTES[run]
        assert (m["setup_and_selfchecks"], m["nvidia_setup"], m["rule2_and_port_check"], m["dump"], m["comparison"],
                m["summary"]) == (20, 15, 10, dump, 15, 10)
        assert G.minutes_total(run) == 510 <= G.SESSION_CAP_MIN == 540
        assert m["orders"] == dict((o["order"], int(o["limit_min"])) for o in G.plan_orders(run))
    assert G.minutes_total("T") <= 540
    # the caps of plan section 3: the table, the screen passes apart, 40,000, and NVIDIA's module
    assert G.CAPS == {"A": {"screened": 20000000, "screen_apart": 404, "f64": 40000, "nvidia": 410000},
                      "B": {"screened": 8000000, "screen_apart": 202, "f64": 100000, "nvidia": 1010000},
                      "C": {"screened": 6000000, "screen_apart": 202, "f64": 100000, "nvidia": 1010000}}
    # the cap of NVIDIA's module never binds before the cap of double precision (eighth text): every shot of E has at
    # most one first row per basis, 5 passes per row and basis, 4 warm-up rows and the zero-syndrome row per order
    for run in G.RUNS:
        n_orders = len(G.plan_orders(run))
        f64 = G.CAPS[run]["f64"]
        for split in ([f64] + [0] * (n_orders - 1), [f64 // n_orders] * n_orders):
            worst = sum(sum(G.nvidia_passes(max(256, 1 + n), 2)) for n in split)
            assert worst <= G.CAPS[run]["nvidia"], (run, split, worst)
    assert 10 * 40001 + 4 + 2564 == 402578 <= 410000 and 10 * 100001 + 4 == 1000014 <= 1010000
    parts = G.parts_of(G.technical_orders())
    assert [(p["model"], p["d"], [o["order"] for o in p["orders"]]) for p in parts] == [
        ("fast", 9, [1, 2]), ("fast", 11, [3]), ("accurate", 9, [4])]
    assert len(G.parts_of(G.plan_orders("A"))) == 1
    for run in ("A", "B", "C", "T"):
        cfg = G.plan_numbers(run)
        assert G.differences_from_plan(cfg) == [] and cfg["technical"] == (run == "T")
        assert cfg["e_is_every_shot"] == (run == "T")
    assert G.plan_numbers("T")["seed_base"] == G.SELFCHECK_SEED_BASE != G.SEED_BASE
    assert G.case_name("fast", 9, 0.0015) == "fast_d9_T9_p0.0015" and G.case_name("accurate", 9, 0.001) == "accurate_d9_T9_p0.0010"
    assert G.config_name(3) != G.config_name(3, True) and G.config_name(1) != G.config_name(2)


def test_pure_the_seeds_and_their_disjointness():
    """Plan section 2, "Seeds": the formula, the ranges it names, and that no seed of the table was used before."""
    assert G.block_seed(1, 0, 0) == 21000000 and G.block_seed(4, 1, 29) == 21350029 and G.block_seed(2, 1, 69) == 21150069
    assert G.port_check_seed(1, 0) == 20890010 and G.port_check_seed(4, 1) == 20890041
    mine = set()
    for (_k, _b, lo, hi) in G.block_seed_ranges():
        mine.update(range(lo, hi + 1))
    assert len(mine) == 2 * (30 + 70 + 40 + 30)
    ports = set(G.port_check_seeds())
    assert len(ports) == 8 and not (mine & ports)
    everything = mine | ports
    # the ranges the plan lists as used before: F's blocks (its formula reaches 20,727,199), its void first text, its
    # port checks, the self-checks; and the other seed constants of src/ (reports/48, m8)
    ranges = [(20377000, 20727199), (20367000, 20717199), (20266910, 20266941), (40377000, 40727199),
              (40266910, 40266941)]
    for lo, hi in ranges:
        assert not any(lo <= s <= hi for s in everything), "a seed of G lies in %d..%d" % (lo, hi)
    for c in (20261114, 25261114, 20261117, 20261199, 20266900, 20266950) + tuple(range(20261119, 20261127)):
        assert c not in everything
    # the seeds that reference_dump.py derived from its base 20261114 for the sampled shots of rule 1 (session 1:
    # base + 100000 d + 1000 T + 10 round(10^4 p) + basis; the calibration shots 5,000,000 above): none is a seed of G
    named = []
    for d in (3, 9, 13):
        for p4 in (60, 30):
            for b in (0, 1):
                s = 20261114 + 100000 * d + 1000 * d + 10 * p4 + b
                assert s not in everything and s + 5000000 not in everything
                if d == 9:
                    named.append(s)
    # those of d = 9 lie between two ranges of the table; item 19 of the plan's last entry names them: the numbers
    # written there are the ones computed here
    assert sorted(named) == [21170414, 21170415, 21170714, 21170715]
    lo, hi = G.plan_seed_span()
    assert all(lo < s < hi for s in named)
    plan = os.path.join(ROOT, G.PLAN_NAME)
    if os.path.isfile(plan):
        with open(plan, "r", encoding="utf-8") as f:
            text = f.read()
        for s in named:
            assert "{:,}".format(s) in text, "the plan does not name the seed %d of session 1" % (s,)
    # F's own blocks, exactly as F made them
    for k in (1, 2, 3, 4):
        for b in (0, 1):
            for i in (0, 199):
                assert C.block_seed(k, b, i) not in everything and C.port_check_seed(k, b) not in everything
    # the self-checks and the technical test use the self-checks' own bases, which can never give a seed of the table
    assert G.seeds_are_selfcheck(G.SELFCHECK_SEED_BASE, G.SELFCHECK_PORT_CHECK_SEED_BASE)
    for k in range(1, 10):
        for b in (0, 1):
            assert G.block_seed(k, b, 0, G.SELFCHECK_SEED_BASE) not in everything
            assert G.port_check_seed(k, b, G.SELFCHECK_PORT_CHECK_SEED_BASE) not in everything
    assert not G.seeds_are_selfcheck(G.SEED_BASE, G.SELFCHECK_PORT_CHECK_SEED_BASE)
    assert not G.seeds_are_selfcheck(G.SELFCHECK_SEED_BASE, G.PORT_CHECK_SEED_BASE)
    assert not G.seeds_are_selfcheck(C.SEED_BASE, G.SELFCHECK_PORT_CHECK_SEED_BASE)
    # a run of the plan cannot be configured with other seeds, and nothing else with the plan's
    cfg = GM.make_config("A", out="x", net_specs={"fast": {"kind": "file", "path": "w", "sha256": "s"}})
    assert G.validate_config(cfg)
    assert _raises(G.PlanError, G.validate_config, dict(cfg, net_specs={"fast": {"kind": "random"}}))
    assert _raises(G.PlanError, G.validate_config, dict(GM.make_config("T", out="x", net_specs={}), seed_base=G.SEED_BASE))
    t = GM.make_config("T", out="x", net_specs=dict((m, {"kind": "file"}) for m in G.MODELS))
    assert G.validate_config(t) and t["block_shots"] == 64
    lo, hi = G.plan_seed_span()
    for (k, b, first, last) in G.block_seed_ranges(t["orders"], t["seed_base"], t["block_shots"]):
        assert first == last and not (lo <= first <= hi)


def test_pure_the_sample_fixed_by_a_hash():
    import hashlib
    text = "PLAN_MEDIDA_G|sample|k=2|b=1|i=17|j=4242"
    want = int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")
    assert G.sample_digest(2, 1, 17, 4242) == want
    assert G.in_sample(2, 1, 17, 4242) == (want < (1 << 64) // 10)
    n = sum(1 for j in range(20000) if G.in_sample(1, 0, 0, j))
    assert 1800 < n < 2200, n
    assert [G.in_sample(1, 0, 0, j) for j in range(300)] != [C.in_sample(1, 0, 0, j) for j in range(300)]
    assert [G.in_sample(1, 0, 0, j) for j in range(300)] != [G.in_sample(1, 1, 0, j) for j in range(300)]


def _made_up_shots(seed, n):
    """n made-up shots as (kind by the screen, matcher wrong, P_A wrong, in E), by a small generator."""
    x = seed
    out = []
    for _ in range(n):
        x = (1103515245 * x + 12345) % (1 << 31)
        mw, pw_screen, in_margin, sampled, flip = (x >> 3) % 23 == 0, (x >> 7) % 19 == 0, (x >> 11) % 5 == 0, \
            (x >> 15) % 10 == 0, (x >> 19) % 7 == 0
        if pw_screen and not mw:
            kind = G.KIND_D10
        elif mw and not pw_screen:
            kind = G.KIND_D01
        elif mw and pw_screen:
            kind = G.KIND_W
        elif in_margin and sampled:
            kind = G.KIND_S
        else:
            kind = 0
        pw_a = (not pw_screen) if flip else pw_screen       # the arithmetic A changes some outcomes
        out.append((kind, mw, pw_a, pw_screen, in_margin))
    return out


def test_pure_the_counts_of_the_pairs_on_made_up_shots():
    """Plan section 2: n10_A, n01_A, c_A.  With W in E, n01_A is EXACT over all shots: the count over the shots of E
    equals the count over every shot (brute force), whatever arithmetic A does; n10_A is a lower bound."""
    for seed in (1, 2, 3):
        shots = _made_up_shots(seed, 6000)
        e = [(k, mw, pw) for (k, mw, pw, _s, _m) in shots if k]
        c = GS.count_groups(e)
        true_n01 = sum(1 for (_k, mw, pw, _s, _m) in shots if mw and not pw)
        true_n10 = sum(1 for (_k, mw, pw, _s, _m) in shots if pw and not mw)
        assert c["n01"] == true_n01, "n01 is not exact"
        assert c["y"] == sum(1 for s in shots if s[1]) and c["n11"] == sum(1 for s in shots if s[1] and s[2])
        assert c["n10"] <= true_n10 and c["n10"] == sum(1 for (k, _mw, pw, _s, _m) in shots if k == G.KIND_D10 and pw)
        assert c["c"] == sum(1 for (k, _mw, pw, _s, _m) in shots if k == G.KIND_S and pw)
        assert c["d10"] + c["d01"] + c["w"] + c["s"] == c["shots"] == len(e) and c["t"] == 0
        # the block's four counts: double precision on D u W, the screen elsewhere
        cat_s = [0, 0, 0, 0]
        rem, add = [0, 0, 0, 0], [0, 0, 0, 0]
        for (k, mw, pw, ps, _m) in shots:
            cat_s[C.outcome_index(ps, mw)] += 1
            if k in (G.KIND_D10, G.KIND_D01, G.KIND_W):
                rem[C.outcome_index(ps, mw)] += 1
                add[C.outcome_index(pw, mw)] += 1
        final = G.apply_reevaluation_g(cat_s, rem, add)
        assert sum(final) == len(shots) and (final[1], final[2], final[3]) == (c["n10"], c["n01"], c["n11"])
        assert GS.four_counts(len(shots), c) == C.counts_dict(final)
    assert GS.count_groups([]) == {"n10": 0, "n01": 0, "y": 0, "n11": 0, "d10": 0, "d01": 0, "w": 0, "s": 0, "c": 0,
                                   "t": 0, "shots": 0}
    assert GS.count_groups([(G.KIND_T, False, True), (G.KIND_T, True, False)])["t"] == 2
    for bad in ((G.KIND_D10, True, True), (G.KIND_D01, False, True), (G.KIND_W, False, False), (G.KIND_S, True, False),
                (9, False, False)):
        assert _raises(ValueError, GS.count_groups, [bad])
    assert GS.add_counts({"n10": 1, "y": 2}, {"n10": 4, "s": 5}) == {"n10": 5, "y": 2, "s": 5}
    # apply_reevaluation_g refuses what does not add up
    assert G.apply_reevaluation_g([90, 5, 3, 2], [0, 5, 3, 2], [1, 4, 2, 3]) == [91, 4, 2, 3]
    for args in (([90, 5, 3, 2], [0, 4, 3, 2], [1, 3, 2, 3]),      # a shot of D not re-evaluated
                 ([90, 5, 3, 2], [0, 5, 3, 1], [1, 4, 2, 2]),      # a shot of W not re-evaluated
                 ([90, 5, 3, 2], [1, 5, 3, 2], [2, 4, 2, 3]),      # a 'both right' shot counted again
                 ([90, 5, 3, 2], [0, 5, 3, 2], [0, 4, 3, 3]),      # the matcher's outcome changed
                 ([90, 5, 3, 2], [0, 5, 3, 2], [1, 4, 2, 2])):     # shots lost
        assert _raises(G.PlanError, G.apply_reevaluation_g, *args)


def test_pure_r_of_c_and_the_five_pairs():
    assert GS.r_of_c(21, 903, 98) == 194                # exactly 193.5: a half goes up, in integers
    assert GS.r_of_c(0, 1000, 100) == 0 and GS.r_of_c(3, 1000, 100) == 30 and GS.r_of_c(1, 15, 10) == 2
    assert GS.r_of_c(0, 0, 0) == 0 and GS.r_of_c(0, 57, 0) == 0          # s = 0: r(c) = 0
    for c, n_in, s in ((5, 100, 20), (7, 12345, 1234), (1, 9, 9), (4, 77, 13)):
        assert GS.r_of_c(c, n_in, s) == int(math.floor(Fraction(c * n_in, s) + Fraction(1, 2)))
    assert _raises(ValueError, GS.r_of_c, 5, 10, 4) and _raises(ValueError, GS.r_of_c, 1, 5, 10)
    c64 = {"n10": 60, "n01": 20, "c": 2}
    cv = {"n10": 58, "n01": 21, "c": 1}
    pr = GS.five_pairs(c64, cv, (61, 20), 1000, 100)
    q = pr["pairs"]
    assert (q["a"]["n10"], q["a"]["n01"]) == (60, 20) and (q["b"]["n10"], q["b"]["n01"]) == (80, 20)
    assert (q["c"]["n10"], q["c"]["n01"]) == (58, 21) and (q["d"]["n10"], q["d"]["n01"]) == (68, 21)
    assert (q["e"]["n10"], q["e"]["n01"]) == (61, 20) and pr["r64"] == 20 and pr["rV"] == 10
    assert all(q[i]["rejects"] and q[i]["direction"] == "more" for i in GS.PAIR_IDS)
    assert GS.verdict_of(pr, GS.PAIR_IDS) == ("more", [])
    # the sign test: exact, two-sided, STRICTLY below 0.0125
    for n10, n01 in ((20, 5), (19, 6), (18, 6), (8, 2), (322, 211), (161, 68), (0, 0), (7, 0), (6, 0)):
        m, lo = n10 + n01, min(n10, n01)
        want = 1.0 if m == 0 else min(1.0, 2.0 * sum(math.comb(m, i) for i in range(lo + 1)) / 2.0 ** m)
        got = GS.one_pair("a", n10, n01)
        assert abs(got["p_value"] - want) <= 1e-15 * max(want, 1e-300) + 1e-18, (n10, n01)
        assert got["rejects"] == (m > 0 and want < 0.0125)
    assert GS.one_pair("a", 20, 5)["rejects"] and not GS.one_pair("a", 19, 6)["rejects"]
    assert GS.one_pair("a", 8, 0)["rejects"] and not GS.one_pair("a", 7, 0)["rejects"]     # 2/128 = 0.0156 > 0.0125
    # without the vendor's outcomes pairs (c) and (d) do not exist
    pr = GS.five_pairs(c64, None, (61, 20), 1000, 100)
    assert not pr["pairs"]["c"]["available"] and not pr["pairs"]["d"]["available"] and pr["rV"] is None
    assert GS.verdict_of(pr, GS.PAIR_IDS)[0] == "not significant" and GS.verdict_of(pr, GS.OUR_PAIRS) == ("more", [])
    # no shot was sampled: r(c) = 0 and the report says so
    pr = GS.five_pairs({"n10": 3, "n01": 1, "c": 0}, {"n10": 3, "n01": 1, "c": 0}, (3, 1), 40, 0)
    assert pr["no_shot_was_sampled"] and pr["r64"] == 0 and pr["rV"] == 0 and "no shot was sampled" in pr["note"]
    # the sample moves (b) and (d) only, and only n10
    pr = GS.five_pairs({"n10": 20, "n01": 60, "c": 30}, {"n10": 20, "n01": 60, "c": 0}, (20, 60), 1000, 100)
    assert GS.verdict_of(pr, GS.PAIR_IDS)[0] == "not significant" and pr["pairs"]["b"]["n10"] == 320
    assert pr["pairs"]["a"]["direction"] == "fewer" and pr["pairs"]["b"]["direction"] == "more"


def _pairs(a=(60, 20), v=(58, 21), e=(61, 20), c64=0, cv=0, n_in=1000, s=100, vendor=True):
    return GS.five_pairs({"n10": a[0], "n01": a[1], "c": c64}, {"n10": v[0], "n01": v[1], "c": cv} if vendor else None,
                         e, n_in, s)


def test_pure_every_branch_of_g01_g02_g03_g07():
    """Plan sections 4 and 5, decided mechanically."""
    more, fewer, weak = _pairs(), _pairs(a=(20, 60), v=(21, 58), e=(20, 61)), _pairs(a=(30, 20), v=(29, 21), e=(30, 20))
    d = GS.decide(1, "complete", 0, None, True, False, more)
    assert (d["outcome"], d["word"], d["rule"]) == ("G.01", "confirmed", 5) and d["cut_said"] is None
    assert d["pairs_used"] == list(GS.PAIR_IDS) and d["supports_a_sentence"]
    # a cut order may be confirmed only with the cut said
    d = GS.decide(2, "cut", 14, None, True, False, more, cut_by="its time limit", shots_made=13000000,
                  shots_planned=14000000)
    assert d["outcome"] == "G.01" and "was not reached" in d["cut_said"] and "13000000 shots" in d["cut_said"]
    assert "its time limit" in d["cut_said"] and "14000000" in d["cut_said"]
    # not confirmed: one pair does not reject; the opposite
    one_weak = _pairs(v=(30, 21))
    d = GS.decide(1, "complete", 0, None, True, False, one_weak)
    assert (d["outcome"], d["word"]) == ("G.02", "not confirmed") and d["pairs_not_rejecting"] == ["c", "d"]
    assert not d["opposite"]
    d = GS.decide(2, "complete", 0, None, True, False, fewer)
    assert d["outcome"] == "G.02" and d["opposite"]
    d = GS.decide(1, "complete", 0, None, True, False, weak)
    assert d["outcome"] == "G.02" and d["pairs_not_rejecting"] == list(GS.PAIR_IDS)
    # orders 1 and 2 without the vendor's outcomes: G.07, the counts of (a), (b), (e) with the plan's words
    ours = _pairs(vendor=False)
    d = GS.decide(1, "complete", 0, None, False, False, ours)
    assert (d["outcome"], d["rule"]) == ("G.07", 4) and d["counts_of_our_implementation_given"]
    assert GS.WORDS_NOT_A_CONFIRMATION in d["words"] and d["pairs_used"] == list(GS.OUR_PAIRS)
    assert d["g07_counts_as_g02_for_f"] and GS.WORDS_G07_COUNTS_AS_G02 in d["words"] and not d["supports_a_sentence"]
    # orders 3 and 4
    for k in (3, 4):
        d = GS.decide(k, "complete", 0, None, True, False, more)
        assert (d["outcome"], d["word"]) == ("G.03", "more") and d["predicted"] == ("more" if k == 3 else None)
        d = GS.decide(k, "complete", 0, None, True, False, fewer)
        assert (d["outcome"], d["word"]) == ("G.03", "fewer") and GS.WORDS_FEWER_NOT_ESTABLISHED in d["words"]
        d = GS.decide(k, "cut", 14, None, True, False, weak, cut_by="its time limit", shots_made=5, shots_planned=9)
        assert (d["outcome"], d["word"]) == ("G.03", "not significant") and GS.WORDS_NOT_EVIDENCE in d["words"]
        assert d["cut_said"] and d["pairs_not_rejecting"] == list(GS.PAIR_IDS)
        # only the vendor's outcomes are missing and no check failed: said for (a), (b), (e), in our implementation only
        d = GS.decide(k, "complete", 0, None, False, False, ours)
        assert (d["outcome"], d["word"], d["rule"]) == ("G.03", "more", 4) and d["in_our_implementation_only"]
        assert GS.WORDS_OURS_ONLY in d["words"] and (GS.WORDS_ORDER4 in d["words"]) == (k == 4)
        assert d["pairs_used"] == list(GS.OUR_PAIRS) and not d["g07_counts_as_g02_for_f"]
    # an order that is neither complete nor cut
    for status in ("stopped", "not started", "running"):
        assert GS.decide(1, status, 10, G.STOP_SIGNAL, False, False, None)["outcome"] == "G.07"
        assert GS.decide(3, status, 10, G.STOP_CAP_F64, False, False, None)["rule"] == 2
    # after exit 15, exit 11, a defect or an unexpected error: G.07 for EVERY order, whatever it had
    for code, kind in ((15, G.STOP_SCREEN), (11, G.STOP_RULE2), (11, G.STOP_RULE1), (10, G.STOP_DEFECT),
                       (10, G.STOP_ERROR), (10, G.STOP_DIED), (10, G.STOP_UNKNOWN), (10, None), (10, G.STOP_REFUSED),
                       (0, G.STOP_DEFECT), (14, G.STOP_ERROR), (7, None)):
        for k in (1, 2, 3, 4):
            d = GS.decide(k, "complete", code, kind, True, False, more)
            assert (d["outcome"], d["rule"]) == ("G.07", 1), (code, kind, k)
            assert not d["supports_a_sentence"] and not d["counts_of_our_implementation_given"]
    # a failed check on the order's rows
    d = GS.decide(3, "complete", 11, G.STOP_RULE1, False, True, more)
    assert d["outcome"] == "G.07" and not d["counts_of_our_implementation_given"]
    assert GS.decide(1, "complete", 0, None, True, True, more)["outcome"] == "G.07"
    # after exit 10 by a cap, a signal or a kill from outside: an order that is complete or cut AND has the vendor's
    # outcomes keeps its sentences; every other order gets G.07 (orders 3 and 4 too)
    for kind in G.STOPS_THAT_KEEP_SENTENCES:
        assert GS.decide(1, "complete", 10, kind, True, False, more)["outcome"] == "G.01"
        assert GS.decide(2, "cut", 10, kind, True, False, weak, cut_by="its time limit")["outcome"] == "G.02"
        assert GS.decide(3, "complete", 10, kind, True, False, fewer)["word"] == "fewer"
        for k in (1, 3, 4):
            d = GS.decide(k, "complete", 10, kind, False, False, ours)
            assert (d["outcome"], d["rule"]) == ("G.07", 3) and d["counts_of_our_implementation_given"]
        assert GS.decide(2, "stopped", 10, kind, False, False, None)["outcome"] == "G.07"
    assert set(G.STOPS_THAT_KEEP_SENTENCES) == {G.STOP_CAP_F64, G.STOP_CAP_SCREENED, G.STOP_CAP_NVIDIA, G.STOP_SIGNAL,
                                                G.STOP_KILLED}


def test_pure_the_exit_code_of_a_run():
    """Plan section 5: what the measurement and the vendor step left decides the exit code of the run."""
    V = GS.run_verdict
    r = V(0, "finished", None, [1, 2], {1: GS.V_OK, 2: GS.V_OK}, True)
    assert (r["exit_code"], r["stop_kind"]) == (0, None) and r["has_vendor"] == {1: True, 2: True}
    assert V(14, "finished", None, [3], {3: GS.V_OK}, True)["exit_code"] == 14
    # NVIDIA's code did not complete: no exit code changes; the order has no vendor's outcomes
    r = V(0, "finished", None, [1, 2], {1: GS.V_OK, 2: GS.V_INCOMPLETE}, True)
    assert r["exit_code"] == 0 and r["has_vendor"] == {1: True, 2: False} and not any(r["check_failed"].values())
    # a failed check on NVIDIA's rows: exit 11
    r = V(0, "finished", None, [1, 2], {1: GS.V_OK, 2: GS.V_HARD}, True)
    assert (r["exit_code"], r["stop_kind"]) == (11, G.STOP_RULE1) and r["check_failed"] == {1: False, 2: True}
    # a defect or an unexpected error of the comparison: exit 10 with that cause
    assert V(14, "finished", None, [3], {3: GS.V_DEFECT}, True)["stop_kind"] == G.STOP_DEFECT
    r = V(0, "finished", None, [4], {4: GS.V_ERROR}, True)
    assert (r["exit_code"], r["stop_kind"]) == (10, G.STOP_ERROR)
    # the cap of NVIDIA's module left no room: exit 10 by that cap
    r = V(0, "finished", None, [1, 2], {1: GS.V_OK, 2: GS.V_CAP}, True)
    assert (r["exit_code"], r["stop_kind"]) == (10, G.STOP_CAP_NVIDIA) and r["has_vendor"][1]
    # the notebook killed during the vendor step: no mark of its end and no result
    r = V(0, "finished", None, [1, 2], {1: GS.V_OK}, False)
    assert (r["exit_code"], r["stop_kind"]) == (10, G.STOP_KILLED)
    assert V(0, "finished", None, [1], {1: GS.V_OK}, False)["exit_code"] == 0
    # the measurement's own stops stand
    assert V(15, "stopped", G.STOP_SCREEN, [], {}, False)["exit_code"] == 15
    assert V(11, "stopped", G.STOP_RULE2, [], {}, False)["stop_kind"] == G.STOP_RULE2
    assert V(0, "finished", None, [1], {1: GS.V_OK}, True, screen_record=True)["exit_code"] == 15
    r = V(10, "stopped", G.STOP_CAP_F64, [1], {1: GS.V_OK}, True)
    assert (r["exit_code"], r["stop_kind"]) == (10, G.STOP_CAP_F64) and r["has_vendor"][1]
    assert V(10, "stopped", G.STOP_DEFECT, [], {}, False)["stop_kind"] == G.STOP_DEFECT
    # a checkpoint that still says 'running': a kill from outside, unless the process was seen to end by itself
    assert V(None, "running", None, [], {}, False)["stop_kind"] == G.STOP_KILLED
    assert V(None, "running", None, [], {}, False, process_exit_code=137)["stop_kind"] == G.STOP_KILLED
    assert V(None, "running", None, [], {}, False, process_exit_code=1)["stop_kind"] == G.STOP_DIED
    assert V(7, "finished", None, [], {}, True)["stop_kind"] == G.STOP_UNKNOWN
    # what the vendor step left for an order WITHOUT a result file (g_vendor.status_of_orders).  Before the mark of
    # the end of the step: nothing is known.  After it (plan section 7, readings 11 and 20): "NVIDIA's code did not
    # complete" only when none of MY OWN programs failed -- no time left (125), or the comparison ran out of its
    # minutes (elapsed time at its limit); every other exit code of make-file, reserve or compare (their time limits,
    # a kill before the limit, a Python error) is an unexpected error of a program: G.07 for every order of the run.
    tmp = _tmp()
    try:
        assert GV.status_of_orders(tmp, [1, 2]) == {1: GS.V_NONE, 2: GS.V_NONE}
        GV.update_order(tmp, 1, dump_rc="2")
        assert GV.status_of_orders(tmp, [1]) == {1: GS.V_NONE}
        st = GV.read_state(tmp)
        st["phase_ended"] = True
        GV.write_state(tmp, st)
        assert GV.status_of_orders(tmp, [1, 2]) == {1: GS.V_INCOMPLETE, 2: GS.V_INCOMPLETE}
        for rec, want in (({"dump_rc": "1"}, GS.V_INCOMPLETE), ({"dump_rc": "124"}, GS.V_INCOMPLETE),
                          ({"skipped": "no time left for the dump"}, GS.V_INCOMPLETE),
                          ({"compare_rc": "125"}, GS.V_INCOMPLETE), ({"file_rc": "125"}, GS.V_INCOMPLETE),
                          ({"compare_rc": "124", "compare_timed_out": "1"}, GS.V_INCOMPLETE),
                          ({"compare_rc": "137", "compare_timed_out": "1"}, GS.V_INCOMPLETE),
                          ({"compare_rc": "137", "compare_timed_out": "0"}, GS.V_ERROR),     # killed for memory
                          ({"compare_rc": "137"}, GS.V_ERROR), ({"file_rc": "124"}, GS.V_ERROR),
                          ({"file_rc": "124", "file_timed_out": "1"}, GS.V_ERROR),
                          ({"file_rc": "1"}, GS.V_ERROR), ({"reserve_rc": "1"}, GS.V_ERROR),
                          ({"compare_rc": "1"}, GS.V_ERROR), ({"compare_rc": "9"}, GS.V_ERROR),
                          ({"defect": "the index could not be read"}, GS.V_DEFECT)):
            st = GV.read_state(tmp)
            st["orders"]["2"] = dict(rec)
            GV.write_state(tmp, st)
            assert GV.status_of_orders(tmp, [2]) == {2: want}, (rec, want)
        # the list of orders could not be read: an error of a program for every order; a defect of the step as a
        # whole (a tracked file of NVIDIA's clone changed) makes every order a DEFECT unless a check failed on it
        tmp2 = _tmp()
        try:
            assert GV.main(["phase-error", "--out", tmp2, "--why", "vendor-orders failed"]) == 0
            assert GV.status_of_orders(tmp2, [1, 2]) == {1: GS.V_ERROR, 2: GS.V_ERROR}
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)
        G.write_json_strict(os.path.join(tmp, GV.file_names(1)["result"]), {"status": GS.V_OK})
        G.write_json_strict(os.path.join(tmp, GV.file_names(3)["result"]), {"status": GS.V_HARD})
        assert GV.status_of_orders(tmp, [1, 3]) == {1: GS.V_OK, 3: GS.V_HARD}
        assert GV.main(["run-defect", "--out", tmp, "--why", " M conf/config_public.yaml"]) == 0
        assert GV.status_of_orders(tmp, [1, 3]) == {1: GS.V_DEFECT, 3: GS.V_HARD}
        os.remove(os.path.join(tmp, GV.file_names(1)["result"]))
        os.remove(os.path.join(tmp, GV.file_names(3)["result"]))
        st = GV.read_state(tmp)
        st.pop("run_defects")
        GV.write_state(tmp, st)
        with open(os.path.join(tmp, GV.file_names(1)["result"]), "w", encoding="utf-8") as f:
            f.write("{not json")
        assert GV.status_of_orders(tmp, [1]) == {1: GS.V_ERROR}                  # unreadable: an error
        os.remove(os.path.join(tmp, GV.file_names(1)["result"]))
        # a HARD line is never masked by a DEFECT or an ERROR of the same comparison: exit 11
        r = V(0, "finished", None, [1, 2], {1: GS.V_OK, 2: GS.V_DEFECT}, True, vendor_check_failed={2: True})
        assert (r["exit_code"], r["stop_kind"]) == (11, G.STOP_RULE1) and "a defect" in r["reason"]
        st = GV.read_state(tmp)
        st["orders"]["2"] = {"status": GS.V_CAP, "cap": "no room"}          # what g_vendor.reserve leaves at the cap
        GV.write_state(tmp, st)
        assert GV.status_of_orders(tmp, [2]) == {2: GS.V_CAP}
        r = V(0, "finished", None, [1, 2], GV.status_of_orders(tmp, [1, 2]), True)
        assert (r["exit_code"], r["stop_kind"]) == (10, G.STOP_CAP_NVIDIA)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _slow_power(m, q, alpha, direction):
    """An independent, slow recomputation: every split of m, its exact p-value in fractions, its probability."""
    total = 0.0
    for n10 in range(m + 1):
        n01 = m - n10
        lo = min(n10, n01)
        pv = Fraction(2 * sum(math.comb(m, i) for i in range(lo + 1)), 2 ** m)
        if pv < Fraction(1, 80) and ((n10 > n01) if direction == "more" else (n10 < n01)):
            total += math.exp(math.log(math.comb(m, n10)) + n10 * math.log(q) + n01 * math.log1p(-q))
    return total


def test_pure_the_exact_power_of_plan_section_2():
    """Plan section 2: the power "recomputed by the pure self-checks before the run for a number of discordant shots
    fixed at its expected value and a share of shots on which both are wrong equal to F's at the same p, or at
    p = 0.0015 for orders 3 and 4"."""
    assert Fraction(G.ALPHA).limit_denominator(10 ** 12) == Fraction(1, 80)
    # the critical value, against the definition
    for m in (1, 5, 7, 8, 25, 114, 206, 485):
        l = GS.critical_low(m)
        for cand in range(-1, m // 2 + 1):
            pv = Fraction(2 * sum(math.comb(m, i) for i in range(cand + 1)), 2 ** m) if cand >= 0 else Fraction(0)
            ok = cand >= 0 and 2 * cand < m and pv < Fraction(1, 80)
            assert (cand <= l) == ok or cand == -1, (m, cand, l)
    assert GS.critical_low(7) == -1 and GS.critical_low(8) == 0 and GS.critical_low(25) == 5
    # F's counts and what the plan derives from them
    n10, n01 = GS.expected_discordant(GS._f_matcher_errors(0.0015, 6000000), GS._f_share(0.0015), GS._f_ratio(0.0015))
    assert (n10, n01) == (Fraction(322 * 60, 66), Fraction(211 * 60, 66)) and round(float(n10)) == 293 and round(float(n01)) == 192
    n10, n01 = GS.expected_discordant(GS._f_matcher_errors(0.001, 14000000), GS._f_share(0.001), GS._f_ratio(0.001))
    assert round(float(n10)) == 144 and round(float(n01)) == 61
    assert abs(float(GS._f_lower_end(0.0015)) - 1.22) < 0.005 and abs(float(GS._f_lower_end(0.001)) - 1.62) < 0.005
    table = GS.plan_power_table()
    assert len(table) == 11
    for key, sc in sorted(table.items()):
        slow = _slow_power(sc["m"], sc["q"], G.ALPHA, sc["direction"])
        assert abs(sc["power"] - slow) < 1e-9, (key, sc["power"], slow)
        print("INFO power %-28s order %d: m = %3d, q = %.4f, exact power %.4f (the plan says %s)"
              % (key, sc["order"], sc["m"], sc["q"], sc["power"], sc["plan_says"]))
    # the values recomputed here are those pinned in g_stats.py and written in the plan's section 7
    assert set(GS.POWER_RECOMPUTED) == set(table), "the recomputed values are not pinned in g_stats.POWER_RECOMPUTED"
    for key, sc in table.items():
        assert abs(sc["power"] - GS.POWER_RECOMPUTED[key]) < 5e-5, (key, sc["power"], GS.POWER_RECOMPUTED[key])
    assert set(GS.power_of_order(1)) == {"order1_F_ratio", "order1_lower_end_of_F"} and len(GS.power_of_order(3)) == 4


def _orders(run):
    return G.plan_numbers(run)["orders"]


def test_pure_the_caps_of_the_ledgers_and_the_one_run_rule():
    folder = _tmp()
    try:
        path = os.path.join(folder, G.LEDGER_NAME)
        led = GL.start(path, "A", _orders("A"), G.CAPS["A"], start_info={"code_hash": "h"})
        assert led.d["run"] == "A" and not led.d["spent"] and len(led.d["starts"]) == 1
        # stop rule 2 and the port checks: 404 screen passes apart in G-A, not in the cap of screened shots
        for _k in (1, 2):
            for _b in G.BASES:
                led.add_apart("rule2_f64", 1)
                led.add_apart("rule2_screen", 1)
                led.add_apart("port_check_screen", 100)
                led.add_apart("port_check_f64", 100)
        t = led.d["totals"]
        assert t["screen_passes_apart_not_in_the_cap"] == 404 == G.CAPS["A"]["screen_apart"]
        assert t["double_precision_passes"] == 404 and t["screened_shots"] == 0 and not led.d["spent"]
        # the cap of screened shots is the table: every block of the table fits, and not one more
        for o in _orders("A"):
            for b in G.BASES:
                for _i in range(o["shots_per_basis"] // 100000):
                    led.d["screened"][str(o["order"])][b] += 100000
        led.d["screened"]["2"]["Z"] -= 100000
        led.reserve_screened(2, "Z", 100000)
        assert led.screened_total() == 20000000 and led.d["spent"] and led.d["totals"]["screened_shots_left"] == 0
        assert _raises(GL.CapReached, led.reserve_screened, 1, "X", 1)
        assert _raises(GL.CapReached, led.reserve_screened, 2, "Z", 100000)
        # double precision: at most 40,000, every pass counted before it is made
        led.reserve_f64(1, "X", {"discordant": 300, "both_wrong": 30, "sample": 2300})
        assert led.f64_total() == 404 + 2630 and led.d["f64"]["1"]["X"]["both_wrong"] == 30
        assert _raises(GL.CapReached, led.reserve_f64, 2, "Z", {"sample": 40000 - 404 - 2630 + 1})
        led.reserve_f64(2, "Z", {"sample": 40000 - 404 - 2630})
        assert led.d["totals"]["double_precision_passes_left"] == 0
        assert _raises(GL.CapReached, led.add_apart, "port_check_f64", 1)
        assert _raises(ValueError, led.reserve_f64, 1, "X", {"rest": 1})
        # NVIDIA's module: 5 per row and basis, reserved in one write before the dump; the warm-up rows apart
        n = led.reserve_nvidia(1, 5200)
        assert n == 5 * 5200 * 2 + 4 and led.d["nvidia"]["1"]["X"] == {"rows": 5200, "passes": 26000, "warmup_rows": 2}
        assert _raises(GL.LedgerRefused, led.reserve_nvidia, 1, 5200)
        before = json.dumps(led.d["nvidia"], sort_keys=True)
        assert _raises(GL.CapReached, led.reserve_nvidia, 2, 35800)          # 52,004 + 358,004 > 410,000
        assert json.dumps(led.d["nvidia"], sort_keys=True) == before         # a refused reservation writes nothing
        led.reserve_nvidia(2, 35799)
        assert led.nvidia_total() == 52004 + 357994 <= 410000
        # a row that NVIDIA's driver repeats by itself is counted AFTER it was made and never refused
        assert led.count_nvidia_after(2, 9800, "an attempt made again") == 9800
        assert led.nvidia_total() > 410000 and led.d["nvidia_counted_after"][0]["beyond_the_cap"]
        assert led.count_nvidia_after(2, 0, "nothing") == 0 and len(led.d["nvidia_counted_after"]) == 1
        saved = _strict_json(path)
        assert saved["totals"]["passes_of_nvidias_module_counted_after_they_were_made"] == 9800
        # ONE RUN: a later start of the same run refuses, in the same folder and from the copy in the code dataset
        assert _raises(GL.LedgerRefused, GL.start, path, "A", _orders("A"), G.CAPS["A"])
        other = os.path.join(folder, "next")
        os.makedirs(other)
        new = os.path.join(other, G.LEDGER_NAME)
        assert _raises(GL.LedgerRefused, GL.start, new, "A", _orders("A"), G.CAPS["A"], prior_paths=[path])
        # the ledger of G-A does not refuse G-B (not shared), and is not carried into it
        ledb = GL.start(new, "B", _orders("B"), G.CAPS["B"], prior_paths=[path])
        assert ledb.f64_total() == 0 and ledb.d["prior"]["ledgers_of_other_runs_ignored"][0]["run"] == "A"
        assert ledb.d["caps"]["passes_of_nvidias_module"] == 1010000 and ledb.d["caps"]["screened_shots"] == 8000000
        # a start that drew no shot and handed no row to NVIDIA's code is not a run: its passes are carried, once
        ledb.add_apart("rule2_f64", 2)
        ledb.add_apart("port_check_f64", 200)
        third = os.path.join(folder, "third")
        os.makedirs(third)
        led3 = GL.start(os.path.join(third, G.LEDGER_NAME), "B", _orders("B"), G.CAPS["B"], prior_paths=[new, new])
        assert led3.f64_total() == 202 and len(led3.d["starts"]) == 2 and not led3.d["spent"]
        assert sum(1 for s in led3.d["starts"] if s.get("this_start")) == 1
        # a stop by stop rule 2 is a run even if no shot was drawn: the next start refuses
        led3.mark_spent("stopped by stop rule 2")
        fourth = os.path.join(folder, "fourth")
        os.makedirs(fourth)
        assert _raises(GL.LedgerRefused, GL.start, os.path.join(fourth, G.LEDGER_NAME), "B", _orders("B"), G.CAPS["B"],
                       prior_paths=[os.path.join(third, G.LEDGER_NAME)])
        # rows handed to NVIDIA's code spend a run too
        c_path = os.path.join(fourth, G.LEDGER_NAME)
        ledc = GL.start(c_path, "C", _orders("C"), G.CAPS["C"])
        ledc.reserve_nvidia(4, 256)
        assert ledc.d["spent"] and GL.read_state(c_path)["nvidia_rows"] == 512
        again = GL.load(c_path, "C", _orders("C"), G.CAPS["C"])
        assert again.nvidia_total() == 2 * (5 * 256 + 2) and _raises(GL.LedgerRefused, GL.load, c_path, "B", _orders("B"), G.CAPS["B"])
        # the technical test: a ledger of its own; nothing refuses it and it spends nothing
        t_path = os.path.join(folder, "t", G.LEDGER_NAME)
        os.makedirs(os.path.dirname(t_path))
        tc = G.plan_numbers("T")
        ledt = GL.start(t_path, "T", tc["orders"], tc["caps"], prior_paths=[path])
        for o in tc["orders"]:
            for b in G.BASES:
                ledt.reserve_screened(o["order"], b, 64)
                ledt.reserve_f64(o["order"], b, {"technical": 64})
            ledt.reserve_nvidia(o["order"], 256)
        assert not ledt.d["spent"] and ledt.screened_total() == 512 and ledt.nvidia_total() == 4 * 2 * (5 * 256 + 2)
        assert ledt.nvidia_total() <= tc["caps"]["nvidia"] and _raises(GL.CapReached, ledt.reserve_screened, 1, "X", 64)
        GL.start(t_path, "T", tc["orders"], tc["caps"])                      # a second start of G-T is not refused
        for text in (json.dumps(saved), open(os.path.join(SRC, "g_ledger.py"), encoding="utf-8").read()):
            for word in ("rule3_ledger", "s6_ledger", "s7_ledger", "f_ledger.json"):
                assert word not in text
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_pure_the_rows_of_the_file_handed_to_nvidias_code():
    """Plan section 2: the first row is the zero syndrome; the two bases get the same number of rows; the rows added
    are copies of shots of the same file; the first row that carries a shot decides."""
    plan = G.row_plan({"X": 5, "Z": 300})
    assert plan["n_rows"] == 301 and plan["bases"]["X"] == {"n_shots": 5, "copies": 295, "zero_rows": 1}
    assert plan["bases"]["Z"] == {"n_shots": 300, "copies": 0, "zero_rows": 1}
    assert G.row_plan({"X": 5, "Z": 7})["n_rows"] == 256 == G.NVIDIA_MIN_ROWS       # at least 256, as sessions 2 to 7
    assert G.row_plan({"X": 2600, "Z": 2590})["n_rows"] == 2601
    for n_shots, n_rows in ((5, 301), (300, 301), (64, 256), (1, 256)):
        shots = [G.row_shot(r, n_shots) for r in range(n_rows)]
        assert shots[0] == -1 and shots[1:n_shots + 1] == list(range(n_shots))
        assert all(0 <= s < n_shots for s in shots[1:]) and shots.count(-1) == 1
        for s in range(n_shots):
            rows = G.rows_of_shot(s, n_shots, n_rows)
            assert rows[0] == s + 1 and rows == [r for r in range(n_rows) if shots[r] == s]
        assert sorted(r for s in range(n_shots) for r in G.rows_of_shot(s, n_shots, n_rows)) == list(range(1, n_rows))
    assert [G.row_shot(r, 0) for r in range(4)] == [-1, -1, -1, -1]
    assert G.row_plan({"X": 0, "Z": 3})["bases"]["X"] == {"n_shots": 0, "copies": 0, "zero_rows": 256}
    assert _raises(G.PlanError, G.rows_of_shot, 5, 5, 301) and _raises(G.PlanError, G.row_plan, {})
    assert G.nvidia_passes(256) == (2560, 4) and G.nvidia_passes(5200) == (52000, 4)
    assert G.NVIDIA_PASSES_PER_ROW == 5 and len(G.VARIANTS) + len(G.RUNNERS) == 5
    assert G.VENDOR_RUN == "runner_compile1" and set(G.AS_SHIPPED_RUNS) == {"runner_compile1", "runner_compile0",
                                                                           "asshipped", "asshipped_nocompile"}
    # what the vendor step left for an order, before and after the mark of its end
    folder = _tmp()
    try:
        assert GV.status_of_orders(folder, [1, 2]) == {1: GS.V_NONE, 2: GS.V_NONE}
        GV.update_order(folder, 1, dump_rc="124")
        GV.update_order(folder, 2, status=GS.V_CAP)
        assert GV.status_of_orders(folder, [1, 2]) == {1: GS.V_NONE, 2: GS.V_CAP}
        st = GV.read_state(folder)
        st["phase_ended"] = True
        GV.write_state(folder, st)
        assert GV.status_of_orders(folder, [1, 2]) == {1: GS.V_INCOMPLETE, 2: GS.V_CAP}
        GV.update_order(folder, 1, compare_rc="124", compare_timed_out="1")
        assert GV.status_of_orders(folder, [1])[1] == GS.V_INCOMPLETE
        GV.update_order(folder, 1, compare_rc="1", compare_timed_out="0")
        assert GV.status_of_orders(folder, [1])[1] == GS.V_ERROR
        G.write_json_strict(os.path.join(folder, GV.file_names(1)["result"]), {"status": GS.V_HARD})
        assert GV.status_of_orders(folder, [1])[1] == GS.V_HARD
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    # rows that the driver passed again by itself (the rule of session 7)
    info = {"bases": {"X": {"variants": {"fp64": {"n_shots": 300, "error_of_the_attempt_on_cuda": "oom"},
                                         "asshipped": {"n_shots": 300, "torch_compile": True,
                                                       "error_of_the_attempt_with_the_configured_batch": "oom"},
                                         "asshipped_nocompile": {"n_shots": 300}}},
                      "Z": {"variants": {}}},
            "runner_unmodified": {"compile1": {"attempts": [{"method": "launcher", "status": "ok"}]}}}
    passes, found = GV.rows_passed_again(info, 300)
    assert passes == 2 * 300 + 301 and len(found) == 2
    assert GV.rows_passed_again({"bases": {"X": {"variants": {"fp64": {"n_shots": 300}}}}}, 300) == (0, [])


_CONFIG_TEXT = """# a made-up configuration in the form of the shipped one
model_id: 1          # the public model
distance: 7
n_rounds: 7
data:
  code_rotation: O1
  # the 25 parameters, chosen for p=0.003
  noise_model:
    p_prep_X: 0.002
    p_prep_Z: 0.002
    p_meas_X: 0.002
    p_meas_Z: 0.002   # measurement
    p_idle_cnot_X: 0.001
    p_idle_cnot_Y: 0.001
    p_idle_cnot_Z: 0.001
    p_idle_spam_X: 0.001996
    p_idle_spam_Y: 0.001996
    p_idle_spam_Z: 0.001996
%s
workflow:
  task: inference
""" % ("\n".join("    p_cnot_%s: 0.0002" % (k,) for k in ("IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY",
                                                         "YZ", "ZI", "ZX", "ZY", "ZZ")),)


def _rule(p):
    """The single-strength rule as circuit.noise_from_single_p and reports/01 give it (written again here)."""
    out = {}
    for k in GD.NOISE_KEYS:
        if k.startswith("p_cnot_"):
            out[k] = p / 15.0
        elif k.startswith("p_idle_cnot_"):
            out[k] = p / 3.0
        elif k.startswith("p_idle_spam_"):
            out[k] = (2.0 * p / 3.0) - (4.0 * p * p / 9.0)
        else:
            out[k] = p * (2.0 / 3.0)
    return out


def test_pure_the_added_configuration():
    """Plan section 2, "The configuration": the text of the shipped configuration with only the 25 lines of the noise
    parameters and the line of model_id changed; the two checks before writing."""
    assert len(GD.NOISE_KEYS) == 25 and len(set(GD.NOISE_KEYS)) == 25
    # values written so that they read back as the same numbers, never in exponent notation
    for v in (0.001, 0.0005, 0.000999, 0.0015 / 15.0, 0.001 / 15.0, 2.0 * 0.001 / 3.0 - 4e-6 / 9.0, 0.0, 1.0, 1e-07):
        t = GD.decimal_literal(v)
        assert float(t) == v and "e" not in t.lower() and "." in t, (v, t)
    assert _raises(GD.ConfigCheckFailed, GD.decimal_literal, 1.5)
    # (i) the rule reproduces the two shipped configurations to within 1e-12 ... and a multiple of them does not
    shipped3 = dict((k, round(v, 10)) for k, v in _rule(0.003).items())
    shipped6 = dict((k, round(v, 10)) for k, v in _rule(0.006).items())
    assert shipped3["p_idle_spam_X"] == 0.001996 and shipped6["p_idle_spam_X"] == 0.003984
    assert GD.check_rule_reproduces(_rule(0.003), shipped3, "config_public", 0.003) <= 1e-12
    assert GD.check_rule_reproduces(_rule(0.006), shipped6, "config_qec_decoder_r9_fp8", 0.006) <= 1e-12
    twice = dict((k, 2.0 * v) for k, v in shipped3.items())            # 0.003992, not 0.003984
    assert _raises(GD.ConfigCheckFailed, GD.check_rule_reproduces, twice, shipped6, "config_qec_decoder_r9_fp8", 0.006)
    assert _raises(GD.ConfigCheckFailed, GD.check_rule_reproduces, _rule(0.003), dict(shipped3, extra=1.0), "x", 0.003)
    short = dict(shipped3)
    del short["p_cnot_ZZ"]
    assert _raises(GD.ConfigCheckFailed, GD.check_rule_reproduces, _rule(0.003), short, "x", 0.003)
    # (ii) at the order's p the rule agrees with my circuit's rule to the 10 decimals of the circuits
    for p in (0.0015, 0.001):
        assert GD.check_rule_agrees_with_mine(_rule(p), _rule(p), p)
        scaled = dict((k, v * p / 0.003) for k, v in shipped3.items())  # the rule of the plan's fourth text
        assert _raises(GD.ConfigCheckFailed, GD.check_rule_agrees_with_mine, scaled, _rule(p), p)
    # the text: 26 lines change, every other byte stays
    for model_id, p in ((1, 0.0015), (4, 0.0015), (1, 0.001)):
        new, changed = GD.rewrite_config_text(_CONFIG_TEXT, _rule(p), model_id)
        old_lines, new_lines = _CONFIG_TEXT.split("\n"), new.split("\n")
        assert len(old_lines) == len(new_lines) and set(changed) == set(GD.NOISE_KEYS) | {"model_id"}
        differ = [i for i in range(len(old_lines)) if old_lines[i] != new_lines[i]]
        assert len(differ) == (25 if model_id == 1 else 26)
        assert new_lines[1] == "model_id: %d          # the public model" % (model_id,)
        assert "    p_meas_Z: %s   # measurement" % (GD.decimal_literal(_rule(p)["p_meas_Z"]),) in new_lines
        for key in GD.NOISE_KEYS:
            line = new_lines[changed[key][0] - 1]
            assert float(line.split(":")[1].split("#")[0]) == _rule(p)[key]
        assert "# the 25 parameters, chosen for p=0.003" in new and "distance: 7" in new
    # a configuration of another form is refused, not guessed
    for bad in (_CONFIG_TEXT.replace("    p_cnot_ZZ: 0.0002\n", ""),
                _CONFIG_TEXT + "    p_prep_X: 0.002\n",
                _CONFIG_TEXT.replace("model_id: 1", "  model_id: 1"),
                _CONFIG_TEXT.replace("p_prep_Z: 0.002", "p_prep_Z:")):
        assert _raises(GD.ConfigCheckFailed, GD.rewrite_config_text, bad, _rule(0.0015), 1)
    assert GD.differing_keys({"a": 1, "d": {"n": {"x": 1, "y": 2}}}, {"a": 2, "d": {"n": {"x": 1, "y": 3}}, "z": 0}) == \
        ["a", "d.n.y", "z"]
    # the driver's configuration choice knows only the added file, and any other choice ends the program
    died = []
    fake = types.SimpleNamespace(CANDIDATE_CONFIGS=("config_public", "x"),
                                 pick_config=lambda N, conf_dir, p: ("mine", None) if p == 0.0015 else ("config_public", p),
                                 die=lambda msg, code=1: died.append((msg, code)))
    GD.patch_choice(fake, "mine")
    assert fake.CANDIDATE_CONFIGS == ("mine",) and fake.pick_config(None, "conf", 0.0015) == ("mine", None) and not died
    fake.pick_config(None, "conf", 0.001)
    assert len(died) == 1 and died[0][1] == GD.EXIT_CHOICE
    # g_dump.py changes nothing of reference_dump.py and names no way around the launcher
    with open(os.path.join(SRC, "g_dump.py"), "r", encoding="utf-8") as f:
        text = f.read()
    assert "import reference_dump as rd" in text and "rd.main(list(rd_argv))" in text
    assert "run_inprocess" not in text and "run_surface" not in text


def _block(k, p, basis, i, shots, screen, d10_wrong, mw_right, s=0, c=0, n_in=0):
    """A made-up closed block: screen = the counts by the screen of 'pipeline wrong only', 'matcher wrong only' and
    'both wrong' (the rest of the shots are 'both right'); of the D10 shots d10_wrong have P64 wrong; of the shots
    on which the matcher is wrong mw_right have P64 right; s shots of S, c of them with P64 wrong."""
    n10s, n01s, n11s = screen
    screen = (shots - n10s - n01s - n11s, n10s, n01s, n11s)
    y = n01s + n11s
    groups = {"n10": d10_wrong, "n01": mw_right, "y": y, "n11": y - mw_right, "d10": n10s, "d01": n01s, "w": n11s,
              "s": s, "c": c, "t": 0, "shots": n10s + y + s}
    final = [shots - d10_wrong - y, d10_wrong, mw_right, y - mw_right]
    b = G.BASES.index(basis)
    return {"order": k, "p": p, "basis": basis, "basis_index": b, "block": i,
            "seed": G.block_seed(k, b, i, G.SELFCHECK_SEED_BASE), "shots": shots, "shots_sha256": "0" * 64,
            "status": "complete", "counts_by_the_screen": C.counts_dict(screen), "counts": C.counts_dict(final),
            "groups": groups, "zero_syndrome_shots": 0, "screen_in_margin_shots": n_in, "in_margin_both_right": n_in,
            "reevaluated": {"discordant": n10s + n01s, "both_wrong": n11s, "sample": s, "technical": 0},
            "changed": {"D": 0, "W": 0, "S": c}, "agreement_with_the_screen": None,
            "e_part": {"file": "E.npz", "sha256": "0" * 64, "rows": n10s + y + s},
            "seconds": {"screened": 50.0, "until_closed": 60.0}, "shots_per_second": shots / 50.0}


def _made_up_run(folder, run="A", ck_exit=0, stop=None, statuses=None, vendor=None, phase_ended=True,
                 blocks=None, technical_counts=False):
    """A made-up output folder of a run: the checkpoint, the ledger and what the vendor step left."""
    for k in (1, 2, 3, 4):                               # nothing of an earlier made-up run stays in the folder
        for name in ("result", "config"):
            if os.path.isfile(os.path.join(folder, GV.file_names(k)[name])):
                os.remove(os.path.join(folder, GV.file_names(k)[name]))
    cfg = GM.make_config(run, out=folder, net_specs={})
    ck = GM.new_checkpoint(cfg)
    ck["plan_sha256_found"] = G.PLAN_G_SHA256
    ck["versions"] = {"python": "3.11.0", "numpy": "2.0", "stim": "1.16.0", "pymatching": "2.4.0", "torch": "2.11.0+cu130"}
    ck["parts"] = [{"model": "fast", "d": 9, "T": 9, "orders": [int(k) for k in ck["order_of_ps"]], "margin": 0.0143,
                    "weights_sha256": "w", "screen": {"gpu_name": "Tesla T4", "settings": {"cuda_runtime": "13.0"}},
                    "rule2": {"fires": False, "cases": [1, 2]}, "port_check": {"passed": True, "inputs": 400}}]
    for key in ck["order_of_ps"]:
        ps = ck["ps"][key]
        ps["status"] = (statuses or {}).get(int(key), "complete")
        if ps["status"] == "cut":
            ps["cut_by"] = "its time limit"
        ps["seconds"] = 1234.0
        ps["blocks"] = list((blocks or {}).get(int(key), []))
        ps["shots_made"] = dict((b, sum(x["shots"] for x in ps["blocks"] if x["basis"] == b)) for b in G.BASES)
    ck["state"] = "running" if ck_exit is None else ("finished" if ck_exit in (0, 14) else "stopped")
    ck["exit_code"] = ck_exit
    ck["stop"] = stop
    G.write_json_strict(os.path.join(folder, G.CHECKPOINT_NAME), G.json_safe(ck))
    led = GL.GLedger(os.path.join(folder, G.LEDGER_NAME), run, cfg["orders"], cfg["caps"])
    led.d["starts"].append({"utc": "2026-11-27T00:00:00Z", "code_hash": "abc", "this_start": True})
    led.save()
    st = {"orders": {}, "phase_ended": bool(phase_ended)}
    for k, v in (vendor or {}).items():
        if isinstance(v, dict):
            G.write_json_strict(os.path.join(folder, GV.file_names(k)["result"]), G.json_safe(v))
            st["orders"][str(k)] = {"status": v.get("status")}
        else:
            st["orders"][str(k)] = {"status": v}
        G.write_json_strict(os.path.join(folder, GV.file_names(k)["config"]), {
            "file": "conf/%s.yaml" % (G.config_name(k),), "sha256": "c" * 64, "nvidia_commit": G.NVIDIA_COMMIT,
            "checks": {"(i)": True, "(ii)": True, "(iii)": True, "(iv)": True}})
    GV.write_state(folder, st)
    return ck


def _vendor_ok(n10, n01, c, y, d10, s, same=None, different=0):
    cnt = {"n10": n10, "n01": n01, "c": c, "y": y, "n11": y - n01, "d10": d10, "s": s, "shots": d10 + y + s}
    both = dict((rn, dict(cnt)) for rn in G.AS_SHIPPED_RUNS)
    both["64"] = dict(cnt)
    rows = d10 + y + s
    return {"status": GS.V_OK, "has_vendor_outcomes": True, "check_failed": False, "hard": [], "incomplete": [],
            "defect": [], "errors": [], "n_rows": 1 + rows, "counts": {"both": both, "per_basis": {}},
            "vendor_outcome_against_mine": {"rows_of_shots": rows, "same": rows - different if same is None else same,
                                            "different": different},
            "decisions_differing_inside_the_margin_by_run": {"asshipped": 3},
            "listed": {"four_runs_disagree": [], "copies_disagree": []}, "bases": {}, "runs": {},
            "rows_per_second": {"fp64/X": 55.5, "runner_compile1 (both bases; its start-up and compilation included)": 12.0}}


def _blocks_a(n10_1=60, n01_1=20):
    """Order 1: (n10, n01) as given by the screen and by my double precision; order 2: 30 against 8."""
    return {1: [_block(1, 0.0015, "X", 0, 100000, (n10_1 // 2, n01_1 // 2, 6), n10_1 // 2, n01_1 // 2, 400, 0, 4000),
                _block(1, 0.0015, "Z", 0, 100000, (n10_1 - n10_1 // 2, n01_1 - n01_1 // 2, 4),
                       n10_1 - n10_1 // 2, n01_1 - n01_1 // 2, 410, 0, 4100)],
            2: [_block(2, 0.001, "X", 0, 100000, (15, 4, 1), 15, 4, 250, 0, 2500),
                _block(2, 0.001, "Z", 0, 100000, (15, 4, 1), 15, 4, 260, 0, 2600)]}


def test_pure_the_summary_from_made_up_files():
    """G_SUMMARY.txt and g_results.json for each way a run can end (plan sections 4 and 5)."""
    folder = _tmp()
    try:
        # (1) G-A, both orders complete with the vendor's outcomes: order 1 confirmed, order 2 confirmed
        blocks = _blocks_a()
        _made_up_run(folder, "A", 0, blocks=blocks,
                     vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810, different=2), 2: _vendor_ok(30, 8, 0, 10, 30, 510)})
        assert SUM.summarize(folder, status="self-check") == 0
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        o1, o2 = res["orders"]["1"], res["orders"]["2"]
        assert o1["decision"]["outcome"] == "G.01" and o2["decision"]["outcome"] == "G.01"
        assert (o1["pairs"]["pairs"]["a"]["n10"], o1["pairs"]["pairs"]["a"]["n01"]) == (60, 20)
        assert (o1["pairs"]["pairs"]["c"]["n10"], o1["pairs"]["pairs"]["c"]["n01"]) == (59, 21)
        assert o1["n_in"] == 8100 and o1["s"] == 810 and o1["pairs"]["pairs"]["d"]["n10"] == 59 + 10
        assert o1["both"]["counts"] == {"both_right": 200000 - 60 - 30, "pipeline_wrong_only": 60,
                                        "matcher_wrong_only": 20, "both_wrong": 10}
        assert o1["shots_given_to_nvidias_code"] == 60 + 30 + 810
        assert "G.01, order 1: CONFIRMED" in text and "was wrong on 59 shots on which PyMatching alone was right" in text
        assert "right on 21 of the 30 shots" in text and "G.04, order 1" in text and "G.06" in text
        assert "made 70 logical errors and PyMatching alone 30" in text and res["exit_code"] == 0
        assert G.PLAN_G_SHA256 in text and G.PLAN_G_FIRST_TEXT_SHA256 in text and "THIS START" in text
        assert "against session 1" in text and res["versions"]["compared_with_session_1"]["torch_differs"] is False
        for which in ("X", "Z", "both"):
            json.dumps(o1[which]["statistics"], allow_nan=False)
        assert len(o1["pairs_c_and_d_with_the_three_other_as_shipped_runs"]) == 3
        # (2) order 2 without the vendor's outcomes (NVIDIA's code did not complete): G.07 with the plan's words
        _made_up_run(folder, "A", 0, blocks=blocks, vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810), 2: GS.V_INCOMPLETE})
        assert SUM.summarize(folder) == 0
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert res["orders"]["1"]["decision"]["outcome"] == "G.01" and res["orders"]["2"]["decision"]["outcome"] == "G.07"
        assert "gave no result" in text and GS.WORDS_NOT_A_CONFIRMATION in text and "G.07, order 2: NO RESULT" in text
        assert not res["orders"]["2"]["pairs"]["pairs"]["c"]["available"]
        # (3) the vendor's outcome does not reject in order 1: not confirmed, with the pairs named and the power
        _made_up_run(folder, "A", 14, statuses={2: "cut"}, blocks=blocks,
                     vendor={1: _vendor_ok(30, 21, 0, 30, 60, 810), 2: _vendor_ok(30, 8, 0, 10, 30, 510)})
        assert SUM.summarize(folder) == 14
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert res["orders"]["1"]["decision"]["outcome"] == "G.02" and "did not confirm it" in text
        assert "pairs that did not reject with n10 > n01: c, d" in text
        assert "may not explain a failed confirmation by sample size" in text
        assert "for the vendor's code: on the" in text            # with G.02 the vendor's sentence is given too
        assert res["orders"]["2"]["decision"]["outcome"] == "G.01" and "[CUT: " in text and "was not reached" in text
        # (4) a failed check on the rows of order 2: exit 11, G.07 for EVERY order of the run
        hard = {"status": GS.V_HARD, "hard": ["REAL DIFFERENCE (rule 1b) order 2 basis X asshipped: 3 decisions"],
                "incomplete": [], "defect": [], "errors": [], "check_failed": True}
        _made_up_run(folder, "A", 0, blocks=blocks, vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810), 2: hard})
        assert SUM.summarize(folder) == 11
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert [res["orders"][k]["decision"]["outcome"] for k in ("1", "2")] == ["G.07", "G.07"]
        assert "FOR EVERY ORDER OF THIS RUN, AND NOTHING ELSE" in text and "HARD: REAL DIFFERENCE (rule 1b)" in text
        assert "CONFIRMED" not in text.replace("NOT CONFIRMED", "")
        # (5) a DEFECT of the measurement, an unexpected error, exit 15: no sentence survives
        for code, stop in ((10, {"reason": "DEFECT: the rows do not correspond", "kind": G.STOP_DEFECT}),
                           (10, {"reason": "ERROR:\nTraceback", "kind": G.STOP_SIGNAL}),
                           (15, {"reason": "the screen disagrees", "kind": G.STOP_SCREEN})):
            _made_up_run(folder, "A", code, stop=stop, statuses={2: "stopped"}, blocks=blocks,
                         vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810)})
            assert SUM.summarize(folder) == code
            res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
            assert [res["orders"][k]["decision"]["outcome"] for k in ("1", "2")] == ["G.07", "G.07"], (code, stop)
            assert not any(res["orders"][k]["decision"]["supports_a_sentence"] for k in ("1", "2"))
        # (6) exit 10 by the cap of double-precision passes in order 2: order 1, complete with the vendor's
        #     outcomes, keeps its sentences; order 2 gets G.07
        _made_up_run(folder, "A", 10, stop={"reason": "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED", "kind": G.STOP_CAP_F64},
                     statuses={2: "stopped"}, blocks=blocks, vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810)})
        assert SUM.summarize(folder) == 10
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        assert [res["orders"][k]["decision"]["outcome"] for k in ("1", "2")] == ["G.01", "G.07"]
        # (7) the notebook killed from outside during the measurement (the checkpoint still says 'running')
        _made_up_run(folder, "A", None, statuses={1: "complete", 2: "running"}, blocks=blocks, phase_ended=False)
        assert SUM.summarize(folder) == 10
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        assert res["stop_kind"] == G.STOP_KILLED and all(res["orders"][k]["decision"]["outcome"] == "G.07" for k in ("1", "2"))
        # (8) the notebook killed during the vendor step: no mark of its end
        _made_up_run(folder, "A", 0, blocks=blocks, phase_ended=False)
        assert SUM.summarize(folder) == 10
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        assert res["stop_kind"] == G.STOP_KILLED
        # the checks on the rows were not all made: no count of our implementation is given with the G.07
        for k in ("1", "2"):
            assert res["orders"][k]["decision"]["outcome"] == "G.07"
            assert not res["orders"][k]["decision"]["counts_of_our_implementation_given"]
        # (9) G-B: only the vendor's outcomes are missing and no check failed: G.03 in our implementation only
        b3 = {3: [_block(3, 0.0015, "X", 0, 100000, (20, 4, 1), 20, 4, 0, 0, 0),
                  _block(3, 0.0015, "Z", 0, 100000, (20, 4, 1), 20, 4, 0, 0, 0)]}
        _made_up_run(folder, "B", 0, blocks=b3, vendor={3: GS.V_INCOMPLETE})
        assert SUM.summarize(folder) == 0
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        d3 = res["orders"]["3"]["decision"]
        assert (d3["outcome"], d3["word"]) == ("G.03", "more") and d3["in_our_implementation_only"]
        assert "IN OUR IMPLEMENTATION ONLY" in text and GS.WORDS_OURS_ONLY in text and "NO SHOT WAS SAMPLED" in text
        # (10) G-C, 'fewer' with the vendor's outcomes: said of our implementation; not established for NVIDIA's
        b4 = {4: [_block(4, 0.0015, "X", 0, 100000, (4, 20, 1), 4, 20, 100, 0, 1000),
                  _block(4, 0.0015, "Z", 0, 100000, (4, 20, 1), 4, 20, 100, 0, 1000)]}
        _made_up_run(folder, "C", 0, blocks=b4, vendor={4: _vendor_ok(8, 40, 0, 42, 8, 200)})
        assert SUM.summarize(folder) == 0
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert "G.03, order 4: FEWER" in text and GS.WORDS_FEWER_NOT_ESTABLISHED in text
        assert SUM.SCOPE_ORDER4 in text and "for NVIDIA's program: pair (c)" in text
        # (11) no checkpoint at all: a start that drew nothing
        empty = os.path.join(folder, "empty")
        os.makedirs(empty)
        assert SUM.summarize(empty) == 10 and "is not a run and may be sent again" in open(
            os.path.join(empty, G.SUMMARY_NAME), encoding="utf-8").read()
        # (12) THE TECHNICAL TEST: the chain ran, the result of every stopping check, rows per second; NOTHING by
        #      decoder
        tb = {}
        for o in G.technical_orders():
            tb[o["order"]] = []
            for b in G.BASES:
                blk = _block(o["order"], o["p"], b, 0, 64, (0, 0, 0), 0, 0)
                blk.update({"counts": None, "counts_by_the_screen": None, "groups": None, "changed": None,
                            "reevaluated": {"discordant": 0, "both_wrong": 0, "sample": 0, "technical": 64}})
                tb[o["order"]].append(blk)
        tv = dict((k, dict(_vendor_ok(0, 0, 0, 0, 0, 0), counts=None, technical_test=True,
                           bases={"X": {"circuit_is_mine": True, "rows_whose_network_input_differs": 0}}))
                  for k in (1, 2, 3, 4))
        _made_up_run(folder, "T", 0, blocks=tb, vendor=tv)
        assert SUM.summarize(folder) == 0
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert res["technical_test_result"]["the_chain_ran"] and "THE TECHNICAL TEST G-T" in text
        assert "rows per second of each of NVIDIA's five runs" in text and "the result of every stopping check" in text
        assert "basis X, rule 1a: NVIDIA's circuit is mine" in text and "NO COUNT OF LOGICAL ERRORS BY DECODER" in text
        for word in ("n10", "n01", "pipeline wrong only", "matcher wrong only", "logical errors, pipeline", "G.01",
                     "G.02", "G.03", "G.07", "sign test", "ratio of the two rates"):
            assert word not in text, "the report of the technical test holds %r" % (word,)
        for per in res["orders"].values():
            assert "pairs" not in per and "decision" not in per and "statistics" not in per["both"]
        tv[3] = {"status": GS.V_HARD, "hard": ["CIRCUIT (rule 1a) order 3 basis X"], "incomplete": [], "defect": [],
                 "errors": [], "check_failed": True}
        _made_up_run(folder, "T", 0, blocks=tb, vendor=tv)
        assert SUM.summarize(folder) == 11
        assert "G does not run" in open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        # (13) reports/51 B1: one of MY OWN programs of the vendor step fails (make-file or reserve, exit 1) and leaves
        #      no result: an unexpected error of a program, G.07 for EVERY order of the run -- the other order does
        #      not keep its G.01, and an order 3 does not get "G.03 in our implementation only"
        for key in ("file_rc", "reserve_rc"):
            _made_up_run(folder, "A", 0, blocks=blocks, vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810), 2: GS.V_NONE})
            st = GV.read_state(folder)
            st["orders"]["2"] = {key: "1", key.replace("_rc", "_timed_out"): "0"}
            GV.write_state(folder, st)
            assert SUM.summarize(folder) == 10, key
            res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
            assert res["stop_kind"] == G.STOP_ERROR and res["orders"]["2"]["vendor_status"] == GS.V_ERROR
            assert [res["orders"][k]["decision"]["outcome"] for k in ("1", "2")] == ["G.07", "G.07"], key
            _made_up_run(folder, "B", 0, blocks=b3, vendor={3: GS.V_NONE})
            st = GV.read_state(folder)
            st["orders"]["3"] = {key: "1"}
            GV.write_state(folder, st)
            assert SUM.summarize(folder) == 10
            d3 = _strict_json(os.path.join(folder, G.RESULTS_NAME))["orders"]["3"]["decision"]
            assert d3["outcome"] == "G.07" and not d3["in_our_implementation_only"], key
        # ... while the comparison running out of its minutes is NVIDIA's code not completing (reading 11)
        _made_up_run(folder, "B", 0, blocks=b3, vendor={3: GS.V_NONE})
        st = GV.read_state(folder)
        st["orders"]["3"] = {"compare_rc": "124", "compare_timed_out": "1"}
        GV.write_state(folder, st)
        assert SUM.summarize(folder) == 0
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        assert res["orders"]["3"]["decision"]["outcome"] == "G.03" and res["orders"]["3"]["decision"]["in_our_implementation_only"]
        assert "why the order has no vendor's outcomes" in open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        # (14) reports/51 M1: a refused start is NOT A RUN: no outcome is decided, nothing says "gave no result"
        _made_up_run(folder, "A", 10, stop={"reason": "REFUSED: the weight file's SHA-256 differs", "kind": G.STOP_REFUSED},
                     statuses={1: "not started", 2: "not started"}, blocks={})
        assert SUM.summarize(folder) == 10
        res = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert not res["a_run"] and "A REFUSED START: not a run" in text and "gave no result" not in text
        assert all(res["orders"][k]["decision"]["outcome"] is None for k in ("1", "2")) and "G.07" not in text
        _made_up_run(folder, "A", 10, stop={"reason": "REFUSED: run G-A was already made", "kind": G.STOP_REFUSED},
                     statuses={1: "not started", 2: "not started"}, blocks={})
        assert SUM.summarize(folder) == 10
        assert "this run was already made" in open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        # (15) reports/51 m2: an order cut before its first block has no shot: G.07, and it is not sent to NVIDIA
        _made_up_run(folder, "B", 14, statuses={3: "cut"}, blocks={3: []})
        assert GM.vendor_orders(folder) == [] and SUM.eligible_orders(_strict_json(os.path.join(folder, G.CHECKPOINT_NAME))) == []
        assert SUM.summarize(folder) == 14
        d3 = _strict_json(os.path.join(folder, G.RESULTS_NAME))["orders"]["3"]["decision"]
        assert d3["outcome"] == "G.07" and "no shot was made" in d3["why"] and not d3["in_our_implementation_only"]
        # (16) reports/51 m7: no checkpoint, but the ledger of the folder is that of a spent run: a run, G.07
        spent = os.path.join(folder, "spent")
        os.makedirs(spent)
        ls = GL.GLedger(os.path.join(spent, G.LEDGER_NAME), "A", G.plan_orders("A"), G.plan_numbers("A")["caps"])
        ls.mark_spent("a block of the table was written")
        assert SUM.summarize(spent) == 10
        t16 = open(os.path.join(spent, G.SUMMARY_NAME), encoding="utf-8").read()
        assert "THE LEDGER OF THIS FOLDER IS THAT OF A SPENT RUN" in t16 and "may be sent again" not in t16
        # (17) every G.07 order carries its own marker in the table of counts
        _made_up_run(folder, "A", 0, blocks=blocks, vendor={1: _vendor_ok(59, 21, 1, 30, 60, 810), 2: GS.V_INCOMPLETE})
        SUM.summarize(folder)
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert text.count("OUTCOME G.07 ('no result'): the numbers of this order") == 1
        assert "basis X alone (" in text and "basis Z alone (" in text          # the pairs per basis, descriptive
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_pure_who_failed_and_what_a_run_is():
    """reports/51 M2 and reports/52 M1, M5: exit 15 spends the run; the comparison says who failed; git status."""
    folder = _tmp()
    try:
        # exit 15 before any block (the port check): a run (plan section 7, reading 22); a later start refuses
        cfg = GM.make_config("A", out=folder, net_specs={})
        ck = GM.new_checkpoint(cfg)
        path = os.path.join(folder, G.LEDGER_NAME)
        led = GL.start(path, "A", cfg["orders"], cfg["caps"])
        GM._finish(cfg, ck, os.path.join(folder, G.CHECKPOINT_NAME), {"ledger": led, "m": None}, G.EXIT_SCREEN,
                   "the screen disagrees with my copy in the port check", G.STOP_SCREEN)
        assert GL.read_state(path)["spent"] and GM.prior_check("A", folder, []) == 3
        # a refused start spends nothing
        other = os.path.join(folder, "refused")
        os.makedirs(other)
        led2 = GL.start(os.path.join(other, G.LEDGER_NAME), "A", cfg["orders"], cfg["caps"])
        GM._finish(cfg, GM.new_checkpoint(cfg), os.path.join(other, G.CHECKPOINT_NAME), {"ledger": led2, "m": None},
                   G.EXIT_STOPPED, "REFUSED: a version differs", G.STOP_REFUSED)
        assert not GL.read_state(os.path.join(other, G.LEDGER_NAME))["spent"] and GM.prior_check("A", other, []) == 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    # the comparison, on a dump that ended in OUR driver (no MANIFEST, no case.json, the guard): an error of a
    # program; on a dump that ran out of its minutes: NVIDIA's code did not complete (plan section 7, reading 20)
    folder = _tmp()
    try:
        cfg = GM.make_config("B", out=folder, net_specs={})
        ck = GM.new_checkpoint(cfg)
        G.write_json_strict(os.path.join(folder, G.CHECKPOINT_NAME), G.json_safe(ck))
        G.write_json_strict(os.path.join(folder, GV.file_names(3)["index"]), {
            "n_rows": 256, "file_sha256": "x", "case": "fast_d11_T11_p0.0015", "config_name": "c", "bases": {}})
        with open(os.path.join(folder, GV.file_names(3)["npz"]), "wb") as f:
            f.write(b"x")
        dump = os.path.join(folder, "nvidia_k3")
        os.makedirs(dump)
        cases = ((None, None, GS.V_DEFECT),)        # the file is not the one of its index: a DEFECT before anything
        for rc, timed, want in cases:
            assert GV.compare(folder, 3, dump, rc, timed) == GV.EXIT_DEFECT
        G.write_json_strict(os.path.join(folder, GV.file_names(3)["index"]), {
            "n_rows": 256, "file_sha256": G.sha256_file(os.path.join(folder, GV.file_names(3)["npz"])),
            "case": "fast_d11_T11_p0.0015", "config_name": "c", "bases": {}})
        # without the record of the added configuration (written by my set-up) the failure is my programs'
        assert GV.compare(folder, 3, dump, "124", "1") == GV.EXIT_ERROR
        G.write_json_strict(os.path.join(folder, GV.file_names(3)["config"]), {"file": "conf/c.yaml"})
        for rc, timed, want in (("3", "0", GS.V_ERROR), ("1", "0", GS.V_ERROR), ("2", "0", GS.V_ERROR),
                                ("124", "1", GS.V_INCOMPLETE), ("137", "1", GS.V_INCOMPLETE),
                                ("125", "0", GS.V_INCOMPLETE), ("137", "0", GS.V_ERROR)):
            GV.compare(folder, 3, dump, rc, timed)
            got = _strict_json(os.path.join(folder, GV.file_names(3)["result"]))
            assert got["status"] == want, (rc, timed, got)
            if want == GS.V_ERROR:
                assert "MY OWN PROGRAMS" in got["errors"][0] or rc == "3"
        # a MANIFEST but no case.json, the dump not out of its minutes: our driver crashed before NVIDIA's runs
        G.write_json_strict(os.path.join(dump, "MANIFEST.json"), {
            "shots_file_sha256": G.sha256_file(os.path.join(folder, GV.file_names(3)["npz"])),
            "nvidia_commit": G.NVIDIA_COMMIT, "shots": 256, "no_zero_row": True,
            "problems": ["case fast_d11_T11_p0.0015 crashed: ValueError: the shots file is refused"]})
        GV.compare(folder, 3, dump, "2", "0")
        assert _strict_json(os.path.join(folder, GV.file_names(3)["result"]))["status"] == GS.V_ERROR
        GV.compare(folder, 3, dump, "124", "1")
        assert _strict_json(os.path.join(folder, GV.file_names(3)["result"]))["status"] == GS.V_INCOMPLETE
        # the dump was not made on the file's rows only: my run script's arguments, not NVIDIA's code
        man = _strict_json(os.path.join(dump, "MANIFEST.json"))
        G.write_json_strict(os.path.join(dump, "MANIFEST.json"), dict(man, no_zero_row=False))
        GV.compare(folder, 3, dump, "124", "1")
        assert _strict_json(os.path.join(folder, GV.file_names(3)["result"]))["status"] == GS.V_ERROR
        # a failure of my own program already noted counts even before the end mark of the vendor step
        os.remove(os.path.join(folder, GV.file_names(3)["result"]))
        st = GV.read_state(folder)
        st["phase_ended"] = False
        st["orders"] = {"3": {"file_rc": "1", "file_timed_out": "0"}, "4": {"dump_rc": "2"}}
        GV.write_state(folder, st)
        assert GV.status_of_orders(folder, [3, 4]) == {3: GS.V_ERROR, 4: GS.V_NONE}
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    # the summary reads the exit code of a step from steps.tsv when its note could not be written (reports/54 m-b)
    folder = _tmp()
    try:
        b3 = {3: [_block(3, 0.0015, "X", 0, 100000, (20, 4, 1), 20, 4, 0, 0, 0),
                  _block(3, 0.0015, "Z", 0, 100000, (20, 4, 1), 20, 4, 0, 0, 0)]}
        _made_up_run(folder, "B", 0, blocks=b3, vendor={3: GS.V_NONE})
        with open(os.path.join(folder, "steps.tsv"), "w", encoding="utf-8") as f:
            f.write("03_measure\t0\t100\n04a_file_k3\t1\t3\n")
        assert SUM.summarize(folder) == 10
        assert _strict_json(os.path.join(folder, G.RESULTS_NAME))["orders"]["3"]["decision"]["outcome"] == "G.07"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    # "no file of NVIDIA's code is changed" (plan section 2): git status after the configurations were added
    J = GD.judge_git_status
    ok = J("?? conf/config_ideaA_g_order3.yaml\n!! code/qec/__pycache__/\n?? outputs/\n", ["config_ideaA_g_order3"])
    assert ok["refused"] == [] and ok["added_files_seen"] == ["conf/config_ideaA_g_order3.yaml"]
    assert J("!! conf/config_ideaA_g_order3.yaml\n", ["config_ideaA_g_order3"])["refused"] == []   # an ignored file
    for status in (" M conf/config_public.yaml\n?? conf/config_ideaA_g_order3.yaml\n",
                   "?? conf/config_ideaA_g_order3.yaml\nM  code/evaluation/inference.py\n",
                   "?? conf/config_ideaA_g_order3.yaml\n?? conf/other.yaml\n",
                   "?? conf/config_ideaA_g_order3.yaml\n?? code/qec/sitecustomize.py\n",
                   "", "git failed (128): not a git repository"):
        assert J(status, ["config_ideaA_g_order3"])["refused"], status
    # the collector leaves out what NVIDIA's code wrote, by path, in the technical test (and only when asked)
    if os.path.join(ROOT, "vm") not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "vm"))
    import collect_small_results as CSR
    root, dest = _tmp(), _tmp()
    try:
        for rel in ("G_SUMMARY.txt", "logs/03_measure.log", "logs/04c_dump_k1.log", "nvidia_k1/x/case.json",
                    "nvidia_k1/launcher_compile1.log"):
            os.makedirs(os.path.dirname(os.path.join(root, rel)) or root, exist_ok=True)
            with open(os.path.join(root, rel), "w", encoding="utf-8") as f:
                f.write("1 logical errors (PyMatching alone: 0)\n")
        s = CSR.collect([("m", root)], dest, exclude_paths=("nvidia_k*/*", "logs/04c_*"))
        copied = sorted(os.path.relpath(os.path.join(dp, n), dest).replace(os.sep, "/")
                        for dp, _d, fs in os.walk(dest) for n in fs if dp != dest)
        assert copied == ["m/G_SUMMARY.txt", "m/logs/03_measure.log"], copied
        assert s["files_not_copied"] == 3 and s["excluded_path_patterns"] == ["nvidia_k*/*", "logs/04c_*"]
        s2 = CSR.collect([("m", root)], _tmp())
        assert s2["files_copied"] == 5                    # without the option nothing changes
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(dest, ignore_errors=True)


def test_pure_the_run_script_and_the_notebooks():
    sh = os.path.join(ROOT, "vm", "run_measure_g.sh")
    assert os.path.isfile(sh), "vm/run_measure_g.sh is missing"
    with open(sh, "r", encoding="utf-8") as f:
        text = f.read()
    assert "\r" not in text, "vm/run_measure_g.sh has Windows line ends: bash would refuse it"
    for word in ('"${SRC}/g_measure.py" plan-pin', 'PLAN_FILE="${AUDIT_DIR}/PLAN_MEDIDA_G.md"', "rules_gate.py",
                 'MY_CUBLAS="CUBLAS_WORKSPACE_CONFIG=:4096:8"', "env -u CUBLAS_WORKSPACE_CONFIG", "prior-check",
                 "MIN_GPU_CAPABILITY_MAJOR=7", "MIN_GPU_CAPABILITY_MINOR=5",
                 "tests/test_measure_g.py", "IDEA_A_SETUP_PART=nvidia", "g_dump.py\" add-configs", "g_dump.py\" dump",
                 "--runner launcher", "--no-zero-row", "--calib-shots 0", "--variants fp64,asshipped,asshipped_nocompile",
                 '--logit-shots "${N_ROWS}"', "g_vendor.py\" make-file", "g_vendor.py\" reserve", "g_vendor.py\" compare",
                 "g_vendor.py\" passes", "g_vendor.py\" end-phase", "summarize", "--step-end-epoch \"${STEP_END}\"",
                 "STEP_END=$(( $(date +%s) + 60 * L_MEASURE ))", "CAP_END=$(( T_SESSION + 60 * ( SESSION_CAP_MIN - LIMIT_SUMMARY ) ))",
                 "g_prior", G.NVIDIA_COMMIT, G.MODELS["fast"]["sha256"], G.MODELS["accurate"]["sha256"],
                 "SESSION_CAP_MIN", "vendor-orders"):
        assert word in text, "vm/run_measure_g.sh lacks %r" % (word,)
    for word in ("--runner auto", "--runner inprocess", "--public", "--resume", "confirm_hits.py"):
        assert word not in text, "vm/run_measure_g.sh holds %r" % (word,)
    # the minutes of the script are those of the plan
    for run in ("A", "B", "C"):
        m = G.MINUTES[run]
        assert "DUMP_MIN_%s=%d" % (run, m["dump"]) in text
    for name, value in (("SETUP_WINDOW_MIN", G.SETUP_WINDOW_MIN), ("LIMIT_01_BASE", G.LIMIT_SELFCHECK_BASE_MIN),
                        ("LIMIT_01_G", G.LIMIT_SELFCHECK_G_MIN), ("NV_SETUP_MIN", 15), ("BEFORE_SHOTS_MIN", 10),
                        ("NV_COMPARE_MIN", 15), ("LIMIT_SUMMARY", 10), ("BLOCKS_IN_PROGRESS_MIN", G.BLOCKS_IN_PROGRESS_MIN)):
        assert "%s=%d" % (name, value) in text, "vm/run_measure_g.sh: %s is not %d" % (name, value)
    assert "ORDER_LIMITS_A=$(( 115 + 265 ))" in text and "ORDER_LIMITS_B=360" in text and "ORDER_LIMITS_C=360" in text
    kaggle = os.path.dirname(ROOT)
    entry_bodies = {}
    for folder, script, gpu in (("notebook_g_a", "ideaA_measure_g_a.py", True), ("notebook_g_b", "ideaA_measure_g_b.py", True),
                                ("notebook_g_c", "ideaA_measure_g_c.py", True), ("notebook_g_t", "ideaA_measure_g_t.py", True),
                                ("notebook_g_selfcheck", "selfcheck_g.py", False)):
        meta_path = os.path.join(kaggle, folder, "kernel-metadata.json")
        if not os.path.isfile(meta_path):
            print("INFO %s is not on this machine (the notebooks are not part of the code dataset)" % (folder,))
            continue
        meta = _strict_json(meta_path)
        assert meta["is_private"] is True and meta["code_file"] == script and meta["enable_gpu"] is gpu
        assert meta["dataset_sources"] == ["KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights", "KAGGLE_ACCOUNT/ideaa-decoder-audit-code"]
        assert meta["enable_internet"] is True and (meta.get("machine_shape") == "NvidiaTeslaT4") == gpu
        with open(os.path.join(kaggle, folder, script), "r", encoding="utf-8") as f:
            body = f.read()
        assert "--public" not in body and "token" not in body.lower().replace("tokenize", "")
        if gpu:
            run = folder[-1].upper()
            assert 'RUN = "%s"' % (run,) in body and "run_measure_g.sh" in body
            # nothing of NVIDIA's repository comes back with the small results: the collector is never given the whole
            # work folder (NVIDIA's clone is under it), and the launcher's copies of the configuration are left out
            assert '"work=" + work' not in body, "%s: the collector would walk NVIDIA's clone" % (script,)
            assert 'COLLECT_EXCLUDE = ("*.yaml", "*.yml")' in body and '"--exclude", pat' in body
            assert '"%s=%s" % (OUT_DIR_NAME, os.path.join(work, OUT_DIR_NAME))' in body
            entry_bodies[run] = body.replace('RUN = "%s"' % (run,), 'RUN = "?"')
    assert len(set(entry_bodies.values())) <= 1, "the entry files of G-T, G-A, G-B and G-C differ in more than RUN"
    steps = os.path.join(kaggle, "PASOS_KAGGLE_G.md")
    if os.path.isfile(steps):
        with open(steps, "r", encoding="utf-8") as f:
            body = f.read()
        assert "--public" not in body and G.PLAN_G_SHA256 in body and "g_prior" in body


def test_pure_no_ledger_of_rule_3_or_of_f_is_named():
    """Plan section 3: 'The ledgers of rule 3 and of F are not read, written or changed.'"""
    names = ["g_core.py", "g_stats.py", "g_ledger.py", "g_measure.py", "g_vendor.py", "g_dump.py", "g_summary.py"]
    paths = [os.path.join(SRC, n) for n in names] + [os.path.join(ROOT, "vm", "run_measure_g.sh")]
    for path in paths:
        assert os.path.isfile(path), "%s is missing" % (path,)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for word in ("rule3_ledger", "s6_ledger", "s7_ledger", "f_ledger.json", "f_checkpoint.json", "C.LEDGER_NAME",
                     "confirm_hits.confirm", "import confirm_hits", "f_prior"):
            assert word not in text, "%s names %r" % (os.path.basename(path), word)
    assert G.LEDGER_NAME == "g_ledger.json" != C.LEDGER_NAME and G.CHECKPOINT_NAME != C.CHECKPOINT_NAME


# ----------------------------------------------------------------------------
# REAL tests (numpy, stim, pymatching, torch; random networks; the self-checks' seeds; nothing of NVIDIA)
# ----------------------------------------------------------------------------

SMALL_NET = {"kind": "random", "seed": 20261126, "shapes": [4, 12, 12, 4]}
SIX_CONV_NET = {"kind": "random", "seed": 20261127, "shapes": [4, 8, 8, 8, 8, 8, 4]}     # six convolutions, as Accurate
BAD_RULE2_NET = {"kind": "random", "seed": 20261126, "shapes": [4, 12, 12, 4], "bias": 0.6}
_REAL = {}


def _real():
    if not _REAL:
        g = GM.heavy()
        _REAL.update(g)
    return _REAL


def _exact_circuit_text(c):
    """The text of a stim.Circuit with every argument written in full (repr of the double), so that it parses back
    to exactly the same circuit; Stim's own printing shortens arguments.  Used by the stand-in dump only."""
    import stim
    lines = []
    for inst in c:
        if isinstance(inst, stim.CircuitRepeatBlock):
            lines.append("REPEAT %d {" % (inst.repeat_count,))
            lines.append(_exact_circuit_text(inst.body_copy()))
            lines.append("}")
            continue
        line = str(inst)
        args = inst.gate_args_copy()
        if args:
            head, rest = line.split("(", 1)
            text_args = [str(int(a)) if float(a).is_integer() else repr(float(a)) for a in args]
            line = "%s(%s)%s" % (head, ", ".join(text_args), rest.split(")", 1)[1])
        lines.append(line)
    return "\n".join(lines)


def _orders_small(d=9, model="fast", ps=(0.004, 0.003), shots=400, limit=60.0, run="A"):
    return [{"order": i + 1, "run": run, "model": model, "d": d, "T": d, "p": p, "shots_per_basis": shots,
             "limit_min": limit, "role": "test"} for i, p in enumerate(ps)]


def _cfg(folder, run="A", **kw):
    """A small run with a random network, the screen on the processor and the SELF-CHECKS' OWN SEEDS."""
    args = {"out": folder, "net_specs": {"fast": dict(SMALL_NET), "accurate": dict(SIX_CONV_NET)}, "device": "cpu",
            "check_plan": False, "orders": _orders_small(run=run), "block_shots": 200, "port_check_shots": 12,
            "sub_batch": 96, "post_threads": 2, "f64_workers": 0, "trace": True,
            "seed_base": G.SELFCHECK_SEED_BASE, "port_check_seed_base": G.SELFCHECK_PORT_CHECK_SEED_BASE,
            "caps": {"screened": 10 ** 6, "screen_apart": 0, "f64": 10 ** 5, "nvidia": 10 ** 6}}
    args.update(kw)
    return GM.make_config(run, **args)


def _unpack(a, n):
    return _real()["np"].unpackbits(a, axis=1, count=n)


def _standin_dump(out, k, dump, cfg, tamper=None):
    """A STAND-IN for reference_dump.py: the files that g_vendor.compare reads, made from MY OWN copy in double
    precision on the rows of the file (so every run 'returns' my own outcome), with the driver's records.  tamper:
    a function (name of a file, array) -> array, to make one check fail."""
    r = _real()
    np, pipeline, encode, circuit, f_reeval = r["np"], r["pipeline"], r["encode"], r["circuit"], r["f_reeval"]
    index = G.read_json(os.path.join(out, GV.file_names(k)["index"]))
    o = G.order_of(k, cfg["orders"])
    d, p = int(o["d"]), float(o["p"])
    net = f_reeval.build_net(cfg["net_specs"][o["model"]])
    n_rows = int(index["n_rows"])
    cdir = os.path.join(dump, index["case"])
    tamper = tamper or (lambda name, arr: arr)
    info = {"status": "complete", "config_name": index["config_name"], "p_override": None, "device": "cuda",
            "runner_batch_size": 2048, "bases": {}, "runner_unmodified": {}, "nvidia_commit": G.NVIDIA_COMMIT}
    with np.load(os.path.join(out, index["file"]), allow_pickle=False) as z:
        rows = dict((b, (np.asarray(z["dets_" + b]), np.asarray(z["obs_" + b]))) for b in G.BASES)
    for tag in G.RUNNERS:
        os.makedirs(os.path.join(cdir, "runner_unmodified_%s" % (tag,)), exist_ok=True)
        info["runner_unmodified"][tag] = {"status": "ok", "method": "launcher", "n_shots": n_rows, "seconds": 20.0,
                                          "attempts": [{"method": "launcher", "status": "ok"}],
                                          "compile_reported_on": tag == "compile1"}
    for b in G.BASES:
        dets, obs = rows[b]
        bdir = os.path.join(cdir, b)
        os.makedirs(bdir, exist_ok=True)
        c = circuit.build_circuit(d, d, b, p=p)
        matcher = pipeline.build_matcher(c)[0]
        ref = pipeline.run_pipeline(net, matcher, dets, d, d, b, mode="f64", keep_logits=n_rows)
        # NVIDIA's dump keeps the RAW text that its builder produced, which parses back exactly (the set-up checks it,
        # g_dump.add_one (iv)); Stim's own printing shortens the noise arguments, so the stand-in writes every
        # argument in full and checks that its text parses back to the circuit itself
        text = _exact_circuit_text(c)
        import stim as _stim
        assert _stim.Circuit(text) == c, "the stand-in's circuit text does not parse back exactly"
        with open(os.path.join(bdir, "circuit_nvidia_raw.txt"), "w", encoding="utf-8") as f:
            f.write(tamper("circuit", text))
        np.save(os.path.join(bdir, "dets.npy"), dets)
        np.save(os.path.join(bdir, "obs.npy"), obs)
        np.save(os.path.join(bdir, "pm_baseline_pred.npy"), tamper("pm_baseline_pred", pipeline.pm_decode(matcher, dets).reshape(-1, 1)))
        np.save(os.path.join(bdir, "trainX_all.npy"), tamper("trainX_all", encode.encode(dets, d, d, b)))
        variants = {}
        for name in G.VARIANTS:
            vd = os.path.join(bdir, name)
            os.makedirs(vd, exist_ok=True)
            np.save(os.path.join(vd, "decisions_packed.npy"), tamper(name + "/decisions_packed", ref["dec_packed"].copy()))
            np.save(os.path.join(vd, "residual.npy"), tamper(name + "/residual", ref["residual"].copy()))
            np.save(os.path.join(vd, "preL.npy"), ref["pre_L"])
            np.save(os.path.join(vd, "final_pred.npy"), tamper(name + "/final_pred", ref["final"].copy()))
            if name == "fp64":
                np.save(os.path.join(vd, "logits_first.npy"), tamper("fp64/logits_first", ref["logits"].copy()))
            variants[name] = {"status": "ok", "n_shots": n_rows, "device": "cuda:0" if name != "fp64" else "cpu",
                              "deployed_arithmetic": name != "fp64", "seconds_per_shot": 0.01,
                              "torch_compile": name == "asshipped", "torch_compile_confirmed": None,
                              "logits_dtype": "torch.float64" if name == "fp64" else "torch.float16",
                              # the driver's own comparison of this run's network input with the saved one
                              "trainX_identical_to_first_variant": tamper(name + "/same_input", True),
                              "trainX_compared_with_variant": "fp64"}
        info["bases"][b] = {"variants": variants, "trainX_from_variant": "fp64"}
        for tag in G.RUNNERS:
            rdir = os.path.join(cdir, "runner_unmodified_%s" % (tag,))
            np.save(os.path.join(rdir, "%s_observables.npy" % (b,)), obs)
            np.save(os.path.join(rdir, "%s_pymatching_predictions.npy" % (b,)),
                    tamper("runner_%s/pymatching" % (tag,), pipeline.pm_decode(matcher, dets)))
            np.save(os.path.join(rdir, "%s_ising_decoding_pymatching_predictions.npy" % (b,)),
                    tamper("runner_%s/final" % (tag,), ref["final"].copy()))
            np.save(os.path.join(rdir, "%s_predecoder_residual_detectors.npy" % (b,)),
                    tamper("runner_%s/residual" % (tag,), ref["residual"].copy()))
    info = tamper("case.json", info)
    G.write_json_strict(os.path.join(cdir, "case.json"), G.json_safe(info))
    G.write_json_strict(os.path.join(dump, "MANIFEST.json"), {
        "shots_file_sha256": index["file_sha256"], "nvidia_commit": G.NVIDIA_COMMIT, "shots": n_rows,
        "no_zero_row": True, "cases": [index["case"]], "device": "cuda", "variants": list(G.VARIANTS), "problems": []})
    G.write_json_strict(os.path.join(dump, "versions.json"), {"torch": "stand-in", "gpu_name": "stand-in"})
    G.write_json_strict(os.path.join(out, GV.file_names(k)["config"]), {
        "file": "conf/%s.yaml" % (index["config_name"],), "sha256": "stand-in", "nvidia_commit": G.NVIDIA_COMMIT,
        "checks": {"a stand-in of the self-checks": True}})


def _check_stored_shots(folder, cfg, keep):
    """What the run stored for every shot of E against the trace of the run and against pipeline.run_network in
    double precision; the kinds; the counts of the blocks; n01 exact."""
    r = _real()
    np, pipeline, encode, circuit, f_reeval = r["np"], r["pipeline"], r["encode"], r["circuit"], r["f_reeval"]
    ck = _strict_json(os.path.join(folder, G.CHECKPOINT_NAME))
    lo, hi = G.plan_seed_span()
    n_e = 0
    for part in keep["parts"]:
        tr_s = [t for t in part.trace if t["what"] == "screened"]
        for (k, p, _n, _m) in part.cfg["table"]:
            ps = ck["ps"][str(int(k))]
            o = G.order_of(k, cfg["orders"])
            d, model = int(o["d"]), o["model"]
            net = f_reeval.build_net(cfg["net_specs"][model])
            margin = float(cfg["margins"][model])
            ndet, nvox = 2 * d * ((d * d - 1) // 2), 4 * d * d * d
            for b, basis in enumerate(G.BASES):
                c = circuit.build_circuit(d, d, basis, p=float(p))
                matcher = pipeline.build_matcher(c)[0]
                dm = encode.decision_voxel_mask(d, d, basis).reshape(-1).astype(bool)
                for rec in [x for x in ps["blocks"] if x["basis"] == basis]:
                    i = int(rec["block"])
                    assert rec["seed"] == G.block_seed(k, b, i, G.SELFCHECK_SEED_BASE) and not (lo <= rec["seed"] <= hi)
                    dets, obs = GM.M.sample_block(c, rec["seed"], rec["shots"])
                    parts = sorted([t for t in tr_s if t["k"] == k and t["basis"] == basis and t["i"] == i], key=lambda t: t["s"])
                    p32 = np.concatenate([t["p32"] for t in parts])
                    m_pred = np.concatenate([t["m"] for t in parts])
                    inm = np.concatenate([t["inm"] for t in parts])
                    kind = np.concatenate([t["kind"] for t in parts])
                    assert np.array_equal(np.concatenate([t["obs"] for t in parts]), obs)
                    assert np.array_equal(m_pred, pipeline.pm_decode(matcher, dets))
                    cat = (p32 != obs).astype(int) + 2 * (m_pred != obs).astype(int)
                    # the kinds: D, W, and the sample of the shots on which both are right inside the margin
                    want = np.zeros(len(obs), dtype=np.uint8)
                    want[cat == 1], want[cat == 2], want[cat == 3] = G.KIND_D10, G.KIND_D01, G.KIND_W
                    for j in np.flatnonzero(inm & (cat == 0)).tolist():
                        if G.in_sample(k, b, i, j):
                            want[j] = G.KIND_S
                    if cfg["e_is_every_shot"]:
                        # the technical test labels no shot by what the decoders gave (plan section 5)
                        want[:] = G.KIND_T
                    assert np.array_equal(kind, want), "the kinds of the shots of E are not those of plan section 2"
                    if cfg["e_is_every_shot"]:
                        assert rec["in_margin_both_right"] is None and set(rec["reevaluated"]) == {"technical"}
                        assert rec["reevaluated"]["technical"] == len(obs) == rec["shots"]
                    else:
                        assert rec["in_margin_both_right"] == int((inm & (cat == 0)).sum())
                    rows = np.flatnonzero(want)
                    if not rows.size:
                        assert rec["e_part"] is None
                        continue
                    with np.load(os.path.join(folder, G.E_DIR_NAME, rec["e_part"]["file"]), allow_pickle=False) as z:
                        e = dict((name, np.asarray(z[name])) for name in GM.E_ARRAYS)
                    n_e += rows.size
                    assert np.array_equal(e["j"], rows) and np.array_equal(e["kind"], want[rows])
                    assert np.array_equal(_unpack(e["dets"], ndet), dets[rows]) and np.array_equal(e["obs"], obs[rows])
                    assert np.array_equal(e["m"], m_pred[rows]) and np.array_equal(e["p32"], p32[rows])
                    ref = pipeline.run_pipeline(net, matcher, dets[rows], d, d, basis, mode="f64", keep_logits=rows.size)
                    lg = ref["logits"].reshape(rows.size, nvox)
                    assert np.array_equal(e["p64"], ref["final"]) and np.array_equal(e["pre64"], ref["pre_L"])
                    assert np.array_equal(_unpack(e["res64"], ndet), ref["residual"])
                    assert np.array_equal(e["dec64"], ref["dec_packed"]) and e["l64_dec"].shape == lg[:, dm].shape
                    assert float(np.abs(e["l64_dec"] - lg[:, dm]).max()) < 1e-9, "the stored logits are not my copy's"
                    if cfg["technical"]:
                        assert rec["counts"] is None and rec["groups"] is None and rec["counts_by_the_screen"] is None
                        continue
                    # the block's counts: my double precision on D u W, the screen elsewhere; n01 is EXACT
                    scr = np.bincount(cat, minlength=4).tolist()
                    assert C.counts_vec(rec["counts_by_the_screen"]) == scr
                    p_final = p32.copy()
                    dw = np.isin(want, (G.KIND_D10, G.KIND_D01, G.KIND_W))
                    full = pipeline.run_pipeline(net, matcher, dets, d, d, basis, mode="f64")["final"]
                    p_final[dw] = full[dw]
                    fin = np.bincount((p_final != obs).astype(int) + 2 * (m_pred != obs).astype(int), minlength=4).tolist()
                    assert C.counts_vec(rec["counts"]) == fin
                    assert rec["groups"]["n01"] == int(((m_pred != obs) & (full == obs)).sum()), "n01 is not exact"
                    assert rec["groups"]["c"] == int(((want == G.KIND_S) & (full != obs)).sum())
                    assert not bool(((full != p32) & ~inm).any()), "a shot outside the margin changed in double precision"
            # the zero-syndrome row of my copy
            for basis in G.BASES:
                z = GV.load_zero(folder, ps, basis)
                assert int(z["p64"][0]) == 0 and int(z["m"][0]) == 0 and int(_unpack(z["dets"], ndet).sum()) == 0
    return ck, n_e


def test_real_the_pins_of_the_earlier_sessions():
    r = _real()
    import s5b_core
    st = r["screen_torch"]
    assert s5b_core.MARGIN_FAST == G.MODELS["fast"]["margin"] and st.MARGIN_ACCURATE == G.MODELS["accurate"]["margin"]
    assert (st.DELTA_NEAR_LIMIT, st.DELTA_ALL_LIMIT, st.NEAR_THRESHOLD) == (G.DELTA_NEAR_LIMIT, G.DELTA_ALL_LIMIT, G.NEAR_THRESHOLD)
    import st_reader
    for m in G.MODELS.values():
        known = st_reader.KNOWN_FILES[m["name"]]
        assert known["sha256"] == m["sha256"] and known["size"] == m["size"] and int(known["model_id"]) == m["model_id"]
    assert r["model"].EXPECTED == {"1": (4, 912772), "4": (6, 1797764)}
    import reference_dump as rd
    assert rd.PINNED_COMMIT == G.NVIDIA_COMMIT and tuple(v for _t, _f, v in rd.RUNNERS) == ("asshipped", "asshipped_nocompile")
    assert "config_public" in rd.CANDIDATE_CONFIGS and callable(rd.pick_config) and callable(rd.build_memory_circuit)
    assert tuple(r["circuit"].NOISE_KEYS) == GD.NOISE_KEYS
    for p in (0.0015, 0.001, 0.003, 0.006):
        mine = r["circuit"].noise_from_single_p(p)
        assert all(abs(mine[k] - _rule(p)[k]) < 1e-15 for k in GD.NOISE_KEYS)
        assert GD.check_rule_agrees_with_mine(_rule(p), mine, p)
    v = GM.M.versions()
    print("INFO versions: stim %s, pymatching %s, numpy %s, torch %s" % (v["stim"], v["pymatching"], v["numpy"], v["torch"]))
    assert v["stim"] == G.STIM_VERSION and v["pymatching"] == G.PYMATCHING_VERSION
    for name in ("fast", "accurate"):
        path = os.environ.get("IDEA_A_%s_WEIGHTS" % (name.upper(),))
        if path and os.path.isfile(path):
            net = r["model"].load_net(path, require_release_shape=True, expect_sha256=G.MODELS[name]["sha256"])
            assert len(net.layers) == G.MODELS[name]["convolutions"] and os.path.getsize(path) == G.MODELS[name]["size"]
            print("INFO the released %s weight file: %d convolutions, SHA-256 as pinned; NO forward pass was made "
                  "with it" % (name, len(net.layers)))
    six = r["f_reeval"].build_net(SIX_CONV_NET)
    assert len(six.layers) == 6 and len(r["f_reeval"].build_net(SMALL_NET).layers) == 3


def test_real_a_small_run_the_file_and_the_comparison_at_d9():
    """A run like G-A (two orders, d = 9, a small random network), the file for NVIDIA's code, a stand-in for the
    dump, the comparison read back, and every stopping check made to fail in turn."""
    r = _real()
    np = r["np"]
    folder = _tmp()
    try:
        cfg = _cfg(folder)
        keep = {}
        t0 = time.time()
        assert GM.run_measure_g(cfg, keep) == G.EXIT_OK
        ck, n_e = _check_stored_shots(folder, cfg, keep)
        assert ck["exit_code"] == 0 and all(ck["ps"][k]["status"] == "complete" for k in ("1", "2"))
        led = _strict_json(os.path.join(folder, G.LEDGER_NAME))
        assert led["totals"]["screened_shots"] == 1600 and led["totals"]["double_precision_passes_of_the_measurement"] == n_e
        assert led["apart"] == {"rule2_screen": 4, "rule2_f64": 4, "port_check_screen": 48, "port_check_f64": 48}
        assert GM.vendor_orders(folder) == [1, 2] and not led["spent"] is False
        print("INFO a run like G-A at d = 9: %d shots of E stored and checked against pipeline.run_pipeline in double "
              "precision; %.0f s" % (n_e, time.time() - t0))
        # the file for NVIDIA's code: the zero syndrome first, the same number of rows in both bases, copies after
        index = GV.make_file(folder, 1)
        assert index["n_rows"] >= 256 and index["case"] == G.case_name("fast", 9, 0.004)
        with np.load(os.path.join(folder, index["file"]), allow_pickle=False) as z:
            for b in G.BASES:
                dets, obs, rs = np.asarray(z["dets_" + b]), np.asarray(z["obs_" + b]), np.asarray(z["row_shot_" + b])
                n = index["bases"][b]["n_shots"]
                assert dets.shape == (index["n_rows"], 720) and obs.shape == (index["n_rows"], 1)
                assert int(dets[0].sum()) == 0 and int(obs[0, 0]) == 0 and rs[0] == -1
                assert rs.tolist() == [G.row_shot(q, n) for q in range(index["n_rows"])]
                e = GV.load_e(folder, ck["ps"]["1"], b)
                for q in (1, n, n + 1, index["n_rows"] - 1):
                    if n and q < index["n_rows"]:
                        s = G.row_shot(q, n)
                        assert np.array_equal(dets[q], _unpack(e["dets"][s:s + 1], 720)[0]) and obs[q, 0] == e["obs"][s]
        assert GV.reserve(folder, 1)
        led = _strict_json(os.path.join(folder, G.LEDGER_NAME))
        assert led["nvidia"]["1"]["X"]["passes"] == 5 * index["n_rows"] and led["spent"]
        # the stand-in dump returns my own outcome in every run: the order has the vendor's outcomes
        dump = os.path.join(folder, "nvidia_k1")
        _standin_dump(folder, 1, dump, cfg)
        assert GV.compare(folder, 1, dump) == GV.EXIT_OK
        res = _strict_json(os.path.join(folder, GV.file_names(1)["result"]))
        assert res["status"] == GS.V_OK and res["has_vendor_outcomes"] and not res["hard"] and not res["incomplete"]
        assert res["vendor_outcome_against_mine"]["different"] == 0
        both = res["counts"]["both"]
        for rn in G.AS_SHIPPED_RUNS:
            assert both[rn] == both["64"]
        assert all(v == "passed" for _n, v in SUM.stopping_checks(res)), SUM.stopping_checks(res)
        st = GV.read_state(folder)
        st["phase_ended"] = True
        GV.write_state(folder, st)
        assert SUM.summarize(folder, status="self-check") == 0
        out = _strict_json(os.path.join(folder, G.RESULTS_NAME))
        o1 = out["orders"]["1"]
        assert o1["pairs"]["pairs"]["c"]["available"] and o1["decision"]["outcome"] in ("G.01", "G.02")
        assert (o1["pairs"]["pairs"]["a"]["n10"], o1["pairs"]["pairs"]["a"]["n01"]) == (o1["pairs"]["pairs"]["c"]["n10"],
                                                                                  o1["pairs"]["pairs"]["c"]["n01"])
        assert out["orders"]["2"]["decision"]["outcome"] == "G.07"          # order 2 was not handed to NVIDIA's code
        # every stopping check, made to fail in turn (exit 11), and what only takes the vendor's outcomes away (7)
        n_x = index["bases"]["X"]["n_shots"]
        assert n_x > 0, "the small run left no shot of E in basis X: the checks below would test nothing"

        def flip_bit(arr, row, col=0):
            arr = np.array(arr)
            arr.reshape(arr.shape[0], -1)[row, col] ^= 1
            return arr

        def big_decision_flip(name, arr, which):
            # a decision of a row that carries a shot, flipped where my double-precision logit is far from 0
            if name != which:
                return arr
            e = GV.load_e(folder, ck["ps"]["1"], "X")
            dm = r["encode"].decision_voxel_mask(9, 9, "X").reshape(-1).astype(bool)
            cols = np.flatnonzero(dm)
            s = 0
            far = int(np.argmax(np.abs(e["l64_dec"][s])))
            assert abs(e["l64_dec"][s][far]) > cfg["margins"]["fast"]
            bits = np.unpackbits(np.array(arr), axis=1, count=4 * 729)
            if bits.shape[0] and not _STATE.get("done"):
                bits[s + 1, cols[far]] ^= 1
                _STATE["done"] = True
            return np.packbits(bits, axis=1)

        cases = [
            ("the circuit", lambda name, a: (a + "\nTICK\n") if name == "circuit" else a, 11, "CIRCUIT"),
            ("the network input", lambda name, a: (a + (np.arange(a.shape[0]) == 3).reshape(-1, 1, 1, 1, 1).astype(a.dtype))
             if name == "trainX_all" else a, 11, "INPUT"),
            ("the network input of a 16-bit run (reports/52 M4)",
             lambda name, a: False if name == "asshipped_nocompile/same_input" else a, 11, "INPUT"),
            ("PyMatching alone, the driver", lambda name, a: flip_bit(a, 2) if name == "pm_baseline_pred" else a, 11, "MATCHER"),
            ("PyMatching alone, the unmodified program", lambda name, a: flip_bit(a, 2) if name == "runner_compile0/pymatching" else a, 11, "MATCHER"),
            ("double precision: a decision", lambda name, a: big_decision_flip(name, a, "fp64/decisions_packed"), 11, "rule 1a"),
            ("double precision: the residual", lambda name, a: flip_bit(a, 1, 5) if name == "fp64/residual" else a, 11, "residual"),
            ("double precision: the prediction", lambda name, a: flip_bit(a, 1) if name == "fp64/final_pred" else a, 11, "prediction"),
            ("double precision: a logit", lambda name, a: (a + 1e-4) if name == "fp64/logits_first" else a, 11, "one millionth"),
            ("16 bits: a decision outside the margin", lambda name, a: big_decision_flip(name, a, "asshipped/decisions_packed"), 11, "rule 1b"),
            ("the zero-syndrome row of the unmodified program", lambda name, a: flip_bit(a, 0) if name == "runner_compile1/final" else a, 11, "STOP RULE 2"),
            ("a run that did not return the rows", lambda name, a: a[:-1] if name == "asshipped_nocompile/final_pred" else a, 7, None),
            ("the launcher was not used", lambda name, a: _set_method(a) if name == "case.json" else a, 7, None),
        ]
        if n_x:
            # the vendor's outcome on a shot with no decision inside the margin (rule 1b): the first row of a shot
            e = GV.load_e(folder, ck["ps"]["1"], "X")
            free = np.flatnonzero(~(np.abs(e["l64_dec"]) <= cfg["margins"]["fast"]).any(axis=1))
            if free.size:
                row = int(free[0]) + 1
                cases.append(("the vendor's outcome, no decision inside the margin",
                              lambda name, a: flip_bit(a, row) if name == "runner_compile1/final" and not _STATE.get("z") and not _STATE.update(z=1) else a,
                              11, "the vendor's outcome differs"))
        for title, tamper, want_rc, word in cases:
            _STATE.clear()
            d2 = os.path.join(folder, "tampered")
            shutil.rmtree(d2, ignore_errors=True)
            _standin_dump(folder, 1, d2, cfg, tamper)
            rc = GV.compare(folder, 1, d2)
            got = _strict_json(os.path.join(folder, GV.file_names(1)["result"]))
            assert rc == want_rc, "%s: exit %s, expected %s (%r, %r, %r)" % (title, rc, want_rc, got["hard"], got["incomplete"], got["errors"])
            assert not got["has_vendor_outcomes"] and "counts" not in got
            if word:
                assert any(word in t for t in got["hard"]), (title, got["hard"])
            assert SUM.summarize(folder) == (11 if want_rc == 11 else 0)
            out = _strict_json(os.path.join(folder, G.RESULTS_NAME))
            assert out["orders"]["1"]["decision"]["outcome"] == "G.07"
        # a copy of a shot that disagrees with its first row is listed, and the first row decides
        if n_x and index["n_rows"] > n_x + 1:
            _STATE.clear()
            copy_row = n_x + 1                                           # the first copy: it carries shot 0
            d3 = os.path.join(folder, "copies")
            _standin_dump(folder, 1, d3, cfg, lambda name, a: flip_bit(a, copy_row) if name == "runner_compile0/final" and not _STATE.get("c") and not _STATE.update(c=1) else a)
            assert GV.compare(folder, 1, d3) == GV.EXIT_OK
            got = _strict_json(os.path.join(folder, GV.file_names(1)["result"]))
            assert got["listed"]["copies_disagree"] == [{"run": "runner_compile0", "basis": "X", "row": copy_row,
                                                         "first_row": 1, "block": got["listed"]["copies_disagree"][0]["block"],
                                                         "index_in_block": got["listed"]["copies_disagree"][0]["index_in_block"]}]
            assert got["counts"]["both"]["runner_compile0"] == got["counts"]["both"]["64"]
        # the dump made from another file is a DEFECT, never a result
        d4 = os.path.join(folder, "other")
        _standin_dump(folder, 1, d4, cfg)
        man = G.read_json(os.path.join(d4, "MANIFEST.json"))
        man["shots_file_sha256"] = "0" * 64
        G.write_json_strict(os.path.join(d4, "MANIFEST.json"), man)
        assert GV.compare(folder, 1, d4) == GV.EXIT_DEFECT
        assert SUM.summarize(folder) == 10
        assert all(o["decision"]["outcome"] == "G.07" for o in _strict_json(os.path.join(folder, G.RESULTS_NAME))["orders"].values())
        # a second start of the same run refuses (the ledger is spent)
        again = _tmp()
        try:
            cfg2 = _cfg(again, prior_ledgers=(os.path.join(folder, G.LEDGER_NAME),))
            assert GM.run_measure_g(cfg2) == G.EXIT_STOPPED
            ck2 = _strict_json(os.path.join(again, G.CHECKPOINT_NAME))
            assert ck2["stop"]["kind"] == G.STOP_REFUSED and "already made" in ck2["stop"]["reason"]
            assert all(ps["status"] == "not started" for ps in ck2["ps"].values())
        finally:
            shutil.rmtree(again, ignore_errors=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


_STATE = {}


def _set_method(info):
    info = json.loads(json.dumps(info))
    info["runner_unmodified"]["compile1"]["method"] = "inprocess"
    return info


def test_real_d11_and_a_six_convolution_network_through_the_whole_chain():
    """d = 11 with the Fast-like network, d = 9 with a six-convolution network (the shape of the Accurate model), as
    the technical test does it: every shot goes through the chain, and no count by decoder is written."""
    r = _real()
    folder = _tmp()
    try:
        orders = [{"order": 3, "run": "T", "model": "fast", "d": 11, "T": 11, "p": 0.004, "shots_per_basis": 32,
                   "limit_min": 60.0, "role": "test"},
                  {"order": 4, "run": "T", "model": "accurate", "d": 9, "T": 9, "p": 0.004, "shots_per_basis": 32,
                   "limit_min": 60.0, "role": "test"}]
        cfg = _cfg(folder, run="T", orders=orders, block_shots=32, port_check_shots=4, sub_batch=32)
        assert cfg["technical"] and cfg["e_is_every_shot"]
        keep = {}
        assert GM.run_measure_g(cfg, keep) == G.EXIT_OK
        ck, n_e = _check_stored_shots(folder, cfg, keep)
        assert n_e == 4 * 32 and len(ck["parts"]) == 2 and [p["d"] for p in ck["parts"]] == [11, 9]
        assert json.dumps(ck).count('"pipeline_wrong_only"') == 0, "the technical test wrote a count by decoder"
        assert ck["changed_shots"] == []
        for k in (3, 4):
            index = GV.make_file(folder, k)
            assert index["n_rows"] == 256 and index["bases"]["X"]["copies"] == 256 - 1 - 32
            assert index["config_name"] == G.config_name(k, True) and GV.reserve(folder, k)
            dump = os.path.join(folder, "nvidia_k%d" % (k,))
            _standin_dump(folder, k, dump, cfg)
            assert GV.compare(folder, k, dump) == GV.EXIT_OK
            res = _strict_json(os.path.join(folder, GV.file_names(k)["result"]))
            assert res["counts"] is None and res["technical_test"] and res["rows_per_second"]["fp64/X"] == 100.0
        st = GV.read_state(folder)
        st["phase_ended"] = True
        GV.write_state(folder, st)
        assert SUM.summarize(folder) == 0
        text = open(os.path.join(folder, G.SUMMARY_NAME), encoding="utf-8").read()
        assert "the chain ran and every stopping check passed" in text and "n10" not in text and "G.0" not in text
        led = _strict_json(os.path.join(folder, G.LEDGER_NAME))
        assert not led["spent"] and led["f64"]["3"]["X"]["technical"] == 32 and led["totals"]["passes_of_nvidias_module"] == 2 * 2 * (5 * 256 + 2)
        print("INFO d = 11 (Fast-like network) and d = 9 (six convolutions): %d shots through the whole chain with the "
              "stand-in dump" % (n_e,))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_real_the_stops_and_a_cut():
    r = _real()
    f1, f2, f3, f4 = _tmp(), _tmp(), _tmp(), _tmp()
    try:
        # stop rule 2: exit 11 before any shot; it is a run (the ledger is spent)
        cfg = _cfg(f1, net_specs={"fast": dict(BAD_RULE2_NET)})
        assert GM.run_measure_g(cfg) == G.EXIT_RULE1
        ck = _strict_json(os.path.join(f1, G.CHECKPOINT_NAME))
        led = _strict_json(os.path.join(f1, G.LEDGER_NAME))
        assert ck["stop"]["kind"] == G.STOP_RULE2 and led["spent"] and led["totals"]["screened_shots"] == 0
        assert GM.vendor_orders(f1) == [] and SUM.summarize(f1) == 11
        # a cut by the clock, only between blocks: a limit of zero minutes cuts before the first block
        cfg = _cfg(f2, orders=_orders_small(limit=0.0))
        assert GM.run_measure_g(cfg) == G.EXIT_CUT
        ck = _strict_json(os.path.join(f2, G.CHECKPOINT_NAME))
        assert all(ps["status"] == "cut" and ps["cut_by"] == GM.M.CUT_BY_LIMIT and not ps["blocks"] for ps in ck["ps"].values())
        # an order cut before its first block has no shot: not sent to NVIDIA's code, G.07 (plan section 7, reading 21)
        assert GM.vendor_orders(f2) == [] and SUM.summarize(f2) == G.EXIT_CUT
        res = _strict_json(os.path.join(f2, G.RESULTS_NAME))
        assert all(o["decision"]["outcome"] == "G.07" and "no shot was made" in o["decision"]["why"]
                   for o in res["orders"].values())
        # the cap of double-precision passes: exit 10 by a cap; the order in progress is 'stopped'
        cfg = _cfg(f3, caps={"screened": 10 ** 6, "screen_apart": 0, "f64": 60, "nvidia": 10 ** 6}, e_is_every_shot=True,
                   run="T", orders=_orders_small(run="T"))
        assert GM.run_measure_g(cfg) == G.EXIT_STOPPED
        ck = _strict_json(os.path.join(f3, G.CHECKPOINT_NAME))
        assert ck["stop"]["kind"] == G.STOP_CAP_F64 and ck["ps"]["1"]["status"] == "stopped"
        # a DEFECT made up while a block closes: exit 10, no sentence for any order
        cfg = _cfg(f4)
        orig = GM.GMeasurement._close_block
        calls = {"n": 0}

        def broken(self, blk, res):
            calls["n"] += 1
            if calls["n"] == 3:
                raise GM.M.Defect("made up by the self-check")
            return orig(self, blk, res)

        GM.GMeasurement._close_block = broken
        try:
            assert GM.run_measure_g(cfg) == G.EXIT_STOPPED
        finally:
            GM.GMeasurement._close_block = orig
        ck = _strict_json(os.path.join(f4, G.CHECKPOINT_NAME))
        assert ck["stop"]["kind"] == G.STOP_DEFECT and ck["stop"]["reason"].startswith("DEFECT")
        assert GM.vendor_orders(f4) == [] and SUM.summarize(f4) == 10
        res = _strict_json(os.path.join(f4, G.RESULTS_NAME))
        assert all(o["decision"]["outcome"] == "G.07" and o["decision"]["rule"] == 1 for o in res["orders"].values())
    finally:
        for f in (f1, f2, f3, f4):
            shutil.rmtree(f, ignore_errors=True)


# ----------------------------------------------------------------------------

_RAN = []


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    only = set(a for a in args if not a.startswith("--"))
    names = sorted(n for n, f in globals().items() if n.startswith("test_") and callable(f))
    if "--pure" in args:
        names = [n for n in names if n.startswith("test_pure_")]
    elif "--real" in args:
        names = [n for n in names if n.startswith("test_real_")]
    elif "--quick" in args:
        names = [n for n in names if n.startswith("test_pure_") or n in QUICK]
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
            print("FAIL  %-88s %7.2fs" % ("test_measure_g." + name, time.time() - t0))
            traceback.print_exc()
        else:
            n_pass += 1
            print("pass  %-88s %7.2fs" % ("test_measure_g." + name, time.time() - t0))
        sys.stdout.flush()
    print("-" * 78)
    print("tests passed: %d   failed: %d   total time: %.1fs" % (n_pass, n_fail, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join(failures))
    print("RESULT: %s" % ("OK" if n_fail == 0 and n_pass > 0 else "FAILED"))
    return 0 if (n_fail == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
