# -*- coding: utf-8 -*-
"""Self-checks of PART A of session 5 (s5a_inputs.py, s5a_distance.py, s5a_radius.py, s5a_ball.py, s5a_deposit.py,
session5a.py, s5a_summary.py).  Step 01 of vm/run_session5a.sh runs this file directly:

    python src/tests/test_session5a.py            (every test)
    python src/tests/test_session5a.py NAME ...   (only the named tests)

It is not in the lists of run_all.py (those lists are unchanged).  Nothing from NVIDIA is imported or run.  A few
minutes on Kaggle (estimate; nothing here was run on the laptop except the tests marked 'standard library').

    the plan's numbers: the step limits (550 minutes, also in the run script), A1's limits (8; 40 / 25 / 25 minutes;
        12 GB) and Stim's arguments, the reservation of rule 3 (60 + 1,506 = 1,566; 131,291 + 1,566 = 132,857), A5's
        sample (50, seed 20261122), the pinned packages of the run script                          [standard library]
    the declaration of earlier runs                                                                 [standard library]
    the ledger of part A: the write-ahead count, the refusal beyond 60 / 1,506 / 1,566 over all runs, a later run
        with the earlier ledger, passes that no analysis is recorded for, the passes counted apart
    the inputs: the manifest of the deposit's copy (accepted; a changed file, an extra file, a missing pin and
        another plan refused)                                                                       [standard library]
        and, when the code dataset carries session5_inputs/, the real files: every count of plan section 0, the
        32 sets of A4 in the plan's order and the seven drawn positions
    A1: the WDIMACS reader and the check of a solution [standard library]; a process killed at its time limit, a
        process stopped at its memory limit, a process that ends well; at d = 3: Stim's three calls and RC2, each
        solution checked, the exact minimum against a search of all sets of one and two mechanisms, one call
        through the real worker with the real 12 GB limit
    A2 / A3: W_min on hand-made graphs with known answers (a boundary path; a loop lighter than every boundary path)
        [standard library]; the three verdicts; on real graphs at d = 3 and 5: W_min against search_multi's own
        Dijkstra, equality W(right) + W(wrong) = W_min on the subsets of the lightest path, the lemma on random sets,
        the carrier part and the other part adding up; A2 and A3 end to end on a small universe at d = 3 (the
        grid included), and a stored syndrome that is not reproduced stopping it
    A4: python-flint's interface; the ball pass against the double-precision copy on a tiny random network and on a
        RANDOM network of the Fast model's architecture at d = 3; the first layer against exact fractions and a
        two-layer network against mpmath at 60 digits; the check of a set (holds; a shifted interval and a flipped
        decision are defects); one set end to end with the ledger and the defects of the plan's "Precisions of part
        A"; gmpy2 at another version counts as not available.  NO FORWARD PASS IS MADE WITH THE RELEASED WEIGHTS:
        the released Fast file is only read (digest, shapes, exact integer values; needs IDEA_A_FAST_WEIGHTS,
        required on the session machine)
    A1 and A2 together: Stim's graph-like value of the matcher's model against a hop count in the matcher's own graph
    A5: the four calls against a stand-in script: pass, mismatch, 'not done', a set not reproduced (defect), the
        passes written before level 2, the refusal of the ledger                                    [standard library]
    the summary and its exit codes on constructed outputs                                           [standard library]
A test whose library is NOT INSTALLED (python-sat, python-flint) is skipped with a line saying so: the plan foresees
that case (A1 'not decided', A4 'not done').  A library that is installed but does not behave as the code expects
makes the test FAIL, and the session stops in step 01, before anything of the plan is run."""
from __future__ import annotations

import json
import os
import subprocess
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

import s5a_deposit as DEP                     # standard library at import
import s5a_distance as DIST                   # standard library at import
import s5a_inputs as I                        # standard library at import
import s5a_radius as R                        # standard library at import
import s5a_summary as SUM                     # standard library at import
import session5a as S                         # standard library at import

XZ = ("X", "Z")


class Skip(Exception):
    """The test cannot run here for a reason the plan foresees (a library that could not be installed)."""


def _have(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


MAY_BE_MISSING = ("pysat", "flint")          # the plan foresees that these two cannot be installed; nothing else


def _need(name, what):
    """Skips the test when the library is missing -- except on the session machine, where only python-sat and
    python-flint may be missing (plan section 1): a session without Stim, PyMatching or numpy must not pass."""
    if _have(name):
        return
    if os.environ.get("IDEA_A_S5A_ON_THE_SESSION_MACHINE") == "1" and name not in MAY_BE_MISSING:
        raise AssertionError("%s cannot be imported on the session machine: %s" % (name, what))
    raise Skip("%s is not installed: %s" % (name, what))


class _StandInLedger(object):
    """search_multi.Ledger's interface, for the tests that run without numpy (the real class is used when it can be
    imported)."""

    def __init__(self, path, sha, cap, prior):
        self.path = path
        if os.path.isfile(path):
            self.d = I.read_json(path)
            assert self.d["weights_sha256"] == sha and self.d["cap"] == cap and self.d["prior_evaluations"] == prior
        else:
            self.d = {"weights_sha256": sha, "cap": int(cap), "prior_evaluations": int(prior), "evaluations_started": 0}
            I.write_json(path, self.d)

    @property
    def started(self):
        return int(self.d["evaluations_started"])

    def allowance(self):
        return self.d["cap"] - self.d["prior_evaluations"] - self.started

    def start(self, k):
        if k < 0 or k > self.allowance():
            raise AssertionError("BUDGET GUARD")
        self.d["evaluations_started"] += int(k)
        I.write_json(self.path, self.d)


def _ledger_factory():
    try:
        import search_multi
        return search_multi.Ledger
    except Exception:
        return _StandInLedger


def _raises(exc, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc as e:
        return e
    raise AssertionError("%s was not raised" % (getattr(exc, "__name__", exc),))


# ----------------------------------------------------------------------------
# the plan's numbers, the declaration, the ledger
# ----------------------------------------------------------------------------

def test_the_plans_numbers_are_the_codes():
    assert sum(m for _n, m in S.STEP_LIMITS_MIN) == 550 == S.SESSION_CAP_MIN
    assert [m for _n, m in S.STEP_LIMITS_MIN] == [15, 30, 240, 45, 150, 60, 10]
    assert I.PLAN5_SHA256 == "e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5"
    assert I.FAST_PRIOR == 24152 + 97756 + 9383 == 131291 and I.RULE3_CAP == 500000
    assert I.PART_A_RESERVED == {"A4": 60, "A5": 1506} and I.PART_A_RESERVED_TOTAL == 1566
    assert 20 * I.A4_PASSES_PER_SET == 60 and I.A5_FAST_SETS * I.A5_PASSES_RESERVED_PER_FAST_SET == 1506
    assert I.FAST_PRIOR + I.PART_A_RESERVED_TOTAL == I.PART_B_PRIOR == 132857
    assert (I.A5_ACCURATE_SAMPLE, I.A5_ACCURATE_SEED, I.A5_PASSES_MADE_PER_SET) == (50, 20261122, 2)
    assert (I.A4_SEED, I.A4_DRAW_FROM, I.A4_DRAW, I.A4_SMALLEST, I.A4_NAMED) == (20261121, 580, 7, 4, "X:98108")
    assert I.EXPECTED["fast_d9_certified"] == 490 and I.EXPECTED["accurate_d13_certified"] == 584
    assert I.EXPECTED["fast_d11_certified"] + I.EXPECTED["fast_d13_certified"] + 490 == I.A5_FAST_SETS == 502
    # A1
    assert DIST.DISTANCES == (9, 11, 13) and DIST.GRAPHLIKE_ONLY_DISTANCES == (17, 21) and DIST.P_REF == 0.006
    assert DIST.MEMORY_LIMIT_BYTES == 12 * 2 ** 30 and DIST.ITEM2_LIMIT_MIN == 8
    assert DIST.ITEM3_LIMIT_MIN == {9: 40, 11: 25, 13: 25}
    assert DIST.SEARCH_KWARGS == {"dont_explore_detection_event_sets_with_size_above": 4,
                                  "dont_explore_edges_with_degree_above": 4,
                                  "dont_explore_edges_increasing_symptom_degree": False}
    sched = DIST.schedule()
    assert [s["name"] for s in sched][:2] == ["item1_d9_X", "item1_d9_Z"] and len(sched) == 10 + 6 + 6
    assert sum(s["limit_min"] for s in sched if s["item"] == 2) == 48
    assert sum(s["limit_min"] for s in sched if s["item"] == 3) == 180
    assert DIST.planned_minutes() == 236 <= 240 - 2
    assert [s["task"]["with_plain"] for s in sched if s["item"] == 1] == [True] * 6 + [False] * 4
    # plan, "Precisions of part A": item 1 at d = 17 and 21 comes after item 3, with what is left of the step
    assert [s["name"] for s in sched][-4:] == ["item1_d17_X", "item1_d17_Z", "item1_d21_X", "item1_d21_Z"]
    assert [s["late"] for s in sched] == [False] * 18 + [True] * 4 and [s["item"] for s in sched][6:18] == [2] * 6 + [3] * 6
    # A2 / A3, A5
    assert R.PS == (0.006, 0.003) and R.DISTANCES == (9, 11, 13) and R.GRID_D == 9
    assert DEP.planned_minutes() == 57 <= 60 - 2 and [c[0] for c in DEP.CALLS] == ["level0", "level1", "level2_fast", "level2_accurate"]
    cmd = DEP.command("py", 2, "accurate", "r.json", fast="F", accurate="A")
    assert cmd[cmd.index("--sample-accurate") + 1] == "50" and cmd[cmd.index("--seed") + 1] == "20261122"
    assert DEP.command("py", 0, None, "r.json")[:3] == ["py", "-I", "-B"]
    assert "--only-model" not in DEP.command("py", 1, None, "r.json")
    # the run script next to src/ carries the same limits and the pinned packages
    script = os.path.join(ROOT, "vm", "run_session5a.sh")
    if os.path.isfile(script):
        with open(script, "r", encoding="utf-8") as f:
            text = f.read()
        for needle in ("SETUP_WINDOW_MIN=15", "LIMIT_01=30", "LIMIT_A1=240", "LIMIT_A23=45", "LIMIT_A4=150", "LIMIT_A5=60",
                       "LIMIT_SUMMARY=10", 'PIN_FLINT="0.9.0"', 'PIN_PYSAT="1.9.dev24"', 'PIN_GMPY2="2.2.1"',
                       'SESSION_CAP_MIN:-550', "rules_gate.py"):
            assert needle in text, needle
        assert text.index("rules_gate.py\" --rules") < text.index("pip_pinned 00_"), "the rules gate must come first"
        # plan section 0: the pins are checked "before anything else": before any package is installed
        assert text.index("rules_gate.py\" --rules") < text.index("check-inputs --out") < text.index("pip_pinned 00_")
        assert text.index("check-inputs --out") < text.index("session5a.py\" probe")
        assert "A5_RESERVE_MIN=2" in text and "LIMIT_A5=60" in text
        assert I.PLAN5_SHA256 not in text, "the plan's SHA-256 is pinned in ONE place (src/s5a_inputs.py)"


def test_the_declaration_of_earlier_runs():
    assert S.parse_declaration("# a first run\nearlier_runs_of_session5a: 0\n") == 0
    assert S.parse_declaration("earlier_runs_of_session5a: 2") == 2
    for bad in ("", "earlier_runs_of_session4: 1", "earlier_runs_of_session5a: -1", "earlier_runs_of_session5a: x",
                "earlier_runs_of_session5a: 1\nearlier_runs_of_session5a: 1", "one"):
        _raises(ValueError, S.parse_declaration, bad)


def test_the_ledger_of_part_a_refuses_beyond_its_reservation():
    factory = _ledger_factory()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "run1")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        assert L.prior == 131291 and L.left("A4") == 60 and L.left("A5") == 1506
        for _ in range(20):
            assert L.left("A4") >= 3
            for _k in range(3):
                L.start("A4", 1)
        assert L.left("A4") == 0 and L.left("A5") == 1506
        on_disk = I.read_json(os.path.join(out, S.LEDGER_NAME))
        assert on_disk["evaluations_started"] == 60 and on_disk["prior_evaluations"] == 131291
        assert on_disk["weights_sha256"] == I.FAST_SHA256 and on_disk["cap"] == 500000
        _raises(S.BudgetRefused, L.start, "A4", 1)
        _raises(S.BudgetRefused, L.start, "A5", 1507)
        L.start("A5", 1506)
        _raises(S.BudgetRefused, L.start, "A5", 1)
        info = L.info()
        assert info["part_a_all_runs"] == 1566 and info["total_of_the_fast_model"] == 132857 == I.PART_B_PRIOR
        assert I.read_json(os.path.join(out, S.LEDGER_NAME))["evaluations_started"] == 1566
        L.apart("A4", 36)
        L.apart("A5", 100)
        assert L.info()["accurate_apart_all_runs"] == {"A4": 36, "A5": 100}
        assert I.read_json(os.path.join(out, S.LEDGER_NAME))["evaluations_started"] == 1566   # apart: in no ledger
        # the object opened again in the same folder keeps counting (never reset)
        L1 = S.PartALedger(out, ledger_factory=factory)
        assert L1.left("A4") == 0 and L1.left("A5") == 0 and L1.info()["fast_this_run"] == {"A4": 60, "A5": 1506}
        # a later run: the ledger and the passes file of the earlier one travel
        prior = os.path.join(tmp, "session5a_prior")
        os.makedirs(prior)
        for name in (S.LEDGER_NAME, S.PASSES_NAME):
            with open(os.path.join(out, name), "rb") as f, open(os.path.join(prior, name), "wb") as g:
                g.write(f.read())
        e = S.earlier_runs(prior, 1)
        assert e["fast_total"] == 1566 and e["by_analysis"] == {"A4": 60, "A5": 1506} and e["unattributed"] == 0
        out2 = os.path.join(tmp, "run2")
        os.makedirs(out2)
        L2 = S.PartALedger(out2, e, ledger_factory=factory)
        assert L2.prior == 132857 and L2.left("A4") == 0 and L2.left("A5") == 0
        _raises(S.BudgetRefused, L2.start, "A4", 1)
        assert L2.info()["accurate_apart_all_runs"] == {"A4": 36, "A5": 100}
        # an earlier run that was cut after 2 sets and 1 pass of A4, its passes file lost: 7 passes that no analysis
        # is recorded for count against BOTH analyses
        os.remove(os.path.join(prior, S.PASSES_NAME))
        I.write_json(os.path.join(prior, S.LEDGER_NAME), {"prior_evaluations": 131291, "evaluations_started": 7,
                                                           "cap": 500000, "weights_sha256": I.FAST_SHA256})
        e = S.earlier_runs(prior, 1)
        out3 = os.path.join(tmp, "run3")
        os.makedirs(out3)
        L3 = S.PartALedger(out3, e, ledger_factory=factory)
        assert L3.prior == 131298 and L3.left("A4") == 53 and L3.left("A5") == 1499
        # declared and absent: refused; not declared and present: counted all the same; another model: refused
        assert isinstance(_raises(S.Refused, S.earlier_runs, None, 1), S.Refused)
        assert S.earlier_runs(None, 0)["fast_total"] == 0
        assert S.earlier_runs(prior, 0)["fast_total"] == 7 and S.earlier_runs(prior, 0)["note"]
        I.write_json(os.path.join(prior, S.LEDGER_NAME), {"prior_evaluations": 131291, "evaluations_started": 7,
                                                           "cap": 500000, "weights_sha256": I.ACCURATE_SHA256})
        _raises(S.Refused, S.earlier_runs, prior, 1)
        I.write_json(os.path.join(prior, S.LEDGER_NAME), {"prior_evaluations": 131291, "evaluations_started": 1567,
                                                           "cap": 500000, "weights_sha256": I.FAST_SHA256})
        _raises(S.Refused, S.earlier_runs, prior, 1)


# ----------------------------------------------------------------------------
# the inputs
# ----------------------------------------------------------------------------

def _make_release(tmp, plan_text="the plan\n"):
    rel = os.path.join(tmp, "release_candidate")
    for sub in ("rules", "verify", "data"):
        os.makedirs(os.path.join(rel, sub))
    files = {"rules/PLAN_SESION_5.md": plan_text, "verify/verify.py": "print('x')\n", "data/a.csv": "1,2\n"}
    for relp, body in files.items():
        with open(os.path.join(rel, *relp.split("/")), "w", encoding="utf-8", newline="") as f:
            f.write(body)
    rows = dict((relp, I.sha256_file(os.path.join(rel, *relp.split("/")))) for relp in files)
    man = os.path.join(tmp, I.RELEASE_MANIFEST_NAME)
    with open(man, "w", encoding="utf-8", newline="") as f:
        f.write("".join("%s  %s\n" % (rows[k], k) for k in sorted(rows)))
    return rel, man, rows["rules/PLAN_SESION_5.md"]


def test_the_deposits_copy_is_checked_against_its_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        rel, man, plan_sha = _make_release(tmp)
        pin = I.sha256_file(man)
        got = I.check_release(rel, man, pinned=pin, plan_sha=plan_sha)
        assert got["files"] == 3 and got["manifest_sha256"] == pin and got["plan_copy_sha256"] == plan_sha
        # the pin that is still the placeholder; another manifest; another plan
        assert "NOT PINNED" in str(_raises(I.InputError, I.check_release, rel, man, pinned=I.RELEASE_NOT_PINNED, plan_sha=plan_sha))
        _raises(I.InputError, I.check_release, rel, man, pinned="1" * 64, plan_sha=plan_sha)
        assert "REBUILT" in str(_raises(I.InputError, I.check_release, rel, man, pinned=pin, plan_sha="2" * 64)).upper()
        # __pycache__ is not counted; an extra file, a changed file and a missing file are refused
        os.makedirs(os.path.join(rel, "verify", "__pycache__"))
        with open(os.path.join(rel, "verify", "__pycache__", "x.pyc"), "w") as f:
            f.write("x")
        I.check_release(rel, man, pinned=pin, plan_sha=plan_sha)
        with open(os.path.join(rel, "extra.txt"), "w") as f:
            f.write("x")
        _raises(I.InputError, I.check_release, rel, man, pinned=pin, plan_sha=plan_sha)
        os.remove(os.path.join(rel, "extra.txt"))
        with open(os.path.join(rel, "data", "a.csv"), "a") as f:
            f.write("3\n")
        _raises(I.InputError, I.check_release, rel, man, pinned=pin, plan_sha=plan_sha)
        os.remove(os.path.join(rel, "data", "a.csv"))
        _raises(I.InputError, I.check_release, rel, man, pinned=pin, plan_sha=plan_sha)
        _raises(I.InputError, I.read_manifest, os.path.join(rel, "verify", "verify.py"))
    assert set(I.INPUTS_ADDED_BY_THE_THIRD_ENTRY) <= set(I.INPUT_FILES) and len(I.INPUT_FILES) == 16
    assert all(len(v) == 64 for v in I.INPUT_FILES.values())


def _synthetic_sets():
    """A population shaped like the real one for A4's selection: 8 + 1 + 11 Fast sets, 584 certified Accurate sets
    and the named set."""
    sets = []
    for k in range(8):
        sets.append({"id": "fast_d9:X:%d" % k, "model": "fast", "d": 9, "class": "certified", "n_faults": 3,
                     "r43_order": k, "min_abs_centre": 0.4, "label": "X:%d" % k})
    for k in range(5):
        sets.append({"id": "fast_d9:X:4f%d" % k, "model": "fast", "d": 9, "class": "certified", "n_faults": 4,
                     "r43_order": 8 + k, "min_abs_centre": 0.4, "label": "X:4f%d" % k})
    sets.append({"id": "fast_d13:X:95", "model": "fast", "d": 13, "class": "certified", "n_faults": 4, "r43_order": 0,
                 "min_abs_centre": 0.3, "label": "X:95"})
    for k in range(11):
        sets.append({"id": "fast_d11:X:%d" % k, "model": "fast", "d": 11, "class": "certified", "n_faults": 4,
                     "r43_order": k, "min_abs_centre": 0.3, "label": "X:%d" % k})
    for k in range(584):
        sets.append({"id": "accurate_d13:X:%d" % k, "model": "accurate", "d": 13, "class": "certified", "n_faults": 4,
                     "r43_order": 2 * k, "min_abs_centre": 1.0 + 0.001 * ((k * 37) % 584), "label": "X:%d" % k})
    sets.append({"id": "accurate_d13:X:98108", "model": "accurate", "d": 13, "class": "two_proofs", "n_faults": 5,
                 "r43_order": 5000, "min_abs_centre": 0.0011, "label": "X:98108"})
    return sets


def test_the_sets_of_a4_come_in_the_plans_order():
    sets = _synthetic_sets()
    order, info = I.a4_selection(sets, draw=[0, 579, 5, 17, 300, 301, 12])
    ids = [o["id"] for o in order]
    assert len(ids) == 32 == len(set(ids))
    assert ids[:8] == ["fast_d9:X:%d" % k for k in range(8)] and ids[8] == "fast_d13:X:95"
    assert ids[9:20] == ["fast_d11:X:%d" % k for k in range(11)]
    acc = sorted([s for s in sets if s["model"] == "accurate" and s["class"] == "certified"],
                 key=lambda s: (s["min_abs_centre"], s["r43_order"]))
    assert ids[20:24] == [s["id"] for s in acc[:4]] and ids[24] == "accurate_d13:X:98108"
    others = sorted([s for s in sets if s["model"] == "accurate" and s["class"] == "certified" and s["id"] not in ids[20:24]],
                    key=lambda s: s["r43_order"])
    assert len(others) == 580 and ids[25:] == [others[v]["id"] for v in (0, 579, 5, 17, 300, 301, 12)]
    assert [o["position"] for o in order] == list(range(32))
    for bad in ([0, 0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 580]):
        _raises(I.InputError, I.a4_selection, sets, bad)
    _raises(I.InputError, I.a4_selection, sets[:-1], [0, 1, 2, 3, 4, 5, 6])          # without the named set
    if _have("numpy"):
        import numpy as np
        order2, info2 = I.a4_selection(sets)
        want = [int(v) for v in np.random.default_rng(20261121).choice(580, 7, replace=False)]
        assert info2["drawn_positions"] == want and [o["id"] for o in order2][25:] == [others[v]["id"] for v in want]
        assert [o["id"] for o in order2][:25] == ids[:25]


def test_the_real_input_files_give_the_counts_of_plan_section_0():
    inputs = os.path.join(ROOT, "session5_inputs")
    if not os.path.isdir(inputs):
        if os.environ.get("IDEA_A_S5A_ON_THE_SESSION_MACHINE") == "1":
            raise AssertionError("session5_inputs/ is not next to src/ on the session machine")
        raise Skip("session5_inputs/ is not next to src/")
    u = I.build_universe(inputs)
    for key, want in I.EXPECTED.items():
        assert u["counts"][key] == want, (key, u["counts"][key], want)
    assert u["counts"]["sets_total"] == 490 + 11 + 1 + 25 + 584 + 1337 + u["counts"]["accurate_d13_two_proofs_at_one_p_only"]
    assert sorted(u["input_sha256"]) == sorted(I.INPUT_FILES)
    by = dict((s["id"], s) for s in u["sets"])
    s = by["fast_d9:X:1847"]
    assert s["members"] == [803, 986, 1182] and s["p_values"] == ["0.006", "0.003"] and s["class"] == "certified"
    assert s["events_s"] == sorted(s["events_s"]) and len(s["events_s"]) == 3 and s["obs"] in (0, 1)
    assert by["accurate_d13:X:98108"]["class"] == "two_proofs" and by["fast_d13:X:95"]["members"] == [1655, 1918, 2444, 2707]
    assert all(set(x["p_values"]) <= set(I.PS) and x["p_values"] for x in u["sets"])
    assert max(len(x["events_s"]) for x in u["sets"]) <= R.MAX_EVENTS
    assert len(u["grid"]) == 61 and len(u["paths"]["d9"]["X"]["paths"]) == 1 and len(u["paths"]["d13"]["Z"]["paths"]) == 142
    fast, smallest, named, others = I.a4_population(u["sets"])
    assert [x["id"] for x in fast[:8]] == ["fast_d9:X:1847", "fast_d9:X:2032", "fast_d9:X:3111", "fast_d9:X:10072",
                                          "fast_d9:X:10985", "fast_d9:Z:11602", "fast_d9:Z:16744", "fast_d9:Z:19028"]
    assert fast[8]["id"] == "fast_d13:X:95" and len(fast) == 20 and len(others) == 580 and named["label"] == "X:98108"
    assert smallest[0]["id"] == "accurate_d13:X:54412"
    pairs = sum(len(r["p_values"]) for r in u["pm_alone"])
    assert pairs == 35 and all(r["d"] in (9, 13) for r in u["pm_alone"])
    with tempfile.TemporaryDirectory() as tmp:
        path, sha = I.write_internal(tmp, u)
        I.write_json(os.path.join(tmp, "inputs_check.json"), {"internal_sha256": sha})
        assert I.load_internal(tmp)["counts"] == u["counts"]
        with open(path, "a") as f:
            f.write(" ")
        _raises(I.InputError, I.load_internal, tmp)


# ----------------------------------------------------------------------------
# A1
# ----------------------------------------------------------------------------

def test_a1_the_wdimacs_reader_and_the_check_of_a_solution():
    p = DIST.parse_wdimacs("c comment\np wcnf 3 5 4\n1 -1 0\n1.0 -2 0\n4 1 2 0\n4 -1 3 0\n1 -3 0\n")
    assert p["hard"] == [[1, 2], [-1, 3]] and p["soft"] == [(1, [-1]), (1, [-2]), (1, [-3])] and p["top"] == 4
    assert DIST.soft_structure(p, 3) == (True, None) and DIST.soft_structure(p, 2)[0] is False
    assert DIST.soft_structure({"soft": [(1, [1])]}, 1)[0] is False and DIST.soft_structure({"soft": [(2, [-1])]}, 1)[0] is False
    assert DIST.soft_structure({"soft": [(1, [-1]), (1, [-1])]}, 2)[0] is False
    for bad in ("p wcnf 2 1 3\n3 1 5 0\n", "p wcnf 2 2 3\n3 1 2 0\n", "1 -1 0\n", "p wcnf 2 1 3\n3 1 2\n",
                "p wcnf 2 1 3\n1.5 1 0\n", "", "p cnf 2 1\n1 2 0\n"):
        _raises(ValueError, DIST.parse_wdimacs, bad)
    ok = DIST.xor_check([((1, 2), ()), ((2,), (0,)), ((1,), ())])
    assert ok["ok"] and ok["zero_syndrome"] and ok["observable_flipped"] and ok["elements"] == 3
    assert not DIST.xor_check([((1, 2), ()), ((2,), (0,))])["ok"]                    # detector 1 is left
    assert not DIST.xor_check([((1,), ()), ((1,), ())])["ok"]                        # the observable is not flipped
    assert not DIST.xor_check([((1,), (0,)), ((1,), (0,))])["ok"] and not DIST.xor_check([])["ok"]
    assert DIST.lightest_logical_error_up_to_two([((1,), ()), ((1,), (0,))]) == 2
    assert DIST.lightest_logical_error_up_to_two([((), (0,))]) == 1
    assert DIST.lightest_logical_error_up_to_two([((1,), ()), ((2,), (0,)), ((1, 2), ())]) is None
    # the summary of the calls: an exact minimum above a checked upper bound is flagged
    calls = {"item1_d9_X": {"status": "decided", "parts": {"matcher_model": {"status": "decided", "value": 9},
                                                           "plain_model": {"status": "decided", "value": 9}}},
             "item2_d9_X": {"status": "not decided", "value": None, "reason": "killed at its limit of 8.0 min"},
             "item3_d9_X": {"status": "decided", "value": 9, "solution": [{"mechanism": k} for k in range(9)]}}
    row = DIST.summarise(calls)["d9_X"]
    assert row["exact_minimum"] == 9 and row["exact_equals_d"] is True and row["consistent"] is True
    assert row["heuristic_upper_bound"] is None and row["heuristic_status"] == "not decided"
    assert DIST.summarise(calls)["d9_Z"]["exact_status"] == "not run" and DIST.summarise(calls)["d17_X"]["matcher_model_status"] == "not run"
    calls["item3_d9_X"]["value"] = 10
    # an "exact minimum" above a checked upper bound is withdrawn and reported as "not decided" (plan, "Precisions")
    row = DIST.summarise(calls)["d9_X"]
    assert row["consistent"] is False and row["exact_minimum"] is None and row["exact_equals_d"] is None
    assert row["exact_minimum_withdrawn"] == 10 and row["exact_status"] == "not decided"
    assert row["one_minimum_logical_error"] is None and "above a checked upper bound (9)" in row["exact_reason"]


def test_a1_a_process_is_killed_at_its_time_limit_and_stopped_at_its_memory_limit():
    try:
        import resource  # noqa: F401
        have_resource = True
    except Exception:
        have_resource = False
    with tempfile.TemporaryDirectory() as tmp:
        r = DIST.run_task({"kind": "sleep", "seconds": 0.2}, 60, tmp, "ends_well", mem_bytes=0)
        assert r["status"] == "decided" and r["process"]["returncode"] == 0 and not r["process"]["timed_out"]
        t0 = time.time()
        r = DIST.run_task({"kind": "sleep", "seconds": 600}, 2.0, tmp, "killed", mem_bytes=0)
        assert r["status"] == "not decided" and r["process"]["timed_out"] and "killed at its limit" in r["reason"]
        assert time.time() - t0 < 60, "the kill took too long"
        if not have_resource:
            if os.environ.get("IDEA_A_S5A_ON_THE_SESSION_MACHINE") == "1":
                raise AssertionError("the module 'resource' is missing on the session machine: no memory limit can be set")
            raise Skip("no module 'resource' here (not Linux): the memory limit is not tested")
        # 4 GB asked for under a limit of 2 GB: stopped by the limit; 64 MB under the same limit: fine
        r = DIST.run_task({"kind": "allocate", "bytes": 4 * 2 ** 30}, 120, tmp, "too_much", mem_bytes=2 * 2 ** 30)
        assert r["status"] == "not decided" and "memory limit" in r["reason"], r
        assert r["process"]["returncode"] == DIST.WORKER_MEMORY and r["memory_limit_bytes"] == 2 * 2 ** 30
        r = DIST.run_task({"kind": "allocate", "bytes": 64 * 2 ** 20}, 120, tmp, "little", mem_bytes=2 * 2 ** 30)
        assert r["status"] == "decided" and r["value"] == 64 * 2 ** 20 and r["memory_limit_bytes"] == 2 * 2 ** 30
        # the plan's 12 GB can be set on this machine
        r = DIST.run_task({"kind": "sleep", "seconds": 0.05}, 60, tmp, "twelve", mem_bytes=DIST.MEMORY_LIMIT_BYTES)
        assert r["status"] == "decided" and r["memory_limit_bytes"] == DIST.MEMORY_LIMIT_BYTES, r


def test_a1_stims_calls_and_rc2_at_distance_3():
    _need("stim", "A1 cannot run")
    import circuit
    probe = DIST.probe()
    assert probe["ok_stim"], probe
    for basis in XZ:
        c = circuit.build_circuit(3, 3, basis, p=DIST.P_REF)
        table = DIST._mechanism_table(circuit, c)
        mechs = table[1]
        brute = DIST.lightest_logical_error_up_to_two(mechs.keys())
        m = DIST.graphlike_matcher(circuit, c)
        assert m["status"] == "decided" and m["check"]["ok"] and m["value"] == len(m["solution"]) >= 1, m
        pl = DIST.graphlike_plain(circuit, c, table)
        assert pl["status"] == "decided" and pl["check"]["ok"], pl
        assert all(e["mechanism"] is not None and len(e["detectors"]) <= 2 for e in pl["solution"])
        assert [mechs.key(e["mechanism"]) for e in pl["solution"]] == [(tuple(e["detectors"]), tuple(e["observables"]))
                                                                      for e in pl["solution"]]
        assert pl["value"] <= 3, "a data error on each qubit of a logical operator is a graph-like logical error of 3"
        uppers = [pl["value"]]
        try:
            h = DIST.heuristic_search(circuit, c, table)
        except Exception as exc:                        # plan, A1 item 2: a call that raises is "not decided"
            h = None
            print("      note: Stim's search raised at d = 3, basis %s (%s: %s): item 2 will be 'not decided'"
                  % (basis, type(exc).__name__, str(exc)[:200]))
        if h is not None:
            assert h["status"] == "decided" and h["check"]["ok"], h
            assert len(set(e["mechanism"] for e in h["solution"])) == h["value"], h
            uppers.append(h["value"])
        lower = brute if brute is not None else 3
        assert min(uppers) >= lower
        if not _have("pysat"):
            continue
        if not probe.get("ok_stim_sat_problem"):        # plan, section 9, fourth entry: then item 3 is "not decided"
            s = DIST.sat_minimum(circuit, c, table)
            assert s["status"] == "not decided" and s["value"] is None and "neither" in s["reason"], s
            print("      note: this Stim offers no shortest_error_sat_problem: item 3 will be 'not decided'")
            continue
        assert probe["ok_sat"], probe
        try:
            s = DIST.sat_minimum(circuit, c, table)
        except Exception as exc:                        # plan, A1 item 3: a call that raises is "not decided"
            s = {"status": "not decided", "value": None,
                 "reason": "the call raised %s: %s" % (type(exc).__name__, str(exc)[:300])}
        if s["status"] != "decided":                    # the plan's outcome when Stim's problem cannot be read or checked
            assert s["value"] is None and s.get("reason"), s
            print("      note: at d = 3, basis %s, item 3 is 'not decided' (%s): it will be 'not decided' in the run"
                  % (basis, str(s.get("reason"))[:300]))
            continue
        assert s["check"]["ok"], s
        assert s["problem"]["soft_clauses"] == mechs.n and s["value"] == len(s["solution"])
        assert s["value"] <= min(uppers), "the exact minimum is above a checked upper bound"
        assert s["value"] == (brute if brute is not None else 3), (s["value"], brute)
        # a solution that does not pass its check is not a result
        bad = DIST._solution_record(2, [mechs.key(0), mechs.key(1)], [0, 1], DIST.xor_check([mechs.key(0), mechs.key(1)]), [])
        assert bad["status"] == "not decided" and bad["value"] is None and bad["value_before_the_check"] == 2
    if not _have("pysat"):
        raise Skip("python-sat is not installed: the exact minimum of A1 was not tested (it will be 'not decided')")


def test_a1_the_matchers_value_against_a_hop_count_search_at_d_3_and_5():
    """Stim's shortest graph-like error of the matcher's model against the lightest odd closed walk of the matcher's
    own graph (exact_matching.MatchingGraph) with every edge weighing 1 (s5a_radius.logical_w_min: a hop count)."""
    _need("stim", "A1 cannot run")
    _need("pymatching", "A2 cannot run")
    import circuit
    import exact_matching as em
    not_compared = []
    for d in (3, 5):
        for basis in XZ:
            c = circuit.build_circuit(d, d, basis, p=DIST.P_REF)
            m = DIST.graphlike_matcher(circuit, c)
            assert m["status"] == "decided" and m["check"]["ok"] and m["value"] == len(m["solution"]), m
            oracle = em.MatchingOracle.from_circuit(c)
            merges = int(oracle.dem_graph.stats["merges_with_other_observables"])
            if merges != 0:                             # parallel edges with other observables: the graphs differ
                not_compared.append("d=%d %s: merges_with_other_observables = %d" % (d, basis, merges))
                continue
            g = oracle.graph
            hops = R.logical_w_min(_Graph(g.num_detectors, [(g.u[e], g.v[e], g.par[e], 1.0) for e in range(g.n_edges)]))
            assert hops["w_min"] == float(m["value"]), (d, basis, hops["w_min"], m["value"])
    if not_compared:
        raise Skip("the comparison needs merges_with_other_observables == 0; not compared: " + "; ".join(not_compared))


def test_a1_one_call_through_the_real_worker_with_the_real_limits():
    _need("stim", "A1 cannot run")
    try:
        import resource  # noqa: F401
    except Exception:
        raise Skip("no module 'resource' here (not Linux)")
    with tempfile.TemporaryDirectory() as tmp:
        r = DIST.run_task({"kind": "graphlike", "d": 3, "basis": "X", "with_plain": True}, 300, tmp, "item1_d3_X")
        assert r["status"] == "decided" and r["memory_limit_bytes"] == DIST.MEMORY_LIMIT_BYTES, r
        assert r["parts"]["matcher_model"]["status"] == "decided" and r["parts"]["plain_model"]["status"] == "decided"
        r = DIST.run_task({"kind": "heuristic", "d": 3, "basis": "Z"}, 300, tmp, "item2_d3_Z")
        if r["status"] == "decided":
            assert r["check"]["ok"] and r["value"] >= 1, r
        else:                                           # only a raise of Stim's own search is "not decided" here
            assert "the call raised" in r["reason"], r
        if _have("pysat"):
            r = DIST.run_task({"kind": "sat", "d": 3, "basis": "X"}, 300, tmp, "item3_d3_X")
            if r["status"] == "decided":
                assert r["check"]["ok"] and 1 <= r["value"] <= 3, r
            else:                                       # the plan's outcome: Stim's problem not offered, not read or not checked
                assert r["status"] == "not decided" and r["value"] is None and r.get("reason"), r
                print("      note: item 3 through the worker at d = 3 is 'not decided' (%s)" % (str(r.get("reason"))[:300],))
            assert r["versions"]["python-sat"] and r["process"]["returncode"] == 0
        r = DIST.run_task({"kind": "sat", "d": 4, "basis": "X"}, 300, tmp, "bad_distance")
        assert r["status"] == "not decided" and r["reason"], r                        # an even distance: the worker fails loudly


# ----------------------------------------------------------------------------
# A2 and A3
# ----------------------------------------------------------------------------

class _Graph(object):
    """The fields of exact_matching.MatchingGraph that logical_w_min reads (hand-made graphs, standard library)."""

    def __init__(self, nd, edges):
        self.num_detectors = nd
        self.u = [e[0] for e in edges]
        self.v = [e[1] for e in edges]
        self.par = [e[2] for e in edges]
        self.w = [float(e[3]) for e in edges]
        self.n_edges = len(edges)
        self.adj = [[] for _ in range(2 * (nd + 1))]
        for u, v, f, w in edges:
            b = nd if v < 0 else v
            for layer in (0, 1):
                x, y = 2 * u + layer, 2 * b + (layer ^ f)
                self.adj[x].append((y, float(w)))
                self.adj[y].append((x, float(w)))


def test_a2_w_min_on_hand_made_graphs():
    r = R.logical_w_min(_Graph(2, [(0, -1, 1, 1.0), (0, 1, 0, 2.0), (1, -1, 0, 3.0)]))
    assert r["w_min"] == 6.0 == r["boundary_path_weight"] and r["boundary_path_edges"] == 3
    assert r["attained_by"] == "the boundary-to-boundary path" and r["observable_edges"] == 1
    assert sorted(e[2] for e in r["boundary_path"]) == [1.0, 2.0, 3.0]
    # a loop of odd parity away from the boundary, lighter than the boundary path
    r = R.logical_w_min(_Graph(5, [(0, -1, 1, 1.0), (0, 1, 0, 2.0), (1, -1, 0, 3.0), (2, 3, 1, 0.5), (3, 4, 0, 0.5),
                                   (2, 4, 0, 0.5), (1, 2, 0, 10.0)]))
    assert r["w_min"] == 1.5 and r["boundary_path_weight"] == 6.0 and r["attained_by"].startswith("a closed loop")
    # two edges that flip the observable on one boundary path cancel; the odd loop 0-2-3-1-0 weighs 4
    r = R.logical_w_min(_Graph(4, [(0, -1, 1, 2.0), (1, -1, 1, 2.5), (0, 1, 0, 1.0), (2, 3, 1, 1.0), (0, 2, 0, 1.0), (1, 3, 0, 1.0)]))
    assert abs(r["w_min"] - 4.0) < 1e-12 and abs(r["boundary_path_weight"] - 7.5) < 1e-12
    # no edge flips the observable: no logical operator
    r = R.logical_w_min(_Graph(2, [(0, -1, 0, 1.0), (0, 1, 0, 2.0), (1, -1, 0, 3.0)]))
    assert r["w_min"] == float("inf") and r["boundary_path"] == []
    _raises(ValueError, R.logical_w_min, _Graph(1, [(0, -1, 1, 0.0)]))
    # an edge between two detectors that flips the observable without closing an odd loop: the colouring proves that
    # W_min is the boundary path, with one Dijkstra run; an odd loop inside: no colouring, the search is made
    g = _Graph(3, [(0, -1, 1, 1.0), (0, 1, 1, 1.0), (1, 2, 1, 1.0), (2, -1, 0, 1.0), (0, 2, 0, 5.0)])
    assert R.interior_colouring(g) == (True, None)
    r = R.logical_w_min(g)
    assert r["w_min"] == 4.0 and r["interior_loops_all_even"] is True and r["dijkstra_runs"] == 1
    assert R.interior_colouring(_Graph(3, [(0, 1, 1, 1.0), (1, 2, 0, 1.0), (0, 2, 0, 1.0)]))[0] is False
    # against a search of ALL edge sets (every detector of even degree, odd observable parity) on random small graphs
    import itertools
    import random
    rng = random.Random(20261121)
    seen = {True: 0, False: 0}
    for _trial in range(60):
        nd = rng.randint(2, 5)
        pairs = [(u, v) for u in range(nd) for v in range(u + 1, nd)] + [(u, -1) for u in range(nd)]
        rng.shuffle(pairs)
        edges = [(u, v, rng.randint(0, 1), round(rng.uniform(0.5, 3.0), 3)) for u, v in pairs[:rng.randint(2, min(9, len(pairs)))]]
        best = float("inf")
        for k in range(1, len(edges) + 1):
            for sub in itertools.combinations(edges, k):
                deg, par, w = {}, 0, 0.0
                for u, v, f, ww in sub:
                    deg[u] = deg.get(u, 0) + 1
                    if v >= 0:
                        deg[v] = deg.get(v, 0) + 1
                    par ^= f
                    w += ww
                if par and all(c % 2 == 0 for c in deg.values()):
                    best = min(best, w)
        r = R.logical_w_min(_Graph(nd, edges))
        seen[r["interior_loops_all_even"]] += 1
        assert (r["w_min"] == best == float("inf")) or abs(r["w_min"] - best) <= 1e-9, (edges, r["w_min"], best)
        assert r["w_min"] <= r["boundary_path_weight"] + 1e-12
        if r["interior_loops_all_even"]:
            assert r["w_min"] == r["boundary_path_weight"] and r["dijkstra_runs"] == 1
    assert seen[True] >= 5 and seen[False] >= 5, seen
    # the lemma violated: the message names the set, the two weights, their sum and W_min
    msg = str(_raises(R.RadiusDefect, R._lemma_guard, {"scope": "carrier", "lemma_holds": False, "W_right": 1.25,
                                                       "W_wrong": 2.5, "w_min": 4.0}, "A2 toy:X:1 at p = 0.006"))
    assert "toy:X:1" in msg and "1.25" in msg and "2.5" in msg and "3.75" in msg and "4.0" in msg and "carrier" in msg
    R._lemma_guard({"scope": "carrier", "lemma_holds": True, "whole": {"lemma_holds": True}}, "fine")
    msg = str(_raises(R.RadiusDefect, R._lemma_guard, {"scope": "carrier", "lemma_holds": True, "w_min": 4.0, "whole": {
        "lemma_holds": False, "W_right": 1.0, "W_wrong": 2.0}}, "A3 pm:X:2"))
    assert "whole graph" in msg and "pm:X:2" in msg
    assert [R.three_way(w, 2.0, 0.1) for w in (1.0, 1.9, 1.95, 2.0, 2.1, 2.2)] == \
        ["below", "equal within delta", "equal within delta", "equal within delta", "equal within delta", "above"]
    assert R.carrier_mask({"kind": [0, 1, 1, 0]}, "X") == [True, False, False, True]
    assert R.carrier_mask({"kind": [0, 1, 1, 0]}, "Z") == [False, True, True, False]
    # importing the module pulls in nothing heavy (part B imports it inside its own step)
    code = "import sys; import s5a_radius; bad = [m for m in ('numpy', 'stim', 'pymatching', 'torch') if m in sys.modules]; " \
           "print(bad); sys.exit(1 if bad else 0)"
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=SRC, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr


def test_a2_the_verdict_for_one_syndrome_on_a_graph_with_a_known_answer():
    _need("pymatching", "A2 cannot run")
    import exact_matching as em
    # detectors 0, 1 carry the observable; 2, 3 are of the other type (no edge joins the two types)
    g = em.MatchingGraph(4, [0, 0, 1, 2, 2, 3], [-1, 1, -1, -1, 3, -1], [1, 0, 0, 0, 0, 0], [1.0, 1.0, 2.0, 1.5, 0.7, 2.0])
    oracle = em.MatchingOracle(graph=g)
    carrier = [True, True, False, False]
    assert R.w_min_of(oracle)["w_min"] == 4.0 and R.w_min_of(oracle) is R.w_min_of(oracle)
    r = R.w_min_and_verdict(oracle, [0], 1, carrier=carrier)
    assert r["decided"] and r["scope"] == "carrier" and (r["W_right"], r["W_wrong"]) == (1.0, 3.0)
    assert r["verdict"] == "below" and r["ratio_right"] == 0.25 and r["verdict_wrong"] == "above"
    assert r["lemma_holds"] and abs(r["sum_minus_w_min"]) < 1e-12 and r["additive"] is True
    r = R.w_min_and_verdict(oracle, [0], 0, carrier=carrier)
    assert r["verdict"] == "above" and r["W_right"] == 3.0
    r = R.w_min_and_verdict(oracle, [1], 0, carrier=carrier)                          # W = W_min / 2 exactly
    assert (r["W_right"], r["W_wrong"]) == (2.0, 2.0) and r["verdict"] == "equal within delta" == r["verdict_wrong"]
    # events of both types: the carrier part decides; the other part adds the same weight to both classes
    r = R.w_min_and_verdict(oracle, [0, 2], 1, carrier=carrier)
    assert r["n_events"] == 2 and r["n_events_carrier"] == 1 and (r["W_right"], r["W_wrong"]) == (1.0, 3.0)
    assert r["W_other"][0] == 1.5 and r["W_other"][1] == float("inf") and r["additive"] is True
    assert (r["whole"]["W_right"], r["whole"]["W_wrong"]) == (2.5, 4.5) and r["whole"]["verdict_right"] == "above"
    assert r["verdict"] == "below"
    whole = R.w_min_and_verdict(oracle, [0, 2], 1, carrier=None)
    assert whole["scope"] == "whole graph" and whole["W_right"] == 2.5 and whole["verdict"] == "above"
    # an edge joining the two check types: the carrier part and the other part no longer add up to the whole graph
    g2 = em.MatchingGraph(4, [0, 0, 1, 2, 1, 2, 3], [-1, 1, -1, -1, 2, 3, -1], [1, 0, 0, 0, 0, 0, 0],
                          [5.0, 1.0, 5.0, 5.0, 0.5, 1.0, 5.0])
    r = R.w_min_and_verdict(em.MatchingOracle(graph=g2), [1, 2], 0, carrier=carrier)
    assert r["decided"] and r["additive"] is False and r["additivity_relative_error"] > 0.5, r
    assert r["whole"]["W_right"] == 0.5 and r["W_right"] == 5.0 and r["W_other"][0] == 5.0
    # no event of the carrier type: class 0 costs nothing there, class 1 has no matching
    r = R.w_min_and_verdict(oracle, [2], 0, carrier=carrier)
    assert r["W_right"] == 0.0 and r["verdict"] == "below" and r["verdict_wrong"] == "no matching of this class"
    # more events than the oracle decides: not decided, with the reason
    small = em.MatchingOracle(graph=g, max_events=1)
    r = R.w_min_and_verdict(small, [0, 1], 0, carrier=carrier)
    assert r["decided"] is False and "more than 1 events" in r["reason"]
    row = R._row(R.w_min_and_verdict(oracle, [2], 0, carrier=carrier))
    assert row["W_wrong"] is None and json.dumps(row)                                # no 'Infinity' in the result files


def _independent_w_min(matcher, ndet):
    """search_multi's own Dijkstra from the boundary in one layer to the boundary in the other (session 2's code)."""
    import search_multi as sm
    g = sm.matcher_graph(matcher, ndet)
    dg = sm.DoubledGraph(ndet, g["u"], g["v"], g["par"])
    dist, walk = sm.shortest_path(dg, [float(x) for x in g["w"]])
    return float(dist), walk


def test_a2_w_min_and_the_lemma_on_real_graphs_at_d_3_and_5():
    _need("stim", "A2 cannot run")
    import numpy as np
    rng = np.random.default_rng(20261121)
    for d in (3, 5):
        for basis in XZ:
            st = R.CodeState(d, basis)
            assert st.carrier.count(True) + st.carrier.count(False) == st.ndet and any(st.carrier) and not all(st.carrier)
            for p in R.PS:
                a = st.at(p)
                desc = st.describe(p)
                # whether the graph splits by check type is a fact of the circuit, reported, not assumed here
                assert a["restricted"] == (a["cross_type_components"] == 0 and desc["graph_edges_joining_the_two_types"] == 0
                                           and desc["observable_edges_outside_the_carrier_type"] == 0), desc
                ref, walk = _independent_w_min(a["oracle"].matcher, st.ndet)
                assert abs(desc["boundary_path_weight"] - ref) <= 1e-9 * ref, (d, basis, p, desc["boundary_path_weight"], ref)
                assert desc["boundary_path_edges"] >= 1 and len(walk) >= 1
                assert desc["w_min"] <= desc["boundary_path_weight"] * (1 + 1e-12)
                if desc["interior_loops_all_even"]:
                    assert desc["w_min"] == desc["boundary_path_weight"] and desc["dijkstra_runs"] == 1
                # the subsets of the lightest boundary path: W(class 0) + W(class 1) lies between W_min (the lemma) and
                # the weight of that path (its two halves are two matchings of different class); the two bounds are
                # the same number whenever no loop inside the graph is lighter
                path = a["w_min"]["boundary_path"]
                for k in range(1, len(path)):
                    ev = set()
                    for u, v, _w in path[:k]:
                        ev ^= {u}
                        if v >= 0:
                            ev ^= {v}
                    cw = a["oracle"].class_weights(events=sorted(ev), with_matching=False)
                    total = cw["W"][0] + cw["W"][1]
                    in_between = desc["w_min"] * (1 - 1e-9) <= total <= ref * (1 + 1e-9)
                    assert cw["decided"] and in_between, (d, basis, p, k, cw["W"], desc["w_min"], ref)
                # random sets of mechanisms: the lemma, the two parts adding up, the same weights as the oracle's
                for _ in range(12):
                    members = sorted(int(m) for m in rng.choice(st.mechs.n, size=int(rng.integers(1, 5)), replace=False))
                    events, obs = st.events_obs(members)
                    res = R.analyse(st, p, events, obs)
                    assert res["decided"] and res["lemma_holds"] and (res.get("whole") or res)["lemma_holds"], (members, res)
                    if a["restricted"]:
                        assert res["scope"] == "carrier" and res["additive"] is True, (members, res)
                        assert res["n_events_carrier"] == sum(1 for e in events if st.carrier[e])
                    else:
                        assert res["scope"] == "whole graph" and "whole" not in res, (members, res)
                    assert res["verdict"] in R.VERDICTS + ("no matching of this class",)
                    cw = a["oracle"].class_weights(events=events, with_matching=False)
                    assert (res.get("whole") or res)["W"] == [float(cw["W"][0]), float(cw["W"][1])]
            _raises(R.RadiusDefect, st.events_obs, [st.mechs.n])


def test_a2_and_a3_end_to_end_on_a_small_universe_at_d_3():
    _need("stim", "A2 and A3 cannot run")
    import numpy as np
    from _util import read_json, write_json
    rng = np.random.default_rng(5)
    sets, pm, paths = [], [], {"d3": {}}
    for basis in XZ:
        st = R.CodeState(3, basis)
        ref, _walk = _independent_w_min(st.at(0.006)["oracle"].matcher, st.ndet)
        chosen = []
        for k in range(6):
            members = sorted(int(m) for m in rng.choice(st.mechs.n, size=2 + k % 3, replace=False))
            events, obs = st.events_obs(members)
            chosen.append(members)
            sets.append({"id": "toy_d3:%s:%d" % (basis, k), "model": "toy", "d": 3, "T": 3, "basis": basis,
                         "members": members, "n_faults": len(members), "family": "AB"[k % 2],
                         "class": "certified" if k < 4 else "two_proofs", "p_values": ["0.006", "0.003"] if k % 2 else ["0.006"],
                         "events_s": events, "obs": obs})
        for k in range(2):
            members = chosen[k]
            events, obs = st.events_obs(members)
            pm.append({"id": "pm_s9:%s:%d" % (basis, k), "session": 9, "d": 3, "T": 3, "basis": basis, "members": members,
                       "n_faults": len(members), "family": "B", "obs": obs, "p_values": ["0.006", "0.003"] if k else ["0.006"],
                       "symptom_weight": len(events), "hit_of_the_search": False})
        paths["d3"][basis] = {"w_min": ref, "graph_p": 0.006, "paths": [chosen[0] + [st.mechs.n - 1], [0, 1]], "weights": [ref, ref]}
    universe = {"sets": sets, "pm_alone": pm, "paths": paths, "grid": [0.002, 0.004]}
    with tempfile.TemporaryDirectory() as tmp:
        code, summary = R.run_a2a3(tmp, universe, distances=(3,), grid_d=3, write_json=write_json)
        assert code == 0 and summary["a2_complete"] and summary["a3_complete"], summary
        a2 = read_json(os.path.join(tmp, R.A23_DIR, "a2_results.json"))
        a3 = read_json(os.path.join(tmp, R.A23_DIR, "a3_results.json"))
        assert len(a2["rows"]) == sum(len(s["p_values"]) for s in sets) and a2["complete"]
        assert a2["checks"]["sets_whose_stored_syndrome_was_reproduced"] == len(sets) and a2["checks"]["not_additive"] == 0
        assert a2["checks"]["stored_w_min_compared"] == {"d3_X": True, "d3_Z": True}
        assert sorted(a2["graphs"]) == ["d3_X", "d3_Z"] and sorted(a2["graphs"]["d3_X"]["per_p"]) == ["0.003", "0.006"]
        assert all(r["decided"] and r["scope"] in ("carrier", "whole graph") and r["verdict"] for r in a2["rows"])
        for r in a2["rows"]:
            assert (r["scope"] == "carrier") == a2["graphs"]["d3_%s" % r["basis"]]["per_p"][r["p"]]["restricted"]
        alls = [t for t in a2["table"] if t["n_faults"] == "all"]
        assert sum(t["n"] for t in alls) == len(a2["rows"])
        assert all(t["below"] + t["equal within delta"] + t["above"] + t["no matching of this class"] + t["not_decided"] == t["n"]
                   for t in a2["table"])
        assert len(a3["rows"]) == 6 == a3["pairs_expected"] and a3["complete"]
        for r in a3["rows"]:
            assert r["pymatching_prediction"] in (0, 1) and r["pymatching_alone_fails"] == (r["pymatching_prediction"] != r["obs"])
            assert r["exact_weights_say"] and (r.get("whole") or r)["W_right"] is not None and r["n_stored_paths"] == 2
            rec = [x for x in pm if x["id"] == r["id"]][0]
            inside = any(set(rec["members"]) <= set(path) for path in paths["d3"][r["basis"]]["paths"])
            assert r["subset_of_a_stored_logical_path"] is inside and (inside or not r["id"].endswith(":0"))
            # PyMatching's own answer agrees with the exact weights whenever they decide
            if r["exact_weights_say"] == "PyMatching alone surely fails":
                assert r["pymatching_alone_fails"]
            if r["exact_weights_say"] == "PyMatching alone is surely right":
                assert not r["pymatching_alone_fails"]
        assert len(a3["grid_rows"]) == 2 * 4 and a3["grid_values_done"] == [0, 1] and a3["grid_values_not_reached"] == []
        assert all(r["w_min"] > 0 and r["restricted"] in (True, False) for r in a3["grid_rows"])
        # a stop before the grid: counted, exit 6; a time limit already passed: the grid values are not reached
        code, summary = R.run_a2a3(tmp, universe, distances=(3,), grid_d=3, write_json=write_json, time_limit_min=1e-9)
        assert code == 6 and summary["a3_grid_values_not_reached"] == 2 and summary["a2_complete"]
        calls = {"n": 0}

        def stop():
            calls["n"] += 1
            return "signal 15" if calls["n"] > 1 else None

        code, summary = R.run_a2a3(tmp, universe, distances=(3,), grid_d=3, write_json=write_json, stop=stop)
        assert code == 6 and not summary["a2_complete"] and "signal 15" in summary["cut"]
        # a stored syndrome that its members do not give, and a stored w_min that the graph does not give: defects
        bad = dict(universe, sets=[dict(sets[0], events_s=sets[0]["events_s"] + [0] if 0 not in sets[0]["events_s"]
                                        else sets[0]["events_s"][1:])] + sets[1:])
        msg = str(_raises(R.RadiusDefect, R.run_a2a3, tmp, bad, distances=(3,), grid_d=3, write_json=write_json))
        assert sets[0]["id"] in msg and repr(sets[0]["members"]) in msg and "stored" in msg, msg
        bad = dict(universe, paths={"d3": dict(paths["d3"], X=dict(paths["d3"]["X"], w_min=paths["d3"]["X"]["w_min"] * 1.001))})
        _raises(R.RadiusDefect, R.run_a2a3, tmp, bad, distances=(3,), grid_d=3, write_json=write_json)


# ----------------------------------------------------------------------------
# A4
# ----------------------------------------------------------------------------

def _flint_or_skip():
    _need("flint", "A4 is 'not done' (plan section 1, A4)")
    import s5a_ball
    return s5a_ball, s5a_ball.load_flint()             # BallSetupError here = the interface is not the expected one: FAIL


def test_a4_python_flints_interface_and_the_tiny_network():
    B, info = _flint_or_skip()
    assert info["prec_bits"] == 128 and len(info["checks"]) >= 4 and info["pi_from"], info
    assert B.load_flint() is info
    t = B.tiny_self_test()
    assert t["largest_relative_difference_from_the_f64_copy"] <= B.SELF_TEST_TOL and t["largest_logit_radius"] <= 2.0 ** -90, t
    assert t["largest_first_layer_sum_radius"] <= 2.0 ** -100, t      # exact is expected; only a real radius fails
    # the same network on another volume, against the double-precision copy and against R4.3's interval
    import numpy as np
    import certify_interval as ci
    import model
    pairs = B.tiny_network(7)
    net = model.Net.from_arrays([(W.astype(np.float64), b.astype(np.float64)) for W, b in pairs])
    layers = B.layers_from_arrays(pairs)
    assert [(l["C"], l["O"]) for l in layers] == [(4, 6), (6, 5), (5, 4)]
    assert len(layers[0]["ints"]) == (27 * 4 + 1) * 6
    # the matrix row ((a * 3 + be) * 3 + ga) * C + c holds W[:, c, a, be, ga]; the last row holds the bias
    W0, b0 = pairs[0]
    a, be, ga, c = 2, 0, 1, 3
    row = ((a * 3 + be) * 3 + ga) * 4 + c
    assert layers[0]["ints"][row * 6:(row + 1) * 6] == [int(round(float(v) * 2 ** 24)) for v in W0[:, c, a, be, ga]]
    assert layers[0]["ints"][-6:] == [int(round(float(v) * 2 ** 24)) for v in b0]
    nb = B.neighbours(2, 2, 3)
    assert len(nb) == 12 and nb[0][13] == 0 and nb[0][0] == -1 and nb[0][14] == 1 and nb[0][16] == 3 and nb[0][22] == 6
    rng = np.random.default_rng(11)
    x = rng.integers(0, 3, size=(4, 2, 3, 3)).astype(np.float64) / 2.0
    ref = model.forward(net, x[None], mode="f64")[0]
    rows, stats = B.ball_forward(layers, x)
    mids = B.midpoints(rows, 2, 3, 3)
    assert np.max(np.abs(mids - ref) / (1.0 + np.abs(ref))) <= B.SELF_TEST_TOL
    iv = ci.interval_forward(net, x)                   # the 1e-13 version is enough here (no rigorous library needed)
    assert iv["finite"]
    dec = (ref >= 0.0).astype(np.uint8)
    mask = np.ones(ref.shape, dtype=bool)
    chk = B.check_set(rows, ref, dec, iv["lo"], iv["hi"], mask)
    assert chk["holds"] and not chk["defect"] and chk["n_decisions"] == ref.size == chk["n_side_ok"], chk
    assert chk["largest_radius"] <= 2.0 ** -90 and chk["n_disjoint"] == 0 and chk["listed"] == []
    # R4.3's interval moved away from the ball: disjoint, a defect
    chk = B.check_set(rows, ref, dec, iv["lo"] + 1.0, iv["hi"] + 1.0, mask)
    assert chk["defect"] and not chk["holds"] and chk["n_disjoint"] == ref.size and chk["listed"][0]["what"].startswith("disjoint")
    # a decision on the other side of zero: a defect at that voxel only
    flipped = dec.copy()
    flipped[0, 0, 0, 0] ^= 1
    chk = B.check_set(rows, ref, flipped, iv["lo"], iv["hi"], mask)
    assert chk["defect"] and chk["n_wrong_side"] == 1 and chk["n_side_ok"] == ref.size - 1
    # only the decision voxels count
    only = np.zeros(ref.shape, dtype=bool)
    only[1, 1, 2, 0] = True
    assert B.check_set(rows, ref, flipped, iv["lo"], iv["hi"], only)["holds"]
    for bad_x in (x * 0.3, x[:3]):
        _raises(ValueError, B.ball_forward, layers, bad_x)
    _raises(ValueError, B.check_set, rows, ref, dec, iv["hi"] + 1.0, iv["lo"], mask)


def _fast_weights():
    path = os.environ.get("IDEA_A_FAST_WEIGHTS") or os.environ.get("FAST_WEIGHTS")
    if path and os.path.isfile(path):
        return path
    if os.environ.get("IDEA_A_S5A_ON_THE_SESSION_MACHINE") == "1":
        raise AssertionError("IDEA_A_FAST_WEIGHTS does not name the Fast weight file on the session machine")
    raise Skip("IDEA_A_FAST_WEIGHTS is not set: the real Fast network is not tested here")


def _release_shaped_pairs(seed=5):
    """A random network of the Fast model's architecture (4 -> 128 -> 128 -> 128 -> 4) with fp16 values.  The
    self-checks make NO forward pass with the released weights (plan section 1, "Precisions of part A")."""
    import numpy as np
    rng, ch = np.random.default_rng(seed), (4, 128, 128, 128, 4)
    return [((rng.standard_normal((o, c, 3, 3, 3)) * 0.6 / (27 * c) ** 0.5).astype(np.float16),
             (rng.standard_normal(o) * 0.05).astype(np.float16)) for c, o in zip(ch[:-1], ch[1:])]


def _net_and_layers(B, pairs):
    import numpy as np
    import model
    net = model.Net.from_arrays([(W.astype(np.float64), b.astype(np.float64)) for W, b in pairs])
    return net, B.layers_from_arrays(pairs)


def test_a4_a_random_network_of_the_released_architecture_at_distance_3():
    B, _info = _flint_or_skip()
    import numpy as np
    import certify_interval as ci
    import encode
    import model
    net, layers = _net_and_layers(B, _release_shaped_pairs())
    assert [(l["C"], l["O"]) for l in layers] == [(4, 128), (128, 128), (128, 128), (128, 4)]
    backend, _binfo = S.a4_backend()                    # None: the 1e-13 version of the interval is then used here
    rng = np.random.default_rng(3)
    d = T = 3
    h = (d * d - 1) // 2
    worst = 0.0
    for basis in XZ:
        mask = encode.decision_voxel_mask(d, T, basis)
        for k in range(3):
            dets = np.zeros((1, 2 * T * h), dtype=np.uint8)
            if k:
                dets[0, rng.choice(2 * T * h, size=2 * k, replace=False)] = 1
            x = encode.encode(dets, d, T, basis)
            ref = model.forward(net, x, mode="f64")[0]
            dec = (ref >= 0.0).astype(np.uint8)
            iv = ci.interval_forward(net, x[0], rigorous=backend)
            assert iv["finite"] and bool(((iv["lo"] <= ref) & (ref <= iv["hi"])).all())
            rows, stats = B.ball_forward(layers, x[0])
            mids = B.midpoints(rows, T, d, d)
            worst = max(worst, float(np.max(np.abs(mids - ref) / (1.0 + np.abs(ref)))))
            chk = B.check_set(rows, ref, dec, iv["lo"], iv["hi"], mask)
            assert not chk["defect"] and chk["n_disjoint"] == 0 and chk["n_wrong_side"] == 0, (basis, k, chk)
            assert chk["n_decisions"] == int(mask.sum()) and chk["holds"] == (chk["n_contains_zero"] == 0), (basis, k, chk)
            assert chk["largest_radius"] <= 2.0 ** -80 and chk["largest_abs_midpoint_minus_f64"] <= 1e-9, chk
            assert stats["layers"][0]["largest_sum_radius_in_a_sample"] <= 2.0 ** -100 and len(stats["layers"]) == 4
    assert worst <= 1e-10, worst


def test_a4_the_released_weight_file_is_only_read():
    """The released Fast file: its digest, its shapes and its exact integer values (W = m * 2^-24), as s5a_ball reads
    them with st_reader, against model.py's own reading.  No forward pass is made with it."""
    path = _fast_weights()
    _need("numpy", "the weight file cannot be read")
    import numpy as np
    import model
    import s5a_ball as B
    assert I.sha256_file(path) == I.FAST_SHA256
    layers, sha = B.read_layers(path, expect_sha256=I.FAST_SHA256)
    assert sha == I.FAST_SHA256 and [(l["C"], l["O"]) for l in layers] == [(4, 128), (128, 128), (128, 128), (128, 4)]
    ref = model.load_net(path, require_release_shape=True, expect_sha256=I.FAST_SHA256)
    assert len(ref.layers) == len(layers) == 4
    for L, l in zip(layers, ref.layers):
        wm, b = l.matrix("f64")
        exact = np.vstack([wm, b[None, :]])
        want = [int(v) for v in np.rint(exact * 2.0 ** 24).ravel().tolist()]
        assert L["ints"] == want and len(want) == (27 * L["C"] + 1) * L["O"], L["name"]
        assert np.array_equal(np.array(want, dtype=np.float64) / 2.0 ** 24, exact.ravel()), L["name"]
    _raises(B.BallSetupError, B.read_layers, path, "0" * 64)


def test_a4_the_first_layer_against_exact_fractions_and_two_layers_against_mpmath():
    B, info = _flint_or_skip()
    _need("mpmath", "the reference at 60 digits cannot be computed")
    from fractions import Fraction
    import mpmath
    import numpy as np
    arb = B._flint().arb
    rng = np.random.default_rng(23)
    T, H, W = 2, 2, 3
    x = rng.integers(0, 3, size=(4, T, H, W)).astype(np.float64) / 2.0
    W1 = (rng.standard_normal((3, 4, 3, 3, 3)) * 0.4).astype(np.float16)
    b1 = (rng.standard_normal(3) * 0.2).astype(np.float16)
    W2 = (rng.standard_normal((2, 3, 3, 3, 3)) * 0.4).astype(np.float16)
    b2 = (rng.standard_normal(2) * 0.2).astype(np.float16)

    def conv(Wt, bt, vol, exact):
        """The definition, term by term: out[o][t][i][j] = b[o] + sum of W[o, c, a, be, ga] * in[c][t+a-1][i+be-1][j+ga-1]."""
        n_out, n_in = int(Wt.shape[0]), int(Wt.shape[1])
        out = [[[[None] * W for _i in range(H)] for _t in range(T)] for _o in range(n_out)]
        for o in range(n_out):
            for t in range(T):
                for i in range(H):
                    for j in range(W):
                        acc = exact(float(bt[o]))
                        for c in range(n_in):
                            for a in range(3):
                                for be in range(3):
                                    for ga in range(3):
                                        tt, ii, jj = t + a - 1, i + be - 1, j + ga - 1
                                        if 0 <= tt < T and 0 <= ii < H and 0 <= jj < W:
                                            acc = acc + exact(float(Wt[o, c, a, be, ga])) * vol[c][tt][ii][jj]
                        out[o][t][i][j] = acc
        return out

    xin = [[[[Fraction(float(x[c, t, i, j])) for j in range(W)] for i in range(H)] for t in range(T)] for c in range(4)]
    z1 = conv(W1, b1, xin, Fraction)                    # exact rationals
    # one layer: the ball is the exact rational (radius 0 when the library keeps dyadic numbers exact, as expected)
    rows, stats = B.ball_forward(B.layers_from_arrays([(W1, b1)]), x)
    exact_library = bool(info.get("dyadic_balls_are_exact") and info.get("whole_number_products_are_exact"))
    for o in range(3):
        for t in range(T):
            for i in range(H):
                for j in range(W):
                    ball = rows[(t * H + i) * W + j][o]
                    q = z1[o][t][i][j]
                    E = arb(q.numerator) / arb(q.denominator)
                    assert not (ball > E) and not (ball < E), (o, t, i, j, float(ball), float(q))
                    assert float(ball.rad()) <= 2.0 ** -100 and abs(float(ball) - float(q)) <= 1e-15 * (1.0 + abs(float(q)))
                    if exact_library:
                        assert (ball == E) is True and float(ball.rad()) == 0.0, (o, t, i, j)
    # two layers: every logit computed with mpmath at 60 digits lies inside its ball
    rows, stats = B.ball_forward(B.layers_from_arrays([(W1, b1), (W2, b2)]), x)
    with mpmath.workdps(60):
        beta = mpmath.sqrt(mpmath.mpf(2) / mpmath.pi)
        kappa = mpmath.mpf(44715) / 1000000
        act = [[[[None] * W for _i in range(H)] for _t in range(T)] for _o in range(3)]
        for o in range(3):
            for t in range(T):
                for i in range(H):
                    for j in range(W):
                        z = mpmath.mpf(z1[o][t][i][j].numerator) / z1[o][t][i][j].denominator
                        act[o][t][i][j] = z / 2 * (1 + mpmath.tanh(beta * (z + kappa * z ** 3)))
        z2 = conv(W2, b2, act, mpmath.mpf)
        scale = 10 ** 45
        for o in range(2):
            for t in range(T):
                for i in range(H):
                    for j in range(W):
                        ball = rows[(t * H + i) * W + j][o]
                        n = int(mpmath.floor(z2[o][t][i][j] * scale))        # the value lies in [n, n + 1] / 10^45
                        below, above = arb(n) / arb(scale), arb(n + 1) / arb(scale)
                        assert not (ball > above) and not (ball < below), (o, t, i, j, float(ball), float(z2[o][t][i][j]))
                        assert 0.0 < float(ball.rad()) <= 2.0 ** -90
                        assert abs(float(ball) - float(z2[o][t][i][j])) <= 1e-14 * (1.0 + abs(float(ball)))


def test_a4_gmpy2_at_another_version_counts_as_not_available():
    _need("stim", "certify_interval cannot be imported (it imports encode.py and circuit.py)")
    import certify_interval as ci

    class Lib(object):
        mpfr_version, exact_rounding, selftest, calls = None, True, {"ok": True}, 0

        def __init__(self, name, version, fallback):
            self.name, self.version, self.fallback = name, version, fallback

    def fake(which):
        def rigorous_backend(name):
            got = which.get(name)
            if isinstance(got, Exception):
                raise got
            return got
        return rigorous_backend

    orig = ci.rigorous_backend
    try:
        ci.rigorous_backend = fake({"gmpy2": Lib("gmpy2", "2.2.1", False), "mpmath_iv": Lib("mpmath_iv", "1.3.0", True)})
        b, info = S.a4_backend()
        assert b.name == "gmpy2" and info["name"] == "gmpy2" and info["note"] is None and info["gmpy2_pin"] == "2.2.1"
        ci.rigorous_backend = fake({"gmpy2": Lib("gmpy2", "2.1.5", False), "mpmath_iv": Lib("mpmath_iv", "1.3.0", True)})
        b, info = S.a4_backend()
        assert b.name == "mpmath_iv" and info["fallback"] is True and "counts as not available" in info["note"], info
        ci.rigorous_backend = fake({"gmpy2": ImportError("no gmpy2"), "mpmath_iv": Lib("mpmath_iv", "1.3.0", True)})
        b, info = S.a4_backend()
        assert b.name == "mpmath_iv" and "cannot be used" in info["note"] and "mpmath interval arithmetic" in info["note"]
        ci.rigorous_backend = fake({"gmpy2": ImportError("no gmpy2"), "mpmath_iv": RuntimeError("no mpmath")})
        b, info = S.a4_backend()
        assert b is None and info["name"] is None and "cannot be used either" in info["error"]
    finally:
        ci.rigorous_backend = orig
    assert S.GMPY2_PIN == "2.2.1"


def test_a4_one_set_end_to_end_with_the_ledger():
    B, _info = _flint_or_skip()
    _need("stim", "A4 cannot run")
    import numpy as np
    import encode
    import pipeline
    net, layers = _net_and_layers(B, _release_shaped_pairs())     # a random network: no pass with the released weights
    backend, binfo = S.a4_backend()
    if backend is None:
        raise Skip("no rigorous library for tanh (gmpy2 2.2.1, mpmath): A4 is 'not done' (%s)" % (binfo,))
    st = R.CodeState(3, "X")
    members = [0, st.mechs.n // 2, st.mechs.n - 1]
    events, obs = st.events_obs(members)
    dets = np.zeros((1, st.ndet), dtype=np.uint8)
    dets[0, events] = 1
    o = pipeline.run_network(net, dets, 3, 3, "X", mode="f64", keep_logits=1)
    s = {"id": "toy:X:1", "model": "fast", "d": 3, "T": 3, "basis": "X", "members": members, "n_faults": 3,
         "class": "certified", "events_s": events, "obs": obs, "pre_L": int(o["pre_L"][0]),
         "events_sp": [int(i) for i in np.flatnonzero(o["residual"][0])], "min_abs_centre": None}
    with tempfile.TemporaryDirectory() as tmp:
        L = S.PartALedger(tmp)
        rec = S.a4_one(s, net, layers, st, backend, lambda: L.start("A4", 1))
        assert not rec["defect"] and rec["passes_counted"] == 3 and rec["status"] in ("holds", "does not hold"), rec
        assert rec["holds"] == (rec["check"]["n_contains_zero"] == 0) and rec["check"]["n_disjoint"] == 0
        assert L.info()["fast_this_run"]["A4"] == 3 and L.left("A4") == 57
        assert rec["check"]["n_decisions"] == int(encode.decision_voxel_mask(3, 3, "X").sum())
        assert rec["interval"]["f64_logits_inside"] and rec["interval"]["recomputed_r43_holds"] is True
        m_now = rec["interval"]["min_abs_centre"]
        # the defects of the plan's "Precisions of part A", each with the set and the numbers that disagree
        count = lambda: L.start("A4", 1)
        msg = str(_raises(S.A4Defect, S.a4_one, dict(s, obs=1 - s["obs"]), net, layers, st, backend, count))
        assert "toy:X:1" in msg and "observable %d" % (obs,) in msg and "observable %d" % (1 - obs,) in msg, msg
        assert L.info()["fast_this_run"]["A4"] == 3         # stopped before any pass
        msg = str(_raises(S.A4Defect, S.a4_one, dict(s, pre_L=1 - s["pre_L"]), net, layers, st, backend, count))
        assert "toy:X:1" in msg and "logical frame %d" % (s["pre_L"],) in msg and "says %d" % (1 - s["pre_L"],) in msg, msg
        assert L.info()["fast_this_run"]["A4"] == 4         # the pass of my copy that was made is counted
        msg = str(_raises(S.A4Defect, S.a4_one, dict(s, min_abs_centre=2.0 * m_now + 1.0), net, layers, st, backend, count))
        assert "smallest |centre|" in msg and repr(m_now) in msg and repr(2.0 * m_now + 1.0) in msg, msg
        assert L.info()["fast_this_run"]["A4"] == 6         # my copy and the interval; the ball pass was not made
        rec = S.a4_one(dict(s, min_abs_centre=m_now * (1.0 + 1e-9)), net, layers, st, backend, count)
        assert not rec["defect"] and rec["interval"]["stored_min_abs_centre"] == m_now * (1.0 + 1e-9)
    counts = S.a4_counts({"items": {"a": {"status": "holds", "model": "fast"}, "b": {"status": "not reached", "model": "accurate"},
                                    "c": {"status": "holds", "model": "accurate", "adopted_from_an_earlier_run": True}}})
    assert counts["holds"] == 2 and counts["not reached"] == 1 and counts["adopted"] == 1 and counts["accurate"]["holds"] == 1


# ----------------------------------------------------------------------------
# A5 and the summary
# ----------------------------------------------------------------------------

_STAND_IN_SCRIPT = r'''
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--level", type=int)
ap.add_argument("--report")
ap.add_argument("--only-model")
ap.add_argument("--weights-fast")
ap.add_argument("--weights-accurate")
ap.add_argument("--sample-accurate", type=int, default=0)
ap.add_argument("--seed", type=int)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "behaviour.json")) as f:
    plan = json.load(f)
key = "level%d" % a.level + ("_" + a.only_model if a.only_model else "")
b = plan.get(key, {"code": 0})
for line in b.get("lines", []):
    print(line)
print("ARGS " + json.dumps(vars(a), sort_keys=True))
print("CWD " + os.getcwd())
if b.get("sleep"):
    time.sleep(b["sleep"])
if b.get("report") is not None:
    with open(a.report, "w") as f:
        json.dump(b["report"], f)
sys.exit(b.get("code", 0))
'''


def _stand_in_release(tmp, behaviour):
    rel = os.path.join(tmp, "release_candidate")
    os.makedirs(os.path.join(rel, "verify"), exist_ok=True)
    with open(os.path.join(rel, "verify", "verify.py"), "w", encoding="utf-8") as f:
        f.write(_STAND_IN_SCRIPT)
    with open(os.path.join(rel, "verify", "behaviour.json"), "w", encoding="utf-8") as f:
        json.dump(behaviour, f)
    weights = os.path.join(tmp, "w.safetensors")
    with open(weights, "w") as f:
        f.write("not a weight file: the stand-in script does not open it")
    return rel, weights


def _report(verdict, sets):
    return {"deposit_check": "level", "verdict": verdict, "summary": {"sets_compared": len(sets)},
            "checks": [{"group": "sets", "check": "x", "status": "PASS" if verdict == "PASS" else "FAIL", "detail": ""}],
            "sets": sets, "packages": {}}


def test_a5_the_four_calls_and_what_each_outcome_means():
    factory = _ledger_factory()
    ok_sets = [{"label": "X:1", "file": "f.json", "result": "PASS"}]
    with tempfile.TemporaryDirectory() as tmp:
        # level 0: a mismatch that is not a set; level 1: pass; level 2 Fast: pass; level 2 Accurate: could not run
        rel, w = _stand_in_release(tmp, {
            "level0": {"code": 1, "lines": ["[PASS] manifest a", "[FAIL] paper              a number differs -- 3 != 4"],
                       "report": _report("FAIL", [])},
            "level1": {"code": 0, "report": _report("PASS", ok_sets)},
            "level2_fast": {"code": 0, "report": _report("PASS", ok_sets)},
            "level2_accurate": {"code": 2, "lines": ["LEVEL 2 CANNOT RUN: the accurate weight file was not found."]}})
        out = os.path.join(tmp, "out1")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L)
        st = dict((k, v["status"]) for k, v in res["calls"].items())
        assert st == {"level0": "mismatch", "level1": "pass", "level2_fast": "pass", "level2_accurate": "not done"}, st
        assert code == 6 and not res["complete"] and res["defect"] is None
        assert res["calls"]["level0"]["fail_lines"] == ["[FAIL] paper              a number differs -- 3 != 4"]
        assert res["calls"]["level0"]["report"]["n_failed_checks"] == 1
        assert L.info()["fast_this_run"]["A5"] == 1506 and L.info()["accurate_apart_this_run"]["A5"] == 100
        assert res["calls"]["level2_fast"]["passes_written_in_the_ledger_before_the_start"] == 1506
        with open(os.path.join(out, DEP.A5_DIR, "level2_accurate.log")) as f:
            log_text = f.read()
        assert '"sample_accurate": 50' in log_text and '"seed": 20261122' in log_text and '"only_model": "accurate"' in log_text
        assert os.path.realpath(rel) in os.path.realpath(log_text.split("CWD ")[1].splitlines()[0])
        with open(os.path.join(out, DEP.A5_DIR, "level1.log")) as f:
            assert '"only_model": null' in f.read()
        assert os.listdir(os.path.join(rel, "verify")) == sorted(["behaviour.json", "verify.py"]) or \
            sorted(os.listdir(os.path.join(rel, "verify"))) == ["behaviour.json", "verify.py"]   # nothing written in the copy
        # everything passes: complete
        rel, w = _stand_in_release(tmp, {"level0": {"code": 0, "report": _report("PASS", [])},
                                         "level1": {"code": 0, "report": _report("PASS", ok_sets)},
                                         "level2_fast": {"code": 0, "report": _report("PASS", ok_sets)},
                                         "level2_accurate": {"code": 0, "report": _report("PASS", ok_sets)}})
        out = os.path.join(tmp, "out2")
        os.makedirs(out)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, S.PartALedger(out, ledger_factory=factory))
        assert code == 0 and res["complete"] and all(v["status"] == "pass" for v in res["calls"].values())
        # level 1: a set that is not reproduced: a DEFECT; level 2 is not started and nothing is counted
        bad = [{"label": "X:7", "file": "f.json", "result": "FAIL", "syndrome_equal": False}]
        rel, w = _stand_in_release(tmp, {"level1": {"code": 1, "lines": ['[FAIL] set X:7 of f.json: {"syndrome_equal": false}'],
                                                    "report": _report("FAIL", bad)}})
        out = os.path.join(tmp, "out3")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L)
        assert code == 5 and res["calls"]["level1"]["status"] == "DEFECT" and "level1" in res["defect"]
        assert "X:7" in res["defect"] and "syndrome_equal" in res["defect"], res["defect"]   # the set and what differs
        assert "level2_fast" not in res["calls"] and "level2_accurate" not in res["calls"]
        assert L.info()["fast_this_run"]["A5"] == 0
        assert res["calls"]["level1"]["report"]["sets_not_reproduced"][0]["label"] == "X:7"
        # a set whose process was lost is 'not computed': a mismatch, not a defect; level 1 that could not run stops level 2
        lost = [{"label": "X:8", "file": "f.json", "result": "FAIL", "not_computed": True}]
        rel, w = _stand_in_release(tmp, {"level1": {"code": 2}, "level2_fast": {"code": 1, "report": _report("FAIL", lost)}})
        out = os.path.join(tmp, "out4")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L)
        assert res["calls"]["level1"]["status"] == "not done" and res["calls"]["level2_fast"]["status"] == "not done"
        assert "level 1 could not run" in res["calls"]["level2_fast"]["text"] and L.info()["fast_this_run"]["A5"] == 0
        assert code == 6
        # level 1 ends with exit code 1 and no report (an uncaught error): "not done", and level 2 spends nothing
        rel, w = _stand_in_release(tmp, {"level1": {"code": 1, "lines": ["Traceback (most recent call last):", "KeyError: 'x'"]},
                                         "level2_fast": {"code": 0, "report": _report("PASS", ok_sets)}})
        out = os.path.join(tmp, "out4b")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L)
        assert res["calls"]["level1"]["status"] == "not done" and "without a report" in res["calls"]["level1"]["text"]
        assert res["calls"]["level1"]["last_lines"][-1].startswith("KeyError") or "KeyError" in " ".join(res["calls"]["level1"]["last_lines"])
        assert res["calls"]["level2_fast"]["status"] == "not done" and res["calls"]["level2_fast"]["started"] is False
        assert res["calls"]["level2_accurate"]["status"] == "not done"
        assert L.info()["fast_this_run"]["A5"] == 0 and L.info()["accurate_apart_this_run"]["A5"] == 0 and code == 6
        rel, w = _stand_in_release(tmp, {"level2_fast": {"code": 1, "report": _report("FAIL", lost)}})
        out = os.path.join(tmp, "out5")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L, precheck=lambda: None)
        assert res["calls"]["level2_fast"]["status"] == "mismatch" and res["calls"]["level2_fast"]["report"]["n_sets_not_computed"] == 1
        assert code == 0 and L.info()["fast_this_run"]["A5"] == 1506
        # the ledger refuses (an earlier run used the reservation); a precheck that says no; a time limit
        out = os.path.join(tmp, "out6")
        os.makedirs(out)
        L = S.PartALedger(out, {"fast_total": 1506, "by_analysis": {"A4": 0, "A5": 1506}, "unattributed": 0,
                                "accurate_apart": {"A4": 0, "A5": 0}}, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L)
        assert res["calls"]["level2_fast"]["status"] == "not done" and "refused" in res["calls"]["level2_fast"]["text"]
        assert L.L.started == 0 and code == 6
        out = os.path.join(tmp, "out7")
        os.makedirs(out)
        L = S.PartALedger(out, ledger_factory=factory)
        code, res = DEP.run_a5(out, rel, w, w, 0.0, L, precheck=lambda: "gmpy2 is not importable")
        assert res["calls"]["level2_fast"]["status"] == "not done" and L.L.started == 0
        assert res["calls"]["level2_accurate"]["status"] == "not done" and L.info()["accurate_apart_this_run"]["A5"] == 0
        rel, w = _stand_in_release(tmp, {"level0": {"code": 0, "sleep": 600}})
        out = os.path.join(tmp, "out8")
        os.makedirs(out)
        orig = DEP.CALLS
        DEP.CALLS = (("level0", 0, None, 0.05),)
        try:
            code, res = DEP.run_a5(out, rel, w, w, 0.0, S.PartALedger(out, ledger_factory=factory))
        finally:
            DEP.CALLS = orig
        assert res["calls"]["level0"]["status"] == "not done" and "time limit" in res["calls"]["level0"]["text"] and code == 6
    assert DEP.classify({"returncode": 0, "timed_out": False, "wall_limit_s": 60}, {"verdict": "FAIL", "n_sets_not_reproduced": 0}, [], 0)[0] == "mismatch"
    assert DEP.classify({"returncode": 3, "timed_out": False, "wall_limit_s": 60}, None, [], 0)[0] == "not done"
    # exit code 1 without a report: the script failed to run; with a report and no unreproduced set: a mismatch
    crashed = DEP.classify({"returncode": 1, "timed_out": False, "wall_limit_s": 60}, None, [], 0)
    assert crashed[0] == "not done" and crashed[1] is False and "without a report" in crashed[2]
    assert DEP.classify({"returncode": 1, "timed_out": False, "wall_limit_s": 60}, {"verdict": "FAIL", "n_sets_not_reproduced": 0},
                        ["[FAIL] paper x"], 1)[0] == "mismatch"
    assert DEP.classify({"returncode": 1, "timed_out": False, "wall_limit_s": 60}, None,
                        ['[FAIL] set X:1 of f.json: {"holds_equal": false}'], 1)[0] == "DEFECT"
    assert DEP.classify({"returncode": None, "timed_out": False, "wall_limit_s": 60, "error": "x"}, None, [], 0)[0] == "not done"


def test_a5_the_real_script_refuses_level_2_without_the_weight_file():
    """The deposit's own verify.py (the copy next to src/): level 2 for the Fast model with a weight file that does
    not exist must end with exit code 2, before any package is imported and without writing a report."""
    rel = os.path.join(ROOT, I.RELEASE_DIR_NAME)
    if not os.path.isfile(os.path.join(rel, *I.RELEASE_VERIFY_SCRIPT.split("/"))):
        if os.environ.get("IDEA_A_S5A_ON_THE_SESSION_MACHINE") == "1":
            raise AssertionError("release_candidate/verify/verify.py is not next to src/ on the session machine")
        raise Skip("release_candidate/ is not next to src/ (kaggle/package_release_candidate.py makes the copy)")
    with tempfile.TemporaryDirectory() as tmp:
        report, log_path = os.path.join(tmp, "level2_report.json"), os.path.join(tmp, "level2.log")
        cmd = DEP.command(sys.executable, 2, "fast", report, fast=os.path.join(tmp, "nonexistent.safetensors"))
        env = dict(os.environ)
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
        env.pop("PYTHONPATH", None)
        run = DIST.run_limited(cmd, 300, log_path=log_path, cwd=rel, env=env)
        assert run["returncode"] == 2 and not run["timed_out"], (run, DEP.tail(log_path))
        assert not os.path.isfile(report)
        lines, n_lines = DEP.fail_lines(log_path)
        status, defect, _text = DEP.classify(run, DEP.digest_report(report), lines, n_lines)
        assert status == "not done" and defect is False
        assert I.list_tree(rel) == [r[1] for r in I.read_manifest(os.path.join(ROOT, I.RELEASE_MANIFEST_NAME))], \
            "the call left a file inside the deposit's copy"


def test_the_summary_and_its_exit_codes():
    with tempfile.TemporaryDirectory() as out:
        code, s = SUM.build(out)
        assert code == 14 and len(s["incomplete"]) == 6 and "A4 did not run" in s["incomplete"]
        assert "INCOMPLETE" in SUM.text(s)
        for sub in ("a1", "a23", "a4", "a5"):
            os.makedirs(os.path.join(out, sub))
        I.write_json(os.path.join(out, "inputs_check.json"), {"plan_sha256": I.PLAN5_SHA256, "rules_sha256": "r" * 64,
                                                             "input_sha256": {"a": "b"}, "counts": dict(I.EXPECTED),
                                                             "release": {"files": 3, "manifest_sha256": "m" * 64}})
        calls = {"item1_d9_X": {"status": "decided", "parts": {"matcher_model": {"status": "decided", "value": 9},
                                                               "plain_model": {"status": "decided", "value": 9}}},
                 "item2_d9_X": {"status": "decided", "value": 9},
                 "item3_d9_X": {"status": "not decided", "value": None, "reason": "killed at its limit of 40.0 min"}}
        I.write_json(os.path.join(out, "a1", "a1_results.json"), {"complete": True, "calls": calls, "not_started": [],
                                                                  "summary": DIST.summarise(calls)})
        row = {"id": "fast_d9:X:1", "p": "0.006", "model": "fast", "d": 9, "basis": "X", "class": "certified",
               "n_faults": 3, "family": "B", "decided": True, "scope": "carrier", "verdict": "below", "ratio_right": 0.35,
               "W_right": 11.6, "W_wrong": 21.4}
        I.write_json(os.path.join(out, "a23", "a2_results.json"), {
            "complete": True, "rows": [row], "table": R.aggregate([row]), "checks": {}, "max_events": 24,
            "graphs": {"d9_X": {"per_p": {"0.006": {"w_min": 33.07, "boundary_path_weight": 33.07, "boundary_path_edges": 9,
                                                    "cross_type_components": 0, "attained_by": "the boundary-to-boundary path",
                                                    "restricted": True}}}}})
        I.write_json(os.path.join(out, "a23", "a3_results.json"), {
            "complete": True, "pairs_expected": 1, "grid_rows": [], "grid_values_done": list(range(61)),
            "grid_values_not_reached": [], "checks": {},
            "rows": [{"id": "pm_s2:X:5031", "p": "0.006", "W_right": 20.0, "W_wrong": 13.0, "ratio_right": 0.6, "ratio_wrong": 0.4,
                      "whole": {"W_right": 25.0, "W_wrong": 18.0}, "pymatching_prediction": 1, "pymatching_alone_fails": True,
                      "exact_weights_say": "PyMatching alone surely fails", "subset_of_a_stored_logical_path": False}]})
        order = [{"id": "fast_d9:X:1", "group": "fast_d9", "position": 0}]
        a4 = {"done": True, "complete": True, "order": order, "selection": {"drawn_positions": [1, 2, 3, 4, 5, 6, 7]},
              "items": {"fast_d9:X:1": {"status": "holds", "model": "fast",
                                        "check": {"n_decisions": 2097, "largest_radius": 1e-36,
                                                  "largest_abs_midpoint_minus_f64": 1e-13, "smallest_abs_midpoint": 0.4}}},
              "python_flint": {"python_flint": "0.9.0"}, "r43_backend": {"name": "gmpy2", "version": "2.2.1"}}
        a4["counts"] = S.a4_counts(a4)
        I.write_json(os.path.join(out, "a4", "a4_results.json"), a4)
        a5 = {"complete": True, "defect": None, "order": ["level0"],
              "calls": {"level0": {"status": "mismatch", "text": "at least one mismatch (exit code 1)", "n_fail_lines": 1,
                                   "fail_lines": ["[FAIL] paper x"], "report": None}}}
        I.write_json(os.path.join(out, "a5", "a5_results.json"), a5)
        L = S.PartALedger(out, ledger_factory=_ledger_factory())
        L.start("A4", 3)
        code, s = SUM.summarize(out)
        text = SUM.text(s)
        assert code == 0 and s["incomplete"] == [] and s["exit_code"] == 0, s["incomplete"]
        assert s["a1_not_decided"] and "killed at its limit" in text and "exact = d" in text
        assert "fast      9   certified" in text and "three faults: fast_d9:X:1" in text and "pm_s2:X:5031" in text
        assert "[FAIL] paper x" in text and "prior 131291 + started in this run 3" in text
        assert os.path.isfile(os.path.join(out, SUM.SUMMARY_TXT)) and I.read_json(os.path.join(out, SUM.SUMMARY_JSON))["exit_code"] == 0
        # an exact minimum that was withdrawn is said so; rows that do not add up are 'incomplete' (review, M3, m6)
        calls["item3_d9_X"] = {"status": "decided", "value": 10, "solution": [{"mechanism": k} for k in range(10)]}
        I.write_json(os.path.join(out, "a1", "a1_results.json"), {"complete": True, "calls": calls, "not_started": [],
                                                                  "summary": DIST.summarise(calls)})
        code, s = SUM.build(out)
        assert code == 0 and "WITHDRAWN: RC2's value 10 is above a checked upper bound (9)" in SUM.text(s)
        assert s["a1"]["summary"]["d9_X"]["exact_minimum"] is None
        a2_ok = I.read_json(os.path.join(out, "a23", "a2_results.json"))
        I.write_json(os.path.join(out, "a23", "a2_results.json"), dict(a2_ok, checks={"not_additive": 2}))
        code, s = SUM.build(out)
        assert code == 14 and any("2 rows whose carrier part and other part do not add up" in t for t in s["incomplete"])
        I.write_json(os.path.join(out, "a23", "a2_results.json"), a2_ok)
        # A4 killed inside a set: the sets that are in no record are counted as never started (review, m2)
        three = order + [{"id": "fast_d9:X:2", "group": "fast_d9", "position": 1}, {"id": "fast_d9:X:3", "group": "fast_d9", "position": 2}]
        I.write_json(os.path.join(out, "a4", "a4_results.json"), dict(a4, order=three, complete=False, cut=None))
        code, s = SUM.build(out)
        assert code == 14 and any("never started and in no record 2" in t for t in s["incomplete"]), s["incomplete"]
        assert "never started 2" in SUM.text(s)
        I.write_json(os.path.join(out, "a4", "a4_results.json"), a4)
        assert SUM.build(out)[0] == 0
        # an analysis that is not done, sets not reached, a defect file, the run script's stop code
        I.write_json(os.path.join(out, "a4", "a4_results.json"), {"done": False, "not_done_reason": "python-flint cannot be imported"})
        code, s = SUM.build(out)
        assert code == 14 and any("NOT DONE" in t for t in s["incomplete"]) and "NOT DONE" in SUM.text(s)
        I.write_json(os.path.join(out, "a4", "DEFECT_a4.json"), {"defect": "fast_d9:X:1: a ball is disjoint"})
        code, s = SUM.build(out)
        assert code == 13 and "DEFECTS" in SUM.text(s)
        os.remove(os.path.join(out, "a4", "DEFECT_a4.json"))

        class A(object):
            status, reason, rules_sha, plan_sha, code_hash, steps_tsv, flags, minutes, declared = "S", "R", "", "", "c", None, None, "1 of 550", "0"
            stop_code = "13"
        assert SUM.build(out, A())[0] == 13
        A.stop_code = "10"
        assert SUM.build(out, A())[0] == 14


# ----------------------------------------------------------------------------

def _tests(only=None):
    names = sorted(n for n, v in globals().items() if n.startswith("test_") and callable(v))
    return [n for n in names if not only or n in only]


def main(argv=None):
    only = set(a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith("-"))
    names = _tests(only)
    t_all = time.time()
    n_pass = n_fail = n_skip = 0
    failures = []
    for name in names:
        t0 = time.time()
        try:
            globals()[name]()
        except Skip as exc:
            n_skip += 1
            print("skip  %-70s %6.2fs  %s" % ("test_session5a." + name, time.time() - t0, exc))
        except Exception:
            n_fail += 1
            failures.append(name)
            print("FAIL  %-70s %6.2fs" % ("test_session5a." + name, time.time() - t0))
            traceback.print_exc()
        else:
            n_pass += 1
            print("pass  %-70s %6.2fs" % ("test_session5a." + name, time.time() - t0))
        sys.stdout.flush()
    print("-" * 78)
    print("tests passed: %d   failed: %d   skipped: %d   total time: %.1fs" % (n_pass, n_fail, n_skip, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join(failures))
    ok = n_fail == 0 and n_pass > 0 and len(names) > 0
    print("RESULT: %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
