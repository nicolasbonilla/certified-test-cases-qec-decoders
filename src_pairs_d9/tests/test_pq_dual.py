#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure tests of amendment 1 (two cards): the split, the merge of states and ledgers, the cross-check, resume after a
cut of one or both workers, a failing worker stopping the run.  The workers are the real pq_run.py driven in-process
with the FAKE modules of test_pq_run_mock.py (no network is evaluated, nothing is simulated or decoded).

    python -I -B src/tests/test_pq_dual.py
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import test_pq_run_mock as M  # noqa: E402  (installs the fakes and the small sizes)

import numpy as np  # noqa: E402

import pq_core as Q  # noqa: E402
import pq_dual  # noqa: E402
import pq_run  # noqa: E402

TMP = M.TMP
AMEND = os.path.join(TMP, "amendment.md")
with open(AMEND, "w", encoding="utf-8") as f:
    f.write("fake amendment of the tests\n")
Q.AMENDMENT_SHA256 = hashlib.sha256(open(AMEND, "rb").read()).hexdigest()
AMEND3 = os.path.join(TMP, "amendment3.md")
with open(AMEND3, "w", encoding="utf-8") as f:
    f.write("fake amendment 3 of the tests\n")
Q.AMENDMENT3_SHA256 = hashlib.sha256(open(AMEND3, "rb").read()).hexdigest()
TEST_ARGS = ["--device", "cpu", "--sub-batch", "32", "--job-rows", "16", "--reserve-s", "0"]
PLAN_FOR = {}                  # worker name -> FAKE settings for that worker (cuts, perturbations)


class _Done(object):
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code

    def stop(self):
        pass


def runner(args, gpu, name):
    """A worker run in this process, to its end (the fakes make it fast)."""
    saved = dict(M.FAKE)
    M.FAKE.update(PLAN_FOR.get(name, {}))
    M.FAKE["launches"] = 0
    pq_run._STOP["signal"] = None
    try:
        code = pq_run.main(list(args) + TEST_ARGS)
    finally:
        M.FAKE.clear()
        M.FAKE.update(saved)
        pq_run._STOP["signal"] = None
    return _Done(code)


def dual(out, priors, n_gpus=2):
    argv = ["--out", out, "--weights", "w", "--plan", M.PLAN, "--amendment", AMEND, "--amendment3", AMEND3,
            "--notebook", "test"]
    for p in priors:
        argv += ["--prior", p]
    return pq_dual.main(argv, runner=runner, n_gpus=n_gpus)


def records(out):
    st = Q.read_json(os.path.join(out, "pq_state.json"))
    recs = []
    for r in st["blocks"]:
        z = np.load(os.path.join(out, r["file"]))
        recs.append((r["basis"], r["k"], r["lo"], r["hi"], r["counts"]["reevaluated"], tuple(z["rank"].tolist()),
                     tuple(z["reason"].tolist()), tuple(z["fin64_0.006"].tolist())))
    return st, recs


def reference():
    out = os.path.join(TMP, "ref")
    if not os.path.isdir(out):
        assert M._run(out) == 0
    return records(out)[1]


def run1_like(name, blocks=3):
    out = os.path.join(TMP, name)
    assert M._run(out, max_blocks=blocks) == 0          # one card, blocks X-0 .. X-(blocks-1), as run 1
    return out


def test_split_real_sizes():
    saved = dict(Q.N_MECH), Q.BLOCK_PAIRS
    Q.N_MECH, Q.BLOCK_PAIRS = {"X": 11899, "Z": 11898}, 250000
    try:
        st = Q.new_state("full")
        for k in range(120):                            # what run 1 is expected to record
            lo, hi = Q.block_range(11899, k)
            st["blocks"].append({"basis": "X", "k": k, "lo": lo, "hi": hi, "pairs": hi - lo, "file_sha256": str(k)})
        Q.validate_state(st, "full")
        a, b = Q.remaining(st, part=0), Q.remaining(st, part=1)
        allr = Q.remaining(st)
        assert not (set(a) & set(b)) and sorted(a + b, key=allr.index) == allr
        assert len(allr) == 568 - 120 and len(a) == len(b) == 224
        assert all(k % 2 == 0 for _b, k in a) and all(k % 2 == 1 for _b, k in b)
        assert a[0] == ("X", 120) and b[0] == ("X", 121)
        assert Q.next_block(st, part=0) == ("X", 120) and Q.next_block(st) == ("X", 120)
    finally:
        Q.N_MECH, Q.BLOCK_PAIRS = saved


def test_merge_states_and_ledgers_pure():
    nm, B = {"X": 6, "Z": 5}, 4                         # X: 4 blocks, Z: 3 blocks
    def rec(b, k, sha):
        lo, hi = Q.block_range(nm[b], k, B)
        c = Q.empty_counts()
        c["pairs"] = hi - lo
        return {"basis": b, "k": k, "lo": lo, "hi": hi, "pairs": hi - lo, "counts": c, "file_sha256": sha}
    prior = Q.new_state("full", nm, B)
    Q.record_block(prior, rec("X", 0, "a"), nm, B)
    w0, w1 = (Q.new_state("full", nm, B) for _ in range(2))
    for w in (w0, w1):
        Q.record_block(w, rec("X", 0, "a"), nm, B)       # inherited by both cards
    for k in (2,):
        Q.record_block(w0, rec("X", k, "x%d" % k), nm, B, part=0)
    try:
        Q.record_block(w0, rec("X", 1, "bad"), nm, B, part=0)   # not in card 0's share
    except Q.StateError:
        pass
    else:
        raise AssertionError("a block of the other card was accepted")
    Q.record_block(w0, rec("Z", 0, "z0"), nm, B, part=0)
    Q.record_block(w1, rec("X", 1, "x1"), nm, B, part=1)
    m = Q.merge_states([prior, w0, w1], nm, B)
    assert [(r["basis"], r["k"]) for r in m["blocks"]] == [("X", 0), ("X", 1), ("X", 2), ("Z", 0)]
    assert Q.remaining(m, None, nm, B) == [("X", 3), ("Z", 1), ("Z", 2)]
    bad = Q.new_state("full", nm, B)
    Q.record_block(bad, rec("X", 0, "different"), nm, B)
    try:
        Q.merge_states([prior, bad], nm, B)
    except Q.StateError:
        pass
    else:
        raise AssertionError("a block recorded twice with different contents was accepted")
    # ledgers: the inherited run once, each card's run once, the timing passes once
    L0 = {"study": Q.PLAN_NAME, "uses": {"screen:pairs": 700}, "timing_runs_included": ["T"], "open": {},
          "interrupted_not_recorded": [], "runs": [{"started_utc": "r1", "notebook": "n1", "uses": {"screen:pairs": 500}}]}
    La = {"study": Q.PLAN_NAME, "uses": {"screen:pairs": 800}, "timing_runs_included": ["T"],
          "open": {"X-0003": {"screen:pairs": 4}}, "interrupted_not_recorded": [],
          "runs": L0["runs"] + [{"started_utc": "r2", "notebook": "n2", "worker": "gpu0", "uses": {"screen:pairs": 100}}]}
    Lb = {"study": Q.PLAN_NAME, "uses": {"screen:pairs": 750}, "timing_runs_included": ["T"], "open": {},
          "interrupted_not_recorded": [],
          "runs": L0["runs"] + [{"started_utc": "r2", "notebook": "n2", "worker": "gpu1", "uses": {"screen:pairs": 50}}]}
    Lm = Q.merge_ledgers([L0, La, Lb], recorded_ids=["X-0000", "X-0001", "X-0002"])
    assert Lm["uses"]["screen:pairs"] == 200 + 500 + 100 + 50 and len(Lm["runs"]) == 3
    assert [x["block"] for x in Lm["interrupted_not_recorded"]] == ["X-0003"] and Lm["open"] == {}
    assert Q.merge_ledgers([Lm, La])["uses"]["screen:pairs"] == 850          # merging again changes nothing


def test_dual_run_complete_and_equal_to_one_card():
    ref = reference()
    a = run1_like("d_run1")
    out = os.path.join(TMP, "d_run2")
    assert dual(out, [a]) == 0
    st, recs = records(out)
    assert recs == ref and Q.verdict(st)["complete"]
    cc = Q.read_json(os.path.join(out, "PQ_CROSSCHECK.json"))
    assert cc["identical"] is True and cc["block"] == "X-0000"
    L = Q.read_json(os.path.join(out, "pq_ledger.json"))
    total = Q.n_pairs(30) + Q.n_pairs(29)
    assert L["uses"]["screen:pairs"] == total                              # every block once
    assert L["uses"]["screen:crosscheck"] == 2 * 100                       # the cross-check on both cards, apart
    assert L["uses"]["f64:crosscheck"] > 0
    # the cards took their shares only
    for g in (0, 1):
        sw = Q.read_json(os.path.join(out, "w%d" % g, "pq_state.json"))
        own = [r for r in sw["blocks"] if (r["basis"], r["k"]) not in [(x[0], x[1]) for x in ref[:3]]]
        assert own and all(r["k"] % 2 == g for r in own)
    # the merged output chains like a one-card output: a further run finds nothing left
    out3 = os.path.join(TMP, "d_run3")
    assert dual(out3, [out, os.path.join(out, "w0"), os.path.join(out, "w1"), os.path.join(out, "cc0")]) == 0
    assert records(out3)[1] == ref
    assert Q.read_json(os.path.join(out3, "pq_ledger.json"))["uses"]["screen:pairs"] == total


def test_resume_after_cut_of_one_and_of_both_workers():
    ref = reference()
    a = run1_like("c_run1")
    o1 = os.path.join(TMP, "c_run2")
    PLAN_FOR.clear()
    PLAN_FOR["w0"] = {"interrupt_after": 6}             # both cards are cut inside their second block
    PLAN_FOR["w1"] = {"interrupt_after": 6}
    try:
        assert dual(o1, [a]) == 6
    finally:
        PLAN_FOR.clear()
    st1 = Q.read_json(os.path.join(o1, "pq_state.json"))
    assert Q.remaining(st1, part=0) and Q.remaining(st1, part=1)
    got = [(r["basis"], r["k"]) for r in st1["blocks"]]
    # card 0: X-4 (35 pairs) and Z-0; card 1: X-3; then both were cut
    assert got == [("X", 0), ("X", 1), ("X", 2), ("X", 3), ("X", 4), ("Z", 0)], got
    o2 = os.path.join(TMP, "c_run3")
    PLAN_FOR["w1"] = {"interrupt_after": 2}             # then only card 1 is cut (in its first block)
    try:
        assert dual(o2, [o1, os.path.join(o1, "w0"), os.path.join(o1, "w1")]) == 6
    finally:
        PLAN_FOR.clear()
    st2 = Q.read_json(os.path.join(o2, "pq_state.json"))
    assert not Q.remaining(st2, part=0) and Q.remaining(st2, part=1)
    o3 = os.path.join(TMP, "c_run4")
    assert dual(o3, [o2]) == 0
    st, recs = records(o3)
    assert recs == ref
    L = Q.read_json(os.path.join(o3, "pq_ledger.json"))
    assert L["uses"]["screen:pairs"] == Q.n_pairs(30) + Q.n_pairs(29) + sum(
        x["uses"].get("screen:pairs", 0) for x in L["interrupted_not_recorded"])
    assert L["interrupted_not_recorded"]


def test_crosscheck_failure_stops_before_any_new_block():
    a = run1_like("x_run1")
    out = os.path.join(TMP, "x_run2")
    PLAN_FOR["cc1"] = {"quiet": True}                   # card 1 computes something else on X-0000
    try:
        assert dual(out, [a]) == Q.EXIT_CROSSCHECK
    finally:
        PLAN_FOR.clear()
    assert not os.path.isdir(os.path.join(out, "w0")) and not os.path.isdir(os.path.join(out, "w1"))
    assert Q.read_json(os.path.join(out, "PQ_CROSSCHECK.json"))["identical"] is False
    assert len(Q.read_json(os.path.join(out, "pq_state.json"))["blocks"]) == 3


def test_failing_worker_stops_the_other_and_the_study():
    class H(object):
        def __init__(self, first):
            self.c, self.stopped = first, False

        def poll(self):
            return self.c

        def stop(self):
            self.stopped, self.c = True, 6
    h0, h1 = H(15), H(None)
    codes = pq_dual.supervise([h0, h1], poll_s=0.0)
    assert codes == [15, 6] and h1.stopped and pq_dual.run_code(codes) == 15
    assert pq_dual.run_code([0, 0]) == 0 and pq_dual.run_code([0, 6]) == 6 and pq_dual.run_code([5, 15]) == 15
    a = run1_like("f_run1")
    out = os.path.join(TMP, "f_run2")
    PLAN_FOR["w0"] = {"disagree": ("Z",)}               # card 0 meets a disagreement (on its first Z block)
    try:
        assert dual(out, [a]) == 15
    finally:
        PLAN_FOR.clear()
    assert Q.read_json(os.path.join(out, "pq_state.json"))["stopped"]
    assert dual(os.path.join(TMP, "f_run3"), [out]) == 10      # never resumed without the author


def test_chained_to_the_timing_run():
    """Amendment 3: the first full run is the two-card run, chained to the timing run's output only.  Nothing of the
    timing run enters the enumeration (every block is evaluated, X-0000 and Z-0000 included); its X-0000 is the
    cross-check reference; its passes are in the ledger once; the next run, chained to this output only, finds the
    enumeration's own X-0000 as reference."""
    ref = reference()
    t = os.path.join(TMP, "t_timing")
    assert M._run(t, mode="timing") == 0                 # blocks X-0 and Z-0, not part of the enumeration
    out = os.path.join(TMP, "t_run")
    PLAN_FOR["w1"] = {"interrupt_after": 6}             # card 1 is cut: a next run is needed
    try:
        assert dual(out, [t]) == 6
    finally:
        PLAN_FOR.clear()
    cc = Q.read_json(os.path.join(out, "PQ_CROSSCHECK.json"))
    assert cc["identical"] is True and "timing" in cc["reference"]
    st = Q.read_json(os.path.join(out, "pq_state.json"))
    assert st["blocks"][0]["basis"] == "X" and st["blocks"][0]["k"] == 0        # X-0 evaluated by the enumeration
    assert Q.remaining(st, part=1)
    assert os.path.isfile(os.path.join(out, "timing_reference", "blocks", "X-0000.npz"))
    L = Q.read_json(os.path.join(out, "pq_ledger.json"))
    assert L["timing_runs_included"] and len(L["timing_runs_included"]) == 1
    out2 = os.path.join(TMP, "t_run2")
    priors = [out] + [os.path.join(out, x) for x in ("w0", "w1", "cc0", "cc1", "prior_merged", "timing_reference")]
    assert dual(out2, priors) == 0
    cc2 = Q.read_json(os.path.join(out2, "PQ_CROSSCHECK.json"))
    assert cc2["identical"] is True and "enumeration" in cc2["reference"]
    st2, recs = records(out2)
    assert recs == ref and Q.verdict(st2)["complete"]
    L2 = Q.read_json(os.path.join(out2, "pq_ledger.json"))
    total = Q.n_pairs(30) + Q.n_pairs(29)
    assert L2["uses"]["screen:pairs"] == total + 200 + sum(         # + the timing run's 200, once
        x["uses"].get("screen:pairs", 0) for x in L2["interrupted_not_recorded"])
    assert len(L2["timing_runs_included"]) == 1


def test_single_card_fallback():
    ref = reference()
    a = run1_like("s_run1")
    out = os.path.join(TMP, "s_run2")
    assert dual(out, [a], n_gpus=1) == 0
    assert not os.path.isdir(os.path.join(out, "cc0"))
    assert records(out)[1] == ref


def main():
    names = ["test_split_real_sizes", "test_merge_states_and_ledgers_pure", "test_dual_run_complete_and_equal_to_one_card",
             "test_resume_after_cut_of_one_and_of_both_workers", "test_crosscheck_failure_stops_before_any_new_block",
             "test_failing_worker_stops_the_other_and_the_study", "test_chained_to_the_timing_run",
             "test_single_card_fallback"]
    try:
        for n in names:
            globals()[n]()
            print("ok  %s" % (n,))
        print("ALL %d TESTS PASSED" % (len(names),))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
