#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure tests of pq_core.py (PLAN_ESTUDIO_PAREJAS_D9.md): ordering, indexing, block boundaries, resume, the hash
sample, the ledger and the verdict.  No network, no circuit, no matcher, no simulation.

    python -I -B src/tests/test_pq_core.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

import pq_core as Q  # noqa: E402


def test_rank_unrank_small_exhaustive():
    for n in range(2, 41):
        want = [(i, j) for i in range(n) for j in range(i + 1, n)]       # lexicographic order
        r = np.arange(Q.n_pairs(n), dtype=np.int64)
        I, J = Q.unrank(r, n)
        assert list(zip(I.tolist(), J.tolist())) == want, n
        assert Q.rank(I, J, n).tolist() == r.tolist()


def test_rank_unrank_real_sizes():
    rng = np.random.default_rng(1)
    for b, n in Q.N_MECH.items():
        N = Q.n_pairs(n)
        edges = [0, 1, N - 2, N - 1] + [int(Q.row_start(i, n)) for i in (1, 2, n // 2, n - 3, n - 2)]
        edges += [int(Q.row_start(i, n)) - 1 for i in (1, 2, n // 2, n - 2)]
        r = np.array(sorted(set(edges)) + rng.integers(0, N, 200000).tolist(), dtype=np.int64)
        I, J = Q.unrank(r, n)
        assert (I >= 0).all() and (J > I).all() and (J < n).all()
        assert np.array_equal(Q.rank(I, J, n), r)
        i0, j0 = Q.unrank([0, N - 1], n)
        assert (int(i0[0]), int(j0[0])) == (0, 1) and (int(i0[1]), int(j0[1])) == (n - 2, n - 1)
        # consecutive ranks are consecutive pairs in lexicographic order
        I, J = Q.unrank(np.arange(N - 3000, N), n)
        key = I * n + J
        assert (np.diff(key) > 0).all()


def test_rank_refuses():
    for bad in ((1, 1), (2, 1), (-1, 3), (0, 5)):
        try:
            Q.rank(bad[0], bad[1], 5)
        except ValueError:
            continue
        raise AssertionError("rank accepted %r" % (bad,))
    try:
        Q.unrank([10], 5)
    except ValueError:
        pass
    else:
        raise AssertionError("unrank accepted a rank outside")


def test_plan_numbers_and_blocks():
    assert Q.n_pairs(11899) == 70787151 and Q.n_pairs(11898) == 70775253
    assert Q.n_pairs(11899) + Q.n_pairs(11898) == Q.TOTAL_PAIRS == 141562404
    assert Q.n_blocks(11899) == 284 and Q.n_blocks(11898) == 284
    sched = Q.schedule()
    assert len(sched) == 568 and sched[0] == ("X", 0) and sched[283] == ("X", 283) and sched[284] == ("Z", 0)
    assert sched[-1] == ("Z", 283)
    for b, n in Q.N_MECH.items():
        prev = 0
        total = 0
        for k in range(Q.n_blocks(n)):
            lo, hi = Q.block_range(n, k)
            assert lo == prev and hi > lo
            assert hi - lo == Q.BLOCK_PAIRS or k == Q.n_blocks(n) - 1
            prev = hi
            total += hi - lo
        assert prev == Q.n_pairs(n) and total == Q.n_pairs(n)
    assert Q.block_range(11899, 283) == (70750000, 70787151)
    assert Q.block_range(11898, 283) == (70750000, 70775253)
    for bad in (-1, 284):
        try:
            Q.block_range(11899, bad)
        except ValueError:
            continue
        raise AssertionError("block %d accepted" % (bad,))


def test_block_boundaries_pairs_disjoint_and_complete_small():
    n, B = 23, 17
    seen = []
    for (b, k) in Q.schedule({"X": n, "Z": n - 1}, B):
        if b != "X":
            continue
        lo, hi = Q.block_range(n, k, B)
        I, J = Q.unrank(np.arange(lo, hi), n)
        seen += list(zip(I.tolist(), J.tolist()))
    assert seen == [(i, j) for i in range(n) for j in range(i + 1, n)]


def test_sample_text_and_hash():
    assert Q.sample_text("X", 7, 3) == "X:3,7" == Q.sample_text("X", 3, 7)
    # the audit's text (search4.sample_text): '<basis>:' + sorted members in decimal, comma-separated
    audit_text = "%s:%s" % ("Z", ",".join(str(m) for m in sorted([11, 2])))
    assert Q.sample_text("Z", 11, 2) == audit_text
    want = int.from_bytes(hashlib.sha256(b"Z:2,11").digest()[:8], "big")
    assert Q.digest64("Z", 2, 11) == want
    rng = np.random.default_rng(5)
    I = rng.integers(0, 11898, 3000)
    J = (I + 1 + rng.integers(0, 50, 3000)) % 11898
    got = Q.in_sample_many("Z", I, J)
    lim = (1 << 64) // 100
    assert got.tolist() == [Q.digest64("Z", a, b) < lim for a, b in zip(I.tolist(), J.tolist())]
    I, J = Q.unrank(np.arange(0, 200000), 11899)
    frac = Q.in_sample_many("X", I, J).mean()
    assert 0.009 < frac < 0.011, frac
    # the sample of a pair does not depend on the order of its members or on the batch it is in
    assert Q.in_sample_many("X", J[:500], I[:500]).tolist() == Q.in_sample_many("X", I[:500], J[:500]).tolist()


def test_port_check_ranks():
    r = Q.port_check_ranks(Q.n_pairs(11899))
    assert len(r) == 128 and r[0] == 0 and r[-1] == Q.n_pairs(11899) - 1 and r == sorted(set(r))
    assert Q.port_check_ranks(1) == [0]


def test_margin_float32():
    m32 = Q.margin_as_float32()
    assert m32.dtype == np.float32 and float(m32) <= Q.MARGIN_FAST < float(np.nextafter(m32, np.float32(1)))
    a = np.array([m32, np.nextafter(m32, np.float32(1)), np.nextafter(m32, np.float32(0))], dtype=np.float32)
    assert ((a <= m32) == (a.astype(np.float64) <= Q.MARGIN_FAST)).all()


def test_reasons_and_failing():
    f = {"0.006": [1, 0, 0, 0], "0.003": [0, 1, 0, 0]}
    r = Q.reasons(f, [0, 0, 1, 0], [0, 1, 0, 0])
    assert r.tolist() == [1, 2 | 8, 4, 0]
    assert Q.failing([1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0]).tolist() == [True, False, False, False]


def _rec(n_mech, B, q, sha="h"):
    b, k = Q.schedule(n_mech, B)[q]
    lo, hi = Q.block_range(n_mech[b], k, B)
    c = Q.empty_counts()
    c["pairs"] = hi - lo
    return {"basis": b, "k": k, "lo": lo, "hi": hi, "pairs": hi - lo, "counts": c, "file_sha256": "%s%d" % (sha, q)}


def test_state_order_resume_and_refusals():
    nm, B = {"X": 6, "Z": 5}, 4                         # X: 15 pairs = 4 blocks; Z: 10 pairs = 3 blocks
    st = Q.new_state("full", nm, B)
    assert Q.next_block(st, nm, B) == ("X", 0)
    for q in range(3):
        Q.record_block(st, _rec(nm, B, q), nm, B)
    assert Q.next_block(st, nm, B) == ("X", 3)
    try:
        Q.record_block(st, _rec(nm, B, 4), nm, B)          # skipping a block is refused
    except Q.StateError:
        pass
    else:
        raise AssertionError("a skipped block was accepted")
    try:
        Q.record_block(st, _rec(nm, B, 2), nm, B)          # a block recorded twice is refused
    except Q.StateError:
        pass
    else:
        raise AssertionError("a repeated block was accepted")
    # resume: the checkpoint written to disk and read again continues at the same block
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, "s.json")
        Q.write_json_atomic(p, st)
        st2 = Q.read_json(p)
        Q.validate_state(st2, "full", nm, B)
        assert Q.next_block(st2, nm, B) == ("X", 3)
        for q in range(3, 7):
            Q.record_block(st2, _rec(nm, B, q), nm, B)
        assert Q.next_block(st2, nm, B) is None
        # every pair of both bases is in exactly one recorded block
        for b in Q.BASES:
            rs = [(r["lo"], r["hi"]) for r in st2["blocks"] if r["basis"] == b]
            assert rs[0][0] == 0 and rs[-1][1] == Q.n_pairs(nm[b])
            assert all(rs[q][1] == rs[q + 1][0] for q in range(len(rs) - 1))
        # a tampered record is refused
        bad = json.loads(json.dumps(st2))
        bad["blocks"][1]["hi"] += 1
        try:
            Q.validate_state(bad, "full", nm, B)
        except Q.StateError:
            pass
        else:
            raise AssertionError("a tampered record was accepted")
        try:
            Q.validate_state(st2, "timing", nm, B)
        except Q.StateError:
            pass
        else:
            raise AssertionError("a full checkpoint was accepted as a timing one")
        # choose_prior: the longest, others must be its prefix; timing states are never used to resume
        assert Q.choose_prior([st, st2, Q.new_state("timing", nm, B)]) is st2
        other = json.loads(json.dumps(st))
        other["blocks"][0]["file_sha256"] = "zzz"
        try:
            Q.choose_prior([other, st2])
        except Q.StateError:
            pass
        else:
            raise AssertionError("two disagreeing checkpoints were accepted")
        assert Q.choose_prior([Q.new_state("timing", nm, B)]) is None
    finally:
        shutil.rmtree(tmp)


def test_ledger_before_and_interruption():
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, "l.json")
        L = Q.Ledger(p, run_info={"mode": "full"})
        L.count("screen:pairs", 250000, block="X-0000")
        assert Q.read_json(p)["uses"]["screen:pairs"] == 250000          # on disk at once
        assert Q.read_json(p)["open"]["X-0000"]["screen:pairs"] == 250000
        L.count("screen:pairs", 250000, block="X-0001")                  # X-0001 screened while X-0000 waits
        L.count("f64:pairs", 2600, block="X-0000")
        assert sorted(Q.read_json(p)["open"]) == ["X-0000", "X-0001"]
        L.close_block("X-0000")
        L.count("f64:pairs", 2500, block="X-0001")                       # then the notebook is cut
        L.count("screen:pairs", 250000, block="X-0002")
        L2 = Q.Ledger(p, prior=Q.read_json(p), run_info={"mode": "full"})
        L2.settle_open(["X-0000"])                                         # X-0001 and X-0002 have no record
        d = Q.read_json(p)
        assert d["open"] == {} and [x["block"] for x in d["interrupted_not_recorded"]] == ["X-0001", "X-0002"]
        assert d["interrupted_not_recorded"][0]["uses"] == {"screen:pairs": 250000, "f64:pairs": 2500}
        assert d["uses"]["screen:pairs"] == 750000 and len(d["runs"]) == 2
        assert d["runs"][1]["uses"]["screen:pairs"] == 0
        # an open block whose record exists is simply closed
        L2.count("screen:pairs", 10, block="X-0003")
        L3 = Q.Ledger(p, prior=Q.read_json(p))
        L3.settle_open(["X-0000", "X-0001", "X-0002", "X-0003"])
        assert len(Q.read_json(p)["interrupted_not_recorded"]) == 2
        # at the end of a run, the blocks still open are written down as interrupted
        L3.count("screen:pairs", 5, block="X-0004")
        L3.abandon_open("deadline")
        d = Q.read_json(p)
        assert d["open"] == {} and d["interrupted_not_recorded"][-1]["block"] == "X-0004"
        # the timing run's ledger is added once
        tl = {"study": Q.PLAN_NAME, "uses": {"screen:pairs": 500000, "f64:pairs": 5000},
              "runs": [{"started_utc": "T1"}]}
        assert L3.include_timing(tl) is True and L3.include_timing(tl) is False
        assert Q.read_json(p)["uses"]["f64:pairs"] == 2600 + 2500 + 5000
        try:
            L3.count("rule3", 1)
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown use was accepted")
    finally:
        shutil.rmtree(tmp)


def test_verdict_cases():
    nm, B = {"X": 4, "Z": 3}, 4                         # X: 6 pairs = 2 blocks; Z: 3 pairs = 1 block
    st = Q.new_state("full", nm, B)
    v = Q.verdict(st, nm, B)
    assert v["case"] == "c" and "no claim of exhaustiveness" in v["sentence"]
    Q.record_block(st, _rec(nm, B, 0), nm, B)
    v = Q.verdict(st, nm, B)
    assert v["case"] == "c" and abs(v["per_basis"]["X"]["fraction_evaluated"] - 4 / 6.0) < 1e-12
    Q.record_block(st, _rec(nm, B, 1), nm, B)
    Q.record_block(st, _rec(nm, B, 2), nm, B)
    v = Q.verdict(st, nm, B)
    assert v["case"] == "a" and v["sentence"] == Q.SENTENCE_A and v["complete"]
    assert v["counts"]["pairs"] == 9
    st["failing_pairs_f64"].append({"basis": "X", "members": [0, 1]})
    st["blocks"][0]["counts"]["0.006"]["final_failing"] = 1
    v = Q.verdict(st, nm, B)
    assert v["case"] == "b" and "smallest failing weight of the Fast pipeline at d=9 is two" in v["sentence"]
    # a partial enumeration with a failing pair says both
    st2 = Q.new_state("full", nm, B)
    Q.record_block(st2, _rec(nm, B, 0), nm, B)
    st2["failing_pairs_f64"].append({"basis": "X", "members": [0, 2]})
    v = Q.verdict(st2, nm, B)
    assert v["case"] == "b" and "NOT complete" in v["sentence"]
    assert Q.verdict(Q.new_state("timing", nm, B), nm, B)["note"].startswith("results of a timing run")


def test_counts_add():
    a, b = Q.empty_counts(), Q.empty_counts()
    a["pairs"], b["pairs"] = 3, 4
    a["0.003"]["screen_failing"], b["0.003"]["screen_failing"] = 1, 2
    a["delta_all_max"], b["delta_all_max"] = 1e-5, 3e-5
    c = Q.add_counts(a, b)
    assert c["pairs"] == 7 and c["0.003"]["screen_failing"] == 3 and c["delta_all_max"] == 3e-5


def test_json_safe():
    v = Q.json_safe({"a": np.int64(3), "b": np.float32(0.5), "c": float("inf"), "d": np.array([1, 2]),
                     "e": (np.bool_(True), None), 1: object})
    assert v["a"] == 3 and v["b"] == 0.5 and v["c"] == "inf" and v["d"] == [1, 2] and v["e"] == [True, None]
    assert isinstance(v["1"], str)
    json.dumps(v, allow_nan=False)


def main():
    names = sorted(n for n in globals() if n.startswith("test_"))
    for n in names:
        globals()[n]()
        print("ok  %s" % (n,))
    print("ALL %d TESTS PASSED" % (len(names),))


if __name__ == "__main__":
    main()
