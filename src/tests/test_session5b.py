#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_session5b.py -- the self-checks of PART B of session 5 (PLAN_SESION_5.md sections 2-7).  They run on Kaggle in
step 01 of vm/run_session5b.sh, after every self-check of sessions 1-4 (tests/run_all.py --session3 --session4, which
is unchanged and does not list this file):

    python src/tests/test_session5b.py            every test (needs numpy, stim, pymatching, torch, mpmath)
    python src/tests/test_session5b.py --pure     only the tests named test_pure_* (standard library only: the plan's
                                                  numbers, the round-robin of family D' against a brute-force
                                                  reference, the allowance cut, the list and the rotation, the
                                                  readings; they run anywhere in seconds)
    python src/tests/test_session5b.py NAME ...   the named tests

THE REAL FAST NETWORK MAKES NO FORWARD PASS HERE (review round 1, B1: plan section 2 counts every forward pass of my
copy of the Fast network, and section 8 allows no distance but 13, 17 and 21).  IDEA_A_FAST_WEIGHTS (set by the run
script) gives the real weight file: only its structure is checked (4 convolutions, receptive field 9, SHA-256).  The
end-to-end checks at d = 3 and 5 (port check, search, records, resume) run on a seeded RANDOM network of the same
architecture; a random network is not my copy of the Fast network, so nothing of it is counted in any ledger of rule
3 (the ledgers these tests write are temporary files of made-up networks).  The other tests use the small networks
of session 4's tests.
Prints one line per test and a final RESULT line; exit code 0 = all passed.  Nothing from NVIDIA is imported.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s5b_core as K  # noqa: E402  (standard library only)

XZ = ("X", "Z")
_H = {}


def H():
    """The heavy modules, imported on first use (never by the pure tests)."""
    if not _H:
        import search5 as S5            # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
        import numpy as np
        import certify_interval as ci
        import model
        import s3_common as C
        import s5b_rule4 as R
        import s5b_summary as SUM
        import search4 as S4
        import search_multi as sm
        import session5b as DRV
        import test_search4 as T4
        import transfer as tr
        from _util import read_json, write_json
        _H.update(dict(S5=S5, np=np, ci=ci, model=model, C=C, R=R, SUM=SUM, S4=S4, sm=sm, DRV=DRV, T4=T4, tr=tr,
                       read_json=read_json, write_json=write_json))
    return types.SimpleNamespace(**_H)


def _tmp():
    return tempfile.mkdtemp(prefix="ideaA_s5b_test_")


def _cfg5(h, out, bases=XZ, d=5, **kw):
    """A small configuration: the patterns of test_search4 at d = 3, searched at d = 5."""
    cases = [c for c in h.T4._cases(3) if c["basis"] in bases]
    budgets = {"T": dict((b, sum(1 for c in cases if c["basis"] == b)) for b in XZ), "A": {"X": 40, "Z": 40},
               "D": {"X": 40, "Z": 40}, "B": {"X": 24, "Z": 24}}
    budgets.update(kw.pop("budgets", {}))
    base = dict(src_d=3, src_T=3, bases=list(bases), budgets=budgets, prior_base=1000,
                out=os.path.join(out, "search_d%d" % (d,)), ledger_path=os.path.join(out, "ledger.json"),
                passes_path=os.path.join(out, "passes.json"), tag="s5b_fast_d%d" % (d,), check_pins=False, cases=cases,
                batch=16, checkpoint_min=0.0, margin=0.05, a_max_paths=10, a_max_runs=60, b_seeds=4, b_max_steps=6,
                two_path_sample=10, d_check_sample=10, nvidia_min_rows=8, list_limit=5)
    base.update(kw)
    return h.S5.make_config(d, **base)


def _arrays(h, cfg):
    with h.np.load(os.path.join(cfg["out"], "%s_checkpoint.npz" % (cfg["tag"],)), allow_pickle=False) as z:
        return dict((k, z[k].copy()) for k in z.files)


def _keys(z, b):
    return [tuple(int(x) for x in m if x >= 0) for m in z[b + "_members"]]


# ----------------------------------------------------------------------------
# PURE tests (standard library only)
# ----------------------------------------------------------------------------

def test_pure_the_plan_numbers_and_the_ledger_arithmetic():
    assert K.self_consistency()
    assert re.fullmatch(r"[0-9a-f]{64}", K.PLAN5_SHA256)
    assert K.PRIOR_B == 131291 + 1566 == 132857 and K.PLANNED_TOTAL == 363566 and K.NOT_PLANNED == 5143
    assert K.budgets_for(13) == {"T": {"X": 283, "Z": 207}, "A": {"X": 6000, "Z": 6000}, "D": {"X": 30000, "Z": 30000},
                                 "B": {"X": 8755, "Z": 8755}}
    assert K.budgets_for(17)["A"]["X"] == 7000 and K.budgets_for(17)["D"]["Z"] == 33000 and K.budgets_for(17)["B"]["X"] == 9755
    assert K.budgets_for(21)["A"]["Z"] == 8000 and K.budgets_for(21)["B"]["Z"] == 8755
    assert [K.budget_total(K.budgets_for(d)) for d in K.DISTANCES] == [90000, 100000, 100000]
    try:
        K.budgets_for(15)
        raise AssertionError("a distance outside the plan must be refused")
    except ValueError:
        pass
    # seeds: 20261121 + 100 d' + offset, all different
    seeds = dict(((d, w, b), K.seed_of(d, w, b)) for d in K.DISTANCES for w in K.SEED_OFFSETS for b in XZ)
    assert len(set(seeds.values())) == len(seeds)
    assert seeds[(17, "D", "Z")] == 20261121 + 1700 + 21 and seeds[(21, "B", "X")] == 20261121 + 2100 + 10
    assert seeds[(13, "TWO_PATH", "Z")] == 20262462 and seeds[(13, "D_CHECK", "X")] == 20262451
    assert (K.MIN_SIZE, K.MAX_SIZE, K.A_SIZES, K.A_MAX_PATHS, K.A_MAX_RUNS) == (2, 4, (4, 3, 2), 200, 2000)
    assert (K.B_SEEDS, K.B_MAX_STEPS, K.BATCH, K.F64_ALLOWANCE, K.LIST_LIMIT) == (500, 400, 256, 15000, 300)
    assert (K.D_CHECK_SAMPLE, K.TWO_PATH_SAMPLE, K.ROTATION_ORDER, K.ROTATION_CHUNK) == (500, 200, (21, 17, 13), 25)
    assert K.MARGIN_FAST == 0.014380839148401492 and (K.DELTA_NEAR_LIMIT, K.DELTA_ALL_LIMIT) == (1e-3, 1e-2)
    # NVIDIA's rows: 5 per row, basis and p; at least 256 rows; at most 300 x 2 x 2 x 5 = 6,000 per distance
    assert K.nvidia_rows({"X": 1}) == (["X"], 256, 2560) and K.nvidia_rows({"X": 300, "Z": 7}) == (["X", "Z"], 300, 6000)
    assert K.nvidia_rows({"X": 0, "Z": 0}) == ([], 0, 0) and K.nvidia_rows({"Z": 256}) == (["Z"], 256, 2560)
    # the table by use: planned 362,000 for part B; passes beyond a planned use are shown, never hidden
    t = K.by_use_table({"search_screen_d13": 90000, "search_f64_d13": 15000, "r43_passes_d21": 1203, "odd": 4},
                       {"port_check_f64_d17": 600})
    assert t["planned_part_b"] == 362000 and t["counted_this_run"] == 106207 and t["counted_earlier_runs"] == 600
    assert t["beyond_the_plan"] == 3 + 4
    assert K.three_way(1.0, 2.0, 0.5) == "below" and K.three_way(3.0, 2.0, 0.5) == "above"
    assert K.three_way(1.5, 2.0, 0.5) == K.three_way(2.5, 2.0, 0.5) == K.three_way(2.0, 2.0, 0.0) == "equal within delta"


def _brute_round_robin(domains, valid, cand, prior, budget):
    """The reference, written apart from s5b_core.round_robin: turn after turn over explicit tables."""
    n = len(domains)
    pos, dead, seen, out = [0] * n, [False] * n, set(prior), []
    counts = {"dup": 0, "bad": 0, "looked": 0}
    while not all(dead) and len(out) < budget:
        for i in range(n):
            if dead[i]:
                continue
            gave = False
            while pos[i] < len(domains[i]) and not gave:
                pl = domains[i][pos[i]]
                pos[i] += 1
                counts["looked"] += 1
                if not valid[(i, pl)]:
                    counts["bad"] += 1
                elif cand[(i, pl)] in seen:
                    counts["dup"] += 1
                else:
                    seen.add(cand[(i, pl)])
                    out.append((i, pl, cand[(i, pl)]))
                    gave = True
            if not gave:
                dead[i] = True
            if len(out) >= budget:
                break
    return out, counts, dead


def test_pure_round_robin_against_a_brute_force_reference():
    rnd = random.Random(20261121)
    for trial in range(300):
        n = rnd.randint(1, 7)
        domains = [[(rnd.randint(-2, 2), rnd.randint(-3, 3), k) for k in range(rnd.randint(0, 9))] for _ in range(n)]
        valid = dict(((i, pl), rnd.random() < 0.7) for i in range(n) for pl in domains[i])
        cand = dict(((i, pl), (rnd.randint(0, 11), rnd.randint(12, 14))) for i in range(n) for pl in domains[i])
        prior = set((rnd.randint(0, 11), rnd.randint(12, 14)) for _ in range(rnd.randint(0, 4)))
        budget = rnd.choice([0, 1, 2, 3, 5, 8, 10 ** 6])
        want, counts, dead = _brute_round_robin(domains, valid, cand, prior, budget)
        seen = set(prior)

        def try_place(i, pl):
            return (cand[(i, pl)], None) if valid[(i, pl)] else (None, "reason %d" % (pl[2] % 2,))

        def is_dup(c, i, pl):
            if c in seen:
                return True
            seen.add(c)
            return False

        stats = K.new_round_robin_stats(n)
        got = []
        gen = K.round_robin(domains, try_place, is_dup, stats)
        while len(got) < budget:                        # the consumer checks its budget BEFORE it pulls (run_stream)
            item = next(gen, None)
            if item is None:
                break
            got.append(item)
        assert got == want, (trial, got[:5], want[:5])
        assert len(set(c for _i, _pl, c in got)) == len(got) and not (set(c for _i, _pl, c in got) & prior)
        assert stats["placements_given"] == len(got) and stats["placements_looked_at"] == counts["looked"], trial
        assert stats["duplicates_skipped"] == counts["dup"], trial
        assert sum(stats["not_possible_by_reason"].values()) == counts["bad"], trial
        if budget == 10 ** 6:                           # run to the end: every pattern is exhausted and dropped
            assert all(dead) and stats["patterns_exhausted"] == n and all(stats["exhausted"]), trial
            assert stats["placements_looked_at"] == sum(len(d_) for d_ in domains)
        # a cut by the budget leaves the patterns that still have placements covered to the same depth (within one)
        live = [g for g, e in zip(stats["given_per_pattern"], stats["exhausted"]) if not e]
        if budget < 10 ** 6 and len(got) == budget and budget > 0:
            alive_depth = [stats["given_per_pattern"][i] for i in range(n) if not dead[i]]
            assert not alive_depth or max(alive_depth) - min(alive_depth) <= 1, (trial, alive_depth)
        assert K.depth_summary(stats)["patterns"] == n and (not live or K.depth_summary(stats)["given_max_not_exhausted"] == max(live))
    # exhausted patterns are skipped from then on; duplicates and invalid placements are skipped inside the turn
    domains = [["a1", "a2", "a3"], ["b1"], [], ["c1", "c2", "c3", "c4"]]
    cand = {"a1": 1, "a2": 2, "a3": 3, "b1": 1, "c1": 9, "c2": 2, "c3": 4, "c4": 5}
    seen = set()
    st = K.new_round_robin_stats(4)
    got = list(K.round_robin(domains, lambda i, pl: (None, "bad") if pl == "c1" else (cand[pl], None),
                             lambda c, i, pl: (c in seen) or bool(seen.add(c)), st))
    assert [pl for _i, pl, _c in got] == ["a1", "c2", "a3", "c3", "c4"], got
    assert st["duplicates_skipped"] == 2 and st["not_possible_by_reason"] == {"bad": 1} and st["patterns_exhausted"] == 4
    assert st["given_per_pattern"] == [2, 0, 0, 3]


def test_pure_the_priority_inside_a_batch_and_the_allowance_cut():
    sizes = [4, 2, 3, 4, 2, 3, 4, 2]
    hit = [1, 0, 1, 0, 1, 0, 0, 0]
    inm = [1, 1, 0, 1, 0, 0, 0, 0]
    smp = [0, 1, 0, 0, 0, 1, 0, 1]
    order, cause = K.reevaluation_order(sizes, hit, inm, smp)
    # screen hits with fewest faults first (4: 2 faults, 2: 3 faults, 0: 4 faults), then inside the margin in batch
    # order (1, 3), then the sample (5, 7); candidate 6 needs nothing
    assert order == [4, 2, 0, 1, 3, 5, 7], order
    assert [cause[i] for i in order] == [K.CAUSE_SCREEN_HIT] * 3 + [K.CAUSE_IN_MARGIN] * 2 + [K.CAUSE_SAMPLE] * 2
    for left in range(-1, 10):
        do, wait = K.split_by_allowance(order, left)
        assert do + wait == order and len(do) == max(0, min(7, left))
    assert K.split_by_allowance(order, 3) == ([4, 2, 0], [1, 3, 5, 7])       # the cut falls inside the batch
    assert K.reevaluation_order([], [], [], []) == ([], {})
    try:
        K.reevaluation_order([2], [1, 0], [0], [0])
        raise AssertionError("lists of different lengths must be refused")
    except ValueError:
        pass
    rnd = random.Random(5)
    for _ in range(200):
        n = rnd.randint(0, 40)
        sz = [rnd.randint(2, 4) for _i in range(n)]
        a, b, c = ([rnd.random() < q for _i in range(n)] for q in (0.2, 0.3, 0.1))
        order, cause = K.reevaluation_order(sz, a, b, c)
        assert sorted(order) == [i for i in range(n) if a[i] or b[i] or c[i]] and len(set(order)) == len(order)
        rank = {K.CAUSE_SCREEN_HIT: 0, K.CAUSE_IN_MARGIN: 1, K.CAUSE_SAMPLE: 2}
        keys = [(rank[cause[i]], sz[i] if a[i] else 0, i) for i in order]
        assert keys == sorted(keys)


def _h(basis, record, n_faults, family="A"):
    return {"basis": basis, "record": record, "n_faults": n_faults, "family": family}


def test_pure_the_list_and_the_rotation():
    # per basis: fewest faults first, then evaluation order; at most 300; the others are 'beyond the list'
    hx = [_h("X", r, 4 if r % 3 else 3, "T" if r < 10 else "D") for r in range(350)]
    lst = K.first_hits(hx)
    assert len(lst) == 300 and [h["n_faults"] for h in lst] == sorted(h["n_faults"] for h in lst)
    threes = [h["record"] for h in lst if h["n_faults"] == 3]
    assert threes == sorted(threes) == [r for r in range(350) if r % 3 == 0]
    assert [h["record"] for h in lst if h["n_faults"] == 4] == [r for r in range(350) if r % 3][:300 - len(threes)]
    hz = [_h("Z", 5, 4, "A"), _h("Z", 2, 2, "B"), _h("Z", 9, 4, "T")]
    merged, beyond = K.distance_list({"X": hx, "Z": hz})
    assert beyond == {"X": 50, "Z": 0} and len(merged) == 303
    assert merged[0]["basis"] == "Z" and merged[0]["n_faults"] == 2                  # the two-fault hit first
    assert [K.merged_key(h) for h in merged] == sorted(K.merged_key(h) for h in merged)
    four = [h for h in merged if h["n_faults"] == 4]
    # evaluation order inside a weight: family T' (X then Z), A', D', B'
    assert [(h["family"], h["basis"]) for h in four[:8]] == [("T", "X")] * 6 + [("T", "Z"), ("A", "Z")]
    try:
        K.first_hits([_h("X", 1, 4), _h("X", 1, 3)])
        raise AssertionError("a record listed twice must be refused")
    except ValueError:
        pass
    # the rotation: 21, 17, 13, 25 at a time; a distance with fewer left gives what it has and is then skipped
    lists = {21: [_h("X", r, 4) for r in range(60)], 17: [_h("X", r, 4) for r in range(10)],
             13: [_h("Z", r, 4) for r in range(26)]}
    sch = [(d, h["record"]) for d, h in K.rotation_schedule(lists)]
    want = ([(21, r) for r in range(25)] + [(17, r) for r in range(10)] + [(13, r) for r in range(25)]
            + [(21, r) for r in range(25, 50)] + [(13, 25)] + [(21, r) for r in range(50, 60)])
    assert sch == want
    assert K.rotation_schedule({21: [], 17: [], 13: []}) == [] and K.rotation_schedule({}) == []
    only13 = K.rotation_schedule({13: lists[13]})                                    # empty distances are skipped
    assert [d for d, _h_ in only13] == [13] * 26
    assert [d for d, _h_ in K.rotation_schedule({21: lists[17], 17: [], 13: lists[17]})] == [21] * 10 + [13] * 10
    for total in (0, 1, 24, 25, 26, 300, 600):
        s = K.rotation_schedule({21: [_h("X", r, 4) for r in range(total)], 17: [_h("X", r, 3) for r in range(7)]})
        assert len(s) == total + 7 and [h["record"] for d, h in s if d == 21] == list(range(total))
    assert K.hit_id(21, _h("Z", 7, 4)) == "d21:Z:7"


def _dist(searched=True, hits=0, cert=None, cand=1000, ended=True, cut=None, nv=False):
    cert = cert or {}
    return {"searched": searched, "hits": hits, "certified_by_size": dict((k, len(v)) for k, v in cert.items()),
            "certified_p_by_size": cert, "candidates": cand, "search_ended": ended, "cut": cut, "nvidia_ran": nv}


def _applies(rd, d):
    return sorted(s["id"] for s in rd["per_distance"][d] if s["applies"])


def test_pure_the_readings_fixed_in_advance():
    # no hit anywhere: 'none found', a statement about my copy; the sets of d <= 13 were not found again
    rd = K.readings({13: _dist(), 17: _dist(cand=100000), 21: _dist(cut="time limit", ended=False)})
    for d in K.DISTANCES:
        assert _applies(rd, d) == ["no_failing_set_found", "nvidia_never_ran"], (d, _applies(rd, d))
    assert "100000 candidates" in [s for s in rd["per_distance"][17] if s["id"] == "no_failing_set_found"][0]["text"]
    assert "CUT" in [s for s in rd["per_distance"][21] if s["id"] == "no_failing_set_found"][0]["text"]
    assert "not found again at larger distance" in rd["across"][0]["text"]
    assert not any(x["id"] == "literal_condition_caveat" for x in rd["across"])       # searched, no hit: said plainly
    # hits of which none is certified: failing sets of my copy; no sentence about four faults
    rd = K.readings({13: _dist(hits=5, nv=True), 17: _dist(), 21: _dist()})
    assert _applies(rd, 13) == ["hits_without_a_certificate"]
    # certified four-fault sets at 17 and 21: the sentence about every distance from 11 to 21
    c4 = {4: ["0.006"]}
    rd = K.readings({13: _dist(hits=2, cert=c4), 17: _dist(hits=1, cert=c4), 21: _dist(hits=3, cert={4: ["0.003"], 3: ["0.006", "0.003"]})})
    assert _applies(rd, 17) == ["four_faults_keep_sufficing"]
    assert _applies(rd, 21) == ["certified_3_fault_set", "four_faults_keep_sufficing"]
    assert "at p = 0.003" in [s for s in rd["per_distance"][21] if s["id"] == "four_faults_keep_sufficing"][0]["text"]
    assert "at most 4 at every distance tested from 11 to 21" in rd["across"][0]["text"]
    # at some of the distances only: it says at which
    rd = K.readings({13: _dist(), 17: _dist(hits=1, cert=c4), 21: _dist(hits=4)})
    assert rd["across"][0]["distances_with_certified_four_fault_sets"] == [17] and "at d' = 17 (not at d' = 21)" in rd["across"][0]["text"]
    cav = [x for x in rd["across"] if x["id"] == "literal_condition_caveat"]         # review round 1, m3
    assert len(cav) == 1 and cav[0]["distances"] == [21] and "4 hit(s) of my double-precision copy, none certified" in cav[0]["text"]
    rd0 = K.readings({13: _dist(), 17: _dist(hits=2), 21: _dist()})                   # uncertified hits at 17, none at 21
    assert "not found again at larger distance" in rd0["across"][0]["text"]
    assert [x["distances"] for x in rd0["across"] if x["id"] == "literal_condition_caveat"] == [[17]]
    assert _applies(rd, 21) == ["hits_without_a_certificate"]
    # a smaller certified set without a four-fault one: the literal condition is said, and flagged for the coordinator
    rd = K.readings({13: _dist(), 17: _dist(hits=1, cert={3: ["0.006"]}), 21: _dist()})
    assert _applies(rd, 17) == ["certified_3_fault_set"] and any(s["id"] == "literal_condition_caveat" for s in rd["across"])
    # nothing searched at a distance: nothing is said about it
    rd = K.readings({13: _dist(), 17: _dist(searched=False, cand=0), 21: {}})
    assert _applies(rd, 17) == ["nothing_searched"] and _applies(rd, 21) == ["nothing_searched"]
    cav = [x for x in rd["across"] if x["id"] == "literal_condition_caveat"]
    assert len(cav) == 1 and cav[0]["distances"] == [17, 21] and cav[0]["text"].count("was not searched") == 2
    assert len(rd["always"]) == 3 and "logical error rates" in rd["always"][2] and "no control" in rd["always"][0]
    # a search that left no hit file (review round 2, P1): its hits are not known, nothing is said about it
    rd = K.readings({13: _dist(), 17: dict(_dist(), hits_known=False), 21: _dist()})
    assert _applies(rd, 17) == ["nothing_searched"]
    assert "left no hit file" in [s for s in rd["per_distance"][17] if s["id"] == "nothing_searched"][0]["text"]


def test_pure_the_declaration_of_earlier_runs():
    assert K.parse_declaration("# a comment\n\nearlier_runs_of_session5b: 0\n") == 0
    assert K.parse_declaration("earlier_runs_of_session5b:2") == 2
    for bad in ("", "earlier_runs_of_session4: 0", "earlier_runs_of_session5b: -1", "earlier_runs_of_session5b: one",
                "earlier_runs_of_session5b: 0\nearlier_runs_of_session5b: 1", "yes"):
        try:
            K.parse_declaration(bad)
            raise AssertionError("refused expected for %r" % (bad,))
        except ValueError:
            pass


def _read(*parts):
    with open(os.path.join(*parts), "r", encoding="utf-8") as f:
        return f.read()


def test_pure_the_run_script_and_the_dataset_carry_the_plan():
    sh = _read(ROOT, "vm", "run_session5b.sh")
    for name, want in (("SETUP_WINDOW_MIN", 15), ("LIMIT_01", 45), ("LIMIT_NVIDIA", 50), ("LIMIT_R43", 90),
                       ("LIMIT_R44", 20), ("LIMIT_SUMMARY", 10)):
        m = re.search(r"^%s=(\d+)\s*$" % (name,), sh, re.M)
        assert m and int(m.group(1)) == want, name
    assert "13) echo 40 ;; 17) echo 80 ;; 21) echo 130 ;;" in sh                       # the three searches
    assert [v for _n, v in K.STEP_LIMITS_MIN] == [15, 45, 40, 80, 130, 50, 90, 20, 10] and K.SEARCH_LIMIT_MIN == {13: 40, 17: 80, 21: 130}
    assert K.PLAN5_SHA256 not in sh and "plan-pin" in sh                               # ONE constant: read from the code
    assert sh.index("rules_gate.py\" --rules") < sh.index("plan-pin") < sh.index("check-inputs")   # the rules gate first
    assert "MIN_GPU_CAPABILITY_MAJOR=7" in sh and "MIN_GPU_CAPABILITY_MINOR=5" in sh  # rule 1(b): a T4 or newer
    assert sh.index("nvidia-reserve") < sh.index("reference_dump.py\" \\")            # reserved BEFORE the dump
    assert "--no-zero-row" in sh and "--calib-shots 0" in sh and "21) echo 64" in sh and "12bbeb13c5cfc1a064171ac91b07aea61f2eaae8" in sh
    assert sh.index("05d_dump") < sh.index("06_r43") < sh.index("07_r44")              # R4.2, then R4.3, then R4.4
    assert "nv_weight() { case \"$1\" in 21) echo 4 ;; 17) echo 2 ;; *) echo 1 ;; esac; }" in sh      # M2: shares 4 / 2 / 1
    assert "* $(nv_weight \"${D}\") / NV_W" in sh and "NV_LEFT_N" not in sh
    assert "[ \"${LEFT_PC}\" -ge \"${PORT_CHECK_MIN_MIN}\" ] || stop_session 10" in sh                # m1: step 01 keeps its 45
    assert "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05" in sh and "accurate" not in sh.lower().replace("inaccurate", "")
    decl = os.path.join(ROOT, K.DECLARATION_NAME)
    if os.path.isfile(decl):
        assert K.parse_declaration(_read(decl)) >= 0
    plan = os.path.join(ROOT, K.PLAN_NAME)
    if os.path.isfile(plan):
        import hashlib
        with open(plan, "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        assert got == K.PLAN5_SHA256, "PLAN_SESION_5.md of the code dataset is not the pinned text: %s" % (got,)
    else:
        print("INFO PLAN_SESION_5.md is not next to src/ here (it is checked by the run script on Kaggle)")
    meta = os.path.join(os.path.dirname(ROOT), "notebook_s5b", "kernel-metadata.json")
    if os.path.isfile(meta):
        km = json.loads(_read(meta))
        assert km["id"] == "KAGGLE_ACCOUNT/ideaa-session-5b" and km["is_private"] is True and km["enable_gpu"] is True
        assert km["enable_internet"] is True and km["machine_shape"] == "NvidiaTeslaT4"
        assert sorted(km["dataset_sources"]) == ["KAGGLE_ACCOUNT/ideaa-decoder-audit-code", "KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights"]


# ----------------------------------------------------------------------------
# the ledger of rule 3 and its guards
# ----------------------------------------------------------------------------

def test_the_ledger_counts_every_pass_by_use_and_its_guard_refuses_beyond_the_cap():
    h = H()
    out = _tmp()
    try:
        path = os.path.join(out, "ledger.json")
        L = h.S5.Ledger5(path, "w" * 64, prior=K.PRIOR_B)
        # review round 1, M4: the 5,143 passes the plan does not plan cannot be used: 362,000 are allowed to part B
        assert L.allowance() == K.RULE3_CAP - K.NOT_PLANNED - K.PRIOR_B == 362000 == K.planned_part_b()
        assert L.total() == K.PRIOR_B and L.L.allowance() == 367143
        L.count("search_screen_d13", 256)
        L.count("search_f64_d13", 7)
        L.sub("r43_passes_d21").start(1)
        d = h.read_json(path)                                    # on disk before the passes are made
        assert d["evaluations_started"] == 264 and d["by_use"] == {"search_screen_d13": 256, "search_f64_d13": 7, "r43_passes_d21": 1}
        assert d["prior_evaluations"] == 132857 and d["cap"] == 500000 and d[h.S5.LEDGER_RUNS_KEY] == 0
        # the guard: nothing beyond 500,000, and a refused count leaves the file as it was
        for k in (L.allowance() + 1, -1):
            try:
                L.count("search_screen_d21", k)
                raise AssertionError("the guard must refuse %d" % (k,))
            except AssertionError as exc:
                assert "BUDGET GUARD" in str(exc)
        assert h.read_json(path) == d and L.used("search_screen_d21") == 0
        L.count("nvidia_rows_d21", L.allowance())                # exactly to the planned total is allowed
        assert L.allowance() == 0 and L.total() == 494857 == K.S3_FAST_TOTAL + K.PLANNED_TOTAL
        assert L.d["cap"] == 500000 and L.L.allowance() == K.NOT_PLANNED == 5143   # the file's cap stays; 5,143 unused
        try:
            L.count("rule4_reevaluation_d21", 1)
            raise AssertionError("one pass beyond the cap must be refused")
        except AssertionError as exc:
            assert "BUDGET GUARD" in str(exc)
        # every step opens the same file: same weights, cap and prior, else refused
        L2 = h.S5.Ledger5(path, "w" * 64, prior=K.PRIOR_B)
        assert L2.started == L.started and L2.used("search_f64_d13") == 7
        for kw in (dict(weights_sha256="v" * 64, prior=K.PRIOR_B), dict(weights_sha256="w" * 64, prior=K.PRIOR_B + 1)):
            try:
                h.S5.Ledger5(path, **kw)
                raise AssertionError("a ledger of other weights or another prior must be refused")
            except RuntimeError:
                pass
        # a file whose passes by use do not add up is refused
        bad = dict(h.read_json(path))
        bad["by_use"] = {"search_screen_d13": 1}
        h.write_json(path, bad)
        try:
            h.S5.Ledger5(path, "w" * 64, prior=K.PRIOR_B)
            raise AssertionError("an inconsistent ledger must be refused")
        except RuntimeError:
            pass
        rep = h.S5.Ledger5(os.path.join(out, "l2.json"), "w" * 64, prior=K.PRIOR_B, by_use_in_prior={"search_f64_d13": 15000})
        assert rep.used("search_f64_d13") == 15000 and rep.used("search_f64_d13", with_prior=False) == 0
        assert rep.report()["table"]["planned_part_b"] == 362000
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _refused(fn, words):
    h = H()
    try:
        fn()
    except h.C.InputError as exc:
        assert all(w in str(exc) for w in words), (words, str(exc))
        return
    raise AssertionError("a refusal with %r was expected" % (words,))


def test_the_prior_of_rule_3_and_the_guards_across_runs():
    h = H()
    out, pdir = _tmp(), _tmp()
    try:
        cfg = h.S5.make_config(13, out=out, ledger_path=os.path.join(out, "l.json"), passes_path=os.path.join(out, "p.json"),
                               check_pins=False)
        prior, info = h.S5.prior_evaluations5(cfg, h.S5.FAST_SHA256)
        assert prior == 132857 and info["earlier_passes"] == 0
        # the real input, when the code dataset carries it: session 3's ledger gives 131,291
        idir = os.environ.get("IDEA_A_S5B_INPUTS") or os.path.join(ROOT, "session5b_inputs")
        if os.path.isfile(os.path.join(idir, "s3_rule3_ledger_fast.json")):
            base, binfo = h.S5.base_prior(dict(cfg, inputs_dir=idir, check_pins=True))
            assert base == 132857 and binfo["session3_ledger"]["prior_evaluations"] + binfo["session3_ledger"]["evaluations_started"] == 131291
            assert sorted(h.S5.check_inputs(idir)) == sorted(h.S5.INPUT_FILES)
        # an earlier run declared and absent
        _refused(lambda: h.S5.prior_evaluations5(dict(cfg, earlier_runs=1), h.S5.FAST_SHA256), ["declares", "absent"])
        _refused(lambda: h.S5.prior_evaluations5(dict(cfg, earlier_runs=1, prior_dir=pdir), h.S5.FAST_SHA256), ["absent"])
        # a checkpoint without its ledger, whatever the declaration says
        open(os.path.join(pdir, "r43_checkpoint.json"), "w").write("{}")
        _refused(lambda: h.S5.prior_evaluations5(dict(cfg, earlier_runs=0, prior_dir=pdir), h.S5.FAST_SHA256), ["but not its ledger"])
        # the ledger of an earlier run: added to the prior, its uses carried (the allowance of a distance too)
        L = h.S5.Ledger5(os.path.join(pdir, h.S5.LEDGER_NAME), h.S5.FAST_SHA256, prior=132857)
        L.count("search_screen_d13", 5000)
        L.count("search_f64_d13", 700)
        prior, info = h.S5.prior_evaluations5(dict(cfg, earlier_runs=1, prior_dir=pdir), h.S5.FAST_SHA256)
        assert prior == 132857 + 5700 and info["earlier_runs"] == 1 and info["by_use_in_prior"]["search_f64_d13"] == 700
        led, _i = h.S5.open_ledger(dict(cfg, earlier_runs=1, prior_dir=pdir), h.S5.FAST_SHA256)
        assert led.used("search_f64_d13") == 700 and led.d[h.S5.LEDGER_RUNS_KEY] == 1 and led.allowance() == 494857 - 138557
        _refused(lambda: h.S5.prior_evaluations5(dict(cfg, earlier_runs=2, prior_dir=pdir), h.S5.FAST_SHA256), ["counts 1 run", "declares 2"])
        _refused(lambda: h.S5.prior_evaluations5(dict(cfg, earlier_runs=1, prior_dir=pdir), "0" * 64), ["not a part-B ledger"])
        # not declared but present: counted all the same, and said
        prior, info = h.S5.prior_evaluations5(dict(cfg, earlier_runs=0, prior_dir=pdir), h.S5.FAST_SHA256)
        assert prior == 138557 and "counted" in info["note"]
        # a second earlier run: its ledger already counts the first
        L3 = h.S5.Ledger5(os.path.join(out, "third.json"), h.S5.FAST_SHA256, prior=138557, runs_in_prior=1,
                          by_use_in_prior=info["by_use_in_prior"])
        L3.count("search_f64_d13", 10)
        shutil.copyfile(os.path.join(out, "third.json"), os.path.join(pdir, h.S5.LEDGER_NAME))
        prior, info = h.S5.prior_evaluations5(dict(cfg, earlier_runs=2, prior_dir=pdir), h.S5.FAST_SHA256)
        assert prior == 138567 and info["by_use_in_prior"] == {"search_screen_d13": 5000, "search_f64_d13": 710}
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(pdir, ignore_errors=True)


# ----------------------------------------------------------------------------
# the search at a small distance
# ----------------------------------------------------------------------------

def _logging_screen(h, net, log_):
    class Screen(h.T4.ST.TorchScreen):
        def logits(self, x):
            log_.append(("screen", int(len(x))))
            return h.T4.ST.TorchScreen.logits(self, x)

        def launch(self, x):
            raise AssertionError("search5 must not launch a batch asynchronously (strict alternation)")

    return Screen(net, device="cpu")


def _check_records(h, net, cfg, bases, cut=False):
    """The stored records against my copy in double precision, recomputed from the members."""
    z = _arrays(h, cfg)
    np = h.np
    n_all = 0
    for b in bases:
        st = h.T4._state(cfg["d"], b)
        sets = _keys(z, b)
        if not sets:
            continue
        assert len(set(sets)) == len(sets) and all(cfg["min_size"] <= len(k) <= cfg["max_size"] for k in sets), b
        ev = h.S4.my_copy_f64(net, st, sets)
        flags = z[b + "_flags"]
        ree = (flags & h.S5.FLAG_REEVALUATED) > 0
        need = (flags & (h.S5.FLAG_SCREEN_HIT | h.S5.FLAG_SCREEN_IN_MARGIN | h.S5.FLAG_SAMPLE)) > 0
        wait = (flags & h.S5.FLAG_NOT_REEVALUATED) > 0
        assert np.array_equal(ree | wait, need) and not (ree & wait).any(), b       # re-evaluated, or it waited
        assert cut or not wait.any(), b
        assert np.array_equal(z[b + "_sym_w"], ev["dets"].astype(np.int64).sum(axis=1)), b
        assert np.array_equal(z[b + "_obs"], ev["obs"]), b
        assert np.array_equal(z[b + "_pre_L"][ree], ev["pre_L"][ree]), b
        for j, p in enumerate(st.ps):
            assert np.array_equal(z[b + "_base"][:, j], ev["per_p"][h.S4.pk(p)]["base"]), (b, p)
            assert np.array_equal(z[b + "_fin"][ree, j], ev["per_p"][h.S4.pk(p)]["fin"][ree]), (b, p)
        assert np.allclose(z[b + "_margin"][ree], ev["margin"][ree], rtol=0.0, atol=1e-12), b
        assert np.isnan(z[b + "_delta_all"][~ree]).all() and (z[b + "_delta_all"][ree] <= cfg["delta_all_limit"]).all()
        n_all += len(sets)
    return n_all


def test_a_whole_search_at_d5_strict_alternation_records_hits_and_files():
    h = H()
    np = h.np
    net = h.T4._net()
    out = _tmp()
    events = []
    real_f64 = h.S5.model.forward_batched

    def f64(net_, x, mode="f64", **kw):
        events.append(("f64", int(len(x))))
        return real_f64(net_, x, mode=mode, **kw)

    try:
        cfg = _cfg5(h, out, check_rule2=False)        # stop rule 2's own passes are checked in the resume test
        h.S5.model.forward_batched = f64
        try:
            code, s = h.S5.run_search5(net, _logging_screen(h, net, events), cfg)
        finally:
            h.S5.model.forward_batched = real_f64
        assert code in (h.S5.EXIT_OK, h.S5.EXIT_HITS), (code, s.get("error"))
        assert s["finished"] and s["all_families_ended"] and not s["numbers_as_planned"] and s["cut"] is None
        # strict alternation: a batch of at most 16 is screened, then (at most one call) re-evaluated, then the next
        batches = [e for e in events if e[0] == "screen"]
        assert batches and all(n <= cfg["batch"] for _k, n in batches)
        z = _arrays(h, cfg)
        # the EXACT sequence, rebuilt from the stored flags (review round 1): the candidates in evaluation order
        # (family T', A', D', B'; inside a family basis X then Z; inside a basis the record).  Every 'screen' event
        # takes the next candidates, all of one family and basis, and is followed AT ONCE by one double-precision call
        # on exactly those of them that were re-evaluated (by none when none was): batch n + 1 is never screened
        # before batch n is re-evaluated (session 4's overlap screen, screen, f64 fails here)
        seq = [(f, b, bool(z[b + "_flags"][r] & h.S5.FLAG_REEVALUATED))
               for f in K.FAMILIES for b in XZ for r in np.flatnonzero(z[b + "_family"] == h.S4.FAM_CODE[f])]
        pos, i = 0, 0
        while i < len(events):
            kind, n = events[i]
            assert kind == "screen" and pos + n <= len(seq), (i, events[i], pos, len(seq))
            chunk = seq[pos:pos + n]
            assert len(set((f, b) for f, b, _r in chunk)) == 1, (i, chunk[:3])
            k = sum(1 for _f, _b, r in chunk if r)
            pos += n
            i += 1
            if k:
                assert i < len(events) and events[i] == ("f64", k), (i, k, events[i:i + 2])
                i += 1
        assert pos == len(seq) == s["evaluated_total"]
        led = h.read_json(cfg["ledger_path"])
        fams = s["families"]
        n_ree = 0
        for b in XZ:
            fam = [K.FAM_ORDER[h.S4.FAM_NAME[int(c)]] for c in z[b + "_family"]]
            assert fam == sorted(fam), b                                             # T', then A', D', B'
            for f in ("T", "A", "D"):
                assert fams[f][b]["evaluated"] <= cfg["budgets"][f][b], (f, b)
            moved = sum(cfg["budgets"][f][b] - fams[f][b]["evaluated"] for f in ("T", "A", "D"))
            assert fams["B"][b]["budget"] == cfg["budgets"]["B"][b] + moved and fams["B"][b]["evaluated"] <= fams["B"][b]["budget"]
            flags = z[b + "_flags"]
            n_ree += int(((flags & h.S5.FLAG_REEVALUATED) > 0).sum())
            assert not (flags & (h.S5.FLAG_NOT_REEVALUATED | h.S5.FLAG_INCOMPLETE_BATCH)).any()
            assert s["checks"][b]["two_paths"]["passed"] and s["checks"][b]["two_paths"]["seed"] == K.seed_of(5, "TWO_PATH", b)
            if fams["D"][b]["evaluated"]:
                assert s["checks"][b]["family_d_injection"]["passed"]
                assert s["checks"][b]["family_d_injection"]["seed"] == K.seed_of(5, "D_CHECK", b)
            assert fams["A"][b]["seed"] == K.seed_of(5, "A", b) and fams["D"][b]["seed"] == K.seed_of(5, "D", b)
            assert fams["B"][b]["stats"]["seed"] == K.seed_of(5, "B", b)
        assert s["seeds"]["PORT_CHECK"] == {"X": K.seed_of(5, "PORT_CHECK", "X"), "Z": K.seed_of(5, "PORT_CHECK", "Z")}
        # the ledger: every candidate once for its screen, every double-precision pass, nothing else here
        assert led["by_use"].get("search_screen_d5") == s["evaluated_total"] == sum(n for _k, n in batches)
        assert led["by_use"].get("search_f64_d5", 0) == n_ree == sum(n for k, n in events if k == "f64")
        assert led["evaluations_started"] == s["evaluated_total"] + n_ree and led["prior_evaluations"] == 1000
        assert s["passes_counted_apart"] == {} and s["zero_syndrome"].startswith("NOT CHECKED")
        assert _check_records(h, net, cfg, XZ) == s["evaluated_total"]
        # hits (in double precision only), the list, every PyMatching-alone failure with its members
        hits = h.read_json(os.path.join(cfg["out"], cfg["tag"] + "_hits.json"))
        lst = h.read_json(os.path.join(cfg["out"], cfg["tag"] + "_list.json"))
        pmf = h.read_json(os.path.join(cfg["out"], cfg["tag"] + "_pm_fail.json"))
        for b in XZ:
            o = z[b + "_obs"].reshape(-1, 1)
            ree = (z[b + "_flags"] & h.S5.FLAG_REEVALUATED) > 0
            want_hit = np.flatnonzero((((z[b + "_fin"] != o) & (z[b + "_base"] == o)).any(axis=1)) & ree)
            assert [x["record"] for x in hits["hits"][b]] == want_hit.tolist(), b
            want_pm = np.flatnonzero((z[b + "_base"] != o).any(axis=1))
            assert [x["record"] for x in pmf["candidates"][b]] == want_pm.tolist(), b
            assert all(x["members"] == list(_keys(z, b)[x["record"]]) for x in pmf["candidates"][b])
            per = lst["per_basis"][b]
            assert per == K.first_hits(hits["hits"][b], cfg["list_limit"]) and len(per) <= cfg["list_limit"]
            assert lst["hits_beyond_the_list"][b] == len(hits["hits"][b]) - len(per)
        print("INFO d = 5: evaluated %s, re-evaluated %d, hits %s, PyMatching alone fails %s"
              % (s["evaluated_total"], n_ree, hits["per_basis"], pmf["per_basis"]))
        if s["hits_total"]:
            meta = h.read_json(os.path.join(cfg["out"], cfg["tag"] + "_hits_for_nvidia.json"))
            assert meta["model"] == "fast" and meta["distance"] == 5 and meta["n_rows"] >= cfg["nvidia_min_rows"]
            with np.load(os.path.join(cfg["out"], meta["file"]), allow_pickle=False) as nz:
                for b in meta["bases"]:
                    assert nz["dets_" + b].shape[0] == meta["n_rows"] and (nz["dets_" + b].sum(axis=1) > 0).all()
                    assert set(nz["row_record_" + b].tolist()) == set(x["record"] for x in lst["per_basis"][b])
        for name in ("_summary.json", "_SUMMARY.txt", "_flagged.csv", "_family_t.json"):
            assert os.path.isfile(os.path.join(cfg["out"], cfg["tag"] + name)), name
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_family_d_on_the_real_placer_against_a_brute_force_reference():
    h = H()
    np = h.np
    net = h.T4._net(seed=11)
    src, dst = h.T4._frame(3, "X"), h.T4._frame(5, "X")
    placer = h.S4.Placer(src, dst, h.T4._table(5, "X"))
    cases = sorted([c for c in h.T4._cases(3) if c["basis"] == "X"], key=lambda c: c["order"])
    for budget in (7, 2000):
        out = _tmp()
        try:
            cfg = _cfg5(h, out, bases=("X",), budgets={"D": {"X": budget, "Z": 0}, "B": {"X": 0, "Z": 0}})
            code, s = h.S5.run_search5(net, h.T4._screen(net), cfg)
            assert code in (h.S5.EXIT_OK, h.S5.EXIT_HITS), s.get("error")
            z = _arrays(h, cfg)
            keys = _keys(z, "X")
            d_rows = np.flatnonzero(z["X_family"] == h.S4.FAM_CODE["D"])
            prior = set(keys[r] for r in range(len(keys)) if r < (d_rows[0] if len(d_rows) else len(keys)))
            got = [(int(z["X_case_idx"][r]), (int(z["X_place_dt"][r]), int(z["X_place_a"][r]), int(z["X_place_b"][r])), keys[r])
                   for r in d_rows]
            # the reference: the domain enumerated by brute force, sorted, T's own placement removed, permuted with
            # ONE generator pattern after pattern; then turn after turn
            rng = np.random.default_rng(K.seed_of(5, "D", "X"))
            domains, faults_of = [], []
            for c in cases:
                faults = placer.faults(c["members"])
                qs = set()
                for f in faults:
                    qs.update(int(q) for q in f["gate_qubits"])
                    qs.update(int(q) for _a, q in f["paulis"])
                xs, ys = [src.coords[q][0] for q in qs], [src.coords[q][1] for q in qs]
                lex = sorted((dt, a, b) for dt in placer.dt_values(faults) for a in range(-12, 13) for b in range(-12, 13)
                             if (a + b) % 2 == 0 and all(0 <= x + 2 * a <= 10 for x in xs) and all(0 <= y + 2 * b <= 10 for y in ys))
                img = h.tr.image_of_set(src, dst, c["members"])
                a_t, b_t = placer.corner_shift(img["corner_index"])
                assert (0, a_t, b_t) in lex
                lex.remove((0, a_t, b_t))
                assert lex == h.S5.lex_domain(placer, faults, (0, a_t, b_t))[0]
                perm = rng.permutation(len(lex))
                domains.append([lex[int(i)] for i in perm])
                faults_of.append(faults)
            valid, cand = {}, {}
            for i, dom in enumerate(domains):
                for pl in dom:
                    p = placer.place(faults_of[i], pl[1], pl[2], pl[0])
                    valid[(i, pl)] = bool(p["possible"])
                    cand[(i, pl)] = p["members"]
            want, counts, dead = _brute_round_robin(domains, valid, cand, prior, budget)
            assert got == want, (budget, got[:3], want[:3])
            st = s["families"]["D"]["X"]["stats"]
            assert st["placements_given"] == len(want) and st["duplicates_skipped"] == counts["dup"]
            assert sum(st["not_possible_by_reason"].values()) == counts["bad"] and st["placements_looked_at"] == counts["looked"]
            assert st["t_placements_removed"] == len(cases) and st["seed"] == K.seed_of(5, "D", "X")
            assert st["placements_in_the_domains"] == sum(len(d_) for d_ in domains)
            if budget == 2000:
                assert s["families"]["D"]["X"]["end"] == "candidates exhausted" and st["patterns_exhausted"] == len(cases)
                assert len(want) == sum(1 for k in valid if valid[k]) - counts["dup"] and len(want) > 7
            else:
                assert s["families"]["D"]["X"]["end"] == "budget used" and len(want) == 7
                alive = [g for g, dd in zip(st["given_per_pattern"], dead) if not dd]
                assert not alive or max(alive) - min(alive) <= 1, st["given_per_pattern"]      # the same depth
            print("INFO family D' at d = 5, budget %d: %d given, %d duplicates, %d not possible, %d looked at"
                  % (budget, len(want), counts["dup"], counts["bad"], counts["looked"]))
        finally:
            shutil.rmtree(out, ignore_errors=True)


def test_the_allowance_ends_inside_a_batch():
    h = H()
    np = h.np
    net = h.T4._net(seed=2)
    out = _tmp()
    try:
        # a margin so wide that every candidate has a decision inside it: all 16 of the first batch ask for double
        # precision, 7 passes are allowed at this distance
        cfg = _cfg5(h, out, bases=("X",), margin=50.0, f64_allowance=7, budgets={"A": {"X": 60, "Z": 0}})
        code, s = h.S5.run_search5(net, h.T4._screen(net), cfg)
        assert code in (h.S5.EXIT_OK, h.S5.EXIT_HITS), s.get("error")
        z = _arrays(h, cfg)
        flags = z["X_flags"]
        n = len(flags)
        ree = (flags & h.S5.FLAG_REEVALUATED) > 0
        wait = (flags & h.S5.FLAG_NOT_REEVALUATED) > 0
        t_n = s["families"]["T"]["X"]["evaluated"]
        assert n == t_n + 16 or n == 16 or n == t_n, (n, t_n)                       # no batch after the cut
        assert int(ree.sum()) == 7 and int(wait.sum()) == n - 7 and not (ree & wait).any()
        cut_rows = np.flatnonzero((flags & h.S5.FLAG_INCOMPLETE_BATCH) > 0)
        assert len(cut_rows) and wait[cut_rows].any() and not wait[:cut_rows[0]].any()
        # the plan's priority decided which ones were re-evaluated in the batch of the cut
        sizes = [len(k) for k in _keys(z, "X")]
        sub = cut_rows.tolist()
        order, _c = K.reevaluation_order([sizes[r] for r in sub], [bool(flags[r] & h.S5.FLAG_SCREEN_HIT) for r in sub],
                                         [bool(flags[r] & h.S5.FLAG_SCREEN_IN_MARGIN) for r in sub],
                                         [bool(flags[r] & h.S5.FLAG_SAMPLE) for r in sub])
        k = int(ree[cut_rows].sum())
        assert sorted(sub[i] for i in order[:k]) == [r for r in sub if ree[r]]
        # they are not hits; the search of the distance ended (cut, counted, said); the ledger holds exactly 7
        hits = h.read_json(os.path.join(cfg["out"], cfg["tag"] + "_hits.json"))
        assert all(ree[x["record"]] for x in hits["hits"]["X"])
        assert s["finished"] and s["allowance_ended"] == h.S5.ALLOWANCE_STOP and s["allowance_cut"] and s["cut"]
        assert not s["all_families_ended"] and s["f64_allowance"]["left"] == 0
        sr = s["screen_report"]["screened_not_reevaluated"]
        assert sr["total"] == n - 7 and sum(sr["by_cause"].values()) == n - 7
        assert s["bases"]["X"]["in_completed_batches"] == n - len(cut_rows)
        led = h.read_json(cfg["ledger_path"])
        assert led["by_use"]["search_f64_d5"] == 7 and led["by_use"]["search_screen_d5"] == n
        assert _check_records(h, net, cfg, ("X",), cut=True) == n
        # a later start screens nothing more at this distance
        code2, s2 = h.S5.run_search5(net, h.T4._screen(net), cfg)
        assert s2["evaluated_total"] == n and h.read_json(cfg["ledger_path"])["by_use"] == led["by_use"]
        assert s2["resume"] == "local checkpoint" and s2["allowance_ended"] == h.S5.ALLOWANCE_STOP
        # (review round 1) the allowance ends EXACTLY at the end of a batch: nobody waits, no batch is marked, and no
        # further batch is screened at this distance
        out2 = _tmp()
        try:
            cfg2 = _cfg5(h, out2, bases=("X",), margin=50.0, f64_allowance=t_n + 16, budgets={"A": {"X": 60, "Z": 0}})
            code, se = h.S5.run_search5(net, h.T4._screen(net), cfg2)
            f2 = _arrays(h, cfg2)["X_flags"]
            assert code in (h.S5.EXIT_OK, h.S5.EXIT_HITS) and len(f2) == t_n + 16, (code, len(f2), se.get("error"))
            assert ((f2 & h.S5.FLAG_REEVALUATED) > 0).all()
            assert not (f2 & (h.S5.FLAG_NOT_REEVALUATED | h.S5.FLAG_INCOMPLETE_BATCH)).any()
            assert se["allowance_ended"] == h.S5.ALLOWANCE_STOP and se["finished"] and not se["all_families_ended"]
            assert se["screen_report"]["screened_not_reevaluated"]["total"] == 0 and se["f64_allowance"]["left"] == 0
            assert se["bases"]["X"]["in_completed_batches"] == t_n + 16
        finally:
            shutil.rmtree(out2, ignore_errors=True)
        # (review round 1) the total that may be counted (M4) is reached INSIDE a batch: room for the T' batch (screen
        # and double precision), 16 screens and 5 double-precision passes; 11 candidates wait, by cause
        out3 = _tmp()
        try:
            room = 2 * t_n + 16 + 5
            cfg3 = _cfg5(h, out3, bases=("X",), margin=50.0, prior_base=K.RULE3_CAP - K.NOT_PLANNED - room,
                         budgets={"A": {"X": 60, "Z": 0}})
            code, sc = h.S5.run_search5(net, h.T4._screen(net), cfg3)
            f3 = _arrays(h, cfg3)["X_flags"]
            assert code in (h.S5.EXIT_OK, h.S5.EXIT_HITS) and len(f3) == t_n + 16, (code, len(f3), sc.get("error"))
            assert int(((f3 & h.S5.FLAG_REEVALUATED) > 0).sum()) == t_n + 5
            assert int(((f3 & h.S5.FLAG_NOT_REEVALUATED) > 0).sum()) == 11
            assert sc["allowance_ended"] == h.S5.CAP_STOP and sc["cap_reached"] and sc["finished"]
            assert sum(sc["screen_report"]["screened_not_reevaluated"]["by_cause"].values()) == 11
            l3 = h.read_json(cfg3["ledger_path"])
            assert l3["prior_evaluations"] + l3["evaluations_started"] == K.RULE3_CAP - K.NOT_PLANNED and l3["cap"] == K.RULE3_CAP
            code, sc2 = h.S5.run_search5(net, h.T4._screen(net), cfg3)                 # a further start counts nothing
            assert sc2["evaluated_total"] == t_n + 16 and h.read_json(cfg3["ledger_path"])["by_use"] == l3["by_use"]
        finally:
            shutil.rmtree(out3, ignore_errors=True)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_exact_resume_from_a_checkpoint():
    h = H()
    np = h.np
    net = h.T4._net(seed=3)
    o1, o2 = _tmp(), _tmp()
    try:
        code1, s1 = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o1, bases=("X",)))
        assert s1["finished"] and s1["all_families_ended"], s1.get("error")
        # stop rule 2 at the start of the distance: my copy and the port, one pass each per basis, counted APART
        assert s1["passes_counted_apart"] == {"rule2_zero_syndrome_f64_d5": 1, "rule2_zero_syndrome_port_d5": 1}
        assert not s1["rule2_violated"] and s1["zero_syndrome"]["X"]["my_copy_f64"]["n_decisions_on"] == 0
        assert "rule2" not in json.dumps(h.read_json(os.path.join(o1, "ledger.json"))["by_use"])
        tot = s1["evaluated_total"]
        n_t, n_a, n_d = (s1["families"][f]["X"]["evaluated"] for f in ("T", "A", "D"))
        assert n_d >= 2 and tot > n_t + n_a + n_d, (n_t, n_a, n_d, tot)
        in_d = n_t + n_a + max(1, n_d // 2)
        # the stops, as numbers of candidates evaluated so far: twice inside A', INSIDE D' (review round 1: the replay of
        # the round-robin after a resume), inside B'
        done = 0
        for target in sorted(set([5, min(28, n_t + n_a - 1), in_d, tot - 3])):
            if target <= done or target >= tot:
                continue
            code, s = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o2, bases=("X",), stop_after=target - done))
            assert code in (h.S5.EXIT_NOT_FINISHED, h.S5.EXIT_HITS) and str(s["stop_reason"]).startswith("debug stop"), (
                code, s["stop_reason"], s.get("error"))
            done = target
            assert s["evaluated_total"] == done and s["time_cut"] is None, (s["evaluated_total"], done)
            if target == in_d:
                meta = json.loads(str(_arrays(h, _cfg5(h, o2, bases=("X",)))["meta_json"]))
                assert meta["families"]["D"]["X"]["done"] is False and s["families"]["D"]["X"]["evaluated"] == max(1, n_d // 2)
                assert s["families"]["D"]["X"]["stats"]["depth"]["patterns"] == 3          # m2: kept when D' is cut
        assert done >= in_d, "no stop fell inside family D'"
        cfg2 = _cfg5(h, o2, bases=("X",))
        code2, s2 = h.S5.run_search5(net, h.T4._screen(net), cfg2)
        assert s2["finished"] and code2 == code1 and s2["evaluated_total"] == tot and s2["resume"] == "local checkpoint"
        z1, z2 = _arrays(h, _cfg5(h, o1, bases=("X",))), _arrays(h, cfg2)
        for key in z1:
            if key == "meta_json":
                continue
            if z1[key].dtype.kind == "f":
                assert np.allclose(z1[key], z2[key], rtol=1e-6, atol=1e-7, equal_nan=True), key
            else:
                assert np.array_equal(z1[key], z2[key]), key
        l1, l2 = h.read_json(os.path.join(o1, "ledger.json")), h.read_json(os.path.join(o2, "ledger.json"))
        assert l1["by_use"] == l2["by_use"] and l2["by_use"]["search_screen_d5"] == tot      # none lost, none twice

        def plain(fams):
            res = {}
            for f, per in fams.items():
                for b, v in per.items():
                    st_ = dict((k, x) for k, x in (v.get("stats") or {}).items() if "seconds" not in k)
                    res[f + b] = (v["evaluated"], v["end"], json.dumps(st_, sort_keys=True, default=str))
            return res

        assert plain(s1["families"]) == plain(s2["families"])
        # a checkpoint of other arguments is refused; one of a run that stopped with exit 15 is never resumed
        code3, s3 = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o2, bases=("X",), b_max_steps=7))
        assert code3 == h.S5.EXIT_USAGE and "other code, weights or arguments" in s3["error"]
    finally:
        shutil.rmtree(o1, ignore_errors=True)
        shutil.rmtree(o2, ignore_errors=True)


def test_a_travelled_checkpoint_is_adopted_and_an_older_ledger_is_refused():
    """Review round 1: Search5.open with the checkpoint of an earlier run that travelled in session5b_prior/."""
    h = H()
    np = h.np
    net = h.T4._net(seed=3)
    o_ref, o1, o2, o3, pdir = _tmp(), _tmp(), _tmp(), _tmp(), _tmp()
    try:
        code_ref, sref = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o_ref, bases=("X",)))
        assert sref["finished"], sref.get("error")
        tot = sref["evaluated_total"]
        c1 = _cfg5(h, o1, bases=("X",), stop_after=tot // 2)
        code, s1 = h.S5.run_search5(net, h.T4._screen(net), c1)
        assert not s1["finished"] and s1["evaluated_total"] == tot // 2
        l1 = h.read_json(c1["ledger_path"])
        ck = os.path.join(c1["out"], c1["tag"] + "_checkpoint.npz")
        shutil.copyfile(c1["ledger_path"], os.path.join(pdir, h.S5.LEDGER_NAME))
        shutil.copyfile(ck, os.path.join(pdir, os.path.basename(ck)))
        c2 = _cfg5(h, o2, bases=("X",), prior_dir=pdir, earlier_runs=1)
        code2, s2 = h.S5.run_search5(net, h.T4._screen(net), c2)
        assert code2 == code_ref and s2["finished"] and s2["evaluated_total"] == tot, s2.get("error")
        assert str(s2["resume"]).startswith("the earlier run's checkpoint"), s2["resume"]
        l2 = h.read_json(c2["ledger_path"])
        assert l2["prior_evaluations"] == 1000 + l1["evaluations_started"] and l2[h.S5.LEDGER_RUNS_KEY] == 1
        assert l2["by_use_in_prior"] == l1["by_use"]
        assert l1["by_use"]["search_screen_d5"] + l2["by_use"]["search_screen_d5"] == tot       # none lost, none twice
        z_ref, z2 = _arrays(h, _cfg5(h, o_ref, bases=("X",))), _arrays(h, c2)
        for key in z_ref:
            if key == "meta_json":
                continue
            if z_ref[key].dtype.kind == "f":
                assert np.allclose(z_ref[key], z2[key], rtol=1e-6, atol=1e-7, equal_nan=True), key
            else:
                assert np.array_equal(z_ref[key], z2[key]), key
        # the same files without the declaration: counted all the same; with a wrong declaration: refused
        code, s = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o3, bases=("X",), prior_dir=pdir, earlier_runs=2))
        assert code == h.S5.EXIT_USAGE and "declares 2" in s["error"]
        # an OLDER ledger travelling with the checkpoint: that run's passes would be counted nowhere
        old = dict(l1)
        old["by_use"], old["evaluations_started"] = {"search_screen_d5": 1}, 1
        h.write_json(os.path.join(pdir, h.S5.LEDGER_NAME), old)
        code, s = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o3, bases=("X",), prior_dir=pdir, earlier_runs=1))
        assert code == h.S5.EXIT_USAGE and "older ledger" in s["error"], s.get("error")
    finally:
        for o in (o_ref, o1, o2, o3, pdir):
            shutil.rmtree(o, ignore_errors=True)


def test_a_search_cut_by_its_time_limit_is_not_continued_but_a_signal_is():
    """Review round 1, M3: plan section 6 ('cut, counted and said') and section 5 (one further run, 'with no new
    candidate').  A stop by the search's own time limit is kept in the checkpoint and a later start screens nothing
    more at that distance; a signal (or a kill) stays resumable (section 7)."""
    h = H()
    net = h.T4._net(seed=3)
    out, out2 = _tmp(), _tmp()

    def screen(action):
        class Third(h.T4.ST.TorchScreen):
            def logits(self, x):
                self.n_calls = getattr(self, "n_calls", 0) + 1
                if self.n_calls == 3:
                    action()
                return h.T4.ST.TorchScreen.logits(self, x)

        return Third(net, device="cpu")

    try:
        cfg = _cfg5(h, out, bases=("X",), check_rule2=False)

        def late():
            cfg["time_limit_min"] = 1e-9                # from the third batch on, the search's time limit is passed

        code, s = h.S5.run_search5(net, screen(late), cfg)
        n1 = s["evaluated_total"]
        assert code in (h.S5.EXIT_NOT_FINISHED, h.S5.EXIT_HITS) and not s["finished"] and n1 > 0, (code, s.get("error"))
        assert str(s["stop_reason"]).startswith("time limit") and s["time_cut"] == s["stop_reason"]
        led1 = h.read_json(cfg["ledger_path"])
        cfg_b = _cfg5(h, out, bases=("X",), check_rule2=False)          # a later start, with no time limit at all
        code, s2 = h.S5.run_search5(net, h.T4._screen(net), cfg_b)
        assert s2["resume"] == "local checkpoint" and s2["evaluated_total"] == n1 and s2["time_cut"] == s["time_cut"]
        assert code in (h.S5.EXIT_NOT_FINISHED, h.S5.EXIT_HITS) and not s2["finished"]
        assert h.read_json(cfg["ledger_path"])["by_use"] == led1["by_use"]                    # no new candidate
        # a signal is not such a cut
        cfg2 = _cfg5(h, out2, bases=("X",), check_rule2=False)

        def sigterm():
            h.S4._STOP["signal"] = 15

        try:
            code, s3 = h.S5.run_search5(net, screen(sigterm), cfg2)
        finally:
            h.S4._STOP["signal"] = None
        assert str(s3["stop_reason"]).startswith("signal") and s3["time_cut"] is None and not s3["finished"]
        code, s4 = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, out2, bases=("X",), check_rule2=False))
        assert s4["finished"] and s4["all_families_ended"] and s4["evaluated_total"] > s3["evaluated_total"] > 0
        assert s4["time_cut"] is None and s4["resume"] == "local checkpoint"
    finally:
        h.S4._STOP["signal"] = None
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out2, ignore_errors=True)



def test_a_screen_that_disagrees_stops_with_exit_15_and_rule_2_stops_first():
    h = H()
    np = h.np
    net = h.T4._net(seed=4)

    class Shifted(h.T4.ST.TorchScreen):
        def logits(self, x):
            return h.T4.ST.TorchScreen.logits(self, x) + np.float32(0.5)

    class NaN(h.T4.ST.TorchScreen):
        def logits(self, x):
            lg = h.T4.ST.TorchScreen.logits(self, x)
            lg[0, 0, 0, 0, 0] = np.nan
            return lg

    for cls in (Shifted, NaN):
        out = _tmp()
        try:
            cfg = _cfg5(h, out, bases=("X",), check_rule2=False, sample_denominator=1)      # every candidate re-evaluated
            code, s = h.S5.run_search5(net, cls(net, device="cpu"), cfg)
            assert code == h.S5.EXIT_SCREEN_DISAGREES and s["error"] == h.S5.SCREEN_STOP, (cls.__name__, code, s.get("error"))
            assert os.path.isfile(os.path.join(cfg["out"], cfg["tag"] + "_SCREEN_DISAGREES.json"))
            code2, s2 = h.S5.run_search5(net, h.T4._screen(net), cfg)
            assert code2 == h.S5.EXIT_USAGE and "never resumed" in s2["error"]
            assert h.read_json(cfg["ledger_path"])["evaluations_started"] > 0               # what was counted stays counted
        finally:
            shutil.rmtree(out, ignore_errors=True)
    out = _tmp()
    try:
        W1 = np.zeros((1, 4, 3, 3, 3))
        W2 = np.zeros((4, 1, 3, 3, 3))
        firing = h.model.Net.from_arrays([(W1, np.zeros(1)), (W2, np.array([0.5, -1.0, -1.0, -1.0]))])
        cfg = _cfg5(h, out, bases=("X",))
        code, s = h.S5.run_search5(firing, h.T4._screen(firing), cfg)
        assert code == h.S5.EXIT_RULE2 and s["rule2_violated"] and h.read_json(cfg["ledger_path"])["evaluations_started"] == 0
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_port_check_of_one_distance():
    h = H()
    net = h.T4._net(seed=6)
    out = _tmp()
    try:
        cfg = _cfg5(h, out)
        led = h.S5.Ledger5(cfg["ledger_path"], net.sha256, prior=1000)
        states = dict((b, h.T4._state(5, b)) for b in XZ)
        dets, kinds = h.S5.port_check_inputs5(states["X"], K.seed_of(5, "PORT_CHECK", "X"))
        assert len(kinds) == K.PORT_CHECK_INPUTS == 300 and kinds[-1] == "zero syndrome" and not dets[-1].any()
        assert kinds.count("shot p=0.006") == 100 and kinds.count("shot p=0.003") == 100
        assert sorted(set(k for k in kinds if k.startswith("set"))) == ["set of 2", "set of 3", "set of 4"]
        assert sum(1 for k in kinds if k.startswith("set")) == 99
        d2, _k2 = h.S5.port_check_inputs5(states["X"], K.seed_of(5, "PORT_CHECK", "X"))
        assert h.np.array_equal(dets, d2)                                           # the seed decides the inputs
        rep = h.S5.port_check5(net, h.T4._screen(net), 5, led, states=states, cfg=cfg, out_path=os.path.join(out, "pc.json"))
        assert rep["passed"] and all(rep["bases"][b]["inputs"] == 300 and rep["bases"][b]["seed"] == K.seed_of(5, "PORT_CHECK", b)
                                     for b in XZ)
        assert led.d["by_use"] == {"port_check_screen_d5": 600, "port_check_f64_d5": 600}       # 300 x 2 bases, each
        bad = type("S", (h.T4.ST.TorchScreen,), {"logits": lambda self, x: h.T4.ST.TorchScreen.logits(self, x) + h.np.float32(0.02)})
        rep2 = h.S5.port_check5(net, bad(net, device="cpu"), 5, led, states=states, cfg=cfg)
        assert not rep2["passed"] and rep2["bases"]["X"]["inputs_violating_a_limit"] > 0
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _random_net(h, shapes=(4, 128, 128, 128, 4), seed=20261121, first_std=0.8, gain=1.8, bias=-0.6):
    """A seeded RANDOM network with the architecture of the Fast model (convolutions 3x3x3, channels `shapes`),
    weights representable in fp16.  It is NOT my copy of the Fast network: nothing it computes is a pass of rule 3.
    The first layer reads only the two syndrome channels and the hidden biases are 0, so the zero syndrome gives the
    output bias (< 0) in every voxel: stop rule 2 holds for it by construction."""
    np = h.np
    rng = np.random.default_rng(int(seed))
    pairs = []
    n = len(shapes) - 1
    for i in range(n):
        cin, cout = int(shapes[i]), int(shapes[i + 1])
        std = float(first_std) if i == 0 else float(gain) / np.sqrt(27.0 * cin)
        W = h.T4._f16(rng.normal(0.0, std, size=(cout, cin, 3, 3, 3)))
        if i == 0:
            W[:, 2:] = 0.0
        b = np.zeros(cout) if i < n - 1 else h.T4._f16(np.full(cout, float(bias)))
        pairs.append((W, b))
    net = h.model.Net.from_arrays(pairs)
    assert net.is_fp16_exact() and len(net.layers) == n and net.receptive_field == 1 + 2 * n
    return net


def test_end_to_end_on_a_random_network_of_the_fast_architecture():
    """Review round 1, B1.  The real Fast weight file: its structure only, NO forward pass (the first pass of the real
    network is the counted port check at d' = 13).  Then the port check at d = 3 and 5, a search at d = 5, its records
    and a resume with a stop inside D', all on a seeded random network of the same architecture.  A random network is
    not my copy of the Fast network: nothing here is counted in the ledger of rule 3 (the ledger below is a temporary
    file under a made-up prior)."""
    h = H()
    np = h.np
    shapes = (4, 128, 128, 128, 4)
    path = os.environ.get("IDEA_A_FAST_WEIGHTS")
    if path and os.path.isfile(path):
        real = h.model.load_net(path, require_release_shape=True, expect_sha256=h.S5.FAST_SHA256)
        assert len(real.layers) == 4 and real.receptive_field == 9 and real.sha256 == h.S5.FAST_SHA256
        assert (real.in_channels, real.out_channels) == (4, 4) and all(l.W.shape[2:] == (3, 3, 3) for l in real.layers)
        scr_real = h.T4.ST.TorchScreen(real, device="auto")
        assert scr_real.n_layers == 4 and scr_real.calls == 0 and scr_real.shots == 0      # built, never run
        shapes = tuple([real.layers[0].in_ch] + [l.out_ch for l in real.layers])
        print("INFO the real Fast weight file: 4 convolutions, channels %r, receptive field 9, SHA-256 as pinned; no "
              "forward pass was made" % (shapes,))
        del real, scr_real
    else:
        print("INFO the real Fast weight file is not given (IDEA_A_FAST_WEIGHTS): its structure is checked in step 00")
    net = _random_net(h, shapes)
    out, o2 = _tmp(), _tmp()
    try:
        led = h.S5.Ledger5(os.path.join(out, "ledger.json"), net.sha256, prior=1000)
        scr = h.T4.ST.TorchScreen(net, device="auto")
        for d in (3, 5):
            cfg = h.S5.make_config(d, out=out, ledger_path=led.path, passes_path=os.path.join(out, "p.json"), check_pins=False)
            rep = h.S5.port_check5(net, scr, d, led, states=dict((b, h.T4._state(d, b)) for b in XZ), cfg=cfg)
            assert rep["passed"] and rep["margin"] == K.MARGIN_FAST, rep["bases"]          # the plan's limits and margin
            for b in XZ:
                assert rep["bases"][b]["inputs"] == 300
                assert rep["bases"][b]["zero_syndrome_decisions_on"] == {"screen": 0, "my_copy_f64": 0}
                print("INFO random network of the Fast architecture, d = %d basis %s: Delta_near %s, Delta_all %s; inputs "
                      "with a decision inside the margin %s" % (d, b, rep["bases"][b]["delta_near"]["largest"],
                                                               rep["bases"][b]["delta_all"]["largest"],
                                                               rep["bases"][b]["inputs_with_a_screen_decision_inside_the_margin"]))
        assert led.started == 2 * 2 * 600
        kw = dict(margin=K.MARGIN_FAST, bases=("X",),
                  budgets={"A": {"X": 48, "Z": 0}, "D": {"X": 48, "Z": 0}, "B": {"X": 16, "Z": 0}})
        cfg1 = _cfg5(h, out, **kw)
        code1, s1 = h.S5.run_search5(net, h.T4._screen(net), cfg1)
        assert code1 in (h.S5.EXIT_OK, h.S5.EXIT_HITS), (code1, s1.get("error"))
        assert s1["finished"] and s1["all_families_ended"] and not s1["rule2_violated"]
        tot = s1["evaluated_total"]
        assert _check_records(h, net, cfg1, ("X",)) == tot
        z1 = _arrays(h, cfg1)
        print("INFO random network, the search at d = 5 (basis X): evaluated %s, HITS %s, PyMatching alone fails %s, "
              "re-evaluated %s, candidates with a decision equal to 1: %d, Delta_all largest %s (the checks that need "
              "hits use constructed records: they do not depend on this number)"
              % (tot, s1["hits_total"], s1["bases"]["X"]["pymatching_alone_fails_any_p"],
                 s1["screen_report"]["total"].get("reevaluated"), int((z1["X_n_dec_on"] > 0).sum()),
                 s1["screen_report"]["delta_all"]["largest"]))
        # resume: one stop inside D', then to the end; the records are those of the uninterrupted search
        n_t, n_a, n_d = (s1["families"][f]["X"]["evaluated"] for f in ("T", "A", "D"))
        assert n_d >= 2, (n_t, n_a, n_d)
        code, s = h.S5.run_search5(net, h.T4._screen(net), _cfg5(h, o2, stop_after=n_t + n_a + n_d // 2, **kw))
        assert str(s["stop_reason"]).startswith("debug stop") and s["families"]["D"]["X"]["evaluated"] == n_d // 2
        cfg2 = _cfg5(h, o2, **kw)
        code2, s2 = h.S5.run_search5(net, h.T4._screen(net), cfg2)
        assert code2 == code1 and s2["finished"] and s2["evaluated_total"] == tot and s2["resume"] == "local checkpoint"
        z2 = _arrays(h, cfg2)
        for key in z1:
            if key == "meta_json":
                continue
            if z1[key].dtype.kind == "f":
                assert np.allclose(z1[key], z2[key], rtol=1e-5, atol=1e-6, equal_nan=True), key
            else:
                assert np.array_equal(z1[key], z2[key]), key
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(o2, ignore_errors=True)


# ----------------------------------------------------------------------------
# rule 4 on a small list, with A2 inside R4.4
# ----------------------------------------------------------------------------

def _fake_list(h, cfg, per_basis=3, with_d=True):
    """Stored candidates presented as hits of the list (the certificates work on any set; their verdicts are not
    asserted here), written as the search writes its list file."""
    z = _arrays(h, cfg)
    per = {}
    for b in XZ:
        keys = _keys(z, b)
        fam = [h.S4.FAM_NAME[int(c)] for c in z[b + "_family"]]
        ids = [c["id"] for c in sorted([c for c in h.T4._cases(3) if c["basis"] == b], key=lambda c: c["order"])]
        rows = ([r for r in range(len(keys)) if fam[r] != "D"][:per_basis - (1 if with_d else 0)]
                + ([r for r in range(len(keys)) if fam[r] == "D"][:1] if with_d else []))
        per[b] = []
        for r in rows:
            item = {"distance": cfg["d"], "basis": b, "record": int(r), "family": fam[r], "members": list(keys[r]),
                    "n_faults": len(keys[r]), "symptom_weight": int(z[b + "_sym_w"][r]), "obs": int(z[b + "_obs"][r]),
                    "pre_L": int(z[b + "_pre_L"][r]), "residual_weight": int(z[b + "_res_w"][r]),
                    "margin_f64": float(z[b + "_margin"][r]), "per_p": {}}
            if fam[r] in ("T", "D"):
                item["case"] = ids[int(z[b + "_case_idx"][r])]
                item["placement"] = {"a": int(z[b + "_place_a"][r]), "b": int(z[b + "_place_b"][r]),
                                     "dt": int(z[b + "_place_dt"][r])}
            per[b].append(item)
        per[b] = K.first_hits(per[b])
    h.write_json(os.path.join(cfg["out"], cfg["tag"] + "_list.json"), {"distance": cfg["d"], "per_basis": per,
                                                                      "hits_beyond_the_list": {"X": 0, "Z": 0}})
    return per


class _TripClock(object):
    """A clock for R4.3 that raises s3_common.Stop(kind='memory') INSIDE the certificate of hit number trip_at, as
    session4.MemoryGuardClock does when the process's memory passes its limit."""
    limit = 0.0

    def __init__(self, C, trip_at):
        self.C, self.trip_at, self.hits, self.tripped = C, int(trip_at), 0, False

    def check_signal(self):
        self.hits += 1                       # run_r43 calls it once per hit, before its checks and its certificate

    def check(self):                         # called inside a certificate, between batches of library calls
        if self.hits == self.trip_at and not self.tripped:
            self.tripped = True
            raise self.C.Stop("the test's memory guard", kind="memory")

    def remaining_min(self):
        return float("inf")

    def minutes(self):
        return 0.0


class _FixedClock(object):
    """A clock that always has `left` minutes left of a limit."""

    def __init__(self, left, limit=20.0):
        self.left, self.limit = float(left), float(limit)

    def check(self):
        pass

    def check_signal(self):
        pass

    def remaining_min(self):
        return self.left

    def minutes(self):
        return self.limit - self.left


def test_rule_4_on_a_small_list_with_a2_after_the_certificates():
    h = H()
    net = h.T4._net(seed=8)
    h.ci.register("s5b_test", net)
    out = _tmp()
    try:
        cfg = _cfg5(h, out)
        code, s = h.S5.run_search5(net, h.T4._screen(net), cfg)
        assert s["finished"], s.get("error")
        per = _fake_list(h, cfg)
        lists, searches = h.R.load_lists(out, distances=(5,))
        n = len(lists[5])
        ids = [K.hit_id(5, x) for x in lists[5]]
        assert n == sum(len(v) for v in per.values()) >= 3 and searches[5]["distance"] == 5
        cov2, _covd = h.R.coverage(lists, searches)
        led = h.S5.Ledger5(cfg["ledger_path"], net.sha256, prior=1000)
        passes = h.S4.PassCounter(cfg["passes_path"])
        kw = dict(model_key="s5b_test", rotation_order=(5,), d_cases=h.T4._cases(3), src_d=3, src_T=3, check_pins=True)
        ckpt = os.path.join(out, h.R.RULE4_DIR, h.R.R43_CKPT)
        tripped = False
        if h.C.r43_backend() is not None:
            # (review round 1) the memory guard stops the process INSIDE the second certificate; the step is started
            # again: the first certificate is not made twice, the one that was cut is made again from its start, and
            # its first re-evaluation and its partial interval pass stay counted
            trip = _TripClock(h.C, 2)
            code, r1 = h.R.run_r43(out, net, lists, searches, led, passes, clock=trip, **kw)
            assert trip.tripped and code == h.R.EXIT_NOT_FINISHED and not r1["step_ended"], (trip.hits, code, r1["cut"])
            assert str(r1["cut"]).startswith("stopped by a memory"), r1["cut"]
            assert r1["certified"] + r1["failed"] == 1 and r1["not_reached"] == n - 1
            assert h.read_json(os.path.join(out, h.R.RULE4_DIR, h.R.R43_FILE))["cut"] == r1["cut"]
            assert led.used("rule4_reevaluation_d5") == 2 and led.used("r43_passes_d5") == 3
            first = h.read_json(ckpt)["items"]["r43:" + ids[0]]
            tripped = True
        else:
            print("INFO no rigorous library for R4.3 here: the stop inside a certificate cannot be exercised")
        code, res = h.R.run_r43(out, net, lists, searches, led, passes, **kw)
        assert code == 0 and res["step_ended"] and res["n_hits"] == n and [e["id"] for e in res["items"]] == ids
        extra = 1 if tripped else 0
        assert led.used("rule4_reevaluation_d5") == n + extra            # ONE re-evaluation per hit (+ the one cut)
        if h.C.r43_backend() is not None:
            assert led.used("r43_passes_d5") == 2 * n + extra and res["not_decided"] == 0
        if tripped:
            assert (json.dumps(h.read_json(ckpt)["items"]["r43:" + ids[0]], sort_keys=True)
                    == json.dumps(first, sort_keys=True)), "the first certificate was made twice"
        assert res["checks_on_every_hit"]["two_path_checked_in_this_step"] >= n - len(cov2 & set(ids))
        assert all(e["two_path"] in ("this step", "the search's check") for e in res["items"])
        assert all((e["d_injection"] is None) == (e["family"] != "D") for e in res["items"])
        assert any(e["d_injection"] == "this step" for e in res["items"]) or not any(e["family"] == "D" for e in res["items"])
        # a further start makes nothing again
        before = dict(led.d["by_use"])
        code, res2 = h.R.run_r43(out, net, lists, searches, led, passes, **kw)
        assert dict(led.d["by_use"]) == before and res2["certified"] == res["certified"]
        # the member indices must name the search's mechanisms
        wrong = dict(lists[5][0], symptom_weight=lists[5][0]["symptom_weight"] + 1, record=999)
        try:
            h.R.reevaluate(net, h.R.States(searches).get(5, wrong["basis"]), wrong, led.sub("rule4_reevaluation_d5"), "x")
            raise AssertionError("another symptom weight must be a defect")
        except h.R.Rule4Defect:
            pass
        # R4.4 (review round 1, M1): the certificates first, A2 after them.  With part A's module, a W_min that cannot
        # be started inside the limit leaves 'A2 not reached inside R4.4's limit' and every certificate decided.
        #
        # 2026-11-21, after the first push of part B stopped at this test (nothing of the plan had run): R4.4 decides
        # a (hit, p) only when the raw symptom s AND the residual s' each have at most max_events events.  At d' = 5
        # there are 120 detectors (the d = 3 folder of session 4's test has 24), and the random network of these tests
        # left a residual of more than 20 events on every hit of the list, so R4.4 rightly decided none ('more
        # events') and A2 had nothing to work on.  The test asked for at least one decided (hit, p): a wrong
        # expectation about the test's own network, not a fault of the code.  Now:
        #   (a) with the random network's own re-evaluations, the number decided must be exactly the number of
        #       (hit, p) whose two symptoms have at most 20 events, whatever that number is;
        #   (b) the same hits with the re-evaluation of a pre-decoder that changes nothing (s' = s and no logical flip
        #       of its own), in a folder of its own: every (hit, p) whose raw symptom has at most 20 events is then
        #       decided, none can hold (the pipeline would be the matcher alone), and A2 is exercised on them.
        r44kw = dict(rotation_order=(5,), net_loader=lambda: net)
        r43_file = h.read_json(os.path.join(out, h.R.RULE4_DIR, h.R.R43_FILE))
        recs = [e["reevaluation"] for e in r43_file["items"]]
        assert [e["id"] for e in r43_file["items"]] == ids and all(recs)
        want_random = 2 * sum(1 for rec in recs if max(len(rec["events_s"]), len(rec["events_sp"])) <= 20)
        want_quiet = 2 * sum(1 for rec in recs if len(rec["events_s"]) <= 20)
        assert want_quiet > 0, ("no hit of the test's list has a raw symptom of at most 20 events",
                                [len(rec["events_s"]) for rec in recs])
        quiet = os.path.join(out, "quiet_predecoder")
        os.makedirs(os.path.join(quiet, h.R.RULE4_DIR))
        for e in r43_file["items"]:
            e["reevaluation"] = dict(e["reevaluation"], events_sp=list(e["reevaluation"]["events_s"]), pre_L=0)
        h.write_json(os.path.join(quiet, h.R.RULE4_DIR, h.R.R43_FILE), r43_file)
        if h.R.radius_backend() is not None:
            assert h.R.a2_min_left(21) == 6.0 and h.R.a2_min_left(17) == 3.0 and h.R.a2_min_left(13) == h.R.a2_min_left(5) == 1.0
        else:
            print("INFO part A's s5a_radius.py is not next to src/: A2 runs with this module's own implementation")

        def r44_block(folder, want, label):
            r44ck = os.path.join(folder, h.R.RULE4_DIR, h.R.R44_CKPT)
            if h.R.radius_backend() is not None:
                code, ra = h.R.run_r44(folder, lists, searches, led, passes, 20, clock=_FixedClock(0.7), **r44kw)
                decided = ra["holds"] + ra["does_not_hold"]
                assert code == 0 and ra["n_hit_p"] == 2 * n and ra["complete"], (label, code, ra.get("cut"))
                assert decided == want, (label, decided, want, ra["not_decided_more_events"])
                assert ra["a2"]["not_reached"] == decided and not ra["a2"]["verdicts"], (label, ra["a2"])
                assert all(v["a2"] == {"verdict": None, "reason": h.R.A2_NOT_REACHED}
                           for perp in ra["items"].values() for v in perp.values() if v["decided"]), label
            else:
                code, ra = h.R.run_r44(folder, lists, searches, led, passes, 20, **r44kw)
                assert code == 0 and ra["holds"] + ra["does_not_hold"] == want, (label, code, ra["holds"], ra["does_not_hold"])
            secs = dict((k, v["seconds"]) for k, v in h.read_json(r44ck)["items"].items())
            code, r44 = h.R.run_r44(folder, lists, searches, led, passes, 20, **r44kw)  # a further start: A2 only
            assert code == 0 and r44["n_hit_p"] == 2 * n and r44["complete"] and r44["a2"]["not_reached"] == 0, label
            assert dict((k, v["seconds"]) for k, v in h.read_json(r44ck)["items"].items()) == secs  # no certificate twice
            assert (r44["holds"], r44["does_not_hold"]) == (ra["holds"], ra["does_not_hold"]), label
            assert r44["reevaluated_in_this_step"] == 0                           # R4.3's re-evaluations are used
            assert len(r44["a2"]["per_graph"]) == len(set(x["basis"] for x in lists[5])) * 2, label
            for hid, perp in r44["items"].items():
                for q, v in perp.items():
                    if not v["decided"]:
                        assert v["a2"] is None, (label, hid, q)
                        continue
                    a2 = v["a2"]
                    assert (a2.get("verdict") in (K.VERDICT_BELOW, K.VERDICT_ABOVE, K.VERDICT_EQUAL)
                            or str(a2.get("verdict")).startswith("no ")), (label, hid, q, a2)
                    assert a2["w_min"] > 0 and not a2.get("error"), (label, hid, q, a2)
            assert r44["a2"]["errors"] == 0, (label, r44["a2"])
            assert sum(r44["a2"]["verdicts"].values()) == r44["holds"] + r44["does_not_hold"] == want, (label, r44["a2"])
            assert "after every certificate" in r44["a2"]["when"]
            return r44

        r44 = r44_block(out, want_random, "the random network's own re-evaluations")
        r44q = r44_block(quiet, want_quiet, "a pre-decoder that changes nothing")
        assert r44q["holds"] == 0 and r44q["does_not_hold"] == want_quiet       # the matcher alone cannot fail AND be right
        #   (c) (the reader of this correction, 2026-11-21) the same hits with the re-evaluation of a pre-decoder that
        #       removes every event and flips the wrong way (s' empty, its own logical flip = 1 - the true one): the
        #       pipeline is then surely wrong, so R4.4 holds exactly where the matcher alone is strictly right on s.
        #       This runs a decided (hit, p) with s' different from s, a logical flip of the pre-decoder, and 'holds'.
        clean = os.path.join(out, "clean_predecoder")
        os.makedirs(os.path.join(clean, h.R.RULE4_DIR))
        for e in r43_file["items"]:
            e["reevaluation"] = dict(e["reevaluation"], events_sp=[], pre_L=1 - int(e["reevaluation"]["obs"]))
        h.write_json(os.path.join(clean, h.R.RULE4_DIR, h.R.R43_FILE), r43_file)
        r44c = r44_block(clean, want_quiet, "a pre-decoder that removes every event and flips the wrong way")
        for hid, perp in r44c["items"].items():
            for q, v in perp.items():
                if v["decided"]:
                    assert v["n_events_sp"] == 0 and v["pre_L"] == 1 - v["obs"] and v["sp_wrong_strictly_lighter"] is True, (hid, q, v)
                    assert v["holds"] == r44q["items"][hid][q]["s_right_strictly_lighter"], (hid, q, v)
        print("INFO rule 4 at d = 5 on %d sets: R4.3 %s certified; R4.4 with the random network's residuals decided %d "
              "of %d (hit, p) (holds %s; the others have more than 20 events); with a pre-decoder that changes nothing "
              "it decided %d of %d (holds 0, as it must); with one that removes every event and flips the wrong way it "
              "decided %d (holds %d, where the matcher alone is strictly right); A2 (%s) %s"
              % (n, res["certified"], want_random, 2 * n, r44["holds"], want_quiet, 2 * n,
                 r44c["holds"] + r44c["does_not_hold"], r44c["holds"], r44q["a2"]["backend"], r44q["a2"]["verdicts"]))
        # the implementation of this module agrees with the oracle's own class weights (on the X hit of the list with
        # the fewest events of its raw symptom, when it has at most 20: the oracle here takes no more)
        st = h.R.States(searches).get(5, "X")
        circ = st.circuits[0.006]
        matcher, dem = h.R.pipeline.build_matcher(circ)
        o = h.R.em.MatchingOracle(matcher, dem=dem, num_detectors=circ.num_detectors, max_events=20)
        rad = h.R.graph_radius(o, dem, 5, 5, "X")
        assert rad["info"]["restricted_weights"] and rad["info"]["components_joining_X_and_Z_detectors"] == 0
        assert rad["info"]["observable_check_type"] == 0 and rad["info"]["w_min_edges"] >= 5       # d = 5
        xs = sorted((x for x in lists[5] if x["basis"] == "X"), key=lambda x: int(x["symptom_weight"]))
        ev = oo = None
        if xs:
            dd, oo = st.dets_obs(xs[0]["members"])
            ev = [int(e) for e in h.np.flatnonzero(dd[0])]
        if ev is None or len(ev) > 20:
            print("INFO no X hit of the test's list has a raw symptom of at most 20 events: this module's own A2 is "
                  "not compared with the oracle here")
        else:
            cw = o.class_weights(events=ev, with_matching=False)
            a2 = h.R.a2_for_hit(o, rad, ev, int(oo[0]), {"W_s_right": cw["W"][int(oo[0])], "W_s_wrong": cw["W"][1 - int(oo[0])]})
            if a2["restricted"] is not None and a2["restricted"]["W_right"] is not None and a2["whole_graph"]["W_right"] is not None:
                assert a2["restricted"]["W_right"] <= a2["whole_graph"]["W_right"] * (1 + 1e-9)
                assert a2["restricted"]["n_events"] <= a2["restricted"]["n_events_whole"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_commands_r43_and_r44_of_the_driver_on_the_d5_folder():
    """Review round 1: session5b.cmd_r43 and cmd_r44 themselves (the memory-guard clock, record_r43_start, the ledger
    opened as in the session), on the d = 5 folder, with the loader of the weights and the reader of the lists
    replaced (the distances of the plan are 13, 17 and 21)."""
    h = H()
    net = h.T4._net(seed=8)
    out = _tmp()
    saved = (h.DRV._load_fast, h.R.load_lists, h.DRV.ROTATION_ORDER)
    try:
        cfg = _cfg5(h, out)
        code, s = h.S5.run_search5(net, h.T4._screen(net), cfg)
        assert s["finished"], s.get("error")
        _fake_list(h, cfg, with_d=False)                       # no D' row: this step gets no session5b_inputs/ here
        lists, searches = h.R.load_lists(out, distances=(5,))
        n = len(lists[5])
        h.ci.register("fast", net)                             # the name the driver certifies under (this process only)
        h.DRV._load_fast = lambda path: net
        h.R.load_lists = lambda o, distances=None: (lists, searches)
        h.DRV.ROTATION_ORDER = (5,)
        a = _args(out, fast="replaced", time_limit_min=0.0, restart=False, max_events="20")
        assert h.DRV.cmd_r43(a) == h.DRV.EXIT_OK
        r43 = h.read_json(os.path.join(out, "rule4", "r43_results.json"))
        starts = h.read_json(os.path.join(out, "rule4", "r43_starts.json"))
        assert r43["n_hits"] == n and r43["step_ended"] and len(starts["starts"]) == 1
        assert starts["last"]["exit_code"] == 0 and not starts["last"]["stopped_by_the_memory_guard"]
        led = h.read_json(os.path.join(out, h.DRV.LEDGER_NAME))          # a temporary file of a made-up network
        assert led["prior_evaluations"] == K.PRIOR_B and led["by_use"]["rule4_reevaluation_d5"] == n
        if h.C.r43_backend() is not None:
            assert led["by_use"]["r43_passes_d5"] == 2 * n and starts["last"]["certificates_finished_in_this_start"] == n
        assert h.DRV.cmd_r44(a) == h.DRV.EXIT_OK
        r44 = h.read_json(os.path.join(out, "rule4", "r44_results.json"))
        assert r44["n_hit_p"] == 2 * n and r44["complete"] and r44["a2"]["not_reached"] == 0
        assert h.read_json(os.path.join(out, h.DRV.LEDGER_NAME))["by_use"] == led["by_use"]      # R4.4 re-evaluated none
        h.R.load_lists = lambda o, distances=None: ({5: []}, searches)
        assert h.DRV.cmd_r43(a) == h.DRV.EXIT_NOTHING and h.DRV.cmd_r44(a) == h.DRV.EXIT_NOTHING
    finally:
        h.DRV._load_fast, h.R.load_lists, h.DRV.ROTATION_ORDER = saved
        shutil.rmtree(out, ignore_errors=True)


# ----------------------------------------------------------------------------
# NVIDIA's rows are reserved before the dump; the summary on constructed files
# ----------------------------------------------------------------------------

def _args(out, **kw):
    base = dict(out=out, d=13, inputs_dir=None, prior_dir=None, earlier_runs=0, status="", reason="", rules_sha="",
                plan_sha="", code_hash="", gpu="", minutes="", declared="", stop_code="", steps_tsv=None, flags=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _nvidia_file(h, out, d, per_basis, zero_row=False):
    np = h.np
    sd = h.S5.search_dir(out, d)
    os.makedirs(sd, exist_ok=True)
    bases, n_rows, passes = K.nvidia_rows(dict((b, len(v)) for b, v in per_basis.items()))
    arrays = {"bases": np.array(bases)}
    for b in bases:
        dets = np.ones((n_rows, 12), dtype=np.uint8)
        if zero_row:
            dets[3] = 0
        arrays["dets_" + b], arrays["obs_" + b] = dets, np.zeros((n_rows, 1), dtype=np.uint8)
        arrays["row_record_" + b] = np.asarray(per_basis[b], dtype=np.int64)[np.arange(n_rows) % len(per_basis[b])]
    npz = os.path.join(sd, h.S5.tag_of(d) + "_hits_for_nvidia.npz")
    with open(npz, "wb") as f:
        np.savez(f, **arrays)
    from _util import sha256_file
    meta = {"bases": bases, "n_rows": n_rows, "model": "fast", "distance": d, "rounds": d, "file_sha256": sha256_file(npz),
            "hits_per_basis": dict((b, len(per_basis[b])) for b in bases), "truncated": dict((b, False) for b in bases),
            "hits_sent_per_basis": dict((b, len(per_basis[b])) for b in bases),
            "rows": dict((b, [{"record": r, "members": [r, r + 1, r + 2, r + 3], "family": "A"} for r in per_basis[b]]) for b in bases)}
    h.write_json(os.path.join(sd, h.S5.tag_of(d) + "_hits_for_nvidia.json"), meta)
    return passes


def test_nvidia_rows_are_reserved_in_the_ledger_before_the_dump():
    h = H()
    out = _tmp()
    try:
        assert h.DRV.cmd_nvidia_rows(_args(out)) == h.DRV.EXIT_NOTHING                  # no hit: nothing to run
        passes = _nvidia_file(h, out, 21, {"X": [4, 9, 2], "Z": [7]})
        assert passes == 256 * 2 * 2 * 5
        assert h.DRV.cmd_nvidia_rows(_args(out)) == h.DRV.EXIT_OK
        plan = h.read_json(os.path.join(h.DRV.nvidia_dir(out, 21), "nvidia_plan.json"))
        assert plan["run"] and plan["n_rows"] == 256 and plan["ledger_passes_to_reserve"] == 5120 and plan["ledger_reserved"] == 0
        assert not os.path.isfile(os.path.join(out, h.DRV.LEDGER_NAME))                  # nothing counted yet
        assert h.DRV.cmd_nvidia_reserve(_args(out, d=21)) == h.DRV.EXIT_OK
        led = h.read_json(os.path.join(out, h.DRV.LEDGER_NAME))
        assert led["by_use"] == {"nvidia_rows_d21": 5120} and led["prior_evaluations"] == K.PRIOR_B
        assert h.DRV.cmd_nvidia_reserve(_args(out, d=21)) == h.DRV.EXIT_OK              # idempotent for the same file
        assert h.DRV.cmd_nvidia_rows(_args(out)) == h.DRV.EXIT_OK                       # a re-run keeps what was reserved
        assert h.read_json(os.path.join(out, h.DRV.LEDGER_NAME))["by_use"] == {"nvidia_rows_d21": 5120}
        assert h.DRV.cmd_nvidia_reserve(_args(out, d=17)) == h.DRV.EXIT_USAGE           # no plan at that distance
        # no room under the cap: refused, nothing counted, the dump is not launched
        _nvidia_file(h, out, 13, {"Z": list(range(300))})
        assert h.DRV.cmd_nvidia_rows(_args(out)) == h.DRV.EXIT_OK
        L = h.S5.Ledger5(os.path.join(out, h.DRV.LEDGER_NAME), h.S5.FAST_SHA256, prior=K.PRIOR_B)
        L.count("search_screen_d13", L.allowance() - 2999)
        assert h.DRV.cmd_nvidia_reserve(_args(out, d=13)) == h.DRV.EXIT_USAGE
        assert "nvidia_rows_d13" not in h.read_json(os.path.join(out, h.DRV.LEDGER_NAME))["by_use"]
        # an all-zero row is a defect: NVIDIA's code runs on hits only
        _nvidia_file(h, out, 17, {"X": [1]}, zero_row=True)
        assert h.DRV.cmd_nvidia_rows(_args(out)) == h.DRV.EXIT_DEFECT
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _search_files(h, out, d, hits=(), ended=True, evaluated=1000):
    sd, tag = h.S5.search_dir(out, d), h.S5.tag_of(d)
    os.makedirs(sd, exist_ok=True)
    per = {"X": [x for x in hits if x["basis"] == "X"], "Z": [x for x in hits if x["basis"] == "Z"]}
    h.write_json(os.path.join(sd, tag + "_summary.json"),
                 {"distance": d, "exit_code": 8 if hits else (0 if ended else 6), "finished": ended, "cut": None if ended else "time limit",
                  "evaluated_total": evaluated, "hits_total": len(hits), "checks": {}, "families": {}, "numbers_as_planned": True,
                  "bases": dict((b, {"per_family": {}, "circuit_sha256": {}, "num_mechanisms": 1}) for b in XZ)})
    h.write_json(os.path.join(sd, tag + "_hits.json"), {"hits_total": len(hits), "hits": per})
    h.write_json(os.path.join(sd, tag + "_list.json"), {"per_basis": per, "hits_beyond_the_list": {"X": 0, "Z": 0}})
    h.write_json(os.path.join(out, "port_check_d%d.json" % (d,)), {"passed": True, "bases": {}})
    return per


def test_the_summary_and_the_readings_on_constructed_files():
    h = H()
    out = _tmp()
    try:
        for d in K.DISTANCES:
            _search_files(h, out, d)
        code, S = h.SUM.summarize(out, _args(out))
        assert code == 0 and S["hits_total"] == 0 and S["certified_failing_sets"] == 0
        assert all(any(s["id"] == "nvidia_never_ran" and s["applies"] for s in S["readings"]["per_distance"][d]) for d in K.DISTANCES)
        _search_files(h, out, 17, ended=False)
        assert h.SUM.summarize(out, _args(out))[0] == 14                             # a search that did not end
        # one four-fault hit at d' = 21, certified at p = 0.006 only
        hit = {"distance": 21, "basis": "X", "record": 4, "family": "D", "members": [4, 5, 6, 7], "n_faults": 4,
               "symptom_weight": 6, "obs": 1, "pre_L": 0, "residual_weight": 2, "margin_f64": 0.3,
               "per_p": {"0.006": {"HIT": True}, "0.003": {"HIT": True}}}
        _search_files(h, out, 17)
        _search_files(h, out, 21, hits=[hit])
        assert h.SUM.summarize(out, _args(out))[0] == 20                             # hits, none certified
        _nvidia_file(h, out, 21, {"X": [4]})
        nd = h.DRV.nvidia_dir(out, 21)
        os.makedirs(os.path.join(nd, "confirm_nvidia"), exist_ok=True)
        conf = {"hard": [], "incomplete": [], "exit_code": 30,
                "hits": {"X": [{"record": 4, "members": [4, 5, 6, 7], "per_p": {"0.006": {"confirmed_as_shipped": True},
                                                                               "0.003": {"confirmed_as_shipped": False}}}]}}
        h.write_json(os.path.join(nd, "confirm_nvidia", "confirm_summary.json"), conf)
        hid = K.hit_id(21, hit)
        os.makedirs(os.path.join(out, "rule4"), exist_ok=True)
        h.write_json(os.path.join(out, "rule4", "r43_results.json"), {"complete": True, "items": [
            {"id": hid, "r43": {"holds": True, "min_abs_centre": 0.2, "min_margin_over_radius": 9.0},
             "reevaluation": {"per_p": {"0.006": {"hit": True}, "0.003": {"hit": True}}}}]})
        a2 = {"verdict": K.VERDICT_ABOVE, "w_min": 80.0}
        h.write_json(os.path.join(out, "rule4", "r44_results.json"), {"complete": True, "items": {
            hid: {"0.006": {"holds": True, "decided": True, "a2": a2}, "0.003": {"holds": True, "decided": True, "a2": a2}}}})
        code, S = h.SUM.summarize(out, _args(out))
        r21 = S["per_distance"]["21"]
        assert code == 21 and S["certified_failing_sets"] == 1 and r21["certified_by_size"] == {4: 1}
        assert r21["certified_p_by_size"] == {4: ["0.006"]} and r21["smallest_weight_of_a_certified_set"] == 4
        assert r21["hits_of_the_list"][0]["per_p"]["0.003"]["verdict"] == "not certified"
        assert r21["certificates_disagree"] == [{"id": hid, "p": "0.003", "steps": {"hit": True, "R4.2": False, "R4.3": True, "R4.4": True}}]
        assert r21["a2"]["of_certified_sets"] == {K.VERDICT_ABOVE: 1}
        assert any(s["id"] == "four_faults_keep_sufficing" and s["applies"] for s in S["readings"]["per_distance"][21])
        assert S["readings"]["across"][0]["distances_with_certified_four_fault_sets"] == [21]
        text = open(os.path.join(out, h.SUM.SUMMARY_TXT), encoding="utf-8").read()
        assert "Four faults keep sufficing at d' = 21" in text and "at p = 0.006." in text and "CERTIFIED at 0.006" in text
        # a failed hard check of R4.2 stops everything: nothing is concluded
        conf["hard"] = ["CIRCUIT MISMATCH"]
        h.write_json(os.path.join(nd, "confirm_nvidia", "confirm_summary.json"), conf)
        code, S = h.SUM.summarize(out, _args(out))
        assert code == 11 and "not_decided" in S["readings"]
        conf["hard"] = []
        h.write_json(os.path.join(nd, "confirm_nvidia", "confirm_summary.json"), conf)
        assert h.SUM.summarize(out, _args(out, stop_code="13"))[0] == 13
        h.write_json(os.path.join(h.S5.search_dir(out, 13), h.S5.tag_of(13) + "_SCREEN_DISAGREES.json"), {"message": "x"})
        assert h.SUM.summarize(out, _args(out))[0] == 15
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_names_shared_between_the_modules():
    h = H()
    assert h.DRV.LEDGER_NAME == h.S5.LEDGER_NAME == h.SUM.LEDGER_NAME and h.DRV.PASSES_NAME == h.S5.PASSES_NAME == h.SUM.PASSES_NAME
    for d in K.DISTANCES:
        assert h.SUM.search_dir("o", d) == h.S5.search_dir("o", d) and h.SUM.tag_of(d) == h.S5.tag_of(d)
        cfg = h.S5.make_config(d, out="o", ledger_path="l", passes_path="p")
        assert h.S5.differences_from_plan(cfg) == [] and h.S5.validate_config(cfg) == K.CANDIDATES_PLANNED[d]
        assert cfg["margin"] == h.C.MARGIN_FAST == K.MARGIN_FAST and cfg["prior_base"] == 132857 and cfg["T"] == d
        assert h.S5.differences_from_plan(dict(cfg, f64_allowance=15001)) == ["f64_allowance"]
    assert h.S5.FAST_SHA256 == h.C.FAST_SHA256 and h.S5.FAST_SHA256 != h.C.ACCURATE_SHA256
    assert h.R.RULE4_DIR == h.SUM.RULE4_DIR == "rule4" and h.DRV.COMMANDS[0] == "plan-pin"
    assert set(h.S5.INPUT_FILES) == {"s3_rule3_ledger_fast.json", "section1_results.json", "transfer_results.json",
                                     "compare_fast_d9_summary.json"}
    assert h.S5.INPUT_FILES["section1_results.json"] == h.S4.SESSION3_FILES["section1_results.json"]
    assert h.S5.INPUT_FILES["compare_fast_d9_summary.json"] == h.C.SESSION1_FILES["compare_fast_d9_summary.json"]
    assert (h.S5.FLAG_NOT_REEVALUATED, h.S5.FLAG_INCOMPLETE_BATCH) == (16, 32)
    import run_all
    assert "test_session5b" not in run_all.modules_for(["--session4"], {})[0]       # the lists of sessions 1-4 are unchanged


# ----------------------------------------------------------------------------
# runner (run_all.py is unchanged and does not list this file)
# ----------------------------------------------------------------------------

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    pure = "--pure" in args
    only = set(a for a in args if not a.startswith("--"))
    names = sorted(n for n, f in globals().items() if n.startswith("test_") and callable(f))
    if pure:
        names = [n for n in names if n.startswith("test_pure_")]
    if only:
        names = [n for n in names if n in only]
    t_all = time.time()
    n_pass = n_fail = 0
    failures = []
    for name in names:
        t0 = time.time()
        try:
            globals()[name]()
        except Exception:
            n_fail += 1
            failures.append(name)
            print("FAIL  %-75s %6.2fs" % ("test_session5b." + name, time.time() - t0))
            traceback.print_exc()
        else:
            n_pass += 1
            print("pass  %-75s %6.2fs" % ("test_session5b." + name, time.time() - t0))
        sys.stdout.flush()
    print("-" * 78)
    print("tests passed: %d   failed: %d   total time: %.1fs" % (n_pass, n_fail, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join(failures))
    print("RESULT: %s" % ("OK" if n_fail == 0 and n_pass > 0 else "FAILED"))
    return 0 if (n_fail == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
