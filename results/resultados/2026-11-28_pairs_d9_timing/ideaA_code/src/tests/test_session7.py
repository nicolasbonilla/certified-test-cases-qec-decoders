#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_session7.py -- the self-checks of session 7 of Idea A (PLAN_SESION_7.md, sixth text of 2026-11-25), with their
own runner (tests/run_all.py is unchanged and does not list this file).

  python src/tests/test_session7.py --pure     (also the default) the PURE tests: the standard library only (no numpy,
                                               no stim, no torch, no pymatching); seconds; they run anywhere
  python src/tests/test_session7.py --real     pure + REAL: the real stim, pymatching, torch and numpy (Kaggle only):
                                               the real circuits at d = 21 with a seeded RANDOM network of the Fast
                                               model's architecture (never the released weights): the gate (pins, path
                                               1 is a chain), stop rule 2, a tiny end-to-end run; and the whole chain
                                               at d = 9, where R4.4 and the comparison with W_min / 2 are quick
  python src/tests/test_session7.py --all      pure + real + TIMING: W_min of one matching graph at d = 21 (part A's
                                               module of session 5 has never run at this distance; it may take
                                               minutes): only in the notebook without a graphics card, before the run

A test asserts what the code must guarantee.  Where a random network is used, nothing a step decides is asserted.
Nothing here is a pass of rule 3: no test loads the released weights for a forward pass.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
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

import s7_core as K  # noqa: E402  (standard library only)
import s7_ledger as L  # noqa: E402  (standard library only)
import s7_summary as SUM  # noqa: E402  (standard library only)

XZ = ("X", "Z")
INPUTS = os.environ.get("IDEA_A_S7_INPUTS") or os.path.join(ROOT, K.INPUTS_DIR_NAME)
TOY_SHA = "random-network-of-the-self-checks-%s"       # the 'weights SHA-256' of a made-up network (never the Fast one)
_H = {}
_REAL = {}


def _tmp():
    return tempfile.mkdtemp(prefix="ideaA_s7_test_")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(*parts):
    with open(os.path.join(*parts), "r", encoding="utf-8") as f:
        return json.load(f)


def _text(*parts):
    with open(os.path.join(*parts), "r", encoding="utf-8") as f:
        return f.read()


def _dump(obj, *parts):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


def _strict_json(path):
    def bad(tok):
        raise AssertionError("%s holds the token %s, which is not JSON" % (path, tok))
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read(), parse_constant=bad)


def _raises(kind, fn, *words):
    try:
        fn()
    except kind as exc:
        msg = str(exc)
        for w in words:
            assert w in msg, "the refusal does not say %r: %s" % (w, msg)
        return msg
    raise AssertionError("no %s was raised (expected one saying %r)" % (kind.__name__, words))


def _candidates():
    return K.load_candidates(_json(INPUTS, K.CANDIDATES_FILE))


# ----------------------------------------------------------------------------
# PURE: the plan's numbers, the pins, the candidates file
# ----------------------------------------------------------------------------

def test_pure_the_plan_arithmetic_and_the_pins():
    assert K.self_consistency() is True
    # the numbers of PLAN_SESION_7.md sections 1 to 3 (third text), written again here.  The plan's SHA-256 is NOT
    # written again: it is pinned in ONE place (s7_core.PLAN7_SHA256) and compared below with the file itself
    assert len(K.PLAN7_SHA256) == 64 and all(len(v) == 64 for v in K.INPUT_FILES.values())
    assert (K.D, K.T, K.PS, K.PB_KEY) == (21, 21, (0.006, 0.003), "0.006")
    assert 445792 + 47373 == 493165 == K.PRIOR_S7 and 493165 + 3543 == 496708 == K.GUARD_TOTAL
    assert 500000 - 493165 - 2692 - 600 == 3543 == K.SESSION_MAX
    assert 2 + 148 + 148 + 296 + 2560 + 148 == 3302 == K.PLANNED_TOTAL and 256 * 2 * 1 * 5 == 2560
    assert 3543 - 3302 == 241 == K.UNPLANNED and K.ROW_CAPS == {K.U_RULE2: 2, K.U_CAND: 148, K.U_REEVAL: 148, K.U_R43: 296,
                                                              K.U_NVIDIA: 2560, K.U_CONFIRM: 148}
    assert not hasattr(K, "PASSES_NAME"), "nothing is counted apart in session 7 (plan section 3, third text)"
    # the fourth text: the fixed 241 and its two uses; the rows counted after being made, against reserve 1
    assert K.UNPLANNED_USES == (K.U_REEVAL_AGAIN, K.U_R43_AGAIN, K.U_WARMUP) and K.WARMUP_KEPT == 4
    # 2,048 rows and 2,050 passes (a repeated compiled run repeats its warm-up row): plan section 3, sixth text
    assert K.AFTER_BOUND_ROWS == 2048 and K.AFTER_BOUND == 2050 <= 2692 == K.RESERVE_1
    assert 496708 + 2050 == 498758 <= 500000 - K.RESERVE_2
    assert not hasattr(K, "U_NVIDIA_BEYOND") and K.U_AFTER in K.ALL_USES and K.U_AFTER not in K.ROW_CAPS
    # the 41 sources are 12 distinct patterns of six edges, counted from the file itself (plan section 1)
    pats = K.source_patterns(_json(INPUTS, K.CANDIDATES_FILE))
    assert len(pats) == 41 and len(set(pats.values())) == 12 and all(len(p) == 6 for p in pats.values())
    assert K.N_MECH_D21 == {"X": 185029, "Z": 185028} and K.NVIDIA_COMMIT == "12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"
    assert (K.R43_BUDGET_MIN, K.R44_LIMIT_MIN, K.R44_MAX_EVENTS) == (150.0, 40.0, 24)
    plan = os.path.join(ROOT, K.PLAN_NAME)
    assert os.path.isfile(plan), "the code dataset must carry %s" % (K.PLAN_NAME,)
    assert _sha(plan) == K.PLAN7_SHA256, "PLAN_SESION_7.md is not the pinned text"
    for name, want in sorted(K.INPUT_FILES.items()):
        assert _sha(os.path.join(INPUTS, name)) == want, "%s is not the pinned file" % (name,)
    assert len(K.INPUT_FILES) == 6
    # what the pinned inputs say
    assert L.base_prior_from_s6(os.path.join(INPUTS, K.LEDGER_S6_FILE)) == 493165
    s21 = _json(INPUTS, K.SUMMARY_5B_FILE)
    for b in XZ:
        assert s21["bases"][b]["circuit_sha256"] == K.CIRCUITS_D21[b] and s21["bases"][b]["num_mechanisms"] == K.N_MECH_D21[b]
        kept = _json(INPUTS, K.PATH_FILES[b])["kept"][0]
        assert len(kept["mechanisms"]) == 21 == len(set(kept["mechanisms"])) and kept["order_found"] == 0
    cs = _json(INPUTS, K.RULE1_FILE)
    assert cs["rule1"] == "PASS" and cs["margins"]["fast_d9_T9"] == K.MARGIN_FAST
    assert os.path.isfile(os.path.join(SRC, K.RADIUS_MODULE + ".py"))
    decl = os.path.join(ROOT, K.DECLARATION_NAME)
    assert K.parse_declaration(_text(decl)) in (0, 1)
    assert K.parse_declaration("# x\nearlier_runs_of_session7: 1\n") == 1
    _raises(ValueError, lambda: K.parse_declaration("earlier_runs_of_session6: 0\n"))


def test_pure_the_candidates_file_has_exactly_the_148_of_the_plan():
    raw = _json(INPUTS, K.CANDIDATES_FILE)
    cands, info = K.load_candidates(raw)
    assert len(cands) == 148 and info["not_evaluated"] == {"T17-SHIFT": 41} and info["entries_in_the_file"] == 189
    # counted again here, from the file itself
    want = {"P21-CTRL": (41, {6}), "P21-E1": (41, {7}), "P21-E2": (41, {8}), "P21-T": (25, {7, 8})}
    per = {}
    for c in raw["candidates"]:
        per.setdefault(c["family"], []).append(c)
    assert sorted(per) == ["P21-CTRL", "P21-E1", "P21-E2", "P21-T", "T17-SHIFT"]
    for fam, (n, sizes) in want.items():
        assert len(per[fam]) == n and set(c["n_faults"] for c in per[fam]) == sizes, fam
        assert all(c["distance"] == 21 and len(c["positions_on_path_1"]) == c["n_faults"] for c in per[fam])
        assert all(0 <= p <= 20 for c in per[fam] for p in c["positions_on_path_1"])
        assert all(c["prediction"] == ("does not fail" if fam == "P21-CTRL" else "fails") for c in per[fam])
    assert sum(1 for c in per["P21-T"] if c["n_faults"] == 7) == 6 and sum(1 for c in per["P21-T"] if c["n_faults"] == 8) == 19
    assert [sum(1 for c in per[f] if c["basis"] == "X") for f in K.FAMILIES] == [21, 21, 21, 10]
    assert [sum(1 for c in per[f] if c["basis"] == "Z") for f in K.FAMILIES] == [20, 20, 20, 15]
    assert len(per["T17-SHIFT"]) == 41 and all(c["distance"] == 17 for c in per["T17-SHIFT"])
    # no duplicate: no identifier twice, no set of positions twice in a basis at d = 21 (over the four families)
    d21 = [c for c in raw["candidates"] if c["distance"] == 21]
    assert len(set(c["id"] for c in raw["candidates"])) == len(raw["candidates"])
    assert len(set((c["basis"], tuple(c["positions_on_path_1"])) for c in d21)) == len(d21) == 148
    # what the loader returns: the order of the file, the family T17-SHIFT left out
    assert [c["id"] for c in cands] == [c["id"] for c in raw["candidates"] if c["family"] != "T17-SHIFT"]
    assert [c["file_index"] for c in cands] == [i for i, c in enumerate(raw["candidates"]) if c["family"] != "T17-SHIFT"]
    assert all(c["record"] == c["file_index"] and c["positions"] == sorted(c["positions"]) for c in cands)
    assert not any(c["family"] == "T17-SHIFT" for c in cands)

    # every departure from the plan's table is refused
    def changed(fn):
        doc = copy.deepcopy(raw)
        fn(doc["candidates"])
        return doc

    first = lambda lst, fam: next(i for i, c in enumerate(lst) if c["family"] == fam)
    _raises(K.Refused, lambda: K.load_candidates(changed(lambda l: l.pop(first(l, "P21-E1")))), "plan section 2")
    _raises(K.Refused, lambda: K.load_candidates(changed(lambda l: l.pop(first(l, "T17-SHIFT")))), "T17-SHIFT")
    _raises(K.Refused, lambda: K.load_candidates(changed(lambda l: l[first(l, "P21-T")].update(prediction="does not fail"))),
            "predicted")
    _raises(K.Refused, lambda: K.load_candidates(changed(lambda l: l[first(l, "P21-CTRL")].update(family="P21-X"))),
            "does not name")
    _raises(K.Refused, lambda: K.load_candidates(changed(lambda l: l[first(l, "P21-E2")].update(
        positions_on_path_1=l[first(l, "P21-E2")]["positions_on_path_1"][:-1] + [21]))), "positions")

    def dup(l):
        i = first(l, "P21-E1")
        j = next(k for k, c in enumerate(l) if c["family"] == "P21-T" and c["basis"] == l[i]["basis"] and c["n_faults"] == 7)
        l[j]["positions_on_path_1"] = list(l[i]["positions_on_path_1"])
    _raises(K.Refused, lambda: K.load_candidates(changed(dup)), "twice")
    _raises(K.Refused, lambda: K.load_candidates(changed(lambda l: l[1].update(id=l[0]["id"]))), "twice")
    _raises(K.Refused, lambda: K.load_candidates({}), "no list")


def test_pure_positions_to_mechanisms_and_the_chain_of_path_1():
    cands, _info = _candidates()
    for b in XZ:
        path = _json(INPUTS, K.PATH_FILES[b])["kept"][0]["mechanisms"]
        for c in [x for x in cands if x["basis"] == b]:
            mem = K.members_of(path, c["positions"])
            assert mem == [path[p] for p in c["positions"]] and len(set(mem)) == c["n_faults"]
            assert K.positions_of(path, sorted(mem)) == c["positions"]
    path = list(range(100, 121))
    assert K.members_of(path, [0, 20]) == [100, 120] and K.members_of(path, []) == []
    _raises(ValueError, lambda: K.members_of(path, [21]), "position")
    _raises(ValueError, lambda: K.members_of(path, [-1]), "position")
    _raises(ValueError, lambda: K.members_of(path[:5] + path[:5], [0, 5]), "distinct")

    # a made-up chain of 21 edges from boundary to boundary through the detectors 50..69; one edge flips the observable
    def chain(n=21, first=50):
        dets = [(first,)] + [(first + i, first + i + 1) for i in range(n - 2)] + [(first + n - 2,)]
        obs = [()] * n
        obs[7] = (0,)
        return dets, obs

    dets, obs = chain()
    r = K.chain_check(dets, obs)
    assert r["ok"] and r["problems"] == [] and r["joints"] == list(range(50, 70)) and r["observable_flips"] == 1
    assert K.chain_check(dets[::-1], obs[::-1])["ok"]                      # the same chain walked from the other end
    assert K.chain_check([tuple(reversed(d)) for d in dets], obs)["ok"]    # the order inside a mechanism does not matter
    bad = lambda d, o, word: (lambda rep: (rep["ok"] is False and any(word in p for p in rep["problems"])) or
                              (_ for _ in ()).throw(AssertionError("%r not in %r" % (word, rep["problems"]))))(K.chain_check(d, o))
    assert bad(dets[:-1], obs[:-1], "not 21")
    assert bad(dets, [()] * 21, "does not flip")                           # the observable is not flipped
    o2 = list(obs)
    o2[3] = (0,)
    assert bad(dets, o2, "does not flip")                                  # flipped twice
    d2 = list(dets)
    d2[0] = (50, 49)
    assert bad(d2, obs, "position 0 touches 2")                            # an end that is not an edge to the boundary
    d3 = list(dets)
    d3[10], d3[11] = dets[11], dets[10]
    assert bad(d3, obs, "share")                                           # the same mechanisms in another order
    d4 = list(dets)
    d4[5] = (54, 99)
    assert bad(d4, obs, "share") and bad(d4, obs, "empty syndrome")        # a broken chain: the sum has events
    d5 = list(dets)
    d5[12] = (61, 62, 63)
    assert bad(d5, obs, "touches 3")
    o3 = list(obs)
    o3[2] = (1,)
    assert bad(dets, o3, "other than observable 0")
    # a closed loop of 21 edges is not a chain from boundary to boundary
    loop = [(i, (i + 1) % 21) for i in range(21)]
    assert K.chain_check(loop, obs)["ok"] is False


# ----------------------------------------------------------------------------
# PURE: the ledger
# ----------------------------------------------------------------------------

S6_LEDGER = os.path.join(INPUTS, K.LEDGER_S6_FILE)


def _refused_count(led, use, k, *words):
    before = (led.total(), dict(led.d["by_use"]), led.d["writes"])
    msg = _raises(AssertionError, lambda: led.count(use, k), "BUDGET GUARD", *words)
    assert (led.total(), dict(led.d["by_use"]), led.d["writes"]) == before, "a refused count changed the ledger"
    return msg


def test_pure_the_ledger_counts_first_by_use_and_never_passes_496708():
    out = _tmp()
    try:
        path = os.path.join(out, K.LEDGER_NAME)
        led, info = L.open_ledger(path, K.FAST_SHA256, S6_LEDGER, prior_dir=None, declared_runs=0)
        assert led.total() == 493165 and led.session_total() == 0 and info["prior"] == 493165 and L.part_refusal("a", info) is None
        assert _json(path)["prior_evaluations"] == 493165 and _json(path)["evaluations_started"] == 0
        assert led.room_for(K.U_CAND) == (148, "the 148 of the row of candidates_f64")
        # stop rule 2 is in the ledger (third text of the plan): one pass per basis, two in all, not one more
        led.count(K.U_RULE2, 1)
        led.count(K.U_RULE2, 1)
        _refused_count(led, K.U_RULE2, 1, "row of rule2_zero_syndrome")
        # the count is on disk BEFORE the pass: one write per count, read back from the file
        led.count(K.U_CAND, 8)
        d = _json(path)
        assert d["by_use"] == {K.U_RULE2: 2, K.U_CAND: 8} and d["evaluations_started"] == 10 and d["writes"] == 3
        led.count(K.U_CAND, 140)
        _refused_count(led, K.U_CAND, 1, "row of candidates_f64")           # the 149th candidate
        _raises(KeyError, lambda: led.room_for("search_screen"))
        _raises(KeyError, lambda: led.count("anything_else", 1))
        _refused_count(led, K.U_CAND, -1)
        # rule 4 on 3 hits: the rows plan one re-evaluation and two interval passes per hit
        for _ in range(3):
            uses = led.certificate_uses(3, False)
            assert uses == (K.U_REEVAL, K.U_R43)
            led.sub(uses[0]).start(1)
            led.sub(uses[1]).start(1)
            led.sub(uses[1]).start(1)
        assert led.used(K.U_REEVAL) == 3 and led.used(K.U_R43) == 6
        # a certificate made again (the memory guard cut it) is planned by no row: counted too, under its own uses,
        # within what the table leaves unused: 3,543 - 3,302 = 241
        uses = led.certificate_uses(3, True)
        assert uses == (K.U_REEVAL_AGAIN, K.U_R43_AGAIN) and led.unplanned_room() == 241
        # part A never takes the last 4 of the 241: they are part B's warm-up rows (plan section 3, fourth text)
        assert led.again_room() == 237 == led.search_side_room() and led.warmup_room() == 4
        led.count(uses[0], 1)
        led.count(uses[1], 2)
        assert led.unplanned_room() == 238 and led.again_room() == 234 and led.used(K.U_REEVAL) == 3
        # a fourth FIRST certificate when the list has 3 hits is not what the rows plan either
        assert led.certificate_uses(3, False) == (K.U_REEVAL_AGAIN, K.U_R43_AGAIN)
        assert led.reevaluation_use(3, False) == K.U_REEVAL_AGAIN and led.reevaluation_use(5, False) == K.U_REEVAL
        # when the 237 are used, a repeat has no pass left: None, and nothing is counted; the last 4 are still there
        led.count(K.U_R43_AGAIN, 232)
        assert led.again_room() == 2 and led.unplanned_room() == 6 and led.certificate_uses(3, True) is None
        _refused_count(led, K.U_R43_AGAIN, 3, "no row of the plan's table plans")
        assert led.reevaluation_use(3, True) == K.U_REEVAL_AGAIN
        led.count(K.U_REEVAL_AGAIN, 2)
        assert led.reevaluation_use(3, True) is None and led.again_room() == 0
        _refused_count(led, K.U_REEVAL_AGAIN, 1, "kept for part B")
        assert led.unplanned_room() == 4 == led.warmup_room() and led.room_for(K.U_WARMUP)[0] == 4
        # the rows of the others are untouched by all this: part B's 2,560 are still there
        assert led.room_for(K.U_NVIDIA)[0] == 2560 and led.room_for(K.U_R43)[0] == 290 and led.room_for(K.U_CONFIRM)[0] == 148
        # reopened: the same file, consistent with itself; another prior or other weights are refused
        again, _i = L.open_ledger(path, K.FAST_SHA256, S6_LEDGER)
        assert again.total() == led.total() == 493165 + 2 + 148 + 9 + 237
        _raises(RuntimeError, lambda: L.Ledger7(path, "other-weights", 493165), "another weight file")
        _raises(RuntimeError, lambda: L.Ledger7(path, K.FAST_SHA256, 493166), "prior")
        rep = again.report()
        assert rep["counted_by_session_7"] == 396 and rep["rows"]["reserves_touched"] is False
        # the rows of the plan's table in its order: rule 2, candidates, re-evaluations, R4.3, NVIDIA, the comparison;
        # then the fixed 241, and what can only be counted after being made (against reserve 1 of session 6)
        assert [r["at_most"] for r in rep["rows"]["rows"]] == [2, 148, 148, 296, 2560, 148, 241, 2050]
        assert [r["this_run"] for r in rep["rows"]["rows"]] == [2, 148, 3, 6, 0, 0, 237, 0]
        assert rep["rows"]["planned_at_most"] == 3302 and sum(r["at_most"] for r in rep["rows"]["rows"][:-1]) == 3543
        assert rep["rows"]["counted_after_being_made"] == 0 and rep["rows"]["reserve_2_touched"] is False
    finally:
        shutil.rmtree(out, ignore_errors=True)
    # every row full: exactly 3,543, the ledger at 496,708, and not one pass more under any use
    out = _tmp()
    try:
        led, _i = L.open_ledger(os.path.join(out, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER)
        for use, k in ((K.U_RULE2, 2), (K.U_CAND, 148), (K.U_REEVAL, 148), (K.U_R43, 296), (K.U_NVIDIA, 2560),
                       (K.U_CONFIRM, 148), (K.U_R43_AGAIN, 237), (K.U_WARMUP, 4)):
            led.count(use, k)
        assert 2 + 148 + 148 + 296 + 2560 + 148 == 3302 and 3302 + 237 + 4 == 3543
        assert led.session_total() == 3543 and led.total() == 496708 == K.GUARD_TOTAL
        assert 500000 - led.total() == 2692 + 600                          # the two reserves of session 6, untouched
        for use in K.ALL_USES:
            if use == K.U_AFTER:
                continue
            assert led.room_for(use)[0] == 0
            _refused_count(led, use, 1)
        # B1 (plan section 3): rows that the driver passed again by itself cannot be counted before; they are written
        # AFTER they were made, under their own use, against reserve 1 of session 6 -- at most 2,048, never reserve 2,
        # never the cap -- with a record in the same write
        _refused_count(led, K.U_AFTER, 1, "count_after_the_fact")
        assert led.room_for(K.U_AFTER)[0] == 2050
        w0 = _json(out, K.LEDGER_NAME)["writes"]
        assert led.count_after_the_fact(512, info={"what": {"rows_of_attempts_made_again_by_the_driver": 512}}) == (512, 0)
        d = _json(out, K.LEDGER_NAME)
        rec = d["records"][K.AFTER_RECORD_KEY]
        assert d["by_use"][K.U_AFTER] == 512 and d["writes"] == w0 + 1 and rec["rows_counted_after_being_made"] == 512
        assert "reserve 1" in rec["against"] and rec["rows_that_could_not_be_counted"] == 0 and rec["what"]
        assert led.total() == 496708 + 512 and led.ordinary_total() == 496708 and led.room_for(K.U_CAND)[0] == 0
        assert led.count_after_the_fact(2000) == (1538, 462)                # the bound of 2,050: the rest is said, not counted
        rec = _json(out, K.LEDGER_NAME)["records"][K.AFTER_RECORD_KEY]
        assert rec["rows_counted_after_being_made"] == 2050 and rec["rows_that_could_not_be_counted"] == 462
        assert led.total() == 496708 + 2050 == 498758 <= 500000 - 600 and led.count_after_the_fact(10) == (0, 10)
        rows = L.open_ledger(os.path.join(out, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER)[0].report()["rows"]
        assert rows["counted_after_being_made"] == 2050 == rows["reserve_1_used_for_rows_counted_after_being_made"]
        assert rows["reserves_touched"] is True and rows["reserve_2_touched"] is False and rows["counted_before_being_made"] == 3543
        # the hard assertion: the cap of rule 3 is never passed, whatever a table would allow
        wild = json.loads(json.dumps(K.LEDGER_TABLE))
        wild.update(after_bound=99999, reserve_1=99999, reserve_2=0)
        lw = L.Ledger7(os.path.join(out, "wild.json"), K.FAST_SHA256, 493165, table=wild)
        assert lw.count_after_the_fact(6835) == (6835, 0) and lw.total() == 500000
        assert lw.count_after_the_fact(1) == (0, 1) and lw.total() == 500000
        _raises(AssertionError, lambda: lw._apply({K.U_AFTER: 1}, None), "cap of rule 3")
        # a table that would let a row pass the guard: the guard of 496,708 still refuses
        loose = json.loads(json.dumps(K.LEDGER_TABLE))
        loose["row_caps"][K.U_NVIDIA] = 9999
        l2 = L.Ledger7(os.path.join(out, "loose.json"), K.FAST_SHA256, 493165, table=loose)
        l2.count(K.U_NVIDIA, 3543)
        _refused_count(l2, K.U_NVIDIA, 1, "496708")
        _refused_count(l2, K.U_CAND, 1, "496708")
        # records in the SAME write as the count; a refused count keeps neither
        l3 = L.Ledger7(os.path.join(out, "rec.json"), K.FAST_SHA256, 493165)
        l3.count(K.U_NVIDIA, 1280, records={K.PART_B_KEY: {"rows": 1280}})
        d = _json(out, "rec.json")
        assert d["records"][K.PART_B_KEY] == {"rows": 1280} and d["by_use"][K.U_NVIDIA] == 1280 and d["writes"] == 1
        _raises(AssertionError, lambda: l3.count(K.U_NVIDIA, 1281, records={"x": 1}), "BUDGET GUARD")
        assert "x" not in l3.records() and "x" not in _json(out, "rec.json")["records"]
        # part B reserves NVIDIA's rows, the comparison's own pass of my copy and the warm-up rows in ONE write --
        # all of it, or nothing
        l4 = L.Ledger7(os.path.join(out, "many.json"), K.FAST_SHA256, 493165)
        l4.count_many([(K.U_NVIDIA, 2560), (K.U_CONFIRM, 107), (K.U_WARMUP, 4)], records={K.PART_B_KEY: {"rows": 2560}})
        d = _json(out, "many.json")
        assert d["by_use"] == {K.U_NVIDIA: 2560, K.U_CONFIRM: 107, K.U_WARMUP: 4} and d["writes"] == 1
        assert d["evaluations_started"] == 2671 and d["records"][K.PART_B_KEY] == {"rows": 2560}
        assert l4.unplanned_room() == 237 == l4.again_room() and l4.warmup_room() == 0 and l4.room_for(K.U_CONFIRM)[0] == 41
        _raises(AssertionError, lambda: l4.count_many([(K.U_CONFIRM, 41), (K.U_WARMUP, 1)], records={"y": 1}),
                "BUDGET GUARD", "warm-up rows")                              # a fifth warm-up row
        _raises(AssertionError, lambda: l4.count_many([(K.U_CONFIRM, 42)]), "row of confirm_hits_my_copy")
        _raises(AssertionError, lambda: l4.count_many([(K.U_R43_AGAIN, 200), (K.U_REEVAL_AGAIN, 38)]),
                "no row of the plan's table plans")
        _raises(AssertionError, lambda: l4.count_many([(K.U_CONFIRM, 1), (K.U_AFTER, 1)]), "count_after_the_fact")
        _raises(KeyError, lambda: l4.count_many([(K.U_CONFIRM, 1), ("counted_apart", 1)]))
        _raises(KeyError, lambda: l4.count_many([("nvidia_rows_beyond_the_reserve", 1)]))    # the third text's use is gone
        assert _json(out, "many.json") == d and "y" not in l4.records()
        l4.count_many([(K.U_CONFIRM, 41), (K.U_R43_AGAIN, 237)])
        assert l4.unplanned_room() == 0 and l4.total() == 493165 + 2560 + 148 + 241 and _json(out, "many.json")["writes"] == 2
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_pure_the_prior_is_read_from_the_ledger_of_session_6_and_the_two_parts():
    out = _tmp()
    try:
        good = _json(S6_LEDGER)
        for key, value, word in (("evaluations_started", 47372, "493,165"), ("prior_evaluations", 445793, "493,165"),
                                 ("cap", 500001, "cap"), ("weights_sha256", "x", "weights")):
            bad = dict(good)
            bad[key] = value
            p = _dump(bad, out, "bad_%s.json" % (key,))
            _raises(K.Refused, lambda: L.base_prior_from_s6(p), word)
            _raises(K.Refused, lambda: L.open_ledger(os.path.join(out, "never.json"), K.FAST_SHA256, p))
        assert not os.path.exists(os.path.join(out, "never.json"))
        _raises(K.Refused, lambda: L.base_prior_from_s6(os.path.join(out, "absent.json")), "readable")
        # part A: its ledger after stop rule 2 (2), 148 candidates, 4 re-evaluations, 8 interval passes: 162
        a_dir = os.path.join(out, "a")
        os.makedirs(a_dir)
        led, info = L.open_ledger(os.path.join(a_dir, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER, declared_runs=0)
        for use, k in ((K.U_RULE2, 2), (K.U_CAND, 148), (K.U_REEVAL, 4), (K.U_R43, 8)):
            led.count(use, k)
        # part B without the files of part A, or without its declaration: refused
        assert "ledger of part A" in L.part_refusal("b", info)
        _raises(K.Refused, lambda: L.read_prior(os.path.join(out, "nowhere"), 1, K.FAST_SHA256), "absent")
        prior = os.path.join(out, K.PRIOR_DIR_NAME)
        os.makedirs(prior)
        _dump({}, prior, K.HITS_FILE)
        _raises(K.Refused, lambda: L.read_prior(prior, 0, K.FAST_SHA256), "not its ledger")
        shutil.copyfile(os.path.join(a_dir, K.LEDGER_NAME), os.path.join(prior, K.LEDGER_NAME))
        p0, i0 = L.read_prior(prior, 0, K.FAST_SHA256)                       # present, not declared: counted, and said
        assert p0 == 493165 + 162 and "note" in i0 and "later run" in L.part_refusal("b", i0)
        _raises(K.Refused, lambda: L.read_prior(prior, 2, K.FAST_SHA256), "declares 2")
        _raises(K.Refused, lambda: L.read_prior(prior, 1, "other-weights"), "not a session-7 ledger")
        # part B with the files of part A: the prior is 493,165 + part A's passes, by use
        b_dir = os.path.join(out, "b")
        os.makedirs(b_dir)
        lb, ib = L.open_ledger(os.path.join(b_dir, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER, prior_dir=prior, declared_runs=1)
        assert L.part_refusal("b", ib) is None and "first run" in L.part_refusal("a", ib)
        assert lb.total() == 493327 and lb.session_total() == 162 and lb.used(K.U_CAND) == 148 and lb.started == 0
        assert lb.room_for(K.U_CAND)[0] == 0 and lb.room_for(K.U_NVIDIA)[0] == 2560 and lb.room_for(K.U_RULE2)[0] == 0
        _refused_count(lb, K.U_CAND, 1)                                      # part B evaluates no candidate
        # NVIDIA's rows, the comparison's own pass on 4 distinct hits and 4 warm-up rows, in one write with the record
        lb.count_many([(K.U_NVIDIA, 2560), (K.U_CONFIRM, 4), (K.U_WARMUP, 4)], records={K.PART_B_KEY: {"rows": 2560, "utc": "t"}})
        assert lb.total() == 493165 + 162 + 2568 <= K.GUARD_TOTAL and _json(b_dir, K.LEDGER_NAME)["writes"] == 1
        _refused_count(lb, K.U_NVIDIA, 1, "row of nvidia_rows")
        rows = lb.report()["rows"]
        assert rows["counted_in_the_earlier_run"] == 162 and rows["counted_in_this_run"] == 2568
        # a part A whose candidates are not all counted: part B does not start
        short = dict(ib, by_use_in_prior={K.U_CAND: 147})
        assert "147" in L.part_refusal("b", short)
        # after part B: its ledger records it, and a run that carries that ledger is a third run, whatever its part
        third = os.path.join(out, "third")
        os.makedirs(third)
        shutil.copyfile(os.path.join(b_dir, K.LEDGER_NAME), os.path.join(third, K.LEDGER_NAME))
        _p3, i3 = L.read_prior(third, 2, K.FAST_SHA256)
        assert i3["earlier_runs"] == 2
        for part in K.PARTS:
            assert "refuse another" in L.part_refusal(part, i3)
        assert "'a' or 'b'" in L.part_refusal("c", info)
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ----------------------------------------------------------------------------
# PURE: made-up outcomes, the order of rule 4, the two proofs, the sentences, the exit codes
# ----------------------------------------------------------------------------

def _made_up_results(cands, hits=None, pm_wrong=(), evaluated=None):
    """Result records as the candidates step writes them, for made-up outcomes.  hits: {candidate id: the p keys at
    which it is a hit}; pm_wrong: ids on which PyMatching alone is wrong (and the pipeline right) at p = 0.006."""
    hits = hits or {}
    out = []
    for n, c in enumerate(cands):
        if evaluated is not None and n >= evaluated:
            break
        per_p = {}
        for q in K.PS_KEYS:
            h = q in (hits.get(c["id"]) or ())
            pm_ok = not (c["id"] in pm_wrong and q == "0.006")
            per_p[q] = {"pymatching_alone": 1 if pm_ok else 0, "pipeline": 0 if h else 1, "pymatching_alone_correct": pm_ok,
                        "pipeline_f64_correct": not h, "HIT": h, "both_wrong": False}
        hit = K.is_hit(per_p)
        out.append({"id": c["id"], "family": c["family"], "basis": c["basis"], "file_index": c["file_index"],
                    "record": c["record"], "n_faults": c["n_faults"], "positions": c["positions"],
                    "members": sorted(1000 + p for p in c["positions"]), "prediction": c["prediction"],
                    "source": c["source"], "obs": 1, "symptom_weight": 6, "events_s": [1, 2, 3, 4, 5, 6],
                    "residual_weight": 2, "events_sp": [1, 2], "pre_L": 0, "n_accepted_proposals": 4,
                    "margin_f64": 0.01 if c["id"] in hits else 0.5 + 0.001 * n, "per_p": per_p, "hit": hit,
                    "outcome": K.PREDICT_FAILS if hit else K.PREDICT_NOT,
                    "prediction_holds": (K.PREDICT_FAILS if hit else K.PREDICT_NOT) == c["prediction"]})
    return out


def _made_up_rule4(hits, r43=None, r44=None):
    """r43_results.json and r44_results.json for made-up certificates: r43 {hit id: True / False / None} (default
    True); r44 {(hit id, p key): True / False / None} (default True)."""
    r43, r44 = r43 or {}, r44 or {}
    items43, items44, verdicts = [], {}, {}
    for h in hits:
        hid = K.hit_id(K.D, h)
        v = r43.get(hid, True)
        items43.append({"id": hid, "r43": {"holds": v, "reason": None if v is not None else "not reached: made up",
                                           "min_margin_over_radius": 12.5},
                        "reevaluation": {"members": h["members"], "events_s": [1, 2, 3, 4, 5, 6], "obs": 1,
                                         "per_p": dict((q, {"hit": h["per_p"][q]["HIT"]}) for q in K.PS_KEYS)}})
        items44[hid] = {}
        for q in K.PS_KEYS:
            w = r44.get((hid, q), True)
            items44[hid][q] = {"holds": w, "decided": w is not None, "reason": None if w is not None else "more events (made up)",
                               "a2": {"verdict": "below"} if w is not None else None}
            if w is not None:
                verdicts["below"] = verdicts.get("below", 0) + 1
    return ({"items": items43, "n_hits": len(hits), "certified": sum(1 for e in items43 if e["r43"]["holds"] is True)},
            {"items": items44, "n_hits": len(hits), "a2": {"verdicts": verdicts, "not_reached": 0, "errors": 0}})


def _folder_a(out, cands, results, r43=None, r44=None, complete=True, rule2=False, rounds=(1,)):
    """A made-up output folder of part A (the files the summary reads).  Returns the hits in the order of rule 4."""
    hits = K.rule4_order([K.hit_record(r) for r in results if r["hit"]])
    cd = K.cand_dir(out)
    _dump({"passed": True, "rule2": {"fires": bool(rule2), "decisions_on": {"X": int(rule2), "Z": 0}},
           "bases": dict((b, {"circuit_sha256": K.CIRCUITS_D21[b], "num_mechanisms": K.N_MECH_D21[b],
                              "path_1": {"mechanisms": list(range(21)), "rounds": list(rounds)}}) for b in XZ)},
          cd, K.GATE_FILE)
    stamp = {"plan_sha256": K.PLAN7_SHA256, "candidates_file_sha256": K.INPUT_FILES[K.CANDIDATES_FILE]}
    _dump(dict(stamp, results=results, complete=bool(complete), n_evaluated=len(results), n_hits=len(hits)), cd, K.RESULTS_FILE)
    _dump(dict(stamp, hits=hits, order=[K.hit_id(K.D, h) for h in hits], complete=bool(complete), n_hits=len(hits)),
          cd, K.HITS_FILE)
    if hits:
        d43, d44 = _made_up_rule4(hits, r43, r44)
        _dump(d43, out, "rule4", "r43_results.json")
        _dump(d44, out, "rule4", "r44_results.json")
    led, _i = L.open_ledger(os.path.join(out, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER)
    for use, k in ((K.U_RULE2, 2), (K.U_CAND, len(results)), (K.U_REEVAL, len(hits)), (K.U_R43, 2 * len(hits))):
        if k and led.used(use) == 0:
            led.count(use, k)
    return hits


def _sentences(S):
    return dict((s["id"], s) for s in S["readings"]["sentences"])


def _args(**kw):
    base = dict(stop_code="", status="made up", reason="", rules_sha="", plan_sha="", code_hash="", gpu="", minutes="",
                declared="", steps_tsv=None, flags=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _first(cands, fam, basis=None, n=1, size=None):
    got = [c for c in cands if c["family"] == fam and (basis is None or c["basis"] == basis)
           and (size is None or c["n_faults"] == size)]
    return got[:n]


def test_pure_the_order_of_rule_4_and_the_two_proofs():
    cands, _info = _candidates()
    pick = (_first(cands, "P21-T", "Z", 2, 8) + _first(cands, "P21-E2", "X", 2) + _first(cands, "P21-E1", "Z", 2)
            + _first(cands, "P21-CTRL", "Z", 1) + _first(cands, "P21-T", "X", 1, 7) + _first(cands, "P21-E1", "X", 1))
    res = _made_up_results(cands, hits=dict((c["id"], ("0.006", "0.003")) for c in pick))
    hits = [K.hit_record(r) for r in res if r["hit"]]
    order = K.rule4_order(list(reversed(hits)))
    # written again: number of faults, then basis X before Z, then the order of the file
    want = sorted(hits, key=lambda h: (h["n_faults"], 0 if h["basis"] == "X" else 1, h["file_index"]))
    assert [h["id"] for h in order] == [h["id"] for h in want] and len(order) == 9
    assert [h["n_faults"] for h in order] == sorted(h["n_faults"] for h in order) and order[0]["family"] == "P21-CTRL"
    sevens = [h for h in order if h["n_faults"] == 7]
    assert [h["basis"] for h in sevens] == ["X", "X", "Z", "Z"]              # E1 X and T X (file order), then E1 Z twice
    assert [h["family"] for h in sevens[:2]] == ["P21-E1", "P21-T"] and sevens[0]["file_index"] < sevens[1]["file_index"]
    assert all(K.hit_id(K.D, h) == "d21:%s:%d" % (h["basis"], h["file_index"]) for h in order)
    # the two proofs at one p
    assert K.two_proofs(False, True, True) is None                         # not a hit at this p: nothing to prove
    assert K.two_proofs(True, True, True) is True
    assert K.two_proofs(True, False, True) is False and K.two_proofs(True, True, False) is False
    assert K.two_proofs(True, False, None) is False and K.two_proofs(True, None, False) is False
    assert K.two_proofs(True, None, True) == "not decided" == K.two_proofs(True, True, None) == K.two_proofs(True, None, None)
    # R4.2: nothing counts as held before the outcome 'ran' (the strict reading)
    assert K.r42_step(K.R42_RAN, True) == (True, None) and K.r42_step(K.R42_RAN, False)[0] is False
    for oc in (K.R42_NOT_DECIDED, K.R42_HARD, None):
        assert K.r42_step(oc, True)[0] is None and "not decided" in K.r42_step(oc, True)[1]
    assert K.r42_outcome(True, True, 0, True, 30)[0] == K.R42_RAN and K.r42_outcome(True, True, 0, True, 0)[0] == K.R42_RAN
    assert K.r42_outcome(True, True, 124, True, 30)[0] == K.R42_NOT_DECIDED    # a dump cut after its first case
    assert K.r42_outcome(True, True, 0, True, 30, problems=["x"])[0] == K.R42_NOT_DECIDED
    assert K.r42_outcome(True, True, 0, True, 1)[0] == K.R42_HARD and K.r42_outcome(False, False, None, False, None)[0] == K.R42_NOT_DECIDED
    assert K.nvidia_rows({"X": 3, "Z": 0}) == (["X"], 256, 1280) and K.nvidia_rows({"X": 77, "Z": 71}) == (["X", "Z"], 256, 2560)
    assert K.nvidia_rows({"X": 0, "Z": 0}) == ([], 0, 0)
    # verdicts: a hit only at p = 0.003 has nothing to prove at 0.006; R4.3 fails for one; R4.4 undecided for one
    h0, h1, h2 = order[0], order[1], order[2]
    h0["per_p"]["0.006"]["HIT"] = False
    d43, d44 = _made_up_rule4(order, {K.hit_id(K.D, h1): False}, {(K.hit_id(K.D, h2), "0.003"): None})
    vs = K.verdicts(order, dict((e["id"], e) for e in d43["items"]), d44["items"], None)
    assert vs[0]["per_p"]["0.006"]["two_proofs"] is None and vs[0]["two_proofs_at"] == ["0.003"]
    assert vs[1]["two_proofs_at"] == [] and vs[1]["per_p"]["0.006"]["two_proofs"] is False and vs[1]["not_decided_at"] == []
    assert vs[2]["two_proofs_at"] == ["0.006"] and vs[2]["not_decided_at"] == ["0.003"]
    assert all(v["certified_at_p0.006"] is False and v["per_p"]["0.006"]["R4.2"] is None for v in vs)   # part A
    assert vs[0]["per_p"]["0.006"]["certified"] is None and vs[2]["per_p"]["0.006"]["certified"] == "not decided"
    # without any file of rule 4 every hit is 'not decided'
    v0 = K.verdicts(order, {}, {}, None)
    assert all(v["two_proofs_at"] == [] for v in v0) and v0[1]["not_decided_at"] == ["0.006", "0.003"]
    # a re-evaluation that does not find the hit again takes the hit away at that p (and is visible)
    d43["items"][3]["reevaluation"]["per_p"]["0.006"]["hit"] = False
    v3 = K.verdicts(order, dict((e["id"], e) for e in d43["items"]), d44["items"], None)[3]
    assert v3["per_p"]["0.006"]["hit"] is False and v3["per_p"]["0.006"]["hit_in_the_candidates_step"] is True


def test_pure_the_sentences_and_the_exit_code_of_part_a_on_made_up_outcomes():
    cands, _info = _candidates()
    out = _tmp()
    try:
        # (1) all zero: no candidate fails
        a = os.path.join(out, "zero")
        _folder_a(a, cands, _made_up_results(cands))
        code, S = SUM.build(a, "a", args=_args(), inputs_dir=INPUTS)
        s = _sentences(S)
        assert code == 0 == S["exit_code"] and S["n_hits"] == 0 and sorted(s) == ["S7.%02d" % (i,) for i in range(1, 11)]
        assert s["S7.01"]["applies"] and "Of the 41 sets of seven faults" in s["S7.01"]["text"] and "0 are failing sets" in s["S7.01"]["text"]
        assert ("Of the 25 failing sets of our double-precision copy at d = 17, 14 of them certified there, placed at "
                "d = 21") in s["S7.01"]["text"] and "not added up" in s["S7.01"]["text"]
        assert "bookkeeping and are not quoted" in s["S7.01"]["text"] and "are 12 distinct patterns" in s["S7.01"]["text"]
        # per source (plan S7.01): the 41 sources, 12 patterns computed from the file, control / seven / eight
        assert len(S["per_source"]) == 41 and S["source_patterns"] == 12
        assert all(r["control"] == r["seven"] == r["eight"] == "does not fail" and len(r["pattern"]) == 6 for r in S["per_source"])
        assert all(7 in r["pattern"] and 8 in r["pattern"] for r in S["per_source"])    # the eighth and ninth edge
        assert s["S7.08"]["text"].startswith("Part B is the one further run of this plan: it evaluates no candidate and "
                                             "decides R4.2 at p = 0.006 only.") and "stays not decided" in s["S7.08"]["text"]
        assert not s["S7.09"]["applies"] and not s["S7.10"]["applies"] and "not a search by enumeration" in S["what_this_session_is"]
        assert K.INPUT_FILES[K.CANDIDATES_FILE] in s["S7.01"]["text"]
        assert s["S7.02"]["applies"] and "Of the 41 control sets of six faults, predicted not to fail, 0 fail." in s["S7.02"]["text"]
        assert not s["S7.03"]["applies"]
        assert s["S7.04"]["applies"] and "(0 of 107)" in s["S7.04"]["text"]
        assert s["S7.05"]["applies"] and "no failing set with the two proofs" in s["S7.05"]["text"] and "No law in d is fitted" in s["S7.05"]["text"]
        assert s["S7.06"]["applies"] and s["S7.07"]["applies"] and s["S7.08"]["applies"]
        assert S["tables"]["P21-T"]["X"]["candidates"] == 10 and S["tables"]["P21-T"]["Z"]["evaluated"] == 15
        assert S["ledger"]["total_of_rule_3"] == 493165 + 2 + 148 and S["ledger"]["reserves_touched"] is False
        assert S["ledger"]["rows"][0]["this_run"] == 2 and S["ledger"]["rows"][0]["keys"] == [K.U_RULE2]
        assert "counted_apart" in S and S["counted_apart"].startswith("nothing")

        # (2) some predicted sets fail and satisfy the two proofs; one control fails; one hit is not decided
        e1 = _first(cands, "P21-E1", "X", 3)
        e2 = _first(cands, "P21-E2", "Z", 2)
        tt = _first(cands, "P21-T", "Z", 2, 8)
        ct = _first(cands, "P21-CTRL", "X", 1)
        hits = dict((c["id"], ("0.006", "0.003")) for c in e1 + e2 + tt + ct)
        hits[e1[2]["id"]] = ("0.003",)
        res = _made_up_results(cands, hits=hits)
        b = os.path.join(out, "some")
        order = _folder_a(b, cands, res)
        hid = lambda c: "d21:%s:%d" % (c["basis"], c["file_index"])
        shutil.rmtree(os.path.join(b, "rule4"))
        d43, d44 = _made_up_rule4(order, {hid(e2[0]): False, hid(tt[1]): None}, {(hid(e1[1]), "0.006"): False})
        _dump(d43, b, "rule4", "r43_results.json")
        _dump(d44, b, "rule4", "r44_results.json")
        code, S = SUM.build(b, "a", args=_args(), inputs_dir=INPUTS)
        s = _sentences(S)
        assert code == 21 and S["n_hits"] == 8 and S["hits_with_the_two_proofs"] == 6 and S["hits_certified_at_p0.006"] == 0
        t = S["tables"]
        assert (t["P21-E1"]["all"]["hits"], t["P21-E1"]["all"]["hits_p0.006"], t["P21-E1"]["all"]["hits_p0.003"]) == (3, 2, 3)
        assert (t["P21-E1"]["all"]["two_proofs"], t["P21-E1"]["all"]["two_proofs_p0.006"]) == (3, 1)
        assert (t["P21-E2"]["all"]["hits"], t["P21-E2"]["all"]["two_proofs"]) == (2, 1)        # R4.3 fails for one
        assert (t["P21-T"]["all"]["hits"], t["P21-T"]["all"]["two_proofs"], t["P21-T"]["all"]["not_decided"]) == (2, 1, 1)
        assert t["P21-CTRL"]["all"]["hits"] == 1 == t["P21-CTRL"]["X"]["hits"] and t["P21-CTRL"]["Z"]["hits"] == 0
        assert "3 are failing sets of our implementation (a hit at p = 0.006: 2; at p = 0.003: 3); 3 satisfy the two proofs" in s["S7.01"]["text"]
        assert "part A: NVIDIA's code has not run" in s["S7.01"]["text"]
        assert "predicted not to fail, 1 fail." in s["S7.02"]["text"] and "AGAINST the prediction" in s["S7.02"]["text"]
        assert s["S7.03"]["applies"] and "has 6 faults" in s["S7.03"]["text"] and "NOT certified" in s["S7.03"]["text"]
        assert "NOT SAID" in s["S7.03"]["text"] and "10.5" in s["S7.03"]["text"]
        assert "against the prediction (S7.02)" in s["S7.03"]["text"]          # the set of six faults is a control
        # the control of the first source fails: its seven-fault set fails for a reason the rule did not give
        assert t["P21-E1"]["all"]["hits_whose_control_fails"] == 1 and t["P21-E2"]["all"]["hits_whose_control_fails"] == 0
        assert "COUNTED APART: 1 of these failing sets have a control that fails too" in s["S7.01"]["text"]
        src0 = [r for r in S["per_source"] if r["source"] == ct[0]["source"]][0]
        assert (src0["control"], src0["seven"], src0["eight"]) == ("fails", "fails", "does not fail")
        assert sum(1 for r in S["per_source"] if r["control"] == "fails") == 1
        assert not s["S7.04"]["applies"] and "6 (the two proofs, not certified)" in s["S7.05"]["text"]
        assert "P21-E1: 3 of 41; P21-E2: 2 of 41; P21-T: 2 of 25" in s["S7.05"]["text"]
        assert len(S["not_decided"]) == 2 and any("R4.3" in x for x in S["not_decided"])    # tt[1] at both p
        assert [v["id"] for v in S["hits"]] == [K.hit_id(K.D, h) for h in order]
        # the same without the proofs that hold: hits, none with the two proofs -> 20; with one undecided -> 14
        d43n, d44n = _made_up_rule4(order, dict((K.hit_id(K.D, h), False) for h in order))
        _dump(d43n, b, "rule4", "r43_results.json")
        code, S = SUM.build(b, "a", args=_args(), inputs_dir=INPUTS)
        assert code == 20 and S["hits_with_the_two_proofs"] == 0 and not _sentences(S)["S7.03"]["applies"]
        d43n["items"][0]["r43"]["holds"] = None
        _dump(d43n, b, "rule4", "r43_results.json")
        assert SUM.build(b, "a", args=_args(), inputs_dir=INPUTS)[0] == 14
        os.remove(os.path.join(b, "rule4", "r43_results.json"))                # R4.3 never ran: every hit not decided
        assert SUM.build(b, "a", args=_args(), inputs_dir=INPUTS)[0] == 14

        # (3) only controls fail: S7.04 applies (0 of 107) and S7.02 reports them against the prediction
        c3 = os.path.join(out, "controls")
        _folder_a(c3, cands, _made_up_results(cands, hits=dict((c["id"], ("0.006",)) for c in _first(cands, "P21-CTRL", None, 5))))
        code, S = SUM.build(c3, "a", args=_args(), inputs_dir=INPUTS)
        s = _sentences(S)
        assert code == 21 and "predicted not to fail, 5 fail." in s["S7.02"]["text"] and s["S7.04"]["applies"]
        assert s["S7.03"]["applies"] and "has 6 faults" in s["S7.03"]["text"]

        # (4) PyMatching alone wrong on a candidate, or path 1 not in round 1: S7.06 does not apply as written
        d4 = os.path.join(out, "pm")
        _folder_a(d4, cands, _made_up_results(cands, pm_wrong=(cands[5]["id"],)))
        code, S = SUM.build(d4, "a", args=_args(), inputs_dir=INPUTS)
        assert code == 0 and not _sentences(S)["S7.06"]["applies"] and "TO BE READ BY THE COORDINATOR" in _sentences(S)["S7.06"]["text"]
        assert S["tables"][cands[5]["family"]]["all"]["pymatching_alone_wrong"] == 1
        d5 = os.path.join(out, "rounds")
        _folder_a(d5, cands, _made_up_results(cands), rounds=(1, 2))
        assert not _sentences(SUM.build(d5, "a", args=_args(), inputs_dir=INPUTS)[1])["S7.06"]["applies"]

        # (5) the candidates step was cut: nothing is given as a result, exit 14
        e5 = os.path.join(out, "cut")
        _folder_a(e5, cands, _made_up_results(cands, evaluated=100), complete=False)
        code, S = SUM.build(e5, "a", args=_args(), inputs_dir=INPUTS)
        s = _sentences(S)
        assert code == 14 and not s["S7.01"]["applies"] and not s["S7.04"]["applies"] and S["candidates"]["evaluated"] == 100
        assert "100 of the 148" in S["not_decided"][0]

        # (6) stops: the run script's code, stop rule 2, a defect
        for stop, want in (("10", 10), ("13", 13), ("11", 11)):
            code, S = SUM.build(a, "a", args=_args(stop_code=stop), inputs_dir=INPUTS)
            assert code == want and S["readings"]["not_decided"] and sorted(_sentences(S)) == ["S7.07", "S7.08", "S7.10"]
            assert not _sentences(S)["S7.10"]["applies"]                       # part A: no hard check of NVIDIA's code
        f6 = os.path.join(out, "rule2")
        _folder_a(f6, cands, [], complete=False, rule2=True)
        assert SUM.build(f6, "a", args=_args(), inputs_dir=INPUTS)[0] == 11
        g6 = os.path.join(out, "defect")
        _folder_a(g6, cands, [], complete=False)
        _dump({"defect": "path 1 is not a chain"}, g6, "DEFECT_candidates.json")
        assert SUM.build(g6, "a", args=_args(), inputs_dir=INPUTS)[0] == 13
        # the pure rule, apart from the files
        assert K.exit_code_a(None, True, []) == 0 and K.exit_code_a(None, False, []) == 14 and K.exit_code_a(13, True, []) == 13
        # the files: strict JSON, and a text that names every sentence with 'applies' or 'does not apply'
        code, S = SUM.summarize(b, _args(), "a", inputs_dir=INPUTS, quiet=True)
        _strict_json(os.path.join(b, K.SUMMARY_A_JSON))
        text = _text(b, K.SUMMARY_A_TXT)
        for i in range(1, 11):
            assert ("S7.%02d [applies]" % (i,) in text) or ("S7.%02d [does not apply]" % (i,) in text), i
        assert "LEDGER OF RULE 3" in text and "exit code    : %d" % (code,) in text and "HITS (8)" in text
        assert "PER SOURCE" in text and "<- its control fails: counted apart" in text and "bookkeeping, not quoted" in text
        assert "not a search by enumeration or by sampling" in text and "counted apart: nothing" in text
        assert "PASSES COUNTED AFTER BEING MADE" not in text
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_pure_part_b_certified_at_p_0_006_and_its_exit_codes():
    cands, _info = _candidates()
    out = _tmp()
    try:
        e2 = _first(cands, "P21-E2", "X", 2)
        tt = _first(cands, "P21-T", "Z", 2, 7)
        e1 = _first(cands, "P21-E1", "Z", 1)
        hits = dict((c["id"], ("0.006", "0.003")) for c in e2 + tt)
        hits[e1[0]["id"]] = ("0.003",)                                         # a hit at p = 0.003 only: never sent
        a = os.path.join(out, "a")
        order = _folder_a(a, cands, _made_up_results(cands, hits=hits))
        code_a, S_a = SUM.summarize(a, _args(), "a", inputs_dir=INPUTS, quiet=True)
        assert code_a == 21
        # what travels: part A's files, flat, in session7_prior/
        prior = os.path.join(out, K.PRIOR_DIR_NAME)
        os.makedirs(prior)
        for name, src in ((K.LEDGER_NAME, a), (K.HITS_FILE, K.cand_dir(a)), (K.RESULTS_FILE, K.cand_dir(a)),
                          (K.GATE_FILE, K.cand_dir(a)), ("r43_results.json", os.path.join(a, "rule4")),
                          ("r44_results.json", os.path.join(a, "rule4")), (K.SUMMARY_A_JSON, a)):
            shutil.copyfile(os.path.join(src, name), os.path.join(prior, name))
        assert all(os.path.isfile(os.path.join(prior, n)) for n in K.PRIOR_REQUIRED)
        sent = [h for h in order if h["per_p"]["0.006"]["HIT"]]
        assert len(sent) == 4 and len(order) == 5
        b = os.path.join(out, "b")
        nd = K.nvidia_dir(b)
        meta = {"bases": ["X", "Z"], "n_rows": 256,
                "rows": dict((bb, [{"record": h["record"], "members": h["members"]} for h in sent if h["basis"] == bb]) for bb in XZ)}
        _dump(meta, nd, "%s_hits_for_nvidia.json" % (K.NVIDIA_TAG,))
        _dump({"run": True, "ledger_reserved": 2560, "ledger_reserved_confirm": 4, "ledger_reserved_warmup": 4,
               "records_say": {"at_most_run_by_use": {K.U_NVIDIA: 2560, K.U_CONFIRM: 4, K.U_WARMUP: 4},
                               "reserved_by_use": {K.U_NVIDIA: 2560, K.U_CONFIRM: 4, K.U_WARMUP: 4}},
               "counted_after_the_fact": {}}, nd, "nvidia_plan.json")
        lb, ib = L.open_ledger(os.path.join(b, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER, prior_dir=prior, declared_runs=1)
        assert L.part_refusal("b", ib) is None
        lb.count_many([(K.U_NVIDIA, 2560), (K.U_CONFIRM, 4), (K.U_WARMUP, 4)], records={K.PART_B_KEY: {"rows": 2560}})

        def confirm(values, hard=()):
            return {"exit_code": 30, "hard": list(hard), "hits": dict(
                (bb, [{"record": h["record"], "members": h["members"],
                       "per_p": {"0.006": {"confirmed_as_shipped": values.get(h["id"], True)}}}
                      for h in sent if h["basis"] == bb]) for bb in XZ)}

        run = lambda: SUM.build(b, "b", args=_args(), prior_dir=prior, inputs_dir=INPUTS)
        # (a) R4.2 ran: three confirmed, one not -> three certified at p = 0.006; exit 21
        _dump({"outcome": K.R42_RAN, "reasons": []}, nd, "r42_outcome.json")
        _dump(confirm({sent[1]["id"]: False}), nd, "confirm_nvidia", "confirm_summary.json")
        code, S = run()
        s = _sentences(S)
        assert code == 21 and S["hits_certified_at_p0.006"] == 3 and S["r42"]["hits_sent"] == 4 and S["n_hits"] == 5
        by = dict((v["candidate"], v) for v in S["hits"])
        assert by[sent[0]["id"]]["per_p"]["0.006"]["certified"] is True and by[sent[1]["id"]]["per_p"]["0.006"]["certified"] is False
        assert by[e1[0]["id"]]["per_p"]["0.006"]["certified"] is None and by[e1[0]["id"]]["certified_at_p0.006"] is False
        assert by[e1[0]["id"]]["two_proofs_at"] == ["0.003"]                   # at p = 0.003: the two proofs, no more
        assert sum(S["tables"][f]["all"]["certified_p0.006"] for f in K.FAMILIES) == 3
        assert s["S7.03"]["applies"] and "certified at p = 0.006: R4.2, R4.3 and R4.4 hold" in s["S7.03"]["text"]
        assert "are certified at p = 0.006" in s["S7.01"]["text"] and "part A:" not in s["S7.01"]["text"]
        assert "Part B is the one further run of this plan" in s["S7.08"]["text"] and "(certified at p = 0.006)" in s["S7.05"]["text"]
        assert S["ledger"]["total_of_rule_3"] == 493165 + 2 + 148 + 5 + 10 + 2568 and S["ledger"]["counted_in_this_run"] == 2568
        assert [r["this_run"] for r in S["ledger"]["rows"]] == [0, 0, 0, 0, 2560, 4, 4, 0]
        assert [r["earlier_run"] for r in S["ledger"]["rows"]] == [2, 148, 5, 10, 0, 0, 0, 0]
        # S7.09: R4.2 ran -> "agreed ... on the N hit rows compared", never "was validated"; S7.10 does not apply
        assert s["S7.09"]["applies"] and "on the 512 hit rows compared (circuit, network input, decisions)" in s["S7.09"]["text"]
        assert "NOT 'was validated at d = 21'" in s["S7.09"]["text"] and not s["S7.10"]["applies"]
        # M1: the hit on which R4.2 ran and does NOT hold is reported apart: its own cell, its own list, never S7.03
        assert by[sent[1]["id"]]["r42_does_not_hold"] is True and by[sent[0]["id"]]["r42_does_not_hold"] is False
        assert sum(S["tables"][f]["all"]["r42_does_not_hold"] for f in K.FAMILIES) == 1
        assert [r["candidate"] for r in S["reported_apart_r42_does_not_hold"]] == [sent[1]["id"]]
        assert "REPORTED APART, not in this sentence: 1 failing set(s)" in s["S7.03"]["text"]
        assert "REPORTED APART: 1 failing set(s) of our double-precision copy, with the two proofs, that NVIDIA's code as " \
               "shipped does not reproduce" in s["S7.01"]["text"]
        # none confirmed: R4.2 ran and certifies nothing -> 20; the four refuted sets never enter S7.03 or S7.05, which
        # are left with the one set that has the two proofs at p = 0.003 and on which R4.2 was not decided
        _dump(confirm(dict((h["id"], False) for h in sent)), nd, "confirm_nvidia", "confirm_summary.json")
        code, S = run()
        s = _sentences(S)
        assert code == 20 and S["hits_certified_at_p0.006"] == 0 and S["hits_with_the_two_proofs"] == 5
        assert len(S["reported_apart_r42_does_not_hold"]) == 4 and "REPORTED APART, not in this sentence: 4" in s["S7.03"]["text"]
        assert s["S7.03"]["applies"] and "has 7 faults" in s["S7.03"]["text"] and "R4.2 was not decided for it" in s["S7.03"]["text"]
        assert "7 (the two proofs, not certified)" in s["S7.05"]["text"]
        # with ONLY refuted sets left, S7.03 does not apply and the list of S7.05 has no set
        only = [v for v in S["hits"] if v["r42_does_not_hold"]]
        s_only = dict((x["id"], x) for x in K.readings({"part": "b", "tables": S["tables"], "verdicts": only,
                                                         "r42": {"outcome": K.R42_RAN}})["sentences"])
        assert not s_only["S7.03"]["applies"] and "REPORTED APART" in s_only["S7.03"]["text"]
        assert "no failing set with the two proofs in this session" in s_only["S7.05"]["text"]
        # (c) not decided: an incomplete dump certifies nothing, whatever the comparison says of the cases that ran
        _dump({"outcome": K.R42_NOT_DECIDED, "reasons": ["the dump ended with exit code 124"]}, nd, "r42_outcome.json")
        _dump(confirm({}), nd, "confirm_nvidia", "confirm_summary.json")
        code, S = run()
        s = _sentences(S)
        assert code == 14 and S["hits_certified_at_p0.006"] == 0 and len(S["not_decided"]) == 4
        assert all(v["per_p"]["0.006"]["R4.2"] is None for v in S["hits"])
        assert any(v["per_p"]["0.006"].get("r42_information", {}).get("confirmed_as_shipped") is True for v in S["hits"])
        assert "R4.2 is 'not decided'" in s["S7.01"]["text"] and "NOT certified" in s["S7.03"]["text"]
        os.remove(os.path.join(nd, "r42_outcome.json"))                        # no outcome recorded at all: the same
        assert run()[0] == 14
        # (b) a hard check failed: everything stops, 11
        _dump({"outcome": K.R42_HARD, "reasons": ["x"]}, nd, "r42_outcome.json")
        code, S = run()
        s = _sentences(S)
        assert code == 11 and sorted(s) == ["S7.07", "S7.08", "S7.10"] and s["S7.10"]["applies"]
        assert "the paper withdraws them until the difference is understood" in s["S7.10"]["text"]
        assert "no failing set among 100,000 candidates of two to four faults" in s["S7.10"]["text"]
        _dump({"outcome": K.R42_RAN, "reasons": []}, nd, "r42_outcome.json")
        _dump(confirm({}, hard=["the circuit differs"]), nd, "confirm_nvidia", "confirm_summary.json")
        assert run()[0] == 11
        # a stop of the run script (10, 13) and the pure rule
        _dump(confirm({}), nd, "confirm_nvidia", "confirm_summary.json")
        assert SUM.build(b, "b", args=_args(stop_code="10"), prior_dir=prior, inputs_dir=INPUTS)[0] == 10
        assert SUM.build(b, "b", args=_args(stop_code="13"), prior_dir=prior, inputs_dir=INPUTS)[0] == 13
        assert K.exit_code_b(None, []) == 14 and K.exit_code_b(10, []) == 10
        code, S = SUM.summarize(b, _args(), "b", prior_dir=prior, inputs_dir=INPUTS, quiet=True)
        _strict_json(os.path.join(b, K.SUMMARY_B_JSON))
        text = _text(b, K.SUMMARY_B_TXT)
        assert code == 21 and "CERTIFIED AT p = 0.006: True" in text and "PART B" in text and "OUTCOME: ran" in text
        assert "counted apart: nothing" in text and "reserved before the dump" in text
        assert "PASSES COUNTED AFTER BEING MADE" not in text and "Part B made no certificate of R4.3 or R4.4" in text
        assert S["part_b_records_say"]["reserved_by_use"][K.U_CONFIRM] == 4 and S["counted_after_being_made"]["any"] is False
        # B1 (plan section 3): the driver's records show an attempt made again by itself.  Its rows are written to the
        # ledger AFTER being made, against reserve 1; the summary says it in its first lines; "counted apart: nothing"
        # is NOT printed; and the exit code is 14 WHATEVER ELSE WAS FOUND (here: four certified sets)
        # The records are those the driver REALLY writes (review N1): every attempt gives a NEW status record, so after
        # "out of memory with the configured batch, the smaller batch fails too, the processor" ONLY the key
        # 'error_of_the_attempt_on_cuda' is left: it stands for two attempts (an upper bound).  A run that needed one
        # retry with a smaller batch carries 'error_of_the_attempt_with_the_configured_batch' alone: one attempt
        oom = "CUDA out of memory"
        launcher = {"compile1": {"status": "ok", "attempts": [{"method": "launcher", "status": "ok"}]},
                    "compile0": {"status": "ok", "attempts": [{"method": "launcher", "status": "ok"}]}}
        case = {"bases": {"X": {"variants": {"fp64": {"status": "ok", "n_shots": 256, "n_aux": 0, "error_of_the_attempt_on_cuda": oom},
                                             "asshipped": {"status": "ok", "n_shots": 256, "torch_compile": True,
                                                           "error_of_the_attempt_with_the_configured_batch": oom},
                                             "asshipped_nocompile": {"status": "ok", "n_shots": 256, "torch_compile": False}}},
                          "Z": {"variants": {"fp64": {"status": "ok", "n_shots": 256,
                                                      "error_of_the_attempt_with_the_configured_batch": oom}}}},
                "runner_unmodified": launcher}
        rows, found = K.rows_passed_again([case], 256)
        assert rows == 2 * 256 + (256 + 1) + 256 == 1025 and len(found) == 3   # fp64 X twice; the compiled run + its warm-up; fp64 Z once
        assert [f["attempts_made_again"] for f in found] == [1, 2, 1]          # X asshipped, X fp64, Z fp64
        assert K.rows_passed_again([{"bases": {"X": {"variants": {"fp64": {"status": "ok", "n_shots": 256}}}},
                                     "runner_unmodified": launcher}], 256) == (0, [])
        # the worst case of the plan: per basis fp64 twice and each 16-bit run once: 2,048 rows, 2,050 passes
        one = {"fp64": {"status": "ok", "n_shots": 256, "error_of_the_attempt_on_cuda": oom},
               "asshipped": {"status": "failed", "n_shots": 256, "torch_compile": True, "error_of_the_attempt_with_the_configured_batch": oom},
               "asshipped_nocompile": {"status": "ok", "n_shots": 256, "torch_compile": False,
                                       "error_of_the_attempt_with_the_configured_batch": oom}}
        worst = {"bases": {"X": {"variants": one}, "Z": {"variants": one}}, "runner_unmodified": launcher}
        assert K.rows_passed_again([worst], 256)[0] == 2050 == K.AFTER_BOUND and (2 + 1 + 1) * 256 * 2 == 2048 == K.AFTER_BOUND_ROWS
        # a case that did not finish is read like any other (review N2): the function takes every case.json it is given
        assert K.rows_passed_again([case, {"bases": {"X": {"variants": {"fp64": one["fp64"]}}}}], 256)[0] == 1025 + 512
        # (with '--runner launcher' the unmodified program has one attempt; a second one would be counted if recorded)
        two = {"compile0": {"attempts": [{"method": "launcher", "status": "failed", "error": "x"}, {"method": "run_surface", "status": "ok"}]}}
        assert K.rows_passed_again([{"bases": {"X": {}, "Z": {}}, "runner_unmodified": two}], 256)[0] == 512
        beyond, what = K.passes_beyond_the_reserve([case], 256, {"confirm_hits_my_copy_f64": 6, "nvidia_compile_warmup_rows": 4}, 4, 4)
        assert beyond == rows + 2 and what["comparison_passes_beyond_the_reserve"] == 2 and what["warm_up_rows_beyond_the_reserve"] == 0
        lb2 = L.open_ledger(os.path.join(b, K.LEDGER_NAME), K.FAST_SHA256, S6_LEDGER, prior_dir=prior, declared_runs=1)[0]
        assert lb2.count_after_the_fact(beyond, info={"what": what}) == (beyond, 0) and beyond == 1027 <= K.AFTER_BOUND
        code, S = SUM.summarize(b, _args(), "b", prior_dir=prior, inputs_dir=INPUTS, quiet=True)
        text = _text(b, K.SUMMARY_B_TXT)
        assert code == 14 == S["exit_code"] and S["hits_certified_at_p0.006"] == 4       # 14, although sets are certified
        assert K.exit_code_b(None, [v for v in S["hits"] if v["certified_at_p0.006"]], counted_after=True) == 14
        assert K.exit_code_b(11, [], counted_after=True) == 11                 # a failed hard check still stops everything
        assert text.splitlines()[1].startswith("PASSES COUNTED AFTER BEING MADE") and "1027 row(s)" in text.splitlines()[1]
        assert "The exit code of part B is therefore 14, whatever R4.2 found." in text.splitlines()[1]
        assert "counted apart: nothing" not in text and "NOT every pass was counted before it was made" in text
        assert S["counted_apart"].startswith("NOT 'nothing'") and S["counted_after_being_made"]["rows_counted_after_being_made"] == 1027
        assert S["ledger"]["reserve_1_used_for_rows_counted_after_being_made"] == 1027 and S["ledger"]["reserves_touched"] is True
        assert S["ledger"]["reserve_2_touched"] is False and S["ledger"]["total_of_rule_3"] <= 500000 - 600
        assert [r["this_run"] for r in S["ledger"]["rows"]][-1] == 1027
        assert _json(b, K.LEDGER_NAME)["records"][K.AFTER_RECORD_KEY]["rows_counted_after_being_made"] == 1027
        # N3: with a failed hard check (11) or a defect (13) the first lines still say that passes were counted after
        # being made, give the REAL code, and do NOT say "therefore 14"
        for stop in ("11", "13"):
            code, S = SUM.summarize(b, _args(stop_code=stop), "b", prior_dir=prior, inputs_dir=INPUTS, quiet=True)
            first = _text(b, K.SUMMARY_B_TXT).splitlines()[1]
            assert code == int(stop) and first.startswith("PASSES COUNTED AFTER BEING MADE") and "1027 row(s)" in first
            assert "therefore 14" not in first and ("The exit code of part B is %s all the same" % (stop,)) in first
        # N4: the run script has a third status text when R4.2 ran and rows were counted after being made
        sh = _text(ROOT, "vm", "run_session7b.sh")
        i3, i2 = sh.index('if [ "${R42_RAN}" = "1" ] && [ "${COUNTED_AFTER}" = "1" ]; then'), sh.index('write_summary "THE STEPS ENDED; R4.2 IS NOT DECIDED')
        assert i3 < i2 and "certified sets included" in sh[i3:i2] and "no hit is certified" not in sh[i3:sh.index("elif", i3)]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_pure_the_run_scripts_and_the_notebooks_carry_the_plan():
    a, b = _text(ROOT, "vm", "run_session7a.sh"), _text(ROOT, "vm", "run_session7b.sh")
    for name in ("run_session7a.sh", "run_session7b.sh"):
        with open(os.path.join(ROOT, "vm", name), "rb") as f:
            assert b"\r" not in f.read(), "%s must have Unix line endings" % (name,)
    for text in (a, b):
        assert "set -uo pipefail" in text and "rules_gate.py" in text
        assert 'session7.py" plan-pin' in text and "SESSION7_EARLIER_RUNS.txt" in text and "--public" not in text
        assert "LIMIT_SUMMARY=10" in text and "SESSION_CAP_MIN:-540" in text
    limits = dict((k, int(v)) for k, v in (ln.split("#")[0].strip().split("=") for ln in a.splitlines()
                                           if ln.startswith(("SETUP_WINDOW_MIN=", "LIMIT_01=", "LIMIT_CANDIDATES=",
                                                             "LIMIT_R43=", "LIMIT_R44=", "LIMIT_SUMMARY="))))
    assert [limits[k] for k in ("SETUP_WINDOW_MIN", "LIMIT_01", "LIMIT_CANDIDATES", "LIMIT_R43", "LIMIT_R44", "LIMIT_SUMMARY")] \
        == [v for _n, v in K.STEP_LIMITS_A_MIN]
    assert 'PIN_GMPY2="2.2.1"' in a and "test_session7.py\" --real" in a and "reference_dump.py" not in a.split("set -uo pipefail")[1]
    assert 'vm/setup.sh"' not in a and "IDEA_A_SETUP_PART=nvidia" not in a and "git -C" not in a, \
        "part A must not clone NVIDIA's repository"
    for cmd in ("check-inputs", "candidates", "r43", "r44", "summarize --part"):
        assert ("session7.py\" " + cmd) in a, cmd
    assert a.index("02_candidates") < a.index("03_r43") < a.index("04_r44") < a.index("write_summary \"THE STEPS ENDED\"")
    for code in ("stop_session 10", "stop_session 11", "stop_session 13"):
        assert code in a
    # part B: p = 0.006 only, d = 21, session 6's arguments, the pinned commit, the rows reserved before the dump
    assert 'PS_LIST="0.006"' in b and "BATCH_EXACT=64" in b and "D=21" in b and K.NVIDIA_COMMIT in b
    assert 'MARGIN_FAST="%r"' % (K.MARGIN_FAST,) in b
    for arg in ('--distances "${D}"', '--ps "${PS_LIST}"', "--calib-shots 0 --no-zero-row", '--shots-file "${NV_NPZ}"',
                "--variants fp64,asshipped,asshipped_nocompile --runner launcher", '--resume --batch-exact "${BATCH_EXACT}"',
                '--margin "${MARGIN_FAST}"', "--no-zero-row --no-emulation"):
        assert arg in b, arg
    assert b.index("02_b_plan") < b.index("03b_setup_nvidia") < b.index("03c_reserve") < b.index("03d_dump") \
        < b.index("03e_confirm") < b.index("03f_outcome") < b.index("03g_nvidia_passes")
    for cmd in ("check-inputs", "b-plan", "nvidia-reserve", "nvidia-outcome", "nvidia-passes", "summarize --part"):
        assert ("session7.py\" " + cmd) in b, cmd
    assert "session7.py\" candidates" not in b and "session7.py\" r43" not in b, "part B evaluates no candidate"
    assert "session7.py\" r44" not in b, "part B makes no certificate of R4.3 or R4.4"
    # part B's limits are the plan's (section 4): NVIDIA's set-up 15, the dump 80, the comparison 10, the others 15 and 10
    lim_b = dict((k, int(v)) for k, v in (ln.split("#")[0].strip().split("=") for ln in b.splitlines()
                                          if ln.startswith(("SETUP_WINDOW_MIN=", "LIMIT_01=", "LIMIT_BPLAN=", "NV_SETUP_MIN=",
                                                            "NV_DUMP_MIN=", "NV_CONFIRM_MIN=", "LIMIT_SUMMARY=", "LIMIT_NVIDIA="))))
    assert [lim_b[k] for k in ("SETUP_WINDOW_MIN", "LIMIT_01", "LIMIT_BPLAN", "NV_SETUP_MIN", "NV_DUMP_MIN", "NV_CONFIRM_MIN",
                               "LIMIT_SUMMARY")] == [v for _n, v in K.STEP_LIMITS_B_MIN] == [15, 15, 10, 15, 80, 10, 10]
    assert lim_b["LIMIT_NVIDIA"] == 15 + 80 + 10
    # B1: the launcher only; what ran beyond the reserve makes the exit code 14, also when sets are certified (21)
    assert "--runner auto" not in b and "rows_counted_after_being_made" in b
    assert '21) if [ "${COUNTED_AFTER}" = "1" ]; then FINAL=14; fi' in b
    # the three notebooks: private, the two datasets, the graphics card only in part B
    kag = os.path.join(os.path.dirname(ROOT), "")
    for folder, kid, gpu in (("notebook_s7a", "KAGGLE_ACCOUNT/ideaa-session-7a", False),
                             ("notebook_s7b", "KAGGLE_ACCOUNT/ideaa-session-7b", True),
                             ("notebook_s7_selfcheck", "KAGGLE_ACCOUNT/ideaa-s7-selfcheck", False)):
        meta_path = os.path.join(kag, folder, "kernel-metadata.json")
        if not os.path.isfile(meta_path):
            print("INFO %s is not next to the code dataset here (on Kaggle only the dataset travels): not checked" % (folder,))
            continue
        m = _json(meta_path)
        assert m["id"] == kid and m["is_private"] is True and m["enable_gpu"] is gpu and m["enable_internet"] is True
        assert m["dataset_sources"] == ["KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights", "KAGGLE_ACCOUNT/ideaa-decoder-audit-code"]
        assert (m.get("machine_shape") == "NvidiaTeslaT4") is gpu
        code = _text(kag, folder, m["code_file"])
        with open(os.path.join(kag, folder, m["code_file"]), "rb") as f:
            assert b"\r" not in f.read(), "%s must have Unix line endings" % (m["code_file"],)
        assert "--public" not in code and K.PLAN_NAME in code
    for name in ("s7_core.py", "s7_ledger.py", "s7_summary.py"):
        src = _text(SRC, name)
        for heavy in ("import numpy", "import stim", "import torch", "import pymatching"):
            assert heavy not in src, "%s must need the standard library only (%s)" % (name, heavy)


# ----------------------------------------------------------------------------
# REAL tests: the real stim, pymatching, torch (Kaggle); a seeded random network, never the released weights
# ----------------------------------------------------------------------------

def H():
    """The heavy modules, imported on first use (never by a pure test)."""
    if not _H:
        import s7_rule4 as R7           # first: search5 / screen_torch set CUBLAS_WORKSPACE_CONFIG before torch is used
        import numpy as np
        import certify_interval as ci
        import model
        import s3_common as C
        import s5b_rule4 as R
        import s7_eval as E
        import search4 as S4
        _H.update(dict(R7=R7, np=np, ci=ci, model=model, C=C, R=R, E=E, S4=S4))
    return types.SimpleNamespace(**_H)


def _random_fast_like_net(h, shapes=(4, 128, 128, 128, 4), seed=20261125, first_std=0.8, gain=1.8, bias=-0.6):
    """A seeded RANDOM network with the architecture of the Fast model (as tests/test_session6.py builds it).  It is
    NOT my copy of the Fast network: nothing it computes is a pass of rule 3.  The first layer reads the two syndrome
    channels only and the hidden biases are 0, so the zero syndrome gives the output bias (< 0) in every voxel: stop
    rule 2 holds by construction."""
    np = h.np
    f16 = lambda a: np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)
    rng = np.random.default_rng(int(seed))
    pairs = []
    n = len(shapes) - 1
    for i in range(n):
        cin, cout = int(shapes[i]), int(shapes[i + 1])
        std = float(first_std) if i == 0 else float(gain) / np.sqrt(27.0 * cin)
        W = f16(rng.normal(0.0, std, size=(cout, cin, 3, 3, 3)))
        if i == 0:
            W[:, 2:] = 0.0
        b = np.zeros(cout) if i < n - 1 else f16(np.full(cout, float(bias)))
        pairs.append((W, b))
    net = h.model.Net.from_arrays(pairs)
    net.sha256 = TOY_SHA % ("%s-%d" % ("x".join(str(s) for s in shapes), int(seed)),)
    assert net.is_fp16_exact() and len(net.layers) == n
    return net


def _world21(h):
    """The inputs and the gate at d = 21 (built once): the pins and path 1, with no network at all."""
    if "world" not in _REAL:
        t0 = time.time()
        _REAL["shas"] = h.E.check_inputs(INPUTS)
        _REAL["said"] = h.E.read_inputs(INPUTS)
        _REAL["world"] = h.E.build_world(_REAL["said"])
        _REAL["seconds"] = time.time() - t0
    return _REAL["said"], _REAL["world"]


def _made_up_hits(results, k):
    """Evaluated candidates presented as hits (the certificates work on any set of faults; nothing they decide is
    asserted): the first k, in the order of rule 4."""
    recs = []
    for r in results[:k]:
        h = K.hit_record(r)
        recs.append(h)
    return K.rule4_order(recs)


def test_real_d21_the_gate_and_stop_rule_2_with_a_random_network():
    """Plan section 1 at d = 21 on the real circuits: the four circuits have the SHA-256 that session 5, part B,
    recorded and the models their numbers of mechanisms; the stored path 1 of each basis is a chain of 21 mechanisms
    from boundary to boundary whose sum has an empty syndrome and flips the observable; a changed path is a defect;
    every candidate is a set of 6 to 8 distinct mechanisms of the path with at most 16 detection events.  Then stop
    rule 2 with a random network: counted in the ledger, and it does not fire (by construction of that network)."""
    h = H()
    said, world = _world21(h)
    for b in XZ:
        st, rep = world["states"][b], world["report"]["bases"][b]
        assert dict(st.circuit_sha256) == K.CIRCUITS_D21[b] and st.n_mech == K.N_MECH_D21[b] and st.ndet == K.N_DET_D21
        assert rep["pins_hold"] is True and rep["path_1"]["ok"] and rep["path_1"]["observable_flips"] % 2 == 1
        assert world["paths"][b] == said["paths"][b]["mechanisms"] and len(rep["path_1"]["joints"]) == 20
        # the pinned files say that path 1 is the exact minimum-weight path, with its weight equal to the stored W_min
        assert said["paths"][b]["path_1_is_the_exact_path"] is True and said["paths"][b]["weight"] == said["paths"][b]["w_min"]
        print("INFO d = 21 basis %s: path 1 is a chain; rounds of its detectors %s; it starts and ends at %s; computed "
              "again (information): %s" % (b, rep["path_1"]["rounds"], json.dumps(rep["path_1"]["ends (information)"], sort_keys=True),
                                          rep["path_1_computed_again (information)"]["comparison"]))
        path = list(world["paths"][b])
        other = next(m for m in range(st.n_mech) if m not in path and len(st.ref.dets[m]) == 2)
        _raises(h.E.Defect, lambda: h.E.path_gate(st, path[:10] + [other] + path[11:]), "not a chain")
        _raises(h.E.Defect, lambda: h.E.path_gate(st, path[:-1]), "not a chain")
        assert h.E.path_gate(st, path[::-1])["ok"]                             # the same chain from the other end
        sets = [tuple(sorted(K.members_of(path, c["positions"]))) for c in said["candidates"] if c["basis"] == b]
        assert len(set(sets)) == len(sets) == sum(K.FAM_COUNT[f][b] for f in K.FAMILIES)
        dd, _oo = h.S4.dets_obs4(st, sets, K.MAX_SIZE)
        w = dd.sum(axis=1)
        assert int(w.min()) >= 1 and int(w.max()) <= 16, "a candidate has %d detection events" % (int(w.max()),)
    # a wrong pin is refused before any pass
    wrong = copy.deepcopy(said)
    wrong["d21"]["X"]["num_mechanisms"] += 1
    _raises(h.C.InputError, lambda: h.E.build_world(wrong, states=world["states"], recompute=False), "stops before any pass")
    net = _random_fast_like_net(h)
    out = _tmp()
    try:
        led = L.Ledger7(os.path.join(out, K.LEDGER_NAME), net.sha256, K.PRIOR_S7)
        zero, fires = h.E.zero_syndrome(net, world, led)
        assert fires is False and all(int(zero[b]["n_decisions_on"]) == 0 for b in XZ)
        d = _json(out, K.LEDGER_NAME)                                          # counted in the ledger, one write per pass
        assert d["by_use"] == {K.U_RULE2: 2} and d["writes"] == 2 and led.room_for(K.U_RULE2)[0] == 0
        assert sorted(os.listdir(out)) == [K.LEDGER_NAME], "nothing is counted apart: no other file"
    finally:
        shutil.rmtree(out, ignore_errors=True)
    print("INFO d = 21: the pins hold and path 1 is a chain in both bases; states and gate built in %.0f s"
          % (_REAL["seconds"],))


def test_real_d21_a_tiny_end_to_end_run_with_a_random_network():
    """At d = 21, on a seeded random network with the Fast model's architecture: six candidates of the file through
    the candidates step (each counted first; a second start evaluates nothing again), then one of them, presented as
    a hit, through R4.3 and R4.4 by session 6's functions, and the summary.  Sizes, memory and time are what is
    looked at; nothing a step decides is asserted.  The comparison with W_min / 2 is not started here (R4.4 gets 5
    minutes, less than what it keeps for W_min at d = 21): its time is measured by the test of the tier --all."""
    h = H()
    said, world = _world21(h)
    net = _random_fast_like_net(h)
    out = _tmp()
    try:
        some = [c for c in said["candidates"] if c["basis"] == "X"][:3] + [c for c in said["candidates"] if c["basis"] == "Z"][:3]
        led = L.Ledger7(os.path.join(out, K.LEDGER_NAME), net.sha256, K.PRIOR_S7)
        cdir = K.cand_dir(out)
        t0 = time.time()
        complete, results, why = h.E.evaluate(net, world, some, led, cdir, batch=2)
        t_eval = time.time() - t0
        assert complete and why is None and len(results) == 6 and led.used(K.U_CAND) == 6
        assert _json(out, K.LEDGER_NAME)["writes"] == 4                        # 2 + 1 candidates per basis, counted first
        doc = _strict_json(os.path.join(cdir, K.RESULTS_FILE))
        assert doc["n_evaluated"] == 6 and [r["id"] for r in doc["results"]] == [c["id"] for c in sorted(some, key=lambda c: c["file_index"])]
        for r in doc["results"]:
            assert r["members"] == sorted(K.members_of(world["paths"][r["basis"]], r["positions"])) and len(r["members"]) == r["n_faults"]
            assert r["symptom_weight"] == len(r["events_s"]) >= 1 and r["residual_weight"] == len(r["events_sp"])
            # the thresholded outputs of every candidate are kept (review m11): 4 x 21^3 voxels, packed, as hex; the
            # number of decisions equal to 1 among them is at least the number of accepted proposals
            assert r["dec_packed_voxels"] == 4 * 21 ** 3 and len(r["dec_packed_hex"]) == 2 * ((4 * 21 ** 3 + 7) // 8)
            assert bin(int(r["dec_packed_hex"], 16)).count("1") >= r["n_accepted_proposals"]
            for q in K.PS_KEYS:
                p = r["per_p"][q]
                assert p["HIT"] == ((p["pipeline"] != r["obs"]) and (p["pymatching_alone"] == r["obs"]))
        again = h.E.evaluate(net, world, some, led, cdir, batch=2)             # evaluated once: nothing is counted again
        assert again[0] and led.used(K.U_CAND) == 6 and _json(out, K.LEDGER_NAME)["writes"] == 4
        # one candidate through rule 4, as a made-up hit
        order = _made_up_hits([results[some[0]["id"]]], 1)
        K.write_json_strict(os.path.join(cdir, K.HITS_FILE), {"hits": order, "order": [K.hit_id(K.D, x) for x in order],
                                                              "n_hits": 1, "made_up_by_the_self_checks": True})
        got, _doc = h.R7.load_hits(cdir)
        assert [x["id"] for x in got] == [x["id"] for x in order]
        h.ci.register("s7_selfcheck_d21", net)
        passes = h.S4.PassCounter(None)                                        # no file: nothing is counted apart
        t0 = time.time()
        rc43, r43 = h.R7.run_r43(out, net, order, said, led, passes, budget_min=6.0, model_key="s7_selfcheck_d21")
        t43 = time.time() - t0
        assert rc43 == 0 and r43["step_ended"] and r43["n_hits"] == 1 and r43["distance"] == 21 and r43["plan_sha256"] == K.PLAN7_SHA256
        assert led.used(K.U_REEVAL) == 1 and 1 <= led.used(K.U_R43) <= 2
        item = r43["items"][0]
        rec = item["reevaluation"]
        mine = results[some[0]["id"]]
        assert rec is not None, "R4.3 did not re-evaluate the set: %r" % (item["r43"].get("reason"),)
        assert rec["events_s"] == mine["events_s"] and rec["events_sp"] == mine["events_sp"] and rec["pre_L"] == mine["pre_L"]
        if item["r43"].get("holds") is not None:                               # (None: the certificate was cut by its budget)
            assert item["two_path"] == "this step"                             # the fault-injection check, on every hit
        t0 = time.time()
        rc44, r44 = h.R7.run_r44(out, order, said, led, passes, 20, time_limit_min=5.0, net_loader=lambda: net)
        t44 = time.time() - t0
        assert rc44 == 0 and r44["step_ended"] and r44["n_hit_p"] == 2 and r44["a2"]["verdicts"] == {}
        for name in (h.R7.R43_FILE, h.R7.R44_FILE):
            _strict_json(os.path.join(out, h.R7.RULE4_DIR, name))
        code, S = SUM.summarize(out, _args(), "a", inputs_dir=INPUTS, quiet=True)
        assert code in (14, 20, 21) and S["n_hits"] == 1 and S["candidates"]["evaluated"] == 6
        try:
            import resource
            peak_gb = "%.1f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2.0 ** 20,)
        except Exception:
            peak_gb = "unknown"
        print("INFO d = 21, random network of the Fast architecture: 6 candidates in %.0f s (%.1f s each); one set through "
              "rule 4: R4.3 holds %s in %.0f s with its states and the fault-injection check (certificate %.1f s, library "
              "%s); R4.4 in %.0f s: holds %d, does not hold %d, not decided %d (%s); peak memory of this test process "
              "(it also holds the two states of the candidates step, which R4.3's own process does not): %s"
              % (t_eval, t_eval / 6.0, item["r43"].get("holds"), t43, r43["certificate_seconds"],
                 (r43["backend"] or {}).get("name"), t44, r44["holds"], r44["does_not_hold"], r44["not_decided"],
                 "; ".join(sorted(set(str(v.get("reason")) for per_p in r44["items"].values() for v in per_p.values()
                                      if not v.get("decided")))) or "all decided", peak_gb))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_real_d9_the_whole_chain_of_both_parts_with_a_random_network():
    """The same code at d = T = 9, where everything is quick, with a small random network: the gate on a path
    computed here, the candidates step on made-up positions, R4.3 and R4.4 WITH the comparison with W_min / 2, and
    the file of part B for NVIDIA's module (built again from the members and compared with what R4.3 re-evaluated).
    NVIDIA's code is not run.  Nothing a step decides is asserted."""
    h = H()
    np = h.np
    net = _random_fast_like_net(h, shapes=(4, 24, 24, 4), seed=20261126)
    out = _tmp()
    try:
        states = dict((b, h.S4.build_state(9, 9, b, K.PS, K.REF_P)) for b in XZ)
        paths = {}
        for b in XZ:
            info = h.E.path_again(states[b], [])
            assert info["mechanisms"], info["comparison"]
            paths[b] = info["mechanisms"]
        world = h.E.build_world(None, check_pins=False, d=9, T=9, paths=paths, states=states)
        stub = {"bases": dict((b, {"circuit_sha256": dict(states[b].circuit_sha256), "num_mechanisms": int(states[b].n_mech)})
                              for b in XZ)}
        cands = []
        for b in XZ:
            n = len(paths[b])
            for j, pos in enumerate(([0, 1, 3], [0, 2, 3, 5], [n - 4, n - 3, n - 1], [1, 2, 4, 5, 6])):
                i = len(cands)
                cands.append({"id": "t9:%s:%d" % (b, j), "family": "P21-CTRL", "basis": b, "positions": pos,
                              "n_faults": len(pos), "prediction": K.PREDICT_NOT, "source": None, "file_index": i, "record": i})
        led = L.Ledger7(os.path.join(out, K.LEDGER_NAME), net.sha256, K.PRIOR_S7)
        cdir = K.cand_dir(out)
        complete, results, _why = h.E.evaluate(net, world, cands, led, cdir, batch=3)
        assert complete and led.used(K.U_CAND) == 8
        order = _made_up_hits([results[c["id"]] for c in cands], 4)
        h.ci.register("s7_selfcheck_d9", net)
        passes = h.S4.PassCounter(None)                                        # no file: nothing is counted apart
        rc43, r43 = h.R7.run_r43(out, net, order, None, led, passes, budget_min=5.0, model_key="s7_selfcheck_d9", d=9, search=stub)
        assert rc43 == 0 and r43["n_hits"] == 4 and led.used(K.U_REEVAL) == len(r43["started"])
        assert [e["id"] for e in r43["items"]] == [K.hit_id(9, x) for x in order]
        rc44, r44 = h.R7.run_r44(out, order, None, led, passes, 20, net_loader=lambda: net, d=9, search=stub)
        assert rc44 == 0 and r44["n_hit_p"] == 8
        for hid, per_p in r44["items"].items():
            for q, v in per_p.items():
                assert (v.get("a2") is not None) == bool(v.get("decided")), (hid, q, v.get("reason"))
        # part B's file, from the members (hit ids of rule 4 at d = 9 are 'd9:...': given to the writer as the distance)
        sts = h.R.States({9: stub}, check_pins=True)
        meta = h.R7.write_hits_for_nvidia(os.path.join(out, "nv"), order, r43, None, states=sts, d=9)
        assert meta["n_rows"] == 256 and meta["ledger_passes_to_reserve"] == 256 * len(meta["bases"]) * 5
        with np.load(os.path.join(out, "nv", meta["file"]), allow_pickle=False) as z:
            for b in meta["bases"]:
                assert z["dets_" + b].shape == (256, states[b].ndet) and z["obs_" + b].shape == (256, 1)
                assert not (z["dets_" + b].sum(axis=1) == 0).any()
                recs = [x["record"] for x in order if x["basis"] == b]
                assert list(z["row_record_" + b][:len(recs)]) == recs and int(z["row_record_" + b][len(recs)]) == recs[0]
        bad = copy.deepcopy(r43)
        bad["items"][0]["reevaluation"]["events_s"] = bad["items"][0]["reevaluation"]["events_s"][:-1]
        _raises(h.R7.Rule4Defect, lambda: h.R7.write_hits_for_nvidia(os.path.join(out, "nv2"), order, bad, None, states=sts, d=9),
                "not the one part A")
        print("INFO d = 9, random network: R4.3 certified %d, failed %d, not decided %d; R4.4 holds %d, does not hold %d, "
              "not decided %d; W_min / 2: %s; the file for NVIDIA's module: %d rows per basis (%s)"
              % (r43["certified"], r43["failed"], r43["not_decided"], r44["holds"], r44["does_not_hold"], r44["not_decided"],
                 json.dumps(r44["a2"]["verdicts"], sort_keys=True), meta["n_rows"], ",".join(meta["bases"])))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_timing_d21_w_min_of_one_matching_graph():
    """TIMING ONLY (tier --all): the smallest logical weight W_min of ONE matching graph at d = 21 (basis X,
    p = 0.006) by part A's module of session 5, which has never run at this distance.  R4.4 keeps 6 minutes for each
    graph (s5b_rule4.a2_min_left) inside its 40: the seconds printed here say whether that is enough."""
    h = H()
    import s6_rule4 as R6
    said, _world = _world21(h)
    ext = R6.require_radius()
    states = h.R.States({K.D: h.E.search_stub(said)}, check_pins=True)
    t0 = time.time()
    oracle, cross, _carrier = R6.default_oracle_factory(states, K.D, 20, ext)("X", 0.006)
    t1 = time.time()
    wi = ext.w_min_of(oracle)
    t2 = time.time()
    assert wi.get("w_min") is not None and float(wi["w_min"]) > 0.0 and int(cross) == 0
    print("INFO d = 21, basis X, p = 0.006: the oracle of R4.4 built in %.0f s; W_min = %.6f computed in %.0f s (R4.4 "
          "keeps 360 s per graph; four graphs in the session)" % (t1 - t0, float(wi["w_min"]), t2 - t1))


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    real, everything = "--real" in args, "--all" in args
    only = set(a for a in args if not a.startswith("--"))
    names = sorted(n for n, f in globals().items() if n.startswith("test_") and callable(f))
    tiers = ["test_pure_"] + (["test_real_"] if (real or everything) else []) + (["test_timing_"] if everything else [])
    names = [n for n in names if n.startswith(tuple(tiers))]
    if only:
        names = [n for n in names if n in only]
    order = {"test_pure_": 0, "test_real_": 1, "test_timing_": 2}
    names.sort(key=lambda n: (min([v for k, v in order.items() if n.startswith(k)] or [3]), n))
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
            print("FAIL  %-88s %7.2fs" % ("test_session7." + name, time.time() - t0))
            traceback.print_exc()
        else:
            n_pass += 1
            print("pass  %-88s %7.2fs" % ("test_session7." + name, time.time() - t0))
        sys.stdout.flush()
    print("-" * 78)
    if not (real or everything):
        print("NOTE: only the pure tests ran (the standard library); the tests on the real circuits run on Kaggle (--real, --all)")
    print("tests passed: %d   failed: %d   total time: %.1fs" % (n_pass, n_fail, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join(failures))
    print("RESULT: %s" % ("OK" if n_fail == 0 and n_pass > 0 else "FAILED"))
    return 0 if (n_fail == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
