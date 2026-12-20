#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_session6.py -- the self-checks of session 6 (PLAN_SESION_6.md, third text of 2026-11-22).  They run on Kaggle
in step 01 of vm/run_session6.sh, after the self-checks of sessions 1-5 (tests/run_all.py --session3 --session4 and
tests/test_session5b.py, both unchanged), and before that, on their own, in the notebook without a graphics card
(kaggle/notebook_s6_selfcheck/, plan section 6).

    python src/tests/test_session6.py            every test (needs numpy, stim, pymatching, torch, mpmath or gmpy2)
    python src/tests/test_session6.py --pure     the tests named test_pure_*: the standard library only
    python src/tests/test_session6.py --local    test_pure_* and test_toy_*: numpy and mpmath (or gmpy2) only
    python src/tests/test_session6.py NAME ...   the named tests

THREE TIERS, so that as much as possible runs where nothing of the audit is installed:

  test_pure_*   the standard library: the plan's arithmetic and pins, the enumeration of the subsets and the index of
                a subset against an independent implementation, the children of a hit (R7), both guards of the ledger
                with the order of the reserves and every refusal, the prior across runs, the list and the alternating
                order, the three outcomes of R4.2 and its one repeat, the rule that no (hit, p) counts as held before
                R4.2 has run, the rows of R4.2 and their record in one write, the one further run and no third, the
                fifteen sentences, the exact numbers of the samples, strict JSON, the declaration, the run script.
  test_toy_*    numpy and a rigorous library for tanh (mpmath or gmpy2), on a TOY WORLD that needs neither Stim nor
                PyMatching nor PyTorch: 24 detectors with the layout of d = T = 3, a matcher's graph that is one chain
                (its logical path) plus two short edges, a stand-in for the matcher, and two made-up networks.  The
                code under test is the real one, unchanged: search6.Search6 with search5.Search5._evaluate,
                s6_search_step.run_search6 and port_check6, s6_rule4.run_r43 (certify_interval, as it is) and run_r44
                (exact_matching and part A's s5a_radius, as they are), s6_summary.summarize and the commands of
                session6.py that reserve NVIDIA's rows and record the outcome of R4.2.  One of these tests runs the
                whole chain with the plan's own numbers (17 mechanisms on the path, 6,188 + 12,376 + 400 + 300 +
                at most 300 candidates per basis, the list of 128, the ledger's table).  Where torch, stim or
                pymatching cannot be imported, empty stand-in modules are installed FOR THESE TESTS ONLY (nothing of
                them is ever called); where they can, the real ones are imported and the toy world is used all the
                same.
  test_real_*   need the real stim, pymatching and torch (Kaggle): the pins and path 1 at d' = 17 without any pass of
                a network, a search on real circuits at d = 9 with rule 4 behind it, and a few batches of the search
                and one hit of rule 4 at d' = 17 -- all on a seeded RANDOM network of the Fast model's architecture.
                Where a stand-in module is in place these tests FAIL (they are not skipped): a run that cannot make
                them has not passed.

THE REAL FAST NETWORK MAKES NO FORWARD PASS HERE (plan section 6: "the self-checks make no forward pass with the
released weights (a random network of the same architecture); the first pass of the real network is the counted port
check").  IDEA_A_FAST_WEIGHTS (set by the run script) gives the real weight file: only its structure is checked.  A
made-up network is not my copy of the Fast network: nothing it computes is a pass of rule 3, and the ledgers these
tests write are temporary files under made-up weights.

What a test asserts is what the CODE must guarantee (counts, orders, refusals, files, the arithmetic of the ledger).
On a random network nothing is asserted about what a step "decides" (reports/30).
Prints one line per test and a final RESULT line; exit code 0 = all passed.  Nothing from NVIDIA is imported.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import itertools
import json
import math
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

import s6_core as K  # noqa: E402  (standard library only)
import s6_families as F  # noqa: E402  (standard library only)
import s6_ledger as L  # noqa: E402  (standard library only)

XZ = ("X", "Z")
_H = {}
_STAND_INS = []
TOY_SHA = "toy-network-of-the-self-checks-%s"          # the 'weights SHA-256' of a made-up network (never the Fast one)


# ----------------------------------------------------------------------------
# the heavy modules (never imported by the pure tests)
# ----------------------------------------------------------------------------

class _StandIn(types.ModuleType):
    """An empty module that answers any attribute with another empty module: enough for 'import torch', 'import
    stim', 'import pymatching' at the top of the modules of earlier sessions, where these libraries are not
    installed.  Nothing of it is ever called by a pure or a toy test."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _StandIn(self.__name__ + "." + name)

    def __call__(self, *a, **kw):
        raise RuntimeError("%s is a stand-in of the self-checks (the library is not installed here): it cannot be called"
                           % (self.__name__,))


def _install_stand_ins():
    for top, names in (("torch", ("torch", "torch.nn", "torch.nn.functional")), ("stim", ("stim",)),
                       ("pymatching", ("pymatching",))):
        if top in _STAND_INS:
            continue
        try:
            importlib.import_module(top)
        except ImportError:
            for name in names:
                m = _StandIn(name)
                m.__path__ = []
                sys.modules[name] = m
            _STAND_INS.append(top)


def H():
    """The heavy modules, imported on first use."""
    if not _H:
        _install_stand_ins()
        import search6 as S6            # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
        import numpy as np
        import certify_interval as ci
        import circuit
        import encode
        import exact_matching as em
        import model
        import pipeline
        import s3_common as C
        import s5b_rule4 as R
        import s6_rule4 as R6
        import s6_search_step as ST
        import s6_summary as SUM
        import search4 as S4
        import search5 as S5
        import search_multi as sm
        import session6 as DRV
        from _util import read_json, sha256_file, sha256_text
        _H.update(dict(S6=S6, np=np, ci=ci, circuit=circuit, encode=encode, em=em, model=model, pipeline=pipeline, C=C,
                       R=R, R6=R6, ST=ST, SUM=SUM, S4=S4, S5=S5, sm=sm, DRV=DRV, read_json=read_json,
                       sha256_file=sha256_file, sha256_text=sha256_text))
    return types.SimpleNamespace(**_H)


def _need_real():
    """For the tests named test_real_*: the real libraries, or the test fails."""
    h = H()
    if _STAND_INS:
        raise AssertionError("this test needs the real %s: it runs on Kaggle (the notebook without a graphics card, and "
                             "step 01 of the session); here these are stand-ins" % (", ".join(_STAND_INS),))
    return h


def _tmp():
    return tempfile.mkdtemp(prefix="ideaA_s6_test_")


@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _raises(kind, fn, *words):
    """fn() must raise `kind`, with every word in its message.  Returns the message."""
    try:
        fn()
    except kind as exc:
        msg = str(exc)
        for w in words:
            assert w in msg, "the refusal does not say %r: %s" % (w, msg)
        return msg
    raise AssertionError("no %s was raised (expected one saying %r)" % (kind.__name__, words))


def _read(*parts):
    with open(os.path.join(*parts), "r", encoding="utf-8") as f:
        return f.read()


def _strict_json(path):
    """The file is strict JSON: no NaN, Infinity or -Infinity token (they are not JSON)."""
    def bad(tok):
        raise AssertionError("%s holds the token %s, which is not JSON" % (path, tok))
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read(), parse_constant=bad)


# ----------------------------------------------------------------------------
# independent implementations (they use nothing of s6_families.py or search6.py)
# ----------------------------------------------------------------------------

# PLAN_SESION_6.md section 1, third text: "Families, in this order" -- the positive control first (the samples A7 and
# A8, then R7 after A8 of both bases), then the exhaustive A5 and A6.  Written here again, not read from the code.
PLAN_ORDER = ("A7", "A8", "R7", "A5", "A6")


def _lex_positions(n, k):
    """Every increasing k-tuple of 0..n-1 in lexicographic order, by recursion (no itertools)."""
    out = []

    def rec(start, left, acc):
        if left == 0:
            out.append(tuple(acc))
            return
        for x in range(start, n - left + 1):
            acc.append(x)
            rec(x + 1, left - 1, acc)
            acc.pop()

    rec(0, int(k), [])
    return out


def _ref_candidates(path, cfg, basis, drawn, is_hit, evaluated_before=None):
    """What PLAN_SESION_6.md section 1 prescribes for one basis, written again: [(family, members in increasing
    order, index of the subset in the list of its size, position in the sample or -1, record of the A8 hit or -1,
    mechanism removed or -1)] in evaluation order, and the duplicates that R7 skips.  is_hit(members) says which
    sets are hits; drawn = {family: [indices in the order drawn]}."""
    path = [int(m) for m in path]
    n = len(path)
    where = dict((m, i) for i, m in enumerate(path))
    tables = {}

    def table(k):
        if k not in tables:
            tables[k] = [tuple(path[i] for i in pos) for pos in _lex_positions(n, k)]
        return tables[k]

    index_of = {}

    def index(members):
        k = len(members)
        if k not in index_of:
            index_of[k] = dict((tuple(sorted(t)), i) for i, t in enumerate(table(k)))
        return index_of[k][tuple(sorted(members))]

    out, seen, skipped = [], set(evaluated_before or ()), 0
    assert sorted(cfg["families"]) == sorted(PLAN_ORDER), cfg["families"]
    for fam in PLAN_ORDER:                                            # the plan's order, written here again
        k, kind = int(cfg["sizes"][fam]), cfg["kinds"][fam]
        if kind == "all":
            for i, t in enumerate(table(k)):
                key = tuple(sorted(t))
                assert key not in seen
                seen.add(key)
                out.append((fam, key, i, -1, -1, -1))
        elif kind == "sample":
            for j, i in enumerate(drawn[fam]):
                key = tuple(sorted(table(k)[int(i)]))
                assert key not in seen
                seen.add(key)
                out.append((fam, key, int(i), j, -1, -1))
        else:
            parent = cfg["r7_parent"]
            n_here = 0
            given = set()
            stop = False
            for record, row in list(enumerate(out)):            # the records of the basis so far
                if stop:
                    break
                if row[0] != parent or not is_hit(row[1]):
                    continue
                seq = sorted(row[1], key=lambda m: where[m])          # the hit's mechanisms in path order
                for drop in range(len(seq) - 1, -1, -1):              # the first child lacks the LAST one on the path
                    if n_here >= int(cfg["r7_max"]):
                        stop = True
                        break
                    child = tuple(sorted(seq[:drop] + seq[drop + 1:]))
                    if child in given:
                        skipped += 1
                        continue
                    given.add(child)
                    if child in seen:
                        skipped += 1
                        continue
                    seen.add(child)
                    out.append((fam, child, index(child), -1, record, seq[drop]))
                    n_here += 1
    return out, skipped


def _ref_alternating(lists, chunk):
    """The order of R4.3 and R4.4 (plan section 4), written again: by number of faults; inside one number of faults,
    `chunk` from X then `chunk` from Z in turn, each in the order of its list; a basis with none left is skipped."""
    out = []
    sizes = sorted(set(h["n_faults"] for b in XZ for h in lists.get(b, [])))
    for k in sizes:
        queues = dict((b, [h for h in lists.get(b, []) if h["n_faults"] == k]) for b in XZ)
        while queues["X"] or queues["Z"]:
            for b in XZ:
                out.extend(queues[b][:chunk])
                queues[b] = queues[b][chunk:]
    return out


# ----------------------------------------------------------------------------
# PURE tests (standard library only)
# ----------------------------------------------------------------------------

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _inputs_dir():
    return os.environ.get("IDEA_A_S6_INPUTS") or os.path.join(ROOT, K.INPUTS_DIR_NAME)


def test_pure_the_plan_arithmetic_and_the_pins():
    """Plan sections 0-2 and 6: the tables add up, the pins have their shape, and the files that the code dataset
    carries are the pinned ones: the plan (its SHA-256 is the ONE constant in s6_core.py), the five inputs, and what
    they say (path 1 of each basis in path order, its weight, the prior of rule 3, the circuits at d' = 17)."""
    assert K.self_consistency() is True
    # the order of the families of the plan's third text: the positive control first; no size, sample or seed changed
    assert K.FAMILIES == PLAN_ORDER == ("A7", "A8", "R7", "A5", "A6")
    assert [K.FAM_KIND[f] for f in K.FAMILIES] == ["sample", "sample", "children", "all", "all"]
    assert [K.FAM_SIZE[f] for f in K.FAMILIES] == [7, 8, 7, 5, 6] and K.R7_PARENT == "A8"
    assert [K.candidates_per_basis(f) for f in K.FAMILIES] == [400, 300, 300, 6188, 12376]
    assert K.PRIOR_S6 + K.PLANNED_TOTAL + K.RESERVE_1 + K.RESERVE_2 == 500000
    assert K.LEDGER_TABLE == {"cap": 500000, "prior_base": 445792, "search_side": 45028, "f64_allowance": 5500,
                              "row_caps": {"rule4_reevaluation": 256, "r43_passes": 512, "nvidia_rows": 5120},
                              "guard_ordinary": 50916, "guard_repeat_r42": 54208, "reserve_1": 2692, "reserve_2": 600}
    assert K.search_tag() == "s6_fast_d17" and os.path.basename(K.search_dir("o")) == "search_d17"
    assert K.MODES == ("session", "no-screen", "repeat-r42")
    plan = os.path.join(ROOT, K.PLAN_NAME)
    assert os.path.isfile(plan), "the code dataset must carry %s next to src/ and vm/" % (K.PLAN_NAME,)
    assert _sha256(plan) == K.PLAN6_SHA256, "the copy of the plan is not the plan that the code pins"
    idir = _inputs_dir()
    for name, want in sorted(K.INPUT_FILES.items()):
        p = os.path.join(idir, name)
        assert os.path.isfile(p), "%s is missing" % (p,)
        assert _sha256(p) == want, "%s is not the pinned file" % (name,)
    for b in XZ:
        pf = json.loads(_read(idir, K.PATH_FILES[b]))
        kept = pf["kept"][0]
        assert [int(m) for m in kept["mechanisms"]] == list(K.PATH1[b]), "path 1 of basis %s, in path order" % (b,)
        assert float(kept["weight"]) == K.PATH1_WEIGHT[b] and pf["path_1_is_the_exact_path"] and int(kept["order_found"]) == 0
        assert len(kept["edges"]) == K.PATH_LEN
    led = json.loads(_read(idir, "s5b_rule3_ledger_fast.json"))
    assert int(led["prior_evaluations"]) + int(led["evaluations_started"]) == K.PRIOR_S6 == 445792
    assert led["weights_sha256"] == K.FAST_SHA256 and int(led["cap"]) == K.RULE3_CAP
    s17 = json.loads(_read(idir, "s5b_fast_d17_summary.json"))
    for b in XZ:
        assert s17["bases"][b]["circuit_sha256"] == K.CIRCUITS_D17[b] and s17["bases"][b]["num_mechanisms"] == K.N_MECH_D17[b]
        assert float(s17["path_finder"][b]["w_min"]) == K.PATH1_WEIGHT[b]
    cs = json.loads(_read(idir, "compare_fast_d9_summary.json"))
    assert cs["rule1"] == "PASS" and float(cs["margins"]["fast_d9_T9"]) == K.MARGIN_FAST
    decl = os.path.join(ROOT, K.DECLARATION_NAME)
    assert os.path.isfile(decl), "the code dataset must carry %s" % (K.DECLARATION_NAME,)
    assert K.parse_declaration(_read(decl)) >= 0


def test_pure_the_enumeration_and_the_index_of_a_subset():
    """Plan section 1: 'the list' of the subsets of size k of path 1 is in the order of itertools.combinations over
    the path's mechanisms IN PATH ORDER, indexed from 0.  Checked against an independent enumeration (recursion, no
    itertools) for both bases and the four sizes, with the map index <-> subset written without itertools."""
    for b in XZ:
        path = K.PATH1[b]
        for k in (5, 6, 7, 8):
            ref = [tuple(path[i] for i in pos) for pos in _lex_positions(17, k)]
            assert len(ref) == math.comb(17, k)
            tab = F.subset_table(path, k)
            assert tab == ref, "the list of the subsets of size %d of basis %s" % (k, b)
            assert ref[0] == tuple(path[:k]) and ref[-1] == tuple(path[-k:])
            step = 1 if k <= 6 else 37
            for i in list(range(0, len(ref), step)) + [len(ref) - 1]:
                pos = F.positions_at(17, k, i)
                assert tuple(path[j] for j in pos) == ref[i] and F.index_of_positions(17, pos) == i
                assert F.subset_index(path, ref[i]) == i and F.subset_index(path, sorted(ref[i])) == i
                assert F.in_path_order(path, sorted(ref[i])) == ref[i]
            if k <= 6:
                got = list(F.stream_all(path, k))
                assert [c for c, _m in got] == [tuple(sorted(t)) for t in ref]
                assert [m for _c, m in got] == [(i, -1, -1, -1) for i in range(len(ref))]
                assert len(set(c for c, _m in got)) == len(ref)                   # distinct sets
            else:
                idx = [len(ref) - 1, 0, 7, 12345, 3]
                got = list(F.stream_sample(path, k, idx))
                assert [c for c, _m in got] == [tuple(sorted(ref[i])) for i in idx]
                assert [m for _c, m in got] == [(i, j, -1, -1) for j, i in enumerate(idx)]
                _raises(IndexError, lambda: list(F.stream_sample(path, k, [len(ref)])))
        # the path is in the order of the walk, not increasing: the canonical form of a candidate is not its path order
        assert any(tuple(sorted(t)) != t for t in F.subset_table(path, 5))
    for n in range(1, 10):
        for k in range(0, n + 1):
            ref = _lex_positions(n, k)
            assert ref == list(itertools.combinations(range(n), k))
            for i, pos in enumerate(ref):
                assert F.positions_at(n, k, i) == pos and F.index_of_positions(n, pos) == i
    _raises(IndexError, lambda: F.positions_at(17, 5, 6188))
    _raises(ValueError, lambda: F.index_of_positions(17, (3, 3, 4)))
    _raises(ValueError, lambda: F.subset_index(K.PATH1["X"], (2447, 1)))
    _raises(ValueError, lambda: F.canonical((5, 5, 6)))
    _raises(ValueError, lambda: F.check_path((1, 2, 2)))


def test_pure_the_children_of_a_hit_family_r7():
    """Plan section 1, R7: the subsets of a hit of A8 with one mechanism fewer, in the order of
    itertools.combinations over the hit's mechanisms in path order: the first child lacks the LAST mechanism of the
    hit along the path, the last child lacks the first."""
    path = K.PATH1["Z"]
    rnd = random.Random(20266)
    hits = []
    for record in (4, 9, 11):
        hits.append((record, tuple(sorted(rnd.sample(list(path), 8)))))
    where = dict((m, i) for i, m in enumerate(path))
    got = list(F.stream_children(path, hits))
    assert len(got) == 3 * 8
    j = 0
    for record, members in hits:
        seq = sorted(members, key=lambda m: where[m])
        kids = F.children(path, members)
        assert [c for c, _g in kids] == list(itertools.combinations(seq, 7))
        for i in range(8):
            child, gone = kids[i]
            assert gone == seq[7 - i] and child == tuple(seq[:7 - i] + seq[8 - i:])
            cand, meta = got[j]
            assert cand == tuple(sorted(child)) and meta == (F.subset_index(path, child), -1, record, gone)
            assert set(members) - set(cand) == {gone} and len(cand) == 7
            j += 1
    _raises(ValueError, lambda: F.children(path, (path[0], 1)))


def _ledger(folder, name="l.json", **kw):
    return L.Ledger6(os.path.join(folder, name), TOY_SHA % ("ledger",), kw.pop("prior", K.PRIOR_S6), **kw)


def _refused_count(led, use, k):
    before = json.dumps(led.d, sort_keys=True)
    disk = _read(led.path)
    _raises(AssertionError, lambda: led.count(use, k), "BUDGET GUARD")
    assert json.dumps(led.d, sort_keys=True) == before and _read(led.path) == disk, "a refused count changed the ledger"


def test_pure_both_guards_of_the_ledger_and_the_order_of_the_reserves():
    """Plan section 2 and section 7 (d).  The guard of an ordinary run: nothing above 50,916 for the session, the
    rows kept apart (the rows of the port check and of the search hold 45,028, the double precision of the search
    never more than 5,500, rule 4's rows 256, 512 and 5,120).  The guard of the repeat of R4.2: 54,208, a use of its
    own, once, taken from what is unused of the 50,916, then reserve 1, then reserve 2.  Every count is on disk
    before it returns; a refused count changes nothing."""
    out = _tmp()
    try:
        led = _ledger(out)
        assert led.total() == K.PRIOR_S6 and led.session_total() == 0 and led.allowance() == 45028
        led.count(K.U_PC_SCREEN, 200)
        led.count(K.U_PC_F64, 200)
        assert json.loads(_read(led.path))["by_use"] == {"port_check_screen": 200, "port_check_f64": 200}   # write-ahead
        led.count(K.U_SCREEN, 39128)
        assert led.room_for(K.U_F64)[0] == 5500 and led.allowance() == 5500
        led.count(K.U_F64, 5500)
        assert led.search_side_room() == 0 and led.allowance() == 0
        for use in K.SEARCH_SIDE_USES:
            _refused_count(led, use, 1)                           # the rows of the search are full
        assert led.certificate_uses(256, repeat=True) is None     # a pass no row foresees: none is left
        for i in range(256):
            uses = led.certificate_uses(256, repeat=False)
            assert uses == (K.U_REEVAL, K.U_R43), (i, uses)
            led.count(uses[0], 1)
            led.count(uses[1], 2)
        assert led.used(K.U_REEVAL) == 256 and led.used(K.U_R43) == 512
        assert led.certificate_uses(256, repeat=False) is None and led.reevaluation_use(256, False) is None
        _refused_count(led, K.U_REEVAL, 1)
        _refused_count(led, K.U_R43, 1)
        led.count(K.U_NVIDIA, 5120)
        _refused_count(led, K.U_NVIDIA, 1)
        assert led.ordinary_total() == led.session_total() == 50916 and led.total() == 496708
        for use in K.ALL_USES:
            if use != K.U_NVIDIA_REPEAT:
                _refused_count(led, use, 1)                       # nothing above 50,916 for an ordinary run
        _raises(KeyError, lambda: led.count("a_use_the_table_does_not_name", 1))
        _raises(KeyError, lambda: led.sub("a_use_the_table_does_not_name"))
        _refused_count(led, K.U_NVIDIA_REPEAT, 1)                 # the repeat is counted by reserve_repeat_r42 only
        assert led.reserves() == {"above_planned": 0, "reserve_1_used": 0, "reserve_2_used": 0, "reserve_2_touched": False}
        # the repeat of R4.2: 3,292 are left of the cap; two bases (5,120) do not fit, one basis (2,560) does
        ok, why = led.repeat_r42_check(5120)
        assert not ok and "do not fit" in why
        _raises(AssertionError, lambda: led.reserve_repeat_r42(5120), "BUDGET GUARD")
        assert led.repeat_r42_check(0)[0] is False
        rec = led.reserve_repeat_r42(2560, info={"list_digest": "x"})
        assert (rec["from_what_was_unused_of_the_planned_total"], rec["from_reserve_1"], rec["from_reserve_2"]) == (0, 2560, 0)
        assert rec["reserve_2_touched"] is False and rec["list_digest"] == "x"
        assert json.loads(_read(led.path))["records"]["repeat_r42"]["rows"] == 2560          # in the same file
        assert led.used(K.U_NVIDIA_REPEAT) == 2560 and led.session_total() == 53476 and led.ordinary_total() == 50916
        assert led.reserves()["reserve_1_used"] == 2560 and not led.reserves()["reserve_2_touched"]
        ok, why = led.repeat_r42_check(1)
        assert not ok and "no third run" in why                   # the repeat is made once
        _raises(AssertionError, lambda: led.reserve_repeat_r42(1), "BUDGET GUARD")
        # the same file opens again, and only as what it is
        again = _ledger(out)
        assert again.d == led.d and again.total() == 499268
        _raises(RuntimeError, lambda: L.Ledger6(led.path, "other weights", K.PRIOR_S6), "another weight file")
        _raises(RuntimeError, lambda: L.Ledger6(led.path, TOY_SHA % ("ledger",), K.PRIOR_S6 + 1))
        t2 = json.loads(json.dumps(K.LEDGER_TABLE))
        t2["reserve_1"] = 2693
        _raises(RuntimeError, lambda: L.Ledger6(led.path, TOY_SHA % ("ledger",), K.PRIOR_S6, table=t2), "another table")

        # the order of the reserves: first what is unused of the 50,916, then reserve 1, then reserve 2
        led = _ledger(out, "l2.json")
        led.count(K.U_SCREEN, 39128)
        led.count(K.U_NVIDIA, 5120)                               # the session has counted 44,248: 6,668 unused
        rec = led.reserve_repeat_r42(5120)
        assert (rec["from_what_was_unused_of_the_planned_total"], rec["from_reserve_1"], rec["from_reserve_2"]) == (5120, 0, 0)
        assert led.session_total() == 49368 and led.reserves()["above_planned"] == 0
        # after the repeat, an ordinary pass is still held by the 50,916 of the ordinary passes and by the 54,208
        assert led.room_for(K.U_F64)[0] == min(5500, 45028 - 39128, 50916 - 44248, 54208 - 49368) == 4840
        led = _ledger(out, "l3.json")
        led.count(K.U_SCREEN, 39128)
        led.count(K.U_F64, 5500)
        led.count(K.U_PC_SCREEN, 400)                             # 45,028
        led.count(K.U_REEVAL, 256)
        led.count(K.U_R43, 512)
        led.count(K.U_NVIDIA, 2560)                               # one basis with hits: 48,356; 2,560 unused
        rec = led.reserve_repeat_r42(5120)                        # a repeat with two bases would be 5,120
        assert (rec["from_what_was_unused_of_the_planned_total"], rec["from_reserve_1"], rec["from_reserve_2"]) == (2560, 2560, 0)
        led = _ledger(out, "l4.json")
        led.count(K.U_SCREEN, 39128)
        led.count(K.U_F64, 5500)
        led.count(K.U_PC_SCREEN, 400)
        led.count(K.U_REEVAL, 256)
        led.count(K.U_R43, 512)
        led.count(K.U_NVIDIA, 5120)                               # 50,916: nothing unused
        assert led.repeat_r42_check(3293)[0] is False             # one more than what remains of the cap
        rec = led.reserve_repeat_r42(3292)                        # all of reserve 1 and all of reserve 2
        assert (rec["from_what_was_unused_of_the_planned_total"], rec["from_reserve_1"], rec["from_reserve_2"]) == (0, 2692, 600)
        assert rec["reserve_2_touched"] is True and led.total() == K.RULE3_CAP and led.reserves()["reserve_2_touched"]
        assert K.reserve_split(50916 + 2692) == {"above_planned": 2692, "reserve_1_used": 2692, "reserve_2_used": 0,
                                                 "reserve_2_touched": False}
        assert K.reserve_split(50916 + 2693)["reserve_2_touched"] is True

        # section 7 (d): a pass that no row foresees comes from what the rows of the search left unused
        led = _ledger(out, "l5.json")
        led.count(K.U_PC_SCREEN, 200)
        led.count(K.U_PC_F64, 200)
        led.count(K.U_SCREEN, 39000)                              # 128 of the candidates' row are unused
        led.count(K.U_F64, 2000)
        assert led.search_side_room() == 45028 - 41400 == 3628
        assert led.certificate_uses(4, repeat=True) == (K.U_REEVAL_AGAIN, K.U_R43_AGAIN)
        led.count(K.U_REEVAL_AGAIN, 1)
        led.count(K.U_R43_AGAIN, 2)
        assert led.search_side_room() == 3625 and led.used(K.U_REEVAL) == 0 and led.used(K.U_R43) == 0
        assert led.certificate_uses(1, repeat=False) == (K.U_REEVAL, K.U_R43)
        led.count(K.U_REEVAL, 1)
        led.count(K.U_R43, 2)
        # a list of ONE hit: its row foresees one certificate; a second certificate is a pass no row foresees
        assert led.certificate_uses(1, repeat=False) == (K.U_REEVAL_AGAIN, K.U_R43_AGAIN)
        assert led.reevaluation_use(1, False) == K.U_REEVAL_AGAIN and led.reevaluation_use(2, False) == K.U_REEVAL
        assert led.reevaluation_use(2, True) == K.U_REEVAL_AGAIN
        # a second port check is counted under the port check's own uses and takes from the same rows
        led.count(K.U_PC_SCREEN, 200)
        led.count(K.U_PC_F64, 200)
        assert led.search_side_room() == 3225 and led.allowance() == 3225
        rep = led.report()
        assert rep["rows"]["rows"][0]["beyond_this_row"] == 400 and rep["rows"]["search_side_counted"] == 45028 - 3225
        sub = led.sub(K.U_R43)
        assert sub.allowance() == 510
        sub.start(2)
        assert led.used(K.U_R43) == 4
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_pure_the_prior_of_rule_3_across_runs_and_its_refusals():
    """Plan section 7: a later run adds the ledger of the last earlier run of session 6 to the prior, with session
    5's refusals; the passes by use and the records of R4.2 travel with it (the double-precision allowance and the
    rows are those of the SESSION, over all its runs)."""
    out = _tmp()
    sha = TOY_SHA % ("prior",)
    try:
        prior_dir = os.path.join(out, K.PRIOR_DIR_NAME)
        os.makedirs(prior_dir)
        assert L.read_prior(None, 0, sha)[0] == K.PRIOR_S6 and L.read_prior(prior_dir, 0, sha)[0] == K.PRIOR_S6
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 1, sha), "absent")
        _raises(K.Refused, lambda: L.read_prior(None, 1, sha), "absent")
        _raises(K.Refused, lambda: L.read_prior(prior_dir, -1, sha))
        for name in ("s6_fast_d17_checkpoint.npz", "r43_checkpoint.json", "r44_checkpoint.json"):
            p = os.path.join(prior_dir, name)
            with open(p, "w") as f:
                f.write("x")
            _raises(K.Refused, lambda: L.read_prior(prior_dir, 0, sha), "checkpoints", "not its ledger")
            os.remove(p)
        # the first run
        run1 = os.path.join(out, "run1")
        os.makedirs(run1)
        led1, info1 = L.open_ledger(os.path.join(run1, K.LEDGER_NAME), sha, prior_dir=None, declared_runs=0)
        assert info1["earlier_runs"] == 0 and L.ledger_runs_counted(led1.d) == 0
        led1.count(K.U_PC_SCREEN, 200)
        led1.count(K.U_SCREEN, 1000)
        led1.count(K.U_F64, 300)
        led1.count(K.U_NVIDIA, 5120)
        led1.record("r42_first", {"rows": 5120, "list_digest": "abc"})
        assert L.ledger_runs_counted(led1.d) == 1
        shutil.copyfile(led1.path, os.path.join(prior_dir, K.LEDGER_NAME))
        # the second run
        prior, info = L.read_prior(prior_dir, 1, sha)
        assert prior == K.PRIOR_S6 + 6620 and info["earlier_runs"] == 1 and info["earlier_passes"] == 6620
        assert info["by_use_in_prior"] == {"port_check_screen": 200, "search_screen": 1000, "search_f64": 300, "nvidia_rows": 5120}
        assert info["records"]["r42_first"]["list_digest"] == "abc" and "note" not in info
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 2, sha), "counts 1 run", "declares 2")
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 1, "other weights"), "not a session-6 ledger")
        p0, i0 = L.read_prior(prior_dir, 0, sha)                  # present but not declared: counted all the same
        assert p0 == prior and "counted" in i0["note"]
        run2 = os.path.join(out, "run2")
        os.makedirs(run2)
        led2, info2 = L.open_ledger(os.path.join(run2, K.LEDGER_NAME), sha, prior_dir=prior_dir, declared_runs=1)
        assert led2.total() == K.PRIOR_S6 + 6620 and led2.session_total() == 6620 and led2.started == 0
        assert led2.used(K.U_F64) == 300 and led2.used(K.U_F64, with_prior=False) == 0
        assert led2.room_for(K.U_F64)[0] == 5200                  # the allowance of the session, not of the run
        assert led2.room_for(K.U_NVIDIA)[0] == 0                  # the row of NVIDIA's module is used
        assert led2.records()["r42_first"]["rows"] == 5120        # what R4.2 reserved travels in the ledger file
        assert L.ledger_runs_counted(led2.d) == 1
        led2.count(K.U_F64, 10)
        assert L.ledger_runs_counted(led2.d) == 2
        rows = K.ledger_rows(led2.d["by_use"], led2.d["by_use_in_prior"], led2.d["table"])
        assert rows["counted_by_the_session"] == 6630 and rows["counted_in_earlier_runs"] == 6620
        assert rows["total_of_rule_3"] == led2.total() and rows["rows"][2]["earlier_runs"] == 300 and rows["rows"][2]["this_run"] == 10
        # the ledger of the second run is the one a third run takes; the first run's would be refused
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 2, sha), "counts 1 run")
        shutil.copyfile(led2.path, os.path.join(prior_dir, K.LEDGER_NAME))
        prior3, info3 = L.read_prior(prior_dir, 2, sha)
        assert prior3 == K.PRIOR_S6 + 6630 and info3["earlier_runs"] == 2 and info3["by_use_in_prior"]["search_f64"] == 310
        # a ledger that is not consistent with itself
        bad = json.loads(_read(led2.path))
        bad["by_use"]["search_f64"] = 11
        with open(os.path.join(prior_dir, K.LEDGER_NAME), "w") as f:
            json.dump(bad, f)
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 2, sha), "not consistent")
        bad = json.loads(_read(led2.path))
        del bad[K.LEDGER_RUNS_KEY]
        with open(os.path.join(prior_dir, K.LEDGER_NAME), "w") as f:
            json.dump(bad, f)
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 2, sha), "does not record how many runs")
        with open(os.path.join(prior_dir, K.LEDGER_NAME), "w") as f:
            f.write("{not json")
        _raises(K.Refused, lambda: L.read_prior(prior_dir, 2, sha), "not a readable ledger")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_pure_the_rows_of_r42_and_their_record_in_one_write():
    """reports/36, m6: NVIDIA's rows and the record that says they were reserved ('r42_first') are written in ONE
    write of the ledger, so that a kill can never leave the rows paid without their record (R4.2 could then never run
    again).  A count that the guard refuses, or whose write fails, leaves neither the count nor the record."""
    out = _tmp()

    def failing_save():
        raise OSError("the test's disk is full")

    try:
        led = _ledger(out)
        led.count(K.U_SCREEN, 1000)
        writes = led.d["writes"]
        first = {"rows": 5120, "list_digest": "L", "code_sha256": {"confirm_hits.py": "c"}}
        led.count(K.U_NVIDIA, 5120, records={"r42_first": first})
        disk = json.loads(_read(led.path))
        assert disk["by_use"][K.U_NVIDIA] == 5120 and disk["records"]["r42_first"] == first
        assert disk["writes"] == led.d["writes"] == writes + 1               # ONE write for the rows and the record
        assert led.records()["r42_first"] == first and _ledger(out).d == led.d
        # refused by the guard: nothing is counted, no record is kept, the file is untouched
        before, text = json.dumps(led.d, sort_keys=True), _read(led.path)
        _raises(AssertionError, lambda: led.count(K.U_NVIDIA, 1, records={"r42_first": {"rows": 1}, "other": 1}),
                "BUDGET GUARD")
        assert json.dumps(led.d, sort_keys=True) == before and _read(led.path) == text
        # the write fails: neither the count nor the new records stay; the older record is back; the file is untouched
        led2 = _ledger(out, "l2.json")
        led2.record("r42_first", {"rows": 7})
        text2 = _read(led2.path)
        real_save = led2._save
        led2._save = failing_save
        _raises(OSError, lambda: led2.count(K.U_NVIDIA, 2560, records={"r42_first": {"rows": 2560}, "new": {"a": 1}}),
                "disk is full")
        led2._save = real_save
        assert led2.records() == {"r42_first": {"rows": 7}} and led2.used(K.U_NVIDIA) == 0 and led2.started == 0
        assert _read(led2.path) == text2
        led2.count(K.U_NVIDIA, 2560, records={"r42_first": {"rows": 2560}})
        disk = json.loads(_read(led2.path))
        assert disk["records"]["r42_first"] == {"rows": 2560} and disk["by_use"][K.U_NVIDIA] == 2560
        led2.count(K.U_SCREEN, 0, records={"note": "x"})                    # a count of nothing still keeps its records
        assert json.loads(_read(led2.path))["records"]["note"] == "x" and led2.used(K.U_SCREEN) == 0
        # the repeat of R4.2: its own record, and any further record, in the same write as its rows
        led3 = _ledger(out, "l3.json")
        led3.count(K.U_SCREEN, 39128)
        writes = led3.d["writes"]
        rec = led3.reserve_repeat_r42(5120, info={"list_digest": "L"}, records={"extra": {"k": 1}})
        disk = json.loads(_read(led3.path))
        assert disk["writes"] == writes + 1 and disk["records"]["extra"] == {"k": 1}
        assert disk["records"]["repeat_r42"]["rows"] == 5120 == rec["rows"] and rec["list_digest"] == "L"
        assert "final" in disk["records"]["repeat_r42"]["note"]              # the split that counts is the final one
        led4 = _ledger(out, "l4.json")
        text4 = _read(led4.path)
        led4._save = failing_save
        _raises(OSError, lambda: led4.reserve_repeat_r42(2560, records={"extra": 1}), "disk is full")
        assert led4.records() == {} and led4.used(K.U_NVIDIA_REPEAT) == 0 and _read(led4.path) == text4
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_pure_there_is_no_third_run():
    """Plan section 4, third text: "There is no third run: a later run of any kind (one that screens nothing, or the
    repeat of R4.2) is the one further run, and the programs refuse another."  A run in a mode other than 'session'
    writes the record 'further_run' into its ledger when it reserves NVIDIA's rows or starts R4.3 or R4.4; the record
    travels with the ledger, and a run whose earlier ledger holds it is refused, whatever its mode -- also when the
    further run counted no pass, so that the declared number of earlier runs did not change."""
    out = _tmp()
    sha = TOY_SHA % ("further-run",)
    try:
        assert K.third_run_refusal(None) is None and K.third_run_refusal({}) is None
        assert K.third_run_refusal({"r42_first": {"rows": 1}, "repeat_r42": {"rows": 1}}) is None
        assert "no third run" in K.third_run_refusal({K.FURTHER_RUN_KEY: True})
        prior_a, prior_b = os.path.join(out, "prior_a"), os.path.join(out, "prior_b")
        runs = dict((name, os.path.join(out, name)) for name in ("run1", "run2", "run2b", "run3"))
        for folder in [prior_a, prior_b] + list(runs.values()):
            os.makedirs(folder)
        # run 1, in the mode 'session': it never writes the record
        led1, info1 = L.open_ledger(os.path.join(runs["run1"], K.LEDGER_NAME), sha, prior_dir=None, declared_runs=0)
        led1.count(K.U_SCREEN, 500)
        text = _read(led1.path)
        assert led1.further_run_records("session", "r43") == {} and led1.mark_further_run("session", "r43") is None
        assert _read(led1.path) == text and K.FURTHER_RUN_KEY not in led1.records()
        assert K.third_run_refusal(info1["records"]) is None
        for folder in (prior_a, prior_b):
            shutil.copyfile(led1.path, os.path.join(folder, K.LEDGER_NAME))
        # run 2, a later run that screens nothing: it may start; when it starts R4.3 it is THE one further run
        led2, info2 = L.open_ledger(os.path.join(runs["run2"], K.LEDGER_NAME), sha, prior_dir=prior_a, declared_runs=1)
        assert K.third_run_refusal(info2["records"]) is None and K.FURTHER_RUN_KEY not in led2.records()
        rec = led2.mark_further_run("no-screen", "r43")
        assert rec["mode"] == "no-screen" and rec["step"] == "r43"
        assert json.loads(_read(led2.path))["records"][K.FURTHER_RUN_KEY]["mode"] == "no-screen"
        text = _read(led2.path)
        assert led2.mark_further_run("no-screen", "r44") == rec               # written once: the first step that started
        assert led2.further_run_records("repeat-r42", "nvidia-reserve") == {} and _read(led2.path) == text
        assert led2.started == 0 and L.ledger_runs_counted(led2.d) == 1       # no pass: its ledger still counts ONE run
        # run 3 after it: refused, whatever its mode would be (the refusal does not look at the mode)
        shutil.copyfile(led2.path, os.path.join(prior_a, K.LEDGER_NAME))
        _prior, info3 = L.read_prior(prior_a, 1, sha)
        why = K.third_run_refusal(info3["records"])
        assert why and "no third run" in why and "no-screen" in why and "r43" in why
        led3, info3 = L.open_ledger(os.path.join(runs["run3"], K.LEDGER_NAME), sha, prior_dir=prior_a, declared_runs=1)
        assert "no third run" in K.third_run_refusal(info3["records"])
        assert led3.records()[K.FURTHER_RUN_KEY] == rec                       # and the record goes on travelling
        # the repeat of R4.2 as the further run: the record is written in the SAME write as its rows
        led2b, info2b = L.open_ledger(os.path.join(runs["run2b"], K.LEDGER_NAME), sha, prior_dir=prior_b, declared_runs=1)
        assert K.third_run_refusal(info2b["records"]) is None
        writes = led2b.d["writes"]
        led2b.reserve_repeat_r42(2560, records=led2b.further_run_records("repeat-r42", "nvidia-reserve"))
        disk = json.loads(_read(led2b.path))
        assert disk["writes"] == writes + 1 and disk["records"]["repeat_r42"]["rows"] == 2560
        assert disk["records"][K.FURTHER_RUN_KEY]["mode"] == "repeat-r42"
        assert disk["records"][K.FURTHER_RUN_KEY]["step"] == "nvidia-reserve"
        shutil.copyfile(led2b.path, os.path.join(prior_b, K.LEDGER_NAME))
        _prior, info3b = L.read_prior(prior_b, 2, sha)                       # it counted passes: two runs are declared
        assert "no third run" in K.third_run_refusal(info3b["records"]) and "repeat-r42" in K.third_run_refusal(info3b["records"])
        # a first reservation of NVIDIA's rows made by a later run (mode no-screen): the same, with 'r42_first'
        led2c = L.Ledger6(os.path.join(out, "c.json"), sha, K.PRIOR_S6)
        records = {"r42_first": {"rows": 2560}}
        records.update(led2c.further_run_records("no-screen", "nvidia-reserve"))
        led2c.count(K.U_NVIDIA, 2560, records=records)
        disk = json.loads(_read(led2c.path))
        assert disk["writes"] == 1 and sorted(disk["records"]) == [K.FURTHER_RUN_KEY, "r42_first"]
        assert "no third run" in K.third_run_refusal(disk["records"])
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _hit(basis, record, n_faults, family="A7"):
    return {"basis": basis, "record": int(record), "n_faults": int(n_faults), "family": family, "distance": 17,
            "members": list(range(int(n_faults)))}


def test_pure_the_list_and_the_alternating_order():
    """Plan section 4: per basis the first 128 hits by (number of faults, record); R4.3 and R4.4 by number of faults
    and, inside one number of faults, 25 from X then 25 from Z in turn."""
    rnd = random.Random(6)
    for trial in range(40):
        hits = {}
        for b in XZ:
            n = rnd.choice((0, 1, 5, 60, 131, 300))
            recs = rnd.sample(range(5000), n)
            hits[b] = [_hit(b, r, rnd.choice((5, 6, 7, 7, 7, 8, 8))) for r in recs]
        limit, chunk = rnd.choice(((128, 25), (128, 25), (10, 3), (1, 1), (7, 25)))
        lists = dict((b, K.first_hits(hits[b], limit)) for b in XZ)
        for b in XZ:
            want = sorted(hits[b], key=lambda h: (h["n_faults"], h["record"]))[:limit]
            assert lists[b] == want and len(lists[b]) == min(limit, len(hits[b]))
            beyond = K.beyond_by_size(hits[b], lists[b])
            assert sum(beyond.values()) == len(hits[b]) - len(lists[b])
            if lists[b] and beyond:
                assert min(beyond) >= max(h["n_faults"] for h in lists[b])     # nothing beyond the list has fewer faults
        order = K.alternating_order(lists, chunk)
        assert order == _ref_alternating(lists, chunk)
        assert sorted(K.hit_id(17, h) for h in order) == sorted(K.hit_id(17, h) for b in XZ for h in lists[b])
        assert [h["n_faults"] for h in order] == sorted(h["n_faults"] for h in order)
        for b in XZ:                                               # each basis keeps the order of its list
            assert [h for h in order if h["basis"] == b] == lists[b]
    # the plan's own case: 128 hits of seven faults per basis
    lists = dict((b, [_hit(b, r, 7) for r in range(128)]) for b in XZ)
    order = K.alternating_order(lists)
    blocks = [(k, len(list(g))) for k, g in itertools.groupby(order, key=lambda h: h["basis"])]
    assert blocks == [("X", 25), ("Z", 25)] * 5 + [("X", 3), ("Z", 3)] and len(order) == 256
    # a basis with none left at a size is skipped; a smaller size comes first whatever the basis
    lists = {"X": [_hit("X", 9, 8)], "Z": [_hit("Z", 1, 7), _hit("Z", 2, 7), _hit("Z", 0, 8)]}
    assert [K.hit_id(17, h) for h in K.alternating_order(lists, 1)] == ["d17:Z:1", "d17:Z:2", "d17:X:9", "d17:Z:0"]
    _raises(ValueError, lambda: K.alternating_order({"X": [_hit("X", 2, 7), _hit("X", 1, 7)], "Z": []}))
    _raises(ValueError, lambda: K.alternating_order({"X": [_hit("Z", 1, 7)], "Z": []}))
    _raises(ValueError, lambda: K.first_hits([_hit("X", 1, 7), _hit("X", 1, 8)]))
    assert K.nvidia_rows({"X": 128, "Z": 128}) == (["X", "Z"], 256, 5120) and K.nvidia_rows({"Z": 3}) == (["Z"], 256, 2560)


def test_pure_the_three_outcomes_of_r42_and_its_one_repeat():
    """Plan section 4, R4.2: (a) it ran: every case of the dump complete and the comparison ended with 30 or 0;
    (b) a hard check failed: the comparison's code 1; (c) anything else: not decided.  The repeat: only after (c),
    once, for the whole list, with confirm_hits.py and my copy unchanged."""
    oc = K.r42_outcome
    assert oc(True, True, 0, True, 30) == (K.R42_RAN, [])
    assert oc(True, True, 0, True, 0) == (K.R42_RAN, [])
    assert oc(True, True, 0, True, 1)[0] == K.R42_HARD
    assert oc(True, True, 0, True, 30, hard=["a hard line"])[0] == K.R42_HARD
    assert oc(False, False, None, False, 1)[0] == K.R42_HARD              # a hard check failed wins over everything
    for args, kw, word in (((False, False, None, False, None), {}, "could not be prepared"),
                           ((True, False, None, False, None), {}, "not reserved"),
                           ((True, True, None, False, None), {}, "not launched"),
                           ((True, True, 1, False, None), {}, "exit code 1"),
                           ((True, True, 124, True, None), {}, "exit code 124"),
                           ((True, True, 137, False, None), {}, "MANIFEST"),
                           ((True, True, 0, False, 30), {}, "MANIFEST"),
                           ((True, True, 0, True, None), {}, "comparison was not run"),
                           ((True, True, 0, True, 7), {}, "exit code 7"),
                           ((True, True, 0, True, 9), {}, "exit code 9"),
                           ((True, True, 0, True, 124), {}, "exit code 124"),
                           ((True, True, 0, True, 30), {"incomplete": ["a case"]}, "incomplete"),
                           ((True, True, 0, True, 30), {"errors": ["an error"]}, "program error"),
                           ((True, True, 0, True, 30), {"problems": ["a problem"]}, "problem")):
        got, why = oc(*args, **kw)
        assert got == K.R42_NOT_DECIDED and any(word in w for w in why), (args, kw, why)
    # a dump cut after its first case: the manifest is there and the comparison ends with 30 as soon as one hit is
    # confirmed at one p; the outcome is still 'not decided' (reports/36, M1)
    assert oc(True, True, 124, True, 30)[0] == K.R42_NOT_DECIDED
    assert oc(True, True, 0, True, 30, incomplete=["p = 0.003 never ran"])[0] == K.R42_NOT_DECIDED
    # plan section 4, third text: with any outcome but 'ran' the step R4.2 is 'not decided' for EVERY (hit, p),
    # whatever the comparison found on the cases that did run; with 'ran' it is what the comparison found
    for found in (True, False, None):
        assert K.r42_step(K.R42_RAN, found, "the comparison's own reason") == (found, "the comparison's own reason")
        for outcome in (K.R42_NOT_DECIDED, K.R42_HARD, None, "", "anything else"):
            value, why = K.r42_step(outcome, found, "the comparison's own reason")
            assert value is None and "no (hit, p) counts as held" in why, (outcome, found, value, why)
    code = {"confirm_hits.py": "c1", "reference_dump.py": "d1", "my_copy": {"model.py": "m1", "encode.py": "e1"}}
    first = {"rows": 5120, "list_digest": "L", "code_sha256": json.loads(json.dumps(code))}
    ref = K.repeat_r42_refusal
    assert "no first R4.2" in ref({}, "L", code)
    assert ref({"r42_first": first}, "L", code) is None                    # ended before its outcome was recorded
    assert ref({"r42_first": first, "r42_outcome_first": {"outcome": K.R42_NOT_DECIDED}}, "L", code) is None
    assert "not repeated" in ref({"r42_first": first, "r42_outcome_first": {"outcome": K.R42_RAN}}, "L", code)
    assert "a defect" in ref({"r42_first": first, "r42_outcome_first": {"outcome": K.R42_HARD}}, "L", code)
    assert "no third run" in ref({"r42_first": first, "repeat_r42": {"rows": 1}}, "L", code)
    assert "whole list" in ref({"r42_first": first}, "another list", code)
    for name in ("confirm_hits.py", "reference_dump.py"):
        c2 = json.loads(json.dumps(code))
        c2[name] = "changed"
        assert name in ref({"r42_first": first}, "L", c2)
    c2 = json.loads(json.dumps(code))
    c2["my_copy"]["model.py"] = "changed"
    assert "my copy: model.py" in ref({"r42_first": first}, "L", c2)
    c2 = json.loads(json.dumps(code))
    c2["my_copy"] = {}
    assert ref({"r42_first": first}, "L", c2) is not None
    rows = {"Z": [{"record": 3, "members": [9, 2]}], "X": [{"record": 1, "members": [5, 4]}, {"record": 0, "members": [7]}]}
    assert K.list_digest_text(rows) == '{"X": [[1, [4, 5]], [0, [7]]], "Z": [[3, [2, 9]]]}'
    assert K.list_digest_text(rows) != K.list_digest_text({"X": rows["X"][::-1], "Z": rows["Z"]})


def _facts(a5=(6188, 6188), a6=(12376, 12376), a7=((400, 0), (400, 0)), a8=((300, 0), (300, 0)), r7=((0, 0), (0, 0)),
           certified=(), r42=None, stopped=None):
    """Facts as s6_summary.facts_for_readings builds them: per family and basis (evaluated, hits)."""
    def fam(size, kind, pop, planned, per):
        bases = {}
        for b, v in zip(XZ, per):
            ev, hits = (v, 0) if isinstance(v, int) else v
            done = ev == planned if kind != "children" else True
            e = {"evaluated": ev, "ended": done, "hits": hits, "hits_p": {"0.006": hits, "0.003": hits}, "k_null": None,
                 "interval": None}
            if kind == "sample" and done:                 # as s6_search_step.family_report6: K without a hit, else the interval
                if hits == 0:
                    e["k_null"] = K.largest_k_null(pop, planned)
                else:
                    e["interval"] = list(K.hypergeom_interval(pop, planned, hits))
            bases[b] = e
        return {"size": size, "kind": kind, "population": pop, "planned": planned, "bases": bases}

    fams = {"A5": fam(5, "all", 6188, 6188, a5), "A6": fam(6, "all", 12376, 12376, a6),
            "A7": fam(7, "sample", 19448, 400, a7), "A8": fam(8, "sample", 24310, 300, a8),
            "R7": fam(7, "children", 19448, 300, r7)}
    by_size = {}
    for f in fams.values():
        for e in f["bases"].values():
            by_size[f["size"]] = by_size.get(f["size"], 0) + e["hits"]
    return {"stopped": stopped, "searched": True, "bases": list(XZ), "families": fams,
            "hits_total": sum(by_size.values()), "hits_by_size": dict((str(k), v) for k, v in by_size.items()),
            "candidates": sum(e["evaluated"] for f in fams.values() for e in f["bases"].values()),
            "inside_margin": 12, "screen_inside_margin": 15, "decided_by_the_screen_alone": 34000,
            "certified": list(certified),
            "not_certified": {"failing_steps": {"R4.4 at p=0.003": 2}, "undecided_steps": {}}, "r42": r42 or {},
            "pm_alone_fails_by_size": {}, "both_fail_by_size": {}, "screen_hits_not_reevaluated_by_size": {}}


def _sentences(facts):
    rd = K.readings(facts)
    ids = [s["id"] for s in rd["sentences"]]
    assert len(set(ids)) == len(ids) and all(i in K.READING_IDS for i in ids)
    return rd, dict((s["id"], s) for s in rd["sentences"])


def test_pure_the_sentences_fixed_in_advance():
    """Plan section 5: the fifteen sentences, each with its identifier, applied mechanically to the facts."""
    # no hit at all
    rd, s = _sentences(_facts())
    assert [x["id"] for x in rd["sentences"]] == list(K.READING_IDS) and rd["not_decided"] is None
    assert not s["S5.01"]["applies"] and not s["S5.02"]["applies"] and not s["S5.03"]["applies"] and not s["S5.04"]["applies"]
    assert s["S5.05"]["applies"] and "all 6,188 subsets of five" in s["S5.05"]["text"]
    assert "all 12,376 subsets of six" in s["S5.05"]["text"] and "a uniform sample of 400 of the 19,448" in s["S5.05"]["text"]
    assert "at most 143 failing subsets of seven" in s["S5.05"]["text"] and "at most 240 failing subsets of eight" in s["S5.05"]["text"]
    assert "unexpected and unexplained" in s["S5.05"]["text"] and "NVIDIA's code then never ran" in s["S5.05"]["text"]
    assert not s["S5.06"]["applies"] and "not written" in s["S5.06"]["text"]
    assert "not shown by this session" in s["S5.06"]["text"]                 # no hit at all: the parenthesis is true
    assert s["S5.07"]["applies"] and "34,000" in s["S5.07"]["text"] and "not on a proof" in s["S5.07"]["text"]
    # two counts, each named (reports/36, m8): the screen's own, and the one of the stored margin
    assert "15 candidates had a screen decision inside the margin of rule 1b" in s["S5.07"]["text"]
    assert "and 12 have the smallest |logit| of a decision of their stored record inside it" in s["S5.07"]["text"]
    # a sample without a hit is given with K and NO interval (plan section 5, third text; reports/36, m2)
    t8 = s["S5.08"]["text"]
    assert s["S5.08"]["applies"] and "0 to 176" not in t8 and "0 to 295" not in t8 and "exact 95 % interval" not in t8
    assert ("A7 basis X: no hit at either p among the 400 drawn of 19,448; at 95 % this leaves at most 143 failing "
            "subsets of seven") in t8
    assert ("A8 basis Z: no hit at either p among the 300 drawn of 24,310; at 95 % this leaves at most 240 failing "
            "subsets of eight") in t8
    assert s["S5.09"]["applies"] and "d = 17: none certified in this session (8.5)" in s["S5.09"]["text"]
    assert not s["S5.10"]["applies"] and not s["S5.11"]["applies"] and not s["S5.13"]["applies"]
    assert s["S5.12"]["applies"] and s["S5.14"]["applies"] and s["S5.15"]["applies"]
    # no hit, and no subset of eight was evaluated: nothing is said about eight faults (reports/36, m1)
    for kw in (dict(a8=((0, 0), (0, 0))), dict(a8=((0, 0), (0, 0)), a5=(0, 0), a6=(0, 0))):
        rd, s = _sentences(_facts(**kw))
        assert s["S5.05"]["applies"] and "unexpected and unexplained" not in s["S5.05"]["text"]
        assert "No subset of eight was evaluated: nothing is said about eight faults." in s["S5.05"]["text"]
        assert "NOT WRITTEN: 'no failing set of five to eight faults was found at d = 17'" in s["S5.05"]["text"]
    rd, s = _sentences(_facts(a8=((100, 0), (0, 0))))                        # some subsets of eight were evaluated
    assert "unexpected and unexplained" in s["S5.05"]["text"] and "No subset of eight" not in s["S5.05"]["text"]
    # A7 and A8 without a hit, but hits elsewhere: these programs DID find a failing set (reports/36, m7)
    rd, s = _sentences(_facts(a6=((12376, 2), 12376)))
    assert not s["S5.06"]["applies"] and "not written" in s["S5.06"]["text"]
    assert "not shown by this session" not in s["S5.06"]["text"] and not s["S5.05"]["applies"]
    # the screen's own count was not recorded by the search: said, not invented
    f = _facts()
    del f["screen_inside_margin"]
    rd, s = _sentences(f)
    assert "a number that the search did not record of candidates had a screen decision" in s["S5.07"]["text"]
    # hits, none certified; R4.2 could not run
    f = _facts(a7=((400, 3), (400, 0)), a8=((300, 60), (300, 0)), r7=((250, 9), (0, 0)),
               r42={"outcome": K.R42_NOT_DECIDED, "reasons": ["the dump ended with exit code 124"]})
    rd, s = _sentences(f)
    assert not s["S5.01"]["applies"] and s["S5.04"]["applies"] and "72 hit(s)" in s["S5.04"]["text"]
    assert "7: 12, 8: 60" in s["S5.04"]["text"] and "none is certified" in s["S5.04"]["text"]
    assert not s["S5.05"]["applies"] and s["S5.06"]["applies"] and "A7: 3, A8: 60" in s["S5.06"]["text"]
    assert s["S5.10"]["applies"] and "could not run (the dump ended with exit code 124)" in s["S5.10"]["text"]
    assert "certifies nothing" not in s["S5.10"]["text"]                      # the comparison found nothing to report
    assert "R7 is adaptive" in s["S5.08"]["text"] and "basis X 250 candidate(s), 9 hit(s)" in s["S5.08"]["text"]
    lo, hi = K.hypergeom_interval(24310, 300, 60)
    assert "%s to %s failing subsets of the 24,310" % ("{:,}".format(lo), "{:,}".format(hi)) in s["S5.08"]["text"]
    assert "A7 basis X: 3 hit(s) at either p among the 400 drawn" in s["S5.08"]["text"]      # with hits: the interval
    assert "A7 basis Z: no hit at either p among the 400 drawn of 19,448; at 95 %" in s["S5.08"]["text"]
    # the same, when NVIDIA's dump was cut after its first case (reports/36, M1): the comparison confirmed the hits at
    # one p; that is reported as information; R4.2 is 'not decided' for every hit and no sentence speaks of a certificate
    f = _facts(a7=((400, 3), (400, 0)), a8=((300, 60), (300, 0)),
               r42={"outcome": K.R42_NOT_DECIDED, "reasons": ["the dump ended with exit code 124"],
                    "information": {"held": 63, "not_held": 0, "not_compared": 63}})
    rd, s = _sentences(f)
    assert not s["S5.01"]["applies"] and not s["S5.02"]["applies"] and not s["S5.03"]["applies"] and s["S5.04"]["applies"]
    t10 = s["S5.10"]["text"]
    assert s["S5.10"]["applies"] and t10.startswith("R4.2 could not run (the dump ended with exit code 124)")
    assert "R4.2 is 'not decided' for every hit of the list" in t10 and "certifies nothing" in t10
    assert "the comparison confirmed 63 (hit, p) as shipped and did not confirm 0; 63 (hit, p) were not compared" in t10
    assert "d = 17: none certified in this session (8.5)" in s["S5.09"]["text"]
    # S5.10 with hits: its three branches are exhaustive (it ran / a hard check failed / it could not run)
    for r42, start in (({"outcome": K.R42_RAN, "hits_compared": 63, "rows_per_basis": 256}, "R4.2 ran:"),
                       ({"outcome": K.R42_HARD}, "A hard check of R4.2 failed"),
                       ({"outcome": K.R42_NOT_DECIDED, "reasons": ["x"]}, "R4.2 could not run (x)"),
                       ({}, "R4.2 could not run (no outcome of R4.2 is recorded)"),
                       (None, "R4.2 could not run (no outcome of R4.2 is recorded)")):
        rd, s = _sentences(_facts(a7=((400, 3), (400, 0)), a8=((300, 60), (300, 0)), r42=r42))
        assert s["S5.10"]["applies"] and s["S5.10"]["text"].startswith(start), (r42, s["S5.10"]["text"])
        assert not s["S5.01"]["applies"] and s["S5.04"]["applies"]            # no certified set in these facts
    # a certified set of seven faults from R7, the smaller sizes exhaustive and empty
    cert = [{"id": "d17:X:19000", "size": 7, "family": "R7", "basis": "X", "ps": ["0.006"], "a2": {"0.006": K.VERDICT_BELOW}},
            {"id": "d17:X:18700", "size": 8, "family": "A8", "basis": "X", "ps": ["0.006", "0.003"],
             "a2": {"0.006": K.VERDICT_ABOVE, "0.003": K.VERDICT_BELOW}}]
    f = _facts(a7=((400, 3), (400, 0)), a8=((300, 60), (300, 0)), r7=((250, 9), (0, 0)), certified=cert,
               r42={"outcome": K.R42_RAN, "hits_compared": 72, "rows_per_basis": 256})
    rd, s = _sentences(f)
    assert s["S5.01"]["applies"] and "A failing set of 7 faults is certified at d = 17" in s["S5.01"]["text"]
    assert "family R7" in s["S5.01"]["text"] and "fewer than half the code distance (8.5)" in s["S5.01"]["text"]
    assert "upper bound" in s["S5.01"]["text"] and "7: 1, 8: 1" in s["S5.01"]["text"]
    assert s["S5.02"]["applies"] and "Nothing off that path was examined" in s["S5.02"]["text"]
    assert s["S5.03"]["applies"] and "five faults: all 6,188 subsets" in s["S5.03"]["text"]
    assert "six faults: all 12,376 subsets" in s["S5.03"]["text"] and s["S5.03"]["text"].count("no hit") == 2
    assert "It is not said that the smallest failing weight at d = 17 is 7" in s["S5.03"]["text"]
    assert not s["S5.04"]["applies"] and "d = 17: 7 (8.5)" in s["S5.09"]["text"]
    assert s["S5.10"]["applies"] and "agreed with NVIDIA's code at d = 17 on the 72 hit(s)" in s["S5.10"]["text"]
    assert "NOT 'was validated at d = 17'" in s["S5.10"]["text"]
    assert s["S5.11"]["applies"] and "d17:X:18700 at p = 0.006" in s["S5.11"]["text"]
    # an exhaustive family that did not end is neither 'all' nor a sample; a sample that was cut has no interval
    cert8 = [dict(cert[1])]
    f = _facts(a5=(6188, 6188), a6=(12376, 5000), a7=((120, 1), (0, 0)), a8=((300, 60), (300, 0)), certified=cert8)
    rd, s = _sentences(f)
    t = s["S5.03"]["text"]
    assert "basis X: all 12,376" in t and "basis Z: the first 5,000 in the order of enumeration of the 12,376" in t
    assert "neither a sample nor 'all'" in t and "the first 120 drawn of a sample of 400" in t
    assert "given without an interval" in t and "NOT 'found empty'" in t        # seven faults: one hit, not certified
    assert "the sample was cut, so it is given without an interval" in s["S5.08"]["text"]
    assert "A7 basis Z: not evaluated" in s["S5.08"]["text"]
    # screen hits that were not re-evaluated, one of them with fewer faults than the smallest hit
    f = _facts(a8=((300, 60), (300, 0)))
    f["screen_hits_not_reevaluated_by_size"] = {"6": 2, "8": 1}
    rd, s = _sentences(f)
    assert s["S5.13"]["applies"] and "FEWER FAULTS (6) THAN THE SMALLEST HIT (8)" in s["S5.13"]["text"]
    # a session that stopped: nothing about what was found is evaluated
    rd, s = _sentences(_facts(stopped={"code": 15, "why": "the screen disagrees with my copy", "hard_check_failed": False}))
    assert rd["not_decided"] and sorted(s) == ["S5.14", "S5.15"]
    rd, s = _sentences(_facts(stopped={"code": 11, "why": "a hard check of R4.2 failed", "hard_check_failed": True}))
    assert sorted(s) == ["S5.10", "S5.14", "S5.15"] and "withdraws them" in s["S5.10"]["text"]
    rd, s = _sentences(_facts(a8=((300, 2), (300, 0)), r42={"outcome": K.R42_HARD}))
    assert "withdraws them" in s["S5.10"]["text"]


def test_pure_the_exact_numbers_of_the_samples():
    """Plan section 5: for a sample WITHOUT replacement the numbers are exact (hypergeometric), in integers."""
    from fractions import Fraction

    def pmf(N, Kf, n, i):
        return Fraction(math.comb(Kf, i) * math.comb(N - Kf, n - i), math.comb(N, n))

    for N in (5, 8, 12):
        for n in range(0, N + 1):
            k0 = K.largest_k_null(N, n)
            ok = [Kf for Kf in range(0, N + 1) if pmf(N, Kf, n, 0) >= Fraction(1, 20)]
            assert k0 == max(ok), (N, n, k0, ok)
            for x in range(0, n + 1):
                lo, hi = K.hypergeom_interval(N, n, x)
                up = [Kf for Kf in range(N + 1) if sum(pmf(N, Kf, n, i) for i in range(x, n + 1)) > Fraction(1, 40)]
                dn = [Kf for Kf in range(N + 1) if sum(pmf(N, Kf, n, i) for i in range(0, x + 1)) > Fraction(1, 40)]
                assert (lo, hi) == (min(up), max(dn)) and lo <= hi, (N, n, x, lo, hi)
    assert K.largest_k_null(19448, 400) == 143 and K.largest_k_null(24310, 300) == 240       # as the plan states them
    for N, n, k0 in ((19448, 400, 143), (24310, 300, 240)):
        assert 20 * math.comb(N - k0, n) >= math.comb(N, n) > 20 * math.comb(N - k0 - 1, n)
    assert K.hypergeom_interval(19448, 400, 0)[0] == 0 and K.hypergeom_interval(24310, 300, 300)[1] == 24310
    assert K.hypergeom_interval(100, 100, 37) == (37, 37)                                    # the whole population
    _raises(ValueError, lambda: K.hypergeom_interval(10, 5, 6))
    _raises(ValueError, lambda: K.largest_k_null(10, 11))


def test_pure_strict_json_and_the_declaration():
    """A file of the small results is strict JSON (part A's module stores an infinite weight for a class without a
    matching: reports/30); the declaration of earlier runs is one line."""
    out = _tmp()
    try:
        obj = {"a": float("inf"), "b": [float("nan"), -float("inf"), 1.5, (1, 2)], 3: {"c": {2, 1}}, "d": None, "e": True}
        assert K.json_safe(obj) == {"a": "Infinity", "b": ["NaN", "-Infinity", 1.5, [1, 2]], "3": {"c": [1, 2]}, "d": None,
                                    "e": True}
        p = os.path.join(out, "x.json")
        K.write_json_strict(p, obj)
        text = _read(p)
        assert _strict_json(p)["a"] == "Infinity" and "NaN" in text and not re.search(r"(?<!\")\b(NaN|Infinity)\b(?!\")", text)
        with open(os.path.join(out, "loose.json"), "w") as f:
            json.dump({"a": float("inf")}, f)
        _raises(AssertionError, lambda: _strict_json(os.path.join(out, "loose.json")), "not JSON")
    finally:
        shutil.rmtree(out, ignore_errors=True)
    assert K.parse_declaration("# a comment\n\nearlier_runs_of_session6: 0\n") == 0
    assert K.parse_declaration("earlier_runs_of_session6: 2") == 2
    for bad in ("", "earlier_runs_of_session5b: 0", "earlier_runs_of_session6: -1", "earlier_runs_of_session6: one",
                "earlier_runs_of_session6: 0\nearlier_runs_of_session6: 0", "0"):
        _raises(ValueError, lambda: K.parse_declaration(bad))


def test_pure_the_run_script_carries_the_plan():
    """vm/run_session6.sh: the step limits of plan section 6, the arguments of R4.2 that plan section 4 fixes, the
    three modes, the commands of src/session6.py that it calls, and the files that the code dataset must carry."""
    sh = _read(ROOT, "vm", "run_session6.sh")
    for name, value in (("SETUP_WINDOW_MIN", 15), ("LIMIT_01", 30), ("LIMIT_SEARCH", 70), ("SEARCH_CHECKS_MIN", 10),
                        ("LIMIT_NVIDIA", 40), ("NV_SETUP_MIN", 10), ("NV_DUMP_MIN", 20), ("NV_CONFIRM_MIN", 10),
                        ("LIMIT_R43", 120), ("LIMIT_R44", 40), ("LIMIT_SUMMARY", 10)):
        assert re.search(r"^%s=%d\b" % (name, value), sh, re.M), "%s=%d is not in the run script" % (name, value)
    assert dict(K.STEP_LIMITS_MIN)["02 the search"] == 70 and sum(v for _n, v in K.STEP_LIMITS_MIN) == 325
    assert re.search(r'^MARGIN_FAST="0\.014380839148401492"', sh, re.M) and repr(K.MARGIN_FAST) == "0.014380839148401492"
    assert re.search(r"^BATCH_EXACT=64\b", sh, re.M) and K.R42_BATCH_EXACT == 64
    assert '--batch-exact "${BATCH_EXACT}"' in sh and '--margin "${MARGIN_FAST}"' in sh
    assert sh.count("--no-zero-row") >= 2 and "--calib-shots 0" in sh and "--no-emulation" in sh
    assert 'MODE="${1:-${IDEA_A_S6_MODE:-session}}"' in sh
    for mode in K.MODES:
        assert mode in sh
    src = _read(SRC, "session6.py")
    m = re.search(r"^COMMANDS = \((.*?)\)", src, re.M | re.S)
    commands = re.findall(r'"([a-z0-9-]+)"', m.group(1))
    assert set(commands) == {"plan-pin", "declaration", "check-inputs", "port-check", "search", "nvidia-rows",
                             "nvidia-reserve", "nvidia-outcome", "nvidia-passes", "r43", "r44", "summarize"}
    called = set(re.findall(r'session6\.py"\s+([a-z0-9-]+)', sh))
    assert called == set(commands), (sorted(called), sorted(commands))
    for name in ("tests/run_all.py", "tests/test_session5b.py", "tests/test_session6.py", "reference_dump.py",
                 "confirm_hits.py", "rules_gate.py", K.RADIUS_MODULE + ".py"):
        assert name in sh and os.path.isfile(os.path.join(SRC, *name.split("/"))), name
    for name in (K.INPUTS_DIR_NAME, K.DECLARATION_NAME, K.PRIOR_DIR_NAME, K.PLAN_NAME, "REGLAS_DE_PARADA.md"):
        assert name in sh, name
    # the exit codes of the session (plan section 6) are the only ones the script ends with
    ends = set(int(x) for x in re.findall(r"^\s*(?:[0-9*]+\)\s*)?exit ([0-9]+)", sh, re.M))
    stops = set(int(x) for x in re.findall(r"stop_session ([0-9]+)", sh))
    assert stops <= set(K.STOP_CODES), sorted(stops)
    assert (ends | stops) - {1, 2} <= set(K.EXIT_TEXT), sorted(ends | stops)
    for code in (0, 14, 20, 21):
        assert code in ends, code
    # the ONE constant of the plan's SHA-256 is read from the code; the rules gate comes first; the self-checks before
    # the first counted pass; NVIDIA's rows are reserved BEFORE its dump; R4.2, then R4.3, then R4.4
    assert K.PLAN6_SHA256 not in sh and "plan-pin" in sh
    assert sh.index('rules_gate.py" --rules') < sh.index("plan-pin") < sh.index("check-inputs")
    steps = ["run_step 01_selfcheck ", "run_step 01_selfcheck_5b", "run_step 01_selfcheck_6", "run_step 01_port_check",
             "run_step 02_search", "run_step 03a_nvidia_rows", "run_step 03c_reserve", "run_step 03d_dump",
             "run_step 03e_confirm", "run_step 03f_outcome", "run_step 04_r43", "run_step 05_r44"]
    where = [sh.index(x) for x in steps]
    assert where == sorted(where) and all(sh.count(x) == 1 for x in steps)
    assert K.NVIDIA_COMMIT in sh and K.FAST_SHA256 in sh and K.FAST_NAME in sh
    assert "MIN_GPU_CAPABILITY_MAJOR=7" in sh and "MIN_GPU_CAPABILITY_MINOR=5" in sh           # rule 1(b): a T4 or newer
    assert "accurate" not in sh.lower().replace("inaccurate", "")                              # the Fast model only
    # plan section 3: the checks after the families come BEFORE rule 4 (reports/36, m4): R4.2 and R4.3 / R4.4 are
    # entered only with hits on the list AND with those checks made
    assert re.search(r"^RULE4_OK=1$", sh, re.M) and re.search(r"^\s+RULE4_OK=0$", sh, re.M)
    assert sh.count('if [ "${LIST_TOTAL}" -gt 0 ] && [ "${RULE4_OK}" = "1" ]; then') == 2
    assert not re.search(r'^if \[ "\$\{LIST_TOTAL\}" -gt 0 \]; then', sh, re.M)
    assert sh.index("RULE4_OK=1") < sh.index("run_step 03a_nvidia_rows") < sh.index("run_step 04_r43")
    # the order of the families that the script names is the plan's (third text)
    assert "A7, A8, R7, A5, A6" in sh and "A5, A6, A7, A8, R7" not in sh
    # the two notebooks, when the repository is at hand (they are not part of the code dataset)
    kaggle = os.path.dirname(ROOT)
    for folder, kid, gpu in (("notebook_s6", "KAGGLE_ACCOUNT/ideaa-session-6", True),
                             ("notebook_s6_selfcheck", "KAGGLE_ACCOUNT/ideaa-s6-selfcheck", False)):
        meta = os.path.join(kaggle, folder, "kernel-metadata.json")
        if not os.path.isfile(meta):
            continue
        km = json.loads(_read(meta))
        assert km["id"] == kid and km["is_private"] is True and km["enable_gpu"] is gpu and km["enable_internet"] is True
        assert sorted(km["dataset_sources"]) == ["KAGGLE_ACCOUNT/ideaa-decoder-audit-code", "KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights"]
        text = _read(kaggle, folder, km["code_file"])
        if gpu:
            mode = re.search(r'^MODE = "([a-z0-9-]+)"', text, re.M)      # "session" for a first run (PASOS_KAGGLE_S6.md)
            assert km["machine_shape"] == "NvidiaTeslaT4" and mode and mode.group(1) in K.MODES
            m = re.search(r"^REQUIRED_CODE_FILES = \((.*?)^\)", text, re.M | re.S)
            names = re.findall(r'"([A-Za-z0-9_./]+)"', m.group(1)) + [K.PLAN_NAME, K.DECLARATION_NAME]
            assert len(names) > 50 and "vm/run_session6.sh" in names and "src/tests/test_session6.py" in names
            for name in names:
                assert os.path.isfile(os.path.join(ROOT, *name.split("/"))), "the code dataset lacks %s" % (name,)
            for name in (K.LEDGER_NAME, K.PASSES_NAME, K.PRIOR_DIR_NAME, K.search_tag(), "IDEA_A_S6_MODE", "SESSION6_SUMMARY.txt"):
                assert name in text, name
        else:
            assert "test_session6.py" in text and "test_session5b.py" in text and "run_session6.sh" in text


# ----------------------------------------------------------------------------
# THE TOY WORLD of the tests named test_toy_* (no Stim, no PyMatching, no PyTorch)
# ----------------------------------------------------------------------------
#
# One basis of the toy world has the 24 detectors of d = T = 3 (six groups of four; encode.py and pipeline.py are used
# as they are).  The matcher's graph is ONE CHAIN of n_path edges of weight 2 from the boundary to the boundary through
# n_path - 1 detectors, whose last edge flips the observable -- the only logical path, and so "path 1" -- plus two
# short edges inside the first group of detectors: (0, 1), which flips the observable, and (2, 3).  The undecomposed
# model lists one mechanism per edge and a few more that are not edges, in a scrambled order (so that path order is not
# increasing, as at d' = 17).  The chain avoids the first group and the group that the network input does not carry.
#
# The matcher (_ToyMatcher) decodes a syndrome on the chain EXACTLY (the lighter of the two sets of chain edges with
# that boundary), so PyMatching alone is right on every subset of the path with fewer than n_path / 2 mechanisms.
# When the four detectors of the first group fire as well -- which is what the "firing" network below does to every
# input -- an exact matcher would always flip the class through the edge (0, 1); the toy matcher flips it only when
# the set holds the LAST TWO edges of the chain and at least `threshold` edges.  A candidate is therefore a hit, with
# the firing network, exactly when it holds those two mechanisms and has at least `threshold` mechanisms: the tests
# know which candidates are hits without running anything.  On such a set the toy matcher does what an exact matcher
# does on its graph, so R4.4 (exact_matching.py, on the same graph) holds at the reference p; at the other p the
# graph has two more edges, (0, 2) and (1, 3), which tie the two classes of the residual: R4.4 is then decided and
# does not hold.
#
# The two networks: the FIRING network (all weights zero; output biases -1, -1, 0.5, 0.5) proposes no data correction
# and predicts a measurement flip everywhere, whatever the input: its residual is the raw syndrome with the first group
# flipped.  It gives a correction on the zero syndrome, so stop rule 2 is switched off where it is used.  The RANDOM
# network (first layer on the syndrome channels only, hidden biases zero, output bias < 0) passes stop rule 2 by
# construction; with it the residual is whatever comes out, and the toy matcher answers a syndrome it does not know
# with a fixed linear functional.

class _ToyCircuit(object):
    """What the port check needs of a circuit: a sampler of detection events (every mechanism fires independently)."""

    def __init__(self, toy, p):
        self.toy, self.p, self.num_detectors = toy, float(p), toy.ndet

    def __str__(self):
        return "toy circuit: basis %s, %d edges on the path, p=%g, chain %r" % (self.toy.basis, self.toy.n_path, self.p,
                                                                                self.toy.chain)

    def compile_detector_sampler(self, seed=None):
        return _ToySampler(self, seed)


class _ToySampler(object):
    def __init__(self, circ, seed):
        self.circ, self.seed = circ, seed

    def sample(self, shots, separate_observables=True):
        toy = self.circ.toy
        np = toy.np
        rng = np.random.default_rng(self.seed)
        fire = (rng.random((int(shots), toy.n_mech)) < toy.probs[self.circ.p][None, :]).astype(np.int64)
        dets = ((fire @ toy.sym[:toy.n_mech].astype(np.int64)) & 1).astype(bool)
        obs = ((fire @ toy.obsv[:toy.n_mech].astype(np.int64)) & 1).astype(bool).reshape(-1, 1)
        return dets, obs


class _ToyMatcher(object):
    """The stand-in for pymatching.Matching on the toy graph: boundary, edges() and decode_batch()."""

    def __init__(self, toy, which):
        self.toy, self.which = toy, int(which)
        self.boundary = set()
        self.num_detectors = toy.ndet
        self.scale = 1.0 if self.which == 0 else 1.25
        self.calls = 0

    def graph_edges(self):
        t = self.toy
        return list(t.chain_edges) + list(t.pair_edges) + (list(t.tie_edges) if self.which else [])

    def edges(self):
        for u, v, par, w in self.graph_edges():
            yield u, v, {"fault_ids": {0} if par else set(), "weight": float(w) * self.scale, "error_probability": 0.1}

    def decode_batch(self, arr):
        self.calls += 1
        return self.toy.decode(arr).reshape(-1, 1)


class _Toy(object):
    """One basis of the toy world: every attribute of search_multi.BasisState that the search reads."""

    def __init__(self, h, basis, n_path, threshold, ps=K.PS, ref_p=K.REF_P, seed=20266900, n_extra=14):
        np = h.np
        self.np = np
        self.basis, self.d, self.T = str(basis), 3, 3
        self.ps, self.ref_p = [float(p) for p in ps], float(ref_p)
        self.h, self.ndet, self.nvox = 4, 24, 4 * 3 * 9
        self.nbytes = (self.nvox + 7) // 8
        self.n_path, self.threshold = int(n_path), int(threshold)
        rep = h.encode.represented_mask(3, 3, self.basis)
        masked = [k for k in range(4, 24) if not rep[k]]             # not in the network input, or the readout group
        gone = set(range(16, 20)) if self.basis == "X" else set(range(12, 16))
        assert set(masked) == gone | set(range(20, 24)), masked
        rng = np.random.default_rng(int(seed) + XZ.index(self.basis))
        free = [k for k in range(4, 24) if k not in gone]             # 16 detectors that the residual keeps as they are
        assert self.n_path - 1 <= len(free) and self.n_path % 2 == 1
        self.chain = [int(free[i]) for i in rng.permutation(len(free))[:self.n_path - 1]]
        c = self.chain
        self.chain_edges = ([(c[0], None, 0, 2.0)] + [(c[i - 1], c[i], 0, 2.0) for i in range(1, self.n_path - 1)]
                            + [(c[-1], None, 1, 2.0)])
        self.pair_edges = [(0, 1, 1, 0.5), (2, 3, 0, 0.5)]
        self.tie_edges = [(0, 2, 0, 0.5), (1, 3, 0, 0.5)]             # in the graph of the second p only
        keys = [self.key_of(e) for e in self.chain_edges + self.pair_edges]
        while len(keys) < self.n_path + 2 + int(n_extra):             # mechanisms that are not edges of the matcher
            k = int(rng.integers(1, 4))
            key = (tuple(sorted(int(v) for v in rng.choice(24, size=k, replace=False))), (0,) if rng.random() < 0.3 else ())
            if key not in keys:
                keys.append(key)
        order = [int(i) for i in rng.permutation(len(keys))]
        keys = [keys[i] for i in order]
        probs = [0.004 + 0.0005 * i for i in range(len(keys))]
        self.ref = h.circuit.Mechanisms(probs, [k[0] for k in keys], [k[1] for k in keys], 24, 1)
        self.ref.assert_unique()
        self.n_mech = self.ref.n
        self.index_of = dict((self.ref.key(i), i) for i in range(self.ref.n))
        self.key_to_mechs = dict((k, [i]) for k, i in self.index_of.items())
        self.edge_mech = [self.index_of[self.key_of(e)] for e in self.chain_edges]     # chain edge -> mechanism
        self.probs = dict((p, self.ref.prob * (p / self.ref_p)) for p in self.ps)
        self.sym = np.zeros((self.ref.n + 1, 24), dtype=np.uint8)
        self.sym[:self.ref.n] = self.ref.dense_dets()
        self.obsv = np.zeros(self.ref.n + 1, dtype=np.uint8)
        self.obsv[:self.ref.n] = self.ref.dense_obs()[:, 0]
        self.circuits = dict((p, _ToyCircuit(self, p)) for p in self.ps)
        self.matchers = dict((p, _ToyMatcher(self, j)) for j, p in enumerate(self.ps))
        self.circuit_sha256 = dict(("%g" % (p,), h.sha256_text(str(self.circuits[p]))) for p in self.ps)
        self.decmask = h.encode.decision_voxel_mask(3, 3, self.basis).reshape(4, 27)
        self.layout = h.circuit.detector_layout(3, 3, self.basis)
        self._other = [k for k in range(4, 24) if k not in self.chain]
        self._lin = rng.integers(0, 2, size=24).astype(np.int64)

    @staticmethod
    def key_of(edge):
        u, v, par, _w = edge
        return ((int(u),) if v is None else tuple(sorted((int(u), int(v)))), (0,) if par else ())

    def injector(self):
        return None

    def neighbors(self, m):
        return []

    def dets_obs(self, members):                                      # the signature of s5b_rule4.LightState
        mem = [int(m) for m in members]
        assert mem and len(set(mem)) == len(mem) and 0 <= min(mem) and max(mem) < self.n_mech
        dd = self.sym[mem].sum(axis=0).astype(self.np.uint8) & 1
        oo = self.obsv[mem].sum().astype(self.np.uint8) & 1
        return dd.reshape(1, -1).copy(), self.np.array([oo], dtype=self.np.uint8)

    def chain_solution(self, arr):
        """(x, on the chain only): for every row the LIGHTER set of chain edges whose boundary is the row's events on
        the chain (n_path is odd: no tie); x[:, i] = 1 when edge i of the chain is in it."""
        np = self.np
        a = np.asarray(arr, dtype=np.uint8)
        x = np.zeros((a.shape[0], self.n_path), dtype=np.uint8)
        x[:, 1:] = np.bitwise_xor.accumulate(a[:, self.chain], axis=1)
        heavy = 2 * x.sum(axis=1).astype(np.int64) > self.n_path
        x[heavy] ^= 1
        return x

    def decode(self, arr):
        """The toy matcher's prediction of the observable for every row (see the comment above)."""
        np = self.np
        a = np.asarray(arr, dtype=np.uint8)
        g0 = a[:, 0:4]
        flipped = g0.all(axis=1)
        known = (flipped | ~g0.any(axis=1)) & ~a[:, self._other].any(axis=1)
        x = self.chain_solution(a)
        cls = x[:, -1]
        pattern = x[:, -1] & x[:, -2] & (x.sum(axis=1) >= self.threshold).astype(np.uint8)
        out = np.where(flipped, cls ^ pattern, cls)
        lin = ((a.astype(np.int64) @ self._lin) & 1).astype(np.uint8)
        return np.where(known, out, lin).astype(np.uint8)

    def is_hit(self, members):
        """With the firing network: a set of mechanisms of the path is a hit exactly when PyMatching alone is right
        (fewer than n_path / 2 mechanisms) and it holds the last two edges of the chain and >= threshold mechanisms."""
        s = set(int(m) for m in members)
        return (2 * len(s) < self.n_path and len(s) >= self.threshold
                and self.edge_mech[-1] in s and self.edge_mech[-2] in s)


class _ToyStates(object):
    """The states of rule 4 (s5b_rule4.States) for the toy world."""

    def __init__(self, states):
        self.states = states

    def get(self, d, basis):
        return self.states[str(basis)]

    def circuit_at(self, d, basis, p):
        raise AssertionError("the toy world has no Stim circuit: the tests give run_r44 their own oracle factory")


class _NumpyScreen(object):
    """The stand-in for screen_torch.TorchScreen: my copy in double precision, rounded to 32 bits (what a correct
    32-bit port gives up to rounding).  It counts its calls and the inputs it was given (shots): the store never
    holds a candidate twice, so 'as many inputs screened as candidates stored' means that none was screened twice."""
    on_gpu = False
    dtype_name = "float32"

    def __init__(self, h, net, spoil=None, fail_at_call=None):
        self.h, self.net, self.spoil, self.fail_at_call = h, net, spoil, fail_at_call
        self.calls = self.shots = 0

    def logits(self, x):
        np = self.h.np
        self.calls += 1
        if self.fail_at_call is not None and self.calls == int(self.fail_at_call):
            raise KeyboardInterrupt("the test kills the process inside a batch")
        x = np.asarray(x)
        self.shots += int(x.shape[0])
        out = self.h.model.forward_batched(self.net, x, mode="f64").astype(np.float32)
        if self.spoil is not None:
            out = self.spoil(out, self.calls)
        return out

    def info(self):
        return {"device": "cpu (the numpy stand-in of the self-checks)", "dtype": "float32", "on_gpu": False,
                "calls": self.calls, "shots": self.shots}


def _firing_net(h):
    np = h.np
    # the hidden biases are not zero, so that an interval certificate has a tanh to enclose (and calls its clock)
    net = h.model.Net.from_arrays([(np.zeros((2, 4, 3, 3, 3)), np.full(2, 0.25)),
                                   (np.zeros((4, 2, 3, 3, 3)), np.array([-1.0, -1.0, 0.5, 0.5]))])
    net.sha256 = TOY_SHA % ("firing",)
    assert net.is_fp16_exact()
    return net


def _random_toy_net(h, seed=20266950, hidden=6, bias=-0.6):
    """A small seeded random network: the first layer reads the two syndrome channels only and the hidden biases are
    zero, so the zero syndrome gives the output bias (< 0) everywhere: stop rule 2 holds for it by construction."""
    np = h.np
    rng = np.random.default_rng(int(seed))
    w1 = h.model.round_to(rng.normal(0.0, 0.8, size=(hidden, 4, 3, 3, 3)), "fp16")
    w1[:, 2:] = 0.0
    w2 = h.model.round_to(rng.normal(0.0, 1.8 / np.sqrt(27.0 * hidden), size=(4, hidden, 3, 3, 3)), "fp16")
    b2 = h.model.round_to(np.full(4, float(bias)), "fp16")
    net = h.model.Net.from_arrays([(w1, np.zeros(hidden)), (w2, b2)])
    net.sha256 = TOY_SHA % ("random-%d" % (int(seed),),)
    assert net.is_fp16_exact()
    return net


SMALL = dict(sizes={"A5": 2, "A6": 3, "A7": 4, "A8": 5, "R7": 4}, min_size=2, max_size=5,
             sample_n={"A7": 60, "A8": 50}, r7_max=40, batch=16, f64_reserve=16, list_limit=10, order_chunk=3,
             two_path_sample=20, port_check_shots=6, port_check_path_subsets_per_size=3, port_check_random_sets=5)


def _toy_states(h, n_path, threshold):
    return dict((b, _Toy(h, b, n_path, threshold)) for b in XZ)


def _toy_cfg(h, out, states, d=3, **kw):
    """A configuration of search6 for a toy world.  d is only the LABEL of the search (its tag and its folder): the
    geometry is the states'.  The stored path 1 is the one the program computes on the toy graph (so the comparison
    'equal' runs as at d' = 17)."""
    path1, weight = {}, {}
    for b, st in states.items():
        info = h.S6.path1_report(st)
        path1[b], weight[b] = [int(m) for m in info["mechanisms"]], float(info["weight"])
    base = dict(d=int(d), T=int(d), out=K.search_dir(out, d), ledger_path=os.path.join(out, K.LEDGER_NAME),
                passes_path=os.path.join(out, K.PASSES_NAME), port_check_path=os.path.join(out, "port_check_d%d.json" % (d,)),
                check_pins=False, check_rule2=False, require_port_check=False, path1=path1, path1_weight=weight,
                circuits=dict((b, st.circuit_sha256) for b, st in states.items()),
                n_mech=dict((b, st.n_mech) for b, st in states.items()))
    base.update(kw)
    return h.S6.make_config(**base)


def _toy_world(h, cfg, states):
    w = h.S6.World6(cfg)
    w.states = dict(states)
    w.build_paths()
    return w


def _toy_two_paths(h):
    """The stand-in for circuit.verify_two_paths (which needs Stim's fault injection): the symptom of every set from
    the list of mechanisms against the dense table the search uses."""
    def check(circ, mechs, index_sets, injector=None, progress=None, method="gates"):
        toy = circ.toy
        for s in index_sets:
            dd, oo = h.circuit.symptom_xor(mechs, [int(m) for m in s])
            d2, o2 = toy.dets_obs(s)
            if not (h.np.array_equal(dd, d2[0]) and int(oo[0]) == int(o2[0])):
                raise AssertionError("the two paths disagree on %r" % (list(s),))
        return len(index_sets)
    return check


def _toy_search(h, net, screen, cfg, states):
    """s6_search_step.run_search6 on a toy world (the two-path check by the stand-in above)."""
    world = _toy_world(h, cfg, states)
    with _patched(h.circuit, "verify_two_paths", _toy_two_paths(h)):
        return h.ST.run_search6(net, screen, cfg, world=world)


def _store_rows(h, cfg, basis):
    """[(family, members, subset index, draw, parent, removed)] of the stored candidates of one basis, and the
    checkpoint's arrays."""
    with h.np.load(os.path.join(cfg["out"], "%s_checkpoint.npz" % (cfg["tag"],)), allow_pickle=False) as z:
        arr = dict((k, z[k].copy()) for k in z.files)
    rows = []
    for r in range(arr[basis + "_members"].shape[0]):
        rows.append((h.S6.FAM_NAME[int(arr[basis + "_family"][r])],
                     tuple(int(x) for x in arr[basis + "_members"][r] if x >= 0), int(arr[basis + "_subset_index"][r]),
                     int(arr[basis + "_draw"][r]), int(arr[basis + "_parent"][r]), int(arr[basis + "_removed"][r])))
    return rows, arr


def _drawn(cfg, basis, path_len):
    """The indices of the samples as the plan prescribes them (numpy's Generator.choice), computed here."""
    import numpy as np
    out = {}
    for fam in cfg["families"]:
        if cfg["kinds"][fam] == "sample":
            pop = math.comb(path_len, int(cfg["sizes"][fam]))
            out[fam] = [int(i) for i in np.random.default_rng(int(cfg["sample_seeds"][fam][basis])).choice(
                pop, size=int(cfg["sample_n"][fam]), replace=False, shuffle=True)]
    return out


def _toy_oracles(h, states, nd, max_events=20):
    """The oracle factory of run_r44 for the toy world: exact_matching.MatchingOracle on the toy matcher's own
    edges (no detector error model to rebuild it from), no component joining the two check types, no carrier."""
    def make(b, p):
        o = h.em.MatchingOracle(matcher=states[b].matchers[float(p)], num_detectors=int(nd),
                                name="toy_%s_p%s" % (b, K.pk(p)), max_events=int(max_events))
        return o, 0, None
    return make


# ----------------------------------------------------------------------------
# TOY tests: the samples, the toy world itself, path 1, the port check, a whole search
# ----------------------------------------------------------------------------

def test_toy_the_samples_a7_and_a8_from_a_drawn_index_to_its_subset():
    """Plan section 1, 'The samples A7 and A8': numpy.random.default_rng(seed).choice(C(17, k), size=n, replace=False,
    shuffle=True), evaluated in the order returned; index i is subset i of the list.  The map from a drawn index to
    its subset is checked against the independent enumeration, for the plan's four seeds."""
    import numpy as np
    seen = []
    for fam in ("A7", "A8"):
        k, n = K.FAM_SIZE[fam], K.SAMPLE_N[fam]
        pop = math.comb(17, k)
        ref = _lex_positions(17, k)
        for b in XZ:
            seed = K.SAMPLE_SEEDS[fam][b]
            want = [int(i) for i in np.random.default_rng(seed).choice(pop, size=n, replace=False, shuffle=True)]
            got = F.draw_sample(pop, n, seed)
            assert got == want and F.draw_sample(pop, n, seed) == got and all(type(i) is int for i in got)
            assert len(got) == n == len(set(got)) and min(got) >= 0 and max(got) < pop
            path = K.PATH1[b]
            stream = list(F.stream_sample(path, k, got))
            for j, (cand, meta) in enumerate(stream):
                members = tuple(path[q] for q in ref[got[j]])
                assert cand == tuple(sorted(members)) and meta == (got[j], j, -1, -1)
            assert len(set(c for c, _m in stream)) == n
            seen.append(got)
            print("INFO sample %s basis %s (seed %d, numpy %s): the first indices drawn are %r"
                  % (fam, b, seed, np.__version__, got[:6]))
    assert seen[0] != seen[1] and seen[2] != seen[3]
    assert sorted(F.draw_sample(10, 10, 1)) == list(range(10)) and F.draw_sample(10, 0, 1) == []
    _raises(ValueError, lambda: F.draw_sample(10, 11, 1))


def test_toy_the_toy_world_is_what_the_tests_assume():
    """The toy world, checked with the audit's own modules: path 1 is the chain; the firing network's residual is the
    raw syndrome with the first group flipped; the toy matcher decodes a subset of the path as exact matching does on
    the same graph, and makes a hit exactly where _Toy.is_hit says."""
    h = H()
    np = h.np
    net = _firing_net(h)
    for n_path, thr in ((17, 7), (11, 4), (9, 3)):
        states = _toy_states(h, n_path, thr)
        for b in XZ:
            st = states[b]
            info = h.S6.path1_report(st)
            assert info["mechanisms"] in (st.edge_mech, st.edge_mech[::-1]) and info["weight"] == 2.0 * n_path
            assert info["mechanisms"] != sorted(info["mechanisms"]), "the toy path should not be in increasing order"
            assert info["is_a_logical_operator"] and len(info["where"]) == n_path
            rnd = random.Random(1000 * n_path + XZ.index(b))
            sets = [tuple(sorted(rnd.sample(st.edge_mech, k))) for k in range(1, (n_path + 1) // 2) for _ in range(8)]
            sets += [tuple(sorted(st.edge_mech[-2:] + rnd.sample(st.edge_mech[:-2], k - 2)))
                     for k in range(2, (n_path + 1) // 2) for _ in range(4)]
            sets = sorted(set(sets))
            dets, obs = h.S4.dets_obs4(st, sets, 8)
            x = h.encode.encode(dets, 3, 3, b)
            lg = h.model.forward_batched(net, x, mode="f64")
            assert lg.shape == (len(sets), 4, 3, 3, 3) and (lg[:, :2] == -1.0).all() and (lg[:, 2:] == 0.5).all()
            pre, res = h.pipeline.postprocess(dets, (lg >= 0).astype(np.uint8), 3, 3, b)
            want = dets.copy()
            want[:, 0:4] ^= 1
            assert not pre.any() and np.array_equal(res, want)
            n_hits = 0
            for j, p in enumerate(st.ps):
                o = h.em.MatchingOracle(matcher=st.matchers[p], num_detectors=24, max_events=20)
                base = h.pipeline.pm_decode(st.matchers[p], dets)
                fin = h.pipeline.pm_decode(st.matchers[p], res)
                scale = (1.0, 1.25)[j]
                for r, s in enumerate(sets):
                    cw = o.class_weights(dets[r])
                    assert cw["decided"] and cw["argmin"] == int(base[r]) == int(obs[r])
                    assert cw["W"] == ([2.0 * (n_path - len(s)) * scale, 2.0 * len(s) * scale] if obs[r] else
                                       [2.0 * len(s) * scale, 2.0 * (n_path - len(s)) * scale])
                    assert (int(fin[r]) != int(obs[r])) == st.is_hit(s), (s, fin[r], obs[r])
                    n_hits += int(st.is_hit(s))
                    cw2 = o.class_weights(res[r])
                    assert cw2["decided"] and cw2["argmin"] == ((1 - int(obs[r])) if j == 0 else None)
            assert n_hits > 0
            # a set with more than half the path: PyMatching alone is wrong on it (the lighter class is the complement's)
            big = tuple(sorted(st.edge_mech[:(n_path + 1) // 2]))
            dd, oo = h.S4.dets_obs4(st, [big], n_path)
            assert int(h.pipeline.pm_decode(st.matchers[st.ref_p], dd)[0]) != int(oo[0]) and not st.is_hit(big)
            # the sampler of the toy circuit is seeded
            a = st.circuits[st.ref_p].compile_detector_sampler(seed=5).sample(7, separate_observables=True)
            a2 = st.circuits[st.ref_p].compile_detector_sampler(seed=5).sample(7, separate_observables=True)
            assert a[0].shape == (7, 24) and a[1].shape == (7, 1) and np.array_equal(a[0], a2[0])


def test_toy_the_comparison_of_path_1_equal_reversed_different():
    """Plan section 1: path 1 is computed again and compared with the stored list, ORDER INCLUDED; any difference,
    the reverse order included, is a defect, and no candidate is screened."""
    h = H()
    S6 = h.S6
    assert S6.compare_path1([5, 2, 9], [5, 2, 9]) == "equal" and S6.compare_path1(K.PATH1["X"], list(K.PATH1["X"])) == "equal"
    assert "reverse order" in S6.compare_path1([5, 2, 9], [9, 2, 5])
    assert "another order" in S6.compare_path1([5, 2, 9], [2, 5, 9])
    assert "different set" in S6.compare_path1([5, 2, 9], [5, 2, 8]) and "different set" in S6.compare_path1([5, 2, 9], [5, 2])
    states = _toy_states(h, 11, 4)
    out = _tmp()
    try:
        for b in XZ:
            st = states[b]
            info = S6.path1_report(st)
            path, w = info["mechanisms"], info["weight"]
            assert info["comparison"].startswith("no stored list")
            ok = S6.path1_report(st, stored=path, stored_weight=w, stored_edges=info["edges"])
            assert ok["comparison"] == "equal" and ok["weight_relative_difference"] == 0.0
            assert ok["edges_equal_the_stored (information)"] is True and len(ok["lines"]) == 12
            _raises(S6.Defect, lambda: S6.path1_report(st, stored=path[::-1], stored_weight=w), "reverse order", "basis " + b)
            other = list(path)
            other[3], other[4] = other[4], other[3]
            _raises(S6.Defect, lambda: S6.path1_report(st, stored=other, stored_weight=w), "another order")
            diff = list(path)
            diff[0] = [m for m in range(st.n_mech) if m not in path][0]
            _raises(S6.Defect, lambda: S6.path1_report(st, stored=diff, stored_weight=w), "different set")
            _raises(S6.Defect, lambda: S6.path1_report(st, stored=path, stored_weight=w * (1.0 + 1e-6)), "weighs")
            assert S6.path1_report(st, stored=path, stored_weight=w * (1.0 + 1e-12))["comparison"] == "equal"
        cfg = _toy_cfg(h, out, states, **SMALL)
        w = _toy_world(h, cfg, states)
        assert dict((b, list(w.path1[b])) for b in XZ) == cfg["path1"] and w.path_info["X"]["comparison"] == "equal"
        cfg["path1"]["Z"] = cfg["path1"]["Z"][::-1]
        _raises(S6.Defect, lambda: _toy_world(h, cfg, states), "basis Z", "reverse order", "no candidate is screened")
        # the pins of plan section 0: other circuits or another number of mechanisms stop the session before any pass
        cfg = _toy_cfg(h, out, states, check_pins=True, **SMALL)
        w = S6.World6(cfg)
        w.states = dict(states)
        w.check_pins("X")
        w.check_pins("Z")
        cfg["n_mech"]["X"] += 1
        _raises(S6.InputError, lambda: w.check_pins("X"), "every mechanism index")
        cfg["n_mech"]["X"] -= 1
        cfg["circuits"]["Z"] = dict(cfg["circuits"]["Z"], **{"0.003": "0" * 64})
        _raises(S6.InputError, lambda: w.check_pins("Z"), "before any pass")
        w.check_pins("X")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_toy_the_port_check_is_counted_first_and_belongs_to_one_start():
    """Plan section 3 (the port check: shots at both p, subsets of the path of every size, random sets, the zero
    syndrome; both passes of every input counted BEFORE they are made) and section 7 (c): a start that screens makes
    its own port check; without room for it nothing is counted and nothing is screened."""
    h = H()
    np = h.np
    out, out2, out3 = _tmp(), _tmp(), _tmp()
    try:
        states = _toy_states(h, 11, 4)
        net = _random_toy_net(h)
        cfg = _toy_cfg(h, out, states, check_rule2=True, require_port_check=True, start_id="start-A", **SMALL)
        world = _toy_world(h, cfg, states)
        size = h.ST.port_check_size(cfg)
        assert size == 6 + 6 + 4 * 3 + 5 + 1 == 30 and h.ST.port_check_size(h.S6.make_config()) == 100
        for b in XZ:
            st = states[b]
            dets, kinds = h.ST.port_check_inputs6(st, world.path1[b], cfg, b)
            assert dets.shape == (30, 24) and dets.dtype == np.uint8 and not dets[-1].any()
            assert kinds[:12] == ["shot p=0.006"] * 6 + ["shot p=0.003"] * 6 and kinds[-1] == "zero syndrome"
            assert kinds[12:24] == ["path subset of %d" % (k,) for k in (2, 3, 4, 5) for _ in range(3)]
            assert all(re.match(r"random set of [2-5]$", k) for k in kinds[24:29])
            for r in range(12, 24):                                # the symptom of a subset of the path of that size
                k = int(kinds[r].split()[-1])
                assert not dets[r][:4].any() and not dets[r][st._other].any()
                assert int(st.chain_solution(dets[r:r + 1]).sum()) == k
            again, kinds2 = h.ST.port_check_inputs6(st, world.path1[b], cfg, b)
            assert np.array_equal(again, dets) and kinds2 == kinds
        led, _info = h.ST.open_ledger(cfg, net.sha256)
        fp_data, fp_code, _both = h.S6.fingerprints(cfg, net.sha256, world, "float32")
        scr = _NumpyScreen(h, net)
        rep = h.ST.port_check6(net, scr, led, world, cfg, fp_data=fp_data, out_path=cfg["port_check_path"])
        assert rep["passed"] is True and rep["limits_passed"] is True and rep["zero_syndrome_gives_a_correction"] is False
        assert rep["inputs_per_basis"] == 30 and rep["start_id"] == "start-A" and rep["fingerprint_data"] == fp_data
        assert led.used(K.U_PC_SCREEN) == 60 == led.used(K.U_PC_F64) and led.started == 120 and scr.shots == 60
        assert h.read_json(cfg["ledger_path"])["by_use"] == {"port_check_screen": 60, "port_check_f64": 60}
        for b in XZ:
            rb = rep["bases"][b]
            assert rb["inputs"] == 30 and rb["inputs_violating_a_limit"] == 0 and rb["non_finite_screen_logits"] == 0
            assert rb["kinds"] == {"shot p=0.006": 6, "shot p=0.003": 6, "path subset": 12, "random set": 5, "zero syndrome": 1}
            assert rb["zero_syndrome_decisions_on"] == {"screen": 0, "my_copy_f64": 0}
            assert rb["delta_all"]["largest"] < 1e-5
        assert _strict_json(cfg["port_check_path"])["passed"] is True
        passes = h.S4.PassCounter(cfg["passes_path"])
        search = h.S6.Search6(net, scr, cfg, world, led, passes)
        assert search.open() == "fresh" and search.port_check_made() == (True, None)
        # the record of another start, of other data, or of a check that did not pass, lets nothing be screened
        other = dict(cfg, start_id="start-B")
        _raises(h.S6.InputError, h.S6.Search6(net, scr, other, world, led, passes).open, "another start", "port check")
        rec = h.read_json(cfg["port_check_path"])
        K.write_json_strict(cfg["port_check_path"], dict(rec, fingerprint_data="0" * 64))
        _raises(h.S6.InputError, h.S6.Search6(net, scr, cfg, world, led, passes).open, "other weights, numbers or circuits")
        K.write_json_strict(cfg["port_check_path"], dict(rec, passed=False))
        _raises(h.S6.InputError, h.S6.Search6(net, scr, cfg, world, led, passes).open, "did not pass")
        os.remove(cfg["port_check_path"])
        _raises(h.S6.InputError, h.S6.Search6(net, scr, cfg, world, led, passes).open, "no port check was made")
        assert led.started == 120 and led.used(K.U_SCREEN) == 0
        # a screen that differs from my copy: the check does not pass (the driver then stops the session with 15)
        bad = _NumpyScreen(h, net, spoil=lambda o, call: o + np.float32(0.25))
        rep = h.ST.port_check6(net, bad, led, world, cfg, fp_data=fp_data, out_path=cfg["port_check_path"])
        assert rep["passed"] is False and rep["limits_passed"] is False and led.started == 240
        assert all(rep["bases"][b]["inputs_violating_a_limit"] > 0 and rep["bases"][b]["violations"] for b in XZ)
        nan = _NumpyScreen(h, net, spoil=lambda o, call: o * np.float32("nan"))
        rep = h.ST.port_check6(net, nan, led, world, cfg, fp_data=fp_data)
        assert rep["passed"] is False and rep["bases"]["X"]["non_finite_screen_logits"] > 0
        # the firing network gives a correction on the zero syndrome: stop rule 2, never a passed check
        fire = _firing_net(h)
        cfg2 = _toy_cfg(h, out2, states, check_rule2=True, require_port_check=True, **SMALL)
        led2, _info = h.ST.open_ledger(cfg2, fire.sha256)
        rep = h.ST.port_check6(fire, _NumpyScreen(h, fire), led2, world, cfg2, out_path=cfg2["port_check_path"])
        assert rep["limits_passed"] is True and rep["zero_syndrome_gives_a_correction"] is True and rep["passed"] is False
        assert rep["bases"]["X"]["zero_syndrome_decisions_on"]["my_copy_f64"] > 0
        # no room for the whole check: refused, nothing counted, and so nothing can be screened
        table = json.loads(json.dumps(K.LEDGER_TABLE))
        table["search_side"] = 2 * 30 * 2 - 1
        cfg3 = _toy_cfg(h, out3, states, require_port_check=True, ledger_table=table, **SMALL)
        led3, _info = h.ST.open_ledger(cfg3, net.sha256)
        scr3 = _NumpyScreen(h, net)
        _raises(K.Refused, lambda: h.ST.port_check6(net, scr3, led3, world, cfg3, out_path=cfg3["port_check_path"]),
                "is not made", "screens nothing")
        assert led3.started == 0 and scr3.calls == 0 and not os.path.isfile(cfg3["port_check_path"])
    finally:
        for o in (out, out2, out3):
            shutil.rmtree(o, ignore_errors=True)


def _check_a_finished_toy_search(h, cfg, states, s, n_path, screened=None):
    """Everything a finished search on the firing network must have stored and written, against the independent
    reference of the plan (_ref_candidates) and the toy's own rule for a hit."""
    np = h.np
    S4, S6 = h.S4, h.S6
    out, tag = cfg["out"], cfg["tag"]
    led = h.read_json(cfg["ledger_path"])
    hits_file = _strict_json(os.path.join(out, tag + "_hits.json"))
    list_file = _strict_json(os.path.join(out, tag + "_list.json"))
    samples = _strict_json(os.path.join(out, tag + "_samples.json"))
    pm_fail = _strict_json(os.path.join(out, tag + "_pm_fail.json"))
    _strict_json(os.path.join(out, tag + "_summary.json"))
    _strict_json(os.path.join(out, tag + "_path1.json"))
    total = f64 = 0
    lists = {}
    for b in XZ:
        st = states[b]
        path = cfg["path1"][b]
        drawn = _drawn(cfg, b, n_path)
        want, skipped = _ref_candidates(path, cfg, b, drawn, st.is_hit)
        rows, arr = _store_rows(h, cfg, b)
        assert rows == want, "the stored candidates of basis %s are not those the plan prescribes, in its order" % (b,)
        assert samples["indices"] == dict((f, dict((bb, _drawn(cfg, bb, n_path)[f]) for bb in XZ)) for f in drawn)
        fams = [r[0] for r in rows]
        for fam in cfg["families"]:
            fs = s["families"][fam][b]
            k, kind = int(cfg["sizes"][fam]), cfg["kinds"][fam]
            assert fs["evaluated"] == fams.count(fam) and fs["ended"] is True and fs["size"] == k
            assert fs["population"] == math.comb(n_path, k)
            if kind == "all":
                assert fs["evaluated"] == math.comb(n_path, k) == fs["planned"] and fs["end"] == "budget used"
            elif kind == "sample":
                assert fs["evaluated"] == int(cfg["sample_n"][fam]) and fs["stats"]["duplicates_skipped"] == 0
                assert fs["complete_sample"] is True and (fs["k_null"] is None) == (fs["hits"] > 0)
                # plan section 5, third text: a sample with hits has its exact interval; a sample without a hit is
                # given with the number K and no interval
                if fs["hits"] > 0:
                    assert fs["interval"] == list(K.hypergeom_interval(math.comb(n_path, k), fs["evaluated"], fs["hits"]))
                else:
                    assert fs["interval"] is None
                    assert fs["k_null"] == K.largest_k_null(math.comb(n_path, k), fs["evaluated"])
            else:
                parents = [r for r in rows if r[0] == cfg["r7_parent"] and st.is_hit(r[1])]
                assert fs["stats"]["parent_hits"] == len(parents) and fs["stats"]["duplicates_skipped"] == skipped
                assert fs["evaluated"] <= int(cfg["r7_max"])
                assert fs["end"] == ("budget used" if fs["evaluated"] == int(cfg["r7_max"]) else "candidates exhausted")
        n = len(rows)
        obs, base, fin = arr[b + "_obs"], arr[b + "_base"], arr[b + "_fin"]
        ree = (arr[b + "_flags"] & S6.FLAG_REEVALUATED) > 0
        hit = ((fin != obs[:, None]) & (base == obs[:, None])).any(axis=1)
        ref_hit = np.array([st.is_hit(r[1]) for r in rows], dtype=bool)
        assert np.array_equal(hit, ref_hit) and ree[ref_hit].all(), "the hits of basis %s" % (b,)
        samp = np.array([S4.in_sample(b, r[1], cfg["sample_denominator"]) for r in rows], dtype=bool)
        assert np.array_equal(ree, ref_hit | samp)                 # no decision of the firing network is near zero
        assert not (arr[b + "_flags"] & (S6.FLAG_NOT_REEVALUATED | S6.FLAG_INCOMPLETE_BATCH)).any()
        assert np.array_equal(arr[b + "_sym_w"], np.array([int(st.dets_obs(r[1])[0].sum()) for r in rows]))
        assert (arr[b + "_margin"] == 0.5).all() and not arr[b + "_pre_L"].any()
        ref_pm = np.array([2 * len(r[1]) > n_path for r in rows], dtype=bool)
        assert np.array_equal((base != obs[:, None]).any(axis=1), ref_pm)
        assert pm_fail["per_basis"][b] == int(ref_pm.sum()) == len(pm_fail["candidates"][b])
        recs = hits_file["hits"][b]
        assert [x["record"] for x in recs] == [int(r) for r in np.flatnonzero(ref_hit)]
        where = dict((m, i) for i, m in enumerate(path))
        for x in recs:
            row = rows[x["record"]]
            assert (x["family"], tuple(x["members"]), x["subset_index"]) == row[:3] and x["n_faults"] == len(row[1])
            assert x["positions_on_path_1"] == sorted(where[m] for m in row[1]) and x["distance"] == int(cfg["d"])
            assert x["draw"] == (None if row[3] < 0 else row[3]) and x["parent_record"] == (None if row[4] < 0 else row[4])
            assert x["removed"] == (None if row[5] < 0 else row[5]) and x["reevaluated"] is True and x["margin_f64"] == 0.5
            assert all(v == {"pymatching_alone_correct": True, "pipeline_f64_correct": False, "HIT": True}
                       for v in x["per_p"].values()) and sorted(x["per_p"]) == sorted(K.PS_KEYS)
        lists[b] = sorted(recs, key=lambda x: (x["n_faults"], x["record"]))[:int(cfg["list_limit"])]
        assert list_file["per_basis"][b] == lists[b]
        assert list_file["hits_beyond_the_list"][b] == len(recs) - len(lists[b])
        chk = s["checks"][b]
        assert chk["plan_checks"]["passed"] is True and chk["two_paths"]["passed"] is True
        assert chk["two_paths"]["hit_records_checked"] == [x["record"] for x in lists[b]]
        assert s["bases"][b]["evaluated"] == n and s["bases"][b]["hits_any_p"] == int(ref_hit.sum())
        assert s["bases"][b]["decided_by_the_screen_alone"] == int((~ree).sum())
        total += n
        f64 += int(ree.sum())
    order = _ref_alternating(lists, int(cfg["order_chunk"]))
    assert list_file["order"] == [K.hit_id(cfg["d"], x) for x in order] and list_file["limit"] == int(cfg["list_limit"])
    assert s["list"]["total"] == len(order) and s["hits_total"] == hits_file["hits_total"] == sum(len(v) for v in hits_file["hits"].values())
    # every candidate was screened once and counted once; every double-precision pass was counted
    assert led["by_use"].get(K.U_SCREEN, 0) == total == s["evaluated_total"] and led["by_use"].get(K.U_F64, 0) == f64
    if screened is not None:
        assert screened == total, "%d inputs were screened for %d stored candidates" % (screened, total)
    with open(os.path.join(out, tag + "_candidates.csv"), "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == total + 1 == s["candidates_file_rows"] + 1 and lines[0].startswith("basis,record,family,size,members,")
    if order:
        meta = _strict_json(os.path.join(out, tag + "_hits_for_nvidia.json"))
        with np.load(os.path.join(out, tag + "_hits_for_nvidia.npz"), allow_pickle=False) as z:
            for b in meta["bases"]:
                recs = [x["record"] for x in lists[b]]
                assert z["dets_" + b].shape == (256, 24) and z["dets_" + b].any(axis=1).all()     # hit rows only
                assert [int(v) for v in z["row_record_" + b]] == [recs[i % len(recs)] for i in range(256)]
                assert [r["record"] for r in meta["rows"][b]] == recs
        assert meta["n_rows"] == 256 and meta["bases"] == [b for b in XZ if lists[b]]
        assert meta["ledger_passes_to_reserve"] == 256 * len(meta["bases"]) * 2 * 5
    return lists, order, total, f64


def test_toy_a_whole_search_against_the_plan_written_again():
    """Plan sections 1 and 3 on the toy world with the firing network: the families in the plan's order, A5 and A6
    exhaustive in the order of the list, A7 and A8 the subsets with the drawn indices in the order drawn, R7 the
    children of the A8 hits in their order with duplicates skipped (not counted) and its ceiling; every candidate
    counted once; the hits, the list, the order of rule 4, the files.  Three cases: R7's ceiling binding, not
    binding, and a path on which PyMatching alone fails at the largest size (so A8 has no hit and R7 no parent)."""
    h = H()
    net = _firing_net(h)
    for n_path, thr, r7_max in ((11, 4, 3), (11, 4, 400), (9, 3, 40)):
        out = _tmp()
        try:
            states = _toy_states(h, n_path, thr)
            cfg = _toy_cfg(h, out, states, **dict(SMALL, r7_max=r7_max))
            scr = _NumpyScreen(h, net)
            code, s = _toy_search(h, net, scr, cfg, states)
            assert code == h.S6.EXIT_HITS, (code, s.get("error"))
            assert s["finished"] and s["all_families_ended"] and s["cut"] is None and s["resume"] == "fresh"
            assert s["numbers_as_planned"] is False and "r7_max" in s["differences_from_plan"]
            lists, order, total, f64 = _check_a_finished_toy_search(h, cfg, states, s, n_path, scr.shots)
            r7 = dict((b, s["families"]["R7"][b]) for b in XZ)
            print("INFO toy search, path of %d, R7 at most %d: %d candidates, %d double-precision passes, %d hits, %d on "
                  "the list; R7: %s" % (n_path, r7_max, total, f64, s["hits_total"], len(order),
                                        ", ".join("%s %d of %d children (%d skipped; %s)"
                                                  % (b, r7[b]["evaluated"], r7[b]["stats"]["children_of_the_hits"],
                                                     r7[b]["stats"]["duplicates_skipped"], r7[b]["end"]) for b in XZ)))
            if n_path == 9:
                assert all(s["families"]["A8"][b]["hits"] == 0 and r7[b]["evaluated"] == 0 for b in XZ)
                assert all(s["families"]["A8"][b]["pymatching_alone_fails"] == 50 for b in XZ)
                assert all(s["families"]["A6"][b]["hits"] == 7 for b in XZ)        # an exhaustive family with hits
                assert s["by_size"]["pm_fail"] == {"5": 100} and s["by_size"]["hits"]["3"] == 14
            # a second start of an ended search screens nothing and counts nothing
            scr2 = _NumpyScreen(h, net)
            code2, s2 = _toy_search(h, net, scr2, cfg, states)
            assert code2 == code and s2["resume"] == "ended" and scr2.calls == 0 and s2["evaluated_in_this_run"] == 0
            assert h.read_json(cfg["ledger_path"])["by_use"][K.U_SCREEN] == total
            assert s2["hits_total"] == s["hits_total"] and s2["list"] == s["list"]
        finally:
            shutil.rmtree(out, ignore_errors=True)


# ----------------------------------------------------------------------------
# TOY tests: resuming, what a later start may do (plan section 7), the allowance rule, the stops
# ----------------------------------------------------------------------------

def _same_arrays(h, a, b):
    np = h.np
    assert sorted(a) == sorted(b)
    for key in a:
        if key == "meta_json":
            continue
        if a[key].dtype.kind == "f":
            assert np.array_equal(a[key], b[key], equal_nan=True), key
        else:
            assert np.array_equal(a[key], b[key]), key


def _reference_run(h, net, states, **kw):
    """An uninterrupted search in a folder of its own: (its checkpoint's arrays, its ledger's passes by use, total)."""
    out = _tmp()
    try:
        cfg = _toy_cfg(h, out, states, **dict(SMALL, **kw))
        code, s = _toy_search(h, net, _NumpyScreen(h, net), cfg, states)
        assert code == h.S6.EXIT_HITS and s["all_families_ended"], (code, s.get("error"))
        return _store_rows(h, cfg, "X")[1], h.read_json(cfg["ledger_path"])["by_use"], s["evaluated_total"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_toy_resume_without_rescreening_and_without_a_second_count():
    """Plan section 7: the search is resumed from its checkpoint (written after every batch).  The candidates already
    stored are not screened again and not counted again; the indices of the samples are those drawn by the first
    start; a start killed inside a batch -- the first batch included -- is resumed, and only that batch, which was
    counted before its screen and was lost, is counted a second time."""
    h = H()
    np = h.np
    net = _firing_net(h)
    states = _toy_states(h, 11, 4)
    z0, use0, total = _reference_run(h, net, states)
    out, out2, out3 = _tmp(), _tmp(), _tmp()
    try:
        # (1) two clean stops, then the end
        cfg = _toy_cfg(h, out, states, **SMALL)
        shots = []
        for stop, want in ((100, 100), (300, 400), (None, total)):
            scr = _NumpyScreen(h, net)
            code, s = _toy_search(h, net, scr, dict(cfg, stop_after=stop), states)
            shots.append(scr.shots)
            assert s["evaluated_total"] == want and sum(shots) == want, (stop, s.get("error"))
            assert h.read_json(cfg["ledger_path"])["by_use"][K.U_SCREEN] == want
            if stop is not None:
                # the samples come first in the plan's order, so a stopped search may already hold hits (exit code 8)
                assert code == (h.S6.EXIT_HITS if s["hits_total"] else h.S6.EXIT_NOT_FINISHED)
                assert str(s["stop_reason"]).startswith("debug stop")
                assert not s["finished"] and not s["all_families_ended"] and s["time_cut"] is None
            assert s["resume"] == ("fresh" if stop == 100 else "resume")
        assert code == h.S6.EXIT_HITS and s["all_families_ended"]
        z1 = _store_rows(h, cfg, "X")[1]
        _same_arrays(h, z0, z1)
        assert h.read_json(cfg["ledger_path"])["by_use"] == use0                    # nothing was counted twice
        meta = h.S4.read_checkpoint_meta(os.path.join(cfg["out"], cfg["tag"] + "_checkpoint.npz"))
        assert [r["start"] for r in meta["run_history"]] == ["fresh", "resume", "resume"]
        assert meta["ledger_total_at_save"] == K.PRIOR_S6 + sum(use0.values()) and meta["stopped_by"] is None
        # (2) the stored indices are the sample: a later numpy that draws differently changes nothing
        cfg2 = _toy_cfg(h, out2, states, **SMALL)
        stop = 20                                                  # inside A7 of basis X, the first family of the plan
        code, s = _toy_search(h, net, _NumpyScreen(h, net), dict(cfg2, stop_after=stop), states)
        assert s["families"]["A7"]["X"]["evaluated"] == 20 and not s["families"]["A7"]["X"]["ended"]
        assert s["evaluated_total"] == 20 and all(s["families"][f]["X"]["evaluated"] == 0 for f in ("A8", "R7", "A5", "A6"))
        real_draw = F.draw_sample
        with _patched(F, "draw_sample", lambda pop, n, seed: real_draw(pop, n, seed + 1)):
            code, s = _toy_search(h, net, _NumpyScreen(h, net), cfg2, states)
        assert code == h.S6.EXIT_HITS and s["all_families_ended"] and "a_fresh_draw_differs" in s["samples"]["info"]
        _same_arrays(h, z0, _store_rows(h, cfg2, "X")[1])
        assert s["checks"]["X"]["plan_checks"]["passed"] is True
        # (3) killed inside a batch (the fifth), then inside the FIRST batch of a fresh start
        for fail_at in (5, 1):
            o = out3 if fail_at == 5 else _tmp()
            try:
                cfg3 = _toy_cfg(h, o, states, **SMALL)
                scr = _NumpyScreen(h, net, fail_at_call=fail_at)
                try:
                    _toy_search(h, net, scr, cfg3, states)
                except KeyboardInterrupt:
                    pass
                else:
                    raise AssertionError("the screen should have been killed")
                done = scr.shots                                   # the inputs of the batches that ended
                lost = h.read_json(cfg3["ledger_path"])["by_use"][K.U_SCREEN] - done        # counted before its screen
                assert (done == 0) == (fail_at == 1) and 0 < lost <= 16
                ck = os.path.join(cfg3["out"], cfg3["tag"] + "_checkpoint.npz")
                assert os.path.isfile(ck), "a start killed inside its first batch must leave a checkpoint"
                assert sum(h.S4.read_checkpoint_meta(ck)["n"].values()) == done
                scr2 = _NumpyScreen(h, net)
                code, s = _toy_search(h, net, scr2, cfg3, states)
                assert code == h.S6.EXIT_HITS and s["resume"] == "resume" and s["all_families_ended"], s.get("error")
                assert scr.shots + scr2.shots == total == s["evaluated_total"]          # no stored candidate twice
                use = h.read_json(cfg3["ledger_path"])["by_use"]
                assert use[K.U_SCREEN] == total + lost and use[K.U_F64] >= use0[K.U_F64]  # the lost batch stays counted
                _same_arrays(h, z0, _store_rows(h, cfg3, "X")[1])
            finally:
                if o is not out3:
                    shutil.rmtree(o, ignore_errors=True)
    finally:
        for o in (out, out2, out3):
            shutil.rmtree(o, ignore_errors=True)


def test_toy_what_a_later_start_may_do_plan_section_7():
    """Plan section 7: (e) a start that would screen finds the ledger counting screened candidates and no checkpoint:
    refused, no new search; (a) the files that produce and evaluate candidates changed: a start that would screen is
    refused, a start that screens nothing reads the stored candidates and says so; a search cut by its time limit is
    never continued; a checkpoint that travelled with the ledger of the last run is resumed, and with an older ledger
    it is refused."""
    h = H()
    net = _firing_net(h)
    states = _toy_states(h, 9, 3)                                # A6 (exhaustive) holds 7 hits per basis, whatever is drawn
    z0, use0, total = _reference_run(h, net, states)
    out, out2, out3, out4 = _tmp(), _tmp(), _tmp(), _tmp()
    try:
        cfg = _toy_cfg(h, out, states, **SMALL)
        # the plan's order on this path of 9: A7 60 + 60, A8 50 + 50, R7 nothing (no subset of five is a hit: PyMatching
        # alone fails on them), A5 36 + 36, A6 84 + 84.  Stopped 30 candidates into A6 of basis Z: A6 of basis X has ended
        stop = 2 * (60 + 50 + 36) + 84 + 30
        code, s = _toy_search(h, net, _NumpyScreen(h, net), dict(cfg, stop_after=stop), states)
        assert s["evaluated_total"] == stop and s["families"]["A6"]["Z"]["evaluated"] == 30, s.get("error")
        assert s["families"]["A6"]["X"]["ended"] and s["families"]["A6"]["X"]["hits"] == 7
        assert all(s["families"]["R7"][b]["ended"] and s["families"]["R7"][b]["evaluated"] == 0 for b in XZ)
        assert code == h.S6.EXIT_HITS and not s["all_families_ended"] and s["hits_total"] > 0     # hits of a cut search
        stored = s["evaluated_total"]
        ck = os.path.join(cfg["out"], cfg["tag"] + "_checkpoint.npz")
        ledger_text = _read(cfg["ledger_path"])
        # (a) other files that produce and evaluate candidates
        with _patched(h.S6, "code_fp6", lambda: "0" * 64):
            scr = _NumpyScreen(h, net)
            code, s = _toy_search(h, net, scr, cfg, states)
            assert code == h.S6.EXIT_USAGE and "its code fingerprint differs" in s["error"] and "7 (e)" in s["error"]
            assert scr.calls == 0 and _read(cfg["ledger_path"]) == ledger_text
            code, s = _toy_search(h, net, scr, dict(cfg, no_screen=True), states)
            assert code == h.S6.EXIT_HITS and s["resume"] == "read only" and "DIFFER" in s["start_plan"]["note"]
            assert s["evaluated_total"] == stored and s["evaluated_in_this_run"] == 0 and scr.calls == 0
            assert s["zero_syndrome"].startswith("NOT CHECKED") and s["checks"]["X"]["plan_checks"]["passed"] is True
            assert _read(cfg["ledger_path"]) == ledger_text and s["list"]["total"] > 0
        # a start that screens nothing, same files: the same stored candidates, nothing screened, no port check asked for
        scr = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr, dict(cfg, no_screen=True, require_port_check=True), states)
        assert code == h.S6.EXIT_HITS and s["resume"] == "read only" and scr.calls == 0 and s["evaluated_total"] == stored
        assert not s["all_families_ended"] and s["cut"] == h.S6.NO_SCREEN_STOP and _read(cfg["ledger_path"]) == ledger_text
        # other numbers of the plan: the checkpoint is neither resumed nor read
        other = _toy_cfg(h, out, states, **dict(SMALL, r7_max=41))
        for no_screen in (False, True):
            code, s = _toy_search(h, net, scr, dict(other, no_screen=no_screen), states)
            assert code == h.S6.EXIT_USAGE and "other numbers of the plan" in s["error"] and scr.calls == 0
        # a search cut by its time limit is not continued by a later start
        code, s = _toy_search(h, net, scr, dict(cfg, time_limit_min=1e-9), states)
        assert s["evaluated_total"] == stored and str(s["time_cut"]).startswith("time limit") and scr.calls == 0
        code, s = _toy_search(h, net, scr, cfg, states)
        assert s["resume"] == "ended" and "not continued" in s["start_plan"]["note"] and scr.calls == 0
        assert s["evaluated_total"] == stored and not s["all_families_ended"] and _read(cfg["ledger_path"]) == ledger_text
        # (e) the ledger counts screened candidates and there is no checkpoint
        os.remove(ck)
        code, s = _toy_search(h, net, scr, cfg, states)
        assert code == h.S6.EXIT_USAGE and "7 (e)" in s["error"] and "no new search is started" in s["error"]
        assert scr.calls == 0 and _read(cfg["ledger_path"]) == ledger_text and not os.path.isfile(ck)
        code, s = _toy_search(h, net, scr, dict(cfg, no_screen=True), states)          # nothing to read: said, not refused
        assert s["resume"] == "read only" and s["evaluated_total"] == 0 and "no checkpoint" in s["start_plan"]["note"]
        # a checkpoint that travelled with its ledger (a later run of the session, in another folder)
        cfg2 = _toy_cfg(h, out2, states, **SMALL)
        scr_a = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr_a, dict(cfg2, stop_after=300), states)
        prior = os.path.join(out3, K.PRIOR_DIR_NAME)
        os.makedirs(prior)
        ck2 = os.path.join(cfg2["out"], cfg2["tag"] + "_checkpoint.npz")
        shutil.copyfile(cfg2["ledger_path"], os.path.join(prior, K.LEDGER_NAME))
        shutil.copyfile(ck2, os.path.join(prior, os.path.basename(ck2)))
        first = h.read_json(cfg2["ledger_path"])
        cfg3 = _toy_cfg(h, out3, states, prior_dir=prior, earlier_runs=1, **SMALL)
        scr_b = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr_b, cfg3, states)
        assert code == h.S6.EXIT_HITS and s["resume"] == "resume" and s["all_families_ended"], s.get("error")
        assert s["start_plan"]["travelled"] is True and len(s["start_plan"]["travelled_sha256"]) == 64
        assert scr_a.shots + scr_b.shots == total == s["evaluated_total"] and s["evaluated_in_this_run"] == total - 300
        led = h.read_json(cfg3["ledger_path"])
        assert led["prior_evaluations"] == K.PRIOR_S6 + first["evaluations_started"] and led["by_use_in_prior"] == first["by_use"]
        assert led["by_use"][K.U_SCREEN] + first["by_use"][K.U_SCREEN] == total and led[K.LEDGER_RUNS_KEY] == 1
        assert led["by_use"].get(K.U_F64, 0) + first["by_use"].get(K.U_F64, 0) == use0[K.U_F64]
        _same_arrays(h, z0, _store_rows(h, cfg3, "X")[1])
        assert s["prior_info"]["earlier_runs"] == 1 and s["ledger"]["rows"]["counted_by_the_session"] == sum(use0.values())
        # ... and with the declaration but without the ledger, or with an OLDER ledger than the checkpoint: refused
        code, s = _toy_search(h, net, scr, _toy_cfg(h, out4, states, prior_dir=None, earlier_runs=1, **SMALL), states)
        assert code == h.S6.EXIT_USAGE and "absent" in s["error"]
        code, s = _toy_search(h, net, _NumpyScreen(h, net), dict(cfg2, stop_after=64), states)   # the first run goes on
        shutil.copyfile(ck2, os.path.join(prior, os.path.basename(ck2)))                         # its newer checkpoint
        shutil.rmtree(out4, ignore_errors=True)
        os.makedirs(out4)
        scr = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr, _toy_cfg(h, out4, states, prior_dir=prior, earlier_runs=1, **SMALL), states)
        assert code == h.S6.EXIT_USAGE and "an older ledger was carried" in s["error"] and scr.calls == 0
    finally:
        for o in (out, out2, out3, out4):
            shutil.rmtree(o, ignore_errors=True)


def test_toy_the_allowance_rule_no_batch_without_room_to_reevaluate_it():
    """Plan section 3: 'No batch is screened unless 256 evaluations of the allowance of 5,500 are left, so that every
    candidate of a screened batch can be re-evaluated', and the search ends there, counted ('the allowance ended').
    Here: batches of 16 and an allowance of 20.  Also the ledger's side of it (plan section 7 d): a batch is screened
    only if the rows of the search leave room for its screen passes and for as many double-precision passes."""
    h = H()
    np = h.np
    net = _firing_net(h)
    # on a path of 9 with threshold 3: A6 of basis X (exhaustive, the fourth family of the plan's order) holds 7 hits,
    # each re-evaluated: whatever the samples A7 and A8 draw, fewer than 16 of the allowance of 20 are left after it at
    # the latest, so A6 of basis Z -- the last family -- is never started
    states = _toy_states(h, 9, 3)
    out, out2 = _tmp(), _tmp()
    try:
        table = json.loads(json.dumps(K.LEDGER_TABLE))
        table["f64_allowance"] = 20
        cfg = _toy_cfg(h, out, states, **dict(SMALL, f64_allowance=20, ledger_table=table))
        scr = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr, cfg, states)
        assert code == (h.S6.EXIT_HITS if s["hits_total"] else h.S6.EXIT_OK), (code, s.get("error"))
        assert s["allowance_ended"] == h.S6.ALLOWANCE_STOP == "the allowance ended" and s["cut"] == h.S6.ALLOWANCE_STOP
        assert s["finished"] is True and s["all_families_ended"] is False and s["time_cut"] is None
        use = h.read_json(cfg["ledger_path"])["by_use"]
        left = 20 - use[K.U_F64]
        assert 0 <= left < 16, "the search stopped with %d of the allowance left" % (left,)
        assert use[K.U_SCREEN] == s["evaluated_total"] == scr.shots and s["f64_allowance"]["left"] == left
        ree = 0
        for b in XZ:
            arr = _store_rows(h, cfg, b)[1]
            flags = arr[b + "_flags"]
            assert not (flags & (h.S6.FLAG_NOT_REEVALUATED | h.S6.FLAG_INCOMPLETE_BATCH)).any()     # no batch left incomplete
            ree += int(((flags & h.S6.FLAG_REEVALUATED) > 0).sum())
            hit_s = (flags & h.S6.FLAG_SCREEN_HIT) > 0
            assert ((flags & h.S6.FLAG_REEVALUATED) > 0)[hit_s].all()            # every screen hit was re-evaluated
        assert ree == use[K.U_F64] and s["screen_report"]["screened_not_reevaluated"]["total"] == 0
        not_ended = [(f, b) for f in cfg["families"] for b in XZ if not s["families"][f][b]["ended"]]
        assert ("A6", "Z") in not_ended and s["families"]["A6"]["Z"]["evaluated"] == 0      # the end of the plan's order
        assert s["families"]["A7"]["X"]["evaluated"] >= 16                    # the first family: its first batch at least
        # the families are cut in the plan's order: after the first one that did not end, none was evaluated
        order = [(f, b) for f in PLAN_ORDER for b in XZ]
        first = min(order.index(x) for x in not_ended)
        assert all(s["families"][f][b]["evaluated"] == 0 for f, b in order[first + 1:])
        # a later start screens nothing more; the session's summary says 'incomplete' (exit code 14)
        scr2 = _NumpyScreen(h, net)
        code2, s2 = _toy_search(h, net, scr2, cfg, states)
        assert s2["resume"] == "ended" and scr2.calls == 0 and s2["evaluated_total"] == s["evaluated_total"]
        args = h.DRV.build_parser().parse_args(["summarize", "--out", out])
        rc, S = h.SUM.summarize(out, args, d=3)
        assert rc == K.EXIT_INCOMPLETE == 14 and any("did not evaluate every family" in t for t in S["incomplete"])
        assert S["search"]["allowance_ended"] == "the allowance ended" and S["hits_total"] == s["hits_total"]
        _strict_json(os.path.join(out, h.SUM.SUMMARY_JSON))

        # the rows of the search nearly used: a batch of 16 needs room for 32 passes, and is never cut to fit
        table = json.loads(json.dumps(K.LEDGER_TABLE))
        table["search_side"] = 100
        cfg = _toy_cfg(h, out2, states, **dict(SMALL, ledger_table=table))
        scr = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr, cfg, states)
        use = h.read_json(cfg["ledger_path"])["by_use"]
        side = sum(use.values())
        assert s["allowance_ended"] == h.S6.GUARD_STOP and not s["all_families_ended"] and s["finished"] is True
        assert use[K.U_SCREEN] == s["evaluated_total"] == scr.shots          # every screened batch was stored whole
        assert 100 - 32 < side <= 100, "the rows of the search hold %d of 100" % (side,)
        for b in XZ:
            flags = _store_rows(h, cfg, b)[1][b + "_flags"]
            assert not (flags & (h.S6.FLAG_NOT_REEVALUATED | h.S6.FLAG_INCOMPLETE_BATCH)).any()
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out2, ignore_errors=True)


def test_toy_r7_without_a_parent_hit_has_ended_whatever_is_left():
    """Plan section 1: "If A8 of a basis has no hit, R7 of that basis evaluates nothing."  Such a family has ENDED, and
    is recorded so even when nothing more may be screened when its turn comes (reports/36, m3: it was recorded as "not
    started", and a search that had in fact evaluated everything of R7 looked cut).  On a path of 9 no subset of five
    is a hit (PyMatching alone fails on all of them), whatever the sample draws.  A signal arrives during the last
    batch of A8: R7 of both bases must be recorded as ended; A5 is not started."""
    h = H()
    net = _firing_net(h)
    states = _toy_states(h, 9, 3)
    out = _tmp()

    def signal_in_call_16(o, call):              # A7: 60 per basis, then A8: 50 per basis, in batches of 16: calls 1-8,
        if call == 16:                           # then 9-16; call 16 screens the last candidates of A8 in basis Z
            h.S4._STOP["signal"] = 15            # what search4's handler of SIGTERM does
        return o

    try:
        cfg = _toy_cfg(h, out, states, **SMALL)
        scr = _NumpyScreen(h, net, spoil=signal_in_call_16)
        try:
            code, s = _toy_search(h, net, scr, cfg, states)
        finally:
            h.S4._STOP["signal"] = None          # never left set: every later search would stop at once
        assert scr.calls == 16 and scr.shots == 220 == s["evaluated_total"], (scr.calls, scr.shots, s.get("error"))
        assert str(s["stop_reason"]).startswith("signal") and not s["all_families_ended"] and s["time_cut"] is None
        fam = s["families"]
        for b in XZ:
            assert fam["A7"][b]["ended"] and fam["A8"][b]["ended"] and fam["A8"][b]["hits"] == 0
            r7 = fam["R7"][b]
            assert r7["ended"] is True and r7["end"] == "candidates exhausted" and r7["evaluated"] == 0, r7
            assert r7["stats"]["parent_hits"] == 0 and r7["stats"]["children_of_the_hits"] == 0
            assert not fam["A5"][b]["ended"] and fam["A5"][b]["evaluated"] == 0 and not fam["A6"][b]["ended"]
        assert str(fam["A5"]["X"]["end"]).startswith("stopped: signal")
        # stopped by a signal: the checks after the families did not run (the run script then runs no rule 4: m4)
        assert str(s["checks"]).startswith("skipped")
        # a later start continues with A5 (a signal is not the search's own time limit) and ends
        scr2 = _NumpyScreen(h, net)
        code2, s2 = _toy_search(h, net, scr2, cfg, states)
        assert s2["resume"] == "resume" and s2["all_families_ended"], s2.get("error")
        assert scr.shots + scr2.shots == s2["evaluated_total"] == 2 * (60 + 50 + 36 + 84)
        assert all(s2["families"]["R7"][b]["end"] == "candidates exhausted" for b in XZ) and isinstance(s2["checks"], dict)
    finally:
        h.S4._STOP["signal"] = None
        shutil.rmtree(out, ignore_errors=True)


def test_toy_a_screen_that_disagrees_stops_with_15_and_stop_rule_2_stops_first():
    """Plan section 3: a Delta above its limit, a decision that differs outside the margin, or a screen logit that is
    not finite stops the session (exit 15); the checkpoint of such a run is never resumed or read.  Stop rule 2 (a
    correction on the zero syndrome) stops before anything is searched."""
    h = H()
    np = h.np
    net = _firing_net(h)
    states = _toy_states(h, 11, 4)

    def near_zero(o, call):                      # from the third batch on: one decision of every input inside the margin,
        if call >= 3:                            # where my copy has -1: the input is re-evaluated and Delta_all is 1.001
            o = o.copy()
            o[:, 0, 1, 1, 1] = 0.001
        return o

    out, out2, out3, out4 = _tmp(), _tmp(), _tmp(), _tmp()
    try:
        cfg = _toy_cfg(h, out, states, **SMALL)
        scr = _NumpyScreen(h, net, spoil=near_zero)
        code, s = _toy_search(h, net, scr, cfg, states)
        assert code == h.S6.EXIT_SCREEN_DISAGREES == 15 and s["error"] == h.S6.SCREEN_STOP and s["finished"] is False
        det = _strict_json(os.path.join(cfg["out"], cfg["tag"] + "_SCREEN_DISAGREES.json"))
        assert det["violating_candidates"] == 16 and det["candidates"][0]["delta_all"] > 1.0 and det["basis"] == "X"
        assert det["candidates"][0]["flips_outside_the_margin"] == 0 and det["candidates"][0]["flips_inside_the_margin"] == 1
        use = h.read_json(cfg["ledger_path"])["by_use"]
        assert use[K.U_SCREEN] == 48 and use[K.U_F64] >= 16 and s["evaluated_total"] == 32      # the third batch is not stored
        # the small results hold every STORED candidate also after exit 15 (plan section 3; reports/36, m5): the two
        # batches that ended, which are the first 32 drawn of A7 in basis X, and the indices drawn
        with open(os.path.join(cfg["out"], cfg["tag"] + "_candidates.csv"), "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        assert len(lines) == 32 + 1 == s["candidates_file_rows"] + 1 and lines[0].startswith("basis,record,family,size,members,")
        assert all(ln.startswith("X,%d,A7,4," % (i,)) for i, ln in enumerate(lines[1:]))
        drawn = _strict_json(os.path.join(cfg["out"], cfg["tag"] + "_samples.json"))["indices"]
        assert drawn == dict((f, dict((b, _drawn(cfg, b, 11)[f]) for b in XZ)) for f in ("A7", "A8"))
        ck = os.path.join(cfg["out"], cfg["tag"] + "_checkpoint.npz")
        assert h.S4.read_checkpoint_meta(ck)["stopped_by"] == h.S6.SCREEN_STOP
        good = _NumpyScreen(h, net)
        for no_screen in (False, True):
            code, s = _toy_search(h, net, good, dict(cfg, no_screen=no_screen), states)
            assert code == h.S6.EXIT_USAGE and "stopped with exit 15" in s["error"] and good.calls == 0
        args = h.DRV.build_parser().parse_args(["summarize", "--out", out])
        rc, S = h.SUM.summarize(out, args, d=3)
        assert rc == 15 and S["readings"]["not_decided"] and [x["id"] for x in S["readings"]["sentences"]] == ["S5.14", "S5.15"]
        # a screen logit that is not finite
        cfg = _toy_cfg(h, out2, states, **SMALL)
        scr = _NumpyScreen(h, net, spoil=lambda o, call: np.where(np.arange(o.size).reshape(o.shape) == 5, np.float32("nan"), o))
        code, s = _toy_search(h, net, scr, cfg, states)
        assert code == 15 and s["evaluated_total"] == 0 and "not finite" in s["disagreement"]["what"]
        assert h.read_json(cfg["ledger_path"])["by_use"] == {K.U_SCREEN: 16}
        with open(os.path.join(cfg["out"], cfg["tag"] + "_candidates.csv"), "r", encoding="utf-8") as f:
            assert len(f.read().splitlines()) == 1 and s["candidates_file_rows"] == 0    # the header: no batch had ended
        # stop rule 2: the firing network gives a correction on the zero syndrome
        cfg = _toy_cfg(h, out3, states, check_rule2=True, **SMALL)
        scr = _NumpyScreen(h, net)
        code, s = _toy_search(h, net, scr, cfg, states)
        assert code == h.S6.EXIT_RULE2 == 4 and s["rule2_violated"] is True and "STOP RULE 2" in s["stop_reason"]
        assert h.read_json(cfg["ledger_path"])["by_use"] == {} and scr.shots == 2      # the two zero syndromes, counted apart
        assert h.read_json(cfg["passes_path"])["counts"] == {"rule2_zero_syndrome_f64_d3": 2, "rule2_zero_syndrome_port_d3": 2}
        assert not os.path.isfile(os.path.join(cfg["out"], cfg["tag"] + "_checkpoint.npz"))
        rc, S = h.SUM.summarize(out3, h.DRV.build_parser().parse_args(["summarize", "--out", out3]), d=3)
        assert rc == 11 and "stop rule 2" in S["why_stopped"]
        # the random network passes stop rule 2; a port that is not finite on the zero syndrome is a disagreement
        rnd = _random_toy_net(h)
        cfg = _toy_cfg(h, out4, states, check_rule2=True, **SMALL)
        code, s = _toy_search(h, rnd, _NumpyScreen(h, rnd, spoil=lambda o, call: o * np.float32("nan")), cfg, states)
        assert code == 15 and "not finite" in s["stop_reason"] and h.read_json(cfg["ledger_path"])["by_use"] == {}
        shutil.rmtree(out4, ignore_errors=True)
        os.makedirs(out4)
        cfg = _toy_cfg(h, out4, states, check_rule2=True, **SMALL)
        scr = _NumpyScreen(h, rnd)
        code, s = _toy_search(h, rnd, scr, dict(cfg, stop_after=64), states)
        assert code in (h.S6.EXIT_NOT_FINISHED, h.S6.EXIT_HITS) and s["rule2_violated"] is False, s.get("error")
        assert all(s["zero_syndrome"][b]["my_copy_f64"]["n_decisions_on"] == 0 for b in XZ) and s["evaluated_total"] == 64
        # the records of the random network are those of my copy on each candidate (whatever they are)
        st = states["X"]
        rows, arr = _store_rows(h, cfg, "X")
        ree = (arr["X_flags"] & h.S6.FLAG_REEVALUATED) > 0
        for r in list(np.flatnonzero(ree))[:12]:
            ev = h.R.my_copy_one(rnd, st, rows[r][1])
            assert int(ev["obs"][0]) == int(arr["X_obs"][r]) and int(ev["pre_L"][0]) == int(arr["X_pre_L"][r])
            assert int(ev["residual"][0].sum()) == int(arr["X_res_w"][r])
            assert [int(ev["per_p"][q]["fin"][0]) for q in K.PS_KEYS] == [int(v) for v in arr["X_fin"][r]]
            assert abs(float(ev["margin"][0]) - float(arr["X_margin"][r])) <= 1e-12
        print("INFO random toy network: %d of 64 candidates re-evaluated, %d hits, %d with a decision inside the margin"
              % (int(ree.sum()), s["hits_total"], s["bases"]["X"]["inside_margin"]))
    finally:
        for o in (out, out2, out3, out4):
            shutil.rmtree(o, ignore_errors=True)


# ----------------------------------------------------------------------------
# TOY tests: the whole chain search -> list -> R4.2's bookkeeping -> R4.3 -> R4.4 -> summary
# ----------------------------------------------------------------------------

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

    def __init__(self, left, limit=120.0):
        self.left, self.limit = float(left), float(limit)

    def check(self):
        pass

    def check_signal(self):
        pass

    def remaining_min(self):
        return self.left

    def minutes(self):
        return self.limit - self.left


def _args(h, out, command, *more):
    return h.DRV.build_parser().parse_args([command, "--out", out] + list(more))


def _made_up_r42(h, out, lists, d=17, exit_code=30, hard=(), incomplete=(), ps=None):
    """The files that NVIDIA's dump (reference_dump.py) and the comparison (confirm_hits.py) leave when R4.2 ran --
    MADE UP by the test, with every hit of the list 'confirmed as shipped' at both p (or only at the values `ps`: a
    dump that was cut after its first case).  NVIDIA's code never runs in a self-check; these files only let the
    bookkeeping after it (the outcome, the summary) be exercised."""
    nd = K.nvidia_dir(out, d)
    for sub in ("ref_nvidia", "confirm_nvidia"):
        os.makedirs(os.path.join(nd, sub), exist_ok=True)
    K.write_json_strict(os.path.join(nd, "ref_nvidia", "MANIFEST.json"),
                        {"problems": [], "no_zero_row": True, "made_up_by_the_self_checks": True})
    hits = dict((b, [{"record": x["record"], "members": x["members"],
                      "per_p": dict((q, {"confirmed_as_shipped": True}) for q in (ps if ps is not None else K.PS_KEYS))}
                     for x in lists[b]]) for b in XZ)
    n = sum(len(v) for v in hits.values())
    K.write_json_strict(os.path.join(nd, "confirm_nvidia", "confirm_summary.json"),
                        {"exit_code": int(exit_code), "hard": list(hard), "incomplete": list(incomplete), "errors": [],
                         "hits": hits, "hits_examined": n, "hits_confirmed_as_shipped": n, "no_zero_row": True,
                         "made_up_by_the_self_checks": True})


def _rule4(h, out, net, states, d, ledger_path, passes_path, clock=None, prior_dir=None, max_events=20, steps=("r43", "r44"),
           net_loader=None):
    """R4.3 and R4.4 of s6_rule4.py on the toy world, as session6.py runs them but with the toy's states and oracles.
    Returns (order, the ledger, R4.3's (code, results) or None, R4.4's or None)."""
    h.ci.register("toy_firing", net)
    _lists, order, search = h.R6.load_list(out, d=d)
    led, _info = L.open_ledger(ledger_path, net.sha256, prior_dir=prior_dir, declared_runs=1 if prior_dir else 0)
    passes = h.S4.PassCounter(passes_path)
    ts = _ToyStates(states)
    r43 = r44 = None
    if "r43" in steps:
        r43 = h.R6.run_r43(out, net, order, search, led, passes, d=d, clock=clock, prior_dir=prior_dir,
                           check_pins=False, model_key="toy_firing", states=ts)
    if "r44" in steps:
        r44 = h.R6.run_r44(out, order, search, led, passes, max_events, d=d, prior_dir=prior_dir, check_pins=False,
                           states=ts, oracle_factory=_toy_oracles(h, states, int(d) * (int(d) * int(d) - 1), max_events),
                           net_loader=net_loader)
    return order, led, r43, r44


def test_toy_the_whole_chain_with_the_numbers_of_the_plan():
    """The whole session on the toy world WITH THE PLAN'S OWN NUMBERS -- a path of 17 mechanisms per basis, A5 6,188
    and A6 12,376 subsets, A7 400 of 19,448 and A8 300 of 24,310 drawn with the plan's seeds, R7 at most 300, batches
    of 256, the allowance of 5,500, the list of 128 per basis, 25 and 25 in turn, the ledger's table -- through the
    real code: the search, the hit and list files, the commands that plan and reserve NVIDIA's rows and record the
    outcome of R4.2 (its three outcomes; NVIDIA's own files are made up by the test), R4.3 (certify_interval) with one
    re-evaluation and two interval passes per hit, R4.4 (exact_matching) at both p with the matcher's guarantee after
    it (part A's s5a_radius), and the summary with its sentences and its exit code 21."""
    h = H()
    np = h.np
    net = _firing_net(h)
    states = _toy_states(h, 17, 7)
    out, out_b = _tmp(), _tmp()
    try:
        cfg = _toy_cfg(h, out, states, d=17)
        assert sorted(h.S6.differences_from_plan(cfg)) == ["circuits", "n_mech", "path1", "path1_weight"]
        assert cfg["tag"] == "s6_fast_d17" and cfg["out"] == K.search_dir(out) and cfg["ledger_table"] == K.LEDGER_TABLE
        scr = _NumpyScreen(h, net)
        t0 = time.time()
        code, s = _toy_search(h, net, scr, cfg, states)
        t_search = time.time() - t0
        assert code == h.S6.EXIT_HITS, (code, s.get("error"))
        assert s["finished"] and s["all_families_ended"] and s["batch"] == 256
        lists, order, total, f64 = _check_a_finished_toy_search(h, cfg, states, s, 17, scr.shots)
        fam = s["families"]
        for b in XZ:
            assert [fam[f][b]["evaluated"] for f in ("A5", "A6", "A7", "A8")] == [6188, 12376, 400, 300]
            assert fam["A5"][b]["hits"] == 0 == fam["A6"][b]["hits"] and fam["R7"][b]["evaluated"] <= 300
            assert len(lists[b]) == min(128, s["bases"][b]["hits_any_p"])
        n = len(order)
        assert 2 * (6188 + 12376 + 400 + 300) <= total <= K.CANDIDATES_PLANNED and n > 0
        use = h.read_json(cfg["ledger_path"])["by_use"]
        assert use == {K.U_SCREEN: total, K.U_F64: f64} and f64 <= K.F64_ALLOWANCE - K.F64_RESERVE
        assert scr.calls >= math.ceil(total / 256.0)
        ids = [K.hit_id(17, x) for x in order]
        blocks = [(k, len(list(g))) for k, g in itertools.groupby(order, key=lambda x: (x["n_faults"], x["basis"]))]
        assert all(c <= 25 for _k, c in blocks)
        print("INFO the plan's numbers on the toy world: %d candidates in %.0f s, %d double-precision passes, %d hits (%s), "
              "%d on the list (%s), the first blocks of the order of rule 4: %r"
              % (total, t_search, f64, s["hits_total"], json.dumps(s["by_size"]["hits"], sort_keys=True), n,
                 json.dumps(s["list"]["per_basis"], sort_keys=True), blocks[:6]))

        # ---- R4.2: the rows are planned and reserved before NVIDIA's code would be launched; its three outcomes ----
        ndir = K.nvidia_dir(out)
        n_bases = sum(1 for b in XZ if lists[b])
        with _driver_on_a_toy_folder(h, net):                       # the ledger of this folder is the toy network's
            assert h.DRV.cmd_nvidia_rows(_args(h, out, "nvidia-rows")) == 0
            plan = h.read_json(os.path.join(ndir, "nvidia_plan.json"))
            assert plan["run"] is True and plan["n_rows"] == 256 and plan["distinct_hits_sent"] == n
            assert plan["ledger_passes_to_reserve"] == 2560 * n_bases and plan["ledger_reserved"] == 0
            assert h.read_json(cfg["ledger_path"])["by_use"] == use                     # planning counts nothing
            assert h.DRV.cmd_nvidia_reserve(_args(h, out, "nvidia-reserve")) == 0
            led_d = h.read_json(cfg["ledger_path"])
            assert led_d["by_use"][K.U_NVIDIA] == 2560 * n_bases
            first = led_d["records"]["r42_first"]
            assert first["rows"] == 2560 * n_bases and first["list_digest"] == plan["list_digest"]
            assert first["code_sha256"] == h.DRV.code_sha256() and first["code_sha256"]["confirm_hits.py"]
            assert h.DRV.cmd_nvidia_reserve(_args(h, out, "nvidia-reserve")) == 0       # already reserved: not twice
            assert h.read_json(cfg["ledger_path"])["by_use"][K.U_NVIDIA] == 2560 * n_bases
            # (c) the dump was cut by its limit: not decided
            rc = h.DRV.cmd_nvidia_outcome(_args(h, out, "nvidia-outcome", "--prepared", "1", "--dump-rc", "124"))
            oc = h.read_json(os.path.join(ndir, "r42_outcome.json"))
            assert rc == h.DRV.EXIT_NOTHING and oc["outcome"] == K.R42_NOT_DECIDED and oc["rows_reserved"] == 2560 * n_bases
            assert h.read_json(cfg["ledger_path"])["records"]["r42_outcome_first"]["outcome"] == K.R42_NOT_DECIDED
            # (b) the comparison ended with its code 1: a hard check failed
            _made_up_r42(h, out, lists, exit_code=1, hard=["a hard line made up by the test"])
            rc = h.DRV.cmd_nvidia_outcome(_args(h, out, "nvidia-outcome", "--prepared", "1", "--dump-rc", "0", "--confirm-rc", "1"))
            assert rc == h.DRV.EXIT_HARD == 11 and h.read_json(os.path.join(ndir, "r42_outcome.json"))["outcome"] == K.R42_HARD
            rc_s, S = h.SUM.summarize(out, _args(h, out, "summarize"))
            assert rc_s == 11 and S["stopped_with"] == 11 and [x["id"] for x in S["readings"]["sentences"]] == ["S5.10", "S5.14", "S5.15"]
            # (a) every case complete and the comparison ended with 30
            _made_up_r42(h, out, lists)
            rc = h.DRV.cmd_nvidia_outcome(_args(h, out, "nvidia-outcome", "--prepared", "1", "--dump-rc", "0", "--confirm-rc", "30"))
            oc = h.read_json(os.path.join(ndir, "r42_outcome.json"))
            assert rc == 0 and oc["outcome"] == K.R42_RAN and oc["hits_examined"] == n and oc["repeat_r42"] is False

        # ---- R4.3 and R4.4, in the order of the list -----------------------------------------------------------------
        t0 = time.time()
        order2, led, (rc43, r43), (rc44, r44) = _rule4(h, out, net, states, 17, cfg["ledger_path"], cfg["passes_path"])
        t_rule4 = time.time() - t0
        assert [K.hit_id(17, x) for x in order2] == ids
        assert rc43 == 0 and r43["complete"] and r43["certified"] == n and r43["failed"] == 0 and r43["not_decided"] == 0
        assert [e["id"] for e in r43["items"]] == ids and r43["certificates_made_again"] == 0
        assert all(e["two_path"] == "the search's check" and e["uses"] == [K.U_REEVAL, K.U_R43] and e["repeat"] is False
                   and e["reevaluation"]["per_p"] == dict((q, {"hit": True, "pipeline_correct": False,
                                                                 "pymatching_alone_correct": True}) for q in K.PS_KEYS)
                   for e in r43["items"])
        assert r43["checks_on_every_hit"]["two_path_checked_in_this_step"] == 0
        # one re-evaluation and two interval passes per hit of the list: with 128 hits per basis the rows are full
        assert led.used(K.U_REEVAL) == n <= 256 and led.used(K.U_R43) == 2 * n <= 512
        assert led.used(K.U_REEVAL_AGAIN) == 0 == led.used(K.U_R43_AGAIN)
        assert rc44 == 0 and r44["complete"] and r44["n_hit_p"] == 2 * n and r44["reevaluated_in_this_step"] == 0
        assert r44["holds"] == n and r44["does_not_hold"] == n and r44["not_decided"] == 0
        assert list(r44["items"]) == ids or sorted(r44["items"]) == sorted(ids)
        for hid in ids:
            a, b = r44["items"][hid]["0.006"], r44["items"][hid]["0.003"]
            assert a["decided"] and a["holds"] is True and a["a2"]["verdict"] == K.VERDICT_BELOW
            assert b["decided"] and b["holds"] is False and b["a2"]["verdict"] == K.VERDICT_ABOVE
            assert a["a2"]["w_min"] == 34.0 and b["a2"]["w_min"] == 2.5 and a["n_events_sp"] == a["n_events_s"] + 4 <= 20
        assert r44["a2"]["verdicts"] == {K.VERDICT_BELOW: n, K.VERDICT_ABOVE: n} and r44["a2"]["not_reached"] == 0
        total_counted = total + f64 + 2560 * n_bases + 3 * n
        assert led.session_total() == total_counted <= K.PLANNED_TOTAL and led.reserves()["above_planned"] == 0
        for name in ("r43_results.json", "r44_results.json"):
            _strict_json(os.path.join(out, "rule4", name))

        # ---- the summary ---------------------------------------------------------------------------------------------
        rc, S = h.SUM.summarize(out, _args(h, out, "summarize", "--status", "COMPLETE", "--declared", "0"))
        assert rc == K.EXIT_CERTIFIED == 21 and S["exit_code"] == 21 and S["stopped_with"] is None and S["incomplete"] == []
        assert S["certified_failing_sets"] == n == S["hits_on_the_list"] and S["certified_at_both_p"] == 0
        by = {}
        for x in order:
            by[x["n_faults"]] = by.get(x["n_faults"], 0) + 1
        assert S["certified_by_size"] == by and S["certified_p_by_size"] == dict((k, ["0.006"]) for k in by)
        assert S["smallest_size_of_a_certified_set"] == min(by) == S["smallest_size_of_a_hit"] == 7
        assert S["failing_steps"] == {"R4.4 at p=0.003": n} and S["undecided_steps"] == {}
        assert len(S["certificates_disagree"]) == n and S["matcher_guarantee"]["of_certified_sets"] == {K.VERDICT_BELOW: n}
        assert S["r42"]["files_from"] == "this run" and S["r42"]["outcome"]["outcome"] == K.R42_RAN
        t = S["ledger_table"]
        assert t["counted_by_the_session"] == total_counted and t["ordinary_passes"] == total_counted and t["reserve_1_used"] == 0
        assert [r["this_run"] for r in t["rows"][:6]] == [0, total, f64, n, 2 * n, 2560 * n_bases]
        assert all(r["beyond_this_row"] == 0 for r in t["rows"])
        sen = dict((x["id"], x) for x in S["readings"]["sentences"])
        assert list(sen) == list(K.READING_IDS) and S["readings"]["not_decided"] is None
        assert sen["S5.01"]["applies"] and "A failing set of 7 faults is certified at d = 17" in sen["S5.01"]["text"]
        assert "p = 0.006)" in sen["S5.01"]["text"] and sen["S5.02"]["applies"]
        assert "five faults: all 6,188 subsets" in sen["S5.03"]["text"] and "six faults: all 12,376 subsets" in sen["S5.03"]["text"]
        assert sen["S5.03"]["text"].count("; no hit") == 2 and not sen["S5.04"]["applies"] and not sen["S5.05"]["applies"]
        assert sen["S5.06"]["applies"] and sen["S5.07"]["applies"] and "exact 95 % interval" in sen["S5.08"]["text"]
        assert "d = 17: 7 (8.5)" in sen["S5.09"]["text"] and not sen["S5.11"]["applies"] and not sen["S5.13"]["applies"]
        assert "on the %s hit(s) compared (256 rows per basis and p" % ("{:,}".format(n),) in sen["S5.10"]["text"]
        from_r7 = [it for it in S["hits_of_the_list"] if it["family"] == "R7"]
        assert all(it["parent_record"] is not None and it["certified_at"] == ["0.006"] for it in from_r7)
        text = _read(out, h.SUM.SUMMARY_TXT)
        assert "S5.01 certified_failing_set [applies]" in text and "S5.05 no_hit [does not apply]" in text
        _strict_json(os.path.join(out, h.SUM.SUMMARY_JSON))
        print("INFO the plan's numbers on the toy world: rule 4 on %d hits in %.0f s (R4.3 %.1f s of certificates, library "
              "%s); %d of the certified sets come from R7; the session counted %d passes of the %d planned"
              % (n, t_rule4, r43["certificate_seconds"], (r43["backend"] or {}).get("name"), len(from_r7), total_counted,
                 K.PLANNED_TOTAL))

        # ---- reports/36, M1: NVIDIA's dump cut after its first case certifies NOTHING ---------------------------------
        # reference_dump.py writes its manifest before its first case and after each one: cut by its limit inside the
        # second case (p = 0.003) it leaves the case p = 0.006, and confirm_hits.py then ends with 30, because hits are
        # confirmed at that p.  The outcome is (c) 'not decided' and -- plan section 4, third text -- no (hit, p)
        # counts as held: although R4.3 and R4.4 hold at p = 0.006 for every hit of the list, nothing is certified,
        # the exit code is 14 and the sentences agree with each other.
        _made_up_r42(h, out, lists, ps=("0.006",), incomplete=["made up by the test: the case p = 0.003 never ran"])
        with _driver_on_a_toy_folder(h, net):
            rc = h.DRV.cmd_nvidia_outcome(_args(h, out, "nvidia-outcome", "--prepared", "1", "--dump-rc", "124",
                                                "--confirm-rc", "30"))
        oc = h.read_json(os.path.join(ndir, "r42_outcome.json"))
        assert rc == h.DRV.EXIT_NOTHING and oc["outcome"] == K.R42_NOT_DECIDED and oc["comparison_exit_code"] == 30
        rc, S = h.SUM.summarize(out, _args(h, out, "summarize"))
        assert rc == K.EXIT_INCOMPLETE == 14 and S["certified_failing_sets"] == 0 and S["certified_by_size"] == {}
        assert S["smallest_size_of_a_certified_set"] is None and S["not_decided_hits"] == n
        assert any(x.startswith("R4.2 is not decided") for x in S["incomplete"])
        assert S["r42"]["counts_for_the_certificates"] is False
        assert S["r42"]["comparison_information"] == {"held": n, "not_held": 0, "not_compared": n}
        for it in S["hits_of_the_list"]:
            assert it["certified"] is False and it["certified_at"] == []
            a, b = it["per_p"]["0.006"], it["per_p"]["0.003"]
            assert a["steps"] == {"hit": True, "R4.2": None, "R4.3": True, "R4.4": True} and a["verdict"] == "not decided"
            assert b["steps"] == {"hit": True, "R4.2": None, "R4.3": True, "R4.4": False} and b["verdict"] == "not certified"
            assert a["r42_information"]["confirmed_as_shipped"] is True          # information: it is not the step
            assert b["r42_information"]["confirmed_as_shipped"] is None
            assert "no (hit, p) counts as held" in a["notes"]["R4.2"]
        sen = dict((x["id"], x) for x in S["readings"]["sentences"])
        assert not sen["S5.01"]["applies"] and not sen["S5.02"]["applies"] and not sen["S5.03"]["applies"]
        assert sen["S5.04"]["applies"] and "none is certified" in sen["S5.04"]["text"]
        assert sen["S5.10"]["applies"]
        assert sen["S5.10"]["text"].startswith("R4.2 could not run (the dump ended with exit code 124")
        assert "certifies nothing" in sen["S5.10"]["text"]
        assert ("the comparison confirmed %d (hit, p) as shipped and did not confirm 0; %d (hit, p) were not compared"
                % (n, n)) in sen["S5.10"]["text"]
        assert "d = 17: none certified in this session (8.5)" in sen["S5.09"]["text"]
        text = _read(out, h.SUM.SUMMARY_TXT)
        assert "S5.01 certified_failing_set [does not apply]" in text
        assert "R4.2 is 'not decided' for EVERY hit of the list" in text

        # ---- the same results without R4.2: hits, none certified, something incomplete (exit code 14) ----------------
        shutil.rmtree(out_b, ignore_errors=True)
        os.makedirs(os.path.join(out_b, "rule4"))
        shutil.copytree(os.path.join(out, "search_d17"), os.path.join(out_b, "search_d17"),
                        ignore=shutil.ignore_patterns("*.bin", "*.npz", "*.csv"))
        for name in ("r43_results.json", "r44_results.json"):
            shutil.copyfile(os.path.join(out, "rule4", name), os.path.join(out_b, "rule4", name))
        shutil.copyfile(cfg["ledger_path"], os.path.join(out_b, K.LEDGER_NAME))
        rc, S = h.SUM.summarize(out_b, _args(h, out_b, "summarize"))
        assert rc == K.EXIT_INCOMPLETE == 14 and S["certified_failing_sets"] == 0 and S["not_decided_hits"] == n
        assert any(x.startswith("R4.2 is not decided") for x in S["incomplete"])
        sen = dict((x["id"], x) for x in S["readings"]["sentences"])
        assert sen["S5.04"]["applies"] and not sen["S5.01"]["applies"] and "R4.2 could not run" in sen["S5.10"]["text"]
        rc, S = h.SUM.summarize(out_b, _args(h, out_b, "summarize", "--stop-code", "10"))
        assert rc == 10 and S["readings"]["not_decided"]                # the run script stopped the session early
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out_b, ignore_errors=True)


def test_toy_r43_stopped_by_its_memory_guard_and_the_passes_no_row_foresees():
    """Plan sections 4 and 7 (d).  R4.3 is stopped by its memory guard inside a certificate and started again: the
    certificate that was cut is made AGAIN, and its three passes are counted under the uses that no row of the table
    foresees, taken from what the rows of the search left unused; when nothing is left there, the hit is 'not
    decided' and is counted as such.  A hit that R4.3 did not reach is re-evaluated by R4.4 (one counted pass)."""
    h = H()
    net = _firing_net(h)
    states = _toy_states(h, 9, 3)                                # A6 holds 7 hits per basis, whatever is drawn
    out, out2, out3 = _tmp(), _tmp(), _tmp()
    small = dict(SMALL, list_limit=4)
    try:
        cfg = _toy_cfg(h, out, states, **small)
        code, s = _toy_search(h, net, _NumpyScreen(h, net), cfg, states)
        n = s["list"]["total"]
        assert code == h.S6.EXIT_HITS and n == 8
        base = dict(h.read_json(cfg["ledger_path"])["by_use"])
        order, led, (rc, res), _none = _rule4(h, out, net, states, 3, cfg["ledger_path"], cfg["passes_path"],
                                              clock=_TripClock(h.C, 3), steps=("r43",))
        ids = [K.hit_id(3, x) for x in order]
        assert rc == h.R6.EXIT_NOT_FINISHED and "memory" in res["cut"] and res["step_ended"] is False
        assert res["certified"] == 2 and res["not_decided"] == n - 2 and res["started"] == dict((i, 1) for i in ids[:3])
        assert led.used(K.U_REEVAL) == 3 and led.used(K.U_R43) == 5        # the third's first pass was counted, then cut
        assert list(res["reevaluations_without_a_certificate"]) == [ids[2]]
        # the step is started again (the run script does it, inside R4.3's 120 minutes)
        order, led, (rc, res), _none = _rule4(h, out, net, states, 3, cfg["ledger_path"], cfg["passes_path"], steps=("r43",))
        assert rc == 0 and res["complete"] and res["certified"] == n and res["certificates_made_again"] == 1
        assert led.used(K.U_REEVAL_AGAIN) == 1 and led.used(K.U_R43_AGAIN) == 2
        assert led.used(K.U_REEVAL) == n and led.used(K.U_R43) == 2 * n - 1
        again = [e for e in res["items"] if e["repeat"]]
        assert [e["id"] for e in again] == [ids[2]] and again[0]["uses"] == [K.U_REEVAL_AGAIN, K.U_R43_AGAIN]
        assert res["started"][ids[2]] == 2 and res["reevaluations_without_a_certificate"] == {}
        rows = led.report()["rows"]
        assert rows["rows"][6]["this_run"] == 3 and rows["search_side_counted"] == base[K.U_SCREEN] + base[K.U_F64] + 3
        # a third start has nothing left to do and counts nothing
        before = _read(cfg["ledger_path"])
        order, led, (rc, res), _none = _rule4(h, out, net, states, 3, cfg["ledger_path"], cfg["passes_path"], steps=("r43",))
        assert rc == 0 and res["certified"] == n and _read(cfg["ledger_path"]) == before

        # nothing left in the rows of the search: the certificate that was cut cannot be made again
        cfg = _toy_cfg(h, out2, states, **small)
        code, s = _toy_search(h, net, _NumpyScreen(h, net), cfg, states)
        order, led, (rc, res), _none = _rule4(h, out2, net, states, 3, cfg["ledger_path"], cfg["passes_path"],
                                              clock=_TripClock(h.C, 2), steps=("r43",))
        ids = [K.hit_id(3, x) for x in order]
        assert rc == h.R6.EXIT_NOT_FINISHED and res["certified"] == 1
        led.count(K.U_PC_SCREEN, led.search_side_room() - 2)          # the rows of the search are used but for 2 passes
        order, led, (rc, res), (rc44, r44) = _rule4(h, out2, net, states, 3, cfg["ledger_path"], cfg["passes_path"])
        assert rc == 0 and res["step_ended"] and not res["complete"] and res["certified"] == n - 1 and res["no_pass_left"] == 1
        item = [e for e in res["items"] if e["id"] == ids[1]][0]
        assert item["r43"]["holds"] is None and item["r43"]["reason"] == h.R6.NO_PASS_LEFT and item["reevaluation"] is not None
        assert led.used(K.U_REEVAL_AGAIN) == 0 and led.used(K.U_REEVAL) == n and led.used(K.U_R43) == 2 * n - 1
        assert led.search_side_room() == 2
        # R4.4 still decides that hit (its re-evaluation was made before the certificate was cut), and counts nothing
        assert rc44 == 0 and r44["complete"] and r44["holds"] == n and r44["reevaluated_in_this_step"] == 0
        rc, S = h.SUM.summarize(out2, _args(h, out2, "summarize"), d=3)
        assert rc == 14 and any("R4.3 did not complete" in x for x in S["incomplete"]) and S["certified_failing_sets"] == 0

        # R4.3 did not reach any hit (its step limit): R4.4 re-evaluates the hits itself, one counted pass each
        cfg = _toy_cfg(h, out3, states, **small)
        code, s = _toy_search(h, net, _NumpyScreen(h, net), cfg, states)
        order, led, (rc, res), _none = _rule4(h, out3, net, states, 3, cfg["ledger_path"], cfg["passes_path"],
                                              clock=_FixedClock(1.0), steps=("r43",))
        assert rc == 0 and res["step_ended"] and not res["complete"] and res["not_reached"] == n and "less than 3 min" in res["cut"]
        assert led.used(K.U_REEVAL) == 0 == led.used(K.U_R43)
        calls = []
        order, led, _none, (rc44, r44) = _rule4(h, out3, net, states, 3, cfg["ledger_path"], cfg["passes_path"],
                                                steps=("r44",), net_loader=lambda: (calls.append(1), net)[1])
        assert rc44 == 0 and r44["complete"] and r44["reevaluated_in_this_step"] == n == len(calls)
        assert led.used(K.U_REEVAL) == n and led.used(K.U_R43) == 0
        # the one further run: R4.3 then finds the row of the re-evaluations used and takes from the rows of the search
        order, led, (rc, res), _none = _rule4(h, out3, net, states, 3, cfg["ledger_path"], cfg["passes_path"], steps=("r43",))
        assert rc == 0 and res["complete"] and res["certified"] == n
        # (its re-evaluations are second ones, which no row foresees; its interval passes are the row's own)
        assert led.used(K.U_REEVAL) == n and led.used(K.U_REEVAL_AGAIN) == n and led.used(K.U_R43) == 2 * n
        assert led.used(K.U_R43_AGAIN) == 0 and all(e["uses"] == [K.U_REEVAL_AGAIN, K.U_R43] for e in res["items"])
    finally:
        for o in (out, out2, out3):
            shutil.rmtree(o, ignore_errors=True)


@contextlib.contextmanager
def _driver_on_a_toy_folder(h, net):
    """session6.py opens the ledger of the Fast weights (session6._open_ledger).  In a folder of the toy world the
    ledger belongs to the made-up network: the same opener, with that one name changed, for the time of the test."""
    def opener(args):
        return L.open_ledger(os.path.join(args.out, K.LEDGER_NAME), net.sha256, prior_dir=h.DRV._dir(args.prior_dir),
                             declared_runs=int(args.earlier_runs), table=K.LEDGER_TABLE)
    with _patched(h.DRV, "_open_ledger", opener):
        yield


def test_toy_a_later_run_that_screens_nothing_and_the_one_repeat_of_r42():
    """Plan sections 2, 4 and 7.  A first run ends with hits and with R4.2 'not decided' (its dump was cut); R4.3 and
    R4.4 ran.  The author carries the ledger, the checkpoints and R4.2's small files to a later run.  That run screens
    nothing and reads the stored candidates (the same list); in the mode 'no-screen' R4.2 is not run again; in the
    mode 'repeat-r42' its rows are reserved once, under their own use, only with confirm_hits.py and my copy
    unchanged, and there is no third run; R4.3 and R4.4 adopt the earlier checkpoints and make no certificate again."""
    h = H()
    net = _firing_net(h)
    states = _toy_states(h, 9, 3)                                # A6 holds 7 hits per basis, whatever is drawn
    small = dict(SMALL, list_limit=4)
    run1, run2, run3 = _tmp(), _tmp(), _tmp()
    try:
        # ---- the first run ---------------------------------------------------------------------------------------
        cfg1 = _toy_cfg(h, run1, states, d=17, **small)
        code, s1 = _toy_search(h, net, _NumpyScreen(h, net), cfg1, states)
        n = s1["list"]["total"]
        assert code == h.S6.EXIT_HITS and n == 8 and s1["all_families_ended"]
        with _driver_on_a_toy_folder(h, net):
            assert h.DRV.cmd_nvidia_rows(_args(h, run1, "nvidia-rows")) == 0
            before = _read(cfg1["ledger_path"])
            rc = h.DRV.cmd_nvidia_reserve(_args(h, run1, "nvidia-reserve", "--mode", "repeat-r42"))
            assert rc == h.DRV.EXIT_USAGE and _read(cfg1["ledger_path"]) == before      # nothing to repeat in a first run
            assert h.DRV.cmd_nvidia_reserve(_args(h, run1, "nvidia-reserve")) == 0
            rc = h.DRV.cmd_nvidia_outcome(_args(h, run1, "nvidia-outcome", "--prepared", "1", "--dump-rc", "124"))
            assert rc == h.DRV.EXIT_NOTHING
        order, led1, (rc43, r43), (rc44, r44) = _rule4(h, run1, net, states, 17, cfg1["ledger_path"], cfg1["passes_path"])
        assert rc43 == 0 and r43["certified"] == n and rc44 == 0 and r44["holds"] == n
        first_total = led1.session_total()
        assert first_total == s1["evaluated_total"] + led1.used(K.U_F64) + 5120 + 3 * n
        rc, S1 = h.SUM.summarize(run1, _args(h, run1, "summarize"))
        assert rc == 14 and S1["certified_failing_sets"] == 0 and any(x.startswith("R4.2 is not decided") for x in S1["incomplete"])
        sen = dict((x["id"], x) for x in S1["readings"]["sentences"])
        assert "could not run (the dump ended with exit code 124" in sen["S5.10"]["text"] and sen["S5.04"]["applies"]

        # ---- what travels to the later run (kaggle/PASOS_KAGGLE_S6.md) ---------------------------------------------
        prior = os.path.join(run2, K.PRIOR_DIR_NAME)
        os.makedirs(prior)
        sd1, nd1, tag = K.search_dir(run1), K.nvidia_dir(run1), K.search_tag()
        carried = ((cfg1["ledger_path"], K.LEDGER_NAME),
                   (os.path.join(sd1, tag + "_checkpoint.npz"), tag + "_checkpoint.npz"),
                   (os.path.join(run1, h.R6.RULE4_DIR, h.R6.R43_CKPT), h.R6.R43_CKPT),
                   (os.path.join(run1, h.R6.RULE4_DIR, h.R6.R44_CKPT), h.R6.R44_CKPT),
                   (os.path.join(nd1, "nvidia_plan.json"), "r42_nvidia_plan.json"),
                   (os.path.join(nd1, "r42_outcome.json"), "r42_outcome.json"),
                   (os.path.join(sd1, tag + "_hits_for_nvidia.json"), "r42_hits_for_nvidia.json"))
        for src, name in carried:
            shutil.copyfile(src, os.path.join(prior, name))
        assert set(name for _s, name in carried[4:]) <= set(h.DRV.EARLIER_R42_FILES)
        later = ["--prior-dir", prior, "--earlier-runs", "1"]

        # ---- the later run: nothing is screened, the stored candidates are read --------------------------------------
        cfg2 = _toy_cfg(h, run2, states, d=17, prior_dir=prior, earlier_runs=1, no_screen=True, require_port_check=True, **small)
        scr = _NumpyScreen(h, net)
        code, s2 = _toy_search(h, net, scr, cfg2, states)
        assert code == h.S6.EXIT_HITS and s2["resume"] == "read only" and scr.calls == 0 and s2["start_plan"]["travelled"]
        assert s2["list"] == s1["list"] and s2["evaluated_in_this_run"] == 0 and s2["evaluated_total"] == s1["evaluated_total"]
        assert h.read_json(os.path.join(K.search_dir(run2), tag + "_hits.json"))["hits"] == \
            h.read_json(os.path.join(sd1, tag + "_hits.json"))["hits"]
        led2 = h.read_json(cfg2["ledger_path"])
        assert led2["by_use"] == {} and led2["prior_evaluations"] == K.PRIOR_S6 + first_total
        assert led2["records"]["r42_first"]["rows"] == 5120 and led2["records"]["r42_outcome_first"]["outcome"] == K.R42_NOT_DECIDED
        ndir = K.nvidia_dir(run2)
        plan_path = os.path.join(ndir, "nvidia_plan.json")
        with _driver_on_a_toy_folder(h, net):
            # the mode 'no-screen': R4.2 belongs to the earlier run and is not run again
            rc = h.DRV.cmd_nvidia_rows(_args(h, run2, "nvidia-rows", "--mode", "no-screen", *later))
            p = h.read_json(plan_path)
            assert rc == h.DRV.EXIT_EARLIER_RUN == 9 and p["run"] is False and p["earlier_run"] is True
            assert sorted(p["earlier_files"]) == ["r42_hits_for_nvidia.json", "r42_nvidia_plan.json", "r42_outcome.json"]
            assert sorted(os.listdir(os.path.join(ndir, h.DRV.EARLIER_R42_DIR))) == ["hits_for_nvidia.json", "nvidia_plan.json",
                                                                                   "r42_outcome.json"]
            assert h.DRV.cmd_nvidia_reserve(_args(h, run2, "nvidia-reserve", "--mode", "no-screen", *later)) == h.DRV.EXIT_USAGE
            rc, S = h.SUM.summarize(run2, _args(h, run2, "summarize", "--mode", "no-screen"))
            assert S["r42"]["files_from"].startswith("an earlier run") and S["r42"]["outcome"]["outcome"] == K.R42_NOT_DECIDED
            assert rc == 14 and h.read_json(cfg2["ledger_path"])["by_use"] == {}
            # nothing of rule 4 has started in this run yet: it is not yet recorded as the one further run
            assert K.FURTHER_RUN_KEY not in h.read_json(cfg2["ledger_path"])["records"]
            # the mode 'repeat-r42'
            rep = ["--mode", "repeat-r42"] + later
            assert h.DRV.cmd_nvidia_rows(_args(h, run2, "nvidia-rows", *rep)) == 0
            p = h.read_json(plan_path)
            assert p["run"] is True and p["repeat_r42"] is True and p["ledger_reserved"] == 0
            assert p["list_digest"] == led2["records"]["r42_first"]["list_digest"]         # the whole list of the first run
            before = _read(cfg2["ledger_path"])
            changed = dict(h.DRV.code_sha256(), **{"confirm_hits.py": "0" * 64})
            with _patched(h.DRV, "code_sha256", lambda: changed):                          # confirm_hits.py is not the first run's
                assert h.DRV.cmd_nvidia_reserve(_args(h, run2, "nvidia-reserve", *rep)) == h.DRV.EXIT_USAGE
            assert _read(cfg2["ledger_path"]) == before
            assert h.DRV.cmd_nvidia_reserve(_args(h, run2, "nvidia-reserve", *rep)) == 0
            led2 = h.read_json(cfg2["ledger_path"])
            rec = led2["records"]["repeat_r42"]
            assert led2["by_use"] == {K.U_NVIDIA_REPEAT: 5120} and rec["rows"] == 5120 and rec["session_total_before"] == first_total
            assert (rec["from_what_was_unused_of_the_planned_total"], rec["from_reserve_1"], rec["from_reserve_2"]) == (5120, 0, 0)
            # in the same write as its rows: this run is recorded as THE one further run of the session
            assert led2["records"][K.FURTHER_RUN_KEY]["mode"] == "repeat-r42"
            assert led2["records"][K.FURTHER_RUN_KEY]["step"] == "nvidia-reserve" and led2["writes"] == 1
            assert h.DRV.cmd_nvidia_reserve(_args(h, run2, "nvidia-reserve", *rep)) == 0   # already reserved: not twice
            assert h.read_json(cfg2["ledger_path"])["by_use"] == {K.U_NVIDIA_REPEAT: 5120}
            _made_up_r42(h, run2, h.R6.load_list(run2)[0])
            rc = h.DRV.cmd_nvidia_outcome(_args(h, run2, "nvidia-outcome", "--prepared", "1", "--dump-rc", "0",
                                                "--confirm-rc", "30", *rep))
            oc = h.read_json(os.path.join(ndir, "r42_outcome.json"))
            assert rc == 0 and oc["outcome"] == K.R42_RAN and oc["repeat_r42"] is True and oc["reserved_under"] == K.U_NVIDIA_REPEAT
            recs = h.read_json(cfg2["ledger_path"])["records"]
            assert recs["r42_outcome_repeat"]["outcome"] == K.R42_RAN and recs["r42_outcome_first"]["outcome"] == K.R42_NOT_DECIDED
            # there is no third run of R4.2: even with its plan reset, the ledger's record refuses it
            p = h.read_json(plan_path)
            K.write_json_strict(plan_path, dict(p, ledger_reserved=0, reserved_for_sha256=None))
            assert h.DRV.cmd_nvidia_reserve(_args(h, run2, "nvidia-reserve", *rep)) == h.DRV.EXIT_USAGE
            assert h.read_json(cfg2["ledger_path"])["by_use"] == {K.U_NVIDIA_REPEAT: 5120}
            K.write_json_strict(plan_path, p)
        # ---- R4.3 and R4.4 of the later run adopt the earlier checkpoints: nothing is made or counted again -----------
        order2, led, (rc43, r43b), (rc44, r44b) = _rule4(h, run2, net, states, 17, cfg2["ledger_path"], cfg2["passes_path"],
                                                         prior_dir=prior)
        assert [K.hit_id(17, x) for x in order2] == [K.hit_id(17, x) for x in order]
        assert rc43 == 0 and r43b["certified"] == n and r43b["adopted_from_an_earlier_run"] and r43b["certificates_made_again"] == 0
        assert rc44 == 0 and r44b["holds"] == n and r44b["adopted_from_an_earlier_run"]
        assert h.read_json(cfg2["ledger_path"])["by_use"] == {K.U_NVIDIA_REPEAT: 5120}
        rc, S2 = h.SUM.summarize(run2, _args(h, run2, "summarize", "--mode", "repeat-r42", "--declared", "1"))
        assert rc == 21 and S2["mode"] == "repeat-r42" and S2["certified_failing_sets"] == n and S2["r42"]["files_from"] == "this run"
        t = S2["ledger_table"]
        assert t["repeat_r42_passes"] == 5120 and t["ordinary_passes"] == first_total == t["counted_in_earlier_runs"]
        assert t["counted_by_the_session"] == first_total + 5120 and t["counted_in_this_run"] == 5120
        assert t["reserve_1_used"] == 0 and t["reserve_2_touched"] is False and t["rows"][-1]["this_run"] == 5120

        # ---- there is no third run (plan section 4, third text; reports/36, m11) ---------------------------------------
        # the ledger of the later run travels to a run after it: step 00 refuses that run, whatever its mode
        led_2 = h.read_json(cfg2["ledger_path"])
        assert led_2["records"][K.FURTHER_RUN_KEY]["mode"] == "repeat-r42" and L.ledger_runs_counted(led_2) == 2
        assert h.DRV._no_third_run(None) is None and h.DRV._no_third_run({"records": {"r42_first": {"rows": 1}}}) is None
        _raises(K.Refused, lambda: h.DRV._no_third_run({"records": led_2["records"]}), "no third run")
        prior3 = os.path.join(run3, K.PRIOR_DIR_NAME)
        os.makedirs(prior3)
        shutil.copyfile(cfg2["ledger_path"], os.path.join(prior3, K.LEDGER_NAME))
        plan_file, rules_file = os.path.join(ROOT, K.PLAN_NAME), os.path.join(ROOT, "REGLAS_DE_PARADA.md")
        with _driver_on_a_toy_folder(h, net):
            for mode in K.MODES:
                third = _args(h, run3, "check-inputs", "--plan", plan_file, "--rules", rules_file, "--inputs-dir",
                              _inputs_dir(), "--mode", mode, "--prior-dir", prior3, "--earlier-runs", "2")
                _raises(K.Refused, lambda: h.DRV.cmd_check_inputs(third), "no third run")
        assert not os.path.isfile(os.path.join(run3, "inputs_check.json"))       # refused: step 00 wrote no report
    finally:
        shutil.rmtree(run1, ignore_errors=True)
        shutil.rmtree(run2, ignore_errors=True)
        shutil.rmtree(run3, ignore_errors=True)


def test_toy_the_input_check_of_step_00():
    """Plan section 0: step 00 of the run script (src/session6.py check-inputs) -- the plan's SHA-256, the five pinned
    inputs and what they say, part A's module, the prior of rule 3 -- and its refusals, before anything runs."""
    h = H()
    out, out2 = _tmp(), _tmp()
    try:
        idir = _inputs_dir()
        plan, rules = os.path.join(ROOT, K.PLAN_NAME), os.path.join(ROOT, "REGLAS_DE_PARADA.md")
        base = ["--plan", plan, "--rules", rules, "--inputs-dir", idir]
        assert h.ST.check_inputs(idir) == dict(K.INPUT_FILES)
        said = h.ST.read_inputs(idir)
        assert said["session1"] == {"rule1": "PASS", "margin": K.MARGIN_FAST} and said["ledger_5b"]["total"] == 445792
        for b in XZ:
            assert said["paths"][b]["mechanisms"] == list(K.PATH1[b]) and len(said["paths"][b]["edges"]) == 17
            assert said["d17"][b]["circuit_sha256"] == K.CIRCUITS_D17[b] and said["d17"][b]["w_min"] == K.PATH1_WEIGHT[b]
        assert h.DRV.cmd_check_inputs(_args(h, out, "check-inputs", *base)) == 0
        rep = _strict_json(os.path.join(out, "inputs_check.json"))
        assert rep["plan_sha256"] == K.PLAN6_SHA256 == rep["plan_sha256_pinned"] and rep["mode"] == "session"
        assert rep["prior_of_rule3"] == 445792 and rep["planned_total"] == 50916 and rep["inputs_sha256"] == dict(K.INPUT_FILES)
        assert rep["ledger"]["weights_sha256"] == K.FAST_SHA256 and rep["ledger"]["evaluations_started"] == 0
        assert rep["ledger"]["left_for_the_search"] == 45028 and rep["ledger"]["table"] == K.LEDGER_TABLE
        assert rep["radius_module"]["file"] == "s5a_radius.py" and len(rep["radius_module"]["sha256"]) == 64
        assert sorted(rep["code_sha256_for_r42"]) == ["confirm_hits.py", "my_copy", "reference_dump.py"]
        assert all(rep["code_sha256_for_r42"]["my_copy"].values()) and rep["versions"]["numpy"]
        # refusals
        bad_plan = os.path.join(out2, K.PLAN_NAME)
        with open(bad_plan, "w", encoding="utf-8") as f:
            f.write(_read(plan) + "\n")
        a = _args(h, out2, "check-inputs", "--plan", bad_plan, "--rules", rules, "--inputs-dir", idir)
        _raises(K.Refused, lambda: h.DRV.cmd_check_inputs(a), "the code pins")
        assert h.DRV.main(["check-inputs", "--out", out2, "--plan", bad_plan, "--rules", rules, "--inputs-dir", idir]) == 2
        bad_in = os.path.join(out2, "inputs")
        shutil.copytree(idir, bad_in)
        victim = os.path.join(bad_in, K.PATH_FILES["Z"])
        with open(victim, "a", encoding="utf-8") as f:
            f.write(" ")
        a = _args(h, out2, "check-inputs", "--plan", plan, "--rules", rules, "--inputs-dir", bad_in)
        _raises(h.C.InputError, lambda: h.DRV.cmd_check_inputs(a), K.PATH_FILES["Z"], "SHA-256")
        os.remove(victim)
        _raises(h.C.InputError, lambda: h.DRV.cmd_check_inputs(a), "is missing")
        _raises(K.Refused, lambda: h.DRV.cmd_check_inputs(_args(h, out2, "check-inputs", "--earlier-runs", "1", *base)), "absent")
        for mode in ("no-screen", "repeat-r42"):
            _raises(K.Refused, lambda: h.DRV.cmd_check_inputs(_args(h, out2, "check-inputs", "--mode", mode, *base)), "LATER run")
        _raises(K.Refused, lambda: h.DRV.cmd_check_inputs(_args(h, out2, "check-inputs", "--mode", "again", *base)), "--mode")
        assert h.DRV.main(["plan-pin"]) == 0 and h.DRV.main(["declaration", "--file", os.path.join(ROOT, K.DECLARATION_NAME)]) == 0
        assert h.DRV.main(["declaration", "--file", os.path.join(out2, "nothing.txt")]) == 2
        # the search's own reading of the inputs: weights that are not the Fast model's are refused with the pins on
        cfg = h.S6.make_config(out=K.search_dir(out2), ledger_path=os.path.join(out2, "l.json"),
                               passes_path=os.path.join(out2, "p.json"), inputs_dir=idir)
        _raises(h.C.InputError, lambda: h.ST.load_inputs(cfg, "other weights"), "the Fast model only")
        got = h.ST.load_inputs(cfg, K.FAST_SHA256)
        assert got["input_sha256"] == dict(K.INPUT_FILES)
        assert cfg["extra"]["stored_path_edges"] == dict((b, said["paths"][b]["edges"]) for b in XZ)
        _raises(h.C.InputError, lambda: h.ST.load_inputs(dict(cfg, inputs_dir=None), K.FAST_SHA256), "no inputs")
        net = _firing_net(h)                                       # a search with the pins on refuses a made-up network
        code, s = h.ST.run_search6(net, _NumpyScreen(h, net), cfg, world=None)
        assert code == h.S6.EXIT_USAGE and "the Fast model only" in s["error"] and not os.path.isfile(cfg["ledger_path"])
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out2, ignore_errors=True)


def test_toy_the_names_shared_between_the_modules():
    """What one module writes and another reads by name; the files the fingerprint of a resumed search covers (plan
    section 7 a: the files that produce and evaluate candidates, and no other); the old ledger class opens the file."""
    import inspect
    h = H()
    from _util import code_fingerprint
    assert h.DRV.EARLIER_R42_DIR == h.SUM.EARLIER_R42_DIR == "earlier_run"
    assert sorted(h.DRV.EARLIER_R42_FILES.values()) == ["MANIFEST.json", "confirm_summary.json", "hits_for_nvidia.json",
                                                         "nvidia_plan.json", "r42_outcome.json"]
    assert all(k.startswith("r42_") and k.endswith(".json") for k in h.DRV.EARLIER_R42_FILES)
    assert (h.DRV.NVIDIA_PLAN_FILE, h.DRV.R42_OUTCOME_FILE) == ("nvidia_plan.json", "r42_outcome.json")
    assert os.path.basename(h.DRV.port_check_path("o")) == h.SUM.PORT_CHECK_FILE % (17,) == "port_check_d17.json"
    assert h.R6.RULE4_DIR == h.SUM.RULE4_DIR == "rule4" and (h.R6.R43_FILE, h.R6.R44_FILE) == ("r43_results.json", "r44_results.json")
    assert (h.R6.R43_CKPT, h.R6.R44_CKPT) == ("r43_checkpoint.json", "r44_checkpoint.json")    # s6_ledger.read_prior names them
    assert h.S6.tag_of(17) == K.search_tag() and h.S6.search_dir("o", 17) == K.search_dir("o")
    assert tuple(h.S6.FAM_NAME[i] for i in range(5)) == K.FAMILIES and K.hit_id(17, {"basis": "X", "record": 5}) == "d17:X:5"
    assert (h.S6.EXIT_OK, h.S6.EXIT_USAGE, h.S6.EXIT_RULE2, h.S6.EXIT_DEFECT, h.S6.EXIT_NOT_FINISHED, h.S6.EXIT_HITS,
            h.S6.EXIT_SCREEN_DISAGREES) == (0, 2, 4, 5, 6, 8, 15) == (
        h.DRV.EXIT_OK, h.DRV.EXIT_USAGE, h.DRV.EXIT_RULE2, h.DRV.EXIT_DEFECT, h.DRV.EXIT_NOT_FINISHED, h.DRV.EXIT_HITS,
        h.DRV.EXIT_SCREEN)
    assert (h.DRV.EXIT_NOTHING, h.DRV.EXIT_NO_ROOM, h.DRV.EXIT_EARLIER_RUN, h.DRV.EXIT_HARD) == (3, 7, 9, 11)
    assert h.DRV.MY_COPY_FILES == ("_util.py", "st_reader.py", "circuit.py", "encode.py", "model.py", "pipeline.py")
    assert h.DRV.code_sha256()["my_copy"] and all(h.DRV.code_sha256()["my_copy"].values())
    src = inspect.getsource(h.DRV._open_ledger)
    assert "K.FAST_SHA256" in src and "K.LEDGER_TABLE" in src and "int(args.earlier_runs)" in src
    # the fingerprint of the search: my copy's numerical sources, the modules of sessions 2, 4 and 5 that evaluate a
    # candidate, s6_families.py and search6.py -- not the port check, the reports, the ledger, rule 4 or the summary
    extra = ("search_multi.py", "search4.py", "search5.py", "screen_torch.py", "s5b_core.py", "s6_families.py", "search6.py")
    assert h.S6.code_fp6() == code_fingerprint(extra=extra)
    body = inspect.getsource(h.S6.code_fp6)
    for name in ("s6_search_step", "s6_ledger", "s6_rule4", "s6_summary", "session6", "s6_core"):
        assert name + ".py" not in body
    assert h.R6.code_fp_r43() != h.S6.code_fp6() != h.R6.code_fp_r44()
    # the plan's configuration is valid and is the plan; what it refuses
    paths = dict(out="o", ledger_path="l", passes_path="p")
    cfg = h.S6.make_config(**paths)
    assert h.S6.validate_config(cfg) and h.S6.differences_from_plan(cfg) == [] and cfg["tag"] == "s6_fast_d17"
    assert cfg["path1"] == dict((b, list(K.PATH1[b])) for b in XZ) and cfg["batch"] == 256 and cfg["no_screen"] is False
    assert cfg["families"] == list(PLAN_ORDER) and tuple(h.S6.FAM_NAME[i] for i in range(5)) == PLAN_ORDER
    assert [h.S6.family_budget(cfg, f, 17) for f in PLAN_ORDER] == [400, 300, 300, 6188, 12376]
    assert h.DRV._no_third_run({"records": {}}) is None and K.FURTHER_RUN_KEY == "further_run"
    _raises(KeyError, lambda: h.S6.make_config(no_such_key=1))
    for bad in (dict(bases=["X", "X"]), dict(sizes=dict(K.FAM_SIZE, R7=6)), dict(batch=0), dict(d=16),
                dict(families=["R7", "A8"]), dict(kinds=dict(K.FAM_KIND, A5="some")), dict(out=None)):
        _raises(ValueError, lambda: h.S6.validate_config(h.S6.make_config(**dict(paths, **bad))))
    # search_multi.Ledger (sessions 2 to 5) opens a ledger file of session 6 and reads the same count
    out = _tmp()
    try:
        led = L.Ledger6(os.path.join(out, "l.json"), "w", K.PRIOR_S6)
        led.count(K.U_SCREEN, 256)
        led.count(K.U_F64, 7)
        old = h.sm.Ledger(led.path, "w", K.RULE3_CAP, K.PRIOR_S6)
        assert old.started == 263 and old.allowance() == K.RULE3_CAP - K.PRIOR_S6 - 263
        _raises(RuntimeError, lambda: h.sm.Ledger(led.path, "other weights", K.RULE3_CAP, K.PRIOR_S6))
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ----------------------------------------------------------------------------
# REAL tests: the real stim, pymatching and torch (Kaggle); a seeded random network, never the released weights
# ----------------------------------------------------------------------------

_REAL17 = {}


def _random_fast_like_net(h, shapes=(4, 128, 128, 128, 4), seed=20261122, first_std=0.8, gain=1.8, bias=-0.6):
    """A seeded RANDOM network with the architecture of the Fast model (convolutions 3x3x3, channels `shapes`),
    weights representable in fp16, as tests/test_session5b.py builds it.  It is NOT my copy of the Fast network:
    nothing it computes is a pass of rule 3.  The first layer reads the two syndrome channels only and the hidden
    biases are 0, so the zero syndrome gives the output bias (< 0) in every voxel: stop rule 2 holds by construction."""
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
    net.sha256 = TOY_SHA % ("random-of-the-fast-architecture-%s-%d" % ("x".join(str(s) for s in shapes), int(seed)),)
    assert net.is_fp16_exact() and len(net.layers) == n and net.receptive_field == 1 + 2 * n
    return net


def _made_up_list(h, cfg, per_basis, family, bases=XZ):
    """Stored candidates presented as the hits of the list, written as the search writes its list file (the
    certificates work on any set of faults; their verdicts are not asserted).  Returns {basis: [hits]}."""
    per = dict((b, []) for b in XZ)
    for b in bases:
        rows, arr = _store_rows(h, cfg, b)
        for r in [r for r in range(len(rows)) if rows[r][0] == family][:int(per_basis)]:
            per[b].append({"distance": int(cfg["d"]), "basis": b, "record": int(r), "family": rows[r][0],
                           "members": list(rows[r][1]), "n_faults": len(rows[r][1]),
                           "symptom_weight": int(arr[b + "_sym_w"][r]), "obs": int(arr[b + "_obs"][r]),
                           "pre_L": int(arr[b + "_pre_L"][r]), "residual_weight": int(arr[b + "_res_w"][r]),
                           "margin_f64": float(arr[b + "_margin"][r]), "per_p": {}})
    order = K.alternating_order(per, int(cfg["order_chunk"]))
    K.write_json_strict(os.path.join(cfg["out"], cfg["tag"] + "_list.json"),
                        {"distance": int(cfg["d"]), "limit": int(cfg["list_limit"]), "chunk": int(cfg["order_chunk"]),
                         "per_basis": per, "order": [K.hit_id(cfg["d"], x) for x in order],
                         "hits_beyond_the_list": {"X": 0, "Z": 0}, "made_up_by_the_self_checks": True})
    return per


def test_real_the_fast_weight_file_its_structure_only():
    """The released Fast weight file, when the run script gives it: its SHA-256 and its structure.  NO forward pass
    (plan section 6: the first pass of the real network is the counted port check)."""
    h = _need_real()
    path = os.environ.get("IDEA_A_FAST_WEIGHTS")
    if not (path and os.path.isfile(path)):
        print("INFO the real Fast weight file is not given (IDEA_A_FAST_WEIGHTS): its structure is checked in step 00")
        return
    real = h.model.load_net(path, require_release_shape=True, expect_sha256=K.FAST_SHA256)
    assert len(real.layers) == 4 and real.receptive_field == 9 and real.sha256 == K.FAST_SHA256
    assert (real.in_channels, real.out_channels) == (4, 4) and all(l.W.shape[2:] == (3, 3, 3) for l in real.layers)
    print("INFO the real Fast weight file: 4 convolutions, channels %r, receptive field 9, SHA-256 as pinned; no forward "
          "pass was made" % (tuple([real.layers[0].in_ch] + [l.out_ch for l in real.layers]),))


def test_real_a_search_and_rule_4_on_real_circuits_at_d9_with_a_random_network():
    """The same code on real circuits, mechanisms and matchers (Stim, PyMatching) and the real 32-bit port (PyTorch),
    at d = T = 9 with a small seeded random network: World6.build, path 1 with and without a stored list (a reversed
    stored list is a defect before any pass), the port check, the search with its checks after the families (the
    real two-path check by fault injection), the stored candidates against the plan written again, the records
    against my copy; then R4.3 and R4.4 with the real states and oracles of rule 4 on a made-up list.  What a step
    decides on a random network is not asserted."""
    h = _need_real()
    np = h.np
    import screen_torch
    net = _random_fast_like_net(h, shapes=(4, 24, 24, 4), seed=20261123)
    out, out2 = _tmp(), _tmp()
    try:
        small = dict(SMALL, sample_n={"A7": 40, "A8": 30}, r7_max=30, list_limit=3)
        paths = lambda o: dict(d=9, T=9, out=K.search_dir(o, 9), ledger_path=os.path.join(o, K.LEDGER_NAME),
                               passes_path=os.path.join(o, K.PASSES_NAME),
                               port_check_path=os.path.join(o, "port_check_d9.json"), check_pins=False, start_id="selfcheck")
        cfg0 = h.S6.make_config(**dict(small, path1={}, path1_weight={}, **paths(out)))
        world = h.S6.World6(cfg0).build()
        path1 = dict((b, [int(m) for m in world.path1[b]]) for b in XZ)
        for b in XZ:
            info = world.path_info[b]
            assert info["is_a_logical_operator"] and len(path1[b]) >= 9 and len(set(path1[b])) == len(path1[b])
            assert info["comparison"].startswith("no stored list") and world.states[b].ndet == 9 * 80
        weight = dict((b, float(world.path_info[b]["weight"])) for b in XZ)
        cfg = h.S6.make_config(**dict(small, path1=path1, path1_weight=weight, **paths(out)))
        world = h.S6.World6(cfg).build()                         # computed again, compared with the stored list
        assert all(world.path_info[b]["comparison"] == "equal" for b in XZ)
        # a stored list in the reverse order: a defect, exit code 5 of the step, nothing counted
        rev = h.S6.make_config(**dict(small, path1=dict(path1, Z=path1["Z"][::-1]), path1_weight=weight, **paths(out2)))
        scr = screen_torch.TorchScreen(net, device="cpu")
        code, s = h.ST.run_search6(net, scr, rev)
        assert code == h.S6.EXIT_DEFECT and "reverse order" in s["error"] and scr.shots == 0
        assert h.read_json(rev["ledger_path"])["by_use"] == {}
        assert os.path.isfile(os.path.join(rev["out"], rev["tag"] + "_DEFECT.json"))
        # the port check of this start, then the search
        led, _info = h.ST.open_ledger(cfg, net.sha256)
        fp_data, _fp_code, _both = h.S6.fingerprints(cfg, net.sha256, world, getattr(scr, "dtype_name", None))
        size = h.ST.port_check_size(cfg)
        rep = h.ST.port_check6(net, scr, led, world, cfg, fp_data=fp_data, out_path=cfg["port_check_path"])
        assert rep["passed"] is True, rep["bases"]
        assert led.used(K.U_PC_SCREEN) == 2 * size == led.used(K.U_PC_F64)
        code, s = h.ST.run_search6(net, scr, cfg, world=world)
        assert code in (h.S6.EXIT_OK, h.S6.EXIT_HITS), (code, s.get("error"))
        assert s["finished"] and s["all_families_ended"] and s["rule2_violated"] is False and s["resume"] == "fresh"
        use = h.read_json(cfg["ledger_path"])["by_use"]
        assert use[K.U_SCREEN] == s["evaluated_total"] and use[K.U_PC_SCREEN] == 2 * size
        ree_total = 0
        for b in XZ:
            st = world.states[b]
            rows, arr = _store_rows(h, cfg, b)
            obs, base, fin = arr[b + "_obs"], arr[b + "_base"], arr[b + "_fin"]
            ree = (arr[b + "_flags"] & h.S6.FLAG_REEVALUATED) > 0
            ree_total += int(ree.sum())
            hit = ((fin != obs[:, None]) & (base == obs[:, None])).any(axis=1) & ree
            hits = set(rows[r][1] for r in np.flatnonzero(hit))
            want, skipped = _ref_candidates(path1[b], cfg, b, _drawn(cfg, b, len(path1[b])), lambda m: tuple(m) in hits)
            assert rows == want, "the stored candidates of basis %s are not those the plan prescribes" % (b,)
            assert s["families"]["R7"][b]["stats"]["duplicates_skipped"] == skipped
            assert s["bases"][b]["hits_any_p"] == len(hits)
            chk = s["checks"][b]
            assert chk["plan_checks"]["passed"] is True and chk["two_paths"]["passed"] is True      # by fault injection
            light = h.R.LightState(9, 9, b)
            assert light.circuit_sha256 == st.circuit_sha256 and light.n_mech == st.n_mech
            for r in list(np.flatnonzero(ree))[:6]:
                ev = h.R.my_copy_one(net, light, rows[r][1])
                assert int(ev["obs"][0]) == int(obs[r]) and int(ev["pre_L"][0]) == int(arr[b + "_pre_L"][r])
                assert int(ev["residual"][0].sum()) == int(arr[b + "_res_w"][r])
                assert [int(ev["per_p"][q]["fin"][0]) for q in K.PS_KEYS] == [int(v) for v in fin[r]]
                assert [int(ev["per_p"][q]["base"][0]) for q in K.PS_KEYS] == [int(v) for v in base[r]]
        assert use.get(K.U_F64, 0) == ree_total
        print("INFO d = 9, random network: %d candidates, %d re-evaluated, %d hits, PyMatching alone fails on %d; R7: %s"
              % (s["evaluated_total"], ree_total, s["hits_total"], s["pm_fail_total"],
                 json.dumps(dict((b, s["families"]["R7"][b]["evaluated"]) for b in XZ), sort_keys=True)))
        for name in ("_summary.json", "_hits.json", "_list.json", "_pm_fail.json", "_samples.json", "_path1.json"):
            _strict_json(os.path.join(cfg["out"], cfg["tag"] + name))
        # rule 4 on a made-up list of two stored candidates per basis, with the real states and oracles
        per = _made_up_list(h, cfg, 2, "A7")
        lists, order, search = h.R6.load_list(out, d=9)
        assert len(order) == 4 and lists == per
        h.ci.register("s6_selfcheck_d9", net)
        led, _info = L.open_ledger(cfg["ledger_path"], net.sha256, table=cfg["ledger_table"])
        passes = h.S4.PassCounter(cfg["passes_path"])
        rc43, r43 = h.R6.run_r43(out, net, order, search, led, passes, d=9, budget_min=5.0, model_key="s6_selfcheck_d9")
        assert rc43 == 0 and r43["step_ended"] and r43["n_hits"] == 4 and [e["id"] for e in r43["items"]] == [K.hit_id(9, x) for x in order]
        started = len(r43["started"])
        assert led.used(K.U_REEVAL) == started and started <= led.used(K.U_R43) <= 2 * started
        rc44, r44 = h.R6.run_r44(out, order, search, led, passes, 20, d=9, net_loader=lambda: net)
        assert rc44 == 0 and r44["step_ended"] and r44["n_hit_p"] == 8
        assert led.used(K.U_REEVAL) + led.used(K.U_REEVAL_AGAIN) <= 4 + started
        for hid, per_p in r44["items"].items():
            for q, v in per_p.items():
                assert (v.get("a2") is not None) == bool(v.get("decided")), (hid, q, v.get("reason"))
        for name in (h.R6.R43_FILE, h.R6.R44_FILE):
            _strict_json(os.path.join(out, h.R6.RULE4_DIR, name))
        rc, S = h.SUM.summarize(out, _args(h, out, "summarize"), d=9)
        assert rc == 14 and S["hits_on_the_list"] == 4 and S["certified_failing_sets"] == 0     # R4.2 never ran here
        _strict_json(os.path.join(out, h.SUM.SUMMARY_JSON))
        print("INFO d = 9, random network, rule 4 on a made-up list: R4.3 certified %d, failed %d, not decided %d (library "
              "%s); R4.4 holds %d, does not hold %d, not decided %d; the matcher's guarantee: %s"
              % (r43["certified"], r43["failed"], r43["not_decided"], (r43["backend"] or {}).get("name"), r44["holds"],
                 r44["does_not_hold"], r44["not_decided"], json.dumps(r44["a2"]["verdicts"], sort_keys=True)))
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out2, ignore_errors=True)


def _world17(h):
    """The circuits, mechanisms and matchers at d' = 17 with the pins of plan section 0 and path 1 (built once)."""
    if "world" not in _REAL17:
        out = _tmp()
        try:
            cfg = h.S6.make_config(out=K.search_dir(out), ledger_path=os.path.join(out, K.LEDGER_NAME),
                                   passes_path=os.path.join(out, K.PASSES_NAME))
            t0 = time.time()
            _REAL17["world"] = h.S6.World6(cfg).build()
            _REAL17["seconds"] = time.time() - t0
        finally:
            shutil.rmtree(out, ignore_errors=True)
    return _REAL17["world"]


def test_real_d17_the_pins_and_path_1_without_any_pass_of_a_network():
    """Plan sections 0 and 1 at d' = 17, with no network at all: the four circuits have the SHA-256 that session 5,
    part B, recorded and the models their numbers of mechanisms; path 1 of each basis, computed again with no
    randomised run, is the stored list in the stored order with the stored weight; the inputs of the port check are
    the plan's 100 per basis; every subset of five to eight mechanisms of path 1 has at most 16 detection events."""
    h = _need_real()
    np = h.np
    world = _world17(h)
    cfg = world.cfg
    assert h.S6.differences_from_plan(cfg) == [] and cfg["check_pins"] is True
    for b in XZ:
        st = world.states[b]
        assert st.circuit_sha256 == K.CIRCUITS_D17[b] and st.n_mech == K.N_MECH_D17[b] and st.ndet == K.N_DET_D17
        assert tuple(world.path1[b]) == K.PATH1[b] and world.path_info[b]["comparison"] == "equal"
        assert abs(world.path_info[b]["weight"] - K.PATH1_WEIGHT[b]) <= K.PATH_WEIGHT_REL_TOL * K.PATH1_WEIGHT[b]
        dets, kinds = h.ST.port_check_inputs6(st, world.path1[b], cfg, b)
        assert dets.shape == (100, K.N_DET_D17) and not dets[-1].any() and kinds[-1] == "zero syndrome"
        assert kinds[:60] == ["shot p=0.006"] * 30 + ["shot p=0.003"] * 30
        assert kinds[60:80] == ["path subset of %d" % (k,) for k in (5, 6, 7, 8) for _ in range(5)]
        assert all(re.match(r"random set of [5-8]$", k) for k in kinds[80:99])
        rnd = random.Random(17 + XZ.index(b))
        sets = [tuple(sorted(rnd.sample(list(K.PATH1[b]), k))) for k in (5, 6, 7, 8) for _ in range(40)]
        dd, _oo = h.S4.dets_obs4(st, sets, 8)
        w = dd.sum(axis=1)
        assert int(w.min()) >= 1 and int(w.max()) <= 16, "a subset of path 1 has %d detection events" % (int(w.max()),)
    print("INFO d' = 17: the pins hold and path 1 is the stored list in the stored order in both bases; states and path "
          "1 built in %.0f s; no pass of any network was made" % (_REAL17["seconds"],))


def test_real_d17_a_few_batches_of_the_search_and_rule_4_on_one_set_with_a_random_network():
    """At d' = 17, on a seeded random network with the Fast model's architecture (4 convolutions, 128 channels): a
    few batches of the search (the real screen, my copy in double precision, PyMatching, the store, the checkpoint,
    the checks after the families), a resumed start, and one stored candidate taken through R4.3 and R4.4 with the
    states and oracles of rule 4 at d' = 17.  This is the first time these steps run at d' = 17 on anything but the
    weights: sizes, memory and time are what is looked at; nothing a step decides is asserted."""
    h = _need_real()
    np = h.np
    import screen_torch
    world = _world17(h)
    net = _random_fast_like_net(h)
    out = _tmp()
    try:
        cfg = h.S6.make_config(out=K.search_dir(out), ledger_path=os.path.join(out, K.LEDGER_NAME),
                               passes_path=os.path.join(out, K.PASSES_NAME),
                               port_check_path=os.path.join(out, "port_check_d17.json"), check_pins=False,
                               require_port_check=False, batch=8, f64_reserve=8, two_path_sample=6, list_limit=1,
                               stop_after=16)
        scr = screen_torch.TorchScreen(net, device="auto")
        t0 = time.time()
        code, s = h.ST.run_search6(net, scr, cfg, world=world)
        t_first = time.time() - t0
        assert code in (h.S6.EXIT_NOT_FINISHED, h.S6.EXIT_HITS), (code, s.get("error"))
        assert s["evaluated_total"] == 16 and s["rule2_violated"] is False and str(s["stop_reason"]).startswith("debug stop")
        assert all(s["path1"][b]["comparison"] == "equal" for b in XZ)
        rows, arr = _store_rows(h, cfg, "X")
        # the first family of the plan's order is the sample A7 of basis X: its first candidates are the subsets of
        # seven with the first indices drawn (seed 20266003), in the order drawn
        drawn7 = _drawn(cfg, "X", 17)["A7"]
        ref7 = _lex_positions(17, 7)
        assert len(drawn7) == 400 and len(ref7) == 19448
        first = [("A7", tuple(sorted(K.PATH1["X"][q] for q in ref7[i])), i, j, -1, -1) for j, i in enumerate(drawn7[:24])]
        assert rows == first[:16]
        assert s["families"]["A7"]["X"]["evaluated"] == 16 and s["families"]["A5"]["X"]["evaluated"] == 0
        assert s["checks"]["X"]["plan_checks"]["passed"] is True and s["checks"]["X"]["two_paths"]["passed"] is True
        use = h.read_json(cfg["ledger_path"])["by_use"]
        ree = int(((arr["X_flags"] & h.S6.FLAG_REEVALUATED) > 0).sum())
        assert use[K.U_SCREEN] == 16 and use.get(K.U_F64, 0) == ree
        timing = dict(s["timing"])
        code, s = h.ST.run_search6(net, scr, dict(cfg, stop_after=8), world=world)
        assert s["resume"] == "resume" and s["evaluated_total"] == 24, (code, s.get("error"))
        rows, arr = _store_rows(h, cfg, "X")
        assert rows == first
        assert h.read_json(cfg["ledger_path"])["by_use"][K.U_SCREEN] == 24
        print("INFO d' = 17, random network of the Fast architecture, screen on %s: 16 candidates in %.0f s (screen %.2f s, "
              "double precision %.2f s for %d of them, matching %.2f s); hits %s"
              % (scr.info().get("device"), t_first, timing.get("screen", 0.0), timing.get("f64", 0.0), ree,
                 timing.get("matching", 0.0), s["hits_total"]))
        # one stored candidate through rule 4 at d' = 17
        _made_up_list(h, cfg, 1, "A7", bases=("X",))
        _lists, order, search = h.R6.load_list(out)
        assert len(order) == 1 and order[0]["basis"] == "X"
        h.ci.register("s6_selfcheck_d17", net)
        led, _info = L.open_ledger(cfg["ledger_path"], net.sha256, table=cfg["ledger_table"])
        passes = h.S4.PassCounter(cfg["passes_path"])
        t0 = time.time()
        rc43, r43 = h.R6.run_r43(out, net, order, search, led, passes, budget_min=4.0, model_key="s6_selfcheck_d17")
        t43 = time.time() - t0
        assert rc43 == 0 and r43["step_ended"] and r43["n_hits"] == 1
        assert led.used(K.U_REEVAL) == 1 and 1 <= led.used(K.U_R43) <= 2
        t0 = time.time()
        rc44, r44 = h.R6.run_r44(out, order, search, led, passes, 20, net_loader=lambda: net)
        t44 = time.time() - t0
        assert rc44 == 0 and r44["step_ended"] and r44["n_hit_p"] == 2
        for name in (h.R6.R43_FILE, h.R6.R44_FILE):
            _strict_json(os.path.join(out, h.R6.RULE4_DIR, name))
        item = r43["items"][0]
        print("INFO d' = 17, random network, one set through rule 4: R4.3 holds %s in %.0f s (certificate %.1f s, library "
              "%s); R4.4 in %.0f s: holds %d, does not hold %d, not decided %d (%s); the matcher's guarantee: %s"
              % (item["r43"].get("holds"), t43, r43["certificate_seconds"], (r43["backend"] or {}).get("name"), t44,
                 r44["holds"], r44["does_not_hold"], r44["not_decided"],
                 "; ".join(sorted(set(str(v.get("reason")) for per_p in r44["items"].values() for v in per_p.values()
                                      if not v.get("decided")))) or "all decided",
                 json.dumps(r44["a2"]["verdicts"], sort_keys=True)))
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ----------------------------------------------------------------------------
# runner (tests/run_all.py is unchanged and does not list this file)
# ----------------------------------------------------------------------------

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    pure, local = "--pure" in args, "--local" in args
    only = set(a for a in args if not a.startswith("--"))
    names = sorted(n for n, f in globals().items() if n.startswith("test_") and callable(f))
    if pure:
        names = [n for n in names if n.startswith("test_pure_")]
    elif local:
        names = [n for n in names if n.startswith("test_pure_") or n.startswith("test_toy_")]
    if only:
        names = [n for n in names if n in only]
    order = {"test_pure_": 0, "test_toy_": 1, "test_real_": 2}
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
            print("FAIL  %-88s %7.2fs" % ("test_session6." + name, time.time() - t0))
            traceback.print_exc()
        else:
            n_pass += 1
            print("pass  %-88s %7.2fs" % ("test_session6." + name, time.time() - t0))
        sys.stdout.flush()
    print("-" * 78)
    if _STAND_INS:
        print("NOTE: stand-in modules were used for %s (not installed here): the tests named test_real_* cannot pass "
              "here; they run on Kaggle" % (", ".join(_STAND_INS),))
    print("tests passed: %d   failed: %d   total time: %.1fs" % (n_pass, n_fail, time.time() - t_all))
    if failures:
        print("failed: " + ", ".join(failures))
    print("RESULT: %s" % ("OK" if n_fail == 0 and n_pass > 0 else "FAILED"))
    return 0 if (n_fail == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
