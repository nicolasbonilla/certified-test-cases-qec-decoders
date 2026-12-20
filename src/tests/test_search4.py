# -*- coding: utf-8 -*-
"""Self-checks of search4.py (session 4, PLAN_SESION_4.md sections 1-2) on small codes (d = 3, 5, 7) with small
synthetic networks and the 32-bit port on the processor.  Nothing from NVIDIA is used and no weight file is read.
A few minutes at most on Kaggle (estimate).

    the plan's numbers are the code's (budgets adding up to 499,952, seeds, sizes, limits, the pinned inputs)
    the 1 % sample: the text, the SHA-256 rule, about 1 % of random sets
    the location table of Stim's explanation: every mechanism listed, each representative fault under its mechanism
    family D's placements: (0, 0, 0) at the same distance is the identity; a translation in space by (2a, 2b) and in
        time by dt moves the image's detection events by the same vector and the same number of rounds; the time
        rule (round 0, preparation errors, the final round, the position counted from the end); the order of the
        domain; every image checked by fault injection
    family T (d = 3 -> 5): the transfer of session 3 and the placement with D's table agree; a different reference
        is a defect
    family A: path 1 is the exact path, the paths in increasing weight, at most 1.05 W_min, distinct; the subsets of
        sizes 6, 5, 4, 3 in itertools order
    family B: mutations of sizes 1 to 6, the allowed moves only
    a whole search (S, T, D, A, B on d = 3 -> 5): the plan's order, budgets (B receives what T, D, A leave), every
        set once, the ledger counts each candidate once, every screen hit / candidate inside the margin / sampled
        candidate is re-evaluated, the stored records equal my copy in double precision, the checks after the search
    exact resume after interruptions; a checkpoint and a ledger that travel to a new output folder (an earlier
        run of session 4); the prior of rule 3 and its refusals; the cap of rule 3
    a screen that disagrees with my copy stops the session with exit code 15, and its checkpoint is never resumed
    stop rule 2 before anything; the port check of step 01; my copy for rule 4 with the passes counted apart; the
        hits written for NVIDIA's module (hit rows only, no zero syndrome); run_all.py's lists
    review round 2: the guards of rule 3 across runs (a checkpoint without its ledger, an older ledger, an unreadable
        checkpoint, the declared number of runs against the ledger's own count: refused, exit 2); a screen whose
        logits are not finite stops the session with exit 15 (step 01's check, stop rule 2, the families); a defect
        or another error during the families is recorded (exit 5 / 1, the checkpoint, the summary, the hits so far)
        and the checkpoint of a defect resumes; the rule-2 passes are counted apart; family A's paths are built
        before family S
    review round 3: a family stopped by the guard of rule 3 is recorded as 'cap_cut', apart from 'cap_reached'"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
import types

import numpy as np

import circuit
import model
import pipeline
import screen_torch as ST
import search4 as S4
import search_multi as sm
import transfer as tr
from _util import read_json, write_json

XZ = ("X", "Z")
_CACHE = {}


def _tmp():
    return tempfile.mkdtemp(prefix="ideaA_s4_test_")


def _f16(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def _net(seed=7, hidden=6, scale=0.7, bias=-0.6):
    """Two layers, fp16 weights; presence channels weight 0 and hidden bias 0, so on the zero syndrome every logit
    is the output bias < 0 (stop rule 2 holds)."""
    rng = np.random.default_rng(seed)
    W1 = np.zeros((hidden, 4, 3, 3, 3))
    W1[:, :2] = _f16(rng.normal(0.0, scale, size=(hidden, 2, 3, 3, 3)))
    W2 = _f16(rng.normal(0.0, scale, size=(4, hidden, 3, 3, 3)))
    return model.Net.from_arrays([(W1, np.zeros(hidden)), (W2, _f16(np.full(4, float(bias))))])


def _event_z_net():
    """At d = T = 3 any detection event makes a Z correction on every data qubit (as in test_search_multi)."""
    W1 = np.zeros((1, 4, 3, 3, 3))
    W1[0, 0] = 1.0
    W1[0, 1] = 1.0
    W2 = np.zeros((4, 1, 3, 3, 3))
    W2[0, 0] = 1.0
    return model.Net.from_arrays([(W1, np.zeros(1)), (W2, np.array([-0.5, -1.0, -1.0, -1.0]))])


def _state(d, basis, T=None):
    key = ("state", d, T or d, basis)
    if key not in _CACHE:
        _CACHE[key] = S4.build_state(d, T or d, basis)
    return _CACHE[key]


def _frame(d, basis):
    key = ("frame", d, basis)
    if key not in _CACHE:
        _CACHE[key] = tr.CodeFrame(_state(d, basis))
    return _CACHE[key]


def _table(d, basis):
    key = ("table", d, basis)
    if key not in _CACHE:
        t = S4.LocationTable(_frame(d, basis))
        t.check()
        _CACHE[key] = t
    return _CACHE[key]


def _cases(d_src=3):
    """Small cases at d_src: per basis, two pairs and one triple of mechanisms whose representative faults are on a
    two-qubit channel of a bulk round (so that their placements can move in space and time)."""
    key = ("cases", d_src)
    if key in _CACHE:
        return _CACHE[key]
    out = []
    order = 0
    for basis in XZ:
        fr = _frame(d_src, basis)
        pick = [m for m in range(fr.st.n_mech) if fr.representative_fault(m)["gate"] == "PAULI_CHANNEL_2"
                and 1 <= fr.representative_fault(m)["round"] <= d_src - 2][:7]
        assert len(pick) >= 7, (basis, len(pick))
        for k, mem in enumerate(([pick[0], pick[3]], [pick[1], pick[5]], [pick[2], pick[4], pick[6]])):
            out.append({"id": "%s:c%d" % (basis, k), "basis": basis, "members": sorted(mem), "order": order})
            order += 1
    _CACHE[key] = out
    return out


def _small_cfg(out, bases=XZ, **kw):
    cases = [c for c in _cases(3) if c["basis"] in bases]
    nT = dict((b, sum(1 for c in cases if c["basis"] == b)) for b in XZ)
    budgets = {"S": {"X": 40, "Z": 40}, "T": nT, "D": {"X": 30, "Z": 30}, "A": {"X": 30, "Z": 30},
               "B": {"X": 20, "Z": 20}}
    budgets.update(kw.pop("budgets", {}))
    total = sum(budgets[f][b] for f in budgets for b in bases)
    base = dict(d=5, T=5, src_d=3, src_T=3, bases=list(bases), budgets=budgets, cap=total + 48, out=out, tag="t",
                check_pins=False, cases=cases, batch=16, checkpoint_min=0.0, margin=0.05, a_max_paths=10, a_max_runs=60,
                b_seeds=4, b_max_steps=6, two_path_sample=10, d_check_sample=10, nvidia_min_rows=8)
    base.update(kw)
    return S4.make_config(**base)


def _screen(net):
    return ST.TorchScreen(net, device="cpu")


def _store_arrays(out, tag="t"):
    with np.load(os.path.join(out, "%s_checkpoint.npz" % (tag,)), allow_pickle=False) as z:
        return dict((k, z[k].copy()) for k in z.files)


# ----------------------------------------------------------------------------

def test_the_plan_is_what_the_code_runs():
    assert S4.RULE3_CAP == 500000 and S4.SESSION3_PRIOR == 48 and S4.ALLOWANCE == 499952
    assert S4.FAMILIES == ("S", "T", "D", "A", "B")
    assert S4.PLAN_S_COUNTS == {"X": 40073, "Z": 40072} and S4.PLAN_T_COUNTS == {"X": 283, "Z": 207}
    b = S4.PLAN_BUDGETS
    assert b["D"] == {"X": 55000, "Z": 55000} and b["A"] == {"X": 90000, "Z": 90000} and b["B"] == {"X": 64659, "Z": 64658}
    assert sum(b[f][x] for f in S4.FAMILIES for x in XZ) == 499952 == 80145 + 490 + 110000 + 180000 + 129317
    cfg = S4.make_config(out="x")
    assert S4.validate_config(cfg) == 499952 and S4.differences_from_plan(cfg) == []
    seeds = dict(((f, x), S4.seed_of(cfg, f, x)) for f in ("A", "B", "D_CHECK", "TWO_PATH") for x in XZ)
    assert seeds == {("A", "X"): 20261120, ("A", "Z"): 20261121, ("B", "X"): 20261130, ("B", "Z"): 20261131,
                     ("D_CHECK", "X"): 20261150, ("D_CHECK", "Z"): 20261151, ("TWO_PATH", "X"): 20261160,
                     ("TWO_PATH", "Z"): 20261161}
    assert (cfg["d"], cfg["T"], cfg["src_d"], cfg["src_T"], cfg["ps"]) == (13, 13, 9, 9, [0.006, 0.003])
    assert (S4.MIN_SIZE, S4.MAX_SIZE, S4.A_SIZES) == (1, 6, (6, 5, 4, 3))
    assert (cfg["a_max_paths"], cfg["a_max_runs"], cfg["a_perturbation"], cfg["a_rel_tol"]) == (2000, 20000, 0.05, 1e-9)
    assert (cfg["b_seeds"], cfg["b_max_steps"], cfg["b_max_tries"]) == (500, 1000, 64)
    assert cfg["margin"] == 0.014029439426623824 and cfg["delta_near_limit"] == 1e-3 and cfg["delta_all_limit"] == 0.01
    assert cfg["near_threshold"] == 1.0 and cfg["sample_denominator"] == 100
    assert cfg["d_check_sample"] == 1000 and cfg["two_path_sample"] == 200
    assert cfg["nvidia_min_rows"] == 256 and cfg["nvidia_max_hits"] == 2000
    assert S4.EXIT_SCREEN_DISAGREES == 15 and "32-BIT SCREEN DISAGREES" in S4.SCREEN_STOP
    assert S4.SESSION3_FILES["section1_results.json"].startswith("843b3f74") and len(S4.SESSION3_FILES) == 5
    assert S4.SESSION3_FILES["s3_rule3_ledger_accurate.json"].startswith("91e410f7")
    assert S4.ACCURATE_SHA256.startswith("a78bc059")
    assert "prior_evaluations" not in S4._PLAN_KEYS and "budgets" in S4._PLAN_KEYS


def test_the_one_percent_sample():
    assert S4.sample_text("X", (12, 3, 7)) == "X:3,7,12"
    want = int.from_bytes(hashlib.sha256(b"Z:5").digest()[:8], "big")
    assert S4.digest64("Z", [5]) == want and S4.in_sample("Z", [5]) == (want < (1 << 64) // 100)
    rng = np.random.default_rng(1)
    n = 20000
    hits = sum(S4.in_sample("X", tuple(int(v) for v in rng.choice(40000, size=1 + i % 6, replace=False))) for i in range(n))
    assert 0.008 * n <= hits <= 0.012 * n, hits
    assert S4.in_sample("X", (1, 2, 3)) == S4.in_sample("X", (3, 2, 1))


def test_the_location_table_and_the_identity_placement():
    for d in (3, 5):
        for basis in XZ:
            fr = _frame(d, basis)
            table = _table(d, basis)
            info = table.info()
            assert info["unknown_symptoms"] == 0 and len(set(table.map.values())) == fr.st.n_mech
            pl = S4.Placer(fr, fr, table)
            for m in range(0, fr.st.n_mech, 1 if d == 3 else 7):
                faults = pl.faults([m])
                assert 0 in pl.dt_values(faults), (d, basis, m)
                p = pl.place(faults, 0, 0, 0)
                assert p["possible"] and p["members"] == (m,), (d, basis, m, p["reason"])


def test_placements_move_the_detection_events_and_keep_the_gates():
    """At d = 9, faults deep inside the patch (qubits and detectors at coordinates 6..12, rounds 2..3): a placement
    by (2a, 2b) and dt is the same fault moved, so its detection events move by the same vector and rounds."""
    d = 9
    for basis in XZ:
        fr, table = _frame(d, basis), _table(d, basis)
        pl = S4.Placer(fr, fr, table)
        lay = fr.st.layout
        moved = {"space": 0, "time": 0}
        checked = 0
        for m in range(fr.st.n_mech):
            f = fr.representative_fault(m)
            dets = fr.st.ref.dets[m]
            if not (2 <= f["round"] <= 3) or not dets or any(bool(lay["readout"][k]) for k in dets):
                continue
            qs = set(f["gate_qubits"]) | set(q for _a, q in f["paulis"])
            if not all(6 <= c <= 2 * d - 6 for q in qs for c in fr.coords[q]):
                continue
            if not all(6 <= int(lay["x"][k]) <= 2 * d - 6 and 6 <= int(lay["y"][k]) <= 2 * d - 6 for k in dets):
                continue
            for (a, b, dt, kind) in ((1, 1, 0, "space"), (-1, 1, 0, "space"), (0, 0, 1, "time"), (1, -1, -1, "time")):
                p = pl.place([f], a, b, dt)
                if not p["possible"]:
                    continue
                im = p["members"][0]
                before = sorted((int(lay["kind"][k]), int(lay["x"][k]) + 2 * a, int(lay["y"][k]) + 2 * b,
                                 int(lay["round"][k]) + dt) for k in dets)
                after = sorted((int(lay["kind"][k]), int(lay["x"][k]), int(lay["y"][k]), int(lay["round"][k]))
                               for k in fr.st.ref.dets[im])
                assert before == after, (basis, m, (a, b, dt), before, after)
                d1, o1 = circuit.symptom_xor(fr.st.ref, [im])
                d2, o2 = fr.injector.measure([(k2, list(ps)) for k2, ps in p["image_faults"]])
                assert np.array_equal(d1, d2) and np.array_equal(o1, o2), (basis, m, (a, b, dt))
                k2 = p["image_faults"][0][0]
                assert fr.layout.signature(k2) == (f["gate"], list(f["args"]))
                assert fr.layout.round_of[k2] == f["round"] + dt and fr.layout.pos_of[k2] == f["position"]
                moved[kind] += 1
            checked += 1
            if checked >= 25:
                break
        assert moved["space"] >= 5 and moved["time"] >= 5, (basis, moved)


def test_the_time_rule_of_family_d():
    """Every noise instruction of the d = 5 circuit (as a fault position): the allowed time shifts, and the image
    position counted from the end of the round (4 fewer instructions before the CNOTs outside round 0)."""
    d = T = 5
    noise = frozenset(["X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "DEPOLARIZE1", "DEPOLARIZE2"])
    for basis in XZ:
        fr, table = _frame(d, basis), _table(d, basis)
        pl = S4.Placer(fr, fr, table)
        found = {"first": 0, "prep0": 0, "prep_bulk": 0, "final": 0, "bulk": 0}
        for (r, pos), k in sorted(fr.layout.index.items()):
            name = fr.layout.signature(k)[0]
            if name not in noise:
                continue
            f = {"round": r, "position": pos}
            dts = pl.dt_values([f])
            if r >= T - 1:
                assert dts == [0], (basis, r, pos)
                found["final"] += 1
            elif pl._is_prep(r, pos):
                if r == 0:
                    assert dts == [0], (basis, r, pos)
                    found["prep0"] += 1
                else:
                    assert dts == list(range(1 - r, T - 2 - r + 1)), (basis, r, pos, dts)
                    for dt in dts:
                        r2, pos2 = pl.image_round_pos(f, dt)
                        assert pos2 == pos and fr.layout.signature(fr.layout.index[(r2, pos2)])[0] == name
                    found["prep_bulk"] += 1
            else:
                assert dts == list(range(-r, T - 2 - r + 1)), (basis, r, pos, dts)
                for dt in dts:
                    r2, pos2 = pl.image_round_pos(f, dt)
                    shift = -4 if (r == 0 and r2 != 0) else (4 if (r != 0 and r2 == 0) else 0)
                    assert r2 == r + dt and pos2 == pos + shift, (basis, r, pos, dt, r2, pos2)
                    assert fr.layout.signature(fr.layout.index[(r2, pos2)]) == fr.layout.signature(k), (basis, r, pos, dt)
                found["first" if r == 0 else "bulk"] += 1
        assert all(v > 0 for v in found.values()), (basis, found)
        # the order of a domain: the centre first, distances non-decreasing, ties by (dt, a, b), a + b even
        f = [fr.representative_fault(m) for m in (0, fr.st.n_mech // 2)]
        dom = pl.domain(f, (1, 1))
        keyed = [(abs(a - 1) + abs(b - 1) + abs(dt), dt, a, b) for a, b, dt in dom]
        assert keyed == sorted(keyed) and len(set(dom)) == len(dom)
        assert all((a + b) % 2 == 0 for a, b, _dt in dom)


def test_family_t_and_the_table_agree_from_d3_to_d5():
    cfg = _small_cfg("unused")
    world = S4.World(cfg, S4.normalise_cases(cfg["cases"]))
    world.build()
    for basis in XZ:
        res = world.t_results[basis]
        assert len(res) == 3 and all(("corner_index" in r) for r in res)
        print("INFO basis %s: family T from d = 3 to d = 5: %d of 3 images possible (%s)"
              % (basis, sum(1 for r in res if r["possible"]), [r["reason_class"] for r in res]))
    ref = {}
    for basis in XZ:
        for c, r in zip(world.cases[basis], world.t_results[basis]):
            ref[c["id"]] = {"possible": r["possible"], "members": r["members"]}
    rep = world.check_family_t(ref)
    assert rep["n_differences"] == 0 and rep["compared_with_session3"] == 6
    cid = next((k for k, v in ref.items() if v["possible"]), None)
    if cid is None:
        print("INFO no family-T image possible on the small code: the check of a wrong reference is skipped")
        return
    bad = dict(ref)
    bad[cid] = {"possible": True, "members": [0, 1]}
    try:
        world.check_family_t(bad)
    except S4.Defect:
        pass
    else:
        raise AssertionError("a family-T image that differs from the reference was accepted")


def test_family_a_paths_and_subsets():
    for basis in XZ:
        st = _state(5, basis)
        g = sm.matcher_graph(st.matchers[0.006], st.ndet)
        graph = sm.DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
        fm = S4.find_near_min_paths(graph, g["w"], seed=11, max_paths=25, max_runs=200, perturbation=0.05, rel_tol=1e-9)
        w_min = fm["w_min"]
        kept = fm["kept"]
        assert kept and fm["path_1_is_the_exact_path"] and kept[0][2] == fm["exact_path"] and kept[0][1] == 0
        ws = [w for w, _o, _p in kept]
        eq = lambda w: w if abs(w - w_min) > 1e-9 * w_min else w_min
        assert [eq(w) for w in ws] == sorted(eq(w) for w in ws)
        assert all(w_min * (1 - 1e-9) <= w <= 1.05 * w_min * (1 + 1e-9) for w in ws)
        assert len(set(tuple(sorted(p)) for _w, _o, p in kept)) == len(kept)
        assert fm["runs"] == 200 and fm["distinct_paths_found"] >= len(kept)
        for _w, _o, p in kept:
            assert abs(math.fsum(g["w"][e] for e in p) - _w) <= 1e-9 * _w
        # the same random stream as session 2: every minimum-weight path session 2's finder returns is found here
        old = sm.find_min_paths(graph, g["w"], seed=11, max_paths=10 ** 6, max_runs=200, perturbation=0.05, rel_tol=1e-9)
        mine = dict((tuple(sorted(p)), w) for w, _o, p in S4.find_near_min_paths(
            graph, g["w"], seed=11, max_paths=10 ** 6, max_runs=200, perturbation=0.05, rel_tol=1e-9)["kept"])
        assert all(tuple(sorted(p)) in mine for p in old["paths"]), basis
    stats = {}
    paths = [(1.0, [5, 1, 9, 3, 7, 2, 8]), (1.5, [1, 5, 2, 8, 4, 6])]
    seq = [c for c, _m in S4.family_a_stream4(paths, (6, 5, 4, 3), stats)]
    want = []
    for _w, p in paths:
        for k in (6, 5, 4, 3):
            want += [tuple(sorted(c)) for c in itertools.combinations(p, k)]
    assert seq == want and stats["paths_reached"] == 2 and stats["largest_weight_used"] == 1.5
    assert stats["subsets_enumerated_size_6"] == 7 + 1 and stats["subsets_enumerated_size_3"] == 35 + 20


def test_mutations_of_sizes_1_to_6():
    st = _state(3, "X")

    def shares(a, b):
        return bool(set(st.ref.dets[a]) & set(st.ref.dets[b]))

    rng = np.random.default_rng(5)
    moves = set()
    sizes = set()
    for trial in range(900):
        size = 1 + trial % 6
        F = tuple(sorted(int(x) for x in rng.choice(st.n_mech, size=size, replace=False)))
        G, mv = S4.propose_mutation4(rng, F, st.neighbors)
        if G is None:
            continue
        moves.add(mv)
        sizes.add(len(G))
        assert list(G) == sorted(set(G)) and 1 <= len(G) <= 6 and G != F
        if mv == "remove":
            assert len(F) > 1 and set(G) < set(F)
        elif mv == "add":
            assert len(F) < 6 and set(F) < set(G) and any(shares((set(G) - set(F)).pop(), m) for m in F)
        else:
            gone, new = set(F) - set(G), set(G) - set(F)
            assert len(gone) == 1 and len(new) == 1 and shares(gone.pop(), new.pop())
    assert moves == {"replace", "add", "remove"} and sizes == set(range(1, 7)), (moves, sizes)
    a = [S4.propose_mutation4(np.random.default_rng([1, 2]), (3,), st.neighbors) for _ in range(2)]
    assert a[0] == a[1] and a[0][1] in ("replace", "add")              # one member: no removal


def _check_records(net, out, cfg, bases):
    """The stored records against my copy in double precision, recomputed from the members."""
    z = _store_arrays(out)
    checked = 0
    for b in bases:
        st = _state(cfg["d"], b)
        mem = z[b + "_members"]
        sets = [tuple(int(x) for x in m if x >= 0) for m in mem]
        if not sets:
            continue
        ev = S4.my_copy_f64(net, st, sets)
        flags = z[b + "_flags"]
        ree = (flags & S4.FLAG_REEVALUATED) > 0
        need = (flags & (S4.FLAG_SCREEN_HIT | S4.FLAG_SCREEN_IN_MARGIN | S4.FLAG_SAMPLE)) > 0
        assert np.array_equal(ree, need), b                      # re-evaluated exactly when the plan asks
        assert np.array_equal(z[b + "_pre_L"], ev["pre_L"]), b
        assert np.array_equal(z[b + "_res_w"], ev["residual"].astype(np.int64).sum(axis=1)), b
        assert np.array_equal(z[b + "_sym_w"], ev["dets"].astype(np.int64).sum(axis=1)), b
        assert np.array_equal(z[b + "_obs"], ev["obs"]), b
        for j, p in enumerate(st.ps):
            assert np.array_equal(z[b + "_base"][:, j], ev["per_p"][S4.pk(p)]["base"]), (b, p)
            assert np.array_equal(z[b + "_fin"][:, j], ev["per_p"][S4.pk(p)]["fin"]), (b, p)
        assert np.allclose(z[b + "_margin"][ree], ev["margin"][ree], rtol=0.0, atol=1e-12), b
        assert np.allclose(z[b + "_margin"][~ree], ev["margin"][~ree], rtol=1e-5, atol=1e-6), b
        assert (z[b + "_screen_margin"][~ree] > cfg["margin"]).all(), b
        assert np.isnan(z[b + "_delta_all"][~ree]).all() and (z[b + "_delta_all"][ree] <= cfg["delta_all_limit"]).all()
        hit = sm.classify(z[b + "_obs"], z[b + "_base"], z[b + "_fin"])["hit"]
        assert ree[hit].all(), b                                  # every hit is a double-precision hit
        checked += len(sets)
    return checked


def test_a_whole_search_on_a_small_code():
    net = _net()
    out = _tmp()
    try:
        cfg = _small_cfg(out)
        code, s = S4.run_search4(net, _screen(net), cfg)
        assert code in (S4.EXIT_OK, S4.EXIT_HITS), (code, s.get("error"))
        assert s["finished"] and s["all_families_ended"] and not s["numbers_as_planned"]
        z = _store_arrays(out)
        for b in XZ:
            fam = z[b + "_family"]
            assert np.all(np.diff(fam) >= 0), b                           # S, then T, D, A, B
            keys = [tuple(int(x) for x in m if x >= 0) for m in z[b + "_members"]]
            assert len(set(keys)) == len(keys) and all(1 <= len(k) <= 6 for k in keys)
            fs = s["families"]
            for f in ("S", "T", "D", "A"):
                assert fs[f][b]["evaluated"] <= cfg["budgets"][f][b], (f, b)
            moved = sum(cfg["budgets"][f][b] - fs[f][b]["evaluated"] for f in ("T", "D", "A"))
            assert fs["B"][b]["budget"] == cfg["budgets"]["B"][b] + moved, (b, fs["B"][b])
            assert fs["B"][b]["evaluated"] <= fs["B"][b]["budget"]
            assert fs["S"][b]["evaluated"] == 40 and keys[:40] == [(m,) for m in range(40)]
            d_rows = np.flatnonzero(fam == S4.FAM_CODE["D"])
            assert (z[b + "_case_idx"][d_rows] >= 0).all()
            t_rows = np.flatnonzero(fam == S4.FAM_CODE["T"])
            assert (z[b + "_place_dt"][t_rows] == 0).all()
            print("INFO basis %s: evaluated per family %s; D %s"
                  % (b, dict((f, fs[f][b]["evaluated"]) for f in S4.FAMILIES),
                     dict((k, v) for k, v in (fs["D"][b]["stats"] or {}).items() if k != "order")))
        led = read_json(os.path.join(out, S4.LEDGER_NAME))
        assert led["evaluations_started"] == s["evaluated_total"] and led["prior_evaluations"] == 48
        assert led[S4.LEDGER_RUNS_KEY] == 0 and S4.ledger_runs_counted(led) == 1          # round 2, R2-R2-r1-m3
        assert s["passes_not_candidates"].get("reevaluation_f64", 0) == sum(
            s["screen_report"]["bases"][b]["reevaluated"] for b in XZ)
        # round 2, R1-R1-m2: the passes of stop rule 2 (my copy and the port, once per basis) are counted apart
        assert s["passes_not_candidates"].get("rule2_zero_syndrome_f64") == 2
        assert s["passes_not_candidates"].get("rule2_zero_syndrome_port") == 2
        # round 2, R1-R1-m3: family A's paths were built before the families (their time is recorded apart)
        assert "family_a_paths" in s["timing"] and all(b in s["path_finder"] for b in XZ)
        for b in XZ:
            assert s["checks"][b]["two_paths"]["passed"]
            if s["families"]["D"][b]["evaluated"]:
                assert s["checks"][b]["family_d_injection"]["passed"]
        assert _check_records(net, out, cfg, XZ) == s["evaluated_total"]
        dec_files = [f for f in os.listdir(out) if "_decisions." in f]
        assert len(dec_files) == 2
        for b in XZ:
            keys = [S4.digest64(b, tuple(int(x) for x in m if x >= 0)) for m in z[b + "_members"]]
            bits, present = S4.load_decisions(out, "t", b, keys, _state(5, b).nbytes)
            assert present.all()
        for name in ("t_summary.json", "t_SUMMARY.txt", "t_hits.json", "t_flagged.csv", "t_family_t.json",
                     S4.PASSES_NAME):
            assert os.path.isfile(os.path.join(out, name)), name
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_exact_resume_after_interruptions():
    net = _net(seed=3)
    o1, o2 = _tmp(), _tmp()
    try:
        code1, s1 = S4.run_search4(net, _screen(net), _small_cfg(o1, bases=("X",)))
        assert s1["finished"], s1.get("error")
        tot = s1["evaluated_total"]
        cuts = [12, 37, tot - 3 - 49]
        assert cuts[-1] > 0, (tot, cuts)
        for k in cuts:
            code, s = S4.run_search4(net, _screen(net), _small_cfg(o2, bases=("X",), stop_after=k))
            assert code in (S4.EXIT_NOT_FINISHED, S4.EXIT_HITS) and str(s["stop_reason"]).startswith("debug stop"), (
                code, s["stop_reason"])
        code2, s2 = S4.run_search4(net, _screen(net), _small_cfg(o2, bases=("X",)))
        assert s2["finished"] and code2 == code1 and s2["evaluated_total"] == tot
        z1, z2 = _store_arrays(o1), _store_arrays(o2)
        for key in z1:
            if key == "meta_json":
                continue
            if z1[key].dtype.kind == "f":
                assert np.allclose(z1[key], z2[key], rtol=1e-6, atol=1e-7, equal_nan=True), key
            else:
                assert np.array_equal(z1[key], z2[key]), key
        assert read_json(os.path.join(o2, S4.LEDGER_NAME))["evaluations_started"] == tot      # none lost, none twice

        def plain(fams):
            out = {}
            for f, per in fams.items():
                for b, v in per.items():
                    st_ = dict((k, x) for k, x in (v.get("stats") or {}).items() if "seconds" not in k)
                    out["%s%s" % (f, b)] = (v["evaluated"], v["end"], json.dumps(st_, sort_keys=True, default=str))
            return out

        assert plain(s1["families"]) == plain(s2["families"])
    finally:
        shutil.rmtree(o1, ignore_errors=True)
        shutil.rmtree(o2, ignore_errors=True)


def test_an_earlier_run_travels_and_the_prior_of_rule_3():
    net = _net(seed=5)
    o1, o2, o3, pdir = _tmp(), _tmp(), _tmp(), _tmp()
    try:
        code1, s1 = S4.run_search4(net, _screen(net), _small_cfg(o1, bases=("Z",)))
        tot = s1["evaluated_total"]
        code, s = S4.run_search4(net, _screen(net), _small_cfg(o2, bases=("Z",), stop_after=30))
        assert s["evaluated_total"] == 30
        shutil.copyfile(os.path.join(o2, S4.LEDGER_NAME), os.path.join(pdir, S4.LEDGER_NAME))
        shutil.copyfile(os.path.join(o2, "t_checkpoint.npz"), os.path.join(pdir, "t_checkpoint.npz"))
        # declared but absent: refused
        code, s = S4.run_search4(net, _screen(net), _small_cfg(o3, bases=("Z",), earlier_run_declared=True))
        assert code == S4.EXIT_USAGE and "refuses" in str(s.get("error")), s.get("error")
        # declared and present: the prior is 48 + 30, the checkpoint is resumed exactly
        cfg = _small_cfg(o3, bases=("Z",), s4_prior_dir=pdir, earlier_run_declared=True,
                         cap=_small_cfg("x", bases=("Z",))["cap"])
        code3, s3 = S4.run_search4(net, _screen(net), cfg)
        assert s3["finished"] and s3["evaluated_total"] == tot, (s3.get("error"), s3["evaluated_total"], tot)
        assert "earlier run's checkpoint" in str(s3["resume"]), s3["resume"]
        led = read_json(os.path.join(o3, S4.LEDGER_NAME))
        assert led["prior_evaluations"] == 48 + 30 and led["evaluations_started"] == tot - 30
        z1, z3 = _store_arrays(o1), _store_arrays(o3)
        assert all(np.array_equal(z1[k], z3[k]) for k in z1 if k != "meta_json" and z1[k].dtype.kind != "f")
        # a bad earlier ledger is refused; a prior counted without a declaration is still counted
        write_json(os.path.join(pdir, S4.LEDGER_NAME), {"weights_sha256": "other", "cap": cfg["cap"],
                                                        "prior_evaluations": 48, "evaluations_started": 1})
        try:
            S4.prior_evaluations4(cfg, net.sha256)
        except S4.InputError:
            pass
        else:
            raise AssertionError("an earlier ledger of other weights was accepted")
        write_json(os.path.join(pdir, S4.LEDGER_NAME), {"weights_sha256": str(net.sha256), "cap": cfg["cap"],
                                                        "prior_evaluations": 48, "evaluations_started": 7})
        # review round 2, R1-R1-M1: with the earlier run's checkpoint (48 + 30 at its save) next to a ledger that
        # gives only 55, the checkpoint's evaluations would be counted nowhere: refused, declared or not
        for decl in (False, True):
            try:
                S4.prior_evaluations4(dict(cfg, earlier_run_declared=decl), net.sha256)
            except S4.InputError as exc:
                assert "older ledger" in str(exc), str(exc)
            else:
                raise AssertionError("a checkpoint whose ledger total is above the prior was accepted")
        os.remove(os.path.join(pdir, "t_checkpoint.npz"))
        prior, info = S4.prior_evaluations4(dict(cfg, earlier_run_declared=False), net.sha256)
        assert prior == 55 and "note" in info
        # the cap of rule 3: an earlier run that used almost everything stops the search at the cap
        write_json(os.path.join(pdir, S4.LEDGER_NAME), {"weights_sha256": str(net.sha256), "cap": cfg["cap"],
                                                        "prior_evaluations": 48, "evaluations_started": cfg["cap"] - 48 - 25})
        o4 = os.path.join(o3, "cap")
        code4, s4 = S4.run_search4(net, _screen(net), dict(cfg, out=o4))
        assert s4["cap_reached"] and s4["evaluated_total"] == 25 and s4["ledger"]["allowance_left"] == 0, (
            s4["evaluated_total"], s4["stop_reason"])
        # review round 3 (R1-R1-r2-m1): here the guard of rule 3 stopped family S (a cut), recorded apart
        assert s4["cap_cut"] is True and s4["stop_reason"] == "cap of rule 3", (s4.get("cap_cut"), s4["stop_reason"])
    finally:
        for o in (o1, o2, o3, pdir):
            shutil.rmtree(o, ignore_errors=True)


class _ShiftedScreen(ST.TorchScreen):
    """A port with a defect: every logit moved by +0.002 (Delta_near > 1e-3 wherever a decision is near 0)."""

    def logits(self, x):
        return ST.TorchScreen.logits(self, x) + np.float32(0.002)

    def launch(self, x):
        out = self.logits(x)

        class _H(object):
            def result(self_inner):
                return out
        return _H()


def test_a_screen_that_disagrees_stops_the_session_with_exit_15():
    net = _net(seed=9)
    out, pdir = _tmp(), _tmp()
    try:
        cfg = _small_cfg(out, bases=("X",), margin=10.0)           # every candidate is re-evaluated
        code, s = S4.run_search4(net, _ShiftedScreen(net, device="cpu"), cfg)
        assert code == S4.EXIT_SCREEN_DISAGREES == 15 and S4.SCREEN_STOP in str(s.get("error")), (code, s.get("error"))
        det = read_json(os.path.join(out, "t_SCREEN_DISAGREES.json"))
        assert det["violating_candidates"] >= 1 and det["candidates"][0]["delta_near"] > 1e-3
        meta = S4.Search4._read_meta(os.path.join(out, "t_checkpoint.npz"))
        assert meta["stopped_by"] == S4.SCREEN_STOP
        assert read_json(os.path.join(out, S4.LEDGER_NAME))["evaluations_started"] >= 1   # counted, stays counted
        # the same folder: refused; a travelled copy: not resumed (a fresh start)
        code, s = S4.run_search4(net, _screen(net), _small_cfg(out, bases=("X",)))
        assert code == S4.EXIT_USAGE and "exit 15" in str(s.get("error")), s.get("error")
        shutil.copyfile(os.path.join(out, "t_checkpoint.npz"), os.path.join(pdir, "t_checkpoint.npz"))
        shutil.copyfile(os.path.join(out, S4.LEDGER_NAME), os.path.join(pdir, S4.LEDGER_NAME))
        o2 = os.path.join(pdir, "next")
        cfg2 = _small_cfg(o2, bases=("X",), s4_prior_dir=pdir, earlier_run_declared=True,
                          cap=cfg["cap"], budgets={"S": {"X": 10, "Z": 0}, "D": {"X": 0, "Z": 0},
                                                   "A": {"X": 0, "Z": 0}, "B": {"X": 0, "Z": 0}})
        code, s = S4.run_search4(net, _screen(net), cfg2)
        assert str(s["resume"]).startswith("fresh") and "exit 15" in str(s["resume"]), s["resume"]
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(pdir, ignore_errors=True)


def test_stop_rule_2_stops_before_anything():
    loud = model.Net.from_arrays([(np.zeros((4, 4, 3, 3, 3)), np.array([1.0, -1.0, -1.0, -1.0]))])
    out = _tmp()
    try:
        code, s = S4.run_search4(loud, _screen(loud), _small_cfg(out))
        assert code == S4.EXIT_RULE2 and s["rule2_violated"]
        assert not os.path.exists(os.path.join(out, S4.LEDGER_NAME))
        assert not os.path.exists(os.path.join(out, "t_checkpoint.npz"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_port_check_of_step_01():
    net = _net(seed=11)
    states = dict((b, _state(3, b)) for b in XZ)
    cfg = S4.make_config(out="unused", d=3, T=3, check_pins=False)
    rep = S4.port_check(net, _screen(net), states=states, cfg=cfg)
    assert rep["passed"], rep
    for b in XZ:
        r = rep["bases"][b]
        assert r["inputs"] == 1000 and r["by_kind"]["shot p=0.006"]["n"] == 250 and r["by_kind"]["shot p=0.003"]["n"] == 250
        assert r["by_kind"]["set"]["n"] == 499 and r["by_kind"]["zero syndrome"]["n"] == 1
        assert r["zero_syndrome_decisions_on"] == {"screen": 0, "my_copy_f64": 0}
    dets, kinds = S4.port_check_inputs(states["X"], 123)
    dets2, _k = S4.port_check_inputs(states["X"], 123)
    assert np.array_equal(dets, dets2) and not dets[-1].any() and dets.shape == (1000, states["X"].ndet)
    bad = S4.port_check(net, _ShiftedScreen(net, device="cpu"), states=states, cfg=cfg)
    assert not bad["passed"] and bad["bases"]["X"]["inputs_violating_a_limit"] > 0


def test_my_copy_for_rule_4_and_the_passes_counted_apart():
    net = _net(seed=13)
    st = _state(3, "X")
    sets = [(0,), (1, 5), (2, 3, 4), (5, 6, 7, 8), (1, 2, 3, 4, 9), (10, 11, 12, 13, 14, 15)]
    out = _tmp()
    try:
        pc = S4.PassCounter(os.path.join(out, S4.PASSES_NAME))
        ev = S4.my_copy_f64(net, st, sets, passes=pc, category="rule4_reevaluation")
        dets, obs = S4.dets_obs4(st, sets)
        for r, s in enumerate(sets):
            d1, o1 = circuit.symptom_xor(st.ref, list(s))
            assert np.array_equal(d1, dets[r]) and int(o1[0]) == int(obs[r])
        o = pipeline.run_network(net, dets, 3, 3, "X", mode="f64", keep_logits=len(sets))
        assert np.array_equal(ev["logits"], o["logits"]) and np.array_equal(ev["residual"], o["residual"])
        led = pc.as_ledger("r43_passes")
        led.start(2)
        led.start(2)
        pc.save()
        again = S4.PassCounter(os.path.join(out, S4.PASSES_NAME))
        assert again.counts() == {"rule4_reevaluation": 6, "r43_passes": 4}
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_hits_are_written_for_nvidia_with_hit_rows_only():
    net = _event_z_net()
    out = _tmp()
    try:
        budgets = {"S": {"X": 60, "Z": 60}, "T": {"X": 0, "Z": 0}, "D": {"X": 0, "Z": 0}, "A": {"X": 20, "Z": 20},
                   "B": {"X": 10, "Z": 10}}
        cfg = S4.make_config(d=3, T=3, budgets=budgets, cap=180 + 48, out=out, tag="t", check_pins=False, cases=[],
                             batch=16, checkpoint_min=0.0, margin=0.05, a_max_paths=5, a_max_runs=40, b_seeds=3,
                             b_max_steps=3, two_path_sample=5, nvidia_min_rows=8)
        code, s = S4.run_search4(net, _screen(net), cfg)
        assert code == S4.EXIT_HITS and s["hits_total"] > 0, (code, s.get("error"))
        hits = S4.load_hits(out, "t")
        meta = read_json(os.path.join(out, "t_hits_for_nvidia.json"))
        assert meta["model"] == "accurate" and meta["n_rows"] >= 8 and "no zero syndrome" in meta["note"]
        with np.load(os.path.join(out, "t_hits_for_nvidia.npz"), allow_pickle=False) as hz:
            for b in meta["bases"]:
                st = _state(3, b)
                by_rec = dict((h["record"], tuple(h["members"])) for h in hits[b])
                assert hz["dets_" + b].shape == (meta["n_rows"], st.ndet)
                for r in range(meta["n_rows"]):
                    dd, oo = S4.dets_obs4(st, [by_rec[int(hz["row_record_" + b][r])]])
                    assert np.array_equal(dd[0], hz["dets_" + b][r]) and int(oo[0]) == int(hz["obs_" + b][r, 0])
                    assert hz["dets_" + b][r].any()                      # no zero-syndrome row
        for b, lst in hits.items():
            for h in lst:
                assert h["reevaluated"] and any(v["HIT"] for v in h["per_p"].values())
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _expect_refused(cfg, net, words):
    try:
        S4.prior_evaluations4(cfg, net.sha256)
    except S4.InputError as exc:
        assert words in str(exc), (words, str(exc))
        return
    raise AssertionError("not refused (expected: %s)" % (words,))


def test_the_guards_of_rule_3_across_runs():
    """Review round 2 (R1-R1-M1, R2-R2-r1-m3): a checkpoint of an earlier run without its ledger is refused whatever
    the declaration says (exit 2, nothing counted); so is a checkpoint whose ledger total is above the prior (an
    older ledger was carried) and an unreadable checkpoint; every session-4 ledger records the runs it counts, and a
    declared number of earlier runs must be that count; a ledger inconsistent with itself is refused."""
    net = _net(seed=15)
    o1, o2, pdir = _tmp(), _tmp(), _tmp()
    try:
        code, s = S4.run_search4(net, _screen(net), _small_cfg(o1, bases=("X",), stop_after=20))
        led1 = read_json(os.path.join(o1, S4.LEDGER_NAME))
        assert led1["evaluations_started"] == 20 and led1[S4.LEDGER_RUNS_KEY] == 0 and S4.ledger_runs_counted(led1) == 1
        # run 1's checkpoint alone, declaration 0: refused before anything is counted
        shutil.copyfile(os.path.join(o1, "t_checkpoint.npz"), os.path.join(pdir, "t_checkpoint.npz"))
        oa = os.path.join(o2, "a")
        code, s = S4.run_search4(net, _screen(net), _small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=0))
        assert code == S4.EXIT_USAGE and "not its ledger" in str(s.get("error")), (code, s.get("error"))
        assert not os.path.exists(os.path.join(oa, S4.LEDGER_NAME))
        # with run 1's ledger: the prior is 48 + 20, the checkpoint fits; declared 1: accepted; declared 2: refused
        shutil.copyfile(os.path.join(o1, S4.LEDGER_NAME), os.path.join(pdir, S4.LEDGER_NAME))
        prior, info = S4.prior_evaluations4(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=1), net.sha256)
        assert prior == 68 and info["earlier_session4_runs"] == 1, info
        assert info["earlier_session4_checkpoint"]["ledger_total_at_save"] == 68
        _expect_refused(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=2), net, "declares 2")
        # run 2 (declared 1) resumes run 1's checkpoint and evaluates 10 more: its ledger counts run 1 in its prior
        ob = os.path.join(o2, "b")
        code, s = S4.run_search4(net, _screen(net), _small_cfg(ob, bases=("X",), s4_prior_dir=pdir, earlier_runs=1,
                                                               stop_after=10))
        assert "earlier run's checkpoint" in str(s["resume"]), s["resume"]
        led2 = read_json(os.path.join(ob, S4.LEDGER_NAME))
        assert led2["prior_evaluations"] == 68 and led2["evaluations_started"] == 10
        assert led2[S4.LEDGER_RUNS_KEY] == 1 and S4.ledger_runs_counted(led2) == 2
        # run 2's checkpoint (78 at its save) carried with run 1's ledger (68): refused, declared or not
        shutil.copyfile(os.path.join(ob, "t_checkpoint.npz"), os.path.join(pdir, "t_checkpoint.npz"))
        for n in (0, 1, None):                 # (with 2 the count check refuses first: run 1's ledger counts 1 run)
            _expect_refused(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=n), net, "older ledger")
        # the same refusal in Search4.open itself (the prior given directly; a light world: the refusal comes first)
        cfg_o = _small_cfg(os.path.join(o2, "c"), bases=("X",), s4_prior_dir=pdir)
        light = types.SimpleNamespace(states={"X": _state(5, "X")}, cases={"X": []})
        srch = S4.Search4(net, _screen(net), cfg_o, light, "code of the self-check")
        os.makedirs(cfg_o["out"], exist_ok=True)
        try:
            srch.open(68, runs_in_prior=1)
        except S4.InputError as exc:
            assert "is not counted in this run's prior" in str(exc), str(exc)
        else:
            raise AssertionError("Search4.open resumed or ignored a checkpoint whose ledger is not in the prior")
        # run 2's ledger with run 2's checkpoint, declared 2: accepted (prior 78)
        shutil.copyfile(os.path.join(ob, S4.LEDGER_NAME), os.path.join(pdir, S4.LEDGER_NAME))
        prior, info = S4.prior_evaluations4(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=2), net.sha256)
        assert prior == 78 and info["earlier_session4_runs"] == 2
        _expect_refused(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=1), net, "declares 1")
        # an unreadable checkpoint: refused (never silently ignored)
        with open(os.path.join(pdir, "t_checkpoint.npz"), "wb") as f:
            f.write(b"this is not a checkpoint")
        _expect_refused(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=2), net, "cannot be read")
        os.remove(os.path.join(pdir, "t_checkpoint.npz"))
        # a ledger inconsistent with itself (no earlier run counted, but a prior above session 3's): refused
        bad = read_json(os.path.join(pdir, S4.LEDGER_NAME))
        bad[S4.LEDGER_RUNS_KEY] = 0
        write_json(os.path.join(pdir, S4.LEDGER_NAME), bad)
        _expect_refused(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir), net, "not consistent with itself")
        # a ledger that does not record its runs, with a declared number: refused
        bad.pop(S4.LEDGER_RUNS_KEY)
        write_json(os.path.join(pdir, S4.LEDGER_NAME), bad)
        _expect_refused(_small_cfg(oa, bases=("X",), s4_prior_dir=pdir, earlier_runs=2), net, "does not record")
    finally:
        for o in (o1, o2, pdir):
            shutil.rmtree(o, ignore_errors=True)


def _instant_handle(out):
    class _H(object):
        def result(self_inner):
            return out
    return _H()


class _NaNScreen(ST.TorchScreen):
    """A port with a defect (review round 2, R1-R1-M2): NaN on round 0 of every input that has a detection event;
    the zero syndrome stays finite, so stop rule 2 passes in the port (a NaN never counts as a correction)."""

    def logits(self, x):
        out = ST.TorchScreen.logits(self, x)
        ev = np.asarray(x)[:, :2].reshape(len(out), -1).any(axis=1)
        out[ev, :, 0] = np.nan
        return out

    def launch(self, x):
        return _instant_handle(self.logits(x))


class _AllNaNScreen(ST.TorchScreen):
    """A port whose every logit is NaN (the zero syndrome included)."""

    def logits(self, x):
        out = ST.TorchScreen.logits(self, x)
        out[...] = np.nan
        return out

    def launch(self, x):
        return _instant_handle(self.logits(x))


def test_a_screen_with_non_finite_logits_stops_the_session():
    """Review round 2, R1-R1-M2: step 01's port check fails, the search stops with exit 15 in the families (the
    checkpoint is marked and never resumed) and at stop rule 2 (nothing counted)."""
    net = _net(seed=17)
    states = dict((b, _state(3, b)) for b in XZ)
    cfg = S4.make_config(out="unused", d=3, T=3, check_pins=False)
    rep = S4.port_check(net, _NaNScreen(net, device="cpu"), states=states, cfg=cfg)
    assert not rep["passed"] and all(rep["bases"][b]["non_finite_screen_logits"] > 0 for b in XZ), rep["bases"]
    out = _tmp()
    try:
        code, s = S4.run_search4(net, _NaNScreen(net, device="cpu"), _small_cfg(out, bases=("X",)))
        assert code == S4.EXIT_SCREEN_DISAGREES and S4.SCREEN_STOP in str(s.get("error")), (code, s.get("error"))
        assert not s["rule2_violated"]
        det = read_json(os.path.join(out, "t_SCREEN_DISAGREES.json"))
        assert det["candidates"][0]["non_finite_voxels"] > 0 and det["candidates"][0]["non_finite_decisions"] > 0
        assert S4.Search4._read_meta(os.path.join(out, "t_checkpoint.npz"))["stopped_by"] == S4.SCREEN_STOP
        assert read_json(os.path.join(out, S4.LEDGER_NAME))["evaluations_started"] >= 1        # counted, stays counted
        assert read_json(os.path.join(out, "t_summary.json"))["exit_code"] == 15
    finally:
        shutil.rmtree(out, ignore_errors=True)
    out = _tmp()
    try:
        code, s = S4.run_search4(net, _AllNaNScreen(net, device="cpu"), _small_cfg(out, bases=("X",)))
        assert code == S4.EXIT_SCREEN_DISAGREES and not s["rule2_violated"], (code, s.get("error"), s.get("stop_reason"))
        assert os.path.isfile(os.path.join(out, "t_SCREEN_DISAGREES.json"))
        assert not os.path.exists(os.path.join(out, S4.LEDGER_NAME))
        assert s["passes_not_candidates"] == {"rule2_zero_syndrome_f64": 1, "rule2_zero_syndrome_port": 1}
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _raise(exc):
    raise exc


def test_a_defect_or_an_error_during_the_families_is_recorded():
    """Review round 2, R1-R1-m1: a Defect raised during the families stops the search with exit 5 (the checkpoint,
    the summary with its exit code, <tag>_DEFECT.json and the hits found so far are written; the checkpoint resumes);
    any other exception with exit 1 (the same, the traceback in the summary)."""
    net = _net(seed=19)
    orig = S4.Search4.family_a
    for exc_cls, want in ((S4.Defect, S4.EXIT_DEFECT), (RuntimeError, S4.EXIT_ERROR)):
        out = _tmp()
        try:
            S4.Search4.family_a = lambda self, basis, _c=exc_cls: _raise(_c("planted in family A"))
            try:
                code, s = S4.run_search4(net, _screen(net), _small_cfg(out, bases=("X",)))
            finally:
                S4.Search4.family_a = orig
            assert code == want and s["exit_code"] == want and "planted" in str(s.get("error")), (code, s.get("error"))
            disk = read_json(os.path.join(out, "t_summary.json"))
            assert disk["exit_code"] == want and disk["finished"] is False
            meta = S4.Search4._read_meta(os.path.join(out, "t_checkpoint.npz"))
            assert str(meta["stopped_by"]).startswith("defect" if want == S4.EXIT_DEFECT else "error"), meta["stopped_by"]
            assert meta["n"]["X"] > 0 and meta["families"]["D"]["X"]["done"] and not meta["families"]["A"]["X"]["done"]
            assert "note" in read_json(os.path.join(out, "t_hits.json"))
            if want == S4.EXIT_DEFECT:
                assert "during the search" in read_json(os.path.join(out, "t_DEFECT.json"))["when"]
                # the checkpoint of a defect resumes: families S, T and D are not evaluated again
                stored = int(meta["n"]["X"])
                code2, s2 = S4.run_search4(net, _screen(net), _small_cfg(out, bases=("X",)))
                assert s2["finished"] and s2["resume"] == "local checkpoint", (s2.get("error"), s2.get("resume"))
                assert s2["evaluated_in_this_run"] == s2["evaluated_total"] - stored
            else:
                assert "planted" in str(s.get("traceback"))
                assert not os.path.exists(os.path.join(out, "t_DEFECT.json"))
        finally:
            S4.Search4.family_a = orig
            shutil.rmtree(out, ignore_errors=True)


def test_run_all_keeps_the_lists_of_sessions_1_to_3():
    import run_all
    # programmer 2 of session 4 (2026-11-20) registered test_session4 in the same list (the driver's self-checks)
    assert run_all.S4_MODULES == ["test_screen_torch", "test_search4", "test_session4"]
    assert run_all.modules_for([], {}) == (run_all.MODULES, set())
    assert run_all.modules_for(["--session3"], {}) == (run_all.MODULES + run_all.S3_MODULES, set())
    allm = run_all.MODULES + run_all.S3_MODULES + run_all.S4_MODULES
    assert run_all.modules_for(["--session4"], {}) == (allm, set())
    assert run_all.modules_for([], {"IDEA_A_SELFTEST": "4"})[0] == allm
    assert run_all.modules_for(["test_search4"], {}) == (allm, {"test_search4"})
