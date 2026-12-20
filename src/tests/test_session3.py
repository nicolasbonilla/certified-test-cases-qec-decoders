# -*- coding: utf-8 -*-
"""Self-checks of the session-3 driver (session3.py, s3_common.py, transfer.py, rate_sums.py, s3_section4.py),
at d = 3, 5 and 7 with small synthetic networks.  Nothing from NVIDIA is used and no weight file is read.
A few minutes at most on Kaggle.

    the plan's numbers are the code's numbers (40 four-fault cases, 4 hours, d' = 11 and 13, the grid, the
        three p of the sampled rate, one million shots, subsets of size 5, the priors of rule 3)
    the circuit layout: T measurement rounds; round 0, the bulk rounds and the final round have the same
        instructions (names and arguments) at every distance, so "the same position inside the round" means
        the same kind of instruction
    the transfer maps every fault to itself (and every mechanism to itself) when d' = d and the shift is 0,
        and Stim's explanation confirms every image
    a constructed case at d = 5 near the corner (2d, 2d) goes to d = 7 with that corner and coordinates moved
        by 2 (d' - d); one near (0, 0) keeps its coordinates
    an image outside the patch, and a shift onto another instruction, are "not possible"
    translations in time: the allowed shifts keep every fault inside rounds 1..T-1; a shifted fault keeps its
        qubits, Pauli, gate and position, and its detectors move by exactly one round
    F sums: a single set gives prod p_i prod (1 - p_j); the grid has 61 points from 1e-5 to 1e-2; p* and the
        verdict of rule 5(b) on constructed curves
    the ledger guard of rule 3 (prior 121,908 for the Fast model, 0 for the Accurate model, never past 500,000,
        kept across a resume); the checkpoint refuses other code
    the glue of my copy, R4.3 and R4.4 on a network built to fail at d = 3, and the verdict of a hit
    the selection of the cases to transfer; the session-2 inputs, when the code dataset carries them
    round 2 of the review: the prior of rule 3 from an earlier session-3 run (R2-D3); the d = 9 part of rule 5(c)
        (R2-D1); the comparison of the re-evaluation with session 2's flagged list (R2-D7)
    the precisions of 2026-11-19 (PLAN_SESION_3.md section 6): the final round goes to the final round, at the
        level of instructions (d = 9 -> 11 and 13) and of a constructed fault (d = 5 -> 7); rule 5(b) from the
        grid values decided (undecided values, p* "at least", the guard of two zero sums); R4.3 rigorous with
        the 1e-13 version as information (two passes in the ledger) and the budget shared with the fallback"""
from __future__ import annotations

import math
import os
import shutil
import tempfile

import numpy as np

import certify_interval as ci
import circuit
import model
import rate_sums as rs
import s3_common as C
import s3_section4 as s4
import search_multi as sm
import session3
import transfer as tr
from _util import write_json

XZ = ("X", "Z")
_CODES = C.Codes()


def _frame(d, basis):
    return _CODES.frame(d, basis)


def _event_z_net():
    """At d = T = 3: any detection event makes a Z correction on every data qubit (as in test_search_multi)."""
    W1 = np.zeros((1, 4, 3, 3, 3))
    W1[0, 0] = 1.0
    W1[0, 1] = 1.0
    W2 = np.zeros((4, 1, 3, 3, 3))
    W2[0, 0] = 1.0
    return model.Net.from_arrays([(W1, np.zeros(1)), (W2, np.array([-0.5, -1.0, -1.0, -1.0]))])


def _find(frame, pred, exclude=()):
    for m in range(frame.st.n_mech):
        if m in exclude:
            continue
        f = frame.representative_fault(m)
        if pred(f):
            return m
    return None


def _local_fault(frame, region, rounds):
    """A fault whose Pauli product acts on data qubits only, whose gate qubits and Pauli qubits all lie in the
    region, in one of the given rounds (one- or two-qubit channel: Stim's representative may be either)."""
    def pred(f):
        qs = [q for _a, q in f["paulis"]]
        allq = list(f["gate_qubits"]) + qs
        return (bool(qs) and all(frame.kind[q] == "data" for q in qs) and f["round"] in rounds
                and all(region(frame.coords[q]) for q in allq))
    return pred


def _first_pauli_qubit(frame, m):
    return frame.representative_fault(m)["paulis"][0][1]


# ----------------------------------------------------------------------------

def test_the_plan_is_what_the_code_runs():
    assert C.N_FOUR_FAULT_TRANSFERRED == 40 and C.R43_BUDGET_MIN == 240.0
    assert C.TRANSFER_DS == (11, 13) and C.ACCURATE_D == 13 and C.PLAN_D == 9
    assert C.PLAN_PS == (0.006, 0.003) and C.REF_P == 0.006
    assert C.LER_PS == (0.006, 0.004, 0.003) and C.LER_SHOTS == 1000000 and C.PM_SUBSET_SIZE == 5
    assert C.RULE3_CAP == 500000 and C.FAST_PRIOR_EVALUATIONS == 24152 + 97756 == 121908
    assert C.ACCURATE_PRIOR_EVALUATIONS == 0
    assert C.SESSION2_COUNTS == {"X": 283, "Z": 207}
    assert rs.GRID_POINTS == 61 and rs.RULE5B_THRESHOLD == 1e-4 and rs.RULE5B_THRESHOLD_INDEX == 20


def test_the_circuit_layout_is_the_same_at_every_distance():
    for basis in XZ:
        sig = {}
        for d in (3, 5, 7):
            L = tr.CircuitLayout(circuit.build_circuit(d, d, basis, p=0.006), d)
            per = {}
            for (r, pos), k in L.index.items():
                per.setdefault(r, {})[pos] = L.signature(k)
            rounds = [[per[r][i] for i in range(len(per[r]))] for r in range(d + 1)]
            sig[d] = rounds
            for r in range(2, d - 1):
                assert rounds[r] == rounds[1], (basis, d, r)
        for d in (5, 7):
            assert sig[d][0] == sig[3][0] and sig[d][1] == sig[3][1], (basis, d)
            assert sig[d][d - 1] == sig[3][2] and sig[d][d] == sig[3][3], (basis, d)


def test_the_transfer_maps_a_fault_to_itself_when_d_is_the_same():
    for d, step in ((3, 1), (5, 9)):
        for basis in XZ:
            fr = _frame(d, basis)
            results = []
            for m in range(0, fr.st.n_mech, step):
                r = tr.image_of_set(fr, fr, [m], corner_index=None, dround=0)
                assert r["possible"] and r["members"] == [m], (d, basis, m, r["reason"])
                f, g = r["faults"][0], r["image_faults"][0]
                assert f == g, (d, basis, m)
                results.append(r)
            bad, _listed = tr.confirm_with_explanation(fr, results)
            assert bad == 0, (d, basis, bad)
            # every corner: a translation by zero rounds at the same distance is the identity
            for ci_ in range(4):
                r = tr.image_of_set(fr, fr, [0, 1], corner_index=ci_, dround=0)
                assert r["possible"] and r["members"] == [0, 1]


def test_a_constructed_case_at_d5_goes_to_d7_with_the_right_corner_and_coordinates():
    for basis in XZ:
        src, dst = _frame(5, basis), _frame(7, basis)
        near_far = lambda c: c[0] >= 6 and c[1] >= 6
        m1 = _find(src, _local_fault(src, near_far, (1, 2, 3)))
        assert m1 is not None, basis
        q1 = _first_pauli_qubit(src, m1)
        m2 = _find(src, lambda f: _local_fault(src, near_far, (1, 2, 3))(f) and f["paulis"][0][1] != q1, exclude=(m1,))
        assert m2 is not None, basis
        r = tr.image_of_set(src, dst, [m1, m2])
        assert r["corner_index"] == 3 and r["corner"] == "(2d,2d)", r
        assert r["possible"], r["reason"]
        for f, g in zip(r["faults"], r["image_faults"]):
            assert len(f["gate_qubits"]) == len(g["gate_qubits"])
            for a, b in zip(f["gate_qubits"], g["gate_qubits"]):
                assert b["coords"] == [a["coords"][0] + 4, a["coords"][1] + 4] and a["kind"] == b["kind"], (a, b)
            assert [t[0] for t in f["pauli"].split()] == [t[0] for t in g["pauli"].split()]
            assert f["round"] == g["round"] and f["gate"] == g["gate"] and f["args"] == g["args"]
            assert f["position_in_round"] == g["position_in_round"]
        bad, _l = tr.confirm_with_explanation(dst, [r])
        assert bad == 0
        near_origin = lambda c: c[0] <= 4 and c[1] <= 4
        m3 = _find(src, _local_fault(src, near_origin, (1, 2, 3)))
        assert m3 is not None, basis
        r = tr.image_of_set(src, dst, [m3])
        assert r["corner_index"] == 0 and r["possible"], r
        for a, b in zip(r["faults"][0]["gate_qubits"], r["image_faults"][0]["gate_qubits"]):
            assert a["coords"] == b["coords"] and a["kind"] == b["kind"]


def test_not_possible_outside_the_patch_and_onto_another_instruction():
    for basis in XZ:
        src, dst = _frame(7, basis), _frame(5, basis)
        far = lambda c: c[0] >= 11 and c[1] >= 11
        # round 2 (R2-D5): rounds 1-3 are bulk rounds at d = 7 AND at d = 5 (round 4 is d = 5's final round), so
        # the instruction check passes and the reason can only be the qubits
        m = _find(src, _local_fault(src, far, (1, 2, 3)))
        assert m is not None, basis
        r = tr.image_of_set(src, dst, [m], corner_index=0)
        assert not r["possible"] and "outside the patch" in r["reason"], r
        fr = _frame(5, basis)
        m0 = _find(fr, lambda f: f["round"] == 0 and f["position"] == 1)
        if m0 is not None:
            r = tr.image_of_set(fr, fr, [m0], corner_index=0, dround=1)
            assert not r["possible"] and "different gate" in r["reason"], r


def test_translations_in_time_keep_the_faults_inside_and_change_nothing_else():
    for rounds, T in (([2, 3], 9), ([0, 1], 9), ([8], 9), ([1, 8], 9), ([3], 5)):
        sh = s4.allowed_shifts(rounds, T)
        assert 0 not in sh
        for dr in sh:
            assert all(1 <= r + dr <= T - 1 for r in rounds), (rounds, dr)
        lo, hi = 1 - min(rounds), T - 1 - max(rounds)
        assert sh == [dr for dr in range(lo, hi + 1) if dr != 0]
    assert s4.allowed_shifts([1, 8], 9) == []
    for basis in XZ:
        fr = _frame(5, basis)
        lay = fr.st.layout
        found = 0
        for m in range(fr.st.n_mech):
            f = fr.representative_fault(m)
            dets = fr.st.ref.dets[m]
            if f["round"] != 2 or not dets or any(bool(lay["readout"][k]) or not (2 <= int(lay["round"][k]) <= 3)
                                                  for k in dets):
                continue
            r = tr.image_of_set(fr, fr, [m], corner_index=0, dround=1)
            assert r["possible"], (basis, m, r["reason"])
            a, b = r["faults"][0], r["image_faults"][0]
            assert b["round"] == a["round"] + 1 and b["position_in_round"] == a["position_in_round"]
            assert b["gate"] == a["gate"] and b["args"] == a["args"] and b["pauli"] == a["pauli"]
            assert b["gate_qubits"] == a["gate_qubits"]
            im = r["members"][0]
            before = sorted((int(lay["kind"][k]), int(lay["stab"][k]), int(lay["round"][k]) + 1) for k in dets)
            after = sorted((int(lay["kind"][k]), int(lay["stab"][k]), int(lay["round"][k])) for k in fr.st.ref.dets[im])
            assert before == after, (basis, m, before, after)
            assert fr.st.ref.obs[m] == fr.st.ref.obs[im]
            found += 1
            if found >= 12:
                break
        assert found >= 3, (basis, found)


def test_the_sums_the_grid_and_p_star():
    g = rs.grid()
    assert len(g) == 61
    assert abs(g[0] - 1e-5) <= 1e-17 and abs(g[60] - 1e-2) <= 1e-14 and abs(g[20] - 1e-4) <= 1e-16
    ratios = [g[k + 1] / g[k] for k in range(60)]
    assert max(ratios) - min(ratios) < 1e-12 and abs(ratios[0] - 10.0 ** 0.05) < 1e-12
    rng = np.random.default_rng(5)
    p = rng.uniform(1e-5, 2e-2, size=40)
    lp, l1m, L_all = rs.mechanism_logs(p)
    for W in ([3], [0, 7, 11], [1, 2, 3, 4, 5]):
        direct = math.prod(float(p[i]) for i in W) * math.prod(1.0 - float(p[j]) for j in range(40) if j not in W)
        v = math.exp(rs.log_prob_of_set(lp, l1m, L_all, W))
        assert abs(v - direct) <= 1e-12 * direct, (W, v, direct)
        F, logF = rs.F_curve([[rs.log_prob_of_set(lp, l1m, L_all, W)]])
        assert abs(F[0] - direct) <= 1e-12 * direct
    two = [rs.log_prob_of_set(lp, l1m, L_all, [0]), rs.log_prob_of_set(lp, l1m, L_all, [1])]
    assert abs(math.exp(rs.logsumexp(two)) - (math.exp(two[0]) + math.exp(two[1]))) <= 1e-12 * math.exp(rs.logsumexp(two))
    try:
        rs.log_prob_of_set(lp, l1m, L_all, [2, 2])
        raise AssertionError("a repeated mechanism was accepted")
    except ValueError:
        pass
    # constructed curves: F_pipe = A p^3, F_PM = B p^5, crossing at sqrt(A / B)
    for pc in (3e-5, 1e-4, 2.2e-4, 5e-3, 2e-2):
        A, B = 1.0, 1.0 / pc ** 2
        lpipe = [math.log(A) + 3 * math.log(x) for x in g]
        lpm = [math.log(B) + 5 * math.log(x) for x in g]
        k, v = rs.p_star(g, lpipe, lpm)
        want = max([i for i, x in enumerate(g) if A * x ** 3 >= B * x ** 5 * (1 + 1e-12)] or [None])
        if want is not None and k is not None:
            assert abs(k - want) <= 1, (pc, k, want)
        verdict = rs.rule5b(g, lpipe, lpm, 3, 5)
        assert verdict["holds"] == (k is not None and k > 20), (pc, verdict)
    assert rs.rule5b(g, [float("-inf")] * 61, [0.0] * 61, 0, 5)["holds"] is False
    assert rs.rule5b(g, [0.0] * 61, [float("-inf")] * 61, 4, 0)["holds"] is None
    assert rs.rule5b(g, [-5.0] * 61, [-1.0] * 61, 4, 5)["holds"] is False
    assert rs.rule5b(g, [-1.0] * 20 + [-9.0] * 41, [-5.0] * 61, 4, 5)["p_star_index"] == 19
    fit = rs.fit_power_law([0.006, 0.004, 0.003], [3e-3 * (q / 0.006) ** 5 for q in (0.006, 0.004, 0.003)], [10 ** 6] * 3)
    assert abs(fit["free_exponent"] - 5.0) < 1e-9 and abs(fit["A_fixed_exponent"] - 3e-3 / 0.006 ** 5) < 1e-6 * fit["A_fixed_exponent"]


def test_the_ledger_guard_and_the_checkpoint():
    tmp = tempfile.mkdtemp(prefix="ideaA_s3_test_")
    try:
        L = C.ledger(tmp, "fast")
        assert L.allowance() == 500000 - 121908
        L.start(L.allowance() - 3)
        L2 = C.ledger(tmp, "fast")                      # a resume reads the same count
        assert L2.allowance() == 3 and L2.started == 500000 - 121908 - 3
        L2.start(3)
        try:
            L2.start(1)
            raise AssertionError("the guard let the Fast model pass 500,000")
        except AssertionError as exc:
            assert "BUDGET GUARD" in str(exc)
        A = C.ledger(tmp, "accurate")
        assert A.allowance() == 500000 and C.ledger_text(A)["prior_evaluations"] == 0
        try:
            sm.Ledger(os.path.join(tmp, "s3_rule3_ledger_fast.json"), C.FAST_SHA256, C.RULE3_CAP, 0)
            raise AssertionError("a ledger with another prior was accepted")
        except RuntimeError:
            pass
        path = os.path.join(tmp, "ck.json")
        ck = C.Checkpoint(path, "fp1")
        ck.items["a"] = {"x": 1}
        ck.extra["r43_seconds"] = 2.5
        ck.save()
        ck2 = C.Checkpoint(path, "fp1")
        assert ck2.resumed and ck2.items == {"a": {"x": 1}} and ck2.extra["r43_seconds"] == 2.5
        try:
            C.Checkpoint(path, "fp2")
            raise AssertionError("a checkpoint of other code was accepted")
        except C.InputError:
            pass
        ck3 = C.Checkpoint(path, "fp2", restart=True)
        assert not ck3.resumed and not ck3.items and not os.path.isfile(path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_my_copy_r43_r44_and_the_verdict_on_a_network_built_to_fail():
    tmp = tempfile.mkdtemp(prefix="ideaA_s3_test_")
    try:
        net = _event_z_net()
        ci.register("s3test", net)
        codes = C.Codes()
        st = codes.state(3, "X")
        L = sm.Ledger(os.path.join(tmp, "led.json"), "test", 1000, 0)
        sets = [(0, 3), (1, 5), (2, 7, 9), (4,)]
        ev = C.my_copy(net, st, sets, L)
        assert L.started == len(sets)
        assert ev["logits"].shape == (len(sets), 4, 3, 3, 3)
        n_hits = 0
        for k in range(len(sets)):
            before = L.started
            r = C.r43("s3test", st, ev, k, L)
            assert r["holds"] in (True, False) and r["f64_logits_inside"] is True
            # plan section 6 (2026-11-19): the verdict is the rigorous certificate, the 1e-13 one is information;
            # both interval passes are counted in the ledger
            assert r["r43_backend"] in ("gmpy2", "mpmath_iv") and r["rigorous"]["backend"] == r["r43_backend"]
            assert r["bounds"]["rigorous_backend"] == r["r43_backend"] and "assumes nothing" in r["bounds"]["assumption"]
            assert r[C.R43_INFO_KEY] in (True, False) and L.started == before + 2
            assert r["numpy_1e13_information"]["agrees_with_the_verdict"] is True, r["numpy_1e13_information"]
            for p in C.PLAN_PS:
                v = C.r44(codes.oracle(3, "X", p), ev, k)
                assert v["decided"] is True and v["holds"] in (True, False)
                hit = bool(ev["per_p"][C.pk(p)]["hit"][k])
                n_hits += int(hit)
                if v["holds"]:
                    assert hit, "R4.4 holds only where the pipeline fails and PyMatching alone succeeds"
                steps = [("hit", hit), ("R4.2", True), ("R4.3", r["holds"]), ("R4.4", v["holds"])]
                out = C.verdict(steps)
                assert out["verdict"] == ("demonstrated" if (hit and r["holds"] and v["holds"]) else "not demonstrated")
        assert n_hits > 0
        assert L.started == 3 * len(sets)
        # the budget shared by the session with the fallback: once spent, R4.3 is 'not decided' and nothing is counted
        B = C.R43SharedBudget(tmp, 0.001)
        assert B.d["budget_min"] == 0.001 and not B.exhausted()
        r = C.r43("s3test", st, ev, 0, L, budget=B, category="d9_3fault")
        assert B.d["certificates"]["d9_3fault"] == 1 and B.d["spent_s"]["d9_3fault"] > 0.0
        B.spend("d9_3fault", 1.0)
        B2 = C.R43SharedBudget(tmp, 240.0)                 # a later step keeps the budget the first one set
        assert B2.d["budget_min"] == 0.001 and B2.exhausted() and B2.remaining_s() < 0
        before = L.started
        r = C.r43("s3test", st, ev, 0, L, budget=B2, category="translations")
        assert r["holds"] is None and "budget" in r["reason"] and L.started == before
        assert C.numpy_1e13_counts([{"holds": True, C.R43_INFO_KEY: False}, {"holds": None, C.R43_INFO_KEY: None},
                                    {"holds": False, C.R43_INFO_KEY: False}])["rigorous_holds_1e13_fails"] == 1
        assert C.verdict([("a", True), ("b", None)])["verdict"] == "not decided"
        assert C.verdict([("a", False), ("b", None)]) == {"verdict": "not demonstrated", "failing_steps": ["a"],
                                                          "undecided_steps": ["b"]}
        pa = C.pm_alone(st, [(0, 1, 2, 3, 4)])
        v = C.pm_r44(codes.oracle(3, "X", 0.006), pa["dets"][0], int(pa["obs"][0]))
        assert v["decided"] in (True, False) and "holds" in v
        n_on, _z = C.zero_syndrome(net, 3, "X")
        assert n_on == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_selection_of_the_cases_to_transfer():
    hits = []
    for i in range(60):
        n = 3 if i % 13 == 0 else 4
        hits.append({"id": "X:%d" % i, "order": i, "n_faults": n, "demonstrated_at_some_p": i % 4 != 1})
    sel = session3.select_cases(list(reversed(hits)))
    three = [h for h in hits if h["n_faults"] == 3 and h["demonstrated_at_some_p"]]
    four = [h for h in hits if h["n_faults"] == 4 and h["demonstrated_at_some_p"]][:40]
    assert [h["id"] for h in sel] == [h["id"] for h in three + four]
    assert len([h for h in sel if h["n_faults"] == 4]) == 40


def test_rule5b_from_the_grid_values_decided():
    """Plan section 6 (2026-11-19, COORD-2): rate_sums.rule5b_each_grid_value on constructed grid values."""
    g = rs.grid()
    ks = list(range(61))
    ninf = float("-inf")

    def pts(fn, n_pipe=3, n_pm=5, skip=()):
        out = {}
        for k in ks:
            if k in skip:
                continue
            a, b = fn(k)
            out[k] = {"log_F_pipe": a, "log_F_PM": b, "n_pipe": n_pipe, "n_pm": n_pm}
        return out

    assert rs.classify_value({"log_F_pipe": -1.0, "log_F_PM": -2.0, "n_pipe": 1, "n_pm": 1}) == "ge"
    assert rs.classify_value({"log_F_pipe": -3.0, "log_F_PM": -2.0, "n_pipe": 1, "n_pm": 1}) == "lt"
    assert rs.classify_value({"log_F_pipe": ninf, "log_F_PM": -2.0, "n_pipe": 0, "n_pm": 1}) == "lt"
    assert rs.classify_value({"log_F_pipe": -1.0, "log_F_PM": ninf, "n_pipe": 1, "n_pm": 0}) == "no_pm"
    assert rs.classify_value({"log_F_pipe": ninf, "log_F_PM": ninf, "n_pipe": 0, "n_pm": 0}) == "both_zero"
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -12.0) if k <= 25 else (-10.0, -8.0)))
    assert v["holds"] is True and v["p_star_index"] == 25 and v["p_star_is"] == "exact" and v["n_undecided"] == 0, v
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -8.0)))
    assert v["holds"] is False and v["p_star_index"] is None and v["counts"]["lt"] == 61, v
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -12.0) if k == 20 else (-10.0, -8.0)))
    assert v["holds"] is False and v["p_star_index"] == 20 and v["p_star_is"] == "exact", v
    # an undecided value above 1e-4 and no 'ge': not decided; with a 'ge' above 1e-4 it holds, p* 'at least'
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -8.0), skip=(40,)))
    assert v["holds"] is None and v["undecided_indices"] == [40] and v["n_undecided"] == 1, v
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -12.0) if k <= 30 else (-10.0, -8.0), skip=(50,)))
    assert v["holds"] is True and v["p_star_index"] == 30 and v["p_star_is"] == "at least", v
    # highest first, cut after index 41: the values 0..40 are undecided, rule 5(b) is decided only by a 'ge'
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -8.0), skip=tuple(range(41))))
    assert v["holds"] is None and v["n_decided"] == 20 and v["n_undecided"] == 41, v
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, -12.0) if k == 45 else (-10.0, -8.0), skip=tuple(range(41))))
    assert v["holds"] is True and v["p_star_index"] == 45 and v["p_star_is"] == "exact", v
    # no PyMatching set certified: no comparison; both sums zero: the guard (0 >= 0 is not counted)
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (-10.0, ninf), n_pm=0))
    assert v["holds"] is None and v["p_star_index"] is None and v["counts"]["no_pm"] == 61, v
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (ninf, ninf), n_pipe=0, n_pm=0))
    assert v["holds"] is None and v["p_star_index"] is None and v["counts"]["both_zero"] == 61, v
    v = rs.rule5b_each_grid_value(g, pts(lambda k: (ninf, -8.0), n_pipe=0))
    assert v["holds"] is False, v
    assert "only the sets evaluated and certified" in rs.SUMS_NOTE and v["note"] == rs.SUMS_NOTE
    assert rs.rule5b(g, [0.0] * 61, [-1.0] * 61, 1, 1)["note"] == rs.INFO_CURVES_NOTE
    assert s4.GRID_ORDER[0] == 60 and s4.GRID_ORDER[-1] == 0 and len(s4.GRID_ORDER) == 61


def test_the_final_round_goes_to_the_final_round():
    """Plan section 6 (2026-11-19, the author's decision; COORD-1): a fault in the final round of the d = 9 circuit
    maps to the final round of the d' circuit; every other round keeps its number.  At the level of instructions,
    for d = 9 -> 11 and 13 and both bases: the instruction at (map_round(r), position) of the d' circuit has the
    same name and arguments as the one at (r, position) of d = 9, for every instruction; without the precision,
    round 8 of d = 9 (its final round) would meet a bulk round of d'.  A constructed final-round fault at d = 5
    maps to round 6 of d = 7 and to a mechanism there."""
    assert tr.map_round(8, 9, 11) == 10 and tr.map_round(9, 9, 11) == 11 and tr.map_round(8, 9, 13) == 12
    assert tr.map_round(7, 9, 11) == 7 and tr.map_round(0, 9, 13) == 0 and tr.map_round(1, 9, 11) == 1
    assert tr.map_round(8, 9, 9) == 8 and tr.map_round(5, 9, 9, 1) == 6 and tr.map_round(8, 9, 9, -1) == 7
    for basis in XZ:
        per = {}
        for d in (9, 11, 13):
            L = tr.CircuitLayout(circuit.build_circuit(d, d, basis, p=0.006), d)
            rounds = {}
            for (r, pos), k in L.index.items():
                rounds.setdefault(r, {})[pos] = L.signature(k)
            per[d] = rounds
        for d2 in (11, 13):
            for r, row in per[9].items():
                r2 = tr.map_round(r, 9, d2)
                assert sorted(per[d2][r2]) == sorted(row), (basis, d2, r, r2)
                for pos, sig in row.items():
                    assert per[d2][r2][pos] == sig, (basis, d2, r, r2, pos, sig, per[d2][r2][pos])
            assert per[d2][8] != per[9][8], (basis, d2)           # the literal reading would land on a bulk round
    for basis in XZ:
        src, dst = _frame(5, basis), _frame(7, basis)
        k = src.layout.index[(4, 0)]                              # round T-1 = 4, position 0: the data measurement error
        name, args = src.layout.signature(k)
        assert name in ("X_ERROR", "Z_ERROR"), (basis, name)
        q = [t for t in src.layout.qubit_targets(k) if src.kind[t] == "data" and max(src.coords[t]) <= 4][0]
        f = {"round": 4, "position": 0, "gate": name, "args": args, "gate_qubits": [q], "paulis": [(name[0], q)]}
        img, why = tr.image_fault(f, src, dst, 0, 0)
        assert img is not None and img["round"] == 6 and img["position"] == 0 and img["gate"] == name, (basis, why)
        k_lit = dst.layout.index[(4, 0)]                          # the literal reading: round 4 of d = 7, a bulk round
        assert not (dst.layout.signature(k_lit) == (name, args)
                    and img["gate_qubits"][0] in dst.layout.qubit_targets(k_lit)), basis
        mech, why = dst.mechanism_of(img["offset"], img["paulis"])
        assert mech is not None, (basis, why)


def test_the_prior_of_rule_3_from_an_earlier_session3_run():
    """Round 2 (R2-D3): an earlier run's ledger in session3_prior/ is added to the prior; a bad one is refused."""
    tmp = tempfile.mkdtemp(prefix="ideaA_s3_test_")
    try:
        prior_dir, out = os.path.join(tmp, "session3_prior"), os.path.join(tmp, "out")
        os.makedirs(prior_dir)
        os.makedirs(out)
        assert C.prior_evaluations("fast", None)[0] == 121908 and C.prior_evaluations("fast", prior_dir)[0] == 121908
        earlier = {"weights_sha256": C.FAST_SHA256, "cap": 500000, "prior_evaluations": 121908, "evaluations_started": 1234}
        write_json(os.path.join(prior_dir, "s3_rule3_ledger_fast.json"), earlier)
        prior, info = C.prior_evaluations("fast", prior_dir)
        assert prior == 121908 + 1234 and info["earlier_session3_evaluations"] == 1234 and info["sessions_1_2"] == 121908
        assert C.ledger(out, "fast", prior_dir).allowance() == 500000 - 121908 - 1234
        assert C.prior_evaluations("accurate", prior_dir)[0] == 0
        for bad in (dict(earlier, prior_evaluations=100), dict(earlier, weights_sha256=C.ACCURATE_SHA256),
                    dict(earlier, cap=600000), dict(earlier, evaluations_started=-1),
                    dict(earlier, evaluations_started=500000)):
            write_json(os.path.join(prior_dir, "s3_rule3_ledger_fast.json"), bad)
            try:
                C.prior_evaluations("fast", prior_dir)
            except C.InputError:
                continue
            raise AssertionError("an unusable earlier ledger was accepted: %r" % (bad,))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_d9_part_of_rule_5c_and_the_comparison_with_the_flagged_list():
    """Round 2: R2-D1 (the d = 9 part of rule 5(c) can be 'not decided') and R2-D7 (the re-evaluation against
    session 2's flagged list)."""
    import s3_summary

    def hit(n, demo, verdicts):
        return {"n_faults": n, "demonstrated_at": demo, "per_p": dict((q, {"verdict": v}) for q, v in verdicts)}

    nd, nn = "not decided", "not demonstrated"
    assert s3_summary.d9_three_fault_part(None) is None
    assert s3_summary.d9_three_fault_part({"complete": False, "hits": []}) is None
    s1 = {"complete": True, "hits": [hit(3, [], [("0.006", nd), ("0.003", nn)]), hit(4, ["0.006"], [("0.006", "demonstrated")])]}
    assert s3_summary.d9_three_fault_part(s1) is None
    s1["hits"][0] = hit(3, [], [("0.006", nn), ("0.003", nn)])
    assert s3_summary.d9_three_fault_part(s1) is False
    s1["hits"].append(hit(3, ["0.003"], [("0.006", nn), ("0.003", "demonstrated")]))
    assert s3_summary.d9_three_fault_part(s1) is True
    ev = {"X": {"dets": np.array([[1, 1, 0, 0]], dtype=np.uint8), "obs": np.array([1], dtype=np.uint8),
                "residual": np.array([[0, 1, 0, 0]], dtype=np.uint8), "margin": np.array([0.123456789012])}}
    f = {"symptom_weight": 2, "residual_weight": 1, "margin_f64": float("%.9g" % 0.123456789012), "obs": 1}
    hits = [{"id": "X:0", "session2_flagged": f}]
    out = session3._compare_with_flagged(hits, ev, {"X:0": ("X", 0)})
    assert out["symptom_weight_and_obs_equal_for_all"] and out["residual_weight_differs"] == 0
    assert out["margin_differs_beyond_9_digits"] == 0, out
    hits[0]["session2_flagged"] = dict(f, residual_weight=2, margin_f64=0.1235)
    out = session3._compare_with_flagged(hits, ev, {"X:0": ("X", 0)})
    assert out["residual_weight_differs"] == 1 and out["margin_differs_beyond_9_digits"] == 1, out
    for bad in (dict(f, symptom_weight=3), dict(f, obs=0)):
        hits[0]["session2_flagged"] = bad
        try:
            session3._compare_with_flagged(hits, ev, {"X:0": ("X", 0)})
        except C.InputError:
            continue
        raise AssertionError("a different symptom weight or observable flip was accepted: %r" % (bad,))


def test_the_grid_step_on_a_tiny_universe_at_d3():
    """Round 3 (R1-R1r2-m2, R2-R2r2-M3, R2-R2r2-m2, R2-R2r2-m7): the code of step 08 (_universe, _evaluate_value,
    _points, _errors_by_kind, rule5b_each_grid_value) and step 07's check at the grid values (grid_hits) on a tiny
    universe at d = 3 and one grid value.  Pipeline side: single mechanisms with s' = s and pre_L = 1 (R4.4 then
    holds iff PyMatching decodes s right by more than delta) or pre_L = 0 (it never holds); PyMatching side: three
    sets of 5 mechanisms."""
    codes = C.Codes()
    g = rs.grid()
    k = 50
    s4d = {"pipeline_sets": [], "pymatching_sets": []}
    for b in XZ:
        st = codes.state(3, b)
        n = 0
        for m in range(st.n_mech):
            dets, obs = C.dets_obs(st, [(m,)])
            evs = [int(e) for e in np.flatnonzero(dets[0])]
            if not evs:
                continue
            for pre in (1, 0):
                gi = {"events_s": evs, "events_sp": list(evs), "obs": int(obs[0]), "pre_L": pre}
                s4d["pipeline_sets"].append({"key": "%s:%04d:%d" % (b, m, pre), "basis": b, "members": [m], "family": "A",
                                             "in_grid_universe": True, "grid_input": gi})
            n += 1
            if n >= 20:
                break
        s4d["pipeline_sets"].append({"key": "%s:zz" % (b,), "basis": b, "members": [0], "in_grid_universe": False,
                                     "grid_input": None})
        for start in (0, 5, 10):
            mem = list(range(start, start + 5))
            dd, oo = circuit.symptom_xor(st.ref, mem)
            s4d["pymatching_sets"].append({"key": "%s:pm%02d" % (b, start), "basis": b, "members": mem,
                                           "in_grid_universe": True,
                                           "grid_input": {"events_s": [int(e) for e in np.flatnonzero(dd)],
                                                          "obs": int(oo[0])}})
    U = s4._universe(s4d)
    tmp = tempfile.mkdtemp(prefix="ideaA_s3_test_")
    try:
        ck = C.Checkpoint(os.path.join(tmp, "gck.json"), "fp")
        clock = C.Clock(0)
        n_one = 0
        for b in XZ:
            keys = [it["key"] for it in U[b]["pipe"]]
            assert keys == sorted(keys) and not any(kk.endswith(":zz") for kk in keys) and len(U[b]["pm"]) == 3
            r = s4._evaluate_value(g[k], k, b, U[b], codes, clock, d=3)
            for key in ("pipe_marks", "pm_marks", "n_pipe", "n_pm", "log_F_pipe", "log_F_PM", "reasons",
                        "certified_but_pymatching_decoding_disagrees", "discretisation", "dem_check_ok",
                        "n_pipe_hit_at_p_in_my_copy", "n_pm_fails_at_p"):
                assert key in r, key
            assert len(r["pipe_marks"]) == len(U[b]["pipe"]) and len(r["pm_marks"]) == len(U[b]["pm"])
            assert set(r["pipe_marks"]) <= set("10-") and set(r["pm_marks"]) <= set("10-"), r
            assert r["n_pipe"] == r["pipe_marks"].count("1") and r["n_pm"] == r["pm_marks"].count("1")
            assert r["certified_but_pymatching_decoding_disagrees"] == 0 and not r.get("error")
            assert r["dem_check_ok"] is not False
            hits = s4.grid_hits(b, U[b]["pipe"], [k], clock, d=3)
            for i, it in enumerate(U[b]["pipe"]):
                if it["pre_L"] == 0:
                    assert r["pipe_marks"][i] != "1", it             # it would need PyMatching right and wrong on s
                if r["pipe_marks"][i] == "1":
                    assert hits[i] == [k], (it, hits[i])               # counted only where my copy's decoding fails
            lp, l1m, L_all = s4._mechanism_logs_at(codes, b, g[k], d=3)
            want = rs.logsumexp([rs.log_prob_of_set(lp, l1m, L_all, it["members"])
                                 for i, it in enumerate(U[b]["pipe"]) if r["pipe_marks"][i] == "1"])
            assert want == r["log_F_pipe"] or abs(want - r["log_F_pipe"]) <= 1e-12 * abs(want), (want, r["log_F_pipe"])
            n_one += r["n_pipe"]
            r.update({"k": k, "p": g[k], "basis": b})
            ck.items["gv:%s:%d" % (b, k)] = r
        assert n_one > 0, "no single fault at d = 3 was certified as decoded right by more than delta"
        points, rows = s4._points(ck, g)
        assert list(points) == [k]
        row = [x for x in rows if x["k"] == k][0]
        assert row["decided"] and row["comparison"] in ("ge", "lt", "no_pm", "both_zero"), row
        assert row["per_basis"]["X"]["pipe_marks"] == ck.items["gv:X:%d" % (k,)]["pipe_marks"]
        assert sum(1 for x in rows if not x["decided"]) == 60
        v = rs.rule5b_each_grid_value(g, points)
        assert v["n_decided"] == 1 and v["n_undecided"] == 60, v
        assert s4._errors_by_kind(rows) == ({}, [])
        # a grid value with an error (here: a certificate that contradicts the decoding) is undecided, counted by kind
        ck.items["gv:Z:%d" % (k,)] = dict(ck.items["gv:Z:%d" % (k,)], error="constructed",
                                          error_kind="certificate_contradicts_decoding")
        points, rows = s4._points(ck, g)
        kinds, listed = s4._errors_by_kind(rows)
        assert points == {} and kinds == {"certificate_contradicts_decoding": 1} and len(listed) == 1, (kinds, listed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_step07_translations_and_the_graceful_end_of_r43():
    """Round 3 (R1-R1r2-m2, R1-R1r2-M1, R2-R2r2-M1): _translations / _distinct at d = 5 (fixed order, kept on a
    resume) and _certify_translations at d = 3: with less than its reserve left, no certificate is started and the
    cut is recorded (nothing counted); with time, every translation gets R4.3 (my copy again plus two interval
    passes each in the ledger); with the shared budget spent, nothing is started."""
    tmp = tempfile.mkdtemp(prefix="ideaA_s3_test_")
    try:
        fr = _frame(5, "X")
        lay = fr.st.layout
        m = None
        for mm in range(fr.st.n_mech):
            f = fr.representative_fault(mm)
            dets = fr.st.ref.dets[mm]
            if f["round"] == 2 and dets and all(not bool(lay["readout"][kk]) for kk in dets):
                m = mm
                break
        assert m is not None
        ck = C.Checkpoint(os.path.join(tmp, "ck.json"), "fp")
        sources = [("S0", [m])]
        s4._translations(fr, sources, ck, "tp", 5)
        assert sorted(kk for kk in ck.items if kk.startswith("tp:S0:")) == ["tp:S0:-1", "tp:S0:1", "tp:S0:2"]
        out, counts, not_possible = s4._distinct(ck, "tp", sources, "X", {s4._key("X", [m])})
        assert counts["translations attempted"] == 3 and len(out) + len(not_possible) <= 3
        assert all(sk != s4._key("X", [m]) for sk, _k, _mm in out)
        before = dict(ck.items)
        s4._translations(fr, sources, ck, "tp", 5)                 # a resume computes nothing again
        assert ck.items == before
        assert s4._distinct(ck, "tp", sources, "X", {s4._key("X", [m])})[0] == out
        # R4.3 of translations at d = 3 (the network built to fail), cut and not cut
        net = _event_z_net()
        ci.register("s3test", net)
        codes = C.Codes()
        st = codes.state(3, "X")
        L = sm.Ledger(os.path.join(tmp, "led.json"), "test", 10000, 0)
        sets = [(0, 3), (1, 5), (2, 7, 9)]
        ev = C.my_copy(net, st, sets, L)
        keys = []
        for j, mm in enumerate(sets):
            sk = s4._key("X", mm)
            keys.append(sk)
            ck.items["tpe:" + sk] = {"members": list(mm), "per_p": {}, "grid_input": s4._events_of(ev, j)}
        groups = [("X", "a hit at 0.006 or 0.003", keys)]
        n0 = L.started
        clk = C.Clock(C.S4_R43_RESERVE_MIN / 2.0)
        cut, spent = s4._certify_translations(groups, ck, codes, net, "s3test", L, None, clk, clk.signal_only(), d=3)
        assert cut and "less than" in cut and not spent and L.started == n0, (cut, spent, L.started)
        assert all("r43" not in ck.items["tpe:" + sk] for sk in keys)
        clk = C.Clock(0)
        cut, spent = s4._certify_translations(groups, ck, codes, net, "s3test", L, None, clk, clk.signal_only(), d=3)
        assert cut is None and not spent
        assert all(ck.items["tpe:" + sk]["r43"]["holds"] in (True, False) for sk in keys)
        assert L.started == n0 + len(sets) + 2 * len(sets), L.started
        for sk in keys:
            del ck.items["tpe:" + sk]["r43"]
        B = C.R43SharedBudget(tmp, 0.001)
        B.spend("d9_3fault", 1.0)
        n1 = L.started
        cut, spent = s4._certify_translations(groups, ck, codes, net, "s3test", L, B, clk, clk.signal_only(), d=3)
        assert cut is None and spent is True and L.started == n1
        assert C.Clock(0).signal_only().remaining_min() == float("inf")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_r43_budget_is_enforced_inside_a_certificate():
    """Round 3 (R1-R1r2-m4, R2-R2r2-m3): a certificate that starts with a few microseconds of R4.3's budget left
    stops at its first check between library calls: 'not reached', its rigorous pass stays counted, its seconds are
    spent; with no budget left nothing is evaluated."""
    tmp = tempfile.mkdtemp(prefix="ideaA_s3_test_")
    try:
        net = _event_z_net()
        ci.register("s3test", net)
        codes = C.Codes()
        st = codes.state(3, "X")
        L = sm.Ledger(os.path.join(tmp, "led.json"), "test", 1000, 0)
        ev = C.my_copy(net, st, [(0, 3), (1, 5)], L)
        B = C.R43SharedBudget(tmp, 1e-7)                       # 6 microseconds
        n0 = L.started
        r = C.r43("s3test", st, ev, 0, L, budget=B, category="d9_3fault")
        assert r["holds"] is None and "ran out during the certificate" in r["reason"], r
        assert L.started == n0 + 1 and B.d["certificates"]["d9_3fault"] == 1 and B.exhausted()
        n1 = L.started
        r = C.r43("s3test", st, ev, 1, L, budget=B, category="d9_3fault")
        assert r["holds"] is None and "spent" in r["reason"] and L.started == n1
        r = C.r43("s3test", st, ev, 1, L, budget_left_s=1e-6)
        assert r["holds"] is None and "ran out during the certificate" in r["reason"] and L.started == n1 + 1, r
        r = C.r43("s3test", st, ev, 1, L, budget_left_s=0.0)
        assert r["holds"] is None and L.started == n1 + 1
        r = C.r43("s3test", st, ev, 1, L, budget_left_s=3600.0)
        assert r["holds"] in (True, False) and L.started == n1 + 3
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_no_of_rule_5a_or_5c_needs_the_whole_selection():
    """Round 3 (R2-R2r2-M5): s3_summary.selection_completeness on constructed section-1 results."""
    import s3_summary
    D, N, U = "demonstrated", "not demonstrated", "not decided"

    def h(i, n, verdicts):
        demo = [q for q, v in verdicts if v == D]
        return {"id": "X:%d" % i, "order": i, "n_faults": n, "demonstrated_at": demo, "demonstrated_at_some_p": bool(demo),
                "per_p": dict((q, {"verdict": v}) for q, v in verdicts)}

    yes, no, und = [("0.006", D), ("0.003", N)], [("0.006", N), ("0.003", N)], [("0.006", U), ("0.003", N)]
    hits = [h(0, 3, yes), h(1, 3, no)] + [h(2 + i, 4, yes) for i in range(45)]
    s1 = {"complete": True, "hits": hits}

    def sel_now():
        return {"complete": True, "cases_selected": [c["id"] for c in session3.select_cases(hits)]}

    sel = s3_summary.selection_completeness(s1, sel_now())
    assert sel["complete"] and sel["three_fault_complete"] and not sel["reasons"], sel
    # the fallback: step 03 selected before the 4-fault hits had R4.3 (only the 3-fault case was transferred)
    sel = s3_summary.selection_completeness(s1, {"complete": True, "cases_selected": ["X:0"]})
    assert not sel["complete"] and sel["three_fault_complete"], sel
    hits[1] = h(1, 3, und)                                      # a 3-fault hit not decided
    sel = s3_summary.selection_completeness(s1, sel_now())
    assert not sel["three_fault_complete"] and not sel["complete"], sel
    hits[1] = h(1, 3, no)
    hits[5] = h(5, 4, und)                                      # a 4-fault hit not decided before the 40th demonstrated
    sel = s3_summary.selection_completeness(s1, sel_now())
    assert not sel["complete"] and sel["three_fault_complete"], sel
    hits[5] = h(5, 4, yes)
    hits[46] = h(46, 4, und)                                    # after the 40th demonstrated one: it does not matter
    sel = s3_summary.selection_completeness(s1, sel_now())
    assert sel["complete"], sel


def test_run_all_keeps_the_session2_list():
    """Round 3 (R2-R2r2-m1): run_all.py runs the session-3 self-checks only when asked (--session3 or
    IDEA_A_SELFTEST=3), so sessions 1 and 2 run exactly the self-checks they ran."""
    import run_all
    assert run_all.MODULES == ["test_rules_gate", "test_st_reader", "test_model", "test_encode", "test_circuit",
                               "test_pipeline", "test_integration", "test_search_multi"]
    assert run_all.S3_MODULES == ["test_certify_interval", "test_exact_matching", "test_session3"]
    assert run_all.modules_for([], {}) == (run_all.MODULES, set())
    assert run_all.modules_for(["--session3"], {}) == (run_all.MODULES + run_all.S3_MODULES, set())
    assert run_all.modules_for([], {"IDEA_A_SELFTEST": "3"})[0] == run_all.MODULES + run_all.S3_MODULES
    assert run_all.modules_for(["test_session3"], {}) == (run_all.MODULES + run_all.S3_MODULES, {"test_session3"})


def test_the_session2_inputs_when_the_dataset_carries_them():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s1 = os.path.join(os.path.dirname(here), "session1_inputs")
    s2 = os.path.join(os.path.dirname(here), "session2_inputs")
    if not (os.path.isdir(s1) and os.path.isdir(s2)):
        print("INFO session1_inputs/ or session2_inputs/ not next to src/: the check of the inputs is left to step 00")
        return
    inp = C.load_session2(s1, s2)
    hs = inp["hits"]
    assert len(hs) == 490 and sum(1 for h in hs if h["n_faults"] == 3) == 8
    assert [h["n_faults"] for h in hs[:8]] == [3] * 8 and all(h["n_faults"] == 4 for h in hs[8:])
    assert [h["order_key"] for h in hs] == sorted(h["order_key"] for h in hs)
    assert sum(1 for h in hs if h["basis"] == "X") == 283
    for b in XZ:
        assert inp["paths"][b]["kept_mechanism_paths"] and len(inp["paths"][b]["kept_mechanism_paths"][0]) == 9
