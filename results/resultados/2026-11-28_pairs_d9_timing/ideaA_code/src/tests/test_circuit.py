# -*- coding: utf-8 -*-
"""Self-checks of circuit.py: the complete d = 3, T = 3 circuits written out by hand from a
reading of NVIDIA's builder, structural counts, and agreement of the two independent paths
from error mechanisms to detection events (XOR of model symptoms vs fault injection)."""
from __future__ import annotations

import numpy as np
import stim

import circuit

# ---- the d = 3 circuit, by hand (reports/01_runner_spec.md sections 2.4-2.7) -------------
# data 0..8, X ancillas 9..12 at (2,2) (2,6) (4,0) (4,4), Z ancillas 13..16 at (0,2) (4,2) (2,4) (6,4)
_L = [
    "9 1 4 14 11 3 2 15 12 5 8 16",
    "9 4 3 14 11 6 1 15 12 8 7 16",
    "9 0 1 13 10 2 7 14 5 15 12 4",
    "9 3 0 13 10 5 6 14 4 15 12 7",
]
_IDLE = ["0 6 7 10 13", "0 2 5 10 13", "3 6 8 11 16", "1 2 8 11 16"]
_DATA = "0 1 2 3 4 5 6 7 8"
_XA = "9 10 11 12"
_ZA = "13 14 15 16"
_PC2 = "PAULI_CHANNEL_2(" + ", ".join(["0.0004"] * 15) + ")"
_PC1C = "PAULI_CHANNEL_1(0.002, 0.002, 0.002)"
_PC1S = "PAULI_CHANNEL_1(0.003984, 0.003984, 0.003984)"


def _noisy_body():
    out = ["TICK"]
    for k in range(4):
        out += ["CX " + _L[k], _PC2 + " " + _L[k], _PC1C + " " + _IDLE[k], "TICK"]
    out += ["TICK", "Z_ERROR(0.004) " + _XA, "MRX " + _XA, "X_ERROR(0.004) " + _ZA, "MRZ " + _ZA,
            _PC1S + " " + _DATA]
    return out


_PAIR_DETS = [
    "DETECTOR rec[-8] rec[-16]", "DETECTOR rec[-7] rec[-15]", "DETECTOR rec[-6] rec[-14]", "DETECTOR rec[-5] rec[-13]",
    "DETECTOR rec[-4] rec[-12]", "DETECTOR rec[-3] rec[-11]", "DETECTOR rec[-2] rec[-10]", "DETECTOR rec[-1] rec[-9]",
]


def _expected_d3_t3(basis):
    x = basis == "X"
    out = []
    out += ["RX " + _DATA, "Z_ERROR(0.004) " + _DATA] if x else ["RZ " + _DATA, "X_ERROR(0.004) " + _DATA]
    out += ["RX " + _XA, "Z_ERROR(0.004) " + _XA, "RZ " + _ZA, "X_ERROR(0.004) " + _ZA]
    out += _noisy_body()
    if x:
        out += ["DETECTOR rec[-8]", "DETECTOR rec[-7]", "DETECTOR rec[-6]", "DETECTOR rec[-5]"]
    else:
        out += ["DETECTOR rec[-4]", "DETECTOR rec[-3]", "DETECTOR rec[-2]", "DETECTOR rec[-1]"]
    out += ["REPEAT 1 {", "Z_ERROR(0.004) " + _XA, "X_ERROR(0.004) " + _ZA]
    out += _noisy_body() + _PAIR_DETS + ["}"]
    out += [("Z_ERROR(0.004) " if x else "X_ERROR(0.004) ") + _DATA, "TICK"]
    for k in range(4):
        out += ["CX " + _L[k], "TICK"]
    out += ["TICK", "MRX " + _XA, "MRZ " + _ZA]
    out += _PAIR_DETS
    if x:
        out += ["MX " + _DATA,
                "DETECTOR rec[-9] rec[-8] rec[-6] rec[-5] rec[-17]",      # X0 {0,1,3,4} + X ancilla 0
                "DETECTOR rec[-7] rec[-4] rec[-16]",                      # X1 {2,5}
                "DETECTOR rec[-6] rec[-3] rec[-15]",                      # X2 {3,6}
                "DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-14]",      # X3 {4,5,7,8}
                "OBSERVABLE_INCLUDE(0) rec[-9] rec[-8] rec[-7]"]          # X_L = row 0
    else:
        out += ["MZ " + _DATA,
                "DETECTOR rec[-9] rec[-8] rec[-13]",                      # Z0 {0,1} + Z ancilla 0
                "DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-12]",      # Z1 {3,4,6,7}
                "DETECTOR rec[-8] rec[-7] rec[-5] rec[-4] rec[-11]",      # Z2 {1,2,4,5}
                "DETECTOR rec[-2] rec[-1] rec[-10]",                      # Z3 {7,8}
                "OBSERVABLE_INCLUDE(0) rec[-9] rec[-6] rec[-3]"]          # Z_L = column 0
    return stim.Circuit("\n".join(out))


def test_d3_geometry_by_hand():
    g = circuit.geometry(3)
    assert g.x_coords.tolist() == [[2, 2], [2, 6], [4, 0], [4, 4]]
    assert g.z_coords.tolist() == [[0, 2], [4, 2], [2, 4], [6, 4]]
    assert g.x_ids.tolist() == [9, 10, 11, 12] and g.z_ids.tolist() == [13, 14, 15, 16]
    assert g.x_plaq.tolist() == [[1, 4, 0, 3], [-1, -1, 2, 5], [3, 6, -1, -1], [5, 8, 4, 7]]
    assert g.z_plaq.tolist() == [[-1, -1, 1, 0], [4, 3, 7, 6], [2, 1, 5, 4], [8, 7, -1, -1]]
    layers = circuit.cnot_layers(3)
    assert [" ".join(str(q) for q in l) for l in layers] == _L


def test_d3_circuit_equals_hand_written_circuit():
    for basis in ("X", "Z"):
        got = circuit.build_circuit(3, 3, basis, p=0.006)
        want = _expected_d3_t3(basis)
        assert got == want, "d=3 T=3 %s circuit differs from the hand-written one:\n%s" % (basis, got)
        # the 25-parameter form of p = 0.006 gives the same circuit as the single-p form
        nz = circuit.noise_from_single_p(0.006)
        assert circuit.build_circuit(3, 3, basis, noise=nz) == got
        assert abs(nz["p_idle_spam_X"] - 0.003984) < 1e-15 and abs(nz["p_cnot_ZZ"] - 0.0004) < 1e-15


def test_counts_and_layout():
    for d, T in ((3, 2), (3, 3), (5, 5), (9, 9), (13, 13)):
        h = (d * d - 1) // 2
        for basis in ("X", "Z"):
            c = circuit.build_circuit(d, T, basis, p=0.003)
            assert c.num_detectors == 2 * h * T and c.num_observables == 1
            assert c.num_qubits == 2 * d * d - 1
            lay = circuit.detector_layout(d, T, basis)
            assert lay["num_detectors"] == c.num_detectors
            assert int(lay["readout"].sum()) == h
            b_kind = 0 if basis == "X" else 1
            assert (lay["kind"][:h] == b_kind).all() and (lay["kind"][-h:] == b_kind).all()
            if T >= 3:
                assert (lay["kind"][h:2 * h] == 0).all() and (lay["kind"][2 * h:3 * h] == 1).all()
                assert (lay["round"][h:3 * h] == 1).all()
    assert circuit.build_circuit(9, 9, "X", p=0.003).num_detectors == 720
    assert circuit.build_circuit(13, 13, "X", p=0.003).num_detectors == 2184


def test_noiseless_circuit_fires_no_detector():
    # with every probability at zero the builder writes no noise line at all,
    # and no detector and no observable may ever fire
    zero = dict((k, 0.0) for k in circuit.NOISE_KEYS)
    for basis in ("X", "Z"):
        c = circuit.build_circuit(5, 4, basis, noise=zero)
        for inst in c.flattened():
            assert inst.name not in ("X_ERROR", "Z_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2")
        dets, obs = c.compile_detector_sampler(seed=3).sample(64, separate_observables=True)
        assert not dets.any() and not obs.any()


def _two_path_check(d, T, basis, n_single, n_pairs, seed):
    c = circuit.build_circuit(d, T, basis, p=0.006)
    dem_m, dem_p = circuit.detector_error_models(c)
    mechs = circuit.mechanisms_from_dem(dem_p)
    mechs.assert_unique()
    assert mechs.num_detectors == c.num_detectors and mechs.num_observables == 1
    # the decomposed model (used for matching) lists the same total symptoms (as a set:
    # Stim may keep two differently decomposed instructions with one total symptom)
    m2 = circuit.mechanisms_from_dem(dem_m)
    assert set(m2.keys()) == set(mechs.keys()), "decomposed and undecomposed models disagree on symptoms"
    rng = np.random.default_rng(seed)
    if n_single is None or n_single >= mechs.n:
        singles = [[i] for i in range(mechs.n)]
    else:
        singles = [[int(i)] for i in rng.choice(mechs.n, size=n_single, replace=False)]
    pairs = [sorted(int(v) for v in rng.choice(mechs.n, size=2, replace=False)) for _ in range(n_pairs)]
    triples = [sorted(int(v) for v in rng.choice(mechs.n, size=3, replace=False)) for _ in range(n_pairs // 4)]
    inj = circuit.FaultInjector(c)
    # fault injected as real Pauli gates, read through the fault-free circuit's converter
    n = circuit.verify_two_paths(c, mechs, singles + pairs + triples, injector=inj, method="gates")
    assert n == len(singles) + len(pairs) + len(triples)
    # the same faults injected as certain errors, read with the Pauli-frame detector sampler
    n2 = circuit.verify_two_paths(c, mechs, singles[:150] + pairs[:50], injector=inj, method="certain_error")
    assert n2 == len(singles[:150]) + len(pairs[:50])
    return mechs


def test_fault_free_injection_gives_no_event():
    for basis in ("X", "Z"):
        c = circuit.build_circuit(3, 3, basis, p=0.006)
        inj = circuit.FaultInjector(c)
        for method in ("gates", "certain_error"):
            dets, obs = inj.measure([], method=method)
            assert dets.shape == (c.num_detectors,) and obs.shape == (1,)
            assert not dets.any() and not obs.any(), (basis, method)
        # the first noise instruction is the preparation error on the data qubits; a flip of
        # the central data qubit there (Z in X memory, X in Z memory) must fire detectors,
        # and both injection methods must agree
        k = inj.is_noise.index(True)
        assert inj.insts[k].name == ("Z_ERROR" if basis == "X" else "X_ERROR")
        letter = "Z" if basis == "X" else "X"
        d1, o1 = inj.measure([(k, [(letter, 4)])], method="gates")
        d2, o2 = inj.measure([(k, [(letter, 4)])], method="certain_error")
        assert np.array_equal(d1, d2) and np.array_equal(o1, o2)
        assert d1.any(), "a preparation error on the central data qubit must fire a detector"


def test_two_paths_agree_d3_all_mechanisms():
    for basis in ("X", "Z"):
        mechs = _two_path_check(3, 3, basis, None, 200, seed=1)
        assert mechs.n > 50
        # single faults never produce an empty symptom, and their probabilities are sane
        assert all(len(k[0]) + len(k[1]) > 0 for k in mechs.keys())
        assert (mechs.prob > 0).all() and (mechs.prob < 0.2).all()


def test_two_paths_agree_d5_sample():
    _two_path_check(5, 5, "X", 300, 60, seed=2)
    _two_path_check(5, 4, "Z", 300, 60, seed=3)


def test_dem_statistics_report():
    # informative (printed), with only the uncontroversial facts asserted
    for basis in ("X", "Z"):
        c = circuit.build_circuit(5, 5, basis, p=0.006)
        dem_m, dem_p = circuit.detector_error_models(c)
        st = circuit.dem_statistics(dem_m, circuit.detector_layout(5, 5, basis))
        print("      d=5 T=5 %s decomposed-model statistics: %r" % (basis, st))
        assert st["num_error_instructions"] > 0
        assert st["max_detectors_per_component"] <= 2, "decomposed components must be graph-like"
        assert st["components_flipping_the_observable"] > 0
