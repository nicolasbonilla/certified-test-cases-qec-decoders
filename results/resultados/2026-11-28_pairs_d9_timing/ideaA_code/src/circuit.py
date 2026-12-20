#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
circuit.py -- independent construction of the Stim memory circuit that NVIDIA's
Ising-Decoding runner uses for the surface code (orientation XV = public "O1"),
its detector error models, a detector layout, and two independent ways of turning
a set of error mechanisms into detection events and an observable flip.

Written from a reading of NVIDIA/Ising-Decoding at commit
12bbeb13c5cfc1a064171ac91b07aea61f2eaae8 (file code/qec/surface_code/memory_circuit.py,
lines quoted in the comments as "mc:LINE"; code/qec/noise_model.py as "nm:LINE").
No NVIDIA code is imported or executed here.

Conventions (all checked by hand against the source, see reports/03_implementation_notes.md):
  * rotated surface code, odd distance d, h = (d*d-1)/2 stabilisers of each type;
  * data qubit q = i*d + j sits at coordinate (x, y) = (2i+1, 2j+1); i = row, j = column;
  * X ancillas have ids d*d + k (k = 0..h-1), sorted by (x, y);
    Z ancillas have ids d*d + h + k, sorted by (y, x);
  * bulk stabiliser at (2i+2, 2j+2) is X when i+j is even; top and bottom edges carry
    weight-2 Z stabilisers, left and right edges weight-2 X stabilisers;
  * X_L = row 0 (q = 0..d-1), Z_L = column 0 (q = 0, d, 2d, ...);
  * T = n_rounds counts ALL stabiliser rounds: round 0 (preparation), rounds 1..T-2
    inside REPEAT, round T-1 noiseless except for one data error at its start;
  * detectors, in groups of h:  g = 0 basis-type stabilisers at round 0;
    g = 2t-1 X stabilisers at round t; g = 2t Z stabilisers at round t (t = 1..T-1);
    g = 2T-1 "readout" detectors (data measurement vs last ancilla measurement).

Run "python circuit.py --help" for a small command line (build + print statistics).
"""
from __future__ import annotations

import argparse
import functools
import sys
from collections import defaultdict

import numpy as np
import stim

CNOT_KEYS = ("IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ")
NOISE_KEYS = (
    "p_prep_X", "p_prep_Z", "p_meas_X", "p_meas_Z",
    "p_idle_cnot_X", "p_idle_cnot_Y", "p_idle_cnot_Z",
    "p_idle_spam_X", "p_idle_spam_Y", "p_idle_spam_Z",
) + tuple("p_cnot_" + k for k in CNOT_KEYS)


# ----------------------------------------------------------------------------
# noise
# ----------------------------------------------------------------------------

def noise_from_single_p(p):
    """The 25 parameters NVIDIA derives from one p (nm:265-345):
    prep = meas = 2p/3; idle during CNOT layers = p/3 per Pauli;
    idle after ancilla measurement (data only) = 2p/3 - 4p^2/9 per Pauli;
    each of the 15 two-qubit Paulis after a CNOT = p/15."""
    p = float(p)
    if p < 0.0 or p > 1.0:
        raise ValueError("p must be in [0, 1], got %r" % (p,))
    p_spam = p * (2.0 / 3.0)
    p_idle_cnot = p / 3.0
    p_idle_spam = (2.0 * p / 3.0) - (4.0 * p * p / 9.0)
    if p_idle_spam < 0.0:
        p_idle_spam = 0.0
    p_cnot = p / 15.0
    out = {
        "p_prep_X": p_spam, "p_prep_Z": p_spam, "p_meas_X": p_spam, "p_meas_Z": p_spam,
        "p_idle_cnot_X": p_idle_cnot, "p_idle_cnot_Y": p_idle_cnot, "p_idle_cnot_Z": p_idle_cnot,
        "p_idle_spam_X": p_idle_spam, "p_idle_spam_Y": p_idle_spam, "p_idle_spam_Z": p_idle_spam,
    }
    for k in CNOT_KEYS:
        out["p_cnot_" + k] = p_cnot
    return out


def check_noise(noise):
    """Validate a 25-parameter dict; returns a plain dict of floats in canonical key order."""
    keys = set(noise.keys())
    if keys != set(NOISE_KEYS):
        missing = sorted(set(NOISE_KEYS) - keys)
        extra = sorted(keys - set(NOISE_KEYS))
        raise ValueError("noise dict must have exactly the 25 keys; missing %r, unexpected %r" % (missing, extra))
    out = {}
    for k in NOISE_KEYS:
        v = float(noise[k])
        if not (0.0 <= v <= 1.0):
            raise ValueError("noise[%r] = %r is not a probability" % (k, v))
        out[k] = v
    return out


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------

_X_ORDER = ((-1, +1), (+1, +1), (-1, -1), (+1, -1))  # NE, SE, NW, SW   (mc:252-253, logical_direction 'XH')
_Z_ORDER = ((-1, +1), (-1, -1), (+1, +1), (+1, -1))  # NE, NW, SE, SW   (mc:269-270)


class Geometry(object):
    """Rotated surface code in NVIDIA's XV orientation.  All arrays are plain numpy."""

    def __init__(self, d):
        d = int(d)
        if d < 3 or d % 2 == 0:
            raise ValueError("distance must be an odd integer >= 3, got %r" % (d,))
        self.d = d
        self.n_data = d * d
        self.h = (d * d - 1) // 2
        n, h = self.n_data, self.h

        x_coords, z_coords = [], []
        for i in range(d - 1):                       # bulk (mc:158-171)
            for j in range(d - 1):
                if (i + j) % 2 == 0:
                    x_coords.append((2 * i + 2, 2 * j + 2))
                else:
                    z_coords.append((2 * i + 2, 2 * j + 2))
        for c in range(d - 1):                       # top and bottom edges: Z (mc:186-220, hand-walked)
            if c % 2 == 0:
                z_coords.append((0, 2 * c + 2))
            else:
                z_coords.append((2 * d, 2 * c + 2))
        for r in range(d - 1):                       # right and left edges: X
            if r % 2 == 0:
                x_coords.append((2 * r + 2, 2 * d))
            else:
                x_coords.append((2 * r + 2, 0))
        x_coords.sort()                              # by (x, y)        (mc:223)
        z_coords.sort(key=lambda c: (c[1], c[0]))    # by (y, x)        (mc:224-226)
        if len(x_coords) != h or len(z_coords) != h:
            raise AssertionError("stabiliser count is wrong: %d X, %d Z, expected %d each" % (len(x_coords), len(z_coords), h))
        self.x_coords = np.array(x_coords, dtype=np.int64)
        self.z_coords = np.array(z_coords, dtype=np.int64)

        def data_id(a, b):
            if 1 <= a <= 2 * d - 1 and 1 <= b <= 2 * d - 1 and a % 2 == 1 and b % 2 == 1:
                return ((a - 1) // 2) * d + (b - 1) // 2
            return -1

        self.x_plaq = np.array([[data_id(x + dx, y + dy) for dx, dy in _X_ORDER] for (x, y) in x_coords], dtype=np.int64)
        self.z_plaq = np.array([[data_id(x + dx, y + dy) for dx, dy in _Z_ORDER] for (x, y) in z_coords], dtype=np.int64)

        self.hx = np.zeros((h, n), dtype=np.uint8)
        self.hz = np.zeros((h, n), dtype=np.uint8)
        for k in range(h):
            for q in self.x_plaq[k]:
                if q >= 0:
                    self.hx[k, q] = 1
            for q in self.z_plaq[k]:
                if q >= 0:
                    self.hz[k, q] = 1
        self.lx = np.zeros(n, dtype=np.uint8)
        self.lz = np.zeros(n, dtype=np.uint8)
        self.lx[:d] = 1          # row 0       (mc:79, 91-92)
        self.lz[::d] = 1         # column 0    (mc:80, 93)

        self.data_ids = np.arange(n, dtype=np.int64)
        self.x_ids = n + np.arange(h, dtype=np.int64)
        self.z_ids = n + h + np.arange(h, dtype=np.int64)
        self.n_qubits = n + 2 * h
        self._self_check()

    def _self_check(self):
        d, h = self.d, self.h
        wx = self.hx.sum(axis=1)
        wz = self.hz.sum(axis=1)
        if not (set(np.unique(wx).tolist()) <= {2, 4} and set(np.unique(wz).tolist()) <= {2, 4}):
            raise AssertionError("stabiliser weights must be 2 or 4")
        if int((wx == 2).sum()) != d - 1 or int((wz == 2).sum()) != d - 1:
            raise AssertionError("expected d-1 weight-2 stabilisers of each type")
        comm = (self.hx.astype(np.int64) @ self.hz.astype(np.int64).T) % 2
        if comm.any():
            raise AssertionError("an X stabiliser anticommutes with a Z stabiliser")
        if ((self.hz.astype(np.int64) @ self.lx.astype(np.int64)) % 2).any():
            raise AssertionError("X_L anticommutes with a Z stabiliser")
        if ((self.hx.astype(np.int64) @ self.lz.astype(np.int64)) % 2).any():
            raise AssertionError("Z_L anticommutes with an X stabiliser")
        if int(self.lx.astype(np.int64) @ self.lz.astype(np.int64)) % 2 != 1:
            raise AssertionError("X_L and Z_L must anticommute")
        if h != (d * d - 1) // 2:
            raise AssertionError("h")


@functools.lru_cache(maxsize=None)
def geometry(d):
    return Geometry(d)


def cnot_layers(d):
    """The four CNOT layers as flat target lists (control, target, control, target, ...).
    Layer i takes, for k = 0..h-1, the pair (X ancilla k -> data) if the i-th plaquette entry
    of X_k exists, then (data -> Z ancilla k) if the i-th entry of Z_k exists (mc:1183-1194)."""
    g = geometry(d)
    layers = []
    for i in range(4):
        pairs = []
        for k in range(g.h):
            qx = int(g.x_plaq[k][i])
            qz = int(g.z_plaq[k][i])
            if qx != -1:
                pairs.extend([int(g.x_ids[k]), qx])
            if qz != -1:
                pairs.extend([qz, int(g.z_ids[k])])
        if len(set(pairs)) != len(pairs):
            raise AssertionError("a qubit appears twice in CNOT layer %d" % (i,))
        layers.append(pairs)
    return layers


# ----------------------------------------------------------------------------
# circuit text
# ----------------------------------------------------------------------------

def _p(v):
    return "%.10f" % (v,)          # NVIDIA writes every probability with 10 decimals (mc:425 etc.)


def _tg(qs):
    return " ".join(str(int(q)) for q in qs)


def circuit_text(d, T, basis, noise):
    """Stim program text of the memory experiment.  noise = 25-parameter dict."""
    g = geometry(d)
    noise = check_noise(noise)
    T = int(T)
    if T < 2:
        raise ValueError("n_rounds must be >= 2 (the runner asserts T >= 2), got %r" % (T,))
    basis = str(basis).upper()
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z', got %r" % (basis,))
    n, h = g.n_data, g.h
    data = list(range(n))
    xanc = [int(q) for q in g.x_ids]
    zanc = [int(q) for q in g.z_ids]
    allq = list(range(g.n_qubits))
    layers = cnot_layers(d)
    idle_sets = []
    for pairs in layers:
        used = set(pairs)
        others = [q for q in allq if q not in used]      # ascending (mc:629)
        if not others:
            raise AssertionError("a CNOT layer with no idle qubit is not expected for odd d >= 3")
        idle_sets.append(others)

    pc2_args = ", ".join(_p(noise["p_cnot_" + k]) for k in CNOT_KEYS)
    pc2_on = sum(noise["p_cnot_" + k] for k in CNOT_KEYS) > 0.0                      # mc:607-608
    idle_c = (noise["p_idle_cnot_X"], noise["p_idle_cnot_Y"], noise["p_idle_cnot_Z"])
    idle_c_on = (idle_c[0] + idle_c[1] + idle_c[2]) != 0.0                           # mc:496-498
    idle_s = (noise["p_idle_spam_X"], noise["p_idle_spam_Y"], noise["p_idle_spam_Z"])
    idle_s_on = (idle_s[0] + idle_s[1] + idle_s[2]) != 0.0
    pc1_c = "PAULI_CHANNEL_1(%s, %s, %s)" % (_p(idle_c[0]), _p(idle_c[1]), _p(idle_c[2]))
    pc1_s = "PAULI_CHANNEL_1(%s, %s, %s)" % (_p(idle_s[0]), _p(idle_s[1]), _p(idle_s[2]))
    p_prep_X, p_prep_Z = noise["p_prep_X"], noise["p_prep_Z"]
    p_meas_X, p_meas_Z = noise["p_meas_X"], noise["p_meas_Z"]

    def round_lines(kind):
        """kind: 'first' (round 0), 'bulk' (rounds 1..T-2), 'final' (round T-1)."""
        L = []
        noisy = kind != "final"
        if kind == "first":                                                           # mc:1128-1130, 406-447
            L.append("RX " + _tg(xanc))
            if p_prep_X > 0.0:
                L.append("Z_ERROR(%s) %s" % (_p(p_prep_X), _tg(xanc)))
            L.append("RZ " + _tg(zanc))
            if p_prep_Z > 0.0:
                L.append("X_ERROR(%s) %s" % (_p(p_prep_Z), _tg(zanc)))
        elif kind == "bulk":                                                          # mc:1131-1133, 449-478
            if p_prep_X != 0.0:
                L.append("Z_ERROR(%s) %s" % (_p(p_prep_X), _tg(xanc)))
            if p_prep_Z != 0.0:
                L.append("X_ERROR(%s) %s" % (_p(p_prep_Z), _tg(zanc)))
        else:                                                                         # mc:1136-1162
            if basis == "X":
                if p_meas_X > 0.0:
                    L.append("Z_ERROR(%s) %s" % (_p(p_meas_X), _tg(data)))
            else:
                if p_meas_Z > 0.0:
                    L.append("X_ERROR(%s) %s" % (_p(p_meas_Z), _tg(data)))
        L.append("TICK")                                                              # mc:1180-1181
        for li in range(4):                                                           # mc:1183-1194, 587-635
            L.append("CX " + _tg(layers[li]))
            if noisy:
                if pc2_on:
                    L.append("PAULI_CHANNEL_2(%s) %s" % (pc2_args, _tg(layers[li])))
                if idle_c_on:
                    L.append("%s %s" % (pc1_c, _tg(idle_sets[li])))
            L.append("TICK")
        L.append("TICK")                                                              # mc:1198-1199
        if noisy and p_meas_X > 0.0:                                                  # mc:1201-1206, 712-752
            L.append("Z_ERROR(%s) %s" % (_p(p_meas_X), _tg(xanc)))
        L.append("MRX " + _tg(xanc))
        if noisy and p_meas_Z > 0.0:
            L.append("X_ERROR(%s) %s" % (_p(p_meas_Z), _tg(zanc)))
        L.append("MRZ " + _tg(zanc))
        if noisy and idle_s_on:                                                       # mc:1210-1215
            L.append("%s %s" % (pc1_s, _tg(data)))
        return L

    def det_first():                                                                  # mc:936-953
        if basis == "X":
            return ["DETECTOR rec[-%d]" % (2 * h - k,) for k in range(h)]
        return ["DETECTOR rec[-%d]" % (h - k,) for k in range(h)]

    def det_pair():                                                                   # mc:963-977, 988-1000
        L = ["DETECTOR rec[-%d] rec[-%d]" % (2 * h - k, 4 * h - k) for k in range(h)]     # X ancillas
        L += ["DETECTOR rec[-%d] rec[-%d]" % (h - k, 3 * h - k) for k in range(h)]        # Z ancillas
        return L

    out = []
    if basis == "X":                                                                  # mc:926-928
        out.append("RX " + _tg(data))
        if p_prep_X > 0.0:
            out.append("Z_ERROR(%s) %s" % (_p(p_prep_X), _tg(data)))
    else:
        out.append("RZ " + _tg(data))
        if p_prep_Z > 0.0:
            out.append("X_ERROR(%s) %s" % (_p(p_prep_Z), _tg(data)))
    out += round_lines("first")
    out += det_first()
    if T - 2 > 0:                                                                     # mc:956-979
        out.append("REPEAT %d {" % (T - 2,))
        out += ["    " + s for s in (round_lines("bulk") + det_pair())]
        out.append("}")
    out += round_lines("final")                                                       # mc:986
    out += det_pair()
    out.append(("MX " if basis == "X" else "MZ ") + _tg(data))                        # mc:1003-1021
    H = g.hx if basis == "X" else g.hz                                                # mc:1054-1105
    anc_base = (n + h) if basis == "X" else n
    for s in range(h):
        support = [q for q in range(n) if H[s, q]]
        recs = [n - q for q in support] + [anc_base + (h - s)]
        out.append("DETECTOR " + " ".join("rec[-%d]" % (r,) for r in recs))
    L_op = g.lx if basis == "X" else g.lz                                             # mc:1029-1050
    out.append("OBSERVABLE_INCLUDE(0) " + " ".join("rec[-%d]" % (n - q,) for q in range(n) if L_op[q]))
    return "\n".join(out) + "\n"


def build_circuit(d, T, basis, p=None, noise=None):
    """stim.Circuit of the memory experiment.  Give exactly one of p (single physical
    error rate, NVIDIA's mapping) or noise (25-parameter dict)."""
    if (p is None) == (noise is None):
        raise ValueError("give exactly one of p or noise")
    if noise is None:
        noise = noise_from_single_p(p)
    circuit = stim.Circuit(circuit_text(d, T, basis, noise))
    h = geometry(d).h
    if circuit.num_detectors != 2 * h * int(T):
        raise AssertionError("circuit has %d detectors, expected 2hT = %d" % (circuit.num_detectors, 2 * h * int(T)))
    if circuit.num_observables != 1:
        raise AssertionError("circuit has %d observables, expected 1" % (circuit.num_observables,))
    if circuit.num_measurements != int(T) * 2 * h + d * d:
        raise AssertionError("unexpected number of measurements %d" % (circuit.num_measurements,))
    return circuit


# ----------------------------------------------------------------------------
# detector error models and layout
# ----------------------------------------------------------------------------

def dem_for_matching(circuit):
    """Exactly the call of the runner (code/evaluation/logical_error_rate.py:1031-1033)."""
    return circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)


def dem_plain(circuit):
    """Undecomposed, loop-free model: one 'error' instruction per distinct symptom."""
    return circuit.detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True, flatten_loops=True
    )


def detector_error_models(circuit):
    """(decomposed model used to build PyMatching, undecomposed loop-free model)."""
    return dem_for_matching(circuit), dem_plain(circuit)


def detector_layout(d, T, basis):
    """Per-detector description (NVIDIA's circuit carries no coordinates).
    kind 0 = X-stabiliser detector, 1 = Z-stabiliser detector; round = t (readout detectors
    get T); stab = index s inside the group; x, y = ancilla coordinate; readout = True for
    the last group; group = index of the group of h detectors."""
    g = geometry(d)
    T = int(T)
    basis = str(basis).upper()
    h = g.h
    ndet = 2 * h * T
    kind = np.zeros(ndet, dtype=np.int8)
    rnd = np.zeros(ndet, dtype=np.int32)
    stab = np.zeros(ndet, dtype=np.int32)
    group = np.zeros(ndet, dtype=np.int32)
    readout = np.zeros(ndet, dtype=bool)
    b_kind = 0 if basis == "X" else 1
    for gi in range(2 * T):
        sl = slice(gi * h, (gi + 1) * h)
        stab[sl] = np.arange(h)
        group[sl] = gi
        if gi == 0:
            kind[sl], rnd[sl] = b_kind, 0
        elif gi == 2 * T - 1:
            kind[sl], rnd[sl], readout[sl] = b_kind, T, True
        elif gi % 2 == 1:
            kind[sl], rnd[sl] = 0, (gi + 1) // 2
        else:
            kind[sl], rnd[sl] = 1, gi // 2
    xy = np.where(kind[:, None] == 0, g.x_coords[stab], g.z_coords[stab])
    return {"kind": kind, "round": rnd, "stab": stab, "group": group, "readout": readout,
            "x": xy[:, 0].copy(), "y": xy[:, 1].copy(), "num_detectors": ndet}


class Mechanisms(object):
    """Error mechanisms of an undecomposed detector error model, in order of appearance.
    Index i of this list is THE mechanism index used everywhere in the audit."""

    def __init__(self, probs, dets, obs, num_detectors, num_observables):
        self.prob = np.asarray(probs, dtype=np.float64)
        self.dets = [tuple(int(v) for v in t) for t in dets]     # sorted detector ids
        self.obs = [tuple(int(v) for v in t) for t in obs]       # sorted observable ids
        self.n = len(self.dets)
        self.num_detectors = int(num_detectors)
        self.num_observables = int(num_observables)

    def key(self, i):
        return (self.dets[i], self.obs[i])

    def keys(self):
        return [(self.dets[i], self.obs[i]) for i in range(self.n)]

    def assert_unique(self):
        """An undecomposed model must list every symptom once (Stim merges equal symptoms)."""
        seen = {}
        for i in range(self.n):
            k = self.key(i)
            if k in seen:
                raise AssertionError("mechanisms %d and %d have the same symptom %r" % (seen[k], i, k))
            if not k[0] and not k[1]:
                raise AssertionError("mechanism %d has an empty symptom" % (i,))
            seen[k] = i
        return self.n

    def dense_dets(self, indices=None):
        idx = range(self.n) if indices is None else list(indices)
        out = np.zeros((len(idx), self.num_detectors), dtype=np.uint8)
        for r, i in enumerate(idx):
            if self.dets[i]:
                out[r, list(self.dets[i])] = 1
        return out

    def dense_obs(self, indices=None):
        idx = range(self.n) if indices is None else list(indices)
        out = np.zeros((len(idx), self.num_observables), dtype=np.uint8)
        for r, i in enumerate(idx):
            if self.obs[i]:
                out[r, list(self.obs[i])] = 1
        return out


def mechanisms_from_dem(dem):
    """Read every 'error' instruction; detectors and observables of an instruction are
    XOR-accumulated across '^' separators (so decomposed models give the same symptoms)."""
    probs, dets, obs = [], [], []
    for inst in dem.flattened():
        if not isinstance(inst, stim.DemInstruction):
            raise AssertionError("unexpected item in a flattened detector error model: %r" % (inst,))
        if inst.type == "error":
            dset, oset = set(), set()
            for t in inst.targets_copy():
                if t.is_separator():
                    continue
                if t.is_relative_detector_id():
                    dset ^= {int(t.val)}
                elif t.is_logical_observable_id():
                    oset ^= {int(t.val)}
                else:
                    raise AssertionError("unexpected target %r in %r" % (t, inst))
            probs.append(float(inst.args_copy()[0]))
            dets.append(tuple(sorted(dset)))
            obs.append(tuple(sorted(oset)))
        elif inst.type in ("detector", "logical_observable", "shift_detectors"):
            continue
        else:
            raise AssertionError("unexpected instruction type %r in the detector error model" % (inst.type,))
    return Mechanisms(probs, dets, obs, dem.num_detectors, dem.num_observables)


def symptom_xor(mechs, indices):
    """PATH 1.  Detection events and observable flips of a SET of mechanisms = XOR of the
    symptoms listed in the detector error model.  Returns (dets uint8[ndet], obs uint8[nobs])."""
    d = np.zeros(mechs.num_detectors, dtype=np.uint8)
    o = np.zeros(mechs.num_observables, dtype=np.uint8)
    for i in indices:
        for k in mechs.dets[i]:
            d[k] ^= 1
        for k in mechs.obs[i]:
            o[k] ^= 1
    return d, o


def dem_statistics(dem_decomposed, layout):
    """Counts that answer two open points of the specification (ambiguities 3 and 4):
    graph-like components joining an X-type and a Z-type detector, and components that
    touch a readout detector."""
    kind = layout["kind"]
    readout = layout["readout"]
    n_err = n_comp = n_cross = n_readout = n_obs_comp = 0
    max_dets = 0
    for inst in dem_decomposed.flattened():
        if inst.type != "error":
            continue
        n_err += 1
        comps, cur = [], []
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append(cur)
                cur = []
            else:
                cur.append(t)
        comps.append(cur)
        for comp in comps:
            ds = [int(t.val) for t in comp if t.is_relative_detector_id()]
            n_comp += 1
            max_dets = max(max_dets, len(ds))
            if len(set(int(kind[x]) for x in ds)) > 1:
                n_cross += 1
            if any(bool(readout[x]) for x in ds):
                n_readout += 1
            if any(t.is_logical_observable_id() for t in comp):
                n_obs_comp += 1
    return {
        "num_error_instructions": n_err,
        "num_components": n_comp,
        "max_detectors_per_component": max_dets,
        "components_joining_X_and_Z_detectors": n_cross,
        "components_touching_readout_detectors": n_readout,
        "components_flipping_the_observable": n_obs_comp,
    }


# ----------------------------------------------------------------------------
# PATH 2: deterministic fault injection
# ----------------------------------------------------------------------------

_NOISE_GATES = frozenset(["X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2",
                          "DEPOLARIZE1", "DEPOLARIZE2"])
_MEASURE_GATES = frozenset(["M", "MX", "MY", "MR", "MRX", "MRY"])
_PLAIN_GATES = frozenset(["R", "RX", "RY", "CX", "TICK", "DETECTOR", "OBSERVABLE_INCLUDE",
                          "QUBIT_COORDS", "SHIFT_COORDS"]) | _MEASURE_GATES


def _pauli_letter(target):
    pt = getattr(target, "pauli_type", None)
    if isinstance(pt, str) and pt in ("X", "Y", "Z"):
        return pt
    if target.is_x_target:
        return "X"
    if target.is_y_target:
        return "Y"
    if target.is_z_target:
        return "Z"
    raise AssertionError("gate target %r is not a Pauli target" % (target,))


_PAULI_TARGET = {"X": stim.target_x, "Y": stim.target_y, "Z": stim.target_z}


class FaultInjector(object):
    """Independent path from mechanisms to detection events.

    For every symptom, Stim's explain_detector_error_model_errors gives one representative
    circuit fault (a Pauli product applied at one noise instruction).  We put exactly that
    Pauli product into a copy of the circuit from which every noise instruction has been
    removed, and read the detectors and the observable of the resulting deterministic
    circuit.  Nothing here uses the symptom lists of the detector error model, except to
    look up which representative fault belongs to which mechanism.

    Two ways of reading the result (both deterministic):
      method "gates" (default): the Pauli product is inserted as ordinary X / Y / Z GATES;
          measurement results of that circuit are sampled and turned into detection events
          with the measurement-to-detection converter of the FAULT-FREE noiseless circuit
          (whose reference sample comes from Stim's tableau simulator).  A detector sampler
          cannot be used here: it reports deviations from the noiseless run of the SAME
          circuit, and a gate is part of that run, so it would report nothing.
      method "certain_error": the Pauli product is inserted as CORRELATED_ERROR(1) and the
          detector sampler (Pauli-frame simulator) is used."""

    def __init__(self, circuit):
        self.flat = circuit.flattened()
        self.insts = []
        self.is_noise = []
        for inst in self.flat:
            if not isinstance(inst, stim.CircuitInstruction):
                raise AssertionError("flattened circuit still contains a block: %r" % (inst,))
            name = inst.name
            if name in _NOISE_GATES:
                self.is_noise.append(True)
            elif name in _PLAIN_GATES:
                if name in _MEASURE_GATES and len(inst.gate_args_copy()) > 0:
                    raise AssertionError("noisy measurement instruction %r is not expected here" % (name,))
                self.is_noise.append(False)
            else:
                raise AssertionError("unexpected instruction %r in the memory circuit" % (name,))
            self.insts.append(inst)
        self.num_detectors = circuit.num_detectors
        self.num_observables = circuit.num_observables
        explained = self.flat.explain_detector_error_model_errors(
            dem_filter=None, reduce_to_one_representative_error=True
        )
        self.by_key = {}
        for ex in explained:
            dset, oset = set(), set()
            for term in ex.dem_error_terms:
                t = term.dem_target
                if t.is_relative_detector_id():
                    dset ^= {int(t.val)}
                elif t.is_logical_observable_id():
                    oset ^= {int(t.val)}
                else:
                    raise AssertionError("unexpected explained term %r" % (t,))
            key = (tuple(sorted(dset)), tuple(sorted(oset)))
            locs = ex.circuit_error_locations
            if len(locs) < 1:
                raise AssertionError("explained error without a circuit location: %r" % (key,))
            if key in self.by_key:
                raise AssertionError("two explained errors share the symptom %r" % (key,))
            self.by_key[key] = locs[0]
        # fault-free noiseless circuit and its measurement -> detection-event converter
        self.noiseless = self.faulted_circuit([])
        if self.noiseless.num_measurements != circuit.num_measurements:
            raise AssertionError("removing the noise changed the number of measurements")
        self._converter = self.noiseless.compile_m2d_converter()

    def location_fault(self, loc):
        """(instruction offset in the flattened circuit, [(pauli letter, qubit), ...])."""
        if loc.flipped_measurement is not None:
            raise AssertionError("a measurement-flip mechanism is not expected in this circuit")
        frames = loc.stack_frames
        if len(frames) != 1:
            raise AssertionError("expected one stack frame in a flattened circuit, got %d" % (len(frames),))
        k = int(frames[0].instruction_offset)
        if not (0 <= k < len(self.insts)) or not self.is_noise[k]:
            raise AssertionError("explained fault points at instruction %d, which is not a noise instruction" % (k,))
        gate = loc.instruction_targets.gate
        if gate is not None and gate != self.insts[k].name:
            raise AssertionError("explained fault names gate %r but instruction %d is %r" % (gate, k, self.insts[k].name))
        paulis = []
        for gt in loc.flipped_pauli_product:
            t = gt.gate_target
            paulis.append((_pauli_letter(t), int(t.value)))
        if not paulis:
            raise AssertionError("explained fault has an empty Pauli product")
        return k, paulis

    def faulted_circuit(self, faults, as_certain_errors=False):
        """Noiseless copy of the circuit with the given Pauli products inserted at the
        positions of their noise instructions.  faults = [(offset, [(letter, qubit), ...]), ...].
        as_certain_errors=False: inserted as X / Y / Z gates;
        as_certain_errors=True : inserted as CORRELATED_ERROR(1) instructions."""
        ins = defaultdict(list)
        for k, paulis in faults:
            ins[int(k)].append(list(paulis))
        c = stim.Circuit()
        for idx, inst in enumerate(self.insts):
            if self.is_noise[idx]:
                for paulis in ins.get(idx, ()):
                    if as_certain_errors:
                        c.append("CORRELATED_ERROR", [_PAULI_TARGET[letter](q) for letter, q in paulis], 1.0)
                    else:
                        for letter, q in paulis:
                            c.append(letter, [q])
            else:
                c.append(inst)
        return c

    def measure(self, faults, shots=4, method="gates"):
        """Detection events and observable flips caused by the given faults:
        (dets uint8[num_detectors], obs uint8[num_observables]).  Several shots are taken and
        must agree (individual measurement results may be random; detectors may not)."""
        nd = self.num_detectors
        if method == "gates":
            c = self.faulted_circuit(faults)
            if c.num_measurements != self.noiseless.num_measurements:
                raise AssertionError("fault-injected circuit changed the number of measurements")
            meas = c.compile_sampler().sample(shots=shots)
            both = np.asarray(self._converter.convert(measurements=meas, append_observables=True), dtype=np.uint8)
            if both.shape != (shots, nd + self.num_observables):
                raise AssertionError("converter returned shape %r" % (both.shape,))
            dets, obs = both[:, :nd], both[:, nd:]
        elif method == "certain_error":
            c = self.faulted_circuit(faults, as_certain_errors=True)
            if c.num_detectors != nd or c.num_observables != self.num_observables:
                raise AssertionError("fault-injected circuit changed the number of detectors or observables")
            dets, obs = c.compile_detector_sampler().sample(shots, separate_observables=True)
            dets = np.asarray(dets, dtype=np.uint8)
            obs = np.asarray(obs, dtype=np.uint8)
        else:
            raise ValueError("method must be 'gates' or 'certain_error'")
        if (dets != dets[0]).any() or (obs != obs[0]).any():
            raise AssertionError("detectors of the fault-injected noiseless circuit are not deterministic")
        return dets[0].copy(), obs[0].copy()

    def symptom_of(self, mechs, indices, method="gates"):
        """PATH 2 for a set of mechanism indices."""
        faults = []
        for i in indices:
            key = mechs.key(i)
            if key not in self.by_key:
                raise AssertionError("mechanism %d has no explained circuit fault (symptom %r)" % (i, key))
            faults.append(self.location_fault(self.by_key[key]))
        return self.measure(faults, method=method)

    def describe(self, mechs, i):
        """Text description of the representative circuit fault of mechanism i."""
        k, paulis = self.location_fault(self.by_key[mechs.key(i)])
        return "%s at flattened instruction %d (%s)" % (
            " ".join("%s%d" % (letter, q) for letter, q in paulis), k, self.insts[k].name)


def verify_two_paths(circuit, mechs, index_sets, injector=None, progress=None, method="gates"):
    """Check PATH 1 == PATH 2 on every set in index_sets (each a list of mechanism indices).
    Raises AssertionError with details at the first disagreement.  Returns the number checked."""
    inj = injector if injector is not None else FaultInjector(circuit)
    ks_dem = set(mechs.keys())
    ks_exp = set(inj.by_key.keys())
    if ks_dem != ks_exp:
        only_dem = sorted(ks_dem - ks_exp)[:3]
        only_exp = sorted(ks_exp - ks_dem)[:3]
        raise AssertionError(
            "the undecomposed detector error model and Stim's explained errors list different "
            "symptom sets (%d vs %d); examples only in the model: %r; only in explained: %r"
            % (len(ks_dem), len(ks_exp), only_dem, only_exp))
    n = 0
    for idx in index_sets:
        idx = list(idx)
        d1, o1 = symptom_xor(mechs, idx)
        d2, o2 = inj.symptom_of(mechs, idx, method=method)
        if not (np.array_equal(d1, d2) and np.array_equal(o1, o2)):
            raise AssertionError(
                "PATH 1 and PATH 2 disagree for mechanisms %r: XOR gives detectors %r obs %r, "
                "fault injection gives detectors %r obs %r"
                % (idx, np.flatnonzero(d1).tolist(), o1.tolist(), np.flatnonzero(d2).tolist(), o2.tolist()))
        n += 1
        if progress is not None and n % 2000 == 0:
            progress("two-path check: %d sets done" % (n,))
    return n


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the memory circuit and print its statistics.")
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=None, help="n_rounds (default: d)")
    ap.add_argument("--basis", default="X")
    ap.add_argument("--p", type=float, default=0.006)
    ap.add_argument("--out", default=None, help="write the Stim text here")
    args = ap.parse_args(argv)
    T = args.rounds if args.rounds is not None else args.d
    c = build_circuit(args.d, T, args.basis, p=args.p)
    dem_m, dem_p = detector_error_models(c)
    mechs = mechanisms_from_dem(dem_p)
    layout = detector_layout(args.d, T, args.basis)
    print("d=%d T=%d basis=%s p=%g" % (args.d, T, args.basis.upper(), args.p))
    print("qubits=%d measurements=%d detectors=%d observables=%d"
          % (c.num_qubits, c.num_measurements, c.num_detectors, c.num_observables))
    print("mechanisms (distinct symptoms, undecomposed model): %d" % (mechs.n,))
    for k, v in sorted(dem_statistics(dem_m, layout).items()):
        print("%-45s %d" % (k, v))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(str(c))
            f.write("\n")
        print("wrote %s" % (args.out,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
