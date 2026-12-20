#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
encode.py -- detection events -> the pre-decoder's input tensor, and the meaning of the
output voxels (orientation XV = public "O1" only).

Specification: reports/01_runner_spec.md sections 2.3, 3.1-3.4 and 5.1, which describe
NVIDIA/Ising-Decoding at commit 12bbeb13 (code/data/predecoder_transform.py:63-163 "pt:",
code/qec/surface_code/data_mapping.py "dm:").  No NVIDIA code is imported here.

Detector vector of one shot (length 2*T*h, h = (d*d-1)/2), in groups of h:
    g = 0        basis-type stabilisers, round 0
    g = 2t-1     X stabilisers, round t        (t = 1..T-1)
    g = 2t       Z stabilisers, round t        (t = 1..T-1)
    g = 2T-1     readout ("boundary") detectors; never shown to the network

Input tensor trainX, float32, shape (B, 4, T, d, d), axes (shot, channel, round, row i, col j):
    channel 0  X syndrome of stabiliser s written at cell stab_x[s] = i*d + j
    channel 1  Z syndrome at cell stab_z[s]
    channel 2  X presence: 1 (weight 4), 0.5 (weight 2), 0 (no X stabiliser at the cell)
    channel 3  Z presence
  In X memory the Z syndrome AND the Z presence are zero at t = 0 and t = T-1
  (the X ones in Z memory).  Values are exactly 0, 0.5 or 1.

Output voxels (B, 4, T, d, d):
    channel 0  Z correction on data qubit q = i*d + j "in round t"
    channel 1  X correction on data qubit q
    channel 2  measurement flip of the X stabiliser whose cell is (i, j); other cells unused
    channel 3  measurement flip of the Z stabiliser whose cell is (i, j); other cells unused
  Three classes of output voxel (stop rule 1 counts only the first as "decisions"):
    decision    changes the runner's output          decision_voxel_mask   2,097 / 6,409 per shot
    read-only   read by the runner, changes nothing  read_only_voxel_mask     81 /   169 per shot
    never read  channels 2 and 3 off the stabiliser cells                  (at d = T = 9 / 13)
"""
from __future__ import annotations

import functools

import numpy as np

import circuit as _circuit


def _closed_form_maps(d):
    """Stabiliser order, supports, grid cells and presence weights in closed form
    (spec section 2.3; these are the loops of dm:34-65, 207-234, 347-381, 451-482, 637-744)."""
    n = d * d
    h = (n - 1) // 2
    m = (d - 1) // 2
    stab_x = np.empty(h, dtype=np.int64)
    stab_z = np.empty(h, dtype=np.int64)
    w_x = np.zeros(n, dtype=np.float64)
    w_z = np.zeros(n, dtype=np.float64)
    Hx = np.zeros((h, n), dtype=np.uint8)
    Hz = np.zeros((h, n), dtype=np.uint8)

    k = 0
    for r in range(d - 1):                      # X stabilisers, row by row
        if r % 2 == 0:
            for c in range(m):                  # bulk: cell = top-left data qubit
                cell = r * d + 2 * c
                stab_x[k] = cell
                w_x[cell] = 1.0
                Hx[k, [cell, cell + 1, cell + d, cell + d + 1]] = 1
                k += 1
            cell = r * d + d - 1                # right edge: cell = top data qubit
            stab_x[k] = cell
            w_x[cell] = 0.5
            Hx[k, [cell, cell + d]] = 1
            k += 1
        else:
            cell = r * d                        # left edge: cell = top data qubit
            stab_x[k] = cell
            w_x[cell] = 0.5
            Hx[k, [cell, cell + d]] = 1
            k += 1
            for c in range(m):
                cell = r * d + 2 * c + 1
                stab_x[k] = cell
                w_x[cell] = 1.0
                Hx[k, [cell, cell + 1, cell + d, cell + d + 1]] = 1
                k += 1
    if k != h:
        raise AssertionError("X stabiliser count")

    k = 0
    for c in range(d - 1):                      # Z stabilisers, column by column
        if c % 2 == 0:
            cell = c + 1                        # top edge, support {c, c+1}: cell = right data qubit
            stab_z[k] = cell
            w_z[cell] = 0.5
            Hz[k, [c, c + 1]] = 1
            k += 1
            for kk in range(1, m + 1):          # bulk: cell = top-right data qubit
                base = (2 * kk - 1) * d + c
                cell = base + 1
                stab_z[k] = cell
                w_z[cell] = 1.0
                Hz[k, [base, base + 1, base + d, base + d + 1]] = 1
                k += 1
        else:
            for kk in range(m):
                base = 2 * kk * d + c
                cell = base + 1
                stab_z[k] = cell
                w_z[cell] = 1.0
                Hz[k, [base, base + 1, base + d, base + d + 1]] = 1
                k += 1
            base = (d - 1) * d + c              # bottom edge, support {base, base+1}: cell = right data qubit
            cell = base + 1
            stab_z[k] = cell
            w_z[cell] = 0.5
            Hz[k, [base, base + 1]] = 1
            k += 1
    if k != h:
        raise AssertionError("Z stabiliser count")
    return stab_x, stab_z, w_x, w_z, Hx, Hz


def _geometry_maps(d):
    """The same objects derived independently from the circuit geometry:
    X cell = top-left of the support (top for a vertical pair); Z cell = top-right
    (right for a horizontal pair); weight 1 for four qubits, 0.5 for two."""
    g = _circuit.geometry(d)
    n, h = g.n_data, g.h
    stab_x = np.empty(h, dtype=np.int64)
    stab_z = np.empty(h, dtype=np.int64)
    w_x = np.zeros(n, dtype=np.float64)
    w_z = np.zeros(n, dtype=np.float64)
    for s in range(h):
        sup = np.flatnonzero(g.hx[s])
        stab_x[s] = int(sup.min())                               # smallest row, then smallest column
        w_x[stab_x[s]] = 1.0 if len(sup) == 4 else 0.5
        sup = np.flatnonzero(g.hz[s])
        top = int((sup // d).min())
        stab_z[s] = int(max(q for q in sup.tolist() if q // d == top))   # top row, largest column
        w_z[stab_z[s]] = 1.0 if len(sup) == 4 else 0.5
    return stab_x, stab_z, w_x, w_z, g.hx.copy(), g.hz.copy()


@functools.lru_cache(maxsize=None)
def stab_maps(d):
    """dict with stab_x, stab_z (h,), w_x, w_z (d*d,), Hx, Hz (h, d*d) uint8, Lx, Lz (d*d,) uint8.
    Computed twice (closed form and from the circuit geometry); any disagreement raises."""
    d = int(d)
    a = _closed_form_maps(d)
    b = _geometry_maps(d)
    names = ("stab_x", "stab_z", "w_x", "w_z", "Hx", "Hz")
    for name, u, v in zip(names, a, b):
        if not np.array_equal(u, v):
            raise AssertionError("closed-form and geometry-derived %s disagree at d=%d" % (name, d))
    stab_x, stab_z, w_x, w_z, Hx, Hz = a
    if len(set(stab_x.tolist())) != len(stab_x) or len(set(stab_z.tolist())) != len(stab_z):
        raise AssertionError("two stabilisers of one type share a grid cell")
    g = _circuit.geometry(d)
    return {"d": d, "h": g.h, "stab_x": stab_x, "stab_z": stab_z, "w_x": w_x, "w_z": w_z,
            "Hx": Hx, "Hz": Hz, "Lx": g.lx.copy(), "Lz": g.lz.copy()}


def _check_dets(dets, d, T):
    dets = np.asarray(dets)
    if dets.ndim != 2:
        raise ValueError("dets must be 2-D (shots, detectors), got shape %r" % (dets.shape,))
    h = (d * d - 1) // 2
    if dets.shape[1] != 2 * T * h:
        raise ValueError("dets has %d columns, expected 2*T*h = %d (d=%d, T=%d)" % (dets.shape[1], 2 * T * h, d, T))
    if T < 2:
        raise ValueError("T must be >= 2")
    return dets.astype(np.uint8, copy=False), h


def syndromes_from_dets(dets, d, T, basis):
    """(x_syn, z_syn), each uint8 of shape (B, T, h): the masked syndrome differences the
    runner uses both as network input and in the residual (pt:105-124)."""
    basis = str(basis).upper()
    dets, h = _check_dets(dets, d, T)
    B = dets.shape[0]
    grp = dets.reshape(B, 2 * T, h)
    x_syn = np.zeros((B, T, h), dtype=np.uint8)
    z_syn = np.zeros((B, T, h), dtype=np.uint8)
    if basis == "X":
        x_syn[:, 0] = grp[:, 0]
        for t in range(1, T):
            x_syn[:, t] = grp[:, 2 * t - 1]
        for t in range(1, T - 1):               # Z: zero at t = 0 and at t = T-1
            z_syn[:, t] = grp[:, 2 * t]
    elif basis == "Z":
        z_syn[:, 0] = grp[:, 0]
        for t in range(1, T):
            z_syn[:, t] = grp[:, 2 * t]
        for t in range(1, T - 1):               # X: zero at t = 0 and at t = T-1
            x_syn[:, t] = grp[:, 2 * t - 1]
    else:
        raise ValueError("basis must be 'X' or 'Z'")
    return x_syn, z_syn


def represented_mask(d, T, basis):
    """bool (2*T*h,): True for the detectors whose value reaches the network input.
    False for the readout group and for the non-basis group of the final round."""
    basis = str(basis).upper()
    h = (d * d - 1) // 2
    m = np.ones(2 * T * h, dtype=bool)
    m[(2 * T - 1) * h:] = False                             # readout group
    if basis == "X":
        m[(2 * T - 2) * h:(2 * T - 1) * h] = False          # Z stabilisers of round T-1
    elif basis == "Z":
        m[(2 * T - 3) * h:(2 * T - 2) * h] = False          # X stabilisers of round T-1
    else:
        raise ValueError("basis must be 'X' or 'Z'")
    return m


def encode(dets, d, T, basis):
    """Detection events (B, 2*T*h) -> trainX float32 (B, 4, T, d, d)."""
    basis = str(basis).upper()
    maps = stab_maps(d)
    x_syn, z_syn = syndromes_from_dets(dets, d, T, basis)
    B = x_syn.shape[0]
    n = d * d
    out = np.zeros((B, 4, T, n), dtype=np.float32)
    out[:, 0][:, :, maps["stab_x"]] = x_syn
    out[:, 1][:, :, maps["stab_z"]] = z_syn
    mask = np.ones(T, dtype=np.float32)
    mask[0] = 0.0
    mask[T - 1] = 0.0
    wx = maps["w_x"].astype(np.float32)
    wz = maps["w_z"].astype(np.float32)
    if basis == "X":
        out[:, 2] = wx[None, None, :]
        out[:, 3] = (mask[:, None] * wz[None, :])[None]
    else:
        out[:, 2] = (mask[:, None] * wx[None, :])[None]
        out[:, 3] = wz[None, None, :]
    return out.reshape(B, 4, T, d, d)


def decode_input(trainX, d, T, basis):
    """Inverse of encode on the represented detectors: returns (dets, mask) where dets is
    uint8 (B, 2*T*h) with zeros at non-represented positions and mask = represented_mask."""
    basis = str(basis).upper()
    maps = stab_maps(d)
    h = maps["h"]
    x = np.asarray(trainX)
    if x.shape[1:] != (4, T, d, d):
        raise ValueError("trainX has shape %r, expected (B, 4, %d, %d, %d)" % (x.shape, T, d, d))
    B = x.shape[0]
    flat = x.reshape(B, 4, T, d * d)
    xs = flat[:, 0][:, :, maps["stab_x"]]
    zs = flat[:, 1][:, :, maps["stab_z"]]
    if not (np.isin(xs, (0.0, 1.0)).all() and np.isin(zs, (0.0, 1.0)).all()):
        raise ValueError("syndrome channels must contain only 0 and 1")
    xs = xs.astype(np.uint8)
    zs = zs.astype(np.uint8)
    dets = np.zeros((B, 2 * T, h), dtype=np.uint8)
    if basis == "X":
        dets[:, 0] = xs[:, 0]
        for t in range(1, T):
            dets[:, 2 * t - 1] = xs[:, t]
        for t in range(1, T - 1):
            dets[:, 2 * t] = zs[:, t]
    else:
        dets[:, 0] = zs[:, 0]
        for t in range(1, T):
            dets[:, 2 * t] = zs[:, t]
        for t in range(1, T - 1):
            dets[:, 2 * t - 1] = xs[:, t]
    return dets.reshape(B, 2 * T * h), represented_mask(d, T, basis)


def used_voxel_mask(d, T):
    """bool (4, T, d, d): the output voxels the runner actually READS.  Channels 0 and 1:
    every cell.  Channels 2 and 3: only the cells that carry a stabiliser of that type.
    2*T*d*d + 2*T*h voxels per shot (2,178 at d = T = 9; 6,578 at d = T = 13).  Not every
    voxel that is read can change the runner's output: see decision_voxel_mask."""
    maps = stab_maps(d)
    m = np.zeros((4, T, d * d), dtype=bool)
    m[0] = True
    m[1] = True
    m[2][:, maps["stab_x"]] = True
    m[3][:, maps["stab_z"]] = True
    return m.reshape(4, T, d, d)


# Stop rule 1, final text (REGLAS_DE_PARADA.md, block "Segundo cambio", "Que es un caso y que es
# una decision"): a DECISION is an output voxel that changes the result of NVIDIA's program,
# 2,097 per shot at distance 9 and 6,409 at distance 13; the program also reads 81 and 169
# voxels per shot that change nothing.  Keys are (d, T); the rules audit T = d.
DECISIONS_PER_SHOT = {(9, 9): 2097, (13, 13): 6409}
READ_ONLY_PER_SHOT = {(9, 9): 81, (13, 13): 169}


def decision_voxel_mask(d, T, basis):
    """bool (4, T, d, d): the DECISIONS of stop rule 1 = the output voxels whose value can change
    what NVIDIA's program returns (the residual syndrome or pre_L).

    It is used_voxel_mask(d, T) minus the d*d voxels of one data-correction channel at round 0:
      X memory: channel 1 (X corrections) at t = 0.  They enter only S_Z(., 0) = H_Z . xc(., 0),
                which enters only R_Z(., 0); the residual layout starts with R_X(., 0) and never
                contains R_Z(., 0), and pre_L in X memory is built from channel 0 only
                (NVIDIA code/evaluation/logical_error_rate.py:757, 773-774, 784-797).
      Z memory: channel 0 (Z corrections) at t = 0, by the same argument with X and Z exchanged.
    Every other read voxel changes the output: a data correction at round t flips R(., t) of at
    least one stabiliser of the other type (every data qubit lies in one), and a predicted
    measurement flip at round t enters R(., t) and R(., t+1), of which at least one is in the
    residual.  tests/test_pipeline.py checks this voxel by voxel against pipeline.postprocess.

    Count: 2*T*d*d + 2*T*h - d*d per shot.  The two counts written in the rules (2,097 at
    d = T = 9, 6,409 at d = T = 13) are asserted here."""
    basis = str(basis).upper()
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z'")
    d, T = int(d), int(T)
    m = used_voxel_mask(d, T)
    if basis == "X":
        m[1, 0] = False
    else:
        m[0, 0] = False
    h = (d * d - 1) // 2
    n = int(m.sum())
    if n != 2 * T * d * d + 2 * T * h - d * d:
        raise AssertionError("decision mask at d=%d T=%d %s has %d voxels, expected %d"
                             % (d, T, basis, n, 2 * T * d * d + 2 * T * h - d * d))
    declared = DECISIONS_PER_SHOT.get((d, T))
    if declared is not None and n != declared:
        raise AssertionError("decision mask at d=%d T=%d %s has %d voxels; REGLAS_DE_PARADA.md declares %d"
                             % (d, T, basis, n, declared))
    return m


def read_only_voxel_mask(d, T, basis):
    """bool (4, T, d, d): the voxels NVIDIA's program reads although they cannot change its
    result (used_voxel_mask and not decision_voxel_mask): d*d per shot, 81 at d = 9 and 169 at
    d = 13.  Stop rule 1 has them compared and reported; they neither count nor stop."""
    d, T = int(d), int(T)
    m = used_voxel_mask(d, T) & ~decision_voxel_mask(d, T, basis)
    n = int(m.sum())
    if n != d * d:
        raise AssertionError("read-only mask at d=%d T=%d has %d voxels, expected %d" % (d, T, n, d * d))
    declared = READ_ONLY_PER_SHOT.get((d, T))
    if declared is not None and n != declared:
        raise AssertionError("read-only mask at d=%d T=%d has %d voxels; REGLAS_DE_PARADA.md declares %d"
                             % (d, T, n, declared))
    return m


def corrections_from_decisions(dec, d):
    """Decisions (B, 4, T, d, d) of 0/1 -> physical meaning:
        z_corr (B, T, d*d)  Z correction on data qubit q at round t      (channel 0)
        x_corr (B, T, d*d)  X correction on data qubit q at round t      (channel 1)
        sx     (B, T, h)    predicted measurement flip of X stabiliser s (channel 2 at stab_x[s])
        sz     (B, T, h)    predicted measurement flip of Z stabiliser s (channel 3 at stab_z[s])"""
    maps = stab_maps(d)
    dec = np.asarray(dec)
    if dec.ndim != 5 or dec.shape[1] != 4 or dec.shape[3] != d or dec.shape[4] != d:
        raise ValueError("decisions must have shape (B, 4, T, %d, %d), got %r" % (d, d, dec.shape))
    B, _, T = dec.shape[:3]
    flat = dec.reshape(B, 4, T, d * d).astype(np.uint8, copy=False)
    return {
        "z_corr": flat[:, 0],
        "x_corr": flat[:, 1],
        "sx": flat[:, 2][:, :, maps["stab_x"]],
        "sz": flat[:, 3][:, :, maps["stab_z"]],
    }


def describe_voxel(c, t, i, j, d):
    """One-line meaning of output voxel (channel c, round t, row i, column j)."""
    maps = stab_maps(d)
    q = i * d + j
    if c == 0:
        return "Z correction on data qubit %d (row %d, col %d), round %d" % (q, i, j, t)
    if c == 1:
        return "X correction on data qubit %d (row %d, col %d), round %d" % (q, i, j, t)
    if c in (2, 3):
        key = "stab_x" if c == 2 else "stab_z"
        typ = "X" if c == 2 else "Z"
        hit = np.flatnonzero(maps[key] == q)
        if len(hit) == 0:
            return "channel %d at cell (%d, %d), round %d: no %s stabiliser here (unused output)" % (c, i, j, t, typ)
        return "measurement flip of %s stabiliser %d (cell row %d, col %d), round %d" % (typ, int(hit[0]), i, j, t)
    raise ValueError("channel must be 0..3")
