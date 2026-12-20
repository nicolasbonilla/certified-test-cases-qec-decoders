#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline.py -- threshold, corrections, residual syndrome, PyMatching and logical outcome,
for "pre-decoder + PyMatching" and for PyMatching alone (orientation XV only).

Specification: reports/01_runner_spec.md sections 5 and 6, describing
NVIDIA code/evaluation/logical_error_rate.py at commit 12bbeb13 ("ler:LINE" below).

  decision      dec = (logit >= 0.0) on all four channels, inclusive            (ler:363-372)
  corrections   zc, xc = channels 0, 1 flattened row-major (q = i*d + j)        (ler:753-754)
                sx[s,t] = dec[2, t, cell stab_x[s]],  sz[s,t] = dec[3, t, cell stab_z[s]]
  induced       S_X = H_X . zc (mod 2),  S_Z = H_Z . xc (mod 2), per round      (ler:769, 777)
  residual      R(.,0) = syn(.,0) + s(.,0) + S(.,0)
                R(.,t) = syn(.,t) + s(.,t) + s(.,t-1) + S(.,t)   (t >= 1), mod 2, for X and Z,
                where syn is the MASKED syndrome (the non-basis type is 0 at t = 0 and
                t = T-1, so the raw non-basis detection events of the final round are
                dropped: this is in NVIDIA's code and is replicated on purpose)  (ler:781-787)
  layout        [R_basis(.,0)] + for t = 1..T-1: [R_X(.,t), R_Z(.,t)] + [raw readout group]
                                                                                 (ler:789-797)
  pre_L         parity over all rounds of the Z corrections on X_L (row 0) in X memory,
                of the X corrections on Z_L (column 0) in Z memory              (ler:627-639, 773-774)
  matcher       pymatching.Matching.from_detector_error_model(
                    circuit.detector_error_model(decompose_errors=True,
                                                 approximate_disjoint_errors=True))  (ler:1031-1034)
  pipeline      final = pre_L XOR matcher.decode_batch(residual)                 (ler:1457-1469)
  baseline      matcher.decode_batch(raw detectors)                              (ler:1056)
  logical error final != observable (resp. baseline != observable)
"""
from __future__ import annotations

import numpy as np
import pymatching

import circuit as _circuit
import encode as _encode
import model as _model
from _util import pack_bits


def threshold(logits):
    """uint8 decisions: 1 where logit >= 0.0 (a logit of exactly 0, or -0.0, counts as 1)."""
    return (np.asarray(logits) >= 0.0).astype(np.uint8)


def postprocess(dets, dec, d, T, basis):
    """dets (B, 2*T*h) 0/1, dec (B, 4, T, d, d) 0/1  ->  (pre_L (B,) uint8, residual (B, 2*T*h) uint8)."""
    basis = str(basis).upper()
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z'")
    maps = _encode.stab_maps(d)
    h = maps["h"]
    dets = np.asarray(dets).astype(np.uint8, copy=False)
    B = dets.shape[0]
    if dets.shape[1] != 2 * T * h:
        raise ValueError("dets has %d columns, expected %d" % (dets.shape[1], 2 * T * h))
    dec = np.asarray(dec)
    if dec.shape != (B, 4, T, d, d):
        raise ValueError("decisions have shape %r, expected %r" % (dec.shape, (B, 4, T, d, d)))
    if not np.isin(dec, (0, 1)).all():
        raise ValueError("decisions must be 0 or 1")
    cor = _encode.corrections_from_decisions(dec, d)
    zc = cor["z_corr"].astype(np.int64)             # (B, T, d*d)
    xc = cor["x_corr"].astype(np.int64)
    sx = cor["sx"].astype(np.uint8)                 # (B, T, h)
    sz = cor["sz"].astype(np.uint8)
    S_X = ((zc @ maps["Hx"].T.astype(np.int64)) & 1).astype(np.uint8)   # (B, T, h)
    S_Z = ((xc @ maps["Hz"].T.astype(np.int64)) & 1).astype(np.uint8)
    x_syn, z_syn = _encode.syndromes_from_dets(dets, d, T, basis)      # masked, (B, T, h)

    R_X = x_syn ^ sx ^ S_X
    R_Z = z_syn ^ sz ^ S_Z
    R_X[:, 1:] ^= sx[:, :-1]
    R_Z[:, 1:] ^= sz[:, :-1]

    residual = np.zeros((B, 2 * T, h), dtype=np.uint8)
    residual[:, 0] = R_X[:, 0] if basis == "X" else R_Z[:, 0]
    for t in range(1, T):
        residual[:, 2 * t - 1] = R_X[:, t]
        residual[:, 2 * t] = R_Z[:, t]
    residual[:, 2 * T - 1] = dets.reshape(B, 2 * T, h)[:, 2 * T - 1]     # readout group, unmodified
    if basis == "X":
        pre_L = (zc[:, :, maps["Lx"].astype(bool)].sum(axis=(1, 2)) & 1).astype(np.uint8)
    else:
        pre_L = (xc[:, :, maps["Lz"].astype(bool)].sum(axis=(1, 2)) & 1).astype(np.uint8)
    return pre_L, residual.reshape(B, 2 * T * h)


def build_matcher(circuit):
    """(matcher, dem): exactly the runner's construction."""
    dem = _circuit.dem_for_matching(circuit)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    return matcher, dem


def pm_decode(matcher, dets):
    """PyMatching prediction of observable 0 for every row: uint8 (B,)."""
    arr = np.ascontiguousarray(np.asarray(dets), dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("pm_decode expects a 2-D array")
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=np.uint8)
    pred = np.asarray(matcher.decode_batch(arr), dtype=np.uint8).reshape(arr.shape[0], -1)
    if pred.shape[1] != 1:
        raise AssertionError("expected one observable, PyMatching returned %d" % (pred.shape[1],))
    return pred[:, 0].copy()


def run_network(net, dets, d, T, basis, mode="f64", bias_mode="fused", batch=None,
                keep_logits=0, progress=None):
    """Encode, forward, threshold and post-process every shot (no matching here).

    Returns a dict (three classes of voxel, see encode.py: DECISIONS change the runner's output
    and are what stop rules 1 and 2 count; READ-ONLY voxels are read by the runner but change
    nothing; USED = decisions + read-only = every voxel the runner reads):
      dec_packed    (N, ceil(4*T*d*d/8)) uint8   thresholded outputs of all voxels, numpy packbits per shot
      pre_L         (N,) uint8
      residual      (N, 2*T*h) uint8
      n_dec_on      (N,) int32     number of DECISIONS equal to 1
      n_readonly_on (N,) int32     number of read-only voxels equal to 1
      margin_dec    (N,) float64   min |logit| over the decisions
      max_dec       (N,) float64   largest logit over the decisions (negative = no decision fires)
      n_used_on     (N,) int32     number of used voxels equal to 1 (= n_dec_on + n_readonly_on)
      margin_used   (N,) float64   min |logit| over the used voxels
      max_used      (N,) float64   largest logit over the used voxels
      margin_all    (N,) float64   min |logit| over all voxels
      logits        (min(keep_logits, N), 4, T, d, d) float64 or None"""
    dets = np.ascontiguousarray(np.asarray(dets), dtype=np.uint8)
    N = dets.shape[0]
    nvox = 4 * T * d * d
    used = _encode.used_voxel_mask(d, T).reshape(-1)
    decm = _encode.decision_voxel_mask(d, T, basis).reshape(-1)
    ronly = _encode.read_only_voxel_mask(d, T, basis).reshape(-1)
    if batch is None:
        batch = _model.auto_batch(T, d, max(l.out_ch for l in net.layers))
    out = {
        "dec_packed": np.zeros((N, (nvox + 7) // 8), dtype=np.uint8),
        "pre_L": np.zeros(N, dtype=np.uint8),
        "residual": np.zeros((N, dets.shape[1]), dtype=np.uint8),
        "n_dec_on": np.zeros(N, dtype=np.int32),
        "n_readonly_on": np.zeros(N, dtype=np.int32),
        "margin_dec": np.zeros(N, dtype=np.float64),
        "max_dec": np.zeros(N, dtype=np.float64),
        "n_used_on": np.zeros(N, dtype=np.int32),
        "margin_used": np.zeros(N, dtype=np.float64),
        "margin_all": np.zeros(N, dtype=np.float64),
        "max_used": np.zeros(N, dtype=np.float64),
        "logits": None,
    }
    keep = int(min(max(keep_logits, 0), N))
    if keep:
        out["logits"] = np.zeros((keep, 4, T, d, d), dtype=np.float64)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        x = _encode.encode(dets[s:e], d, T, basis)
        lg = _model.forward(net, x, mode=mode, bias_mode=bias_mode)
        dec = threshold(lg)
        pre_L, res = postprocess(dets[s:e], dec, d, T, basis)
        flat = lg.reshape(e - s, nvox)
        bits = dec.reshape(e - s, nvox)
        out["dec_packed"][s:e] = pack_bits(dec)
        out["pre_L"][s:e] = pre_L
        out["residual"][s:e] = res
        out["n_dec_on"][s:e] = bits[:, decm].sum(axis=1)
        out["n_readonly_on"][s:e] = bits[:, ronly].sum(axis=1)
        out["margin_dec"][s:e] = np.abs(flat[:, decm]).min(axis=1)
        out["max_dec"][s:e] = flat[:, decm].max(axis=1)
        out["n_used_on"][s:e] = bits[:, used].sum(axis=1)
        out["margin_used"][s:e] = np.abs(flat[:, used]).min(axis=1)
        out["margin_all"][s:e] = np.abs(flat).min(axis=1)
        out["max_used"][s:e] = flat[:, used].max(axis=1)
        if keep and s < keep:
            k = min(e, keep)
            out["logits"][s:k] = lg[: k - s]
        if progress is not None:
            progress(e, N)
    return out


def run_pipeline(net, matcher, dets, d, T, basis, mode="f64", bias_mode="fused", batch=None,
                 keep_logits=0, progress=None):
    """run_network + matching.  Adds pm_residual (N,), final (N,) = pre_L XOR pm_residual."""
    out = run_network(net, dets, d, T, basis, mode=mode, bias_mode=bias_mode, batch=batch,
                      keep_logits=keep_logits, progress=progress)
    out["pm_residual"] = pm_decode(matcher, out["residual"])
    out["final"] = (out["pre_L"] ^ out["pm_residual"]).astype(np.uint8)
    return out
