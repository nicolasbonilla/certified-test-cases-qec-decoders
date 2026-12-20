# -*- coding: utf-8 -*-
"""Self-checks of pipeline.py: the residual formulas against a second implementation
written with plain loops, hand cases, the threshold, and an end-to-end run with a
synthetic network that never proposes a correction."""
from __future__ import annotations

import numpy as np

import circuit
import encode
import model
import pipeline


def _oracle(dets, dec, d, T, basis):
    """Residual and pre_L written entry by entry from the specification (section 5)."""
    m = encode.stab_maps(d)
    h = m["h"]
    n = d * d
    B = dets.shape[0]
    res = np.zeros((B, 2 * T * h), dtype=np.uint8)
    pre = np.zeros(B, dtype=np.uint8)
    for b in range(B):
        for typ in ("X", "Z"):
            H = m["Hx"] if typ == "X" else m["Hz"]
            cells = m["stab_x"] if typ == "X" else m["stab_z"]
            ch_data = 0 if typ == "X" else 1       # Z corrections (channel 0) flip X stabilisers
            ch_syn = 2 if typ == "X" else 3
            for t in range(T):
                g = (2 * t - 1) if typ == "X" else (2 * t)      # detector group of this type at round t >= 1
                for s in range(h):
                    if typ == basis:
                        syn = int(dets[b, s]) if t == 0 else int(dets[b, g * h + s])
                    else:
                        syn = 0 if (t == 0 or t == T - 1) else int(dets[b, g * h + s])
                    i, j = divmod(int(cells[s]), d)
                    val = syn ^ int(dec[b, ch_syn, t, i, j])
                    if t >= 1:
                        val ^= int(dec[b, ch_syn, t - 1, i, j])
                    for q in range(n):
                        if H[s, q]:
                            val ^= int(dec[b, ch_data, t, q // d, q % d])
                    if t == 0:
                        if typ == basis:
                            res[b, s] = val
                    else:
                        res[b, g * h + s] = val
        res[b, (2 * T - 1) * h:] = dets[b, (2 * T - 1) * h:]
        if basis == "X":
            pre[b] = sum(int(dec[b, 0, t, 0, j]) for t in range(T) for j in range(d)) % 2
        else:
            pre[b] = sum(int(dec[b, 1, t, i, 0]) for t in range(T) for i in range(d)) % 2
    return pre, res


def test_threshold_is_inclusive():
    lg = np.array([-1.0, -1e-300, -0.0, 0.0, 1e-300, 2.0])
    assert pipeline.threshold(lg).tolist() == [0, 0, 1, 1, 1, 1]


def test_postprocess_matches_loop_oracle():
    rng = np.random.default_rng(2026)
    for d, T in ((3, 2), (3, 4), (5, 3)):
        h = (d * d - 1) // 2
        for basis in ("X", "Z"):
            dets = rng.integers(0, 2, size=(3, 2 * T * h), dtype=np.uint8)
            dec = (rng.random(size=(3, 4, T, d, d)) < 0.2).astype(np.uint8)
            pre, res = pipeline.postprocess(dets, dec, d, T, basis)
            pre_o, res_o = _oracle(dets, dec, d, T, basis)
            assert np.array_equal(pre, pre_o), (d, T, basis)
            assert np.array_equal(res, res_o), (d, T, basis, np.flatnonzero(res != res_o)[:10])


def test_postprocess_hand_cases():
    d, T, h = 3, 3, 4
    zero_dec = np.zeros((1, 4, T, d, d), dtype=np.uint8)
    dets = np.zeros((1, 2 * T * h), dtype=np.uint8)
    dets[0, [1, h + 2, 2 * h + 0, 4 * h + 3, 5 * h + 1]] = 1     # one event in several groups
    # (1) no decision: X memory keeps everything except the Z group of the final round (group 4)
    pre, res = pipeline.postprocess(dets, zero_dec, d, T, "X")
    want = dets.copy()
    want[0, 4 * h:5 * h] = 0
    assert pre.tolist() == [0] and np.array_equal(res, want)
    # (1') no decision in Z memory: the X group of the final round (group 3) is dropped instead
    pre, res = pipeline.postprocess(dets, zero_dec, d, T, "Z")
    want = dets.copy()
    want[0, 3 * h:4 * h] = 0
    assert pre.tolist() == [0] and np.array_equal(res, want)
    # (2) one Z correction on data qubit 1 (row 0, col 1) at round 1, X memory:
    #     flips X stabiliser 0 (support {0,1,3,4}) at round 1 only (group 1), and X_L (row 0)
    dec = zero_dec.copy()
    dec[0, 0, 1, 0, 1] = 1
    pre, res = pipeline.postprocess(np.zeros_like(dets), dec, d, T, "X")
    want = np.zeros_like(dets)
    want[0, 1 * h + 0] = 1
    assert pre.tolist() == [1] and np.array_equal(res, want)
    #     the same correction on data qubit 4 (row 1, col 1): X stabilisers 0 and 3, no logical flip
    dec = zero_dec.copy()
    dec[0, 0, 2, 1, 1] = 1
    pre, res = pipeline.postprocess(np.zeros_like(dets), dec, d, T, "X")
    want = np.zeros_like(dets)
    want[0, 3 * h + 0] = 1
    want[0, 3 * h + 3] = 1
    assert pre.tolist() == [0] and np.array_equal(res, want)
    # (3) one predicted measurement flip of X stabiliser 2 (cell 3 = row 1, col 0) at round 0:
    #     toggles the residual of that stabiliser at rounds 0 and 1 (groups 0 and 1)
    dec = zero_dec.copy()
    dec[0, 2, 0, 1, 0] = 1
    pre, res = pipeline.postprocess(np.zeros_like(dets), dec, d, T, "X")
    want = np.zeros_like(dets)
    want[0, 0 * h + 2] = 1
    want[0, 1 * h + 2] = 1
    assert pre.tolist() == [0] and np.array_equal(res, want)
    #     at the last round it toggles only that round (group 2T-3 = 3); nothing reaches the readout group
    dec = zero_dec.copy()
    dec[0, 2, 2, 1, 0] = 1
    pre, res = pipeline.postprocess(np.zeros_like(dets), dec, d, T, "X")
    want = np.zeros_like(dets)
    want[0, 3 * h + 2] = 1
    assert np.array_equal(res, want)
    # (4) one X correction on data qubit 0 at round 0, Z memory: Z stabiliser 0 (support {0,1})
    #     at round 0 (group 0) and Z_L (column 0)
    dec = zero_dec.copy()
    dec[0, 1, 0, 0, 0] = 1
    pre, res = pipeline.postprocess(np.zeros_like(dets), dec, d, T, "Z")
    want = np.zeros_like(dets)
    want[0, 0] = 1
    assert pre.tolist() == [1] and np.array_equal(res, want)
    # (5) a decision on an unused voxel (channel 3 at cell 0, which carries no Z stabiliser) does nothing
    dec = zero_dec.copy()
    dec[0, 3, 1, 0, 0] = 1
    pre, res = pipeline.postprocess(dets, dec, d, T, "X")
    pre0, res0 = pipeline.postprocess(dets, zero_dec, d, T, "X")
    assert np.array_equal(res, res0) and np.array_equal(pre, pre0)


def test_decisions_are_exactly_the_voxels_that_change_the_output():
    # Stop rule 1 calls "decision" an output voxel that changes the result of NVIDIA's program.  The
    # post-processing is linear over GF(2) in the thresholded outputs, so a voxel changes the result
    # (for any syndrome and any other outputs) exactly when setting it alone, on the zero syndrome,
    # gives a non-zero residual or pre_L.  That set must be encode.decision_voxel_mask, voxel by voxel,
    # with the counts written in REGLAS_DE_PARADA.md: 2,097 at d = T = 9 and 6,409 at d = T = 13.
    for d, T in ((3, 2), (3, 3), (5, 4), (9, 9), (13, 13)):
        h = (d * d - 1) // 2
        nvox = 4 * T * d * d
        used = encode.used_voxel_mask(d, T).reshape(-1)
        for basis in ("X", "Z"):
            changes = np.zeros(nvox, dtype=bool)
            for lo in range(0, nvox, 1024):
                hi = min(nvox, lo + 1024)
                dec = np.zeros((hi - lo, nvox), dtype=np.uint8)
                dec[np.arange(hi - lo), np.arange(lo, hi)] = 1          # row k: only voxel lo + k is set
                zero = np.zeros((hi - lo, 2 * T * h), dtype=np.uint8)
                pre, res = pipeline.postprocess(zero, dec.reshape(hi - lo, 4, T, d, d), d, T, basis)
                changes[lo:hi] = pre.astype(bool) | res.any(axis=1)
            mask = encode.decision_voxel_mask(d, T, basis).reshape(-1)
            assert np.array_equal(changes, mask), (d, T, basis, np.flatnonzero(changes != mask)[:10])
            assert int(changes.sum()) == 2 * T * d * d + 2 * T * h - d * d
            # the voxels the runner reads without effect: read, but they change nothing
            ro = encode.read_only_voxel_mask(d, T, basis).reshape(-1)
            assert np.array_equal(ro, used & ~changes) and int(ro.sum()) == d * d
        if (d, T) == (9, 9):
            assert int(changes.sum()) == 2097
        if (d, T) == (13, 13):
            assert int(changes.sum()) == 6409


def _constant_net(value):
    """A one-layer network whose every logit equals `value` (weights 0, bias = value)."""
    return model.Net.from_arrays([(np.zeros((4, 4, 3, 3, 3)), np.full(4, float(value)))])


def test_end_to_end_with_a_network_that_never_corrects():
    d, T = 3, 3
    h = 4
    net = _constant_net(-1.0)
    for basis in ("X", "Z"):
        c = circuit.build_circuit(d, T, basis, p=0.006)
        matcher, dem = pipeline.build_matcher(c)
        assert dem.num_detectors == 2 * h * T
        dets, obs = c.compile_detector_sampler(seed=77).sample(400, separate_observables=True)
        dets = dets.astype(np.uint8)
        obs = obs.astype(np.uint8)[:, 0]
        out = pipeline.run_pipeline(net, matcher, dets, d, T, basis, mode="f64", batch=64, keep_logits=5)
        assert out["logits"].shape == (5, 4, T, d, d) and (out["logits"] == -1.0).all()
        assert not out["dec_packed"].any() and not out["pre_L"].any() and not out["n_used_on"].any()
        assert (out["margin_used"] == 1.0).all() and (out["max_used"] == -1.0).all()
        assert not out["n_dec_on"].any() and not out["n_readonly_on"].any()
        assert (out["margin_dec"] == 1.0).all() and (out["max_dec"] == -1.0).all()
        want = dets.copy()
        drop = 4 if basis == "X" else 3                 # the other type's group of the final round
        want[:, drop * h:(drop + 1) * h] = 0
        assert np.array_equal(out["residual"], want)
        base = pipeline.pm_decode(matcher, dets)
        assert base.shape == (400,) and out["final"].shape == (400,)
        assert np.array_equal(out["final"], out["pm_residual"])
        # dropping detectors of the other stabiliser type should not change the logical
        # prediction (NVIDIA's own test asserts this on 32 shots); reported, not asserted
        n_diff = int((out["final"] != base).sum())
        print("      d=3 T=3 %s: zero-correction pipeline differs from PyMatching alone on %d of 400 shots; "
              "PyMatching alone wrong on %d" % (basis, n_diff, int((base != obs).sum())))
        # every low-precision mode gives the same (trivial) decisions for this network
        for mode in ("f32", "fp16", "bf16"):
            o2 = pipeline.run_network(net, dets[:32], d, T, basis, mode=mode)
            assert np.array_equal(o2["residual"], want[:32])


def test_end_to_end_with_a_network_that_always_corrects():
    # logits identically 0 -> every decision is 1 (threshold is inclusive); the vectorised
    # post-processing must still agree with the loop oracle
    d, T = 3, 3
    net = _constant_net(0.0)
    rng = np.random.default_rng(4)
    dets = rng.integers(0, 2, size=(5, 2 * T * 4), dtype=np.uint8)
    for basis in ("X", "Z"):
        out = pipeline.run_network(net, dets, d, T, basis)
        ones = np.ones((5, 4, T, d, d), dtype=np.uint8)
        pre_o, res_o = _oracle(dets, ones, d, T, basis)
        assert np.array_equal(out["pre_L"], pre_o) and np.array_equal(out["residual"], res_o)
        assert (out["n_used_on"] == int(encode.used_voxel_mask(d, T).sum())).all()
        assert (out["margin_used"] == 0.0).all()
        # decisions (voxels that change the output) and the d*d voxels read without effect
        assert (out["n_dec_on"] == int(encode.decision_voxel_mask(d, T, basis).sum())).all()
        assert (out["n_readonly_on"] == d * d).all() and (out["n_dec_on"] + out["n_readonly_on"] == out["n_used_on"]).all()
        assert (out["margin_dec"] == 0.0).all() and (out["max_dec"] == 0.0).all()
