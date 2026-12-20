# -*- coding: utf-8 -*-
"""Self-checks of encode.py: the d = 3 table derived by hand from NVIDIA's source
(reports/01_runner_spec.md section 2.3), agreement of the two derivations at every
distance used, masks, and the encode / inverse round trip."""
from __future__ import annotations

import numpy as np

import encode


def test_d3_table_by_hand():
    m = encode.stab_maps(3)
    assert m["h"] == 4
    assert m["stab_x"].tolist() == [0, 2, 3, 4]
    assert m["stab_z"].tolist() == [1, 4, 2, 8]
    assert m["w_x"].tolist() == [1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert m["w_z"].tolist() == [0.0, 0.5, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5]
    sup_x = [np.flatnonzero(r).tolist() for r in m["Hx"]]
    sup_z = [np.flatnonzero(r).tolist() for r in m["Hz"]]
    assert sup_x == [[0, 1, 3, 4], [2, 5], [3, 6], [4, 5, 7, 8]], sup_x
    assert sup_z == [[0, 1], [3, 4, 6, 7], [1, 2, 4, 5], [7, 8]], sup_z
    assert m["Lx"].tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0]
    assert m["Lz"].tolist() == [1, 0, 0, 1, 0, 0, 1, 0, 0]


def test_two_derivations_agree_at_all_distances():
    for d in (3, 5, 7, 9, 11, 13):
        m = encode.stab_maps(d)          # raises if closed form != geometry-derived
        h = (d * d - 1) // 2
        assert m["Hx"].shape == (h, d * d) and m["Hz"].shape == (h, d * d)
        assert int((m["w_x"] == 1.0).sum()) == (d - 1) ** 2 // 2
        assert int((m["w_x"] == 0.5).sum()) == d - 1
        assert int((m["w_z"] == 1.0).sum()) == (d - 1) ** 2 // 2
        assert int((m["w_z"] == 0.5).sum()) == d - 1
        # every stabiliser sits on one of its own data qubits
        for s in range(h):
            assert m["Hx"][s, m["stab_x"][s]] == 1 and m["Hz"][s, m["stab_z"][s]] == 1


def test_single_detector_lands_on_the_right_voxel():
    d, T = 3, 3
    h = 4
    # X memory, round 0, X stabiliser s = 1 (cell 2 = row 0, col 2)
    dets = np.zeros((1, 2 * T * h), dtype=np.uint8)
    dets[0, 0 * h + 1] = 1
    x = encode.encode(dets, d, T, "X")
    assert x.shape == (1, 4, T, d, d) and x.dtype == np.float32
    want = np.zeros((T, d, d), dtype=np.float32)
    want[0, 0, 2] = 1.0
    assert np.array_equal(x[0, 0], want) and not x[0, 1].any()
    # X memory, round 1, Z stabiliser s = 3 (cell 8 = row 2, col 2): group 2t = 2
    dets[:] = 0
    dets[0, 2 * h + 3] = 1
    x = encode.encode(dets, d, T, "X")
    want[:] = 0
    want[1, 2, 2] = 1.0
    assert np.array_equal(x[0, 1], want) and not x[0, 0].any()
    # X memory, round 1, X stabiliser s = 2 (cell 3 = row 1, col 0): group 2t-1 = 1
    dets[:] = 0
    dets[0, 1 * h + 2] = 1
    x = encode.encode(dets, d, T, "X")
    want[:] = 0
    want[1, 1, 0] = 1.0
    assert np.array_equal(x[0, 0], want) and not x[0, 1].any()
    # Z memory, round 0, Z stabiliser s = 0 (cell 1 = row 0, col 1): group 0
    dets[:] = 0
    dets[0, 0] = 1
    x = encode.encode(dets, d, T, "Z")
    want[:] = 0
    want[0, 0, 1] = 1.0
    assert np.array_equal(x[0, 1], want) and not x[0, 0].any()


def test_masks_and_values():
    rng = np.random.default_rng(5)
    for d, T in ((3, 2), (3, 3), (5, 4), (9, 9)):
        h = (d * d - 1) // 2
        m = encode.stab_maps(d)
        dets = rng.integers(0, 2, size=(4, 2 * T * h), dtype=np.uint8)
        for basis in ("X", "Z"):
            x = encode.encode(dets, d, T, basis)
            assert set(np.unique(x).tolist()) <= {0.0, 0.5, 1.0}
            syn_b, syn_o = (0, 1) if basis == "X" else (1, 0)      # basis-type and other-type syndrome channels
            pres_b, pres_o = (2, 3) if basis == "X" else (3, 2)
            wb = (m["w_x"] if basis == "X" else m["w_z"]).reshape(d, d)
            wo = (m["w_z"] if basis == "X" else m["w_x"]).reshape(d, d)
            for t in range(T):
                assert np.array_equal(x[0, pres_b, t], wb.astype(np.float32))
                if t in (0, T - 1):
                    assert not x[:, syn_o, t].any() and not x[:, pres_o, t].any()
                else:
                    assert np.array_equal(x[0, pres_o, t], wo.astype(np.float32))
            # readout group and the other type's final-round group never reach the input
            dets2 = dets.copy()
            mask = encode.represented_mask(d, T, basis)
            dets2[:, ~mask] ^= 1
            assert np.array_equal(encode.encode(dets2, d, T, basis), x)
            assert int((~mask).sum()) == 2 * h


def test_encode_inverse_round_trip():
    rng = np.random.default_rng(11)
    for d, T in ((3, 3), (5, 4), (7, 3)):
        h = (d * d - 1) // 2
        dets = rng.integers(0, 2, size=(6, 2 * T * h), dtype=np.uint8)
        for basis in ("X", "Z"):
            x = encode.encode(dets, d, T, basis)
            back, mask = encode.decode_input(x, d, T, basis)
            assert np.array_equal(back[:, mask], dets[:, mask])
            assert not back[:, ~mask].any()
            assert np.array_equal(encode.encode(back, d, T, basis), x)


def test_output_voxel_meaning():
    d, T = 3, 3
    used = encode.used_voxel_mask(d, T)
    assert used.shape == (4, T, d, d)
    assert used[0].all() and used[1].all()
    assert int(used[2].sum()) == T * 4 and int(used[3].sum()) == T * 4
    dec = np.zeros((1, 4, T, d, d), dtype=np.uint8)
    dec[0, 0, 1, 0, 2] = 1          # Z correction on data qubit 2, round 1
    dec[0, 1, 2, 2, 0] = 1          # X correction on data qubit 6, round 2
    dec[0, 2, 0, 1, 1] = 1          # X stabiliser at cell 4 -> s = 3
    dec[0, 3, 1, 0, 2] = 1          # Z stabiliser at cell 2 -> s = 2
    dec[0, 3, 2, 0, 0] = 1          # no Z stabiliser at cell 0: ignored
    cor = encode.corrections_from_decisions(dec, d)
    assert np.flatnonzero(cor["z_corr"][0, 1]).tolist() == [2] and int(cor["z_corr"].sum()) == 1
    assert np.flatnonzero(cor["x_corr"][0, 2]).tolist() == [6] and int(cor["x_corr"].sum()) == 1
    assert np.flatnonzero(cor["sx"][0, 0]).tolist() == [3] and int(cor["sx"].sum()) == 1
    assert np.flatnonzero(cor["sz"][0, 1]).tolist() == [2] and int(cor["sz"].sum()) == 1
    assert "X stabiliser 3" in encode.describe_voxel(2, 0, 1, 1, d)
    assert "unused" in encode.describe_voxel(3, 2, 0, 0, d)
    assert "data qubit 6" in encode.describe_voxel(1, 2, 2, 0, d)


def test_decision_and_read_only_masks_and_the_counts_written_in_the_rules():
    # REGLAS_DE_PARADA.md, final text of stop rule 1: 2,097 decisions per shot at distance 9 and 6,409 at
    # distance 13; NVIDIA's program reads 81 and 169 more cells per shot that change nothing
    assert encode.DECISIONS_PER_SHOT == {(9, 9): 2097, (13, 13): 6409}
    assert encode.READ_ONLY_PER_SHOT == {(9, 9): 81, (13, 13): 169}
    for d, T, n_dec, n_ro, n_used in ((9, 9, 2097, 81, 2178), (13, 13, 6409, 169, 6578), (3, 3, 69, 9, 78)):
        used = encode.used_voxel_mask(d, T)
        assert int(used.sum()) == n_used
        for basis in ("X", "Z"):
            dec = encode.decision_voxel_mask(d, T, basis)
            ro = encode.read_only_voxel_mask(d, T, basis)
            assert dec.shape == (4, T, d, d) and ro.shape == (4, T, d, d)
            assert int(dec.sum()) == n_dec and int(ro.sum()) == n_ro
            assert not (dec & ro).any() and np.array_equal(dec | ro, used)
            # the read-only cells are one whole data-correction channel at round 0:
            # X corrections (channel 1) in X memory, Z corrections (channel 0) in Z memory
            ch = 1 if basis == "X" else 0
            assert ro[ch, 0].all() and int(ro.sum()) == d * d
            assert dec[1 - ch].all() and dec[ch, 1:].all()
    # a size the rules do not mention: the same definition, nothing declared
    assert int(encode.decision_voxel_mask(5, 4, "X").sum()) == 2 * 4 * 25 + 2 * 4 * 12 - 25
    try:
        encode.decision_voxel_mask(3, 3, "Y")
    except ValueError:
        pass
    else:
        raise AssertionError("a basis other than X or Z was accepted")
