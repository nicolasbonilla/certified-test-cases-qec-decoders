# -*- coding: utf-8 -*-
"""Self-checks of model.py: hand-computed convolutions, GELU values, rounding rules,
a brute-force convolution written with plain loops, and loading a synthetic checkpoint."""
from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from fractions import Fraction

import numpy as np

import model


def _one_layer(W, b):
    return model.Net.from_arrays([(np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64))])


def test_conv_hand_case_rows_and_columns():
    # 1 input channel, 1 output channel, volume T=1, 2x2.  Only the kernel slice a=1 can
    # touch the single round.  W[0,0,1,be,ga] = 3*be + ga + 1  (1..9), bias 0.5.
    W = np.zeros((1, 1, 3, 3, 3))
    W[0, 0, 0] = 100.0          # must not contribute (they read rounds -1 and +1 = padding)
    W[0, 0, 2] = -100.0
    for be in range(3):
        for ga in range(3):
            W[0, 0, 1, be, ga] = 3 * be + ga + 1
    x = np.array([[1.0, 2.0], [3.0, 4.0]]).reshape(1, 1, 1, 2, 2)
    out = model.forward(_one_layer(W, [0.5]), x, mode="f64")
    assert out.shape == (1, 1, 1, 2, 2)
    # by hand (cross-correlation, zero padding):
    #   out(0,0) = 5*1 + 6*2 + 8*3 + 9*4 + .5 = 77.5      out(0,1) = 4*1 + 5*2 + 7*3 + 8*4 + .5 = 67.5
    #   out(1,0) = 2*1 + 3*2 + 5*3 + 6*4 + .5 = 47.5      out(1,1) = 1*1 + 2*2 + 4*3 + 5*4 + .5 = 37.5
    want = np.array([[77.5, 67.5], [47.5, 37.5]])
    assert np.array_equal(out[0, 0, 0], want), out[0, 0, 0]


def test_conv_hand_case_time_axis():
    # volume T=2, 1x1.  Only W[.,.,a,1,1] matters: a=0 reads round t-1, a=2 reads round t+1.
    W = np.full((1, 1, 3, 3, 3), 7.0)
    W[0, 0, 0, 1, 1] = 2.0
    W[0, 0, 1, 1, 1] = 3.0
    W[0, 0, 2, 1, 1] = 5.0
    x = np.array([1.0, 2.0]).reshape(1, 1, 2, 1, 1)
    out = model.forward(_one_layer(W, [0.0]), x, mode="f64")
    #   out(t=0) = 3*1 + 5*2 = 13        out(t=1) = 2*1 + 3*2 = 8
    assert np.array_equal(out.reshape(2), np.array([13.0, 8.0])), out.reshape(2)


def test_conv_hand_case_channels():
    # volume 1x1x1: only the centre tap; out[o] = b[o] + sum_c W[o,c,1,1,1] * x[c]
    W = np.zeros((2, 2, 3, 3, 3))
    W[:, :, 1, 1, 1] = np.array([[1.0, 2.0], [3.0, 4.0]])
    x = np.array([10.0, 20.0]).reshape(1, 2, 1, 1, 1)
    out = model.forward(_one_layer(W, [0.5, -0.5]), x, mode="f64")
    assert np.array_equal(out.reshape(2), np.array([50.5, 109.5])), out.reshape(2)


def _gelu_ref(v):
    return 0.5 * v * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v ** 3)))


def test_gelu_values():
    xs = np.array([0.0, 1.0, -1.0, 3.0, -3.0, 0.25, -6.0, 6.0])
    got = model.gelu_tanh(xs)
    for v, g in zip(xs, got):
        assert abs(g - _gelu_ref(float(v))) <= 1e-14 * (1.0 + abs(g)), (v, g)
    # hand-computed: gelu_tanh(1) = 0.5 * (1 + tanh(0.7978845608 * 1.044715)) = 0.841192
    assert abs(got[1] - 0.841192) < 2e-6 and abs(got[2] + 0.158808) < 2e-6 and got[0] == 0.0
    g32 = model.gelu_tanh(xs.astype(np.float32))
    assert g32.dtype == np.float32
    assert np.max(np.abs(g32.astype(np.float64) - got)) < 2e-6


def test_two_layer_scalar_network():
    # 1x1x1 volume: logit = W2 * gelu(W1 * x + b1) + b2 with centre taps only
    W1 = np.zeros((1, 1, 3, 3, 3))
    W1[0, 0, 1, 1, 1] = 1.0
    W2 = np.zeros((1, 1, 3, 3, 3))
    W2[0, 0, 1, 1, 1] = 2.0
    net = model.Net.from_arrays([(W1, np.array([0.0])), (W2, np.array([0.5]))])
    out = model.forward(net, np.ones((1, 1, 1, 1, 1)), mode="f64")
    want = 2.0 * _gelu_ref(1.0) + 0.5
    assert abs(float(out.reshape(())) - want) < 1e-14
    assert abs(float(out.reshape(())) - 2.182384) < 4e-6          # hand value
    assert net.receptive_field == 5 and net.n_params == 2 * 28


def test_rounding_rules():
    r = model.round_to
    assert float(r(0.1, "fp16")) == 0.0999755859375
    assert float(r(0.1, "bf16")) == 0.10009765625
    assert float(r(0.1, "f32")) == float(np.float32(0.1))
    # ties go to the even significand
    assert float(r(1.0 + 2.0 ** -11, "fp16")) == 1.0
    assert float(r(1.0 + 3 * 2.0 ** -11, "fp16")) == 1.0 + 2.0 ** -9
    assert float(r(1.0 + 2.0 ** -8, "bf16")) == 1.0
    assert float(r(1.0 + 3 * 2.0 ** -8, "bf16")) == 1.0 + 2.0 ** -6
    assert float(r(-(1.0 + 3 * 2.0 ** -8), "bf16")) == -(1.0 + 2.0 ** -6)
    # values already in the format are unchanged; zero keeps its value
    for fmt in ("fp16", "bf16", "f32"):
        for v in (0.0, 0.5, 1.0, -0.375, 3.0):
            assert float(r(v, fmt)) == v, (fmt, v)
    try:
        r(1.0e6, "fp16")
    except FloatingPointError:
        pass
    else:
        raise AssertionError("fp16 overflow was not reported")


def _brute_conv(x, W, b):
    """x (C,T,H,Wd), W (O,C,3,3,3), b (O,) -> (O,T,H,Wd), written as the defining formula."""
    C, T, H, Wd = x.shape
    O = W.shape[0]
    out = np.zeros((O, T, H, Wd))
    for o in range(O):
        for t in range(T):
            for i in range(H):
                for j in range(Wd):
                    acc = b[o]
                    for c in range(C):
                        for a in range(3):
                            for be in range(3):
                                for ga in range(3):
                                    tt, ii, jj = t + a - 1, i + be - 1, j + ga - 1
                                    if 0 <= tt < T and 0 <= ii < H and 0 <= jj < Wd:
                                        acc += W[o, c, a, be, ga] * x[c, tt, ii, jj]
                    out[o, t, i, j] = acc
    return out


def test_conv_matches_defining_formula():
    rng = np.random.default_rng(12345)
    W1 = rng.normal(size=(3, 2, 3, 3, 3))
    b1 = rng.normal(size=3)
    W2 = rng.normal(size=(2, 3, 3, 3, 3))
    b2 = rng.normal(size=2)
    x = rng.normal(size=(2, 2, 3, 4, 2))                 # (B, C, T, H, W) with H != W != T
    net = model.Net.from_arrays([(W1, b1), (W2, b2)])
    got = model.forward(net, x, mode="f64")
    for bi in range(2):
        z1 = _brute_conv(x[bi], W1, b1)
        a1 = np.vectorize(_gelu_ref)(z1)
        z2 = _brute_conv(a1, W2, b2)
        assert np.max(np.abs(got[bi] - z2)) < 1e-11, np.max(np.abs(got[bi] - z2))
    # the batched helper gives the same numbers whatever the batch size (up to the last
    # bits: a BLAS library may sum in a different order for a different matrix height)
    assert np.max(np.abs(model.forward_batched(net, x, batch=1) - got)) < 1e-12


def test_conv_accepts_exact_fractions():
    # the same routine works on fractions.Fraction entries (hook for exact arithmetic)
    rng = np.random.default_rng(7)
    Wf = rng.integers(-8, 9, size=(2, 2, 3, 3, 3)).astype(np.float64) / 16.0
    bf = np.array([0.25, -0.5])
    xf = rng.integers(0, 3, size=(1, 2, 2, 2, 2)).astype(np.float64) / 2.0      # values in {0, 1/2, 1}
    layer = model.Layer(Wf, bf)
    wmat, bias = layer.matrix("f64")
    assert wmat.shape == (27 * 2, 2)
    # row ((a*3 + be)*3 + ga)*C + c of the matrix holds W[:, c, a, be, ga]
    assert np.array_equal(wmat[((2 * 3 + 0) * 3 + 1) * 2 + 1], Wf[:, 1, 2, 0, 1])
    x_cl = np.ascontiguousarray(np.transpose(xf, (0, 2, 3, 4, 1)))
    ref = model.conv3d_same(x_cl, wmat, bias)

    def frac(a):
        o = np.empty(a.size, dtype=object)
        for k, v in enumerate(a.ravel()):
            o[k] = Fraction(float(v))
        return o.reshape(a.shape)

    exact = model.conv3d_same(frac(x_cl), frac(wmat), frac(bias))
    assert exact.dtype == object
    assert all(isinstance(v, Fraction) or isinstance(v, int) for v in exact.ravel())
    assert np.array_equal(np.array([float(v) for v in exact.ravel()]).reshape(ref.shape), ref)


def test_conv_blocks_give_the_same_numbers():
    # the convolution works in blocks of (shot, round) slabs; whatever the block size
    # (whole batch, a few shots, a few rounds, ragged last blocks) the result is the same
    rng = np.random.default_rng(31)
    W1 = rng.normal(size=(3, 2, 3, 3, 3))
    b1 = rng.normal(size=3)
    W2 = rng.normal(size=(2, 3, 3, 3, 3))
    b2 = rng.normal(size=2)
    net = model.Net.from_arrays([(W1, b1), (W2, b2)])
    x = rng.normal(size=(3, 2, 5, 4, 2))                 # B = 3, T = 5, plane = 8 voxels
    ref = model.forward(net, x, mode="f64")
    saved = model._COLS_BYTES
    try:
        for cols_bytes in (1.0, 8000.0, 20000.0, 40000.0):   # 1 slab; 1-2 rounds; several rounds; 2 shots
            model._COLS_BYTES = cols_bytes
            got = model.forward(net, x, mode="f64")
            assert np.max(np.abs(got - ref)) < 1e-12, (cols_bytes, np.max(np.abs(got - ref)))
    finally:
        model._COLS_BYTES = saved
    for bi in range(3):                                   # and the reference itself is the defining formula
        z2 = _brute_conv(np.vectorize(_gelu_ref)(_brute_conv(x[bi], W1, b1)), W2, b2)
        assert np.max(np.abs(ref[bi] - z2)) < 1e-11


def test_weights_only_bound_by_hand():
    # two 1 -> 1 layers with S1 = 2, B1 = 0.5, S2 = 3, B2 = 0.25, inputs in [0, 1], u = 2^-11, Lip = 1.13:
    #   Z1 = 2.5, ez1 = 2.5u, e1 = 1.13*2.5u + u*(2.5 + 2.5u) = 5.325u + 2.5u^2
    #   Z2 = 3*2.5 + 0.25 = 7.75, ez2 = 3*e1 + u*(7.75 + 3*e1) = 23.725u + 23.475u^2 + 7.5u^3
    W1 = np.zeros((1, 1, 3, 3, 3))
    W1[0, 0, 1, 1, 1] = 2.0
    W2 = np.zeros((1, 1, 3, 3, 3))
    W2[0, 0, 0, 2, 1] = -3.0
    net = model.Net.from_arrays([(W1, np.array([0.5])), (W2, np.array([-0.25]))])
    got = model.apriori_fp16_bound(net)
    u = 2.0 ** -11
    want = 23.725 * u + 23.475 * u * u + 7.5 * u ** 3
    assert abs(got["logit_error_bound"] - want) <= 1e-12 * want, (got["logit_error_bound"], want)
    assert got["logit_abs_bound"] == 7.75
    assert len(got["per_layer"]) == 2 and abs(got["per_layer"][0]["error_bound"] - 2.5 * u) < 1e-18
    # one layer: only the final rounding, u * (S + B)
    one = model.apriori_fp16_bound(model.Net.from_arrays([(W1, np.array([0.5]))]))
    assert abs(one["logit_error_bound"] - 2.5 * u) < 1e-18


def test_low_precision_modes_run_and_stay_close():
    rng = np.random.default_rng(99)
    W1 = (rng.normal(size=(6, 4, 3, 3, 3)) * 0.1).astype(np.float16).astype(np.float64)
    b1 = (rng.normal(size=6) * 0.1).astype(np.float16).astype(np.float64)
    W2 = (rng.normal(size=(4, 6, 3, 3, 3)) * 0.1).astype(np.float16).astype(np.float64)
    b2 = (rng.normal(size=4) * 0.1).astype(np.float16).astype(np.float64)
    net = model.Net.from_arrays([(W1, b1), (W2, b2)])
    assert net.is_fp16_exact()
    x = rng.integers(0, 3, size=(3, 4, 3, 3, 3)).astype(np.float64) / 2.0
    ref = model.forward(net, x, mode="f64")
    scale = 1.0 + np.abs(ref).max()
    # loose sanity bounds (they catch a wrongly wired mode, not a rounding subtlety)
    for mode, tol in (("f32", 1e-4), ("fp16", 5e-2), ("bf16", 5e-1)):
        for bias_mode in model.BIAS_MODES:
            got = model.forward(net, x, mode=mode, bias_mode=bias_mode)
            assert got.shape == ref.shape
            assert np.max(np.abs(got - ref)) < tol * scale, (mode, bias_mode, np.max(np.abs(got - ref)))
            assert np.array_equal(model.round_to(got, mode), got), "logits must be numbers of the format"


def _write_checkpoint(path, shapes, model_id, shuffle=True, seed=3):
    """Synthetic fp16 checkpoint with the released key names (net.0, net.3, ...)."""
    rng = np.random.default_rng(seed)
    tensors = []
    for li, (o, i) in enumerate(shapes):
        W = (rng.normal(size=(o, i, 3, 3, 3)) * 0.05).astype("<f2")
        b = (rng.normal(size=(o,)) * 0.05).astype("<f2")
        tensors.append(("net.%d.weight" % (3 * li,), W))
        tensors.append(("net.%d.bias" % (3 * li,), b))
    order = list(range(len(tensors)))
    if shuffle:
        order = order[::-1]
    header = {"__metadata__": {"model_id": str(model_id), "quant_format": "fp16"}}
    blobs = []
    off = 0
    for k in order:
        name, arr = tensors[k]
        raw = arr.tobytes()
        header[name] = {"dtype": "F16", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for raw in blobs:
            f.write(raw)
    return dict(tensors)


def test_load_synthetic_release_shaped_checkpoints():
    fast = [(128, 4), (128, 128), (128, 128), (4, 128)]
    acc = [(128, 4), (128, 128), (128, 128), (128, 128), (128, 128), (4, 128)]
    with tempfile.TemporaryDirectory() as tmp:
        for label, shapes, mid, n_params in (("fast", fast, 1, 912772), ("acc", acc, 4, 1797764)):
            path = os.path.join(tmp, label + ".safetensors")
            tensors = _write_checkpoint(path, shapes, mid)
            net = model.load_net(path)
            assert len(net.layers) == len(shapes) and net.n_params == n_params
            assert [l.name for l in net.layers] == ["net.%d" % (3 * k,) for k in range(len(shapes))]
            assert net.receptive_field == (9 if mid == 1 else 13)
            for k, l in enumerate(net.layers):
                assert np.array_equal(l.W, tensors["net.%d.weight" % (3 * k,)].astype(np.float64))
                assert np.array_equal(l.b, tensors["net.%d.bias" % (3 * k,)].astype(np.float64))
            assert "parameters" in model.describe_net(net)
            # the SHA-256 guard: the right value passes, any other value is refused
            assert model.load_net(path, expect_sha256=net.sha256.upper()).sha256 == net.sha256
            try:
                model.load_net(path, expect_sha256="0" * 64)
            except ValueError:
                pass
            else:
                raise AssertionError("a wrong expected SHA-256 was accepted")
        # a file whose metadata contradicts its shape must be refused
        bad = os.path.join(tmp, "bad.safetensors")
        _write_checkpoint(bad, fast, 4)
        try:
            model.load_net(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a 4-layer file labelled model_id 4 was accepted")
        assert len(model.load_net(bad, require_release_shape=False).layers) == 4
