# -*- coding: utf-8 -*-
"""Self-checks of screen_torch.py (session 4, PLAN_SESION_4.md section 2): the PyTorch port of my copy, on small
synthetic networks with fp16 weights (as the published files), on the processor and, when PyTorch sees one, on the
graphics card.  Nothing from NVIDIA is used and no weight file is read.  Under a minute in all (estimate).

    the switches of the plan are in effect (CUBLAS_WORKSPACE_CONFIG, deterministic algorithms, TensorFloat-32 off by
        its effect on a product that needs 21 significant bits)
    the port in DOUBLE precision equals model.forward(..., 'f64') to rounding level, with T != d (so a swap of the
        round, row and column axes, a wrong padding or a wrong column order would show)
    the port in float32 against my copy: Delta far below the plan's limits, the same decisions outside the margin
    GELU is the tanh form (torch against model.gelu_tanh)
    compare_logits / violations on constructed arrays (Delta_near, Delta_all, decisions that differ inside and
        outside the margin, the inclusive margin; a screen logit that is not finite counts as a decision that
        differs outside the margin and a non-finite Delta as a limit exceeded: review round 2, R1-R1-M2)
    run_network_screen has pipeline.run_network's layout and values (port in double precision)
    launch().result() equals logits() to 1e-6 (relative to the largest logit), and twice the same input gives the
        same values to 1e-6; whether they are equal bit for bit, and whether a shot's logits depend on the other
        shots of the call, is printed as information only (review round 2, R1-R1-m4: this line said 'bit for bit')
    a weight that float32 cannot hold exactly is refused; stop rule 2 on the port (and its count of non-finite
        logits); the block size"""
from __future__ import annotations

import numpy as np
import torch

import encode
import model
import pipeline
import screen_torch as S


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _fp16_net(seed, chans, scale=None, bias_scale=0.2):
    """A stack of 3x3x3 convolutions with fp16-representable weights and biases (default scale 1/sqrt(27 c_in), so
    that the logits stay of order 1)."""
    rng = np.random.default_rng(seed)
    pairs = []
    for cin, cout in zip(chans[:-1], chans[1:]):
        sc = float(scale) if scale is not None else 1.0 / np.sqrt(27.0 * cin)
        W = rng.normal(0.0, sc, size=(cout, cin, 3, 3, 3)).astype(np.float16).astype(np.float64)
        b = rng.normal(0.0, bias_scale, size=cout).astype(np.float16).astype(np.float64)
        pairs.append((W, b))
    return model.Net.from_arrays(pairs)


def _inputs(seed, B, T, d):
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([0.0, 0.5, 1.0], dtype=np.float32), size=(B, 4, T, d, d))


def test_the_switches_of_the_plan():
    s = S.configure_torch()
    assert s["cublas_workspace_config"] == ":4096:8" == S.PLAN_CUBLAS_WORKSPACE_CONFIG
    assert s["deterministic_algorithms"] is True
    assert s["float32_matmul_precision"] == "highest", s
    for dev in _devices():
        assert S.tf32_probe(torch.device(dev)), dev
    assert S.DELTA_NEAR_LIMIT == 1e-3 and S.DELTA_ALL_LIMIT == 1e-2 and S.NEAR_THRESHOLD == 1.0
    assert S.MARGIN_ACCURATE == 0.014029439426623824
    print("INFO torch %s, cuda %s, cudnn %s; devices %s; settings %r" % (s["torch"], s["cuda_runtime"], s["cudnn_version"],
                                                                        _devices(), s))


def test_the_port_in_double_precision_is_my_copy():
    for dev in _devices():
        for seed, chans, (T, d) in ((1, (4, 6, 5, 4), (4, 5)), (2, (4, 8, 8, 8, 8, 8, 4), (5, 3)), (3, (4, 4), (2, 5))):
            net = _fp16_net(seed, chans)
            x = _inputs(seed + 10, 5, T, d)
            want = model.forward(net, x, mode="f64")
            scr = S.TorchScreen(net, device=dev, dtype="float64", block_shots=2)
            got = scr.logits(x)
            assert got.shape == want.shape and got.dtype == np.float64
            err = float(np.abs(got - want).max())
            assert err <= 1e-10 * (1.0 + float(np.abs(want).max())), (dev, chans, T, d, err)


def test_the_32_bit_port_against_my_copy():
    for dev in _devices():
        net = _fp16_net(4, (4, 16, 16, 16, 16, 16, 4))
        d, T = 5, 5
        x = _inputs(5, 12, T, d)
        l64 = model.forward(net, x, mode="f64")
        scr = S.TorchScreen(net, device=dev)
        l32 = scr.logits(x)
        assert l32.dtype == np.float32 and scr.tf32_probe_exact is True
        for basis in ("X", "Z"):
            dm = encode.decision_voxel_mask(d, T, basis)
            cmp = S.compare_logits(l32, l64, dm, margin=1e-3)
            scale = 1.0 + float(np.abs(l64).max())
            assert float(cmp["delta_all"].max()) <= 1e-4 * scale, (dev, float(cmp["delta_all"].max()))
            assert int(cmp["flips_outside"].sum()) == 0, dev
            assert not S.violations(cmp).any()
        print("INFO %s: float32 port against double precision, 6 layers of 16 channels at d = T = 5: largest |difference| "
              "%.3g (logits up to %.3g)" % (dev, float(np.abs(l32.astype(np.float64) - l64).max()), float(np.abs(l64).max())))


def test_gelu_is_the_tanh_form():
    xs = np.concatenate([np.linspace(-8.0, 8.0, 4001), np.array([0.0, -0.0, 1e-8, -1e-8, 40.0, -40.0])])
    g64 = torch.nn.functional.gelu(torch.from_numpy(xs), approximate="tanh").numpy()
    want = model.gelu_tanh(xs)
    assert np.allclose(g64, want, rtol=1e-14, atol=1e-15), float(np.abs(g64 - want).max())
    x32 = xs.astype(np.float32)
    g32 = torch.nn.functional.gelu(torch.from_numpy(x32), approximate="tanh").numpy()
    want32 = model.gelu_tanh(x32)
    assert np.allclose(g32, want32, rtol=1e-6, atol=1e-6), float(np.abs(g32 - want32).max())
    # the erf form (PyTorch's default) is a different function: the port must not use it
    gerf = torch.nn.functional.gelu(torch.from_numpy(xs)).numpy()
    assert float(np.abs(gerf - want).max()) > 1e-5


def test_compare_logits_and_violations_on_constructed_arrays():
    dm = np.array([True, True, True, True, False, True])
    l64 = np.array([[0.5, -2.0, 0.0105, 3.0, 9.0, -0.2],
                    [0.5, -2.0, 0.0105, 3.0, 9.0, -0.2],
                    [0.5, -2.0, 0.0105, 3.0, 9.0, -0.2],
                    [0.5, -2.0, 0.0105, 3.0, 9.0, -0.2]])
    l32 = l64.copy()
    l32[1, 0] += 2e-3                    # near the threshold: Delta_near 2e-3 > 1e-3
    l32[2, 1] += 0.02                    # far from it: Delta_all 0.02 > 0.01, Delta_near 0
    l32[3, 2] = -0.0105                  # a decision that differs, |l32| = 0.0105 <= margin: inside (information)
    l32[3, 4] = -9.0                     # not a decision: ignored
    cmp = S.compare_logits(l32.astype(np.float32), l64, dm, margin=0.0140294)
    assert np.allclose(cmp["delta_near"], [0.0, 2e-3, 0.0, 0.021], atol=1e-6), cmp["delta_near"]
    assert np.allclose(cmp["delta_all"], [0.0, 2e-3, 0.02, 0.021], atol=1e-6), cmp["delta_all"]
    assert cmp["n_near"].tolist() == [3, 3, 3, 3]
    assert cmp["flips_inside"].tolist() == [0, 0, 0, 1] and cmp["flips_outside"].tolist() == [0, 0, 0, 0]
    assert cmp["in_margin32"].tolist() == [True] * 4 and cmp["in_margin64"].tolist() == [True] * 4
    v = S.violations(cmp)
    assert v.tolist() == [False, True, True, True], v          # row 3: Delta_near 0.021 > 1e-3
    l32b = l64.copy()
    l32b[0, 0] = -0.5                    # differs while |l32| = 0.5 > margin: stops the session
    cmpb = S.compare_logits(l32b, l64, dm, margin=0.0140294)
    assert cmpb["flips_outside"].tolist() == [1, 0, 0, 0] and S.violations(cmpb)[0]
    # the margin is inclusive and compared in double precision
    l = np.array([[0.0140294, 1.0]])
    assert S.compare_logits(l, l, np.array([True, True]), margin=0.0140294)["in_margin32"].tolist() == [True]
    fd = S.first_differences(l32b[0], l64[0], dm, 0.0140294, shape=(6,))
    assert fd[0]["voxel"] == [0] and fd[0]["outside_margin"]
    s = S.delta_summary([np.nan, 1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["largest"] == 3.0 and S.delta_summary([np.nan])["n"] == 0
    # review round 2, R1-R1-M2: a screen logit that is not finite is a decision that differs OUTSIDE the margin and
    # makes its Deltas non-finite, which violations() counts as exceeding the limits (NaN > limit is False)
    l64n = np.array([[0.5, -2.0, 0.3, 0.004], [0.5, -2.0, 0.3, 0.004], [0.5, -2.0, 0.3, 0.004]])
    l32n = l64n.copy()
    l32n[0, 1] = np.nan                  # far from the threshold: only Delta_all and the flip see it
    l32n[1, 0] = np.inf                  # near the threshold (|l64| < 1)
    l32n[2, 3] = -np.nan                 # inside the margin in my copy
    dm4 = np.array([True, True, True, True])
    cmpn = S.compare_logits(l32n.astype(np.float32), l64n, dm4, margin=0.0140294)
    assert cmpn["n_nonfinite32"].tolist() == [1, 1, 1], cmpn["n_nonfinite32"]
    assert cmpn["flips_outside"].tolist() == [1, 1, 1] and cmpn["flips_inside"].tolist() == [0, 0, 0]
    assert not np.isfinite(cmpn["delta_all"]).any()
    assert S.violations(cmpn).tolist() == [True, True, True]
    assert np.isfinite(cmpn["min_abs32"]).all()          # taken over the finite decisions
    # a non-finite Delta alone (a value my copy could never give, constructed) is a violation too
    assert S.violations({"delta_near": np.array([np.nan, 0.0]), "delta_all": np.array([0.0, np.inf]),
                         "flips_outside": np.array([0, 0])}).tolist() == [True, True]
    assert S.violations({"delta_near": np.array([0.0]), "delta_all": np.array([0.0]),
                         "flips_outside": np.array([0])}).tolist() == [False]


def test_run_network_screen_has_the_layout_of_pipeline():
    d = T = 3
    net = _fp16_net(7, (4, 6, 4), scale=0.7)
    rng = np.random.default_rng(8)
    dets = (rng.random((9, 2 * T * 4)) < 0.15).astype(np.uint8)
    for basis in ("X", "Z"):
        want = pipeline.run_network(net, dets, d, T, basis, mode="f64", keep_logits=9)
        scr = S.TorchScreen(net, device="cpu", dtype="float64")
        got = S.run_network_screen(scr, dets, d, T, basis, batch=4, keep_logits=9)
        assert np.allclose(got["logits"], want["logits"], rtol=0.0, atol=1e-12)
        ok = np.abs(want["logits"]).reshape(9, -1).min(axis=1) > 1e-9
        for key in ("dec_packed", "pre_L", "residual", "n_dec_on", "n_readonly_on", "n_used_on"):
            assert np.array_equal(np.asarray(got[key])[ok], np.asarray(want[key])[ok]), (basis, key)
        for key in ("margin_dec", "max_dec", "margin_used", "margin_all", "max_used"):
            assert np.allclose(got[key], want[key], rtol=0.0, atol=1e-12), (basis, key)


def test_launch_gives_the_same_logits_and_is_deterministic():
    net = _fp16_net(9, (4, 12, 12, 4))
    x = _inputs(10, 70, 5, 5)
    for dev in _devices():
        scr = S.TorchScreen(net, device=dev, block_shots=16)
        a = scr.logits(x)
        b = scr.launch(x).result()
        h1 = scr.launch(x[:3])
        h2 = scr.launch(x[3:40])                       # launched before the first is read
        c = np.concatenate([h1.result(), h2.result()])
        a2 = scr.logits(x)
        tol = 1e-6 * (1.0 + float(np.abs(a).max()))
        assert b.shape == a.shape and c.shape == (40,) + a.shape[1:], dev
        assert float(np.abs(a - b).max()) <= tol and float(np.abs(a - a2).max()) <= tol, dev
        assert float(np.abs(a[:40] - c).max()) <= tol, dev
        # information (not needed by any verdict, which comes from double precision near the threshold)
        print("INFO %s: launch() and logits() bit for bit: %s; the same call twice bit for bit: %s; a shot's logits "
              "independent of the other shots of the call: %s" % (dev, bool(np.array_equal(a, b)),
                                                                 bool(np.array_equal(a, a2)), bool(np.array_equal(a[:40], c))))


def test_weights_must_convert_exactly_and_other_refusals():
    W = np.zeros((4, 4, 3, 3, 3))
    W[0, 0, 1, 1, 1] = 0.1                             # not a float32 number
    net = model.Net.from_arrays([(W, np.zeros(4))])
    try:
        S.TorchScreen(net, device="cpu")
    except S.ScreenSetupError:
        pass
    else:
        raise AssertionError("a weight that float32 cannot hold was accepted")
    S.TorchScreen(net, device="cpu", dtype="float64")    # double precision holds it
    try:
        S.TorchScreen(_fp16_net(1, (4, 4)), device="cpu", dtype="float16")
    except S.ScreenSetupError:
        pass
    else:
        raise AssertionError("another dtype was accepted")
    scr = S.TorchScreen(_fp16_net(1, (4, 4)), device="cpu")
    assert scr.info()["cpu_fallback"] is True and scr.on_gpu is False


def test_stop_rule_2_on_the_port_and_the_block_size():
    W1 = np.zeros((3, 4, 3, 3, 3))
    W1[:, :2] = np.random.default_rng(2).normal(0.0, 0.5, size=(3, 2, 3, 3, 3)).astype(np.float16)
    W2 = np.random.default_rng(3).normal(0.0, 0.5, size=(4, 3, 3, 3, 3)).astype(np.float16).astype(np.float64)
    quiet = model.Net.from_arrays([(W1, np.zeros(3)), (W2, np.full(4, -0.5))])
    loud = model.Net.from_arrays([(np.zeros((4, 4, 3, 3, 3)), np.array([1.0, -1.0, -1.0, -1.0]))])
    for basis in ("X", "Z"):
        zq = S.port_zero_syndrome(S.TorchScreen(quiet, device="cpu"), 5, 5, basis)
        assert zq["n_decisions_on"] == 0 and zq["non_finite"] == 0 and zq["non_finite_decisions"] == 0
        assert S.port_zero_syndrome(S.TorchScreen(loud, device="cpu"), 5, 5, basis)["n_decisions_on"] > 0

    class _NaNPort(S.TorchScreen):
        """A broken port: NaN on round 0 (round 2, R1-R1-M2): it proposes no correction, but it is not finite."""

        def logits(self, x):
            out = S.TorchScreen.logits(self, x)
            out[:, :, 0] = np.nan
            return out

    zn = S.port_zero_syndrome(_NaNPort(quiet, device="cpu"), 5, 5, "X")
    assert zn["n_decisions_on"] == 0 and zn["non_finite"] == 4 * 5 * 5 and zn["non_finite_decisions"] > 0, zn
    acc_like = model.Net.from_arrays([(np.zeros((128, 4, 3, 3, 3)), np.zeros(128)),
                                      (np.zeros((4, 128, 3, 3, 3)), np.zeros(4))])
    scr = S.TorchScreen(acc_like, device="cpu")
    nb = scr.block_shots(13, 13, 13)
    assert 1 <= nb <= S.MAX_BLOCK_SHOTS and (nb & (nb - 1)) == 0, nb
    assert S.TorchScreen(acc_like, device="cpu", cols_bytes=2.0e9).block_shots(13, 13, 13) == 64
    print("INFO block of shots at d = T = 13 with 128 channels: %d on the processor, 64 with the card's budget" % (nb,))
