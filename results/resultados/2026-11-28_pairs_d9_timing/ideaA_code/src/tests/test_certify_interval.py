# -*- coding: utf-8 -*-
"""Self-checks of certify_interval.py (R4.3 of PLAN_SESION_3.md), with small synthetic networks and mpmath as the
high-precision reference.  Nothing from NVIDIA is used and no weight file is read.  A few minutes at most.

    np.tanh, np.exp and my double-precision GELU stay inside the error bounds the enclosure assumes (mpmath, 40
        digits; the largest errors seen are printed)
    the shape of the tanh-form GELU that the enclosure uses: the minimum x* lies in [-0.80, -0.70], g' < 0 left
        of the bracket, g' > 0 right of it, g convex on it, G_MIN_LOWER below the minimum, L_B above |g'| on it
        (on grids, and, round 3 of the review (R1-R1r2-m3), PROVEN by mpmath interval arithmetic on a covering of
        [-2, 0])
    the GELU enclosure contains the exact values (mpmath) and the float64 values on adversarial intervals:
        around x*, across the bracket, very wide, very narrow, huge, tiny, single points
    the interval pass contains my float64 pass (model.forward) and an mpmath pass (50 digits) of small networks,
        among them one whose pre-activations sit at the minimum of GELU and one with large pre-activations
    the radius grows when the input is perturbed, and the enclosure of an input box contains the float64 pass of
        points drawn inside it
    (round 2 of the review, R1-m1) a one-layer network on a constructed float input whose double sum loses its
        small term in any summation order: the exact value (fractions.Fraction) lies inside [lo, hi] and OUTSIDE
        the interval the code would give without the term 2 g1 (S_m + |b|) of the radius
    (round 2, R1-M2) a larger bound assumed for np.tanh and np.exp widens the enclosure, which still contains my
        float64 pass; a smaller one is refused
    the verdict: holds on an ordinary network; a decision on the wrong side is caught; a read-only voxel is not
        required; a logit of exactly 0 is "uncertain"; the basis is read from the input
    the decision voxels are those of stop rule 1 (2,097 at d = T = 9 in both bases)
    the run time of one certificate on release-shaped random networks (Fast at d = 9, Accurate at d = 13), printed
    (PLAN_SESION_3.md section 6, 2026-11-19, the rigorous mode of R4.3) for gmpy2 (when installed) and the fallback
        mpmath_iv: the tanh enclosures contain mpmath's value at 200 digits on adversarial arguments (0, subnormals,
        the switch at 2^-26, the argument at the minimum of GELU, the saturation, Y_SAT and beyond), lower <= upper
        and lower < upper where tanh is not a double, and gmpy2's RoundDown / RoundUp are the nearest doubles below /
        above; the rigorous point bounds of GELU contain g at 200 digits (around -0.7518, near 0, subnormal, large
        |x|) and are tight; the rigorous enclosure contains g on adversarial intervals and the hull contains the
        1e-13 one and my float64 GELU; the rigorous certificate gives the verdict of the 1e-13 one on random small
        networks and contains an mpmath pass; its run time (and the library's time per call) is printed"""
from __future__ import annotations

import math
import time
from fractions import Fraction

import numpy as np
from mpmath import mp

import certify_interval as ci
import encode
import model

KAPPA_TXT = "0.044715"


# ----------------------------------------------------------------------------
# mpmath reference of the tanh-form GELU (real constants)
# ----------------------------------------------------------------------------

def _g(x):
    x = mp.mpf(x)
    beta = mp.sqrt(2 / mp.pi)
    return x / 2 * (1 + mp.tanh(beta * (x + mp.mpf(KAPPA_TXT) * x ** 3)))


def _parts(x):
    x = mp.mpf(x)
    beta = mp.sqrt(2 / mp.pi)
    k = mp.mpf(KAPPA_TXT)
    u = beta * (x + k * x ** 3)
    t = mp.tanh(u)
    s = 1 - t * t
    du = beta * (1 + 3 * k * x ** 2)
    ddu = 6 * beta * k * x
    return x, t, s, du, ddu


def _gp(x):
    x, t, s, du, ddu = _parts(x)
    return (1 + t) / 2 + x / 2 * s * du


def _gpp(x):
    x, t, s, du, ddu = _parts(x)
    return s * (du - x * t * du * du + x * ddu / 2)


def _inside(v, lo, hi):
    return mp.mpf(float(lo)) <= v <= mp.mpf(float(hi))


def _small_net(seed, hidden=5, n_layers=3, scale=0.6, bias_scale=0.5, hidden_bias=None):
    rng = np.random.default_rng(seed)
    pairs = []
    chans = [4] + [hidden] * (n_layers - 1) + [4]
    for li in range(n_layers):
        W = rng.normal(0.0, scale, size=(chans[li + 1], chans[li], 3, 3, 3)).astype(np.float16).astype(np.float64)
        if hidden_bias is not None and li < n_layers - 1:
            b = np.full(chans[li + 1], float(hidden_bias))
        else:
            b = rng.normal(0.0, bias_scale, size=chans[li + 1]).astype(np.float16).astype(np.float64)
        pairs.append((W, b))
    return model.Net.from_arrays(pairs)


def _input(seed, d=3, T=3, basis="X", density=0.3):
    rng = np.random.default_rng(seed)
    h = (d * d - 1) // 2
    dets = (rng.random((1, 2 * T * h)) < density).astype(np.uint8)
    return encode.encode(dets, d, T, basis)[0].astype(np.float64), dets


def _mp_forward(net, x):
    """The exact network at 50 digits (object arrays of mpf), x: (4, T, H, W)."""
    conv = np.vectorize(lambda v: mp.mpf(float(v)), otypes=[object])
    gelu = np.vectorize(_g, otypes=[object])
    a = conv(np.asarray(x, dtype=np.float64))
    last = len(net.layers) - 1
    for li, L in enumerate(net.layers):
        C, T, H, W = a.shape
        pad = np.empty((C, T + 2, H + 2, W + 2), dtype=object)
        pad[...] = mp.mpf(0)
        pad[:, 1:T + 1, 1:H + 1, 1:W + 1] = a
        out = np.empty((L.out_ch, T, H, W), dtype=object)
        for o in range(L.out_ch):
            acc = np.empty((T, H, W), dtype=object)
            acc[...] = mp.mpf(float(L.b[o]))
            for c in range(C):
                for da in range(3):
                    for db in range(3):
                        for dg in range(3):
                            wv = float(L.W[o, c, da, db, dg])
                            if wv != 0.0:
                                acc = acc + pad[c, da:da + T, db:db + H, dg:dg + W] * mp.mpf(wv)
            out[o] = acc
        a = gelu(out) if li < last else out
    return a


# ----------------------------------------------------------------------------

def test_gamma_and_the_constants():
    assert ci.U == 2.0 ** -53
    assert ci.gamma(1) >= ci.U and ci.gamma(3457) >= 3457 * ci.U / (1 - 3457 * ci.U)
    assert ci.gamma(3457) < 3.9e-13
    assert ci.GELU_XB_LO < ci.GELU_XB_HI and ci._BRACKET_ABS >= max(abs(ci.GELU_XB_LO), abs(ci.GELU_XB_HI))
    with mp.workdps(30):
        assert mp.mpf(ci.BETA_UP) >= mp.sqrt(2 / mp.pi) and mp.mpf(ci.KAPPA_UP) >= mp.mpf(KAPPA_TXT)
        assert mp.mpf(ci.BETA_LO) <= mp.sqrt(2 / mp.pi) and mp.mpf(ci.KAPPA_LO) <= mp.mpf(KAPPA_TXT)
    # the constants of model.gelu_tanh are the doubles nearest to sqrt(2/pi) and 0.044715 (within 3 u)
    with mp.workdps(40):
        assert abs(mp.mpf(model._K_BETA) / mp.sqrt(2 / mp.pi) - 1) <= 3 * ci.U
        assert abs(mp.mpf(model._K_KAPPA) / mp.mpf(KAPPA_TXT) - 1) <= ci.U


def test_numpy_tanh_and_the_gelu_evaluation_stay_inside_their_bounds():
    rng = np.random.default_rng(1)
    mags = 10.0 ** rng.uniform(-300, 3, size=5000)
    wide = mags * rng.choice([-1.0, 1.0], size=mags.size)
    dense = rng.uniform(-30.0, 30.0, size=4000)
    special = np.array([0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1e-17, -1e-8, 0.5, -0.6, 0.7, -0.7522,
                        1.0, 3.0, 18.5, 19.0, 19.06, 19.1, 20.0, 22.0, -19.06, 37.0, 300.0, -710.0, 710.0, 1e3, -1e3])
    x = np.concatenate([wide, dense, special])
    worst_t = worst_g = 0.0
    with mp.workdps(40):
        for arr in (x, x[::-1], x[::3]):                       # contiguous and strided (other code paths)
            t = np.tanh(arr)
            for xi, ti in zip(arr.tolist(), t.tolist()):
                ref = mp.tanh(mp.mpf(xi))
                err = abs(mp.mpf(ti) - ref)
                bound = ci.TANH_REL_BOUND * abs(ref) + ci.TANH_ABS_FLOOR
                assert err <= bound / 10, (xi, ti, err)        # observed error at most a tenth of the bound
                if ref != 0:
                    worst_t = max(worst_t, float(err / abs(ref)))
        # np.exp on the arguments the saturation route uses (-2m <= 0), contiguous and strided
        z = np.concatenate([-(10.0 ** rng.uniform(-3, 3.2, size=4000)), np.array([0.0, -1e-300, -700.0, -708.0,
                                                                                -745.0, -746.0, -1500.0])])
        worst_e = 0.0
        for arr in (z, z[::-1]):
            e = np.exp(arr)
            for zi, ei in zip(arr.tolist(), e.tolist()):
                ref = mp.exp(mp.mpf(zi))
                err = abs(mp.mpf(ei) - ref)
                assert err <= (ci.EXP_REL_BOUND * ref + ci.EXP_ABS_FLOOR) / 10, (zi, ei, err)
                if ref > mp.mpf("1e-290"):
                    worst_e = max(worst_e, float(err / ref))
        # my GELU: the plain bound (|x| <= X) and the refined one (|x| = X exactly, X_min = X)
        gx = x[np.abs(x) <= 1e3]
        gf = model.gelu_tanh(gx)
        E = ci.gelu_error_bound(np.abs(gx))
        E2 = ci.gelu_error_bound(np.abs(gx), np.abs(gx))
        assert (E2 <= E).all()
        for xi, gi, ei in zip(gx.tolist(), gf.tolist(), E2.tolist()):
            ref = _g(xi)
            err = abs(mp.mpf(gi) - ref)
            assert err <= mp.mpf(ei), (xi, gi, err, ei)
            worst_g = max(worst_g, float(err / mp.mpf(ei)))
    print("INFO np.tanh: largest relative error seen %.3g (bound used %.3g); np.exp: %.3g (bound %.3g); my GELU: "
          "largest error / bound %.3g" % (worst_t, ci.TANH_REL_BOUND, worst_e, ci.EXP_REL_BOUND, worst_g))


def test_the_shape_of_gelu_that_the_enclosure_uses():
    with mp.workdps(50):
        xstar = mp.findroot(_gp, mp.mpf("-0.752"))
        assert ci.GELU_XB_LO < xstar < ci.GELU_XB_HI, xstar
        gmin = _g(xstar)
        assert mp.mpf(ci.GELU_MIN_LOWER) <= gmin - mp.mpf("1e-6") and gmin - ci.GELU_MIN_LOWER < 1e-3, gmin
        # g' < 0 on [-2, XB_LO] and g' > 0 on [XB_HI, 0], on grids of step 1e-3, with |g''| <= 1 there: between
        # two grid points g' moves by at most 1e-3 < 2e-3.  (x >= 0: both terms of g' are >= 0 and the first > 0.
        # x <= -2: g' = e^{2u}/(1+e^{2u}) [1 + 2 x u'/(1+e^{2u})] with 2|x|u' >= 4.9 and 1 + e^{2u} <= 1.024, so
        # the bracket is below -3.7: checked below at x = -2 and monotone beyond.)
        for x in np.arange(-2.0, ci.GELU_XB_LO + 1e-12, 1e-3):
            assert _gp(x) < -2e-3, x
            assert abs(_gpp(x)) <= 1, x
        for x in np.arange(ci.GELU_XB_HI, 1e-12, 1e-3):
            assert _gp(x) > 2e-3, x
            assert abs(_gpp(x)) <= 1, x
        x, t, s, du, ddu = _parts(-2)
        e2u = (1 + t) / (1 - t)                                   # = e^{2u}
        assert 2 * 2 * du >= mp.mpf("4.9") and 1 + e2u <= mp.mpf("1.024")
        # on the bracket: g convex (one minimum), |g'| <= L_B (grid step 1e-4, |g''| <= 1)
        gmax = mp.mpf(0)
        for x in np.linspace(ci.GELU_XB_LO, ci.GELU_XB_HI, 1001):
            assert _gpp(x) > mp.mpf("0.1"), x
            gmax = max(gmax, abs(_gp(x)))
        assert gmax + mp.mpf("1e-4") <= mp.mpf(ci.GELU_LIP_BRACKET), gmax
        # the float values of g at the bracket ends that the enclosure uses
        E = mp.mpf(float(ci.gelu_error_bound(np.array([ci._BRACKET_ABS]))[0]))
        assert abs(mp.mpf(ci._G_XB_LO_F) - _g(ci.GELU_XB_LO)) <= E
        assert abs(mp.mpf(ci._G_XB_HI_F) - _g(ci.GELU_XB_HI)) <= E
    print("INFO tanh-form GELU: minimum at x* = %s, value %s; max |g'| on the bracket %s"
          % (mp.nstr(xstar, 12), mp.nstr(gmin, 12), mp.nstr(gmax, 6)))


def _iv_gelu(X):
    """(g, g', g'') of the tanh-form GELU with the real constants on an mpmath.iv interval X, in interval arithmetic
    (tanh(u) = 1 - 2 / (exp(2u) + 1): u occurs once there).  Every result encloses the exact range on X."""
    from mpmath import iv
    beta = iv.sqrt(2 / iv.pi)
    k = iv.mpf(KAPPA_TXT)
    u = beta * (X + k * X ** 3)
    t = 1 - 2 / (iv.exp(2 * u) + 1)
    s = 1 - t ** 2
    du = beta * (1 + 3 * k * X ** 2)
    ddu = 6 * beta * k * X
    g = X / 2 * (1 + t)
    gp = (1 + t) / 2 + X / 2 * s * du
    gpp = s * (du - X * t * du ** 2 + X * ddu / 2)
    return g, gp, gpp


def _iv_prove(pred, lo, hi, depth=0, max_depth=18):
    """pred(lo, hi) -> True when the property is PROVEN on the real interval [lo, hi] (float ends); otherwise the
    interval is bisected (at most max_depth times).  Returns the number of intervals used; AssertionError when a
    piece cannot be proven."""
    if pred(lo, hi):
        return 1
    mid = lo + (hi - lo) / 2.0
    if depth >= max_depth or not (lo < mid < hi):
        raise AssertionError("not proven on [%r, %r]" % (lo, hi))
    return _iv_prove(pred, lo, mid, depth + 1, max_depth) + _iv_prove(pred, mid, hi, depth + 1, max_depth)


def test_the_shape_of_gelu_proven_by_interval_arithmetic():
    """Round 3 (R1-R1r2-m3): the three facts about the exact GELU that R4.3 rests on, PROVEN (not sampled) by mpmath
    interval arithmetic on a covering of [-2, 0] by intervals of width 1e-3 (bisected where an enclosure is too
    wide): g' < 0 on [-2, XB_LO]; g' > 0 on [XB_HI, 0]; on [XB_LO, XB_HI] g'' > 0 (so exactly one minimum, inside)
    and |g'| <= L_B; and g >= G_MIN_LOWER on all of [-2, 0] (natural form, or the mean-value form
    g(m) + g'(X) (X - m)).  With the analytic tails of test_the_shape_of_gelu_that_the_enclosure_uses (x <= -2:
    g' < 0; x >= 0: g' > 0, g >= 0), g decreases on (-inf, XB_LO], increases on [XB_HI, inf), its minimum lies in
    the bracket and is >= G_MIN_LOWER, and |g'| <= L_B on the bracket.  Every interval end is a float taken
    exactly; comparisons are exact (mpmath.libmp.mpf_cmp on the raw ends)."""
    from mpmath import iv, libmp
    zero = libmp.from_float(0.0)
    lip_hi = libmp.from_float(float(ci.GELU_LIP_BRACKET))
    lip_lo = libmp.from_float(-float(ci.GELU_LIP_BRACKET))
    gmin = libmp.from_float(float(ci.GELU_MIN_LOWER))

    def lower(Y):
        return Y._mpi_[0]

    def upper(Y):
        return Y._mpi_[1]

    def g_above_min(lo, hi, X, g, gp):
        if libmp.mpf_cmp(lower(g), gmin) >= 0:
            return True
        m = lo + (hi - lo) / 2.0
        if not (lo <= m <= hi):
            return False
        gm = _iv_gelu(iv.mpf([m, m]))[0]
        return libmp.mpf_cmp(lower(gm + gp * (X - iv.mpf([m, m]))), gmin) >= 0

    def decreasing(lo, hi):
        X = iv.mpf([lo, hi])
        g, gp, _gpp = _iv_gelu(X)
        return libmp.mpf_cmp(upper(gp), zero) < 0 and g_above_min(lo, hi, X, g, gp)

    def increasing(lo, hi):
        X = iv.mpf([lo, hi])
        g, gp, _gpp = _iv_gelu(X)
        return libmp.mpf_cmp(lower(gp), zero) > 0 and g_above_min(lo, hi, X, g, gp)

    def bracket(lo, hi):
        X = iv.mpf([lo, hi])
        g, gp, gpp = _iv_gelu(X)
        return (libmp.mpf_cmp(lower(gpp), zero) > 0 and libmp.mpf_cmp(lower(gp), lip_lo) >= 0
                and libmp.mpf_cmp(upper(gp), lip_hi) <= 0 and g_above_min(lo, hi, X, g, gp))

    old = iv.prec
    iv.prec = 113
    try:
        n_used = {}
        for name, pred, a, b, n in (("g' < 0 on [-2, XB_LO]", decreasing, -2.0, ci.GELU_XB_LO, 1200),
                                    ("g'' > 0, |g'| <= L_B on [XB_LO, XB_HI]", bracket, ci.GELU_XB_LO, ci.GELU_XB_HI, 100),
                                    ("g' > 0 on [XB_HI, 0]", increasing, ci.GELU_XB_HI, 0.0, 700)):
            ends = np.linspace(a, b, n + 1)
            assert float(ends[0]) == a and float(ends[-1]) == b and (np.diff(ends) > 0).all()
            used = 0
            for lo, hi in zip(ends[:-1].tolist(), ends[1:].tolist()):
                used += _iv_prove(pred, lo, hi)
            n_used[name] = used
    finally:
        iv.prec = old
    print("INFO GELU shape proven by interval arithmetic (intervals used, after bisection): %r" % (n_used,))


def test_the_gelu_enclosure_on_adversarial_intervals():
    rng = np.random.default_rng(2)
    with mp.workdps(50):
        xstar = mp.findroot(_gp, mp.mpf("-0.752"))
        xs = float(xstar)
        gmin = _g(xstar)
        ivs = [(xs - 1e-9, xs + 1e-9), (xs, xs), (-0.8, -0.7), (-0.9, -0.6), (-0.81, -0.79), (-0.71, -0.69),
               (-0.7522, -0.7521), (-50.0, 50.0), (-1e3, -0.75), (-0.75, 0.0), (0.0, 0.0), (-1e-300, 1e-300),
               (-5.0, -4.0), (2.0, 3.0), (-0.8, -0.8), (-0.7, -0.7), (-30.0, -20.0), (100.0, 200.0), (-0.7525, 5.0),
               (-1e5, 1e5), (-1.0, -0.8), (-0.7, -0.5), (np.nextafter(-0.8, 0), np.nextafter(-0.7, -1))]
        for _ in range(250):
            c = float(rng.choice([rng.normal(-0.75, 0.1), rng.normal(0.0, 3.0)]))
            w = float(10.0 ** rng.uniform(-15, 1))
            ivs.append((c - w, c + w))
        for lo, hi in ivs:
            glo, ghi, info = ci.gelu_enclosure(np.array([lo]), np.array([hi]))
            glo, ghi = float(glo[0]), float(ghi[0])
            assert glo <= ghi
            pts = [mp.mpf(lo), mp.mpf(hi)] + [mp.mpf(lo) + (mp.mpf(hi) - mp.mpf(lo)) * k / 64 for k in range(1, 64)]
            if mp.mpf(lo) <= xstar <= mp.mpf(hi):
                pts.append(xstar)
                assert glo <= gmin, (lo, hi, glo, gmin)
            for v in pts:
                assert _inside(_g(v), glo, ghi), (lo, hi, glo, ghi, v)
            fl = np.concatenate([[lo, hi], rng.uniform(lo, hi, size=40)]) if hi > lo else np.array([lo])
            fl = np.clip(fl, lo, hi)
            for gv in model.gelu_tanh(fl).tolist():
                assert glo <= gv <= ghi, (lo, hi, glo, ghi, gv)
            if hi - lo <= 1e-9 and abs(lo) < 10:
                assert ghi - glo < 1e-8, (lo, hi, glo, ghi)          # tight on narrow intervals
        glo, ghi, _ = ci.gelu_enclosure(np.array([-0.8]), np.array([-0.7]))
        assert float(ghi[0]) - float(glo[0]) < 0.05


def test_the_interval_pass_contains_the_float64_pass_and_an_mpmath_pass():
    nets = [("random", _small_net(3)), ("random-wide", _small_net(4, scale=0.9)),
            ("at the minimum of GELU", _small_net(5, scale=0.02, hidden_bias=-0.7522)),
            ("large pre-activations", _small_net(6, scale=3.0, bias_scale=3.0))]
    for name, net in nets:
        for k, basis in enumerate(("X", "Z", "X")):
            x, _ = _input(100 + k, basis=basis)
            res = ci.interval_forward(net, x)
            assert res["finite"], name
            lo, hi = res["lo"], res["hi"]
            f64 = model.forward(net, x[None], "f64")[0]
            assert ((lo <= f64) & (f64 <= hi)).all(), name
            assert res["radius"].max() < 1e-6 * max(1.0, float(np.abs(res["centre"]).max())), (name, res["radius"].max())
            with mp.workdps(50):
                ex = _mp_forward(net, x)
                for idx in np.ndindex(*lo.shape):
                    assert _inside(ex[idx], lo[idx], hi[idx]), (name, basis, idx, ex[idx], lo[idx], hi[idx])
            if name == "at the minimum of GELU":
                assert any(st.get("gelu_intervals_meeting_the_bracket", 0) > 0 for st in res["layers"]), res["layers"]
        print("INFO %s: largest output radius %.3g, largest |logit| %.3g"
              % (name, float(res["radius"].max()), float(np.abs(res["centre"]).max())))


def test_a_cancellation_that_only_the_gamma_term_covers():
    """Round 2 of the review (R1-m1).  The other checks cannot catch a bound that is too small (the real float64
    errors are far below the bounds).  Here one layer, fp16 weights 512 and 1 and bias -32768, on the constructed
    input 64 (channel 0) and 2^-40 (channel 1): the dot product has two nonzero terms, 32768 and 2^-40, so in ANY
    summation order, with or without FMA, it rounds to 32768 (2^-40 is below half a unit of 32768, 2^-38), and the
    bias then cancels it: the computed centre is 0 while the exact value is 2^-40.  The exact value must lie inside
    [lo, hi], and must lie OUTSIDE the interval the code would give without the term 2 g1 (S_m + |b|) of the radius
    (the radius floor and one outward step only): removing that term would make this check fail."""
    W = np.zeros((1, 4, 3, 3, 3))
    W[0, 0, 1, 1, 1] = 512.0
    W[0, 1, 1, 1, 1] = 1.0
    b = np.array([-32768.0])
    for v in list(W.reshape(-1)) + list(b):
        assert float(np.float16(v)) == float(v)           # the weights and the bias are fp16 values
    net = model.Net.from_arrays([(W, b)])
    x = np.zeros((4, 1, 1, 1))
    x[0, 0, 0, 0] = 64.0
    x[1, 0, 0, 0] = 2.0 ** -40
    res = ci.interval_forward(net, x)
    assert res["finite"]
    exact = Fraction(512) * Fraction(64) + Fraction(1) * Fraction(2.0 ** -40) + Fraction(-32768)
    assert exact == Fraction(1, 2 ** 40)
    lo, hi = float(res["lo"][0, 0, 0, 0]), float(res["hi"][0, 0, 0, 0])
    c, rad = float(res["centre"][0, 0, 0, 0]), float(res["radius"][0, 0, 0, 0])
    assert Fraction(lo) <= exact <= Fraction(hi), (lo, hi, c, rad)
    lo0 = float(np.nextafter(c - ci.ABS_FLOOR, -np.inf))      # the interval without the gamma term (input exact)
    hi0 = float(np.nextafter(c + ci.ABS_FLOOR, np.inf))
    assert not (Fraction(lo0) <= exact <= Fraction(hi0)), (c, lo0, hi0)
    f64 = float(model.forward(net, x[None], "f64")[0, 0, 0, 0, 0])
    assert lo <= f64 <= hi, (lo, f64, hi)
    # the radius is the gamma term itself: S_m = fl(32768 + 2^-40) = 32768, |b| = 32768
    L = ci.IntervalNet(net).layers[0]
    want = (2.0 * L.g1) * (32768.0 + 32768.0) * L.fac + ci.ABS_FLOOR
    assert abs(rad - want) <= 1e-12 * want, (rad, want)
    print("INFO cancellation check: centre %r, exact 2^-40 = %.3g, radius %.3g (the gamma term), interval without "
          "it [%.3g, %.3g]" % (c, float(exact), rad, lo0, hi0))


def test_a_larger_library_bound_widens_and_still_contains():
    """Round 2 (R1-M2): lib_rel_bound replaces the 1e-13 assumed for np.tanh and np.exp by a larger value."""
    X = np.array([0.5, 1.0, 3.0, 30.0])
    E0 = ci.gelu_error_bound(X, X)
    E9 = ci.gelu_error_bound(X, X, lib_rel_bound=1e-9)
    assert (E9 > E0).all() and (E9 >= 0.5 * X * 1e-9).all(), (E0, E9)
    assert ci.library_bounds(None) == (ci.TANH_REL_BOUND, ci.EXP_REL_BOUND) and ci.library_bounds(1e-9) == (1e-9, 1e-9)
    for bad in (1e-14, 0.0, -1.0, float("nan"), float("inf"), 1.0):
        try:
            ci.library_bounds(bad)
        except ValueError:
            continue
        raise AssertionError("the library bound %r was accepted" % (bad,))
    for name, net in (("random", _small_net(3)), ("at the minimum of GELU", _small_net(5, scale=0.02, hidden_bias=-0.7522))):
        x, _ = _input(100)
        r0 = ci.interval_forward(net, x)
        r9 = ci.interval_forward(net, x, lib_rel_bound=1e-9)
        assert r0["finite"] and r9["finite"], name
        assert r9["radius"].max() > r0["radius"].max(), (name, r0["radius"].max(), r9["radius"].max())
        f64 = model.forward(net, x[None], "f64")[0]
        assert ((r9["lo"] <= f64) & (f64 <= r9["hi"])).all(), name
        lg = f64
        dec = (lg >= 0.0).astype(np.uint8)
        h9, n9, ratio9, det9 = ci.certify(net, x, dec, logits_fp64=lg, lib_rel_bound=1e-9)
        assert det9["bounds"]["tanh_rel_bound"] == 1e-9 and det9["bounds"]["exp_rel_bound"] == 1e-9
        assert det9["bounds"]["library_bounds_are_the_module_defaults"] is False and det9["f64_logits_inside"] is True
        h0, n0, ratio0, det0 = ci.certify(net, x, dec, logits_fp64=lg)
        assert det0["bounds"]["tanh_rel_bound"] == ci.TANH_REL_BOUND and det0["bounds"]["library_bounds_are_the_module_defaults"]
        print("INFO %s: largest output radius with 1e-13 assumed for np.tanh / np.exp %.3g, with 1e-9 %.3g; holds %s / %s, "
              "min |centre| / radius %.3g / %.3g" % (name, float(r0["radius"].max()), float(r9["radius"].max()), h0, h9,
                                                    ratio0, ratio9))


def _backends():
    """The rigorous backends usable here: mpmath_iv always (mpmath is needed by these checks); gmpy2 when it is
    installed (vm/run_session3.sh installs it before the self-checks)."""
    out = []
    for name in ("gmpy2", "mpmath_iv"):
        try:
            out.append(ci.rigorous_backend(name))
        except (ImportError, RuntimeError) as exc:
            # gmpy2 missing, or failing its check when loaded: the session then uses the fallback (and says so)
            assert name == "gmpy2", (name, exc)
            print("INFO gmpy2 cannot be used here (%s: %s): only the fallback mpmath_iv is checked; the session uses it"
                  % (type(exc).__name__, exc))
    assert out and out[-1].name == "mpmath_iv"
    return out


def _tanh_arguments():
    rng = np.random.default_rng(41)
    xs = 0.7518                                              # |x*|; the tanh argument at x* is about 0.6232
    y_star = float(mp.sqrt(2 / mp.pi) * (mp.mpf(xs) + mp.mpf(KAPPA_TXT) * mp.mpf(xs) ** 3))
    special = [0.0, 5e-324, 1e-323, 1e-320, 2.2250738585072014e-308, 1e-300, 1e-160, 1e-17, 1e-8, 2.0 ** -26,
               float(np.nextafter(2.0 ** -26, 0.0)), float(np.nextafter(2.0 ** -26, 1.0)), 0.5, y_star,
               float(np.nextafter(y_star, 0.0)), float(np.nextafter(y_star, 1.0)), 1.0, 3.0, 18.5, 19.06, 20.0, 30.0,
               36.04, 39.99, 40.0, 40.01, 100.0, 700.0, 1e5]
    rand = list((10.0 ** rng.uniform(-30, np.log10(50.0), size=300)).tolist())
    vals = special + rand
    return np.array(vals + [-v for v in vals if v != 0.0], dtype=np.float64)


def test_the_rigorous_tanh_of_each_backend():
    """Plan section 6 (2026-11-19, R4.3): the libraries with directed rounding against mpmath at 200 digits on
    adversarial arguments (0, subnormals, the switch of the fallback at 2^-26, the argument at the minimum of GELU,
    the saturation of tanh around 19-40, Y_SAT and beyond).  lower <= tanh <= upper; lower < upper whenever tanh is
    not a double (every argument but 0); for gmpy2 RoundDown is the largest double <= tanh and RoundUp the smallest
    double >= tanh (checked where 1 - |tanh| is resolved at 200 digits, |v| <= 200)."""
    v = _tanh_arguments()
    for b in _backends():
        lo, hi = b.tanh_enclosure(v)
        assert lo.shape == v.shape and hi.shape == v.shape
        up = b.tanh_round(v, "up")
        dn = b.tanh_round(v, "down")
        worst = 0
        # 2026-11-19, after the first Kaggle run (coordinator): 3600 bits, not 200 digits, so that tanh(x) < x is
        # resolved at the subnormals and 1 - |tanh x| at |x| <= 200 (the strict checks of the exact-rounding library)
        with mp.workprec(3600):
            for x, a, c, u, w in zip(v.tolist(), lo.tolist(), hi.tolist(), up.tolist(), dn.tolist()):
                t = mp.tanh(mp.mpf(x))
                assert a <= c and mp.mpf(a) <= t <= mp.mpf(c), (b.name, x, a, c)
                assert mp.mpf(w) <= t <= mp.mpf(u) and w <= u, (b.name, x, w, u)
                if x == 0.0:
                    assert a == 0.0 and w == 0.0 and u == 0.0, (b.name, a, w, u)
                else:
                    assert a < c and w < u, (b.name, x, a, c, w, u)
                if b.exact_rounding and abs(x) <= 200.0:
                    assert t < mp.mpf(float(np.nextafter(w, np.inf))), (b.name, x, w)     # RD is the largest double <= t
                    assert mp.mpf(float(np.nextafter(u, -np.inf))) < t, (b.name, x, u)    # RU is the smallest double >= t
                    assert w == a, (b.name, x)
                worst = max(worst, int(round((c - a) / max(float(np.spacing(abs(a))), 5e-324))))
        print("INFO rigorous tanh, %s %s: %d arguments, widest enclosure %d units in the last place; load check %r"
              % (b.name, b.version, v.size, worst, b.selftest))
    try:
        ci.rigorous_backend("no such library")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown backend was accepted")
    be, failures = ci.load_rigorous_backend()
    assert be.name in ("gmpy2", "mpmath_iv") and (be.name == "gmpy2" or failures), (be.name, failures)
    with mp.workdps(40):
        assert mp.mpf(ci.KAPPA_LO_R) < mp.mpf(KAPPA_TXT) < mp.mpf(ci.KAPPA_HI_R)
        assert ci.KAPPA_HI_R - ci.KAPPA_LO_R <= 2.0 * float(np.spacing(ci.KAPPA_F))


def test_the_rigorous_point_bounds_of_gelu():
    """gL <= g(x) <= gU against mpmath at 200 digits: around the minimum x* (-0.7518), the bracket ends, near 0 and
    subnormal, large |x| (also where x^3 overflows), random; and the bounds are tight (a few 1e-14 relative)."""
    with mp.workdps(60):
        xstar = float(mp.findroot(_gp, mp.mpf("-0.752")))
    rng = np.random.default_rng(43)
    pts = [xstar, float(np.nextafter(xstar, 0.0)), float(np.nextafter(xstar, -1.0)), -0.7518, -0.75, xstar - 1e-9,
           xstar + 1e-9, xstar - 1e-3, xstar + 1e-3, -0.8, -0.7, float(np.nextafter(-0.8, 0.0)), float(np.nextafter(-0.7, -1.0)),
           0.0, -0.0, 5e-324, -5e-324, 1e-310, -1e-310, 2.2250738585072014e-308, 1e-300, -1e-300, 1e-17, -1e-17, 1e-8,
           -1e-8, 0.5, -0.5, 3.0, -3.0, 10.0, -10.0, 30.0, -30.0, 50.5, -50.5, 1e3, -1e3, 1e10, -1e10, 1e100, -1e100,
           1e110, -1e110]
    pts += rng.normal(0.0, 3.0, size=200).tolist() + rng.normal(-0.75, 0.05, size=100).tolist()
    x = np.array(pts, dtype=np.float64)
    for b in _backends():
        gL, gU, st = ci.rigorous_gelu_bounds(x, b)
        assert st["points"] == x.size and 1 <= st["library_arguments"] <= x.size
        with mp.workdps(200):
            for xi, lo_, hi_ in zip(x.tolist(), gL.tolist(), gU.tolist()):
                ex = _g(xi)
                assert mp.mpf(lo_) <= ex <= mp.mpf(hi_), (b.name, xi, lo_, hi_, mp.nstr(ex, 25))
                if abs(xi) <= 1e3:
                    assert hi_ - lo_ <= 1e-12 * max(1.0, abs(xi)) + 1e-298, (b.name, xi, hi_ - lo_)
        print("INFO rigorous GELU bounds, %s: %d points, %d library arguments, largest width %.3g"
              % (b.name, x.size, st["library_arguments"], float(np.max(gU - gL))))


def test_the_rigorous_enclosure_on_adversarial_intervals():
    """The rigorous enclosure alone contains the exact g on intervals around x*, across the bracket, wide, narrow,
    huge and tiny; the hull used by gelu_enclosure(rigorous=...) contains the 1e-13 one and my float64 GELU."""
    rng = np.random.default_rng(44)
    with mp.workdps(50):
        xstar = mp.findroot(_gp, mp.mpf("-0.752"))
        gmin = _g(xstar)
        xs = float(xstar)
        ivs = [(xs - 1e-9, xs + 1e-9), (xs, xs), (-0.8, -0.7), (-0.9, -0.6), (-0.81, -0.79), (-0.71, -0.69),
               (-50.0, 50.0), (-1e3, -0.75), (-0.75, 0.0), (0.0, 0.0), (-1e-300, 1e-300), (-5.0, -4.0), (2.0, 3.0),
               (-0.8, -0.8), (-0.7, -0.7), (-30.0, -20.0), (100.0, 200.0), (-0.7525, 5.0), (-1e5, 1e5), (-1.0, -0.8),
               (-0.7, -0.5), (np.nextafter(-0.8, 0), np.nextafter(-0.7, -1))]
        for _ in range(120):
            c = float(rng.choice([rng.normal(-0.75, 0.1), rng.normal(0.0, 3.0)]))
            w = float(10.0 ** rng.uniform(-15, 1))
            ivs.append((c - w, c + w))
        lo = np.array([a for a, _b in ivs])
        hi = np.array([b for _a, b in ivs])
        for be in _backends():
            rlo, rhi, st = ci.rigorous_enclosure(lo, hi, be)
            dlo, dhi, _i = ci.gelu_enclosure(lo, hi)
            hlo, hhi, info = ci.gelu_enclosure(lo, hi, rigorous=be)
            assert (hlo <= dlo).all() and (hhi >= dhi).all() and (hlo <= rlo).all() and (hhi >= rhi).all()
            assert info["rigorous_backend"] == be.name and info["rigorous_points"] == 2 * lo.size
            for i, (a, b) in enumerate(ivs):
                pts = [mp.mpf(a), mp.mpf(b)] + [mp.mpf(a) + (mp.mpf(b) - mp.mpf(a)) * k / 32 for k in range(1, 32)]
                if mp.mpf(a) <= xstar <= mp.mpf(b):
                    pts.append(xstar)
                    assert mp.mpf(float(rlo[i])) <= gmin, (be.name, a, b, rlo[i], gmin)
                for v in pts:
                    assert _inside(_g(v), rlo[i], rhi[i]), (be.name, a, b, rlo[i], rhi[i], v)
                fl = np.clip(np.concatenate([[a, b], rng.uniform(a, b, size=16)]) if b > a else np.array([a]), a, b)
                for gv in model.gelu_tanh(fl).tolist():
                    assert hlo[i] <= gv <= hhi[i], (be.name, a, b, gv)
                if b - a <= 1e-9 and abs(a) < 10:
                    assert rhi[i] - rlo[i] < 1e-8, (be.name, a, b, rlo[i], rhi[i])
            print("INFO rigorous enclosure, %s: %d intervals; rigorous end not inside the 1e-13 enclosure at %d of them"
                  % (be.name, lo.size, info["rigorous_enclosure_not_inside_the_1e13_one"]))


def test_the_rigorous_certificate_agrees_with_the_1e13_version_on_random_small_networks():
    """The certificate with the rigorous library and the 1e-13 version give the same verdict on random small
    networks (an ordinary one, a wide one, one at the minimum of GELU, one with large pre-activations); the
    rigorous one contains my float64 pass and, on one network, an mpmath pass (50 digits) of the exact network."""
    nets = [("random", _small_net(3)), ("random-wide", _small_net(4, scale=0.9)),
            ("at the minimum of GELU", _small_net(5, scale=0.02, hidden_bias=-0.7522)),
            ("large pre-activations", _small_net(6, scale=3.0, bias_scale=3.0))]
    for be in _backends():
        n_agree = 0
        for name, net in nets:
            for k, basis in enumerate(("X", "Z")):
                x, _ = _input(200 + k, basis=basis)
                lg = model.forward(net, x[None], "f64")[0]
                dec = (lg >= 0.0).astype(np.uint8)
                h0, n0, r0, d0 = ci.certify(net, x, dec, logits_fp64=lg)
                h1, n1, r1, d1 = ci.certify(net, x, dec, logits_fp64=lg, rigorous=be)
                assert d1["f64_logits_inside"] is True and d0["f64_logits_inside"] is True, (be.name, name)
                # the same verdict, except for a smallest margin within 0.1 % of the radius (a borderline shot)
                if not (0.999 <= r0 <= 1.001):
                    assert h1 == h0, (be.name, name, basis, h0, h1, n0, n1, r0, r1)
                assert d1["rigorous"]["backend"] == be.name and d1["rigorous"]["points"] > 0
                assert d1["bounds"]["rigorous_backend"] == be.name and "assumes nothing" in d1["bounds"]["assumption"]
                assert d0["rigorous"] is None and d0["bounds"]["rigorous_backend"] is None
                n_agree += 1
                if name == "at the minimum of GELU" and basis == "X":
                    res = ci.interval_forward(net, x, rigorous=be)
                    with mp.workdps(50):
                        ex = _mp_forward(net, x)
                        for idx in np.ndindex(*res["lo"].shape):
                            assert _inside(ex[idx], res["lo"][idx], res["hi"][idx]), (be.name, idx)
        print("INFO %s: the rigorous certificate and the 1e-13 one agree on %d shots of random small networks"
              % (be.name, n_agree))


def test_the_radius_grows_when_the_input_is_perturbed():
    net = _small_net(7)
    x, _ = _input(8)
    r0 = ci.interval_forward(net, x)
    r1 = ci.interval_forward(net, x, x_radius=1e-6)
    r2 = ci.interval_forward(net, x, x_radius=1e-3)
    assert (r1["radius"] >= r0["radius"]).all() and r1["radius"].max() > 100 * r0["radius"].max()
    assert (r2["radius"] >= r1["radius"]).all() and r2["radius"].max() > 100 * r1["radius"].max()
    rng = np.random.default_rng(9)
    for _ in range(25):
        xp = x + rng.uniform(-1e-3, 1e-3, size=x.shape)
        f = model.forward(net, xp[None], "f64")[0]
        assert ((r2["lo"] <= f) & (f <= r2["hi"])).all()
    print("INFO largest output radius: exact input %.3g; input box 1e-6: %.3g; input box 1e-3: %.3g"
          % (r0["radius"].max(), r1["radius"].max(), r2["radius"].max()))


def test_the_verdict_on_constructed_cases():
    net = _small_net(10)
    for basis in ("X", "Z"):
        x, dets = _input(11, basis=basis)
        lg = model.forward(net, x[None], "f64")[0]
        dec = (lg >= 0.0).astype(np.uint8)
        holds, n_unc, ratio, det = ci.certify(net, x, dec, basis=basis, logits_fp64=lg)
        assert holds and n_unc == 0 and ratio > 1.0, det
        assert det["basis"] == basis and det["f64_logits_inside"] is True and det["n_contradicting"] == 0
        assert det["n_decision_voxels"] == 2 * 3 * 9 + 2 * 3 * 4 - 9 == int(encode.decision_voxel_mask(3, 3, basis).sum())
        assert det["n_certified_positive"] + det["n_certified_negative"] == det["n_decision_voxels"]
        # the same through certify_dets and through a registered name
        ci.register("test_small_%s" % (basis,), net)
        h2, n2, r2, d2 = ci.certify_dets("test_small_%s" % (basis,), dets[0], 3, 3, basis)
        assert h2 == holds and n2 == n_unc and abs(r2 - ratio) <= 1e-6 * ratio and d2["f64_logits_inside"] is True
        # a decision voxel on the wrong side
        dm = encode.decision_voxel_mask(3, 3, basis)
        c, t, i, j = [int(v) for v in np.argwhere(dm)[5]]
        bad = dec.copy()
        bad[c, t, i, j] ^= 1
        holds, n_unc, ratio, det = ci.certify(net, x, bad)
        assert not holds and n_unc == 0 and det["n_contradicting"] == 1, det
        assert det["contradicting_voxels"][0]["channel"] == c and det["contradicting_voxels"][0]["round"] == t
        # a read-only voxel (channel 1 at round 0 in X memory, channel 0 at round 0 in Z memory) is not required
        ro = encode.read_only_voxel_mask(3, 3, basis)
        c, t, i, j = [int(v) for v in np.argwhere(ro)[0]]
        other = dec.copy()
        other[c, t, i, j] ^= 1
        assert ci.certify(net, x, other)[0] is True
        # the basis is read from the input
        try:
            ci.certify(net, x, dec, basis=("Z" if basis == "X" else "X"))
        except ValueError:
            pass
        else:
            raise AssertionError("a wrong basis was accepted")
    # logits exactly 0 everywhere: every decision is "uncertain"
    zero = model.Net.from_arrays([(np.zeros((3, 4, 3, 3, 3)), np.zeros(3)), (np.zeros((4, 3, 3, 3, 3)), np.zeros(4))])
    x, _ = _input(12)
    lg = model.forward(zero, x[None], "f64")[0]
    assert (lg == 0.0).all()
    holds, n_unc, ratio, det = ci.certify(zero, x, (lg >= 0.0).astype(np.uint8))
    assert not holds and n_unc == det["n_decision_voxels"] == 69 and ratio < 1.0, det
    try:
        ci.certify("no such network", x, (lg >= 0.0).astype(np.uint8))
    except KeyError:
        pass
    else:
        raise AssertionError("an unknown name was accepted")


def test_the_decision_voxels_are_those_of_rule_1():
    rng = np.random.default_rng(13)
    W1 = np.zeros((2, 4, 3, 3, 3))
    W1[:, :2] = rng.normal(0.0, 0.05, size=(2, 2, 3, 3, 3))
    net = model.Net.from_arrays([(W1, np.zeros(2)), (rng.normal(0.0, 0.05, size=(4, 2, 3, 3, 3)), np.full(4, -1.0))])
    for basis in ("X", "Z"):
        x, dets = _input(14, d=9, T=9, basis=basis, density=0.02)
        holds, n_unc, ratio, det = ci.certify_dets(net, dets[0], 9, 9, basis)
        assert det["n_decision_voxels"] == 2097 == encode.DECISIONS_PER_SHOT[(9, 9)], det["n_decision_voxels"]
        assert holds and det["n_certified_negative"] == 2097 and det["f64_logits_inside"] is True, det


def test_run_time_on_release_shaped_random_networks():
    """Information for the session's time budget (not a limit): one certificate of a random network with the
    layer shapes of the Fast model at d = T = 9 and of the Accurate model at d = T = 13."""
    rng = np.random.default_rng(15)
    for name, n_layers, d in (("Fast-shaped", 4, 9), ("Accurate-shaped", 6, 13)):
        chans = [4] + [128] * (n_layers - 1) + [4]
        pairs = []
        for li in range(n_layers):
            fan_in = 27 * chans[li]
            W = rng.normal(0.0, 1.0 / math.sqrt(fan_in), size=(chans[li + 1], chans[li], 3, 3, 3))
            pairs.append((W.astype(np.float16).astype(np.float64),
                          rng.normal(0.0, 0.1, size=chans[li + 1]).astype(np.float16).astype(np.float64)))
        net = model.Net.from_arrays(pairs)
        x, dets = _input(16, d=d, T=d, basis="X", density=0.01)
        t0 = time.time()
        lg = model.forward(net, x[None], "f64")[0]
        t_plain = time.time() - t0
        dec = (lg >= 0.0).astype(np.uint8)
        t0 = time.time()
        holds, n_unc, ratio, det = ci.certify(net, x, dec, logits_fp64=lg)
        t_cert = time.time() - t0
        assert det["finite"] and det["f64_logits_inside"] is True, det["layers"]
        print("INFO %s at d = T = %d: plain f64 pass %.3f s, certificate %.3f s (ratio %.1f); holds %s, uncertain %d "
              "of %d, largest output radius %.3g, min |logit|/radius %.3g"
              % (name, d, t_plain, t_cert, t_cert / max(t_plain, 1e-9), holds, n_unc, det["n_decision_voxels"],
                 det["max_radius"], ratio))
        # the rigorous certificate (plan section 6, 2026-11-19): gmpy2 on the release shapes; the fallback only on
        # the Fast shape at d = T = 5 (it is about 100 times slower), for the estimate of its run time
        for be in _backends():
            if be.name == "mpmath_iv" and name != "Fast-shaped":
                continue
            xd, ld = (x, lg) if be.name == "gmpy2" else (None, None)
            if xd is None:
                xd, _dd = _input(16, d=5, T=5, basis="X", density=0.01)
                ld = model.forward(net, xd[None], "f64")[0]
            t0 = time.time()
            h1, n1, r1, d1 = ci.certify(net, xd, (ld >= 0.0).astype(np.uint8), logits_fp64=ld, rigorous=be)
            t_r = time.time() - t0
            rg = d1["rigorous"]
            assert d1["f64_logits_inside"] is True and rg["points"] > 0
            print("INFO %s, rigorous with %s at d = T = %d: certificate %.3f s, of which %.3f s in the library for %d "
                  "distinct arguments of %d interval ends (%.2f microseconds per call); holds %s"
                  % (name, be.name, int(xd.shape[1]), t_r, rg["library_seconds"], rg["library_arguments"], rg["points"],
                     1e6 * rg["library_seconds"] / max(1, rg["library_arguments"]), h1))
