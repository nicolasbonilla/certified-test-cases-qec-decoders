#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5a_ball.py -- A4 of PLAN_SESION_5.md (section 1): an INDEPENDENT re-evaluation of the pre-decoder in ball
arithmetic, with Arb through python-flint (pinned 0.9.0).

Independence (plan, A4).  This module reads the weight file with st_reader itself and indexes W[o, c, a, be, ga]
explicitly; it uses neither model.py nor certify_interval.py for the convolution or for the activation (model.py is
imported only by tiny_self_test(), as the double-precision copy the result is compared with).  It shares with the
rest of the audit: st_reader.py (the file format), and whatever the caller passes in (the network input of
encode.py, the decision mask, the double-precision logits and R4.3's interval).

The network (the definition, written out again): layers of 3-D convolutions 3x3x3 with zero padding 1 and a bias,
    z[o, t, i, j] = b[o] + sum over c, a, be, ga in 0..2 of W[o, c, a, be, ga] * in[c, t + a - 1, i + be - 1, j + ga - 1]
(zero outside the volume), with g(x) = x/2 * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) )) between layers and nothing
after the last one.

Every number is a ball (midpoint and radius) at PREC_BITS = 128 bits:
  * the weights and biases are exact: an fp16 value is m * 2^-24 with a whole m (st_reader.f16_to_scaled_int64); the
    whole numbers m go into the matrix, and each result is multiplied by the exact ball 2^-24 afterwards;
  * the input is exact: its values are 0, 1/2 and 1; the whole numbers 2x go into the matrix of the first layer and
    its results are multiplied by 2^-25 (so the first layer's outputs are exact balls of radius 0);
  * ONE matrix product of balls per layer (arb_mat * arb_mat): the rows of the left matrix are the positions (t, i, j),
    its columns the 27 * C_in neighbouring inputs of the position (zeros outside the volume) and one more column that
    multiplies the bias; the right matrix has the rows (a, be, ga, c) -> W[o, c, a, be, ga] and a last row b[o].
    No Python loop runs over the terms of a sum;
  * the activation by Arb's own tanh and square root: sqrt(2/pi) = (2 / pi).sqrt() with Arb's pi, and 0.044715 as the
    rational 44715/1000000 (the ball arb(44715) / arb(1000000)).  One Python call sequence per activation.
The result is, for every output voxel, a ball that contains the logit of the exact network (exact reals, real
constants) -- the same real number that R4.3's interval [lo, hi] encloses (certify_interval.py, property (a)).

THE CHECK OF A SET (plan, A4; check_set): for every DECISION voxel, with the double-precision decision dec:
  side      the ball excludes zero on the side of dec (ball > 0 for 1, ball < 0 for 0);
  overlap   the ball overlaps [lo, hi].
The check HOLDS when both are true at every decision.  A ball disjoint from [lo, hi], or excluding zero on the other
side, is a DEFECT.  A ball that contains zero is neither (the check does not hold, no defect).
Comparisons of balls are python-flint's operators, which are True only when the relation holds for every pair of
points of the two balls; load_flint() checks that meaning on balls with a known answer, and check_set() compares
each answer with the midpoint and radius read as floats (a disagreement is a BallDefect).

python-flint's interface used here (0.9.0; written without the library at hand -- load_flint() checks every one of
them and fails with BallSetupError saying which one is not as expected):
    flint.ctx.prec = 128;  flint.arb(int);  + - * / between arb;  arb.tanh();  arb.sqrt();  arb.pi();
    arb.exp() (only in the check of tanh when the library is loaded);
    float(arb) (the midpoint);  arb.rad() (the radius as an arb);  < > == != between arb;
    flint.arb_mat(rows, columns, flat list);  arb_mat * arb_mat;  arb_mat.entries() (flat list, row by row).
"""
from __future__ import annotations

import math
import re
import time

PREC_BITS = 128
KAPPA_NUM, KAPPA_DEN = 44715, 1000000   # 0.044715 as a rational
WEIGHT_EXP = 24                         # an fp16 value is m * 2^-24
MAX_LISTED = 20
SELF_TEST_SEED = 20261121
SELF_TEST_TOL = 1e-10                   # |midpoint - double-precision logit| <= tol * (1 + |logit|) at tiny size
RADIUS_SLACK = 4.0                      # float reading of a radius, times this, in the float-level sanity checks

_STATE = {"flint": None, "info": None, "const": None}


class BallSetupError(Exception):
    """python-flint cannot be used as this module needs it (missing, another interface, a failed check): A4 is
    'not done'."""


class BallDefect(Exception):
    """This module contradicted itself (a comparison of balls that disagrees with their midpoints and radii, a
    precision that changed).  The session stops."""


# ----------------------------------------------------------------------------
# python-flint: loading and the checks of its interface
# ----------------------------------------------------------------------------

def _need(cond, text):
    if not cond:
        raise BallSetupError(text)


def _pi(arb):
    for name in ("pi", "const_pi"):
        fn = getattr(arb, name, None)
        if fn is not None:
            return fn(), "arb.%s()" % (name,)
    return arb(1).atan() * arb(4), "4 * arb(1).atan()"


def mat_entries(P):
    """The entries of an arb_mat as a flat list, row by row."""
    fn = getattr(P, "entries", None)
    if fn is not None:
        return list(fn())
    fn = getattr(P, "table", None) or getattr(P, "tolist", None)
    if fn is not None:
        return [e for row in fn() for e in row]
    return [P[i, j] for i in range(P.nrows()) for j in range(P.ncols())]


def make_mat(arb_mat, n_rows, n_cols, flat):
    """arb_mat(n_rows, n_cols, flat list); the list-of-rows form if the first is not accepted."""
    if len(flat) != n_rows * n_cols:
        raise ValueError("a matrix of %d x %d needs %d entries, got %d" % (n_rows, n_cols, n_rows * n_cols, len(flat)))
    try:
        return arb_mat(n_rows, n_cols, flat)
    except TypeError:
        return arb_mat([flat[r * n_cols:(r + 1) * n_cols] for r in range(n_rows)])


def exact_ball(arb, value):
    """The exact ball of a finite Python float (a dyadic rational: whole numerator over a power of two)."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("exact_ball needs a finite number, got %r" % (value,))
    num, den = v.as_integer_ratio()
    return arb(num) / arb(den)


def load_flint():
    """Imports python-flint, sets the precision to PREC_BITS and checks the interface on values with known answers.
    Returns the information dict (version, how pi is obtained, the checks).  BallSetupError when python-flint is
    missing or any check fails.  The result is kept: later calls return it."""
    if _STATE["info"] is not None:
        return _STATE["info"]
    try:
        import flint
    except Exception as exc:
        raise BallSetupError("python-flint cannot be imported (%s: %s)" % (type(exc).__name__, exc))
    info = {"python_flint": str(getattr(flint, "__version__", "unknown")), "prec_bits": PREC_BITS, "checks": []}
    try:
        arb, arb_mat = flint.arb, flint.arb_mat
        flint.ctx.prec = PREC_BITS
        _need(int(flint.ctx.prec) == PREC_BITS, "flint.ctx.prec reads %r after setting %d" % (flint.ctx.prec, PREC_BITS))
        zero, one, two = arb(0), arb(1), arb(2)
        t1, t2 = arb(1) / arb(3), arb(1) / arb(3)
        r = float(t1.rad())
        _need(0.0 < r <= 2.0 ** -120, "the radius of 1/3 at %d bits reads %r (expected about 2^-130): the precision is "
                                      "not in effect, or arb.rad() / float() do not mean what this module assumes"
              % (PREC_BITS, r))
        _need(abs(float(t1) - 1.0 / 3.0) <= 1e-16, "float(arb(1)/arb(3)) reads %r" % (float(t1),))
        info["checks"].append("1/3 is a ball of radius %.3g" % (r,))
        # the meaning of the comparisons: True only when certain
        _need((t1 > zero) is True and (t1 < one) is True and (one < two) is True and (two > one) is True,
              "a comparison that is certain is not True")
        _need(not (t1 == t2) and not (t1 != t2) and not (t1 < t2) and not (t1 > t2),
              "two balls of 1/3 compare as ==, !=, < or >: the comparisons are not 'True only when certain'")
        _need((two == arb(2)) is True and not (two != arb(2)), "exact equal balls do not compare as equal")
        info["checks"].append("comparisons of balls are True only when certain")
        # powers of two.  Their VALUE is required; that the balls are exact (radius 0) is recorded and expected,
        # but not required: a division that left a radius of one unit in the last place would widen the results
        # by nothing that matters and would not make them wrong.
        quarter = one / arb(4)
        scale = one / arb(2 ** WEIGHT_EXP)
        scale0 = one / arb(2 ** (WEIGHT_EXP + 1))
        half = one / two
        _need(float(quarter) == 0.25 and float(scale) == 2.0 ** -WEIGHT_EXP and float(scale0) == 2.0 ** -(WEIGHT_EXP + 1)
              and float(half) == 0.5, "a power of two does not have its value")
        big = arb(2 ** 60 + 1) * scale
        e = exact_ball(arb, 0.1)
        _need(float(e) == 0.1 and not (big * arb(2 ** WEIGHT_EXP) < arb(2 ** 60 + 1))
              and not (big * arb(2 ** WEIGHT_EXP) > arb(2 ** 60 + 1)),
              "the ball of the double 0.1, or a product with a power of two, does not have its value")
        tiny = [float(v.rad()) for v in (quarter, scale, scale0, half, big, e)]
        _need(all(0.0 <= v <= 2.0 ** -120 for v in tiny), "a ball that should be exact has a radius of %r" % (max(tiny),))
        info["dyadic_balls_are_exact"] = bool(all(v == 0.0 for v in tiny))
        # tanh, sqrt, pi
        th = one.tanh()
        _need(abs(float(th) - math.tanh(1.0)) <= 1e-15 and 0.0 < float(th.rad()) <= 2.0 ** -120, "arb.tanh() of 1 reads %r"
              % (float(th),))
        e2 = two.exp()                                   # tanh(1) = (e^2 - 1) / (e^2 + 1), with Arb's own exp
        diff = th - (e2 - one) / (e2 + one)
        _need(not (diff > zero) and not (diff < zero) and float(diff.rad()) <= 2.0 ** -118 and abs(float(diff)) <= 2.0 ** -118,
              "arb.tanh() of 1 is not (e^2 - 1) / (e^2 + 1) at %d bits" % (PREC_BITS,))
        sq = two.sqrt()
        _need(abs(float(sq) - math.sqrt(2.0)) <= 1e-15 and not (sq * sq < two) and not (sq * sq > two)
              and 0.0 < float((sq * sq - two).rad()) <= 2.0 ** -118, "arb.sqrt() of 2 is not a tight ball around sqrt(2)")
        pi, how = _pi(arb)
        lo_p = arb(31415926535897932384626433832795028) / arb(10 ** 34)         # pi = 3.14159265358979323846264338327950288...
        hi_p = arb(31415926535897932384626433832795029) / arb(10 ** 34)
        _need((pi > lo_p) is True and (pi < hi_p) is True, "Arb's pi (%s) does not lie between its known digits" % (how,))
        info["pi_from"] = how
        info["checks"].append("tanh(1) = (e^2 - 1)/(e^2 + 1), sqrt(2)^2 = 2, pi between its known digits")
        beta = (two / pi).sqrt()
        kappa = arb(KAPPA_NUM) / arb(KAPPA_DEN)
        _need(abs(float(beta) - math.sqrt(2.0 / math.pi)) <= 1e-15, "sqrt(2/pi) reads %r" % (float(beta),))
        _need(not (kappa * arb(KAPPA_DEN) < arb(KAPPA_NUM)) and not (kappa * arb(KAPPA_DEN) > arb(KAPPA_NUM))
              and abs(float(kappa) - 0.044715) <= 1e-17, "the ball of 44715/1000000 reads %r" % (float(kappa),))
        # matrices
        A = make_mat(arb_mat, 2, 3, [1, 2, 3, 4, 5, 6])
        B = make_mat(arb_mat, 3, 2, [1, 0, 0, 1, 1, 1])
        got = mat_entries(A * B)
        _need(len(got) == 4 and [float(v) for v in got] == [4.0, 5.0, 10.0, 11.0]
              and all(float(v.rad()) <= 2.0 ** -120 for v in got), "arb_mat * arb_mat or its entries are not as expected: %r"
              % ([float(v) for v in got],))
        info["whole_number_products_are_exact"] = bool(all(float(v.rad()) == 0.0 for v in got))
        got = mat_entries(make_mat(arb_mat, 1, 2, [t1, t2]) * make_mat(arb_mat, 2, 1, [3, 3]))
        _need(len(got) == 1 and not (got[0] < two) and not (got[0] > two) and abs(float(got[0]) - 2.0) <= 1e-30
              and 0.0 < float(got[0].rad()) <= 2.0 ** -118, "a product of matrices of balls is not a tight ball")
        info["checks"].append("arb_mat products: whole numbers exact, balls tight")
    except BallSetupError:
        raise
    except Exception as exc:
        raise BallSetupError("python-flint %s does not have the interface this module was written for (%s: %s)"
                             % (info["python_flint"], type(exc).__name__, str(exc)[:400]))
    _STATE["flint"] = flint
    _STATE["const"] = {"zero": zero, "one": one, "two": two, "half": half, "scale": scale, "scale0": scale0,
                       "beta": beta, "kappa": kappa}
    _STATE["info"] = info
    return info


def _flint():
    load_flint()
    f = _STATE["flint"]
    if int(f.ctx.prec) != PREC_BITS:
        raise BallDefect("flint.ctx.prec is %r, not %d: something changed the precision" % (f.ctx.prec, PREC_BITS))
    return f


# ----------------------------------------------------------------------------
# the weights, straight from the file
# ----------------------------------------------------------------------------

def _natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _layer_from_scaled(name, mW, mb):
    """mW: whole numbers of shape (O, C, 3, 3, 3) with W = mW * 2^-24; mb: (O,).  Returns the layer record: 'ints' is
    the flat list, row by row, of the matrix with 27 * C + 1 rows and O columns whose row ((a * 3 + be) * 3 + ga) * C
    + c holds W[o, c, a, be, ga] for o = 0..O-1, and whose last row holds the bias."""
    O, C = int(mW.shape[0]), int(mW.shape[1])
    if mW.ndim != 5 or tuple(mW.shape[2:]) != (3, 3, 3) or tuple(mb.shape) != (O,):
        raise BallSetupError("%s: weight %r / bias %r are not (O, C, 3, 3, 3) and (O,)" % (name, mW.shape, mb.shape))
    ints = []
    for a in range(3):
        for be in range(3):
            for ga in range(3):
                for c in range(C):
                    ints.extend(int(v) for v in mW[:, c, a, be, ga].tolist())
    ints.extend(int(v) for v in mb.tolist())
    return {"name": name, "C": C, "O": O, "ints": ints, "mat": None}


def layers_from_arrays(pairs):
    """[(W, b)] float16 arrays (W of shape (O, C, 3, 3, 3)) -> layer records (for the self-checks)."""
    import st_reader
    out = []
    for k, (W, b) in enumerate(pairs):
        mW, eW = st_reader.f16_to_scaled_int64(W)
        mb, eb = st_reader.f16_to_scaled_int64(b)
        if (eW, eb) != (-WEIGHT_EXP, -WEIGHT_EXP):
            raise BallSetupError("st_reader's scale is not 2^-%d" % (WEIGHT_EXP,))
        out.append(_layer_from_scaled("layer%d" % (k,), mW, mb))
    _check_chain(out)
    return out


def read_layers(path, expect_sha256=None):
    """The convolution stack of a .safetensors file, read with st_reader: every '<prefix>.weight' with five axes and
    its '<prefix>.bias', in the order of the numbers inside the names; fp16 values only.  Returns (layers, sha256)."""
    import st_reader
    stf = st_reader.read_safetensors(path, strict=True)
    if expect_sha256 is not None and str(expect_sha256).strip().lower() != stf.sha256:
        raise BallSetupError("%s: SHA-256 %s, expected %s" % (path, stf.sha256, expect_sha256))
    names = list(stf.tensors.keys())
    w_names = sorted([n for n in names if n.endswith(".weight")], key=_natural_key)
    if not w_names:
        raise BallSetupError("%s: no '*.weight' tensor" % (path,))
    used, layers = set(), []
    for wn in w_names:
        bn = wn[:-len("weight")] + "bias"
        if bn not in stf.tensors:
            raise BallSetupError("%s: %r has no %r" % (path, wn, bn))
        mW, eW = st_reader.f16_to_scaled_int64(stf.tensors[wn])
        mb, eb = st_reader.f16_to_scaled_int64(stf.tensors[bn])
        if (eW, eb) != (-WEIGHT_EXP, -WEIGHT_EXP):
            raise BallSetupError("st_reader's scale is not 2^-%d" % (WEIGHT_EXP,))
        layers.append(_layer_from_scaled(wn[:-len(".weight")], mW, mb))
        used.update((wn, bn))
    extra = [n for n in names if n not in used]
    if extra:
        raise BallSetupError("%s: tensors besides the convolutions: %r" % (path, extra))
    _check_chain(layers)
    return layers, stf.sha256


def _check_chain(layers):
    for a, b in zip(layers[:-1], layers[1:]):
        if a["O"] != b["C"]:
            raise BallSetupError("layer %s gives %d channels, %s takes %d" % (a["name"], a["O"], b["name"], b["C"]))


def _layer_mat(layer):
    if layer["mat"] is None:
        f = _flint()
        layer["mat"] = make_mat(f.arb_mat, 27 * layer["C"] + 1, layer["O"], layer["ints"])
    return layer["mat"]


# ----------------------------------------------------------------------------
# the forward pass in balls
# ----------------------------------------------------------------------------

def neighbours(T, H, W):
    """For every position (t * H + i) * W + j, the 27 positions (t + a - 1, i + be - 1, j + ga - 1) in the order
    k = (a * 3 + be) * 3 + ga, or -1 outside the volume."""
    out = []
    for t in range(T):
        for i in range(H):
            for j in range(W):
                lst = []
                for a in (-1, 0, 1):
                    tt = t + a
                    for be in (-1, 0, 1):
                        ii = i + be
                        for ga in (-1, 0, 1):
                            jj = j + ga
                            inside = 0 <= tt < T and 0 <= ii < H and 0 <= jj < W
                            lst.append((tt * H + ii) * W + jj if inside else -1)
                out.append(lst)
    return out


def ball_forward(layers, x, progress=None):
    """The forward pass on one input.  layers: read_layers() / layers_from_arrays(); x: array (C_in, T, H, W) whose
    values are 0, 1/2 or 1.  Returns (rows, stats): rows[(t * H + i) * W + j][o] is the ball of logit (o, t, i, j);
    stats: seconds, per layer the seconds of the matrix product and of the activation, the largest radius of the
    logits, and whether the first layer's sums are exact balls."""
    import numpy as np
    f = _flint()
    k = _STATE["const"]
    arb_mat = f.arb_mat
    zero, one, two, half, beta, kappa = k["zero"], k["one"], k["two"], k["half"], k["beta"], k["kappa"]
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[0] != layers[0]["C"]:
        raise ValueError("the input must have shape (%d, T, H, W), got %r" % (layers[0]["C"], x.shape))
    C0, T, H, W = (int(v) for v in x.shape)
    two_x = np.rint(2.0 * x)
    if not np.array_equal(two_x / 2.0, x) or two_x.min() < 0 or two_x.max() > 2:
        raise ValueError("the input values must be 0, 1/2 or 1")
    two_x = two_x.astype(np.int64)
    n_pos = T * H * W
    nbr = neighbours(T, H, W)
    rows = [[int(two_x[c, t, i, j]) for c in range(C0)] for t in range(T) for i in range(H) for j in range(W)]
    t_all = time.time()
    stats = {"layers": [], "positions": n_pos}
    last = len(layers) - 1
    for li, L in enumerate(layers):
        C, O = L["C"], L["O"]
        first = li == 0
        pad = [0] * C if first else [zero] * C
        unit = 2 if first else one                     # multiplies the bias row: 2 * 2^-25 = 2^-24 in the first layer
        t0 = time.time()
        flat = []
        extend, append = flat.extend, flat.append
        for pos in range(n_pos):
            for q in nbr[pos]:
                extend(rows[q] if q >= 0 else pad)
            append(unit)
        A = make_mat(arb_mat, n_pos, 27 * C + 1, flat)
        del flat
        t1 = time.time()
        P = A * _layer_mat(L)                          # the one matrix product of balls of this layer
        del A
        t2 = time.time()
        ent = mat_entries(P)
        del P
        if len(ent) != n_pos * O:
            raise BallDefect("layer %s: the product has %d entries, expected %d" % (L["name"], len(ent), n_pos * O))
        scale = k["scale0"] if first else k["scale"]
        st = {"layer": L["name"], "seconds_build": t1 - t0, "seconds_product": t2 - t1}
        if first:
            # the first layer's sums are sums of products of whole numbers: exact balls are expected (radius 0)
            st["largest_sum_radius_in_a_sample"] = max(float(e.rad()) for e in ent[::max(1, len(ent) // 2000)])
            st["sums_are_exact_balls"] = bool(st["largest_sum_radius_in_a_sample"] == 0.0)
        if li < last:
            act = []
            put = act.append
            for e in ent:
                v = e * scale
                put((v * half) * (one + (beta * (v + kappa * (v * v * v))).tanh()))
            rows = [act[p * O:(p + 1) * O] for p in range(n_pos)]
            st["seconds_activation"] = time.time() - t2
            st["largest_activation_radius_in_a_sample"] = max(float(e.rad()) for e in act[::max(1, len(act) // 2000)])
            del act
        else:
            out = [e * scale for e in ent]
            rows = [out[p * O:(p + 1) * O] for p in range(n_pos)]
            st["seconds_activation"] = 0.0
            stats["largest_logit_radius"] = max(float(e.rad()) for e in out)
        del ent
        stats["layers"].append(st)
        if progress is not None:
            progress("ball pass: layer %s done (%.1f s product)" % (L["name"], st["seconds_product"]))
    stats["seconds"] = time.time() - t_all
    stats["shape"] = [int(layers[-1]["O"]), T, H, W]
    return rows, stats


def midpoints(rows, T, H, W):
    """The midpoints of the logit balls as a float array (O, T, H, W)."""
    import numpy as np
    O = len(rows[0])
    out = np.zeros((O, T, H, W), dtype=np.float64)
    for t in range(T):
        for i in range(H):
            for j in range(W):
                r = rows[(t * H + i) * W + j]
                for o in range(O):
                    out[o, t, i, j] = float(r[o])
    return out


# ----------------------------------------------------------------------------
# the check of a set
# ----------------------------------------------------------------------------

def check_set(rows, f64_logits, dec, lo, hi, decision_mask, max_listed=MAX_LISTED):
    """The plan's check on the DECISION voxels (module docstring).  rows: ball_forward's; f64_logits, dec, lo, hi and
    decision_mask: arrays (O, T, H, W) (the double-precision logits and decisions of my copy, R4.3's interval, and
    encode.decision_voxel_mask).  Returns a dict: holds, defect, n_decisions, n_side_ok, n_contains_zero,
    n_wrong_side, n_disjoint, largest_radius, largest_abs_midpoint_minus_f64, smallest_abs_midpoint,
    smallest_abs_midpoint_over_radius, listed (the first offending voxels)."""
    import numpy as np
    f = _flint()
    arb = f.arb
    zero = _STATE["const"]["zero"]
    dec = np.asarray(dec)
    mask = np.asarray(decision_mask, dtype=bool)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    f64 = np.asarray(f64_logits, dtype=np.float64)
    O, T, H, W = mask.shape
    if not (dec.shape == lo.shape == hi.shape == f64.shape == mask.shape) or len(rows) != T * H * W or len(rows[0]) != O:
        raise ValueError("check_set: the arrays and the balls do not have the same shape")
    if not (np.isfinite(lo[mask]).all() and np.isfinite(hi[mask]).all() and (lo[mask] <= hi[mask]).all()):
        raise ValueError("check_set: R4.3's interval is not finite or has lo > hi")
    n = side_ok = contains_zero = wrong = disjoint = 0
    r_max = d_max = 0.0
    m_min = ratio_min = float("inf")
    listed = []
    for o, t, i, j in np.argwhere(mask).tolist():
        B = rows[(t * H + i) * W + j][o]
        d = int(dec[o, t, i, j])
        L, U, v = float(lo[o, t, i, j]), float(hi[o, t, i, j]), float(f64[o, t, i, j])
        mid, rad = float(B), float(B.rad())
        if not (math.isfinite(mid) and math.isfinite(rad)):
            raise BallDefect("a logit ball is not finite at voxel %r" % ((o, t, i, j),))
        pos, neg = bool(B > zero), bool(B < zero)
        above, below = bool(B > exact_ball(arb, U)), bool(B < exact_ball(arb, L))
        slack = RADIUS_SLACK * rad + 1e-300
        # the float reading must not contradict a certain comparison, nor show a certain one that was not found
        if (pos and not mid > 0.0) or (neg and not mid < 0.0) or (pos and neg) or (above and not mid > U) \
                or (below and not mid < L) or (not pos and not neg and abs(mid) > slack) \
                or (not above and mid - slack > U) or (not below and mid + slack < L):
            raise BallDefect("voxel %r: the comparisons of the ball (midpoint %r, radius %r) with 0 and [%r, %r] gave "
                             ">0 %s, <0 %s, >hi %s, <lo %s, which its midpoint and radius contradict"
                             % ((o, t, i, j), mid, rad, L, U, pos, neg, above, below))
        n += 1
        ok_side = pos if d == 1 else neg
        bad_side = neg if d == 1 else pos
        off = above or below
        side_ok += 1 if ok_side else 0
        wrong += 1 if bad_side else 0
        contains_zero += 1 if not (pos or neg) else 0
        disjoint += 1 if off else 0
        r_max = max(r_max, rad)
        d_max = max(d_max, abs(mid - v))
        m_min = min(m_min, abs(mid))
        ratio_min = min(ratio_min, abs(mid) / rad if rad > 0.0 else float("inf"))
        if (bad_side or off or not ok_side) and len(listed) < int(max_listed):
            listed.append({"channel": o, "round": t, "row": i, "col": j, "decision_f64": d, "logit_f64": v,
                           "ball_midpoint": mid, "ball_radius": rad, "lo": L, "hi": U,
                           "what": ("excludes zero on the other side" if bad_side else
                                    ("disjoint from R4.3's interval" if off else "contains zero"))})
    holds = bool(n > 0 and side_ok == n and disjoint == 0)
    return {"holds": holds, "defect": bool(wrong > 0 or disjoint > 0), "n_decisions": n, "n_side_ok": side_ok,
            "n_contains_zero": contains_zero, "n_wrong_side": wrong, "n_disjoint": disjoint, "largest_radius": r_max,
            "largest_abs_midpoint_minus_f64": d_max, "smallest_abs_midpoint": (m_min if n else None),
            "smallest_abs_midpoint_over_radius": (ratio_min if n and math.isfinite(ratio_min) else None),
            "listed": listed}


# ----------------------------------------------------------------------------
# the self-test at tiny size against the double-precision copy
# ----------------------------------------------------------------------------

def tiny_network(seed=SELF_TEST_SEED, channels=(4, 6, 5, 4)):
    """[(W, b)] float16: a small random convolution stack (for the self-test and the self-checks)."""
    import numpy as np
    rng = np.random.default_rng(int(seed))
    pairs = []
    for cin, cout in zip(channels[:-1], channels[1:]):
        W = (rng.standard_normal((cout, cin, 3, 3, 3)) * 0.35).astype(np.float16)
        b = (rng.standard_normal(cout) * 0.2).astype(np.float16)
        pairs.append((W, b))
    return pairs


def tiny_self_test(seed=SELF_TEST_SEED, shape=(3, 3, 4)):
    """A random network 4 -> 6 -> 5 -> 4 and a random input with values 0, 1/2, 1 on a volume of 3 x 3 x 4: the ball
    pass against model.forward in double precision (model.py is used here ONLY as the copy to compare with).  Checks:
    every midpoint within SELF_TEST_TOL (1 + |logit|) of the double-precision logit, every radius below 2^-90.
    Whether the first layer's sums are exact balls is recorded.  Returns a dict; BallSetupError when a check fails."""
    import numpy as np
    import model
    pairs = tiny_network(seed)
    rng = np.random.default_rng(int(seed) + 1)
    T, H, W = shape
    x = rng.integers(0, 3, size=(4, T, H, W)).astype(np.float64) / 2.0
    net = model.Net.from_arrays([(Wt.astype(np.float64), b.astype(np.float64)) for Wt, b in pairs])
    ref = model.forward(net, x[None], mode="f64")[0]
    rows, stats = ball_forward(layers_from_arrays(pairs), x)
    mids = midpoints(rows, T, H, W)
    err = float(np.max(np.abs(mids - ref) / (1.0 + np.abs(ref))))
    _need(mids.shape == ref.shape, "the tiny self-test gave shape %r, the double-precision copy %r" % (mids.shape, ref.shape))
    _need(err <= SELF_TEST_TOL, "the tiny self-test: the ball midpoints differ from the double-precision copy by %.3g "
                                "(relative to 1 + |logit|; limit %.0e): the ball pass does not compute the same network"
          % (err, SELF_TEST_TOL))
    _need(stats["largest_logit_radius"] <= 2.0 ** -90, "the tiny self-test: a logit radius of %.3g at %d bits"
          % (stats["largest_logit_radius"], PREC_BITS))
    return {"largest_relative_difference_from_the_f64_copy": err, "largest_logit_radius": stats["largest_logit_radius"],
            "first_layer_sums_are_exact_balls": stats["layers"][0].get("sums_are_exact_balls"),
            "largest_first_layer_sum_radius": stats["layers"][0].get("largest_sum_radius_in_a_sample"),
            "logits": int(ref.size), "largest_abs_logit": float(np.abs(ref).max()), "seconds": stats["seconds"]}
