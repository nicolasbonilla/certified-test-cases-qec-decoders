#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
certify_interval.py -- R4.3 of PLAN_SESION_3.md (section 1): "decisions independent of rounding".

A forward pass of the pre-decoder (the layer structure of model.py: 3-D convolutions 3x3x3, zero padding 1,
bias, GELU in its tanh form between layers, nothing after the last) in INTERVAL ARITHMETIC, float64
throughout, vectorised over the whole volume.  For every decision voxel of stop rule 1
(encode.decision_voxel_mask: 2,097 per shot at d = T = 9, 6,409 at d = T = 13, 2*T*d*d + 2*T*h - d*d in
general) it returns an interval [lo, hi] that contains

  (a) the logit of the EXACT network: exact real arithmetic on the exact input (values 0, 1/2, 1) and on
      the exact weights (the fp16 values of the file, converted exactly to float64 by st_reader/model),
      with GELU defined with the real constants sqrt(2/pi) and 0.044715:
          g(x) = x/2 * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) ));
  (b) the logit that model.forward(net, x, "f64") computes (my copy in double precision), whatever
      order or fused multiply-add the BLAS library uses inside each sum.

TWO MODES (PLAN_SESION_3.md section 6, precision of 2026-11-19 on R4.3: "the enclosure must not rest on the
accuracy of numpy's tanh or exp"):
  * rigorous=<backend> (the verdict of R4.3 in session 3): (a) holds with NO assumption about numpy's tanh or
    exp.  At every interval end x of every GELU, tanh is enclosed by a correctly rounded library with directed
    rounding (rigorous_gelu_bounds): MPFR through gmpy2 (preferred: RoundDown at 53 bits with the exponent range
    and subnormals of IEEE double, gmpy2.ieee(64), gives the largest double <= tanh(y), so [RD, next double]
    contains tanh(y)), or, if gmpy2 cannot be loaded, mpmath's interval arithmetic (mpmath.iv at 128 bits; the
    fallback, slower).  exp is not used at all in this enclosure.  Every other operation is bounded with the
    unit roundoff.  The enclosure used is the hull of this rigorous one and the 1e-13 one below, so (b) keeps
    holding under the 1e-13 assumption: (b) is this module's own consistency check (my float64 logits must lie
    inside), not part of the verdict; a verdict that holds on the hull holds on the rigorous part inside it.
  * rigorous=None (the version that assumes the machine's library; in session 3 information only): numpy's
    float64 tanh and exp are ASSUMED within TANH_REL_BOUND = EXP_REL_BOUND = 1e-13 relative (plus 1e-300) of
    the true values at every argument used; no documented bound exists, the self-checks compare them with
    mpmath at about 21,000 and 8,000 sampled points.  lib_rel_bound replaces both constants by a LARGER value.
  The remaining facts about g used by both modes (the bracket of its minimum, a lower bound of the minimum, a
  bound of |g'| on the bracket) are properties of the exact function, checked with mpmath by the self-checks:
  round 3 (R1-R1r2-m3) PROVES them by mpmath interval arithmetic on a covering of [-2, 0] (g' < 0 on [-2, -0.80],
  g' > 0 on [-0.70, 0], g'' > 0 and |g'| <= 0.03 on [-0.80, -0.70], g >= -0.1705 on all of it), with the analytic
  arguments for x <= -2 and x >= 0 (test_the_shape_of_gelu_proven_by_interval_arithmetic).

R4.3 holds for a shot iff every decision interval lies strictly on one side of the threshold 0 (lo > 0 or
hi < 0) and that side is the double-precision decision (logit >= 0 -> 1).  The voxels read without
effect (encode.read_only_voxel_mask) are not required (plan section 1).

THE BOUNDS (derivations in reports/12_session3_implementation_notes.md, section "Programmer 1")
  u = 2^-53 (unit roundoff of IEEE double, round to nearest); gamma_n = n u / (1 - n u).
  Convolution of a layer with K = 27 * C_in products per output, bias b, input interval [m - r, m + r]
  (m centre, r >= 0 radius, elementwise; r = 0 at the first layer, whose input is exact):
      c   = fl( fl(W . m) + b )                       (model.conv3d_same, the same code as model.py)
      S_m = fl(|W| . |m|),  S_r = fl(|W| . r)        (two more products with |W|, done in one call)
      R   = [ S_r (1 + g1) + 2 g1 (S_m + |b|) ] * fac + 1e-290,   g1 = gamma_(K+1),
            fac = 1 + 4 gamma_(K+1) + 32 u (covers the division by 1 - gamma_K that turns the computed
            S_m, S_r into upper bounds of the exact sums, and the five roundings of this expression).
      Why: for ANY order of a K-term sum and any use of FMA, |fl(sum) - sum| <= gamma_K sum|terms|; the
      bias addition is one more rounding (gamma_(K+1) in all).  The exact output z* = W.a* + b with a* in
      the input box satisfies |z* - c| <= |W| r + g1 (|W||m| + |b|); model.py's own double value z_f
      (from its own a_f in the box) satisfies |z_f - c| <= (1 + g1)|W| r + 2 g1 (|W||m| + |b|).
      The interval [c - R, c + R] is then made outward with one np.nextafter on each end (a single
      rounding to nearest followed by one step outward always contains the real result).
  GELU on an interval [lo, hi] (gelu_enclosure): the tanh form g is decreasing on (-inf, x*] and
      increasing on [x*, +inf) with x* = -0.7522 (the minimum, g(x*) = -0.17004); the code only uses the
      bracket x* in [XB_LO, XB_HI] = [-0.80, -0.70] (g' < 0 at and left of -0.80, g' > 0 at and right of
      -0.70), a lower bound G_MIN_LOWER = -0.1705 of the minimum value, and a bound L_B = 0.03 of |g'| on
      the bracket; the three facts are checked with mpmath by the self-checks.  Then
        upper = max(g(lo), g(hi))                      (a valley-shaped function peaks at an end)
        lower = g(hi)  if hi <= XB_LO;   g(lo)  if lo >= XB_HI;   otherwise the minimum over the
                pieces [lo, XB_LO] (decreasing: g(XB_LO)), [max(lo, XB_LO), min(hi, XB_HI)] (at least
                max(G_MIN_LOWER, min(g(a), g(b)) - L_B (b - a))) and [XB_HI, hi] (increasing: g(XB_HI)).
      Every value g(v) is the float64 evaluation of model.gelu_tanh at a float point v, enclosed by +- E,
      E = gelu_error_bound(max(|lo|, |hi|) (at least 0.8 where [lo, hi] meets the bracket), min |x| over
      [lo, hi]) (below), which holds for every point used; subtracting/adding E once more makes the interval also contain model.py's float64 GELU of any
      float in [lo, hi]; a relative slack of 1e-14 covers the roundings of these few operations.
  Evaluation error of model.gelu_tanh(x) against the exact g(x), Xmin <= |x| <= Xmax (gelu_error_bound):
      the argument inner = kBeta * (x + kKappa * x^3) has relative error <= gamma_9 < 1.1e-15 (four
      roundings, two represented constants, three roundings of kBeta = fl(fl(sqrt2) fl(2/sqrtpi)) / 2;
      x and 0.044715 x^3 have the same sign, so nothing cancels); ARG_REL_BOUND = 1e-14 is used;
      np.tanh: NO documented bound is relied upon: TANH_REL_BOUND = 1e-13 relative (about 450 units in
      the last place) plus TANH_ABS_FLOOR = 1e-300, checked against mpmath in the self-checks (the
      measured error is printed);  the argument error reaches tanh either through its Lipschitz constant
      1 (ARG_REL_BOUND |y|) or, both |y| and |inner| being >= m (same sign), through
      |tanh a - tanh b| <= 1 - tanh m < 2 exp(-2m), m >= sqrt(2/pi)(Xmin + 0.044715 Xmin^3)(1 - 2e-14);
      np.exp is bounded like np.tanh (EXP_REL_BOUND = 1e-13, EXP_ABS_FLOOR = 1e-300, checked against
      mpmath); the smaller route is used (the second keeps E small where tanh is saturated, |x| >~ 10);
      1 + tanh: one rounding (<= 4u absolute);  (x/2) * (...): one rounding.
          E = [ Xmax/2 (min(ARG_REL_BOUND Y(Xmax), SAT(Xmin)) + TANH_REL_BOUND + TANH_ABS_FLOOR + 4u)
                + u Xmax (2 + ...) + 1e-300 ] (1 + 1e-10),     Y(X) >= sqrt(2/pi) (X + 0.044715 X^3).
      (exp appears only in this bound; the enclosed function uses tanh, as model.py and NVIDIA do.)
  The rigorous point bounds of g at a float x (rigorous_gelu_bounds; a = |x|, y = sqrt(2/pi)(x + 0.044715 x^3)
  has the sign of x):
      y_up = fl(BETA_UP (a + KAPPA_HI a^3)) (1 + 8u) + 1e-300 >= |y|,  y_lo = max(0, fl(BETA_LO (a + KAPPA_LO a^3))
      (1 - 8u) - 1e-300) <= |y|  (five roundings of non-negative terms; KAPPA_LO, KAPPA_HI the doubles next to
      the double nearest 0.044715; 1e-300 covers underflow); y_lo is cut at Y_SAT = 40 (tanh is increasing);
      [t_l, t_h] = the library's enclosure of tanh(y_lo); tanh|y| in [t_l, min(1, t_h + (y_up - y_lo))]
      (|tanh a - tanh b| <= |a - b|), negated for x < 0; then s = 1 + t and x/2 * s with one outward step
      and a relative slack of 4u plus 1e-300 for the roundings.  The library is called once per DISTINCT y_lo
      of a layer (numpy.unique; x and -x share it).
  Non-finite values anywhere (overflow): the certificate does not hold ("non-finite enclosure").

COST.  Per layer: the plain pass does one product with W; this pass does three (W.m, |W|.|m|, |W|.r),
i.e. about 3 times the plain pass, plus about 10 elementwise operations and 4 tanh evaluations per
activation.  From the measured 0.0376 s per shot of the plain double-precision pass of the Fast model at
d = T = 9 (Kaggle CPU): about 0.12-0.25 s per shot; Accurate at d = T = 13 (0.204 s plain): about
0.7-1.0 s per shot.  The input of a hit does not depend on p, so one certificate per hit serves both p.
  The rigorous mode adds one library call per distinct interval end (an ESTIMATE from operation counts, not
  a measurement): 2 ends per activation, 3 x 128 x 729 = 279,936 activations for the Fast model at d = T = 9
  (560k ends, 1,024k at d = 11, 1,687k at d = 13), 5 x 128 x 2,197 = 1,406k for the Accurate model at d = 13
  (2,812k ends); with gmpy2 about 1.5-3 microseconds per call from Python (MPFR's tanh at 53 bits about
  0.5-1.5, the rest Python overhead): about 1-2 s more per Fast shot at d = 9, 2-3 s at d = 11, 3-5 s at
  d = 13, 4-9 s per Accurate shot at d = 13 (fewer where ends repeat); with mpmath.iv about 100-200
  microseconds per call: about 1-2 minutes per Fast shot at d = 9 and 5-9 minutes per Accurate shot at
  d = 13.  The self-check test_run_time_on_release_shaped_random_networks prints the measured numbers.

INTERFACE (for the session driver)
    import certify_interval as ci
    ci.register("fast", net_fast)                     # net = model.load_net(path); done once
    holds, n_unc, ratio, det = ci.certify("fast", x, dec)
        x   : the network input of ONE shot, (4, T, d, d) or (1, 4, T, d, d) (encode.encode output)
        dec : the double-precision decisions of that shot, 0/1 of shape (4, T, d, d) (or (1, ...)),
              e.g. pipeline.threshold(model.forward(net, x[None], "f64"))[0]
        holds : bool, R4.3 for this shot;  n_unc : decision voxels whose interval meets 0;
        ratio : min over decision voxels of |centre| / radius (> 1 for every certified voxel);
        det   : dict of details (see certify()).
    ci.certify_dets("fast", dets, d, T, basis)        # the same from detection events (encodes, runs the
                                                      # f64 pass itself, also checks it lies inside)
    ci.certify("fast", x, dec, lib_rel_bound=1e-9)    # the same with 1e-9 assumed for np.tanh and np.exp
    backend, tried = ci.load_rigorous_backend()       # gmpy2 (MPFR), else mpmath.iv; tried = the failures
    ci.certify("fast", x, dec, rigorous=backend)      # R4.3 without any assumption about np.tanh / np.exp
  certify() also accepts a model.Net or an IntervalNet instead of a registered name.

Nothing from NVIDIA is imported.  numpy (plus encode/model of this folder); gmpy2 or mpmath for the rigorous
mode only (imported when a backend is loaded).
"""
from __future__ import annotations

import time

import numpy as np

import encode
import model

# ---- floating-point constants ----------------------------------------------------------------------------
U = 2.0 ** -53                          # unit roundoff of IEEE double (round to nearest)
ABS_FLOOR = 1e-290                      # added to every radius: covers underflow inside a sum (<= n 2^-1074)
SLACK_REL = 1e-14                       # outward slack of the GELU bound expressions (a few roundings)
SLACK_ABS = 1e-300

# ---- GELU (tanh form) facts; checked with mpmath by tests/test_certify_interval.py --------------------------
GELU_XB_LO = -0.80                      # g' < 0 on (-inf, GELU_XB_LO]
GELU_XB_HI = -0.70                      # g' > 0 on [GELU_XB_HI, +inf); so the minimum x* lies in between
GELU_MIN_LOWER = -0.1705                # <= min_x g(x) (about -0.17004 at x* about -0.7522)
GELU_LIP_BRACKET = 0.03                 # >= max |g'| on [GELU_XB_LO, GELU_XB_HI] (about 0.024)
_BRACKET_ABS = 0.8                      # >= max(|GELU_XB_LO|, |GELU_XB_HI|)
BETA_UP = 0.79788456080287              # >= sqrt(2/pi) = 0.797884560802865...
KAPPA_UP = 0.044715000001               # >= 0.044715
BETA_LO = 0.79788456080286              # <= sqrt(2/pi)
KAPPA_LO = 0.044714999999               # <= 0.044715
ARG_REL_BOUND = 1e-14                   # >= relative error of model.gelu_tanh's argument (gamma_9 < 1.1e-15)
TANH_REL_BOUND = 1e-13                  # generous relative bound of np.tanh in float64 (no documented bound used)
TANH_ABS_FLOOR = 1e-300                 # absolute floor of the same (subnormal results)
EXP_REL_BOUND = 1e-13                   # generous relative bound of np.exp in float64 (no documented bound used)
EXP_ABS_FLOOR = 1e-300                  # absolute floor of the same (underflow)
GELU_ABS_FLOOR = 1e-300                 # absolute floor of the GELU evaluation (halving of a subnormal x)

# ---- the rigorous mode (PLAN_SESION_3.md section 6, precision of 2026-11-19 on R4.3) -------------------------
KAPPA_F = 0.044715                      # the double nearest to 0.044715 (Python's float() rounds correctly)
KAPPA_LO_R = float(np.nextafter(KAPPA_F, -np.inf))   # the doubles next to it: KAPPA_LO_R < 0.044715 < KAPPA_HI_R
KAPPA_HI_R = float(np.nextafter(KAPPA_F, np.inf))
Y_ABS = 1e-300                          # absolute slack of the bounds of the tanh argument (underflow)
Y_SAT = 40.0                            # tanh(y) > 1 - 2^-53 for y >= 40 (1 - tanh 40 < 3.6e-35): cut there
TINY_TANH = 2.0 ** -26                  # mpmath fallback: y - y^3/3 <= tanh y <= y (y >= 0) used below this
RIGOROUS_PREFERENCE = ("gmpy2", "mpmath_iv")
MPMATH_IV_PREC = 128                    # bits of mpmath's interval arithmetic in the fallback
LIB_CHUNK = 8192                        # library calls between two calls of interrupt()

MAX_LISTED = 50                         # uncertain / contradicting voxels listed in the details


def gamma(n):
    """An upper bound (as a float) of gamma_n = n u / (1 - n u), u = 2^-53."""
    n = int(n)
    if n < 0:
        raise ValueError("gamma: n must be >= 0")
    nu = n * U                                    # exact: n < 2^53 and U is a power of two
    if not (nu < 0.5):
        raise ValueError("gamma: n u must be < 1/2")
    g = nu / (1.0 - nu)                           # two roundings, relative error < 2u
    return float(np.nextafter(g * (1.0 + 4.0 * U), np.inf))


# ----------------------------------------------------------------------------
# GELU: float64 evaluation, its error bound, and the enclosure on intervals
# ----------------------------------------------------------------------------

def gelu_f64(x):
    """The double-precision GELU of my copy (model.gelu_tanh), on a float64 array."""
    return model.gelu_tanh(np.asarray(x, dtype=np.float64))


def library_bounds(lib_rel_bound=None):
    """(tanh relative bound, exp relative bound) assumed for numpy's float64 tanh and exp: the module constants,
    or lib_rel_bound for both.  Only a LARGER (more conservative) finite value is accepted (round 2, R1-M2)."""
    if lib_rel_bound is None:
        return TANH_REL_BOUND, EXP_REL_BOUND
    v = float(lib_rel_bound)
    if not (np.isfinite(v) and v >= max(TANH_REL_BOUND, EXP_REL_BOUND) and v <= 1e-3):
        raise ValueError("lib_rel_bound must be finite, at least %g (the module's bounds) and at most 1e-3; got %r"
                         % (max(TANH_REL_BOUND, EXP_REL_BOUND), lib_rel_bound))
    return v, v


def gelu_error_bound(xabs_max, xabs_min=None, lib_rel_bound=None):
    """E >= |model.gelu_tanh(x) - g(x)| for every float64 x with |x| <= xabs_max and, when xabs_min is given,
    |x| >= xabs_min (pass 0 when the points may have either sign); g the exact tanh-form GELU (real constants).
    Non-decreasing in xabs_max, non-increasing in xabs_min.  Arrays (broadcast).
    The argument error |inner - y| <= ARG_REL_BOUND |y| reaches tanh through its Lipschitz constant 1, or, when
    |y| and |inner| are both >= m (same sign), through |tanh(a) - tanh(b)| <= 1 - tanh(m) < 2 exp(-2m): the
    smaller of the two is used (the second keeps E small where tanh is saturated).
    lib_rel_bound: None (TANH_REL_BOUND, EXP_REL_BOUND) or a larger relative bound of np.tanh and np.exp."""
    tanh_rel, exp_rel = library_bounds(lib_rel_bound)
    X = np.asarray(xabs_max, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        y_up = BETA_UP * (X + KAPPA_UP * X * X * X) * (1.0 + 1e-12)           # >= |y|, |inner|
        arg = ARG_REL_BOUND * y_up                                            # Lipschitz route
        if xabs_min is not None:
            Xm = np.asarray(xabs_min, dtype=np.float64)
            y_lo = BETA_LO * (Xm + KAPPA_LO * Xm * Xm * Xm) * (1.0 - 1e-12)   # <= |y|
            m_lo = y_lo * (1.0 - 2.0 * ARG_REL_BOUND)                        # <= min(|y|, |inner|)
            sat = 2.0 * (np.exp(-2.0 * m_lo) * (1.0 + 2.0 * exp_rel) + EXP_ABS_FLOOR) * (1.0 + 1e-12)
            arg = np.minimum(arg, sat)                                        # saturation route
        t_err = arg + tanh_rel + TANH_ABS_FLOOR                               # >= |fl(tanh(inner)) - tanh(y)|
        o_err = t_err + 4.0 * U                                               # >= |fl(1 + t_f) - (1 + tanh y)|
        E = 0.5 * X * o_err + U * X * (2.0 + o_err) + GELU_ABS_FLOOR
    return E * (1.0 + 1e-10)


# ----------------------------------------------------------------------------
# the rigorous mode: tanh by a correctly rounded library with directed rounding
# ----------------------------------------------------------------------------

def _next_up(v):
    return np.nextafter(np.asarray(v, dtype=np.float64), np.inf)


class _Gmpy2Backend(object):
    """MPFR through gmpy2.  The context gmpy2.ieee(64) has 53 bits, the exponent range of IEEE double and
    subnormals; with RoundDown, tanh(mpfr(v)) is the largest double <= tanh(v) (MPFR rounds correctly in every
    mode), so [RD, next double] contains tanh(v) (one call per argument)."""
    name = "gmpy2"
    fallback = False
    exact_rounding = True

    def __init__(self):
        import gmpy2
        self._g = gmpy2
        self.version = str(getattr(gmpy2, "__version__", None) or gmpy2.version())
        self.mpfr_version = str(gmpy2.mpfr_version())
        self._ctx = {}
        for direction, mode in (("down", gmpy2.RoundDown), ("up", gmpy2.RoundUp)):
            ctx = gmpy2.ieee(64)
            ctx.round = mode
            if int(ctx.precision) != 53 or not bool(ctx.subnormalize) or int(ctx.emin) != -1073 or int(ctx.emax) != 1024:
                raise RuntimeError("gmpy2.ieee(64) is not the IEEE double context (precision %r, emin %r, emax %r, "
                                   "subnormalize %r)" % (ctx.precision, ctx.emin, ctx.emax, ctx.subnormalize))
            self._ctx[direction] = ctx
        self.calls = 0
        self.selftest = None

    def tanh_round(self, vals, direction, interrupt=None):
        """tanh of every float of vals rounded down ('down') or up ('up') to a double."""
        g = self._g
        lst = np.asarray(vals, dtype=np.float64).reshape(-1).tolist()
        out = []
        old = g.get_context()
        g.set_context(self._ctx[direction])
        try:
            mpfr, tanh = g.mpfr, g.tanh
            for s in range(0, len(lst), LIB_CHUNK):
                out.extend([float(tanh(mpfr(v))) for v in lst[s:s + LIB_CHUNK]])
                if interrupt is not None:
                    interrupt()
        finally:
            g.set_context(old)
        self.calls += len(lst)
        return np.array(out, dtype=np.float64)

    def tanh_enclosure(self, vals, interrupt=None):
        """(lo, hi) with lo <= tanh(v) <= hi for every float v of vals: RD and the next double above it."""
        lo = self.tanh_round(vals, "down", interrupt)
        return lo, _next_up(lo)


class _MpmathIvBackend(object):
    """The fallback: mpmath's interval arithmetic (mpmath.iv, MPMATH_IV_PREC bits, outward rounding of every
    operation).  For 0 < v <= TINY_TANH: v - v^3/3 <= tanh v <= v (f(v) = tanh v - v + v^3/3 has f(0) = 0 and
    f' = v^2 - tanh^2 v >= 0); else tanh v = 1 - 2 / (exp(2v) + 1) (v occurs once: no widening by dependency);
    v >= Y_SAT: [the lower end at Y_SAT, 1].  The interval ends are turned into doubles in the safe direction by
    an exact comparison (mpmath.libmp.mpf_cmp) and one step outward when needed.  Odd: tanh(-v) = -tanh(v)."""
    name = "mpmath_iv"
    fallback = True
    exact_rounding = False

    def __init__(self):
        import mpmath
        from mpmath import libmp
        self._mp = mpmath
        self._iv = mpmath.iv
        self._lm = libmp
        self.version = str(mpmath.__version__)
        self.mpfr_version = None
        self.calls = 0
        self.selftest = None

    def _down(self, raw):
        lm = self._lm
        f = float(lm.to_float(raw))
        while lm.mpf_cmp(lm.from_float(f), raw) > 0:
            f = float(np.nextafter(f, -np.inf))
        return f

    def _up(self, raw):
        lm = self._lm
        f = float(lm.to_float(raw))
        while lm.mpf_cmp(lm.from_float(f), raw) < 0:
            f = float(np.nextafter(f, np.inf))
        return f

    def _one_nonneg(self, v):
        iv = self._iv
        if v == 0.0:
            return 0.0, 0.0
        sat = v >= Y_SAT
        X = iv.mpf(Y_SAT if sat else v)
        if not sat and v <= TINY_TANH:
            P = X - X * X * X / 3
            return self._down(P._mpi_[0]), float(v)
        Tv = 1 - 2 / (iv.exp(2 * X) + 1)
        a, b = Tv._mpi_
        return self._down(a), (1.0 if sat else min(1.0, self._up(b)))

    def tanh_enclosure(self, vals, interrupt=None):
        lst = np.asarray(vals, dtype=np.float64).reshape(-1).tolist()
        lo = np.empty(len(lst), dtype=np.float64)
        hi = np.empty(len(lst), dtype=np.float64)
        old = self._iv.prec
        self._iv.prec = MPMATH_IV_PREC
        try:
            for i, v in enumerate(lst):
                if v >= 0.0:
                    lo[i], hi[i] = self._one_nonneg(v)
                else:
                    a, b = self._one_nonneg(-v)
                    lo[i], hi[i] = -b, -a
                if interrupt is not None and (i % LIB_CHUNK) == LIB_CHUNK - 1:
                    interrupt()
        finally:
            self._iv.prec = old
        self.calls += len(lst)
        if interrupt is not None and lst:
            interrupt()               # round 3: also after the last batch (as the MPFR backend does)
        return lo, hi

    def tanh_round(self, vals, direction, interrupt=None):
        lo, hi = self.tanh_enclosure(vals, interrupt)
        return lo if direction == "down" else hi


_BACKEND_CLASSES = {"gmpy2": _Gmpy2Backend, "mpmath_iv": _MpmathIvBackend}
_BACKENDS = {}
# arguments of the check made when a backend is loaded (adversarial: 0, subnormals, the switch of the fallback,
# the argument at the minimum of GELU, tanh near its saturation, Y_SAT and beyond; rigorous_gelu_bounds only
# ever passes arguments in [0, Y_SAT])
_SELFTEST_ARGS = (0.0, 5e-324, 1e-310, 2.2250738585072014e-308, 1e-17, 2.0 ** -26, float(np.nextafter(2.0 ** -26, 1.0)),
                  0.5, 0.6566, 0.75, 1.0, 3.0, 18.5, 19.06, 20.0, 36.0, 40.0, 1e3)


def _backend_selftest(b):
    """Compare the backend with mpmath at 60 digits on _SELFTEST_ARGS (and their negatives): lo <= tanh <= hi,
    lo <= hi, and for gmpy2 lo = the largest double <= tanh, RU = the smallest double >= tanh.  Raises
    RuntimeError on a failure (the backend is then not used)."""
    from mpmath import mp
    vals = np.array(list(_SELFTEST_ARGS) + [-v for v in _SELFTEST_ARGS if v != 0.0], dtype=np.float64)
    lo, hi = b.tanh_enclosure(vals)
    worst = 0
    # 2026-11-19, after the first Kaggle run (coordinator): the reference at 3600 bits, not 60 digits. At 60 digits
    # mpmath cannot resolve tanh(v) < v for tiny v (v^2/3 is about 2^-2148 relative at v = 2^-1074) and refused a
    # correct gmpy2 ("0.0 is not the largest double <= tanh(5e-324)"); 3600 bits also resolve 1 - |tanh v| at |v| <= 200
    with mp.workprec(3600):
        for v, a, c in zip(vals.tolist(), lo.tolist(), hi.tolist()):
            t = mp.tanh(mp.mpf(v))
            if not (a <= c and mp.mpf(a) <= t <= mp.mpf(c)):
                raise RuntimeError("backend %s: [%r, %r] does not contain tanh(%r) = %s" % (b.name, a, c, v, mp.nstr(t, 20)))
            # the strict checks need tanh v resolved from v and from 1: at 3600 bits that holds for every argument
            # here with |v| <= Y_SAT (beyond Y_SAT the enclosure is [the value at Y_SAT, 1], checked by containment)
            if b.exact_rounding and abs(v) <= Y_SAT and not (mp.mpf(a) <= t < mp.mpf(float(np.nextafter(a, np.inf)))):
                raise RuntimeError("backend %s: %r is not the largest double <= tanh(%r)" % (b.name, a, v))
            worst = max(worst, int(round(abs(c - a) / max(float(np.spacing(abs(a))), 5e-324))))
        if b.exact_rounding:
            up = b.tanh_round(vals, "up")
            for v, u in zip(vals.tolist(), up.tolist()):
                t = mp.tanh(mp.mpf(v))
                if not (mp.mpf(u) >= t):
                    raise RuntimeError("backend %s: %r is below tanh(%r)" % (b.name, u, v))
                if abs(v) <= Y_SAT and not (mp.mpf(float(np.nextafter(u, -np.inf))) < t):
                    raise RuntimeError("backend %s: %r is not the smallest double >= tanh(%r)" % (b.name, u, v))
    return {"arguments": int(vals.size), "ok": True, "widest_enclosure_in_ulps": worst}


def rigorous_backend(name):
    """The named backend ('gmpy2' or 'mpmath_iv'), loaded and checked once (RuntimeError / ImportError when it
    cannot be used)."""
    name = str(name)
    if name not in _BACKENDS:
        if name not in _BACKEND_CLASSES:
            raise ValueError("unknown rigorous backend %r (one of %r)" % (name, sorted(_BACKEND_CLASSES)))
        b = _BACKEND_CLASSES[name]()
        b.selftest = _backend_selftest(b)
        _BACKENDS[name] = b
    return _BACKENDS[name]


def load_rigorous_backend(prefer=RIGOROUS_PREFERENCE):
    """(backend, failures): the first backend of prefer that loads and passes its check; failures lists the
    ones before it that did not (name and error).  RuntimeError when none can be used."""
    failures = []
    for name in prefer:
        try:
            return rigorous_backend(name), failures
        except Exception as exc:
            failures.append({"backend": name, "error": "%s: %s" % (type(exc).__name__, str(exc)[:500])})
    raise RuntimeError("no rigorous library for tanh could be used: %r" % (failures,))


def backend_info(b):
    if b is None:
        return None
    return {"name": b.name, "version": b.version, "mpfr_version": b.mpfr_version, "fallback": bool(b.fallback),
            "exact_rounding": bool(b.exact_rounding), "selftest": b.selftest, "library_calls_so_far": int(b.calls)}


def _resolve_backend(rigorous):
    if rigorous is None or hasattr(rigorous, "tanh_enclosure"):
        return rigorous
    return rigorous_backend(rigorous)


def rigorous_gelu_bounds(x, backend, interrupt=None):
    """(gL, gU, stats): float64 arrays with gL <= g(x) <= gU for every float x of the 1-D array x (g exact,
    real constants), with tanh enclosed by the backend (module docstring, "The rigorous point bounds").  The
    library is called once per distinct value of the lower bound of |y|."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.isfinite(x).all():
        raise FloatingPointError("rigorous_gelu_bounds: non-finite point")
    a = np.abs(x)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        a3 = a * a * a
        y_up = (BETA_UP * (a + KAPPA_HI_R * a3)) * (1.0 + 8.0 * U) + Y_ABS
        y_lo = (BETA_LO * (a + KAPPA_LO_R * a3)) * (1.0 - 8.0 * U) - Y_ABS
    y_lo = np.minimum(np.maximum(np.where(np.isnan(y_lo), Y_SAT, y_lo), 0.0), Y_SAT)
    y_up = np.where(np.isnan(y_up), np.inf, y_up)
    uniq, inv = np.unique(y_lo, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    t0 = time.time()
    t_l_u, t_h_u = backend.tanh_enclosure(uniq, interrupt)
    lib_s = time.time() - t0
    t_l, t_h = t_l_u[inv], t_h_u[inv]
    with np.errstate(over="ignore", invalid="ignore"):
        gap = _next_up((y_up - y_lo) * (1.0 + 2.0 * U))                  # >= y_up - y_lo (inf if y_up is inf)
        t_hi = np.minimum(1.0, _next_up(t_h + gap))                       # >= tanh|y|
    t_lo = np.maximum(t_l, 0.0)                                           # <= tanh|y| (tanh y_lo >= 0)
    pos = x >= 0.0
    s_lo = np.maximum(np.nextafter(1.0 + np.where(pos, t_lo, -t_hi), -np.inf), 0.0)    # <= 1 + tanh y
    s_hi = np.minimum(_next_up(1.0 + np.where(pos, t_hi, -t_lo)), 2.0)                  # >= 1 + tanh y
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p_lo = np.where(pos, x * s_lo, x * s_hi) * 0.5
        p_hi = np.where(pos, x * s_hi, x * s_lo) * 0.5
        gL = np.nextafter(p_lo - (4.0 * U * np.abs(p_lo) + SLACK_ABS), -np.inf)
        gU = _next_up(p_hi + (4.0 * U * np.abs(p_hi) + SLACK_ABS))
    if not (np.isfinite(gL).all() and np.isfinite(gU).all()):
        raise FloatingPointError("rigorous_gelu_bounds: non-finite bound")
    return gL, gU, {"points": int(x.size), "library_arguments": int(uniq.size), "library_seconds": lib_s}


def _bracket_bounds(backend):
    """Rigorous lower bounds of g at GELU_XB_LO and GELU_XB_HI (computed once per backend)."""
    cached = getattr(backend, "_bracket_lower", None)
    if cached is None:
        gL, _gU, _st = rigorous_gelu_bounds(np.array([GELU_XB_LO, GELU_XB_HI]), backend)
        cached = (float(gL[0]), float(gL[1]))
        backend._bracket_lower = cached
    return cached


def rigorous_enclosure(lo, hi, backend, interrupt=None):
    """(glo, ghi, stats): glo <= g(x) <= ghi for every REAL x in [lo, hi] (g exact), from rigorous point bounds
    only (no numpy tanh or exp).  Same shape logic as gelu_enclosure: g peaks at an end of an interval; its
    minimum is g(hi) on the decreasing side, g(lo) on the increasing side, and on the rows that meet the bracket
    the minimum over the pieces left of, on, and right of the bracket."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    shape = lo.shape
    lf, hf = lo.reshape(-1), hi.reshape(-1)
    n = lf.size
    gL, gU, stats = rigorous_gelu_bounds(np.concatenate([lf, hf]), backend, interrupt)
    gL_lo, gL_hi, gU_lo, gU_hi = gL[:n], gL[n:], gU[:n], gU[n:]
    up = np.maximum(gU_lo, gU_hi)
    dec = hf <= GELU_XB_LO
    inc = lf >= GELU_XB_HI
    mid = ~(dec | inc)
    low = np.where(dec, gL_hi, gL_lo)
    if mid.any():
        c_lo, c_hi = _bracket_bounds(backend)
        lo_m, hi_m = lf[mid], hf[mid]
        a = np.maximum(lo_m, GELU_XB_LO)
        b = np.minimum(hi_m, GELU_XB_HI)
        g_a = np.where(lo_m >= GELU_XB_LO, gL_lo[mid], c_lo)
        g_b = np.where(hi_m <= GELU_XB_HI, gL_hi[mid], c_hi)
        lip = _next_up(GELU_LIP_BRACKET * _next_up((b - a) * (1.0 + 2.0 * U)) * (1.0 + 2.0 * U))
        cand = np.maximum(GELU_MIN_LOWER, np.nextafter(np.minimum(g_a, g_b) - lip, -np.inf))
        cand = np.where(lo_m < GELU_XB_LO, np.minimum(cand, c_lo), cand)
        cand = np.where(hi_m > GELU_XB_HI, np.minimum(cand, c_hi), cand)
        low[mid] = cand
    low = np.nextafter(low, -np.inf)
    up = _next_up(up)
    stats["n_bracket"] = int(mid.sum())
    return low.reshape(shape), up.reshape(shape), stats


# float values of g at the two ends of the bracket (each enclosed by +- E(0.8) where used)
_G_XB_LO_F = float(gelu_f64(np.array([GELU_XB_LO]))[0])
_G_XB_HI_F = float(gelu_f64(np.array([GELU_XB_HI]))[0])


def gelu_enclosure(lo, hi, lib_rel_bound=None, rigorous=None, interrupt=None):
    """(glo, ghi, info): float64 arrays with glo <= g(x) <= ghi for every REAL x in [lo, hi] (g exact) and
    glo <= model.gelu_tanh(x) <= ghi for every float64 x in [lo, hi].  lo <= hi elementwise, finite.
    lib_rel_bound: see gelu_error_bound (None = the module's bounds of np.tanh and np.exp).
    rigorous: None, or a backend (or its name): then the result is the hull of this enclosure and
    rigorous_enclosure(lo, hi, backend), so the first property holds without any assumption about np.tanh or
    np.exp (the second, about my float64 GELU, still rests on the 1e-13 bounds).  interrupt: called between
    batches of library calls (it may raise to stop)."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if lo.shape != hi.shape:
        raise ValueError("gelu_enclosure: lo and hi must have the same shape")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise FloatingPointError("gelu_enclosure: non-finite interval end")
    if (lo > hi).any():
        raise ValueError("gelu_enclosure: an interval has lo > hi")
    dec = hi <= GELU_XB_LO                       # wholly on the decreasing side
    inc = lo >= GELU_XB_HI                       # wholly on the increasing side
    mid = ~(dec | inc)                           # meets the bracket
    # one bound E for every point the enclosure evaluates or covers: lo, hi, every float of [lo, hi] and, for the
    # rows that meet the bracket, the bracket ends (used only when they lie inside [lo, hi]; |end| <= 0.8)
    xm = np.maximum(np.abs(lo), np.abs(hi))
    xm = np.where(mid, np.maximum(xm, _BRACKET_ABS), xm)
    xmin = np.where((lo <= 0.0) & (hi >= 0.0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    E = gelu_error_bound(xm, xmin, lib_rel_bound=lib_rel_bound)
    g_lo = gelu_f64(lo)
    g_hi = gelu_f64(hi)
    up = np.maximum(g_lo, g_hi) + 2.0 * E
    low = np.where(dec, g_hi, g_lo) - 2.0 * E    # right for the rows of dec and inc; mid rows replaced below
    n_mid = int(mid.sum())
    if n_mid:
        lo_m = lo[mid]
        hi_m = hi[mid]
        E_m = E[mid]
        a = np.maximum(lo_m, GELU_XB_LO)
        b = np.minimum(hi_m, GELU_XB_HI)
        ga = gelu_f64(a)
        gb = gelu_f64(b)
        width = np.nextafter(b - a, np.inf)
        cand = np.maximum(GELU_MIN_LOWER, np.minimum(ga, gb) - E_m - GELU_LIP_BRACKET * width)
        left = lo_m < GELU_XB_LO
        cand = np.where(left, np.minimum(cand, _G_XB_LO_F - E_m), cand)
        right = hi_m > GELU_XB_HI
        cand = np.where(right, np.minimum(cand, _G_XB_HI_F - E_m), cand)
        low[mid] = cand - E_m
    low = low - (SLACK_REL * np.abs(low) + SLACK_ABS)
    up = up + (SLACK_REL * np.abs(up) + SLACK_ABS)
    if not (np.isfinite(low).all() and np.isfinite(up).all()):
        raise FloatingPointError("gelu_enclosure: non-finite bound")
    info = {"n_bracket": n_mid, "max_eval_error_bound": float(E.max()) if E.size else 0.0}
    backend = _resolve_backend(rigorous)
    if backend is None:
        return low, up, info
    r_low, r_up, rst = rigorous_enclosure(lo, hi, backend, interrupt)
    info.update({"rigorous_backend": backend.name, "rigorous_points": rst["points"],
                 "rigorous_library_arguments": rst["library_arguments"], "rigorous_library_seconds": rst["library_seconds"],
                 # information: both are outer bounds, so this does not show an error of either
                 "rigorous_enclosure_not_inside_the_1e13_one": int(((r_low < low) | (r_up > up)).sum())})
    return np.minimum(low, r_low), np.maximum(up, r_up), info


# ----------------------------------------------------------------------------
# the network in interval arithmetic
# ----------------------------------------------------------------------------

class _ILayer(object):
    def __init__(self, layer):
        wmat, bias = layer.matrix("f64")            # the exact weights as float64 (no rounding for f64)
        self.name = layer.name
        self.wmat = wmat
        self.absw = np.ascontiguousarray(np.abs(wmat))
        self.bias = bias
        self.absb = np.abs(bias)
        self.K = int(wmat.shape[0])                 # 27 * C_in products per output
        self.in_ch = int(layer.in_ch)
        self.out_ch = int(layer.out_ch)
        self.g_dot = gamma(self.K)
        self.g1 = gamma(self.K + 1)                 # the bias is one more term (one more rounding)
        self.fac = float(np.nextafter(1.0 + 4.0 * self.g1 + 32.0 * U, np.inf))


class IntervalNet(object):
    """The layers of a model.Net prepared for the interval pass (|W|, the gammas)."""

    def __init__(self, net, name=None):
        if not isinstance(net, model.Net):
            raise TypeError("IntervalNet expects a model.Net")
        self.net = net
        self.name = name
        self.layers = [_ILayer(l) for l in net.layers]
        self.in_channels = net.in_channels
        self.out_channels = net.out_channels
        self.sha256 = net.sha256
        self.receptive_field = net.receptive_field
        self.weights_are_fp16_values = bool(net.is_fp16_exact())


_REGISTRY = {}


def register(name, net):
    """Prepare net (a model.Net) for certify() under the given name ("fast", "accurate", ...)."""
    inet = IntervalNet(net, name=str(name))
    _REGISTRY[str(name)] = inet
    return inet


def _resolve(m):
    if isinstance(m, IntervalNet):
        return m
    if isinstance(m, model.Net):
        cached = getattr(m, "_certify_interval_cache", None)
        if cached is None:
            cached = IntervalNet(m)
            m._certify_interval_cache = cached
        return cached
    key = str(m)
    if key not in _REGISTRY:
        raise KeyError("no network registered under %r (call certify_interval.register(name, net) first); "
                       "registered: %r" % (key, sorted(_REGISTRY)))
    return _REGISTRY[key]


def _to_channels_last(x):
    """(4, T, H, W) or (1, 4, T, H, W) -> contiguous float64 (1, T, H, W, 4)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 4:
        a = a[None]
    if a.ndim != 5 or a.shape[0] != 1:
        raise ValueError("expected one shot of shape (C, T, H, W) or (1, C, T, H, W), got %r" % (np.shape(x),))
    return np.ascontiguousarray(np.transpose(a, (0, 2, 3, 4, 1)))


def interval_forward(m, x, x_radius=None, lib_rel_bound=None, rigorous=None, interrupt=None):
    """The interval pass of one shot.  x: (C_in, T, H, W) or (1, C_in, T, H, W), the exact input (its float64
    values are taken as exact reals); x_radius: None (exact input) or a non-negative array broadcastable to
    x, an input box [x - x_radius, x + x_radius] (used by the self-checks); lib_rel_bound: None (the module's
    bounds of np.tanh and np.exp) or a larger relative bound for both (gelu_error_bound); rigorous: None or a
    backend (or its name) for the rigorous mode (gelu_enclosure); interrupt: see gelu_enclosure.
    Returns a dict: centre, radius, lo, hi (each (C_out, T, H, W) float64; [lo, hi] contains the exact
    logit and model.py's double-precision logit), finite (bool), layers (per-layer statistics)."""
    library_bounds(lib_rel_bound)                 # refuses a bound below the module's before any work
    rigorous = _resolve_backend(rigorous)
    inet = _resolve(m)
    mc = _to_channels_last(x)
    if mc.shape[-1] != inet.in_channels:
        raise ValueError("the input has %d channels, the network takes %d" % (mc.shape[-1], inet.in_channels))
    if not np.isfinite(mc).all():
        raise ValueError("the input has non-finite values")
    r = None
    if x_radius is not None:
        xr = np.broadcast_to(np.asarray(x_radius, dtype=np.float64), np.asarray(x).shape)
        r = _to_channels_last(xr)
        if not (np.isfinite(r).all() and (r >= 0).all()):
            raise ValueError("x_radius must be finite and >= 0")
    stats = []
    last = len(inet.layers) - 1
    out = {"finite": True, "layers": stats}
    c = R = None
    for li, L in enumerate(inet.layers):
        c = model.conv3d_same(mc, L.wmat, L.bias)
        if r is None:
            S_m = model.conv3d_same(np.abs(mc), L.absw, None)
            S_r = 0.0
        else:
            SS = model.conv3d_same(np.concatenate([np.abs(mc), r], axis=0), L.absw, None)
            S_m = SS[0:1]
            S_r = SS[1:2]
        with np.errstate(over="ignore", invalid="ignore"):
            R = (S_r * (1.0 + L.g1) + (2.0 * L.g1) * (S_m + L.absb)) * L.fac + ABS_FLOOR
        st = {"layer": L.name, "terms_per_sum": L.K + 1, "gamma": L.g1,
              "max_abs_centre": float(np.abs(c).max()) if c.size else 0.0,
              "max_radius": float(R.max()) if R.size else 0.0}
        if not (np.isfinite(c).all() and np.isfinite(R).all()):
            st["finite"] = False
            stats.append(st)
            out["finite"] = False
            break
        if li < last:
            lo = np.nextafter(c - R, -np.inf)
            hi = np.nextafter(c + R, np.inf)
            try:
                glo, ghi, ginfo = gelu_enclosure(lo, hi, lib_rel_bound=lib_rel_bound, rigorous=rigorous,
                                                 interrupt=interrupt)
            except FloatingPointError:
                st["finite"] = False
                stats.append(st)
                out["finite"] = False
                break
            mc = 0.5 * (glo + ghi)
            r = np.nextafter(np.maximum(ghi - mc, mc - glo), np.inf)
            st["gelu_intervals_meeting_the_bracket"] = ginfo["n_bracket"]
            st["gelu_max_eval_error_bound"] = ginfo["max_eval_error_bound"]
            for key in ("rigorous_points", "rigorous_library_arguments", "rigorous_library_seconds",
                        "rigorous_enclosure_not_inside_the_1e13_one"):
                if key in ginfo:
                    st[key] = ginfo[key]
            st["max_activation_radius"] = float(r.max()) if r.size else 0.0
        stats.append(st)
    if out["finite"]:
        lo = np.nextafter(c - R, -np.inf)
        hi = np.nextafter(c + R, np.inf)
        back = (0, 4, 1, 2, 3)
        out["centre"] = np.ascontiguousarray(np.transpose(c, back))[0]
        out["radius"] = np.ascontiguousarray(np.transpose(R, back))[0]
        out["lo"] = np.ascontiguousarray(np.transpose(lo, back))[0]
        out["hi"] = np.ascontiguousarray(np.transpose(hi, back))[0]
    return out


# ----------------------------------------------------------------------------
# R4.3 for one shot
# ----------------------------------------------------------------------------

def infer_basis(x, d, T):
    """'X' or 'Z' from the presence channels 2 and 3 of an encode.encode input (they differ between the two
    memories at rounds 0 and T-1).  Also checks that channels 0 and 1 hold only 0 and 1."""
    x = np.asarray(x, dtype=np.float64)
    h = (d * d - 1) // 2
    found = None
    for b in ("X", "Z"):
        ref = encode.encode(np.zeros((1, 2 * T * h), dtype=np.uint8), d, T, b)[0].astype(np.float64)
        if np.array_equal(x[2:4], ref[2:4]):
            found = b
            break
    if found is None:
        raise ValueError("channels 2 and 3 are not the presence channels of encode.encode for basis X or Z")
    if not np.isin(x[0:2], (0.0, 1.0)).all():
        raise ValueError("the syndrome channels 0 and 1 must hold only 0 and 1")
    return found


def _voxel_list(mask, lo, hi, centre, radius, dec, limit):
    idx = np.argwhere(mask)
    out = []
    for (c, t, i, j) in idx[:int(limit)]:
        out.append({"channel": int(c), "round": int(t), "row": int(i), "col": int(j),
                    "lo": float(lo[c, t, i, j]), "hi": float(hi[c, t, i, j]),
                    "centre": float(centre[c, t, i, j]), "radius": float(radius[c, t, i, j]),
                    "decision_f64": int(dec[c, t, i, j])})
    return out


def certify(model_name, input_volume, decisions_fp64, basis=None, logits_fp64=None, max_listed=MAX_LISTED,
            lib_rel_bound=None, rigorous=None, interrupt=None):
    """R4.3 for one shot.  model_name: a name given to register(), or a model.Net / IntervalNet.
    input_volume: (4, T, d, d) or (1, 4, T, d, d), the network input (encode.encode).  decisions_fp64: the
    double-precision decisions, 0/1, same voxel shape.  basis: optional, must agree with the one read from
    the presence channels.  logits_fp64: optional, the double-precision logits; then the details say
    whether they all lie inside the intervals (they must: a False is a defect of this module, or of the
    1e-13 bounds of np.tanh and np.exp that this consistency check uses).
    lib_rel_bound: None (the module's assumed bounds of np.tanh and np.exp, 1e-13 relative) or a LARGER
    relative bound for both (information: how much the verdict depends on that assumption).
    rigorous: None (the verdict assumes those bounds) or a backend / its name ('gmpy2', 'mpmath_iv'): the
    verdict then rests on no assumption about np.tanh or np.exp (module docstring, TWO MODES).  interrupt: a
    callable called between batches of library calls (it may raise, e.g. at a time limit).

    Returns (holds, n_uncertain, min_margin_over_radius, details):
      holds                  every decision interval strictly on one side of 0, the side of the f64 decision
      n_uncertain            decision voxels whose interval contains 0
      min_margin_over_radius min over the decision voxels of |centre| / radius (> 1 iff certified)
      details                dict: basis, d, T, model, weights_sha256, n_decision_voxels, n_certified_positive,
                             n_certified_negative, n_uncertain, n_contradicting (certified on the side
                             opposite to the f64 decision), min_abs_centre, max_radius, min_gap (min of
                             |centre| - radius), uncertain_voxels / contradicting_voxels (first max_listed),
                             f64_logits_inside (None / True / False), n_f64_logits_outside, finite, layers,
                             seconds, bounds (the constants used)."""
    inet = _resolve(model_name)
    x = np.asarray(input_volume, dtype=np.float64)
    if x.ndim == 5:
        if x.shape[0] != 1:
            raise ValueError("certify takes one shot; got a batch of %d" % (x.shape[0],))
        x = x[0]
    if x.ndim != 4 or x.shape[0] != 4 or x.shape[2] != x.shape[3]:
        raise ValueError("input_volume must have shape (4, T, d, d), got %r" % (np.shape(input_volume),))
    T, d = int(x.shape[1]), int(x.shape[2])
    b_read = infer_basis(x, d, T)
    if basis is not None and str(basis).upper() != b_read:
        raise ValueError("basis %r was given but the input is a basis-%s input" % (basis, b_read))
    decm = encode.decision_voxel_mask(d, T, b_read)
    dec = np.asarray(decisions_fp64)
    if dec.ndim == 5:
        dec = dec[0]
    if dec.shape != (4, T, d, d) or not np.isin(dec, (0, 1)).all():
        raise ValueError("decisions_fp64 must be 0/1 of shape (4, %d, %d, %d), got %r" % (T, d, d, np.shape(dec)))
    dec = dec.astype(np.uint8)
    tanh_rel, exp_rel = library_bounds(lib_rel_bound)
    backend = _resolve_backend(rigorous)
    t0 = time.time()
    res = interval_forward(inet, x, lib_rel_bound=lib_rel_bound, rigorous=backend, interrupt=interrupt)
    if backend is None:
        assumption = ("the verdict assumes np.tanh and np.exp within the relative bounds above (plus 1e-300) of the "
                      "true values at every argument used: checked at sampled points by the self-checks, not proven")
    else:
        assumption = ("the verdict assumes nothing about np.tanh or np.exp: tanh is enclosed at every interval end by "
                      "%s %s with directed rounding%s; the bounds above (1e-13) are used only for the consistency "
                      "check that my float64 logits lie inside" % (backend.name, backend.version,
                                                                   " (fallback, mpmath interval arithmetic)"
                                                                   if backend.fallback else " (MPFR %s)" % (backend.mpfr_version,)))
    lay = res["layers"]
    details = {"basis": b_read, "d": d, "T": T, "model": inet.name, "weights_sha256": inet.sha256,
               "weights_are_fp16_values": inet.weights_are_fp16_values,
               "n_decision_voxels": int(decm.sum()), "finite": bool(res["finite"]), "layers": lay,
               "rigorous": None if backend is None else {
                   "backend": backend.name, "version": backend.version, "mpfr_version": backend.mpfr_version,
                   "fallback": bool(backend.fallback),
                   "points": sum(int(l.get("rigorous_points", 0)) for l in lay),
                   "library_arguments": sum(int(l.get("rigorous_library_arguments", 0)) for l in lay),
                   "library_seconds": sum(float(l.get("rigorous_library_seconds", 0.0)) for l in lay),
                   "activations_where_the_rigorous_enclosure_is_not_inside_the_1e13_one":
                       sum(int(l.get("rigorous_enclosure_not_inside_the_1e13_one", 0)) for l in lay)},
               "bounds": {"unit_roundoff": U, "tanh_rel_bound": tanh_rel, "tanh_abs_floor": TANH_ABS_FLOOR,
                          "exp_rel_bound": exp_rel, "exp_abs_floor": EXP_ABS_FLOOR,
                          "library_bounds_are_the_module_defaults": lib_rel_bound is None,
                          "rigorous_backend": None if backend is None else backend.name,
                          "assumption": assumption,
                          "arg_rel_bound": ARG_REL_BOUND, "gelu_bracket": [GELU_XB_LO, GELU_XB_HI],
                          "gelu_min_lower": GELU_MIN_LOWER, "gelu_lipschitz_on_bracket": GELU_LIP_BRACKET,
                          "radius_floor": ABS_FLOOR}}
    if not res["finite"]:
        n = int(decm.sum())
        details.update({"n_certified_positive": 0, "n_certified_negative": 0, "n_uncertain": n,
                        "n_contradicting": 0, "reason": "non-finite enclosure", "seconds": time.time() - t0,
                        "f64_logits_inside": None, "n_f64_logits_outside": None})
        return False, n, 0.0, details
    lo, hi, cen, rad = res["lo"], res["hi"], res["centre"], res["radius"]
    pos = lo > 0.0
    neg = hi < 0.0
    unc = ~(pos | neg)
    contra = (pos & (dec == 0)) | (neg & (dec == 1))
    n_pos = int((pos & decm).sum())
    n_neg = int((neg & decm).sum())
    n_unc = int((unc & decm).sum())
    n_con = int((contra & decm).sum())
    ratio = np.abs(cen[decm]) / rad[decm]
    holds = bool(n_unc == 0 and n_con == 0)
    details.update({
        "n_certified_positive": n_pos, "n_certified_negative": n_neg, "n_uncertain": n_unc,
        "n_contradicting": n_con,
        "min_abs_centre": float(np.abs(cen[decm]).min()) if ratio.size else None,
        "max_radius": float(rad[decm].max()) if ratio.size else None,
        "min_gap": float((np.abs(cen[decm]) - rad[decm]).min()) if ratio.size else None,
        "uncertain_voxels": _voxel_list(unc & decm, lo, hi, cen, rad, dec, max_listed),
        "contradicting_voxels": _voxel_list(contra & decm, lo, hi, cen, rad, dec, max_listed),
        "n_uncertain_outside_the_decisions": int((unc & ~decm).sum()),
        "seconds": time.time() - t0})
    details["f64_logits_inside"] = None
    details["n_f64_logits_outside"] = None
    if logits_fp64 is not None:
        f = np.asarray(logits_fp64, dtype=np.float64)
        if f.ndim == 5:
            f = f[0]
        if f.shape != lo.shape:
            raise ValueError("logits_fp64 must have shape %r" % (lo.shape,))
        outside = ~((lo <= f) & (f <= hi))
        details["n_f64_logits_outside"] = int(outside.sum())
        details["f64_logits_inside"] = bool(not outside.any())
        f_dec = (f >= 0.0).astype(np.uint8)
        details["f64_logits_give_these_decisions"] = bool(np.array_equal(f_dec[decm], dec[decm]))
    min_ratio = float(ratio.min()) if ratio.size else float("inf")
    return holds, n_unc, min_ratio, details


def certify_dets(model_name, dets, d, T, basis, max_listed=MAX_LISTED, rigorous=None):
    """certify() from the detection events of one shot (2*T*h values 0/1): encodes them as the runner does,
    runs my double-precision pass (model.forward, mode f64), thresholds it (logit >= 0 -> 1, as
    pipeline.threshold) and certifies; the details also say whether the f64 logits lie inside."""
    inet = _resolve(model_name)
    dets = np.asarray(dets, dtype=np.uint8).reshape(1, -1)
    x = encode.encode(dets, d, T, basis)
    logits = model.forward(inet.net, x, mode="f64")
    dec = (logits >= 0.0).astype(np.uint8)
    return certify(inet, x[0], dec[0], basis=basis, logits_fp64=logits[0], max_listed=max_listed, rigorous=rigorous)
