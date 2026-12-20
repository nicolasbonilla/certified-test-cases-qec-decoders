#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model.py -- the pre-decoder's forward pass in numpy (no PyTorch).

Network (reports/01_runner_spec.md section 4; NVIDIA code/model/predecoder.py:250-314):
    a stack of 3-D convolutions, kernel 3x3x3, stride 1, zero padding 1 AT EVERY LAYER,
    with bias; between layers GELU in its tanh form; nothing after the last layer;
    no normalisation, no skip connection; dropout is inactive at evaluation.
        Fast     = 4 convolutions   4 -> 128 -> 128 -> 128 -> 4          (912,772 parameters)
        Accurate = 6 convolutions   4 -> 128 (x5) -> 4                   (1,797,764 parameters)
    out[o,t,i,j] = b[o] + sum_{c,a,be,ga in 0..2} W[o,c,a,be,ga] * in[c, t+a-1, i+be-1, j+ga-1]
    (cross-correlation, kernel axes = (round, row, column), zeros outside the volume).
    gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) )).

Arithmetic modes of forward():
    "f64"   reference: everything in IEEE double.  Weights are the exact fp16 values.
    "f32"   every convolution output and every activation rounded to float32.
    "fp16"  EMULATION of half precision: inputs, weights and every layer output are fp16
            values; each convolution sum is formed in double (so it is exact to ~1e-13
            relative) and then rounded ONCE to fp16 (round to nearest even); GELU is
            evaluated in float32 from the fp16 value and rounded to fp16.
    "bf16"  the same with bfloat16 (8 significant bits) and with the WEIGHTS ALSO ROUNDED
            to bfloat16: this is what PyTorch's CPU autocast does to an fp16 model
            (torch.amp.autocast(device_type="cpu") defaults to bfloat16).
  bias_mode "fused"    : round( sum + bias )
            "separate" : round( round(sum) + bias )   (convolution, then a separate bias add)
  These emulations model the ROUNDING POINTS of a low-precision run.  They cannot
  reproduce the accumulation order or the intermediate precision of a particular
  library kernel (cuDNN, oneDNN, a compiled graph).  They are INFORMATION ONLY: stop
  rule 1 is evaluated against NVIDIA's own run on a graphics card (compare_reference.py).

Cost.  One convolution is ONE matrix product per block of rows: the 27 shifted copies of
the input are written side by side into a buffer of about 32 MB (im2col) and multiplied
by the (27*C_in, C_out) weight matrix.  Per shot: 1.3e9 floating-point operations for
Fast at d = T = 9, 7.9e9 for Accurate at d = T = 13.

How to add an interval or exact version later (not needed for session 1):
    conv3d_same() only needs "+" and "@" on its inputs, so it accepts
      * a pair of calls (centre with W, radius with |W|) for centre-radius intervals, and
      * object arrays of fractions.Fraction for exact rational arithmetic on tiny inputs
        (st_reader.to_fractions gives the exact weights; layer 1 has inputs in {0, 1/2, 1}).
    GELU needs an enclosure (mpmath.iv.tanh); nothing in this file prevents that.

Command line:  python model.py --inspect FILE.safetensors [--expect-sha256 HEX]
"""
from __future__ import annotations

import argparse
import re
import sys

import numpy as np

import st_reader

MODES = ("f64", "f32", "fp16", "bf16")
BIAS_MODES = ("fused", "separate")

# C: M_SQRT2 * M_2_SQRTPI * 0.5, evaluated left to right in double as PyTorch does.
_K_BETA = 1.41421356237309504880 * 1.12837916709551257390 * 0.5
_K_KAPPA = 0.044715

# Target size in bytes of one im2col block (rows x 27*C_in doubles).
_COLS_BYTES = 32.0e6

# Constants of the weights-only rounding bound (apriori_fp16_bound).
_FP16_UNIT_ROUNDOFF = 2.0 ** -11      # relative error of one rounding to IEEE half precision
_GELU_LIPSCHITZ = 1.13                # sup |d/dx gelu_tanh(x)| is about 1.1290 (near x = 1.41)

EXPECTED = {
    # metadata model_id -> (number of convolutions, parameter count)
    "1": (4, 912772),
    "4": (6, 1797764),
}


def gelu_tanh(x):
    """GELU, tanh form, evaluated in the floating type of x (float64 or float32) with the
    same operation order as PyTorch's CPU kernel:
        x_cube = x*x*x ; inner = kBeta*(x + kKappa*x_cube) ; 0.5 * x * (1 + tanh(inner))."""
    x = np.asarray(x)
    if x.dtype == np.float64:
        ft = np.float64
    elif x.dtype == np.float32:
        ft = np.float32
    else:
        raise TypeError("gelu_tanh expects float64 or float32, got %r" % (x.dtype,))
    k_beta = ft(_K_BETA)
    k_kappa = ft(_K_KAPPA)
    x_cube = x * x * x
    inner = k_beta * (x + k_kappa * x_cube)
    return ft(0.5) * x * (ft(1.0) + np.tanh(inner))


def _round_bf16(v):
    """double -> float32 (nearest even) -> bfloat16 (nearest even), returned as double.
    bfloat16 is the upper half of a float32, so rounding is done on the bit pattern."""
    f = np.asarray(v, dtype=np.float64).astype(np.float32)
    u = f.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u2 = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u2.view(np.float32).astype(np.float64)


def round_to(v, fmt):
    """Round a double array to the named format (round to nearest, ties to even) and return
    it as double.  Raises FloatingPointError on overflow or non-finite values."""
    v = np.asarray(v, dtype=np.float64)
    if fmt == "f64":
        out = v
    elif fmt == "f32":
        with np.errstate(over="ignore"):
            out = v.astype(np.float32).astype(np.float64)
    elif fmt == "fp16":
        with np.errstate(over="ignore"):
            out = v.astype(np.float16).astype(np.float64)
    elif fmt == "bf16":
        with np.errstate(over="ignore"):
            out = _round_bf16(v)
    else:
        raise ValueError("unknown format %r (use one of %r)" % (fmt, MODES))
    if not np.isfinite(out).all():
        raise FloatingPointError("overflow or non-finite value when rounding to %s" % (fmt,))
    return out


class Layer(object):
    """One convolution.  W: (out, in, 3, 3, 3) double; b: (out,) double."""

    def __init__(self, W, b, name="conv"):
        W = np.asarray(W, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if W.ndim != 5 or W.shape[2:] != (3, 3, 3):
            raise ValueError("%s: weight must have shape (out, in, 3, 3, 3), got %r" % (name, W.shape))
        if b.shape != (W.shape[0],):
            raise ValueError("%s: bias must have shape (%d,), got %r" % (name, W.shape[0], b.shape))
        if not (np.isfinite(W).all() and np.isfinite(b).all()):
            raise ValueError("%s: non-finite weight or bias" % (name,))
        self.W = W
        self.b = b
        self.out_ch = int(W.shape[0])
        self.in_ch = int(W.shape[1])
        self.name = name
        self._cache = {}

    def matrix(self, fmt):
        """(wmat, bias) with weights and bias rounded to fmt (a no-op when they are already
        representable).  wmat has shape (27*in, out); its row ((a*3 + be)*3 + ga)*in + c
        holds W[:, c, a, be, ga], which is the column order conv3d_same() writes."""
        if fmt not in self._cache:
            Wr = round_to(self.W, fmt)
            br = round_to(self.b, fmt)
            wmat = np.ascontiguousarray(
                np.transpose(Wr, (2, 3, 4, 1, 0)).reshape(27 * self.in_ch, self.out_ch))
            self._cache[fmt] = (wmat, br)
        return self._cache[fmt]


class Net(object):
    def __init__(self, layers, source=None, sha256=None, metadata=None):
        if not layers:
            raise ValueError("a network needs at least one layer")
        for a, b in zip(layers[:-1], layers[1:]):
            if a.out_ch != b.in_ch:
                raise ValueError("layer %s gives %d channels but %s takes %d" % (a.name, a.out_ch, b.name, b.in_ch))
        self.layers = list(layers)
        self.source = source
        self.sha256 = sha256
        self.metadata = dict(metadata or {})
        self.in_channels = layers[0].in_ch
        self.out_channels = layers[-1].out_ch
        self.n_params = int(sum(l.W.size + l.b.size for l in layers))
        self.receptive_field = 1 + 2 * len(layers)

    @staticmethod
    def from_arrays(pairs):
        """Net.from_arrays([(W1, b1), (W2, b2), ...]) -- for tests and synthetic networks."""
        return Net([Layer(W, b, "layer%d" % (i,)) for i, (W, b) in enumerate(pairs)])

    def is_fp16_exact(self):
        return all(
            np.array_equal(round_to(l.W, "fp16"), l.W) and np.array_equal(round_to(l.b, "fp16"), l.b)
            for l in self.layers)


def _natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def load_net(path, require_release_shape=True, expect_sha256=None):
    """Read a SafeTensors checkpoint with st_reader and build the convolution stack.

    The layer list is DISCOVERED from the file (every '<prefix>.weight' with five axes and
    its '<prefix>.bias'), sorted by the numbers inside the key (net.0, net.3, net.6, ...),
    then checked: 4 input channels, 4 output channels, consecutive channel counts agree,
    kernels 3x3x3, nothing else in the file.  With require_release_shape the number of
    layers and the parameter count must match the model_id stored in the metadata.
    expect_sha256, when given, must equal the SHA-256 of the file."""
    stf = st_reader.read_safetensors(path, strict=True)
    if expect_sha256 is not None and str(expect_sha256).strip().lower() != stf.sha256:
        raise ValueError("%s: sha256 is %s, expected %s" % (path, stf.sha256, str(expect_sha256).strip().lower()))
    names = list(stf.tensors.keys())
    w_keys = sorted([k for k in names if k.endswith(".weight")], key=_natural_key)
    if not w_keys:
        raise ValueError("%s: no '*.weight' tensor found; keys are %r" % (path, names))
    used = set()
    layers = []
    for wk in w_keys:
        bk = wk[: -len("weight")] + "bias"
        if bk not in stf.tensors:
            raise ValueError("%s: %r has no matching %r; keys are %r" % (path, wk, bk, names))
        W = stf.tensors[wk]
        b = stf.tensors[bk]
        if W.dtype.kind != "f" or b.dtype.kind != "f":
            raise ValueError("%s: %r / %r are not floating point" % (path, wk, bk))
        layers.append(Layer(W.astype(np.float64), b.astype(np.float64), wk[: -len(".weight")]))
        used.add(wk)
        used.add(bk)
    extra = [k for k in names if k not in used]
    if extra:
        raise ValueError("%s: unexpected tensors besides convolution weights and biases: %r" % (path, extra))
    net = Net(layers, source=path, sha256=stf.sha256, metadata=stf.metadata)
    if net.in_channels != 4 or net.out_channels != 4:
        raise ValueError("%s: expected 4 input and 4 output channels, found %d and %d"
                         % (path, net.in_channels, net.out_channels))
    if require_release_shape:
        mid = str(stf.metadata.get("model_id", "")).strip()
        if mid not in EXPECTED:
            raise ValueError("%s: metadata model_id is %r; expected '1' (Fast) or '4' (Accurate). "
                             "Metadata: %r" % (path, mid, stf.metadata))
        n_layers, n_params = EXPECTED[mid]
        if len(layers) != n_layers or net.n_params != n_params:
            raise ValueError("%s: model_id %s should have %d convolutions and %d parameters, file has %d and %d"
                             % (path, mid, n_layers, n_params, len(layers), net.n_params))
        for i, l in enumerate(layers):
            want_in = 4 if i == 0 else 128
            want_out = 4 if i == len(layers) - 1 else 128
            if (l.in_ch, l.out_ch) != (want_in, want_out):
                raise ValueError("%s: layer %s has channels %d -> %d, expected %d -> %d"
                                 % (path, l.name, l.in_ch, l.out_ch, want_in, want_out))
        if str(stf.metadata.get("quant_format", "")) == "fp16" and not net.is_fp16_exact():
            raise ValueError("%s: metadata says fp16 but some value is not an fp16 number" % (path,))
    return net


def conv3d_same(x, wmat, bias):
    """x: (B, T, H, W, C) channels-last.  wmat: (27*C, O), row ((a*3 + be)*3 + ga)*C + c =
    weight of input channel c at kernel offset (a, be, ga) (see Layer.matrix).  bias: (O,)
    or None.  Returns (B, T, H, W, O).  Zero padding of one voxel on every side of
    (T, H, W); stride 1; cross-correlation.

    The work is done in blocks of whole (shot, round) slabs: the 27 shifted copies of the
    block are written side by side into one buffer (about _COLS_BYTES) and multiplied by
    wmat with a single matrix product."""
    B, T, H, W, C = x.shape
    if wmat.ndim != 2 or wmat.shape[0] != 27 * C:
        raise ValueError("conv3d_same: weight matrix of shape %r does not fit %d input channels"
                         % (wmat.shape, C))
    K, O = wmat.shape
    dt = np.result_type(x.dtype, wmat.dtype)
    xp = np.zeros((B, T + 2, H + 2, W + 2, C), dtype=x.dtype)
    xp[:, 1:T + 1, 1:H + 1, 1:W + 1, :] = x
    out = np.empty((B, T, H, W, O), dtype=dt)
    plane = H * W
    slabs = max(1, int(_COLS_BYTES // (float(K) * 8.0 * float(plane))))    # (shot, round) slabs per block
    if slabs >= T:
        nb, nt = min(B, max(1, slabs // T)), T
    else:
        nb, nt = 1, slabs
    cols = np.empty((nb, nt, H, W, K), dtype=x.dtype)
    for b0 in range(0, B, nb):
        b1 = min(B, b0 + nb)
        for t0 in range(0, T, nt):
            t1 = min(T, t0 + nt)
            blk = cols[:b1 - b0, :t1 - t0]          # a view: the writes below land in cols
            k = 0
            for a in range(3):
                for be in range(3):
                    for ga in range(3):
                        # blk[b,t,i,j, k*C + c] = in[b, t+a-1, i+be-1, j+ga-1, c]  (zero outside)
                        blk[..., k * C:(k + 1) * C] = xp[b0:b1, t0 + a:t1 + a, be:be + H, ga:ga + W, :]
                        k += 1
            rows = (b1 - b0) * (t1 - t0) * plane
            res = blk.reshape(rows, K) @ wmat       # reshape: a view for a full block, a copy otherwise
            if bias is not None:
                res = res + bias
            out[b0:b1, t0:t1] = res.reshape(b1 - b0, t1 - t0, H, W, O)
    return out


def forward(net, x, mode="f64", bias_mode="fused"):
    """x: (B, C_in, T, H, W), any numeric dtype with exactly representable values.
    Returns the logits as float64 (B, C_out, T, H, W); in a low-precision mode every
    returned value is exactly representable in that format."""
    if mode not in MODES:
        raise ValueError("mode must be one of %r" % (MODES,))
    if bias_mode not in BIAS_MODES:
        raise ValueError("bias_mode must be one of %r" % (BIAS_MODES,))
    x = np.asarray(x)
    if x.ndim != 5 or x.shape[1] != net.in_channels:
        raise ValueError("input must have shape (B, %d, T, H, W), got %r" % (net.in_channels, x.shape))
    a = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 4, 1)).astype(np.float64))
    if mode != "f64" and not np.array_equal(round_to(a, mode), a):
        raise FloatingPointError("the input is not exactly representable in %s" % (mode,))
    last = len(net.layers) - 1
    z = None
    for li, layer in enumerate(net.layers):
        wmat, bias = layer.matrix(mode)
        if mode == "f64":
            z = conv3d_same(a, wmat, bias)
        elif bias_mode == "fused":
            z = round_to(conv3d_same(a, wmat, bias), mode)
        else:
            z = round_to(round_to(conv3d_same(a, wmat, None), mode) + bias, mode)
        if li < last:
            if mode == "f64":
                a = gelu_tanh(z)
            else:
                a = round_to(gelu_tanh(z.astype(np.float32)).astype(np.float64), mode)
    if not np.isfinite(z).all():
        raise FloatingPointError("non-finite logit")
    return np.ascontiguousarray(np.transpose(z, (0, 4, 1, 2, 3)))


def auto_batch(T, D, width=128, budget_bytes=400e6):
    """Number of shots per forward call so that the activation arrays stay near budget_bytes."""
    per_shot = float(T) * D * D * width * 8.0 * 4.0
    return int(max(1, min(256, budget_bytes // per_shot)))


def forward_batched(net, x, mode="f64", bias_mode="fused", batch=None):
    x = np.asarray(x)
    if batch is None:
        batch = auto_batch(x.shape[2], x.shape[3], max(l.out_ch for l in net.layers))
    outs = []
    for s in range(0, x.shape[0], batch):
        outs.append(forward(net, x[s:s + batch], mode=mode, bias_mode=bias_mode))
    return np.concatenate(outs, axis=0)


def apriori_fp16_bound(net, input_abs_max=1.0):
    """The bound the original stop rule 1 asked for: an upper bound on |fp16 logit - exact
    logit| computed ONLY FROM THE WEIGHTS, under the most favourable rounding model (every
    convolution output and every activation is computed exactly from its already rounded
    inputs and then rounded once to fp16, relative error u = 2^-11; no error inside a sum).

        S_l = max_o sum |W_l[o]|,  B_l = max_o |b_l[o]|,  A_0 = input_abs_max
        Z_l  = S_l * A_(l-1) + B_l                    bound on |pre-activation|, and on |activation|
        ez_l = S_l * e_(l-1) + u * (Z_l + S_l * e_(l-1))          error of the pre-activation
        e_l  = Lip * ez_l + u * (Z_l + ez_l)                      error of the activation (e_0 = 0)
    with Lip = 1.13 >= sup |gelu_tanh'| and |gelu_tanh(z)| <= |z|.  The bound returned is ez of
    the last layer.  It is recorded so that the session shows, with a number, whether a margin
    "computed only from the weights" can separate anything from the threshold (if the bound
    exceeds the typical |logit|, it cannot)."""
    u = _FP16_UNIT_ROUNDOFF
    A = float(input_abs_max)
    e = 0.0
    ez = 0.0
    Z = 0.0
    rows = []
    last = len(net.layers) - 1
    for li, l in enumerate(net.layers):
        S = float(np.abs(l.W).reshape(l.out_ch, -1).sum(axis=1).max())
        Bm = float(np.abs(l.b).max())
        Z = S * A + Bm
        ez = S * e + u * (Z + S * e)
        rows.append({"layer": l.name, "sum_abs_w": S, "max_abs_b": Bm, "abs_bound": Z, "error_bound": ez})
        if li < last:
            e = _GELU_LIPSCHITZ * ez + u * (Z + ez)
            A = Z
    return {"logit_error_bound": float(ez), "logit_abs_bound": float(Z), "per_layer": rows,
            "unit_roundoff": u, "gelu_lipschitz": _GELU_LIPSCHITZ,
            "model": "one rounding to fp16 per convolution output and per activation; exact sums"}


def describe_net(net):
    lines = []
    lines.append("source           : %s" % (net.source,))
    lines.append("sha256           : %s" % (net.sha256,))
    lines.append("metadata         : %r" % (net.metadata,))
    lines.append("convolutions     : %d   receptive field R = %d" % (len(net.layers), net.receptive_field))
    lines.append("parameters       : %d" % (net.n_params,))
    lines.append("all values fp16  : %s" % (net.is_fp16_exact(),))
    lines.append("    %-10s %5s %5s %12s %12s %16s" % ("layer", "in", "out", "max|w|", "max|b|", "max_o sum|w|"))
    for l in net.layers:
        s_abs = np.abs(l.W).reshape(l.out_ch, -1).sum(axis=1).max()
        lines.append("    %-10s %5d %5d %12.6g %12.6g %16.6g"
                     % (l.name, l.in_ch, l.out_ch, np.abs(l.W).max(), np.abs(l.b).max(), s_abs))
    bound = apriori_fp16_bound(net)
    lines.append("weights-only bound on |fp16 logit - exact logit| (the margin of the ORIGINAL stop rule 1,")
    lines.append("most favourable rounding model)           : %.6g" % (bound["logit_error_bound"],))
    lines.append("weights-only bound on |logit|              : %.6g" % (bound["logit_abs_bound"],))
    lines.append("(compare_reference.py reports how many decisions such a margin would swallow)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inspect a pre-decoder checkpoint (no forward pass).")
    ap.add_argument("--inspect", required=True, metavar="FILE")
    ap.add_argument("--expect-sha256", default=None, help="fail unless the file has this SHA-256")
    ap.add_argument("--any-shape", action="store_true",
                    help="skip the check against the released Fast/Accurate shapes")
    args = ap.parse_args(argv)
    try:
        net = load_net(args.inspect, require_release_shape=not args.any_shape,
                       expect_sha256=args.expect_sha256)
    except (OSError, ValueError) as exc:
        print("ERROR: %s" % (exc,))
        return 1
    print(describe_net(net))
    print("RESULT: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
