#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
screen_torch.py -- the 32-bit screen of PLAN_SESION_4.md section 2 (written 2026-11-20, before anything of it
ran): a port of MY copy of the network (src/model.py) to PyTorch, written from model.py's own definitions.
NOTHING from NVIDIA is imported, read or copied here; the port follows model.py line by line.

WHAT IT COMPUTES (PLAN_SESION_4.md section 2, "Screen on the graphics card")
  * every convolution as model.conv3d_same computes it: zero padding of one voxel on round, row and column at
    every layer; the 27 shifted copies of the input side by side, in model.py's column order
        column ((a*3 + be)*3 + ga)*C + c  =  input channel c at kernel offset (a, be, ga)
    (cross-correlation; kernel axes = round, row, column = model.Layer.matrix's row order); ONE matrix product
    (torch.matmul) per block of shots; then the layer's bias added on every output voxel.  cuDNN's convolution
    (whose algorithm cuDNN chooses) is NOT used;
  * the weights and biases are model.Layer.matrix("f64") (the file's fp16 values held exactly in double),
    converted to float32; the conversion is checked to be exact (fp16 values are float32 values);
  * the input is (B, 4, T, d, d) exactly as encode.encode writes it (values 0, 1/2, 1; channels-last inside);
  * GELU in its tanh form between layers: torch.nn.functional.gelu(x, approximate='tanh') (PyTorch's kernel uses
    the constants and the order of operations that model.gelu_tanh copies); nothing after the last layer;
  * torch.backends.cuda.matmul.allow_tf32 = False, torch.backends.cudnn.allow_tf32 = False,
    torch.set_float32_matmul_precision('highest'), torch.use_deterministic_algorithms(True) with
    CUBLAS_WORKSPACE_CONFIG=:4096:8 (set below, before torch is imported, unless the environment already sets it;
    a different value is refused).  A T4 has no TensorFloat-32; the switches guard against another card.  Since
    PyTorch's flags have changed names across versions, the switches are also CHECKED BY THEIR EFFECT: a float32
    product whose exact value needs 21 significant bits (TensorFloat-32 keeps 11) must come out exact on the
    device (tf32_probe), else the screen refuses to start.

WHAT IT IS NOT
  The screen's decisions decide nothing by themselves (PLAN_SESION_4.md section 2): the reference is
  model.forward(net, x, 'f64'), my numpy copy in double precision.  model.py's 'f32', 'fp16' and 'bf16' modes are
  emulations, not the reference.  compare_logits() / violations() implement the plan's comparison (Delta_near over
  the decisions with |logit_64| < 1, Delta_all over all decisions, a decision that differs while its screen logit is
  outside the margin of rule 1b); search4.py decides what is re-evaluated and stops the session (exit 15) on a
  violation.  A screen logit that is not finite (NaN, +-inf) can never be compared with my copy, which is always
  finite (model.forward refuses otherwise): compare_logits counts such a decision as one that differs OUTSIDE the
  margin, violations() treats a Delta that is not finite as exceeding its limit, and search4.py stops the session
  on any non-finite screen logit (review round 2, R1-R1-M2: NaN >= 0 is False and |NaN| <= margin is False, so
  without this a broken port would silently give 'no correction' and pass every check).

DETERMINISM AND BATCHES
  A forward pass is made in blocks of a FIXED number of shots (block_shots; the last block of a call is padded
  with zero inputs and the padded rows are dropped), so the matrix products always have the same shape whatever
  the number of shots asked for: on a given card and library the screen logits of a shot are then expected not to
  depend on the other shots of the call (the self-check prints whether this holds; it is not needed for any
  verdict, which always comes from double precision near the threshold).

INTERFACES (used by search4.py and the self-checks)
  configure_torch()                       -> dict of the switches in effect (called by TorchScreen)
  TorchScreen(net, device="auto", dtype="float32", block_shots=None, require_gpu=False)
      .logits(x)        x (B, 4, T, d, d) numpy (encode.encode's output) -> numpy (B, 4, T, d, d) of the dtype
      .launch(x)        the same, asynchronous on a graphics card: returns a handle whose .result() gives the
                        logits; the next batch can be launched before the result is read (search4.py overlaps the
                        card's work with the processor's)
      .info()           device, versions, switches, block size, the TensorFloat-32 probe
      .on_gpu           True when the screen runs on a graphics card (False: the CPU fallback, said by info())
  run_network_screen(screen, dets, d, T, basis, batch=256, keep_logits=0)
                        the dict of pipeline.run_network (dec_packed, pre_L, residual, n_dec_on, margin_dec, ...)
                        computed from the screen's logits
  compare_logits(l32, l64, decmask, margin, near=1.0)   per-row Delta_near, Delta_all, differing decisions
  violations(cmp, near_limit=1e-3, all_limit=1e-2)      per-row bool: a limit of the plan is exceeded
  delta_summary(values)                                 largest, 99.9 % quantile, median, count
  port_zero_syndrome(screen, d, T, basis)               stop rule 2 on the port

Needs numpy and torch (PyTorch 2.x); pipeline.py (hence pymatching) for run_network_screen.
"""
from __future__ import annotations

import os

# PLAN_SESION_4.md section 2: torch.use_deterministic_algorithms(True) with CUBLAS_WORKSPACE_CONFIG=:4096:8.
# cuBLAS reads this variable when it creates its handle, so it is set before torch is imported (an import of
# this module before any other use of the graphics card in the process is enough).
PLAN_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = PLAN_CUBLAS_WORKSPACE_CONFIG

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import encode  # noqa: E402
import model  # noqa: E402

# ---- PLAN_SESION_4.md section 2, fixed before the run --------------------------------------------------------
MARGIN_ACCURATE = 0.014029439426623824   # rule 1b margin of the Accurate model (session 1; inclusive)
DELTA_NEAR_LIMIT = 1e-3                  # largest |logit_32 - logit_64| over the decisions with |logit_64| < 1
DELTA_ALL_LIMIT = 1e-2                   # largest |logit_32 - logit_64| over all decisions
NEAR_THRESHOLD = 1.0                     # "the decisions with |logit_64| < 1 (where rule 1b's margin was measured)"
# ---- implementation choices (not in the plan) ------------------------------------------------------------------
DEFAULT_COLS_BYTES_GPU = 2.0e9           # one block's im2col buffer on the graphics card (64 shots at d = T = 13)
DEFAULT_COLS_BYTES_CPU = 2.56e8          # on the processor (the fallback)
MAX_BLOCK_SHOTS = 64                     # at most 64 shots per block (small codes would otherwise pad a few shots to
                                         # thousands); 64 is also what the budget gives at d = T = 13
TF32_PROBE_VALUE = 1.0 + 2.0 ** -20      # needs 21 significant bits: TensorFloat-32 would round it to 1.0


class ScreenSetupError(RuntimeError):
    """The screen cannot be built as the plan fixes it (switches, weights, device)."""


# ----------------------------------------------------------------------------
# the switches of the plan
# ----------------------------------------------------------------------------

def _try(fn):
    try:
        return fn(), None
    except Exception as exc:                  # recorded, decided by the caller
        return None, "%s: %s" % (type(exc).__name__, exc)


def settings():
    """The switches and versions in effect (read only; an unreadable value is recorded as an error text)."""
    out = {"torch": getattr(torch, "__version__", None), "cuda_runtime": getattr(torch.version, "cuda", None),
           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    for key, fn in (("allow_tf32_matmul", lambda: bool(torch.backends.cuda.matmul.allow_tf32)),
                    ("allow_tf32_cudnn", lambda: bool(torch.backends.cudnn.allow_tf32)),
                    ("float32_matmul_precision", lambda: str(torch.get_float32_matmul_precision())),
                    ("deterministic_algorithms", lambda: bool(torch.are_deterministic_algorithms_enabled())),
                    ("cudnn_benchmark", lambda: bool(torch.backends.cudnn.benchmark)),
                    ("cudnn_deterministic", lambda: bool(torch.backends.cudnn.deterministic)),
                    ("cudnn_version", lambda: torch.backends.cudnn.version()),
                    ("cuda_available", lambda: bool(torch.cuda.is_available()))):
        v, err = _try(fn)
        out[key] = v if err is None else "unreadable (%s)" % (err,)
    return out


def configure_torch():
    """Sets the switches of PLAN_SESION_4.md section 2 and returns settings() (plus the errors met while setting,
    if any).  Raises ScreenSetupError when CUBLAS_WORKSPACE_CONFIG is not the plan's value or when deterministic
    algorithms could not be enabled.  Whether TensorFloat-32 is really off is checked by its effect on the device
    (tf32_probe, in TorchScreen)."""
    env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if env != PLAN_CUBLAS_WORKSPACE_CONFIG:
        raise ScreenSetupError("CUBLAS_WORKSPACE_CONFIG is %r; PLAN_SESION_4.md section 2 fixes %r (import screen_torch "
                               "before anything else uses the graphics card, and do not set the variable)"
                               % (env, PLAN_CUBLAS_WORKSPACE_CONFIG))
    errors = {}

    def _set(name, fn):
        _v, err = _try(fn)
        if err is not None:
            errors[name] = err

    def _tf32_matmul_off():
        torch.backends.cuda.matmul.allow_tf32 = False

    def _tf32_cudnn_off():
        torch.backends.cudnn.allow_tf32 = False

    def _cudnn_bench_off():
        torch.backends.cudnn.benchmark = False

    def _cudnn_det_on():
        torch.backends.cudnn.deterministic = True

    _set("allow_tf32_matmul", _tf32_matmul_off)
    _set("allow_tf32_cudnn", _tf32_cudnn_off)
    _set("float32_matmul_precision", lambda: torch.set_float32_matmul_precision("highest"))
    _set("deterministic_algorithms", lambda: torch.use_deterministic_algorithms(True))
    _set("cudnn_benchmark", _cudnn_bench_off)
    _set("cudnn_deterministic", _cudnn_det_on)
    s = settings()
    s["errors_while_setting"] = errors
    if s.get("deterministic_algorithms") is not True:
        raise ScreenSetupError("torch.use_deterministic_algorithms(True) is not in effect (%r; errors %r)"
                               % (s.get("deterministic_algorithms"), errors))
    return s


def tf32_probe(device):
    """True when a float32 matrix product on the device is exact on a value that needs 21 significant bits (it would
    be rounded to 1.0 by TensorFloat-32, which keeps 11): the effect of allow_tf32 = False, whatever the flags'
    names in this PyTorch version."""
    with torch.no_grad():
        a = torch.full((64, 64), TF32_PROBE_VALUE, dtype=torch.float32, device=device)
        b = torch.eye(64, dtype=torch.float32, device=device)
        c = torch.matmul(a, b)
        return bool((c == TF32_PROBE_VALUE).all().item())


# ----------------------------------------------------------------------------
# the port
# ----------------------------------------------------------------------------

class _Done(object):
    """A result already computed (the processor, or a synchronous call)."""

    def __init__(self, arr):
        self._arr = arr

    def result(self):
        return self._arr


class _Pending(object):
    """A result being computed on the graphics card: copied into pinned host memory behind an event, so that
    reading it waits only for this batch, not for batches launched after it."""

    def __init__(self, hosts, counts, event, keep, shape, np_dtype):
        self._hosts, self._counts, self._event, self._keep = hosts, counts, event, keep
        self._shape, self._np_dtype = shape, np_dtype
        self._arr = None

    def result(self):
        if self._arr is None:
            self._event.synchronize()
            out = np.empty(self._shape, dtype=self._np_dtype)
            s = 0
            for h, n in zip(self._hosts, self._counts):
                out[s:s + n] = h.numpy()[:n]
                s += n
            self._arr = out
            self._hosts = self._keep = None
        return self._arr


class TorchScreen(object):
    """The port of model.forward (see the module docstring).  device: "auto" (the graphics card when PyTorch sees
    one, else the processor, said by info()), "cuda", "cpu".  dtype: "float32" (the screen) or "float64" (only
    for the self-checks: the same structure in double precision, to compare with model.forward(..., 'f64') to
    rounding level).  block_shots: shots per matrix-product block (default: from a memory budget, a power of 2)."""

    def __init__(self, net, device="auto", dtype="float32", block_shots=None, cols_bytes=None, require_gpu=False,
                 max_block_shots=MAX_BLOCK_SHOTS):
        self.settings = configure_torch()
        if dtype not in ("float32", "float64"):
            raise ScreenSetupError("dtype must be 'float32' or 'float64', got %r" % (dtype,))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("cuda", "cpu") and not str(device).startswith("cuda:"):
            raise ScreenSetupError("device must be 'auto', 'cuda', 'cuda:N' or 'cpu', got %r" % (device,))
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise ScreenSetupError("a graphics card was asked for, but PyTorch sees none")
        self.device = torch.device(device)
        self.on_gpu = self.device.type == "cuda"
        if require_gpu and not self.on_gpu:
            raise ScreenSetupError("the screen must run on a graphics card (require_gpu), but PyTorch sees none")
        self.dtype_name = dtype
        self.torch_dtype = torch.float32 if dtype == "float32" else torch.float64
        self.np_dtype = np.float32 if dtype == "float32" else np.float64
        self.weights_sha256 = getattr(net, "sha256", None)
        self.in_channels = int(net.in_channels)
        self.out_channels = int(net.out_channels)
        self.n_layers = len(net.layers)
        self.layers = []
        for layer in net.layers:
            wmat, bias = layer.matrix("f64")             # exact (fp16) values in double, conv3d_same's row order
            w = np.ascontiguousarray(wmat.astype(self.np_dtype))
            b = np.ascontiguousarray(bias.astype(self.np_dtype))
            if not (np.array_equal(w.astype(np.float64), wmat) and np.array_equal(b.astype(np.float64), bias)):
                raise ScreenSetupError("layer %s: a weight or bias is not exactly representable in %s (the plan: the "
                                       "file's fp16 values converted exactly)" % (layer.name, dtype))
            self.layers.append((torch.from_numpy(w).to(self.device), torch.from_numpy(b).to(self.device),
                                int(layer.in_ch), int(layer.out_ch), layer.name))
        self.max_in = max(l[2] for l in self.layers)
        self.cols_bytes = float(cols_bytes) if cols_bytes else (DEFAULT_COLS_BYTES_GPU if self.on_gpu
                                                                else DEFAULT_COLS_BYTES_CPU)
        self._block_fixed = int(block_shots) if block_shots else None
        if self._block_fixed is not None and self._block_fixed < 1:
            raise ScreenSetupError("block_shots must be >= 1")
        self.max_block_shots = max(1, int(max_block_shots))
        self.tf32_probe_exact = None
        if self.dtype_name == "float32":
            self.tf32_probe_exact = tf32_probe(self.device)
            if not self.tf32_probe_exact:
                raise ScreenSetupError("a float32 matrix product on %s is not exact on a value with 21 significant bits: "
                                       "TensorFloat-32 (or another reduced precision) is in effect; the plan forbids it"
                                       % (self.device,))
        self.calls = 0
        self.shots = 0
        self.seconds = 0.0

    # ---- shape and blocks ---------------------------------------------------------------------------
    def block_shots(self, T, H, W):
        """Shots per block (fixed for given volume): the largest power of 2 whose im2col buffer fits cols_bytes."""
        if self._block_fixed is not None:
            return self._block_fixed
        per_shot = float(T) * H * W * 27.0 * self.max_in * np.dtype(self.np_dtype).itemsize
        n = max(1, min(self.max_block_shots, int(self.cols_bytes // per_shot)))
        p = 1
        while p * 2 <= n:
            p *= 2
        return p

    def _check_input(self, x):
        x = np.asarray(x)
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError("input must have shape (B, %d, T, H, W), got %r" % (self.in_channels, x.shape))
        xa = np.ascontiguousarray(x, dtype=self.np_dtype)
        if not np.isfinite(xa).all() or not np.array_equal(xa.astype(np.float64), np.asarray(x, dtype=np.float64)):
            raise ValueError("the input is not exactly representable in %s" % (self.dtype_name,))
        return xa

    def _forward_block(self, xb):
        """xb: (n, C, T, H, W) tensor on the device -> logits (n, O, T, H, W).  model.forward(mode='f64') with the
        arithmetic of the dtype; every step is model.conv3d_same's."""
        a = xb.permute(0, 2, 3, 4, 1).contiguous()                     # channels-last (n, T, H, W, C)
        last = len(self.layers) - 1
        z = None
        for li, (wmat, bias, c_in, c_out, _name) in enumerate(self.layers):
            n, T, H, W, C = a.shape
            if C != c_in:
                raise AssertionError("layer %d expects %d channels, got %d" % (li, c_in, C))
            ap = a.new_zeros((n, T + 2, H + 2, W + 2, C))                 # zero padding of one voxel, every layer
            ap[:, 1:T + 1, 1:H + 1, 1:W + 1, :] = a
            # cols[..., k*C + c] = in[t+a-1, i+be-1, j+ga-1, c] with k = (a*3 + be)*3 + ga (model.conv3d_same)
            cols = torch.cat([ap[:, ka:ka + T, kb:kb + H, kg:kg + W, :]
                              for ka in range(3) for kb in range(3) for kg in range(3)], dim=-1)
            del ap
            res = torch.matmul(cols.reshape(n * T * H * W, 27 * C), wmat)   # one matrix product per block
            del cols
            res = res + bias                                              # then the bias on every output voxel
            z = res.reshape(n, T, H, W, c_out)
            if li < last:
                a = F.gelu(z, approximate="tanh")                         # GELU, tanh form; nothing after the last
        return z.permute(0, 4, 1, 2, 3).contiguous()

    def _blocks(self, xa):
        B, _C, T, H, W = xa.shape
        nb = self.block_shots(T, H, W)
        for s in range(0, B, nb):
            chunk = xa[s:s + nb]
            n = chunk.shape[0]
            if n < nb:                                                    # pad: every product has the same shape
                pad = np.zeros((nb,) + chunk.shape[1:], dtype=self.np_dtype)
                pad[:n] = chunk
                chunk = pad
            yield s, n, np.ascontiguousarray(chunk)

    def logits(self, x):
        """Synchronous forward pass: numpy (B, O, T, H, W) of the screen's dtype."""
        t0 = time.time()
        xa = self._check_input(x)
        B, _C, T, H, W = xa.shape
        out = np.empty((B, self.out_channels, T, H, W), dtype=self.np_dtype)
        with torch.no_grad():
            for s, n, chunk in self._blocks(xa):
                xt = torch.from_numpy(chunk).to(self.device)
                z = self._forward_block(xt)
                out[s:s + n] = z[:n].cpu().numpy()
        self.calls += 1
        self.shots += B
        self.seconds += time.time() - t0
        return out

    def launch(self, x):
        """Asynchronous forward pass on the graphics card (the processor: computed at once).  Returns a handle; its
        result() is what logits(x) returns.  The work of a later launch() does not delay the result of an earlier one
        (pinned copies behind an event).  Falls back to the synchronous path if pinned memory is unavailable."""
        if not self.on_gpu:
            return _Done(self.logits(x))
        t0 = time.time()
        xa = self._check_input(x)
        B, _C, T, H, W = xa.shape
        hosts, counts, keep = [], [], []
        try:
            with torch.no_grad():
                for _s, n, chunk in self._blocks(xa):
                    xp = torch.from_numpy(chunk).pin_memory()
                    xd = xp.to(self.device, non_blocking=True)
                    z = self._forward_block(xd)
                    host = torch.empty(z.shape, dtype=self.torch_dtype, pin_memory=True)
                    host.copy_(z, non_blocking=True)
                    hosts.append(host)
                    counts.append(n)
                    keep.extend([xp, xd, z])
                event = torch.cuda.Event()
                event.record()
        except RuntimeError:
            return _Done(self.logits(x))
        self.calls += 1
        self.shots += B
        self.seconds += time.time() - t0
        return _Pending(hosts, counts, event, keep, (B, self.out_channels, T, H, W), self.np_dtype)

    def info(self):
        out = {"device": str(self.device), "on_gpu": self.on_gpu, "dtype": self.dtype_name,
               "cpu_fallback": not self.on_gpu, "weights_sha256": self.weights_sha256, "layers": self.n_layers,
               "cols_bytes": self.cols_bytes, "block_shots_fixed": self._block_fixed,
               "max_block_shots": self.max_block_shots,
               "tf32_probe_exact": self.tf32_probe_exact, "settings": self.settings,
               "calls": self.calls, "shots": self.shots, "seconds_launching_and_waiting": self.seconds,
               "what": "PyTorch port of src/model.py (im2col + torch.matmul per block, bias added after, GELU tanh), "
                       "written from model.py, not from NVIDIA's code; its decisions decide nothing by themselves"}
        if self.on_gpu:
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            out["gpu_name"], _e = _try(lambda: torch.cuda.get_device_name(idx))
            cap, _e = _try(lambda: torch.cuda.get_device_capability(idx))
            out["gpu_capability"] = list(cap) if cap is not None else None
        return out


# ----------------------------------------------------------------------------
# the pipeline on the screen's logits (pipeline.run_network's layout)
# ----------------------------------------------------------------------------

def run_network_screen(screen, dets, d, T, basis, batch=256, keep_logits=0):
    """pipeline.run_network with the screen in place of model.forward: the same dict (dec_packed, pre_L, residual,
    n_dec_on, n_readonly_on, margin_dec, max_dec, n_used_on, margin_used, margin_all, max_used, logits).  logits are
    returned as float64 holding the screen's values exactly."""
    import pipeline                                   # imported here: pymatching is needed only for this helper
    from _util import pack_bits
    dets = np.ascontiguousarray(np.asarray(dets), dtype=np.uint8)
    N = dets.shape[0]
    nvox = 4 * T * d * d
    used = encode.used_voxel_mask(d, T).reshape(-1)
    decm = encode.decision_voxel_mask(d, T, basis).reshape(-1)
    ronly = encode.read_only_voxel_mask(d, T, basis).reshape(-1)
    out = {"dec_packed": np.zeros((N, (nvox + 7) // 8), dtype=np.uint8), "pre_L": np.zeros(N, dtype=np.uint8),
           "residual": np.zeros((N, dets.shape[1]), dtype=np.uint8), "n_dec_on": np.zeros(N, dtype=np.int32),
           "n_readonly_on": np.zeros(N, dtype=np.int32), "margin_dec": np.zeros(N, dtype=np.float64),
           "max_dec": np.zeros(N, dtype=np.float64), "n_used_on": np.zeros(N, dtype=np.int32),
           "margin_used": np.zeros(N, dtype=np.float64), "margin_all": np.zeros(N, dtype=np.float64),
           "max_used": np.zeros(N, dtype=np.float64), "logits": None}
    keep = int(min(max(keep_logits, 0), N))
    if keep:
        out["logits"] = np.zeros((keep, 4, T, d, d), dtype=np.float64)
    for s in range(0, N, int(batch)):
        e = min(N, s + int(batch))
        x = encode.encode(dets[s:e], d, T, basis)
        lg = screen.logits(x).astype(np.float64)
        dec = pipeline.threshold(lg)
        pre_L, res = pipeline.postprocess(dets[s:e], dec, d, T, basis)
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
    return out


# ----------------------------------------------------------------------------
# the comparison with my copy in double precision (PLAN_SESION_4.md section 2)
# ----------------------------------------------------------------------------

def compare_logits(l32, l64, decmask, margin=MARGIN_ACCURATE, near=NEAR_THRESHOLD):
    """Row by row, over the DECISIONS (decmask: bool, 4*T*d*d voxels or shape (4, T, d, d)):
        delta_near     largest |l32 - l64| over the decisions with |l64| < near (0 when there is none)
        n_near         number of such decisions
        delta_all      largest |l32 - l64| over all decisions
        flips_outside  decisions with (l32 >= 0) != (l64 >= 0) and |l32| > margin   (stop the session); a
                       decision whose screen logit is not finite counts here (it cannot be compared)
        flips_inside   the same with |l32| <= margin                                 (information)
        n_nonfinite32  decisions whose screen logit is not finite (NaN or +-inf)
        in_margin32    some decision with |l32| <= margin (inclusive; a non-finite l32 is not inside)
        in_margin64    some decision with |l64| <= margin (inclusive)
        min_abs32      min |l32| over the finite decisions; min_abs64 min |l64| over the decisions
    A non-finite value makes the Deltas of its row non-finite (NaN propagates through max), and violations() counts
    a non-finite Delta as a limit exceeded (review round 2, R1-R1-M2).
    l32 and l64: arrays (N, 4, T, d, d) or (N, 4*T*d*d); l32 may be float32 (converted exactly)."""
    dm = np.asarray(decmask, dtype=bool).reshape(-1)
    N = int(np.asarray(l64).shape[0])
    a = np.asarray(l32).reshape(N, -1)[:, dm].astype(np.float64)
    b = np.asarray(l64, dtype=np.float64).reshape(N, -1)[:, dm]
    if a.shape != b.shape:
        raise ValueError("the two logit arrays have different shapes: %r and %r" % (a.shape, b.shape))
    diff = np.abs(a - b)
    near_mask = np.abs(b) < float(near)
    out = {"n_decisions": int(dm.sum())}
    if a.shape[1] == 0:
        z = np.zeros(N)
        out.update({"delta_near": z, "n_near": np.zeros(N, dtype=np.int64), "delta_all": z,
                    "flips_outside": np.zeros(N, dtype=np.int64), "flips_inside": np.zeros(N, dtype=np.int64),
                    "n_nonfinite32": np.zeros(N, dtype=np.int64),
                    "in_margin32": np.zeros(N, dtype=bool), "in_margin64": np.zeros(N, dtype=bool),
                    "min_abs32": np.full(N, np.inf), "min_abs64": np.full(N, np.inf)})
        return out
    fin = np.isfinite(a)
    # a non-finite screen logit is a decision that differs outside the margin: it cannot be compared with my copy
    flip = ((a >= 0.0) != (b >= 0.0)) | ~fin
    outside = (np.abs(a) > float(margin)) | ~fin
    out.update({
        "delta_near": np.where(near_mask, diff, 0.0).max(axis=1),
        "n_near": near_mask.sum(axis=1).astype(np.int64),
        "delta_all": diff.max(axis=1),
        "flips_outside": (flip & outside).sum(axis=1).astype(np.int64),
        "flips_inside": (flip & ~outside).sum(axis=1).astype(np.int64),
        "n_nonfinite32": (~fin).sum(axis=1).astype(np.int64),
        "in_margin32": (~outside).any(axis=1),
        "in_margin64": (np.abs(b) <= float(margin)).any(axis=1),
        "min_abs32": np.where(fin, np.abs(a), np.inf).min(axis=1),
        "min_abs64": np.abs(b).min(axis=1),
    })
    return out


def violations(cmp, near_limit=DELTA_NEAR_LIMIT, all_limit=DELTA_ALL_LIMIT):
    """Per row: True when the plan's limits are exceeded (Delta_near > 1e-3, Delta_all > 0.01, or a decision whose
    screen logit lies outside the margin differs from double precision).  A Delta that is not finite (a NaN or an
    infinity in either copy) counts as exceeding its limit: NaN > limit is False, so it is tested apart (review
    round 2, R1-R1-M2)."""
    dn = np.asarray(cmp["delta_near"], dtype=np.float64)
    da = np.asarray(cmp["delta_all"], dtype=np.float64)
    return ((dn > float(near_limit)) | (da > float(all_limit)) | ~np.isfinite(dn) | ~np.isfinite(da)
            | (np.asarray(cmp["flips_outside"]) > 0))


def first_differences(l32, l64, decmask, margin=MARGIN_ACCURATE, shape=None, limit=10):
    """For one row: up to `limit` decisions that differ between the screen and double precision, as
    [{"voxel": [c, t, i, j], "l32": ..., "l64": ..., "outside_margin": bool}] (the largest |difference| first when
    no decision differs)."""
    dm = np.asarray(decmask, dtype=bool).reshape(-1)
    a = np.asarray(l32).reshape(-1).astype(np.float64)
    b = np.asarray(l64, dtype=np.float64).reshape(-1)
    idx = np.flatnonzero(dm & ((a >= 0.0) != (b >= 0.0)))
    if len(idx) == 0:
        cand = np.flatnonzero(dm)
        idx = cand[np.argsort(-np.abs(a[cand] - b[cand]))]
    out = []
    for f in idx[:int(limit)]:
        vox = list(int(v) for v in np.unravel_index(int(f), shape)) if shape is not None else [int(f)]
        out.append({"voxel": vox, "l32": float(a[f]), "l64": float(b[f]), "outside_margin": bool(abs(a[f]) > margin)})
    return out


def delta_summary(values):
    """{n, largest, q999, median} of an array of Delta values (NaN ignored)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "largest": None, "q999": None, "median": None}
    return {"n": int(v.size), "largest": float(v.max()), "q999": float(np.quantile(v, 0.999)),
            "median": float(np.median(v))}


def port_zero_syndrome(screen, d, T, basis):
    """Stop rule 2 on the port: the all-zero syndrome through the screen; the decisions equal to 1.  'non_finite'
    counts the screen logits (all voxels) that are not finite: a NaN would never count as a decision equal to 1, so
    the caller treats any of them as a disagreement of the port (exit 15), not as a pass of rule 2 (review round 2,
    R1-R1-M2).  The largest / smallest values are taken over the finite decision logits (None when there is none)."""
    h = (d * d - 1) // 2
    x = encode.encode(np.zeros((1, 2 * T * h), dtype=np.uint8), d, T, basis)
    lg = screen.logits(x).astype(np.float64).reshape(-1)
    decm = encode.decision_voxel_mask(d, T, basis).reshape(-1)
    ld = lg[decm]
    fd = ld[np.isfinite(ld)]
    return {"n_decisions_on": int((ld >= 0.0).sum()),
            "largest_decision_logit": float(fd.max()) if fd.size else None,
            "smallest_abs_decision_logit": float(np.abs(fd).min()) if fd.size else None,
            "non_finite": int((~np.isfinite(lg)).sum()), "non_finite_decisions": int((~np.isfinite(ld)).sum())}


def my_copy_logits(net, x):
    """The reference: model.forward(net, x, 'f64') in model.py's own batches (my numpy copy, double precision)."""
    return model.forward_batched(net, x, mode="f64")
