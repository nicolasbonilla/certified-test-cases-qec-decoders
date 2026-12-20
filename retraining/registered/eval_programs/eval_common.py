# -*- coding: utf-8 -*-
"""
eval_common.py -- shared pieces of the evaluation programs of the frozen plan v3 (sha256 bfac9242...cdd23).
Reuses the audit's validated modules (release/src) unchanged: circuit, encode, model, pipeline, screen_torch,
certify_interval, exact_matching.

  load_eval_net(path)      the model to evaluate: our model.load_net, then every weight rounded to fp16 (plan §1: the
                           primary evaluation is on fp16-rounded EMA weights; eval_fp16.round_net_fp16).  Returns
                           (net, info) with the file sha256 and the sha256 of the rounded weights.
  Evaluator                pipeline outputs for many shots, f64-EXACT decisions: a GPU engine (default 'cudnn': our
                           network ported to torch Conv3d, float32, TF32 off; or 'screen': the audit's validated 32-bit
                           screen, slower) gives logits; every shot whose smallest |logit| over the decision voxels is
                           below tau = 1e-3 is recomputed by model.forward in f64.  Each run calibrates on a sample
                           (max |logit_engine - logit_f64| must be < tau/4, else it refuses) and checks agreement of
                           the outputs with pure f64; without a GPU, f64 throughout.
  matchers(d, T, basis, p) the runner's matcher (pipeline.build_matcher on circuit.build_circuit), cached.
"""
from __future__ import annotations

import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HYB_TAU = 1e-3   # f64 recomputation below this |logit| (the audit's validated Delta_near limit of the screen)


def setup_paths(src, prep=None):
    for p in (src, prep, HERE):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_eval_net(path):
    import numpy as np
    import model as M
    import eval_fp16
    net = M.load_net(path, require_release_shape=True)
    rn = eval_fp16.round_net_fp16(net)
    h = hashlib.sha256()
    for l in rn.layers:
        h.update(np.ascontiguousarray(l.W).tobytes())
        h.update(np.ascontiguousarray(l.b).tobytes())
    return rn, {"file": os.path.basename(path), "file_sha256": sha256_file(path),
                "fp16_rounded_weights_sha256": h.hexdigest(), "was_fp16_exact": bool(net.is_fp16_exact())}


_MT = {}


def matcher(d, T, basis, p):
    import circuit as C
    import pipeline as P
    key = (int(d), int(T), basis, str(p))
    if key not in _MT:
        _MT[key] = P.build_matcher(C.build_circuit(int(d), int(T), basis, p=float(p)))[0]
    return _MT[key]


def correlated_decode(d, basis, p, dets):
    """§11 optional: two-pass correlated PyMatching (PyMatching 2.4.0) on the runner's detector error model."""
    import numpy as np
    import pymatching
    import circuit as C
    key = ("corr", int(d), basis, str(p))
    if key not in _MT:
        dem = C.dem_for_matching(C.build_circuit(int(d), int(d), basis, p=float(p)))
        _MT[key] = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    pred = _MT[key].decode_batch(np.ascontiguousarray(dets, dtype=np.uint8), enable_correlations=True)
    return np.asarray(pred)[:, 0].astype(np.uint8)


class CudnnPort(object):
    """Fast port of OUR network (model.Net, fp16-rounded weights) to torch.nn.Conv3d (cuDNN), float32, TF32 off,
    cuDNN deterministic: cross-correlation with kernel axes (round, row, column), zero padding 1, GELU (tanh form)
    between layers, as model.conv3d_same / model.forward.  Its logits are NOT the reference: Evaluator recomputes in
    f64 every shot whose smallest |logit| over the decision voxels is below tau, and checks on a calibration sample that
    max |logit_port - logit_f64| < tau / 10 (else it refuses)."""

    def __init__(self, net, device="cuda"):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        layers = []
        for k, l in enumerate(net.layers):
            c = torch.nn.Conv3d(l.in_ch, l.out_ch, 3, padding=1)
            c.weight.data = torch.from_numpy(l.W.astype("float32"))
            c.bias.data = torch.from_numpy(l.b.astype("float32"))
            layers.append(c)
            if k < len(net.layers) - 1:
                layers.append(torch.nn.GELU(approximate="tanh"))
        self.m = torch.nn.Sequential(*layers).to(device).eval()
        self.device = device

    def logits(self, x):
        import numpy as np
        import torch
        with torch.no_grad():
            return self.m(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)).double().cpu().numpy()


def run_network_port(port, dets, d, T, basis, batch=1024):
    import numpy as np
    import encode
    import pipeline as P
    decm = encode.decision_voxel_mask(d, T, basis).reshape(-1)
    N = dets.shape[0]
    out = {"pre_L": np.zeros(N, np.uint8), "residual": np.zeros(dets.shape, np.uint8), "n_dec_on": np.zeros(N, np.int32),
           "margin_dec": np.zeros(N, np.float64)}
    for s in range(0, N, batch):
        e = min(N, s + batch)
        lg = port.logits(encode.encode(dets[s:e], d, T, basis))
        dec = P.threshold(lg)
        pre_L, res = P.postprocess(dets[s:e], dec, d, T, basis)
        flat = lg.reshape(e - s, -1)
        out["pre_L"][s:e], out["residual"][s:e] = pre_L, res
        out["n_dec_on"][s:e] = dec.reshape(e - s, -1)[:, decm].sum(axis=1)
        out["margin_dec"][s:e] = np.abs(flat[:, decm]).min(axis=1)
    return out


class Evaluator(object):
    """engine: 'cudnn' (default with a GPU; CudnnPort + f64 recomputation below TAU), 'screen' (the audit's 32-bit
    screen, slow: ~1,100 sets/s on a T4) or 'f64' (CPU)."""

    def __init__(self, net, use_gpu=True, engine="cudnn", tau=1e-3):
        self.net = net
        self.engine = "f64"
        self.port = None
        self.tau = float(tau)
        self.n_f64_rechecks = 0
        self.n_shots = 0
        self.calibration = None
        if use_gpu:
            try:
                if engine == "screen":
                    import screen_torch          # first: it sets CUBLAS_WORKSPACE_CONFIG before torch starts cuBLAS
                import torch
                if torch.cuda.is_available():
                    if engine == "screen":
                        self.port = screen_torch.TorchScreen(net, device="cuda", require_gpu=True)
                    else:
                        self.port = CudnnPort(net)
                    self.engine = engine
            except Exception as exc:  # noqa: BLE001
                self.engine_error = "%s: %s" % (type(exc).__name__, exc)

    def calibrate(self, dets, d, T, basis):
        """max |logit_engine - logit_f64| over the decision voxels of the given shots; refuses if >= tau / 10."""
        import numpy as np
        import encode
        import model as M
        if self.port is None:
            return None
        x = encode.encode(np.ascontiguousarray(dets, dtype=np.uint8), d, T, basis)
        decm = encode.decision_voxel_mask(d, T, basis).reshape(-1)
        l64 = M.forward_batched(self.net, x, mode="f64").reshape(len(x), -1)[:, decm]   # batched: memory at d >= 13
        le = np.concatenate([self.port.logits(x[i:i + 256]) for i in range(0, len(x), 256)]).reshape(len(x), -1)[:, decm]
        mx = float(np.abs(le - l64).max())
        self.calibration = {"shots": int(len(x)), "max_abs_delta": mx, "tau": self.tau, "ok": mx < self.tau / 4.0}
        if not self.calibration["ok"]:
            raise SystemExit("REFUSED: engine %s differs from f64 by %g >= tau/4" % (self.engine, mx))
        return self.calibration

    def run(self, dets, d, T, basis):
        """dict: pre_L, residual, n_dec_on, margin_dec (f64-exact decisions)."""
        import numpy as np
        import pipeline as P
        dets = np.ascontiguousarray(np.asarray(dets), dtype=np.uint8)
        self.n_shots += dets.shape[0]
        if self.port is None:
            r = P.run_network(self.net, dets, d, T, basis, mode="f64")
            return {k: r[k] for k in ("pre_L", "residual", "n_dec_on", "margin_dec")}
        if self.engine == "screen":
            import screen_torch
            r = screen_torch.run_network_screen(self.port, dets, d, T, basis, batch=2048)
            out = {k: r[k].copy() for k in ("pre_L", "residual", "n_dec_on", "margin_dec")}
        else:
            out = run_network_port(self.port, dets, d, T, basis)
        low = np.flatnonzero(out["margin_dec"] < self.tau)
        if len(low):
            self.n_f64_rechecks += len(low)
            r64 = P.run_network(self.net, dets[low], d, T, basis, mode="f64")
            for k in out:
                out[k][low] = r64[k]
        return out

    def agreement_check(self, dets, d, T, basis):
        """Hybrid vs pure f64 on the given shots: number of shots whose pre_L, residual or decision count differ."""
        import numpy as np
        import pipeline as P
        cal = self.calibrate(dets, d, T, basis)
        h = self.run(dets, d, T, basis)
        f = P.run_network(self.net, np.ascontiguousarray(dets, dtype=np.uint8), d, T, basis, mode="f64")
        bad = (h["pre_L"] != f["pre_L"]) | (h["residual"] != f["residual"]).any(axis=1) | (h["n_dec_on"] != f["n_dec_on"])
        return {"shots": int(len(bad)), "differ": int(bad.sum()), "engine": self.engine, "calibration": cal}


def pipeline_outcomes(ev, dets, obs, d, T, basis, ps):
    """Per p: pipeline wrong, PyMatching alone wrong, fallback (A0+W rule: residual <= 1 event -> PyMatching alone)
    wrong; plus n_dec_on, residual weights.  All arrays over the shots."""
    import numpy as np
    import pipeline as P
    r = ev.run(dets, d, T, basis)
    rw = r["residual"].sum(axis=1)
    out = {"n_dec_on": r["n_dec_on"], "residual_events": rw, "raw_events": np.asarray(dets).sum(axis=1),
           "margin_dec": r["margin_dec"], "pre_L": r["pre_L"], "residual": r["residual"]}
    for p in ps:
        mt = matcher(d, T, basis, p)
        fin = (r["pre_L"] ^ P.pm_decode(mt, r["residual"])).astype(np.uint8)
        pm = P.pm_decode(mt, dets)
        out["pipe_wrong_" + p] = fin != obs
        out["pm_wrong_" + p] = pm != obs
        out["w_wrong_" + p] = np.where(rw <= 1, pm != obs, fin != obs)
    return out
