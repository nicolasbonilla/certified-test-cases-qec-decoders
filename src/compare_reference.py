#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_reference.py -- stop rules 1 and 2: the researcher's own pipeline against the dump
written by reference_dump.py (NVIDIA's code).  No PyTorch and no NVIDIA code are imported.

STOP RULE 1, FINAL TEXT (REGLAS_DE_PARADA.md, block "Segundo cambio").  Two parts; each model
must pass both on at least --min-exact-shots shots (10,000).
  1a  EXACT TIER (no margin).  NVIDIA's model class, loader, post-processing and matcher,
      computing in double precision (variant fp64).  My pipeline must give the same circuit,
      the same network inputs ON EVERY SHOT, the same value of every decision, the same
      residual syndromes, pre_L and final predictions.  One difference stops (there is no
      exception for double-precision ties).  Fewer shots than required, or an incomplete fp64
      run, stops.
  1b  DEPLOYED TIER.  NVIDIA's program exactly as shipped on a graphics card (16-bit floating
      point), in both of its modes (torch.compile on and off): the two hooked variants of the
      dump and the two runs of NVIDIA's unmodified program, on the same shots.
        case      one shot.
        decision  one output voxel of one shot that changes the result of NVIDIA's program
                  (encode.decision_voxel_mask): 2,097 per shot at d = 9, 6,409 at d = 13.
                  The d*d voxels per shot that NVIDIA's code reads without effect (81 / 169)
                  are compared and reported; they neither count nor stop.
        margin    MARGIN_SAFETY (2) x the largest |NVIDIA 16-bit output - my double-precision
                  output| over the CALIBRATION decisions (other seed than the test shots)
                  whose double-precision output in my copy is within NEAR_THRESHOLD (1) of the
                  threshold, pooled per model and distance.  It is written to margins.json
                  BEFORE any test shot is compared (pass A below).  The largest difference
                  over ALL calibration decisions must be below MAX_DIFF_LIMIT (0.5): hard stop.
        stops if  a decision whose double-precision output is outside the margin differs from
                  NVIDIA's, or NVIDIA's result (residual, prediction) differs from mine on a
                  shot that has no decision inside the margin.
        cap       the decisions inside the margin are counted per decision and per shot; more
                  than 1 per 10,000 decisions of a model -> exit code 5 (the session then
                  finishes the comparisons of both models and skips the fault scan).
        INCOMPLETE, not PASS, when one of NVIDIA's two modes or one of the two unmodified runs
                  did not run, did not cover every test shot, covers fewer shots than
                  required, or is not confirmed (the compiled hooked run must be recorded by
                  the dump as wrapped by torch.compile after the warm-up call; each unmodified
                  run must be confirmed by NVIDIA's own log line) -> exit code 7.
STOP RULE 2: the all-zero syndrome (auxiliary shot 0 of the dump) must produce no decision
equal to 1, in NVIDIA's own module (fp64 and deployed variants) and in my copy.  A 1 on a
voxel that cannot change the result is reported only.  The summary gives rule 2 as PASS only
when the zero syndrome was examined for every case and basis; a run that stopped earlier says
NOT CHECKED or PARTLY CHECKED.

Order of work.  A HARD check stops at the first failure with a precise message.
  pass A, every case and basis (cheap; no test-shot decision is compared):
    1 circuit  2 error model  3 maps  4 network inputs on EVERY shot
    5 PyMatching alone on the raw shots
    6 per variant: my post-processing and my matcher on NVIDIA's own decisions reproduce
      NVIDIA's residual, pre_L and predictions; decisions == (logits >= 0)
    7 stop rule 2 on NVIDIA's module and on my copy
    8 exact tier on the auxiliary shots; calibration statistics of the deployed variants
  margins fixed and written (margins.json); the 0.5 check
  pass B, every case and basis (long: my double-precision forward pass on every test shot;
  its results are cached per case and basis, so an interrupted run does not redo them):
    9 exact tier on the test shots                                         (rule 1a)
   10 deployed tier: decisions, residuals, predictions against the margin  (rule 1b)
   11 NVIDIA's unmodified program (both compile settings)                  (rule 1b)
   12 information: fp32, compiled against eager, my fp16 emulation
  cap of rule 1b; table; compare_summary.json

Exit codes:
  0  rule 1a and rule 1b passed, cap respected, rule 2 passed, nothing missing
  1  HARD failure: rule 1a or rule 1b violated, or a structural check failed
  2  usage or input error
  3  rules passed, with flags that are information only: read the table
  4  STOP RULE 2 fired
  5  rule 1b cap exceeded (too many decisions inside the margin); no hard failure
  6  rule 1a passed but rule 1b could NOT be evaluated: the dump holds no run in NVIDIA's
     deployed arithmetic (no graphics card)
  7  rule 1a passed, nothing failed, but rule 1b is INCOMPLETE (see above): rule 1 is not passed
With --smoke (tiny dump at d = 3 used only to exercise the code) rules 1b, 2 and the cap
are reported but not enforced, and no minimum number of shots is required.  A smoke run
evaluates no stop rule: its summary gives every rule as NOT APPLICABLE and keeps what the
same checks saw on the smoke shots apart ("smoke_checks"), in words that are not verdicts.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import types

import numpy as np
import stim

import circuit
import encode
import model
import pipeline
from _util import (code_fingerprint, log, package_versions, parse_str_list, parse_weights_arg,
                   read_json, save_npz, sha256_array, sha256_text, unpack_bits, write_json)

(EXIT_OK, EXIT_HARD, EXIT_USAGE, EXIT_SOFT, EXIT_RULE2, EXIT_CAP, EXIT_NO_DEPLOYED,
 EXIT_INCOMPLETE) = 0, 1, 2, 3, 4, 5, 6, 7
# Tolerance of the exact tier on logits.  Two double-precision evaluations of the same network
# differ by rounding in the order of summation (~1e-12 on a logit).  A structural mistake (wrong
# axis, padding, activation) gives differences of order 1.  1e-6 separates the two widely.
# REGLAS_DE_PARADA.md names this check among the precisions of 16-11-2026, as one that is stricter
# than the rule (which lists inputs, decisions, residuals and predictions); it covers every shot.
LOGIT_ATOL = 1e-6
LOGIT_RTOL = 1e-6
# Only used to DESCRIBE a decision that differs in the exact tier (is my logit within this of the
# threshold?).  The final rule has no exception for ties: such a difference stops like any other.
EXACT_TIE_EPS = 1e-9
# NVIDIA's decision rule: logit >= THRESHOLD on every channel (th_data = th_syn = 0.0).
THRESHOLD = 0.0
# Rule 1b: margin = MARGIN_SAFETY x the largest calibration difference over the calibration decisions
# with |my output - threshold| < NEAR_THRESHOLD; hard stop unless the largest difference over ALL
# calibration decisions is < MAX_DIFF_LIMIT; cap = 1 decision in CAP_ONE_IN.
MARGIN_SAFETY = 2.0
NEAR_THRESHOLD = 1.0
MAX_DIFF_LIMIT = 0.5
CAP_ONE_IN = 10000
DEPLOYED = ("asshipped", "asshipped_nocompile")
DEPLOYED_COMPILE = {"asshipped": True, "asshipped_nocompile": False}
RUNNERS = (("compile1", "asshipped"), ("compile0", "asshipped_nocompile"))
RUNNER_COMPILE = {"compile1": True, "compile0": False}
# The four runs of NVIDIA's program that rule 1b needs, per model: both modes through the hooked
# driver loop (decisions and logits) and both modes of the unmodified program.
REQUIRED_RUNS = ("asshipped", "asshipped_nocompile", "runner_compile1", "runner_compile0")
_MINE_KEYS = ("dec_packed", "pre_L", "residual", "n_dec_on", "n_readonly_on", "margin_dec", "max_dec",
              "n_used_on", "margin_used", "margin_all", "max_used", "logits", "pm_residual", "final")


class HardFailure(Exception):
    pass


class Rule2Failure(Exception):
    pass


class Report(object):
    def __init__(self):
        self.rows = []
        self.soft = []
        self.notes = []

    def row(self, case, basis, tier, check, n, bad, detail, verdict):
        self.rows.append((case, basis, tier, check, n, bad, detail, verdict))
        log("%-9s %s/%s [%s] %s: n=%s mismatches=%s %s" % (verdict, case, basis, tier, check, n, bad, detail))

    def note(self, text):
        self.notes.append(text)
        log("NOTE      " + text)

    def soft_flag(self, text):
        self.soft.append(text)
        log("FLAG      " + text)

    def table(self):
        head = ("case", "basis", "tier", "check", "n", "mismatch", "detail", "verdict")
        rows = [head] + [tuple(str(v) for v in r) for r in self.rows]
        widths = [max(len(r[k]) for r in rows) for k in range(len(head))]
        lines = []
        for i, r in enumerate(rows):
            lines.append("  ".join(r[k].ljust(widths[k]) for k in range(len(head))).rstrip())
            if i == 0:
                lines.append("  ".join("-" * widths[k] for k in range(len(head))))
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _masks(d, T, basis):
    """(used, decision, read-only) flat boolean masks over the 4*T*d*d output voxels.
    encode.decision_voxel_mask asserts 2,097 decisions per shot at d = T = 9 and 6,409 at
    d = T = 13; encode.read_only_voxel_mask asserts 81 and 169."""
    used = encode.used_voxel_mask(d, T).reshape(-1)
    dec = encode.decision_voxel_mask(d, T, basis).reshape(-1)
    ro = encode.read_only_voxel_mask(d, T, basis).reshape(-1)
    if (dec & ~used).any() or (dec & ro).any() or not np.array_equal(dec | ro, used):
        raise AssertionError("the decision, read-only and used voxel masks are inconsistent at d=%d T=%d %s"
                             % (d, T, basis))
    return used, dec, ro


def _first_instruction_difference(a, b):
    la, lb = list(a.flattened()), list(b.flattened())
    for k in range(min(len(la), len(lb))):
        if la[k] != lb[k]:
            return k, str(la[k]), str(lb[k])
    if len(la) != len(lb):
        return min(len(la), len(lb)), "<%d instructions in total>" % (len(la),), "<%d instructions in total>" % (len(lb),)
    return -1, "<identical when flattened: only the loop structure differs>", ""


def _voxel_text(flat_index, T, d, dec_flat, used_flat):
    c, t, i, j = np.unravel_index(int(flat_index), (4, T, d, d))
    if dec_flat[int(flat_index)]:
        kind = "decision"
    elif used_flat[int(flat_index)]:
        kind = "read without effect"
    else:
        kind = "never read"
    return "(ch %d, round %d, row %d, col %d, %s)" % (int(c), int(t), int(i), int(j), kind)


def _fmt_of(st):
    dt = str(st.get("logits_dtype", ""))
    if "bfloat16" in dt:
        return "bf16"
    if "float16" in dt:
        return "fp16"
    if "float32" in dt:
        return "f32"
    if "float64" in dt:
        return "f64"
    return None


def _load_variant(bdir, name, st, T, d, ndet):
    """Arrays of one variant of the dump: {'st', 'test': {...}, 'aux': {...}}; shapes checked."""
    vd = os.path.join(bdir, name)
    nvox = 4 * T * d * d
    nbytes = (nvox + 7) // 8

    def load(fn):
        path = os.path.join(vd, fn)
        if not os.path.isfile(path):
            raise HardFailure("variant %s: the dump lacks %s" % (name, path))
        return np.load(path)

    out = {"st": st}
    for label, prefix, n in (("test", "", int(st["n_shots"])), ("aux", "aux_", int(st["n_aux"]))):
        s = {
            "n": n,
            "dec_packed": load(prefix + "decisions_packed.npy"),
            "residual": load(prefix + "residual.npy").astype(np.uint8),
            "pre_L": load(prefix + "preL.npy").reshape(-1).astype(np.uint8),
            "pm": load(prefix + "pm_residual_pred.npy").reshape(-1).astype(np.uint8),
            "final": load(prefix + "final_pred.npy").reshape(-1).astype(np.uint8),
            "logits": load("logits_first.npy" if label == "test" else "aux_logits.npy"),
        }
        if s["dec_packed"].shape != (n, nbytes):
            raise HardFailure("variant %s (%s): decisions have shape %r, expected %r"
                              % (name, label, s["dec_packed"].shape, (n, nbytes)))
        for key in ("pre_L", "pm", "final"):
            if s[key].shape != (n,):
                raise HardFailure("variant %s (%s): %s has shape %r, expected (%d,)" % (name, label, key, s[key].shape, n))
        if s["residual"].shape != (n, ndet):
            raise HardFailure("variant %s (%s): residual has shape %r, expected %r"
                              % (name, label, s["residual"].shape, (n, ndet)))
        if s["logits"].ndim != 5 or s["logits"].shape[1:] != (4, T, d, d):
            raise HardFailure("variant %s (%s): logits have shape %r" % (name, label, s["logits"].shape))
        if label == "aux" and s["logits"].shape[0] != n:
            raise HardFailure("variant %s: the dump must hold the logits of every auxiliary shot" % (name,))
        if label == "test" and s["logits"].shape[0] < (n if name == "fp64" else 1):   # fp64: every shot (1e-6 check)
            raise HardFailure("variant %s: the dump holds the logits of only %d of its %d test shots" % (name, s["logits"].shape[0], n))
        out[label] = s
    return out


def _check_inputs(case, basis, label, path, dets, d, T):
    """Rule 1a: the network input NVIDIA's code built must equal mine on EVERY shot of the set
    (not on a sample).  Returns the sorted list of distinct values of NVIDIA's tensor."""
    n = int(dets.shape[0])
    if not os.path.isfile(path):
        raise HardFailure("INPUT TENSORS %s/%s (%s shots): the dump has no %s; rule 1a compares the network "
                          "inputs on every shot" % (case, basis, label, os.path.basename(path)))
    ref_x = np.load(path, mmap_mode="r")
    want = (n, 4, T, d, d)
    if tuple(ref_x.shape) != want:
        raise HardFailure("INPUT TENSORS %s/%s (%s shots): the dump holds network inputs of shape %r, expected %r; "
                          "rule 1a compares the network inputs on every shot, not on a sample"
                          % (case, basis, label, tuple(ref_x.shape), want))
    values = set()
    for lo in range(0, n, 2000):
        hi = min(n, lo + 2000)
        mine_x = encode.encode(dets[lo:hi], d, T, basis)
        blk = np.asarray(ref_x[lo:hi])
        if not np.array_equal(mine_x, blk):
            idx = np.argwhere(mine_x != blk)[0]
            raise HardFailure("INPUT TENSOR MISMATCH %s/%s (%s shots): first difference at [shot, channel, round, "
                              "row, col] = %r: mine %r, NVIDIA %r"
                              % (case, basis, label, [lo + int(idx[0])] + [int(q) for q in idx[1:]],
                                 float(mine_x[tuple(idx)]), float(blk[tuple(idx)])))
        values.update(float(q) for q in np.unique(blk))
    return sorted(values)


def _check_on_nvidia_decisions(case, basis, name, label, dets, ref, matcher, d, T, nvox, h):
    """My post-processing applied to NVIDIA's own decisions must reproduce NVIDIA's residual and
    pre_L; my matcher on NVIDIA's residual must reproduce NVIDIA's prediction; NVIDIA's final
    prediction must be pre_L XOR that prediction; the decisions must be (logits >= 0)."""
    n = ref["n"]
    tag = "%s/%s variant %s (%s shots)" % (case, basis, name, label)
    for lo in range(0, n, 2000):
        hi = min(n, lo + 2000)
        dec_ref = unpack_bits(ref["dec_packed"][lo:hi], nvox).reshape(hi - lo, 4, T, d, d)
        pre_m, res_m = pipeline.postprocess(dets[lo:hi], dec_ref, d, T, basis)
        if not np.array_equal(pre_m, ref["pre_L"][lo:hi]):
            s = lo + int(np.flatnonzero(pre_m != ref["pre_L"][lo:hi])[0])
            raise HardFailure("POST-PROCESSING MISMATCH %s: pre_L computed from NVIDIA's own decisions differs "
                              "from NVIDIA's pre_L (first: shot %d)" % (tag, s))
        if not np.array_equal(res_m, ref["residual"][lo:hi]):
            rows = np.flatnonzero((res_m != ref["residual"][lo:hi]).any(axis=1))
            cols = np.flatnonzero(res_m[rows[0]] != ref["residual"][lo:hi][rows[0]])
            raise HardFailure("POST-PROCESSING MISMATCH %s: residual computed from NVIDIA's own decisions differs "
                              "on %d shots; first: shot %d, detectors %r (group = detector // %d)"
                              % (tag, len(rows), lo + int(rows[0]), cols[:12].tolist(), h))
    pm_m = pipeline.pm_decode(matcher, ref["residual"])
    bad = int((pm_m != ref["pm"]).sum())
    if bad:
        raise HardFailure("MATCHER MISMATCH %s: my PyMatching on NVIDIA's residual differs on %d of %d shots"
                          % (tag, bad, n))
    if not np.array_equal(ref["pre_L"] ^ ref["pm"], ref["final"]):
        raise HardFailure("%s: NVIDIA's final prediction is not pre_L XOR PyMatching(residual)" % (tag,))
    k = int(ref["logits"].shape[0])
    for lo in range(0, k, 2000):
        hi = min(k, lo + 2000)
        thr = pipeline.threshold(ref["logits"][lo:hi].astype(np.float64)).reshape(hi - lo, nvox)
        if not np.array_equal(thr, unpack_bits(ref["dec_packed"][lo:hi], nvox)):
            raise HardFailure("%s: NVIDIA's decisions are not (logits >= 0.0) on every voxel "
                              "(shots %d..%d)" % (tag, lo, hi - 1))


def _classify_diffs(dec_ref, dec_mine, logits_mine, count_flat, eps, nvox, limit=20, ro_flat=None):
    """Voxels where two packed arrays of thresholded outputs differ.  count_flat marks the voxels
    that COUNT (the decisions of stop rule 1); ro_flat the voxels NVIDIA's code reads although
    they cannot change its result.  With L = my double-precision logit of the voxel:
      'out'        a counting voxel with |L| > eps      (outside the margin eps)
      'in'         a counting voxel with |L| <= eps     (inside the margin eps)
      'read_only'  a voxel of ro_flat                   (reported; never counts, never stops)
      'unread'     any other voxel                      (NVIDIA's code never reads it)"""
    x = np.bitwise_xor(dec_ref, dec_mine)
    rows = np.flatnonzero(x.any(axis=1))
    if ro_flat is None:
        ro_flat = np.zeros(nvox, dtype=bool)
    n_out = n_in = n_ro = n_unread = 0
    shots_out, shots_in, shots_ro, examples, examples_in = [], [], [], [], []
    for s in rows:
        bits = np.flatnonzero(np.unpackbits(x[s:s + 1], axis=1, count=nvox)[0])
        lg = logits_mine[s].reshape(-1)[bits]
        counts = count_flat[bits]
        ro = ro_flat[bits] & ~counts
        far = np.abs(lg) > eps
        out = counts & far
        inn = counts & ~far
        n_out += int(out.sum())
        n_in += int(inn.sum())
        n_ro += int(ro.sum())
        n_unread += int((~counts & ~ro).sum())
        if out.any():
            shots_out.append(int(s))
        elif inn.any():
            shots_in.append(int(s))
        if ro.any():
            shots_ro.append(int(s))
        for f, l, o, i in zip(bits, lg, out, inn):
            if o and len(examples) < limit:
                examples.append((int(s), int(f), float(l)))
            if i and len(examples_in) < limit:
                examples_in.append((int(s), int(f), float(l)))
    return {"n_out": n_out, "n_in": n_in, "n_read_only": n_ro, "n_unread": n_unread,
            "shots_out": shots_out, "shots_in": shots_in, "shots_read_only": shots_ro,
            "examples": examples, "examples_in": examples_in, "n_shots_differing": int(len(rows))}


def _count_within(logits, mask_flat, eps, chunk=1000):
    """Per shot: number of voxels of mask_flat with |logit| <= eps.  logits: (N, 4, T, d, d) double."""
    n = logits.shape[0]
    out = np.zeros(n, dtype=np.int64)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        a = np.abs(logits[lo:hi].reshape(hi - lo, -1)[:, mask_flat])
        out[lo:hi] = (a <= eps).sum(axis=1)
    return out


def _mine(S, tag, net, matcher, dets, d, T, basis):
    """My pipeline in double precision on these shots, with every logit kept; cached on disk."""
    fp = sha256_text("|".join([S.code_fp, str(net.sha256), sha256_array(dets), str(d), str(T), basis, "f64-v2"]))
    path = os.path.join(S.cache_dir, tag + ".npz")
    if os.path.isfile(path):
        try:
            z = np.load(path, allow_pickle=False)
            if str(z["fingerprint"]) == fp:
                out = dict((k, z[k]) for k in _MINE_KEYS)
                log("    my double-precision results for %s: read from the cache (%d shots)" % (tag, dets.shape[0]))
                return out
            log("    cache %s belongs to other code or data: recomputed" % (path,))
        except Exception as exc:
            log("    cache %s unreadable (%r): recomputed" % (path, exc))
    t0 = time.time()
    state = {"last": t0}

    def progress(done, total):
        now = time.time()
        if now - state["last"] > 30.0 or done == total:
            state["last"] = now
            log("    my double-precision forward pass (%s): %d / %d shots, %.4f s per shot"
                % (tag, done, total, (now - t0) / max(1, done)))

    out = pipeline.run_pipeline(net, matcher, dets, d, T, basis, mode="f64", batch=S.args.batch,
                                keep_logits=dets.shape[0], progress=progress)
    S.seconds_forward += time.time() - t0
    S.shots_forward += int(dets.shape[0])
    save_npz(path, fingerprint=np.array(fp), **dict((k, out[k]) for k in _MINE_KEYS))
    return out


def _examples_text(examples, T, d, dec_flat, used_flat, extra=None):
    lines = []
    for s, f, l in examples:
        more = ""
        if extra is not None and s < extra.shape[0]:
            more = "  NVIDIA logit %+.9g" % (float(extra[s].reshape(-1)[f]),)
        lines.append("      shot %d voxel %s  my double-precision logit %+.9g%s"
                     % (s, _voxel_text(f, T, d, dec_flat, used_flat), l, more))
    return "\n".join(lines)


def _exact_check(rep, case, basis, label, ref, mine, T, d, nvox, dec_flat, used_flat):
    """Rule 1a on one set of shots: logits (structural tolerance), every decision, residual
    syndromes, pre_L and final predictions.  Any difference raises HardFailure; a decision that
    differs at a double-precision tie stops like any other (the rule has no exception).
    Differences on voxels that are not decisions are reported and do not stop.
    Returns the number of shots that passed (all of them, when the function returns)."""
    n = ref["n"]
    ro_flat = used_flat & ~dec_flat
    dec_per_shot = int(dec_flat.sum())
    k = int(min(ref["logits"].shape[0], n))
    ref_lg = ref["logits"][:k].astype(np.float64)
    my_lg = mine["logits"][:k]
    diff = np.abs(my_lg - ref_lg)
    tol = LOGIT_ATOL + LOGIT_RTOL * np.abs(ref_lg)
    n_bad = int((diff > tol).sum())
    if n_bad:
        f = int(np.argmax(diff - tol))
        s, rest = divmod(f, nvox)
        raise HardFailure(
            "LOGIT MISMATCH %s/%s exact tier (%s shots): %d of %d logits differ by more than %g + %g*|logit|; "
            "largest: shot %d voxel %s: mine %.15g, NVIDIA fp64 %.15g"
            % (case, basis, label, n_bad, diff.size, LOGIT_ATOL, LOGIT_RTOL, s,
               _voxel_text(rest, T, d, dec_flat, used_flat),
               float(my_lg.reshape(-1)[f]), float(ref_lg.reshape(-1)[f])))
    rep.row(case, basis, "fp64", "%s: logits (tolerance %g + %g*|x|)" % (label, LOGIT_ATOL, LOGIT_RTOL), diff.size, 0,
            "max |difference| = %.3e over %d shots" % (float(diff.max()), k), "IDENTICAL")
    cls = _classify_diffs(ref["dec_packed"], mine["dec_packed"][:n], mine["logits"], dec_flat, EXACT_TIE_EPS, nvox,
                          ro_flat=ro_flat)
    n_dec_diff = cls["n_out"] + cls["n_in"]
    if n_dec_diff:
        raise HardFailure(
            "DECISION MISMATCH %s/%s exact tier (%s shots): %d decisions differ in %d of %d shots; %d of them have "
            "|my logit| <= %g (double-precision ties: the rule makes no exception for them, one difference stops)\n%s"
            % (case, basis, label, n_dec_diff, len(cls["shots_out"]) + len(cls["shots_in"]), n, cls["n_in"],
               EXACT_TIE_EPS,
               _examples_text(cls["examples"] + cls["examples_in"], T, d, dec_flat, used_flat, ref["logits"])))
    rep.row(case, basis, "fp64", "%s: every decision" % (label,), n * dec_per_shot, 0,
            "%d shots x %d decisions; voxels that are not decisions: %d differences at cells read without effect, "
            "%d at cells never read (reported, they neither count nor stop)"
            % (n, dec_per_shot, cls["n_read_only"], cls["n_unread"]), "IDENTICAL")
    if cls["n_read_only"] or cls["n_unread"]:
        rep.soft_flag("%s/%s exact tier (%s shots): the thresholded outputs differ on %d cells NVIDIA's code reads "
                      "without effect (in %d shots) and on %d cells it never reads; no decision differs; reported, "
                      "they neither count nor stop" % (case, basis, label, cls["n_read_only"],
                                                       len(cls["shots_read_only"]), cls["n_unread"]))
    for key, text in (("residual", "residual syndromes"), ("pre_L", "pre_L"), ("final", "final predictions")):
        a = mine[key][:n]
        b = ref[key]
        bad = (a != b).any(axis=1) if a.ndim == 2 else (a != b)
        if bad.any():
            raise HardFailure("%s MISMATCH %s/%s exact tier (%s shots): %d of %d shots differ (first: shot %d)"
                              % (text.upper(), case, basis, label, int(bad.sum()), n, int(np.flatnonzero(bad)[0])))
        rep.row(case, basis, "fp64", "%s: %s" % (label, text), n, 0, "", "IDENTICAL")
    return int(n)


def _rule2(S, rep, text):
    S.rule2.append(text)
    if S.args.smoke:
        rep.note("SMOKE (rule 2 not enforced at this distance): " + text)
        return
    raise Rule2Failure(text)


def _rule1b_failure(S, rep, text):
    S.rule1b_failures.append(text)
    if S.args.smoke:
        rep.note("SMOKE (rule 1b not enforced): " + text.splitlines()[0])
        return
    raise HardFailure(text)


# ----------------------------------------------------------------------------
# pass A: structure, inputs, rule 2, exact tier and calibration on the auxiliary shots
# ----------------------------------------------------------------------------

def pass_a(rep, S, cdir, info, basis, net):
    case = info["case"]
    key = info["model_key"]
    d, T, p = int(info["distance"]), int(info["n_rounds"]), float(info["p"])
    binfo = info["bases"][basis]
    bdir = os.path.join(cdir, basis)
    nvox = 4 * T * d * d
    h = (d * d - 1) // 2
    ndet = 2 * T * h
    used_flat, dec_flat, ro_flat = _masks(d, T, basis)
    dec_per_shot = int(dec_flat.sum())
    ro_per_shot = int(ro_flat.sum())

    # ---- 0. what a decision is --------------------------------------------------------
    declared = encode.DECISIONS_PER_SHOT.get((d, T))
    if declared is not None and dec_per_shot != declared:
        raise HardFailure("%s/%s: %d decisions per shot at d=%d T=%d; REGLAS_DE_PARADA.md declares %d"
                          % (case, basis, dec_per_shot, d, T, declared))
    S.decisions_per_shot["%s/%s" % (case, basis)] = {
        "decisions": dec_per_shot, "read_without_effect": ro_per_shot, "read_in_total": int(used_flat.sum()),
        "all_voxels": nvox, "declared_in_the_rules": declared}
    rep.row(case, basis, "struct", "decisions per shot (voxels that change NVIDIA's result)", dec_per_shot, 0,
            "read without effect: %d; read in total: %d; all voxels: %d; number declared in the rules: %s"
            % (ro_per_shot, int(used_flat.sum()), nvox, declared if declared is not None else "none for this size"),
            "IDENTICAL" if declared is not None else "INFORMATION")
    if declared is None:
        rep.note("%s/%s: REGLAS_DE_PARADA.md declares the number of decisions per shot only for d = T = 9 (2,097) "
                 "and d = T = 13 (6,409); at d=%d T=%d the same definition gives %d decisions and %d cells read "
                 "without effect" % (case, basis, d, T, dec_per_shot, ro_per_shot))

    # ---- 1. circuit -------------------------------------------------------------------
    # The reference is the RAW text NVIDIA's builder produced (exactly what their code
    # hands to stim.Circuit), so the check does not depend on how Stim prints numbers.
    with open(os.path.join(bdir, "circuit_nvidia_raw.txt"), "r", encoding="utf-8") as f:
        ref_circuit = stim.Circuit(f.read())
    with open(os.path.join(bdir, "circuit.stim"), "r", encoding="utf-8") as f:
        printed_circuit = stim.Circuit(f.read())
    if printed_circuit != ref_circuit:
        rep.note("%s/%s: circuit.stim (Stim's printed form) does not parse back to exactly NVIDIA's circuit; "
                 "circuit_nvidia_raw.txt is the reference" % (case, basis))
    mine_c = circuit.build_circuit(d, T, basis, noise=info["noise_model"])
    if mine_c != ref_circuit:
        k, a, b = _first_instruction_difference(mine_c, ref_circuit)
        raise HardFailure("CIRCUIT MISMATCH %s/%s: first differing flattened instruction #%d\n    mine  : %s\n    NVIDIA: %s"
                          % (case, basis, k, a[:400], b[:400]))
    rep.row(case, basis, "struct", "circuit", mine_c.num_detectors, 0, "detectors=%d" % (mine_c.num_detectors,), "IDENTICAL")
    if circuit.build_circuit(d, T, basis, p=p) != mine_c:
        rep.note("%s/%s: the 25-parameter dict of the dump is NOT the single-p mapping of p=%g "
                 "(scan_weight1.py uses the single-p mapping)" % (case, basis, p))

    # ---- 2. detector error model ------------------------------------------------------
    dem_mine = circuit.dem_for_matching(mine_c)
    with open(os.path.join(bdir, "dem_decomposed.dem"), "r", encoding="utf-8") as f:
        dem_ref = stim.DetectorErrorModel(f.read())
    # The dump holds the model as text; 1e-7 on probabilities absorbs any rounding of the
    # printed numbers.  Targets and instruction order must be identical.  The functional
    # checks are steps 5 and 6 (my matcher against NVIDIA's predictions).
    if not dem_mine.approx_equals(dem_ref, atol=1e-7):
        raise HardFailure("DETECTOR ERROR MODEL MISMATCH %s/%s: instructions differ beyond 1e-7 "
                          "(mine: %d instructions, NVIDIA: %d)" % (case, basis, len(dem_mine), len(dem_ref)))
    layout = circuit.detector_layout(d, T, basis)
    stats = circuit.dem_statistics(dem_mine, layout)
    rep.row(case, basis, "struct", "error model", stats["num_error_instructions"], 0,
            "bitwise=%s cross-type components=%d readout components=%d"
            % (dem_mine == dem_ref, stats["components_joining_X_and_Z_detectors"],
               stats["components_touching_readout_detectors"]), "IDENTICAL")

    # ---- 3. maps ----------------------------------------------------------------------
    z = np.load(os.path.join(bdir, "maps.npz"))
    m = encode.stab_maps(d)
    pairs = [("stab_x", m["stab_x"], z["stab_x"]), ("stab_z", m["stab_z"], z["stab_z"]),
             ("Hx hard-coded", m["Hx"], z["Hx_hardcoded"]), ("Hz hard-coded", m["Hz"], z["Hz_hardcoded"]),
             ("Hx SurfaceCode", m["Hx"], z["hx_code"]), ("Hz SurfaceCode", m["Hz"], z["hz_code"]),
             ("w_x", m["w_x"], z["w_x"]), ("w_z", m["w_z"], z["w_z"]),
             ("Lx", m["Lx"], z["lx_code"]), ("Lz", m["Lz"], z["lz_code"])]
    for name, a, b in pairs:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if b.size == a.size:
            b = b.reshape(a.shape)
        if a.shape != b.shape or not np.array_equal(a, b):
            raise HardFailure("MAP MISMATCH %s/%s: %s differs from NVIDIA's (shapes %r vs %r)"
                              % (case, basis, name, a.shape, b.shape))
    rep.row(case, basis, "struct", "maps", len(pairs), 0, "parity, cells, weights, logicals", "IDENTICAL")

    # ---- 4. shots; network inputs on EVERY shot (rule 1a) -----------------------------
    dets = np.load(os.path.join(bdir, "dets.npy")).astype(np.uint8)
    obs = np.load(os.path.join(bdir, "obs.npy")).reshape(-1).astype(np.uint8)
    aux_dets = np.load(os.path.join(bdir, "aux_dets.npy")).astype(np.uint8)
    aux_obs = np.load(os.path.join(bdir, "aux_obs.npy")).reshape(-1).astype(np.uint8)
    N = dets.shape[0]
    NA = aux_dets.shape[0]
    if dets.shape[1] != ndet or obs.shape[0] != N or aux_dets.shape[1] != ndet or aux_obs.shape[0] != NA or NA < 1:
        raise HardFailure("%s/%s: the shot arrays have unexpected shapes %r, %r, %r, %r"
                          % (case, basis, dets.shape, obs.shape, aux_dets.shape, aux_obs.shape))
    if aux_dets[0].any() or aux_obs[0]:
        raise HardFailure("%s/%s: auxiliary shot 0 of the dump is not the all-zero syndrome" % (case, basis))
    for label, dd, fn in (("test", dets, "trainX_all.npy"), ("auxiliary", aux_dets, "aux_trainX_all.npy")):
        values = _check_inputs(case, basis, label, os.path.join(bdir, fn), dd, d, T)
        rep.row(case, basis, "struct", "network inputs, every %s shot" % (label,), dd.shape[0], 0,
                "values %s; saved from NVIDIA's variant '%s'" % (values, binfo.get("trainX_from_variant")), "IDENTICAL")

    # ---- 5. matcher on raw shots ------------------------------------------------------
    matcher, _ = pipeline.build_matcher(mine_c)
    for label, dd, fn in (("test", dets, "pm_baseline_pred.npy"), ("auxiliary", aux_dets, "aux_pm_baseline_pred.npy")):
        base_mine = pipeline.pm_decode(matcher, dd)
        base_ref = np.load(os.path.join(bdir, fn)).reshape(-1).astype(np.uint8)
        bad = int((base_mine != base_ref).sum())
        if bad:
            raise HardFailure("BASELINE MISMATCH %s/%s (%s shots): PyMatching alone differs on %d of %d shots (first: shot %d)"
                              % (case, basis, label, bad, dd.shape[0], int(np.flatnonzero(base_mine != base_ref)[0])))
        rep.row(case, basis, "struct", "PyMatching alone (%s shots)" % (label,), dd.shape[0], 0,
                "logical errors=%d" % (int((base_ref != (obs if label == "test" else aux_obs)).sum()),), "IDENTICAL")
    S.kept[(case, basis)] = {"circuit": mine_c, "matcher": matcher}

    # ---- 6. per variant: inputs, threshold, post-processing and matching in isolation --
    variants = {}
    for name in sorted(binfo.get("variants", {})):
        st = binfo["variants"][name]
        if st.get("status") != "ok":
            if st.get("status") == "skipped":
                rep.note("%s/%s: variant %s was skipped in the dump: %s" % (case, basis, name, st.get("error")))
            else:
                rep.soft_flag("%s/%s: variant %s did not run in the dump: %s (%s)"
                              % (case, basis, name, st.get("status"), st.get("error")))
            continue
        if st.get("trainX_identical_to_first_variant") is not True:
            text = ("%s/%s variant %s: the dump does not record that the network input NVIDIA's code built in "
                    "this run equals, on every shot, the input compared with mine "
                    "(trainX_identical_to_first_variant = %r)"
                    % (case, basis, name, st.get("trainX_identical_to_first_variant")))
            if name == "fp64":
                raise HardFailure("INPUT TENSORS " + text)
            rep.soft_flag(text)
        if (float(st.get("th_data", THRESHOLD)) != THRESHOLD or float(st.get("th_syn", THRESHOLD)) != THRESHOLD
                or str(st.get("sampling_mode", "threshold")) != "threshold"):
            raise HardFailure("%s/%s variant %s: NVIDIA's module did not decide with (logit >= 0.0): th_data=%r "
                              "th_syn=%r sampling_mode=%r" % (case, basis, name, st.get("th_data"), st.get("th_syn"),
                                                              st.get("sampling_mode")))
        v = _load_variant(bdir, name, st, T, d, ndet)
        if v["aux"]["n"] != NA:
            raise HardFailure("%s/%s variant %s: %d auxiliary shots, the dump has %d" % (case, basis, name, v["aux"]["n"], NA))
        _check_on_nvidia_decisions(case, basis, name, "test", dets, v["test"], matcher, d, T, nvox, h)
        _check_on_nvidia_decisions(case, basis, name, "auxiliary", aux_dets, v["aux"], matcher, d, T, nvox, h)
        rep.row(case, basis, name, "my post-processing + matcher on NVIDIA's decisions; decisions = (logits >= 0)",
                v["test"]["n"] + NA, 0, "pipeline logical errors=%d of %d test shots"
                % (int((v["test"]["final"] != obs[:v["test"]["n"]]).sum()), v["test"]["n"]), "IDENTICAL")
        variants[name] = v
    if not variants:
        raise HardFailure("%s/%s: no variant of NVIDIA's network ran in the dump" % (case, basis))

    # ---- 7. stop rule 2 ---------------------------------------------------------------
    # The rule counts DECISIONS equal to 1.  A 1 on a cell NVIDIA's code reads without effect
    # is reported: REGLAS_DE_PARADA.md says those cells neither count nor stop.
    for name in sorted(variants):
        v = variants[name]
        bits0 = unpack_bits(v["aux"]["dec_packed"][0:1], nvox)[0].astype(bool)
        n_on = int((bits0 & dec_flat).sum())
        n_ro_on = int((bits0 & ro_flat).sum())
        lg0 = v["aux"]["logits"][0].astype(np.float64).reshape(-1)
        detail = ("decisions equal to 1: %d; cells read without effect equal to 1: %d; largest decision logit %.6g; "
                  "residual weight %d; pre_L %d"
                  % (n_on, n_ro_on, float(lg0[dec_flat].max()), int(v["aux"]["residual"][0].sum()),
                     int(v["aux"]["pre_L"][0])))
        serious = (name == "fp64") or bool(v["st"].get("deployed_arithmetic"))
        rep.row(case, basis, name, "zero syndrome through NVIDIA's module", 1, n_on, detail,
                "IDENTICAL" if n_on == 0 else ("RULE 2" if serious else "DIFFERS"))
        if n_ro_on:
            rep.soft_flag("%s/%s: on the zero syndrome NVIDIA's own module (variant %s) sets %d of the %d cells it "
                          "reads without effect to 1; reported, they neither count nor stop"
                          % (case, basis, name, n_ro_on, ro_per_shot))
        if n_on:
            where = [encode.describe_voxel(*[int(q) for q in np.unravel_index(int(f), (4, T, d, d))], d)
                     for f in np.flatnonzero(bits0 & dec_flat)[:8]]
            text = ("STOP RULE 2 %s/%s: NVIDIA's own module (variant %s) proposes %d corrections on the "
                    "zero syndrome: %r" % (case, basis, name, n_on, where))
            if serious:
                _rule2(S, rep, text)
            else:
                rep.soft_flag(text)
    mine_a = _mine(S, "%s_%s_aux" % (case, basis), net, matcher, aux_dets, d, T, basis)
    n_on = int(mine_a["n_dec_on"][0])
    n_ro_on = int(mine_a["n_readonly_on"][0])
    rep.row(case, basis, "mine", "zero syndrome through my copy (double precision)", 1, n_on,
            "cells read without effect equal to 1: %d; largest decision logit %.6g; residual weight %d"
            % (n_ro_on, float(mine_a["max_dec"][0]), int(mine_a["residual"][0].sum())),
            "IDENTICAL" if n_on == 0 else "RULE 2")
    if n_ro_on:
        rep.soft_flag("%s/%s: on the zero syndrome my copy sets %d of the %d cells NVIDIA's code reads without "
                      "effect to 1; reported, they neither count nor stop" % (case, basis, n_ro_on, ro_per_shot))
    if n_on:
        _rule2(S, rep, "STOP RULE 2 %s/%s: my copy proposes %d corrections on the zero syndrome "
                       "(largest decision logit %.6g)" % (case, basis, n_on, float(mine_a["max_dec"][0])))
    # What stop rule 2 was actually examined on, for this case and basis.  The summary prints
    # "PASS" only when every case and basis got here.
    serious_names = [name for name in sorted(variants)
                     if name == "fp64" or bool(variants[name]["st"].get("deployed_arithmetic"))]
    S.rule2_examined.append({
        "pair": "%s/%s" % (case, basis), "nvidia_variants": serious_names,
        "nvidia_variants_information_only": [name for name in sorted(variants) if name not in serious_names],
        "my_copy": True})

    # ---- 8. exact tier on the auxiliary shots; calibration of the margin of rule 1b ----
    if "fp64" in variants:
        _exact_check(rep, case, basis, "auxiliary", variants["fp64"]["aux"], mine_a, T, d, nvox, dec_flat, used_flat)
    K = NA - 1
    for name in DEPLOYED:
        v = variants.get(name)
        if v is None or not v["st"].get("deployed_arithmetic"):
            continue
        if K < 1:
            rep.soft_flag("%s/%s: the dump has no calibration shot, so no margin can be fixed" % (case, basis))
            break
        my_all = mine_a["logits"][1:].reshape(K, nvox)
        ref_all = v["aux"]["logits"][1:].astype(np.float64).reshape(K, nvox)
        my_cal = my_all[:, dec_flat]                       # calibration decisions, my double precision
        ref_cal = ref_all[:, dec_flat]                     # the same decisions, NVIDIA's 16-bit run
        dabs = np.abs(ref_cal - my_cal)
        near = np.abs(my_cal - THRESHOLD) < NEAR_THRESHOLD     # "a menos de 1 del umbral", in my copy
        flips = (ref_cal >= THRESHOLD) != (my_cal >= THRESHOLD)
        q50, q999, q9999 = [float(x) for x in np.quantile(dabs, [0.5, 0.999, 0.9999])]
        ro_my = my_all[:, ro_flat]
        ro_ref = ref_all[:, ro_flat]
        ro_abs = np.abs(ro_ref - ro_my)
        entry = {
            "case": case, "basis": basis, "variant": name, "calibration_shots": int(K),
            "calibration_decisions": int(dabs.size),
            "calibration_decisions_within_1_of_threshold": int(near.sum()),
            "max_abs_diff_within_1_of_threshold": float(dabs[near].max()) if near.any() else None,
            "max_abs_diff_all_decisions": float(dabs.max()),
            "median_abs_diff": q50, "q999_abs_diff": q999, "q9999_abs_diff": q9999,
            "decision_flips": int(flips.sum()),
            "largest_abs_logit_at_a_flip": float(np.abs(my_cal[flips]).max()) if flips.any() else 0.0,
            "largest_abs_logit": float(np.abs(my_cal).max()),
            "cells_read_without_effect": {
                "cells": int(ro_abs.size), "max_abs_diff": float(ro_abs.max()) if ro_abs.size else 0.0,
                "threshold_flips": int(((ro_ref >= THRESHOLD) != (ro_my >= THRESHOLD)).sum()),
                "note": "reported only: they do not enter the margin, the 0.5 check or the cap"},
        }
        S.calib.setdefault((key, d, T), []).append(entry)
        rep.note("%s/%s calibration, %s: %d shots, %d decisions, %d of them within 1 of the threshold in my copy; "
                 "|NVIDIA 16-bit - my double|: largest within 1 of the threshold %s, largest over all decisions %.4g, "
                 "median %.3g, 99.9%% %.3g; %d decisions flip, the farthest at |logit| = %.4g; cells read without "
                 "effect (reported only): largest difference %.4g, %d threshold flips"
                 % (case, basis, name, K, dabs.size, entry["calibration_decisions_within_1_of_threshold"],
                    ("%.4g" % (entry["max_abs_diff_within_1_of_threshold"],))
                    if entry["max_abs_diff_within_1_of_threshold"] is not None else "none (no such decision)",
                    entry["max_abs_diff_all_decisions"], q50, q999, entry["decision_flips"],
                    entry["largest_abs_logit_at_a_flip"], entry["cells_read_without_effect"]["max_abs_diff"],
                    entry["cells_read_without_effect"]["threshold_flips"]))
    # which rounding model of my emulation is closest to each low-precision run (information)
    k_em = int(min(64, K))
    if k_em > 0:
        x_em = encode.encode(aux_dets[1:1 + k_em], d, T, basis)
        for name in sorted(variants):
            fmt = _fmt_of(variants[name]["st"])
            if fmt not in ("fp16", "bf16"):
                continue
            ref_em = variants[name]["aux"]["logits"][1:1 + k_em].astype(np.float64)
            for bias_mode in model.BIAS_MODES:
                lg = model.forward_batched(net, x_em, mode=fmt, bias_mode=bias_mode, batch=S.args.batch)
                n_noneq = int((lg != ref_em).sum())
                slot = S.emul.setdefault((key, fmt), {})
                slot[bias_mode] = slot.get(bias_mode, 0) + n_noneq
                rep.note("%s/%s %s: my %s emulation (%s bias) on %d calibration shots: %d of %d logits not "
                         "bit-identical, %d thresholded outputs differ"
                         % (case, basis, name, fmt, bias_mode, k_em, n_noneq, lg.size,
                            int(((lg >= 0.0) != (ref_em >= 0.0)).sum())))


# ----------------------------------------------------------------------------
# pass B: the test shots
# ----------------------------------------------------------------------------

def pass_b(rep, S, cdir, info, basis, net, totals):
    case = info["case"]
    key = info["model_key"]
    d, T = int(info["distance"]), int(info["n_rounds"])
    binfo = info["bases"][basis]
    bdir = os.path.join(cdir, basis)
    nvox = 4 * T * d * d
    h = (d * d - 1) // 2
    ndet = 2 * T * h
    used_flat, dec_flat, ro_flat = _masks(d, T, basis)
    dec_per_shot = int(dec_flat.sum())
    ro_per_shot = int(ro_flat.sum())
    matcher = S.kept[(case, basis)]["matcher"]
    dets = np.load(os.path.join(bdir, "dets.npy")).astype(np.uint8)
    obs = np.load(os.path.join(bdir, "obs.npy")).reshape(-1).astype(np.uint8)
    base_ref = np.load(os.path.join(bdir, "pm_baseline_pred.npy")).reshape(-1).astype(np.uint8)
    N = dets.shape[0]
    variants = {}
    for name in sorted(binfo.get("variants", {})):
        st = binfo["variants"][name]
        if st.get("status") == "ok":
            variants[name] = _load_variant(bdir, name, st, T, d, ndet)

    mine = _mine(S, "%s_%s_test" % (case, basis), net, matcher, dets, d, T, basis)
    margins = mine["margin_dec"]
    rep.note("%s/%s: my double-precision pipeline on %d test shots: smallest |logit| of a decision = %.3e; "
             "shots with a decision within 1e-3 / 1e-2 / 1e-1 of the threshold: %d / %d / %d; largest |logit| = %.4g; "
             "logical errors: my pipeline %d, PyMatching alone %d"
             % (case, basis, N, float(margins.min()), int((margins < 1e-3).sum()), int((margins < 1e-2).sum()),
                int((margins < 1e-1).sum()), float(np.abs(mine["logits"]).max()),
                int((mine["final"] != obs).sum()), int((base_ref != obs).sum())))
    totals["shots"] += N
    totals["decisions"] += N * dec_per_shot
    totals["read_only_cells"] += N * ro_per_shot
    totals["my_logical_errors"] += int((mine["final"] != obs).sum())
    totals["baseline_logical_errors"] += int((base_ref != obs).sum())
    totals["inside_weights_only_bound"] += int(_count_within(mine["logits"], dec_flat, S.apriori[key]).sum())

    # ---- 9. exact tier (rule 1a) ------------------------------------------------------
    v64 = variants.get("fp64")
    if v64 is None:
        raise HardFailure("RULE 1a %s/%s: the dump has no complete double-precision run of NVIDIA's code "
                          "(variant fp64: %s)" % (case, basis, binfo.get("variants", {}).get("fp64", {}).get("error")))
    if v64["test"]["n"] != N:
        raise HardFailure("RULE 1a %s/%s: NVIDIA's double-precision run covers %d of %d test shots"
                          % (case, basis, v64["test"]["n"], N))
    n_ok = _exact_check(rep, case, basis, "test", v64["test"], mine, T, d, nvox, dec_flat, used_flat)
    totals["exact_shots"] += n_ok

    # ---- 10. deployed tier (rule 1b) --------------------------------------------------
    margin = S.margins.get((key, d, T))
    in_cnt = None
    if margin is None:
        S.deployed_missing.append("%s/%s" % (case, basis))
    else:
        in_cnt = _count_within(mine["logits"], dec_flat, margin)      # per shot: decisions inside the margin
        totals["in_margin_decisions"] += int(in_cnt.sum())
        totals["in_margin_shots"] += int((in_cnt > 0).sum())
        totals["deployed_shots"] += N
        totals["deployed_decisions"] += N * dec_per_shot
        for name in DEPLOYED:
            v = variants.get(name)
            if v is None or not v["st"].get("deployed_arithmetic"):
                S.modes_missing.append("%s/%s: %s (torch.compile %s) did not run in NVIDIA's deployed 16-bit arithmetic"
                                       % (case, basis, name, "on" if DEPLOYED_COMPILE[name] else "off"))
                continue
            if v["st"].get("torch_compile") is not DEPLOYED_COMPILE[name]:
                S.modes_missing.append("%s/%s: %s: the dump records torch_compile=%r, expected %r"
                                       % (case, basis, name, v["st"].get("torch_compile"), DEPLOYED_COMPILE[name]))
            if DEPLOYED_COMPILE[name]:
                # The flag above says that torch.compile was CALLED.  What it returned is recorded by
                # the dump after the warm-up call: True = the module is wrapped by torch.compile,
                # False = it is not (an eager run under the name of the compiled mode), None or
                # absent = NOT CHECKED.  Only True counts as the compiled mode having run.
                conf = v["st"].get("torch_compile_confirmed")
                ev = v["st"].get("torch_compile_evidence") or {}
                graphs = ev.get("graphs_compiled_during_warmup")
                frames = ev.get("frames_compiled_during_warmup")
                S.compiled_mode["%s/%s hooked run '%s'" % (case, basis, name)] = {
                    "torch_compile_called": v["st"].get("torch_compile"),
                    "module_wrapped_after_the_warm_up": {True: "CONFIRMED", False: "NO"}.get(conf, "NOT CHECKED"),
                    "class_after_the_warm_up": ev.get("class_after_warmup"),
                    "graphs_compiled_during_the_warm_up (information)": graphs if graphs is not None else "NOT CHECKED"}
                if conf is not True:
                    S.modes_missing.append(
                        "%s/%s: %s: torch.compile was called, but the dump does not confirm that NVIDIA's module was "
                        "wrapped by it after the warm-up call (torch_compile_confirmed=%r, class %r): the compiled "
                        "mode is not confirmed" % (case, basis, name, conf, ev.get("class_after_warmup")))
                elif graphs is not None and frames is not None and graphs < 1 and frames < 1:
                    rep.soft_flag("%s/%s %s: PyTorch's own counters show no frame and no graph compiled during the "
                                  "warm-up call, although the module is wrapped by torch.compile (information)"
                                  % (case, basis, name))
            t = v["test"]
            n = t["n"]
            if n != N:
                S.modes_missing.append("%s/%s: %s covers %d of %d test shots" % (case, basis, name, n, N))
            totals["run_shots"][name] += n
            cls = _classify_diffs(t["dec_packed"], mine["dec_packed"][:n], mine["logits"], dec_flat, margin, nvox,
                                  ro_flat=ro_flat)
            res_bad = (t["residual"] != mine["residual"][:n]).any(axis=1)
            pre_bad = t["pre_L"] != mine["pre_L"][:n]
            fin_bad = t["final"] != mine["final"][:n]
            unexplained = np.flatnonzero((res_bad | pre_bad | fin_bad) & (in_cnt[:n] == 0))
            totals["explained_differences"] += cls["n_in"]
            totals["read_only_differences"] += cls["n_read_only"]
            totals["never_read_differences"] += cls["n_unread"]
            extra = ""
            if t["logits"].shape[0] == n:
                mx = 0.0
                mx_ro = 0.0
                n_over = 0
                for lo in range(0, n, 1000):
                    hi = min(n, lo + 1000)
                    a16 = t["logits"][lo:hi].astype(np.float64).reshape(hi - lo, nvox)
                    a64 = mine["logits"][lo:hi].reshape(hi - lo, nvox)
                    dd = np.abs(a16[:, dec_flat] - a64[:, dec_flat])
                    mx = max(mx, float(dd.max()))
                    n_over += int((dd > margin).sum())
                    if ro_per_shot:
                        mx_ro = max(mx_ro, float(np.abs(a16[:, ro_flat] - a64[:, ro_flat]).max()))
                extra = ("; largest |16-bit - double| over the decisions of the test shots %.4g (%d above the margin); "
                         "over the cells read without effect %.4g" % (mx, n_over, mx_ro))
                if not (mx < MAX_DIFF_LIMIT):
                    rep.soft_flag("%s/%s %s: the largest |16-bit - double| over the decisions of the TEST shots is "
                                  "%.4g, not below %g (the rule applies that limit to the calibration shots; "
                                  "information)" % (case, basis, name, mx, MAX_DIFF_LIMIT))
            bad = cls["n_out"] + int(len(unexplained))
            rep.row(case, basis, name, "rule 1b: decisions against my double precision, margin %.6g" % (margin,),
                    n * dec_per_shot, cls["n_out"],
                    "decisions differing inside the margin=%d (in %d shots); differences at cells read without "
                    "effect=%d (in %d shots; reported, they neither count nor stop); at cells never read=%d; shots "
                    "whose residual / pre_L / prediction differ=%d / %d / %d, of which without any decision inside "
                    "the margin=%d; logical errors=%d%s"
                    % (cls["n_in"], len(cls["shots_in"]) + len(cls["shots_out"]), cls["n_read_only"],
                       len(cls["shots_read_only"]), cls["n_unread"], int(res_bad.sum()),
                       int(pre_bad.sum()), int(fin_bad.sum()), int(len(unexplained)),
                       int((t["final"] != obs[:n]).sum()), extra),
                    "EXPLAINED" if bad == 0 and (cls["n_in"] or res_bad.any() or fin_bad.any())
                    else ("IDENTICAL" if bad == 0 else "UNEXPLAINED"))
            if cls["n_read_only"]:
                rep.soft_flag("%s/%s %s: %d thresholded outputs differ from mine on cells NVIDIA's code reads without "
                              "effect (in %d shots); reported, they neither count towards the cap nor stop"
                              % (case, basis, name, cls["n_read_only"], len(cls["shots_read_only"])))
            if bad:
                _rule1b_failure(S, rep, (
                    "RULE 1b %s/%s variant %s: %d decisions differ from NVIDIA's 16-bit run although my double-precision "
                    "output is outside the margin %.6g; %d shots differ in residual or prediction "
                    "without any decision inside the margin (first: %r)\n%s"
                    % (case, basis, name, cls["n_out"], margin, int(len(unexplained)), unexplained[:5].tolist(),
                       _examples_text(cls["examples"], T, d, dec_flat, used_flat,
                                      t["logits"] if t["logits"].shape[0] == n else None))))

    # ---- 11. NVIDIA's unmodified program ----------------------------------------------
    for tag, hooked in RUNNERS:
        r = (info.get("runner_unmodified") or {}).get(tag) or {}
        if r.get("status") != "ok":
            if margin is not None:
                S.modes_missing.append("%s/%s: NVIDIA's unmodified program (%s) did not run: %s (%s)"
                                       % (case, basis, tag, r.get("status"), r.get("error")))
            continue
        rdir = os.path.join(cdir, "runner_unmodified_%s" % (tag,))
        obs_r = np.load(os.path.join(rdir, "%s_observables.npy" % (basis,))).reshape(-1).astype(np.uint8)
        base_r = np.load(os.path.join(rdir, "%s_pymatching_predictions.npy" % (basis,))).reshape(-1).astype(np.uint8)
        fin_r = np.load(os.path.join(rdir, "%s_ising_decoding_pymatching_predictions.npy" % (basis,))).reshape(-1).astype(np.uint8)
        res_r = np.load(os.path.join(rdir, "%s_predecoder_residual_detectors.npy" % (basis,))).astype(np.uint8)
        n0 = int(obs_r.shape[0])
        if n0 > N or res_r.shape != (n0, ndet) or fin_r.shape[0] != n0 or base_r.shape[0] != n0:
            raise HardFailure("%s/%s: NVIDIA's unmodified program (%s) wrote arrays of unexpected shapes" % (case, basis, tag))
        if not np.array_equal(obs_r, obs[:n0]):
            raise HardFailure("%s/%s: NVIDIA's unmodified program (%s) read other observables than the dumped shots"
                              % (case, basis, tag))
        if not np.array_equal(base_r, base_ref[:n0]):
            raise HardFailure("%s/%s: the PyMatching-alone predictions of NVIDIA's unmodified program (%s) differ from "
                              "mine on %d of %d shots" % (case, basis, tag, int((base_r != base_ref[:n0]).sum()), n0))
        pm_r = pipeline.pm_decode(matcher, res_r)
        pre_r = fin_r ^ pm_r                       # pre_L is not saved by the program; recovered here
        res_bad = (res_r != mine["residual"][:n0]).any(axis=1)
        fin_bad = fin_r != mine["final"][:n0]
        pre_bad = pre_r != mine["pre_L"][:n0]
        detail = "shots whose residual / prediction / recovered pre_L differ from mine=%d / %d / %d" % (
            int(res_bad.sum()), int(fin_bad.sum()), int(pre_bad.sum()))
        if margin is not None:
            totals["run_shots"]["runner_" + tag] += n0
            if n0 != N:
                S.modes_missing.append("%s/%s: NVIDIA's unmodified program (%s) covers %d of %d test shots"
                                       % (case, basis, tag, n0, N))
            reported = r.get("compile_reported_on")
            S.compiled_mode["%s unmodified program (%s)" % (case, tag)] = {
                "torch_compile_expected": "on" if RUNNER_COMPILE[tag] else "off",
                "nvidia_log_line_says_on": {True: "yes", False: "no"}.get(reported, "NOT CHECKED (no such line kept)"),
                "inside_nvidia_process": "NOT CHECKED (the program runs unmodified; its log line is printed when "
                                         "torch.compile is called, not when a graph is compiled)"}
            if reported is not RUNNER_COMPILE[tag]:
                S.modes_missing.append("%s/%s: NVIDIA's log of the %s run does not confirm torch.compile=%s "
                                       "(torch.compile=on found in its [LER Config] line: %r)"
                                       % (case, basis, tag, "on" if RUNNER_COMPILE[tag] else "off", reported))
        if hooked in variants:
            th = variants[hooked]["test"]
            mm = int(min(n0, th["n"]))
            same = (np.array_equal(res_r[:mm], th["residual"][:mm]) and np.array_equal(fin_r[:mm], th["final"][:mm]))
            detail += "; identical to the hooked run '%s' on %d shots: %s" % (hooked, mm, same)
            if not same:
                rep.soft_flag("%s/%s: NVIDIA's unmodified program (%s) and the hooked run '%s' differ on %d shots "
                              "(two runs of NVIDIA's own code)" % (case, basis, tag, hooked,
                                                                    int(((res_r[:mm] != th["residual"][:mm]).any(axis=1)
                                                                         | (fin_r[:mm] != th["final"][:mm])).sum())))
        if in_cnt is not None:
            # NVIDIA's program writes no decisions: a residual that differs on a shot without any
            # decision inside the margin proves that a decision outside the margin differed.
            unexplained = np.flatnonzero((res_bad | fin_bad) & (in_cnt[:n0] == 0))
            rep.row(case, basis, "runner", "rule 1b: NVIDIA's unmodified program (%s, %s) against my double precision"
                    % (tag, r.get("method")), n0, int(len(unexplained)),
                    detail + "; logical errors=%d" % (int((fin_r != obs_r).sum()),),
                    "UNEXPLAINED" if len(unexplained) else ("EXPLAINED" if (res_bad.any() or fin_bad.any()) else "IDENTICAL"))
            if len(unexplained):
                _rule1b_failure(S, rep, (
                    "RULE 1b %s/%s NVIDIA's unmodified program (%s): %d shots differ from my double-precision pipeline "
                    "in residual or prediction although no decision of those shots is inside the margin %.6g "
                    "(first shots: %r)" % (case, basis, tag, int(len(unexplained)), margin, unexplained[:8].tolist())))
        else:
            rep.row(case, basis, "runner", "NVIDIA's unmodified program (%s, %s), not in deployed arithmetic"
                    % (tag, r.get("method")), n0, int((res_bad | fin_bad).sum()), detail, "INFORMATION")

    # ---- 12. information --------------------------------------------------------------
    for name in sorted(variants):
        if name == "fp64" or (name in DEPLOYED and variants[name]["st"].get("deployed_arithmetic")):
            continue
        t = variants[name]["test"]
        n = t["n"]
        every = np.ones(nvox, dtype=bool)
        cls = _classify_diffs(t["dec_packed"], mine["dec_packed"][:n], mine["logits"], every, 0.0, nvox, limit=5)
        fin_bad = int((t["final"] != mine["final"][:n]).sum())
        res_bad = int((t["residual"] != mine["residual"][:n]).any(axis=1).sum())
        rep.row(case, basis, name, "information: against my double precision (logits %s)"
                % (variants[name]["st"].get("logits_dtype"),), n * nvox, cls["n_out"] + cls["n_in"],
                "shots affected=%d residual shots=%d prediction shots=%d" % (cls["n_shots_differing"], res_bad, fin_bad),
                "INFORMATION")
    if all(nm in variants for nm in DEPLOYED):
        a, b = variants[DEPLOYED[0]]["test"], variants[DEPLOYED[1]]["test"]
        mm = int(min(a["n"], b["n"]))
        x = np.bitwise_xor(a["dec_packed"][:mm], b["dec_packed"][:mm])
        rep.row(case, basis, "nvidia", "information: NVIDIA compiled against NVIDIA eager (two runs of their code)",
                mm * nvox, int(np.unpackbits(x, axis=1, count=nvox).sum()),
                "shots affected=%d residual shots=%d prediction shots=%d"
                % (int(x.any(axis=1).sum()), int((a["residual"][:mm] != b["residual"][:mm]).any(axis=1).sum()),
                   int((a["final"][:mm] != b["final"][:mm]).sum())), "INFORMATION")
    choice = S.emul_choice.get(key)
    ref_name = next((nm for nm in (DEPLOYED[1], DEPLOYED[0], "fp16auto") if nm in variants
                     and choice is not None and _fmt_of(variants[nm]["st"]) == choice["mode"]), None)
    n_lp = int(min(N, S.args.lp_shots))
    if ref_name is not None and n_lp > 0:
        t = variants[ref_name]["test"]
        n_lp = int(min(n_lp, t["n"]))
        lp = pipeline.run_network(net, dets[:n_lp], d, T, basis, mode=choice["mode"], bias_mode=choice["bias_mode"],
                                  batch=S.args.batch)
        x = np.bitwise_xor(t["dec_packed"][:n_lp], lp["dec_packed"])
        rep.row(case, basis, ref_name, "information: my %s emulation (%s bias) against this run"
                % (choice["mode"], choice["bias_mode"]), n_lp * nvox, int(np.unpackbits(x, axis=1, count=nvox).sum()),
                "shots affected=%d residual shots=%d" % (int(x.any(axis=1).sum()),
                                                         int((lp["residual"] != t["residual"][:n_lp]).any(axis=1).sum())),
                "INFORMATION")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Stop rules 1 and 2: my pipeline against the reference dump of NVIDIA's code.")
    ap.add_argument("--dump", required=True, help="output folder of reference_dump.py")
    ap.add_argument("--weights", action="append", required=True, metavar="KEY=PATH",
                    help="same keys as in the dump (fast=..., accurate=...)")
    ap.add_argument("--out", required=True, help="folder for the table, the summary, margins.json and the cache")
    ap.add_argument("--cases", default="", help="comma list of case names (default: all cases of the dump)")
    ap.add_argument("--batch", type=int, default=None, help="shots per forward call (default: automatic)")
    ap.add_argument("--lp-shots", type=int, default=256,
                    help="test shots per case and basis for my fp16 emulation (information only; 0 = skip)")
    ap.add_argument("--min-exact-shots", type=int, default=10000,
                    help="shots per model that must pass rule 1a, and that each of NVIDIA's four deployed runs "
                         "must cover for rule 1b to be complete; fewer exact shots is a hard failure")
    ap.add_argument("--smoke", action="store_true",
                    help="code-exercise run on a tiny dump: rules 1b, 2 and the cap are reported, not enforced; "
                         "no minimum number of shots")
    ap.add_argument("--any-shape", action="store_true", help="accept a checkpoint that is not a released shape (tests)")
    args = ap.parse_args(argv)

    if not os.path.isfile(os.path.join(args.dump, "MANIFEST.json")):
        print("ERROR: %s has no MANIFEST.json" % (args.dump,))
        return EXIT_USAGE
    weights = parse_weights_arg(args.weights)
    os.makedirs(args.out, exist_ok=True)
    manifest = read_json(os.path.join(args.dump, "MANIFEST.json"))
    cases = parse_str_list(args.cases) if args.cases.strip() else list(manifest.get("cases", []))
    if not cases:
        print("ERROR: the dump lists no case")
        return EXIT_USAGE
    mine_versions = package_versions()
    log("versions: %r" % (mine_versions,))
    try:
        ref_versions = read_json(os.path.join(args.dump, "versions.json"))
    except Exception:
        ref_versions = {}
    for pkg in ("stim", "pymatching"):
        if ref_versions.get(pkg) != mine_versions.get(pkg):
            print("ERROR: %s version differs between the dump (%r) and this run (%r); both pipelines must use "
                  "the same version" % (pkg, ref_versions.get(pkg), mine_versions.get(pkg)))
            return EXIT_USAGE

    S = types.SimpleNamespace(
        args=args, cache_dir=os.path.join(args.out, "cache"), code_fp=code_fingerprint(),
        kept={}, calib={}, margins={}, calib_max_all={}, margin_problems=[], decisions_per_shot={},
        emul={}, emul_choice={}, apriori={}, rule2=[], rule1b_failures=[],
        deployed_missing=[], modes_missing=[], seconds_forward=0.0, shots_forward=0,
        rule2_expected=None, rule2_examined=[], compiled_mode={})
    os.makedirs(S.cache_dir, exist_ok=True)
    rep = Report()
    nets = {}
    infos = []
    per_model = {}
    hard = None
    rule2 = None
    finished = False
    t_start = time.time()
    try:
        for case in cases:
            cdir = os.path.join(args.dump, case)
            info = read_json(os.path.join(cdir, "case.json"))
            if info.get("status") not in ("complete", "variants_done"):
                raise HardFailure("case %s is not complete in the dump (status %r)" % (case, info.get("status")))
            key = info["model_key"]
            if key not in weights:
                print("ERROR: case %s needs --weights %s=PATH" % (case, key))
                return EXIT_USAGE
            if key not in nets:
                nets[key] = model.load_net(weights[key], require_release_shape=not args.any_shape)
                bound = model.apriori_fp16_bound(nets[key])
                S.apriori[key] = float(bound["logit_error_bound"])
                log("loaded %s: %d convolutions, %d parameters, sha256 %s; weights-only rounding bound %.6g"
                    % (key, len(nets[key].layers), nets[key].n_params, nets[key].sha256, S.apriori[key]))
            net = nets[key]
            if net.sha256 != info["weights_sha256"]:
                raise HardFailure("case %s was dumped with weights sha256 %s, but --weights %s has sha256 %s"
                                  % (case, info["weights_sha256"], key, net.sha256))
            sd = info.get("weights_state_dict", {})
            mine_keys = []
            for l in net.layers:
                mine_keys += [l.name + ".weight", l.name + ".bias"]
            if sd and sorted(sd.keys()) != sorted(mine_keys):
                raise HardFailure("case %s: NVIDIA's state_dict keys %r differ from the layers I read %r"
                                  % (case, sorted(sd.keys()), sorted(mine_keys)))
            if sd:
                for l in net.layers:
                    if tuple(sd[l.name + ".weight"]["shape"]) != l.W.shape:
                        raise HardFailure("case %s: shape of %s.weight differs from NVIDIA's" % (case, l.name))
            if int(info.get("weights_n_params", net.n_params)) != net.n_params:
                raise HardFailure("case %s: parameter count differs (NVIDIA %s, mine %d)"
                                  % (case, info.get("weights_n_params"), net.n_params))
            infos.append((case, cdir, info, net))

        S.rule2_expected = ["%s/%s" % (case, basis) for case, _cdir, info, _net in infos
                            for basis in sorted(info["bases"])]
        log("===== pass A: structure, network inputs on every shot, stop rule 2, exact tier and calibration on the "
            "auxiliary shots =====")
        for case, cdir, info, net in infos:
            for basis in sorted(info["bases"]):
                log("=== pass A: case %s basis %s ===" % (case, basis))
                pass_a(rep, S, cdir, info, basis, net)

        # ---- the margins of rule 1b are fixed here, before any test shot is compared ----
        for mk, entries in sorted(S.calib.items()):
            near_vals = [e["max_abs_diff_within_1_of_threshold"] for e in entries
                         if e["max_abs_diff_within_1_of_threshold"] is not None]
            worst = max(entries, key=lambda e: e["max_abs_diff_all_decisions"])
            S.calib_max_all[mk] = float(worst["max_abs_diff_all_decisions"])
            if near_vals:
                S.margins[mk] = MARGIN_SAFETY * max(near_vals)
            else:
                S.margin_problems.append(
                    "RULE 1b model %s d=%d T=%d: no calibration decision has a double-precision output within %g of "
                    "the threshold in my copy, so the margin cannot be fixed as the rule defines it" % (mk + (NEAR_THRESHOLD,)))
                if args.smoke:
                    S.margins[mk] = 0.0
            if not (S.calib_max_all[mk] < MAX_DIFF_LIMIT):
                S.margin_problems.append(
                    "RULE 1b model %s d=%d T=%d: the largest |NVIDIA 16-bit output - my double-precision output| over "
                    "ALL calibration decisions is %.6g (%s/%s, variant %s), not below %g: the rule stops here, before "
                    "any test shot is compared"
                    % (mk + (S.calib_max_all[mk], worst["case"], worst["basis"], worst["variant"], MAX_DIFF_LIMIT)))
        for (key, fmt), counts in sorted(S.emul.items()):
            best = min(model.BIAS_MODES, key=lambda b: (counts.get(b, 0), model.BIAS_MODES.index(b)))
            if key not in S.emul_choice or fmt == "fp16":
                S.emul_choice[key] = {"mode": fmt, "bias_mode": best, "not_bit_identical_logits": dict(counts)}
        margins_doc = {
            "rule": "margin = %g x the largest |NVIDIA 16-bit output - my double-precision output| over the calibration "
                    "decisions (auxiliary shots 1.., other seed than the test shots) whose double-precision output in "
                    "my copy is within %g of the threshold %g, pooled per model and distance over bases, error rates "
                    "and NVIDIA's two modes; the largest difference over ALL calibration decisions must be below %g "
                    "(hard stop); a decision is an output voxel that changes NVIDIA's result"
                    % (MARGIN_SAFETY, NEAR_THRESHOLD, THRESHOLD, MAX_DIFF_LIMIT),
            "safety": MARGIN_SAFETY, "near_threshold": NEAR_THRESHOLD, "max_diff_limit": MAX_DIFF_LIMIT,
            "threshold": THRESHOLD,
            "margins": dict(("%s_d%d_T%d" % mk, v) for mk, v in S.margins.items()),
            "largest_difference_over_all_calibration_decisions":
                dict(("%s_d%d_T%d" % mk, v) for mk, v in S.calib_max_all.items()),
            "calibration": dict(("%s_d%d_T%d" % mk, v) for mk, v in S.calib.items()),
            "problems": list(S.margin_problems),
            "decisions_per_shot": dict(S.decisions_per_shot),
            "weights_only_bound_of_the_original_rule": dict(S.apriori),
            "fixed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "fixed_before_the_rule_1b_comparison_of_any_test_shot": True,
            "what_pass_A_had_done_with_the_test_shots": "network inputs against NVIDIA's on every shot; PyMatching "
                                                        "alone; NVIDIA's own decisions through my post-processing "
                                                        "and matcher.  No output of my copy of the network on a "
                                                        "test shot had been compared",
        }
        write_json(os.path.join(args.out, "margins.json"), margins_doc)
        for mk, v in sorted(S.margins.items()):
            log("MARGIN of rule 1b for %s d=%d T=%d: %.6g (fixed from the calibration decisions within %g of the "
                "threshold, before the test shots); largest difference over all calibration decisions: %.6g (limit %g)"
                % (mk + (v, NEAR_THRESHOLD, S.calib_max_all[mk], MAX_DIFF_LIMIT)))
        if not S.margins:
            log("NO MARGIN: the dump holds no run in NVIDIA's deployed 16-bit arithmetic; rule 1b cannot be evaluated")
        for text in S.margin_problems:
            _rule1b_failure(S, rep, text)                  # hard stop (reported only with --smoke)

        log("===== pass B: the test shots =====")
        for case, cdir, info, net in infos:
            key = info["model_key"]
            totals = per_model.setdefault(key, {
                "exact_shots": 0, "shots": 0, "decisions": 0, "read_only_cells": 0,
                "deployed_shots": 0, "deployed_decisions": 0,
                "in_margin_decisions": 0, "in_margin_shots": 0, "inside_weights_only_bound": 0,
                "explained_differences": 0, "read_only_differences": 0, "never_read_differences": 0,
                "my_logical_errors": 0, "baseline_logical_errors": 0,
                "run_shots": dict((name, 0) for name in REQUIRED_RUNS)})
            for basis in sorted(info["bases"]):
                log("=== pass B: case %s basis %s ===" % (case, basis))
                pass_b(rep, S, cdir, info, basis, net, totals)
        if not args.smoke:
            for key in sorted(per_model):
                if per_model[key]["exact_shots"] < args.min_exact_shots:
                    raise HardFailure("RULE 1a model %s: only %d shots passed the exact tier, %d are required"
                                      % (key, per_model[key]["exact_shots"], args.min_exact_shots))
        finished = True
    except HardFailure as exc:
        hard = str(exc)
    except Rule2Failure as exc:
        rule2 = str(exc)
    except Exception as exc:                                # unexpected: also a hard stop, with the traceback
        import traceback
        hard = "UNEXPECTED ERROR: %s: %s\n%s" % (type(exc).__name__, exc, traceback.format_exc())

    # ---- cap of rule 1b and completeness of rule 1b, per model ------------------------
    cap_exceeded = []
    incomplete = list(S.modes_missing)
    for key in sorted(per_model):
        t = per_model[key]
        t["weights_only_bound"] = S.apriori.get(key)
        if t["decisions"]:
            t["fraction_inside_weights_only_bound"] = t["inside_weights_only_bound"] / float(t["decisions"])
        if t["deployed_decisions"]:
            t["in_margin_fraction"] = t["in_margin_decisions"] / float(t["deployed_decisions"])
            t["cap_allows"] = t["deployed_decisions"] // CAP_ONE_IN
            if t["in_margin_decisions"] * CAP_ONE_IN > t["deployed_decisions"]:
                cap_exceeded.append("model %s: %d of %d decisions are inside the margin (%.3g per 10,000; cap 1 per "
                                    "10,000 = %d); %d of %d shots have at least one"
                                    % (key, t["in_margin_decisions"], t["deployed_decisions"],
                                       1e4 * t["in_margin_fraction"], t["cap_allows"], t["in_margin_shots"],
                                       t["deployed_shots"]))
            if finished and not args.smoke:
                for name in REQUIRED_RUNS:
                    if t["run_shots"][name] < args.min_exact_shots:
                        incomplete.append("model %s: NVIDIA's run '%s' covers %d shots in deployed arithmetic, %d are "
                                          "required" % (key, name, t["run_shots"][name], args.min_exact_shots))

    table = rep.table()
    print("")
    print(table)
    print("")
    for key in sorted(per_model):
        t = per_model[key]
        print("model %-9s rule 1a: %d shots identical in network inputs, decisions, residuals and predictions "
              "(required %d)" % (key, t["exact_shots"], 0 if args.smoke else args.min_exact_shots))
        if t["deployed_decisions"]:
            print("model %-9s rule 1b: %d of %d decisions inside the margin (%.3g per 10,000); %d of %d shots "
                  "have at least one; shots covered by NVIDIA's four runs: %s"
                  % (key, t["in_margin_decisions"], t["deployed_decisions"],
                     1e4 * t["in_margin_fraction"], t["in_margin_shots"], t["deployed_shots"],
                     ", ".join("%s=%d" % (name, t["run_shots"][name]) for name in REQUIRED_RUNS)))
            print("model %-9s rule 1b: differences at cells NVIDIA's code reads without effect: %d (of %d such cells per "
                  "run; reported, they neither count nor stop)"
                  % (key, t["read_only_differences"], t["read_only_cells"]))
        if t["decisions"] and t.get("weights_only_bound") is not None:
            print("model %-9s for the record: the margin of the ORIGINAL rule (bound from the weights only) is %.6g; "
                  "%.4g%% of the decisions would be inside it"
                  % (key, t["weights_only_bound"], 100.0 * t.get("fraction_inside_weights_only_bound", 0.0)))
        if t["shots"]:
            print("model %-9s logical errors on %d test shots: my pipeline %d, PyMatching alone %d"
                  % (key, t["shots"], t["my_logical_errors"], t["baseline_logical_errors"]))
    if rep.notes:
        print("\nnotes:")
        for line in rep.notes:
            print("  - " + line)
    if rep.soft:
        print("\nflags (information; they do not stop the session by themselves):")
        for line in rep.soft:
            print("  - " + line)
    if incomplete:
        print("\nRULE 1b INCOMPLETE (a mode of NVIDIA's program or an unmodified run is missing, too short or not "
              "confirmed):")
        for line in incomplete:
            print("  - " + line)

    no_margin = (not S.margins) or bool(S.deployed_missing)
    rule1a = ("PASS" if finished else
              ("NOT COMPLETED (stopped earlier; see hard_failure / rule2_failure)"
               if (S.rule1b_failures or rule2 is not None) else "FAIL (see hard_failure)"))
    rule1b = ("FAIL" if S.rule1b_failures else
              ("NOT EVALUATED" if no_margin else
               ("NOT COMPLETED (stopped earlier)" if not finished else
                ("INCOMPLETE" if incomplete else "PASS"))))
    rule1b_cap = ("EXCEEDED" if cap_exceeded else
                  ("NOT EVALUATED" if (not S.margins or not finished) else "RESPECTED"))
    rule1 = ("PASS" if (rule1a == "PASS" and rule1b == "PASS" and rule1b_cap == "RESPECTED") else
             "NOT PASSED (1a: %s; 1b: %s; cap: %s)" % (rule1a, rule1b, rule1b_cap))
    # Stop rule 2, three values.  The zero syndrome is examined in pass A, case by case and basis
    # by basis: a run that stopped before that has not examined it and must not print "PASS".
    n_expected = len(S.rule2_expected) if S.rule2_expected is not None else 0
    n_examined = len(S.rule2_examined)
    n_without_nvidia = sum(1 for e in S.rule2_examined if not e["nvidia_variants"])
    if S.rule2:
        rule2_text = "FAIL"
    elif n_expected == 0 or n_examined == 0:
        rule2_text = "NOT CHECKED (the run stopped before the zero syndrome was examined)"
    elif n_examined < n_expected or n_without_nvidia:
        rule2_text = ("PARTLY CHECKED (zero syndrome examined on %d of %d case-and-basis pairs, %d of them without "
                      "a double-precision or deployed run of NVIDIA's module; no correction where it was examined)"
                      % (n_examined, n_expected, n_without_nvidia))
    else:
        rule2_text = "PASS"
    smoke_checks = None
    if args.smoke:
        # A smoke run is a code exercise on a few shots at a small distance: it evaluates no stop
        # rule.  What the same checks saw on the smoke shots is kept apart, in words that are not
        # verdicts, and every rule is given as NOT APPLICABLE.
        smoke_checks = {
            "exact_tier": {"PASS": "no difference on the smoke shots"}.get(rule1a, rule1a),
            "deployed_tier": {"PASS": "no difference outside the margin on the smoke shots",
                              "FAIL": "DIFFERENCES OUTSIDE THE MARGIN (reported; not enforced in a smoke run)"
                              }.get(rule1b, rule1b),
            "cap": {"RESPECTED": "not exceeded on the smoke shots",
                    "EXCEEDED": "exceeded on the smoke shots (reported; not enforced in a smoke run)"
                    }.get(rule1b_cap, rule1b_cap),
            "zero_syndrome": {"PASS": "no correction on the zero syndrome",
                              "FAIL": "A CORRECTION ON THE ZERO SYNDROME (reported; not enforced at this distance)"
                              }.get(rule2_text, rule2_text),
        }
        rule1 = rule1a = rule1b = rule1b_cap = rule2_text = (
            "NOT APPLICABLE (smoke run: a code exercise at a small distance; the stop rules are evaluated only by "
            "the full comparison)")
    if hard is not None:
        code, verdict = EXIT_HARD, "HARD FAILURE"
        print("\nHARD FAILURE (stop rule 1: stop and investigate):\n" + hard)
    elif rule2 is not None:
        code, verdict = EXIT_RULE2, "STOP RULE 2 FIRED"
        print("\n" + rule2)
    elif args.smoke:
        code, verdict = ((EXIT_SOFT, "SMOKE RUN FINISHED WITH FLAGS") if (rep.soft or incomplete)
                         else (EXIT_OK, "SMOKE RUN FINISHED"))
        for line in cap_exceeded:
            print("SMOKE (cap not enforced): " + line)
    elif cap_exceeded:
        code, verdict = EXIT_CAP, "RULE 1b CAP EXCEEDED"
        print("\nRULE 1b CAP EXCEEDED (rule 1a and the margin checks raised no failure):")
        for line in cap_exceeded:
            print("  " + line)
    elif no_margin:
        code, verdict = EXIT_NO_DEPLOYED, "RULE 1a PASSED; RULE 1b NOT EVALUATED (no run in NVIDIA's deployed arithmetic)"
    elif incomplete:
        code, verdict = EXIT_INCOMPLETE, ("RULE 1a PASSED; RULE 1b INCOMPLETE (one of NVIDIA's two modes or one of the "
                                          "unmodified runs is missing, too short or not confirmed): rule 1 is NOT "
                                          "passed")
    elif rep.soft:
        code, verdict = EXIT_SOFT, "RULE 1a AND RULE 1b PASSED, WITH FLAGS (information)"
    else:
        code, verdict = EXIT_OK, "RULE 1a AND RULE 1b PASSED"
    summary = {
        "verdict": verdict, "exit_code": code, "smoke": bool(args.smoke),
        "rule1": rule1, "rule1a": rule1a, "rule1b": rule1b, "rule1b_cap": rule1b_cap,
        "rule1b_incomplete": incomplete,
        "rule2": rule2_text,
        "rule2_examined_on": list(S.rule2_examined), "rule2_pairs_expected": S.rule2_expected,
        "smoke_checks": smoke_checks,
        "compiled_mode": dict(S.compiled_mode),
        "all_cases_finished": bool(finished),
        "hard_failure": hard, "rule2_failure": rule2, "rule1b_failures": S.rule1b_failures,
        "cap_exceeded": cap_exceeded, "flags": rep.soft, "notes": rep.notes,
        "rows": [dict(zip(("case", "basis", "tier", "check", "n", "mismatches", "detail", "verdict"), r)) for r in rep.rows],
        "per_model": per_model, "min_exact_shots": 0 if args.smoke else args.min_exact_shots,
        "decisions_per_shot": dict(S.decisions_per_shot),
        "margins": dict(("%s_d%d_T%d" % mk, v) for mk, v in S.margins.items()),
        "largest_calibration_difference": dict(("%s_d%d_T%d" % mk, v) for mk, v in S.calib_max_all.items()),
        "margin_safety": MARGIN_SAFETY, "near_threshold": NEAR_THRESHOLD, "max_diff_limit": MAX_DIFF_LIMIT,
        "cap_one_in": CAP_ONE_IN,
        "emulation": S.emul_choice, "weights_only_bound": dict(S.apriori),
        "logit_tolerance": {"atol": LOGIT_ATOL, "rtol": LOGIT_RTOL, "tie_eps_used_only_in_messages": EXACT_TIE_EPS},
        "versions": mine_versions, "dump": os.path.abspath(args.dump), "cases": cases,
        "code_fingerprint": S.code_fp, "seconds": time.time() - t_start,
        "seconds_per_shot_my_forward": (S.seconds_forward / S.shots_forward) if S.shots_forward else None,
    }
    write_json(os.path.join(args.out, "compare_summary.json"), summary)
    with open(os.path.join(args.out, "compare_table.txt"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("\nSUMMARY: RULE 1: %s | rule 1a: %s | rule 1b: %s | cap: %s | rule 2: %s"
          % (rule1, rule1a, rule1b, rule1b_cap, rule2_text))
    print("RESULT: %s (exit code %d)" % (verdict, code))
    return code


if __name__ == "__main__":
    sys.exit(main())
