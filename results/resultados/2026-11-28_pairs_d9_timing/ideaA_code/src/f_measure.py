#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
f_measure.py -- MEASUREMENT F (PLAN_MEDIDA_F.md, second text of 2026-11-25, after the independent reader's gate,
reports/44, and before any shot of the measurement): at d = T = 9, Fast model, bases X and Z, at p = 0.003, 0.002,
0.0015 and 0.001 in that order, on the SAME sampled shots, the logical errors of the pipeline (pre-decoder, then
PyMatching) and of PyMatching alone.

    python src/f_measure.py plan-pin                         prints the SHA-256 that the code pins for the plan
    python src/f_measure.py run --out DIR --fast FILE --plan PLAN_MEDIDA_F.md [--require-gpu] [...]
    python src/f_measure.py summarize --out DIR [...]        F_SUMMARY.txt and f_results.json from the checkpoint
    python src/f_measure.py exit-code --out DIR              the exit code that the checkpoint stands for

CLOUD MACHINE ONLY for 'run' (the private Kaggle notebook, one Tesla T4).  'plan-pin', 'summarize' and 'exit-code'
need the standard library only: the numerical modules are imported when 'run' starts.

WHAT 'run' DOES, IN THIS ORDER (it searches nothing, chooses nothing and keeps no fault set; NVIDIA's code is not
run, imported or downloaded; the ledger of rule 3 is not read or written)
  0. refuses to start unless the plan file has the pinned SHA-256 (f_core.PLAN_F_SHA256), Stim is 1.16.0 and
     PyMatching 2.4.0, and no earlier run of the measurement has screened shots (f_ledger.start); opens the ledger
     of the measurement, f_ledger.json; loads the Fast weights (SHA-256 checked) into my copy (model.py) and into
     its single-precision port (screen_torch.TorchScreen, "the screen");
  1. STOP RULE 2 first: the zero syndrome through my copy in double precision and through the screen, per basis
     (exit 11 if a decision equals 1; exit 15 if a screen logit is not finite);
  2. the PORT CHECK at d = 9: 100 sampled shots per basis and p (800 inputs), the screen against my copy in double
     precision with the limits of session 6 (largest difference 1e-3 over the decisions with |logit| < 1 and 1e-2
     over all decisions; no decision that differs while its screen logit is outside the margin of rule 1b; no logit
     that is not finite).  A violation stops the session (exit 15) before any shot of the measurement;
  3. per p, in the plan's order, blocks of 100,000 shots, the two bases alternating block by block (X block 0, Z
     block 0, X block 1, ...).  Block i of the p of order k and basis b is ONE call of Stim's compiled detector
     sampler seeded with 20277000 + 100000 k + 50000 b + i on the project's circuit (circuit.build_circuit).  For
     every shot: o (the sampler's observable), M = PyMatching on the detection events (the matcher of
     pipeline.build_matcher at the same p), P = the pipeline: encode.encode -> the screen -> logit >= 0 ->
     pipeline.postprocess (residual and frame) -> PyMatching on the residual -> frame XOR prediction;
  4. THEN IN DOUBLE PRECISION WITH MY COPY (f_reeval.reevaluate = pipeline.run_network, mode "f64"):
       * EVERY shot of the block on which the screen's pipeline and the matcher differ: its counts are those of
         double precision (f_core.apply_reevaluation);
       * of the other shots with a screen decision inside the margin of rule 1b (|screen logit| <= margin on a
         decision voxel, inclusive), the sample fixed by a hash of the shot, 1 in 10 (f_core.in_sample): the number
         whose outcome changes is reported; THEIR COUNTS STAY THOSE OF THE SCREEN (plan: "those of the screen
         elsewhere");
       * "all of them if they are fewer than 20,000 per p": the others inside the margin are kept until 20,000 are
         reached at that p; if the p ends below 20,000, they are all re-evaluated then (see _complete_rest);
       * every re-evaluated shot is also compared logit by logit with the screen, with the limits of the port check:
         a violation stops the session (exit 15: "in the port check, or on any shot re-evaluated", plan section 5);
  5. a p is cut ONLY BETWEEN BLOCKS (plan section 2).  No block is started
       * once the p's limit (30, 60, 110, 260 minutes) has passed, or the session's own deadline (--deadline-epoch);
       * that could not be finished, with the double-precision passes then waiting, before the end of its step
         (--step-end-epoch): none once  now + (passes waiting) x (seconds per pass) + (time of one block) + 120 s
         passes that end (f_core.may_start_block; the seconds per pass and the time of a block are measured as the
         session goes, f_core.PassClock and BlockClock);
       * while the passes waiting stand for more than 150 s (f_core.must_wait_for_backlog: the backlog is bounded
         by time, not by a number).
     The block in progress is always finished, its double-precision passes included.  "A cut depends on the clock
     and on how many shots had to wait for double precision (the discordant ones and the sampled in-margin ones),
     never on which of the two decoders erred": none of these three rules reads a count by decoder.

THE LEDGER (f_ledger.py) is written BEFORE each block (its 100,000 shots) and before each batch of double-precision
passes; the port check and stop rule 2 are in it too.  THE CHECKPOINT (f_checkpoint.json) is written after EVERY
block: a session killed from outside leaves what it did, and 'summarize' writes the results from it whatever
happened.  ONE RUN: the measurement is not resumed and not repeated (f_ledger.start refuses).

THE SELF-CHECKS NEVER DRAW A SHOT OF THE MEASUREMENT: a network that is not the released weight file is refused
unless the seed bases are the self-checks' own (f_core.selfcheck_seeds_are_apart; reports/44, m3).

EXIT CODES (plan section 5): 0 all four values of p ran to their number of shots; 14 at least one was cut; 10
stopped early (a refused start, the cap of double-precision passes, a signal, an error); 11 rule 2; 15 the screen
disagrees with my copy (in the port check, or on any shot re-evaluated).  What may be said after a stop is fixed by
the plan and applied by f_summary.py (f_core.may_say_sentences).

SPEED (reports/41): the loop over shots is in arrays (Stim's sampler per block, the screen in blocks of 64 launched
one sub-batch ahead so that the processor's work overlaps the card's, pipeline.postprocess on halves of a sub-batch
in two threads, Matching.decode_batch); the double-precision passes of a block run in a separate process while the
next block is screened (f_reeval.Reevaluator).  None of this changes what is computed for a shot.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
import platform
import signal
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import f_core as C  # noqa: E402  (standard library only)
import f_ledger as L  # noqa: E402  (standard library only)

SCREEN_STOP = "MEASUREMENT STOPPED: THE SCREEN DISAGREES WITH MY COPY"
CUT_BY_LIMIT = "its time limit"
CUT_BY_SESSION = "the session's time cap (the clock only; before its own limit)"
CUT_BY_STEP_END = ("the end of the session's step: no block is started that could not be finished before it (the "
                   "clock and the number of passes waiting for double precision; before its own limit)")
CODE_FILES = ("f_core.py", "f_stats.py", "f_ledger.py", "f_reeval.py", "f_measure.py", "f_summary.py",
              "screen_torch.py", "scan_weight1.py", "_util.py", "st_reader.py", "circuit.py", "encode.py", "model.py",
              "pipeline.py")
_T0 = time.time()
_STOP = {"signal": None}

# the numerical modules, set by heavy() (never imported by 'plan-pin', 'summarize', 'exit-code' or the pure tests)
np = stim = pymatching = screen_torch = circuit = encode = model = pipeline = scan_weight1 = f_reeval = None


class Refused(Exception):
    """The start is refused: nothing of the plan is run."""


class Rule2Stop(Exception):
    """Stop rule 2: the zero syndrome gives a correction."""


class Defect(Exception):
    """The program contradicts itself: everything stops."""


class ScreenDisagreement(Exception):
    def __init__(self, details):
        Exception.__init__(self, SCREEN_STOP)
        self.details = details


class Stop(Exception):
    """A stop that the program decides.  kind: WHY (one of f_core.STOP_*); the summary reads it from the checkpoint
    to tell the exit 10 after which a finished p keeps its sentences (the cap of double-precision passes, a signal)
    from every other exit 10 (reports/44, N1)."""

    def __init__(self, code, reason, kind):
        Exception.__init__(self, reason)
        self.code, self.reason, self.kind = int(code), str(reason), str(kind)


def log(*parts):
    sys.stdout.write("[%s +%8.1fs] %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), time.time() - _T0,
                                             " ".join(str(p) for p in parts)))
    sys.stdout.flush()


def heavy():
    """Imports the numerical modules on first use.  screen_torch goes FIRST: it sets CUBLAS_WORKSPACE_CONFIG before
    anything can initialise cuBLAS (PLAN_SESION_4.md section 2, unchanged)."""
    g = globals()
    if g["np"] is None:
        import screen_torch as _screen_torch
        import numpy as _np
        import stim as _stim
        import pymatching as _pymatching
        import circuit as _circuit
        import encode as _encode
        import model as _model
        import pipeline as _pipeline
        import scan_weight1 as _scan_weight1
        import f_reeval as _f_reeval
        g.update({"screen_torch": _screen_torch, "np": _np, "stim": _stim, "pymatching": _pymatching,
                  "circuit": _circuit, "encode": _encode, "model": _model, "pipeline": _pipeline,
                  "scan_weight1": _scan_weight1, "f_reeval": _f_reeval})
    return g


def _on_signal(signum, _frame):
    _STOP["signal"] = int(signum)


def install_signals():
    for name in ("SIGTERM", "SIGINT"):
        try:
            signal.signal(getattr(signal, name), _on_signal)
        except Exception:
            pass


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

RUN_OPTIONS = {
    "out": None, "net_spec": None, "plan_path": None, "prior_ledger": None, "code_hash": None,
    "device": "auto", "require_gpu": False, "screen_block_shots": None,
    "sub_batch": 2048,            # shots handed to the screen at once (32 of its blocks of 64)
    "post_threads": 2,            # threads for pipeline.postprocess on a sub-batch (this one included)
    "f64_workers": 1,             # 1: the double-precision passes run in a separate process; 0: in this one
    "f64_threads": 2,             # linear-algebra threads of that process
    "backlog_wait_s": C.BACKLOG_WAIT_S,           # no new block while the passes waiting stand for more than this
    "step_end_reserve_s": C.STEP_END_RESERVE_S,   # a block must be finished this long before the end of its step
    "step_end_epoch": None,       # the end of the session's step (when its time limit fires); None: not known
    "deadline_epoch": None,       # the session's own deadline: no block is started after it
    "drain_after_stop_s": 90.0,   # after a signal: how long the blocks already screened may wait for their passes
    "changed_list_max": 2000,     # shots whose outcome changed that are listed one by one in the checkpoint
    "trace": False,               # the self-checks only: keep the predictions of every shot in memory (Measurement.trace)
}


def make_config(**overrides):
    """The plan's numbers (f_core.plan_numbers) plus the run options.  The self-checks override some."""
    cfg = C.plan_numbers()
    cfg.update(dict(RUN_OPTIONS))
    for key, value in overrides.items():
        if key not in cfg:
            raise KeyError("unknown configuration key %r" % (key,))
        cfg[key] = value
    return cfg


def validate_config(cfg):
    if not cfg.get("out"):
        raise ValueError("the output folder is needed")
    if not isinstance(cfg.get("net_spec"), dict):
        raise ValueError("the network is needed (net_spec)")
    if [str(b) for b in cfg["bases"]] != list(C.BASES):
        raise ValueError("the bases are X then Z (the blocks alternate between them), got %r" % (cfg["bases"],))
    if int(cfg["d"]) < 3 or int(cfg["d"]) % 2 == 0 or int(cfg["T"]) < 2:
        raise ValueError("d must be odd and >= 3, T >= 2")
    C.validate_table(cfg["table"], cfg["block_shots"], cfg["cap_screened"])
    for key in ("sub_batch", "post_threads", "port_check_shots", "sample_denominator", "block_shots"):
        if int(cfg[key]) < 1:
            raise ValueError("%s must be >= 1" % (key,))
    if int(cfg["sample_all_below"]) < 0 or int(cfg["cap_f64"]) < 0:
        raise ValueError("sample_all_below and cap_f64 must be >= 0")
    if float(cfg["backlog_wait_s"]) < 0.0 or float(cfg["step_end_reserve_s"]) < 0.0:
        raise ValueError("backlog_wait_s and step_end_reserve_s must be >= 0")
    if cfg["net_spec"].get("kind") != "file" and not C.selfcheck_seeds_are_apart(cfg["seed_base"],
                                                                                 cfg["port_check_seed_base"]):
        raise ValueError("a network that is not the released weight file (a self-check) must not draw the shots of "
                         "the measurement: seed_base %r and port_check_seed_base %r are too near the plan's; use "
                         "f_core.SELFCHECK_SEED_BASE and f_core.SELFCHECK_PORT_CHECK_SEED_BASE"
                         % (cfg["seed_base"], cfg["port_check_seed_base"]))
    return True


def versions():
    out = {"python": sys.version.replace("\n", " "), "platform": platform.platform(), "machine": platform.machine(),
           "logical_cpus": os.cpu_count()}
    for name in ("numpy", "stim", "pymatching", "torch"):
        try:
            out[name] = str(getattr(__import__(name), "__version__", "unknown"))
        except Exception as exc:
            out[name] = "NOT IMPORTABLE: %r" % (exc,)
    return out


def code_files_sha256():
    out = {}
    for name in CODE_FILES:
        path = os.path.join(HERE, name)
        out[name] = C.sha256_file(path) if os.path.isfile(path) else None
    return out


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_checkpoint(cfg):
    diffs = C.differences_from_plan(cfg)
    ck = {
        "format": 1,
        "what": "checkpoint of measurement F (PLAN_MEDIDA_F.md), written after every block; f_summary.py makes "
                "f_results.json and F_SUMMARY.txt from it",
        "plan": C.PLAN_NAME, "plan_sha256_pinned": C.PLAN_F_SHA256, "plan_sha256_found": None,
        "state": "running", "exit_code": None, "stop": None,
        "started_utc": C.now_utc(), "updated_utc": C.now_utc(),
        "config": dict((k, cfg[k]) for k in C.PLAN_KEYS),
        "run_options": dict((k, cfg[k]) for k in RUN_OPTIONS if k not in ("net_spec",)),
        "network": dict((k, v) for k, v in (cfg.get("net_spec") or {}).items()),
        "numbers_as_planned": not diffs, "differences_from_plan": diffs,
        "code": {"hash_of_src_and_vm": cfg.get("code_hash"), "files_sha256": code_files_sha256()},
        "weights_sha256": None, "versions": {}, "screen": None, "double_precision": None,
        "rule2": None, "port_check": None, "ps": {}, "order_of_ps": [str(int(r[0])) for r in cfg["table"]],
        "changed_shots": [], "changed_shots_not_listed": 0, "flags": [], "timing": {},
        "ledger_file": C.LEDGER_NAME,
    }
    for (k, p, n, m) in cfg["table"]:
        try:
            nb = C.blocks_per_basis(n, cfg["block_shots"])
        except C.PlanError:
            nb = None
        ck["ps"][str(int(k))] = {
            "order": int(k), "p": float(p), "max_shots_per_basis": int(n), "limit_min": float(m),
            "blocks_per_basis": nb, "status": "not started", "cut_by": None, "started_utc": None, "ended_utc": None,
            "seconds": None, "blocks": [], "blocks_not_counted": [], "shots_made": dict((b, 0) for b in C.BASES),
            "in_margin_concordant_screened": 0, "sample_rule": None, "rest": None, "circuit_sha256": {},
            "matcher": {},
        }
    return ck


# ----------------------------------------------------------------------------
# sampling
# ----------------------------------------------------------------------------

def sample_block(circ, seed, shots):
    """ONE call of Stim's compiled detector sampler, seeded: (dets (shots, detectors) uint8, obs (shots,) uint8).
    A block is defined by this one call (Stim promises the same shots for the same seed only for the same series of
    calls, the same version and the same kind of machine)."""
    shots = int(shots)
    sampler = circ.compile_detector_sampler(seed=int(seed))
    dd, oo = sampler.sample(shots, separate_observables=True)
    dets = np.ascontiguousarray(np.asarray(dd, dtype=np.uint8))
    obs = np.asarray(oo, dtype=np.uint8).reshape(shots, -1)
    if dets.shape[0] != shots or obs.shape[1] != 1:
        raise AssertionError("the sampler returned shapes %r and %r for %d shots" % (dets.shape, obs.shape, shots))
    return dets, np.ascontiguousarray(obs[:, 0])


def shots_sha256(dets, obs):
    """SHA-256 of a block's shots (its shape, the detection events packed 8 to a byte row by row, the observable)."""
    h = hashlib.sha256()
    h.update(("%d|%d|" % (int(dets.shape[0]), int(dets.shape[1]))).encode("ascii"))
    h.update(np.packbits(np.asarray(dets, dtype=np.uint8), axis=1).tobytes())
    h.update(np.ascontiguousarray(np.asarray(obs, dtype=np.uint8)).tobytes())
    return h.hexdigest()


def margin_as_float32(margin):
    """The largest float32 that is <= margin.  For a float32 value a >= 0:  (a as a double) <= margin  exactly when
    a <= this value, so the comparison with the margin of rule 1b can be made in single precision without changing
    any outcome (sessions 4 to 6 converted every logit to double first; reports/16)."""
    m = float(margin)
    m32 = np.float32(m)
    if float(m32) > m:
        m32 = np.nextafter(m32, np.float32(-np.inf))
    nxt = np.nextafter(m32, np.float32(np.inf))
    if not (float(m32) <= m < float(nxt)) or m32.dtype != np.float32:
        raise AssertionError("the margin %r has no float32 threshold (%r, %r)" % (m, m32, nxt))
    return m32


class _PState(object):
    """What one p carries from block to block: the shots inside the margin that the sample does not hold."""

    def __init__(self):
        self.n_in = 0
        self.rest_active = True
        self.rest = []
        self.rest_n = 0          # shots kept in self.rest: passes to make if the p ends below 20,000 in-margin shots


class _Block(object):
    def __init__(self, k, p, b, basis, i, seed, shots):
        self.k, self.p, self.b, self.basis, self.i, self.seed, self.shots = int(k), float(p), int(b), basis, int(i), int(seed), int(shots)
        self.job_id = ("block", self.k, self.b, self.i)
        self.sha = None
        self.screen_counts = [0, 0, 0, 0]
        self.n_in_margin = self.n_in_margin_concordant = self.n_zero = 0
        self.parts = {"j": [], "dets": [], "l32": [], "p32": [], "m": [], "obs": [], "kind": []}
        self.j_re = self.dets_re = self.l32_re = self.p32_re = self.m_re = self.obs_re = self.kind_re = None
        self.n_re = self.n_disc = self.n_samp = 0
        self.t_start = time.time()
        self.t_screened = None
        self.started_utc = C.now_utc()
        self.not_counted = False
        self.closed = False


# ----------------------------------------------------------------------------
# the measurement
# ----------------------------------------------------------------------------

class Measurement(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = cfg["out"]
        self.ck = new_checkpoint(cfg)
        self.ck_path = os.path.join(self.out, C.CHECKPOINT_NAME) if self.out else None
        self.ledger = self.net = self.screen = self.reeval = self.pool = None
        self.circ, self.matcher, self.decm = {}, {}, {}
        self.blocks_waiting = []
        self.results = {}
        self.timing = collections.defaultdict(float)
        self.deadline = float(cfg["deadline_epoch"]) if cfg.get("deadline_epoch") else None
        self.step_end = float(cfg["step_end_epoch"]) if cfg.get("step_end_epoch") else None
        self.pass_clock = C.PassClock()             # seconds per double-precision pass, measured as the session goes
        self.block_clock = C.BlockClock()           # what one more block costs: its screening and its passes
        self.sync_launches = 0                      # launches of the screen that fell back to its synchronous path
        self.stopping = False                       # True once a stop is being handled (drain_after_stop)
        self.d, self.T = int(cfg["d"]), int(cfg["T"])
        self.h = (self.d * self.d - 1) // 2
        self.ndet = 2 * self.T * self.h
        self.nvox = 4 * self.T * self.d * self.d
        self.m32 = None
        self.shots_done = 0
        self.t_shots = 0.0
        self.trace = [] if cfg.get("trace") else None

    # ---- files ---------------------------------------------------------------------------------------------
    def save_checkpoint(self):
        if not self.ck_path:
            return
        self.ck["updated_utc"] = C.now_utc()
        self.ck["timing"] = dict((k, float(v)) for k, v in self.timing.items())
        if self.reeval is not None:
            self.ck["double_precision"] = self.reeval.info()
        self.ck["clocks"] = {
            "seconds_per_double_precision_pass": self.pass_clock.seconds_per_pass(),
            "passes_timed": self.pass_clock.total_passes, "seconds_of_those_passes": self.pass_clock.total_seconds,
            "seconds_to_screen_one_block": self.block_clock.screen_seconds(),
            "passes_of_one_block": self.block_clock.passes(),
            "step_end_epoch": self.step_end, "deadline_epoch": self.deadline,
            "backlog_wait_s": float(self.cfg["backlog_wait_s"]),
            "step_end_reserve_s": float(self.cfg["step_end_reserve_s"]),
            "launches_of_the_screen_that_fell_back_to_the_synchronous_path": self.sync_launches,
            "what": "f_core.must_wait_for_backlog and f_core.may_start_block: the clock and the NUMBER of passes "
                    "waiting, never which decoder erred"}
        C.write_json_strict(self.ck_path, C.json_safe(self.ck))

    def flag(self, text):
        self.ck["flags"].append(text)
        log("FLAG: " + text)

    def _apart(self, name, n):
        try:
            self.ledger.add_apart(name, n)
        except L.CapReached as exc:
            raise Stop(C.EXIT_STOPPED, "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED before the shots: %s" % (exc,),
                       C.STOP_CAP_F64)

    def _check_signal(self):
        if _STOP["signal"] is not None:
            raise Stop(C.EXIT_STOPPED, "stopped by signal %d (the time limit of the step, or a kill from outside)"
                       % (_STOP["signal"],), C.STOP_SIGNAL)

    # ---- 0. the start --------------------------------------------------------------------------------------
    def setup(self):
        cfg = self.cfg
        if self.out:
            os.makedirs(self.out, exist_ok=True)
        try:
            validate_config(cfg)
        except (ValueError, KeyError) as exc:
            raise Refused("configuration: %s" % (exc,))
        if os.path.isfile(self.ck_path):
            # a checkpoint of an earlier start in this folder is never written over: it is put aside under another
            # name (the ledger, opened below, then decides whether this start may run at all)
            aside = "%s.earlier.%d.json" % (self.ck_path[:-len(".json")], int(time.time()))
            os.replace(self.ck_path, aside)
            self.flag("a checkpoint of an earlier start was in the output folder: it is kept as %s"
                      % (os.path.basename(aside),))
        self.save_checkpoint()
        if cfg["check_plan"]:
            ok, sha = C.plan_check(cfg["plan_path"]) if cfg.get("plan_path") else (False, None)
            self.ck["plan_sha256_found"] = sha
            if not ok:
                raise Refused("the plan file %r has SHA-256 %s, the code pins %s (f_core.PLAN_F_SHA256): the "
                              "measurement does not start" % (cfg.get("plan_path"), sha, C.PLAN_F_SHA256))
        else:
            self.flag("the plan file was not checked against its pin (a self-check configuration)")
        heavy()
        v = versions()
        self.ck["versions"] = v
        if cfg["check_versions"]:
            for name, want in (("stim", cfg["stim_version"]), ("pymatching", cfg["pymatching_version"])):
                if v.get(name) != str(want):
                    raise Refused("%s is %s; PLAN_MEDIDA_F.md section 2 fixes %s" % (name, v.get(name), want))
        try:
            self.ledger = L.start(os.path.join(self.out, C.LEDGER_NAME), prior_path=cfg.get("prior_ledger"),
                                  table=cfg["table"], bases=cfg["bases"], cap_screened=cfg["cap_screened"],
                                  cap_f64=cfg["cap_f64"])
        except L.LedgerRefused as exc:
            raise Refused(str(exc))
        spec = cfg["net_spec"]
        try:
            self.net = f_reeval.build_net(spec)
        except (OSError, ValueError) as exc:
            raise Refused("the network cannot be loaded: %s" % (exc,))
        if spec.get("kind") == "file" and self.net.sha256 != cfg["weights_sha256"]:
            raise Refused("the weight file has SHA-256 %s, not %s" % (self.net.sha256, cfg["weights_sha256"]))
        if spec.get("kind") != "file":
            self.flag("THE NETWORK IS NOT THE FAST MODEL: %s (a self-check)" % (self.net.sha256,))
        self.ck["weights_sha256"] = self.net.sha256
        log("network: %d convolutions, SHA-256 %s" % (len(self.net.layers), self.net.sha256))
        # the separate process of the double-precision passes starts before the graphics card is touched
        self.reeval = f_reeval.Reevaluator(spec, self.d, self.T, workers=int(cfg["f64_workers"]),
                                           blas_threads=int(cfg["f64_threads"]), net=self.net, log=log,
                                           stop_asked=lambda: _STOP["signal"] is not None)
        log("double precision: %s" % (self.reeval.start(),))
        try:
            self.screen = screen_torch.TorchScreen(self.net, device=cfg["device"], dtype="float32",
                                                   block_shots=cfg.get("screen_block_shots"),
                                                   require_gpu=bool(cfg["require_gpu"]))
        except screen_torch.ScreenSetupError as exc:
            raise Refused("the screen cannot be built as PLAN_SESION_4.md section 2 fixes it: %s" % (exc,))
        self.ck["screen"] = self.screen.info()
        log("screen: %s, %s, blocks of %d shots" % (self.screen.device, self.screen.dtype_name,
                                                    self.screen.block_shots(self.T, self.d, self.d)))
        if not self.screen.on_gpu:
            self.flag("the screen runs on the processor (its CPU fallback), not on a graphics card")
        encode.stab_maps(self.d)                           # computed once, before any thread reads it
        for basis in cfg["bases"]:
            self.decm[basis] = np.ascontiguousarray(encode.decision_voxel_mask(self.d, self.T, basis).reshape(-1))
        self.m32 = margin_as_float32(cfg["margin"])
        t0 = time.time()
        for (k, p, _n, _m) in cfg["table"]:
            ps = self.ck["ps"][str(int(k))]
            for basis in cfg["bases"]:
                c = circuit.build_circuit(self.d, self.T, basis, p=float(p))
                if c.num_detectors != self.ndet:
                    raise Defect("the circuit at p=%g basis %s has %d detectors, expected %d"
                                 % (p, basis, c.num_detectors, self.ndet))
                matcher, dem = pipeline.build_matcher(c)
                self.circ[(int(k), basis)] = c
                self.matcher[(int(k), basis)] = matcher
                ps["circuit_sha256"][basis] = sha256_text(str(c))
                ps["matcher"][basis] = {"decomposed_model_sha256": sha256_text(str(dem)),
                                        "detectors": int(c.num_detectors),
                                        "edges": int(getattr(matcher, "num_edges", -1))}
        log("circuits and matchers at d=%d T=%d for %d values of p and %d bases (%.1f s)"
            % (self.d, self.T, len(cfg["table"]), len(cfg["bases"]), time.time() - t0))
        if int(cfg["post_threads"]) > 1:
            import concurrent.futures
            self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=int(cfg["post_threads"]) - 1)
        self.save_checkpoint()

    # ---- 1. stop rule 2 ------------------------------------------------------------------------------------
    def rule2(self):
        cfg = self.cfg
        out = {"bases": {}, "fires": False, "port_non_finite": 0,
               "what": "the zero syndrome through my copy in double precision and through the screen, per basis "
                       "(the network's input for the zero syndrome does not depend on p)"}
        for basis in cfg["bases"]:
            self._apart("rule2_f64", 1)
            self._apart("rule2_screen", 1)
            mine = scan_weight1.zero_syndrome_check(self.net, self.d, self.T, basis, None, "fused")["f64"]
            port = screen_torch.port_zero_syndrome(self.screen, self.d, self.T, basis)
            out["bases"][basis] = {"my_copy_f64": mine, "port": port}
            out["port_non_finite"] += int(port.get("non_finite", 0) or 0)
            if int(mine["n_decisions_on"]) > 0 or int(port["n_decisions_on"]) > 0:
                out["fires"] = True
        self.ck["rule2"] = out
        self.save_checkpoint()
        if out["fires"]:
            raise Rule2Stop("STOP RULE 2: the zero syndrome gives a correction (my copy or the screen); see 'rule2' "
                            "in %s" % (C.CHECKPOINT_NAME,))
        if out["port_non_finite"] > 0:
            raise ScreenDisagreement({"message": SCREEN_STOP, "exit_code": C.EXIT_SCREEN, "where": "stop rule 2",
                                      "what": "the screen's logits of the zero syndrome are not all finite",
                                      "rule2": out, "utc": C.now_utc()})
        log("stop rule 2: no decision equals 1 on the zero syndrome (my copy and the screen, both bases)")

    # ---- 2. the port check ---------------------------------------------------------------------------------
    def _limits(self):
        cfg = self.cfg
        return {"delta_near": float(cfg["delta_near_limit"]), "delta_all": float(cfg["delta_all_limit"]),
                "near": float(cfg["near_threshold"]), "margin": float(cfg["margin"])}

    def port_check(self):
        cfg = self.cfg
        n = int(cfg["port_check_shots"])
        lim = self._limits()
        report = {"plan": "PLAN_MEDIDA_F.md section 2: a port check at d = 9, %d sampled shots per basis and p, the "
                          "limits of session 6" % (n,),
                  "passed": True, "limits": lim, "screen": self.screen.info(), "cases": [],
                  "started_utc": C.now_utc(),
                  "statement": "the screen's soundness rests on measured differences, not on a proof"}
        for (k, p, _n, _m) in cfg["table"]:
            for b, basis in enumerate(cfg["bases"]):
                self._check_signal()
                seed = C.port_check_seed(k, b, cfg["port_check_seed_base"])
                dets, _obs = sample_block(self.circ[(int(k), basis)], seed, n)
                x = encode.encode(dets, self.d, self.T, basis)
                self._apart("port_check_screen", n)
                self._apart("port_check_f64", n)
                t0 = time.time()
                l32 = self.screen.logits(x)
                t1 = time.time()
                l64 = model.forward_batched(self.net, x, mode="f64")
                t2 = time.time()
                dm = self.decm[basis]
                nonfinite = int((~np.isfinite(np.asarray(l32))).sum())
                cmp = screen_torch.compare_logits(l32, l64, dm, lim["margin"], lim["near"])
                bad = screen_torch.violations(cmp, lim["delta_near"], lim["delta_all"])
                case = {"order": int(k), "p": float(p), "basis": basis, "seed": int(seed), "inputs": n,
                        "delta_near": screen_torch.delta_summary(cmp["delta_near"]),
                        "delta_all": screen_torch.delta_summary(cmp["delta_all"]),
                        "decisions_differing_outside_the_margin": int(cmp["flips_outside"].sum()),
                        "decisions_differing_inside_the_margin": int(cmp["flips_inside"].sum()),
                        "inputs_with_a_screen_decision_inside_the_margin": int(cmp["in_margin32"].sum()),
                        "non_finite_screen_logits": nonfinite, "inputs_violating_a_limit": int(bad.sum()),
                        "seconds_screen": t1 - t0, "seconds_my_copy": t2 - t1,
                        "violations": [{"input": int(q), "delta_near": float(cmp["delta_near"][q]),
                                        "delta_all": float(cmp["delta_all"][q]),
                                        "flips_outside": int(cmp["flips_outside"][q]),
                                        "first_differences": screen_torch.first_differences(
                                            l32[int(q)], l64[int(q)], dm, lim["margin"],
                                            (4, self.T, self.d, self.d))}
                                       for q in np.flatnonzero(bad)[:20]]}
                report["cases"].append(case)
                if bool(bad.any()) or nonfinite > 0:
                    report["passed"] = False
                log("port check p=%g basis %s: %d inputs; largest difference near the threshold %s, over all "
                    "decisions %s; %d inputs violate a limit; %d screen logits not finite; my copy %.3f s per pass"
                    % (p, basis, n, case["delta_near"]["largest"], case["delta_all"]["largest"], int(bad.sum()),
                       nonfinite, (t2 - t1) / max(n, 1)))
        report["finished_utc"] = C.now_utc()
        report["inputs_in_all"] = sum(c["inputs"] for c in report["cases"])
        C.write_json_strict(os.path.join(self.out, C.PORT_CHECK_NAME), C.json_safe(report))
        largest = [c["delta_all"]["largest"] for c in report["cases"] if c["delta_all"]["largest"] is not None]
        near = [c["delta_near"]["largest"] for c in report["cases"] if c["delta_near"]["largest"] is not None]
        self.ck["port_check"] = {
            "passed": report["passed"], "inputs": report["inputs_in_all"], "limits": lim, "file": C.PORT_CHECK_NAME,
            "largest_difference_over_all_decisions": max(largest) if largest else None,
            "largest_difference_near_the_threshold": max(near) if near else None,
            "decisions_differing_outside_the_margin": sum(c["decisions_differing_outside_the_margin"]
                                                          for c in report["cases"]),
            "decisions_differing_inside_the_margin": sum(c["decisions_differing_inside_the_margin"]
                                                         for c in report["cases"]),
            "non_finite_screen_logits": sum(c["non_finite_screen_logits"] for c in report["cases"]),
            "inputs_violating_a_limit": sum(c["inputs_violating_a_limit"] for c in report["cases"]),
            "seconds_per_double_precision_pass": (sum(c["seconds_my_copy"] for c in report["cases"])
                                                  / max(report["inputs_in_all"], 1))}
        # until a pass of the measurement is timed, a pass is taken to cost three times what it cost here (the port
        # check ran alone, with every thread; the passes of the measurement share the processor with the screening)
        measured = self.ck["port_check"]["seconds_per_double_precision_pass"]
        self.pass_clock.initial = max(0.1, 3.0 * float(measured))
        self.save_checkpoint()
        if not report["passed"]:
            raise ScreenDisagreement({"message": SCREEN_STOP, "exit_code": C.EXIT_SCREEN, "where": "the port check",
                                      "port_check": self.ck["port_check"], "file": C.PORT_CHECK_NAME,
                                      "utc": C.now_utc()})
        log("port check passed: %d inputs" % (report["inputs_in_all"],))

    # ---- 3. the shots ---------------------------------------------------------------------------------------
    def _time_over(self, t_p0, limit_s):
        now = time.time()
        if now - t_p0 >= limit_s:
            return CUT_BY_LIMIT
        if self.deadline is not None and now >= self.deadline:
            return CUT_BY_SESSION
        return None

    def run_all(self):
        for row in self.cfg["table"]:
            self.run_p(row)

    def run_p(self, row):
        cfg = self.cfg
        k, p, max_shots, limit_min = int(row[0]), float(row[1]), int(row[2]), float(row[3])
        ps = self.ck["ps"][str(k)]
        nb = C.blocks_per_basis(max_shots, cfg["block_shots"])
        st = _PState()
        ps.update({"status": "running", "started_utc": C.now_utc()})
        log("===== p = %g (order %d): up to %d blocks of %d shots per basis, time limit %g min ====="
            % (p, k, nb, int(cfg["block_shots"]), limit_min))
        self.save_checkpoint()
        t0 = time.time()                           # the clock of this p starts when its first block can start
        cut = None
        for b, i in C.block_schedule(nb):
            # (a) the backlog of double-precision passes is bounded by TIME: no new block while the passes waiting
            #     stand for more than backlog_wait_s (reports/44, B1)
            while C.must_wait_for_backlog(self.reeval.pending_passes(), self.pass_clock.seconds_per_pass(),
                                          cfg["backlog_wait_s"]):
                self._check_signal()
                self._drain(wait_one=True)
            # (b) the p's own limit, and the session's deadline
            cut = self._time_over(t0, 60.0 * limit_min)
            # (c) no block that could not be finished, with the passes then waiting, before the end of its step.
            #     'waiting' counts every pass that would have to be made if the p ended now: those handed over and,
            #     while the p may still end below 20,000 in-margin shots, those kept for that case
            spp = self.pass_clock.seconds_per_pass()
            waiting = self.reeval.pending_passes() + (st.rest_n if st.rest_active else 0)
            block_s = self.block_clock.seconds(spp, all_of_them=st.rest_active)
            now = time.time()
            if cut is None and not C.may_start_block(now, self.step_end, waiting, spp, block_s,
                                                     cfg["step_end_reserve_s"]):
                cut = CUT_BY_STEP_END
            if cut is not None:
                # the numbers that the cut was decided with, for EVERY p that is cut (reports/44, N4): the clock, the
                # passes waiting, the measured seconds per pass, the time of one block.  None of them is a count by
                # decoder.  f_summary.py copies them into f_results.json and prints them.
                ps["cut_detail"] = {
                    "cut_by": cut, "utc": C.now_utc(), "block_not_started": {"basis": cfg["bases"][b], "block": int(i)},
                    "clock_epoch": now, "step_end_epoch": self.step_end, "deadline_epoch": self.deadline,
                    "seconds_of_this_p_used": now - t0, "limit_seconds_of_this_p": 60.0 * limit_min,
                    "seconds_to_the_end_of_the_step": None if self.step_end is None else self.step_end - now,
                    "seconds_to_the_deadline_of_the_session": None if self.deadline is None else self.deadline - now,
                    "passes_waiting": int(waiting), "seconds_per_pass": spp,
                    "passes_timed_so_far": int(self.pass_clock.total_passes),
                    "seconds_the_passes_waiting_stand_for": C.backlog_seconds(waiting, spp),
                    "seconds_of_one_block": block_s, "reserve_s": float(cfg["step_end_reserve_s"]),
                    "seconds_needed_to_start_one_more_block": (C.backlog_seconds(waiting, spp) + block_s
                                                               + float(cfg["step_end_reserve_s"])),
                    "rule": "a block may start only when now + passes waiting x seconds per pass + time of one block "
                            "+ reserve <= the end of the step, and while neither the p's limit nor the session's "
                            "deadline has passed (f_core.may_start_block)"}
                log("p = %g: no block is started any more: cut by %s (%.1f min used; %d passes waiting at %.4f s each; "
                    "one block %.1f s)" % (p, cut, (now - t0) / 60.0, int(waiting), spp, block_s))
                break
            self._check_signal()
            self.run_block(st, k, p, b, i)
            self._drain()
        self._drain(wait_all=True)                 # the blocks in progress end: their double-precision passes
        self._complete_rest(st, k, ps)
        ps.update({"status": "cut" if cut else "complete", "cut_by": cut, "ended_utc": C.now_utc(),
                   "seconds": time.time() - t0})
        made = ps["shots_made"]
        log("p = %g: %s; shots made: %s; %.1f min" % (p, ("CUT BY " + cut) if cut else "complete",
                                                       ", ".join("%s %d" % (bb, made[bb]) for bb in cfg["bases"]),
                                                       (time.time() - t0) / 60.0))
        self.save_checkpoint()

    def _postprocess(self, dets, dec5, basis):
        """pipeline.postprocess on a sub-batch, on contiguous pieces in threads (the function is unchanged; the
        pieces are put back in order)."""
        n = int(dets.shape[0])
        parts = int(self.cfg["post_threads"])
        if self.pool is None or parts < 2 or n < 64 * parts:
            return pipeline.postprocess(dets, dec5, self.d, self.T, basis)
        cuts = [(n * q) // parts for q in range(parts + 1)]
        futures = [self.pool.submit(pipeline.postprocess, dets[cuts[q]:cuts[q + 1]], dec5[cuts[q]:cuts[q + 1]],
                                    self.d, self.T, basis) for q in range(1, parts)]
        first = pipeline.postprocess(dets[:cuts[1]], dec5[:cuts[1]], self.d, self.T, basis)
        pieces = [first] + [f.result() for f in futures]
        return (np.concatenate([q[0] for q in pieces], axis=0), np.concatenate([q[1] for q in pieces], axis=0))

    def run_block(self, st, k, p, b, i):
        cfg = self.cfg
        basis = cfg["bases"][b]
        shots = int(cfg["block_shots"])
        seed = C.block_seed(k, b, i, cfg["seed_base"])
        try:
            self.ledger.reserve_screened(k, basis, shots)             # written BEFORE the block
        except L.CapReached as exc:
            # (cannot happen with the plan's numbers: the cap is the sum of the table.  It is not one of the three
            # causes after which a finished p keeps its sentences.)
            raise Stop(C.EXIT_STOPPED, "THE CAP OF SCREENED SHOTS IS REACHED: %s" % (exc,), C.STOP_CAP_SCREENED)
        blk = _Block(k, p, b, basis, i, seed, shots)
        try:
            t0 = time.time()
            dets_all, obs_all = sample_block(self.circ[(k, basis)], seed, shots)
            if dets_all.shape[1] != self.ndet:
                raise Defect("block of %d detectors, expected %d" % (dets_all.shape[1], self.ndet))
            blk.sha = shots_sha256(dets_all, obs_all)
            blk.n_zero = int((~dets_all.any(axis=1)).sum())
            self.timing["sampling"] += time.time() - t0
            sub = int(cfg["sub_batch"])
            ahead = None
            for s in range(0, shots, sub):
                self._check_signal()
                e = min(shots, s + sub)
                t0 = time.time()
                dets = dets_all[s:e]
                x = encode.encode(dets, self.d, self.T, basis)
                self.timing["encode"] += time.time() - t0
                t0 = time.time()
                handle = self.screen.launch(x)                        # the card works while the processor goes on
                self.timing["screen_launch"] += time.time() - t0
                if self.screen.on_gpu and handle.__class__.__name__ != "_Pending":
                    # screen_torch.launch caught a RuntimeError and computed the sub-batch at once (reports/44, m5)
                    self.sync_launches += 1
                    if self.sync_launches == 1:
                        self.flag("the graphics card is used, but a launch of the screen fell back to its "
                                  "synchronous path (p=%g basis %s block %d): from here on the card's work may not "
                                  "overlap the processor's and a p may be cut sooner; the counts are not affected; "
                                  "the number of such launches is in the checkpoint ('clocks')" % (p, basis, i))
                if ahead is not None:
                    self._finish_sub(st, blk, *ahead)
                ahead = (handle, s, e, dets, obs_all[s:e])
            if ahead is not None:
                self._finish_sub(st, blk, *ahead)
            self._submit_block(blk)
        except BaseException as exc:
            if blk not in self.blocks_waiting:
                self._not_counted(blk, "interrupted while it was screened (%s)" % (type(exc).__name__,))
            raise

    def _finish_sub(self, st, blk, handle, s, e, dets, obs):
        """One sub-batch of a block: the screen's logits, the decisions, the residual and the frame, the two
        matchings, the four counts by the screen, and which shots go to double precision."""
        cfg = self.cfg
        n = e - s
        t0 = time.time()
        l32 = handle.result()
        self.timing["screen_wait"] += time.time() - t0
        t0 = time.time()
        flat = np.asarray(l32).reshape(n, self.nvox)
        if flat.dtype != np.float32:
            raise Defect("the screen returned %r, not float32" % (flat.dtype,))
        if not bool(np.isfinite(flat).all()):
            raise ScreenDisagreement(self._nonfinite_details(blk, s, flat))
        dec = (flat >= 0).astype(np.uint8)                            # pipeline.threshold: logit >= 0, inclusive
        dm = self.decm[blk.basis]
        inm = ((np.abs(flat) <= self.m32) & dm).any(axis=1)           # a decision with |screen logit| <= margin
        pre, res = self._postprocess(dets, dec.reshape(n, 4, self.T, self.d, self.d), blk.basis)
        self.timing["postprocess"] += time.time() - t0
        t0 = time.time()
        matcher = self.matcher[(blk.k, blk.basis)]
        m_pred = pipeline.pm_decode(matcher, dets)                    # M: PyMatching alone
        p_pred = (pre ^ pipeline.pm_decode(matcher, res)).astype(np.uint8)   # P: frame XOR PyMatching on the residual
        self.timing["matching"] += time.time() - t0
        t0 = time.time()
        pw = p_pred != obs
        mw = m_pred != obs
        cnt = np.bincount(pw.astype(np.int64) + 2 * mw.astype(np.int64), minlength=4)
        for c in range(4):
            blk.screen_counts[c] += int(cnt[c])
        disc = pw != mw
        cand = inm & ~disc
        if self.trace is not None:
            self.trace.append({"what": "screened", "k": blk.k, "basis": blk.basis, "i": blk.i, "s": int(s),
                               "p32": p_pred.copy(), "m": m_pred.copy(), "obs": np.array(obs), "inm": inm.copy()})
        disc_idx = np.flatnonzero(disc)
        cand_idx = np.flatnonzero(cand)
        nc = int(cand_idx.size)
        blk.n_in_margin += int(inm.sum())
        blk.n_in_margin_concordant += nc
        in_s = np.zeros(nc, dtype=bool)
        den = int(cfg["sample_denominator"])
        for q in range(nc):
            in_s[q] = C.in_sample(blk.k, blk.b, blk.i, s + int(cand_idx[q]), den)
        samp_idx = cand_idx[in_s]
        rows = np.concatenate([disc_idx, samp_idx])
        kinds = np.concatenate([np.ones(disc_idx.size, dtype=np.uint8), np.full(samp_idx.size, 2, dtype=np.uint8)])
        if rows.size:
            order = np.argsort(rows, kind="stable")
            rows, kinds = rows[order], kinds[order]
            blk.parts["j"].append(s + rows.astype(np.int64))
            blk.parts["dets"].append(dets[rows])
            blk.parts["l32"].append(flat[rows])
            blk.parts["p32"].append(p_pred[rows])
            blk.parts["m"].append(m_pred[rows])
            blk.parts["obs"].append(obs[rows])
            blk.parts["kind"].append(kinds)
        # the others inside the margin: kept only while they may still be "fewer than 20,000" at this p
        st.n_in += nc
        if st.rest_active:
            if st.n_in >= int(cfg["sample_all_below"]):
                st.rest_active = False
                st.rest = []
                st.rest_n = 0
            else:
                rest_idx = cand_idx[~in_s]
                if rest_idx.size:
                    st.rest.append({"b": blk.b, "basis": blk.basis, "i": blk.i, "j": s + rest_idx.astype(np.int64),
                                    "dets": dets[rest_idx], "l32": flat[rest_idx], "p32": p_pred[rest_idx],
                                    "m": m_pred[rest_idx], "obs": obs[rest_idx]})
                    st.rest_n += int(rest_idx.size)
        self.timing["bookkeeping"] += time.time() - t0

    def _submit_block(self, blk):
        """The block is screened: its double-precision passes are counted in the ledger, then handed over."""
        blk.t_screened = time.time()
        parts, blk.parts = blk.parts, None
        if parts["j"]:
            blk.j_re = np.concatenate(parts["j"])
            blk.dets_re = np.concatenate(parts["dets"], axis=0)
            blk.l32_re = np.concatenate(parts["l32"], axis=0)
            blk.p32_re = np.concatenate(parts["p32"])
            blk.m_re = np.concatenate(parts["m"])
            blk.obs_re = np.concatenate(parts["obs"])
            blk.kind_re = np.concatenate(parts["kind"])
        else:
            blk.j_re = np.zeros(0, dtype=np.int64)
            blk.dets_re = np.zeros((0, self.ndet), dtype=np.uint8)
            blk.l32_re = np.zeros((0, self.nvox), dtype=np.float32)
            blk.p32_re = blk.m_re = blk.obs_re = blk.kind_re = np.zeros(0, dtype=np.uint8)
        blk.n_re = int(blk.j_re.size)
        blk.n_disc = int((blk.kind_re == 1).sum())
        blk.n_samp = int((blk.kind_re == 2).sum())
        if sum(blk.screen_counts) != blk.shots:
            raise Defect("the four counts of a block add up to %d, not to its %d shots"
                         % (sum(blk.screen_counts), blk.shots))
        if blk.n_disc != blk.screen_counts[C.CAT_PIPELINE_ONLY] + blk.screen_counts[C.CAT_MATCHER_ONLY]:
            raise Defect("%d discordant shots were set apart, the counts say %d"
                         % (blk.n_disc, blk.screen_counts[C.CAT_PIPELINE_ONLY] + blk.screen_counts[C.CAT_MATCHER_ONLY]))
        dt = blk.t_screened - blk.t_start
        self.shots_done += blk.shots
        self.t_shots += dt
        # what one more block costs (f_core.BlockClock): the passes it sends now, and those it would need if every
        # concordant in-margin shot had to be re-evaluated; numbers of shots, never which decoder erred
        self.block_clock.add(dt, blk.n_re, blk.n_disc + blk.n_in_margin_concordant)
        log("p=%g %s block %d (seed %d): %d shots screened in %.1f s (%.0f shots/s; %.0f over the session); by the "
            "screen: %s; inside the margin %d; to double precision: %d discordant + %d of the sample"
            % (blk.p, blk.basis, blk.i, blk.seed, blk.shots, dt, blk.shots / max(dt, 1e-9),
               self.shots_done / max(self.t_shots, 1e-9), _counts_text(blk.screen_counts), blk.n_in_margin,
               blk.n_disc, blk.n_samp))
        if blk.n_re:
            try:
                self.ledger.reserve_f64(blk.k, blk.basis, {"discordant": blk.n_disc, "sample": blk.n_samp})
            except L.CapReached as exc:
                self._not_counted(blk, "the cap of double-precision passes left no room for its %d passes" % (blk.n_re,))
                raise Stop(C.EXIT_STOPPED, "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED: %s.  PLAN_MEDIDA_F.md "
                                           "section 3: the session stops and says so" % (exc,), C.STOP_CAP_F64)
            self.reeval.submit(blk.job_id, blk.basis, blk.dets_re)
        self.blocks_waiting.append(blk)

    def _drain(self, wait_all=False, wait_one=False):
        """Takes the double-precision jobs that are back and closes, in order, every block whose passes are back."""
        while True:
            need = bool(self.blocks_waiting) and (wait_all or wait_one)
            for job_id, res in self.reeval.collect(wait=need):
                self._take(job_id, res)
            while self.blocks_waiting and (self.blocks_waiting[0].n_re == 0
                                           or self.blocks_waiting[0].job_id in self.results):
                blk = self.blocks_waiting.pop(0)
                try:
                    self._close_block(blk, self.results.pop(blk.job_id, None))
                except BaseException as exc:
                    # the block is in neither list yet: it is written down as not counted before the stop goes on
                    # (the ledger counts its shots and its passes; reports/44, m1)
                    if not blk.closed:
                        self._not_counted(blk, "closing it stopped the session (%s): its shots and its "
                                               "double-precision passes stay counted in the ledger"
                                          % (type(exc).__name__,))
                    raise
            if self.reeval.mode == "stopped":
                # a stop was asked and the separate process is gone: nothing more comes back, nothing is recomputed
                if self.stopping:
                    return
                raise Stop(C.EXIT_STOPPED, "stopped by a signal (the time limit of the step, or a kill from outside): "
                                           "the separate process of double precision is gone, and after a stop its "
                                           "jobs are not recomputed", C.STOP_SIGNAL)
            if self.blocks_waiting and self.reeval.pending_jobs() == 0:
                raise Defect("the double-precision passes of block %r were lost" % (self.blocks_waiting[0].job_id,))
            if wait_all and self.blocks_waiting:
                self._check_signal()
                continue
            return

    def _take(self, job_id, res):
        """A double-precision job is back: its result is kept, and the time its passes took feeds the running
        measure of the seconds per pass (f_core.PassClock)."""
        self.results[job_id] = res
        try:
            self.pass_clock.add(float(res.get("seconds", 0.0)), int(len(res["pre_L"])))
        except Exception:
            pass

    def _evaluate_f64(self, k, basis, dets, l32, p32, m_pred, obs, js, res, where):
        """The double-precision result of re-evaluated shots against the screen: the limits of the port check
        (ScreenDisagreement), then the outcome of each shot by the screen and by double precision."""
        lim = self._limits()
        n = int(dets.shape[0])
        t0 = time.time()
        l64 = np.asarray(res["logits"], dtype=np.float64).reshape(n, self.nvox)
        cmp = screen_torch.compare_logits(l32, l64, self.decm[basis], lim["margin"], lim["near"])
        bad = screen_torch.violations(cmp, lim["delta_near"], lim["delta_all"])
        if bool(bad.any()):
            raise ScreenDisagreement(self._violation_details(where, basis, js, bad, cmp, l32, l64))
        p64 = (np.asarray(res["pre_L"], dtype=np.uint8)
               ^ pipeline.pm_decode(self.matcher[(k, basis)], res["residual"])).astype(np.uint8)
        mw = (m_pred != obs).astype(np.int64)
        cat32 = (p32 != obs).astype(np.int64) + 2 * mw
        cat64 = (p64 != obs).astype(np.int64) + 2 * mw
        same = (np.asarray(cmp["flips_inside"]) == 0) & (np.asarray(cmp["flips_outside"]) == 0)
        if bool((same & (cat32 != cat64)).any()):
            raise Defect("%s: a shot whose decisions are the same by the screen and by double precision has two "
                         "different outcomes: the rows of the two evaluations do not correspond" % (where,))
        agree = {"delta_near_max": float(np.max(cmp["delta_near"])) if n else None,
                 "delta_all_max": float(np.max(cmp["delta_all"])) if n else None,
                 "decisions_differing_inside_the_margin": int(np.sum(cmp["flips_inside"])),
                 "decisions_differing_outside_the_margin": int(np.sum(cmp["flips_outside"])),
                 "shots_with_a_differing_decision": int((np.asarray(cmp["flips_inside"]) > 0).sum()),
                 "shots": n}
        self.timing["compare_and_match_f64"] += time.time() - t0
        return cat32, cat64, agree

    def _moves(self, cat32, cat64, sel):
        out = {}
        for a, c in zip(cat32[sel].tolist(), cat64[sel].tolist()):
            if a != c:
                key = "%s>%s" % (C.CATS[a], C.CATS[c])
                out[key] = out.get(key, 0) + 1
        return out

    def _list_changed(self, k, p, basis, blocks, group, js, cat32, cat64, sel):
        """Lists, one by one, the shots of sel whose outcome changed.  blocks: the block of every row (an array),
        or one block for all of them (an integer)."""
        one = not hasattr(blocks, "__len__")
        for q in np.flatnonzero(sel & (cat32 != cat64)).tolist():
            if len(self.ck["changed_shots"]) >= int(self.cfg["changed_list_max"]):
                self.ck["changed_shots_not_listed"] += 1
                continue
            self.ck["changed_shots"].append({"order": int(k), "p": float(p), "basis": basis,
                                             "block": int(blocks) if one else int(blocks[q]),
                                             "index_in_block": int(js[q]), "group": group,
                                             "by_the_screen": C.CATS[int(cat32[q])],
                                             "by_double_precision": C.CATS[int(cat64[q])]})

    def _close_block(self, blk, res):
        """The block's four counts after the re-evaluation, its record, and the checkpoint."""
        removed = [0, 0, 0, 0]
        added = [0, 0, 0, 0]
        changed = {"discordant": 0, "sample": 0}
        moves = {"discordant": {}, "sample": {}}
        agree = None
        if blk.n_re:
            if res is None:
                raise Defect("block %r is closed without its double-precision passes" % (blk.job_id,))
            where = "p=%g basis %s block %d" % (blk.p, blk.basis, blk.i)
            cat32, cat64, agree = self._evaluate_f64(blk.k, blk.basis, blk.dets_re, blk.l32_re, blk.p32_re, blk.m_re,
                                                     blk.obs_re, blk.j_re, res, where)
            is_d = blk.kind_re == 1
            if self.trace is not None:
                self.trace.append({"what": "reevaluated", "k": blk.k, "basis": blk.basis, "i": blk.i,
                                   "j": blk.j_re.copy(), "discordant": is_d.copy(), "cat32": cat32.copy(),
                                   "cat64": cat64.copy()})
            removed = [int(v) for v in np.bincount(cat32[is_d], minlength=4)]
            added = [int(v) for v in np.bincount(cat64[is_d], minlength=4)]
            for name, sel in (("discordant", is_d), ("sample", ~is_d)):
                changed[name] = int((sel & (cat32 != cat64)).sum())
                moves[name] = self._moves(cat32, cat64, sel)
                self._list_changed(blk.k, blk.p, blk.basis, blk.i, name, blk.j_re, cat32, cat64, sel)
        try:
            final = C.apply_reevaluation(blk.screen_counts, removed, added)
        except C.PlanError as exc:
            raise Defect("block %r: %s" % (blk.job_id, exc))
        now = time.time()
        dt = (blk.t_screened or now) - blk.t_start
        rec = {"order": blk.k, "p": blk.p, "basis": blk.basis, "basis_index": blk.b, "block": blk.i, "seed": blk.seed,
               "shots": blk.shots, "shots_sha256": blk.sha, "status": "complete",
               "counts_by_the_screen": C.counts_dict(blk.screen_counts), "counts": C.counts_dict(final),
               "zero_syndrome_shots": blk.n_zero,
               "screen_in_margin_shots": blk.n_in_margin, "in_margin_concordant": blk.n_in_margin_concordant,
               "reevaluated": {"discordant": blk.n_disc, "sample": blk.n_samp},
               "changed": {"discordant": changed["discordant"], "sample": changed["sample"],
                           "discordant_moves": moves["discordant"], "sample_moves": moves["sample"]},
               "agreement_with_the_screen": agree, "started_utc": blk.started_utc, "closed_utc": C.now_utc(),
               "seconds": {"screened": dt, "until_closed": now - blk.t_start},
               "shots_per_second": blk.shots / max(dt, 1e-9)}
        ps = self.ck["ps"][str(blk.k)]
        ps["blocks"].append(rec)
        blk.closed = True
        ps["shots_made"][blk.basis] = int(ps["shots_made"].get(blk.basis, 0)) + blk.shots
        if changed["discordant"] or changed["sample"]:
            log("p=%g %s block %d closed: %d outcome(s) changed in double precision (discordant %d, sample %d); "
                "counts: %s" % (blk.p, blk.basis, blk.i, changed["discordant"] + changed["sample"],
                                changed["discordant"], changed["sample"], _counts_text(final)))
        blk.dets_re = blk.l32_re = None
        self.save_checkpoint()

    def _not_counted(self, blk, why):
        if blk.not_counted:
            return
        blk.not_counted = True
        ps = self.ck["ps"][str(blk.k)]
        ps["blocks_not_counted"].append({
            "order": blk.k, "p": blk.p, "basis": blk.basis, "block": blk.i, "seed": blk.seed, "shots": blk.shots,
            "why": why, "counted_in_the_ledger": True,
            "counts_by_the_screen_so_far (NOT part of any result)": C.counts_dict(blk.screen_counts)})
        log("p=%g %s block %d is NOT counted: %s" % (blk.p, blk.basis, blk.i, why))

    def _wait_for(self, job_id):
        while job_id not in self.results:
            self._check_signal()
            for jid, res in self.reeval.collect(wait=True):
                self._take(jid, res)
            if job_id not in self.results and self.reeval.pending_jobs() == 0:
                raise Defect("the double-precision job %r was lost" % (job_id,))
        return self.results.pop(job_id)

    def _complete_rest(self, st, k, ps):
        """Plan section 2: "a sample fixed by a hash of the shot (1 in 10; all of them if they are fewer than 20,000
        per p)".  Whether they are fewer than 20,000 is known when the p ends: until 20,000 are reached the shots
        inside the margin that the sample does not hold are kept, and if the p ends below 20,000 they are all
        re-evaluated here.  Their counts stay those of the screen; the number whose outcome changes is reported."""
        cfg = self.cfg
        below = st.n_in < int(cfg["sample_all_below"])
        ps["in_margin_concordant_screened"] = int(st.n_in)
        ps["sample_rule"] = ("all of them: fewer than %d at this p" % (int(cfg["sample_all_below"]),) if below else
                             "1 in %d, fixed by a hash of the shot: %d or more at this p"
                             % (int(cfg["sample_denominator"]), int(cfg["sample_all_below"])))
        rest = {"needed": bool(below), "reevaluated": 0, "changed": 0, "moves": {}, "by_basis": {},
                "agreement_with_the_screen": []}
        parts_all, st.rest = st.rest, []
        if below and parts_all:
            p = float(ps["p"])
            for basis in cfg["bases"]:
                parts = [r for r in parts_all if r["basis"] == basis]
                if not parts:
                    continue
                dets = np.concatenate([r["dets"] for r in parts], axis=0)
                l32 = np.concatenate([r["l32"] for r in parts], axis=0)
                p32 = np.concatenate([r["p32"] for r in parts])
                m_pred = np.concatenate([r["m"] for r in parts])
                obs = np.concatenate([r["obs"] for r in parts])
                js = np.concatenate([r["j"] for r in parts])
                blocks = np.concatenate([np.full(r["j"].size, r["i"], dtype=np.int64) for r in parts])
                n = int(dets.shape[0])
                try:
                    self.ledger.reserve_f64(k, basis, {"rest": n})
                except L.CapReached as exc:
                    raise Stop(C.EXIT_STOPPED, "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED: %s.  PLAN_MEDIDA_F.md "
                                               "section 3: the session stops and says so" % (exc,), C.STOP_CAP_F64)
                log("p=%g basis %s: fewer than %d shots inside the margin: the %d that the sample does not hold are "
                    "re-evaluated too" % (p, basis, int(cfg["sample_all_below"]), n))
                job_id = ("rest", int(k), basis)
                self.reeval.submit(job_id, basis, dets)
                res = self._wait_for(job_id)
                cat32, cat64, agree = self._evaluate_f64(k, basis, dets, l32, p32, m_pred, obs, js, res,
                                                         "p=%g basis %s, the rest inside the margin" % (p, basis))
                sel = np.ones(n, dtype=bool)
                if self.trace is not None:
                    self.trace.append({"what": "rest", "k": int(k), "basis": basis, "blocks": blocks.copy(),
                                       "j": js.copy(), "cat32": cat32.copy(), "cat64": cat64.copy()})
                ch = int((cat32 != cat64).sum())
                mv = self._moves(cat32, cat64, sel)
                self._list_changed(k, p, basis, blocks, "rest", js, cat32, cat64, sel)
                rest["by_basis"][basis] = {"reevaluated": n, "changed": ch, "moves": mv}
                rest["reevaluated"] += n
                rest["changed"] += ch
                for key, v in mv.items():
                    rest["moves"][key] = rest["moves"].get(key, 0) + v
                rest["agreement_with_the_screen"].append(dict(agree, basis=basis))
        ps["rest"] = rest

    # ---- details of a disagreement -------------------------------------------------------------------------
    def _violation_details(self, where, basis, js, bad, cmp, l32, l64):
        lim = self._limits()
        rows = []
        for q in np.flatnonzero(bad)[:20].tolist():
            rows.append({"index_in_block": int(js[q]), "delta_near": float(cmp["delta_near"][q]),
                         "delta_all": float(cmp["delta_all"][q]),
                         "flips_outside_the_margin": int(cmp["flips_outside"][q]),
                         "flips_inside_the_margin": int(cmp["flips_inside"][q]),
                         "first_differences": screen_torch.first_differences(
                             l32[q], l64[q], self.decm[basis], lim["margin"], (4, self.T, self.d, self.d))})
        return {"message": SCREEN_STOP, "exit_code": C.EXIT_SCREEN, "where": where, "basis": basis,
                "what": "a re-evaluated shot violates a limit of the port check (the screen against my copy in "
                        "double precision)",
                "violating_shots": int(bad.sum()), "shots": rows, "limits": lim, "screen": self.screen.info(),
                "utc": C.now_utc()}

    def _nonfinite_details(self, blk, s, flat):
        bad = ~np.isfinite(flat).all(axis=1)
        rows = []
        for q in np.flatnonzero(bad)[:20].tolist():
            nf = ~np.isfinite(flat[q])
            rows.append({"index_in_block": int(s + q), "non_finite_voxels": int(nf.sum()),
                         "non_finite_decisions": int((nf & self.decm[blk.basis]).sum())})
        return {"message": SCREEN_STOP, "exit_code": C.EXIT_SCREEN,
                "where": "p=%g basis %s block %d" % (blk.p, blk.basis, blk.i), "basis": blk.basis,
                "what": "screen logits that are not finite (NaN or +-inf): my copy in double precision is always "
                        "finite, so they disagree with it; nothing of this block is used",
                "violating_shots": int(bad.sum()), "shots": rows, "limits": self._limits(),
                "screen": self.screen.info(), "utc": C.now_utc()}

    # ---- the end --------------------------------------------------------------------------------------------
    def final_code(self):
        statuses = [self.ck["ps"][str(int(r[0]))]["status"] for r in self.cfg["table"]]
        return C.EXIT_OK if all(s == "complete" for s in statuses) else C.EXIT_CUT

    def drain_after_stop(self):
        """After a signal: the blocks already screened get a short time for their double-precision passes (their
        counts are final only then).  Returns None, or (code, reason, details, kind) when closing one of them stops
        everything (kind: f_core.STOP_SCREEN, STOP_DEFECT or STOP_ERROR -- after any of them no sentence stands)."""
        t_end = time.time() + float(self.cfg["drain_after_stop_s"])
        self.stopping = True
        try:
            if self.reeval is None:
                return None
            if self.reeval is not None:
                # a stop was asked: if the separate process is gone (the signal of the step's time limit reaches it
                # too), the jobs still waiting are NOT recomputed here -- that could take longer than the time left
                # before the kill and would leave the checkpoint saying 'running' (reports/44, m2)
                self.reeval.no_fallback = True
            while self.blocks_waiting and time.time() < t_end:
                self._drain()                      # takes what is back; does not wait and does not look at the signal
                if self.reeval is None or self.reeval.mode == "stopped":
                    break
                if self.blocks_waiting:
                    time.sleep(0.5)
        except ScreenDisagreement as exc:
            return C.EXIT_SCREEN, SCREEN_STOP, exc.details, C.STOP_SCREEN
        except Defect as exc:
            return (C.EXIT_STOPPED, "DEFECT (found while closing the blocks already screened after a stop): %s" % (exc,),
                    None, C.STOP_DEFECT)
        except Exception:
            return (C.EXIT_STOPPED, "ERROR while closing the blocks already screened:\n" + traceback.format_exc(), None,
                    C.STOP_ERROR)
        return None

    def write_disagreement(self, details):
        try:
            C.write_json_strict(os.path.join(self.out, C.DISAGREES_NAME), C.json_safe(details))
        except Exception:
            traceback.print_exc()

    def finish(self, code, reason, kind=None):
        """Never raises: the checkpoint is written whatever happened.  kind: why the session stopped (f_core.STOP_*);
        it is kept in the checkpoint ('stop' -> 'kind') and decides, after exit 10, whether a finished p keeps its
        sentences (f_core.may_say_sentences; reports/44, N1)."""
        try:
            for blk in self.blocks_waiting:
                self._not_counted(blk, "the session stopped before its double-precision passes were back")
            self.blocks_waiting = []
            for ps in self.ck["ps"].values():
                if ps["status"] == "running":
                    ps["status"] = "stopped"
                    ps["ended_utc"] = C.now_utc()
            self.ck["state"] = "finished" if code in (C.EXIT_OK, C.EXIT_CUT) else "stopped"
            self.ck["exit_code"] = int(code)
            if code in (C.EXIT_OK, C.EXIT_CUT) and not reason:
                self.ck["stop"] = None
            else:
                kind = kind or C.stop_kind_from_reason(reason)
                self.ck["stop"] = {
                    "exit_code": int(code), "reason": reason, "kind": kind, "utc": C.now_utc(),
                    "a_finished_p_keeps_its_sentences": bool(int(code) == C.EXIT_STOPPED
                                                             and kind in C.STOPS_THAT_KEEP_SENTENCES),
                    "note": "plan section 5: after exit 10 a p that is 'complete' or 'cut' keeps its sentences only "
                            "when the stop was the cap of double-precision passes, a signal, or the notebook killed "
                            "from outside; after a defect or an unexpected error, as after exit 15, no sentence is "
                            "said for any p"}
            if self.screen is not None:
                self.ck["screen"] = self.screen.info()
            self.ck["throughput"] = {"shots_screened": self.shots_done, "seconds_screening_blocks": self.t_shots,
                                     "shots_per_second": (self.shots_done / self.t_shots) if self.t_shots > 0 else None}
            self.save_checkpoint()
        except Exception:
            traceback.print_exc()
        try:
            self.close()
        except Exception:
            traceback.print_exc()

    def close(self):
        if self.reeval is not None:
            self.reeval.close()
        if self.pool is not None:
            self.pool.shutdown(wait=False)
            self.pool = None


def _counts_text(v):
    return ("both right %d, pipeline wrong only %d, matcher wrong only %d, both wrong %d"
            % tuple(int(x) for x in v))


def run_measure(cfg, keep=None):
    """The whole measurement.  Returns the exit code of plan section 5; the checkpoint always holds what was done.
    keep: a dict that receives the Measurement object under 'measurement' (the self-checks read its trace)."""
    m = Measurement(cfg)
    if keep is not None:
        keep["measurement"] = m
    # kind: WHY the session stopped (f_core.STOP_*).  After exit 10 only the cap of double-precision passes and a
    # signal (and a kill from outside, which leaves the checkpoint saying 'running') let a finished p keep its
    # sentences; a defect or an unexpected error does not (reports/44, N1).
    code, reason, kind = C.EXIT_STOPPED, "ERROR: the program ended without a result", C.STOP_ERROR
    try:
        try:
            m.setup()
            m.rule2()
            m.port_check()
            m.run_all()
            code, reason, kind = m.final_code(), None, None
        except Refused as exc:
            code, reason, kind = C.EXIT_STOPPED, "REFUSED: %s" % (exc,), C.STOP_REFUSED
        except Rule2Stop as exc:
            code, reason, kind = C.EXIT_RULE2, str(exc), C.STOP_RULE2
        except ScreenDisagreement as exc:
            code, reason, kind = (C.EXIT_SCREEN, "%s (%s; %s)" % (SCREEN_STOP, exc.details.get("where"),
                                                                  C.DISAGREES_NAME), C.STOP_SCREEN)
            m.write_disagreement(exc.details)
        except Defect as exc:
            code, reason, kind = C.EXIT_STOPPED, "DEFECT: %s" % (exc,), C.STOP_DEFECT
        except Stop as exc:
            code, reason, kind = exc.code, exc.reason, exc.kind
            late = m.drain_after_stop()
            if late is not None:
                code, reason, kind = late[0], late[1], late[3]
                if late[2] is not None:
                    m.write_disagreement(late[2])
        except Exception:
            code, reason, kind = C.EXIT_STOPPED, "ERROR:\n" + traceback.format_exc(), C.STOP_ERROR
    finally:
        m.finish(code, reason, kind)
    if reason:
        log("END: exit code %d (%s): %s" % (code, C.EXIT_MEANING.get(code, "?"), reason))
    else:
        log("END: exit code %d (%s)" % (code, C.EXIT_MEANING.get(code, "?")))
    return code


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Measurement F (PLAN_MEDIDA_F.md).")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("plan-pin", help="print the SHA-256 that the code pins for PLAN_MEDIDA_F.md")
    r = sub.add_parser("run", help="the measurement (cloud machine only)")
    r.add_argument("--out", required=True)
    r.add_argument("--fast", required=True, help="the Fast weight file")
    r.add_argument("--plan", required=True, help="PLAN_MEDIDA_F.md (its SHA-256 must be the pinned one)")
    r.add_argument("--prior-ledger", default=None, help="f_ledger.json of an earlier run, if there was one")
    r.add_argument("--code-hash", default=None, help="the hash of src/ and vm/ computed by the run script")
    r.add_argument("--require-gpu", action="store_true")
    r.add_argument("--device", default="auto")
    r.add_argument("--deadline-epoch", type=float, default=None,
                   help="no block is started after this time (seconds since 1970): the session's own cap")
    r.add_argument("--step-end-epoch", type=float, default=None,
                   help="the end of the session's step (seconds since 1970: when its time limit fires): no block is "
                        "started that could not be finished, with the double-precision passes then waiting, 120 s "
                        "before it")
    r.add_argument("--sub-batch", type=int, default=RUN_OPTIONS["sub_batch"])
    r.add_argument("--post-threads", type=int, default=RUN_OPTIONS["post_threads"])
    r.add_argument("--f64-workers", type=int, default=RUN_OPTIONS["f64_workers"])
    r.add_argument("--f64-threads", type=int, default=RUN_OPTIONS["f64_threads"])
    s = sub.add_parser("summarize", help="F_SUMMARY.txt and f_results.json from the checkpoint")
    s.add_argument("--out", required=True)
    for name in ("status", "reason", "rules-sha", "plan-sha", "code-hash", "gpu", "minutes", "steps-tsv", "flags"):
        s.add_argument("--" + name, default=None)
    s.add_argument("--measure-rc", default=None,
                   help="the exit code of the measurement's process as the run script saw it (124 or 137: the step's "
                        "time limit or a kill).  Only for a checkpoint that still says 'running': it tells a kill "
                        "from outside from a program that ended by itself")
    e = sub.add_parser("exit-code", help="print the exit code that the checkpoint stands for")
    e.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "plan-pin":
        print(C.PLAN_F_SHA256)
        return 0
    if args.cmd == "run":
        install_signals()
        cfg = make_config(out=args.out, plan_path=args.plan, prior_ledger=args.prior_ledger,
                          code_hash=args.code_hash, require_gpu=bool(args.require_gpu), device=args.device,
                          deadline_epoch=args.deadline_epoch, step_end_epoch=args.step_end_epoch,
                          sub_batch=args.sub_batch,
                          post_threads=args.post_threads, f64_workers=args.f64_workers,
                          f64_threads=args.f64_threads,
                          net_spec={"kind": "file", "path": os.path.abspath(args.fast), "sha256": C.FAST_SHA256})
        return run_measure(cfg)
    if args.cmd == "summarize":
        import f_summary
        return f_summary.summarize(args.out, status=args.status, reason=args.reason, rules_sha=args.rules_sha,
                                   plan_sha=args.plan_sha, code_hash=args.code_hash, gpu=args.gpu,
                                   minutes=args.minutes, steps_tsv=args.steps_tsv, flags_path=args.flags,
                                   process_exit_code=args.measure_rc)
    if args.cmd == "exit-code":
        import f_summary
        print(f_summary.exit_code_of(os.path.join(args.out, C.CHECKPOINT_NAME)))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
