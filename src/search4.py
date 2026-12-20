#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
search4.py -- the candidate machinery of session 4 of Idea A (PLAN_SESION_4.md sections 1 and 2, written
2026-11-20 and corrected the same day, before anything of it ran): the Accurate model's own bounded search at
d = 13, T = 13, both bases, p = 0.006 and 0.003.  Nothing from NVIDIA is imported here.

WHAT IS SEARCHED (plan section 1)
  * A candidate is a set of 1 to 6 distinct mechanisms of the undecomposed DEM of one basis (circuit.dem_plain at
    p = 0.006, index = position in that list, as sessions 1-3).  Symptom and observable flip: XOR of the members'.
    Candidates are deduplicated as sets within a basis across all families; a duplicate is neither evaluated nor
    counted.  Each candidate is counted ONCE in the ledger of rule 3, before its screen.
  * Families, in this order, basis X then Z inside each (budgets of the plan; they add up to 499,952):
        S  every mechanism, in index order                                 40,073 + 40,072 (recounted, checked)
        T  the d = 13 images of the 490 demonstrated cases of session 3    283 + 207 (one per case)
           (transfer.py, corner rule, final round to final round, by fault injection, as session 3)
        D  those cases placed elsewhere in space and time (Placer)          55,000 + 55,000
        A  subsets of size 6, 5, 4, 3 of the 2,000 lightest distinct paths that 20,000 randomised Dijkstra runs
           return (at most 1.05 W_min), path 1 the exact minimum             90,000 + 90,000
        B  local mutation search, sizes 1..6, seeded from the 500 best of S, T, D, A of the basis, chains of at
           most 1,000 steps                                                  64,659 + 64,658 + what T, D, A of
                                                                             the basis do not use
  * Seeds: 20261120 + offset (A 0/1, B 10/11; the sample of D's fault-injection check 30/31; the two-path
    check 40/41; X/Z).  D's order uses no seed.  (The port check of step 01 uses 50/51: a check, not a search.)
  * Family D: one space vector (2a, 2b) in circuit.py's coordinates, a + b even, and one time shift dt for all
    faults of a case; a fault keeps its position counted from the END of its round; image rounds 0..T-2; a
    preparation error (before the first TICK of its round) keeps its kind of round; a fault of the final round
    (or of the final data measurement) admits only dt = 0.  The image instruction must have the same name and
    arguments and the image qubits must be one target group of it (as transfer.image_fault); the mechanism of
    an image fault comes from ONE table per basis built from Stim's explanation of the whole d = 13 model
    (reduce_to_one_representative_error=False).  Order for a case: increasing |a - a_T| + |b - b_T| + |dt|,
    ties by (dt, a, b), around family T's placement ((0, 0) when T's image is not possible).  The enumeration
    domain: every (a, b) whose image coordinates lie in the square [0, 2d']^2 of the patch, every dt whose image
    rounds are allowed; a placement of that domain that fails is "not possible" and counted by reason.

HOW A CANDIDATE IS EVALUATED (plan section 2)
  * the 32-bit screen (screen_torch.TorchScreen) on every candidate; decisions, residual, PyMatching alone and
    after the network at both p from the screen;
  * re-evaluated by my numpy copy in double precision (model.forward 'f64'): every screen hit, every candidate
    with a decision whose |screen logit| <= 0.014029439426623824 (inclusive), and the 1 % sample fixed by
    SHA-256('<basis>:<sorted members, comma-separated>') (first 8 bytes, big-endian, < floor(2^64 / 100));
  * for every re-evaluated candidate: Delta_near (decisions with |logit_64| < 1) and Delta_all (all decisions);
    Delta_near > 1e-3, Delta_all > 0.01, or a decision that differs while its screen logit lies outside the
    margin, STOPS the session: ScreenDisagreement, exit code 15 ("SESSION STOPPED: THE 32-BIT SCREEN DISAGREES
    WITH MY COPY"); the candidates counted stay counted; the checkpoint records it and is never resumed;
  * a screen logit that is not finite (NaN, +-inf), in any voxel of any candidate of a batch, also stops the
    session with exit code 15, before anything of that batch is used: my copy in double precision is always
    finite, so such a logit is a disagreement, and NaN >= 0 / |NaN| <= margin are both False, so it would
    otherwise pass every test silently as 'no correction' (review round 2, R1-R1-M2; the same at stop rule 2 and
    in step 01's port check);
  * what is stored comes from double precision when re-evaluated, from the screen otherwise;
  * HIT: in double precision, at some p, the pipeline is wrong and PyMatching alone is right.  Every hit was
    re-evaluated (every screen hit is), so every stored hit is a double-precision hit.

RULE 3 (plan section 1): search_multi.Ledger (write-ahead, never reset) in OUT/s4_rule3_ledger_accurate.json,
counting each candidate once; prior = 48 (session 3's ledger, read and checked) + earlier runs of session 4
(their ledger in session4_prior/, required when the run script declares an earlier run).  Passes that are not
candidates (re-evaluations, rule 2 checks, the port check, R4.3, NVIDIA's rows) go to PassCounter
(OUT/s4_passes_not_candidates.json), never to the ledger.  Exact resume from OUT/<tag>_checkpoint.npz, or from the
checkpoint of an earlier run that travels in session4_prior/ when its fingerprint fits and it did not stop with
exit 15 (otherwise the run starts fresh and counts again).
Guards across runs (review round 2, R1-R1-M1 and R2-R2-r1-m3): a checkpoint in session4_prior/ without its ledger,
or whose ledger total at its save is above this run's prior (its ledger was not carried, or an older one was), or
that cannot be read, is REFUSED (exit 2) whatever the declaration says; every session-4 ledger records how many
runs of session 4 that tested candidates it counts ('session4_runs_in_prior' + 1 if it started any), and when the
run script declares N >= 1 earlier runs the travelled ledger must count exactly N of them (else refused: it is not
the ledger of the LAST run, or the declaration is wrong).
The summary says 'cap_reached' (the ledger is at the cap) and, apart, 'cap_cut' (the guard of rule 3 stopped a
family; review round 3, R1-R1-r2-m1): with the plan's budgets, which add up to the allowance, every family can end
by its own budget exactly as the ledger reaches 500,000, and then the cap is reached and nothing was cut.

INTERFACES FOR THE DRIVER (programmer 2)
  make_config(**overrides)                 the plan's configuration (+ run options: out, tag, s3_inputs_dir,
                                            s1_dir, s2_dir, s4_prior_dir, earlier_run_declared, time_limit_min ...)
  run_search4(net, screen, cfg)            plan sections 1-2 on a loaded Accurate network and a TorchScreen ->
                                            (exit code, summary dict).  Exit codes: 0 finished, no hit; 8 hits;
                                            6 not finished (time limit, signal); 4 stop rule 2; 15 the screen
                                            disagrees (a limit, or a non-finite screen logit); 5 a defect of a
                                            check (family T, D's injection, the two paths, the location table,
                                            family A's path finder), before, during or after the families; 2
                                            refused (inputs, ledger, checkpoint); 1 another error during the
                                            search (the checkpoint and the summary are still written).
                                            Outputs in cfg["out"]: <tag>_summary.json, <tag>_SUMMARY.txt,
                                            <tag>_hits.json, <tag>_hits_for_nvidia.npz/.json (only with hits),
                                            <tag>_flagged.csv, <tag>_checkpoint.npz, <tag>_<B>_paths.json,
                                            <tag>_family_t.json, s4_rule3_ledger_accurate.json,
                                            s4_passes_not_candidates.json, <tag>_<B>_decisions.<run>.bin,
                                            <tag>_SCREEN_DISAGREES.json or <tag>_DEFECT.json when they happen
  port_check(net, screen, states=None, cfg=None, out_path=None)    step 01's 1,000 inputs per basis
  build_state(d, T, basis, ps, ref_p)      search_multi.BasisState at any distance
  my_copy_f64(net, st, sets, passes, category)  my copy on sets of 1..6 mechanisms, in the layout of
                                            s3_common.my_copy (for R4.3 / R4.4 on the hits); no ledger
  PassCounter(path).as_ledger(category)    a ledger-like object (start(k)) that counts apart (for s3_common.r43)
  load_hits(out, tag)                      the hits written by run_search4
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import signal
import time
import traceback

import screen_torch  # noqa: F401  (first: sets CUBLAS_WORKSPACE_CONFIG before anything initialises cuBLAS)
import numpy as np

import circuit
import encode
import model
import pipeline
import s3_common as C
import scan_weight1
import search_multi as sm
import transfer as tr
from _util import code_fingerprint, log, pack_bits, package_versions, read_json, sha256_file, sha256_text, write_json

# ---- PLAN_SESION_4.md, fixed before the run --------------------------------------------------------------------
PLAN_D, PLAN_T = 13, 13                  # section 1: d = 13, T = 13
SRC_D, SRC_T = 9, 9                      # the cases of session 3 live at d = 9 (members of session 2's model)
PLAN_PS = (0.006, 0.003)
REF_P = 0.006                            # mechanism index = position in the undecomposed model at p = 0.006
BASES = ("X", "Z")
RULE3_CAP = 500000                       # REGLAS_DE_PARADA.md rule 3, per model
SESSION3_PRIOR = 48                      # section 0: session 3's ledger of the Accurate model (prior 0 + 48 started)
ALLOWANCE = RULE3_CAP - SESSION3_PRIOR   # 499,952
FAMILIES = ("S", "T", "D", "A", "B")
FAM_CODE = {"S": 0, "T": 1, "D": 2, "A": 3, "B": 4}
FAM_NAME = dict((v, k) for k, v in FAM_CODE.items())
PLAN_S_COUNTS = {"X": 40073, "Z": 40072}  # section 1, family S (session 3's 03_transfer.log; recounted and checked)
PLAN_T_COUNTS = {"X": 283, "Z": 207}      # the 490 demonstrated cases of session 3, by basis
PLAN_BUDGETS = {"S": dict(PLAN_S_COUNTS), "T": dict(PLAN_T_COUNTS), "D": {"X": 55000, "Z": 55000},
                "A": {"X": 90000, "Z": 90000}, "B": {"X": 64659, "Z": 64658}}
SEED_BASE = 20261120
SEED_OFFSETS = {"A": {"X": 0, "Z": 1}, "B": {"X": 10, "Z": 11}, "D_CHECK": {"X": 30, "Z": 31},
                "TWO_PATH": {"X": 40, "Z": 41}}
MIN_SIZE, MAX_SIZE = 1, 6                # 6 = ceil(13/2) - 1
A_SIZES = (6, 5, 4, 3)
A_PERTURBATION, A_REL_TOL, A_MAX_PATHS, A_MAX_RUNS = 0.05, 1e-9, 2000, 20000
B_SEEDS, B_MAX_STEPS, B_MAX_TRIES = 500, 1000, 64
MARGIN_ACCURATE = screen_torch.MARGIN_ACCURATE          # 0.014029439426623824, inclusive
DELTA_NEAR_LIMIT = screen_torch.DELTA_NEAR_LIMIT        # 1e-3
DELTA_ALL_LIMIT = screen_torch.DELTA_ALL_LIMIT          # 0.01
NEAR_THRESHOLD = screen_torch.NEAR_THRESHOLD            # |logit_64| < 1
SAMPLE_DENOMINATOR = 100                                # the 1 % sample: digest < floor(2^64 / 100)
D_CHECK_SAMPLE = 1000                    # section 1, family D: placements per basis checked by fault injection
TWO_PATH_SAMPLE = 200                    # section 2: candidates per basis checked by the two paths
TWO_PATH_MAX_HITS = 2000                 # "and on every hit, as session 2" (session 2: at most 2,000 per basis)
NVIDIA_MIN_ROWS, NVIDIA_MAX_HITS = 256, 2000            # section 3, R4.2
PORT_CHECK_SEED_OFFSETS = {"X": 50, "Z": 51}            # step 01's port check (a check seed, not a search seed)
PORT_CHECK_SHOTS, PORT_CHECK_SETS = 250, 499            # 250 + 250 sampled shots, 499 sets, the zero syndrome
ACCURATE_SHA256 = "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
# section 0: the small inputs of session 3 (folder session3_inputs/ of the code dataset), SHA-256 as Kaggle listed
# them in session 3's FILES_COPIED.tsv
SESSION3_FILES = {
    "section1_results.json": "843b3f74f5682663cb951c5c3c0b5b91cb5b5186b22c093ea2ee9ebacb9eebb3",
    "transfer_results.json": "e32e5a511cfef57564027a13add4e06b54c59b9394253075f24680487483847d",
    "s3_rule3_ledger_accurate.json": "91e410f7ca53d96bbd42ab2f63fcd46314f7d64177690c3161f14312cc021656",
    "s3_rule3_ledger_fast.json": "8e51bbe50ba2acad89f8c07e705b1856a8297c6023e40d63074bb9aa44dcbde5",
    "session3_summary.json": "3a084b1e512ba1672cb0667b11aa17e4324b8942377a458977d32c586fa32b07",
}
# ---- consistency pins (not in the plan; they make sure the member indices mean the same mechanisms) ------------
# the d = 13 circuits of session 3 (logs/03_transfer.log: the circuits whose mechanisms transfer_results.json names)
D13_CIRCUITS = {"X": {"0.006": "497e212e7596ee9facd2030210d8d0a7886bd567de56102114f4d596123601ca",
                      "0.003": "5031c3136af9197d9f41613f7f76ef76adcef52567a5a886821d90bf72cf04d9"},
                "Z": {"0.006": "c944e5f37b91a00de5d1c084e4c5d260c621e5b0c5ec16f54323c8724cd30fa3",
                      "0.003": "80fc9ab72879016efdd95f037952a2ca5b582625ac84bd4be315d202db5ab40e"}}
# the d = 9 circuits of session 2 (fast_d9_T9_multi_summary.json, pinned in s3_common.SESSION2_FILES)
D9_CIRCUITS = {"X": {"0.006": "2f0e9b8d357fd57b289185ce23ecf4550e66f399354cc35ea26865df8cf939fe",
                     "0.003": "0fa86bd7b534da215f58cb4611236db52d60ddc588da819b0d547a91026195e2"},
               "Z": {"0.006": "31630d37b979a95bf322970d5bb05975b5248c649269d42683a07d8965b77fda",
                     "0.003": "08fadb55e9b763334da2373c9e09baa95f5f1ce0d2f9558e9f72970387bc8bc6"}}
D9_MECHANISMS = {"X": 11899, "Z": 11898}
LEDGER_NAME = "s4_rule3_ledger_accurate.json"
PASSES_NAME = "s4_passes_not_candidates.json"
DEFAULT_TAG = "s4_accurate_d13"
SCREEN_STOP = "SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY"

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED, EXIT_HITS = 0, 1, 2, 4, 5, 6, 8
EXIT_SCREEN_DISAGREES = 15

InputError = C.InputError
_STOP = {"signal": None}


class Defect(Exception):
    """A check of the plan found a defect (family T against session 3 or against D's table, D's fault injection,
    the two paths, the location table): the session stops (exit code 5)."""


class ScreenDisagreement(Exception):
    """PLAN_SESION_4.md section 2: the 32-bit screen disagrees with my copy (exit code 15).  .details: a dict."""

    def __init__(self, message, details):
        Exception.__init__(self, message)
        self.details = details


class Stop(Exception):
    """Raised between two batches to end the search early (time limit, signal, cap of rule 3, debug stop)."""

    def __init__(self, reason):
        Exception.__init__(self, reason)
        self.reason = reason


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _on_sigterm(signum, _frame):
    _STOP["signal"] = int(signum)


def install_sigterm():
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception as exc:
        log("WARNING: no SIGTERM handler: %r" % (exc,))


def code_fp4():
    return code_fingerprint(extra=("search_multi.py", "scan_weight1.py", "transfer.py", "s3_common.py",
                                   "screen_torch.py", "search4.py"))


def pk(p):
    return "%g" % (float(p),)


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

def make_config(**overrides):
    """The plan's configuration (the self-checks override some keys: smaller d, budgets, cases, ...)."""
    cfg = {
        "d": PLAN_D, "T": PLAN_T, "src_d": SRC_D, "src_T": SRC_T, "ps": list(PLAN_PS), "bases": list(BASES),
        "ref_p": REF_P, "budgets": json.loads(json.dumps(PLAN_BUDGETS)), "cap": RULE3_CAP,
        "session3_prior": SESSION3_PRIOR, "seed_base": SEED_BASE, "seed_offsets": json.loads(json.dumps(SEED_OFFSETS)),
        "min_size": MIN_SIZE, "max_size": MAX_SIZE, "a_sizes": list(A_SIZES), "a_perturbation": A_PERTURBATION,
        "a_rel_tol": A_REL_TOL, "a_max_paths": A_MAX_PATHS, "a_max_runs": A_MAX_RUNS, "b_seeds": B_SEEDS,
        "b_max_steps": B_MAX_STEPS, "b_max_tries": B_MAX_TRIES, "margin": MARGIN_ACCURATE,
        "delta_near_limit": DELTA_NEAR_LIMIT, "delta_all_limit": DELTA_ALL_LIMIT, "near_threshold": NEAR_THRESHOLD,
        "sample_denominator": SAMPLE_DENOMINATOR, "d_check_sample": D_CHECK_SAMPLE,
        "two_path_sample": TWO_PATH_SAMPLE, "two_path_max_hits": TWO_PATH_MAX_HITS,
        "nvidia_min_rows": NVIDIA_MIN_ROWS, "nvidia_max_hits": NVIDIA_MAX_HITS,
        # run options (not the plan's numbers)
        "out": None, "tag": DEFAULT_TAG, "batch": 0, "checkpoint_min": 3.0, "time_limit_min": 0.0, "restart": False,
        "stop_after": None, "check_rule2": True, "check_pins": True, "keep_decisions": True,
        "s3_inputs_dir": None, "s1_dir": None, "s2_dir": None, "s4_prior_dir": None, "earlier_run_declared": False,
        # the NUMBER of earlier runs the run script declares (None: not given, only earlier_run_declared is used);
        # when >= 1, the travelled ledger must count exactly that many runs (review round 2, R2-R2-r1-m3)
        "earlier_runs": None,
        "cases": None, "transfer_reference": None, "verify_after": True, "extra": {},
    }
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError("unknown configuration key %r" % (k,))
        cfg[k] = v
    return cfg


_PLAN_KEYS = ("d", "T", "src_d", "src_T", "ps", "bases", "ref_p", "budgets", "cap", "session3_prior", "seed_base",
              "seed_offsets", "min_size", "max_size", "a_sizes", "a_perturbation", "a_rel_tol", "a_max_paths",
              "a_max_runs", "b_seeds", "b_max_steps", "b_max_tries", "margin", "delta_near_limit", "delta_all_limit",
              "near_threshold", "sample_denominator", "d_check_sample", "two_path_sample", "two_path_max_hits",
              "nvidia_min_rows", "nvidia_max_hits")


def differences_from_plan(cfg):
    plan = make_config()
    return [k for k in _PLAN_KEYS if json.dumps(cfg[k], sort_keys=True) != json.dumps(plan[k], sort_keys=True)]


def seed_of(cfg, family, basis):
    return int(cfg["seed_base"]) + int(cfg["seed_offsets"][family][basis])


def validate_config(cfg):
    """Raises ValueError on a configuration the program refuses; returns the sum of the budgets."""
    bases = list(cfg["bases"])
    if not bases or len(set(bases)) != len(bases) or any(b not in ("X", "Z") for b in bases):
        raise ValueError("bases must be X and/or Z, each once; got %r" % (bases,))
    ps = [float(p) for p in cfg["ps"]]
    if not ps or len(set(ps)) != len(ps) or float(cfg["ref_p"]) not in ps:
        raise ValueError("ps must list distinct values including ref_p; got %r, ref_p %r" % (ps, cfg["ref_p"]))
    if not (1 <= int(cfg["min_size"]) <= int(cfg["max_size"])):
        raise ValueError("sizes must satisfy 1 <= min_size <= max_size")
    if any(int(k) > int(cfg["max_size"]) or int(k) < int(cfg["min_size"]) for k in cfg["a_sizes"]):
        raise ValueError("family A's subset sizes must lie in [min_size, max_size]")
    total = 0
    for f in FAMILIES:
        for b in bases:
            v = int(cfg["budgets"][f][b])
            if v < 0:
                raise ValueError("negative budget for family %s basis %s" % (f, b))
            total += v
    cap, prior = int(cfg["cap"]), int(cfg["session3_prior"])
    if prior < 0 or prior >= cap:
        raise ValueError("session3_prior must lie in [0, cap)")
    if total > cap - prior:
        raise ValueError("the budgets add up to %d, more than the allowance of rule 3 (%d - %d)" % (total, cap, prior))
    for f in ("A", "B", "D_CHECK", "TWO_PATH"):
        for b in bases:
            int(cfg["seed_offsets"][f][b])
    if int(cfg["d"]) < 3 or int(cfg["T"]) < 2:
        raise ValueError("d must be >= 3 and T >= 2")
    if not cfg.get("out"):
        raise ValueError("an output folder (out) is needed")
    return total


# ----------------------------------------------------------------------------
# inputs (plan section 0)
# ----------------------------------------------------------------------------

def check_session3_inputs(s3_dir):
    """{name: sha256} of the five small session-3 files; InputError when one is missing or not the pinned file."""
    out = {}
    for name, want in sorted(SESSION3_FILES.items()):
        path = os.path.join(s3_dir, name)
        if not os.path.isfile(path):
            raise InputError("%s is missing (the code dataset must carry session3_inputs/, PLAN_SESION_4.md section 0)"
                             % (path,))
        got = sha256_file(path)
        if got != want:
            raise InputError("%s has SHA-256 %s, not %s (the file session 3 wrote on Kaggle)" % (path, got, want))
        out[name] = got
    return out


def load_cases(section1_path, check_counts=True):
    """The demonstrated cases of session 3 (section1_results.json): [{id, basis, record, members (sorted), n_faults,
    order, symptom_weight, demonstrated_at}] in session 2's evaluation order (field 'order': the 8 three-fault cases
    first).  With check_counts: 490 cases, 283 in X, 8 with three faults, the file complete."""
    s1 = read_json(section1_path)
    if not s1.get("complete"):
        raise InputError("%s is not complete" % (section1_path,))
    cases = []
    for h in s1.get("hits") or []:
        if not h.get("demonstrated_at_some_p"):
            continue
        mem = sorted(int(m) for m in h["members"])
        if len(set(mem)) != len(mem):
            raise InputError("case %s has a repeated member" % (h.get("id"),))
        cases.append({"id": str(h["id"]), "basis": str(h["basis"]), "record": int(h["record"]), "members": mem,
                      "n_faults": int(h["n_faults"]), "order": int(h["order"]),
                      "symptom_weight": h.get("symptom_weight"), "demonstrated_at": list(h.get("demonstrated_at") or [])})
    cases.sort(key=lambda c: c["order"])
    if len(set(c["order"] for c in cases)) != len(cases) or len(set(c["id"] for c in cases)) != len(cases):
        raise InputError("%s: two cases share an order or an id" % (section1_path,))
    if check_counts:
        n3 = sum(1 for c in cases if c["n_faults"] == 3)
        nb = dict((b, sum(1 for c in cases if c["basis"] == b)) for b in BASES)
        if len(cases) != sum(PLAN_T_COUNTS.values()) or nb != PLAN_T_COUNTS or n3 != 8 \
                or [c["n_faults"] for c in cases[:8]] != [3] * 8 or any(c["n_faults"] != 4 for c in cases[8:]):
            raise InputError("%s: %d demonstrated cases (%r, %d with three faults); the plan expects 490 (283 X, 207 Z), "
                             "8 three-fault cases first" % (section1_path, len(cases), nb, n3))
    return cases


def normalise_cases(cases):
    out = []
    for i, c in enumerate(cases):
        mem = sorted(int(m) for m in c["members"])
        if len(set(mem)) != len(mem) or not mem:
            raise InputError("case %r: members must be distinct and non-empty" % (c.get("id"),))
        out.append({"id": str(c.get("id", "case%d" % i)), "basis": str(c["basis"]), "record": int(c.get("record", i)),
                    "members": mem, "n_faults": int(c.get("n_faults", len(mem))), "order": int(c.get("order", i)),
                    "symptom_weight": c.get("symptom_weight"), "demonstrated_at": list(c.get("demonstrated_at") or [])})
    out.sort(key=lambda c: c["order"])
    return out


def load_transfer_reference(transfer_path, d=PLAN_D):
    """{case id: {possible, members (sorted) or None, reason}} of session 3's images at distance d
    (transfer_results.json, 'cases' -> 'images' -> 'd<d>' -> 'image')."""
    tr_res = read_json(transfer_path)
    if not tr_res.get("complete"):
        raise InputError("%s is not complete" % (transfer_path,))
    out = {}
    for c in tr_res.get("cases") or []:
        img = (((c.get("images") or {}).get("d%d" % (int(d),)) or {}).get("image")) or {}
        if "possible" not in img:
            raise InputError("%s: case %s has no image at d=%d" % (transfer_path, c.get("id"), d))
        out[str(c["id"])] = {"possible": bool(img["possible"]),
                             "members": sorted(int(m) for m in img["members"]) if img.get("members") else None,
                             "reason": img.get("reason")}
    return out


def session3_prior(cfg, weights_sha):
    """(prior, info) of session 3: the ledger s3_rule3_ledger_accurate.json (in s3_inputs_dir) must give 48
    evaluations of these weights under the cap; without s3_inputs_dir the configured number is used (self-checks)."""
    base = int(cfg["session3_prior"])
    s3 = cfg.get("s3_inputs_dir")
    info = {"session3_prior": base, "session3_ledger": None}
    if s3:
        path = os.path.join(s3, "s3_rule3_ledger_accurate.json")
        if not os.path.isfile(path):
            raise InputError("%s is missing" % (path,))
        d = read_json(path)
        total = int(d.get("prior_evaluations", -1)) + int(d.get("evaluations_started", -1))
        if total != base or int(d.get("cap", -1)) != int(cfg["cap"]) or (
                cfg["check_pins"] and str(d.get("weights_sha256")) != ACCURATE_SHA256):
            raise InputError("%s does not give %d evaluations of the Accurate weights under the cap %d: %r"
                             % (path, base, int(cfg["cap"]), d))
        info["session3_ledger"] = {"file": path, "sha256": sha256_file(path), "prior_evaluations": d["prior_evaluations"],
                                   "evaluations_started": d["evaluations_started"]}
    return base, info


LEDGER_RUNS_KEY = "session4_runs_in_prior"   # written into every session-4 ledger by Search4.open (round 2)


def ledger_runs_counted(d):
    """The number of runs of session 4 THAT TESTED CANDIDATES whose evaluations a session-4 ledger counts: the runs
    counted in its prior (LEDGER_RUNS_KEY, recorded when Search4.open created it) plus its own run when it started
    any evaluation.  This is the number the run script declares (kaggle/PASOS_KAGGLE_S4.md: "N = número de
    ejecuciones anteriores de la sesión 4 que llegaron a probar algún candidato").  None when the ledger does not
    record it (not written by session 4's program)."""
    v = d.get(LEDGER_RUNS_KEY)
    if v is None:
        return None
    return int(v) + (1 if int(d.get("evaluations_started", 0)) > 0 else 0)


def read_checkpoint_meta(path):
    """The meta dict of a checkpoint written by Search4.save_checkpoint (numpy, allow_pickle=False).  Raises
    InputError when it cannot be read (review round 2, R1-R1-M1: an unreadable checkpoint is refused, never ignored)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
        if not isinstance(meta, dict):
            raise ValueError("its meta is a %s, not a dict" % (type(meta).__name__,))
        return meta
    except Exception as exc:
        raise InputError("the checkpoint %s cannot be read (%s: %s): nothing is evaluated (remove it from "
                         "session4_prior/ if it cannot be retrieved again; it is optional, the ledger is not)"
                         % (path, type(exc).__name__, exc))


def checkpoint_ledger_total(meta, path):
    """The ledger total (prior + started) that a checkpoint recorded at its save; InputError when it is missing."""
    v = meta.get("ledger_total_at_save")
    try:
        if isinstance(v, bool):
            raise TypeError("a boolean")
        total = int(v)
    except (TypeError, ValueError):
        raise InputError("the checkpoint %s does not record its ledger total at the save (%r): it cannot be tied to a "
                         "ledger of rule 3; refused" % (path, v))
    return total


def prior_evaluations4(cfg, weights_sha):
    """(prior, info): session 3's 48 plus the ledger of the last earlier run of session 4, when its file
    s4_rule3_ledger_accurate.json is in cfg['s4_prior_dir'] (plan section 1, "Earlier runs of session 4").  When the
    run script declares an earlier run (earlier_run_declared, or earlier_runs >= 1) and that ledger is absent, the
    search is refused (InputError).  A ledger present without a declaration is counted all the same (counting more
    can only stop the search sooner) and said.
    Round 2 of the review (all refusals are InputError, exit 2, before anything is evaluated):
      * R1-R1-M1: when session4_prior/ holds the checkpoint of an earlier run (<tag>_checkpoint.npz) but not the
        ledger, whatever the declaration says (that run's evaluations would otherwise be counted nowhere); when the
        checkpoint cannot be read or does not record its ledger total; when its ledger total at the save is above the
        prior computed here (the ledger carried is older than the checkpoint, or is not that run's);
      * R2-R2-r1-m3: when cfg['earlier_runs'] = N >= 1 is declared, the travelled ledger must count exactly N runs
        of session 4 that tested candidates (ledger_runs_counted), and its prior must be session 3's exactly when it
        counts no earlier run (a ledger consistent with itself)."""
    base, info = session3_prior(cfg, weights_sha)
    declared = bool(cfg.get("earlier_run_declared"))
    n_decl = cfg.get("earlier_runs")
    n_decl = None if n_decl is None else int(n_decl)
    if n_decl is not None and n_decl < 0:
        raise InputError("the declared number of earlier runs of session 4 is %d (it must be >= 0)" % (n_decl,))
    if n_decl is not None and n_decl > 0:
        declared = True
    info.update({"earlier_run_declared": declared, "earlier_runs_declared": n_decl, "earlier_session4_ledger": None,
                 "earlier_session4_evaluations": 0, "earlier_session4_runs": 0, "earlier_session4_checkpoint": None,
                 "prior": base})
    pdir = cfg.get("s4_prior_dir")
    path = os.path.join(pdir, LEDGER_NAME) if pdir else None
    present = bool(path) and os.path.isfile(path)
    ck_path = os.path.join(pdir, "%s_checkpoint.npz" % (cfg.get("tag") or DEFAULT_TAG,)) if pdir else None
    ck_present = bool(ck_path) and os.path.isfile(ck_path)
    if ck_present and not present:
        raise InputError("session4_prior/ holds the checkpoint of an earlier run of session 4 (%s) but not its ledger "
                         "(%s): that run's evaluations would be counted nowhere; refused, rule 3 (PLAN_SESION_4.md "
                         "section 1), whatever the declaration says: retrieve the ledger of that run "
                         "(kaggle/PASOS_KAGGLE_S4.md)" % (ck_path, LEDGER_NAME))
    if declared and not present:
        raise InputError("the run script declares an earlier run of session 4, but its ledger (%s) is absent: the program "
                         "refuses to search (PLAN_SESION_4.md section 1)" % (path or "no session4_prior/ given",))
    if not present:
        return base, info
    try:
        d = read_json(path)
        p_old, started, cap = int(d["prior_evaluations"]), int(d["evaluations_started"]), int(d["cap"])
        w_old = str(d["weights_sha256"])
        runs = ledger_runs_counted(d)
    except Exception as exc:
        raise InputError("%s is not a readable ledger of rule 3 (%r)" % (path, exc))
    if w_old != str(weights_sha) or cap != int(cfg["cap"]) or p_old < base or started < 0 or p_old + started > cap:
        raise InputError("%s is not a session-4 ledger of these weights (weights %s, cap %d, prior %d >= %d, started %d "
                         "expected): it cannot be added to the prior of rule 3" % (path, w_old, cap, p_old, base, started))
    if runs is not None and (int(d[LEDGER_RUNS_KEY]) == 0) != (p_old == base):
        raise InputError("%s is not consistent with itself: it counts %s earlier runs of session 4 in its prior, but its "
                         "prior is %d (session 3's is %d): refused" % (path, d[LEDGER_RUNS_KEY], p_old, base))
    if n_decl is not None and n_decl >= 1:
        if runs is None:
            raise InputError("%s does not record how many runs of session 4 it counts (%s): it was not written by session "
                             "4's program; refused" % (path, LEDGER_RUNS_KEY))
        if runs != n_decl:
            raise InputError("the ledger in session4_prior/ (%s) counts %d run(s) of session 4 that tested candidates, but "
                             "SESSION4_EARLIER_RUNS.txt declares %d: it must be the ledger of the LAST run (which already "
                             "counts the earlier ones), or the declaration is wrong (kaggle/PASOS_KAGGLE_S4.md, 'Si hay "
                             "que repetir la sesion 4'); refused, rule 3" % (path, runs, n_decl))
    prior = p_old + started
    info.update({"earlier_session4_ledger": {"file": path, "sha256": sha256_file(path), "prior_evaluations": p_old,
                                             "evaluations_started": started, "runs_counted": runs},
                 "earlier_session4_evaluations": prior - base, "earlier_session4_runs": runs, "prior": prior})
    if ck_present:
        meta = read_checkpoint_meta(ck_path)
        total = checkpoint_ledger_total(meta, ck_path)
        if total > prior:
            raise InputError("session4_prior/ holds a checkpoint of an earlier run that counted %d candidates (prior and "
                             "started) at its save, but the ledger carried with it gives a prior of only %d: that run's "
                             "ledger is not counted in this run's prior (an older ledger was carried); refused, rule 3: "
                             "retrieve the ledger of the LAST run (kaggle/PASOS_KAGGLE_S4.md)" % (total, prior))
        info["earlier_session4_checkpoint"] = {"file": ck_path, "sha256": sha256_file(ck_path),
                                               "ledger_total_at_save": total, "stopped_by": meta.get("stopped_by")}
    if not declared:
        info["note"] = ("an earlier run's ledger is present although the run script declared none: it is counted "
                        "(counting more can only stop the search sooner)%s"
                        % ("" if runs is None else "; it counts %d run(s) of session 4 that tested candidates" % (runs,)))
    return prior, info


def load_inputs(cfg, weights_sha):
    """The cases, session 3's reference images and the pinned inputs (plan section 0).  Raises InputError."""
    out = {"cases": [], "transfer_reference": cfg.get("transfer_reference"), "input_sha256": {}, "session1": None}
    if cfg["check_pins"] and str(weights_sha) != ACCURATE_SHA256:
        raise InputError("the weights have SHA-256 %s, not the Accurate model's %s" % (weights_sha, ACCURATE_SHA256))
    s3 = cfg.get("s3_inputs_dir")
    cases = None
    if s3:
        if cfg["check_pins"]:
            out["input_sha256"].update(check_session3_inputs(s3))
        cases = load_cases(os.path.join(s3, "section1_results.json"), check_counts=cfg["check_pins"])
        if out["transfer_reference"] is None:
            out["transfer_reference"] = load_transfer_reference(os.path.join(s3, "transfer_results.json"), d=cfg["d"])
    if cfg.get("cases") is not None:
        cases = normalise_cases(cfg["cases"])
    if cases is None:
        if cfg["check_pins"]:
            raise InputError("no cases: session3_inputs/ (s3_inputs_dir) must be given")
        cases = []
    out["cases"] = cases
    s1, s2 = cfg.get("s1_dir"), cfg.get("s2_dir")
    if s1 and s2:
        out["input_sha256"].update(C.check_input_files(s1, s2))
        cs = read_json(os.path.join(s1, "compare_accurate_d13_summary.json"))
        m = (cs.get("margins") or {}).get("accurate_d13_T13")
        if cs.get("rule1") != "PASS" or m is None or float(m) != float(cfg["margin"]):
            raise InputError("compare_accurate_d13_summary.json: RULE 1 %r, margin %r (the configured margin is %r)"
                             % (cs.get("rule1"), m, cfg["margin"]))
        out["session1"] = {"rule1": cs.get("rule1"), "margin": float(m)}
    elif cfg["check_pins"]:
        raise InputError("session1_inputs/ and session2_inputs/ (s1_dir, s2_dir) must be given (PLAN_SESION_4.md section 0)")
    return out


# ----------------------------------------------------------------------------
# circuits, mechanisms; candidates
# ----------------------------------------------------------------------------

def build_state(d, T, basis, ps=PLAN_PS, ref_p=REF_P):
    """search_multi.BasisState of one basis (circuits at every p, the undecomposed model at ref_p, matchers)."""
    cfg = sm.make_config(d=int(d), T=int(T), ps=[float(p) for p in ps], bases=[basis], a_graph_p=float(ref_p))
    return sm.BasisState(cfg, basis)


def canonical(members):
    t = tuple(sorted(int(m) for m in members))
    if len(set(t)) != len(t):
        raise AssertionError("candidate %r has a repeated mechanism" % (members,))
    return t


def sample_text(basis, members):
    """PLAN_SESION_4.md section 2: '<basis>:<its mechanism indices in increasing order, in decimal, comma-separated>'."""
    return "%s:%s" % (basis, ",".join(str(int(m)) for m in sorted(int(x) for x in members)))


def digest64(basis, members):
    """The first 8 bytes of SHA-256(sample_text), read as a big-endian integer."""
    return int.from_bytes(hashlib.sha256(sample_text(basis, members).encode("ascii")).digest()[:8], "big")


def in_sample(basis, members, denominator=SAMPLE_DENOMINATOR):
    """True iff the candidate is in the 1 % sample: digest64 < floor(2^64 / denominator)."""
    return digest64(basis, members) < (1 << 64) // int(denominator)


def dets_obs4(st, sets, max_size=MAX_SIZE):
    """Dense detection events (N, ndet) uint8 and observable flips (N,) of sets of 1..max_size mechanisms."""
    N = len(sets)
    mem = np.full((N, int(max_size)), st.n_mech, dtype=np.int64)          # st.sym has a zero row at index n_mech
    for r, s in enumerate(sets):
        if not (1 <= len(s) <= int(max_size)) or len(set(s)) != len(s):
            raise AssertionError("candidate %r is not a set of 1 to %d distinct mechanisms" % (s, max_size))
        if min(s) < 0 or max(s) >= st.n_mech:
            raise AssertionError("candidate %r names a mechanism outside 0..%d" % (s, st.n_mech - 1))
        mem[r, :len(s)] = s
    dets = st.sym[mem[:, 0]].copy()
    obs = st.obsv[mem[:, 0]].copy()
    for c in range(1, int(max_size)):
        dets ^= st.sym[mem[:, c]]
        obs ^= st.obsv[mem[:, c]]
    return dets, obs


# ----------------------------------------------------------------------------
# family D: the location table, the rounds, the placements
# ----------------------------------------------------------------------------

def _symptom_key(ex):
    dset, oset = set(), set()
    for term in ex.dem_error_terms:
        t = term.dem_target
        if t.is_relative_detector_id():
            dset ^= {int(t.val)}
        elif t.is_logical_observable_id():
            oset ^= {int(t.val)}
    return (tuple(sorted(dset)), tuple(sorted(oset)))


class LocationTable(object):
    """PLAN_SESION_4.md section 1, family D: every circuit location (instruction offset in the flattened circuit,
    sorted Pauli product) that Stim's explanation of the WHOLE undecomposed model lists, with its mechanism
    (explain_detector_error_model_errors, reduce_to_one_representative_error=False), built once per basis.
    A location listed under two mechanisms is 'ambiguous' (a lookup then says so).  check() verifies that every
    mechanism is listed and that the representative fault of every mechanism (the one session 2's fault injection
    uses) is listed under that mechanism."""

    def __init__(self, frame):
        t0 = time.time()
        self.frame = frame
        expl = frame.injector.flat.explain_detector_error_model_errors(
            dem_filter=None, reduce_to_one_representative_error=False)
        self.map = {}
        self.ambiguous = set()
        self.n_explained = len(expl)
        self.n_locations = 0
        self.unreadable_locations = 0
        self.unknown_symptoms = 0
        for ex in expl:
            m = frame.st.index_of.get(_symptom_key(ex))
            if m is None:
                self.unknown_symptoms += 1
                continue
            for loc in ex.circuit_error_locations:
                try:
                    k, paulis = frame.injector.location_fault(loc)
                except AssertionError:
                    self.unreadable_locations += 1
                    continue
                lk = (int(k), tuple(sorted((str(a), int(q)) for a, q in paulis)))
                old = self.map.get(lk)
                if old is not None and old != m:
                    self.ambiguous.add(lk)
                self.map[lk] = int(m)
                self.n_locations += 1
        del expl
        self.seconds = time.time() - t0

    def lookup(self, offset, paulis):
        """(mechanism, None) or (None, reason class)."""
        lk = (int(offset), tuple(sorted((str(a), int(q)) for a, q in paulis)))
        if lk in self.ambiguous:
            return None, "listed under several mechanisms"
        m = self.map.get(lk)
        if m is None:
            return None, "not in the explanation table"
        return m, None

    def check(self):
        """Raises Defect when the table does not agree with the model and with the representative faults."""
        st = self.frame.st
        problems = []
        if self.unknown_symptoms:
            problems.append("%d explained errors have a symptom that is no mechanism of the model" % (self.unknown_symptoms,))
        listed = set(self.map.values())
        if len(listed) != st.n_mech:
            problems.append("%d of the %d mechanisms are listed" % (len(listed), st.n_mech))
        bad = 0
        for m in range(st.n_mech):
            k, paulis = self.frame.injector.location_fault(self.frame.injector.by_key[st.ref.key(m)])
            got, _why = self.lookup(k, paulis)
            if got != m:
                bad += 1
        if bad:
            problems.append("the representative fault of %d mechanisms is not listed under its mechanism" % (bad,))
        if problems:
            raise Defect("location table d=%d basis %s: %s" % (st.d, st.basis, "; ".join(problems)))
        return self.info()

    def info(self):
        return {"explained_errors": self.n_explained, "locations": self.n_locations, "distinct_locations": len(self.map),
                "ambiguous_locations": len(self.ambiguous), "unreadable_locations": self.unreadable_locations,
                "unknown_symptoms": self.unknown_symptoms, "seconds": self.seconds}


class RoundInfo(object):
    """Length and position of the first TICK of every round of a transfer.CircuitLayout."""

    def __init__(self, layout):
        self.T = int(layout.T)
        self.length = {}
        self.first_tick = {}
        for (r, pos), k in layout.index.items():
            self.length[r] = max(self.length.get(r, 0), pos + 1)
            if layout.insts[k].name == "TICK" and (r not in self.first_tick or pos < self.first_tick[r]):
                self.first_tick[r] = pos


class Placer(object):
    """Family D's placements of the cases of one basis (src: transfer.CodeFrame at d = 9; dst: at d = 13; table:
    dst's LocationTable).  See the module docstring for the rule; place() returns the image mechanisms."""

    def __init__(self, src, dst, table):
        self.src, self.dst, self.table = src, dst, table
        self.rs, self.rd = RoundInfo(src.layout), RoundInfo(dst.layout)
        self.Ts, self.Td = int(src.T), int(dst.T)
        self.extent = 2 * int(dst.d)

    def faults(self, members):
        return [self.src.representative_fault(int(m)) for m in members]

    def corner_shift(self, corner_index):
        """(a_T, b_T) of family T's corner: a coordinate relative to a corner at 2d moves by 2 (d' - d)."""
        cx, cy = tr.corners(self.src.d)[int(corner_index)]
        s = int(self.dst.d) - int(self.src.d)
        return (0 if cx == 0 else s, 0 if cy == 0 else s)

    def _is_prep(self, r, pos):
        ft = self.rs.first_tick.get(r)
        return ft is not None and pos < ft

    def dt_values(self, faults):
        lo, hi = -10 ** 9, 10 ** 9
        for f in faults:
            r, pos = int(f["round"]), int(f["position"])
            if r >= self.Ts - 1:                                 # the final round, or the final data measurement
                lo, hi = max(lo, 0), min(hi, 0)
            elif self._is_prep(r, pos):
                if r == 0:
                    lo, hi = max(lo, 0), min(hi, 0)
                else:                                             # a bulk round's preparation error stays in bulk
                    lo, hi = max(lo, 1 - r), min(hi, self.Td - 2 - r)
            else:
                lo, hi = max(lo, -r), min(hi, self.Td - 2 - r)
        return list(range(lo, hi + 1)) if lo <= hi else []

    def _qubits(self, faults):
        qs = set()
        for f in faults:
            qs.update(int(q) for q in f["gate_qubits"])
            qs.update(int(q) for _a, q in f["paulis"])
        return sorted(qs)

    def domain(self, faults, centre):
        """Every (a, b, dt) of the enumeration domain, in the plan's order around centre = (a0, b0)."""
        xs = [self.src.coords[q][0] for q in self._qubits(faults)]
        ys = [self.src.coords[q][1] for q in self._qubits(faults)]
        a_lo, a_hi = -(min(xs) // 2), (self.extent - max(xs)) // 2
        b_lo, b_hi = -(min(ys) // 2), (self.extent - max(ys)) // 2
        a0, b0 = int(centre[0]), int(centre[1])
        out = []
        for dt in self.dt_values(faults):
            for a in range(a_lo, a_hi + 1):
                for b in range(b_lo, b_hi + 1):
                    if (a + b) % 2 == 0:
                        out.append((abs(a - a0) + abs(b - b0) + abs(dt), dt, a, b))
        out.sort()
        return [(a, b, dt) for _dist, dt, a, b in out]

    def image_round_pos(self, f, dt):
        r, pos = int(f["round"]), int(f["position"])
        if r >= self.Ts - 1:
            return r + (self.Td - self.Ts), pos                   # final round -> final round, same position
        r2 = r + int(dt)
        if r2 not in self.rd.length:
            return r2, None
        return r2, self.rd.length[r2] - 1 - (self.rs.length[r] - 1 - pos)     # the same position from the end

    def place(self, faults, a, b, dt):
        """{possible, reason, detail, members (sorted tuple), image_faults [(offset, [(letter, qubit)])]}."""
        out = {"possible": False, "reason": None, "detail": None, "members": None, "image_faults": None}
        mechs, images = [], []
        for f in faults:
            r2, pos2 = self.image_round_pos(f, dt)
            k2 = None if pos2 is None else self.dst.layout.index.get((r2, pos2))
            if k2 is None:
                out.update(reason="no instruction at that round and position", detail="round %s position %s" % (r2, pos2))
                return out
            name2, args2 = self.dst.layout.signature(k2)
            if name2 != f["gate"] or args2 != list(f["args"]):
                out.update(reason="a different gate", detail="%s%r instead of %s%r" % (name2, args2, f["gate"], f["args"]))
                return out
            qmap = {}
            for q in list(f["gate_qubits"]) + [q for _l, q in f["paulis"]]:
                q = int(q)
                if q in qmap:
                    continue
                x, y = self.src.coords[q]
                q2 = self.dst.inverse.get((x + 2 * int(a), y + 2 * int(b)))
                if q2 is None:
                    out.update(reason="outside the patch", detail="qubit %d at %r" % (q, (x, y)))
                    return out
                if self.dst.kind[q2] != self.src.kind[q]:
                    out.update(reason="a qubit of another kind", detail="%s qubit %d onto %s qubit %d"
                               % (self.src.kind[q], q, self.dst.kind[q2], q2))
                    return out
                qmap[q] = q2
            gate2 = [qmap[int(q)] for q in f["gate_qubits"]]
            targets2 = self.dst.layout.qubit_targets(k2)
            n = len(gate2)
            if n < 1 or not any(targets2[s:s + n] == gate2 for s in range(0, len(targets2) - n + 1, n)):
                out.update(reason="not a target group of the instruction", detail="qubits %r" % (gate2,))
                return out
            paulis2 = [(str(l_), qmap[int(q)]) for l_, q in f["paulis"]]
            m, why = self.table.lookup(k2, paulis2)
            if m is None:
                out.update(reason=why, detail="offset %d %r" % (k2, paulis2))
                return out
            mechs.append(int(m))
            images.append((int(k2), paulis2))
        if len(set(mechs)) != len(mechs):
            out.update(reason="two faults with the same image mechanism")
            return out
        out.update(possible=True, members=tuple(sorted(mechs)), image_faults=images, member_list=mechs)
        return out


def check_placement(placer, frame, st, case, a, b, dt, members, label):
    """Family D's fault-injection check of ONE placement (PLAN_SESION_4.md section 1: "every hit of family D ...
    checked by fault injection (transfer.py's two paths ...); a failure is a defect"): the case placed again at
    (a, b, dt) with the location table must give the stored members, and its image faults injected together into
    the noiseless circuit of frame must give the XOR of the image mechanisms' detection events and observable flip.
    Raises Defect.  Used by Search4.verify_family_d and, for the hits whose check the search did not make, by
    s4_rule4.run_r43 (review round 2, R2-R2-r1-m4)."""
    a, b, dt = int(a), int(b), int(dt)
    want = tuple(sorted(int(m) for m in members))
    p = placer.place(placer.faults(case["members"]), a, b, dt)
    if not p["possible"] or tuple(p["members"]) != want:
        raise Defect("basis %s: family D %s (case %s, placement %r) places again as %r (%s), stored %r"
                     % (st.basis, label, case["id"], (a, b, dt), p["members"], p.get("reason"), want))
    d1, o1 = circuit.symptom_xor(st.ref, list(p["members"]))
    d2, o2 = frame.injector.measure([(k2, list(ps)) for k2, ps in p["image_faults"]])
    if not (np.array_equal(d1, d2) and np.array_equal(o1, o2)):
        raise Defect("basis %s: family D %s (case %s): the image faults injected together give detectors %r obs %r, the "
                     "image mechanisms %r obs %r" % (st.basis, label, case["id"], np.flatnonzero(d2).tolist(), o2.tolist(),
                                                     np.flatnonzero(d1).tolist(), o1.tolist()))
    return p


def family_t_images(src, dst, cases):
    """Family T (PLAN_SESION_4.md section 1): the image at d' of each case by the transfer of PLAN_SESION_3.md
    section 2, computed as in session 3 (transfer.image_of_set by fault injection, then Stim's explanation must
    confirm every image fault).  Returns one plain dict per case (possible, members, reason, corner_index).  The
    combined fault injection of image_of_set raising is a defect."""
    try:
        rs = [tr.image_of_set(src, dst, c["members"]) for c in cases]
        bad, _listed = tr.confirm_with_explanation(dst, rs)
    except AssertionError as exc:
        raise Defect("family T: the transfer's own check failed: %s" % (str(exc)[:2000],))
    out = []
    for c, r in zip(cases, rs):
        out.append({"id": c["id"], "possible": bool(r.get("possible")), "members": r.get("members"),
                    "reason": r.get("reason"), "reason_class": None if r.get("possible") else tr.reason_class(r.get("reason")),
                    "corner_index": int(r["corner_index"]), "corner": r.get("corner"),
                    "explanation_confirms": r.get("explanation_confirms")})
    return out, bad


# ----------------------------------------------------------------------------
# family A: near-minimum logical paths
# ----------------------------------------------------------------------------

def find_near_min_paths(graph, w0, seed, max_paths, max_runs, perturbation, rel_tol, progress=None):
    """PLAN_SESION_4.md section 1, family A: path 1 = the exact minimum-weight path of the plain Dijkstra; ALL
    max_runs randomised runs are made (every edge weight times (1 + perturbation u), u uniform in [0, 1), numpy
    default_rng(seed), one u per edge, as session 2), and every distinct path (set of edges) they return is kept
    whatever its original weight; the paths are ordered by original weight (math.fsum; a weight within rel_tol of
    W_min counts as W_min) and then by the order found, and the first max_paths are returned.  A path lighter than
    W_min (1 - rel_tol), or heavier than (1 + perturbation) W_min (1 + rel_tol), means a Dijkstra is not exact:
    AssertionError."""
    w0 = [float(x) for x in w0]
    if any((not (x >= 0.0)) or math.isinf(x) for x in w0):
        raise ValueError("edge weights must be finite and non-negative")
    t0 = time.time()
    dist0, exact = sm.shortest_path(graph, w0)
    if exact is None:
        raise AssertionError("no path joins the boundary in layer 0 to the boundary in layer 1")
    w_min = math.fsum(w0[e] for e in exact)
    if abs(w_min - dist0) > 1e-9 * max(1.0, abs(w_min)):
        raise AssertionError("the exact path weighs %r but Dijkstra's distance is %r" % (w_min, dist0))
    W = np.asarray(w0, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    found = [(w_min, 0, list(exact))]
    keys = {tuple(sorted(exact)): 0}
    runs = repeated = 0
    upper = (1.0 + float(perturbation)) * w_min * (1.0 + float(rel_tol))
    last = t0
    while runs < int(max_runs):
        u = rng.random(len(w0))
        wp = (W * (1.0 + float(perturbation) * u)).tolist()
        _d, walk = sm.shortest_path(graph, wp)
        runs += 1
        if walk is None:
            raise AssertionError("a randomised run found no path although the exact run did")
        wt = math.fsum(w0[e] for e in walk)
        if wt < w_min * (1.0 - float(rel_tol)):
            raise AssertionError("EXACTNESS: a randomised run found a path of weight %.17g below W_min %.17g" % (wt, w_min))
        if wt > upper:
            raise AssertionError("EXACTNESS: a randomised run returned a path of weight %.17g above %.17g = (1 + %g) W_min"
                                 % (wt, upper, perturbation))
        key = tuple(sorted(walk))
        if key in keys:
            repeated += 1
            continue
        keys[key] = len(found)
        found.append((wt, len(found), list(walk)))
        now = time.time()
        if progress is not None and now - last > 30.0:
            last = now
            progress("path finder: %d runs, %d distinct paths, %.1f ms per run" % (runs, len(found), 1000.0 * (now - t0) / runs))

    def sort_key(t):
        w = t[0] if abs(t[0] - w_min) > float(rel_tol) * abs(w_min) else w_min
        return (w, t[1])

    ordered = sorted(found, key=sort_key)
    kept = ordered[:int(max_paths)]
    at_min = lambda w: abs(w - w_min) <= float(rel_tol) * abs(w_min)
    return {"w_min": w_min, "exact_path": list(exact), "exact_path_edges": len(exact), "runs": runs,
            "runs_repeating_a_path": repeated, "distinct_paths_found": len(found),
            "distinct_paths_at_w_min": sum(1 for t in found if at_min(t[0])),
            "kept": [(float(t[0]), int(t[1]), list(t[2])) for t in kept],
            "kept_at_w_min": sum(1 for t in kept if at_min(t[0])),
            "kept_above_w_min": sum(1 for t in kept if not at_min(t[0])),
            "largest_weight_kept": float(max(t[0] for t in kept)) if kept else None,
            "path_1_is_the_exact_path": bool(kept) and kept[0][1] == 0,
            "seconds": time.time() - t0}


def family_a_stream4(paths, sizes, stats):
    """For each kept path (weight, mechanisms in path order), in order: all its subsets of each size in sizes
    (6, 5, 4, 3), in the order of itertools.combinations of the positions along the path."""
    for pi, (w, path) in enumerate(paths):
        stats["paths_reached"] = pi + 1
        stats["largest_weight_used"] = float(w) if stats.get("largest_weight_used") is None else max(
            float(w), stats["largest_weight_used"])
        for k in sizes:
            for combo in itertools.combinations(path, int(k)):
                stats["subsets_enumerated_size_%d" % (int(k),)] = stats.get("subsets_enumerated_size_%d" % (int(k),), 0) + 1
                yield tuple(sorted(int(c) for c in combo)), None


# ----------------------------------------------------------------------------
# family B: one mutation (session 2's draw, sizes 1..6)
# ----------------------------------------------------------------------------

def propose_mutation4(rng, F, neighbors, min_size=MIN_SIZE, max_size=MAX_SIZE, max_tries=B_MAX_TRIES):
    """As search_multi.propose_mutation (a move uniformly among the allowed ones, then a member uniformly, then a
    mechanism uniformly among those sharing a detector with it and not in F; after max_tries draws without an allowed
    mutation the step proposes nothing), with add only if |F| < max_size and remove only if |F| > min_size."""
    F = list(F)
    moves = ["replace"]
    if len(F) < int(max_size):
        moves.append("add")
    if len(F) > int(min_size):
        moves.append("remove")
    for _ in range(int(max_tries)):
        mv = moves[int(rng.integers(len(moves)))]
        i = int(rng.integers(len(F)))
        if mv == "remove":
            return tuple(sorted(F[:i] + F[i + 1:])), mv
        cand = [c for c in neighbors(F[i]) if c not in F]
        if not cand:
            continue
        c = int(cand[int(rng.integers(len(cand)))])
        G = (F[:i] + F[i + 1:] + [c]) if mv == "replace" else (F + [c])
        return tuple(sorted(G)), mv
    return None, None


# ----------------------------------------------------------------------------
# passes that are not candidates; the decision log; the store
# ----------------------------------------------------------------------------

class _SubLedger(object):
    def __init__(self, counter, category):
        self.counter, self.category = counter, category

    def start(self, k):
        self.counter.add(self.category, int(k))

    def allowance(self):
        return float("inf")


class PassCounter(object):
    """Forward passes that are NOT candidates (PLAN_SESION_4.md section 1, "What the ledger counts"): the
    re-evaluations in double precision, the rule-2 checks, the port check, R4.3's passes, NVIDIA's rows.  Counted
    apart in a JSON file (accumulated over the runs that use the same output folder), reported, never refused."""

    def __init__(self, path):
        self.path = path
        self.d = {"counts": {}, "meaning": "forward passes that are not candidates of rule 3 (re-evaluations, checks, "
                                          "R4.3, NVIDIA's rows); never added to the ledger, never refused by its guard",
                  "created_utc": _now()}
        if path and os.path.isfile(path):
            try:
                old = read_json(path)
                self.d["counts"] = dict((str(k), int(v)) for k, v in (old.get("counts") or {}).items())
                self.d["created_utc"] = old.get("created_utc", self.d["created_utc"])
            except Exception:
                pass
        self._dirty = 0

    def add(self, category, k):
        c = str(category)
        self.d["counts"][c] = int(self.d["counts"].get(c, 0)) + int(k)
        self._dirty += 1
        if self._dirty >= 20:
            self.save()

    def as_ledger(self, category):
        """A ledger-like object (start(k)) for code written for search_multi.Ledger (s3_common.r43)."""
        return _SubLedger(self, category)

    def save(self):
        if self.path:
            self.d["updated_utc"] = _now()
            write_json(self.path, self.d)
        self._dirty = 0

    def counts(self):
        return dict(self.d["counts"])


class DecisionLog(object):
    """The thresholded outputs (packed bits) of every evaluated candidate, appended per basis to
    <out>/<tag>_<basis>_decisions.<run>.bin as records (row int64, key uint64 = digest64 of the candidate, bits).
    The large output for a later audit; never read by the search.  load_decisions() rebuilds them (last record of a
    row wins; a record whose key differs from the stored candidate's is ignored)."""

    def __init__(self, out, tag, nbytes, run_id):
        self.out, self.tag, self.nbytes, self.run_id = out, tag, int(nbytes), run_id
        self.dtype = np.dtype([("row", "<i8"), ("key", "<u8"), ("bits", "u1", (self.nbytes,))])
        self.files = {}

    def path(self, basis):
        return os.path.join(self.out, "%s_%s_decisions.%s.bin" % (self.tag, basis, self.run_id))

    def append(self, basis, rows, keys, packed):
        rec = np.zeros(len(rows), dtype=self.dtype)
        rec["row"] = np.asarray(rows, dtype=np.int64)
        rec["key"] = np.asarray(keys, dtype=np.uint64)
        rec["bits"] = np.asarray(packed, dtype=np.uint8)
        with open(self.path(basis), "ab") as f:
            f.write(rec.tobytes())
            f.flush()


def load_decisions(out, tag, basis, store_keys, nbytes):
    """(bits (n, nbytes) uint8, present (n,) bool) for the n candidates whose digest64 keys are store_keys."""
    dtype = np.dtype([("row", "<i8"), ("key", "<u8"), ("bits", "u1", (int(nbytes),))])
    n = len(store_keys)
    keys = np.asarray(store_keys, dtype=np.uint64)
    bits = np.zeros((n, int(nbytes)), dtype=np.uint8)
    present = np.zeros(n, dtype=bool)
    prefix = "%s_%s_decisions." % (tag, basis)
    for name in sorted(f for f in os.listdir(out) if f.startswith(prefix) and f.endswith(".bin")):
        rec = np.fromfile(os.path.join(out, name), dtype=dtype)
        for r in rec:
            row = int(r["row"])
            if 0 <= row < n and int(r["key"]) == int(keys[row]):
                bits[row] = r["bits"]
                present[row] = True
    return bits, present


_FIELDS4 = ("members", "family", "b_chain", "b_step", "case_idx", "place_a", "place_b", "place_dt",
            "sym_w", "obs", "n_dec_on", "n_off", "res_w", "pre_L", "margin", "max_dec", "score", "base", "fin",
            "screen_fin", "screen_margin", "flags", "delta_near", "delta_all", "flips_inside")
_RES_FIELDS = _FIELDS4[8:]
FLAG_REEVALUATED, FLAG_SCREEN_HIT, FLAG_SCREEN_IN_MARGIN, FLAG_SAMPLE = 1, 2, 4, 8


class Store4(object):
    """The evaluated candidates of one basis, in evaluation order (row = record).  Per candidate: members (-1
    padded), family, family B's chain and step, family T/D's case index and placement (a, b, dt), symptom weight,
    observable flip, decisions equal to 1, decisions off the symptom (s's first term), residual weight, pre_L, the
    decision margin and the largest decision logit, s, PyMatching alone (base) and the pipeline (fin) per p -- from
    double precision when re-evaluated, from the screen otherwise --, the screen's own pipeline outcome and margin,
    flags (1 re-evaluated, 2 screen hit, 4 a screen decision inside the margin, 8 the 1 % sample), Delta_near,
    Delta_all (NaN when not re-evaluated) and the decisions inside the margin that differ (-1 when not
    re-evaluated).  Not the decisions themselves (DecisionLog)."""

    def __init__(self, capacity, n_p, max_size=MAX_SIZE):
        cap = int(capacity)
        self.capacity, self.n, self.max_size = cap, 0, int(max_size)
        self.members = np.full((cap, self.max_size), -1, dtype=np.int32)
        self.family = np.zeros(cap, dtype=np.int8)
        self.b_chain = np.full(cap, -1, dtype=np.int32)
        self.b_step = np.full(cap, -1, dtype=np.int32)
        self.case_idx = np.full(cap, -1, dtype=np.int32)
        self.place_a = np.zeros(cap, dtype=np.int16)
        self.place_b = np.zeros(cap, dtype=np.int16)
        self.place_dt = np.zeros(cap, dtype=np.int16)
        self.sym_w = np.zeros(cap, dtype=np.int32)
        self.obs = np.zeros(cap, dtype=np.uint8)
        self.n_dec_on = np.zeros(cap, dtype=np.int32)
        self.n_off = np.zeros(cap, dtype=np.int32)
        self.res_w = np.zeros(cap, dtype=np.int32)
        self.pre_L = np.zeros(cap, dtype=np.uint8)
        self.margin = np.zeros(cap, dtype=np.float64)
        self.max_dec = np.zeros(cap, dtype=np.float64)
        self.score = np.zeros(cap, dtype=np.int64)
        self.base = np.zeros((cap, int(n_p)), dtype=np.uint8)
        self.fin = np.zeros((cap, int(n_p)), dtype=np.uint8)
        self.screen_fin = np.zeros((cap, int(n_p)), dtype=np.uint8)
        self.screen_margin = np.zeros(cap, dtype=np.float64)
        self.flags = np.zeros(cap, dtype=np.uint8)
        self.delta_near = np.full(cap, np.nan, dtype=np.float64)
        self.delta_all = np.full(cap, np.nan, dtype=np.float64)
        self.flips_inside = np.full(cap, -1, dtype=np.int32)
        self.index = {}
        self.count = dict((f, 0) for f in FAMILIES)

    def key(self, row):
        return tuple(int(x) for x in self.members[row] if x >= 0)

    def add(self, sets, res, fam, metas=None, chains=None, step=None):
        k = len(sets)
        lo, hi = self.n, self.n + k
        if hi > self.capacity:
            raise AssertionError("the store of evaluated candidates is full (%d)" % (self.capacity,))
        for r, s in enumerate(sets):
            if s in self.index:
                raise AssertionError("candidate %r would be stored twice" % (s,))
            self.members[lo + r, :] = -1
            self.members[lo + r, :len(s)] = s
            self.index[s] = lo + r
        self.family[lo:hi] = FAM_CODE[fam]
        if chains is not None:
            self.b_chain[lo:hi] = np.asarray(chains, dtype=np.int32)
            self.b_step[lo:hi] = int(step)
        if metas is not None:
            for r, m in enumerate(metas):
                if m is not None:
                    self.case_idx[lo + r], self.place_a[lo + r], self.place_b[lo + r], self.place_dt[lo + r] = m
        for name in _RES_FIELDS:
            getattr(self, name)[lo:hi] = res[name]
        self.n = hi
        self.count[fam] += k

    def arrays(self, prefix):
        return dict((prefix + name, getattr(self, name)[:self.n]) for name in _FIELDS4)

    def load(self, z, prefix, n):
        n = int(n)
        if n > self.capacity:
            raise InputError("the checkpoint holds %d candidates, more than the capacity %d" % (n, self.capacity))
        for name in _FIELDS4:
            arr = z[prefix + name]
            if arr.shape[0] != n:
                raise InputError("checkpoint field %s%s has %d rows, expected %d" % (prefix, name, arr.shape[0], n))
            getattr(self, name)[:n] = arr
        self.n = n
        self.index = {}
        self.count = dict((f, 0) for f in FAMILIES)
        for row in range(n):
            s = self.key(row)
            if s in self.index:
                raise InputError("the checkpoint holds candidate %r twice" % (s,))
            self.index[s] = row
            self.count[FAM_NAME[int(self.family[row])]] += 1


# ----------------------------------------------------------------------------
# what the search needs before it starts (circuits, frames, tables, family T)
# ----------------------------------------------------------------------------

class World(object):
    """The circuits, mechanisms and matchers at (d, T) per basis; for the bases with cases and a family T or D
    budget: the source states at (src_d, src_T) (the cases' member indices), the transfer frames, the location
    table, the placer and family T's images.  build() raises InputError (a pin differs) or Defect."""

    def __init__(self, cfg, cases):
        self.cfg = cfg
        self.bases = list(cfg["bases"])
        self.cases = dict((b, sorted([c for c in cases if c["basis"] == b], key=lambda c: c["order"])) for b in self.bases)
        self.states, self.src_states, self.frames, self.src_frames = {}, {}, {}, {}
        self.tables, self.placers, self.t_results = {}, {}, {}
        self.timing, self.info = {}, {"tables": {}, "family_t": {}}

    def build(self):
        cfg = self.cfg
        for b in self.bases:
            t0 = time.time()
            st = build_state(cfg["d"], cfg["T"], b, cfg["ps"], cfg["ref_p"])
            self.states[b] = st
            self.timing["state_%s" % (b,)] = time.time() - t0
            log("d=%d basis %s: %d detectors, %d mechanisms; circuits %s (%.1f s)"
                % (st.d, b, st.ndet, st.n_mech, json.dumps(st.circuit_sha256, sort_keys=True), time.time() - t0))
            if cfg["check_pins"]:
                if st.circuit_sha256 != D13_CIRCUITS[b] or st.n_mech != PLAN_S_COUNTS[b]:
                    raise InputError("basis %s: circuits %r and %d mechanisms at d=%d; session 3 had %r and %d (the member "
                                     "indices would not mean the same mechanisms)"
                                     % (b, st.circuit_sha256, st.n_mech, st.d, D13_CIRCUITS[b], PLAN_S_COUNTS[b]))
        for b in self.bases:
            cb = self.cases[b]
            if not cb or (int(cfg["budgets"]["T"][b]) <= 0 and int(cfg["budgets"]["D"][b]) <= 0):
                continue
            t0 = time.time()
            src = build_state(cfg["src_d"], cfg["src_T"], b, cfg["ps"], cfg["ref_p"])
            self.src_states[b] = src
            if cfg["check_pins"] and (src.circuit_sha256 != D9_CIRCUITS[b] or src.n_mech != D9_MECHANISMS[b]):
                raise InputError("basis %s: the d=%d circuits %r (%d mechanisms) are not session 2's %r (%d)"
                                 % (b, src.d, src.circuit_sha256, src.n_mech, D9_CIRCUITS[b], D9_MECHANISMS[b]))
            bad = []
            for c in cb:
                if max(c["members"]) >= src.n_mech:
                    raise InputError("case %s names a mechanism outside the d=%d model" % (c["id"], src.d))
                if c.get("symptom_weight") is not None:
                    dd, _oo = dets_obs4(src, [tuple(c["members"])], max_size=max(len(c["members"]), 1))
                    if int(dd.sum()) != int(c["symptom_weight"]):
                        bad.append(c["id"])
            if bad:
                raise InputError("basis %s: the symptom weight of %d cases differs from session 3's (first: %s): the member "
                                 "indices would not mean the same mechanisms" % (b, len(bad), bad[0]))
            self.src_frames[b] = tr.CodeFrame(src)
            self.frames[b] = tr.CodeFrame(self.states[b])
            self.timing["frames_%s" % (b,)] = time.time() - t0
            t0 = time.time()
            table = LocationTable(self.frames[b])
            self.info["tables"][b] = table.check()
            self.tables[b] = table
            self.timing["table_%s" % (b,)] = time.time() - t0
            log("basis %s: location table of Stim's explanation (d=%d): %d locations, %d ambiguous (%.1f s)"
                % (b, self.states[b].d, len(table.map), len(table.ambiguous), time.time() - t0))
            self.placers[b] = Placer(self.src_frames[b], self.frames[b], table)
            t0 = time.time()
            res, not_confirmed = family_t_images(self.src_frames[b], self.frames[b], cb)
            self.t_results[b] = res
            self.timing["family_t_%s" % (b,)] = time.time() - t0
            reasons = collections.Counter(r["reason_class"] for r in res if not r["possible"])
            self.info["family_t"][b] = {"cases": len(cb), "possible": sum(1 for r in res if r["possible"]),
                                        "not_possible_by_reason": dict(reasons),
                                        "not_confirmed_by_the_explanation": int(not_confirmed),
                                        "seconds": self.timing["family_t_%s" % (b,)]}
            log("basis %s: family T: %d of %d images possible (%.1f s)" % (b, self.info["family_t"][b]["possible"], len(cb),
                                                                           time.time() - t0))

    def t_shift(self, basis, ci):
        """(a_T, b_T, possible) of case ci of the basis."""
        r = self.t_results[basis][ci]
        a, b = self.placers[basis].corner_shift(r["corner_index"])
        return a, b, bool(r["possible"])

    def check_family_t(self, reference):
        """PLAN_SESION_4.md section 1, family T, before the search: the images of the cases that session 3
        transferred must equal session 3's (reference: {id: {possible, members}}), and every image must give the
        same verdict (and then the same mechanisms) as its placement computed with family D's table.  Returns a
        report; raises Defect on a difference."""
        diffs = []
        compared = 0
        seen_ids = set()
        for b in self.bases:
            if b not in self.t_results:
                continue
            placer = self.placers[b]
            for ci, (c, r) in enumerate(zip(self.cases[b], self.t_results[b])):
                seen_ids.add(c["id"])
                ref = None if reference is None else reference.get(c["id"])
                if ref is not None:
                    compared += 1
                    if bool(ref["possible"]) != r["possible"] or (r["possible"] and sorted(ref["members"]) != sorted(r["members"])):
                        diffs.append("case %s: image %s %r, session 3 %s %r" % (c["id"], r["possible"], r["members"],
                                                                                 ref["possible"], ref["members"]))
                a, bb, _pos = self.t_shift(b, ci)
                p = placer.place(placer.faults(c["members"]), a, bb, 0)
                if p["possible"] != r["possible"] or (r["possible"] and list(p["members"]) != sorted(r["members"])):
                    diffs.append("case %s: family T %s %r, D's table at (%d, %d, 0) %s %r (%s)"
                                 % (c["id"], r["possible"], r["members"], a, bb, p["possible"], p["members"], p["reason"]))
        missing = sorted(set(reference or {}) - seen_ids)
        if missing:
            diffs.append("%d cases of session 3's transfer are not among the cases (first: %s)" % (len(missing), missing[0]))
        report = {"compared_with_session3": compared, "reference_cases": len(reference or {}),
                  "compared_with_the_table": sum(len(v) for v in self.t_results.values()), "differences": diffs[:50],
                  "n_differences": len(diffs)}
        if diffs:
            raise Defect("family T: %d differences before the search (first: %s)" % (len(diffs), diffs[0]))
        return report


# ----------------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------------

class _Batch(object):
    __slots__ = ("basis", "fam", "sets", "metas", "chains", "step", "dets", "obs", "x", "handle")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class Search4(object):
    def __init__(self, net, screen, cfg, world, code_fp):
        self.net, self.screen, self.cfg, self.world, self.code_fp = net, screen, cfg, world, code_fp
        self.states = world.states
        self.bases = list(cfg["bases"])
        self.out, self.tag = cfg["out"], cfg["tag"]
        st0 = self.states[self.bases[0]]
        self.batch = int(cfg["batch"]) if int(cfg["batch"]) > 0 else 4 * int(screen.block_shots(st0.T, st0.d, st0.d))
        self.stores = {}
        for b in self.bases:
            cap = sum(int(cfg["budgets"][f][b]) for f in FAMILIES)
            self.stores[b] = Store4(cap, len(self.states[b].ps), int(cfg["max_size"]))
        self.fstate = dict((f, dict((b, {"done": False, "end": None, "stats": {}}) for b in self.bases)) for f in FAMILIES)
        self.paths = {}
        self.b_budget = {}
        self.ckpt_path = os.path.join(self.out, "%s_checkpoint.npz" % (self.tag,))
        self.ledger = self.passes = self.declog = None
        self.t_start = time.time()
        self.last_ckpt = self.last_log = time.time()
        self.started_this_call = 0
        self.evaluated_this_call = 0
        self.timing = collections.defaultdict(float)
        self._inflight = None
        self._screen_stopped = False          # set when the screen disagreed: every later checkpoint keeps the mark
        self.fingerprint = None
        self.resume = None
        self.run_history = []
        self.run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_%d" % (os.getpid(),)

    # ---- fingerprint, ledger, checkpoint ------------------------------------------------------------
    def make_fingerprint(self):
        cfg = self.cfg
        cases = dict((b, [(c["id"], c["members"]) for c in self.world.cases[b]]) for b in self.bases)
        obj = {"code": self.code_fp, "weights": str(self.net.sha256), "plan": dict((k, cfg[k]) for k in _PLAN_KEYS),
               "cases": sha256_text(json.dumps(cases, sort_keys=True)),
               "circuits": dict((b, self.states[b].circuit_sha256) for b in self.bases),
               "mechanisms": dict((b, self.states[b].n_mech) for b in self.bases),
               "screen_dtype": getattr(self.screen, "dtype_name", None)}
        self.fingerprint = sha256_text(json.dumps(obj, sort_keys=True, default=str))
        return self.fingerprint

    @staticmethod
    def _read_meta(path):
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta_json"]))

    def open(self, prior, runs_in_prior=0):
        """The ledger (prior = session 3 + earlier runs of session 4), the pass counter, the decision log and the
        checkpoint: the local one (same machine), else an earlier run's that travelled in s4_prior_dir and fits,
        else a fresh start.  Raises InputError or RuntimeError (refused).
        runs_in_prior: the number of runs of session 4 that tested candidates counted in the prior (the travelled
        ledger's ledger_runs_counted; 0 without one); recorded in a NEW ledger as LEDGER_RUNS_KEY, so that a later
        run can check its declaration against it (review round 2, R2-R2-r1-m3).
        A checkpoint that travelled in s4_prior_dir is used only when it fits; it is REFUSED (never silently
        replaced by a fresh start) when it cannot be read, does not record its ledger total, or recorded a ledger
        total above this run's prior: that run's evaluations would then be counted nowhere and the session could
        pass the cap of rule 3 (review round 2, R1-R1-M1).  A fresh start remains only for a checkpoint of other
        code / weights / arguments, or of a run that stopped with exit 15, whose ledger IS counted in the prior."""
        cfg = self.cfg
        self.ledger = sm.Ledger(os.path.join(self.out, LEDGER_NAME), self.net.sha256, int(cfg["cap"]), int(prior))
        if LEDGER_RUNS_KEY not in self.ledger.d:
            self.ledger.d[LEDGER_RUNS_KEY] = None if runs_in_prior is None else int(runs_in_prior)
            self.ledger._save()                    # search_multi.Ledger writes its whole dict (the key is kept)
        self.passes = PassCounter(os.path.join(self.out, PASSES_NAME))
        if cfg["keep_decisions"]:
            self.declog = DecisionLog(self.out, self.tag, self.states[self.bases[0]].nbytes, self.run_id)
        self.make_fingerprint()
        how = "fresh"
        if os.path.isfile(self.ckpt_path):
            if cfg["restart"]:
                stale = "%s.stale.%s" % (self.ckpt_path, self.run_id)
                os.replace(self.ckpt_path, stale)
                log("restart: the checkpoint was moved to %s (the ledger of rule 3 keeps counting)" % (stale,))
                how = "fresh (--restart)"
            else:
                meta = read_checkpoint_meta(self.ckpt_path)          # InputError when it cannot be read
                if meta.get("stopped_by") == SCREEN_STOP:
                    raise InputError("the checkpoint %s was written by a run that stopped with exit 15 (the screen "
                                     "disagreed with my copy): it is never resumed; restart moves it aside" % (self.ckpt_path,))
                if meta.get("fingerprint") != self.fingerprint:
                    raise InputError("the checkpoint %s belongs to other code, weights or arguments; nothing was evaluated "
                                     "(restart moves it aside; the ledger of rule 3 keeps counting)" % (self.ckpt_path,))
                self._load_checkpoint(self.ckpt_path, meta)
                how = "local checkpoint"
        elif cfg.get("s4_prior_dir"):
            trav = os.path.join(cfg["s4_prior_dir"], os.path.basename(self.ckpt_path))
            if os.path.isfile(trav):
                meta = read_checkpoint_meta(trav)                   # InputError when it cannot be read
                total_at_save = checkpoint_ledger_total(meta, trav)  # InputError when it is not recorded
                if total_at_save > int(prior):
                    raise InputError("session4_prior/ holds a checkpoint of an earlier run that counted %d candidates "
                                     "(prior and started) at its save, but this run's prior is only %d: that run's ledger "
                                     "is not counted in this run's prior; refused, rule 3 (PLAN_SESION_4.md section 1): "
                                     "retrieve the ledger of the LAST run (kaggle/PASOS_KAGGLE_S4.md)"
                                     % (total_at_save, int(prior)))
                why = []
                if meta.get("stopped_by") == SCREEN_STOP:
                    why.append("the earlier run stopped with exit 15")
                if meta.get("fingerprint") != self.fingerprint:
                    why.append("its code, weights or arguments differ")
                if why:
                    how = "fresh: the earlier run's checkpoint does not fit (%s); every candidate is counted again" % (
                        "; ".join(why),)
                    log(how)
                else:
                    shutil.copyfile(trav, self.ckpt_path)
                    self._load_checkpoint(self.ckpt_path, meta)
                    how = "the earlier run's checkpoint (%s, SHA-256 %s)" % (trav, sha256_file(trav))
        stored = sum(self.stores[b].n for b in self.bases)
        total = int(self.ledger.d["prior_evaluations"]) + self.ledger.started
        if total < int(cfg["session3_prior"]) + stored:
            raise InputError("the ledger of rule 3 counts %d evaluations (prior and started), fewer than session 3's %d "
                             "plus the %d candidates stored in the checkpoint: the ledger was lost or replaced; nothing is "
                             "evaluated" % (total, int(cfg["session3_prior"]), stored))
        self.resume = how
        self.run_history.append({"run_id": self.run_id, "started_utc": _now(), "prior": int(prior), "resume": how})
        log("search: batch %d; ledger: prior %d, %d started, %d allowed; start: %s"
            % (self.batch, int(prior), self.ledger.started, self.ledger.allowance(), how))
        return how

    def save_checkpoint(self, stopped_by=None):
        if self._screen_stopped:
            stopped_by = SCREEN_STOP              # a run that stopped with exit 15 is never resumed (plan section 1)
        arrays = {}
        for b in self.bases:
            arrays.update(self.stores[b].arrays(b + "_"))
        meta = {"fingerprint": self.fingerprint, "n": dict((b, self.stores[b].n) for b in self.bases),
                "families": self.fstate, "b_budget": self.b_budget, "stopped_by": stopped_by,
                "ledger_total_at_save": int(self.ledger.d["prior_evaluations"]) + self.ledger.started,
                "run_history": self.run_history, "saved_utc": _now()}
        arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True, default=_jsonable))
        tmp = self.ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, self.ckpt_path)
        if self.passes is not None:
            self.passes.save()
        self.last_ckpt = time.time()

    def _load_checkpoint(self, path, meta):
        with np.load(path, allow_pickle=False) as z:
            for b in self.bases:
                self.stores[b].load(z, b + "_", meta["n"][b])
        for f in FAMILIES:
            for b in self.bases:
                saved = (meta.get("families") or {}).get(f, {}).get(b)
                if saved:
                    self.fstate[f][b] = saved
        self.b_budget = dict((b, int(v)) for b, v in (meta.get("b_budget") or {}).items())
        self.run_history = list(meta.get("run_history") or [])
        log("resumed from %s: %s candidates stored" % (path, ", ".join("%s %d" % (b, self.stores[b].n) for b in self.bases)))

    def maybe_checkpoint(self):
        if time.time() - self.last_ckpt >= 60.0 * float(self.cfg["checkpoint_min"]):
            self.save_checkpoint()
            log("checkpoint written (%s; ledger %d)" % (", ".join("%s %d" % (b, self.stores[b].n) for b in self.bases),
                                                         self.ledger.started))

    # ---- evaluation: count, launch the screen, finish the batch in flight -----------------------------
    def _time_or_signal(self):
        """A stop due to a signal or to the search's time limit (not the cap, not the debug stop).  Checked between
        batches (in _stop_reason), and also before family A's paths and before each family starts, which have long
        parts that cannot be interrupted (review round 2, R1-R1-m3)."""
        if _STOP["signal"] is not None:
            return "signal %s" % (_STOP["signal"],)
        lim = float(self.cfg["time_limit_min"])
        if lim > 0 and time.time() - self.t_start > 60.0 * lim:
            return "time limit of %g min" % (lim,)
        return None

    def _stop_reason(self):
        reason = self._time_or_signal()
        if reason is not None:
            return reason
        if self.ledger.allowance() <= 0:
            return "cap of rule 3"
        if self.cfg["stop_after"] is not None and self.started_this_call >= int(self.cfg["stop_after"]):
            return "debug stop after %d evaluations" % (int(self.cfg["stop_after"]),)
        return None

    def _inflight_size(self, basis, fam):
        pb = self._inflight
        return len(pb.sets) if (pb is not None and pb.basis == basis and pb.fam == fam) else 0

    def _submit(self, basis, fam, sets, metas=None, chains=None, step=None):
        """Counts every chunk in the ledger BEFORE its screen (write-ahead), launches the screen and finishes the
        chunk launched before it (one chunk in flight: the card computes while the processor finishes the previous
        chunk).  A stop due is raised before counting, after the chunk in flight is finished and stored."""
        metas = metas if metas is not None else [None] * len(sets)
        i = 0
        while i < len(sets):
            reason = self._stop_reason()
            if reason is not None:
                self._drain()
                raise Stop(reason)
            k = min(self.batch, len(sets) - i, self.ledger.allowance())
            if self.cfg["stop_after"] is not None:
                k = min(k, int(self.cfg["stop_after"]) - self.started_this_call)
            chunk = sets[i:i + k]
            self.ledger.start(len(chunk))                     # written to disk before the evaluation
            self.started_this_call += len(chunk)
            st = self.states[basis]
            dets, obs = dets_obs4(st, chunk, int(self.cfg["max_size"]))
            x = encode.encode(dets, st.d, st.T, basis)
            t0 = time.time()
            handle = self.screen.launch(x)
            self.timing["screen_launch"] += time.time() - t0
            pb = _Batch(basis=basis, fam=fam, sets=chunk, metas=metas[i:i + k],
                        chains=None if chains is None else chains[i:i + k], step=step, dets=dets, obs=obs, x=x,
                        handle=handle)
            self._drain()
            self._inflight = pb
            i += k

    def _drain(self):
        pb = self._inflight
        self._inflight = None
        if pb is None:
            return
        res = self._finish(pb)
        store = self.stores[pb.basis]
        lo = store.n
        store.add(pb.sets, res, pb.fam, metas=pb.metas, chains=pb.chains, step=pb.step)
        if self.declog is not None:
            self.declog.append(pb.basis, np.arange(lo, store.n), [digest64(pb.basis, s) for s in pb.sets],
                               res["dec_packed"])
        self.evaluated_this_call += len(pb.sets)
        now = time.time()
        if now - self.last_log > 60.0:
            self.last_log = now
            log("family %s basis %s: %d evaluated in this family; %d stored in all; ledger %d; re-evaluated %d in this "
                "run; screen %.0f s, double precision %.0f s, matching %.0f s"
                % (pb.fam, pb.basis, store.count[pb.fam], sum(self.stores[b].n for b in self.bases), self.ledger.started,
                   int(self.passes.counts().get("reevaluation_f64", 0)), self.timing["screen_wait"],
                   self.timing["f64"], self.timing["matching"]))
        self.maybe_checkpoint()

    def _finish(self, pb):
        """PLAN_SESION_4.md section 2 on one chunk: the screen's decisions and matching; the double-precision
        re-evaluation of every screen hit, every candidate with a screen decision inside the margin and the 1 %
        sample; the limits (ScreenDisagreement); the record from double precision where re-evaluated."""
        cfg = self.cfg
        st = self.states[pb.basis]
        d, T, basis = st.d, st.T, pb.basis
        N = len(pb.sets)
        nvox = st.nvox
        dm = st.decmask.reshape(-1)
        margin = float(cfg["margin"])
        t0 = time.time()
        l32 = pb.handle.result()
        self.timing["screen_wait"] += time.time() - t0
        t0 = time.time()
        flat32 = np.asarray(l32).reshape(N, nvox)
        # review round 2, R1-R1-M2: a screen logit that is not finite stops the session before anything of the batch
        # is used (NaN >= 0 and |NaN| <= margin are both False: it would pass every test below as 'no correction')
        finite_rows = np.isfinite(flat32).all(axis=1)
        if not finite_rows.all():
            self._screen_stopped = True
            raise ScreenDisagreement(SCREEN_STOP, self._nonfinite_details(pb, flat32, ~finite_rows))
        dec_s = (flat32 >= 0).astype(np.uint8)                       # pipeline.threshold: logit >= 0, inclusive
        pre_s, res_s = pipeline.postprocess(pb.dets, dec_s.reshape(N, 4, T, d, d), d, T, basis)
        absd = np.abs(flat32[:, dm].astype(np.float64))              # compared with the margin in double precision
        scr_margin = absd.min(axis=1)
        inm = (absd <= margin).any(axis=1)
        self.timing["postprocess"] += time.time() - t0
        t0 = time.time()
        n_p = len(st.ps)
        base = np.zeros((N, n_p), dtype=np.uint8)
        fin_s = np.zeros((N, n_p), dtype=np.uint8)
        for j, p in enumerate(st.ps):
            base[:, j] = pipeline.pm_decode(st.matchers[p], pb.dets)
            fin_s[:, j] = pre_s ^ pipeline.pm_decode(st.matchers[p], res_s)
        self.timing["matching"] += time.time() - t0
        o = pb.obs.reshape(-1, 1)
        hit_s = ((fin_s != o) & (base == o)).any(axis=1)
        samp = np.array([in_sample(basis, s, cfg["sample_denominator"]) for s in pb.sets], dtype=bool)
        R = np.flatnonzero(hit_s | inm | samp)
        final = flat32.astype(np.float64)
        dec, pre, res, fin = dec_s, pre_s, res_s, fin_s.copy()
        delta_near = np.full(N, np.nan)
        delta_all = np.full(N, np.nan)
        flips_inside = np.full(N, -1, dtype=np.int32)
        if len(R):
            t0 = time.time()
            l64 = model.forward_batched(self.net, pb.x[R], mode="f64")
            self.timing["f64"] += time.time() - t0
            self.passes.add("reevaluation_f64", len(R))
            cmp = screen_torch.compare_logits(flat32[R], l64, dm, margin, float(cfg["near_threshold"]))
            bad = screen_torch.violations(cmp, float(cfg["delta_near_limit"]), float(cfg["delta_all_limit"]))
            delta_near[R] = cmp["delta_near"]
            delta_all[R] = cmp["delta_all"]
            flips_inside[R] = cmp["flips_inside"]
            if bad.any():
                self._screen_stopped = True
                raise ScreenDisagreement(SCREEN_STOP, self._disagreement(pb, R, bad, cmp, flat32, l64))
            t0 = time.time()
            flat64 = l64.reshape(len(R), nvox)
            final[R] = flat64
            dec64 = (flat64 >= 0).astype(np.uint8)
            pre64, res64 = pipeline.postprocess(pb.dets[R], dec64.reshape(len(R), 4, T, d, d), d, T, basis)
            dec, pre, res = dec_s.copy(), pre_s.copy(), res_s.copy()
            dec[R], pre[R], res[R] = dec64, pre64, res64
            self.timing["postprocess"] += time.time() - t0
            t0 = time.time()
            for j, p in enumerate(st.ps):
                fin[R, j] = pre64 ^ pipeline.pm_decode(st.matchers[p], res64)
            self.timing["matching"] += time.time() - t0
        t0 = time.time()
        fd = final[:, dm]
        dec_packed = pack_bits(dec)
        n_off, sym_w, res_w, score = sm.score_parts(st, pb.dets, dec_packed, res)
        flags = np.zeros(N, dtype=np.uint8)
        flags[R] |= FLAG_REEVALUATED
        flags[hit_s] |= FLAG_SCREEN_HIT
        flags[inm] |= FLAG_SCREEN_IN_MARGIN
        flags[samp] |= FLAG_SAMPLE
        out = {"sym_w": sym_w, "obs": pb.obs, "n_dec_on": dec[:, dm].sum(axis=1), "n_off": n_off, "res_w": res_w,
               "pre_L": pre, "margin": np.abs(fd).min(axis=1), "max_dec": fd.max(axis=1), "score": score, "base": base,
               "fin": fin, "screen_fin": fin_s, "screen_margin": scr_margin, "flags": flags, "delta_near": delta_near,
               "delta_all": delta_all, "flips_inside": flips_inside, "dec_packed": dec_packed}
        self.timing["record"] += time.time() - t0
        return out

    def _disagreement(self, pb, R, bad, cmp, flat32, l64):
        st = self.states[pb.basis]
        rows = []
        for i in np.flatnonzero(bad)[:20]:
            r = int(R[i])
            rows.append({"basis": pb.basis, "family": pb.fam, "members": list(pb.sets[r]),
                         "delta_near": float(cmp["delta_near"][i]), "delta_all": float(cmp["delta_all"][i]),
                         "flips_outside_the_margin": int(cmp["flips_outside"][i]),
                         "flips_inside_the_margin": int(cmp["flips_inside"][i]),
                         "first_differences": screen_torch.first_differences(
                             flat32[r], l64[i], st.decmask.reshape(-1), float(self.cfg["margin"]), (4, st.T, st.d, st.d))})
        return {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "basis": pb.basis, "family": pb.fam,
                "violating_candidates": int(bad.sum()), "candidates": rows,
                "limits": {"delta_near": float(self.cfg["delta_near_limit"]), "delta_all": float(self.cfg["delta_all_limit"]),
                           "margin": float(self.cfg["margin"]), "near": float(self.cfg["near_threshold"])},
                "screen": self.screen.info(), "utc": _now()}

    def _nonfinite_details(self, pb, flat32, bad):
        """The details of a batch whose screen logits are not all finite (review round 2, R1-R1-M2)."""
        st = self.states[pb.basis]
        dm = st.decmask.reshape(-1)
        shape = (4, st.T, st.d, st.d)
        rows = []
        for r in np.flatnonzero(bad)[:20]:
            r = int(r)
            nf = ~np.isfinite(flat32[r])
            rows.append({"basis": pb.basis, "family": pb.fam, "members": list(pb.sets[r]),
                         "non_finite_voxels": int(nf.sum()), "non_finite_decisions": int((nf & dm).sum()),
                         "first_voxels": [{"voxel": [int(v) for v in np.unravel_index(int(f), shape)],
                                           "decision": bool(dm[f]), "l32": repr(float(flat32[r, f]))}
                                          for f in np.flatnonzero(nf)[:10]]})
        return {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "basis": pb.basis, "family": pb.fam,
                "what": ("screen logits that are not finite (NaN or +-inf): my copy in double precision is always finite, "
                         "so they disagree with it; nothing of this batch was used (it was counted in the ledger)"),
                "violating_candidates": int(bad.sum()), "candidates": rows,
                "limits": {"delta_near": float(self.cfg["delta_near_limit"]), "delta_all": float(self.cfg["delta_all_limit"]),
                           "margin": float(self.cfg["margin"]), "near": float(self.cfg["near_threshold"])},
                "screen": self.screen.info(), "utc": _now()}

    # ---- a stream of candidates that does not depend on results (S, T, D, A) ------------------------
    def budget_of(self, fam, basis):
        if fam == "B":
            return int(self.b_budget[basis])
        return int(self.cfg["budgets"][fam][basis])

    def run_stream(self, basis, fam, stream, stats):
        store = self.stores[basis]
        budget = self.budget_of(fam, basis)
        pending, pmeta = [], []
        seen = set()
        it = iter(stream)
        while True:
            if store.count[fam] + self._inflight_size(basis, fam) + len(pending) >= budget:
                end = "budget used"
                break
            item = next(it, None)
            if item is None:
                end = "candidates exhausted"
                break
            cand, meta = item
            if cand in seen:
                stats["duplicates_skipped"] += 1
                continue
            seen.add(cand)
            row = store.index.get(cand)
            if row is not None:
                if FAM_NAME[int(store.family[row])] != fam:
                    stats["duplicates_skipped"] += 1
                # else: evaluated by this family before an interruption (a resumed run replays it)
                continue
            pending.append(cand)
            pmeta.append(meta)
            if len(pending) >= self.batch:
                self._submit(basis, fam, pending, pmeta)
                pending, pmeta = [], []
        if pending:
            self._submit(basis, fam, pending, pmeta)
        self._drain()
        return end

    # ---- the families --------------------------------------------------------------------------------
    def family_s(self, basis):
        st = self.states[basis]
        stats = {"mechanisms": int(st.n_mech), "duplicates_skipped": 0}
        self.fstate["S"][basis]["stats"] = stats

        def stream():
            for m in range(st.n_mech):
                yield (m,), None

        return self.run_stream(basis, "S", stream(), stats), stats

    def family_t(self, basis):
        cases = self.world.cases.get(basis) or []
        res = self.world.t_results.get(basis) or []
        stats = {"cases": len(cases), "images_possible": sum(1 for r in res if r["possible"]),
                 "not_possible_by_reason": dict(collections.Counter(r["reason_class"] for r in res if not r["possible"])),
                 "duplicates_skipped": 0}
        self.fstate["T"][basis]["stats"] = stats

        def stream():
            for ci, r in enumerate(res):
                if r["possible"]:
                    a, b, _pos = self.world.t_shift(basis, ci)
                    yield canonical(r["members"]), (ci, a, b, 0)

        return self.run_stream(basis, "T", stream(), stats), stats

    def family_d(self, basis):
        cases = self.world.cases.get(basis) or []
        placer = self.world.placers.get(basis)
        stats = {"cases": len(cases), "cases_reached": 0, "cases_completed": 0, "cases_not_reached": len(cases),
                 "placements_in_the_domains_reached": 0, "placements_looked_at": 0, "placements_possible": 0,
                 "not_possible_by_reason": {}, "t_placements_skipped": 0, "duplicates_skipped": 0,
                 "generation_seconds": 0.0, "order": "cases in session 2's evaluation order; for one case increasing "
                                                     "|a - a_T| + |b - b_T| + |dt|, ties by (dt, a, b)"}
        self.fstate["D"][basis]["stats"] = stats
        if placer is None or not cases:
            return "candidates exhausted", stats
        reasons = stats["not_possible_by_reason"]

        def stream():
            for ci, case in enumerate(cases):
                t0 = time.time()
                stats["cases_reached"] = ci + 1
                a_t, b_t, t_pos = self.world.t_shift(basis, ci)
                centre = (a_t, b_t) if t_pos else (0, 0)
                faults = placer.faults(case["members"])
                dom = placer.domain(faults, centre)
                stats["placements_in_the_domains_reached"] += len(dom)
                stats["generation_seconds"] += time.time() - t0
                for (a, b, dt) in dom:
                    if t_pos and (a, b, dt) == (a_t, b_t, 0):
                        stats["t_placements_skipped"] += 1         # family T's own image (a duplicate of T)
                        continue
                    t0 = time.time()
                    p = placer.place(faults, a, b, dt)
                    stats["generation_seconds"] += time.time() - t0
                    stats["placements_looked_at"] += 1
                    if not p["possible"]:
                        reasons[p["reason"]] = reasons.get(p["reason"], 0) + 1
                        continue
                    stats["placements_possible"] += 1
                    yield p["members"], (ci, a, b, dt)
                stats["cases_completed"] = ci + 1

        try:
            end = self.run_stream(basis, "D", stream(), stats)
        finally:
            stats["cases_not_reached"] = len(cases) - stats["cases_reached"]
        return end, stats

    def find_paths(self, basis):
        """Family A's paths of one basis (cached in <tag>_<basis>_paths.json with a fingerprint of the code, the
        circuit and the parameters, so that a resume does not repeat the 20,000 runs)."""
        if basis in self.paths:
            return self.paths[basis]
        cfg = self.cfg
        st = self.states[basis]
        seed = seed_of(cfg, "A", basis)
        g = sm.matcher_graph(st.matchers[st.ref_p], st.ndet)
        params = {"seed": seed, "max_paths": int(cfg["a_max_paths"]), "max_runs": int(cfg["a_max_runs"]),
                  "perturbation": float(cfg["a_perturbation"]), "rel_tol": float(cfg["a_rel_tol"]), "graph_p": st.ref_p}
        fp = sha256_text(json.dumps({"code": self.code_fp, "circuit": st.circuit_sha256[pk(st.ref_p)], "params": params,
                                     "n_edges": len(g["keys"])}, sort_keys=True))
        path = os.path.join(self.out, "%s_%s_paths.json" % (self.tag, basis))
        res = None
        if os.path.isfile(path) and not cfg["restart"]:
            try:
                old = read_json(path)
                if old.get("fingerprint") == fp:
                    res = old
                    log("basis %s: family A paths read from %s" % (basis, path))
            except Exception:
                res = None
        if res is None:
            log("basis %s: family A: %d edges in the matcher's graph at p=%g; exact Dijkstra, then %d randomised runs"
                % (basis, len(g["keys"]), st.ref_p, params["max_runs"]))
            graph = sm.DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
            try:
                fm = find_near_min_paths(graph, g["w"], seed, params["max_paths"], params["max_runs"],
                                         params["perturbation"], params["rel_tol"],
                                         progress=lambda t: log("basis %s: %s" % (basis, t)))
            except AssertionError as exc:
                # a Dijkstra that is not exact (EXACTNESS), or no path at all: a defect of a check (exit 5), not a
                # program error (review round 2, R1-R1-m1)
                raise Defect("basis %s: family A's path finder: %s" % (basis, str(exc)[:2000]))
            kept, dropped_none, dropped_rep = [], 0, 0
            for w, order_found, walk in fm["kept"]:
                km, cnt = sm.map_paths_to_mechanisms([walk], g["keys"], st.key_to_mechs, st.probs[st.ref_p])
                if km:
                    mechs = [int(m) for m in km[0]]
                    dd, oo = circuit.symptom_xor(st.ref, mechs)
                    if dd.any() or int(oo[0]) != 1:
                        raise Defect("basis %s: a kept path %r is not a logical operator" % (basis, mechs))
                    kept.append({"weight": w, "order_found": order_found, "edges": walk, "mechanisms": mechs})
                else:
                    dropped_none += cnt["dropped_no_mechanism"]
                    dropped_rep += cnt["dropped_repeated_edge_or_mechanism"]
            rel = float(cfg["a_rel_tol"])
            at_min = lambda w: abs(w - fm["w_min"]) <= rel * abs(fm["w_min"])
            res = {"fingerprint": fp, "params": params, "n_edges": len(g["keys"]), "w_min": fm["w_min"],
                   "exact_path_edges": fm["exact_path_edges"], "path_1_is_the_exact_path": fm["path_1_is_the_exact_path"],
                   "runs": fm["runs"], "runs_repeating_a_path": fm["runs_repeating_a_path"],
                   "distinct_paths_found": fm["distinct_paths_found"],
                   "distinct_paths_found_at_w_min": fm["distinct_paths_at_w_min"],
                   "paths_taken": len(fm["kept"]), "taken_at_w_min": fm["kept_at_w_min"],
                   "taken_above_w_min": fm["kept_above_w_min"], "largest_weight_taken": fm["largest_weight_kept"],
                   "kept_paths": len(kept), "kept_at_w_min": sum(1 for k in kept if at_min(k["weight"])),
                   "kept_above_w_min": sum(1 for k in kept if not at_min(k["weight"])),
                   "paths_dropped_no_mechanism": dropped_none, "paths_dropped_repeated_edge": dropped_rep,
                   "kept_path_lengths": dict((str(L), sum(1 for k in kept if len(k["mechanisms"]) == L))
                                             for L in sorted(set(len(k["mechanisms"]) for k in kept))),
                   "seconds": fm["seconds"], "kept": kept}
            write_json(path, res)
            log("basis %s: family A: W_min %.6f (%d edges); %d runs, %d distinct paths; %d taken (%d at W_min), %d kept, "
                "%d + %d dropped (%.0f s)" % (basis, res["w_min"], res["exact_path_edges"], res["runs"],
                                              res["distinct_paths_found"], res["paths_taken"], res["taken_at_w_min"],
                                              res["kept_paths"], dropped_none, dropped_rep, res["seconds"]))
        self.paths[basis] = res
        return res

    def family_a(self, basis):
        res = self.find_paths(basis)
        stats = {"duplicates_skipped": 0, "paths_reached": 0, "largest_weight_used": None,
                 "kept_paths_available": len(res["kept"])}
        for k in self.cfg["a_sizes"]:
            stats["subsets_enumerated_size_%d" % (int(k),)] = 0
        self.fstate["A"][basis]["stats"] = stats
        paths = [(float(k["weight"]), [int(m) for m in k["mechanisms"]]) for k in res["kept"]]
        end = self.run_stream(basis, "A", family_a_stream4(paths, [int(k) for k in self.cfg["a_sizes"]], stats), stats)
        return end, stats

    def _b_budget(self, basis):
        """Family B's budget: the plan's, plus what T, D and A of the same basis did not use (plan section 1)."""
        moved = {}
        for f in ("T", "D", "A"):
            fs = self.fstate[f][basis]
            if not fs.get("done"):
                raise AssertionError("family B starts before family %s of basis %s ended" % (f, basis))
            moved[f] = max(0, int(self.cfg["budgets"][f][basis]) - int(self.stores[basis].count[f]))
        total = int(self.cfg["budgets"]["B"][basis]) + sum(moved.values())
        self.b_budget[basis] = total
        return total, moved

    def family_b(self, basis):
        cfg = self.cfg
        st = self.states[basis]
        store = self.stores[basis]
        budget, moved = self._b_budget(basis)
        seed = seed_of(cfg, "B", basis)
        stats = {"budget": budget, "budget_of_the_plan": int(cfg["budgets"]["B"][basis]), "budget_moved_in": moved,
                 "seeds": 0, "max_steps": int(cfg["b_max_steps"]), "steps_completed": 0, "proposals": 0,
                 "no_move_drawn": 0, "duplicates_skipped": 0, "kept_moves": 0,
                 "moves_proposed": {"replace": 0, "add": 0, "remove": 0},
                 "chain_generator": "numpy default_rng([%d, chain index])" % (seed,)}
        self.fstate["B"][basis]["stats"] = stats
        n = store.n
        rows = np.flatnonzero(np.isin(store.family[:n], [FAM_CODE[f] for f in ("S", "T", "D", "A")]))
        if len(rows) == 0:
            return "no seed (families S, T, D and A evaluated nothing)", stats
        if budget <= 0 or int(cfg["b_seeds"]) <= 0:
            return "budget used", stats
        # the highest s; ties by the smaller decision margin (double precision when re-evaluated, the screen
        # otherwise: the stored margin), then evaluation order
        order = np.lexsort((rows, store.margin[rows], -store.score[rows]))
        seed_rows = rows[order[:int(cfg["b_seeds"])]]
        nc = len(seed_rows)
        stats["seeds"] = nc
        stats["seed_scores"] = {"max": int(store.score[seed_rows].max()), "min": int(store.score[seed_rows].min())}
        F = [store.key(int(r)) for r in seed_rows]
        S = [int(store.score[int(r)]) for r in seed_rows]
        rngs = [np.random.default_rng([seed, k]) for k in range(nc)]
        end = "steps done"
        for step in range(int(cfg["b_max_steps"])):
            if store.count["B"] >= budget:
                end = "budget used"
                break
            props = []
            for k in range(nc):
                G, mv = propose_mutation4(rngs[k], F[k], st.neighbors, int(cfg["min_size"]), int(cfg["max_size"]),
                                          int(cfg["b_max_tries"]))
                props.append(G)
                stats["proposals"] += 1
                if G is None:
                    stats["no_move_drawn"] += 1
                else:
                    stats["moves_proposed"][mv] += 1
            new, new_chain, nk = [], [], set()
            for k, G in enumerate(props):
                if G is None:
                    continue
                row = store.index.get(G)
                if row is not None:
                    if not (int(store.family[row]) == FAM_CODE["B"] and int(store.b_chain[row]) == k
                            and int(store.b_step[row]) == step):
                        stats["duplicates_skipped"] += 1
                    # else: this very proposal was evaluated before an interruption (replay)
                    continue
                if G in nk:
                    stats["duplicates_skipped"] += 1
                    continue
                nk.add(G)
                new.append(G)
                new_chain.append(k)
            allow = budget - store.count["B"]
            truncated = len(new) > allow
            if truncated:
                new, new_chain = new[:allow], new_chain[:allow]
            if new:
                self._submit(basis, "B", new, None, chains=new_chain, step=step)
                self._drain()
            if truncated:
                stats["truncated_at_step"] = step
                end = "budget used"
                break
            for k, G in enumerate(props):
                if G is None:
                    continue
                s_new = int(store.score[store.index[G]])
                if s_new >= S[k]:
                    F[k], S[k] = G, s_new
                    stats["kept_moves"] += 1
            stats["steps_completed"] = step + 1
        stats["final_scores"] = {"max": int(max(S)), "min": int(min(S)), "mean": float(np.mean(S))}
        return end, stats

    def run(self):
        """The families in the plan's order (basis X then Z inside each).  Returns the reason of an early end, or
        None.  ScreenDisagreement propagates (the caller writes the checkpoint and stops with exit code 15); so do
        Defect (exit 5) and any other exception (exit 1), which the caller also records.
        Family A's paths of every basis whose family A is not done are built FIRST, before family S: they depend on
        nothing evaluated (the matcher's graph and a fixed seed; the evaluation order of the candidates is
        unchanged), and their 20,000 Dijkstra runs per basis cannot be interrupted, so their time is spent at the
        start and never runs past the search's time limit.  A signal or the time limit is also checked before each
        family starts (review round 2, R1-R1-m3)."""
        for basis in self.bases:
            if self.fstate["A"][basis].get("done") or int(self.cfg["budgets"]["A"][basis]) <= 0:
                continue
            reason = self._time_or_signal()
            if reason is not None:
                log("family A's paths, basis %s: not built: %s" % (basis, reason))
                return reason
            t0 = time.time()
            self.find_paths(basis)
            self.timing["family_a_paths"] += time.time() - t0
        for fam in FAMILIES:
            for basis in self.bases:
                fs = self.fstate[fam][basis]
                if fs.get("done"):
                    log("family %s basis %s: already done (%s; %d evaluated)"
                        % (fam, basis, fs.get("end"), self.stores[basis].count[fam]))
                    continue
                reason = self._time_or_signal()
                if reason is not None:
                    log("family %s basis %s: not started: %s" % (fam, basis, reason))
                    fs["end"] = "stopped: " + str(reason)                 # "done" stays False: a resume runs it
                    return reason
                log("family %s basis %s: start (%d already evaluated)" % (fam, basis, self.stores[basis].count[fam]))
                try:
                    end, stats = getattr(self, "family_" + fam.lower())(basis)
                    self._drain()
                except Stop as exc:
                    log("family %s basis %s: stopped: %s" % (fam, basis, exc.reason))
                    fs["end"] = "stopped: " + str(exc.reason)       # "done" stays False: a resume runs it again
                    return exc.reason
                fs.update({"done": True, "end": end, "stats": stats})
                log("family %s basis %s: %s; %d evaluated" % (fam, basis, end, self.stores[basis].count[fam]))
                self.save_checkpoint()
        return None

    # ---- after the search: hits and the checks of the plan --------------------------------------------
    def flags_of(self, basis):
        s = self.stores[basis]
        return sm.classify(s.obs[:s.n], s.base[:s.n], s.fin[:s.n])

    def hit_rows(self, basis):
        return np.flatnonzero(self.flags_of(basis)["hit"])

    def verify_two_paths(self, basis):
        """Two independent paths (DEM XOR against fault injection, circuit.verify_two_paths) on 200 evaluated
        candidates drawn with numpy default_rng(seed offset 40/41) and on every hit (at most 2,000, as session 2)."""
        cfg = self.cfg
        st = self.states[basis]
        store = self.stores[basis]
        n = store.n
        if n == 0 or int(cfg["two_path_sample"]) <= 0:
            return {"checked": 0}
        seed = seed_of(cfg, "TWO_PATH", basis)
        k = min(int(cfg["two_path_sample"]), n)
        sample = set(int(r) for r in np.random.default_rng(seed).choice(n, size=k, replace=False))
        hits = [int(r) for r in self.hit_rows(basis)[:int(cfg["two_path_max_hits"])]]
        rows = sorted(sample | set(hits))
        t0 = time.time()
        try:
            checked = circuit.verify_two_paths(st.circuits[st.ref_p], st.ref, [list(store.key(r)) for r in rows],
                                               injector=st.injector())
        except AssertionError as exc:
            raise Defect("basis %s: TWO-PATH CHECK FAILED: %s" % (basis, str(exc)[:2000]))
        return {"passed": True, "checked": int(checked), "sample": k, "hits_checked": len(hits),
                "seconds": time.time() - t0, "seed": seed,
                "how": "%d drawn with numpy default_rng(%d) + every hit (at most %d)" % (k, seed, int(cfg["two_path_max_hits"]))}

    def verify_family_d(self, basis):
        """Family D's fault-injection check: a seeded sample of 1,000 evaluated placements (numpy default_rng, seed
        offset 30/31) and every hit of family D are placed again and their image faults injected together into the
        noiseless d = 13 circuit; the detection events and the observable flip must be the XOR of the image
        mechanisms' (two paths, as transfer.py).  A failure is a defect."""
        cfg = self.cfg
        store = self.stores[basis]
        n = store.n
        rows_d = np.flatnonzero(store.family[:n] == FAM_CODE["D"])
        if len(rows_d) == 0:
            return {"checked": 0}
        placer = self.world.placers[basis]
        frame = self.world.frames[basis]
        st = self.states[basis]
        seed = seed_of(cfg, "D_CHECK", basis)
        k = min(int(cfg["d_check_sample"]), len(rows_d))
        sample = set(int(r) for r in rows_d[np.random.default_rng(seed).choice(len(rows_d), size=k, replace=False)])
        hits = set(int(r) for r in np.intersect1d(rows_d, self.hit_rows(basis)))
        rows = sorted(sample | hits)
        cases = self.world.cases[basis]
        t0 = time.time()
        for r in rows:
            case = cases[int(store.case_idx[r])]
            check_placement(placer, frame, st, case, store.place_a[r], store.place_b[r], store.place_dt[r],
                            store.key(r), "record %d" % (r,))
        return {"passed": True, "checked": len(rows), "sample": k, "hits_checked": len(hits), "seed": seed,
                "seconds": time.time() - t0}


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    raise TypeError("not JSON serialisable: %r" % (type(o),))


# ----------------------------------------------------------------------------
# my copy on any sets (rule 4 on the hits), passes counted apart
# ----------------------------------------------------------------------------

def my_copy_f64(net, st, sets, passes=None, category="rule4_reevaluation"):
    """My copy in double precision and PyMatching at every p of st on sets of 1..6 mechanisms, in the layout of
    s3_common.my_copy (dets, obs, x, logits, dec, pre_L, residual, margin, n_dec_on, per_p {base, fin, hit,
    pipeline_wrong, pymatching_alone_wrong}), for s3_common.r43 / r44 on the hits.  NOT counted in the ledger
    (PLAN_SESION_4.md section 1): the passes go to passes (a PassCounter) under category."""
    dets, obs = dets_obs4(st, [tuple(s) for s in sets], max(MAX_SIZE, max(len(s) for s in sets)))
    if passes is not None:
        passes.add(category, len(sets))
    o = pipeline.run_network(net, dets, st.d, st.T, st.basis, mode="f64", keep_logits=len(sets))
    lg = o["logits"]
    out = {"dets": dets, "obs": obs, "x": encode.encode(dets, st.d, st.T, st.basis), "logits": lg,
           "dec": pipeline.threshold(lg), "pre_L": o["pre_L"], "residual": o["residual"], "margin": o["margin_dec"],
           "n_dec_on": o["n_dec_on"], "per_p": {}}
    for p in st.ps:
        base = pipeline.pm_decode(st.matchers[p], dets)
        fin = (o["pre_L"] ^ pipeline.pm_decode(st.matchers[p], o["residual"])).astype(np.uint8)
        out["per_p"][pk(p)] = {"base": base, "fin": fin, "hit": (fin != obs) & (base == obs),
                               "pipeline_wrong": fin != obs, "pymatching_alone_wrong": base != obs}
    return out


# ----------------------------------------------------------------------------
# stop rule 2 and the port check of step 01
# ----------------------------------------------------------------------------

def zero_syndrome4(net, screen, d, T, basis):
    """Stop rule 2 at the start (PLAN_SESION_4.md section 2): the zero syndrome through my copy in double
    precision and through the port (one forward pass each; counted apart by the caller).  'fires' when either
    proposes a decision equal to 1; 'port_non_finite' counts the port's logits that are not finite (a disagreement
    of the port, exit 15, never a pass of rule 2: review round 2, R1-R1-M2)."""
    mine = scan_weight1.zero_syndrome_check(net, int(d), int(T), basis, None, "fused")["f64"]
    port = screen_torch.port_zero_syndrome(screen, int(d), int(T), basis)
    return {"my_copy_f64": mine, "port": port, "port_non_finite": int(port.get("non_finite", 0) or 0),
            "fires": bool(int(mine["n_decisions_on"]) > 0 or int(port["n_decisions_on"]) > 0)}


def port_check_inputs(st, seed, shots=PORT_CHECK_SHOTS, n_sets=PORT_CHECK_SETS, max_size=MAX_SIZE):
    """Step 01's inputs of one basis (PLAN_SESION_4.md section 2): 250 shots sampled from the circuit at p = 0.006,
    250 at p = 0.003 (Stim's detector sampler, seeds 10 seed + 1 and 10 seed + 2), 499 symptoms of 1 to 6 random
    mechanisms (numpy default_rng(seed): the size uniform in 1..6, then the members without repetition) and the zero
    syndrome.  Returns (dets (N, ndet) uint8, kinds [str])."""
    rng = np.random.default_rng(int(seed))
    parts, kinds = [], []
    for j, p in enumerate((0.006, 0.003)):
        if p not in st.circuits:
            raise ValueError("the state has no circuit at p=%g" % (p,))
        dd, _oo = st.circuits[p].compile_detector_sampler(seed=10 * int(seed) + j + 1).sample(
            int(shots), separate_observables=True)
        parts.append(np.asarray(dd, dtype=np.uint8))
        kinds += ["shot p=%g" % (p,)] * int(shots)
    sets = []
    for _ in range(int(n_sets)):
        k = min(int(rng.integers(1, int(max_size) + 1)), st.n_mech)
        sets.append(tuple(sorted(int(v) for v in rng.choice(st.n_mech, size=k, replace=False))))
    dd, _oo = dets_obs4(st, sets, max_size)
    parts.append(dd)
    kinds += ["set of %d" % (len(s),) for s in sets]
    parts.append(np.zeros((1, st.ndet), dtype=np.uint8))
    kinds.append("zero syndrome")
    return np.concatenate(parts, axis=0), kinds


def port_check(net, screen, states=None, cfg=None, out_path=None, passes=None):
    """Step 01's comparison of the port with my copy (PLAN_SESION_4.md section 2): 1,000 inputs per basis
    (port_check_inputs), the same limits as the search (Delta_near <= 1e-3, Delta_all <= 0.01, no decision that
    differs while its screen logit is outside the margin).  Returns the report (report['passed']); writes it to
    out_path when given.  On failure the session stops before the search (the driver's exit code 15).
    A screen logit that is not finite, in any voxel of any input, fails the check too ('non_finite_screen_logits';
    review round 2, R1-R1-M2).  The port's passes are counted apart as well ('port_check_screen')."""
    cfg = cfg or make_config(out="unused")
    if states is None:
        states = dict((b, build_state(cfg["d"], cfg["T"], b, cfg["ps"], cfg["ref_p"])) for b in cfg["bases"])
    margin = float(cfg["margin"])
    report = {"plan": "PLAN_SESION_4.md section 2, step 01", "passed": True, "margin": margin,
              "limits": {"delta_near": float(cfg["delta_near_limit"]), "delta_all": float(cfg["delta_all_limit"]),
                         "near": float(cfg["near_threshold"])}, "screen": screen.info(), "bases": {}, "started_utc": _now()}
    for basis, st in sorted(states.items()):
        t0 = time.time()
        seed = int(cfg["seed_base"]) + PORT_CHECK_SEED_OFFSETS[basis]
        dets, kinds = port_check_inputs(st, seed, max_size=int(cfg["max_size"]))
        x = encode.encode(dets, st.d, st.T, basis)
        l32 = screen.logits(x)
        t1 = time.time()
        if passes is not None:
            passes.add("port_check_screen", len(dets))
        l64 = model.forward_batched(net, x, mode="f64")
        if passes is not None:
            passes.add("port_check_f64", len(dets))
        dm = st.decmask.reshape(-1)
        nonfinite = int((~np.isfinite(np.asarray(l32))).sum())
        cmp = screen_torch.compare_logits(l32, l64, dm, margin, float(cfg["near_threshold"]))
        bad = screen_torch.violations(cmp, float(cfg["delta_near_limit"]), float(cfg["delta_all_limit"]))
        by_kind = {}
        for kind_name in sorted(set(k.split(" of ")[0] if k.startswith("set") else k for k in kinds)):
            sel = np.array([(k.split(" of ")[0] if k.startswith("set") else k) == kind_name for k in kinds])
            by_kind[kind_name] = {"n": int(sel.sum()), "delta_near": screen_torch.delta_summary(cmp["delta_near"][sel]),
                                  "delta_all": screen_torch.delta_summary(cmp["delta_all"][sel])}
        b = {"inputs": int(len(dets)), "seed": seed, "delta_near": screen_torch.delta_summary(cmp["delta_near"]),
             "delta_all": screen_torch.delta_summary(cmp["delta_all"]),
             "decisions_differing_outside_the_margin": int(cmp["flips_outside"].sum()),
             "decisions_differing_inside_the_margin": int(cmp["flips_inside"].sum()),
             "inputs_with_a_screen_decision_inside_the_margin": int(cmp["in_margin32"].sum()),
             "non_finite_screen_logits": nonfinite,
             "inputs_violating_a_limit": int(bad.sum()), "by_kind": by_kind,
             "seconds_screen": t1 - t0, "seconds_my_copy": time.time() - t1,
             "violations": [{"input": int(i), "kind": kinds[int(i)], "delta_near": float(cmp["delta_near"][i]),
                             "delta_all": float(cmp["delta_all"][i]), "flips_outside": int(cmp["flips_outside"][i]),
                             "first_differences": screen_torch.first_differences(
                                 l32[int(i)], l64[int(i)], dm, margin, (4, st.T, st.d, st.d))}
                            for i in np.flatnonzero(bad)[:20]]}
        zero = len(kinds) - 1
        b["zero_syndrome_decisions_on"] = {"screen": int((l32.reshape(len(kinds), -1)[zero][dm] >= 0).sum()),
                                           "my_copy_f64": int((l64.reshape(len(kinds), -1)[zero][dm] >= 0).sum())}
        report["bases"][basis] = b
        if bad.any() or nonfinite > 0:
            report["passed"] = False
        log("port check basis %s: %d inputs; largest Delta_near %s, Delta_all %s; %d inputs violate a limit; %d screen "
            "logits not finite" % (basis, len(dets), b["delta_near"]["largest"], b["delta_all"]["largest"], int(bad.sum()),
                                   nonfinite))
    report["finished_utc"] = _now()
    report["statement"] = ("the screen's soundness rests on measured differences, not on a proof (PLAN_SESION_4.md "
                           "section 2)")
    if out_path:
        write_json(out_path, report)
    return report


# ----------------------------------------------------------------------------
# reports
# ----------------------------------------------------------------------------

def _per_family_counts(search, basis, fl, inside):
    store = search.stores[basis]
    n = store.n
    out = {}
    sizes = (store.members[:n] >= 0).sum(axis=1)
    for f in FAMILIES:
        m = store.family[:n] == FAM_CODE[f]
        ree = (store.flags[:n] & FLAG_REEVALUATED) > 0
        out[f] = {"evaluated": int(m.sum()), "hits": int((fl["hit"] & m).sum()), "both_fail": int((fl["both"] & m).sum()),
                  "inside_margin": int((inside & m).sum()),
                  "hits_by_size": dict((str(k), int(((sizes == k) & fl["hit"] & m).sum()))
                                       for k in range(1, store.max_size + 1)),
                  "by_size": dict((str(k), int(((sizes == k) & m).sum())) for k in range(1, store.max_size + 1)),
                  "reevaluated": int((ree & m).sum()),
                  "delta_near": screen_torch.delta_summary(store.delta_near[:n][m]),
                  "delta_all": screen_torch.delta_summary(store.delta_all[:n][m])}
    return out


def screen_report(search):
    """The screen's re-evaluation counts and the distribution of Delta_near and Delta_all (plan section 4)."""
    out = {"statement": "a candidate decided by the screen alone has every decision with |logit_32| > the margin; "
                        "that it is not a hit in double precision rests on the measured Delta (limits 1e-3 near the "
                        "threshold, 0.01 over all decisions, checked on every re-evaluated candidate), not on a proof "
                        "(PLAN_SESION_4.md section 2)", "screen": search.screen.info(), "bases": {}}
    tot = collections.Counter()
    dn, da = [], []
    for b in search.bases:
        s = search.stores[b]
        n = s.n
        fl = s.flags[:n]
        ree = (fl & FLAG_REEVALUATED) > 0
        sh = (fl & FLAG_SCREEN_HIT) > 0
        hit = search.flags_of(b)["hit"]
        r = {"evaluated": int(n), "reevaluated": int(ree.sum()), "screen_hit": int(sh.sum()),
             "screen_decision_inside_the_margin": int(((fl & FLAG_SCREEN_IN_MARGIN) > 0).sum()),
             "sample_1_percent": int(((fl & FLAG_SAMPLE) > 0).sum()),
             "screen_hits_not_hits_in_double_precision": int((sh & ~hit).sum()),
             "pipeline_outcome_differs_screen_vs_double (re-evaluated)": int(
                 ((s.screen_fin[:n] != s.fin[:n]).any(axis=1) & ree).sum()),
             "decisions_inside_the_margin_that_differ (information)": int(s.flips_inside[:n][ree].sum()) if ree.any() else 0,
             "delta_near": screen_torch.delta_summary(s.delta_near[:n]),
             "delta_all": screen_torch.delta_summary(s.delta_all[:n])}
        out["bases"][b] = r
        for k, v in r.items():
            if isinstance(v, int):
                tot[k] += v
        dn.append(s.delta_near[:n])
        da.append(s.delta_all[:n])
    out["total"] = dict(tot)
    out["delta_near"] = screen_torch.delta_summary(np.concatenate(dn) if dn else [])
    out["delta_all"] = screen_torch.delta_summary(np.concatenate(da) if da else [])
    return out


def hit_records(search):
    """{basis: [record of every hit, in evaluation order]} (members, family, case and placement, per p, margin,
    flags, Delta)."""
    out = {}
    for b in search.bases:
        s = search.stores[b]
        st = search.states[b]
        fl = search.flags_of(b)
        cases = search.world.cases.get(b) or []
        lst = []
        for r in np.flatnonzero(fl["hit"]):
            r = int(r)
            fam = FAM_NAME[int(s.family[r])]
            item = {"basis": b, "record": r, "family": fam, "members": list(s.key(r)), "n_faults": len(s.key(r)),
                    "symptom_weight": int(s.sym_w[r]), "obs": int(s.obs[r]), "residual_weight": int(s.res_w[r]),
                    "pre_L": int(s.pre_L[r]), "score_s": int(s.score[r]), "margin_f64": float(s.margin[r]),
                    "reevaluated": bool(s.flags[r] & FLAG_REEVALUATED), "delta_near": float(s.delta_near[r]),
                    "delta_all": float(s.delta_all[r]),
                    "per_p": dict((pk(p), {"pymatching_alone_correct": bool(fl["base_ok"][r, j]),
                                           "pipeline_f64_correct": bool(fl["ok"][r, j]), "HIT": bool(fl["hit_p"][r, j])})
                                  for j, p in enumerate(st.ps))}
            if fam in ("T", "D") and int(s.case_idx[r]) >= 0:
                item["case"] = cases[int(s.case_idx[r])]["id"]
                item["placement"] = {"a": int(s.place_a[r]), "b": int(s.place_b[r]), "dt": int(s.place_dt[r])}
            if fam == "B":
                item["b_chain"], item["b_step"] = int(s.b_chain[r]), int(s.b_step[r])
            lst.append(item)
        out[b] = lst
    return out


def write_hits_for_nvidia(search, hits):
    """The hits' syndromes for reference_dump.py --shots-file and confirm_hits.py (the format of session 2's
    <tag>_hits_for_nvidia files; plan section 3, R4.2): hit rows ONLY, at most 2,000 distinct hits per basis (the
    first in evaluation order; a truncation is recorded), repeated to at least 256 rows.  reference_dump.py must be
    called with the switch that drops its all-zero auxiliary row (programmer 2; the author's yes covers the hits
    only).  Returns the meta dict, or None without hits."""
    cfg = search.cfg
    bases = [b for b in search.bases if hits.get(b)]
    if not bases:
        return None
    take = dict((b, hits[b][:int(cfg["nvidia_max_hits"])]) for b in bases)
    n_rows = max([int(cfg["nvidia_min_rows"])] + [len(take[b]) for b in bases])
    arrays = {"bases": np.array(bases)}
    meta = {"bases": bases, "n_rows": n_rows, "model": "accurate", "distance": int(cfg["d"]), "rounds": int(cfg["T"]),
            "hits_per_basis": {}, "hits_sent_per_basis": {}, "truncated": {}, "rows": {},
            "note": "hit rows only (no zero syndrome, no calibration row); row r of a basis is distinct hit r mod k (k "
                    "distinct hits, in evaluation order); 'record' is the hit's record in the search"}
    for b in bases:
        st = search.states[b]
        recs = [h["record"] for h in take[b]]
        sets = [tuple(h["members"]) for h in take[b]]
        dets, obs = dets_obs4(st, sets, int(cfg["max_size"]))
        idx = np.arange(n_rows) % len(sets)
        arrays["dets_" + b] = np.ascontiguousarray(dets[idx])
        arrays["obs_" + b] = np.ascontiguousarray(obs[idx].reshape(-1, 1))
        arrays["row_record_" + b] = np.asarray(recs, dtype=np.int64)[idx]
        meta["hits_per_basis"][b] = len(hits[b])
        meta["hits_sent_per_basis"][b] = len(sets)
        meta["truncated"][b] = bool(len(hits[b]) > len(sets))
        meta["rows"][b] = [{"record": int(h["record"]), "members": list(h["members"]), "family": h["family"]}
                           for h in take[b]]
    path = os.path.join(search.out, "%s_hits_for_nvidia.npz" % (search.tag,))
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)
    meta["file"] = os.path.basename(path)
    meta["file_sha256"] = sha256_file(path)
    write_json(os.path.join(search.out, "%s_hits_for_nvidia.json" % (search.tag,)), meta)
    return dict((k, meta[k]) for k in ("file", "file_sha256", "bases", "n_rows", "hits_per_basis", "hits_sent_per_basis",
                                       "truncated"))


def write_flagged_csv(search, path):
    """The hits, the candidates on which both fail and those with a decision inside the margin (one row each)."""
    margin = float(search.cfg["margin"])
    with open(path, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        ps0 = search.states[search.bases[0]].ps
        head = ["basis", "record", "family", "members", "symptom_weight", "residual_weight", "n_decisions_on",
                "n_decisions_off_symptom", "score_s", "margin", "obs", "hit", "both_fail", "inside_margin", "reevaluated",
                "screen_hit", "sample", "delta_near", "delta_all"]
        for p in ps0:
            head += ["pm_alone_ok_p%g" % (p,), "pipeline_ok_p%g" % (p,)]
        w.writerow(head)
        for b in search.bases:
            s = search.stores[b]
            n = s.n
            fl = search.flags_of(b)
            inside = s.margin[:n] <= margin
            for r in np.flatnonzero(fl["hit"] | fl["both"] | inside):
                r = int(r)
                row = [b, r, FAM_NAME[int(s.family[r])], " ".join(str(m) for m in s.key(r)), int(s.sym_w[r]),
                       int(s.res_w[r]), int(s.n_dec_on[r]), int(s.n_off[r]), int(s.score[r]), "%.9g" % (float(s.margin[r]),),
                       int(s.obs[r]), int(fl["hit"][r]), int(fl["both"][r]), int(inside[r]),
                       int(bool(s.flags[r] & FLAG_REEVALUATED)), int(bool(s.flags[r] & FLAG_SCREEN_HIT)),
                       int(bool(s.flags[r] & FLAG_SAMPLE)), "%.6g" % (float(s.delta_near[r]),),
                       "%.6g" % (float(s.delta_all[r]),)]
                for j in range(len(ps0)):
                    row += [int(fl["base_ok"][r, j]), int(fl["ok"][r, j])]
                w.writerow(row)


def load_hits(out, tag=DEFAULT_TAG):
    """The hits written by run_search4: {basis: [records]} (for the rule-4 steps of the driver)."""
    return read_json(os.path.join(out, "%s_hits.json" % (tag,)))["hits"]


def write_text_summary(path, s):
    L = ["SESSION 4, THE ACCURATE MODEL'S SEARCH (PLAN_SESION_4.md sections 1-2) -- %s" % (s.get("tag"),)]
    L.append("exit code %s; finished: %s; stop reason: %s; cap of rule 3 reached: %s (a family stopped by its guard: "
             "%s); all families ended: %s" % (s.get("exit_code"), s.get("finished"), s.get("stop_reason"),
                                               s.get("cap_reached"), s.get("cap_cut"), s.get("all_families_ended")))
    L.append("numbers as the plan fixes them: %s%s" % (s.get("numbers_as_planned"), "" if s.get("numbers_as_planned") else
                                                       "  (differs in: %s)" % (", ".join(s.get("differences_from_plan") or []),)))
    L.append("weights SHA-256: %s; margin %s; start: %s" % (s.get("weights_sha256"), s.get("margin"), s.get("resume")))
    led = s.get("ledger") or {}
    L.append("rule 3: prior %s (session 3: %s; earlier runs of session 4: %s), started in this folder %s, allowance left %s"
             % (led.get("prior_evaluations"), (s.get("prior_info") or {}).get("session3_prior"),
                (s.get("prior_info") or {}).get("earlier_session4_evaluations"), led.get("evaluations_started"),
                led.get("allowance_left")))
    L.append("passes that are not candidates (counted apart): %s" % (json.dumps(s.get("passes_not_candidates"), sort_keys=True),))
    for b, z in sorted((s.get("zero_syndrome") or {}).items()):
        L.append("stop rule 2, basis %s: decisions equal to 1 on the zero syndrome: my copy %s, the port %s"
                 % (b, ((z or {}).get("my_copy_f64") or {}).get("n_decisions_on"), ((z or {}).get("port") or {}).get("n_decisions_on")))
    for f in FAMILIES:
        for b, fs in sorted(((s.get("families") or {}).get(f) or {}).items()):
            L.append("family %s basis %s: %s of budget %s evaluated (%s)" % (f, b, fs.get("evaluated"), fs.get("budget"),
                                                                             fs.get("end")))
    for b, r in sorted((s.get("bases") or {}).items()):
        L.append("basis %s: %s evaluated; HITS %s; both fail %s; inside the margin %s"
                 % (b, r.get("evaluated"), r.get("hits_any_p"), r.get("both_fail_any_p"), r.get("inside_margin")))
    sc = s.get("screen_report") or {}
    L.append("screen: re-evaluated %s (screen hits %s, inside the margin %s, 1 %% sample %s); Delta_near largest %s, "
             "Delta_all largest %s" % ((sc.get("total") or {}).get("reevaluated"), (sc.get("total") or {}).get("screen_hit"),
                                       (sc.get("total") or {}).get("screen_decision_inside_the_margin"),
                                       (sc.get("total") or {}).get("sample_1_percent"),
                                       (sc.get("delta_near") or {}).get("largest"), (sc.get("delta_all") or {}).get("largest")))
    L.append("HITS IN ALL: %s (each is only a candidate for a case: rule 4 asks for the demonstration)" % (s.get("hits_total"),))
    if s.get("error"):
        L.append("ERROR: %s" % (s["error"],))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return L


# ----------------------------------------------------------------------------
# the whole search step
# ----------------------------------------------------------------------------

def _fill_summary(search, summary, stop_reason):
    cfg = search.cfg
    cap_reached = (stop_reason == "cap of rule 3") or search.ledger.allowance() <= 0
    finished = stop_reason is None or cap_reached
    all_ended = all(search.fstate[f][b].get("done") for f in FAMILIES for b in search.bases)
    # review round 3 (R1-R1-r2-m1): 'cap_reached' says that the ledger is at the cap; 'cap_cut' says that the guard
    # of rule 3 stopped a family.  The plan's budgets add up to the allowance (499,952) and what T, D and A leave
    # goes to B, so in the expected course every family ends by its own budget exactly as the ledger reaches
    # 500,000: the cap is reached and no family was cut.
    cap_cut = (stop_reason == "cap of rule 3") or (cap_reached and not all_ended)
    summary.update({"finished": bool(finished), "stop_reason": stop_reason, "cap_reached": bool(cap_reached),
                    "cap_cut": bool(cap_cut), "all_families_ended": bool(all_ended), "families": {}, "bases": {},
                    "path_finder": {}})
    margin = float(cfg["margin"])
    for f in FAMILIES:
        summary["families"][f] = {}
        for b in search.bases:
            fs = search.fstate[f][b]
            bud = search.b_budget.get(b) if f == "B" else int(cfg["budgets"][f][b])
            ev = search.stores[b].count[f]
            summary["families"][f][b] = {"budget": bud, "evaluated": int(ev),
                                         "unused": None if bud is None else int(bud) - int(ev), "done": bool(fs.get("done")),
                                         "end": fs.get("end"), "stats": fs.get("stats"),
                                         "seed": seed_of(cfg, f, b) if f in ("A", "B") else None}
    for b in search.bases:
        st = search.states[b]
        s = search.stores[b]
        n = s.n
        fl = search.flags_of(b)
        inside = s.margin[:n] <= margin
        r = {"num_mechanisms": st.n_mech, "num_detectors": st.ndet, "circuit_sha256": st.circuit_sha256,
             "evaluated": int(n), "hits_any_p": int(fl["hit"].sum()), "both_fail_any_p": int(fl["both"].sum()),
             "inside_margin": int(inside.sum()), "per_family": _per_family_counts(search, b, fl, inside), "per_p": {}}
        for j, p in enumerate(st.ps):
            r["per_p"][pk(p)] = {"pymatching_alone_failures": int((~fl["base_ok"][:, j]).sum()),
                                 "pipeline_failures": int((~fl["ok"][:, j]).sum()),
                                 "HITS (pipeline fails, PyMatching alone succeeds)": int(fl["hit_p"][:, j].sum()),
                                 "both_fail": int(fl["both_p"][:, j].sum())}
        if n:
            r["score_s"] = {"max": int(s.score[:n].max()), "min": int(s.score[:n].min()), "mean": float(s.score[:n].mean())}
            r["smallest_margin"] = float(s.margin[:n].min())
        summary["bases"][b] = r
        pf = search.paths.get(b)
        if pf:
            summary["path_finder"][b] = dict((k, v) for k, v in pf.items() if k not in ("kept", "fingerprint"))
    summary["evaluated_total"] = int(sum(search.stores[b].n for b in search.bases))
    summary["evaluated_in_this_run"] = int(search.evaluated_this_call)
    summary["ledger"] = dict(search.ledger.d)
    summary["ledger"]["allowance_left"] = search.ledger.allowance()
    summary["ledger"]["total_counted"] = int(search.ledger.d["prior_evaluations"]) + search.ledger.started
    summary["passes_not_candidates"] = search.passes.counts()
    summary["timing"] = dict(search.timing)
    summary["screen_report"] = screen_report(search)
    summary["hits_total"] = int(sum(summary["bases"][b]["hits_any_p"] for b in search.bases))


def run_search4(net, screen, cfg):
    """PLAN_SESION_4.md sections 1 and 2 on the loaded Accurate network (model.load_net) and its port
    (screen_torch.TorchScreen).  Returns (exit code, summary).  See the module docstring for the exit codes."""
    t_begin = time.time()
    try:
        total_budget = validate_config(cfg)
    except ValueError as exc:
        return EXIT_USAGE, {"error": str(exc)}
    out, tag = cfg["out"], cfg["tag"]
    os.makedirs(out, exist_ok=True)
    code_fp = code_fp4()
    diffs = differences_from_plan(cfg)
    summary_path = os.path.join(out, "%s_summary.json" % (tag,))
    text_path = os.path.join(out, "%s_SUMMARY.txt" % (tag,))
    summary = {"tag": tag, "plan": "PLAN_SESION_4.md sections 1-2", "numbers_as_planned": not diffs,
               "differences_from_plan": diffs, "configuration": dict((k, cfg[k]) for k in _PLAN_KEYS),
               "budget_total": int(total_budget), "weights_sha256": str(net.sha256), "margin": float(cfg["margin"]),
               "code_fingerprint": code_fp, "versions": package_versions(), "screen": screen.info(),
               "started_utc": _now(), "rule2_violated": False, "zero_syndrome": {}, "finished": False,
               "stop_reason": None, "hits_total": None, "extra": cfg.get("extra") or {}}

    def finish(code, **kw):
        summary.update(kw)
        summary["exit_code"] = int(code)
        summary["finished_utc"] = _now()
        summary["seconds"] = time.time() - t_begin
        write_json(summary_path, summary)
        for line in write_text_summary(text_path, summary):
            print(line)
        return code, summary

    write_json(summary_path, summary)
    if not getattr(screen, "on_gpu", False):
        log("WARNING: the 32-bit screen runs on the processor (no graphics card): the CPU fallback, said in the summary")
    try:
        inputs = load_inputs(cfg, net.sha256)
    except InputError as exc:
        return finish(EXIT_USAGE, error="inputs: %s" % (exc,))
    summary["input_sha256"] = inputs["input_sha256"]
    summary["cases"] = {"total": len(inputs["cases"]),
                        "per_basis": dict((b, sum(1 for c in inputs["cases"] if c["basis"] == b)) for b in cfg["bases"])}
    # ---- stop rule 2, first: my copy in double precision and the port ----------------------------------------
    if cfg["check_rule2"]:
        mine_fires = port_fires = port_bad = False
        pc0 = PassCounter(os.path.join(out, PASSES_NAME))
        for basis in cfg["bases"]:
            z = zero_syndrome4(net, screen, cfg["d"], cfg["T"], basis)
            # the passes of the rule-2 checks, counted apart (review round 2, R1-R1-m2): one each per basis
            pc0.add("rule2_zero_syndrome_f64", 1)
            pc0.add("rule2_zero_syndrome_port", 1)
            summary["zero_syndrome"][basis] = z
            mine_fires = mine_fires or int(z["my_copy_f64"]["n_decisions_on"]) > 0
            port_fires = port_fires or int(z["port"]["n_decisions_on"]) > 0
            port_bad = port_bad or int(z.get("port_non_finite") or 0) > 0
        pc0.save()
        summary["passes_not_candidates"] = pc0.counts()
        # my copy's rule 2 first; a port whose zero-syndrome logits are not finite cannot pass or fail rule 2: it
        # disagrees with my copy (exit 15, review round 2, R1-R1-M2); otherwise a correction of the port is rule 2
        summary["rule2_violated"] = bool(mine_fires or (port_fires and not port_bad))
        if summary["rule2_violated"]:
            return finish(EXIT_RULE2, stop_reason="STOP RULE 2: the zero syndrome produces a correction (my copy or the "
                                                  "port); nothing was searched")
        if port_bad:
            det = {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "when": "stop rule 2, before the search",
                   "what": "the port gives screen logits that are not finite on the zero syndrome (my copy is finite)",
                   "candidates": [dict(basis=b, zero_syndrome_port=summary["zero_syndrome"][b]["port"])
                                  for b in cfg["bases"] if summary["zero_syndrome"][b].get("port_non_finite")],
                   "screen": screen.info(), "utc": _now()}
            write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)), det)
            return finish(EXIT_SCREEN_DISAGREES, error=SCREEN_STOP, stop_reason="the port's zero-syndrome logits are "
                                                                               "not finite; nothing was searched",
                          disagreement=det)
    else:
        summary["zero_syndrome"] = "NOT CHECKED (self-check configuration)"
    # ---- circuits, frames, tables, family T and its checks, before any candidate ------------------------------
    world = World(cfg, inputs["cases"])
    try:
        world.build()
        summary["family_t_check"] = world.check_family_t(inputs["transfer_reference"])
    except InputError as exc:
        return finish(EXIT_USAGE, error="refused: %s" % (exc,))
    except Defect as exc:
        write_json(os.path.join(out, "%s_DEFECT.json" % (tag,)), {"defect": str(exc), "when": "before the search"})
        return finish(EXIT_DEFECT, error="DEFECT before the search: %s" % (exc,), world_timing=world.timing)
    summary["world"] = {"timing": world.timing, "tables": world.info["tables"], "family_t": world.info["family_t"]}
    write_json(os.path.join(out, "%s_family_t.json" % (tag,)),
               {"cases": dict((b, [dict(r, case=c) for c, r in zip(world.cases[b], world.t_results.get(b, []))])
                              for b in cfg["bases"]), "check": summary["family_t_check"], "info": world.info["family_t"]})
    if cfg["check_pins"]:
        for b in cfg["bases"]:
            if int(cfg["budgets"]["S"][b]) != world.states[b].n_mech or int(cfg["budgets"]["T"][b]) != len(world.cases[b]):
                return finish(EXIT_USAGE, error="basis %s: the budgets of S and T (%s, %s) are not the %d mechanisms and %d "
                                                "cases" % (b, cfg["budgets"]["S"][b], cfg["budgets"]["T"][b],
                                                           world.states[b].n_mech, len(world.cases[b])))
    # ---- the ledger, the checkpoint ---------------------------------------------------------------------------
    search = Search4(net, screen, cfg, world, code_fp)
    search.t_start = t_begin
    try:
        prior, prior_info = prior_evaluations4(cfg, net.sha256)
        summary["prior_info"] = prior_info
        summary["resume"] = search.open(prior, runs_in_prior=prior_info.get("earlier_session4_runs", 0))
    except (InputError, RuntimeError) as exc:
        return finish(EXIT_USAGE, error="refused: %s" % (exc,))
    summary["checkpoint_fingerprint"] = search.fingerprint
    summary["batch"] = search.batch
    write_json(summary_path, summary)
    # ---- the families, the hits, then the checks of the plan on the evaluated candidates -----------------------
    # review round 2, R1-R1-m1: a Defect (exit 5) or any other exception (exit 1) during the families, the hit files
    # or the checks is caught here, so that the checkpoint, the summary with its exit code and the hits found so far
    # (for information) are always written; only ScreenDisagreement had been caught before.
    stage = "the families"
    try:
        try:
            stop_reason = search.run()
        except ScreenDisagreement as exc:
            # nothing in this block may escape before the checkpoint is marked: an unmarked checkpoint could be
            # resumed by a later run (and save_checkpoint keeps the mark from now on, whoever calls it)
            search._screen_stopped = True
            search._inflight = None
            try:
                search.save_checkpoint(stopped_by=SCREEN_STOP)
            except Exception as exc2:
                # an older checkpoint without the mark must not be resumed: moved aside (a later run starts fresh and
                # counts again, which can only stop the search sooner)
                log("the checkpoint could not be marked after exit 15 (%r): the older one is moved aside" % (exc2,))
                try:
                    if os.path.isfile(search.ckpt_path):
                        os.replace(search.ckpt_path, search.ckpt_path + ".exit15_not_resumable")
                except Exception as exc3:
                    log("the older checkpoint could not be moved aside: %r" % (exc3,))
            try:
                write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)), exc.details)
                log(SCREEN_STOP + ": " + json.dumps(exc.details.get("candidates", [])[:1], default=_jsonable)[:2000])
            except Exception as exc2:
                log("the details of the disagreement could not be written: %r" % (exc2,))
            try:
                _fill_summary(search, summary, SCREEN_STOP)
            except Exception as exc2:
                log("the summary could not be filled after exit 15: %r" % (exc2,))
            return finish(EXIT_SCREEN_DISAGREES, error=SCREEN_STOP, finished=False, disagreement=exc.details)
        search.save_checkpoint()
        _fill_summary(search, summary, stop_reason)
        write_json(summary_path, summary)
        stage = "the hit files"
        hits = hit_records(search)
        write_json(os.path.join(out, "%s_hits.json" % (tag,)), {"hits_total": summary["hits_total"], "hits": hits,
                                                                "per_basis": dict((b, len(v)) for b, v in hits.items())})
        write_flagged_csv(search, os.path.join(out, "%s_flagged.csv" % (tag,)))
        summary["nvidia_shots"] = write_hits_for_nvidia(search, hits) if summary["hits_total"] else None
        stage = "the checks after the search"
        summary["checks"] = {}
        quick = stop_reason is not None and str(stop_reason).startswith("signal")
        if cfg["verify_after"] and not quick:
            for b in search.bases:
                summary["checks"][b] = {"two_paths": search.verify_two_paths(b)}
                if b in search.world.placers:
                    summary["checks"][b]["family_d_injection"] = search.verify_family_d(b)
        else:
            summary["checks"] = "skipped (%s)" % ("signal" if quick else "verify_after false",)
    except Defect as exc:
        return _stop_inside(search, summary, finish, out, tag, stage, EXIT_DEFECT, exc, None)
    except Exception as exc:
        return _stop_inside(search, summary, finish, out, tag, stage, EXIT_ERROR, exc, traceback.format_exc())
    search.passes.save()
    summary["passes_not_candidates"] = search.passes.counts()
    if summary["hits_total"]:
        return finish(EXIT_HITS)
    return finish(EXIT_OK if summary["finished"] else EXIT_NOT_FINISHED)


def _stop_inside(search, summary, finish, out, tag, stage, code, exc, tb):
    """A Defect (code 5) or another exception (code 1, tb = its traceback) raised after the ledger was opened: the
    batch in flight is dropped (it was counted: conservative); during the families the checkpoint is saved (with
    stopped_by, resumable: its stored candidates were fully evaluated) and the summary and the hits found so far are
    written for information (the session stops: they go to rule 4 only in a later run); <tag>_DEFECT.json for a
    defect; the summary always gets its exit code and the error (review round 2, R1-R1-m1)."""
    kind = "DEFECT" if code == EXIT_DEFECT else "ERROR"
    text = "%s during %s: %s: %s" % (kind, stage, type(exc).__name__, str(exc)[:3000])
    log(text)
    if tb:
        log(tb)
    search._inflight = None
    if getattr(search, "_screen_stopped", False):
        # the screen had disagreed (the mark is set before the details are built): it stays exit 15, never resumed
        code, kind = EXIT_SCREEN_DISAGREES, "SCREEN"
        text = "%s (and then %s)" % (SCREEN_STOP, text)
        try:
            write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)),
                       {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "candidates": [],
                        "what": "the screen disagreed with my copy; its details could not be written: %s" % (text,)})
        except Exception as exc2:
            log("the details of the disagreement could not be written: %r" % (exc2,))
    if code == EXIT_DEFECT:
        try:
            write_json(os.path.join(out, "%s_DEFECT.json" % (tag,)), {"defect": str(exc), "when": "during the search (%s)"
                                                                      % (stage,)})
        except Exception as exc2:
            log("the defect file could not be written: %r" % (exc2,))
    if stage == "the families":
        try:
            search.save_checkpoint(stopped_by="%s: %s" % (kind.lower(), str(exc)[:300]))
        except Exception as exc2:
            log("the checkpoint could not be written after the %s: %r" % (kind.lower(), exc2))
        try:
            _fill_summary(search, summary, "%s: %s" % (kind.lower(), str(exc)[:300]))
            hits = hit_records(search)
            write_json(os.path.join(out, "%s_hits.json" % (tag,)),
                       {"hits_total": summary["hits_total"], "hits": hits,
                        "per_basis": dict((b, len(v)) for b, v in hits.items()),
                        "note": "written after a %s during the families, for information: the session stops (exit %d); "
                                "these hits go to rule 4 only in a later run" % (kind.lower(), code)})
        except Exception as exc2:
            log("the summary or the hits could not be written after the %s: %r" % (kind.lower(), exc2))
    try:
        search.passes.save()
        summary["passes_not_candidates"] = search.passes.counts()
    except Exception as exc2:
        log("the passes could not be saved: %r" % (exc2,))
    extra = {"error": text}
    if tb:
        extra["traceback"] = tb[-6000:]
    return finish(code, **extra)
