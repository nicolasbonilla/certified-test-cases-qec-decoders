#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
search5.py -- the candidate machinery of PART B of session 5 of Idea A (PLAN_SESION_5.md sections 2 and 3, written
2026-11-21 and corrected twice the same day, before anything of it ran): the Fast model's search at ONE distance d'
per invocation (d' = 13, then 17, then 21; T = d'; both bases; p = 0.006 and 0.003).  One distance at a time in
memory: search_multi.BasisState.sym is dense (about 1.7 GB per basis at d' = 21).  It EXTENDS session 4's code
(search4.py is imported and unchanged): the placements, the location table, the path finder, the mutations, the
store and the decision log are session 4's; what the plan of session 5 fixes differently is written here.
Nothing from NVIDIA is imported.  No candidate of the Accurate model is evaluated: the network must be the Fast
weights (SHA-256 pinned).

WHAT IS SEARCHED (plan section 2)
  * A candidate is a set of 2 to 4 distinct mechanisms of the undecomposed model of one basis at d' (circuit.dem_plain
    at p = 0.006, index = position in that list).  Candidates are deduplicated as sets within a basis and distance
    across all families.
  * Families, in this order, basis X then Z inside each (s5b_core.budgets_for):
        T'  the images at d' of the 490 certified sets of d = 9 (transfer.py, corner rule, final round to final round,
            by fault injection, as family T of session 4)                              283 + 207
        A'  subsets of size 4, then 3, then 2 (itertools.combinations) of at most 200 kept paths per basis: path 1 the
            exact minimum-weight path of the plain Dijkstra at p = 0.006, then the distinct paths of 2,000 randomised
            runs (perturbation (1 + 0.05 u)) in increasing order of their original weight
                                                                                       6,000 / 7,000 / 8,000 per basis
        D'  the 490 patterns placed elsewhere in space and time (search4.Placer: session 4's validity rules); for each
            pattern, in session 2's evaluation order (the eight three-fault patterns first), the enumeration domain of
            PLAN_SESION_4.md -- every (dt, a, b) in lexicographic order, family T's own placement removed -- is
            permuted with rng.permutation (ONE generator per basis and distance, the patterns in order); candidates
            are taken round-robin (s5b_core.round_robin): each pattern in turn gives its next placement that is valid
            and not a duplicate, invalid ones (counted by reason) and duplicates (counted) skipped inside the turn, a
            pattern with none left skipped from then on                                30,000 / 33,000 / 33,000 per basis
        B'  local mutation search, sizes 2..4, 500 chains per basis seeded from the candidates of the basis with the
            highest score s among T', A' and D', at most 400 steps per chain
                                               8,755 / 9,755 / 8,755 per basis + what T', A', D' of the basis do not use
  * Seeds: 20261121 + 100 d' + offset (A' 0/1, B' 10/11, D' 20/21, the fault-injection sample of D' 30/31, the
    two-path sample 40/41, the port check 50/51; X/Z), all recorded in the output.

HOW A CANDIDATE IS EVALUATED (plan section 3)
  * the float32 screen (screen_torch.TorchScreen loaded with the Fast weights) in batches of 256; the batch is screened
    SYNCHRONOUSLY and its double-precision re-evaluations are made BEFORE the next batch is screened (session 4
    overlapped two batches; here the alternation is strict, review of 2026-11-21);
  * re-evaluated by my numpy copy in double precision (model.forward 'f64'), in this priority inside the batch
    (s5b_core.reevaluation_order): screen hits with fewest faults first, then the candidates with a screen decision
    whose |logit| <= 0.014380839148401492 (inclusive), then the 1 % sample fixed by SHA-256 as in PLAN_SESION_4.md;
  * the allowance of the distance: at most 15,000 double-precision evaluations.  When it ends, the candidates of the
    current batch still waiting are stored as 'screened, not re-evaluated' (flag 16; counted by cause); they are not
    hits; no further batch is screened at that distance.  The batch in which it ended is marked (flag 32): hit
    fractions are reported over completed batches only;
  * Delta_near > 1e-3, Delta_all > 0.01 on any re-evaluated candidate, a decision that differs while its screen logit
    lies outside the margin, or a screen logit that is not finite, STOPS the session (search4.ScreenDisagreement, exit
    code 15); the checkpoint records it and is never resumed;
  * stop rule 2 at the start of the distance (zero syndrome, both bases, my copy in double precision and the port);
  * HIT: in double precision, at p = 0.006 or 0.003, the pipeline is wrong and PyMatching alone is right.  A candidate
    that was not re-evaluated is never a hit.  Every candidate on which PyMatching alone fails (both fail, or
    PyMatching alone fails and the pipeline is right) is written with its members (<tag>_pm_fail.json).

RULE 3 (plan section 2): ONE ledger file for part B (Ledger5 around search_multi.Ledger: write-ahead, never reset,
the guard refuses any pass beyond 500,000), prior 132,857 = session 3's 131,291 (read and checked) + part A's reserved
1,566, plus the ledger of earlier runs of part B (section 7).  It counts EVERY forward pass of my copy of the Fast
network (the screen, the double-precision evaluations, the port checks, the re-evaluation of a hit before rule 4,
R4.3's two passes) and NVIDIA's rows on the hits (5 per row, basis and p, reserved before the dump); each count names
its use and distance ('by_use', in the same file and the same write).  Stop-rule-2 passes and confirm_hits.py's own
pass are counted apart (search4.PassCounter).

INTERFACES (session5b.py, s5b_rule4.py, the self-checks)
  make_config(d, **overrides)             the plan's configuration at d' (+ run options)
  open_ledger(cfg, weights_sha)           (Ledger5, prior info): the ledger of part B, with every guard across runs
  run_search5(net, screen, cfg)           plan sections 2-3 at cfg['d'] -> (exit code, summary).  Exit codes as
                                          session 4: 0 ended, no hit; 8 hits; 6 not finished (time limit, signal); 4
                                          stop rule 2; 15 the screen disagrees; 5 a defect of a check; 2 refused; 1
                                          another error
  port_check5(net, screen, d, ...)        the port check of one distance (300 inputs per basis), counted in the ledger
"""
from __future__ import annotations

import collections
import json
import os
import shutil
import time
import traceback

import screen_torch  # noqa: F401  (first: sets CUBLAS_WORKSPACE_CONFIG before anything initialises cuBLAS)
import numpy as np

import circuit
import encode
import model
import pipeline
import s3_common as C
import s5b_core as K
import search4 as S4
import search_multi as sm
from _util import code_fingerprint, log, pack_bits, package_versions, read_json, sha256_file, sha256_text, write_json

FAST_SHA256 = C.FAST_SHA256
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
LEDGER_NAME = "s5b_rule3_ledger_fast.json"
PASSES_NAME = "s5b_passes_counted_apart.json"
LEDGER_RUNS_KEY = "session5b_runs_in_prior"
PRIOR_DIR_NAME = "session5b_prior"
# plan section 0: the inputs part B reads (folder session5b_inputs/ of the code dataset), SHA-256 as Kaggle listed them
# in the FILES_COPIED.tsv of sessions 1 and 3 (the same values as search4.SESSION3_FILES and s3_common.SESSION1_FILES)
INPUT_FILES = {
    "s3_rule3_ledger_fast.json": "8e51bbe50ba2acad89f8c07e705b1856a8297c6023e40d63074bb9aa44dcbde5",
    "section1_results.json": "843b3f74f5682663cb951c5c3c0b5b91cb5b5186b22c093ea2ee9ebacb9eebb3",
    "transfer_results.json": "e32e5a511cfef57564027a13add4e06b54c59b9394253075f24680487483847d",
    "compare_fast_d9_summary.json": "cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433",
}
FLAG_REEVALUATED, FLAG_SCREEN_HIT = S4.FLAG_REEVALUATED, S4.FLAG_SCREEN_HIT
FLAG_SCREEN_IN_MARGIN, FLAG_SAMPLE = S4.FLAG_SCREEN_IN_MARGIN, S4.FLAG_SAMPLE
FLAG_NOT_REEVALUATED = 16                # 'screened, not re-evaluated': it waited when the allowance ended
FLAG_INCOMPLETE_BATCH = 32               # a candidate of the batch in which the allowance ended
ALLOWANCE_STOP = "the double-precision allowance of the distance is used"
CAP_STOP = "cap of rule 3"
SCREEN_STOP = S4.SCREEN_STOP
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED, EXIT_HITS = 0, 1, 2, 4, 5, 6, 8
EXIT_SCREEN_DISAGREES = 15

InputError = C.InputError
Defect = S4.Defect
ScreenDisagreement = S4.ScreenDisagreement
Stop = S4.Stop
_now = S4._now
pk = K.pk


def code_fp5():
    return code_fingerprint(extra=("search_multi.py", "scan_weight1.py", "transfer.py", "s3_common.py",
                                   "screen_torch.py", "search4.py", "s5b_core.py", "search5.py"))


def tag_of(d):
    return "s5b_fast_d%d" % (int(d),)


def search_dir(out, d):
    return os.path.join(out, "search_d%d" % (int(d),))


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

def make_config(d, **overrides):
    """The plan's configuration at d' (the self-checks override some keys: smaller d, budgets, cases, ...)."""
    d = int(d)
    budgets = K.budgets_for(d) if d in K.DISTANCES else dict((f, {"X": 0, "Z": 0}) for f in K.FAMILIES)
    cfg = {
        "d": d, "T": d, "src_d": K.SRC_D, "src_T": K.SRC_T, "ps": list(K.PS), "bases": list(K.BASES), "ref_p": K.REF_P,
        "budgets": budgets, "cap": K.RULE3_CAP, "prior_base": K.PRIOR_B, "seed_base": K.SEED_BASE,
        "seed_offsets": json.loads(json.dumps(K.SEED_OFFSETS)), "min_size": K.MIN_SIZE, "max_size": K.MAX_SIZE,
        "a_sizes": list(K.A_SIZES), "a_perturbation": K.A_PERTURBATION, "a_rel_tol": K.A_REL_TOL,
        "a_max_paths": K.A_MAX_PATHS, "a_max_runs": K.A_MAX_RUNS, "b_seeds": K.B_SEEDS, "b_max_steps": K.B_MAX_STEPS,
        "b_max_tries": K.B_MAX_TRIES, "margin": K.MARGIN_FAST, "delta_near_limit": K.DELTA_NEAR_LIMIT,
        "delta_all_limit": K.DELTA_ALL_LIMIT, "near_threshold": K.NEAR_THRESHOLD,
        "sample_denominator": K.SAMPLE_DENOMINATOR, "batch": K.BATCH, "f64_allowance": K.F64_ALLOWANCE,
        "d_check_sample": K.D_CHECK_SAMPLE, "two_path_sample": K.TWO_PATH_SAMPLE, "list_limit": K.LIST_LIMIT,
        "nvidia_min_rows": K.NVIDIA_MIN_ROWS,
        # run options (not the plan's numbers)
        "out": None, "tag": tag_of(d), "ledger_path": None, "passes_path": None, "inputs_dir": None, "prior_dir": None,
        "earlier_runs": None, "checkpoint_min": 3.0, "time_limit_min": 0.0, "restart": False, "stop_after": None,
        "check_rule2": True, "check_pins": True, "keep_decisions": True, "cases": None, "transfer_reference": None,
        "verify_after": True, "extra": {},
    }
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError("unknown configuration key %r" % (k,))
        cfg[k] = v
    return cfg


_PLAN_KEYS = ("d", "T", "src_d", "src_T", "ps", "bases", "ref_p", "budgets", "cap", "prior_base", "seed_base",
              "seed_offsets", "min_size", "max_size", "a_sizes", "a_perturbation", "a_rel_tol", "a_max_paths",
              "a_max_runs", "b_seeds", "b_max_steps", "b_max_tries", "margin", "delta_near_limit", "delta_all_limit",
              "near_threshold", "sample_denominator", "batch", "f64_allowance", "d_check_sample", "two_path_sample",
              "list_limit", "nvidia_min_rows")


def differences_from_plan(cfg):
    d = int(cfg["d"])
    if d not in K.DISTANCES:
        return ["d"] + [k for k in _PLAN_KEYS if k != "d"]
    plan = make_config(d)
    return [k for k in _PLAN_KEYS if json.dumps(cfg[k], sort_keys=True) != json.dumps(plan[k], sort_keys=True)]


def seed_of(cfg, what, basis):
    return K.seed_of(cfg["d"], what, basis, base=cfg["seed_base"], offsets=cfg["seed_offsets"])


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
    for f in K.FAMILIES:
        for b in bases:
            v = int(cfg["budgets"][f][b])
            if v < 0:
                raise ValueError("negative budget for family %s basis %s" % (f, b))
            total += v
    if int(cfg["batch"]) < 1 or int(cfg["f64_allowance"]) < 0:
        raise ValueError("batch must be >= 1 and the double-precision allowance >= 0")
    if int(cfg["d"]) < 3 or int(cfg["d"]) % 2 == 0 or int(cfg["T"]) < 2:
        raise ValueError("d must be odd and >= 3, T >= 2")
    for f in ("A", "B", "D", "D_CHECK", "TWO_PATH", "PORT_CHECK"):
        for b in bases:
            int(cfg["seed_offsets"][f][b])
    for key in ("out", "ledger_path", "passes_path"):
        if not cfg.get(key):
            raise ValueError("%s is needed" % (key,))
    return total


# ----------------------------------------------------------------------------
# inputs (plan section 0) and the prior of rule 3 (plan sections 2 and 7)
# ----------------------------------------------------------------------------

def check_inputs(inputs_dir):
    """{name: sha256} of the pinned inputs of part B; InputError when one is missing or is not the pinned file."""
    out = {}
    for name, want in sorted(INPUT_FILES.items()):
        path = os.path.join(str(inputs_dir), name)
        if not os.path.isfile(path):
            raise InputError("%s is missing (the code dataset must carry session5b_inputs/, PLAN_SESION_5.md section 0)"
                             % (path,))
        got = sha256_file(path)
        if got != want:
            raise InputError("%s has SHA-256 %s, not %s (the file an earlier session wrote on Kaggle)" % (path, got, want))
        out[name] = got
    return out


def load_inputs(cfg, weights_sha):
    """The 490 patterns, session 3's reference images (d' = 13 only: session 3 transferred to d = 11 and 13) and the
    pinned inputs.  Raises InputError.  With check_pins the weights must be the Fast model's and session 1 must say
    RULE 1 PASS with the margin the plan names."""
    out = {"cases": [], "transfer_reference": cfg.get("transfer_reference"), "input_sha256": {}, "session1": None}
    if cfg["check_pins"] and str(weights_sha) != FAST_SHA256:
        raise InputError("the weights have SHA-256 %s, not the Fast model's %s: part B of session 5 evaluates the Fast "
                         "model only (no candidate of the Accurate model)" % (weights_sha, FAST_SHA256))
    idir = cfg.get("inputs_dir")
    cases = None
    if idir:
        if cfg["check_pins"]:
            out["input_sha256"].update(check_inputs(idir))
        cases = S4.load_cases(os.path.join(idir, "section1_results.json"), check_counts=cfg["check_pins"])
        if out["transfer_reference"] is None and int(cfg["d"]) == 13:
            out["transfer_reference"] = S4.load_transfer_reference(os.path.join(idir, "transfer_results.json"), d=13)
        s1 = os.path.join(idir, "compare_fast_d9_summary.json")
        if os.path.isfile(s1):
            cs = read_json(s1)
            m = (cs.get("margins") or {}).get("fast_d9_T9")
            if cfg["check_pins"] and (cs.get("rule1") != "PASS" or m is None or float(m) != float(cfg["margin"])):
                raise InputError("compare_fast_d9_summary.json: RULE 1 %r, margin %r (the plan's margin is %r)"
                                 % (cs.get("rule1"), m, cfg["margin"]))
            out["session1"] = {"rule1": cs.get("rule1"), "margin": None if m is None else float(m)}
    if cfg.get("cases") is not None:
        cases = S4.normalise_cases(cfg["cases"])
    if cases is None:
        if cfg["check_pins"]:
            raise InputError("no patterns: session5b_inputs/ (inputs_dir) must be given")
        cases = []
    out["cases"] = cases
    return out


def base_prior(cfg):
    """(132,857, info): session 3's ledger of the Fast model (s3_rule3_ledger_fast.json: prior + started = 131,291,
    these weights, the cap) plus part A's reserved 1,566 -- the prior of part B whether or not part A has run.  Without
    inputs_dir the configured number is used (self-checks)."""
    base = int(cfg["prior_base"])
    info = {"prior_base": base, "session3_fast_total": K.S3_FAST_TOTAL, "part_a_reserved": K.PART_A_RESERVED,
            "session3_ledger": None}
    idir = cfg.get("inputs_dir")
    if idir:
        path = os.path.join(idir, "s3_rule3_ledger_fast.json")
        if not os.path.isfile(path):
            raise InputError("%s is missing" % (path,))
        d = read_json(path)
        total = int(d.get("prior_evaluations", -1)) + int(d.get("evaluations_started", -1))
        if cfg["check_pins"] and (total != K.S3_FAST_TOTAL or total + K.PART_A_RESERVED != base
                                  or int(d.get("cap", -1)) != int(cfg["cap"])
                                  or str(d.get("weights_sha256")) != FAST_SHA256):
            raise InputError("%s does not give %d evaluations of the Fast weights under the cap %d (with part A's "
                             "reserved %d: %d): %r" % (path, K.S3_FAST_TOTAL, int(cfg["cap"]), K.PART_A_RESERVED, base, d))
        info["session3_ledger"] = {"file": path, "sha256": sha256_file(path), "prior_evaluations": d.get("prior_evaluations"),
                                   "evaluations_started": d.get("evaluations_started")}
    return base, info


def ledger_runs_counted(d):
    """The number of runs of part B THAT COUNTED ANY PASS whose passes a part-B ledger counts: the runs counted in its
    prior (LEDGER_RUNS_KEY) plus its own run when it started any.  None when the ledger does not record it."""
    v = d.get(LEDGER_RUNS_KEY)
    if v is None:
        return None
    return int(v) + (1 if int(d.get("evaluations_started", 0)) > 0 else 0)


def _by_use_total(d):
    out = collections.Counter()
    for key in ("by_use_in_prior", "by_use"):
        for k, v in (d.get(key) or {}).items():
            out[str(k)] += int(v)
    return dict(out)


def prior_evaluations5(cfg, weights_sha):
    """(prior, info): 132,857 plus the ledger of the last earlier run of part B, when its file is in cfg['prior_dir']
    (plan section 7, as PLAN_SESION_4.md section 1 'Earlier runs').  Refusals (InputError, before anything is
    evaluated), as session 4's guards across runs:
      * the run script declares N >= 1 earlier runs and the ledger is absent;
      * session5b_prior/ holds a checkpoint of an earlier run (a search's, R4.3's or R4.4's) but not the ledger;
      * the ledger is not one of these weights, cap and base prior, or is not consistent with itself;
      * N >= 1 is declared and the ledger does not count exactly N runs of part B;
      * a search checkpoint that cannot be read, does not record its ledger total, or recorded a total above the prior
        computed here (an older ledger was carried).
    A ledger present without a declaration is counted all the same (counting more can only stop sooner) and said."""
    base, info = base_prior(cfg)
    n_decl = cfg.get("earlier_runs")
    n_decl = None if n_decl is None else int(n_decl)
    if n_decl is not None and n_decl < 0:
        raise InputError("the declared number of earlier runs of part B is %d (it must be >= 0)" % (n_decl,))
    declared = bool(n_decl)
    info.update({"earlier_runs_declared": n_decl, "earlier_ledger": None, "earlier_passes": 0, "earlier_runs": 0,
                 "earlier_checkpoints": {}, "by_use_in_prior": {}, "prior": base})
    pdir = cfg.get("prior_dir")
    path = os.path.join(pdir, LEDGER_NAME) if pdir else None
    present = bool(path) and os.path.isfile(path)
    cks = {}
    if pdir and os.path.isdir(pdir):
        for name in sorted(os.listdir(pdir)):
            if name.endswith("_checkpoint.npz") or name in ("r43_checkpoint.json", "r44_checkpoint.json"):
                cks[name] = os.path.join(pdir, name)
    if cks and not present:
        raise InputError("session5b_prior/ holds checkpoints of an earlier run of part B (%s) but not its ledger (%s): "
                         "that run's passes would be counted nowhere; refused, rule 3 (PLAN_SESION_5.md section 7), "
                         "whatever the declaration says (kaggle/PASOS_KAGGLE_S5B.md)" % (", ".join(sorted(cks)), LEDGER_NAME))
    if declared and not present:
        raise InputError("the run script declares %d earlier run(s) of part B, but its ledger (%s) is absent: the program "
                         "refuses to start (PLAN_SESION_5.md section 7)" % (n_decl, path or "no session5b_prior/ given"))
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
        raise InputError("%s is not a part-B ledger of these weights (weights %s, cap %d, prior %d >= %d, started %d "
                         "expected): it cannot be added to the prior of rule 3" % (path, w_old, cap, p_old, base, started))
    if runs is None:
        raise InputError("%s does not record how many runs of part B it counts (%s): it was not written by part B's "
                         "program; refused" % (path, LEDGER_RUNS_KEY))
    if (int(d[LEDGER_RUNS_KEY]) == 0) != (p_old == base):
        raise InputError("%s is not consistent with itself: it counts %s earlier runs in its prior, but its prior is %d "
                         "(the base is %d): refused" % (path, d[LEDGER_RUNS_KEY], p_old, base))
    by_use = _by_use_total(d)
    if sum(by_use.values()) != p_old + started - base:
        raise InputError("%s is not consistent with itself: its passes by use add up to %d, its total above the base is "
                         "%d: refused" % (path, sum(by_use.values()), p_old + started - base))
    if n_decl is not None and n_decl >= 1 and runs != n_decl:
        raise InputError("the ledger in session5b_prior/ (%s) counts %d run(s) of part B, but %s declares %d: it must be "
                         "the ledger of the LAST run (which already counts the earlier ones), or the declaration is "
                         "wrong (kaggle/PASOS_KAGGLE_S5B.md); refused, rule 3" % (path, runs, K.DECLARATION_NAME, n_decl))
    prior = p_old + started
    info.update({"earlier_ledger": {"file": path, "sha256": sha256_file(path), "prior_evaluations": p_old,
                                    "evaluations_started": started, "runs_counted": runs},
                 "earlier_passes": prior - base, "earlier_runs": runs, "by_use_in_prior": by_use, "prior": prior})
    for name, full in sorted(cks.items()):
        rec = {"file": full, "sha256": sha256_file(full)}
        if name.endswith(".npz"):
            meta = S4.read_checkpoint_meta(full)
            total = S4.checkpoint_ledger_total(meta, full)
            if total > prior:
                raise InputError("session5b_prior/%s was saved when the ledger counted %d passes (prior and started), but "
                                 "the ledger carried with it gives a prior of only %d: an older ledger was carried; "
                                 "refused, rule 3: retrieve the ledger of the LAST run (kaggle/PASOS_KAGGLE_S5B.md)"
                                 % (name, total, prior))
            rec.update({"ledger_total_at_save": total, "stopped_by": meta.get("stopped_by")})
        info["earlier_checkpoints"][name] = rec
    if not declared:
        info["note"] = ("an earlier run's ledger is present although the run script declared none: it is counted "
                        "(counting more can only stop sooner); it counts %d run(s) of part B" % (runs,))
    return prior, info


class _Sub(object):
    """A ledger-like object (start(k)) that counts under one use (for s3_common.r43)."""

    def __init__(self, ledger, use):
        self.ledger, self.use = ledger, use

    def start(self, k):
        self.ledger.count(self.use, k)

    def allowance(self):
        return self.ledger.allowance()


class Ledger5(object):
    """The ledger of rule 3 of the Fast model in part B: search_multi.Ledger as it is (write-ahead, flushed to disk
    before each pass, never reset, its guard refuses any pass beyond the cap), plus, in the SAME file and the SAME
    write, what each pass was for ('by_use': {'<use>_d<d>': passes of this run}; 'by_use_in_prior': those of earlier
    runs of part B) and the number of runs counted in the prior.  Every step of part B opens the same file."""

    def __init__(self, path, weights_sha256, prior, cap=K.RULE3_CAP, runs_in_prior=0, by_use_in_prior=None):
        self.L = sm.Ledger(path, weights_sha256, int(cap), int(prior))
        d = self.L.d
        changed = False
        if LEDGER_RUNS_KEY not in d:
            d[LEDGER_RUNS_KEY] = int(runs_in_prior or 0)
            changed = True
        if "by_use" not in d:
            d["by_use"] = {}
            changed = True
        if "by_use_in_prior" not in d:
            d["by_use_in_prior"] = dict((str(k), int(v)) for k, v in (by_use_in_prior or {}).items())
            changed = True
        if changed:
            d["meaning_by_use"] = ("every forward pass of my copy of the Fast network and every row of NVIDIA's module "
                                   "on the hits (5 per row, basis and p), by use and distance (PLAN_SESION_5.md section "
                                   "2); written with the count, before the pass")
            self.L._save()                       # search_multi.Ledger writes its whole dict (the keys are kept)
        if sum(int(v) for v in d["by_use"].values()) != int(d["evaluations_started"]):
            raise RuntimeError("the ledger %s is not consistent with itself: its passes by use add up to %d, it counts %d "
                               "started" % (path, sum(int(v) for v in d["by_use"].values()), int(d["evaluations_started"])))

    @property
    def d(self):
        return self.L.d

    @property
    def started(self):
        return self.L.started

    @property
    def path(self):
        return self.L.path

    def allowance(self):
        """What may still be counted: PLAN_SESION_5.md section 2, "The 5,143 passes not planned are not used" (review
        round 1, M4): the file's cap stays 500,000 (search_multi.Ledger's own guard), and this guard stops
        s5b_core.NOT_PLANNED passes below it, over all runs of part B (the prior carries the earlier ones)."""
        return max(0, min(self.L.allowance(), int(self.L.d["cap"]) - K.NOT_PLANNED - self.total()))

    def total(self):
        return int(self.L.d["prior_evaluations"]) + self.L.started

    def count(self, use, k):
        """Counts k passes under `use`, on disk BEFORE they are made.  Raises AssertionError ('BUDGET GUARD') when
        they would take the ledger above the cap; nothing is counted then."""
        k = int(k)
        if k < 0 or k > self.allowance():
            raise AssertionError("BUDGET GUARD: %d more passes asked for %s, %d allowed by the cap of rule 3 (the %d "
                                 "passes the plan does not plan are not used)" % (k, use, self.allowance(), K.NOT_PLANNED))
        if k == 0:
            return
        bu = self.L.d["by_use"]
        bu[str(use)] = int(bu.get(str(use), 0)) + k
        try:
            self.L.start(k)
        except BaseException:
            bu[str(use)] = int(bu[str(use)]) - k
            raise

    def used(self, use, with_prior=True):
        """Passes counted under `use`: this run's, plus (with_prior) those of the earlier runs of part B."""
        n = int(self.L.d["by_use"].get(str(use), 0))
        if with_prior:
            n += int(self.L.d["by_use_in_prior"].get(str(use), 0))
        return n

    def sub(self, use):
        return _Sub(self, use)

    def report(self):
        d = dict(self.L.d)
        d["allowance_left"] = self.allowance()
        d["total_counted"] = self.total()
        d["table"] = K.by_use_table(d.get("by_use"), d.get("by_use_in_prior"))
        return d


def open_ledger(cfg, weights_sha):
    """(Ledger5, prior info) of part B for this run: the prior with every guard across runs (prior_evaluations5), then
    the ledger file cfg['ledger_path'] (created, or the one this run already wrote: same weights, cap and prior)."""
    prior, info = prior_evaluations5(cfg, weights_sha)
    led = Ledger5(cfg["ledger_path"], weights_sha, prior, cap=int(cfg["cap"]), runs_in_prior=info.get("earlier_runs", 0),
                  by_use_in_prior=info.get("by_use_in_prior"))
    return led, info


# ----------------------------------------------------------------------------
# the world at d' (session 4's, with the pins that exist at d')
# ----------------------------------------------------------------------------

class World5(S4.World):
    """search4.World at any d': the circuits, mechanisms and matchers at (d', T) per basis, the source states at d = 9,
    the transfer frames, the location table of Stim's explanation, the placer and family T's images.  search4.World's
    own pins are session 4's d = 13 values: they are applied here by hand, at d' = 13 only (the d = 13 circuits do
    not depend on the model); no pin exists at d' = 17 and 21 (nothing was ever built there: the SHA-256 of the
    circuits are recorded).  The d = 9 circuits must always be session 2's."""

    def __init__(self, cfg, cases):
        S4.World.__init__(self, dict(cfg, check_pins=False), cases)
        self.pins = bool(cfg["check_pins"])

    def build(self):
        S4.World.build(self)
        if not self.pins:
            return
        for b in self.bases:
            st = self.states[b]
            if int(st.d) == 13 and (st.circuit_sha256 != S4.D13_CIRCUITS[b] or st.n_mech != S4.PLAN_S_COUNTS[b]):
                raise InputError("basis %s: circuits %r and %d mechanisms at d=13; session 3 had %r and %d"
                                 % (b, st.circuit_sha256, st.n_mech, S4.D13_CIRCUITS[b], S4.PLAN_S_COUNTS[b]))
            src = self.src_states.get(b)
            if src is not None and (src.circuit_sha256 != S4.D9_CIRCUITS[b] or src.n_mech != S4.D9_MECHANISMS[b]):
                raise InputError("basis %s: the d=%d circuits %r (%d mechanisms) are not session 2's %r (%d): the member "
                                 "indices of the patterns would not mean the same mechanisms"
                                 % (b, src.d, src.circuit_sha256, src.n_mech, S4.D9_CIRCUITS[b], S4.D9_MECHANISMS[b]))


def lex_domain(placer, faults, t_placement):
    """Family D' (plan section 2): the enumeration domain of PLAN_SESION_4.md for one pattern -- every (dt, a, b)
    whose image coordinates lie in the square of the patch and whose image rounds are allowed, a + b even
    (search4.Placer.domain) -- in LEXICOGRAPHIC order of (dt, a, b), family T's own placement (0, a_T, b_T) removed.
    Returns (list of (dt, a, b), whether T's own placement was in the domain)."""
    lex = sorted((int(dt), int(a), int(b)) for (a, b, dt) in placer.domain(faults, (0, 0)))
    t = (int(t_placement[0]), int(t_placement[1]), int(t_placement[2]))
    had = t in lex
    if had:
        lex.remove(t)
    return lex, had


def pattern_bbox(placer, faults):
    """(xmin, xmax, ymin, ymax) in circuit.py's coordinates of the qubits the pattern's Pauli products act on."""
    pts = [placer.src.coords[int(q)] for f in faults for _a, q in f["paulis"]]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys)))


def boundary_distance(bbox, a, b, extent):
    """Plan section 5, 'for D' the hits ... by distance from the nearest boundary': the smallest distance, in
    circuit.py's coordinates (one data-qubit step = 2), from a qubit the placed pattern's Pauli products act on to
    the nearest of the four edges of the patch (the square [0, 2 d']^2)."""
    x0, x1, y0, y1 = bbox
    return int(min(x0 + 2 * int(a), y0 + 2 * int(b), int(extent) - (x1 + 2 * int(a)), int(extent) - (y1 + 2 * int(b))))


# ----------------------------------------------------------------------------
# the search of one distance
# ----------------------------------------------------------------------------

class Search5(object):
    def __init__(self, net, screen, cfg, world, code_fp, ledger, passes):
        self.net, self.screen, self.cfg, self.world, self.code_fp = net, screen, cfg, world, code_fp
        self.ledger, self.passes = ledger, passes
        self.states = world.states
        self.bases = list(cfg["bases"])
        self.out, self.tag = cfg["out"], cfg["tag"]
        self.d = int(cfg["d"])
        self.batch = int(cfg["batch"])
        self.use_screen = K.use_key("search_screen", self.d)
        self.use_f64 = K.use_key("search_f64", self.d)
        self.stores = {}
        for b in self.bases:
            cap = sum(int(cfg["budgets"][f][b]) for f in K.FAMILIES)
            self.stores[b] = S4.Store4(cap, len(self.states[b].ps), int(cfg["max_size"]))
        self.fstate = dict((f, dict((b, {"done": False, "end": None, "stats": {}}) for b in self.bases))
                           for f in K.FAMILIES)
        self.paths = {}
        self.b_budget = {}
        self.bboxes = {}
        self.ckpt_path = os.path.join(self.out, "%s_checkpoint.npz" % (self.tag,))
        self.declog = None
        self.t_start = time.time()
        self.last_ckpt = self.last_log = time.time()
        self.started_this_call = 0
        self.evaluated_this_call = 0
        self.timing = collections.defaultdict(float)
        self._screen_stopped = False
        self.allowance_ended = None           # the reason, once the allowance of the distance (or the cap) ended
        self.time_cut = None                  # the reason, once the search's time limit cut it (never continued)
        self.waiting_by_cause = {}
        self.fingerprint = None
        self.resume = None
        self.run_history = []
        self.run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_%d" % (os.getpid(),)

    # ---- fingerprint, checkpoint ----------------------------------------------------------------------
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

    def open(self):
        """The decision log and the checkpoint: the local one (same machine), else an earlier run's that travelled in
        session5b_prior/ and fits, else a fresh start.  Raises InputError (refused).  A travelled checkpoint is used
        only when it fits; it is REFUSED when it cannot be read, does not record its ledger total, or recorded a
        total above this run's prior; a fresh start remains for a checkpoint of other code / weights / arguments, or
        of a run that stopped with exit 15, whose ledger IS counted in the prior (session 4's rule)."""
        cfg = self.cfg
        prior = int(self.ledger.d["prior_evaluations"])
        if cfg["keep_decisions"]:
            self.declog = S4.DecisionLog(self.out, self.tag, self.states[self.bases[0]].nbytes, self.run_id)
        self.make_fingerprint()
        how = "fresh"
        if os.path.isfile(self.ckpt_path):
            if cfg["restart"]:
                stale = "%s.stale.%s" % (self.ckpt_path, self.run_id)
                os.replace(self.ckpt_path, stale)
                log("restart: the checkpoint was moved to %s (the ledger of rule 3 keeps counting)" % (stale,))
                how = "fresh (--restart)"
            else:
                meta = S4.read_checkpoint_meta(self.ckpt_path)
                if meta.get("stopped_by") == SCREEN_STOP:
                    raise InputError("the checkpoint %s was written by a run that stopped with exit 15 (the screen "
                                     "disagreed with my copy): it is never resumed; restart moves it aside" % (self.ckpt_path,))
                if meta.get("fingerprint") != self.fingerprint:
                    raise InputError("the checkpoint %s belongs to other code, weights or arguments; nothing was evaluated "
                                     "(restart moves it aside; the ledger of rule 3 keeps counting)" % (self.ckpt_path,))
                self._load_checkpoint(self.ckpt_path, meta)
                how = "local checkpoint"
        elif cfg.get("prior_dir"):
            trav = os.path.join(cfg["prior_dir"], os.path.basename(self.ckpt_path))
            if os.path.isfile(trav):
                meta = S4.read_checkpoint_meta(trav)
                total_at_save = S4.checkpoint_ledger_total(meta, trav)
                if total_at_save > prior:
                    raise InputError("session5b_prior/ holds a checkpoint of an earlier run that counted %d passes (prior "
                                     "and started) at its save, but this run's prior is only %d: that run's ledger is not "
                                     "counted in this run's prior; refused, rule 3 (PLAN_SESION_5.md section 7)"
                                     % (total_at_save, prior))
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
        if self.ledger.used(self.use_screen) < stored:
            raise InputError("the ledger of rule 3 counts %d screened candidates at d' = %d (this run and earlier runs), "
                             "fewer than the %d stored in the checkpoint: the ledger was lost or replaced; nothing is "
                             "evaluated" % (self.ledger.used(self.use_screen), self.d, stored))
        self.resume = how
        self.run_history.append({"run_id": self.run_id, "started_utc": _now(), "prior": prior, "resume": how})
        log("search d'=%d: batch %d; ledger: prior %d, %d started, %d allowed; double-precision allowance of the distance: "
            "%d used of %d; start: %s" % (self.d, self.batch, prior, self.ledger.started, self.ledger.allowance(),
                                          self.ledger.used(self.use_f64), int(cfg["f64_allowance"]), how))
        return how

    def save_checkpoint(self, stopped_by=None):
        if self._screen_stopped:
            stopped_by = SCREEN_STOP              # a run that stopped with exit 15 is never resumed
        arrays = {}
        for b in self.bases:
            arrays.update(self.stores[b].arrays(b + "_"))
        meta = {"fingerprint": self.fingerprint, "n": dict((b, self.stores[b].n) for b in self.bases),
                "families": self.fstate, "b_budget": self.b_budget, "stopped_by": stopped_by,
                "allowance_ended": self.allowance_ended, "waiting_by_cause": self.waiting_by_cause,
                "time_cut": self.time_cut, "ledger_total_at_save": self.ledger.total(), "run_history": self.run_history, "saved_utc": _now()}
        arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True, default=S4._jsonable))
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
        for f in K.FAMILIES:
            for b in self.bases:
                saved = (meta.get("families") or {}).get(f, {}).get(b)
                if saved:
                    self.fstate[f][b] = saved
        self.b_budget = dict((b, int(v)) for b, v in (meta.get("b_budget") or {}).items())
        self.run_history = list(meta.get("run_history") or [])
        self.allowance_ended = meta.get("allowance_ended")
        self.time_cut = meta.get("time_cut")
        self.waiting_by_cause = dict((str(k), int(v)) for k, v in (meta.get("waiting_by_cause") or {}).items())
        log("resumed from %s: %s candidates stored" % (path, ", ".join("%s %d" % (b, self.stores[b].n) for b in self.bases)))

    def maybe_checkpoint(self):
        if time.time() - self.last_ckpt >= 60.0 * float(self.cfg["checkpoint_min"]):
            self.save_checkpoint()
            log("checkpoint written (%s; ledger %d)" % (", ".join("%s %d" % (b, self.stores[b].n) for b in self.bases),
                                                         self.ledger.started))

    # ---- stops ----------------------------------------------------------------------------------------
    def _time_or_signal(self):
        if S4._STOP["signal"] is not None:
            return "signal %s" % (S4._STOP["signal"],)
        lim = float(self.cfg["time_limit_min"])
        if lim > 0 and time.time() - self.t_start > 60.0 * lim:
            return "time limit of %g min" % (lim,)
        return None

    def _cut(self, reason):
        """Records a stop by the search's own time limit (review round 1, M3): plan section 6, "if a limit is reached
        the search of that distance is cut, counted and said", and section 5, one further run "with no new candidate".
        The cut is kept in the checkpoint and a later start screens nothing more at this distance.  A signal, a kill
        or a debug stop is not such a cut: it stays resumable (plan section 7).  Returns the reason."""
        if str(reason).startswith("time limit"):
            self.time_cut = str(reason)
        return reason

    def f64_left(self):
        """What is left of the distance's allowance of double-precision evaluations (plan section 2: at most 15,000
        per distance; the passes of earlier runs of part B at this distance are counted too)."""
        return int(self.cfg["f64_allowance"]) - self.ledger.used(self.use_f64)

    def _stop_reason(self):
        reason = self._time_or_signal()
        if reason is not None:
            return reason
        if self.ledger.allowance() <= 0:
            return CAP_STOP
        if self.allowance_ended or self.f64_left() <= 0:
            # no further batch is screened at this distance (plan section 3)
            self.allowance_ended = self.allowance_ended or ALLOWANCE_STOP
            return ALLOWANCE_STOP
        if self.cfg["stop_after"] is not None and self.started_this_call >= int(self.cfg["stop_after"]):
            return "debug stop after %d evaluations" % (int(self.cfg["stop_after"]),)
        return None

    # ---- evaluation: ONE batch, screened and re-evaluated before the next is screened -----------------------
    def _submit(self, basis, fam, sets, metas=None, chains=None, step=None):
        """Evaluates the candidates in batches of cfg['batch'] (256): each batch is counted in the ledger BEFORE its
        screen (write-ahead), screened, and its double-precision re-evaluations are made, before the next batch is
        counted or screened.  A stop due (time, signal, the cap, the allowance of the distance) is raised between two
        batches."""
        metas = metas if metas is not None else [None] * len(sets)
        i = 0
        while i < len(sets):
            reason = self._stop_reason()
            if reason is not None:
                raise Stop(reason)
            k = min(self.batch, len(sets) - i, self.ledger.allowance())
            if self.cfg["stop_after"] is not None:
                k = min(k, int(self.cfg["stop_after"]) - self.started_this_call)
            self._evaluate(basis, fam, sets[i:i + k], metas[i:i + k], None if chains is None else chains[i:i + k], step)
            i += k

    def _evaluate(self, basis, fam, sets, metas, chains, step):
        """Plan section 3 on one batch (see the module docstring).  Stores the batch; raises ScreenDisagreement."""
        cfg = self.cfg
        st = self.states[basis]
        d, T = st.d, st.T
        N = len(sets)
        if N < 1:
            return
        lo_size, hi_size = int(cfg["min_size"]), int(cfg["max_size"])
        for s in sets:
            if not (lo_size <= len(s) <= hi_size):
                raise AssertionError("candidate %r is not a set of %d to %d mechanisms" % (s, lo_size, hi_size))
        nvox = st.nvox
        dm = st.decmask.reshape(-1)
        margin = float(cfg["margin"])
        self.ledger.count(self.use_screen, N)                 # on disk before the screen
        self.started_this_call += N
        dets, obs = S4.dets_obs4(st, sets, hi_size)
        x = encode.encode(dets, d, T, basis)
        t0 = time.time()
        l32 = self.screen.logits(x)                           # synchronous: nothing else is launched meanwhile
        self.timing["screen"] += time.time() - t0
        t0 = time.time()
        flat32 = np.asarray(l32).reshape(N, nvox)
        finite_rows = np.isfinite(flat32).all(axis=1)
        if not finite_rows.all():
            self._screen_stopped = True
            raise ScreenDisagreement(SCREEN_STOP, self._nonfinite_details(basis, fam, sets, flat32, ~finite_rows))
        dec_s = (flat32 >= 0).astype(np.uint8)                # pipeline.threshold: logit >= 0, inclusive
        pre_s, res_s = pipeline.postprocess(dets, dec_s.reshape(N, 4, T, d, d), d, T, basis)
        absd = np.abs(flat32[:, dm].astype(np.float64))       # compared with the margin in double precision
        scr_margin = absd.min(axis=1)
        inm = (absd <= margin).any(axis=1)
        self.timing["postprocess"] += time.time() - t0
        t0 = time.time()
        n_p = len(st.ps)
        base = np.zeros((N, n_p), dtype=np.uint8)
        fin_s = np.zeros((N, n_p), dtype=np.uint8)
        for j, p in enumerate(st.ps):
            base[:, j] = pipeline.pm_decode(st.matchers[p], dets)
            fin_s[:, j] = pre_s ^ pipeline.pm_decode(st.matchers[p], res_s)
        self.timing["matching"] += time.time() - t0
        o = obs.reshape(-1, 1)
        hit_s = ((fin_s != o) & (base == o)).any(axis=1)
        samp = np.array([S4.in_sample(basis, s, cfg["sample_denominator"]) for s in sets], dtype=bool)
        order, cause = K.reevaluation_order([len(s) for s in sets], hit_s.tolist(), inm.tolist(), samp.tolist())
        left = min(self.f64_left(), self.ledger.allowance())
        do, waiting = K.split_by_allowance(order, left)
        R = np.array(sorted(do), dtype=np.int64)
        final = flat32.astype(np.float64)
        dec, pre, res, fin = dec_s, pre_s, res_s, fin_s.copy()
        delta_near = np.full(N, np.nan)
        delta_all = np.full(N, np.nan)
        flips_inside = np.full(N, -1, dtype=np.int32)
        if len(R):
            self.ledger.count(self.use_f64, len(R))           # on disk before the double-precision passes
            t0 = time.time()
            l64 = model.forward_batched(self.net, x[R], mode="f64")
            self.timing["f64"] += time.time() - t0
            cmp = screen_torch.compare_logits(flat32[R], l64, dm, margin, float(cfg["near_threshold"]))
            bad = screen_torch.violations(cmp, float(cfg["delta_near_limit"]), float(cfg["delta_all_limit"]))
            delta_near[R] = cmp["delta_near"]
            delta_all[R] = cmp["delta_all"]
            flips_inside[R] = cmp["flips_inside"]
            if bad.any():
                self._screen_stopped = True
                raise ScreenDisagreement(SCREEN_STOP, self._disagreement(basis, fam, sets, R, bad, cmp, flat32, l64))
            t0 = time.time()
            flat64 = l64.reshape(len(R), nvox)
            final[R] = flat64
            dec64 = (flat64 >= 0).astype(np.uint8)
            pre64, res64 = pipeline.postprocess(dets[R], dec64.reshape(len(R), 4, T, d, d), d, T, basis)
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
        n_off, sym_w, res_w, score = sm.score_parts(st, dets, dec_packed, res)
        flags = np.zeros(N, dtype=np.uint8)
        flags[R] |= FLAG_REEVALUATED
        flags[hit_s] |= FLAG_SCREEN_HIT
        flags[inm] |= FLAG_SCREEN_IN_MARGIN
        flags[samp] |= FLAG_SAMPLE
        if waiting:
            # the allowance of the distance (or the cap of rule 3) ended inside this batch (plan section 3)
            flags[np.array(waiting, dtype=np.int64)] |= FLAG_NOT_REEVALUATED
            flags[:] |= FLAG_INCOMPLETE_BATCH
            for i in waiting:
                self.waiting_by_cause[cause[i]] = int(self.waiting_by_cause.get(cause[i], 0)) + 1
            self.allowance_ended = ALLOWANCE_STOP if self.f64_left() <= 0 else CAP_STOP
            log("d'=%d family %s basis %s: %s inside a batch: %d candidates of the batch are stored as 'screened, not "
                "re-evaluated' (%s); no further batch is screened at this distance"
                % (self.d, fam, basis, self.allowance_ended, len(waiting),
                   json.dumps(dict(collections.Counter(cause[i] for i in waiting)), sort_keys=True)))
        elif self.f64_left() <= 0:
            self.allowance_ended = ALLOWANCE_STOP             # ended exactly at the end of a batch: none waits
        res_d = {"sym_w": sym_w, "obs": obs, "n_dec_on": dec[:, dm].sum(axis=1), "n_off": n_off, "res_w": res_w,
                 "pre_L": pre, "margin": np.abs(fd).min(axis=1), "max_dec": fd.max(axis=1), "score": score, "base": base,
                 "fin": fin, "screen_fin": fin_s, "screen_margin": scr_margin, "flags": flags, "delta_near": delta_near,
                 "delta_all": delta_all, "flips_inside": flips_inside}
        self.timing["record"] += time.time() - t0
        store = self.stores[basis]
        lo = store.n
        store.add(sets, res_d, fam, metas=metas, chains=chains, step=step)
        if self.declog is not None:
            self.declog.append(basis, np.arange(lo, store.n), [S4.digest64(basis, s) for s in sets], dec_packed)
        self.evaluated_this_call += N
        now = time.time()
        if now - self.last_log > 60.0:
            self.last_log = now
            log("d'=%d family %s basis %s: %d evaluated in this family; %d stored in all; ledger %d; double precision %d "
                "of %d at this distance; screen %.0f s, double precision %.0f s, matching %.0f s"
                % (self.d, fam, basis, store.count[fam], sum(self.stores[b].n for b in self.bases), self.ledger.started,
                   self.ledger.used(self.use_f64), int(cfg["f64_allowance"]), self.timing["screen"], self.timing["f64"],
                   self.timing["matching"]))
        self.maybe_checkpoint()

    def _limits(self):
        cfg = self.cfg
        return {"delta_near": float(cfg["delta_near_limit"]), "delta_all": float(cfg["delta_all_limit"]),
                "margin": float(cfg["margin"]), "near": float(cfg["near_threshold"])}

    def _disagreement(self, basis, fam, sets, R, bad, cmp, flat32, l64):
        st = self.states[basis]
        rows = []
        for i in np.flatnonzero(bad)[:20]:
            r = int(R[i])
            rows.append({"basis": basis, "family": fam, "members": list(sets[r]),
                         "delta_near": float(cmp["delta_near"][i]), "delta_all": float(cmp["delta_all"][i]),
                         "flips_outside_the_margin": int(cmp["flips_outside"][i]),
                         "flips_inside_the_margin": int(cmp["flips_inside"][i]),
                         "first_differences": screen_torch.first_differences(
                             flat32[r], l64[i], st.decmask.reshape(-1), float(self.cfg["margin"]), (4, st.T, st.d, st.d))})
        return {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "distance": self.d, "basis": basis,
                "family": fam, "violating_candidates": int(bad.sum()), "candidates": rows, "limits": self._limits(),
                "screen": self.screen.info(), "utc": _now()}

    def _nonfinite_details(self, basis, fam, sets, flat32, bad):
        st = self.states[basis]
        dm = st.decmask.reshape(-1)
        shape = (4, st.T, st.d, st.d)
        rows = []
        for r in np.flatnonzero(bad)[:20]:
            r = int(r)
            nf = ~np.isfinite(flat32[r])
            rows.append({"basis": basis, "family": fam, "members": list(sets[r]),
                         "non_finite_voxels": int(nf.sum()), "non_finite_decisions": int((nf & dm).sum()),
                         "first_voxels": [{"voxel": [int(v) for v in np.unravel_index(int(f), shape)],
                                           "decision": bool(dm[f]), "l32": repr(float(flat32[r, f]))}
                                          for f in np.flatnonzero(nf)[:10]]})
        return {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "distance": self.d, "basis": basis,
                "family": fam,
                "what": ("screen logits that are not finite (NaN or +-inf): my copy in double precision is always finite, "
                         "so they disagree with it; nothing of this batch was used (it was counted in the ledger)"),
                "violating_candidates": int(bad.sum()), "candidates": rows, "limits": self._limits(),
                "screen": self.screen.info(), "utc": _now()}

    # ---- a stream of candidates that does not depend on results (T', A', D') ----------------------------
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
            if store.count[fam] + len(pending) >= budget:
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
                if S4.FAM_NAME[int(store.family[row])] != fam:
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
        return end

    # ---- the families ------------------------------------------------------------------------------------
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
                    yield S4.canonical(r["members"]), (ci, a, b, 0)

        return self.run_stream(basis, "T", stream(), stats), stats

    def find_paths(self, basis):
        """Family A's paths of one basis (cached in <tag>_<basis>_paths.json with a fingerprint): path 1 the exact
        minimum-weight path of the plain Dijkstra at p = 0.006, then the distinct paths of ALL 2,000 randomised runs
        (search4.find_near_min_paths), in increasing order of their original weight, the first 200 kept."""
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
                    log("basis %s: family A' paths read from %s" % (basis, path))
            except Exception:
                res = None
        if res is None:
            log("basis %s: family A': %d edges in the matcher's graph at p=%g; exact Dijkstra, then %d randomised runs"
                % (basis, len(g["keys"]), st.ref_p, params["max_runs"]))
            graph = sm.DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
            try:
                fm = S4.find_near_min_paths(graph, g["w"], seed, params["max_paths"], params["max_runs"],
                                            params["perturbation"], params["rel_tol"],
                                            progress=lambda t: log("basis %s: %s" % (basis, t)))
            except AssertionError as exc:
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
            log("basis %s: family A': W_min %.6f (%d edges); %d runs, %d distinct paths; %d taken (%d at W_min), %d kept, "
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
        end = self.run_stream(basis, "A", S4.family_a_stream4(paths, [int(k) for k in self.cfg["a_sizes"]], stats), stats)
        return end, stats

    def d_domains(self, basis):
        """Family D' of one basis: for each pattern in the plan's order its lexicographic domain (T's own placement
        removed), permuted with rng.permutation of ONE generator numpy default_rng(seed) used pattern after pattern
        (the index permutation of the domain's rows).  Returns (domains, faults per pattern, info); nothing here
        depends on anything evaluated."""
        cases = self.world.cases.get(basis) or []
        placer = self.world.placers[basis]
        seed = seed_of(self.cfg, "D", basis)
        rng = np.random.default_rng(seed)
        domains, faults_of, bboxes = [], [], []
        n_dom = n_t = 0
        for ci, case in enumerate(cases):
            faults = placer.faults(case["members"])
            a_t, b_t, _t_possible = self.world.t_shift(basis, ci)
            lex, had = lex_domain(placer, faults, (0, a_t, b_t))
            perm = rng.permutation(len(lex))
            domains.append([lex[int(i)] for i in perm])
            faults_of.append(faults)
            bboxes.append(pattern_bbox(placer, faults))
            n_dom += len(lex)
            n_t += 1 if had else 0
        self.bboxes[basis] = bboxes
        return domains, faults_of, {"seed": seed, "placements_in_the_domains": int(n_dom), "t_placements_removed": int(n_t),
                                    "patterns_with_an_empty_domain": int(sum(1 for d_ in domains if not d_))}

    def family_d(self, basis):
        cases = self.world.cases.get(basis) or []
        placer = self.world.placers.get(basis)
        stats = K.new_round_robin_stats(len(cases))
        stats.update({"cases": len(cases), "generation_seconds": 0.0,
                      "order": "patterns in session 2's evaluation order (the eight three-fault patterns first); each "
                               "pattern's domain, every (dt, a, b) in lexicographic order with family T's own placement "
                               "removed, permuted with rng.permutation; candidates taken round-robin"})
        self.fstate["D"][basis]["stats"] = stats
        if placer is None or not cases:
            return "candidates exhausted", stats
        store = self.stores[basis]
        t0 = time.time()
        domains, faults_of, info = self.d_domains(basis)
        stats.update(info)
        stats["generation_seconds"] += time.time() - t0
        d_code = S4.FAM_CODE["D"]
        given = set()

        def try_place(ci, pl):
            dt, a, b = pl
            t1 = time.time()
            p = placer.place(faults_of[ci], a, b, dt)
            stats["generation_seconds"] += time.time() - t1
            if not p["possible"]:
                return None, p["reason"]
            return p["members"], None

        def is_duplicate(cand, ci, pl):
            dt, a, b = pl
            if cand in given:
                return True                    # given earlier in this stream by another placement
            row = store.index.get(cand)
            if row is not None:
                replay = (int(store.family[row]) == d_code and int(store.case_idx[row]) == ci
                          and (int(store.place_a[row]), int(store.place_b[row]), int(store.place_dt[row])) == (a, b, dt))
                if not replay:
                    return True                # evaluated before: by T', A', or by another placement of D'
            given.add(cand)
            return False

        def stream():
            for ci, pl, cand in K.round_robin(domains, try_place, is_duplicate, stats):
                yield cand, (ci, pl[1], pl[2], pl[0])

        try:
            end = self.run_stream(basis, "D", stream(), stats)
        finally:
            stats["depth"] = K.depth_summary(stats)       # also when a stop cuts the family (review round 1, m2)
        return end, stats

    def bbox_list(self, basis):
        """The bounding box of every pattern of the basis (pattern_bbox), or None without a placer; computed once
        (also after a resume in which family D' is not run again)."""
        if basis not in self.bboxes:
            placer = self.world.placers.get(basis)
            if placer is None:
                return None
            self.bboxes[basis] = [pattern_bbox(placer, placer.faults(c["members"]))
                                  for c in (self.world.cases.get(basis) or [])]
        return self.bboxes[basis]

    def _b_budget(self, basis):
        """Family B's budget: the plan's, plus what T', A' and D' of the same basis did not use."""
        moved = {}
        for f in ("T", "A", "D"):
            fs = self.fstate[f][basis]
            if not fs.get("done"):
                raise AssertionError("family B starts before family %s of basis %s ended" % (f, basis))
            moved[f] = max(0, int(self.cfg["budgets"][f][basis]) - int(self.stores[basis].count[f]))
        total = int(self.cfg["budgets"]["B"][basis]) + sum(moved.values())
        self.b_budget[basis] = total
        return total, moved

    def family_b(self, basis):
        """As family B of PLAN_SESION_4.md (search4.Search4.family_b), sizes 2 to 4, 500 chains seeded from the
        candidates of the basis with the highest s among T', A' and D' (ties: the smaller decision margin, in double
        precision when re-evaluated and from the screen otherwise, then evaluation order), at most 400 steps."""
        cfg = self.cfg
        st = self.states[basis]
        store = self.stores[basis]
        budget, moved = self._b_budget(basis)
        seed = seed_of(cfg, "B", basis)
        stats = {"budget": budget, "budget_of_the_plan": int(cfg["budgets"]["B"][basis]), "budget_moved_in": moved,
                 "seeds": 0, "max_steps": int(cfg["b_max_steps"]), "steps_completed": 0, "proposals": 0,
                 "no_move_drawn": 0, "duplicates_skipped": 0, "kept_moves": 0,
                 "moves_proposed": {"replace": 0, "add": 0, "remove": 0}, "seed": seed,
                 "chain_generator": "numpy default_rng([%d, chain index])" % (seed,)}
        self.fstate["B"][basis]["stats"] = stats
        n = store.n
        rows = np.flatnonzero(np.isin(store.family[:n], [S4.FAM_CODE[f] for f in ("T", "A", "D")]))
        if len(rows) == 0:
            return "no seed (families T', A' and D' evaluated nothing)", stats
        if budget <= 0 or int(cfg["b_seeds"]) <= 0:
            return "budget used", stats
        order = np.lexsort((rows, store.margin[rows], -store.score[rows]))
        seed_rows = rows[order[:int(cfg["b_seeds"])]]
        nc = len(seed_rows)
        stats["seeds"] = nc
        stats["seed_scores"] = {"max": int(store.score[seed_rows].max()), "min": int(store.score[seed_rows].min())}
        F = [store.key(int(r)) for r in seed_rows]
        S = [int(store.score[int(r)]) for r in seed_rows]
        rngs = [np.random.default_rng([seed, k]) for k in range(nc)]
        b_code = S4.FAM_CODE["B"]
        end = "steps done"
        for step in range(int(cfg["b_max_steps"])):
            if store.count["B"] >= budget:
                end = "budget used"
                break
            props = []
            for k in range(nc):
                G, mv = S4.propose_mutation4(rngs[k], F[k], st.neighbors, int(cfg["min_size"]), int(cfg["max_size"]),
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
                    if not (int(store.family[row]) == b_code and int(store.b_chain[row]) == k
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
        None.  Family A's paths of every basis are built FIRST (they depend on nothing evaluated; their Dijkstra runs
        cannot be interrupted).  ScreenDisagreement, Defect and other exceptions propagate (the caller records them).
        A search that its time limit cut in an earlier start is NOT continued (self.time_cut, from the checkpoint)."""
        if self.time_cut:
            log("the search at d'=%d was cut by its time limit (%s): it is not continued (PLAN_SESION_5.md sections 5 "
                "and 6); nothing is screened" % (self.d, self.time_cut))
            return self.time_cut
        for basis in self.bases:
            if self.fstate["A"][basis].get("done") or int(self.cfg["budgets"]["A"][basis]) <= 0:
                continue
            reason = self._time_or_signal()
            if reason is not None:
                log("family A's paths, basis %s: not built: %s" % (basis, reason))
                return self._cut(reason)
            t0 = time.time()
            self.find_paths(basis)
            self.timing["family_a_paths"] += time.time() - t0
        for fam in K.FAMILIES:
            for basis in self.bases:
                fs = self.fstate[fam][basis]
                if fs.get("done"):
                    log("family %s basis %s: already done (%s; %d evaluated)"
                        % (K.FAM_TEXT[fam], basis, fs.get("end"), self.stores[basis].count[fam]))
                    continue
                reason = self._time_or_signal()
                if reason is None and self.allowance_ended:
                    reason = self.allowance_ended
                if reason is not None:
                    log("family %s basis %s: not started: %s" % (K.FAM_TEXT[fam], basis, reason))
                    fs["end"] = "stopped: " + str(reason)                 # "done" stays False
                    return self._cut(reason)
                log("family %s basis %s: start (%d already evaluated)" % (K.FAM_TEXT[fam], basis,
                                                                         self.stores[basis].count[fam]))
                try:
                    end, stats = getattr(self, "family_" + fam.lower())(basis)
                except Stop as exc:
                    log("family %s basis %s: stopped: %s" % (K.FAM_TEXT[fam], basis, exc.reason))
                    fs["end"] = "stopped: " + str(exc.reason)             # "done" stays False
                    return self._cut(exc.reason)
                fs.update({"done": True, "end": end, "stats": stats})
                log("family %s basis %s: %s; %d evaluated" % (K.FAM_TEXT[fam], basis, end, self.stores[basis].count[fam]))
                self.save_checkpoint()
                if self.allowance_ended:
                    # the allowance ended exactly as this family ended: no further batch is screened at this distance
                    return self.allowance_ended
        return None

    # ---- after the families: hits, the list, the checks of the plan ------------------------------------------
    def flags_of(self, basis):
        """search_multi.classify on the stored outcomes, with the plan's definition of a hit: IN DOUBLE PRECISION
        (a candidate that was not re-evaluated is never a hit; its screen outcome is kept apart)."""
        s = self.stores[basis]
        n = s.n
        fl = sm.classify(s.obs[:n], s.base[:n], s.fin[:n])
        ree = (s.flags[:n] & FLAG_REEVALUATED) > 0
        fl["reevaluated"] = ree
        fl["screen_hit_not_reevaluated"] = fl["hit"] & ~ree
        fl["hit_p"] = fl["hit_p"] & ree[:, None]
        fl["hit"] = fl["hit_p"].any(axis=1)
        fl["pm_fail_p"] = ~fl["base_ok"]
        fl["pm_fail"] = fl["pm_fail_p"].any(axis=1)
        fl["complete_batch"] = (s.flags[:n] & FLAG_INCOMPLETE_BATCH) == 0
        return fl

    def hit_rows(self, basis):
        return np.flatnonzero(self.flags_of(basis)["hit"])

    def verify_two_paths(self, basis, list_rows):
        """Two independent paths (DEM XOR against fault injection, circuit.verify_two_paths) on 200 evaluated
        candidates drawn with numpy default_rng(seed 20261121 + 100 d' + 40/41) and on every hit of the list."""
        cfg = self.cfg
        st = self.states[basis]
        store = self.stores[basis]
        n = store.n
        if n == 0 or int(cfg["two_path_sample"]) <= 0:
            return {"checked": 0}
        seed = seed_of(cfg, "TWO_PATH", basis)
        k = min(int(cfg["two_path_sample"]), n)
        sample = set(int(r) for r in np.random.default_rng(seed).choice(n, size=k, replace=False))
        hits = [int(r) for r in list_rows]
        rows = sorted(sample | set(hits))
        t0 = time.time()
        try:
            checked = circuit.verify_two_paths(st.circuits[st.ref_p], st.ref, [list(store.key(r)) for r in rows],
                                               injector=st.injector())
        except AssertionError as exc:
            raise Defect("basis %s: TWO-PATH CHECK FAILED: %s" % (basis, str(exc)[:2000]))
        return {"passed": True, "checked": int(checked), "sample": k, "hits_checked": len(hits),
                "hit_records_checked": hits, "seconds": time.time() - t0, "seed": seed,
                "how": "%d drawn with numpy default_rng(%d) + every hit of the list" % (k, seed)}

    def verify_family_d(self, basis, list_rows):
        """Family D's fault-injection check: a seeded sample of 500 evaluated placements (numpy default_rng, seed
        20261121 + 100 d' + 30/31) and every hit of family D' on the list are placed again and their image faults
        injected together into the noiseless circuit (search4.check_placement).  A failure is a defect."""
        cfg = self.cfg
        store = self.stores[basis]
        n = store.n
        rows_d = np.flatnonzero(store.family[:n] == S4.FAM_CODE["D"])
        if len(rows_d) == 0:
            return {"checked": 0}
        placer = self.world.placers[basis]
        frame = self.world.frames[basis]
        st = self.states[basis]
        seed = seed_of(cfg, "D_CHECK", basis)
        k = min(int(cfg["d_check_sample"]), len(rows_d))
        sample = set(int(r) for r in rows_d[np.random.default_rng(seed).choice(len(rows_d), size=k, replace=False)])
        hits = set(int(r) for r in np.intersect1d(rows_d, np.asarray(list(list_rows), dtype=np.int64)))
        rows = sorted(sample | hits)
        cases = self.world.cases[basis]
        t0 = time.time()
        for r in rows:
            case = cases[int(store.case_idx[r])]
            S4.check_placement(placer, frame, st, case, store.place_a[r], store.place_b[r], store.place_dt[r],
                               store.key(r), "record %d" % (r,))
        return {"passed": True, "checked": len(rows), "sample": k, "hits_checked": len(hits),
                "hit_records_checked": sorted(hits), "seed": seed, "seconds": time.time() - t0}


# ----------------------------------------------------------------------------
# reports of one distance
# ----------------------------------------------------------------------------

def hit_records(search):
    """{basis: [record of every hit, in evaluation order]} (members, family, pattern and placement, per p, margin,
    flags, Delta, and for T' and D' the time shift and the distance from the nearest boundary)."""
    out = {}
    extent = 2 * int(search.d)
    for b in search.bases:
        s = search.stores[b]
        st = search.states[b]
        fl = search.flags_of(b)
        cases = search.world.cases.get(b) or []
        bboxes = search.bbox_list(b)
        lst = []
        for r in np.flatnonzero(fl["hit"]):
            r = int(r)
            fam = S4.FAM_NAME[int(s.family[r])]
            item = {"distance": int(search.d), "basis": b, "record": r, "family": fam, "members": list(s.key(r)),
                    "n_faults": len(s.key(r)), "symptom_weight": int(s.sym_w[r]), "obs": int(s.obs[r]),
                    "residual_weight": int(s.res_w[r]), "pre_L": int(s.pre_L[r]), "score_s": int(s.score[r]),
                    "margin_f64": float(s.margin[r]), "reevaluated": bool(s.flags[r] & FLAG_REEVALUATED),
                    "delta_near": float(s.delta_near[r]), "delta_all": float(s.delta_all[r]),
                    "per_p": dict((pk(p), {"pymatching_alone_correct": bool(fl["base_ok"][r, j]),
                                           "pipeline_f64_correct": bool(fl["ok"][r, j]), "HIT": bool(fl["hit_p"][r, j])})
                                  for j, p in enumerate(st.ps))}
            if fam in ("T", "D") and int(s.case_idx[r]) >= 0:
                ci = int(s.case_idx[r])
                item["case"] = cases[ci]["id"]
                item["placement"] = {"a": int(s.place_a[r]), "b": int(s.place_b[r]), "dt": int(s.place_dt[r])}
                if bboxes is not None:
                    item["boundary_distance"] = boundary_distance(bboxes[ci], s.place_a[r], s.place_b[r], extent)
            if fam == "B":
                item["b_chain"], item["b_step"] = int(s.b_chain[r]), int(s.b_step[r])
            lst.append(item)
        out[b] = lst
    return out


def pm_fail_records(search):
    """Plan section 3: EVERY candidate on which PyMatching alone fails at some p -- both fail, or PyMatching alone
    fails and the pipeline is right -- with its members.  The pipeline's outcome comes from double precision when the
    candidate was re-evaluated and from the screen otherwise (said per record)."""
    out = {}
    for b in search.bases:
        s = search.stores[b]
        st = search.states[b]
        fl = search.flags_of(b)
        lst = []
        for r in np.flatnonzero(fl["pm_fail"]):
            r = int(r)
            ree = bool(s.flags[r] & FLAG_REEVALUATED)
            lst.append({"distance": int(search.d), "basis": b, "record": r, "family": S4.FAM_NAME[int(s.family[r])],
                        "members": list(s.key(r)), "n_faults": len(s.key(r)), "symptom_weight": int(s.sym_w[r]),
                        "obs": int(s.obs[r]), "residual_weight": int(s.res_w[r]), "margin": float(s.margin[r]),
                        "pipeline_outcome_from": "double precision" if ree else "the 32-bit screen (not re-evaluated)",
                        "per_p": dict((pk(p), {"pymatching_alone_correct": bool(fl["base_ok"][r, j]),
                                               "pipeline_correct": bool(fl["ok"][r, j]),
                                               "both_fail": bool(fl["both_p"][r, j]),
                                               "pymatching_alone_fails_pipeline_right": bool(
                                                   (not fl["base_ok"][r, j]) and fl["ok"][r, j])})
                                      for j, p in enumerate(st.ps))})
        out[b] = lst
    return out


def write_list_for_nvidia(search, lists):
    """The syndromes of the hits of the LIST for reference_dump.py --shots-file --no-zero-row and confirm_hits.py
    (session 4's format): hit rows ONLY, every basis with hits has n_rows = max(256, hits of a basis) rows (row r is
    hit r mod k, the hits in the order of the list of that basis).  Returns the meta dict, or None without hits."""
    cfg = search.cfg
    bases = [b for b in search.bases if lists.get(b)]
    if not bases:
        return None
    _b, n_rows, passes = K.nvidia_rows(dict((b, len(lists[b])) for b in bases), int(cfg["nvidia_min_rows"]), len(cfg["ps"]))
    arrays = {"bases": np.array(bases)}
    meta = {"bases": bases, "n_rows": n_rows, "model": "fast", "distance": int(cfg["d"]), "rounds": int(cfg["T"]),
            "hits_per_basis": {}, "hits_sent_per_basis": {}, "truncated": {}, "rows": {},
            "ledger_passes_to_reserve": passes,
            "note": "hit rows only (no zero syndrome, no calibration row); row r of a basis is hit r mod k of the list "
                    "of that basis (plan section 4: the first 300 hits, fewest faults first, then evaluation order); "
                    "'record' is the hit's record in the search; 'truncated' is always false here: the hits beyond the "
                    "list are not on the list and are counted in <tag>_list.json"}
    for b in bases:
        st = search.states[b]
        recs = [int(h["record"]) for h in lists[b]]
        sets = [tuple(h["members"]) for h in lists[b]]
        dets, obs = S4.dets_obs4(st, sets, int(cfg["max_size"]))
        idx = np.arange(n_rows) % len(sets)
        arrays["dets_" + b] = np.ascontiguousarray(dets[idx])
        arrays["obs_" + b] = np.ascontiguousarray(obs[idx].reshape(-1, 1))
        arrays["row_record_" + b] = np.asarray(recs, dtype=np.int64)[idx]
        meta["hits_per_basis"][b] = len(sets)
        meta["hits_sent_per_basis"][b] = len(sets)
        meta["truncated"][b] = False
        meta["rows"][b] = [{"record": int(h["record"]), "members": list(h["members"]), "family": h["family"]}
                           for h in lists[b]]
    path = os.path.join(search.out, "%s_hits_for_nvidia.npz" % (search.tag,))
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)
    meta["file"] = os.path.basename(path)
    meta["file_sha256"] = sha256_file(path)
    write_json(os.path.join(search.out, "%s_hits_for_nvidia.json" % (search.tag,)), meta)
    return dict((k, meta[k]) for k in ("file", "file_sha256", "bases", "n_rows", "hits_per_basis", "ledger_passes_to_reserve"))


def _hist(values):
    c = collections.Counter(int(v) for v in values)
    return dict((str(k), int(c[k])) for k in sorted(c))


def family_report(search, basis, fl):
    """Plan section 5 for one basis: candidates per family and weight, hits, the fraction of candidates that are
    hits by weight over COMPLETED batches, and for D' the candidates and the hits by time shift and by distance from
    the nearest boundary."""
    s = search.stores[basis]
    n = s.n
    sizes = (s.members[:n] >= 0).sum(axis=1)
    comp = fl["complete_batch"]
    out = {}
    for f in K.FAMILIES:
        m = s.family[:n] == S4.FAM_CODE[f]
        r = {"evaluated": int(m.sum()), "hits": int((fl["hit"] & m).sum()), "by_weight": {}, "hits_by_weight": {},
             "in_completed_batches": int((m & comp).sum()), "hit_fraction_by_weight_over_completed_batches": {},
             "reevaluated": int((fl["reevaluated"] & m).sum()),
             "screened_not_reevaluated": int((((s.flags[:n] & FLAG_NOT_REEVALUATED) > 0) & m).sum()),
             "pymatching_alone_fails": int((fl["pm_fail"] & m).sum()), "both_fail": int((fl["both"] & m).sum()),
             "delta_near": screen_torch.delta_summary(s.delta_near[:n][m]),
             "delta_all": screen_torch.delta_summary(s.delta_all[:n][m])}
        for k in range(int(search.cfg["min_size"]), int(search.cfg["max_size"]) + 1):
            mk = m & (sizes == k)
            den = int((mk & comp).sum())
            num = int((mk & comp & fl["hit"]).sum())
            r["by_weight"][str(k)] = int(mk.sum())
            r["hits_by_weight"][str(k)] = int((mk & fl["hit"]).sum())
            r["hit_fraction_by_weight_over_completed_batches"][str(k)] = {
                "hits": num, "candidates": den, "fraction": (float(num) / den) if den else None}
        if f == "D" and int(m.sum()) > 0:
            bboxes = search.bbox_list(basis)
            rows = np.flatnonzero(m)
            hit_rows = np.flatnonzero(m & fl["hit"])
            r["by_time_shift"] = {"candidates": _hist(s.place_dt[rows]), "hits": _hist(s.place_dt[hit_rows])}
            if bboxes is not None:
                ext = 2 * int(search.d)
                bd = lambda rr: [boundary_distance(bboxes[int(s.case_idx[q])], s.place_a[q], s.place_b[q], ext) for q in rr]
                r["by_distance_from_the_nearest_boundary"] = {
                    "candidates": _hist(bd(rows)), "hits": _hist(bd(hit_rows)),
                    "unit": "circuit.py's coordinates (one data-qubit step = 2); the smallest distance from a qubit the "
                            "placed pattern's Pauli products act on to an edge of the patch"}
        out[f] = r
    return out


def screen_report(search):
    """The screen's re-evaluation counts and the distribution of Delta_near and Delta_all (plan section 5)."""
    out = S4.screen_report(search)
    out["statement"] = ("a candidate decided by the screen alone has every decision with |logit_32| > the margin; that it "
                        "is not a hit in double precision rests on the measured Delta (limits 1e-3 near the threshold, "
                        "0.01 over all decisions, checked on every re-evaluated candidate), not on a proof "
                        "(PLAN_SESION_4.md section 2, PLAN_SESION_5.md section 3)")
    nre = 0
    for b in search.bases:
        s = search.stores[b]
        k = int(((s.flags[:s.n] & FLAG_NOT_REEVALUATED) > 0).sum())
        out["bases"][b]["screened_not_reevaluated"] = k
        out["bases"][b]["screen_hits_not_reevaluated (not hits)"] = int(search.flags_of(b)["screen_hit_not_reevaluated"].sum())
        nre += k
    out["screened_not_reevaluated"] = {"total": nre, "by_cause": dict(search.waiting_by_cause),
                                       "allowance_ended": search.allowance_ended}
    return out


def _fill_summary(search, summary, stop_reason):
    cfg = search.cfg
    all_ended = all(search.fstate[f][b].get("done") for f in K.FAMILIES for b in search.bases)
    cap_reached = (stop_reason == CAP_STOP) or search.ledger.allowance() <= 0
    allowance_cut = bool(search.allowance_ended) and not all_ended
    # the search of this distance ENDED (nothing more is screened here, in this run or a later one): every family
    # ended, or the allowance of the distance ended (plan section 3), or the cap of rule 3 was reached
    ended = all_ended or bool(search.allowance_ended) or cap_reached
    cut = None
    if not all_ended:
        cut = stop_reason or search.allowance_ended or "the search did not end"
    summary.update({"finished": bool(ended), "stop_reason": stop_reason, "all_families_ended": bool(all_ended),
                    "cap_reached": bool(cap_reached), "allowance_ended": search.allowance_ended,
                    "allowance_cut": bool(allowance_cut), "cut": cut, "time_cut": search.time_cut,
                    "families": {}, "bases": {}, "path_finder": {}})
    margin = float(cfg["margin"])
    for f in K.FAMILIES:
        summary["families"][f] = {}
        for b in search.bases:
            fs = search.fstate[f][b]
            bud = search.b_budget.get(b) if f == "B" else int(cfg["budgets"][f][b])
            ev = search.stores[b].count[f]
            summary["families"][f][b] = {"budget": bud, "evaluated": int(ev),
                                         "unused": None if bud is None else int(bud) - int(ev), "done": bool(fs.get("done")),
                                         "end": fs.get("end"), "stats": fs.get("stats"),
                                         "seed": seed_of(cfg, f, b) if f in ("A", "B", "D") else None}
    for b in search.bases:
        st = search.states[b]
        s = search.stores[b]
        n = s.n
        fl = search.flags_of(b)
        inside = s.margin[:n] <= margin
        r = {"num_mechanisms": st.n_mech, "num_detectors": st.ndet, "circuit_sha256": st.circuit_sha256,
             "evaluated": int(n), "hits_any_p": int(fl["hit"].sum()), "both_fail_any_p": int(fl["both"].sum()),
             "pymatching_alone_fails_any_p": int(fl["pm_fail"].sum()), "inside_margin": int(inside.sum()),
             "in_completed_batches": int(fl["complete_batch"].sum()),
             "per_family": family_report(search, b, fl), "per_p": {}}
        for j, p in enumerate(st.ps):
            r["per_p"][pk(p)] = {"pymatching_alone_failures": int((~fl["base_ok"][:, j]).sum()),
                                 "pipeline_failures": int((~fl["ok"][:, j]).sum()),
                                 "HITS (in double precision: pipeline fails, PyMatching alone succeeds)": int(fl["hit_p"][:, j].sum()),
                                 "both_fail": int(fl["both_p"][:, j].sum())}
        if n:
            r["score_s"] = {"max": int(s.score[:n].max()), "min": int(s.score[:n].min()), "mean": float(s.score[:n].mean())}
            r["smallest_margin"] = float(s.margin[:n].min())
            hr = np.flatnonzero(fl["hit"])
            r["smallest_margin_of_a_hit"] = float(s.margin[hr].min()) if len(hr) else None
        summary["bases"][b] = r
        pf = search.paths.get(b)
        if pf:
            summary["path_finder"][b] = dict((k, v) for k, v in pf.items() if k not in ("kept", "fingerprint"))
    summary["evaluated_total"] = int(sum(search.stores[b].n for b in search.bases))
    summary["evaluated_in_this_run"] = int(search.evaluated_this_call)
    summary["ledger"] = search.ledger.report()
    summary["f64_allowance"] = {"allowance": int(cfg["f64_allowance"]), "used_at_this_distance": search.ledger.used(search.use_f64),
                                "used_in_this_run": search.ledger.used(search.use_f64, with_prior=False),
                                "left": search.f64_left()}
    summary["passes_counted_apart"] = search.passes.counts()
    summary["timing"] = dict(search.timing)
    summary["screen_report"] = screen_report(search)
    summary["hits_total"] = int(sum(summary["bases"][b]["hits_any_p"] for b in search.bases))


def write_text_summary(path, s):
    L = ["SESSION 5, PART B: THE FAST MODEL'S SEARCH AT d' = %s (PLAN_SESION_5.md sections 2-3) -- %s" % (s.get("distance"),
                                                                                                         s.get("tag"))]
    L.append("exit code %s; ended: %s; stop reason: %s; all families ended: %s; the allowance of the distance ended: %s; "
             "cap of rule 3 reached: %s; cut by its time limit (never continued): %s"
             % (s.get("exit_code"), s.get("finished"), s.get("stop_reason"), s.get("all_families_ended"),
                s.get("allowance_ended"), s.get("cap_reached"), s.get("time_cut")))
    L.append("numbers as the plan fixes them: %s%s" % (s.get("numbers_as_planned"), "" if s.get("numbers_as_planned") else
                                                       "  (differs in: %s)" % (", ".join(s.get("differences_from_plan") or []),)))
    L.append("weights SHA-256: %s; margin %s; start: %s" % (s.get("weights_sha256"), s.get("margin"), s.get("resume")))
    led = s.get("ledger") or {}
    L.append("rule 3 (Fast model): prior %s, started in this run %s, allowance left %s; double precision at this distance: %s"
             % (led.get("prior_evaluations"), led.get("evaluations_started"), led.get("allowance_left"),
                json.dumps(s.get("f64_allowance"), sort_keys=True)))
    for b, z in sorted((s.get("zero_syndrome") or {}).items() if isinstance(s.get("zero_syndrome"), dict) else []):
        L.append("stop rule 2, basis %s: decisions equal to 1 on the zero syndrome: my copy %s, the port %s"
                 % (b, ((z or {}).get("my_copy_f64") or {}).get("n_decisions_on"), ((z or {}).get("port") or {}).get("n_decisions_on")))
    for f in K.FAMILIES:
        for b, fs in sorted(((s.get("families") or {}).get(f) or {}).items()):
            L.append("family %s basis %s: %s of budget %s evaluated (%s)" % (K.FAM_TEXT[f], b, fs.get("evaluated"),
                                                                             fs.get("budget"), fs.get("end")))
    for b, r in sorted((s.get("bases") or {}).items()):
        L.append("basis %s: %s evaluated; HITS %s; PyMatching alone fails %s (both fail %s); inside the margin %s"
                 % (b, r.get("evaluated"), r.get("hits_any_p"), r.get("pymatching_alone_fails_any_p"),
                    r.get("both_fail_any_p"), r.get("inside_margin")))
    sc = s.get("screen_report") or {}
    L.append("screen: re-evaluated %s (screen hits %s, inside the margin %s, 1 %% sample %s); screened, not re-evaluated: "
             "%s; Delta_near largest %s, Delta_all largest %s"
             % ((sc.get("total") or {}).get("reevaluated"), (sc.get("total") or {}).get("screen_hit"),
                (sc.get("total") or {}).get("screen_decision_inside_the_margin"),
                (sc.get("total") or {}).get("sample_1_percent"), json.dumps(sc.get("screened_not_reevaluated"), sort_keys=True),
                (sc.get("delta_near") or {}).get("largest"), (sc.get("delta_all") or {}).get("largest")))
    L.append("HITS IN ALL: %s; on the list of section 4: %s (each is only a candidate for a certified set: rule 4 asks for "
             "the demonstration)" % (s.get("hits_total"), json.dumps((s.get("list") or {}).get("per_basis"), sort_keys=True)))
    if s.get("error"):
        L.append("ERROR: %s" % (s["error"],))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return L


# ----------------------------------------------------------------------------
# the port check of one distance (step 01)
# ----------------------------------------------------------------------------

def port_check_inputs5(st, seed, shots=K.PORT_CHECK_SHOTS, n_sets=K.PORT_CHECK_SETS, min_size=K.MIN_SIZE,
                       max_size=K.MAX_SIZE):
    """The inputs of one basis (plan section 3): 100 shots sampled from the circuit at p = 0.006, 100 at p = 0.003
    (Stim's detector sampler, seeds 10 seed + 1 and 10 seed + 2), 99 symptoms of 2 to 4 random mechanisms (numpy
    default_rng(seed): the size uniform in 2..4, then the members without repetition) and the zero syndrome.  Returns
    (dets (N, ndet) uint8, kinds [str])."""
    rng = np.random.default_rng(int(seed))
    parts, kinds = [], []
    for j, p in enumerate(K.PS):
        if p not in st.circuits:
            raise ValueError("the state has no circuit at p=%g" % (p,))
        dd, _oo = st.circuits[p].compile_detector_sampler(seed=10 * int(seed) + j + 1).sample(
            int(shots), separate_observables=True)
        parts.append(np.asarray(dd, dtype=np.uint8))
        kinds += ["shot p=%g" % (p,)] * int(shots)
    sets = []
    for _ in range(int(n_sets)):
        k = min(int(rng.integers(int(min_size), int(max_size) + 1)), st.n_mech)
        sets.append(tuple(sorted(int(v) for v in rng.choice(st.n_mech, size=k, replace=False))))
    if sets:
        dd, _oo = S4.dets_obs4(st, sets, max_size)
        parts.append(dd)
        kinds += ["set of %d" % (len(s),) for s in sets]
    parts.append(np.zeros((1, st.ndet), dtype=np.uint8))
    kinds.append("zero syndrome")
    return np.concatenate(parts, axis=0), kinds


def port_check5(net, screen, d, ledger, states=None, cfg=None, out_path=None):
    """The port check of ONE distance (plan section 3): the port against my copy on 300 inputs per basis, with the
    limits of the search (Delta_near <= 1e-3, Delta_all <= 0.01, no decision that differs while its screen logit is
    outside the Fast margin, no screen logit that is not finite).  Both passes of every input are counted in the
    ledger (uses port_check_screen_d<d> and port_check_f64_d<d>) BEFORE they are made.  Returns the report."""
    d = int(d)
    cfg = cfg or make_config(d, out="unused", ledger_path="unused", passes_path="unused")
    if states is None:
        states = dict((b, S4.build_state(d, int(cfg["T"]), b, cfg["ps"], cfg["ref_p"])) for b in cfg["bases"])
    margin = float(cfg["margin"])
    report = {"plan": "PLAN_SESION_5.md section 3, the port check at d' = %d" % (d,), "distance": d, "passed": True,
              "margin": margin, "limits": {"delta_near": float(cfg["delta_near_limit"]),
                                           "delta_all": float(cfg["delta_all_limit"]), "near": float(cfg["near_threshold"])},
              "screen": screen.info(), "bases": {}, "started_utc": _now()}
    for basis in [b for b in K.BASES if b in states]:
        st = states[basis]
        t0 = time.time()
        seed = seed_of(cfg, "PORT_CHECK", basis)
        dets, kinds = port_check_inputs5(st, seed, min_size=int(cfg["min_size"]), max_size=int(cfg["max_size"]))
        x = encode.encode(dets, st.d, st.T, basis)
        ledger.count(K.use_key("port_check_screen", d), len(dets))
        l32 = screen.logits(x)
        t1 = time.time()
        ledger.count(K.use_key("port_check_f64", d), len(dets))
        l64 = model.forward_batched(net, x, mode="f64")
        dm = st.decmask.reshape(-1)
        nonfinite = int((~np.isfinite(np.asarray(l32))).sum())
        cmp = screen_torch.compare_logits(l32, l64, dm, margin, float(cfg["near_threshold"]))
        bad = screen_torch.violations(cmp, float(cfg["delta_near_limit"]), float(cfg["delta_all_limit"]))
        b = {"inputs": int(len(dets)), "seed": seed, "circuit_sha256": st.circuit_sha256, "num_mechanisms": st.n_mech,
             "delta_near": screen_torch.delta_summary(cmp["delta_near"]),
             "delta_all": screen_torch.delta_summary(cmp["delta_all"]),
             "decisions_differing_outside_the_margin": int(cmp["flips_outside"].sum()),
             "decisions_differing_inside_the_margin": int(cmp["flips_inside"].sum()),
             "inputs_with_a_screen_decision_inside_the_margin": int(cmp["in_margin32"].sum()),
             "non_finite_screen_logits": nonfinite, "inputs_violating_a_limit": int(bad.sum()),
             "kinds": dict(collections.Counter(k.split(" of ")[0] if k.startswith("set") else k for k in kinds)),
             "seconds_screen": t1 - t0, "seconds_my_copy": time.time() - t1,
             "violations": [{"input": int(i), "kind": kinds[int(i)], "delta_near": float(cmp["delta_near"][i]),
                             "delta_all": float(cmp["delta_all"][i]), "flips_outside": int(cmp["flips_outside"][i]),
                             "first_differences": screen_torch.first_differences(
                                 l32[int(i)], l64[int(i)], dm, margin, (4, st.T, st.d, st.d))}
                            for i in np.flatnonzero(bad)[:20]]}
        zero = len(kinds) - 1
        b["zero_syndrome_decisions_on"] = {"screen": int((np.asarray(l32).reshape(len(kinds), -1)[zero][dm] >= 0).sum()),
                                           "my_copy_f64": int((l64.reshape(len(kinds), -1)[zero][dm] >= 0).sum())}
        report["bases"][basis] = b
        if bad.any() or nonfinite > 0:
            report["passed"] = False
        log("port check d'=%d basis %s: %d inputs; largest Delta_near %s, Delta_all %s; %d inputs violate a limit; %d "
            "screen logits not finite" % (d, basis, len(dets), b["delta_near"]["largest"], b["delta_all"]["largest"],
                                          int(bad.sum()), nonfinite))
    report["finished_utc"] = _now()
    report["statement"] = "the screen's soundness rests on measured differences, not on a proof"
    if out_path:
        write_json(out_path, report)
    return report


# ----------------------------------------------------------------------------
# the whole search step of one distance
# ----------------------------------------------------------------------------

def load_hits(out, d):
    return read_json(os.path.join(search_dir(out, d), "%s_hits.json" % (tag_of(d),)))["hits"]


def run_search5(net, screen, cfg):
    """PLAN_SESION_5.md sections 2 and 3 at cfg['d'] on the loaded Fast network (model.load_net) and its port
    (screen_torch.TorchScreen).  Returns (exit code, summary).  See the module docstring for the exit codes.  Outputs
    in cfg['out']: <tag>_summary.json, <tag>_SUMMARY.txt, <tag>_hits.json, <tag>_list.json, <tag>_pm_fail.json,
    <tag>_hits_for_nvidia.npz/.json (only with hits), <tag>_flagged.csv, <tag>_checkpoint.npz, <tag>_<B>_paths.json,
    <tag>_family_t.json, <tag>_<B>_decisions.<run>.bin, <tag>_SCREEN_DISAGREES.json or <tag>_DEFECT.json."""
    t_begin = time.time()
    try:
        total_budget = validate_config(cfg)
    except ValueError as exc:
        return EXIT_USAGE, {"error": str(exc)}
    out, tag, d = cfg["out"], cfg["tag"], int(cfg["d"])
    os.makedirs(out, exist_ok=True)
    code_fp = code_fp5()
    diffs = differences_from_plan(cfg)
    summary_path = os.path.join(out, "%s_summary.json" % (tag,))
    text_path = os.path.join(out, "%s_SUMMARY.txt" % (tag,))
    summary = {"tag": tag, "distance": d, "plan": "PLAN_SESION_5.md sections 2-3", "numbers_as_planned": not diffs,
               "differences_from_plan": diffs, "configuration": dict((k, cfg[k]) for k in _PLAN_KEYS),
               "seeds": dict((w, dict((b, seed_of(cfg, w, b)) for b in cfg["bases"])) for w in sorted(cfg["seed_offsets"])),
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
        ledger, prior_info = open_ledger(cfg, net.sha256)
    except (InputError, RuntimeError) as exc:
        return finish(EXIT_USAGE, error="refused: %s" % (exc,))
    summary["input_sha256"] = inputs["input_sha256"]
    summary["prior_info"] = prior_info
    summary["cases"] = {"total": len(inputs["cases"]),
                        "per_basis": dict((b, sum(1 for c in inputs["cases"] if c["basis"] == b)) for b in cfg["bases"])}
    passes = S4.PassCounter(cfg["passes_path"])
    # ---- stop rule 2 at the start of the distance: my copy in double precision and the port (counted apart) ------
    if cfg["check_rule2"]:
        mine_fires = port_fires = port_bad = False
        for basis in cfg["bases"]:
            z = S4.zero_syndrome4(net, screen, d, cfg["T"], basis)
            passes.add("rule2_zero_syndrome_f64_d%d" % (d,), 1)
            passes.add("rule2_zero_syndrome_port_d%d" % (d,), 1)
            summary["zero_syndrome"][basis] = z
            mine_fires = mine_fires or int(z["my_copy_f64"]["n_decisions_on"]) > 0
            port_fires = port_fires or int(z["port"]["n_decisions_on"]) > 0
            port_bad = port_bad or int(z.get("port_non_finite") or 0) > 0
        passes.save()
        summary["rule2_violated"] = bool(mine_fires or (port_fires and not port_bad))
        if summary["rule2_violated"]:
            return finish(EXIT_RULE2, stop_reason="STOP RULE 2: the zero syndrome produces a correction (my copy or the "
                                                  "port) at d' = %d; nothing was searched at this distance" % (d,))
        if port_bad:
            det = {"message": SCREEN_STOP, "exit_code": EXIT_SCREEN_DISAGREES, "when": "stop rule 2, before the search",
                   "what": "the port gives screen logits that are not finite on the zero syndrome (my copy is finite)",
                   "candidates": [dict(basis=b, zero_syndrome_port=summary["zero_syndrome"][b]["port"])
                                  for b in cfg["bases"] if summary["zero_syndrome"][b].get("port_non_finite")],
                   "screen": screen.info(), "utc": _now()}
            write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)), det)
            return finish(EXIT_SCREEN_DISAGREES, error=SCREEN_STOP, disagreement=det,
                          stop_reason="the port's zero-syndrome logits are not finite; nothing was searched")
    else:
        summary["zero_syndrome"] = "NOT CHECKED (self-check configuration)"
    # ---- circuits, frames, tables, family T and its checks, before any candidate ------------------------------
    world = World5(cfg, inputs["cases"])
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
            if int(cfg["budgets"]["T"][b]) != len(world.cases[b]):
                return finish(EXIT_USAGE, error="basis %s: the budget of T' (%s) is not the %d patterns"
                                                % (b, cfg["budgets"]["T"][b], len(world.cases[b])))
    # ---- the checkpoint -----------------------------------------------------------------------------------------
    search = Search5(net, screen, cfg, world, code_fp, ledger, passes)
    search.t_start = t_begin
    try:
        summary["resume"] = search.open()
    except (InputError, RuntimeError) as exc:
        return finish(EXIT_USAGE, error="refused: %s" % (exc,))
    summary["checkpoint_fingerprint"] = search.fingerprint
    summary["batch"] = search.batch
    write_json(summary_path, summary)
    stage = "the families"
    try:
        try:
            stop_reason = search.run()
        except ScreenDisagreement as exc:
            search._screen_stopped = True
            try:
                search.save_checkpoint(stopped_by=SCREEN_STOP)
            except Exception as exc2:
                log("the checkpoint could not be marked after exit 15 (%r): the older one is moved aside" % (exc2,))
                try:
                    if os.path.isfile(search.ckpt_path):
                        os.replace(search.ckpt_path, search.ckpt_path + ".exit15_not_resumable")
                except Exception as exc3:
                    log("the older checkpoint could not be moved aside: %r" % (exc3,))
            try:
                write_json(os.path.join(out, "%s_SCREEN_DISAGREES.json" % (tag,)), exc.details)
                log(SCREEN_STOP + ": " + json.dumps(exc.details.get("candidates", [])[:1], default=S4._jsonable)[:2000])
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
        lists, beyond = {}, {}
        for b in search.bases:
            lists[b] = K.first_hits(hits[b], int(cfg["list_limit"]))
            beyond[b] = len(hits[b]) - len(lists[b])
        merged, _bey = K.distance_list(hits, int(cfg["list_limit"]))
        summary["list"] = {"limit": int(cfg["list_limit"]), "per_basis": dict((b, len(lists[b])) for b in search.bases),
                           "hits_beyond_the_list": beyond, "total": len(merged)}
        write_json(os.path.join(out, "%s_hits.json" % (tag,)),
                   {"distance": d, "hits_total": summary["hits_total"], "hits": hits,
                    "per_basis": dict((b, len(v)) for b, v in hits.items())})
        write_json(os.path.join(out, "%s_list.json" % (tag,)),
                   {"distance": d, "plan": "PLAN_SESION_5.md section 4: per distance and basis the first %d hits, fewest "
                                           "faults first, then evaluation order" % (int(cfg["list_limit"]),),
                    "limit": int(cfg["list_limit"]), "per_basis": lists, "merged_order": [K.hit_id(d, h) for h in merged],
                    "hits_beyond_the_list": beyond, "search_ended": summary["finished"], "search_cut": summary["cut"]})
        pmf = pm_fail_records(search)
        write_json(os.path.join(out, "%s_pm_fail.json" % (tag,)),
                   {"distance": d, "what": "every candidate on which PyMatching alone fails at some p (both fail, or "
                                           "PyMatching alone fails and the pipeline is right), with its members",
                    "per_basis": dict((b, len(v)) for b, v in pmf.items()), "candidates": pmf})
        summary["pm_fail_total"] = int(sum(len(v) for v in pmf.values()))
        S4.write_flagged_csv(search, os.path.join(out, "%s_flagged.csv" % (tag,)))
        summary["nvidia_shots"] = write_list_for_nvidia(search, lists) if merged else None
        stage = "the checks after the search"
        summary["checks"] = {}
        quick = stop_reason is not None and str(stop_reason).startswith("signal")
        if cfg["verify_after"] and not quick:
            for b in search.bases:
                rows = [int(h["record"]) for h in lists[b]]
                summary["checks"][b] = {"two_paths": search.verify_two_paths(b, rows)}
                if b in search.world.placers:
                    summary["checks"][b]["family_d_injection"] = search.verify_family_d(b, rows)
        else:
            summary["checks"] = "skipped (%s)" % ("signal" if quick else "verify_after false",)
    except Defect as exc:
        return _stop_inside(search, summary, finish, out, tag, stage, EXIT_DEFECT, exc, None)
    except Exception as exc:
        return _stop_inside(search, summary, finish, out, tag, stage, EXIT_ERROR, exc, traceback.format_exc())
    search.passes.save()
    summary["passes_counted_apart"] = search.passes.counts()
    summary["ledger"] = search.ledger.report()
    if summary["hits_total"]:
        return finish(EXIT_HITS)
    return finish(EXIT_OK if summary["finished"] else EXIT_NOT_FINISHED)


def _stop_inside(search, summary, finish, out, tag, stage, code, exc, tb):
    """A Defect (code 5) or another exception (code 1) raised after the ledger was opened: during the families the
    checkpoint is saved (its stored candidates were fully evaluated; the batch being evaluated was counted and is
    lost: conservative) and the summary and the hits found so far are written for information (the session stops)."""
    kind = "DEFECT" if code == EXIT_DEFECT else "ERROR"
    text = "%s during %s: %s: %s" % (kind, stage, type(exc).__name__, str(exc)[:3000])
    log(text)
    if tb:
        log(tb)
    if getattr(search, "_screen_stopped", False):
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
            summary["finished"] = False
            hits = hit_records(search)
            write_json(os.path.join(out, "%s_hits_after_a_stop.json" % (tag,)),
                       {"hits_total": summary["hits_total"], "hits": hits,
                        "note": "written after a %s during the families, for information: the session stops (exit %d); "
                                "these hits go to rule 4 only in a later run" % (kind.lower(), code)})
        except Exception as exc2:
            log("the summary or the hits could not be written after the %s: %r" % (kind.lower(), exc2))
    try:
        search.passes.save()
        summary["passes_counted_apart"] = search.passes.counts()
    except Exception as exc2:
        log("the passes could not be saved: %r" % (exc2,))
    extra = {"error": text}
    if tb:
        extra["traceback"] = tb[-6000:]
    return finish(code, **extra)
