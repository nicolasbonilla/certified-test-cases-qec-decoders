#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_core.py -- the numbers, the pins and the pure rules of MEASUREMENT G (PLAN_MEDIDA_G.md, eighth text of 2026-11-27:
the implementer's readings and the entries after the two readings of the code are in its section 7): a confirmation of the two sentences F.01 of measurement F
(orders 1 and 2, run G-A), one prediction at a second distance (order 3, run G-B) and the same comparison for the
second model (order 4, run G-C); and the technical test G-T of plan section 5.

STANDARD LIBRARY ONLY (it imports f_core, which is standard library only too).  Everything here is a constant of the
plan or a pure function of integers and text, so that the tests named test_pure_* run where nothing of the audit is
installed.

  the pin        PLAN_G_SHA256 -- THE one constant for the plan (g_measure.py plan-pin, vm/run_measure_g.sh and the
                 notebooks read it from here); PLAN_G_FIRST_TEXT_SHA256 is printed next to it (plan section 6)
  section 2      ORDERS (order, run, model, d, p, shots per basis FIXED, minutes), MODELS (weights, margin of rule 1b,
                 model_id), BLOCK_SHOTS, the seeds (block_seed, port_check_seed), the sample fixed by a hash
                 (in_sample), the kinds of shot of E = D u W u S (KIND_*), the counts after the re-evaluation
                 (apply_reevaluation_g), MINUTES of every step, the rows of the file handed to NVIDIA's code
                 (row_plan, row_shot, rows_of_shot)
  section 3      CAPS per run (screened shots, screen passes apart, double-precision passes, passes of NVIDIA's module)
  section 4      ALPHA = 0.05 / 4, CONF = 0.95 (g_stats.py computes and decides)
  section 5      the exit codes, the causes of a stop (STOP_*), the technical test (TECHNICAL)

THE SELF-CHECKS AND THE TECHNICAL TEST NEVER DRAW A SHOT OF THE TABLE: they use the self-checks' own seed bases
(SELFCHECK_SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE: 40,377,000 to 40,727,199 and 40,266,910 to 40,266,941, the
ranges the plan names), and validate_config() refuses any other combination.
"""
from __future__ import annotations

import hashlib
import json

import f_core as F

# ---- the plan's pin (ONE constant) ----------------------------------------------------------------------------------
PLAN_NAME = "PLAN_MEDIDA_G.md"
PLAN_G_SHA256 = "2f2e7074dc8843084355978d5f2a7900e11001a5f7dcbd7c762207154a208d02"     # the final text
PLAN_G_FIRST_TEXT_SHA256 = "140d4ba1d68c3e4a94abf162bc622a6a49ba503033a7faacfa81c4121aad6a73"
RULES_SHA256_KNOWN = F.RULES_SHA256_KNOWN
NVIDIA_COMMIT = "12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"
SESSION1_TORCH, SESSION1_CARD = "2.11.0+cu130", "T4"          # plan section 4: versions compared with session 1

# ---- the two models (plan section 2; the margins are those that rule 1 measured in session 1) ----------------------
MODELS = {
    "fast": {"label": "Fast", "name": F.FAST_NAME, "sha256": F.FAST_SHA256, "size": F.FAST_SIZE, "model_id": 1,
             "convolutions": 4,
             # rule 1b margin of the Fast model, measured at d = 9 (session 1); used at d = 11 too (plan section 2)
             "margin": F.MARGIN_FAST},
    "accurate": {"label": "Accurate", "name": "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors",
                 "sha256": "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b", "size": 3596688,
                 "model_id": 4, "convolutions": 6,
                 # rule 1b margin of the Accurate model, measured at d = 13 (session 1; screen_torch.MARGIN_ACCURATE,
                 # search4.MARGIN_ACCURATE); used at d = 9 (plan section 2: rule 1 was never run for it at d = 9)
                 "margin": 0.014029439426623824},
}
BASES = F.BASES                           # ("X", "Z"); basis index b: 0 for X, 1 for Z

# ---- PLAN_MEDIDA_G.md section 2, fixed before the run ---------------------------------------------------------------
# (order k, run, model, d = T, p, shots per basis FIXED, time limit of the order in minutes, role)
ORDERS = ((1, "A", "fast", 9, 0.0015, 3000000, 115, "G1"),
          (2, "A", "fast", 9, 0.001, 7000000, 265, "G1"),
          (3, "B", "fast", 11, 0.0015, 4000000, 360, "G2"),
          (4, "C", "accurate", 9, 0.0015, 3000000, 360, "G3"))
RUNS = ("A", "B", "C")
TECHNICAL_RUN = "T"
BLOCK_SHOTS = F.BLOCK_SHOTS               # 100,000
SEED_BASE = 20900000                      # block i of order k and basis b: 20900000 + 100000 k + 50000 b + i
PORT_CHECK_SEED_BASE = 20890000           # port check of order k and basis b: 20890000 + 10 k + b
SELFCHECK_SEED_BASE = F.SELFCHECK_SEED_BASE                          # 40277000: the self-checks and G-T
SELFCHECK_PORT_CHECK_SEED_BASE = F.SELFCHECK_PORT_CHECK_SEED_BASE    # 40266900
STIM_VERSION, PYMATCHING_VERSION = F.STIM_VERSION, F.PYMATCHING_VERSION
DELTA_NEAR_LIMIT, DELTA_ALL_LIMIT, NEAR_THRESHOLD = F.DELTA_NEAR_LIMIT, F.DELTA_ALL_LIMIT, F.NEAR_THRESHOLD
PORT_CHECK_SHOTS = 100                    # sampled shots per basis at each (d, p)
SAMPLE_DENOMINATOR = 10                   # "1 in 10"; F's clause "all of them if fewer than 20,000" does not apply
SAMPLE_TEXT = "PLAN_MEDIDA_G|sample|k=%d|b=%d|i=%d|j=%d"
NVIDIA_MIN_ROWS = 256                     # as sessions 2 to 7: a file has at least 256 rows per basis
NVIDIA_PASSES_PER_ROW = 5                 # fp64, asshipped, asshipped_nocompile, the unmodified program twice
NVIDIA_WARMUP_ROWS_PER_BASIS = 2          # the warm-up row of each compiled run (as session 7 counted them)
VARIANTS = ("fp64", "asshipped", "asshipped_nocompile")
RUNNERS = ("compile1", "compile0")
VENDOR_RUN = "runner_compile1"            # THE vendor's outcome: the dump's runner_unmodified_compile1
AS_SHIPPED_RUNS = ("runner_compile1", "runner_compile0", "asshipped", "asshipped_nocompile")

# the kinds of shot of E = D u W u S (plan section 2), by what the SCREEN said of the shot
KIND_D10, KIND_D01, KIND_W, KIND_S, KIND_T = 1, 2, 3, 4, 5
KIND_NAMES = {KIND_D10: "D, pipeline wrong only by the screen (the matcher is right)",
              KIND_D01: "D, matcher wrong only by the screen",
              KIND_W: "W, both wrong by the screen",
              KIND_S: "S, both right, a screen decision inside the margin, in the 1-in-10 sample",
              KIND_T: "technical test only: every other shot"}
CATS = F.CATS                             # both_right, pipeline_wrong_only, matcher_wrong_only, both_wrong

# ---- section 2, "Runs, order, minutes" ------------------------------------------------------------------------------
SESSION_CAP_MIN = 540
MINUTES = {
    "A": {"setup_and_selfchecks": 20, "rule2_and_port_check": 10, "orders": {1: 115, 2: 265},
          "nvidia_setup": 15, "dump": 60, "comparison": 15, "summary": 10},
    "B": {"setup_and_selfchecks": 20, "rule2_and_port_check": 10, "orders": {3: 360},
          "nvidia_setup": 15, "dump": 80, "comparison": 15, "summary": 10},
    "C": {"setup_and_selfchecks": 20, "rule2_and_port_check": 10, "orders": {4: 360},
          "nvidia_setup": 15, "dump": 80, "comparison": 15, "summary": 10},
    # the technical test (plan section 5; its minutes are not in the plan: an implementation choice)
    "T": {"setup_and_selfchecks": 20, "rule2_and_port_check": 10, "orders": {1: 5, 2: 5, 3: 5, 4: 5},
          "nvidia_setup": 15, "dump": 100, "comparison": 15, "summary": 10},
}
# how the 20 minutes of "set-up and self-checks" are split by vm/run_measure_g.sh (an implementation choice)
SETUP_WINDOW_MIN, LIMIT_SELFCHECK_BASE_MIN, LIMIT_SELFCHECK_G_MIN = 6, 6, 8
# of the 30 minutes that the steps leave free in each run, those given to the measurement's step for a block in
# progress when an order's limit ends (plan section 2)
BLOCKS_IN_PROGRESS_MIN = 20

# ---- section 3: the caps, per run, not shared ----------------------------------------------------------------------
# The cap of NVIDIA's module can never bind before the cap of double precision (the eighth text, 2026-11-27): an
# order of n shots of E has max(256, 1 + n) rows per basis, so 5 x 2 x rows + 4 passes reserved; over the orders of a
# run, whatever the shots, that is at most 10 x (1 + the cap of double precision) + 4 for one order and 2,564 for each
# other (_self_check asserts it).
CAPS = {
    "A": {"screened": 20000000, "screen_apart": 404, "f64": 40000, "nvidia": 410000},
    "B": {"screened": 8000000, "screen_apart": 202, "f64": 100000, "nvidia": 1010000},
    "C": {"screened": 6000000, "screen_apart": 202, "f64": 100000, "nvidia": 1010000},
}


def shots_made_of(ps):
    """The shots of the closed blocks of one order, both bases (its checkpoint record 'shots_made')."""
    return sum(int(v) for v in ((ps or {}).get("shots_made") or {}).values())
LEDGER_NAME = "g_ledger.json"
# ---- section 5: the technical test G-T (64 shots per basis for each order, the self-checks' seeds, its own ledger) --
TECHNICAL = {"shots_per_basis": 64,
             # 4 orders x 2 bases x 64 screened shots; apart: 8 of stop rule 2 and 800 of the port checks;
             # double precision: 512 + 800 + 8; NVIDIA's module: 4 x 2 x (5 x 256 + 2) = 10,256
             "caps": {"screened": 512, "screen_apart": 808, "f64": 2000, "nvidia": 12000}}
# ---- section 4 -------------------------------------------------------------------------------------------------------
CONF = 0.95
ALPHA_FAMILY = 0.05
ALPHA = ALPHA_FAMILY / len(ORDERS)        # 0.05 / 4 = 0.0125 (four orders; the level that F used)
# ---- section 5 -------------------------------------------------------------------------------------------------------
EXIT_OK, EXIT_CUT, EXIT_STOPPED, EXIT_RULE1, EXIT_SCREEN = 0, 14, 10, 11, 15
EXIT_MEANING = {
    EXIT_OK: "every order of the run ran to its number of shots",
    EXIT_CUT: "at least one order was cut",
    EXIT_STOPPED: "stopped early",
    EXIT_RULE1: "stopped by rule 1 or by stop rule 2 (a check on NVIDIA's rows, or the zero syndrome gives a "
                "correction)",
    EXIT_SCREEN: "the screen disagrees with my copy (in the port check, or on a shot re-evaluated)",
}
# why a run stopped (kept in the checkpoint as stop['kind'] and in the vendor step's records)
STOP_CAP_F64, STOP_CAP_SCREENED = F.STOP_CAP_F64, F.STOP_CAP_SCREENED
STOP_CAP_NVIDIA = "the cap of passes of NVIDIA's module"
STOP_SIGNAL, STOP_KILLED = F.STOP_SIGNAL, F.STOP_KILLED
STOP_DEFECT, STOP_ERROR, STOP_DIED = F.STOP_DEFECT, F.STOP_ERROR, F.STOP_DIED
STOP_REFUSED, STOP_RULE2, STOP_SCREEN, STOP_UNKNOWN = F.STOP_REFUSED, F.STOP_RULE2, F.STOP_SCREEN, F.STOP_UNKNOWN
STOP_RULE1 = "a check of rule 1 or of stop rule 2 on NVIDIA's rows"
# plan section 5: "After exit 10 by a cap, a signal or a kill from outside, an order that is complete or cut and has
# the vendor's outcomes keeps its sentences".  After every other cause: G.07 for every order of the run.
STOPS_THAT_KEEP_SENTENCES = (STOP_CAP_F64, STOP_CAP_SCREENED, STOP_CAP_NVIDIA, STOP_SIGNAL, STOP_KILLED)

CHECKPOINT_NAME = "g_checkpoint.json"
RESULTS_NAME = "g_results.json"
SUMMARY_NAME = "G_SUMMARY.txt"
DISAGREES_NAME = "G_SCREEN_DISAGREES.json"
VENDOR_STATE_NAME = "g_vendor_state.json"
E_DIR_NAME = "g_E"
PRIOR_DIR_NAME = "g_prior"               # in the code dataset: the ledger of each run that was made (plan section 5)

PlanError = F.PlanError
now_utc = F.now_utc
pk = F.pk
sha256_file = F.sha256_file
json_safe = F.json_safe
write_json_strict = F.write_json_strict
read_json = F.read_json
write_text = F.write_text


# ----------------------------------------------------------------------------
# the table
# ----------------------------------------------------------------------------

def order_dict(row):
    k, run, model, d, p, n, m, role = row
    return {"order": int(k), "run": str(run), "model": str(model), "d": int(d), "T": int(d), "p": float(p),
            "shots_per_basis": int(n), "limit_min": float(m), "role": str(role)}


def plan_orders(run=None):
    """The orders of the plan's table, as dicts, in the plan's order (those of one run when run is given; the
    technical test takes all four)."""
    rows = [order_dict(r) for r in ORDERS]
    if run is None or run == TECHNICAL_RUN:
        return rows
    return [o for o in rows if o["run"] == run]


def order_of(k, orders=None):
    for o in (plan_orders() if orders is None else orders):
        if int(o["order"]) == int(k):
            return o
    raise PlanError("the plan has no order %r" % (k,))


def role_kind(k):
    """'confirmation' for orders 1 and 2 (G1: outcomes G.01 / G.02), 'comparison' for orders 3 and 4 (G.03)."""
    return "confirmation" if int(k) in (1, 2) else "comparison"


def technical_orders():
    """Plan section 5, G-T: 'for each order of the table, 64 shots per basis'.  One block of 64 shots per basis."""
    out = []
    for o in plan_orders():
        t = dict(o)
        t.update({"run": TECHNICAL_RUN, "shots_per_basis": TECHNICAL["shots_per_basis"],
                  "limit_min": float(MINUTES[TECHNICAL_RUN]["orders"][o["order"]])})
        out.append(t)
    return out


def parts_of(orders):
    """Consecutive orders with the same model and distance are measured by one network and one screen: a 'part'.
    G-A is one part (orders 1 and 2), G-B and G-C one each, G-T three (Fast d = 9; Fast d = 11; Accurate d = 9)."""
    parts = []
    for o in orders:
        if parts and parts[-1]["model"] == o["model"] and parts[-1]["d"] == o["d"]:
            parts[-1]["orders"].append(o)
        else:
            parts.append({"model": o["model"], "d": int(o["d"]), "T": int(o["T"]), "orders": [o]})
    return parts


def run_label(run):
    return "G-%s" % (run,)


# ----------------------------------------------------------------------------
# seeds
# ----------------------------------------------------------------------------

def block_seed(k, b, i, base=SEED_BASE):
    """Plan section 2: block i of order k and basis b (0 for X, 1 for Z) has the seed 20900000 + 100000 k + 50000 b
    + i (F's formula with G's base)."""
    return F.block_seed(k, b, i, base)


def port_check_seed(k, b, base=PORT_CHECK_SEED_BASE):
    """Plan section 2: the port check of order k and basis b has the seed 20890000 + 10 k + b."""
    return F.port_check_seed(k, b, base)


def blocks_per_basis(shots_per_basis, block_shots=BLOCK_SHOTS):
    return F.blocks_per_basis(shots_per_basis, block_shots)


def block_seed_ranges(orders=None, base=SEED_BASE, block_shots=BLOCK_SHOTS):
    """[(k, b, first seed, last seed)] of the blocks of the given orders (the plan's by default)."""
    out = []
    for o in (plan_orders() if orders is None else orders):
        nb = blocks_per_basis(o["shots_per_basis"], block_shots)
        for b in (0, 1):
            out.append((o["order"], b, block_seed(o["order"], b, 0, base), block_seed(o["order"], b, nb - 1, base)))
    return out


def port_check_seeds(orders=None, base=PORT_CHECK_SEED_BASE):
    return [port_check_seed(o["order"], b, base) for o in (plan_orders() if orders is None else orders) for b in (0, 1)]


def plan_seed_span():
    """(lowest, highest) of every seed of the plan's table: blocks and port checks."""
    vals = [v for (_k, _b, lo, hi) in block_seed_ranges() for v in (lo, hi)] + port_check_seeds()
    return min(vals), max(vals)


def seeds_are_selfcheck(seed_base, port_check_seed_base):
    """True when blocks seeded from seed_base and port checks seeded from port_check_seed_base (orders 1 to 9, any
    block) can never coincide with a block or a port check of the plan's table, of F (either text) or of F's port
    checks: the self-checks' own bases."""
    lo, hi = plan_seed_span()
    first, last = int(seed_base) + F.SEED_STEP_P, int(seed_base) + 10 * F.SEED_STEP_P
    blocks_apart = first > hi + F.SEED_STEP_P or last < lo - F.SEED_STEP_P
    ports = [int(port_check_seed_base) + 10 * k + b for k in range(1, 10) for b in (0, 1)]
    ports_apart = min(ports) > hi + F.SEED_STEP_P or max(ports) < lo - F.SEED_STEP_P
    return bool(blocks_apart and ports_apart and int(seed_base) != SEED_BASE
                and int(port_check_seed_base) != PORT_CHECK_SEED_BASE
                and F.selfcheck_seeds_are_apart(seed_base, port_check_seed_base))


# ----------------------------------------------------------------------------
# the sample S, fixed by a hash of the shot's identity
# ----------------------------------------------------------------------------

def sample_digest(k, b, i, j):
    """The first 8 bytes (big-endian) of the SHA-256 of the text PLAN_MEDIDA_G|sample|k=..|b=..|i=..|j=.. (order,
    basis 0/1, block, index of the shot in the block)."""
    text = SAMPLE_TEXT % (int(k), int(b), int(i), int(j))
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")


def in_sample(k, b, i, j, denominator=SAMPLE_DENOMINATOR):
    """True when shot j of block i of (k, b) is in the sample '1 in <denominator>': the first 8 bytes of the hash are
    below floor(2^64 / denominator) (the convention of F and of sessions 4 to 6)."""
    return sample_digest(k, b, i, j) < (1 << 64) // int(denominator)


# ----------------------------------------------------------------------------
# the four counts of a block after the re-evaluation of D u W
# ----------------------------------------------------------------------------

def apply_reevaluation_g(screen_counts, removed, added):
    """Plan section 2: every shot of D (the screen's pipeline and the matcher differ) and of W (both wrong by the
    screen) is re-evaluated; the block's four counts are those of double precision on those shots and those of the
    screen elsewhere.  screen_counts: the four counts of the block by the screen.  removed: the four counts, BY THE
    SCREEN, of the re-evaluated shots of D u W (so 'both right' must be 0, and each of the other three must equal the
    screen's count: EVERY such shot is re-evaluated).  added: the four counts of the SAME shots by double precision.
    Because PyMatching's prediction does not depend on the arithmetic, the shots on which the matcher is wrong stay
    shots on which the matcher is wrong.  Returns the block's four counts.  Raises PlanError on anything that does
    not add up."""
    s, r, a = [int(x) for x in screen_counts], [int(x) for x in removed], [int(x) for x in added]
    if len(s) != 4 or len(r) != 4 or len(a) != 4 or min(s + r + a) < 0:
        raise PlanError("four non-negative counts are needed: %r, %r, %r" % (screen_counts, removed, added))
    if r[0] != 0:
        raise PlanError("a shot that is 'both right' by the screen is not counted again: %r" % (removed,))
    if r[1] != s[1] or r[2] != s[2] or r[3] != s[3]:
        raise PlanError("EVERY shot of D and of W is re-evaluated: the screen counts %r, re-evaluated %r" % (s, r))
    if sum(r) != sum(a):
        raise PlanError("the re-evaluated shots do not add up: %d by the screen, %d by double precision"
                        % (sum(r), sum(a)))
    # the matcher is right on r[1] of them and wrong on r[2] + r[3], whatever the arithmetic of the pipeline
    if a[0] + a[1] != r[1] or a[2] + a[3] != r[2] + r[3]:
        raise PlanError("the matcher's outcome changed with the arithmetic of the pipeline: by the screen %r, by "
                        "double precision %r" % (r, a))
    out = [s[c] - r[c] + a[c] for c in range(4)]
    if min(out) < 0 or sum(out) != sum(s):
        raise PlanError("the four counts do not add up after the re-evaluation: %r" % (out,))
    return out


# ----------------------------------------------------------------------------
# the rows of the file handed to NVIDIA's code (plan section 2)
# ----------------------------------------------------------------------------

def row_plan(n_shots_by_basis, min_rows=NVIDIA_MIN_ROWS):
    """The file of one order: {'n_rows', 'bases': {basis: {'n_shots', 'copies', 'zero_rows'}}}.

    "The first row of every file is the zero syndrome ...  The two bases of an order are handed the same number of
    rows; rows added to equalise them or to fill a batch are copies of shots of the same file."
      row 0                      the zero syndrome (no detection event, observable 0)
      rows 1 .. n_shots          the shots of E of that basis, in their order (block, then index in the block):
                                 shot s is FIRST carried by row s + 1
      rows n_shots + 1 ..        copies: row r carries shot (r - 1) mod n_shots
    n_rows = max(min_rows, 1 + the larger number of shots of the two bases).  A basis without any shot (it cannot
    happen in a run of the plan) has only zero-syndrome rows."""
    counts = dict((str(b), int(n)) for b, n in n_shots_by_basis.items())
    if not counts or min(counts.values()) < 0:
        raise PlanError("the numbers of shots per basis are needed, got %r" % (n_shots_by_basis,))
    n_rows = max([int(min_rows)] + [1 + n for n in counts.values()])
    out = {"n_rows": int(n_rows), "bases": {}}
    for b, n in sorted(counts.items()):
        out["bases"][b] = {"n_shots": n, "copies": (n_rows - 1 - n) if n > 0 else 0,
                           "zero_rows": 1 if n > 0 else n_rows}
    return out


def row_shot(r, n_shots):
    """The shot (0 .. n_shots - 1) that row r of a basis carries; -1 for a zero-syndrome row."""
    r, n = int(r), int(n_shots)
    if r < 0:
        raise PlanError("no row %r" % (r,))
    if r == 0 or n <= 0:
        return -1
    return (r - 1) % n


def rows_of_shot(s, n_shots, n_rows):
    """Every row that carries shot s, the first one first (s + 1, then every n_shots rows)."""
    s, n, m = int(s), int(n_shots), int(n_rows)
    if not (0 <= s < n) or m < n + 1:
        raise PlanError("no shot %r among %r shots in %r rows" % (s, n, m))
    return list(range(s + 1, m, n))


def nvidia_passes(n_rows, n_bases=2):
    """(passes of the rows, passes of the warm-up rows) of one order's dump: 5 per row and basis, as the audit counts
    them, and the warm-up row of each compiled run (2 per basis), counted apart as session 7 did."""
    return NVIDIA_PASSES_PER_ROW * int(n_rows) * int(n_bases), NVIDIA_WARMUP_ROWS_PER_BASIS * int(n_bases)


def case_name(model, d, p):
    """The name reference_dump.py gives the case of one order (its "%s_d%d_T%d_p%.4f")."""
    return "%s_d%d_T%d_p%.4f" % (str(model), int(d), int(d), float(p))


def config_name(k, technical=False):
    """The name of the ONE configuration file that a run adds to its clone of NVIDIA's repository for order k."""
    return "config_ideaA_g%s_order%d" % ("t" if technical else "", int(k))


# ----------------------------------------------------------------------------
# the plan's numbers as a configuration, and what differs from them
# ----------------------------------------------------------------------------

def plan_numbers(run):
    """The numbers of one run (A, B, C) or of the technical test (T) as a configuration."""
    run = str(run).upper()
    if run == TECHNICAL_RUN:
        orders, caps = technical_orders(), dict(TECHNICAL["caps"])
        seed_base, port_base, block = SELFCHECK_SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE, TECHNICAL["shots_per_basis"]
    elif run in RUNS:
        orders, caps = plan_orders(run), dict(CAPS[run])
        seed_base, port_base, block = SEED_BASE, PORT_CHECK_SEED_BASE, BLOCK_SHOTS
    else:
        raise PlanError("the run must be A, B, C or T, got %r" % (run,))
    return {
        "run": run, "technical": run == TECHNICAL_RUN, "orders": orders, "bases": list(BASES), "block_shots": block,
        "seed_base": seed_base, "port_check_seed_base": port_base, "caps": caps,
        "margins": dict((m, MODELS[m]["margin"]) for m in MODELS),
        "weights_sha256": dict((m, MODELS[m]["sha256"]) for m in MODELS),
        "delta_near_limit": DELTA_NEAR_LIMIT, "delta_all_limit": DELTA_ALL_LIMIT, "near_threshold": NEAR_THRESHOLD,
        "port_check_shots": PORT_CHECK_SHOTS, "sample_denominator": SAMPLE_DENOMINATOR,
        "nvidia_min_rows": NVIDIA_MIN_ROWS, "stim_version": STIM_VERSION, "pymatching_version": PYMATCHING_VERSION,
        "conf": CONF, "alpha": ALPHA, "check_versions": True, "check_plan": True,
        # the technical test passes EVERY shot through the chain (plan section 5); the runs only E = D u W u S
        "e_is_every_shot": run == TECHNICAL_RUN,
    }


PLAN_KEYS = tuple(sorted(plan_numbers("A")))


def differences_from_plan(cfg):
    """The keys of cfg whose value is not the plan's for its run (the self-checks change some; a run changes none)."""
    try:
        plan = plan_numbers(cfg.get("run"))
    except PlanError:
        return ["run"]
    return [key for key in PLAN_KEYS
            if json.dumps(cfg.get(key), sort_keys=True) != json.dumps(plan[key], sort_keys=True)]


def validate_config(cfg):
    """Raises PlanError on a configuration that the programs refuse.  In particular: a run of the plan (A, B, C)
    uses the plan's seeds; the technical test and every network that is not a released weight file use the
    self-checks' seeds and can never draw a block of the table."""
    run = str(cfg.get("run"))
    if run not in RUNS + (TECHNICAL_RUN,):
        raise PlanError("the run must be A, B, C or T, got %r" % (run,))
    orders = cfg.get("orders") or []
    ks = [int(o["order"]) for o in orders]
    if not orders or len(set(ks)) != len(ks) or min(ks) < 1 or max(ks) > 9:
        raise PlanError("the orders must be distinct integers from 1 to 9, got %r" % (ks,))
    total = 0
    for o in orders:
        if o["model"] not in MODELS:
            raise PlanError("order %d: unknown model %r" % (o["order"], o["model"]))
        if int(o["d"]) < 3 or int(o["d"]) % 2 == 0 or int(o["T"]) != int(o["d"]):
            raise PlanError("order %d: d must be odd, >= 3, and T = d" % (o["order"],))
        if not (0.0 < float(o["p"]) < 1.0) or float(o["limit_min"]) < 0.0:
            raise PlanError("order %d: not a noise strength with a time limit" % (o["order"],))
        nb = blocks_per_basis(o["shots_per_basis"], cfg["block_shots"])
        if nb > F.SEED_STEP_BASIS:
            raise PlanError("order %d: %d blocks per basis; the seed formula has room for %d"
                            % (o["order"], nb, F.SEED_STEP_BASIS))
        total += 2 * int(o["shots_per_basis"])
    if total > int(cfg["caps"]["screened"]):
        raise PlanError("the orders make %d shots, more than the cap of %d" % (total, int(cfg["caps"]["screened"])))
    if [str(b) for b in cfg["bases"]] != list(BASES):
        raise PlanError("the bases are X then Z, got %r" % (cfg["bases"],))
    plan_seeds = (int(cfg["seed_base"]) == SEED_BASE and int(cfg["port_check_seed_base"]) == PORT_CHECK_SEED_BASE)
    selfcheck_seeds = seeds_are_selfcheck(cfg["seed_base"], cfg["port_check_seed_base"])
    released = all((cfg.get("net_specs") or {}).get(o["model"], {}).get("kind") == "file" for o in orders)
    if run in RUNS and released and not differences_from_plan(dict(cfg, run=run)):
        if not plan_seeds:
            raise PlanError("a run of the plan uses the plan's seeds")
    elif not selfcheck_seeds:
        raise PlanError("the technical test, the self-checks and every network that is not a released weight file "
                        "must use the self-checks' seed bases (%d and %d): seed_base %r and port_check_seed_base %r "
                        "could draw a block or a port check of the table"
                        % (SELFCHECK_SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE, cfg.get("seed_base"),
                           cfg.get("port_check_seed_base")))
    return True


def plan_check(path):
    """(the file is the pinned plan, its SHA-256 or None when it cannot be read)."""
    try:
        sha = sha256_file(path)
    except OSError:
        return False, None
    return sha == PLAN_G_SHA256, sha


def minutes_total(run):
    m = MINUTES[run]
    return (m["setup_and_selfchecks"] + m["rule2_and_port_check"] + sum(m["orders"].values()) + m["nvidia_setup"]
            + m["dump"] + m["comparison"] + m["summary"])


def _self_check():
    """The plan's arithmetic (asserted at import: a wrong edit of a constant stops everything at once)."""
    assert [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in ORDERS] == [
        (1, "A", "fast", 9, 0.0015, 3000000, 115), (2, "A", "fast", 9, 0.001, 7000000, 265),
        (3, "B", "fast", 11, 0.0015, 4000000, 360), (4, "C", "accurate", 9, 0.0015, 3000000, 360)]
    assert ALPHA == 0.0125 and CONF == 0.95
    assert block_seed_ranges() == [(1, 0, 21000000, 21000029), (1, 1, 21050000, 21050029),
                                   (2, 0, 21100000, 21100069), (2, 1, 21150000, 21150069),
                                   (3, 0, 21200000, 21200039), (3, 1, 21250000, 21250039),
                                   (4, 0, 21300000, 21300029), (4, 1, 21350000, 21350029)]
    assert port_check_seeds() == [20890010, 20890011, 20890020, 20890021, 20890030, 20890031, 20890040, 20890041]
    for run in RUNS:
        assert sum(2 * o["shots_per_basis"] for o in plan_orders(run)) == CAPS[run]["screened"]
        assert minutes_total(run) == 510 and minutes_total(run) + 30 == SESSION_CAP_MIN
        n = len(plan_orders(run))
        assert CAPS[run]["screen_apart"] == 2 * n * PORT_CHECK_SHOTS + 2 * n      # port checks, and stop rule 2
    assert (CAPS["A"]["nvidia"], CAPS["B"]["nvidia"], CAPS["C"]["nvidia"]) == (410000, 1010000, 1010000)
    tc = TECHNICAL["caps"]               # the technical test's own caps hold for its four orders (reading 16)
    n_t = len(ORDERS)
    assert tc["screened"] == n_t * 2 * TECHNICAL["shots_per_basis"]
    assert tc["screen_apart"] == n_t * 2 * PORT_CHECK_SHOTS + n_t * 2
    assert tc["f64"] >= tc["screened"] + tc["screen_apart"]
    assert tc["nvidia"] >= n_t * sum(nvidia_passes(NVIDIA_MIN_ROWS, len(BASES)))
    for run in RUNS:                     # the cap of NVIDIA's module never binds before that of double precision
        n_orders = len(plan_orders(run))
        one = sum(nvidia_passes(max(NVIDIA_MIN_ROWS, 1 + CAPS[run]["f64"]), len(BASES)))
        rest = (n_orders - 1) * sum(nvidia_passes(NVIDIA_MIN_ROWS, len(BASES)))
        assert one + rest <= CAPS[run]["nvidia"], (run, one + rest)
    assert (CAPS["A"]["f64"], CAPS["B"]["f64"], CAPS["C"]["f64"]) == (40000, 100000, 100000) and minutes_total("T") <= SESSION_CAP_MIN
    assert SETUP_WINDOW_MIN + LIMIT_SELFCHECK_BASE_MIN + LIMIT_SELFCHECK_G_MIN == 20 and BLOCKS_IN_PROGRESS_MIN <= 30
    assert MODELS["fast"]["margin"] == 0.014380839148401492 and MODELS["accurate"]["margin"] == 0.014029439426623824
    assert seeds_are_selfcheck(SELFCHECK_SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE)
    assert not seeds_are_selfcheck(SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE)
    assert not seeds_are_selfcheck(SELFCHECK_SEED_BASE, PORT_CHECK_SEED_BASE)
    assert len(PLAN_G_SHA256) == 64 and len(PLAN_G_FIRST_TEXT_SHA256) == 64


_self_check()
