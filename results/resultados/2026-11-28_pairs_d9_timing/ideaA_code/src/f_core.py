#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
f_core.py -- the numbers, the pins and the pure rules of MEASUREMENT F (PLAN_MEDIDA_F.md, SECOND TEXT of 2026-11-25,
written after the independent reader's gate, reports/44, and before any shot of the measurement): sampled logical
error rates of the Fast pipeline and of PyMatching alone at d = T = 9, bases X and Z, p = 0.003, 0.002, 0.0015 and
0.001.

STANDARD LIBRARY ONLY.  Everything here is a constant of the plan or a pure function of integers and text, so that
the tests named test_pure_* run where nothing of the audit is installed.

  the pin                PLAN_F_SHA256 -- THE one constant for the plan: f_measure.py (command plan-pin, and its
                         refusal to start), vm/run_measure_f.sh and the notebook read it from here
  section 2              TABLE (order, p, maximum shots per basis, minutes), BLOCK_SHOTS, block_seed() (base
                         20277000 since the second text), block_schedule() (the two bases alternate block by block),
                         the four counts (CATS, outcome_index, apply_reevaluation), the margin of rule 1b and the
                         limits of the port check, the sample fixed by a hash of the shot (in_sample: 1 in 10; all
                         when fewer than 20,000);  "No block is started that could not be finished, with the
                         double-precision passes then waiting, before the end of its step": PassClock, BlockClock,
                         must_wait_for_backlog(), may_start_block() -- they look at the clock and at the NUMBER of
                         passes waiting, never at which decoder erred
  section 3              the caps of the measurement's own ledger (f_ledger.py)
  section 4              ALPHA_PER_P = 0.05 / 4, CONF = 0.95 (f_stats.py computes)
  section 5              the exit codes; what may be said after a stop (may_say_sentences)

READINGS THAT THE PLAN'S SECOND TEXT ADOPTED (its section 6, "Precisions"; reports/41, section 3):
  * the seeds of the port check: 20266900 + 10 k + b, i.e. 20266910 to 20266941 (never a block's seed);
  * "a hash of the shot": SHA-256 of the text  PLAN_MEDIDA_F|sample|k=<order of p>|b=<basis 0/1>|i=<block>|j=<index
    of the shot inside its block>;  the shot is in the sample when the first 8 bytes (big-endian) are below
    floor(2^64 / 10) -- the convention of search4.in_sample (sessions 4 to 6) with 10 in place of 100.  The identity
    of a shot is used, not its content: it is fixed by the seeds before anything is sampled.

THE SELF-CHECKS NEVER DRAW A SHOT OF THE MEASUREMENT (plan section 6, fact (b); reports/44, m3): they use seed bases
of their own (SELFCHECK_SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE), and f_measure.py refuses to run a network that
is not the released file with the plan's seed bases.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

# ---- the plan's pin (ONE constant) ----------------------------------------------------------------------------------
PLAN_NAME = "PLAN_MEDIDA_F.md"
PLAN_F_SHA256 = "1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03"     # the second text
RULES_SHA256_KNOWN = "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"   # information
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE = 1826360

# ---- PLAN_MEDIDA_F.md section 2, fixed before the run ---------------------------------------------------------------
D, T = 9, 9
BASES = ("X", "Z")                       # basis index b: 0 for X, 1 for Z
# (order k, p, maximum shots per basis, time limit in minutes)
TABLE = ((1, 0.003, 1000000, 30),
         (2, 0.002, 3000000, 60),
         (3, 0.0015, 6000000, 110),
         (4, 0.001, 20000000, 260))
BLOCK_SHOTS = 100000
SEED_BASE = 20277000                     # block i of the p of order k and basis b: 20277000 + 100000 k + 50000 b + i
SEED_BASE_OF_THE_FIRST_TEXT = 20267000   # void: the self-checks of 2026-11-25 drew small blocks with it (plan section 6)
SEED_STEP_P, SEED_STEP_BASIS = 100000, 50000
BACKLOG_WAIT_S = 150.0                   # no new block while the passes waiting stand for more than this (reports/44, B1)
STEP_END_RESERVE_S = 120.0               # ... and none that could not be finished this long before the end of its step
STIM_VERSION = "1.16.0"                  # "Stim 1.16.0's compiled sampler"
PYMATCHING_VERSION = "2.4.0"             # "PyMatching 2.4.0"
MARGIN_FAST = 0.014380839148401492       # the margin of rule 1b of the Fast model (session 1; inclusive)
DELTA_NEAR_LIMIT, DELTA_ALL_LIMIT, NEAR_THRESHOLD = 1e-3, 1e-2, 1.0     # "the limits of session 6"
PORT_CHECK_SHOTS = 100                   # sampled shots per basis and p
SAMPLE_DENOMINATOR = 10                  # "1 in 10"
SAMPLE_ALL_BELOW = 20000                 # "all of them if they are fewer than 20,000 per p"
# ---- section 3 -------------------------------------------------------------------------------------------------------
CAP_SCREENED = 60000000
CAP_F64 = 400000
LEDGER_NAME = "f_ledger.json"
# ---- section 4 -------------------------------------------------------------------------------------------------------
CONF = 0.95
ALPHA_FAMILY = 0.05
ALPHA_PER_P = ALPHA_FAMILY / len(TABLE)  # "the 5 % level divided by four (four values of p)"
# ---- section 5 -------------------------------------------------------------------------------------------------------
EXIT_OK, EXIT_CUT, EXIT_STOPPED, EXIT_RULE2, EXIT_SCREEN = 0, 14, 10, 11, 15
EXIT_MEANING = {
    EXIT_OK: "all four values of p ran to their number of shots",
    EXIT_CUT: "at least one value of p was cut",
    EXIT_STOPPED: "stopped early",
    EXIT_RULE2: "stop rule 2: the zero syndrome gives a correction",
    EXIT_SCREEN: "the screen disagrees with my copy (in the port check, or on a shot re-evaluated)",
}
# ---- readings adopted by the plan's second text (its section 6) ------------------------------------------------------
PORT_CHECK_SEED_BASE = 20266900          # port check of the p of order k and basis b: 20266900 + 10 k + b
# ---- implementation choices (not in the plan) ------------------------------------------------------------------------
SELFCHECK_SEED_BASE = 40277000           # the self-checks' blocks: never a block of the measurement (any text of the plan)
SELFCHECK_PORT_CHECK_SEED_BASE = 40266900
DEFAULT_SECONDS_PER_PASS = 0.25          # before any double-precision pass was timed (session 3 measured 0.0376 s alone)
DEFAULT_BLOCK_SECONDS = 300.0            # before any block was timed
SAMPLE_TEXT = "PLAN_MEDIDA_F|sample|k=%d|b=%d|i=%d|j=%d"
CHECKPOINT_NAME = "f_checkpoint.json"
RESULTS_NAME = "f_results.json"
SUMMARY_NAME = "F_SUMMARY.txt"
PORT_CHECK_NAME = "f_port_check.json"
DISAGREES_NAME = "F_SCREEN_DISAGREES.json"
PRIOR_DIR_NAME = "f_prior"               # only if the author decides on a later run: the earlier run's f_ledger.json

# the four counts per (p, basis); index = (pipeline wrong) + 2 * (matcher wrong)
CATS = ("both_right", "pipeline_wrong_only", "matcher_wrong_only", "both_wrong")
CAT_BOTH_RIGHT, CAT_PIPELINE_ONLY, CAT_MATCHER_ONLY, CAT_BOTH_WRONG = 0, 1, 2, 3


class PlanError(ValueError):
    """A number that the plan does not allow."""


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def pk(p):
    """The text of a noise strength (a key of the result files): 0.003 -> '0.003', 0.0015 -> '0.0015'."""
    return "%g" % (float(p),)


def plan_table(table=TABLE):
    """The table of section 2 as a list of dicts, in the plan's order."""
    return [{"order": int(k), "p": float(p), "max_shots_per_basis": int(n), "limit_min": float(m)}
            for (k, p, n, m) in table]


def basis_index(basis):
    b = str(basis).upper()
    if b not in BASES:
        raise PlanError("basis must be X or Z, got %r" % (basis,))
    return BASES.index(b)


def block_seed(k, b, i, base=SEED_BASE):
    """Section 2: block i (i = 0, 1, 2, ...) of the p of order k (1 to 4) and of basis b (0 for X, 1 for Z) has the
    seed 20277000 + 100000 x k + 50000 x b + i."""
    k, b, i = int(k), int(b), int(i)
    if k < 1 or b not in (0, 1) or not (0 <= i < SEED_STEP_BASIS):
        raise PlanError("no seed for k=%r, b=%r, i=%r (k >= 1, b 0 or 1, 0 <= i < %d)" % (k, b, i, SEED_STEP_BASIS))
    return int(base) + SEED_STEP_P * k + SEED_STEP_BASIS * b + i


def port_check_seed(k, b, base=PORT_CHECK_SEED_BASE):
    """The seed of the 100 shots of the port check at the p of order k and basis b (an implementation choice)."""
    k, b = int(k), int(b)
    if not (1 <= k <= 9) or b not in (0, 1):
        raise PlanError("no port-check seed for k=%r, b=%r" % (k, b))
    return int(base) + 10 * k + b


def blocks_per_basis(max_shots_per_basis, block_shots=BLOCK_SHOTS):
    n, blk = int(max_shots_per_basis), int(block_shots)
    if blk < 1 or n < 0 or n % blk != 0:
        raise PlanError("the maximum of %d shots per basis is not a whole number of blocks of %d" % (n, blk))
    return n // blk


def block_schedule(n_blocks_per_basis):
    """Section 2, 'Within a p, the two bases alternate block by block': (b, i) for X block 0, Z block 0, X block 1,
    Z block 1, ...  A cut therefore leaves the two bases with the same number of blocks, or X with one more."""
    for i in range(int(n_blocks_per_basis)):
        for b in (0, 1):
            yield b, i


def planned_blocks(table=TABLE, block_shots=BLOCK_SHOTS):
    """Every block of the plan as (k, p, b, i, seed), in the order in which the session makes them."""
    out = []
    for (k, p, n, _m) in table:
        for b, i in block_schedule(blocks_per_basis(n, block_shots)):
            out.append((int(k), float(p), b, i, block_seed(k, b, i)))
    return out


def measurement_seed_range(table=TABLE, block_shots=BLOCK_SHOTS):
    """(lowest, highest) seed of a block of the measurement, the void base of the plan's first text included: no
    self-check may ever use a seed in this range for a block."""
    lo, hi = None, None
    for base in (SEED_BASE, SEED_BASE_OF_THE_FIRST_TEXT):
        for (k, _p, n, _m) in table:
            nb = blocks_per_basis(n, block_shots)
            for b in (0, 1):
                first, last = block_seed(k, b, 0, base), block_seed(k, b, max(nb - 1, 0), base)
                lo = first if lo is None else min(lo, first)
                hi = last if hi is None else max(hi, last)
    return lo, hi


def selfcheck_seeds_are_apart(seed_base, port_check_seed_base):
    """True when blocks seeded from seed_base (any order k >= 1, either basis, any block) and port checks seeded
    from port_check_seed_base can never coincide with a block or a port check of the measurement."""
    lo, hi = measurement_seed_range()
    first_block = int(seed_base) + SEED_STEP_P                 # the lowest seed block_seed() can give with this base
    blocks_apart = first_block > hi + SEED_STEP_P or int(seed_base) + 10 * SEED_STEP_P < lo
    port_apart = abs(int(port_check_seed_base) - PORT_CHECK_SEED_BASE) > 1000
    return bool(blocks_apart and port_apart and int(seed_base) not in (SEED_BASE, SEED_BASE_OF_THE_FIRST_TEXT))


# ----------------------------------------------------------------------------
# no block that could not be finished before the end of its step (plan section 2; reports/44, B1)
# ----------------------------------------------------------------------------

class PassClock(object):
    """A running measure of the seconds that ONE double-precision pass takes in this session, from the jobs that
    came back: add(seconds, passes) after each job.  seconds_per_pass() is the LARGER of the mean over all jobs so
    far and the mean over the last `recent` jobs (so a slowing process is seen at once and a fast spell is not
    trusted); before any job it is the initial value, which the caller sets prudently."""

    def __init__(self, initial=DEFAULT_SECONDS_PER_PASS, recent=5):
        self.initial = float(initial)
        self.keep = int(recent)
        self.total_seconds = 0.0
        self.total_passes = 0
        self.last = []

    def add(self, seconds, passes):
        passes, seconds = int(passes), float(seconds)
        if passes <= 0 or seconds < 0.0:
            return
        self.total_seconds += seconds
        self.total_passes += passes
        self.last = (self.last + [(seconds, passes)])[-self.keep:]

    def seconds_per_pass(self):
        if self.total_passes <= 0:
            return self.initial
        overall = self.total_seconds / self.total_passes
        recent = sum(s for s, _n in self.last) / max(sum(n for _s, n in self.last), 1)
        return max(overall, recent)


class BlockClock(object):
    """What one more block is expected to cost, from the last `recent` blocks: add(seconds it took to screen,
    passes it sent to double precision, passes it would need if EVERY concordant in-margin shot had to be
    re-evaluated -- the case of a p that ends with fewer than 20,000 of them).  The LARGEST of the recent values is
    used for each; before any block, DEFAULT_BLOCK_SECONDS and no pass."""

    def __init__(self, initial_seconds=DEFAULT_BLOCK_SECONDS, recent=5):
        self.initial_seconds = float(initial_seconds)
        self.keep = int(recent)
        self.last = []

    def add(self, screen_seconds, passes, passes_if_all=None):
        passes = int(passes)
        self.last = (self.last + [(float(screen_seconds), passes,
                                   passes if passes_if_all is None else max(int(passes_if_all), passes))])[-self.keep:]

    def screen_seconds(self):
        return max(t[0] for t in self.last) if self.last else self.initial_seconds

    def passes(self, all_of_them=False):
        if not self.last:
            return 0
        return max(t[2] if all_of_them else t[1] for t in self.last)

    def seconds(self, seconds_per_pass, all_of_them=False):
        """The time of one block: its screening, then its own double-precision passes."""
        return self.screen_seconds() + self.passes(all_of_them) * float(seconds_per_pass)


def backlog_seconds(pending_passes, seconds_per_pass):
    """The time the passes now waiting for double precision stand for."""
    return max(int(pending_passes), 0) * float(seconds_per_pass)


def must_wait_for_backlog(pending_passes, seconds_per_pass, limit_s=BACKLOG_WAIT_S):
    """True while the passes waiting stand for more than limit_s seconds: no new block is screened meanwhile.  The
    backlog is bounded by TIME, not by a number of passes (reports/44, B1)."""
    return backlog_seconds(pending_passes, seconds_per_pass) > float(limit_s)


def may_start_block(now, step_end, pending_passes, seconds_per_pass, block_seconds, reserve_s=STEP_END_RESERVE_S):
    """Plan section 2: "No block is started that could not be finished, with the double-precision passes then
    waiting, before the end of its step."  A block may start only when
        now + (passes waiting) x (seconds per pass) + (time of one block) + reserve_s  <=  step_end.
    pending_passes counts every pass that would have to be made if the p ended now.  step_end None: no end is known
    (a self-check), every block may start.  Nothing here looks at which decoder erred: a shot on which only the
    pipeline is wrong and a shot on which only the matcher is wrong are one pass each."""
    if step_end is None:
        return True
    need = backlog_seconds(pending_passes, seconds_per_pass) + max(float(block_seconds), 0.0) + float(reserve_s)
    return float(now) + need <= float(step_end)


# ----------------------------------------------------------------------------
# what may be said after a stop (plan section 5)
# ----------------------------------------------------------------------------

# Why a session ended with exit 10 (kept in the checkpoint as stop['kind']; f_summary.py reads it).  The plan names
# THREE causes after which a p that is "complete" or "cut" keeps its sentences; every other exit 10 is treated like
# exit 15 for that purpose: no sentence for any p (reports/44, N1).
STOP_CAP_F64 = "the cap of double-precision passes"
STOP_SIGNAL = "a signal"
STOP_KILLED = "the notebook killed from outside"         # the checkpoint still says 'running': nothing ended the run
STOPS_THAT_KEEP_SENTENCES = (STOP_CAP_F64, STOP_SIGNAL, STOP_KILLED)
STOP_DEFECT = "a defect: the program contradicts itself"
STOP_ERROR = "an unexpected error"
STOP_REFUSED = "a refused start"
STOP_CAP_SCREENED = "the cap of screened shots"
STOP_RULE2 = "stop rule 2"
STOP_SCREEN = "the screen disagrees with my copy"
STOP_UNKNOWN = "a cause that the checkpoint does not record"
# The checkpoint still says 'running' AND the run script saw the program's process end by itself (a crash, an
# error that the program could not write down): an unexpected error, not a kill from outside.
STOP_DIED = "an unexpected error: the program's process ended by itself and left its checkpoint saying 'running'"
# Exit codes of the program's process, as the run script sees them, that stand for a signal or a kill FROM OUTSIDE
# when the checkpoint still says 'running': 124 (the step's time limit fired: timeout sent TERM), 137 (KILL, by
# timeout or by anyone else) and 128 + the number of the signals HUP, INT and TERM.  Any other code there means
# that the process ended by itself.
PROCESS_CODES_OF_A_KILL = (124, 137, 129, 130, 143)


def stop_kind_of_an_open_checkpoint(process_exit_code=None):
    """Why a session stopped whose checkpoint still says 'running'.  When nothing is known of how the program's
    process ended (the summary is made by hand from what a killed notebook left), or when it ended by a signal or a
    kill, it is the plan's third cause: the notebook killed from outside.  When the run script saw the process end
    by itself with another code, it is an unexpected error (no sentence for any p)."""
    if process_exit_code is None:
        return STOP_KILLED
    try:
        rc = int(process_exit_code)
    except (TypeError, ValueError):
        return STOP_KILLED
    return STOP_KILLED if rc in PROCESS_CODES_OF_A_KILL else STOP_DIED


def stop_kind_from_reason(reason):
    """The kind of a stop from the text of its reason, for a checkpoint that holds no 'kind'.  Anything that is not
    recognised as one of the plan's three causes is STOP_UNKNOWN (and then no sentence is said)."""
    text = str(reason or "")
    if text.startswith("DEFECT"):
        return STOP_DEFECT
    if text.startswith("ERROR"):
        return STOP_ERROR
    if text.startswith("REFUSED"):
        return STOP_REFUSED
    if "CAP OF DOUBLE-PRECISION PASSES" in text:
        return STOP_CAP_F64
    if text.startswith("stopped by signal") or text.startswith("stopped by a signal"):
        return STOP_SIGNAL
    return STOP_UNKNOWN


def may_say_sentences(exit_code, p_status, stop_kind=None):
    """Plan section 5, "What may be said after a stop, fixed now": "After exit 15 no sentence is said for any p.
    After exit 10 (the cap of double-precision passes, a signal, the notebook killed from outside), a p whose status
    is "complete" or "cut" keeps its sentences, and the p that was in progress has none.  Nothing is resumed or
    repeated."

    Returns (the sentences of this p may be said, why).  exit_code is the session's (10 when the session did not end
    by itself); p_status is the p's status in the checkpoint; stop_kind says WHY the session ended with exit 10 (one
    of the STOP_* constants).

    EXIT 10 HAS TWO KINDS (reports/44, N1).  The plan lets a finished p keep its sentences after exit 10 for three
    causes only: the cap of double-precision passes, a signal, the notebook killed from outside
    (STOPS_THAT_KEEP_SENTENCES).  After any other exit 10 -- a "DEFECT" (the program found its own bookkeeping
    wrong), an unexpected error, a cause that is not recorded -- NO sentence is said for any p, exactly as after
    exit 15: the counts made before would stand on the word of a program that has just contradicted itself."""
    code = int(exit_code)
    if code == EXIT_SCREEN:
        return False, "after exit 15 (the screen disagrees with my copy) no sentence is said for any p"
    if code == EXIT_RULE2:
        return False, "stop rule 2 stopped the session before any shot"
    if code == EXIT_STOPPED:
        kind = stop_kind if stop_kind else STOP_UNKNOWN
        if kind not in STOPS_THAT_KEEP_SENTENCES:
            return False, ("after exit 10 by %s no sentence is said for any p, as after exit 15 (a finished p keeps "
                           "its sentences only after the cap of double-precision passes, a signal, or the notebook "
                           "killed from outside)" % (kind,))
        if p_status in ("complete", "cut"):
            return True, ("after exit 10 by %s a p whose status is 'complete' or 'cut' keeps its sentences (this one "
                          "is %s)" % (kind, p_status))
        return False, ("after exit 10 the p that was in progress has no sentence, and a p that was not started has "
                       "none (status: %s)" % (p_status,))
    if p_status in ("complete", "cut"):
        return True, "the p is %s" % (p_status,)
    return False, "the p is neither complete nor cut (status: %s)" % (p_status,)


def sample_digest(k, b, i, j):
    """The first 8 bytes (big-endian) of the SHA-256 of the shot's identity (module docstring)."""
    text = SAMPLE_TEXT % (int(k), int(b), int(i), int(j))
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")


def in_sample(k, b, i, j, denominator=SAMPLE_DENOMINATOR):
    """True when shot j of block i of (k, b) is in the sample '1 in <denominator>' fixed by a hash of the shot."""
    return sample_digest(k, b, i, j) < (1 << 64) // int(denominator)


def outcome_index(pipeline_wrong, matcher_wrong):
    """0 both right; 1 pipeline wrong only; 2 matcher wrong only; 3 both wrong (the order of CATS)."""
    return (1 if pipeline_wrong else 0) + (2 if matcher_wrong else 0)


def counts_dict(vec):
    v = [int(x) for x in vec]
    if len(v) != 4 or any(x < 0 for x in v):
        raise PlanError("four non-negative counts are needed, got %r" % (vec,))
    return dict(zip(CATS, v))


def counts_vec(d):
    return [int(d[c]) for c in CATS]


def apply_reevaluation(screen_counts, removed, added):
    """Section 2, 'every shot on which the screen's pipeline and the matcher differ is re-evaluated, and its counts
    are those of double precision'.  screen_counts: the four counts of a block by the screen.  removed: the four
    counts, BY THE SCREEN, of the re-evaluated discordant shots (so only 'pipeline wrong only' and 'matcher wrong
    only' may be non-zero).  added: the four counts of the SAME shots by double precision.  Returns the block's four
    counts; the number of shots is unchanged.  Raises PlanError on anything that does not add up."""
    s, r, a = [int(x) for x in screen_counts], [int(x) for x in removed], [int(x) for x in added]
    if len(s) != 4 or len(r) != 4 or len(a) != 4 or min(s + r + a) < 0:
        raise PlanError("four non-negative counts are needed: %r, %r, %r" % (screen_counts, removed, added))
    if r[CAT_BOTH_RIGHT] != 0 or r[CAT_BOTH_WRONG] != 0:
        raise PlanError("only discordant shots are counted again: %r" % (removed,))
    if r[CAT_PIPELINE_ONLY] != s[CAT_PIPELINE_ONLY] or r[CAT_MATCHER_ONLY] != s[CAT_MATCHER_ONLY]:
        raise PlanError("EVERY discordant shot of the block is re-evaluated: the screen counts %r, re-evaluated %r"
                        % (s, r))
    if sum(r) != sum(a):
        raise PlanError("the re-evaluated shots do not add up: %d by the screen, %d by double precision"
                        % (sum(r), sum(a)))
    out = [s[c] - r[c] + a[c] for c in range(4)]
    if min(out) < 0 or sum(out) != sum(s):
        raise PlanError("the four counts do not add up after the re-evaluation: %r" % (out,))
    return out


# ----------------------------------------------------------------------------
# the plan's numbers as a configuration, and what differs from them
# ----------------------------------------------------------------------------

def plan_numbers():
    return {
        "d": D, "T": T, "bases": list(BASES), "table": [list(r) for r in TABLE], "block_shots": BLOCK_SHOTS,
        "seed_base": SEED_BASE, "port_check_seed_base": PORT_CHECK_SEED_BASE, "margin": MARGIN_FAST,
        "delta_near_limit": DELTA_NEAR_LIMIT,
        "delta_all_limit": DELTA_ALL_LIMIT, "near_threshold": NEAR_THRESHOLD, "port_check_shots": PORT_CHECK_SHOTS,
        "sample_denominator": SAMPLE_DENOMINATOR, "sample_all_below": SAMPLE_ALL_BELOW,
        "cap_screened": CAP_SCREENED, "cap_f64": CAP_F64, "stim_version": STIM_VERSION,
        "pymatching_version": PYMATCHING_VERSION, "conf": CONF, "alpha_per_p": ALPHA_PER_P,
        "weights_sha256": FAST_SHA256, "check_versions": True, "check_plan": True,
    }


PLAN_KEYS = tuple(sorted(plan_numbers()))


def differences_from_plan(cfg):
    """The keys of cfg whose value is not the plan's (the self-checks change some; the session changes none)."""
    plan = plan_numbers()
    out = []
    for key in PLAN_KEYS:
        if json.dumps(cfg.get(key), sort_keys=True) != json.dumps(plan[key], sort_keys=True):
            out.append(key)
    return out


def validate_table(table, block_shots, cap_screened):
    """Raises PlanError on a table the program refuses.  Returns the total of shots it can make."""
    orders = [int(r[0]) for r in table]
    if not table or len(set(orders)) != len(orders) or min(orders) < 1:
        raise PlanError("the orders of the table must be distinct integers >= 1, got %r" % (orders,))
    total = 0
    for (k, p, n, m) in table:
        if not (0.0 < float(p) < 1.0) or float(m) < 0.0:
            raise PlanError("row %r of the table is not a noise strength with a time limit" % ((k, p, n, m),))
        nb = blocks_per_basis(n, block_shots)
        if nb > SEED_STEP_BASIS:
            raise PlanError("%d blocks per basis: the seed formula has room for %d" % (nb, SEED_STEP_BASIS))
        total += 2 * int(n)
    if total > int(cap_screened):
        raise PlanError("the table makes up to %d shots, more than the cap of %d" % (total, int(cap_screened)))
    return total


# ----------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def plan_check(path):
    """(the file is the pinned plan, its SHA-256 or None when it cannot be read)."""
    try:
        sha = sha256_file(path)
    except OSError:
        return False, None
    return sha == PLAN_F_SHA256, sha


def _jsonable(o):
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if hasattr(o, "tolist"):                       # numpy arrays and scalars, without importing numpy here
        return o.tolist()
    raise TypeError("not JSON serialisable: %r" % (type(o),))


def json_safe(o):
    """A copy of o that strict JSON can hold: a float that is not finite becomes its text ('nan', 'inf'), numpy
    values become Python values, keys become text, anything unknown becomes its repr.  Used where a file MUST be
    written whatever it holds (the checkpoint, the record of a disagreement)."""
    if isinstance(o, bool) or o is None or isinstance(o, (str, int)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else repr(o)
    if isinstance(o, dict):
        return dict((str(k), json_safe(v)) for k, v in o.items())
    if isinstance(o, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in o]
    if hasattr(o, "tolist"):
        return json_safe(o.tolist())
    return repr(o)


def write_json_strict(path, obj):
    """Atomic JSON write (temporary file + rename); NaN and infinities are refused (they are not JSON)."""
    text = json.dumps(obj, indent=1, sort_keys=True, allow_nan=False, default=_jsonable)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _self_check():
    """The plan's arithmetic (asserted at import: a wrong edit of a constant stops everything at once)."""
    assert [r[1] for r in TABLE] == [0.003, 0.002, 0.0015, 0.001] and [r[0] for r in TABLE] == [1, 2, 3, 4]
    assert [r[2] for r in TABLE] == [1000000, 3000000, 6000000, 20000000]
    assert [r[3] for r in TABLE] == [30, 60, 110, 260] and sum(r[3] for r in TABLE) == 460
    assert sum(2 * r[2] for r in TABLE) == CAP_SCREENED == 60000000 and CAP_F64 == 400000
    assert validate_table(TABLE, BLOCK_SHOTS, CAP_SCREENED) == CAP_SCREENED
    assert SEED_BASE == 20277000 and block_seed(1, 0, 0) == 20377000 and block_seed(4, 1, 199) == 20727199
    assert measurement_seed_range() == (20367000, 20727199)
    assert [port_check_seed(k, b) for k in (1, 4) for b in (0, 1)] == [20266910, 20266911, 20266940, 20266941]
    assert selfcheck_seeds_are_apart(SELFCHECK_SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE)
    assert not selfcheck_seeds_are_apart(SEED_BASE, SELFCHECK_PORT_CHECK_SEED_BASE)
    assert not selfcheck_seeds_are_apart(SELFCHECK_SEED_BASE, PORT_CHECK_SEED_BASE)
    assert ALPHA_PER_P == 0.0125 and len(PLAN_F_SHA256) == 64 and len(FAST_SHA256) == 64
    assert MARGIN_FAST == 0.014380839148401492 and (DELTA_NEAR_LIMIT, DELTA_ALL_LIMIT) == (1e-3, 1e-2)


_self_check()
