#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_core.py -- the numbers and the decision rules of session 6 of Idea A (PLAN_SESION_6.md, third text of 2026-11-22,
written before anything of the plan ran), as constants and PURE functions: the standard library
only (no numpy, no stim, no torch), so that every rule here can be checked anywhere in seconds
(src/tests/test_session6.py --pure).  It imports s5b_core.py (session 5, part B; also standard library only) for the
rules that did not change.  Nothing here evaluates a network or a matcher.  Nothing from NVIDIA is imported.

  the pins                   PLAN6_SHA256 (THE one constant for the plan: session6.py, vm/run_session6.sh and the
                             notebook read it from here), the SHA-256 of every input of plan section 0, the four
                             circuits at d = 17, the numbers of mechanisms, path 1 of each basis and its weight
  section 1                  the families in the plan's order A7, A8, R7, A5, A6 (the positive control first), their
                             sizes, sample sizes and seeds
  section 2                  the ledger's table (LEDGER_TABLE), its uses, the two guards (50,916 for every run but
                             the repeat of R4.2; 54,208 for the repeat) and the two reserves; reserve_split()
  section 3                  the port check (100 inputs per basis), the allowance of 5,500 with its rule of 256
  section 4                  first_hits() (the first 128 per basis), alternating_order() (by number of faults, 25
                             from X then 25 from Z in turn), nvidia_rows(), r42_outcome() (the three outcomes of R4.2
                             by exit code), r42_step() (no (hit, p) counts as held before R4.2 has the outcome 'ran'),
                             third_run_refusal() (the one further run, and no third)
  section 5                  largest_k_null() and hypergeom_interval() (exact, integers); readings(): the fifteen
                             sentences fixed in advance, each with an identifier, applied mechanically
  section 6                  the step limits and the exit codes of the session
  section 7                  parse_declaration(): SESSION6_EARLIER_RUNS.txt
  json_safe()                non-finite numbers written as text, so that the small results are strict JSON
  self_consistency()         the plan's arithmetic (raises AssertionError)
"""
from __future__ import annotations

import json
import math
import os

import s5b_core as K5

# ---- the plan's pin (ONE constant) ---------------------------------------------------------------------------------
# PLAN_SESION_6.md, third text (2026-11-22; its section 9 records what changed after the reading of the first text
# and after the reading of the code, reports/36; the second text had 51ec284e...fb540a0c).
# A change of the plan changes this value: the session refuses to start until the code pins the new text.
PLAN_NAME = "PLAN_SESION_6.md"
PLAN6_SHA256 = "e04c20057b0499c3351efa42045316a8ced31b2cb1abbcb8bdb2b96d59b4a2d6"
RULES_SHA256_KNOWN = "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
NVIDIA_COMMIT = "12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"

# ---- plan section 0: the inputs (folder session6_inputs/ of the code dataset) and their SHA-256 -------------------
INPUTS_DIR_NAME = "session6_inputs"
INPUT_FILES = {
    "compare_fast_d9_summary.json": "cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433",
    "s5b_rule3_ledger_fast.json": "5a6ea5a692c225cb952b9808d013842f2238a26762ba9feaf28ea903982db115",
    "s5b_fast_d17_summary.json": "532b100ff9a2e00b083412b39d5a0673098ed6b6bee0b05aa2ba8c5ecf58809b",
    "s5b_fast_d17_X_paths.json": "205e0322e1758126c139e0512c5f4c69015bdd5673ad6bc25aa53f03347f21ad",
    "s5b_fast_d17_Z_paths.json": "87f965f789bf82c4764d5234ef15420b140f18e302277fb2b451a17c3fc470b4",
}
PATH_FILES = {"X": "s5b_fast_d17_X_paths.json", "Z": "s5b_fast_d17_Z_paths.json"}
RADIUS_MODULE = "s5a_radius"            # part A's module for the matcher's guarantee: the session refuses to start without it
RADIUS_NEEDS = ("w_min_and_verdict", "w_min_of", "carrier_mask", "cross_type_components")

# ---- plan sections 0 and 1: the one distance, the circuits, path 1 --------------------------------------------------
D, T = 17, 17
PS = (0.006, 0.003)
REF_P = 0.006                            # mechanism index = position in the undecomposed model at p = 0.006
BASES = ("X", "Z")
PS_KEYS = tuple(K5.pk(p) for p in PS)
HALF_DISTANCE = 8.5                      # half the code distance at d = 17
# the four circuits at d = 17 as session 5, part B, recorded them (s5b_fast_d17_summary.json, 'bases' ->
# 'circuit_sha256'); the plan prints their first eight and last seven characters
CIRCUITS_D17 = {
    "X": {"0.006": "e778f3e05345f9d5f951f877eda23667ca32b3246788bfaa6a069321af5f479a",
          "0.003": "4f03e697284c60746bba2b27d7f1d02bc06a9704f98e6837fd97a9dc31f6b451"},
    "Z": {"0.006": "ac7334d422179022d90024c00edfbfb33054b29afcbb9d8802606edf7696915e",
          "0.003": "aae2f9c252a42cbda7b09e2d4100f320f737a1a5d0dca508bc123ced2bbe2929"}}
CIRCUITS_AS_PRINTED = {"X": {"0.006": ("e778f3e0", "f5f479a"), "0.003": ("4f03e697", "1f6b451")},
                       "Z": {"0.006": ("ac7334d4", "696915e"), "0.003": ("aae2f9c2", "bbe2929")}}
N_MECH_D17 = {"X": 94839, "Z": 94838}    # mechanisms of the undecomposed models
N_DET_D17 = 4896                         # 2 T h detectors, h = (d^2 - 1) / 2 = 144
# path 1 of each basis, IN PATH ORDER (the stored kept[0].mechanisms of the two path files: the order of the walk)
PATH1 = {
    "X": (2447, 2418, 2811, 3154, 3497, 3840, 4183, 4526, 4869, 5212, 5555, 5898, 6241, 6584, 6927, 7270, 7554),
    "Z": (9063, 8989, 8895, 8806, 8712, 8623, 8529, 8440, 8346, 8257, 8163, 8074, 7980, 7891, 7796, 7717, 7726)}
PATH1_WEIGHT = {"X": 64.03748875113983, "Z": 64.5631147661998}
PATH_LEN = 17
PATH_WEIGHT_REL_TOL = 1e-9               # the recomputed weight of path 1 against the stored one (NOT in the plan)

# ---- plan section 1: the families -----------------------------------------------------------------------------------
# the plan's order (third text): the positive control first -- the samples A7 and A8, then R7 (after A8 of both
# bases), then the exhaustive A5 and A6; inside a family basis X then Z.  An allowance or a time that ends early
# takes the end of A6, not the families in which hits are expected.
FAMILIES = ("A7", "A8", "R7", "A5", "A6")
FAM_SIZE = {"A5": 5, "A6": 6, "A7": 7, "A8": 8, "R7": 7}
FAM_KIND = {"A5": "all", "A6": "all", "A7": "sample", "A8": "sample", "R7": "children"}
MIN_SIZE, MAX_SIZE = 5, 8
SAMPLE_N = {"A7": 400, "A8": 300}
SAMPLE_SEEDS = {"A7": {"X": 20266003, "Z": 20266004}, "A8": {"X": 20266005, "Z": 20266006}}
R7_PARENT, R7_MAX = "A8", 300            # R7: the subsets of seven of the hits of A8, at most 300 per basis
CANDIDATES_PLANNED = 39128               # 800 + 600 + at most 600 + 12,376 + 24,752
TWO_PATH_SAMPLE = 200
TWO_PATH_SEEDS = {"X": 20266041, "Z": 20266042}
SIZE_WORD = {5: "five", 6: "six", 7: "seven", 8: "eight"}

# ---- plan section 3 ---------------------------------------------------------------------------------------------------
MARGIN_FAST = K5.MARGIN_FAST             # 0.014380839148401492 (rule 1b margin of the Fast model, session 1)
DELTA_NEAR_LIMIT, DELTA_ALL_LIMIT, NEAR_THRESHOLD = 1e-3, 1e-2, 1.0
SAMPLE_DENOMINATOR = 100                 # the 1 % sample by SHA-256, as PLAN_SESION_4.md
BATCH = 256
F64_ALLOWANCE = 5500                     # double-precision evaluations of the search, over all runs of the session
F64_RESERVE = 256                        # no batch is screened unless this many of the allowance are left
PORT_CHECK_SEEDS = {"X": 20266051, "Z": 20266052}
PORT_CHECK_SHOTS = 30                    # per p
PORT_CHECK_PATH_SUBSETS_PER_SIZE = 5     # 20 subsets of five to eight mechanisms of path 1, five of each size
PORT_CHECK_RANDOM_SETS = 19              # symptoms of five to eight random mechanisms of the model
PORT_CHECK_INPUTS = 2 * PORT_CHECK_SHOTS + 4 * PORT_CHECK_PATH_SUBSETS_PER_SIZE + PORT_CHECK_RANDOM_SETS + 1   # 100

# ---- plan section 4 ---------------------------------------------------------------------------------------------------
LIST_LIMIT = 128                         # per basis: the first 128 hits by (number of faults, record)
ORDER_CHUNK = 25                         # R4.3 and R4.4: inside one number of faults, 25 from X then 25 from Z in turn
NVIDIA_MIN_ROWS = 256
NVIDIA_PASSES_PER_ROW = 5                # fp64, asshipped, asshipped_nocompile, the unmodified program twice (per p)
R42_BATCH_EXACT = 64                     # reference_dump.py --batch-exact (session 5 used 64 at d' = 21)
R42_SETUP_MIN, R42_DUMP_MIN, R42_CONFIRM_MIN = 10, 20, 10
R43_BUDGET_MIN, R44_LIMIT_MIN = 120.0, 40.0
R44_MAX_EVENTS, R44_MAX_EVENTS_LOW = 24, 20
R42_RAN, R42_HARD, R42_NOT_DECIDED = "ran", "a hard check failed", "not decided"

# ---- plan section 6: the step limits in minutes (325 in all) and the exit codes of the session --------------------
STEP_LIMITS_MIN = (("00 set-up and input checks", 15), ("01 self-checks and the port check", 30),
                   ("02 the search", 70), ("03 NVIDIA's set-up and R4.2", 40), ("04 R4.3", 120), ("05 R4.4", 40),
                   ("06 summary", 10))
SEARCH_LIMIT_MIN, SEARCH_CHECKS_MIN = 70, 10          # of the 70 minutes, 10 for the checks after the families
EXIT_NO_HIT, EXIT_HITS, EXIT_CERTIFIED, EXIT_INCOMPLETE = 0, 20, 21, 14
EXIT_STOPPED_EARLY, EXIT_RULE_1_2, EXIT_DEFECT, EXIT_SCREEN = 10, 11, 13, 15
EXIT_TEXT = {0: "all steps ran and no hit", 20: "hits, none certified",
             21: "AT LEAST ONE CERTIFIED FAILING SET (R4.2, R4.3 and R4.4 hold at the same p)",
             14: "the steps ended with something incomplete (the search cut, or a certificate not completed)",
             10: "stopped early (a refused start, a failed self-check, a port check or a search that could not run)",
             11: "stopped by rule 1 or 2 (a correction on the zero syndrome, or a failed hard check on NVIDIA's module)",
             13: "a defect", 15: "the screen disagrees with my copy"}
STOP_CODES = (10, 11, 13, 15)

# ---- plan section 2: the ledger of rule 3 of the Fast model ---------------------------------------------------------
RULE3_CAP = 500000
S3_FAST_TOTAL = 131291                   # session 3's ledger
PART_A_COUNTED = 1566                    # session 5, part A
PART_B_COUNTED = 312935                  # session 5, part B (its ledger: prior 132,857 + 312,935 started)
PRIOR_S6 = S3_FAST_TOTAL + PART_A_COUNTED + PART_B_COUNTED       # 445,792
REMAINING = RULE3_CAP - PRIOR_S6                                 # 54,208
U_PC_SCREEN, U_PC_F64 = "port_check_screen", "port_check_f64"
U_SCREEN, U_F64 = "search_screen", "search_f64"
U_REEVAL, U_R43, U_NVIDIA = "rule4_reevaluation", "r43_passes", "nvidia_rows"
# passes that no row of the plan's table foresees (a certificate repeated after R4.3's memory guard): they come from
# what the rows of the search left unused, never from the reserves (plan section 7 d)
U_REEVAL_AGAIN, U_R43_AGAIN = "rule4_reevaluation_again", "r43_passes_again"
U_NVIDIA_REPEAT = "nvidia_rows_repeat_r42"                       # the repeat of R4.2: a use of its own
PLANNED_USE = (
    ("port check of the screen (100 inputs per basis, screen and double precision)", 400, (U_PC_SCREEN, U_PC_F64)),
    ("candidates, screened once each", 39128, (U_SCREEN,)),
    ("double-precision evaluations of the search: at most", 5500, (U_F64,)),
    ("rule 4: one double-precision re-evaluation per hit of the list (128 per basis)", 256, (U_REEVAL,)),
    ("R4.3: two interval passes per such hit", 512, (U_R43,)),
    ("NVIDIA's module on those hits: 5 per row, basis and p; 256 rows per basis with hits", 5120, (U_NVIDIA,)))
PLANNED_TOTAL = 50916
RESERVE_1, RESERVE_2 = 2692, 600         # reserve 1: only a repeat of R4.2; reserve 2: the deposit's script, 3 x 200
GUARD_ORDINARY = PLANNED_TOTAL           # every run but the repeat of R4.2: nothing above 50,916 for the session
GUARD_REPEAT_R42 = REMAINING             # the repeat of R4.2: 54,208
SEARCH_SIDE_USES = (U_PC_SCREEN, U_PC_F64, U_SCREEN, U_F64, U_REEVAL_AGAIN, U_R43_AGAIN)
SEARCH_SIDE_TOTAL = 400 + 39128 + 5500   # 45,028: the rows of the port check and of the search
ROW_CAPS = {U_REEVAL: 256, U_R43: 512, U_NVIDIA: 5120}
ALL_USES = SEARCH_SIDE_USES + (U_REEVAL, U_R43, U_NVIDIA, U_NVIDIA_REPEAT)
LEDGER_TABLE = {"cap": RULE3_CAP, "prior_base": PRIOR_S6, "search_side": SEARCH_SIDE_TOTAL,
                "f64_allowance": F64_ALLOWANCE, "row_caps": dict(ROW_CAPS), "guard_ordinary": GUARD_ORDINARY,
                "guard_repeat_r42": GUARD_REPEAT_R42, "reserve_1": RESERVE_1, "reserve_2": RESERVE_2}
LEDGER_NAME = "s6_rule3_ledger_fast.json"
PASSES_NAME = "s6_passes_counted_apart.json"
LEDGER_RUNS_KEY = "session6_runs_in_prior"
PRIOR_DIR_NAME = "session6_prior"
DECLARATION_NAME = "SESSION6_EARLIER_RUNS.txt"
DECLARATION_KEY = "earlier_runs_of_session6"
MODES = ("session", "no-screen", "repeat-r42")                  # vm/run_session6.sh (IDEA_A_S6_MODE)
FURTHER_RUN_KEY = "further_run"          # the ledger's record of THE one further run (plan section 4: no third run)

CAUSE_SCREEN_HIT, CAUSE_IN_MARGIN, CAUSE_SAMPLE = K5.CAUSE_SCREEN_HIT, K5.CAUSE_IN_MARGIN, K5.CAUSE_SAMPLE
VERDICT_BELOW, VERDICT_ABOVE, VERDICT_EQUAL = K5.VERDICT_BELOW, K5.VERDICT_ABOVE, K5.VERDICT_EQUAL
pk = K5.pk
hit_id = K5.hit_id                       # "d17:X:123": distance, basis, record of the search
reevaluation_order = K5.reevaluation_order


class Refused(Exception):
    """An input, a pin, a declaration or a guard of the plan says no: nothing is evaluated (exit code 2 of a step)."""


def search_tag(d=D):
    """The prefix of the files of the search ('s6_fast_d17')."""
    return "s6_fast_d%d" % (int(d),)


def search_dir(out, d=D):
    return os.path.join(out, "search_d%d" % (int(d),))


def nvidia_dir(out, d=D):
    """Where R4.2 writes: nvidia_plan.json, r42_outcome.json, ref_nvidia/ (the dump), confirm_nvidia/."""
    return os.path.join(out, "nvidia_d%d" % (int(d),))


def population(family, path_len=PATH_LEN):
    """The number of subsets of the family's size of a path of path_len mechanisms."""
    return math.comb(int(path_len), int(FAM_SIZE[family])) if int(FAM_SIZE[family]) <= int(path_len) else 0


def candidates_per_basis(family, path_len=PATH_LEN):
    """What the plan's table gives one basis for a family (R7: its ceiling)."""
    if FAM_KIND[family] == "all":
        return population(family, path_len)
    if FAM_KIND[family] == "sample":
        return int(SAMPLE_N[family])
    return int(R7_MAX)


# ----------------------------------------------------------------------------
# section 2: the reserves, NVIDIA's rows
# ----------------------------------------------------------------------------

def reserve_split(session_total, table=None):
    """What the session's passes above the planned total draw from the two reserves: first reserve 1, then reserve 2
    (plan section 2).  session_total: every pass the session counted in all its runs, the repeat of R4.2 included.
    Returns {'above_planned', 'reserve_1_used', 'reserve_2_used', 'reserve_2_touched'}."""
    t = table or LEDGER_TABLE
    above = max(0, int(session_total) - int(t["guard_ordinary"]))
    r1 = min(above, int(t["reserve_1"]))
    r2 = above - r1
    return {"above_planned": above, "reserve_1_used": r1, "reserve_2_used": r2, "reserve_2_touched": r2 > 0}


def nvidia_rows(hits_per_basis, min_rows=NVIDIA_MIN_ROWS, n_ps=len(PS), per_row=NVIDIA_PASSES_PER_ROW):
    """(bases with hits, rows per basis, passes): every basis with hits has max(256, hits of a basis) rows (the hit
    rows repeated); the ledger gets rows x bases x p x 5 BEFORE the dump is launched.  With the list of 128 per basis
    the rows are always 256: 2,560 passes with one basis, 5,120 with two."""
    return K5.nvidia_rows(hits_per_basis, min_rows=min_rows, n_ps=n_ps, per_row=per_row)


def ledger_rows(by_use, by_use_in_prior=None, table=None):
    """The plan's table against what was counted: rows (text, uses, planned, earlier runs, this run, beyond the row)
    and the totals, for the summary.  A use the table does not name is listed with planned 0."""
    t = table or LEDGER_TABLE
    now = dict((str(k), int(v)) for k, v in (by_use or {}).items())
    old = dict((str(k), int(v)) for k, v in (by_use_in_prior or {}).items())
    rows, seen = [], set()
    extra = (("passes that no row foresees, taken from what the rows of the search left unused (section 7 d)", 0,
              (U_REEVAL_AGAIN, U_R43_AGAIN)),
             ("the repeat of R4.2 (a use of its own; guard 54,208)", 0, (U_NVIDIA_REPEAT,)))
    for text, planned, uses in tuple(PLANNED_USE) + extra:
        seen.update(uses)
        a, b = sum(old.get(u, 0) for u in uses), sum(now.get(u, 0) for u in uses)
        rows.append({"use": text, "keys": list(uses), "planned": int(planned), "earlier_runs": a, "this_run": b,
                     "beyond_this_row": max(0, a + b - int(planned))})
    for key in sorted((set(now) | set(old)) - seen):
        rows.append({"use": key, "keys": [key], "planned": 0, "earlier_runs": old.get(key, 0),
                     "this_run": now.get(key, 0), "beyond_this_row": old.get(key, 0) + now.get(key, 0)})
    total = sum(r["earlier_runs"] + r["this_run"] for r in rows)
    side = sum(old.get(u, 0) + now.get(u, 0) for u in SEARCH_SIDE_USES)
    repeat = old.get(U_NVIDIA_REPEAT, 0) + now.get(U_NVIDIA_REPEAT, 0)
    out = {"rows": rows, "counted_by_the_session": total, "counted_in_this_run": sum(r["this_run"] for r in rows),
           "counted_in_earlier_runs": sum(r["earlier_runs"] for r in rows), "planned_total": int(t["guard_ordinary"]),
           "ordinary_passes": total - repeat, "ordinary_guard": int(t["guard_ordinary"]),
           "repeat_r42_passes": repeat, "repeat_guard": int(t["guard_repeat_r42"]),
           "search_side_counted": side, "search_side_rows": int(t["search_side"]),
           "total_of_rule_3": int(t["prior_base"]) + total, "cap": int(t["cap"])}
    out.update(reserve_split(total, t))
    return out


# ----------------------------------------------------------------------------
# section 4: the list, the order of R4.3 and R4.4, the outcome of R4.2
# ----------------------------------------------------------------------------

def first_hits(hits, limit=LIST_LIMIT):
    """The list of one basis: its first `limit` hits by (number of faults, evaluation order in the basis, which is
    the record of the search)."""
    return K5.first_hits(hits, limit)


def beyond_by_size(hits, listed):
    """{number of faults: hits of one basis that are beyond its list}."""
    on = set(int(h["record"]) for h in listed)
    out = {}
    for h in hits:
        if int(h["record"]) not in on:
            k = int(h["n_faults"])
            out[k] = out.get(k, 0) + 1
    return out


def alternating_order(lists, chunk=ORDER_CHUNK, bases=BASES):
    """PLAN_SESION_6.md section 4: R4.3 and R4.4 take the hits by number of faults and, inside one number of faults,
    `chunk` (25) from X then 25 from Z in turn, each in the order of its list; a basis with none left at that size is
    skipped.  lists: {basis: [hits in the order of the list of that basis]}.  Returns the hits in the order in which
    the certificates are made."""
    if int(chunk) < 1:
        raise ValueError("at least one hit is taken at a time")
    for b in bases:
        keys = [K5.list_key(h) for h in (lists.get(b) or [])]
        if keys != sorted(keys):
            raise ValueError("the list of basis %s is not in the order of the list" % (b,))
        if any(str(h["basis"]) != b for h in (lists.get(b) or [])):
            raise ValueError("a hit of another basis is in the list of basis %s" % (b,))
    sizes = sorted(set(int(h["n_faults"]) for b in bases for h in (lists.get(b) or [])))
    out = []
    for k in sizes:
        per = dict((b, [h for h in (lists.get(b) or []) if int(h["n_faults"]) == k]) for b in bases)
        pos = dict((b, 0) for b in bases)
        while any(pos[b] < len(per[b]) for b in bases):
            for b in bases:
                take = per[b][pos[b]:pos[b] + int(chunk)]
                out.extend(take)
                pos[b] += len(take)
    return out


def r42_outcome(prepared, reserved, dump_rc, manifest_present, confirm_rc, hard=(), incomplete=(), errors=(),
                problems=()):
    """PLAN_SESION_6.md section 4, R4.2: its three outcomes, mechanically.
      (b) R42_HARD          a hard check failed: the comparison's code 1, or its summary lists a hard difference
      (a) R42_RAN           every case of the dump is complete and the comparison ended with its code 30 or 0
      (c) R42_NOT_DECIDED   anything else: NVIDIA's code could not be prepared; its rows could not be reserved; the
                            dump crashed, was cut by its limit or is incomplete in a basis, a p or a mode; the
                            comparison ended with 7 or 9 (or was not run, or was cut)
    prepared, reserved: booleans; dump_rc, confirm_rc: exit codes or None (not launched); manifest_present: the dump
    left its MANIFEST.json; hard, incomplete, errors: the comparison's own lists; problems: the dump's own list.
    Returns (outcome, [reasons])."""
    if confirm_rc == 1 or list(hard or ()):
        return R42_HARD, ["the comparison found a failed hard check (its exit code %r; %d hard line(s))"
                          % (confirm_rc, len(list(hard or ())))]
    why = []
    if not prepared:
        why.append("NVIDIA's code could not be prepared")
    if not reserved:
        why.append("NVIDIA's rows were not reserved in the ledger")
    if dump_rc is None:
        why.append("the dump was not launched")
    elif int(dump_rc) != 0:
        why.append("the dump ended with exit code %s (it crashed, was cut by its limit, or is incomplete)" % (dump_rc,))
    if dump_rc is not None and not manifest_present:
        why.append("the dump left no MANIFEST.json")
    if list(problems or ()):
        why.append("the dump recorded %d problem(s)" % (len(list(problems)),))
    if confirm_rc is None:
        why.append("the comparison was not run")
    elif int(confirm_rc) not in (0, 30):
        why.append("the comparison ended with exit code %s (7 incomplete, 9 a program error, 124 its limit)" % (confirm_rc,))
    if list(incomplete or ()):
        why.append("the comparison lists %d incomplete case(s)" % (len(list(incomplete)),))
    if list(errors or ()):
        why.append("the comparison lists %d program error(s)" % (len(list(errors)),))
    return (R42_RAN, []) if not why else (R42_NOT_DECIDED, why)


def r42_step(outcome, found, why_found=None):
    """PLAN_SESION_6.md section 4, outcome (c), third text: "R4.2 is 'not decided' for EVERY hit of the list ... A
    dump that is incomplete certifies nothing, whatever the comparison says of the cases that did run: no (hit, p)
    counts as held before R4.2 has the outcome (a)".
    outcome: the recorded outcome of R4.2 (R42_RAN, R42_HARD, R42_NOT_DECIDED, or None when none is recorded);
    found, why_found: what the comparison says of ONE (hit, p) (True / False / None, and why None).
    Returns (the value of the step R4.2 for that (hit, p), the reason when it is None): the comparison's own value
    only when the outcome is 'ran'; otherwise None, whatever the comparison found (which the summary reports apart,
    as information)."""
    if outcome == R42_RAN:
        return found, why_found
    return None, ("R4.2 is 'not decided' for every hit of the list (its outcome: %s): no (hit, p) counts as held before "
                  "R4.2 has the outcome 'ran' (PLAN_SESION_6.md section 4)" % (outcome or "none recorded",))


def list_digest_text(rows_per_basis):
    """The text whose SHA-256 identifies a list sent to NVIDIA's module: per basis, in the order of the list, the
    record and the members of every hit.  rows_per_basis: {basis: [{'record', 'members'}]} (the 'rows' of
    <tag>_hits_for_nvidia.json)."""
    return json.dumps(dict((str(b), [[int(r["record"]), sorted(int(m) for m in r["members"])] for r in lst])
                           for b, lst in sorted((rows_per_basis or {}).items())), sort_keys=True)


def repeat_r42_refusal(records, list_digest, code_now):
    """PLAN_SESION_6.md sections 2 and 4: why the repeat of R4.2 may NOT be made, or None when it may.  It is made
    only after a first R4.2 whose rows were reserved and whose outcome was (c) 'not decided' (or that ended before
    its outcome was recorded); only once; only for the whole list of the first run; and with confirm_hits.py and my
    copy unchanged (their SHA-256 compared with the first run's) -- and the driver reference_dump.py too, since only
    its ARGUMENTS and the run script may change.
    records: the ledger's records ('r42_first' {rows, list_digest, code_sha256}, 'r42_outcome_first' {outcome},
    'repeat_r42'); list_digest: of this run's list; code_now: {'confirm_hits.py', 'reference_dump.py', 'my_copy'
    {file: sha}} of this run."""
    records = records or {}
    first = records.get("r42_first")
    if not first:
        return ("the ledger records no first R4.2 whose rows were reserved: there is nothing to repeat (an R4.2 that "
                "never reserved its rows is made as a first one, in the mode 'no-screen')")
    oc = (records.get("r42_outcome_first") or {}).get("outcome")
    if oc == R42_RAN:
        return "R4.2 ran in the first run (every case complete, the comparison ended with 30 or 0): it is not repeated"
    if oc == R42_HARD:
        return "a hard check of R4.2 failed in the first run: a defect, the session stopped; nothing is repeated"
    if records.get("repeat_r42"):
        return "a repeat of R4.2 is already recorded in the ledger: there is no third run"
    if str(first.get("list_digest")) != str(list_digest):
        return "the list of this run is not the list whose rows the first run reserved: the repeat is for the whole list"
    then, now = first.get("code_sha256") or {}, code_now or {}
    diff = [n for n in ("confirm_hits.py", "reference_dump.py") if then.get(n) != now.get(n) or not now.get(n)]
    mine_then, mine_now = then.get("my_copy") or {}, now.get("my_copy") or {}
    diff += ["my copy: " + n for n in sorted(set(mine_then) | set(mine_now)) if mine_then.get(n) != mine_now.get(n)]
    if diff or not mine_now:
        return ("these files are not the first run's (SHA-256): %s; the repeat is made with confirm_hits.py and my copy "
                "unchanged and with changes only in the arguments of the driver or in the run script"
                % (", ".join(diff) or "no SHA-256 of my copy was given",))
    return None


def third_run_refusal(earlier_records):
    """PLAN_SESION_6.md section 4, third text: "There is no third run: a later run of any kind (one that screens
    nothing, or the repeat of R4.2) is the one further run, and the programs refuse another."
    earlier_records: the records of the ledger of the EARLIER run that travelled in session6_prior/ (s6_ledger.
    read_prior: info['records']).  A run in a mode other than 'session' writes FURTHER_RUN_KEY into its own ledger
    when it reserves NVIDIA's rows or starts R4.3 or R4.4 (s6_ledger.Ledger6.mark_further_run); a run whose earlier
    ledger holds that record would be a third run.  Returns why this run may NOT start -- whatever its mode: a run
    in the mode 'session' after the further run would be a third run too -- or None when it may."""
    rec = (earlier_records or {}).get(FURTHER_RUN_KEY)
    if not rec:
        return None
    rec = rec if isinstance(rec, dict) else {}
    return ("the ledger of the earlier run records that the one further run of session 6 was already made (mode %s, "
            "step %s, %s): there is no third run (PLAN_SESION_6.md section 4); the author decides with the ledger in "
            "front of him" % (rec.get("mode"), rec.get("step"), rec.get("utc")))


# ----------------------------------------------------------------------------
# section 5: the exact numbers of the samples
# ----------------------------------------------------------------------------

def largest_k_null(N, n, num=1, den=20):
    """Plan section 5: for a sample of n WITHOUT a hit among the N subsets of a size, the largest number K of failing
    subsets of that path that this leaves possible at 95 %: the largest K with C(N - K, n) / C(N, n) >= 0.05.  Exact
    (integers)."""
    N, n = int(N), int(n)
    if not (0 <= n <= N):
        raise ValueError("a sample of %d from %d" % (n, N))
    total = math.comb(N, n)
    lo, hi = 0, N - n                    # C(N - K, n) falls with K and is 0 beyond N - n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(den) * math.comb(N - mid, n) >= int(num) * total:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _hyper_tail(N, K, n, x, upper):
    """(numerator, denominator) of P(X >= x) (upper) or P(X <= x) for X hypergeometric: K failing among N, n drawn."""
    den = math.comb(N, n)
    rng = range(max(x, 0), min(K, n) + 1) if upper else range(max(0, n - (N - K)), min(x, K, n) + 1)
    num = 0
    for i in rng:
        num += math.comb(K, i) * math.comb(N - K, n - i)
    return num, den


def hypergeom_interval(N, n, x, num=1, den=40):
    """The exact two-sided interval (95 % with num / den = 1 / 40 = 0.025 in each tail) for the number K of failing
    subsets among the N of a population, when a uniform sample of n WITHOUT replacement holds x of them:
    K_low = the smallest K with P(X >= x | K) > 0.025, K_high = the largest K with P(X <= x | K) > 0.025.  Integers
    only.  Returns (K_low, K_high)."""
    N, n, x = int(N), int(n), int(x)
    if not (0 <= x <= n <= N):
        raise ValueError("x = %d hits in a sample of %d from %d" % (x, n, N))
    k_min, k_max = x, N - (n - x)        # the values of K that can give x hits at all

    def upper_ok(K):                     # P(X >= x | K) > num / den; rises with K
        a, b = _hyper_tail(N, K, n, x, True)
        return int(den) * a > int(num) * b

    def lower_ok(K):                     # P(X <= x | K) > num / den; falls with K
        a, b = _hyper_tail(N, K, n, x, False)
        return int(den) * a > int(num) * b

    lo, hi = k_min, k_max
    while lo < hi:
        mid = (lo + hi) // 2
        if upper_ok(mid):
            hi = mid
        else:
            lo = mid + 1
    k_low = lo
    lo, hi = k_min, k_max
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if lower_ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return k_low, lo


# ----------------------------------------------------------------------------
# strict JSON
# ----------------------------------------------------------------------------

def json_safe(obj):
    """The same object with every float that is not finite written as text ('Infinity', '-Infinity', 'NaN'), so that
    a file of the small results is strict JSON (part A's module stores an infinite weight for a class without a
    matching; reports/30).  Dictionaries, lists and tuples are walked; keys become text."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj:
            return "NaN"
        if obj in (float("inf"), float("-inf")):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return dict((str(k), json_safe(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in (sorted(obj) if isinstance(obj, (set, frozenset)) else obj)]
    return obj


def _plain(o):
    """For json.dumps: numpy scalars and arrays (anything with tolist()), sets and tuples as plain Python."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError("not JSON serialisable: %r" % (type(o),))


def write_json_strict(path, obj):
    """Atomic write (temporary file + rename) of STRICT JSON: numpy values become plain numbers, and a number that is
    not finite becomes text (json_safe), so that no file of the small results holds the tokens NaN or Infinity."""
    data = json_safe(json.loads(json.dumps(obj, default=_plain)))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# section 7: the declaration of earlier runs
# ----------------------------------------------------------------------------

def parse_declaration(text):
    """The number of earlier runs of session 6 THAT STARTED ANY EVALUATION, declared in SESSION6_EARLIER_RUNS.txt:
    one line 'earlier_runs_of_session6: N' (N >= 0); lines starting with '#' and empty lines are ignored.  Anything
    else is refused (ValueError): the run script then does not start."""
    return K5.parse_declaration(text, key=DECLARATION_KEY)


# ----------------------------------------------------------------------------
# section 5: the sentences fixed in advance, applied mechanically
# ----------------------------------------------------------------------------

def _n(v):
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _f(n):
    return "{:,}".format(_n(n))


def _size_word(k):
    return SIZE_WORD.get(int(k), str(k))


def _fam_bases(facts, fam):
    return ((facts.get("families") or {}).get(fam) or {}).get("bases") or {}


def _fam(facts, fam):
    return (facts.get("families") or {}).get(fam) or {}


def examined_text(facts, size):
    """What was examined at one number of faults, with the numbers actually evaluated (plan section 5): 'all N
    subsets ...' where an exhaustive family ended, 'the first m in the order of enumeration' where it did not (which
    is neither a sample nor 'all'), a sample with its size, R7 as adaptive.  Returns (text, hits at this size)."""
    parts, hits = [], 0
    bases = list(facts.get("bases") or BASES)
    for fam in FAMILIES:
        info = _fam(facts, fam)
        if _n(info.get("size")) != int(size):
            continue
        kind, pop = info.get("kind"), _n(info.get("population"))
        per = _fam_bases(facts, fam)
        ev = dict((b, _n((per.get(b) or {}).get("evaluated"))) for b in bases)
        hits += sum(_n((per.get(b) or {}).get("hits")) for b in bases)
        if kind == "all":
            if all(ev[b] == pop and (per.get(b) or {}).get("ended") for b in bases):
                parts.append("all %s subsets of %s mechanisms of one minimum-weight logical path per basis"
                             % (_f(pop), _size_word(size)))
            else:
                bits = []
                for b in bases:
                    if ev[b] == pop and (per.get(b) or {}).get("ended"):
                        bits.append("basis %s: all %s" % (b, _f(pop)))
                    elif ev[b] == 0:
                        bits.append("basis %s: none (the family was not reached)" % (b,))
                    else:
                        bits.append("basis %s: the first %s in the order of enumeration of the %s (the family did not "
                                    "end: neither a sample nor 'all')" % (b, _f(ev[b]), _f(pop)))
                parts.append("of the subsets of %s mechanisms of one minimum-weight logical path per basis, %s"
                             % (_size_word(size), "; ".join(bits)))
        elif kind == "sample":
            n = _n(info.get("planned"))
            bits = []
            for b in bases:
                e = per.get(b) or {}
                if ev[b] == n and e.get("ended"):
                    t = "basis %s: a uniform sample of %s of the %s subsets of %s" % (b, _f(n), _f(pop), _size_word(size))
                    if _n(e.get("hits")) == 0 and e.get("k_null") is not None:
                        t += (" (no hit: at 95 %% this leaves at most %s failing subsets of %s on that path possible)"
                              % (_f(e.get("k_null")), _size_word(size)))
                    bits.append(t)
                elif ev[b] == 0:
                    bits.append("basis %s: none of the sample (the family was not reached)" % (b,))
                else:
                    bits.append("basis %s: the first %s drawn of a sample of %s of the %s subsets of %s (the sample "
                                "was cut: given without an interval)" % (b, _f(ev[b]), _f(n), _f(pop), _size_word(size)))
            parts.append("; ".join(bits))
        else:
            tot = sum(ev.values())
            if tot:
                parts.append("%s subsets of %s obtained by removing one mechanism from a hit of %s (family R7, adaptive: "
                             "%s)" % (_f(tot), _size_word(size), R7_PARENT,
                                      ", ".join("basis %s %s" % (b, _f(ev[b])) for b in bases)))
    if not parts:
        return "nothing was examined at %s faults" % (_size_word(size),), hits
    return "; ".join(parts), hits


def readings(facts):
    """Which sentences of PLAN_SESION_6.md section 5 apply, each with its identifier.  facts (built by
    s6_summary.facts_for_readings from the files of the session; every key may be missing):
        'stopped'      None, or {'code', 'why', 'hard_check_failed'} when the session stopped (codes 10, 11, 13, 15)
        'searched'     the search stored candidates and wrote its hit file
        'bases'        the bases searched
        'families'     {family: {'size', 'kind', 'population', 'planned', 'bases': {basis: {'evaluated', 'ended',
                       'hits', 'hits_p' {p: n}, 'k_null', 'interval' [K_low, K_high] or None}}}}
        'hits_total', 'hits_by_size' {size: n}, 'candidates', 'decided_by_the_screen_alone'
        'screen_inside_margin'  candidates with a screen decision inside the margin (the screen's own count)
        'inside_margin'         candidates whose stored margin is inside it (double precision where re-evaluated)
        'certified'    [{'id', 'size', 'family', 'basis', 'ps' [...], 'a2' {p: verdict}}]; with the strict reading of
                       plan section 4 (r42_step) it is empty unless the outcome of R4.2 is 'ran'
        'not_certified' {'failing_steps' {...}, 'undecided_steps' {...}}
        'r42'          {'outcome', 'hits_compared', 'rows_per_basis', 'reasons', 'information' {'held', 'not_held',
                       'not_compared'}: what the comparison found on the cases that ran when the outcome is not 'ran'}
        'pm_alone_fails_by_size', 'both_fail_by_size', 'screen_hits_not_reevaluated_by_size'  {size: n}
    Returns {'not_decided': text or None, 'sentences': [{'id', 'name', 'applies', 'text'}]}.  A sentence that does
    not apply says so in its text; nothing here says more than the plan lets it say."""
    out = {"not_decided": None, "sentences": []}
    S = out["sentences"]

    def add(num, name, applies, text):
        S.append({"id": "S5.%02d" % (num,), "name": name, "applies": bool(applies), "text": text})

    stopped = facts.get("stopped")
    if stopped:
        out["not_decided"] = ("the session stopped (exit %s: %s): no sentence of PLAN_SESION_6.md section 5 about what "
                              "was found is evaluated" % (stopped.get("code"), stopped.get("why")))
        if stopped.get("hard_check_failed"):
            add(10, "nvidia_at_d17", True,
                "A hard check of R4.2 failed at d = 17: the nulls of session 5 at d = 17 and 21 are statements about a "
                "program that differs from NVIDIA's there, and the paper withdraws them until the difference is "
                "understood.")
        add(14, "one_further_run", True,
            "One further run, with no new candidate and the same code (but for the driver's arguments, section 4) and "
            "order, may decide what was left 'not decided'; no other rerun after results are seen.")
        add(15, "no_logical_error_rates", True,
            "Nothing in this session is a statement about logical error rates, and nothing in it supports a statement "
            "that the pipeline is worse than PyMatching at the error rates where they are benchmarked.")
        return out
    bases = list(facts.get("bases") or BASES)
    searched = bool(facts.get("searched"))
    hits_total = _n(facts.get("hits_total"))
    cert = list(facts.get("certified") or [])
    by_size = {}
    for c in cert:
        by_size.setdefault(int(c["size"]), []).append(c)
    k = min(by_size) if by_size else None
    hbs = dict((int(s), _n(v)) for s, v in (facts.get("hits_by_size") or {}).items())
    hit_sizes = sorted(s for s, v in hbs.items() if v > 0)
    # 1 ---------------------------------------------------------------------------------------------------------
    if k is not None:
        sets = by_size[k]
        fams = sorted(set(str(c["family"]) for c in sets), key=lambda f: FAMILIES.index(f) if f in FAMILIES else 99)
        ps = sorted(set(q for c in sets for q in c.get("ps") or []), key=lambda q: PS_KEYS.index(q) if q in PS_KEYS else 9)
        add(1, "certified_failing_set", True,
            "A failing set of %d faults is certified at d = 17: R4.2, R4.3 and R4.4 hold at the same p for %d set(s) of "
            "%d faults (family %s; basis %s; p = %s).  The smallest certified failing set that we know at d = 17 has %d "
            "faults, fewer than half the code distance (%.1f).  Like the values at the other distances, %d is an upper "
            "bound on the smallest failing weight there.%s"
            % (k, len(sets), k, ", ".join(fams), ", ".join(sorted(set(str(c["basis"]) for c in sets))), ", ".join(ps),
               k, HALF_DISTANCE, k,
               "" if len(by_size) == 1 else "  Certified sets by number of faults: %s."
               % (", ".join("%d: %d" % (s, len(by_size[s])) for s in sorted(by_size)),)))
    else:
        add(1, "certified_failing_set", False,
            "No failing set is certified at d = 17: the sentence 'a failing set of k faults is certified at d = 17' is "
            "not written.")
    # 2 ---------------------------------------------------------------------------------------------------------
    add(2, "one_path_upper_bound", k is not None,
        ("k = %d comes from the subsets of one minimum-weight logical path per basis.  Nothing off that path was "
         "examined at five to eight faults.  In two of the three earlier searches the smallest failing set found off "
         "the logical paths had one fault fewer than the smallest on them (Fast, d = 9: 3 against 4; Accurate, d = 13: "
         "4 against 5; Fast, d = 13: 4 and 4).  k is an upper bound of that kind." % (k,)) if k is not None else
        "Not applicable (no certified set).  Whatever is said, nothing off path 1 was examined at five to eight faults.")
    # 3 ---------------------------------------------------------------------------------------------------------
    if k is not None:
        lines = []
        for s in range(MIN_SIZE, k):
            text, h = examined_text(facts, s)
            lines.append("%s faults: %s; %s" % (_size_word(s), text, "no hit" if h == 0 else
                                               "%d hit(s) of my double-precision copy, none certified: NOT 'found "
                                               "empty'" % (h,)))
        add(3, "sizes_below_k", True,
            ("For every size below k = %d, what was examined: %s.  It is not said that the smallest failing weight at "
             "d = 17 is %d, nor that sets of fewer faults are corrected." % (k, " | ".join(lines), k)) if lines else
            ("k = %d is the smallest size searched: there is no smaller size to describe.  It is not said that the "
             "smallest failing weight at d = 17 is %d, nor that sets of fewer faults are corrected." % (k, k)))
    else:
        add(3, "sizes_below_k", False, "Not applicable (no certified set, so no k).")
    # 4 ---------------------------------------------------------------------------------------------------------
    nc = facts.get("not_certified") or {}
    add(4, "hits_none_certified", hits_total > 0 and k is None,
        ("The %d hit(s) at d = 17 (by number of faults: %s) are failing sets of my double-precision copy; none is "
         "certified (failing steps: %s; steps not decided: %s).  No sentence about a certified set at d = 17 is written."
         % (hits_total, ", ".join("%d: %d" % (s, hbs[s]) for s in hit_sizes) or "?",
            nc.get("failing_steps") or {}, nc.get("undecided_steps") or {})) if (hits_total > 0 and k is None) else
        "Not applicable (%s)." % ("no hit" if hits_total == 0 else "at least one hit is certified",))
    # 5 ---------------------------------------------------------------------------------------------------------
    if searched and hits_total == 0:
        ex = [examined_text(facts, s)[0] for s in range(MIN_SIZE, MAX_SIZE + 1)]
        # the sentence about eight faults is written only when a subset of eight was evaluated (reports/36, m1)
        a8 = sum(_n((_fam_bases(facts, "A8").get(b) or {}).get("evaluated")) for b in bases)
        eight = ("Since a fifth to a quarter of such subsets fail at the largest size below half the distance elsewhere "
                 "(Fast, d = 9, four faults: 52 of 252; Accurate, d = 13, six faults: 24 %), no hit at eight faults is "
                 "reported as unexpected and unexplained, not as evidence of anything." if a8 > 0 else
                 "No subset of eight was evaluated: nothing is said about eight faults.")
        add(5, "no_hit", True,
            "None of the fault sets examined at d = 17 is a failing set of our implementation: %s.  NVIDIA's code then "
            "never ran at d = 17, and the statement is about my copy, which was compared with NVIDIA's code at d = 9, 11 "
            "and 13 only.  %s  NOT WRITTEN: 'no failing "
            "set of five to eight faults was found at d = 17' without that list; any total that adds these candidates "
            "to those of session 5; that the pipeline corrects any number of faults at d = 17." % (" | ".join(ex), eight))
    else:
        add(5, "no_hit", False, "Not applicable (%s)." % ("there are hits" if hits_total else
                                                         "the search stored no candidate or left no hit file",))
    # 6 ---------------------------------------------------------------------------------------------------------
    ctl = dict((f, sum(_n((_fam_bases(facts, f).get(b) or {}).get("hits")) for b in bases)) for f in ("A7", "A8"))
    add(6, "positive_control", sum(ctl.values()) > 0,
        ("A7 and A8 are the positive control of this session (session 5 had none at d = 17): their hits (A7: %d, A8: "
         "%d) show that these programs can find a failing set there.  They do not validate session 5's null at two to "
         "four faults." % (ctl["A7"], ctl["A8"])) if sum(ctl.values()) > 0 else
        # the parenthesis only when there is no hit at all: a hit of A5, A6 or R7 does show it (reports/36, m7)
        "A7 and A8 have no hit: the sentence about the positive control is not written%s."
        % (" (that these programs can find a failing set at d = 17 is not shown by this session)"
           if hits_total == 0 else "",))
    # 7 ---------------------------------------------------------------------------------------------------------
    # two counts, each named (reports/36, m8): the screen's own count is the one that sent a candidate to double
    # precision; the stored margin is in double precision where the candidate was re-evaluated
    sim = facts.get("screen_inside_margin")
    add(7, "decided_by_the_screen_alone", searched,
        "For the %s candidates that the screen decided alone (of %s), 'not a failing set' rests on the measured "
        "agreement between the screen and double precision, not on a proof, and holds in double precision, not in the "
        "shipped 16-bit arithmetic; %s candidates had a screen decision inside the margin of rule 1b (the screen's own "
        "count: it is what sent them to double precision), and %s have the smallest |logit| of a decision of their "
        "stored record inside it (double precision where the candidate was re-evaluated, the screen otherwise)."
        % (_f(facts.get("decided_by_the_screen_alone")), _f(facts.get("candidates")),
           _f(sim) if sim is not None else "a number that the search did not record of", _f(facts.get("inside_margin"))))
    # 8 ---------------------------------------------------------------------------------------------------------
    lines = []
    for fam in ("A7", "A8"):
        info = _fam(facts, fam)
        pop, n = _n(info.get("population")), _n(info.get("planned"))
        for b in bases:
            e = _fam_bases(facts, fam).get(b) or {}
            ev, h = _n(e.get("evaluated")), _n(e.get("hits"))
            per_p = ", ".join("p = %s: %d" % (q, _n((e.get("hits_p") or {}).get(q))) for q in PS_KEYS)
            if ev == 0:
                lines.append("%s basis %s: not evaluated" % (fam, b))
            elif ev == n and e.get("ended") and h == 0:
                # plan section 5 (third text): a sample without a hit is given with the number K and NO interval (the
                # two would be two different bounds both called 95 %; reports/36, m2)
                kn = e.get("k_null")
                size = _n(info.get("size")) or FAM_SIZE[fam]
                lines.append("%s basis %s: no hit at either p among the %s drawn of %s%s"
                             % (fam, b, _f(n), _f(pop),
                                "" if kn is None else "; at 95 %% this leaves at most %s failing subsets of %s on that "
                                "path possible (a sample without a hit is given with this number K and no interval)"
                                % (_f(kn), _size_word(size))))
            elif ev == n and e.get("ended"):
                iv = e.get("interval")
                lines.append("%s basis %s: %d hit(s) at either p among the %s drawn of %s (%s); fraction %.4f%s"
                             % (fam, b, h, _f(n), _f(pop), per_p, float(h) / n,
                                "" if not iv else "; exact 95 %% interval for a sample without replacement "
                                "(hypergeometric): %s to %s failing subsets of the %s (%.4f to %.4f)"
                                % (_f(iv[0]), _f(iv[1]), _f(pop), float(iv[0]) / pop, float(iv[1]) / pop)))
            else:
                lines.append("%s basis %s: %d hit(s) among the first %s drawn of a sample of %s (%s): the sample was cut, "
                             "so it is given without an interval" % (fam, b, h, _f(ev), _f(n), per_p))
    r7 = _fam_bases(facts, "R7")
    add(8, "sample_fractions", searched,
        "A7 and A8 are uniform samples, without replacement, of the subsets of that one path: %s.  They say nothing "
        "about fault sets that do not lie on that path.  R7 is adaptive: no fraction of it estimates anything (R7: %s); "
        "a seven-fault hit of R7 is a failing set like any other and is said to come from R7."
        % ("; ".join(lines) or "not evaluated",
           ", ".join("basis %s %d candidate(s), %d hit(s)" % (b, _n((r7.get(b) or {}).get("evaluated")),
                                                             _n((r7.get(b) or {}).get("hits"))) for b in bases)))
    # 9 ---------------------------------------------------------------------------------------------------------
    add(9, "list_by_distance", True,
        "With the results of the other distances the paper may list side by side the smallest certified failing weight "
        "known at each distance and half the code distance: d = 9: 3 (4.5); d = 11: 4 (5.5); d = 13: 4 (6.5); d = 17: %s "
        "(8.5); d = 21: none known; two to four faults searched, five to ten not (10.5); with, at each distance, the "
        "sizes and families searched.  All are upper bounds, from searches of different sizes and families.  No law in "
        "d is fitted or tested, and the sentence that the smallest failing weight grows (or does not grow) with the "
        "distance is not written on their strength.  In a figure the value at d = 17 is marked as an upper bound from "
        "one path per basis, and no line joins the points."
        % ("%d" % (k,) if k is not None else "none certified in this session",))
    # 10 --------------------------------------------------------------------------------------------------------
    r42 = facts.get("r42") or {}
    oc = r42.get("outcome")
    if oc == R42_RAN:
        add(10, "nvidia_at_d17", True,
            "R4.2 ran: our implementation agreed with NVIDIA's code at d = 17 on the %s hit(s) compared (%s rows per "
            "basis and p, the hit rows repeated; circuit, network input, decisions).  NOT 'was validated at d = 17'."
            % (_f(r42.get("hits_compared")), _f(r42.get("rows_per_basis"))))
    elif oc == R42_HARD:
        add(10, "nvidia_at_d17", True,
            "A hard check of R4.2 failed at d = 17: the nulls of session 5 at d = 17 and 21 are statements about a "
            "program that differs from NVIDIA's there, and the paper withdraws them until the difference is understood.")
    elif hits_total > 0:
        # outcome (c), or no outcome recorded.  Plan section 4 (third text): R4.2 is then 'not decided' for EVERY hit;
        # what the comparison found on the cases that did run is reported as information and certifies nothing
        inf = r42.get("information") or {}
        held, not_held = _n(inf.get("held")), _n(inf.get("not_held"))
        add(10, "nvidia_at_d17", True,
            "R4.2 could not run (%s): the hits are failing sets of our implementation, which was compared with NVIDIA's "
            "code at d = 9, 11 and 13 only.%s"
            % ("; ".join(str(x) for x in (r42.get("reasons") or [])) or "no outcome of R4.2 is recorded",
               "" if held + not_held == 0 else
               "  R4.2 is 'not decided' for every hit of the list: an incomplete run of NVIDIA's code at d = 17 "
               "certifies nothing.  As information only: on the cases that did run, the comparison confirmed %d (hit, p) "
               "as shipped and did not confirm %d; %d (hit, p) were not compared."
               % (held, not_held, _n(inf.get("not_compared")))))
    else:
        add(10, "nvidia_at_d17", False,
            "No hit: NVIDIA's code never ran at d = 17 (it runs on hits only); see S5.05.")
    # 11 --------------------------------------------------------------------------------------------------------
    above = [(c["id"], q) for c in cert for q in (c.get("ps") or []) if (c.get("a2") or {}).get(q) == VERDICT_ABOVE]
    tally = {}
    for c in cert:
        for q in (c.get("ps") or []):
            v = str((c.get("a2") or {}).get(q))
            tally[v] = tally.get(v, 0) + 1
    add(11, "above_half_w_min", bool(above),
        ("%d certified (set, p) have the right class of the raw syndrome above W_min/2 (%s%s): 'above' does not mean "
         "that the matcher fails (R4.4 proves that it does not).  The exact fault distance of the circuit was decided "
         "at no distance; for the comparison with the matcher the statement that counts is this verdict, not the "
         "number of faults against 8.5.  Verdicts of the certified (set, p): %s."
         % (len(above), ", ".join("%s at p = %s" % a for a in above[:12]), "" if len(above) <= 12 else ", ...", tally))
        if above else
        "No certified failing set has the right class of the raw syndrome above W_min/2 (verdicts of the certified "
        "(set, p): %s).  For the comparison with the matcher the statement that counts is this verdict, not the number "
        "of faults against 8.5." % (tally or "none",))
    # 12 --------------------------------------------------------------------------------------------------------
    add(12, "pymatching_alone_fails", searched,
        "Candidates on which PyMatching alone fails, by number of faults: %s (of which both fail: %s).  Such sets are "
        "not failing sets of the pipeline, whatever the pipeline does on them."
        % (facts.get("pm_alone_fails_by_size") or {}, facts.get("both_fail_by_size") or {}))
    # 13 --------------------------------------------------------------------------------------------------------
    nre = dict((int(s), _n(v)) for s, v in (facts.get("screen_hits_not_reevaluated_by_size") or {}).items() if _n(v) > 0)
    smallest_hit = hit_sizes[0] if hit_sizes else None
    fewer = bool(nre) and (smallest_hit is None or min(nre) < smallest_hit)
    add(13, "screen_hits_not_reevaluated", bool(nre),
        ("Screen hits that were not re-evaluated, by number of faults: %s.  They are not hits.%s"
         % (nre, "  ONE OF THEM HAS FEWER FAULTS (%d) THAN THE SMALLEST HIT (%s): the paper says so."
            % (min(nre), smallest_hit if smallest_hit is not None else "there is no hit") if fewer else "")) if nre else
        "No screen hit was left without its re-evaluation.")
    # 14, 15 ----------------------------------------------------------------------------------------------------
    add(14, "one_further_run", True,
        "One further run, with no new candidate and the same code (but for the driver's arguments, section 4) and "
        "order, may decide what was left 'not decided'; no other rerun after results are seen.")
    add(15, "no_logical_error_rates", True,
        "Nothing in this session is a statement about logical error rates, and nothing in it supports a statement that "
        "the pipeline is worse than PyMatching at the error rates where they are benchmarked.")
    return out


READING_IDS = tuple("S5.%02d" % (i,) for i in range(1, 16))


# ----------------------------------------------------------------------------
# the plan's arithmetic
# ----------------------------------------------------------------------------

def self_consistency():
    """The arithmetic of the plan's tables and the shape of the pins (raises AssertionError): called by the
    self-checks and by check-inputs."""
    assert PRIOR_S6 == 131291 + 1566 + 312935 == 132857 + 312935 == 445792
    assert REMAINING == RULE3_CAP - PRIOR_S6 == 54208 == GUARD_REPEAT_R42
    assert [v for _t, v, _u in PLANNED_USE] == [400, 39128, 5500, 256, 512, 5120]
    assert sum(v for _t, v, _u in PLANNED_USE) == PLANNED_TOTAL == GUARD_ORDINARY == 50916
    assert PRIOR_S6 + PLANNED_TOTAL + RESERVE_1 + RESERVE_2 == RULE3_CAP == 500000
    assert RESERVE_1 == 2692 and RESERVE_2 == 600 == 3 * 200
    assert SEARCH_SIDE_TOTAL == 45028 and SEARCH_SIDE_TOTAL + sum(ROW_CAPS.values()) == PLANNED_TOTAL
    assert [math.comb(17, k) for k in (5, 6, 7, 8)] == [6188, 12376, 19448, 24310]
    assert FAMILIES == ("A7", "A8", "R7", "A5", "A6"), "the plan's order (third text): the positive control first"
    assert FAMILIES.index(R7_PARENT) < FAMILIES.index("R7") and FAM_SIZE[R7_PARENT] == FAM_SIZE["R7"] + 1
    assert [population(f) for f in FAMILIES] == [19448, 24310, 19448, 6188, 12376]
    per = [candidates_per_basis(f) for f in FAMILIES]
    assert per == [400, 300, 300, 6188, 12376] and len(BASES) * sum(per) == CANDIDATES_PLANNED == 39128
    assert len(BASES) * per[3] == 12376 and len(BASES) * per[4] == 24752 and PLANNED_USE[1][1] == CANDIDATES_PLANNED
    assert PORT_CHECK_INPUTS == 30 + 30 + 20 + 19 + 1 == 100 and 2 * PORT_CHECK_INPUTS * len(BASES) == PLANNED_USE[0][1]
    assert PLANNED_USE[2][1] == F64_ALLOWANCE == 5500 and F64_RESERVE == BATCH == 256
    assert LIST_LIMIT * len(BASES) == PLANNED_USE[3][1] == 256 and 2 * LIST_LIMIT * len(BASES) == PLANNED_USE[4][1] == 512
    assert nvidia_rows({"X": LIST_LIMIT, "Z": LIST_LIMIT}) == (["X", "Z"], 256, 5120) and PLANNED_USE[5][1] == 5120
    assert nvidia_rows({"X": 1}) == (["X"], 256, 2560) and nvidia_rows({"X": 0, "Z": 0}) == ([], 0, 0)
    assert [v for _n_, v in STEP_LIMITS_MIN] == [15, 30, 70, 40, 120, 40, 10] and sum(v for _n_, v in STEP_LIMITS_MIN) == 325
    assert R42_SETUP_MIN + R42_DUMP_MIN + R42_CONFIRM_MIN == STEP_LIMITS_MIN[3][1] == 40
    assert R43_BUDGET_MIN == STEP_LIMITS_MIN[4][1] == 120 and R44_LIMIT_MIN == STEP_LIMITS_MIN[5][1] == 40
    assert SEARCH_LIMIT_MIN == STEP_LIMITS_MIN[2][1] == 70 and SEARCH_CHECKS_MIN == 10
    seeds = [SAMPLE_SEEDS[f][b] for f in ("A7", "A8") for b in BASES]
    assert seeds == [20266003, 20266004, 20266005, 20266006]
    assert [TWO_PATH_SEEDS[b] for b in BASES] == [20266041, 20266042]
    assert [PORT_CHECK_SEEDS[b] for b in BASES] == [20266051, 20266052]
    assert MARGIN_FAST == 0.014380839148401492 and (DELTA_NEAR_LIMIT, DELTA_ALL_LIMIT) == (1e-3, 1e-2)
    assert (D, T, PS, REF_P, MIN_SIZE, MAX_SIZE, LIST_LIMIT, ORDER_CHUNK) == (17, 17, (0.006, 0.003), 0.006, 5, 8, 128, 25)
    assert SAMPLE_N == {"A7": 400, "A8": 300} and R7_MAX == 300 and TWO_PATH_SAMPLE == 200
    for b in BASES:
        assert len(PATH1[b]) == PATH_LEN == 17 and len(set(PATH1[b])) == 17
        assert list(PATH1[b]) != sorted(PATH1[b]), "path order is the order of the walk, not increasing"
        assert max(PATH1[b]) < N_MECH_D17[b]
        for q in PS_KEYS:
            head, tail = CIRCUITS_AS_PRINTED[b][q]
            full = CIRCUITS_D17[b][q]
            assert len(full) == 64 and full.startswith(head) and full.endswith(tail), (b, q)
    assert PATH1["X"][:2] == (2447, 2418) and PATH1["X"][-1] == 7554 and PATH1["Z"][:2] == (9063, 8989) and PATH1["Z"][-2:] == (7717, 7726)
    assert PATH1_WEIGHT == {"X": 64.03748875113983, "Z": 64.5631147661998} and N_MECH_D17 == {"X": 94839, "Z": 94838}
    assert len(PLAN6_SHA256) == 64 and all(len(v) == 64 for v in INPUT_FILES.values()) and len(INPUT_FILES) == 5
    assert largest_k_null(19448, 400) == 143 and largest_k_null(24310, 300) == 240
    assert sorted(EXIT_TEXT) == [0, 10, 11, 13, 14, 15, 20, 21] and len(READING_IDS) == 15
    assert set(ALL_USES) == set(SEARCH_SIDE_USES) | set(ROW_CAPS) | {U_NVIDIA_REPEAT} and len(set(ALL_USES)) == len(ALL_USES)
    return True
