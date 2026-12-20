#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s7_core.py -- the numbers and the decision rules of session 7 of Idea A (PLAN_SESION_7.md, sixth text of 2026-11-25,
written before anything of the plan ran), as constants and PURE functions: the standard library only (no numpy, no
stim, no torch), so that every rule here can be checked anywhere in seconds (src/tests/test_session7.py --pure).  It
imports s6_core.py (session 6; standard library only) for what did not change (strict JSON, the three outcomes of
R4.2 by exit code, the declaration's parser).  Nothing here evaluates a network or a matcher.  Nothing from NVIDIA is
imported.

  the pins                 PLAN7_SHA256 (THE one constant for the plan: session7.py, the two run scripts and the
                           notebooks read it from here), the SHA-256 of every input of plan section 1, the four
                           circuits at d = 21 and the numbers of mechanisms
  section 1                load_candidates(): the 148 candidates of the four families, in the order of the file (the
                           family T17-SHIFT is NOT evaluated); members_of(): positions on path 1 -> mechanisms;
                           chain_check(): path 1 is a chain of 21 mechanisms from boundary to boundary whose sum has an
                           empty syndrome and flips the observable
  section 3                the ledger's table (LEDGER_TABLE): prior 493,165, at most 3,543 in this session, never above
                           496,708; the rows 2 / 148 / 148 / 296 / 2,560 / 148 (at most 3,302) and the 241 left unused
  section 4                rule4_order(): (number of faults, basis X then Z, order of the file); the two proofs per
                           (hit, p); r42_step(): no hit counts as held before R4.2 has the outcome 'ran'
  section 5                readings(): the sentences S7.01 to S7.10, each with its identifier, applied mechanically;
                           per_source() and source_patterns(): the outcome of the control, of the seven-fault set and
                           of the eight-fault set of each of the 41 sources, and the number of distinct patterns
  section 3 (part B)       rows_passed_again(), passes_beyond_the_reserve(): what the driver of NVIDIA's code passed
                           again by itself, from its own records (counted AFTER being made, against reserve 1)
  section 6                the step limits and the exit codes of the two parts (exit_code_a, exit_code_b)
"""
from __future__ import annotations

import os

import s6_core as K6

# ---- the plan's pin (ONE constant) ---------------------------------------------------------------------------------
# PLAN_SESION_7.md, SIXTH text (2026-11-25).  The fifth and the sixth change sentences of section 3 only, after the
# reviewer's confirmation pass (the bound of the rows passed again is 2,048 rows and 2,050 passes; 11 and 13 keep
# their own exit code); nothing a program does on the path of part A changes with them.  Before that:
# the FOURTH text (its section 8 records what changed: in the second text a fourth family
# P21-T and 148 candidates; in the third, the passes of stop rule 2 and the comparison program's own pass of my copy
# counted IN the ledger, at most 3,302 planned passes; in the fourth, after the review reports/43: the rows that the
# driver of NVIDIA's code repeats by itself are counted AFTER they were made against reserve 1 of session 6 with exit
# code 14, the fixed 241 and its two uses, part B makes no certificate, a set refuted by R4.2 is reported apart, the
# per-source outcomes, S7.08 reworded, S7.09 and S7.10).  Every earlier text is void.  A change of the plan
# changes this value: both parts refuse to start until the code pins the new text.
PLAN_NAME = "PLAN_SESION_7.md"
PLAN7_SHA256 = "a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac"
RULES_SHA256_KNOWN = K6.RULES_SHA256_KNOWN
FAST_NAME = K6.FAST_NAME
FAST_SHA256 = K6.FAST_SHA256
NVIDIA_COMMIT = K6.NVIDIA_COMMIT

# ---- plan section 1: the inputs (folder session7_inputs/ of the code dataset) and their SHA-256 --------------------
INPUTS_DIR_NAME = "session7_inputs"
CANDIDATES_FILE = "s7_candidates.json"
SUMMARY_5B_FILE = "s5b_fast_d21_summary.json"
LEDGER_S6_FILE = "s6_rule3_ledger_fast.json"
RULE1_FILE = "compare_fast_d9_summary.json"
PATH_FILES = {"X": "s5b_fast_d21_X_paths.json", "Z": "s5b_fast_d21_Z_paths.json"}
INPUT_FILES = {
    CANDIDATES_FILE: "424a9d40fb9c79a62fb017f2634ba24c6a30ce2dd627dceeb1695b2b3facc6e9",
    PATH_FILES["X"]: "34fd42a48c7bd24fed55c6d6ef8d428c79d55be3529e4a21bc2434a7c56a86db",
    PATH_FILES["Z"]: "255371843146dcc37670deec7ba80cec4bc59837443d238a1c5a521c4e1d4bf8",
    SUMMARY_5B_FILE: "784008cf51f505c25128bdc14e9c29f8d56ffacd07102a4d8f752b8e6fa08426",
    LEDGER_S6_FILE: "ff5ebf67f4774e784aa43de11f325fb3f5bc34dfb72baf816f0982ee7a77dc6d",
    RULE1_FILE: "cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433",
}
RADIUS_MODULE = K6.RADIUS_MODULE         # part A's module of session 5 for the matcher's guarantee (s5a_radius)
RADIUS_NEEDS = K6.RADIUS_NEEDS

# ---- plan sections 1 and 2: the one distance, the circuits, path 1 -------------------------------------------------
D, T = 21, 21
PS = (0.006, 0.003)
REF_P = 0.006                            # mechanism index = position in the undecomposed model at p = 0.006
BASES = ("X", "Z")
pk = K6.pk
PS_KEYS = tuple(pk(p) for p in PS)       # ("0.006", "0.003")
P_PART_B = 0.006                         # plan section 4: part B at p = 0.006 only
PB_KEY = pk(P_PART_B)
HALF_DISTANCE = 10.5
PATH_LEN = 21
N_MECH_D21 = {"X": 185029, "Z": 185028}  # mechanisms of the undecomposed models (plan section 1)
N_DET_D21 = 9240                         # 2 T h detectors, h = (d^2 - 1) / 2 = 220
# the four circuits at d = 21 as session 5, part B, recorded them (s5b_fast_d21_summary.json, bases -> circuit_sha256);
# the file is pinned by its own SHA-256, and read_inputs() also compares it with these values
CIRCUITS_D21 = {
    "X": {"0.006": "da496b30871ffb849554a2a43b76b2f75e76d060135764015cb4436f7570bec6",
          "0.003": "eb9f10052adff3aa7cd12470b18466c84b48c5cf0cbe8f0cbcfb8314f0963701"},
    "Z": {"0.006": "44302019e530f6c769d4030b3fd4ab98f847652a1a5097dd829729fbb427a47b",
          "0.003": "4baaa2ea75cf25a21283a3d8e4c6c5ef70f28d5bce9c8634db0a0bb1797bae13"}}
MARGIN_FAST = K6.MARGIN_FAST             # 0.014380839148401492 (rule 1b margin of the Fast model, session 1)

# ---- plan section 2: the four families ------------------------------------------------------------------------------
FAMILIES = ("P21-CTRL", "P21-E1", "P21-E2", "P21-T")
NOT_EVALUATED_FAMILY = "T17-SHIFT"       # in the file, at d = 17: NOT evaluated in this session (plan section 7)
NOT_EVALUATED_COUNT = 41
FAM_COUNT = {"P21-CTRL": {"X": 21, "Z": 20}, "P21-E1": {"X": 21, "Z": 20}, "P21-E2": {"X": 21, "Z": 20},
             "P21-T": {"X": 10, "Z": 15}}
FAM_SIZES = {"P21-CTRL": (6,), "P21-E1": (7,), "P21-E2": (8,), "P21-T": (7, 8)}
P21T_BY_SIZE = {7: 6, 8: 19}             # plan section 1: "6 of seven faults and 19 of eight"
PREDICT_FAILS, PREDICT_NOT = "fails", "does not fail"
FAM_PREDICTION = {"P21-CTRL": PREDICT_NOT, "P21-E1": PREDICT_FAILS, "P21-E2": PREDICT_FAILS, "P21-T": PREDICT_FAILS}
PREDICTED_FAMILIES = ("P21-E1", "P21-E2", "P21-T")
N_CANDIDATES = 148
N_PREDICTED_TO_FAIL = 107                # 41 + 41 + 25 (S7.04)
MIN_SIZE, MAX_SIZE = 6, 8
SIZE_WORD = {6: "six", 7: "seven", 8: "eight"}

# ---- plan section 3: the ledger of rule 3 of the Fast model ---------------------------------------------------------
RULE3_CAP = 500000
S6_PRIOR, S6_COUNTED = 445792, 47373     # the pinned ledger of session 6: prior_evaluations + evaluations_started
PRIOR_S7 = S6_PRIOR + S6_COUNTED         # 493,165
REMAINING = RULE3_CAP - PRIOR_S7         # 6,835
RESERVE_1, RESERVE_2 = 2692, 600         # the two reserves of the plan of session 6: NOT touched
SESSION_MAX = REMAINING - RESERVE_1 - RESERVE_2          # 3,543: what this session may count, both parts together
GUARD_TOTAL = PRIOR_S7 + SESSION_MAX     # 496,708: no pass may take the ledger above it
U_RULE2 = "rule2_zero_syndrome"          # stop rule 2 at d = 21: the zero syndrome, both bases (my copy): 2
U_CAND, U_REEVAL, U_R43, U_NVIDIA = "candidates_f64", "rule4_reevaluation", "r43_passes", "nvidia_rows"
U_CONFIRM = "confirm_hits_my_copy"       # part B: confirm_hits.py's own pass of my copy on each distinct hit sent
# "What the table leaves unused is fixed: 3,543 - 3,302 = 241 passes.  Two more uses come out of it, both counted
# before they are made: the certificates made again in part A, and in part B the warm-up rows that NVIDIA's module
# makes before its compiled runs (at most 4).  Part A never takes the last 4 of the 241" (plan section 3)
U_REEVAL_AGAIN, U_R43_AGAIN = "rule4_reevaluation_again", "r43_passes_again"
AGAIN_USES = (U_REEVAL_AGAIN, U_R43_AGAIN)
U_WARMUP = "nvidia_warmup_rows"
NVIDIA_WARMUPS_PER_BASIS = 2             # the compiled hooked run and the compiled run of the unmodified program
WARMUP_KEPT = NVIDIA_WARMUPS_PER_BASIS * len(BASES)      # 4: the last 4 of the 241, which part A never takes
# "The one kind of pass that cannot be counted before it is made" (plan section 3): rows that the driver of NVIDIA's
# code passes again by itself (an attempt repeated after an out-of-memory error, the double-precision tier moved to
# the processor).  At most 2,048 rows, 2,050 passes with the warm-up row that a repeated compiled run repeats.  They
# are counted AFTER they were made, under a use of their own, against reserve 1 of the plan of session 6 (2,692);
# reserve 2 (600) is never touched; the exit code of part B is then 14 (11 and 13 keep their own code: section 6)
U_AFTER = "part_b_rows_counted_after_they_were_made"
AFTER_BOUND_ROWS = 2048                  # (2 attempts of fp64 + 1 of each 16-bit run) x 256 rows x 2 bases
AFTER_BOUND = 2050                       # passes: those rows and the warm-up row of the compiled run, per basis
AFTER_RECORD_KEY = "part_b_counted_after_being_made"
PLANNED_USE = (
    ("stop rule 2 at d = 21: the zero syndrome, both bases (my copy)", 2, (U_RULE2,)),
    ("the 148 candidates, one double-precision pass each", 148, (U_CAND,)),
    ("rule 4: one double-precision re-evaluation per hit: at most", 148, (U_REEVAL,)),
    ("R4.3: two interval passes per hit: at most", 296, (U_R43,)),
    ("part B: NVIDIA's module on the hits at p = 0.006, 5 per row and basis, 256 rows per basis with hits: at most",
     2560, (U_NVIDIA,)),
    ("part B: the pass that the comparison program makes of my copy on each distinct hit sent: at most", 148,
     (U_CONFIRM,)))
PLANNED_TOTAL = 3302
UNPLANNED = SESSION_MAX - PLANNED_TOTAL  # 241
ROW_CAPS = {U_RULE2: 2, U_CAND: 148, U_REEVAL: 148, U_R43: 296, U_NVIDIA: 2560, U_CONFIRM: 148}
UNPLANNED_USES = AGAIN_USES + (U_WARMUP,)
ALL_USES = (U_RULE2, U_CAND, U_REEVAL, U_R43, U_NVIDIA, U_CONFIRM) + UNPLANNED_USES + (U_AFTER,)
LEDGER_TABLE = {"cap": RULE3_CAP, "prior_base": PRIOR_S7, "session_max": SESSION_MAX, "guard_total": GUARD_TOTAL,
                "row_caps": dict(ROW_CAPS), "unplanned": UNPLANNED, "warmup_kept": WARMUP_KEPT,
                "after_bound": AFTER_BOUND, "reserve_1": RESERVE_1, "reserve_2": RESERVE_2}
LEDGER_NAME = "s7_rule3_ledger_fast.json"
LEDGER_RUNS_KEY = "session7_runs_in_prior"
PRIOR_DIR_NAME = "session7_prior"
DECLARATION_NAME = "SESSION7_EARLIER_RUNS.txt"
DECLARATION_KEY = "earlier_runs_of_session7"
PART_B_KEY = "part_b"                    # the ledger's record of part B (the one further run, S7.08): no third run
PARTS = ("a", "b")

# ---- plan section 4 --------------------------------------------------------------------------------------------------
R43_BUDGET_MIN, R44_LIMIT_MIN = 150.0, 40.0
R44_MAX_EVENTS, R44_MAX_EVENTS_LOW = 24, 20
NVIDIA_MIN_ROWS, NVIDIA_PASSES_PER_ROW = 256, 5
R42_BATCH_EXACT = 64
R42_RAN, R42_HARD, R42_NOT_DECIDED = K6.R42_RAN, K6.R42_HARD, K6.R42_NOT_DECIDED
r42_outcome = K6.r42_outcome             # the three outcomes by exit code and lists: session 6's rule, unchanged
VERDICT_BELOW = K6.VERDICT_BELOW

# ---- plan section 6: the step limits of part A in minutes (275 in all) and the exit codes --------------------------
STEP_LIMITS_A_MIN = (("00 set-up and input checks", 15), ("01 self-checks", 30), ("02 the 148 candidates", 30),
                     ("03 R4.3", 150), ("04 R4.4", 40), ("05 summary", 10))
# part B (plan section 4): "set-up of NVIDIA's code 15 minutes, the dump 80, the comparison 10, the other steps 15 and
# 10" -- read as 15 for the set-up and the input checks, 15 for the self-checks, 10 for b-plan, 10 for the summary
STEP_LIMITS_B_MIN = (("00 set-up and input checks", 15), ("01 self-checks", 15), ("02 which hits are sent", 10),
                     ("03 set-up of NVIDIA's code", 15), ("03 the dump", 80), ("03 the comparison", 10),
                     ("04 summary", 10))
EXIT_NO_HIT, EXIT_HITS, EXIT_PROVED, EXIT_INCOMPLETE = 0, 20, 21, 14
EXIT_STOPPED_EARLY, EXIT_RULE_1_2, EXIT_DEFECT = 10, 11, 13
STOP_CODES = (10, 11, 13)
EXIT_TEXT_A = {0: "all steps ran and no hit", 20: "hits, none with the two proofs",
               21: "AT LEAST ONE HIT WITH THE TWO PROOFS (R4.3 and R4.4 hold at the same p)",
               14: "the steps ended with something not decided", 10: "stopped early (a refused start, a failed "
               "self-check, a step that could not run)", 11: "stopped by rule 1 or 2 (a correction on the zero syndrome)",
               13: "a defect"}
EXIT_TEXT_B = {20: "R4.2 ran: no hit is certified at p = 0.006",
               21: "AT LEAST ONE FAILING SET CERTIFIED AT p = 0.006 (R4.2, R4.3 and R4.4 hold)",
               14: "R4.2 is 'not decided' (outcome (c)): the sets stay at 'the two proofs'",
               10: "stopped early (a refused start, a failed self-check, nothing to send)",
               11: "stopped by rule 1: a hard check failed on NVIDIA's module", 13: "a defect"}

Refused = K6.Refused                     # an input, a pin, a declaration or a guard says no: nothing is evaluated
json_safe = K6.json_safe
write_json_strict = K6.write_json_strict
hit_id = K6.hit_id                       # "d21:X:<record>"; the record of a candidate is its index in the file


def parse_declaration(text):
    """The number of earlier runs of session 7 that counted any pass, declared in SESSION7_EARLIER_RUNS.txt: one line
    'earlier_runs_of_session7: N' (0 for part A, 1 for part B).  ValueError on anything else."""
    return K6.K5.parse_declaration(text, key=DECLARATION_KEY)


def self_consistency():
    """The plan's arithmetic (raises AssertionError): called by the self-checks and by check-inputs."""
    assert PRIOR_S7 == 493165 and REMAINING == 6835 and SESSION_MAX == 3543 and GUARD_TOTAL == 496708
    assert sum(v for _t, v, _u in PLANNED_USE) == PLANNED_TOTAL == 3302 and UNPLANNED == 241
    assert [v for _t, v, _u in PLANNED_USE] == [2, 148, 148, 296, 2560, 148]
    assert sum(ROW_CAPS.values()) + UNPLANNED == SESSION_MAX and ROW_CAPS[U_RULE2] == len(BASES)
    assert ROW_CAPS[U_CONFIRM] == N_CANDIDATES and set(ROW_CAPS) | set(UNPLANNED_USES) | set([U_AFTER]) == set(ALL_USES)
    assert AFTER_BOUND_ROWS == (2 + 1 + 1) * NVIDIA_MIN_ROWS * len(BASES) == 2048 and AFTER_BOUND == 2048 + len(BASES)
    assert WARMUP_KEPT == 4 and AFTER_BOUND == 2050 <= RESERVE_1 and GUARD_TOTAL + AFTER_BOUND == 498758 < RULE3_CAP
    assert GUARD_TOTAL + AFTER_BOUND <= RULE3_CAP - RESERVE_2          # reserve 2 (600) can never be touched
    assert GUARD_TOTAL + RESERVE_1 + RESERVE_2 == RULE3_CAP
    n = dict((f, sum(FAM_COUNT[f].values())) for f in FAMILIES)
    assert n == {"P21-CTRL": 41, "P21-E1": 41, "P21-E2": 41, "P21-T": 25} and sum(n.values()) == N_CANDIDATES == 148
    assert sum(n[f] for f in PREDICTED_FAMILIES) == N_PREDICTED_TO_FAIL == 107 and sum(P21T_BY_SIZE.values()) == 25
    assert ROW_CAPS[U_CAND] == N_CANDIDATES == ROW_CAPS[U_REEVAL] and ROW_CAPS[U_R43] == 2 * N_CANDIDATES
    assert ROW_CAPS[U_NVIDIA] == NVIDIA_MIN_ROWS * len(BASES) * 1 * NVIDIA_PASSES_PER_ROW
    assert [v for _n, v in STEP_LIMITS_A_MIN] == [15, 30, 30, 150, 40, 10] and PS_KEYS == ("0.006", "0.003")
    assert N_DET_D21 == 2 * T * ((D * D - 1) // 2) and PATH_LEN == D
    return True


# ----------------------------------------------------------------------------
# section 1: the candidates of the file, positions -> mechanisms, path 1 is a chain
# ----------------------------------------------------------------------------

def load_candidates(obj):
    """(the 148 candidates in the ORDER OF THE FILE, info) from the parsed s7_candidates.json.  A candidate:
    {'id', 'family', 'basis', 'positions' (increasing, on path 1 at d = 21), 'n_faults', 'prediction', 'source',
    'file_index' (its index in the file's list, the T17-SHIFT entries included: 'the order of the file'), 'record'
    (= file_index: the record of the hit in rule 4)}.  Refused when the file is not what plan section 2 says: exactly
    41 + 41 + 41 + 25 candidates in the four families at d = 21 with 6, 7, 8 and 7-or-8 faults and their predictions,
    X and Z as in the plan's table, no identifier twice, no set of positions twice in a basis; 41 entries of the
    family T17-SHIFT at d = 17, which are NOT returned (not evaluated); no other family."""
    raw = (obj or {}).get("candidates")
    if not isinstance(raw, list):
        raise Refused("%s holds no list 'candidates'" % (CANDIDATES_FILE,))
    out, ids, sets = [], set(), {}
    counts = dict((f, dict((b, 0) for b in BASES)) for f in FAMILIES)
    t_sizes, skipped = {}, 0
    for i, c in enumerate(raw):
        fam, cid = str(c.get("family")), str(c.get("id"))
        if cid in ids:
            raise Refused("%s lists the identifier %r twice" % (CANDIDATES_FILE, cid))
        ids.add(cid)
        if fam == NOT_EVALUATED_FAMILY:
            if int(c.get("distance", -1)) != 17:
                raise Refused("%s: an entry of the family %s is not at d = 17 (%r)" % (CANDIDATES_FILE, fam, cid))
            skipped += 1
            continue
        if fam not in FAMILIES:
            raise Refused("%s: candidate %r is of the family %r, which the plan does not name" % (CANDIDATES_FILE, cid, fam))
        b = str(c.get("basis"))
        pos = [int(p) for p in (c.get("positions_on_path_1") or [])]
        k = int(c.get("n_faults", -1))
        if b not in BASES or int(c.get("distance", -1)) != D:
            raise Refused("%s: candidate %r is not at d = %d in basis X or Z" % (CANDIDATES_FILE, cid, D))
        if len(pos) != k or k not in FAM_SIZES[fam] or pos != sorted(set(pos)) or not pos or pos[0] < 0 \
                or pos[-1] >= PATH_LEN:
            raise Refused("%s: candidate %r of the family %s has %r faults at the positions %r: not %s distinct positions "
                          "of 0..%d in increasing order" % (CANDIDATES_FILE, cid, fam, c.get("n_faults"), pos,
                                                           " or ".join(str(s) for s in FAM_SIZES[fam]), PATH_LEN - 1))
        if str(c.get("prediction")) != FAM_PREDICTION[fam]:
            raise Refused("%s: candidate %r of the family %s is predicted %r; the plan says %r"
                          % (CANDIDATES_FILE, cid, fam, c.get("prediction"), FAM_PREDICTION[fam]))
        key = (b, tuple(pos))
        if key in sets:
            raise Refused("%s lists the same positions twice in basis %s at d = %d: %r and %r"
                          % (CANDIDATES_FILE, b, D, sets[key], cid))
        sets[key] = cid
        counts[fam][b] += 1
        if fam == "P21-T":
            t_sizes[k] = t_sizes.get(k, 0) + 1
        out.append({"id": cid, "family": fam, "basis": b, "positions": pos, "n_faults": k,
                    "prediction": FAM_PREDICTION[fam], "source": c.get("source"), "file_index": i, "record": i})
    if counts != FAM_COUNT or t_sizes != P21T_BY_SIZE or skipped != NOT_EVALUATED_COUNT or len(out) != N_CANDIDATES:
        raise Refused("%s does not hold the candidates of plan section 2: found %r (P21-T by size %r), %d entries of %s; "
                      "the plan: %r (P21-T by size %r), %d of %s" % (CANDIDATES_FILE, counts, t_sizes, skipped,
                                                                     NOT_EVALUATED_FAMILY, FAM_COUNT, P21T_BY_SIZE,
                                                                     NOT_EVALUATED_COUNT, NOT_EVALUATED_FAMILY))
    info = {"evaluated": len(out), "counts": counts, "p21_t_by_size": dict((str(k), v) for k, v in t_sizes.items()),
            "not_evaluated": {NOT_EVALUATED_FAMILY: skipped}, "entries_in_the_file": len(raw)}
    return out, info


def members_of(path, positions):
    """The mechanisms of a candidate, in the order of its positions: position i on path 1 is the mechanism path[i]
    (kept[0].mechanisms of the path file, in the stored order).  ValueError for a position outside the path."""
    path = [int(m) for m in path]
    out = []
    for p in positions:
        p = int(p)
        if not (0 <= p < len(path)):
            raise ValueError("position %r is not on a path of %d mechanisms" % (p, len(path)))
        out.append(path[p])
    if len(set(out)) != len(out):
        raise ValueError("the positions %r do not give distinct mechanisms" % (list(positions),))
    return out


def positions_of(path, members):
    """The positions on path 1 of a set of mechanisms, increasing (the inverse of members_of)."""
    where = dict((int(m), i) for i, m in enumerate(path))
    return sorted(where[int(m)] for m in members)


def chain_check(dets, obs, n_expected=PATH_LEN):
    """Plan section 1: "path 1 of each basis must be a chain of 21 mechanisms from boundary to boundary whose sum has
    an empty syndrome and flips the observable".  dets: for each mechanism of the path IN PATH ORDER its detectors;
    obs: its observables (() or (0,)).  The chain: the first and the last mechanism touch ONE detector (an edge to
    the boundary), every other one touches TWO; mechanism i shares exactly one detector with mechanism i + 1; these
    20 shared detectors are distinct and each mechanism in between is the pair of its two neighbours' joints; added
    up, the detectors cancel and the observable is flipped an odd number of times.
    Returns {'ok', 'problems' [...], 'n', 'joints' [...], 'observable_flips'}."""
    dets = [tuple(sorted(int(v) for v in d)) for d in dets]
    obs = [tuple(int(v) for v in o) for o in obs]
    n = len(dets)
    problems = []
    if n != int(n_expected) or len(obs) != n:
        problems.append("the path has %d mechanisms, not %d" % (n, int(n_expected)))
        return {"ok": False, "problems": problems, "n": n, "joints": [], "observable_flips": None}
    if any(len(set(d)) != len(d) for d in dets):
        problems.append("a mechanism lists a detector twice")
    for i, d in enumerate(dets):
        want = 1 if i in (0, n - 1) else 2
        if len(d) != want:
            problems.append("position %d touches %d detector(s); %s touches %d"
                            % (i, len(d), "an end of the chain (an edge to the boundary)" if want == 1 else
                               "a mechanism inside the chain", want))
    joints = []
    for i in range(n - 1):
        common = sorted(set(dets[i]) & set(dets[i + 1]))
        if len(common) != 1:
            problems.append("positions %d and %d share %d detector(s), not one" % (i, i + 1, len(common)))
            joints.append(None)
        else:
            joints.append(common[0])
    if None not in joints:
        if len(set(joints)) != len(joints):
            problems.append("a detector joins the chain twice (the path closes on itself)")
        for i in range(1, n - 1):
            if tuple(sorted((joints[i - 1], joints[i]))) != dets[i]:
                problems.append("position %d is not the edge between its two joints" % (i,))
        if n >= 2 and (dets[0] != (joints[0],) or dets[-1] != (joints[-1],)):
            problems.append("an end of the chain is not the edge from its joint to the boundary")
    par = {}
    for d in dets:
        for v in d:
            par[v] = par.get(v, 0) ^ 1
    left = sorted(v for v, x in par.items() if x)
    if left:
        problems.append("the sum of the path has %d detection event(s), not an empty syndrome" % (len(left),))
    if any(o not in ((), (0,)) for o in obs):
        problems.append("a mechanism flips an observable other than observable 0")
    flips = sum(1 for o in obs if 0 in o)
    if flips % 2 != 1:
        problems.append("the path flips the observable %d times: its sum does not flip it" % (flips,))
    return {"ok": not problems, "problems": problems, "n": n, "joints": joints, "observable_flips": flips}


# ----------------------------------------------------------------------------
# section 3: the ledger's table for the summary; section 4: NVIDIA's rows of part B
# ----------------------------------------------------------------------------

def ledger_rows(by_use, by_use_in_prior=None, table=None):
    """The plan's table against what was counted: rows (text, keys, planned, earlier run, this run) and the totals."""
    t = table or LEDGER_TABLE
    now = dict((str(k), int(v)) for k, v in (by_use or {}).items())
    old = dict((str(k), int(v)) for k, v in (by_use_in_prior or {}).items())
    rows, seen = [], set()
    extra = (("what the table leaves unused (%d of the %d): certificates made again in part A after R4.3's memory "
              "guard, and in part B the warm-up rows of NVIDIA's module (at most %d, which part A never takes)"
              % (int(t["unplanned"]), int(t["session_max"]), int(t.get("warmup_kept", WARMUP_KEPT))), int(t["unplanned"]),
              UNPLANNED_USES),
             ("ROWS COUNTED AFTER THEY WERE MADE (the driver of NVIDIA's code repeated an attempt by itself), against "
              "reserve 1 of session 6", int(t.get("after_bound", AFTER_BOUND)), (U_AFTER,)))
    for text, planned, uses in tuple(PLANNED_USE) + extra:
        seen.update(uses)
        rows.append({"use": text, "keys": list(uses), "at_most": int(planned),
                     "earlier_run": sum(old.get(u, 0) for u in uses), "this_run": sum(now.get(u, 0) for u in uses)})
    for key in sorted((set(now) | set(old)) - seen):
        rows.append({"use": key, "keys": [key], "at_most": 0, "earlier_run": old.get(key, 0), "this_run": now.get(key, 0)})
    total = sum(r["earlier_run"] + r["this_run"] for r in rows)
    after = old.get(U_AFTER, 0) + now.get(U_AFTER, 0)
    return {"rows": rows, "counted_by_session_7": total, "counted_in_this_run": sum(r["this_run"] for r in rows),
            "counted_in_the_earlier_run": sum(r["earlier_run"] for r in rows), "session_may_count": int(t["session_max"]),
            "planned_at_most": PLANNED_TOTAL, "prior": int(t["prior_base"]), "total_of_rule_3": int(t["prior_base"]) + total,
            "never_above": int(t["guard_total"]), "cap": int(t["cap"]), "left_under_the_cap": int(t["cap"]) - int(t["prior_base"]) - total,
            "counted_before_being_made": total - after, "counted_after_being_made": after,
            "reserves_of_session_6": [int(t["reserve_1"]), int(t["reserve_2"])],
            "reserve_1_used_for_rows_counted_after_being_made": after,
            "reserve_2_touched": int(t["prior_base"]) + total > int(t["cap"]) - int(t["reserve_2"]),
            "reserves_touched": after > 0 or int(t["prior_base"]) + total > int(t["guard_total"])}


def nvidia_rows(hits_per_basis):
    """(bases with hits, rows per basis, passes) of part B: every basis with hits has max(256, its hits) rows (the hit
    rows repeated), ONE p (0.006), 5 passes per row: 1,280 with one basis, 2,560 with two (plan section 3)."""
    return K6.K5.nvidia_rows(hits_per_basis, min_rows=NVIDIA_MIN_ROWS, n_ps=1, per_row=NVIDIA_PASSES_PER_ROW)


def list_digest_text(rows_per_basis):
    return K6.list_digest_text(rows_per_basis)


FAILED_ATTEMPT_KEYS = ("error_of_the_attempt_with_the_configured_batch", "error_of_the_attempt_on_cuda")


def rows_passed_again(case_infos, n_rows):
    """Plan section 3, "the one kind of pass that cannot be counted before it is made": from the driver's OWN records
    (the case.json files of reference_dump.py), the rows that NVIDIA's code passed beyond what was reserved (5 per row
    and basis, and the warm-up rows).  A hooked run records each failed attempt that it made again by itself (an
    out-of-memory error with the configured batch; the double-precision tier moved from the graphics card to the
    processor): each such attempt is taken as every row of that run (its rows are not recorded: an upper bound), plus
    one warm-up row when the run is compiled.  A run of the unmodified program records its attempts: every attempt
    after the first that was started is taken as every row of every basis (with '--runner launcher' there is none).
    case_infos: the parsed case.json files.  Returns (rows, [what was found])."""
    extra, found = 0, []
    for info in case_infos or []:
        bases = (info or {}).get("bases") or {}
        for b, binfo in sorted(bases.items()):
            for name, st in sorted(((binfo or {}).get("variants") or {}).items()):
                st = st or {}
                failed = [k for k in FAILED_ATTEMPT_KEYS if st.get(k)]
                if not failed:
                    continue
                # The driver gets a NEW status record from every attempt: after "out of memory with the configured
                # batch, the smaller batch fails too, the processor" only 'error_of_the_attempt_on_cuda' is left.
                # That key therefore stands for TWO attempts made before the last one (an upper bound: the first
                # attempt on the graphics card may have been the only one); the other key alone for one
                attempts = 2 if st.get("error_of_the_attempt_on_cuda") else 1
                rows = int(st.get("n_shots") or n_rows) + int(st.get("n_aux") or 0)
                compiled = bool(st.get("torch_compile", name == "asshipped"))
                k = attempts * (rows + (1 if compiled else 0))
                extra += k
                found.append({"basis": b, "run": name, "attempts_made_again": attempts, "rows_taken": k,
                              "why": [str(st.get(x))[:300] for x in failed]})
        for tag, r in sorted(((info or {}).get("runner_unmodified") or {}).items()):
            started = [a for a in ((r or {}).get("attempts") or []) if (a or {}).get("status") != "skipped"]
            if len(started) > 1:
                k = (len(started) - 1) * int(n_rows) * max(len(bases), 1)
                extra += k
                found.append({"run": "the unmodified program (%s)" % (tag,), "attempts_made_again": len(started) - 1,
                              "rows_taken": k, "why": [str((a or {}).get("error"))[:300] for a in started[:-1]]})
    return int(extra), found


def passes_beyond_the_reserve(case_infos, n_rows, counts, reserved_confirm, reserved_warmup):
    """(passes that were made beyond what part B reserved before the dump, what they are): the rows of the attempts
    that the driver made again by itself (rows_passed_again), and -- neither can happen by the reading of the
    programs, both are looked at -- the passes of my copy that confirm_hits.py's summary records beyond those
    reserved, and the warm-up rows that the records show beyond those reserved.  counts: what
    session4.nvidia_count_from_records reads in the records."""
    counts = counts or {}
    rows, found = rows_passed_again(case_infos, n_rows)
    conf = max(0, int(counts.get("confirm_hits_my_copy_f64", 0) or 0) + int(counts.get("confirm_hits_emulation_fp16", 0) or 0)
               - int(reserved_confirm))
    warm = max(0, int(counts.get("nvidia_compile_warmup_rows", 0) or 0) - int(reserved_warmup))
    return rows + conf + warm, {"rows_of_attempts_made_again_by_the_driver": rows, "attempts": found,
                                "comparison_passes_beyond_the_reserve": conf, "warm_up_rows_beyond_the_reserve": warm}


def source_patterns(obj):
    """{source id: its pattern}, from the 'sources' of the parsed candidates file: the six edges of a source set
    counted FROM ITS OWN BOUNDARY (a set at the end of the path of d = 17 is read from that end), so that the same
    shape at the two ends and in the two bases is one pattern.  Plan section 1: "the 41 sources are 12 distinct
    patterns ...: 'x of 41' is therefore not 41 independent tests, and the summary gives the number of patterns"."""
    out = {}
    for s in (obj or {}).get("sources") or []:
        f = sorted(int(x) for x in s["F17"])
        out[str(s["source"])] = tuple(f) if str(s.get("side")) == "start" else tuple(sorted(16 - x for x in f))
    return out


def per_source(candidates, results, patterns=None):
    """Plan S7.01: "for each of the 41 sources, the outcome of its control, of its seven-fault set and of its
    eight-fault set".  Returns [{'source', 'basis', 'pattern', 'control', 'seven', 'eight'}] in the order of the file;
    an outcome is 'fails', 'does not fail' or 'not evaluated'."""
    fam_key = {"P21-CTRL": "control", "P21-E1": "seven", "P21-E2": "eight"}
    rows, by = [], {}
    for c in candidates:
        if c["family"] not in fam_key:
            continue
        src = str(c.get("source"))
        if src not in by:
            by[src] = {"source": src, "basis": c["basis"], "pattern": list((patterns or {}).get(src) or []) or None,
                       "control": "not evaluated", "seven": "not evaluated", "eight": "not evaluated"}
            rows.append(by[src])
        r = (results or {}).get(c["id"])
        if r is not None:
            by[src][fam_key[c["family"]]] = PREDICT_FAILS if r["hit"] else PREDICT_NOT
    return rows


# ----------------------------------------------------------------------------
# section 4: the order of rule 4, the two proofs, R4.2
# ----------------------------------------------------------------------------

def rule4_key(h):
    """Plan section 4: (number of faults, basis X then Z, order of the file)."""
    return (int(h["n_faults"]), BASES.index(str(h["basis"])), int(h["file_index"]))


def rule4_order(hits):
    """The hits in the order in which R4.3 and R4.4 take them."""
    return sorted(hits, key=rule4_key)


def is_hit(per_p):
    """A hit: the pipeline is wrong and PyMatching alone is right, at p = 0.006 or 0.003 (plan section 2)."""
    return any(bool((per_p.get(q) or {}).get("HIT")) for q in PS_KEYS)


def hit_record(c):
    """The record of a hit for rule 4, from the result of its candidate (the keys s6_rule4.py reads)."""
    return {"id": c["id"], "distance": D, "basis": c["basis"], "record": int(c["record"]), "file_index": int(c["file_index"]),
            "family": c["family"], "n_faults": int(c["n_faults"]), "members": sorted(int(m) for m in c["members"]),
            "positions_on_path_1": [int(p) for p in c["positions"]], "prediction": c["prediction"],
            "source": c.get("source"), "symptom_weight": int(c["symptom_weight"]), "obs": int(c["obs"]),
            "pre_L": int(c["pre_L"]), "residual_weight": int(c["residual_weight"]),
            "margin_f64": float(c["margin_f64"]),
            "per_p": dict((q, {"HIT": bool(c["per_p"][q]["HIT"]),
                               "pymatching_alone_correct": bool(c["per_p"][q]["pymatching_alone_correct"]),
                               "pipeline_f64_correct": bool(c["per_p"][q]["pipeline_f64_correct"])}) for q in PS_KEYS)}


def r42_step(outcome, found, why_found=None):
    """Plan section 4, part B, the strict reading of session 6: R4.2 of a hit is what the comparison found ONLY when
    the recorded outcome of R4.2 is 'ran'; with any other outcome, or none, it is 'not decided' for every hit (an
    incomplete dump certifies nothing).  Returns (value, reason when it is None)."""
    if outcome == R42_RAN:
        return found, why_found
    return None, ("R4.2 is 'not decided' for every hit (its outcome: %s): no hit counts as held before R4.2 has the "
                  "outcome 'ran' (PLAN_SESION_7.md section 4)" % (outcome or "none recorded",))


def r42_found(nvidia_meta, confirm, basis, record, members, q=PB_KEY):
    """What confirm_hits.py says of ONE hit at p (True / False / None, reason): 'confirmed_as_shipped' of its record,
    only when the file sent to NVIDIA's module and the comparison list this record with these members (the rule of
    s4_summary.r42_lookup, written again here so that the summary needs the standard library only)."""
    sent = dict((int(r["record"]), sorted(int(m) for m in r["members"]))
                for r in (((nvidia_meta or {}).get("rows") or {}).get(basis) or []))
    mem = sorted(int(m) for m in members)
    if int(record) not in sent:
        return None, "not sent to NVIDIA's module"
    if sent[int(record)] != mem:
        return None, "the file for NVIDIA's module lists other members for this record (inconsistent)"
    if confirm is None:
        return None, "NVIDIA's module (R4.2) did not run, or its comparison wrote no summary"
    it = None
    for x in ((confirm.get("hits") or {}).get(basis) or []):
        if int(x.get("record", -1)) == int(record):
            it = x
    if it is None:
        return None, "not in the comparison's list of hits"
    if it.get("members") is not None and sorted(int(m) for m in it["members"]) != mem:
        return None, "the comparison lists other members for this record (inconsistent)"
    e = (it.get("per_p") or {}).get(q)
    if e is None:
        return None, "NVIDIA's module was not examined at p=%s (incomplete)" % (q,)
    v = e.get("confirmed_as_shipped")
    if v is None:
        return None, "a run of NVIDIA's at p=%s is missing or not as shipped (incomplete)" % (q,)
    return bool(v), None


def two_proofs(hit_q, r43_holds, r44_holds):
    """Plan section 4: "a hit on which R4.3 and R4.4 hold at p is a failing set that satisfies the two proofs at p".
    Returns None when the set is not a hit at this p (nothing to prove); else True (both hold), False (one does not
    hold) or 'not decided' (neither fails and one is not decided)."""
    if not hit_q:
        return None
    if r43_holds is False or r44_holds is False:
        return False
    if r43_holds is True and r44_holds is True:
        return True
    return "not decided"


def verdicts(hits, r43_items, r44_items, r42=None):
    """One record per hit, in the order given.  r43_items: {hit id: the item of r43_results.json}; r44_items: {hit id:
    {p key: the record of r44_results.json}}; r42: None (part A: NVIDIA's code has not run) or {'outcome', 'meta'
    (the file of hits sent), 'confirm' (confirm_summary.json)}.
    Per p: 'hit' (the candidate's record AND, when R4.3 re-evaluated it, the re-evaluation), 'R4.3', 'R4.4',
    'two_proofs' (two_proofs()), 'a2' (the verdict of the right class of the raw syndrome against W_min / 2).
    At p = 0.006 also 'R4.2' and 'certified' (R4.2, R4.3 and R4.4 hold): True, False or 'not decided'."""
    out = []
    for h in hits:
        hid = hit_id(D, h)
        e43 = (r43_items or {}).get(hid) or {}
        r43 = e43.get("r43") or {"holds": None, "reason": "R4.3 did not run (no results)"}
        rev = e43.get("reevaluation")
        per = {}
        for q in PS_KEYS:
            hit_c = bool(((h.get("per_p") or {}).get(q) or {}).get("HIT"))
            hit_r = None if rev is None else bool(((rev.get("per_p") or {}).get(q) or {}).get("hit"))
            hit_q = hit_c and (hit_r is not False)
            v44d = ((r44_items or {}).get(hid) or {}).get(q) or {"holds": None, "decided": False,
                                                                "reason": "R4.4 did not run (no results)"}
            v44 = v44d.get("holds") if v44d.get("decided") else None
            tp = two_proofs(hit_q, r43.get("holds"), v44)
            a2 = v44d.get("a2") or {}
            rec = {"hit": hit_q, "hit_in_the_candidates_step": hit_c, "hit_in_the_reevaluation": hit_r,
                   "R4.3": r43.get("holds"), "R4.4": v44, "two_proofs": tp, "a2_verdict": a2.get("verdict"),
                   "a2_reason": a2.get("reason") or a2.get("error"),
                   "notes": {"R4.3": None if r43.get("holds") is not None else r43.get("reason"),
                             "R4.4": None if v44 is not None else v44d.get("reason")}}
            if q == PB_KEY:
                if r42 is None:
                    v42, why = None, "part A: NVIDIA's code has not run (R4.2 is part B)"
                else:
                    found, why_f = r42_found(r42.get("meta"), r42.get("confirm"), str(h["basis"]), int(h["record"]),
                                             h["members"], q)
                    v42, why = r42_step(r42.get("outcome"), found, why_f)
                    rec["r42_information"] = {"confirmed_as_shipped": found, "note": why_f}
                rec["R4.2"] = v42
                rec["notes"]["R4.2"] = why
                if not hit_q:
                    rec["certified"] = None
                elif tp is False or v42 is False:
                    rec["certified"] = False
                elif tp is True and v42 is True:
                    rec["certified"] = True
                else:
                    rec["certified"] = "not decided"
            per[q] = rec
        out.append({"id": hid, "candidate": h.get("id"), "family": h["family"], "basis": h["basis"],
                    "record": int(h["record"]), "file_index": int(h["file_index"]), "n_faults": int(h["n_faults"]),
                    "members": [int(m) for m in h["members"]], "positions_on_path_1": h.get("positions_on_path_1"),
                    "prediction": h.get("prediction"), "source": h.get("source"), "per_p": per,
                    "two_proofs_at": [q for q in PS_KEYS if per[q]["two_proofs"] is True],
                    "not_decided_at": [q for q in PS_KEYS if per[q]["two_proofs"] == "not decided"],
                    "certified_at_p0.006": per[PB_KEY].get("certified") is True,
                    # plan section 4: R4.2 RAN and does not hold on a hit with the two proofs: reported apart, "a
                    # failing set of our double-precision copy, with the two proofs, that NVIDIA's code as shipped does
                    # not reproduce"; never in S7.03 nor in the list of S7.05
                    "r42_does_not_hold": per[PB_KEY].get("R4.2") is False and per[PB_KEY]["two_proofs"] is True,
                    "margin_f64": h.get("margin_f64"), "symptom_weight": h.get("symptom_weight"),
                    "residual_weight": h.get("residual_weight"),
                    "r43_min_margin_over_radius": r43.get("min_margin_over_radius")})
    return out


# ----------------------------------------------------------------------------
# section 5: the tables per family and basis, the facts, the sentences
# ----------------------------------------------------------------------------

def _empty_cell():
    c = {"candidates": 0, "evaluated": 0, "hits": 0, "two_proofs": 0, "not_decided": 0, "certified_p0.006": 0,
         "r42_does_not_hold": 0, "hits_whose_control_fails": 0,
         "pymatching_alone_wrong": 0, "pipeline_wrong": 0, "both_wrong": 0}
    for q in PS_KEYS:
        c["hits_p" + q] = c["two_proofs_p" + q] = c["pymatching_alone_wrong_p" + q] = c["pipeline_wrong_p" + q] = 0
    return c


def family_tables(candidates, results, vs):
    """{family: {'X': cell, 'Z': cell, 'all': cell}} (plan section 5): candidates, evaluated, hits at each p and at
    some p, hits with the two proofs at each p and at some p, hits certified at p = 0.006, candidates on which
    PyMatching alone is wrong, on which the pipeline is wrong, on which both are.
    candidates: load_candidates(); results: {candidate id: its result}; vs: verdicts()."""
    tab = dict((f, dict((b, _empty_cell()) for b in BASES + ("all",))) for f in FAMILIES)
    by_cand = dict((v["candidate"], v) for v in (vs or []))
    # the sources whose control (six faults, predicted not to fail) fails: a seven- or eight-fault set of such a source
    # "fails for a reason that the rule did not give" and is counted apart (plan S7.01)
    bad_sources = set(str(c.get("source")) for c in candidates if c["family"] == "P21-CTRL"
                      and ((results or {}).get(c["id"]) or {}).get("hit"))
    for c in candidates:
        r = (results or {}).get(c["id"])
        v = by_cand.get(c["id"])
        for b in (c["basis"], "all"):
            cell = tab[c["family"]][b]
            cell["candidates"] += 1
            if r is None:
                continue
            cell["evaluated"] += 1
            pp = r["per_p"]
            cell["hits"] += int(is_hit(pp))
            cell["hits_whose_control_fails"] += int(is_hit(pp) and c["family"] in ("P21-E1", "P21-E2")
                                                    and str(c.get("source")) in bad_sources)
            cell["pymatching_alone_wrong"] += int(any(not pp[q]["pymatching_alone_correct"] for q in PS_KEYS))
            cell["pipeline_wrong"] += int(any(not pp[q]["pipeline_f64_correct"] for q in PS_KEYS))
            cell["both_wrong"] += int(any((not pp[q]["pymatching_alone_correct"]) and (not pp[q]["pipeline_f64_correct"])
                                          for q in PS_KEYS))
            for q in PS_KEYS:
                cell["hits_p" + q] += int(bool(pp[q]["HIT"]))
                cell["pymatching_alone_wrong_p" + q] += int(not pp[q]["pymatching_alone_correct"])
                cell["pipeline_wrong_p" + q] += int(not pp[q]["pipeline_f64_correct"])
            if v is not None:
                cell["two_proofs"] += int(bool(v["two_proofs_at"]))
                cell["not_decided"] += int(bool(v["not_decided_at"]))
                cell["certified_p0.006"] += int(bool(v["certified_at_p0.006"]))
                cell["r42_does_not_hold"] += int(bool(v.get("r42_does_not_hold")))
                for q in PS_KEYS:
                    cell["two_proofs_p" + q] += int(v["per_p"][q]["two_proofs"] is True)
    return tab


def exit_code_a(stopped, complete, vs):
    """Plan section 6, part A: a stop code (10, 11, 13); else 21 with at least one hit with the two proofs; else 14
    with something not decided (the candidates not all evaluated, or a (hit, p) whose two proofs are not decided);
    else 20 with hits; else 0.  21 wins over 14, as in session 6."""
    if stopped:
        return int(stopped)
    if any(v["two_proofs_at"] for v in vs):
        return EXIT_PROVED
    if not complete or any(v["not_decided_at"] for v in vs):
        return EXIT_INCOMPLETE
    return EXIT_HITS if vs else EXIT_NO_HIT


def exit_code_b(stopped, vs_sent, counted_after=0):
    """Plan section 6, part B: a stop code (10, 11, 13); else 14, WHATEVER ELSE WAS FOUND, when rows were counted
    after being made (plan section 3: counted_after > 0, or rows that could not be counted at all); else 21 with at
    least one hit certified at p = 0.006 (21 wins over 14 in every other case); else 14 when R4.2 is not decided for
    a hit that was sent; else 20."""
    if stopped:
        return int(stopped)
    if counted_after:
        return EXIT_INCOMPLETE
    if any(v["certified_at_p0.006"] for v in vs_sent):
        return EXIT_PROVED
    if not vs_sent or any(v["per_p"][PB_KEY].get("certified") == "not decided" for v in vs_sent):
        return EXIT_INCOMPLETE
    return EXIT_HITS


def _n(v):
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _fam_line(cell, part, r42_outcome_text):
    cert = "%d are certified at p = 0.006" % (_n(cell["certified_p0.006"]),)
    if part != "b":
        cert += " (part A: NVIDIA's code has not run; a set can be certified only by part B)"
    elif r42_outcome_text != R42_RAN:
        cert += " (R4.2 is 'not decided': %s)" % (r42_outcome_text or "no outcome recorded",)
    apart = ""
    if _n(cell.get("r42_does_not_hold")):
        apart += ("; REPORTED APART: %d failing set(s) of our double-precision copy, with the two proofs, that NVIDIA's "
                  "code as shipped does not reproduce (R4.2 ran and does not hold)" % (_n(cell["r42_does_not_hold"]),))
    if _n(cell.get("hits_whose_control_fails")):
        apart += ("; COUNTED APART: %d of these failing sets have a control that fails too: they fail for a reason that "
                  "the rule did not give" % (_n(cell["hits_whose_control_fails"]),))
    return ("%d are failing sets of our implementation (a hit at p = 0.006: %d; at p = 0.003: %d); %d satisfy the two "
            "proofs (at p = 0.006: %d; at p = 0.003: %d; not decided: %d); %s%s"
            % (_n(cell["hits"]), _n(cell["hits_p0.006"]), _n(cell["hits_p0.003"]), _n(cell["two_proofs"]),
               _n(cell["two_proofs_p0.006"]), _n(cell["two_proofs_p0.003"]), _n(cell["not_decided"]), cert, apart))


def readings(facts):
    """The sentences of PLAN_SESION_7.md section 5, each with its identifier, applied mechanically.  facts:
        'part'       'a' or 'b'
        'stopped'    None, or {'code', 'why'} when the run stopped (10, 11, 13)
        'tables'     family_tables()
        'verdicts'   verdicts()
        'r42'        None, or {'outcome'} (part B)
        'path_rounds' {basis: [rounds of the detectors of path 1]} (the gate's record), or None
        'a2_verdicts' {verdict: n} over the decided (hit, p), 'a2_not_reached' n
    Returns {'not_decided': text or None, 'sentences': [{'id', 'name', 'applies', 'text'}]}."""
    out = {"not_decided": None, "sentences": []}
    S = out["sentences"]

    def add(num, name, applies, text):
        S.append({"id": "S7.%02d" % (num,), "name": name, "applies": bool(applies), "text": text})

    part = str(facts.get("part") or "a")
    always7 = "Nothing in this session is a statement about logical error rates."
    always8 = ("Part B is the one further run of this plan: it evaluates no candidate and decides R4.2 at p = 0.006 "
               "only.  What R4.3 or R4.4 left 'not decided' in part A stays not decided."
               + ("  (This run is part B.)" if part == "b" else ""))
    text10 = ("A hard check on NVIDIA's code failed at d = 21 (exit code 11): the hits of part A, and the result of "
              "session 5 at d = 21 (no failing set among 100,000 candidates of two to four faults), are statements about "
              "a program that differs from NVIDIA's there, and the paper withdraws them until the difference is "
              "understood.")
    stopped = facts.get("stopped")
    if stopped:
        out["not_decided"] = ("the run stopped (exit %s: %s): no sentence of PLAN_SESION_7.md section 5 about what was "
                              "found is evaluated" % (stopped.get("code"), stopped.get("why")))
        add(7, "no_logical_error_rates", True, always7)
        add(8, "one_further_run", True, always8)
        hard = bool(stopped.get("hard_check_failed"))
        add(10, "hard_check_failed_at_d21", hard, text10 if hard else
            "Does not apply: the run did not stop on a failed hard check of NVIDIA's code.")
        return out
    tab = facts.get("tables") or {}
    vs = list(facts.get("verdicts") or [])
    oc = (facts.get("r42") or {}).get("outcome")
    cell = lambda f: (tab.get(f) or {}).get("all") or _empty_cell()
    done = lambda f: _n(cell(f)["evaluated"]) == _n(cell(f)["candidates"]) > 0
    # 1 ---------------------------------------------------------------------------------------------------------
    e1, e2, tt, ct = cell("P21-E1"), cell("P21-E2"), cell("P21-T"), cell("P21-CTRL")
    all_pred = all(done(f) for f in PREDICTED_FAMILIES)
    if all_pred:
        add(1, "predicted_sets", True,
            "Of the %d sets of seven faults predicted to fail at d = 21 (family P21-E1), %s.  Of the %d sets of eight "
            "faults predicted to fail at d = 21 (family P21-E2), %s.  Of the %d failing sets of our double-precision "
            "copy at d = 17, %d of them certified there, placed at d = 21 (family P21-T, seven or eight faults), %s.  "
            "The three families are given apart and are not added up (totals over the families, where a program prints "
            "them, are bookkeeping and are not quoted).  The %d sources of P21-E1 and P21-E2 are %s distinct patterns "
            "of six edges, placed in two bases and at the two ends of the path: 'x of 41' is not 41 independent tests; "
            "the outcome of the control, of the seven-fault set and of the eight-fault set of each source is in the "
            "per-source table.  The sets and the predictions were fixed before the session, in a file whose SHA-256 is "
            "%s; they were built from the failing sets of d = 17."
            % (_n(e1["candidates"]), _fam_line(e1, part, oc), _n(e2["candidates"]), _fam_line(e2, part, oc),
               _n(tt["candidates"]), P21T_CERTIFIED_AT_D17, _fam_line(tt, part, oc), _n(ct["candidates"]),
               facts.get("n_patterns") if facts.get("n_patterns") is not None else "(not computed)",
               INPUT_FILES[CANDIDATES_FILE]))
    else:
        add(1, "predicted_sets", False,
            "Does not apply: not every predicted set was evaluated (evaluated: P21-E1 %d of %d, P21-E2 %d of %d, P21-T "
            "%d of %d); no count is given as a result."
            % (_n(e1["evaluated"]), _n(e1["candidates"]), _n(e2["evaluated"]), _n(e2["candidates"]),
               _n(tt["evaluated"]), _n(tt["candidates"])))
    # 2 ---------------------------------------------------------------------------------------------------------
    if done("P21-CTRL"):
        c = _n(ct["hits"])
        add(2, "control_sets", True,
            "Of the %d control sets of six faults, predicted not to fail, %d fail.%s"
            % (_n(ct["candidates"]), c, "" if c == 0 else
               "  Those %d are failing sets of six faults of our implementation at d = 21 and are reported as such, "
               "AGAINST the prediction (a hit at p = 0.006: %d; at p = 0.003: %d; with the two proofs: %d; certified at "
               "p = 0.006: %d)." % (c, _n(ct["hits_p0.006"]), _n(ct["hits_p0.003"]), _n(ct["two_proofs"]),
                                    _n(ct["certified_p0.006"]))))
    else:
        add(2, "control_sets", False, "Does not apply: only %d of the %d control sets were evaluated."
            % (_n(ct["evaluated"]), _n(ct["candidates"])))
    # 3 ---------------------------------------------------------------------------------------------------------
    cert = [v for v in vs if v["certified_at_p0.006"]]
    # "A set on which R4.2 ran and does not hold never enters this sentence" (nor the list of S7.05)
    refuted = [v for v in vs if v.get("r42_does_not_hold")]
    proved = [v for v in vs if v["two_proofs_at"] and not v.get("r42_does_not_hold")]
    said_apart = ("" if not refuted else
                  "  REPORTED APART, not in this sentence: %d failing set(s) of our double-precision copy, with the two "
                  "proofs, that NVIDIA's code as shipped does not reproduce (fewest faults among them: %d)."
                  % (len(refuted), min(int(v["n_faults"]) for v in refuted)))

    def control_note(sets, k):
        ctl = [v for v in sets if int(v["n_faults"]) == k and v["family"] == "P21-CTRL"]
        return "" if not ctl else ("  %d of the set(s) of that size are control sets, predicted NOT to fail: this is "
                                   "against the prediction (S7.02)." % (len(ctl),))

    if cert or proved:
        kc = min(int(v["n_faults"]) for v in cert) if cert else None
        kp = min(int(v["n_faults"]) for v in proved) if proved else None
        if cert:
            text = ("The smallest failing set that we know at d = 21 has %d faults (certified at p = 0.006: R4.2, R4.3 "
                    "and R4.4 hold; %d set(s) of that size), fewer than half the code distance (%.1f); it is an upper "
                    "bound, from sets built on one path per basis by a rule derived at d = 17.%s"
                    % (kc, sum(1 for v in cert if int(v["n_faults"]) == kc), HALF_DISTANCE, control_note(cert, kc)))
            if kp is not None and kp < kc:
                text += ("  A set of %d faults satisfies the two proofs and is NOT certified (R4.2 was not decided for "
                         "it; said as such): it is not that smallest certified set.%s" % (kp, control_note(proved, kp)))
        else:
            text = ("The smallest failing set that we know at d = 21 has %d faults, fewer than half the code distance "
                    "(%.1f); it SATISFIES THE TWO PROOFS (R4.3 and R4.4) and is NOT certified (said as such: %s); it is "
                    "an upper bound, from sets built on one path per basis by a rule derived at d = 17.%s"
                    % (kp, HALF_DISTANCE, "NVIDIA's code has not run, part A" if part != "b" else
                       "R4.2 was not decided for it", control_note(proved, kp)))
        add(3, "smallest_known", True, text + said_apart + "  NOT SAID: that the smallest failing weight at d = 21 is "
                                                         "that number; that sets of fewer faults are corrected.")
    else:
        add(3, "smallest_known", False, "Does not apply: no set is certified at p = 0.006 and none satisfies the two "
                                        "proofs with R4.2 not decided; no sentence about the smallest failing set known "
                                        "at d = 21 is written." + said_apart)
    # 4 ---------------------------------------------------------------------------------------------------------
    n_pred_hits = sum(_n(cell(f)["hits"]) for f in PREDICTED_FAMILIES)
    n_pred = sum(_n(cell(f)["candidates"]) for f in PREDICTED_FAMILIES)
    if all_pred and n_pred_hits == 0:
        add(4, "no_predicted_set_fails", True,
            "The description of the failures of d = 17 did not predict failing sets at d = 21 (0 of %d).  The "
            "description does not transfer; no other conclusion is drawn." % (n_pred,))
    else:
        add(4, "no_predicted_set_fails", False,
            "Does not apply (%s)." % ("at least one predicted set fails" if n_pred_hits else
                                      "not every predicted set was evaluated",))
    # 5 ---------------------------------------------------------------------------------------------------------
    if cert:
        here = "%d (certified at p = 0.006)" % (min(int(v["n_faults"]) for v in cert),)
    elif proved:
        here = "%d (the two proofs, not certified)" % (min(int(v["n_faults"]) for v in proved),)
    else:
        here = "no failing set with the two proofs in this session"
    add(5, "list_by_distance", True,
        "The list by distance may be given side by side with half the distance: 3 at d = 9 (4.5), 4 at d = 11 (5.5) and "
        "at d = 13 (6.5), 6 at d = 17 (8.5), and at d = 21 (10.5): %s.  All are upper bounds from searches and tests of "
        "different kinds.  No law in d is fitted.  What may be said beyond the list is only what this plan tested: "
        "whether a rule written from the sets of d = 17 gave failing sets at d = 21, and in how many cases (%s)."
        % (here, "P21-E1: %d of %d; P21-E2: %d of %d; P21-T: %d of %d; each family apart"
           % (_n(e1["hits"]), _n(e1["candidates"]), _n(e2["hits"]), _n(e2["candidates"]), _n(tt["hits"]),
              _n(tt["candidates"])) if all_pred else "not every predicted set was evaluated"))
    # 6 ---------------------------------------------------------------------------------------------------------
    rounds = facts.get("path_rounds") or {}
    in_round_1 = bool(rounds) and all([int(x) for x in (rounds.get(b) or [])] == [1] for b in BASES)
    pm_wrong = sum(_n(cell(f)["pymatching_alone_wrong"]) for f in FAMILIES)
    a2v = dict((str(k), _n(v)) for k, v in (facts.get("a2_verdicts") or {}).items())
    not_below = sum(v for k, v in a2v.items() if k != VERDICT_BELOW)
    seen = ("rounds of the detectors of path 1: %s; candidates on which PyMatching alone is wrong: %d; verdicts of the "
            "right class of the raw syndrome against W_min / 2 over the decided (hit, p): %s (not reached: %d)"
            % (", ".join("%s %s" % (b, rounds.get(b)) for b in BASES) if rounds else "not recorded", pm_wrong,
               a2v or "none", _n(facts.get("a2_not_reached"))))
    if in_round_1 and pm_wrong == 0 and not_below == 0:
        add(6, "inside_the_guarantee", True,
            "These sets are subsets of one path per basis, whose detectors lie in round 1; they are inside the matcher's "
            "guarantee by construction (eight edges of that path weigh less than half of it), so that PyMatching alone "
            "being right on them is not a finding.  Found: %s." % (seen,))
    else:
        add(6, "inside_the_guarantee", False,
            "Does NOT apply as written: what was found does not match the sentence (%s).  TO BE READ BY THE "
            "COORDINATOR before anything is said about the matcher's guarantee." % (seen,))
    add(7, "no_logical_error_rates", True, always7)
    add(8, "one_further_run", True, always8)
    ran = part == "b" and oc == R42_RAN
    add(9, "agreement_with_nvidia_at_d21", ran,
        ("Our implementation agreed with NVIDIA's code at d = 21 on the %s hit rows compared (circuit, network input, "
         "decisions) -- %s distinct hit(s), each row repeated, at p = 0.006.  NOT 'was validated at d = 21'."
         % (facts.get("rows_compared"), facts.get("hits_compared"))) if ran else
        "Does not apply: R4.2 did not run to its end at d = 21 (%s)." % (
            "part A: NVIDIA's code has not run" if part != "b" else "its outcome: %s" % (oc or "none recorded",),))
    add(10, "hard_check_failed_at_d21", False, "Does not apply: no hard check on NVIDIA's code failed at d = 21.")
    return out


P21T_CERTIFIED_AT_D17 = 14               # plan section 1: of the 25 sources of P21-T, 14 are certified at d = 17


def cand_dir(out):
    """Where the candidates step writes: s7_gate.json, s7_candidates_results.json, s7_candidates.csv, s7_hits.json."""
    return os.path.join(out, "candidates")


def nvidia_dir(out):
    """Where part B writes: the file of hits for NVIDIA's module, nvidia_plan.json, r42_outcome.json, ref_nvidia/,
    confirm_nvidia/."""
    return os.path.join(out, "nvidia_d%d" % (D,))


GATE_FILE, RESULTS_FILE, HITS_FILE, CSV_FILE = "s7_gate.json", "s7_candidates_results.json", "s7_hits.json", "s7_candidates.csv"
NVIDIA_TAG = "s7_fast_d%d" % (D,)        # <tag>_hits_for_nvidia.npz / .json
SUMMARY_A_JSON, SUMMARY_A_TXT = "session7a_summary.json", "SESSION7A_SUMMARY.txt"
SUMMARY_B_JSON, SUMMARY_B_TXT = "session7b_summary.json", "SESSION7B_SUMMARY.txt"
# what part A leaves for part B (the folder session7_prior/ of the code dataset): the ledger is required
PRIOR_FILES = (LEDGER_NAME, HITS_FILE, RESULTS_FILE, GATE_FILE, "r43_results.json", "r44_results.json",
               SUMMARY_A_JSON, SUMMARY_A_TXT)
PRIOR_REQUIRED = (LEDGER_NAME, HITS_FILE, RESULTS_FILE, "r43_results.json", "r44_results.json")
