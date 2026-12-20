#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5b_core.py -- the numbers and the decision rules of PART B of session 5 of Idea A (PLAN_SESION_5.md sections 2-7,
written 2026-11-21 and corrected twice the same day, before anything of it ran), as PURE functions: standard library
only (no numpy, no stim, no torch), so that every rule here can be checked anywhere in seconds
(src/tests/test_session5b.py --pure).  search5.py, s5b_rule4.py, s5b_summary.py and session5b.py use them; nothing
here evaluates a network or a matcher.  Nothing from NVIDIA is imported.

  the plan's pin             PLAN5_SHA256: the ONE constant of part B (session5b.py, vm/run_session5b.sh and the
                             notebook read it from here)
  section 2                  distances, budgets and their halves per basis, seeds 20261121 + 100 d' + offset, the
                             ledger's prior (132,857 = 131,291 + part A's reserved 1,566) and its table of planned use
  section 2, family D'       round_robin(): each pattern in turn gives its next placement that is valid and not a
                             duplicate; invalid ones (counted by reason) and duplicates (counted) are skipped INSIDE
                             the turn; a pattern with none left is skipped from then on
  section 3                  reevaluation_order(): screen hits with fewest faults first, then decisions inside the
                             margin, then the 1 % sample; split_by_allowance(): what is re-evaluated and what waits
                             when the allowance of a distance ends
  section 4                  first_hits() / distance_list(): per distance and basis the first 300 hits, fewest faults
                             first, then evaluation order; rotation_schedule(): distances 21, 17, 13 in rotation, 25
                             hits at a time, a distance with fewer left gives what it has and is then skipped
  section 1 (A2), section 4  three_way(): "below" / "above" / "equal within delta" for the right class
  section 5                  readings(): which of the sentences fixed in advance apply at each d'
  section 7                  parse_declaration(): SESSION5B_EARLIER_RUNS.txt
"""
from __future__ import annotations

# ---- the plan's pin (ONE constant) --------------------------------------------------------------------------------
# PLAN_SESION_5.md as it stands after the FOURTH entry of its section 9 (2026-11-21).  The third entry gave the
# "Precisions of part B" at the end of its section 6, which record the decisions of the review of this code
# (reports/27); the fourth changes item 3 of A1 (part A) and nothing of sections 2 to 7.  Part B's first push pinned
# the third text (fdc0ebee...aaae9e) and stopped in its self-checks before anything of the plan ran (reports/30);
# its second push pins the text as it stands.  A change of the plan changes this value: the session refuses to
# start until the code pins the new text.
PLAN_NAME = "PLAN_SESION_5.md"
PLAN5_SHA256 = "e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5"
RULES_SHA256_KNOWN = "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"   # information

# ---- PLAN_SESION_5.md section 2, fixed before the run -------------------------------------------------------------
DISTANCES = (13, 17, 21)                 # d' = 13, then 17, then 21, T = d'
SRC_D, SRC_T = 9, 9                      # the 490 patterns live at d = 9 (session 2's model)
PS = (0.006, 0.003)
REF_P = 0.006                            # mechanism index = position in the undecomposed model at p = 0.006
BASES = ("X", "Z")
FAMILIES = ("T", "A", "D", "B")          # T', A', D', B' in the plan's order (the letters name the store's families)
FAM_ORDER = {"T": 0, "A": 1, "D": 2, "B": 3}
FAM_TEXT = {"T": "T'", "A": "A'", "D": "D'", "B": "B'"}
T_COUNTS = {"X": 283, "Z": 207}          # the 490 certified sets of d = 9, by basis
# family budgets over both bases (A', D', B' are split in halves between the bases; T' has the images of each basis)
BUDGETS_BOTH = {13: {"A": 12000, "D": 60000, "B": 17510},
                17: {"A": 14000, "D": 66000, "B": 19510},
                21: {"A": 16000, "D": 66000, "B": 17510}}
CANDIDATES_PLANNED = {13: 90000, 17: 100000, 21: 100000}
SEED_BASE = 20261121                     # seeds: 20261121 + 100 d' + offset
SEED_OFFSETS = {"A": {"X": 0, "Z": 1}, "B": {"X": 10, "Z": 11}, "D": {"X": 20, "Z": 21},
                "D_CHECK": {"X": 30, "Z": 31}, "TWO_PATH": {"X": 40, "Z": 41}, "PORT_CHECK": {"X": 50, "Z": 51}}
MIN_SIZE, MAX_SIZE = 2, 4                # a candidate is a set of 2 to 4 distinct mechanisms
A_SIZES = (4, 3, 2)                      # family A': all subsets of size 4, then 3, then 2
A_MAX_PATHS, A_MAX_RUNS = 200, 2000      # at most 200 kept paths per basis from the exact path and 2,000 runs
A_PERTURBATION, A_REL_TOL = 0.05, 1e-9
B_SEEDS, B_MAX_STEPS, B_MAX_TRIES = 500, 400, 64
D_CHECK_SAMPLE = 500                     # evaluated placements per basis and distance checked by fault injection
TWO_PATH_SAMPLE = 200                    # evaluated candidates per basis and distance checked by the two paths
# ---- section 3 -----------------------------------------------------------------------------------------------------
MARGIN_FAST = 0.014380839148401492       # rule 1(b) margin of the Fast model (session 1; inclusive)
DELTA_NEAR_LIMIT, DELTA_ALL_LIMIT, NEAR_THRESHOLD = 1e-3, 1e-2, 1.0
SAMPLE_DENOMINATOR = 100                 # the 1 % sample: SHA-256 digest < floor(2^64 / 100)
BATCH = 256                              # candidates screened per batch
F64_ALLOWANCE = 15000                    # double-precision evaluations per distance, at most
PORT_CHECK_SHOTS, PORT_CHECK_SETS = 100, 99   # 100 + 100 sampled shots, 99 symptoms of 2-4 mechanisms, the zero syndrome
PORT_CHECK_INPUTS = 2 * PORT_CHECK_SHOTS + PORT_CHECK_SETS + 1   # 300 per basis and distance
# ---- section 4 -----------------------------------------------------------------------------------------------------
LIST_LIMIT = 300                         # per distance and basis: the first 300 hits
ROTATION_ORDER = (21, 17, 13)
ROTATION_CHUNK = 25
NVIDIA_MIN_ROWS = 256                    # as sessions 2-4: hit rows repeated to at least 256 rows per basis
NVIDIA_PASSES_PER_ROW = 5                # fp64, asshipped, asshipped_nocompile, the unmodified program twice (per p)
R43_BUDGET_MIN, R44_LIMIT_MIN, R44_MAX_EVENTS = 90.0, 20.0, 24
# ---- section 6: the step limits in minutes, 480 in all; time a step does not use is not moved ---------------------
STEP_LIMITS_MIN = (("00 set-up and input checks", 15), ("01 self-checks and the three port checks", 45),
                   ("02 search at d' = 13", 40), ("03 search at d' = 17", 80), ("04 search at d' = 21", 130),
                   ("05 NVIDIA's set-up and R4.2", 50), ("06 R4.3", 90), ("07 R4.4", 20), ("08 summary", 10))
SEARCH_LIMIT_MIN = {13: 40, 17: 80, 21: 130}
# ---- section 2: the ledger of rule 3 of the Fast model -------------------------------------------------------------
RULE3_CAP = 500000
S3_FAST_TOTAL = 131291                   # session 3's ledger: 24,152 + 97,756 + 9,383 (prior 121,908 + started 9,383)
PART_A_RESERVED = 1566                   # part A: A4 60 + A5 1,506, reserved whether or not part A has run
PRIOR_B = S3_FAST_TOTAL + PART_A_RESERVED    # 132,857
PLANNED_USE = (("part A: A4 on 20 sets of the Fast model, 3 passes each", 60),
               ("part A: A5 on the 502 certified sets of the Fast model, 3 passes each", 1506),
               ("port checks of the screen (300 inputs per basis and distance, screen and double precision)", 3600),
               ("candidates, screened once each (90,000 + 100,000 + 100,000)", 290000),
               ("double-precision evaluations of the search, at most 15,000 per distance", 45000),
               ("rule 4: one double-precision re-evaluation per hit of the list", 1800),
               ("R4.3: two interval passes per hit of the list", 3600),
               ("NVIDIA's module on the hits of the list: 5 per row, basis and p", 18000))
PLANNED_TOTAL = 363566
NOT_PLANNED = RULE3_CAP - S3_FAST_TOTAL - PLANNED_TOTAL          # 5,143: not used
# the uses of part B's ledger file (per distance) and what the plan's table gives each of them
USES = ("port_check_screen", "port_check_f64", "search_screen", "search_f64", "rule4_reevaluation", "r43_passes",
        "nvidia_rows")
DECLARATION_NAME = "SESSION5B_EARLIER_RUNS.txt"
DECLARATION_KEY = "earlier_runs_of_session5b"

CAUSE_SCREEN_HIT = "screen hit"
CAUSE_IN_MARGIN = "a screen decision inside the margin"
CAUSE_SAMPLE = "the 1 % sample"
VERDICT_BELOW, VERDICT_ABOVE, VERDICT_EQUAL = "below", "above", "equal within delta"


def pk(p):
    return "%g" % (float(p),)


PS_KEYS = tuple(pk(p) for p in PS)


# ----------------------------------------------------------------------------
# section 2: budgets, seeds, the ledger's table
# ----------------------------------------------------------------------------

def budgets_for(d):
    """{family: {basis: budget}} at d': T' has the images of each basis (283 in X, 207 in Z); the budgets of A', D'
    and B' are split in halves between the bases."""
    d = int(d)
    if d not in BUDGETS_BOTH:
        raise ValueError("the plan searches d' = 13, 17 and 21 only; got %r" % (d,))
    out = {"T": dict(T_COUNTS)}
    for f in ("A", "D", "B"):
        both = int(BUDGETS_BOTH[d][f])
        if both % 2:
            raise ValueError("the budget of family %s at d' = %d (%d) is odd: it cannot be split in halves" % (f, d, both))
        out[f] = {"X": both // 2, "Z": both // 2}
    return out


def budget_total(budgets, bases=BASES):
    return int(sum(int(budgets[f][b]) for f in FAMILIES for b in bases))


def seed_of(d, what, basis, base=SEED_BASE, offsets=None):
    """PLAN_SESION_5.md section 2: 20261121 + 100 d' + offset (A' 0/1, B' 10/11, D' 20/21, the fault-injection sample
    of D' 30/31, the two-path sample 40/41, the port check 50/51; X/Z)."""
    off = (offsets or SEED_OFFSETS)[what][basis]
    return int(base) + 100 * int(d) + int(off)


def planned_per_distance(d):
    """What the plan's table gives one distance for each use of part B's ledger."""
    n_b, n_p = len(BASES), len(PS)
    return {"port_check_screen": PORT_CHECK_INPUTS * n_b, "port_check_f64": PORT_CHECK_INPUTS * n_b,
            "search_screen": int(CANDIDATES_PLANNED[int(d)]), "search_f64": F64_ALLOWANCE,
            "rule4_reevaluation": LIST_LIMIT * n_b, "r43_passes": 2 * LIST_LIMIT * n_b,
            "nvidia_rows": LIST_LIMIT * n_b * n_p * NVIDIA_PASSES_PER_ROW}


def planned_part_b():
    """The planned passes of part B: the plan's total minus part A's reserved 1,566."""
    return PLANNED_TOTAL - PART_A_RESERVED


def use_key(use, d):
    if use not in USES:
        raise KeyError("unknown use of the ledger: %r" % (use,))
    return "%s_d%d" % (use, int(d))


def nvidia_rows(hits_per_basis, min_rows=NVIDIA_MIN_ROWS, n_ps=len(PS), per_row=NVIDIA_PASSES_PER_ROW):
    """(bases with hits, rows per basis, passes reserved): as session3.py counted it -- every basis of the file has
    n_rows = max(256, the largest number of hits of a basis) rows (hits repeated), and the ledger gets
    n_rows x bases x p x 5 BEFORE the dump is launched."""
    bases = [b for b in BASES if int(hits_per_basis.get(b) or 0) > 0]
    if not bases:
        return [], 0, 0
    n_rows = max([int(min_rows)] + [int(hits_per_basis[b]) for b in bases])
    return bases, n_rows, n_rows * len(bases) * int(n_ps) * int(per_row)


def by_use_table(by_use, by_use_in_prior=None):
    """Rows (use, distance, planned, counted in earlier runs of part B, counted in this run, beyond the plan) and the
    totals, for the summary.  A use the plan does not name is listed with planned 0."""
    by_use = dict((str(k), int(v)) for k, v in (by_use or {}).items())
    before = dict((str(k), int(v)) for k, v in (by_use_in_prior or {}).items())
    rows, seen = [], set()
    for d in DISTANCES:
        plan = planned_per_distance(d)
        for use in USES:
            key = use_key(use, d)
            seen.add(key)
            got, old = by_use.get(key, 0), before.get(key, 0)
            rows.append({"use": use, "distance": d, "key": key, "planned": plan[use], "earlier_runs": old,
                         "this_run": got, "beyond_the_plan": max(0, got + old - plan[use])})
    for key in sorted((set(by_use) | set(before)) - seen):
        got, old = by_use.get(key, 0), before.get(key, 0)
        rows.append({"use": key, "distance": None, "key": key, "planned": 0, "earlier_runs": old, "this_run": got,
                     "beyond_the_plan": got + old})
    return {"rows": rows, "planned_part_b": planned_part_b(),
            "counted_this_run": sum(r["this_run"] for r in rows),
            "counted_earlier_runs": sum(r["earlier_runs"] for r in rows),
            "beyond_the_plan": sum(r["beyond_the_plan"] for r in rows)}


# ----------------------------------------------------------------------------
# section 2, family D': the round-robin
# ----------------------------------------------------------------------------

def new_round_robin_stats(n_patterns):
    return {"patterns": int(n_patterns), "placements_looked_at": 0, "placements_given": 0, "duplicates_skipped": 0,
            "not_possible_by_reason": {}, "patterns_exhausted": 0, "rounds_completed": 0,
            "given_per_pattern": [0] * int(n_patterns), "exhausted": [False] * int(n_patterns)}


def round_robin(domains, try_place, is_duplicate, stats=None):
    """PLAN_SESION_5.md section 2, family D'.  domains: one sequence of placements per pattern, the patterns in the
    plan's order and every sequence ALREADY permuted.  try_place(pattern index, placement) -> (candidate, None), or
    (None, reason) when the placement is not valid.  is_duplicate(candidate, pattern index, placement) -> bool.
    Yields (pattern index, placement, candidate): each pattern in turn gives its next placement that is valid and not
    a duplicate; invalid ones (counted by reason) and duplicates (counted) are skipped inside the turn; a pattern with
    none left gives nothing and is skipped from then on.  The generator is lazy: a consumer that stops (budget, time)
    leaves every pattern covered to the same depth, to within one placement."""
    n = len(domains)
    st = stats if stats is not None else new_round_robin_stats(n)
    pos = [0] * n
    alive = list(range(n))
    while alive:
        nxt = []
        for pi in alive:
            dom = domains[pi]
            got = None
            while pos[pi] < len(dom):
                pl = dom[pos[pi]]
                pos[pi] += 1
                st["placements_looked_at"] += 1
                cand, reason = try_place(pi, pl)
                if cand is None:
                    key = str(reason)
                    st["not_possible_by_reason"][key] = st["not_possible_by_reason"].get(key, 0) + 1
                    continue
                if is_duplicate(cand, pi, pl):
                    st["duplicates_skipped"] += 1
                    continue
                got = (pi, pl, cand)
                break
            if got is None:
                st["patterns_exhausted"] += 1                 # none left: skipped from then on
                st["exhausted"][pi] = True
                continue
            nxt.append(pi)
            st["placements_given"] += 1
            st["given_per_pattern"][pi] += 1
            yield got
        alive = nxt
        st["rounds_completed"] += 1


def depth_summary(stats):
    """How deep the round-robin went: the smallest and largest number of placements a pattern gave (over the
    patterns that were not exhausted, and over all)."""
    g = list(stats.get("given_per_pattern") or [])
    ex = list(stats.get("exhausted") or [False] * len(g))
    live = [x for x, e in zip(g, ex) if not e]
    return {"patterns": len(g), "patterns_exhausted": int(sum(1 for e in ex if e)),
            "patterns_that_gave_nothing": int(sum(1 for x in g if x == 0)),
            "given_min": min(g) if g else None, "given_max": max(g) if g else None,
            "given_min_not_exhausted": min(live) if live else None,
            "given_max_not_exhausted": max(live) if live else None}


# ----------------------------------------------------------------------------
# section 3: what is re-evaluated, in which order, and what waits when the allowance ends
# ----------------------------------------------------------------------------

def reevaluation_order(sizes, screen_hit, in_margin, in_sample):
    """PLAN_SESION_5.md section 3: the candidates of ONE batch to re-evaluate in double precision, in the plan's
    priority: screen hits with fewest faults first (ties: the order of the batch, which is evaluation order), then
    the candidates with a screen decision inside the margin (batch order), then the 1 % sample (batch order).  Each
    candidate appears once, under its first cause.  Returns (indices, {index: cause})."""
    n = len(sizes)
    if not (len(screen_hit) == len(in_margin) == len(in_sample) == n):
        raise ValueError("the four lists of a batch must have the same length")
    hits = sorted((i for i in range(n) if screen_hit[i]), key=lambda i: (int(sizes[i]), i))
    marg = [i for i in range(n) if in_margin[i] and not screen_hit[i]]
    samp = [i for i in range(n) if in_sample[i] and not screen_hit[i] and not in_margin[i]]
    cause = {}
    for i in hits:
        cause[i] = CAUSE_SCREEN_HIT
    for i in marg:
        cause[i] = CAUSE_IN_MARGIN
    for i in samp:
        cause[i] = CAUSE_SAMPLE
    return hits + marg + samp, cause


def split_by_allowance(order, left):
    """(re-evaluated now, still waiting): the first `left` of the order are re-evaluated; the others are stored as
    'screened, not re-evaluated' (the allowance of the distance ended inside the batch)."""
    k = max(0, min(len(order), int(left)))
    return list(order[:k]), list(order[k:])


# ----------------------------------------------------------------------------
# section 4: the ONE list and the rotation
# ----------------------------------------------------------------------------

def list_key(h):
    """Inside one basis: fewest faults first, then evaluation order (the record of the search)."""
    return (int(h["n_faults"]), int(h["record"]))


def merged_key(h):
    """Both bases of one distance together, in the order of the list: fewest faults first, then evaluation order
    (families T', A', D', B'; inside a family basis X then Z; inside a basis the record)."""
    return (int(h["n_faults"]), FAM_ORDER[str(h["family"])], BASES.index(str(h["basis"])), int(h["record"]))


def first_hits(hits, limit=LIST_LIMIT):
    """The first `limit` hits of one basis: fewest faults first, then evaluation order."""
    ids = [int(h["record"]) for h in hits]
    if len(set(ids)) != len(ids):
        raise ValueError("a hit is listed twice in a basis")
    return sorted(hits, key=list_key)[:int(limit)]


def distance_list(hits_by_basis, limit=LIST_LIMIT):
    """(the list of one distance, {basis: hits beyond the list}): per basis the first `limit` hits, then both bases
    together in the order of the list."""
    out, beyond = [], {}
    for b in BASES:
        hb = list(hits_by_basis.get(b) or [])
        for h in hb:
            if str(h["basis"]) != b:
                raise ValueError("a hit of basis %s is listed under basis %s" % (h["basis"], b))
        take = first_hits(hb, limit)
        out.extend(take)
        beyond[b] = len(hb) - len(take)
    out.sort(key=merged_key)
    return out, beyond


def hit_id(d, h):
    return "d%d:%s:%d" % (int(d), h["basis"], int(h["record"]))


def rotation_schedule(lists, order=ROTATION_ORDER, chunk=ROTATION_CHUNK):
    """PLAN_SESION_5.md section 4: R4.3 and R4.4 go through the list by distance 21, 17, 13 in rotation, 25 hits at a
    time (both bases together, in the order of the list); a distance with fewer left gives what it has and is then
    skipped (so an empty distance is skipped from the start).  lists: {distance: [hits in the order of the list]}.
    Returns [(distance, hit)] in the order in which the certificates are made."""
    if int(chunk) < 1:
        raise ValueError("the rotation takes at least one hit at a time")
    pos = dict((int(d), 0) for d in order)
    live = [int(d) for d in order if len(lists.get(d) or lists.get(int(d)) or []) > 0]
    out = []
    while live:
        nxt = []
        for d in live:
            lst = lists.get(d) or lists.get(int(d)) or []
            take = lst[pos[d]:pos[d] + int(chunk)]
            out.extend((d, h) for h in take)
            pos[d] += len(take)
            if pos[d] < len(lst):
                nxt.append(d)
        live = nxt
    return out


# ----------------------------------------------------------------------------
# A2 (plan section 1, computed inside R4.4 for part B): the three-way verdict
# ----------------------------------------------------------------------------

def three_way(w, half, delta):
    """'below' if W < W_min/2 - delta, 'above' if W > W_min/2 + delta, otherwise 'equal within delta'."""
    w, half, delta = float(w), float(half), float(delta)
    if w != w or half != half or delta != delta:
        raise ValueError("three_way: a value is not a number (%r, %r, %r)" % (w, half, delta))
    if w < half - delta:
        return VERDICT_BELOW
    if w > half + delta:
        return VERDICT_ABOVE
    return VERDICT_EQUAL


# ----------------------------------------------------------------------------
# section 5: the readings fixed in advance, evaluated mechanically
# ----------------------------------------------------------------------------

def _n(v):
    return int(v or 0)


def readings(per_distance):
    """Which sentences of PLAN_SESION_5.md section 5 apply.  per_distance: {d': {
        'searched' (the search of d' stored candidates), 'search_ended' (every family ended, or the allowance of the
        distance ended: the search of the stated size is what the plan fixes), 'cut' (text or None), 'candidates',
        'hits', 'certified_by_size' {2: n, 3: n, 4: n}, 'certified_p_by_size' {size: [p keys]}, 'nvidia_ran'}}.
    Returns {'per_distance': {d': [sentence dicts]}, 'across': [sentence dicts], 'always': [texts]}; every sentence
    dict has 'id', 'applies' and 'text' (the text only says what the plan lets it say)."""
    out = {"per_distance": {}, "across": [], "always": []}
    cert4 = {}
    cert_small = {}
    hits_d, searched_d = {}, {}
    for d in DISTANCES:
        r = dict(per_distance.get(d) or per_distance.get(str(d)) or {})
        cb = dict((int(k), _n(v)) for k, v in (r.get("certified_by_size") or {}).items())
        cp = dict((int(k), list(v or [])) for k, v in (r.get("certified_p_by_size") or {}).items())
        known = r.get("hits_known", True) is not False            # False: the search left no hit file
        searched = bool(r.get("searched")) and known
        hits = _n(r.get("hits"))
        n_cert = sum(cb.values())
        cert4[d] = cb.get(4, 0)
        cert_small[d] = cb.get(2, 0) + cb.get(3, 0)
        hits_d[d], searched_d[d] = hits, searched
        size_text = "a search of %d candidates%s" % (_n(r.get("candidates")),
                                                    "" if r.get("search_ended") and not r.get("cut") else
                                                    " (CUT: %s)" % (r.get("cut") or "the search did not end",))
        S = []
        S.append({"id": "four_faults_keep_sufficing", "applies": cb.get(4, 0) > 0,
                  "text": ("Four faults keep sufficing at d' = %d: %d four-fault set(s) certified (R4.2, R4.3 and R4.4 hold "
                           "at the same p), at p = %s." % (d, cb.get(4, 0), ", ".join(cp.get(4) or []) or "?"))
                  if cb.get(4, 0) > 0 else
                  "No four-fault set is certified at d' = %d: the sentence 'four faults keep sufficing at d'' is not "
                  "written for it." % (d,)})
        for k in (2, 3):
            S.append({"id": "certified_%d_fault_set" % (k,), "applies": cb.get(k, 0) > 0,
                      "text": ("A %d-fault certified failing set exists at d' = %d: %d set(s), at p = %s."
                               % (k, d, cb.get(k, 0), ", ".join(cp.get(k) or []) or "?")) if cb.get(k, 0) > 0 else
                      "No %d-fault certified failing set was found at d' = %d." % (k, d)})
        S.append({"id": "no_failing_set_found", "applies": searched and hits == 0,
                  "text": ("No failing set of at most four faults was found at d' = %d, in %s; it is not a proof that "
                           "none exists." % (d, size_text)) if (searched and hits == 0) else
                  ("Not applicable at d' = %d: %s." % (d, "the search found %d hit(s)" % (hits,) if searched else
                                                    "the search of this distance stored no candidate"))})
        S.append({"id": "hits_without_a_certificate", "applies": hits > 0 and n_cert == 0,
                  "text": ("The %d hit(s) at d' = %d are failing sets of my double-precision copy; none is certified (a "
                           "step fails or is 'not decided'); no sentence about four faults sufficing at d' = %d is "
                           "written." % (hits, d, d)) if (hits > 0 and n_cert == 0) else
                  "Not applicable at d' = %d." % (d,)})
        S.append({"id": "nvidia_never_ran", "applies": searched and hits == 0,
                  "text": ("At d' = %d NVIDIA's code never ran: 'none found' is a statement about my copy, which was "
                           "checked against NVIDIA's code at d = 9, 11 and 13 only." % (d,))
                  if (searched and hits == 0) else
                  ("Not applicable at d' = %d (%s)." % (d, "NVIDIA's code ran on its hits: %s" % (bool(r.get("nvidia_ran")),)
                                                       if searched else "nothing was searched"))})
        if not searched:
            S.append({"id": "nothing_searched", "applies": True,
                      "text": ("The search at d' = %d left no hit file: its hits are not known; nothing is said about "
                               "d' = %d." % (d, d)) if not known else
                              "The search at d' = %d stored no candidate: nothing is said about d' = %d." % (d, d)})
        out["per_distance"][d] = S
    large = (17, 21)
    with4 = [d for d in large if cert4[d] > 0]
    if len(with4) == len(large):
        text = ("Certified four-fault sets exist at d' = 17 and 21: the smallest failing weight of the Fast pipeline is at "
                "most 4 at every distance tested from 11 to 21, while half the distance grows to 10.5.")
    elif with4:
        text = ("Certified four-fault sets exist at some of the distances only: at d' = %s (not at d' = %s)."
                % (", ".join(str(d) for d in with4), ", ".join(str(d) for d in large if d not in with4)))
    else:
        text = "No certified four-fault set at d' = 17 or 21: the sets found at d <= 13 were not found again at larger " \
               "distance within this budget."
    out["across"].append({"id": "larger_distances", "applies": True, "distances_with_certified_four_fault_sets": with4,
                          "text": text})
    out["across"].append({"id": "d13_this_session", "applies": True,
                          "text": "Information: d' = 13 in this session: %d certified four-fault set(s) (session 3 had "
                                  "certified one at d = 13 from the corner images)." % (cert4[13],)})
    # review round 1, m3: the sentence above follows the plan's literal condition (certified four-fault sets).  It
    # must not be read as "nothing fails there" where a smaller certified set exists, where hits exist that are not
    # certified, or where the distance was never searched: each such case is named
    odd = [d for d in large if cert4[d] == 0 and (cert_small[d] > 0 or hits_d[d] > 0 or not searched_d[d])]
    if odd:
        why = []
        for d in odd:
            if cert_small[d] > 0:
                why.append("at d' = %d a certified set with fewer than four faults exists" % (d,))
            elif hits_d[d] > 0:
                why.append("at d' = %d there are %d hit(s) of my double-precision copy, none certified" % (d, hits_d[d]))
            else:
                why.append("d' = %d was not searched (its search stored no candidate)" % (d,))
        out["across"].append({"id": "literal_condition_caveat", "applies": True, "distances": odd,
                              "text": "TO BE READ BY THE COORDINATOR: the sentence above follows the plan's literal "
                                      "condition (certified four-fault sets) and says no more than that: %s."
                                      % ("; ".join(why),)})
    out["always"] = [
        "Family D' has no control (placements of patterns that do not fail at d = 9): its fractions are descriptive; no "
        "claim that failing patterns transfer in general, and no trend in d' is tested statistically.",
        "One further run, with no new candidate and the same code and order, may decide what was left 'not decided'; no "
        "other rerun after results are seen.",
        "Nothing in session 5 is a statement about logical error rates."]
    return out


# ----------------------------------------------------------------------------
# section 7: the declaration of earlier runs
# ----------------------------------------------------------------------------

def parse_declaration(text, key=DECLARATION_KEY):
    """The number of earlier runs of part B declared in SESSION5B_EARLIER_RUNS.txt: one line
    'earlier_runs_of_session5b: N' (N >= 0); lines starting with '#' and empty lines are ignored.  Anything else is
    refused (ValueError): the run script then does not start."""
    n = None
    for line in str(text).splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if ":" not in s:
            raise ValueError("a line of the declaration is not 'key: value': %r" % (s,))
        k, v = s.split(":", 1)
        if k.strip() != key:
            raise ValueError("unknown key %r in the declaration (expected %r)" % (k.strip(), key))
        if n is not None:
            raise ValueError("the declaration says %r twice" % (key,))
        v = v.strip()
        if not v.isdigit():
            raise ValueError("%s must be a whole number >= 0, got %r" % (key, v))
        n = int(v)
    if n is None:
        raise ValueError("the declaration holds no line %r" % (key,))
    return n


def self_consistency():
    """The arithmetic of the plan's tables (raises AssertionError): called by the self-checks and by check-inputs."""
    assert PRIOR_B == 132857 and S3_FAST_TOTAL == 131291 and PART_A_RESERVED == 1566
    assert sum(v for _t, v in PLANNED_USE) == PLANNED_TOTAL == 363566
    assert PLANNED_USE[0][1] + PLANNED_USE[1][1] == PART_A_RESERVED
    assert NOT_PLANNED == 5143 and S3_FAST_TOTAL + PLANNED_TOTAL + NOT_PLANNED == RULE3_CAP
    assert PORT_CHECK_INPUTS == 300
    tot = dict((u, 0) for u in USES)
    for d in DISTANCES:
        b = budgets_for(d)
        assert budget_total(b) == CANDIDATES_PLANNED[d], (d, budget_total(b))
        assert sum(T_COUNTS.values()) + sum(BUDGETS_BOTH[d].values()) == CANDIDATES_PLANNED[d]
        for u, v in planned_per_distance(d).items():
            tot[u] += v
    assert tot["port_check_screen"] + tot["port_check_f64"] == 3600
    assert tot["search_screen"] == 290000 and tot["search_f64"] == 45000
    assert tot["rule4_reevaluation"] == 1800 and tot["r43_passes"] == 3600 and tot["nvidia_rows"] == 18000
    assert sum(tot.values()) == planned_part_b() == 362000
    assert PRIOR_B + planned_part_b() + NOT_PLANNED == RULE3_CAP
    assert sum(v for _n_, v in STEP_LIMITS_MIN) == 480
    assert [v for _n_, v in STEP_LIMITS_MIN] == [15, 45, 40, 80, 130, 50, 90, 20, 10]
    assert seed_of(13, "A", "X") == 20262421 and seed_of(21, "PORT_CHECK", "Z") == 20263272
    return True
