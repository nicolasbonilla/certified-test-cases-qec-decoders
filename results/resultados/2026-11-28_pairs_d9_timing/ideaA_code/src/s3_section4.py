#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s3_section4.py -- PLAN_SESION_3.md section 4 (rule 5, second condition), d = 9, T = 9, both bases, with its
precision of 2026-11-19 (section 6): "at each grid value p a set counts on either side only if it is evaluated
and certified at that p: the matchers and R4.4 are built at that p (R4.3 does not depend on p)".

Step 07, run_section4 ("session3.py section4"): the fault sets and the grid universe, in this order
(round 3 of the review: the PyMatching side first; R4.3 ends gracefully at the step's own time limit; the grid
universe is written before any information-only work).
  (1) PyMatching side: the subsets of size 5 of family A's minimum-weight logical paths of session 2 (both
    bases; *_paths.json, kept_mechanism_paths, checked to be logical operators) and their translations in
    time, each evaluated with PyMatching alone at 0.006 and 0.003 with the analogue of R4.4
    (exact_matching.pm_failure_verdict; information).  Every subset and every distinct possible translation is
    in the grid universe (no network: nothing is counted in a ledger).
  (2) Pipeline side: the demonstrated cases of section 1 (demonstrated at some p) and their translations in
    time: the same faults (transfer.py, d' = d) shifted by every whole number of rounds dr != 0 that keeps
    all faults inside rounds 1..T-1 (a fault at round r goes to round r + dr, same position of the
    instruction inside the round, same qubits; "not possible" when the instruction or the gate differs or
    no mechanism contains the shifted fault, counted).  Each distinct translation (not equal to a case or
    to an earlier translation) is evaluated in my copy (its p-independent events s, s', obs and pre_L are
    kept); a hit at 0.006 or 0.003 gets R4.4 at both p (information).
  (3) Round 3 (R1-R1r2-M2, R2-R2r2-M4): every distinct translation that is NOT a hit at 0.006 or 0.003 is decoded
    in my copy at each of the 61 grid values (PyMatching alone on s and the pipeline, pre_L XOR PyMatching(s'),
    with the matcher of the circuit at that value; no network pass): so the pipeline side, like the PyMatching
    side, is not pre-filtered by the two p of section 1.  A translation that is a hit at none of the 63 values
    cannot count at any grid value (step 08 counts a set only where my copy's decoding fails there) and is left
    out, counted.
  (4) R4.3 (the rigorous certificate, s3_common.r43; with the fallback of R4.3, within the budget shared by the
    session, translations last) for every translation that is a hit at 0.006, 0.003 or some grid value, in a
    fixed order: first the hits at 0.006 or 0.003 (basis X, then Z; the cases in session 2's order, the shifts
    increasing), then the translations that are a hit only at grid values (same order).  No certificate is
    started when less than S4_R43_RESERVE_MIN minutes are left of the step's own time limit, and a time limit
    reached inside a certificate is caught: the translations not reached are left out of the grid universe,
    counted, and the step goes on (r43_cut_by_step_limit).  A signal still ends the step (exit code 6).
  (5) The GRID UNIVERSE (what step 08 evaluates at every grid value) is written into section4_results.json
    (complete): on the pipeline side every case (R4.3 holds: it is demonstrated) and every translation that is a
    hit somewhere and whose R4.3 holds, with their p-independent events; on the PyMatching side every subset and
    every distinct possible translation.
  (6) INFORMATION only (they do not decide rule 5(b)), only if time is left: F_pipe, F_PM on the 61-point grid
    with the sets certified at 0.006 or 0.003 (and at both), F_pipe by family and family A alone against F_PM
    (round 2, R1-m2).

Step 08, run_section4_grid ("session3.py section4-grid"): rule 5(b).
  At each of the 61 grid values, HIGHEST FIRST (p_60 = 1e-2 down to p_0 = 1e-5), for each basis: the circuit at
    that p, its matcher and exact-matching oracle (exact_matching, as it is; its rebuild of the graph from the
    decomposed model must equal the matcher's), the mechanism probabilities of its detector error model mapped to
    the reference index (rate_sums.py: stim, approximate_disjoint_errors=True, mechanisms independent); every
    set of the universe evaluated there: the matcher's own decoding at that p and R4.4 (pipeline side) or its
    analogue (PyMatching side) with the exact class weights at that p.  Round 3 (R2-R2r2-M3, R1-R1r2-m1): a set
    COUNTS at p only if both hold -- on the pipeline side R4.4 and my copy's decoding at p (PyMatching alone right,
    the pipeline wrong), on the PyMatching side the analogue and PyMatching alone wrong; a certificate that holds
    while the decoding disagrees is a certificate defect and makes the grid value "undecided" (counted, flagged).
    F_pipe(p), F_PM(p) = the sums over the sets counted at that p (both bases).  Each grid value is written to
    the checkpoint as soon as both bases are done; a value with an error, or not reached within the step's own
    time limit, is "undecided" and counted (errors by kind).  p* and rule 5(b) come from the decided values only
    (rate_sums.rule5b_each_grid_value: p* "at least" when a value above it is undecided or has no comparison;
    the guard: a value where both sums are zero is not counted as F_pipe >= F_PM).  The marks of every set at
    every value are kept in section4_results.json (round 3, R2-R2r2-m2).
  Then, as information: PyMatching alone's logical error rate sampled with one million shots per p (0.006,
    0.004, 0.003) and basis in my copy (my circuit, my matcher), and its fit to a p^5 law.
The Fast ledger of rule 3 counts every forward pass (my f64 pass, R4.3's two interval passes; a translation that
gets R4.3 is passed twice in my copy, once to find its hits and once for the certificate).  PyMatching alone and
the grid values evaluate no network: nothing is counted for them.
"""
from __future__ import annotations

import collections
import itertools
import os
import time

import numpy as np

import circuit
import exact_matching as em
import pipeline
import rate_sums as rs
import s3_common as C
import transfer as tr
from _util import log, read_json, write_json

SECTION1_FILE = "section1_results.json"
SECTION4_FILE = "section4_results.json"
GRID_CHECKPOINT = "section4_grid_checkpoint.json"
CHUNK = 200
CHUNK_R43 = 50                       # round 3: my copy is run again on the R4.3 candidates in chunks of this size
FAMILIES = ("A", "B", "C")
GRID_ORDER = tuple(range(rs.GRID_POINTS - 1, -1, -1))          # highest first (precision of 2026-11-19)
R44_SUMMARY = ("holds", "decided", "reason", "W_s_right", "W_s_wrong", "W_sp_right", "W_sp_wrong", "delta_s", "delta_sp")
R44_GRID = ("obs", "pre_L", "events_s", "events_sp")         # what the evaluation at another p needs (p-independent)
CURVES_STOP_MIN_LEFT = 3.0           # the information curves stop before a further grid value with less than this
MARKS_NOTE = ("marks per set, in the order of universe_keys (sorted by key, as _universe builds it): 1 = counted at "
              "this grid value (R4.4 or its analogue holds AND the matcher's decoding at this p agrees), 0 = R4.4 / "
              "the analogue does not hold, - = not decided, ! = R4.4 / the analogue holds but the decoding at this "
              "p disagrees (a certificate defect: the grid value is undecided)")
_ROW_KEYS = ("n_pipe", "n_pm", "n_pipe_universe", "n_pm_universe", "log_F_pipe", "log_F_PM", "reasons",
             "certified_but_pymatching_decoding_disagrees", "disagreements_by_side", "n_pipe_hit_at_p_in_my_copy",
             "n_pm_fails_at_p", "discretisation", "dem_check_ok", "seconds", "pipe_marks", "pm_marks")


class GridValueError(Exception):
    """An error at one grid value of step 08 (round 3, R2-R2r2-m7): kind is one of 'mechanisms_differ',
    'detectors_differ', 'oracle_rebuild_differs'; the grid value is then 'undecided' (counted by kind, flagged)."""

    def __init__(self, kind, message):
        Exception.__init__(self, message)
        self.kind = kind


def allowed_shifts(rounds, T):
    """Every dr != 0 with 1 <= r + dr <= T - 1 for every round r of the faults."""
    lo, hi = 1 - min(rounds), (T - 1) - max(rounds)
    return [dr for dr in range(lo, hi + 1) if dr != 0]


def _key(b, members):
    return "%s:%s" % (b, "-".join(str(int(m)) for m in sorted(members)))


def _translations(fr, sources, ck, prefix, T):
    """sources: [(source id, members)].  Images of every allowed shift, stored in ck.items under
    '<prefix>:<source id>:<dr>'; confirmed with Stim's explanation; returns nothing (results in ck)."""
    cand = []
    for sid, members in sources:
        rounds = [fr.representative_fault(m)["round"] for m in members]
        for dr in allowed_shifts(rounds, T):
            key = "%s:%s:%d" % (prefix, sid, dr)
            if key not in ck.items:
                cand.append((key, sid, dr, tr.image_of_set(fr, fr, members, corner_index=0, dround=dr)))
    if cand:
        tr.confirm_with_explanation(fr, [c[3] for c in cand])
        for key, sid, dr, r in cand:
            rr = tr.strip_private(r)
            rr["source"] = sid
            ck.items[key] = rr
        ck.save()


def _distinct(ck, prefix, sources, b, exclude):
    """Distinct possible translations, not in exclude, in a fixed order (the sources in their order, then
    the shifts in increasing order), the same in a fresh run and after a resume.  Also the list of the
    translations that are not possible, with their reasons (round 2, R2-D4)."""
    seen = set(exclude)
    out, counts, not_possible = [], collections.Counter(), []
    order = []
    for sid, _m in sources:
        pre = "%s:%s:" % (prefix, sid)
        for dr in sorted(int(k[len(pre):]) for k in ck.items if k.startswith(pre)):
            order.append((sid, pre + str(dr)))
    for sid, k in order:
        r = ck.items[k]
        counts["translations attempted"] += 1
        if not r.get("possible"):
            counts["not possible: %s" % (tr.reason_class(r.get("reason")),)] += 1
            not_possible.append({"source": sid, "dround": r.get("dround"), "reason": r.get("reason")})
            continue
        sk = _key(b, r["members"])
        if sk in seen:
            counts["possible, equal to a set already counted"] += 1
            continue
        seen.add(sk)
        counts["possible and distinct"] += 1
        out.append((sk, k, tuple(r["members"])))
    return out, counts, not_possible


def _grid_input(r44_by_p):
    """The events of s and s', obs and pre_L of a pipeline set from any of its R4.4 records (they do not depend
    on p; exact_matching lists the events also when R4.4 is not decided); None when there is none."""
    for q in sorted(r44_by_p or {}):
        v = r44_by_p.get(q) or {}
        if v.get("events_s") is not None and v.get("events_sp") is not None and v.get("obs") is not None:
            return {"events_s": [int(e) for e in v["events_s"]], "events_sp": [int(e) for e in v["events_sp"]],
                    "obs": int(v["obs"]), "pre_L": int(v["pre_L"])}
    return None


def _events_of(ev, j):
    """Round 3: the p-independent events of row j of a my_copy result (s, s', obs, pre_L), as the grid step
    needs them."""
    return {"events_s": [int(e) for e in np.flatnonzero(ev["dets"][j])],
            "events_sp": [int(e) for e in np.flatnonzero(ev["residual"][j])],
            "obs": int(ev["obs"][j]), "pre_L": int(ev["pre_L"][j])}


def _plan_hit(item):
    """A hit at 0.006 or 0.003 in my copy."""
    return any(bool(((item.get("per_p") or {}).get(C.pk(p)) or {}).get("hit")) for p in C.PLAN_PS)


def _dense(events, nd):
    a = np.zeros(nd, dtype=np.uint8)
    if events:
        a[np.asarray(events, dtype=np.int64)] = 1
    return a


def grid_hits(b, inputs, grid_ks, clock, d=C.PLAN_D):
    """Round 3 (R1-R1r2-M2, R2-R2r2-M4): my copy's outcome at the grid values grid_ks for sets of basis b given by
    their p-independent events (dicts with events_s, events_sp, obs, pre_L): a HIT at p_k = PyMatching alone right
    on s and the pipeline (pre_L XOR PyMatching(s')) wrong, with the matcher of the circuit at p_k, built exactly as
    the runner builds it (pipeline.build_matcher; the same matcher as step 08's oracle).  No network pass.
    Returns a list: for each set, the grid indices (of grid_ks) at which it is a hit."""
    grid = rs.grid()
    hits = [[] for _ in inputs]
    if not inputs:
        return hits
    obs = np.array([int(it["obs"]) for it in inputs], dtype=np.uint8)
    pre = np.array([int(it["pre_L"]) for it in inputs], dtype=np.uint8)
    S = SP = None
    for k in grid_ks:
        clock.check()
        circ = circuit.build_circuit(d, d, b, p=grid[int(k)])
        if S is None:
            nd = circ.num_detectors
            S = np.stack([_dense(it["events_s"], nd) for it in inputs])
            SP = np.stack([_dense(it["events_sp"], nd) for it in inputs])
        matcher = pipeline.build_matcher(circ)[0]
        base = pipeline.pm_decode(matcher, S)
        fin = (pre ^ pipeline.pm_decode(matcher, SP)).astype(np.uint8)
        for i in np.flatnonzero((fin != obs) & (base == obs)):
            hits[int(i)].append(int(k))
    return hits


# ----------------------------------------------------------------------------
# step 07: the fault sets, the grid universe, and the curves given as information
# ----------------------------------------------------------------------------

def _pymatching_side(b, codes, inputs, ck, res, pm_sets, T, sig):
    """Step 07 (1): the PyMatching side of basis b (no network; at 0.006 and 0.003 as information)."""
    sig.check()
    fr = codes.frame(C.PLAN_D, b)
    st = fr.st
    paths = inputs["paths"][b]["kept_mechanism_paths"]
    for path in paths:
        dd, oo = circuit.symptom_xor(st.ref, path)
        if dd.any() or int(oo[0]) != 1:
            raise C.InputError("basis %s: family A's path %r is not a logical operator of my circuit" % (b, path))
    subsets = sorted(set(tuple(sorted(s)) for path in paths for s in itertools.combinations(path, C.PM_SUBSET_SIZE)))
    psrc = [("%s_S%d" % (b, i), list(s)) for i, s in enumerate(subsets)]
    _translations(fr, psrc, ck, "pt", T)
    pdist, pcounts, pnot = _distinct(ck, "pt", psrc, b, set(_key(b, s) for s in subsets))
    res["pymatching"][b] = {"paths": len(paths), "subsets_of_size_5": len(subsets), "translation_counts": dict(pcounts),
                            "translations_not_possible": pnot}
    all_pm = [(_key(b, s), "subset", list(s), None) for s in subsets] + \
             [(sk, "translation", list(m), ck.items[k]) for sk, k, m in pdist]
    pa = C.pm_alone(st, [tuple(m) for _sk, _kind, m, _r in all_pm])
    for j, (sk, kind, m, r) in enumerate(all_pm):
        if j % CHUNK == 0:
            sig.check()
        cert = []
        per = {}
        for p in C.PLAN_PS:
            q = C.pk(p)
            fails = bool(pa["per_p"][q]["fails"][j])
            per[q] = {"pymatching_alone_fails": fails}
            if fails:
                v = C.pm_r44(codes.oracle(C.PLAN_D, b, p), pa["dets"][j], int(pa["obs"][j]))
                per[q]["r44_analogue"] = v
                if v.get("holds") is True:
                    cert.append(q)
        pm_sets[sk] = {"key": sk, "basis": b, "members": m, "kind": kind, "per_p": per, "certified_at": cert,
                       "source": None if r is None else r.get("source"), "dround": None if r is None else r.get("dround"),
                       "in_grid_universe": True, "grid_universe_reason": "every set of the PyMatching side",
                       "grid_input": {"events_s": [int(e) for e in np.flatnonzero(pa["dets"][j])],
                                      "obs": int(pa["obs"][j])}}
    codes.clear_caches()


def _certify_translations(groups, ck, codes, net, model_key, led, shared, clock, sig, d=C.PLAN_D):
    """Step 07 (4): R4.3 of the translations of groups [(basis, kind, [set keys])] in that order (my copy is run
    again on each chunk: the certificate needs its logits).  Returns (cut, budget_spent): cut is the reason when
    the step's own time limit ended R4.3 (None otherwise); budget_spent is True when the budget shared by the
    session (fallback only) was spent before a chunk.  model_key: the name registered with certify_interval;
    d: the distance (T = d; 9 in the session, smaller in the self-checks)."""
    cut, budget_spent = None, False
    for b, kind, keys in groups:
        pending = [sk for sk in keys if "r43" not in ck.items["tpe:" + sk]]
        if not pending:
            continue
        st = codes.state(d, b)
        for i in range(0, len(pending), CHUNK_R43):
            if clock.remaining_min() < C.S4_R43_RESERVE_MIN:
                cut = ("less than %g min were left of the step's time limit (%g min)" % (C.S4_R43_RESERVE_MIN, clock.limit))
                return cut, budget_spent
            if shared is not None and shared.exhausted():
                return cut, True
            part = pending[i:i + CHUNK_R43]
            ev = C.my_copy(net, st, [tuple(ck.items["tpe:" + sk]["members"]) for sk in part], led, sig)
            for j, sk in enumerate(part):
                item = ck.items["tpe:" + sk]
                if clock.remaining_min() < C.S4_R43_RESERVE_MIN:
                    cut = ("less than %g min were left of the step's time limit (%g min)"
                           % (C.S4_R43_RESERVE_MIN, clock.limit))
                    ck.save()
                    return cut, budget_spent
                if _events_of(ev, j) != item["grid_input"]:
                    item["r43"] = {"holds": None, C.R43_INFO_KEY: None,
                                   "reason": "not decided: the second pass of my copy gave other events (not expected)"}
                    continue
                try:
                    r = C.r43(model_key, st, ev, j, led, budget=shared, category="translations", clock=clock)
                except C.Stop as exc:
                    if exc.kind != "time":
                        raise
                    cut = "the step's time limit was reached inside R4.3 (%s)" % (exc.reason,)
                    ck.save()
                    return cut, budget_spent
                r["r43_group"] = kind
                item["r43"] = r
                ck.maybe_save()
            ck.save()
    return cut, budget_spent


def _information_curves(codes, pipe_sets, pm_sets, sig):
    """Step 07 (6), information only: the sets certified at 0.006 / 0.003 counted at every grid value.  Returns
    (curves, grid_problems); stops before a further grid value when less than CURVES_STOP_MIN_LEFT minutes are
    left (the curves are then marked incomplete)."""
    grid = rs.grid()
    logs = {"pipe": {"some": [], "both": []}, "pm": {"some": [], "both": []}}
    fam_logs = dict((f, []) for f in FAMILIES)
    per_basis = dict((b, {"pipe": [], "pm": []}) for b in C.BASES)
    grid_problems = []
    for k, p in enumerate(grid):
        if sig.remaining_min() < CURVES_STOP_MIN_LEFT:
            return ({"incomplete": "stopped after %d of %d grid values: less than %g min were left of step 07's time "
                                   "limit (information only)" % (k, len(grid), CURVES_STOP_MIN_LEFT)}, grid_problems)
        sig.check()
        acc = {"pipe": {"some": [], "both": []}, "pm": {"some": [], "both": []}}
        acc_fam = collections.defaultdict(list)          # information only (R1-m2)
        for b in C.BASES:
            lp_l1m = _mechanism_logs_at(codes, b, p)
            if lp_l1m is None:
                grid_problems.append("p=%r basis %s: the mechanisms differ from the reference model" % (p, b))
                continue
            lp, l1m, L_all = lp_l1m
            bb = {"pipe": [], "pm": []}
            for side, sets in (("pipe", pipe_sets), ("pm", pm_sets)):
                for sk, s in sets.items():
                    if s["basis"] != b or not s["certified_at"]:
                        continue
                    v = rs.log_prob_of_set(lp, l1m, L_all, s["members"])
                    acc[side]["some"].append(v)
                    bb[side].append(v)
                    if len(s["certified_at"]) == len(C.PLAN_PS):
                        acc[side]["both"].append(v)
                    if side == "pipe":
                        acc_fam[s.get("family")].append(v)
            per_basis[b]["pipe"].append(rs.logsumexp(bb["pipe"]))
            per_basis[b]["pm"].append(rs.logsumexp(bb["pm"]))
        for side in ("pipe", "pm"):
            for kind in ("some", "both"):
                logs[side][kind].append(rs.logsumexp(acc[side][kind]))
        for f in FAMILIES:
            fam_logs[f].append(rs.logsumexp(acc_fam[f]))
    n_pipe = sum(1 for s in pipe_sets.values() if s["certified_at"])
    n_pm = sum(1 for s in pm_sets.values() if s["certified_at"])
    n_pipe_both = sum(1 for s in pipe_sets.values() if len(s["certified_at"]) == len(C.PLAN_PS))
    n_pm_both = sum(1 for s in pm_sets.values() if len(s["certified_at"]) == len(C.PLAN_PS))
    n_fam = dict((f, sum(1 for s in pipe_sets.values() if s["certified_at"] and s.get("family") == f)) for f in FAMILIES)
    n_fam_unknown = sum(1 for s in pipe_sets.values() if s["certified_at"] and s.get("family") not in FAMILIES)
    if grid_problems:
        none = {"holds": None, "reason": "the mechanism probabilities could not be computed at every grid value: "
                                         + "; ".join(grid_problems[:5]), "note": rs.INFO_CURVES_NOTE}
        info_some, info_both, info_fam_a = dict(none), dict(none), dict(none)
    else:
        info_some = rs.rule5b(grid, logs["pipe"]["some"], logs["pm"]["some"], n_pipe, n_pm)
        info_both = rs.rule5b(grid, logs["pipe"]["both"], logs["pm"]["both"], n_pipe_both, n_pm_both)
        info_fam_a = rs.rule5b(grid, fam_logs["A"], logs["pm"]["some"], n_fam["A"], n_pm)
    k20 = rs.RULE5B_THRESHOLD_INDEX
    curves = {"information_sets_certified_at_some_p": {
                  "log_F_pipe": logs["pipe"]["some"], "log_F_PM": logs["pm"]["some"],
                  "per_basis_log_F": per_basis, "rule5b": info_some, "note": rs.INFO_CURVES_NOTE},
              "information_sets_certified_at_both_p": {"log_F_pipe": logs["pipe"]["both"],
                                                       "log_F_PM": logs["pm"]["both"], "rule5b": info_both,
                                                       "note": rs.INFO_CURVES_NOTE},
              "information_pipeline_by_family": {
                  "log_F_pipe": fam_logs, "n_sets": n_fam, "n_sets_without_a_family": n_fam_unknown,
                  "at_p_1e-4": dict((f, {"log_F_pipe": fam_logs[f][k20] if len(fam_logs[f]) > k20 else None,
                                         "n_sets": n_fam[f]}) for f in FAMILIES),
                  "family_A_only_against_F_PM": info_fam_a,
                  "note": "the pipeline side holds the demonstrated cases of families A, B and C and their "
                          "translations; the PyMatching side only the 5-subsets of family A's minimum-weight "
                          "path(s) and their translations (plan section 4); family A alone is the "
                          "like-for-like comparison (information, round 2, R1-m2)"}}
    return curves, grid_problems


def run_section4(args):
    clock = C.Clock(args.time_limit_min)
    sig = clock.signal_only()
    s1 = read_json(os.path.join(args.out, SECTION1_FILE))
    if not s1.get("complete"):
        raise C.InputError("section 1 is not complete: section 4 needs its demonstrated cases")
    inputs = C.load_session2(args.s1_dir, args.s2_dir)
    net = C.load_model(args.fast, "fast", C.FAST_SHA256)
    led = C.ledger(args.out, "fast", args.s3_prior_dir)
    codes = C.Codes()
    T = C.PLAN_D
    backend = C.r43_backend()
    shared = C.R43SharedBudget(args.out, C.R43_BUDGET_MIN) if (backend is not None and backend.fallback) else None
    originals = [h for h in s1["hits"] if h["demonstrated_at_some_p"]]
    family_of = dict((h["id"], h.get("family")) for h in s1["hits"])
    fp = C.fingerprint(step="section4", code=C.code_fp(), weights=net.sha256, inputs=inputs["input_sha256"],
                       originals=[h["id"] for h in originals])
    ck = C.Checkpoint(os.path.join(args.out, "section4_checkpoint.json"), fp, restart=args.restart)
    res = {"step": "section4", "plan": "PLAN_SESION_3.md section 4", "complete": False, "code_fingerprint": C.code_fp(),
           "grid": rs.grid(), "pipeline": {}, "pymatching": {}, "curves": {}, "grid_problems": [],
           "r43_backend": C.r43_backend_info(), "r43_cut_by_step_limit": None,
           "grid_check_cut_by_step_limit": None,
           "rule5b": {"holds": None, "reason": "decided by step 08 (session3.py section4-grid), which has not run",
                      "note": rs.SUMS_NOTE},
           "sums_note": rs.SUMS_NOTE, "ledger_prior": C.prior_evaluations("fast", args.s3_prior_dir)[1]}
    pipe_sets, pm_sets = {}, {}          # set key -> {"key", "basis", "members", "certified_at": [p keys], ...}
    written = False
    path = os.path.join(args.out, SECTION4_FILE)
    try:
        # ---- (1) the PyMatching side of both bases, first (round 3, R1-R1r2-M1 / R2-R2r2-M1) ----
        for b in C.BASES:
            _pymatching_side(b, codes, inputs, ck, res, pm_sets, T, sig)
        ck.save()
        # ---- (2) the pipeline side: cases, translations, my copy on every distinct translation ----
        dist_by_b = {}
        for b in C.BASES:
            sig.check()
            fr = codes.frame(C.PLAN_D, b)
            st = fr.st
            ob = [h for h in originals if h["basis"] == b]
            for h in ob:
                gi = _grid_input(h.get("r44") or {})
                sk = _key(b, h["members"])
                pipe_sets[sk] = {"key": sk, "basis": b, "members": list(h["members"]), "kind": "case", "source": h["id"],
                                 "family": h.get("family"), "certified_at": list(h["demonstrated_at"]),
                                 "r43_holds": (h.get("r43") or {}).get("holds"),
                                 "in_grid_universe": gi is not None,
                                 "grid_universe_reason": "a demonstrated case" if gi is not None else
                                 "no stored events (not expected)", "grid_input": gi}
            sources = [(h["id"], h["members"]) for h in ob]
            _translations(fr, sources, ck, "tp", T)
            distinct, counts, not_possible = _distinct(ck, "tp", sources, b, set(_key(b, h["members"]) for h in ob))
            dist_by_b[b] = distinct
            res["pipeline"][b] = {"cases": len(ob), "translation_counts": dict(counts),
                                  "translations_not_possible": not_possible}
            todo = [(sk, k, m) for sk, k, m in distinct if "tpe:" + sk not in ck.items]
            for i in range(0, len(todo), CHUNK):
                part = todo[i:i + CHUNK]
                ev = C.my_copy(net, st, [m for _sk, _k, m in part], led, sig)
                for j, (sk, k, m) in enumerate(part):
                    sig.check()
                    item = {"members": list(m), "translation_of": ck.items[k]["source"], "dround": ck.items[k]["dround"],
                            "per_p": {}, "grid_input": _events_of(ev, j)}
                    for p in C.PLAN_PS:
                        item["per_p"][C.pk(p)] = {"hit": bool(ev["per_p"][C.pk(p)]["hit"][j])}
                    if _plan_hit(item):
                        for p in C.PLAN_PS:
                            v = C.r44(codes.oracle(C.PLAN_D, b, p), ev, j)
                            item["per_p"][C.pk(p)]["r44"] = dict((a, v.get(a)) for a in R44_SUMMARY + R44_GRID)
                    ck.items["tpe:" + sk] = item
                    ck.maybe_save()
                ck.save()
            codes.clear_caches()
        # ---- (3) round 3 (R1-R1r2-M2): the translations not a hit at 0.006 or 0.003, decoded at each grid value ----
        grid_cut = None
        for b in C.BASES:
            need = [sk for sk, _k, _m in dist_by_b[b] if not _plan_hit(ck.items["tpe:" + sk])]
            gkey = "tpg:" + b
            g = ck.items.get(gkey)
            if not g or g.get("keys") != need:
                g = {"keys": need, "checked": [], "hits": {}}
            ins = [ck.items["tpe:" + sk]["grid_input"] for sk in need]
            for k in GRID_ORDER:
                if k in g["checked"]:
                    continue
                if need and clock.remaining_min() < C.S4_GRID_CHECK_MIN_LEFT:
                    grid_cut = ("basis %s: stopped before grid index %d, less than %g min were left of the step's time "
                                "limit (%g min)" % (b, k, C.S4_GRID_CHECK_MIN_LEFT, clock.limit))
                    break
                if need:
                    for i, hk in enumerate(grid_hits(b, ins, [k], sig)):
                        if hk:
                            g["hits"].setdefault(need[i], []).extend(hk)
                g["checked"].append(int(k))
                ck.items[gkey] = g
                ck.maybe_save()
            ck.items[gkey] = g
            ck.save()
            if grid_cut:
                break
        res["grid_check_cut_by_step_limit"] = grid_cut
        # ---- (4) R4.3 of the translations that are a hit somewhere, in the fixed order; graceful cut ----
        groups = []
        for b in C.BASES:
            groups.append((b, "a hit at 0.006 or 0.003",
                           [sk for sk, _k, _m in dist_by_b[b] if _plan_hit(ck.items["tpe:" + sk])]))
        for b in C.BASES:
            gh = (ck.items.get("tpg:" + b) or {}).get("hits") or {}
            groups.append((b, "a hit only at grid values",
                           [sk for sk, _k, _m in dist_by_b[b] if not _plan_hit(ck.items["tpe:" + sk]) and gh.get(sk)]))
        cut, budget_spent = _certify_translations(groups, ck, codes, net, "fast", led, shared, clock, sig)
        ck.save()
        res["r43_cut_by_step_limit"] = cut
        res["r43_budget_spent_before_every_translation_was_reached"] = bool(budget_spent)
        if cut:
            log("section 4 (step 07): R4.3 ended by the step's time limit: %s; the translations not reached are left "
                "out of the grid universe and counted" % (cut,))
        # ---- (5) the sets of the pipeline side and the grid universe, written before any information-only work ----
        n_cut = n_no_r43 = 0
        for b in C.BASES:
            g = ck.items.get("tpg:" + b) or {}
            gh = g.get("hits") or {}
            all_checked = len(set(g.get("checked") or [])) == rs.GRID_POINTS
            n_plan = n_grid_only = n_grid_entered = 0
            for sk, k, m in dist_by_b[b]:
                item = ck.items["tpe:" + sk]
                plan_hit = _plan_hit(item)
                ghits = sorted(set(int(x) for x in (gh.get(sk) or [])))
                candidate = plan_hit or bool(ghits)
                n_plan += int(plan_hit)
                n_grid_only += int(bool(ghits) and not plan_hit)
                r43i = item.get("r43")
                r43_ok = (r43i or {}).get("holds") is True
                cert = []
                for p in C.PLAN_PS:
                    q = C.pk(p)
                    e = item["per_p"][q]
                    if e["hit"] and r43_ok and (e.get("r44") or {}).get("holds") is True:
                        cert.append(q)
                if not candidate:
                    why = ("not in the grid universe: not a hit at 0.006, 0.003 or any grid value in my copy (it cannot "
                           "count at any grid value)" if all_checked else
                           "not in the grid universe: not a hit at 0.006 or 0.003, and not every grid value was checked "
                           "(step 07's time limit)")
                elif r43i is None:
                    n_no_r43 += 1
                    if cut:
                        n_cut += 1
                        why = "not in the grid universe: R4.3 not reached (step 07's time limit)"
                    elif budget_spent or (shared is not None and shared.exhausted()):
                        why = ("not in the grid universe: R4.3 not reached (R4.3's budget, shared by the session with "
                               "the fallback, is spent)")
                    else:
                        why = "not in the grid universe: R4.3 not computed (not expected)"
                elif r43i.get("holds") is None:
                    why = "not in the grid universe: R4.3 not decided (%s)" % (str(r43i.get("reason"))[:160],)
                elif not r43_ok:
                    why = "not in the grid universe: R4.3 does not hold"
                elif plan_hit:
                    why = "R4.3 holds; a hit at 0.006 or 0.003"
                else:
                    why = "R4.3 holds; a hit only at grid values (round 3)"
                in_u = bool(candidate and r43_ok)
                if in_u and not plan_hit:
                    n_grid_entered += 1
                # round 2 (R2-D4): what certifies (or not) each translation, also in section4_results.json
                pipe_sets[sk] = {"key": sk, "basis": b, "members": list(m), "kind": "translation",
                                 "source": item["translation_of"], "family": family_of.get(item["translation_of"]),
                                 "dround": item["dround"], "certified_at": cert,
                                 "r43": None if r43i is None else dict(
                                     (a, r43i.get(a)) for a in ("holds", "reason", "min_margin_over_radius", "max_radius",
                                                                "r43_backend", C.R43_INFO_KEY, "r43_group")),
                                 "r43_holds": None if r43i is None else r43i.get("holds"),
                                 "per_p": dict((q, {"hit": e["hit"],
                                                    "r44": None if e.get("r44") is None else
                                                    dict((a, e["r44"].get(a)) for a in R44_SUMMARY)})
                                               for q, e in item["per_p"].items()),
                                 "grid_hit_indices": ghits,
                                 "in_grid_universe": in_u, "grid_universe_reason": why,
                                 "grid_input": item["grid_input"] if in_u else None}
            res["pipeline"][b].update({
                "grid_values_checked_for_the_others": len(set(g.get("checked") or [])),
                "r43_candidates_hit_at_0.006_or_0.003": n_plan,
                "r43_candidates_hit_only_at_grid_values": n_grid_only,
                "entered_the_grid_universe_through_grid_values_only": n_grid_entered})
        uni = dict((b, {"pipeline": sum(1 for s in pipe_sets.values() if s["basis"] == b and s["in_grid_universe"]),
                        "pipeline_not_in_it": dict(collections.Counter(
                            s["grid_universe_reason"] for s in pipe_sets.values()
                            if s["basis"] == b and not s["in_grid_universe"])),
                        "pymatching": sum(1 for s in pm_sets.values() if s["basis"] == b and s["in_grid_universe"])})
                   for b in C.BASES)
        res.update({"complete": True, "grid_universe": uni, "translations_cut_by_step_limit": n_cut,
                    "translations_hit_somewhere_without_r43": n_no_r43,
                    "n_pipeline_sets_certified": sum(1 for s in pipe_sets.values() if s["certified_at"]),
                    "n_pymatching_sets_certified": sum(1 for s in pm_sets.values() if s["certified_at"]),
                    "n_pipeline_sets_certified_at_both_p": sum(1 for s in pipe_sets.values()
                                                               if len(s["certified_at"]) == len(C.PLAN_PS)),
                    "n_pymatching_sets_certified_at_both_p": sum(1 for s in pm_sets.values()
                                                                 if len(s["certified_at"]) == len(C.PLAN_PS)),
                    "pipeline_sets": sorted(pipe_sets.values(), key=lambda s: (s["basis"], s["kind"], s["members"])),
                    "pymatching_sets": sorted(pm_sets.values(), key=lambda s: (s["basis"], s["kind"], s["members"])),
                    "ledger": C.ledger_text(led), "oracles": codes.oracle_info(),
                    "curves": {"not_computed": "the information curves come after the grid universe is written"}})
        if shared is not None:
            res["r43_shared_budget"] = shared.info()
        write_json(path, res)
        written = True
        log("section 4 (step 07): %d pipeline sets and %d PyMatching sets in the grid universe (%d entered through grid "
            "values only); certified at 0.006 or 0.003: %d and %d (information)"
            % (sum(u["pipeline"] for u in uni.values()), sum(u["pymatching"] for u in uni.values()),
               sum(int(res["pipeline"][b]["entered_the_grid_universe_through_grid_values_only"]) for b in C.BASES),
               res["n_pipeline_sets_certified"], res["n_pymatching_sets_certified"]))
        # ---- (6) information only: the curves with the sets certified at 0.006 / 0.003, if time is left ----
        if clock.remaining_min() >= C.S4_CURVES_MIN_LEFT:
            res["curves"], res["grid_problems"] = _information_curves(codes, pipe_sets, pm_sets, sig)
        else:
            res["curves"] = {"not_computed": "less than %g min were left of step 07's time limit after the grid universe "
                                             "was written (information only)" % (C.S4_CURVES_MIN_LEFT,)}
        res["ledger"] = C.ledger_text(led)
        write_json(path, res)
    except C.Stop as exc:
        ck.save()
        if written:
            # the grid universe is already written (complete): only the information curves are lost
            res["curves"] = {"not_computed": "stopped (%s) after the grid universe was written" % (exc.reason,)}
            res["stopped_after_the_grid_universe"] = exc.reason
            write_json(path, res)
            return C.EXIT_NOT_FINISHED
        res["stop_reason"] = exc.reason
        write_json(path, res)
        return C.EXIT_NOT_FINISHED
    return C.EXIT_OK


def _mechanism_logs_at(codes, b, p, circ=None, d=C.PLAN_D):
    """(log p_j, log1p(-p_j), L_all) of the circuit at p in the reference index of basis b, or None when its
    mechanisms differ from the reference model's.  d: the distance (T = d; 9 in the session, smaller in the
    self-checks)."""
    st = codes.state(d, b)
    c = circ if circ is not None else circuit.build_circuit(d, d, b, p=p)
    mech = circuit.mechanisms_from_dem(circuit.dem_plain(c))
    if set(mech.keys()) != set(st.index_of.keys()):
        return None
    arr = np.zeros(st.n_mech, dtype=np.float64)
    for i in range(mech.n):
        arr[st.index_of[mech.key(i)]] = mech.prob[i]
    return rs.mechanism_logs(arr)


# ----------------------------------------------------------------------------
# step 08: every set evaluated and certified at each grid value; rule 5(b)
# ----------------------------------------------------------------------------

def _universe(s4):
    """Per basis, the grid universe of step 07 in a fixed order (sorted by key)."""
    out = {}
    for b in C.BASES:
        pipe = sorted((s for s in s4.get("pipeline_sets") or [] if s["basis"] == b and s.get("in_grid_universe")),
                      key=lambda s: s["key"])
        pm = sorted((s for s in s4.get("pymatching_sets") or [] if s["basis"] == b and s.get("in_grid_universe")),
                    key=lambda s: s["key"])
        out[b] = {"pipe": [dict(s["grid_input"], key=s["key"], members=s["members"], family=s.get("family"))
                           for s in pipe],
                  "pm": [dict(s["grid_input"], key=s["key"], members=s["members"]) for s in pm]}
    return out


def _evaluate_value(p, k, b, U, codes, clock, d=C.PLAN_D):
    """One grid value, one basis: every set of the universe U evaluated with the matcher of the circuit at p.
    Round 3 (R2-R2r2-M3, R1-R1r2-m1): a set counts only if R4.4 (pipeline side; its analogue on the PyMatching
    side) holds AND the matcher's own decoding at p agrees (pipeline side: PyMatching alone right on s and
    pre_L XOR PyMatching(s') wrong; PyMatching side: PyMatching alone wrong on s); a certificate that holds while
    the decoding disagrees is a defect: the result then carries 'error' (the grid value is undecided).
    d: the distance (T = d; 9 in the session, smaller in the self-checks).  Raises GridValueError when the circuit
    at p does not match the reference model or the oracle refuses it."""
    t0 = time.time()
    st = codes.state(d, b)
    circ = circuit.build_circuit(d, d, b, p=p)
    lpl = _mechanism_logs_at(codes, b, p, circ=circ, d=d)
    if lpl is None:
        raise GridValueError("mechanisms_differ", "the mechanisms of the circuit at p = %r differ from the reference "
                                                  "model" % (p,))
    lp, l1m, L_all = lpl
    try:
        oracle = em.MatchingOracle.from_circuit(circ, name="d%d_%s_grid%d" % (d, b, k))
    except AssertionError as exc:
        raise GridValueError("oracle_rebuild_differs", "the exact-matching oracle refused the circuit at p = %r (its "
                                                       "rebuild of the graph differs from the matcher's): %s"
                             % (p, str(exc)[:800]))
    try:
        nd = oracle.num_detectors
        if nd != st.ndet:
            raise GridValueError("detectors_differ", "the circuit at p = %r has %d detectors, the reference %d"
                                 % (p, nd, st.ndet))
        reasons = collections.Counter()
        marks = {"pipe": [], "pm": []}
        lps = {"pipe": [], "pm": []}
        fam = collections.defaultdict(list)
        disagree = {"pipe": 0, "pm": 0}
        n_hit_mine = n_pm_fail = 0
        # the matcher's own decoding at p of every set (one batch per side)
        if U["pipe"]:
            S = np.stack([_dense(it["events_s"], nd) for it in U["pipe"]])
            SP = np.stack([_dense(it["events_sp"], nd) for it in U["pipe"]])
            base_pipe = pipeline.pm_decode(oracle.matcher, S)
            fin_raw = pipeline.pm_decode(oracle.matcher, SP)
        for i, it in enumerate(U["pipe"]):
            if i % CHUNK == 0:
                clock.check()
            obs, pre_L = int(it["obs"]), int(it["pre_L"])
            dec_hit = int(base_pipe[i]) == obs and (pre_L ^ int(fin_raw[i])) != obs
            n_hit_mine += int(dec_hit)
            v = em.r44_verdict(oracle, S[i], obs, pre_L, SP[i])
            h = v.get("holds")
            if h is True and dec_hit:
                marks["pipe"].append("1")
                lv = rs.log_prob_of_set(lp, l1m, L_all, it["members"])
                lps["pipe"].append(lv)
                fam[it.get("family")].append(lv)
            elif h is True:
                marks["pipe"].append("!")
                disagree["pipe"] += 1
                reasons["pipeline: R4.4 holds but the matcher at p decodes otherwise (a certificate defect)"] += 1
            elif h is False:
                marks["pipe"].append("0")
                if not v.get("s_right_strictly_lighter"):
                    reasons["pipeline: PyMatching alone not surely right on s"] += 1
                if not v.get("sp_wrong_strictly_lighter"):
                    reasons["pipeline: the pipeline not surely wrong on s'"] += 1
            else:
                marks["pipe"].append("-")
                reasons["pipeline: R4.4 not decided (%s)" % (str(v.get("reason"))[:60],)] += 1
        if U["pm"]:
            Sm = np.stack([_dense(it["events_s"], nd) for it in U["pm"]])
            base_pm = pipeline.pm_decode(oracle.matcher, Sm)
        for i, it in enumerate(U["pm"]):
            if i % CHUNK == 0:
                clock.check()
            obs = int(it["obs"])
            dec_fail = int(base_pm[i]) != obs
            n_pm_fail += int(dec_fail)
            v = em.pm_failure_verdict(oracle, Sm[i], obs)
            h = v.get("holds")
            if h is True and dec_fail:
                marks["pm"].append("1")
                lps["pm"].append(rs.log_prob_of_set(lp, l1m, L_all, it["members"]))
            elif h is True:
                marks["pm"].append("!")
                disagree["pm"] += 1
                reasons["pymatching: the analogue of R4.4 holds but PyMatching alone at p decodes right (a "
                        "certificate defect)"] += 1
            elif h is False:
                marks["pm"].append("0")
                reasons["pymatching: PyMatching alone not surely wrong"] += 1
            else:
                marks["pm"].append("-")
                reasons["pymatching: the analogue of R4.4 not decided (%s)" % (str(v.get("reason"))[:60],)] += 1
        disc = oracle.discretisation
        out = {"pipe_marks": "".join(marks["pipe"]), "pm_marks": "".join(marks["pm"]),
               "n_pipe_universe": len(U["pipe"]), "n_pm_universe": len(U["pm"]),
               "n_pipe": len(lps["pipe"]), "n_pm": len(lps["pm"]),
               "log_F_pipe": rs.logsumexp(lps["pipe"]), "log_F_PM": rs.logsumexp(lps["pm"]),
               "log_F_pipe_by_family": dict((str(f), rs.logsumexp(v)) for f, v in fam.items()),
               "n_pipe_by_family": dict((str(f), len(v)) for f, v in fam.items()),
               "reasons": dict(reasons), "certified_but_pymatching_decoding_disagrees": disagree["pipe"] + disagree["pm"],
               "disagreements_by_side": dict(disagree), "n_pipe_hit_at_p_in_my_copy": n_hit_mine,
               "n_pm_fails_at_p": n_pm_fail,
               "discretisation": dict((a, disc.get(a)) for a in ("normalising_constant_C", "eps_edge", "rho",
                                                                 "delta_source", "max_abs_weight", "min_weight")),
               "dem_check_ok": (oracle.dem_check or {}).get("ok"), "seconds": time.time() - t0}
        if disagree["pipe"] + disagree["pm"]:
            out["error"] = ("a certificate contradicts PyMatching's decoding at this p (%d pipeline sets, %d PyMatching "
                            "sets): a defect of the certificate; the grid value is undecided"
                            % (disagree["pipe"], disagree["pm"]))
            out["error_kind"] = "certificate_contradicts_decoding"
        return out
    finally:
        oracle.clear_cache()


def _points(ck, grid, family=None):
    """(points, rows): points = {k: sums of both bases} for the grid values decided (both bases evaluated
    without error); rows = one summary per grid value, highest first, with the marks of every set (round 3,
    R2-R2r2-m2; in the order of the universe keys).  family: 'A' for the information curve of family A only."""
    points, rows = {}, []
    for k in GRID_ORDER:
        row = {"k": int(k), "p": grid[k], "per_basis": {}}
        parts = []
        for b in C.BASES:
            it = ck.items.get("gv:%s:%d" % (b, k))
            if it is None:
                row["per_basis"][b] = {"evaluated": False, "reached": False}
                continue
            e = dict((a, it.get(a)) for a in _ROW_KEYS if a in it)
            e["reached"] = True
            if it.get("error"):
                e.update({"evaluated": False, "error": it["error"], "error_kind": it.get("error_kind")})
                row["per_basis"][b] = e
                continue
            e["evaluated"] = True
            row["per_basis"][b] = e
            parts.append(it)
        row["decided"] = len(parts) == len(C.BASES)
        if row["decided"]:
            if family is None:
                lpipe = [it["log_F_pipe"] for it in parts]
                npipe = sum(int(it["n_pipe"]) for it in parts)
            else:
                lpipe = [(it.get("log_F_pipe_by_family") or {}).get(family, float("-inf")) for it in parts]
                npipe = sum(int((it.get("n_pipe_by_family") or {}).get(family, 0)) for it in parts)
            e = {"log_F_pipe": rs.logsumexp(lpipe), "log_F_PM": rs.logsumexp([it["log_F_PM"] for it in parts]),
                 "n_pipe": npipe, "n_pm": sum(int(it["n_pm"]) for it in parts)}
            points[k] = e
            row.update(e)
            row["comparison"] = rs.classify_value(e)
        rows.append(row)
    return points, rows


def _errors_by_kind(rows):
    """Round 3 (R2-R2r2-m7): the errors of the grid values, counted by kind, and the list of (index, basis, kind)."""
    kinds = collections.Counter()
    listed = []
    for r in rows:
        for b in C.BASES:
            e = r["per_basis"].get(b) or {}
            if e.get("error"):
                kinds[str(e.get("error_kind") or "other")] += 1
                listed.append({"k": r["k"], "p": r["p"], "basis": b, "kind": e.get("error_kind"),
                               "error": str(e.get("error"))[:300]})
    return dict(kinds), listed


def _sampled_rate(args, ck, clock):
    """Information: PyMatching alone's logical error rate sampled in my copy (last; cut cleanly by the clock)."""
    ler = {"shots_per_p_and_basis": int(args.ler_shots), "per_basis": {},
           "note": "information only; it does not decide rule 5(b)"}
    try:
        for b in C.BASES:
            rows_ler = []
            for i, p in enumerate(C.LER_PS):
                key = "ler:%s:%s" % (b, C.pk(p))
                if key not in ck.items:
                    c = circuit.build_circuit(C.PLAN_D, C.PLAN_D, b, p=p)
                    matcher = pipeline.build_matcher(c)[0]
                    seed = C.LER_SEED + 100 * i + (0 if b == "X" else 1)
                    sampler = c.compile_detector_sampler(seed=seed)
                    done = errors = 0
                    t0 = time.time()
                    while done < int(args.ler_shots):
                        clock.check()
                        n = min(50000, int(args.ler_shots) - done)
                        dets, obs = sampler.sample(n, separate_observables=True)
                        pred = pipeline.pm_decode(matcher, np.asarray(dets, dtype=np.uint8))
                        errors += int((pred != np.asarray(obs, dtype=np.uint8)[:, 0]).sum())
                        done += n
                    ck.items[key] = {"p": p, "shots": done, "errors": errors, "rate": errors / float(done), "seed": seed,
                                     "seconds": time.time() - t0}
                    ck.save()
                rows_ler.append(ck.items[key])
            ler["per_basis"][b] = {"rows": rows_ler, "fit": rs.fit_power_law([r["p"] for r in rows_ler],
                                                                             [r["rate"] for r in rows_ler],
                                                                             [r["shots"] for r in rows_ler])}
        ler["complete"] = True
    except C.Stop as exc:
        ler["complete"] = False
        ler["stopped"] = exc.reason
    return ler


def run_section4_grid(args):
    clock = C.Clock(args.time_limit_min)
    path = os.path.join(args.out, SECTION4_FILE)
    s4 = read_json(path) if os.path.isfile(path) else {}
    if not s4.get("complete"):
        raise C.InputError("section 4 (step 07, session3.py section4) is not complete: the grid step needs its sets")
    if s4.get("grid_problems"):
        log("section 4 grid: step 07 reported problems with the mechanism probabilities: %r" % (s4["grid_problems"][:3],))
    U = _universe(s4)
    grid = rs.grid()
    fp = C.fingerprint(step="section4-grid", code=C.code_fp(), universe=U, ler_shots=int(args.ler_shots))
    ck = C.Checkpoint(os.path.join(args.out, GRID_CHECKPOINT), fp, restart=args.restart)
    codes = C.Codes()
    stopped = None
    t_start = time.time()
    try:
        for k in GRID_ORDER:
            for b in C.BASES:
                key = "gv:%s:%d" % (b, k)
                if key in ck.items:
                    continue
                clock.check()
                try:
                    r = _evaluate_value(grid[k], k, b, U[b], codes, clock)
                except C.Stop:
                    raise
                except GridValueError as exc:       # round 3 (R2-R2r2-m7): counted by kind; the value is "undecided"
                    r = {"error": str(exc)[:1000], "error_kind": exc.kind}
                    log("section 4 grid: p = %.4g basis %s: %s" % (grid[k], b, r["error"]))
                except Exception as exc:              # recorded; the grid value is then "undecided"
                    r = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:1000]), "error_kind": type(exc).__name__}
                    log("section 4 grid: p = %.4g basis %s: %s" % (grid[k], b, r["error"]))
                if r.get("error_kind") == "certificate_contradicts_decoding":
                    log("section 4 grid: p = %.4g basis %s: %s" % (grid[k], b, r["error"]))
                r.update({"k": int(k), "p": grid[k], "basis": b})
                ck.items[key] = r
                ck.save()                              # saved as each grid value finishes
            if all(("gv:%s:%d" % (b, k)) in ck.items for b in C.BASES):
                log("section 4 grid: p = %.4g (index %d) done after %.1f min" % (grid[k], k, (time.time() - t_start) / 60.0))
    except C.Stop as exc:
        ck.save()
        stopped = exc.reason
        log("section 4 grid: stopped (%s); the grid values not reached are 'undecided'" % (exc.reason,))
    points, rows = _points(ck, grid)
    verdict = rs.rule5b_each_grid_value(grid, points)
    verdict["stopped"] = stopped
    pts_a, _rows_a = _points(ck, grid, family="A")
    kinds, listed = _errors_by_kind(rows)
    s4["rule5b"] = verdict
    s4["grid_values"] = {"order": "highest first (index 60 = 1e-2 down to 0 = 1e-5)", "rows": rows,
                         "complete": stopped is None and verdict["n_undecided"] == 0, "stopped": stopped,
                         "universe_sizes": dict((b, {"pipeline": len(U[b]["pipe"]), "pymatching": len(U[b]["pm"])})
                                                for b in C.BASES),
                         "universe_keys": dict((b, {"pipeline": [it["key"] for it in U[b]["pipe"]],
                                                    "pymatching": [it["key"] for it in U[b]["pm"]]}) for b in C.BASES),
                         "marks_note": MARKS_NOTE,
                         "certified_but_pymatching_decoding_disagrees": sum(
                             int((r["per_basis"].get(b) or {}).get("certified_but_pymatching_decoding_disagrees") or 0)
                             for r in rows for b in C.BASES),
                         "errors_by_kind": kinds, "n_errors": len(listed), "errors": listed,
                         "values_not_reached": [r["k"] for r in rows if not all(
                             (r["per_basis"].get(b) or {}).get("reached") for b in C.BASES)],
                         "information_family_A_only_against_F_PM": rs.rule5b_each_grid_value(grid, pts_a),
                         "note": "R4.4 (pipeline side) and its analogue (PyMatching side) with the exact class weights "
                                 "of the matcher of the circuit at each grid value, and that matcher's own decoding at "
                                 "the same value (a set counts only if both say it fails as its side needs; round 3); "
                                 "R4.3 and the pre-decoder's output do not depend on p; R4.2 is not repeated (plan "
                                 "section 6, 2026-11-19); no network pass (nothing counted in the ledger)"}
    s4["grid_step"] = {"code_fingerprint": C.code_fp(), "minutes": clock.minutes(),
                       "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(path, s4)
    log("section 4 grid: %d of %d grid values decided (errors %d: %r); rule 5(b): %s"
        % (verdict["n_decided"], verdict["n_values"], len(listed), kinds, verdict.get("reason")))
    if stopped is not None:
        s4["ler_information"] = {"complete": False, "stopped": "the grid step stopped first (%s)" % (stopped,)}
        write_json(path, s4)
        return C.EXIT_NOT_FINISHED
    s4["ler_information"] = _sampled_rate(args, ck, clock)
    write_json(path, s4)
    if C._STOP["signal"] is not None and not s4["ler_information"].get("complete"):
        return C.EXIT_NOT_FINISHED
    return C.EXIT_OK
