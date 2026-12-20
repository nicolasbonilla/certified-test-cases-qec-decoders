#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s4_rule4.py -- rule 4 on the hits of session 4 (PLAN_SESION_4.md section 3, written 2026-11-20 before anything of
session 4 ran): R4.3 and R4.4 on the hits that search4.py found in the Accurate model at d = 13, T = 13.
R4.2 (NVIDIA's module on the hits) is run by vm/run_session4.sh (reference_dump.py --shots-file --no-zero-row,
confirm_hits.py --no-zero-row) and read by s4_summary.py.  Nothing from NVIDIA is imported here.

WHAT IS DONE, AND IN WHICH ORDER (plan section 3, with section 5's step limits)
  * The order of rule 4: fewest faults first, then evaluation order.  Evaluation order is the order in which the
    search evaluated: family S, T, D, A, B; inside a family basis X then Z; inside a basis the record (store row)
    of the search.  R4.4 goes in R4.3's order.
  * Before R4.3, every hit is evaluated again by my copy in double precision (search4.my_copy_f64, counted apart
    as 'rule4_reevaluation', never in the ledger of rule 3), in chunks of REEVAL_CHUNK hits of one basis, in R4.3's
    order.  The re-evaluation must give the search's symptom weight and observable flip (else the member indices
    would not mean the same mechanisms: a defect, the session stops); pre_L, the residual weight, the decision
    margin and the hit per p are compared as information, and the verdict uses the re-evaluation (as session 3).
  * Two paths (circuit.verify_two_paths: DEM XOR against fault injection) on every hit that reaches R4.3 and that
    the search's own check did not cover (the search checks every hit, at most 2,000 per basis; when its checks did
    not run, every hit is checked here).  A failure is a defect: the session stops.
  * Family D's fault-injection check (plan section 1: "every hit of family D ... checked by fault injection; a
    failure is a defect") on the hits of family D that the search's own check did not cover (the search was killed
    during its checks, or they were skipped): before any certificate, the case is placed again with a location
    table built here and its image faults are injected together (search4.check_placement, the search's own code).
    It needs session3_inputs/ (s3_dir); without it the placement of those hits is recorded as UNCHECKED and
    flagged.  A failure is a defect: the session stops (review round 2, R2-R2-r1-m4).
  * R4.3 = s3_common.r43, unchanged: the rigorous interval certificate with tanh enclosed by MPFR through gmpy2
    (pinned 2.2.1), the mpmath interval fallback when gmpy2 cannot be used; the 1e-13 version as information.  Its
    two interval passes are counted apart ('r43_passes').  Budget: 180 minutes, which is also the step's own limit
    (plan section 5): no certificate is started with less than R43_STEP_RESERVE_MIN minutes left of the step's
    time limit, and a time limit or the budget reached inside a certificate makes it 'not reached'.  Hits not
    reached are 'not decided' (counted).
  * R4.4 = exact_matching.r44_verdict, unchanged, at each p, with the oracle's event limit 24 when the machine's
    memory allows the subset table (MemAvailable >= R44_MEMORY_NEEDED_BYTES, four times the table's peak of about
    0.7 GB at 24 events), else 20; the choice and the numbers are recorded.  Step limit 20 minutes; hits not
    reached are 'not decided' (counted).  The cross-check with PyMatching's own decoding (information) is made
    only when both symptoms have at most 20 events (above that it would double the time of a dynamic programme of
    up to 2^24 subsets and decides nothing).
  * Checkpoints (JSON, s3_common.Checkpoint) per step: a resumed step does not repeat a certificate.

FILES (in <out>/rule4/): r43_results.json, r44_results.json, r43_checkpoint.json, r44_checkpoint.json,
DEFECT_r43.json / DEFECT_r44.json when a defect stops the step.
"""
from __future__ import annotations

import collections
import json
import os
import shutil
import time

import search4 as S4          # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before anything initialises cuBLAS
import numpy as np

import circuit
import exact_matching as em
import s3_common as C
import transfer as tr
from _util import code_fingerprint, log, read_json, sha256_file, sha256_text, write_json

# ---- PLAN_SESION_4.md section 3 and section 5, fixed before the run -------------------------------------------
R43_BUDGET_MIN = 180.0                  # section 3: "budget 180 minutes"; section 5: R4.3's step limit, 180
R44_LIMIT_MIN = 20.0                    # section 3 and 5: R4.4's step limit, 20 minutes
R44_MAX_EVENTS_HIGH = 24                # section 3: "up to 24 events"
R44_MAX_EVENTS_LOW = em.MAX_EVENTS      # 20, session 3's limit (exact_matching's default)
R44_TABLE_PEAK_BYTES_24 = 700000000     # section 3: "the subset table at 24 events needs about 0.7 GB"
# ---- implementation choices (not in the plan) -------------------------------------------------------------------
R44_MEMORY_FACTOR = 4                   # the condition: memory available >= 4 x the table (the process holds more)
R44_MEMORY_NEEDED_BYTES = R44_MEMORY_FACTOR * R44_TABLE_PEAK_BYTES_24
R43_STEP_RESERVE_MIN = 3.0              # no certificate started with less than this left of R4.3's step limit
R44_STEP_RESERVE_MIN = 0.5              # no (hit, p) started with less than this left of R4.4's step limit
REEVAL_CHUNK = 8                        # hits of one basis re-evaluated together by my copy (0.2 s each at d = 13)
CROSSCHECK_MAX_EVENTS = 20              # R4.4's cross-check with PyMatching (information) up to this many events
RULE4_DIR = "rule4"
R43_FILE, R44_FILE = "r43_results.json", "r44_results.json"
R43_CKPT, R44_CKPT = "r43_checkpoint.json", "r44_checkpoint.json"
ORDER_TEXT = ("fewest faults first, then evaluation order (family S, T, D, A, B; inside a family basis X then Z; "
              "inside a basis the search's record)")
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 5, 6


class Rule4Defect(Exception):
    """A check of the rule-4 steps found a defect (the re-evaluation does not give the hit's symptom, the two
    paths disagree, an oracle refuses its graph): the session stops (exit code 5, the run script's 13)."""


def code_fp():
    return code_fingerprint(extra=("search_multi.py", "scan_weight1.py", "transfer.py", "s3_common.py", "screen_torch.py",
                                   "search4.py", "certify_interval.py", "exact_matching.py", "s4_rule4.py"))


# ----------------------------------------------------------------------------
# the hits and their order
# ----------------------------------------------------------------------------

def hit_id(h):
    return "%s:%d" % (h["basis"], int(h["record"]))


def evaluation_order_key(h):
    """The order in which the search evaluated: family (S, T, D, A, B), basis (X, Z), record."""
    return (S4.FAM_CODE[str(h["family"])], S4.BASES.index(str(h["basis"])), int(h["record"]))


def rule4_order_key(h):
    """PLAN_SESION_4.md section 3, R4.3 (and R4.4 in R4.3's order): fewest faults first, then evaluation order."""
    return (int(h["n_faults"]),) + evaluation_order_key(h)


def flat_hits(hits_by_basis):
    """Every hit once, each basis's list in record order (search4.load_hits gives them so; sorted again here)."""
    out = []
    for b in S4.BASES:
        lst = sorted(hits_by_basis.get(b) or [], key=lambda h: int(h["record"]))
        for h in lst:
            if str(h["basis"]) != b:
                raise ValueError("hit %s is listed under basis %s" % (hit_id(h), b))
            out.append(h)
    ids = [hit_id(h) for h in out]
    if len(set(ids)) != len(ids):
        raise ValueError("a hit is listed twice")
    return out


def ordered_hits(hits_by_basis):
    return sorted(flat_hits(hits_by_basis), key=rule4_order_key)


def _members(h):
    return sorted(int(m) for m in h["members"])


def _stored(ck, key, h):
    """The checkpoint's item for hit h, only when it was made for the same members (else None: made again)."""
    it = ck.items.get(key)
    if it is None or [int(m) for m in (it.get("members") or [])] != _members(h):
        return None
    return it


def hits_fingerprint(order):
    return sha256_text(json.dumps([[hit_id(h), [int(m) for m in h["members"]]] for h in order], sort_keys=True))


def two_path_coverage(search_summary, hits_by_basis):
    """(set of hit ids whose two paths the search checked, note).  The search checks the first hits_checked hits of
    each basis in record order (search4.Search4.verify_two_paths: every hit, at most 2,000 per basis)."""
    covered = set()
    checks = (search_summary or {}).get("checks")
    if not isinstance(checks, dict):
        return covered, "the search's checks after the search did not run (%r): every hit is checked here" % (checks,)
    notes = []
    for b in S4.BASES:
        lst = sorted(hits_by_basis.get(b) or [], key=lambda h: int(h["record"]))
        tp = (checks.get(b) or {}).get("two_paths") or {}
        if tp.get("passed") is True:
            n = int(tp.get("hits_checked") or 0)
            covered.update(hit_id(h) for h in lst[:n])
            if n < len(lst):
                notes.append("basis %s: the search checked %d of %d hits; the rest are checked here" % (b, n, len(lst)))
        elif lst:
            notes.append("basis %s: no passed two-path check of the search: every hit is checked here" % (b,))
    return covered, "; ".join(notes) or "the search checked every hit"


def d_hits_unchecked(search_summary, hits_by_basis):
    """{basis: [hits of family D]} whose placement the search's own fault-injection check did not cover: every hit
    of family D of a basis whose 'family_d_injection' did not pass, or checked fewer hits than there are (the search
    checks every hit of D, no cap; review round 2, R2-R2-r1-m4)."""
    checks = (search_summary or {}).get("checks")
    out = {}
    for b in S4.BASES:
        dh = sorted([h for h in (hits_by_basis.get(b) or []) if str(h.get("family")) == "D"], key=lambda h: int(h["record"]))
        if not dh:
            continue
        fd = ((checks.get(b) or {}).get("family_d_injection") or {}) if isinstance(checks, dict) else {}
        if fd.get("passed") is True and int(fd.get("hits_checked", -1)) >= len(dh):
            continue
        out[b] = dh
    return out


def check_d_hits(states, d_hits, s3_dir=None, cases=None, check_pins=True, src_d=S4.SRC_D, src_T=S4.SRC_T):
    """Family D's fault-injection check (plan section 1) on the given hits of family D (d_hits_unchecked): for each
    basis the source state at (src_d, src_T) (session 2's circuits, pinned), the transfer frames, the location table
    of Stim's explanation at d = 13 (checked as the search checks it) and the placer, built here as World.build
    builds them; then search4.check_placement on every hit (its case, by id, from session3_inputs/
    section1_results.json, or from 'cases' in the self-checks).  Raises Rule4Defect on a failure.  Returns the report;
    {'passed': None, 'unchecked': reason} when the cases cannot be read (no s3_dir and no cases)."""
    n = sum(len(v) for v in d_hits.values())
    if cases is None:
        if not s3_dir:
            return {"passed": None, "hits": n,
                    "unchecked": ("%d hits of family D were not covered by the search's fault-injection check, and "
                                  "session3_inputs/ was not given to this step: their placement is UNCHECKED" % (n,))}
        cases = S4.load_cases(os.path.join(s3_dir, "section1_results.json"), check_counts=check_pins)
    else:
        cases = S4.normalise_cases(cases)
    per = {}
    t_all = time.time()
    for b in sorted(d_hits):
        t0 = time.time()
        by_id = dict((c["id"], c) for c in cases if c["basis"] == b)
        src = S4.build_state(src_d, src_T, b)
        if check_pins and (src.circuit_sha256 != S4.D9_CIRCUITS[b] or src.n_mech != S4.D9_MECHANISMS[b]):
            raise Rule4Defect("basis %s: the d=%d circuits %r (%d mechanisms) are not session 2's, which the search's family "
                              "D placed: the placement of its hits cannot be checked" % (b, src.d, src.circuit_sha256,
                                                                                         src.n_mech))
        st = states[b]
        dst = tr.CodeFrame(st)
        table = S4.LocationTable(dst)
        try:
            tinfo = table.check()
        except S4.Defect as exc:
            raise Rule4Defect("family D's injection check in R4.3: %s" % (str(exc)[:2000],))
        placer = S4.Placer(tr.CodeFrame(src), dst, table)
        for h in d_hits[b]:
            case = by_id.get(str(h.get("case")))
            pl = h.get("placement") or {}
            if case is None or not all(k in pl for k in ("a", "b", "dt")):
                raise Rule4Defect("hit %s of family D: its case %r or its placement %r is not known: its placement cannot "
                                  "be checked" % (hit_id(h), h.get("case"), pl))
            try:
                S4.check_placement(placer, dst, st, case, pl["a"], pl["b"], pl["dt"], h["members"], "hit %s" % (hit_id(h),))
            except S4.Defect as exc:
                raise Rule4Defect("FAMILY D'S INJECTION CHECK FAILED on a hit: %s" % (str(exc)[:2000],))
        per[b] = {"passed": True, "hits_checked": len(d_hits[b]), "table": tinfo, "seconds": time.time() - t0}
        log("R4.3: family D's injection check, basis %s: %d hits passed (%.0f s, the location table included)"
            % (b, len(d_hits[b]), time.time() - t0))
    return {"passed": True, "hits_checked": n, "per_basis": per, "seconds": time.time() - t_all}


def build_states(bases, d=S4.PLAN_D, T=S4.PLAN_T, check_pins=True):
    """search_multi.BasisState of the bases (circuits at both p, the undecomposed model at p = 0.006, matchers);
    with check_pins the d = 13 circuits and mechanism counts must be session 3's (the member indices of the hits
    then name the mechanisms the search evaluated)."""
    states = {}
    for b in bases:
        t0 = time.time()
        st = S4.build_state(d, T, b)
        if check_pins and (st.circuit_sha256 != S4.D13_CIRCUITS[b] or st.n_mech != S4.PLAN_S_COUNTS[b]):
            raise C.InputError("basis %s: circuits %r and %d mechanisms; the search had %r and %d"
                               % (b, st.circuit_sha256, st.n_mech, S4.D13_CIRCUITS[b], S4.PLAN_S_COUNTS[b]))
        states[b] = st
        log("d=%d basis %s: %d detectors, %d mechanisms (%.1f s)" % (st.d, b, st.ndet, st.n_mech, time.time() - t0))
    return states


# ----------------------------------------------------------------------------
# my copy on the hits, compared with the search's record
# ----------------------------------------------------------------------------

def reevaluate(net, st, hits, passes):
    """My copy in double precision on hits of one basis (passes counted apart, 'rule4_reevaluation').  Returns
    (ev of search4.my_copy_f64, [summary per hit]).  Raises Rule4Defect when the symptom weight or the observable
    flip differs from the search's record."""
    sets = [tuple(int(m) for m in h["members"]) for h in hits]
    ev = S4.my_copy_f64(net, st, sets, passes, "rule4_reevaluation")
    out = []
    for k, h in enumerate(hits):
        per_p = {}
        for p in st.ps:
            q = S4.pk(p)
            pp = ev["per_p"][q]
            per_p[q] = {"hit": bool(pp["hit"][k]), "pipeline_correct": not bool(pp["pipeline_wrong"][k]),
                        "pymatching_alone_correct": not bool(pp["pymatching_alone_wrong"][k])}
        rec = {"members": _members(h), "events_s": [int(x) for x in np.flatnonzero(ev["dets"][k])],
               "events_sp": [int(x) for x in np.flatnonzero(ev["residual"][k])],
               "obs": int(ev["obs"][k]), "pre_L": int(ev["pre_L"][k]),
               "symptom_weight": int(ev["dets"][k].sum()), "residual_weight": int(ev["residual"][k].sum()),
               "decision_margin_f64": float(ev["margin"][k]), "per_p": per_p}
        if rec["symptom_weight"] != int(h["symptom_weight"]) or rec["obs"] != int(h["obs"]):
            raise Rule4Defect("hit %s: my copy gives symptom weight %d and observable flip %d, the search recorded %s "
                              "and %s: the member indices would not name the mechanisms the search evaluated"
                              % (hit_id(h), rec["symptom_weight"], rec["obs"], h["symptom_weight"], h["obs"]))
        m_search = float(h.get("margin_f64", float("nan")))
        rec["agrees_with_the_search"] = {
            "pre_L": rec["pre_L"] == int(h["pre_L"]),
            "residual_weight": rec["residual_weight"] == int(h["residual_weight"]),
            "hit_per_p": all(per_p[q]["hit"] == bool(((h.get("per_p") or {}).get(q) or {}).get("HIT")) for q in per_p),
            "decision_margin_relative_difference": (abs(rec["decision_margin_f64"] - m_search) / max(abs(m_search), 1e-300)
                                                    if np.isfinite(m_search) else None)}
        out.append(rec)
    return ev, out


def adopt_prior_checkpoint(path, fp, prior_dir):
    """PLAN_SESION_4.md section 1: a hit left 'not decided' may be demonstrated in a later run without new candidates.
    When this step has no checkpoint of its own and the earlier run's checkpoint of the same step travelled in
    session4_prior/ (same file name), it is used only if its fingerprint is this step's (same code, weights, hits and
    arguments): its certificates are then not made again.  Returns a note (None when there is nothing to adopt)."""
    if not prior_dir or os.path.isfile(path):
        return None
    name = os.path.basename(path)
    src = os.path.join(prior_dir, name)
    if not os.path.isfile(src):
        return None
    try:
        old = read_json(src)
    except Exception as exc:
        return "the earlier run's %s is unreadable (%s): not used" % (name, type(exc).__name__)
    if old.get("fingerprint") != fp:
        return "the earlier run's %s belongs to other code, weights, hits or arguments: not used (made again)" % (name,)
    shutil.copyfile(src, path)
    return "the earlier run's %s (SHA-256 %s) is used: its items are not made again" % (name, sha256_file(src))


def _two_paths(st, hits):
    try:
        return circuit.verify_two_paths(st.circuits[st.ref_p], st.ref, [list(int(m) for m in h["members"]) for h in hits],
                                        injector=st.injector())
    except AssertionError as exc:
        raise Rule4Defect("TWO-PATH CHECK FAILED on a hit: %s" % (str(exc)[:2000],))


# ----------------------------------------------------------------------------
# R4.3
# ----------------------------------------------------------------------------

def run_r43(out, net, model_key, states, hits_by_basis, search_summary, passes, time_limit_min=0.0,
            budget_min=R43_BUDGET_MIN, restart=False, clock=None, prior_dir=None, s3_dir=None, d_cases=None,
            check_pins=True, src_d=S4.SRC_D, src_T=S4.SRC_T):
    """R4.3 on every hit in rule 4's order (module docstring).  model_key: the name under which net is registered in
    certify_interval (s3_common.load_model registers 'accurate').  prior_dir: session4_prior/ (an earlier run's
    r43_checkpoint.json is adopted when it fits, adopt_prior_checkpoint).  s3_dir (or d_cases, src_d, src_T and
    check_pins in the self-checks): for family D's fault-injection check of the D hits the search did not check
    (check_d_hits), made before any certificate.  Returns (exit code, results dict): 0 when the step ended (also
    when its time limit or its budget left hits 'not reached', said in 'cut'); 6 on a signal (checkpoint written);
    Rule4Defect and s3_common.CertificateDefect propagate (the caller writes the defect)."""
    rdir = os.path.join(out, RULE4_DIR)
    os.makedirs(rdir, exist_ok=True)
    clock = clock if clock is not None else C.Clock(time_limit_min)
    order = ordered_hits(hits_by_basis)
    # the hits are not in the fingerprint: every item is kept with its members and used again only for the same
    # members (a later run may have more hits, or other records, than the run that made the checkpoint)
    fp = C.fingerprint(step="s4_r43", code=code_fp(), weights=str(getattr(net, "sha256", None)), model=model_key)
    adopted = None if restart else adopt_prior_checkpoint(os.path.join(rdir, R43_CKPT), fp, prior_dir)
    if adopted:
        log("R4.3: %s" % (adopted,))
    ck = C.Checkpoint(os.path.join(rdir, R43_CKPT), fp, restart=restart)
    if adopted and ck.resumed:
        # a new run of session 4 has its own 180 minutes (plan section 5): the earlier run's seconds are kept apart
        ck.extra.setdefault("adopted_from_an_earlier_run", []).append(adopted)
        ck.extra["r43_seconds_of_earlier_runs"] = (float(ck.extra.get("r43_seconds_of_earlier_runs", 0.0))
                                                   + float(ck.extra.get("r43_seconds", 0.0)))
        ck.extra["r43_seconds"] = 0.0
    backend = C.r43_backend()
    covered, cover_note = two_path_coverage(search_summary, hits_by_basis)
    spent = float(ck.extra.get("r43_seconds", 0.0))
    ck.extra.setdefault("runs", []).append({"started_utc": S4._now(), "time_limit_min": float(time_limit_min or 0.0),
                                            "budget_min": float(budget_min), "hits": hits_fingerprint(order),
                                            "n_hits": len(order)})
    cut = None
    cache = {}
    n_two_path_here = int(ck.extra.get("two_path_checked_here", 0))
    led = passes.as_ledger("r43_passes")
    t_step = time.time()
    try:
        # family D's fault-injection check on the D hits the search did not check, before any certificate (review
        # round 2, R2-R2-r1-m4); made once (kept in the checkpoint for the same hits)
        d_need = d_hits_unchecked(search_summary, hits_by_basis)
        need_ids = sorted(hit_id(h) for lst in d_need.values() for h in lst)
        fdi = ck.extra.get("family_d_injection")
        if not d_need:
            ck.extra["family_d_injection"] = {"needed": False, "note": "the search's own check covered every hit of "
                                                                       "family D, or there is none"}
        elif not (isinstance(fdi, dict) and fdi.get("passed") is True and fdi.get("hit_ids") == need_ids):
            clock.check_signal()
            fdi = check_d_hits(states, d_need, s3_dir=s3_dir, cases=d_cases, check_pins=check_pins, src_d=src_d,
                               src_T=src_T)
            fdi["needed"] = True
            fdi["hit_ids"] = need_ids
            ck.extra["family_d_injection"] = fdi
            ck.save()
        for i, h in enumerate(order):
            hid = hit_id(h)
            if _stored(ck, "r43:" + hid, h) is not None:
                continue
            if spent >= 60.0 * float(budget_min):
                cut = "R4.3's budget of %g min is used (%.0f s of certificates)" % (float(budget_min), spent)
                break
            if clock.remaining_min() < R43_STEP_RESERVE_MIN:
                cut = ("less than %g min were left of the step's time limit (%g min) after %.0f s of certificates"
                       % (R43_STEP_RESERVE_MIN, clock.limit, spent))
                break
            b = str(h["basis"])
            st = states[b]
            if hid not in cache:
                chunk = [g for g in order[i:] if str(g["basis"]) == b and _stored(ck, "r43:" + hit_id(g), g) is None
                         and hit_id(g) not in cache][:REEVAL_CHUNK]
                clock.check_signal()
                ev, recs = reevaluate(net, st, chunk, passes)
                need = [g for g in chunk if hit_id(g) not in covered]
                if need:
                    _two_paths(st, need)
                    n_two_path_here += len(need)
                    ck.extra["two_path_checked_here"] = n_two_path_here
                for k, g in enumerate(chunk):
                    cache[hit_id(g)] = (ev, k, recs[k], "the search's check" if hit_id(g) in covered else "this step")
            ev, k, rec, tp = cache.pop(hid)
            t0 = time.time()
            try:
                r = C.r43(model_key, st, ev, k, led, clock=clock, budget_left_s=60.0 * float(budget_min) - spent)
            except C.Stop as exc:
                if exc.kind != "time":
                    raise
                spent += time.time() - t0
                ck.extra["r43_seconds"] = spent
                cut = "the step's time limit was reached inside a certificate (%s) after %.0f s of certificates" % (
                    exc.reason, spent)
                break
            spent += time.time() - t0
            ck.extra["r43_seconds"] = spent
            ck.items["r43:" + hid] = {"members": _members(h), "r43": r, "reevaluation": rec, "two_path": tp,
                                      "order_index": i}
            ck.maybe_save()
            if r.get("holds") is None and "budget" in str(r.get("reason")):
                cut = "R4.3's budget of %g min ran out inside a certificate" % (float(budget_min),)
                break
    except C.Stop as exc:
        ck.save()
        passes.save()
        res = _r43_results(order, ck, backend, budget_min, spent, "stopped by a %s: %s" % (exc.kind, exc.reason),
                           cover_note, n_two_path_here, passes, complete_step=False, step_seconds=time.time() - t_step)
        write_json(os.path.join(rdir, R43_FILE), res)
        log("R4.3 stopped (%s); the checkpoint is written" % (exc.reason,))
        return EXIT_NOT_FINISHED, res
    ck.extra["last_cut"] = cut
    ck.save()
    passes.save()
    res = _r43_results(order, ck, backend, budget_min, spent, cut, cover_note, n_two_path_here, passes,
                       complete_step=True, step_seconds=time.time() - t_step)
    write_json(os.path.join(rdir, R43_FILE), res)
    log("R4.3: %d hits; certified %d, failed %d, not decided %d (not reached %d); %.0f s of certificates%s"
        % (res["n_hits"], res["certified"], res["failed"], res["not_decided"], res["not_reached"], spent,
           "" if not cut else "; CUT: " + cut))
    return EXIT_OK, res


def _r43_results(order, ck, backend, budget_min, spent, cut, cover_note, n_two_path_here, passes, complete_step,
                 step_seconds):
    items = []
    disagree = collections.Counter()
    for i, h in enumerate(order):
        hid = hit_id(h)
        it = _stored(ck, "r43:" + hid, h)
        e = {"id": hid, "basis": h["basis"], "record": int(h["record"]), "family": h["family"],
             "n_faults": int(h["n_faults"]), "members": [int(m) for m in h["members"]], "order_index": i}
        if it is None:
            e["r43"] = {"holds": None, C.R43_INFO_KEY: None,
                        "reason": "not reached: %s" % (cut or "the step did not get to it",)}
            e["reevaluation"] = None
            e["two_path"] = None
        else:
            e.update({"r43": it["r43"], "reevaluation": it["reevaluation"], "two_path": it["two_path"]})
            for k, v in ((it["reevaluation"] or {}).get("agrees_with_the_search") or {}).items():
                if v is False:
                    disagree[k] += 1
        items.append(e)
    r43s = [e["r43"] for e in items]
    return {"step": "r43", "plan": "PLAN_SESION_4.md section 3, R4.3 (the rigorous certificate of session 3)",
            "complete": bool(complete_step and all(e["r43"].get("holds") is not None for e in items)),
            "step_ended": bool(complete_step), "order": ORDER_TEXT, "backend": C.r43_backend_info(),
            "gmpy2_pin": C.GMPY2_PIN, "budget_min": float(budget_min), "certificate_seconds": float(spent),
            "step_seconds": float(step_seconds), "cut": cut, "n_hits": len(items),
            "certified": sum(1 for r in r43s if r.get("holds") is True),
            "failed": sum(1 for r in r43s if r.get("holds") is False),
            "not_decided": sum(1 for r in r43s if r.get("holds") is None),
            "not_reached": sum(1 for r in r43s if r.get("holds") is None and str(r.get("reason", "")).startswith("not reached")),
            "numpy_1e13_information": C.numpy_1e13_counts(r43s),
            "two_path": {"search_coverage": cover_note, "checked_in_this_step": int(n_two_path_here)},
            "family_d_injection": ck.extra.get("family_d_injection"),
            "reevaluation_differs_from_the_search (information)": dict(disagree),
            "passes_not_candidates": passes.counts(), "code_fingerprint": code_fp(),
            "adopted_from_an_earlier_run": ck.extra.get("adopted_from_an_earlier_run"),
            "certificate_seconds_of_earlier_runs": ck.extra.get("r43_seconds_of_earlier_runs"),
            "runs": ck.extra.get("runs"), "written_utc": S4._now(), "items": items}


# ----------------------------------------------------------------------------
# R4.4
# ----------------------------------------------------------------------------

def mem_available_bytes(meminfo_text=None):
    """MemAvailable of /proc/meminfo in bytes (or of the given text, for the self-checks); else the free physical
    pages times the page size; None when neither can be read."""
    text = meminfo_text
    if text is None:
        try:
            with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as f:
                text = f.read()
        except OSError:
            text = None
    if text:
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "MemAvailable:":
                try:
                    v = int(parts[1])
                except ValueError:
                    break
                unit = parts[2].lower() if len(parts) > 2 else "b"
                return v * (1024 if unit == "kb" else 1)
    if meminfo_text is not None:
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def max_events_from_memory(available_bytes):
    """PLAN_SESION_4.md section 3: R4.4 up to 24 events when the memory allows the subset table (about 0.7 GB at
    24 events), else 20.  The condition used: available memory >= R44_MEMORY_NEEDED_BYTES (4 x 0.7 GB)."""
    holds = available_bytes is not None and int(available_bytes) >= int(R44_MEMORY_NEEDED_BYTES)
    me = R44_MAX_EVENTS_HIGH if holds else R44_MAX_EVENTS_LOW
    return me, {"max_events": me, "memory_available_bytes": available_bytes,
                "memory_needed_bytes": int(R44_MEMORY_NEEDED_BYTES),
                "table_peak_bytes_at_24_events": int(R44_TABLE_PEAK_BYTES_24), "condition_holds": bool(holds),
                "condition": "memory available (MemAvailable of /proc/meminfo) >= %d x the subset table's peak at 24 "
                             "events (about 0.7 GB, PLAN_SESION_4.md section 3); else 20 events"
                             % (R44_MEMORY_FACTOR,)}


def r44_one(oracle, dets, obs, pre_L, residual):
    """R4.4 for one hit at the oracle's p: exact_matching.r44_verdict as it is, the fields s3_common.r44 keeps, and
    the cross-check with PyMatching (information) only when both symptoms have at most CROSSCHECK_MAX_EVENTS
    events."""
    v = em.r44_verdict(oracle, dets, int(obs), int(pre_L), residual)
    out = dict((k, v.get(k)) for k in C._R44_KEEP)
    out["max_events"] = int(oracle.max_events)
    ns, nsp = int(v.get("n_events_s") or 0), int(v.get("n_events_sp") or 0)
    if max(ns, nsp) > CROSSCHECK_MAX_EVENTS:
        out["crosscheck_information"] = {"skipped": "more than %d events (information only; it would repeat the "
                                                    "dynamic programme)" % (CROSSCHECK_MAX_EVENTS,)}
        return out
    try:
        x1 = em.crosscheck_pymatching(oracle, dets)
        x2 = em.crosscheck_pymatching(oracle, residual)
        keep = ("classes_agree", "weight_agrees", "pm_class", "pm_weight", "edges_boundary_is_the_symptom",
                "edges_parity_is_pm_class")
        out["crosscheck_information"] = {"s": dict((a, x1.get(a)) for a in keep),
                                         "s_prime": dict((a, x2.get(a)) for a in keep)}
    except Exception as exc:
        out["crosscheck_information"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    return out


def _dense(events, n):
    a = np.zeros(int(n), dtype=np.uint8)
    for e in events:
        a[int(e)] = 1
    return a


def run_r44(out, states, hits_by_basis, passes, max_events, memory_info=None, time_limit_min=0.0, net_loader=None,
            restart=False, clock=None, prior_dir=None):
    """R4.4 at each p on every hit, in rule 4's order, within the step's time limit.  The re-evaluation of a hit comes
    from R4.3's results (r43_results.json) when R4.3 reached it; otherwise my copy is run here (net_loader() gives
    the network; passes counted apart).  prior_dir: session4_prior/ (an earlier run's r44_checkpoint.json is adopted
    when it fits).  Returns (exit code, results dict): 0 when the step ended (hits not reached are 'not decided',
    said in 'cut'), 6 on a signal; an oracle that refuses its graph raises Rule4Defect."""
    rdir = os.path.join(out, RULE4_DIR)
    os.makedirs(rdir, exist_ok=True)
    clock = clock if clock is not None else C.Clock(time_limit_min)
    order = ordered_hits(hits_by_basis)
    # as R4.3: the hits are not in the fingerprint; every item is used again only for the same members
    fp = C.fingerprint(step="s4_r44", code=code_fp(), max_events=int(max_events))
    adopted = None if restart else adopt_prior_checkpoint(os.path.join(rdir, R44_CKPT), fp, prior_dir)
    if adopted:
        log("R4.4: %s" % (adopted,))
    ck = C.Checkpoint(os.path.join(rdir, R44_CKPT), fp, restart=restart)
    if adopted and ck.resumed:
        ck.extra.setdefault("adopted_from_an_earlier_run", []).append(adopted)
    ck.extra.setdefault("runs", []).append({"started_utc": S4._now(), "time_limit_min": float(time_limit_min or 0.0),
                                            "max_events": int(max_events), "memory": memory_info,
                                            "hits": hits_fingerprint(order), "n_hits": len(order)})
    r43_path = os.path.join(rdir, R43_FILE)
    reevals = {}
    if os.path.isfile(r43_path):
        for e in read_json(r43_path).get("items") or []:
            if e.get("reevaluation"):
                reevals[e["id"]] = e["reevaluation"]
    by_id = dict((hit_id(h), h) for h in order)

    def reevaluation_of(hid):
        """R4.3's re-evaluation of the hit, or this step's, when it was made for the hit's members."""
        for rec in (reevals.get(hid), (ck.extra.get("reevaluations_here") or {}).get(hid)):
            if rec is not None and [int(m) for m in (rec.get("members") or [])] == _members(by_id[hid]):
                return rec
        return None
    oracles = {}
    cut = None
    n_here = int(ck.extra.get("reevaluated_here", 0))
    t_step = time.time()

    def oracle(b, p):
        key = (b, S4.pk(p))
        if key not in oracles:
            st = states[b]
            t0 = time.time()
            try:
                o = em.MatchingOracle.from_circuit(st.circuits[float(p)], name="d%d_%s_p%s" % (st.d, b, S4.pk(p)),
                                                   max_events=int(max_events))
            except AssertionError as exc:
                raise Rule4Defect("R4.4 oracle d=%d basis %s p=%s refused its graph: %s" % (st.d, b, S4.pk(p),
                                                                                            str(exc)[:2000]))
            oracles[key] = o
            log("R4.4 oracle d=%d basis %s p=%s: %d edges, rebuild check %s, %s, rho %.3g, max events %d (%.1f s)"
                % (st.d, b, S4.pk(p), o.graph.n_edges, (o.dem_check or {}).get("ok"), o.discretisation["delta_source"],
                   o.rho, o.max_events, time.time() - t0))
        return oracles[key]

    try:
        for i, h in enumerate(order):
            hid = hit_id(h)
            b = str(h["basis"])
            st = states[b]
            todo = [p for p in st.ps if _stored(ck, "r44:%s:%s" % (hid, S4.pk(p)), h) is None]
            if not todo:
                continue
            if clock.remaining_min() < R44_STEP_RESERVE_MIN:
                cut = "less than %g min were left of the step's time limit (%g min)" % (R44_STEP_RESERVE_MIN, clock.limit)
                break
            rec = reevaluation_of(hid)
            if rec is None:
                if net_loader is None:
                    raise RuntimeError("hit %s has no re-evaluation and no network was given" % (hid,))
                clock.check_signal()
                chunk = [g for g in order[i:] if str(g["basis"]) == b and reevaluation_of(hit_id(g)) is None][:REEVAL_CHUNK]
                _ev, recs = reevaluate(net_loader(), st, chunk, passes)
                here = ck.extra.setdefault("reevaluations_here", {})
                for g, r in zip(chunk, recs):
                    here[hit_id(g)] = r
                n_here += len(chunk)
                ck.extra["reevaluated_here"] = n_here
                rec = here[hid]
            dets = _dense(rec["events_s"], st.ndet)
            resid = _dense(rec["events_sp"], st.ndet)
            stop_now = False
            for p in todo:
                if clock.remaining_min() < R44_STEP_RESERVE_MIN:
                    cut = "less than %g min were left of the step's time limit (%g min)" % (R44_STEP_RESERVE_MIN,
                                                                                            clock.limit)
                    stop_now = True
                    break
                clock.check_signal()
                t0 = time.time()
                v = r44_one(oracle(b, p), dets, rec["obs"], rec["pre_L"], resid)
                v["seconds"] = time.time() - t0
                v["members"] = _members(h)
                ck.items["r44:%s:%s" % (hid, S4.pk(p))] = v
                ck.maybe_save()
            if stop_now:
                break
    except C.Stop as exc:
        ck.save()
        passes.save()
        res = _r44_results(order, states, ck, max_events, memory_info, "stopped by a %s: %s" % (exc.kind, exc.reason),
                           oracles, passes, False, time.time() - t_step)
        write_json(os.path.join(rdir, R44_FILE), res)
        return EXIT_NOT_FINISHED, res
    ck.save()
    passes.save()
    res = _r44_results(order, states, ck, max_events, memory_info, cut, oracles, passes, True, time.time() - t_step)
    write_json(os.path.join(rdir, R44_FILE), res)
    log("R4.4: %d (hit, p): holds %d, does not hold %d, not decided %d (more than %d events %d, not reached %d)%s"
        % (res["n_hit_p"], res["holds"], res["does_not_hold"], res["not_decided"], int(max_events),
           res["not_decided_more_events"], res["not_reached"], "" if not cut else "; CUT: " + cut))
    return EXIT_OK, res


def _r44_results(order, states, ck, max_events, memory_info, cut, oracles, passes, step_ended, step_seconds):
    items = {}
    n = holds = fails = more = unreached = 0
    for h in order:
        hid = hit_id(h)
        per = {}
        for p in states[str(h["basis"])].ps:
            q = S4.pk(p)
            n += 1
            v = _stored(ck, "r44:%s:%s" % (hid, q), h)
            if v is None:
                v = {"holds": None, "decided": False,
                     "reason": "not reached: %s" % (cut or "R4.4's step did not get to it",)}
                unreached += 1
            elif v.get("decided") and v.get("holds") is True:
                holds += 1
            elif v.get("decided") and v.get("holds") is False:
                fails += 1
            else:
                more += 1
            per[q] = v
        items[hid] = per
    return {"step": "r44", "plan": "PLAN_SESION_4.md section 3, R4.4 (exact class weights, PyMatching's discretisation "
                                   "bound), in R4.3's order", "order": ORDER_TEXT,
            "complete": bool(step_ended and unreached == 0), "step_ended": bool(step_ended), "cut": cut,
            "max_events": int(max_events), "memory": memory_info, "n_hits": len(order), "n_hit_p": n,
            "holds": holds, "does_not_hold": fails, "not_decided": more + unreached, "not_decided_more_events": more,
            "not_reached": unreached, "step_seconds": float(step_seconds),
            "reevaluated_in_this_step": int(ck.extra.get("reevaluated_here", 0)),
            "oracles": dict(("%s_p%s" % k, {"discretisation": o.discretisation,
                                            "dem_check_ok": (o.dem_check or {}).get("ok"),
                                            "n_edges": o.graph.n_edges}) for k, o in sorted(oracles.items())),
            "passes_not_candidates": passes.counts(), "code_fingerprint": code_fp(), "runs": ck.extra.get("runs"),
            "adopted_from_an_earlier_run": ck.extra.get("adopted_from_an_earlier_run"),
            "written_utc": S4._now(), "items": items}
