#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_rule4.py -- rule 4 on the hits of session 6 (PLAN_SESION_6.md section 4, second text of 2026-11-22, written before
anything of it ran): R4.3 and R4.4 on the ONE list that the search wrote at d' = 17 (per basis the first 128 hits by
number of faults, then record).  R4.2 (NVIDIA's module on the hits) is run by vm/run_session6.sh and read by
s6_summary.py.  Nothing from NVIDIA is imported here.  It uses session 5's s5b_rule4.py and session 4's s4_rule4.py
as they are (the states without the dense table, my copy on one hit, the two-path check, R4.4 on one (hit, p)) and
session 3's certificate (s3_common.r43, certify_interval.py, exact_matching.py).

WHAT IS DONE, AND IN WHICH ORDER
  * Both steps take the hits by number of faults and, inside one number of faults, 25 from X then 25 from Z in turn,
    each in the order of its list; a basis with none left at that size is skipped (s6_core.alternating_order).
  * R4.3 (120 minutes in all: its budget and its step limit), for each hit in that order:
      - the two-path check when the search's own check did not cover the hit (a failure is a defect);
      - ONE re-evaluation by my copy in double precision, counted in the ledger BEFORE it is made; it must give the
        search's symptom weight and observable flip (else a defect);
      - s3_common.r43, unchanged: the rigorous interval certificate (MPFR through gmpy2 pinned 2.2.1; the mpmath
        fallback otherwise) and the 1e-13 version as information: two interval passes, counted in the ledger;
      - THE CHECKPOINT IS WRITTEN AFTER EVERY HIT (plan section 4), and once before the passes of a hit are counted,
        with the number of certificates STARTED for that hit: after a restart of the process (R4.3's memory guard),
        the certificate that was cut is known to be a repeat.
    The passes of a first certificate of a hit are what the plan's rows foresee ('rule4_reevaluation', 'r43_passes').
    The passes of a certificate made AGAIN come from what the rows of the search left unused, never from the
    reserves; if nothing is left there, the hit is 'not decided' (counted) (plan section 7 d;
    s6_ledger.Ledger6.certificate_uses).  Hits not reached are 'not decided' (counted).  A certificate that R4.3's
    budget cut is not kept as decided or as final: the one further run of plan section 5 may make it.
  * R4.4 (40 minutes): exact_matching.r44_verdict at each p on every hit of the list, up to 24 events when the memory
    allows (else 20), with session 4's r44_one; THEN, after every certificate (r44_results.json is on disk first),
    the comparison with the matcher's guarantee W_min / 2 on the part of the graph that carries the observable, BY
    PART A's MODULE ONLY (s5a_radius.w_min_and_verdict): without that module the step is refused (session 5 fell
    back on another definition of W_min; session 6 does not).  A (hit, p) whose raw or residual syndrome has more
    events than the limit, or that is not reached, is 'not decided'.

FILES (in <out>/rule4/): r43_results.json, r44_results.json (strict JSON), r43_checkpoint.json, r44_checkpoint.json,
r43_starts.json (session4.record_r43_start), DEFECT_r43.json / DEFECT_r44.json when a defect stops the step.
"""
from __future__ import annotations

import collections
import os
import time

import s5b_rule4 as R         # first: search5 / screen_torch set CUBLAS_WORKSPACE_CONFIG before cuBLAS is initialised
import numpy as np  # noqa: F401  (the modules below need it)

import circuit
import exact_matching as em
import pipeline
import s3_common as C
import s4_rule4 as R4
import s6_core as K
import search4 as S4
from _util import code_fingerprint, log, read_json

R43_STEP_RESERVE_MIN = 3.0              # no certificate started with less than this left of R4.3's step limit
R44_STEP_RESERVE_MIN = 0.5              # no (hit, p) started with less than this left of R4.4's step limit
RULE4_DIR = R4.RULE4_DIR
R43_FILE, R44_FILE, R43_CKPT, R44_CKPT = R4.R43_FILE, R4.R44_FILE, R4.R43_CKPT, R4.R44_CKPT
ORDER_TEXT = ("by number of faults and, inside one number of faults, 25 from X then 25 from Z in turn, each in the "
              "order of its list (number of faults, then the record of the search); a basis with none left at that size "
              "is skipped")
NO_PASS_LEFT = ("not decided: no pass is left for it in the rows of the plan's table (a pass that no row foresees comes "
                "from what the rows of the search left unused, never from the reserves; PLAN_SESION_6.md section 7 d)")
A2_NOT_REACHED = R.A2_NOT_REACHED
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 5, 6

Rule4Defect = R4.Rule4Defect
write_json = K.write_json_strict


def code_fp_r43():
    """What computes a certificate of R4.3: the numerical sources, certify_interval.py, s3_common.py (r43) and
    s5b_rule4.py (the states, my copy on one hit).  Not this file: it orders the hits and counts the passes, and every
    stored certificate is used again only for the same members."""
    return code_fingerprint(extra=("certify_interval.py", "s3_common.py", "s5b_rule4.py"))


def code_fp_r44():
    """What computes R4.4 and the comparison with the matcher's guarantee: exact_matching.py, s4_rule4.py (r44_one)
    and part A's s5a_radius.py."""
    return code_fingerprint(extra=("exact_matching.py", "s3_common.py", "s4_rule4.py", "s5a_radius.py"))


# ----------------------------------------------------------------------------
# the list, read from the search's files
# ----------------------------------------------------------------------------

def load_list(out, d=K.D, limit=K.LIST_LIMIT, chunk=K.ORDER_CHUNK):
    """({basis: the list of that basis}, the hits in the order of R4.3 and R4.4, the search's summary or {}) from the
    files the search wrote (<out>/search_d<d>/<tag>_list.json; without that file the lists are empty).  The order is
    computed again here and must be the one the search wrote (else Rule4Defect)."""
    sd, tag = K.search_dir(out, d), K.search_tag(d)
    lp = os.path.join(sd, "%s_list.json" % (tag,))
    lists = dict((b, []) for b in K.BASES)
    order = []
    if os.path.isfile(lp):
        lf = read_json(lp)
        per = lf.get("per_basis") or {}
        lists = dict((b, K.first_hits(list(per.get(b) or []), int(lf.get("limit") or limit))) for b in K.BASES)
        order = K.alternating_order(lists, int(lf.get("chunk") or chunk))
        if lf.get("order") is not None and [K.hit_id(d, h) for h in order] != list(lf["order"]):
            raise Rule4Defect("the order of the list computed here is not the order that the search wrote in %s" % (lp,))
    try:
        search = read_json(os.path.join(sd, "%s_summary.json" % (tag,)))
    except (OSError, ValueError):
        search = {}
    return lists, order, search


def require_radius(radius=None):
    """Part A's module for the matcher's guarantee, or s6_core.Refused: the comparison is made by that module only
    (plan sections 0 and 4)."""
    ext = radius if radius is not None else R.radius_backend()
    if ext is None or not all(callable(getattr(ext, n, None)) for n in K.RADIUS_NEEDS):
        raise K.Refused("src/%s.py is not present, or does not offer %s: the comparison with the matcher's guarantee is "
                        "made by part A's module only; the session refuses to start without it (PLAN_SESION_6.md "
                        "sections 0 and 4)" % (K.RADIUS_MODULE, ", ".join(K.RADIUS_NEEDS)))
    return ext


# ----------------------------------------------------------------------------
# R4.3
# ----------------------------------------------------------------------------

def run_r43(out, net, order, search, ledger, passes, d=K.D, time_limit_min=0.0, budget_min=K.R43_BUDGET_MIN,
            restart=False, clock=None, prior_dir=None, check_pins=True, model_key="fast", states=None):
    """R4.3 on the hits of the list in the order `order` (load_list).  Returns (exit code, results): 0 when the step
    ended (also when its time limit or its budget left hits 'not reached', said in 'cut'); 6 on a signal or on the
    memory guard (the checkpoint is written); Rule4Defect and s3_common.CertificateDefect propagate."""
    rdir = os.path.join(out, RULE4_DIR)
    os.makedirs(rdir, exist_ok=True)
    clock = clock if clock is not None else C.Clock(time_limit_min)
    n_list = len(order)
    fp = C.fingerprint(step="s6_r43", code=code_fp_r43(), weights=str(getattr(net, "sha256", None)), model=model_key)
    adopted = None if restart else R4.adopt_prior_checkpoint(os.path.join(rdir, R43_CKPT), fp, prior_dir)
    if adopted:
        log("R4.3: %s" % (adopted,))
    ck = C.Checkpoint(os.path.join(rdir, R43_CKPT), fp, restart=restart)
    if adopted and ck.resumed:
        # a new run of the session has its own 120 minutes: the earlier run's seconds are kept apart
        ck.extra.setdefault("adopted_from_an_earlier_run", []).append(adopted)
        ck.extra["r43_seconds_of_earlier_runs"] = (float(ck.extra.get("r43_seconds_of_earlier_runs", 0.0))
                                                   + float(ck.extra.get("r43_seconds", 0.0)))
        ck.extra["r43_seconds"] = 0.0
    backend = C.r43_backend()
    cov2, _covd = R.coverage({int(d): order}, {int(d): search or {}})
    states = states if states is not None else R.States({int(d): search or {}}, check_pins=check_pins)
    spent = float(ck.extra.get("r43_seconds", 0.0))
    ck.extra.setdefault("runs", []).append({"started_utc": S4._now(), "time_limit_min": float(time_limit_min or 0.0),
                                            "budget_min": float(budget_min), "n_hits": n_list})
    started = ck.extra.setdefault("started", {})          # {hit: certificates STARTED for it}, written before its passes
    reevals = ck.extra.setdefault("reevaluations", {})    # the re-evaluation of a hit whose certificate was cut
    cut = None
    t_step = time.time()
    try:
        if backend is None and order:
            cut = "no rigorous library for tanh could be used: every R4.3 is 'not decided'"
        for i, h in enumerate(order if backend is not None else []):
            hid = K.hit_id(d, h)
            if R._stored(ck, "r43:" + hid, h) is not None:
                continue
            if spent >= 60.0 * float(budget_min):
                cut = "R4.3's budget of %g min is used (%.0f s of certificates)" % (float(budget_min), spent)
                break
            if clock.remaining_min() < R43_STEP_RESERVE_MIN:
                cut = ("less than %g min were left of the step's time limit (%g min) after %.0f s of certificates"
                       % (R43_STEP_RESERVE_MIN, clock.limit, spent))
                break
            repeat = int(started.get(hid, 0)) > 0
            uses = ledger.certificate_uses(n_list, repeat)
            if uses is None:
                ck.items["r43:" + hid] = {"members": R._members(h), "reevaluation": reevals.get(hid), "two_path": None,
                                          "order_index": i, "no_pass_left": True, "repeat": bool(repeat),
                                          "r43": {"holds": None, C.R43_INFO_KEY: None, "reason": NO_PASS_LEFT}}
                ck.extra["no_pass_left"] = int(ck.extra.get("no_pass_left", 0)) + 1
                ck.save()
                continue
            clock.check_signal()
            st = states.get(d, str(h["basis"]))
            tp = "the search's check"
            if hid not in cov2:
                R.two_paths_one(st, h, hid)
                tp = "this step"
                ck.extra["two_path_checked_here"] = int(ck.extra.get("two_path_checked_here", 0)) + 1
            started[hid] = int(started.get(hid, 0)) + 1
            if repeat:
                ck.extra["certificates_made_again"] = int(ck.extra.get("certificates_made_again", 0)) + 1
            ck.save()                                     # on disk BEFORE the passes of this certificate are counted
            ev, rec = R.reevaluate(net, st, h, ledger.sub(uses[0]), hid)
            reevals[hid] = rec
            t0 = time.time()
            try:
                r = C.r43(model_key, st, ev, 0, ledger.sub(uses[1]), clock=clock,
                          budget_left_s=60.0 * float(budget_min) - spent)
            except C.Stop as exc:
                spent += time.time() - t0
                ck.extra["r43_seconds"] = spent
                if exc.kind != "time":
                    raise
                cut = "the step's time limit was reached inside a certificate (%s) after %.0f s of certificates" % (
                    exc.reason, spent)
                break
            spent += time.time() - t0
            ck.extra["r43_seconds"] = spent
            if r.get("holds") is None:
                # the certificate did not end (R4.3's budget ran out inside it): it is NOT kept as an item, so that
                # the one further run of plan section 5 can make it (as a repeat)
                ck.extra.setdefault("undecided", {})[hid] = {"members": R._members(h), "reason": r.get("reason")}
                ck.save()
                cut = "a certificate was not decided: %s" % (r.get("reason"),)
                break
            ck.items["r43:" + hid] = {"members": R._members(h), "r43": r, "reevaluation": rec, "two_path": tp,
                                      "order_index": i, "uses": list(uses), "repeat": bool(repeat),
                                      "seconds": time.time() - t0}
            reevals.pop(hid, None)
            (ck.extra.get("undecided") or {}).pop(hid, None)
            ck.save()                                     # plan section 4: a checkpoint after every hit
    except C.Stop as exc:
        ck.save()
        passes.save()
        res = _r43_results(order, d, ck, budget_min, spent, "stopped by a %s: %s" % (exc.kind, exc.reason), ledger,
                           complete_step=False, step_seconds=time.time() - t_step)
        write_json(os.path.join(rdir, R43_FILE), res)
        log("R4.3 stopped (%s); the checkpoint is written" % (exc.reason,))
        return EXIT_NOT_FINISHED, res
    ck.extra["last_cut"] = cut
    ck.save()
    passes.save()
    res = _r43_results(order, d, ck, budget_min, spent, cut, ledger, complete_step=True, step_seconds=time.time() - t_step)
    write_json(os.path.join(rdir, R43_FILE), res)
    log("R4.3: %d hits on the list; certified %d, failed %d, not decided %d (not reached %d, no pass left %d); %.0f s of "
        "certificates%s; rigorous library: %s"
        % (res["n_hits"], res["certified"], res["failed"], res["not_decided"], res["not_reached"], res["no_pass_left"],
           spent, "" if not cut else "; CUT: " + cut, getattr(backend, "name", None)))
    return EXIT_OK, res


def _r43_results(order, d, ck, budget_min, spent, cut, ledger, complete_step, step_seconds):
    items = []
    disagree = collections.Counter()
    by_size = {}
    secs = []
    reevals = ck.extra.get("reevaluations") or {}
    undecided = ck.extra.get("undecided") or {}
    for i, h in enumerate(order):
        hid = K.hit_id(d, h)
        it = R._stored(ck, "r43:" + hid, h)
        e = {"id": hid, "distance": int(d), "basis": h["basis"], "record": int(h["record"]), "family": h["family"],
             "n_faults": int(h["n_faults"]), "members": [int(m) for m in h["members"]], "order_index": i}
        if it is None:
            why = (undecided.get(hid) or {}).get("reason")
            e["r43"] = {"holds": None, C.R43_INFO_KEY: None,
                        "reason": "not reached: %s" % (why or cut or "the step did not get to it",)}
            rec = reevals.get(hid)
            e["reevaluation"] = rec if (rec and [int(m) for m in (rec.get("members") or [])] == R._members(h)) else None
            e["two_path"] = None
        else:
            e.update({"r43": it["r43"], "reevaluation": it.get("reevaluation"), "two_path": it.get("two_path"),
                      "uses": it.get("uses"), "repeat": it.get("repeat")})
            for k, v in ((it.get("reevaluation") or {}).get("agrees_with_the_search") or {}).items():
                if v is False:
                    disagree[k] += 1
            if it.get("seconds") is not None:
                secs.append(float(it["seconds"]))
        v = e["r43"].get("holds")
        c = by_size.setdefault(str(int(h["n_faults"])), {"certified": 0, "failed": 0, "not_decided": 0})
        c["certified" if v is True else ("failed" if v is False else "not_decided")] += 1
        items.append(e)
    r43s = [e["r43"] for e in items]
    return {"step": "r43", "plan": "PLAN_SESION_6.md section 4, R4.3 (the rigorous certificate of session 3)",
            "complete": bool(complete_step and all(e["r43"].get("holds") is not None for e in items)),
            "step_ended": bool(complete_step), "order": ORDER_TEXT, "backend": C.r43_backend_info(),
            "gmpy2_pin": C.GMPY2_PIN, "budget_min": float(budget_min), "certificate_seconds": float(spent),
            "step_seconds": float(step_seconds), "cut": cut, "n_hits": len(items),
            "certified": sum(1 for r in r43s if r.get("holds") is True),
            "failed": sum(1 for r in r43s if r.get("holds") is False),
            "not_decided": sum(1 for r in r43s if r.get("holds") is None),
            "not_reached": sum(1 for r in r43s if r.get("holds") is None and str(r.get("reason", "")).startswith("not reached")),
            "no_pass_left": sum(1 for r in r43s if r.get("holds") is None and r.get("reason") == NO_PASS_LEFT),
            "certificates_made_again": int(ck.extra.get("certificates_made_again", 0)),
            "started": dict(ck.extra.get("started") or {}), "by_number_of_faults": by_size,
            "seconds_per_certificate": {"n": len(secs), "mean": (sum(secs) / len(secs)) if secs else None,
                                        "max": max(secs) if secs else None},
            "numpy_1e13_information": C.numpy_1e13_counts(r43s),
            "checks_on_every_hit": {"two_path_checked_in_this_step": int(ck.extra.get("two_path_checked_here", 0))},
            "reevaluation_differs_from_the_search (information)": dict(disagree),
            "reevaluations_without_a_certificate": dict(reevals),
            "ledger": {"total_counted": ledger.total(), "counted_by_session_6": ledger.session_total(),
                       "by_use": dict(ledger.d["by_use"]), "left_of_the_rows_of_the_search": ledger.search_side_room()},
            "code_fingerprint": code_fp_r43(), "adopted_from_an_earlier_run": ck.extra.get("adopted_from_an_earlier_run"),
            "certificate_seconds_of_earlier_runs": ck.extra.get("r43_seconds_of_earlier_runs"),
            "runs": ck.extra.get("runs"), "written_utc": S4._now(), "items": items}


# ----------------------------------------------------------------------------
# R4.4, with the matcher's guarantee after the certificates
# ----------------------------------------------------------------------------

def default_oracle_factory(states, d, max_events, ext):
    """(basis, p) -> (the exact-matching oracle of the search's circuit, the number of components of the decomposed
    model joining X-type and Z-type detectors, the mask of the detectors that carry the observable or None)."""

    def make(b, p):
        circ = states.circuit_at(d, b, p)
        try:
            matcher, dem = pipeline.build_matcher(circ)                 # as exact_matching.MatchingOracle.from_circuit
            o = em.MatchingOracle(matcher, dem=dem, num_detectors=circ.num_detectors,
                                  name="d%d_%s_p%s" % (int(d), b, K.pk(p)), max_events=int(max_events))
        except AssertionError as exc:
            raise Rule4Defect("R4.4 oracle d'=%d basis %s p=%s refused its graph: %s" % (int(d), b, K.pk(p), str(exc)[:2000]))
        layout = circuit.detector_layout(int(d), int(d), b)
        cross, _stats = ext.cross_type_components(dem, layout)
        return o, int(cross), (ext.carrier_mask(layout, b) if int(cross) == 0 else None)

    return make


def run_r44(out, order, search, ledger, passes, max_events, d=K.D, memory_info=None, time_limit_min=0.0,
            net_loader=None, restart=False, clock=None, prior_dir=None, check_pins=True, states=None, radius=None,
            oracle_factory=None, ps=K.PS):
    """R4.4 at each p on every hit of the list, in the order `order`, within the step's time limit; THEN, with the
    same oracles and in the same order, the comparison with the matcher's guarantee for every (hit, p) the step
    decided (r44_results.json is written before any of it; one that cannot be started inside the limit is the outcome
    'A2 not reached inside R4.4's limit').  The re-evaluation of a hit comes from R4.3's results when R4.3 made it;
    otherwise my copy is run here (net_loader() gives the network; the pass is counted in the ledger first, and when
    no pass is left the hit is 'not decided').  Returns (exit code, results): 0 when the step ended, 6 on a signal.
    Raises s6_core.Refused without part A's module."""
    ext = require_radius(radius)
    rdir = os.path.join(out, RULE4_DIR)
    os.makedirs(rdir, exist_ok=True)
    clock = clock if clock is not None else C.Clock(time_limit_min)
    n_list = len(order)
    a2_backend = "%s.w_min_and_verdict (part A's module)" % (K.RADIUS_MODULE,)
    fp = C.fingerprint(step="s6_r44", code=code_fp_r44(), max_events=int(max_events), a2=a2_backend)
    adopted = None if restart else R4.adopt_prior_checkpoint(os.path.join(rdir, R44_CKPT), fp, prior_dir)
    if adopted:
        log("R4.4: %s" % (adopted,))
    ck = C.Checkpoint(os.path.join(rdir, R44_CKPT), fp, restart=restart)
    if adopted and ck.resumed:
        ck.extra.setdefault("adopted_from_an_earlier_run", []).append(adopted)
    ck.extra.setdefault("runs", []).append({"started_utc": S4._now(), "time_limit_min": float(time_limit_min or 0.0),
                                            "max_events": int(max_events), "memory": memory_info, "n_hits": n_list})
    states = states if states is not None else R.States({int(d): search or {}}, check_pins=check_pins)
    make_oracle = oracle_factory if oracle_factory is not None else default_oracle_factory(states, d, max_events, ext)
    reevals, started43 = {}, {}
    r43_path = os.path.join(rdir, R43_FILE)
    if os.path.isfile(r43_path):
        r43 = read_json(r43_path)
        for e in r43.get("items") or []:
            if e.get("reevaluation"):
                reevals[e["id"]] = e["reevaluation"]
        for hid, rec in (r43.get("reevaluations_without_a_certificate") or {}).items():
            reevals.setdefault(hid, rec)
        started43 = dict((str(k), int(v)) for k, v in (r43.get("started") or {}).items())
    by_id = dict((K.hit_id(d, h), h) for h in order)
    pkeys = [K.pk(p) for p in ps]

    def reevaluation_of(hid):
        for rec in (reevals.get(hid), (ck.extra.get("reevaluations_here") or {}).get(hid)):
            if rec is not None and [int(m) for m in (rec.get("members") or [])] == R._members(by_id[hid]):
                return rec
        return None

    oracles, radii = {}, {}

    def oracle(b, p):
        key = (b, K.pk(p))
        if key not in oracles:
            t0 = time.time()
            o, cross, carrier = make_oracle(b, p)
            oracles[key] = o
            radii[key] = {"info": {"backend": a2_backend, "w_min": None, "w_min_edges": None,
                                   "components_joining_X_and_Z_detectors": int(cross),
                                   "restricted_weights": int(cross) == 0}, "carrier": carrier}
            ck.extra.setdefault("radius", {})["d%d_%s_p%s" % (int(d), b, K.pk(p))] = radii[key]["info"]
            log("R4.4 oracle d'=%d basis %s p=%s: %d edges, rebuild check %s, %s, max events %d; components joining X and "
                "Z detectors %s (%.1f s)"
                % (int(d), b, K.pk(p), o.graph.n_edges, (o.dem_check or {}).get("ok"), o.discretisation["delta_source"],
                   o.max_events, cross, time.time() - t0))
        return oracles[key], radii[key]

    def a2_one(o, rad, v):
        """The matcher's guarantee for one decided (hit, p), from what R4.4 kept of it (the events of the raw
        syndrome, the true flip), by part A's function."""
        a2 = dict(ext.w_min_and_verdict(o, v["events_s"], v["obs"], carrier=rad["carrier"]))
        wi = ext.w_min_of(o)
        rad["info"].update({"w_min": wi.get("w_min"), "w_min_edges": wi.get("boundary_path_edges"),
                            "boundary_path_weight": wi.get("boundary_path_weight"), "attained_by": wi.get("attained_by")})
        a2["components_joining_X_and_Z_detectors"] = rad["info"]["components_joining_X_and_Z_detectors"]
        a2.setdefault("verdict", None)
        return a2

    cut = None
    t_step = time.time()

    def write_results(cut_text, ended):
        res = _r44_results(order, d, pkeys, ck, max_events, memory_info, cut_text, oracles, a2_backend, ended,
                           time.time() - t_step)
        write_json(os.path.join(rdir, R44_FILE), res)
        return res

    nd = int(d) * (int(d) * int(d) - 1)                                # 2 T h detectors at T = d
    try:
        # ---- first: the certificates, in the order of the list ---------------------------------------------------
        for h in order:
            hid = K.hit_id(d, h)
            b = str(h["basis"])
            todo = [p for p in ps if R._stored(ck, "r44:%s:%s" % (hid, K.pk(p)), h) is None]
            if not todo:
                continue
            if clock.remaining_min() < R44_STEP_RESERVE_MIN:
                cut = "less than %g min were left of the step's time limit (%g min)" % (R44_STEP_RESERVE_MIN, clock.limit)
                break
            rec = reevaluation_of(hid)
            if rec is None:
                if net_loader is None:
                    raise RuntimeError("hit %s has no re-evaluation and no network was given" % (hid,))
                use = ledger.reevaluation_use(n_list, int(started43.get(hid, 0)) > 0)
                if use is None:
                    ck.extra.setdefault("no_pass_left", {})[hid] = NO_PASS_LEFT
                    continue
                clock.check_signal()
                _ev, rec = R.reevaluate(net_loader(), states.get(d, b), h, ledger.sub(use), hid)
                ck.extra.setdefault("reevaluations_here", {})[hid] = rec
                ck.extra["reevaluated_here"] = int(ck.extra.get("reevaluated_here", 0)) + 1
                ck.save()
            dets, resid = R4._dense(rec["events_s"], nd), R4._dense(rec["events_sp"], nd)
            stop_now = False
            for p in todo:
                if clock.remaining_min() < R44_STEP_RESERVE_MIN:
                    cut = "less than %g min were left of the step's time limit (%g min)" % (R44_STEP_RESERVE_MIN, clock.limit)
                    stop_now = True
                    break
                clock.check_signal()
                t0 = time.time()
                o, _rad = oracle(b, p)
                v = R4.r44_one(o, dets, rec["obs"], rec["pre_L"], resid)
                v["a2"] = None                                         # the guarantee comes after every certificate
                v["seconds"] = time.time() - t0
                v["members"] = R._members(h)
                ck.items["r44:%s:%s" % (hid, K.pk(p))] = v
                ck.maybe_save()
            if stop_now:
                break
        ck.save()
        passes.save()
        write_results(cut, True)                                       # on disk before any comparison with W_min / 2
        # ---- then: the matcher's guarantee for every (hit, p) decided, in the same order --------------------------
        for h in order:
            hid = K.hit_id(d, h)
            b = str(h["basis"])
            for p in ps:
                v = R._stored(ck, "r44:%s:%s" % (hid, K.pk(p)), h)
                if v is None or not v.get("decided"):
                    continue
                old = v.get("a2")
                if old is not None and old.get("reason") != A2_NOT_REACHED:
                    continue                                           # made by an earlier start
                clock.check_signal()
                left = clock.remaining_min()
                key = (b, K.pk(p))
                known = key in oracles and getattr(oracles[key], "_s5a_w_min", None) is not None
                if left < (R44_STEP_RESERVE_MIN if known else R.a2_min_left(d)):
                    v["a2"] = {"verdict": None, "reason": A2_NOT_REACHED}
                    continue
                t0 = time.time()
                try:
                    o, rad = oracle(b, p)
                    v["a2"] = a2_one(o, rad, v)
                except Rule4Defect:
                    raise
                except Exception as exc:
                    v["a2"] = {"verdict": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:500]),
                               "reason": "the guarantee could not be compared for this (hit, p); R4.4's verdict stands"}
                    log("R4.4: the comparison with the matcher's guarantee failed on %s p=%s: %r" % (hid, K.pk(p), exc))
                v["a2_seconds"] = time.time() - t0
                ck.maybe_save()
    except C.Stop as exc:
        ck.save()
        passes.save()
        res = write_results("stopped by a %s: %s" % (exc.kind, exc.reason), False)
        return EXIT_NOT_FINISHED, res
    ck.save()
    passes.save()
    res = write_results(cut, True)
    log("R4.4: %d (hit, p): holds %d, does not hold %d, not decided %d (more than %d events %d, not reached %d)%s; the "
        "matcher's guarantee: verdicts %s (not reached inside the limit: %d; errors: %d)"
        % (res["n_hit_p"], res["holds"], res["does_not_hold"], res["not_decided"], int(max_events),
           res["not_decided_more_events"], res["not_reached"], "" if not cut else "; CUT: " + cut,
           res["a2"]["verdicts"], res["a2"]["not_reached"], res["a2"]["errors"]))
    return EXIT_OK, res


def _r44_results(order, d, pkeys, ck, max_events, memory_info, cut, oracles, a2_backend, step_ended, step_seconds):
    items = {}
    n = holds = fails = more = unreached = 0
    a2v = collections.Counter()
    a2_not_reached = a2_errors = a2_missing = 0
    no_pass = ck.extra.get("no_pass_left") or {}
    for h in order:
        hid = K.hit_id(d, h)
        per = {}
        for q in pkeys:
            n += 1
            v = R._stored(ck, "r44:%s:%s" % (hid, q), h)
            if v is None:
                v = {"holds": None, "decided": False, "a2": None,
                     "reason": no_pass.get(hid) or "not reached: %s" % (cut or "R4.4's step did not get to it",)}
                unreached += 1
            elif v.get("decided") and v.get("holds") is True:
                holds += 1
            elif v.get("decided") and v.get("holds") is False:
                fails += 1
            else:
                more += 1
            if v.get("decided"):
                a2 = v.get("a2")
                if a2 is None:
                    a2_missing += 1                      # the step stopped before its second part reached it
                elif a2.get("reason") == A2_NOT_REACHED:
                    a2_not_reached += 1
                elif a2.get("error"):
                    a2_errors += 1
                else:
                    a2v[str(a2.get("verdict"))] += 1
            per[q] = v
        items[hid] = per
    return {"step": "r44", "plan": "PLAN_SESION_6.md section 4, R4.4 (exact class weights, PyMatching's discretisation "
                                   "bound), with the comparison with the matcher's guarantee W_min / 2 after the "
                                   "certificates, by part A's module only", "order": ORDER_TEXT,
            "complete": bool(step_ended and unreached == 0), "step_ended": bool(step_ended), "cut": cut,
            "max_events": int(max_events), "memory": memory_info, "n_hits": len(order), "n_hit_p": n,
            "holds": holds, "does_not_hold": fails, "not_decided": more + unreached, "not_decided_more_events": more,
            "not_reached": unreached, "no_pass_left": len(no_pass), "step_seconds": float(step_seconds),
            "reevaluated_in_this_step": int(ck.extra.get("reevaluated_here", 0)),
            "a2": {"backend": a2_backend, "verdicts": dict(a2v), "per_graph": ck.extra.get("radius") or {},
                   "errors": int(a2_errors), "not_reached": int(a2_not_reached + a2_missing),
                   "when": "after every certificate of the step, in the same order"},
            "oracles": dict(("%s_p%s" % k, {"discretisation": o.discretisation,
                                            "dem_check_ok": (o.dem_check or {}).get("ok"),
                                            "n_edges": o.graph.n_edges}) for k, o in sorted(oracles.items())),
            "code_fingerprint": code_fp_r44(), "runs": ck.extra.get("runs"),
            "adopted_from_an_earlier_run": ck.extra.get("adopted_from_an_earlier_run"),
            "written_utc": S4._now(), "items": items}
