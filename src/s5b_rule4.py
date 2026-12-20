#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5b_rule4.py -- rule 4 on the hits of PART B of session 5 (PLAN_SESION_5.md section 4 and, for A2, the last sentence
of section 1's A2; written 2026-11-21 before anything of it ran): R4.3 and R4.4 on the ONE list of hits that
search5.py wrote at d' = 13, 17 and 21 (per distance and basis the first 300 hits, fewest faults first, then
evaluation order).  R4.2 (NVIDIA's module on the hits) is run by vm/run_session5b.sh and read by s5b_summary.py.
Nothing from NVIDIA is imported here.  It extends session 4's s4_rule4.py (imported, unchanged).

WHAT IS DONE, AND IN WHICH ORDER
  * Both steps go through the list by distance 21, 17, 13 in rotation, 25 hits at a time (both bases together, in the
    order of the list); a distance with fewer left gives what it has and is then skipped (s5b_core.rotation_schedule).
  * R4.3 (90 minutes in all: its budget and its step limit), for each hit in that order:
      - the two-path check (circuit.verify_two_paths) when the search's own check did not cover the hit, and, for a
        hit of family D', family D's fault-injection check (search4.check_placement) when the search's did not: both
        are made on EVERY hit of the list (plan sections 2 and 3); a failure is a defect, the session stops;
      - ONE re-evaluation by my copy in double precision, counted in the ledger of rule 3 BEFORE it is made (use
        rule4_reevaluation_d<d>); it must give the search's symptom weight and observable flip (else a defect);
      - s3_common.r43, unchanged: the rigorous interval certificate (MPFR through gmpy2 pinned 2.2.1; the mpmath
        fallback otherwise) and the 1e-13 version as information; its two interval passes are counted in the ledger
        (use r43_passes_d<d>).  The hit is re-evaluated right before its certificate (one at a time), so that a
        restart of the process after its memory guard repeats at most the certificate that was cut.
    Hits not reached are 'not decided' (counted).  A state at (d', basis) is built without the dense table of
    symptoms (LightState): the three distances fit in memory together.
  * R4.4 (20 minutes): exact_matching.r44_verdict at each p, up to 24 events when the memory allows (else 20), with
    session 4's r44_one.  INSIDE this step, with the same oracle, for every (hit, p) the step decides: A2 -- the exact
    smallest weight W_min(p) of a logical path of the matching graph at d' (once per basis and p), the minimum weight
    of each class of the raw syndrome restricted to the detectors of the check type that carries the observable, its
    ratio to W_min(p), and the verdict for the right class ('below' if W < W_min/2 - delta(W, W_min/2), 'above' if
    W > W_min/2 + delta, otherwise 'equal within delta'), provided circuit.dem_statistics gives 0 components joining
    X-type and Z-type detectors; otherwise whole-graph weights only.  A2 is computed AFTER every certificate of the
    step (r44_results.json is written first), and one that cannot be started inside the step's limit is the outcome
    'A2 not reached inside R4.4's limit' (counted).  The part-A module s5a_radius.py is used for this
    when it is present (its function w_min_and_verdict, with its own W_min: the lightest closed walk of odd observable
    parity, which is at most the lightest boundary-to-boundary path and is reported with it); otherwise the
    implementation below (graph_radius / a2_for_hit: W_min = the lightest boundary-to-boundary path).  Which one ran
    is recorded ('a2' -> 'backend').  A2 is an analysis, not a certificate: an error inside it is recorded with the
    (hit, p) and counted, and never changes R4.4's own verdict.

FILES (in <out>/rule4/): r43_results.json, r44_results.json, r43_checkpoint.json, r44_checkpoint.json,
r43_starts.json (session4.record_r43_start), DEFECT_r43.json / DEFECT_r44.json when a defect stops the step.
"""
from __future__ import annotations

import collections
import math
import os
import time

import search5 as S5          # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before anything initialises cuBLAS
import numpy as np

import circuit
import encode
import exact_matching as em
import pipeline
import s3_common as C
import s4_rule4 as R4
import s5b_core as K
import search4 as S4
import search_multi as sm
import transfer as tr
from _util import code_fingerprint, log, read_json, sha256_text, write_json

R43_STEP_RESERVE_MIN = 3.0              # no certificate started with less than this left of R4.3's step limit
R44_STEP_RESERVE_MIN = 0.5              # no (hit, p) started with less than this left of R4.4's step limit
PASSES_PER_HIT_R43 = 3                  # one re-evaluation and two interval passes: asked of the ledger before a hit
RULE4_DIR = R4.RULE4_DIR
R43_FILE, R44_FILE, R43_CKPT, R44_CKPT = R4.R43_FILE, R4.R44_FILE, R4.R43_CKPT, R4.R44_CKPT
RADIUS_MODULE, RADIUS_FUNCTION = "s5a_radius", "w_min_and_verdict"      # part A's ONE function for part B
RADIUS_NEEDS = (RADIUS_FUNCTION, "w_min_of", "carrier_mask", "cross_type_components")
ORDER_TEXT = ("by distance 21, 17, 13 in rotation, 25 hits at a time; inside a distance both bases together in the order "
              "of the list: fewest faults first, then evaluation order (families T', A', D', B'; inside a family basis X "
              "then Z; inside a basis the search's record)")
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 5, 6

Rule4Defect = R4.Rule4Defect


def code_fp():
    extra = ("search_multi.py", "scan_weight1.py", "transfer.py", "s3_common.py", "screen_torch.py", "search4.py",
             "certify_interval.py", "exact_matching.py", "s4_rule4.py", "s5b_core.py", "search5.py", "s5b_rule4.py")
    if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), RADIUS_MODULE + ".py")):
        extra += (RADIUS_MODULE + ".py",)            # part A's module, when the code dataset carries it (A2 in R4.4)
    return code_fingerprint(extra=extra)


# ----------------------------------------------------------------------------
# the list, read from the searches' files
# ----------------------------------------------------------------------------

def load_lists(out, distances=K.DISTANCES):
    """({d: the list of the distance, in the order of the list}, {d: the search's summary or {}}) from the files the
    searches wrote (<out>/search_d<d>/<tag>_list.json; a distance without that file has an empty list)."""
    lists, searches = {}, {}
    for d in distances:
        sd = S5.search_dir(out, d)
        tag = S5.tag_of(d)
        lp = os.path.join(sd, "%s_list.json" % (tag,))
        lists[d] = []
        if os.path.isfile(lp):
            per = read_json(lp).get("per_basis") or {}
            lists[d], _beyond = K.distance_list(dict((b, list(per.get(b) or [])) for b in K.BASES), K.LIST_LIMIT)
        try:
            searches[d] = read_json(os.path.join(sd, "%s_summary.json" % (tag,)))
        except (OSError, ValueError):
            searches[d] = {}
    return lists, searches


def coverage(lists, searches):
    """(ids whose two paths the search checked, ids of D' hits whose placement the search checked by fault
    injection): the hits of the list that the search's checks after the families name as checked."""
    two, dinj = set(), set()
    for d, lst in lists.items():
        checks = (searches.get(d) or {}).get("checks")
        if not isinstance(checks, dict):
            continue
        for b in K.BASES:
            c = checks.get(b) or {}
            tp, fd = c.get("two_paths") or {}, c.get("family_d_injection") or {}
            if tp.get("passed") is True:
                two.update(K.hit_id(d, {"basis": b, "record": r}) for r in (tp.get("hit_records_checked") or []))
            if fd.get("passed") is True:
                dinj.update(K.hit_id(d, {"basis": b, "record": r}) for r in (fd.get("hit_records_checked") or []))
    return two, dinj


def _members(h):
    return sorted(int(m) for m in h["members"])


def _stored(ck, key, h):
    """The checkpoint's item for hit h, only when it was made for the same members (else None: made again)."""
    it = ck.items.get(key)
    if it is None or [int(m) for m in (it.get("members") or [])] != _members(h):
        return None
    return it


# ----------------------------------------------------------------------------
# states without the dense table of symptoms
# ----------------------------------------------------------------------------

class LightState(object):
    """What rule 4 needs of search_multi.BasisState at (d, T, basis) -- the circuits at both p, the mechanisms of the
    undecomposed model at p = 0.006 in the same order (index = position), the matchers, the fault injector -- WITHOUT
    its dense table of symptoms (about 1.7 GB per basis at d = 21)."""

    def __init__(self, d, T, basis, ps=K.PS, ref_p=K.REF_P):
        self.basis, self.d, self.T = str(basis), int(d), int(T)
        self.ps = [float(p) for p in ps]
        self.ref_p = float(ref_p)
        self.h = (self.d * self.d - 1) // 2
        self.ndet = 2 * self.T * self.h
        self.nvox = 4 * self.T * self.d * self.d
        self.circuits = dict((p, circuit.build_circuit(self.d, self.T, self.basis, p=p)) for p in self.ps)
        self.ref = circuit.mechanisms_from_dem(circuit.dem_plain(self.circuits[self.ref_p]))
        self.ref.assert_unique()
        self.n_mech = self.ref.n
        self.index_of = dict((self.ref.key(i), i) for i in range(self.ref.n))
        self.matchers = dict((p, pipeline.build_matcher(self.circuits[p])[0]) for p in self.ps)
        self.circuit_sha256 = dict(("%g" % (p,), sha256_text(str(self.circuits[p]))) for p in self.ps)
        self._injector = None

    def injector(self):
        if self._injector is None:
            self._injector = circuit.FaultInjector(self.circuits[self.ref_p])
        return self._injector

    def dets_obs(self, members):
        mem = [int(m) for m in members]
        if len(set(mem)) != len(mem) or not mem or min(mem) < 0 or max(mem) >= self.n_mech:
            raise AssertionError("set %r is not a set of distinct mechanisms of 0..%d" % (members, self.n_mech - 1))
        dd, oo = circuit.symptom_xor(self.ref, mem)
        return dd.reshape(1, -1).copy(), oo[:1].copy()


class States(object):
    """LightState per (distance, basis), built on first use and checked against what the search of that distance
    recorded (the SHA-256 of its circuits and its number of mechanisms: the member indices of the hits then name the
    mechanisms the search evaluated).  With check_pins a search summary without that record is refused."""

    def __init__(self, searches, check_pins=True, ps=K.PS):
        self.searches, self.check_pins, self.ps = searches or {}, bool(check_pins), tuple(ps)
        self._st, self._circ = {}, {}

    def recorded(self, d, basis):
        return (((self.searches.get(d) or {}).get("bases") or {}).get(basis)) or {}

    def get(self, d, basis):
        key = (int(d), str(basis))
        if key not in self._st:
            t0 = time.time()
            st = LightState(d, d, basis, ps=self.ps)
            rec = self.recorded(d, basis)
            want_c, want_n = rec.get("circuit_sha256"), rec.get("num_mechanisms")
            if self.check_pins and (want_c is None or want_n is None):
                raise C.InputError("d'=%d basis %s: the search's summary does not record its circuits: the hits cannot be "
                                   "tied to their mechanisms" % (d, basis))
            if (want_c is not None and st.circuit_sha256 != want_c) or (want_n is not None and st.n_mech != int(want_n)):
                raise C.InputError("d'=%d basis %s: circuits %r and %d mechanisms; the search had %r and %s"
                                   % (d, basis, st.circuit_sha256, st.n_mech, want_c, want_n))
            self._st[key] = st
            log("d'=%d basis %s: %d detectors, %d mechanisms, the search's circuits (%.1f s)"
                % (st.d, basis, st.ndet, st.n_mech, time.time() - t0))
        return self._st[key]

    def circuit_at(self, d, basis, p):
        key = (int(d), str(basis), K.pk(p))
        if key not in self._circ:
            st = self._st.get((int(d), str(basis)))
            circ = st.circuits[float(p)] if st is not None else circuit.build_circuit(int(d), int(d), basis, p=float(p))
            want = (self.recorded(d, basis).get("circuit_sha256") or {}).get(K.pk(p))
            if self.check_pins and want is None:
                raise C.InputError("d'=%d basis %s: the search's summary does not record its circuit at p=%s" % (d, basis, K.pk(p)))
            if want is not None and sha256_text(str(circ)) != want:
                raise C.InputError("d'=%d basis %s p=%s: the circuit is not the search's" % (d, basis, K.pk(p)))
            self._circ[key] = circ
        return self._circ[key]


# ----------------------------------------------------------------------------
# my copy on one hit, compared with the search's record; the checks on every hit of the list
# ----------------------------------------------------------------------------

def my_copy_one(net, st, members):
    """My copy in double precision and PyMatching at both p on ONE set, in the layout of s3_common.my_copy (for
    s3_common.r43 on row 0).  Nothing is counted here: the caller counts the pass BEFORE calling."""
    dets, obs = st.dets_obs(members)
    o = pipeline.run_network(net, dets, st.d, st.T, st.basis, mode="f64", keep_logits=1)
    lg = o["logits"]
    out = {"dets": dets, "obs": obs, "x": encode.encode(dets, st.d, st.T, st.basis), "logits": lg,
           "dec": pipeline.threshold(lg), "pre_L": o["pre_L"], "residual": o["residual"], "margin": o["margin_dec"],
           "n_dec_on": o["n_dec_on"], "per_p": {}}
    for p in st.ps:
        base = pipeline.pm_decode(st.matchers[p], dets)
        fin = (o["pre_L"] ^ pipeline.pm_decode(st.matchers[p], o["residual"])).astype(np.uint8)
        out["per_p"][K.pk(p)] = {"base": base, "fin": fin, "hit": (fin != obs) & (base == obs),
                                 "pipeline_wrong": fin != obs, "pymatching_alone_wrong": base != obs}
    return out


def reevaluate(net, st, h, sub_ledger, label):
    """Plan section 2, 'rule 4: one double-precision re-evaluation per hit of the list': counted in the ledger (one
    pass) before it is made.  Returns (ev of my_copy_one, summary).  Raises Rule4Defect when the symptom weight or the
    observable flip differs from the search's record."""
    sub_ledger.start(1)
    ev = my_copy_one(net, st, h["members"])
    per_p = {}
    for p in st.ps:
        q = K.pk(p)
        pp = ev["per_p"][q]
        per_p[q] = {"hit": bool(pp["hit"][0]), "pipeline_correct": not bool(pp["pipeline_wrong"][0]),
                    "pymatching_alone_correct": not bool(pp["pymatching_alone_wrong"][0])}
    rec = {"members": _members(h), "events_s": [int(x) for x in np.flatnonzero(ev["dets"][0])],
           "events_sp": [int(x) for x in np.flatnonzero(ev["residual"][0])], "obs": int(ev["obs"][0]),
           "pre_L": int(ev["pre_L"][0]), "symptom_weight": int(ev["dets"][0].sum()),
           "residual_weight": int(ev["residual"][0].sum()), "decision_margin_f64": float(ev["margin"][0]), "per_p": per_p}
    if rec["symptom_weight"] != int(h["symptom_weight"]) or rec["obs"] != int(h["obs"]):
        raise Rule4Defect("hit %s: my copy gives symptom weight %d and observable flip %d, the search recorded %s and %s: "
                          "the member indices would not name the mechanisms the search evaluated"
                          % (label, rec["symptom_weight"], rec["obs"], h["symptom_weight"], h["obs"]))
    m_search = float(h.get("margin_f64", float("nan")))
    rec["agrees_with_the_search"] = {
        "pre_L": rec["pre_L"] == int(h["pre_L"]), "residual_weight": rec["residual_weight"] == int(h["residual_weight"]),
        "hit_per_p": all(per_p[q]["hit"] == bool(((h.get("per_p") or {}).get(q) or {}).get("HIT")) for q in per_p),
        "decision_margin_relative_difference": (abs(rec["decision_margin_f64"] - m_search) / max(abs(m_search), 1e-300)
                                                if np.isfinite(m_search) else None)}
    return ev, rec


def two_paths_one(st, h, label):
    try:
        circuit.verify_two_paths(st.circuits[st.ref_p], st.ref, [[int(m) for m in h["members"]]], injector=st.injector())
    except AssertionError as exc:
        raise Rule4Defect("TWO-PATH CHECK FAILED on hit %s: %s" % (label, str(exc)[:2000]))


class Placers(object):
    """Family D's placer per (distance, basis) for the fault-injection check of the D' hits that the search's own
    check did not cover: the source state at d = 9 (session 2's circuits, pinned), the transfer frames, the location
    table of Stim's explanation at d' (checked) and search4.Placer, as search4.World builds them."""

    def __init__(self, states, cases=None, inputs_dir=None, check_pins=True, src_d=K.SRC_D, src_T=K.SRC_T):
        self.states, self.check_pins, self.src_d, self.src_T = states, bool(check_pins), int(src_d), int(src_T)
        self._p = {}
        self.cases = None
        if cases is not None:
            self.cases = S4.normalise_cases(cases)
        elif inputs_dir:
            self.cases = S4.load_cases(os.path.join(inputs_dir, "section1_results.json"), check_counts=check_pins)

    def check(self, d, h, label):
        """Raises Rule4Defect on a failure; returns 'this step'."""
        b = str(h["basis"])
        key = (int(d), b)
        st = self.states.get(d, b)
        if key not in self._p:
            t0 = time.time()
            src = S4.build_state(self.src_d, self.src_T, b)
            if self.check_pins and self.src_d == K.SRC_D and (src.circuit_sha256 != S4.D9_CIRCUITS[b]
                                                               or src.n_mech != S4.D9_MECHANISMS[b]):
                raise Rule4Defect("basis %s: the d=%d circuits are not session 2's, which family D' placed" % (b, src.d))
            dst = tr.CodeFrame(st)
            table = S4.LocationTable(dst)
            try:
                table.check()
            except S4.Defect as exc:
                raise Rule4Defect("family D's injection check in R4.3: %s" % (str(exc)[:2000],))
            self._p[key] = (S4.Placer(tr.CodeFrame(src), dst, table), dst,
                            dict((c["id"], c) for c in self.cases if c["basis"] == b))
            log("R4.3: family D's placer at d'=%d basis %s built (%.0f s)" % (d, b, time.time() - t0))
        placer, dst, by_id = self._p[key]
        case = by_id.get(str(h.get("case")))
        pl = h.get("placement") or {}
        if case is None or not all(k in pl for k in ("a", "b", "dt")):
            raise Rule4Defect("hit %s of family D': its pattern %r or its placement %r is not known" % (label, h.get("case"), pl))
        try:
            S4.check_placement(placer, dst, st, case, pl["a"], pl["b"], pl["dt"], h["members"], "hit %s" % (label,))
        except S4.Defect as exc:
            raise Rule4Defect("FAMILY D'S INJECTION CHECK FAILED on a hit: %s" % (str(exc)[:2000],))
        return "this step"


# ----------------------------------------------------------------------------
# R4.3
# ----------------------------------------------------------------------------

def run_r43(out, net, lists, searches, ledger, passes, time_limit_min=0.0, budget_min=K.R43_BUDGET_MIN, restart=False,
            clock=None, prior_dir=None, inputs_dir=None, d_cases=None, check_pins=True, model_key="fast", states=None,
            src_d=K.SRC_D, src_T=K.SRC_T, rotation_order=K.ROTATION_ORDER):
    """R4.3 on the list in the rotation's order (module docstring).  Returns (exit code, results): 0 when the step
    ended (also when its time limit or its budget left hits 'not reached', said in 'cut'); 6 on a signal or on the
    memory guard (checkpoint written); Rule4Defect and s3_common.CertificateDefect propagate."""
    rdir = os.path.join(out, RULE4_DIR)
    os.makedirs(rdir, exist_ok=True)
    clock = clock if clock is not None else C.Clock(time_limit_min)
    order = K.rotation_schedule(lists, order=rotation_order)
    fp = C.fingerprint(step="s5b_r43", code=code_fp(), weights=str(getattr(net, "sha256", None)), model=model_key)
    adopted = None if restart else R4.adopt_prior_checkpoint(os.path.join(rdir, R43_CKPT), fp, prior_dir)
    if adopted:
        log("R4.3: %s" % (adopted,))
    ck = C.Checkpoint(os.path.join(rdir, R43_CKPT), fp, restart=restart)
    if adopted and ck.resumed:
        # a new run of the session has its own 90 minutes: the earlier run's seconds are kept apart
        ck.extra.setdefault("adopted_from_an_earlier_run", []).append(adopted)
        ck.extra["r43_seconds_of_earlier_runs"] = (float(ck.extra.get("r43_seconds_of_earlier_runs", 0.0))
                                                   + float(ck.extra.get("r43_seconds", 0.0)))
        ck.extra["r43_seconds"] = 0.0
    backend = C.r43_backend()
    cov2, covd = coverage(lists, searches)
    states = states if states is not None else States(searches, check_pins=check_pins)
    placers = None
    spent = float(ck.extra.get("r43_seconds", 0.0))
    ck.extra.setdefault("runs", []).append({"started_utc": S4._now(), "time_limit_min": float(time_limit_min or 0.0),
                                            "budget_min": float(budget_min), "n_hits": len(order)})
    cut = None
    t_step = time.time()
    try:
        for i, (d, h) in enumerate(order):
            hid = K.hit_id(d, h)
            if _stored(ck, "r43:" + hid, h) is not None:
                continue
            if spent >= 60.0 * float(budget_min):
                cut = "R4.3's budget of %g min is used (%.0f s of certificates)" % (float(budget_min), spent)
                break
            if clock.remaining_min() < R43_STEP_RESERVE_MIN:
                cut = ("less than %g min were left of the step's time limit (%g min) after %.0f s of certificates"
                       % (R43_STEP_RESERVE_MIN, clock.limit, spent))
                break
            if ledger.allowance() < PASSES_PER_HIT_R43:
                cut = "the ledger of rule 3 has fewer than %d passes left under its cap" % (PASSES_PER_HIT_R43,)
                break
            clock.check_signal()
            st = states.get(d, str(h["basis"]))
            tp = "the search's check"
            if hid not in cov2:
                two_paths_one(st, h, hid)
                tp = "this step"
                ck.extra["two_path_checked_here"] = int(ck.extra.get("two_path_checked_here", 0)) + 1
            dj = None
            if str(h.get("family")) == "D":
                dj = "the search's check"
                if hid not in covd:
                    if placers is None:
                        placers = Placers(states, cases=d_cases, inputs_dir=inputs_dir, check_pins=check_pins,
                                          src_d=src_d, src_T=src_T) if (d_cases is not None or inputs_dir) else False
                    if placers is False:
                        dj = "UNCHECKED: session5b_inputs/ was not given to this step"
                        ck.extra["d_injection_unchecked"] = int(ck.extra.get("d_injection_unchecked", 0)) + 1
                    else:
                        dj = placers.check(d, h, hid)
                        ck.extra["d_injection_checked_here"] = int(ck.extra.get("d_injection_checked_here", 0)) + 1
            ev, rec = reevaluate(net, st, h, ledger.sub(K.use_key("rule4_reevaluation", d)), hid)
            t0 = time.time()
            try:
                r = C.r43(model_key, st, ev, 0, ledger.sub(K.use_key("r43_passes", d)), clock=clock,
                          budget_left_s=60.0 * float(budget_min) - spent)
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
                                      "d_injection": dj, "order_index": i, "distance": int(d), "seconds": time.time() - t0}
            ck.maybe_save()
            if r.get("holds") is None and "budget" in str(r.get("reason")):
                cut = "R4.3's budget of %g min ran out inside a certificate" % (float(budget_min),)
                break
    except C.Stop as exc:
        ck.save()
        passes.save()
        res = _r43_results(order, ck, budget_min, spent, "stopped by a %s: %s" % (exc.kind, exc.reason), ledger,
                           complete_step=False, step_seconds=time.time() - t_step)
        write_json(os.path.join(rdir, R43_FILE), res)
        log("R4.3 stopped (%s); the checkpoint is written" % (exc.reason,))
        return EXIT_NOT_FINISHED, res
    ck.extra["last_cut"] = cut
    ck.save()
    passes.save()
    res = _r43_results(order, ck, budget_min, spent, cut, ledger, complete_step=True, step_seconds=time.time() - t_step)
    write_json(os.path.join(rdir, R43_FILE), res)
    log("R4.3: %d hits on the list; certified %d, failed %d, not decided %d (not reached %d); %.0f s of certificates%s; "
        "rigorous library: %s" % (res["n_hits"], res["certified"], res["failed"], res["not_decided"], res["not_reached"],
                                  spent, "" if not cut else "; CUT: " + cut, getattr(backend, "name", None)))
    return EXIT_OK, res


def _r43_results(order, ck, budget_min, spent, cut, ledger, complete_step, step_seconds):
    items = []
    disagree = collections.Counter()
    per_d = dict((d, collections.Counter()) for d in K.DISTANCES)
    secs = dict((d, []) for d in K.DISTANCES)
    for i, (d, h) in enumerate(order):
        hid = K.hit_id(d, h)
        it = _stored(ck, "r43:" + hid, h)
        e = {"id": hid, "distance": int(d), "basis": h["basis"], "record": int(h["record"]), "family": h["family"],
             "n_faults": int(h["n_faults"]), "members": [int(m) for m in h["members"]], "order_index": i}
        if it is None:
            e["r43"] = {"holds": None, C.R43_INFO_KEY: None,
                        "reason": "not reached: %s" % (cut or "the step did not get to it",)}
            e["reevaluation"] = e["two_path"] = e["d_injection"] = None
        else:
            e.update({"r43": it["r43"], "reevaluation": it["reevaluation"], "two_path": it.get("two_path"),
                      "d_injection": it.get("d_injection")})
            for k, v in ((it["reevaluation"] or {}).get("agrees_with_the_search") or {}).items():
                if v is False:
                    disagree[k] += 1
            if it.get("seconds") is not None:
                secs.setdefault(int(d), []).append(float(it["seconds"]))
        v = e["r43"].get("holds")
        per_d.setdefault(int(d), collections.Counter())[
            "certified" if v is True else ("failed" if v is False else "not_decided")] += 1
        items.append(e)
    r43s = [e["r43"] for e in items]
    return {"step": "r43", "plan": "PLAN_SESION_5.md section 4, R4.3 (the rigorous certificate of session 3)",
            "complete": bool(complete_step and all(e["r43"].get("holds") is not None for e in items)),
            "step_ended": bool(complete_step), "order": ORDER_TEXT, "backend": C.r43_backend_info(),
            "gmpy2_pin": C.GMPY2_PIN, "budget_min": float(budget_min), "certificate_seconds": float(spent),
            "step_seconds": float(step_seconds), "cut": cut, "n_hits": len(items),
            "certified": sum(1 for r in r43s if r.get("holds") is True),
            "failed": sum(1 for r in r43s if r.get("holds") is False),
            "not_decided": sum(1 for r in r43s if r.get("holds") is None),
            "not_reached": sum(1 for r in r43s if r.get("holds") is None and str(r.get("reason", "")).startswith("not reached")),
            "per_distance": dict((str(d), dict(c)) for d, c in per_d.items()),
            "seconds_per_certificate": dict((str(d), {"n": len(v), "mean": (sum(v) / len(v)) if v else None,
                                                      "max": max(v) if v else None}) for d, v in secs.items()),
            "numpy_1e13_information": C.numpy_1e13_counts(r43s),
            "checks_on_every_hit": {"two_path_checked_in_this_step": int(ck.extra.get("two_path_checked_here", 0)),
                                    "d_injection_checked_in_this_step": int(ck.extra.get("d_injection_checked_here", 0)),
                                    "d_injection_unchecked": int(ck.extra.get("d_injection_unchecked", 0))},
            "reevaluation_differs_from_the_search (information)": dict(disagree),
            "ledger": {"total_counted": ledger.total(), "allowance_left": ledger.allowance(), "by_use": dict(ledger.d["by_use"])},
            "code_fingerprint": code_fp(), "adopted_from_an_earlier_run": ck.extra.get("adopted_from_an_earlier_run"),
            "certificate_seconds_of_earlier_runs": ck.extra.get("r43_seconds_of_earlier_runs"),
            "runs": ck.extra.get("runs"), "written_utc": S4._now(), "items": items}


# ----------------------------------------------------------------------------
# A2 inside R4.4: the matcher's guarantee (plan section 1, A2, last sentence)
# ----------------------------------------------------------------------------

def radius_backend():
    """The part-A module s5a_radius when it is present and offers the functions part B calls (RADIUS_NEEDS), else
    None (the implementation below is used).  Which one ran is recorded in the results ('a2' -> 'backend')."""
    try:
        mod = __import__(RADIUS_MODULE)
    except Exception:
        return None
    return mod if all(callable(getattr(mod, n, None)) for n in RADIUS_NEEDS) else None


def graph_radius(oracle, dem, d, T, basis):
    """Once per (d', basis, p): the exact smallest weight W_min(p) of a logical path of the matching graph (Dijkstra
    in the graph doubled by the observable parity, from the boundary in layer 0 to the boundary in layer 1, on the
    oracle's own float weights: search_multi.shortest_path, session 2's code), the number of components of the
    decomposed model joining X-type and Z-type detectors (circuit.dem_statistics: it must be 0), and the check type
    that carries the observable (the type of every detector touched by an edge that flips it).  Returns
    {'info': a JSON-able dict, 'kind': the per-detector type array}."""
    layout = circuit.detector_layout(int(d), int(T), basis)
    kind = np.asarray(layout["kind"])
    stats = circuit.dem_statistics(dem, layout)
    cross = int(stats["components_joining_X_and_Z_detectors"])
    g = oracle.graph
    dist, walk = sm.shortest_path(sm.DoubledGraph(g.num_detectors, g.u, g.v, g.par), g.w)
    w_min = None if walk is None else float(math.fsum(g.w[e] for e in walk))
    if walk is not None and abs(w_min - float(dist)) > 1e-9 * max(1.0, abs(w_min)):
        raise Rule4Defect("W_min at d'=%d basis %s: the path weighs %r but Dijkstra's distance is %r" % (d, basis, w_min, dist))
    kinds = set()
    for e in range(g.n_edges):
        if g.par[e]:
            kinds.add(int(kind[g.u[e]]))
            if g.v[e] >= 0:
                kinds.add(int(kind[g.v[e]]))
    obs_kind = kinds.pop() if len(kinds) == 1 else None
    ok = cross == 0 and obs_kind is not None and w_min is not None
    info = {"w_min": w_min, "w_min_edges": None if walk is None else len(walk),
            "components_joining_X_and_Z_detectors": cross, "observable_check_type": obs_kind,
            "observable_check_type_meaning": "0 = X-stabiliser detectors, 1 = Z-stabiliser detectors (circuit.detector_layout)",
            "restricted_weights": bool(ok),
            "why_whole_graph_only": None if ok else ("%d components of the decomposed model join X-type and Z-type "
                                                     "detectors, or the observable is not carried by one check type, or "
                                                     "no logical path exists" % (cross,))}
    return {"info": info, "kind": kind}


def a2_for_hit(oracle, rad, events_s, obs, v44):
    """A2 for one (hit, p) that R4.4 decided, with the same oracle (its distances from the events are already
    computed): the minimum weight of each class of the raw syndrome restricted to the detectors of the check type that
    carries the observable, the ratios to W_min(p), and the three-way verdict for the right class (the true observable
    flip).  When the condition on the matching graph does not hold: the whole-graph weights of R4.4 only."""
    info = rad["info"]
    w_min = info["w_min"]
    right = int(obs) & 1
    fin = C.finite_or_none
    out = {"w_min": w_min, "right_class": right,
           "whole_graph": {"W_right": fin(v44.get("W_s_right")), "W_wrong": fin(v44.get("W_s_wrong")),
                           "ratio_right": (float(v44["W_s_right"]) / w_min) if (w_min and fin(v44.get("W_s_right")) is not None) else None,
                           "ratio_wrong": (float(v44["W_s_wrong"]) / w_min) if (w_min and fin(v44.get("W_s_wrong")) is not None) else None},
           "restricted": None, "verdict": None, "reason": None}
    if not info["restricted_weights"]:
        out["reason"] = "whole-graph weights only: %s" % (info["why_whole_graph_only"],)
        return out
    kind = rad["kind"]
    ev = [int(e) for e in events_s if int(kind[int(e)]) == int(info["observable_check_type"])]
    cw = oracle.class_weights(events=ev, with_matching=False)
    if not cw["decided"]:
        out["reason"] = "the restricted syndrome is not decided: %s" % (cw["reason"],)
        return out
    w_r, w_w = float(cw["W"][right]), float(cw["W"][1 - right])
    half = 0.5 * float(w_min)
    out["restricted"] = {"n_events": int(cw["n_events"]), "n_events_whole": len(list(events_s)),
                         "W_right": fin(w_r), "W_wrong": fin(w_w), "ratio_right": (w_r / w_min) if math.isfinite(w_r) else None,
                         "ratio_wrong": (w_w / w_min) if math.isfinite(w_w) else None, "half_w_min": half}
    if not math.isfinite(w_r):
        out["verdict"] = K.VERDICT_ABOVE
        out["reason"] = "no correction of the right class exists in the restricted graph"
        return out
    delta = oracle.delta(w_r, half) if oracle.derived_delta else em.FALLBACK_DELTA_REL * max(w_r, half)
    out["restricted"]["delta"] = float(delta)
    out["restricted"]["delta_source"] = oracle.discretisation["delta_source"]
    out["verdict"] = K.three_way(w_r, half, delta)
    return out


# ----------------------------------------------------------------------------
# R4.4 (with A2)
# ----------------------------------------------------------------------------

A2_NOT_REACHED = "A2 not reached inside R4.4's limit"


def a2_min_left(d):
    """Minutes that must be left of R4.4's limit to START the W_min of a graph at d' (part A's function runs one
    Dijkstra per source of an observable edge and cannot be interrupted): 6 / 3 / 1 at d' = 21 / 17 / 13 (review
    round 1, M1)."""
    return 6.0 if int(d) >= 21 else (3.0 if int(d) >= 17 else 1.0)


def run_r44(out, lists, searches, ledger, passes, max_events, memory_info=None, time_limit_min=0.0, net_loader=None,
            restart=False, clock=None, prior_dir=None, check_pins=True, states=None, rotation_order=K.ROTATION_ORDER):
    """R4.4 at each p on every hit of the list, in the rotation's order, within the step's time limit; THEN, with
    the same oracles and in the same order, A2 for every (hit, p) the step decided (review round 1, M1: the
    certificates first; r44_results.json is written before any A2, so that a W_min that is still running when the
    step's limit kills the process loses no certificate; an A2 that cannot be started inside the limit is the outcome
    'A2 not reached inside R4.4's limit').  The re-evaluation of a hit comes from R4.3's results when R4.3 reached
    it; otherwise my copy is run here (net_loader() gives the network; the pass is counted in the ledger first).
    Returns (exit code, results): 0 when the step ended (hits not reached are 'not decided', said in 'cut'), 6 on a
    signal."""
    rdir = os.path.join(out, RULE4_DIR)
    os.makedirs(rdir, exist_ok=True)
    clock = clock if clock is not None else C.Clock(time_limit_min)
    order = K.rotation_schedule(lists, order=rotation_order)
    ext = radius_backend()
    a2_backend = ("%s.%s (part A's module)" % (RADIUS_MODULE, RADIUS_FUNCTION) if ext is not None else
                  "s5b_rule4.a2_for_hit (part A's module was not in the code dataset)")
    fp = C.fingerprint(step="s5b_r44", code=code_fp(), max_events=int(max_events), a2=a2_backend)
    adopted = None if restart else R4.adopt_prior_checkpoint(os.path.join(rdir, R44_CKPT), fp, prior_dir)
    if adopted:
        log("R4.4: %s" % (adopted,))
    ck = C.Checkpoint(os.path.join(rdir, R44_CKPT), fp, restart=restart)
    if adopted and ck.resumed:
        ck.extra.setdefault("adopted_from_an_earlier_run", []).append(adopted)
    ck.extra.setdefault("runs", []).append({"started_utc": S4._now(), "time_limit_min": float(time_limit_min or 0.0),
                                            "max_events": int(max_events), "memory": memory_info, "n_hits": len(order)})
    states = states if states is not None else States(searches, check_pins=check_pins)
    reevals = {}
    r43_path = os.path.join(rdir, R43_FILE)
    if os.path.isfile(r43_path):
        for e in read_json(r43_path).get("items") or []:
            if e.get("reevaluation"):
                reevals[e["id"]] = e["reevaluation"]
    by_id = dict((K.hit_id(d, h), h) for d, h in order)

    def reevaluation_of(hid):
        for rec in (reevals.get(hid), (ck.extra.get("reevaluations_here") or {}).get(hid)):
            if rec is not None and [int(m) for m in (rec.get("members") or [])] == _members(by_id[hid]):
                return rec
        return None

    oracles, radii = {}, {}

    def oracle(d, b, p):
        key = (int(d), b, K.pk(p))
        if key not in oracles:
            t0 = time.time()
            circ = states.circuit_at(d, b, p)
            try:
                matcher, dem = pipeline.build_matcher(circ)           # as exact_matching.MatchingOracle.from_circuit
                o = em.MatchingOracle(matcher, dem=dem, num_detectors=circ.num_detectors,
                                      name="d%d_%s_p%s" % (d, b, K.pk(p)), max_events=int(max_events))
            except AssertionError as exc:
                raise Rule4Defect("R4.4 oracle d'=%d basis %s p=%s refused its graph: %s" % (d, b, K.pk(p), str(exc)[:2000]))
            oracles[key] = o
            if ext is not None:
                layout = circuit.detector_layout(int(d), int(d), b)
                cross, _stats = ext.cross_type_components(dem, layout)
                radii[key] = {"info": {"backend": a2_backend, "w_min": None, "w_min_edges": None,
                                       "components_joining_X_and_Z_detectors": int(cross),
                                       "restricted_weights": int(cross) == 0},
                              "carrier": ext.carrier_mask(layout, b) if int(cross) == 0 else None}
            else:
                radii[key] = graph_radius(o, dem, d, d, b)
            ck.extra.setdefault("radius", {})["d%d_%s_p%s" % key] = radii[key]["info"]
            log("R4.4 oracle d'=%d basis %s p=%s: %d edges, rebuild check %s, %s, max events %d; components joining X and "
                "Z detectors %s (%.1f s)"
                % (d, b, K.pk(p), o.graph.n_edges, (o.dem_check or {}).get("ok"), o.discretisation["delta_source"],
                   o.max_events, radii[key]["info"]["components_joining_X_and_Z_detectors"], time.time() - t0))
        return oracles[key], radii[key]

    def a2_one(o, rad, v):
        """A2 for one decided (hit, p), from what R4.4 kept of it (the events of the raw syndrome, the true flip)."""
        if ext is not None:
            a2 = dict(ext.w_min_and_verdict(o, v["events_s"], v["obs"], carrier=rad["carrier"]))
            wi = ext.w_min_of(o)
            rad["info"].update({"w_min": wi.get("w_min"), "w_min_edges": wi.get("boundary_path_edges"),
                                "boundary_path_weight": wi.get("boundary_path_weight"),
                                "attained_by": wi.get("attained_by")})
            a2["components_joining_X_and_Z_detectors"] = rad["info"]["components_joining_X_and_Z_detectors"]
            a2.setdefault("verdict", None)
            return a2
        return a2_for_hit(o, rad, v["events_s"], v["obs"], v)

    cut = None
    t_step = time.time()

    def write_results(cut_text, ended):
        res = _r44_results(order, ck, max_events, memory_info, cut_text, oracles, a2_backend, ended, time.time() - t_step)
        write_json(os.path.join(rdir, R44_FILE), res)
        return res

    try:
        # ---- first: the certificates, in the rotation's order -------------------------------------------------
        for d, h in order:
            hid = K.hit_id(d, h)
            b = str(h["basis"])
            todo = [p for p in K.PS if _stored(ck, "r44:%s:%s" % (hid, K.pk(p)), h) is None]
            if not todo:
                continue
            if clock.remaining_min() < R44_STEP_RESERVE_MIN:
                cut = "less than %g min were left of the step's time limit (%g min)" % (R44_STEP_RESERVE_MIN, clock.limit)
                break
            rec = reevaluation_of(hid)
            if rec is None:
                if net_loader is None:
                    raise RuntimeError("hit %s has no re-evaluation and no network was given" % (hid,))
                if ledger.allowance() < 1:
                    cut = "the ledger of rule 3 has no pass left for the re-evaluation of a hit"
                    break
                clock.check_signal()
                _ev, rec = reevaluate(net_loader(), states.get(d, b), h, ledger.sub(K.use_key("rule4_reevaluation", d)), hid)
                ck.extra.setdefault("reevaluations_here", {})[hid] = rec
                ck.extra["reevaluated_here"] = int(ck.extra.get("reevaluated_here", 0)) + 1
            nd = int(d) * (int(d) * int(d) - 1)                        # 2 T h detectors at T = d
            dets, resid = R4._dense(rec["events_s"], nd), R4._dense(rec["events_sp"], nd)
            stop_now = False
            for p in todo:
                if clock.remaining_min() < R44_STEP_RESERVE_MIN:
                    cut = "less than %g min were left of the step's time limit (%g min)" % (R44_STEP_RESERVE_MIN, clock.limit)
                    stop_now = True
                    break
                clock.check_signal()
                t0 = time.time()
                o, _rad = oracle(d, b, p)
                v = R4.r44_one(o, dets, rec["obs"], rec["pre_L"], resid)
                v["a2"] = None                                         # A2 comes after every certificate
                v["seconds"] = time.time() - t0
                v["members"] = _members(h)
                ck.items["r44:%s:%s" % (hid, K.pk(p))] = v
                ck.maybe_save()
            if stop_now:
                break
        ck.save()
        passes.save()
        write_results(cut, True)                                       # on disk before any A2
        # ---- then: A2 for every (hit, p) decided, in the same order -------------------------------------------
        for d, h in order:
            hid = K.hit_id(d, h)
            b = str(h["basis"])
            for p in K.PS:
                v = _stored(ck, "r44:%s:%s" % (hid, K.pk(p)), h)
                if v is None or not v.get("decided"):
                    continue
                old = v.get("a2")
                if old is not None and old.get("reason") != A2_NOT_REACHED:
                    continue                                           # made by an earlier start
                clock.check_signal()
                left = clock.remaining_min()
                key = (int(d), b, K.pk(p))
                known = key in oracles and (ext is None or getattr(oracles[key], "_s5a_w_min", None) is not None)
                if left < (R44_STEP_RESERVE_MIN if known else a2_min_left(d)):
                    v["a2"] = {"verdict": None, "reason": A2_NOT_REACHED}
                    continue
                t0 = time.time()
                try:
                    o, rad = oracle(d, b, p)
                    v["a2"] = a2_one(o, rad, v)
                except Rule4Defect:
                    raise
                except Exception as exc:
                    v["a2"] = {"verdict": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:500]),
                               "reason": "A2 could not be computed for this (hit, p); R4.4's verdict stands"}
                    log("R4.4: A2 failed on %s p=%s: %r" % (hid, K.pk(p), exc))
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
    log("R4.4: %d (hit, p): holds %d, does not hold %d, not decided %d (more than %d events %d, not reached %d)%s; A2 "
        "verdicts %s (not reached inside the limit: %d; errors: %d)"
        % (res["n_hit_p"], res["holds"], res["does_not_hold"], res["not_decided"], int(max_events),
           res["not_decided_more_events"], res["not_reached"], "" if not cut else "; CUT: " + cut,
           res["a2"]["verdicts"], res["a2"]["not_reached"], res["a2"]["errors"]))
    return EXIT_OK, res


def _r44_results(order, ck, max_events, memory_info, cut, oracles, a2_backend, step_ended, step_seconds):
    items = {}
    n = holds = fails = more = unreached = 0
    a2v = collections.Counter()
    a2_not_reached = a2_errors = a2_missing = 0
    for d, h in order:
        hid = K.hit_id(d, h)
        per = {}
        for q in K.PS_KEYS:
            n += 1
            v = _stored(ck, "r44:%s:%s" % (hid, q), h)
            if v is None:
                v = {"holds": None, "decided": False, "a2": None,
                     "reason": "not reached: %s" % (cut or "R4.4's step did not get to it",)}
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
                    a2_missing += 1                      # the step stopped before its A2 part reached it
                elif a2.get("reason") == A2_NOT_REACHED:
                    a2_not_reached += 1
                elif a2.get("error"):
                    a2_errors += 1
                else:
                    a2v[str(a2.get("verdict"))] += 1
            per[q] = v
        items[hid] = per
    return {"step": "r44", "plan": "PLAN_SESION_5.md section 4, R4.4 (exact class weights, PyMatching's discretisation "
                                   "bound), with A2 of section 1 for every (hit, p) it decides", "order": ORDER_TEXT,
            "complete": bool(step_ended and unreached == 0), "step_ended": bool(step_ended), "cut": cut,
            "max_events": int(max_events), "memory": memory_info, "n_hits": len(order), "n_hit_p": n,
            "holds": holds, "does_not_hold": fails, "not_decided": more + unreached, "not_decided_more_events": more,
            "not_reached": unreached, "step_seconds": float(step_seconds),
            "reevaluated_in_this_step": int(ck.extra.get("reevaluated_here", 0)),
            "a2": {"backend": a2_backend, "verdicts": dict(a2v), "per_graph": ck.extra.get("radius") or {},
                   "errors": int(a2_errors), "not_reached": int(a2_not_reached + a2_missing),
                   "when": "after every certificate of the step, in the same order (review round 1, M1)"},
            "oracles": dict(("d%d_%s_p%s" % k, {"discretisation": o.discretisation,
                                                "dem_check_ok": (o.dem_check or {}).get("ok"),
                                                "n_edges": o.graph.n_edges}) for k, o in sorted(oracles.items())),
            "code_fingerprint": code_fp(), "runs": ck.extra.get("runs"),
            "adopted_from_an_earlier_run": ck.extra.get("adopted_from_an_earlier_run"),
            "written_utc": S4._now(), "items": items}
