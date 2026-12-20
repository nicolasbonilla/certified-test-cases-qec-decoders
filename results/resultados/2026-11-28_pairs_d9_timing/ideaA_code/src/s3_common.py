#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s3_common.py -- what the steps of session 3 share (PLAN_SESION_3.md): the plan's numbers, the inputs of
session 2 (SHA-256 pinned, read and cross-checked, never trusted for a verdict), the circuits, mechanisms,
matchers and exact-matching oracles per distance and basis, my copy in double precision on a list of
fault sets, the two certificates of rule 4 (certify_interval.py, exact_matching.py, used as they are),
the ledgers of rule 3, checkpoints, and the verdict of a hit.  Nothing from NVIDIA is imported.
"""
from __future__ import annotations

import csv
import json
import math
import os
import signal
import time

import numpy as np

import certify_interval as ci
import circuit
import encode
import exact_matching as em
import model
import pipeline
import search_multi as sm
import transfer as tr
from _util import code_fingerprint, log, read_json, sha256_file, sha256_text, write_json

# ---- PLAN_SESION_3.md, fixed before anything of it ran ------------------------------------------------
PLAN_D, PLAN_PS, REF_P, BASES = 9, (0.006, 0.003), 0.006, ("X", "Z")
TRANSFER_DS = (11, 13)                  # section 2: d' = 11 and 13, T = d'
ACCURATE_D = 13                         # section 3
N_FOUR_FAULT_TRANSFERRED = 40           # section 2: "the first 40 demonstrated 4-fault cases (evaluation order)"
R43_BUDGET_MIN = 240.0                  # section 1: "Time budget for R4.3: 4 hours of the session"
LER_PS = (0.006, 0.004, 0.003)          # section 4, information: PyMatching alone sampled at these p
LER_SHOTS = 1000000                     # "one million shots per p and basis in my copy"
PM_SUBSET_SIZE = 5                      # section 4: "the subsets of size 5 of the minimum-weight logical paths"
RULE3_CAP = 500000                      # REGLAS_DE_PARADA.md rule 3, per model
FAST_PRIOR_EVALUATIONS = 121908         # sessions 1 and 2 (24,152 + 97,756; session 2's ledger, read and checked)
ACCURATE_PRIOR_EVALUATIONS = 0          # session 1 searched nothing in the Accurate model (only comparison shots)
NVIDIA_MIN_ROWS = 256                   # as session 2 (PLAN_SESION_2.md section 5): at least 256 rows per basis
NVIDIA_PASSES_PER_ROW = 5               # fp64, asshipped, asshipped_nocompile, unmodified program twice
LER_SEED = 20261119                     # seeds of the sampled logical error rates (information, not a search)
FAST_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
ACCURATE_SHA256 = "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
MARGIN_FAST = 0.014380839148401492      # session 1, compare_fast_d9_summary.json (rule 1b margin, Fast)
MARGIN_ACCURATE = 0.014029439426623824  # session 1, compare_accurate_d13_summary.json (rule 1b margin, Accurate)
# PLAN_SESION_3.md section 6, precision of 2026-11-19 on R4.3: the verdict is the rigorous certificate (tanh by
# MPFR through gmpy2, else mpmath interval arithmetic); the certificate that assumes 1e-13 for numpy's tanh and
# exp is information only (round 2's re-certification with 1e-9 is dropped: it measured that assumption)
R43_INFO_KEY = "holds_with_numpy_1e-13"
GMPY2_PIN = "2.2.1"                     # vm/run_session3.sh installs gmpy2==2.2.1 before the self-checks
# with the fallback only: one R4.3 budget for the whole session, spent in this order (section 6)
R43_SHARED_BUDGET_FILE = "s3_r43_shared_budget.json"
R43_FALLBACK_ORDER = ("d9_3fault", "transfer_fast_d11", "transfer_fast_d13", "transfer_accurate_d13", "d9_4fault",
                      "translations")
# round 2 (R2-D2): section 1 ends R4.3 (hits not reached: "not decided") when less than this is left of its step
R43_STEP_RESERVE_MIN = 10.0
# round 3 (R1-R1r2-M1, R2-R2r2-M1, R2-R2r2-M2): the transfer (step 03) and section 4 (step 07) end R4.3 in the same
# way, keeping this much of their own time limit for what follows (step 03: the rest of the evaluations, R4.4 and the
# files for NVIDIA's module; step 07: the check of the translations at the grid values, the write of the grid
# universe and, if time is left, the information curves)
TRANSFER_R43_RESERVE_MIN = 15.0
S4_R43_RESERVE_MIN = 20.0
S4_GRID_CHECK_MIN_LEFT = 12.0           # step 07 checks the translations at a further grid value only with this left
S4_CURVES_MIN_LEFT = 10.0               # step 07 computes the information curves only with this left after the write
# round 2 (R2-D7): flagged.csv of session 2 writes margin_f64 with 9 significant digits ("%.9g")
FLAGGED_MARGIN_REL_TOL = 1e-8
# round 2 (R2-D3): optional ledgers of an earlier, cut session-3 run (folder session3_prior/ of the code dataset)
S3_PRIOR_LEDGER_NAME = "s3_rule3_ledger_%s.json"

# ---- the small input files, SHA-256 as Kaggle listed them in FILES_COPIED.tsv of sessions 1 and 2 --------
SESSION2_FILES = {
    "fast_d9_T9_multi_hits_for_nvidia.json": "e4556317981bf42bda2961729ebdf5264ad793da14ff1f34b7978993afaab4c1",
    "fast_d9_T9_multi_flagged.csv": "06d31384be5cb4ccc230967f3dd677b26f9458241d91072b0a67b6805351558a",
    "fast_d9_T9_multi_summary.json": "7a2b5ed6822cf152bd92d77dfaf121d8b35561527d077b671e7bf2e2a2d66775",
    "fast_d9_T9_multi_X_paths.json": "7d35aa17eea3ff6c2af2c6f25b4ad213859e8911ad2fa0b181d60c112913e3a8",
    "fast_d9_T9_multi_Z_paths.json": "d71b86e433531db78044ddc3e1b2daa660f59aacdf2ff52b1488aa7057b082f5",
    "fast_d9_T9_multi_rule3_ledger.json": "19e9014da2b3c98b1b9621987c5eee42142ec922672d118412b512120bc737f6",
    "confirm_hits.csv": "f3cef411d21cc5ff931c4759ba04ff5ee6a502e1e378234e48832f0981f013b0",
    "confirm_summary.json": "f8f554b1cbc849f5bbbf2b500b26b9e9d3a5d00c7ec3ebadcd63e2ade3ab25b7",
}
SESSION1_FILES = {
    "compare_fast_d9_summary.json": "cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433",
    "compare_accurate_d13_summary.json": "cb993891657342a98a568525c0992813fcb87a601eeede091967b1c908c06690",
}
SESSION2_COUNTS = {"X": 283, "Z": 207}
FAM_CODE = {"A": 0, "B": 1, "C": 2}

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 4, 5, 6
_STOP = {"signal": None}


class InputError(Exception):
    """An input file is missing, is not the pinned file, or the files disagree with each other."""


class CertificateDefect(Exception):
    """A certificate module contradicted itself (e.g. my double-precision logits outside the enclosure)."""


class Stop(Exception):
    """kind: 'signal' (SIGTERM) or 'time' (the step's own time limit)."""

    def __init__(self, reason, kind="time"):
        Exception.__init__(self, reason)
        self.reason = reason
        self.kind = kind


class BudgetStop(Exception):
    """Round 3 (R1-R1r2-m4, R2-R2r2-m3): raised from inside a certificate when R4.3's budget runs out during it;
    caught by r43() itself (the certificate is then 'not reached'), never seen by a step."""


def _on_sigterm(signum, _frame):
    _STOP["signal"] = int(signum)


def install_sigterm():
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception as exc:
        log("WARNING: no SIGTERM handler: %r" % (exc,))


class Clock(object):
    """The soft time limit of a step (minutes; 0 = none) and SIGTERM."""

    def __init__(self, limit_min):
        self.t0 = time.time()
        self.limit = float(limit_min or 0.0)

    def check(self):
        if _STOP["signal"] is not None:
            raise Stop("signal %s" % (_STOP["signal"],), kind="signal")
        if self.limit > 0 and time.time() - self.t0 > 60.0 * self.limit:
            raise Stop("time limit of %g min" % (self.limit,), kind="time")

    def minutes(self):
        return (time.time() - self.t0) / 60.0

    def remaining_min(self):
        """Minutes left before the step's own time limit (inf when there is none)."""
        if self.limit <= 0:
            return float("inf")
        return self.limit - self.minutes()

    def check_signal(self):
        """Round 3: only the signal (used after a step has ended R4.3 at its time limit and finishes its work)."""
        if _STOP["signal"] is not None:
            raise Stop("signal %s" % (_STOP["signal"],), kind="signal")

    def signal_only(self):
        """A clock-like object whose check() raises only on a signal (round 3: for the work a step does after its
        time limit has ended R4.3, so that it can still write its results)."""
        return _SignalOnlyClock(self)


class _SignalOnlyClock(object):
    def __init__(self, clock):
        self._c = clock
        self.limit = clock.limit

    def check(self):
        self._c.check_signal()

    def minutes(self):
        return self._c.minutes()

    def remaining_min(self):
        return self._c.remaining_min()


def pk(p):
    return "%g" % (float(p),)


def code_fp():
    return code_fingerprint(extra=("search_multi.py", "scan_weight1.py", "certify_interval.py", "exact_matching.py",
                                   "transfer.py", "rate_sums.py", "s3_common.py", "s3_section4.py", "s3_summary.py",
                                   "session3.py"))


# ----------------------------------------------------------------------------
# inputs of sessions 1 and 2
# ----------------------------------------------------------------------------

def check_input_files(s1_dir, s2_dir):
    """{name: sha256}; raises InputError when a file is missing or is not the pinned file."""
    out = {}
    for folder, table in ((s1_dir, SESSION1_FILES), (s2_dir, SESSION2_FILES)):
        for name, want in sorted(table.items()):
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                raise InputError("%s is missing (the code dataset must carry it; kaggle/PASOS_KAGGLE_S3.md, paso 1)" % (path,))
            got = sha256_file(path)
            if got != want:
                raise InputError("%s has SHA-256 %s, not %s (the file written on Kaggle): it is not the session's file"
                                 % (path, got, want))
            out[name] = got
    return out


def _bool_cell(text):
    t = str(text).strip()
    if t == "True":
        return True
    if t == "False":
        return False
    if t in ("", "None"):
        return None
    raise InputError("unexpected cell %r (True, False or empty expected)" % (text,))


def load_session2(s1_dir, s2_dir):
    """The 490 hits of session 2 in the plan's order, with what session 2 said about them (information and
    R4.2), after the cross-checks of the input files.  Raises InputError."""
    shas = check_input_files(s1_dir, s2_dir)
    j = lambda name: read_json(os.path.join(s2_dir, name))
    hfn = j("fast_d9_T9_multi_hits_for_nvidia.json")
    summ = j("fast_d9_T9_multi_summary.json")
    led = j("fast_d9_T9_multi_rule3_ledger.json")
    conf = j("confirm_summary.json")
    for s1name, key, model_key in (("compare_fast_d9_summary.json", "fast_d9_T9", "fast"),
                                   ("compare_accurate_d13_summary.json", "accurate_d13_T13", "accurate")):
        cs = read_json(os.path.join(s1_dir, s1name))
        if cs.get("rule1") != "PASS":
            raise InputError("%s says RULE 1: %r; the rules search a model only with rule 1 passed" % (s1name, cs.get("rule1")))
        want = MARGIN_FAST if model_key == "fast" else MARGIN_ACCURATE
        if float((cs.get("margins") or {}).get(key, -1.0)) != want:
            raise InputError("%s: margin %r differs from the value written in the code (%r)"
                             % (s1name, (cs.get("margins") or {}).get(key), want))
    if int(led.get("prior_evaluations", -1)) + int(led.get("evaluations_started", -1)) != FAST_PRIOR_EVALUATIONS \
            or str(led.get("weights_sha256")) != FAST_SHA256 or int(led.get("cap", -1)) != RULE3_CAP:
        raise InputError("session 2's ledger of rule 3 does not give %d evaluations of the Fast model: %r"
                         % (FAST_PRIOR_EVALUATIONS, led))
    if int(conf.get("exit_code", -1)) != 30 or conf.get("hard"):
        raise InputError("session 2's confirmation summary is not 'confirmed, no real difference' (exit code %r, hard %r)"
                         % (conf.get("exit_code"), conf.get("hard")))
    flagged = {}
    with open(os.path.join(s2_dir, "fast_d9_T9_multi_flagged.csv"), "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("hit")).strip() != "1":
                continue
            key = (row["basis"], int(row["record"]))
            flagged[key] = row
    r42 = {}
    with open(os.path.join(s2_dir, "confirm_hits.csv"), "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["basis"], int(row["record"]))
            r42.setdefault(key, {"members": row["members"], "per_p": {}})
            if row["members"] != r42[key]["members"]:
                raise InputError("confirm_hits.csv lists two member lists for %r" % (key,))
            r42[key]["per_p"][pk(row["p"])] = {"confirmed_as_shipped": _bool_cell(row["confirmed_as_shipped"]),
                                               "mine_f64": _bool_cell(row["mine_f64"]),
                                               "copies_agree": _bool_cell(row["copies_agree"])}
    hits = []
    for bi, b in enumerate(BASES):
        rows = (hfn.get("rows") or {}).get(b) or []
        if int((hfn.get("hits_per_basis") or {}).get(b, -1)) != SESSION2_COUNTS[b] or len(rows) != SESSION2_COUNTS[b] \
                or (hfn.get("truncated") or {}).get(b):
            raise InputError("basis %s: the file for NVIDIA's module does not list the %d hits of session 2"
                             % (b, SESSION2_COUNTS[b]))
        sb = (summ.get("bases") or {}).get(b) or {}
        fam_n = dict((f, int(((sb.get("per_family") or {}).get(f) or {}).get("evaluated", -1))) for f in ("A", "B", "C"))
        for it in rows:
            rec = int(it["record"])
            mem = sorted(int(m) for m in it["members"])
            key = (b, rec)
            fl = flagged.get(key)
            if fl is None:
                raise InputError("hit %s:%d is not a hit in the flagged list" % key)
            if sorted(int(m) for m in fl["members"].split()) != mem:
                raise InputError("hit %s:%d: the member lists of the two files differ" % key)
            fam = fl["family"]
            lo = {"A": 0, "B": fam_n["A"], "C": fam_n["A"] + fam_n["B"]}[fam]
            hi = lo + fam_n[fam]
            if not (lo <= rec < hi):
                raise InputError("hit %s:%d: family %s, but its record lies outside that family's records" % (b, rec, fam))
            c = r42.get(key)
            if c is None or sorted(int(m) for m in c["members"].split()) != mem:
                raise InputError("hit %s:%d is missing from confirm_hits.csv or has other members there" % key)
            s2 = {}
            for p in PLAN_PS:
                s2[pk(p)] = {"pymatching_alone_correct": fl["pm_alone_ok_p%g" % (p,)].strip() == "1",
                             "pipeline_f64_correct": fl["pipeline_f64_ok_p%g" % (p,)].strip() == "1"}
            try:
                # round 2 (R2-D7): what session 2 wrote for the hit, compared with the re-evaluation in section 1
                s2_flagged = {"symptom_weight": int(fl["symptom_weight"]), "residual_weight": int(fl["residual_weight"]),
                              "margin_f64": float(fl["margin_f64"]), "obs": int(fl["obs"])}
            except (KeyError, TypeError, ValueError) as exc:
                raise InputError("hit %s:%d: the flagged list lacks a readable symptom_weight, residual_weight, "
                                 "margin_f64 or obs (%r)" % (b, rec, exc))
            hits.append({"id": "%s:%d" % (b, rec), "basis": b, "record": rec, "members": mem, "n_faults": len(mem),
                         "family": fam, "order_key": [0 if len(mem) == 3 else 1, FAM_CODE[fam], bi, rec],
                         "session2": s2, "session2_flagged": s2_flagged,
                         "r42": dict((q, c["per_p"].get(q, {}).get("confirmed_as_shipped"))
                                     for q in (pk(p) for p in PLAN_PS))})
    flagged_ids = set("%s:%d" % k for k in flagged)
    if flagged_ids != set(h["id"] for h in hits):
        raise InputError("the flagged list and the file for NVIDIA's module list different hits")
    hits.sort(key=lambda h: h["order_key"])
    paths = {}
    for b in BASES:
        pj = j("fast_d9_T9_multi_%s_paths.json" % (b,))
        paths[b] = {"w_min": pj.get("w_min"), "kept_mechanism_paths": [[int(m) for m in p] for p in pj["kept_mechanism_paths"]]}
    circuits = dict((b, ((summ.get("bases") or {}).get(b) or {}).get("circuit_sha256")) for b in BASES)
    n_mech = dict((b, ((summ.get("bases") or {}).get(b) or {}).get("num_mechanisms")) for b in BASES)
    return {"hits": hits, "paths": paths, "circuit_sha256": circuits, "num_mechanisms": n_mech, "input_sha256": shas,
            "fast_prior": FAST_PRIOR_EVALUATIONS}


# ----------------------------------------------------------------------------
# circuits, mechanisms, matchers, oracles, fault frames
# ----------------------------------------------------------------------------

class Codes(object):
    """Lazily built per (d, basis): search_multi.BasisState (T = d, p = 0.006 and 0.003, mechanism index of
    the undecomposed model at p = 0.006), exact-matching oracles per p, and the fault frame."""

    def __init__(self):
        self.states, self.oracles, self.frames = {}, {}, {}

    def state(self, d, basis):
        key = (int(d), basis)
        if key not in self.states:
            t0 = time.time()
            cfg = sm.make_config(d=int(d), T=int(d), ps=list(PLAN_PS), bases=[basis], a_graph_p=REF_P)
            self.states[key] = sm.BasisState(cfg, basis)
            log("d=%d basis %s: %d detectors, %d mechanisms; circuits %s (%.1f s)"
                % (d, basis, self.states[key].ndet, self.states[key].n_mech,
                   json.dumps(self.states[key].circuit_sha256, sort_keys=True), time.time() - t0))
        return self.states[key]

    def oracle(self, d, basis, p):
        key = (int(d), basis, pk(p))
        if key not in self.oracles:
            st = self.state(d, basis)
            try:
                o = em.MatchingOracle.from_circuit(st.circuits[float(p)], name="d%d_%s_p%s" % (d, basis, pk(p)))
            except AssertionError as exc:
                # exact_matching.py refuses to work when its rebuild of the graph differs from the matcher's
                raise CertificateDefect("R4.4 oracle d=%d basis %s p=%s refused: %s" % (d, basis, pk(p), str(exc)[:2000]))
            self.oracles[key] = o
            log("oracle d=%d basis %s p=%s: %d edges; rebuild from the model equals matcher.edges(): %s; %s; rho %.3g"
                % (d, basis, pk(p), o.graph.n_edges, (o.dem_check or {}).get("ok"),
                   o.discretisation["delta_source"], o.rho))
        return self.oracles[key]

    def frame(self, d, basis):
        key = (int(d), basis)
        if key not in self.frames:
            self.frames[key] = tr.CodeFrame(self.state(d, basis))
        return self.frames[key]

    def clear_caches(self):
        for o in self.oracles.values():
            o.clear_cache()

    def oracle_info(self):
        out = {}
        for (d, b, p), o in sorted(self.oracles.items()):
            out["d%d_%s_p%s" % (d, b, p)] = {"discretisation": o.discretisation, "dem_check_ok": (o.dem_check or {}).get("ok"),
                                             "max_relative_weight_difference": (o.dem_check or {}).get(
                                                 "max_relative_weight_difference"), "n_edges": o.graph.n_edges}
        return out


def dets_obs(st, sets):
    """Detection events (N, ndet) and observable flips (N,) of sets of any size (XOR of the members)."""
    N = len(sets)
    dets = np.zeros((N, st.ndet), dtype=np.uint8)
    obs = np.zeros(N, dtype=np.uint8)
    for r, s in enumerate(sets):
        if len(set(s)) != len(s):
            raise AssertionError("set %r has a repeated mechanism" % (s,))
        for m in s:
            dets[r] ^= st.sym[int(m)]
            obs[r] ^= st.obsv[int(m)]
    return dets, obs


def load_model(path, key, expect_sha):
    net = model.load_net(path, require_release_shape=True, expect_sha256=expect_sha)
    mid = str(net.metadata.get("model_id", "")).strip()
    if {"fast": "1", "accurate": "4"}[key] != mid:
        raise InputError("%s: model_id %r is not the %s model" % (path, mid, key))
    ci.register(key, net)
    return net


def zero_syndrome(net, d, basis):
    """Stop rule 2 on my copy at (d, T = d): the decisions equal to 1 on the zero syndrome."""
    import scan_weight1
    z = scan_weight1.zero_syndrome_check(net, int(d), int(d), basis, None, "fused")
    return int(z["f64"]["n_decisions_on"]), z["f64"]


def my_copy(net, st, sets, ledger, clock=None):
    """My copy in double precision (pipeline.run_network, mode f64) and PyMatching alone and the pipeline
    at both p, on a list of sets (every set counted in the ledger BEFORE the pass).  Returns a dict of
    arrays (dets, obs, x, logits, dec, pre_L, residual, margin) and per-p lists (base, fin, hit, both)."""
    if clock is not None:
        clock.check()
    N = len(sets)
    dets, obs = dets_obs(st, sets)
    ledger.start(N)
    o = pipeline.run_network(net, dets, st.d, st.T, st.basis, mode="f64", keep_logits=N)
    lg = o["logits"]
    out = {"dets": dets, "obs": obs, "logits": lg, "dec": pipeline.threshold(lg), "pre_L": o["pre_L"],
           "residual": o["residual"], "margin": o["margin_dec"], "n_dec_on": o["n_dec_on"], "per_p": {}}
    for p in PLAN_PS:
        base = pipeline.pm_decode(st.matchers[p], dets)
        fin = (o["pre_L"] ^ pipeline.pm_decode(st.matchers[p], o["residual"])).astype(np.uint8)
        out["per_p"][pk(p)] = {"base": base, "fin": fin, "hit": (fin != obs) & (base == obs),
                               "pipeline_wrong": fin != obs, "pymatching_alone_wrong": base != obs}
    return out


def pm_alone(st, sets):
    """PyMatching alone at both p on sets of any size (no network: nothing counted in a ledger)."""
    dets, obs = dets_obs(st, sets)
    out = {"dets": dets, "obs": obs, "per_p": {}}
    for p in PLAN_PS:
        base = pipeline.pm_decode(st.matchers[p], dets)
        out["per_p"][pk(p)] = {"base": base, "fails": base != obs}
    return out


_R43 = {"loaded": False, "backend": None, "failures": None, "error": None}


def r43_backend():
    """The rigorous library of R4.3 for this process (certify_interval.load_rigorous_backend: gmpy2, else
    mpmath.iv), loaded once; None when neither can be used (every R4.3 is then 'not decided')."""
    if not _R43["loaded"]:
        _R43["loaded"] = True
        try:
            b, failures = ci.load_rigorous_backend()
            _R43["backend"], _R43["failures"] = b, failures
            log("R4.3: rigorous library %s %s%s%s" % (b.name, b.version, "" if b.mpfr_version is None else
                                                     " (MPFR %s)" % (b.mpfr_version,),
                                                     " -- THE FALLBACK (mpmath interval arithmetic): R4.3's budget is "
                                                     "shared by the whole session" if b.fallback else ""))
            for f in failures:
                log("R4.3: %s could not be used: %s" % (f["backend"], f["error"]))
        except Exception as exc:
            _R43["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:1000])
            log("R4.3: NO rigorous library could be used (%s); every R4.3 is 'not decided'" % (_R43["error"],))
    return _R43["backend"]


def r43_backend_info():
    b = r43_backend()
    info = ci.backend_info(b) or {"name": None}
    info.update({"failures_before_it": _R43["failures"], "error": _R43["error"], "gmpy2_pin": GMPY2_PIN,
                 "gmpy2_is_the_pinned_version": (b.version == GMPY2_PIN) if (b is not None and b.name == "gmpy2") else None})
    return info


class R43SharedBudget(object):
    """With the fallback only (mpmath interval arithmetic): PLAN_SESION_3.md section 6 (2026-11-19) puts every
    R4.3 of the session inside R4.3's budget, in the order R43_FALLBACK_ORDER (3-fault hits at d = 9, transferred
    hits Fast d = 11 then 13, Accurate images at d = 13, 4-fault hits at d = 9, translations of section 4).
    One JSON file in the output folder, written after every certificate, never reset; its budget is the one
    given by the step that creates it (section 1, the run script's R4.3 budget) and is kept by the later steps."""

    def __init__(self, out_dir, budget_min):
        self.path = os.path.join(out_dir, R43_SHARED_BUDGET_FILE)
        if os.path.isfile(self.path):
            self.d = read_json(self.path)
        else:
            self.d = {"budget_min": float(budget_min), "spent_s": {}, "certificates": {}, "order": list(R43_FALLBACK_ORDER),
                      "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            self.save()

    def remaining_s(self):
        return 60.0 * float(self.d["budget_min"]) - sum(float(v) for v in self.d["spent_s"].values())

    def exhausted(self):
        return self.remaining_s() <= 0.0

    def spend(self, category, seconds):
        c = str(category)
        self.d["spent_s"][c] = float(self.d["spent_s"].get(c, 0.0)) + float(seconds)
        self.d["certificates"][c] = int(self.d["certificates"].get(c, 0)) + 1
        self.save()

    def save(self):
        write_json(self.path, self.d)

    def info(self):
        out = dict(self.d)
        out["remaining_s"] = self.remaining_s()
        return out


def r43(model_key, st, ev, k, ledger, budget=None, category=None, clock=None, budget_left_s=None):
    """R4.3 (certify_interval.certify, as it is) for row k of a my_copy result.
    The verdict ('holds') is the RIGOROUS certificate (PLAN_SESION_3.md section 6, 2026-11-19): tanh enclosed at
    the interval ends by the library of r43_backend(), with no assumption about numpy's tanh or exp.  As
    information, the certificate that assumes 1e-13 for numpy's tanh and exp: out[R43_INFO_KEY] (True / False).
    Each interval pass is a forward pass: 2 evaluations in the ledger.  budget: the R43SharedBudget (fallback
    only; spent per category): when it is spent the result is 'not decided' and nothing is evaluated.  clock:
    its check() is called between batches of library calls (a time limit or a signal raises Stop from inside).
    budget_left_s: the seconds left of R4.3's budget when no shared budget is used (section 1 with MPFR).
    Round 3 (R1-R1r2-m4, R2-R2r2-m3): the budget is also enforced INSIDE the certificate: when the seconds left of
    the shared budget (or budget_left_s) are used up while it runs, it stops between two batches of library calls
    and the result is 'not reached' (holds None); its seconds are spent and its evaluation stays counted."""
    backend = r43_backend()
    if backend is None:
        return {"holds": None, R43_INFO_KEY: None, "reason": "not decided: no rigorous library for tanh could be used "
                                                             "(%s)" % (_R43["error"],)}
    if budget is not None and budget.exhausted():
        return {"holds": None, R43_INFO_KEY: None, "budget_category": category,
                "reason": "not reached: R4.3's budget, shared by the whole session with the fallback (%s), is spent "
                          "(PLAN_SESION_3.md section 6)" % (backend.name,)}
    left = float("inf")
    if budget is not None:
        left = min(left, budget.remaining_s())
    if budget_left_s is not None:
        left = min(left, float(budget_left_s))
    if left <= 0.0:
        return {"holds": None, R43_INFO_KEY: None, "budget_category": category,
                "reason": "not reached: R4.3's budget is spent"}
    x = encode.encode(ev["dets"][k:k + 1], st.d, st.T, st.basis)[0]
    ledger.start(1)
    t0 = time.time()

    def _interrupt():
        if clock is not None:
            clock.check()
        if time.time() - t0 > left:
            raise BudgetStop("R4.3's budget ran out during the certificate")

    try:
        holds, n_unc, ratio, det = ci.certify(model_key, x, ev["dec"][k], basis=st.basis, logits_fp64=ev["logits"][k],
                                              max_listed=10, rigorous=backend, interrupt=_interrupt)
    except BudgetStop:
        return {"holds": None, R43_INFO_KEY: None, "budget_category": category, "r43_backend": backend.name,
                "seconds": time.time() - t0, "cut_inside_the_certificate": True,
                "reason": "not reached: R4.3's budget ran out during the certificate (%s; %.1f s used, %.1f s were left)"
                          % ("shared by the whole session with the fallback" if budget is not None else
                             "of section 1", time.time() - t0, left)}
    finally:
        if budget is not None:
            budget.spend(category, time.time() - t0)
    if det.get("f64_logits_inside") is False or det.get("f64_logits_give_these_decisions") is False:
        raise CertificateDefect("R4.3: my double-precision logits lie outside the enclosure (%s voxels) or do not give "
                                "the decisions: a defect of certify_interval.py (or numpy's tanh / exp worse than the "
                                "1e-13 that this consistency check uses); the session stops"
                                % (det.get("n_f64_logits_outside"),))
    keep = ("n_decision_voxels", "n_certified_positive", "n_certified_negative", "n_uncertain", "n_contradicting",
            "min_abs_centre", "max_radius", "min_gap", "finite", "f64_logits_inside", "n_f64_logits_outside",
            "uncertain_voxels", "contradicting_voxels", "n_uncertain_outside_the_decisions", "seconds", "reason",
            "bounds", "rigorous")
    out = dict((key, det.get(key)) for key in keep)
    out.update({"holds": bool(holds), "min_margin_over_radius": float(ratio), "r43_backend": backend.name,
                "max_radius_per_layer": [l.get("max_radius") for l in det.get("layers") or []]})
    if budget is not None:
        out["budget_category"] = category
    # information only: the certificate that assumes 1e-13 for numpy's tanh and exp
    ledger.start(1)
    h2, n2, ratio2, det2 = ci.certify(model_key, x, ev["dec"][k], basis=st.basis, logits_fp64=ev["logits"][k],
                                      max_listed=3)
    if det2.get("f64_logits_inside") is False:
        raise CertificateDefect("R4.3 (the 1e-13 version, information): my double-precision logits lie outside the "
                                "enclosure (%s voxels): a defect of certify_interval.py; the session stops"
                                % (det2.get("n_f64_logits_outside"),))
    out[R43_INFO_KEY] = bool(h2)
    out["numpy_1e13_information"] = {"holds": bool(h2), "n_uncertain": int(n2), "min_margin_over_radius": float(ratio2),
                                     "max_radius": det2.get("max_radius"), "seconds": det2.get("seconds"),
                                     "agrees_with_the_verdict": bool(h2) == bool(holds),
                                     "note": "information only: it assumes 1e-13 for numpy's tanh and exp; the verdict "
                                             "is the rigorous certificate"}
    return out


def numpy_1e13_counts(r43_records):
    """Information: the 1e-13 version of R4.3 against the rigorous verdict, over a list of r43() records."""
    recs = [r or {} for r in r43_records]
    both = [r for r in recs if r.get("holds") is not None and r.get(R43_INFO_KEY) is not None]
    return {"holds_with_it": sum(1 for r in recs if r.get(R43_INFO_KEY) is True),
            "fails_with_it": sum(1 for r in recs if r.get(R43_INFO_KEY) is False),
            "rigorous_holds_1e13_fails": sum(1 for r in both if r["holds"] and not r[R43_INFO_KEY]),
            "rigorous_fails_1e13_holds": sum(1 for r in both if (not r["holds"]) and r[R43_INFO_KEY]),
            "note": "information only (PLAN_SESION_3.md section 6, 2026-11-19): the certificate that assumes 1e-13 for "
                    "numpy's tanh and exp; the verdict of R4.3 is the rigorous certificate"}


_R44_KEEP = ("holds", "decided", "reason", "obs", "pre_L", "right_class_s", "right_class_sp", "n_events_s",
             "n_events_sp", "W_s_right", "W_s_wrong", "W_sp_right", "W_sp_wrong", "gap_s", "gap_sp",
             "s_right_strictly_lighter", "sp_wrong_strictly_lighter", "delta_s", "delta_sp", "delta_source",
             "delta_fallback_information", "events_s", "events_sp", "matching_s", "matching_sp")


def r44(oracle, ev, k):
    """R4.4 (exact_matching.r44_verdict, as it is) for row k of a my_copy result at the oracle's p."""
    v = em.r44_verdict(oracle, ev["dets"][k], int(ev["obs"][k]), int(ev["pre_L"][k]), ev["residual"][k])
    out = dict((key, v.get(key)) for key in _R44_KEEP)
    try:
        x1 = em.crosscheck_pymatching(oracle, ev["dets"][k])
        x2 = em.crosscheck_pymatching(oracle, ev["residual"][k])
        out["crosscheck_information"] = {
            "s": dict((a, x1.get(a)) for a in ("classes_agree", "weight_agrees", "pm_class", "pm_weight",
                                               "edges_boundary_is_the_symptom", "edges_parity_is_pm_class")),
            "s_prime": dict((a, x2.get(a)) for a in ("classes_agree", "weight_agrees", "pm_class", "pm_weight",
                                                     "edges_boundary_is_the_symptom", "edges_parity_is_pm_class"))}
    except Exception as exc:
        out["crosscheck_information"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    return out


def pm_r44(oracle, dets, obs):
    """The analogue of R4.4 for PyMatching alone (exact_matching.pm_failure_verdict, as it is)."""
    v = em.pm_failure_verdict(oracle, dets, int(obs))
    return dict((key, v.get(key)) for key in ("holds", "decided", "reason", "obs", "n_events_s", "W_s_right", "W_s_wrong",
                                              "gap", "delta", "delta_source", "delta_fallback_information"))


def verdict(steps):
    """steps: [(name, True / False / None)].  'not demonstrated' (with the failing steps) as soon as one
    step fails; else 'not decided' (with the steps not decided); else 'demonstrated'."""
    failed = [n for n, v in steps if v is False]
    undecided = [n for n, v in steps if v is None]
    if failed:
        return {"verdict": "not demonstrated", "failing_steps": failed, "undecided_steps": undecided}
    if undecided:
        return {"verdict": "not decided", "failing_steps": [], "undecided_steps": undecided}
    return {"verdict": "demonstrated", "failing_steps": [], "undecided_steps": []}


# ----------------------------------------------------------------------------
# ledgers of rule 3 and checkpoints
# ----------------------------------------------------------------------------

def prior_evaluations(key, s3_prior_dir=None):
    """(prior, info): the evaluations of the model counted before this run.  Sessions 1-2: Fast 121,908
    (checked against session 2's ledger by load_session2), Accurate 0.  Round 2 (R2-D3): when the optional
    folder s3_prior_dir (session3_prior/ of the code dataset, kaggle/PASOS_KAGGLE_S3.md) holds the ledger
    s3_rule3_ledger_<model>.json of the LAST earlier session-3 run, its prior_evaluations + evaluations_started
    become this run's prior (that file's prior already holds the runs before it).  The file must be a ledger of
    the same weights and cap with a prior of at least sessions 1-2's: raises InputError otherwise.  Adding an
    earlier run can only make the guard of rule 3 stop sooner."""
    sha, base = (FAST_SHA256, FAST_PRIOR_EVALUATIONS) if key == "fast" else (ACCURATE_SHA256, ACCURATE_PRIOR_EVALUATIONS)
    info = {"sessions_1_2": base, "earlier_session3_ledger": None, "earlier_session3_evaluations": 0, "prior": base}
    if not s3_prior_dir:
        return base, info
    path = os.path.join(s3_prior_dir, S3_PRIOR_LEDGER_NAME % (key,))
    if not os.path.isfile(path):
        return base, info
    try:
        d = read_json(path)
        p_old, started, cap = int(d["prior_evaluations"]), int(d["evaluations_started"]), int(d["cap"])
        w_old = str(d["weights_sha256"])
    except Exception as exc:
        raise InputError("%s is not a readable ledger of rule 3 (%r)" % (path, exc))
    if w_old != sha or cap != RULE3_CAP or p_old < base or started < 0 or p_old + started > RULE3_CAP:
        raise InputError("%s is not a session-3 ledger of the %s model (weights %s, cap %d, prior %d >= %d, started %d "
                         "expected): it cannot be added to the prior of rule 3" % (path, key, w_old, cap, p_old, base, started))
    info.update({"earlier_session3_ledger": {"file": path, "sha256": sha256_file(path), "prior_evaluations": p_old,
                                             "evaluations_started": started},
                 "earlier_session3_evaluations": p_old + started - base, "prior": p_old + started})
    return p_old + started, info


def ledger(out_dir, key, s3_prior_dir=None):
    """The ledger of rule 3 of one model in session 3's output folder (search_multi.Ledger, as it is:
    write-ahead, never reset, no evaluation past the cap).  Prior: sessions 1-2 (Fast 121,908; Accurate 0),
    plus an earlier cut session-3 run when s3_prior_dir carries its ledger (prior_evaluations)."""
    sha = FAST_SHA256 if key == "fast" else ACCURATE_SHA256
    prior, _info = prior_evaluations(key, s3_prior_dir)
    return sm.Ledger(os.path.join(out_dir, "s3_rule3_ledger_%s.json" % (key,)), sha, RULE3_CAP, prior)


def ledger_text(L):
    return {"evaluations_started_in_session3": L.started, "prior_evaluations": int(L.d["prior_evaluations"]),
            "total": L.started + int(L.d["prior_evaluations"]), "cap": int(L.d["cap"]), "allowance_left": L.allowance()}


class Checkpoint(object):
    """A JSON checkpoint {fingerprint, items, extra} written atomically.  A checkpoint of other code,
    weights, inputs or arguments is refused (restart moves it aside)."""

    def __init__(self, path, fingerprint, restart=False, every_s=120.0):
        self.path, self.fingerprint, self.every = path, fingerprint, float(every_s)
        self.items, self.extra = {}, {}
        self.last = time.time()
        self.resumed = False
        if os.path.isfile(path):
            if restart:
                os.replace(path, "%s.stale.%d" % (path, int(time.time())))
            else:
                old = read_json(path)
                if old.get("fingerprint") != fingerprint:
                    raise InputError("the checkpoint %s belongs to other code, weights, inputs or arguments; nothing "
                                     "was done (--restart moves it aside; the ledgers keep counting)" % (path,))
                self.items = old.get("items") or {}
                self.extra = old.get("extra") or {}
                self.resumed = True
                log("resumed from %s: %d items stored" % (path, len(self.items)))

    def save(self):
        write_json(self.path, {"fingerprint": self.fingerprint, "items": self.items, "extra": self.extra,
                               "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        self.last = time.time()

    def maybe_save(self):
        if time.time() - self.last >= self.every:
            self.save()


def fingerprint(**parts):
    return sha256_text(json.dumps(parts, sort_keys=True, default=str))


def finite_or_none(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None
