#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
search6.py -- the candidate machinery of session 6 of Idea A (PLAN_SESION_6.md sections 1, 3 and 7, third text of
2026-11-22, written before anything of it ran): the Fast model's search at ONE distance, d' = 17, T = 17, both bases,
p = 0.006 and 0.003, among the subsets of five to eight mechanisms of ONE minimum-weight logical path per basis.
It EXTENDS session 5's code (search5.py and search4.py are imported and unchanged): how a batch is screened,
re-evaluated in double precision, compared and recorded is search5.Search5._evaluate, as it ran at d' = 17 in
session 5; what the plan of session 6 fixes differently is written here.  Nothing from NVIDIA is imported.

THIS FILE AND s6_families.py "PRODUCE AND EVALUATE CANDIDATES": with the files of earlier sessions that they use,
they are what the fingerprint of a resumed search covers (plan section 7 a; code_fp6).  The port check, the checks
after the families, the reports, the ledger and rule 4 are in other files (s6_search_step.py, s6_ledger.py,
s6_rule4.py, s6_summary.py), so that a correction there does not prevent a later start from reading the stored
candidates (plan section 7 b).

WHAT IS SEARCHED (plan section 1)
  * A candidate is a set of 5 to 8 distinct mechanisms of the undecomposed model of one basis at d' = 17 (index =
    position at p = 0.006); its canonical form is the increasing list of its indices.  Candidates are deduplicated as
    sets within a basis across all families.
  * Path 1 of a basis is the exact minimum-weight logical path of the plain Dijkstra on the matcher's graph at
    p = 0.006, each edge mapped to its undecomposed mechanism (search4.find_near_min_paths with NO randomised run,
    search_multi.map_paths_to_mechanisms).  It is computed again and compared with the stored list of session 5,
    order included: a different set, or the same set in another order (the reverse included), is a DEFECT (exit 5 of
    the step, 13 of the session) before any candidate is screened.  Its 17 mechanisms must add up to an empty
    syndrome and flip the observable.
  * Families, in this order, basis X then Z inside each:
        A5  ALL subsets of five mechanisms of path 1, in the order of itertools.combinations over the path in path
            order                                                                    6,188 per basis
        A6  ALL subsets of six                                                       12,376 per basis
        A7  a uniform sample without replacement of 400 of the 19,448 subsets of seven, evaluated in the order in
            which numpy's choice returns them (seeds 20266003 X, 20266004 Z)
        A8  the same with 300 of the 24,310 subsets of eight (seeds 20266005 X, 20266006 Z)
        R7  for each hit of A8 of the basis (a hit in double precision), in evaluation order, its eight subsets of
            seven in the order of itertools.combinations over the hit's mechanisms in path order; a subset already
            evaluated in any family is skipped and not counted; at most 300 per basis
  * The indices drawn for A7 and A8 are drawn once, at the first start, and kept in the checkpoint with numpy's
    version: a resumed start uses the stored indices (the stream of Generator.choice is not promised across versions).

HOW A CANDIDATE IS EVALUATED (plan section 3): as session 5 (search5.Search5._evaluate), with these differences:
  * NO BATCH IS SCREENED UNLESS 256 EVALUATIONS OF THE ALLOWANCE OF 5,500 ARE LEFT (_ended_reason), so that every
    candidate of a screened batch can be re-evaluated; the search then ends there ("the allowance ended"); the
    allowance is over all runs of the session (it is read from the ledger).  The same holds for the passes that the
    ledger leaves to the rows of the search: no batch unless 2 x 256 of them are left;
  * the checkpoint is written after EVERY batch (plan section 7 a);
  * a start screens only after the port check of THIS start (plan section 7 c), and a start whose checkpoint cannot
    be resumed although the ledger counts screened candidates screens nothing: it is refused (plan section 7 e).

INTERFACES (s6_search_step.py, the self-checks)
  make_config(**overrides)        the plan's configuration (+ run options)
  World6(cfg).build()             the circuits, mechanisms and matchers at (d, T) per basis, the pins, path 1
  fingerprints(cfg, sha, world, screen dtype)   (data, code, both): what a resumed start compares
  start_plan(cfg, ledger, data, code)           what this start does with the search (fresh, resume, ended, read
                                                only), or InputError (refused)
  Search6(net, screen, cfg, world, ledger, passes)   .open(), .run(), .save_checkpoint(), .flags_of(basis)
"""
from __future__ import annotations

import collections
import json
import math
import os
import shutil
import time

import search5 as S5          # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before anything initialises cuBLAS
import numpy as np

import circuit
import s3_common as C
import s5b_core as K5
import s6_core as K
import s6_families as F
import search4 as S4
import search_multi as sm
from _util import code_fingerprint, log, read_json, sha256_file, sha256_text

FAM_CODE = dict((f, i) for i, f in enumerate(K.FAMILIES))            # the codes of the store's 'family' column
FAM_NAME = dict((i, f) for f, i in FAM_CODE.items())
FLAG_REEVALUATED, FLAG_SCREEN_HIT = S5.FLAG_REEVALUATED, S5.FLAG_SCREEN_HIT
FLAG_SCREEN_IN_MARGIN, FLAG_SAMPLE = S5.FLAG_SCREEN_IN_MARGIN, S5.FLAG_SAMPLE
FLAG_NOT_REEVALUATED, FLAG_INCOMPLETE_BATCH = S5.FLAG_NOT_REEVALUATED, S5.FLAG_INCOMPLETE_BATCH
ALLOWANCE_STOP = "the allowance ended"                              # plan section 3 (counted)
GUARD_STOP = "the passes that the ledger leaves to the rows of the search are used"
NO_SCREEN_STOP = "this start screens nothing"
SCREEN_STOP = S4.SCREEN_STOP
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED, EXIT_HITS = 0, 1, 2, 4, 5, 6, 8
EXIT_SCREEN_DISAGREES = 15
PORT_CHECK_FILE = "port_check_d%d.json"

InputError = C.InputError
Defect = S4.Defect
ScreenDisagreement = S4.ScreenDisagreement
Stop = S4.Stop
_now = S4._now
pk = K.pk


def code_fp6():
    """SHA-256 over the files that produce and evaluate candidates (plan section 7 a): the numerical sources of the
    pipeline (_util.code_fingerprint's own list), the modules of sessions 2, 4 and 5 that this search uses, and the
    two new ones.  NOT the reports, the checks after the search, the ledger or rule 4."""
    return code_fingerprint(extra=("search_multi.py", "search4.py", "search5.py", "screen_torch.py", "s5b_core.py",
                                   "s6_families.py", "search6.py"))


tag_of = K.search_tag                   # 's6_fast_d17'
search_dir = K.search_dir               # <out>/search_d17


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

def _plan_numbers():
    return {
        "d": K.D, "T": K.T, "ps": list(K.PS), "bases": list(K.BASES), "ref_p": K.REF_P,
        "families": list(K.FAMILIES), "sizes": dict(K.FAM_SIZE), "kinds": dict(K.FAM_KIND),
        "sample_n": dict(K.SAMPLE_N), "sample_seeds": json.loads(json.dumps(K.SAMPLE_SEEDS)),
        "r7_parent": K.R7_PARENT, "r7_max": K.R7_MAX,
        "path1": dict((b, list(K.PATH1[b])) for b in K.BASES), "path1_weight": dict(K.PATH1_WEIGHT),
        "path_weight_rel_tol": K.PATH_WEIGHT_REL_TOL,
        "circuits": json.loads(json.dumps(K.CIRCUITS_D17)), "n_mech": dict(K.N_MECH_D17),
        "min_size": K.MIN_SIZE, "max_size": K.MAX_SIZE, "margin": K.MARGIN_FAST,
        "delta_near_limit": K.DELTA_NEAR_LIMIT, "delta_all_limit": K.DELTA_ALL_LIMIT,
        "near_threshold": K.NEAR_THRESHOLD, "sample_denominator": K.SAMPLE_DENOMINATOR, "batch": K.BATCH,
        "f64_allowance": K.F64_ALLOWANCE, "f64_reserve": K.F64_RESERVE,
        "two_path_sample": K.TWO_PATH_SAMPLE, "two_path_seeds": dict(K.TWO_PATH_SEEDS),
        "port_check_seeds": dict(K.PORT_CHECK_SEEDS), "port_check_shots": K.PORT_CHECK_SHOTS,
        "port_check_path_subsets_per_size": K.PORT_CHECK_PATH_SUBSETS_PER_SIZE,
        "port_check_random_sets": K.PORT_CHECK_RANDOM_SETS,
        "list_limit": K.LIST_LIMIT, "order_chunk": K.ORDER_CHUNK, "nvidia_min_rows": K.NVIDIA_MIN_ROWS,
        "ledger_table": json.loads(json.dumps(K.LEDGER_TABLE)),
    }


PLAN_KEYS = tuple(sorted(_plan_numbers()))


def make_config(**overrides):
    """The plan's configuration (the self-checks override some keys: a smaller distance, smaller samples, ...)."""
    cfg = _plan_numbers()
    d = int(overrides.get("d", cfg["d"]))
    cfg.update({
        # run options (not the plan's numbers)
        "out": None, "tag": tag_of(d), "ledger_path": None, "passes_path": None, "port_check_path": None,
        "inputs_dir": None, "prior_dir": None, "earlier_runs": None, "time_limit_min": 0.0, "stop_after": None,
        "check_rule2": True, "check_pins": True, "keep_decisions": True, "verify_after": True, "no_screen": False,
        "require_port_check": True, "start_id": None, "extra": {},
    })
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError("unknown configuration key %r" % (k,))
        cfg[k] = v
    return cfg


def differences_from_plan(cfg):
    plan = _plan_numbers()
    return [k for k in PLAN_KEYS if json.dumps(cfg[k], sort_keys=True) != json.dumps(plan[k], sort_keys=True)]


def validate_config(cfg):
    """Raises ValueError on a configuration the program refuses."""
    bases = list(cfg["bases"])
    if not bases or len(set(bases)) != len(bases) or any(b not in ("X", "Z") for b in bases):
        raise ValueError("bases must be X and/or Z, each once; got %r" % (bases,))
    ps = [float(p) for p in cfg["ps"]]
    if not ps or len(set(ps)) != len(ps) or float(cfg["ref_p"]) not in ps:
        raise ValueError("ps must list distinct values including ref_p; got %r, ref_p %r" % (ps, cfg["ref_p"]))
    lo, hi = int(cfg["min_size"]), int(cfg["max_size"])
    if not (1 <= lo <= hi):
        raise ValueError("sizes must satisfy 1 <= min_size <= max_size")
    fams = list(cfg["families"])
    if not fams or len(set(fams)) != len(fams) or any(f not in FAM_CODE for f in fams):
        raise ValueError("families must be taken from %r, each once; got %r" % (K.FAMILIES, fams))
    for f in fams:
        k, kind = int(cfg["sizes"][f]), cfg["kinds"][f]
        if not (lo <= k <= hi):
            raise ValueError("family %s has size %d, outside %d..%d" % (f, k, lo, hi))
        if kind not in ("all", "sample", "children"):
            raise ValueError("family %s: unknown kind %r" % (f, kind))
        if kind == "sample":
            if int(cfg["sample_n"][f]) < 0:
                raise ValueError("family %s: a negative sample size" % (f,))
            for b in bases:
                int(cfg["sample_seeds"][f][b])
        if kind == "children":
            p = cfg["r7_parent"]
            if p not in fams or fams.index(p) >= fams.index(f) or int(cfg["sizes"][p]) != k + 1:
                raise ValueError("family %s takes its candidates from the hits of %r, which must come before it and "
                                 "have one mechanism more" % (f, p))
            if int(cfg["r7_max"]) < 0:
                raise ValueError("a negative ceiling for family %s" % (f,))
    if int(cfg["batch"]) < 1 or int(cfg["f64_allowance"]) < 0 or int(cfg["f64_reserve"]) < 0:
        raise ValueError("batch must be >= 1, the double-precision allowance and its reserve >= 0")
    if int(cfg["d"]) < 3 or int(cfg["d"]) % 2 == 0 or int(cfg["T"]) < 2:
        raise ValueError("d must be odd and >= 3, T >= 2")
    for b in bases:
        int(cfg["two_path_seeds"][b])
        int(cfg["port_check_seeds"][b])
    for key in ("out", "ledger_path", "passes_path"):
        if not cfg.get(key):
            raise ValueError("%s is needed" % (key,))
    return True


def family_budget(cfg, fam, path_len):
    """What one basis may evaluate in a family: all subsets, the sample's size, or R7's ceiling."""
    kind = cfg["kinds"][fam]
    if kind == "all":
        return F.comb(int(path_len), int(cfg["sizes"][fam]))
    if kind == "sample":
        return int(cfg["sample_n"][fam])
    return int(cfg["r7_max"])


# ----------------------------------------------------------------------------
# the store of evaluated candidates (session 4's, with session 6's families and four more columns)
# ----------------------------------------------------------------------------

EXTRA_FIELDS = ("subset_index", "draw", "parent", "removed")


class Store6(S4.Store4):
    """search4.Store4 (one row per evaluated candidate, in evaluation order: row = record) with the families of
    session 6 and, per candidate: the index of its subset in the list of its size (subset_index), its position in the
    sample (draw; -1 outside A7 and A8), and for R7 the record of the A8 hit it comes from (parent) and the mechanism
    removed from it (removed)."""

    def __init__(self, capacity, n_p, max_size):
        S4.Store4.__init__(self, capacity, n_p, max_size)
        cap = int(capacity)
        self.subset_index = np.full(cap, -1, dtype=np.int32)
        self.draw = np.full(cap, -1, dtype=np.int32)
        self.parent = np.full(cap, -1, dtype=np.int32)
        self.removed = np.full(cap, -1, dtype=np.int32)
        self.count = dict((f, 0) for f in K.FAMILIES)

    def add(self, sets, res, fam, metas=None, chains=None, step=None):
        k = len(sets)
        lo, hi = self.n, self.n + k
        if hi > self.capacity:
            raise AssertionError("the store of evaluated candidates is full (%d)" % (self.capacity,))
        if metas is None or len(metas) != k or any(m is None or len(m) != 4 for m in metas):
            raise AssertionError("every candidate of session 6 is stored with (subset index, draw, parent, removed)")
        if len(set(sets)) != k or any(s in self.index for s in sets):
            raise AssertionError("a candidate would be stored twice")
        for r, s in enumerate(sets):
            self.members[lo + r, :] = -1
            self.members[lo + r, :len(s)] = s
            self.index[s] = lo + r
            self.subset_index[lo + r], self.draw[lo + r], self.parent[lo + r], self.removed[lo + r] = metas[r]
        self.family[lo:hi] = FAM_CODE[fam]
        for name in S4._RES_FIELDS:
            getattr(self, name)[lo:hi] = res[name]
        self.n = hi
        self.count[fam] += k

    def arrays(self, prefix):
        out = S4.Store4.arrays(self, prefix)
        out.update(dict((prefix + name, getattr(self, name)[:self.n]) for name in EXTRA_FIELDS))
        return out

    def load(self, z, prefix, n):
        n = int(n)
        if n > self.capacity:
            raise InputError("the checkpoint holds %d candidates, more than the capacity %d" % (n, self.capacity))
        for name in S4._FIELDS4 + EXTRA_FIELDS:
            arr = z[prefix + name]
            if arr.shape[0] != n:
                raise InputError("checkpoint field %s%s has %d rows, expected %d" % (prefix, name, arr.shape[0], n))
            getattr(self, name)[:n] = arr
        self.n = n
        self.index = {}
        self.count = dict((f, 0) for f in K.FAMILIES)
        for row in range(n):
            s = self.key(row)
            if s in self.index:
                raise InputError("the checkpoint holds candidate %r twice" % (s,))
            code = int(self.family[row])
            if code not in FAM_NAME:
                raise InputError("the checkpoint holds a candidate of an unknown family (code %d)" % (code,))
            self.index[s] = row
            self.count[FAM_NAME[code]] += 1


# ----------------------------------------------------------------------------
# path 1 (plan section 1)
# ----------------------------------------------------------------------------

def compare_path1(stored, found):
    """'equal', or what differs: the plan stops the session on anything but 'equal'."""
    a, b = [int(m) for m in stored], [int(m) for m in found]
    if a == b:
        return "equal"
    if a == b[::-1]:
        return "the same mechanisms in the reverse order"
    if sorted(a) == sorted(b):
        return "the same mechanisms in another order"
    return "a different set of mechanisms"


def describe_mechanism(st, m):
    """Where a mechanism lies: its detectors with their round, check type and position (circuit.detector_layout)."""
    lay = st.layout
    dets = []
    for k in st.ref.dets[int(m)]:
        k = int(k)
        dets.append({"detector": k, "round": int(lay["round"][k]), "type": "X" if int(lay["kind"][k]) == 0 else "Z",
                     "x": int(lay["x"][k]), "y": int(lay["y"][k]), "readout": bool(lay["readout"][k])})
    return {"mechanism": int(m), "probability": float(st.ref.prob[int(m)]),
            "flips_the_observable": bool(len(st.ref.obs[int(m)]) > 0), "detectors": dets}


def path1_report(st, stored=None, stored_weight=None, rel_tol=K.PATH_WEIGHT_REL_TOL, stored_edges=None):
    """Path 1 of one basis, computed again by the procedure of PLAN_SESION_5.md section 2 with NO randomised run:
    the exact minimum-weight path of the plain Dijkstra on the matcher's graph at the reference p
    (search4.find_near_min_paths), each edge mapped to its undecomposed mechanism, the most probable if several
    (search_multi.map_paths_to_mechanisms), in the order of the walk.  Raises Defect when it is not a logical
    operator, when its mechanisms are not the stored list in the stored order, or when its weight differs from the
    stored one by more than rel_tol.  Returns {'mechanisms', 'weight', 'edges', 'comparison', 'where', 'lines'}."""
    t0 = time.time()
    g = sm.matcher_graph(st.matchers[st.ref_p], st.ndet)
    graph = sm.DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
    try:
        fm = S4.find_near_min_paths(graph, g["w"], 0, 1, 0, K5.A_PERTURBATION, K5.A_REL_TOL)
    except AssertionError as exc:
        raise Defect("basis %s: path 1: the path finder: %s" % (st.basis, str(exc)[:2000]))
    if not fm["kept"] or not fm["path_1_is_the_exact_path"] or fm["runs"] != 0:
        raise Defect("basis %s: path 1: the path finder did not return the exact path alone" % (st.basis,))
    weight, _order, walk = fm["kept"][0]
    km, cnt = sm.map_paths_to_mechanisms([walk], g["keys"], st.key_to_mechs, st.probs[st.ref_p])
    if not km:
        raise Defect("basis %s: path 1 cannot be mapped to mechanisms of the undecomposed model (%r)" % (st.basis, cnt))
    mechs = [int(m) for m in km[0]]
    dd, oo = circuit.symptom_xor(st.ref, mechs)
    if dd.any() or int(oo[0]) != 1:
        raise Defect("basis %s: the %d mechanisms of path 1, added up, do not give an empty syndrome and a flip of the "
                     "observable (events %d, flip %d): %r" % (st.basis, len(mechs), int(dd.sum()), int(oo[0]), mechs))
    info = {"mechanisms": mechs, "weight": float(weight), "edges": [int(e) for e in walk], "n_edges": len(g["keys"]),
            "is_a_logical_operator": True, "stored": None if stored is None else [int(m) for m in stored],
            "stored_weight": stored_weight, "comparison": "no stored list (a self-check configuration)",
            "seconds": time.time() - t0}
    if stored is not None:
        info["comparison"] = compare_path1(stored, mechs)
        if info["comparison"] != "equal":
            raise Defect("basis %s: path 1 computed again is not the stored list: %s (stored %r; computed %r).  "
                         "PLAN_SESION_6.md section 1: a defect; no candidate is screened"
                         % (st.basis, info["comparison"], [int(m) for m in stored], mechs))
    if stored_weight is not None:
        rel = abs(float(weight) - float(stored_weight)) / max(abs(float(stored_weight)), 1e-300)
        info["weight_relative_difference"] = rel
        if rel > float(rel_tol):
            raise Defect("basis %s: path 1 weighs %.17g, the stored weight is %.17g (relative difference %.3g > %g)"
                         % (st.basis, float(weight), float(stored_weight), rel, float(rel_tol)))
    if stored_edges is not None:
        info["edges_equal_the_stored (information)"] = [int(e) for e in stored_edges] == info["edges"]
    info["where"] = [describe_mechanism(st, m) for m in mechs]
    rounds = sorted(set(d["round"] for w in info["where"] for d in w["detectors"]))
    info["rounds"] = rounds
    lines = ["path 1 basis %s: %d mechanisms, weight %.14g, comparison with the stored list: %s; rounds of its detectors: "
             "%s (%.1f s)" % (st.basis, len(mechs), float(weight), info["comparison"], rounds, time.time() - t0)]
    for i, w in enumerate(info["where"]):
        lines.append("  position %2d: mechanism %6d (p %.3g%s): %s"
                     % (i, w["mechanism"], w["probability"], ", flips the observable" if w["flips_the_observable"] else "",
                        "; ".join("%s check at (%d, %d), round %d%s" % (d["type"], d["x"], d["y"], d["round"],
                                                                         " (readout)" if d["readout"] else "")
                                  for d in w["detectors"]) or "no detector"))
    info["lines"] = lines
    return info


class World6(object):
    """What the search needs before it starts: the circuits, mechanisms and matchers at (d, T) per basis
    (search_multi.BasisState, with its dense table of symptoms: about 0.46 GB per basis at d' = 17), the pins of plan
    section 0, and path 1 of each basis.  build() raises InputError (a pin differs: the session stops before any
    pass) or Defect (path 1)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.bases = list(cfg["bases"])
        self.states, self.path1, self.path_info, self.timing = {}, {}, {}, {}

    def build(self):
        cfg = self.cfg
        for b in self.bases:
            t0 = time.time()
            st = S4.build_state(cfg["d"], cfg["T"], b, cfg["ps"], cfg["ref_p"])
            self.timing["state_%s" % (b,)] = time.time() - t0
            log("d=%d basis %s: %d detectors, %d mechanisms; circuits %s (%.1f s)"
                % (st.d, b, st.ndet, st.n_mech, json.dumps(st.circuit_sha256, sort_keys=True), time.time() - t0))
            self.states[b] = st
            self.check_pins(b)
        self.build_paths()
        return self

    def check_pins(self, b):
        cfg = self.cfg
        if not cfg["check_pins"]:
            return
        st = self.states[b]
        want_c, want_n = (cfg.get("circuits") or {}).get(b), (cfg.get("n_mech") or {}).get(b)
        if want_c is None or want_n is None:
            raise InputError("basis %s: the configuration pins no circuit and no number of mechanisms" % (b,))
        if dict(st.circuit_sha256) != dict(want_c) or int(st.n_mech) != int(want_n):
            raise InputError("basis %s: circuits %r and %d mechanisms at d = %d; session 5, part B, recorded %r and %d: "
                             "every mechanism index of the plan would name another mechanism; the session stops before "
                             "any pass (PLAN_SESION_6.md section 0)"
                             % (b, st.circuit_sha256, st.n_mech, st.d, want_c, int(want_n)))

    def build_paths(self):
        cfg = self.cfg
        for b in self.bases:
            stored = (cfg.get("path1") or {}).get(b)
            if stored is None and cfg["check_pins"]:
                raise InputError("basis %s: the configuration holds no stored path 1" % (b,))
            info = path1_report(self.states[b], stored=stored, stored_weight=(cfg.get("path1_weight") or {}).get(b),
                                rel_tol=float(cfg.get("path_weight_rel_tol") or K.PATH_WEIGHT_REL_TOL),
                                stored_edges=(cfg.get("extra") or {}).get("stored_path_edges", {}).get(b))
            for line in info["lines"]:
                log(line)
            self.path_info[b] = info
            self.path1[b] = tuple(info["mechanisms"])
            self.timing["path1_%s" % (b,)] = info["seconds"]


# ----------------------------------------------------------------------------
# what a resumed start compares, and what a start does with the search (plan section 7)
# ----------------------------------------------------------------------------

def fingerprints(cfg, weights_sha, world, screen_dtype, code_fp=None):
    """(data, code, both).  data: the weights, the numbers of the plan, path 1, the circuits and the numbers of
    mechanisms, the screen's precision.  code: code_fp6().  A resumed start needs both to be the checkpoint's; a start
    that screens nothing reads the stored candidates when the data are the checkpoint's."""
    bases = list(cfg["bases"])
    data = {"weights": str(weights_sha), "plan": dict((k, cfg[k]) for k in PLAN_KEYS if k != "path1"),
            "path1": dict((b, [int(m) for m in world.path1[b]]) for b in bases),
            "circuits": dict((b, world.states[b].circuit_sha256) for b in bases),
            "mechanisms": dict((b, int(world.states[b].n_mech)) for b in bases), "screen_dtype": screen_dtype}
    fp_data = sha256_text(json.dumps(data, sort_keys=True, default=str))
    fp_code = str(code_fp or code_fp6())
    return fp_data, fp_code, sha256_text(fp_data + ":" + fp_code)


def checkpoint_ended(meta, families, bases):
    """(nothing more is to be screened, why) from a checkpoint's own record."""
    fam = meta.get("families") or {}
    if all(((fam.get(f) or {}).get(b) or {}).get("done") for f in families for b in bases):
        return True, "every family ended"
    if meta.get("time_cut"):
        return True, "the search was cut by its time limit (%s): it is not continued" % (meta["time_cut"],)
    if meta.get("allowance_ended"):
        return True, str(meta["allowance_ended"])
    return False, None


def start_plan(cfg, ledger, fp_data, fp_code):
    """What this start does with the search (plan section 7), from the ledger and the checkpoint (the local one,
    else the one of an earlier run that travelled in session6_prior/):
        'fresh'       nothing was ever screened and there is no checkpoint: the search starts (after its port check)
        'resume'      the checkpoint fits (data and code) and the search is neither ended nor cut by its time limit:
                      the search goes on where it stopped (after a port check of this start)
        'ended'       the checkpoint fits and nothing more is to be screened: no port check, nothing is screened
        'read only'   cfg['no_screen']: the stored candidates are read (the data must fit; a difference of the code
                      is said) and nothing is screened; without a checkpoint there is nothing to read
    Returns {'how', 'screens', 'checkpoint', 'travelled', 'meta', 'note'}.  Raises InputError (refused, nothing is
    evaluated): a checkpoint that cannot be read, that is older than the ledger's prior, of a run that stopped with
    exit 15, or of other weights, numbers or circuits; and, in a start that would screen, a checkpoint of other code,
    or NO checkpoint although the ledger counts screened candidates (plan section 7 e: no new search is started; the
    author decides with the ledger in front of him)."""
    name = "%s_checkpoint.npz" % (cfg["tag"],)
    local = os.path.join(cfg["out"], name)
    trav = os.path.join(cfg["prior_dir"], name) if cfg.get("prior_dir") else None
    no_screen = bool(cfg.get("no_screen"))
    screened = int(ledger.used(K.U_SCREEN))
    prior = int(ledger.d["prior_evaluations"])
    out = {"how": None, "screens": False, "checkpoint": None, "travelled": False, "meta": None, "note": None,
           "screened_candidates_in_the_ledger": screened}
    if os.path.isfile(local):
        path, travelled = local, False
    elif trav and os.path.isfile(trav):
        path, travelled = trav, True
    else:
        if no_screen:
            out.update(how="read only", note="no checkpoint of the search is here: there is no stored candidate to read")
            return out
        if screened > 0:
            raise InputError("the ledger of rule 3 counts %d screened candidates (this run and earlier runs), but no "
                             "checkpoint of the search is here or in %s/: a start died after screening and its "
                             "checkpoint cannot be resumed.  PLAN_SESION_6.md section 7 (e): no new search is started; "
                             "the author decides with the ledger in front of him" % (screened, K.PRIOR_DIR_NAME))
        out.update(how="fresh", screens=True)
        return out
    meta = S4.read_checkpoint_meta(path)                         # InputError when it cannot be read
    if travelled:
        total_at_save = S4.checkpoint_ledger_total(meta, path)   # InputError when it is not recorded
        if total_at_save > prior:
            raise InputError("%s/ holds a checkpoint of an earlier run that counted %d passes (prior and started) at "
                             "its save, but this run's prior is only %d: an older ledger was carried; refused, rule 3 "
                             "(PLAN_SESION_6.md section 7): retrieve the ledger of the LAST run"
                             % (K.PRIOR_DIR_NAME, total_at_save, prior))
    if meta.get("stopped_by") == SCREEN_STOP:
        raise InputError("the checkpoint %s was written by a run that stopped with exit 15 (the screen disagreed with "
                         "my copy): it is never resumed or read" % (path,))
    if meta.get("fingerprint_data") != fp_data:
        raise InputError("the checkpoint %s belongs to other weights, other numbers of the plan or other circuits: it "
                         "cannot be resumed or read (PLAN_SESION_6.md section 7 e: no new search is started)" % (path,))
    code_same = meta.get("fingerprint_code") == fp_code
    ended, why = checkpoint_ended(meta, list(cfg["families"]), list(cfg["bases"]))
    out.update(checkpoint=path, travelled=travelled, meta=meta)
    if no_screen:
        out.update(how="read only", note=("the stored candidates are read; nothing is screened%s"
                                          % ("" if code_same else "; THE FILES THAT PRODUCE AND EVALUATE CANDIDATES "
                                             "DIFFER from those that wrote the checkpoint (said, not refused: nothing "
                                             "is screened)",)))
        return out
    if not code_same:
        raise InputError("the checkpoint %s was written by other files that produce and evaluate candidates (its code "
                         "fingerprint differs): it cannot be resumed.  PLAN_SESION_6.md section 7 (e): no new search "
                         "is started; the author decides (the mode 'no-screen' reads the stored candidates)" % (path,))
    if ended:
        out.update(how="ended", note=why)
        return out
    out.update(how="resume", screens=True)
    return out


# ----------------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------------

class Search6(S5.Search5):
    """The search of session 6.  From search5.Search5 it takes, unchanged: _evaluate (one batch: counted in the
    ledger, screened, re-evaluated in the plan's priority, compared, recorded), _submit, _time_or_signal, _cut,
    f64_left, flags_of, hit_rows and the details of a disagreement.  Its own: the store, the families, the allowance
    rule, the checkpoint (after every batch, with the drawn indices) and what a start may do (start_plan)."""

    def __init__(self, net, screen, cfg, world, ledger, passes, code_fp=None):
        # search5.Search5.__init__ is not called: it sizes its stores and its table of families by session 5's
        # families and budgets.  Every attribute that search5.Search5's methods read is set here.
        self.net, self.screen, self.cfg, self.world = net, screen, cfg, world
        self.code_fp = str(code_fp or code_fp6())
        self.ledger, self.passes = ledger, passes
        self.states = world.states
        self.bases = list(cfg["bases"])
        self.out, self.tag = cfg["out"], cfg["tag"]
        self.d = int(cfg["d"])
        self.batch = int(cfg["batch"])
        self.use_screen, self.use_f64 = K.U_SCREEN, K.U_F64
        self.families = list(cfg["families"])
        self.path1 = dict((b, tuple(int(m) for m in world.path1[b])) for b in self.bases)
        self.stores = {}
        for b in self.bases:
            cap = sum(self.budget_of(f, b) for f in self.families)
            self.stores[b] = Store6(cap, len(self.states[b].ps), int(cfg["max_size"]))
        self.fstate = dict((f, dict((b, {"done": False, "end": None, "stats": {}}) for b in self.bases))
                           for f in self.families)
        self.samples, self.sample_info = {}, {}
        self.paths, self.b_budget, self.bboxes = {}, {}, {}
        self.ckpt_path = os.path.join(self.out, "%s_checkpoint.npz" % (self.tag,))
        self.declog = None
        self.t_start = time.time()
        self.last_ckpt = self.last_log = time.time()
        self.started_this_call = 0
        self.evaluated_this_call = 0
        self.timing = collections.defaultdict(float)
        self._screen_stopped = False
        self.allowance_ended = None           # the reason, once nothing more may be screened (the allowance, the rows)
        self.time_cut = None                  # the reason, once the search's time limit cut it (never continued)
        self.waiting_by_cause = {}
        self.fingerprint = self.fp_data = self.fp_code = None
        self.resume = None
        self.plan = None
        self.run_history = []
        self.run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_%d" % (os.getpid(),)

    # ---- budgets, samples ---------------------------------------------------------------------------------
    def budget_of(self, fam, basis):
        return family_budget(self.cfg, fam, len(self.path1[basis]))

    def _fresh_samples(self):
        cfg = self.cfg
        out = {}
        for fam in self.families:
            if cfg["kinds"][fam] != "sample":
                continue
            out[fam] = {}
            for b in self.bases:
                pop = F.comb(len(self.path1[b]), int(cfg["sizes"][fam]))
                out[fam][b] = F.draw_sample(pop, int(cfg["sample_n"][fam]), int(cfg["sample_seeds"][fam][b]))
        return out

    def _draw_samples(self):
        self.samples = self._fresh_samples()
        self.sample_info = {"numpy": np.__version__, "drawn_utc": _now(),
                            "call": "numpy.random.default_rng(seed).choice(C(len(path 1), k), size=n, replace=False, "
                                    "shuffle=True)",
                            "seeds": dict((f, dict((b, int(self.cfg["sample_seeds"][f][b])) for b in self.bases))
                                          for f in self.samples)}

    # ---- fingerprint, checkpoint ----------------------------------------------------------------------
    def make_fingerprint(self):
        self.fp_data, self.fp_code, self.fingerprint = fingerprints(
            self.cfg, self.net.sha256, self.world, getattr(self.screen, "dtype_name", None), self.code_fp)
        return self.fingerprint

    def port_check_made(self):
        """(True, None) when the port check of THIS start passed (plan section 7 c), else (False, why)."""
        cfg = self.cfg
        path = cfg.get("port_check_path")
        if not path or not os.path.isfile(path):
            return False, "no port check was made in this start (%s is absent)" % (path,)
        try:
            pc = read_json(path)
        except Exception as exc:
            return False, "the record of the port check cannot be read (%r)" % (exc,)
        if pc.get("passed") is not True:
            return False, "the port check of this start did not pass"
        if pc.get("fingerprint_data") != self.fp_data:
            return False, "the port check on record was made for other weights, numbers or circuits"
        if cfg.get("start_id") is not None and str(pc.get("start_id")) != str(cfg["start_id"]):
            return False, "the port check on record belongs to another start (%r, this start is %r)" % (
                pc.get("start_id"), cfg["start_id"])
        return True, None

    def open(self):
        """Decides what this start does with the search (start_plan), loads the checkpoint when there is one and
        draws the samples when there is none.  Raises InputError (refused).  Returns the plan's 'how'."""
        cfg = self.cfg
        prior = int(self.ledger.d["prior_evaluations"])
        self.make_fingerprint()
        plan = start_plan(cfg, self.ledger, self.fp_data, self.fp_code)
        self.plan = plan
        if plan["checkpoint"]:
            if plan["travelled"]:
                os.makedirs(self.out, exist_ok=True)
                shutil.copyfile(plan["checkpoint"], self.ckpt_path)
                plan["travelled_sha256"] = sha256_file(plan["checkpoint"])
            self._load_checkpoint(self.ckpt_path, plan["meta"])
        else:
            self._draw_samples()
        stored = sum(self.stores[b].n for b in self.bases)
        if self.ledger.used(self.use_screen) < stored:
            raise InputError("the ledger of rule 3 counts %d screened candidates (this run and earlier runs), fewer than "
                             "the %d stored in the checkpoint: the ledger was lost or replaced; nothing is evaluated"
                             % (self.ledger.used(self.use_screen), stored))
        if plan["screens"] and cfg["require_port_check"]:
            ok, why = self.port_check_made()
            if not ok:
                raise InputError("this start would screen candidates, but %s: a start that screens makes a port check "
                                 "first (PLAN_SESION_6.md section 7 c); nothing is screened" % (why,))
        if plan["screens"] and cfg["keep_decisions"]:
            self.declog = S4.DecisionLog(self.out, self.tag, self.states[self.bases[0]].nbytes, self.run_id)
        self.resume = plan["how"] + ("" if not plan["travelled"] else " (the earlier run's checkpoint)")
        self.run_history.append({"run_id": self.run_id, "started_utc": _now(), "prior": prior, "start": self.resume,
                                 "note": plan.get("note")})
        log("search d'=%d: batch %d; ledger: prior %d, %d started, %d left for the search; double-precision allowance: "
            "%d used of %d; start: %s%s"
            % (self.d, self.batch, prior, self.ledger.started, self.ledger.allowance(), self.ledger.used(self.use_f64),
               int(cfg["f64_allowance"]), self.resume, "" if not plan.get("note") else " (%s)" % (plan["note"],)))
        return plan["how"]

    def save_checkpoint(self, stopped_by=None):
        if self._screen_stopped:
            stopped_by = SCREEN_STOP              # a run that stopped with exit 15 is never resumed
        arrays = {}
        for b in self.bases:
            arrays.update(self.stores[b].arrays(b + "_"))
        meta = {"fingerprint": self.fingerprint, "fingerprint_data": self.fp_data, "fingerprint_code": self.fp_code,
                "n": dict((b, self.stores[b].n) for b in self.bases), "families": self.fstate,
                "samples": self.samples, "sample_info": self.sample_info, "stopped_by": stopped_by,
                "allowance_ended": self.allowance_ended, "waiting_by_cause": self.waiting_by_cause,
                "time_cut": self.time_cut, "ledger_total_at_save": self.ledger.total(),
                "run_history": self.run_history, "saved_utc": _now()}
        arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True, default=S4._jsonable))
        os.makedirs(self.out, exist_ok=True)
        tmp = self.ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, self.ckpt_path)
        if self.passes is not None:
            self.passes.save()
        self.last_ckpt = time.time()

    def _load_checkpoint(self, path, meta):
        cfg = self.cfg
        with np.load(path, allow_pickle=False) as z:
            for b in self.bases:
                self.stores[b].load(z, b + "_", (meta.get("n") or {}).get(b, 0))
        for f in self.families:
            for b in self.bases:
                saved = (meta.get("families") or {}).get(f, {}).get(b)
                if saved:
                    self.fstate[f][b] = saved
        self.samples = dict((str(f), dict((str(b), [int(i) for i in v]) for b, v in per.items()))
                            for f, per in (meta.get("samples") or {}).items())
        self.sample_info = dict(meta.get("sample_info") or {})
        for f in self.families:
            if cfg["kinds"][f] != "sample":
                continue
            for b in self.bases:
                got = (self.samples.get(f) or {}).get(b)
                if got is None or len(got) != int(cfg["sample_n"][f]) or len(set(got)) != len(got):
                    raise InputError("the checkpoint %s does not hold the %d drawn indices of family %s basis %s"
                                     % (path, int(cfg["sample_n"][f]), f, b))
        fresh = self._fresh_samples()
        if fresh != self.samples:
            # the stream of Generator.choice is not promised across numpy versions (plan section 0): the indices that
            # were drawn, and stored, are the sample
            self.sample_info["a_fresh_draw_differs"] = {"numpy_now": np.__version__, "noted_utc": _now()}
            log("NOTE: numpy %s does not draw the indices stored in the checkpoint (drawn with numpy %s): the STORED "
                "indices are the sample" % (np.__version__, self.sample_info.get("numpy")))
        self.run_history = list(meta.get("run_history") or [])
        self.allowance_ended = meta.get("allowance_ended")
        self.time_cut = meta.get("time_cut")
        self.waiting_by_cause = dict((str(k), int(v)) for k, v in (meta.get("waiting_by_cause") or {}).items())
        log("checkpoint %s read: %s candidates stored" % (path, ", ".join("%s %d" % (b, self.stores[b].n)
                                                                           for b in self.bases)))

    def maybe_checkpoint(self):
        """Plan section 7 (a): the checkpoint is written after every batch."""
        self.save_checkpoint()

    # ---- stops --------------------------------------------------------------------------------------------
    def _ended_reason(self):
        """Plan section 3: no batch is screened unless 256 evaluations of the allowance are left, so that every
        candidate of a screened batch can be re-evaluated; the search then ends there ("the allowance ended").  The
        reason, once reached, is kept (and saved in the checkpoint): nothing more is screened, in this run or a
        later one.  (The passes that the ledger leaves to the rows of the search are checked per batch, in _submit.)"""
        if self.allowance_ended:
            return self.allowance_ended
        if self.f64_left() < int(self.cfg["f64_reserve"]):
            self.allowance_ended = ALLOWANCE_STOP
        elif self.ledger.allowance() < 1:
            self.allowance_ended = GUARD_STOP
        return self.allowance_ended

    def _stop_reason(self):
        reason = self._time_or_signal()
        if reason is not None:
            return reason
        reason = self._ended_reason()
        if reason is not None:
            return reason
        if self.cfg["stop_after"] is not None and self.started_this_call >= int(self.cfg["stop_after"]):
            return "debug stop after %d evaluations" % (int(self.cfg["stop_after"]),)
        return None

    def _submit(self, basis, fam, sets, metas=None, chains=None, step=None):
        """search5.Search5._submit with the rule of session 6: a batch of k candidates is screened only if the
        ledger leaves the rows of the search room for its k screen passes AND for k double-precision passes, so that
        every candidate of a screened batch can be re-evaluated (with the plan's numbers and no pass that a row does
        not foresee, this always holds while 256 of the allowance are left).  A batch is never cut to fit: either it
        is screened whole, or nothing more is screened."""
        metas = metas if metas is not None else [None] * len(sets)
        i = 0
        while i < len(sets):
            reason = self._stop_reason()
            if reason is not None:
                raise Stop(reason)
            k = min(self.batch, len(sets) - i)
            if self.cfg["stop_after"] is not None:
                k = min(k, int(self.cfg["stop_after"]) - self.started_this_call)
            if self.ledger.allowance() < 2 * k:
                self.allowance_ended = GUARD_STOP
                raise Stop(GUARD_STOP)
            self._evaluate(basis, fam, sets[i:i + k], metas[i:i + k], None, None)
            i += k

    # ---- a stream of candidates ---------------------------------------------------------------------------
    def run_stream(self, basis, fam, stream, stats):
        """search5.Search5.run_stream with session 6's families: a candidate already given by this stream, or already
        evaluated in ANOTHER family, is a duplicate (skipped, counted, not evaluated); one already evaluated in THIS
        family was evaluated before an interruption (a resumed start replays the stream): skipped, not counted."""
        store = self.stores[basis]
        budget = self.budget_of(fam, basis)
        pending, pmeta = [], []
        seen = set()
        it = iter(stream)
        while True:
            if store.count[fam] + len(pending) >= budget:
                end = "budget used"
                break
            item = next(it, None)
            if item is None:
                end = "candidates exhausted"
                break
            cand, meta = item
            if cand in seen:
                stats["duplicates_skipped"] += 1
                continue
            seen.add(cand)
            row = store.index.get(cand)
            if row is not None:
                if FAM_NAME[int(store.family[row])] != fam:
                    stats["duplicates_skipped"] += 1
                continue
            pending.append(cand)
            pmeta.append(meta)
            if len(pending) >= self.batch:
                self._submit(basis, fam, pending, pmeta)
                pending, pmeta = [], []
        if pending:
            self._submit(basis, fam, pending, pmeta)
        return end

    def parent_hits(self, parent, basis):
        """The hits of family `parent` of one basis IN DOUBLE PRECISION, in evaluation order: [(record, members)]."""
        store = self.stores[basis]
        fl = self.flags_of(basis)
        rows = np.flatnonzero((store.family[:store.n] == FAM_CODE[parent]) & fl["hit"])
        return [(int(r), store.key(int(r))) for r in rows]

    def _nothing_to_evaluate(self, fam, basis):
        """True for a family of children (R7) whose parent family (A8) has ended in this basis without a hit in
        double precision: plan section 1, "R7 of that basis evaluates nothing"."""
        cfg = self.cfg
        if cfg["kinds"][fam] != "children":
            return False
        parent = cfg["r7_parent"]
        return bool(self.fstate[parent][basis].get("done")) and len(self.parent_hits(parent, basis)) == 0

    def _empty_children_stats(self, fam, basis):
        """The statistics of a family of children that has nothing to evaluate (what run_family would record)."""
        cfg = self.cfg
        k = int(cfg["sizes"][fam])
        return {"duplicates_skipped": 0, "size": k, "kind": "children", "population": F.comb(len(self.path1[basis]), k),
                "budget": self.budget_of(fam, basis), "parent": cfg["r7_parent"], "parent_hits": 0,
                "children_of_the_hits": 0}

    def run_family(self, fam, basis):
        cfg = self.cfg
        kind, k, path = cfg["kinds"][fam], int(cfg["sizes"][fam]), self.path1[basis]
        stats = {"duplicates_skipped": 0, "size": k, "kind": kind, "population": F.comb(len(path), k),
                 "budget": self.budget_of(fam, basis)}
        self.fstate[fam][basis]["stats"] = stats
        if kind == "all":
            stream = F.stream_all(path, k)
        elif kind == "sample":
            idx = self.samples[fam][basis]
            stats.update({"seed": int(cfg["sample_seeds"][fam][basis]), "drawn": len(idx)})
            stream = F.stream_sample(path, k, idx)
        else:
            parent = cfg["r7_parent"]
            if not self.fstate[parent][basis].get("done"):
                raise AssertionError("family %s of basis %s starts before family %s of that basis ended"
                                     % (fam, basis, parent))
            hits = self.parent_hits(parent, basis)
            stats.update({"parent": parent, "parent_hits": len(hits), "children_of_the_hits": len(hits) * (k + 1)})
            stream = F.stream_children(path, hits)
        end = self.run_stream(basis, fam, stream, stats)
        return end, stats

    def run(self):
        """The families in the plan's order (basis X then Z inside each).  Returns the reason of an early end, or
        None.  ScreenDisagreement, Defect and other exceptions propagate (the caller records them).  A start whose
        plan screens nothing (start_plan) screens nothing."""
        if all(self.fstate[f][b].get("done") for f in self.families for b in self.bases):
            return None
        if not (self.plan and self.plan["screens"]):
            reason = self.time_cut or self.allowance_ended or NO_SCREEN_STOP
            log("the search at d'=%d is not continued in this start (%s; %s): nothing is screened"
                % (self.d, self.resume, reason))
            return reason
        if not os.path.isfile(self.ckpt_path):
            # a fresh start: the checkpoint exists (empty, with the drawn indices) before the first candidate is
            # counted, so that a start killed inside its first batch can be resumed (plan section 7)
            self.save_checkpoint()
        for fam in self.families:
            for basis in self.bases:
                fs = self.fstate[fam][basis]
                if fs.get("done"):
                    log("family %s basis %s: already done (%s; %d evaluated)"
                        % (fam, basis, fs.get("end"), self.stores[basis].count[fam]))
                    continue
                if self._nothing_to_evaluate(fam, basis):
                    # plan section 1: "If A8 of a basis has no hit, R7 of that basis evaluates nothing".  The family
                    # has then ENDED, whatever is left of the allowance or of the time: it is not recorded as
                    # "not started" (reports/36, m3)
                    fs.update({"done": True, "end": "candidates exhausted",
                               "stats": self._empty_children_stats(fam, basis)})
                    log("family %s basis %s: family %s of this basis has no hit: nothing to evaluate; ended"
                        % (fam, basis, self.cfg["r7_parent"]))
                    self.save_checkpoint()
                    continue
                reason = self._time_or_signal() or self._ended_reason()
                if reason is not None:
                    log("family %s basis %s: not started: %s" % (fam, basis, reason))
                    fs["end"] = "stopped: " + str(reason)                 # "done" stays False
                    self._cut(reason)
                    self.save_checkpoint()
                    return reason
                log("family %s basis %s: start (%d already evaluated)" % (fam, basis, self.stores[basis].count[fam]))
                try:
                    end, stats = self.run_family(fam, basis)
                except Stop as exc:
                    log("family %s basis %s: stopped: %s" % (fam, basis, exc.reason))
                    fs["end"] = "stopped: " + str(exc.reason)             # "done" stays False
                    self._cut(exc.reason)
                    self.save_checkpoint()
                    return exc.reason
                fs.update({"done": True, "end": end, "stats": stats})
                log("family %s basis %s: %s; %d evaluated" % (fam, basis, end, self.stores[basis].count[fam]))
                self.save_checkpoint()
        return None

    # ---- after the families -------------------------------------------------------------------------------
    def verify_two_paths(self, basis, list_rows):
        """Two independent paths from a candidate to its detection events (circuit.verify_two_paths: the XOR of the
        model's symptoms against fault injection) on 200 evaluated candidates drawn with numpy default_rng(seed
        20266041 X / 20266042 Z) and on every hit of the list (plan section 3)."""
        cfg = self.cfg
        st = self.states[basis]
        store = self.stores[basis]
        n = store.n
        if n == 0 or int(cfg["two_path_sample"]) <= 0:
            return {"checked": 0}
        seed = int(cfg["two_path_seeds"][basis])
        k = min(int(cfg["two_path_sample"]), n)
        sample = set(int(r) for r in np.random.default_rng(seed).choice(n, size=k, replace=False))
        hits = [int(r) for r in list_rows]
        rows = sorted(sample | set(hits))
        t0 = time.time()
        try:
            checked = circuit.verify_two_paths(st.circuits[st.ref_p], st.ref, [list(store.key(r)) for r in rows],
                                               injector=st.injector())
        except AssertionError as exc:
            raise Defect("basis %s: TWO-PATH CHECK FAILED: %s" % (basis, str(exc)[:2000]))
        return {"passed": True, "checked": int(checked), "sample": k, "hits_checked": len(hits),
                "hit_records_checked": hits, "seconds": time.time() - t0, "seed": seed,
                "how": "%d drawn with numpy default_rng(%d) + every hit of the list" % (k, seed)}
