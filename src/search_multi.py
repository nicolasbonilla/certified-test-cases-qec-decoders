#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
search_multi.py -- the bounded search of session 2 of Idea A, exactly as PLAN_SESION_2.md fixes it
(written 2026-11-17, before anything of it ran): sets of 2, 3 and 4 circuit faults on which
"pre-decoder + PyMatching" fails while PyMatching alone succeeds.  Fast model, d = 9, T = 9, bases
X and Z, p = 0.006 and 0.003.  My own copy of the pipeline (model.py, pipeline.py, unchanged), in
double precision.  Nothing from NVIDIA is imported here.

"Decision" has the meaning of stop rule 1 (REGLAS_DE_PARADA.md): an output voxel that changes the
result of NVIDIA's program (encode.decision_voxel_mask; 2,097 per shot at d = 9).

WHAT IS SEARCHED (PLAN_SESION_2.md section 1)
  * A candidate is a set F of 2, 3 or 4 distinct mechanisms of the undecomposed detector error model
    of one basis: circuit.mechanisms_from_dem(circuit.dem_plain(circuit)) at p = 0.006, index =
    position in that list, exactly as scan_weight1.py (session 1) numbers them.  Its symptom and its
    observable flip are the XOR of its members'.  Candidates are deduplicated as SETS within a basis:
    a duplicate is neither evaluated nor counted.
  * Budgets (evaluated candidates; rule 3 caps the Fast model at 500,000 in all):
        family A  150,000 (X) + 150,000 (Z)
        family B   75,000 (X) +  75,000 (Z)
        family C   25,000 (X) +  25,000 (Z)
    Budget a family does not use is NOT moved to another family.  Order of the work: family A
    (basis X, then Z), family B (X, Z), family C (X, Z).  The candidate sets do not depend on this
    order (dedup is within a basis; B needs only A of its basis; C only A and B of its basis); it
    only decides what is done first if the session is cut by its time limit.
  * Seeds: 20261117 + offset; A 0 (X) / 1 (Z), B 10 / 11, C 20 / 21.
  * Family A: PyMatching's own graph (pipeline.build_matcher on the p = 0.006 circuit, the matcher
    the runner builds; its edges as matcher.edges() lists them), doubled by the parity of the
    observable; shortest paths from the boundary in layer 0 to the boundary in layer 1 (each is a
    graph-like logical operator).  W_min = the exact minimum (Dijkstra with the original weights).
    The exact minimum-weight path of that plain Dijkstra is path 1 of family A and counts toward the
    2,000 (PLAN_SESION_2.md section 5, family A); then the randomised runs add distinct paths (a run
    that returns the exact path's set of edges is not a new path).
    Runs: every edge weight multiplied by (1 + 0.05 u), u uniform in [0, 1) (numpy default_rng(seed),
    one u per edge of the matcher, both layers share it), exact Dijkstra on those weights; the path
    is kept only if its weight with the ORIGINAL weights equals W_min (relative tolerance 1e-9); a
    path lighter than W_min would mean the exact search is wrong and stops the program.  Runs go on
    until 2,000 distinct paths (distinct sets of edges, path 1 included) are found or 20,000 runs are
    made.  Each edge is mapped to the undecomposed mechanism with the same symptom and observable flip (if
    several, the most probable; if none, the path is dropped and counted).  For each kept path, in
    the order found: all its subsets of size 4, then 3, then 2 (positions along the path, in
    itertools.combinations order), until the basis budget of A is used.
  * Family B: s(F) = (decisions equal to 1 whose voxel is not in the symptom of F) + (weight of the
    residual after pre-decoding) - (weight of the symptom of F).  "Voxel of a decision" = its (round,
    row, column); it is "in the symptom of F" when the network input of F carries a detection event
    (channel 0 or 1) at that (round, row, column).  The weight of the symptom counts all detectors of
    F's symptom; the residual is the runner's residual (readout group included).  Seeds: the 500
    family-A candidates of the basis with the highest s (ties: smaller decision margin, then the
    earlier A candidate).  From each seed, 150 steps; a step proposes ONE mutation, drawn with the
    chain's own generator numpy default_rng([seed, chain index]): a move type uniformly among the
    allowed ones (replace; add if |F| < 4; remove if |F| > 2), then a member uniformly, then for
    replace/add a mechanism uniformly among those that share a detector with that member and are
    not in F (no such mechanism: the draw is repeated, at most 64 times, then the step proposes
    nothing).  The mutation is kept if s does not decrease: the acceptance compares the integer s
    only; the tie-break by the smaller decision margin orders the seeds, not the acceptance
    (PLAN_SESION_2.md section 5, family B).  A proposal that was evaluated before
    (in A or B) is a duplicate: not evaluated, not counted, its stored s decides the step.  Every
    evaluated mutation counts toward the budget.  The 500 chains are advanced together, one step at
    a time (one batch per step): because a duplicate is decided by its stored result, each chain's
    path and the set of evaluated candidates are the same as when the seeds are run one after the
    other; only which chain is named first for a candidate two chains share can differ.
  * Family C: every pair of mechanisms that share at least one detector (all pairs i < j, listed in
    increasing order), in the order of numpy default_rng(seed).permutation of that sorted list (the
    code permutes the list's row indices, which is how numpy's Generator.permutation permutes the rows
    of a 2-D array: the same order), until the basis budget of C is used; pairs evaluated in A or B
    are duplicates.  The total number of such pairs and the fractions evaluated and looked at are
    reported, also when a stop (the cap of rule 3, the time limit, a signal) ends the family; the
    summary then says "stopped: <reason>" for it.

HOW A CANDIDATE IS EVALUATED, AND WHAT IS A HIT (PLAN_SESION_2.md section 2)
  * Stop rule 2 FIRST: the zero syndrome through my copy, both bases (scan_weight1.zero_syndrome_check).
    A decision equal to 1 in double precision: exit 4, nothing searched.
  * My copy in double precision (pipeline.run_network, mode f64), batches; the matcher of each p
    built exactly as the runner (pipeline.build_matcher).  Per candidate: members, symptom weight,
    the thresholded outputs of every voxel as a bit set, decisions equal to 1, residual weight,
    pre_L, the decision margin (min |logit| over decisions), PyMatching alone and the pipeline at
    each p, the true observable flip, s and its first term.
  * HIT (to be confirmed) = at some p the pipeline's prediction is wrong and PyMatching alone is
    right.  Stored as information: both wrong ("both fail") and a decision inside the margin of stop
    rule 1b (inclusive), read from session 1's comparison summary, else from the command line,
    else the plan's value 0.01438.
  * Confirmation step 1 of the plan (information): my 16-bit emulation (mode and rounding model of
    session 1's comparison) on the hits, the both-fail candidates and those inside the margin (at
    most 2,000 per basis, hits first), inside this search step, before anything of NVIDIA's.  An error
    of the emulation is recorded (emulation_error) and logged; it does not stop the writing of the hits
    and of the file for NVIDIA's module, and does not change the exit code.  Step 2 (NVIDIA's own
    module) is NOT done here: this program writes the hits' syndromes to <tag>_hits_for_nvidia.npz for
    reference_dump.py --shots-file (PLAN_SESION_2.md section 5: at least 256 rows per basis, hits
    repeated; at most 2,000 distinct hits per basis, the first in evaluation order, a truncation
    recorded).
  * Two independent paths from a candidate to its detection events (DEM XOR against fault injection,
    circuit.verify_two_paths) on 200 evaluated candidates per basis and on every hit (at most 2,000).

SAFETY
  * Exact resume: a checkpoint (<tag>_checkpoint.npz) every few minutes and at every end of a
    family.  A resumed run regenerates the same candidate streams from the same seeds and the stored
    results; a candidate whose result is stored is never evaluated again, and the new candidates
    come in the same order as without the interruption.  A checkpoint of other code, weights or
    arguments is refused (--restart moves it aside).
  * Budget guard: <tag>_rule3_ledger.json counts every candidate evaluation STARTED in this output
    folder, written (and flushed to disk) BEFORE the evaluation.  --restart and resumes never reset
    it.  No evaluation starts that would take the count above 500,000 - --prior-evaluations
    (24,152 as PLAN_SESION_2.md section 5, D1, fixes it: session 1's 23,797 single faults at d = 9
    and the 355 of its d = 3 code exercise; the search stops when the total reaches 500,000).
  * SIGTERM, --time-limit-min: the program stops between two batches, writes the checkpoint and the
    summary, and exits 6 (or 8 if it has hits).  The hits are counted and written to the summary
    BEFORE the slow parts of the report; a SIGTERM during the report skips its remaining slow parts
    (emulation, fault injection, details).
  * A resume refuses to start (exit 2) when the ledger counts fewer evaluations than the checkpoint
    stores (the ledger was lost or replaced).

Outputs in --out: <tag>_summary.json, <tag>_SUMMARY.txt, <tag>_flagged.csv, <tag>_hits.json,
<tag>_hits_for_nvidia.npz / .json (only when there are hits), <tag>_<B>_paths.json (family A),
<tag>_checkpoint.npz (all records), <tag>_rule3_ledger.json.

Exit codes: 0 = search finished (every family's budget used or its candidates exhausted, or the
                 cap of rule 3 reached), no hit;
            8 = at least one hit (finished or not: see "finished" in the summary);
            6 = not finished (time limit, signal or --debug-stop-after), no hit so far;
            4 = stop rule 2 fired (nothing searched); 1 = error; 2 = usage or refused start.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import itertools
import json
import math
import os
import signal
import sys
import time

import numpy as np

import circuit
import encode
import model
import pipeline
import scan_weight1
from _util import (code_fingerprint, log, package_versions, read_json, sha256_file, sha256_text, unpack_bits,
                   write_json)

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_RULE2, EXIT_NOT_FINISHED, EXIT_HITS = 0, 1, 2, 4, 6, 8

# ---- PLAN_SESION_2.md, fixed before the run --------------------------------------------------------
RULE3_CAP = 500000                       # REGLAS_DE_PARADA.md rule 3: at most 500,000 candidates per model
PLAN_PRIOR_EVALUATIONS = 24152           # PLAN_SESION_2.md section 5, D1 (2026-11-17, evening): the single faults of
                                         # the Fast model already scanned count toward its 500,000: 23,797 of session
                                         # 1 at d = 9 + 355 of its d = 3 code exercise = 24,152 prior evaluations
FAMILIES = ("A", "B", "C")
PLAN_BUDGETS = {"A": {"X": 150000, "Z": 150000}, "B": {"X": 75000, "Z": 75000}, "C": {"X": 25000, "Z": 25000}}
SEED_BASE = 20261117
SEED_OFFSETS = {"A": {"X": 0, "Z": 1}, "B": {"X": 10, "Z": 11}, "C": {"X": 20, "Z": 21}}
MIN_SIZE, MAX_SIZE = 2, 4                # 4 = ceil(d/2) - 1 at d = 9
A_SIZES = (4, 3, 2)                      # "all its subsets of size 4, then of size 3, then of size 2"
A_GRAPH_P = 0.006
A_PERTURBATION = 0.05
A_REL_TOL = 1e-9
A_MAX_PATHS = 2000
A_MAX_RUNS = 20000
B_SEEDS = 500
B_STEPS = 150
B_MAX_TRIES = 64                         # PLAN_SESION_2.md section 5, family B: after 64 draws without an allowed
                                         # mutation the step proposes nothing
PLAN_D, PLAN_T, PLAN_PS, PLAN_BASES = 9, 9, (0.006, 0.003), ("X", "Z")
PLAN_MARGIN_FAST_D9 = 0.01438            # PLAN_SESION_2.md section 0 (session 1: 0.014380839148401492)
# ---- verification and reporting (not in the plan, unless the comment cites PLAN_SESION_2.md) --------
DEFAULT_LP_MODE, DEFAULT_LP_BIAS = "fp16", "separate"     # what session 1's comparison chose for Fast
LP_MAX = 2000                            # emulated candidates per basis at most (hits first)
TWO_PATH_SAMPLE = 200                    # candidates per basis checked by fault injection (plus every hit)
TWO_PATH_SEED = 20261199                 # draws that sample (a check, not a search: not a seed of the plan)
TWO_PATH_MAX_HITS = 2000
NVIDIA_MIN_ROWS = 256                    # PLAN_SESION_2.md section 5: at least 256 rows per basis of the file for
                                         # NVIDIA's module (hits repeated)
NVIDIA_MAX_HITS = 2000                   # PLAN_SESION_2.md section 5: at most 2,000 distinct hits per basis sent to
                                         # NVIDIA's module (the first in evaluation order; a truncation is recorded)
DETAILS_PER_BASIS = 200

FAM_CODE = {"A": 0, "B": 1, "C": 2}
FAM_NAME = {0: "A", 1: "B", 2: "C"}
_STOP = {"signal": None}


class Stop(Exception):
    """Raised between two batches to end the search early (time limit, signal, debug stop, cap)."""

    def __init__(self, reason):
        Exception.__init__(self, reason)
        self.reason = reason


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    raise TypeError("not JSON serialisable: %r" % (type(o),))


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

def make_config(**overrides):
    """The plan's configuration; the self-checks override some keys (smaller d, budgets, ...).
    The command line always runs the plan's values."""
    cfg = {
        "d": PLAN_D, "T": PLAN_T, "ps": list(PLAN_PS), "bases": list(PLAN_BASES),
        "budgets": dict((f, dict(PLAN_BUDGETS[f])) for f in FAMILIES),
        "cap": RULE3_CAP, "prior_evaluations": PLAN_PRIOR_EVALUATIONS,
        "seed_base": SEED_BASE, "seed_offsets": dict((f, dict(SEED_OFFSETS[f])) for f in FAMILIES),
        "a_graph_p": A_GRAPH_P, "a_perturbation": A_PERTURBATION, "a_rel_tol": A_REL_TOL,
        "a_max_paths": A_MAX_PATHS, "a_max_runs": A_MAX_RUNS, "b_seeds": B_SEEDS, "b_steps": B_STEPS,
        "out": None, "tag": "search",
        "margin": PLAN_MARGIN_FAST_D9, "margin_source": "PLAN_SESION_2.md section 0",
        "lp_mode": DEFAULT_LP_MODE, "lp_bias": DEFAULT_LP_BIAS, "lp_source": "default", "lp_max": LP_MAX,
        "batch": 0, "checkpoint_min": 3.0, "time_limit_min": 0.0, "restart": False, "stop_after": None,
        "check_rule2": True, "two_path_sample": TWO_PATH_SAMPLE, "session1": None,
        "nvidia_min_rows": NVIDIA_MIN_ROWS, "nvidia_max_hits": NVIDIA_MAX_HITS, "extra": {},
    }
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError("unknown configuration key %r" % (k,))
        cfg[k] = v
    return cfg


_PLAN_KEYS = ("d", "T", "ps", "bases", "budgets", "cap", "prior_evaluations", "seed_base", "seed_offsets",
              "a_graph_p", "a_perturbation", "a_rel_tol", "a_max_paths", "a_max_runs", "b_seeds", "b_steps",
              "nvidia_min_rows", "nvidia_max_hits")
# What the summary says beside "numbers_as_planned" (which compares the numbers above, among them the prior
# count of D1 and the rows and hits of the file for NVIDIA's module): the readings of the plan that
# PLAN_SESION_2.md section 5 fixes (written 2026-11-17, evening, before session 2 ran), which the code follows.
READINGS_AND_PRECISIONS = (
    "fixed in PLAN_SESION_2.md section 5 (2026-11-17, evening, before session 2 ran) and followed by the code: "
    "D1, rule 3 and session 1: 24,152 prior evaluations (session 1's 23,797 single faults at d = 9 and the 355 of its "
    "d = 3 code exercise), the search stops when the total reaches 500,000; D2, section 0: session 1's large outputs "
    "are not attached (its two small files travel SHA-256 pinned; the mechanism lists are rebuilt and checked); "
    "family A: the exact path is path 1, then the distinct paths of the randomised runs; family B: the chains advance "
    "together, the voxels of the score, the mutation draw, duplicate steps, integer acceptance; generators and order; "
    "hits and confirmation: the 16-bit emulation inside the search step, NVIDIA's module on at least 256 rows and at "
    "most 2,000 distinct hits per basis; section 4, the case below the cap")


def differences_from_plan(cfg):
    """Keys whose value is not the plan's (the command line has none when --prior-evaluations is the plan's
    24152; the self-checks have some)."""
    plan = make_config()
    return [k for k in _PLAN_KEYS if json.dumps(cfg[k], sort_keys=True) != json.dumps(plan[k], sort_keys=True)]


def seed_of(cfg, family, basis):
    return int(cfg["seed_base"]) + int(cfg["seed_offsets"][family][basis])


def validate_config(cfg):
    """Raises ValueError on a configuration the program refuses."""
    bases = list(cfg["bases"])
    if not bases or len(set(bases)) != len(bases) or any(b not in ("X", "Z") for b in bases):
        raise ValueError("bases must be X and/or Z, each once; got %r" % (bases,))
    ps = [float(p) for p in cfg["ps"]]
    if not ps or len(set(ps)) != len(ps):
        raise ValueError("ps must list distinct values; got %r" % (ps,))
    if float(cfg["a_graph_p"]) not in ps:
        raise ValueError("the p of family A's graph (%g) must be one of ps %r" % (cfg["a_graph_p"], ps))
    total = 0
    for f in FAMILIES:
        for b in bases:
            v = int(cfg["budgets"][f][b])
            if v < 0:
                raise ValueError("negative budget for family %s basis %s" % (f, b))
            total += v
    cap = int(cfg["cap"])
    if total > cap:
        raise ValueError("the budgets add up to %d, more than the cap of rule 3 (%d)" % (total, cap))
    prior = int(cfg["prior_evaluations"])
    if prior < 0 or prior >= cap:
        raise ValueError("prior_evaluations must be in [0, cap); got %d" % (prior,))
    if int(cfg["b_seeds"]) < 0 or int(cfg["b_steps"]) < 0:
        raise ValueError("b_seeds and b_steps must be non-negative")
    if int(cfg["d"]) < 3 or int(cfg["T"]) < 2:
        raise ValueError("d must be >= 3 and T >= 2")
    return total


# ----------------------------------------------------------------------------
# the rule-3 ledger: write-ahead count of the evaluations started
# ----------------------------------------------------------------------------

class Ledger(object):
    """Count of the candidate evaluations STARTED in this output folder for this model, written
    and flushed to disk BEFORE each evaluation.  Never reset by this program (not by a resume, not
    by --restart): evaluations that were started and lost to an interruption stay counted, so the
    count can only be above the number of stored candidates, never below."""

    def __init__(self, path, weights_sha256, cap, prior):
        self.path = path
        if os.path.isfile(path):
            old = read_json(path)
            if str(old.get("weights_sha256")) != str(weights_sha256):
                raise RuntimeError("the ledger %s belongs to another weight file (%s); this run uses %s"
                                   % (path, old.get("weights_sha256"), weights_sha256))
            if int(old.get("cap", -1)) != int(cap) or int(old.get("prior_evaluations", -1)) != int(prior):
                raise RuntimeError("the ledger %s was written with cap %s and prior evaluations %s; this run asks "
                                   "for %d and %d" % (path, old.get("cap"), old.get("prior_evaluations"), cap, prior))
            self.d = old
        else:
            self.d = {"weights_sha256": str(weights_sha256), "cap": int(cap), "prior_evaluations": int(prior),
                      "evaluations_started": 0, "writes": 0, "created_utc": _now(), "updated_utc": _now(),
                      "meaning": "candidate evaluations started in this output folder, counted before each "
                                 "evaluation; never reset; the program starts no evaluation that would take "
                                 "evaluations_started above cap - prior_evaluations"}
            self._save()

    @property
    def started(self):
        return int(self.d["evaluations_started"])

    def allowance(self):
        return int(self.d["cap"]) - int(self.d["prior_evaluations"]) - int(self.d["evaluations_started"])

    def start(self, k):
        k = int(k)
        if k < 0 or k > self.allowance():
            raise AssertionError("BUDGET GUARD: %d more evaluations asked, %d allowed by the cap of rule 3"
                                 % (k, self.allowance()))
        self.d["evaluations_started"] = int(self.d["evaluations_started"]) + k
        self.d["writes"] = int(self.d.get("writes", 0)) + 1
        self.d["updated_utc"] = _now()
        self._save()

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------
# family A: the matcher's graph, doubled by the parity of the observable
# ----------------------------------------------------------------------------

def matcher_graph(matcher, num_detectors):
    """The edges of PyMatching's own graph as matcher.edges() lists them, sorted by (u, v):
    {'u', 'v' (-1 = the boundary), 'par' (1 = flips observable 0), 'w' (PyMatching's weight),
    'prob' (its error probability), 'keys' ((detectors, observables) of each edge)}."""
    bnd = set(int(b) for b in (getattr(matcher, "boundary", None) or ()))
    rows = []
    for a, b, attr in matcher.edges():
        fids = set(int(f) for f in (attr.get("fault_ids") or ()))
        if fids - {0}:
            raise AssertionError("an edge of the matcher flips observables %r; only observable 0 exists" % (sorted(fids),))
        ends = [int(x) for x in (a, b) if x is not None and int(x) not in bnd]
        if not ends:
            raise AssertionError("an edge of the matcher joins two boundary nodes: %r" % ((a, b),))
        if len(ends) == 1:
            u, v = ends[0], -1
        else:
            u, v = min(ends), max(ends)
            if u == v:
                raise AssertionError("an edge of the matcher is a loop at node %d" % (u,))
        if u >= num_detectors or v >= num_detectors:
            raise AssertionError("an edge of the matcher touches node %d, beyond the %d detectors" % (max(u, v), num_detectors))
        w = float(attr.get("weight"))
        if not (w > 0.0) or math.isinf(w):
            raise AssertionError("edge (%d, %d) of the matcher has weight %r; positive finite weights are expected" % (u, v, w))
        rows.append((u, v, 1 if 0 in fids else 0, w, float(attr.get("error_probability", -1.0))))
    rows.sort(key=lambda r: (r[0], r[1]))
    for k in range(1, len(rows)):
        if rows[k][:2] == rows[k - 1][:2]:
            raise AssertionError("the matcher lists the edge (%d, %d) twice" % rows[k][:2])
    out = {"u": np.array([r[0] for r in rows], dtype=np.int64), "v": np.array([r[1] for r in rows], dtype=np.int64),
           "par": np.array([r[2] for r in rows], dtype=np.uint8), "w": np.array([r[3] for r in rows], dtype=np.float64),
           "prob": np.array([r[4] for r in rows], dtype=np.float64)}
    out["keys"] = [(((r[0],) if r[1] < 0 else (r[0], r[1])), ((0,) if r[2] else ())) for r in rows]
    return out


class DoubledGraph(object):
    """Node 2k + a = detector k in layer a (a = parity of observable 0 so far); node 2n + a = the
    boundary in layer a.  An edge (u, v) that flips the observable joins layer a to layer 1 - a.
    A path from the boundary in layer 0 to the boundary in layer 1 is a set of graph-like errors
    with an empty symptom that flips the observable: a logical operator."""

    def __init__(self, num_detectors, eu, ev, epar):
        nd = int(num_detectors)
        self.num_detectors = nd
        self.n_nodes = 2 * (nd + 1)
        self.src = 2 * nd
        self.dst = 2 * nd + 1
        self.n_edges = int(len(eu))
        adj = [[] for _ in range(self.n_nodes)]
        for e in range(self.n_edges):
            u = int(eu[e])
            v = nd if int(ev[e]) < 0 else int(ev[e])
            f = int(epar[e]) & 1
            for a in (0, 1):
                x = 2 * u + a
                y = 2 * v + (a ^ f)
                adj[x].append((y, e))
                adj[y].append((x, e))
        self.adj = adj


def shortest_path(graph, w):
    """Exact Dijkstra (non-negative weights w, a list indexed by edge) from the boundary in layer 0
    to the boundary in layer 1.  Returns (distance, [edge indices from start to end]) or
    (inf, None).  Ties are broken by node number (heap order), so the result is deterministic."""
    inf = float("inf")
    n = graph.n_nodes
    dist = [inf] * n
    done = [False] * n
    prev_e = [-1] * n
    prev_n = [-1] * n
    src, dst = graph.src, graph.dst
    dist[src] = 0.0
    heap = [(0.0, src)]
    adj = graph.adj
    while heap:
        dx, x = heapq.heappop(heap)
        if done[x]:
            continue
        done[x] = True
        if x == dst:
            break
        for y, e in adj[x]:
            if done[y]:
                continue
            nd_ = dx + w[e]
            if nd_ < dist[y]:
                dist[y] = nd_
                prev_e[y] = e
                prev_n[y] = x
                heapq.heappush(heap, (nd_, y))
    if not done[dst]:
        return inf, None
    walk = []
    x = dst
    while x != src:
        walk.append(prev_e[x])
        x = prev_n[x]
    walk.reverse()
    return dist[dst], walk


def find_min_paths(graph, w0, seed, max_paths, max_runs, perturbation, rel_tol, progress=None):
    """W_min by exact Dijkstra on the original weights, then randomised runs (plan, family A).
    The exact path is path 1 and counts toward max_paths (PLAN_SESION_2.md section 5, family A); the
    randomised runs then add distinct paths (a run that returns the exact path's set of edges is not a
    new path).  Returns a dict with w_min, the exact path, the distinct paths (in the order found,
    the exact one first) and the counts.  Raises AssertionError if a run finds a path lighter than W_min."""
    w0 = [float(x) for x in w0]
    if any((not (x >= 0.0)) or math.isinf(x) for x in w0):
        raise ValueError("edge weights must be finite and non-negative")
    dist0, exact = shortest_path(graph, w0)
    if exact is None:
        raise AssertionError("no path joins the boundary in layer 0 to the boundary in layer 1: the graph has no "
                             "logical operator")
    w_min = math.fsum(w0[e] for e in exact)
    if abs(w_min - dist0) > 1e-9 * max(1.0, abs(w_min)):
        raise AssertionError("the exact path weighs %r but Dijkstra's distance is %r" % (w_min, dist0))
    W = np.asarray(w0, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    paths, keys = [], set()
    runs = heavier = repeated = exact_again = 0
    exact_key = tuple(sorted(exact))
    if int(max_paths) > 0:
        # PLAN_SESION_2.md section 5, family A: the exact minimum-weight path of the plain Dijkstra on the
        # original weights is path 1 (it counts toward the 2,000)
        keys.add(exact_key)
        paths.append(list(exact))
    t0 = time.time()
    last = t0
    while runs < int(max_runs) and len(paths) < int(max_paths):
        u = rng.random(len(w0))
        wp = (W * (1.0 + float(perturbation) * u)).tolist()
        _dist, walk = shortest_path(graph, wp)
        runs += 1
        if walk is None:
            raise AssertionError("a randomised run found no path although the exact run did")
        wt = math.fsum(w0[e] for e in walk)
        if wt < w_min * (1.0 - float(rel_tol)):
            raise AssertionError("EXACTNESS: a randomised run found a path of original weight %.17g below the exact "
                                 "minimum %.17g" % (wt, w_min))
        if abs(wt - w_min) > float(rel_tol) * abs(w_min):
            heavier += 1
            continue
        key = tuple(sorted(walk))
        if key in keys:
            repeated += 1                       # also a run that returns the exact path's set of edges
            if key == exact_key:
                exact_again += 1
            continue
        keys.add(key)
        paths.append(list(walk))
        now = time.time()
        if progress is not None and now - last > 30.0:
            last = now
            progress("path finder: %d runs, %d distinct minimum-weight paths, %.1f ms per run"
                     % (runs, len(paths), 1000.0 * (now - t0) / runs))
    return {"w_min": w_min, "exact_path": list(exact), "exact_path_edges": len(exact), "paths": paths,
            "path_1_is_the_exact_path": bool(paths) and paths[0] == list(exact),
            "runs": runs, "runs_heavier_than_w_min": heavier, "runs_repeating_a_path": repeated,
            "runs_returning_the_exact_path": exact_again,
            "distinct_min_paths": len(paths), "seconds": time.time() - t0,
            "stopped_because": ("max_paths" if len(paths) >= int(max_paths) else "max_runs")}


def map_paths_to_mechanisms(paths, edge_keys, key_to_mechs, prob):
    """Each edge -> the undecomposed mechanism with the same (detectors, observables); if several,
    the most probable (then the smaller index); if none, the path is dropped.  A path that uses an
    edge twice is dropped too.  Returns (kept lists of mechanism indices, counts)."""
    kept = []
    no_mech = repeat = 0
    for walk in paths:
        if len(set(walk)) != len(walk):
            repeat += 1
            continue
        mechs = []
        ok = True
        for e in walk:
            cands = key_to_mechs.get(edge_keys[e])
            if not cands:
                ok = False
                break
            mechs.append(int(max(cands, key=lambda i: (float(prob[i]), -int(i)))))
        if not ok:
            no_mech += 1
            continue
        if len(set(mechs)) != len(mechs):
            repeat += 1
            continue
        kept.append(mechs)
    return kept, {"dropped_no_mechanism": no_mech, "dropped_repeated_edge_or_mechanism": repeat,
                  "kept": len(kept)}


def family_a_stream(kept_paths, stats):
    """For each kept path in the order found: its subsets of size 4, then 3, then 2."""
    for pi, path in enumerate(kept_paths):
        stats["paths_reached"] = pi + 1
        for k in A_SIZES:
            for combo in itertools.combinations(path, k):
                stats["subsets_enumerated_size_%d" % (k,)] += 1
                yield tuple(sorted(int(c) for c in combo))


# ----------------------------------------------------------------------------
# families B and C
# ----------------------------------------------------------------------------

def propose_mutation(rng, F, neighbors, max_tries=B_MAX_TRIES):
    """One mutation of the sorted tuple F (plan, family B).  Returns (new sorted tuple, move) or
    (None, None) when no allowed move could be drawn in max_tries draws."""
    F = list(F)
    moves = ["replace"]
    if len(F) < MAX_SIZE:
        moves.append("add")
    if len(F) > MIN_SIZE:
        moves.append("remove")
    for _ in range(int(max_tries)):
        mv = moves[int(rng.integers(len(moves)))]
        i = int(rng.integers(len(F)))
        if mv == "remove":
            return tuple(sorted(F[:i] + F[i + 1:])), mv
        cand = [c for c in neighbors(F[i]) if c not in F]
        if not cand:
            continue
        c = int(cand[int(rng.integers(len(cand)))])
        if mv == "replace":
            G = F[:i] + F[i + 1:] + [c]
        else:
            G = F + [c]
        return tuple(sorted(G)), mv
    return None, None


def adjacent_pairs(det_lists, num_detectors):
    """All pairs (i < j) of mechanisms that share at least one detector, sorted; int64 (n, 2)."""
    n = len(det_lists)
    per_det = [[] for _ in range(int(num_detectors))]
    for i, ds in enumerate(det_lists):
        for k in ds:
            per_det[int(k)].append(i)
    codes = []
    for lst in per_det:
        if len(lst) < 2:
            continue
        a = np.array(sorted(set(lst)), dtype=np.int64)
        iu, ju = np.triu_indices(len(a), k=1)
        codes.append(a[iu] * n + a[ju])
    if not codes:
        return np.zeros((0, 2), dtype=np.int64)
    c = np.unique(np.concatenate(codes))
    return np.stack([c // n, c % n], axis=1)


# ----------------------------------------------------------------------------
# one basis: circuits, mechanisms, matchers
# ----------------------------------------------------------------------------

class BasisState(object):
    def __init__(self, cfg, basis):
        d, T = int(cfg["d"]), int(cfg["T"])
        ps = [float(p) for p in cfg["ps"]]
        ref_p = float(cfg["a_graph_p"])
        self.basis, self.d, self.T, self.ps, self.ref_p = basis, d, T, ps, ref_p
        self.h = (d * d - 1) // 2
        self.ndet = 2 * T * self.h
        self.nvox = 4 * T * d * d
        self.nbytes = (self.nvox + 7) // 8
        self.circuits = {}
        mechs = {}
        for p in ps:
            self.circuits[p] = circuit.build_circuit(d, T, basis, p=p)
            mechs[p] = circuit.mechanisms_from_dem(circuit.dem_plain(self.circuits[p]))
            mechs[p].assert_unique()
        ref = mechs[ref_p]
        self.ref = ref
        self.n_mech = ref.n
        self.index_of = dict((ref.key(i), i) for i in range(ref.n))
        self.key_to_mechs = dict((k, [i]) for k, i in self.index_of.items())
        self.probs = {}
        for p in ps:
            if p == ref_p:
                self.probs[p] = ref.prob.copy()
                continue
            if set(mechs[p].keys()) != set(self.index_of.keys()):
                raise RuntimeError("basis %s: the set of symptoms differs between p=%g and p=%g" % (basis, ref_p, p))
            arr = np.zeros(ref.n, dtype=np.float64)
            for i in range(mechs[p].n):
                arr[self.index_of[mechs[p].key(i)]] = mechs[p].prob[i]
            self.probs[p] = arr
        self.sym = np.zeros((ref.n + 1, self.ndet), dtype=np.uint8)       # last row: padding (no fault)
        self.sym[:ref.n] = ref.dense_dets()
        self.obsv = np.zeros(ref.n + 1, dtype=np.uint8)
        self.obsv[:ref.n] = ref.dense_obs()[:, 0]
        self.matchers = dict((p, pipeline.build_matcher(self.circuits[p])[0]) for p in ps)
        self.circuit_sha256 = dict(("%g" % (p,), sha256_text(str(self.circuits[p]))) for p in ps)
        self.decmask = encode.decision_voxel_mask(d, T, basis).reshape(4, T * d * d)
        self.layout = circuit.detector_layout(d, T, basis)
        self._det_mechs = None
        self._nbr = {}
        self._injector = None

    def neighbors(self, m):
        """Sorted mechanisms (other than m) that share at least one detector with m."""
        if self._det_mechs is None:
            per = [[] for _ in range(self.ndet)]
            for i, ds in enumerate(self.ref.dets):
                for k in ds:
                    per[int(k)].append(i)
            self._det_mechs = per
        r = self._nbr.get(m)
        if r is None:
            s = set()
            for k in self.ref.dets[m]:
                s.update(self._det_mechs[int(k)])
            s.discard(m)
            r = sorted(s)
            self._nbr[m] = r
        return r

    def injector(self):
        if self._injector is None:
            self._injector = circuit.FaultInjector(self.circuits[self.ref_p])
        return self._injector

    def dets_obs(self, sets):
        """Dense detection events (N, ndet) and observable flips (N,) of a list of index tuples."""
        N = len(sets)
        mem = np.full((N, MAX_SIZE), self.n_mech, dtype=np.int64)
        for r, s in enumerate(sets):
            if not (MIN_SIZE <= len(s) <= MAX_SIZE) or len(set(s)) != len(s):
                raise AssertionError("candidate %r is not a set of %d to %d distinct mechanisms" % (s, MIN_SIZE, MAX_SIZE))
            mem[r, :len(s)] = s
        dets = self.sym[mem[:, 0]].copy()
        obs = self.obsv[mem[:, 0]].copy()
        for c in range(1, MAX_SIZE):
            dets ^= self.sym[mem[:, c]]
            obs ^= self.obsv[mem[:, c]]
        return dets, obs


def score_parts(st, dets, dec_packed, residual):
    """(first term of s, symptom weight, residual weight, s) for every row.  The first term counts
    the decisions equal to 1 whose (round, row, column) carries no detection event of the candidate
    in the network input (channels 0 and 1)."""
    N = int(dets.shape[0])
    TT = st.T * st.d * st.d
    x = encode.encode(dets, st.d, st.T, st.basis)
    pos = ((x[:, 0] != 0) | (x[:, 1] != 0)).reshape(N, 1, TT)
    bits = unpack_bits(dec_packed, st.nvox).reshape(N, 4, TT).astype(bool)
    on = bits & st.decmask[None, :, :]
    n_off = (on & ~pos).sum(axis=(1, 2)).astype(np.int64)
    sym_w = dets.astype(np.int64).sum(axis=1)
    res_w = np.asarray(residual).astype(np.int64).sum(axis=1)
    return n_off, sym_w, res_w, n_off + res_w - sym_w


def evaluate_sets(net, st, sets, batch):
    """My copy in double precision on the candidates; returns the record fields of every row."""
    dets, obs = st.dets_obs(sets)
    o = pipeline.run_network(net, dets, st.d, st.T, st.basis, mode="f64", batch=batch)
    n_off, sym_w, res_w, score = score_parts(st, dets, o["dec_packed"], o["residual"])
    N = len(sets)
    base = np.zeros((N, len(st.ps)), dtype=np.uint8)
    fin = np.zeros((N, len(st.ps)), dtype=np.uint8)
    for j, p in enumerate(st.ps):
        base[:, j] = pipeline.pm_decode(st.matchers[p], dets)
        fin[:, j] = o["pre_L"] ^ pipeline.pm_decode(st.matchers[p], o["residual"])
    return {"sym_w": sym_w, "obs": obs, "dec": o["dec_packed"], "n_dec_on": o["n_dec_on"], "n_off": n_off,
            "res_w": res_w, "pre_L": o["pre_L"], "margin": o["margin_dec"], "max_dec": o["max_dec"],
            "score": score, "base": base, "fin": fin}


def classify(obs, base, fin):
    """obs (N,), base and fin (N, number of p) -> boolean arrays.  hit_p: the pipeline is wrong and
    PyMatching alone is right at that p; both_p: both wrong; hit / both: at some p."""
    o = np.asarray(obs).astype(np.uint8).reshape(-1, 1)
    base_ok = np.asarray(base).astype(np.uint8) == o
    ok = np.asarray(fin).astype(np.uint8) == o
    hit_p = ~ok & base_ok
    both_p = ~ok & ~base_ok
    return {"base_ok": base_ok, "ok": ok, "hit_p": hit_p, "both_p": both_p,
            "hit": hit_p.any(axis=1), "both": both_p.any(axis=1)}


# ----------------------------------------------------------------------------
# the store of evaluated candidates (one per basis)
# ----------------------------------------------------------------------------

_FIELDS = ("members", "family", "b_chain", "b_step", "sym_w", "obs", "dec", "n_dec_on", "n_off", "res_w",
           "pre_L", "margin", "max_dec", "score", "base", "fin")


class Store(object):
    def __init__(self, capacity, nbytes, n_p):
        cap = int(capacity)
        self.capacity = cap
        self.n = 0
        self.members = np.full((cap, MAX_SIZE), -1, dtype=np.int32)
        self.family = np.zeros(cap, dtype=np.int8)
        self.b_chain = np.full(cap, -1, dtype=np.int32)
        self.b_step = np.full(cap, -1, dtype=np.int32)
        self.sym_w = np.zeros(cap, dtype=np.int32)
        self.obs = np.zeros(cap, dtype=np.uint8)
        self.dec = np.zeros((cap, int(nbytes)), dtype=np.uint8)
        self.n_dec_on = np.zeros(cap, dtype=np.int32)
        self.n_off = np.zeros(cap, dtype=np.int32)
        self.res_w = np.zeros(cap, dtype=np.int32)
        self.pre_L = np.zeros(cap, dtype=np.uint8)
        self.margin = np.zeros(cap, dtype=np.float64)
        self.max_dec = np.zeros(cap, dtype=np.float64)
        self.score = np.zeros(cap, dtype=np.int64)
        self.base = np.zeros((cap, int(n_p)), dtype=np.uint8)
        self.fin = np.zeros((cap, int(n_p)), dtype=np.uint8)
        self.index = {}
        self.count = dict((f, 0) for f in FAMILIES)

    def key(self, row):
        return tuple(int(x) for x in self.members[row] if x >= 0)

    def add(self, sets, res, fam, chains=None, step=None):
        k = len(sets)
        lo, hi = self.n, self.n + k
        if hi > self.capacity:
            raise AssertionError("the store of evaluated candidates is full (%d)" % (self.capacity,))
        for r, s in enumerate(sets):
            if s in self.index:
                raise AssertionError("candidate %r would be stored twice" % (s,))
            self.members[lo + r, :] = -1
            self.members[lo + r, :len(s)] = s
            self.index[s] = lo + r
        self.family[lo:hi] = FAM_CODE[fam]
        if chains is not None:
            self.b_chain[lo:hi] = np.asarray(chains, dtype=np.int32)
            self.b_step[lo:hi] = int(step)
        for name in _FIELDS[4:]:
            getattr(self, name)[lo:hi] = res[name]
        self.n = hi
        self.count[fam] += k

    def arrays(self, prefix):
        return dict((prefix + name, getattr(self, name)[:self.n]) for name in _FIELDS)

    def load(self, z, prefix, n):
        n = int(n)
        if n > self.capacity:
            raise RuntimeError("the checkpoint holds %d candidates, more than the capacity %d" % (n, self.capacity))
        for name in _FIELDS:
            arr = z[prefix + name]
            if arr.shape[0] != n:
                raise RuntimeError("checkpoint field %s%s has %d rows, expected %d" % (prefix, name, arr.shape[0], n))
            getattr(self, name)[:n] = arr
        self.n = n
        self.index = {}
        self.count = dict((f, 0) for f in FAMILIES)
        for row in range(n):
            s = self.key(row)
            if s in self.index:
                raise RuntimeError("the checkpoint holds candidate %r twice" % (s,))
            self.index[s] = row
            self.count[FAM_NAME[int(self.family[row])]] += 1


# ----------------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------------

class Search(object):
    def __init__(self, net, cfg, states, code_fp):
        self.net = net
        self.cfg = cfg
        self.states = states
        self.bases = list(cfg["bases"])
        self.code_fp = code_fp
        self.out = cfg["out"]
        self.tag = cfg["tag"]
        st0 = states[self.bases[0]]
        self.batch = int(cfg["batch"]) if int(cfg["batch"]) > 0 else model.auto_batch(
            st0.T, st0.d, max(l.out_ch for l in net.layers))
        self.stores = {}
        for b in self.bases:
            cap = sum(int(cfg["budgets"][f][b]) for f in FAMILIES)
            self.stores[b] = Store(cap, states[b].nbytes, len(states[b].ps))
        self.fstate = dict((f, dict((b, {"done": False, "end": None, "stats": {}}) for b in self.bases))
                           for f in FAMILIES)
        self.paths = {}
        self.ckpt_path = os.path.join(self.out, "%s_checkpoint.npz" % (self.tag,))
        self.ledger = None
        self.t_start = time.time()
        self.last_ckpt = time.time()
        self.last_log = time.time()
        self.evaluated_this_call = 0
        self.seconds_evaluating = 0.0
        self.fingerprint = None

    # ---- fingerprint, checkpoint ------------------------------------------------------------
    def make_fingerprint(self):
        cfg = self.cfg
        obj = {"code": self.code_fp, "weights": str(self.net.sha256),
               "plan": dict((k, cfg[k]) for k in _PLAN_KEYS), "prior": int(cfg["prior_evaluations"]),
               "circuits": dict((b, self.states[b].circuit_sha256) for b in self.bases),
               "mechanisms": dict((b, self.states[b].n_mech) for b in self.bases), "b_max_tries": B_MAX_TRIES}
        self.fingerprint = sha256_text(json.dumps(obj, sort_keys=True, default=_default))
        return self.fingerprint

    def save_checkpoint(self):
        arrays = {}
        for b in self.bases:
            arrays.update(self.stores[b].arrays(b + "_"))
        meta = {"fingerprint": self.fingerprint, "n": dict((b, self.stores[b].n) for b in self.bases),
                "families": self.fstate, "ledger_started": self.ledger.started if self.ledger else None,
                "saved_utc": _now()}
        arrays["meta_json"] = np.array(json.dumps(meta, sort_keys=True, default=_default))
        tmp = self.ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, self.ckpt_path)
        self.last_ckpt = time.time()

    def load_checkpoint(self):
        """True if a checkpoint was loaded.  A checkpoint of other code, weights or arguments raises
        RuntimeError unless restart is set (then it is moved aside)."""
        if not os.path.isfile(self.ckpt_path):
            return False
        if self.cfg["restart"]:
            stale = "%s.stale.%s" % (self.ckpt_path, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
            os.replace(self.ckpt_path, stale)
            log("restart: the checkpoint was moved to %s (the ledger of rule 3 is kept and still counts)" % (stale,))
            return False
        with np.load(self.ckpt_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            if meta.get("fingerprint") != self.fingerprint:
                raise RuntimeError("the checkpoint %s belongs to other code, weights or arguments; nothing was "
                                   "evaluated.  --restart moves it aside (the ledger of rule 3 keeps counting)"
                                   % (self.ckpt_path,))
            for b in self.bases:
                self.stores[b].load(z, b + "_", meta["n"][b])
        for f in FAMILIES:
            for b in self.bases:
                saved = (meta.get("families") or {}).get(f, {}).get(b)
                if saved:
                    self.fstate[f][b] = saved
        log("resumed from %s: %s candidates stored"
            % (self.ckpt_path, ", ".join("%s %d" % (b, self.stores[b].n) for b in self.bases)))
        return True

    def maybe_checkpoint(self):
        if time.time() - self.last_ckpt >= 60.0 * float(self.cfg["checkpoint_min"]):
            self.save_checkpoint()
            log("checkpoint written (%s)" % (", ".join("%s %d" % (b, self.stores[b].n) for b in self.bases),))

    # ---- evaluation with the guards ---------------------------------------------------------
    def _check_stop(self):
        if _STOP["signal"] is not None:
            raise Stop("signal %s" % (_STOP["signal"],))
        lim = float(self.cfg["time_limit_min"])
        if lim > 0 and time.time() - self.t_start > 60.0 * lim:
            raise Stop("time limit of %g min" % (lim,))

    def evaluate(self, basis, fam, sets, chains=None, step=None):
        """Evaluates new candidates in batches; the guards run before every batch."""
        st = self.states[basis]
        store = self.stores[basis]
        i = 0
        while i < len(sets):
            self._check_stop()
            k = min(self.batch, len(sets) - i)
            allow = self.ledger.allowance()
            if allow <= 0:
                raise Stop("cap of rule 3")
            k = min(k, allow)
            if self.cfg["stop_after"] is not None:
                left = int(self.cfg["stop_after"]) - self.evaluated_this_call
                if left <= 0:
                    raise Stop("debug stop after %d evaluations" % (int(self.cfg["stop_after"]),))
                k = min(k, left)
            chunk = sets[i:i + k]
            self.ledger.start(len(chunk))                 # written to disk before the evaluation
            t0 = time.time()
            res = evaluate_sets(self.net, st, chunk, self.batch)
            self.seconds_evaluating += time.time() - t0
            store.add(chunk, res, fam, chains=None if chains is None else chains[i:i + k], step=step)
            self.evaluated_this_call += len(chunk)
            i += k
            now = time.time()
            if now - self.last_log > 60.0:
                self.last_log = now
                total = sum(self.stores[b].n for b in self.bases)
                log("family %s basis %s: %d evaluated in this family; %d stored in all; ledger %d; %.4f s per "
                    "candidate in this run"
                    % (fam, basis, store.count[fam], total, self.ledger.started,
                       self.seconds_evaluating / max(1, self.evaluated_this_call)))
            self.maybe_checkpoint()

    def run_stream(self, basis, fam, stream, stats):
        """Families A and C: a stream that does not depend on results.  Returns how it ended."""
        store = self.stores[basis]
        budget = int(self.cfg["budgets"][fam][basis])
        pending = []
        seen = set()
        it = iter(stream)
        while True:
            if store.count[fam] + len(pending) >= budget:
                end = "budget used"
                break
            cand = next(it, None)
            if cand is None:
                end = "candidates exhausted"
                break
            if cand in seen:
                stats["duplicates_skipped"] += 1
                continue
            seen.add(cand)
            row = store.index.get(cand)
            if row is not None:
                if FAM_NAME[int(store.family[row])] != fam:
                    stats["duplicates_skipped"] += 1
                # else: evaluated by this family before an interruption (a resumed run replays it)
                continue
            pending.append(cand)
            if len(pending) >= self.batch:
                self.evaluate(basis, fam, pending)
                pending = []
        if pending:
            self.evaluate(basis, fam, pending)
        return end

    # ---- family A ---------------------------------------------------------------------------
    def find_paths(self, basis):
        if basis in self.paths:
            return self.paths[basis]
        cfg = self.cfg
        st = self.states[basis]
        seed = seed_of(cfg, "A", basis)
        matcher = st.matchers[st.ref_p]
        g = matcher_graph(matcher, st.ndet)
        params = {"seed": seed, "max_paths": int(cfg["a_max_paths"]), "max_runs": int(cfg["a_max_runs"]),
                  "perturbation": float(cfg["a_perturbation"]), "rel_tol": float(cfg["a_rel_tol"]),
                  "graph_p": st.ref_p}
        fp = sha256_text(json.dumps({"code": self.code_fp, "circuit": st.circuit_sha256["%g" % (st.ref_p,)],
                                     "params": params, "n_edges": len(g["keys"])}, sort_keys=True))
        path = os.path.join(self.out, "%s_%s_paths.json" % (self.tag, basis))
        res = None
        if os.path.isfile(path) and not cfg["restart"]:
            try:
                old = read_json(path)
                if old.get("fingerprint") == fp:
                    res = old
                    log("basis %s: family A paths read from %s (same code and arguments)" % (basis, path))
            except Exception:
                res = None
        if res is None:
            log("basis %s: family A: %d edges in the matcher's graph at p=%g; exact Dijkstra, then up to %d runs"
                % (basis, len(g["keys"]), st.ref_p, params["max_runs"]))
            graph = DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
            fm = find_min_paths(graph, g["w"], seed, params["max_paths"], params["max_runs"], params["perturbation"],
                                params["rel_tol"], progress=lambda t: log("basis %s: %s" % (basis, t)))
            kept, counts = map_paths_to_mechanisms(fm["paths"], g["keys"], st.key_to_mechs, st.probs[st.ref_p])
            exact_mech, _ = map_paths_to_mechanisms([fm["exact_path"]], g["keys"], st.key_to_mechs, st.probs[st.ref_p])
            # every kept path: empty symptom, observable flipped (the XOR of the members' symptoms)
            for mechs in kept:
                dd, oo = circuit.symptom_xor(st.ref, mechs)
                if dd.any() or int(oo[0]) != 1:
                    raise AssertionError("basis %s: a kept path %r is not a logical operator (symptom %r, flip %r)"
                                         % (basis, mechs, np.flatnonzero(dd).tolist(), oo.tolist()))
            n_with = sum(1 for k in g["keys"] if st.key_to_mechs.get(k))
            res = {"fingerprint": fp, "params": params, "n_edges": len(g["keys"]),
                   "edges_with_a_mechanism": n_with, "edges_without_a_mechanism": len(g["keys"]) - n_with,
                   "w_min": fm["w_min"], "exact_path_edges": fm["exact_path_edges"],
                   "exact_path_mechanisms": exact_mech[0] if exact_mech else None,
                   "path_1_is_the_exact_path": fm["path_1_is_the_exact_path"],
                   "runs": fm["runs"], "runs_heavier_than_w_min": fm["runs_heavier_than_w_min"],
                   "runs_repeating_a_path": fm["runs_repeating_a_path"],
                   "runs_returning_the_exact_path": fm["runs_returning_the_exact_path"],
                   "distinct_min_paths": fm["distinct_min_paths"],
                   "stopped_because": fm["stopped_because"], "seconds": fm["seconds"],
                   "paths_dropped_no_mechanism": counts["dropped_no_mechanism"],
                   "paths_dropped_repeated_edge": counts["dropped_repeated_edge_or_mechanism"],
                   "kept_paths": len(kept), "kept_path_lengths": dict(
                       (str(L), int(sum(1 for m in kept if len(m) == L))) for L in sorted(set(len(m) for m in kept))),
                   "edge_paths": fm["paths"], "kept_mechanism_paths": kept}
            write_json(path, res)
            log("basis %s: family A: W_min %.6f (%d edges in the exact path, path 1); %d runs; %d distinct "
                "minimum-weight paths (path 1 included); %d kept, %d dropped (no mechanism), %d dropped (repeated edge)"
                % (basis, res["w_min"], res["exact_path_edges"], res["runs"], res["distinct_min_paths"],
                   res["kept_paths"], res["paths_dropped_no_mechanism"], res["paths_dropped_repeated_edge"]))
        self.paths[basis] = res
        return res

    def family_a(self, basis):
        res = self.find_paths(basis)
        stats = {"duplicates_skipped": 0, "paths_reached": 0}
        for k in A_SIZES:
            stats["subsets_enumerated_size_%d" % (k,)] = 0
        kept = [list(map(int, m)) for m in res["kept_mechanism_paths"]]
        stats["kept_paths_available"] = len(kept)
        # in the state at once (updated in place), so that a stop inside the family keeps its statistics
        self.fstate["A"][basis]["stats"] = stats
        end = self.run_stream(basis, "A", family_a_stream(kept, stats), stats)
        return end, stats

    # ---- family B ---------------------------------------------------------------------------
    def family_b(self, basis):
        cfg = self.cfg
        st = self.states[basis]
        store = self.stores[basis]
        budget = int(cfg["budgets"]["B"][basis])
        seed = seed_of(cfg, "B", basis)
        stats = {"seeds": 0, "steps": int(cfg["b_steps"]), "proposals": 0, "no_move_drawn": 0,
                 "duplicates_skipped": 0, "kept_moves": 0, "moves_proposed": {"replace": 0, "add": 0, "remove": 0},
                 "chain_generator": "numpy default_rng([%d, chain index])" % (seed,)}
        # in the state at once (updated in place), so that a stop inside the family keeps its statistics
        self.fstate["B"][basis]["stats"] = stats
        n = store.n
        rows_a = np.flatnonzero(store.family[:n] == FAM_CODE["A"])
        if len(rows_a) == 0 or budget <= 0 or int(cfg["b_seeds"]) <= 0:
            return ("no seed (family A evaluated nothing)" if len(rows_a) == 0 else "budget used"), stats
        order = np.lexsort((rows_a, store.margin[rows_a], -store.score[rows_a]))
        seed_rows = rows_a[order[:int(cfg["b_seeds"])]]
        nc = len(seed_rows)
        stats["seeds"] = nc
        stats["seed_scores"] = {"max": int(store.score[seed_rows].max()), "min": int(store.score[seed_rows].min())}
        F = [store.key(int(r)) for r in seed_rows]
        S = [int(store.score[int(r)]) for r in seed_rows]
        rngs = [np.random.default_rng([seed, k]) for k in range(nc)]
        end = "steps done"
        for step in range(int(cfg["b_steps"])):
            if store.count["B"] >= budget:
                end = "budget used"
                break
            props = []
            for k in range(nc):
                G, mv = propose_mutation(rngs[k], F[k], st.neighbors)
                props.append(G)
                stats["proposals"] += 1
                if G is None:
                    stats["no_move_drawn"] += 1
                else:
                    stats["moves_proposed"][mv] += 1
            new, new_chain, nk = [], [], set()
            for k, G in enumerate(props):
                if G is None:
                    continue
                row = store.index.get(G)
                if row is not None:
                    if not (int(store.family[row]) == FAM_CODE["B"] and int(store.b_chain[row]) == k
                            and int(store.b_step[row]) == step):
                        stats["duplicates_skipped"] += 1
                    # else: this very proposal was evaluated before an interruption (replay)
                    continue
                if G in nk:
                    stats["duplicates_skipped"] += 1
                    continue
                nk.add(G)
                new.append(G)
                new_chain.append(k)
            allow = budget - store.count["B"]
            truncated = len(new) > allow
            if truncated:
                new, new_chain = new[:allow], new_chain[:allow]
            if new:
                self.evaluate(basis, "B", new, chains=new_chain, step=step)
            if truncated:
                stats["truncated_at_step"] = step
                end = "budget used"
                break
            for k, G in enumerate(props):
                if G is None:
                    continue
                s_new = int(store.score[store.index[G]])
                if s_new >= S[k]:
                    F[k], S[k] = G, s_new
                    stats["kept_moves"] += 1
        stats["final_scores"] = {"max": int(max(S)), "min": int(min(S)), "mean": float(np.mean(S))}
        return end, stats

    # ---- family C ---------------------------------------------------------------------------
    def family_c(self, basis):
        st = self.states[basis]
        pairs = adjacent_pairs(st.ref.dets, st.ndet)
        # PLAN_SESION_2.md section 5: family C's order is default_rng(seed).permutation of the sorted list of
        # pairs.  numpy's Generator.permutation of a 2-D array shuffles np.arange(number of rows) and takes the
        # rows in that order; the code does the same with the row indices of the sorted list
        order = np.random.default_rng(seed_of(self.cfg, "C", basis)).permutation(len(pairs))
        stats = {"pairs_sharing_a_detector": int(len(pairs)), "duplicates_skipped": 0}
        # PLAN section 1: the number of such pairs is reported, so that the fraction covered is known.  The
        # statistics go into the state at once (updated in place) and the fractions are computed whatever
        # ends the family, also a stop (the cap of rule 3, the time limit, a signal); a resumed run computes
        # them again and overwrites them
        self.fstate["C"][basis]["stats"] = stats
        log("basis %s: family C: %d pairs of mechanisms share a detector (budget %d)"
            % (basis, len(pairs), int(self.cfg["budgets"]["C"][basis])))

        def stream():
            for idx in order:
                yield (int(pairs[idx, 0]), int(pairs[idx, 1]))

        try:
            end = self.run_stream(basis, "C", stream(), stats)
        finally:
            ev = self.stores[basis].count["C"]
            stats["fraction_of_pairs_evaluated"] = float(ev) / float(max(1, len(pairs)))
            stats["fraction_of_pairs_looked_at"] = float(ev + stats["duplicates_skipped"]) / float(max(1, len(pairs)))
        return end, stats

    def run(self):
        """Families in the plan's order.  Returns the reason of an early end, or None."""
        for fam in FAMILIES:
            for basis in self.bases:
                fs = self.fstate[fam][basis]
                if fs.get("done"):
                    log("family %s basis %s: already done (%s; %d evaluated)"
                        % (fam, basis, fs.get("end"), self.stores[basis].count[fam]))
                    continue
                log("family %s basis %s: start (budget %d; %d already evaluated)"
                    % (fam, basis, int(self.cfg["budgets"][fam][basis]), self.stores[basis].count[fam]))
                try:
                    if fam == "A":
                        end, stats = self.family_a(basis)
                    elif fam == "B":
                        end, stats = self.family_b(basis)
                    else:
                        end, stats = self.family_c(basis)
                except Stop as exc:
                    log("family %s basis %s: stopped: %s" % (fam, basis, exc.reason))
                    fs["end"] = "stopped: " + str(exc.reason)       # "done" stays False: a resume runs it again
                    return exc.reason
                fs.update({"done": True, "end": end, "stats": stats})
                log("family %s basis %s: %s; %d evaluated" % (fam, basis, end, self.stores[basis].count[fam]))
                self.save_checkpoint()
        return None


# ----------------------------------------------------------------------------
# reports
# ----------------------------------------------------------------------------

def _rows_dets(st, store, rows):
    return st.dets_obs([store.key(int(r)) for r in rows])


def _emulate(search, basis, rows, flags):
    """My 16-bit emulation (information; confirmation step 1 of the plan) on the given rows."""
    cfg = search.cfg
    st = search.states[basis]
    store = search.stores[basis]
    dets, obs = _rows_dets(st, store, rows)
    o = pipeline.run_network(search.net, dets, st.d, st.T, basis, mode=cfg["lp_mode"], bias_mode=cfg["lp_bias"],
                             batch=search.batch)
    decm = st.decmask.reshape(-1)
    b64 = unpack_bits(store.dec[rows], st.nvox)
    blp = unpack_bits(o["dec_packed"], st.nvox)
    decdiff = ((b64 != blp) & decm[None, :]).sum(axis=1)
    fin = np.zeros((len(rows), len(st.ps)), dtype=np.uint8)
    for j, p in enumerate(st.ps):
        fin[:, j] = o["pre_L"] ^ pipeline.pm_decode(st.matchers[p], o["residual"])
    ok = fin == obs.reshape(-1, 1)
    base_ok = flags["base_ok"][rows]
    return {"rows": rows, "decisions_differ": decdiff, "fin": fin, "hit_p": ~ok & base_ok,
            "residual_weight_or_pre_L_differs": (o["residual"].astype(np.int64).sum(axis=1) != store.res_w[rows])
            | (o["pre_L"] != store.pre_L[rows])}


def _details(search, basis, rows, flags, emu):
    st = search.states[basis]
    store = search.stores[basis]
    if len(rows) == 0:
        return []
    dets, obs = _rows_dets(st, store, rows)
    o = pipeline.run_network(search.net, dets, st.d, st.T, basis, mode="f64", batch=search.batch)
    emu_pos = dict((int(r), k) for k, r in enumerate(emu["rows"])) if emu else {}
    out = []
    inj = None
    try:
        inj = st.injector()
    except Exception as exc:
        log("basis %s: fault injector unavailable for the details: %r" % (basis, exc))
    for k, r in enumerate(rows):
        r = int(r)
        mem = store.key(r)
        bits = unpack_bits(store.dec[r:r + 1], st.nvox)[0]
        item = {"basis": basis, "record": r, "family": FAM_NAME[int(store.family[r])],
                "members": [{"index": int(m), "detectors": [scan_weight1._det_text(int(q), st.layout) for q in st.ref.dets[m]],
                             "flips_observable": bool(st.obsv[m]),
                             "probability": dict(("%g" % (p,), float(st.probs[p][m])) for p in st.ps),
                             "representative_circuit_fault": (inj.describe(st.ref, m) if inj is not None else "unavailable")}
                            for m in mem],
                "symptom": [scan_weight1._det_text(int(q), st.layout) for q in np.flatnonzero(dets[k])],
                "flips_observable": bool(obs[k]), "symptom_weight": int(store.sym_w[r]),
                "decisions_f64": scan_weight1._decision_text(bits, st.d, st.T, basis),
                "n_decisions_on": int(store.n_dec_on[r]), "n_decisions_off_symptom": int(store.n_off[r]),
                "pre_L_f64": int(store.pre_L[r]),
                "residual_f64": [scan_weight1._det_text(int(q), st.layout) for q in np.flatnonzero(o["residual"][k])],
                "residual_weight": int(store.res_w[r]), "score_s": int(store.score[r]), "margin_f64": float(store.margin[r]),
                "per_p": dict(("%g" % (p,), {"pymatching_alone_correct": bool(flags["base_ok"][r, j]),
                                             "pipeline_f64_correct": bool(flags["ok"][r, j]),
                                             "HIT": bool(flags["hit_p"][r, j]), "both_fail": bool(flags["both_p"][r, j])})
                              for j, p in enumerate(st.ps))}
        if r in emu_pos:
            e = emu_pos[r]
            item["emulation"] = {"mode": search.cfg["lp_mode"], "bias_mode": search.cfg["lp_bias"],
                                 "decisions_differ_from_f64": int(emu["decisions_differ"][e]),
                                 "per_p_pipeline_fails_where_pymatching_alone_succeeds": dict(
                                     ("%g" % (p,), bool(emu["hit_p"][e, j])) for j, p in enumerate(st.ps))}
        out.append(item)
    return out


def _nvidia_file(search, hits_rows):
    """The hits' syndromes for reference_dump.py --shots-file (hits repeated to a common row count)."""
    cfg = search.cfg
    bases = [b for b in search.bases if len(hits_rows[b])]
    if not bases:
        return None
    take = dict((b, np.asarray(hits_rows[b][:int(cfg["nvidia_max_hits"])], dtype=np.int64)) for b in bases)
    n_rows = max([int(cfg["nvidia_min_rows"])] + [len(take[b]) for b in bases])
    arrays = {"bases": np.array(bases)}
    meta = {"bases": bases, "n_rows": n_rows, "hits_per_basis": {}, "hits_sent_per_basis": {}, "rows": {},
            "truncated": {}, "note": "row r of a basis is distinct hit r mod k (k distinct hits, in the order of "
                                     "evaluation); the copies must give identical results"}
    for b in bases:
        st = search.states[b]
        store = search.stores[b]
        rows = take[b]
        dets, obs = _rows_dets(st, store, rows)
        idx = np.arange(n_rows) % len(rows)
        arrays["dets_" + b] = np.ascontiguousarray(dets[idx])
        arrays["obs_" + b] = np.ascontiguousarray(obs[idx].reshape(-1, 1))
        arrays["row_record_" + b] = rows[idx]
        meta["hits_per_basis"][b] = int(len(hits_rows[b]))
        meta["hits_sent_per_basis"][b] = int(len(rows))
        meta["truncated"][b] = bool(len(hits_rows[b]) > len(rows))
        meta["rows"][b] = [{"record": int(r), "members": list(store.key(int(r)))} for r in rows]
    path = os.path.join(search.out, "%s_hits_for_nvidia.npz" % (search.tag,))
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)
    meta["file"] = os.path.basename(path)
    meta["file_sha256"] = sha256_file(path)
    write_json(os.path.join(search.out, "%s_hits_for_nvidia.json" % (search.tag,)), meta)
    return dict((k, meta[k]) for k in ("file", "file_sha256", "bases", "n_rows", "hits_per_basis",
                                       "hits_sent_per_basis", "truncated"))


def report(search, summary, stop_reason, quick=False):
    """Fills the summary, writes every output file.  Returns True when a verification failed."""
    cfg = search.cfg
    failed = False
    margin = float(cfg["margin"])
    hits_rows = {}
    cut = {"quick": bool(quick)}

    def slow_parts_allowed(basis, part):
        """False once a stop was asked, before or during the report (SIGTERM): the slow parts
        (emulation, fault injection, details) are then skipped; the quick ones still run."""
        if not cut["quick"] and _STOP["signal"] is not None:
            cut["quick"] = True
            summary["report_shortened_by_signal"] = ("signal %s during the report: the slow parts were skipped from "
                                                     "basis %s, %s, on" % (_STOP["signal"], basis, part))
            log(summary["report_shortened_by_signal"])
        return not cut["quick"]

    flagged_csv = os.path.join(search.out, "%s_flagged.csv" % (search.tag,))
    details_all = []
    with open(flagged_csv, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        head = ["basis", "record", "family", "members", "symptom_weight", "residual_weight", "n_decisions_on",
                "n_decisions_off_symptom", "score_s", "margin_f64", "obs", "hit", "both_fail", "inside_margin"]
        ps0 = search.states[search.bases[0]].ps
        for p in ps0:
            head += ["pm_alone_ok_p%g" % (p,), "pipeline_f64_ok_p%g" % (p,), "emulated_pipeline_ok_p%g" % (p,)]
        w.writerow(head)
        for basis in search.bases:
            st = search.states[basis]
            store = search.stores[basis]
            n = store.n
            fl = classify(store.obs[:n], store.base[:n], store.fin[:n])
            inside = store.margin[:n] <= margin
            hit_rows = np.flatnonzero(fl["hit"])
            hits_rows[basis] = hit_rows.tolist()
            b = summary["bases"].setdefault(basis, {})
            b.update({"num_mechanisms": st.n_mech, "num_detectors": st.ndet, "circuit_sha256": st.circuit_sha256,
                      "evaluated": int(n), "hits_any_p": int(fl["hit"].sum()), "both_fail_any_p": int(fl["both"].sum()),
                      "inside_margin": int(inside.sum()),
                      "per_family": {}, "per_p": {}})
            for f in FAMILIES:
                m = store.family[:n] == FAM_CODE[f]
                b["per_family"][f] = {"evaluated": int(m.sum()), "hits": int((fl["hit"] & m).sum()),
                                      "both_fail": int((fl["both"] & m).sum()), "inside_margin": int((inside & m).sum()),
                                      "by_size": dict((str(k), int(((store.members[:n] >= 0).sum(axis=1) == k)[m].sum()))
                                                      for k in range(MIN_SIZE, MAX_SIZE + 1))}
            for j, p in enumerate(st.ps):
                b["per_p"]["%g" % (p,)] = {
                    "pymatching_alone_failures": int((~fl["base_ok"][:, j]).sum()),
                    "pipeline_failures_f64": int((~fl["ok"][:, j]).sum()),
                    "HITS_f64 (pipeline fails, PyMatching alone succeeds)": int(fl["hit_p"][:, j].sum()),
                    "both_fail_f64": int(fl["both_p"][:, j].sum())}
            if n:
                b["score_s"] = {"max": int(store.score[:n].max()), "min": int(store.score[:n].min()),
                                "mean": float(store.score[:n].mean())}
                b["smallest_margin_f64"] = float(store.margin[:n].min())
                b["residual_weight_max"] = int(store.res_w[:n].max())
            # emulation (information).  An error here is recorded and logged; it does not stop the writing of
            # <tag>_hits.json and <tag>_hits_for_nvidia.npz, does not set failed and does not change the exit
            # code (round 4, R1-r3-04)
            emu = None
            if cfg["lp_mode"] and n and slow_parts_allowed(basis, "emulation"):
                try:
                    order = np.concatenate([hit_rows, np.flatnonzero(fl["both"] & ~fl["hit"]),
                                            np.flatnonzero(inside & ~fl["hit"] & ~fl["both"])])
                    order = np.array(list(dict.fromkeys(int(r) for r in order)), dtype=np.int64)
                    if len(order) > int(cfg["lp_max"]):
                        b["emulation_truncated_from"] = int(len(order))
                        order = order[:int(cfg["lp_max"])]
                    if len(order):
                        t0 = time.time()
                        emu = _emulate(search, basis, order, fl)
                        b["emulation"] = {"mode": cfg["lp_mode"], "bias_mode": cfg["lp_bias"], "source": cfg["lp_source"],
                                          "candidates": int(len(order)), "seconds": time.time() - t0,
                                          "decisions_differ_from_f64": int((emu["decisions_differ"] > 0).sum()),
                                          "residual_weight_or_pre_L_differs_from_f64": int(
                                              emu["residual_weight_or_pre_L_differs"].sum()),
                                          "per_p": dict(("%g" % (p,), {
                                              "emulated_pipeline_fails_where_pymatching_alone_succeeds": int(
                                                  emu["hit_p"][:, j].sum()),
                                              "of_which_not_a_hit_in_double_precision": int(
                                                  (emu["hit_p"][:, j] & ~fl["hit_p"][order, j]).sum())})
                                              for j, p in enumerate(st.ps))}
                except Exception as exc:
                    emu = None
                    b.pop("emulation", None)
                    b["emulation_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:2000])
                    log("basis %s: THE 16-BIT EMULATION FAILED (information only: the hits, the file for NVIDIA's "
                        "module and the exit code are not affected): %s" % (basis, b["emulation_error"]))
            # two independent paths to the detection events (fault injection), on a sample and every hit
            if n and int(cfg["two_path_sample"]) > 0 and slow_parts_allowed(basis, "two-path check"):
                rng = np.random.default_rng(TWO_PATH_SEED + (0 if basis == "X" else 1))
                k = min(int(cfg["two_path_sample"]), n)
                sample = sorted(set(int(r) for r in rng.choice(n, size=k, replace=False))
                                | set(int(r) for r in hit_rows[:TWO_PATH_MAX_HITS]))
                t0 = time.time()
                try:
                    checked = circuit.verify_two_paths(st.circuits[st.ref_p], st.ref,
                                                       [list(store.key(r)) for r in sample], injector=st.injector())
                    b["two_path_check"] = {"passed": True, "checked": int(checked), "seconds": time.time() - t0,
                                           "sample": "%d drawn with numpy default_rng(%d) + every hit (at most %d)"
                                                     % (k, TWO_PATH_SEED + (0 if basis == "X" else 1), TWO_PATH_MAX_HITS)}
                except Exception as exc:
                    failed = True
                    b["two_path_check"] = {"passed": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:2000])}
                    log("basis %s: TWO-PATH CHECK FAILED: %s" % (basis, b["two_path_check"]["error"]))
            emu_pos = dict((int(r), e) for e, r in enumerate(emu["rows"])) if emu else {}
            rows_csv = np.flatnonzero(fl["hit"] | fl["both"] | inside)
            for r in rows_csv:
                r = int(r)
                row = [basis, r, FAM_NAME[int(store.family[r])], " ".join(str(m) for m in store.key(r)),
                       int(store.sym_w[r]), int(store.res_w[r]), int(store.n_dec_on[r]), int(store.n_off[r]),
                       int(store.score[r]), "%.9g" % (float(store.margin[r]),), int(store.obs[r]),
                       int(fl["hit"][r]), int(fl["both"][r]), int(inside[r])]
                e = emu_pos.get(r)
                for j in range(len(st.ps)):
                    row += [int(fl["base_ok"][r, j]), int(fl["ok"][r, j]),
                            ("" if e is None else int(emu["fin"][e, j] == store.obs[r]))]
                w.writerow(row)
            if slow_parts_allowed(basis, "details"):
                try:
                    details_all += _details(search, basis, hit_rows[:DETAILS_PER_BASIS], fl, emu)
                except Exception as exc:
                    b["details_error"] = "%s: %s" % (type(exc).__name__, exc)
    summary["hits_total"] = int(sum(len(v) for v in hits_rows.values()))
    write_json(os.path.join(search.out, "%s_hits.json" % (search.tag,)),
               {"hits_total": summary["hits_total"], "hits_per_basis": dict((b, len(v)) for b, v in hits_rows.items()),
                "details_of_the_first_%d_per_basis" % (DETAILS_PER_BASIS,): details_all,
                "records_of_every_hit": hits_rows})
    summary["files"] = {"flagged_csv": os.path.basename(flagged_csv), "hits_json": "%s_hits.json" % (search.tag,),
                        "checkpoint": os.path.basename(search.ckpt_path),
                        "ledger": "%s_rule3_ledger.json" % (search.tag,)}
    summary["nvidia_shots"] = None
    if summary["hits_total"]:
        try:
            summary["nvidia_shots"] = _nvidia_file(search, hits_rows)
        except Exception as exc:
            failed = True
            summary["nvidia_shots_error"] = "%s: %s" % (type(exc).__name__, exc)
    return failed


def write_text_summary(path, s):
    L = []
    L.append("SEARCH WITH 2 TO 4 FAULTS (PLAN_SESION_2.md) -- %s" % (s.get("tag"),))
    L.append("finished: %s   stop reason: %s   cap of rule 3 reached: %s" % (s.get("finished"), s.get("stop_reason"),
                                                                             s.get("cap_reached")))
    L.append("numbers as PLAN_SESION_2.md fixes them: %s%s" % (s.get("numbers_as_planned"),
                                                              ("" if s.get("numbers_as_planned") else "  (differs in: %s)"
                                                               % (", ".join(s.get("differences_from_plan") or []),))))
    L.append("readings and precisions: %s" % (s.get("readings_and_precisions"),))
    L.append("weights SHA-256: %s" % (s.get("weights_sha256"),))
    L.append("margin of rule 1b: %s (%s); emulation %s/%s (%s)" % (s.get("margin"), s.get("margin_source"),
                                                                  s.get("lp_mode"), s.get("lp_bias"), s.get("lp_source")))
    led = s.get("ledger") or {}
    L.append("evaluated and stored: %s; evaluations started (ledger): %s; cap %s minus prior evaluations %s"
             % (s.get("evaluated_total"), led.get("evaluations_started"), led.get("cap"), led.get("prior_evaluations")))
    zs = s.get("zero_syndrome")
    if isinstance(zs, dict):
        for b, z in sorted(zs.items()):
            L.append("stop rule 2, basis %s: decisions equal to 1 on the zero syndrome: %s"
                     % (b, ((z or {}).get("f64") or {}).get("n_decisions_on")))
    else:
        L.append("stop rule 2: %s" % (zs,))
    for f in FAMILIES:
        for b, fs in sorted(((s.get("families") or {}).get(f) or {}).items()):
            L.append("family %s basis %s: %s of budget %s evaluated (%s); unused %s"
                     % (f, b, fs.get("evaluated"), fs.get("budget"), fs.get("end"), fs.get("unused")))
    for b, fc in sorted(((s.get("families") or {}).get("C") or {}).items()):
        cst = fc.get("stats") or {}
        L.append("family C basis %s: %s pairs of mechanisms share a detector; fraction evaluated %s, looked at %s"
                 % (b, cst.get("pairs_sharing_a_detector"), cst.get("fraction_of_pairs_evaluated"),
                    cst.get("fraction_of_pairs_looked_at")))
    for b, pf in sorted((s.get("path_finder") or {}).items()):
        L.append("family A basis %s: W_min %s (%s edges); path 1 is the exact path: %s; %s runs; %s distinct "
                 "minimum-weight paths; kept %s; dropped %s (no mechanism) and %s (repeated edge)"
                 % (b, pf.get("w_min"), pf.get("exact_path_edges"), pf.get("path_1_is_the_exact_path"), pf.get("runs"),
                    pf.get("distinct_min_paths"), pf.get("kept_paths"), pf.get("paths_dropped_no_mechanism"),
                    pf.get("paths_dropped_repeated_edge")))
    for b, r in sorted((s.get("bases") or {}).items()):
        L.append("basis %s: %s evaluated; HITS %s; both fail %s; inside the margin %s; largest s %s"
                 % (b, r.get("evaluated"), r.get("hits_any_p"), r.get("both_fail_any_p"), r.get("inside_margin"),
                    (r.get("score_s") or {}).get("max")))
        for pk, e in sorted((r.get("per_p") or {}).items()):
            L.append("    p=%s: PyMatching alone fails %s | pipeline fails %s | HITS %s | both fail %s"
                     % (pk, e.get("pymatching_alone_failures"), e.get("pipeline_failures_f64"),
                        e.get("HITS_f64 (pipeline fails, PyMatching alone succeeds)"), e.get("both_fail_f64")))
        if r.get("emulation"):
            em = r["emulation"]
            L.append("    emulation %s/%s on %s candidates: decisions differ on %s; emulated pipeline fails where "
                     "PyMatching alone succeeds: %s"
                     % (em.get("mode"), em.get("bias_mode"), em.get("candidates"), em.get("decisions_differ_from_f64"),
                        ", ".join("p=%s: %s (not a hit in f64: %s)"
                                  % (pk, v.get("emulated_pipeline_fails_where_pymatching_alone_succeeds"),
                                     v.get("of_which_not_a_hit_in_double_precision"))
                                  for pk, v in sorted((em.get("per_p") or {}).items()))))
        if r.get("emulation_error"):
            L.append("    emulation FAILED (information only; hits and exit code not affected): %s" % (r["emulation_error"],))
        if r.get("two_path_check"):
            L.append("    two-path check: %s" % (json.dumps(r["two_path_check"], sort_keys=True),))
    L.append("HITS IN ALL: %s%s" % (("not counted (nothing was searched, or the program stopped before counting)"
                                    if s.get("hits_total") is None else s.get("hits_total")),
                                   "  (each is only a candidate for a case: rule 4 asks for the confirmation)"
                                   if s.get("hits_total") else ""))
    if s.get("report_shortened_by_signal"):
        L.append("report: %s" % (s["report_shortened_by_signal"],))
    if s.get("nvidia_shots"):
        L.append("file for NVIDIA's module: %s" % (json.dumps(s["nvidia_shots"], sort_keys=True),))
    if s.get("error"):
        L.append("ERROR: %s" % (s["error"],))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return L


def run_search(net, cfg):
    """The whole program on an already loaded network.  Returns (exit code, summary dict)."""
    t_begin = time.time()
    total_budget = validate_config(cfg)
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    tag = cfg["tag"]
    d, T = int(cfg["d"]), int(cfg["T"])
    bases = list(cfg["bases"])
    code_fp = code_fingerprint(extra=("scan_weight1.py", "search_multi.py"))
    summary_path = os.path.join(out, "%s_summary.json" % (tag,))
    diffs = differences_from_plan(cfg)
    summary = {
        "tag": tag, "plan": "PLAN_SESION_2.md", "numbers_as_planned": not diffs, "differences_from_plan": diffs,
        "readings_and_precisions": READINGS_AND_PRECISIONS,
        "configuration": dict((k, cfg[k]) for k in _PLAN_KEYS), "prior_evaluations": int(cfg["prior_evaluations"]),
        "budget_total": int(total_budget), "seeds": dict((f, dict((b, seed_of(cfg, f, b)) for b in bases)) for f in FAMILIES),
        "weights_sha256": str(net.sha256), "weights_metadata": dict(getattr(net, "metadata", {}) or {}),
        "d": d, "T": T, "ps": [float(p) for p in cfg["ps"]], "bases": bases,
        "margin": float(cfg["margin"]), "margin_source": cfg["margin_source"], "lp_mode": cfg["lp_mode"],
        "lp_bias": cfg["lp_bias"], "lp_source": cfg["lp_source"], "code_fingerprint": code_fp,
        "versions": package_versions(), "argv": list(sys.argv), "started_utc": _now(), "rule2_violated": False,
        "zero_syndrome": {}, "finished": False, "stop_reason": None, "cap_reached": False, "bases": {},
        "families": {}, "path_finder": {}, "hits_total": None, "extra": cfg.get("extra") or {},
    }
    write_json(summary_path, summary)
    text_path = os.path.join(out, "%s_SUMMARY.txt" % (tag,))

    # ---- stop rule 2, first of all --------------------------------------------------------------
    if cfg["check_rule2"]:
        for basis in bases:
            zres = scan_weight1.zero_syndrome_check(net, d, T, basis, cfg["lp_mode"], cfg["lp_bias"])
            summary["zero_syndrome"][basis] = zres
            if zres["f64"]["n_decisions_on"] > 0:
                summary["rule2_violated"] = True
        if summary["rule2_violated"]:
            summary["stop_reason"] = "STOP RULE 2: the zero syndrome produces a correction (nothing was searched)"
            summary["finished_utc"] = _now()
            write_json(summary_path, summary)
            write_text_summary(text_path, summary)
            log("STOP RULE 2: the zero syndrome produces a correction; nothing is searched")
            return EXIT_RULE2, summary
    else:
        summary["zero_syndrome"] = "NOT CHECKED (self-check configuration; the command line always checks it)"

    # ---- circuits, mechanisms, matchers; consistency with session 1 ------------------------------
    t0 = time.time()
    states = dict((b, BasisState(cfg, b)) for b in bases)
    for b in bases:
        log("basis %s: %d detectors, %d mechanisms (undecomposed model at p=%g); circuits %s"
            % (b, states[b].ndet, states[b].n_mech, states[b].ref_p, json.dumps(states[b].circuit_sha256, sort_keys=True)))
    s1 = cfg.get("session1")
    if s1:
        problems = []
        for b in bases:
            ref = s1.get(b) or {}
            if ref.get("num_mechanisms") is not None and int(ref["num_mechanisms"]) != states[b].n_mech:
                problems.append("basis %s: %d mechanisms, session 1 had %s" % (b, states[b].n_mech, ref["num_mechanisms"]))
            for pk, h in sorted((ref.get("circuit_sha256") or {}).items()):
                if pk in states[b].circuit_sha256 and states[b].circuit_sha256[pk] != h:
                    problems.append("basis %s p=%s: circuit SHA-256 %s, session 1 had %s"
                                    % (b, pk, states[b].circuit_sha256[pk], h))
        summary["session1_consistency"] = {"checked": True, "problems": problems}
        if problems:
            summary["error"] = "the circuits or mechanisms differ from session 1: " + "; ".join(problems)
            summary["finished_utc"] = _now()
            write_json(summary_path, summary)
            write_text_summary(text_path, summary)
            log("ERROR: " + summary["error"])
            return EXIT_ERROR, summary
    search = Search(net, cfg, states, code_fp)
    search.t_start = t_begin                  # the time limit counts from the start of this program
    search.make_fingerprint()
    summary["checkpoint_fingerprint"] = search.fingerprint
    summary["setup_seconds"] = time.time() - t0
    try:
        search.ledger = Ledger(os.path.join(out, "%s_rule3_ledger.json" % (tag,)), net.sha256, int(cfg["cap"]),
                               int(cfg["prior_evaluations"]))
        search.load_checkpoint()
        stored = int(sum(search.stores[b].n for b in bases))
        if search.ledger.started < stored:
            raise RuntimeError("the ledger of rule 3 (%s) counts %d evaluations started, fewer than the %d candidates "
                               "stored in the checkpoint: the ledger was lost or replaced; nothing is evaluated"
                               % (search.ledger.path, search.ledger.started, stored))
    except RuntimeError as exc:
        summary["error"] = str(exc)
        summary["finished_utc"] = _now()
        write_json(summary_path, summary)
        write_text_summary(text_path, summary)
        log("REFUSED: %s" % (exc,))
        return EXIT_USAGE, summary
    log("search: batch %d; ledger: %d started, %d allowed; checkpoint every %g min; time limit %s"
        % (search.batch, search.ledger.started, search.ledger.allowance(), float(cfg["checkpoint_min"]),
           ("%g min" % (float(cfg["time_limit_min"]),)) if float(cfg["time_limit_min"]) > 0 else "none"))

    # ---- the families ---------------------------------------------------------------------------
    stop_reason = search.run()
    search.save_checkpoint()
    # the cap is reached also when the last batch took the ledger exactly to it and no further batch
    # asked for more (then no Stop was raised)
    cap_reached = (stop_reason == "cap of rule 3") or search.ledger.allowance() <= 0
    finished = stop_reason is None or cap_reached
    quick = stop_reason is not None and stop_reason.startswith("signal")
    summary.update({"finished": bool(finished), "stop_reason": stop_reason, "cap_reached": bool(cap_reached)})
    for f in FAMILIES:
        summary["families"][f] = {}
        for b in bases:
            fs = search.fstate[f][b]
            bud = int(cfg["budgets"][f][b])
            ev = search.stores[b].count[f]
            summary["families"][f][b] = {"budget": bud, "evaluated": int(ev), "unused": int(bud - ev),
                                         "done": bool(fs.get("done")), "end": fs.get("end"), "stats": fs.get("stats"),
                                         "seed": seed_of(cfg, f, b)}
    for b in bases:
        pf = search.paths.get(b)
        if pf is None:
            p_path = os.path.join(out, "%s_%s_paths.json" % (tag, b))
            if os.path.isfile(p_path):
                try:
                    pf = read_json(p_path)
                except Exception:
                    pf = None
        if pf:
            summary["path_finder"][b] = dict((k, v) for k, v in pf.items()
                                             if k not in ("edge_paths", "kept_mechanism_paths", "fingerprint"))
    summary["evaluated_total"] = int(sum(search.stores[b].n for b in bases))
    summary["evaluated_in_this_run"] = int(search.evaluated_this_call)
    summary["seconds_per_candidate_this_run"] = search.seconds_evaluating / max(1, search.evaluated_this_call)
    summary["ledger"] = dict(search.ledger.d)
    summary["ledger"]["allowance_left"] = search.ledger.allowance()
    # the hits are counted BEFORE the slow parts of the report and written to disk, so that a stop
    # during the report cannot leave "0 hits" in the summary (report() counts them again, the same way)
    counted = {}
    for b in bases:
        sb = search.stores[b]
        counted[b] = int(classify(sb.obs[:sb.n], sb.base[:sb.n], sb.fin[:sb.n])["hit"].sum())
    summary["hits_per_basis_counted_before_the_report"] = counted
    summary["hits_total"] = int(sum(counted.values()))
    summary["report_done"] = False
    write_json(summary_path, summary)
    try:
        failed = report(search, summary, stop_reason, quick=quick)
        summary["report_done"] = True
    except Exception as exc:
        failed = True
        summary["error"] = "the report failed: %s: %s" % (type(exc).__name__, exc)
        log("ERROR: " + summary["error"])
    if failed and not summary.get("error"):
        summary["error"] = "a verification of the report failed (see two_path_check / nvidia_shots_error)"
    summary["finished_utc"] = _now()
    summary["seconds"] = time.time() - search.t_start
    write_json(summary_path, summary)
    for line in write_text_summary(text_path, summary):
        print(line)
    sys.stdout.flush()
    if failed:
        return EXIT_ERROR, summary
    if summary["hits_total"] > 0:
        return EXIT_HITS, summary
    return (EXIT_OK if finished else EXIT_NOT_FINISHED), summary


# ----------------------------------------------------------------------------
# command line: always the plan's values
# ----------------------------------------------------------------------------

def _session1_from_scan_summary(path):
    s = read_json(path)
    out = {}
    for b, r in (s.get("bases") or {}).items():
        out[b] = {"num_mechanisms": r.get("num_mechanisms"), "circuit_sha256": r.get("circuit_sha256") or {}}
    return out


def _on_sigterm(signum, _frame):
    _STOP["signal"] = int(signum)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bounded search with 2 to 4 faults (PLAN_SESION_2.md), Fast model, d = 9.")
    ap.add_argument("--weights", required=True, help="the Fast .safetensors file")
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="prefix of the output files (default fast_d9_T9_multi)")
    ap.add_argument("--compare-summary", default=None,
                    help="session 1's compare_summary.json of the Fast model: its RULE 1 must be PASS; the margin of "
                         "rule 1b and the rounding model of the emulation are read from it")
    ap.add_argument("--margin", type=float, default=None,
                    help="margin of rule 1b when no comparison summary gives it (else the plan's 0.01438)")
    ap.add_argument("--lp-mode", default=None, choices=("fp16", "bf16", "f32", "none"),
                    help="emulation when no comparison summary gives it (else fp16)")
    ap.add_argument("--lp-bias", default=None, choices=model.BIAS_MODES,
                    help="rounding model of the emulation when no comparison summary gives it (else separate)")
    ap.add_argument("--session1-scan-summary", default=None,
                    help="session 1's fast_d9_T9_summary.json: the circuits and mechanism counts must be the same")
    ap.add_argument("--batch", type=int, default=0, help="candidates per forward call (0 = automatic)")
    ap.add_argument("--checkpoint-min", type=float, default=3.0)
    ap.add_argument("--time-limit-min", type=float, default=0.0,
                    help="stop cleanly (checkpoint, summary) after this many minutes (0 = no limit)")
    ap.add_argument("--prior-evaluations", type=int, required=True,
                    help="candidates of this model already counted toward rule 3 before this search (no default; "
                         "PLAN_SESION_2.md section 5, D1, fixes 24152: session 1's 23,797 single faults at d = 9 and "
                         "the 355 of its d = 3 code exercise; another value makes the summary say numbers_as_planned "
                         "false)")
    ap.add_argument("--restart", action="store_true",
                    help="move an existing checkpoint aside and start again (the ledger of rule 3 is NOT reset)")
    ap.add_argument("--debug-stop-after", type=int, default=None, help="debug: stop after N evaluations in this run")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.weights):
        print("ERROR: weights file not found: %s" % (args.weights,))
        return EXIT_USAGE
    net = model.load_net(args.weights, require_release_shape=True, expect_sha256=args.expect_sha256)
    key = {"1": "fast", "4": "accurate"}.get(str(net.metadata.get("model_id", "")).strip(), "model")
    if key != "fast":
        print("ERROR: PLAN_SESION_2.md searches the Fast model only; this file has model_id %r"
              % (net.metadata.get("model_id"),))
        return EXIT_USAGE
    tag = args.tag if args.tag else "fast_d%d_T%d_multi" % (PLAN_D, PLAN_T)

    margin = margin_source = lp_mode = lp_bias = lp_source = None
    rule1 = None
    if args.compare_summary:
        try:
            cs = read_json(args.compare_summary)
        except Exception as exc:
            print("ERROR: cannot read %s: %r" % (args.compare_summary, exc))
            return EXIT_USAGE
        rule1 = cs.get("rule1")
        if rule1 != "PASS":
            print("ERROR: %s says RULE 1: %r for this comparison.  The rules search a model only when that model has "
                  "parts 1a and 1b passed; nothing is searched" % (args.compare_summary, rule1))
            return EXIT_USAGE
        m = (cs.get("margins") or {}).get("fast_d%d_T%d" % (PLAN_D, PLAN_T))
        if m is not None:
            margin, margin_source = float(m), "stop rule 1b margin from %s" % (args.compare_summary,)
        em = (cs.get("emulation") or {}).get("fast") or {}
        if em.get("mode") in ("fp16", "bf16") and em.get("bias_mode") in model.BIAS_MODES:
            lp_mode, lp_bias, lp_source = em["mode"], em["bias_mode"], "from %s" % (args.compare_summary,)
    if margin is None:
        if args.margin is not None:
            margin, margin_source = float(args.margin), "command line"
        else:
            margin, margin_source = PLAN_MARGIN_FAST_D9, "PLAN_SESION_2.md section 0"
    if lp_mode is None:
        if args.lp_mode is not None or args.lp_bias is not None:
            lp_mode = args.lp_mode or DEFAULT_LP_MODE
            lp_bias = args.lp_bias or DEFAULT_LP_BIAS
            lp_source = "command line"
        else:
            lp_mode, lp_bias, lp_source = DEFAULT_LP_MODE, DEFAULT_LP_BIAS, "default (session 1's choice for Fast)"
    if lp_mode == "none":
        lp_mode = None
    session1 = None
    if args.session1_scan_summary:
        try:
            session1 = _session1_from_scan_summary(args.session1_scan_summary)
        except Exception as exc:
            print("ERROR: cannot read %s: %r" % (args.session1_scan_summary, exc))
            return EXIT_USAGE
    extra = {"weights_file": os.path.abspath(args.weights), "compare_summary": args.compare_summary,
             "compare_summary_rule1": rule1, "session1_scan_summary": args.session1_scan_summary}
    for label, path in (("compare_summary_sha256", args.compare_summary),
                        ("session1_scan_summary_sha256", args.session1_scan_summary)):
        if path:
            extra[label] = sha256_file(path)
    cfg = make_config(out=args.out, tag=tag, margin=margin, margin_source=margin_source, lp_mode=lp_mode,
                      lp_bias=lp_bias, lp_source=lp_source, batch=args.batch, checkpoint_min=args.checkpoint_min,
                      time_limit_min=args.time_limit_min, restart=args.restart, stop_after=args.debug_stop_after,
                      prior_evaluations=args.prior_evaluations, session1=session1, extra=extra)
    try:
        validate_config(cfg)
    except ValueError as exc:
        print("ERROR: %s" % (exc,))
        return EXIT_USAGE
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception as exc:
        log("WARNING: no SIGTERM handler: %r" % (exc,))
    log("search %s: %s (sha256 %s); margin %.9g (%s); emulation %s/%s (%s); prior evaluations %d"
        % (tag, args.weights, net.sha256, margin, margin_source, lp_mode, lp_bias, lp_source, args.prior_evaluations))
    code, summary = run_search(net, cfg)
    print("RESULT: exit code %d; hits %s; finished %s; stop reason %s"
          % (code, summary.get("hits_total"), summary.get("finished"), summary.get("stop_reason")))
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
