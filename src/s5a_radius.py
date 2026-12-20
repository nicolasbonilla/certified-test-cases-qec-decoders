#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5a_radius.py -- A2 and A3 of PLAN_SESION_5.md (section 1): the matcher's guarantee W < W_min / 2, completed, and
the recorded failures of PyMatching alone.  No network is evaluated anywhere in this file.

Importing this module has NO side effect and needs the standard library only; the heavy modules (numpy, stim,
pymatching through circuit.py, exact_matching.py and pipeline.py) are imported inside the functions that need them.

FOR PART B (its R4.4 step): ONE function,
    res = s5a_radius.w_min_and_verdict(oracle, events, right_class, carrier=mask_or_None)
with oracle an exact_matching.MatchingOracle at one p, events the detectors of the raw syndrome, right_class the true
observable flip of the fault set, and carrier = s5a_radius.carrier_mask(circuit.detector_layout(d, T, basis), basis)
when cross_type_components(...) is 0 (None = whole graph).  It computes W_min(p) of the oracle's graph once (kept on
the oracle) and returns the class weights, their ratios to W_min and the three-way verdict for the right class.

W_MIN(p): "the exact smallest weight of a logical path of the matching graph (Dijkstra in the graph doubled by
observable parity, as exact_matching.py)".  The graph is exact_matching.MatchingGraph's (its doubled adjacency: node
2k + a = detector k in layer a, node 2n + a = the boundary in layer a, an edge that flips observable 0 changes the
layer).  Two numbers are computed with exact Dijkstra (float64 sums, as exact_matching.py's):
  boundary path   the lightest path from the boundary in layer 0 to the boundary in layer 1 (what sessions 2 and 4
                  stored as w_min at p = 0.006; compared with the stored values by A2);
  closed walk     the lightest closed walk of odd observable parity through ANY node, the boundary being one node:
                  the minimum over the edges e = (a, b) that flip the observable of w(e) + dist(b -> a, same layer).
                  Every such walk contains an edge that flips the observable, and a boundary-to-boundary logical path
                  is a closed walk through the boundary node, so this number is <= the first and is the smallest
                  weight of any logical operator of the graph (a loop that avoids the boundary included).
W_min is the second (they are equal whenever no loop that avoids the boundary is lighter; the result says which).
How the second is obtained without one search per edge: if the detectors can be given two colours such that an edge
between two detectors flips the observable exactly when its ends have different colours (one pass over the edges),
then EVERY closed walk that avoids the boundary has even parity (each visit of a detector counts its colour twice),
an odd closed walk must pass through the boundary, and its odd boundary-to-boundary piece weighs at least the
boundary path: W_min is the boundary path, proved.  Only if no such colouring exists (an odd loop inside the graph)
is the minimum over the observable-flipping edges searched, one Dijkstra per edge end.
The lemma that gives the guarantee needs exactly this number: two matchings of one syndrome in different classes
differ by closed walks whose parities add up to 1, so W(s, right) + W(s, wrong) >= W_min; hence W(s, right) < W_min/2
forces W(s, wrong) > W(s, right).  A2 checks the inequality on every set (a violation is a defect of this module).

THE COMPONENT THAT CARRIES THE OBSERVABLE.  In a memory experiment of basis B only the detectors of B-type checks
can carry the observable.  If circuit.dem_statistics gives 0 components joining X-type and Z-type detectors, the
matcher's graph is two graphs that share only the boundary, and the class weights of the raw syndrome restricted to
the B-type detectors are those of the part that decides the logical class (the other part adds the same weight to
both classes; checked: 'additivity').  Otherwise only whole-graph weights are reported (plan, A2).  The restriction
also needs that no edge of the matcher joins the two check types and that no edge of the other type flips the
observable; all three conditions are decided FOR EACH GRAPH (each d, basis and p; CodeState.at, 'restricted'), and
where one fails only whole-graph weights are reported for that graph (plan section 1, "Precisions of part A").

DEFECTS THAT STOP PART A (RadiusDefect; exit 13; exactly those of the plan's "Precisions of part A" for A2 and A3):
  a stored W_min that the recomputation does not reproduce (the graph and the two numbers are printed);
  a stored syndrome that the recomputation does not reproduce (the set, its members and the two lists of events);
  a pair of class weights whose sum is below W_min: the lemma violated (the set, p, the two weights and W_min).
An oracle that refuses its graph (exact_matching's own check of the matcher's edges) is NOT one of them: that graph
is "not done" (OracleRefused; counted, the step ends incomplete) and the others go on.

THE VERDICT (plan, A2; for the right class): with half = W_min / 2 and delta = exact_matching's delta(W, half)
(PyMatching's discretisation bound; the plan's fallback 1e-6 x the larger weight when that bound is not derived),
    "below"  if W < half - delta;   "above"  if W > half + delta;   otherwise "equal within delta".
"""
from __future__ import annotations

import heapq
import math
import os
import time

PS = (0.006, 0.003)
DISTANCES = (9, 11, 13)
BASES = ("X", "Z")
MAX_EVENTS = 24                          # as session 4's R4.4; the sets of part A have at most 13 events
FALLBACK_DELTA_REL = 1e-6                # exact_matching.FALLBACK_DELTA_REL (PLAN_SESION_3.md section 1)
STORED_W_MIN_REL_TOL = 1e-9              # sessions 2 and 4 stored math.fsum of the path's edges
ADDITIVITY_REL_TOL = 1e-9
VERDICTS = ("below", "equal within delta", "above")
INF = float("inf")
A23_DIR = "a23"
GRID_MIN_LEFT_S = 45.0                   # a grid value of A3 is started only with this much of the step left
GRID_D = 9                               # plan, A3: "for the d = 9 sets also at the 61 grid values of session 3"
# detectors and mechanisms of the models of sessions 1-4 (paper, Sec. II.A; information: a difference is flagged)
MODEL_SIZES = {9: (720, {"X": 11899, "Z": 11898}), 11: (1320, {"X": 23214, "Z": 23213}),
               13: (2184, {"X": 40073, "Z": 40072})}


class RadiusDefect(Exception):
    """A check of A2 / A3 failed: a stored syndrome is not reproduced from its members, the lemma W(right) + W(wrong)
    >= W_min is violated, or the smallest boundary path differs from the stored one.  The session stops."""


class OracleRefused(Exception):
    """exact_matching refused the graph of one (d, basis, p): A2 / A3 are 'not done' for that graph (not a defect)."""


def pk(p):
    return "%g" % (float(p),)


# ----------------------------------------------------------------------------
# W_min of a matching graph
# ----------------------------------------------------------------------------

def _dijkstra(adj, source, cutoff=INF, with_prev=False):
    """Exact Dijkstra in a doubled graph from one node; EVERY node is an ordinary node (a path may pass through the
    boundary nodes).  Nodes at distance >= cutoff are not expanded.  Returns dist (list) or (dist, prev)."""
    n = len(adj)
    dist = [INF] * n
    prev = [-1] * n if with_prev else None
    done = bytearray(n)
    dist[source] = 0.0
    heap = [(0.0, source)]
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        dx, x = pop(heap)
        if done[x]:
            continue
        done[x] = 1
        if dx >= cutoff:
            break
        for y, w in adj[x]:
            if done[y]:
                continue
            t = dx + w
            if t < dist[y]:
                dist[y] = t
                if with_prev:
                    prev[y] = x
                push(heap, (t, y))
    return (dist, prev) if with_prev else dist


def interior_colouring(graph):
    """(True, None) when the detectors can be 2-coloured so that every edge between two detectors flips the observable
    exactly when its ends differ in colour: then every closed walk that avoids the boundary has even parity.
    (False, [u, v]) with an edge that closes an odd loop otherwise.  Boundary edges play no part."""
    nd = int(graph.num_detectors)
    inner = [[] for _ in range(nd)]
    for e in range(graph.n_edges):
        u, v = int(graph.u[e]), int(graph.v[e])
        if v >= 0:
            f = int(graph.par[e]) & 1
            inner[u].append((v, f))
            inner[v].append((u, f))
    colour = [-1] * nd
    for root in range(nd):
        if colour[root] >= 0:
            continue
        colour[root] = 0
        stack = [root]
        while stack:
            x = stack.pop()
            cx = colour[x]
            for y, f in inner[x]:
                c = cx ^ f
                if colour[y] < 0:
                    colour[y] = c
                    stack.append(y)
                elif colour[y] != c:
                    return False, [int(x), int(y)]
    return True, None


def logical_w_min(graph):
    """W_min of an exact_matching.MatchingGraph (module docstring).  Returns a dict:
      w_min                    the smallest weight of a closed walk of odd observable parity (inf when there is none)
      boundary_path_weight     the lightest boundary-to-boundary path of odd parity (inf when there is none)
      boundary_path            its edges [[u, v (-1 = boundary), weight]] from start to end
      attained_by              'the boundary-to-boundary path' or 'a closed loop lighter than every boundary path'
      loop_minus_path          w_min - boundary_path_weight (0 or a rounding difference when the path attains it)
      interior_loops_all_even  True when interior_colouring() proves that no loop avoiding the boundary is odd (then
                               w_min is the boundary path and no further search is made)
      observable_edges, observable_boundary_edges, dijkstra_runs"""
    nd = int(graph.num_detectors)
    adj = graph.adj
    b0, b1 = 2 * nd, 2 * nd + 1
    if any(float(w) <= 0.0 for w in graph.w):
        raise ValueError("logical_w_min needs positive edge weights")
    dist_b, prev = _dijkstra(adj, b0, with_prev=True)
    path_w = dist_b[b1]
    path_edges = []
    if math.isfinite(path_w):
        x = b1
        guard = 0
        while x != b0:
            y = prev[x]
            a, b = y // 2, x // 2                       # detector indices; nd = the boundary
            path_edges.append([int(min(a, b)), -1 if max(a, b) >= nd else int(max(a, b)), dist_b[x] - dist_b[y]])
            x = y
            guard += 1
            if guard > len(adj):
                raise AssertionError("logical_w_min: the predecessor chain does not end")
        path_edges.reverse()
    # the edges that flip the observable, grouped by the end the search starts from
    odd = [(int(graph.u[e]), nd if int(graph.v[e]) < 0 else int(graph.v[e]), float(graph.w[e]))
           for e in range(graph.n_edges) if int(graph.par[e]) & 1]
    degree = {}
    for a, b, _w in odd:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    by_source = {}
    for a, b, w in odd:
        if a == nd or b == nd:
            s, t = (a, b) if a == nd else (b, a)
        elif a in by_source or (b not in by_source and (degree[a], -a) >= (degree[b], -b)):
            s, t = a, b
        else:
            s, t = b, a
        by_source.setdefault(s, []).append((t, w))
    best = path_w
    best_edge = None
    runs = 1
    balanced, odd_loop_edge = interior_colouring(graph)
    for s in ([] if balanced else sorted(by_source, key=lambda k: (k != nd, k))):
        dist = dist_b if s == nd else _dijkstra(adj, 2 * s, cutoff=best)
        runs += 0 if s == nd else 1
        for t, w in by_source[s]:
            cand = w + dist[2 * t]                      # the edge, then back to its first end in the same layer
            if cand < best:
                best, best_edge = cand, (s, t, w)
    by_path = best_edge is None or not (best < path_w * (1.0 - 1e-12))
    return {"w_min": float(best), "boundary_path_weight": float(path_w), "boundary_path": path_edges,
            "boundary_path_edges": len(path_edges),
            "attained_by": "the boundary-to-boundary path" if by_path else "a closed loop lighter than every boundary path",
            "loop_minus_path": (float(best - path_w) if math.isfinite(path_w) and math.isfinite(best) else None),
            "lighter_loop_edge": None if by_path else [int(best_edge[0]), int(best_edge[1]), float(best_edge[2])],
            "interior_loops_all_even": bool(balanced), "an_edge_closing_an_odd_interior_loop": odd_loop_edge,
            "observable_edges": len(odd), "observable_boundary_edges": sum(1 for a, b, _w in odd if a == nd or b == nd),
            "dijkstra_runs": runs}


def w_min_of(oracle):
    """logical_w_min of the oracle's graph, computed once and kept on the oracle."""
    info = getattr(oracle, "_s5a_w_min", None)
    if info is None:
        info = logical_w_min(oracle.graph)
        oracle._s5a_w_min = info
    return info


# ----------------------------------------------------------------------------
# the three-way verdict
# ----------------------------------------------------------------------------

def carrier_mask(layout, basis):
    """[bool per detector]: True for the detectors of the check type that carries the observable (kind 0 = X-type
    in an X memory, kind 1 = Z-type in a Z memory; circuit.detector_layout)."""
    want = 0 if str(basis).upper() == "X" else 1
    return [int(k) == want for k in layout["kind"]]


def cross_type_components(dem_decomposed, layout):
    """circuit.dem_statistics: (components joining X-type and Z-type detectors, the whole statistics)."""
    import circuit
    st = circuit.dem_statistics(dem_decomposed, layout)
    return int(st["components_joining_X_and_Z_detectors"]), st


def delta_for(oracle, a, b):
    """(delta, source): exact_matching's delta(a, b) when it is derived from PyMatching's source, else the plan's
    fallback 1e-6 x the larger weight."""
    if getattr(oracle, "derived_delta", False):
        return float(oracle.delta(a, b)), "exact_matching.delta (PyMatching's discretisation bound)"
    return FALLBACK_DELTA_REL * max(float(a), float(b)), "the plan's fallback: 1e-6 x the larger weight"


def three_way(W, half, delta):
    """'below' if W < half - delta, 'above' if W > half + delta, otherwise 'equal within delta' (plan, A2)."""
    W, half, delta = float(W), float(half), float(delta)
    if W < half - delta:
        return VERDICTS[0]
    if W > half + delta:
        return VERDICTS[2]
    return VERDICTS[1]


def _class_block(oracle, W, right, w_min):
    """The numbers of one scope (carrier part or whole graph) from its two class weights."""
    half = 0.5 * w_min
    out = {"W": [float(W[0]), float(W[1])], "W_right": float(W[right]), "W_wrong": float(W[1 - right])}
    for name, c in (("right", right), ("wrong", 1 - right)):
        w = float(W[c])
        if math.isfinite(w) and math.isfinite(w_min):
            dl, src = delta_for(oracle, w, half)
            out.update({"ratio_" + name: w / w_min, "verdict_" + name: three_way(w, half, dl), "delta_" + name: dl,
                        "delta_source": src})
        else:
            out.update({"ratio_" + name: None, "delta_" + name: None,
                        "verdict_" + name: "no matching of this class" if not math.isfinite(w) else "no logical path"})
    wr, ww = out["W_right"], out["W_wrong"]
    if math.isfinite(wr) and math.isfinite(ww) and math.isfinite(w_min):
        slack, _src = delta_for(oracle, wr + ww, w_min)
        out["sum_minus_w_min"] = wr + ww - w_min
        out["lemma_holds"] = bool(wr + ww >= w_min - slack)
    else:
        out["sum_minus_w_min"] = None
        out["lemma_holds"] = True                       # a class without a matching: nothing to compare
    return out


def w_min_and_verdict(oracle, events, right_class, carrier=None, w_min=None, with_whole=True):
    """W_min(p) and the three-way verdict for ONE raw syndrome at the p of the oracle.
      oracle       exact_matching.MatchingOracle (one circuit at one p)
      events       the detectors with a detection event
      right_class  the true observable flip of the fault set (0 / 1): the class PyMatching must output to be right
      carrier      None (whole graph only), or a sequence of booleans per detector (carrier_mask): the verdict is then
                   for the class weights of the events of the observable-carrying type
      w_min        logical_w_min(oracle.graph) when the caller has it (else computed once and kept on the oracle)
      with_whole   with a carrier: also the whole-graph numbers ('whole'), and the check that the two parts add up
    Returns a dict: decided, reason, scope ('carrier' / 'whole graph'), w_min, half_w_min, right_class, n_events,
    n_events_carrier, and, when decided, W, W_right, W_wrong, ratio_right, ratio_wrong, verdict (= verdict_right, one
    of VERDICTS), verdict_wrong, delta_right, delta_source, lemma_holds, sum_minus_w_min; 'whole' (the same numbers on
    the whole graph), 'W_other' and 'additivity_relative_error' when computed."""
    info = w_min if w_min is not None else w_min_of(oracle)
    wm = float(info["w_min"])
    right = int(right_class) & 1
    ev = sorted(set(int(e) for e in events))
    out = {"decided": False, "reason": None, "scope": "whole graph" if carrier is None else "carrier", "w_min": wm,
           "half_w_min": 0.5 * wm, "right_class": right, "n_events": len(ev), "n_events_carrier": None}
    whole = None
    if carrier is None or with_whole:
        cw = oracle.class_weights(events=ev, with_matching=False)
        if not cw["decided"]:
            out["reason"] = "whole graph: %s" % (cw["reason"],)
            return out
        whole = _class_block(oracle, cw["W"], right, wm)
    if carrier is None:
        out.update(whole)
    else:
        ev_c = [e for e in ev if carrier[e]]
        ev_o = [e for e in ev if not carrier[e]]
        out["n_events_carrier"] = len(ev_c)
        cc = oracle.class_weights(events=ev_c, with_matching=False)
        if not cc["decided"]:
            out["reason"] = "carrier part: %s" % (cc["reason"],)
            return out
        out.update(_class_block(oracle, cc["W"], right, wm))
        if whole is not None:
            out["whole"] = whole
            co = oracle.class_weights(events=ev_o, with_matching=False)
            if co["decided"]:
                out["W_other"] = [float(co["W"][0]), float(co["W"][1])]
                err = 0.0
                for c in (0, 1):
                    a, b = whole["W"][c], cc["W"][c] + co["W"][0]
                    if math.isfinite(a) and math.isfinite(b):
                        err = max(err, abs(a - b) / max(abs(a), abs(b), 1e-300))
                    elif math.isfinite(a) != math.isfinite(b):
                        err = INF
                out["additivity_relative_error"] = err
                out["additive"] = bool(err <= ADDITIVITY_REL_TOL and not math.isfinite(co["W"][1]))
    out["decided"] = True
    out["verdict"] = out["verdict_right"]
    return out


# ----------------------------------------------------------------------------
# one distance and basis: circuits, mechanisms, oracles
# ----------------------------------------------------------------------------

class CodeState(object):
    """One (d, basis) with T = d: the reference circuit at p = 0.006 and its undecomposed mechanisms (the index of
    every member list of sessions 2-4), the detector layout, and per p the oracle, W_min and the statistics."""

    def __init__(self, d, basis, max_events=MAX_EVENTS):
        import circuit
        self.d, self.T, self.basis = int(d), int(d), str(basis)
        self.max_events = int(max_events)
        self.layout = circuit.detector_layout(self.d, self.T, self.basis)
        self.ref_circuit = circuit.build_circuit(self.d, self.T, self.basis, p=PS[0])
        self.mechs = circuit.mechanisms_from_dem(circuit.dem_plain(self.ref_circuit))
        self.mechs.assert_unique()
        self.ndet = int(self.ref_circuit.num_detectors)
        self.carrier = carrier_mask(self.layout, self.basis)
        self._at = {}
        want = MODEL_SIZES.get(self.d)
        self.sizes_as_stored = None if want is None else bool((self.ndet, self.mechs.n) == (want[0], want[1][self.basis]))

    def events_obs(self, members):
        """(sorted detectors with an event, observable flip) of a set of mechanisms: the XOR of their symptoms."""
        import circuit
        members = [int(m) for m in members]
        if any(m < 0 or m >= self.mechs.n for m in members):
            raise RadiusDefect("d = %d basis %s: a member of %r is not a mechanism index (0..%d)"
                               % (self.d, self.basis, members, self.mechs.n - 1))
        dets, obs = circuit.symptom_xor(self.mechs, members)
        return [int(i) for i in dets.nonzero()[0]], int(obs[0])

    def at(self, p):
        """{'p', 'oracle', 'w_min' (logical_w_min), 'cross_type_components', 'statistics', ...} at one p (kept)."""
        import circuit
        import exact_matching as em
        key = pk(p)
        if key not in self._at:
            t0 = time.time()
            circ = self.ref_circuit if float(p) == PS[0] else circuit.build_circuit(self.d, self.T, self.basis, p=float(p))
            try:
                oracle = em.MatchingOracle.from_circuit(circ, name="d%d_%s_p%s" % (self.d, self.basis, key),
                                                        max_events=self.max_events)
            except AssertionError as exc:
                raise OracleRefused("the oracle of d = %d basis %s p = %s refused its graph: %s"
                                    % (self.d, self.basis, key, str(exc)[:1500]))
            cross, stats = cross_type_components(circuit.dem_for_matching(circ), self.layout)
            g = oracle.graph
            kind = self.layout["kind"]
            mixed = sum(1 for e in range(g.n_edges) if g.v[e] >= 0 and int(kind[g.u[e]]) != int(kind[g.v[e]]))
            odd_other = sum(1 for e in range(g.n_edges) if (int(g.par[e]) & 1) and not self.carrier[g.u[e]])
            wm = w_min_of(oracle)
            self._at[key] = {"p": float(p), "oracle": oracle, "w_min": wm, "cross_type_components": cross,
                             "statistics": stats, "graph_edges_joining_the_two_types": int(mixed),
                             "observable_edges_outside_the_carrier_type": int(odd_other),
                             # the carrier part decides the class only if no component and no edge joins the two
                             # check types AND no edge of the other type flips the observable
                             "restricted": bool(cross == 0 and mixed == 0 and odd_other == 0),
                             "delta_source": oracle.discretisation["delta_source"],
                             "derived_delta": bool(oracle.derived_delta), "rho": float(oracle.rho),
                             "n_edges": int(g.n_edges), "seconds": time.time() - t0}
        return self._at[key]

    def drop(self, p):
        self._at.pop(pk(p), None)

    def describe(self, p):
        a = self.at(p)
        out = dict((k, a[k]) for k in ("p", "cross_type_components", "graph_edges_joining_the_two_types",
                                       "observable_edges_outside_the_carrier_type", "restricted", "delta_source",
                                       "derived_delta", "rho", "n_edges", "seconds"))
        w = a["w_min"]
        out.update({"w_min": w["w_min"], "half_w_min": 0.5 * w["w_min"], "boundary_path_weight": w["boundary_path_weight"],
                    "boundary_path_edges": w["boundary_path_edges"], "attained_by": w["attained_by"],
                    "loop_minus_path": w["loop_minus_path"], "observable_edges": w["observable_edges"],
                    "interior_loops_all_even": w["interior_loops_all_even"],
                    "dijkstra_runs": w["dijkstra_runs"],
                    "components_joining_X_and_Z_detectors": a["statistics"]["components_joining_X_and_Z_detectors"],
                    "max_detectors_per_component": a["statistics"]["max_detectors_per_component"]})
        return out


def _row(res):
    """The numbers of one (set, p) kept in the result files."""
    keys = ("decided", "reason", "scope", "n_events", "n_events_carrier", "W_right", "W_wrong", "ratio_right",
            "ratio_wrong", "verdict", "verdict_wrong", "delta_right", "lemma_holds", "sum_minus_w_min", "additive",
            "additivity_relative_error")
    fin = lambda v: (None if isinstance(v, float) and not math.isfinite(v) else v)   # inf (no matching) -> null
    out = dict((k, fin(res.get(k))) for k in keys)
    wh = res.get("whole")
    if wh is not None:
        out["whole"] = dict((k, fin(wh.get(k))) for k in ("W_right", "W_wrong", "ratio_right", "ratio_wrong",
                                                          "verdict_right", "verdict_wrong", "delta_right",
                                                          "lemma_holds", "sum_minus_w_min"))
    return out


def analyse(state, p, events, obs):
    """w_min_and_verdict for one syndrome of this state at p, on the carrier part when the graph allows it."""
    a = state.at(p)
    return w_min_and_verdict(a["oracle"], events, obs, carrier=state.carrier if a["restricted"] else None,
                             w_min=a["w_min"], with_whole=True)


def _lemma_guard(res, what):
    """RadiusDefect when a pair of class weights adds up to less than W_min (the lemma violated), on the carrier
    part or on the whole graph.  The message names the set, the scope, the two weights, their sum and W_min."""
    for scope, block in ((res.get("scope"), res), ("whole graph", res.get("whole") or {})):
        if block.get("lemma_holds") is False:
            raise RadiusDefect("%s (%s): W(right) = %r and W(wrong) = %r add up to %r, below W_min = %r: W_min is not "
                               "the smallest logical weight, or the class weights are wrong"
                               % (what, scope, block.get("W_right"), block.get("W_wrong"),
                                  block.get("W_right") + block.get("W_wrong"), res.get("w_min")))


def _quantiles(values):
    v = sorted(values)
    if not v:
        return None
    mid = v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
    return {"n": len(v), "min": v[0], "median": mid, "max": v[-1]}


def aggregate(rows):
    """The table of A2: per model, distance, class, number of faults (weight), family and p, the count of each
    verdict (and 'not decided'), and the smallest, median and largest ratio W(right) / W_min."""
    groups = {}
    for r in rows:
        for key in ((r["model"], r["d"], r["class"], r["n_faults"], r["family"], r["p"]),
                    (r["model"], r["d"], r["class"], "all", "all", r["p"])):
            g = groups.setdefault(key, {"n": 0, "not decided": 0, "ratios": [], "scopes": {}})
            g["n"] += 1
            if not r["decided"]:
                g["not decided"] += 1
                continue
            g[r["verdict"]] = g.get(r["verdict"], 0) + 1
            g["scopes"][r["scope"]] = g["scopes"].get(r["scope"], 0) + 1
            if r["ratio_right"] is not None:
                g["ratios"].append(r["ratio_right"])
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        row = {"model": key[0], "d": key[1], "class": key[2], "n_faults": key[3], "family": key[4], "p": key[5],
               "n": g["n"], "not_decided": g["not decided"], "scopes": g["scopes"],
               "ratio_right": _quantiles(g["ratios"])}
        for v in VERDICTS + ("no matching of this class", "no logical path"):
            row[v] = g.get(v, 0)
        out.append(row)
    return out


# ----------------------------------------------------------------------------
# A2 and A3
# ----------------------------------------------------------------------------

def _pm_prediction(oracle, ndet, events):
    """PyMatching's own prediction of observable 0 for one syndrome (the matcher of the oracle)."""
    import numpy as np
    import pipeline
    dets = np.zeros((1, int(ndet)), dtype=np.uint8)
    dets[0, [int(e) for e in events]] = 1
    return int(pipeline.pm_decode(oracle.matcher, dets)[0])


def _a3_row(state, p, rec, events, obs, paths):
    a = state.at(p)
    res = analyse(state, p, events, obs)
    _lemma_guard(res, "A3 %s at p = %s" % (rec["id"], pk(p)))
    row = _row(res)
    pred = _pm_prediction(a["oracle"], state.ndet, events)
    row.update({"id": rec["id"], "p": pk(p), "d": state.d, "basis": state.basis, "obs": obs,
                "pymatching_prediction": pred, "pymatching_alone_fails": bool(pred != obs)})
    if res["decided"]:
        wh = res.get("whole") or res
        wr, ww = wh["W_right"], wh["W_wrong"]
        if math.isfinite(wr) and math.isfinite(ww):
            dl, _src = delta_for(a["oracle"], wr, ww)
            row["exact_weights_say"] = ("PyMatching alone surely fails" if ww < wr - dl else
                                        ("PyMatching alone is surely right" if wr < ww - dl else
                                         "a tie within delta: the matcher may answer either way"))
            row["gap_right_minus_wrong"] = wr - ww
            row["delta_of_the_gap"] = dl
    if paths is not None:
        mem = set(rec["members"])
        inside = [k for k, path in enumerate(paths["paths"]) if mem <= set(path)]
        row.update({"subset_of_a_stored_logical_path": bool(inside), "stored_paths_containing_it": inside[:10],
                    "n_stored_paths": len(paths["paths"])})
    return row


def run_a2a3(out_dir, universe, time_limit_min=0.0, log=None, stop=None, write_json=None, distances=DISTANCES,
             ps=PS, max_events=MAX_EVENTS, grid_d=GRID_D):
    """A2, then A3 (plan section 1).  universe: the internal format of s5a_inputs.  stop(): returns a reason when
    the step must end (a signal).  Writes <out>/a23/a2_results.json and a3_results.json.  Returns (exit code,
    summary): 0 done; 6 not finished (grid values of A3 not reached, or stopped).  RadiusDefect is raised on a
    defect (the caller writes DEFECT_a23.json and ends with the defect code)."""
    say = log or (lambda t: None)
    stop = stop or (lambda: None)
    if write_json is None:
        from _util import write_json
    work = os.path.join(out_dir, A23_DIR)
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    limit_s = 60.0 * float(time_limit_min) if float(time_limit_min or 0) > 0 else INF
    left = lambda: limit_s - (time.time() - t0)
    sets, pm, paths = universe["sets"], universe["pm_alone"], universe["paths"]
    a2 = {"plan": "PLAN_SESION_5.md section 1, A2", "max_events": int(max_events), "graphs": {}, "rows": [],
          "graphs_not_done": [], "complete": False, "checks": {"sets_whose_stored_syndrome_was_reproduced": 0, "not_additive": 0,
                                        "sizes_not_as_stored": [], "stored_w_min_compared": {}}}
    a3 = {"plan": "PLAN_SESION_5.md section 1, A3", "rows": [], "grid_rows": [], "grid": universe["grid"],
          "grid_values_done": [], "grid_values_not_reached": [], "grid_graphs_not_done": [], "complete": False,
          "pairs_expected": sum(len(r["p_values"]) for r in pm), "checks": {"prediction_differs_from_the_flagged_list": []}}
    cut = None
    for d in distances:
        for basis in BASES:
            reason = stop()
            if reason:
                cut = "stopped (%s)" % (reason,)
                break
            ts = time.time()
            st = CodeState(d, basis, max_events=max_events)
            gkey = "d%d_%s" % (d, basis)
            try:
                for p in ps:                               # the oracles of this code, built once (kept by the state)
                    st.at(p)
            except OracleRefused as exc:
                a2["graphs_not_done"].append({"graph": gkey, "reason": str(exc)[:2000]})
                say("A2/A3 d=%d basis %s: NOT DONE: %s" % (d, basis, str(exc)[:300]))
                del st
                continue
            if st.sizes_as_stored is False:
                a2["checks"]["sizes_not_as_stored"].append([gkey, st.ndet, st.mechs.n])
            a2["graphs"][gkey] = {"detectors": st.ndet, "mechanisms": int(st.mechs.n),
                                  "sizes_as_in_sessions_1_to_4": st.sizes_as_stored, "per_p": {}}
            for p in ps:
                desc = st.describe(p)
                stored = (paths.get("d%d" % (d,)) or {}).get(basis) if float(p) == 0.006 else None
                if stored is not None:
                    rel = abs(desc["boundary_path_weight"] - stored["w_min"]) / max(abs(stored["w_min"]), 1e-300)
                    desc["stored_w_min"] = stored["w_min"]
                    desc["boundary_path_equals_the_stored_w_min"] = bool(rel <= STORED_W_MIN_REL_TOL)
                    a2["checks"]["stored_w_min_compared"][gkey] = desc["boundary_path_equals_the_stored_w_min"]
                    if rel > STORED_W_MIN_REL_TOL:
                        raise RadiusDefect("d = %d basis %s p = 0.006: the lightest boundary path weighs %.17g, the "
                                           "searches stored w_min = %.17g" % (d, basis, desc["boundary_path_weight"],
                                                                             stored["w_min"]))
                a2["graphs"][gkey]["per_p"][pk(p)] = desc
                say("A2 d=%d basis %s p=%s: W_min %.9f (%s; boundary path %.9f, %d edges); components joining the two "
                    "check types %d; restricted to the carrier type: %s"
                    % (d, basis, pk(p), desc["w_min"], desc["attained_by"], desc["boundary_path_weight"],
                       desc["boundary_path_edges"], desc["cross_type_components"], desc["restricted"]))
            mine = [s for s in sets if s["d"] == d and s["basis"] == basis]
            for n_done, s in enumerate(mine):
                if n_done % 100 == 0 and stop():
                    cut = "stopped (%s)" % (stop(),)
                    break
                events, obs = st.events_obs(s["members"])
                if events != s["events_s"] or obs != s["obs"]:
                    raise RadiusDefect("%s: the syndrome rebuilt from its members %r is %r with observable %d; the stored "
                                       "one is %r with observable %d: the mechanism index differs from the sessions'"
                                       % (s["id"], s["members"], events[:40], obs, s["events_s"][:40], s["obs"]))
                a2["checks"]["sets_whose_stored_syndrome_was_reproduced"] += 1
                for p in ps:
                    if pk(p) not in s["p_values"]:
                        continue
                    res = analyse(st, p, events, obs)
                    _lemma_guard(res, "A2 %s at p = %s" % (s["id"], pk(p)))
                    row = _row(res)
                    row.update({"id": s["id"], "p": pk(p), "model": s["model"], "d": d, "basis": basis,
                                "class": s["class"], "n_faults": s["n_faults"], "family": s["family"]})
                    if res.get("additive") is False:
                        a2["checks"]["not_additive"] += 1
                    a2["rows"].append(row)
            if cut:
                break
            for rec in [r for r in pm if r["d"] == d and r["basis"] == basis]:
                events, obs = st.events_obs(rec["members"])
                if obs != rec["obs"] or len(events) != rec["symptom_weight"]:
                    raise RadiusDefect("%s: the syndrome rebuilt from its members %r is %r (%d events) with observable "
                                       "%d; the flagged list says %d events and observable %d"
                                       % (rec["id"], rec["members"], events[:40], len(events), obs, rec["symptom_weight"],
                                          rec["obs"]))
                for p in ps:
                    if pk(p) not in rec["p_values"]:
                        continue
                    row = _a3_row(st, p, rec, events, obs, (paths.get("d%d" % (d,)) or {}).get(basis))
                    row.update({"session": rec["session"], "n_faults": rec["n_faults"], "family": rec["family"],
                                "hit_of_the_search": rec["hit_of_the_search"]})
                    if not row["pymatching_alone_fails"]:
                        a3["checks"]["prediction_differs_from_the_flagged_list"].append([rec["id"], pk(p)])
                    a3["rows"].append(row)
            for p in ps:
                st.at(p)["oracle"].clear_cache()
            say("A2/A3 d=%d basis %s: %d sets, %d sets of A3; %.1f s" % (d, basis, len(mine), sum(
                1 for r in pm if r["d"] == d and r["basis"] == basis), time.time() - ts))
            del st
            # what is done so far is on disk after every (d, basis): a step cut later loses nothing of it
            partial = dict(a2, table=aggregate(a2["rows"]), complete=False, cut="in progress", minutes=(time.time() - t0) / 60.0)
            write_json(os.path.join(work, "a2_results.json"), partial)
        if cut:
            break
    a2["table"] = aggregate(a2["rows"])
    a2["complete"] = cut is None and not a2["graphs_not_done"]
    a2["cut"] = cut
    a2["minutes"] = (time.time() - t0) / 60.0
    write_json(os.path.join(work, "a2_results.json"), a2)
    # A3 at the 61 grid values of session 3, for the d = 9 sets (grid_d; the self-checks use a smaller distance)
    grid = [float(v) for v in universe["grid"]]
    recs9 = dict((b, [r for r in pm if r["d"] == int(grid_d) and r["basis"] == b]) for b in BASES)
    states9 = {}
    if cut is None and int(grid_d) in distances and any(recs9.values()):
        for b in BASES:
            if recs9[b]:
                states9[b] = CodeState(int(grid_d), b, max_events=max_events)
        ev9 = dict((r["id"], states9[r["basis"]].events_obs(r["members"])) for b in BASES for r in recs9[b])
        for k, p in enumerate(grid):
            reason = stop()
            if reason or left() < GRID_MIN_LEFT_S:
                cut = ("stopped (%s)" % (reason,)) if reason else "the step's time limit (%g min)" % (float(time_limit_min),)
                a3["grid_values_not_reached"] = list(range(k, len(grid)))
                break
            for b in BASES:
                if not recs9[b]:
                    continue
                st = states9[b]
                try:
                    desc = st.describe(p)
                except OracleRefused as exc:
                    a3["grid_graphs_not_done"].append({"k": k, "p": repr(float(p)), "basis": b, "reason": str(exc)[:600]})
                    continue
                for rec in recs9[b]:
                    events, obs = ev9[rec["id"]]
                    row = _a3_row(st, p, rec, events, obs, None)
                    row.update({"k": k, "p": repr(float(p)), "w_min": desc["w_min"], "restricted": desc["restricted"],
                                "session": rec["session"]})
                    a3["grid_rows"].append(row)
                st.drop(p)
            a3["grid_values_done"].append(k)
    elif cut is not None:
        a3["grid_values_not_reached"] = list(range(len(grid)))
    a3["complete"] = bool(cut is None and len(a3["rows"]) == a3["pairs_expected"] and not a3["grid_graphs_not_done"])
    a3["cut"] = cut
    a3["minutes"] = (time.time() - t0) / 60.0
    write_json(os.path.join(work, "a3_results.json"), a3)
    summary = {"a2_rows": len(a2["rows"]), "a2_complete": a2["complete"], "a3_rows": len(a3["rows"]),
               "a2_graphs_not_done": len(a2["graphs_not_done"]), "a3_grid_graphs_not_done": len(a3["grid_graphs_not_done"]),
               "a3_grid_rows": len(a3["grid_rows"]), "a3_grid_values_done": len(a3["grid_values_done"]),
               "a3_grid_values_not_reached": len(a3["grid_values_not_reached"]), "a3_complete": a3["complete"],
               "cut": cut, "minutes": (time.time() - t0) / 60.0}
    return (0 if (a2["complete"] and a3["complete"]) else 6), summary
