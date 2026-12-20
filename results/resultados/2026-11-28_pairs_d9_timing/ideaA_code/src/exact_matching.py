#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_matching.py -- R4.4 of PLAN_SESION_3.md (section 1), "outcome independent of the matcher's
tie-breaking", and its analogue for the PyMatching side F_PM of section 4.

WHAT IS COMPUTED
  The matcher's graph at p: the graph PyMatching builds from the decomposed detector error model that
  pipeline.build_matcher uses (circuit.dem_for_matching), with PyMatching's own float64 edge weights
  BEFORE its integer rounding.  It is read from matcher.edges() (the authoritative copy) and rebuilt
  independently from the model with PyMatching 2.4's rule (MatchingGraph.from_dem, quoted below); the
  two must agree (MatchingOracle refuses otherwise).
  The graph doubled by the observable parity: node 2k + a = detector k in layer a (a = parity of
  observable 0 so far), node 2n + a = the boundary in layer a; an edge that flips observable 0 joins
  layer a to layer 1 - a.  Shortest paths (exact Dijkstra, float64) from each detection event (layer 0)
  to every node.  The boundary nodes are SINKS (a path may end there, never pass through), which is the
  family of solutions PyMatching itself chooses from: each detection event is matched to another one by
  a path, or to the boundary by a path that ends at its first boundary edge; two events both matched to
  the boundary cover a path "through" the boundary.
  For a symptom with n <= 20 events, the minimum total weight W(c) of such a matching whose paths have
  total parity c, for c = 0 and 1, by dynamic programming over subsets with the parity bit (exact):
      g[0] = (0, inf);  for a set S with lowest event i,
      g[S][q] = min( min_a B[i,a] + g[S - i][q ^ a],  min_{j in S, j > i} min_a D[i,j,a] + g[S - i - j][q ^ a] )
  (B[i,a] = distance from event i to the boundary in layer a; D[i,j,a] = from event i to event j in
  layer a).  More than 20 events: "not decided".  Any exact minimum-weight matcher outputs a solution of
  this family of minimum total weight; its logical class is the parity of that solution.
  (A correction that is an arbitrary edge set can also contain a closed loop of parity 1; its minimum
  weight in class c is min(W(c), W(1-c) + L) with L the lightest such loop.  It does not decide what
  a matcher outputs and is not used; the self-checks verify this identity on a small graph.)

"RIGHT" (PLAN_SESION_3.md section 1, R4.4)
  raw symptom s:        right = the true observable flip obs of the fault set;
  residual s':          the pipeline answers pre_L XOR matcher(s'), so right = obs XOR pre_L
                        (pre_L = the pre-decoder's own logical flip, from the double-precision decisions).
  R4.4 holds iff W(s, right) < W(s, wrong) - delta  and  W(s', wrong) < W(s', right) - delta.
  F_PM analogue (section 4): W(s, wrong) < W(s, right) - delta (PyMatching alone surely fails).

DELTA: PyMatching 2.4's weight discretisation, read in its source at tag v2.4.0 (read on the web, not
run; quotations and URLs in reports/12_session3_implementation_notes.md, "Programmer 1"):
  src/pymatching/sparse_blossom/ints.h:          typedef uint32_t weight_int; typedef int32_t signed_weight_int;
  src/pymatching/sparse_blossom/driver/user_graph.h:
      NUM_DISTINCT_WEIGHTS = 1 << (sizeof(pm::weight_int) * 8 - 8)   (= 2^24)
      in iter_discretized_edges:  w = (pm::signed_weight_int)round(e.weight * normalising_constant);  w *= 2;
  src/pymatching/sparse_blossom/driver/user_graph.cc, get_edge_weight_normalising_constant:
      max_half_edge_weight = max_num_distinct_weights - 1;  return (double)max_half_edge_weight / max_abs_weight;
      (1.0 when every weight is an integer); called with pm::NUM_DISTINCT_WEIGHTS by update_mwpm / to_mwpm.
  So every edge e of float weight w_e gets the integer weight  omega_e = 2 round(fl(w_e C)),
  C = (2^24 - 1) / M (M = the largest |w_e|), and the matcher is an EXACT minimum-weight perfect matching
  on the omega's (that is what sparse blossom computes).  With u = 2^-53:
      |omega_e / (2C) - w_e| <= (1/2 + |fl(w_e C) - w_e C|) / C <= (1/2 + 2^-29) / C =: eps_edge
  (fl(w_e C) is within u (2^24 - 1)(1 + 2u) < 2^-29 of w_e C; C itself is used as computed, a common scale).
  A solution P with k_P edges then has |Omega(P)/(2C) - W(P)| <= k_P eps_edge <= rho W(P),
  rho = eps_edge / w_min (every edge weighs at least w_min > 0, so k_P <= W(P) / w_min).  Hence the
  matcher's integer optimum in class c, divided by 2C, lies in [(1 - rho) W(c), (1 + rho) W(c)], and
          (1 + rho) W(a) < (1 - rho) W(b)   implies the matcher outputs class a, whatever its tie rule.
  My W's are float64 sums (Dijkstra along paths of at most N nodes, then at most 2*20 more additions):
  relative error <= f = gamma_(N + 64).  The code uses
          delta(a, b) = (rho + 2 f) (W(a) + W(b)) (1 + 1e-9)
  and the condition W(a) < W(b) - delta(a, b), which implies the line above for the exact W's.
  If the installed PyMatching is not 2.4.0, or a weight is not positive and finite, delta is the plan's
  fallback 1e-6 times the largest of the four weights (and this is reported).

INTERFACE (for the session driver)
    import exact_matching as em
    oracle = em.MatchingOracle.from_circuit(circ)        # circ = circuit.build_circuit(d, T, basis, p=p);
                                                         # builds the matcher as pipeline.build_matcher and
                                                         # checks the model's rebuild against it
    oracle = em.MatchingOracle.from_circuit(circ, max_events=24)
                                                         # session 4 (PLAN_SESION_4.md section 3, added 2026-11-20):
                                                         # the event limit as an argument; the default stays
                                                         # MAX_EVENTS = 20, so session 3 is unchanged.  The bound
                                                         # f = gamma_(N + 64) below covers 2 x 32 additions after
                                                         # Dijkstra, so a limit up to MAX_EVENTS_ALLOWED = 32 keeps
                                                         # delta valid; the subset table needs 2^n x 2 doubles
                                                         # (about 0.7 GB at its peak for n = 24)
    cw = oracle.class_weights(dets)                      # dets 0/1 (num_detectors,) -> dict, cw["W"] = [W0, W1]
    v  = em.r44_verdict(oracle, dets, obs, pre_L, residual)       # R4.4 for one hit at this p
    v  = em.pm_failure_verdict(oracle, dets, obs)                 # analogue for F_PM
    x  = em.crosscheck_pymatching(oracle, dets)          # DP against PyMatching's own decoding (information)

Nothing from NVIDIA is imported.  numpy, stim and pymatching (through pipeline, which builds the matcher).
"""
from __future__ import annotations

import heapq
import math

import numpy as np

import pipeline as _pipeline

U = 2.0 ** -53
MAX_EVENTS = 20                                  # PLAN_SESION_3.md section 1: exact for up to 20 events
MAX_EVENTS_ALLOWED = 32                          # session 4: the largest limit the bound f = gamma_(N + 64) covers
NUM_DISTINCT_WEIGHTS = 1 << 24                   # PyMatching 2.4: 1 << (sizeof(uint32_t) * 8 - 8)
MAX_HALF_EDGE_WEIGHT = NUM_DISTINCT_WEIGHTS - 1  # max_half_edge_weight = max_num_distinct_weights - 1
PYMATCHING_SOURCE_VERSION = "2.4.0"              # the source read for the bound
FALLBACK_DELTA_REL = 1e-6                        # PLAN_SESION_3.md section 1: the fallback delta
_ROUND_EXCESS = 2.0 ** -29                       # >= |fl(w C) - w C| for 0 < w <= M, C = (2^24 - 1) / M
INF = float("inf")


def _gamma(n):
    nu = int(n) * U
    if not (nu < 0.5):
        raise ValueError("gamma: n u must be < 1/2")
    return float(np.nextafter((nu / (1.0 - nu)) * (1.0 + 4.0 * U), np.inf))


def _merge_weights(a, b):
    """PyMatching 2.4, user_graph.cc, pm::merge_weights (weights of two independent parallel edges):
        sgn = copysign(1, a) * copysign(1, b); signed_min = sgn * min(|a|, |b|);
        return signed_min + log(1 + exp(-|a + b|)) - log(1 + exp(-|a - b|))."""
    sgn = math.copysign(1.0, a) * math.copysign(1.0, b)
    signed_min = sgn * min(abs(a), abs(b))
    return signed_min + math.log(1.0 + math.exp(-abs(a + b))) - math.log(1.0 + math.exp(-abs(a - b)))


# ----------------------------------------------------------------------------
# the matcher's graph
# ----------------------------------------------------------------------------

class MatchingGraph(object):
    """Edges of a matching graph: u (detector), v (detector or -1 = the boundary), par (1 = flips observable
    0), w (float weight).  Also the doubled graph's adjacency (boundary nodes are sinks in the searches)."""

    def __init__(self, num_detectors, u, v, par, w, prob=None, source="arrays", stats=None):
        nd = int(num_detectors)
        u = [int(x) for x in u]
        v = [int(x) for x in v]
        par = [int(x) & 1 for x in par]
        w = [float(x) for x in w]
        if not (len(u) == len(v) == len(par) == len(w)):
            raise ValueError("u, v, par, w must have the same length")
        seen = set()
        for e in range(len(u)):
            if not (0 <= u[e] < nd) or not (-1 <= v[e] < nd) or u[e] == v[e]:
                raise ValueError("edge %d (%d, %d) is not an edge between detectors of 0..%d or to the boundary"
                                 % (e, u[e], v[e], nd - 1))
            key = (min(u[e], v[e]), max(u[e], v[e])) if v[e] >= 0 else (u[e], -1)
            if key in seen:
                raise ValueError("the edge %r is listed twice" % (key,))
            seen.add(key)
            if not math.isfinite(w[e]):
                raise ValueError("edge %r has a non-finite weight %r" % (key, w[e]))
        self.num_detectors = nd
        self.u, self.v, self.par, self.w = u, v, par, w
        self.prob = None if prob is None else [float(x) for x in prob]
        self.n_edges = len(u)
        self.source = source
        self.stats = dict(stats or {})
        self.n_nodes = 2 * (nd + 1)
        self.first_boundary_node = 2 * nd
        adj = [[] for _ in range(self.n_nodes)]
        for e in range(self.n_edges):
            a_, b_ = u[e], (nd if v[e] < 0 else v[e])
            f = par[e]
            for layer in (0, 1):
                x = 2 * a_ + layer
                y = 2 * b_ + (layer ^ f)
                adj[x].append((y, w[e]))
                adj[y].append((x, w[e]))
        self.adj = adj
        self.w_max = max(abs(x) for x in w) if w else 0.0
        self.w_min = min(w) if w else 0.0
        self.all_integral = all(round(x) == x for x in w)

    def key_map(self):
        out = {}
        for e in range(self.n_edges):
            key = (min(self.u[e], self.v[e]), max(self.u[e], self.v[e])) if self.v[e] >= 0 else (self.u[e], -1)
            out[key] = e
        return out

    @classmethod
    def from_matcher(cls, matcher, num_detectors=None):
        """matcher.edges() of a pymatching.Matching: the float weights PyMatching discretises."""
        nd = int(num_detectors if num_detectors is not None else matcher.num_detectors)
        bnd = set(int(b) for b in (getattr(matcher, "boundary", None) or ()))
        rows = []
        for a, b, attr in matcher.edges():
            fids = set(int(f) for f in (attr.get("fault_ids") or ()))
            if fids - {0}:
                raise AssertionError("an edge of the matcher flips observables %r; only observable 0 exists"
                                     % (sorted(fids),))
            ends = [int(x) for x in (a, b) if x is not None and int(x) not in bnd]
            if not ends:
                raise AssertionError("an edge of the matcher joins two boundary nodes: %r" % ((a, b),))
            if len(ends) == 1:
                uu, vv = ends[0], -1
            else:
                uu, vv = min(ends), max(ends)
            rows.append((uu, vv, 1 if 0 in fids else 0, float(attr.get("weight")),
                         float(attr.get("error_probability", -1.0))))
        rows.sort(key=lambda r: (r[0], r[1]))
        return cls(nd, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows],
                   prob=[r[4] for r in rows], source="matcher.edges()",
                   stats={"declared_boundary_nodes": sorted(bnd)})

    @classmethod
    def from_dem(cls, dem):
        """The same graph rebuilt from the decomposed detector error model with PyMatching 2.4's rule
        (user_graph.h iter_detector_error_model_edges; user_graph.cc handle_dem_instruction,
        add_or_merge_edge / add_or_merge_boundary_edge, merge strategy INDEPENDENT):
          every 'error(p)' instruction of the flattened model is cut at its '^' separators; a component
          is used only if p > 0; 2 detectors -> an edge, 1 detector -> a boundary edge, other sizes are
          ignored; the weight is log((1 - p) / p); an edge already present is merged:
          weight = merge_weights(new, old), probability = p_new (1 - p_old) + p_old (1 - p_new), and the
          observables of the FIRST occurrence are kept."""
        nd = int(dem.num_detectors)
        index = {}
        U_, V_, P_, W_, PR_ = [], [], [], [], []
        st = {"error_instructions": 0, "components": 0, "components_ignored_not_1_or_2_detectors": 0,
              "instructions_skipped_p_not_positive": 0, "merges": 0, "merges_with_other_observables": 0}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            st["error_instructions"] += 1
            p = float(inst.args_copy()[0])
            comps = []
            dets, obs = [], []
            for t in inst.targets_copy():
                if t.is_separator():
                    comps.append((dets, obs))
                    dets, obs = [], []
                elif t.is_relative_detector_id():
                    dets.append(int(t.val))
                elif t.is_logical_observable_id():
                    obs.append(int(t.val))
                else:
                    raise AssertionError("unexpected target %r in %r" % (t, inst))
            comps.append((dets, obs))
            if not (p > 0.0):
                st["instructions_skipped_p_not_positive"] += 1
                continue
            for dets, obs in comps:
                st["components"] += 1
                if any(o != 0 for o in obs):
                    raise AssertionError("a component flips observables %r; only observable 0 exists" % (obs,))
                par = len(obs) & 1
                if len(dets) == 2:
                    key = (min(dets), max(dets))
                elif len(dets) == 1:
                    key = (dets[0], -1)
                else:
                    st["components_ignored_not_1_or_2_detectors"] += 1
                    continue
                w = math.log((1.0 - p) / p)
                k = index.get(key)
                if k is None:
                    index[key] = len(U_)
                    U_.append(key[0])
                    V_.append(key[1])
                    P_.append(par)
                    W_.append(w)
                    PR_.append(p)
                else:
                    st["merges"] += 1
                    if P_[k] != par:
                        st["merges_with_other_observables"] += 1
                    W_[k] = _merge_weights(w, W_[k])
                    PR_[k] = p * (1.0 - PR_[k]) + PR_[k] * (1.0 - p)
        order = sorted(range(len(U_)), key=lambda e: (U_[e], V_[e]))
        return cls(nd, [U_[e] for e in order], [V_[e] for e in order], [P_[e] for e in order],
                   [W_[e] for e in order], prob=[PR_[e] for e in order], source="decomposed model (rule of "
                   "PyMatching 2.4)", stats=st)

    def compare(self, other, rel_tol=1e-12):
        """Same edges, same parities, weights equal to rel_tol (relative)."""
        ka, kb = self.key_map(), other.key_map()
        only_a = sorted(set(ka) - set(kb))
        only_b = sorted(set(kb) - set(ka))
        common = [k for k in ka if k in kb]
        par_diff = [k for k in common if self.par[ka[k]] != other.par[kb[k]]]
        rel = 0.0
        worst = None
        for k in common:
            wa, wb = self.w[ka[k]], other.w[kb[k]]
            r = abs(wa - wb) / max(abs(wa), abs(wb), 1e-300)
            if r > rel:
                rel, worst = r, k
        ok = (not only_a) and (not only_b) and (not par_diff) and rel <= float(rel_tol)
        return {"ok": bool(ok), "n_edges": [self.n_edges, other.n_edges], "only_in_first": only_a[:10],
                "only_in_second": only_b[:10], "n_only_in_first": len(only_a), "n_only_in_second": len(only_b),
                "parity_differs": par_diff[:10], "n_parity_differs": len(par_diff),
                "max_relative_weight_difference": rel, "worst_edge": worst, "rel_tol": float(rel_tol)}

    def parity_of_edges(self, edges):
        """edges: iterable of (a, b) with b = -1 for the boundary (as pymatching's decode_to_edges_array).
        Returns (parity, total float weight, boundary of the edge set as a sorted list of detectors)."""
        km = self.key_map()
        par = 0
        tot = 0.0
        odd = set()
        for a, b in edges:
            a, b = int(a), int(b)
            if a < 0 and b >= 0:
                a, b = b, a
            key = (min(a, b), max(a, b)) if b >= 0 else (a, -1)
            e = km.get(key)
            if e is None:
                raise KeyError("edge %r is not in the graph" % (key,))
            par ^= self.par[e]
            tot += self.w[e]
            odd ^= {a}
            if b >= 0:
                odd ^= {b}
        return par, tot, sorted(odd)


def dijkstra_from(graph, det):
    """Exact Dijkstra in the doubled graph from detector det in layer 0 (boundary nodes are sinks).
    Returns float64 distances to all 2 * (num_detectors + 1) nodes (inf if unreachable)."""
    n = graph.n_nodes
    dist = [INF] * n
    done = bytearray(n)
    src = 2 * int(det)
    dist[src] = 0.0
    heap = [(0.0, src)]
    adj = graph.adj
    first_b = graph.first_boundary_node
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        dx, x = pop(heap)
        if done[x]:
            continue
        done[x] = 1
        if x >= first_b:
            continue                                   # a boundary node: a path ends here
        for y, w in adj[x]:
            if done[y]:
                continue
            t = dx + w
            if t < dist[y]:
                dist[y] = t
                push(heap, (t, y))
    return np.array(dist, dtype=np.float64)


# ----------------------------------------------------------------------------
# the dynamic programme over subsets with the parity bit
# ----------------------------------------------------------------------------

def dp_class_table(B, D):
    """B (n, 2), D (n, n, 2) float64 (D[i, j, a] used for i < j).  Returns g of shape (2^n, 2): g[S, q] = the
    minimum total weight of a matching of the events in S (each to another event of S or to the boundary)
    whose parities add up to q.  Sets with lowest event i are filled for i = n-1 down to 0; the sets they
    need have their lowest event above i, so they are already final."""
    n = int(B.shape[0])
    N = 1 << n
    g = np.full((N, 2), INF, dtype=np.float64)
    g[0, 0] = 0.0
    for i in range(n - 1, -1, -1):
        m = n - i - 1
        step = 1 << (i + 1)
        src = np.ascontiguousarray(g[0::step])                 # src[r] = g[r << (i+1)], r < 2^m
        out = np.empty((1 << m, 2), dtype=np.float64)
        out[:, 0] = np.minimum(B[i, 0] + src[:, 0], B[i, 1] + src[:, 1])
        out[:, 1] = np.minimum(B[i, 0] + src[:, 1], B[i, 1] + src[:, 0])
        for b in range(m):
            j = i + 1 + b
            hi, lo = 1 << (m - b - 1), 1 << b
            t = out.reshape(hi, 2, lo, 2)[:, 1]               # rest sets with event j (a view into out)
            sv = src.reshape(hi, 2, lo, 2)[:, 0]              # the same sets without event j
            c0 = np.minimum(D[i, j, 0] + sv[..., 0], D[i, j, 1] + sv[..., 1])
            c1 = np.minimum(D[i, j, 0] + sv[..., 1], D[i, j, 1] + sv[..., 0])
            np.minimum(t[..., 0], c0, out=t[..., 0])
            np.minimum(t[..., 1], c1, out=t[..., 1])
        g[(1 << i)::step] = out
    return g


def dp_backtrack(g, B, D, q):
    """One optimal matching of class q from the table (exact float equality: the same additions are
    redone).  Returns [(i, j, a)] with j = -1 for the boundary, or None if g[full, q] is inf."""
    n = int(B.shape[0])
    S = (1 << n) - 1
    if not math.isfinite(float(g[S, q])):
        return None
    pairs = []
    while S:
        i = (S & -S).bit_length() - 1
        rest = S ^ (1 << i)
        target = g[S, q]
        hit = None
        for a in (0, 1):
            if B[i, a] + g[rest, q ^ a] == target:
                hit = (i, -1, a, rest, q ^ a)
                break
        if hit is None:
            j = i + 1
            while j < n and hit is None:
                if rest >> j & 1:
                    r2 = rest ^ (1 << j)
                    for a in (0, 1):
                        if D[i, j, a] + g[r2, q ^ a] == target:
                            hit = (i, j, a, r2, q ^ a)
                            break
                j += 1
        if hit is None:
            raise AssertionError("dp_backtrack: no option reproduces the table value")
        pairs.append(hit[:3])
        S, q = hit[3], hit[4]
    return pairs


# ----------------------------------------------------------------------------
# the oracle of one matcher (one circuit at one p)
# ----------------------------------------------------------------------------

class MatchingOracle(object):
    """Exact class weights for the matcher of one circuit at one p.  Distances from each detector are
    computed once (on first use) and kept."""

    def __init__(self, matcher=None, dem=None, num_detectors=None, check_dem=True, rel_tol=1e-12, name=None,
                 graph=None, max_events=None):
        """matcher: a pymatching.Matching (its edges() are the weights used); dem: the decomposed model it was
        built from (rebuilt and compared).  graph: a MatchingGraph instead of a matcher (self-checks on small
        hand-made graphs; crosscheck_pymatching then cannot be used).  max_events (session 4): the largest
        number of events decided exactly (None = MAX_EVENTS = 20, the behaviour of session 3; at most
        MAX_EVENTS_ALLOWED)."""
        if (matcher is None) == (graph is None):
            raise ValueError("give exactly one of matcher or graph")
        me = MAX_EVENTS if max_events is None else int(max_events)
        if not (1 <= me <= MAX_EVENTS_ALLOWED):
            raise ValueError("max_events must lie in 1..%d (the bound of delta covers 2 x %d additions after "
                             "Dijkstra); got %r" % (MAX_EVENTS_ALLOWED, MAX_EVENTS_ALLOWED, max_events))
        self.max_events = me
        self.matcher = matcher
        self.name = name
        nd = num_detectors
        if nd is None and dem is not None:
            nd = dem.num_detectors
        self.graph = graph if graph is not None else MatchingGraph.from_matcher(matcher, nd)
        self.num_detectors = self.graph.num_detectors
        self.dem_check = None
        self.dem_graph = None
        if dem is not None:
            self.dem_graph = MatchingGraph.from_dem(dem)
            self.dem_check = self.graph.compare(self.dem_graph, rel_tol=rel_tol)
            self.dem_check["dem_rebuild_stats"] = self.dem_graph.stats
            if check_dem and not self.dem_check["ok"]:
                raise AssertionError("the graph rebuilt from the decomposed model with PyMatching 2.4's rule differs "
                                     "from matcher.edges(): %r" % (self.dem_check,))
        try:
            import pymatching
            self.pymatching_version = str(getattr(pymatching, "__version__", "unknown"))
        except Exception:                                    # recorded; the fallback delta is then used
            self.pymatching_version = "not importable"
        self._dist = {}
        self._discretisation()

    @classmethod
    def from_circuit(cls, circ, name=None, check_dem=True, max_events=None):
        """The matcher exactly as the runner builds it (pipeline.build_matcher) and the model it comes from.
        max_events: see __init__ (None = 20, session 3)."""
        matcher, dem = _pipeline.build_matcher(circ)
        return cls(matcher, dem=dem, num_detectors=circ.num_detectors, check_dem=check_dem, name=name,
                   max_events=max_events)

    def _discretisation(self):
        g = self.graph
        M = g.w_max
        info = {"num_distinct_weights": NUM_DISTINCT_WEIGHTS, "max_abs_weight": M, "min_weight": g.w_min,
                "all_weights_integral": bool(g.all_integral), "n_doubled_nodes": g.n_nodes,
                "pymatching_installed": self.pymatching_version,
                "pymatching_source_read": PYMATCHING_SOURCE_VERSION, "max_events": self.max_events}
        ok = g.n_edges > 0 and g.w_min > 0.0 and math.isfinite(M) and M <= MAX_HALF_EDGE_WEIGHT
        if g.all_integral:
            C = 1.0
            eps = 0.0
        else:
            C = MAX_HALF_EDGE_WEIGHT / M if M > 0 else INF
            eps = (0.5 + _ROUND_EXCESS) / (C * (1.0 - 2.0 * U)) if C > 0 else INF
            eps = float(np.nextafter(eps * (1.0 + 4.0 * U), np.inf))
        rho = eps / g.w_min if g.w_min > 0 else INF
        f = _gamma(g.n_nodes + 64)
        info.update({"normalising_constant_C": C, "integer_weight": "2 * round(w * C)",
                     "eps_edge": eps, "rho": rho, "float_rel": f})
        derived = ok and self.pymatching_version == PYMATCHING_SOURCE_VERSION
        info["delta_source"] = ("derived from PyMatching %s's source" % (PYMATCHING_SOURCE_VERSION,) if derived else
                                "PLAN fallback 1e-6 x the largest of the four weights (installed PyMatching %s, "
                                "graph weights valid: %s)" % (self.pymatching_version, ok))
        self.derived_delta = bool(derived)
        self.eps_edge, self.rho, self.float_rel = eps, rho, f
        self.discretisation = info

    # ---- distances -------------------------------------------------------------------------------
    def clear_cache(self):
        """Forget the kept distance arrays (each 2 * (num_detectors + 1) float64; 2,184 detectors at d = T = 13
        give 35 kB per source, up to 76 MB if every detector was a source)."""
        self._dist = {}

    def distances_from(self, det):
        det = int(det)
        r = self._dist.get(det)
        if r is None:
            r = dijkstra_from(self.graph, det)
            self._dist[det] = r
        return r

    def event_tables(self, events):
        """(B (n, 2), D (n, n, 2), max relative asymmetry of D) for a sorted list of detectors."""
        ev = [int(e) for e in events]
        n = len(ev)
        nd = self.num_detectors
        B = np.empty((n, 2), dtype=np.float64)
        D = np.full((n, n, 2), INF, dtype=np.float64)
        cols = np.array([2 * e for e in ev], dtype=np.int64)
        for i, e in enumerate(ev):
            dist = self.distances_from(e)
            B[i, 0] = dist[2 * nd]
            B[i, 1] = dist[2 * nd + 1]
            D[i, :, 0] = dist[cols]
            D[i, :, 1] = dist[cols + 1]
        Dt = np.transpose(D, (1, 0, 2))
        both = np.isfinite(D) & np.isfinite(Dt)
        asym = 0.0
        if both.any():
            num = np.abs(D - Dt)[both]
            den = np.maximum(np.abs(D), np.abs(Dt))[both]
            asym = float((num / np.maximum(den, 1e-300)).max())
        D = np.minimum(D, Dt)
        return B, D, asym

    # ---- class weights ---------------------------------------------------------------------------
    def class_weights(self, dets=None, events=None, with_matching=True):
        """Exact minimum total weight of a matching in each logical class.  Give dets (0/1 array of
        num_detectors) or events (detector indices).  Returns a dict:
            decided (bool), reason, n_events, events, W [W(class 0), W(class 1)] (inf = no matching of that
            class), argmin (class of the lighter, or None if equal), matching [list per class of
            (event i, event j or -1, parity) or None], max_asymmetry."""
        if events is None:
            arr = np.asarray(dets).reshape(-1)
            if arr.shape[0] != self.num_detectors:
                raise ValueError("dets has %d entries, the graph has %d detectors" % (arr.shape[0], self.num_detectors))
            events = np.flatnonzero(arr).tolist()
        ev = sorted(set(int(e) for e in events))
        n = len(ev)
        out = {"decided": False, "reason": None, "n_events": n, "events": ev, "W": [float("nan"), float("nan")],
               "argmin": None, "matching": [None, None], "max_asymmetry": 0.0}
        if n > self.max_events:
            out["reason"] = "more than %d events (%d): not decided" % (self.max_events, n)
            return out
        if n == 0:
            out.update({"decided": True, "W": [0.0, INF], "argmin": 0, "matching": [[], None]})
            return out
        B, D, asym = self.event_tables(ev)
        g = dp_class_table(B, D)
        W = [float(g[-1, 0]), float(g[-1, 1])]
        out["W"] = W
        out["max_asymmetry"] = asym
        if not (math.isfinite(W[0]) or math.isfinite(W[1])):
            out["reason"] = "no matching: some event reaches neither the boundary nor another event"
            return out
        out["decided"] = True
        out["argmin"] = 0 if W[0] < W[1] else (1 if W[1] < W[0] else None)
        if with_matching:
            out["matching"] = [None if not math.isfinite(W[q]) else
                               [(ev[i], (ev[j] if j >= 0 else -1), a) for (i, j, a) in dp_backtrack(g, B, D, q)]
                               for q in (0, 1)]
        return out

    # ---- the comparison with delta ---------------------------------------------------------------
    def delta(self, a, b):
        """delta(a, b) = (rho + 2 f) (a + b) (1 + 1e-9): W(a) < W(b) - delta(a, b) implies that every exact
        minimum-weight matcher on PyMatching's integer weights outputs class a (module docstring)."""
        return (self.rho + 2.0 * self.float_rel) * (float(a) + float(b)) * (1.0 + 1e-9)

    def strictly_lighter(self, a, b, delta=None):
        """(holds, delta used): W(a) < W(b) - delta.  W(a) inf: False.  W(b) inf and W(a) finite: True (no
        solution of class b exists, the matcher cannot output it)."""
        a, b = float(a), float(b)
        if not math.isfinite(a):
            return False, None
        if b == INF:
            return True, 0.0
        dl = self.delta(a, b) if delta is None else float(delta)
        return bool(a < b - dl), dl


def _fallback_delta(weights):
    fin = [float(w) for w in weights if math.isfinite(float(w))]
    return FALLBACK_DELTA_REL * (max(fin) if fin else 0.0)


def r44_verdict(oracle, dets, obs, pre_L, residual):
    """R4.4 for one hit at the p of the oracle.
    dets: the raw symptom s (0/1 per detector); obs: the true observable flip of the fault set;
    pre_L: the pre-decoder's own logical flip (double-precision decisions); residual: s' (0/1 per detector).
    "right" for s = obs; for s' = obs XOR pre_L.  Returns a dict with holds (True/False, or None when not
    decided), decided, reason, the four weights W_s_right, W_s_wrong, W_sp_right, W_sp_wrong, the gaps,
    the deltas used, their source, the fallback delta (information), the events and matchings."""
    obs = int(obs) & 1
    pre_L = int(pre_L) & 1
    s = oracle.class_weights(dets)
    sp = oracle.class_weights(residual)
    right_s, right_sp = obs, obs ^ pre_L
    out = {"holds": None, "decided": False, "reason": None, "obs": obs, "pre_L": pre_L,
           "right_class_s": right_s, "right_class_sp": right_sp,
           "n_events_s": s["n_events"], "n_events_sp": sp["n_events"],
           "events_s": s["events"], "events_sp": sp["events"],
           "matching_s": s["matching"], "matching_sp": sp["matching"],
           "delta_source": oracle.discretisation["delta_source"]}
    if not (s["decided"] and sp["decided"]):
        out["reason"] = "s: %s; s': %s" % (s["reason"] or "decided", sp["reason"] or "decided")
        return out
    Wsr, Wsw = s["W"][right_s], s["W"][1 - right_s]
    Wpr, Wpw = sp["W"][right_sp], sp["W"][1 - right_sp]
    fb = _fallback_delta([Wsr, Wsw, Wpr, Wpw])
    forced = None if oracle.derived_delta else fb
    c1, d1 = oracle.strictly_lighter(Wsr, Wsw, delta=forced)
    c2, d2 = oracle.strictly_lighter(Wpw, Wpr, delta=forced)
    out.update({"decided": True, "holds": bool(c1 and c2),
                "W_s_right": Wsr, "W_s_wrong": Wsw, "W_sp_right": Wpr, "W_sp_wrong": Wpw,
                "gap_s": Wsw - Wsr, "gap_sp": Wpr - Wpw,
                "s_right_strictly_lighter": c1, "sp_wrong_strictly_lighter": c2,
                "delta_s": d1, "delta_sp": d2, "delta_fallback_information": fb})
    return out


def pm_failure_verdict(oracle, dets, obs):
    """The analogue of R4.4 for PyMatching alone (F_PM, PLAN_SESION_3.md section 4): holds iff
    W(s, wrong) < W(s, right) - delta, i.e. every exact minimum-weight matcher fails on s."""
    obs = int(obs) & 1
    s = oracle.class_weights(dets)
    out = {"holds": None, "decided": bool(s["decided"]), "reason": s["reason"], "obs": obs,
           "n_events_s": s["n_events"], "events_s": s["events"], "matching_s": s["matching"],
           "delta_source": oracle.discretisation["delta_source"]}
    if not s["decided"]:
        return out
    Wr, Ww = s["W"][obs], s["W"][1 - obs]
    fb = _fallback_delta([Wr, Ww])
    c, dl = oracle.strictly_lighter(Ww, Wr, delta=None if oracle.derived_delta else fb)
    out.update({"holds": bool(c), "W_s_right": Wr, "W_s_wrong": Ww, "gap": Wr - Ww, "delta": dl,
                "delta_fallback_information": fb})
    return out


def crosscheck_pymatching(oracle, dets):
    """The dynamic programme against PyMatching's own decoding of the same symptom (information on Kaggle;
    a self-check at d = 3 and 5).  Returns a dict: decided, W, dp_class (the lighter class), gap, delta,
    pm_class, pm_weight, classes_agree (None when the gap is within delta: a tie the matcher may break
    either way), weight_agrees (|pm_weight - min W| within 3 rho min W + 2 f min W + 1e-12), and from
    decode_to_edges_array: edges_boundary_is_the_symptom, edges_parity_is_pm_class, edges_weight."""
    syn = np.ascontiguousarray(np.asarray(dets).reshape(-1), dtype=np.uint8)
    cw = oracle.class_weights(syn, with_matching=False)
    try:
        pred, w_pm = oracle.matcher.decode(syn, return_weight=True)
    except ValueError as exc:
        # 2026-11-19, after the first Kaggle run (coordinator): PyMatching finds no perfect matching (an event in a
        # component of the graph without boundary, odd parity there).  Real symptoms come from faults and always
        # have a matching; for a constructed one, the dynamic programme must agree that there is none.
        return {"decided": False, "n_events": cw["n_events"], "W": cw["W"], "pm_class": None, "pm_weight": None,
                "pm_error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                "dp_agrees_no_matching": bool(not cw["decided"] and str(cw.get("reason") or "").startswith("no matching"))}
    pm_class = int(np.asarray(pred).reshape(-1)[0])
    out = {"decided": bool(cw["decided"]), "n_events": cw["n_events"], "W": cw["W"], "pm_class": pm_class,
           "pm_weight": float(w_pm)}
    if not cw["decided"]:
        return out
    W = cw["W"]
    q = 0 if W[0] <= W[1] else 1
    wmin = W[q]
    lighter, dl = oracle.strictly_lighter(W[q], W[1 - q])
    tol = 3.0 * oracle.rho * wmin + 2.0 * oracle.float_rel * wmin + 1e-12
    out.update({"dp_class": q, "gap": W[1 - q] - W[q], "delta": dl,
                "classes_agree": (pm_class == q) if lighter else None,
                "weight_agrees": bool(abs(float(w_pm) - wmin) <= tol), "weight_tolerance": tol})
    try:
        E = np.asarray(oracle.matcher.decode_to_edges_array(syn)).reshape(-1, 2)
        par, tot, odd = oracle.graph.parity_of_edges([(int(a), int(b)) for a, b in E])
        out.update({"edges_boundary_is_the_symptom": odd == cw["events"], "edges_parity_is_pm_class": par == pm_class,
                    "edges_weight": tot, "edges_count": int(E.shape[0])})
    except Exception as exc:                                  # information only
        out["edges_error"] = "%s: %s" % (type(exc).__name__, exc)
    return out


def brute_force_class_weights(B, D):
    """Every matching enumerated (each event to another or to the boundary), for the self-checks (tiny n)."""
    n = int(B.shape[0])
    best = [INF, INF]

    def rec(rest, q, acc):
        if not rest:
            if acc < best[q]:
                best[q] = acc
            return
        i = rest[0]
        others = rest[1:]
        for a in (0, 1):
            rec(others, q ^ a, acc + B[i, a])
        for k, j in enumerate(others):
            nxt = others[:k] + others[k + 1:]
            for a in (0, 1):
                rec(nxt, q ^ a, acc + D[i, j, a])

    rec(list(range(n)), 0, 0.0)
    return best


def class_weights_of_circuit_dem_check(circ, rel_tol=1e-12):
    """The DEM rebuild against the matcher for one circuit (information for the session report)."""
    matcher, dem = _pipeline.build_matcher(circ)
    a = MatchingGraph.from_matcher(matcher, circ.num_detectors)
    b = MatchingGraph.from_dem(dem)
    res = a.compare(b, rel_tol=rel_tol)
    res["dem_rebuild_stats"] = b.stats
    return res
