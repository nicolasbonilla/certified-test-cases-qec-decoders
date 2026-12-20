# -*- coding: utf-8 -*-
"""Self-checks of exact_matching.py (R4.4 of PLAN_SESION_3.md and its analogue for F_PM), at d = 3 and d = 5,
in well under a few minutes.  Nothing from NVIDIA is used; no weight file is read.

    the graph rebuilt from the decomposed model with PyMatching 2.4's rule equals matcher.edges()
    the doubled graph: every edge joins layer a to layer a XOR (its observable parity), and flipping the parity
        of one edge flips the class of exactly the solutions that use it
    Dijkstra (boundary nodes are sinks) equals an independent Floyd-Warshall
    the dynamic programme equals a brute force over all matchings (tiny symptoms), and on a small hand-made
        graph the identity "best edge set of class c = min(W(c), W(1-c) + lightest parity-1 loop)" holds by
        enumerating every edge set
    on random symptoms with at most 12 events (d = 3 and 5): the minimum over both classes equals the weight
        of PyMatching's own matching (within the discretisation bound), its class equals PyMatching's class
        whenever the gap exceeds delta, PyMatching's edges have the symptom as boundary and its class as parity
    20 events are decided (and agree with PyMatching), 21 are "not decided"
    the bookkeeping of the R4.4 verdict and of the F_PM analogue on constructed cases
    the numbers of the discretisation bound (C, eps_edge, rho) and the integer rounding they bound
    (round 2 of the review, R1-m1) near-ties built so that PyMatching's integer weights 2 round(w C) reverse or
        tie the order of two solutions: strictly_lighter refuses them (the tie lies between delta / 2 and delta,
        so halving rho or delta would make this check fail), and whenever it accepts one the integer order agrees"""
from __future__ import annotations

import collections
import itertools
import math

import numpy as np

import circuit
import exact_matching as em

XZ = ("X", "Z")
_ORACLES = {}


def _oracle(d, basis, p):
    key = (d, basis, p)
    if key not in _ORACLES:
        c = circuit.build_circuit(d, d, basis, p=p)
        _ORACLES[key] = (em.MatchingOracle.from_circuit(c), c)
    return _ORACLES[key]


def _floyd_warshall(graph):
    """All-pairs distances of the doubled graph, boundary nodes never used as intermediate nodes."""
    N = graph.n_nodes
    dist = np.full((N, N), np.inf)
    np.fill_diagonal(dist, 0.0)
    for x in range(graph.first_boundary_node):                # arcs out of a boundary node are not used
        for y, w in graph.adj[x]:
            if w < dist[x, y]:
                dist[x, y] = w
    for k in range(graph.first_boundary_node):
        dist = np.minimum(dist, dist[:, k:k + 1] + dist[k:k + 1, :])
    return dist


def _tables_from_fw(fw, nd, events):
    n = len(events)
    B = np.empty((n, 2))
    D = np.full((n, n, 2), np.inf)
    for i, e in enumerate(events):
        B[i, 0] = fw[2 * e, 2 * nd]
        B[i, 1] = fw[2 * e, 2 * nd + 1]
        for j, f in enumerate(events):
            D[i, j, 0] = fw[2 * e, 2 * f]
            D[i, j, 1] = fw[2 * e, 2 * f + 1]
    return B, D


def _close(a, b, rel=1e-12):
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _reachable(o):
    """The detectors with a path to the boundary (either parity).  2026-11-19, after the first Kaggle run: random
    events are drawn only from these, so that every random symptom has a matching (a detector in a component of
    the graph without boundary makes PyMatching raise and the programme answer 'no matching'; real symptoms come
    from faults and never do this)."""
    nd = o.num_detectors
    return [i for i in range(nd)
            if math.isfinite(o.distances_from(i)[2 * nd]) or math.isfinite(o.distances_from(i)[2 * nd + 1])]


def _symptoms(c, n_max, count, seed, o=None):
    """Sampled symptoms with 1..n_max events, then random subsets of the same sizes of the detectors that reach
    the boundary (all detectors if no oracle is given)."""
    nd = c.num_detectors
    pool = np.arange(nd) if o is None else np.array(_reachable(o))
    out = []
    shots = np.asarray(c.compile_detector_sampler(seed=seed).sample(4000), dtype=np.uint8)
    for row in shots:
        k = int(row.sum())
        if 1 <= k <= n_max:
            out.append(row.copy())
        if len(out) >= count // 2:
            break
    rng = np.random.default_rng(seed)
    while len(out) < count:
        k = int(rng.integers(1, n_max + 1))
        row = np.zeros(nd, dtype=np.uint8)
        row[rng.choice(pool, size=k, replace=False)] = 1
        out.append(row)
    return out


# ----------------------------------------------------------------------------

def test_the_graph_rebuilt_from_the_model_is_the_matchers_graph():
    for d in (3, 5):
        for basis in XZ:
            for p in (0.006, 0.003):
                o, c = _oracle(d, basis, p)
                chk = o.dem_check
                assert chk is not None and chk["ok"], (d, basis, p, chk)
                assert chk["n_edges"][0] == chk["n_edges"][1] == o.graph.n_edges
                st = chk["dem_rebuild_stats"]
                print("INFO d=%d %s p=%g: %d edges; rebuild max relative weight difference %.3g; %d merges (%d with other "
                      "observables); components ignored (not 1 or 2 detectors): %d"
                      % (d, basis, p, o.graph.n_edges, chk["max_relative_weight_difference"], st["merges"],
                         st["merges_with_other_observables"], st["components_ignored_not_1_or_2_detectors"]))
                assert o.graph.w_min > 0.0 and all(par in (0, 1) for par in o.graph.par)
    res = em.class_weights_of_circuit_dem_check(circuit.build_circuit(3, 3, "X", p=0.006))
    assert res["ok"], res


def test_the_discretisation_bound_of_pymatching():
    assert em.NUM_DISTINCT_WEIGHTS == 2 ** 24 and em.MAX_HALF_EDGE_WEIGHT == 2 ** 24 - 1
    for d in (3, 5):
        for basis in XZ:
            o, c = _oracle(d, basis, 0.006)
            info = o.discretisation
            M = o.graph.w_max
            C = info["normalising_constant_C"]
            assert C == (2 ** 24 - 1) / M and not info["all_weights_integral"]
            eps = info["eps_edge"]
            assert 0.0 < eps < 1e-5 and eps >= 0.5 / C
            # the rounding PyMatching applies (2 * round(w * C), half away from zero for w > 0) stays inside the
            # bound for every edge (the 1e-14 only absorbs the rounding of this check's own arithmetic)
            w = np.array(o.graph.w)
            omega = 2.0 * np.floor(w * C + 0.5)
            assert (np.abs(omega / (2.0 * C) - w) <= eps * (1.0 + 1e-6) + 1e-14).all()
            assert o.rho == eps / o.graph.w_min and o.rho < 1e-5
            dl = o.delta(30.0, 31.0)
            assert 0.0 < dl < 1e-3
            print("INFO d=%d %s p=0.006: M %.6f, w_min %.6f, C %.6g, eps_edge %.3g, rho %.3g, float_rel %.3g, "
                  "delta(30, 31) %.3g (the plan's fallback would be %.3g); PyMatching %s; delta source: %s"
                  % (d, basis, M, o.graph.w_min, C, eps, o.rho, o.float_rel, dl, 1e-6 * 31.0,
                     info["pymatching_installed"], info["delta_source"]))


def test_near_ties_that_only_the_discretisation_could_flip():
    """Round 2 (R1-m1).  Hand-made graphs with C = 2^20 exactly (an unused boundary edge of detector 2 is the
    heaviest, (2^24 - 1) / 2^20, so C = (2^24 - 1) / M = 2^20 as PyMatching 2.4 computes it) and weights w = x / C
    whose products w C = x are chosen, so that the integer weights 2 round(w C) (half away from zero, as C++
    round) round one solution up and the other down.  Events [0]: solution A = the edge (0, boundary), class 0,
    one edge; solution B = (0, 1) + (1, boundary), class 1, two edges; n = 2^22, t = 2^-20."""
    n = float(2 ** 22)
    Cw = 2.0 ** 20
    M = (2.0 ** 24 - 1.0) / Cw                                  # exact: 24 bits times a power of two
    t = 2.0 ** -20

    def omega(w):
        return 2.0 * math.floor(w * Cw + 0.5)                   # w * Cw is exact (a power of two)

    def build(xA, x1, x2):
        wA, w1, w2 = xA / Cw, x1 / Cw, x2 / Cw
        g = em.MatchingGraph(3, [0, 0, 1, 2], [-1, 1, -1, -1], [0, 1, 0, 0], [wA, w1, w2, M])
        o = em.MatchingOracle(graph=g)
        assert o.discretisation["normalising_constant_C"] == Cw, o.discretisation
        cw = o.class_weights(events=[0])
        assert cw["decided"] and cw["W"][0] == wA and cw["W"][1] == w1 + w2, (cw["W"], wA, w1 + w2)
        return o, cw["W"][0], cw["W"][1], omega(wA), omega(w1) + omega(w2)

    # (1) gap below eps_edge, integer order reversed: A rounds up (x = 2n + 1/2), B's edges round down
    o, WA, WB, OA, OB = build(2 * n + 0.5, n + 0.5 - t, n + 0.5 - t)
    assert 0.0 < WB - WA < o.eps_edge, (WB - WA, o.eps_edge)
    assert OA > OB                                              # the integer matcher would output class 1
    assert o.strictly_lighter(WA, WB)[0] is False and o.strictly_lighter(WB, WA)[0] is False
    # (2) delta / 2 < gap < delta and the integer weights tie (the matcher may output either class)
    o, WA, WB, OA, OB = build(2 * n - 0.5, n + 0.5 - t, n + 0.5 - t)
    dl = o.delta(WA, WB)
    assert dl / 2.0 < WB - WA < dl, (WB - WA, dl)
    assert OA == OB, (OA, OB)
    assert o.strictly_lighter(WA, WB)[0] is False, "a tie of the integer weights was accepted as strictly lighter"
    # (3) gap just above delta: accepted, and the integer order agrees
    K = (o.rho + 2.0 * o.float_rel) * (1.0 + 1e-9)
    xA = (WB * (1.0 - K) / (1.0 + K) - 1e-10 * WB) * Cw
    o3, WA3, WB3, OA3, OB3 = build(xA, n + 0.5 - t, n + 0.5 - t)
    gap3, dl3 = WB3 - WA3, o3.delta(WA3, WB3)
    assert dl3 < gap3 < 1.01 * dl3, (gap3, dl3)
    assert o3.strictly_lighter(WA3, WB3)[0] is True and OA3 < OB3, (OA3, OB3)
    # (4) 300 draws of the fractional parts (some at the adversarial values) and of A's integer part: whenever
    # strictly_lighter says one solution is lighter, its integer weight is strictly smaller
    rng = np.random.default_rng(31)
    accepted = [0, 0]
    for _ in range(300):
        fr = [float(rng.choice([0.5, 0.5 - t, rng.random(), rng.random()])) for _k in range(3)]
        kA = int(rng.integers(-4, 4))
        o4, WA4, WB4, OA4, OB4 = build(2 * n + kA + fr[0], n + fr[1], n + fr[2])
        if o4.strictly_lighter(WA4, WB4)[0]:
            accepted[0] += 1
            assert OA4 < OB4, (kA, fr, WA4, WB4, OA4, OB4)
        if o4.strictly_lighter(WB4, WA4)[0]:
            accepted[1] += 1
            assert OB4 < OA4, (kA, fr, WA4, WB4, OA4, OB4)
    assert accepted[0] >= 20 and accepted[1] >= 10, accepted
    print("INFO near ties: eps_edge %.3g, delta %.3g at weights near 8; accepted as strictly lighter in 300 draws: "
          "class 0 %d, class 1 %d" % (o.eps_edge, dl, accepted[0], accepted[1]))


def test_the_doubled_graph_joins_the_layers_by_the_observable_parity():
    o, c = _oracle(3, "X", 0.006)
    g = o.graph
    nd = g.num_detectors
    want = collections.Counter()
    for e in range(g.n_edges):
        a_, b_ = g.u[e], (nd if g.v[e] < 0 else g.v[e])
        for layer in (0, 1):
            x, y = 2 * a_ + layer, 2 * b_ + (layer ^ g.par[e])
            want[(x, y, g.w[e])] += 1
            want[(y, x, g.w[e])] += 1
    have = collections.Counter((x, y, w) for x in range(g.n_nodes) for (y, w) in g.adj[x])
    assert have == want
    assert any(g.par) and not all(g.par)
    # flipping the parity of one edge flips the class of the solution that uses it
    checked = 0
    for e in range(g.n_edges):
        ev = [g.u[e]] if g.v[e] < 0 else sorted([g.u[e], g.v[e]])
        cw = o.class_weights(events=ev)
        q = g.par[e]
        if not (cw["W"][q] == g.w[e] and cw["W"][1 - q] > g.w[e] * (1.0 + 1e-9)):
            continue                                     # the edge alone is not the unique lightest solution
        par2 = list(g.par)
        par2[e] ^= 1
        g2 = em.MatchingGraph(nd, g.u, g.v, par2, g.w)
        o2 = em.MatchingOracle(graph=g2)
        cw2 = o2.class_weights(events=ev)
        assert cw2["W"][1 - q] == g.w[e], (e, cw2["W"], g.w[e])
        assert cw2["W"][q] >= g.w[e] * (1.0 - 1e-12), (e, cw2["W"], g.w[e])
        assert cw2["matching"][1 - q] is not None
        checked += 1
    assert checked >= 10, checked
    print("INFO parity flip checked on %d of %d edges (d = 3, X)" % (checked, g.n_edges))


def test_dijkstra_equals_floyd_warshall():
    for d, basis in ((3, "X"), (3, "Z"), (5, "X")):
        o, c = _oracle(d, basis, 0.006)
        fw = _floyd_warshall(o.graph)
        nd = o.num_detectors
        for det in range(nd):
            dj = o.distances_from(det)
            ref = fw[2 * det]
            fin = np.isfinite(ref)
            assert np.array_equal(fin, np.isfinite(dj)), (d, basis, det)
            assert np.all(np.abs(dj[fin] - ref[fin]) <= 1e-12 * np.maximum(1.0, np.abs(ref[fin]))), (d, basis, det)


def test_the_dynamic_programme_equals_brute_force_over_all_matchings():
    rng = np.random.default_rng(5)
    for d, basis in ((3, "X"), (3, "Z"), (5, "Z")):
        o, c = _oracle(d, basis, 0.006)
        nd = o.num_detectors
        fw = _floyd_warshall(o.graph)
        pool = _reachable(o)
        for trial in range(60):
            n = int(rng.integers(0, 8))
            ev = sorted(int(x) for x in rng.choice(pool, size=n, replace=False))
            cw = o.class_weights(events=ev)
            B, D = _tables_from_fw(fw, nd, ev)
            bf = em.brute_force_class_weights(B, D)
            assert cw["decided"]
            assert _close(cw["W"][0], bf[0]) and _close(cw["W"][1], bf[1]), (d, basis, ev, cw["W"], bf)
            # the reconstructed matchings have the stated weight, class and events
            for q in (0, 1):
                m = cw["matching"][q]
                if m is None:
                    assert math.isinf(cw["W"][q])
                    continue
                covered = sorted([i for (i, j, a) in m] + [j for (i, j, a) in m if j >= 0])
                assert covered == ev, (ev, m)
                assert sum(a for (i, j, a) in m) % 2 == q
                tot = 0.0
                for (i, j, a) in m:
                    dist = o.distances_from(i)
                    tot += dist[2 * nd + a] if j < 0 else min(dist[2 * j + a], o.distances_from(j)[2 * i + a])
                assert _close(tot, cw["W"][q], 1e-12), (tot, cw["W"][q])


def test_edge_sets_on_a_small_hand_made_graph():
    """Every edge set of a 4-detector graph is enumerated: the lightest correction of class c (any edge set
    whose odd-degree detectors are the events) equals min(W(c), W(1 - c) + L), L the lightest closed edge set
    of parity 1 -- the identity stated in the module's docstring."""
    rng = np.random.default_rng(11)
    nd = 4
    u = [0, 0, 1, 1, 2, 2, 3, 0, 1, 3]
    v = [-1, 1, 2, 3, -1, 3, -1, 2, -1, 0]
    for trial in range(25):
        keys = set()
        U_, V_ = [], []
        for a, b in zip(u, v):
            key = (min(a, b), max(a, b)) if b >= 0 else (a, -1)
            if key not in keys:
                keys.add(key)
                U_.append(a)
                V_.append(b)
        par = [int(x) for x in rng.integers(0, 2, size=len(U_))]
        w = [float(x) for x in rng.uniform(0.5, 3.0, size=len(U_))]
        g = em.MatchingGraph(nd, U_, V_, par, w)
        o = em.MatchingOracle(graph=g)
        best = {}
        for mask in range(1 << g.n_edges):
            odd = set()
            q = 0
            tot = 0.0
            for e in range(g.n_edges):
                if mask >> e & 1:
                    odd ^= {g.u[e]}
                    if g.v[e] >= 0:
                        odd ^= {g.v[e]}
                    q ^= g.par[e]
                    tot += g.w[e]
            k = (tuple(sorted(odd)), q)
            if tot < best.get(k, math.inf):
                best[k] = tot
        L = best.get(((), 1), math.inf)
        for n in range(nd + 1):
            for ev in itertools.combinations(range(nd), n):
                cw = o.class_weights(events=list(ev))
                for q in (0, 1):
                    edge_set = best.get((tuple(ev), q), math.inf)
                    ident = min(cw["W"][q], cw["W"][1 - q] + L)
                    assert _close(edge_set, ident, 1e-12), (trial, ev, q, edge_set, cw["W"], L)
                    assert cw["W"][q] >= edge_set - 1e-12          # the matcher's family is never lighter


def test_the_dynamic_programme_against_pymatching_on_random_symptoms():
    total = ties = 0
    for d, basis, p in ((3, "X", 0.006), (3, "Z", 0.003), (5, "X", 0.006), (5, "Z", 0.006), (5, "X", 0.003)):
        o, c = _oracle(d, basis, p)
        # a detector with no path to the boundary, if the graph has one: PyMatching finds no matching and the
        # programme must agree (2026-11-19, after the first Kaggle run)
        lonely = sorted(set(range(o.num_detectors)) - set(_reachable(o)))
        if lonely:
            row = np.zeros(o.num_detectors, dtype=np.uint8)
            row[lonely[0]] = 1
            x = em.crosscheck_pymatching(o, row)
            assert x["decided"] is False and x.get("pm_error") and x.get("dp_agrees_no_matching") is True, x
            print("INFO d=%d %s p=%s: %d detectors without a path to the boundary; PyMatching and the programme agree "
                  "that a symptom on one of them has no matching" % (d, basis, p, len(lonely)))
        for row in _symptoms(c, 12, 120, seed=20261119 + d, o=o):
            x = em.crosscheck_pymatching(o, row)
            assert x["decided"], x
            assert x["weight_agrees"], (d, basis, p, x)
            if x["classes_agree"] is None:
                ties += 1
            else:
                assert x["classes_agree"], (d, basis, p, x)
            assert x.get("edges_boundary_is_the_symptom") is True, x
            assert x.get("edges_parity_is_pm_class") is True, x
            assert x["edges_weight"] >= min(x["W"]) - x["weight_tolerance"], x
            total += 1
    print("INFO %d symptoms compared with PyMatching; %d with a gap within delta (either class allowed)" % (total, ties))
    assert total >= 500 and ties < total


def test_twenty_events_are_decided_and_twenty_one_are_not():
    o, c = _oracle(5, "X", 0.006)
    nd = o.num_detectors
    rng = np.random.default_rng(20)
    pool = _reachable(o)
    assert len(pool) >= 21, len(pool)
    row = np.zeros(nd, dtype=np.uint8)
    row[rng.choice(pool, size=20, replace=False)] = 1
    x = em.crosscheck_pymatching(o, row)
    assert x["decided"] and x["n_events"] == 20 and x["weight_agrees"], x
    assert x["classes_agree"] in (True, None), x
    row2 = row.copy()
    row2[np.flatnonzero(row == 0)[0]] = 1
    cw = o.class_weights(row2)
    assert not cw["decided"] and cw["n_events"] == 21 and "20" in cw["reason"], cw
    v = em.r44_verdict(o, row, 0, 0, row2)
    assert v["decided"] is False and v["holds"] is None, v
    v = em.pm_failure_verdict(o, row2, 0)
    assert v["decided"] is False and v["holds"] is None, v


def test_the_verdicts_on_constructed_cases():
    o, c = _oracle(5, "Z", 0.006)
    used = 0
    for row in _symptoms(c, 8, 60, seed=7):
        cw = o.class_weights(row)
        q = cw["argmin"]
        if q is None:
            continue
        lighter, dl = o.strictly_lighter(cw["W"][q], cw["W"][1 - q])
        if not lighter:
            continue
        # PyMatching alone right (obs = q); the "pre-decoder" flips the logical (pre_L = 1) and leaves the same
        # symptom: the pipeline answers 1 XOR q, wrong, and every exact matcher does so -> R4.4 holds
        v = em.r44_verdict(o, row, q, 1, row)
        assert v["decided"] and v["holds"] and v["right_class_sp"] == q ^ 1, v
        assert v["W_s_right"] == cw["W"][q] and v["W_sp_wrong"] == cw["W"][q]
        # (delta is 0 when the other class has no solution at all, e.g. events only on detectors that no
        # observable edge reaches)
        assert v["gap_s"] > v["delta_s"] >= 0 and v["gap_sp"] > v["delta_sp"] >= 0
        # pre_L = 0 and the same symptom: the pipeline is right -> R4.4 fails
        v = em.r44_verdict(o, row, q, 0, row)
        assert v["decided"] and v["holds"] is False and v["s_right_strictly_lighter"] and not v["sp_wrong_strictly_lighter"]
        # the true flip is the other class: PyMatching alone surely fails (F_PM analogue) and R4.4 fails on s
        f = em.pm_failure_verdict(o, row, q ^ 1)
        assert f["decided"] and f["holds"], f
        assert em.pm_failure_verdict(o, row, q)["holds"] is False
        v = em.r44_verdict(o, row, q ^ 1, 0, row)
        assert v["holds"] is False and not v["s_right_strictly_lighter"]
        used += 1
    assert used >= 20, used
    # an empty residual: only class 0 exists; with right = 1 the pipeline surely fails, with right = 0 it is right
    empty = np.zeros(o.num_detectors, dtype=np.uint8)
    row = _symptoms(c, 4, 4, seed=3)[0]
    cw = o.class_weights(row)
    q = cw["argmin"]
    if q is not None and o.strictly_lighter(cw["W"][q], cw["W"][1 - q])[0]:
        assert em.r44_verdict(o, row, q, q ^ 1, empty)["holds"] is True
        assert em.r44_verdict(o, row, q, q, empty)["holds"] is False
    # an infinite wrong class counts as strictly heavier; an infinite right class is never strictly lighter
    assert o.strictly_lighter(1.0, math.inf) == (True, 0.0)
    assert o.strictly_lighter(math.inf, 1.0)[0] is False
