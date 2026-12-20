# -*- coding: utf-8 -*-
"""Self-checks of search_multi.py and confirm_hits.py (session 2), at d = 3 and d = 5, with small
synthetic networks.  Nothing from NVIDIA is used and the session's weight files are not read.
They run in step 01 of vm/run_session2.sh, before the search, in well under a few minutes:

    the plan's numbers are the code's numbers (budgets, seeds, sizes, path finder, family B, the prior
        count 24,152 of PLAN_SESION_2.md section 5, the rows and hits of the file for NVIDIA's module)
    Dijkstra is exact (against Bellman-Ford) and its paths are logical operators
    at uniform weights the path finder returns logicals with as many edges as Stim's own shortest
        graph-like logical (d = 3 and 5; whether that is d is printed, not asserted); mapped to
        mechanisms, their XOR has an empty symptom and flips the observable, by the model AND by
        fault injection; path 1 is the exact path (a logical, counted toward the paths, never repeated)
    family A: subsets of size 4, then 3, then 2 of each path, distinct sets of the right sizes
    dedup and budgets of a stream; duplicates are neither evaluated nor counted
    family B: every mutation is one of the allowed moves; the neighbours share a detector
    the score s and the record by a second implementation
    hit classification on a constructed case
    a whole search: plan order, budgets respected, unused budget not moved, every set once
    exact resume after interruptions (same candidates, same order, same results, none twice); a
        family cut by a stop keeps its statistics (family C: the number of pairs, the fractions)
    the budget guard (cap of rule 3, prior evaluations, resume, --restart, a changed ledger)
    the cap is reported as reached when the budgets fill it without a further batch
    evaluations lost to a crash stay counted; a lost ledger with a kept checkpoint is refused
    family B cut inside a step: its budget is used exactly
    stop rule 2 stops the search before anything is evaluated
    hits found by a network built to fail, written for NVIDIA's module, and confirmed on a fake
        dump in reference_dump.py's format (and a real difference there is caught); a p without a
        finished case of NVIDIA's module and an absent file of the dump give "incomplete", never
        "no hit holds" and never a real difference"""
from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import tempfile

import numpy as np
import stim

import circuit
import confirm_hits
import encode
import model
import pipeline
import search_multi as sm
from _util import read_json, sha256_file, unpack_bits

XZ = ("X", "Z")
BUDGETS = {"A": {"X": 40, "Z": 40}, "B": {"X": 30, "Z": 30}, "C": {"X": 25, "Z": 25}}
CAP = sum(BUDGETS[f][b] for f in BUDGETS for b in XZ)                # 190


def _random_net(seed=7, hidden=6, scale=0.7, bias=-0.6):
    """Two layers.  The presence channels have weight 0 and the hidden bias is 0, so on the zero
    syndrome every logit equals bias < 0 (stop rule 2 holds); detection events fire some decisions."""
    rng = np.random.default_rng(seed)
    W1 = np.zeros((hidden, 4, 3, 3, 3))
    W1[:, :2] = rng.normal(0.0, scale, size=(hidden, 2, 3, 3, 3))
    W2 = rng.normal(0.0, scale, size=(4, hidden, 3, 3, 3))
    return model.Net.from_arrays([(W1, np.zeros(hidden)), (W2, np.full(4, float(bias)))])


def _always_z_net():
    """Logit +1 on channel 0 everywhere, also on the zero syndrome: violates stop rule 2."""
    return model.Net.from_arrays([(np.zeros((4, 4, 3, 3, 3)), np.array([1.0, -1.0, -1.0, -1.0]))])


def _event_z_net():
    """At d = T = 3: as soon as the network sees one detection event, a Z correction on every data
    qubit in every round (channel 0 >= gelu(1) - 0.5 > 0.3 everywhere); nothing on the zero syndrome.
    In X memory pre_L becomes T*d mod 2 = 1 and the residual is the syndrome itself, so the pipeline
    is wrong wherever PyMatching alone is right: hits by construction, rule 2 respected."""
    W1 = np.zeros((1, 4, 3, 3, 3))
    W1[0, 0] = 1.0
    W1[0, 1] = 1.0
    W2 = np.zeros((4, 1, 3, 3, 3))
    W2[0, 0] = 1.0
    return model.Net.from_arrays([(W1, np.zeros(1)), (W2, np.array([-0.5, -1.0, -1.0, -1.0]))])


def _cfg(out, **kw):
    base = dict(d=3, T=3, ps=[0.006, 0.003], bases=list(XZ), out=out, tag="t", prior_evaluations=0,
                budgets=json.loads(json.dumps(BUDGETS)), cap=CAP, b_seeds=4, b_steps=8, a_max_paths=40,
                a_max_runs=400, batch=7, checkpoint_min=0.0, margin=0.05, lp_mode="fp16", lp_bias="separate",
                two_path_sample=20, nvidia_min_rows=8)
    base.update(kw)
    return sm.make_config(**base)


def _tmp():
    return tempfile.mkdtemp(prefix="ideaA_search_test_")


def _bellman_ford(graph, w):
    inf = float("inf")
    dist = [inf] * graph.n_nodes
    dist[graph.src] = 0.0
    arcs = [(x, y, e) for x in range(graph.n_nodes) for (y, e) in graph.adj[x]]
    for _ in range(graph.n_nodes):
        changed = False
        for x, y, e in arcs:
            if dist[x] + w[e] < dist[y]:
                dist[y] = dist[x] + w[e]
                changed = True
        if not changed:
            break
    return dist[graph.dst]


def _walk_is_logical(g, walk):
    sym = set()
    par = 0
    for e in walk:
        for k in g["keys"][e][0]:
            sym ^= {k}
        par ^= int(g["par"][e])
    return (not sym) and par == 1


# ----------------------------------------------------------------------------

def test_the_plan_is_what_the_code_runs():
    assert sm.RULE3_CAP == 500000
    assert sm.PLAN_BUDGETS == {"A": {"X": 150000, "Z": 150000}, "B": {"X": 75000, "Z": 75000},
                               "C": {"X": 25000, "Z": 25000}}
    assert sum(sm.PLAN_BUDGETS[f][b] for f in sm.FAMILIES for b in XZ) == sm.RULE3_CAP
    assert sm.FAMILIES == ("A", "B", "C") and sm.A_SIZES == (4, 3, 2) and (sm.MIN_SIZE, sm.MAX_SIZE) == (2, 4)
    cfg = sm.make_config()
    assert (cfg["d"], cfg["T"], cfg["ps"], cfg["bases"]) == (9, 9, [0.006, 0.003], ["X", "Z"])
    seeds = dict(((f, b), sm.seed_of(cfg, f, b)) for f in sm.FAMILIES for b in XZ)
    assert seeds == {("A", "X"): 20261117, ("A", "Z"): 20261118, ("B", "X"): 20261127, ("B", "Z"): 20261128,
                     ("C", "X"): 20261137, ("C", "Z"): 20261138}
    assert cfg["a_graph_p"] == 0.006 and cfg["a_perturbation"] == 0.05 and cfg["a_rel_tol"] == 1e-9
    assert cfg["a_max_paths"] == 2000 and cfg["a_max_runs"] == 20000
    assert cfg["b_seeds"] == 500 and cfg["b_steps"] == 150 and sm.B_MAX_TRIES == 64
    # PLAN_SESION_2.md section 5: D1 (23,797 single faults of session 1 at d = 9 + 355 of its d = 3 code
    # exercise) and the file for NVIDIA's module (at least 256 rows, at most 2,000 distinct hits per basis)
    assert sm.PLAN_PRIOR_EVALUATIONS == 24152 == 23797 + 355 and cfg["prior_evaluations"] == 24152
    assert cfg["nvidia_min_rows"] == 256 and cfg["nvidia_max_hits"] == 2000
    assert sm.PLAN_MARGIN_FAST_D9 == 0.01438
    assert sm.differences_from_plan(cfg) == []
    assert sm.validate_config(cfg) == 500000
    assert sm.differences_from_plan(_cfg("x")) != []
    assert "prior_evaluations" in sm.differences_from_plan(sm.make_config(prior_evaluations=0))
    assert "24,152" in sm.READINGS_AND_PRECISIONS and "section 5" in sm.READINGS_AND_PRECISIONS


def test_dijkstra_is_exact_and_gives_logical_operators():
    rng = np.random.default_rng(3)
    for basis in XZ:
        c = circuit.build_circuit(3, 3, basis, p=0.006)
        g = sm.matcher_graph(pipeline.build_matcher(c)[0], c.num_detectors)
        graph = sm.DoubledGraph(c.num_detectors, g["u"], g["v"], g["par"])
        for trial in range(6):
            w = (g["w"] * (1.0 + (rng.random(len(g["w"])) if trial else 0.0))).tolist()
            dist, walk = sm.shortest_path(graph, w)
            bf = _bellman_ford(graph, w)
            assert abs(dist - bf) <= 1e-9 * bf, (basis, trial, dist, bf)
            assert abs(math.fsum(w[e] for e in walk) - dist) <= 1e-9 * dist
            assert _walk_is_logical(g, walk), (basis, trial, walk)


def test_paths_are_minimum_logicals_at_uniform_weights():
    for d in (3, 5):
        for basis in XZ:
            cfg = sm.make_config(d=d, T=d, ps=[0.006], bases=[basis])
            st = sm.BasisState(cfg, basis)
            g = sm.matcher_graph(st.matchers[0.006], st.ndet)
            graph = sm.DoubledGraph(st.ndet, g["u"], g["v"], g["par"])
            stim_len = st.circuits[0.006].detector_error_model(
                decompose_errors=True, approximate_disjoint_errors=True).shortest_graphlike_error(
                ignore_ungraphlike_errors=True).num_errors
            fm = sm.find_min_paths(graph, np.ones(len(g["w"])), seed=11, max_paths=30, max_runs=300,
                                   perturbation=0.05, rel_tol=1e-9)
            # the path finder against Stim's own shortest graph-like logical (the code's check); whether
            # that length is d is a property of NVIDIA's CNOT order, reported here and not asserted
            assert fm["w_min"] == stim_len, (d, basis, fm["w_min"], stim_len)
            assert fm["paths"] and all(len(p) == stim_len for p in fm["paths"])
            print("INFO d=%d basis %s: shortest graph-like logical (Stim) %d errors; equal to d: %s"
                  % (d, basis, stim_len, stim_len == d))
            assert all(_walk_is_logical(g, p) for p in fm["paths"])
            # PLAN_SESION_2.md section 5, family A (round 4): path 1 is the exact path of the plain Dijkstra, a
            # logical; the distinct paths below show that no run added it a second time
            assert fm["paths"][0] == fm["exact_path"] and fm["path_1_is_the_exact_path"], (d, basis)
            assert _walk_is_logical(g, fm["exact_path"]), (d, basis)
            assert len(set(tuple(sorted(p)) for p in fm["paths"])) == len(fm["paths"])
            kept, counts = sm.map_paths_to_mechanisms(fm["paths"], g["keys"], st.key_to_mechs, st.probs[0.006])
            assert kept, (d, basis, counts)
            for mechs in kept:
                dd, oo = circuit.symptom_xor(st.ref, mechs)
                assert not dd.any() and int(oo[0]) == 1
            # the same, by fault injection (path 2 of circuit.py)
            assert circuit.verify_two_paths(st.circuits[0.006], st.ref, kept[:6], injector=st.injector()) == len(kept[:6])
            # real weights: every kept path has exactly the minimum weight; the exact path is a logical of
            # the same graph, so it has at least as many edges as Stim's shortest graph-like logical (a
            # property of graphs, asserted); whether it has at least d edges is again a property of
            # NVIDIA's CNOT order: printed, not asserted (round 3, R1-R1-r2-01 / R2-R2-r2-4)
            fr = sm.find_min_paths(graph, g["w"], seed=12, max_paths=20, max_runs=200, perturbation=0.05, rel_tol=1e-9)
            assert fr["exact_path_edges"] >= stim_len, (d, basis, fr["exact_path_edges"], stim_len)
            print("INFO d=%d basis %s: exact path at the real weights has %d edges; at least d: %s"
                  % (d, basis, fr["exact_path_edges"], fr["exact_path_edges"] >= d))
            for p in fr["paths"]:
                assert abs(math.fsum(g["w"][e] for e in p) - fr["w_min"]) <= 1e-9 * fr["w_min"]
                assert _walk_is_logical(g, p)
            # the same at the real weights: path 1 is the exact path, a logical, not repeated by any run
            assert fr["paths"][0] == fr["exact_path"] and fr["path_1_is_the_exact_path"], (d, basis)
            assert _walk_is_logical(g, fr["exact_path"]), (d, basis)
            assert len(set(tuple(sorted(p)) for p in fr["paths"])) == len(fr["paths"]), (d, basis)
            # path 1 counts toward the number of paths: with room for one path, no randomised run is made
            f1 = sm.find_min_paths(graph, g["w"], seed=12, max_paths=1, max_runs=200, perturbation=0.05, rel_tol=1e-9)
            assert f1["paths"] == [f1["exact_path"]] and f1["runs"] == 0 and f1["stopped_because"] == "max_paths", (
                d, basis, f1["runs"], f1["stopped_because"])


def test_family_a_subsets_are_distinct_sets_of_the_right_sizes():
    paths = [[5, 1, 9, 3, 7], [1, 5, 2, 8, 4], [10, 11]]
    stats = {"paths_reached": 0}
    for k in sm.A_SIZES:
        stats["subsets_enumerated_size_%d" % (k,)] = 0
    seq = list(sm.family_a_stream(paths, stats))
    want = []
    for p in paths:
        for k in (4, 3, 2):
            want += [tuple(sorted(c)) for c in itertools.combinations(p, k)]
    assert seq == want
    assert [len(s) for s in seq[:25]] == [4] * 5 + [3] * 10 + [2] * 10
    assert all(2 <= len(s) <= 4 and len(set(s)) == len(s) and list(s) == sorted(s) for s in seq)
    assert stats["subsets_enumerated_size_4"] == 10 and stats["subsets_enumerated_size_3"] == 20
    assert stats["subsets_enumerated_size_2"] == 21 and stats["paths_reached"] == 3
    assert len(seq) - len(set(seq)) == 1                       # {1, 5} comes from both paths


def test_dedup_and_budget_of_a_stream():
    out = _tmp()
    try:
        budgets = {"A": {"X": 6, "Z": 0}, "B": {"X": 0, "Z": 0}, "C": {"X": 3, "Z": 0}}
        cfg = _cfg(out, bases=["X"], budgets=budgets, cap=9)
        s = sm.Search(_random_net(), cfg, {"X": sm.BasisState(cfg, "X")}, "fingerprint-of-the-test")
        s.ledger = sm.Ledger(os.path.join(out, "ledger.json"), "test", 9, 0)
        stats = {"duplicates_skipped": 0}
        stream = [(0, 1), (0, 2), (0, 1), (1, 2), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5)]
        assert s.run_stream("X", "A", iter(stream), stats) == "budget used"
        store = s.stores["X"]
        assert store.count["A"] == 6 and stats["duplicates_skipped"] == 2
        assert [store.key(r) for r in range(6)] == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4)]
        stats_c = {"duplicates_skipped": 0}
        end = s.run_stream("X", "C", iter([(0, 1), (5, 6), (1, 3), (6, 7), (7, 8), (8, 9)]), stats_c)
        assert end == "budget used" and store.count["C"] == 3 and stats_c["duplicates_skipped"] == 2
        assert [store.key(r) for r in range(6, 9)] == [(5, 6), (6, 7), (7, 8)]
        assert s.ledger.started == 9 and s.ledger.allowance() == 0
        try:
            s.ledger.start(1)
        except AssertionError:
            pass
        else:
            raise AssertionError("the ledger accepted an evaluation beyond the cap")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_mutations_stay_inside_the_allowed_moves():
    cfg = sm.make_config(d=3, T=3, ps=[0.006], bases=["X"])
    st = sm.BasisState(cfg, "X")

    def shares(a, b):
        return bool(set(st.ref.dets[a]) & set(st.ref.dets[b]))

    for m in range(0, st.n_mech, 13):
        assert st.neighbors(m) == [i for i in range(st.n_mech) if i != m and shares(i, m)]
    rng = np.random.default_rng(5)
    moves = set()
    for trial in range(600):
        size = 2 + trial % 3
        F = tuple(sorted(int(x) for x in rng.choice(st.n_mech, size=size, replace=False)))
        G, mv = sm.propose_mutation(rng, F, st.neighbors)
        if G is None:
            continue
        moves.add(mv)
        assert list(G) == sorted(set(G)) and 2 <= len(G) <= 4 and G != F
        if mv == "remove":
            assert len(F) > 2 and len(G) == len(F) - 1 and set(G) < set(F)
        elif mv == "add":
            assert len(F) < 4 and len(G) == len(F) + 1 and set(F) < set(G)
            new = (set(G) - set(F)).pop()
            assert any(shares(new, m) for m in F)
        else:
            assert mv == "replace" and len(G) == len(F)
            gone, new = set(F) - set(G), set(G) - set(F)
            assert len(gone) == 1 and len(new) == 1 and shares(gone.pop(), new.pop())
    assert moves == {"replace", "add", "remove"}
    a = [sm.propose_mutation(np.random.default_rng([1, 2]), (3, 7), st.neighbors) for _ in range(2)]
    assert a[0] == a[1]                                          # the same generator gives the same move


def test_score_and_record_by_a_second_implementation():
    net = _random_net()
    cfg = sm.make_config(d=3, T=3, ps=[0.006, 0.003], bases=list(XZ))
    rng = np.random.default_rng(9)
    for basis in XZ:
        st = sm.BasisState(cfg, basis)
        sets = [tuple(sorted(int(x) for x in rng.choice(st.n_mech, size=2 + k % 3, replace=False))) for k in range(24)]
        res = sm.evaluate_sets(net, st, sets, 5)
        dets, obs = st.dets_obs(sets)
        out = pipeline.run_network(net, dets, 3, 3, basis, mode="f64", batch=5)      # the same blocks of shots
        decm = encode.decision_voxel_mask(3, 3, basis)
        for r, s in enumerate(sets):
            d1, o1 = circuit.symptom_xor(st.ref, list(s))
            assert np.array_equal(d1, dets[r]) and int(o1[0]) == int(obs[r]) == int(res["obs"][r])
            x = encode.encode(dets[r:r + 1], 3, 3, basis)[0]
            bits = unpack_bits(out["dec_packed"][r:r + 1], 4 * 3 * 9)[0].reshape(4, 3, 3, 3)
            n_off = 0
            for c, t, i, j in itertools.product(range(4), range(3), range(3), range(3)):
                if bits[c, t, i, j] and decm[c, t, i, j] and x[0, t, i, j] == 0 and x[1, t, i, j] == 0:
                    n_off += 1
            s_hand = n_off + int(out["residual"][r].sum()) - int(dets[r].sum())
            assert int(res["n_off"][r]) == n_off and int(res["score"][r]) == s_hand
            assert int(res["sym_w"][r]) == int(dets[r].sum()) and int(res["res_w"][r]) == int(out["residual"][r].sum())
            assert np.array_equal(res["dec"][r], out["dec_packed"][r]) and float(res["margin"][r]) == float(out["margin_dec"][r])
            for j, p in enumerate(st.ps):
                assert int(res["base"][r, j]) == int(pipeline.pm_decode(st.matchers[p], dets[r:r + 1])[0])
                fin = int(out["pre_L"][r]) ^ int(pipeline.pm_decode(st.matchers[p], out["residual"][r:r + 1])[0])
                assert int(res["fin"][r, j]) == fin


def test_hit_classification_on_a_constructed_case():
    obs = np.array([0, 0, 1, 1, 0], dtype=np.uint8)
    base = np.array([[0, 0], [1, 1], [1, 0], [0, 0], [0, 1]], dtype=np.uint8)
    fin = np.array([[1, 0], [1, 0], [1, 1], [1, 1], [0, 0]], dtype=np.uint8)
    f = sm.classify(obs, base, fin)
    assert f["hit"].tolist() == [True, False, False, False, False]
    assert f["hit_p"].tolist() == [[True, False], [False, False], [False, False], [False, False], [False, False]]
    assert f["both"].tolist() == [False, True, False, False, False]
    assert f["both_p"].tolist() == [[False, False], [True, False], [False, False], [False, False], [False, False]]
    # PyMatching alone is wrong in 0 + 2 + 1 + 2 + 1 = 6 (row, p) cells, on 4 of the 5 rows
    assert int((~f["base_ok"]).sum()) == 6
    assert int((~f["base_ok"]).any(axis=1).sum()) == 4


def test_a_whole_search_respects_the_plan_order_and_the_budgets():
    out = _tmp()
    try:
        budgets = {"A": {"X": 10000, "Z": 10000}, "B": {"X": 30, "Z": 30}, "C": {"X": 25, "Z": 25}}
        cfg = _cfg(out, budgets=budgets, cap=20110)
        code, s = sm.run_search(_random_net(), cfg)
        assert code in (sm.EXIT_OK, sm.EXIT_HITS), code
        assert s["finished"] and not s["cap_reached"] and not s["numbers_as_planned"]
        for b in XZ:
            fa, fb, fc = (s["families"][f][b] for f in sm.FAMILIES)
            assert 0 < fa["evaluated"] < 10000 and fa["end"] == "candidates exhausted" and fa["unused"] > 0
            assert fb["evaluated"] <= 30 and fb["stats"]["seeds"] == min(4, fa["evaluated"])
            assert fc["evaluated"] == 25                         # A's unused budget was not moved to C
            assert fc["stats"]["pairs_sharing_a_detector"] > 25
            assert s["path_finder"][b]["path_1_is_the_exact_path"] is True      # PLAN section 5, family A
        with np.load(os.path.join(out, "t_checkpoint.npz"), allow_pickle=False) as z:
            for b in XZ:
                st = sm.BasisState(cfg, b)
                mem = z[b + "_members"]
                fam = z[b + "_family"]
                keys = [tuple(int(x) for x in m if x >= 0) for m in mem]
                assert len(set(keys)) == len(keys)
                assert all(2 <= len(k) <= 4 and list(k) == sorted(set(k)) for k in keys)
                assert np.all(np.diff(fam) >= 0)                 # A, then B, then C
                for k, f in zip(keys, fam):
                    if int(f) == 2:
                        assert set(st.ref.dets[k[0]]) & set(st.ref.dets[k[1]])
        led = read_json(os.path.join(out, "t_rule3_ledger.json"))
        assert led["evaluations_started"] == s["evaluated_total"] == sum(
            s["families"][f][b]["evaluated"] for f in sm.FAMILIES for b in XZ)
        assert os.path.isfile(os.path.join(out, "t_SUMMARY.txt"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_exact_resume_after_interruptions():
    net = _random_net()
    o1, o2 = _tmp(), _tmp()
    try:
        code1, s1 = sm.run_search(net, _cfg(o1))
        assert s1["finished"]

        def ev(f, b):
            return int(s1["families"][f][b]["evaluated"])

        # three interruptions: in the middle of family A (X), of family B (X) and near the end (C, Z)
        t1 = max(1, ev("A", "X") // 2)
        t2 = ev("A", "X") + ev("A", "Z") + max(1, ev("B", "X") // 2)
        t3 = int(s1["evaluated_total"]) - 3
        cuts = [t1, t2 - t1, t3 - t2]
        assert all(c > 0 for c in cuts) and ev("B", "X") >= 2 and ev("C", "Z") >= 4, (cuts, s1["families"])
        for k in cuts:
            code, s = sm.run_search(net, _cfg(o2, stop_after=k))
            assert not s["finished"] and str(s["stop_reason"]).startswith("debug stop"), s["stop_reason"]
            assert code in (sm.EXIT_NOT_FINISHED, sm.EXIT_HITS)
        # the last cut stopped family C, basis Z, inside: its summary still gives the number of pairs
        # and the fractions covered (PLAN section 1, family C), and says how it ended (round 3, R1-R1-r2-02)
        fcz = s["families"]["C"]["Z"]
        assert not fcz["done"] and str(fcz["end"]).startswith("stopped: debug stop"), fcz
        assert fcz["stats"]["pairs_sharing_a_detector"] > 0 and "fraction_of_pairs_evaluated" in fcz["stats"], fcz
        code2, s2 = sm.run_search(net, _cfg(o2))
        assert s2["finished"] and code2 == code1
        assert s2["evaluated_total"] == s1["evaluated_total"]
        assert json.dumps(s1["families"], sort_keys=True) == json.dumps(s2["families"], sort_keys=True)
        with np.load(os.path.join(o1, "t_checkpoint.npz"), allow_pickle=False) as z1, \
                np.load(os.path.join(o2, "t_checkpoint.npz"), allow_pickle=False) as z2:
            assert sorted(z1.files) == sorted(z2.files)
            for key in z1.files:
                if key == "meta_json":
                    continue
                a, b = z1[key], z2[key]
                if key.endswith("_margin") or key.endswith("_max_dec"):
                    assert a.shape == b.shape and np.allclose(a, b, rtol=0.0, atol=1e-12), key
                else:
                    assert np.array_equal(a, b), key
        # no candidate evaluated twice: the evaluations started equal the candidates stored
        assert read_json(os.path.join(o2, "t_rule3_ledger.json"))["evaluations_started"] == s2["evaluated_total"]
    finally:
        shutil.rmtree(o1, ignore_errors=True)
        shutil.rmtree(o2, ignore_errors=True)


def test_the_budget_guard_of_rule_3():
    net = _random_net()
    out = _tmp()
    try:
        try:
            sm.validate_config(_cfg(out, cap=100))
        except ValueError:
            pass
        else:
            raise AssertionError("budgets above the cap were accepted")
        cfg = _cfg(out, prior_evaluations=CAP - 30)
        code, s = sm.run_search(net, cfg)
        assert s["cap_reached"] and s["finished"] and s["evaluated_total"] == 30
        ledger = os.path.join(out, "t_rule3_ledger.json")
        assert read_json(ledger)["evaluations_started"] == 30
        code, s = sm.run_search(net, cfg)                                    # a resume: nothing more
        assert s["evaluated_total"] == 30 and read_json(ledger)["evaluations_started"] == 30
        code, s = sm.run_search(net, _cfg(out, prior_evaluations=CAP - 30, restart=True))   # a restart: nothing
        assert s["evaluated_total"] == 0 and s["cap_reached"] and read_json(ledger)["evaluations_started"] == 30
        code, s = sm.run_search(net, _cfg(out, prior_evaluations=0))         # another cap: refused
        assert code == sm.EXIT_USAGE and read_json(ledger)["evaluations_started"] == 30
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_the_cap_is_reported_when_the_budgets_fill_it():
    """The families end normally exactly at the cap (no further batch asks the ledger): the summary
    must still say that the cap of rule 3 is reached."""
    net = _random_net()
    o1, o2 = _tmp(), _tmp()
    try:
        code1, s1 = sm.run_search(net, _cfg(o1))
        tot = int(s1["evaluated_total"])
        assert 0 < tot <= CAP
        code2, s2 = sm.run_search(net, _cfg(o2, prior_evaluations=CAP - tot))
        assert s2["evaluated_total"] == tot and s2["stop_reason"] is None, (s2["evaluated_total"], tot, s2["stop_reason"])
        assert s2["cap_reached"] and s2["finished"] and s2["ledger"]["allowance_left"] == 0
    finally:
        shutil.rmtree(o1, ignore_errors=True)
        shutil.rmtree(o2, ignore_errors=True)


def test_the_ledger_and_the_checkpoint_after_a_crash():
    """Evaluations started and lost before a checkpoint stay counted; a ledger lost while the
    checkpoint is kept makes the program refuse to start."""
    net = _random_net()
    out = _tmp()
    try:
        code, s = sm.run_search(net, _cfg(out, stop_after=20))
        assert not s["finished"] and s["evaluated_total"] == 20, (s["finished"], s["evaluated_total"])
        ledger = os.path.join(out, "t_rule3_ledger.json")
        assert read_json(ledger)["evaluations_started"] == 20
        # a simulated crash: 5 evaluations started (written to the ledger), never stored
        sm.Ledger(ledger, net.sha256, CAP, 0).start(5)
        code, s = sm.run_search(net, _cfg(out))
        assert s["finished"], s["stop_reason"]
        started = read_json(ledger)["evaluations_started"]
        assert started == s["evaluated_total"] + 5 and started <= CAP, (started, s["evaluated_total"])
        # the ledger lost, the checkpoint kept: refused, nothing evaluated
        os.replace(ledger, ledger + ".lost")
        code, s = sm.run_search(net, _cfg(out))
        assert code == sm.EXIT_USAGE and "ledger" in str(s.get("error")), (code, s.get("error"))
        assert s.get("evaluated_in_this_run") in (None, 0)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_family_b_stops_inside_a_step_at_its_budget():
    """Family B with a budget smaller than one step of proposals: the budget is used exactly."""
    out = _tmp()
    try:
        budgets = {"A": {"X": 40, "Z": 0}, "B": {"X": 3, "Z": 0}, "C": {"X": 0, "Z": 0}}
        cfg = _cfg(out, bases=["X"], budgets=budgets, cap=43, b_seeds=20, b_steps=8, two_path_sample=0)
        code, s = sm.run_search(_random_net(), cfg)
        fb = s["families"]["B"]["X"]
        assert fb["end"] == "budget used" and fb["evaluated"] == 3, (fb["end"], fb["evaluated"])
        assert s["ledger"]["evaluations_started"] == s["evaluated_total"]
        st = fb["stats"]
        print("INFO family B, budget 3, %d chains: the cut inside a step %s"
              % (st["seeds"], ("ran at step %s" % (st["truncated_at_step"],)) if "truncated_at_step" in st else "did not run"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_stop_rule_2_stops_the_search_before_anything():
    out = _tmp()
    try:
        code, s = sm.run_search(_always_z_net(), _cfg(out))
        assert code == sm.EXIT_RULE2 and s["rule2_violated"]
        assert not os.path.exists(os.path.join(out, "t_checkpoint.npz"))
        assert not os.path.exists(os.path.join(out, "t_rule3_ledger.json"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _fake_hits_dump(root, net, cfg, hits_npz, flip=False):
    """A dump in the format of reference_dump.py --shots-file, my own pipeline playing NVIDIA:
    fp64 = my double precision, the two 16-bit runs and the two unmodified runs = my fp16
    emulation.  flip: one decision of the compiled 16-bit run flipped far from the threshold
    (consistently: residual, pre_L, prediction and logit follow it)."""
    with np.load(hits_npz, allow_pickle=False) as z:
        bases = [str(b) for b in np.asarray(z["bases"]).tolist()]
        rows = dict((b, (np.asarray(z["dets_" + b]).astype(np.uint8), np.asarray(z["obs_" + b]).reshape(-1)))
                    for b in bases)
    d, T = int(cfg["d"]), int(cfg["T"])
    nvox = 4 * T * d * d
    cases = []
    for p in cfg["ps"]:
        case = "fast_d%d_T%d_p%.4f" % (d, T, p)
        cdir = os.path.join(root, case)
        os.makedirs(cdir)
        noise = circuit.noise_from_single_p(p)
        info = {"case": case, "distance": d, "n_rounds": T, "p": p, "noise_model": noise, "bases": {},
                "runner_unmodified": {"compile1": {"status": "ok", "method": "launcher", "compile_reported_on": True},
                                      "compile0": {"status": "ok", "method": "launcher", "compile_reported_on": False}}}
        for b in bases:
            dets, obs = rows[b]
            n = len(dets)
            bdir = os.path.join(cdir, b)
            os.makedirs(bdir)
            text = circuit.circuit_text(d, T, b, noise)
            with open(os.path.join(bdir, "circuit_nvidia_raw.txt"), "w", encoding="utf-8") as f:
                f.write(text)
            matcher = pipeline.build_matcher(stim.Circuit(text))[0]
            base = pipeline.pm_decode(matcher, dets)
            np.save(os.path.join(bdir, "dets.npy"), dets)
            np.save(os.path.join(bdir, "obs.npy"), obs.reshape(n, 1))
            np.save(os.path.join(bdir, "pm_baseline_pred.npy"), base.reshape(n, 1))
            np.save(os.path.join(bdir, "trainX_all.npy"), encode.encode(dets, d, T, b))
            zero = np.zeros((1, dets.shape[1]), dtype=np.uint8)
            variants, dep_out = {}, {}
            for name, mode, ldt, ltxt, dep in (("fp64", "f64", np.float64, "torch.float64", False),
                                               ("asshipped", "fp16", np.float16, "torch.float16", True),
                                               ("asshipped_nocompile", "fp16", np.float16, "torch.float16", True)):
                o = pipeline.run_pipeline(net, matcher, dets, d, T, b, mode=mode, keep_logits=n)
                a = pipeline.run_pipeline(net, matcher, zero, d, T, b, mode=mode, keep_logits=1)
                dec, res, pre, pm, fin, lg = (o["dec_packed"], o["residual"], o["pre_L"], o["pm_residual"], o["final"],
                                              o["logits"].copy())
                if flip and name == "asshipped" and b == bases[0]:
                    bits = unpack_bits(dec, nvox).reshape(n, 4, T, d, d)
                    assert bits[0, 0, 1, 1, 1] == 1
                    bits[0, 0, 1, 1, 1] = 0
                    lg[0, 0, 1, 1, 1] = -lg[0, 0, 1, 1, 1]
                    pre, res = pipeline.postprocess(dets, bits, d, T, b)
                    pm = pipeline.pm_decode(matcher, res)
                    fin = pre ^ pm
                    dec = np.packbits(bits.reshape(n, -1), axis=1)
                vd = os.path.join(bdir, name)
                os.makedirs(vd)
                for fn, arr in (("decisions_packed.npy", dec), ("residual.npy", res), ("preL.npy", pre),
                                ("pm_residual_pred.npy", pm), ("final_pred.npy", fin),
                                ("logits_first.npy", lg.astype(ldt)), ("aux_decisions_packed.npy", a["dec_packed"]),
                                ("aux_residual.npy", a["residual"]), ("aux_preL.npy", a["pre_L"]),
                                ("aux_pm_residual_pred.npy", a["pm_residual"]), ("aux_final_pred.npy", a["final"]),
                                ("aux_logits.npy", a["logits"].astype(ldt))):
                    np.save(os.path.join(vd, fn), arr)
                variants[name] = {"status": "ok", "n_shots": n, "n_aux": 1, "logits_dtype": ltxt,
                                  "deployed_arithmetic": dep,
                                  "torch_compile_confirmed": True if name == "asshipped" else None}
                dep_out[name] = (fin, res)
            info["bases"][b] = {"variants": variants}
            for tag, name in (("compile1", "asshipped"), ("compile0", "asshipped_nocompile")):
                rdir = os.path.join(cdir, "runner_unmodified_" + tag)
                os.makedirs(rdir, exist_ok=True)
                fin, res = dep_out[name]
                np.save(os.path.join(rdir, "%s_observables.npy" % (b,)), obs.reshape(n, 1))
                np.save(os.path.join(rdir, "%s_pymatching_predictions.npy" % (b,)), base.reshape(n, 1))
                np.save(os.path.join(rdir, "%s_ising_decoding_pymatching_predictions.npy" % (b,)),
                        fin.astype(np.int64).reshape(n, 1))
                np.save(os.path.join(rdir, "%s_predecoder_residual_detectors.npy" % (b,)), res.astype(np.int32))
        with open(os.path.join(cdir, "case.json"), "w", encoding="utf-8") as f:
            json.dump(info, f)
        cases.append(case)
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": cases, "shots_file": hits_npz, "shots_file_sha256": sha256_file(hits_npz),
                   "deployed_tier": "complete"}, f)
    return root


def test_hits_are_found_written_and_confirmed():
    net = _event_z_net()
    out = _tmp()
    try:
        cfg = _cfg(out)
        code, s = sm.run_search(net, cfg)                       # stop rule 2 is checked and holds
        assert code == sm.EXIT_HITS and s["hits_total"] > 0 and s["bases"]["X"]["hits_any_p"] > 0, (code, s["hits_total"])
        assert not s["rule2_violated"]
        with np.load(os.path.join(out, "t_checkpoint.npz"), allow_pickle=False) as z:
            for b in XZ:
                st = sm.BasisState(cfg, b)
                sets = [tuple(int(x) for x in m if x >= 0) for m in z[b + "_members"]]
                dets, obs = st.dets_obs(sets)
                for j, p in enumerate(st.ps):
                    o = pipeline.run_pipeline(net, st.matchers[p], dets, 3, 3, b, mode="f64")
                    base = pipeline.pm_decode(st.matchers[p], dets)
                    want = (o["final"] != obs) & (base == obs)
                    got = (z[b + "_fin"][:, j] != z[b + "_obs"]) & (z[b + "_base"][:, j] == z[b + "_obs"])
                    assert np.array_equal(want, got), (b, p)
        npz = os.path.join(out, "t_hits_for_nvidia.npz")
        meta = read_json(os.path.join(out, "t_hits_for_nvidia.json"))
        assert meta["file_sha256"] == sha256_file(npz) and "X" in meta["bases"]
        with np.load(npz, allow_pickle=False) as hz:
            for b in meta["bases"]:
                st = sm.BasisState(cfg, b)
                mem = dict((it["record"], tuple(it["members"])) for it in meta["rows"][b])
                assert hz["dets_" + b].shape == (meta["n_rows"], st.ndet)
                for r in range(meta["n_rows"]):
                    dd, oo = st.dets_obs([mem[int(hz["row_record_" + b][r])]])
                    assert np.array_equal(dd[0], hz["dets_" + b][r]) and int(oo[0]) == int(hz["obs_" + b][r, 0])
        # confirmation on a fake dump: every hit of basis X holds in all four as-shipped runs
        dump = _fake_hits_dump(os.path.join(out, "dump"), net, cfg, npz)
        code, S = confirm_hits.confirm(net, dump, npz, os.path.join(out, "confirm"), 0.05, lp_mode="fp16",
                                       lp_bias="separate", hits_json=os.path.join(out, "t_hits_for_nvidia.json"),
                                       ps=cfg["ps"])
        assert code == confirm_hits.EXIT_CONFIRMED and not S["hard"] and not S["errors"], (
            code, S["hard"], S["errors"], S["incomplete"])
        assert S["hits_confirmed_as_shipped"] >= 1
        # round 3: a p of the search that NVIDIA's module did not finish (step 04 cut by its time limit)
        # makes the comparison incomplete, and no hit is then "does not hold" (R2-R2-r2-1)
        man_path = os.path.join(dump, "MANIFEST.json")
        man = read_json(man_path)
        man["cases"] = man["cases"][1:]                         # the case of p = 0.006 is not listed
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(man, f)
        code, S = confirm_hits.confirm(net, dump, npz, os.path.join(out, "confirm3"), 0.05, lp_mode="fp16",
                                       lp_bias="separate", ps=cfg["ps"])
        assert code in (confirm_hits.EXIT_CONFIRMED, confirm_hits.EXIT_INCOMPLETE), (code, S["hard"], S["errors"])
        assert not S["hard"] and not S["errors"], (S["hard"], S["errors"])
        assert any("no finished case of NVIDIA's module at p=0.006" in t for t in S["incomplete"]), S["incomplete"]
        assert all(it["confirmed_as_shipped_at_some_p"] is not False for v in S["hits"].values() for it in v)
        # a file of the dump that is absent (a run of NVIDIA's that did not finish) is incomplete, not a
        # real difference (R2-R2-r2-2)
        os.remove(os.path.join(dump, man["cases"][0], "X", "trainX_all.npy"))
        code, S = confirm_hits.confirm(net, dump, npz, os.path.join(out, "confirm4"), 0.05, lp_mode="fp16",
                                       lp_bias="separate", ps=cfg["ps"])
        assert code in (confirm_hits.EXIT_CONFIRMED, confirm_hits.EXIT_INCOMPLETE), (code, S["hard"], S["errors"])
        assert not S["hard"] and not S["errors"], (S["hard"], S["errors"])
        assert any("trainX_all.npy" in t and "did not finish" in t for t in S["incomplete"]), S["incomplete"]
        assert all(it["confirmed_as_shipped_at_some_p"] is None for it in S["hits"]["X"])
        # a decision of NVIDIA's 16-bit run that differs far from the threshold is a real difference
        dump2 = _fake_hits_dump(os.path.join(out, "dump2"), net, cfg, npz, flip=True)
        code, S = confirm_hits.confirm(net, dump2, npz, os.path.join(out, "confirm2"), 0.05, lp_mode="fp16",
                                       lp_bias="separate")
        assert code == confirm_hits.EXIT_ERROR and any("REAL DIFFERENCE" in t for t in S["hard"]), S["hard"]
    finally:
        shutil.rmtree(out, ignore_errors=True)
