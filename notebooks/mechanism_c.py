#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mechanism_c.py -- analysis C (PLAN_ANALISIS_C.md): what the Fast pre-decoder DID on the candidates that sessions 5B
and 6 already evaluated and that are subsets of the one minimum-weight logical path per basis ("path 1").

NO NETWORK IS EVALUATED: no weight file is read, no forward pass is made, nothing is counted in the ledger of rule 3,
NVIDIA's code is not downloaded.  The script reads the thresholded outputs that the searches stored (packed bits, the
screen's), the stored records, and the edge weights of the PyMatching graphs that the project's own code builds.

Inputs (all private): the code dataset (src/ is imported, vm/setup.sh installs stim and pymatching) and the outputs
of the notebooks ideaa-session-6 and ideaa-session-5b (ideaA_large_outputs/session6.tar, session5b.tar).

Output: /kaggle/working/ideaA_mechanism_c_small.tar.gz  (MECHANISM_C_SUMMARY.txt, mechanism_c_summary.json, one
table of candidates per data set) and MECHANISM_C_STATUS.txt.
"""
import collections
import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

INPUT = "/kaggle/input"
OUT = "/kaggle/working"
RES = os.path.join(OUT, "mechanism_c")
T0 = time.time()
LINES = []                                   # the text summary
SUMMARY = {"datasets": {}, "notes": []}
PS = (0.006, 0.003)                          # order of the stored per-p fields (search4.PLAN_PS)
C_GRID = [round(0.55 + 0.1 * k, 2) for k in range(30)]          # 0.55 ... 3.45 (no ties with unit weights)

DATASETS = [    # (name, tar, tag, d, path file pattern, max size of a candidate)
    ("s6_d17", "session6.tar", "s6_fast_d17", 17, "s6_fast_d17_path1.json", 8),
    ("s5b_d17", "session5b.tar", "s5b_fast_d17", 17, "s5b_fast_d17_%s_paths.json", 4),
    ("s5b_d13", "session5b.tar", "s5b_fast_d13", 13, "s5b_fast_d13_%s_paths.json", 4),
    ("s5b_d21", "session5b.tar", "s5b_fast_d21", 21, "s5b_fast_d21_%s_paths.json", 4),
]


def say(text=""):
    print("[mechanism_c +%7.1fs] %s" % (time.time() - T0, text), flush=True)


def out(text=""):
    LINES.append(text)
    say(text)


def find_file(name):
    hits = []
    for folder, dirs, files in os.walk(INPUT):
        if name in files:
            hits.append(os.path.join(folder, name))
    return hits


def find_code():
    for folder, dirs, files in os.walk(INPUT):
        if folder[len(INPUT):].count(os.sep) > 6:
            dirs[:] = []
            continue
        if ("REGLAS_DE_PARADA.md" in files and os.path.isfile(os.path.join(folder, "vm", "setup.sh"))
                and os.path.isfile(os.path.join(folder, "src", "search4.py"))):
            return folder
    return None


def extract(tar_path, dest, wanted):
    """Extracts from the tar the members whose base name satisfies wanted(); returns {base name: path}."""
    os.makedirs(dest, exist_ok=True)
    got = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            if not wanted(base):
                continue
            target = os.path.join(dest, base)
            src = tf.extractfile(m)
            with open(target, "wb") as f:
                shutil.copyfileobj(src, f)
            got[base] = target
    return got


# ----------------------------------------------------------------------------------------------------------------
# the line: nodes 0 and n are the boundaries, nodes 1..n-1 the detectors of the path, edge i joins node i and i+1
# ----------------------------------------------------------------------------------------------------------------

def ends_of(bits):
    """Interior nodes at which the string 'bits' (tuple of 0/1 per edge) ends."""
    n = len(bits)
    return tuple(k for k in range(1, n) if bits[k - 1] != bits[k])


def runs_of(bits):
    """Maximal runs of ones: list of (first edge, last edge)."""
    runs, i, n = [], 0, len(bits)
    while i < n:
        if bits[i]:
            j = i
            while j + 1 < n and bits[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def lm_string(f, w, c):
    """The string r (0/1 per edge) that minimises  sum_i w_i [r_i != f_i] + c * (interior ends of r)."""
    n = len(f)
    c0 = w[0] * (1 if f[0] else 0)
    c1 = w[0] * (0 if f[0] else 1)
    back = []
    for i in range(1, n):
        if c0 <= c1 + c:
            n0, b0 = c0, 0
        else:
            n0, b0 = c1 + c, 1
        if c1 <= c0 + c:
            n1, b1 = c1, 1
        else:
            n1, b1 = c0 + c, 0
        back.append((b0, b1))
        c0 = n0 + w[i] * (1 if f[i] else 0)
        c1 = n1 + w[i] * (0 if f[i] else 1)
    r = [0] * n
    r[n - 1] = 0 if c0 <= c1 else 1
    for i in range(n - 1, 0, -1):
        r[i - 1] = back[i - 1][r[i]]
    return tuple(r)


def local_rule(f, g, L, kb):
    """Fill every interior gap of at most g edges; then extend to a boundary every run that starts at most kb
    edges from it; then correct (remove) every run of at most L edges that touches no boundary."""
    n = len(f)
    r = list(f)
    rs = runs_of(r)
    for a, b in zip(rs[:-1], rs[1:]):
        gap = b[0] - a[1] - 1
        if 1 <= gap <= g:
            for i in range(a[1] + 1, b[0]):
                r[i] = 1
    rs = runs_of(r)
    if rs:
        if 1 <= rs[0][0] <= kb:
            for i in range(0, rs[0][0]):
                r[i] = 1
        if 1 <= n - 1 - rs[-1][1] <= kb:
            for i in range(rs[-1][1] + 1, n):
                r[i] = 1
    for a, b in runs_of(r):
        if a > 0 and b < n - 1 and (b - a + 1) <= L:
            for i in range(a, b + 1):
                r[i] = 0
    return tuple(r)


def greedy_nn(f, dmax, db, order, bnd_rank):
    """Model (c): the detection events (ends of f) are paired greedily, nearest first.  At every step the links
    considered are those between two consecutive FREE events at most dmax edges apart and, for the first and the
    last free event, the link to its boundary if at most db edges away; the shortest link is taken (ties: a link to
    a boundary after the others when bnd_rank = 1; then the lowest position when order = 'asc', the highest when
    'desc'), its edges are corrected and its events are no longer free.  Returns the string left, R."""
    n = len(f)
    free = set(ends_of(f))
    r = list(f)
    sgn = 1 if order == "asc" else -1
    while True:
        fl = sorted(free)
        best = None
        for a, b in zip(fl[:-1], fl[1:]):
            dist = b - a
            if dist <= dmax:
                k = (dist, 0, sgn * a, a, b)
                if best is None or k < best:
                    best = k
        if fl:
            if fl[0] <= db:
                k = (fl[0], bnd_rank, sgn * 0, 0, fl[0])
                if best is None or k < best:
                    best = k
            if n - fl[-1] <= db:
                k = (n - fl[-1], bnd_rank, sgn * fl[-1], fl[-1], n)
                if best is None or k < best:
                    best = k
        if best is None:
            break
        a, b = best[3], best[4]
        for i in range(a, b):
            r[i] ^= 1
        free.discard(a)
        free.discard(b)
    return tuple(r)


NN_VARIANTS = [(dmax, db, order, bnd_rank) for dmax in (1, 2, 3) for db in (0, 1, 2) for order in ("asc", "desc")
               for bnd_rank in (0, 1)]
NN_SCORE = {}                    # (data set, basis) -> {variant: Counter}
PATHS = {}                       # (data set, basis) -> {"n": edges, "W": weights at p = 0.006, "path": mechanisms}


def cap(x, m=4):
    return x if x < m else m


# ----------------------------------------------------------------------------------------------------------------
# one data set
# ----------------------------------------------------------------------------------------------------------------

def analyse(name, tag, d, files, path_pattern, max_size, states):
    import numpy as np
    import encode
    import pipeline
    import search4 as S4
    from _util import unpack_bits

    T = d
    info = {"name": name, "tag": tag, "d": d, "bases": {}}
    SUMMARY["datasets"][name] = info
    out("")
    out("=" * 110)
    out("DATA SET %s (tag %s, d = T = %d)" % (name, tag, d))
    ckpt = files.get("%s_checkpoint.npz" % (tag,))
    if ckpt is None:
        out("  no checkpoint file %s_checkpoint.npz in the stored outputs: skipped" % (tag,))
        info["skipped"] = "no checkpoint"
        return
    z = np.load(ckpt, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    table_rows = []
    for basis in ("X", "Z"):
        bi = {}
        info["bases"][basis] = bi
        # ---- path 1
        pf = files.get(path_pattern % (basis,) if "%s" in path_pattern else path_pattern)
        if pf is None:
            out("  basis %s: no path file: skipped" % (basis,))
            bi["skipped"] = "no path file"
            continue
        pj = json.load(open(pf, "r", encoding="utf-8"))
        if "kept" in pj:
            path = [int(m) for m in pj["kept"][0]["mechanisms"]]
            if not pj.get("path_1_is_the_exact_path", True):
                out("  basis %s: NOTE path_1_is_the_exact_path is false in the stored file" % (basis,))
        else:
            path = [int(m) for m in pj[basis]["mechanisms"]]
        n_edges = len(path)
        # ---- the state of this (d, basis): circuits, mechanisms, matchers (the project's own code; no network)
        key = (d, basis)
        if key not in states:
            t1 = time.time()
            if any(k0[0] != d for k0 in states):
                states.clear()                               # the states of one distance at a time (memory)
            states[key] = S4.build_state(d, T, basis)
            say("  built the state of d = %d, basis %s in %.0f s" % (d, basis, time.time() - t1))
        st = states[key]
        if [float(p) for p in st.ps] != [float(p) for p in PS]:
            raise RuntimeError("the state's values of p are %r, this script assumes %r" % (st.ps, PS))
        edge_dets = [tuple(int(x) for x in st.ref.dets[m]) for m in path]
        edge_obs = [int(st.obsv[m]) for m in path]
        nodes = []
        ok_chain = True
        for i, ds in enumerate(edge_dets):
            if i == 0:
                if len(ds) != 1:
                    ok_chain = False
                    break
                nodes.append(ds[0])
            elif len(ds) == 2:
                if nodes[-1] not in ds:
                    ok_chain = False
                    break
                nodes.append(ds[0] if ds[1] == nodes[-1] else ds[1])
            elif len(ds) == 1 and i == n_edges - 1 and ds[0] == nodes[-1]:
                pass
            else:
                ok_chain = False
                break
        if not ok_chain or len(nodes) != n_edges - 1:
            out("  basis %s: path 1 is not a simple chain from boundary to boundary in the undecomposed model "
                "(edge detectors %r): skipped" % (basis, edge_dets))
            bi["skipped"] = "path 1 is not a simple chain"
            continue
        node_of = dict((det, k + 1) for k, det in enumerate(nodes))
        edge_key = dict(((frozenset(ds), ob), i) for i, (ds, ob) in enumerate(zip(edge_dets, edge_obs)))
        lay = st.layout
        rounds = sorted(set(int(lay["round"][x]) for x in nodes))
        # ---- edge weights of the matching graphs
        W = {}
        for p in PS:
            wmap = {}
            for a, b, attr in st.matchers[p].edges():
                k2 = frozenset([int(a)]) if b is None else frozenset([int(a), int(b)])
                wv = float(attr["weight"])
                if k2 not in wmap or wv < wmap[k2]:
                    wmap[k2] = wv
            try:
                W[p] = [wmap[frozenset(ds)] for ds in edge_dets]
            except KeyError as exc:
                out("  basis %s p=%g: an edge of path 1 is not an edge of the matching graph (%r): skipped" % (basis, p, exc))
                W = None
                break
        if W is None:
            bi["skipped"] = "an edge of path 1 is not in the matching graph"
            continue
        bi["path"] = path
        bi["rounds_of_its_detectors"] = rounds
        bi["edge_flips_observable"] = edge_obs
        bi["edge_weights"] = dict(("%g" % p, W[p]) for p in PS)
        bi["path_weight"] = dict(("%g" % p, sum(W[p])) for p in PS)
        out("  basis %s: path 1 has %d edges, detectors of round(s) %s; observable on edge(s) %s; weight %.6f (p=0.006), %.6f (p=0.003)"
            % (basis, n_edges, rounds, [i for i, o in enumerate(edge_obs) if o], sum(W[0.006]), sum(W[0.003])))
        out("           edge weights at p=0.006: %s" % (" ".join("%.3f" % x for x in W[0.006]),))
        # ---- the stored candidates that are subsets of path 1
        n = int(meta["n"][basis])
        members = z[basis + "_members"][:n]
        pset = dict((m, i) for i, m in enumerate(path))
        rows = []
        for r in range(n):
            ms = [int(x) for x in members[r] if int(x) >= 0]
            if ms and all(m in pset for m in ms):
                rows.append(r)
        bi["candidates_stored"] = n
        bi["subsets_of_path_1"] = len(rows)
        out("  basis %s: %d stored candidates, %d of them subsets of path 1" % (basis, n, len(rows)))
        if not rows:
            continue
        sets = [tuple(sorted(int(x) for x in members[r] if int(x) >= 0)) for r in rows]
        keys_all = np.zeros(n, dtype=np.uint64)
        for r, s in zip(rows, sets):
            keys_all[r] = S4.digest64(basis, s)
        searchdir = os.path.dirname(ckpt)
        try:
            bits, present = S4.load_decisions(searchdir, tag, basis, keys_all, st.nbytes)
        except Exception as exc:
            out("  basis %s: the stored decisions could not be read (%r): skipped" % (basis, exc))
            bi["skipped"] = "decisions not readable"
            continue
        have = [r for r in rows if present[r]]
        bi["with_stored_decisions"] = len(have)
        if len(have) != len(rows):
            out("  basis %s: NOTE %d of the %d subsets have no stored decisions" % (basis, len(rows) - len(have), len(rows)))
        res_w = z[basis + "_res_w"][:n]
        pre_L = z[basis + "_pre_L"][:n]
        obs = z[basis + "_obs"][:n]
        fin = z[basis + "_fin"][:n]
        base = z[basis + "_base"][:n]
        flags = z[basis + "_flags"][:n]
        mask = encode.decision_voxel_mask(d, T, basis)
        ndet = st.ndet
        vox_eff = {}

        def effects(vlist):
            new = [v for v in vlist if v not in vox_eff]
            for lo in range(0, len(new), 256):
                part = new[lo:lo + 256]
                dec1 = np.zeros((len(part), 4, T, d, d), dtype=np.uint8)
                for k, (c, t, i, j) in enumerate(part):
                    dec1[k, c, t, i, j] = 1
                pl, rs = pipeline.postprocess(np.zeros((len(part), ndet), dtype=np.uint8), dec1, d, T, basis)
                for k, v in enumerate(part):
                    vox_eff[v] = (frozenset(int(x) for x in np.flatnonzero(rs[k])), int(pl[k]))

        cnt = collections.Counter()
        crit = collections.Counter()
        gap_tab = collections.Counter()
        run_tab = collections.Counter()
        bnd_tab = collections.Counter()
        lm_score = dict(((v, c), collections.Counter()) for v in ("unit", "weights") for c in C_GRID)
        lr_score = dict(((g, L, kb), collections.Counter()) for g in range(0, 5) for L in range(0, 5) for kb in range(0, 4))
        nn_score = dict((v, collections.Counter()) for v in NN_VARIANTS)
        NN_SCORE[(name, basis)] = nn_score
        PATHS[(name, basis)] = {"n": n_edges, "W": list(W[0.006]), "path": list(path), "d": d}
        gap_ctx = collections.Counter()          # (gap length, run on its left, run on its right, what was done)
        run_ctx = collections.Counter()          # (run length, gap on its left, gap on its right, what was done)
        link_tab = collections.Counter()         # lengths of the corrected stretches (events or boundary joined)
        left_tab = collections.Counter()         # events left: distance to the nearest other event of the syndrome
        r_shape = collections.Counter()          # the string left on the candidates where the pipeline is wrong
        unit_w = [1.0] * n_edges
        mean_w = sum(W[0.006]) / n_edges
        rel_w = [x / mean_w for x in W[0.006]]
        others_seen = collections.Counter()
        examples = []
        CH = 1024
        for lo in range(0, len(have), CH):
            part = have[lo:lo + CH]
            dec = unpack_bits(bits[part], st.nvox).reshape(len(part), 4, T, d, d)
            psets = [tuple(sorted(int(x) for x in members[r] if int(x) >= 0)) for r in part]
            dets = np.zeros((len(part), ndet), dtype=np.uint8)
            for k, s in enumerate(psets):
                for m in s:
                    dets[k] ^= st.sym[m]
            pl, rs = pipeline.postprocess(dets, dec, d, T, basis)
            decm = dec & mask[None].astype(np.uint8)
            on = [np.argwhere(decm[k]) for k in range(len(part))]
            effects(sorted(set(tuple(int(x) for x in v) for a in on for v in a)))
            for k, r in enumerate(part):
                F = [0] * n_edges
                for m in psets[k]:
                    F[pset[m]] = 1
                F = tuple(F)
                size = sum(F)
                cnt["candidates"] += 1
                cnt["size %d" % size] += 1
                stored_res = int(res_w[r])
                stored_pre = int(pre_L[r])
                my_res = set(int(x) for x in np.flatnonzero(rs[k]))
                if len(my_res) != stored_res or int(pl[k]) != stored_pre:
                    cnt["stored record differs from the stored bits (residual weight or frame)"] += 1
                    cnt["... of which re-evaluated in double precision"] += int(bool(int(flags[r]) & 1))
                C = [0] * n_edges
                other = []
                for v in on[k]:
                    v = tuple(int(x) for x in v)
                    e = edge_key.get(vox_eff[v])
                    if e is None:
                        other.append(v)
                    else:
                        C[e] ^= 1
                R = tuple(a ^ b for a, b in zip(F, C))
                pred_nodes = set(nodes[kk - 1] for kk in ends_of(R))
                consistent = (not other) and (pred_nodes == my_res)
                res_nodes = sorted(node_of[x] for x in my_res if x in node_of)
                res_off = len([x for x in my_res if x not in node_of])
                wrong = [int(int(fin[r][j]) != int(obs[r])) for j in range(len(PS))]
                pm_wrong = [int(int(base[r][j]) != int(obs[r])) for j in range(len(PS))]
                cnt["pipeline wrong at p=0.006"] += wrong[0]
                cnt["PyMatching alone wrong at some p"] += int(any(pm_wrong))
                if other:
                    cnt["with an accepted proposal that is not the correction of a path edge"] += 1
                    for v in other:
                        kind = ("Z data correction", "X data correction", "X measurement flip", "Z measurement flip")[v[0]]
                        others_seen["%s @round %d" % (kind, v[1])] += 1
                if consistent:
                    cnt["consistent (only corrections of path edges; residual = ends of F xor C)"] += 1
                    cnt["consistent, size %d" % size] += 1
                    for j, p in enumerate(PS):
                        wR = sum(W[p][i] for i in range(n_edges) if R[i])
                        heavy = wR > 0.5 * sum(W[p])
                        crit[("p=%g" % p, "R heavier than half" if heavy else "R lighter than half",
                              "pipeline wrong" if wrong[j] else "pipeline right")] += 1
                    # local behaviour (on consistent candidates)
                    fr = runs_of(F)
                    for a, b in zip(fr[:-1], fr[1:]):
                        g = b[0] - a[1] - 1
                        filled = sum(C[i] for i in range(a[1] + 1, b[0]))
                        gap_tab[(g, "filled" if filled == g else ("untouched" if filled == 0 else "partly"))] += 1
                    for a, b in fr:
                        L = b - a + 1
                        rem = sum(C[i] for i in range(a, b + 1))
                        touches = (a == 0) or (b == n_edges - 1)
                        run_tab[(L, "boundary" if touches else "interior",
                                 "corrected" if rem == L else ("kept" if rem == 0 else "partly"))] += 1
                    # context of every gap and of every run (lengths capped at 4; 0 = the boundary is next)
                    for idx, (a, b) in enumerate(zip(fr[:-1], fr[1:])):
                        g = b[0] - a[1] - 1
                        filled = sum(C[i] for i in range(a[1] + 1, b[0]))
                        gap_ctx[(cap(g), cap(a[1] - a[0] + 1), cap(b[1] - b[0] + 1),
                                 "filled" if filled == g else ("untouched" if filled == 0 else "partly"))] += 1
                    for idx, (a, b) in enumerate(fr):
                        L = b - a + 1
                        gl = (a - fr[idx - 1][1] - 1) if idx > 0 else (a if a > 0 else 0)
                        gr = (fr[idx + 1][0] - b - 1) if idx + 1 < len(fr) else ((n_edges - 1 - b) if b < n_edges - 1 else 0)
                        rem = sum(C[i] for i in range(a, b + 1))
                        run_ctx[(cap(L), "B" if a == 0 else cap(gl), "B" if b == n_edges - 1 else cap(gr),
                                 "corrected" if rem == L else ("kept" if rem == 0 else "partly"))] += 1
                    for a, b in runs_of(C):
                        link_tab[(b - a + 1, "to a boundary" if (a == 0 or b == n_edges - 1) else "between two events")] += 1
                    evs = ends_of(F)
                    for x in ends_of(R):
                        others = [abs(x - y) for y in evs if y != x]
                        left_tab[cap(min(others), 6) if others else 0] += 1
                    if wrong[0]:
                        rr = runs_of(R)
                        if len(rr) == 1 and (rr[0][0] == 0 or rr[0][1] == n_edges - 1):
                            r_shape[("one run from a boundary", rr[0][1] - rr[0][0] + 1)] += 1
                        else:
                            r_shape[("other", sum(R))] += 1
                    if fr:
                        k0 = fr[0][0]
                        if k0 >= 1:
                            f0 = sum(C[i] for i in range(0, k0))
                            bnd_tab[("start", k0, "extended" if f0 == k0 else ("not" if f0 == 0 else "partly"))] += 1
                        k1 = n_edges - 1 - fr[-1][1]
                        if k1 >= 1:
                            f1 = sum(C[i] for i in range(fr[-1][1] + 1, n_edges))
                            bnd_tab[("end", k1, "extended" if f1 == k1 else ("not" if f1 == 0 else "partly"))] += 1
                # models, scored on every candidate with stored decisions
                heavy_true = None
                for (variant, c), sc in lm_score.items():
                    Rm = lm_string(F, unit_w if variant == "unit" else rel_w, c)
                    wRm = sum(W[0.006][i] for i in range(n_edges) if Rm[i])
                    pred_wrong = int(wRm > 0.5 * sum(W[0.006]))
                    sc["n"] += 1
                    sc["same string as observed (consistent candidates)"] += int(consistent and Rm == R)
                    sc["TP" if (pred_wrong and wrong[0]) else "FP" if pred_wrong else "FN" if wrong[0] else "TN"] += 1
                for v, sc in nn_score.items():
                    Rm = greedy_nn(F, v[0], v[1], v[2], v[3])
                    wRm = sum(W[0.006][i] for i in range(n_edges) if Rm[i])
                    pred_wrong = int(wRm > 0.5 * sum(W[0.006]))
                    sc["n"] += 1
                    sc["consistent"] += int(consistent)
                    sc["same string as observed (consistent candidates)"] += int(consistent and Rm == R)
                    sc["TP" if (pred_wrong and wrong[0]) else "FP" if pred_wrong else "FN" if wrong[0] else "TN"] += 1
                    if consistent:
                        sc["cTP" if (pred_wrong and wrong[0]) else "cFP" if pred_wrong else "cFN" if wrong[0] else "cTN"] += 1
                for (g, L, kb), sc in lr_score.items():
                    Rm = local_rule(F, g, L, kb)
                    wRm = sum(W[0.006][i] for i in range(n_edges) if Rm[i])
                    pred_wrong = int(wRm > 0.5 * sum(W[0.006]))
                    sc["n"] += 1
                    sc["same string as observed (consistent candidates)"] += int(consistent and Rm == R)
                    sc["TP" if (pred_wrong and wrong[0]) else "FP" if pred_wrong else "FN" if wrong[0] else "TN"] += 1
                table_rows.append([basis, int(r), size, " ".join(str(i) for i in range(n_edges) if F[i]),
                                   " ".join(str(x) for x in ends_of(F)), " ".join(str(i) for i in range(n_edges) if C[i]),
                                   len(other), " ".join(str(i) for i in range(n_edges) if R[i]),
                                   " ".join(str(x) for x in res_nodes), res_off, int(pl[k]), int(obs[r]),
                                   wrong[0], wrong[1], int(consistent), stored_res, stored_pre, int(flags[r])])
                if wrong[0] and len(examples) < 12 and size == min(8, max_size) - 2:
                    examples.append({"basis": basis, "record": int(r), "F": [i for i in range(n_edges) if F[i]],
                                     "C": [i for i in range(n_edges) if C[i]], "other": [list(v) for v in other],
                                     "residual_nodes": res_nodes, "frame": int(pl[k]), "obs": int(obs[r])})
            say("    %s basis %s: %d of %d" % (name, basis, min(lo + CH, len(have)), len(have)))
        # ---- report of this basis
        bi["counts"] = dict(cnt)
        out("  basis %s, counts:" % (basis,))
        for k2, v2 in sorted(cnt.items()):
            out("      %-88s %d" % (k2, v2))
        out("  basis %s, THE CRITERION on the consistent candidates (the pipeline is wrong exactly when R = F xor C is heavier than half the path):" % (basis,))
        for k2, v2 in sorted(crit.items()):
            out("      %-12s %-22s %-16s %d" % (k2 + (v2,)))
        bi["criterion"] = dict(("; ".join(k2), v2) for k2, v2 in crit.items())
        out("  basis %s, gaps between two runs of faults (length: filled / partly / untouched):" % (basis,))
        for g in sorted(set(k2[0] for k2 in gap_tab)):
            out("      gap of %2d: filled %6d   partly %6d   untouched %6d"
                % (g, gap_tab[(g, "filled")], gap_tab[(g, "partly")], gap_tab[(g, "untouched")]))
        bi["gaps"] = dict(("%d %s" % k2, v2) for k2, v2 in gap_tab.items())
        out("  basis %s, runs of faults (length, touching a boundary or not: corrected / partly / kept):" % (basis,))
        for L, where in sorted(set((k2[0], k2[1]) for k2 in run_tab)):
            out("      run of %2d, %-8s: corrected %6d   partly %6d   kept %6d"
                % (L, where, run_tab[(L, where, "corrected")], run_tab[(L, where, "partly")], run_tab[(L, where, "kept")]))
        bi["runs"] = dict(("%d %s %s" % k2, v2) for k2, v2 in run_tab.items())
        out("  basis %s, first/last run at k edges from a boundary (extended to it / partly / not):" % (basis,))
        for side, k3 in sorted(set((k2[0], k2[1]) for k2 in bnd_tab)):
            out("      %-5s k = %2d: extended %6d   partly %6d   not %6d"
                % (side, k3, bnd_tab[(side, k3, "extended")], bnd_tab[(side, k3, "partly")], bnd_tab[(side, k3, "not")]))
        bi["boundary"] = dict(("%s %d %s" % k2, v2) for k2, v2 in bnd_tab.items())
        out("  basis %s, accepted proposals that are not corrections of a path edge (kind @round: count): %s"
            % (basis, dict(others_seen.most_common(12))))
        bi["other_proposals"] = dict(others_seen)
        out("  basis %s, model (a): R minimises corrections + c x interior ends   [variant, c: same string / TP FP FN TN]" % (basis,))
        best = None
        for (variant, c) in sorted(lm_score):
            sc = lm_score[(variant, c)]
            line = "      %-7s c = %.2f: same string %6d of %6d; wrong predicted and wrong %5d, predicted only %5d, missed %5d, right and right %6d" \
                   % (variant, c, sc["same string as observed (consistent candidates)"], sc["n"], sc["TP"], sc["FP"], sc["FN"], sc["TN"])
            out(line)
            keyb = (sc["FP"] + sc["FN"], -sc["same string as observed (consistent candidates)"])
            if best is None or keyb < best[0]:
                best = (keyb, variant, c)
        bi["model_a"] = dict(("%s c=%.2f" % k2, dict(v2)) for k2, v2 in lm_score.items())
        bi["model_a_best_by_outcome_errors"] = {"variant": best[1], "c": best[2]}
        out("  basis %s, model (b): fill gaps <= g, extend to a boundary runs at <= kb edges, then correct interior runs <= L   [the 12 with fewest outcome errors]" % (basis,))
        ranked = sorted(lr_score.items(), key=lambda kv: (kv[1]["FP"] + kv[1]["FN"], -kv[1]["same string as observed (consistent candidates)"]))
        for (g, L, kb), sc in ranked[:12]:
            out("      g = %d, L = %d, kb = %d: same string %6d of %6d; wrong predicted and wrong %5d, predicted only %5d, missed %5d, right and right %6d"
                % (g, L, kb, sc["same string as observed (consistent candidates)"], sc["n"], sc["TP"], sc["FP"], sc["FN"], sc["TN"]))
        bi["model_b"] = dict(("g=%d L=%d kb=%d" % k2, dict(v2)) for k2, v2 in lr_score.items())
        out("  basis %s, model (c): greedy pairing of the nearest events (links of at most dmax edges; to a boundary at most db; ties: order, boundary last when rank = 1)   [all 36]" % (basis,))
        for v in sorted(nn_score, key=lambda v: (nn_score[v]["FP"] + nn_score[v]["FN"], -nn_score[v]["same string as observed (consistent candidates)"])):
            sc = nn_score[v]
            out("      dmax = %d, db = %d, %-4s, rank %d: same string %6d of %6d consistent; wrong predicted and wrong %5d, predicted only %5d, missed %5d, right and right %6d   (on the consistent ones: %d, %d, %d, %d)"
                % (v[0], v[1], v[2], v[3], sc["same string as observed (consistent candidates)"], sc["consistent"],
                   sc["TP"], sc["FP"], sc["FN"], sc["TN"], sc["cTP"], sc["cFP"], sc["cFN"], sc["cTN"]))
        bi["model_c"] = dict(("dmax=%d db=%d %s rank=%d" % v, dict(sc)) for v, sc in nn_score.items())
        out("  basis %s, a gap by its length and the runs on its two sides (lengths capped at 4): filled / partly / untouched" % (basis,))
        for key3 in sorted(set(k2[:3] for k2 in gap_ctx)):
            out("      gap %d between runs %d and %d: filled %6d   partly %6d   untouched %6d"
                % (key3 + (gap_ctx[key3 + ("filled",)], gap_ctx[key3 + ("partly",)], gap_ctx[key3 + ("untouched",)])))
        bi["gap_context"] = dict(("%s %s %s %s" % k2, v2) for k2, v2 in gap_ctx.items())
        out("  basis %s, a run by its length and the gaps on its two sides (capped at 4; B = it touches the boundary): corrected / partly / kept" % (basis,))
        for key3 in sorted(set(k2[:3] for k2 in run_ctx), key=str):
            out("      run %s with gaps %s and %s: corrected %6d   partly %6d   kept %6d"
                % (key3 + (run_ctx[key3 + ("corrected",)], run_ctx[key3 + ("partly",)], run_ctx[key3 + ("kept",)])))
        bi["run_context"] = dict(("%s %s %s %s" % k2, v2) for k2, v2 in run_ctx.items())
        out("  basis %s, corrected stretches by length (consistent candidates): %s"
            % (basis, ", ".join("%d edge(s) %s: %d" % (k2[0], k2[1], v2) for k2, v2 in sorted(link_tab.items()))))
        bi["corrected_stretches"] = dict(("%d %s" % k2, v2) for k2, v2 in link_tab.items())
        out("  basis %s, events left by the pre-decoder, by distance to the nearest other event of the syndrome (6 = six or more, 0 = no other): %s"
            % (basis, dict(sorted(left_tab.items()))))
        bi["events_left_by_distance"] = dict((str(k2), v2) for k2, v2 in left_tab.items())
        out("  basis %s, the string left where the pipeline is wrong (consistent candidates): %s"
            % (basis, ", ".join("%s of %d edges: %d" % (k2[0], k2[1], v2) for k2, v2 in sorted(r_shape.items()))))
        bi["string_left_where_wrong"] = dict(("%s %d" % k2, v2) for k2, v2 in r_shape.items())
        bi["examples"] = examples
        for ex in examples[:6]:
            out("      example: %s" % (json.dumps(ex, sort_keys=True),))
    # ---- the table of this data set
    if table_rows:
        os.makedirs(RES, exist_ok=True)
        with open(os.path.join(RES, "mechanism_c_%s_candidates.csv" % (name,)), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["basis", "record", "size", "F_edges", "events_nodes", "C_path_edges", "n_other_proposals", "R_edges",
                        "residual_nodes", "residual_off_path", "frame", "obs", "wrong_p0.006", "wrong_p0.003", "consistent",
                        "stored_residual_weight", "stored_frame", "flags"])
            w.writerows(table_rows)
        info["table_rows"] = len(table_rows)


PRED_SIZES = {13: (3, 6), 17: (5, 8), 21: (5, 10)}       # sizes below half the distance
PRED_LIST_CAP = 4000                                    # sets listed per size and basis


def predict_stage():
    """Which variant of model (c) is used is fixed by a rule written before the scores were seen (PLAN_ANALISIS_C.md
    and this text): the variant with the fewest wrong outcomes (predicted only + missed) over the two bases of the
    data set s6_d17, ties broken by the larger number of strings reproduced, then by the order of NN_VARIANTS.
    With it (and, for the counts only, with the next two), every subset of path 1 of the sizes PRED_SIZES is
    classified at d = 13, 17 and 21: predicted wrong when the string that the model leaves is heavier than half the
    path.  At d = 21 no set of more than four faults has ever been evaluated: these are predictions."""
    keys = [k for k in NN_SCORE if k[0] == "s6_d17"]
    if len(keys) != 2:
        out("")
        out("PREDICTIONS: the two bases of s6_d17 were not both analysed: no prediction is made")
        return
    tot = {}
    for v in NN_VARIANTS:
        err = sum(NN_SCORE[k][v]["FP"] + NN_SCORE[k][v]["FN"] for k in keys)
        same = sum(NN_SCORE[k][v]["same string as observed (consistent candidates)"] for k in keys)
        tot[v] = (err, -same, NN_VARIANTS.index(v))
    ranked = sorted(NN_VARIANTS, key=lambda v: tot[v])
    out("")
    out("=" * 110)
    out("MODEL (c) OVER THE TWO BASES OF s6_d17 (wrong outcomes = predicted only + missed; strings reproduced)")
    for v in ranked[:10]:
        tp = sum(NN_SCORE[k][v]["TP"] for k in keys)
        fp = sum(NN_SCORE[k][v]["FP"] for k in keys)
        fn = sum(NN_SCORE[k][v]["FN"] for k in keys)
        out("   dmax = %d, db = %d, %-4s, rank %d: wrong outcomes %4d (wrong and predicted %d, predicted only %d, missed %d); strings reproduced %d"
            % (v[0], v[1], v[2], v[3], tot[v][0], tp, fp, fn, -tot[v][1]))
    best = ranked[0]
    SUMMARY["model_c_chosen"] = {"dmax": best[0], "db": best[1], "order": best[2], "bnd_rank": best[3],
                                 "rule": "fewest wrong outcomes over the two bases of s6_d17; then most strings; then list order"}
    SUMMARY["predictions"] = {}
    out("CHOSEN (rule fixed in advance): dmax = %d, db = %d, order %s, boundary rank %d" % best)
    done = set()
    for (name, basis) in sorted(PATHS, key=lambda k: (PATHS[k]["d"], 0 if k[0].startswith("s6") else 1, k[1])):
        info = PATHS[(name, basis)]
        d = info["d"]
        if (d, basis) in done or d not in PRED_SIZES:
            continue
        done.add((d, basis))
        n, W, path = info["n"], info["W"], info["path"]
        half = 0.5 * sum(W)
        lo, hi = PRED_SIZES[d]
        rows = []
        counts = dict((v, collections.Counter()) for v in ranked[:3])
        totals = collections.Counter()
        t1 = time.time()
        for size in range(lo, hi + 1):
            listed = 0
            for comb in itertools.combinations(range(n), size):
                f = [0] * n
                for i in comb:
                    f[i] = 1
                f = tuple(f)
                totals[size] += 1
                for vi, v in enumerate(ranked[:3]):
                    Rm = greedy_nn(f, v[0], v[1], v[2], v[3])
                    wR = sum(W[i] for i in range(n) if Rm[i])
                    if wR > half:
                        counts[v][size] += 1
                        if vi == 0 and listed < PRED_LIST_CAP:
                            listed += 1
                            rows.append([d, basis, size, " ".join(str(i) for i in comb),
                                         " ".join(str(path[i]) for i in comb),
                                         " ".join(str(i) for i in range(n) if Rm[i]), "%.4f" % (wR / sum(W),)])
        out("  d = %d, basis %s (path 1 of %s, %d edges; %.0f s): subsets by size %s"
            % (d, basis, name, n, time.time() - t1, dict(sorted(totals.items()))))
        for vi, v in enumerate(ranked[:3]):
            out("      %s dmax = %d, db = %d, %-4s, rank %d: predicted wrong by size %s"
                % ("CHOSEN " if vi == 0 else "next   ", v[0], v[1], v[2], v[3],
                   dict((s, counts[v][s]) for s in range(lo, hi + 1))))
        SUMMARY["predictions"]["d%d_%s" % (d, basis)] = {
            "from": name, "subsets_by_size": dict(totals),
            "predicted_wrong_by_size": dict(("dmax=%d db=%d %s rank=%d" % v, dict(counts[v])) for v in ranked[:3]),
            "listed": len(rows), "list_cap_per_size": PRED_LIST_CAP}
        os.makedirs(RES, exist_ok=True)
        with open(os.path.join(RES, "mechanism_c_predictions_d%d_%s.csv" % (d, basis)), "w", encoding="utf-8", newline="") as fcsv:
            w = csv.writer(fcsv, lineterminator="\n")
            w.writerow(["d", "basis", "size", "positions_on_path_1", "mechanisms", "string_left_by_the_model", "its_weight_over_the_path"])
            w.writerows(rows)


def main():
    status = {"result": "NOT RUN", "reason": ""}
    try:
        code_src = find_code()
        if code_src is None:
            status["reason"] = "the code dataset was not found under %s" % (INPUT,)
            return status
        work_root = "/tmp"
        try:
            os.makedirs("/kaggle/temp", exist_ok=True)
            work_root = "/kaggle/temp"
        except OSError:
            pass
        code = os.path.join(work_root, "ideaA_code")
        work = os.path.join(work_root, "ideaA_mechanism_work")
        os.makedirs(work, exist_ok=True)
        if os.path.isdir(code):
            shutil.rmtree(code)
        os.makedirs(code)
        for nm in sorted(os.listdir(code_src)):
            full = os.path.join(code_src, nm)
            if os.path.isfile(full):
                shutil.copyfile(full, os.path.join(code, nm))
        for nm in ("src", "vm"):
            shutil.copytree(os.path.join(code_src, nm), os.path.join(code, nm), dirs_exist_ok=True,
                            copy_function=shutil.copyfile, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for pth, dirnames, filenames in os.walk(code):
            for dd in dirnames:
                os.chmod(os.path.join(pth, dd), 0o755)
            for ff in filenames:
                os.chmod(os.path.join(pth, ff), 0o644)
        say("code: %s -> %s" % (code_src, code))
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                    "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_ROOT_USER_ACTION": "ignore"})
        with open(os.path.join(OUT, "mechanism_setup.log"), "w", encoding="utf-8", errors="replace") as log:
            rc = subprocess.run(["bash", os.path.join(code, "vm", "setup.sh")], env=env, cwd=code, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
        say("vm/setup.sh (part base): exit code %s" % (rc,))
        if rc != 0:
            status["reason"] = "vm/setup.sh ended with %s (see mechanism_setup.log)" % (rc,)
            return status
        try:                                   # some modules of src/ import gmpy2 when it is there; not needed here
            cmd = [sys.executable, "-m", "pip", "install"]
            constraints = os.path.join(work, "logs", "constraints_hosted.txt")
            if os.path.isfile(constraints):
                cmd += ["--constraint", constraints]
            g = subprocess.run(cmd + ["gmpy2==2.2.1"], env=env, cwd=code, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=600)
            say("gmpy2 install: exit code %s" % (g.returncode,))
        except Exception as exc:
            say("gmpy2 install skipped: %r" % (exc,))
        sys.path.insert(0, os.path.join(code, "src"))
        sys.dont_write_bytecode = True
        import numpy
        import stim
        import pymatching
        out("ANALYSIS C (PLAN_ANALISIS_C.md): what the Fast pre-decoder did on the stored candidates that are subsets of path 1")
        out("No network is evaluated: no weight file read, no forward pass, nothing counted in the ledger of rule 3.")
        out("versions: python %s; numpy %s; stim %s; pymatching %s"
            % (sys.version.split()[0], numpy.__version__, stim.__version__, pymatching.__version__))
        SUMMARY["versions"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "stim": stim.__version__,
                               "pymatching": pymatching.__version__}
        tars = {}
        for tar_name in sorted(set(x[1] for x in DATASETS)):
            hits = find_file(tar_name)
            out("stored outputs %s: %s" % (tar_name, hits or "NOT FOUND under /kaggle/input"))
            if hits:
                tars[tar_name] = hits[0]
        states = {}
        extracted = {}
        for name, tar_name, tag, d, path_pattern, max_size in DATASETS:
            try:
                if tar_name not in tars:
                    out("")
                    out("DATA SET %s: its stored outputs (%s) are not among the inputs: skipped" % (name, tar_name))
                    SUMMARY["datasets"][name] = {"skipped": "stored outputs not found"}
                    continue
                if (tar_name, tag) not in extracted:
                    dest = os.path.join(work, "stored", tag)
                    t1 = time.time()
                    extracted[(tar_name, tag)] = extract(
                        tars[tar_name], dest,
                        lambda b, tag=tag: b.startswith(tag) and (b.endswith(".bin") or b.endswith("_checkpoint.npz")
                                                                  or b.endswith("_paths.json") or b.endswith("_path1.json")))
                    say("extracted %d files of %s in %.0f s: %s"
                        % (len(extracted[(tar_name, tag)]), tag, time.time() - t1, sorted(extracted[(tar_name, tag)])))
                analyse(name, tag, d, extracted[(tar_name, tag)], path_pattern, max_size, states)
            except Exception:
                tb = traceback.format_exc()
                out("DATA SET %s: FAILED with an exception; the other data sets go on.\n%s" % (name, tb))
                SUMMARY["datasets"].setdefault(name, {})["failed"] = tb[-1500:]
            write_results()
        try:
            predict_stage()
        except Exception:
            out("PREDICTIONS: FAILED with an exception.\n%s" % (traceback.format_exc(),))
        write_results()
        status["result"] = "FINISHED"
        status["reason"] = "data sets: %s" % (", ".join(
            "%s (%s)" % (k, "skipped" if "skipped" in v else "FAILED" if "failed" in v else "done")
            for k, v in SUMMARY["datasets"].items()),)
        return status
    except BaseException as exc:
        traceback.print_exc()
        status["result"] = "THE ANALYSIS ITSELF FAILED"
        status["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return status


def write_results():
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "MECHANISM_C_SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    with open(os.path.join(RES, "mechanism_c_summary.json"), "w", encoding="utf-8") as f:
        json.dump(SUMMARY, f, sort_keys=True, indent=1, default=str)
    with tarfile.open(os.path.join(OUT, "ideaA_mechanism_c_small.tar.gz"), "w:gz") as tf:
        tf.add(RES, arcname="mechanism_c")


if __name__ == "__main__":
    st = main()
    try:
        write_results()
    except Exception as exc:
        say("the results could not be written: %r" % (exc,))
    text = ["ANALYSIS C: WHAT THE PRE-DECODER DID ON THE STORED CANDIDATES (no network evaluated; nothing counted in rule 3)",
            "result : %s" % (st["result"],), "reason : %s" % (st["reason"],), "minutes: %.1f" % ((time.time() - T0) / 60.0,)]
    with open(os.path.join(OUT, "MECHANISM_C_STATUS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")
    say("\n".join(text))
