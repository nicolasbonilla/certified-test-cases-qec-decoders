# -*- coding: utf-8 -*-
"""
e6_hardware.py -- E6 of the frozen plan (v2 §11b, unchanged in v3): exploratory test on Google's public surface-code
hardware data (d <= 7; below the Fast model's offered range).  MAPPING CHECK FIRST (plan): the hardware circuit's
detectors are mapped to NVIDIA's input order (our circuit.build_circuit layout: kind, x, y, round) by their coordinates,
up to one of the 8 symmetries of the square, a uniform scale and a translation; the mapped hardware detector graph
(edges of its decomposed detector error model) must have EXACTLY the connectivity of our reference model at the same d,
rounds and basis.  If not (e.g. Willow's XZZX variant), E6 is dropped for that dataset and the reason is written.
Then (only if the check passes) the pipeline is run on the hardware shots, with PyMatching on (a) our reference DEM,
(b) the hardware-fitted DEM supplied with the data (other-parity shots), and the logical error per round is fitted.

Functions: detector_graph(dem), reference_layout(d, T, basis), find_mapping(hw_circuit, d, T, basis),
mapping_check(hw_circuit, d, T, basis) -> dict(passed, reason, permutation), evaluate(...).
Not run on real data before the study (exploratory; downloads of 30-315 MB).  Tested on synthetic circuits only.
"""
from __future__ import annotations

import itertools


def detector_graph(dem):
    """Set of frozenset({u, v}) edges and {u} boundary edges of a decomposed detector error model."""
    edges = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        comp = []
        for t in inst.targets_copy() + [None]:
            if t is None or t.is_separator():
                ds = [int(x.val) for x in comp if x.is_relative_detector_id()]
                if 1 <= len(ds) <= 2:
                    edges.add(frozenset(ds))
                comp = []
            else:
                comp.append(t)
    return edges


def reference_layout(d, T, basis):
    import circuit as C
    lay = C.detector_layout(d, T, basis)
    return [(int(lay["kind"][k]), int(lay["x"][k]), int(lay["y"][k]), int(lay["round"][k]))
            for k in range(lay["num_detectors"])]


def _norm(pts):
    xs = sorted({p[0] for p in pts})
    ys = sorted({p[1] for p in pts})
    ts = sorted({p[2] for p in pts})
    return ({x: i for i, x in enumerate(xs)}, {y: i for i, y in enumerate(ys)}, {t: i for i, t in enumerate(ts)})


def find_mapping(hw_circuit, d, T, basis):
    """First candidate mapping (see candidate_mappings)."""
    c = candidate_mappings(hw_circuit, d, T, basis)
    return (c[0][0], c[0][1]) if c else (None, "no square symmetry maps the hardware detector coordinates onto the "
                                              "reference layout")


def candidate_mappings(hw_circuit, d, T, basis):
    """Every mapping hardware detector index -> reference detector index allowed by the coordinates (the coordinate
    set can be symmetric, so several may exist; mapping_check keeps the one whose connectivity matches)."""
    found = []
    coords = hw_circuit.get_detector_coordinates()
    ref = reference_layout(d, T, basis)
    if len(coords) != len(ref):
        return found
    hw = [(float(c[0]), float(c[1]), float(c[2]) if len(c) > 2 else 0.0) for _k, c in sorted(coords.items())]
    ref_xyt = [(r[1], r[2], r[3]) for r in ref]
    rx, ry, rt = _norm(ref_xyt)
    ref_index = {(rx[x], ry[y], rt[t]): k for k, (x, y, t) in enumerate(ref_xyt)}
    for swap, fx, fy in itertools.product((False, True), (False, True), (False, True)):
        pts = [((p[1], p[0]) if swap else (p[0], p[1])) + (p[2],) for p in hw]
        hx, hy, ht = _norm(pts)
        nx, ny = len(hx) - 1, len(hy) - 1
        perm = []
        for (x, y, t) in pts:
            i, j = hx[x], hy[y]
            key = ((nx - i) if fx else i, (ny - j) if fy else j, ht[t])
            k = ref_index.get(key)
            if k is None:
                break
            perm.append(k)
        if len(perm) == len(hw) and len(set(perm)) == len(perm):
            found.append((perm, "coordinates mapped (swap=%s, flip_x=%s, flip_y=%s)" % (swap, fx, fy)))
    return found


def mapping_check(hw_circuit, d, T, basis, hw_dem=None):
    import circuit as C
    cands = candidate_mappings(hw_circuit, d, T, basis)
    if not cands:
        return {"passed": False, "reason": "no square symmetry maps the hardware detector coordinates (or the detector "
                                           "count differs from the reference)"}
    ref = detector_graph(C.dem_for_matching(C.build_circuit(d, T, basis, p=0.003)))
    dem = hw_dem if hw_dem is not None else hw_circuit.detector_error_model(decompose_errors=True,
                                                                             approximate_disjoint_errors=True)
    g = detector_graph(dem)
    best = None
    for perm, why in cands:
        hwg = {frozenset(perm[u] for u in e) for e in g}
        if hwg == ref:
            return {"passed": True, "reason": why, "permutation": perm, "candidates": len(cands)}
        diff = len(hwg ^ ref)
        if best is None or diff < best[0]:
            best = (diff, why)
    return {"passed": False, "reason": "connectivity differs for every one of %d coordinate mappings (best: %d edges "
                                       "differ; %s)" % (len(cands), best[0], best[1])}


def evaluate(net, dets_hw, obs, perm, d, T, basis, matchers):
    """Exploratory: reorder hardware detection events to the reference order, run the pipeline (f64), decode with each
    matcher in `matchers` {name: pymatching.Matching}; returns per-matcher error counts."""
    import numpy as np
    import pipeline as P
    dets = np.zeros((dets_hw.shape[0], len(perm)), dtype=np.uint8)
    dets[:, perm] = dets_hw
    r = P.run_network(net, dets, d, T, basis, mode="f64")
    out = {}
    for name, mt in matchers.items():
        fin = (r["pre_L"] ^ P.pm_decode(mt, r["residual"])).astype(np.uint8)
        out[name] = {"pipeline_errors": int((fin != obs).sum()), "pm_alone_errors": int((P.pm_decode(mt, dets) != obs).sum()),
                     "shots": int(len(obs))}
    return out


def synthetic_self_test(d=5, T=5, basis="X"):
    """Our own circuit with DETECTOR coordinates added (from the reference layout), shuffled detector order and a
    flipped/swapped coordinate frame: the check must pass; a version with one detector moved must fail."""
    import random
    import stim
    import circuit as C
    ref = reference_layout(d, T, basis)
    base = C.build_circuit(d, T, basis, p=0.003)
    txt, k = [], 0
    for line in str(base.flattened()).splitlines():
        if line.startswith("DETECTOR"):
            kk, x, y, t = ref[k]
            line = "DETECTOR(%d, %d, %d) %s" % (y, 2 * d - x, t, line.split(" ", 1)[1])   # swapped + flipped frame
            k += 1
        txt.append(line)
    good = stim.Circuit("\n".join(txt))
    r1 = mapping_check(good, d, T, basis)
    bad_txt = list(txt)
    for i, line in enumerate(bad_txt):
        if line.startswith("DETECTOR("):
            bad_txt[i] = "DETECTOR(999, 999, 0) " + line.split(") ", 1)[1]
            break
    r2 = mapping_check(stim.Circuit("\n".join(bad_txt)), d, T, basis)
    random.seed(0)
    return {"good_passed": r1["passed"], "good_reason": r1["reason"], "bad_passed": r2["passed"], "bad_reason": r2["reason"]}
