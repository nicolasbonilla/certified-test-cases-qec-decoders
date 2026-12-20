#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
overlap_groups_d9.py -- v2 grouping of the certified Fast d=9 cases by SHARED FAULTS (review 68, A-1, A-10, A-12,
B-10, D-1).  PURE STDLIB.  Old files (families_d9.json, split_d9.json) are kept; this writes *_v2 files.

Objects: a member mechanism is described by the set of its detectors placed at (kind, x, y, t) (circuit.Geometry
coordinates, circuit.detector_layout rounds; any distance d, T = d).  Its SHAPE is that set shifted to min x = min y
= min t = 0; its ANCHOR is the shift.  Two cases of the same basis SHARE k faults when, for one space-time
translation tau (and, for d = 9 grouping, optionally one square symmetry sigma that maps X-stabiliser positions to
X positions and Z to Z), k members of the first map onto members of the second.  Same mechanism index = shared with
tau = 0.

Outputs (in --out):
  families_d9_v2.json   components of the "share >= k" graph for k = 1, 2, 3 (translation + same-basis symmetry),
                        plus the reviewer's index-only counts; the weak-point structure (most frequent mechanisms);
  split_d9_v2.json      split by k = 3 components (seed 20261130, per basis, greedy fill of case counts 60/20/20 in a
                        seeded order); every validation/test case carries max_shared_with_train, its nearest training
                        case and the shared members (for the nearest-variant memoriser, B-10);
  overlap_report_d9.json  leakage strata, d >= 11 classes (A-12), fallback ("watchdog") coverage (D-1).

Usage: python -B overlap_groups_d9.py --members members_all.json --cert certified_fast_d9.json --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

SEED = 20261130
K_SPLIT = 3


def geometry(d):
    xs, zs = [], []
    for i in range(d - 1):
        for j in range(d - 1):
            (xs if (i + j) % 2 == 0 else zs).append((2 * i + 2, 2 * j + 2))
    for c in range(d - 1):
        zs.append((0, 2 * c + 2) if c % 2 == 0 else (2 * d, 2 * c + 2))
    for r in range(d - 1):
        xs.append((2 * r + 2, 2 * d) if r % 2 == 0 else (2 * r + 2, 0))
    xs.sort()
    zs.sort(key=lambda c: (c[1], c[0]))
    return xs, zs


_GEO = {}


def det_place(det, basis, d):
    if d not in _GEO:
        _GEO[d] = geometry(d)
    xc, zc = _GEO[d]
    h = (d * d - 1) // 2
    T = d
    g, s = divmod(int(det), h)
    if g == 0:
        kind, t = (0 if basis == "X" else 1), 0
    elif g == 2 * T - 1:
        kind, t = (0 if basis == "X" else 1), T
    elif g % 2 == 1:
        kind, t = 0, (g + 1) // 2
    else:
        kind, t = 1, g // 2
    x, y = (xc if kind == 0 else zc)[s]
    return (kind, x, y, t)


def shape_anchor(points):
    mx = min(p[1] for p in points)
    my = min(p[2] for p in points)
    mt = min(p[3] for p in points)
    return tuple(sorted((k, x - mx, y - my, t - mt) for k, x, y, t in points)), (mx, my, mt)


def same_basis_symmetries(d):
    L = 2 * d
    maps = {"id": lambda x, y: (x, y), "rot90": lambda x, y: (y, L - x), "rot180": lambda x, y: (L - x, L - y),
            "rot270": lambda x, y: (L - y, x), "flip_x": lambda x, y: (L - x, y), "flip_y": lambda x, y: (x, L - y),
            "transpose": lambda x, y: (y, x), "antitranspose": lambda x, y: (L - y, L - x)}
    xs, zs = (set(v) for v in geometry(d))
    return [(n, f) for n, f in maps.items() if {f(*p) for p in xs} == xs and {f(*p) for p in zs} == zs]


class Case(object):
    def __init__(self, cid, basis, d, members, member_dets):
        self.id, self.basis, self.d = cid, basis, d
        self.members = list(members)
        self.pts = [[det_place(x, basis, d) for x in ds] for ds in member_dets]
        self.sa = [shape_anchor(p) for p in self.pts]

    def transformed(self, f):
        """shape/anchor list after applying a coordinate map f to every point."""
        return [shape_anchor([(k, *f(x, y), t) for k, x, y, t in p]) for p in self.pts]


def max_shared(sa1, c2):
    """max over translations of #members of (transformed) case 1 that land on members of c2; returns (k, tau, pairs)."""
    by_shape = defaultdict(list)
    for j, (s, a) in enumerate(c2.sa):
        by_shape[s].append((j, a))
    cnt = defaultdict(list)
    for i, (s, a) in enumerate(sa1):
        for j, a2 in by_shape.get(s, ()):
            tau = (a2[0] - a[0], a2[1] - a[1], a2[2] - a[2])
            cnt[tau].append((i, j))
    if not cnt:
        return 0, None, []
    tau, pairs = max(cnt.items(), key=lambda kv: (len(kv[1]), kv[0] == (0, 0, 0), kv[0]))
    return len(pairs), tau, pairs


class UF(object):
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)
            return True
        return False


def components(n, edges):
    uf = UF(n)
    for i, j in edges:
        uf.union(i, j)
    g = defaultdict(list)
    for i in range(n):
        g[uf.find(i)].append(i)
    return sorted(g.values(), key=lambda c: (-len(c), c[0]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    M = json.load(open(a.members, encoding="utf-8"))
    cert_raw = open(a.cert, "rb").read()
    cert = json.loads(cert_raw.decode("utf-8"))
    sets = {s["label"]: s for s in cert["sets"]}
    d9 = [Case(r["id"], r["basis"], 9, r["members"], r["member_dets"]) for r in M["d9"]]
    d9.sort(key=lambda c: c.id)
    n = len(d9)

    syms = same_basis_symmetries(9)
    sym_sa = {name: [c.transformed(f) for c in d9] for name, f in syms}

    # pairwise sharing (same basis): index-only, translation, translation + symmetry
    share_idx, share_tr, share_sym = {}, {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = d9[i], d9[j]
            if ci.basis != cj.basis:
                continue
            share_idx[(i, j)] = len(set(ci.members) & set(cj.members))
            k_tr = max_shared(ci.sa, cj)[0]
            share_tr[(i, j)] = k_tr
            share_sym[(i, j)] = max([k_tr] + [max_shared(sym_sa[nm][i], cj)[0] for nm, _ in syms if nm != "id"])

    def comp_report(share, k):
        comps = components(n, [e for e, v in share.items() if v >= k])
        return comps, {"n_components": len(comps), "largest": [len(c) for c in comps[:5]],
                       "singletons": sum(len(c) == 1 for c in comps)}

    struct = {}
    comps_by = {}
    for label, share in (("index_only", share_idx), ("translation", share_tr), ("translation_and_symmetry", share_sym)):
        struct[label] = {}
        for k in (1, 2, 3):
            comps, rep = comp_report(share, k)
            struct[label]["share_ge_%d" % k] = rep
            comps_by[(label, k)] = comps
    extra_sym = sum(1 for e in share_sym if share_sym[e] >= K_SPLIT and share_tr[e] < K_SPLIT)

    # weak points: most frequent mechanisms per basis
    weak = {}
    nvk = {r["id"]: r.get("member_keys") for r in M["d9"]}
    for b in ("X", "Z"):
        cb = [c for c in d9 if c.basis == b]
        cnt = Counter(m for c in cb for m in c.members)
        top = []
        for m, k in cnt.most_common(6):
            key = None
            for c in cb:
                if m in c.members and nvk.get(c.id):
                    key = nvk[c.id][c.members.index(m)]
                    break
            top.append({"mechanism": m, "cases": k, "fraction": round(k / len(cb), 4), "nvidia_key": key})
        covered = len([c for c in cb if top and top[0]["mechanism"] in c.members])
        weak[b] = {"cases": len(cb), "top_mechanisms": top, "cases_with_top_mechanism": covered,
                   "distinct_mechanisms": len(cnt)}

    # split v2 by k = 3 components (translation + symmetry)
    comps = comps_by[("translation_and_symmetry", K_SPLIT)]
    split_of = {}
    strata = {}
    for b in ("X", "Z"):
        cb = [c for c in comps if d9[c[0]].basis == b]
        cb.sort(key=lambda c: d9[c[0]].id)
        order = list(range(len(cb)))
        random.Random(SEED).shuffle(order)
        order.sort(key=lambda k: -len(cb[k]))          # stable: largest first, seeded order among equal sizes
        tot = sum(len(c) for c in cb)
        target = {"train": 0.6 * tot, "val": 0.2 * tot, "test": 0.2 * tot}
        have = {"train": 0, "val": 0, "test": 0}
        comp_part = {}
        for k in order:
            part = max(("train", "val", "test"), key=lambda p: (target[p] - have[p], p == "train"))
            comp_part[k] = part
            have[part] += len(cb[k])
            for i in cb[k]:
                split_of[d9[i].id] = part
        strata[b] = {p: {"components": sum(1 for v in comp_part.values() if v == p), "cases": have[p]}
                     for p in ("train", "val", "test")}

    train_idx = [i for i in range(n) if split_of[d9[i].id] == "train"]
    near = {}
    for i in range(n):
        part = split_of[d9[i].id]
        if part == "train":
            continue
        cands = []
        for j in train_idx:
            if d9[j].basis != d9[i].basis:
                continue
            for nm, f in syms:
                sa = d9[i].sa if nm == "id" else sym_sa[nm][i]
                k, tau, pairs = max_shared(sa, d9[j])
                cands.append((-k, nm != "id", d9[j].id, nm, sorted(p[0] for p in pairs)))
        c0 = min(cands)
        best = (-c0[0], c0[2], c0[3], c0[4])   # most shared; untransformed before symmetric; lowest training id
        k_idx = max(len(set(d9[i].members) & set(d9[j].members)) for j in train_idx if d9[j].basis == d9[i].basis)
        near[d9[i].id] = {"max_shared_with_train": best[0], "nearest_train_case": best[1], "symmetry": best[2],
                          "shared_member_positions": best[3],
                          "shared_members": [d9[i].members[p] for p in (best[3] or [])],
                          "max_shared_same_index": k_idx}
    leak = {}
    for part in ("val", "test"):
        ids = [c for c, p in split_of.items() if p == part]
        h = Counter(near[c]["max_shared_with_train"] for c in ids)
        leak[part] = {"cases": len(ids), "max_shared_histogram": dict(sorted(h.items())),
                      "stratum_0_1": sum(v for k, v in h.items() if k <= 1), "stratum_2": h.get(2, 0),
                      "stratum_3_or_more": sum(v for k, v in h.items() if k >= 3)}

    # A-12: d >= 11 cases
    dge = []
    split_pat = defaultdict(set)
    for c in d9:
        allp = [p for pts in c.pts for p in pts]
        syn = Counter(allp)
        sp = [p for p, v in syn.items() if v % 2 == 1]
        split_pat[(c.basis, shape_anchor(sp)[0])].add(split_of[c.id])
    for r in M.get("dge11", []):
        c = Case(r["id"], r["basis"], r["distance"], r["members"], r["member_dets"])
        sp = [det_place(x, r["basis"], r["distance"]) for x in r["syndrome"]]
        img = split_pat.get((r["basis"], shape_anchor(sp)[0]), set())
        best = {}
        for part in ("train", "val", "test"):
            best[part] = max([0] + [max_shared(c.sa, d9[j])[0] for j in range(n)
                                    if split_of[d9[j].id] == part and d9[j].basis == c.basis])
        if "train" in img or best["train"] >= 3:
            cls = "seen_pattern_new_distance"
        elif img & {"val", "test"} or best["val"] >= 3 or best["test"] >= 3:
            cls = "image_of_heldout_d9"
        else:
            cls = "no_d9_image"
        dge.append({"id": r["id"], "distance": r["distance"], "file": r.get("file"), "n_faults": len(r["members"]),
                    "syndrome_image_of_split": sorted(img), "max_shared": best, "class": cls,
                    "class_family": "path_subset_6_8_faults" if r["distance"] >= 17 else "d9_like_4_faults"})
    dge_summary = defaultdict(Counter)
    for e in dge:
        dge_summary["d%d" % e["distance"]][e["class"]] += 1

    # D-1: fallback coverage (residual <= 1 event -> PyMatching alone, which is right on every certified case)
    wd = Counter()
    for s in sets.values():
        small = len(s["residual"]) <= 1
        wd["residual_le_1"] += int(small)
        wd["residual_le_1_" + s["basis"]] += int(small)
    wd["cases"] = len(sets)

    src = {"certified": hashlib.sha256(cert_raw).hexdigest(),
           "members_all": hashlib.sha256(open(a.members, "rb").read()).hexdigest()}
    fam = {"schema": "families-d9/2", "source": src, "seed": SEED,
           "definition": "components of the graph 'two cases of the same basis share >= k member faults' where a "
                         "member is the set of its detectors (kind, x, y, round) and sharing is up to one space-time "
                         "translation (and, for 'translation_and_symmetry', one same-basis square symmetry)",
           "same_basis_symmetries": [nm for nm, _ in syms],
           "extra_edges_from_symmetry_at_k3": extra_sym,
           "structure": struct, "weak_points": weak,
           "components_k3": [[d9[i].id for i in c] for c in comps_by[("translation_and_symmetry", 3)]],
           "components_k2": [[d9[i].id for i in c] for c in comps_by[("translation_and_symmetry", 2)]],
           "components_k1": [[d9[i].id for i in c] for c in comps_by[("translation_and_symmetry", 1)]],
           "script": "data_prep/overlap_groups_d9.py", "python": sys.version.split()[0]}
    spl = {"schema": "split-d9/2", "source": src, "seed": SEED, "unit": "k = 3 component (translation + symmetry)",
           "method": "per basis: components sorted by first case id, random.Random(seed).shuffle, then stably sorted "
                     "largest first; each component goes to the part with the largest case deficit to 60/20/20",
           "strata": strata, "cases": dict(sorted(split_of.items())), "heldout_overlap": dict(sorted(near.items())),
           "leakage": leak}
    rep = {"schema": "overlap-report-d9/1", "source": src, "leakage": leak, "weak_points": weak,
           "structure": struct, "dge11": dge, "dge11_summary": {k: dict(v) for k, v in sorted(dge_summary.items())},
           "fallback_watchdog": dict(wd)}
    os.makedirs(a.out, exist_ok=True)
    for name, obj in (("families_d9_v2.json", fam), ("split_d9_v2.json", spl), ("overlap_report_d9.json", rep)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1)
    print(json.dumps({"structure": struct, "weak": {b: {k: v for k, v in w.items() if k != "top_mechanisms"}
                                                     for b, w in weak.items()},
                      "top": {b: w["top_mechanisms"][:2] for b, w in weak.items()}, "strata": strata,
                      "leakage": leak, "extra_sym": extra_sym, "dge11": {k: dict(v) for k, v in dge_summary.items()},
                      "watchdog": dict(wd)}, indent=1, default=str))


if __name__ == "__main__":
    main()
