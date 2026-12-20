#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
families_d9.py -- families of the 490 certified Fast d=9 cases and the family-level split.  PURE STDLIB.

Definition (fixed before any training, PLAN_REENTRENAMIENTO_BORRADOR.md section 2):
  * every detector is placed at (kind, x, y, t): kind 0 = X stabiliser, 1 = Z stabiliser, (x, y) = ancilla
    coordinate of release/src/circuit.py's Geometry (re-implemented here in plain Python and checked against
    every stored detector label), t = round (layout of circuit.detector_layout);
  * the PATTERN of a case is the set of (kind, x, y, t) of its stored syndrome;
  * two cases are in one family when one pattern is a translation of the other in space and time
    (canonical key = pattern shifted so that min x = min y = min t = 0).  A translation of the member
    mechanisms always translates the syndrome (syndrome = XOR of the members), so this relation contains
    "members equal up to translation" and is computable for all 490 cases (56 have members without stored
    detectors);
  * basis images: the patterns of the other basis are mapped by the square symmetry sigma that sends the
    X-stabiliser positions onto the Z-stabiliser positions (and back), with kind swapped; a family is merged
    with the family of its image (union-find).  The number of such merges is reported;
  * split: strata = basis set of the family ('X', 'Z' or 'XZ'); inside each stratum the families are sorted by
    canonical key, shuffled with random.Random(20261130) and cut 60/20/20 (round(0.6F), round(0.2F), rest).

Usage:  python -B families_d9.py  [--data PATH]   (writes families_d9.json and split_d9.json next to this file)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

SEED = 20261130
D = 9
T = 9
H = (D * D - 1) // 2
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "release", "data", "certified_fast_d9.json")


def geometry(d):
    """Ancilla coordinates in circuit.py's order: X sorted by (x, y), Z sorted by (y, x)."""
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


XC, ZC = geometry(D)


def det_place(det, basis):
    g, s = divmod(int(det), H)
    if g == 0:
        kind, t = (0 if basis == "X" else 1), 0
    elif g == 2 * T - 1:
        kind, t = (0 if basis == "X" else 1), T          # readout group
    elif g % 2 == 1:
        kind, t = 0, (g + 1) // 2
    else:
        kind, t = 1, g // 2
    x, y = (XC if kind == 0 else ZC)[s]
    return kind, x, y, t


LABEL = re.compile(r"D(\d+)\(([XZ])-stab (\d+) @\((\d+),(\d+)\), round (\d+)\)")


def check_labels(sets):
    n = 0
    for s in sets:
        for m in s["member_faults"]:
            if m is None:
                continue
            for lab in m["detector_labels"]:
                mm = LABEL.fullmatch(lab)
                if not mm:
                    raise AssertionError("unparsed label %r" % lab)
                det, kind, _stab, x, y, t = mm.groups()
                got = det_place(int(det), s["basis"])
                want = (0 if kind == "X" else 1, int(x), int(y), int(t))
                if got != want:
                    raise AssertionError("label %r: computed %r" % (lab, got))
                n += 1
    return n


def canon(points):
    pts = list(points)
    mx = min(p[1] for p in pts)
    my = min(p[2] for p in pts)
    mt = min(p[3] for p in pts)
    return tuple(sorted((k, x - mx, y - my, t - mt) for k, x, y, t in pts))


def key_str(key):
    return ";".join("%d,%d,%d,%d" % p for p in key)


def square_maps(d):
    L = 2 * d
    return {
        "id": lambda x, y: (x, y), "rot90": lambda x, y: (y, L - x), "rot180": lambda x, y: (L - x, L - y),
        "rot270": lambda x, y: (L - y, x), "flip_x": lambda x, y: (L - x, y), "flip_y": lambda x, y: (x, L - y),
        "transpose": lambda x, y: (y, x), "antitranspose": lambda x, y: (L - y, L - x),
    }


def basis_symmetries(d):
    xs, zs = set(XC), set(ZC)
    out = []
    for name, f in square_maps(d).items():
        if {f(*p) for p in xs} == zs and {f(*p) for p in zs} == xs:
            out.append((name, f))
    return out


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args(argv)
    raw = open(a.data, "rb").read()
    data = json.loads(raw.decode("utf-8"))
    sets = data["sets"]
    if data["distance"] != D or data["rounds"] != T or len(sets) != 490:
        raise AssertionError("unexpected data file")
    n_lab = check_labels(sets)

    pats = []
    for s in sets:
        pts = [det_place(x, s["basis"]) for x in s["syndrome"]]
        if any(p[3] == T for p in pts):
            raise AssertionError("readout detector in case %s" % s["label"])
        pats.append(pts)
    keys = [canon(p) for p in pats]

    # translation classes (same basis)
    cls = {}
    for i, s in enumerate(sets):
        cls.setdefault((s["basis"], keys[i]), []).append(i)
    n_translation = len(cls)

    uf = UF(len(sets))
    for members in cls.values():
        for j in members[1:]:
            uf.union(members[0], j)

    # basis images
    syms = basis_symmetries(D)
    image_merges = []
    by_key = {}
    for (b, k), members in cls.items():
        by_key[(b, k)] = members[0]
    for name, f in syms:
        for (b, k), members in sorted(cls.items(), key=lambda kv: (kv[0][0], key_str(kv[0][1]))):
            other = "Z" if b == "X" else "X"
            img = canon([(1 - kk, *f(x, y), t) for kk, x, y, t in k])
            j = by_key.get((other, img))
            if j is not None and uf.union(members[0], j):
                image_merges.append({"map": name, "case": sets[members[0]]["label"], "image_case": sets[j]["label"]})

    groups = {}
    for i in range(len(sets)):
        groups.setdefault(uf.find(i), []).append(i)
    fams = []
    for root, idx in groups.items():
        idx.sort(key=lambda i: sets[i]["label"])
        fkeys = sorted({(sets[i]["basis"], key_str(keys[i])) for i in idx})
        fid = hashlib.sha256(json.dumps(fkeys).encode()).hexdigest()[:16]
        bases = "".join(sorted({sets[i]["basis"] for i in idx}))
        fams.append({"family_id": fid, "bases": bases, "n_cases": len(idx),
                     "cases": [sets[i]["label"] for i in idx], "pattern_keys": [list(k) for k in fkeys],
                     "n_faults": sorted({sets[i]["n_faults"] for i in idx}),
                     "paper_family_letters": sorted({sets[i]["family"] for i in idx})})
    fams.sort(key=lambda f: (f["bases"], json.dumps(f["pattern_keys"])))

    sizes = {}
    for f in fams:
        sizes[f["n_cases"]] = sizes.get(f["n_cases"], 0) + 1

    # split
    split = {"train": [], "val": [], "test": []}
    strata_report = {}
    for stratum in sorted({f["bases"] for f in fams}):
        fl = [f for f in fams if f["bases"] == stratum]
        order = list(range(len(fl)))
        random.Random(SEED).shuffle(order)
        F = len(fl)
        n_tr, n_va = int(round(0.6 * F)), int(round(0.2 * F))
        parts = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}
        strata_report[stratum] = {}
        for part, ids in parts.items():
            for k in ids:
                split[part].append(fl[k]["family_id"])
            strata_report[stratum][part] = {"families": len(ids), "cases": sum(fl[k]["n_cases"] for k in ids)}
    fam_by_id = {f["family_id"]: f for f in fams}
    case_split = {}
    for part in ("train", "val", "test"):
        for fid in split[part]:
            for c in fam_by_id[fid]["cases"]:
                case_split[c] = part
    basis_of = {s["label"]: s["basis"] for s in sets}
    summary = {}
    for part in ("train", "val", "test"):
        cs = [c for c, p in case_split.items() if p == part]
        summary[part] = {"families": len(split[part]), "cases": len(cs),
                         "cases_X": sum(basis_of[c] == "X" for c in cs), "cases_Z": sum(basis_of[c] == "Z" for c in cs)}

    src = {"path": "release/data/certified_fast_d9.json", "sha256": hashlib.sha256(raw).hexdigest()}
    definition = ("family = class of cases whose syndrome patterns (kind, x, y, round) are equal up to a translation "
                  "in space and time; basis images (square symmetry swapping X and Z stabiliser positions, kind "
                  "swapped) merged by union-find")
    out_f = {"schema": "families-d9/1", "source": src, "definition": definition,
             "basis_symmetries_found": [n for n, _ in syms], "basis_image_merges": image_merges,
             "n_cases": len(sets), "n_detector_labels_checked": n_lab,
             "n_translation_classes_same_basis": n_translation, "n_families": len(fams),
             "family_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
             "script": "data_prep/families_d9.py", "python": sys.version.split()[0], "families": fams}
    out_s = {"schema": "split-d9/1", "source": src, "seed": SEED,
             "method": "per stratum of family bases: families sorted by pattern key, random.Random(seed).shuffle, "
                       "cut round(0.6F) / round(0.2F) / rest",
             "families_file": "data_prep/families_d9.json", "strata": strata_report, "summary": summary,
             "families": split, "cases": dict(sorted(case_split.items()))}
    with open(os.path.join(a.out, "families_d9.json"), "w", encoding="utf-8") as fh:
        json.dump(out_f, fh, indent=1)
    with open(os.path.join(a.out, "split_d9.json"), "w", encoding="utf-8") as fh:
        json.dump(out_s, fh, indent=1)
    print(json.dumps({"labels_checked": n_lab, "translation_classes": n_translation, "families": len(fams),
                      "symmetries": [n for n, _ in syms], "image_merges": len(image_merges),
                      "sizes": sizes, "summary": summary, "strata": strata_report}, indent=1))


if __name__ == "__main__":
    main()
