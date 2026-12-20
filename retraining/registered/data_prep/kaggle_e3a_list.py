# -*- coding: utf-8 -*-
"""
kaggle_e3a_list.py -- draw the frozen E3a/E5 candidate list (plan v3 §4 E3, review 73 M8) BEFORE freezing.  Kaggle CPU;
our circuit code only; no model is evaluated.

Generator: exactly the one of kaggle_fresh_search.py (weight 3 or 4 with probability 1/2; first mechanism uniform over
the undecomposed DEM of circuit.build_circuit(9, 9, basis, p=0.006); others uniform without replacement among the
mechanisms whose first detector is within 4 coordinate units in x and y and 1 round), with the NEW numpy seed
30261130 + 10^6·basis_index + batch (batch size 8192, basis_index 0 = X, 1 = Z).  The list = the first 10^6 generated
sets per basis, in generation order.  Flags: equal to a certified set; equal to an H1 sample set.  Output: npz with
members (int32, -1 padded), and its sha256.

Usage: python kaggle_e3a_list.py SRC DATA_JSON H1_JSON OUT_NPZ
"""
from __future__ import annotations

import hashlib
import json
import sys

SRC, DATA, H1, OUT = sys.argv[1:5]
sys.path.insert(0, SRC)
import numpy as np  # noqa: E402

import circuit as C  # noqa: E402

D = T = 9
B = 8192
M = 1_000_000
SEED = 30261130


def main():
    cert = json.load(open(DATA, encoding="utf-8"))["sets"]
    h1 = json.load(open(H1, encoding="utf-8"))
    out = {}
    for bi, b in enumerate(("X", "Z")):
        mechs = C.mechanisms_from_dem(C.dem_plain(C.build_circuit(D, T, b, p=0.006)))
        lay = C.detector_layout(D, T, b)
        n = mechs.n
        anc = np.array([[lay["x"][mechs.dets[i][0]], lay["y"][mechs.dets[i][0]], lay["round"][mechs.dets[i][0]]]
                        if mechs.dets[i] else [-99, -99, -99] for i in range(n)])
        nb = []
        for i in range(n):
            d = np.abs(anc - anc[i])
            ok = (d[:, 0] <= 4) & (d[:, 1] <= 4) & (d[:, 2] <= 1)
            ok[i] = False
            nb.append(np.flatnonzero(ok))
        sets, batch = [], 0
        while len(sets) < M:
            rng = np.random.default_rng(SEED + 1_000_000 * bi + batch)
            batch += 1
            w = np.where(rng.random(B) < 0.5, 3, 4)
            first = rng.integers(0, n, size=B)
            for r in range(B):
                cand = nb[first[r]]
                if len(cand) < w[r] - 1:
                    continue
                others = rng.choice(cand, size=w[r] - 1, replace=False)
                sets.append(sorted([int(first[r])] + [int(o) for o in others]))
                if len(sets) >= M:
                    break
        arr = np.full((M, 4), -1, dtype=np.int32)
        for k, st in enumerate(sets):
            arr[k, :len(st)] = st
        cs = {tuple(sorted(s["members"])) for s in cert if s["basis"] == b}
        hs = {tuple(sorted(o["members"])) for o in h1["bases"][b]["h1_sample"]}
        keys = [tuple(int(v) for v in row if v >= 0) for row in arr]
        out[b] = arr
        out[b + "_is_certified"] = np.array([k in cs for k in keys])
        out[b + "_is_h1"] = np.array([k in hs for k in keys])
        print("basis %s: %d sets from %d batches; certified %d, H1 %d, weight3 %d" % (
            b, M, batch, int(out[b + "_is_certified"].sum()), int(out[b + "_is_h1"].sum()), int((arr[:, 3] < 0).sum())),
            flush=True)
    np.savez_compressed(OUT, **out)
    h = hashlib.sha256()
    for b in ("X", "Z"):
        h.update(out[b].tobytes())
    print("content_sha256(X||Z int32 arrays) = %s" % h.hexdigest())
    print("file_sha256 = %s" % hashlib.sha256(open(OUT, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
