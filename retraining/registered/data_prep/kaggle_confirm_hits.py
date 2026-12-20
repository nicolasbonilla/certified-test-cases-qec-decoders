# -*- coding: utf-8 -*-
"""
kaggle_confirm_hits.py -- confirm the screened hits of kaggle_fresh_search.py with our validated implementation (f64
network, runner matcher) and classify them against the training split v2 (review 71, critical #2).  Kaggle only.

Confirmed = pipeline wrong and PyMatching alone right at p = 0.003 or 0.006, in f64 (screen agreement, not a proof;
certification by the two proofs comes later for the sets that are used).
New family = shares at most 1 fault (translation + same-basis symmetry, overlap_groups_d9.max_shared) with EVERY
training case of split_d9_v2, and is not a certified set.  New-family hits are grouped into components of
"share >= k" for k = 1, 2, 3.

Usage: python kaggle_confirm_hits.py SRC PREP HITS_JSON DATA_JSON SPLIT_V2 MEMBERS_ALL WEIGHTS OUT_JSON
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter

SRC, PREP, HITS, DATA, SPLIT, MALL, WEIGHTS, OUT = sys.argv[1:9]
sys.path.insert(0, SRC)
sys.path.insert(1, PREP)
import numpy as np  # noqa: E402

import circuit as C  # noqa: E402
import model as M  # noqa: E402
import overlap_groups_d9 as OG  # noqa: E402
import pipeline as P  # noqa: E402

D = T = 9
PS = ("0.003", "0.006")
T0 = time.time()


def main():
    H = json.load(open(HITS, encoding="utf-8"))
    cert = json.load(open(DATA, encoding="utf-8"))["sets"]
    split = json.load(open(SPLIT, encoding="utf-8"))["cases"]
    mall = {r["id"]: r for r in json.load(open(MALL, encoding="utf-8"))["d9"]}
    certsets = {(s["basis"], tuple(sorted(s["members"]))) for s in cert}
    net = M.load_net(WEIGHTS)
    syms = OG.same_basis_symmetries(9)
    out = {"bases": {}}
    for b in ("X", "Z"):
        info = H["bases"][b]
        hits = info["hits"]
        cand = sum(int(v) for v in info["candidates"].values())
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        mt = {p: P.build_matcher(C.build_circuit(D, T, b, p=float(p)))[0] for p in PS}
        conf = []
        for a in range(0, len(hits), 1024):
            ch = hits[a:a + 1024]
            dets = np.zeros((len(ch), mechs.num_detectors), dtype=np.uint8)
            obs = np.zeros(len(ch), dtype=np.uint8)
            for r, h in enumerate(ch):
                dv, ov = C.symptom_xor(mechs, h["members"])
                dets[r], obs[r] = dv, ov[0]
            rn = P.run_network(net, dets, D, T, b, mode="f64")
            fl = {}
            for p in PS:
                fin = (rn["pre_L"] ^ P.pm_decode(mt[p], rn["residual"])).astype(np.uint8)
                fl[p] = (fin != obs) & (P.pm_decode(mt[p], dets) == obs)
            for r, h in enumerate(ch):
                ps = [p for p in PS if fl[p][r]]
                if ps:
                    conf.append({**h, "p_f64": ps, "margin_dec": float(rn["margin_dec"][r]),
                                 "weight": int(dets[r].sum()),
                                 "known_certified": (b, tuple(sorted(h["members"]))) in certsets})
        train = [OG.Case(c, b, 9, mall[c]["members"], mall[c]["member_dets"]) for c, p in split.items()
                 if p == "train" and mall[c]["basis"] == b]
        allc = [OG.Case(c, b, 9, mall[c]["members"], mall[c]["member_dets"]) for c in mall if mall[c]["basis"] == b]
        for h in conf:
            hc = OG.Case("hit", b, 9, h["members"], h["member_dets"])
            sa = {nm: (hc.sa if nm == "id" else hc.transformed(f)) for nm, f in syms}
            h["max_shared_train"] = max(OG.max_shared(sa[nm], c)[0] for c in train for nm in sa)
            h["max_shared_any_certified"] = max(OG.max_shared(sa[nm], c)[0] for c in allc for nm in sa)
        new = [h for h in conf if h["max_shared_train"] <= 1 and not h["known_certified"]]
        cases = [OG.Case(str(i), b, 9, h["members"], h["member_dets"]) for i, h in enumerate(new)]
        comps = {}
        for k in (1, 2, 3):
            edges = []
            for i in range(len(cases)):
                for j in range(i + 1, len(cases)):
                    if OG.max_shared(cases[i].sa, cases[j])[0] >= k:
                        edges.append((i, j))
            comps["share_ge_%d" % k] = [len(c) for c in OG.components(len(cases), edges)]
        out["bases"][b] = {
            "candidates": info["candidates"], "candidates_total": cand, "empty": info["empty"],
            "screen_hits": len(hits), "confirmed_f64": len(conf),
            "confirmed_rate_per_candidate": (len(conf) / cand) if cand else None,
            "confirmed_by_weight": dict(Counter(len(h["members"]) for h in conf)),
            "known_certified": sum(h["known_certified"] for h in conf),
            "max_shared_train_hist": dict(Counter(h["max_shared_train"] for h in conf)),
            "max_shared_any_certified_hist": dict(Counter(h["max_shared_any_certified"] for h in conf)),
            "new_family_sets": len(new), "new_family_groups": {k: len(v) for k, v in comps.items()},
            "new_family_group_sizes": comps,
            "new_family_min_margin": min((h["margin_dec"] for h in new), default=None),
            "new_family_sets_list": new[:2000]}
        print("[K %6.1fs] %s: %s" % (time.time() - T0, b, json.dumps({k: v for k, v in out["bases"][b].items()
                                                                       if k not in ("new_family_sets_list",
                                                                                    "new_family_group_sizes")})),
              flush=True)
    out["search_seconds"] = H.get("search_seconds")
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
