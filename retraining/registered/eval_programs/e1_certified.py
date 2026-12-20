# -*- coding: utf-8 -*-
"""
e1_certified.py -- E1 of the frozen plan v3 (§4): certified cases, with re-certification of every changed case.

Collections (each reported separately; never pooled across them):
  d9_train / d9_val / d9_test   the 490 certified d = 9 cases by split v2, held-out ones also by stratum (max faults
                                shared with training: "0-1" or "2")
  h1                            the 600 certified H1 sets (group = one set; overlap flag = shares one identical
                                mechanism with a training case, §2.5)
  d13_c                         the 13 d = 13 cases of class (c) (X:21410 excluded, §2.4)
  d11, d13_seen, d13_heldout, d17, d21   the other certified cases by distance / class
  controls_a5v3                 (TEST ONLY, never a result) A5 v3 controls, on which A0 is right: exercises the
                                proof path of "fixed"
"Fixed" (§4 E1, M9): the pipeline is right at EVERY p at which the set is certified for A0, and both proofs certify
that verdict at each of those p:
  R4.3  certify_interval.certify on THIS model's network (fp16-rounded weights, rigorous MPFR backend): every
        decision interval on the side of the f64 decision;
  R4.4r exact class weights (exact_matching.MatchingOracle, up to 24 events): the right class of the raw syndrome
        strictly lighter (PyMatching alone right) AND the right class of the residual strictly lighter (the pipeline
        right), with the same delta rule as exact_matching.r44_verdict.
A proof that does not conclude counts as "not fixed" and is listed.  Cases whose pipeline outcome is unchanged
(still wrong at some certified p) need no proof: they are "not fixed".

Usage: python e1_certified.py --src SRC --prep PREP --weights W --label NAME --data-dir RELEASE_DATA
           --split split_d9_v2.json --h1 h1_certified_sample.json --overlap overlap_report_d9.json --out OUT.json
           [--collections c1,c2] [--limit N] [--a5v3 a5v3_controls_d9.json] [--workers K]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PS = ("0.003", "0.006")
_G = {}


def _mechs(d, b):
    import circuit as C
    key = ("m", d, b)
    if key not in _G:
        _G[key] = C.mechanisms_from_dem(C.dem_plain(C.build_circuit(d, d, b, p=0.006)))
    return _G[key]


def _oracle(d, b, p):
    import circuit as C
    import exact_matching as em
    import pipeline as P
    key = ("o", d, b, p)
    if key not in _G:
        circ = C.build_circuit(d, d, b, p=float(p))
        mt, dem = P.build_matcher(circ)
        _G[key] = em.MatchingOracle(mt, dem=dem, num_detectors=circ.num_detectors, name="d%d_%s_%s" % (d, b, p),
                                    max_events=24)
    return _G[key]


def r44_right(oracle, dets, obs, pre_L, residual):
    import exact_matching as em
    s = oracle.class_weights(dets)
    sp = oracle.class_weights(residual)
    if not (s["decided"] and sp["decided"]):
        return None, "not decided: s: %s; s': %s" % (s.get("reason") or "decided", sp.get("reason") or "decided")
    rs, rsp = int(obs) & 1, (int(obs) ^ int(pre_L)) & 1
    ws = [s["W"][rs], s["W"][1 - rs], sp["W"][rsp], sp["W"][1 - rsp]]
    forced = None if oracle.derived_delta else em._fallback_delta(ws)
    c1, _ = oracle.strictly_lighter(ws[0], ws[1], delta=forced)
    c2, _ = oracle.strictly_lighter(ws[2], ws[3], delta=forced)
    return bool(c1 and c2), ("pm right %s, pipeline right %s" % (c1, c2))


def _init(src, prep, weights):
    sys.path[:0] = [src, prep, HERE]
    import certify_interval as ci
    import eval_common as EC
    net, info = EC.load_eval_net(weights)
    ci.register("eval", net)
    b, _f = ci.load_rigorous_backend()
    _G.update({"net": net, "info": info, "backend": b})


def evaluate_one(item):
    import numpy as np
    import certify_interval as ci
    import circuit as C
    import encode as E
    import model as M
    import pipeline as P
    import eval_common as EC
    d, b = item["d"], item["basis"]
    mechs = _mechs(d, b)
    dv, ov = C.symptom_xor(mechs, item["members"])
    dets = dv[None, :].astype(np.uint8)
    obs = int(ov[0])
    x = E.encode(dets, d, d, b)
    lg = M.forward(_G["net"], x, mode="f64")
    dec = P.threshold(lg)
    pre_L, res = P.postprocess(dets, dec, d, d, b)
    out = {k: item[k] for k in ("id", "collection", "basis", "d", "stratum", "group", "overlap") if k in item}
    out["certified_ps"] = item["certified_ps"]
    out["pipeline_right"] = {}
    for p in item["certified_ps"]:
        mt = EC.matcher(d, d, b, p)
        out["pipeline_right"][p] = bool((int(pre_L[0]) ^ int(P.pm_decode(mt, res)[0])) == obs)
    out["candidate_fixed"] = bool(item["certified_ps"]) and all(out["pipeline_right"].values())
    out["fixed"] = False
    if not out["candidate_fixed"]:
        out["reason"] = "pipeline still wrong at a certified p"
        return out
    t = time.time()
    try:
        holds, n_unc, ratio, det = ci.certify("eval", x[0], dec[0], basis=b, logits_fp64=lg[0], max_listed=3,
                                              rigorous=_G["backend"])
        out["r43"] = {"holds": bool(holds), "n_uncertain": int(n_unc), "seconds": round(time.time() - t, 2)}
    except Exception as exc:  # noqa: BLE001
        out["r43"] = {"holds": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}
    out["r44r"] = {}
    ok = out["r43"].get("holds") is True
    for p in item["certified_ps"]:
        try:
            v, why = r44_right(_oracle(d, b, p), dets[0], obs, int(pre_L[0]), res[0])
        except Exception as exc:  # noqa: BLE001
            v, why = None, "%s: %s" % (type(exc).__name__, str(exc)[:200])
        out["r44r"][p] = {"holds": v, "detail": why}
        ok = ok and v is True
    out["fixed"] = bool(ok)
    out["reason"] = "fixed (both proofs)" if ok else "proof did not conclude or failed (listed)"
    return out


def build_items(a):
    items = []
    data = a.data_dir
    split = json.load(open(a.split, encoding="utf-8"))
    cert9 = json.load(open(os.path.join(data, "certified_fast_d9.json"), encoding="utf-8"))["sets"]
    train_members = {s["label"]: set(s["members"]) for s in cert9 if split["cases"].get(s["label"]) == "train"}
    for s in cert9:
        part = split["cases"][s["label"]]
        h = split["heldout_overlap"].get(s["label"])
        strat = None if h is None else ("0-1" if h["max_shared_with_train"] <= 1 else "2")
        items.append({"id": s["label"], "collection": "d9_" + part, "basis": s["basis"], "d": 9,
                      "members": s["members"], "stratum": strat,
                      "certified_ps": [p for p in PS if s["per_p"].get(p, {}).get("certified")]})
    h1 = json.load(open(a.h1, encoding="utf-8"))
    for b in ("X", "Z"):
        tb = [m for lab, m in train_members.items() if lab.startswith(b + ":")]
        for o in h1["bases"][b]["h1_sample"]:
            ov = any(set(o["members"]) & m for m in tb)
            items.append({"id": "H1:%s:%d" % (b, o["order_position"]), "collection": "h1", "basis": b, "d": 9,
                          "members": o["members"], "group": "%s:%d" % (b, o["order_position"]), "overlap": bool(ov),
                          "certified_ps": [p for p in PS if o["per_p"][p]["certified"]]})
    rep = json.load(open(a.overlap, encoding="utf-8"))
    cls = {e["id"]: e for e in rep["dge11"]}
    seen = set()
    for fname in ("certified_fast_d11.json", "certified_fast_d13.json", "certified_fast_d13_search.json",
                  "certified_fast_d17.json", "certified_fast_d21.json"):
        dd = json.load(open(os.path.join(data, fname), encoding="utf-8"))
        d = int(dd["distance"])
        for s in dd["sets"]:
            key = (d, s["basis"], tuple(sorted(s["members"])))
            if key in seen:
                continue                                        # one set is in both d = 13 files (§2.4)
            seen.add(key)
            cid = "%s:%s" % (fname, s["label"])
            c = cls.get(cid, {}).get("class")
            if d == 13:
                if c == "no_d9_image":
                    if s["label"].endswith("X:21410"):
                        continue                                # excluded (§2.4)
                    col = "d13_c"
                elif c == "image_of_heldout_d9":
                    col = "d13_heldout"
                else:
                    col = "d13_seen"
            else:
                col = "d%d" % d
            items.append({"id": cid, "collection": col, "basis": s["basis"], "d": d, "members": s["members"],
                          "certified_ps": [p for p in PS if s["per_p"].get(p, {}).get("certified")]})
    if a.a5v3:
        for c in json.load(open(a.a5v3, encoding="utf-8"))["controls"]:
            items.append({"id": c["label"], "collection": "controls_a5v3", "basis": c["basis"], "d": 9,
                          "members": c["members"], "certified_ps": list(PS)})
    if a.collections:
        keep = set(a.collections.split(","))
        items = [i for i in items if i["collection"] in keep]
    if a.limit:
        by = {}
        for i in items:
            by.setdefault(i["collection"], []).append(i)
        items = [i for v in by.values() for i in v[:a.limit]]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("src", "prep", "weights", "label", "data-dir", "split", "h1", "overlap", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--collections", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--a5v3", default=None)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    a = ap.parse_args(argv)
    sys.path[:0] = [a.src, a.prep, HERE]
    items = build_items(a)
    t0 = time.time()
    with mp.Pool(a.workers, initializer=_init, initargs=(a.src, a.prep, a.weights)) as pool:
        res = pool.map(evaluate_one, sorted(items, key=lambda i: (i["d"], i["basis"])), chunksize=4)
    _init(a.src, a.prep, a.weights)
    summ = {}
    for r in res:
        key = r["collection"] + ("" if not r.get("stratum") else "|stratum " + r["stratum"])
        s = summ.setdefault(key, {"n": 0, "fixed": 0, "candidate_fixed": 0, "proof_not_concluded": 0})
        s["n"] += 1
        s["fixed"] += int(r["fixed"])
        s["candidate_fixed"] += int(r["candidate_fixed"])
        s["proof_not_concluded"] += int(r["candidate_fixed"] and not r["fixed"])
    h1 = [r for r in res if r["collection"] == "h1"]
    if h1:
        summ["h1|without the 30 overlap sets"] = {"n": sum(1 for r in h1 if not r.get("overlap")),
                                                  "fixed": sum(1 for r in h1 if r["fixed"] and not r.get("overlap"))}
    out = {"program": "e1_certified.py", "model": a.label, "model_info": _G["info"], "summary": summ,
           "results": res, "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"model": a.label, "summary": summ, "seconds": out["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
