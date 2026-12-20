# -*- coding: utf-8 -*-
"""
kaggle_certify_h1.py -- certification of the H1 sample (plan v3 §2.5, procedure written before this ran).  Kaggle CPU;
our code only (release/src).  The two proofs exactly as in the audit:
  R4.3  certify_interval.certify(..., rigorous=<gmpy2 2.2.1 backend>): every decision interval of the f64 network on
        one side of 0, on the side of the f64 decision (no assumption about numpy's tanh/exp);
  R4.4  exact_matching.r44_verdict with MatchingOracle(max_events=24) on the runner matcher at p: the right class of
        the raw syndrome strictly lighter (PyMatching alone right whatever its tie-breaking) and the wrong class of
        the residual strictly lighter (the pipeline wrong).
Certified at p = f64 failing set at p AND R4.3 holds AND R4.4 holds at p.  A positive control first: 8 certified
audit cases (4 X, 4 Z) must reproduce their stored per-p "certified".

Usage: python kaggle_certify_h1.py SRC PREP HITS DATA SPLIT MALL WEIGHTS OUT [N_TARGET] [HOURS]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys
import time
from collections import defaultdict

SRC, PREP, HITS, DATA, SPLIT, MALL, WEIGHTS, OUT = sys.argv[1:9]
N_TARGET = int(sys.argv[9]) if len(sys.argv) > 9 else 300
HOURS = float(sys.argv[10]) if len(sys.argv) > 10 else 9.0
sys.path.insert(0, SRC)
sys.path.insert(1, PREP)
import numpy as np  # noqa: E402

import certify_interval as ci  # noqa: E402
import circuit as C  # noqa: E402
import encode as E  # noqa: E402
import exact_matching as em  # noqa: E402
import model as M  # noqa: E402
import overlap_groups_d9 as OG  # noqa: E402
import pipeline as P  # noqa: E402

D = T = 9
PS = ("0.003", "0.006")
T0 = time.time()
ORDER_SEED = {"X": 20261130, "Z": 20261131}
_W = {}


def log(m):
    print("[H1 %8.1fs] %s" % (time.time() - T0, m), flush=True)


def _init():
    net = M.load_net(WEIGHTS)
    ci.register("fast", net)
    b_, fails = ci.load_rigorous_backend()
    _W.update({"net": net, "backend": b_, "backend_failures": fails, "st": {}})


def _state(b):
    if b not in _W["st"]:
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        orc, mts = {}, {}
        for p in PS:
            cp = C.build_circuit(D, T, b, p=float(p))
            matcher, dem = P.build_matcher(cp)
            mts[p] = matcher
            orc[p] = em.MatchingOracle(matcher, dem=dem, num_detectors=cp.num_detectors, name="d9_%s_p%s" % (b, p),
                                       max_events=24)
        _W["st"][b] = (mechs, mts, orc)
    return _W["st"][b]


def certify_one(task):
    b, members = task
    mechs, mts, orc = _state(b)
    dv, ov = C.symptom_xor(mechs, members)
    dets = dv[None, :].astype(np.uint8)
    obs = int(ov[0])
    x = E.encode(dets, D, T, b)
    lg = M.forward(_W["net"], x, mode="f64")
    dec = P.threshold(lg)
    pre_L, res = P.postprocess(dets, dec, D, T, b)
    out = {"basis": b, "members": list(members), "weight": int(dv.sum()), "obs": obs, "pre_L": int(pre_L[0]),
           "per_p": {}}
    t = time.time()
    try:
        holds, n_unc, ratio, det = ci.certify("fast", x[0], dec[0], basis=b, logits_fp64=lg[0], max_listed=5,
                                              rigorous=_W["backend"])
        out["r43"] = {"holds": bool(holds), "n_uncertain": int(n_unc), "min_ratio": float(ratio),
                      "n_contradicting": int(det.get("n_contradicting", 0)), "min_gap": det.get("min_gap"),
                      "f64_logits_inside": det.get("f64_logits_inside"), "seconds": round(time.time() - t, 2)}
    except Exception as exc:  # noqa: BLE001
        out["r43"] = {"holds": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
    for p in PS:
        fin = int(pre_L[0]) ^ int(P.pm_decode(mts[p], res)[0])
        pm = int(P.pm_decode(mts[p], dets)[0])
        f64 = (fin != obs) and (pm == obs)
        try:
            v = em.r44_verdict(orc[p], dets[0], obs, int(pre_L[0]), res[0])
            r44 = {"holds": v.get("holds"), "decided": v.get("decided"), "reason": v.get("reason"),
                   "gap_s": v.get("gap_s"), "gap_sp": v.get("gap_sp")}
        except Exception as exc:  # noqa: BLE001
            r44 = {"holds": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
        out["per_p"][p] = {"failing_f64": bool(f64), "r44": r44,
                           "certified": bool(f64 and out["r43"].get("holds") is True and r44.get("holds") is True)}
    out["certified_any"] = any(out["per_p"][p]["certified"] for p in PS)
    return out


def build_pool(b, hits, split, mall, certsets, syms):
    """the plan's pool: f64-confirmed, share <= 1 with every training case (translation + symmetry), not certified."""
    mechs, mts, _orc = _state(b)
    conf = []
    for a in range(0, len(hits), 1024):
        ch = hits[a:a + 1024]
        dets = np.zeros((len(ch), mechs.num_detectors), dtype=np.uint8)
        obs = np.zeros(len(ch), dtype=np.uint8)
        for r, h in enumerate(ch):
            dv, ov = C.symptom_xor(mechs, h["members"])
            dets[r], obs[r] = dv, ov[0]
        rn = P.run_network(_W["net"], dets, D, T, b, mode="f64")
        ok = np.zeros(len(ch), dtype=bool)
        for p in PS:
            fin = (rn["pre_L"] ^ P.pm_decode(mts[p], rn["residual"])).astype(np.uint8)
            ok |= (fin != obs) & (P.pm_decode(mts[p], dets) == obs)
        conf += [h for h, o in zip(ch, ok) if o]
    train = [OG.Case(c, b, 9, mall[c]["members"], mall[c]["member_dets"]) for c, p in split.items()
             if p == "train" and mall[c]["basis"] == b]
    pool = []
    for h in conf:
        if (b, tuple(sorted(h["members"]))) in certsets:
            continue
        hc = OG.Case("h", b, 9, h["members"], h["member_dets"])
        sas = [hc.sa if nm == "id" else hc.transformed(f) for nm, f in syms]
        if max(OG.max_shared(sa, c)[0] for c in train for sa in sas) <= 1:
            pool.append(h)
    return conf, pool


def groups_k3(pool, b):
    cases = [OG.Case(str(i), b, 9, h["members"], h["member_dets"]) for i, h in enumerate(pool)]
    by_shape = defaultdict(set)
    for i, c in enumerate(cases):
        for s_, _a in c.sa:
            by_shape[s_].add(i)
    edges = []
    for i, c in enumerate(cases):
        cand = set()
        for s_, _a in c.sa:
            cand |= by_shape[s_]
        for j in cand:
            if j > i and OG.max_shared(c.sa, cases[j])[0] >= 3:
                edges.append((i, j))
    return OG.components(len(cases), edges)


def main():
    _init()
    log("backend %s %s; failures %s" % (_W["backend"].name, _W["backend"].version, _W["backend_failures"]))
    H = json.load(open(HITS, encoding="utf-8"))
    cert = json.load(open(DATA, encoding="utf-8"))["sets"]
    split = json.load(open(SPLIT, encoding="utf-8"))["cases"]
    mall = {r["id"]: r for r in json.load(open(MALL, encoding="utf-8"))["d9"]}
    certsets = {(s["basis"], tuple(sorted(s["members"]))) for s in cert}
    syms = OG.same_basis_symmetries(9)
    res = {"definition": __doc__, "backend": {"name": _W["backend"].name, "version": _W["backend"].version},
           "control": [], "bases": {}}
    nproc = max(1, mp.cpu_count())
    with mp.Pool(nproc, initializer=_init) as pool_ex:
        # positive control
        ctl = [s for s in cert if s["basis"] == "X"][:4] + [s for s in cert if s["basis"] == "Z"][:4]
        outs = pool_ex.map(certify_one, [(s["basis"], s["members"]) for s in ctl])
        for s, o in zip(ctl, outs):
            want = {p: bool(s["per_p"][p]["certified"]) for p in PS if p in s["per_p"]}
            got = {p: o["per_p"][p]["certified"] for p in PS}
            res["control"].append({"label": s["label"], "stored": want, "recomputed": got,
                                   "equal": all(got[p] == want[p] for p in want), "r43": o["r43"]})
        log("positive control: %s" % [(c["label"], c["equal"]) for c in res["control"]])
        if not all(c["equal"] for c in res["control"]):
            res["stop"] = "positive control failed"
            json.dump(res, open(OUT, "w"), indent=1)
            return
        for b in ("X", "Z"):
            conf, pool = build_pool(b, H["bases"][b]["hits"], split, mall, certsets, syms)
            comps = groups_k3(pool, b)
            reps = []
            for comp in comps:
                tups = sorted(tuple(sorted(pool[i]["members"])) for i in comp)
                reps.append((tups[0], len(comp)))
            reps.sort()
            order = list(range(len(reps)))
            random.Random(ORDER_SEED[b]).shuffle(order)
            log("basis %s: hits %d, confirmed %d, pool %d, groups %d" % (b, len(H["bases"][b]["hits"]), len(conf),
                                                                        len(pool), len(reps)))
            results, n_cert, pos = [], 0, 0
            while n_cert < N_TARGET and pos < len(order) and (time.time() - T0) < HOURS * 3600:
                need = N_TARGET - n_cert
                chunk = order[pos:pos + max(nproc * 2, min(need + nproc, 64))]
                outs = pool_ex.map(certify_one, [(b, list(reps[k][0])) for k in chunk])
                for k, o in zip(chunk, outs):
                    pos += 1
                    o.update({"order_position": pos, "group_size": reps[k][1]})
                    results.append(o)
                    if o["certified_any"]:
                        n_cert += 1
                        if n_cert >= N_TARGET:
                            break
                log("basis %s: tried %d, certified %d" % (b, pos, n_cert))
            first = results[:N_TARGET]
            res["bases"][b] = {
                "hits": len(H["bases"][b]["hits"]), "confirmed_f64": len(conf), "pool": len(pool), "groups": len(reps),
                "tried": len(results), "certified_any": n_cert,
                "first_300_drawn": {"n": len(first),
                                    "certified_any": sum(o["certified_any"] for o in first),
                                    "certified_0.003": sum(o["per_p"]["0.003"]["certified"] for o in first),
                                    "certified_0.006": sum(o["per_p"]["0.006"]["certified"] for o in first),
                                    "r43_holds": sum(o["r43"].get("holds") is True for o in first),
                                    "failing_f64_0.003": sum(o["per_p"]["0.003"]["failing_f64"] for o in first),
                                    "failing_f64_0.006": sum(o["per_p"]["0.006"]["failing_f64"] for o in first)},
                "all_tried": {"certified_0.003": sum(o["per_p"]["0.003"]["certified"] for o in results),
                              "certified_0.006": sum(o["per_p"]["0.006"]["certified"] for o in results)},
                "not_certified": [{"members": o["members"], "order_position": o["order_position"],
                                   "r43": o["r43"].get("holds"),
                                   "r44": {p: o["per_p"][p]["r44"].get("holds") for p in PS},
                                   "failing_f64": {p: o["per_p"][p]["failing_f64"] for p in PS}}
                                  for o in results if not o["certified_any"]],
                "h1_sample": [o for o in results if o["certified_any"]],
                "r43_seconds_median": float(np.median([o["r43"].get("seconds", 0) for o in results])) if results else None}
            json.dump(res, open(OUT, "w"), indent=1)
            log("basis %s summary: %s" % (b, json.dumps({k: v for k, v in res["bases"][b].items()
                                                         if k not in ("not_certified", "h1_sample")})))
    json.dump(res, open(OUT, "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
