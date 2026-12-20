# -*- coding: utf-8 -*-
"""
certify_new_failures.py -- certificates for the NEW failures of a fine-tuned model on the registered E3a list
(registration Section 7, R4: "New failures (E3/E4/E5): reported with their weights and certificates").
Not a registered program (osf_registration/ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md Section 2: a measurement without
a frozen program, reported as a deviation).  Written before unblinding; it runs after unblinding, on set indices
taken from the stored outputs of the frozen e3_search.py e3a.

A new failure of model M: a row of the registered list (e3a_list_d9.npz) that the frozen E3a reports as failing for
M and not for A0.  For each one, the two proofs of the audit, exactly as data_prep/kaggle_certify_h1.py applied them
to A0, here with M's network (the fp16-rounded weights that the frozen evaluation programs use):
  R4.3  certify_interval.certify(..., rigorous=<gmpy2 backend>): every decision interval of the f64 network on one
        side of 0, on the side of the f64 decision;
  R4.4  exact_matching.r44_verdict with MatchingOracle(max_events=24) on the runner matcher at p: the right class of
        the raw syndrome strictly lighter (PyMatching alone right whatever its tie-breaking) and the wrong class of
        the residual strictly lighter (the pipeline wrong).
Certified at p = failing in f64 at p AND R4.3 holds AND R4.4 holds at p, for p = 0.003 and 0.006.
Positive control first, on A0's network: 8 certified audit cases (4 X, 4 Z) must reproduce their stored per-p
"certified"; if they do not, nothing else is computed.

Usage: python certify_new_failures.py --src SRC --prep PREP --evalp EVAL_PROGRAMS --weights W --label L
           --a0-weights W0 --data certified_fast_d9.json --list e3a_list_d9.npz --indices IDX.json --out OUT.json
           [--part k/K] [--limit N] [--hours H] [--workers K] [--control-only]
IDX.json: {"X": [row, ...], "Z": [row, ...]} (rows of the list file), with free "source" fields that are copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

D = T = 9
PS = ("0.003", "0.006")
T0 = time.time()
_W = {}


def log(m):
    print("[CN %8.1fs] %s" % (time.time() - T0, m), flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _init(src, prep, evalp, weights, a0_weights):
    sys.path[:0] = [src, prep, evalp]
    import certify_interval as ci
    import eval_common as EC
    net, info = EC.load_eval_net(weights)
    ci.register("eval", net)
    net0, info0 = EC.load_eval_net(a0_weights)
    ci.register("a0", net0)
    b_, fails = ci.load_rigorous_backend()
    _W.update({"eval": net, "a0": net0, "info": info, "info0": info0, "backend": b_, "backend_failures": fails,
               "st": {}})


def _state(b):
    import circuit as C
    import exact_matching as em
    import pipeline as P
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
    """(which net, basis, members, extra fields) -> record.  The body follows kaggle_certify_h1.certify_one."""
    import numpy as np
    import certify_interval as ci
    import circuit as C
    import encode as E
    import exact_matching as em
    import model as M
    import pipeline as P
    which, b, members, extra = task
    mechs, mts, orc = _state(b)
    dv, ov = C.symptom_xor(mechs, members)
    dets = dv[None, :].astype(np.uint8)
    obs = int(ov[0])
    x = E.encode(dets, D, T, b)
    lg = M.forward(_W[which], x, mode="f64")
    dec = P.threshold(lg)
    pre_L, res = P.postprocess(dets, dec, D, T, b)
    out = dict(extra)
    out.update({"basis": b, "members": [int(m) for m in members], "n_faults": len(members),
                "syndrome_weight": int(dv.sum()), "obs": obs, "pre_L": int(pre_L[0]), "per_p": {}})
    t = time.time()
    try:
        holds, n_unc, ratio, det = ci.certify(which, x[0], dec[0], basis=b, logits_fp64=lg[0], max_listed=5,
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


def summary(recs):
    s = {"done": len(recs), "certified_any": sum(r["certified_any"] for r in recs),
         "failing_f64_any": sum(any(r["per_p"][p]["failing_f64"] for p in PS) for r in recs),
         "r43_holds": sum(r["r43"].get("holds") is True for r in recs), "by_n_faults": {}}
    for p in PS:
        s["certified_" + p] = sum(r["per_p"][p]["certified"] for r in recs)
        s["failing_f64_" + p] = sum(r["per_p"][p]["failing_f64"] for r in recs)
    for k in sorted({r["n_faults"] for r in recs}):
        rk = [r for r in recs if r["n_faults"] == k]
        s["by_n_faults"][str(k)] = {"done": len(rk), "certified_any": sum(r["certified_any"] for r in rk)}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("src", "prep", "evalp", "weights", "label", "a0-weights", "data", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--list")
    ap.add_argument("--indices")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--control-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.control_only and not (a.list and a.indices):
        ap.error("--list and --indices are needed unless --control-only")
    init = (a.src, a.prep, a.evalp, a.weights, a.a0_weights)
    _init(*init)
    import numpy as np
    k, K = (int(v) for v in a.part.split("/"))
    res = {"program": "certify_new_failures.py", "program_sha256": sha256_file(os.path.abspath(__file__)),
           "definition": __doc__, "model": a.label, "model_info": _W["info"], "a0_info": _W["info0"],
           "backend": {"name": _W["backend"].name, "version": _W["backend"].version,
                       "failures": _W["backend_failures"]},
           "part": a.part, "control": [], "bases": {}, "complete": False}

    def save():
        res["seconds"] = round(time.time() - T0, 1)
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, a.out)

    cert = json.load(open(a.data, encoding="utf-8"))["sets"]
    nproc = a.workers or max(1, mp.cpu_count())
    log("backend %s %s; workers %d; model %s" % (_W["backend"].name, _W["backend"].version, nproc, a.label))
    with mp.Pool(nproc, initializer=_init, initargs=init) as pool:
        ctl = [s for s in cert if s["basis"] == "X"][:4] + [s for s in cert if s["basis"] == "Z"][:4]
        outs = pool.map(certify_one, [("a0", s["basis"], s["members"], {}) for s in ctl])
        for s, o in zip(ctl, outs):
            want = {p: bool(s["per_p"][p]["certified"]) for p in PS if p in s["per_p"]}
            got = {p: o["per_p"][p]["certified"] for p in PS}
            res["control"].append({"label": s["label"], "stored": want, "recomputed": got,
                                   "equal": all(got[p] == want[p] for p in want), "r43": o["r43"]})
        res["control_ok"] = all(c["equal"] for c in res["control"])
        log("positive control on A0: %s" % [(c["label"], c["equal"]) for c in res["control"]])
        if not res["control_ok"]:
            res["stop"] = "positive control failed"
            save()
            return 3
        if a.control_only:
            res["complete"] = True
            save()
            return 0
        idx = json.load(open(a.indices, encoding="utf-8"))
        res["indices_source"] = {kk: v for kk, v in idx.items() if kk not in ("X", "Z")}
        res["list_file_sha256"] = sha256_file(a.list)
        z = np.load(a.list)
        stopped = False
        for b in ("X", "Z"):
            rows = sorted(int(v) for v in idx.get(b, []))
            mine = [r for pos, r in enumerate(rows) if pos % K == k]
            if a.limit:
                mine = mine[:a.limit]
            tasks = [("eval", b, [int(v) for v in z[b][r] if v >= 0], {"list_index": r}) for r in mine]
            recs = []
            res["bases"][b] = {"n_new": len(rows), "n_in_part": len(mine), "sets": recs}
            step = max(nproc * 2, 8)
            for s0 in range(0, len(tasks), step):
                if time.time() - T0 > a.hours * 3600:
                    stopped = True
                    break
                recs += pool.map(certify_one, tasks[s0:s0 + step])
                res["bases"][b].update(summary(recs))
                save()
                log("basis %s: %d of %d done, certified %d" % (b, len(recs), len(tasks),
                                                              res["bases"][b]["certified_any"]))
            res["bases"][b].update(summary(recs))
        res["complete"] = not stopped
        res["stopped_at_time_limit"] = stopped
    save()
    log("done (complete: %s)" % res["complete"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
