# -*- coding: utf-8 -*-
"""
e2_ler_fast.py -- ACCELERATED role "model" of e2_ler.py (amendment 2).  Speed-ups only; the outputs must be bit for bit
those of the frozen e2_ler.py --role model on the same lists (checked by e2_equivalence.py; any difference = not used).

What is the same: the shot lists (same samplers, seeds, chunk order, chunk hashes verified), the network decisions
(eval_common.Evaluator, unchanged: GPU engine + f64 recomputation below tau, calibration and agreement check per
(d, basis) on the first 2,048 shots of the basis's first chunk at that distance), the runner matcher, the A0+W rule,
the stored arrays and their byte order (chunks X0, Z0, X1, Z1, ...; packbits per chunk).
What is faster:
  1. the two bases of a list run in two worker processes, each with its own GPU when two are present (T4 x2);
  2. PyMatching alone on the raw syndrome does not depend on the model: its per-shot bits are taken from A0's file of
     the same list (which the frozen program computed), and RECOMPUTED AND COMPARED on the first chunk of every list
     and basis (a difference stops the run);
  3. the A0+W rule then uses those bits.
Correlated matching (§11, optional) is not done here (use e2_ler.py --correlated).

Usage: python e2_ler_fast.py --lists DIR/lists.json --a0-dir DIR --a0-label A0 --src .. --prep .. --weights W
                             --label NAME --out DIR [--seeds ..] [--points ..] [--no-gpu]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def worker(bi, q_in, q_out, args):
    sys.path[:0] = [args["src"], args["prep"], HERE]
    import numpy as np
    import circuit as C
    import e2_ler as E
    import eval_common as EC
    import pipeline as P
    b = "XZ"[bi]
    net, info = EC.load_eval_net(args["weights"])
    dev = None
    if not args["no_gpu"]:
        import torch
        if torch.cuda.is_available():
            dev = "cuda:%d" % (bi % torch.cuda.device_count())
            torch.cuda.set_device(dev)
    ev = EC.Evaluator(net, use_gpu=dev is not None)
    agree = {}
    while True:
        task = q_in.get()
        if task is None:
            break
        key, d, p, s, n_chunks, chunk, hashes, pm_packed = task
        sampler = C.build_circuit(d, d, b, p=float(p)).compile_detector_sampler(seed=E.sampler_seed(s, p, b, d))
        mt = EC.matcher(d, d, b, p)
        pm_all = np.unpackbits(pm_packed)
        out = {"pipe": [], "w": [], "empty": [], "raw": 0, "res": 0, "errors": 0, "pm_checked": None}
        for k in range(n_chunks):
            dets, obs = sampler.sample(chunk, separate_observables=True)
            dets = np.ascontiguousarray(dets, dtype=np.uint8)
            obs = np.asarray(obs[:, 0], dtype=np.uint8)
            hsh = hashlib.sha256(np.packbits(dets, axis=1).tobytes() + np.packbits(obs).tobytes()).hexdigest()
            if hashes[k] != hsh:
                q_out.put(("REFUSED", key, b, "chunk %d hash differs" % k))
                return
            if d not in agree:
                agree[d] = ev.agreement_check(dets[:2048], d, d, b)
            j = 2 * k + bi
            pm = pm_all[j * chunk:(j + 1) * chunk].astype(bool)
            if k == 0:
                pm_new = P.pm_decode(mt, dets) != obs
                out["pm_checked"] = bool(np.array_equal(pm_new, pm))
                if not out["pm_checked"]:
                    q_out.put(("REFUSED", key, b, "PyMatching-alone bits differ from A0's file"))
                    return
            r = ev.run(dets, d, d, b)
            rw = r["residual"].sum(axis=1)
            fin = (r["pre_L"] ^ P.pm_decode(mt, r["residual"])).astype(np.uint8)
            pipe = fin != obs
            out["pipe"].append(np.packbits(pipe))
            out["w"].append(np.packbits(np.where(rw <= 1, pm, pipe)))
            out["empty"].append(np.packbits(r["n_dec_on"] == 0))
            out["raw"] += int(dets.sum())
            out["res"] += int(rw.sum())
            out["errors"] += int(pipe.sum())
        q_out.put(("OK", key, b, out, agree, ev.n_f64_rechecks, ev.n_shots, info))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("lists", "a0-dir", "a0-label", "src", "prep", "weights", "label", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--points", default=None)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args(argv)
    sys.path[:0] = [a.src, a.prep, HERE]
    import numpy as np
    import e2_ler as E
    os.makedirs(a.out, exist_ok=True)
    lists = json.load(open(a.lists, encoding="utf-8"))
    chunk = int(lists["chunk"])
    pts = E.POINTS
    if a.points:
        want = {tuple(x.split(":")) for x in a.points.split(",")}
        pts = [pt for pt in E.POINTS if (str(pt["d"]), pt["p"]) in want]
    seeds = tuple(int(x) for x in a.seeds.split(",")) if a.seeds else E.SEEDS
    ctx = mp.get_context("spawn")
    qi = [ctx.Queue(), ctx.Queue()]
    qo = ctx.Queue()
    wargs = {"src": a.src, "prep": a.prep, "weights": a.weights, "no_gpu": a.no_gpu}
    procs = [ctx.Process(target=worker, args=(bi, qi[bi], qo, wargs)) for bi in (0, 1)]
    for pr in procs:
        pr.start()
    summary = {"program": "e2_ler_fast.py", "role": "model", "model": a.label, "points": {}, "agreement_checks": {}}
    t0 = time.time()
    for pt in pts:
        for s in seeds:
            if s not in pt.get("seeds", E.SEEDS):
                continue
            key = E.list_key(s, pt)
            L = lists["lists"][key]
            n = int(L["n_chunks"])
            a0 = np.load(os.path.join(a.a0_dir, "%s__%s.npz" % (a.a0_label, key)))
            per = chunk // 8
            pm_packed = a0["pm"]
            if len(pm_packed) != 2 * n * per:
                raise SystemExit("REFUSED: A0's file for %s has %d bytes of PyMatching bits, expected %d"
                                 % (key, len(pm_packed), 2 * n * per))
            for bi in (0, 1):       # the worker slices pm by global chunk position (X0, Z0, X1, Z1, ...)
                qi[bi].put((key, pt["d"], pt["p"], s, n, chunk, L["chunk_sha256"][bi::2], pm_packed))
            res = {}
            while len(res) < 2:
                m = qo.get()
                if m[0] != "OK":
                    for q in qi:
                        q.put(None)
                    raise SystemExit("REFUSED: %s %s %s" % (m[1], m[2], m[3]))
                _ok, k_, b, out, agree, n64, nsh, info = m
                res[b] = out
                summary["model_info"] = info
                for dd, v in agree.items():
                    summary["agreement_checks"]["d%d_%s" % (dd, b)] = v
                summary.setdefault("f64_rechecks_by_basis", {})[b] = n64
                summary.setdefault("shots_by_basis", {})[b] = nsh
            inter = lambda name: [res["XZ"[j % 2]][name][j // 2] for j in range(2 * n)]   # noqa: E731
            np.savez_compressed(os.path.join(a.out, "%s__%s.npz" % (a.label, key)),
                                pipe=np.concatenate(inter("pipe")), pm=pm_packed, w=np.concatenate(inter("w")),
                                empty=np.concatenate(inter("empty")), corr=np.zeros(0, np.uint8),
                                shots=2 * n * chunk, raw_events=res["X"]["raw"] + res["Z"]["raw"],
                                res_events=res["X"]["res"] + res["Z"]["res"])
            err = res["X"]["errors"] + res["Z"]["errors"]
            raw, rs = res["X"]["raw"] + res["Z"]["raw"], res["X"]["res"] + res["Z"]["res"]
            summary["points"][key] = {"shots": 2 * n * chunk, "pipeline_errors": err, "ler": err / (2 * n * chunk),
                                      "raw_events": raw, "res_events": rs, "sdr": (raw / rs) if rs else None,
                                      "seconds": round(time.time() - t0, 1)}
            print("[E2fast] %s %s: %s" % (a.label, key, json.dumps(summary["points"][key])), flush=True)
    for q in qi:
        q.put(None)
    for pr in procs:
        pr.join()
    json.dump(summary, open(os.path.join(a.out, "summary_%s.json" % a.label), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
