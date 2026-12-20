# -*- coding: utf-8 -*-
"""
e2_ler.py -- E2 of the frozen plan v3 (§4): sampled logical error rates on per-seed fixed shot lists, with the data
for E4 (negative flips), the guards (§4) and the A0+W comparison (§6 R1).

Shot lists (plan §4 E2 / M3; see DEVIATIONS for the basis/distance suffix): for seed s in 1101..1106 and point
(d, p), each basis b has its own Stim detector sampler of circuit.build_circuit(d, d, b, p) with seed
    int.from_bytes(sha256("E2/<s>/<p>/<b>")[:8], "big") mod 2^63          (d = 9)
    int.from_bytes(sha256("E2/<s>/<p>/<b>/d<d>")[:8], "big") mod 2^63     (d >= 11)
drawn in chunks of CHUNK = 65,536 shots, X and Z alternating.  The list length is set by A0 (role a0):
  d = 9, p = 0.003 and 0.006: until A0's pipeline makes >= 2,600 errors on the list (X + Z), after a full X/Z pair;
  d = 9, p = 0.0015: until >= 1,000 A0 errors;  d = 9, p = 0.001: 3x10^7 shots (1.5x10^7 per basis);
  d = 11, 13, 17, 21, p = 0.003: 10^6 shots (seeds 1101-1103 only).
The lists file records the number of chunks and the sha256 of every chunk's detection bits; role model re-draws the
same chunks and refuses to evaluate if any hash differs (Stim's output depends on its version and SIMD width).

Per (model, list) it stores, over the shots: pipeline wrong, PyMatching alone wrong, A0+W rule wrong (residual <= 1
event -> PyMatching alone), "empty output" (no decision voxel on), and the sums of raw and residual detection events
(SDR, residual load).  Decisions are f64-exact (eval_common.Evaluator).  Optional (§11, descriptive): correlated
PyMatching (--correlated) on the same shots.

Usage:
  python e2_ler.py --role a0 --src SRC --prep PREP --weights A0 --label A0 --out DIR [--seeds 1101,..] [--points ..]
                   [--scale S]      (S < 1 shrinks every target, FOR TESTS ONLY)
  python e2_ler.py --role model --lists DIR/lists.json --src .. --prep .. --weights W --label NAME --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 65536
SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
POINTS = [{"d": 9, "p": "0.006", "rule": "errors", "target": 2600},
          {"d": 9, "p": "0.003", "rule": "errors", "target": 2600},
          {"d": 9, "p": "0.0015", "rule": "errors", "target": 1000},
          {"d": 9, "p": "0.001", "rule": "shots", "target": 30_000_000},
          {"d": 11, "p": "0.003", "rule": "shots", "target": 1_000_000, "seeds": (1101, 1102, 1103)},
          {"d": 13, "p": "0.003", "rule": "shots", "target": 1_000_000, "seeds": (1101, 1102, 1103)},
          {"d": 17, "p": "0.003", "rule": "shots", "target": 1_000_000, "seeds": (1101, 1102, 1103)},
          {"d": 21, "p": "0.003", "rule": "shots", "target": 1_000_000, "seeds": (1101, 1102, 1103)}]


def sampler_seed(s, p, b, d):
    txt = "E2/%d/%s/%s" % (s, p, b) + ("" if d == 9 else "/d%d" % d)
    return int.from_bytes(hashlib.sha256(txt.encode()).digest()[:8], "big") % (2 ** 63)


def list_key(s, pt):
    return "s%d_d%d_p%s" % (s, pt["d"], pt["p"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("a0", "model"), required=True)
    for k in ("src", "prep", "weights", "label", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--lists", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--points", default=None, help="e.g. 9:0.003,9:0.006")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--correlated", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="TESTS ONLY (role a0); the study uses 65,536")
    a = ap.parse_args(argv)
    sys.path[:0] = [a.src, a.prep, HERE]
    import numpy as np
    import circuit as C
    import eval_common as EC
    os.makedirs(a.out, exist_ok=True)
    net, info = EC.load_eval_net(a.weights)
    ev = EC.Evaluator(net, use_gpu=not a.no_gpu)
    lists = json.load(open(a.lists, encoding="utf-8")) if a.lists else {"lists": {}, "chunk": a.chunk}
    chunk = int(lists["chunk"])
    if a.role == "a0" and a.scale != 1.0:
        lists["TEST_ONLY_scale"] = a.scale
    pts = POINTS
    if a.points:
        want = {tuple(x.split(":")) for x in a.points.split(",")}
        pts = [pt for pt in POINTS if (str(pt["d"]), pt["p"]) in want]
    seeds = tuple(int(x) for x in a.seeds.split(",")) if a.seeds else SEEDS
    summary = {"program": "e2_ler.py", "role": a.role, "model": a.label, "model_info": info, "points": {}}
    agree_done = set()
    t0 = time.time()
    for pt in pts:
        d, p = pt["d"], pt["p"]
        for s in seeds:
            if s not in pt.get("seeds", SEEDS):
                continue
            key = list_key(s, pt)
            samplers = {b: C.build_circuit(d, d, b, p=float(p)).compile_detector_sampler(seed=sampler_seed(s, p, b, d))
                        for b in ("X", "Z")}
            rec = {"pipe": [], "pm": [], "w": [], "empty": [], "raw_events": 0, "res_events": 0, "shots": 0,
                   "pipe_errors": 0, "corr": []}
            hashes = []
            k = 0
            target = pt["target"] * (a.scale if a.role == "a0" else 1.0)
            while True:
                if a.role == "model":
                    if k >= lists["lists"][key]["n_chunks"]:
                        break
                for b in ("X", "Z"):
                    dets, obs = samplers[b].sample(chunk, separate_observables=True)
                    dets = np.ascontiguousarray(dets, dtype=np.uint8)
                    obs = np.asarray(obs[:, 0], dtype=np.uint8)
                    hsh = hashlib.sha256(np.packbits(dets, axis=1).tobytes() + np.packbits(obs).tobytes()).hexdigest()
                    hashes.append(hsh)
                    if a.role == "model" and lists["lists"][key]["chunk_sha256"][len(hashes) - 1] != hsh:
                        raise SystemExit("REFUSED: chunk %d of list %s differs from A0's (Stim version/platform?)"
                                         % (len(hashes) - 1, key))
                    if (d, b) not in agree_done:                   # per distance and basis: calibration + agreement
                        summary.setdefault("agreement_checks", {})["d%d_%s" % (d, b)] = ev.agreement_check(dets[:2048], d, d, b)
                        agree_done.add((d, b))
                    o = EC.pipeline_outcomes(ev, dets, obs, d, d, b, (p,))
                    rec["pipe"].append(np.packbits(o["pipe_wrong_" + p]))
                    rec["pm"].append(np.packbits(o["pm_wrong_" + p]))
                    rec["w"].append(np.packbits(o["w_wrong_" + p]))
                    rec["empty"].append(np.packbits(o["n_dec_on"] == 0))
                    rec["raw_events"] += int(o["raw_events"].sum())
                    rec["res_events"] += int(o["residual_events"].sum())
                    rec["shots"] += chunk
                    rec["pipe_errors"] += int(o["pipe_wrong_" + p].sum())
                    if a.correlated:                               # §11 optional, descriptive
                        try:
                            pc = EC.correlated_decode(d, b, p, dets)
                            rec["corr"].append(np.packbits(pc != obs))
                        except Exception as exc:  # noqa: BLE001
                            summary["correlated_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                            a.correlated = False
                k += 1
                if a.role == "a0":
                    if pt["rule"] == "errors" and rec["pipe_errors"] >= target:
                        break
                    if pt["rule"] == "shots" and rec["shots"] >= target:
                        break
            if a.role == "a0":
                lists["lists"][key] = {"seed": s, "d": d, "p": p, "rule": pt["rule"], "target": target,
                                       "n_chunks": k, "shots": rec["shots"], "chunk_sha256": hashes,
                                       "sampler_seeds": {b: sampler_seed(s, p, b, d) for b in ("X", "Z")}}
            np.savez_compressed(os.path.join(a.out, "%s__%s.npz" % (a.label, key)),
                                pipe=np.concatenate(rec["pipe"]), pm=np.concatenate(rec["pm"]),
                                w=np.concatenate(rec["w"]), empty=np.concatenate(rec["empty"]),
                                corr=np.concatenate(rec["corr"]) if rec["corr"] else np.zeros(0, np.uint8),
                                shots=rec["shots"], raw_events=rec["raw_events"], res_events=rec["res_events"])
            summary["points"][key] = {"shots": rec["shots"], "pipeline_errors": rec["pipe_errors"],
                                      "ler": rec["pipe_errors"] / rec["shots"], "raw_events": rec["raw_events"],
                                      "res_events": rec["res_events"],
                                      "sdr": (rec["raw_events"] / rec["res_events"]) if rec["res_events"] else None,
                                      "seconds": round(time.time() - t0, 1)}
            print("[E2] %s %s: %s" % (a.label, key, json.dumps(summary["points"][key])), flush=True)
    summary["f64_rechecks"] = ev.n_f64_rechecks
    summary["shots_evaluated"] = ev.n_shots
    if a.role == "a0":
        json.dump(lists, open(os.path.join(a.out, "lists.json"), "w", encoding="utf-8"), indent=1)
    json.dump(summary, open(os.path.join(a.out, "summary_%s.json" % a.label), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
