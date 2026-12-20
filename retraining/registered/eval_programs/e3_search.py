# -*- coding: utf-8 -*-
"""
e3_search.py -- E3 and E5 of the frozen plan v3 (§4).

  e3a     the REGISTERED local-set list (e3a_list_d9.npz, sha256 fbbef6a1...cb5a; content 0dd7c899...6ccd) evaluated
          on one model, identical for every model: a set FAILS when the pipeline is wrong and PyMatching alone is
          right at p = 0.003 or 0.006 (f64-exact decisions, eval_common.Evaluator).  E5 = failing fraction per basis
          and weight, with Clopper-Pearson 95 % intervals (descriptive).  Sets that are certified / H1 sets are
          flagged in the list file.
  singles all single mechanisms at d = 9 (H3, declared seed 1101 of A3 and A2; also A0 for reference)
  pairs   all pairs at d = 9: the audit's validated exhaustive pair program (release/src_pairs_d9/pq_run.py) run
          UNCHANGED except that the weight hash it pins (pq_core.WEIGHTS_SHA256, A0's) is replaced by the evaluated
          model's file hash; every other argument is passed through.
E3b (the audit's A/B/C/D families, "targeted at A0"): see DEVIATIONS (re-evaluation of the stored certified pool and
its stored shifted images, report 72, instead of re-running the audit's search processes).

Usage:
  python e3_search.py e3a --src SRC --prep PREP --weights W --label L --list e3a_list_d9.npz --out OUT [--limit N]
  python e3_search.py singles --src SRC --prep PREP --weights W --label L --out OUT
  python e3_search.py e3b --src SRC --prep PREP --weights W --label L --data certified_fast_d9.json
                      --shift shift_test_sets.json --out OUT
  python e3_search.py pairs --pairs-dir release/src_pairs_d9 --src SRC --weights W -- <pq_run.py arguments>
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PS = ("0.003", "0.006")


def _arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def _setup():
    sys.path[:0] = [_arg("--src"), _arg("--prep"), HERE]
    import eval_common as EC
    net, info = EC.load_eval_net(_arg("--weights"))
    return EC, net, info


def _eval_sets(EC, ev, mechs, sets, b):
    """sets: list of member lists -> boolean array 'fails at p=0.003 or 0.006' and per-p arrays."""
    import numpy as np
    out = {p: np.zeros(len(sets), dtype=bool) for p in PS}
    Dm, Om = mechs.dense_dets(), mechs.dense_obs()[:, 0].astype(np.uint8)    # same XOR as circuit.symptom_xor
    for s0 in range(0, len(sets), 8192):
        ch = sets[s0:s0 + 8192]
        L = max(len(m) for m in ch)
        idx = np.array([list(m) + [-1] * (L - len(m)) for m in ch])
        dets = np.zeros((len(ch), mechs.num_detectors), dtype=np.uint8)
        obs = np.zeros(len(ch), dtype=np.uint8)
        for c in range(L):
            k = idx[:, c] >= 0
            dets[k] ^= Dm[idx[k, c]]
            obs[k] ^= Om[idx[k, c]]
        o = EC.pipeline_outcomes(ev, dets, obs, 9, 9, b, PS)
        for p in PS:
            out[p][s0:s0 + len(ch)] = o["pipe_wrong_" + p] & ~o["pm_wrong_" + p] & dets.any(axis=1)
    return out


def cmd_e3a():
    EC, net, info = _setup()
    import numpy as np
    import circuit as C
    import stats as ST
    z = np.load(_arg("--list"))
    lim = int(_arg("--limit", "0"))
    ev = EC.Evaluator(net)
    res = {"program": "e3_search.py e3a", "model": _arg("--label"), "model_info": info,
           "list_file_sha256": EC.sha256_file(_arg("--list")), "bases": {}}
    t0 = time.time()
    for b in ("X", "Z"):
        arr = z[b][:lim] if lim else z[b]
        mechs = C.mechanisms_from_dem(C.dem_plain(C.build_circuit(9, 9, b, p=0.006)))
        sets = [[int(v) for v in row if v >= 0] for row in arr]
        f = _eval_sets(EC, ev, mechs, sets, b)
        fail = f["0.003"] | f["0.006"]
        w = np.array([len(s) for s in sets])
        by_w = {}
        for k in (3, 4):
            n, m = int((w == k).sum()), int((fail & (w == k)).sum())
            by_w[str(k)] = {"n": n, "failing": m, "fraction": m / n if n else None,
                            "cp95": ST.clopper_pearson(m, n, 0.95) if n else None}
        n, m = len(sets), int(fail.sum())
        res["bases"][b] = {"n": n, "failing": m, "failing_0.003": int(f["0.003"].sum()),
                           "failing_0.006": int(f["0.006"].sum()), "fraction": m / n,
                           "cp95": ST.clopper_pearson(m, n, 0.95), "by_weight": by_w,
                           "failing_indices": np.flatnonzero(fail).tolist(),
                           "failing_flagged_certified": int((fail & z[b + "_is_certified"][:n]).sum()),
                           "failing_flagged_h1": int((fail & z[b + "_is_h1"][:n]).sum())}
    res["f64_rechecks"] = ev.n_f64_rechecks
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(_arg("--out"), "w"), indent=1)
    print(json.dumps({b: {k: v for k, v in r.items() if k != "failing_indices"} for b, r in res["bases"].items()}))


def cmd_singles():
    EC, net, info = _setup()
    import numpy as np
    import circuit as C
    ev = EC.Evaluator(net)
    res = {"program": "e3_search.py singles", "model": _arg("--label"), "model_info": info, "bases": {}}
    for b in ("X", "Z"):
        mechs = C.mechanisms_from_dem(C.dem_plain(C.build_circuit(9, 9, b, p=0.006)))
        f = _eval_sets(EC, ev, mechs, [[i] for i in range(mechs.n)], b)
        fail = f["0.003"] | f["0.006"]
        res["bases"][b] = {"n": mechs.n, "failing": int(fail.sum()), "failing_indices": np.flatnonzero(fail).tolist()}
    json.dump(res, open(_arg("--out"), "w"), indent=1)
    print(json.dumps({b: {"n": r["n"], "failing": r["failing"]} for b, r in res["bases"].items()}))


def cmd_e3b():
    EC, net, info = _setup()
    import circuit as C
    ev = EC.Evaluator(net)
    cert = json.load(open(_arg("--data"), encoding="utf-8"))["sets"]
    shifted = json.load(open(_arg("--shift"), encoding="utf-8")) if _arg("--shift") else {"X": [], "Z": []}
    res = {"program": "e3_search.py e3b", "model": _arg("--label"), "model_info": info, "bases": {}}
    for b in ("X", "Z"):
        mechs = C.mechanisms_from_dem(C.dem_plain(C.build_circuit(9, 9, b, p=0.006)))
        pool = [s["members"] for s in cert if s["basis"] == b]
        f = _eval_sets(EC, ev, mechs, pool, b)
        fs = _eval_sets(EC, ev, mechs, shifted.get(b, []), b) if shifted.get(b) else None
        res["bases"][b] = {"certified_pool": len(pool), "still_failing": int((f["0.003"] | f["0.006"]).sum()),
                           "shifted_sets": len(shifted.get(b, [])),
                           "shifted_failing": int((fs["0.003"] | fs["0.006"]).sum()) if fs else None}
    json.dump(res, open(_arg("--out"), "w"), indent=1)
    print(json.dumps(res["bases"]))


def cmd_pairs():
    pdir = _arg("--pairs-dir")
    sys.path[:0] = [pdir, _arg("--src")]
    import pq_core as Q
    w = _arg("--weights")
    h = hashlib.sha256(open(w, "rb").read()).hexdigest()
    Q.WEIGHTS_SHA256 = h                       # the only change: the evaluated model's weight hash
    import pq_run
    rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--weights" not in rest:
        rest += ["--weights", w]
    print("[E3c] pq_run with weights sha256 %s" % h, flush=True)
    return pq_run.main(rest)


if __name__ == "__main__":
    cmd = sys.argv[1]
    rc = {"e3a": cmd_e3a, "singles": cmd_singles, "e3b": cmd_e3b, "pairs": cmd_pairs}[cmd]()
    sys.exit(rc or 0)
