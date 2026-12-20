# -*- coding: utf-8 -*-
"""
kaggle_fresh_search.py -- model-agnostic search for failing sets of the ORIGINAL model A0 at d = 9 (plan v2 E3a/E5,
review 71 critical #2).  Kaggle T4.  Screening only; hits are confirmed afterwards by kaggle_confirm_hits.py with our
validated f64 implementation.

Candidate sets ("local sets", frozen definition): basis X or Z alternately; weight 3 or 4 with probability 1/2 each;
the first member uniform over all mechanisms of the undecomposed DEM of circuit.build_circuit(9, 9, basis, p=0.006);
the other members uniform, without replacement, among the mechanisms whose first detector lies within 4 coordinate
units in x and y and 1 round of the first member's first detector.  RNG: numpy default_rng(20261130 + 1e6*basis +
batch index).  Candidates with an empty syndrome are skipped (counted).

Screen: NVIDIA's released model through NVIDIA's evaluation module with AMP fp16 (shown equal to fp32 and to our f64
on all 979 converted examples, report 70), our runner matcher (PyMatching 2.4.0) at p = 0.003 and 0.006.
Hit = pipeline wrong and PyMatching alone right at either p.

Usage: python kaggle_fresh_search.py NVCODE NVREPO SRC WEIGHTS OUT_JSON HOURS
"""
from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

NVCODE, NVREPO, SRC, WEIGHTS, OUT, HOURS = sys.argv[1:7]
sys.path.insert(0, NVCODE)
sys.path.append(SRC)
os.chdir(NVREPO)

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import torch  # noqa: E402

import circuit as C  # noqa: E402  (our circuit.py; NVIDIA has no module of that name)
from evaluation.logical_error_rate import PreDecoderMemoryEvalModule, _build_stab_maps  # noqa: E402
from export.safetensors_utils import load_safetensors  # noqa: E402

torch.set_grad_enabled(False)
D = T = 9
PS = ("0.003", "0.006")
T0 = time.time()
LOG = []
B = 8192


def log(m):
    line = "[F %7.1fs] %s" % (time.time() - T0, m)
    print(line, flush=True)
    LOG.append(line)


def main():
    budget = float(HOURS) * 3600.0
    obj = load_safetensors(WEIGHTS, device="cuda")
    model = next(o for o in (obj if isinstance(obj, (tuple, list)) else [obj]) if isinstance(o, torch.nn.Module))
    model = model.float().eval().to(memory_format=torch.channels_last_3d)
    maps = _build_stab_maps(D, "XV")
    st = {}
    for bi, b in enumerate(("X", "Z")):
        circ = C.build_circuit(D, T, b, p=0.006)
        mechs = C.mechanisms_from_dem(C.dem_plain(circ))
        lay = C.detector_layout(D, T, b)
        n = mechs.n
        Dm = mechs.dense_dets()
        Om = mechs.dense_obs()[:, 0].astype(np.uint8)
        anc = np.array([[lay["x"][mechs.dets[i][0]], lay["y"][mechs.dets[i][0]], lay["round"][mechs.dets[i][0]]]
                        if mechs.dets[i] else [-99, -99, -99] for i in range(n)])
        nb = []
        for i in range(n):
            d = np.abs(anc - anc[i])
            ok = (d[:, 0] <= 4) & (d[:, 1] <= 4) & (d[:, 2] <= 1)
            ok[i] = False
            nb.append(np.flatnonzero(ok))
        cfg = SimpleNamespace(distance=D, enable_fp16=True, data=SimpleNamespace(code_rotation="XV"),
                              test=SimpleNamespace(meas_basis_test=b, th_data=0.0, th_syn=0.0,
                                                   sampling_mode="threshold", temperature=1.0, n_rounds=T))
        em = PreDecoderMemoryEvalModule(model, cfg, maps, torch.device("cuda")).eval()
        mt = {p: pymatching.Matching.from_detector_error_model(C.dem_for_matching(C.build_circuit(D, T, b, p=float(p))))
              for p in PS}
        st[b] = {"n_mech": n, "Dm": Dm, "Om": Om, "nb": nb, "em": em, "mt": mt, "bi": bi, "batches": 0,
                 "cand": {3: 0, 4: 0}, "empty": 0, "hits": {}, "screen_s": 0.0}
        log("basis %s ready: %d mechanisms, mean neighbours %.1f" % (b, n, float(np.mean([len(x) for x in nb]))))
    t_start = time.time()
    k = 0
    while time.time() - t_start < budget:
        b = "X" if k % 2 == 0 else "Z"
        k += 1
        s = st[b]
        rng = np.random.default_rng(20261130 + 1_000_000 * s["bi"] + s["batches"])
        s["batches"] += 1
        w = np.where(rng.random(B) < 0.5, 3, 4)
        first = rng.integers(0, s["n_mech"], size=B)
        sets = []
        for r in range(B):
            cand = s["nb"][first[r]]
            if len(cand) < w[r] - 1:
                continue
            others = rng.choice(cand, size=w[r] - 1, replace=False)
            sets.append(tuple(sorted([int(first[r])] + [int(o) for o in others])))
        if not sets:
            continue
        L = max(len(x) for x in sets)
        idx = np.array([list(x) + [-1] * (L - len(x)) for x in sets])
        dets = np.zeros((len(sets), s["Dm"].shape[1]), dtype=np.uint8)
        obs = np.zeros(len(sets), dtype=np.uint8)
        for c in range(L):
            m = idx[:, c] >= 0
            dets[m] ^= s["Dm"][idx[m, c]]
            obs[m] ^= s["Om"][idx[m, c]]
        nonempty = dets.any(1)
        for x in sets:
            s["cand"][len(x)] += 1
        s["empty"] += int((~nonempty).sum())
        t1 = time.time()
        dt_ = torch.from_numpy(dets).cuda()
        outs = torch.cat([s["em"](dt_[a:a + 4096]) for a in range(0, len(sets), 4096)]).cpu().numpy()
        pre_L, res = outs[:, 0], np.ascontiguousarray(outs[:, 1:])
        hit = np.zeros(len(sets), dtype=bool)
        which = {}
        for p in PS:
            fin = pre_L ^ s["mt"][p].decode_batch(res)[:, 0].astype(np.uint8)
            pm = s["mt"][p].decode_batch(dets)[:, 0].astype(np.uint8)
            h = (fin != obs) & (pm == obs) & nonempty
            which[p] = h
            hit |= h
        s["screen_s"] += time.time() - t1
        for r in np.flatnonzero(hit):
            key = sets[r]
            e = s["hits"].setdefault(key, {"members": list(key), "p": []})
            for p in PS:
                if which[p][r] and p not in e["p"]:
                    e["p"].append(p)
        if k % 50 == 0:
            log("batches X %d Z %d; candidates X %s Z %s; hits X %d Z %d"
                % (st["X"]["batches"], st["Z"]["batches"], st["X"]["cand"], st["Z"]["cand"], len(st["X"]["hits"]),
                   len(st["Z"]["hits"])))
    res = {"definition": __doc__, "hours_budget": float(HOURS), "search_seconds": time.time() - t_start,
           "bases": {}, "log": LOG}
    for b, s in st.items():
        hits = []
        for key, e in s["hits"].items():
            hits.append({"basis": b, "members": e["members"], "p": e["p"],
                         "member_dets": [np.flatnonzero(s["Dm"][m]).tolist() for m in e["members"]]})
        res["bases"][b] = {"batches": s["batches"], "candidates": s["cand"], "empty": s["empty"],
                           "screen_seconds": s["screen_s"], "hits": hits}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    log("done: %s" % json.dumps({b: {"cand": v["candidates"], "hits": len(v["hits"])} for b, v in res["bases"].items()}))


if __name__ == "__main__":
    main()
