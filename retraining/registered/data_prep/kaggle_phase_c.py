# -*- coding: utf-8 -*-
"""
kaggle_phase_c.py -- PHASE C (after review 68).  Kaggle only; our code (release/src) only.

  A-4  TARGET CHECK, our route: trainY used as the pre-decoder decisions in our pipeline.postprocess (the audit's
       validated re-implementation of NVIDIA's residual); required: residual = 0, pre_L = logical flip.
  A-5  Released model A0: our f64 forward on the stored syndrome vs NVIDIA's fp32 forward (phase B2) on NVIDIA's
       input, decision by decision; pipeline outcome (our matcher, p = 0.003 and 0.006) from BOTH routes' residuals:
       every certified case must fail at each p it is certified at (PyMatching alone right); every A5 control must be
       right at both p.
  B-10 Nearest-variant memoriser on held-out cases (split_d9_v2): decisions = NVIDIA target of the members shared
       with the nearest training case (>= 2 shared), then PyMatching; "fixed" = pipeline right at every certified p.
  B-7  A0's weights are fp16-exact, so rounding to fp16 is the identity (checked); the fp16-rounding helper used for
       fine-tuned models (data_prep/eval_fp16.py) is checked to give identical logits on A0.

Usage: python kaggle_phase_c.py SRC PREP_DIR(eval_fp16.py) PHASE_A2_JSON TARGETS_JSON PHASE_C_INPUTS SPLIT_V2 WEIGHTS OUT
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict

SRC, PREP, A2JSON, TJSON, CIN, SPLITV2, WEIGHTS, OUT = sys.argv[1:9]
sys.path.insert(0, SRC)
sys.path.insert(1, PREP)

import numpy as np  # noqa: E402

import circuit as C  # noqa: E402
import encode as E  # noqa: E402
import eval_fp16  # noqa: E402
import model as M  # noqa: E402
import pipeline as P  # noqa: E402

D = T = 9
NDET = 2 * T * 40
PS = ("0.003", "0.006")
T0 = time.time()
LOG = []


def log(msg):
    line = "[C %7.1fs] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    LOG.append(line)


def main():
    A = json.load(open(A2JSON, encoding="utf-8"))
    TJ = json.load(open(TJSON, encoding="utf-8"))
    SP = json.load(open(SPLITV2, encoding="utf-8"))
    ci = np.load(CIN, allow_pickle=False)
    ids = [str(s) for s in ci["id"]]
    row = {c: i for i, c in enumerate(ids)}
    exs = {e["id"]: e for e in TJ["examples"]}
    certp = {r["id"]: r["certified_at"] for r in A["records"]}
    net = M.load_net(WEIGHTS)
    matchers = {(b, p): P.build_matcher(C.build_circuit(D, T, b, p=float(p)))[0] for b in ("X", "Z") for p in PS}
    res = {"A4_our_route": Counter(), "A5": Counter(), "A5_disagreements": [], "B10": {}, "B7": {}}

    def dets_of(lists):
        a = np.zeros((len(lists), NDET), dtype=np.uint8)
        for i, dl in enumerate(lists):
            a[i, dl] = 1
        return a

    for b in ("X", "Z"):
        ex = [exs[c] for c in ids if exs[c]["basis"] == b]
        if not ex:
            continue
        rows = [row[e["id"]] for e in ex]
        dets = dets_of([e["syndrome"] for e in ex])
        flip = np.array([e["logical_flip"] for e in ex], dtype=np.uint8)
        # A-4: target as decisions
        pre_t, res_t = P.postprocess(dets, ci["trainY"][rows].astype(np.uint8), D, T, b)
        for i, e in enumerate(ex):
            k = e["kind"]
            res["A4_our_route"][k + "_n"] += 1
            res["A4_our_route"][k + "_residual_zero"] += int(res_t[i].sum() == 0)
            res["A4_our_route"][k + "_preL_equal"] += int(pre_t[i] == flip[i])
        # A-5: A0 both routes
        lg = M.forward(net, E.encode(dets, D, T, b), mode="f64")
        dec = P.threshold(lg)
        pre_o, res_o = P.postprocess(dets, dec, D, T, b)
        nv_dec = ci["a0_dec"][rows]
        nv_res = ci["a0_res"][rows]
        nv_pre = ci["a0_pre"][rows]
        margin = np.abs(lg).reshape(len(ex), -1).min(axis=1)
        for p in PS:
            mt = matchers[(b, p)]
            fin_o = pre_o ^ P.pm_decode(mt, res_o)
            fin_n = nv_pre ^ P.pm_decode(mt, nv_res)
            pm = P.pm_decode(mt, dets)
            for i, e in enumerate(ex):
                k = e["kind"]
                if k == "certified" and p not in certp.get(e["id"], []):
                    continue
                want_fail = k == "certified"
                ok_o = (fin_o[i] != flip[i]) == want_fail and pm[i] == flip[i]
                ok_n = (fin_n[i] != flip[i]) == want_fail and pm[i] == flip[i]
                res["A5"]["%s_p%s_n" % (k, p)] += 1
                res["A5"]["%s_p%s_ok_our_f64" % (k, p)] += int(ok_o)
                res["A5"]["%s_p%s_ok_nvidia_fp32" % (k, p)] += int(ok_n)
                if not (ok_o and ok_n):
                    res["A5_disagreements"].append({"id": e["id"], "p": p, "our_ok": bool(ok_o),
                                                    "nvidia_ok": bool(ok_n)})
        for i, e in enumerate(ex):
            k = e["kind"]
            same = bool(np.array_equal(dec[i].astype(np.uint8), nv_dec[i]))
            res["A5"][k + "_decisions_equal_our_f64_vs_nvidia_fp32"] += int(same)
            res["A5"][k + "_residual_equal"] += int(np.array_equal(res_o[i], nv_res[i]) and pre_o[i] == nv_pre[i])
            if not same:
                res["A5_disagreements"].append({"id": e["id"], "decisions_differ_at":
                                                int((dec[i].astype(np.uint8) != nv_dec[i]).sum()),
                                                "min_abs_logit": float(margin[i])})
        log("basis %s: A-4 and A-5 done (%d examples)" % (b, len(ex)))

    # B-10 nearest-variant memoriser
    sub_ids = [str(s) for s in ci["sub_id"]]
    sub_row = {c: i for i, c in enumerate(sub_ids)}
    by = defaultdict(Counter)
    for cid, h in SP["heldout_overlap"].items():
        part = SP["cases"][cid]
        e = exs.get(cid)
        if e is None:
            continue
        stratum = "0-1" if h["max_shared_with_train"] <= 1 else ("2" if h["max_shared_with_train"] == 2 else "3+")
        by[(part, stratum)]["cases"] += 1
        if h["max_shared_with_train"] < 2 or cid not in sub_row:
            continue
        dets = dets_of([e["syndrome"]])
        decs = ci["sub_Y"][[sub_row[cid]]].astype(np.uint8)
        pre, rr = P.postprocess(dets, decs, D, T, e["basis"])
        fixed = True
        for p in certp[cid]:
            fin = pre ^ P.pm_decode(matchers[(e["basis"], p)], rr)
            fixed = fixed and int(fin[0]) == int(e["logical_flip"])
        by[(part, stratum)]["memoriser_fixed"] += int(fixed)
    res["B10"] = {"%s|%s" % k: dict(v) for k, v in sorted(by.items())}

    # B-7
    rn = eval_fp16.round_net_fp16(net)
    x = E.encode(dets_of([exs[c]["syndrome"] for c in ids[:16]]), D, T, exs[ids[0]]["basis"])
    res["B7"] = {"a0_is_fp16_exact": bool(net.is_fp16_exact()),
                 "rounded_logits_identical": bool(np.array_equal(M.forward(net, x, mode="f64"),
                                                                 M.forward(rn, x, mode="f64")))}
    res["A4_our_route"] = dict(res["A4_our_route"])
    res["A5"] = dict(res["A5"])
    res["log"] = LOG
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    log("A4 %s; A5 %s; B10 %s; B7 %s" % (res["A4_our_route"], res["A5"], res["B10"], res["B7"]))


if __name__ == "__main__":
    main()
