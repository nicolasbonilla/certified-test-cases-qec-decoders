# -*- coding: utf-8 -*-
"""Synthetic tests of hypotheses.py (numpy; no network): fabricated E1 / E2 outputs with known answers.
  scenario "identity": A2 = A3 = A0  -> H1 not testable, H2a not rejected, guards pass, outcome R1'
  scenario "effect":   A3 fixes half of the H1 groups (A2 none); at low p A3 makes fewer errors than A0 and A2; at
                       0.003/0.006 the same errors as A0; A3 below A0+W -> H1 rejected, chain rejected, outcome R1
  scenario "collapse": like "effect" but A3's output is empty on many shots -> guard fails -> outcome R5
Usage: python test_hypotheses_synthetic.py OUTDIR"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hypotheses as H  # noqa: E402

SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
PS = ("0.006", "0.003", "0.0015", "0.001")


def write_e2(d, label, key, pipe, w=None, empty=None, raw=1000, res=100):
    n = len(pipe)
    np.savez_compressed(os.path.join(d, "%s__%s.npz" % (label, key)), pipe=np.packbits(pipe),
                        pm=np.packbits(np.zeros(n, bool)), w=np.packbits(pipe if w is None else w),
                        empty=np.packbits(np.zeros(n, bool) if empty is None else empty),
                        corr=np.zeros(0, np.uint8), shots=n, raw_events=raw, res_events=res)


def scenario(name, out):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1)
    n = 20000
    lists = {"lists": {}}
    e1 = {}
    groups = ["X:%d" % i for i in range(300)] + ["Z:%d" % i for i in range(300)]
    for s in SEEDS:
        for p in PS:
            key = "s%d_d9_p%s" % (s, p)
            lists["lists"][key] = {}
            base = rng.random(n) < 0.01
            w0 = base | (rng.random(n) < 0.002) if (name != "identity" and p == "0.006") else base.copy()
            write_e2(d, "A0", key, base, w=w0)          # A0+W slightly worse than A3 at 0.006 in "effect"
            if name == "identity":
                a2 = a3 = base
                emp3 = None
            else:
                a2 = base.copy()
                a3 = base.copy()
                if p in ("0.001", "0.0015"):
                    idx = np.flatnonzero(base)
                    a3[idx[: len(idx) // 2]] = False               # A3 fixes half of A0's errors at low p
                emp3 = (rng.random(n) < 0.2) if name == "collapse" else None
            write_e2(d, "A2_%d" % s, key, a2)
            write_e2(d, "A3_%d" % s, key, a3, empty=emp3, res=100 if name != "collapse" else 200)
        for arm in ("A2", "A3"):
            res = []
            for i, g in enumerate(groups):
                fixed = (arm == "A3" and name != "identity" and i % 2 == 0)
                res.append({"collection": "h1", "group": g, "fixed": fixed, "overlap": i < 30})
            e1["%s_%d" % (arm, s)] = os.path.join(d, "e1_%s_%d.json" % (arm, s))
            json.dump({"results": res}, open(e1["%s_%d" % (arm, s)], "w"))
    json.dump(lists, open(os.path.join(d, "lists.json"), "w"))
    cfg = {"e1": e1, "e2_dir": d, "arms": {"A0": "A0", "A2": {str(s): "A2_%d" % s for s in SEEDS},
                                           "A3": {str(s): "A3_%d" % s for s in SEEDS}},
           "descriptive_models": ["A3_1101"], "out": os.path.join(d, "hyp.json")}
    json.dump(cfg, open(os.path.join(d, "cfg.json"), "w"))
    H.main(os.path.join(d, "cfg.json"))
    return json.load(open(os.path.join(d, "hyp.json")))


def main(out):
    r = {}
    a = scenario("identity", out)
    r["identity"] = {"H1": a["H1"].get("verdict"), "H2a": a["H2a"]["rejected"], "guards": a["guards"]["all_ok"],
                     "outcome": a["outcome"],
                     "pass": a["H1"].get("verdict") == "not testable" and not a["H2a"]["rejected"]
                     and a["guards"]["all_ok"] and a["outcome"] == "R1'"}
    b = scenario("effect", out)
    r["effect"] = {"H1_p": b["H1"]["p"], "H1": b["H1"]["rejected"], "H2a": b["H2a"]["rejected"],
                   "H2c": b["H2c"]["rejected"], "H2b": b["H2b"]["rejected"], "outcome": b["outcome"],
                   "pass": b["H1"]["rejected"] and b["H2a"]["rejected"] and b["H2c"]["rejected"] and b["H2b"]["rejected"]
                   and b["outcome"] == "R1"}
    c = scenario("collapse", out)
    r["collapse"] = {"guards": c["guards"]["all_ok"], "outcome": c["outcome"], "pass": c["outcome"] == "R5"}
    print("SYNTH_JSON=" + json.dumps(r))
    return r


if __name__ == "__main__":
    main(sys.argv[1])
