# -*- coding: utf-8 -*-
"""
hypotheses.py -- the tests, guards and outcome map of the frozen plan v3 (§5, §6), from the outputs of e1_certified.py
and e2_ler.py.  Nothing is computed on networks here.

Config (JSON): {"e1": {label: path}, "e2_dir": dir, "arms": {"A0": "A0", "A2": {seed: label}, "A3": {seed: label}, ...},
                "e3": {label: path (e3a output)}}
  H1   per H1 group g: Delta_g = mean over the 6 seeds of [fixed(A3_s) - fixed(A2_s)]; testable only with >= 10 non-tied
       groups (G_min); one-sided sign-flip permutation test of the mean over non-tied groups, 1e5 permutations,
       numpy seed 20261201, alpha = 0.025; bootstrap 95 % interval over groups (1e4, same seed); also reported
       without the 30 overlap sets; seed-level sign test (ties against) reported, not deciding.
  H2a  d = 9, strata seed x p in {0.001, 0.0015}: summed discordants A3 vs A0 (exact conditional = MH for matched
       pairs), one-sided, alpha 0.025.   H2c  the same, A3 vs A2.
  H2b  d = 9, p = 0.003 and p = 0.006 separately, counts summed over the six seed lists: upper one-sided 97.5 % limit
       of LER(A3)/LER(A0) (exact conditional) < 1.05 at both.
  Order: H1 at 0.025; separately and whatever H1 gives, H2a -> H2c -> H2b, each at 0.025, each only if the previous
       one is rejected.
  Guards (A3 vs A0, pooled over the six lists; p = 0.001, 0.003, 0.006): SDR >= 0.95 SDR(A0); empty-output fraction
       <= A0's + 0.01; mean residual events <= 1.05 A0's.  Reported, not a guard: "corrects less" index.
  A0+W comparison (R1): LER(A3) vs LER(A0+W) at p = 0.006 pooled, point estimate with the Newcombe paired 95 % interval.
  E4: negative flips (A0 right, model wrong) per model and point.  E2 descriptive: per point exact McNemar (+ mid-p),
       Newcombe intervals, Holm across points.
  Outcome: R1, R1b, R1', R2, R3, R5 (R4 from E3/E4 whenever new failures exist), chosen by the rules of §6.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats as ST  # noqa: E402

ALPHA = 0.025
G_MIN = 10
MARGIN = 1.05


def _bits(npz, key, n):
    import numpy as np
    return np.unpackbits(npz[key])[:n].astype(bool)


def load_e2(e2_dir, label, key):
    import numpy as np
    z = np.load(os.path.join(e2_dir, "%s__%s.npz" % (label, key)))
    n = int(z["shots"])
    return {"n": n, "pipe": _bits(z, "pipe", n), "pm": _bits(z, "pm", n), "w": _bits(z, "w", n),
            "empty": _bits(z, "empty", n), "raw": int(z["raw_events"]), "res": int(z["res_events"])}


def paired(a, b):
    """counts on the same shots: both wrong, only a wrong, only b wrong, both right."""
    return (int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum()))


def h1_test(e1_by_label, a2, a3):
    """a2, a3: {seed: label}.  Returns the H1 record."""
    seeds = sorted(set(a2) & set(a3))
    fix = {}
    for arm, labs in (("A2", a2), ("A3", a3)):
        for s in seeds:
            for r in e1_by_label[labs[s]]["results"]:
                if r["collection"] == "h1":
                    fix[(arm, s, r["group"])] = (bool(r["fixed"]), bool(r.get("overlap")))
    groups = sorted({g for (_a, _s, g) in fix})
    deltas, deltas_no = [], []
    for g in groups:
        dlt = sum(int(fix[("A3", s, g)][0]) - int(fix[("A2", s, g)][0]) for s in seeds) / float(len(seeds))
        deltas.append(dlt)
        if not fix[("A3", seeds[0], g)][1]:
            deltas_no.append(dlt)
    nontied = sum(1 for d in deltas if d != 0)
    rec = {"groups": len(groups), "seeds": seeds, "non_tied": nontied, "testable": nontied >= G_MIN,
           "mean_delta": sum(deltas) / len(deltas) if deltas else 0.0,
           "fixed_rate_A3": sum(int(fix[("A3", s, g)][0]) for s in seeds for g in groups) / max(1, len(seeds) * len(groups)),
           "fixed_rate_A2": sum(int(fix[("A2", s, g)][0]) for s in seeds for g in groups) / max(1, len(seeds) * len(groups))}
    if rec["testable"]:
        t = ST.sign_flip_test(deltas, 100000, 20261201)
        rec.update({"p": t["p"], "rejected": t["p"] <= ALPHA, "ci95": ST.bootstrap_mean_ci(deltas, 10000, 20261201)})
    else:
        rec.update({"p": None, "rejected": False, "verdict": "not testable"})
    rec["without_overlap"] = {"groups": len(deltas_no), "mean_delta": (sum(deltas_no) / len(deltas_no)) if deltas_no else 0.0}
    wins = losses = ties = 0
    for s in seeds:
        fa3 = sum(int(fix[("A3", s, g)][0]) for g in groups)
        fa2 = sum(int(fix[("A2", s, g)][0]) for g in groups)
        wins, losses, ties = wins + (fa3 > fa2), losses + (fa3 < fa2), ties + (fa3 == fa2)
    rec["seed_sign_test"] = {"wins": wins, "losses": losses, "ties": ties,
                             "p_ties_against": ST.sign_test_onesided(wins, losses, ties)}
    return rec


def lowp_test(e2_dir, ref, a3, seeds, ps=("0.001", "0.0015")):
    strata = []
    for s in seeds:
        for p in ps:
            key = "s%d_d9_p%s" % (s, p)
            A = load_e2(e2_dir, a3[s], key)["pipe"]
            R = load_e2(e2_dir, ref[s] if isinstance(ref, dict) else ref, key)["pipe"]
            _both, only_a, only_r, _none = paired(A, R)
            strata.append((only_a, only_r))
    r = ST.mh_discordant_onesided(strata)
    r["rejected"] = r["p_one_sided"] <= ALPHA
    r["strata"] = strata
    return r


def h2b_test(e2_dir, a0, a3, seeds):
    out = {"points": {}}
    ok = True
    for p in ("0.003", "0.006"):
        nb = na = nr = 0
        for s in seeds:
            key = "s%d_d9_p%s" % (s, p)
            A = load_e2(e2_dir, a3[s], key)["pipe"]
            R = load_e2(e2_dir, a0, key)["pipe"]
            b_, a_, r_, _n = paired(A, R)
            nb, na, nr = nb + b_, na + a_, nr + r_
        up = ST.ler_ratio_upper(nb, na, nr, 0.975)
        out["points"][p] = {"n_both": nb, "only_A3": na, "only_A0": nr, "ratio_point": (nb + na) / (nb + nr) if nb + nr else None,
                            "upper_97.5": up, "below_margin": up < MARGIN}
        ok = ok and up < MARGIN
    out["rejected"] = ok
    return out


def guards(e2_dir, a0, a3, seeds):
    out = {}
    allok = True
    for p in ("0.001", "0.003", "0.006"):
        t = {"A0": {"raw": 0, "res": 0, "n": 0, "empty": 0}, "A3": {"raw": 0, "res": 0, "n": 0, "empty": 0}}
        nonempty_a0 = less = 0
        for s in seeds:
            key = "s%d_d9_p%s" % (s, p)
            r0, r3 = load_e2(e2_dir, a0, key), load_e2(e2_dir, a3[s], key)
            for lab, r in (("A0", r0), ("A3", r3)):
                t[lab]["raw"] += r["raw"]
                t[lab]["res"] += r["res"]
                t[lab]["n"] += r["n"]
                t[lab]["empty"] += int(r["empty"].sum())
            nonempty_a0 += int((~r0["empty"]).sum())
            less += int((~r0["empty"] & r3["empty"]).sum())
        sdr = {k: (v["raw"] / v["res"]) if v["res"] else float("inf") for k, v in t.items()}
        emp = {k: v["empty"] / v["n"] for k, v in t.items()}
        load = {k: v["res"] / v["n"] for k, v in t.items()}
        g = {"sdr": sdr, "sdr_ok": sdr["A3"] >= 0.95 * sdr["A0"], "empty_fraction": emp,
             "empty_ok": emp["A3"] <= emp["A0"] + 0.01, "residual_load": load,
             "load_ok": load["A3"] <= 1.05 * load["A0"],
             "corrects_less_index": (less / nonempty_a0) if nonempty_a0 else None}
        g["all_ok"] = g["sdr_ok"] and g["empty_ok"] and g["load_ok"]
        allok = allok and g["all_ok"]
        out[p] = g
    out["all_ok"] = allok
    return out


def a0w_comparison(e2_dir, a0, a3, seeds, p="0.006"):
    import numpy as np
    A3 = np.concatenate([load_e2(e2_dir, a3[s], "s%d_d9_p%s" % (s, p))["pipe"] for s in seeds])
    W = np.concatenate([load_e2(e2_dir, a0, "s%d_d9_p%s" % (s, p))["w"] for s in seeds])
    n11, n10, n01, n00 = paired(A3, W)
    n = len(A3)
    return {"ler_A3": float(A3.mean()), "ler_A0W": float(W.mean()), "diff": float(A3.mean() - W.mean()),
            "newcombe95": ST.newcombe_paired(n11, n10, n01, n00, 0.95), "shots": n,
            "A3_below_A0W": bool(A3.mean() < W.mean())}


def e2_descriptive(e2_dir, model_labels, a0, keys):
    """E2 and E4 per (model, list): LER, vs A0 (exact McNemar two-sided + mid-p, Newcombe paired 95 % interval) and vs
    PyMatching alone; negative flips (A0 right, model wrong).  Holm across the points of each model (descriptive)."""
    out = {}
    for lab in model_labels:
        rows, pv = {}, []
        for key in keys:
            try:
                m, r = load_e2(e2_dir, lab, key), load_e2(e2_dir, a0, key)
            except FileNotFoundError:
                continue
            n11, n10, n01, n00 = paired(m["pipe"], r["pipe"])
            mc = ST.mcnemar_exact(n10, n01)
            rows[key] = {"shots": m["n"], "ler": float(m["pipe"].mean()), "ler_A0": float(r["pipe"].mean()),
                         "ler_pm_alone": float(m["pm"].mean()), "negative_flips_E4": n10, "positive_flips": n01,
                         "mcnemar_p": mc["p_two_sided"], "mcnemar_midp": mc["midp_two_sided"],
                         "newcombe95_diff_vs_A0": ST.newcombe_paired(n11, n10, n01, n00, 0.95),
                         "vs_pm_alone": paired(m["pipe"], m["pm"])}
            pv.append((key, mc["p_two_sided"]))
        rej = ST.holm([p for _k, p in pv], 0.05)
        for (key, _p), rj in zip(pv, rej):
            rows[key]["holm_rejected_descriptive"] = rj
        out[lab] = rows
    return out


def outcome(h1, h2a, h2c, h2b, g, a0w):
    chain_all = h2a["rejected"] and h2c["rejected"] and h2b["rejected"]
    if not g["all_ok"]:
        return "R5"
    if h1.get("verdict") == "not testable":
        return "R1'"
    if h1["rejected"]:
        return "R1" if (chain_all and a0w["A3_below_A0W"]) else "R1b"
    if h2a["rejected"] and not h2c["rejected"]:
        return "R2 (and R3)"
    return "R3"


def main(cfg_path):
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    e1 = {lab: json.load(open(p, encoding="utf-8")) for lab, p in cfg["e1"].items()}
    arms = cfg["arms"]
    a0 = arms["A0"]
    a2 = {int(k): v for k, v in arms["A2"].items()}
    a3 = {int(k): v for k, v in arms["A3"].items()}
    seeds = sorted(set(a2) & set(a3))
    res = {"H1": h1_test(e1, a2, a3)}
    res["H2a"] = lowp_test(cfg["e2_dir"], {s: a0 for s in seeds}, a3, seeds)
    res["H2c"] = lowp_test(cfg["e2_dir"], a2, a3, seeds) if res["H2a"]["rejected"] else {"rejected": False, "not_tested": True}
    res["H2b"] = h2b_test(cfg["e2_dir"], a0, a3, seeds) if res["H2c"]["rejected"] else {"rejected": False, "not_tested": True}
    res["guards"] = guards(cfg["e2_dir"], a0, a3, seeds)
    res["A0W"] = a0w_comparison(cfg["e2_dir"], a0, a3, seeds)
    if cfg.get("descriptive_models"):
        keys = list(json.load(open(os.path.join(cfg["e2_dir"], "lists.json"), encoding="utf-8"))["lists"])
        res["E2_E4"] = e2_descriptive(cfg["e2_dir"], cfg["descriptive_models"], a0, keys)
    res["outcome"] = outcome(res["H1"], res["H2a"], res.get("H2c"), res.get("H2b"), res["guards"], res["A0W"])
    json.dump(res, open(cfg.get("out", "hypotheses_out.json"), "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({k: (v if k == "outcome" else {kk: vv for kk, vv in v.items() if kk in ("rejected", "p", "verdict", "all_ok", "non_tied")})
                      for k, v in res.items()}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
