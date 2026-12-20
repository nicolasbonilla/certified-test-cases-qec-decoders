# -*- coding: utf-8 -*-
"""
e1_a0w.py -- DESCRIPTIVE measurement "A0+W on E1" (osf_registration/ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md, Section 2,
first bullet; reported as a deviation).  Not a frozen program: it lives outside eval_programs/ and changes nothing there.

Definition (fixed before unblinding, quoted):
  "a set counts as fixed by A0+W when, at every p at which it is certified, A0's residual has at most one detection
   event (the fallback then decodes with PyMatching alone, whose correctness on these sets is part of their
   certificates)."
A0+W = the released model A0 with the fallback rule of PREREGISTRATION.md Section 3.7 / 4.1 ("PyMatching alone whenever
the residual has <= 1 detection event"), the rule eval_common.pipeline_outcomes implements as w_wrong.

How it is computed (A0 ONLY; the program refuses any other weights file):
  * the E1 collections and their per-set certified p values come from the FROZEN loader
    eval_programs/e1_certified.build_items, on the same inputs (release/data/certified_fast_d*.json,
    data_prep/split_d9_v2.json, data_prep/h1_certified_sample.json, data_prep/overlap_report_d9.json);
  * each set's syndrome is the XOR of its members (e1_certified._mechs + circuit.symptom_xor, as in e1_certified);
  * A0's residual comes from the FROZEN evaluation path: eval_common.load_eval_net (fp16-rounded weights; identity on
    A0) and eval_common.pipeline_outcomes with an eval_common.Evaluator on CPU (pure f64, pipeline.run_network);
  * fixed  <=>  the set is certified at >= 1 p, and at every certified p the residual has <= 1 detection event.  The
    network does not depend on p, so the residual is the same at both p; the per-p form is kept for fidelity.
Diagnostics (never change "fixed"): PyMatching alone right / A0+W right / pipeline right at each certified p, A0's
residual and pre-decoder frame against the values stored in the data files, and the self-check below.

Self-check: on d9_train + d9_val + d9_test combined, the count must equal the audit's recorded figure "A0+W fixes 321 of
the 490 certified cases (X 195, Z 126)", read from data_prep/overlap_report_d9.json -> fallback_watchdog (written by
data_prep/overlap_groups_d9.py from the stored residuals of release/data/certified_fast_d9.json; quoted in
PREREGISTRATION.md Section 3.7 and paper/retraining/retraining_section.tex).

Usage: python -B e1_a0w.py --src release/src --prep data_prep --weights A0.safetensors --data-dir release/data
           --split data_prep/split_d9_v2.json --h1 data_prep/h1_certified_sample.json
           --overlap data_prep/overlap_report_d9.json --out OUT.json [--collections c1,c2] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(os.path.dirname(HERE), "eval_programs")
A0_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
A0_FILE = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
PS = ("0.003", "0.006")
D9 = ("d9_train", "d9_val", "d9_test")
SRC_MODULES = ("circuit", "encode", "model", "pipeline", "st_reader", "_util")
DATA_FILES = ("certified_fast_d9.json", "certified_fast_d11.json", "certified_fast_d13.json",
              "certified_fast_d13_search.json", "certified_fast_d17.json", "certified_fast_d21.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stored_values(a):
    """id (as e1_certified names it) -> stored residual (detector list) / pre-decoder frame, for comparison only."""
    out = {}
    d9 = json.load(open(os.path.join(a.data_dir, "certified_fast_d9.json"), encoding="utf-8"))
    for s in d9["sets"]:
        out[s["label"]] = {"residual": sorted(s["residual"]), "pre_L": s.get("predecoder_frame")}
    for fname in DATA_FILES[1:]:
        for s in json.load(open(os.path.join(a.data_dir, fname), encoding="utf-8"))["sets"]:
            out["%s:%s" % (fname, s["label"])] = {"residual": sorted(s["residual"]), "pre_L": s.get("predecoder_frame")}
    h1 = json.load(open(a.h1, encoding="utf-8"))
    for b in ("X", "Z"):
        for o in h1["bases"][b]["h1_sample"]:
            out["H1:%s:%d" % (b, o["order_position"])] = {"residual": None, "pre_L": o.get("pre_L")}
    return out


def evaluate(items, ev):
    import numpy as np
    import circuit as C
    import eval_common as EC
    import e1_certified as E1
    groups = {}
    for it in items:
        groups.setdefault((it["d"], it["basis"]), []).append(it)
    res = []
    for (d, b), its in sorted(groups.items()):
        t = time.time()
        mechs = E1._mechs(d, b)
        dets, obs = [], []
        for it in its:
            dv, ov = C.symptom_xor(mechs, it["members"])
            dets.append(np.asarray(dv, dtype=np.uint8))
            obs.append(int(ov[0]))
        dets = np.stack(dets)
        obs = np.asarray(obs, dtype=np.uint8)
        o = EC.pipeline_outcomes(ev, dets, obs, d, d, b, PS)
        for k, it in enumerate(its):
            rw = int(o["residual_events"][k])
            r = {key: it[key] for key in ("id", "collection", "basis", "d", "stratum", "group", "overlap") if key in it}
            r["certified_ps"] = list(it["certified_ps"])
            r["raw_events"] = int(o["raw_events"][k])
            r["residual_events"] = rw
            r["residual"] = [int(x) for x in np.flatnonzero(o["residual"][k])]
            r["pre_L"] = int(o["pre_L"][k])
            r["margin_dec"] = float(o["margin_dec"][k])
            r["per_p"] = {p: {"residual_le_1": rw <= 1,
                              "pm_alone_right": not bool(o["pm_wrong_" + p][k]),
                              "a0w_right": not bool(o["w_wrong_" + p][k]),
                              "pipeline_right": not bool(o["pipe_wrong_" + p][k])} for p in it["certified_ps"]}
            r["fixed"] = bool(it["certified_ps"]) and all(v["residual_le_1"] for v in r["per_p"].values())
            res.append(r)
        print("d=%d %s: %d sets, %.1f s" % (d, b, len(its), time.time() - t), flush=True)
    return res


def summarise(res):
    summ = {}

    def add(key, r):
        s = summ.setdefault(key, {"n": 0, "fixed": 0, "fixed_X": 0, "fixed_Z": 0, "fixed_ids": [],
                                  "diag_fixed_but_pm_alone_wrong_at_a_certified_p": [],
                                  "diag_a0w_right_at_every_certified_p": 0,
                                  "diag_pipeline_right_at_some_certified_p": 0})
        s["n"] += 1
        if r["fixed"]:
            s["fixed"] += 1
            s["fixed_" + r["basis"]] += 1
            s["fixed_ids"].append(r["id"])
            if not all(v["pm_alone_right"] for v in r["per_p"].values()):
                s["diag_fixed_but_pm_alone_wrong_at_a_certified_p"].append(r["id"])
        s["diag_a0w_right_at_every_certified_p"] += int(all(v["a0w_right"] for v in r["per_p"].values()))
        s["diag_pipeline_right_at_some_certified_p"] += int(any(v["pipeline_right"] for v in r["per_p"].values()))

    for r in res:
        add(r["collection"], r)
        if r.get("stratum"):
            add(r["collection"] + "|stratum " + r["stratum"], r)
        if r["collection"] == "h1" and not r.get("overlap"):
            add("h1|without the overlap sets", r)
        if r["collection"] in D9:
            add("d9_combined (self-check)", r)
    for s in summ.values():
        s["fixed_ids"].sort()
        s["fraction"] = round(s["fixed"] / s["n"], 4) if s["n"] else None
    return dict(sorted(summ.items()))


def compare_stored(res, stored):
    """Computed A0 residual / frame vs the values stored in the data files (all were written for A0)."""
    out = {"residual_compared": 0, "residual_differs": [], "pre_L_compared": 0, "pre_L_differs": [],
           "fixed_by_stored_residual_differs": []}
    for r in res:
        s = stored.get(r["id"])
        if s is None:
            continue
        if s["residual"] is not None:
            out["residual_compared"] += 1
            if s["residual"] != r["residual"]:
                out["residual_differs"].append(r["id"])
            if (len(s["residual"]) <= 1) != r["fixed"]:
                out["fixed_by_stored_residual_differs"].append(r["id"])
        if s["pre_L"] is not None:
            out["pre_L_compared"] += 1
            if int(s["pre_L"]) != r["pre_L"]:
                out["pre_L_differs"].append(r["id"])
    return out


def self_check(summ, overlap_path, cert9_sha):
    rep = json.load(open(overlap_path, encoding="utf-8"))
    wd = rep["fallback_watchdog"]
    exp = {"fixed": wd["residual_le_1"], "fixed_X": wd["residual_le_1_X"], "fixed_Z": wd["residual_le_1_Z"],
           "n": wd["cases"]}
    out = {"expected": exp,
           "source": "data_prep/overlap_report_d9.json -> fallback_watchdog (data_prep/overlap_groups_d9.py, D-1, from "
                     "the stored residuals of release/data/certified_fast_d9.json); quoted in osf_registration/"
                     "2026-12-05_preregistration/PREREGISTRATION.md Section 3.7 ('It fixes 321 of the 490 certified "
                     "cases (65.5 %; X 195, Z 126; data_prep/overlap_report_d9.json)') and "
                     "paper/retraining/retraining_section.tex ('it fixes 321 of the 490 certified sets')",
           "report_built_from_certified_sha256": rep["source"]["certified"],
           "report_source_is_this_certified_file": rep["source"]["certified"] == cert9_sha}
    got = summ.get("d9_combined (self-check)")
    if got is None or got["n"] != exp["n"]:
        out.update({"ok": None, "why": "the three d9 collections were not all evaluated (use no --limit and include "
                                       "d9_train, d9_val, d9_test)"})
        return out
    out["got"] = {k: got[k] for k in ("n", "fixed", "fixed_X", "fixed_Z")}
    out["ok"] = all(out["got"][k] == exp[k] for k in exp)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("src", "prep", "weights", "data-dir", "split", "h1", "overlap", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--collections", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    w_sha = sha256_file(a.weights)
    if w_sha != A0_SHA256:
        raise SystemExit("REFUSED: this program is for the released model A0 only (sha256 %s...); got %s"
                         % (A0_SHA256[:8], w_sha))
    for p in (a.src, a.prep, FROZEN, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import eval_common as EC
    import e1_certified as E1
    t0 = time.time()
    a.a5v3 = None                                   # controls are a test of e1_certified's proof path, not a collection
    items = E1.build_items(a)
    net, info = EC.load_eval_net(a.weights)
    ev = EC.Evaluator(net, use_gpu=False)            # CPU: pure f64 (pipeline.run_network), the frozen reference path
    res = evaluate(items, ev)
    summ = summarise(res)
    cert9_sha = sha256_file(os.path.join(a.data_dir, "certified_fast_d9.json"))
    versions = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod in ("stim", "pymatching"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            versions[mod] = None
    out = {
        "program": "eval_programs_extra/e1_a0w.py",
        "program_sha256": sha256_file(os.path.abspath(__file__)),
        "kind": "descriptive (ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md Section 2; reported as a deviation)",
        "definition": "a set counts as fixed by A0+W when, at every p at which it is certified, A0's residual has at "
                      "most one detection event (the fallback then decodes with PyMatching alone, whose correctness "
                      "on these sets is part of their certificates)",
        "model": "A0", "model_info": info,
        "engine": {"name": ev.engine, "f64_rechecks": ev.n_f64_rechecks, "shots": ev.n_shots},
        "frozen_code_sha256": {"eval_programs/e1_certified.py": sha256_file(os.path.join(FROZEN, "e1_certified.py")),
                               "eval_programs/eval_common.py": sha256_file(os.path.join(FROZEN, "eval_common.py")),
                               "data_prep/eval_fp16.py": sha256_file(os.path.join(a.prep, "eval_fp16.py"))},
        "src_sha256": {m + ".py": sha256_file(os.path.join(a.src, m + ".py")) for m in SRC_MODULES},
        "inputs_sha256": dict({"release/data/" + f: sha256_file(os.path.join(a.data_dir, f)) for f in DATA_FILES},
                              **{"split": sha256_file(a.split), "h1": sha256_file(a.h1),
                                 "overlap": sha256_file(a.overlap)}),
        "options": {"collections": a.collections, "limit": a.limit},
        "versions": versions,
        "collections": summ,
        "stored_value_check": compare_stored(res, stored_values(a)),
        "self_check": self_check(summ, a.overlap, cert9_sha),
        "results": res,
        "seconds": round(time.time() - t0, 1),
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    brief = {k: {"n": v["n"], "fixed": v["fixed"]} for k, v in summ.items()}
    sv = out["stored_value_check"]
    print(json.dumps({"collections": brief, "self_check": {k: out["self_check"].get(k) for k in ("expected", "got", "ok")},
                      "stored_value_check": {k: (len(v) if isinstance(v, list) else v) for k, v in sv.items()},
                      "seconds": out["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
