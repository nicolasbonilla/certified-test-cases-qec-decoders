# -*- coding: utf-8 -*-
"""e2_equivalence.py -- amendment 2: bit-for-bit comparison of two E2 output sets (e.g. the frozen e2_ler.py model run
"A0copy" and the accelerated e2_ler_fast.py run "A0fast") on the same lists.  Every per-shot array (pipeline, PyMatching
alone, A0+W, empty output), the shot counts (stopping points) and the event sums must be identical; the per-point
summaries too.  Usage: python e2_equivalence.py DIR_FROZEN LABEL_FROZEN DIR_FAST LABEL_FAST LISTS_JSON OUT_JSON"""
import json
import os
import sys

import numpy as np


def main(d1, l1, d2, l2, lists_path, out):
    keys = list(json.load(open(lists_path, encoding="utf-8"))["lists"])
    res, ok = {}, True
    for k in keys:
        f1, f2 = os.path.join(d1, "%s__%s.npz" % (l1, k)), os.path.join(d2, "%s__%s.npz" % (l2, k))
        if not (os.path.exists(f1) and os.path.exists(f2)):
            res[k] = "missing"
            ok = False
            continue
        a, b = np.load(f1), np.load(f2)
        eq = {n: bool(np.array_equal(a[n], b[n])) for n in ("pipe", "pm", "w", "empty", "shots", "raw_events", "res_events")}
        res[k] = eq
        ok = ok and all(eq.values())
    s1 = json.load(open(os.path.join(d1, "summary_%s.json" % l1)))["points"]
    s2 = json.load(open(os.path.join(d2, "summary_%s.json" % l2)))["points"]
    summ_eq = {k: all(s1[k][f] == s2[k][f] for f in ("shots", "pipeline_errors", "raw_events", "res_events"))
               for k in keys if k in s1 and k in s2}
    ok = ok and all(summ_eq.values()) and len(summ_eq) == len(keys)
    r = {"identical": ok, "per_list": res, "summaries_equal": summ_eq}
    json.dump(r, open(out, "w"), indent=1)
    print("EQUIV_JSON=" + json.dumps(r))


if __name__ == "__main__":
    main(*sys.argv[1:7])
