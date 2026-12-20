# -*- coding: utf-8 -*-
"""e2_profile_cpu.py -- CPU cost per shot of the non-network stages of E2 (sampling, encode, postprocess, two PyMatching
decodes), at d = 9, used with the measured GPU forward rate to estimate the throughput of the accelerated E2 (amendment 2).
Usage: python e2_profile_cpu.py SRC OUT_JSON"""
import json
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

import circuit as C  # noqa: E402
import encode as E  # noqa: E402
import pipeline as P  # noqa: E402

out = {}
for p in ("0.006", "0.003", "0.001"):
    circ = C.build_circuit(9, 9, "X", p=float(p))
    mt = P.build_matcher(circ)[0]
    smp = circ.compile_detector_sampler(seed=1)
    n = 16384
    t = time.time()
    dets, obs = smp.sample(n, separate_observables=True)
    dets = np.ascontiguousarray(dets, dtype=np.uint8)
    t_s = time.time() - t
    t = time.time()
    x = np.concatenate([E.encode(dets[i:i + 1024], 9, 9, "X") for i in range(0, n, 1024)])
    t_e = time.time() - t
    dec = np.zeros((n, 4, 9, 9, 9), dtype=np.uint8)
    t = time.time()
    res = np.concatenate([P.postprocess(dets[i:i + 1024], dec[i:i + 1024], 9, 9, "X")[1] for i in range(0, n, 1024)])
    t_p = time.time() - t
    t = time.time()
    P.pm_decode(mt, dets)
    t_m1 = time.time() - t
    t = time.time()
    P.pm_decode(mt, res)
    t_m2 = time.time() - t
    out[p] = {k: round(v / n * 1e6, 2) for k, v in (("sample_us", t_s), ("encode_us", t_e), ("postprocess_us", t_p),
                                                     ("pm_raw_us", t_m1), ("pm_residual_us", t_m2))}
    del x
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("PROFILE_JSON=" + json.dumps(out))
