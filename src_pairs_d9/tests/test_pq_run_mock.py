#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure tests of pq_run.py's bookkeeping with FAKE modules in place of the network, the circuits and the matcher (no
network is evaluated, nothing is simulated or decoded): the whole loop on a small fake model of 30 and 29 mechanisms
in blocks of 100 pairs -- every pair once, every screen-failing pair re-evaluated, the counts against a brute-force
recount, resume after a cut (signal, block limit) giving the same records as an uninterrupted run, the stop on a
disagreement and the refusal to resume after it, the timing mode and its ledger, the case (a) sentence.

    python -I -B src/tests/test_pq_run_mock.py
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402

D, T = 9, 9
NDET, NVOX = 2 * T * 40, 4 * T * D * D
FAKE = {"quiet": False, "disagree": None, "interrupt_after": None, "launches": 0}


def _g(x):
    """The fake network: a fixed local function of the input (float64)."""
    B = x.shape[0]
    f = np.asarray(x, dtype=np.float64).reshape(B, -1)
    out = np.full((B, NVOX), -0.5)
    if not FAKE["quiet"]:
        out[:, :NDET] += 0.8 * f[:, :NDET]
        out[:, :NDET - 1] += 0.3 * f[:, 1:NDET]
        out[:, :20] += 0.4901 * f[:, 700:720]           # a decision 0.0099 below the threshold: inside the margin
    return out.reshape(B, 4, T, D, D)


def _install_fakes():
    enc = types.ModuleType("encode")

    def encode(dets, d, t, b):
        dets = np.asarray(dets)
        x = np.zeros((dets.shape[0], 4, t, d, d), dtype=np.float32)
        x.reshape(dets.shape[0], -1)[:, :dets.shape[1]] = dets
        return x

    def decision_voxel_mask(d, t, b):
        m = np.zeros((4, t, d, d), dtype=bool)
        m.reshape(-1)[:1000] = True
        return m
    enc.encode, enc.decision_voxel_mask = encode, decision_voxel_mask

    mdl = types.ModuleType("model")
    mdl.load_net = lambda path, require_release_shape=True, expect_sha256=None: types.SimpleNamespace(sha256="fake")
    mdl.forward_batched = lambda net, x, mode="f64", bias_mode="fused", batch=None: _g(x)

    pl = types.ModuleType("pipeline")

    def postprocess(dets, dec, d, t, b):
        flat = np.asarray(dec).reshape(dec.shape[0], -1)
        return (flat[:, :NDET].sum(axis=1) & 1).astype(np.uint8), (np.asarray(dets) ^ flat[:, :NDET]).astype(np.uint8)

    def pm_decode(matcher, dets):
        return ((np.asarray(dets)[:, ::7].sum(axis=1) + int(matcher)) & 1).astype(np.uint8)
    pl.postprocess, pl.pm_decode = postprocess, pm_decode
    pl.threshold = lambda lg: (np.asarray(lg) >= 0).astype(np.uint8)

    st_ = types.ModuleType("screen_torch")

    class _H(object):
        def __init__(self, a):
            self.a = a

        def result(self):
            return self.a

    class TorchScreen(object):
        def __init__(self, net, device="auto", dtype="float32", require_gpu=False, **kw):
            self.device, self.dtype_name = device, dtype

        def logits(self, x):
            return _g(x).astype(np.float32)

        def launch(self, x):
            FAKE["launches"] += 1
            if FAKE["interrupt_after"] is not None and FAKE["launches"] >= FAKE["interrupt_after"]:
                import pq_run
                pq_run._STOP["signal"] = 15
            return _H(self.logits(x))

        def block_shots(self, *a):
            return 64

        def info(self):
            return {"device": self.device, "gpu_name": "fake", "tf32_probe_exact": True}

    def compare_logits(l32, l64, decmask, margin=0.014, near=1.0):          # the logic of screen_torch.compare_logits
        dm = np.asarray(decmask, dtype=bool).reshape(-1)
        N = int(np.asarray(l64).shape[0])
        a = np.asarray(l32).reshape(N, -1)[:, dm].astype(np.float64)
        b = np.asarray(l64, dtype=np.float64).reshape(N, -1)[:, dm]
        diff = np.abs(a - b)
        near_mask = np.abs(b) < float(near)
        fin = np.isfinite(a)
        flip = ((a >= 0.0) != (b >= 0.0)) | ~fin
        outside = (np.abs(a) > float(margin)) | ~fin
        return {"delta_near": np.where(near_mask, diff, 0.0).max(axis=1), "delta_all": diff.max(axis=1),
                "flips_outside": (flip & outside).sum(axis=1), "flips_inside": (flip & ~outside).sum(axis=1),
                "in_margin32": (~outside).any(axis=1), "min_abs32": np.where(fin, np.abs(a), np.inf).min(axis=1),
                "min_abs64": np.abs(b).min(axis=1)}

    def violations(cmp, near_limit=1e-3, all_limit=1e-2):
        dn, da = np.asarray(cmp["delta_near"]), np.asarray(cmp["delta_all"])
        return (dn > near_limit) | (da > all_limit) | ~np.isfinite(dn) | ~np.isfinite(da) | (cmp["flips_outside"] > 0)

    st_.TorchScreen, st_.compare_logits, st_.violations = TorchScreen, compare_logits, violations
    st_.first_differences = lambda *a, **k: []
    st_.port_zero_syndrome = lambda scr, d, t, b: {"n_decisions_on": 0, "non_finite": 0}

    fr = types.ModuleType("f_reeval")

    class Reevaluator(object):
        def __init__(self, spec, d, t, workers=1, blas_threads=1, net=None, log=None, stop_asked=None):
            self.done, self.mode, self.n = [], "inline", 0

        def start(self):
            return "inline"

        def submit(self, jid, basis, dets):
            x = encode(dets, D, T, basis)
            lg = _g(x).reshape(len(dets), NVOX)
            if FAKE["disagree"] is not None and FAKE["disagree"][0] == basis:
                lg = lg.copy()
                lg[:, 5] += 2.0
            dec = (lg >= 0).astype(np.uint8).reshape(len(dets), 4, T, D, D)
            pre, res = postprocess(dets, dec, D, T, basis)
            self.done.append((jid, {"pre_L": pre, "residual": res, "logits": lg, "seconds": 0.001 * len(dets)}))

        def collect(self, wait=False, max_wait_s=5.0):
            out, self.done = self.done, []
            return out

        def pending_passes(self):
            return 0

        def pending_jobs(self):
            return len(self.done)

        def info(self):
            return {"mode": "inline"}

        def close(self):
            pass
    fr.Reevaluator = Reevaluator

    sw = types.ModuleType("scan_weight1")
    sw.zero_syndrome_check = lambda net, d, t, b, lp, bias: {"f64": {"n_decisions_on": 0}}

    s4 = types.ModuleType("search4")

    class State(object):
        def __init__(self, b, n):
            rng = np.random.default_rng(7 if b == "X" else 8)
            self.n_mech, self.ndet = n, NDET
            self.sym = np.zeros((n + 1, NDET), dtype=np.uint8)
            for m in range(n):
                self.sym[m, rng.choice(NDET, size=3, replace=False)] = 1
            self.sym[3, 700] = 1                               # some mechanisms reach the in-margin input
            self.obsv = np.zeros(n + 1, dtype=np.uint8)
            self.obsv[:n] = (np.arange(n) % 3 == 0)
            self.matchers = {0.006: 0, 0.003: 1}
            self.circuit_sha256 = {"0.006": "fake-%s-6" % b, "0.003": "fake-%s-3" % b}
            self.ref = self
            self.circuits = {0.006: None, 0.003: None}

        def injector(self):
            return None

    def dets_obs4(st, sets, max_size=4):
        d = np.array([st.sym[list(s)].sum(axis=0) & 1 for s in sets], dtype=np.uint8)
        o = np.array([int(st.obsv[list(s)].sum()) & 1 for s in sets], dtype=np.uint8)
        return d, o
    import pq_core as Q
    s4.build_state = lambda d, t, b, ps, ref_p: State(b, Q.N_MECH[b])
    s4.dets_obs4 = dets_obs4

    ci = types.ModuleType("circuit")
    ci.symptom_xor = lambda ref, idx: ((ref.sym[list(idx)].sum(axis=0) & 1).astype(np.uint8),
                                       np.array([int(ref.obsv[list(idx)].sum()) & 1], dtype=np.uint8))
    ci.verify_two_paths = lambda c, ref, sets, injector=None, progress=None: len(sets)
    for m in (enc, mdl, pl, st_, fr, sw, s4, ci):
        sys.modules[m.__name__] = m


import pq_core as Q  # noqa: E402

Q.N_MECH = {"X": 30, "Z": 29}
Q.BLOCK_PAIRS = 100
Q.CIRCUIT_SHA256 = {"X": {"0.006": "fake-X-6", "0.003": "fake-X-3"}, "Z": {"0.006": "fake-Z-6", "0.003": "fake-Z-3"}}
_install_fakes()
import pq_run  # noqa: E402

TMP = tempfile.mkdtemp()
PLAN = os.path.join(TMP, "plan.md")
with open(PLAN, "w", encoding="utf-8") as f:
    f.write("fake plan of the mock test\n")
Q.PLAN_SHA256 = hashlib.sha256(open(PLAN, "rb").read()).hexdigest()


def _run(out, mode="full", priors=(), **kw):
    FAKE["launches"] = 0
    pq_run._STOP["signal"] = None
    argv = ["--mode", mode, "--out", out, "--weights", "w", "--plan", PLAN, "--device", "cpu", "--workers", "2",
            "--sub-batch", "32", "--job-rows", "16", "--reserve-s", "0"]
    for p in priors:
        argv += ["--prior", p]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    return pq_run.main(argv)


def _brute():
    """Every pair, recounted here with the fakes, without pq_run."""
    sys_ = sys.modules
    want = {}
    for b in Q.BASES:
        st = sys_["search4"].build_state(D, T, b, Q.PS, Q.REF_P)
        I, J = Q.unrank(np.arange(Q.n_pairs(st.n_mech)), st.n_mech)
        dets = st.sym[I] ^ st.sym[J]
        obs = st.obsv[I] ^ st.obsv[J]
        lg = _g(sys_["encode"].encode(dets, D, T, b)).reshape(len(I), NVOX)
        pre, res = sys_["pipeline"].postprocess(dets, (lg >= 0).astype(np.uint8).reshape(len(I), 4, T, D, D), D, T, b)
        for p in Q.PS:
            base = sys_["pipeline"].pm_decode(st.matchers[p], dets)
            fin = pre ^ sys_["pipeline"].pm_decode(st.matchers[p], res)
            want[(b, Q.pk(p))] = int(((fin != obs) & (base == obs)).sum())
    return want


def _records(out):
    st = Q.read_json(os.path.join(out, "pq_state.json"))
    recs = []
    for r in st["blocks"]:
        z = np.load(os.path.join(out, r["file"]))
        recs.append((r["basis"], r["k"], r["lo"], r["hi"], r["counts"]["pairs"], r["counts"]["reevaluated"],
                     tuple(z["rank"].tolist()), tuple(z["reason"].tolist())))
    return st, recs


def test_full_run_counts_and_verdict():
    out = os.path.join(TMP, "full")
    assert _run(out) == 0
    st, recs = _records(out)
    assert len(st["blocks"]) == len(Q.schedule()) == 10
    v = Q.verdict(st)
    want = _brute()
    for b in Q.BASES:
        assert v["per_basis"][b]["pairs_evaluated"] == Q.n_pairs(Q.N_MECH[b])
        for q in Q.PS_KEYS:
            assert v["per_basis"][b]["counts"][q]["final_failing"] == want[(b, q)]
            assert v["per_basis"][b]["counts"][q]["screen_failing"] == want[(b, q)]
    assert sum(want.values()) > 0 and v["case"] == "b"
    # every pair once, in order; every screen-failing pair and every in-margin pair re-evaluated
    seen = []
    for r in recs:
        seen += list(range(r[2], r[3]))
    assert seen == list(range(Q.n_pairs(30))) + list(range(Q.n_pairs(29)))
    for r in st["blocks"]:
        z = np.load(os.path.join(out, r["file"]))
        for q in Q.PS_KEYS:
            assert int(((z["reason"] & Q.R_FAIL[q]) > 0).sum()) == r["counts"][q]["screen_failing"]
        assert int(((z["reason"] & Q.R_MARGIN) > 0).sum()) == r["counts"]["in_margin"]
        assert len(z["rank"]) == r["counts"]["reevaluated"]
    hits = Q.read_json(os.path.join(out, "pq_failing_pairs_f64.json"))["hits"]
    assert len(hits) == len(st["failing_pairs_f64"]) > 0
    assert all(any(h["per_p"][q]["HIT"] for q in Q.PS_KEYS) for h in hits)
    L = Q.read_json(os.path.join(out, "pq_ledger.json"))
    assert L["uses"]["screen:pairs"] == Q.n_pairs(30) + Q.n_pairs(29) and L["open"] == {}
    assert L["uses"]["f64:pairs"] == sum(r["counts"]["reevaluated"] for r in st["blocks"])
    return recs


def test_resume_after_signal_and_block_limit_gives_the_same_records():
    _st, ref = _records(os.path.join(TMP, "full")) if os.path.isdir(os.path.join(TMP, "full")) else (None, None)
    if ref is None:
        test_full_run_counts_and_verdict()
        _st, ref = _records(os.path.join(TMP, "full"))
    a, b, c = (os.path.join(TMP, n) for n in ("cutA", "cutB", "cutC"))
    FAKE["interrupt_after"] = 9                     # inside the third block (4 sub-batches per block)
    try:
        assert _run(a) == 6
    finally:
        FAKE["interrupt_after"] = None
    sa = Q.read_json(os.path.join(a, "pq_state.json"))
    La = Q.read_json(os.path.join(a, "pq_ledger.json"))
    assert len(sa["blocks"]) == 2 and La["interrupted_not_recorded"] and La["open"] == {}
    assert _run(b, priors=[a], max_blocks=3) == 0      # a second notebook stops after 3 more blocks
    assert len(Q.read_json(os.path.join(b, "pq_state.json"))["blocks"]) == 5
    assert _run(c, priors=[a, b]) == 0                 # a third one finishes (both earlier outputs attached)
    sc, recs = _records(c)
    assert recs == ref
    Lc = Q.read_json(os.path.join(c, "pq_ledger.json"))
    assert len(Lc["runs"]) == 3
    assert Lc["uses"]["screen:pairs"] == Q.n_pairs(30) + Q.n_pairs(29) + sum(
        x["uses"].get("screen:pairs", 0) for x in Lc["interrupted_not_recorded"])
    assert Q.verdict(sc)["case"] == "b"


def test_disagreement_stops_and_is_not_resumed():
    out = os.path.join(TMP, "dis")
    FAKE["disagree"] = ("X",)
    try:
        assert _run(out) == 15
    finally:
        FAKE["disagree"] = None
    st = Q.read_json(os.path.join(out, "pq_state.json"))
    assert st["stopped"] and os.path.isfile(os.path.join(out, "PQ_STOPPED.json"))
    assert _run(os.path.join(TMP, "dis2"), priors=[out]) == 10


def test_timing_mode_and_its_ledger():
    out = os.path.join(TMP, "timing")
    assert _run(out, mode="timing") == 0
    st = Q.read_json(os.path.join(out, "pq_state.json"))
    assert st["mode"] == "timing" and st["blocks"] == [] and len(st["timing_blocks"]) == 2
    assert [(r["basis"], r["k"]) for r in st["timing_blocks"]] == [("X", 0), ("Z", 0)]
    tl = Q.read_json(os.path.join(out, "pq_ledger.json"))
    assert tl["uses"]["screen:pairs"] == 200
    out2 = os.path.join(TMP, "after_timing")
    assert _run(out2, priors=[out], max_blocks=1) == 0
    L = Q.read_json(os.path.join(out2, "pq_ledger.json"))
    st2 = Q.read_json(os.path.join(out2, "pq_state.json"))
    assert len(st2["blocks"]) == 1 and st2["blocks"][0]["k"] == 0       # the timing block is evaluated again
    assert L["uses"]["screen:pairs"] == 200 + 100 and len(L["timing_runs_included"]) == 1


def test_case_a_when_nothing_fails():
    out = os.path.join(TMP, "quiet")
    FAKE["quiet"] = True
    try:
        assert _run(out) == 0
    finally:
        FAKE["quiet"] = False
    v = Q.verdict(Q.read_json(os.path.join(out, "pq_state.json")))
    assert v["case"] == "a" and v["sentence"] == Q.SENTENCE_A
    s = Q.read_json(os.path.join(out, "pq_summary.json"))
    assert s["verdict"]["case"] == "a"


def main():
    names = ["test_full_run_counts_and_verdict", "test_resume_after_signal_and_block_limit_gives_the_same_records",
             "test_disagreement_stops_and_is_not_resumed", "test_timing_mode_and_its_ledger",
             "test_case_a_when_nothing_fails"]
    try:
        for n in names:
            globals()[n]()
            print("ok  %s" % (n,))
        print("ALL %d TESTS PASSED" % (len(names),))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
