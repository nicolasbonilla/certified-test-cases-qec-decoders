#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pq_run.py -- the driver of the separate study PLAN_ESTUDIO_PAREJAS_D9.md on a graphics card (Kaggle): every pair of
mechanisms of each basis at d = T = 9, Fast model, screened once at p = 0.006 and 0.003; re-evaluation in double
precision of the screen's failing pairs, of the pairs with a decision inside the margin of rule 1 and of a 1 % hash
sample; the failing pairs in double precision written for the two proofs.  NOT a stage of the audit; nothing of
NVIDIA's code is imported or run.  The audit's modules are used as they are:

  search4.build_state      circuits at both p, the undecomposed model at p = 0.006 (mechanism index = position),
                           dense symptoms, the matchers (pipeline.build_matcher)
  screen_torch             the 32-bit screen (TorchScreen, compare_logits, violations, port_zero_syndrome)
  encode / pipeline        encode, postprocess, pm_decode
  f_reeval.Reevaluator     my copy in double precision (pipeline.run_network mode f64), in separate processes
  scan_weight1             stop rule 2 on my copy (zero_syndrome_check)
  circuit                  symptom_xor and the two-path check (fault injection) of the self-check

Modes: full (the enumeration; resumes from --prior), timing (the blocks of --timing-blocks; NOT part of the
enumeration), selfcheck (the start-up checks only).

Exit codes: 0 ended normally (all blocks, or no block could be started before the deadline); 10 refused to start;
11 stop rule 2; 15 the screen disagrees with double precision; 5 a defect; 6 stopped by a signal; 1 an error.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import screen_torch  # noqa: E402  (first: sets CUBLAS_WORKSPACE_CONFIG before torch starts cuBLAS)
import numpy as np  # noqa: E402

import circuit  # noqa: E402
import encode  # noqa: E402
import f_reeval  # noqa: E402
import model  # noqa: E402
import pipeline  # noqa: E402
import pq_core as Q  # noqa: E402
import scan_weight1  # noqa: E402
import search4 as S4  # noqa: E402

EXIT_OK, EXIT_ERROR, EXIT_DEFECT, EXIT_SIGNAL, EXIT_REFUSED, EXIT_RULE2, EXIT_SCREEN = 0, 1, 5, 6, 10, 11, 15
STATE_NAME, LEDGER_NAME = "pq_state.json", "pq_ledger.json"
SUMMARY_JSON, SUMMARY_TXT = "pq_summary.json", "PQ_SUMMARY.txt"
HITS_NAME = "pq_failing_pairs_f64.json"
STOP_NAME = "PQ_STOPPED.json"
BLOCKS_DIR = "blocks"
T0 = time.time()
_STOP = {"signal": None}


class Refused(Exception):
    pass


class Defect(Exception):
    pass


class ScreenDisagreement(Exception):
    def __init__(self, details):
        Exception.__init__(self, details.get("what", "the screen disagrees with double precision"))
        self.details = details


class Interrupted(Exception):
    pass


def log(text):
    print("[pq %s +%7.1fs] %s" % (Q.now_utc(), time.time() - T0, text))
    sys.stdout.flush()


def _on_signal(signum, _frame):
    _STOP["signal"] = int(signum)


# ----------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------

class Run(object):
    def __init__(self, args):
        self.a = args
        self.out = os.path.abspath(args.out)
        os.makedirs(os.path.join(self.out, BLOCKS_DIR), exist_ok=True)
        self.d, self.T = Q.D, Q.T
        self.nvox = 4 * self.T * self.d * self.d
        self.m32 = Q.margin_as_float32(Q.MARGIN_FAST)
        self.st = {}
        self.decm = {}
        self.timing = dict((k, 0.0) for k in ("units", "encode", "launch", "wait", "postprocess", "matching",
                                               "sample_hash", "bookkeeping", "close"))
        self.reevs = []
        self.blocks_waiting = []
        self.results = {}
        self.job_owner = {}
        self.spp = None                 # seconds per double-precision pass (per worker, measured)
        self.f64_passes = 0
        self.f64_seconds = 0.0
        self.last_block_s = None
        self.block_log = []

    # ---- start ---------------------------------------------------------------------------------------------
    def setup(self):
        a = self.a
        sha = Q.sha256_file(a.plan) if os.path.isfile(a.plan) else None
        if sha != Q.PLAN_SHA256:
            raise Refused("the plan %r has SHA-256 %s; pq_core pins %s" % (a.plan, sha, Q.PLAN_SHA256))
        if a.part is not None or a.mode == "crosscheck":
            am = Q.sha256_file(a.amendment) if (a.amendment and os.path.isfile(a.amendment)) else None
            if am != Q.AMENDMENT_SHA256:
                raise Refused("amendment 1 %r has SHA-256 %s; pq_core pins %s" % (a.amendment, am, Q.AMENDMENT_SHA256))
        if a.rules and os.path.isfile(a.rules):
            rs = Q.sha256_file(a.rules)
            if rs != Q.RULES_SHA256:
                raise Refused("REGLAS_DE_PARADA.md has SHA-256 %s, not %s" % (rs, Q.RULES_SHA256))
        # the state and the ledger
        prior_states, prior_ledgers, timing_ledgers = [], [], []
        for pdir in a.prior or []:
            sp, lp = os.path.join(pdir, STATE_NAME), os.path.join(pdir, LEDGER_NAME)
            if os.path.isfile(sp) and os.path.isfile(lp):
                s, l = Q.read_json(sp), Q.read_json(lp)
                if s.get("study") != Q.PLAN_NAME:
                    continue
                if s.get("stopped"):
                    raise Refused("an earlier notebook of the study STOPPED (%s): the study is not resumed without "
                                  "the author" % (json.dumps(s["stopped"])[:400],))
                if s.get("mode") == "full":
                    prior_states.append((s, l, pdir))
                elif s.get("mode") == "timing":
                    timing_ledgers.append(l)
        chosen = Q.choose_prior([s for s, _l, _p in prior_states]) if prior_states else None
        if a.mode == "full" and chosen is not None:
            s, l, pdir = [t for t in prior_states if t[0] is chosen][0]
            Q.validate_state(s, "full")
            for rec in s["blocks"]:                       # the records' files travel with the state
                src = os.path.join(pdir, rec["file"])
                dst = os.path.join(self.out, rec["file"])
                if not os.path.isfile(dst):
                    shutil.copyfile(src, dst)
                if Q.sha256_file(dst) != rec["file_sha256"]:
                    raise Refused("the file of block %s differs from its record" % (Q.block_id(rec["basis"], rec["k"]),))
            self.state = s
            prior_ledger = l
            log("resuming from %s: %d blocks recorded; next block %r" % (pdir, len(s["blocks"]), Q.next_block(s, part=a.part)))
        else:
            self.state = Q.new_state(a.mode)
            prior_ledger = None
        self.state["runs"].append({"started_utc": Q.now_utc(), "mode": a.mode, "notebook": a.notebook})
        self.ledger = Q.Ledger(os.path.join(self.out, LEDGER_NAME), prior=prior_ledger,
                               run_info={"mode": a.mode, "notebook": a.notebook, "worker": a.worker, "part": a.part})
        self.ledger.settle_open([Q.block_id(r["basis"], r["k"]) for r in self.state["blocks"]])
        if a.mode == "full":
            for tl in timing_ledgers:
                if self.ledger.include_timing(tl):
                    log("the passes of the timing run are added to the study's ledger: %s" % (json.dumps(tl["uses"]),))
        self.save_state()
        # the network, double precision, the screen
        self.net = model.load_net(a.weights, require_release_shape=True, expect_sha256=Q.WEIGHTS_SHA256)
        spec = {"kind": "file", "path": a.weights, "sha256": Q.WEIGHTS_SHA256}
        for w in range(int(a.workers)):
            r = f_reeval.Reevaluator(spec, self.d, self.T, workers=1, blas_threads=int(a.threads), net=self.net,
                                     log=log, stop_asked=lambda: _STOP["signal"] is not None)
            r.start()
            self.reevs.append(r)
        log("double precision: %d separate process(es), %d linear-algebra thread(s) each" % (len(self.reevs), a.threads))
        self.screen = screen_torch.TorchScreen(self.net, device=a.device, dtype="float32",
                                               require_gpu=(a.device != "cpu"))
        info = self.screen.info()
        self.state["screen"] = info
        log("screen: %s %s, blocks of %d shots, TF32 probe exact: %s" % (info.get("gpu_name"), info["device"],
                                                                       self.screen.block_shots(self.T, self.d, self.d),
                                                                       info["tf32_probe_exact"]))
        for b in Q.BASES:
            t0 = time.time()
            st = S4.build_state(self.d, self.T, b, Q.PS, Q.REF_P)
            if int(st.n_mech) != Q.N_MECH[b]:
                raise Refused("basis %s has %d mechanisms, the plan pins %d" % (b, st.n_mech, Q.N_MECH[b]))
            if dict(st.circuit_sha256) != Q.CIRCUIT_SHA256[b]:
                raise Refused("basis %s: circuits %r, the plan pins %r" % (b, st.circuit_sha256, Q.CIRCUIT_SHA256[b]))
            self.st[b] = st
            self.decm[b] = np.ascontiguousarray(encode.decision_voxel_mask(self.d, self.T, b).reshape(-1))
            log("basis %s: %d mechanisms, %d detectors, circuits as pinned (%.1f s)" % (b, st.n_mech, st.ndet,
                                                                                    time.time() - t0))
        self.state["pins_hold"] = True
        self.save_state()

    def save_state(self):
        Q.write_json_atomic(os.path.join(self.out, STATE_NAME), self.state)

    # ---- stop rule 2, self-check, port check -----------------------------------------------------------------
    def rule2(self):
        out = {}
        fires = False
        for b in Q.BASES:
            self.ledger.count("f64:rule2", 1)
            self.ledger.count("screen:rule2", 1)
            mine = scan_weight1.zero_syndrome_check(self.net, self.d, self.T, b, None, "fused")["f64"]
            port = screen_torch.port_zero_syndrome(self.screen, self.d, self.T, b)
            out[b] = {"my_copy_f64": mine, "screen": port}
            fires = fires or int(mine["n_decisions_on"]) > 0 or int(port["n_decisions_on"]) > 0
            if int(port.get("non_finite", 0) or 0) > 0:
                raise ScreenDisagreement({"what": "the screen's logits of the zero syndrome are not all finite",
                                          "where": "stop rule 2", "basis": b})
        self.state.setdefault("rule2", []).append(out)
        self.save_state()
        return fires

    def pair_events(self, b, I, J):
        st = self.st[b]
        I = np.asarray(I, dtype=np.int64)
        J = np.asarray(J, dtype=np.int64)
        return st.sym[I] ^ st.sym[J], (st.obsv[I] ^ st.obsv[J]).astype(np.uint8)

    def selfcheck(self):
        """Tiny and real: symptoms of pairs by two routes (XOR of rows; search4.dets_obs4 and circuit.symptom_xor),
        the two-path check by fault injection on a few pairs, the rank order at the block edges, and whether the
        screen's logits of a pair depend on the other pairs of its batch (information)."""
        rep = {"bases": {}}
        for b in Q.BASES:
            st = self.st[b]
            n = st.n_mech
            N = Q.n_pairs(n)
            ranks = np.array(sorted(set(list(range(32)) + Q.port_check_ranks(N, 33) +
                                        [Q.block_range(n, k)[0] for k in (1, 2, Q.n_blocks(n) - 1)])), dtype=np.int64)
            I, J = Q.unrank(ranks, n)
            if not np.array_equal(Q.rank(I, J, n), ranks):
                raise Defect("basis %s: rank and unrank disagree on the real size" % (b,))
            dets, obs = self.pair_events(b, I, J)
            d2, o2 = S4.dets_obs4(st, [(int(i), int(j)) for i, j in zip(I, J)], 2)
            if not (np.array_equal(dets, d2) and np.array_equal(obs, o2)):
                raise Defect("basis %s: the symptoms of the pairs differ from search4.dets_obs4" % (b,))
            for q in range(0, len(I), 7):
                dx, ox = circuit.symptom_xor(st.ref, [int(I[q]), int(J[q])])
                if not (np.array_equal(dx, dets[q]) and int(ox[0]) == int(obs[q])):
                    raise Defect("basis %s: circuit.symptom_xor differs for the pair %r" % (b, (int(I[q]), int(J[q]))))
            t0 = time.time()
            sets = [[int(I[q]), int(J[q])] for q in range(0, len(I), max(1, len(I) // int(self.a.two_path_pairs)))]
            n_tp = circuit.verify_two_paths(st.circuits[Q.REF_P], st.ref, sets, injector=st.injector())
            # batch independence of the screen (information only): the pairs alone and inside another batch
            x = encode.encode(dets, self.d, self.T, b)
            self.ledger.count("screen:selfcheck", 2 * len(I) + 64)
            l_alone = self.screen.logits(x)
            f0 = max(0, min(1000, N - 64))
            filler_I, filler_J = Q.unrank(np.arange(f0, f0 + 64), n)
            fd, _fo = self.pair_events(b, filler_I, filler_J)
            xx = encode.encode(np.concatenate([fd, dets], axis=0), self.d, self.T, b)
            l_mixed = self.screen.logits(xx)[64:]
            rep["bases"][b] = {"pairs_checked": int(len(I)), "two_path_pairs": int(n_tp),
                               "two_path_seconds": time.time() - t0,
                               "screen_largest_change_with_the_batch": float(np.max(np.abs(
                                   l_alone.astype(np.float64) - l_mixed.astype(np.float64)))),
                               "empty_syndrome_pairs_among_them": int((~dets.any(axis=1)).sum())}
            log("self-check basis %s: %d pairs, symptoms equal by two routes; two-path check on %d pairs passed; "
                "screen change with the batch %.3g" % (b, len(I), n_tp,
                                                       rep["bases"][b]["screen_largest_change_with_the_batch"]))
        self.state.setdefault("selfcheck", []).append(rep)
        self.save_state()

    def port_check(self):
        rep = {"bases": {}, "passed": True}
        for b in Q.BASES:
            st = self.st[b]
            ranks = np.array(Q.port_check_ranks(Q.n_pairs(st.n_mech)), dtype=np.int64)
            I, J = Q.unrank(ranks, st.n_mech)
            dets, _obs = self.pair_events(b, I, J)
            x = encode.encode(dets, self.d, self.T, b)
            self.ledger.count("screen:port_check", len(ranks))
            self.ledger.count("f64:port_check", len(ranks))
            t0 = time.time()
            l32 = self.screen.logits(x)
            t1 = time.time()
            l64 = model.forward_batched(self.net, x, mode="f64")
            t2 = time.time()
            cmp = screen_torch.compare_logits(l32, l64, self.decm[b], Q.MARGIN_FAST, Q.NEAR_THRESHOLD)
            bad = screen_torch.violations(cmp, Q.DELTA_NEAR_LIMIT, Q.DELTA_ALL_LIMIT)
            nonfinite = int((~np.isfinite(np.asarray(l32))).sum())
            rep["bases"][b] = {"pairs": int(len(ranks)), "delta_near_max": float(np.max(cmp["delta_near"])),
                               "delta_all_max": float(np.max(cmp["delta_all"])),
                               "flips_inside": int(cmp["flips_inside"].sum()),
                               "flips_outside": int(cmp["flips_outside"].sum()), "violations": int(bad.sum()),
                               "non_finite": nonfinite, "seconds_screen": t1 - t0, "seconds_f64": t2 - t1}
            log("port check basis %s: %d pairs; largest difference %.3g (near the threshold %.3g); %d violations; "
                "double precision %.3f s per pass" % (b, len(ranks), rep["bases"][b]["delta_all_max"],
                                                      rep["bases"][b]["delta_near_max"], int(bad.sum()),
                                                      (t2 - t1) / len(ranks)))
            if self.spp is None:
                self.spp = 2.5 * (t2 - t1) / len(ranks)     # until passes of the run are timed
            if bad.any() or nonfinite:
                rep["passed"] = False
        self.state.setdefault("port_check", []).append(rep)
        self.save_state()
        if not rep["passed"]:
            raise ScreenDisagreement({"what": "the port check failed", "where": "port check", "port_check": rep})

    # ---- one block -----------------------------------------------------------------------------------------
    def screen_block(self, b, k):
        st = self.st[b]
        n = st.n_mech
        lo, hi = Q.block_range(n, k)
        bid = Q.block_id(b, k)
        blk = {"bid": bid, "basis": b, "k": int(k), "lo": lo, "hi": hi, "t0": time.time(), "counts": Q.empty_counts(),
               "parts": dict((key, []) for key in ("r", "I", "J", "reason", "l32", "pre", "obs", "inm")),
               "base": dict((q, []) for q in Q.PS_KEYS), "fin32": dict((q, []) for q in Q.PS_KEYS)}
        use = "screen:crosscheck" if self.a.mode == "crosscheck" else "screen:pairs"
        self.ledger.count(use, hi - lo, block=bid)                        # on disk before the first pass
        sub = int(self.a.sub_batch)
        ahead = None
        for s in range(lo, hi, sub):
            if _STOP["signal"] is not None:
                raise Interrupted("signal %s during block %s" % (_STOP["signal"], bid))
            e = min(hi, s + sub)
            t0 = time.time()
            r = np.arange(s, e, dtype=np.int64)
            I, J = Q.unrank(r, n)
            dets, obs = self.pair_events(b, I, J)
            x = encode.encode(dets, self.d, self.T, b)
            t1 = time.time()
            h = self.screen.launch(x)
            t2 = time.time()
            self.timing["units"] += t1 - t0
            self.timing["launch"] += t2 - t1
            if ahead is not None:
                self._finish_sub(blk, *ahead)
            ahead = (h, r, I, J, dets, obs)
        if ahead is not None:
            self._finish_sub(blk, *ahead)
        blk["t_screened"] = time.time()
        return blk

    def _finish_sub(self, blk, h, r, I, J, dets, obs):
        b = blk["basis"]
        st = self.st[b]
        m = len(r)
        t0 = time.time()
        flat = np.asarray(h.result()).reshape(m, self.nvox)
        t1 = time.time()
        if flat.dtype != np.float32:
            raise Defect("the screen returned %r" % (flat.dtype,))
        if not bool(np.isfinite(flat).all()):
            bad = int(np.flatnonzero(~np.isfinite(flat).all(axis=1))[0])
            raise ScreenDisagreement({"what": "a screen logit is not finite", "where": blk["bid"],
                                      "pair": [int(I[bad]), int(J[bad])], "rank": int(r[bad])})
        dec = (flat >= 0).astype(np.uint8)
        inm = ((np.abs(flat) <= self.m32) & self.decm[b][None, :]).any(axis=1)
        pre, res = pipeline.postprocess(dets, dec.reshape(m, 4, self.T, self.d, self.d), self.d, self.T, b)
        t2 = time.time()
        base, fin, fail = {}, {}, {}
        for p in Q.PS:
            q = Q.pk(p)
            base[q] = pipeline.pm_decode(st.matchers[p], dets)
            fin[q] = (pre ^ pipeline.pm_decode(st.matchers[p], res)).astype(np.uint8)
            fail[q] = Q.failing(fin[q], base[q], obs)
        t3 = time.time()
        samp = Q.in_sample_many(b, I, J)
        t4 = time.time()
        reason = Q.reasons(fail, inm, samp)
        c = blk["counts"]
        c["pairs"] += m
        c["empty_syndrome"] += int((~dets.any(axis=1)).sum())
        c["in_margin"] += int(inm.sum())
        c["sample"] += int(samp.sum())
        c["nonzero_residual_screen"] += int(res.any(axis=1).sum())
        for q in Q.PS_KEYS:
            c[q]["screen_failing"] += int(fail[q].sum())
            c[q]["screen_both_wrong"] += int(((fin[q] != obs) & (base[q] != obs)).sum())
            c[q]["matcher_wrong"] += int((base[q] != obs).sum())
        sel = np.flatnonzero(reason > 0)
        if sel.size:
            P = blk["parts"]
            P["r"].append(r[sel])
            P["I"].append(I[sel])
            P["J"].append(J[sel])
            P["reason"].append(reason[sel])
            P["l32"].append(flat[sel].copy())
            P["pre"].append(pre[sel])
            P["obs"].append(obs[sel])
            P["inm"].append(inm[sel])
            for q in Q.PS_KEYS:
                blk["base"][q].append(base[q][sel])
                blk["fin32"][q].append(fin[q][sel])
        self.timing["wait"] += t1 - t0
        self.timing["postprocess"] += t2 - t1
        self.timing["matching"] += t3 - t2
        self.timing["sample_hash"] += t4 - t3
        self.timing["bookkeeping"] += time.time() - t4

    def submit_block(self, blk):
        P = blk["parts"]
        cat = lambda key, dt: (np.concatenate(P[key]) if P[key] else np.zeros(0, dtype=dt))
        blk["sel"] = {"r": cat("r", np.int64), "I": cat("I", np.int64), "J": cat("J", np.int64),
                      "reason": cat("reason", np.uint8), "pre": cat("pre", np.uint8), "obs": cat("obs", np.uint8),
                      "inm": cat("inm", bool),
                      "l32": (np.concatenate(P["l32"], axis=0) if P["l32"] else np.zeros((0, self.nvox), np.float32))}
        for q in Q.PS_KEYS:
            blk["sel"]["base_" + q] = np.concatenate(blk["base"][q]) if blk["base"][q] else np.zeros(0, np.uint8)
            blk["sel"]["fin32_" + q] = np.concatenate(blk["fin32"][q]) if blk["fin32"][q] else np.zeros(0, np.uint8)
        blk["parts"] = blk["base"] = blk["fin32"] = None
        S = blk["sel"]
        nsel = int(S["r"].size)
        c = blk["counts"]
        for q in Q.PS_KEYS:
            if int(((S["reason"] & Q.R_FAIL[q]) > 0).sum()) != c[q]["screen_failing"]:
                raise Defect("block %s: the pairs set apart do not hold every screen-failing pair" % (blk["bid"],))
        self.ledger.count("f64:crosscheck" if self.a.mode == "crosscheck" else "f64:pairs", nsel,
                          block=blk["bid"])                               # before the passes are handed over
        blk["jobs"] = []
        rows = int(self.a.job_rows)
        for c0 in range(0, nsel, rows):
            c1 = min(nsel, c0 + rows)
            dets, _o = self.pair_events(blk["basis"], S["I"][c0:c1], S["J"][c0:c1])
            jid = "%s:%d" % (blk["bid"], c0)
            w = min(range(len(self.reevs)), key=lambda q: self.reevs[q].pending_passes())
            self.reevs[w].submit(jid, blk["basis"], dets)
            self.job_owner[jid] = w
            blk["jobs"].append(jid)
        self.blocks_waiting.append(blk)
        dt = blk["t_screened"] - blk["t0"]
        self.last_block_s = dt
        log("block %s: %d pairs screened in %.1f s (%.0f pairs/s); screen failing %s; inside the margin %d; sample "
            "%d; to double precision %d" % (blk["bid"], c["pairs"], dt, c["pairs"] / max(dt, 1e-9),
                                            "/".join("%s:%d" % (q, c[q]["screen_failing"]) for q in Q.PS_KEYS),
                                            c["in_margin"], c["sample"], nsel))

    def pending_passes(self):
        return sum(r.pending_passes() for r in self.reevs)

    def collect(self, wait=False):
        for w, r in enumerate(self.reevs):
            for jid, res in r.collect(wait=bool(wait) and r.pending_jobs() > 0, max_wait_s=2.0):
                self.results[jid] = res
                self.f64_passes += int(len(res["pre_L"]))
                self.f64_seconds += float(res.get("seconds", 0.0))
        if self.f64_passes:
            self.spp = self.f64_seconds / self.f64_passes

    def drain(self, wait_all=False, wait_one=False, until=None):
        while True:
            need = bool(self.blocks_waiting) and (wait_all or wait_one)
            self.collect(wait=need)
            closed = 0
            while self.blocks_waiting and all(j in self.results for j in self.blocks_waiting[0]["jobs"]):
                self.close_block(self.blocks_waiting.pop(0))
                closed += 1
            if not self.blocks_waiting or not (wait_all or (wait_one and closed == 0)):
                return
            if any(r.mode == "stopped" for r in self.reevs):
                raise Interrupted("double precision stopped after a signal")
            if until is not None and time.time() > until:
                return
            if _STOP["signal"] is not None and until is None:
                until = time.time() + 120.0

    def close_block(self, blk):
        t0 = time.time()
        b = blk["basis"]
        st = self.st[b]
        S = blk["sel"]
        n = int(S["r"].size)
        res = [self.results.pop(j) for j in blk["jobs"]]
        if n:
            pre64 = np.concatenate([np.asarray(x["pre_L"], dtype=np.uint8) for x in res])
            res64 = np.concatenate([np.asarray(x["residual"], dtype=np.uint8) for x in res], axis=0)
            l64 = np.concatenate([np.asarray(x["logits"], dtype=np.float64).reshape(-1, self.nvox) for x in res], axis=0)
        else:
            pre64 = np.zeros(0, np.uint8)
            res64 = np.zeros((0, st.ndet), np.uint8)
            l64 = np.zeros((0, self.nvox))
        if pre64.size != n or l64.shape[0] != n:
            raise Defect("block %s: %d rows back from double precision, %d sent" % (blk["bid"], pre64.size, n))
        if n:
            cmp = screen_torch.compare_logits(S["l32"], l64, self.decm[b], Q.MARGIN_FAST, Q.NEAR_THRESHOLD)
            bad = screen_torch.violations(cmp, Q.DELTA_NEAR_LIMIT, Q.DELTA_ALL_LIMIT)
        else:                                       # nothing to compare (reshape(0, -1) is refused by numpy)
            cmp = dict((key, np.zeros(0)) for key in ("delta_near", "delta_all", "flips_inside", "flips_outside",
                                                      "min_abs32", "min_abs64"))
            bad = np.zeros(0, dtype=bool)
        if bool(np.any(bad)):
            q = np.flatnonzero(bad)[:10]
            raise ScreenDisagreement({
                "what": "a re-evaluated pair violates a limit (a decision differing outside the margin, or a difference "
                        "of a logit above the limits)", "where": blk["bid"],
                "pairs": [{"i": int(S["I"][x]), "j": int(S["J"][x]), "rank": int(S["r"][x]),
                           "delta_near": float(cmp["delta_near"][x]), "delta_all": float(cmp["delta_all"][x]),
                           "flips_outside": int(cmp["flips_outside"][x]),
                           "first_differences": screen_torch.first_differences(
                               S["l32"][x], l64[x], self.decm[b], Q.MARGIN_FAST, (4, self.T, self.d, self.d))}
                          for x in q]})
        dets_sel, _o = self.pair_events(b, S["I"], S["J"])
        c = blk["counts"]
        same = (np.asarray(cmp["flips_inside"]) == 0) & (np.asarray(cmp["flips_outside"]) == 0)
        fin64, fail64 = {}, {}
        for p in Q.PS:
            q = Q.pk(p)
            fin64[q] = (pre64 ^ pipeline.pm_decode(st.matchers[p], res64)).astype(np.uint8) if n else np.zeros(0, np.uint8)
            if bool((same & (fin64[q] != S["fin32_" + q])).any()):
                raise Defect("block %s: a pair with the same decisions by the screen and double precision has two "
                             "outcomes: the rows do not correspond" % (blk["bid"],))
            base = S["base_" + q]
            fail64[q] = Q.failing(fin64[q], base, S["obs"])
            both32 = (S["fin32_" + q] != S["obs"]) & (base != S["obs"])
            both64 = (fin64[q] != S["obs"]) & (base != S["obs"])
            c[q]["final_failing"] = int(fail64[q].sum())
            c[q]["final_both_wrong"] = int(c[q]["screen_both_wrong"] - both32.sum() + both64.sum())
            c[q]["outcome_changed_by_f64"] = int((fin64[q] != S["fin32_" + q]).sum())
        c["reevaluated"] = n
        c["delta_near_max"] = float(np.max(cmp["delta_near"])) if n else 0.0
        c["delta_all_max"] = float(np.max(cmp["delta_all"])) if n else 0.0
        c["decisions_differing_inside_the_margin"] = int(np.sum(cmp["flips_inside"])) if n else 0
        c["decisions_differing_outside_the_margin"] = int(np.sum(cmp["flips_outside"])) if n else 0
        anyfail = np.zeros(n, dtype=bool)
        for q in Q.PS_KEYS:
            anyfail |= fail64[q]
        for x in np.flatnonzero(anyfail):
            x = int(x)
            i, j = int(S["I"][x]), int(S["J"][x])
            self.state["failing_pairs_f64"].append({
                "id": "pairs-d9-%s-%d-%d" % (b, i, j), "distance": self.d, "basis": b, "n_faults": 2,
                "members": [i, j], "rank": int(S["r"][x]), "block": blk["bid"], "family": "PAIRS-D9",
                "file_index": int(S["r"][x]), "record": int(S["r"][x]), "obs": int(S["obs"][x]),
                "symptom_weight": int(dets_sel[x].sum()), "events_s": np.flatnonzero(dets_sel[x]).tolist(),
                "pre_L": int(pre64[x]), "residual_weight": int(res64[x].sum()),
                "events_sp": np.flatnonzero(res64[x]).tolist(), "margin_f64": float(cmp["min_abs64"][x]),
                "per_p": dict((q, {"HIT": bool(fail64[q][x]),
                                   "pymatching_alone_correct": bool(S["base_" + q][x] == S["obs"][x]),
                                   "pipeline_f64_correct": bool(fin64[q][x] == S["obs"][x]),
                                   "pipeline_screen_correct": bool(S["fin32_" + q][x] == S["obs"][x])})
                              for q in Q.PS_KEYS)})
        arrays = {"rank": S["r"], "i": S["I"], "j": S["J"], "reason": S["reason"], "obs": S["obs"],
                  "pre_L_screen": S["pre"], "pre_L_f64": pre64,
                  "delta_near": np.asarray(cmp["delta_near"], dtype=np.float64) if n else np.zeros(0),
                  "delta_all": np.asarray(cmp["delta_all"], dtype=np.float64) if n else np.zeros(0),
                  "flips_inside": np.asarray(cmp["flips_inside"], dtype=np.int64) if n else np.zeros(0, np.int64),
                  "min_abs32": np.asarray(cmp["min_abs32"], dtype=np.float64) if n else np.zeros(0),
                  "min_abs64": np.asarray(cmp["min_abs64"], dtype=np.float64) if n else np.zeros(0)}
        for q in Q.PS_KEYS:
            arrays["base_" + q] = S["base_" + q]
            arrays["fin32_" + q] = S["fin32_" + q]
            arrays["fin64_" + q] = fin64[q]
        rel = "%s/%s.npz" % (BLOCKS_DIR, blk["bid"])
        path = os.path.join(self.out, rel)
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(path + ".tmp", path)
        rec = {"basis": b, "k": blk["k"], "lo": blk["lo"], "hi": blk["hi"], "pairs": blk["hi"] - blk["lo"],
               "counts": c, "file": rel, "file_sha256": Q.sha256_file(path), "run": self.ledger.run["run"],
               "utc": Q.now_utc(), "seconds_screening": blk["t_screened"] - blk["t0"],
               "seconds_until_closed": time.time() - blk["t0"]}
        if c["pairs"] != rec["pairs"]:
            raise Defect("block %s: %d pairs counted, %d in the block" % (blk["bid"], c["pairs"], rec["pairs"]))
        if self.a.mode == "full":
            Q.record_block(self.state, rec, part=self.a.part)
        else:
            self.state.setdefault("timing_blocks", []).append(rec)
        self.state["timing_seconds"] = dict(self.timing)
        self.state["f64"] = {"passes": self.f64_passes, "seconds": self.f64_seconds, "seconds_per_pass": self.spp,
                             "workers": len(self.reevs), "info": [r.info() for r in self.reevs]}
        self.save_state()
        self.ledger.close_block(blk["bid"])
        self.timing["close"] += time.time() - t0
        log("block %s closed: %d re-evaluated (largest logit difference %.3g; decisions differing inside the margin "
            "%d); failing in double precision %s; outcomes changed %s; %d blocks recorded"
            % (blk["bid"], n, c["delta_all_max"], c["decisions_differing_inside_the_margin"],
               "/".join("%s:%d" % (q, c[q]["final_failing"]) for q in Q.PS_KEYS),
               "/".join("%s:%d" % (q, c[q]["outcome_changed_by_f64"]) for q in Q.PS_KEYS),
               len(self.state["blocks"]) + len(self.state.get("timing_blocks", []))))

    # ---- the loop ------------------------------------------------------------------------------------------
    def blocks_to_do(self):
        if self.a.mode in ("timing", "crosscheck"):
            out = []
            for t in self.a.timing_blocks.split(","):
                b, k = t.strip().split("-")
                out.append((b, int(k)))
            return out
        return None

    def may_start(self):
        if self.a.deadline_epoch is None:
            return True
        est_block = self.last_block_s if self.last_block_s else Q.BLOCK_PAIRS / 600.0
        backlog = self.pending_passes() * (self.spp or 0.1) / max(1, len(self.reevs))
        return time.time() + est_block + backlog + float(self.a.reserve_s) <= float(self.a.deadline_epoch)

    def loop(self):
        fixed = self.blocks_to_do()
        q = 0
        while True:
            if fixed is not None:
                if q >= len(fixed):
                    break
                nb = fixed[q]
            else:
                # the next block of this share (amendment 1; every block with one card) after those recorded and those
                # screened but not yet closed
                waiting = set((x["basis"], x["k"]) for x in self.blocks_waiting)
                rest = [bk for bk in Q.remaining(self.state, part=self.a.part) if bk not in waiting]
                nb = rest[0] if rest else None
                if nb is None:
                    break
            if self.a.max_blocks and q >= int(self.a.max_blocks):
                break
            while self.pending_passes() > int(self.a.max_backlog):
                self.drain(wait_one=True)
                if _STOP["signal"] is not None:
                    raise Interrupted("signal %s" % (_STOP["signal"],))
            if not self.may_start():
                log("no further block is started: the deadline is near (%d passes of double precision waiting)"
                    % (self.pending_passes(),))
                break
            if _STOP["signal"] is not None:
                raise Interrupted("signal %s" % (_STOP["signal"],))
            blk = self.screen_block(*nb)
            self.submit_block(blk)
            self.drain()
            q += 1
        self.drain(wait_all=True)
        if self.blocks_waiting:
            raise Interrupted("%d screened block(s) not closed: %s" % (len(self.blocks_waiting),
                                                                     [x["bid"] for x in self.blocks_waiting]))

    def summary(self, code, status):
        st = self.state
        v = Q.verdict(st) if st["mode"] == "full" else None
        tb = st.get("timing_blocks") or []
        thr = None
        if tb:
            pairs = sum(r["pairs"] for r in tb)
            secs = sum(r["seconds_screening"] for r in tb)
            thr = {"pairs": pairs, "seconds_screening": secs, "pairs_per_second": pairs / max(secs, 1e-9),
                   "blocks": [(Q.block_id(r["basis"], r["k"]), r["seconds_screening"], r["counts"]["reevaluated"])
                              for r in tb]}
        if st["blocks"]:
            pairs = sum(r["pairs"] for r in st["blocks"] if r["run"] == self.ledger.run["run"])
            secs = sum(r["seconds_screening"] for r in st["blocks"] if r["run"] == self.ledger.run["run"])
            if pairs:
                thr = {"pairs_this_run": pairs, "seconds_screening_this_run": secs,
                       "pairs_per_second": pairs / max(secs, 1e-9)}
        out = {"study": Q.PLAN_NAME, "plan_sha256": Q.PLAN_SHA256, "mode": st["mode"], "exit_code": code,
               "status": status, "verdict": v, "throughput": thr, "timing_seconds": self.timing,
               "f64": {"passes": self.f64_passes, "seconds": self.f64_seconds, "seconds_per_pass": self.spp},
               "ledger": {"uses": self.ledger.d["uses"], "this_run": self.ledger.run["uses"],
                          "interrupted_not_recorded": self.ledger.d["interrupted_not_recorded"],
                          "never_added_to": self.ledger.d["never_added_to"]},
               "blocks_recorded": len(st["blocks"]), "next_block": Q.next_block(st, part=self.a.part) if st["mode"] == "full" else None,
               "part": self.a.part, "worker": self.a.worker,
               "failing_pairs_f64": len(st["failing_pairs_f64"]),
               "seconds_total": time.time() - T0, "utc": Q.now_utc()}
        Q.write_json_atomic(os.path.join(self.out, SUMMARY_JSON), out)
        Q.write_json_atomic(os.path.join(self.out, HITS_NAME),
                            {"study": Q.PLAN_NAME, "plan_sha256": Q.PLAN_SHA256, "mode": st["mode"],
                             "what": "every pair failing in double precision, for the two proofs (plan section 2); the "
                                     "keys are those of the audit's hit records (s7_core.hit_record) plus 'rank', "
                                     "'block' and 'pipeline_screen_correct'",
                             "hits": st["failing_pairs_f64"]})
        lines = ["PAIRS AT d = 9 (PLAN_ESTUDIO_PAREJAS_D9.md) -- %s run" % (st["mode"],),
                 "status: %s (exit %d)" % (status, code)]
        if v is not None:
            lines += ["case (%s): %s" % (v["case"], v["sentence"]),
                      "X: %d of %d blocks, Z: %d of %d blocks" % (v["per_basis"]["X"]["blocks_done"],
                                                                  v["per_basis"]["X"]["blocks_in_all"],
                                                                  v["per_basis"]["Z"]["blocks_done"],
                                                                  v["per_basis"]["Z"]["blocks_in_all"])]
        else:
            lines.append("NOT part of the enumeration (mode %s)" % (st["mode"],))
        lines += ["throughput: %s" % (json.dumps(thr),),
                  "double precision: %d passes, %.4f s per pass per worker" % (self.f64_passes, self.spp or -1.0),
                  "ledger (own; never added to rule 3's): %s" % (json.dumps(self.ledger.d["uses"], sort_keys=True),),
                  "timing (s): %s" % (json.dumps(dict((k, round(x, 1)) for k, x in self.timing.items())),)]
        with open(os.path.join(self.out, SUMMARY_TXT), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        for ln in lines:
            log(ln)

    def close(self):
        for r in self.reevs:
            try:
                r.close()
            except Exception:
                pass


def run(args):
    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, _on_signal)
        except Exception:
            pass
    R = Run(args)
    code, status = EXIT_ERROR, "error"
    try:
        try:
            R.setup()
        except Refused as exc:
            log("REFUSED: %s" % (exc,))
            return EXIT_REFUSED
        if R.rule2():
            code, status = EXIT_RULE2, "STOP RULE 2: the zero syndrome gives a correction"
            R.state["stopped"] = {"why": status, "utc": Q.now_utc()}
            return code
        R.selfcheck()
        R.port_check()
        if args.mode != "selfcheck":
            R.loop()
        code, status = EXIT_OK, "ended normally"
        return code
    except ScreenDisagreement as exc:
        code, status = EXIT_SCREEN, "STOPPED: THE SCREEN DISAGREES WITH DOUBLE PRECISION"
        R.state["stopped"] = {"why": status, "details": exc.details, "utc": Q.now_utc()}
        Q.write_json_atomic(os.path.join(R.out, STOP_NAME), R.state["stopped"])
        log("%s: %s" % (status, json.dumps(exc.details)[:2000]))
        return code
    except Interrupted as exc:
        code, status = EXIT_SIGNAL, "stopped by a signal (%s)" % (exc,)
        return code
    except Defect as exc:
        code, status = EXIT_DEFECT, "DEFECT: %s" % (exc,)
        R.state["stopped"] = {"why": status, "utc": Q.now_utc()}
        log(status)
        return code
    except BaseException:
        tb = traceback.format_exc()
        log("ERROR:\n" + tb)
        status = "error: %s" % (tb.strip().splitlines()[-1],)
        return EXIT_ERROR
    finally:
        try:
            if hasattr(R, "ledger"):
                R.ledger.abandon_open("not recorded at the end of this run (%s)" % (status,))
                R.ledger.finish(status)
                R.state["runs"][-1].update({"ended_utc": Q.now_utc(), "status": status, "exit_code": code})
                R.save_state()
                R.summary(code, status)
        except Exception:
            log("the summary could not be written:\n" + traceback.format_exc())
        R.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=Q.MODES, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--prior", action="append", default=[], help="folder of an earlier notebook's state (repeatable)")
    ap.add_argument("--notebook", default=None)
    ap.add_argument("--part", type=int, choices=(0, 1), default=None,
                    help="amendment 1: this card's share (blocks k with k mod 2 = part); none = every block")
    ap.add_argument("--worker", default=None, help="a label of this worker in the ledger (amendment 1)")
    ap.add_argument("--amendment", default=None, help="PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md (needed with --part)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=2, help="double-precision processes")
    ap.add_argument("--threads", type=int, default=1, help="linear-algebra threads of each process")
    ap.add_argument("--sub-batch", type=int, default=2048)
    ap.add_argument("--job-rows", type=int, default=128)
    ap.add_argument("--max-backlog", type=int, default=20000, help="double-precision passes waiting, at most")
    ap.add_argument("--two-path-pairs", type=int, default=12)
    ap.add_argument("--timing-blocks", default="X-0,Z-0")
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--deadline-epoch", type=float, default=None)
    ap.add_argument("--reserve-s", type=float, default=180.0)
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
