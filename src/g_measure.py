#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_measure.py -- the measurement of ONE RUN of MEASUREMENT G (PLAN_MEDIDA_G.md): run G-A (orders 1 and 2: Fast model,
d = 9, p = 0.0015 and 0.001), G-B (order 3: Fast, d = 11, p = 0.0015), G-C (order 4: Accurate, d = 9, p = 0.0015), or
the technical test G-T (plan section 5: 64 shots per basis for each order, the self-checks' seeds, every shot through
the whole chain).  On the SAME sampled shots: the logical errors of the pipeline (pre-decoder, then PyMatching) and
of PyMatching alone.

    python src/g_measure.py plan-pin                              the SHA-256 that the code pins for the plan
    python src/g_measure.py run --run A --out DIR --weights fast=FILE --plan PLAN_MEDIDA_G.md [...]
    python src/g_measure.py vendor-orders --out DIR               the orders that go to NVIDIA's code (complete or cut)
    python src/g_measure.py summarize --out DIR [...]             G_SUMMARY.txt and g_results.json, whatever happened
    python src/g_measure.py exit-code --out DIR                   the exit code that the checkpoint stands for

CLOUD MACHINE ONLY for 'run'.  The other commands need the standard library only.

WHAT IS REUSED FROM MEASUREMENT F, UNCHANGED, BY IMPORT (f_measure.Measurement is the base class): the sampling of a
block (one call of Stim's compiled detector sampler per block of 100,000 shots, seeded), the screen launched one
sub-batch ahead, pipeline.postprocess in threads, the two matchings, the port check with the limits of session 6,
the comparison of every re-evaluated shot with the screen (exit 15), the separate process of double precision and
its clocks, and THE THREE RULES OF A CUT (f_measure.Measurement.run_p: the order's limit, the end of its step, the
backlog of passes waiting), "which read the clock and the number of passes waiting and never a count by decoder".

WHAT IS G'S OWN (plan section 2)
  * the model is a parameter of an order (g_core.MODELS: weights, margin of rule 1b); consecutive orders with the
    same model and distance are one 'part' with one network and one screen (g_core.parts_of);
  * E = D u W u S.  D: every shot on which the screen's pipeline and the matcher differ; W: every shot on which both
    are wrong by the screen; S: of the shots on which both are right and the screen has a decision inside the margin
    (N_in), those fixed by the hash of the shot's identity, 1 in 10 (g_core.in_sample).  F's clause "all of them if
    they are fewer than 20,000" does not apply.  In the technical test every shot is passed through the chain;
  * for every shot of E the run STORES (g_E/E_k<order>_<basis>_b<block>.npz, written when its block closes): its
    detection events, its observable, PyMatching's prediction, the screen's prediction, and of my double-precision
    copy the thresholded decisions, the residual, pre_L, the prediction and the logits on every decision.  Stop
    rule 2 stores the same for the zero syndrome (the first row of every file handed to NVIDIA's code);
  * the block's four counts are those of double precision on D u W and those of the screen elsewhere
    (g_core.apply_reevaluation_g): n01 is then exact, because every shot on which the matcher is wrong is in D u W;
  * one ledger per run (g_ledger.py); the plan's pin is PLAN_MEDIDA_G.md's (g_core.PLAN_G_SHA256).

EXIT CODES of 'run' (plan section 5, as in F): 0 every order ran to its number of shots; 14 at least one was cut;
10 stopped early (a refused start, a cap, a signal, a defect, an error); 11 stop rule 2; 15 the screen disagrees
with my copy.  The exit code of the RUN also depends on NVIDIA's rows (g_vendor.py, g_stats.run_verdict).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import f_core as C  # noqa: E402  (standard library only)
import f_measure as M  # noqa: E402  (standard library only at import; the numerical modules come with M.heavy())
import g_core as G  # noqa: E402
import g_ledger as GL  # noqa: E402
import g_stats as GS  # noqa: E402

log = M.log
CODE_FILES = ("g_core.py", "g_stats.py", "g_ledger.py", "g_measure.py", "g_vendor.py", "g_dump.py", "g_summary.py",
              "f_core.py", "f_stats.py", "f_ledger.py", "f_reeval.py", "f_measure.py", "reference_dump.py",
              "screen_torch.py", "st_reader.py", "circuit.py", "encode.py", "model.py", "pipeline.py", "_util.py")
E_ARRAYS = ("j", "kind", "dets", "obs", "m", "p32", "p64", "pre64", "res64", "dec64", "l64_dec")

# the numerical modules, set by heavy()
np = pipeline = encode = screen_torch = circuit = f_reeval = None

RUN_OPTIONS = {
    "out": None, "net_specs": None, "plan_path": None, "prior_ledgers": (), "code_hash": None, "start_info": None,
    "device": "auto", "require_gpu": False, "screen_block_shots": None,
    "sub_batch": 2048, "post_threads": 2, "f64_workers": 1, "f64_threads": 2,
    "backlog_wait_s": C.BACKLOG_WAIT_S, "step_end_reserve_s": C.STEP_END_RESERVE_S,
    "step_end_epoch": None, "deadline_epoch": None, "drain_after_stop_s": 90.0, "changed_list_max": 2000,
    "trace": False,
}


def heavy():
    """The numerical modules of f_measure.heavy(), bound here too."""
    g = M.heavy()
    globals().update({"np": g["np"], "pipeline": g["pipeline"], "encode": g["encode"],
                      "screen_torch": g["screen_torch"], "circuit": g["circuit"], "f_reeval": g["f_reeval"]})
    return g


def make_config(run, **overrides):
    """The plan's numbers of one run (g_core.plan_numbers) plus the run options.  The self-checks override some."""
    cfg = G.plan_numbers(run)
    cfg.update(dict(RUN_OPTIONS))
    for key, value in overrides.items():
        if key not in cfg:
            raise KeyError("unknown configuration key %r" % (key,))
        cfg[key] = value
    return cfg


def f_config_of_part(cfg, part):
    """The configuration of f_measure.Measurement for one part (one model, one distance, its orders)."""
    model = part["model"]
    table = [[int(o["order"]), float(o["p"]), int(o["shots_per_basis"]), float(o["limit_min"])] for o in part["orders"]]
    return M.make_config(
        out=cfg["out"], net_spec=dict((cfg.get("net_specs") or {}).get(model) or {}), code_hash=cfg.get("code_hash"),
        device=cfg["device"], require_gpu=bool(cfg["require_gpu"]), screen_block_shots=cfg.get("screen_block_shots"),
        sub_batch=cfg["sub_batch"], post_threads=cfg["post_threads"], f64_workers=cfg["f64_workers"],
        f64_threads=cfg["f64_threads"], backlog_wait_s=cfg["backlog_wait_s"],
        step_end_reserve_s=cfg["step_end_reserve_s"], step_end_epoch=cfg.get("step_end_epoch"),
        deadline_epoch=cfg.get("deadline_epoch"), drain_after_stop_s=cfg["drain_after_stop_s"],
        changed_list_max=cfg["changed_list_max"], trace=bool(cfg.get("trace")),
        d=int(part["d"]), T=int(part["T"]), bases=list(cfg["bases"]), table=table, block_shots=cfg["block_shots"],
        seed_base=cfg["seed_base"], port_check_seed_base=cfg["port_check_seed_base"],
        margin=float(cfg["margins"][model]), delta_near_limit=cfg["delta_near_limit"],
        delta_all_limit=cfg["delta_all_limit"], near_threshold=cfg["near_threshold"],
        port_check_shots=cfg["port_check_shots"], sample_denominator=cfg["sample_denominator"],
        sample_all_below=0,                # F's clause "all of them if they are fewer than 20,000" does not apply
        cap_screened=cfg["caps"]["screened"], cap_f64=cfg["caps"]["f64"], stim_version=cfg["stim_version"],
        pymatching_version=cfg["pymatching_version"], conf=cfg["conf"], alpha_per_p=cfg["alpha"],
        weights_sha256=cfg["weights_sha256"][model], check_versions=bool(cfg["check_versions"]),
        check_plan=False)                  # the plan of G is checked by G (g_core.plan_check), once, at the start


def code_files_sha256():
    out = {}
    for name in CODE_FILES:
        path = os.path.join(HERE, name)
        out[name] = C.sha256_file(path) if os.path.isfile(path) else None
    return out


def new_checkpoint(cfg):
    diffs = G.differences_from_plan(cfg)
    ck = {
        "format": 1,
        "what": "checkpoint of run %s of measurement G (PLAN_MEDIDA_G.md), written after every block; g_summary.py "
                "makes g_results.json and G_SUMMARY.txt from it and from what the vendor step left"
                % (G.run_label(cfg["run"]),),
        "run": cfg["run"], "technical_test": bool(cfg["technical"]),
        "plan": G.PLAN_NAME, "plan_sha256_pinned": G.PLAN_G_SHA256, "plan_sha256_found": None,
        "plan_first_text_sha256": G.PLAN_G_FIRST_TEXT_SHA256,
        "state": "running", "exit_code": None, "stop": None,
        "started_utc": C.now_utc(), "updated_utc": C.now_utc(),
        "config": dict((k, cfg[k]) for k in G.PLAN_KEYS),
        "run_options": dict((k, cfg[k]) for k in RUN_OPTIONS if k not in ("net_specs",)),
        "networks": dict((m, dict(s)) for m, s in (cfg.get("net_specs") or {}).items()),
        "numbers_as_planned": not diffs, "differences_from_plan": diffs,
        "code": {"hash_of_src_and_vm": cfg.get("code_hash"), "files_sha256": code_files_sha256()},
        "versions": {}, "parts": [], "ps": {}, "order_of_ps": [str(int(o["order"])) for o in cfg["orders"]],
        "changed_shots": [], "changed_shots_not_listed": 0, "flags": [], "timing": {},
        "ledger_file": G.LEDGER_NAME, "e_dir": G.E_DIR_NAME,
    }
    for o in cfg["orders"]:
        try:
            nb = G.blocks_per_basis(o["shots_per_basis"], cfg["block_shots"])
        except G.PlanError:
            nb = None
        ck["ps"][str(int(o["order"]))] = {
            "order": int(o["order"]), "run": cfg["run"], "role": o.get("role"), "model": o["model"],
            "d": int(o["d"]), "T": int(o["T"]), "p": float(o["p"]), "margin": float(cfg["margins"][o["model"]]),
            "max_shots_per_basis": int(o["shots_per_basis"]), "limit_min": float(o["limit_min"]),
            "blocks_per_basis": nb, "status": "not started", "cut_by": None, "started_utc": None, "ended_utc": None,
            "seconds": None, "blocks": [], "blocks_not_counted": [], "shots_made": dict((b, 0) for b in G.BASES),
            "sample_rule": None, "rest": None, "circuit_sha256": {}, "matcher": {}, "zero_row": {},
        }
    return ck


def save_npz(path, arrays):
    """Atomic .npz write (temporary file + rename)."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def e_arrays(dets, obs, m_pred, p32, p64, pre64, res64, l64, decmask, j, kind):
    """What is stored for the shots of E (plan section 2, "The comparison"): detection events, observable,
    PyMatching's prediction, the screen's prediction, and of my double-precision copy the thresholded decisions of
    every voxel (logit >= 0), the residual, pre_L, the prediction and the logits on every decision.  Bit arrays are
    packed 8 to a byte, row by row (numpy 'big' bit order, as _util.pack_bits)."""
    n = int(np.asarray(dets).shape[0])
    l64 = np.asarray(l64, dtype=np.float64).reshape(n, -1)
    dm = np.asarray(decmask, dtype=bool).reshape(-1)
    return {"j": np.asarray(j, dtype=np.int64).reshape(n), "kind": np.asarray(kind, dtype=np.uint8).reshape(n),
            "dets": np.packbits(np.asarray(dets, dtype=np.uint8).reshape(n, -1), axis=1),
            "obs": np.asarray(obs, dtype=np.uint8).reshape(n), "m": np.asarray(m_pred, dtype=np.uint8).reshape(n),
            "p32": np.asarray(p32, dtype=np.uint8).reshape(n), "p64": np.asarray(p64, dtype=np.uint8).reshape(n),
            "pre64": np.asarray(pre64, dtype=np.uint8).reshape(n),
            "res64": np.packbits(np.asarray(res64, dtype=np.uint8).reshape(n, -1), axis=1),
            "dec64": np.packbits((l64 >= 0.0).astype(np.uint8), axis=1),
            "l64_dec": np.ascontiguousarray(l64[:, dm])}


# ----------------------------------------------------------------------------
# one part of a run: one model, one distance, its orders
# ----------------------------------------------------------------------------

class GMeasurement(M.Measurement):
    def __init__(self, gcfg, part, ck, ledger):
        M.Measurement.__init__(self, f_config_of_part(gcfg, part))
        self.g = gcfg
        self.part = part
        self.model = part["model"]
        self.technical = bool(gcfg["technical"])
        self.every_shot = bool(gcfg["e_is_every_shot"])
        self.ck = ck                                    # the checkpoint of the RUN, shared by its parts
        self.ck_path = os.path.join(self.out, G.CHECKPOINT_NAME) if self.out else None
        self.ledger = ledger                            # the ledger of the RUN
        self.e_dir = os.path.join(self.out, G.E_DIR_NAME) if self.out else None
        self.part_rec = {"model": self.model, "d": self.d, "T": self.T,
                         "orders": [int(o["order"]) for o in part["orders"]], "margin": float(self.cfg["margin"]),
                         "weights_sha256": None, "screen": None, "double_precision": None, "rule2": None,
                         "port_check": None}
        ck["parts"].append(self.part_rec)

    # ---- 0. the network, the screen, the circuits -----------------------------------------------------------
    def setup_part(self):
        cfg = self.cfg
        try:
            M.validate_config(cfg)
        except (ValueError, KeyError) as exc:
            raise M.Refused("configuration: %s" % (exc,))
        heavy()
        v = M.versions()
        self.ck["versions"] = v
        if cfg["check_versions"]:
            for name, want in (("stim", cfg["stim_version"]), ("pymatching", cfg["pymatching_version"])):
                if v.get(name) != str(want):
                    raise M.Refused("%s is %s; PLAN_MEDIDA_G.md section 2 fixes %s" % (name, v.get(name), want))
        spec = cfg["net_spec"]
        try:
            self.net = f_reeval.build_net(spec)
        except (OSError, ValueError) as exc:
            raise M.Refused("the network of the %s model cannot be loaded: %s" % (self.model, exc))
        if spec.get("kind") == "file":
            if self.net.sha256 != cfg["weights_sha256"]:
                raise M.Refused("the weight file of the %s model has SHA-256 %s, not %s"
                                % (self.model, self.net.sha256, cfg["weights_sha256"]))
            if len(self.net.layers) != int(G.MODELS[self.model]["convolutions"]):
                raise M.Refused("the %s model has %d convolutions, expected %d"
                                % (self.model, len(self.net.layers), G.MODELS[self.model]["convolutions"]))
        else:
            self.flag("THE NETWORK OF PART %s d=%d IS NOT THE RELEASED MODEL: %s (a self-check)"
                      % (self.model, self.d, self.net.sha256))
        self.part_rec["weights_sha256"] = self.net.sha256
        log("part %s, d = T = %d: network of %d convolutions, SHA-256 %s; margin of rule 1b %.18g"
            % (self.model, self.d, len(self.net.layers), self.net.sha256, float(cfg["margin"])))
        # the separate process of the double-precision passes starts before the graphics card is touched
        self.reeval = f_reeval.Reevaluator(spec, self.d, self.T, workers=int(cfg["f64_workers"]),
                                           blas_threads=int(cfg["f64_threads"]), net=self.net, log=log,
                                           stop_asked=lambda: M._STOP["signal"] is not None)
        log("double precision: %s" % (self.reeval.start(),))
        try:
            self.screen = screen_torch.TorchScreen(self.net, device=cfg["device"], dtype="float32",
                                                   block_shots=cfg.get("screen_block_shots"),
                                                   require_gpu=bool(cfg["require_gpu"]))
        except screen_torch.ScreenSetupError as exc:
            raise M.Refused("the screen cannot be built as PLAN_SESION_4.md section 2 fixes it: %s" % (exc,))
        self.part_rec["screen"] = self.screen.info()
        log("screen: %s, %s, blocks of %d shots" % (self.screen.device, self.screen.dtype_name,
                                                    self.screen.block_shots(self.T, self.d, self.d)))
        if not self.screen.on_gpu:
            self.flag("the screen runs on the processor (its CPU fallback), not on a graphics card")
        encode.stab_maps(self.d)
        for basis in cfg["bases"]:
            self.decm[basis] = np.ascontiguousarray(encode.decision_voxel_mask(self.d, self.T, basis).reshape(-1))
        self.m32 = M.margin_as_float32(cfg["margin"])
        t0 = time.time()
        for (k, p, _n, _m) in cfg["table"]:
            ps = self.ck["ps"][str(int(k))]
            for basis in cfg["bases"]:
                c = circuit.build_circuit(self.d, self.T, basis, p=float(p))
                if c.num_detectors != self.ndet:
                    raise M.Defect("the circuit at d=%d p=%g basis %s has %d detectors, expected %d"
                                   % (self.d, p, basis, c.num_detectors, self.ndet))
                matcher, dem = pipeline.build_matcher(c)
                self.circ[(int(k), basis)] = c
                self.matcher[(int(k), basis)] = matcher
                ps["circuit_sha256"][basis] = M.sha256_text(str(c))
                ps["matcher"][basis] = {"decomposed_model_sha256": M.sha256_text(str(dem)),
                                        "detectors": int(c.num_detectors),
                                        "edges": int(getattr(matcher, "num_edges", -1))}
        log("circuits and matchers at d=%d T=%d for %d order(s) and %d bases (%.1f s)"
            % (self.d, self.T, len(cfg["table"]), len(cfg["bases"]), time.time() - t0))
        if int(cfg["post_threads"]) > 1:
            import concurrent.futures
            self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=int(cfg["post_threads"]) - 1)
        if self.e_dir:
            os.makedirs(self.e_dir, exist_ok=True)
        self.save_checkpoint()

    def close_part(self):
        if self.reeval is not None:
            self.part_rec["double_precision"] = self.reeval.info()
        if self.screen is not None:
            self.part_rec["screen"] = self.screen.info()
        self.save_checkpoint()
        self.close()
        self.reeval = None
        self.screen = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---- 1. stop rule 2, on my copy and on the screen, at each (d, p) ---------------------------------------
    def rule2(self):
        cfg = self.cfg
        out = {"cases": [], "fires": False, "port_non_finite": 0,
               "what": "the zero syndrome through my copy in double precision and through the screen, per order and "
                       "basis, before the shots (plan section 2); on NVIDIA's module it is checked when its code "
                       "runs, through the zero-syndrome row of the file handed to it"}
        zero = np.zeros((1, self.ndet), dtype=np.uint8)
        for (k, p, _n, _m) in cfg["table"]:
            ps = self.ck["ps"][str(int(k))]
            for basis in cfg["bases"]:
                self._apart("rule2_f64", 1)
                self._apart("rule2_screen", 1)
                o = pipeline.run_network(self.net, zero, self.d, self.T, basis, mode="f64", keep_logits=1)
                port = screen_torch.port_zero_syndrome(self.screen, self.d, self.T, basis)
                mine = {"n_decisions_on": int(o["n_dec_on"][0]), "largest_decision_logit": float(o["max_dec"][0]),
                        "smallest_abs_decision_logit": float(o["margin_dec"][0]),
                        "residual_weight": int(np.asarray(o["residual"]).sum()), "pre_L": int(o["pre_L"][0])}
                out["cases"].append({"order": int(k), "p": float(p), "basis": basis, "my_copy_f64": mine, "port": port})
                out["port_non_finite"] += int(port.get("non_finite", 0) or 0)
                if mine["n_decisions_on"] > 0 or int(port["n_decisions_on"]) > 0:
                    out["fires"] = True
                # what my copy gives on the zero syndrome: the first row of the file handed to NVIDIA's code
                matcher = self.matcher[(int(k), basis)]
                m0 = pipeline.pm_decode(matcher, zero)
                p64 = (np.asarray(o["pre_L"], dtype=np.uint8) ^ pipeline.pm_decode(matcher, o["residual"])).astype(np.uint8)
                arrays = e_arrays(zero, np.zeros(1, dtype=np.uint8), m0, p64, p64, o["pre_L"], o["residual"],
                                  o["logits"], self.decm[basis], [-1], [0])
                name = "zero_k%d_%s.npz" % (int(k), basis)
                if self.e_dir:
                    save_npz(os.path.join(self.e_dir, name), arrays)
                    ps["zero_row"][basis] = {"file": name, "sha256": C.sha256_file(os.path.join(self.e_dir, name))}
        self.part_rec["rule2"] = out
        self.save_checkpoint()
        if out["fires"]:
            raise M.Rule2Stop("STOP RULE 2: the zero syndrome gives a correction (my copy or the screen); see 'parts' "
                              "-> 'rule2' in %s" % (G.CHECKPOINT_NAME,))
        if out["port_non_finite"] > 0:
            raise M.ScreenDisagreement({"message": M.SCREEN_STOP, "exit_code": C.EXIT_SCREEN, "where": "stop rule 2",
                                        "what": "the screen's logits of the zero syndrome are not all finite",
                                        "rule2": out, "utc": C.now_utc()})
        log("stop rule 2: no decision equals 1 on the zero syndrome (my copy and the screen; %d case(s))"
            % (len(out["cases"]),))

    # ---- 2. the port check: F's, unchanged; only its record is filed under G's names ------------------------
    def port_check(self):
        name = "g_port_check_%s_d%d.json" % (self.model, self.d)
        try:
            M.Measurement.port_check(self)
        except M.ScreenDisagreement as exc:
            exc.details["file"] = name
            raise
        finally:
            self._file_port_check(name)

    def _file_port_check(self, name):
        src = os.path.join(self.out, C.PORT_CHECK_NAME)
        try:
            if os.path.isfile(src):
                rep = C.read_json(src)
                rep["plan"] = ("PLAN_MEDIDA_G.md section 2: a port check at each (d, p), %d sampled shots per basis, "
                               "the limits of session 6 (for the Accurate model too); model %s, d = %d"
                               % (int(self.cfg["port_check_shots"]), self.model, self.d))
                rep["made_by"] = "f_measure.Measurement.port_check, unchanged; this record is filed under G's name"
                C.write_json_strict(os.path.join(self.out, name), C.json_safe(rep))
                os.remove(src)
            pc = self.ck.pop("port_check", None)
            if isinstance(pc, dict):
                pc["file"] = name
                self.part_rec["port_check"] = pc
            self.save_checkpoint()
        except Exception:
            traceback.print_exc()

    # ---- 3. the shots: which go to double precision (E = D u W u S) -----------------------------------------
    def _finish_sub(self, st, blk, handle, s, e, dets, obs):
        """One sub-batch of a block, as f_measure.Measurement._finish_sub up to the four counts by the screen; then
        G's own choice of the shots that are re-evaluated: D, W and the 1-in-10 sample S of the shots on which both
        are right and the screen has a decision inside the margin (in the technical test: every shot)."""
        cfg = self.cfg
        n = e - s
        t0 = time.time()
        l32 = handle.result()
        self.timing["screen_wait"] += time.time() - t0
        t0 = time.time()
        flat = np.asarray(l32).reshape(n, self.nvox)
        if flat.dtype != np.float32:
            raise M.Defect("the screen returned %r, not float32" % (flat.dtype,))
        if not bool(np.isfinite(flat).all()):
            raise M.ScreenDisagreement(self._nonfinite_details(blk, s, flat))
        dec = (flat >= 0).astype(np.uint8)                            # pipeline.threshold: logit >= 0, inclusive
        dm = self.decm[blk.basis]
        inm = ((np.abs(flat) <= self.m32) & dm).any(axis=1)           # a decision with |screen logit| <= margin
        pre, res = self._postprocess(dets, dec.reshape(n, 4, self.T, self.d, self.d), blk.basis)
        self.timing["postprocess"] += time.time() - t0
        t0 = time.time()
        matcher = self.matcher[(blk.k, blk.basis)]
        m_pred = pipeline.pm_decode(matcher, dets)                    # M: PyMatching alone
        p_pred = (pre ^ pipeline.pm_decode(matcher, res)).astype(np.uint8)   # P: frame XOR PyMatching on the residual
        self.timing["matching"] += time.time() - t0
        t0 = time.time()
        cat = (p_pred != obs).astype(np.int64) + 2 * (m_pred != obs).astype(np.int64)
        cnt = np.bincount(cat, minlength=4)
        for c in range(4):
            blk.screen_counts[c] += int(cnt[c])
        kind = np.zeros(n, dtype=np.uint8)
        kind[cat == C.CAT_PIPELINE_ONLY] = G.KIND_D10
        kind[cat == C.CAT_MATCHER_ONLY] = G.KIND_D01
        kind[cat == C.CAT_BOTH_WRONG] = G.KIND_W
        cand_idx = np.flatnonzero(inm & (cat == C.CAT_BOTH_RIGHT))   # N_in: both right, a decision inside the margin
        den = int(cfg["sample_denominator"])
        if self.every_shot:
            # THE TECHNICAL TEST: every shot goes through the chain, and NO SHOT IS LABELLED BY WHAT THE DECODERS GAVE
            # (plan section 5: "the decoders' outcomes on those shots are not reported"): no D, W or S, in the stored
            # shots, the block records and the ledger alike
            kind[:] = G.KIND_T
            cand_idx = cand_idx[:0]
        else:
            for q in cand_idx.tolist():
                if G.in_sample(blk.k, blk.b, blk.i, s + q, den):
                    kind[q] = G.KIND_S
        rows = np.flatnonzero(kind)
        blk.n_in_margin += int(inm.sum())
        blk.n_in_margin_concordant += int(cand_idx.size)              # here: N_in of this block (both right)
        if self.trace is not None:
            self.trace.append({"what": "screened", "k": blk.k, "basis": blk.basis, "i": blk.i, "s": int(s),
                               "p32": p_pred.copy(), "m": m_pred.copy(), "obs": np.array(obs), "inm": inm.copy(),
                               "kind": kind.copy()})
        if rows.size:
            blk.parts["j"].append(s + rows.astype(np.int64))
            blk.parts["dets"].append(dets[rows])
            blk.parts["l32"].append(flat[rows])
            blk.parts["p32"].append(p_pred[rows])
            blk.parts["m"].append(m_pred[rows])
            blk.parts["obs"].append(obs[rows])
            blk.parts["kind"].append(kind[rows])
        st.n_in += int(cand_idx.size)
        st.rest_active = False            # F's clause "all of them if they are fewer than 20,000" does not apply
        st.rest = []
        st.rest_n = 0
        self.timing["bookkeeping"] += time.time() - t0

    def _submit_block(self, blk):
        """The block is screened: its double-precision passes are counted in the ledger, then handed over."""
        blk.t_screened = time.time()
        parts, blk.parts = blk.parts, None
        if parts["j"]:
            blk.j_re = np.concatenate(parts["j"])
            blk.dets_re = np.concatenate(parts["dets"], axis=0)
            blk.l32_re = np.concatenate(parts["l32"], axis=0)
            blk.p32_re = np.concatenate(parts["p32"])
            blk.m_re = np.concatenate(parts["m"])
            blk.obs_re = np.concatenate(parts["obs"])
            blk.kind_re = np.concatenate(parts["kind"])
        else:
            blk.j_re = np.zeros(0, dtype=np.int64)
            blk.dets_re = np.zeros((0, self.ndet), dtype=np.uint8)
            blk.l32_re = np.zeros((0, self.nvox), dtype=np.float32)
            blk.p32_re = blk.m_re = blk.obs_re = blk.kind_re = np.zeros(0, dtype=np.uint8)
        blk.n_re = int(blk.j_re.size)
        by_kind = dict((kd, int((blk.kind_re == kd).sum())) for kd in (G.KIND_D10, G.KIND_D01, G.KIND_W, G.KIND_S,
                                                                      G.KIND_T))
        blk.by_kind = by_kind
        blk.n_disc = by_kind[G.KIND_D10] + by_kind[G.KIND_D01]
        blk.n_samp = by_kind[G.KIND_S]
        sc = blk.screen_counts
        if sum(sc) != blk.shots:
            raise M.Defect("the four counts of a block add up to %d, not to its %d shots" % (sum(sc), blk.shots))
        if self.technical:
            if by_kind[G.KIND_T] != blk.shots or blk.n_re != blk.shots:
                raise M.Defect("technical test: %d of the %d shots of a block go through the chain"
                               % (by_kind[G.KIND_T], blk.shots))
        else:
            if (by_kind[G.KIND_D10] != sc[C.CAT_PIPELINE_ONLY] or by_kind[G.KIND_D01] != sc[C.CAT_MATCHER_ONLY]
                    or by_kind[G.KIND_W] != sc[C.CAT_BOTH_WRONG]):
                raise M.Defect("the shots of D and W set apart (%r) are not those that the counts say (%r)"
                               % (by_kind, sc))
            if by_kind[G.KIND_S] > blk.n_in_margin_concordant:
                raise M.Defect("%d sampled shots among %d candidates" % (by_kind[G.KIND_S], blk.n_in_margin_concordant))
        dt = blk.t_screened - blk.t_start
        self.shots_done += blk.shots
        self.t_shots += dt
        self.block_clock.add(dt, blk.n_re)
        if self.technical:
            log("order %d p=%g %s block %d (seed %d): %d shots screened in %.1f s; every shot goes to double "
                "precision (%d passes); the technical test reports no count by decoder"
                % (blk.k, blk.p, blk.basis, blk.i, blk.seed, blk.shots, dt, blk.n_re))
        else:
            log("order %d p=%g %s block %d (seed %d): %d shots screened in %.1f s (%.0f shots/s; %.0f over the run); "
                "by the screen: %s; inside the margin %d (both right: %d); to double precision: %d of D + %d of W + "
                "%d of S"
                % (blk.k, blk.p, blk.basis, blk.i, blk.seed, blk.shots, dt, blk.shots / max(dt, 1e-9),
                   self.shots_done / max(self.t_shots, 1e-9), M._counts_text(sc), blk.n_in_margin,
                   blk.n_in_margin_concordant, blk.n_disc, by_kind[G.KIND_W], by_kind[G.KIND_S]))
        if blk.n_re:
            try:
                self.ledger.reserve_f64(blk.k, blk.basis, {"technical": by_kind[G.KIND_T]} if self.technical else
                                        {"discordant": blk.n_disc, "both_wrong": by_kind[G.KIND_W],
                                         "sample": by_kind[G.KIND_S]})
            except GL.CapReached as exc:
                self._not_counted(blk, "the cap of double-precision passes left no room for its %d passes" % (blk.n_re,))
                raise M.Stop(C.EXIT_STOPPED, "THE CAP OF DOUBLE-PRECISION PASSES IS REACHED: %s.  PLAN_MEDIDA_G.md "
                                             "section 3" % (exc,), C.STOP_CAP_F64)
            self.reeval.submit(blk.job_id, blk.basis, blk.dets_re)
        self.blocks_waiting.append(blk)

    def _close_block(self, blk, res):
        """The block's four counts after the re-evaluation, what is stored for its shots of E, its record, and the
        checkpoint."""
        removed, added = [0, 0, 0, 0], [0, 0, 0, 0]
        groups = GS.count_groups([])
        changed, agree, e_part = {}, None, None
        if blk.n_re:
            if res is None:
                raise M.Defect("block %r is closed without its double-precision passes" % (blk.job_id,))
            where = "order %d p=%g basis %s block %d" % (blk.k, blk.p, blk.basis, blk.i)
            cat32, cat64, agree = self._evaluate_f64(blk.k, blk.basis, blk.dets_re, blk.l32_re, blk.p32_re, blk.m_re,
                                                     blk.obs_re, blk.j_re, res, where)
            kind = blk.kind_re
            want = np.zeros(blk.n_re, dtype=np.int64)
            want[kind == G.KIND_D10] = C.CAT_PIPELINE_ONLY
            want[kind == G.KIND_D01] = C.CAT_MATCHER_ONLY
            want[kind == G.KIND_W] = C.CAT_BOTH_WRONG
            named = kind != G.KIND_T
            if bool((cat32[named] != want[named]).any()):
                raise M.Defect("%s: the kind of a shot of E is not what the screen's two predictions say of it: the "
                               "rows do not correspond" % (where,))
            dw = (kind == G.KIND_D10) | (kind == G.KIND_D01) | (kind == G.KIND_W)
            removed = [int(v) for v in np.bincount(cat32[dw], minlength=4)]
            added = [int(v) for v in np.bincount(cat64[dw], minlength=4)]
            pw64 = (cat64 & 1).astype(np.uint8)
            p64 = (blk.obs_re ^ pw64).astype(np.uint8)
            mw = (blk.m_re != blk.obs_re)
            try:
                groups = GS.count_groups(zip(kind.tolist(), mw.tolist(), pw64.astype(bool).tolist()))
            except ValueError as exc:
                raise M.Defect("%s: %s" % (where, exc))
            if self.trace is not None:
                self.trace.append({"what": "reevaluated", "k": blk.k, "basis": blk.basis, "i": blk.i,
                                   "j": blk.j_re.copy(), "kind": kind.copy(), "cat32": cat32.copy(),
                                   "cat64": cat64.copy(), "p64": p64.copy()})
            for name, kd in (("D", (G.KIND_D10, G.KIND_D01)), ("W", (G.KIND_W,)), ("S", (G.KIND_S,))):
                sel = np.isin(kind, kd)
                changed[name] = int((sel & (cat32 != cat64)).sum())
                if not self.technical:
                    self._list_changed(blk.k, blk.p, blk.basis, blk.i, name, blk.j_re, cat32, cat64, sel)
            if self.e_dir:
                name = "E_k%d_%s_b%05d.npz" % (blk.k, blk.basis, blk.i)
                save_npz(os.path.join(self.e_dir, name),
                         e_arrays(blk.dets_re, blk.obs_re, blk.m_re, blk.p32_re, p64, res["pre_L"], res["residual"],
                                  res["logits"], self.decm[blk.basis], blk.j_re, kind))
                e_part = {"file": name, "sha256": C.sha256_file(os.path.join(self.e_dir, name)), "rows": blk.n_re}
        if self.technical:
            # no shot is labelled D or W in the technical test, so there is nothing to re-count, and the screen's
            # counts by decoder go nowhere, not even into a message (plan section 5)
            final = None
        else:
            try:
                final = G.apply_reevaluation_g(blk.screen_counts, removed, added)
            except G.PlanError as exc:
                raise M.Defect("block %r: %s" % (blk.job_id, exc))
        if self.technical:
            # THE TECHNICAL TEST: no shot is labelled by what the decoders gave, so there are no counts to compare;
            # the check is that every shot went through the chain, and NO MESSAGE CARRIES A COUNT BY DECODER
            if blk.n_re != blk.shots or int(groups["t"]) != blk.n_re:
                raise M.Defect("technical test, block %r: not every shot of the block went through the chain"
                               % (blk.job_id,))
        elif blk.n_re and (final[C.CAT_PIPELINE_ONLY] != groups["n10"] or final[C.CAT_MATCHER_ONLY] != groups["n01"]
                           or final[C.CAT_BOTH_WRONG] != groups["n11"]):
            raise M.Defect("block %r: the four counts %r and the counts of the pairs %r do not agree"
                           % (blk.job_id, final, groups))
        now = time.time()
        dt = (blk.t_screened or now) - blk.t_start
        by_kind = getattr(blk, "by_kind", {})
        rec = {"order": blk.k, "p": blk.p, "basis": blk.basis, "basis_index": blk.b, "block": blk.i, "seed": blk.seed,
               "shots": blk.shots, "shots_sha256": blk.sha, "status": "complete",
               "counts_by_the_screen": None if self.technical else C.counts_dict(blk.screen_counts),
               "counts": None if self.technical else C.counts_dict(final),
               "groups": None if self.technical else groups,
               "zero_syndrome_shots": blk.n_zero, "screen_in_margin_shots": blk.n_in_margin,
               "in_margin_both_right": None if self.technical else blk.n_in_margin_concordant,
               "reevaluated": ({"technical": int(by_kind.get(G.KIND_T, 0))} if self.technical else
                               {"discordant": blk.n_disc, "both_wrong": int(by_kind.get(G.KIND_W, 0)),
                                "sample": blk.n_samp}),
               "changed": None if self.technical else changed,
               "agreement_with_the_screen": agree, "e_part": e_part,
               "started_utc": blk.started_utc, "closed_utc": C.now_utc(),
               "seconds": {"screened": dt, "until_closed": now - blk.t_start},
               "shots_per_second": blk.shots / max(dt, 1e-9)}
        ps = self.ck["ps"][str(blk.k)]
        ps["blocks"].append(rec)
        blk.closed = True
        ps["shots_made"][blk.basis] = int(ps["shots_made"].get(blk.basis, 0)) + blk.shots
        blk.dets_re = blk.l32_re = None
        self.save_checkpoint()

    def _not_counted(self, blk, why):
        if blk.not_counted:
            return
        blk.not_counted = True
        ps = self.ck["ps"][str(blk.k)]
        ps["blocks_not_counted"].append({"order": blk.k, "p": blk.p, "basis": blk.basis, "block": blk.i,
                                         "seed": blk.seed, "shots": blk.shots, "why": why,
                                         "counted_in_the_ledger": True})
        log("order %d p=%g %s block %d is NOT counted: %s" % (blk.k, blk.p, blk.basis, blk.i, why))

    def _complete_rest(self, st, k, ps):
        """F re-evaluated every in-margin shot of a p that ended with fewer than 20,000 of them.  PLAN_MEDIDA_G.md
        section 2: that clause does not apply.  Nothing is re-evaluated here."""
        ps["sample_rule"] = ("of the shots on which both are right and the screen has a decision inside the margin "
                             "(N_in), those fixed by the SHA-256 of the shot's identity, 1 in %d; every shot of D and "
                             "of W%s" % (int(self.cfg["sample_denominator"]),
                                         "; in the technical test every shot" if self.every_shot else ""))
        ps["rest"] = None
        ps["in_margin_both_right_screened"] = None if self.every_shot else int(st.n_in)

    def write_disagreement(self, details):
        try:
            C.write_json_strict(os.path.join(self.out, G.DISAGREES_NAME), C.json_safe(details))
        except Exception:
            traceback.print_exc()


# ----------------------------------------------------------------------------
# a run
# ----------------------------------------------------------------------------

def _write_ck(path, ck):
    ck["updated_utc"] = C.now_utc()
    C.write_json_strict(path, C.json_safe(ck))


def final_code(ck):
    statuses = [ck["ps"][key]["status"] for key in ck["order_of_ps"]]
    if all(s == "complete" for s in statuses):
        return C.EXIT_OK
    if all(s in ("complete", "cut") for s in statuses):
        return C.EXIT_CUT
    raise M.Defect("the orders ended with the statuses %r" % (statuses,))


def run_measure_g(cfg, keep=None):
    """The measurement of one run.  Returns the exit code of plan section 5; the checkpoint always holds what was
    done.  keep: a dict that receives the GMeasurement objects under 'parts' (the self-checks read their traces)."""
    out = cfg["out"]
    ck = new_checkpoint(cfg)
    ck_path = os.path.join(out, G.CHECKPOINT_NAME)
    st = {"ledger": None, "m": None}
    if keep is not None:
        keep["parts"] = []
        keep["checkpoint"] = ck
    code, reason, kind = C.EXIT_STOPPED, "ERROR: the program ended without a result", C.STOP_ERROR
    try:
        try:
            os.makedirs(out, exist_ok=True)
            try:
                G.validate_config(cfg)
                if not isinstance(cfg.get("net_specs"), dict):
                    raise G.PlanError("the networks are needed (net_specs)")
            except (G.PlanError, KeyError, ValueError, TypeError) as exc:
                raise M.Refused("configuration: %s" % (exc,))
            if os.path.isfile(ck_path):
                aside = "%s.earlier.%d.json" % (ck_path[:-len(".json")], int(time.time()))
                os.replace(ck_path, aside)
                ck["flags"].append("a checkpoint of an earlier start was in the output folder: it is kept as %s"
                                   % (os.path.basename(aside),))
            _write_ck(ck_path, ck)
            if cfg["check_plan"]:
                ok, sha = G.plan_check(cfg["plan_path"]) if cfg.get("plan_path") else (False, None)
                ck["plan_sha256_found"] = sha
                if not ok:
                    raise M.Refused("the plan file %r has SHA-256 %s, the code pins %s (g_core.PLAN_G_SHA256): the "
                                    "run does not start" % (cfg.get("plan_path"), sha, G.PLAN_G_SHA256))
            else:
                ck["flags"].append("the plan file was not checked against its pin (a self-check configuration)")
            try:
                st["ledger"] = GL.start(os.path.join(out, G.LEDGER_NAME), cfg["run"], cfg["orders"], cfg["caps"],
                                        prior_paths=list(cfg.get("prior_ledgers") or ()),
                                        start_info=dict(cfg.get("start_info") or {}, code_hash=cfg.get("code_hash")))
            except GL.LedgerRefused as exc:
                raise M.Refused(str(exc))
            for part in G.parts_of(cfg["orders"]):
                m = GMeasurement(cfg, part, ck, st["ledger"])
                st["m"] = m
                if keep is not None:
                    keep["parts"].append(m)
                m.setup_part()
                m.rule2()
                m.port_check()
                for row in m.cfg["table"]:
                    m.run_p(row)
                m.close_part()
            code, reason, kind = final_code(ck), None, None
        except M.Refused as exc:
            code, reason, kind = C.EXIT_STOPPED, "REFUSED: %s" % (exc,), C.STOP_REFUSED
        except M.Rule2Stop as exc:
            code, reason, kind = C.EXIT_RULE2, str(exc), C.STOP_RULE2
        except M.ScreenDisagreement as exc:
            code, reason, kind = (C.EXIT_SCREEN, "%s (%s; %s)" % (M.SCREEN_STOP, exc.details.get("where"),
                                                                  G.DISAGREES_NAME), C.STOP_SCREEN)
            _write_disagreement(out, exc.details)
        except M.Defect as exc:
            code, reason, kind = C.EXIT_STOPPED, "DEFECT: %s" % (exc,), C.STOP_DEFECT
        except M.Stop as exc:
            code, reason, kind = exc.code, exc.reason, exc.kind
            late = st["m"].drain_after_stop() if st["m"] is not None else None
            if late is not None:
                code, reason, kind = late[0], late[1], late[3]
                if late[2] is not None:
                    _write_disagreement(out, late[2])
        except Exception:
            code, reason, kind = C.EXIT_STOPPED, "ERROR:\n" + traceback.format_exc(), C.STOP_ERROR
    finally:
        _finish(cfg, ck, ck_path, st, code, reason, kind)
    if reason:
        log("END: exit code %d (%s): %s" % (code, G.EXIT_MEANING.get(code, "?"), reason))
    else:
        log("END: exit code %d (%s)" % (code, G.EXIT_MEANING.get(code, "?")))
    return code


def _write_disagreement(out, details):
    try:
        C.write_json_strict(os.path.join(out, G.DISAGREES_NAME), C.json_safe(details))
    except Exception:
        traceback.print_exc()


def _finish(cfg, ck, ck_path, st, code, reason, kind):
    """Never raises: the checkpoint is written whatever happened."""
    m = st.get("m")
    try:
        if m is not None:
            for blk in m.blocks_waiting:
                m._not_counted(blk, "the run stopped before its double-precision passes were back")
            m.blocks_waiting = []
        for ps in ck["ps"].values():
            if ps["status"] == "running":
                ps["status"] = "stopped"
                ps["ended_utc"] = C.now_utc()
        ck["state"] = "finished" if code in (C.EXIT_OK, C.EXIT_CUT) else "stopped"
        ck["exit_code"] = int(code)
        if code in (C.EXIT_OK, C.EXIT_CUT) and not reason:
            ck["stop"] = None
        else:
            kind = kind or C.stop_kind_from_reason(reason)
            ck["stop"] = {"exit_code": int(code), "reason": reason, "kind": kind, "utc": C.now_utc(),
                          "an_order_that_has_the_vendors_outcomes_keeps_its_sentences": bool(
                              int(code) == C.EXIT_STOPPED and kind in G.STOPS_THAT_KEEP_SENTENCES),
                          "note": "plan section 5: after exit 15, exit 11, a DEFECT or an unexpected error, G.07 for "
                                  "every order of the run; after exit 10 by a cap, a signal or a kill from outside, "
                                  "an order that is complete or cut and has the vendor's outcomes keeps its "
                                  "sentences"}
        if m is not None:
            if m.screen is not None:
                m.part_rec["screen"] = m.screen.info()
            ck["throughput"] = {"shots_screened_by_the_last_part": m.shots_done,
                                "seconds_screening_blocks": m.t_shots,
                                "shots_per_second": (m.shots_done / m.t_shots) if m.t_shots > 0 else None}
        led = st.get("ledger")
        if led is not None and int(code) == C.EXIT_RULE2:
            # plan section 5: "A stop by stop rule 2 ... is a run even if no shot of the table was drawn"
            led.mark_spent("stopped by stop rule 2")
        if led is not None and int(code) == C.EXIT_SCREEN:
            # plan section 5: "After exit 15 ... G.07 is said for every order of that run" -- a run, also when it
            # stopped before its first block (the port check, or a non-finite logit of the screen at stop rule 2):
            # plan section 7, reading 22.  A later start of it refuses.
            led.mark_spent("stopped with exit 15 (the screen disagrees with my copy)")
        if m is not None:
            m.save_checkpoint()
        else:
            _write_ck(ck_path, ck)
    except Exception:
        traceback.print_exc()
        try:
            _write_ck(ck_path, ck)
        except Exception:
            traceback.print_exc()
    try:
        if m is not None:
            m.close()
    except Exception:
        traceback.print_exc()


def vendor_orders(out):
    """The orders that go to NVIDIA's code after the measurement: those that are complete or cut, when the
    measurement ended with 0 or 14, or with 10 by the cap of double-precision passes or of screened shots (plan
    section 5: after exit 10 by a cap an order that is complete or cut and has the vendor's outcomes keeps its
    sentences).  After any other end: none."""
    try:
        ck = C.read_json(os.path.join(out, G.CHECKPOINT_NAME))
    except (OSError, ValueError):
        return []
    code = ck.get("exit_code")
    if ck.get("state") == "running" or code is None:
        return []
    kind = (ck.get("stop") or {}).get("kind")
    if int(code) not in (C.EXIT_OK, C.EXIT_CUT) and not (int(code) == C.EXIT_STOPPED
                                                        and kind in (C.STOP_CAP_F64, C.STOP_CAP_SCREENED)):
        return []
    # an order cut before its first block has no shot: it is not sent (plan section 7, reading 21)
    return [int(key) for key in ck["order_of_ps"]
            if ck["ps"][key]["status"] in ("complete", "cut") and G.shots_made_of(ck["ps"][key]) > 0]


def prior_check(run, out, prior_paths):
    """Plan section 5, before anything else is done: "Once a block of the table was drawn the run's ledger is copied
    into the code dataset and a later start refuses."  Returns 3 (and says why) when a ledger of this run that is
    spent is in the output folder or among the ledgers that travel with the code, or when one of those cannot be
    read; 0 otherwise.  The same rule is applied again by g_ledger.start when the measurement opens its ledger.  The
    technical test is never refused."""
    refused = 0
    for path in [os.path.join(out, G.LEDGER_NAME)] + list(prior_paths or []):
        if not path or not os.path.isfile(path):
            continue
        try:
            st = GL.read_state(path)
        except GL.LedgerRefused as exc:
            print("REFUSED: %s" % (exc,))
            refused = 3
            continue
        if st["run"] != str(run):
            print("ledger %s: run %s, not this run (%s): not this run's" % (path, st["run"], run))
            continue
        if str(run) == G.TECHNICAL_RUN:
            print("ledger %s: an earlier start of the technical test; it refuses nothing" % (path,))
            continue
        if st["spent"]:
            print("REFUSED: the ledger %s is that of a run %s that was already made (%s; %d screened shots, %d rows "
                  "handed to NVIDIA's code)" % (path, G.run_label(run), "; ".join(st["spent_why"]) or "spent",
                                               st["screened"], st["nvidia_rows"]))
            refused = 3
        else:
            print("ledger %s: an earlier start of run %s that drew no shot and handed no row to NVIDIA's code: its "
                  "passes are carried" % (path, G.run_label(run)))
    if not refused:
        print("the one-run rule: no ledger of a run %s that was already made was found" % (G.run_label(run),))
    return refused


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

def _weights(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit("--weights expects MODEL=PATH, got %r" % (item,))
        key, path = item.split("=", 1)
        key = key.strip().lower()
        if key not in G.MODELS:
            raise SystemExit("--weights: unknown model %r" % (key,))
        out[key] = {"kind": "file", "path": os.path.abspath(path), "sha256": G.MODELS[key]["sha256"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Measurement G (PLAN_MEDIDA_G.md).")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("plan-pin", help="print the SHA-256 that the code pins for PLAN_MEDIDA_G.md")
    r = sub.add_parser("run", help="the measurement of one run (cloud machine only)")
    r.add_argument("--run", required=True, choices=list(G.RUNS) + [G.TECHNICAL_RUN])
    r.add_argument("--out", required=True)
    r.add_argument("--weights", action="append", required=True, metavar="MODEL=FILE",
                   help="fast=FILE and/or accurate=FILE: the weight file of every model of the run's orders")
    r.add_argument("--plan", required=True, help="PLAN_MEDIDA_G.md (its SHA-256 must be the pinned one)")
    r.add_argument("--prior-ledger", action="append", default=[],
                   help="a g_ledger.json of an earlier start, from g_prior/ of the code dataset (repeatable)")
    r.add_argument("--code-hash", default=None)
    r.add_argument("--require-gpu", action="store_true")
    r.add_argument("--device", default="auto")
    r.add_argument("--deadline-epoch", type=float, default=None)
    r.add_argument("--step-end-epoch", type=float, default=None)
    r.add_argument("--sub-batch", type=int, default=RUN_OPTIONS["sub_batch"])
    r.add_argument("--post-threads", type=int, default=RUN_OPTIONS["post_threads"])
    r.add_argument("--f64-workers", type=int, default=RUN_OPTIONS["f64_workers"])
    r.add_argument("--f64-threads", type=int, default=RUN_OPTIONS["f64_threads"])
    v = sub.add_parser("vendor-orders", help="print the orders that go to NVIDIA's code (complete or cut)")
    v.add_argument("--out", required=True)
    c = sub.add_parser("prior-check", help="the one-run rule, before anything else: exit 3 when this run was made")
    c.add_argument("--run", required=True, choices=list(G.RUNS) + [G.TECHNICAL_RUN])
    c.add_argument("--out", required=True)
    c.add_argument("--prior-ledger", action="append", default=[])
    s = sub.add_parser("summarize", help="G_SUMMARY.txt and g_results.json from what the run left")
    s.add_argument("--out", required=True)
    for name in ("status", "reason", "rules-sha", "plan-sha", "code-hash", "gpu", "minutes", "steps-tsv", "flags",
                 "measure-rc"):
        s.add_argument("--" + name, default=None)
    e = sub.add_parser("exit-code", help="print the exit code that the checkpoint stands for")
    e.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "plan-pin":
        print(G.PLAN_G_SHA256)
        return 0
    if args.cmd == "run":
        M.install_signals()
        specs = _weights(args.weights)
        cfg = make_config(args.run, out=args.out, plan_path=args.plan, prior_ledgers=tuple(args.prior_ledger),
                          code_hash=args.code_hash, require_gpu=bool(args.require_gpu), device=args.device,
                          deadline_epoch=args.deadline_epoch, step_end_epoch=args.step_end_epoch,
                          sub_batch=args.sub_batch, post_threads=args.post_threads, f64_workers=args.f64_workers,
                          f64_threads=args.f64_threads, net_specs=specs,
                          start_info={"run": args.run, "pid": os.getpid()})
        return run_measure_g(cfg)
    if args.cmd == "vendor-orders":
        print(" ".join(str(k) for k in vendor_orders(args.out)))
        return 0
    if args.cmd == "prior-check":
        return prior_check(args.run, args.out, args.prior_ledger)
    if args.cmd == "summarize":
        import g_summary
        return g_summary.summarize(args.out, status=args.status, reason=args.reason, rules_sha=args.rules_sha,
                                   plan_sha=args.plan_sha, code_hash=args.code_hash, gpu=args.gpu,
                                   minutes=args.minutes, steps_tsv=args.steps_tsv, flags_path=args.flags,
                                   process_exit_code=args.measure_rc)
    if args.cmd == "exit-code":
        import g_summary
        print(g_summary.exit_code_of(os.path.join(args.out, G.CHECKPOINT_NAME)))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
