# -*- coding: utf-8 -*-
"""
kaggle_phase_b2.py -- PHASE B, version 2 (after review 68).  Kaggle only; NVIDIA's code only (commit 2747f529).

As phase B (generator built as train.py builds it; NVIDIA fault keys -> H columns; generate_batch unchanged except
its sampling call; trainX checked bit for bit against dets_to_predecoder_inputs of the stored syndrome), plus:
  A-9  every circuit fault merged into a member mechanism is converted; the target is called INVARIANT when all give
       the same trainY; otherwise the member uses the fault of largest NVIDIA column probability (ties: the Stim
       representative if it is among them, else the lowest column).  Counts reported.
  A-4  TARGET CHECK, NVIDIA route: trainY fed as the pre-decoder output (logit +1 / -1) to NVIDIA's evaluation module
       (PreDecoderMemoryEvalModule.forward: thresholds, post_matrices, residual recurrence); required: residual = 0 on
       all 720 detectors and pre_L = stored logical flip.  The module's own trainX is also compared with ours.
  A-5  NVIDIA's model with the released weights, loaded by NVIDIA's load_safetensors and cast to fp32 as in
       training, eval mode (dropout off), CPU: decisions, pre_L and residual through the same module; compared with
       the stored pre_L / residual of each certified case; Hamming distance between A0's decisions and trainY.
  B-10 targets of the shared-member subsets of the held-out cases (nearest-variant memoriser), from split_d9_v2.
  A-7  noise: A1 (NVIDIA's upscaled default, target 6e-3) vs the A2 mix models p*config/max_group; per-column p
       vectors compared bit for bit (mix at p = 0.006 must equal A1).

Usage: python kaggle_phase_b2.py NVIDIA_CODE_DIR NVIDIA_REPO PHASE_A2_JSON SPLIT_V2_JSON WEIGHTS OUT_DIR WORK_DIR
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from types import SimpleNamespace

CODE, REPO, A2JSON, SPLITV2, WEIGHTS, OUTDIR, WORKDIR = sys.argv[1:8]
sys.path.insert(0, CODE)
os.chdir(REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
LOG = []
D = R = 9
NDET = 2 * R * ((D * D - 1) // 2)
P_MIX = (0.001, 0.0015, 0.002, 0.003, 0.006)


def log(msg):
    line = "[B2 %7.1fs] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    LOG.append(line)


def merged_config():
    from omegaconf import OmegaConf
    from workflows.config_validator import apply_public_defaults_and_model, validate_public_config
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(REPO, "conf"), version_base="1.3"):
        cfg = compose(config_name="config_public")
    spec = validate_public_config(cfg)
    return apply_public_defaults_and_model(cfg, spec), OmegaConf


def main():
    out = {"checks": {}}
    A = json.load(open(A2JSON, encoding="utf-8"))
    SP = json.load(open(SPLITV2, encoding="utf-8"))
    from data.generator_torch import QCDataGeneratorTorch
    from data.predecoder_transform import dets_to_predecoder_inputs
    from evaluation.logical_error_rate import PreDecoderMemoryEvalModule, _build_stab_maps
    from export.safetensors_utils import load_safetensors
    from qec.noise_model import NoiseModel, get_grouped_totals, get_training_upscaled_noise_model
    from qec.precompute_dem import (build_probability_vector_surface_code, extract_cnot_structure_from_stim_text,
                                    generate_all_errors_local, replicate_metadata_across_rounds)
    from qec.surface_code.memory_circuit import MemoryCircuit
    import qec.surface_code.memory_circuit_torch as mct

    merged, OmegaConf = merged_config()
    dd = merged.data
    he = dict(timelike_he=bool(dd.timelike_he), num_he_cycles=int(dd.num_he_cycles),
              use_weight2=bool(getattr(dd, "use_weight2", dd.use_weight2_timelike)),
              max_passes_w1=int(dd.max_passes_w1), max_passes_w2=int(dd.max_passes_w2))
    rotation = str(dd.code_rotation).upper()
    code_type = str(getattr(merged, "code", "surface"))
    user_nm = NoiseModel.from_config_dict(dict(OmegaConf.to_container(dd.noise_model, resolve=True)))
    nm, _ = get_training_upscaled_noise_model(user_nm, code_type=code_type, skip_upscale=True)
    pe = float(1.25 * nm.get_max_probability())
    out["checks"]["config"] = {"he": he, "rotation": rotation, "p_placeholder": pe}

    # ---------------- A-7: noise of A1 and of the A2 mix ----------------
    try:
        nm_a1, info_a1 = get_training_upscaled_noise_model(user_nm, code_type=code_type, skip_upscale=False)
        maxg = float(get_grouped_totals(user_nm)["max_group"])
        base = user_nm.to_config_dict()
        mix = {p: NoiseModel.from_config_dict({k: float(v) * (p / maxg) for k, v in base.items()}) for p in P_MIX}
        a7 = {"user_max_group": maxg, "a1_message": str(info_a1.get("message")),
              "a1_max_group": float(get_grouped_totals(nm_a1)["max_group"]),
              "mix_max_group": {str(p): float(get_grouped_totals(m)["max_group"]) for p, m in mix.items()}}
        for b in ("X", "Z"):
            kw = dict(distance=D, n_rounds=R, basis=b, code_rotation=rotation, p_scalar=pe)
            pa1 = build_probability_vector_surface_code(noise_model=nm_a1, **kw)
            p03 = build_probability_vector_surface_code(noise_model=nm, **kw)
            pm = {p: build_probability_vector_surface_code(noise_model=m, **kw) for p, m in mix.items()}
            a7[b] = {"mix_0.006_equals_A1_bitwise": bool(np.array_equal(pm[0.006], pa1)),
                     "A1_differs_from_skip_upscale_0.003": bool(not np.array_equal(pa1, p03)),
                     "mix_0.003_equals_skip_upscale": bool(np.array_equal(pm[0.003], p03)),
                     "A1_max_column_p": float(pa1.max()), "skip_upscale_max_column_p": float(p03.max())}
        out["checks"]["A7_noise"] = a7
        log("A-7: %s" % json.dumps(a7))
    except Exception:  # noqa: BLE001
        out["checks"]["A7_noise"] = {"error": traceback.format_exc()[-1500:]}
        log("A-7 failed: %s" % traceback.format_exc()[-600:])

    gen = QCDataGeneratorTorch(distance=D, n_rounds=R, p_error=pe, p_min=pe, p_max=pe, measure_basis="both",
                               rank=0, global_rank=0, mode="train", verbose=False, decompose_y=False,
                               precomputed_frames_dir=None, code_rotation=rotation, noise_model=nm,
                               use_compile=False, compile_chunk_size=2, compute_dtype=None, use_coset_search=False,
                               coset_max_generators=20, use_dense_overlap=False, use_parallel_spacelike=False,
                               device=torch.device("cpu"), base_seed=0, **he)
    FR = {}

    def fake(H, p, batch_size, device_id=None, seed=None):
        return FR["frames"]

    mct.dem_sampling = fake

    def run_gen(sim, frames):
        X, Y, Ox, Oz = [], [], [], []
        for s in range(0, frames.shape[0], 64):
            FR["frames"] = frames[s:s + 64].contiguous()
            tX, tY, _m, xc, zc = sim.generate_batch(batch_size=FR["frames"].shape[0], return_aux=True)
            X.append(tX.float())
            Y.append(tY.float())
            Ox.append(xc[:, -1].to(torch.uint8))
            Oz.append(zc[:, -1].to(torch.uint8))
        if not X:
            z = torch.zeros((0, 4, R, D, D))
            return z, z, torch.zeros((0, D * D), dtype=torch.uint8), torch.zeros((0, D * D), dtype=torch.uint8)
        return torch.cat(X), torch.cat(Y), torch.cat(Ox), torch.cat(Oz)

    def dets_tensor(lists):
        t = torch.zeros((len(lists), NDET), dtype=torch.uint8)
        for i, dl in enumerate(lists):
            if dl:
                t[i, torch.as_tensor(dl, dtype=torch.long)] = 1
        return t

    def logical(b, xl, zl):
        return ((zl[:, :D] if b == "X" else xl[:, ::D]).sum(1) % 2).to(torch.uint8)

    class Feed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.logits = None
            self.seen = None

        def forward(self, x):
            self.seen = x.detach().clone()
            if tuple(x.shape) != tuple(self.logits.shape):
                raise AssertionError("Feed: input %r vs logits %r" % (tuple(x.shape), tuple(self.logits.shape)))
            return self.logits

    obj = load_safetensors(WEIGHTS, device="cpu")
    a0 = next(o for o in (obj if isinstance(obj, (tuple, list)) else [obj]) if isinstance(o, torch.nn.Module))
    a0 = a0.float().eval()
    log("released model loaded by NVIDIA's loader, cast to fp32: %s" % type(a0).__name__)
    maps = _build_stab_maps(D, rotation)

    def eval_module(model, b):
        cfg = SimpleNamespace(distance=D, enable_fp16=False, data=SimpleNamespace(code_rotation=rotation),
                              test=SimpleNamespace(meas_basis_test=b, th_data=0.0, th_syn=0.0,
                                                   sampling_mode="threshold", temperature=1.0, n_rounds=R))
        return PreDecoderMemoryEvalModule(model, cfg, maps, torch.device("cpu")).eval()

    allrec = A["records"] + A["controls"]
    examples, failures = [], []
    a9 = {"members": 0, "members_with_alternatives": 0, "alternatives_total": 0, "alternatives_not_found": 0,
          "members_non_invariant": 0, "members_changed_by_rule": 0, "cases_target_changed": 0}
    sub_rows = []
    heldout = SP["heldout_overlap"]
    for b in ("X", "Z"):
        sim = gen.sim_X if b == "X" else gen.sim_Z
        mc = MemoryCircuit(distance=D, idle_error=pe, sqgate_error=pe, tqgate_error=pe, spam_error=2.0 / 3.0 * pe,
                           n_rounds=R, basis=b, code_rotation=rotation, noise_model=nm)
        mc.set_error_rates()
        cnot, cxt = extract_cnot_structure_from_stim_text(mc.circuit)
        _e, ml = generate_all_errors_local(t_total=int(len(cxt) + 2), nq=int(sim.nq), controls_by_layer=cnot,
                                           cx_times=cxt)
        mg = replicate_metadata_across_rounds(metadata_local=ml, n_rounds=R)
        col = {(int(r), int(tt), int(q), str(et), int(q2)): int(g) for (g, r, tt, q, et, q2) in mg if g > 0}
        H = sim.H
        pvec = sim.p.cpu().numpy()

        def frames_of(cols_list):
            fr = torch.zeros((len(cols_list), H.shape[0]), dtype=torch.uint8)
            for i, cols in enumerate(cols_list):
                for g_ in cols:
                    fr[i] ^= H[:, g_]
            return fr

        recs = [r for r in allrec if r["basis"] == b]
        ok = []
        for r in recs:
            cols, alts = [], []
            for m in r["member_info"]:
                g0 = col.get(tuple(m["nv_key"]))
                ac = []
                for k in m.get("alt_keys", []):
                    gk = col.get(tuple(k))
                    if gk is None:
                        a9["alternatives_not_found"] += 1
                    elif gk not in ac:
                        ac.append(gk)
                cols.append(g0)
                alts.append(ac)
            if any(c is None for c in cols):
                failures.append({"id": r["id"], "kind": r["kind"], "basis": b, "reason": "member key not in NVIDIA's "
                                 "fault enumeration"})
                continue
            r["_rep"], r["_alts"] = cols, alts
            ok.append(r)
        # A-9 variants
        var_cols, var_meta = [], []
        for ri, r in enumerate(ok):
            var_cols.append(list(r["_rep"]))
            var_meta.append((ri, -1, None))
            for mi, ac in enumerate(r["_alts"]):
                for gk in ac:
                    if gk != r["_rep"][mi]:
                        c2 = list(r["_rep"])
                        c2[mi] = gk
                        var_cols.append(c2)
                        var_meta.append((ri, mi, gk))
        _vx, vY, _a, _b = run_gen(sim, frames_of(var_cols))
        base_y = {}
        for k, (ri, mi, gk) in enumerate(var_meta):
            if mi == -1:
                base_y[ri] = vY[k]
        diff = {}
        for k, (ri, mi, gk) in enumerate(var_meta):
            if mi >= 0 and not torch.equal(vY[k], base_y[ri]):
                diff.setdefault((ri, mi), []).append(gk)
        for ri, r in enumerate(ok):
            final = list(r["_rep"])
            r["_a9"] = []
            for mi, ac in enumerate(r["_alts"]):
                a9["members"] += 1
                others = [gk for gk in ac if gk != r["_rep"][mi]]
                if others:
                    a9["members_with_alternatives"] += 1
                    a9["alternatives_total"] += len(others)
                if (ri, mi) in diff:
                    a9["members_non_invariant"] += 1
                    pool = sorted(set(ac) | {r["_rep"][mi]})
                    pmax = max(float(pvec[gk]) for gk in pool)
                    best = [gk for gk in pool if float(pvec[gk]) == pmax]
                    choice = r["_rep"][mi] if r["_rep"][mi] in best else min(best)
                    if choice != r["_rep"][mi]:
                        a9["members_changed_by_rule"] += 1
                    final[mi] = choice
                    r["_a9"].append({"member": mi, "n_alternatives": len(pool), "n_differing": len(diff[(ri, mi)]),
                                     "chosen_column": choice, "representative_column": r["_rep"][mi]})
            r["_cols"] = final
            if final != r["_rep"]:
                a9["cases_target_changed"] += 1
        # final conversion
        tX, tY, Ox, Oz = run_gen(sim, frames_of([r["_cols"] for r in ok]))
        eX = dets_to_predecoder_inputs(dets_tensor([r["syndrome"] for r in ok]), distance=D, n_rounds=R, basis=b,
                                       code_rotation=rotation)[0].float()
        obs = logical(b, Ox, Oz)
        dets = dets_tensor([r["syndrome"] for r in ok])
        # A-4: target through NVIDIA's evaluation module
        feed = Feed()
        emf = eval_module(feed, b)
        t_pre, t_res, mod_x_equal = [], [], []
        for s in range(0, len(ok), 128):
            feed.logits = tY[s:s + 128] * 2.0 - 1.0
            o = emf(dets[s:s + 128])
            t_pre.append(o[:, 0])
            t_res.append(o[:, 1:])
            mod_x_equal += [bool(torch.equal(feed.seen[i].float(), tX[s + i])) for i in range(feed.seen.shape[0])]
        t_pre = torch.cat(t_pre) if t_pre else torch.zeros(0, dtype=torch.uint8)
        t_res = torch.cat(t_res) if t_res else torch.zeros((0, NDET), dtype=torch.uint8)
        # A-5: released model, fp32, through the same module
        em0 = eval_module(a0, b)
        a_pre, a_res, a_dec = [], [], []
        for s in range(0, len(ok), 64):
            o = em0(dets[s:s + 64])
            a_pre.append(o[:, 0])
            a_res.append(o[:, 1:])
            a_dec.append((a0(tX[s:s + 64]) >= 0.0).to(torch.uint8))
        a_pre = torch.cat(a_pre) if a_pre else torch.zeros(0, dtype=torch.uint8)
        a_res = torch.cat(a_res) if a_res else torch.zeros((0, NDET), dtype=torch.uint8)
        a_dec = torch.cat(a_dec) if a_dec else torch.zeros((0, 4, R, D, D), dtype=torch.uint8)
        for i, r in enumerate(ok):
            reasons = []
            eq_all = bool(torch.equal(tX[i], eX[i]))
            if not eq_all:
                reasons.append("input differs from NVIDIA's transform of the stored syndrome")
            ob_ok = int(obs[i]) == int(r["logical_flip"])
            if not ob_ok:
                reasons.append("logical flip of the raw frame differs")
            tres0 = int(t_res[i].sum()) == 0
            tpre_ok = int(t_pre[i]) == int(r["logical_flip"])
            if not tres0:
                reasons.append("target leaves %d residual detection events (NVIDIA eval route)" % int(t_res[i].sum()))
            if not tpre_ok:
                reasons.append("target's pre_L %d != logical flip %d (NVIDIA eval route)"
                               % (int(t_pre[i]), r["logical_flip"]))
            a0_res = torch.nonzero(a_res[i]).flatten().tolist()
            ham = int((a_dec[i] != tY[i].to(torch.uint8)).sum())
            ex = {"id": r["id"], "kind": r["kind"], "basis": b, "n_faults": r["n_faults"], "members": r["members"],
                  "nvidia_columns": r["_cols"], "representative_columns": r["_rep"],
                  "nvidia_column_p": [float(pvec[g_]) for g_ in r["_cols"]], "a9": r["_a9"],
                  "syndrome": r["syndrome"], "logical_flip": int(r["logical_flip"]),
                  "input_equal_all_channels": eq_all, "module_input_equal": mod_x_equal[i], "obs_equal": ob_ok,
                  "target_residual_zero_nvidia": tres0, "target_preL_equal_nvidia": tpre_ok,
                  "a0_fp32_preL": int(a_pre[i]), "a0_fp32_residual": a0_res, "a0_vs_target_hamming": ham,
                  "pass": not reasons, "reasons": reasons,
                  "input_on": tX[i, :2].nonzero().tolist(), "target_on": tY[i].nonzero().tolist(),
                  "_X": tX[i].numpy().astype(np.float32), "_Y": tY[i].numpy().astype(np.uint8),
                  "_dec": a_dec[i].numpy().astype(np.uint8), "_res": a_res[i].numpy().astype(np.uint8)}
            if r["kind"] == "certified":
                ex["stored_residual"] = r["stored_residual"]
                ex["stored_pre_L"] = int(r["stored_pre_L"])
                ex["a0_fp32_matches_stored"] = (a0_res == sorted(r["stored_residual"])
                                                and int(a_pre[i]) == int(r["stored_pre_L"]))
                ex["certified_at"] = r["certified_at"]
            examples.append(ex)
            if reasons:
                failures.append({"id": r["id"], "kind": r["kind"], "basis": b, "reason": "; ".join(reasons)})
        # B-10 subset targets for held-out certified cases
        okc = {r["id"]: r for r in ok if r["kind"] == "certified"}
        sub = [(cid, h) for cid, h in heldout.items() if cid in okc and h["shared_member_positions"]]
        if sub:
            _sx, sY, _o1, _o2 = run_gen(sim, frames_of([[okc[cid]["_cols"][p] for p in h["shared_member_positions"]]
                                                        for cid, h in sub]))
            for k, (cid, h) in enumerate(sub):
                sub_rows.append({"id": cid, "basis": b, "shared": h["max_shared_with_train"],
                                 "_Y": sY[k].numpy().astype(np.uint8)})
        log("basis %s: %d converted, %d pass; module-input equal %d" % (
            b, len(ok), sum(e["pass"] for e in examples if e["basis"] == b), sum(mod_x_equal)))

    out["checks"]["A9"] = a9
    for kind, fname in (("certified", "nvidia_targets_certified_d9_v2.npz"),
                        ("A5_control", "nvidia_targets_a5v2_controls_d9.npz")):
        ex = [e for e in examples if e["kind"] == kind and e["pass"]]
        np.savez_compressed(os.path.join(OUTDIR, fname), case_id=np.array([e["id"] for e in ex]),
                            basis=np.array([e["basis"] for e in ex]),
                            trainX=np.stack([e["_X"] for e in ex]) if ex else np.zeros((0, 4, R, D, D), np.float32),
                            trainY=np.stack([e["_Y"] for e in ex]) if ex else np.zeros((0, 4, R, D, D), np.uint8))
        out["checks"]["written_" + kind] = {"file": fname, "n": len(ex)}
    np.savez_compressed(os.path.join(WORKDIR, "phase_c_inputs.npz"),
                        id=np.array([e["id"] for e in examples]), basis=np.array([e["basis"] for e in examples]),
                        trainY=np.stack([e["_Y"] for e in examples]), a0_dec=np.stack([e["_dec"] for e in examples]),
                        a0_res=np.stack([e["_res"] for e in examples]),
                        a0_pre=np.array([e["a0_fp32_preL"] for e in examples], dtype=np.uint8),
                        sub_id=np.array([s["id"] for s in sub_rows]),
                        sub_Y=np.stack([s["_Y"] for s in sub_rows]) if sub_rows else np.zeros((0, 4, R, D, D), np.uint8))
    for e in examples:
        for k in ("_X", "_Y", "_dec", "_res"):
            e.pop(k)
    summ = {}
    for kind in ("certified", "A5_control"):
        ek = [e for e in examples if e["kind"] == kind]
        hams = sorted(e["a0_vs_target_hamming"] for e in ek)
        summ[kind] = {"converted": len(ek), "pass": sum(e["pass"] for e in ek),
                      "input_equal_all_channels": sum(e["input_equal_all_channels"] for e in ek),
                      "module_input_equal": sum(e["module_input_equal"] for e in ek),
                      "obs_equal": sum(e["obs_equal"] for e in ek),
                      "target_residual_zero_nvidia": sum(e["target_residual_zero_nvidia"] for e in ek),
                      "target_preL_equal_nvidia": sum(e["target_preL_equal_nvidia"] for e in ek),
                      "a0_vs_target_hamming": {"min": hams[0] if hams else None,
                                               "median": hams[len(hams) // 2] if hams else None,
                                               "max": hams[-1] if hams else None},
                      "members_on_p0_columns": sum(p == 0.0 for e in ek for p in e["nvidia_column_p"])}
        if kind == "certified":
            summ[kind]["a0_fp32_matches_stored_preL_and_residual"] = sum(e["a0_fp32_matches_stored"] for e in ek)
    out["checks"]["summary"] = summ
    with open(os.path.join(OUTDIR, "nvidia_targets_d9_v2.json"), "w", encoding="utf-8") as fh:
        json.dump({"checks": out["checks"], "examples": examples}, fh)
    with open(os.path.join(OUTDIR, "conversion_failures_d9_v2.json"), "w", encoding="utf-8") as fh:
        json.dump(failures, fh, indent=1)
    with open(os.path.join(OUTDIR, "phase_b2_checks.json"), "w", encoding="utf-8") as fh:
        json.dump({"checks": out["checks"], "log": LOG}, fh, indent=1, default=str)
    log("summary %s; A9 %s" % (json.dumps(summ), json.dumps(a9)))


if __name__ == "__main__":
    main()
