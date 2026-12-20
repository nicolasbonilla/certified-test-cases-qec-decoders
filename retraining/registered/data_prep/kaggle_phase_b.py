# -*- coding: utf-8 -*-
"""
kaggle_phase_b.py -- PHASE B of the training-data preparation (Kaggle only; NVIDIA's code only, none of ours).

Input: phase A's JSON (NVIDIA fault keys of every member of every certified case and A5 control).
For each example:
  1. NVIDIA's train generator is built exactly as train.py builds it for the public surface config (hydra compose
     of conf/config_public.yaml -> validate_public_config -> apply_public_defaults_and_model; noise model from the
     config, upscaling skipped as in the planned runs; QCDataGeneratorTorch(measure_basis='both'), on CPU);
  2. each fault key is looked up in NVIDIA's own fault enumeration (generate_all_errors_local +
     replicate_metadata_across_rounds on the CX structure of NVIDIA's MemoryCircuit) -> column g of H;
  3. frames = XOR of the columns; the rest of MemoryCircuitTorch.generate_batch runs UNCHANGED (only its
     dem_sampling call is replaced by a function returning these frames): measurements, timelike map, NVIDIA's
     homological-equivalence canonicalisation, _format_for_model -> (trainX, trainY);
  4. CHECK: trainX must equal, bit for bit on all 4 channels, NVIDIA's canonical Stim-detector -> input transform
     (data/predecoder_transform.dets_to_predecoder_inputs) of the STORED syndrome; the logical flip read from the
     generator's final data frame must equal the stored one.  The same check is made per member.
Members without a key (no explained fault) fall back to the lowest NVIDIA column with p > 0 whose input
syndrome and logical flip equal the mechanism's.

Usage: python kaggle_phase_b.py NVIDIA_CODE_DIR NVIDIA_REPO PHASE_A_JSON OUT_DIR
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

CODE, REPO, PHASEA, OUTDIR = sys.argv[1:5]
sys.path.insert(0, CODE)
os.chdir(REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
LOG = []
D = R = 9
NDET_STIM = 2 * R * ((D * D - 1) // 2)


def log(msg):
    line = "[B %7.1fs] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    LOG.append(line)


def merged_config():
    from omegaconf import OmegaConf
    from workflows.config_validator import apply_public_defaults_and_model, validate_public_config
    src = None
    try:
        from hydra import compose, initialize_config_dir
        with initialize_config_dir(config_dir=os.path.join(REPO, "conf"), version_base="1.3"):
            cfg = compose(config_name="config_public")
        src = "hydra compose(config_public)"
    except Exception:  # noqa: BLE001
        cfg = OmegaConf.load(os.path.join(REPO, "conf", "config_public.yaml"))
        src = "OmegaConf.load(config_public.yaml) after hydra failed: " + traceback.format_exc()[-300:]
    spec = validate_public_config(cfg)
    merged = apply_public_defaults_and_model(cfg, spec)
    return merged, src, OmegaConf


def main():
    out = {"checks": {}, "examples": [], "failures": []}
    A = json.load(open(PHASEA, encoding="utf-8"))
    from data.generator_torch import QCDataGeneratorTorch
    from data.predecoder_transform import dets_to_predecoder_inputs
    from qec.noise_model import NoiseModel, get_training_upscaled_noise_model
    from qec.precompute_dem import (extract_cnot_structure_from_stim_text, generate_all_errors_local,
                                    replicate_metadata_across_rounds)
    from qec.surface_code.memory_circuit import MemoryCircuit
    import qec.surface_code.memory_circuit_torch as mct

    merged, cfg_src, OmegaConf = merged_config()
    dd = merged.data
    he = dict(timelike_he=bool(dd.timelike_he), num_he_cycles=int(dd.num_he_cycles),
              use_weight2=bool(getattr(dd, "use_weight2", dd.use_weight2_timelike)),
              max_passes_w1=int(dd.max_passes_w1), max_passes_w2=int(dd.max_passes_w2))
    rotation = str(dd.code_rotation).upper()
    nm_user = NoiseModel.from_config_dict(dict(OmegaConf.to_container(dd.noise_model, resolve=True)))
    nm, up_info = get_training_upscaled_noise_model(nm_user, code_type=str(getattr(merged, "code", "surface")),
                                                    skip_upscale=True)
    pe = float(1.25 * nm.get_max_probability())
    out["checks"]["config"] = {"source": cfg_src, "distance": int(merged.distance), "n_rounds": int(merged.n_rounds),
                               "meas_basis": str(merged.meas_basis), "code_rotation": rotation, "he": he,
                               "noise_model": OmegaConf.to_container(dd.noise_model, resolve=True),
                               "upscale": str(up_info.get("message", up_info)), "p_error_placeholder": pe}
    log("config: %s" % json.dumps(out["checks"]["config"], default=str)[:1500])
    if int(merged.distance) != D or int(merged.n_rounds) != R or rotation != "XV":
        raise AssertionError("merged training config is not d = R = 9, XV")

    gen = QCDataGeneratorTorch(distance=D, n_rounds=R, p_error=pe, p_min=pe, p_max=pe,
                               measure_basis=str(merged.meas_basis), rank=0, global_rank=0, mode="train",
                               verbose=True, decompose_y=False, precomputed_frames_dir=None, code_rotation=rotation,
                               noise_model=nm, use_compile=False, compile_chunk_size=2, compute_dtype=None,
                               use_coset_search=False, coset_max_generators=20, use_dense_overlap=False,
                               use_parallel_spacelike=False, device=torch.device("cpu"), base_seed=0, **he)
    log("generator built")

    FR = {}

    def fake_dem_sampling(H, p, batch_size, device_id=None, seed=None):
        fr = FR["frames"]
        if tuple(fr.shape) != (int(batch_size), int(H.shape[0])):
            raise AssertionError("frames shape %r vs (%d, %d)" % (tuple(fr.shape), batch_size, H.shape[0]))
        return fr

    mct.dem_sampling = fake_dem_sampling

    def run_gen(sim, frames):
        X, Y, Ox, Oz = [], [], [], []
        for s in range(0, frames.shape[0], 64):
            fr = frames[s:s + 64].contiguous()
            FR["frames"] = fr
            tX, tY, _mo, x_cum, z_cum = sim.generate_batch(batch_size=fr.shape[0], return_aux=True)
            X.append(tX.float())
            Y.append(tY.float())
            Ox.append(x_cum[:, -1, :].to(torch.uint8))
            Oz.append(z_cum[:, -1, :].to(torch.uint8))
        return torch.cat(X), torch.cat(Y), torch.cat(Ox), torch.cat(Oz)

    def eval_input(dets_lists, basis):
        dets = torch.zeros((len(dets_lists), NDET_STIM), dtype=torch.uint8)
        for i, dl in enumerate(dets_lists):
            if dl:
                dets[i, torch.as_tensor(dl, dtype=torch.long)] = 1
        tX, _xs, _zs = dets_to_predecoder_inputs(dets, distance=D, n_rounds=R, basis=basis, code_rotation=rotation)
        return tX.float()

    def logical(basis, xlast, zlast):
        if basis == "X":
            return (zlast[:, :D].sum(1) % 2).to(torch.uint8)          # X_L = row 0
        return (xlast[:, ::D].sum(1) % 2).to(torch.uint8)             # Z_L = column 0

    struct = A["structure"]
    allrec = A["records"] + A["controls"]
    examples, failures = [], []
    he_ind = {}
    for b in ("X", "Z"):
        sim = gen.sim_X if b == "X" else gen.sim_Z
        out["checks"]["qubit_numbering_equal_ours_%s" % b] = (
            sim.data_qubits.tolist() == struct["data_ids"] and sim.xcheck_qubits.tolist() == struct["x_ids"]
            and sim.zcheck_qubits.tolist() == struct["z_ids"] and sim.data_qubits.tolist() == list(range(D * D)))
        mc = MemoryCircuit(distance=D, idle_error=pe, sqgate_error=pe, tqgate_error=pe, spam_error=2.0 / 3.0 * pe,
                           n_rounds=R, basis=b, code_rotation=rotation, noise_model=nm)
        mc.set_error_rates()
        cnot, cxt = extract_cnot_structure_from_stim_text(mc.circuit)
        nv_layers = [[int(v) for pr in cnot[li].tolist() if pr[0] >= 0 for v in pr] for li in range(cnot.shape[0])]
        out["checks"]["cx_layers_equal_ours_%s" % b] = nv_layers == struct["cnot_layers"]
        _e, ml = generate_all_errors_local(t_total=int(len(cxt) + 2), nq=int(sim.nq), controls_by_layer=cnot,
                                           cx_times=cxt)
        mg = replicate_metadata_across_rounds(metadata_local=ml, n_rounds=R)
        H = sim.H
        pvec = sim.p.cpu().numpy()
        if len(mg) != H.shape[1] or len(mg) != pvec.shape[0]:
            raise AssertionError("metadata %d, H %r, p %r" % (len(mg), tuple(H.shape), pvec.shape))
        col = {(int(r), int(tt), int(q), str(et), int(q2)): int(g) for (g, r, tt, q, et, q2) in mg if g > 0}
        log("basis %s: H %r, columns with p>0: %d, CX layers equal ours: %s"
            % (b, tuple(H.shape), int((pvec > 0).sum()), out["checks"]["cx_layers_equal_ours_%s" % b]))

        recs = [r for r in allrec if r["basis"] == b]
        # member columns
        need_search = []
        for r in recs:
            r["_cols"] = []
            for m in r["member_info"]:
                g = None
                if m.get("nv_key") is not None:
                    g = col.get(tuple(m["nv_key"]))
                    m["nv_col_from"] = "key" if g is not None else "key_not_found"
                else:
                    m["nv_col_from"] = "unexplained"
                if g is None:
                    need_search.append(m)
                m["nv_col"] = g
                r["_cols"].append(g)

        def frames_of(cols_list):
            fr = torch.zeros((len(cols_list), H.shape[0]), dtype=torch.uint8)
            for i, cols in enumerate(cols_list):
                for g in cols:
                    fr[i] ^= H[:, g]
            return fr

        if need_search:
            # signature search: trainX syndrome channels (NVIDIA's encoder) + logical flip of every column
            log("basis %s: %d members need a signature search" % (b, len(need_search)))
            targ = eval_input([m["dets"] for m in need_search], b)[:, :2].reshape(len(need_search), -1)
            tobs = torch.as_tensor([m["obs"] for m in need_search], dtype=torch.uint8)
            found = [None] * len(need_search)
            E = H.shape[1]
            for s in range(1, E, 2048):
                e = min(E, s + 2048)
                fr = H[:, s:e].t().contiguous()
                mo = mct.measure_from_stacked_frames(fr, sim.meas_qubits, sim.meas_bases, nq=sim.nq)
                zero = torch.zeros((fr.shape[0], R, D * D), dtype=torch.uint8)
                tX, _tY = sim._format_for_model(zero, zero, mo, mo)
                sig = tX[:, :2].reshape(fr.shape[0], -1)
                Dd = fr.shape[1] // 2
                idx = (torch.arange(R)[:, None] * sim.nq + sim.data_qubits[None, :]).reshape(-1)
                xl = fr[:, :Dd].index_select(1, idx).reshape(fr.shape[0], R, -1)[:, -1]
                zl = fr[:, Dd:].index_select(1, idx).reshape(fr.shape[0], R, -1)[:, -1]
                ob = logical(b, xl, zl)
                for j in range(len(need_search)):
                    if found[j] is not None:
                        continue
                    hit = ((sig == targ[j]).all(1) & (ob == tobs[j])).nonzero().flatten().tolist()
                    hit = [s + h for h in hit if pvec[s + h] > 0]
                    if hit:
                        found[j] = hit[0]
            for m, g in zip(need_search, found):
                m["nv_col"] = g
                m["nv_col_from"] += "+signature_search" if g is not None else "+signature_search_failed"
            for r in recs:
                r["_cols"] = [m["nv_col"] for m in r["member_info"]]

        ok_recs = [r for r in recs if all(g is not None for g in r["_cols"])]
        for r in recs:
            if r not in ok_recs:
                failures.append({"id": r["id"], "kind": r["kind"], "basis": b,
                                 "reason": "no NVIDIA column for member(s) %r" % [
                                     m["index"] for m in r["member_info"] if m["nv_col"] is None]})
        # per-member check (each member alone through the generator vs NVIDIA's transform of its detectors)
        mems = [m for r in ok_recs for m in r["member_info"]]
        mX, _mY, mOx, mOz = run_gen(sim, frames_of([[m["nv_col"]] for m in mems]))
        eX = eval_input([m["dets"] for m in mems], b)
        mobs = logical(b, mOx, mOz)
        for i, m in enumerate(mems):
            m["nv_member_input_equal"] = bool(torch.equal(mX[i], eX[i]))
            m["nv_member_obs_equal"] = int(mobs[i]) == int(m["obs"])
            m["nv_col_p"] = float(pvec[m["nv_col"]])
        # the examples
        fr = frames_of([r["_cols"] for r in ok_recs])
        tX, tY, Ox, Oz = run_gen(sim, fr)
        eX = eval_input([r["syndrome"] for r in ok_recs], b)
        obs = logical(b, Ox, Oz)
        # HE batch independence on the first 16 examples
        n16 = min(16, len(ok_recs))
        same = 0
        for i in range(n16):
            _x1, y1, _a, _b2 = run_gen(sim, fr[i:i + 1])
            same += int(torch.equal(y1[0], tY[i]))
        he_ind[b] = [same, n16]
        for i, r in enumerate(ok_recs):
            eq_all = bool(torch.equal(tX[i], eX[i]))
            eq_syn = bool(torch.equal(tX[i, :2], eX[i, :2]))
            n_syn_in = int(eX[i, :2].sum().item())
            ob_ok = int(obs[i]) == int(r["logical_flip"])
            ybin = bool(((tY[i] == 0) | (tY[i] == 1)).all())
            reasons = []
            if not eq_syn:
                diff = (tX[i, :2] != eX[i, :2]).nonzero().tolist()
                reasons.append("input syndrome differs from the stored syndrome at %d voxels, e.g. %r"
                               % (len(diff), diff[:4]))
            elif not eq_all:
                reasons.append("presence channels differ")
            if n_syn_in != len(r["syndrome"]):
                reasons.append("%d stored detectors are not represented in NVIDIA's input"
                               % (len(r["syndrome"]) - n_syn_in))
            if not ob_ok:
                reasons.append("logical flip from NVIDIA's frame %d != stored %d" % (int(obs[i]), r["logical_flip"]))
            if not ybin:
                reasons.append("target not binary")
            ex = {"id": r["id"], "kind": r["kind"], "basis": b, "split": r.get("split"),
                  "n_faults": r["n_faults"], "members": r["members"],
                  "nvidia_keys": [m.get("nv_key") for m in r["member_info"]],
                  "nvidia_columns": r["_cols"], "nvidia_column_p": [float(pvec[g]) for g in r["_cols"]],
                  "column_source": [m["nv_col_from"] for m in r["member_info"]],
                  "member_inputs_equal": [m["nv_member_input_equal"] for m in r["member_info"]],
                  "member_obs_equal": [m["nv_member_obs_equal"] for m in r["member_info"]],
                  "syndrome": r["syndrome"], "logical_flip": int(r["logical_flip"]),
                  "input_equal_all_channels": eq_all, "input_syndrome_equal": eq_syn, "obs_equal": ob_ok,
                  "pass": not reasons, "reasons": reasons,
                  "input_on": tX[i, :2].nonzero().tolist(), "target_on": tY[i].nonzero().tolist(),
                  "_X": tX[i].numpy().astype(np.float32), "_Y": tY[i].numpy().astype(np.uint8)}
            examples.append(ex)
            if reasons:
                failures.append({"id": r["id"], "kind": r["kind"], "basis": b, "reason": "; ".join(reasons)})
        log("basis %s: %d examples, %d pass; HE batch independence %d/%d"
            % (b, len(ok_recs), sum(e["pass"] for e in examples if e["basis"] == b), same, n16))

    out["checks"]["he_batch_independence"] = he_ind
    for kind, fname in (("certified", "nvidia_targets_certified_d9.npz"),
                        ("A5_control", "nvidia_targets_a5_controls_d9.npz")):
        ex = [e for e in examples if e["kind"] == kind and e["pass"]]
        np.savez_compressed(os.path.join(OUTDIR, fname),
                            case_id=np.array([e["id"] for e in ex]), basis=np.array([e["basis"] for e in ex]),
                            split=np.array([str(e["split"]) for e in ex]),
                            trainX=np.stack([e["_X"] for e in ex]) if ex else np.zeros((0, 4, R, D, D), np.float32),
                            trainY=np.stack([e["_Y"] for e in ex]) if ex else np.zeros((0, 4, R, D, D), np.uint8))
        out["checks"]["written_" + kind] = {"file": fname, "n": len(ex)}
    for e in examples:
        e.pop("_X")
        e.pop("_Y")
    summ = {}
    for kind in ("certified", "A5_control"):
        ek = [e for e in examples if e["kind"] == kind]
        allm_in = [v for e in ek for v in e["member_inputs_equal"]]
        allm_ob = [v for e in ek for v in e["member_obs_equal"]]
        summ[kind] = {"converted": len(ek), "pass": sum(e["pass"] for e in ek),
                      "input_syndrome_equal": sum(e["input_syndrome_equal"] for e in ek),
                      "input_equal_all_channels": sum(e["input_equal_all_channels"] for e in ek),
                      "obs_equal": sum(e["obs_equal"] for e in ek),
                      "member_inputs_equal": [sum(allm_in), len(allm_in)],
                      "member_obs_equal": [sum(allm_ob), len(allm_ob)],
                      "members_on_p0_columns": sum(p == 0.0 for e in ek for p in e["nvidia_column_p"]),
                      "column_sources": {s: sum(1 for e in ek for c in e["column_source"] if c == s)
                                         for s in sorted({c for e in ek for c in e["column_source"]})},
                      "target_ones_mean": (sum(len(e["target_on"]) for e in ek) / len(ek)) if ek else None,
                      "by_split_pass": {sp: sum(e["pass"] and e["split"] == sp for e in ek)
                                        for sp in ("train", "val", "test")}}
    out["checks"]["summary"] = summ
    out["examples"] = examples
    out["failures"] = failures
    out["log"] = LOG
    with open(os.path.join(OUTDIR, "nvidia_targets_d9.json"), "w", encoding="utf-8") as fh:
        json.dump({k: out[k] for k in ("checks", "examples")}, fh)
    with open(os.path.join(OUTDIR, "conversion_failures_d9.json"), "w", encoding="utf-8") as fh:
        json.dump(failures, fh, indent=1)
    with open(os.path.join(OUTDIR, "phase_b_checks.json"), "w", encoding="utf-8") as fh:
        json.dump({"checks": out["checks"], "log": LOG}, fh, indent=1, default=str)
    log("summary: %s" % json.dumps(summ))
    log("phase B written")


if __name__ == "__main__":
    main()
