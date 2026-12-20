# -*- coding: utf-8 -*-
"""
p6_stream_ref.py -- reference data streams for the shared-GPU check (patch P7; job ws2shared_smoke).

Builds, OUTSIDE any distributed run, the training generator of logical rank r exactly as the patched train.py builds
it for a world-size-2 run (config_public through NVIDIA's validator; the same noise model, placeholder and HE settings
as train.py L896-1195 at 2747f529; the same P4h/P5h wiring through p6_resume.wire_generators with rank r of 2), calls
generate_batch(step, 2048) directly for steps 0..K-1 and hashes each batch like p6_resume.batch_hash.  Those are the
batches a true two-GPU run draws on ranks 0 and 1; the shared-GPU run's own hashes (P6_HASH_BATCHES) must equal them.

Usage (inside the VM, from the patched repo, env as for the run: PREDECODER_BASE_SEED, P6_NOISE, P6_VAL_NOISE,
P6_FIXED_NPZ, P6_FIXED_FRAC, P6_DATA_PREP):
    python p6_stream_ref.py --repo REPO --steps K --out stream_ref.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace


def build_rank_generators(repo, r, world, device):
    """(cfg, wired training generator, wired validation generator, base_seed) of logical rank r, built as the patched
    train.py builds them (shared with p6_wiseft.py)."""
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    from workflows.config_validator import apply_public_defaults_and_model, validate_public_config
    from qec.noise_model import NoiseModel, get_training_upscaled_noise_model
    from data.generator_torch import QCDataGeneratorTorch
    import p6_resume

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(repo, "conf"), version_base="1.3"):
        cfg = compose(config_name="config_public", overrides=["workflow.task=train"])
    cfg = apply_public_defaults_and_model(cfg, validate_public_config(cfg))
    base_seed = int(os.environ["PREDECODER_BASE_SEED"])        # patch P1
    code_name = str(getattr(cfg, "code", "surface")).lower()
    nm_dict = OmegaConf.to_container(cfg.data.noise_model, resolve=True)
    user_nm = NoiseModel.from_config_dict(dict(nm_dict))
    skip = bool(getattr(cfg.data, "skip_noise_upscaling", False)) or str(
        os.environ.get("PREDECODER_SKIP_NOISE_UPSCALING", "")).strip().lower() in ("1", "true", "yes", "on")
    nm, _info = get_training_upscaled_noise_model(user_nm, code_type=code_name, skip_upscale=skip)
    pe = float(1.25 * nm.get_max_probability())
    dd = cfg.data
    cdt = getattr(dd, "compute_dtype", None)
    cdt = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}.get(str(cdt)) if cdt else None
    common = dict(distance=cfg.distance, n_rounds=cfg.n_rounds, p_error=pe, p_min=pe, p_max=pe,
                  measure_basis=cfg.meas_basis, rank=r, global_rank=r,
                  timelike_he=getattr(dd, "timelike_he", False), num_he_cycles=getattr(dd, "num_he_cycles", 1),
                  use_weight2=bool(getattr(dd, "use_weight2", getattr(dd, "use_weight2_timelike", False))),
                  max_passes_w1=getattr(dd, "max_passes_w1", 32), max_passes_w2=getattr(dd, "max_passes_w2", 32),
                  decompose_y=False, precomputed_frames_dir=getattr(dd, "precomputed_frames_dir", None),
                  code_rotation=getattr(dd, "code_rotation", "XV"), noise_model=nm,
                  use_compile=bool(getattr(dd, "use_compile", False)),
                  compile_chunk_size=int(getattr(dd, "compile_chunk_size", 2)), compute_dtype=cdt,
                  use_coset_search=bool(getattr(dd, "use_coset_search", False)),
                  coset_max_generators=int(getattr(dd, "coset_max_generators", 20)),
                  use_dense_overlap=bool(getattr(dd, "use_dense_overlap", False)),
                  use_parallel_spacelike=bool(getattr(dd, "use_parallel_spacelike", False)),
                  device=device)
    tg = QCDataGeneratorTorch(mode="train", verbose=False, base_seed=base_seed, **common)
    vg = QCDataGeneratorTorch(mode="test", verbose=False, base_seed=base_seed, seed_offset=100_000_000, **common)
    fake = SimpleNamespace(rank=r, local_rank=r, world_size=world, device=device)
    tg, vg = p6_resume.wire_generators(tg, vg, cfg=cfg, dist=fake, base_seed=base_seed, gen_common=common,
                                       nm_dict=nm_dict, user_noise_model=user_nm, code_name=code_name)
    return cfg, tg, vg, base_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [os.path.join(a.repo, "code"), here, os.environ.get("P6_DATA_PREP", "")]
    os.chdir(a.repo)
    import torch
    import p6_resume
    device = torch.device("cuda", 0)
    out = {"steps": a.steps, "world": a.world, "ranks": {}}
    for r in range(a.world):
        cfg, tg, vg, base_seed = build_rank_generators(a.repo, r, a.world, device)
        out["base_seed"] = base_seed
        bs = int(cfg.batch_schedule.initial)
        hs = {}
        for s in range(a.steps):
            x, y = tg.generate_batch(step=s, batch_size=bs)[:2]
            hs[str(s)] = p6_resume.batch_hash(x, y)
        out["ranks"][str(r)] = {"per_gpu_batch": bs, "hashes": hs}
        del tg, vg
        torch.cuda.empty_cache()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("P6_STREAM_REF written: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
