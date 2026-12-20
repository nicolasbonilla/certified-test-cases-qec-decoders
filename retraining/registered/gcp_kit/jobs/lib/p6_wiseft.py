# -*- coding: utf-8 -*-
"""
p6_wiseft.py -- WiSE-FT (Wortsman et al. 2022), the third anti-forgetting variant, as fixed in the preregistration
(Section 4.6).  EVALUATION SIDE: no training.

For one seed s in {1101, 1102, 1103}:  theta(alpha) = (1 - alpha) * theta0 + alpha * theta_A3,s, alpha in
{0.25, 0.5, 0.75, 1}, where theta0 = the released weights (fp16 file, read as fp32) and theta_A3,s = the EMA weights of
the A3 run of seed s (final/ema_fp32.pt).  alpha is chosen per seed by the NVIDIA random-noise validation BCE at
p = 0.003 on the identical validation stream of the training runs (P4v: config noise, base seed s, ranks 0 and 1,
NVIDIA's 65,536 samples = 16 batches of 2,048 per rank at steps 10000-10015, BCE with logits averaged over batches and
then over the two ranks, model in eval mode under the same fp16 autocast as NVIDIA's validation step): the smallest BCE;
a tie goes to the larger alpha.  The chosen model is exported rounded to fp16 (eval_fp16.export_fp16_safetensors) and
evaluated like every other model, in the variants' table only (seeds 1101-1103, never in the abstract or in R1-R5).

Usage (GPU; inside a VM, from the patched repository; env PREDECODER_BASE_SEED=s and the P6_* wiring variables of the
A3 runs: P6_NOISE=mix, P6_VAL_NOISE=config, P6_FIXED_NPZ, P6_FIXED_FRAC, P6_DATA_PREP):
    python p6_wiseft.py --repo REPO --a0 RELEASED.safetensors --model ema_fp32.pt --out DIR
Output: DIR/wiseft.json and DIR/wiseft_alpha<a>_fp16.safetensors (the chosen alpha).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ALPHAS = (0.25, 0.5, 0.75, 1.0)
VAL_SAMPLES, BATCH, WORLD = 65536, 2048, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--a0", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [os.path.join(a.repo, "code"), here, os.environ.get("P6_DATA_PREP", "")]
    os.chdir(a.repo)
    import torch
    from safetensors.torch import load_file
    from model.factory import ModelFactory
    from training.precision import autocast_for_precision, input_to_channels_last_3d, module_to_channels_last_3d
    import eval_fp16
    import p6_stream_ref

    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda", 0)
    theta0 = {k: v.float() for k, v in load_file(a.a0).items()}
    theta1 = torch.load(a.model, map_location="cpu", weights_only=True)
    if set(theta0) != set(theta1):
        raise SystemExit("keys of the released and fine-tuned weights differ")
    gens, cfg = [], None
    for r in range(WORLD):
        cfg, _tg, vg, seed = p6_stream_ref.build_rank_generators(a.repo, r, WORLD, dev)
        gens.append(vg)
    model = ModelFactory.create_model(cfg).to(dev)
    model = module_to_channels_last_3d(model, bool(cfg.enable_fp16))
    model.eval()
    lossf = torch.nn.BCEWithLogitsLoss()
    nb = (VAL_SAMPLES // WORLD + BATCH - 1) // BATCH
    rec = {"seed": int(os.environ["PREDECODER_BASE_SEED"]), "alphas": {}, "batches_per_rank": nb,
           "a0_sha256": hashlib.sha256(open(a.a0, "rb").read()).hexdigest(),
           "model_sha256": hashlib.sha256(open(a.model, "rb").read()).hexdigest()}
    for alpha in ALPHAS:
        sd = {k: (1.0 - alpha) * theta0[k] + alpha * theta1[k].float() for k in theta0}
        model.load_state_dict(sd)
        per_rank = []
        with torch.no_grad():
            for vg in gens:
                tot = 0.0
                for b in range(nb):
                    x, y = vg.generate_batch(step=10000 + b, batch_size=BATCH)[:2]
                    x = input_to_channels_last_3d(x, bool(cfg.enable_fp16))
                    with autocast_for_precision(dev, bool(cfg.enable_fp16), False):
                        tot += float(lossf(model(x), y.float()).item())
                per_rank.append(tot / nb)
        rec["alphas"][str(alpha)] = {"validation_bce": sum(per_rank) / WORLD, "per_rank": per_rank}
    best = min(ALPHAS, key=lambda al: (rec["alphas"][str(al)]["validation_bce"], -al))
    rec["chosen_alpha"] = best
    sd = {k: (1.0 - best) * theta0[k] + best * theta1[k].float() for k in theta0}
    path = os.path.join(a.out, "wiseft_alpha%s_fp16.safetensors" % best)
    rec["chosen_fp16_sha256"] = eval_fp16.export_fp16_safetensors(sd, path, metadata={"p6": "WiSE-FT alpha %s" % best})
    json.dump(rec, open(os.path.join(a.out, "wiseft.json"), "w"), indent=1, sort_keys=True)
    print("WISEFT seed %s chosen alpha %s" % (rec["seed"], best))
    return 0


if __name__ == "__main__":
    sys.exit(main())
