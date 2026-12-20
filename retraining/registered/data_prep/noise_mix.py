# -*- coding: utf-8 -*-
"""
noise_mix.py -- arm A2's noise mixing (review 68, A-7).  CODE ONLY (not run in training).

MixedNoiseGenerator holds one NVIDIA QCDataGeneratorTorch per p in P_MIX (same base seed, patched to seed every step,
see nvidia_patches.py).  The p of global step s is
    P[ int(sha256("pmix/<seed>/<s // 2>").hexdigest(), 16) % len(P) ]
so it is constant over each X/Z pair of steps (one optimiser update with accumulate_steps = 2), depends only on
(seed, s), and is identical in A2, A3 and A5 for the same seed.

Noise of each p: NVIDIA's own upscaling rule applied with target p instead of 6e-3:
    NoiseModel.from_config_dict({k: v * (p / max_group) for k, v in config_noise.items()})
(qec/noise_model.py get_training_upscaled_noise_model, L780-785 at 2747f529).  For p = 0.006 this is, bit for bit,
the model A1 trains with (A1 keeps NVIDIA's upscaling ON; checked on Kaggle, phase B2: the per-column p vectors are
equal).  Arms A1/A4 therefore train at 0.006, not at the config's 0.003.
"""
from __future__ import annotations

import hashlib

P_MIX = (0.001, 0.0015, 0.002, 0.003, 0.006)


def p_for_step(seed, step, P=P_MIX):
    h = int(hashlib.sha256(("pmix/%d/%d" % (int(seed), int(step) // 2)).encode()).hexdigest(), 16)
    return P[h % len(P)]


def mix_noise_dicts(config_noise, max_group, P=P_MIX):
    """{p: 25-parameter dict} following NVIDIA's upscaling arithmetic (v * (p / max_group))."""
    return {p: {k: float(v) * (p / float(max_group)) for k, v in config_noise.items()} for p in P}


class MixedNoiseGenerator(object):
    def __init__(self, gens_by_p, seed, P=P_MIX):
        if set(gens_by_p) != set(P):
            raise ValueError("need one generator per p in %r" % (P,))
        self.gens = dict(gens_by_p)
        self.seed = int(seed)
        self.P = tuple(P)
        self.p_count = {p: 0 for p in self.P}
        self.last_p = None

    def __getattr__(self, name):
        gens = self.__dict__.get("gens")
        if not gens:
            raise AttributeError(name)
        return getattr(gens[self.P[-1]], name)

    def generate_batch(self, step, batch_size, *args, **kwargs):
        p = p_for_step(self.seed, step, self.P)
        self.last_p = p
        self.p_count[p] += 1
        return self.gens[p].generate_batch(step, batch_size, *args, **kwargs)

    generate_direct_batch = generate_batch


def build_mixed_generator(config_noise, seed, make_generator, P=P_MIX):
    """make_generator(noise_model) -> QCDataGeneratorTorch (same kwargs and base_seed for every p).  Kaggle only."""
    from qec.noise_model import NoiseModel, get_grouped_totals
    user = NoiseModel.from_config_dict(dict(config_noise))
    mg = float(get_grouped_totals(user)["max_group"])
    gens = {p: make_generator(NoiseModel.from_config_dict(d)) for p, d in mix_noise_dicts(config_noise, mg, P).items()}
    return MixedNoiseGenerator(gens, seed, P)
