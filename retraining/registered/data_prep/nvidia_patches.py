# -*- coding: utf-8 -*-
"""
nvidia_patches.py -- recorded text patches to a WORKING COPY of NVIDIA Ising-Decoding at commit 2747f529 (review 68,
A-2, A-7, A-8).  Each function takes the file text and returns the patched text; apply_all() patches a cloned repo
and returns the unified diffs (to be stored with their SHA-256 in every run record).

What was verified on 2747f529 (raw files, read only):
  * code/training/train.py L881-894: base_seed = random.randint(0, 2**31 - 1) on rank 0, broadcast; nothing else
    seeds Python/numpy/torch in main; L785 sets cudnn.deterministic = False.
  * code/data/generator_torch.py L263-266: seed = base_seed + global_rank * 1_000_000 + seed_offset is used only for
    torch.manual_seed at construction; generate_batch (L296) calls sim.generate_batch(batch_size) WITHOUT a seed, so
    cuStabilizer's BitMatrixSampler (code/qec/dem_sampling.py L244-294) samples from its own unseeded state.
  * MemoryCircuitTorch.generate_batch accepts seed= and dem_sampling passes it to sampler.sample(seed=...), which
    "resets its RNG, so repeated calls with the same seed reproduce exactly" (dem_sampling.py L244-246).
  * train.py passes the global cumulative step to generate_batch (L462-463, L516-520, L634-635); validation passes
    the per-epoch val_step (L344).

Patches:
  P1 train seed (A-2): base_seed = int(os.environ["PREDECODER_BASE_SEED"]) (KeyError if absent), and right after it
     random/numpy/torch/cuda seeded with s = base_seed + 7919 * rank (dropout masks, any host randomness).
  P2 generator seed (A-2): every batch is sampled with seed = (base_seed + 1e6*rank + offset) + step, so the data
     stream of a run is a function of (base seed, rank, step) only, identical across arms for the same seed.
  P3 batch schedule (A-8): per-GPU batch 2048 from step 0 (no 512 epoch).
  (The feasibility patches -- LR via FEAS_LR, fp16 AMP via FEAS_FP16 -- stay as in kaggle/notebook_train_feasibility.)
Not patched: cudnn.deterministic stays False; weights are therefore not bitwise reproducible, only the data stream
and the mixing are (stated in the plan).
"""
from __future__ import annotations

import difflib
import os
import re


def _sub_once(pattern, repl, s, what):
    new, n = re.subn(pattern, repl, s, count=1, flags=re.M)
    if n != 1:
        raise ValueError("patch %s: pattern not found exactly once" % what)
    return new


def patch_train_seed(s):
    s = _sub_once(r"^(\s*)base_seed = random\.randint\(0, 2\*\*31 - 1\)\s*$",
                  r'\1base_seed = int(os.environ["PREDECODER_BASE_SEED"])  # PATCH P1 (review 68 A-2)', s, "P1a")
    m = re.search(r"^(\s*)print\(f\"\S* ?Random base seed for this session: \{base_seed\}\"\)\s*$", s, flags=re.M)
    if not m:
        raise ValueError("patch P1b: print line not found")
    ind = m.group(1)[:-4] if len(m.group(1)) >= 4 else m.group(1)
    lines = ["# PATCH P1 (review 68 A-2): seed host, numpy and torch per rank",
             "_patch_s = int(base_seed) + 7919 * int(dist.rank)",
             "random.seed(_patch_s)", "np.random.seed(_patch_s % (2**32))", "torch.manual_seed(_patch_s)",
             "if torch.cuda.is_available():", "    torch.cuda.manual_seed_all(_patch_s)"]
    add = "\n" + "".join(ind + ln + "\n" for ln in lines)
    return s[:m.end()] + add + s[m.end():]


def patch_generator_seed(s):
    s = _sub_once(r"^(\s*)seed = int\(base_seed\) \+ int\(self\.global_rank\) \* 1_000_000 \+ int\(seed_offset\)\s*$",
                  r"\g<0>\n\1self._patch_seed = seed  # PATCH P2 (review 68 A-2)", s, "P2a")
    return _sub_once(r"^(\s*)trainX, trainY = sim\.generate_batch\(batch_size=int\(batch_size\)\)\s*$",
                     r"\1trainX, trainY = sim.generate_batch(batch_size=int(batch_size), "
                     r"seed=int(self._patch_seed + int(step)))  # PATCH P2", s, "P2b")


def patch_generator_seed_hashed(s):
    """P2 version 2 (review 71, N-9), replaces patch_generator_seed in PATCHES: the per-step seed is
    first 8 bytes of sha256("<base>/<rank>/<offset>/<step>") mod 2**62, so seed 1102 is not seed 1101 shifted by one
    step (the additive form aliased consecutive base seeds) and train / validation / rank streams cannot collide."""
    s = _sub_once(r"^(\s*)seed = int\(base_seed\) \+ int\(self\.global_rank\) \* 1_000_000 \+ int\(seed_offset\)\s*$",
                  r"\g<0>\n\1self._patch_key = '%d/%d/%d' % (int(base_seed), int(self.global_rank), int(seed_offset))"
                  r"  # PATCH P2h (review 71 N-9)", s, "P2h-a")
    return _sub_once(r"^(\s*)trainX, trainY = sim\.generate_batch\(batch_size=int\(batch_size\)\)\s*$",
                     r"\1import hashlib as _p2h  # PATCH P2h\n"
                     r"\1_p2s = int.from_bytes(_p2h.sha256(('%s/%d' % (self._patch_key, int(step))).encode())"
                     r".digest()[:8], 'little') % (2**62)\n"
                     r"\1trainX, trainY = sim.generate_batch(batch_size=int(batch_size), seed=_p2s)  # PATCH P2h", s,
                     "P2h-b")


def patch_batch_schedule(s):
    return _sub_once(r"^(\s*)merged\.batch_schedule\.initial = 512\s*$",
                     r"\1merged.batch_schedule.initial = 2048  # PATCH P3 (review 68 A-8)", s, "P3")


PATCHES = (("code/training/train.py", patch_train_seed),
           ("code/data/generator_torch.py", patch_generator_seed_hashed),   # P2 v1 additive: superseded (N-9)
           ("code/workflows/config_validator.py", patch_batch_schedule))


def apply_all(repo, which=None):
    diffs = []
    for rel, fn in PATCHES:
        if which is not None and rel not in which:
            continue
        path = os.path.join(repo, rel)
        with open(path, encoding="utf-8") as fh:
            old = fh.read()
        new = fn(old)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(new)
        diffs.append("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                  fromfile="a/" + rel, tofile="b/" + rel, n=2)))
    return "\n".join(diffs)
