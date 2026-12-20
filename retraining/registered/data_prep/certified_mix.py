# -*- coding: utf-8 -*-
"""
certified_mix.py -- batch-mixing wrapper for NVIDIA's training loop (PLAN_REENTRENAMIENTO_BORRADOR.md, arms with
fixed examples).  CODE ONLY: nothing here has been run inside a training job.

It wraps the surface-code train generator (``data.generator_torch.QCDataGeneratorTorch``) and, in every batch,
replaces k = round(f * B) rows by fixed (trainX, trainY) examples of the SAME basis as that batch.  NVIDIA's
generator picks the basis by step parity (``sim_X if step % 2 == 0 else sim_Z``, generator_torch.py L292-293 at
commit 2747f529); the wrapper uses the same rule by default.

Determinism: the rows and the examples of a step depend only on (seed, step, batch size, basis, pool size); there is
no shared random state, so the result is the same with or without NVIDIA's prefetch thread and across restarts.
Selection for one step: rng = random.Random("certified-mix/<seed>/<step>/<basis>/<B>/<n>") (string seeds are hashed
with SHA-512 by CPython, stable across runs and versions); positions = sorted(rng.sample(range(B), k)); examples =
rng.sample(range(n), k) when k <= n, else concatenated rng permutations of range(n) cut to k.

Works with torch tensors (training) and with plain Python lists (the pure tests in test_certified_mix.py); torch
is imported only when a tensor is seen.

Hook (not applied here), in code/training/train.py after the surface generator is built (L1183-1188):
    if os.environ.get("PREDECODER_CERTIFIED_PATH"):
        from certified_mix import CertifiedMixGenerator, load_fixed_pool
        pool = load_fixed_pool(os.environ["PREDECODER_CERTIFIED_PATH"], split="train")
        train_generator = CertifiedMixGenerator(train_generator, pool,
                                                frac=float(os.environ["PREDECODER_CERTIFIED_FRAC"]),
                                                seed=int(os.environ.get("PREDECODER_CERTIFIED_SEED", "0")))
The validation generator is NOT wrapped.
"""
from __future__ import annotations

import random


def default_basis_of_step(step):
    """NVIDIA's rule: even step -> X circuit, odd step -> Z circuit."""
    return "X" if int(step) % 2 == 0 else "Z"


def _is_torch(obj):
    return type(obj).__module__.split(".")[0] == "torch"


def select(seed, step, batch_size, basis, n_pool, frac):
    """(positions, example_indices) for one step.  Pure function."""
    B = int(batch_size)
    n = int(n_pool)
    if not (0.0 <= float(frac) <= 1.0):
        raise ValueError("frac must be in [0, 1], got %r" % (frac,))
    k = int(round(float(frac) * B))
    if n == 0 or k == 0:
        return [], []
    k = min(k, B)
    rng = random.Random("certified-mix/%d/%d/%s/%d/%d" % (int(seed), int(step), basis, B, n))
    positions = sorted(rng.sample(range(B), k))
    if k <= n:
        idx = rng.sample(range(n), k)
    else:
        idx = []
        while len(idx) < k:
            perm = list(range(n))
            rng.shuffle(perm)
            idx.extend(perm)
        idx = idx[:k]
    return positions, idx


class CertifiedMixGenerator(object):
    """pool: {"X": (X_rows, Y_rows), "Z": (X_rows, Y_rows)}; rows indexable by int (tensor or list).
    Each row has the generator's per-sample layout ((4, R, D, D) for trainX and trainY)."""

    def __init__(self, inner, pool, frac, seed, basis_of_step=default_basis_of_step):
        self.inner = inner
        self.frac = float(frac)
        if not (0.0 <= self.frac <= 1.0):
            raise ValueError("frac must be in [0, 1], got %r" % (frac,))
        self.seed = int(seed)
        self.basis_of_step = basis_of_step
        self.pool = {}
        for b, xy in dict(pool).items():
            if b not in ("X", "Z"):
                raise ValueError("pool keys must be 'X' and/or 'Z', got %r" % (b,))
            Xr, Yr = xy
            if len(Xr) != len(Yr):
                raise ValueError("basis %s: %d inputs but %d targets" % (b, len(Xr), len(Yr)))
            self.pool[b] = (Xr, Yr)
        self.last_selection = None
        self.use_count = {b: [0] * len(self.pool[b][0]) for b in self.pool}

    def __getattr__(self, name):
        # only called for attributes not found on the wrapper: forward (prefetch/compile probes, sim_X, ...)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def selection(self, step, batch_size):
        basis = self.basis_of_step(step)
        n = len(self.pool[basis][0]) if basis in self.pool else 0
        pos, idx = select(self.seed, step, batch_size, basis, n, self.frac)
        return basis, pos, idx

    def generate_batch(self, step, batch_size, *args, **kwargs):
        out = self.inner.generate_batch(step, batch_size, *args, **kwargs)
        if not isinstance(out, tuple) or len(out) < 2:
            raise TypeError("inner generator must return (trainX, trainY, ...)")
        trainX, trainY = out[0], out[1]
        B = len(trainX)
        if B != int(batch_size) or len(trainY) != B:
            raise ValueError("inner batch has %d/%d rows, expected %d" % (len(trainX), len(trainY), batch_size))
        basis, pos, idx = self.selection(step, B)
        if pos:
            Xp, Yp = self.pool[basis]
            if _is_torch(trainX):
                import torch
                p_t = torch.as_tensor(pos, dtype=torch.long, device=trainX.device)
                i_t = torch.as_tensor(idx, dtype=torch.long)
                srcX = (Xp if _is_torch(Xp) else torch.as_tensor(Xp)).index_select(0, i_t.to(
                    Xp.device if _is_torch(Xp) else "cpu"))
                srcY = (Yp if _is_torch(Yp) else torch.as_tensor(Yp)).index_select(0, i_t.to(
                    Yp.device if _is_torch(Yp) else "cpu"))
                if tuple(srcX.shape[1:]) != tuple(trainX.shape[1:]) or tuple(srcY.shape[1:]) != tuple(trainY.shape[1:]):
                    raise ValueError("fixed rows have shape %r/%r, batch rows %r/%r" % (
                        tuple(srcX.shape[1:]), tuple(srcY.shape[1:]), tuple(trainX.shape[1:]), tuple(trainY.shape[1:])))
                trainX = trainX.clone()
                trainY = trainY.clone()
                trainX.index_copy_(0, p_t, srcX.to(device=trainX.device, dtype=trainX.dtype))
                trainY.index_copy_(0, p_t, srcY.to(device=trainY.device, dtype=trainY.dtype))
            else:
                trainX = list(trainX)
                trainY = list(trainY)
                for p, i in zip(pos, idx):
                    trainX[p] = Xp[i]
                    trainY[p] = Yp[i]
            for i in idx:
                self.use_count[basis][i] += 1
        self.last_selection = {"step": int(step), "basis": basis, "positions": list(pos), "examples": list(idx)}
        return (trainX, trainY) + tuple(out[2:])


def load_fixed_pool(npz_path, split="train", split_json=None, case_ids=None):
    """Read the converted examples (data_prep output) into {"X": (X, Y), "Z": (X, Y)} torch tensors.
    Only the cases of the given split (from split_d9.json) or of the explicit case_ids list are kept."""
    import json
    import numpy as np
    import torch
    z = np.load(npz_path, allow_pickle=False)
    ids = [str(s) for s in z["case_id"]]
    basis = [str(s) for s in z["basis"]]
    keep = set(case_ids) if case_ids is not None else None
    if keep is None and split_json is not None:
        with open(split_json, encoding="utf-8") as fh:
            sp = json.load(fh)
        keep = {c for c, p in sp["cases"].items() if p == split}
    pool = {}
    for b in ("X", "Z"):
        rows = [i for i, (c, bb) in enumerate(zip(ids, basis)) if bb == b and (keep is None or c in keep)]
        if rows:
            X = torch.from_numpy(np.asarray(z["trainX"][rows], dtype=np.float32))
            Y = torch.from_numpy(np.asarray(z["trainY"][rows], dtype=np.float32))
            pool[b] = (X, Y)
    return pool
