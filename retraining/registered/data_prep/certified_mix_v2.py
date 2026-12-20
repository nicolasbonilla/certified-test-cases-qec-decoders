# -*- coding: utf-8 -*-
"""
certified_mix_v2.py -- batch-mixing wrapper, version 2 (review 68: A-3, A-4 note, A-8, A-11).  CODE ONLY.
v1 (certified_mix.py) is kept unchanged.

Changes from v1:
  A-3  rank-aware: the examples of one step are drawn ONCE for the whole world (string seed without the rank:
       "certified-mix-v2/<seed>/<step>/<basis>/<n>/<k_world>") and rank r takes the slice [r*k_r : (r+1)*k_r];
       no two ranks duplicate an example while k_world <= n.  Row positions use a per-rank seed.
  A-8  f is a fraction of EXAMPLES over the whole run: with c(s) = number of samples (all ranks) before global step
       s, step s gets k_world(s) = floor(f * (c(s) + B_s * W)) - floor(f * c(s)) fixed rows in total, so the run
       holds exactly floor(f * total) fixed rows whatever the batch schedule (512 -> 2048 or 2048 throughout).
       expected_exposures() gives the number of times each example is shown.
  A-11 use counts under a lock; generate_direct_batch is the mixing generate_batch (never bypassed).
  A-4  axis check: the presence channels (2, 3) of the fixed inputs must equal those of the generated batch of the
       same basis (they differ between rounds, so a permuted (R, D, D) layout is caught, which a shape check is not).
"""
from __future__ import annotations

import math
import random
import threading


def default_basis_of_step(step):
    return "X" if int(step) % 2 == 0 else "Z"


def _is_torch(obj):
    return type(obj).__module__.split(".")[0] == "torch"


class ExposurePlan(object):
    """k_world(s) for every global step s, given batch_of_step(s) (per-rank batch) and world size."""

    def __init__(self, frac, batch_of_step, world_size=1):
        if not (0.0 <= float(frac) <= 1.0):
            raise ValueError("frac must be in [0, 1], got %r" % (frac,))
        self.frac = float(frac)
        self.batch_of_step = batch_of_step
        self.W = int(world_size)
        self._cum = [0]                    # _cum[s] = samples (all ranks) before step s
        self._lock = threading.Lock()

    def cum(self, s):
        with self._lock:
            while len(self._cum) <= s:
                t = len(self._cum) - 1
                self._cum.append(self._cum[-1] + int(self.batch_of_step(t)) * self.W)
            return self._cum[s]

    def k_world(self, s):
        c0 = self.cum(s)
        c1 = c0 + int(self.batch_of_step(s)) * self.W
        return int(math.floor(self.frac * c1 + 1e-9)) - int(math.floor(self.frac * c0 + 1e-9))


def expected_exposures(frac, total_samples, n_pool_X, n_pool_Z):
    """Mean number of times each fixed example is shown in a run of total_samples (all ranks); half the samples are
    X steps and half Z steps."""
    fixed = math.floor(frac * total_samples)
    return {"X": fixed / 2.0 / max(1, n_pool_X), "Z": fixed / 2.0 / max(1, n_pool_Z), "fixed_rows": fixed}


def select_world(seed, step, basis, n_pool, k_world, rank, world_size, batch_size):
    """(positions in this rank's batch, example indices for this rank).  Pure function."""
    n, W, r = int(n_pool), int(world_size), int(rank)
    if n == 0 or k_world <= 0:
        return [], []
    base, extra = divmod(int(k_world), W)
    k_r = [base + (1 if i < extra else 0) for i in range(W)]
    start = sum(k_r[:r])
    rng = random.Random("certified-mix-v2/%d/%d/%s/%d/%d" % (int(seed), int(step), basis, n, int(k_world)))
    idx = []
    while len(idx) < k_world:
        perm = list(range(n))
        rng.shuffle(perm)
        idx.extend(perm)
    mine = idx[start:start + k_r[r]]
    k = min(len(mine), int(batch_size))
    prng = random.Random("certified-mix-v2-pos/%d/%d/%d" % (int(seed), int(step), r))
    return sorted(prng.sample(range(int(batch_size)), k)), mine[:k]


class CertifiedMixGeneratorV2(object):
    def __init__(self, inner, pool, frac, seed, rank=0, world_size=1, batch_of_step=None,
                 basis_of_step=default_basis_of_step):
        self.inner = inner
        self.seed = int(seed)
        self.rank, self.world_size = int(rank), int(world_size)
        if not (0 <= self.rank < self.world_size):
            raise ValueError("rank %d outside world size %d" % (rank, world_size))
        self.basis_of_step = basis_of_step
        self.plan = ExposurePlan(frac, batch_of_step, world_size) if batch_of_step is not None else None
        self.frac = float(frac)
        self.pool = {}
        for b, xy in dict(pool).items():
            if b not in ("X", "Z"):
                raise ValueError("pool keys must be 'X' and/or 'Z', got %r" % (b,))
            Xr, Yr = xy
            if len(Xr) != len(Yr):
                raise ValueError("basis %s: %d inputs but %d targets" % (b, len(Xr), len(Yr)))
            self.pool[b] = (Xr, Yr)
        self._lock = threading.Lock()
        self.use_count = {b: [0] * len(self.pool[b][0]) for b in self.pool}
        self.layout_checked = set()
        self.last_selection = None

    def __getattr__(self, name):
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def k_world(self, step, batch_size):
        if self.plan is not None:
            return self.plan.k_world(step)
        return int(round(self.frac * int(batch_size))) * self.world_size

    def selection(self, step, batch_size):
        basis = self.basis_of_step(step)
        n = len(self.pool[basis][0]) if basis in self.pool else 0
        pos, idx = select_world(self.seed, step, basis, n, self.k_world(step, batch_size), self.rank,
                                self.world_size, batch_size)
        return basis, pos, idx

    def _check_layout(self, basis, batchX, fixedX):
        if basis in self.layout_checked or not len(fixedX):
            return
        a, f = batchX[0], fixedX[0]
        same = (a[2:4] == f[2:4]).all() if _is_torch(a) else (list(a[2:4]) == list(f[2:4]))
        if not bool(same):
            raise ValueError("presence channels of the fixed inputs differ from the generator's (axis order?)")
        self.layout_checked.add(basis)

    def generate_batch(self, step, batch_size, *args, **kwargs):
        out = self.inner.generate_batch(step, batch_size, *args, **kwargs)
        trainX, trainY = out[0], out[1]
        B = len(trainX)
        if B != int(batch_size) or len(trainY) != B:
            raise ValueError("inner batch has %d/%d rows, expected %d" % (len(trainX), len(trainY), batch_size))
        basis, pos, idx = self.selection(step, B)
        if pos:
            Xp, Yp = self.pool[basis]
            if _is_torch(trainX):
                import torch
                i_t = torch.as_tensor(idx, dtype=torch.long)
                srcX = Xp.index_select(0, i_t.to(Xp.device))
                srcY = Yp.index_select(0, i_t.to(Yp.device))
                self._check_layout(basis, trainX, srcX.to(trainX.device, trainX.dtype))
                p_t = torch.as_tensor(pos, dtype=torch.long, device=trainX.device)
                trainX = trainX.clone()
                trainY = trainY.clone()
                trainX.index_copy_(0, p_t, srcX.to(device=trainX.device, dtype=trainX.dtype))
                trainY.index_copy_(0, p_t, srcY.to(device=trainY.device, dtype=trainY.dtype))
            else:
                self._check_layout(basis, trainX, [Xp[i] for i in idx])
                trainX, trainY = list(trainX), list(trainY)
                for p, i in zip(pos, idx):
                    trainX[p] = Xp[i]
                    trainY[p] = Yp[i]
            with self._lock:
                for i in idx:
                    self.use_count[basis][i] += 1
        self.last_selection = {"step": int(step), "basis": basis, "rank": self.rank, "positions": list(pos),
                               "examples": list(idx)}
        return (trainX, trainY) + tuple(out[2:])

    generate_direct_batch = generate_batch
