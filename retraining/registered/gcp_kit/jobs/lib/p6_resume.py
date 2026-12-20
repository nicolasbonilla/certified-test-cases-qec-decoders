# -*- coding: utf-8 -*-
"""
p6_resume.py -- runtime side of patches P4h/P4v/P5h/P6R/P8/P9 (data_prep/nvidia_patches_p6.py), imported by the
patched NVIDIA train.py.  Tested on GPU by gcp_kit/jobs/ws2shared_smoke (with the resume gate) and by the Kaggle
smoke test.

Exact-resume design
  * WHAT is saved (one file per checkpoint, written by rank 0 after an all_gather of the per-rank parts):
      training weights, EMA weights, Lion state (exp_avg), LR scheduler (LambdaLR last_epoch/_step_count),
      GradScaler (scale, growth tracker), global_step (optimizer updates), epoch, micro-step inside the epoch,
      cumulative generator step before the epoch, the epoch's running loss sum, best metric / epochs since best,
      and for EVERY rank: python `random` state, numpy global state, torch CPU state, torch CUDA state of the rank's
      device (Dropout3d draws from it), and the wrappers' live use/p counters (informational).
  * WHAT is not saved because it is a pure function of the step: the training batch (P2h: cuStabilizer is reseeded
    with sha256("base/rank/offset/step") on every call), the noise member of a step (noise_mix: sha256 of seed and
    step // 2), the fixed rows and examples of a step (certified_mix_v2: random.Random(string of seed, step, ...)).
    The prefetch thread uses none of the global RNGs (checked in the pinned sources), so it cannot race with dropout.
  * WHEN: right after an optimizer update, every P6_CKPT_EVERY_UPDATES updates and at the last micro-step of every
    epoch.  Same micro-steps on every rank (no clock-based decision, so the collective cannot deadlock).
  * HOW: torch.save to memory -> sha256 -> write "<name>.tmp-<pid>", flush, fsync, os.replace, fsync(dir); then a
    JSON sidecar "<name>.json" with the sha256, written the same way.  A checkpoint counts only if its sidecar exists
    and the sha256 matches (a preemption during a write, or a half-uploaded file, is skipped; the previous one is used).
  * RESTORE: right before the epoch loop (after every generator was built, because building one reseeds torch), the
    newest valid checkpoint is loaded; its fingerprint (arm, seed, N, f, patches, pool, weights, world size, ...) must
    match this run or the run stops with an error; the RNG states are set LAST.
  * Determinism (P6_DETERMINISTIC=1): cudnn.benchmark False, cudnn.deterministic True,
    torch.use_deterministic_algorithms(True, warn_only=P6_DET_WARN_ONLY) with CUBLAS_WORKSPACE_CONFIG required; every
    warning about a missing deterministic implementation is recorded (file + FINAL.json), never hidden.

Environment
  P6_CKPT_DIR (empty -> everything here is a no-op), P6_OUT_DIR, P6_CKPT_EVERY_UPDATES (100), P6_MARKER_AT_G (test
  only: write MARKER_g<g> once a checkpoint with micro-step >= value exists), P6_FINGERPRINT_JSON, P6_ALLOW_ENV_CHANGE,
  P6_DATA_PREP (dir with noise_mix.py / certified_mix_v2.py), P6_NOISE (nvidia|mix), P6_VAL_NOISE (config|nvidia),
  P6_FIXED_NPZ, P6_FIXED_FRAC, P6_DETERMINISTIC, P6_DET_WARN_ONLY, P6_DRIVER, P6_ATTEMPT,
  P6_SHARED_GPU (patch P7: two ranks on one GPU, gloo), P6_HASH_BATCHES (K, default 20: the data-stream record of
  every run, sha256 of the first K training and validation batches of each rank; preregistration Section 8.5).

Shared GPU (P7) and the RNG states: each rank is its own process with its own CUDA context, so
torch.cuda.get_rng_state(device) / set_rng_state(state, device) read and set THAT process's default generator for the
(shared) physical device; the two ranks' dropout streams stay separate (seeded by P1 with base + 7919 x rank) exactly as
on two GPUs.  The checkpoint stores one CUDA state per rank (all_gather), so nothing changes in the format.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import warnings

CKPT_RE = re.compile(r"^p6_g(\d{9})\.ckpt$")
METRIC_VAL_STEP = 999_000          # a validation-stream step never used by NVIDIA's validation (10000 + b)
METRIC_BATCH = 2048

_ND_LOCK = threading.Lock()
_ND_SEEN: dict = {}                 # first line of the warning -> where it was first seen
_DET_INFO: dict = {"configured": False}
_WIRING_INFO: dict = {}


def _log(msg):
    print("[P6] %s" % msg, flush=True)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


# =========================================================================================== atomic files (pure)
def _fsync_dir(d):
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return                                    # e.g. Windows (unit tests); Linux VMs take the fsync below
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path, data):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, ".%s.tmp-%d" % (os.path.basename(path), os.getpid()))
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(d)


def ckpt_name(g):
    return "p6_g%09d.ckpt" % int(g)


def write_checkpoint_bytes(ckpt_dir, name, payload, meta):
    """Checkpoint file first, sidecar second: a checkpoint without a matching sidecar is never used."""
    sha = sha256_bytes(payload)
    atomic_write_bytes(os.path.join(ckpt_dir, name), payload)
    side = dict(meta)
    side.update({"sha256": sha, "bytes": len(payload), "name": name})
    atomic_write_bytes(os.path.join(ckpt_dir, name + ".json"),
                       json.dumps(side, sort_keys=True, indent=1).encode("utf-8"))
    return sha


def find_latest_valid(ckpt_dir, log=None):
    """(g, path, sidecar) of the newest checkpoint whose sidecar exists and whose sha256 matches, else None."""
    log = log or (lambda m: None)
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    cands = []
    for fn in os.listdir(ckpt_dir):
        m = CKPT_RE.match(fn)
        if m:
            cands.append((int(m.group(1)), fn))
    for g, fn in sorted(cands, reverse=True):
        path = os.path.join(ckpt_dir, fn)
        side_path = path + ".json"
        if not os.path.isfile(side_path):
            log("checkpoint %s has no sidecar: skipped" % fn)
            continue
        try:
            with open(side_path, encoding="utf-8") as f:
                side = json.load(f)
        except (OSError, ValueError) as e:
            log("checkpoint %s: unreadable sidecar (%r): skipped" % (fn, e))
            continue
        if os.path.getsize(path) != int(side.get("bytes", -1)) or sha256_file(path) != side.get("sha256"):
            log("checkpoint %s: size or sha256 differs from its sidecar: skipped" % fn)
            continue
        return g, path, side
    return None


# =========================================================================================== determinism
def _record_nd(msg, filename, lineno):
    key = str(msg).strip().splitlines()[0][:400] if str(msg).strip() else repr(msg)
    with _ND_LOCK:
        if key in _ND_SEEN:
            return
        _ND_SEEN[key] = "%s:%s" % (filename, lineno)
    out = os.environ.get("P6_OUT_DIR", "").strip()
    if out:
        try:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "nondeterminism_rank%s.txt" % os.environ.get("RANK", "0")), "a",
                      encoding="utf-8") as f:
                f.write("%s\t%s:%s\n" % (key, filename, lineno))
        except OSError:
            pass


def _install_warning_capture():
    orig = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "determinis" in text.lower():
            _record_nd(text, filename, lineno)
        return orig(message, category, filename, lineno, file, line)

    warnings.showwarning = show
    warnings.filterwarnings("default", message=r".*[Dd]eterminis.*")


def configure_determinism():
    import torch
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise RuntimeError("P6_DETERMINISTIC=1 needs CUBLAS_WORKSPACE_CONFIG (e.g. :4096:8) set before CUDA starts")
    warn_only = os.environ.get("P6_DET_WARN_ONLY", "1") == "1"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    _install_warning_capture()
    _DET_INFO.update({"configured": True, "cudnn_benchmark": False, "cudnn_deterministic": True,
                      "use_deterministic_algorithms": True, "warn_only": warn_only,
                      "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                      "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                      "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)})
    if os.environ.get("RANK", "0") == "0":
        _log("determinism: %s" % json.dumps(_DET_INFO, sort_keys=True))


def nondeterminism_seen():
    with _ND_LOCK:
        return dict(_ND_SEEN)


# =========================================================================================== arm wiring (P4h/P4v/P5h)
def _load_pool(npz_path, device):
    import numpy as np
    import torch
    z = np.load(npz_path, allow_pickle=False)
    h = hashlib.sha256()                       # hash of the ARRAYS (an .npz file carries zip timestamps)
    for k in ("case_id", "basis", "trainX", "trainY"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(z[k]).tobytes())
    _WIRING_INFO["pool_arrays_sha256"] = h.hexdigest()
    pool = {}
    for b in ("X", "Z"):
        sel = np.nonzero(z["basis"] == b)[0]
        if len(sel):
            pool[b] = (torch.as_tensor(z["trainX"][sel], dtype=torch.float32, device=device),
                       torch.as_tensor(z["trainY"][sel].astype(np.float32), dtype=torch.float32, device=device))
    return pool, {b: int(v[0].shape[0]) for b, v in pool.items()}


def wire_generators(train_generator, val_generator, *, cfg, dist, base_seed, gen_common, nm_dict, user_noise_model,
                    code_name):
    noise = os.environ.get("P6_NOISE", "").strip().lower()
    val_mode = os.environ.get("P6_VAL_NOISE", "").strip().lower()
    npz = os.environ.get("P6_FIXED_NPZ", "").strip()
    frac = float(os.environ.get("P6_FIXED_FRAC", "0") or 0.0)
    if not (noise or val_mode or npz or frac):
        return train_generator, val_generator          # not a study run: NVIDIA's generators untouched
    if str(code_name) != "surface" or gen_common is None or nm_dict is None or user_noise_model is None:
        raise RuntimeError("P6 wiring needs the surface-code Torch generator with an explicit noise model")
    skip = (os.environ.get("PREDECODER_SKIP_NOISE_UPSCALING", "").strip().lower() in ("1", "true", "yes", "on")
            or bool(getattr(cfg.data, "skip_noise_upscaling", False)))
    if skip:
        raise RuntimeError("study runs keep NVIDIA's noise upscaling ON (A1/A4 train at 6e-3; the mix uses the same "
                           "buffer sizing); unset PREDECODER_SKIP_NOISE_UPSCALING")
    dp = os.environ.get("P6_DATA_PREP", "").strip()
    if dp and dp not in sys.path:
        sys.path.insert(0, dp)
    from data.generator_torch import QCDataGeneratorTorch
    info = {"base_seed": int(base_seed), "rank": int(dist.rank), "world_size": int(dist.world_size)}

    if noise == "mix":
        import noise_mix
        a1_gen = train_generator

        def make_generator(nm):
            kw = dict(gen_common)
            kw["noise_model"] = nm
            return QCDataGeneratorTorch(mode="train", verbose=False, base_seed=base_seed, **kw)
        train_generator = noise_mix.build_mixed_generator(dict(nm_dict), base_seed, make_generator)
        # runtime check (preregistration Section 4.2): the 0.006 member equals A1's training noise bit for bit (H and p, both bases)
        g6 = train_generator.gens[0.006]
        eq = {}
        for b in ("X", "Z"):
            s6, s1 = getattr(g6, "sim_" + b), getattr(a1_gen, "sim_" + b)
            eq[b] = bool(s6.p.shape == s1.p.shape and bool((s6.p == s1.p).all()) and s6.H.shape == s1.H.shape
                         and bool((s6.H == s1.H).all()))
        info["mix_member_0.006_equals_A1_noise"] = eq
        if not all(eq.values()):
            raise RuntimeError("noise mix: the p = 0.006 member differs from A1's training noise: %r" % eq)
        del a1_gen
        info["noise"] = "mix %r (noise_mix.py)" % (noise_mix.P_MIX,)
    elif noise == "nvidia":
        info["noise"] = "NVIDIA training noise, upscaled (6e-3)"
    else:
        raise ValueError("P6_NOISE must be 'nvidia' or 'mix', got %r" % noise)

    if val_mode == "config":
        kw = dict(gen_common)
        kw["noise_model"] = user_noise_model
        val_generator = QCDataGeneratorTorch(mode="test", verbose=False, base_seed=base_seed, seed_offset=100_000_000,
                                             **kw)
        info["validation"] = "config noise model (p = 0.003, not upscaled), same for every arm"
    elif val_mode in ("", "nvidia"):
        info["validation"] = "NVIDIA (training noise)"
    else:
        raise ValueError("P6_VAL_NOISE must be 'config' or 'nvidia'")

    if npz or frac:
        if not (npz and frac > 0):
            raise ValueError("P6_FIXED_NPZ and P6_FIXED_FRAC > 0 must be given together")
        from certified_mix_v2 import CertifiedMixGeneratorV2
        b0, b1 = int(cfg.batch_schedule.initial), int(cfg.batch_schedule.final)
        if b0 != b1:
            raise RuntimeError("P5h needs patch P3 (per-GPU batch %d from step 0), got %d -> %d" % (b1, b0, b1))
        pool, sizes = _load_pool(npz, dist.device)
        train_generator = CertifiedMixGeneratorV2(train_generator, pool, frac, seed=base_seed, rank=dist.rank,
                                                  world_size=dist.world_size, batch_of_step=lambda s, _b=b0: _b)
        info["fixed"] = {"npz": os.path.basename(npz), "pool_arrays_sha256": _WIRING_INFO.pop("pool_arrays_sha256"),
                         "frac": frac, "pool_sizes": sizes, "per_gpu_batch": b0}
    # data-stream records (preregistration Section 8.5): sha256 of the first K training AND validation batches of
    # every run and rank, always on (K = 20; P6_HASH_BATCHES may only change K); observers outside every wrapper
    nh = max(1, int(os.environ.get("P6_HASH_BATCHES", "20") or 20))
    train_generator = _BatchHasher(train_generator, nh, int(dist.rank), "train", 0)
    val_generator = _BatchHasher(val_generator, nh, int(dist.rank), "val", 10000)   # NVIDIA's val steps: 10000 + b
    info["batch_hashes_first_steps"] = nh
    _WIRING_INFO.update(info)
    if int(dist.rank) == 0:
        _log("wiring: %s" % json.dumps(info, sort_keys=True))
    return train_generator, val_generator


class _BatchHasher(object):
    """Data-stream record (preregistration Section 8.5): appends sha256(X fp32 bytes + Y fp32 bytes) of the batches of steps
    offset .. offset + K - 1 (full-size calls only; NVIDIA's batch-1 shape probe is skipped; each step once per
    process) to OUT/batch_hashes_rank<r>.jsonl with the mode (train / val).  It observes; the batch it returns is
    the inner generator's, unchanged."""

    def __init__(self, inner, k, rank, mode="train", offset=0):
        self.inner, self.k, self.rank, self.mode, self.offset = inner, int(k), int(rank), str(mode), int(offset)
        self._seen = set()
        self._lock = threading.Lock()
        self._path = os.path.join(os.environ.get("P6_OUT_DIR", "."), "batch_hashes_rank%d.jsonl" % self.rank)
        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)   # the output folder may not exist yet

    def __getattr__(self, name):
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def generate_batch(self, step, batch_size, *args, **kwargs):
        out = self.inner.generate_batch(step, batch_size, *args, **kwargs)
        s = int(step)
        if self.offset <= s < self.offset + self.k and int(batch_size) > 1 and s not in self._seen:
            h = batch_hash(out[0], out[1])
            with self._lock:
                self._seen.add(s)
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"mode": self.mode, "rank": self.rank, "step": s, "batch": int(batch_size),
                                        "sha256": h}) + "\n")
        return out

    generate_direct_batch = generate_batch


def batch_hash(x, y):
    h = hashlib.sha256()
    h.update(x.detach().float().cpu().contiguous().numpy().tobytes())
    h.update(y.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# =========================================================================================== state helpers
def _to_cpu(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):                      # dict and OrderedDict (state_dicts) keep their type and order
        return type(obj)((k, _to_cpu(v)) for k, v in obj.items())
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def tensor_hash(sd):
    """sha256 over sorted keys of (key, dtype, shape, contiguous bytes); independent of memory format."""
    import torch
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k]
        if not isinstance(t, torch.Tensor):
            continue
        t = t.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(repr(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def optimizer_hash(osd):
    import torch
    h = hashlib.sha256()
    for pid in sorted(osd.get("state", {})):
        for k in sorted(osd["state"][pid]):
            v = osd["state"][pid][k]
            h.update(("%s/%s" % (pid, k)).encode())
            if isinstance(v, torch.Tensor):
                h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            else:
                h.update(repr(v).encode())
    h.update(json.dumps(osd.get("param_groups", []), sort_keys=True, default=repr).encode())
    return h.hexdigest()


def _rng_capture(device):
    import numpy as np
    import torch
    v, internal, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    st = {"python": [int(v), [int(x) for x in internal], gauss],
          "numpy": {"name": str(name), "keys": torch.from_numpy(np.asarray(keys, dtype=np.int64).copy()),
                    "pos": int(pos), "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
          "torch_cpu": torch.get_rng_state().clone(),
          "cuda": None, "cuda_device": str(device)}
    if torch.cuda.is_available() and getattr(device, "type", "cpu") == "cuda":
        st["cuda"] = torch.cuda.get_rng_state(device).clone()
    return st


def _rng_restore(st, device):
    import numpy as np
    import torch
    v, internal, gauss = st["python"]
    random.setstate((int(v), tuple(int(x) for x in internal), gauss))
    n = st["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), int(n["pos"]), int(n["has_gauss"]),
                         float(n["cached_gaussian"])))
    torch.set_rng_state(st["torch_cpu"])
    if st.get("cuda") is not None:
        torch.cuda.set_rng_state(st["cuda"], device)


def _wrappers(gen):
    out, g = [], gen
    for _ in range(6):
        if g is None:
            break
        out.append(g)
        g = g.__dict__.get("inner") if hasattr(g, "__dict__") else None
    return out


def _gen_diag(gen):
    d = {}
    for g in _wrappers(gen):
        if "use_count" in g.__dict__:
            d["use_count"] = {b: [int(x) for x in v] for b, v in g.use_count.items()}
        if "p_count" in g.__dict__:
            d["p_count"] = {repr(float(k)): int(v) for k, v in g.p_count.items()}
    return d


def _gen_diag_restore(gen, d):
    for g in _wrappers(gen):
        if "use_count" in g.__dict__ and "use_count" in d:
            with g._lock:
                g.use_count = {b: list(v) for b, v in d["use_count"].items()}
        if "p_count" in g.__dict__ and "p_count" in d:
            g.p_count = {float(k): int(v) for k, v in d["p_count"].items()}


def _recount(gen, total_g, per_gpu_batch):
    """Exposure and noise counts of THIS rank recomputed from the pure step functions for steps 0..total_g-1
    (independent of restarts, of the shape probe and of prefetch overshoot)."""
    out = {}
    for g in _wrappers(gen):
        if "use_count" in g.__dict__ and hasattr(g, "selection"):
            cnt = {b: [0] * len(g.pool[b][0]) for b in g.pool}
            for s in range(int(total_g)):
                basis, _pos, idx = g.selection(s, int(per_gpu_batch))
                for i in idx:
                    cnt[basis][i] += 1
            out["use_count_recomputed"] = cnt
        if "p_count" in g.__dict__ and hasattr(g, "P"):
            import noise_mix
            pc = {repr(float(p)): 0 for p in g.P}
            for s in range(int(total_g)):
                pc[repr(float(noise_mix.p_for_step(g.seed, s, g.P)))] += 1
            out["p_count_recomputed"] = pc
    return out


# =========================================================================================== controller
class Controller(object):
    def __init__(self, *, dist, base_model, ema_model, optimizer, scheduler, scaler, train_generator, val_generator,
                 cfg, use_channels_last_3d=False, best_vloss=1_000_000.0, epochs_since_best=0):
        self.ckpt_dir = os.environ.get("P6_CKPT_DIR", "").strip()
        self.enabled = bool(self.ckpt_dir)
        self.out_dir = os.environ.get("P6_OUT_DIR", "").strip() or self.ckpt_dir
        self.every = int(os.environ.get("P6_CKPT_EVERY_UPDATES", "100") or 0)
        self.marker_at = int(os.environ.get("P6_MARKER_AT_G", "0") or 0)
        self.dist, self.rank, self.world, self.device = dist, int(dist.rank), int(dist.world_size), dist.device
        self.base_model, self.ema_model = base_model, ema_model
        self.optimizer, self.scheduler, self.scaler = optimizer, scheduler, scaler
        self.train_generator, self.val_generator = train_generator, val_generator
        self.cfg = cfg
        self.cl3d = bool(use_channels_last_3d)
        self.acc = int(cfg.train.accumulate_steps)
        self.per_gpu_batch = int(cfg.batch_schedule.final)
        self.best = {"best_vloss": float(best_vloss), "epochs_since_best": int(epochs_since_best)}
        self.start = None
        self.last_g = 0
        self.saved = []
        self._marker_written = False
        self.extra_loss, self.variant = None, {"name": None}
        self._setup_variant()                       # P8 / P9: must exist before the fingerprint
        if self.enabled:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            os.makedirs(self.out_dir, exist_ok=True)
            self.fingerprint = self._fingerprint()
            if self.rank == 0:
                _log("checkpoints in %s every %d updates (accumulate_steps %d)" % (self.ckpt_dir, self.every, self.acc))

    # ------------------------------------------------------------------ records
    def _fingerprint(self):
        import torch
        cfg = self.cfg
        run = {}
        p = os.environ.get("P6_FINGERPRINT_JSON", "").strip()
        if p:
            with open(p, encoding="utf-8") as f:
                run = json.load(f)
        strict = {"run": run, "world_size": self.world, "accumulate_steps": self.acc,
                  "train_num_samples": int(cfg.train.num_samples), "epochs": int(cfg.train.epochs),
                  "lr": float(cfg.optimizer.lr), "enable_fp16": bool(cfg.enable_fp16),
                  "batch_schedule": [int(cfg.batch_schedule.initial), int(cfg.batch_schedule.final)],
                  "ckpt_every_updates": self.every, "deterministic": _DET_INFO.get("configured", False),
                  "wiring": {k: v for k, v in _WIRING_INFO.items() if k != "rank"},
                  # P7: a shared-GPU (gloo) run can never resume as, or be mixed up with, an NCCL run
                  "shared_gpu": os.environ.get("P6_SHARED_GPU", "0") == "1",
                  "variant": dict(self.variant),
                  # the exact VM image (Google Cloud) or the venue's own label (Kaggle) is part of the identity
                  "image": os.environ.get("P6_IMAGE", "") or os.environ.get("P6_VENUE", ""),
                  "backend": (torch.distributed.get_backend() if torch.distributed.is_available()
                              and torch.distributed.is_initialized() else "none")}
        env = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
               "gpu": torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else "cpu",
               "driver": os.environ.get("P6_DRIVER", ""), "python": sys.version.split()[0]}
        # Plain JSON types only: torch.__version__ (TorchVersion) and the process-group Backend are str subclasses
        # that torch.load(weights_only=True) refuses to unpickle (the resume would fail).
        return json.loads(json.dumps({"strict": strict, "env": env}, sort_keys=True, default=str))

    def _event(self, kind, **kw):
        if self.rank != 0:
            return
        rec = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": kind,
               "attempt": os.environ.get("P6_ATTEMPT", ""), **kw}
        with open(os.path.join(self.out_dir, "p6_events.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        _log("%s %s" % (kind, json.dumps(kw, sort_keys=True, default=str)))

    def _trace(self, g, epoch, global_step, loss_sum, skipped):
        if self.rank != 0:
            return
        try:
            lr = float(self.scheduler.get_last_lr()[0])
        except Exception:  # noqa: BLE001
            lr = float("nan")
        scale = float(self.scaler.get_scale()) if self.scaler.is_enabled() else 1.0
        rec = {"g": int(g), "epoch": int(epoch), "global_step": int(global_step), "loss_sum": float(loss_sum).hex(),
               "skipped": bool(skipped), "lr": lr.hex(), "scale": scale.hex()}
        with open(os.path.join(self.out_dir, "p6_trace.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    # ------------------------------------------------------------------ restore
    def restore(self):
        if not self.enabled:
            return None
        import torch
        choice = None
        if self.rank == 0:
            found = find_latest_valid(self.ckpt_dir, log=_log)
            choice = found[1] if found else None
        if self.world > 1:
            box = [choice]
            torch.distributed.broadcast_object_list(box, src=0)
            choice = box[0]
        if choice is None:
            self._event("fresh_start", fingerprint=self.fingerprint)
            return None
        state = torch.load(choice, map_location="cpu", weights_only=True)
        self._check_fingerprint(state["fingerprint"], choice)
        self.base_model.load_state_dict(state["model"])
        self.ema_model.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.best = {"best_vloss": float(state["best_vloss"]), "epochs_since_best": int(state["epochs_since_best"])}
        mine = [r for r in state["ranks"] if int(r["rank"]) == self.rank]
        if len(mine) != 1:
            raise RuntimeError("checkpoint %s has no state for rank %d" % (choice, self.rank))
        _gen_diag_restore(self.train_generator, mine[0].get("gen", {}))
        self.start = {k: state[k] for k in ("epoch", "step_in_epoch", "cum_before", "loss_sum", "g")}
        self.last_g = int(state["g"])
        _rng_restore(mine[0]["rng"], self.device)        # LAST: nothing may draw between here and the loop
        self._event("resumed", checkpoint=os.path.basename(choice), g=int(state["g"]), epoch=int(state["epoch"]),
                    step_in_epoch=int(state["step_in_epoch"]), global_step=int(state["global_step"]),
                    saved_on_attempt=state.get("attempt"), env_then=state["fingerprint"]["env"],
                    env_now=self.fingerprint["env"])
        return {"epoch": int(state["epoch"]), "global_step": int(state["global_step"]),
                "best_vloss": self.best["best_vloss"], "epochs_since_best": self.best["epochs_since_best"]}

    # ------------------------------------------------------------------ variants (P8 L2-SP, P9 focal distillation)
    L2SP_LAMBDA = 0.01                 # preregistration Section 4.6 (Li et al. 2018, default alpha)
    PCT_ALPHA, PCT_BETA = 1.0, 5.0     # preregistration Section 4.6 (Yan et al. 2021, focal distillation)

    def _setup_variant(self):
        v = os.environ.get("P6_VARIANT", "").strip().lower()
        if not v:
            return
        import torch
        from copy import deepcopy
        a0 = os.environ.get("P6_A0_PT", "").strip()
        if v not in ("l2sp", "pct") or not a0:
            raise RuntimeError("P6_VARIANT must be l2sp or pct, with P6_A0_PT = the released weights (fp32 .pt)")
        sd = torch.load(a0, map_location="cpu", weights_only=True)
        self.variant = {"name": v, "a0_pt_sha256": sha256_file(a0)}
        if v == "l2sp":
            names = [n for n, p in self.base_model.named_parameters() if p.requires_grad]
            missing = [n for n in names if n not in sd]
            if missing:
                raise RuntimeError("L2-SP: released weights lack %s" % missing[:3])
            self._theta0 = [(p, sd[n].to(self.device, dtype=p.dtype))
                            for n, p in self.base_model.named_parameters() if p.requires_grad]
            self.variant.update({"lambda": self.L2SP_LAMBDA, "parameters": names})
            self.extra_loss = self._l2sp_term
        else:
            t = deepcopy(self.base_model)
            t.load_state_dict(sd)
            t.eval()
            for q in t.parameters():
                q.requires_grad_(False)
            self._teacher = t
            self.variant.update({"alpha": self.PCT_ALPHA, "beta": self.PCT_BETA,
                                 "teacher": "released model, eval mode, same autocast as training",
                                 "correct": "released model's logit >= 0 equals the target element"})
            self.extra_loss = self._pct_term

    def _l2sp_term(self, *, outputs, trainX, trainY):
        pen = sum(((p - p0) ** 2).sum() for p, p0 in self._theta0)
        return self.L2SP_LAMBDA * float(trainX.shape[0]) * pen

    def _pct_term(self, *, outputs, trainX, trainY):
        import torch
        from training.precision import autocast_for_precision
        with torch.no_grad():
            with autocast_for_precision(self.device, bool(self.cfg.enable_fp16), bool(getattr(self.cfg, "enable_bf16",
                                                                                              False))):
                t = self._teacher(trainX)
            t = t.float()
        y = trainY.float()
        correct = ((t >= 0).float() == (y > 0.5).float()).float()
        w = self.PCT_ALPHA * (1.0 + self.PCT_BETA * correct)
        return torch.nn.functional.binary_cross_entropy_with_logits(outputs.float(), torch.sigmoid(t), weight=w,
                                                                    reduction="sum")

    def _check_fingerprint(self, saved, path):
        if saved["strict"] != self.fingerprint["strict"]:
            diff = {k: (saved["strict"].get(k), self.fingerprint["strict"].get(k))
                    for k in set(saved["strict"]) | set(self.fingerprint["strict"])
                    if saved["strict"].get(k) != self.fingerprint["strict"].get(k)}
            raise RuntimeError("P6 resume REFUSED: %s was written by a different run configuration: %s"
                               % (path, json.dumps(diff, default=str)[:2000]))
        if saved["env"] != self.fingerprint["env"]:
            msg = "software/hardware differs from the checkpoint: then %r, now %r" % (saved["env"],
                                                                                     self.fingerprint["env"])
            study = not self.fingerprint["strict"]["run"].get("purpose")     # study runs have no "purpose"
            if study or os.environ.get("P6_ALLOW_ENV_CHANGE", "0") != "1":
                raise RuntimeError("P6 resume REFUSED (" + msg + "); never allowed for a study run (preregistration Section 8.2)")
            self._event("env_change_allowed", detail=msg)

    def cum_before_start(self):
        return int(self.start["cum_before"]) if self.start else 0

    def start_step_for(self, epoch):
        return int(self.start["step_in_epoch"]) if (self.start and int(epoch) == int(self.start["epoch"])) else 0

    def loss0_for(self, epoch):
        return float(self.start["loss_sum"]) if (self.start and int(epoch) == int(self.start["epoch"])) else 0.0

    def note_epoch_end(self, epoch, best_vloss, epochs_since_best):
        self.best = {"best_vloss": float(best_vloss), "epochs_since_best": int(epochs_since_best)}

    # ------------------------------------------------------------------ save
    def hook(self, *, epoch, next_step, steps_per_epoch, global_step, cum_before, loss_sum, skipped,
             accumulate_steps):
        if not self.enabled:
            return
        g = int(cum_before) + int(next_step)
        self.last_g = g
        self._trace(g, epoch, global_step, loss_sum, skipped)
        end_of_epoch = int(next_step) == int(steps_per_epoch)
        if end_of_epoch or (self.every > 0 and g % (self.every * int(accumulate_steps)) == 0):
            self.save(g=g, epoch=epoch, step_in_epoch=next_step, cum_before=cum_before, global_step=global_step,
                      loss_sum=loss_sum)

    def save(self, *, g, epoch, step_in_epoch, cum_before, global_step, loss_sum):
        import torch
        t0 = time.time()
        mine = {"rank": self.rank, "rng": _rng_capture(self.device), "gen": _gen_diag(self.train_generator)}
        if self.world > 1:
            objs = [None] * self.world
            torch.distributed.all_gather_object(objs, mine)
        else:
            objs = [mine]
        if self.rank == 0:
            model_sd = _to_cpu(self.base_model.state_dict())
            ema_sd = _to_cpu(self.ema_model.state_dict())
            opt_sd = _to_cpu(self.optimizer.state_dict())
            state = {"format": "p6-ckpt/1", "fingerprint": self.fingerprint, "g": int(g), "epoch": int(epoch),
                     "step_in_epoch": int(step_in_epoch), "cum_before": int(cum_before),
                     "global_step": int(global_step), "loss_sum": float(loss_sum),
                     "best_vloss": self.best["best_vloss"], "epochs_since_best": self.best["epochs_since_best"],
                     "model": model_sd, "ema": ema_sd, "optimizer": opt_sd,
                     "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                     "ranks": sorted(objs, key=lambda r: int(r["rank"])),
                     "attempt": os.environ.get("P6_ATTEMPT", ""),
                     "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            buf = io.BytesIO()
            torch.save(state, buf)
            meta = {"g": int(g), "epoch": int(epoch), "step_in_epoch": int(step_in_epoch),
                    "global_step": int(global_step), "weights_sha256": tensor_hash(model_sd),
                    "ema_sha256": tensor_hash(ema_sd), "optimizer_sha256": optimizer_hash(opt_sd),
                    "loss_sum_hex": float(loss_sum).hex(), "attempt": os.environ.get("P6_ATTEMPT", "")}
            sha = write_checkpoint_bytes(self.ckpt_dir, ckpt_name(g), buf.getvalue(), meta)
            self.saved.append({"g": int(g), "sha256": sha, "weights_sha256": meta["weights_sha256"]})
            with open(os.path.join(self.out_dir, "p6_checkpoints.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(meta, sha256=sha, seconds=round(time.time() - t0, 3)), sort_keys=True) + "\n")
            if self.marker_at and g >= self.marker_at and not self._marker_written:
                atomic_write_bytes(os.path.join(self.out_dir, "MARKER_g%09d" % g), b"checkpoint written\n")
                self._marker_written = True
        if self.world > 1:
            torch.distributed.barrier()

    # ------------------------------------------------------------------ end of training
    def _fixed_metric(self):
        """BCE of the EMA model (eval, fp32, no autocast) on one fixed batch of the validation stream (p = 0.003 noise
        with P4v).  Not a study outcome: it uses no certified case and no evaluation program."""
        import torch
        X, Y = self.val_generator.generate_batch(step=METRIC_VAL_STEP, batch_size=METRIC_BATCH)
        m = self.ema_model
        was = m.training
        m.eval()
        with torch.no_grad():
            x = X.to(self.device)
            if self.cl3d:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            out = m(x).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Y.to(out.device).float())
        m.train(was)
        xb = X.detach().cpu().contiguous().numpy().tobytes() + Y.detach().cpu().float().contiguous().numpy().tobytes()
        return {"val_step": METRIC_VAL_STEP, "batch": METRIC_BATCH, "batch_sha256": sha256_bytes(xb),
                "bce_hex": float(loss.item()).hex(), "bce": float(loss.item()),
                "logits_sha256": sha256_bytes(out.detach().cpu().contiguous().numpy().tobytes())}

    def finish(self, *, global_step, last_vloss=None):
        """Called right after the last epoch's validation (before NVIDIA's end-of-run LER check) and again after the
        loop; the second call is a no-op (it only acts if training ended another way, e.g. early stopping)."""
        if not self.enabled or getattr(self, "_finished", False):
            return
        self._finished = True
        import torch
        mine = {"rank": self.rank, "device": str(self.device),
                "peak_cuda_memory_allocated_bytes": (int(torch.cuda.max_memory_allocated(self.device))
                                                     if torch.cuda.is_available() else None),
                "nondeterminism": nondeterminism_seen(),
                "counts": _recount(self.train_generator, self.last_g, self.per_gpu_batch),
                "live_counts": _gen_diag(self.train_generator)}
        if self.world > 1:
            objs = [None] * self.world
            torch.distributed.all_gather_object(objs, mine)
        else:
            objs = [mine]
        if self.rank == 0:
            fin = os.path.join(self.ckpt_dir, "final")
            ema_sd = {k: v.detach().cpu().contiguous().float() for k, v in self.ema_model.state_dict().items()}
            tr_sd = {k: v.detach().cpu().contiguous().float() for k, v in self.base_model.state_dict().items()}
            files = {}
            for name, sd in (("ema_fp32.pt", ema_sd), ("train_fp32.pt", tr_sd)):
                buf = io.BytesIO()
                torch.save(sd, buf)
                atomic_write_bytes(os.path.join(fin, name), buf.getvalue())
                files[name] = sha256_bytes(buf.getvalue())
            # the evaluated model (preregistration Section 2.4): EMA weights rounded to fp16, as a safetensors file that the frozen
            # evaluation programs read (eval_fp16.export_fp16_safetensors, registered; keys = NVIDIA's state_dict)
            try:
                import eval_fp16
                tmp16 = os.path.join(fin, ".ema_fp16.safetensors.tmp-%d" % os.getpid())
                eval_fp16.export_fp16_safetensors(ema_sd, tmp16, metadata={"p6": "EMA, fp16-rounded"})
                with open(tmp16, "rb") as f16:
                    os.fsync(f16.fileno())
                os.replace(tmp16, os.path.join(fin, "ema_fp16.safetensors"))
                files["ema_fp16.safetensors"] = sha256_file(os.path.join(fin, "ema_fp16.safetensors"))
            except Exception as exc:  # noqa: BLE001  (recorded; the fp32 files above are the primary record)
                files["ema_fp16.safetensors"] = "EXPORT FAILED: %r" % (exc,)
            rec = {"format": "p6-final/1", "fingerprint": self.fingerprint, "g": int(self.last_g),
                   "global_step": int(global_step),
                   "samples_seen_all_ranks": int(self.last_g) * self.per_gpu_batch * self.world,
                   "last_validation_bce_hex": (float(last_vloss).hex() if last_vloss is not None else None),
                   "fixed_metric": self._fixed_metric(),
                   "hashes": {"ema_tensors_sha256": tensor_hash(ema_sd), "train_tensors_sha256": tensor_hash(tr_sd),
                              "ema_fp16_rounded_tensors_sha256": tensor_hash({k: v.half() for k, v in ema_sd.items()}),
                              "optimizer_sha256": optimizer_hash(_to_cpu(self.optimizer.state_dict())),
                              "files_sha256": files},
                   "scaler": self.scaler.state_dict(), "scheduler_last_epoch": self.scheduler.last_epoch,
                   "determinism": dict(_DET_INFO), "wiring": dict(_WIRING_INFO),
                   "ranks": sorted(objs, key=lambda r: int(r["rank"])),
                   "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            data = json.dumps(rec, sort_keys=True, indent=1, default=str).encode("utf-8")
            atomic_write_bytes(os.path.join(fin, "FINAL.json"), data)
            atomic_write_bytes(os.path.join(self.out_dir, "FINAL.json"), data)
            self._event("finished", g=int(self.last_g), global_step=int(global_step),
                        ema_tensors_sha256=rec["hashes"]["ema_tensors_sha256"])
        if self.world > 1:
            torch.distributed.barrier()
