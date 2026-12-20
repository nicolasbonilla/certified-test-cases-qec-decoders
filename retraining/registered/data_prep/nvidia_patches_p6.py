# -*- coding: utf-8 -*-
"""
nvidia_patches_p6.py -- patches for the study's training runs (Google Cloud and Kaggle).  Text patches to a WORKING
COPY of NVIDIA Ising-Decoding at commit 2747f529 (Apache-2.0), in the style of nvidia_patches.py (which stays unchanged
and registered: P1, P2h, P3).  Every function takes the file text and returns the patched text; a pattern that is not
found exactly once raises, so a different NVIDIA revision can never be patched silently.

Read on the pinned commit (raw files fetched 2026-12-04, every file checked against the git blob SHA-1 of the commit
tree; nothing was run):
  * code/training/train.py
      L783-785  cudnn.benchmark = cfg.enable_cudnn_benchmark (True in the hidden defaults), cudnn.deterministic = False.
      L1183-1195 surface train/val generators (QCDataGeneratorTorch); the val generator uses the TRAINING noise model.
      L1326-1341 load_checkpoint(resume_dir) loads only the model; L1486-1501 optimizer/scheduler/scaler.
      L1532-1584 "cumulative_steps = 0" at init_epoch: GENERATOR STEPS RESTART AT ZERO ON RESUME (comment at L1420).
      L1622-1624 + L1842-1853 the periodic checkpoint is written once per EPOCH, holds the EMA weights as the model
                 (model_for_ckpt = ema_model when ema.use_ema) and no RNG state; torch.save writes in place (not
                 atomic).  So NVIDIA's own resume is neither exact nor preemption-safe; it is not used here.
      L416-728  train_epoch: prefetch thread generates step+1 while step trains; an optimizer update every
                 accumulate_steps (2) micro-batches; Dropout3d(p=0.01) consumes the CUDA RNG of the rank's device.
  * code/data/generator_torch.py L263-266 torch.manual_seed / cuda.manual_seed_all at construction (global reseed).
  * code/qec/dem_sampling.py L244-294 with a per-call seed (P2h) the cuStabilizer sampler resets its RNG: the batch of a
    step is a pure function of (base seed, rank, seed offset, step).  memory_circuit_torch.py and
    homological_equivalence_torch.py contain no torch/numpy/python random call (grep 2026-12-04).

Patches (applied AFTER nvidia_patches.apply_all, i.e. on top of P1, P2h, P3):
  F12  the feasibility switches F1 (lr from FEAS_LR) and F2 (fp16 AMP from FEAS_FP16), identical to
       kaggle/notebook_seed_ddp/seed_ddp.py validator_feas (they are not part of nvidia_patches.py).
  P4h  train.py: arm noise.  P6_NOISE=mix -> the train generator becomes noise_mix.MixedNoiseGenerator (registered
       noise_mix.py, unchanged) built from the CONFIG noise model with NVIDIA's upscaling arithmetic; P6_NOISE=nvidia
       -> NVIDIA's own (upscaled, 6e-3) training noise (A1/A4).
  P4v  train.py: P6_VAL_NOISE=config -> the validation generator is rebuilt with the CONFIG noise model (p = 0.003,
       no upscaling) for every arm, so the validation stream is identical across the arms of a seed (rule for f,
       preregistration Section 4.3: "validation BCE at p = 0.003 (identical validation stream)").
  P5h  train.py: P6_FIXED_NPZ / P6_FIXED_FRAC -> the train generator is wrapped by certified_mix_v2.CertifiedMixGeneratorV2
       (registered, unchanged; frac = fraction of examples over the run; rank-aware); the validation generator is not.
  P6R  train.py: exact resume.  Our own checkpoint (gcp_kit/jobs/lib/p6_resume.py) every P6_CKPT_EVERY_UPDATES
       optimizer updates and at the end of every epoch, written atomically, holding: training weights, EMA weights,
       Lion state, LR scheduler, GradScaler, global step, epoch, micro-step inside the epoch, cumulative generator
       step, running loss sum, best metric, and the python/numpy/torch-CPU/torch-CUDA RNG states of EVERY rank.  On
       start, the newest valid checkpoint (sha256 sidecar) is restored right before the epoch loop (after every
       generator construction, so their reseeding cannot undo it), the generator step continues where it stopped
       (NVIDIA restarts it at 0) and the epoch loop starts at the saved micro-step.  The data position needs no other
       state: with P2h the batch of a step is a function of the step, and the mixers are pure functions of the step.
       P6_DETERMINISTIC=1 -> cudnn.benchmark False, cudnn.deterministic True, torch.use_deterministic_algorithms(True,
       warn_only per P6_DET_WARN_ONLY); every "no deterministic implementation" warning is recorded, not hidden.
       The final record (FINAL.json, final weights) is written right after the last epoch's validation, BEFORE
       NVIDIA's own end-of-run LER check, which the study does not use (NVIDIA offers no environment switch to skip it:
       PREDECODER_LER_FINAL_ONLY only limits it to the last epoch); the call after the loop is then a no-op.
Not patched: NVIDIA's epoch checkpoints still go to the (scratch) output dir; they are never read back by our runs.
"""
from __future__ import annotations

import difflib
import os
import re


def _sub_once(pattern, repl, s, what, flags=re.M):
    new, n = re.subn(pattern, repl, s, count=0, flags=flags)
    if n != 1:
        raise ValueError("patch %s: pattern found %d times, expected exactly once" % (what, n))
    return new


def _insert_before_once(anchor_regex, block, s, what):
    """Insert `block` (already indented, ending with a newline) before the single line matching anchor_regex."""
    m = list(re.finditer(anchor_regex, s, flags=re.M))
    if len(m) != 1:
        raise ValueError("patch %s: anchor found %d times, expected exactly once" % (what, len(m)))
    i = m[0].start()
    return s[:i] + block + s[i:]


# ------------------------------------------------------------------------------------------------ F1/F2 (validator)
def patch_feas_validator(s):
    """F1 lr via FEAS_LR, F2 fp16 AMP via FEAS_FP16: the same text as kaggle/notebook_seed_ddp/seed_ddp.py."""
    s, n1 = re.subn(r"^([ \t]*)merged\.optimizer\.lr = float\(lr\)[ \t]*$",
                    lambda m: m.group(0) + "\n%sif os.environ.get(\"FEAS_LR\"):\n%s    merged.optimizer.lr = "
                    "float(os.environ[\"FEAS_LR\"])" % (m.group(1), m.group(1)), s, flags=re.M)
    s, n2 = re.subn(r"^([ \t]*)merged\.enable_fp16 = False[ \t]*$",
                    lambda m: "%smerged.enable_fp16 = (os.environ.get(\"FEAS_FP16\", \"0\") == \"1\")" % m.group(1),
                    s, flags=re.M)
    if not re.search(r"^import os\b", s, flags=re.M):
        s = "import os\n" + s
    if n1 != 1 or n2 != 1:
        raise ValueError("feasibility validator patch did not match once (%d, %d)" % (n1, n2))
    return s


def patch_feas_validator_t4ref(s):
    """The validator transform of the T4 throughput measurement itself (kaggle/notebook_train_feasibility/
    train_feasibility.py, _validator_transform; its diff is feas_results/patches.diff): F1, F2 and the inert
    FEAS_BATCH_* overrides.  Used only by the speed test, so that the L4 numbers come from the same code."""
    n = {"lr": 0, "fp16": 0, "batch": 0}

    def lr_sub(m):
        n["lr"] += 1
        ind = m.group(1)
        return (m.group(0) + "\n%s# FEASIBILITY TEST (notebook working copy only): lower LR via env FEAS_LR"
                "\n%sif os.environ.get(\"FEAS_LR\"):\n%s    merged.optimizer.lr = float(os.environ[\"FEAS_LR\"])"
                % (ind, ind, ind))
    s = re.sub(r"^([ \t]*)merged\.optimizer\.lr = float\(lr\)[ \t]*$", lr_sub, s, flags=re.M)

    def fp_sub(m):
        n["fp16"] += 1
        return "%smerged.enable_fp16 = (os.environ.get(\"FEAS_FP16\", \"0\") == \"1\")  # FEASIBILITY TEST" % m.group(1)
    s = re.sub(r"^([ \t]*)merged\.enable_fp16 = False[ \t]*$", fp_sub, s, flags=re.M)

    def bs_sub(m):
        n["batch"] += 1
        ind = m.group(1)
        return (m.group(0) + "\n%sif os.environ.get(\"FEAS_BATCH_INITIAL\"):  # FEASIBILITY TEST"
                "\n%s    merged.batch_schedule.initial = int(os.environ[\"FEAS_BATCH_INITIAL\"])"
                "\n%sif os.environ.get(\"FEAS_BATCH_FINAL\"):  # FEASIBILITY TEST"
                "\n%s    merged.batch_schedule.final = int(os.environ[\"FEAS_BATCH_FINAL\"])" % (ind, ind, ind, ind))
    s = re.sub(r"^([ \t]*)merged\.batch_schedule\.final = 2048[ \t]*$", bs_sub, s, flags=re.M)
    if not re.search(r"^import os\b|^import .*\bos\b", s, flags=re.M):
        s = "import os  # FEASIBILITY TEST\n" + s
    if n["lr"] != 1 or n["fp16"] != 1:
        raise ValueError("T4-reference validator patch did not match once: %r" % n)
    return s


# ------------------------------------------------------------------------------------------------ train.py
_DET_BLOCK = (
    "{i}# PATCH P6R (preregistration): determinism switches for the exact-resume runs\n"
    "{i}if os.environ.get(\"P6_DETERMINISTIC\", \"0\") == \"1\":\n"
    "{i}    import p6_resume as _p6r_det\n"
    "{i}    _p6r_det.configure_determinism()\n")


def patch_p6_determinism(s):
    m = list(re.finditer(r"^([ \t]*)torch\.backends\.cudnn\.deterministic = False[ \t]*\n", s, flags=re.M))
    if len(m) != 1:
        raise ValueError("patch P6R-det: anchor found %d times" % len(m))
    ind = m[0].group(1)
    return s[:m[0].end()] + _DET_BLOCK.format(i=ind) + s[m[0].end():]


_WIRING_BLOCK = (
    "    # PATCH P4h/P4v/P5h (preregistration): arm noise, validation noise, fixed-example mixing\n"
    "    import p6_resume as _p6r\n"
    "    train_generator, val_generator = _p6r.wire_generators(\n"
    "        train_generator, val_generator, cfg=cfg, dist=dist, base_seed=base_seed,\n"
    "        gen_common=locals().get(\"_gen_torch_common\"), nm_dict=locals().get(\"nm_dict\"),\n"
    "        user_noise_model=locals().get(\"user_noise_model_obj\"), code_name=code_name)\n"
    "\n")


def patch_p6_wiring(s):
    return _insert_before_once(r"^    # Create test generator[ \t]*$", _WIRING_BLOCK, s, "P4h/P5h")


def patch_p6_train_epoch(s):
    # signature: three new keyword arguments with neutral defaults (NVIDIA behaviour when unused)
    s = _sub_once(r"^(    profile_generator_subphases=False,\n)(\):\n    \"\"\"Training epoch using the configured on-the-fly"
                  r" data generator\.\"\"\"\n)",
                  r"\1    p6_start_step=0,  # PATCH P6R\n    p6_hook=None,  # PATCH P6R\n    p6_loss0=0.0,  # PATCH P6R\n\2",
                  s, "P6R-sig")
    s = _sub_once(r"^(    )epoch_total_loss = 0\.0[ \t]*$",
                  r"\1epoch_total_loss = float(p6_loss0)  # PATCH P6R (0.0 unless resumed mid-epoch)", s, "P6R-loss0")
    s = _sub_once(r"^(    )global_step_for_gen = cumulative_steps_before_epoch[ \t]*$",
                  r"\1global_step_for_gen = cumulative_steps_before_epoch + int(p6_start_step)  # PATCH P6R", s,
                  "P6R-firstgen")
    s = _sub_once(r"^(        )for step in range\(steps_per_epoch\):[ \t]*$",
                  r"\1for step in range(int(p6_start_step), steps_per_epoch):  # PATCH P6R", s, "P6R-range")
    hook = ("            # PATCH P6R: checkpoint hook right after an optimizer update (all ranks, same steps)\n"
            "            if p6_hook is not None and should_update:\n"
            "                p6_hook(epoch=epoch_number, next_step=step + 1, steps_per_epoch=steps_per_epoch,\n"
            "                        global_step=global_step, cum_before=cumulative_steps_before_epoch,\n"
            "                        loss_sum=epoch_total_loss, skipped=optimizer_step_skipped,\n"
            "                        accumulate_steps=accumulate_steps)\n"
            "\n")
    return _insert_before_once(r"^            # Get the next batch: from the prefetch worker \(eager generation\) or[ \t]*$",
                               hook, s, "P6R-hook")


_RESTORE_BLOCK = (
    "    # PATCH P6R (preregistration): exact resume from our own checkpoint (restored LAST, after every\n"
    "    # generator construction and NVIDIA's own load, so nothing can reseed or overwrite it afterwards)\n"
    "    import p6_resume as _p6r\n"
    "    _p6_ctl = _p6r.Controller(dist=dist, base_model=base_model, ema_model=ema_model, optimizer=optimizer,\n"
    "                              scheduler=scheduler, scaler=scaler, train_generator=train_generator,\n"
    "                              val_generator=val_generator, cfg=cfg,\n"
    "                              use_channels_last_3d=use_channels_last_3d,\n"
    "                              best_vloss=best_vloss, epochs_since_best=epochs_since_best)\n"
    "    _p6_state = _p6_ctl.restore()\n"
    "    if _p6_state is not None:\n"
    "        init_epoch = int(_p6_state[\"epoch\"])\n"
    "        global_step = int(_p6_state[\"global_step\"])\n"
    "        best_vloss = float(_p6_state[\"best_vloss\"])\n"
    "        epochs_since_best = int(_p6_state[\"epochs_since_best\"])\n"
    "\n")


def patch_p6_main_loop(s):
    s = _insert_before_once(r"^    epoch_times = \[\][ \t]*$", _RESTORE_BLOCK, s, "P6R-restore")
    s = _sub_once(r"^(        if epoch == init_epoch:\n            )cumulative_steps = 0[ \t]*$",
                  r"\1cumulative_steps = _p6_ctl.cum_before_start()  # PATCH P6R (NVIDIA: 0)", s, "P6R-cum")
    s = _sub_once(r"^(            generator=train_generator,\n)(            steps_per_epoch=steps_per_epoch,\n)",
                  r"\1            p6_start_step=_p6_ctl.start_step_for(epoch),  # PATCH P6R\n"
                  r"            p6_hook=_p6_ctl.hook,  # PATCH P6R\n"
                  r"            p6_loss0=_p6_ctl.loss0_for(epoch),  # PATCH P6R\n\2", s, "P6R-call")
    # final record BEFORE NVIDIA's own end-of-run LER check (not used by the study): a crash there (a segmentation
    # fault has been seen at its end at world size 1) cannot lose a finished run
    s = _insert_before_once(r"^        # Compute LER and syndrome density if enabled[ \t]*$",
                            "        # PATCH P6R: final record before NVIDIA's end-of-run LER check\n"
                            "        if epoch == cfg.train.epochs - 1:\n"
                            "            _p6_ctl.finish(global_step=global_step, last_vloss=avg_vloss)\n"
                            "\n", s, "P6R-earlyfinish")
    s = _insert_before_once(r"^        # Save periodic checkpoint[ \t]*$",
                            "        _p6_ctl.note_epoch_end(epoch=epoch, best_vloss=best_vloss,  # PATCH P6R\n"
                            "                               epochs_since_best=epochs_since_best)\n", s, "P6R-epochend")
    return _insert_before_once(r"^    for generator in \(train_generator, val_generator\):[ \t]*$",
                               "    # PATCH P6R: final checkpoint, final EMA/training weights, fixed metric, records\n"
                               "    _p6_ctl.finish(global_step=global_step, last_vloss=locals().get(\"avg_vloss\"))\n"
                               "\n", s, "P6R-finish")


def patch_train_p6(s):
    for fn in (patch_p6_determinism, patch_p6_wiring, patch_p6_train_epoch, patch_p6_main_loop):
        s = fn(s)
    return s


# ------------------------------------------------------------------------------------------------ P7 (shared GPU)
# P7: world size 2 as TWO RANKS SHARING ONE GPU, only when P6_SHARED_GPU=1.
#   * distributed.py: backend gloo instead of nccl; the physical device is cuda:(local_rank % device_count), set
#     with torch.cuda.set_device and used as dist.device; dist.rank and dist.local_rank stay the LOGICAL ranks 0/1.
#   * train.py: the surface generators get device=dist.device; their rank / global_rank arguments are untouched
#     (logical), so each rank's data stream is the one a true two-GPU run draws (P2h seeds by base/global_rank/offset/
#     step; QCDataGeneratorTorch would otherwise place itself on cuda:<rank>, which does not exist).  DDP gets
#     device_ids=[physical index].  The four ReduceOp.AVG all-reduces (epoch losses, SDR, LER) become SUM / world
#     size, because gloo has no AVG.  The gradient all-reduce of DDP is a SUM in both backends.
#   With P6_SHARED_GPU unset or 0 every changed line takes NVIDIA's original branch (same calls, same arguments).
_P7_ON = 'os.environ.get("P6_SHARED_GPU", "0") == "1"'


def patch_p7_distributed(s):
    if "PATCH P7" in s:
        raise ValueError("patch P7: already applied")
    s = _sub_once(r'^(        )backend = "nccl" if torch\.cuda\.is_available\(\) else "gloo"[ \t]*$',
                  r'\g<0>\n\1if %s:  # PATCH P7: two ranks share one GPU -> gloo\n'
                  r'\1    backend = "gloo"\n'
                  r'\1    torch.cuda.set_device(local_rank %% torch.cuda.device_count())' % _P7_ON, s, "P7-backend")
    return _sub_once(r'^(            )self\.device = torch\.device\("cuda", local_rank\)[ \t]*$',
                     r'\g<0>\n\1if %s:  # PATCH P7: physical device of a logical rank\n'
                     r'\1    self.device = torch.device("cuda", local_rank %% torch.cuda.device_count())' % _P7_ON,
                     s, "P7-device")


_P7_AVG = (
    "def _p7_all_reduce_avg(t):\n"
    "    \"\"\"PATCH P7: ReduceOp.AVG (NVIDIA) or, on the gloo shared-GPU runs, SUM / world size (gloo has no AVG).\"\"\"\n"
    "    if %s:\n"
    "        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)\n"
    "        t.div_(torch.distributed.get_world_size())\n"
    "    else:\n"
    "        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)\n"
    "\n\n" % _P7_ON)


def patch_p7_train(s):
    if "PATCH P7" in s:
        raise ValueError("patch P7: already applied")
    s, n = re.subn(r"torch\.distributed\.all_reduce\((\w+), op=torch\.distributed\.ReduceOp\.AVG\)",
                   r"_p7_all_reduce_avg(\1)  # PATCH P7", s)
    if n != 4:
        raise ValueError("patch P7-avg: %d ReduceOp.AVG all-reduces, expected 4" % n)
    s = _insert_before_once(r"^def _sync_cuda_if_needed\(device=None\):[ \t]*$", _P7_AVG, s, "P7-avg-helper")
    s = _sub_once(r"^(            )device_ids=\[dist\.local_rank\],[ \t]*$",
                  r"\1device_ids=[(dist.device.index if %s else dist.local_rank)],  # PATCH P7" % _P7_ON,
                  s, "P7-ddp")
    return _insert_before_once(r"^            train_generator = QCDataGeneratorTorch\([ \t]*$",
                               "            if %s:  # PATCH P7: generators on the shared physical GPU;\n"
                               "                _gen_torch_common[\"device\"] = dist.device  # rank args stay logical\n"
                               % _P7_ON, s, "P7-gen-device")


# ------------------------------------------------------------------------------------------------ P8 / P9 (variants)
# P8 (A3L2SP) and P9 (A3PCT), the anti-forgetting variants of the preregistration (Section 4.6), with the
# hyper-parameters fixed before any model exists.  train_epoch gets one more keyword argument,
# p6_extra_loss (default None = NVIDIA's loss unchanged); when the run's arm is a variant, p6_resume.Controller
# supplies the extra term, added to the micro-batch loss right after NVIDIA's BCE and before the backward pass:
#   P8  L2-SP (Li et al. 2018): + lambda * B * sum_j (theta_j - theta0_j)^2, lambda = 0.01, theta0 = released weights,
#       all parameters; the factor B (micro-batch size) makes it lambda * ||theta - theta0||^2 per update after NVIDIA
#       divides the gradients by the number of samples of the update;
#   P9  focal distillation (Yan et al. 2021): + sum over output elements of
#       alpha * (1 + beta * 1[A0 element correct]) * BCE(sigmoid(student logit), sigmoid(A0 logit)), alpha 1, beta 5;
#       "A0 element correct" = the released model's decision (logit >= 0) equals the target element.
def patch_p89_train(s):
    if "PATCH P8/P9" in s:
        raise ValueError("patch P8/P9: already applied")
    s = _sub_once(r"^(    p6_loss0=0\.0,  # PATCH P6R\n)", r"\1    p6_extra_loss=None,  # PATCH P8/P9\n", s, "P89-sig")
    s = _sub_once(r"^(                loss = loss_fn\(outputs, trainY\)\n)(\n            scaler\.scale\(loss\)\.backward\(\)\n)",
                  r"\1            if p6_extra_loss is not None:  # PATCH P8/P9 (variants A3L2SP / A3PCT)\n"
                  r"                loss = loss + p6_extra_loss(outputs=outputs, trainX=trainX, trainY=trainY)\n\2",
                  s, "P89-loss")
    return _sub_once(r"^(            p6_loss0=_p6_ctl\.loss0_for\(epoch\),  # PATCH P6R\n)",
                     r"\1            p6_extra_loss=_p6_ctl.extra_loss,  # PATCH P8/P9\n", s, "P89-call")


# ------------------------------------------------------------------------------------------------ application
STUDY_P6 = (("code/workflows/config_validator.py", patch_feas_validator),
            ("code/training/train.py", patch_train_p6),
            ("code/training/train.py", patch_p7_train),
            ("code/training/train.py", patch_p89_train),
            ("code/training/distributed.py", patch_p7_distributed))
FEAS_ONLY = (("code/workflows/config_validator.py", patch_feas_validator_t4ref),)


def _apply(repo, patches):
    diffs = []
    for rel, fn in patches:
        path = os.path.join(repo, rel)
        with open(path, encoding="utf-8") as fh:
            old = fh.read()
        new = fn(old)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(new)
        diffs.append("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                  fromfile="a/" + rel, tofile="b/" + rel, n=2)))
    return "\n".join(diffs)


def apply_study(repo, nvidia_patches_module):
    """The study's full patch set, in order: P1, P2h, P3 (registered nvidia_patches.apply_all), then F1/F2 and
    P4h/P4v/P5h/P6R.  Returns the concatenated unified diff (its sha256 goes into every run record and into the
    checkpoint fingerprint, so a run can never resume on differently patched code)."""
    d1 = nvidia_patches_module.apply_all(repo)
    d2 = _apply(repo, STUDY_P6)
    return d1 + "\n" + d2


def apply_feasibility_only(repo):
    """Exactly the code of the Kaggle T4 feasibility measurement (preregistration Section 9, item 1): F1/F2 only; base seed random, NVIDIA's batch schedule."""
    return _apply(repo, FEAS_ONLY)
