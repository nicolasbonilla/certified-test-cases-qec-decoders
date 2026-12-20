#!/bin/bash
# gcp_kit/jobs/train/job.sh -- one training run of the study (arm, seed, f) with exact resume.
# The job id carries the parameters (upload with stage_inputs.sh --job <id>:train; sections = preregistration):
#     train-a1-s1101              arm A1, seed 1101            (A1, A2: no fixed examples)
#     train-a3-s1100-f1           arm A3, seed 1100, f = 1 %   (A3, A4, A5: f in {1, 5} %, Section 4.3)
#     train-a3l2sp-s1101-f5       variant A3L2SP (P8); train-a3pct-... variant A3PCT (P9): seeds 1101-1103 only
#     ...-ws2s                    world size 2 as two ranks sharing one GPU (P7, the Google Cloud study venue)
#     ...-rep                     a cross-venue run (Section 8.8), on the venue other than the study venue
# World size 2 always (Section 4.4): 2 GPUs, or one GPU shared by two ranks (-ws2s, g2-standard-8).  A preempted run is
# relaunched with the next --attempt; it continues from the newest valid checkpoint in $CKPT_DIR (restored from the
# bucket by vm_startup.sh).  Which runs may be launched, where and on which VM type is checked at launch time by
# gcp_kit/study_gates.py (registration, venue, f, resume gate).
#
# Fixed here (as registered, preregistration Section 4.4): N = 2x10^7 samples in ONE epoch
# (PREDECODER_TRAIN_SAMPLES=20000000: floor(2e7 / (2048 x 2)) = 4,882 micro-batches per GPU = 2,441 optimizer updates,
# 19,996,672 samples); lr 3e-5 (F1); fp16 AMP (F2); torch.compile off; noise upscaling ON (A1/A4 at 6e-3, the mix
# for A2/A3/A5 by noise_mix.py); validation (NVIDIA's 65,536 samples) at the config noise p = 0.003 for every arm;
# NVIDIA's final LER on 8,192 samples (not used by the study); determinism ON; a checkpoint every 200 micro-batches
# (100 update attempts, skipped fp16 updates included) and at the end of the epoch.
set -euo pipefail
. "$CODE_DIR/audit/gcp_kit/jobs/lib/jobs_lib.sh"

N_SAMPLES="${P6_N_SAMPLES:-20000000}"
EVERY="${P6_CKPT_EVERY_UPDATES:-100}"
ARM="${P6_ARM:-}"; SEED="${P6_SEED:-}"; FRAC="${P6_FRAC:-}"
# P7: a job id ending in -ws2s = world size 2 as two ranks sharing one GPU (gloo), for a 1-GPU VM (g2-standard-8)
if [[ "$P6_JOB" =~ -ws2s(-rep)?$ ]]; then export P6_SHARED_GPU=1; fi
if [ -z "$ARM" ]; then
  [[ "$P6_JOB" =~ ^train-a(1|2|3|4|5|3l2sp|3pct)-s(1[0-9]{3})(-f([0-9]+))?(-ws2s)?(-rep)?$ ]]     || p6_die "job id $P6_JOB is not train-a<1-5|3l2sp|3pct>-s<seed>[-f<pct>][-ws2s][-rep]"
  ARM="A$(echo "${BASH_REMATCH[1]}" | tr a-z A-Z)"; SEED="${BASH_REMATCH[2]}"; PCT="${BASH_REMATCH[4]:-0}"
  FRAC="$(awk -v p="$PCT" 'BEGIN{printf "%.4f", p / 100}')"
fi
case "$SEED" in 1100|1101|1102|1103|1104|1105|1106) ;; *) p6_die "seed $SEED is not a study seed (1100 pilot, 1101-1106)";; esac
case "$ARM" in
  A1|A2) [ "$(awk -v f="$FRAC" 'BEGIN{print (f == 0)}')" = 1 ] || p6_die "$ARM takes no fixed examples (f=$FRAC)" ;;
  A3|A4|A5|A3L2SP|A3PCT) case "$FRAC" in 0.0100|0.0500|0.01|0.05) ;; *) p6_die "$ARM needs f = 1 % or 5 % (preregistration Section 4.3), got $FRAC";; esac ;;
  *) p6_die "unknown arm $ARM" ;;
esac
VARIANT=""
case "$ARM" in A3L2SP) VARIANT=l2sp ;; A3PCT) VARIANT=pct ;; esac
if [ -n "$VARIANT" ]; then case "$SEED" in 1101|1102|1103) ;; *) p6_die "variants run on seeds 1101-1103 only";; esac; fi
if [ "$SEED" = 1100 ]; then case "$ARM" in A1|A2|A3) ;; *) p6_die "the pilot (seed 1100) is A1, A2, A3 only";; esac; fi
case "$ARM" in A1|A4) NOISE=nvidia ;; *) NOISE=mix ;; esac
p6_log "train job $P6_JOB attempt $P6_ATTEMPT: arm $ARM seed $SEED f $FRAC noise $NOISE N $N_SAMPLES"

if [ "${P6_SHARED_GPU:-0}" = 1 ]; then VENUE="${P6_VENUE:-gcp-l4x1-shared}"; BACKEND=gloo
else VENUE="${P6_VENUE:-gcp-l4x2}"; BACKEND=nccl; fi
VERIFY=(--arm "$ARM" --seed "$SEED" --frac "$FRAC" --n-samples "$N_SAMPLES" --venue "$VENUE")
if [ -f "$CKPT_DIR/final/FINAL.json" ] && "${P6_PY:-python3}" "$CODE_DIR/audit/gcp_kit/jobs/lib/p6_verify_final.py"      "$CKPT_DIR/final" "${VERIFY[@]}" --out "$OUT_DIR/verify_final.json"; then
  p6_log "this run already finished (final record verified) in an earlier attempt; nothing to do"
  cp "$CKPT_DIR/final/FINAL.json" "$OUT_DIR/FINAL.json"; p6_hash_outputs; exit 0
fi

p6_check_disk 15
p6_verify_inputs
p6_setup_python
p6_env_record "$OUT_DIR/env_attempt${P6_ATTEMPT}.json"
NG="$(p6_gpu_count)"
if [ "${P6_SHARED_GPU:-0}" = 1 ]; then         # P7: two logical ranks (world size 2) on one physical GPU
  [ "$NG" -ge 1 ] || p6_die "no GPU visible"
  p6_log "P6_SHARED_GPU=1: world size 2 as two ranks on one GPU (gloo); the VM has $NG GPU(s)"
  NG=2
fi
[ "$NG" = 2 ] || [ "${P6_ALLOW_WORLD1:-0}" = 1 ] || p6_die "the study needs 2 GPUs per run (world size 2); this VM has $NG"
[ "$NG" -le 2 ] || NG=2

TW="$P6_WORK/train"; mkdir -p "$TW"
p6_prepare_repo "$TW/repo_a${P6_ATTEMPT}" study

POOL_ENV=()
if [ "$ARM" != A1 ] && [ "$ARM" != A2 ]; then   # A3, A4, A5 and the variants (A3's data)
  "$P6_PY" "$P6_LIB/p6_prepare.py" pool --arm "$ARM" --split "$DATA_DIR/p6/split_d9_v2.json" \
      --certified-npz "$DATA_DIR/p6/nvidia_targets_certified_d9_v2.npz" \
      --controls-npz "$DATA_DIR/p6/nvidia_targets_a5v3_controls_d9.npz" \
      --controls-json "$DATA_DIR/p6/a5v3_controls_d9.json" --out "$TW/pool_$ARM.npz" \
      | grep '^P6_PREPARE_JSON=' | sed 's/^P6_PREPARE_JSON=//' > "$OUT_DIR/pool_$ARM.json" || true
  grep -q '"ok": true' "$OUT_DIR/pool_$ARM.json" || p6_die "fixed-example pool not built: $(cat "$OUT_DIR/pool_$ARM.json")"
  POOL_SHA="$("$P6_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pool_arrays_sha256"])' "$OUT_DIR/pool_$ARM.json")"
  POOL_ENV=(P6_FIXED_NPZ="$TW/pool_$ARM.npz" P6_FIXED_FRAC="$FRAC")
else
  POOL_SHA=none
fi

"$P6_PY" "$P6_LIB/p6_prepare.py" fingerprint --out "$TW/fingerprint.json" \
    arm="$ARM" seed="$SEED" frac="$FRAC" noise="$NOISE" n_samples="$N_SAMPLES" epochs=1 \
    patch_diff_sha256="$P6_LAST_PATCH_SHA" pool_arrays_sha256="$POOL_SHA" \
    code_manifest_sha256="$(sha256sum "$CODE_DIR/STAGE_MANIFEST.sha256" | cut -c1-64)" \
    data_manifest_sha256="$(sha256sum "$DATA_DIR/DATA_MANIFEST.sha256" | cut -c1-64)" \
    python_stack="$(p6_stack_id)" venue="$VENUE" shared_gpu="${P6_SHARED_GPU:-0}" backend="$BACKEND" \
    > "$OUT_DIR/fingerprint_attempt${P6_ATTEMPT}.json"

EXP="p6_${ARM}_s${SEED}"
NVOUT="$TW/nvout_a${P6_ATTEMPT}"         # NVIDIA's own outputs (scratch; its epoch checkpoints are never read back)
p6_place_weights "$NVOUT" "$EXP"
p6_run_trainer "$EXP" "$TW/repo_a${P6_ATTEMPT}" "$NVOUT" "$NG" "$OUT_DIR/train_attempt${P6_ATTEMPT}.log" \
    PREDECODER_BASE_SEED="$SEED" PREDECODER_TRAIN_SAMPLES="$N_SAMPLES" PREDECODER_TRAIN_EPOCHS=1 \
    PREDECODER_TEST_SAMPLES=8192 PREDECODER_LER_FINAL_ONLY=1 PREDECODER_DISABLE_SDR=1 FEAS_LR=3e-5 FEAS_FP16=1 \
    P6_NOISE="$NOISE" P6_VAL_NOISE=config "${POOL_ENV[@]}" \
    P6_DETERMINISTIC=1 P6_DET_WARN_ONLY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    P6_CKPT_DIR="$CKPT_DIR" P6_OUT_DIR="$OUT_DIR" P6_CKPT_EVERY_UPDATES="$EVERY" \
    P6_FINGERPRINT_JSON="$TW/fingerprint.json" P6_DATA_PREP="$P6_DATA_PREP" P6_ATTEMPT="$P6_ATTEMPT" \
    P6_VARIANT="$VARIANT" P6_A0_PT="$NVOUT/$EXP/models/PreDecoderModelMemory_v1.0.0.pt"

# DONE = the final record verifies (files and hashes, identity, step count, validation BCE), WHATEVER the trainer's
# exit code: the record is written before NVIDIA's own end-of-run LER check, which may crash (a segmentation fault has been seen there).
if "$P6_PY" "$P6_LIB/p6_verify_final.py" "$CKPT_DIR/final" "${VERIFY[@]}" --out "$OUT_DIR/verify_final.json"; then
  printf '{"status": "DONE", "trainer_exit_code": %s, "attempt": "%s"}
' "$P6_RC" "$P6_ATTEMPT"       > "$OUT_DIR/STATUS_attempt${P6_ATTEMPT}.json"
  [ "$P6_RC" -eq 0 ] || p6_log "NOTE: trainer exit code $P6_RC AFTER the verified final record (NVIDIA's end-of-run LER step)"
  p6_hash_outputs
  p6_log "run finished: final weights in $CKPT_DIR/final/, record in $OUT_DIR/FINAL.json"
  exit 0
fi
p6_hash_outputs
p6_die "trainer exit code $P6_RC and no verified final record (see $OUT_DIR/verify_final.json and train_attempt${P6_ATTEMPT}.log)"
