#!/bin/bash
# gcp_kit/jobs/speedtest/job.sh -- L4 throughput of NVIDIA's fine-tuning loop, with the SAME settings as the T4
# feasibility measurement (kaggle/notebook_train_feasibility/train_feasibility.py), so that the T4 x2 throughput
# (2,751 samples/s) can be compared with a measured L4 number.  ~10-15 min of GPU.
# Upload as gs://<BUCKET>/jobs/<JOB>/job.sh (stage_inputs.sh --job speedtest-l4:speedtest); launch on g2-standard-24
# (2 x L4) to get both the 1-GPU and the 2-GPU numbers; on g2-standard-8 only the 1-GPU runs happen.
#
# Runs (all from the released weights; checkpoints stay on the VM disk and die with it; nothing is evaluated):
#   t4ref_amp_1gpu   = T4 "main_amp_1gpu":  F1 lr 3e-5, F2 fp16 AMP, TORCH_COMPILE=0, config_public, noise upscaling
#                      skipped (PREDECODER_SKIP_NOISE_UPSCALING=1), 73,728 samples x 2 epochs (per-GPU batch 512 then
#                      2048), val 16,384, test 8,192, LER final only, SDR off, random base seed, cudnn.benchmark on.
#   t4ref_amp_2gpu   = T4 "main_2gpu_amp": the same with GPUS=2 (DDP)          [if 2 GPUs]
#   study_settings   = what a study run will pay: P1, P2h, P3 (batch 2048 from step 0), A1 noise (upscaled 6e-3),
#                      validation at p = 0.003, P6R checkpoints every 10 updates, determinism ON;
#                      245,760 samples (30 updates on 2 GPUs), 1 epoch, all GPUs, seed 1100 (pilot seed).
#   t4ref_fp32_1gpu  = T4 "main_fp32_1gpu" (only if SPEEDTEST_FP32=1; ~5 more minutes)
# Output: $OUT_DIR/speedtest.json (samples/s, GPU name, driver, torch/CUDA/cuDNN, image, settings, ratio to T4).
set -euo pipefail
. "$CODE_DIR/audit/gcp_kit/jobs/lib/jobs_lib.sh"

p6_log "speedtest job $P6_JOB attempt $P6_ATTEMPT"
p6_check_disk 15
p6_verify_inputs
p6_setup_python
p6_env_record "$OUT_DIR/env.json"
NG="$(p6_gpu_count)"
ST="$P6_WORK/speed"; mkdir -p "$ST"
T4REF_SAMPLES=73728

# --- the T4 measurement's code: F1/F2 only ----------------------------------------------------------------------
p6_prepare_repo "$ST/repo_t4ref" t4ref
run_t4ref() {  # name gpus fp16
  local name="$1" g="$2" fp16="$3" ob="$ST/out_$1"
  p6_place_weights "$ob" "$name"
  p6_run_trainer "$name" "$ST/repo_t4ref" "$ob" "$g" "$OUT_DIR/run_$name.log" \
      PREDECODER_SKIP_NOISE_UPSCALING=1 PREDECODER_TRAIN_SAMPLES="$T4REF_SAMPLES" PREDECODER_TRAIN_EPOCHS=2 \
      PREDECODER_VAL_SAMPLES=16384 PREDECODER_TEST_SAMPLES=8192 PREDECODER_LER_FINAL_ONLY=1 PREDECODER_DISABLE_SDR=1 \
      FEAS_LR=3e-5 FEAS_FP16="$fp16"
  "$P6_PY" "$P6_LIB/p6_speed.py" parse --log "$OUT_DIR/run_$name.log" --name "$name" --gpus "$g" \
      --samples-per-epoch "$T4REF_SAMPLES" --rc "$P6_RC" --wall-s "$P6_WALL" --out "$ST/$name.json" \
      --settings "{\"code\": \"t4ref (F1/F2)\", \"fp16_amp\": $([ "$fp16" = 1 ] && echo true || echo false), \"gpus\": $g, \"samples_per_epoch\": $T4REF_SAMPLES, \"epochs\": 2, \"skip_noise_upscaling\": true, \"cudnn_benchmark\": true, \"deterministic\": false}"
}
run_t4ref t4ref_amp_1gpu 1 1
RUNS=("$ST/t4ref_amp_1gpu.json")
if [ "$NG" -ge 2 ]; then run_t4ref t4ref_amp_2gpu 2 1; RUNS+=("$ST/t4ref_amp_2gpu.json"); fi

# --- the study's code and settings (A1, seed 1100, determinism on) ------------------------------------------------
p6_prepare_repo "$ST/repo_study" study
SG="$NG"; [ "$SG" -gt 2 ] && SG=2
STUDY_SAMPLES=$((30 * 2 * 2048 * SG))
"$P6_PY" "$P6_LIB/p6_prepare.py" fingerprint --out "$ST/fp_study.json" arm=A1 seed=1100 purpose=speedtest \
    patch_diff_sha256="$P6_LAST_PATCH_SHA" >/dev/null
p6_place_weights "$ST/out_study" study_settings
p6_run_trainer study_settings "$ST/repo_study" "$ST/out_study" "$SG" "$OUT_DIR/run_study_settings.log" \
    PREDECODER_BASE_SEED=1100 PREDECODER_TRAIN_SAMPLES="$STUDY_SAMPLES" PREDECODER_TRAIN_EPOCHS=1 \
    PREDECODER_TEST_SAMPLES=8192 PREDECODER_LER_FINAL_ONLY=1 PREDECODER_DISABLE_SDR=1 FEAS_LR=3e-5 FEAS_FP16=1 \
    P6_NOISE=nvidia P6_VAL_NOISE=config P6_DETERMINISTIC=1 P6_DET_WARN_ONLY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    P6_CKPT_DIR="$ST/ckpt_study" P6_OUT_DIR="$ST/p6out_study" P6_CKPT_EVERY_UPDATES=10 \
    P6_FINGERPRINT_JSON="$ST/fp_study.json" P6_DATA_PREP="$P6_DATA_PREP" P6_ATTEMPT="$P6_ATTEMPT"
"$P6_PY" "$P6_LIB/p6_speed.py" parse --log "$OUT_DIR/run_study_settings.log" --name study_settings --gpus "$SG" \
    --samples-per-epoch "$STUDY_SAMPLES" --rc "$P6_RC" --wall-s "$P6_WALL" --out "$ST/study_settings.json" \
    --settings "{\"code\": \"study (P1,P2h,P3,F1,F2,P4v,P6R)\", \"arm\": \"A1\", \"seed\": 1100, \"fp16_amp\": true, \"gpus\": $SG, \"deterministic\": true, \"ckpt_every_updates\": 10}"
RUNS+=("$ST/study_settings.json")
cp "$ST"/p6out_study/*.jsonl "$ST"/p6out_study/nondeterminism_rank*.txt "$OUT_DIR/" 2>/dev/null || true
[ -f "$ST/p6out_study/FINAL.json" ] && cp "$ST/p6out_study/FINAL.json" "$OUT_DIR/study_settings_FINAL.json"

if [ "${SPEEDTEST_FP32:-0}" = "1" ]; then run_t4ref t4ref_fp32_1gpu 1 0; RUNS+=("$ST/t4ref_fp32_1gpu.json"); fi

"$P6_PY" "$P6_LIB/p6_speed.py" summarize --runs "${RUNS[@]}" --env "$OUT_DIR/env.json" --out "$OUT_DIR/speedtest.json"
p6_hash_outputs
p6_log "speedtest done: $OUT_DIR/speedtest.json"
