#!/bin/bash
# gcp_kit/jobs/resume_test/job.sh -- THE RESUME GATE (preregistration Section 8.4).
# Same arm, seed and code as a study run, WORLD SIZE 2 (two GPUs with NCCL, or on a 1-GPU VM two ranks
# sharing the GPU with gloo = the Google Cloud study venue, patch P7), short (N_UPD update attempts):
#   A   uninterrupted run
#   A2  uninterrupted run again (if A2 != A the training itself is not bitwise reproducible: resume cannot be exact)
#   B   the same run, SIGKILLed TWICE (whole process tree, no clean shutdown, like a Spot preemption): about 1/3 and
#       2/3 of the way, each time at least 5 update attempts after the last checkpoint (so those steps are recomputed
#       after the restart), and relaunched exactly as a new attempt would be; it ends at N_UPD.
# Verdict (p6_compare.py -> $OUT_DIR/resume_test.json): PASS only if B == A == A2 bit for bit (training and EMA
# weights by SHA-256 of the tensors, Lion state, NVIDIA's final validation BCE, and a fixed metric = BCE + logits hash
# of the EMA model on one fixed batch of the p = 0.003 validation stream).  On FAIL it reports the max absolute
# weight difference, the tensor, the first diverging micro-step and every op PyTorch flags as non-deterministic.
# PASS also requires two resume events below the end and both kills done; the ops PyTorch flags as non-deterministic
# are listed in the verdict.  PASS -> a record gs://<bucket>/gate/RESUME_GATE_PASS_<shared|nccl>.json (code manifest,
# image, driver) that run_job.sh requires before any Spot training; FAIL -> training on standard VMs.
# Default arm A3 (noise mix + fixed certified examples: every code path of the study), seed 1100 (pilot seed), f 5 %.
# The models are discarded (VM disk); only hashes and small JSON files leave the VM.
set -euo pipefail
. "$CODE_DIR/audit/gcp_kit/jobs/lib/jobs_lib.sh"
p6_trap_errors

ARM="${RT_ARM:-A3}"; SEED="${RT_SEED:-1100}"; FRAC="${RT_FRAC:-0.05}"
N_UPD="${RT_UPDATES:-36}"; EVERY="${RT_EVERY:-7}"; KOFF=5   # kills KOFF update attempts after a checkpoint
case "$ARM" in A1|A4) NOISE=nvidia ;; *) NOISE=mix ;; esac

p6_log "resume gate $P6_JOB attempt $P6_ATTEMPT: arm $ARM seed $SEED f $FRAC, $N_UPD updates, checkpoint every $EVERY"
p6_check_disk 15
p6_verify_inputs
p6_setup_python
p6_env_record "$OUT_DIR/env.json"
NG="$(p6_gpu_count)"; [ "$NG" -le 2 ] || NG=2
[ "$NG" -ge 2 ] || export P6_SHARED_GPU=1        # a 1-GPU VM: the study venue (two ranks share the GPU, P7)
if [ "${P6_SHARED_GPU:-0}" = 1 ]; then          # P7: world size 2 as two ranks on one GPU (gloo)
  BACKEND=gloo; GMODE=shared; p6_log "P6_SHARED_GPU=1: two ranks share one GPU (gloo)"
else BACKEND=nccl; GMODE=nccl; fi
NG=2                                            # the gate always runs at the study's world size 2

RT="$P6_WORK/rt_a${P6_ATTEMPT}"; mkdir -p "$RT"
copy_runs() {  # every run's logs (stdout+stderr), events, trace, checkpoint list, batch hashes -> OUT_DIR (idempotent)
  local r
  for r in A A2 B; do
    [ -d "$RT/$r/out" ] || continue
    mkdir -p "$OUT_DIR/run_$r"; cp -r "$RT/$r/out/." "$OUT_DIR/run_$r/" 2>/dev/null || true
    cp "$RT/$r/ckpt/final/FINAL.json" "$OUT_DIR/run_$r/FINAL.json" 2>/dev/null || true
    ls -l "$RT/$r/ckpt" > "$OUT_DIR/run_$r/ckpt_listing.txt" 2>/dev/null || true
  done
}
on_exit() {  # also on an early stop: copy what exists and stop a trainer still running in the background
  local rc=$?
  copy_runs
  if [ -n "${P6_RUN_TAG:-}" ]; then p6_kill_run "$P6_RUN_TAG" || true; fi
  [ "$rc" = 0 ] || p6_log "resume gate STOPPED with exit code $rc; run outputs copied to $OUT_DIR/run_*"
}
trap on_exit EXIT
p6_prepare_repo "$RT/repo" study
POOL_ENV=(); POOL_SHA=none
if [ "$ARM" != A1 ] && [ "$ARM" != A2 ]; then
  "$P6_PY" "$P6_LIB/p6_prepare.py" pool --arm "$ARM" --split "$DATA_DIR/p6/split_d9_v2.json" \
      --certified-npz "$DATA_DIR/p6/nvidia_targets_certified_d9_v2.npz" --out "$RT/pool.npz" \
      | grep '^P6_PREPARE_JSON=' | sed 's/^P6_PREPARE_JSON=//' > "$OUT_DIR/pool.json" || true
  grep -q '"ok": true' "$OUT_DIR/pool.json" || p6_die "pool not built: $(cat "$OUT_DIR/pool.json")"
  POOL_SHA="$("$P6_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pool_arrays_sha256"])' "$OUT_DIR/pool.json")"
  POOL_ENV=(P6_FIXED_NPZ="$RT/pool.npz" P6_FIXED_FRAC="$FRAC")
fi
N_SAMPLES=$((N_UPD * 2 * 2048 * NG))
"$P6_PY" "$P6_LIB/p6_prepare.py" fingerprint --out "$RT/fingerprint.json" arm="$ARM" seed="$SEED" frac="$FRAC" \
    noise="$NOISE" n_samples="$N_SAMPLES" epochs=1 purpose=resume_gate patch_diff_sha256="$P6_LAST_PATCH_SHA" \
    pool_arrays_sha256="$POOL_SHA" shared_gpu="${P6_SHARED_GPU:-0}" backend="$BACKEND" > /dev/null

launch() {  # launch RUN_DIR ATTEMPT_LABEL [extra VAR=VALUE]   (each launch: fresh NVIDIA scratch dir, same ckpt dir)
  local d="$1" att="$2"; shift 2
  local nv="$d/nvout_$att"
  mkdir -p "$d/ckpt" "$d/out"
  p6_place_weights "$nv" rt
  p6_run_trainer rt "$RT/repo" "$nv" "$NG" "$d/out/train_$att.log" \
      PREDECODER_BASE_SEED="$SEED" PREDECODER_TRAIN_SAMPLES="$N_SAMPLES" PREDECODER_TRAIN_EPOCHS=1 \
      PREDECODER_TEST_SAMPLES=8192 PREDECODER_LER_FINAL_ONLY=1 PREDECODER_DISABLE_SDR=1 FEAS_LR=3e-5 FEAS_FP16=1 \
      P6_NOISE="$NOISE" P6_VAL_NOISE=config "${POOL_ENV[@]}" \
      P6_DETERMINISTIC=1 P6_DET_WARN_ONLY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      P6_CKPT_DIR="$d/ckpt" P6_OUT_DIR="$d/out" P6_CKPT_EVERY_UPDATES="$EVERY" \
      P6_FINGERPRINT_JSON="$RT/fingerprint.json" P6_DATA_PREP="$P6_DATA_PREP" P6_ATTEMPT="$att" "$@"
}

# A and A2: uninterrupted
launch "$RT/A" 1;  RC_A=$P6_RC
launch "$RT/A2" 1; RC_A2=$P6_RC

# B: two kills (about 1/3 and 2/3), each >= 5 update attempts after the last checkpoint, then the final relaunch
# Both helpers must never fail: under set -e + pipefail, a failing `tg="$(trace_g)"` would stop the whole gate
# at its first poll, because p6_trace.jsonl does not exist until run B has started training.
ckpt_g() { { ls "$RT/B/out" 2>/dev/null || true; } | sed -n 's/^MARKER_g0*\([0-9][0-9]*\)$/\1/p' | sort -n | tail -1; }
trace_g() { [ -f "$RT/B/out/p6_trace.jsonl" ] || return 0
            { tail -1 "$RT/B/out/p6_trace.jsonl" 2>/dev/null || true; } | sed -n 's/.*"g": \([0-9]*\).*/\1/p'; }
kill_after() {  # kill_after ATTEMPT TARGET_G : launch, wait for the checkpoint >= TARGET_G, then KOFF more updates, kill
  local att="$1" target="$2" cg="" tg="" k=0        # sets KILL_DONE (no subshell: P6_RC must reach the caller)
  P6_NO_WAIT=1 launch "$RT/B" "$att" P6_MARKER_AT_G="$target"
  for _ in $(seq 1 7200); do
    cg="$(ckpt_g)"; tg="$(trace_g)"
    if [ -n "$cg" ] && [ "$cg" -ge "$target" ] && [ -n "$tg" ] && [ "$tg" -ge $((cg + 2 * KOFF)) ]; then
      if [ "$tg" -lt $((cg + EVERY * 2)) ]; then p6_kill_run "$P6_RUN_TAG"; k=1
      else p6_log "B attempt $att: micro-step $tg already past the kill window [$((cg + 2 * KOFF)), $((cg + EVERY * 2)))"; fi
      break
    fi
    kill -0 "$P6_TRAIN_PID" 2>/dev/null || break
    sleep 0.25
  done
  p6_wait_trainer "B-attempt$att" || true
  p6_log "B attempt $att: killed=$k at micro-step ${tg:-?} (checkpoint ${cg:-?})"
  KILL_DONE=$k
}
# checkpoint (in micro-steps) after which kill k happens: the multiple of EVERY nearest to k*N_UPD/3 - KOFF updates;
# defaults N_UPD 36, EVERY 7, KOFF 5: checkpoints at 7 and 21 updates, kills at about 12 (1/3) and 26 (0.72) of 36
ckpt_for() { echo $(( ( (2 * ($1 * N_UPD - 3 * KOFF) + 3 * EVERY) / (6 * EVERY) ) * EVERY * 2 )); }
G1=$(ckpt_for 1); G2=$(ckpt_for 2)
[ "$EVERY" -gt "$KOFF" ] && [ "$G1" -gt 0 ] && [ "$G2" -gt "$G1" ] && [ $((G2 / 2 + EVERY)) -lt "$N_UPD" ] \
  || p6_die "N_UPD=$N_UPD, EVERY=$EVERY, KOFF=$KOFF leave no two kill points below the end"
kill_after 1 "$G1"; K1=$KILL_DONE; RC_B1=$P6_RC
kill_after 2 "$G2"; K2=$KILL_DONE; RC_B2=$P6_RC
launch "$RT/B" 3; RC_B3=$P6_RC
KILLED=$((K1 + K2))
[ "$KILLED" = 2 ] || p6_log "WARNING: only $KILLED of 2 kills happened: the verdict will be INVALID"

copy_runs
set +e
"$P6_PY" "$P6_LIB/p6_compare.py" --a "$RT/A" --a2 "$RT/A2" --b "$RT/B" --out "$OUT_DIR/resume_test.json" \
    --expect-resumes 2 --kills "$KILLED" > "$OUT_DIR/compare_stdout.txt" 2>&1
VERDICT_RC=$?
p6_log "compare exit $VERDICT_RC; last lines:"; tail -20 "$OUT_DIR/compare_stdout.txt" || true
set -e
"$P6_PY" - "$OUT_DIR/resume_test.json" "$RC_A" "$RC_A2" "$RC_B1" "$RC_B2" "$RC_B3" "$KILLED" "$GMODE" "$BACKEND" \
    "$(sha256sum "$CODE_DIR/STAGE_MANIFEST.sha256" | cut -c1-64)" "${P6_IMAGE:-}" "${P6_DRIVER:-}" <<'PY'
import json, sys, time
p = sys.argv[1]
d = json.load(open(p))
d["exit_codes"] = {"A": int(sys.argv[2]), "A2": int(sys.argv[3]), "B_attempt1_killed": int(sys.argv[4]),
                   "B_attempt2_killed": int(sys.argv[5]), "B_attempt3_final": int(sys.argv[6])}
d["B_kills_done"] = int(sys.argv[7])
d.update({"mode": sys.argv[8], "backend": sys.argv[9], "code_manifest_sha256": sys.argv[10], "image": sys.argv[11],
          "driver": sys.argv[12], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
json.dump(d, open(p, "w"), indent=1, sort_keys=True, default=str)
PY
if grep -q '"verdict": "PASS"' "$OUT_DIR/resume_test.json"; then   # the record run_job.sh requires for Spot training
  BK="$(curl -sf --max-time 5 -H 'Metadata-Flavor: Google' \
        http://metadata.google.internal/computeMetadata/v1/instance/attributes/p6-bucket || true)"
  [ -n "$BK" ] && gcloud storage cp "$OUT_DIR/resume_test.json" "gs://$BK/gate/RESUME_GATE_PASS_${GMODE}.json" --quiet \
    && p6_log "resume-gate PASS record written: gs://$BK/gate/RESUME_GATE_PASS_${GMODE}.json"
fi
p6_hash_outputs
p6_log "resume gate verdict file: $OUT_DIR/resume_test.json (compare exit $VERDICT_RC)"
exit 0      # the job itself succeeded; the verdict (PASS / FAIL / INVALID) is in resume_test.json
