#!/bin/bash
# gcp_kit/job_template.sh -- copy to gs://<BUCKET>/jobs/<JOB>/job.sh and edit the command.
# Runs inside the VM from $CODE_DIR. Contract with vm_startup.sh:
#   * resume from $CKPT_DIR if it holds a checkpoint (it is restored after a preemption);
#   * write checkpoints as *.ckpt into $CKPT_DIR (uploaded every p6-ckpt-min minutes);
#   * write SMALL results (json, csv, hashes, logs) into $OUT_DIR (uploaded; kept);
#   * exit 0 only when the job is completely finished (then status/DONE is written).
# Env: P6_JOB P6_ATTEMPT CKPT_DIR OUT_DIR DATA_DIR CODE_DIR. No internet unless USE_NAT=1.
set -euo pipefail
echo "job $P6_JOB attempt $P6_ATTEMPT on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd,)"

# Example (replace): the program must accept a resume directory.
# python3 eval_programs/e2_ler_fast.py --resume-dir "$CKPT_DIR" --out "$OUT_DIR/e2.json" ...

# Integrity record for the paper: hashes of what was produced.
( cd "$OUT_DIR" && sha256sum -- * > "SHA256SUMS_attempt${P6_ATTEMPT}.txt" ) || true
