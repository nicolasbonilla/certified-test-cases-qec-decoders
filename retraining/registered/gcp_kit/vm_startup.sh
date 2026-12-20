#!/bin/bash
# gcp_kit/vm_startup.sh -- runs as root at every boot of a p6 job VM (metadata key startup-script).
# Pulls code/data from the private bucket, restores the last checkpoint, runs the job, syncs
# checkpoints every p6-ckpt-min minutes, uploads small results, then DELETES the VM itself.
# No internet needed: Cloud Storage is reached through Private Google Access.
# Docs: https://docs.cloud.google.com/compute/docs/instances/startup-scripts/linux
#       https://docs.cloud.google.com/compute/docs/instances/create-use-spot (preemption detection)
#
# Bucket layout (prepared by the author, see README_EN.md):
#   code/p6_code.tar.gz            our code (eval_programs, patches, trainer)
#   wheels/*.whl                   extra Python packages (stim, pymatching, ...) for offline pip
#   data/...                       inputs shared by jobs
#   jobs/<JOB>/job.sh              what this job runs (must resume from $CKPT_DIR)
#   jobs/<JOB>/ckpt/  out/  status/   written by this script
set -uo pipefail
MD=http://metadata.google.internal/computeMetadata/v1
md() { curl -sf -H "Metadata-Flavor: Google" "$MD/$1"; }

JOB="$(md instance/attributes/p6-job)"
ATT="$(md instance/attributes/p6-attempt)"
BUCKET="$(md instance/attributes/p6-bucket)"
SYNC_MIN="$(md instance/attributes/p6-ckpt-min || echo 10)"
PROV="$(md instance/attributes/p6-prov || echo spot)"
NAME="$(md instance/name)"
ZONE="$(md instance/zone | awk -F/ '{print $NF}')"
[ -n "$JOB" ] && [ -n "$BUCKET" ] || { echo "p6: metadata missing"; shutdown -h now; exit 1; }

W=/work; G="gs://$BUCKET/jobs/$JOB"
mkdir -p "$W"/{code,data,ckpt,out,wheels}
exec > >(tee -a "$W/out/vm_attempt${ATT}.log") 2>&1
echo "p6: start job=$JOB attempt=$ATT vm=$NAME zone=$ZONE $(date -u +%FT%TZ)"

sync_up() {  # sync_up [timeout_s]
  timeout "${1:-600}" gcloud storage rsync -r "$W/ckpt" "$G/ckpt" --quiet || true
  timeout "${1:-600}" gcloud storage rsync -r "$W/out" "$G/out" --quiet || true
}
mark() { echo "$1 $(date -u +%FT%TZ) attempt=$ATT vm=$NAME" | gcloud storage cp - "$G/status/attempt-$ATT.txt" --quiet || true; }
finish() {  # finish OUTCOME
  sync_up 900; mark "$1"
  [ "$1" = "done" ] && { echo done | gcloud storage cp - "$G/status/DONE" --quiet || true; }
  echo "p6: $1, deleting myself"
  gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || shutdown -h now
  sleep 120; shutdown -h now
}

# A job already finished in an earlier attempt is never run twice.
if gcloud storage ls "$G/status/DONE" >/dev/null 2>&1; then finish done; exit 0; fi
mark running

# Inputs
gcloud storage cp "gs://$BUCKET/code/p6_code.tar.gz" "$W/" --quiet && tar -xzf "$W/p6_code.tar.gz" -C "$W/code" \
  || { mark failed-input; finish failed; exit 1; }
gcloud storage cp "$G/job.sh" "$W/job.sh" --quiet || { mark failed-input; finish failed; exit 1; }
gcloud storage rsync -r "gs://$BUCKET/wheels" "$W/wheels" --quiet || true
gcloud storage rsync -r "gs://$BUCKET/data" "$W/data" --quiet || true
if [ "$PROV" = standard ] && [[ "$JOB" =~ ^train- ]]; then   # without a resume-gate PASS a study
  echo "p6: standard VM: training restarts from the released weights (no checkpoint pulled)"   # run is never resumed
else
  gcloud storage rsync -r "$G/ckpt" "$W/ckpt" --quiet || true   # resume point after a preemption
fi
# When wheels/requirements_p6.txt is staged, the job installs the pinned stack itself
# into a venv (gcp_kit/jobs/lib/jobs_lib.sh, p6_setup_python); installing every wheel into the image's python3 here
# would replace the image's torch and could fail the job before job.sh starts. Otherwise any staged wheels are
# installed into the image's python3.
if [ -f "$W/wheels/requirements_p6.txt" ]; then
  echo "p6: pinned wheels staged; job.sh installs them into its own venv"
elif ls "$W"/wheels/*.whl >/dev/null 2>&1; then
  python3 -m pip install --no-index --find-links "$W/wheels" "$W"/wheels/*.whl || { finish failed; exit 1; }
fi
nvidia-smi || { mark failed-gpu; finish failed; exit 1; }

# Background: periodic checkpoint upload, and a last quick upload on preemption.
( while sleep "$((SYNC_MIN * 60))"; do sync_up 600; done ) &
( v="$(curl -sf -H "Metadata-Flavor: Google" "$MD/instance/preempted?wait_for_change=true")"
  [ "$v" = "TRUE" ] && { echo "p6: PREEMPTED"; mark preempted; sync_up 20; } ) &

case "$JOB" in   # venue label of the env record (the run fingerprint takes its own from the job id)
  *-ws2s|*-ws2s-*|ws2shared*) VENUE_ENV=gcp-l4x1-shared ;; train-*) VENUE_ENV=gcp-l4x2 ;; *) VENUE_ENV=gcp-l4x1 ;;
esac
cd "$W/code"
P6_VENUE="$VENUE_ENV" P6_JOB="$JOB" P6_ATTEMPT="$ATT" CKPT_DIR="$W/ckpt" OUT_DIR="$W/out" DATA_DIR="$W/data" CODE_DIR="$W/code" \
  bash "$W/job.sh"
rc=$?
echo "p6: job exit code $rc"
if [ "$rc" -eq 0 ]; then finish done; else finish failed; fi
