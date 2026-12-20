#!/bin/bash
# gcp_kit/vm_shutdown.sh -- best-effort last checkpoint upload (metadata key shutdown-script).
# On Spot preemption the guest gets only ~30 s; this may not finish, which is why vm_startup.sh
# also uploads checkpoints every p6-ckpt-min minutes. Docs:
#   https://docs.cloud.google.com/compute/docs/shutdownscript
#   https://docs.cloud.google.com/compute/docs/instances/spot
MD=http://metadata.google.internal/computeMetadata/v1
md() { curl -sf -H "Metadata-Flavor: Google" "$MD/$1"; }
JOB="$(md instance/attributes/p6-job)"; BUCKET="$(md instance/attributes/p6-bucket)"
[ -n "$JOB" ] && [ -d /work/ckpt ] || exit 0
timeout 20 gcloud storage rsync -r /work/ckpt "gs://$BUCKET/jobs/$JOB/ckpt" --quiet || true
