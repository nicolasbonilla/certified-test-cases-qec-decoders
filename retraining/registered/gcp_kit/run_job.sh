#!/usr/bin/env bash
# gcp_kit/run_job.sh -- launch ONE attempt of ONE job on ONE Spot VM, after cost_guard allows it.
#
#   ./run_job.sh --job e2-d9-a3-s1101 --attempt 1 --hours 3.5 --watch
#   ./run_job.sh --job ... --attempt 2 --hours 2 --watch          (resume after a preemption)
#   ./run_job.sh --job ... --attempt 1 --watch-only               (follow a VM already launched)
#   PRINT_ONLY=1 ./run_job.sh --job ... --attempt 1 --hours 3.5   (show commands, launch nothing)
# Options: --machine-type (default g2-standard-8 = 1 L4), --accelerator nvidia-tesla-t4:2 (N1 only),
#          --provisioning spot|standard (default spot; study training on Spot only with a resume-gate PASS)
# Every VM uses the PINNED image IMAGE_NAME (study_settings.env). Study training ids (train-*) are refused
# unless study_gates.py allows them (registration, study venue, per-seed lock, f, resume gate for Spot).
#
# Refuses unless: config filled; job.sh in the bucket; job not DONE; fewer than MAX_CONCURRENT_VMS
# p6 VMs; the 97 % billing cap is deployed LIVE (DRY_RUN=false); cost_guard.py check allows it (95 % own stop).
# VM: Spot, DELETE on preemption or time limit, --max-run-duration = estimate x RUNTIME_MARGIN,
# no external IP, Deep Learning VM image, minimal boot disk, labels p6-job / p6-attempt.
# Docs: https://docs.cloud.google.com/compute/docs/instances/create-use-spot
#       https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime
#       https://docs.cloud.google.com/sdk/gcloud/reference/compute/instances/create
#       https://docs.cloud.google.com/deep-learning-vm/docs/images
. "$(cd "$(dirname "$0")" && pwd)/common.sh"

JOB=""; ATT="1"; HOURS=""; MT="g2-standard-8"; ACC=""; WATCH=0; WATCH_ONLY=0; PROV="spot"
while [ $# -gt 0 ]; do
  case "$1" in
    --job) JOB="$2"; shift 2 ;;
    --attempt) ATT="$2"; shift 2 ;;
    --hours) HOURS="$2"; shift 2 ;;
    --machine-type) MT="$2"; shift 2 ;;
    --accelerator) ACC="$2"; shift 2 ;;
    --provisioning) PROV="$2"; shift 2 ;;
    --watch) WATCH=1; shift ;;
    --watch-only) WATCH_ONLY=1; shift ;;
    *) fail "opcion desconocida: $1" ;;
  esac
done
[[ "$JOB" =~ ^[a-z][a-z0-9-]{0,40}$ ]] || fail "--job: minusculas, cifras y guiones (max 41)."
[[ "$ATT" =~ ^[0-9]{1,3}$ ]] || fail "--attempt: un numero."
VM="p6-${JOB}-a${ATT}"
GJ="gs://$BUCKET/jobs/$JOB"
STATE_DIR="$KIT_DIR/.run"; mkdir -p "$STATE_DIR"
require_filled PROJECT_ID BUCKET
check_identity
case "$PROV" in spot|standard) ;; *) fail "--provisioning: spot o standard." ;; esac
LEDGER_ARGS=(--region "$REGION" --machine-type "$MT" --provisioning "$PROV")
[ "$PROV" = standard ] && GUARD_EXTRA=(--allow-standard) || GUARD_EXTRA=()
# Gates for study training runs (train-*): registration, venue, per-seed lock, f, resume gate for Spot
IS_STUDY=0
if [[ "$JOB" =~ ^train- ]] && [ "$WATCH_ONLY" != "1" ]; then
  IS_STUDY=1
  [[ "$JOB" =~ -ws2s($|-) ]] && VENUE=gcp-l4x1-shared || VENUE=gcp-l4x2
  [[ "$JOB" =~ -ws2s($|-) ]] && GMODE=shared || GMODE=nccl
  GPASS="$STATE_DIR/gate_${GMODE}.json"; SMAN=""
  if [ "${PRINT_ONLY:-0}" != "1" ] && [ "$PROV" = spot ]; then
    G storage cat "gs://$BUCKET/gate/RESUME_GATE_PASS_${GMODE}.json" > "$GPASS" 2>/dev/null || rm -f "$GPASS"
    SMAN="$(G storage cat "gs://$BUCKET/code/STAGE_MANIFEST.sha256" 2>/dev/null | sha256sum | cut -c1-64)"
  fi
  "$PY" "$KIT_DIR/study_gates.py" check --job "$JOB" --venue "$VENUE" --provisioning "$PROV" \
      --gate-pass "$GPASS" ${SMAN:+--staged-manifest-sha "$SMAN"} || fail "las reglas del estudio no permiten lanzar $JOB."
  "$PY" "$KIT_DIR/launch_check.py" || fail "algun archivo que decide los lanzamientos no es el registrado (launch_check.py)."
fi
if [ "$WATCH_ONLY" != "1" ]; then   # an attempt number (VM name, status file) is never reused
  [ ! -e "$STATE_DIR/$VM.start" ] || fail "el intento $ATT de $JOB ya se uso ($VM): use un --attempt mayor."
  if [ "${PRINT_ONLY:-0}" != "1" ] && G storage ls "$GJ/status/attempt-$ATT.txt" >/dev/null 2>&1; then
    fail "el intento $ATT de $JOB ya existe en el cubo (status/attempt-$ATT.txt): use un --attempt mayor."
  fi
fi
[ -n "$ACC" ] && LEDGER_ARGS+=(--accelerator "$ACC")

watch_vm() {  # waits until the VM is gone, then records the end in the ledger
  local zone start now hours st outcome maxh
  zone="$(cat "$STATE_DIR/$VM.zone")"; start="$(cat "$STATE_DIR/$VM.start")"
  maxh="$(cat "$STATE_DIR/$VM.maxh")"
  say "Vigilo $VM ($zone). Ctrl+C no para la VM; se puede volver con --watch-only."
  local out
  while true; do
    if out="$(G compute instances describe "$VM" --zone="$zone" --format="value(status)" 2>&1)"; then
      if [ "$out" = "TERMINATED" ]; then  # stopped but not deleted: its disk still costs money
        say "$VM esta parada sin borrar; la borro."
        G compute instances delete "$VM" --zone="$zone" || true
      fi
      sleep 60; continue
    fi
    case "$out" in
      *"was not found"*|*notFound*|*"not found"*) break ;;
      *) say "No puedo consultar la VM ahora (reintento en 60 s)."; sleep 60 ;;
    esac
  done
  now="$(date +%s)"; hours="$("$PY" -c "print(round(($now-$start)/3600,4))")"
  st="$(G storage cat "$GJ/status/attempt-$ATT.txt" 2>/dev/null | awk '{print $1}')"
  case "$st" in
    done) outcome=done ;;
    failed*) outcome=failed ;;
    preempted) outcome=preempted ;;
    *) if [ -n "$(G compute operations list --filter="operationType=compute.instances.preempted AND targetLink~$VM" --format="value(name)" 2>/dev/null)" ]; then
         outcome=preempted
       elif "$PY" -c "import sys; sys.exit(0 if $hours >= 0.98*$maxh else 1)"; then outcome=timeout
       else outcome=unknown; fi ;;
  esac
  "$PY" "$KIT_DIR/cost_guard.py" end --job-id "$JOB" --attempt "$ATT" --hours "$hours" --outcome "$outcome"
  "$PY" "$KIT_DIR/cost_guard.py" status
  case "$outcome" in
    done) say "Trabajo $JOB terminado. Resultados en $GJ/out/" ;;
    preempted|timeout) say "Interrumpido. Para seguir desde el ultimo punto: --attempt $((ATT + 1))" ;;
    *) say "Mira el registro: $GJ/out/vm_attempt${ATT}.log" ;;
  esac
}

if [ "$WATCH_ONLY" = "1" ]; then watch_vm; exit 0; fi
[ -n "$HOURS" ] || fail "--hours: horas estimadas de este intento."

# --- Refusals before any spending -------------------------------------------------------------
if [ "${PRINT_ONLY:-0}" != "1" ]; then
  G storage ls "$GJ/job.sh" >/dev/null 2>&1 || fail "falta $GJ/job.sh en el cubo."
  if G storage ls "$GJ/status/DONE" >/dev/null 2>&1; then fail "$JOB ya esta terminado (status/DONE)."; fi
  n="$(G compute instances list --filter="labels.p6-job:*" --format="value(name)" | wc -l | tr -d ' ')"
  [ "$n" -lt "$MAX_CONCURRENT_VMS" ] || fail "ya hay $n maquinas p6 en marcha (maximo $MAX_CONCURRENT_VMS)."
  dry="$(G functions describe "$CAP_FUNCTION" --gen2 --region="$REGION" \
        --format="value(serviceConfig.environmentVariables.DRY_RUN)" 2>/dev/null || echo missing)"
  [ "$dry" = "false" ] || fail "el freno automatico del 97 % no esta activo (DRY_RUN=$dry). Ver billing_cap/."
fi
rc=0
guard="$("$PY" "$KIT_DIR/cost_guard.py" check --job-id "$JOB" --attempt "$ATT" --hours "$HOURS" "${LEDGER_ARGS[@]}" "${GUARD_EXTRA[@]}")" || rc=$?
printf '%s\n' "$guard" | grep -v '^GUARD_' || true
[ "$rc" -eq 0 ] || { say "cost_guard dice NO (codigo $rc). No se lanza nada."; exit "$rc"; }
MRD="$(printf '%s\n' "$guard" | sed -n 's/^GUARD_MAX_RUN_DURATION=//p')"
MRH="$(printf '%s\n' "$guard" | sed -n 's/^GUARD_MAX_RUN_HOURS=//p')"

# --- Create the VM, trying the zones in order on stockout --------------------------------------
ACC_FLAG=()
[ -n "$ACC" ] && ACC_FLAG=(--accelerator="type=${ACC%%:*},count=${ACC##*:}")
created=""
for zone in $ZONES; do
  args=(compute instances create "$VM" --zone="$zone" --machine-type="$MT" "${ACC_FLAG[@]}"
    --provisioning-model="$(echo "$PROV" | tr a-z A-Z)" --instance-termination-action=DELETE --max-run-duration="$MRD"
    --maintenance-policy=TERMINATE
    --image="$IMAGE_NAME" --image-project="$IMAGE_PROJECT"
    --boot-disk-size="${BOOT_DISK_GB}GB" --boot-disk-type="$BOOT_DISK_TYPE"
    --network-interface="subnet=$SUBNET,no-address"
    --service-account="$VM_SA" --scopes=cloud-platform --shielded-secure-boot
    --labels="p6-job=$JOB,p6-attempt=$ATT"
    --metadata="p6-job=$JOB,p6-attempt=$ATT,p6-bucket=$BUCKET,p6-ckpt-min=$CKPT_SYNC_MINUTES,p6-prov=$PROV"
    --metadata-from-file="startup-script=vm_startup.sh,shutdown-script=vm_shutdown.sh")
  if [ "${PRINT_ONLY:-0}" = "1" ]; then step "Crear $VM en $zone" G "${args[@]}"; exit 0; fi
  say "Creo $VM en $zone ($PROV, limite $MRD)..."
  if err="$(G "${args[@]}" 2>&1)"; then created="$zone"; break; fi
  case "$err" in
    *RESOURCE_POOL_EXHAUSTED*|*"does not have enough resources"*|*STOCKOUT*) say "Sin tarjetas libres en $zone; pruebo la siguiente." ;;
    *) printf '%s\n' "$err" >&2; fail "no se pudo crear la VM." ;;
  esac
done
[ -n "$created" ] || fail "ninguna zona tiene tarjetas libres ahora. Prueba mas tarde (no se ha gastado nada)."
date +%s > "$STATE_DIR/$VM.start"; echo "$created" > "$STATE_DIR/$VM.zone"; echo "$MRH" > "$STATE_DIR/$VM.maxh"
[ "$IS_STUDY" = 1 ] && "$PY" "$KIT_DIR/study_gates.py" lock --job "$JOB" --venue "$VENUE"
"$PY" "$KIT_DIR/cost_guard.py" launch --job-id "$JOB" --attempt "$ATT" --hours "$HOURS" "${LEDGER_ARGS[@]}" \
  --vm-name "$VM" --zone "$created" --image "$IMAGE_PROJECT/$IMAGE_NAME"
say "Lanzado. Registro de la VM: $GJ/out/vm_attempt${ATT}.log (se sube cada $CKPT_SYNC_MINUTES min)."
if [ "$WATCH" = "1" ]; then watch_vm
else say "Para registrar el final: ./run_job.sh --job $JOB --attempt $ATT --watch-only"; fi
