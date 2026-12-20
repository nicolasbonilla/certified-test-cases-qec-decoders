#!/usr/bin/env bash
# gcp_kit/setup.sh -- ONE-TIME setup of project p6-retraining, every gcloud command in order.
#   PRINT_ONLY=1 ./setup.sh     read all commands, run nothing (do this first)
#   ./setup.sh                  run them (each step prints its command first)
# Nothing here starts a VM or a GPU. Costs: a few cents per month (bucket, function idle = 0).
# Docs: configurations https://docs.cloud.google.com/sdk/docs/configurations
#       private access https://docs.cloud.google.com/vpc/docs/configure-private-google-access
#       lifecycle      https://docs.cloud.google.com/storage/docs/lifecycle
#                      https://docs.cloud.google.com/storage/docs/managing-lifecycles
#       custom roles   https://docs.cloud.google.com/iam/docs/creating-custom-roles
#       GPU quotas     https://docs.cloud.google.com/compute/resource-usage
#       GPU zones      https://docs.cloud.google.com/compute/docs/gpus/gpu-regions-zones
#       billing export https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_filled PROJECT_ID BUCKET

# --- 0. Login: the AUTHOR does it himself, in a separate configuration --------------------------
# Credentials stay in gcloud's own store; no key or password is ever written into this kit.
# --no-activate keeps the author's current configuration (his other projects) as it is.
if [ "${PRINT_ONLY:-0}" = "1" ] || ! gcloud config configurations describe "$GCLOUD_CONFIG" >/dev/null 2>&1; then
  step "Crear la configuracion $GCLOUD_CONFIG" gcloud config configurations create "$GCLOUD_CONFIG" --no-activate
  step "Fijar el proyecto" gcloud --configuration="$GCLOUD_CONFIG" config set project "$PROJECT_ID"
  step "Fijar la region" gcloud --configuration="$GCLOUD_CONFIG" config set compute/region "$REGION"
  step "Iniciar sesion (se abre el navegador; cuenta del titular)" gcloud --configuration="$GCLOUD_CONFIG" auth login
fi
check_identity

# --- 1. Only the APIs the kit needs ------------------------------------------------------------
step "Activar APIs" G services enable \
  compute.googleapis.com storage.googleapis.com pubsub.googleapis.com \
  cloudfunctions.googleapis.com run.googleapis.com cloudbuild.googleapis.com \
  eventarc.googleapis.com artifactregistry.googleapis.com logging.googleapis.com \
  cloudbilling.googleapis.com billingbudgets.googleapis.com iam.googleapis.com \
  cloudresourcemanager.googleapis.com bigquery.googleapis.com

# --- 2. Service accounts (never any key) -------------------------------------------------------
for sa in "$VM_SA_NAME" "$CAP_SA_NAME" "$CAP_TRIGGER_SA_NAME" "$BUILD_SA_NAME"; do
  if [ "${PRINT_ONLY:-0}" = "1" ] || ! G iam service-accounts describe "$sa@$PROJECT_ID.iam.gserviceaccount.com" >/dev/null 2>&1; then
    step "Cuenta de servicio $sa" G iam service-accounts create "$sa" --display-name="p6 $sa"
  fi
done

# --- 3. Private network: no external IPs; Google APIs (Storage) via Private Google Access ------
step_once "Red $NETWORK" G compute networks create "$NETWORK" --subnet-mode=custom
step_once "Subred $SUBNET con acceso privado a Google" G compute networks subnets create "$SUBNET" \
  --network="$NETWORK" --region="$REGION" --range="$SUBNET_RANGE" --enable-private-ip-google-access
# Optional SSH through IAP for debugging only (no public IP). Ingress is otherwise denied.
step_once "Cortafuegos: SSH solo por IAP" G compute firewall-rules create p6-allow-iap-ssh \
  --network="$NETWORK" --direction=INGRESS --allow=tcp:22 --source-ranges=35.235.240.0/20
if [ "$USE_NAT" = "1" ]; then
  # Only if a job truly needs the internet (e.g. pip). Costs per VM-hour + per GiB: see prices.json "nat".
  step_once "Router para NAT" G compute routers create p6-router --network="$NETWORK" --region="$REGION"
  step_once "Cloud NAT" G compute routers nats create p6-nat --router=p6-router --region="$REGION" \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
fi

# --- 4. Private bucket in the same region, with automatic deletion of temporary files ----------
step_once "Cubo gs://$BUCKET" G storage buckets create "gs://$BUCKET" --location="$REGION" \
  --uniform-bucket-level-access --public-access-prevention
step "Borrado automatico (tmp/ 3 dias, logs/ 30, *.ckpt 60)" \
  G storage buckets update "gs://$BUCKET" --lifecycle-file=lifecycle.json
step "La VM puede leer/escribir SOLO este cubo" G storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$VM_SA" --role=roles/storage.objectAdmin

# --- 5. VM account: write logs, and delete ITSELF when the job ends ----------------------------
step "Rol: escribir registros" G projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$VM_SA" --role=roles/logging.logWriter --condition=None
step_once "Rol propio: autoborrado de la VM" G iam roles create "$SELF_DELETE_ROLE_ID" --project="$PROJECT_ID" \
  --title="p6 VM self delete" --description="A p6 VM deletes itself and its boot disk" \
  --permissions="compute.instances.get,compute.instances.delete,compute.disks.delete,compute.zoneOperations.get" \
  --stage=GA
step "Asignar el rol propio" G projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$VM_SA" --role="projects/$PROJECT_ID/roles/$SELF_DELETE_ROLE_ID" --condition=None

# --- 6. Things done BY HAND in the console (cannot be scripted safely) --------------------------
cat <<EOF

[p6] == A mano, en la consola (cuenta del titular):
  a) Cuotas (IAM y administracion > Cuotas), filtrar "Compute Engine API":
     - "GPUs (all regions)" = 2
     - "Preemptible NVIDIA L4 GPUs" (PREEMPTIBLE_NVIDIA_L4_GPUS) en $REGION = 2
     (las VM spot usan la cuota "preemptible"; una cuenta sin facturación completa no puede pedir cuotas)
  b) Opcional, recomendado: Facturacion > Exportacion de facturacion > BigQuery,
     "Standard usage cost", conjunto de datos p6_billing en la multirregion EU del proyecto
     $PROJECT_ID. Despues poner el nombre de la tabla en BQ_BILLING_TABLE de config.env.
  c) Siguiente paso: ./billing_cap/deploy_cap.sh  y luego  ./billing_cap/test_cap.sh
EOF
