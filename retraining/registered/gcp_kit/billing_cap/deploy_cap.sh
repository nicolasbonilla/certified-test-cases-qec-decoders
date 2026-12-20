#!/usr/bin/env bash
# billing_cap/deploy_cap.sh -- deploy the billing cap at CAP_FRACTION of the budget (97 %, study_settings.env)
#   (budget -> Pub/Sub -> function).
#   ./billing_cap/deploy_cap.sh            first deployment, DRY_RUN=true (only logs)
#   ./billing_cap/deploy_cap.sh --live     redeploy with DRY_RUN=false, ONLY after test_cap.sh passed
#   PRINT_ONLY=1 ./billing_cap/deploy_cap.sh   show every command, run nothing
# Run setup.sh first (APIs, service accounts). Docs:
#   pattern     https://docs.cloud.google.com/billing/docs/how-to/disable-billing-with-notifications
#   messages    https://docs.cloud.google.com/billing/docs/how-to/budgets-programmatic-notifications
#   budget CLI  https://docs.cloud.google.com/sdk/gcloud/reference/billing/budgets/create
#   deploy CLI  https://docs.cloud.google.com/sdk/gcloud/reference/functions/deploy
#   build SA    https://docs.cloud.google.com/functions/docs/securing/build-custom-sa
#   permissions https://docs.cloud.google.com/billing/docs/how-to/modify-project
#   runtimes    https://docs.cloud.google.com/functions/docs/runtime-support
# NOTE: budget notifications lag real usage by HOURS. The cap is the last line of defence;
# cost_guard.py (95 % own stop, hard bound per attempt) is the first.
. "$(cd "$(dirname "$0")/.." && pwd)/common.sh"

DRY_RUN="true"
[ "${1:-}" = "--live" ] && DRY_RUN="false"
require_filled PROJECT_ID BILLING_ACCOUNT_ID
check_identity

CAP_EUR="$("$PY" -c "print(f'{$CAP_FRACTION*$BUDGET_EUR:.2f}')" 2>/dev/null || echo '?')"
say "Freno: desactivar la facturacion de $PROJECT_ID cuando el coste (bruto) llegue a"
say "$CAP_FRACTION x $BUDGET_EUR EUR = $CAP_EUR EUR. DRY_RUN=$DRY_RUN"

if [ "$DRY_RUN" = "false" ] && [ "${I_RAN_TEST_CAP:-}" != "yes" ]; then
  fail "--live solo tras la prueba segura: I_RAN_TEST_CAP=yes ./billing_cap/deploy_cap.sh --live"
fi

# 1. Topic that receives the budget notifications.
if [ "${PRINT_ONLY:-0}" = "1" ] || ! G pubsub topics describe "$CAP_TOPIC" >/dev/null 2>&1; then
  step "Crear el tema Pub/Sub $CAP_TOPIC" G pubsub topics create "$CAP_TOPIC"
fi

# 2. Least privilege for the function's runtime account (no keys are ever created):
#    - project: Project Billing Manager (unlink billing) + Browser (read the project);
#    - billing account: Billing Account VIEWER only (read the link).
#    Google's sample grants Billing Account Administrator; modify-project documents this
#    narrower pair. If the real-path test in a TEST project fails with PERMISSION_DENIED,
#    see README_EN.md "Fallback permissions" before granting anything wider.
step "Rol: gestor de facturacion del proyecto" G projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$CAP_SA" --role=roles/billing.projectManager --condition=None
step "Rol: navegador del proyecto" G projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$CAP_SA" --role=roles/browser --condition=None
step "Rol: lector de la cuenta de facturacion (lo debe poder hacer el titular)" \
  gcloud --configuration="$GCLOUD_CONFIG" billing accounts add-iam-policy-binding "$BILLING_ACCOUNT_ID" \
  --member="serviceAccount:$CAP_SA" --role=roles/billing.viewer

# 3. Build account (documented minimum for a custom build service account).
for role in roles/logging.logWriter roles/artifactregistry.writer roles/storage.objectViewer; do
  step "Rol de compilacion $role" G projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:$BUILD_SA" --role="$role" --condition=None
done

# 3b. Fresh projects: the Pub/Sub trigger validation fails with 403 "Caller does not have required
#     permission to use project" unless these two bindings exist.
PROJECT_NUMBER="$(G projects describe "$PROJECT_ID" --format='value(projectNumber)' 2>/dev/null || echo PROJECT_NUMBER)"
step "Rol: agente del servicio Eventarc" G projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:service-$PROJECT_NUMBER@gcp-sa-eventarc.iam.gserviceaccount.com" \
  --role=roles/eventarc.serviceAgent --condition=None
step "Rol: el disparador recibe eventos" G projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$CAP_TRIGGER_SA_NAME@$PROJECT_ID.iam.gserviceaccount.com" \
  --role=roles/eventarc.eventReceiver --condition=None

# 4. Deploy (2nd gen = Cloud Run functions). One instance at most, internal only, retried on error.
step "Desplegar la funcion $CAP_FUNCTION (DRY_RUN=$DRY_RUN)" G functions deploy "$CAP_FUNCTION" \
  --gen2 --region="$REGION" --runtime="$FUNCTION_RUNTIME" \
  --source=billing_cap --entry-point=stop_billing \
  --trigger-topic="$CAP_TOPIC" --retry \
  --service-account="$CAP_SA" \
  --trigger-service-account="$CAP_TRIGGER_SA" \
  --build-service-account="projects/$PROJECT_ID/serviceAccounts/$BUILD_SA" \
  --set-env-vars="TARGET_PROJECT_ID=$PROJECT_ID,CAP_FRACTION=$CAP_FRACTION,DRY_RUN=$DRY_RUN" \
  --max-instances=1 --memory=256Mi --ingress-settings=internal-only --no-allow-unauthenticated

# 5. The trigger account may invoke ONLY this function's service.
step "Permitir que el disparador llame a la funcion" G run services add-iam-policy-binding "$CAP_FUNCTION" \
  --region="$REGION" --member="serviceAccount:$CAP_TRIGGER_SA" --role=roles/run.invoker

# 6. The budget (once). Gross cost (exclude-all-credits), custom period = budget period,
#    whole billing account (the budget is account-wide; add --filter-projects=projects/$PROJECT_ID
#    to watch only this project). Thresholds only drive e-mails; Pub/Sub gets every update.
#    Date format: check `gcloud billing budgets create --help` (docs page does not state it).
existing=""
[ "${PRINT_ONLY:-0}" = "1" ] || existing="$(gcloud --configuration="$GCLOUD_CONFIG" billing budgets list \
  --billing-account="$BILLING_ACCOUNT_ID" --filter="displayName=$CAP_BUDGET_NAME" --format="value(name)" || true)"
if [ -n "$existing" ]; then
  say "El presupuesto $CAP_BUDGET_NAME ya existe ($existing); no se crea otro."
else
  step "Crear el presupuesto $CAP_BUDGET_NAME" \
    gcloud --configuration="$GCLOUD_CONFIG" billing budgets create \
    --billing-account="$BILLING_ACCOUNT_ID" --display-name="$CAP_BUDGET_NAME" \
    --budget-amount="${BUDGET_EUR}EUR" \
    --start-date="$BUDGET_START" --end-date="$BUDGET_END" \
    --credit-types-treatment=exclude-all-credits \
    --threshold-rule=percent=0.50 --threshold-rule=percent=0.75 --threshold-rule=percent=0.80 \
    --threshold-rule=percent=0.85 --threshold-rule=percent=0.90 --threshold-rule=percent=0.95 \
    --threshold-rule=percent=0.97 --threshold-rule=percent=1.00 \
    --notifications-rule-pubsub-topic="projects/$PROJECT_ID/topics/$CAP_TOPIC"
fi
say "Hecho. Siguiente: ./billing_cap/test_cap.sh (prueba segura)."
