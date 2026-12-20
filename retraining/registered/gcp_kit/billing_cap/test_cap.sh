#!/usr/bin/env bash
# billing_cap/test_cap.sh -- SAFE test of the deployed cap. Publishes FAKE budget messages.
#
#   ./billing_cap/test_cap.sh
#       Real project. Every message carries p6_test=1, which the function ALWAYS simulates
#       (and the function is also deployed with DRY_RUN=true at first). Expected log lines:
#       "below: ... 0.5000" and "SIMULATED ... would disable billing ... 0.9000". Nothing is disabled.
#
#   P6_CONFIG=config.test.env ./billing_cap/test_cap.sh --real
#       ONLY in a throw-away TEST project (refused for p6-retraining). Sends a message WITHOUT
#       p6_test to a function deployed there with --live: proves the permissions really unlink
#       billing. Afterwards the billing-account holder relinks (or deletes) the test project.
#
# Docs: publish  https://docs.cloud.google.com/sdk/gcloud/reference/pubsub/topics/publish
#       format   https://docs.cloud.google.com/billing/docs/how-to/budgets-programmatic-notifications
. "$(cd "$(dirname "$0")/.." && pwd)/common.sh"
check_identity

REAL=0
[ "${1:-}" = "--real" ] && REAL=1
if [ "$REAL" = "1" ] && [ "$PROJECT_ID" = "$REAL_PROJECT_ID" ]; then
  fail "--real esta prohibido en $REAL_PROJECT_ID. Usa un proyecto de prueba (P6_CONFIG=config.test.env)."
fi

fake() {  # fake RATIO -> JSON body with cost = RATIO x budget
  "$PY" - "$1" "$BUDGET_EUR" "$CAP_BUDGET_NAME" "$BUDGET_START" <<'PY'
import json, sys
r, budget, name, start = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
print(json.dumps({"budgetDisplayName": name, "costAmount": round(r * budget, 2),
                  "costIntervalStart": start + "T00:00:00Z", "budgetAmount": budget,
                  "budgetAmountType": "SPECIFIED_AMOUNT", "currencyCode": "EUR"}))
PY
}

ATTR="schemaVersion=1.0,billingAccountId=TEST,budgetId=TEST,p6_test=1"
step "Mensaje falso al 50 % (debe decir 'below')" \
  G pubsub topics publish "$CAP_TOPIC" --message="$(fake 0.50)" --attribute="$ATTR"
step "Mensaje falso al 90 % con p6_test=1 (debe decir 'SIMULATED')" \
  G pubsub topics publish "$CAP_TOPIC" --message="$(fake 0.90)" --attribute="$ATTR"

if [ "$REAL" = "1" ]; then
  step "PRUEBA REAL en $PROJECT_ID: mensaje al 90 % SIN p6_test (debe desactivar la facturacion)" \
    G pubsub topics publish "$CAP_TOPIC" --message="$(fake 0.90)" \
    --attribute="schemaVersion=1.0,billingAccountId=TEST,budgetId=TEST"
fi

say "Espera 1-2 minutos y mira el registro de la funcion:"
step "Registro de la funcion" sleep 90
step "Ultimas lineas" G functions logs read "$CAP_FUNCTION" --gen2 --region="$REGION" --limit=30
step "Estado de la facturacion del proyecto (billingEnabled)" \
  gcloud --configuration="$GCLOUD_CONFIG" billing projects describe "$PROJECT_ID"
say "Resultado esperado: en $REAL_PROJECT_ID billingEnabled: true (nada desactivado)."
[ "$REAL" = "1" ] && say "En el proyecto de prueba: billingEnabled: false. El titular la vuelve a enlazar o borra el proyecto."
exit 0
