# gcp_kit/common.sh -- sourced by every bash script of the kit. Not executable on its own.
# Loads config.env, refuses placeholders, and defines G = gcloud pinned to the p6 configuration
# AND the p6 project, so no command can reach another project by accident.
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$KIT_DIR"   # gcloud gets file paths RELATIVE to the kit (safe on Windows Git Bash too)
# P6_CONFIG lets the cap be rehearsed in a throw-away TEST project (config.test.env); default config.env.
P6_CONFIG="${P6_CONFIG:-$KIT_DIR/config.env}"
# shellcheck source=config.env
. "$P6_CONFIG"
# Study-relevant, non-secret settings (registered by hash with the preregistration); config.env keeps only account
# identifiers.
P6_SETTINGS="${P6_SETTINGS:-$KIT_DIR/study_settings.env}"
# shellcheck source=study_settings.env
. "$P6_SETTINGS"
REAL_PROJECT_ID="p6-retraining"   # the real study project: never the target of a real-path test of the cap

say()  { printf '[p6] %s\n' "$*"; }
fail() { printf '[p6] ERROR: %s\n' "$*" >&2; exit 2; }

require_filled() {  # require_filled VAR1 VAR2 ...
  local v
  for v in "$@"; do
    case "${!v:-}" in
      ""|*CHANGEME*)
        if [ "${PRINT_ONLY:-0}" = "1" ]; then say "AVISO: config.env: $v sin rellenar (solo lectura)."
        else fail "config.env: $v sigue sin rellenar (CHANGEME)."; fi ;;
    esac
  done
}

G() { gcloud --configuration="$GCLOUD_CONFIG" --project="$PROJECT_ID" --quiet "$@"; }

# step "text" cmd...  -> prints the step and the command; runs it unless PRINT_ONLY=1.
# Use PRINT_ONLY=1 ./setup.sh to read every command without executing anything.
step() {
  local text="$1"; shift
  printf '\n[p6] == %s\n[p6] + %s\n' "$text" "$*"
  [ "${PRINT_ONLY:-0}" = "1" ] && return 0
  "$@"
}

# step_once: like step, but "already exists" is not an error (so setup.sh can be re-run).
step_once() {
  local text="$1"; shift
  printf '\n[p6] == %s\n[p6] + %s\n' "$text" "$*"
  [ "${PRINT_ONLY:-0}" = "1" ] && return 0
  local err rc=0
  err="$("$@" 2>&1 >/dev/null)" || rc=$?
  if [ "$rc" -ne 0 ]; then
    case "$err" in
      *"already exists"*|*"ALREADY_EXISTS"*) say "ya existia: sigo." ;;
      *) printf '%s\n' "$err" >&2; fail "fallo el paso: $text" ;;
    esac
  fi
}

check_identity() {
  # The configuration must exist, point at PROJECT_ID, and have someone logged in.
  [ "${PRINT_ONLY:-0}" = "1" ] && { say "PRINT_ONLY=1: no se ejecuta nada."; return 0; }
  command -v gcloud >/dev/null || fail "gcloud no esta instalado."
  local proj acct
  proj="$(gcloud --configuration="$GCLOUD_CONFIG" config get-value project 2>/dev/null || true)"
  acct="$(gcloud --configuration="$GCLOUD_CONFIG" config get-value account 2>/dev/null || true)"
  [ "$proj" = "$PROJECT_ID" ] || fail "la configuracion '$GCLOUD_CONFIG' apunta a '$proj', no a '$PROJECT_ID'."
  [ -n "$acct" ] || fail "nadie ha iniciado sesion en '$GCLOUD_CONFIG' (gcloud auth login)."
  say "Configuracion $GCLOUD_CONFIG, proyecto $PROJECT_ID, cuenta $acct"
}

# Python for cost_guard.py (Git Bash on Windows usually has "python", Linux/macOS "python3").
# "python3" may be the Windows Store placeholder, so each candidate must actually run.
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3 python py; do
    if "$c" -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || fail "no encuentro Python 3.9 o superior (define PYTHON=...)."

# Names derived from config.env
VM_SA="${VM_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
CAP_SA="${CAP_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
CAP_TRIGGER_SA="${CAP_TRIGGER_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
BUILD_SA="${BUILD_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
