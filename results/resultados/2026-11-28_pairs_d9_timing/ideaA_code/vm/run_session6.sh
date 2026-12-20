#!/usr/bin/env bash
# =============================================================================
# run_session6.sh -- the ordered steps of the SIXTH session of "Idea A" (PLAN_SESION_6.md, third text of 2026-11-22,
#                    written before any code of the session was written or run).  CLOUD MACHINE ONLY (the private
#                    Kaggle notebook ideaa-session-6, one Tesla T4).  Run vm/setup.sh first with IDEA_A_SETUP_PART=base
#                    (our own packages only; NVIDIA's repository is NOT cloned).
#
#   bash vm/run_session6.sh                 the session (mode "session")
#   bash vm/run_session6.sh no-screen       a LATER run that screens nothing: no port check; the stored candidates and
#                                           hits are read; what R4.3 and R4.4 left "not decided" is decided
#   bash vm/run_session6.sh repeat-r42      as no-screen, and R4.2 is the ONE repeat of plan sections 2 and 4 (its own
#                                           use of the ledger, its guard 54,208, for the whole list only)
#   (the mode may also be given as IDEA_A_S6_MODE; the argument wins)
#
# What it does, in the plan's order (src/session6.py, one command per step):
#   00   the rules gate FIRST: the author's acceptance of stop rule 1 (src/rules_gate.py, unchanged); then
#        PLAN_SESION_6.md and its SHA-256 (pinned as ONE constant, src/s6_core.py PLAN6_SHA256, read from there), the
#        declaration of earlier runs (SESSION6_EARLIER_RUNS.txt), mpmath, gmpy2==2.2.1, the five pinned inputs
#        (session6_inputs/), part A's module src/s5a_radius.py (the session refuses to start without it), the prior of
#        rule 3 (445,792 + earlier runs of session 6), the graphics card (rule 1(b): a T4 or newer), the Fast weight
#        file (parse, SHA-256, architecture)
#   01   self-checks: every self-check of sessions 1-4 (src/tests/run_all.py --session3 --session4), those of session
#        5, part B, and those of session 6 (a random network of the same architecture: no pass of the released
#        weights); then the port check (100 inputs per basis) -- ONLY in a start that will screen; before it the four
#        circuits and the numbers of mechanisms against their pins and path 1 computed again against the stored list
#   02   the search at d' = 17 (families in the plan's order A7, A8, R7, A5, A6: the positive control first), then its
#        checks after the families; rule 4 (steps 03 to 05) is not run when these checks did not run
#   only if the search left hits on its list (the first 128 per basis):
#   03   R4.2: NVIDIA's repository at the pinned commit (vm/setup.sh, part nvidia), NVIDIA's rows reserved in the
#        ledger of rule 3 BEFORE the dump, NVIDIA's module on the hits only (src/reference_dump.py --shots-file
#        --no-zero-row --batch-exact 64) and the comparison with my copy (src/confirm_hits.py --no-zero-row --margin
#        0.014380839148401492).  Its three outcomes (src/session6.py nvidia-outcome): it ran; a hard check failed (a
#        defect: the session stops, rule 1); anything else: "not decided", and R4.3 and R4.4 run.
#        The author's yes of 2026-11-22 (reports/34_si_del_autor_sesion6) covers exactly this: NVIDIA's code,
#        unmodified, at the pinned commit, in the private notebook, ONLY on the hits.
#   04   R4.3 by number of faults, 25 from X then 25 from Z in turn, under the memory guard of session 4 (restarts)
#   05   R4.4 in the same order, with the comparison with the matcher's guarantee after its certificates
#   06   src/session6.py summarize: SESSION6_SUMMARY.txt and session6_summary.json (it only formats)
#
# Time (PLAN_SESION_6.md section 6, minutes): 15; 30; 70 (of which 10 for the checks after the families); 40 (10 for
# the set-up, 20 for the dump, 10 for the comparison); 120; 40; 10: 325 in all.  Time a step does not use is NOT
# moved to another step.  SESSION_CAP_MIN (540, never more: no step runs past 9 hours) bounds everything.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  ON KAGGLE A NEW PUSH DOES NOT RESUME: the
# ledger (and the checkpoints) of the earlier run must travel in session6_prior/ with the declaration updated
# (kaggle/PASOS_KAGGLE_S6.md).
#
# Exit code (plan section 6):
#            0  = all steps ran and no hit
#            20 = hits, none certified
#            21 = AT LEAST ONE CERTIFIED FAILING SET (read SESSION6_SUMMARY.txt)
#            14 = the steps ended with something incomplete (the search cut, or a certificate not completed)
#            10 = stopped early: a refused start, a failed self-check, a port check or a search that could not run
#            11 = stopped by rule 1 or 2: a correction on the zero syndrome, or a failed hard check on NVIDIA's module
#            13 = stopped: a defect
#            15 = stopped: THE SCREEN DISAGREES WITH MY COPY (the port check or the search)
#
# Environment variables (all optional): IDEA_A_S6_MODE, IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT, FAST_WEIGHTS,
# REQUIRE_GPU (default 1 on Kaggle), SESSION_CAP_MIN=540, IDEA_A_SESSION_T0, IDEA_A_PYTHON, IDEA_A_NVIDIA_DIR, FORCE=0
# =============================================================================
set -uo pipefail

MODE="${1:-${IDEA_A_S6_MODE:-session}}"
AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_6.md"
IN_DIR="${AUDIT_DIR}/session6_inputs"
DECL_FILE="${AUDIT_DIR}/SESSION6_EARLIER_RUNS.txt"
S6_PRIOR_DIR="${AUDIT_DIR}/session6_prior"
PRIOR_ARGS=()
PRIOR_SET=0
if [ -d "${S6_PRIOR_DIR}" ]; then
  PRIOR_ARGS=(--prior-dir "${S6_PRIOR_DIR}")
  PRIOR_SET=1
fi
if [ -d /kaggle/working ]; then
  ON_KAGGLE=1
  DEFAULT_WORK="/kaggle/working/ideaA_work"
else
  ON_KAGGLE=0
  DEFAULT_WORK="${HOME}/ideaA_work"
fi
WORK="${IDEA_A_WORK:-${DEFAULT_WORK}}"
if [ -f "${WORK}/setup_env.sh" ]; then
  # shellcheck disable=SC1091
  . "${WORK}/setup_env.sh"
fi
if [ -n "${IDEA_A_PYTHON:-}" ]; then
  PY="${IDEA_A_PYTHON}"
elif [ -x "${WORK}/venv/bin/python" ]; then
  PY="${WORK}/venv/bin/python"
else
  PY="$(command -v python3 || true)"
fi
NVIDIA_DIR="${IDEA_A_NVIDIA_DIR:-${WORK}/nvidia/Ising-Decoding}"
NVIDIA_COMMIT="12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"
REQUIRE_GPU="${REQUIRE_GPU:-${ON_KAGGLE}}"
WEIGHTS_DIR="${IDEA_A_WEIGHTS:-${WORK}/weights}"
OUT="${IDEA_A_OUT:-${WORK}/session6}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"

D=17                                           # PLAN_SESION_6.md: one distance
TAG="s6_fast_d17"                              # src/s6_core.py search_tag
SD="${OUT}/search_d17"
ND="${OUT}/nvidia_d17"
FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
PS_LIST="0.006,0.003"                          # PLAN_SESION_6.md section 1
MARGIN_FAST="0.014380839148401492"             # PLAN_SESION_6.md section 4: --margin, the exact value
BATCH_EXACT=64                                 # PLAN_SESION_6.md section 4: --batch-exact 64
PIN_MPMATH="1.3.0"
PIN_GMPY2="2.2.1"                              # src/s3_common.py GMPY2_PIN (MPFR for R4.3)
# deterministic cuBLAS for the 32-bit screen only (steps 01-02); NVIDIA's code in step 03 runs with the machine's own
# setting, as in sessions 1-5 (the value the notebook passes in IDEA_A_CUBLAS_BEFORE, else the one found here)
if [ -n "${IDEA_A_CUBLAS_BEFORE+x}" ]; then
  CUBLAS_BEFORE="${IDEA_A_CUBLAS_BEFORE}"
elif [ -n "${CUBLAS_WORKSPACE_CONFIG+x}" ]; then
  CUBLAS_BEFORE="${CUBLAS_WORKSPACE_CONFIG}"
else
  CUBLAS_BEFORE="__unset__"
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
restore_cublas() {
  if [ "${CUBLAS_BEFORE}" = "__unset__" ]; then
    unset CUBLAS_WORKSPACE_CONFIG
  else
    export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_BEFORE}"
  fi
}

FORCE="${FORCE:-0}"
# PLAN_SESION_6.md section 6: the step limits in minutes (325 in all; src/s6_core.py STEP_LIMITS_MIN, checked by the
# self-checks); time a step does not use is not moved to another step
SETUP_WINDOW_MIN=15
LIMIT_01=30
LIMIT_SEARCH=70
SEARCH_CHECKS_MIN=10                           # of the 70 minutes, 10 for the checks after the families
LIMIT_NVIDIA=40
NV_SETUP_MIN=10                                # of the 40 minutes: 10 for the set-up,
NV_DUMP_MIN=20                                 # 20 for the dump,
NV_CONFIRM_MIN=10                              # 10 for the comparison
LIMIT_R43=120
LIMIT_R44=40
LIMIT_SUMMARY=10
# inside the steps (implementation choices, not in the plan)
LIMIT_01_SELFCHECK_MAX=8                       # the self-checks of sessions 1-4 (85 s in session 5, part B)
LIMIT_01_S5B_MAX=5                             # those of session 5, part B (51 s there)
LIMIT_01_S6_MAX=15                             # those of session 6 (the toy world, d = 9 and a few steps at d' = 17)
PORT_CHECK_MIN_MIN=4                           # the port check gets what is left of step 01's 30 minutes; with less than this left the session stops
R43_RESERVE_MIN=5
R43_RESTART_MIN_MIN=4
R43_PY_RESERVE_MIN=3                           # s6_rule4.R43_STEP_RESERVE_MIN
R44_RESERVE_MIN=2
NV_BOOKKEEPING_MIN=1                           # inside the comparison's 10 minutes: the outcome and the passes counted apart
NV_DUMP_NEEDS_MIN=4
NV_CONFIRM_NEEDS_MIN=3
SUMMARY_RESERVE_MIN="${LIMIT_SUMMARY}"
MIN_GPU_CAPABILITY_MAJOR=7
MIN_GPU_CAPABILITY_MINOR=5
num_or() { case "$1" in ''|*[!0-9]*) echo "$2" ;; *) echo "$1" ;; esac; }

SESSION_CAP_MIN="$(num_or "${SESSION_CAP_MIN:-540}" 540)"
CAP_NOTE=""
if [ "${SESSION_CAP_MIN}" -gt 540 ]; then
  CAP_NOTE="SESSION_CAP_MIN was set above 540; the rules let no step run past 9 hours, so 540 is used"
  SESSION_CAP_MIN=540
fi
T_NOW=$(date +%s)
T_SESSION="$(num_or "${IDEA_A_SESSION_T0:-${T_NOW}}" "${T_NOW}")"
if [ "${T_SESSION}" -gt "${T_NOW}" ] || [ "${T_SESSION}" -lt $(( T_NOW - 86400 )) ]; then
  T_SESSION="${T_NOW}"
fi
SETUP_END=$(( T_SESSION + 60 * SETUP_WINDOW_MIN ))
START_ID="start_${T_NOW}_$$"                   # names THIS start: the search asks for the port check of this start

mkdir -p "${OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session6.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
STEP_STAMP="none none"
CODE_HASH=""
GPU_TEXT="not examined"
RULES_SHA="not computed"
PLAN_SHA="not computed"
EARLIER_RUNS="not read"
INCOMPLETE=0
NVIDIA_CLONED="no"
if [ -f "${OUT}/flags.txt" ]; then
  mv "${OUT}/flags.txt" "${OUT}/flags.previous.$(date +%s).txt"
fi
: > "${OUT}/flags.txt"
# the record of a port check belongs to ONE start: an older one is put aside (the search asks for this start's)
for f in port_check_d17.json port_check_decision.json; do
  if [ -f "${OUT}/${f}" ]; then
    mv "${OUT}/${f}" "${OUT}/${f%.json}.previous.$(date +%s).json"
  fi
done

say() { echo "[session $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
flag() { echo "$*" >> "${OUT}/flags.txt"; say "FLAG: $*"; }
elapsed_min() { echo $(( ( $(date +%s) - T_SESSION ) / 60 )); }
remaining_min() { echo $(( SESSION_CAP_MIN - ( $(date +%s) - T_SESSION ) / 60 )); }
until_min() { echo $(( ( $1 - $(date +%s) ) / 60 )); }
mark_done() { echo "${LAST_RC} ${STEP_STAMP}" > "${STEPS}/$1.rc"; }
json_get() {
  "${PY}" -c 'import json, sys
try:
    v = json.load(open(sys.argv[1], encoding="utf-8"))
    for k in sys.argv[2:]:
        v = v.get(k) if isinstance(v, dict) else None
    print(",".join(str(x) for x in v) if isinstance(v, list) else v)
except Exception:
    print("unreadable")' "$@" 2>/dev/null || echo "unreadable"
}
at_least() { if [ "$1" -lt "$2" ]; then echo "$2"; else echo "$1"; fi; }
at_most() { if [ "$1" -gt "$2" ]; then echo "$2"; else echo "$1"; fi; }
cap_now() { at_most "$1" "$(at_least $(( $(remaining_min) - SUMMARY_RESERVE_MIN )) 1)"; }

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]   (as in run_session5b.sh)
run_step() {
  local name="$1" limit="$2"
  shift 2
  local logf="${LOGS}/${name}.log"
  local args_hash old_rc old_code old_args budget t0 t1
  args_hash="$(printf '%s\n' "$@" | sha256sum | cut -d' ' -f1)"
  STEP_STAMP="${CODE_HASH} ${args_hash}"
  if [ -f "${STEPS}/${name}.rc" ] && [ "${FORCE}" != "1" ]; then
    old_rc=""; old_code=""; old_args=""
    read -r old_rc old_code old_args < "${STEPS}/${name}.rc" || true
    if [ "${old_code}" = "${CODE_HASH}" ] && [ "${old_args}" = "${args_hash}" ] && [ -n "${old_rc}" ]; then
      LAST_RC="${old_rc}"
      say "SKIP  ${name}: already finished with exit code ${LAST_RC}, same code and same arguments (FORCE=1 reruns it)"
      return 0
    fi
    say "NOTE  ${name}: an earlier result exists, but the code or the arguments changed since; the step runs again"
  fi
  budget=$(( $(remaining_min) - SUMMARY_RESERVE_MIN ))
  if [ "${budget}" -lt 1 ]; then
    LAST_RC=125
    say "SKIP  ${name}: the session cap of ${SESSION_CAP_MIN} min is reached ($(elapsed_min) min elapsed)"
    printf '%s\t%s\t%s\n' "${name}" "125" "0" >> "${OUT}/steps.tsv"
    return 0
  fi
  if [ "${limit}" -gt "${budget}" ]; then
    say "NOTE  ${name}: time limit cut from ${limit} to ${budget} min by the session cap"
    limit="${budget}"
  fi
  if [ "${limit}" -lt 1 ]; then limit=1; fi
  if [ -f "${logf}" ]; then
    mv "${logf}" "${logf%.log}.previous.$(date +%s).log"
  fi
  say "START ${name} (time limit ${limit} min); log: ${logf}"
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=120 "${limit}m" "$@" > "${logf}" 2>&1
  LAST_RC=$?
  t1=$(date +%s)
  printf '%s\t%s\t%s\n' "${name}" "${LAST_RC}" "$(( t1 - t0 ))" >> "${OUT}/steps.tsv"
  say "END   ${name}: exit code ${LAST_RC} after $(( (t1 - t0) / 60 )) min $(( (t1 - t0) % 60 )) s"
  tail -n 12 "${logf}" | sed 's/^/        | /'
  return 0
}

SUMMARY_RC=0
write_summary() {   # write_summary STATUS REASON [STOP_CODE]
  local status="$1" reason="${2:-}" stop_code="${3:-}"
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/session6.py" ]; then
    printf 'IDEA A -- SESSION 6 SUMMARY\nstatus       : %s\nreason       : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION6_SUMMARY.txt"
    cat "${OUT}/SESSION6_SUMMARY.txt"
    SUMMARY_RC=1
    return 0
  fi
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/session6.py" summarize --out "${OUT}" \
    --mode "${MODE}" --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" \
    --code-hash "${CODE_HASH}" --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" --gpu "${GPU_TEXT}" \
    --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" --declared "${EARLIER_RUNS}" --stop-code "${stop_code}" \
    > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/SESSION6_SUMMARY.txt" ]; then
    printf 'IDEA A -- SESSION 6 SUMMARY\nstatus       : %s\nreason       : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION6_SUMMARY.txt"
  fi
  return 0
}

stop_session() {  # stop_session EXIT_CODE MESSAGE
  local code="$1"
  shift
  say "STOP: $*"
  echo "STOP: $*" >> "${OUT}/flags.txt"
  write_summary "STOPPED" "$*" "${code}"
  say "Nothing was shut down or deleted. The coordinator decides what happens next."
  exit "${code}"
}

find_weight() {
  local name="$1" hit=""
  if [ -f "${WEIGHTS_DIR}/${name}" ]; then
    echo "${WEIGHTS_DIR}/${name}"
    return 0
  fi
  if [ -d /kaggle/input ]; then
    hit="$(find /kaggle/input -type f -name "${name}" 2>/dev/null | head -n 1 || true)"
  fi
  echo "${hit}"
}

setup_limit() { at_least "$(at_most "$1" "$(until_min "${SETUP_END}")")" 1; }

# -----------------------------------------------------------------------------
say "Idea A, session 6 (mode: ${MODE}).  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- 00: the rules gate first, then the set-up and the checks of the inputs (15 minutes) ---------------------------
case "${MODE}" in
  session|no-screen|repeat-r42) ;;
  *) stop_session 10 "unknown mode '${MODE}': it must be session, no-screen or repeat-r42" ;;
esac
if [ -z "${PY}" ] || [ ! -x "${PY}" ]; then
  stop_session 10 "Python interpreter not found (${PY:-none}): run vm/setup.sh first (IDEA_A_SETUP_PART=base), or set IDEA_A_PYTHON"
fi
if [ ! -f "${RULES_FILE}" ] || [ ! -f "${SRC}/rules_gate.py" ]; then
  stop_session 10 "REGLAS_DE_PARADA.md or src/rules_gate.py is missing next to src/ and vm/: the session cannot check the author's acceptance of stop rule 1 and does not start"
fi
RULES_SHA="$(sha256sum "${RULES_FILE}" | cut -d' ' -f1)"
"${PY}" "${SRC}/rules_gate.py" --rules "${RULES_FILE}" --out "${OUT}/rules_gate.json" > "${LOGS}/rules_gate.log" 2>&1
GATE_RC=$?
sed 's/^/        | /' "${LOGS}/rules_gate.log"
if [ "${GATE_RC}" != "0" ]; then
  stop_session 10 "the session does not start: REGLAS_DE_PARADA.md (SHA-256 ${RULES_SHA}) does not record the author's acceptance of the text of stop rule 1 that this code implements (rules_gate.py exit code ${GATE_RC}; see ${LOGS}/rules_gate.log)"
fi
say "stop rules file: ${RULES_FILE}; SHA-256 ${RULES_SHA}; rules_gate.py found the author's acceptance"
if [ ! -f "${PLAN_FILE}" ]; then
  stop_session 10 "PLAN_SESION_6.md is not next to src/ and vm/ (${PLAN_FILE}): the session cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
PLAN_PIN="$("${PY}" "${SRC}/session6.py" plan-pin 2>/dev/null | tail -n 1)"      # the ONE constant: src/s6_core.py
say "plan of the session: ${PLAN_FILE}; SHA-256 ${PLAN_SHA}; pinned in src/s6_core.py: ${PLAN_PIN}"
if [ -z "${PLAN_PIN}" ] || [ "${PLAN_SHA}" != "${PLAN_PIN}" ]; then
  stop_session 10 "PLAN_SESION_6.md has SHA-256 ${PLAN_SHA}, but the code pins ${PLAN_PIN:-nothing readable}: a changed plan needs the code to pin it first (src/s6_core.py PLAN6_SHA256); the session does not start"
fi
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

EARLIER_RUNS="$("${PY}" "${SRC}/session6.py" declaration --file "${DECL_FILE}" 2>&1 | tail -n 1)"
case "${EARLIER_RUNS}" in
  ''|*[!0-9]*) stop_session 10 "the declaration of earlier runs of session 6 (${DECL_FILE}) is missing or malformed: ${EARLIER_RUNS}. It must hold one line 'earlier_runs_of_session6: N' (0 for a first run; kaggle/PASOS_KAGGLE_S6.md)" ;;
esac
say "earlier runs of session 6 declared: ${EARLIER_RUNS}; session6_prior/ present: ${PRIOR_SET}"
if [ "${EARLIER_RUNS}" -gt 0 ]; then
  flag "the run script declares ${EARLIER_RUNS} earlier run(s) of session 6: the ledger of the last one (session6_prior/) is added to the prior of rule 3; the program refuses to start if it is absent (plan section 7)"
elif [ "${PRIOR_SET}" = "1" ]; then
  flag "session6_prior/ is present although no earlier run is declared: a ledger found there is counted all the same (counting more can only stop sooner)"
fi
if [ "${MODE}" != "session" ]; then
  flag "MODE ${MODE}: this start screens nothing and makes no port check (plan section 7 b, c); what it changes against the first run must be written in section 9 of the plan before it"
fi
# every command that opens the ledger gets the same arguments (the prior must be the same in every step)
LEDGER_ARGS=(--mode "${MODE}" --inputs-dir "${IN_DIR}" --earlier-runs "${EARLIER_RUNS}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"})

if ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
  CONSTRAINTS="${WORK}/logs/constraints_hosted.txt"
  if [ -f "${CONSTRAINTS}" ]; then
    run_step 00_mpmath "$(setup_limit 10)" "${PY}" -m pip install --constraint "${CONSTRAINTS}" "mpmath==${PIN_MPMATH}"
  else
    run_step 00_mpmath "$(setup_limit 10)" "${PY}" -m pip install "mpmath==${PIN_MPMATH}"
  fi
  if ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
    stop_session 10 "mpmath is not importable and could not be installed (${LOGS}/00_mpmath.log): the self-checks of rule 4 cannot run"
  fi
  flag "mpmath was not on the machine; it was installed (mpmath==${PIN_MPMATH})"
fi
GMPY2_NOW="$("${PY}" -c 'import gmpy2; print(getattr(gmpy2, "__version__", None) or gmpy2.version())' 2>/dev/null | tail -n 1)"
if [ "${GMPY2_NOW}" != "${PIN_GMPY2}" ]; then
  CONSTRAINTS="${WORK}/logs/constraints_hosted.txt"
  if [ -f "${CONSTRAINTS}" ]; then
    run_step 00_gmpy2 "$(setup_limit 10)" "${PY}" -m pip install --constraint "${CONSTRAINTS}" "gmpy2==${PIN_GMPY2}"
  else
    run_step 00_gmpy2 "$(setup_limit 10)" "${PY}" -m pip install "gmpy2==${PIN_GMPY2}"
  fi
  GMPY2_NOW="$("${PY}" -c 'import gmpy2; print(getattr(gmpy2, "__version__", None) or gmpy2.version())' 2>/dev/null | tail -n 1)"
fi
case "${GMPY2_NOW}" in
  "${PIN_GMPY2}") say "gmpy2 ${GMPY2_NOW} (the pinned version): R4.3 uses MPFR" ;;
  "") flag "gmpy2 could not be installed (${LOGS}/00_gmpy2.log): R4.3 uses the fallback, mpmath interval arithmetic (slower), within its 120 minutes" ;;
  *) flag "gmpy2 ${GMPY2_NOW} is installed, not the pinned ${PIN_GMPY2} (pip could not change it): R4.3 uses it (MPFR rounds correctly in any version); the summary records the version" ;;
esac

if [ ! -f "${SRC}/s5a_radius.py" ]; then
  stop_session 10 "src/s5a_radius.py (part A's module for the matcher's guarantee) is missing: the session refuses to start without it (PLAN_SESION_6.md section 0)"
fi
"${PY}" "${SRC}/session6.py" check-inputs --out "${OUT}" --plan "${PLAN_FILE}" --rules "${RULES_FILE}" \
  "${LEDGER_ARGS[@]}" > "${LOGS}/00_inputs.log" 2>&1
INPUTS_RC=$?
sed 's/^/        | /' "${LOGS}/00_inputs.log"
if [ "${INPUTS_RC}" != "0" ]; then
  stop_session 10 "the inputs of PLAN_SESION_6.md section 0 are missing or are not the pinned files, the plan's tables do not add up, part A's module is missing, the declared earlier run has no ledger, the one further run of the session was already made (there is no third run, plan section 4), or the mode '${MODE}' is not possible (session6.py check-inputs exit code ${INPUTS_RC}; ${LOGS}/00_inputs.log); kaggle/PASOS_KAGGLE_S6.md"
fi
if [ "${RULES_SHA}" != "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a" ]; then
  flag "REGLAS_DE_PARADA.md has SHA-256 ${RULES_SHA}, not the file accepted on 2026-11-16 (e93c4866...58245a); rules_gate.py found the acceptance of stop rule 1"
fi

# the graphics card, rule 1(b): only a T4 or newer (compute capability 7.5 or higher)
GPU_LINE="$("${PY}" -c 'import torch
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    print("%d %d %s" % (int(cap[0]), int(cap[1]), torch.cuda.get_device_name(0)))
else:
    print("none")' 2>/dev/null | tail -n 1)"
HAS_GPU=0
GPU_CAP_MAJOR=0
GPU_CAP_MINOR=0
case "${GPU_LINE}" in
  "") stop_session 10 "PyTorch could not be imported by ${PY}" ;;
  none) GPU_TEXT="none visible to PyTorch" ;;
  *) HAS_GPU=1
     GPU_CAP_MAJOR="${GPU_LINE%% *}"
     GPU_REST="${GPU_LINE#* }"
     GPU_CAP_MINOR="${GPU_REST%% *}"
     GPU_NAME="${GPU_REST#* }"
     GPU_TEXT="${GPU_NAME} (CUDA compute capability ${GPU_CAP_MAJOR}.${GPU_CAP_MINOR})" ;;
esac
case "${GPU_CAP_MAJOR}${GPU_CAP_MINOR}" in
  ''|*[!0-9]*) stop_session 10 "could not read the compute capability of the graphics card (PyTorch printed: ${GPU_LINE})" ;;
esac
if [ "${HAS_GPU}" = "1" ]; then
  if [ "${GPU_CAP_MAJOR}" -lt "${MIN_GPU_CAPABILITY_MAJOR}" ] || \
     { [ "${GPU_CAP_MAJOR}" -eq "${MIN_GPU_CAPABILITY_MAJOR}" ] && [ "${GPU_CAP_MINOR}" -lt "${MIN_GPU_CAPABILITY_MINOR}" ]; }; then
    stop_session 10 "the graphics card is older than a T4: ${GPU_TEXT}; rule 1(b) asks for compute capability 7.5 or higher"
  fi
fi
REQ_GPU_ARGS=()
if [ "${REQUIRE_GPU}" = "1" ]; then
  REQ_GPU_ARGS=(--require-gpu)
  if [ "${HAS_GPU}" != "1" ]; then
    stop_session 10 "no graphics card is visible to PyTorch: the 32-bit screen runs on the graphics card, and R4.2 needs NVIDIA's deployed 16-bit arithmetic. Set REQUIRE_GPU=0 to run anyway (the screen then runs on the processor, far slower)"
  fi
fi
if [ "${HAS_GPU}" != "1" ]; then
  flag "no graphics card: the screen runs on the processor (its CPU fallback, said in the summary) and R4.2 cannot be done (it will be 'not decided')"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}; start: ${START_ID}"
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
  stop_session 10 "the Fast weight file was not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 5000000 ]; then
  stop_session 10 "less than 5 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
fi
run_step 00_weights_fast "$(setup_limit 5)" "${PY}" "${SRC}/st_reader.py" "${FAST}" --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
mark_done 00_weights_fast
run_step 00_model_fast "$(setup_limit 5)" "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
mark_done 00_model_fast
if [ "$(until_min "${SETUP_END}")" -lt 0 ]; then
  flag "the set-up and the checks of the inputs took $(elapsed_min) min, more than the plan's ${SETUP_WINDOW_MIN}: the later steps keep their own limits; the session cap cuts the last ones"
fi

# ---- 01: every self-check, then the port check of this start (30 minutes) -------------------------------------------
STEP01_END=$(( $(date +%s) + 60 * LIMIT_01 ))
run_step 01_selfcheck "${LIMIT_01_SELFCHECK_MAX}" "${PY}" "${SRC}/tests/run_all.py" --session3 --session4
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of sessions 1-4 failed (${LOGS}/01_selfcheck.log): nothing of the plan is run"
mark_done 01_selfcheck
run_step 01_selfcheck_5b "${LIMIT_01_S5B_MAX}" env IDEA_A_FAST_WEIGHTS="${FAST}" IDEA_A_S5B_INPUTS="${AUDIT_DIR}/session5b_inputs" "${PY}" "${SRC}/tests/test_session5b.py"
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of session 5, part B, failed (${LOGS}/01_selfcheck_5b.log): nothing of the plan is run"
mark_done 01_selfcheck_5b
run_step 01_selfcheck_6 "${LIMIT_01_S6_MAX}" env IDEA_A_FAST_WEIGHTS="${FAST}" IDEA_A_S6_INPUTS="${IN_DIR}" "${PY}" "${SRC}/tests/test_session6.py"
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of session 6 failed (${LOGS}/01_selfcheck_6.log): nothing of the plan is run"
mark_done 01_selfcheck_6
# The port check: made ONLY by a start that will screen, and counted (plan section 7 c).  src/session6.py port-check
# decides from the ledger and the checkpoint what this start does with the search; it is never skipped as "already
# done" (no stamp is kept for it): its record belongs to this start.
NO_SCREEN_ARGS=()
if [ "${MODE}" != "session" ]; then NO_SCREEN_ARGS=(--no-screen); fi
LEFT_PC="$(until_min "${STEP01_END}")"
[ "${LEFT_PC}" -ge "${PORT_CHECK_MIN_MIN}" ] || stop_session 10 "step 01's ${LIMIT_01} minutes are used before the port check (${LEFT_PC} min left, ${PORT_CHECK_MIN_MIN} needed): nothing is searched"
run_step 01_port_check "${LEFT_PC}" "${PY}" "${SRC}/session6.py" port-check --out "${OUT}" --fast "${FAST}" \
  --start-id "${START_ID}" "${LEDGER_ARGS[@]}" ${REQ_GPU_ARGS[@]+"${REQ_GPU_ARGS[@]}"}
case "${LAST_RC}" in
  0) say "the port check of this start passed: this start may screen" ;;
  3) flag "no port check in this start: it screens nothing ($(json_get "${OUT}/port_check_decision.json" why))"
     NO_SCREEN_ARGS=(--no-screen) ;;
  7) INCOMPLETE=1
     flag "the ledger of rule 3 leaves no room for a port check: this start cannot screen ($(json_get "${OUT}/port_check_decision.json" why)); the search is not continued"
     NO_SCREEN_ARGS=(--no-screen) ;;
  15) stop_session 15 "SESSION STOPPED: THE SCREEN DISAGREES WITH MY COPY (the port check, ${OUT}/port_check_d17.json; PLAN_SESION_6.md section 3): nothing is searched" ;;
  4) stop_session 11 "STOP RULE 2: the zero syndrome gives a correction in my copy or in the port (${OUT}/port_check_d17.json)" ;;
  5) stop_session 13 "a defect before any pass: path 1 computed again is not the stored list, or is not a logical operator (${LOGS}/01_port_check.log; PLAN_SESION_6.md section 1)" ;;
  *) stop_session 10 "the port check did not finish or was refused (exit code ${LAST_RC}; 2 = refused: a pin of the circuits, the ledger, or a checkpoint that cannot be resumed, plan section 7 e; 124 = time limit; ${LOGS}/01_port_check.log): the session stops before the search" ;;
esac

# ---- 02: the search (70 minutes, of which 10 for the checks after the families) -------------------------------------
L_SEARCH="$(cap_now "${LIMIT_SEARCH}")"
if [ "${L_SEARCH}" -lt "${LIMIT_SEARCH}" ]; then
  flag "the limit of the search was cut from ${LIMIT_SEARCH} to ${L_SEARCH} min by the session cap"
fi
SEARCH_T0=$(date +%s)
run_step 02_search "${L_SEARCH}" "${PY}" "${SRC}/session6.py" search --out "${OUT}" --fast "${FAST}" \
  --plan "${PLAN_FILE}" --start-id "${START_ID}" "${LEDGER_ARGS[@]}" ${REQ_GPU_ARGS[@]+"${REQ_GPU_ARGS[@]}"} \
  ${NO_SCREEN_ARGS[@]+"${NO_SCREEN_ARGS[@]}"} --time-limit-min "$(at_least $(( L_SEARCH - SEARCH_CHECKS_MIN )) 1)"
SEARCH_RC="${LAST_RC}"
SEARCH_SUMMARY="${SD}/${TAG}_summary.json"
HITS_TOTAL="$(json_get "${SD}/${TAG}_hits.json" hits_total)"
case "${HITS_TOTAL}" in ''|*[!0-9]*) HITS_TOTAL=0 ;; esac
LIST_TOTAL="$(json_get "${SEARCH_SUMMARY}" list total)"
case "${LIST_TOTAL}" in ''|*[!0-9]*) LIST_TOTAL=0 ;; esac
# timeout returns 124 (137 after its kill) as soon as its limit fired; the search then writes its OWN exit code into
# its summary: that code decides what follows (steps.tsv keeps timeout's); an older summary is not read for it
SEARCH_EXIT="$(json_get "${SEARCH_SUMMARY}" exit_code)"
case "${SEARCH_EXIT}" in ''|*[!0-9]*) SEARCH_EXIT="" ;; esac
SEARCH_SUMMARY_MTIME="$(stat -c %Y "${SEARCH_SUMMARY}" 2>/dev/null || echo 0)"
case "${SEARCH_SUMMARY_MTIME}" in ''|*[!0-9]*) SEARCH_SUMMARY_MTIME=0 ;; esac
SEARCH_CODE="${SEARCH_RC}"
STEP_LIMIT_FIRED=0
case "${SEARCH_RC}" in
  124|137)
    STEP_LIMIT_FIRED=1
    if [ "${SEARCH_SUMMARY_MTIME}" -ge "${SEARCH_T0}" ] && [ -n "${SEARCH_EXIT}" ]; then
      SEARCH_CODE="${SEARCH_EXIT}"
      flag "the search ran past its step limit of ${L_SEARCH} min (timeout's exit code ${SEARCH_RC}): after the signal it ended on its own with exit code ${SEARCH_EXIT}, which decides what follows"
    fi ;;
esac
if [ "${SEARCH_CODE}" != "4" ]; then
  if [ -f "${SD}/${TAG}_SCREEN_DISAGREES.json" ]; then
    SEARCH_CODE=15
  elif [ -f "${SD}/${TAG}_DEFECT.json" ]; then
    SEARCH_CODE=5
  fi
fi
LAST_RC="${SEARCH_CODE}"
case "${SEARCH_CODE}" in
  0|8)
     if [ "${STEP_LIMIT_FIRED}" = "1" ]; then
       INCOMPLETE=1
       flag "the step limit of the search was reached: the search is cut, counted and said (plan section 6)"
     elif [ "$(json_get "${SEARCH_SUMMARY}" all_families_ended)" = "True" ]; then
       mark_done 02_search
     else
       INCOMPLETE=1
       flag "the search did not evaluate every family ($(json_get "${SEARCH_SUMMARY}" cut)): counted and said; the families run in the order A7, A8, R7, A5, A6 (the positive control first), so what was not evaluated is the end of that order"
     fi ;;
  6|124|137)
     INCOMPLETE=1
     flag "the search did not end (exit code ${SEARCH_CODE}; $(json_get "${SEARCH_SUMMARY}" stop_reason)): the search is cut, counted and said (plan section 6)"
     case "$(json_get "${SEARCH_SUMMARY}" time_cut)" in
       ''|None|unreadable) ;;
       *) flag "the search was cut by its own time limit: a later run does NOT continue it (plan section 6)" ;;
     esac
     if [ ! -f "${SD}/${TAG}_hits.json" ]; then
       flag "the search wrote no hit file: whether there are hits is NOT KNOWN (they may be in its checkpoint); NVIDIA's code is not run"
     fi ;;
  4) stop_session 11 "STOP RULE 2: the zero syndrome gives a correction in my copy or in the port (${SEARCH_SUMMARY})" ;;
  15) stop_session 15 "SESSION STOPPED: THE SCREEN DISAGREES WITH MY COPY (${SD}/${TAG}_SCREEN_DISAGREES.json; the passes counted so far stay counted; the checkpoint is never resumed)" ;;
  5) stop_session 13 "a check of the search found a defect (${SD}/${TAG}_DEFECT.json: path 1, the checks after the families, or the two paths)" ;;
  2) stop_session 10 "the search was refused (inputs, the ledger of rule 3, a checkpoint that cannot be resumed (plan section 7 e), the port check of this start, or the screen; ${LOGS}/02_search.log)" ;;
  *) stop_session 10 "the search ended with exit code ${SEARCH_CODE} (1 = error; ${LOGS}/02_search.log)" ;;
esac
case "$(json_get "${SEARCH_SUMMARY}" allowance_ended)" in
  ''|None|unreadable) ;;
  *) flag "the search screens nothing more: $(json_get "${SEARCH_SUMMARY}" allowance_ended) (plan section 3: no batch is screened unless 256 evaluations of the allowance are left); cut: $(json_get "${SEARCH_SUMMARY}" cut)" ;;
esac
case "$(json_get "${SEARCH_SUMMARY}" numbers_as_planned)" in
  True|unreadable|None) ;;
  *) flag "THE SEARCH DID NOT RUN WITH THE PLAN'S NUMBERS: $(json_get "${SEARCH_SUMMARY}" differences_from_plan)" ;;
esac
RESUME_TEXT="$(json_get "${SEARCH_SUMMARY}" resume)"
case "${RESUME_TEXT}" in
  ''|fresh|unreadable|None) ;;
  *) flag "the start of the search: ${RESUME_TEXT} ($(json_get "${SEARCH_SUMMARY}" start_plan note))" ;;
esac
case "$(json_get "${SEARCH_SUMMARY}" screen on_gpu)" in
  True) ;;
  *) flag "the 32-bit screen did not run on a graphics card (its CPU fallback): see the summary" ;;
esac
# plan section 3: the checks after the families come BEFORE rule 4.  When they did not run or did not finish (the
# families were stopped by a signal, or the process was killed inside them), rule 4 is not run in this run
RULE4_OK=1
case "$(json_get "${SEARCH_SUMMARY}" checks)" in
  skipped*|None|unreadable)
    INCOMPLETE=1
    RULE4_OK=0
    flag "the checks after the families did not run or did not finish: rule 4 (R4.2, R4.3, R4.4) is NOT run in this run (plan section 3: the checks come before rule 4); a later run in the mode no-screen makes them and then rule 4" ;;
esac
restore_cublas
if [ "${CUBLAS_BEFORE}" = "__unset__" ]; then CUBLAS_SHOWN="not set"; else CUBLAS_SHOWN="'${CUBLAS_BEFORE}'"; fi
say "CUBLAS_WORKSPACE_CONFIG=:4096:8 was for the 32-bit screen only (steps 01-02); from now on the machine's own setting (${CUBLAS_SHOWN})"
say "hits in all: ${HITS_TOTAL}; on the list of plan section 4: ${LIST_TOTAL}"

# ---- 03: R4.2, NVIDIA's module on the hits of the list only (40 minutes: 10 + 20 + 10; only with hits) -----------
R42_STOP=0
if [ "${LIST_TOTAL}" -gt 0 ] && [ "${RULE4_OK}" = "1" ]; then
  NV_END=$(( $(date +%s) + 60 * LIMIT_NVIDIA ))
  nv_left() { until_min "${NV_END}"; }
  NV_PREPARED=0
  NV_DUMP_RC="none"
  NV_CONFIRM_RC="none"
  NV_RUN=0
  run_step 03a_nvidia_rows 2 "${PY}" "${SRC}/session6.py" nvidia-rows --out "${OUT}" "${LEDGER_ARGS[@]}"
  NV_ROWS_RC="${LAST_RC}"
  case "${NV_ROWS_RC}" in
    0) NV_RUN=1 ;;
    3) INCOMPLETE=1
       flag "the search reports hits on its list, but no file of hits for NVIDIA's module exists: NVIDIA's code is not downloaded or run; R4.2 is 'not decided'" ;;
    9) flag "R4.2 belongs to an earlier run of session 6 (its rows are already counted in the ledger): NVIDIA's code is not run again in the mode '${MODE}'; the summary reads the files of that run when they travelled in session6_prior/ ($(json_get "${ND}/nvidia_plan.json" earlier_files))" ;;
    5) stop_session 13 "the file of hits for NVIDIA's module is not what the search wrote, or holds an all-zero row (${LOGS}/03a_nvidia_rows.log)" ;;
    *) INCOMPLETE=1
       flag "the file of hits for NVIDIA's module could not be read (exit code ${NV_ROWS_RC}): R4.2 is 'not decided'" ;;
  esac
  if [ "${NV_RUN}" = "1" ] && [ "${HAS_GPU}" != "1" ]; then
    INCOMPLETE=1
    flag "there are hits, but no graphics card: R4.2 (NVIDIA's deployed 16-bit arithmetic) is 'not decided'; nothing was reserved in the ledger for it"
    NV_RUN=0
    NV_ROWS_RC=1
  fi
  if [ "${NV_RUN}" = "1" ]; then
    ROW_LINE="$(grep "^NVIDIA_ROWS " "${LOGS}/03a_nvidia_rows.log" | tail -n 1)"
    # shellcheck disable=SC2086
    set -- ${ROW_LINE}
    BASES_NV="${2:-}"; N_ROWS="$(num_or "${3:-}" 0)"; DISTINCT="$(num_or "${4:-}" 0)"
    NV_NPZ="${SD}/${TAG}_hits_for_nvidia.npz"
    NV_JSON="${SD}/${TAG}_hits_for_nvidia.json"
    say "R4.2: ${DISTINCT} distinct hits, ${N_ROWS} rows per basis (${BASES_NV}); of the ${LIMIT_NVIDIA} minutes: ${NV_SETUP_MIN} for the set-up, ${NV_DUMP_MIN} for the dump, ${NV_CONFIRM_MIN} for the comparison"
    # (1) the set-up: 10 minutes
    run_step 03b_setup_nvidia "$(at_least "$(at_most "${NV_SETUP_MIN}" "$(nv_left)")" 1)" env IDEA_A_SETUP_PART=nvidia IDEA_A_SETUP_MODE="${IDEA_A_SETUP_MODE:-auto}" \
      IDEA_A_WORK="${WORK}" IDEA_A_PYTHON="${PY}" bash "${AUDIT_DIR}/vm/setup.sh"
    SETUP_RC="${LAST_RC}"
    if [ -f "${WORK}/setup_env.sh" ]; then
      # shellcheck disable=SC1091
      . "${WORK}/setup_env.sh"
      NVIDIA_DIR="${IDEA_A_NVIDIA_DIR:-${NVIDIA_DIR}}"
    fi
    HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD 2>/dev/null || echo none)"
    if [ "${SETUP_RC}" != "0" ] || [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ] || [ -z "${BASES_NV}" ] || [ "${N_ROWS}" -lt 1 ]; then
      INCOMPLETE=1
      flag "NVIDIA's code could not be prepared (set-up exit code ${SETUP_RC}; clone at ${HEAD_NOW}); R4.2 is 'not decided'; nothing was reserved in the ledger for it"
    else
      mark_done 03b_setup_nvidia
      NV_PREPARED=1
      NVIDIA_CLONED="yes, at the pinned commit ${NVIDIA_COMMIT}, because the search left hits on its list"
      flag "NVIDIA's repository was cloned at the pinned commit because the search left hits on its list; NVIDIA's code runs on the hit rows of the list only (no zero-syndrome row, no calibration row), with the machine's own cuBLAS setting (CUBLAS_WORKSPACE_CONFIG ${CUBLAS_SHOWN})"
    fi
    # (2) the dump: 20 minutes; NVIDIA's rows are reserved in the ledger of rule 3 BEFORE it is launched (write-ahead)
    if [ "${NV_PREPARED}" = "1" ]; then
      LIMIT_DUMP="$(at_most "${NV_DUMP_MIN}" $(( $(nv_left) - NV_CONFIRM_NEEDS_MIN - NV_BOOKKEEPING_MIN )))"
      if [ "${LIMIT_DUMP}" -lt "${NV_DUMP_NEEDS_MIN}" ]; then
        INCOMPLETE=1
        flag "NVIDIA's module was not started: ${LIMIT_DUMP} min were left for it in R4.2's ${LIMIT_NVIDIA} minutes (at least ${NV_DUMP_NEEDS_MIN} needed): R4.2 is 'not decided'; nothing was reserved in the ledger for it"
      else
        run_step 03c_reserve 2 "${PY}" "${SRC}/session6.py" nvidia-reserve --out "${OUT}" "${LEDGER_ARGS[@]}"
        if [ "${LAST_RC}" != "0" ]; then
          INCOMPLETE=1
          flag "NVIDIA's rows could not be reserved in the ledger of rule 3 (exit code ${LAST_RC}; ${LOGS}/03c_reserve.log): the dump is not launched; R4.2 is 'not decided'"
        else
          mark_done 03c_reserve
          RUNNER_TIMEOUT="$(at_least "$(at_most $(( (LIMIT_DUMP - 3) / 4 )) 20)" 2)"
          run_step 03d_dump "${LIMIT_DUMP}" "${PY}" "${SRC}/reference_dump.py" \
            --repo "${NVIDIA_DIR}" --weights "fast=${FAST}" --out "${ND}/ref_nvidia" \
            --distances "${D}" --bases "${BASES_NV}" --ps "${PS_LIST}" --shots "${N_ROWS}" --calib-shots 0 --no-zero-row \
            --logit-shots "${N_ROWS}" --shots-file "${NV_NPZ}" --device auto \
            --variants fp64,asshipped,asshipped_nocompile --runner auto \
            --runner-timeout-min "${RUNNER_TIMEOUT}" --resume --batch-exact "${BATCH_EXACT}"
          NV_DUMP_RC="${LAST_RC}"
          if [ "${NV_DUMP_RC}" = "0" ]; then
            mark_done 03d_dump
          else
            INCOMPLETE=1
            flag "NVIDIA's module on the hits ended with exit code ${NV_DUMP_RC} (2 = something is missing, see ${ND}/ref_nvidia/MANIFEST.json; 124 = time limit): its rows are already counted in the ledger"
          fi
          # (3) the comparison: 10 minutes (the outcome and the passes counted apart inside them)
          if [ ! -f "${ND}/ref_nvidia/MANIFEST.json" ]; then
            INCOMPLETE=1
            flag "NVIDIA's module left no dump: R4.2 is 'not decided'"
          else
            LIMIT_CONF="$(at_most $(( NV_CONFIRM_MIN - NV_BOOKKEEPING_MIN )) $(( $(nv_left) - NV_BOOKKEEPING_MIN )))"
            if [ "${LIMIT_CONF}" -lt "${NV_CONFIRM_NEEDS_MIN}" ]; then
              INCOMPLETE=1
              flag "confirm_hits.py was not started: ${LIMIT_CONF} min were left for it in R4.2's ${LIMIT_NVIDIA} minutes: R4.2 is 'not decided'"
            else
              # my 16-bit emulation (information only in sessions 2-4) is skipped, as in session 5, part B
              run_step 03e_confirm "${LIMIT_CONF}" "${PY}" "${SRC}/confirm_hits.py" \
                --dump "${ND}/ref_nvidia" --hits-npz "${NV_NPZ}" --hits-json "${NV_JSON}" \
                --weights "${FAST}" --expect-sha256 "${FAST_SHA}" --out "${ND}/confirm_nvidia" --margin "${MARGIN_FAST}" \
                --ps "${PS_LIST}" --no-zero-row --no-emulation
              NV_CONFIRM_RC="${LAST_RC}"
              case "${NV_CONFIRM_RC}" in
                30|0|7) mark_done 03e_confirm ;;
                1) flag "the comparison found A FAILED HARD CHECK (circuit, network input, PyMatching-alone decision or double-precision decisions differ from NVIDIA's code: a defect, rule 1): see ${ND}/confirm_nvidia/confirm_table.txt" ;;
                *) flag "the comparison with NVIDIA's module ended with exit code ${NV_CONFIRM_RC} (9 = a program error, not a difference of NVIDIA's module; 124 = time limit)" ;;
              esac
            fi
          fi
        fi
      fi
    fi
  fi
  # the outcome of R4.2, mechanically (plan section 4): (a) it ran; (b) a hard check failed; (c) anything else
  if [ "${NV_ROWS_RC}" = "0" ] || [ "${NV_ROWS_RC}" = "1" ]; then
    run_step 03f_outcome 1 "${PY}" "${SRC}/session6.py" nvidia-outcome --out "${OUT}" "${LEDGER_ARGS[@]}" \
      --prepared "${NV_PREPARED}" --dump-rc "${NV_DUMP_RC}" --confirm-rc "${NV_CONFIRM_RC}"
    case "${LAST_RC}" in
      0) say "R4.2 ran: every case of the dump is complete and the comparison ended with its code 30 or 0" ;;
      11) R42_STOP=1 ;;
      3) INCOMPLETE=1
         flag "R4.2 is 'not decided' ($(json_get "${ND}/r42_outcome.json" reasons)): R4.3 and R4.4 run; the one further run of plan section 5 may repeat R4.2 on the whole list (mode repeat-r42) if the cap leaves room for it" ;;
      *) INCOMPLETE=1
         flag "the outcome of R4.2 could not be written (exit code ${LAST_RC}; ${LOGS}/03f_outcome.log): R4.2 is 'not decided'" ;;
    esac
    if [ "${NV_CONFIRM_RC}" = "1" ]; then R42_STOP=1; fi
    run_step 03g_nvidia_passes "${NV_BOOKKEEPING_MIN}" "${PY}" "${SRC}/session6.py" nvidia-passes --out "${OUT}" "${LEDGER_ARGS[@]}"
    case "${LAST_RC}" in 0|3) ;; *) flag "what NVIDIA's records say ran could not be counted apart (exit code ${LAST_RC}; ${LOGS}/03g_nvidia_passes.log)" ;; esac
  fi
elif [ "${LIST_TOTAL}" -gt 0 ]; then
  say "there are ${LIST_TOTAL} hits on the list, but the checks after the families did not run: NVIDIA's code is not downloaded or run, and R4.3 and R4.4 are not run in this run (flagged above)"
else
  say "no hit on the list: NVIDIA's code is not downloaded or run in this session; R4.3 and R4.4 have nothing to certify"
fi
if [ "${R42_STOP}" = "1" ]; then
  stop_session 11 "PLAN_SESION_6.md section 4, R4.2: a failed hard check on NVIDIA's module is a defect and stops the session (rule 1); R4.3 and R4.4 are not run; the author decides with the HARD lines in front of him"
fi

# ---- 04: R4.3 (120 minutes) and 05: R4.4 (40 minutes), only with hits and after the checks after the families -------
if [ "${LIST_TOTAL}" -gt 0 ] && [ "${RULE4_OK}" = "1" ]; then
  L_R43="$(cap_now "${LIMIT_R43}")"
  if [ "${L_R43}" -lt "${LIMIT_R43}" ]; then
    flag "R4.3's limit was cut from ${LIMIT_R43} to ${L_R43} min by the session cap"
  fi
  # the memory guard of session 4 (src/session4.py MemoryGuardClock) stops the R4.3 process cleanly (exit code 6, the
  # cut 'stopped by a memory', checkpoint written) and the step is started again here INSIDE THE SAME LIMIT; no
  # finished certificate is made twice; a certificate cut by the guard is made again, and its passes come from what
  # the rows of the search left unused (plan section 7 d)
  R43_T0=$(date +%s)
  R43_STARTS=0
  R43_MEMORY_STOPS=0
  R43_MEMORY_END=0
  while :; do
    R43_LEFT=$(( L_R43 - ( $(date +%s) - R43_T0 + 59 ) / 60 ))
    if [ "${R43_LEFT}" -lt 1 ]; then
      break
    fi
    R43_STARTS=$(( R43_STARTS + 1 ))
    R43_MEMORY_END=0
    run_step 04_r43 "${R43_LEFT}" "${PY}" "${SRC}/session6.py" r43 --out "${OUT}" --fast "${FAST}" "${LEDGER_ARGS[@]}" \
      --time-limit-min "$(at_least $(( R43_LEFT - R43_RESERVE_MIN )) 1)"
    [ "${LAST_RC}" = "6" ] || break
    case "$(json_get "${OUT}/rule4/r43_results.json" cut)" in
      "stopped by a memory"*) ;;
      *) break ;;
    esac
    R43_MEMORY_STOPS=$(( R43_MEMORY_STOPS + 1 ))
    R43_MEMORY_END=1
    R43_MADE="$(num_or "$(json_get "${OUT}/rule4/r43_starts.json" last certificates_finished_in_this_start)" 0)"
    if [ "${R43_MADE}" -lt 1 ]; then
      flag "R4.3's memory guard stopped start ${R43_STARTS} before it finished one certificate: R4.3 is not started again"
      break
    fi
    if [ $(( L_R43 - ( $(date +%s) - R43_T0 + 59 ) / 60 - R43_RESERVE_MIN - R43_PY_RESERVE_MIN )) -lt "${R43_RESTART_MIN_MIN}" ]; then
      say "R4.3: its memory guard stopped start ${R43_STARTS}; less than ${R43_RESTART_MIN_MIN} min of certificates would be left of R4.3's ${L_R43}: not started again"
      break
    fi
    say "R4.3: its memory guard stopped start ${R43_STARTS} after ${R43_MADE} certificates (all kept in the checkpoint); started again inside the same ${L_R43} min"
  done
  if [ "${R43_MEMORY_STOPS}" -gt 0 ]; then
    flag "R4.3 ran in ${R43_STARTS} starts inside its ${L_R43} min ($(( ( $(date +%s) - R43_T0 ) / 60 )) min used): its memory guard stopped the process ${R43_MEMORY_STOPS} times; no finished certificate was made twice; a certificate cut by the guard was made again and its passes were taken from what the rows of the search left unused (plan section 7 d); each start is in rule4/r43_starts.json"
  fi
  R43_RESULTS_FRESH=0
  case "${LAST_RC}" in
    0) mark_done 04_r43
       R43_RESULTS_FRESH=1 ;;
    3) say "R4.3: no hit on the list" ;;
    5) stop_session 13 "a defect in R4.3 (${OUT}/rule4/DEFECT_r43.json: the re-evaluation does not give a hit's symptom, the two paths disagree, or a certificate module contradicted itself)" ;;
    6) if [ "${R43_MEMORY_END}" = "1" ]; then
         R43_RESULTS_FRESH=1
         INCOMPLETE=1
       else
         INCOMPLETE=1
         flag "R4.3 did not complete (exit code 6; ${LOGS}/04_r43.log): the hits without R4.3 are 'not decided'"
       fi ;;
    *) INCOMPLETE=1
       flag "R4.3 did not complete (exit code ${LAST_RC}; ${LOGS}/04_r43.log): the hits without R4.3 are 'not decided'" ;;
  esac
  if [ "${R43_RESULTS_FRESH}" = "1" ]; then
    R43_CUT="$(json_get "${OUT}/rule4/r43_results.json" cut)"
    case "${R43_CUT}" in
      ''|None|unreadable) ;;
      *) INCOMPLETE=1
         flag "R4.3 did not reach every hit of the list: ${R43_CUT}; the hits not reached are 'not decided' (counted)" ;;
    esac
    case "$(json_get "${OUT}/rule4/r43_results.json" no_pass_left)" in
      ''|0|None|unreadable) ;;
      *) INCOMPLETE=1
         flag "R4.3: $(json_get "${OUT}/rule4/r43_results.json" no_pass_left) hit(s) are 'not decided' because no pass was left for a certificate that no row of the plan's table foresees (plan section 7 d)" ;;
    esac
    case "$(json_get "${OUT}/rule4/r43_results.json" backend fallback)" in
      True) flag "R4.3 used the fallback (mpmath interval arithmetic), not MPFR" ;;
    esac
  fi
  L_R44="$(cap_now "${LIMIT_R44}")"
  if [ "${L_R44}" -lt "${LIMIT_R44}" ]; then
    flag "R4.4's limit was cut from ${LIMIT_R44} to ${L_R44} min by the session cap"
  fi
  run_step 05_r44 "${L_R44}" "${PY}" "${SRC}/session6.py" r44 --out "${OUT}" --fast "${FAST}" --max-events auto \
    "${LEDGER_ARGS[@]}" --time-limit-min "$(at_least $(( L_R44 - R44_RESERVE_MIN )) 1)"
  case "${LAST_RC}" in
    0) mark_done 05_r44
       R44_CUT="$(json_get "${OUT}/rule4/r44_results.json" cut)"
       case "${R44_CUT}" in
         ''|None|unreadable) ;;
         *) INCOMPLETE=1
            flag "R4.4 did not reach every (hit, p) of the list: ${R44_CUT}; those not reached are 'not decided' (counted)" ;;
       esac
       case "$(json_get "${OUT}/rule4/r44_results.json" complete)" in
         True) ;;
         *) INCOMPLETE=1
            flag "R4.4 is not complete (see rule4/r44_results.json): the (hit, p) without R4.4 are 'not decided'" ;;
       esac
       case "$(json_get "${OUT}/rule4/r44_results.json" max_events)" in
         24) ;;
         *) flag "R4.4 decided at most $(json_get "${OUT}/rule4/r44_results.json" max_events) events (the memory condition for 24 did not hold)" ;;
       esac
       say "the matcher's guarantee inside R4.4 (after its certificates): $(json_get "${OUT}/rule4/r44_results.json" a2 backend); verdicts $(json_get "${OUT}/rule4/r44_results.json" a2 verdicts)"
       case "$(json_get "${OUT}/rule4/r44_results.json" a2 not_reached)" in
         ''|0|None|unreadable) ;;
         *) flag "the comparison with the matcher's guarantee was not reached inside R4.4's limit for $(json_get "${OUT}/rule4/r44_results.json" a2 not_reached) decided (hit, p): the certificates are not affected; the one further run can compute it" ;;
       esac ;;
    3) say "R4.4: no hit on the list" ;;
    5) stop_session 13 "a defect in R4.4 (${OUT}/rule4/DEFECT_r44.json: an oracle refused its graph, or the re-evaluation does not give a hit's symptom)" ;;
    2) INCOMPLETE=1
       flag "R4.4 was refused (${LOGS}/05_r44.log; part A's module src/s5a_radius.py is needed for the comparison with the matcher's guarantee, PLAN_SESION_6.md sections 0 and 4): the (hit, p) without R4.4 are 'not decided'" ;;
    *) INCOMPLETE=1
       flag "R4.4 did not complete (exit code ${LAST_RC}; ${LOGS}/05_r44.log): the (hit, p) without R4.4 are 'not decided'" ;;
  esac
fi

# ---- 06: the summary (10 minutes) ----------------------------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran); NVIDIA cloned: ${NVIDIA_CLONED}"
if [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; SOME DID NOT COMPLETE (read the flags)" "verdicts that depend on an incomplete step are 'not decided'"
else
  write_summary "THE STEPS ENDED" "all steps of PLAN_SESION_6.md ran (mode ${MODE})"
fi
say "Nothing was shut down or deleted. The author decides what happens next."
case "${SUMMARY_RC}" in
  11) exit 11 ;;
  13) exit 13 ;;
  15) exit 15 ;;
  21) exit 21 ;;
esac
if [ "${INCOMPLETE}" = "1" ]; then exit 14; fi
case "${SUMMARY_RC}" in
  20) exit 20 ;;
  0) exit 0 ;;
  *) exit 14 ;;
esac
