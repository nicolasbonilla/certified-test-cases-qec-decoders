#!/usr/bin/env bash
# =============================================================================
# run_session7a.sh -- the ordered steps of PART A of the SEVENTH session of "Idea A" (PLAN_SESION_7.md, sixth text
#                     of 2026-11-25, written before any code of the session ran).  CLOUD MACHINE ONLY (the private
#                     Kaggle notebook ideaa-session-7a, WITHOUT a graphics card).  Run vm/setup.sh first with
#                     IDEA_A_SETUP_PART=base (our own packages only; NVIDIA's repository is NOT cloned in part A).
#
# What it does, in the plan's order (src/session7.py, one command per step):
#   00   the rules gate FIRST: the author's acceptance of stop rule 1 (src/rules_gate.py, unchanged); then
#        PLAN_SESION_7.md and its SHA-256 (pinned as ONE constant, src/s7_core.py PLAN7_SHA256, read from there), the
#        declaration of earlier runs (SESSION7_EARLIER_RUNS.txt: 0 for part A), mpmath, gmpy2==2.2.1, the six pinned
#        inputs (session7_inputs/) with the candidates file, part A's module of session 5 (src/s5a_radius.py), the
#        prior of rule 3 read from the pinned ledger of session 6 (493,165), the Fast weight file (parse, SHA-256,
#        architecture)
#   01   self-checks: those of session 6 (src/tests/test_session6.py: the modules of rule 4 that session 7 calls as
#        they are) and those of session 7 (src/tests/test_session7.py --real: a random network of the same
#        architecture on the real circuits at d = 21; no pass of the released weights)
#   02   the candidates: the gate on the circuits (the four circuits at d = 21 and the numbers of mechanisms against
#        their pins; path 1 of each basis is a chain of 21 mechanisms from boundary to boundary) BEFORE any pass; stop
#        rule 2 at d = 21 (its two passes counted in the ledger of rule 3, before each); the 148 candidates, one
#        double-precision pass each, each counted first
#   only if there are hits:
#   03   R4.3 in the order (number of faults, basis X then Z, order of the file), under the memory guard of session 4
#        (restarts inside the same limit)
#   04   R4.4 in the same order, with the comparison with W_min / 2 after its certificates
#   05   src/session7.py summarize --part a: SESSION7A_SUMMARY.txt and session7a_summary.json (it only formats)
#
# Time (PLAN_SESION_7.md section 6, minutes): 15; 30; 30; 150; 40; 10: 275 in all.  Time a step does not use is NOT
# moved to another step.  SESSION_CAP_MIN (540, never more: no step runs past 9 hours) bounds everything.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  NVIDIA's code is NOT downloaded in part A.
#
# Exit code (plan section 6):
#            0  = all steps ran and no hit
#            20 = hits, none with the two proofs
#            21 = AT LEAST ONE HIT WITH THE TWO PROOFS, R4.3 and R4.4 at the same p (read SESSION7A_SUMMARY.txt)
#            14 = the steps ended with something not decided
#            10 = stopped early: a refused start, a failed self-check, a step that could not run
#            11 = stopped by rule 2: a correction on the zero syndrome
#            13 = stopped: a defect
#
# Environment variables (all optional): IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT, FAST_WEIGHTS, SESSION_CAP_MIN=540,
# IDEA_A_SESSION_T0, IDEA_A_PYTHON, FORCE=0
# =============================================================================
set -uo pipefail

PART="a"
AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_7.md"
IN_DIR="${AUDIT_DIR}/session7_inputs"
S6_IN_DIR="${AUDIT_DIR}/session6_inputs"
DECL_FILE="${AUDIT_DIR}/SESSION7_EARLIER_RUNS.txt"
S7_PRIOR_DIR="${AUDIT_DIR}/session7_prior"
PRIOR_ARGS=()
PRIOR_SET=0
if [ -d "${S7_PRIOR_DIR}" ]; then
  PRIOR_ARGS=(--prior-dir "${S7_PRIOR_DIR}")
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
WEIGHTS_DIR="${IDEA_A_WEIGHTS:-${WORK}/weights}"
OUT="${IDEA_A_OUT:-${WORK}/session7a}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"

D=21                                           # PLAN_SESION_7.md: one distance
CD="${OUT}/candidates"                         # src/s7_core.py cand_dir
FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
PIN_MPMATH="1.3.0"
PIN_GMPY2="2.2.1"                              # src/s3_common.py GMPY2_PIN (MPFR for R4.3)

FORCE="${FORCE:-0}"
# PLAN_SESION_7.md section 6: the step limits of part A in minutes (275 in all; src/s7_core.py STEP_LIMITS_A_MIN,
# checked by the self-checks); time a step does not use is not moved to another step
SETUP_WINDOW_MIN=15
LIMIT_01=30
LIMIT_CANDIDATES=30
LIMIT_R43=150
LIMIT_R44=40
LIMIT_SUMMARY=10
# inside the steps (implementation choices, not in the plan)
LIMIT_01_S6_MAX=10                             # the self-checks of session 6 (174 s on Kaggle without a graphics card)
CAND_RESERVE_MIN=3                             # of the 30 minutes: what the step keeps to write its files after a cut
R43_RESERVE_MIN=5
R43_RESTART_MIN_MIN=4
R43_PY_RESERVE_MIN=3                           # s6_rule4.R43_STEP_RESERVE_MIN
R44_RESERVE_MIN=2
SUMMARY_RESERVE_MIN="${LIMIT_SUMMARY}"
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

mkdir -p "${OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session7a.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
STEP_STAMP="none none"
CODE_HASH=""
MACHINE_TEXT="no graphics card is used in part A"
RULES_SHA="not computed"
PLAN_SHA="not computed"
EARLIER_RUNS="not read"
INCOMPLETE=0
if [ -f "${OUT}/flags.txt" ]; then
  mv "${OUT}/flags.txt" "${OUT}/flags.previous.$(date +%s).txt"
fi
: > "${OUT}/flags.txt"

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

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]   (as in run_session6.sh)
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
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/session7.py" ]; then
    printf 'IDEA A -- SESSION 7, PART A -- SUMMARY\nstatus       : %s\nreason       : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION7A_SUMMARY.txt"
    cat "${OUT}/SESSION7A_SUMMARY.txt"
    SUMMARY_RC=1
    return 0
  fi
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/session7.py" summarize --part "${PART}" \
    --out "${OUT}" --inputs-dir "${IN_DIR}" --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" \
    --plan-sha "${PLAN_SHA}" --code-hash "${CODE_HASH}" --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" \
    --gpu "${MACHINE_TEXT}" --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" --declared "${EARLIER_RUNS}" \
    --stop-code "${stop_code}" > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/SESSION7A_SUMMARY.txt" ]; then
    printf 'IDEA A -- SESSION 7, PART A -- SUMMARY\nstatus       : %s\nreason       : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION7A_SUMMARY.txt"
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
say "Idea A, session 7, part A (no graphics card).  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- 00: the rules gate first, then the set-up and the checks of the inputs (15 minutes) ---------------------------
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
  stop_session 10 "PLAN_SESION_7.md is not next to src/ and vm/ (${PLAN_FILE}): the session cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
PLAN_PIN="$("${PY}" "${SRC}/session7.py" plan-pin 2>/dev/null | tail -n 1)"      # the ONE constant: src/s7_core.py
say "plan of the session: ${PLAN_FILE}; SHA-256 ${PLAN_SHA}; pinned in src/s7_core.py: ${PLAN_PIN}"
if [ -z "${PLAN_PIN}" ] || [ "${PLAN_SHA}" != "${PLAN_PIN}" ]; then
  stop_session 10 "PLAN_SESION_7.md has SHA-256 ${PLAN_SHA}, but the code pins ${PLAN_PIN:-nothing readable}: a changed plan needs the code to pin it first (src/s7_core.py PLAN7_SHA256); the session does not start"
fi
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

EARLIER_RUNS="$("${PY}" "${SRC}/session7.py" declaration --file "${DECL_FILE}" 2>&1 | tail -n 1)"
case "${EARLIER_RUNS}" in
  ''|*[!0-9]*) stop_session 10 "the declaration of earlier runs of session 7 (${DECL_FILE}) is missing or malformed: ${EARLIER_RUNS}. It must hold one line 'earlier_runs_of_session7: N' (0 for part A; kaggle/PASOS_KAGGLE_S7.md)" ;;
esac
say "earlier runs of session 7 declared: ${EARLIER_RUNS}; session7_prior/ present: ${PRIOR_SET}"
if [ "${EARLIER_RUNS}" != "0" ] || [ "${PRIOR_SET}" = "1" ]; then
  flag "part A is the FIRST run of session 7 (every candidate is evaluated once): an earlier run is declared (${EARLIER_RUNS}) or session7_prior/ is present (${PRIOR_SET}); the input check decides (it refuses when a ledger of session 7 travels)"
fi
# every command that opens the ledger gets the same arguments (the prior must be the same in every step)
LEDGER_ARGS=(--part "${PART}" --inputs-dir "${IN_DIR}" --earlier-runs "${EARLIER_RUNS}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"})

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
  "") flag "gmpy2 could not be installed (${LOGS}/00_gmpy2.log): R4.3 uses the fallback, mpmath interval arithmetic (slower), within its ${LIMIT_R43} minutes" ;;
  *) flag "gmpy2 ${GMPY2_NOW} is installed, not the pinned ${PIN_GMPY2} (pip could not change it): R4.3 uses it (MPFR rounds correctly in any version); the summary records the version" ;;
esac

if [ ! -f "${SRC}/s5a_radius.py" ]; then
  stop_session 10 "src/s5a_radius.py (part A's module of session 5 for the matcher's guarantee) is missing: the session refuses to start without it (PLAN_SESION_7.md section 4)"
fi
"${PY}" "${SRC}/session7.py" check-inputs --out "${OUT}" --plan "${PLAN_FILE}" --rules "${RULES_FILE}" \
  "${LEDGER_ARGS[@]}" > "${LOGS}/00_inputs.log" 2>&1
INPUTS_RC=$?
sed 's/^/        | /' "${LOGS}/00_inputs.log"
if [ "${INPUTS_RC}" != "0" ]; then
  stop_session 10 "the inputs of PLAN_SESION_7.md section 1 are missing or are not the pinned files, the candidates file is not the 41 + 41 + 41 + 25 of the plan, the plan's tables do not add up, part A's module of session 5 is missing, or an earlier run of session 7 exists (part A is the first run) (session7.py check-inputs exit code ${INPUTS_RC}; ${LOGS}/00_inputs.log); kaggle/PASOS_KAGGLE_S7.md"
fi
if [ "${RULES_SHA}" != "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a" ]; then
  flag "REGLAS_DE_PARADA.md has SHA-256 ${RULES_SHA}, not the file accepted on 2026-11-16 (e93c4866...58245a); rules_gate.py found the acceptance of stop rule 1"
fi
TORCH_LINE="$("${PY}" -c 'import torch; print("PyTorch %s; a graphics card is visible: %s" % (torch.__version__, torch.cuda.is_available()))' 2>/dev/null | tail -n 1)"
if [ -z "${TORCH_LINE}" ]; then
  stop_session 10 "PyTorch could not be imported by ${PY} (the modules of earlier sessions that part A calls import it)"
fi
MACHINE_TEXT="no graphics card is used in part A (${TORCH_LINE})"
say "python: ${PY}; code hash: ${CODE_HASH}; ${TORCH_LINE}"
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
  stop_session 10 "the Fast weight file was not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 2000000 ]; then
  stop_session 10 "less than 2 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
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

# ---- 01: the self-checks (30 minutes): a random network, never the released weights ---------------------------------
STEP01_END=$(( $(date +%s) + 60 * LIMIT_01 ))
run_step 01_selfcheck_6 "${LIMIT_01_S6_MAX}" env IDEA_A_FAST_WEIGHTS="${FAST}" IDEA_A_S6_INPUTS="${S6_IN_DIR}" "${PY}" "${SRC}/tests/test_session6.py"
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of session 6 failed (${LOGS}/01_selfcheck_6.log; they exercise the modules of rule 4 that session 7 calls as they are): nothing of the plan is run"
mark_done 01_selfcheck_6
LEFT_01="$(until_min "${STEP01_END}")"
[ "${LEFT_01}" -ge 3 ] || stop_session 10 "step 01's ${LIMIT_01} minutes are used before the self-checks of session 7 (${LEFT_01} min left): nothing of the plan is run"
run_step 01_selfcheck_7 "${LEFT_01}" env IDEA_A_S7_INPUTS="${IN_DIR}" "${PY}" "${SRC}/tests/test_session7.py" --real
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of session 7 failed (${LOGS}/01_selfcheck_7.log): nothing of the plan is run"
mark_done 01_selfcheck_7

# ---- 02: the gate on the circuits, stop rule 2, the 148 candidates (30 minutes) -------------------------------------
L_CAND="$(cap_now "${LIMIT_CANDIDATES}")"
if [ "${L_CAND}" -lt "${LIMIT_CANDIDATES}" ]; then
  flag "the limit of the candidates step was cut from ${LIMIT_CANDIDATES} to ${L_CAND} min by the session cap"
fi
run_step 02_candidates "${L_CAND}" "${PY}" "${SRC}/session7.py" candidates --out "${OUT}" --fast "${FAST}" \
  --plan "${PLAN_FILE}" "${LEDGER_ARGS[@]}" --time-limit-min "$(at_least $(( L_CAND - CAND_RESERVE_MIN )) 1)"
CAND_RC="${LAST_RC}"
RESULTS_JSON="${CD}/s7_candidates_results.json"
HITS_JSON="${CD}/s7_hits.json"
N_HITS="$(json_get "${HITS_JSON}" n_hits)"
case "${N_HITS}" in ''|*[!0-9]*) N_HITS=0 ;; esac
case "${CAND_RC}" in
  0|8) mark_done 02_candidates ;;
  4) stop_session 11 "STOP RULE 2: the zero syndrome gives a correction in my copy at d = ${D} (${CD}/s7_gate.json): no candidate is evaluated" ;;
  5) stop_session 13 "a defect before any pass: path 1 of a basis is not a chain of 21 mechanisms from boundary to boundary whose sum has an empty syndrome and flips the observable, or a candidate is not a set of faults (${OUT}/DEFECT_candidates.json; ${LOGS}/02_candidates.log; PLAN_SESION_7.md section 1)" ;;
  2) stop_session 10 "the candidates step was refused before any pass: an input is not the pinned file, a circuit at d = ${D} or a number of mechanisms is not the one session 5, part B, recorded, the plan is not the pinned text, or the ledger of rule 3 refuses (${LOGS}/02_candidates.log)" ;;
  6|124|137)
     INCOMPLETE=1
     flag "the candidates step did not end (exit code ${CAND_RC}; evaluated: $(json_get "${RESULTS_JSON}" n_evaluated) of 148): what was not evaluated is 'not decided' and is said; part B does not start on an incomplete part A" ;;
  *) stop_session 10 "the candidates step ended with exit code ${CAND_RC} (1 = error; ${LOGS}/02_candidates.log)" ;;
esac
if [ "$(json_get "${RESULTS_JSON}" complete)" != "True" ]; then
  INCOMPLETE=1
  if [ "${CAND_RC}" = "0" ] || [ "${CAND_RC}" = "8" ]; then
    flag "the results file does not say that every candidate was evaluated (${RESULTS_JSON})"
  fi
fi
say "candidates evaluated: $(json_get "${RESULTS_JSON}" n_evaluated) of 148; hits: ${N_HITS}"

# ---- 03: R4.3 (150 minutes) and 04: R4.4 (40 minutes), only with hits -----------------------------------------------
if [ "${N_HITS}" -gt 0 ]; then
  L_R43="$(cap_now "${LIMIT_R43}")"
  if [ "${L_R43}" -lt "${LIMIT_R43}" ]; then
    flag "R4.3's limit was cut from ${LIMIT_R43} to ${L_R43} min by the session cap"
  fi
  # the memory guard of session 4 (src/session4.py MemoryGuardClock) stops the R4.3 process cleanly (exit code 6, the
  # cut 'stopped by a memory', checkpoint written) and the step is started again here INSIDE THE SAME LIMIT; no
  # finished certificate is made twice; a certificate cut by the guard is made again, and its three passes are counted
  # too, within what the plan's table leaves unused (241; src/s7_ledger.py)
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
    run_step 03_r43 "${R43_LEFT}" "${PY}" "${SRC}/session7.py" r43 --out "${OUT}" --fast "${FAST}" "${LEDGER_ARGS[@]}" \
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
    flag "R4.3 ran in ${R43_STARTS} starts inside its ${L_R43} min ($(( ( $(date +%s) - R43_T0 ) / 60 )) min used): its memory guard stopped the process ${R43_MEMORY_STOPS} times; no finished certificate was made twice; a certificate cut by the guard was made again and its passes were counted under their own uses, within what the plan's table leaves unused; each start is in rule4/r43_starts.json"
  fi
  R43_RESULTS_FRESH=0
  case "${LAST_RC}" in
    0) mark_done 03_r43
       R43_RESULTS_FRESH=1 ;;
    3) say "R4.3: no hit" ;;
    5) stop_session 13 "a defect in R4.3 (${OUT}/rule4/DEFECT_r43.json: the re-evaluation does not give a hit's symptom, the two paths disagree, or a certificate module contradicted itself)" ;;
    6) if [ "${R43_MEMORY_END}" = "1" ]; then
         R43_RESULTS_FRESH=1
         INCOMPLETE=1
       else
         INCOMPLETE=1
         flag "R4.3 did not complete (exit code 6; ${LOGS}/03_r43.log): the hits without R4.3 are 'not decided'"
       fi ;;
    *) INCOMPLETE=1
       flag "R4.3 did not complete (exit code ${LAST_RC}; ${LOGS}/03_r43.log): the hits without R4.3 are 'not decided'" ;;
  esac
  if [ "${R43_RESULTS_FRESH}" = "1" ]; then
    R43_CUT="$(json_get "${OUT}/rule4/r43_results.json" cut)"
    case "${R43_CUT}" in
      ''|None|unreadable) ;;
      *) INCOMPLETE=1
         flag "R4.3 did not reach every hit: ${R43_CUT}; the hits not reached are 'not decided' (counted)" ;;
    esac
    case "$(json_get "${OUT}/rule4/r43_results.json" no_pass_left)" in
      ''|0|None|unreadable) ;;
      *) INCOMPLETE=1
         flag "R4.3: $(json_get "${OUT}/rule4/r43_results.json" no_pass_left) hit(s) are 'not decided' because no pass was left for a certificate that no row of the plan's table plans" ;;
    esac
    case "$(json_get "${OUT}/rule4/r43_results.json" backend fallback)" in
      True) flag "R4.3 used the fallback (mpmath interval arithmetic), not MPFR" ;;
    esac
  fi
  L_R44="$(cap_now "${LIMIT_R44}")"
  if [ "${L_R44}" -lt "${LIMIT_R44}" ]; then
    flag "R4.4's limit was cut from ${LIMIT_R44} to ${L_R44} min by the session cap"
  fi
  run_step 04_r44 "${L_R44}" "${PY}" "${SRC}/session7.py" r44 --out "${OUT}" --fast "${FAST}" --max-events auto \
    "${LEDGER_ARGS[@]}" --time-limit-min "$(at_least $(( L_R44 - R44_RESERVE_MIN )) 1)"
  case "${LAST_RC}" in
    0) mark_done 04_r44
       R44_CUT="$(json_get "${OUT}/rule4/r44_results.json" cut)"
       case "${R44_CUT}" in
         ''|None|unreadable) ;;
         *) INCOMPLETE=1
            flag "R4.4 did not reach every (hit, p): ${R44_CUT}; those not reached are 'not decided' (counted)" ;;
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
       say "the comparison with W_min / 2 inside R4.4 (after its certificates): $(json_get "${OUT}/rule4/r44_results.json" a2 backend); verdicts $(json_get "${OUT}/rule4/r44_results.json" a2 verdicts)"
       case "$(json_get "${OUT}/rule4/r44_results.json" a2 not_reached)" in
         ''|0|None|unreadable) ;;
         *) flag "the comparison with W_min / 2 was not reached inside R4.4's limit for $(json_get "${OUT}/rule4/r44_results.json" a2 not_reached) decided (hit, p): the certificates are not affected" ;;
       esac ;;
    3) say "R4.4: no hit" ;;
    5) stop_session 13 "a defect in R4.4 (${OUT}/rule4/DEFECT_r44.json: an oracle refused its graph, or the re-evaluation does not give a hit's symptom)" ;;
    2) INCOMPLETE=1
       flag "R4.4 was refused (${LOGS}/04_r44.log; src/s5a_radius.py is needed for the comparison with W_min / 2): the (hit, p) without R4.4 are 'not decided'" ;;
    *) INCOMPLETE=1
       flag "R4.4 did not complete (exit code ${LAST_RC}; ${LOGS}/04_r44.log): the (hit, p) without R4.4 are 'not decided'" ;;
  esac
else
  say "no hit: R4.3 and R4.4 have nothing to certify; part B is not needed"
fi

# ---- 05: the summary (10 minutes) ----------------------------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran); NVIDIA's code was not downloaded (part A)"
if [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; SOME DID NOT COMPLETE (read the flags)" "what depends on an incomplete step is 'not decided'"
else
  write_summary "THE STEPS ENDED" "all steps of part A of PLAN_SESION_7.md ran"
fi
say "Nothing was shut down or deleted. The author decides what happens next."
FINAL="${SUMMARY_RC}"
case "${SUMMARY_RC}" in
  0|20) if [ "${INCOMPLETE}" = "1" ]; then FINAL=14; fi ;;
  14|21|10|11|13) ;;
  *) flag "the summary ended with exit code ${SUMMARY_RC}, which is not a code of the plan: the run ends with 14 (read logs/summary.log)"
     FINAL=14 ;;
esac
say "exit code of part A: ${FINAL}"
exit "${FINAL}"
