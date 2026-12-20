#!/usr/bin/env bash
# =============================================================================
# run_measure_g.sh -- the ordered steps of ONE RUN of MEASUREMENT G (PLAN_MEDIDA_G.md): a confirmation of the two
#                     sentences F.01 of measurement F (run G-A: orders 1 and 2), one prediction at a second distance
#                     (run G-B: order 3), the same comparison for the second model (run G-C: order 4), and the
#                     technical test of plan section 5 (G-T).  CLOUD MACHINE ONLY (a private Kaggle notebook, one
#                     Tesla T4).  Run vm/setup.sh first with IDEA_A_SETUP_PART=base (stim and pymatching only).
#
#   bash vm/run_measure_g.sh A        (or B, C, T; or G_RUN=A in the environment)
#
# What it does, in the order and with the minutes of plan section 2, "Runs, order, minutes":
#   00   the gates: the author's acceptance of stop rule 1 (src/rules_gate.py); PLAN_MEDIDA_G.md and its SHA-256
#        (pinned as ONE constant, src/g_core.py PLAN_G_SHA256); the hash of src/ and vm/; THE ONE-RUN RULE (plan
#        section 5): if the code dataset carries, under g_prior/, the ledger of a run of this letter that was made (a
#        block of the table drawn, a row handed to NVIDIA's code, or a stop by rule 1 or 2), NOTHING STARTS; the
#        graphics card (a T4 or newer); the weight files of the run's models; free disk space
#   01   self-checks: those of the modules G stands on (tests/run_all.py with their names) and those of G
#        (tests/test_measure_g.py --quick: every pure test and a whole small run with a random network, the file for
#        NVIDIA's code, a stand-in for the dump and the comparison)                       [set-up and self-checks 20]
#   02   NVIDIA's set-up, BEFORE any block is drawn: the clone at the pinned commit (vm/setup.sh, part nvidia), then
#        src/g_dump.py add-configs: ONE configuration file added per order (the text of the shipped configuration of
#        p = 0.003 with only the 25 noise lines and model_id changed, the values being those of NVIDIA's own rule at
#        the order's p), with its checks, and NVIDIA's circuit built from it compared with mine.  A set-up that
#        fails is a start that drew no shot: it is not a run and may be sent again              [NVIDIA's set-up 15]
#   03   the measurement (src/g_measure.py run): stop rule 2 and the port check at each (d, p) [10], then the orders
#        with their own limits [115 and 265; 360; 360]; a block in progress when a limit ends is finished inside the
#        minutes that the steps leave free.  The program is told when this step ends (--step-end-epoch) and starts
#        no block that could not be finished 120 s before it
#   04   NVIDIA's code on the files written by this run, after its last order: for every order that is complete or
#        cut, src/g_vendor.py make-file (row 0 the zero syndrome, the same number of rows in both bases), the ledger
#        written BEFORE the dump (5 passes per row and basis), src/g_dump.py dump (reference_dump.py, unchanged, with
#        the added configuration; NVIDIA's unmodified program THROUGH ITS LAUNCHER ONLY: if the launcher fails nothing
#        replaces it) [dump 60 or 80], then G's own comparison, src/g_vendor.py compare [comparison 15]; the rows that
#        NVIDIA's driver repeated by itself are counted afterwards
#   05   src/g_measure.py summarize: G_SUMMARY.txt and g_results.json from what the run left, whatever happened; the
#        outcome of every order (G.01, G.02, G.03, G.07) is decided mechanically                        [summary 10]
#
# Exit code of the run (plan section 5, as in F):
#            0  = every order ran to its number of shots (NVIDIA's code not completing changes no exit code: the
#                 order then has no vendor's outcomes, and the summary says what that means)
#            14 = at least one order was cut
#            10 = stopped early: a refused start, a failed set-up or self-check (not a run: may be sent again), a cap,
#                 a signal, a kill, a defect or an unexpected error
#            11 = stopped by rule 1 or by stop rule 2: a check on NVIDIA's rows failed, or the zero syndrome gives a
#                 correction (it is a run even if no shot was drawn: it is not sent again)
#            15 = the screen disagrees with my copy
# After exit 15, exit 11, a defect or an unexpected error: G.07 for every order of the run and nothing else.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  Nothing is resumed and nothing is repeated.
#
# Environment variables (all optional): G_RUN, IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT, FAST_WEIGHTS,
# ACCURATE_WEIGHTS, REQUIRE_GPU (default 1 on Kaggle), SESSION_CAP_MIN=540, IDEA_A_SESSION_T0, IDEA_A_PYTHON,
# IDEA_A_NVIDIA_DIR, G_SUB_BATCH, G_POST_THREADS, G_F64_WORKERS, G_F64_THREADS
# =============================================================================
set -uo pipefail

RUN="${1:-${G_RUN:-}}"
RUN="$(printf '%s' "${RUN}" | tr '[:lower:]' '[:upper:]')"
case "${RUN}" in
  A|B|C|T) ;;
  *) echo "run_measure_g.sh: the run must be A, B, C or T (got '${RUN}')"; exit 10 ;;
esac
RUN_LC="$(printf '%s' "${RUN}" | tr '[:upper:]' '[:lower:]')"

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_MEDIDA_G.md"
PRIOR_DIR="${AUDIT_DIR}/g_prior"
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
OUT="${IDEA_A_OUT:-${WORK}/measure_g_${RUN_LC}}"
LOGS="${OUT}/logs"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
ACC_NAME="ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
ACC_SHA="a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
ACC_SIZE="3596688"
# The 32-bit screen of the measurement needs deterministic cuBLAS (PLAN_SESION_4.md section 2): the variable is given
# to the steps of MY OWN programs only.  NVIDIA's code runs with the machine's own setting, as in every session.
MY_CUBLAS="CUBLAS_WORKSPACE_CONFIG=:4096:8"

# the limits, in minutes (PLAN_MEDIDA_G.md section 2; src/g_core.py MINUTES; the self-checks compare the two)
SETUP_WINDOW_MIN=6                             # of the 20 of "set-up and self-checks": the set-up and the inputs,
LIMIT_01_BASE=6                                # the self-checks of the modules G stands on,
LIMIT_01_G=8                                   # the self-checks of G
NV_SETUP_MIN=15                                # NVIDIA's set-up, before any block is drawn
BEFORE_SHOTS_MIN=10                            # stop rule 2 and the port check
ORDER_LIMITS_A=$(( 115 + 265 ))                # the limits of orders 1 and 2
ORDER_LIMITS_B=360                             # order 3
ORDER_LIMITS_C=360                             # order 4
ORDER_LIMITS_T=20                              # the technical test: 5 for each of its four small orders
BLOCKS_IN_PROGRESS_MIN=20                      # of the 30 free minutes: a block in progress when a limit ends
DUMP_MIN_A=60
DUMP_MIN_B=80
DUMP_MIN_C=80
DUMP_MIN_T=100
NV_COMPARE_MIN=15
LIMIT_SUMMARY=10
DEADLINE_RESERVE_MIN=8                         # the measurement stops starting blocks this long before its step ends
NV_DUMP_NEEDS_MIN=4
MIN_GPU_CAPABILITY_MAJOR=7
MIN_GPU_CAPABILITY_MINOR=5
case "${RUN}" in
  A) ORDER_LIMITS="${ORDER_LIMITS_A}"; DUMP_MIN="${DUMP_MIN_A}"; MODELS_NEEDED="fast" ;;
  B) ORDER_LIMITS="${ORDER_LIMITS_B}"; DUMP_MIN="${DUMP_MIN_B}"; MODELS_NEEDED="fast" ;;
  C) ORDER_LIMITS="${ORDER_LIMITS_C}"; DUMP_MIN="${DUMP_MIN_C}"; MODELS_NEEDED="accurate" ;;
  T) ORDER_LIMITS="${ORDER_LIMITS_T}"; DUMP_MIN="${DUMP_MIN_T}"; MODELS_NEEDED="fast accurate" ;;
esac
LIMIT_MEASURE=$(( BEFORE_SHOTS_MIN + ORDER_LIMITS + BLOCKS_IN_PROGRESS_MIN ))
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

mkdir -p "${OUT}" "${LOGS}"
exec > >(tee -a "${LOGS}/measure_g.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
MEASURE_RC=""
CODE_HASH=""
GPU_TEXT="not examined"
RULES_SHA="not computed"
PLAN_SHA="not computed"
if [ -f "${OUT}/flags.txt" ]; then
  mv "${OUT}/flags.txt" "${OUT}/flags.previous.$(date +%s).txt"
fi
: > "${OUT}/flags.txt"

say() { echo "[measure G-${RUN} $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
flag() { echo "$*" >> "${OUT}/flags.txt"; say "FLAG: $*"; }
elapsed_min() { echo $(( ( $(date +%s) - T_SESSION ) / 60 )); }
remaining_min() { echo $(( SESSION_CAP_MIN - ( $(date +%s) - T_SESSION ) / 60 )); }
until_min() { echo $(( ( $1 - $(date +%s) ) / 60 )); }
at_least() { if [ "$1" -lt "$2" ]; then echo "$2"; else echo "$1"; fi; }
at_most() { if [ "$1" -gt "$2" ]; then echo "$2"; else echo "$1"; fi; }
setup_limit() { at_least "$(at_most "$1" "$(until_min "${SETUP_END}")")" 1; }
json_get() {
  "${PY}" -c 'import json, sys
try:
    v = json.load(open(sys.argv[1], encoding="utf-8"))
    for k in sys.argv[2:]:
        v = v.get(k) if isinstance(v, dict) else None
    print(v)
except Exception:
    print("unreadable")' "$@" 2>/dev/null || echo "unreadable"
}

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]: the command under a time limit, its output in logs/NAME.log, its exit
# code in LAST_RC and in steps.tsv.  The limit is cut by what the session cap leaves (less the summary's minutes).
# LAST_TIMED_OUT is 1 when the step's elapsed time reached its limit (a time limit; an exit code 124 or 137 alone does
# not say that: the kernel's out-of-memory kill gives 137 too), 0 otherwise (plan section 7, reading 20).
# THE LOGS OF NVIDIA'S DUMPS (04c_*) ARE NEVER SHOWN on the console: they hold counts of logical errors by decoder
# (reports/52, B1 and m10); in the technical test they are not even summarised.
STEP_LIMIT_USED=0
LAST_SECONDS=0
LAST_TIMED_OUT=0
COUNT_LINES='logical errors|logical_errors|LER |baseline_logical|quick_check'
run_step() {
  local name="$1" limit="$2"
  shift 2
  local logf="${LOGS}/${name}.log"
  local budget t0 t1
  budget=$(( $(remaining_min) - LIMIT_SUMMARY ))
  if [ "${budget}" -lt 1 ]; then
    LAST_RC=125
    LAST_SECONDS=0
    LAST_TIMED_OUT=0
    STEP_LIMIT_USED=0
    say "SKIP  ${name}: the session cap of ${SESSION_CAP_MIN} min is reached ($(elapsed_min) min elapsed)"
    printf '%s\t%s\t%s\n' "${name}" "125" "0" >> "${OUT}/steps.tsv"
    return 0
  fi
  if [ "${limit}" -gt "${budget}" ]; then
    say "NOTE  ${name}: time limit cut from ${limit} to ${budget} min by the session cap"
    limit="${budget}"
  fi
  if [ "${limit}" -lt 1 ]; then limit=1; fi
  STEP_LIMIT_USED="${limit}"
  if [ -f "${logf}" ]; then
    mv "${logf}" "${logf%.log}.previous.$(date +%s).log"
  fi
  say "START ${name} (time limit ${limit} min); log: ${logf}"
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=180 "${limit}m" "$@" > "${logf}" 2>&1
  LAST_RC=$?
  t1=$(date +%s)
  LAST_SECONDS=$(( t1 - t0 ))
  # timeout fires AT the limit; 1 s is left for the rounding of the clock
  if [ "${LAST_SECONDS}" -ge $(( 60 * limit - 1 )) ]; then LAST_TIMED_OUT=1; else LAST_TIMED_OUT=0; fi
  printf '%s\t%s\t%s\n' "${name}" "${LAST_RC}" "${LAST_SECONDS}" >> "${OUT}/steps.tsv"
  say "END   ${name}: exit code ${LAST_RC} after $(( LAST_SECONDS / 60 )) min $(( LAST_SECONDS % 60 )) s (limit ${limit} min; ran out of it: ${LAST_TIMED_OUT})"
  case "${name}" in
    04c_*)
      if [ "${RUN}" = "T" ]; then
        say "        | (the log of NVIDIA's code is not shown in the technical test: it holds counts by decoder; plan section 5)"
      else
        grep -v -E "${COUNT_LINES}" "${logf}" | tail -n 12 | sed 's/^/        | /'
      fi ;;
    *) tail -n 12 "${logf}" | sed 's/^/        | /' ;;
  esac
  return 0
}

SUMMARY_RC=10
write_summary() {   # write_summary STATUS REASON: G_SUMMARY.txt and g_results.json from what the run left, always
  local status="$1" reason="${2:-}"
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/g_measure.py" ]; then
    printf 'MEASUREMENT G (PLAN_MEDIDA_G.md) -- SUMMARY\nstatus            : %s\nreason            : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/G_SUMMARY.txt"
    cat "${OUT}/G_SUMMARY.txt"
    SUMMARY_RC=10
    return 0
  fi
  local rc_args=()
  case "${MEASURE_RC:-}" in
    ''|*[!0-9]*) ;;
    *) rc_args=(--measure-rc "${MEASURE_RC}") ;;
  esac
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/g_measure.py" summarize --out "${OUT}" \
    --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" \
    --code-hash "${CODE_HASH}" --gpu "${GPU_TEXT}" --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" \
    --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" \
    ${rc_args[@]+"${rc_args[@]}"} > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/G_SUMMARY.txt" ]; then
    printf 'MEASUREMENT G (PLAN_MEDIDA_G.md) -- SUMMARY\nstatus            : %s\nreason            : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/G_SUMMARY.txt"
    SUMMARY_RC=10
  fi
  # the ledger under the name with which the coordinator copies it into g_prior/ of the code dataset (plan section 5)
  if [ -f "${OUT}/g_ledger.json" ]; then
    cp "${OUT}/g_ledger.json" "${OUT}/g_ledger_${RUN}.json"
  fi
  return 0
}

stop_session() {  # stop_session EXIT_CODE MESSAGE
  local code="$1"
  shift
  say "STOP: $*"
  echo "STOP: $*" >> "${OUT}/flags.txt"
  write_summary "STOPPED (exit code ${code})" "$*"
  say "Nothing was shut down or deleted. The author decides what happens next."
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

# -----------------------------------------------------------------------------
say "Measurement G, run G-${RUN} (PLAN_MEDIDA_G.md).  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- 00: the gates ---------------------------------------------------------------------------------------------------
if [ -z "${PY}" ] || [ ! -x "${PY}" ]; then
  stop_session 10 "Python interpreter not found (${PY:-none}): run vm/setup.sh first (IDEA_A_SETUP_PART=base), or set IDEA_A_PYTHON"
fi
if [ ! -f "${RULES_FILE}" ] || [ ! -f "${SRC}/rules_gate.py" ]; then
  stop_session 10 "REGLAS_DE_PARADA.md or src/rules_gate.py is missing next to src/ and vm/: the author's acceptance of stop rule 1 cannot be checked; nothing starts"
fi
RULES_SHA="$(sha256sum "${RULES_FILE}" | cut -d' ' -f1)"
"${PY}" "${SRC}/rules_gate.py" --rules "${RULES_FILE}" --out "${OUT}/rules_gate.json" > "${LOGS}/rules_gate.log" 2>&1
GATE_RC=$?
sed 's/^/        | /' "${LOGS}/rules_gate.log"
if [ "${GATE_RC}" != "0" ]; then
  stop_session 10 "nothing starts: REGLAS_DE_PARADA.md (SHA-256 ${RULES_SHA}) does not record the author's acceptance of the text of stop rule 1 that this code implements (rules_gate.py exit code ${GATE_RC}; see ${LOGS}/rules_gate.log)"
fi
say "stop rules file: ${RULES_FILE}; SHA-256 ${RULES_SHA}; rules_gate.py found the author's acceptance"
if [ "${RULES_SHA}" != "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a" ]; then
  flag "REGLAS_DE_PARADA.md has SHA-256 ${RULES_SHA}, not the file accepted on 2026-11-16 (e93c4866...58245a); rules_gate.py found the acceptance of stop rule 1"
fi
for f in g_core.py g_stats.py g_ledger.py g_measure.py g_vendor.py g_dump.py g_summary.py f_core.py f_stats.py \
         f_ledger.py f_reeval.py f_measure.py reference_dump.py screen_torch.py scan_weight1.py s5b_core.py encode.py \
         pipeline.py model.py circuit.py st_reader.py _util.py tests/run_all.py tests/test_measure_g.py; do
  [ -f "${SRC}/${f}" ] || stop_session 10 "src/${f} is missing: the code dataset is incomplete; nothing starts"
done
[ -f "${AUDIT_DIR}/vm/setup.sh" ] || stop_session 10 "vm/setup.sh is missing: the code dataset is incomplete; nothing starts"
if [ ! -f "${PLAN_FILE}" ]; then
  stop_session 10 "PLAN_MEDIDA_G.md is not next to src/ and vm/ (${PLAN_FILE}): the run cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
PLAN_PIN="$("${PY}" "${SRC}/g_measure.py" plan-pin 2>/dev/null | tail -n 1)"      # the ONE constant: src/g_core.py
say "plan of the measurement: ${PLAN_FILE}; SHA-256 of its final text ${PLAN_SHA}; pinned in src/g_core.py: ${PLAN_PIN}"
if [ -z "${PLAN_PIN}" ] || [ "${PLAN_SHA}" != "${PLAN_PIN}" ]; then
  stop_session 10 "PLAN_MEDIDA_G.md has SHA-256 ${PLAN_SHA}, but the code pins ${PLAN_PIN:-nothing readable}: a changed plan needs the code to pin it first (src/g_core.py PLAN_G_SHA256); the run does not start"
fi
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi
# THE ONE-RUN RULE (plan section 5): the ledgers of the runs already made travel in g_prior/ of the code dataset
PRIOR_ARGS=()
if [ -d "${PRIOR_DIR}" ]; then
  for f in "${PRIOR_DIR}"/*.json; do
    [ -f "${f}" ] && PRIOR_ARGS+=(--prior-ledger "${f}")
  done
fi
"${PY}" "${SRC}/g_measure.py" prior-check --run "${RUN}" --out "${OUT}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} > "${LOGS}/00_prior.log" 2>&1
PRIOR_RC=$?
sed 's/^/        | /' "${LOGS}/00_prior.log"
if [ "${PRIOR_RC}" != "0" ]; then
  stop_session 10 "REFUSED: run G-${RUN} was already made: its ledger is in g_prior/ of the code dataset or in the output folder (${LOGS}/00_prior.log).  PLAN_MEDIDA_G.md: one run of G-A, one of G-B and one of G-C; nothing is resumed or repeated"
fi

# the graphics card: a T4 or newer (compute capability 7.5 or higher), rule 1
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
    stop_session 10 "REFUSED: the graphics card is older than a T4: ${GPU_TEXT}; rule 1 asks for compute capability 7.5 or higher"
  fi
fi
REQ_GPU_ARGS=()
if [ "${REQUIRE_GPU}" = "1" ]; then
  REQ_GPU_ARGS=(--require-gpu)
fi
if [ "${HAS_GPU}" != "1" ]; then
  stop_session 10 "REFUSED: no graphics card is visible to PyTorch: the screen runs on the graphics card and NVIDIA's deployed 16-bit arithmetic exists only there; nothing was drawn"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}"
FAST=""
ACC=""
WEIGHT_ARGS=()
for m in ${MODELS_NEEDED}; do
  if [ "${m}" = "fast" ]; then
    FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
    if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
      stop_session 10 "the Fast weight file was not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
    fi
    WEIGHT_ARGS+=(--weights "fast=${FAST}")
  else
    ACC="${ACCURATE_WEIGHTS:-$(find_weight "${ACC_NAME}")}"
    if [ -z "${ACC}" ] || [ ! -f "${ACC}" ]; then
      stop_session 10 "the Accurate weight file was not found (looked for ${ACC_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set ACCURATE_WEIGHTS)"
    fi
    WEIGHT_ARGS+=(--weights "accurate=${ACC}")
  fi
done
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 8000000 ]; then
  stop_session 10 "less than 8 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
fi
if [ -n "${FAST}" ]; then
  run_step 00_weights_fast "$(setup_limit 3)" "${PY}" "${SRC}/st_reader.py" "${FAST}" --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
  [ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
  run_step 00_model_fast "$(setup_limit 3)" "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
  [ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
fi
if [ -n "${ACC}" ]; then
  run_step 00_weights_accurate "$(setup_limit 3)" "${PY}" "${SRC}/st_reader.py" "${ACC}" --expect-sha256 "${ACC_SHA}" --expect-size "${ACC_SIZE}" --require-published
  [ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file cannot be parsed or is not the published file (${LOGS}/00_weights_accurate.log)"
  run_step 00_model_accurate "$(setup_limit 3)" "${PY}" "${SRC}/model.py" --inspect "${ACC}" --expect-sha256 "${ACC_SHA}"
  [ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file does not have the expected architecture (${LOGS}/00_model_accurate.log)"
fi
if [ "$(until_min "${SETUP_END}")" -lt 0 ]; then
  flag "the set-up and the checks of the inputs took $(elapsed_min) min, more than the ${SETUP_WINDOW_MIN} foreseen: the later steps keep their own limits; the session cap bounds everything"
fi

# ---- 01: the self-checks ---------------------------------------------------------------------------------------------
run_step 01_selfcheck_base "${LIMIT_01_BASE}" env "${MY_CUBLAS}" "${PY}" "${SRC}/tests/run_all.py" test_st_reader test_model test_encode \
  test_circuit test_pipeline test_integration test_screen_torch
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of the modules the measurement stands on failed (${LOGS}/01_selfcheck_base.log): nothing of the plan is run; this start drew no shot"
run_step 01_selfcheck_g "${LIMIT_01_G}" env "${MY_CUBLAS}" IDEA_A_FAST_WEIGHTS="${FAST}" IDEA_A_ACCURATE_WEIGHTS="${ACC}" \
  "${PY}" "${SRC}/tests/test_measure_g.py" --quick
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of measurement G failed (${LOGS}/01_selfcheck_g.log): nothing of the plan is run; this start drew no shot"
grep -E '^INFO' "${LOGS}/01_selfcheck_g.log" | sed 's/^/        | /' || true

# ---- 02: NVIDIA's set-up, BEFORE any block is drawn (plan section 2) ------------------------------------------------
NV_END=$(( $(date +%s) + 60 * NV_SETUP_MIN ))
run_step 02a_setup_nvidia "$(at_least "$(at_most 10 "$(until_min "${NV_END}")")" 1)" env IDEA_A_SETUP_PART=nvidia IDEA_A_SETUP_MODE="${IDEA_A_SETUP_MODE:-auto}" \
  IDEA_A_WORK="${WORK}" IDEA_A_PYTHON="${PY}" bash "${AUDIT_DIR}/vm/setup.sh"
SETUP_RC="${LAST_RC}"
if [ -f "${WORK}/setup_env.sh" ]; then
  # shellcheck disable=SC1091
  . "${WORK}/setup_env.sh"
  NVIDIA_DIR="${IDEA_A_NVIDIA_DIR:-${NVIDIA_DIR}}"
fi
HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD 2>/dev/null || echo none)"
if [ "${SETUP_RC}" != "0" ] || [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ]; then
  stop_session 10 "NVIDIA's code could not be prepared (set-up exit code ${SETUP_RC}; clone at ${HEAD_NOW}, pinned ${NVIDIA_COMMIT}).  PLAN_MEDIDA_G.md section 2: a set-up that fails there is a start that drew no shot; it is not a run and may be sent again"
fi
run_step 02b_add_configs "$(at_least "$(until_min "${NV_END}")" 2)" "${PY}" "${SRC}/g_dump.py" add-configs --run "${RUN}" --repo "${NVIDIA_DIR}" --out "${OUT}"
if [ "${LAST_RC}" != "0" ]; then
  stop_session 10 "the configuration files could not be added to the clone of NVIDIA's repository with every check of plan section 2 passed (g_dump.py add-configs exit code ${LAST_RC}: 4 = a check failed; ${LOGS}/02b_add_configs.log; ${OUT}/g_config_setup.json).  A set-up that fails is a start that drew no shot; it is not a run and may be sent again.  If NVIDIA's code cannot take the added configuration, G does not run as planned: the author is told"
fi
git -C "${NVIDIA_DIR}" status --porcelain > "${OUT}/nvidia_git_status_after_setup.txt" 2>&1 || true
say "NVIDIA's repository is at the pinned commit; one configuration file was added per order, every check passed; git status: $(tr '\n' ' ' < "${OUT}/nvidia_git_status_after_setup.txt")"

# ---- 03: the measurement ---------------------------------------------------------------------------------------------
L_MEASURE="$(at_most "${LIMIT_MEASURE}" "$(at_least $(( $(remaining_min) - LIMIT_SUMMARY )) 1)")"
if [ "${L_MEASURE}" -lt "${LIMIT_MEASURE}" ]; then
  flag "the limit of the measurement step was cut from ${LIMIT_MEASURE} to ${L_MEASURE} min by the session cap: the last order may be cut before its own limit, by the clock and the number of passes waiting for double precision, never by which decoder erred"
fi
DEADLINE=$(( $(date +%s) + 60 * ( $(at_least $(( L_MEASURE - DEADLINE_RESERVE_MIN )) 1) ) ))
# The end of this step, as the program is told it: NEVER LATER than the moment at which the step's time limit really
# fires (reports/44, N3): the earlier of "now + the limit" and the end that the session cap leaves.
STEP_END=$(( $(date +%s) + 60 * L_MEASURE ))
CAP_END=$(( T_SESSION + 60 * ( SESSION_CAP_MIN - LIMIT_SUMMARY ) ))
if [ "${CAP_END}" -lt "${STEP_END}" ]; then
  STEP_END="${CAP_END}"
fi
MEASURE_T0=$(date +%s)
run_step 03_measure "${L_MEASURE}" env "${MY_CUBLAS}" "${PY}" "${SRC}/g_measure.py" run --run "${RUN}" --out "${OUT}" \
  "${WEIGHT_ARGS[@]}" --plan "${PLAN_FILE}" --code-hash "${CODE_HASH}" --deadline-epoch "${DEADLINE}" \
  --step-end-epoch "${STEP_END}" ${REQ_GPU_ARGS[@]+"${REQ_GPU_ARGS[@]}"} ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} \
  --sub-batch "${G_SUB_BATCH:-2048}" --post-threads "${G_POST_THREADS:-2}" \
  --f64-workers "${G_F64_WORKERS:-1}" --f64-threads "${G_F64_THREADS:-2}"
MEASURE_RC="${LAST_RC}"
grep -E 'shots screened in|no block is started|^.*=====|port check|stop rule 2|FLAG|END:' "${LOGS}/03_measure.log" | tail -n 40 | sed 's/^/        | /' || true
CK_CODE="$("${PY}" "${SRC}/g_measure.py" exit-code --out "${OUT}" 2>/dev/null | tail -n 1)"
case "${CK_CODE}" in ''|*[!0-9]*) CK_CODE=10 ;; esac
CK_MTIME="$(stat -c %Y "${OUT}/g_checkpoint.json" 2>/dev/null || echo 0)"
case "${CK_MTIME}" in ''|*[!0-9]*) CK_MTIME=0 ;; esac
if [ "${CK_MTIME}" -lt "${MEASURE_T0}" ]; then
  CK_CODE=10
  flag "the measurement left no checkpoint of this start (${OUT}/g_checkpoint.json): nothing was measured"
fi
case "${MEASURE_RC}" in
  0|14|10|11|15)
    if [ "${CK_CODE}" != "${MEASURE_RC}" ]; then
      flag "the measurement ended with exit code ${MEASURE_RC}, its checkpoint stands for ${CK_CODE}: the checkpoint decides"
    fi ;;
  124|137)
    flag "the measurement ran past its step limit of ${STEP_LIMIT_USED} min (timeout's exit code ${MEASURE_RC}); its checkpoint stands for exit code ${CK_CODE}" ;;
  125)
    flag "the measurement was not started: the session cap left no time for it" ;;
  *)
    flag "the measurement ended with exit code ${MEASURE_RC} (an error: ${LOGS}/03_measure.log); what its checkpoint holds is in the summary" ;;
esac
case "$(json_get "${OUT}/g_checkpoint.json" numbers_as_planned)" in
  True) ;;
  *) flag "THE MEASUREMENT DID NOT RUN WITH THE PLAN'S NUMBERS, or its checkpoint cannot be read (see 'differences_from_plan' in g_checkpoint.json)" ;;
esac

# ---- 04: NVIDIA's code on the files written by this run, after its last order ----------------------------------------
VO_OUT="$("${PY}" "${SRC}/g_measure.py" vendor-orders --out "${OUT}" 2>"${LOGS}/04_vendor_orders.err")"
VO_RC=$?
VENDOR_ORDERS="$(printf '%s\n' "${VO_OUT}" | tail -n 1)"
case "${VENDOR_ORDERS}" in
  *[!0-9\ ]*) VO_RC=1 ;;          # anything but order numbers and spaces: the list was not read
esac
if [ "${VO_RC}" != "0" ]; then
  # plan section 7, reading 20: which orders go to NVIDIA's code could not be read -- an unexpected error of a
  # program, G.07 for every order of the run; it is never filed as a kill from outside
  flag "the list of the orders that go to NVIDIA's code could not be read (g_measure.py vendor-orders failed; ${LOGS}/04_vendor_orders.err): an unexpected error of a program: G.07 for every order of this run"
  "${PY}" "${SRC}/g_vendor.py" phase-error --out "${OUT}" --why "g_measure.py vendor-orders failed" >> "${LOGS}/04_vendor_notes.log" 2>&1
  VENDOR_ORDERS=""
fi
say "end of the measurement after $(elapsed_min) min (its checkpoint stands for exit code ${CK_CODE}); orders that go to NVIDIA's code: ${VENDOR_ORDERS:-none}"
note_step() {   # note_step ORDER KEY: the exit code of my own program of the vendor step, and whether it ran out of time
  # (if the note itself fails -- a full disk -- the summary still reads the step's exit code in steps.tsv)
  "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "$1" --key "$2_rc" --value "${LAST_RC}" >> "${LOGS}/04_vendor_notes.log" 2>&1     || flag "order $1: the exit code ${LAST_RC} of step $2 could not be written into g_vendor_state.json: the summary reads it from steps.tsv"
  "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "$1" --key "$2_timed_out" --value "${LAST_TIMED_OUT}" >> "${LOGS}/04_vendor_notes.log" 2>&1     || flag "order $1: whether step $2 ran out of its minutes could not be written: the summary takes it as not"
}
if [ -n "${VENDOR_ORDERS}" ]; then
  "${PY}" "${SRC}/g_vendor.py" start-phase --out "${OUT}" >> "${LOGS}/04_vendor_notes.log" 2>&1
  DUMP_END=$(( $(date +%s) + 60 * DUMP_MIN ))
  N_LEFT=0
  for K in ${VENDOR_ORDERS}; do N_LEFT=$(( N_LEFT + 1 )); done
  DUMPED=""
  PASSES_ARGS=()
  for K in ${VENDOR_ORDERS}; do
    SHARE="${N_LEFT}"              # this order and those after it share the dump minutes that are left
    N_LEFT=$(( N_LEFT - 1 ))
    run_step "04a_file_k${K}" 5 env "${MY_CUBLAS}" "${PY}" "${SRC}/g_vendor.py" make-file --out "${OUT}" --order "${K}"
    if [ "${LAST_RC}" = "125" ]; then
      flag "order ${K}: the file for NVIDIA's code was not made: the session cap left no time for it: the order has no vendor's outcomes (no time left; plan section 7, reading 20)"
      note_step "${K}" file
      continue
    fi
    if [ "${LAST_RC}" != "0" ]; then
      flag "order ${K}: the file for NVIDIA's code was not made (g_vendor.py make-file exit code ${LAST_RC}; ran out of its minutes: ${LAST_TIMED_OUT}): 10 = a DEFECT; any other code, a time limit included, is an unexpected error of one of my programs (plan section 7, reading 20): G.07 for every order of this run"
      note_step "${K}" file
      continue
    fi
    INDEX="${OUT}/g_k${K}_rows_for_nvidia.json"
    N_ROWS="$(num_or "$(json_get "${INDEX}" n_rows)" 0)"
    MODEL="$(json_get "${INDEX}" model)"
    D="$(json_get "${INDEX}" d)"
    P="$(json_get "${INDEX}" p)"
    CFG_NAME="$(json_get "${INDEX}" config_name)"
    if [ "${MODEL}" = "accurate" ]; then WEIGHT="${ACC}"; else WEIGHT="${FAST}"; fi
    if [ "${N_ROWS}" -lt 1 ] || [ -z "${WEIGHT}" ] || [ "${CFG_NAME}" = "unreadable" ]; then
      # make-file returned 0 and its index cannot be read: my programs contradict each other (a DEFECT)
      flag "order ${K}: the index of the file for NVIDIA's code cannot be read (${INDEX}) although make-file ended with 0: a DEFECT of my programs (plan section 7, reading 20): G.07 for every order of this run"
      "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "${K}" --key defect --value "the index of the file for NVIDIA's code could not be read after make-file ended with 0" >> "${LOGS}/04_vendor_notes.log" 2>&1
      continue
    fi
    if [ "$(until_min "${DUMP_END}")" -lt "${NV_DUMP_NEEDS_MIN}" ]; then
      flag "order ${K}: NVIDIA's code was not started: $(until_min "${DUMP_END}") min were left for the dumps (at least ${NV_DUMP_NEEDS_MIN} needed): the order has no vendor's outcomes; nothing was reserved in the ledger for it"
      "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "${K}" --key skipped --value "no time left for the dump" >> "${LOGS}/04_vendor_notes.log" 2>&1
      continue
    fi
    # the ledger, in ONE write BEFORE the dump: 5 passes per row and basis, and the warm-up rows
    run_step "04b_reserve_k${K}" 2 "${PY}" "${SRC}/g_vendor.py" reserve --out "${OUT}" --order "${K}"
    if [ "${LAST_RC}" = "3" ]; then
      flag "order ${K}: THE CAP OF PASSES OF NVIDIA'S MODULE left no room for its ${N_ROWS} rows per basis (g_vendor.py reserve exit code 3): the dump is not launched; the order has no vendor's outcomes; exit 10 by a cap"
      continue
    fi
    if [ "${LAST_RC}" = "125" ]; then
      flag "order ${K}: the rows were not reserved: the session cap left no time for it: the dump is not launched; the order has no vendor's outcomes (no time left)"
      note_step "${K}" reserve
      continue
    fi
    if [ "${LAST_RC}" != "0" ]; then
      flag "order ${K}: the rows could not be written into the ledger before the dump (g_vendor.py reserve exit code ${LAST_RC}; ran out of its minutes: ${LAST_TIMED_OUT}): the dump is not launched (no pass is made that is not counted first); an unexpected error of one of my programs (plan section 7, reading 20): G.07 for every order of this run"
      note_step "${K}" reserve
      continue
    fi
    # the dump's minutes, computed RIGHT BEFORE it (reports/52, m1): what is left of the dump window, shared by this
    # order and those after it
    LIMIT_DUMP=$(( $(until_min "${DUMP_END}") / SHARE ))
    if [ "${LIMIT_DUMP}" -lt "${NV_DUMP_NEEDS_MIN}" ]; then
      flag "order ${K}: NVIDIA's code was not started: ${LIMIT_DUMP} min were left for its dump (at least ${NV_DUMP_NEEDS_MIN} needed): the order has no vendor's outcomes; its rows were already counted in the ledger"
      "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "${K}" --key skipped --value "no time left for the dump (its rows were already counted)" >> "${LOGS}/04_vendor_notes.log" 2>&1
      continue
    fi
    RUNNER_TIMEOUT="$(at_least "$(at_most $(( (LIMIT_DUMP - 3) / 4 )) 20)" 2)"
    say "order ${K}: ${N_ROWS} rows per basis go to NVIDIA's code (model ${MODEL}, d = ${D}, p = ${P}, configuration ${CFG_NAME}); dump limit ${LIMIT_DUMP} min, each run of the unmodified program at most ${RUNNER_TIMEOUT} min"
    run_step "04c_dump_k${K}" "${LIMIT_DUMP}" env -u CUBLAS_WORKSPACE_CONFIG "${PY}" "${SRC}/g_dump.py" dump --config-name "${CFG_NAME}" -- \
      --repo "${NVIDIA_DIR}" --weights "${MODEL}=${WEIGHT}" --out "${OUT}/nvidia_k${K}" \
      --distances "${D}" --bases X,Z --ps "${P}" --shots "${N_ROWS}" --calib-shots 0 --no-zero-row \
      --logit-shots "${N_ROWS}" --shots-file "${OUT}/g_k${K}_rows_for_nvidia.npz" --device auto \
      --variants fp64,asshipped,asshipped_nocompile --runner launcher --runner-timeout-min "${RUNNER_TIMEOUT}"
    DUMP_RC="${LAST_RC}"
    DUMP_TIMED_OUT="${LAST_TIMED_OUT}"
    "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "${K}" --key dump_rc --value "${DUMP_RC}" >> "${LOGS}/04_vendor_notes.log" 2>&1
    "${PY}" "${SRC}/g_vendor.py" note --out "${OUT}" --order "${K}" --key dump_timed_out --value "${DUMP_TIMED_OUT}" >> "${LOGS}/04_vendor_notes.log" 2>&1
    if [ "${DUMP_RC}" != "0" ]; then
      flag "order ${K}: the dump ended with exit code ${DUMP_RC} (ran out of its minutes: ${DUMP_TIMED_OUT}; 2 = something is missing, see ${OUT}/nvidia_k${K}/MANIFEST.json; 3 = the guard of g_dump.py: the driver would not have used the added configuration): its rows are already counted in the ledger; the comparison says whether NVIDIA's code or one of my programs failed (plan section 7, reading 20).  If the launcher failed nothing replaces it"
    fi
    if [ "${DUMP_TIMED_OUT}" = "1" ] || [ "${DUMP_RC}" = "124" ] || [ "${DUMP_RC}" = "137" ]; then
      # NVIDIA's launcher runs in a session of its own and may outlive the driver killed at its limit (reports/52,
      # m2): it is stopped before the next order, so that it does not hold the card; it was started by this run
      # (local_run.sh starts it as code/workflows/run.py from the clone, by a relative or an absolute path)
      LEFT="$(pgrep -f "code/workflows/run\.py" 2>/dev/null | tr '\n' ' ')"
      if [ -n "${LEFT}" ]; then
        flag "order ${K}: processes of NVIDIA's launcher outlived the dump (${LEFT}): they are stopped before the next order"
        pkill -TERM -f "code/workflows/run\.py" 2>/dev/null || true
        sleep 20
        pkill -KILL -f "code/workflows/run\.py" 2>/dev/null || true
      fi
    fi
    DUMPED="${DUMPED} ${K}"
    eval "DUMP_RC_${K}=\"${DUMP_RC}\"; DUMP_TO_${K}=\"${DUMP_TIMED_OUT}\""
    PASSES_ARGS+=(--dump "${K}=${OUT}/nvidia_k${K}")
  done
  git -C "${NVIDIA_DIR}" status --porcelain > "${OUT}/nvidia_git_status_after_dumps.txt" 2>&1 || true
  # "no file of NVIDIA's code is changed" (plan section 2): a TRACKED file of the clone that changed during the dumps
  # (a line of git status that is not an untracked or ignored file) is a defect of the vendor step as a whole
  TRACKED_BEFORE="$(grep -v -E '^(\?\?|!!) ' "${OUT}/nvidia_git_status_after_setup.txt" 2>/dev/null | sort)"
  TRACKED_AFTER="$(grep -v -E '^(\?\?|!!) ' "${OUT}/nvidia_git_status_after_dumps.txt" 2>/dev/null | sort)"
  if [ "${TRACKED_BEFORE}" != "${TRACKED_AFTER}" ]; then
    flag "A TRACKED FILE OF NVIDIA'S CLONE CHANGED DURING THE DUMPS (git status before: ${TRACKED_BEFORE:-nothing}; after: ${TRACKED_AFTER:-nothing}): a DEFECT of the vendor step: G.07 for every order of this run"
    "${PY}" "${SRC}/g_vendor.py" run-defect --out "${OUT}" --why "a tracked file of NVIDIA's clone changed during the dumps: $(printf '%s' "${TRACKED_AFTER}" | tr '\n' ';')" >> "${LOGS}/04_vendor_notes.log" 2>&1
  fi
  # the comparison: G's own program, from what the run stored for every shot of E (no forward pass of my copy)
  CMP_END=$(( $(date +%s) + 60 * NV_COMPARE_MIN ))
  N_LEFT=0
  for K in ${DUMPED}; do N_LEFT=$(( N_LEFT + 1 )); done
  for K in ${DUMPED}; do
    LIMIT_CMP="$(at_least $(( $(until_min "${CMP_END}") / N_LEFT )) 1)"
    N_LEFT=$(( N_LEFT - 1 ))
    eval "THIS_DUMP_RC=\"\${DUMP_RC_${K}:-}\"; THIS_DUMP_TO=\"\${DUMP_TO_${K}:-}\""
    run_step "04d_compare_k${K}" "${LIMIT_CMP}" env "${MY_CUBLAS}" "${PY}" "${SRC}/g_vendor.py" compare --out "${OUT}" --order "${K}" --dump "${OUT}/nvidia_k${K}" \
      --dump-rc "${THIS_DUMP_RC}" --dump-timed-out "${THIS_DUMP_TO}"
    note_step "${K}" compare
    case "${LAST_RC}" in
      0) say "order ${K}: the comparison finished every check on every row: the order HAS THE VENDOR'S OUTCOMES" ;;
      7) flag "order ${K}: NVIDIA's code did not complete, or did not return exactly the rows handed in: the order has NO vendor's outcomes (no check failed)" ;;
      11) flag "order ${K}: A CHECK THAT STOPS FAILED ON NVIDIA'S ROWS (rule 1a, rule 1b or stop rule 2): exit 11; G.07 for every order of this run; see the HARD lines of ${OUT}/g_vendor_k${K}.json" ;;
      10) flag "order ${K}: DEFECT in the comparison (the stored shots, the file and the dump do not correspond): G.07 for every order of this run" ;;
      124|137)
        if [ "${LAST_TIMED_OUT}" = "1" ]; then
          flag "order ${K}: the comparison did not finish inside its ${LIMIT_CMP} min: the order has no vendor's outcomes (plan section 7, reading 11)"
        else
          flag "order ${K}: the comparison was killed before its limit (exit code ${LAST_RC}; the kernel's out-of-memory kill gives 137): an unexpected error of one of my programs (plan section 7, reading 20): G.07 for every order of this run"
        fi ;;
      125) flag "order ${K}: the comparison was not started: the session cap left no time for it: the order has no vendor's outcomes" ;;
      *) flag "order ${K}: the comparison ended with exit code ${LAST_RC} (9 = an unexpected error, of NVIDIA's dump not being recorded by our driver included): G.07 for every order of this run" ;;
    esac
  done
  # rows that NVIDIA's driver repeated by itself: counted AFTER they were made; they stop nothing (plan section 3)
  if [ "${#PASSES_ARGS[@]}" -gt 0 ]; then
    "${PY}" "${SRC}/g_vendor.py" passes --out "${OUT}" "${PASSES_ARGS[@]}" > "${LOGS}/04e_passes.log" 2>&1 || \
      flag "the rows that NVIDIA's driver may have repeated by itself could not be counted (${LOGS}/04e_passes.log): to be read by the author"
    sed 's/^/        | /' "${LOGS}/04e_passes.log"
  fi
  "${PY}" "${SRC}/g_vendor.py" end-phase --out "${OUT}" >> "${LOGS}/04_vendor_notes.log" 2>&1
else
  say "no order goes to NVIDIA's code (the measurement did not end with an order complete or cut after exit 0, 14, or 10 by a cap)"
fi

# ---- 05: the summary, from what the run left, whatever happened ------------------------------------------------------
say "end of the steps after $(elapsed_min) min"
write_summary "THE STEPS OF RUN G-${RUN} ENDED" "the outcome of every order is decided mechanically in the summary (PLAN_MEDIDA_G.md sections 4 and 5)"
FINAL="${SUMMARY_RC}"
case "${FINAL}" in
  0|14|10|11|15) ;;
  *) flag "the summary ended with exit code ${SUMMARY_RC}, which is not a code of the plan: the run ends with 10 (read logs/summary.log)"
     FINAL=10 ;;
esac
say "exit code of run G-${RUN}: ${FINAL}.  Nothing was shut down or deleted.  Nothing is resumed or repeated."
exit "${FINAL}"
