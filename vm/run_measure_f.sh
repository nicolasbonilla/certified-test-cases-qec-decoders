#!/usr/bin/env bash
# =============================================================================
# run_measure_f.sh -- the ordered steps of MEASUREMENT F (PLAN_MEDIDA_F.md, second text of 2026-11-25, after the
#                     independent reader's gate, reports/44, and before any shot of the measurement): sampled
#                     logical error rates of the Fast pipeline and of PyMatching alone on the same shots, d = T = 9,
#                     bases X and Z, p = 0.003, 0.002, 0.0015, 0.001.
#                     CLOUD MACHINE ONLY (the private Kaggle notebook ideaa-measure-f, one Tesla T4).  Run
#                     vm/setup.sh first with IDEA_A_SETUP_PART=base (stim and pymatching only).
#
#   bash vm/run_measure_f.sh
#
# What it does, in this order (src/f_measure.py does the measurement; this script is the gates around it):
#   00   the rules gate FIRST: the author's acceptance of stop rule 1 (src/rules_gate.py, unchanged; the measurement
#        uses the margin of rule 1b and stop rule 2); then PLAN_MEDIDA_F.md and its SHA-256 (pinned as ONE constant,
#        src/f_core.py PLAN_F_SHA256, read from there), the hash of src/ and vm/, the graphics card (a T4 or newer,
#        as session 6), the Fast weight file (parse, SHA-256, size, architecture), free disk space
#   01   self-checks: those of the modules the measurement stands on (tests/run_all.py with the names of the tests of
#        the weight reader, my copy of the network, the encoding, the circuit, the pipeline, the integration and the
#        32-bit screen), then those of the measurement (tests/test_measure_f.py: seeded random networks, never the
#        released weights)
#   02   the measurement (src/f_measure.py run): stop rule 2, the port check at d = 9 (800 inputs), then the four
#        values of p with their own time limits (30, 60, 110 and 260 minutes; a p is cut only between blocks).  The
#        program is told when this step ends (--step-end-epoch) and starts no block that could not be finished,
#        with the double-precision passes then waiting, 120 s before that end (plan section 2; reports/44, B1): a
#        complete run does not end in the step's own time limit.  The time it is told is never later than the
#        moment at which the step's limit really fires (reports/44, N3: see STEP_END below).  The ledger of the
#        measurement (f_ledger.json) is written before each block, the checkpoint (f_checkpoint.json) after each
#        block
#   03   src/f_measure.py summarize: F_SUMMARY.txt and f_results.json FROM THE CHECKPOINT, whatever happened.  What
#        may be said after a stop is fixed by the plan (section 5) and applied by the summary: after exit 15 no
#        sentence for any p; after exit 10 by the cap of double-precision passes, a signal or a kill from outside,
#        a p that is "complete" or "cut" keeps its sentences and the p in progress has none; after exit 10 by any
#        other cause (a defect, an unexpected error) no sentence for any p, as after exit 15 (reports/44, N1; the
#        summary says which case it is); nothing is resumed or repeated
#
# NVIDIA's code is NOT downloaded and NOT run by this measurement.  The ledger of the search cap is not read or
# written: this script and the programs it calls know one ledger, f_ledger.json, in the output folder (and, only if
# the author decides on a later run, the f_ledger.json of the earlier run under f_prior/ next to src/).
#
# Time (minutes; plan section 2: "the steps of the session add up to 536 minutes"): set-up window 15; self-checks
# 6 + 10; the measurement 500 (the plan's 30 + 60 + 110 + 260 = 460, plus stop rule 2, the port check and the
# circuits before the shots, plus the block in progress at each cut); the summary 5.  SESSION_CAP_MIN (540, never
# more: no step runs past 9 hours) bounds everything; the measurement is told the time by which it must have stopped
# starting blocks (--deadline-epoch) and the time at which its step ends (--step-end-epoch).
#
# The script NEVER shuts the machine down and NEVER deletes anything.
#
# Exit code (PLAN_MEDIDA_F.md section 5):
#            0  = all four values of p ran to their number of shots
#            14 = at least one value of p was cut
#            10 = stopped early: a refused start, a failed self-check, the cap of double-precision passes, a kill,
#                 a defect or an unexpected error (after the cap, a signal or a kill from outside, a p that is
#                 "complete" or "cut" keeps its sentences and the p in progress has none; after any other cause no
#                 sentence is said for any p)
#            11 = stop rule 2: the zero syndrome gives a correction
#            15 = THE SCREEN DISAGREES WITH MY COPY (the port check, or any re-evaluated shot): no sentence for any p
#
# Environment variables (all optional): IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT, FAST_WEIGHTS, REQUIRE_GPU (default 1
# on Kaggle), SESSION_CAP_MIN=540, IDEA_A_SESSION_T0, IDEA_A_PYTHON, F_SUB_BATCH, F_POST_THREADS, F_F64_WORKERS,
# F_F64_THREADS (how the work is spread over the processor; they change no number of the plan)
# =============================================================================
set -uo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_MEDIDA_F.md"
PRIOR_LEDGER="${AUDIT_DIR}/f_prior/f_ledger.json"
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
REQUIRE_GPU="${REQUIRE_GPU:-${ON_KAGGLE}}"
WEIGHTS_DIR="${IDEA_A_WEIGHTS:-${WORK}/weights}"
OUT="${IDEA_A_OUT:-${WORK}/measure_f}"
LOGS="${OUT}/logs"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
# deterministic cuBLAS for the 32-bit screen (PLAN_SESION_4.md section 2, unchanged; src/screen_torch.py refuses
# another value)
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

# the limits, in minutes
SETUP_WINDOW_MIN=15
LIMIT_01_BASE=6                                # the self-checks of the modules the measurement stands on
LIMIT_01_F=10                                  # the self-checks of the measurement
PLAN_P_LIMITS_MIN=460                          # PLAN_MEDIDA_F.md section 2: 30 + 60 + 110 + 260 (src/f_core.py TABLE)
BEFORE_SHOTS_MIN=15                            # stop rule 2, the port check, the circuits and the matchers
BLOCKS_IN_PROGRESS_MIN=25                      # the block in progress at each cut, its double-precision passes
LIMIT_MEASURE=$(( PLAN_P_LIMITS_MIN + BEFORE_SHOTS_MIN + BLOCKS_IN_PROGRESS_MIN ))     # 500
DEADLINE_RESERVE_MIN=8                         # the measurement stops starting blocks this long before its step ends
LIMIT_SUMMARY=5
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

mkdir -p "${OUT}" "${LOGS}"
exec > >(tee -a "${LOGS}/measure_f.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
MEASURE_RC=""                                  # the exit code of step 02, once it has run (the summary is told it)
CODE_HASH=""
GPU_TEXT="not examined"
RULES_SHA="not computed"
PLAN_SHA="not computed"
if [ -f "${OUT}/flags.txt" ]; then
  mv "${OUT}/flags.txt" "${OUT}/flags.previous.$(date +%s).txt"
fi
: > "${OUT}/flags.txt"

say() { echo "[measure F $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
flag() { echo "$*" >> "${OUT}/flags.txt"; say "FLAG: $*"; }
elapsed_min() { echo $(( ( $(date +%s) - T_SESSION ) / 60 )); }
remaining_min() { echo $(( SESSION_CAP_MIN - ( $(date +%s) - T_SESSION ) / 60 )); }
until_min() { echo $(( ( $1 - $(date +%s) ) / 60 )); }
at_least() { if [ "$1" -lt "$2" ]; then echo "$2"; else echo "$1"; fi; }
at_most() { if [ "$1" -gt "$2" ]; then echo "$2"; else echo "$1"; fi; }
setup_limit() { at_least "$(at_most "$1" "$(until_min "${SETUP_END}")")" 1; }

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]: the command under a time limit, its output in logs/NAME.log, its exit
# code in LAST_RC and in steps.tsv.  The limit is cut by what the session cap leaves (less the summary's minutes).
STEP_LIMIT_USED=0
run_step() {
  local name="$1" limit="$2"
  shift 2
  local logf="${LOGS}/${name}.log"
  local budget t0 t1
  budget=$(( $(remaining_min) - LIMIT_SUMMARY ))
  if [ "${budget}" -lt 1 ]; then
    LAST_RC=125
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
  printf '%s\t%s\t%s\n' "${name}" "${LAST_RC}" "$(( t1 - t0 ))" >> "${OUT}/steps.tsv"
  say "END   ${name}: exit code ${LAST_RC} after $(( (t1 - t0) / 60 )) min $(( (t1 - t0) % 60 )) s"
  tail -n 12 "${logf}" | sed 's/^/        | /'
  return 0
}

SUMMARY_RC=10
write_summary() {   # write_summary STATUS REASON: F_SUMMARY.txt and f_results.json from the checkpoint, always
  local status="$1" reason="${2:-}"
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/f_measure.py" ]; then
    printf 'MEASUREMENT F (PLAN_MEDIDA_F.md) -- SUMMARY\nstatus            : %s\nreason            : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/F_SUMMARY.txt"
    cat "${OUT}/F_SUMMARY.txt"
    SUMMARY_RC=10
    return 0
  fi
  # how the measurement's process ended, when it was started (124 or 137: the step's limit or a kill).  The summary
  # uses it only for a checkpoint that still says 'running': a kill from outside, or a program that ended by itself
  local rc_args=()
  case "${MEASURE_RC:-}" in
    ''|*[!0-9]*) ;;
    *) rc_args=(--measure-rc "${MEASURE_RC}") ;;
  esac
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/f_measure.py" summarize --out "${OUT}" \
    --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" \
    --code-hash "${CODE_HASH}" --gpu "${GPU_TEXT}" --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" \
    --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" \
    ${rc_args[@]+"${rc_args[@]}"} > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/F_SUMMARY.txt" ]; then
    printf 'MEASUREMENT F (PLAN_MEDIDA_F.md) -- SUMMARY\nstatus            : %s\nreason            : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/F_SUMMARY.txt"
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
say "Measurement F (PLAN_MEDIDA_F.md).  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- 00: the rules gate first, then the plan's pin, the code, the card, the weights ---------------------------------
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
for f in f_core.py f_stats.py f_ledger.py f_reeval.py f_measure.py f_summary.py screen_torch.py scan_weight1.py \
         s5b_core.py encode.py pipeline.py model.py circuit.py st_reader.py _util.py tests/run_all.py \
         tests/test_measure_f.py; do
  [ -f "${SRC}/${f}" ] || stop_session 10 "src/${f} is missing: the code dataset is incomplete; nothing starts"
done
if [ ! -f "${PLAN_FILE}" ]; then
  stop_session 10 "PLAN_MEDIDA_F.md is not next to src/ and vm/ (${PLAN_FILE}): the measurement cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
PLAN_PIN="$("${PY}" "${SRC}/f_measure.py" plan-pin 2>/dev/null | tail -n 1)"      # the ONE constant: src/f_core.py
say "plan of the measurement: ${PLAN_FILE}; SHA-256 ${PLAN_SHA}; pinned in src/f_core.py: ${PLAN_PIN}"
if [ -z "${PLAN_PIN}" ] || [ "${PLAN_SHA}" != "${PLAN_PIN}" ]; then
  stop_session 10 "PLAN_MEDIDA_F.md has SHA-256 ${PLAN_SHA}, but the code pins ${PLAN_PIN:-nothing readable}: a changed plan needs the code to pin it first (src/f_core.py PLAN_F_SHA256); the measurement does not start"
fi
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi
PRIOR_ARGS=()
if [ -f "${PRIOR_LEDGER}" ]; then
  PRIOR_ARGS=(--prior-ledger "${PRIOR_LEDGER}")
  flag "f_prior/f_ledger.json travels with the code: the ledger of an earlier run of measurement F.  The program refuses to start if it counts any screened shot (the plan foresees one run); if it counts none, its passes are carried"
fi

# the graphics card: a T4 or newer (compute capability 7.5 or higher), as session 6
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
    stop_session 10 "the graphics card is older than a T4: ${GPU_TEXT}; compute capability 7.5 or higher is asked for, as in session 6"
  fi
fi
REQ_GPU_ARGS=()
if [ "${REQUIRE_GPU}" = "1" ]; then
  REQ_GPU_ARGS=(--require-gpu)
  if [ "${HAS_GPU}" != "1" ]; then
    stop_session 10 "no graphics card is visible to PyTorch: the 32-bit screen of the measurement runs on the graphics card. Set REQUIRE_GPU=0 to run anyway (the screen then runs on the processor, about a hundred times slower: every p would be cut)"
  fi
fi
if [ "${HAS_GPU}" != "1" ]; then
  flag "no graphics card: the screen runs on the processor (its CPU fallback, said in the summary); every p will be cut early"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}"
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
  stop_session 10 "the Fast weight file was not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 1000000 ]; then
  stop_session 10 "less than 1 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
fi
run_step 00_weights_fast "$(setup_limit 5)" "${PY}" "${SRC}/st_reader.py" "${FAST}" --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
run_step 00_model_fast "$(setup_limit 5)" "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
if [ "$(until_min "${SETUP_END}")" -lt 0 ]; then
  flag "the set-up and the checks of the inputs took $(elapsed_min) min, more than the ${SETUP_WINDOW_MIN} foreseen: the later steps keep their own limits; the session cap cuts the last ones"
fi

# ---- 01: the self-checks ---------------------------------------------------------------------------------------------
run_step 01_selfcheck_base "${LIMIT_01_BASE}" "${PY}" "${SRC}/tests/run_all.py" test_st_reader test_model test_encode \
  test_circuit test_pipeline test_integration test_screen_torch
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of the modules the measurement stands on failed (${LOGS}/01_selfcheck_base.log): nothing of the plan is run"
run_step 01_selfcheck_f "${LIMIT_01_F}" env IDEA_A_FAST_WEIGHTS="${FAST}" "${PY}" "${SRC}/tests/test_measure_f.py"
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of measurement F failed (${LOGS}/01_selfcheck_f.log): nothing of the plan is run"
grep -E '^INFO' "${LOGS}/01_selfcheck_f.log" | sed 's/^/        | /' || true

# ---- 02: the measurement ---------------------------------------------------------------------------------------------
L_MEASURE="$(at_most "${LIMIT_MEASURE}" "$(at_least $(( $(remaining_min) - LIMIT_SUMMARY )) 1)")"
if [ "${L_MEASURE}" -lt "${LIMIT_MEASURE}" ]; then
  flag "the limit of the measurement step was cut from ${LIMIT_MEASURE} to ${L_MEASURE} min by the session cap: the last values of p may be cut before their own limit, by the clock and the number of passes waiting for double precision, never by which decoder erred"
fi
DEADLINE=$(( $(date +%s) + 60 * ( $(at_least $(( L_MEASURE - DEADLINE_RESERVE_MIN )) 1) ) ))
# The end of this step, as the program is told it: NEVER LATER than the moment at which the step's time limit really
# fires, in every case (reports/44, N3), so that the 120 s which the program keeps before STEP_END are 120 s or more
# before the real limit.  run_step reads the clock again, later, and gives the step, from its own start,
#     min( L_MEASURE , SESSION_CAP_MIN - LIMIT_SUMMARY - the whole minutes elapsed since T_SESSION )   minutes.
#   * the first ends 60 * L_MEASURE seconds after run_step starts the program, which is after now:
#     at or after   now + 60 * L_MEASURE;
#   * the second ends, whatever minute boundary falls between here and there (whole minutes are rounded DOWN, so
#     the minutes left are rounded UP), at or after   CAP_END = T_SESSION + 60 * (SESSION_CAP_MIN - LIMIT_SUMMARY).
# STEP_END is the earlier of the two.  (Before, only the first was taken: when the session cap bound the step and a
# minute boundary fell in between, the real limit came up to 60 s before STEP_END.)
STEP_END=$(( $(date +%s) + 60 * L_MEASURE ))
CAP_END=$(( T_SESSION + 60 * ( SESSION_CAP_MIN - LIMIT_SUMMARY ) ))
if [ "${CAP_END}" -lt "${STEP_END}" ]; then
  STEP_END="${CAP_END}"
fi
MEASURE_T0=$(date +%s)
run_step 02_measure "${L_MEASURE}" "${PY}" "${SRC}/f_measure.py" run --out "${OUT}" --fast "${FAST}" --plan "${PLAN_FILE}" \
  --code-hash "${CODE_HASH}" --deadline-epoch "${DEADLINE}" --step-end-epoch "${STEP_END}" \
  ${REQ_GPU_ARGS[@]+"${REQ_GPU_ARGS[@]}"} \
  ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} --sub-batch "${F_SUB_BATCH:-2048}" --post-threads "${F_POST_THREADS:-2}" \
  --f64-workers "${F_F64_WORKERS:-1}" --f64-threads "${F_F64_THREADS:-2}"
MEASURE_RC="${LAST_RC}"
grep -E 'shots screened in|closed:|no block is started|^.*=====|port check|stop rule 2|FLAG|END:' "${LOGS}/02_measure.log" | tail -n 40 | sed 's/^/        | /' || true
# timeout returns 124 (137 after its kill) when the step's limit fired.  The measurement then stops by itself after
# the signal and writes its own code into its checkpoint; a process that was killed leaves the checkpoint saying
# 'running', which stands for 10.  What the checkpoint says decides (an older one is not read: this run wrote it).
CK_CODE="$("${PY}" "${SRC}/f_measure.py" exit-code --out "${OUT}" 2>/dev/null | tail -n 1)"
case "${CK_CODE}" in ''|*[!0-9]*) CK_CODE=10 ;; esac
CK_MTIME="$(stat -c %Y "${OUT}/f_checkpoint.json" 2>/dev/null || echo 0)"
case "${CK_MTIME}" in ''|*[!0-9]*) CK_MTIME=0 ;; esac
if [ "${CK_MTIME}" -lt "${MEASURE_T0}" ]; then
  CK_CODE=10
  flag "the measurement left no checkpoint of this run (${OUT}/f_checkpoint.json): nothing was measured"
fi
FINAL="${MEASURE_RC}"
case "${MEASURE_RC}" in
  0|14|10|11|15)
    if [ "${CK_CODE}" != "${MEASURE_RC}" ]; then
      flag "the measurement ended with exit code ${MEASURE_RC}, its checkpoint stands for ${CK_CODE}: the checkpoint decides"
      FINAL="${CK_CODE}"
    fi ;;
  124|137)
    FINAL="${CK_CODE}"
    flag "the measurement ran past its step limit of ${STEP_LIMIT_USED} min (timeout's exit code ${MEASURE_RC}); its checkpoint stands for exit code ${CK_CODE}" ;;
  125)
    FINAL=10
    flag "the measurement was not started: the session cap left no time for it" ;;
  *)
    FINAL=10
    flag "the measurement ended with exit code ${MEASURE_RC} (an error: ${LOGS}/02_measure.log); what its checkpoint holds is in the summary" ;;
esac
if [ -f "${OUT}/F_SCREEN_DISAGREES.json" ] && [ "${FINAL}" != "15" ]; then
  flag "a record of a disagreement of the screen exists (${OUT}/F_SCREEN_DISAGREES.json): the exit code is 15"
  FINAL=15
fi
case "$("${PY}" -c 'import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8")).get("numbers_as_planned"))
except Exception:
    print("unreadable")' "${OUT}/f_checkpoint.json" 2>/dev/null | tail -n 1)" in
  True) ;;
  *) flag "THE MEASUREMENT DID NOT RUN WITH THE PLAN'S NUMBERS, or its checkpoint cannot be read (see 'differences_from_plan' in f_checkpoint.json)" ;;
esac

# ---- 03: the summary, from the checkpoint, whatever happened ---------------------------------------------------------
say "end of the steps after $(elapsed_min) min; exit code of the measurement: ${FINAL}"
case "${FINAL}" in
  15) stop_session 15 "MEASUREMENT STOPPED: THE SCREEN DISAGREES WITH MY COPY (the port check, ${OUT}/f_port_check.json, or a re-evaluated shot, ${OUT}/F_SCREEN_DISAGREES.json).  PLAN_MEDIDA_F.md section 5: after exit 15 no sentence is said for any p; nothing is resumed or repeated" ;;
  11) stop_session 11 "STOP RULE 2: the zero syndrome gives a correction in my copy or in the screen (${OUT}/f_checkpoint.json, 'rule2'); no shot was sampled" ;;
  10) stop_session 10 "the measurement stopped early (a refused start, the cap of double-precision passes, a kill, a defect or an error; ${LOGS}/02_measure.log and 'stop' in ${OUT}/f_checkpoint.json).  PLAN_MEDIDA_F.md section 5: after exit 10 by the cap of double-precision passes, a signal or a kill from outside, a p whose status is 'complete' or 'cut' keeps its sentences and the p that was in progress has none; after exit 10 by any other cause (a defect, an unexpected error) no sentence is said for any p; the summary says which of the two it is ('EXIT 10, THE CAUSE'); nothing is resumed or repeated" ;;
  14) write_summary "THE MEASUREMENT ENDED; AT LEAST ONE VALUE OF p WAS CUT" "a p that was cut is given with the shots made (sentence F.04); a cut depends on the clock and on how many shots had to wait for double precision, never on which decoder erred" ;;
  0) write_summary "THE MEASUREMENT ENDED" "all four values of p ran to their number of shots" ;;
  *) stop_session 10 "unexpected exit code ${FINAL}" ;;
esac
say "Nothing was shut down or deleted. The author decides what happens next."
if [ "${SUMMARY_RC}" != "${FINAL}" ]; then
  say "NOTE  the summary's own exit code is ${SUMMARY_RC}, the measurement's ${FINAL}"
  case "${SUMMARY_RC}" in
    0|14) ;;
    *) exit 10 ;;
  esac
fi
if [ "${FINAL}" = "14" ]; then exit 14; fi
exit 0
