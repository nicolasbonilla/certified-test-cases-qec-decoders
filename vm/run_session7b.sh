#!/usr/bin/env bash
# =============================================================================
# run_session7b.sh -- the ordered steps of PART B of the SEVENTH session of "Idea A" (PLAN_SESION_7.md, sixth text
#                     of 2026-11-25, section 4: "Part B (graphics card), only if part A leaves at least one hit with
#                     the two proofs").  CLOUD MACHINE ONLY (the private Kaggle notebook ideaa-session-7b, one Tesla
#                     T4).  Run vm/setup.sh first with IDEA_A_SETUP_PART=base.
#
# Part B EVALUATES NO CANDIDATE and makes no certificate of R4.3 or R4.4.  It reads what part A left (the folder
# session7_prior/ of the code dataset: the ledger, the hit list, the results of R4.3 and R4.4) and runs NVIDIA's code,
# unmodified, at the pinned commit, on the hits that satisfy the two proofs at p = 0.006, at d = 21, p = 0.006 ONLY.
#
#   00   the rules gate FIRST (src/rules_gate.py); PLAN_SESION_7.md and its SHA-256 (src/s7_core.py PLAN7_SHA256);
#        the declaration (SESSION7_EARLIER_RUNS.txt: 1); the six pinned inputs; the files of part A in
#        session7_prior/ (required ones present, their SHA-256 against part A's SHA256SUMS.txt, the plan and the
#        candidates file they were written for, all 148 candidates evaluated); the prior of rule 3 (493,165 plus the
#        ledger of part A); no part B before (there is no third run); the graphics card (rule 1(b): a T4 or newer);
#        the Fast weight file
#   01   self-checks: those of sessions 1-4 (src/tests/run_all.py --session3 --session4, which exercise
#        reference_dump.py and confirm_hits.py) and the rules of session 7 (src/tests/test_session7.py --pure)
#   02   b-plan: the hits of part A with the two proofs at p = 0.006; their syndromes are built again from their
#        members with the pinned circuits and compared, event for event, with what part A re-evaluated and certified
#   03   R4.2, exactly as steps 03a-03g of vm/run_session6.sh: NVIDIA's repository at the pinned commit (vm/setup.sh,
#        part nvidia); reserved in the ledger of rule 3, in ONE write BEFORE the dump: NVIDIA's rows (256 rows per
#        basis with hits, the hit rows repeated, 5 passes per row and basis: at most 2,560), the pass that
#        confirm_hits.py makes of my copy on each distinct hit sent (at most 148) and NVIDIA's warm-up rows (2 per
#        basis, from what the plan's table leaves unused); NVIDIA's module on the hits only
#        (src/reference_dump.py --distances 21 --ps 0.006 --shots-file --no-zero-row --batch-exact 64) and the
#        comparison with my copy (src/confirm_hits.py --ps 0.006 --no-zero-row --margin 0.014380839148401492
#        --no-emulation).  Its three outcomes (src/session7.py nvidia-outcome), with the strict reading of the plan
#        of session 6: (a) it ran; (b) a hard check failed (a defect: everything stops, rule 1); (c) anything else:
#        R4.2 is 'not decided' for EVERY hit (an incomplete dump certifies nothing) and the sets stay at 'the two
#        proofs'
#   04   src/session7.py summarize --part b: SESSION7B_SUMMARY.txt ('certified at p = 0.006' per hit)
#
# Time (PLAN_SESION_7.md section 4, sixth text): set-up of NVIDIA's code 15 minutes, the dump 80, the comparison 10,
# the other steps 15 and 10: here 15 for the set-up and the input checks, 15 for the self-checks, 10 for b-plan, 10
# for the summary.  SESSION_CAP_MIN (540, never more) bounds everything.
#
# NVIDIA's unmodified program is run through its launcher ONLY (--runner launcher: no rescue inside the driver's
# process).  After the dump, src/session7.py nvidia-passes reads the driver's own records: rows that the driver
# passed again by itself (an attempt repeated after an out-of-memory error, the double-precision tier moved to the
# processor; at most 2,048 rows, 2,050 passes with the warm-up row of a repeated compiled run) are written to the
# ledger AFTER they were made, against reserve 1 of session 6, and the exit code is then 14 whatever R4.2 found (a
# failed hard check or a defect keep their own code 11 or 13: plan sections 3 and 6).  Part B makes NO certificate
# of R4.3 or R4.4.
#
# The script NEVER shuts the machine down and NEVER deletes anything.
#
# Exit code (plan section 6):
#            20 = R4.2 ran; no hit is certified at p = 0.006
#            21 = AT LEAST ONE FAILING SET CERTIFIED AT p = 0.006 (read SESSION7B_SUMMARY.txt)
#            14 = R4.2 is 'not decided' (outcome (c)): the sets stay at 'the two proofs'
#            10 = stopped early: a refused start, a failed self-check, no hit with the two proofs at p = 0.006
#            11 = stopped by rule 1: a failed hard check on NVIDIA's module
#            13 = stopped: a defect
#
# Environment variables (all optional): IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT, FAST_WEIGHTS, REQUIRE_GPU (default 1
# on Kaggle), SESSION_CAP_MIN=540, IDEA_A_SESSION_T0, IDEA_A_PYTHON, IDEA_A_NVIDIA_DIR, FORCE=0
# =============================================================================
set -uo pipefail

PART="b"
AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_7.md"
IN_DIR="${AUDIT_DIR}/session7_inputs"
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
NVIDIA_DIR="${IDEA_A_NVIDIA_DIR:-${WORK}/nvidia/Ising-Decoding}"
NVIDIA_COMMIT="12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"
REQUIRE_GPU="${REQUIRE_GPU:-${ON_KAGGLE}}"
WEIGHTS_DIR="${IDEA_A_WEIGHTS:-${WORK}/weights}"
OUT="${IDEA_A_OUT:-${WORK}/session7b}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"

D=21                                           # PLAN_SESION_7.md: one distance
TAG="s7_fast_d21"                              # src/s7_core.py NVIDIA_TAG
ND="${OUT}/nvidia_d21"                         # src/s7_core.py nvidia_dir
FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
PS_LIST="0.006"                                # PLAN_SESION_7.md section 4: part B at p = 0.006 ONLY
MARGIN_FAST="0.014380839148401492"             # --margin, the exact value (rule 1b margin of the Fast model)
BATCH_EXACT=64                                 # --batch-exact 64, as in session 6

FORCE="${FORCE:-0}"
# PLAN_SESION_7.md section 4 (sixth text): "Its limits: set-up of NVIDIA's code 15 minutes, the dump 80, the
# comparison 10, the other steps 15 and 10" (minutes; src/s7_core.py STEP_LIMITS_B_MIN, checked by the self-checks)
SETUP_WINDOW_MIN=15
LIMIT_01=15
LIMIT_BPLAN=10
LIMIT_NVIDIA=105
NV_SETUP_MIN=15                                # of the 105 minutes: 15 for the set-up of NVIDIA's code,
NV_DUMP_MIN=80                                 # 80 for the dump (NVIDIA's code has never run at d = 21),
NV_CONFIRM_MIN=10                              # 10 for the comparison
LIMIT_SUMMARY=10
NV_BOOKKEEPING_MIN=1
NV_DUMP_NEEDS_MIN=6
NV_CONFIRM_NEEDS_MIN=4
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

mkdir -p "${OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session7b.log") 2>&1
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
    printf 'IDEA A -- SESSION 7, PART B -- SUMMARY\nstatus       : %s\nreason       : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION7B_SUMMARY.txt"
    cat "${OUT}/SESSION7B_SUMMARY.txt"
    SUMMARY_RC=1
    return 0
  fi
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/session7.py" summarize --part "${PART}" \
    --out "${OUT}" --inputs-dir "${IN_DIR}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} --status "${status}" --reason "${reason}" \
    --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" --code-hash "${CODE_HASH}" --steps-tsv "${OUT}/steps.tsv" \
    --flags "${OUT}/flags.txt" --gpu "${GPU_TEXT}" --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" \
    --declared "${EARLIER_RUNS}" --stop-code "${stop_code}" > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/SESSION7B_SUMMARY.txt" ]; then
    printf 'IDEA A -- SESSION 7, PART B -- SUMMARY\nstatus       : %s\nreason       : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION7B_SUMMARY.txt"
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
say "Idea A, session 7, part B (R4.2 at p = 0.006 only; no candidate is evaluated).  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- 00: the rules gate first, then the set-up and the checks of the inputs -----------------------------------------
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
  ''|*[!0-9]*) stop_session 10 "the declaration of earlier runs of session 7 (${DECL_FILE}) is missing or malformed: ${EARLIER_RUNS}. It must hold one line 'earlier_runs_of_session7: N' (1 for part B; kaggle/PASOS_KAGGLE_S7.md)" ;;
esac
say "earlier runs of session 7 declared: ${EARLIER_RUNS}; session7_prior/ present: ${PRIOR_SET}"
if [ "${PRIOR_SET}" != "1" ] || [ "${EARLIER_RUNS}" = "0" ]; then
  stop_session 10 "part B needs the files of part A in session7_prior/ of the code dataset (present: ${PRIOR_SET}) and the declaration 'earlier_runs_of_session7: 1' (declared: ${EARLIER_RUNS}); kaggle/PASOS_KAGGLE_S7.md"
fi
# every command that opens the ledger gets the same arguments (the prior must be the same in every step)
LEDGER_ARGS=(--part "${PART}" --inputs-dir "${IN_DIR}" --earlier-runs "${EARLIER_RUNS}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"})

"${PY}" "${SRC}/session7.py" check-inputs --out "${OUT}" --plan "${PLAN_FILE}" --rules "${RULES_FILE}" \
  "${LEDGER_ARGS[@]}" > "${LOGS}/00_inputs.log" 2>&1
INPUTS_RC=$?
sed 's/^/        | /' "${LOGS}/00_inputs.log"
if [ "${INPUTS_RC}" != "0" ]; then
  stop_session 10 "the inputs of PLAN_SESION_7.md section 1 are missing or are not the pinned files, the files of part A in session7_prior/ are missing, changed, incomplete or written for another plan, the ledger of part A is absent or does not match the declaration, or part B was already made (there is no third run) (session7.py check-inputs exit code ${INPUTS_RC}; ${LOGS}/00_inputs.log); kaggle/PASOS_KAGGLE_S7.md"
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
if [ "${HAS_GPU}" != "1" ]; then
  if [ "${REQUIRE_GPU}" = "1" ]; then
    stop_session 10 "no graphics card is visible to PyTorch: R4.2 needs NVIDIA's deployed 16-bit arithmetic on a graphics card; nothing was reserved in the ledger"
  fi
  stop_session 10 "no graphics card: R4.2 cannot be done and part B has nothing else to do; nothing was reserved in the ledger"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}"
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

# ---- 01: the self-checks ---------------------------------------------------------------------------------------------
STEP01_END=$(( $(date +%s) + 60 * LIMIT_01 ))
run_step 01_selfcheck_7 3 env IDEA_A_S7_INPUTS="${IN_DIR}" "${PY}" "${SRC}/tests/test_session7.py" --pure
[ "${LAST_RC}" = "0" ] || stop_session 10 "the rules of session 7 failed their self-checks (${LOGS}/01_selfcheck_7.log): nothing is run"
mark_done 01_selfcheck_7
run_step 01_selfcheck "$(at_least "$(until_min "${STEP01_END}")" 1)" "${PY}" "${SRC}/tests/run_all.py" --session3 --session4
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks of sessions 1-4 failed (${LOGS}/01_selfcheck.log): nothing is run"
mark_done 01_selfcheck

# ---- 02: which hits go to NVIDIA's module (no pass of any network) --------------------------------------------------
run_step 02_b_plan "${LIMIT_BPLAN}" "${PY}" "${SRC}/session7.py" b-plan --out "${OUT}" "${LEDGER_ARGS[@]}"
case "${LAST_RC}" in
  0) mark_done 02_b_plan ;;
  3) stop_session 10 "part B has nothing to do: $(json_get "${ND}/nvidia_plan.json" reason) (PLAN_SESION_7.md section 4: part B only if part A leaves at least one hit with the two proofs); NVIDIA's code was not downloaded and nothing was reserved in the ledger" ;;
  5) stop_session 13 "a defect before NVIDIA's code: the syndrome of a hit built again from its members is not the one part A certified, or the hit list is not in the order of rule 4 (${OUT}/DEFECT_b_plan.json; ${LOGS}/02_b_plan.log)" ;;
  2) stop_session 10 "b-plan was refused: the files of part A, an input, or a circuit at d = ${D} is not the pinned one (${LOGS}/02_b_plan.log)" ;;
  *) stop_session 10 "b-plan ended with exit code ${LAST_RC} (${LOGS}/02_b_plan.log)" ;;
esac
ROW_LINE="$(grep "^NVIDIA_ROWS " "${LOGS}/02_b_plan.log" | tail -n 1)"
# shellcheck disable=SC2086
set -- ${ROW_LINE}
BASES_NV="${2:-}"; N_ROWS="$(num_or "${3:-}" 0)"; DISTINCT="$(num_or "${4:-}" 0)"
NV_NPZ="${ND}/${TAG}_hits_for_nvidia.npz"
NV_JSON="${ND}/${TAG}_hits_for_nvidia.json"
if [ -z "${BASES_NV}" ] || [ "${N_ROWS}" -lt 1 ] || [ ! -f "${NV_NPZ}" ] || [ ! -f "${NV_JSON}" ]; then
  stop_session 10 "b-plan left no readable file of hits for NVIDIA's module (${LOGS}/02_b_plan.log)"
fi

# ---- 03: R4.2, NVIDIA's module on those hits only, at p = 0.006 only (as steps 03a-03g of run_session6.sh) -----------
R42_STOP=0
R42_RAN=0
COUNTED_AFTER=0
NV_END=$(( $(date +%s) + 60 * LIMIT_NVIDIA ))
nv_left() { until_min "${NV_END}"; }
NV_PREPARED=0
NV_DUMP_RC="none"
NV_CONFIRM_RC="none"
if [ -n "${CUBLAS_WORKSPACE_CONFIG+x}" ]; then CUBLAS_SHOWN="'${CUBLAS_WORKSPACE_CONFIG}'"; else CUBLAS_SHOWN="not set"; fi
say "R4.2: ${DISTINCT} distinct hits, ${N_ROWS} rows per basis (${BASES_NV}), p = ${PS_LIST} only; of the ${LIMIT_NVIDIA} minutes: ${NV_SETUP_MIN} for the set-up, ${NV_DUMP_MIN} for the dump, ${NV_CONFIRM_MIN} for the comparison"
# (1) the set-up
run_step 03b_setup_nvidia "$(at_least "$(at_most "${NV_SETUP_MIN}" "$(nv_left)")" 1)" env IDEA_A_SETUP_PART=nvidia IDEA_A_SETUP_MODE="${IDEA_A_SETUP_MODE:-auto}" \
  IDEA_A_WORK="${WORK}" IDEA_A_PYTHON="${PY}" bash "${AUDIT_DIR}/vm/setup.sh"
SETUP_RC="${LAST_RC}"
if [ -f "${WORK}/setup_env.sh" ]; then
  # shellcheck disable=SC1091
  . "${WORK}/setup_env.sh"
  NVIDIA_DIR="${IDEA_A_NVIDIA_DIR:-${NVIDIA_DIR}}"
fi
HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD 2>/dev/null || echo none)"
if [ "${SETUP_RC}" != "0" ] || [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ]; then
  INCOMPLETE=1
  flag "NVIDIA's code could not be prepared (set-up exit code ${SETUP_RC}; clone at ${HEAD_NOW}); R4.2 is 'not decided'; nothing was reserved in the ledger for it"
else
  mark_done 03b_setup_nvidia
  NV_PREPARED=1
  NVIDIA_CLONED="yes, at the pinned commit ${NVIDIA_COMMIT}"
  flag "NVIDIA's repository was cloned at the pinned commit; NVIDIA's code runs on the hit rows only (no zero-syndrome row, no calibration row), at p = ${PS_LIST} only, with the machine's own cuBLAS setting (CUBLAS_WORKSPACE_CONFIG ${CUBLAS_SHOWN})"
fi
# (2) the dump; NVIDIA's rows are reserved in the ledger of rule 3 BEFORE it is launched (write-ahead)
if [ "${NV_PREPARED}" = "1" ]; then
  LIMIT_DUMP="$(at_most "${NV_DUMP_MIN}" $(( $(nv_left) - NV_CONFIRM_NEEDS_MIN - NV_BOOKKEEPING_MIN )))"
  if [ "${LIMIT_DUMP}" -lt "${NV_DUMP_NEEDS_MIN}" ]; then
    INCOMPLETE=1
    flag "NVIDIA's module was not started: ${LIMIT_DUMP} min were left for it in R4.2's ${LIMIT_NVIDIA} minutes (at least ${NV_DUMP_NEEDS_MIN} needed): R4.2 is 'not decided'; nothing was reserved in the ledger for it"
  else
    run_step 03c_reserve 2 "${PY}" "${SRC}/session7.py" nvidia-reserve --out "${OUT}" "${LEDGER_ARGS[@]}"
    if [ "${LAST_RC}" != "0" ]; then
      INCOMPLETE=1
      flag "NVIDIA's rows and the comparison's own pass could not be reserved in the ledger of rule 3 (exit code ${LAST_RC}; ${LOGS}/03c_reserve.log): the dump is not launched; R4.2 is 'not decided'"
    else
      mark_done 03c_reserve
      RUNNER_TIMEOUT="$(at_least "$(at_most $(( (LIMIT_DUMP - 3) / 4 )) 20)" 2)"
      run_step 03d_dump "${LIMIT_DUMP}" "${PY}" "${SRC}/reference_dump.py" \
        --repo "${NVIDIA_DIR}" --weights "fast=${FAST}" --out "${ND}/ref_nvidia" \
        --distances "${D}" --bases "${BASES_NV}" --ps "${PS_LIST}" --shots "${N_ROWS}" --calib-shots 0 --no-zero-row \
        --logit-shots "${N_ROWS}" --shots-file "${NV_NPZ}" --device auto \
        --variants fp64,asshipped,asshipped_nocompile --runner launcher \
        --runner-timeout-min "${RUNNER_TIMEOUT}" --resume --batch-exact "${BATCH_EXACT}"
      NV_DUMP_RC="${LAST_RC}"
      if [ "${NV_DUMP_RC}" = "0" ]; then
        mark_done 03d_dump
      else
        INCOMPLETE=1
        flag "NVIDIA's module on the hits ended with exit code ${NV_DUMP_RC} (2 = something is missing, see ${ND}/ref_nvidia/MANIFEST.json; 124 = time limit): its rows are already counted in the ledger"
      fi
      # (3) the comparison (its own pass of my copy was reserved with NVIDIA's rows; the outcome inside its minutes)
      if [ ! -f "${ND}/ref_nvidia/MANIFEST.json" ]; then
        INCOMPLETE=1
        flag "NVIDIA's module left no dump: R4.2 is 'not decided'"
      else
        LIMIT_CONF="$(at_most $(( NV_CONFIRM_MIN - NV_BOOKKEEPING_MIN )) $(( $(nv_left) - NV_BOOKKEEPING_MIN )))"
        if [ "${LIMIT_CONF}" -lt "${NV_CONFIRM_NEEDS_MIN}" ]; then
          INCOMPLETE=1
          flag "confirm_hits.py was not started: ${LIMIT_CONF} min were left for it in R4.2's ${LIMIT_NVIDIA} minutes: R4.2 is 'not decided'"
        else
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
# the outcome of R4.2, mechanically (plan section 4): (a) it ran; (b) a hard check failed; (c) anything else
run_step 03f_outcome 1 "${PY}" "${SRC}/session7.py" nvidia-outcome --out "${OUT}" "${LEDGER_ARGS[@]}" \
  --prepared "${NV_PREPARED}" --dump-rc "${NV_DUMP_RC}" --confirm-rc "${NV_CONFIRM_RC}"
case "${LAST_RC}" in
  0) R42_RAN=1
     say "R4.2 ran: every case of the dump is complete and the comparison ended with its code 30 or 0" ;;
  11) R42_STOP=1 ;;
  3) INCOMPLETE=1
     flag "R4.2 is 'not decided' ($(json_get "${ND}/r42_outcome.json" reasons)): no hit is certified; the sets stay at 'the two proofs' (PLAN_SESION_7.md section 4, outcome (c))" ;;
  *) INCOMPLETE=1
     flag "the outcome of R4.2 could not be written (exit code ${LAST_RC}; ${LOGS}/03f_outcome.log): R4.2 is 'not decided'" ;;
esac
if [ "${NV_CONFIRM_RC}" = "1" ]; then R42_STOP=1; fi
run_step 03g_nvidia_passes "${NV_BOOKKEEPING_MIN}" "${PY}" "${SRC}/session7.py" nvidia-passes --out "${OUT}" "${LEDGER_ARGS[@]}"
case "${LAST_RC}" in
  0|3) ;;
  *) INCOMPLETE=1
     flag "what the driver's records and the comparison say ran could not be compared with what was reserved in the ledger (exit code ${LAST_RC}; ${LOGS}/03g_nvidia_passes.log): to be read by the author" ;;
esac
# plan section 3, "the one kind of pass that cannot be counted before it is made": rows that the driver of NVIDIA's
# code passed again by itself were written to the ledger AFTER they were made, against reserve 1 of session 6; the
# summary says it in its first lines and the exit code of part B is then 14, whatever R4.2 found (a failed hard check
# or a defect keeps its own code 11 or 13: plan section 6)
ROWS_AFTER="$(num_or "$(json_get "${ND}/nvidia_plan.json" rows_counted_after_being_made)" 0)"
ROWS_LOST="$(num_or "$(json_get "${ND}/nvidia_plan.json" rows_that_could_not_be_counted)" 0)"
COUNTED_AFTER=0
if [ "${ROWS_AFTER}" -gt 0 ] || [ "${ROWS_LOST}" -gt 0 ]; then
  COUNTED_AFTER=1
  INCOMPLETE=1
  flag "PASSES COUNTED AFTER BEING MADE: the driver of NVIDIA's code passed rows again by itself; ${ROWS_AFTER} row(s) were written to the ledger after they were made, against reserve 1 of session 6 (2,692; reserve 2 is not touched); ${ROWS_LOST} could not be counted; the exit code of part B is 14 whatever R4.2 found, unless a hard check failed or a defect was found, which keep their own code 11 or 13 (PLAN_SESION_7.md sections 3 and 6)"
fi
if [ "${R42_STOP}" = "1" ]; then
  stop_session 11 "PLAN_SESION_7.md section 4, outcome (b): a failed hard check on NVIDIA's module is a defect and everything stops (rule 1); the author decides with the HARD lines in front of him"
fi

# ---- 04: the summary --------------------------------------------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran); NVIDIA cloned: ${NVIDIA_CLONED}"
if [ "${R42_RAN}" = "1" ] && [ "${COUNTED_AFTER}" = "1" ]; then
  # R4.2 ran AND rows were counted after being made: the header must not deny the sets that R4.2 certified
  write_summary "THE STEPS ENDED; R4.2 RAN; PASSES WERE COUNTED AFTER BEING MADE (read the first lines of the summary)" "what R4.2 found, certified sets included, is in the summary; the exit code is 14 because of the passes counted after being made, unless the summary finds a failed hard check or a defect, which keep their own code 11 or 13 (PLAN_SESION_7.md sections 3 and 6)"
elif [ "${R42_RAN}" = "1" ] && [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; R4.2 RAN; SOMETHING DID NOT COMPLETE (read the flags)" "what R4.2 found is in the summary; what ran could not be compared with what was reserved in the ledger"
elif [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; R4.2 IS NOT DECIDED (read the flags)" "no hit is certified; the sets stay at 'the two proofs'"
else
  write_summary "THE STEPS ENDED" "R4.2 of part B of PLAN_SESION_7.md ran at p = 0.006"
fi
say "Nothing was shut down or deleted. The author decides what happens next."
FINAL="${SUMMARY_RC}"
case "${SUMMARY_RC}" in
  20) if [ "${INCOMPLETE}" = "1" ]; then FINAL=14; fi ;;
  21) if [ "${COUNTED_AFTER}" = "1" ]; then FINAL=14; fi ;;     # plan section 6: 21 before 14, except this case
  14|10|11|13) ;;
  *) flag "the summary ended with exit code ${SUMMARY_RC}, which is not a code of the plan for part B: the run ends with 14 (read logs/summary.log)"
     FINAL=14 ;;
esac
say "exit code of part B: ${FINAL}"
exit "${FINAL}"
