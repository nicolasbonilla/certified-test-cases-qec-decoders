#!/usr/bin/env bash
# =============================================================================
# run_session3.sh -- the ordered steps of the THIRD session of "Idea A" (PLAN_SESION_3.md, written
#                    2026-11-18 before anything of it ran).  CLOUD MACHINE ONLY.  Run vm/setup.sh first
#                    with IDEA_A_SETUP_PART=base (our own packages only; NVIDIA's repository is NOT cloned).
#
#   bash vm/run_session3.sh
#
# What it does, in the plan's order (src/session3.py, one command per step):
#   00   the inputs: the small files of sessions 1 and 2 (SHA-256 pinned in src/s3_common.py, cross-checked;
#        rule 1 PASS for both models), mpmath (needed by the self-checks of rule 4), gmpy2==2.2.1 (MPFR, the
#        rigorous library of R4.3, PLAN_SESION_3.md section 6, 2026-11-19; if it cannot be installed, R4.3 uses
#        mpmath interval arithmetic, the fallback, within one budget for the whole session), the two weight files
#        (parse, SHA-256 against the published values, architecture)
#   01   self-checks: all of sessions 1 and 2, those of the two certificates of rule 4 and those of the driver
#        (src/tests/run_all.py); a failure stops the session here
#   02   plan section 1: the 490 hits of session 2 re-evaluated from their member lists, R4.4 for all 490 at
#        both p, then R4.3 (rigorous) in the plan's order within its 4-hour budget; the verdict per hit and p
#        (with the fallback: only the 3-fault hits here; the 4-fault hits in step 06b)
#   03   plan sections 2 and 3: the demonstrated 3-fault cases and the first 40 demonstrated 4-fault cases
#        mapped to d' = 11 and 13 (T = d'); my copy with the Fast model (d' = 11, 13) and the Accurate model
#        (d' = 13); R4.3 and R4.4 on every transferred hit; the files of their syndromes for NVIDIA's module
#   only when step 03 wrote at least one such file (the author's yes of 2026-11-18,
#   reports/11_si_del_autor_2026-11-18.md: NVIDIA's code, unmodified, at the pinned commit, ONLY on the
#   transferred hits):
#   04   NVIDIA's repository at the pinned commit and the packages its code needs (vm/setup.sh, part nvidia)
#   05   NVIDIA's module on each file (src/reference_dump.py --shots-file: double precision, its 16-bit
#        arithmetic with and without torch.compile on the graphics card, its unmodified program twice)
#   06   the comparison with my copy for each file (src/confirm_hits.py): R4.2 at d'
#   06b  ONLY with the fallback of R4.3: the 4-fault hits at d = 9, after the transferred hits (section 6)
#   07   plan section 4: the fault sets of both sides and the grid universe (PyMatching side first; every
#        translation decoded in my copy at 0.006, 0.003 and the 61 grid values, R4.3 for those that are a hit at
#        one of them), then the curves with the sets certified at 0.006 and 0.003 (information)
#   08   plan section 4 with its precision of 2026-11-19: at each of the 61 grid values, highest first, every set
#        evaluated and certified with the matcher at that value; F_pipe, F_PM, p*, rule 5(b) from the values
#        decided; then PyMatching alone's logical error rate sampled with one million shots per p and basis
#        (information)
#   final  src/session3.py summarize: rules 5(a), 5(b), 5(c), session3_summary.json, SESSION3_SUMMARY.txt
#
# IT REFUSES TO START unless REGLAS_DE_PARADA.md records the author's acceptance of stop rule 1 (src/rules_gate.py,
# unchanged), PLAN_SESION_3.md is next to src/ and vm/, and the inputs of sessions 1 and 2 are the pinned files.
# The SHA-256 of REGLAS_DE_PARADA.md and PLAN_SESION_3.md are written to SESSION3_SUMMARY.txt.
#
# Time: SESSION_CAP_MIN (540 = 9 hours, never more) bounds every step, counted from IDEA_A_SESSION_T0.
# Step 02 may take up to 285 min (the 240 min of R4.3 that the plan allows, plus the rest of section 1) and
# always leaves RESERVE_AFTER_02_MIN for the later steps; each later step is cut to what is left (step 07
# keeps 60 min for step 08).  The Python steps stop themselves 5 minutes before their limit and write their
# checkpoints.  Round 3 of the review: steps 02, 03 and 07 end R4.3 gracefully at their own time limit (the
# certificates not reached are "not decided" or, in step 07, left out of the grid universe, counted and
# flagged) and still finish their work, so a time limit no longer costs the transfer's files for NVIDIA's
# module or the grid universe of rule 5(b).  Expected with gmpy2 (an estimate from operation counts, not a
# measurement): about 3.5 to 7 hours in all; where time runs short, what is cut first is R4.3 of the
# translations of section 4 (step 07), then the lowest grid values of step 08 (they are then "undecided",
# counted, and p* is "at least").
#
# The script NEVER shuts the machine down and NEVER deletes anything.  On a machine that keeps the output
# folder it can be run again after an interruption: a finished step is skipped only if the code and its
# arguments are unchanged; an unfinished Python step resumes from its checkpoint; the ledgers of rule 3 keep
# counting.  ON KAGGLE A NEW PUSH OF THE NOTEBOOK DOES NOT RESUME: it starts on an empty machine.
#
# Exit code: 0  = all steps ran; no hit of session 2 is a demonstrated case
#            20 = all steps ran; at least one demonstrated case; no condition of rule 5 holds
#            21 = at least one condition of rule 5 holds (read SESSION3_SUMMARY.txt)
#            14 = the steps ended, but section 2-3, NVIDIA's module or section 4 did not complete (some
#                 verdicts are "not decided"; read the summary)
#            10 = stopped: a refused start, a failed self-check, or section 1 did not finish
#            11 = stopped by rule 1 or 2: a real difference or a correction on the zero syndrome on NVIDIA's
#                 module, or a correction on the zero syndrome in my copy (REGLAS_DE_PARADA.md)
#            13 = stopped: a certificate module of rule 4 contradicted itself (a defect)
#
# Environment variables (all optional):
#   IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT   folders (default $HOME/ideaA_work; output $IDEA_A_WORK/session3)
#   FAST_WEIGHTS, ACCURATE_WEIGHTS   full paths of the two .safetensors files (default: found by their names)
#   REQUIRE_GPU (default 1 on Kaggle)   SESSION_CAP_MIN=540   IDEA_A_SESSION_T0   IDEA_A_PYTHON
#   IDEA_A_NVIDIA_DIR   RUNNER_TIMEOUT_MIN=20   FORCE=0
# =============================================================================
set -uo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_3.md"
S1_DIR="${AUDIT_DIR}/session1_inputs"
S2_DIR="${AUDIT_DIR}/session2_inputs"
# round 2 of the review (R2-D3): OPTIONAL folder with the rule-3 ledgers of the last earlier session-3 run
# (kaggle/PASOS_KAGGLE_S3.md, "Si hay que repetir la sesión 3"); absent in a first run
S3_PRIOR_DIR="${AUDIT_DIR}/session3_prior"
S3_PRIOR_ARGS=()
S3_PRIOR_SET=0                                # a plain flag: no expansion of a possibly empty array under set -u
if [ -d "${S3_PRIOR_DIR}" ]; then
  S3_PRIOR_ARGS=(--s3-prior-dir "${S3_PRIOR_DIR}")
  S3_PRIOR_SET=1
fi
# rule 5(b): at each grid value only the sets evaluated and certified there count (PLAN_SESION_3.md section 6,
# precision of 2026-11-19); steps 07 and 08, no option.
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
OUT="${IDEA_A_OUT:-${WORK}/session3}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
ACC_NAME="ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
ACC_SHA="a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
ACC_SIZE="3596688"
PS_LIST="0.006,0.003"                         # PLAN_SESION_3.md section 1
MARGIN_FAST="0.014380839148401492"            # session 1, rule 1b margin of the Fast model (d = 9)
MARGIN_ACC="0.014029439426623824"             # session 1, rule 1b margin of the Accurate model (d = 13)
PIN_MPMATH="1.3.0"
PIN_GMPY2="2.2.1"                             # src/s3_common.py GMPY2_PIN (MPFR for R4.3; section 6, 2026-11-19)

FORCE="${FORCE:-0}"
SUMMARY_RESERVE_MIN=15
MIN_GPU_CAPABILITY_MAJOR=7
MIN_GPU_CAPABILITY_MINOR=5
num_or() { case "$1" in ''|*[!0-9]*) echo "$2" ;; *) echo "$1" ;; esac; }
R43_BUDGET_MIN=240                            # PLAN_SESION_3.md section 1: 4 hours for R4.3
LIMIT_02_MAX=285
LIMIT_03_MAX=120                              # 2026-11-19: + 30 for the rigorous R4.3 at d' = 11, 13 (estimate)
LIMIT_03_MAX_FALLBACK=240                     # round 3 (R2-R2r2-M2): with the fallback of R4.3 (mpmath), whose
                                              # shared budget already bounds R4.3
LIMIT_04_MIN=15
LIMIT_05_MAX=60
LIMIT_06_MAX=25
LIMIT_07_MAX=180                              # the sets of section 4 (translations: decoded at the grid values,
                                              # rigorous R4.3 and R4.4); round 3: 150 -> 180, R4.3 ends gracefully
LIMIT_08_MAX=180                              # the 61 grid values (rule 5(b)), then the sampled rate (information)
RESERVE_FOR_08_MIN=60                         # kept for step 08 when step 07 starts
RESERVE_AFTER_03_MIN=170                      # kept for steps 04-08 when step 03 starts
RESERVE_FOR_07_08_MIN=120                     # kept for steps 07-08 by steps 04-06 and 06b
RESERVE_AFTER_02_MIN=200                      # kept for steps 03-08 when step 02 starts (unchanged: R4.3 keeps 240 min)
RUNNER_TIMEOUT_MIN="$(num_or "${RUNNER_TIMEOUT_MIN:-20}" 20)"
if [ "${RUNNER_TIMEOUT_MIN}" -lt 1 ]; then RUNNER_TIMEOUT_MIN=20; fi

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

mkdir -p "${OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session3.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
STEP_STAMP="none none"
CODE_HASH=""
GPU_TEXT="not examined"
RULES_SHA="not computed"
PLAN_SHA="not computed"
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
cap_to() {  # cap_to LIMIT RESERVE: LIMIT cut to what the session cap leaves after RESERVE minutes
  local lim="$1" res="$2" left
  left=$(( $(remaining_min) - SUMMARY_RESERVE_MIN - res ))
  if [ "${left}" -lt 3 ]; then left=3; fi          # run_step then cuts it to the session cap, or skips the step
  if [ "${left}" -lt "${lim}" ]; then echo "${left}"; else echo "${lim}"; fi
}

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]   (as in run_session2.sh)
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
  if [ "${budget}" -lt 3 ]; then
    LAST_RC=125
    say "SKIP  ${name}: the session cap of ${SESSION_CAP_MIN} min is reached ($(elapsed_min) min elapsed)"
    printf '%s\t%s\t%s\n' "${name}" "125" "0" >> "${OUT}/steps.tsv"
    return 0
  fi
  if [ "${limit}" -gt "${budget}" ]; then
    say "NOTE  ${name}: time limit cut from ${limit} to ${budget} min by the session cap"
    limit="${budget}"
  fi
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
write_summary() {
  local status="$1" reason="${2:-}"
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/session3.py" ]; then
    printf 'IDEA A -- SESSION 3 SUMMARY\nstatus       : %s\nreason       : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION3_SUMMARY.txt"
    cat "${OUT}/SESSION3_SUMMARY.txt"
    SUMMARY_RC=1
    return 0
  fi
  "${PY}" "${SRC}/session3.py" summarize --out "${OUT}" --s1-dir "${S1_DIR}" --s2-dir "${S2_DIR}" ${S3_PRIOR_ARGS[@]+"${S3_PRIOR_ARGS[@]}"} \
    --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" \
    --code-hash "${CODE_HASH}" --confirm-root "${OUT}" --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" \
    --gpu "${GPU_TEXT}" --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/SESSION3_SUMMARY.txt" ]; then
    printf 'IDEA A -- SESSION 3 SUMMARY\nstatus       : %s\nreason       : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION3_SUMMARY.txt"
  fi
  return 0
}

stop_session() {  # stop_session EXIT_CODE MESSAGE
  local code="$1"
  shift
  say "STOP: $*"
  echo "STOP: $*" >> "${OUT}/flags.txt"
  write_summary "STOPPED" "$*"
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

# -----------------------------------------------------------------------------
say "Idea A, session 3.  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- preflight ---------------------------------------------------------------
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
  stop_session 10 "PLAN_SESION_3.md is not next to src/ and vm/ (${PLAN_FILE}): the session cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
say "plan of the session: ${PLAN_FILE}; SHA-256 ${PLAN_SHA}"
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

# mpmath: the self-checks of rule 4 need it (on the Kaggle image; setup part 'base' does not install it)
if ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
  CONSTRAINTS="${WORK}/logs/constraints_hosted.txt"
  if [ -f "${CONSTRAINTS}" ]; then
    run_step 00_mpmath 10 "${PY}" -m pip install --constraint "${CONSTRAINTS}" "mpmath==${PIN_MPMATH}"
  else
    run_step 00_mpmath 10 "${PY}" -m pip install "mpmath==${PIN_MPMATH}"
  fi
  if ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
    stop_session 10 "mpmath is not importable and could not be installed (${LOGS}/00_mpmath.log): the self-checks of rule 4 cannot run"
  fi
  flag "mpmath was not on the machine; it was installed (mpmath==${PIN_MPMATH})"
fi

# gmpy2 (MPFR): the rigorous library of R4.3 (PLAN_SESION_3.md section 6, 2026-11-19), pinned, installed with pip
# like stim and pymatching, BEFORE the self-checks so that they check it.  If it cannot be installed the session
# goes on: R4.3 then uses the fallback (mpmath interval arithmetic) within one budget for the whole session.
GMPY2_NOW="$("${PY}" -c 'import gmpy2; print(getattr(gmpy2, "__version__", None) or gmpy2.version())' 2>/dev/null | tail -n 1)"
if [ "${GMPY2_NOW}" != "${PIN_GMPY2}" ]; then
  CONSTRAINTS="${WORK}/logs/constraints_hosted.txt"
  if [ -f "${CONSTRAINTS}" ]; then
    run_step 00_gmpy2 10 "${PY}" -m pip install --constraint "${CONSTRAINTS}" "gmpy2==${PIN_GMPY2}"
  else
    run_step 00_gmpy2 10 "${PY}" -m pip install "gmpy2==${PIN_GMPY2}"
  fi
  GMPY2_NOW="$("${PY}" -c 'import gmpy2; print(getattr(gmpy2, "__version__", None) or gmpy2.version())' 2>/dev/null | tail -n 1)"
fi
case "${GMPY2_NOW}" in
  "${PIN_GMPY2}") say "gmpy2 ${GMPY2_NOW} (the pinned version): R4.3 uses MPFR" ;;
  "") flag "gmpy2 could not be installed (${LOGS}/00_gmpy2.log): R4.3 uses the fallback, mpmath interval arithmetic, within one budget for the whole session (PLAN_SESION_3.md section 6)" ;;
  *) flag "gmpy2 ${GMPY2_NOW} is installed, not the pinned ${PIN_GMPY2} (pip could not change it): R4.3 uses it (MPFR rounds correctly in any version); the summary records the version" ;;
esac

# The inputs of sessions 1 and 2 (pinned SHA-256, cross-checks, rule 1 PASS for both models)
"${PY}" "${SRC}/session3.py" check-inputs --out "${OUT}" --s1-dir "${S1_DIR}" --s2-dir "${S2_DIR}" ${S3_PRIOR_ARGS[@]+"${S3_PRIOR_ARGS[@]}"} > "${LOGS}/00_inputs.log" 2>&1
INPUTS_RC=$?
sed 's/^/        | /' "${LOGS}/00_inputs.log"
if [ "${INPUTS_RC}" != "0" ]; then
  stop_session 10 "the inputs of sessions 1 and 2 (or the optional session3_prior/) are missing, are not the pinned files, or disagree (session3.py check-inputs exit code ${INPUTS_RC}; ${LOGS}/00_inputs.log); kaggle/PASOS_KAGGLE_S3.md, paso 1"
fi
if [ "${S3_PRIOR_SET}" = "1" ]; then
  flag "session3_prior/ is present: the rule-3 ledgers of an earlier session-3 run are added to the prior (see ${LOGS}/00_inputs.log and the summary)"
fi

# The graphics card (R4.2 at d' needs NVIDIA's deployed 16-bit arithmetic; a T4 is 7.5)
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
    stop_session 10 "the graphics card is older than a T4: ${GPU_TEXT}; the rules ask for compute capability 7.5 or higher"
  fi
fi
if [ "${HAS_GPU}" != "1" ] && [ "${REQUIRE_GPU}" = "1" ]; then
  stop_session 10 "no graphics card is visible to PyTorch: R4.2 at d' (NVIDIA's deployed 16-bit arithmetic) could not be done in this session. Set REQUIRE_GPU=0 to run anyway"
fi
if [ "${HAS_GPU}" != "1" ]; then
  flag "no graphics card: R4.2 at d' cannot be done in this session (it will be 'not decided')"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}"
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
ACC="${ACCURATE_WEIGHTS:-$(find_weight "${ACC_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ] || [ -z "${ACC}" ] || [ ! -f "${ACC}" ]; then
  stop_session 10 "a weight file was not found (looked for ${FAST_NAME} and ${ACC_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS / ACCURATE_WEIGHTS)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 5000000 ]; then
  stop_session 10 "less than 5 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
fi
S3ARGS=(--out "${OUT}" --s1-dir "${S1_DIR}" --s2-dir "${S2_DIR}" --fast "${FAST}" --accurate "${ACC}" ${S3_PRIOR_ARGS[@]+"${S3_PRIOR_ARGS[@]}"})

# ---- 00: the weight files -------------------------------------------------------
run_step 00_weights_fast 5 "${PY}" "${SRC}/st_reader.py" "${FAST}" --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
mark_done 00_weights_fast
run_step 00_model_fast 5 "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
mark_done 00_model_fast
run_step 00_weights_accurate 5 "${PY}" "${SRC}/st_reader.py" "${ACC}" --expect-sha256 "${ACC_SHA}" --expect-size "${ACC_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file cannot be parsed or is not the published file (${LOGS}/00_weights_accurate.log)"
mark_done 00_weights_accurate
run_step 00_model_accurate 5 "${PY}" "${SRC}/model.py" --inspect "${ACC}" --expect-sha256 "${ACC_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file does not have the expected architecture (${LOGS}/00_model_accurate.log)"
mark_done 00_model_accurate

# ---- 01: self-checks ----------------------------------------------------------------
run_step 01_selfcheck 45 "${PY}" "${SRC}/tests/run_all.py" --session3
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks failed (${LOGS}/01_selfcheck.log): nothing of the plan is run"
mark_done 01_selfcheck

# ---- 02: section 1 ----------------------------------------------------------------
LIMIT_02="$(cap_to "${LIMIT_02_MAX}" "${RESERVE_AFTER_02_MIN}")"
if [ "${LIMIT_02}" -lt 40 ]; then
  stop_session 10 "not enough time left for section 1 (${LIMIT_02} min after the reserves)"
fi
R43_NOW="${R43_BUDGET_MIN}"
if [ $(( LIMIT_02 - 30 )) -lt "${R43_NOW}" ]; then
  R43_NOW=$(( LIMIT_02 - 30 ))
  flag "the R4.3 budget was cut from ${R43_BUDGET_MIN} to ${R43_NOW} min by the session cap (the summary says so; with the mpmath fallback only step 02's share is shorter, the session-wide budget stays ${R43_BUDGET_MIN} min)"
fi
run_step 02_section1 "${LIMIT_02}" "${PY}" "${SRC}/session3.py" section1 "${S3ARGS[@]}" \
  --r43-budget-min "${R43_NOW}" --time-limit-min $(( LIMIT_02 - 5 ))
case "${LAST_RC}" in
  0) mark_done 02_section1
     R43_CUT="$(json_get "${OUT}/section1_results.json" r43_cut_by_step_limit)"
     case "${R43_CUT}" in
       ''|None|unreadable) ;;
       *) flag "R4.3 was ended by the time limit of step 02 before its budget (round 2, R2-D2): ${R43_CUT}; the hits not reached are 'not decided'" ;;
     esac ;;
  4) stop_session 11 "STOP RULE 2: my copy proposes a correction on the zero syndrome (Fast, d = 9); see ${OUT}/section1_results.json" ;;
  5) stop_session 13 "a certificate module of rule 4 contradicted itself in section 1 (${OUT}/DEFECT_section1.json, ${LOGS}/02_section1.log)" ;;
  6) stop_session 10 "section 1 did not finish within its time; on this machine, running the script again resumes it (${LOGS}/02_section1.log)" ;;
  *) stop_session 10 "section 1 ended with exit code ${LAST_RC} (2 = refused, 1 = error, 124 = time limit); see ${LOGS}/02_section1.log" ;;
esac

# ---- 03: sections 2 and 3 ---------------------------------------------------------
TRANSFER_OK=0
LIMIT_03_MAX_NOW="${LIMIT_03_MAX}"
R43_FALLBACK_S1="$(json_get "${OUT}/section1_results.json" r43_fallback)"
if [ "${R43_FALLBACK_S1}" = "True" ]; then
  # round 3 (R2-R2r2-M2): with the fallback the shared budget of R4.3 bounds the certificates; the step may use more
  LIMIT_03_MAX_NOW="${LIMIT_03_MAX_FALLBACK}"
fi
LIMIT_03="$(cap_to "${LIMIT_03_MAX_NOW}" "${RESERVE_AFTER_03_MIN}")"
if [ "${LIMIT_03}" -lt 10 ]; then LIMIT_03=10; fi
run_step 03_transfer "${LIMIT_03}" "${PY}" "${SRC}/session3.py" transfer "${S3ARGS[@]}" --time-limit-min $(( LIMIT_03 - 5 ))
case "${LAST_RC}" in
  0) mark_done 03_transfer; TRANSFER_OK=1
     T_CUT="$(json_get "${OUT}/transfer_results.json" r43_cut_by_step_limit)"
     case "${T_CUT}" in
       ''|None|unreadable) ;;
       *) flag "R4.3 at d' was ended by the time limit of step 03 (round 3): ${T_CUT}; the images not reached are 'not decided'; NVIDIA's module still runs on every transferred hit" ;;
     esac ;;
  4) stop_session 11 "STOP RULE 2: my copy proposes a correction on the zero syndrome at d' (see ${OUT}/transfer_results.json)" ;;
  5) stop_session 13 "a certificate module of rule 4 contradicted itself in sections 2-3 (${OUT}/DEFECT_transfer.json)" ;;
  *) INCOMPLETE=1
     flag "sections 2-3 did not complete (exit code ${LAST_RC}; ${LOGS}/03_transfer.log): their verdicts are 'not decided'" ;;
esac

# ---- 04-06: NVIDIA's module, only on the transferred hits -------------------------------
CONFIRM_STOP=0
NV_TAGS=""
if [ "${TRANSFER_OK}" = "1" ]; then
  for tag in nvidia_fast_d11 nvidia_fast_d13 nvidia_accurate_d13; do
    if [ -f "${OUT}/${tag}.npz" ] && [ -f "${OUT}/${tag}.json" ]; then NV_TAGS="${NV_TAGS} ${tag}"; fi
  done
fi
if [ -n "${NV_TAGS}" ]; then
  if [ "${HAS_GPU}" != "1" ]; then
    INCOMPLETE=1
    flag "transferred hits exist, but there is no graphics card: R4.2 at d' is 'not decided'"
  else
    run_step 04_setup_nvidia "$(cap_to "${LIMIT_04_MIN}" "${RESERVE_FOR_07_08_MIN}")" env IDEA_A_SETUP_PART=nvidia IDEA_A_SETUP_MODE="${IDEA_A_SETUP_MODE:-auto}" \
      IDEA_A_WORK="${WORK}" IDEA_A_PYTHON="${PY}" bash "${AUDIT_DIR}/vm/setup.sh"
    if [ -f "${WORK}/setup_env.sh" ]; then
      # shellcheck disable=SC1091
      . "${WORK}/setup_env.sh"
      NVIDIA_DIR="${IDEA_A_NVIDIA_DIR:-${NVIDIA_DIR}}"
    fi
    HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD 2>/dev/null || echo none)"
    if [ "${LAST_RC}" != "0" ] || [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ]; then
      INCOMPLETE=1
      flag "NVIDIA's code could not be prepared (set-up exit code ${LAST_RC}; clone at ${HEAD_NOW}); R4.2 at d' is 'not decided'"
    else
      mark_done 04_setup_nvidia
      NVIDIA_CLONED="yes, at the pinned commit ${NVIDIA_COMMIT}, because there are transferred hits"
      flag "NVIDIA's repository was cloned at the pinned commit because there are transferred hits (${NV_TAGS# })"
      for tag in ${NV_TAGS}; do
        case "${tag}" in
          nvidia_fast_d11) KEY=fast; W="${FAST}"; WSHA="${FAST_SHA}"; D=11; M="${MARGIN_FAST}" ;;
          nvidia_fast_d13) KEY=fast; W="${FAST}"; WSHA="${FAST_SHA}"; D=13; M="${MARGIN_FAST}" ;;
          *) KEY=accurate; W="${ACC}"; WSHA="${ACC_SHA}"; D=13; M="${MARGIN_ACC}" ;;
        esac
        N_ROWS="$(json_get "${OUT}/${tag}.json" n_rows)"
        BASES_NV="$(json_get "${OUT}/${tag}.json" bases)"
        case "${N_ROWS}" in ''|*[!0-9]*) N_ROWS="" ;; esac
        if [ -z "${N_ROWS}" ] || [ -z "${BASES_NV}" ] || [ "${BASES_NV}" = "unreadable" ]; then
          INCOMPLETE=1
          flag "${tag}: the file does not give its rows and bases; NVIDIA's module is not run on it"
          continue
        fi
        run_step "05_dump_${tag}" "$(cap_to "${LIMIT_05_MAX}" "${RESERVE_FOR_07_08_MIN}")" "${PY}" "${SRC}/reference_dump.py" \
          --repo "${NVIDIA_DIR}" --weights "${KEY}=${W}" --out "${OUT}/ref_${tag}" \
          --distances "${D}" --bases "${BASES_NV}" --ps "${PS_LIST}" --shots "${N_ROWS}" --calib-shots 0 \
          --logit-shots "${N_ROWS}" --shots-file "${OUT}/${tag}.npz" --device auto \
          --variants fp64,asshipped,asshipped_nocompile --runner auto \
          --runner-timeout-min "${RUNNER_TIMEOUT_MIN}" --resume
        DUMP_RC="${LAST_RC}"
        if [ "${DUMP_RC}" = "0" ]; then
          mark_done "05_dump_${tag}"
        else
          INCOMPLETE=1
          flag "NVIDIA's module on ${tag} ended with exit code ${DUMP_RC} (2 = something is missing, see ${OUT}/ref_${tag}/MANIFEST.json; 124 = time limit)"
        fi
        if [ -f "${OUT}/ref_${tag}/MANIFEST.json" ]; then
          run_step "06_confirm_${tag}" "$(cap_to "${LIMIT_06_MAX}" "${RESERVE_FOR_07_08_MIN}")" "${PY}" "${SRC}/confirm_hits.py" \
            --dump "${OUT}/ref_${tag}" --hits-npz "${OUT}/${tag}.npz" --hits-json "${OUT}/${tag}.json" \
            --weights "${W}" --expect-sha256 "${WSHA}" --out "${OUT}/confirm_${tag}" --margin "${M}" --ps "${PS_LIST}"
          case "${LAST_RC}" in
            30|0) mark_done "06_confirm_${tag}" ;;
            7) mark_done "06_confirm_${tag}"; INCOMPLETE=1
               flag "the comparison on ${tag} is incomplete (a run of NVIDIA's missing or not as shipped)" ;;
            1) CONFIRM_STOP=1
               flag "the comparison on ${tag} found A REAL DIFFERENCE, A CORRECTION ON THE ZERO SYNDROME OR AN INCONSISTENCY OF NVIDIA'S ARRAYS (rules 1 and 2): see ${OUT}/confirm_${tag}/confirm_table.txt" ;;
            *) INCOMPLETE=1
               flag "the comparison on ${tag} ended with exit code ${LAST_RC} (9 = a program error, not a difference of NVIDIA's module)" ;;
          esac
        else
          INCOMPLETE=1
          flag "NVIDIA's module left no dump for ${tag}"
        fi
        if [ "${CONFIRM_STOP}" = "1" ]; then break; fi
      done
    fi
  fi
else
  say "no file of transferred hits: NVIDIA's code is not cloned and not run in this session"
fi
if [ "${CONFIRM_STOP}" = "1" ]; then
  stop_session 11 "REGLAS_DE_PARADA.md: a real difference on NVIDIA's module (rule 1) or a correction on the zero syndrome (rule 2) stops everything; section 4 is not run; the author decides with the HARD lines in front of him"
fi

# ---- 06b: ONLY with the fallback of R4.3, the 4-fault hits at d = 9 (PLAN_SESION_3.md section 6) ----------
DEFERRED="$(json_get "${OUT}/section1_results.json" r43_deferred_by_fallback_order)"
case "${DEFERRED}" in ''|*[!0-9]*) DEFERRED=0 ;; esac
if [ "${DEFERRED}" -gt 0 ]; then
  flag "R4.3 uses the fallback (mpmath interval arithmetic): the ${DEFERRED} 4-fault hits at d = 9 come after the transferred hits, within the budget shared by the session (section 6); no 4-fault case could be transferred"
  LIMIT_06B="$(cap_to "${LIMIT_02_MAX}" "${RESERVE_FOR_07_08_MIN}")"
  if [ "${LIMIT_06B}" -lt 15 ]; then
    INCOMPLETE=1
    flag "not enough time left for the 4-fault hits at d = 9 with the fallback (${LIMIT_06B} min): they stay 'not decided'"
  else
    run_step 06b_section1_rest "${LIMIT_06B}" "${PY}" "${SRC}/session3.py" section1 "${S3ARGS[@]}" --r43-rest \
      --r43-budget-min "${R43_NOW}" --time-limit-min $(( LIMIT_06B - 5 ))
    case "${LAST_RC}" in
      0) mark_done 06b_section1_rest
         R43_CUT_B="$(json_get "${OUT}/section1_results.json" r43_cut_by_step_limit)"
         case "${R43_CUT_B}" in
           ''|None|unreadable) ;;
           *) flag "R4.3 of the 4-fault hits (fallback) was ended by the time limit of step 06b (round 3, R2-R2r2-m6): ${R43_CUT_B}; the hits not reached are 'not decided'" ;;
         esac ;;
      4) stop_session 11 "STOP RULE 2: my copy proposes a correction on the zero syndrome (Fast, d = 9); see ${OUT}/section1_results.json" ;;
      5) stop_session 13 "a certificate module of rule 4 contradicted itself in section 1 (${OUT}/DEFECT_section1.json)" ;;
      *) INCOMPLETE=1
         flag "the 4-fault hits at d = 9 with the fallback did not complete (exit code ${LAST_RC}; ${LOGS}/06b_section1_rest.log): those not reached stay 'not decided'; section1_results.json keeps the earlier complete version" ;;
    esac
  fi
fi

# ---- 07: section 4, the fault sets ------------------------------------------------------------
STEP07_OK=0
LIMIT_07="$(cap_to "${LIMIT_07_MAX}" "${RESERVE_FOR_08_MIN}")"
if [ "${LIMIT_07}" -lt 10 ]; then
  INCOMPLETE=1
  flag "not enough time left for section 4 (${LIMIT_07} min): rule 5(b) is 'not decided'"
else
  run_step 07_section4 "${LIMIT_07}" "${PY}" "${SRC}/session3.py" section4 "${S3ARGS[@]}" \
    --time-limit-min $(( LIMIT_07 - 5 ))
  S4_COMPLETE="$(json_get "${OUT}/section4_results.json" complete)"
  case "${LAST_RC}" in
    0) mark_done 07_section4; STEP07_OK=1 ;;
    5) stop_session 13 "a certificate module of rule 4 contradicted itself in section 4 (${OUT}/DEFECT_section4.json)" ;;
    6|124) if [ "${S4_COMPLETE}" = "True" ]; then
         # round 3: stopped after the grid universe was written (written atomically); only the information curves
         # are missing
         STEP07_OK=1
         flag "step 07 was stopped (exit code ${LAST_RC}) after its grid universe was written: step 08 runs; only the information curves of step 07 are missing"
       else
         INCOMPLETE=1
         flag "section 4 did not complete (exit code ${LAST_RC}; ${LOGS}/07_section4.log): rule 5(b) is 'not decided'"
       fi ;;
    *) INCOMPLETE=1
       flag "section 4 did not complete (exit code ${LAST_RC}; ${LOGS}/07_section4.log): rule 5(b) is 'not decided'" ;;
  esac
  if [ "${STEP07_OK}" = "1" ]; then
    S4_CUT="$(json_get "${OUT}/section4_results.json" r43_cut_by_step_limit)"
    case "${S4_CUT}" in
      ''|None|unreadable) ;;
      *) flag "R4.3 of the translations of section 4 was ended by the time limit of step 07 (round 3): ${S4_CUT}; $(json_get "${OUT}/section4_results.json" translations_cut_by_step_limit) translations not reached are left out of the grid universe (counted; F_pipe can only be undercounted)" ;;
    esac
    S4_GCUT="$(json_get "${OUT}/section4_results.json" grid_check_cut_by_step_limit)"
    case "${S4_GCUT}" in
      ''|None|unreadable) ;;
      *) flag "the check of the translations at the grid values was cut by the time limit of step 07 (round 3): ${S4_GCUT}" ;;
    esac
  fi
fi

# ---- 08: section 4, every set evaluated and certified at each grid value; rule 5(b) ---------------------
if [ "${STEP07_OK}" = "1" ]; then
  LIMIT_08="$(cap_to "${LIMIT_08_MAX}" 0)"
  if [ "${LIMIT_08}" -lt 10 ]; then
    INCOMPLETE=1
    flag "not enough time left for the grid step of section 4 (${LIMIT_08} min): rule 5(b) is 'not decided'"
  else
    run_step 08_section4_grid "${LIMIT_08}" "${PY}" "${SRC}/session3.py" section4-grid "${S3ARGS[@]}" \
      --time-limit-min $(( LIMIT_08 - 5 ))
    case "${LAST_RC}" in
      0) mark_done 08_section4_grid ;;
      *) INCOMPLETE=1
         flag "the grid step of section 4 did not complete (exit code ${LAST_RC}; ${LOGS}/08_section4_grid.log): the grid values not reached are 'undecided' and counted; rule 5(b) and p* come from the values decided (p* 'at least')" ;;
    esac
    # round 3 (R2-R2r2-M3, R2-R2r2-m7): grid values with an error, among them certificates that contradict the decoding
    G_ERR="$(json_get "${OUT}/section4_results.json" grid_values n_errors)"
    case "${G_ERR}" in ''|*[!0-9]*) G_ERR=0 ;; esac
    if [ "${G_ERR}" -gt 0 ]; then
      flag "the grid step of section 4: ${G_ERR} (grid value, basis) evaluations ended with an error, so those grid values are 'undecided' (by kind: $(json_get "${OUT}/section4_results.json" grid_values errors_by_kind)); the summary lists each one"
    fi
    G_DIS="$(json_get "${OUT}/section4_results.json" grid_values certified_but_pymatching_decoding_disagrees)"
    case "${G_DIS}" in ''|*[!0-9]*) G_DIS=0 ;; esac
    if [ "${G_DIS}" -gt 0 ]; then
      flag "THE GRID STEP FOUND ${G_DIS} SETS WHOSE CERTIFICATE (R4.4 OR ITS ANALOGUE) CONTRADICTS PYMATCHING'S DECODING AT THE SAME p: a defect of a certificate; those grid values are 'undecided'"
    fi
  fi
fi

# ---- final summary ----------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran); NVIDIA cloned: ${NVIDIA_CLONED}"
if [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; SOME DID NOT COMPLETE (read the flags)" "verdicts that depend on an incomplete step are 'not decided'"
else
  write_summary "THE STEPS ENDED" "all steps of PLAN_SESION_3.md ran"
fi
say "Nothing was shut down or deleted. The author decides what happens next (decision date 2026-11-29)."
case "${SUMMARY_RC}" in
  11) exit 11 ;;
  21) exit 21 ;;
esac
if [ "${INCOMPLETE}" = "1" ]; then exit 14; fi
case "${SUMMARY_RC}" in
  20) exit 20 ;;
  0) exit 0 ;;
  *) exit 14 ;;
esac
