#!/usr/bin/env bash
# =============================================================================
# run_session4.sh -- the ordered steps of the FOURTH session of "Idea A" (PLAN_SESION_4.md, written 2026-11-20 and
#                    corrected the same day, before anything of it ran).  CLOUD MACHINE ONLY (the private Kaggle
#                    notebook).  Run vm/setup.sh first with IDEA_A_SETUP_PART=base (our own packages only; NVIDIA's
#                    repository is NOT cloned).
#
#   bash vm/run_session4.sh
#
# What it does, in the plan's order (src/session4.py, one command per step):
#   00   the set-up checks: the author's acceptance of stop rule 1 (src/rules_gate.py, unchanged), PLAN_SESION_4.md
#        and its SHA-256 (pinned in src/session4.py), the declaration of earlier runs of session 4
#        (SESSION4_EARLIER_RUNS.txt), mpmath, gmpy2==2.2.1 (MPFR, the rigorous library of R4.3; if it cannot be
#        installed R4.3 uses mpmath interval arithmetic, slower, within its 180 minutes), the inputs of plan section 0
#        (session3_inputs/, session1_inputs/, session2_inputs/, SHA-256 pinned; the prior of rule 3), the graphics
#        card, the Accurate weight file (parse, SHA-256, architecture)
#   01   self-checks: every self-check of sessions 1-4 (src/tests/run_all.py --session3 --session4), then the
#        port check of plan section 2 (the 32-bit port against my copy on 1,000 inputs per basis); a failure stops
#        the session here (a disagreement of the port: exit 15)
#   02   plan sections 1 and 2: the Accurate model's own search at d = 13, T = 13 (stop rule 2 first; families S, T,
#        D, A, B; the screen on the graphics card; the re-evaluations in double precision; the ledger of rule 3)
#   only when the search found hits:
#   03   R4.2: NVIDIA's repository at the pinned commit and the packages its code needs (vm/setup.sh, part nvidia),
#        NVIDIA's module on the hits only (src/reference_dump.py --shots-file --no-zero-row: double precision, its
#        16-bit arithmetic with and without torch.compile, its unmodified program twice) and the comparison with my
#        copy (src/confirm_hits.py --no-zero-row).  The author's yes of 2026-11-20
#        (reports/15_si_del_autor_2026-11-20.md) covers exactly this: NVIDIA's code, unmodified, at the pinned
#        commit, in the private notebook, ONLY on the hits.  Without hits NVIDIA's code is not downloaded or run.
#   04   R4.3: the rigorous certificate, fewest faults first, then evaluation order, 180 minutes
#   05   R4.4: exact matching with PyMatching's discretisation bound at each p, up to 24 events when the memory
#        allows (else 20), 20 minutes, in R4.3's order
#   06   src/session4.py summarize: the verdicts per (hit, p), rule 5(a), rule 3, session4_summary.json and
#        SESSION4_SUMMARY.txt
#
# IT REFUSES TO START unless REGLAS_DE_PARADA.md records the author's acceptance of stop rule 1, PLAN_SESION_4.md
# is the pinned file, the declaration of earlier runs is present and well formed, and the inputs of plan section 0
# are the pinned files.
#
# Time (PLAN_SESION_4.md section 5): set-up and the checks of the inputs 15 min; step 01 30; the search 240;
# NVIDIA's set-up and R4.2 (only with hits) 45; R4.3 180; R4.4 20; the summary 10: 540 in all.  Time a step does not
# use is NOT moved to another step.  SESSION_CAP_MIN (540, never more) bounds everything, counted from
# IDEA_A_SESSION_T0.  The Python steps stop themselves before their limit (the search 12 min before it, to run its
# checks and write its files; R4.3 5 min; R4.4 2 min) and write their checkpoints; a cut is counted and flagged.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  On a machine that keeps the output folder it
# can be run again after an interruption: a finished step is skipped only if the code and its arguments are
# unchanged; an unfinished Python step resumes from its checkpoint; the ledger of rule 3 keeps counting.  ON KAGGLE A
# NEW PUSH OF THE NOTEBOOK DOES NOT RESUME: it starts on an empty machine, and the ledger (and checkpoint) of the
# earlier run must travel in session4_prior/ with the declaration updated (kaggle/PASOS_KAGGLE_S4.md).
#
# Exit code: 0  = all steps ran; the search ended (exhausted or at the cap of rule 3) and found no hit
#            20 = all steps ran; hits, none of them a demonstrated case
#            21 = RULE 5(a) HOLDS: at least one demonstrated case in the Accurate model (read SESSION4_SUMMARY.txt)
#            14 = the steps ended, but something did not complete (the search cut by its time limit, or R4.2, R4.3,
#                 R4.4 incomplete): read the flags; some verdicts are "not decided"
#            10 = stopped: a refused start, a failed self-check, the port check or the search could not run
#            11 = stopped by rule 1 or 2: a correction on the zero syndrome (my copy or the port), or a real
#                 difference on NVIDIA's module (REGLAS_DE_PARADA.md: everything stops)
#            13 = stopped: a defect (a check of the search, a certificate module, the two paths)
#            15 = stopped: THE 32-BIT SCREEN DISAGREES WITH MY COPY (step 01's port check or the search)
#
# Environment variables (all optional):
#   IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT   folders (default $HOME/ideaA_work; output $IDEA_A_WORK/session4)
#   ACCURATE_WEIGHTS   full path of the Accurate .safetensors file (default: found by its name)
#   REQUIRE_GPU (default 1 on Kaggle)   SESSION_CAP_MIN=540   IDEA_A_SESSION_T0   IDEA_A_PYTHON   IDEA_A_NVIDIA_DIR
#   FORCE=0
# =============================================================================
set -uo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_4.md"
S1_DIR="${AUDIT_DIR}/session1_inputs"
S2_DIR="${AUDIT_DIR}/session2_inputs"
S3_DIR="${AUDIT_DIR}/session3_inputs"
# PLAN_SESION_4.md section 1, "Earlier runs of session 4": the run script declares whether an earlier run exists
# (SESSION4_EARLIER_RUNS.txt, required); the ledger (and the checkpoint) of the last earlier run travel in the
# OPTIONAL folder session4_prior/ (absent in a first run)
DECL_FILE="${AUDIT_DIR}/SESSION4_EARLIER_RUNS.txt"
S4_PRIOR_DIR="${AUDIT_DIR}/session4_prior"
PRIOR_ARGS=()
PRIOR_SET=0
if [ -d "${S4_PRIOR_DIR}" ]; then
  PRIOR_ARGS=(--s4-prior-dir "${S4_PRIOR_DIR}")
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
OUT="${IDEA_A_OUT:-${WORK}/session4}"
SEARCH_OUT="${OUT}/search"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"
TAG="s4_accurate_d13"                          # src/search4.py DEFAULT_TAG

ACC_NAME="ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
ACC_SHA="a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
ACC_SIZE="3596688"
PS_LIST="0.006,0.003"                         # PLAN_SESION_4.md section 1
MARGIN_ACC="0.014029439426623824"             # session 1, rule 1b margin of the Accurate model (d = 13)
PIN_MPMATH="1.3.0"
PIN_GMPY2="2.2.1"                             # src/s3_common.py GMPY2_PIN (MPFR for R4.3)
# PLAN_SESION_4.md section 2: deterministic cuBLAS for the 32-bit screen (src/screen_torch.py checks the value).
# It is for the screen only (steps 01 and 02): NVIDIA's code in step 03 runs with the machine's own setting, as in
# sessions 1-3 where rule 1b's margin was measured (review round 2, R2-R2-r1-m2).  The machine's own value is the
# one the notebook passes (IDEA_A_CUBLAS_BEFORE, read before it set the variable), else the one found here.
if [ -n "${IDEA_A_CUBLAS_BEFORE+x}" ]; then
  CUBLAS_BEFORE="${IDEA_A_CUBLAS_BEFORE}"
elif [ -n "${CUBLAS_WORKSPACE_CONFIG+x}" ]; then
  CUBLAS_BEFORE="${CUBLAS_WORKSPACE_CONFIG}"
else
  CUBLAS_BEFORE="__unset__"
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
restore_cublas() {   # after the search: the machine's own cuBLAS setting for every later step (NVIDIA's code included)
  if [ "${CUBLAS_BEFORE}" = "__unset__" ]; then
    unset CUBLAS_WORKSPACE_CONFIG
  else
    export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_BEFORE}"
  fi
}

FORCE="${FORCE:-0}"
# PLAN_SESION_4.md section 5: the step limits in minutes (540 in all; src/session4.py STEP_LIMITS_MIN, checked by the
# self-checks); time a step does not use is not moved to another step
SETUP_WINDOW_MIN=15
LIMIT_01=30
LIMIT_SEARCH=240
LIMIT_NVIDIA=45
LIMIT_R43=180
LIMIT_R44=20
LIMIT_SUMMARY=10
# inside the steps (implementation choices, not in the plan)
LIMIT_01_SELFCHECK_MAX=20                     # the self-checks; the port check has the rest of step 01's 30 minutes
PORT_CHECK_MIN_MIN=8
SEARCH_RESERVE_MIN=12                         # the search ends its families this much before its limit
R43_RESERVE_MIN=5
R43_RESTART_MIN_MIN=4                         # R4.3 is started again after its memory guard only with this much left
R43_PY_RESERVE_MIN=3                          # s4_rule4.R43_STEP_RESERVE_MIN: no certificate starts with less left
R44_RESERVE_MIN=2
NV_SETUP_MAX=10
NV_CONFIRM_RESERVE_MIN=12                     # kept for confirm_hits.py inside NVIDIA's 45 minutes, at least; more with
                                              # many hits (review round 2, R2-R2-r1-M2): see step 03
NV_SETUP_MIN=3                                # step 03's sub-steps are SKIPPED (R4.2 'not decided') when less than their
NV_DUMP_MIN=5                                 # minimum is left of the 45 minutes, never clamped upward, and each limit
NV_CONFIRM_MIN=3                              # keeps the 2 minutes of timeout's --kill-after inside the window (round 2,
NV_KILL_MARGIN_MIN=2                          # R2-R2-r1-m6)
NV_BOOKKEEPING_MIN=1                          # 03e: NVIDIA's passes counted from its own records (R2-R2-r1-m1)
NV_SETUP_AND_DUMP_MIN=15                      # the confirm reserve never leaves the set-up and the dump less than this
CONFIRM_CS_PER_HIT=25                         # confirm_hits.py: my copy 0.204 s per distinct hit at d = 13 (plan
CONFIRM_CS_PER_HIT_EMULATION=55               # section 0) + overhead = 0.25 s; 0.55 s with the 16-bit emulation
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

mkdir -p "${OUT}" "${SEARCH_OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session4.log") 2>&1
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
until_min() { echo $(( ( $1 - $(date +%s) ) / 60 )); }     # whole minutes until an epoch second (may be negative)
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
at_least() {  # at_least VALUE MINIMUM
  if [ "$1" -lt "$2" ]; then echo "$2"; else echo "$1"; fi
}
at_most() {   # at_most VALUE MAXIMUM
  if [ "$1" -gt "$2" ]; then echo "$2"; else echo "$1"; fi
}
cap_now() {   # cap_now LIMIT: the limit, cut to what the session cap leaves after the summary's reserve (>= 1)
  at_most "$1" "$(at_least $(( $(remaining_min) - SUMMARY_RESERVE_MIN )) 1)"
}

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]   (as in run_session3.sh; the limit is cut to the session cap minus
# the summary's reserve)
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
write_summary() {   # write_summary STATUS REASON [STOP_CODE]: with a stop code, rule 3 and rule 5(a) are not decided
  local status="$1" reason="${2:-}" stop_code="${3:-}"
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/session4.py" ]; then
    printf 'IDEA A -- SESSION 4 SUMMARY\nstatus       : %s\nreason       : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION4_SUMMARY.txt"
    cat "${OUT}/SESSION4_SUMMARY.txt"
    SUMMARY_RC=1
    return 0
  fi
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/session4.py" summarize --out "${OUT}" \
    --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" \
    --code-hash "${CODE_HASH}" --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" --gpu "${GPU_TEXT}" \
    --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" --declared "${EARLIER_RUNS}" --stop-code "${stop_code}" \
    > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/SESSION4_SUMMARY.txt" ]; then
    printf 'IDEA A -- SESSION 4 SUMMARY\nstatus       : %s\nreason       : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION4_SUMMARY.txt"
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

setup_limit() {  # setup_limit OWN: a step of the set-up gets at most what is left of the 15-minute window (>= 1)
  at_least "$(at_most "$1" "$(until_min "${SETUP_END}")")" 1
}

# -----------------------------------------------------------------------------
say "Idea A, session 4.  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- 00: set-up and the checks of the inputs (15 minutes, counted from the start of the session) ----------------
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
  stop_session 10 "PLAN_SESION_4.md is not next to src/ and vm/ (${PLAN_FILE}): the session cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
say "plan of the session: ${PLAN_FILE}; SHA-256 ${PLAN_SHA}"
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

# the declaration of earlier runs of session 4 (plan section 1)
EARLIER_RUNS="$("${PY}" "${SRC}/session4.py" declaration --file "${DECL_FILE}" 2>&1 | tail -n 1)"
case "${EARLIER_RUNS}" in
  ''|*[!0-9]*) stop_session 10 "the declaration of earlier runs of session 4 (${DECL_FILE}) is missing or malformed: ${EARLIER_RUNS}. It must hold one line 'earlier_runs_of_session4: N' (0 for a first run; kaggle/PASOS_KAGGLE_S4.md)" ;;
esac
say "earlier runs of session 4 declared: ${EARLIER_RUNS}; session4_prior/ present: ${PRIOR_SET}"
if [ "${EARLIER_RUNS}" -gt 0 ]; then
  flag "the run script declares ${EARLIER_RUNS} earlier run(s) of session 4: the ledger of the last one (session4_prior/) is added to the prior of rule 3; the program refuses to search if it is absent (plan section 1)"
elif [ "${PRIOR_SET}" = "1" ]; then
  flag "session4_prior/ is present although no earlier run is declared: a ledger found there is counted all the same (counting more can only stop the search sooner)"
fi

# mpmath: the self-checks of rule 4 need it (on the Kaggle image; setup part 'base' does not install it)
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

# gmpy2 (MPFR): the rigorous library of R4.3, pinned, installed before the self-checks so that they check it.  If it
# cannot be installed the session goes on: R4.3 then uses mpmath interval arithmetic within its 180 minutes.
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
  "") flag "gmpy2 could not be installed (${LOGS}/00_gmpy2.log): R4.3 uses the fallback, mpmath interval arithmetic (slower), within its 180 minutes" ;;
  *) flag "gmpy2 ${GMPY2_NOW} is installed, not the pinned ${PIN_GMPY2} (pip could not change it): R4.3 uses it (MPFR rounds correctly in any version); the summary records the version" ;;
esac

# the inputs of plan section 0 (the plan's pin, session 3's five files, sessions 1-2, rule 1, the prior of rule 3)
"${PY}" "${SRC}/session4.py" check-inputs --out "${OUT}" --plan "${PLAN_FILE}" --rules "${RULES_FILE}" \
  --s3-dir "${S3_DIR}" --s1-dir "${S1_DIR}" --s2-dir "${S2_DIR}" --earlier-runs "${EARLIER_RUNS}" \
  ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} > "${LOGS}/00_inputs.log" 2>&1
INPUTS_RC=$?
sed 's/^/        | /' "${LOGS}/00_inputs.log"
if [ "${INPUTS_RC}" != "0" ]; then
  stop_session 10 "the inputs of PLAN_SESION_4.md section 0 are missing, are not the pinned files, or the declared earlier run has no ledger (session4.py check-inputs exit code ${INPUTS_RC}; ${LOGS}/00_inputs.log); kaggle/PASOS_KAGGLE_S4.md, paso 1"
fi
if [ "${RULES_SHA}" != "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a" ]; then
  flag "REGLAS_DE_PARADA.md has SHA-256 ${RULES_SHA}, not the file accepted on 2026-11-16 (e93c4866...58245a); rules_gate.py found the acceptance of stop rule 1"
fi

# the graphics card: the screen of plan section 2 runs on it, and R4.2 needs NVIDIA's 16-bit arithmetic (T4 = 7.5)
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
REQ_GPU_ARGS=()
if [ "${REQUIRE_GPU}" = "1" ]; then
  REQ_GPU_ARGS=(--require-gpu)
  if [ "${HAS_GPU}" != "1" ]; then
    stop_session 10 "no graphics card is visible to PyTorch: the 32-bit screen of PLAN_SESION_4.md section 2 runs on the graphics card, and R4.2 needs NVIDIA's deployed 16-bit arithmetic. Set REQUIRE_GPU=0 to run anyway (the screen then runs on the processor, far slower)"
  fi
fi
if [ "${HAS_GPU}" != "1" ]; then
  flag "no graphics card: the screen runs on the processor (its CPU fallback, said in the summary) and R4.2 cannot be done (it will be 'not decided')"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}"
ACC="${ACCURATE_WEIGHTS:-$(find_weight "${ACC_NAME}")}"
if [ -z "${ACC}" ] || [ ! -f "${ACC}" ]; then
  stop_session 10 "the Accurate weight file was not found (looked for ${ACC_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set ACCURATE_WEIGHTS)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 5000000 ]; then
  stop_session 10 "less than 5 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
fi

run_step 00_weights_accurate "$(setup_limit 5)" "${PY}" "${SRC}/st_reader.py" "${ACC}" --expect-sha256 "${ACC_SHA}" --expect-size "${ACC_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file cannot be parsed or is not the published file (${LOGS}/00_weights_accurate.log)"
mark_done 00_weights_accurate
run_step 00_model_accurate "$(setup_limit 5)" "${PY}" "${SRC}/model.py" --inspect "${ACC}" --expect-sha256 "${ACC_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file does not have the expected architecture (${LOGS}/00_model_accurate.log)"
mark_done 00_model_accurate
if [ "$(until_min "${SETUP_END}")" -lt 0 ]; then
  flag "the set-up and the checks of the inputs took $(elapsed_min) min, more than the plan's ${SETUP_WINDOW_MIN}: the later steps keep their own limits; the session cap cuts the last ones"
fi

# ---- 01: every self-check, then the port check (30 minutes) ------------------------------------------------------
STEP01_END=$(( $(date +%s) + 60 * LIMIT_01 ))
run_step 01_selfcheck "${LIMIT_01_SELFCHECK_MAX}" "${PY}" "${SRC}/tests/run_all.py" --session3 --session4
[ "${LAST_RC}" = "0" ] || stop_session 10 "self-checks failed (${LOGS}/01_selfcheck.log): nothing of the plan is run"
mark_done 01_selfcheck
LIMIT_PC="$(at_least "$(until_min "${STEP01_END}")" "${PORT_CHECK_MIN_MIN}")"
run_step 01_port_check "${LIMIT_PC}" "${PY}" "${SRC}/session4.py" port-check --out "${OUT}" --accurate "${ACC}" \
  ${REQ_GPU_ARGS[@]+"${REQ_GPU_ARGS[@]}"}
case "${LAST_RC}" in
  0) mark_done 01_port_check ;;
  15) stop_session 15 "SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (step 01's port check, ${OUT}/port_check.json; PLAN_SESION_4.md section 2): nothing is searched" ;;
  4) stop_session 11 "STOP RULE 2: the zero syndrome gives a correction in my copy or in the port (${OUT}/port_check.json)" ;;
  *) stop_session 10 "the port check of step 01 did not finish or was refused (exit code ${LAST_RC}; 124 = time limit; ${LOGS}/01_port_check.log): the session stops before the search" ;;
esac

# ---- 02: the search (240 minutes) ------------------------------------------------------------------------------
HITS=0
L_SEARCH="$(cap_now "${LIMIT_SEARCH}")"
if [ "${L_SEARCH}" -lt "${LIMIT_SEARCH}" ]; then
  flag "the search's limit was cut from ${LIMIT_SEARCH} to ${L_SEARCH} min by the session cap"
fi
SEARCH_T0=$(date +%s)
run_step 02_search "${L_SEARCH}" "${PY}" "${SRC}/session4.py" search --out "${OUT}" --accurate "${ACC}" \
  --plan "${PLAN_FILE}" --s3-dir "${S3_DIR}" --s1-dir "${S1_DIR}" --s2-dir "${S2_DIR}" --earlier-runs "${EARLIER_RUNS}" \
  ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} ${REQ_GPU_ARGS[@]+"${REQ_GPU_ARGS[@]}"} \
  --time-limit-min "$(at_least $(( L_SEARCH - SEARCH_RESERVE_MIN )) 1)"
SEARCH_RC="${LAST_RC}"
SEARCH_SUMMARY="${SEARCH_OUT}/${TAG}_summary.json"
HITS_TOTAL="$(json_get "${SEARCH_OUT}/${TAG}_hits.json" hits_total)"
case "${HITS_TOTAL}" in ''|*[!0-9]*) HITS_TOTAL=0 ;; esac
# Review round 3 (R2-R2-r2-m1): timeout returns 124 (137 after its kill) as soon as its limit fired, whatever the
# search then does.  The search's SIGTERM handler only sets a flag, so its checks after the families (two paths,
# family D's injection) run to their end after the signal, and the search then writes its OWN exit code into its
# summary (and <tag>_DEFECT.json or <tag>_SCREEN_DISAGREES.json when they happen).  That code decides what follows
# (steps.tsv keeps timeout's); a summary older than this run of step 02 is not read for it.
SEARCH_EXIT="$(json_get "${SEARCH_SUMMARY}" exit_code)"
case "${SEARCH_EXIT}" in ''|*[!0-9]*) SEARCH_EXIT="" ;; esac
SEARCH_SUMMARY_MTIME="$(stat -c %Y "${SEARCH_SUMMARY}" 2>/dev/null || echo 0)"
case "${SEARCH_SUMMARY_MTIME}" in ''|*[!0-9]*) SEARCH_SUMMARY_MTIME=0 ;; esac
SEARCH_FRESH=0
if [ "${SEARCH_SUMMARY_MTIME}" -ge "${SEARCH_T0}" ]; then SEARCH_FRESH=1; fi
SEARCH_CODE="${SEARCH_RC}"
# coordinator 2026-11-20 (reports/16 R3.2(1), read strictly): plan section 5, "If the search's step limit is
# reached, ... the search is then not exhausted".  A 124 or 137 of step 02 makes the search NOT exhausted in this run,
# whatever its own exit code after the signal; that code still decides a stop (13, 15, 10) below.
STEP_LIMIT_FIRED=0
case "${SEARCH_RC}" in
  124|137)
    STEP_LIMIT_FIRED=1
    if [ "${SEARCH_FRESH}" = "1" ] && [ -n "${SEARCH_EXIT}" ]; then
      SEARCH_CODE="${SEARCH_EXIT}"
      flag "the search ran past its step limit of ${L_SEARCH} min (timeout's exit code ${SEARCH_RC}): after the signal it ended on its own with exit code ${SEARCH_EXIT}, which decides what follows (steps.tsv keeps ${SEARCH_RC})"
    fi ;;
esac
# a defect or a disagreement of the screen recorded by the search stops the session whatever the exit code, in the
# order of src/s4_summary.py stop_code (stop rule 2, then the screen, then a defect)
if [ "${SEARCH_CODE}" != "4" ]; then
  if [ -f "${SEARCH_OUT}/${TAG}_SCREEN_DISAGREES.json" ]; then
    SEARCH_CODE=15
  elif [ -f "${SEARCH_OUT}/${TAG}_DEFECT.json" ]; then
    SEARCH_CODE=5
  fi
fi
LAST_RC="${SEARCH_CODE}"                       # what mark_done records for this step
case "${SEARCH_CODE}" in
  0|8)
     if [ "${SEARCH_CODE}" = "8" ]; then HITS=1; fi
     # coordinator 2026-11-20 (R2-R2-r3-m2 and the strict reading above): step 02 is marked done only when its limit
     # did not fire and the search finished; otherwise a rerun on a machine that keeps the folder resumes it from its
     # checkpoint (FORCE=1 is not needed)
     if [ "${STEP_LIMIT_FIRED}" = "1" ]; then
       INCOMPLETE=1
       flag "plan section 5: the search's step limit was reached (timeout's exit code ${SEARCH_RC}), so the search is NOT exhausted and rule 3 is not applied in this run, although it ended on its own afterwards with exit code ${SEARCH_CODE}; a later run of session 4 continues it (plan section 1)"
     elif [ "$(json_get "${SEARCH_SUMMARY}" finished)" = "True" ]; then
       mark_done 02_search
     fi ;;
  6|124|137)
     INCOMPLETE=1
     if [ "${SEARCH_FRESH}" = "1" ] && [ "$(json_get "${SEARCH_SUMMARY}" finished)" = "True" ]; then
       flag "the search's families ended, but the search did not complete its own end (exit code ${SEARCH_CODE}, no exit code of its own in its summary: killed, or failed, while writing its hit files, making its checks after the families or writing its summary): rule 3 is not applied in this run (the summary says why); a later run of session 4 makes what is missing without new candidates (plan section 1)"
     else
       flag "the search did not finish (exit code ${SEARCH_CODE}; $(json_get "${SEARCH_SUMMARY}" stop_reason)): it is not exhausted, rule 3 does not stop the Accurate model; a later run of session 4 continues it (plan section 1)"
     fi
     if [ ! -f "${SEARCH_OUT}/${TAG}_hits.json" ]; then
       flag "the search wrote no hit file: whether there are hits is NOT KNOWN (they may be in its checkpoint); NVIDIA's code is not run in this session"
     fi
     if [ "${HITS_TOTAL}" -gt 0 ]; then HITS=1; fi ;;
  4) stop_session 11 "STOP RULE 2: the zero syndrome gives a correction in my copy or in the port (${SEARCH_SUMMARY}); nothing was searched" ;;
  15) stop_session 15 "SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (${SEARCH_OUT}/${TAG}_SCREEN_DISAGREES.json; the candidates counted so far stay counted; the checkpoint is never resumed)" ;;
  5) stop_session 13 "a check of the search found a defect (${SEARCH_OUT}/${TAG}_DEFECT.json; family T, family D's table or injection, or the two paths)" ;;
  2) stop_session 10 "the search was refused (inputs, the ledger of rule 3, a checkpoint, or the screen; ${LOGS}/02_search.log)" ;;
  *) stop_session 10 "the search ended with exit code ${SEARCH_CODE} (1 = error; ${LOGS}/02_search.log)" ;;
esac
if [ "${SEARCH_CODE}" = "8" ] && [ "$(json_get "${SEARCH_SUMMARY}" finished)" != "True" ]; then
  INCOMPLETE=1
  flag "the search found hits but did not finish ($(json_get "${SEARCH_SUMMARY}" stop_reason)): it is not exhausted; a later run of session 4 continues it (plan section 1)"
fi
# review round 3 (R1-R1-r2-m1): the cap reached and a family cut by the guard of rule 3 are two different records;
# with the plan's budgets every family can end on its own exactly at the cap.  The summary (RULE 3) decides: rule 3
# is not applied after a stop, nor when the checks after the search did not pass.
case "$(json_get "${SEARCH_SUMMARY}" cap_reached)" in
  True)
    if [ "$(json_get "${SEARCH_SUMMARY}" cap_cut)" = "False" ]; then
      flag "the ledger of rule 3 reached the cap of 500,000 exactly as every family ended on its own (no family was stopped by the guard): rule 3 stops the search in the Accurate model (unless the session stops or the checks after the search did not pass: the summary says so)"
    else
      flag "the ledger of rule 3 reached the cap of 500,000 and its guard stopped the search (the last family in the order was cut): rule 3 stops the search in the Accurate model (unless the session stops or the checks after the search did not pass: the summary says so)"
    fi ;;
esac
case "$(json_get "${SEARCH_SUMMARY}" numbers_as_planned)" in
  True|unreadable|None) ;;
  *) flag "THE SEARCH DID NOT RUN WITH THE PLAN'S NUMBERS: $(json_get "${SEARCH_SUMMARY}" differences_from_plan)" ;;
esac
RESUME_TEXT="$(json_get "${SEARCH_SUMMARY}" resume)"
case "${RESUME_TEXT}" in
  ''|fresh|unreadable|None) ;;
  *) flag "the search's start: ${RESUME_TEXT}" ;;
esac
case "$(json_get "${SEARCH_SUMMARY}" screen on_gpu)" in
  True) ;;
  *) flag "the 32-bit screen did not run on a graphics card (its CPU fallback): see the summary" ;;
esac
CHECKS_TEXT="$(json_get "${SEARCH_SUMMARY}" checks)"
case "${CHECKS_TEXT}" in
  skipped*) INCOMPLETE=1; flag "the checks after the search did not run (${CHECKS_TEXT}): the hits are checked by two paths (and those of family D by fault injection) in step 04; rule 3 is not applied in this run" ;;
  None|unreadable) INCOMPLETE=1; flag "the checks after the search did not run or did not finish: the hits are checked by two paths (and those of family D by fault injection) in step 04; rule 3 is not applied in this run" ;;
esac
# review round 2, R2-R2-r1-m2: the 32-bit screen is done; NVIDIA's code (step 03) and every later step run with the
# machine's own cuBLAS setting, as in sessions 1-3
restore_cublas
if [ "${CUBLAS_BEFORE}" = "__unset__" ]; then CUBLAS_SHOWN="not set"; else CUBLAS_SHOWN="'${CUBLAS_BEFORE}'"; fi
say "CUBLAS_WORKSPACE_CONFIG=:4096:8 was for the 32-bit screen only (steps 01-02); from now on the machine's own setting (${CUBLAS_SHOWN})"

# ---- 03: R4.2, NVIDIA's module on the hits only (45 minutes, only with hits) -------------------------------------
CONFIRM_STOP=0
NV_NPZ="${SEARCH_OUT}/${TAG}_hits_for_nvidia.npz"
NV_JSON="${SEARCH_OUT}/${TAG}_hits_for_nvidia.json"
if [ "${HITS}" = "1" ] && [ -f "${NV_NPZ}" ] && [ -f "${NV_JSON}" ]; then
  # Review round 2 (R2-R2-r1-M2, R2-R2-r1-m6): the window is 45 minutes from here, fixed by the plan.  Each sub-step's
  # limit is what is left of the window minus what the later sub-steps need, minus the 2 minutes of timeout's
  # --kill-after; a sub-step with less than its minimum left is SKIPPED (R4.2 'not decided', flagged), never clamped
  # upward.  The time kept for confirm_hits.py grows with the number of distinct hits (my copy, 0.204 s per hit at
  # d = 13, runs on every one of them before anything is written), so that a large R4.2 is not cut at its very end.
  NV_END=$(( $(date +%s) + 60 * LIMIT_NVIDIA ))
  nv_left() { until_min "${NV_END}"; }
  run_step 03a_nvidia_rows "$(at_most 3 $(( $(nv_left) - NV_KILL_MARGIN_MIN )))" "${PY}" "${SRC}/session4.py" nvidia-rows --out "${OUT}"
  NV_ROWS_RC="${LAST_RC}"
  case "${NV_ROWS_RC}" in
    0) mark_done 03a_nvidia_rows ;;
    5) stop_session 13 "the file of hits for NVIDIA's module is not what the search wrote, or holds an all-zero row (${LOGS}/03a_nvidia_rows.log)" ;;
    *) INCOMPLETE=1
       flag "the file of hits for NVIDIA's module could not be read (exit code ${NV_ROWS_RC}): R4.2 is 'not decided'" ;;
  esac
  N_ROWS="$(json_get "${OUT}/nvidia_plan.json" n_rows)"
  BASES_NV="$(json_get "${OUT}/nvidia_plan.json" bases)"
  EMULATION="$(json_get "${OUT}/nvidia_plan.json" emulation)"
  case "${N_ROWS}" in ''|*[!0-9]*) N_ROWS="" ;; esac
  case "$(json_get "${OUT}/nvidia_plan.json" truncated)" in
    *True*) flag "more than 2,000 hits in a basis: only the first 2,000 in evaluation order were sent to NVIDIA's module; the others are 'not decided' for R4.2 (plan section 3)" ;;
  esac
  DISTINCT="$(num_or "$(json_get "${OUT}/nvidia_plan.json" distinct_hits_sent)" 0)"
  if [ "${EMULATION}" = "True" ]; then CS_PER_HIT="${CONFIRM_CS_PER_HIT_EMULATION}"; else CS_PER_HIT="${CONFIRM_CS_PER_HIT}"; fi
  CONF_NEED=$(( (DISTINCT * CS_PER_HIT + 5999) / 6000 + 4 ))     # minutes: ceil(distinct x s per hit / 60) + 4
  # the confirm's limit is the window's end minus the kill margin and 03e's minute, and the minute rounding: + 4
  CONF_RESERVE="$(at_least $(( CONF_NEED + NV_KILL_MARGIN_MIN + NV_BOOKKEEPING_MIN + 1 )) "${NV_CONFIRM_RESERVE_MIN}")"
  CONF_RESERVE="$(at_least "$(at_most "${CONF_RESERVE}" $(( $(nv_left) - NV_SETUP_AND_DUMP_MIN )))" "${NV_CONFIRM_MIN}")"
  say "R4.2: ${DISTINCT} distinct hits sent; ${CONF_RESERVE} min of the 45 are kept for confirm_hits.py (its estimate: ${CONF_NEED} min)"
  if [ "${CONF_RESERVE}" -lt $(( CONF_NEED + NV_KILL_MARGIN_MIN + NV_BOOKKEEPING_MIN + 1 )) ]; then
    flag "confirm_hits.py may not have the ${CONF_NEED} min it needs for ${DISTINCT} distinct hits (${CONF_RESERVE} min kept, so that the set-up and NVIDIA's module keep ${NV_SETUP_AND_DUMP_MIN}): if it is cut, R4.2 is 'not decided'"
  fi
  if [ "${NV_ROWS_RC}" != "0" ] || [ -z "${N_ROWS}" ] || [ -z "${BASES_NV}" ] || [ "${BASES_NV}" = "unreadable" ]; then
    :
  elif [ "${HAS_GPU}" != "1" ]; then
    INCOMPLETE=1
    flag "there are hits, but no graphics card: R4.2 (NVIDIA's deployed 16-bit arithmetic) is 'not decided'"
  else
    LIMIT_NVS="$(at_most "${NV_SETUP_MAX}" $(( $(nv_left) - CONF_RESERVE - NV_DUMP_MIN - NV_KILL_MARGIN_MIN )))"
    if [ "${LIMIT_NVS}" -lt "${NV_SETUP_MIN}" ]; then
      INCOMPLETE=1
      flag "NVIDIA's set-up was not started: ${LIMIT_NVS} min were left for it in R4.2's 45 minutes (at least ${NV_SETUP_MIN} needed): R4.2 is 'not decided'"
    else
      run_step 03b_setup_nvidia "${LIMIT_NVS}" env IDEA_A_SETUP_PART=nvidia IDEA_A_SETUP_MODE="${IDEA_A_SETUP_MODE:-auto}" \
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
        flag "NVIDIA's code could not be prepared (set-up exit code ${SETUP_RC}; clone at ${HEAD_NOW}); R4.2 is 'not decided'"
      else
        mark_done 03b_setup_nvidia
        NVIDIA_CLONED="yes, at the pinned commit ${NVIDIA_COMMIT}, because the search found hits"
        flag "NVIDIA's repository was cloned at the pinned commit because the search found hits; NVIDIA's code runs on the hit rows only (no zero-syndrome row, no calibration row), with the machine's own cuBLAS setting (CUBLAS_WORKSPACE_CONFIG ${CUBLAS_SHOWN}), as in sessions 1-3"
        LIMIT_DUMP=$(( $(nv_left) - CONF_RESERVE - NV_KILL_MARGIN_MIN ))
        if [ "${LIMIT_DUMP}" -lt "${NV_DUMP_MIN}" ]; then
          INCOMPLETE=1
          flag "NVIDIA's module was not started on the hits: ${LIMIT_DUMP} min were left for it in R4.2's 45 minutes (at least ${NV_DUMP_MIN} needed): R4.2 is 'not decided'"
        else
          RUNNER_TIMEOUT="$(at_least "$(at_most $(( (LIMIT_DUMP - 5) / 4 )) 20)" 3)"
          run_step 03c_dump_nvidia "${LIMIT_DUMP}" "${PY}" "${SRC}/reference_dump.py" \
            --repo "${NVIDIA_DIR}" --weights "accurate=${ACC}" --out "${OUT}/ref_nvidia" \
            --distances 13 --bases "${BASES_NV}" --ps "${PS_LIST}" --shots "${N_ROWS}" --calib-shots 0 --no-zero-row \
            --logit-shots "${N_ROWS}" --shots-file "${NV_NPZ}" --device auto \
            --variants fp64,asshipped,asshipped_nocompile --runner auto \
            --runner-timeout-min "${RUNNER_TIMEOUT}" --resume
          DUMP_RC="${LAST_RC}"
          if [ "${DUMP_RC}" = "0" ]; then
            mark_done 03c_dump_nvidia
          else
            INCOMPLETE=1
            flag "NVIDIA's module on the hits ended with exit code ${DUMP_RC} (2 = something is missing, see ${OUT}/ref_nvidia/MANIFEST.json; 124 = time limit)"
          fi
        fi
        if [ -f "${OUT}/ref_nvidia/MANIFEST.json" ]; then
          EMU_ARGS=()
          if [ "${EMULATION}" != "True" ]; then
            EMU_ARGS=(--no-emulation)
            flag "confirm_hits.py skipped my 16-bit emulation (information only) because of the number of hits"
          fi
          LIMIT_CONF=$(( $(nv_left) - NV_KILL_MARGIN_MIN - NV_BOOKKEEPING_MIN ))
          if [ "${LIMIT_CONF}" -lt "${NV_CONFIRM_MIN}" ]; then
            INCOMPLETE=1
            flag "confirm_hits.py was not started: ${LIMIT_CONF} min were left for it in R4.2's 45 minutes (at least ${NV_CONFIRM_MIN} needed): R4.2 is 'not decided'"
          else
            run_step 03d_confirm_nvidia "${LIMIT_CONF}" "${PY}" "${SRC}/confirm_hits.py" \
              --dump "${OUT}/ref_nvidia" --hits-npz "${NV_NPZ}" --hits-json "${NV_JSON}" \
              --weights "${ACC}" --expect-sha256 "${ACC_SHA}" --out "${OUT}/confirm_nvidia" --margin "${MARGIN_ACC}" \
              --ps "${PS_LIST}" --no-zero-row ${EMU_ARGS[@]+"${EMU_ARGS[@]}"}
            case "${LAST_RC}" in
              30|0) mark_done 03d_confirm_nvidia ;;
              7) mark_done 03d_confirm_nvidia; INCOMPLETE=1
                 flag "the comparison with NVIDIA's module is incomplete (a run of NVIDIA's missing or not as shipped): R4.2 of some hits is 'not decided'" ;;
              1) CONFIRM_STOP=1
                 flag "the comparison found A REAL DIFFERENCE OR AN INCONSISTENCY OF NVIDIA'S ARRAYS (rule 1): see ${OUT}/confirm_nvidia/confirm_table.txt" ;;
              *) INCOMPLETE=1
                 flag "the comparison with NVIDIA's module ended with exit code ${LAST_RC} (9 = a program error, not a difference of NVIDIA's module; 124 = time limit)" ;;
            esac
          fi
        else
          INCOMPLETE=1
          flag "NVIDIA's module left no dump: R4.2 is 'not decided'"
        fi
      fi
    fi
  fi
  # review round 2, R2-R2-r1-m1: NVIDIA's passes (and confirm_hits.py's) counted apart from what NVIDIA's own records
  # say ran (nothing was counted before its code ran); reads files only, its minute is kept inside the window
  if [ "${NV_ROWS_RC}" = "0" ]; then
    run_step 03e_nvidia_passes "${NV_BOOKKEEPING_MIN}" "${PY}" "${SRC}/session4.py" nvidia-passes --out "${OUT}"
    [ "${LAST_RC}" = "0" ] || flag "NVIDIA's passes could not be counted from its records (exit code ${LAST_RC}; ${LOGS}/03e_nvidia_passes.log)"
  fi
elif [ "${HITS}" = "1" ]; then
  INCOMPLETE=1
  flag "the search reports hits, but wrote no file for NVIDIA's module: R4.2 is 'not decided'"
else
  say "no hit: NVIDIA's code is not downloaded or run in this session; R4.3 and R4.4 have nothing to certify"
fi
if [ "${CONFIRM_STOP}" = "1" ]; then
  stop_session 11 "REGLAS_DE_PARADA.md: a real difference on NVIDIA's module (rule 1) stops everything; R4.3 and R4.4 are not run; the author decides with the HARD lines in front of him"
fi

# ---- 04: R4.3 (180 minutes) and 05: R4.4 (20 minutes), only with hits ------------------------------------------
if [ "${HITS}" = "1" ]; then
  L_R43="$(cap_now "${LIMIT_R43}")"
  if [ "${L_R43}" -lt "${LIMIT_R43}" ]; then
    flag "R4.3's limit was cut from ${LIMIT_R43} to ${L_R43} min by the session cap"
  fi
  # 2026-11-20, after the first run (its R4.3 process was killed by the machine at 33 min, its memory having grown
  # with every certificate): R4.3's memory guard (src/session4.py) stops the process cleanly (exit code 6, the cut
  # 'stopped by a memory', checkpoint and r43_results.json written) and the step is started again here, INSIDE THE
  # SAME LIMIT L_R43: each start gets what is left of it, counted from the first start in whole minutes rounded UP
  # (so that no start's hard limit passes the end of L_R43).  No finished certificate is made twice (the checkpoint
  # keeps them); a certificate cut by the guard is made again from its start (its partial pass stays counted).  The
  # step is started again only when the stop was the guard's, that start finished at least one certificate
  # (rule4/r43_starts.json, written by session4.py), and at least R43_RESTART_MIN_MIN minutes of certificates would
  # be left after the run script's reserve and the R4.3 process's own (R43_PY_RESERVE_MIN, s4_rule4.py).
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
    run_step 04_r43 "${R43_LEFT}" "${PY}" "${SRC}/session4.py" r43 --out "${OUT}" --accurate "${ACC}" --s3-dir "${S3_DIR}" \
      ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} --time-limit-min "$(at_least $(( R43_LEFT - R43_RESERVE_MIN )) 1)"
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
    flag "R4.3 ran in ${R43_STARTS} starts inside its ${L_R43} min ($(( ( $(date +%s) - R43_T0 ) / 60 )) min used): its memory guard (src/session4.py) stopped the process ${R43_MEMORY_STOPS} times; no finished certificate was made twice, a certificate cut by the guard was made again from its start (its partial pass is counted); each start is in rule4/r43_starts.json, and the limits named in R4.3's cut texts are those of its last start"
  fi
  R43_RESULTS_FRESH=0
  case "${LAST_RC}" in
    0) mark_done 04_r43
       R43_RESULTS_FRESH=1 ;;
    5) stop_session 13 "a defect in R4.3 (${OUT}/rule4/DEFECT_r43.json: the re-evaluation does not give a hit's symptom, the two paths disagree, or a certificate module contradicted itself)" ;;
    6) if [ "${R43_MEMORY_END}" = "1" ]; then
         R43_RESULTS_FRESH=1                    # the last start was stopped by the guard: its results file is fresh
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
         flag "R4.3 did not reach every hit: ${R43_CUT}; the hits not reached are 'not decided' (counted)" ;;
    esac
    case "$(json_get "${OUT}/rule4/r43_results.json" backend fallback)" in
      True) flag "R4.3 used the fallback (mpmath interval arithmetic), not MPFR" ;;
    esac
    case "$(json_get "${OUT}/rule4/r43_results.json" family_d_injection unchecked)" in
      ''|None|unreadable) ;;
      *) INCOMPLETE=1
         flag "family D's injection check: $(json_get "${OUT}/rule4/r43_results.json" family_d_injection unchecked)" ;;
    esac
  fi
  L_R44="$(cap_now "${LIMIT_R44}")"
  if [ "${L_R44}" -lt "${LIMIT_R44}" ]; then
    flag "R4.4's limit was cut from ${LIMIT_R44} to ${L_R44} min by the session cap"
  fi
  run_step 05_r44 "${L_R44}" "${PY}" "${SRC}/session4.py" r44 --out "${OUT}" --accurate "${ACC}" --max-events auto \
    ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} --time-limit-min "$(at_least $(( L_R44 - R44_RESERVE_MIN )) 1)"
  case "${LAST_RC}" in
    0) mark_done 05_r44
       R44_CUT="$(json_get "${OUT}/rule4/r44_results.json" cut)"
       case "${R44_CUT}" in
         ''|None|unreadable) ;;
         *) INCOMPLETE=1
            flag "R4.4 did not reach every (hit, p): ${R44_CUT}; those not reached are 'not decided' (counted)" ;;
       esac
       say "R4.4 used up to $(json_get "${OUT}/rule4/r44_results.json" max_events) events (memory condition: $(json_get "${OUT}/rule4/r44_results.json" memory condition_holds))"
       case "$(json_get "${OUT}/rule4/r44_results.json" max_events)" in
         24) ;;
         *) flag "R4.4 decided at most $(json_get "${OUT}/rule4/r44_results.json" max_events) events (the memory condition for 24 did not hold, or it was set)" ;;
       esac ;;
    5) stop_session 13 "a defect in R4.4 (${OUT}/rule4/DEFECT_r44.json: an oracle refused its graph, or the re-evaluation does not give a hit's symptom)" ;;
    *) INCOMPLETE=1
       flag "R4.4 did not complete (exit code ${LAST_RC}; ${LOGS}/05_r44.log): the (hit, p) without R4.4 are 'not decided'" ;;
  esac
fi

# ---- 06: the summary (10 minutes) ------------------------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran); NVIDIA cloned: ${NVIDIA_CLONED}"
if [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; SOME DID NOT COMPLETE (read the flags)" "verdicts that depend on an incomplete step are 'not decided'"
else
  write_summary "THE STEPS ENDED" "all steps of PLAN_SESION_4.md ran"
fi
say "Nothing was shut down or deleted. The author decides what happens next (decision date 2026-11-29)."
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
