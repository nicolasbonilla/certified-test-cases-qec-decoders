#!/usr/bin/env bash
# =============================================================================
# run_session5a.sh -- the ordered steps of PART A of the FIFTH session of "Idea A" (PLAN_SESION_5.md section 1, as it
#                     stands after the last entry of its section 9).  CLOUD MACHINE ONLY (the private Kaggle
#                     notebook WITHOUT graphics card).  Run vm/setup.sh first with IDEA_A_SETUP_PART=base (stim and
#                     pymatching only; NVIDIA's repository is NOT cloned, and nothing of NVIDIA's is run in part A).
#
#   bash vm/run_session5a.sh
#
# What it does, in the plan's order (src/session5a.py, one command per step):
#   00   the set-up and the checks of the inputs: the author's acceptance of stop rule 1 (src/rules_gate.py, unchanged,
#        FIRST), the declaration of earlier runs of part A (SESSION5A_EARLIER_RUNS.txt), then THE PINS, before any
#        package is installed: PLAN_SESION_5.md (pinned in src/s5a_inputs.py, ONE constant), session5_inputs/, the
#        deposit's copy by its manifest, the two weight files (SHA-256), the prior of rule 3; then the pinned packages (mpmath if missing; gmpy2==2.2.1;
#        python-flint==0.9.0; python-sat==1.9.dev24; stim and pymatching come from vm/setup.sh), the probe of their
#        interfaces, the two weight files (parse, SHA-256, architecture), and the inputs of plan section 0
#        (session5_inputs/, the deposit's copy release_candidate/ by its manifest; the prior of rule 3)
#   01   self-checks: those of sessions 1-3 (src/tests/run_all.py --session3: the modules part A uses), then part A's own
#        (src/tests/test_session5a.py); a failure stops the session here
#   02   A1  the fault distance of the circuits (every long call in its own process: time limit and 12 GB)
#   03   A2 and A3  the matcher's guarantee completed; the recorded failures of PyMatching alone
#   04   A4  the independent re-evaluation in ball arithmetic against R4.3's interval
#   05   A5  the verification script of the deposit, levels 0, 1 and 2
#   06   src/session5a.py summarize: session5a_summary.json and SESSION5A_SUMMARY.txt
#
# IT REFUSES TO START unless REGLAS_DE_PARADA.md records the author's acceptance of stop rule 1, PLAN_SESION_5.md is
# the pinned file, the declaration of earlier runs is present and well formed, and the inputs of plan section 0 are
# the pinned files.
#
# Time (PLAN_SESION_5.md section 1): set-up and input checks 15 min; self-checks 30; A1 240; A2 and A3 45; A4 150;
# A5 60; the summary 10: 550 in all.  Time a step does not use is NOT moved to another step.  SESSION_CAP_MIN (550,
# never more) bounds everything, counted from IDEA_A_SESSION_T0.  The Python steps stop themselves before their limit
# and write what they have; what was not reached is counted and flagged.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  ON KAGGLE A NEW PUSH DOES NOT RESUME: it starts
# on an empty machine, and the ledger (and A4's results) of the earlier run must travel in session5a_prior/ with the
# declaration updated (kaggle/PASOS_KAGGLE_S5A.md, PLAN_SESION_5.md section 7).
#
# Exit code: 0  = all steps ran and every analysis ran to its end (read SESSION5A_SUMMARY.txt: a call of A1 that is
#                 "not decided" is an outcome, not an incomplete step)
#            14 = the steps ended, but something is incomplete (an analysis 'not done', sets or grid values not
#                 reached, a level of the deposit's script that could not run): read the flags
#            10 = stopped: a refused start, a failed self-check, or a step that could not run
#            13 = stopped: A DEFECT (A2/A3: a stored syndrome is not reproduced, or the lemma of W_min fails; A4: a ball
#                 disjoint from R4.3's interval or on the other side of zero; A5: a set the deposit's script does not
#                 reproduce): nothing is claimed for the sets concerned until it is understood
#
# Environment variables (all optional):
#   IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT   folders (default $HOME/ideaA_work; output $IDEA_A_WORK/session5a)
#   FAST_WEIGHTS, ACCURATE_WEIGHTS   full paths of the .safetensors files (default: found by their names)
#   SESSION_CAP_MIN=550   IDEA_A_SESSION_T0   IDEA_A_PYTHON   FORCE=0
# =============================================================================
set -uo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_5.md"
INPUTS_DIR="${AUDIT_DIR}/session5_inputs"
RELEASE_DIR="${AUDIT_DIR}/release_candidate"
RELEASE_MANIFEST="${AUDIT_DIR}/RELEASE_CANDIDATE.sha256"
# PLAN_SESION_5.md section 7: the run script declares earlier runs of part A (SESSION5A_EARLIER_RUNS.txt, required);
# the ledger (and A4's results) of the last earlier run travel in the OPTIONAL folder session5a_prior/
DECL_FILE="${AUDIT_DIR}/SESSION5A_EARLIER_RUNS.txt"
PRIOR_DIR="${AUDIT_DIR}/session5a_prior"
PRIOR_ARGS=()
PRIOR_SET=0
if [ -d "${PRIOR_DIR}" ]; then
  PRIOR_ARGS=(--prior-dir "${PRIOR_DIR}")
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
OUT="${IDEA_A_OUT:-${WORK}/session5a}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
ACC_NAME="ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
ACC_SHA="a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
ACC_SIZE="3596688"
RULES_SHA_KNOWN="e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"
# the pinned packages (PLAN_SESION_5.md section 1; src/session5a.py probe prints what is really installed)
PIN_MPMATH="1.3.0"
PIN_GMPY2="2.2.1"                             # src/s3_common.py GMPY2_PIN (MPFR for R4.3's interval)
PIN_FLINT="0.9.0"                             # python-flint (Arb): A4
PIN_PYSAT="1.9.dev24"                         # python-sat (RC2): A1, item 3

FORCE="${FORCE:-0}"
# PLAN_SESION_5.md section 1: the step limits in minutes (550 in all; src/session5a.py STEP_LIMITS_MIN, checked by
# the self-checks); time a step does not use is not moved to another step
SETUP_WINDOW_MIN=15
LIMIT_01=30
LIMIT_A1=240
LIMIT_A23=45
LIMIT_A4=150
LIMIT_A5=60
LIMIT_SUMMARY=10
# inside the steps (implementation choices, not in the plan)
LIMIT_01_OLD_MAX=12                           # the self-checks of sessions 1-3; part A's own have the rest of the 30
SELFCHECK_5A_MIN_MIN=10
A1_RESERVE_MIN=1                              # the Python steps end this much before their limit and write their files
A23_RESERVE_MIN=3
A4_RESERVE_MIN=5
A5_RESERVE_MIN=2
SUMMARY_RESERVE_MIN="${LIMIT_SUMMARY}"
num_or() { case "$1" in ''|*[!0-9]*) echo "$2" ;; *) echo "$1" ;; esac; }

SESSION_CAP_MIN="$(num_or "${SESSION_CAP_MIN:-550}" 550)"
CAP_NOTE=""
if [ "${SESSION_CAP_MIN}" -gt 550 ]; then
  CAP_NOTE="SESSION_CAP_MIN was set above 550; the plan gives part A 550 minutes, so 550 is used"
  SESSION_CAP_MIN=550
fi
T_NOW=$(date +%s)
T_SESSION="$(num_or "${IDEA_A_SESSION_T0:-${T_NOW}}" "${T_NOW}")"
if [ "${T_SESSION}" -gt "${T_NOW}" ] || [ "${T_SESSION}" -lt $(( T_NOW - 86400 )) ]; then
  T_SESSION="${T_NOW}"
fi
SETUP_END=$(( T_SESSION + 60 * SETUP_WINDOW_MIN ))

mkdir -p "${OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session5a.log") 2>&1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
LAST_RC=0
STEP_STAMP="none none"
CODE_HASH=""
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

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]   (as in run_session4.sh; the limit is cut to the session cap minus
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
  tail -n 14 "${logf}" | sed 's/^/        | /'
  return 0
}

SUMMARY_RC=0
write_summary() {   # write_summary STATUS REASON [STOP_CODE]
  local status="$1" reason="${2:-}" stop_code="${3:-}"
  if [ -z "${PY}" ] || [ ! -x "${PY}" ] || [ ! -f "${SRC}/session5a.py" ]; then
    printf 'IDEA A -- SESSION 5, PART A -- SUMMARY\nstatus       : %s\nreason       : %s\n(no Python interpreter: the full summary could not be written)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION5A_SUMMARY.txt"
    cat "${OUT}/SESSION5A_SUMMARY.txt"
    SUMMARY_RC=1
    return 0
  fi
  timeout --signal=TERM --kill-after=30 "${LIMIT_SUMMARY}m" "${PY}" "${SRC}/session5a.py" summarize --out "${OUT}" \
    --status "${status}" --reason "${reason}" --rules-sha "${RULES_SHA}" --plan-sha "${PLAN_SHA}" \
    --code-hash "${CODE_HASH}" --steps-tsv "${OUT}/steps.tsv" --flags "${OUT}/flags.txt" \
    --minutes "$(elapsed_min) of ${SESSION_CAP_MIN}" --declared "${EARLIER_RUNS}" --stop-code "${stop_code}" \
    > "${LOGS}/summary.log" 2>&1
  SUMMARY_RC=$?
  cat "${LOGS}/summary.log"
  if [ ! -s "${OUT}/SESSION5A_SUMMARY.txt" ]; then
    printf 'IDEA A -- SESSION 5, PART A -- SUMMARY\nstatus       : %s\nreason       : %s\n(the full summary failed: see logs/summary.log)\n' \
      "${status}" "${reason}" > "${OUT}/SESSION5A_SUMMARY.txt"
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

pip_pinned() {   # pip_pinned STEP_NAME REQUIREMENT: one pinned package, next to the frozen numpy and PyTorch when known
  local name="$1" req="$2" constraints="${WORK}/logs/constraints_hosted.txt"
  if [ -f "${constraints}" ]; then
    run_step "${name}" "$(setup_limit 5)" "${PY}" -m pip install --constraint "${constraints}" "${req}"
  else
    run_step "${name}" "$(setup_limit 5)" "${PY}" -m pip install "${req}"
  fi
}
version_of() {   # version_of MODULE: its __version__ ('' when it cannot be imported)
  "${PY}" -c 'import importlib, sys
m = importlib.import_module(sys.argv[1])
v = getattr(m, "__version__", None)
print(v if v else (m.version() if hasattr(m, "version") else "unknown"))' "$1" 2>/dev/null | tail -n 1
}

# -----------------------------------------------------------------------------
say "Idea A, session 5, part A (no graphics card).  Output: ${OUT}"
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
  stop_session 10 "PLAN_SESION_5.md is not next to src/ and vm/ (${PLAN_FILE}): the session cannot be tied to its plan and does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
say "plan of the session: ${PLAN_FILE}; SHA-256 ${PLAN_SHA} (src/session5a.py check-inputs compares it with the value pinned in src/s5a_inputs.py)"
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session 10 "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

# the declaration of earlier runs of part A (plan section 7)
EARLIER_RUNS="$("${PY}" "${SRC}/session5a.py" declaration --file "${DECL_FILE}" 2>&1 | tail -n 1)"
case "${EARLIER_RUNS}" in
  ''|*[!0-9]*) stop_session 10 "the declaration of earlier runs of part A (${DECL_FILE}) is missing or malformed: ${EARLIER_RUNS}. It must hold one line 'earlier_runs_of_session5a: N' (0 for a first run; kaggle/PASOS_KAGGLE_S5A.md)" ;;
esac
say "earlier runs of part A declared: ${EARLIER_RUNS}; session5a_prior/ present: ${PRIOR_SET}"
if [ "${EARLIER_RUNS}" -gt 0 ]; then
  flag "the run script declares ${EARLIER_RUNS} earlier run(s) of part A: the ledger of the last one (session5a_prior/) is added to the prior of rule 3, and part A never passes its 1,566 passes over all its runs (plan sections 2 and 7)"
elif [ "${PRIOR_SET}" = "1" ]; then
  flag "session5a_prior/ is present although no earlier run is declared: a ledger found there is counted all the same (counting more can only stop sooner)"
fi

# FIRST THE PINS (plan section 0: "the program stops before anything else if one is missing or differs"): the plan,
# the sixteen input files, the deposit's copy and its manifest, the two weight files and the prior of rule 3 are
# checked here, before any package is installed (review round 1, m1).  This needs Python and numpy only.
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
ACC="${ACCURATE_WEIGHTS:-$(find_weight "${ACC_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
  stop_session 10 "the Fast weight file was not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
fi
if [ -z "${ACC}" ] || [ ! -f "${ACC}" ]; then
  stop_session 10 "the Accurate weight file was not found (looked for ${ACC_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set ACCURATE_WEIGHTS)"
fi
# the inputs of plan section 0 (the plan's pin, the files of sessions 2-4, the deposit's copy, the prior of rule 3)
"${PY}" "${SRC}/session5a.py" check-inputs --out "${OUT}" --plan "${PLAN_FILE}" --rules "${RULES_FILE}" \
  --inputs-dir "${INPUTS_DIR}" --release-dir "${RELEASE_DIR}" --release-manifest "${RELEASE_MANIFEST}" \
  --fast "${FAST}" --accurate "${ACC}" --earlier-runs "${EARLIER_RUNS}" \
  ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} > "${LOGS}/00_inputs.log" 2>&1
INPUTS_RC=$?
sed 's/^/        | /' "${LOGS}/00_inputs.log"
if [ "${INPUTS_RC}" != "0" ]; then
  stop_session 10 "the inputs of PLAN_SESION_5.md section 0 are missing or are not the pinned files (the plan, session5_inputs/, the deposit's copy and its manifest, a weight file), or the declared earlier run has no ledger (session5a.py check-inputs exit code ${INPUTS_RC}; ${LOGS}/00_inputs.log); kaggle/PASOS_KAGGLE_S5A.md, paso 1"
fi
if [ "${RULES_SHA}" != "${RULES_SHA_KNOWN}" ]; then
  flag "REGLAS_DE_PARADA.md has SHA-256 ${RULES_SHA}, not the file accepted on 2026-11-16 (e93c4866...58245a); rules_gate.py found the acceptance of stop rule 1"
fi

# mpmath: the self-checks of rule 4 need it (on the Kaggle image; setup part 'base' does not install it)
if ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
  pip_pinned 00_mpmath "mpmath==${PIN_MPMATH}"
  if ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
    stop_session 10 "mpmath is not importable and could not be installed (${LOGS}/00_mpmath.log): the self-checks cannot run"
  fi
  flag "mpmath was not on the machine; it was installed (mpmath==${PIN_MPMATH})"
fi

# gmpy2 (MPFR): the rigorous library of R4.3's interval (A4, and level 2 of the deposit's script), pinned
GMPY2_NOW="$(version_of gmpy2)"
if [ "${GMPY2_NOW}" != "${PIN_GMPY2}" ]; then
  pip_pinned 00_gmpy2 "gmpy2==${PIN_GMPY2}"
  GMPY2_NOW="$(version_of gmpy2)"
fi
case "${GMPY2_NOW}" in
  "${PIN_GMPY2}") say "gmpy2 ${GMPY2_NOW} (the pinned version)" ;;
  "") flag "gmpy2 could not be installed (${LOGS}/00_gmpy2.log): A4 recomputes R4.3's interval with the fallback (mpmath interval arithmetic, far slower: fewer sets are reached), and level 2 of the deposit's script cannot run (A5: 'not done')" ;;
  *) flag "gmpy2 ${GMPY2_NOW} is installed, not the pinned ${PIN_GMPY2} (pip could not change it): for A4 it counts as NOT AVAILABLE, and R4.3's interval is recomputed with mpmath interval arithmetic (far slower: fewer sets are reached; plan section 1, 'Precisions of part A'); the deposit's script decides by itself whether its level 2 runs" ;;
esac

# python-flint (Arb): A4.  If it cannot be installed, A4 is "not done" and said so (plan, A4)
FLINT_NOW="$(version_of flint)"
if [ "${FLINT_NOW}" != "${PIN_FLINT}" ]; then
  pip_pinned 00_python_flint "python-flint==${PIN_FLINT}"
  FLINT_NOW="$(version_of flint)"
fi
case "${FLINT_NOW}" in
  "${PIN_FLINT}") say "python-flint ${FLINT_NOW} (the pinned version)" ;;
  "") flag "python-flint could not be installed (${LOGS}/00_python_flint.log): A4 is NOT DONE (plan section 1, A4)" ;;
  *) flag "python-flint ${FLINT_NOW} is installed, not the pinned ${PIN_FLINT}: A4 runs only if the probe of its interface passes; the summary records the version" ;;
esac

# python-sat (RC2): A1, item 3.  If it cannot be installed, the exact minimum is "not decided" at every distance
PYSAT_NOW="$(version_of pysat)"
if [ "${PYSAT_NOW}" != "${PIN_PYSAT}" ]; then
  pip_pinned 00_python_sat "python-sat==${PIN_PYSAT}"
  PYSAT_NOW="$(version_of pysat)"
fi
case "${PYSAT_NOW}" in
  "${PIN_PYSAT}") say "python-sat ${PYSAT_NOW} (the pinned version)" ;;
  "") flag "python-sat could not be installed (${LOGS}/00_python_sat.log): the exact minimum of A1 (item 3) is 'not decided' at every distance" ;;
  *) flag "python-sat ${PYSAT_NOW} is installed, not the pinned ${PIN_PYSAT}: it is used if the probe passes; the summary records the version" ;;
esac
say "stim $(version_of stim); pymatching $(version_of pymatching); numpy $(version_of numpy) (stim and pymatching were installed by vm/setup.sh, pinned there)"

# the probe of the interfaces part A adds (versions, Stim's three calls, RC2, python-flint's balls, gmpy2)
"${PY}" "${SRC}/session5a.py" probe --out "${OUT}" > "${LOGS}/00_probe.log" 2>&1
PROBE_RC=$?
sed 's/^/        | /' "${LOGS}/00_probe.log"
case "${PROBE_RC}" in
  0) say "the probe of the interfaces passed" ;;
  3) flag "the probe found something missing or not as expected (python-sat, python-flint or the rigorous library of R4.3): read ${LOGS}/00_probe.log; A1's exact minimum is then 'not decided' and/or A4 'not done'" ;;
  *) stop_session 10 "the probe of the interfaces failed (exit code ${PROBE_RC}; ${LOGS}/00_probe.log): Stim, PyMatching or the memory limit of a process cannot be used" ;;
esac

FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "python: ${PY}; code hash: ${CODE_HASH}; free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 3000000 ]; then
  stop_session 10 "less than 3 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB)"
fi

run_step 00_weights_fast "$(setup_limit 5)" "${PY}" "${SRC}/st_reader.py" "${FAST}" --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
mark_done 00_weights_fast
run_step 00_model_fast "$(setup_limit 5)" "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
mark_done 00_model_fast
run_step 00_weights_accurate "$(setup_limit 5)" "${PY}" "${SRC}/st_reader.py" "${ACC}" --expect-sha256 "${ACC_SHA}" --expect-size "${ACC_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file cannot be parsed or is not the published file (${LOGS}/00_weights_accurate.log)"
mark_done 00_weights_accurate
run_step 00_model_accurate "$(setup_limit 5)" "${PY}" "${SRC}/model.py" --inspect "${ACC}" --expect-sha256 "${ACC_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the Accurate weight file does not have the expected architecture (${LOGS}/00_model_accurate.log)"
mark_done 00_model_accurate

if [ "$(until_min "${SETUP_END}")" -lt 0 ]; then
  flag "the set-up and the checks of the inputs took $(elapsed_min) min, more than the plan's ${SETUP_WINDOW_MIN}: the later steps keep their own limits; the session cap cuts the last ones"
fi

# ---- 01: the self-checks (30 minutes) ----------------------------------------------------------------------------
STEP01_END=$(( $(date +%s) + 60 * LIMIT_01 ))
run_step 01_selfcheck_sessions_1_3 "${LIMIT_01_OLD_MAX}" "${PY}" "${SRC}/tests/run_all.py" --session3
[ "${LAST_RC}" = "0" ] || stop_session 10 "the self-checks of sessions 1-3 failed (${LOGS}/01_selfcheck_sessions_1_3.log): nothing of the plan is run"
mark_done 01_selfcheck_sessions_1_3
LIMIT_5A="$(at_least "$(until_min "${STEP01_END}")" "${SELFCHECK_5A_MIN_MIN}")"
run_step 01_selfcheck_5a "${LIMIT_5A}" env IDEA_A_FAST_WEIGHTS="${FAST}" IDEA_A_S5A_ON_THE_SESSION_MACHINE=1 \
  "${PY}" "${SRC}/tests/test_session5a.py"
[ "${LAST_RC}" = "0" ] || stop_session 10 "the self-checks of part A failed (${LOGS}/01_selfcheck_5a.log): nothing of the plan is run"
mark_done 01_selfcheck_5a

# ---- 02: A1 (240 minutes) ----------------------------------------------------------------------------------------
L_A1="$(cap_now "${LIMIT_A1}")"
if [ "${L_A1}" -lt "${LIMIT_A1}" ]; then
  flag "A1's limit was cut from ${LIMIT_A1} to ${L_A1} min by the session cap"
fi
run_step 02_a1 "${L_A1}" "${PY}" "${SRC}/session5a.py" a1 --out "${OUT}" \
  --time-limit-min "$(at_least $(( L_A1 - A1_RESERVE_MIN )) 1)"
case "${LAST_RC}" in
  0) mark_done 02_a1 ;;
  2) stop_session 10 "A1 was refused (exit code 2; ${LOGS}/02_a1.log): step 00 did not leave its files" ;;
  *) INCOMPLETE=1
     flag "A1 did not make every call (exit code ${LAST_RC}; 6 = stopped or out of time, 124 = the step's limit; ${LOGS}/02_a1.log): the calls made are in a1/a1_results.json; the others are 'not decided'" ;;
esac
case "$(json_get "${OUT}/a1/a1_results.json" complete)" in
  True) ;;
  *) INCOMPLETE=1 ;;
esac

# ---- 03: A2 and A3 (45 minutes) ----------------------------------------------------------------------------------
L_A23="$(cap_now "${LIMIT_A23}")"
if [ "${L_A23}" -lt "${LIMIT_A23}" ]; then
  flag "the limit of A2 and A3 was cut from ${LIMIT_A23} to ${L_A23} min by the session cap"
fi
run_step 03_a2_a3 "${L_A23}" "${PY}" "${SRC}/session5a.py" a2a3 --out "${OUT}" \
  --time-limit-min "$(at_least $(( L_A23 - A23_RESERVE_MIN )) 1)"
case "${LAST_RC}" in
  0) mark_done 03_a2_a3 ;;
  5) stop_session 13 "a defect in A2 / A3 (${OUT}/a23/DEFECT_a23.json: a stored syndrome is not reproduced from its members, the smallest logical path is not the stored one, or W(right) + W(wrong) < W_min)" ;;
  2) stop_session 10 "A2 / A3 was refused (exit code 2; ${LOGS}/03_a2_a3.log)" ;;
  6) INCOMPLETE=1
     flag "A2 / A3 did not finish (${LOGS}/03_a2_a3.log): grid values of A3 not reached are counted in a23/a3_results.json; if A2 itself was cut, its table is incomplete" ;;
  *) INCOMPLETE=1
     flag "A2 / A3 ended with exit code ${LAST_RC} (124 = the step's limit; ${LOGS}/03_a2_a3.log)" ;;
esac

# ---- 04: A4 (150 minutes) ----------------------------------------------------------------------------------------
L_A4="$(cap_now "${LIMIT_A4}")"
if [ "${L_A4}" -lt "${LIMIT_A4}" ]; then
  flag "A4's limit was cut from ${LIMIT_A4} to ${L_A4} min by the session cap"
fi
run_step 04_a4 "${L_A4}" "${PY}" "${SRC}/session5a.py" a4 --out "${OUT}" --fast "${FAST}" --accurate "${ACC}" \
  --earlier-runs "${EARLIER_RUNS}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} \
  --time-limit-min "$(at_least $(( L_A4 - A4_RESERVE_MIN )) 1)"
case "${LAST_RC}" in
  0) mark_done 04_a4 ;;
  3) INCOMPLETE=1
     flag "A4 is NOT DONE: $(json_get "${OUT}/a4/a4_results.json" not_done_reason)" ;;
  5) stop_session 13 "a defect in A4 (${OUT}/a4/DEFECT_a4.json: a decision ball disjoint from R4.3's interval or excluding zero on the other side, a stored set that my copy does not reproduce, or a certificate module that contradicted itself): nothing is claimed for that set until it is understood" ;;
  2) stop_session 10 "A4 was refused (exit code 2; ${LOGS}/04_a4.log)" ;;
  6) INCOMPLETE=1
     flag "A4 did not reach every set: $(json_get "${OUT}/a4/a4_results.json" cut); those not reached are counted" ;;
  *) INCOMPLETE=1
     flag "A4 ended with exit code ${LAST_RC} (124 = the step's limit, 137 = killed; ${LOGS}/04_a4.log): the sets finished are in a4/a4_results.json, and their passes stay counted in the ledger" ;;
esac

# ---- 05: A5 (60 minutes) -----------------------------------------------------------------------------------------
L_A5="$(cap_now "${LIMIT_A5}")"
if [ "${L_A5}" -lt "${LIMIT_A5}" ]; then
  flag "A5's limit was cut from ${LIMIT_A5} to ${L_A5} min by the session cap"
fi
run_step 05_a5 "${L_A5}" "${PY}" "${SRC}/session5a.py" a5 --out "${OUT}" --release-dir "${RELEASE_DIR}" \
  --fast "${FAST}" --accurate "${ACC}" --earlier-runs "${EARLIER_RUNS}" ${PRIOR_ARGS[@]+"${PRIOR_ARGS[@]}"} \
  --time-limit-min "$(at_least $(( L_A5 - A5_RESERVE_MIN )) 1)"
case "${LAST_RC}" in
  0) mark_done 05_a5 ;;
  5) stop_session 13 "a defect in A5 (${OUT}/a5/DEFECT_a5.json): the deposit's script does not reproduce the syndrome, the decisions or the certificate of a set; nothing is claimed for that set until it is understood" ;;
  2) stop_session 10 "A5 was refused (exit code 2; ${LOGS}/05_a5.log)" ;;
  6) INCOMPLETE=1
     flag "A5: a level of the deposit's script is 'not done' (it could not run, or was cut by its time limit): read a5/a5_results.json" ;;
  *) INCOMPLETE=1
     flag "A5 ended with exit code ${LAST_RC} (124 = the step's limit; ${LOGS}/05_a5.log); passes written in the ledger before a level started stay counted" ;;
esac
for LEVEL in level0 level1 level2_fast level2_accurate; do
  case "$(json_get "${OUT}/a5/a5_results.json" calls "${LEVEL}" status)" in
    mismatch) flag "A5 ${LEVEL}: the deposit's script reports a mismatch (exit code 1), none of them a set that is not reproduced: its failing lines are in the summary" ;;
  esac
done

# ---- 06: the summary (10 minutes) --------------------------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran)"
if [ "${INCOMPLETE}" = "1" ]; then
  write_summary "THE STEPS ENDED; SOMETHING IS INCOMPLETE (read the flags)" "what was not done or not reached is counted; nothing is claimed for it"
else
  write_summary "THE STEPS ENDED" "all steps of PLAN_SESION_5.md section 1 ran"
fi
say "Nothing was shut down or deleted. The author decides what happens next (decision date 2026-11-29)."
case "${SUMMARY_RC}" in
  13) exit 13 ;;
esac
if [ "${INCOMPLETE}" = "1" ]; then exit 14; fi
case "${SUMMARY_RC}" in
  0) exit 0 ;;
  *) exit 14 ;;
esac
