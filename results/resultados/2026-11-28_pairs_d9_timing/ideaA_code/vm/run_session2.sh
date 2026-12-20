#!/usr/bin/env bash
# =============================================================================
# run_session2.sh -- the ordered steps of the SECOND session of "Idea A" (PLAN_SESION_2.md).
#                    CLOUD MACHINE ONLY.  Run vm/setup.sh first with IDEA_A_SETUP_PART=base (our own
#                    packages only; NVIDIA's repository is NOT cloned).
#
#   bash vm/run_session2.sh
#
# What it does: the bounded search of stop rule 3 for the Fast model at d = 9, T = 9, exactly as
# PLAN_SESION_2.md fixed it before anything of it ran (src/search_multi.py); then, ONLY IF the search
# marked at least one hit, the confirmation of the hits with NVIDIA's own module at the pinned commit,
# unmodified (the author's yes of 2026-11-17, reports/08_si_del_autor_2026-11-17.md).  When there is no
# hit, NVIDIA's repository is not even cloned in this session.
#
# IT REFUSES TO START unless REGLAS_DE_PARADA.md (the copy next to src/ and vm/) records the author's
# acceptance of stop rule 1, exactly as in session 1 (src/rules_gate.py, unchanged; no environment
# variable replaces it).  It also refuses to start without PLAN_SESION_2.md, and without the two small
# files of session 1 it relies on (session1_inputs/, their SHA-256 pinned below), and unless the
# comparison summary of session 1 says "RULE 1: PASS" for the Fast model: the rules search a model only
# when that model has parts 1a and 1b of stop rule 1 passed.  The SHA-256 of REGLAS_DE_PARADA.md and of
# PLAN_SESION_2.md are written to SESSION2_SUMMARY.txt.
#
# Steps (each has its own log file and time limit):
#   00   the Fast weight file: parse, SHA-256 against the published value, architecture
#   01   self-checks: all of session 1's and those of the search (src/tests/test_search_multi.py, at
#        d = 3 and 5, with synthetic networks); a failure stops the session here
#   02   the search (src/search_multi.py): stop rule 2 first (zero syndrome, both bases; exit 4 stops
#        everything); families A, B and C with the plan's budgets, seeds and order; my copy in double
#        precision; checkpoints; the budget guard of rule 3; then the 16-bit emulation of the hits
#        (information: confirmation step 1 of the plan) and the file of the hits' syndromes
#   only when step 02 found at least one hit:
#   03   NVIDIA's repository at the pinned commit and the packages its code needs
#        (vm/setup.sh with IDEA_A_SETUP_PART=nvidia)
#   04   NVIDIA's module on the hits' syndromes (src/reference_dump.py --shots-file): double precision,
#        its 16-bit arithmetic with and without torch.compile on the graphics card, and its unmodified
#        program twice (confirmation step 2 of the plan)
#   05   the comparison with my copy (src/confirm_hits.py)
#   final  SESSION2_SUMMARY.txt
#
# Time: SESSION_CAP_MIN (540 = 9 hours, never more) bounds every step, counted from IDEA_A_SESSION_T0
# (the Kaggle entry file gives the time at which IT started).  The search gets at most SEARCH_LIMIT_MIN
# minutes and always leaves CONFIRM_RESERVE_MIN minutes for steps 03-05 and the summary; it stops
# itself 12 minutes before its limit, writes its checkpoint and its summary.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  On a machine that keeps the
# output folder it can be run again after an interruption: a finished step is skipped only if the code
# and its arguments are unchanged; the search resumes from its checkpoint (and never evaluates more
# than the cap of rule 3 allows, counted in its ledger).  FORCE=1 reruns every step.  ON KAGGLE A NEW
# PUSH OF THE NOTEBOOK DOES NOT RESUME: it starts on an empty machine (no checkpoint, no ledger).
#
# Exit code: 0  = the search finished (every family's budget used or its candidates exhausted, or the
#                 cap of rule 3 reached), no hit, nothing flagged.  The summary says whether the cap of
#                 rule 3 was reached (then, by PLAN_SESION_2.md section 4, rule 3 stops the Fast model)
#                 or the families ended below it (the case below the cap, fixed in PLAN_SESION_2.md
#                 section 5 on 2026-11-17: the search fixed by the plan is exhausted, its unused budget is
#                 not spent later, and rule 3 stops the Fast model as in the first bullet of section 4);
#            3  = the same, with flags that are information (read the summary); among them the search's
#                 information list, when it is not empty: candidates on which PyMatching alone and the
#                 pipeline both fail, or with a decision inside the margin of rule 1b (<tag>_flagged.csv);
#            10 = stopped: a refused start, stop rule 2, a failed step, or the search did not finish;
#            11 = the search found hits and the comparison with NVIDIA's module found a real difference
#                 (rule 1), a correction on the zero syndrome (rule 2) or an inconsistency of NVIDIA's
#                 arrays: REGLAS_DE_PARADA.md, a real difference stops everything;
#            12 = the search found at least one hit (a candidate for a case); the summary says what the
#                 confirmation with NVIDIA's module found.
#
# Environment variables (all optional):
#   IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT   folders (default $HOME/ideaA_work; /kaggle/working/ideaA_work
#                         on Kaggle unless the entry file chooses another; output $IDEA_A_WORK/session2)
#   FAST_WEIGHTS          full path of the Fast .safetensors file (default: found by its published name)
#   REQUIRE_GPU           1 = stop at once when no graphics card is visible (default on Kaggle)
#   PRIOR_EVALUATIONS=24152  candidates of the Fast model counted toward rule 3 before this session, as
#                         PLAN_SESION_2.md section 5 (D1, 2026-11-17) fixes them: the 23,797 single faults
#                         of session 1 at d = 9 and the 355 of its d = 3 code exercise; the search stops
#                         when the total reaches 500,000 (it can cut at most 24,152 of the 25,000 candidates
#                         of family C, basis Z, the last in the order)
#   SEARCH_LIMIT_MIN=480  CONFIRM_RESERVE_MIN (at least the limits of steps 03 + 04 + 05 = 15 + 60 + 25
#                         = 100 min)   RUNNER_TIMEOUT_MIN=12
#   SESSION_CAP_MIN=540   IDEA_A_SESSION_T0   IDEA_A_PYTHON   IDEA_A_NVIDIA_DIR   FORCE=0
# =============================================================================
set -uo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
PLAN_FILE="${AUDIT_DIR}/PLAN_SESION_2.md"
S1_DIR="${AUDIT_DIR}/session1_inputs"
# The two small files of session 1 (kaggle/resultados/2026-11-17_154931/ideaA_results_small/work/session1/;
# their SHA-256 are those listed for them in that folder's FILES_COPIED.tsv, written on Kaggle)
S1_COMPARE="${S1_DIR}/compare_fast_d9_summary.json"
S1_COMPARE_SHA="cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433"
S1_SCAN="${S1_DIR}/fast_d9_T9_scan_summary.json"
S1_SCAN_SHA="8153a68765eef0cc20dea67d3583f30f3d9b8617ab5411642fcae02d758aaba3"
S1_MARGIN="0.014380839148401492"     # the same margin, as the fallback the plan allows (section 0: 0.01438)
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
OUT="${IDEA_A_OUT:-${WORK}/session2}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"
SEARCH_DIR="${OUT}/search_fast_d9"
SEARCH_TAG="fast_d9_T9_multi"
SEARCH_SUM="${SEARCH_DIR}/${SEARCH_TAG}_summary.json"
HITS_NPZ="${SEARCH_DIR}/${SEARCH_TAG}_hits_for_nvidia.npz"
HITS_JSON="${SEARCH_DIR}/${SEARCH_TAG}_hits_for_nvidia.json"
REF_DIR="${OUT}/ref_hits"
CONFIRM_DIR="${OUT}/confirm_hits"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
PS_LIST="0.006,0.003"                 # PLAN_SESION_2.md section 1 (search_multi.py fixes them too)

FORCE="${FORCE:-0}"
SUMMARY_RESERVE_MIN=15
MIN_GPU_CAPABILITY_MAJOR=7            # REGLAS_DE_PARADA.md: a T4 or newer, compute capability 7.5 or higher
MIN_GPU_CAPABILITY_MINOR=5
num_or() { case "$1" in ''|*[!0-9]*) echo "$2" ;; *) echo "$1" ;; esac; }
PRIOR_EVALUATIONS_RAW="${PRIOR_EVALUATIONS:-24152}"     # PLAN_SESION_2.md section 5, D1: 23,797 + 355
PRIOR_EVALUATIONS="$(num_or "${PRIOR_EVALUATIONS_RAW}" bad)"
SEARCH_LIMIT_MIN="$(num_or "${SEARCH_LIMIT_MIN:-480}" 480)"
# Time limits of the steps that run only with hits; the reserve kept for them always covers all three.
LIMIT_03_MIN=15                       # NVIDIA's repository and two or three packages (session 1: under 1 min)
LIMIT_04_MIN=60                       # NVIDIA's module on at most 2,000 distinct hits per basis (session 1: 9 min
                                      # for 10,000 shots per basis and p; each unmodified run may take up to
                                      # RUNNER_TIMEOUT_MIN = 12 min, four of them)
LIMIT_05_MIN=25                       # my copy once per basis on the distinct hits, then the comparison
CONFIRM_STEPS_MIN=$(( LIMIT_03_MIN + LIMIT_04_MIN + LIMIT_05_MIN ))
CONFIRM_RESERVE_MIN="$(num_or "${CONFIRM_RESERVE_MIN:-${CONFIRM_STEPS_MIN}}" "${CONFIRM_STEPS_MIN}")"
if [ "${CONFIRM_RESERVE_MIN}" -lt "${CONFIRM_STEPS_MIN}" ]; then CONFIRM_RESERVE_MIN="${CONFIRM_STEPS_MIN}"; fi
RUNNER_TIMEOUT_MIN="$(num_or "${RUNNER_TIMEOUT_MIN:-12}" 12)"
if [ "${RUNNER_TIMEOUT_MIN}" -lt 1 ]; then RUNNER_TIMEOUT_MIN=12; fi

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
exec > >(tee -a "${LOGS}/session2.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
STEP_STAMP="none none"
CODE_HASH=""
GPU_TEXT="not examined"
RULES_SHA="not computed"
PLAN_SHA="not computed"
S1_COMPARE_FOUND="not checked"
S1_SCAN_FOUND="not checked"
RULE1_FAST="not checked"
SEARCH_STATE="NOT REACHED: the session ended before step 02"
HITS=0
CONFIRM_STOP=0
CONFIRM_STATE="NOT RUN: the search found no hit (NVIDIA's program is run in session 2 only to confirm hits)"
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
# json_get FILE KEY [KEY ...]: a value inside a JSON file (lists are printed joined by commas)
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

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]   (as in run_session1.sh)
#   runs the command with a time limit, output to $LOGS/NAME.log, exit code in LAST_RC
#   (124 = time limit reached, 125 = not started because the session cap is reached).
#   A step whose exit code was accepted earlier WITH THE SAME CODE AND ARGUMENTS is skipped.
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

write_summary() {
  local status="$1" reason="${2:-}"
  SUMMARY_STATUS="${status}" SUMMARY_REASON="${reason}" OUT_DIR="${OUT}" SUMMARY_GPU="${GPU_TEXT}" \
  SUMMARY_RULES_FILE="${RULES_FILE}" SUMMARY_RULES_SHA="${RULES_SHA}" SUMMARY_PLAN_FILE="${PLAN_FILE}" \
  SUMMARY_PLAN_SHA="${PLAN_SHA}" SUMMARY_S1_COMPARE="${S1_COMPARE_FOUND}" SUMMARY_S1_SCAN="${S1_SCAN_FOUND}" \
  SUMMARY_RULE1_FAST="${RULE1_FAST}" SUMMARY_CODE_HASH="${CODE_HASH}" SUMMARY_CAP_MIN="${SESSION_CAP_MIN}" \
  SUMMARY_ELAPSED_MIN="$(elapsed_min)" SUMMARY_SEARCH_STATE="${SEARCH_STATE}" SUMMARY_CONFIRM_STATE="${CONFIRM_STATE}" \
  SUMMARY_NVIDIA_CLONED="${NVIDIA_CLONED}" SUMMARY_PRIOR="${PRIOR_EVALUATIONS}" SUMMARY_SEARCH_SUM="${SEARCH_SUM}" \
  SUMMARY_CONFIRM_DIR="${CONFIRM_DIR}" SUMMARY_REF_DIR="${REF_DIR}" \
    "${PY}" - <<'PYEOF' || say "WARNING: could not write SESSION2_SUMMARY.txt"
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass
E = os.environ
out = E["OUT_DIR"]
L = []


def add(s=""):
    L.append(s)


def load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


add("IDEA A -- SESSION 2 SUMMARY (PLAN_SESION_2.md: the search with 2 to 4 faults, Fast model, d = 9)")
add("written (UTC): " + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
add("status       : " + E.get("SUMMARY_STATUS", "?"))
if E.get("SUMMARY_REASON"):
    add("reason       : " + E["SUMMARY_REASON"])
add("minutes used : %s of the %s allowed" % (E.get("SUMMARY_ELAPSED_MIN"), E.get("SUMMARY_CAP_MIN")))
add("graphics card: " + E.get("SUMMARY_GPU", "?"))
add("code hash    : " + E.get("SUMMARY_CODE_HASH", "?"))
add("")
add("FILES THE SESSION RAN UNDER")
gate = load(os.path.join(out, "rules_gate.json")) or {}
add("  REGLAS_DE_PARADA.md : SHA-256 %s; accepted: %s; acceptance line %s: %s"
    % (gate.get("rules_sha256") or E.get("SUMMARY_RULES_SHA"), gate.get("accepted"), gate.get("acceptance_line_number"),
       gate.get("acceptance_line")))
add("      text of the 'Segundo cambio' block without that line: SHA-256 %s; pinned in the code: %s; identical: %s"
    % (gate.get("block_text_sha256"), gate.get("pinned_block_sha256"),
       {True: "yes", False: "NO"}.get(gate.get("block_text_is_the_pinned_text"), "NOT CHECKED")))
add("  PLAN_SESION_2.md    : SHA-256 %s" % (E.get("SUMMARY_PLAN_SHA"),))
add("  session 1, comparison summary of the Fast model: %s" % (E.get("SUMMARY_S1_COMPARE"),))
add("  session 1, single-fault scan summary: %s" % (E.get("SUMMARY_S1_SCAN"),))
add("  stop rule 1 of the Fast model, from session 1: %s" % (E.get("SUMMARY_RULE1_FAST"),))
add("  candidates counted toward rule 3 before this session (PRIOR_EVALUATIONS): %s (PLAN_SESION_2.md section 5, D1, "
    "fixes 24152: session 1's 23,797 single faults at d = 9 and the 355 of its d = 3 code exercise)"
    % (E.get("SUMMARY_PRIOR"),))
add("")
add("STEPS (name, exit code, seconds; 124 = time limit, 125 = not started, session cap)")
try:
    with open(os.path.join(out, "steps.tsv"), "r", encoding="utf-8") as f:
        for line in f:
            add("  " + line.rstrip("\n").replace("\t", "    "))
except OSError:
    add("  (none recorded)")
add("")
add("THE SEARCH (stop rules 2 and 3)")
add("  step 02: %s" % (E.get("SUMMARY_SEARCH_STATE"),))
s = load(E["SUMMARY_SEARCH_SUM"]) or {}
if s:
    add("  numbers as PLAN_SESION_2.md fixes them: %s; finished: %s; stop reason: %s; cap of rule 3 reached: %s"
        % (s.get("numbers_as_planned"), s.get("finished"), s.get("stop_reason"), s.get("cap_reached")))
    add("  readings and precisions: %s" % (s.get("readings_and_precisions"),))
    add("  margin of rule 1b: %s (%s); 16-bit emulation: %s / %s (%s)"
        % (s.get("margin"), s.get("margin_source"), s.get("lp_mode"), s.get("lp_bias"), s.get("lp_source")))
    zs = s.get("zero_syndrome")
    if isinstance(zs, dict):
        for b, z in sorted(zs.items()):
            f64 = (z or {}).get("f64") or {}
            add("  stop rule 2, basis %s: decisions equal to 1 on the zero syndrome: %s (largest decision logit %s)"
                % (b, f64.get("n_decisions_on"), f64.get("largest_decision_logit")))
    led = s.get("ledger") or {}
    add("  candidates evaluated and stored: %s; evaluations started (ledger of rule 3): %s; cap %s - prior %s"
        % (s.get("evaluated_total"), led.get("evaluations_started"), led.get("cap"), led.get("prior_evaluations")))
    add("  seconds per candidate in this run: %s" % (s.get("seconds_per_candidate_this_run"),))
    add("  family  basis  budget   evaluated  unused   how it ended")
    for f in ("A", "B", "C"):
        for b, fs in sorted(((s.get("families") or {}).get(f) or {}).items()):
            add("  %-6s  %-5s  %-7s  %-9s  %-7s  %s" % (f, b, fs.get("budget"), fs.get("evaluated"), fs.get("unused"),
                                                       fs.get("end")))
    for b, pf in sorted((s.get("path_finder") or {}).items()):
        add("  family A, basis %s: W_min %s (%s edges); path 1 is the exact path: %s; %s runs; %s distinct "
            "minimum-weight paths (%s); kept %s; dropped: %s without a mechanism, %s with a repeated edge; matcher "
            "edges without a mechanism: %s of %s"
            % (b, pf.get("w_min"), pf.get("exact_path_edges"), pf.get("path_1_is_the_exact_path"), pf.get("runs"),
               pf.get("distinct_min_paths"), pf.get("stopped_because"), pf.get("kept_paths"),
               pf.get("paths_dropped_no_mechanism"), pf.get("paths_dropped_repeated_edge"),
               pf.get("edges_without_a_mechanism"), pf.get("n_edges")))
    for b, fc in sorted(((s.get("families") or {}).get("C") or {}).items()):
        st = fc.get("stats") or {}
        add("  family C, basis %s: %s pairs share a detector; fraction evaluated %s" %
            (b, st.get("pairs_sharing_a_detector"), st.get("fraction_of_pairs_evaluated")))
    for b, r in sorted((s.get("bases") or {}).items()):
        add("  basis %s: %s candidates; HITS %s; both fail %s; with a decision inside the margin %s; largest s %s"
            % (b, r.get("evaluated"), r.get("hits_any_p"), r.get("both_fail_any_p"), r.get("inside_margin"),
               (r.get("score_s") or {}).get("max")))
        for pk, e in sorted((r.get("per_p") or {}).items()):
            add("      p=%s: PyMatching alone fails %s | pipeline fails %s | pipeline fails and PyMatching alone "
                "succeeds (HITS) %s | both fail %s"
                % (pk, e.get("pymatching_alone_failures"), e.get("pipeline_failures_f64"),
                   e.get("HITS_f64 (pipeline fails, PyMatching alone succeeds)"), e.get("both_fail_f64")))
        if r.get("emulation"):
            em = r["emulation"]
            add("      my 16-bit emulation (information) on %s candidates: decisions differ on %s; %s"
                % (em.get("candidates"), em.get("decisions_differ_from_f64"),
                   "; ".join("p=%s: emulated pipeline fails where PyMatching alone succeeds on %s (of which not a hit "
                             "in double precision: %s)"
                             % (pk, v.get("emulated_pipeline_fails_where_pymatching_alone_succeeds"),
                                v.get("of_which_not_a_hit_in_double_precision"))
                             for pk, v in sorted((em.get("per_p") or {}).items()))))
        if r.get("emulation_error"):
            add("      my 16-bit emulation FAILED (information only: the hits, the file for NVIDIA's module and the exit "
                "code of the search are not affected): %s" % (r["emulation_error"],))
        if r.get("two_path_check"):
            tp = r["two_path_check"]
            add("      two independent paths to the detection events: passed %s on %s candidates"
                % (tp.get("passed"), tp.get("checked")))
    ht = s.get("hits_total")
    add("  HITS IN ALL: %s" % ("not counted (nothing was searched, or the search was stopped before counting them)"
                               if ht is None else ht,))
    if s.get("report_shortened_by_signal"):
        add("  report of the search: %s" % (s["report_shortened_by_signal"],))
    if s.get("error"):
        add("  ERROR: %s" % (s["error"],))
else:
    add("  (no summary of the search)")
add("")
add("CONFIRMATION WITH NVIDIA'S MODULE (only when there are hits)")
add("  NVIDIA's repository cloned in this session: %s" % (E.get("SUMMARY_NVIDIA_CLONED"),))
add("  steps 03-05: %s" % (E.get("SUMMARY_CONFIRM_STATE"),))
m = load(os.path.join(E["SUMMARY_REF_DIR"], "MANIFEST.json"))
if m:
    add("  dump of the hits: device %s; exact tier complete %s; deployed 16-bit tier %s; problems %d"
        % (m.get("device"), m.get("exact_tier_complete"), m.get("deployed_tier"), len(m.get("problems") or [])))
    for p in (m.get("problems") or [])[:20]:
        add("      problem: %s" % (p,))
c = load(os.path.join(E["SUMMARY_CONFIRM_DIR"], "confirm_summary.json"))
if c:
    add("  verdict: %s" % (c.get("verdict"),))
    add("  hits examined: %s; confirmed as shipped at some p: %s"
        % (c.get("hits_examined"), c.get("hits_confirmed_as_shipped")))
    for t in (c.get("hard") or [])[:20]:
        add("      HARD: %s" % (t,))
    for t in (c.get("errors") or [])[:20]:
        add("      PROGRAM ERROR (not a difference of NVIDIA's module): %s" % (t,))
    for t in (c.get("incomplete") or [])[:20]:
        add("      incomplete: %s" % (t,))
    for b, items in sorted((c.get("hits") or {}).items()):
        for it in items[:30]:
            # YES / no / NOT DECIDED (the hit was not checked, which is not "it fails"), never a bare None
            v = it.get("confirmed_as_shipped_at_some_p")
            word = "YES" if v is True else ("no" if v is False else "NOT DECIDED")
            ne = it.get("p_not_examined_by_nvidia") or []
            mem = it.get("members")
            add("      basis %s hit %s (members %s): confirmed as shipped at some p: %s%s"
                % (b, it.get("record"), ("not given" if mem is None else mem), word,
                   ("; p not examined by NVIDIA's module: %s" % (", ".join(str(x) for x in ne),)) if ne else ""))
add("")
add("FLAGS")
try:
    with open(os.path.join(out, "flags.txt"), "r", encoding="utf-8") as f:
        flags = [line.rstrip("\n") for line in f if line.strip()]
except OSError:
    flags = []
for line in flags:
    add("  " + line)
if not flags:
    add("  (none)")
add("")
add("A hit is only a candidate for a case: rule 4 asks for the confirmation steps of the plan, section 2.")
add("Nothing was shut down or deleted by the session script.")
text = "\n".join(L) + "\n"
with open(os.path.join(out, "SESSION2_SUMMARY.txt"), "w", encoding="utf-8") as f:
    f.write(text)
print(text)
PYEOF
}

stop_session() {
  say "STOP: $*"
  echo "STOP: $*" >> "${OUT}/flags.txt"
  write_summary "STOPPED" "$*"
  say "Nothing was shut down or deleted. The coordinator decides what happens next."
  exit 10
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
say "Idea A, session 2.  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- preflight ---------------------------------------------------------------
if [ -z "${PY}" ] || [ ! -x "${PY}" ]; then
  stop_session "Python interpreter not found (${PY:-none}): run vm/setup.sh first (IDEA_A_SETUP_PART=base), or set IDEA_A_PYTHON"
fi

# The author's yes, written in the rules file that travels with the code (exactly as in session 1).
if [ ! -f "${RULES_FILE}" ]; then
  stop_session "REGLAS_DE_PARADA.md is not next to src/ and vm/ (${RULES_FILE}): the session cannot check the author's acceptance of stop rule 1 and does not start"
fi
if [ ! -f "${SRC}/rules_gate.py" ]; then
  stop_session "src/rules_gate.py is missing: the session cannot check the author's acceptance of stop rule 1 and does not start"
fi
RULES_SHA="$(sha256sum "${RULES_FILE}" | cut -d' ' -f1)"
"${PY}" "${SRC}/rules_gate.py" --rules "${RULES_FILE}" --out "${OUT}/rules_gate.json" > "${LOGS}/rules_gate.log" 2>&1
GATE_RC=$?
sed 's/^/        | /' "${LOGS}/rules_gate.log"
if [ "${GATE_RC}" != "0" ]; then
  stop_session "the session does not start: REGLAS_DE_PARADA.md (SHA-256 ${RULES_SHA}) does not record the author's acceptance of the text of stop rule 1 that this code implements (rules_gate.py exit code ${GATE_RC}; what it expected and what it found is printed above and kept in ${LOGS}/rules_gate.log)"
fi
say "stop rules file: ${RULES_FILE}; SHA-256 ${RULES_SHA}; rules_gate.py found the author's acceptance of the pinned text of stop rule 1"

# The plan of this session, and what it uses from session 1.
if [ ! -f "${PLAN_FILE}" ]; then
  stop_session "PLAN_SESION_2.md is not next to src/ and vm/ (${PLAN_FILE}): the search it fixes cannot be tied to it; the session does not start"
fi
PLAN_SHA="$(sha256sum "${PLAN_FILE}" | cut -d' ' -f1)"
say "plan of the session: ${PLAN_FILE}; SHA-256 ${PLAN_SHA}"
for pair in "${S1_COMPARE}|${S1_COMPARE_SHA}" "${S1_SCAN}|${S1_SCAN_SHA}"; do
  f="${pair%%|*}"
  want="${pair##*|}"
  if [ ! -f "${f}" ]; then
    stop_session "${f} is missing: the code dataset must carry the two small files of session 1 in session1_inputs/ (kaggle/PASOS_KAGGLE_S2.md, paso 1)"
  fi
  got="$(sha256sum "${f}" | cut -d' ' -f1)"
  if [ "${got}" != "${want}" ]; then
    stop_session "${f} has SHA-256 ${got}, not ${want} (the file written by session 1): it is not session 1's file; the session does not start"
  fi
done
S1_COMPARE_FOUND="${S1_COMPARE} (SHA-256 ${S1_COMPARE_SHA}, as written by session 1)"
S1_SCAN_FOUND="${S1_SCAN} (SHA-256 ${S1_SCAN_SHA}, as written by session 1)"
RULE1_FAST="$(json_get "${S1_COMPARE}" rule1)"
if [ "${RULE1_FAST}" != "PASS" ]; then
  stop_session "the comparison summary of session 1 says RULE 1: ${RULE1_FAST} for the Fast model; the rules search a model only when that model has parts 1a and 1b passed; nothing is searched"
fi
say "stop rule 1 of the Fast model (session 1, ${S1_COMPARE}): PASS; margin of rule 1b: $(json_get "${S1_COMPARE}" margins fast_d9_T9)"
if [ "${PRIOR_EVALUATIONS}" = "bad" ]; then
  stop_session "PRIOR_EVALUATIONS must be a whole number (got '${PRIOR_EVALUATIONS_RAW}')"
fi

CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

# The graphics card (needed only to confirm hits with NVIDIA's module; a T4 is 7.5).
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
  "") stop_session "PyTorch could not be imported by ${PY}" ;;
  none) GPU_TEXT="none visible to PyTorch" ;;
  *) HAS_GPU=1
     GPU_CAP_MAJOR="${GPU_LINE%% *}"
     GPU_REST="${GPU_LINE#* }"
     GPU_CAP_MINOR="${GPU_REST%% *}"
     GPU_NAME="${GPU_REST#* }"
     GPU_TEXT="${GPU_NAME} (CUDA compute capability ${GPU_CAP_MAJOR}.${GPU_CAP_MINOR})" ;;
esac
case "${GPU_CAP_MAJOR}${GPU_CAP_MINOR}" in
  ''|*[!0-9]*) stop_session "could not read the compute capability of the graphics card (PyTorch printed: ${GPU_LINE})" ;;
esac
GPU_TOO_OLD=0
if [ "${HAS_GPU}" = "1" ]; then
  if [ "${GPU_CAP_MAJOR}" -lt "${MIN_GPU_CAPABILITY_MAJOR}" ]; then
    GPU_TOO_OLD=1
  elif [ "${GPU_CAP_MAJOR}" -eq "${MIN_GPU_CAPABILITY_MAJOR}" ] && [ "${GPU_CAP_MINOR}" -lt "${MIN_GPU_CAPABILITY_MINOR}" ]; then
    GPU_TOO_OLD=1
  fi
fi
if [ "${GPU_TOO_OLD}" = "1" ]; then
  stop_session "the graphics card is older than a T4: ${GPU_TEXT}; the rules ask for compute capability 7.5 or higher (hits could not be confirmed in NVIDIA's deployed arithmetic)"
fi
if [ "${HAS_GPU}" != "1" ] && [ "${REQUIRE_GPU}" = "1" ]; then
  stop_session "no graphics card is visible to PyTorch: a hit could not be confirmed with NVIDIA's deployed 16-bit arithmetic in this session, as the author's yes of 2026-11-17 asks. Set REQUIRE_GPU=0 to search anyway"
fi
if [ "${HAS_GPU}" != "1" ]; then
  flag "no graphics card: if the search finds a hit, it cannot be confirmed with NVIDIA's deployed 16-bit arithmetic in this session"
fi
say "python: ${PY}; code hash: ${CODE_HASH}; graphics card: ${GPU_TEXT}; REQUIRE_GPU=${REQUIRE_GPU}"
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
  stop_session "Fast weight file not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 5000000 ]; then
  stop_session "less than 5 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB; the checkpoints of the search take about 0.3 GB, the dump of the hits a few GB at most)"
fi

# ---- 00: the weight file ----------------------------------------------------------
run_step 00_weights_fast 5 "${PY}" "${SRC}/st_reader.py" "${FAST}" \
  --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
mark_done 00_weights_fast
run_step 00_model_fast 5 "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
mark_done 00_model_fast

# ---- 01: self-checks (session 1's and the search's) ---------------------------------
run_step 01_selfcheck 30 "${PY}" "${SRC}/tests/run_all.py"
[ "${LAST_RC}" = "0" ] || stop_session "self-checks failed (${LOGS}/01_selfcheck.log): nothing is searched"
mark_done 01_selfcheck

# ---- 02: the search ---------------------------------------------------------------
SEARCH_LIMIT=$(( $(remaining_min) - SUMMARY_RESERVE_MIN - CONFIRM_RESERVE_MIN ))
if [ "${SEARCH_LIMIT}" -gt "${SEARCH_LIMIT_MIN}" ]; then
  SEARCH_LIMIT="${SEARCH_LIMIT_MIN}"
fi
if [ "${SEARCH_LIMIT}" -lt 30 ]; then
  SEARCH_STATE="NOT RUN: only ${SEARCH_LIMIT} min were left for it"
  stop_session "not enough time left for the search (${SEARCH_LIMIT} min after the reserves of ${CONFIRM_RESERVE_MIN} + ${SUMMARY_RESERVE_MIN} min)"
fi
SOFT_LIMIT=$(( SEARCH_LIMIT - 12 ))
say "the search may run ${SEARCH_LIMIT} min; it stops itself after ${SOFT_LIMIT} min if it has not finished"
SEARCH_STATE="STARTED, NOT FINISHED (the script was interrupted during step 02)"
run_step 02_search_fast_d9 "${SEARCH_LIMIT}" "${PY}" "${SRC}/search_multi.py" \
  --weights "${FAST}" --expect-sha256 "${FAST_SHA}" --out "${SEARCH_DIR}" --tag "${SEARCH_TAG}" \
  --compare-summary "${S1_COMPARE}" --session1-scan-summary "${S1_SCAN}" --margin "${S1_MARGIN}" \
  --time-limit-min "${SOFT_LIMIT}" --prior-evaluations "${PRIOR_EVALUATIONS}"
HITS_TOTAL="$(json_get "${SEARCH_SUM}" hits_total)"
FINISHED="$(json_get "${SEARCH_SUM}" finished)"
case "${LAST_RC}" in
  0) mark_done 02_search_fast_d9
     SEARCH_STATE="FINISHED: no hit (every family's budget used or its candidates exhausted, or the cap of rule 3 reached)" ;;
  8) mark_done 02_search_fast_d9
     HITS=1
     SEARCH_STATE="HITS FOUND: ${HITS_TOTAL} (the search finished: ${FINISHED}); each is only a candidate for a case"
     flag "the search found ${HITS_TOTAL} hit(s): the pipeline fails where PyMatching alone succeeds, in my copy in double precision; they go to the confirmation" ;;
  6) if [ "${ON_KAGGLE}" = "1" ]; then
       SEARCH_STATE="NOT FINISHED: stopped by its time limit or a signal, no hit so far. ON KAGGLE IT CANNOT BE RESUMED BY PUSHING THE NOTEBOOK AGAIN: a new run starts on an empty machine, without this checkpoint and without this ledger of rule 3, and would evaluate every candidate again. The checkpoint and the ledger are only in this run's output (ideaA_large_outputs/search_fast_d9.tar). Do not push again: the author decides; a resume path must be written and reviewed first"
     else
       SEARCH_STATE="NOT FINISHED: stopped by its time limit or a signal, no hit so far; running this script again with the same output folder resumes from the checkpoint"
     fi
     stop_session "the search did not finish within the time of this session (no hit so far); see ${SEARCH_SUM}" ;;
  4) SEARCH_STATE="RUN: stopped at once by stop rule 2 (exit code 4); nothing was searched"
     stop_session "STOP RULE 2: with zero faults the network proposes a correction (Fast, d=9); see ${SEARCH_SUM}" ;;
  125) SEARCH_STATE="NOT RUN: the session cap was reached before step 02 could start (code 125)"
       stop_session "the search was not started: the session cap is reached" ;;
  *) case "${HITS_TOTAL}" in
       ''|*[!0-9]*) HITS_NOTE="hits: not counted" ;;
       *) HITS_NOTE="hits counted before the report of the search: ${HITS_TOTAL}" ;;
     esac
     SEARCH_STATE="ENDED WITH EXIT CODE ${LAST_RC} (124 = time limit, 2 = refused start or usage, 1 = error); ${HITS_NOTE}; nothing was sent to NVIDIA's module"
     if [ "${ON_KAGGLE}" = "1" ] && [ -f "${SEARCH_DIR}/${SEARCH_TAG}_rule3_ledger.json" ]; then
       SEARCH_STATE="${SEARCH_STATE}. On Kaggle a new push would NOT resume (empty machine, new ledger of rule 3): do not push again; the author decides"
     fi
     stop_session "the search ended with exit code ${LAST_RC}; see ${LOGS}/02_search_fast_d9.log and ${SEARCH_SUM}" ;;
esac

# The search's information list (round 3, R2-R2-r2-3): candidates on which PyMatching alone and the
# pipeline both fail, and candidates with a decision inside the margin of rule 1b.  They are not hits,
# but the search lists them in <tag>_flagged.csv, so the session says so (exit 3 "with flags", never
# "nothing flagged").
INFO_BOTH=0
INFO_INSIDE=0
INFO_UNREAD=""
for B in X Z; do
  v="$(json_get "${SEARCH_SUM}" bases "${B}" both_fail_any_p)"
  case "${v}" in ''|*[!0-9]*) INFO_UNREAD="${INFO_UNREAD} ${B}:both_fail_any_p=${v}" ;; *) INFO_BOTH=$(( INFO_BOTH + v )) ;; esac
  v="$(json_get "${SEARCH_SUM}" bases "${B}" inside_margin)"
  case "${v}" in ''|*[!0-9]*) INFO_UNREAD="${INFO_UNREAD} ${B}:inside_margin=${v}" ;; *) INFO_INSIDE=$(( INFO_INSIDE + v )) ;; esac
done
if [ -n "${INFO_UNREAD}" ]; then
  flag "the summary of the search does not give the counts of its information list (${INFO_UNREAD# }); read ${SEARCH_DIR}/${SEARCH_TAG}_flagged.csv"
fi
if [ "${INFO_BOTH}" -gt 0 ] || [ "${INFO_INSIDE}" -gt 0 ]; then
  flag "information, not hits: the search listed ${INFO_BOTH} candidate(s) on which PyMatching alone and the pipeline both fail at some p, and ${INFO_INSIDE} with a decision inside the margin of rule 1b (the two lists may overlap, and may include hits; ${SEARCH_DIR}/${SEARCH_TAG}_flagged.csv)"
fi

# ---- 03-05: only when the search found at least one hit ------------------------------
if [ "${HITS}" = "1" ]; then
  CONFIRM_STATE="STARTED, NOT FINISHED"
  if [ ! -f "${HITS_NPZ}" ]; then
    CONFIRM_STATE="NOT RUN: the search wrote no file of the hits' syndromes (${HITS_NPZ})"
    flag "${CONFIRM_STATE}"
  elif [ "${HAS_GPU}" != "1" ]; then
    CONFIRM_STATE="NOT RUN: no graphics card in this session (NVIDIA's deployed arithmetic exists only there)"
    flag "${CONFIRM_STATE}"
  else
    run_step 03_setup_nvidia "${LIMIT_03_MIN}" env IDEA_A_SETUP_PART=nvidia IDEA_A_SETUP_MODE="${IDEA_A_SETUP_MODE:-auto}" \
      IDEA_A_WORK="${WORK}" IDEA_A_PYTHON="${PY}" bash "${AUDIT_DIR}/vm/setup.sh"
    HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD 2>/dev/null || echo none)"
    if [ "${LAST_RC}" != "0" ] || [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ]; then
      [ -d "${NVIDIA_DIR}/.git" ] && NVIDIA_CLONED="yes (but the set-up failed or the commit is ${HEAD_NOW})"
      CONFIRM_STATE="NOT RUN: NVIDIA's code could not be prepared (set-up exit code ${LAST_RC}; clone at ${HEAD_NOW}, expected ${NVIDIA_COMMIT}); see ${LOGS}/03_setup_nvidia.log"
      flag "${CONFIRM_STATE}"
    else
      mark_done 03_setup_nvidia
      NVIDIA_CLONED="yes, at the pinned commit ${NVIDIA_COMMIT}, because the search found hits"
      N_ROWS="$(json_get "${SEARCH_SUM}" nvidia_shots n_rows)"
      HIT_BASES="$(json_get "${SEARCH_SUM}" nvidia_shots bases)"
      case "${N_ROWS}" in
        ''|*[!0-9]*) N_ROWS="" ;;
      esac
      if [ -z "${N_ROWS}" ] || [ -z "${HIT_BASES}" ] || [ "${HIT_BASES}" = "None" ] || [ "${HIT_BASES}" = "unreadable" ]; then
        CONFIRM_STATE="NOT RUN: the summary of the search does not give the rows and bases of the hits' file"
        flag "${CONFIRM_STATE}"
      else
        run_step 04_dump_hits "${LIMIT_04_MIN}" "${PY}" "${SRC}/reference_dump.py" \
          --repo "${NVIDIA_DIR}" --weights "fast=${FAST}" --out "${REF_DIR}" \
          --distances 9 --bases "${HIT_BASES}" --ps "${PS_LIST}" --shots "${N_ROWS}" --calib-shots 0 \
          --logit-shots "${N_ROWS}" --shots-file "${HITS_NPZ}" --device auto \
          --variants fp64,asshipped,asshipped_nocompile --runner auto \
          --runner-timeout-min "${RUNNER_TIMEOUT_MIN}" --resume
        DUMP_RC="${LAST_RC}"
        if [ "${DUMP_RC}" = "0" ]; then
          mark_done 04_dump_hits
        else
          flag "NVIDIA's module on the hits (step 04) ended with exit code ${DUMP_RC} (2 = something is missing, see ${REF_DIR}/MANIFEST.json; 124 = time limit); the comparison runs on what is there"
        fi
        TIER="$(json_get "${REF_DIR}/MANIFEST.json" deployed_tier)"
        if [ "${TIER}" != "complete" ]; then
          flag "NVIDIA's module on the hits: the deployed 16-bit tier is '${TIER}' (see the problems in ${REF_DIR}/MANIFEST.json)"
        fi
        if [ -f "${REF_DIR}/MANIFEST.json" ]; then
          run_step 05_confirm_hits "${LIMIT_05_MIN}" "${PY}" "${SRC}/confirm_hits.py" \
            --dump "${REF_DIR}" --hits-npz "${HITS_NPZ}" --hits-json "${HITS_JSON}" \
            --weights "${FAST}" --expect-sha256 "${FAST_SHA}" --out "${CONFIRM_DIR}" \
            --compare-summary "${S1_COMPARE}" --margin "${S1_MARGIN}" --ps "${PS_LIST}"
          VERDICT="$(json_get "${CONFIRM_DIR}/confirm_summary.json" verdict)"
          case "${LAST_RC}" in
            30) mark_done 05_confirm_hits
                CONFIRM_STATE="DONE: AT LEAST ONE HIT HOLDS IN ALL FOUR OF NVIDIA'S AS-SHIPPED RUNS (${VERDICT})"
                flag "confirmation: at least one hit holds in NVIDIA's own module as shipped (16 bits, both modes, and its unmodified program twice); rule 4 still asks for steps 3 and 4 of the plan" ;;
            0) mark_done 05_confirm_hits
               if [ "${DUMP_RC}" = "0" ]; then
                 CONFIRM_STATE="DONE: no hit holds in NVIDIA's as-shipped runs (${VERDICT})"
               else
                 # step 04 did not end normally: not every p may have been run by NVIDIA's module, so
                 # "no hit holds" is not a conclusion (round 3, R2-R2-r2-1)
                 CONFIRM_STATE="INCOMPLETE: step 04 ended with exit code ${DUMP_RC}, so NVIDIA's module may not have run every p or every run (see ${REF_DIR}/MANIFEST.json); 'no hit holds' is not a conclusion (${VERDICT})"
                 flag "confirmation incomplete: ${CONFIRM_STATE}"
               fi ;;
            7) mark_done 05_confirm_hits
               CONFIRM_STATE="INCOMPLETE: a run of NVIDIA's, or every run at a p of the search, is missing or not as shipped (${VERDICT})"
               flag "confirmation incomplete: ${VERDICT}" ;;
            1) CONFIRM_STATE="STOP: A REAL DIFFERENCE (RULE 1), A CORRECTION ON THE ZERO SYNDROME (RULE 2) OR AN INCONSISTENCY OF NVIDIA'S ARRAYS ON THE HITS (${VERDICT}); REGLAS_DE_PARADA.md: a real difference stops everything; read the HARD lines"
               CONFIRM_STOP=1
               flag "confirmation: ${CONFIRM_STATE}; see ${CONFIRM_DIR}/confirm_table.txt" ;;
            9) CONFIRM_STATE="INCOMPLETE: the comparison could not be completed because of a program error, NOT a difference of NVIDIA's module (${VERDICT}); see ${LOGS}/05_confirm_hits.log"
               flag "confirmation: ${CONFIRM_STATE}" ;;
            *) CONFIRM_STATE="ENDED WITH EXIT CODE ${LAST_RC}; see ${LOGS}/05_confirm_hits.log"
               flag "confirmation: ${CONFIRM_STATE}" ;;
          esac
        else
          CONFIRM_STATE="NOT RUN: NVIDIA's module left no dump of the hits (step 04 exit code ${DUMP_RC})"
          flag "${CONFIRM_STATE}"
        fi
      fi
    fi
  fi
fi

# ---- final summary ----------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran)"
if [ "${HITS}" = "1" ] && [ "${CONFIRM_STOP}" = "1" ]; then
  write_summary "STOPPED BY THE CONFIRMATION: THE SEARCH FOUND ${HITS_TOTAL} HIT(S); ${CONFIRM_STATE}" "REGLAS_DE_PARADA.md: a real difference on NVIDIA's module (rule 1) or a correction on the zero syndrome (rule 2) stops everything; the author decides with the HARD lines in front of him"
  say "Nothing was shut down or deleted. The author decides what happens next."
  exit 11
fi
if [ "${HITS}" = "1" ]; then
  write_summary "THE SEARCH FOUND ${HITS_TOTAL} HIT(S); CONFIRMATION: ${CONFIRM_STATE}" "each hit is only a candidate for a case; the author decides with the numbers (decision date 2026-11-29)"
  say "Nothing was shut down or deleted. The author decides what happens next."
  exit 12
fi
# No hit.  Which conclusion of PLAN_SESION_2.md section 4 applies depends on whether the cap was reached.
CAP_REACHED="$(json_get "${SEARCH_SUM}" cap_reached)"
EVAL_TOTAL="$(json_get "${SEARCH_SUM}" evaluated_total)"
LEDGER_STARTED="$(json_get "${SEARCH_SUM}" ledger evaluations_started)"
if [ "${CAP_REACHED}" = "True" ]; then
  END_REASON="PLAN_SESION_2.md section 4: the cap of rule 3 was reached (ledger: ${LEDGER_STARTED} evaluations started in this search + ${PRIOR_EVALUATIONS} counted before it = 500,000) with no hit: the Fast search is exhausted at weights 2-4 within the cap; rule 3 stops the Fast model; session 3 (Accurate) still runs"
else
  END_REASON="the plan's families ended with ${EVAL_TOTAL} candidates evaluated (ledger of rule 3: ${LEDGER_STARTED} started in this search + ${PRIOR_EVALUATIONS} counted before it, of 500,000) and no hit; budget a family did not use is not moved (PLAN_SESION_2.md section 1); the cap of rule 3 was NOT reached; PLAN_SESION_2.md section 5 (2026-11-17), the case below the cap of section 4: the search fixed by the plan is exhausted, its unused budget is not spent later (a family chosen after looking at results is not allowed, section 3), and rule 3 stops the Fast model as in the first bullet of section 4; session 3 (Accurate) still runs"
fi
if [ -s "${OUT}/flags.txt" ]; then
  write_summary "FINISHED WITH FLAGS: THE SEARCH FINISHED WITHOUT ANY HIT" "${END_REASON}"
  say "Nothing was shut down or deleted."
  exit 3
fi
write_summary "FINISHED: THE SEARCH FINISHED WITHOUT ANY HIT" "${END_REASON}"
say "Nothing was shut down or deleted."
exit 0
