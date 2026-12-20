#!/usr/bin/env bash
# =============================================================================
# run_session1.sh -- the ordered steps of the FIRST session of "Idea A".
#                    CLOUD MACHINE ONLY.  Run vm/setup.sh first.
#
#   bash vm/run_session1.sh
#
# IT REFUSES TO START unless REGLAS_DE_PARADA.md (the copy that sits next to src/ and vm/)
# records the author's yes to the final text of stop rule 1: the LAST line of the "Segundo
# cambio" block must be the author's acceptance in the one form src/rules_gate.py accepts (it
# REPLACES the line that says the acceptance is pending; it carries the date of the day and
# nothing after it), and the text of the block without that line must be the text this code
# implements (its SHA-256 is pinned in src/rules_gate.py).  No environment variable replaces
# that line or that text.  The SHA-256 of the rules file and of the block are written to
# rules_gate.json and to SESSION1_SUMMARY.txt.
#
# Steps (each has its own log file, time limit and stop rule):
#   00   weight files: parse, SHA-256 against the published values, architecture
#   01   self-checks of our own pipeline (minutes; includes end-to-end checks of the
#        comparison and of the scan on synthetic data)
#   01b-c  smoke run at d = 3 with the real code and weights: reference dump and comparison.
#        It exercises the code paths of steps 02-05 in a few minutes, and a structural
#        mismatch with NVIDIA's code already stops the session here.  (01d, the d = 3 smoke
#        scan, is a fault search: it runs later, right before step 06, under the same
#        condition as step 06.)
#   02   reference dump: NVIDIA's code on 10,000 seeded shots per basis and per p (Fast,
#        d = 9), on the graphics card: double precision, and NVIDIA's deployed 16-bit
#        arithmetic with torch.compile on and off, plus NVIDIA's unmodified launcher
#   03   comparison, Fast d = 9                              -> STOP RULES 1a, 1b and 2
#   04   reference dump, Accurate at d = 13 (2,550 shots per basis and per p = 10,200)
#   05   comparison, Accurate d = 13                         -> STOP RULES 1a, 1b and 2
#   06   exhaustive single-fault scan (Fast, d = 9)          -> STOP RULE 2
#        RUN ONLY WHEN STOP RULE 1 IS PASSED FOR THE MODEL IT SEARCHES: the comparison summary
#        of step 03 (Fast, d = 9) must say "RULE 1: PASS".  For that model rule 1b INCOMPLETE
#        or NOT EVALUATED, the cap, or a comparison that did not say PASS: no fault search,
#        and the summary says why.  The other model (Accurate, steps 04-05) INCOMPLETE or NOT
#        EVALUATED does not prevent the scan of the Fast model and is reported (exit code 11);
#        the cap fired for the Accurate model: no fault search (see below)
#   07-08  optional: dump + comparison for Fast at d = 13 (DO_FAST_D13=1)
#   final  SESSION1_SUMMARY.txt
#
# What the comparison's exit code does to the session.  Stop rule 1, final text, as made
# precise on 16-11-2026: a model is searched only when THAT model has parts 1a and 1b passed;
# the other model incomplete or not evaluated does not prevent it; a real difference in either
# model stops everything.  This session searches the Fast model only.
#   1  a hard check failed: rule 1a; rule 1b outside the margin, or the 0.5 limit of the
#      calibration; a structural check; an unexpected error inside the comparison
#                                                               -> the session stops at once
#   4  stop rule 2                                              -> the session stops at once
#      (steps 03 and 05 both come before the fault scan, so a real difference in either model
#      stops the session before anything is searched)
#   5  ONLY the cap of rule 1b (more than 1 decision in 10,000 inside the margin): stop rule 1
#      is NOT passed for that model; the session still goes on to the comparison of the other
#      model (the rule has both comparisons finished); NO fault scan is run, whichever of the
#      two models the cap fired for; the session ends as "stopped" (exit 10); the author
#      decides with the numbers
#   7  rule 1b INCOMPLETE (one of NVIDIA's two modes or one unmodified run missing, too short
#      or not confirmed)
#   6  no run in NVIDIA's deployed arithmetic (rule 1b NOT EVALUATED)
#      7 and 6 mean that stop rule 1 is NOT passed for that model.
#      - Fast (step 03, the model the scan searches): no fault scan.  With 7, and with 6 when
#        REQUIRE_GPU=0, the session still goes on to the comparison of the Accurate model and
#        ends as "stopped" (exit 10); 6 stops the session at once when REQUIRE_GPU=1
#      - Accurate (step 05, not searched in this session): the session goes on; the fault
#        scan of the Fast model runs when the Fast model has rule 1 passed; the state of the
#        Accurate model is reported (flags, summary) and the session ends with exit code 11.
#        The same when the dump or the comparison of the Accurate model ends without a
#        verdict (time limit, session cap, crash, usage error) or when the model is left out
#        (DO_ACCURATE_D13=0): the Accurate model is then NOT EVALUATED
#   3  passed with flags that are information; 0 passed
#      (0 or 3 with a summary that does not say "RULE 1: PASS" counts as not passed.  For the
#      Accurate model that state is neither "incomplete" nor "not evaluated", so no fault
#      scan is run)
#
# A graphics card with CUDA compute capability below 7.5 (older than a T4; both numbers are
# compared, so 7.0 is refused) stops the session: NVIDIA's compile step does not work on it.
#
# The script NEVER shuts the machine down and NEVER deletes anything.  Whoever starts the
# machine must bound its life from outside (a maximum run time or a spending alert on a
# virtual machine; on Kaggle the run ends by itself when this script ends, and Kaggle cuts
# any run at its own limit).  Inside the script, SESSION_CAP_MIN (540 = 9 hours, never more)
# bounds the whole session: no step is started, and no step is allowed to run, past that cap.
# The cap is counted from IDEA_A_SESSION_T0 when the caller gives it (the Kaggle entry file
# gives the time at which IT started, so that the set-up is inside the 9 hours).
#
# It can be run again after an interruption: a finished step is skipped ONLY IF the code
# and the arguments of the step are unchanged (their hashes are stored next to the exit
# code in $OUT/steps/*.rc); the dump keeps finished variants, the comparison keeps its
# finished forward passes, the scan resumes from its checkpoint.  FORCE=1 reruns everything.
#
# The small results (summaries, tables, logs, hashes) are gathered into one folder, apart
# from the large outputs, by vm/collect_small_results.py (the Kaggle entry file calls it).
#
# Exit code: 0 = finished, nothing flagged; 3 = finished with flags (read the summary);
#            10 = stopped by a stop rule or by a failed step.  One of these stops: stop rule 1
#            is not passed for the Fast model (rule 1b incomplete or not evaluated, the cap,
#            or its comparison did not say PASS), or the cap fired for the Accurate model.
#            The fault scan is then not run;
#            11 = the steps ended and the fault scan of the Fast model was run, but STOP RULE 1
#            IS NOT PASSED FOR THE ACCURATE MODEL (incomplete or not evaluated): read the
#            summary; the author decides.
#
# Environment variables (all optional):
#   IDEA_A_WORK, IDEA_A_WEIGHTS, IDEA_A_OUT   folders (default $HOME/ideaA_work; on Kaggle
#                         /kaggle/working/ideaA_work unless the entry file chooses another)
#   FAST_WEIGHTS, ACCURATE_WEIGHTS    full paths of the two .safetensors files (default: the
#                         published names in $IDEA_A_WEIGHTS, else found under /kaggle/input)
#   REF_DEVICE=auto       device of the reference dumps: auto (graphics card when there is
#                         one), cuda, cpu
#   REF_VARIANTS=auto     variants of the reference dumps (auto = fp64,fp32,asshipped,asshipped_nocompile
#                         on a graphics card, fp64 without); REF_RUNNER=auto how NVIDIA's unmodified
#                         program is run (auto | launcher | inprocess | off).  Only to work around a
#                         part of NVIDIA's code that crashes in the service; rule 1b is then INCOMPLETE
#   REQUIRE_GPU           1 = stop at once when no graphics card is visible (default on
#                         Kaggle); 0 = run without: rule 1b is then not evaluated, rule 1
#                         is not passed and the fault scan is not run
#   SHOTS=10000  CALIB_SHOTS=1000      Fast, d = 9: test and calibration shots per basis and p
#   DO_ACCURATE_D13=1  ACC_SHOTS=2550  ACC_CALIB_SHOTS=500    Accurate at d = 13
#   DO_FAST_D13=0  FAST_D13_SHOTS=2550                          Fast at d = 13 (optional)
#   MIN_EXACT_SHOTS=10000 shots per model that must pass each part of rule 1 (never below 10,000)
#   PS_LIST=0.006,0.003   physical error rates
#   SMOKE=1               the d = 3 smoke run (set 0 to skip it)
#   RUNNER_TIMEOUT_MIN=12 minutes after which one run of NVIDIA's launcher is stopped and the
#                         in-process fallback is tried (steps 02, 04 and 07; the smoke step uses 12)
#   SESSION_CAP_MIN=540   cap of the whole session in minutes (values above 540 are cut to 540)
#   IDEA_A_SESSION_T0     start of the session as seconds since 1970 (default: now)
#   IDEA_A_PYTHON, IDEA_A_NVIDIA_DIR   interpreter and clone (default: what setup.sh recorded)
# =============================================================================
set -uo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AUDIT_DIR}/src"
RULES_FILE="${AUDIT_DIR}/REGLAS_DE_PARADA.md"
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
REF_DEVICE="${REF_DEVICE:-auto}"
REF_VARIANTS="${REF_VARIANTS:-auto}"
REF_RUNNER="${REF_RUNNER:-auto}"
REQUIRE_GPU="${REQUIRE_GPU:-${ON_KAGGLE}}"
WEIGHTS_DIR="${IDEA_A_WEIGHTS:-${WORK}/weights}"
OUT="${IDEA_A_OUT:-${WORK}/session1}"
LOGS="${OUT}/logs"
STEPS="${OUT}/steps"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
FAST_SIZE="1826360"
ACC_NAME="ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
ACC_SHA="a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
ACC_SIZE="3596688"

SHOTS="${SHOTS:-10000}"
CALIB_SHOTS="${CALIB_SHOTS:-1000}"
PS_LIST="${PS_LIST:-0.006,0.003}"
DO_ACCURATE_D13="${DO_ACCURATE_D13:-1}"
ACC_SHOTS="${ACC_SHOTS:-2550}"
ACC_CALIB_SHOTS="${ACC_CALIB_SHOTS:-500}"
DO_FAST_D13="${DO_FAST_D13:-0}"
FAST_D13_SHOTS="${FAST_D13_SHOTS:-2550}"
MIN_EXACT_SHOTS="${MIN_EXACT_SHOTS:-10000}"
SMOKE="${SMOKE:-1}"
FORCE="${FORCE:-0}"
SUMMARY_RESERVE_MIN=15
MIN_GPU_CAPABILITY_MAJOR=7          # REGLAS_DE_PARADA.md: a T4 or newer, compute capability 7.5 or
MIN_GPU_CAPABILITY_MINOR=5          # higher.  Both numbers are compared: 7.0 (a V100) is refused
# NVIDIA's launcher is started four times per reference dump.  A launcher that hangs is stopped
# after this many minutes, so that four hung runs still fit in the time limit of the step.
RUNNER_TIMEOUT_MIN="${RUNNER_TIMEOUT_MIN:-12}"
case "${RUNNER_TIMEOUT_MIN}" in
  ''|*[!0-9]*) RUNNER_TIMEOUT_MIN=12 ;;
esac
if [ "${RUNNER_TIMEOUT_MIN}" -lt 1 ]; then
  RUNNER_TIMEOUT_MIN=12
fi

# The cap of the whole session: 9 hours, never more (REGLAS_DE_PARADA.md), counted from the
# moment the caller says the session started (default: now).
SESSION_CAP_MIN="${SESSION_CAP_MIN:-540}"
case "${SESSION_CAP_MIN}" in
  ''|*[!0-9]*) SESSION_CAP_MIN=540 ;;
esac
CAP_NOTE=""
if [ "${SESSION_CAP_MIN}" -gt 540 ]; then
  CAP_NOTE="SESSION_CAP_MIN was set above 540; the rules let no step run past 9 hours, so 540 is used"
  SESSION_CAP_MIN=540
fi
T_NOW=$(date +%s)
T_SESSION="${IDEA_A_SESSION_T0:-${T_NOW}}"
case "${T_SESSION}" in
  ''|*[!0-9]*) T_SESSION="${T_NOW}" ;;
esac
if [ "${T_SESSION}" -gt "${T_NOW}" ] || [ "${T_SESSION}" -lt $(( T_NOW - 86400 )) ]; then
  T_SESSION="${T_NOW}"
fi

mkdir -p "${OUT}" "${LOGS}" "${STEPS}"
exec > >(tee -a "${LOGS}/session1.log") 2>&1
export PYTHONUNBUFFERED=1
LAST_RC=0
STEP_STAMP="none none"
CODE_HASH=""
CAP_FIRED=0
CAP_LABELS=""
# What the comparison of each model of the rules said about stop rule 1 in THIS run of the
# script (handle_compare reads it from compare_summary.json), and what happened to the fault scan.
# RULE1_ACC_KIND is what the gate of the fault scan needs to know about the Accurate model, which
# this session does not search (note_rule1 lists its values).
RULE1_FAST_D9="NOT EVALUATED (the comparison of step 03 has not run in this session)"
RULE1_ACC_D13="NOT EVALUATED (the comparison of step 05 has not run in this session)"
RULE1_ACC_KIND="not_evaluated"
SCAN_BLOCKED=""
OTHER_MODEL_OPEN=""
SCAN_STATE="NOT REACHED: the session ended before step 06"
GPU_TEXT="not examined"
RULES_SHA="not computed"
if [ -f "${OUT}/flags.txt" ]; then
  mv "${OUT}/flags.txt" "${OUT}/flags.previous.$(date +%s).txt"
fi
: > "${OUT}/flags.txt"

say() { echo "[session $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
flag() { echo "$*" >> "${OUT}/flags.txt"; say "FLAG: $*"; }
elapsed_min() { echo $(( ( $(date +%s) - T_SESSION ) / 60 )); }
remaining_min() { echo $(( SESSION_CAP_MIN - ( $(date +%s) - T_SESSION ) / 60 )); }
# mark_done NAME: records that the exit code of the step was accepted, together with the
# hashes of the code and of the arguments that produced it
mark_done() { echo "${LAST_RC} ${STEP_STAMP}" > "${STEPS}/$1.rc"; }
json_field() {
  "${PY}" -c 'import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2]))
except Exception:
    print("unreadable")' "$1" "$2" 2>/dev/null || echo "unreadable"
}

# run_step NAME LIMIT_MINUTES COMMAND [ARGS...]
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
    mv "${logf}" "${logf%.log}.previous.$(date +%s).log"     # keep the log of an earlier attempt
  fi
  say "START ${name} (time limit ${limit} min); log: ${logf}"
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=120 "${limit}m" "$@" > "${logf}" 2>&1
  LAST_RC=$?
  t1=$(date +%s)
  printf '%s\t%s\t%s\n' "${name}" "${LAST_RC}" "$(( t1 - t0 ))" >> "${OUT}/steps.tsv"
  say "END   ${name}: exit code ${LAST_RC} after $(( (t1 - t0) / 60 )) min $(( (t1 - t0) % 60 )) s"
  tail -n 8 "${logf}" | sed 's/^/        | /'
  return 0
}

write_summary() {
  local status="$1" reason="${2:-}"
  SUMMARY_STATUS="${status}" SUMMARY_REASON="${reason}" OUT_DIR="${OUT}" SUMMARY_GPU="${GPU_TEXT}" \
  SUMMARY_RULES_FILE="${RULES_FILE}" SUMMARY_RULES_SHA="${RULES_SHA}" SUMMARY_CAP_FIRED="${CAP_FIRED}" \
  SUMMARY_CODE_HASH="${CODE_HASH}" SUMMARY_CAP_MIN="${SESSION_CAP_MIN}" SUMMARY_ELAPSED_MIN="$(elapsed_min)" \
  SUMMARY_SCAN_STATE="${SCAN_STATE}" SUMMARY_RULE1_FAST="${RULE1_FAST_D9}" SUMMARY_RULE1_ACC="${RULE1_ACC_D13}" \
    "${PY}" - <<'PYEOF' || say "WARNING: could not write SESSION1_SUMMARY.txt"
import glob
import json
import os
import sys
import time

try:                                    # the summary may quote text that is not plain ASCII
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass
out = os.environ["OUT_DIR"]
L = []


def add(s=""):
    L.append(s)


def load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


add("IDEA A -- SESSION 1 SUMMARY")
add("written (UTC): " + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
add("status       : " + os.environ.get("SUMMARY_STATUS", "?"))
if os.environ.get("SUMMARY_REASON"):
    add("reason       : " + os.environ["SUMMARY_REASON"])
add("minutes used : %s of the %s allowed" % (os.environ.get("SUMMARY_ELAPSED_MIN"), os.environ.get("SUMMARY_CAP_MIN")))
add("graphics card: " + os.environ.get("SUMMARY_GPU", "?"))
add("code hash    : " + os.environ.get("SUMMARY_CODE_HASH", "?"))
add("")
add("STOP RULES FILE (the session starts only when it records the author's acceptance)")
gate = load(os.path.join(out, "rules_gate.json")) or {}
add("  file    : %s" % (gate.get("rules_file") or os.environ.get("SUMMARY_RULES_FILE"),))
add("  SHA-256 : %s" % (gate.get("rules_sha256") or os.environ.get("SUMMARY_RULES_SHA"),))
add("  accepted: %s" % (gate.get("accepted"),))
add("  line %s of the file, last line of the 'Segundo cambio' block: %s"
    % (gate.get("acceptance_line_number"), gate.get("acceptance_line")))
add("  date in that line: %s" % (gate.get("acceptance_date"),))
add("  text of the block without that line: SHA-256 %s; pinned in the code: %s; identical: %s"
    % (gate.get("block_text_sha256"), gate.get("pinned_block_sha256"),
       {True: "yes", False: "NO"}.get(gate.get("block_text_is_the_pinned_text"), "NOT CHECKED")))
add("")
add("STEPS (name, exit code, seconds; 124 = time limit, 125 = not started, session cap)")
try:
    with open(os.path.join(out, "steps.tsv"), "r", encoding="utf-8") as f:
        for line in f:
            add("  " + line.rstrip("\n").replace("\t", "    "))
except OSError:
    add("  (none recorded)")
add("")
add("REFERENCE DUMPS (NVIDIA's code)")
for mpath in sorted(glob.glob(os.path.join(out, "*ref_*", "MANIFEST.json"))):
    m = load(mpath) or {}
    add("  %s: device %s; cases %s" % (os.path.basename(os.path.dirname(mpath)), m.get("device"),
                                      ", ".join(m.get("cases", []))))
    add("      exact tier (double precision) complete: %s; deployed 16-bit tier: %s"
        % (m.get("exact_tier_complete"), m.get("deployed_tier")))
    for p in (m.get("problems") or [])[:30]:
        add("      problem: " + str(p))
add("")
add("COMPARISON WITH NVIDIA'S CODE (stop rules 1a, 1b and 2)")
add("  a decision = an output cell that changes the result of NVIDIA's program;")
add("  rule 1 is passed for a model only when 1a = PASS, 1b = PASS and the cap is RESPECTED")
add("  stop rule 1 in this session, Fast at d = 9     : %s" % (os.environ.get("SUMMARY_RULE1_FAST"),))
add("  stop rule 1 in this session, Accurate at d = 13: %s" % (os.environ.get("SUMMARY_RULE1_ACC"),))
for spath in sorted(glob.glob(os.path.join(out, "*compare_*", "compare_summary.json"))):
    s = load(spath) or {}
    add("  %s%s: %s (exit code %s)" % (os.path.basename(os.path.dirname(spath)),
                                       " [smoke run at d = 3: a code exercise, no stop rule is evaluated]"
                                       if s.get("smoke") else "",
                                       s.get("verdict"), s.get("exit_code")))
    if s.get("smoke"):
        sc = s.get("smoke_checks") or {}
        add("      RULE 1: %s" % (s.get("rule1"),))
        add("      what the same checks saw on the smoke shots: exact tier: %s | deployed tier: %s | cap: %s | "
            "zero syndrome: %s"
            % (sc.get("exact_tier"), sc.get("deployed_tier"), sc.get("cap"), sc.get("zero_syndrome")))
    else:
        add("      RULE 1: %s" % (s.get("rule1"),))
        add("      rule 1a (exact): %s | rule 1b (deployed 16-bit): %s | cap of rule 1b: %s | rule 2: %s"
            % (s.get("rule1a"), s.get("rule1b"), s.get("rule1b_cap"), s.get("rule2")))
    for k, v in sorted((s.get("compiled_mode") or {}).items()):
        add("      compiled mode, %s: %s"
            % (k, "; ".join("%s: %s" % kv for kv in sorted((v or {}).items()))))
    for t in (s.get("rule1b_incomplete") or [])[:20]:
        add("      rule 1b incomplete: " + str(t))
    for k, v in sorted((s.get("decisions_per_shot") or {}).items()):
        add("      %s: %s decisions per shot (%s more cells read without effect; declared in the rules: %s)"
            % (k, v.get("decisions"), v.get("read_without_effect"), v.get("declared_in_the_rules")))
    for k, v in sorted((s.get("margins") or {}).items()):
        add("      margin of rule 1b for %s: %s (largest calibration difference over all decisions: %s; limit %s)"
            % (k, v, (s.get("largest_calibration_difference") or {}).get(k), s.get("max_diff_limit")))
    for k, v in sorted((s.get("per_model") or {}).items()):
        add("      model %s: %s shots identical in the exact tier (required %s); test shots %s; "
            "logical errors: my pipeline %s, PyMatching alone %s"
            % (k, v.get("exact_shots"), s.get("min_exact_shots"), v.get("shots"),
               v.get("my_logical_errors"), v.get("baseline_logical_errors")))
        if v.get("deployed_decisions"):
            add("      model %s: decisions inside the margin: %s of %s (cap: %s); shots with at least one: %s of %s"
                % (k, v.get("in_margin_decisions"), v.get("deployed_decisions"), v.get("cap_allows"),
                   v.get("in_margin_shots"), v.get("deployed_shots")))
            add("      model %s: shots covered by NVIDIA's four runs: %s"
                % (k, ", ".join("%s=%s" % kv for kv in sorted((v.get("run_shots") or {}).items()))))
            add("      model %s: differences at cells read without effect: %s (reported; they neither count nor stop)"
                % (k, v.get("read_only_differences")))
        if v.get("weights_only_bound") is not None:
            add("      model %s: for the record, the weights-only margin of the original rule is %s; "
                "fraction of decisions inside it: %s"
                % (k, v.get("weights_only_bound"), v.get("fraction_inside_weights_only_bound")))
    if s.get("hard_failure"):
        add("      HARD FAILURE: " + str(s["hard_failure"]).splitlines()[0])
    if s.get("rule2_failure"):
        add("      RULE 2: " + str(s["rule2_failure"]).splitlines()[0])
    for t in (s.get("cap_exceeded") or [])[:10]:
        add("      cap exceeded: " + str(t))
    for t in (s.get("flags") or [])[:40]:
        add("      flag: " + str(t))
    add("      my forward pass: %s s per shot; whole comparison: %s s"
        % (s.get("seconds_per_shot_my_forward"), s.get("seconds")))
add("")
add("SINGLE-FAULT SCAN (stop rule 2 and the weight-1 result)")
add("  the rule: a model is searched only if THAT model has stop rule 1 passed (parts 1a and 1b);")
add("            the other model incomplete or not evaluated does not prevent it and is reported;")
add("            a real difference in either model stops everything")
add("  this session searches the Fast model only (step 06 at d = 9; the d = 3 smoke scan uses the same weights)")
add("  step 06 (Fast, d = 9) in this session: %s" % (os.environ.get("SUMMARY_SCAN_STATE"),))
add("  the Accurate model (d = 13) is not searched in this session; its stop rule 1 in this session: %s"
    % (os.environ.get("SUMMARY_RULE1_ACC"),))
for spath in sorted(glob.glob(os.path.join(out, "*scan_*", "*_summary.json"))):
    s = load(spath) or {}
    folder = os.path.basename(os.path.dirname(spath))
    add("  %s (%s, started %s)%s: finished=%s, stop rule 2 fired=%s, margin used for flagging=%s"
        % (s.get("tag"), folder, s.get("started_utc"),
           " [smoke run at d = 3: a code exercise below the receptive field of the model, not a result]"
           if folder.startswith("smoke") else "",
           s.get("finished"), s.get("rule2_violated"), s.get("margin")))
    for b, zr in sorted((s.get("zero_syndrome") or {}).items()):
        z = (zr or {}).get("f64") or {}
        add("      basis %s: zero syndrome: decisions equal to 1 = %s (cells read without effect equal to 1 = %s), "
            "largest decision logit = %s"
            % (b, z.get("n_decisions_on"), z.get("n_read_only_cells_on"), z.get("largest_decision_logit")))
    for b, r in sorted((s.get("bases") or {}).items()):
        add("      basis %s: %s mechanisms, %s s each; two-path check: %s; with a decision inside the margin: %s"
            % (b, r.get("num_mechanisms"), r.get("seconds_per_mechanism"),
               (r.get("two_path_check") or {}).get("mode"),
               r.get("mechanisms_with_a_decision_inside_the_margin")))
        for pk, e in sorted((r.get("per_p") or {}).items()):
            wit = [v for k, v in e.items() if k.startswith("WITNESSES_f64")]
            add("          p=%s: PyMatching alone fails on %s; pipeline fails on %s; "
                "pipeline fails where PyMatching alone succeeds: %s"
                % (pk, e.get("baseline_failures"), e.get("pipeline_failures_f64"), wit[0] if wit else "?"))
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
add("Nothing was shut down or deleted by the session script.")
text = "\n".join(L) + "\n"
with open(os.path.join(out, "SESSION1_SUMMARY.txt"), "w", encoding="utf-8") as f:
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
  # prints the path of a weight file: $WEIGHTS_DIR/NAME, else the first file of that name under /kaggle/input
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

# note_rule1 STEP_NAME TEXT KIND: remembers what the comparison of a model of the rules said
# about stop rule 1 (step 03: Fast at d = 9, the model the scan searches; step 05: Accurate at
# d = 13, which this session does not search).  KIND is kept for the Accurate model; it is what
# the gate of the fault scan needs to know about the model it does not search:
#   pass           the summary of its comparison says RULE 1: PASS
#   incomplete     rule 1b INCOMPLETE (exit code 7)
#   not_evaluated  rule 1b NOT EVALUATED (exit code 6), or no verdict at all
#   cap            only the cap of rule 1b fired (exit code 5)
#   failed         a hard check failed or stop rule 2 fired (exit code 1 or 4): the session
#                  stops at once
#   unclear        anything else (exit code 0 or 3 with a summary that does not say PASS)
# The rule lets the fault scan of the Fast model run with pass, incomplete and not_evaluated
# (the last two are reported); with any other kind nothing is searched.
note_rule1() {
  case "$1" in
    03_compare_fast_d9) RULE1_FAST_D9="$2" ;;
    05_compare_accurate_d13) RULE1_ACC_D13="$2"
                             RULE1_ACC_KIND="${3:-unclear}" ;;
  esac
}

# handle_compare LABEL STEP_NAME COMPARE_DIR: acts on the exit code of compare_reference.py.
# Stop rule 1 counts as passed for a model only when the exit code is 0 or 3 AND the summary
# file of the comparison says "RULE 1: PASS"; everything else is "not passed".
# What "not passed" means for the fault scan depends on the model (the rule is per model).  For
# the Fast model (step 03), which this session searches: no fault scan.  For the Accurate model
# (step 05), which it does not search: "incomplete" and "not evaluated" are reported and do not
# prevent the scan of the Fast model; the cap means that nothing is searched.  A failed hard
# check (exit code 1: a real difference, a structural check or an unexpected error) or stop rule
# 2 (exit code 4) stops the session at once, whichever the model.
handle_compare() {
  local label="$1" step="$2" cdir="$3" r1 r2 role open_after closed_after
  r1="$(json_field "${cdir}/compare_summary.json" rule1)"
  r2="$(json_field "${cdir}/compare_summary.json" rule2)"
  case "${LAST_RC}" in
    0|3) ;;
    *) case "${r1}" in
         PASS|unreadable|None|"") r1="NOT PASSED (the comparison ended with exit code ${LAST_RC})" ;;
       esac ;;
  esac
  # role: which comparison this is.  open_after is said when rule 1b is incomplete or not
  # evaluated for its model; closed_after when the cap fired or when exit code and summary
  # disagree.  Step 08 is an extra comparison, not one of the two the rule asks for.
  case "${step}" in
    03_compare_fast_d9)
      role="scanned"
      open_after="the fault scan of this model will not be run (the rule searches a model only when that model has rule 1 passed)"
      closed_after="${open_after}" ;;
    05_compare_accurate_d13)
      role="other"
      open_after="this session does not search this model, and the rule does not let this prevent the fault scan of the Fast model, which runs if the Fast model has rule 1 passed; reported in the summary"
      closed_after="no fault scan will be run in this session" ;;
    *)
      role="extra"
      open_after="this comparison is not one of the two that stop rule 1 asks for (information)"
      closed_after="${open_after}" ;;
  esac
  case "${LAST_RC}" in
    0|3) mark_done "${step}"
       if [ "${r1}" = "PASS" ]; then
         note_rule1 "${step}" "PASS" pass
         if [ "${LAST_RC}" = "0" ]; then
           say "comparison ${label}: its summary says RULE 1: PASS and rule 2: ${r2}; nothing flagged"
         else
           flag "comparison ${label}: its summary says RULE 1: PASS and rule 2: ${r2}, with flags that are information: see ${cdir}/compare_table.txt"
         fi
       else
         note_rule1 "${step}" "NOT PASSED (the comparison ended with exit code ${LAST_RC}, but its summary does not say PASS; it says: ${r1})" unclear
         flag "comparison ${label}: exit code ${LAST_RC}, but ${cdir}/compare_summary.json does not say RULE 1: PASS (it says: ${r1}): STOP RULE 1 IS COUNTED AS NOT PASSED for this model; ${closed_after}"
       fi ;;
    7) mark_done "${step}"
       note_rule1 "${step}" "${r1}" incomplete
       flag "comparison ${label}: RULE 1b INCOMPLETE, not passed (one of NVIDIA's two modes or one of its unmodified runs did not run, is too short or is not confirmed): STOP RULE 1 IS NOT PASSED for this model (${r1}); rule 1a passed and nothing failed; ${open_after}; see ${cdir}/compare_table.txt" ;;
    5) mark_done "${step}"
       note_rule1 "${step}" "${r1}" cap
       case "${step}" in
         03_compare_fast_d9|05_compare_accurate_d13)
           CAP_FIRED=1
           CAP_LABELS="${CAP_LABELS}${CAP_LABELS:+, }${label}" ;;
       esac
       flag "comparison ${label}: STOP RULE 1b, CAP: more than 1 decision in 10,000 is inside the margin; no hard check failed (${r1}); ${closed_after}; the author decides with the numbers (${cdir}/compare_table.txt)" ;;
    6) note_rule1 "${step}" "${r1}" not_evaluated
       if [ "${REQUIRE_GPU}" = "1" ] && [ "${role}" != "other" ]; then
         stop_session "STOP RULE 1b could not be evaluated (${label}): the dump holds no run in NVIDIA's deployed 16-bit arithmetic; rule 1a passed (${cdir}/compare_table.txt)"
       else
         mark_done "${step}"
         flag "comparison ${label}: rule 1a passed; RULE 1b NOT EVALUATED (no run in NVIDIA's deployed 16-bit arithmetic): STOP RULE 1 IS NOT PASSED for this model from this session (${r1}); ${open_after}"
       fi ;;
    4) note_rule1 "${step}" "${r1}" failed
       stop_session "STOP RULE 2 (${label}): the zero syndrome produces a correction; see ${LOGS}/${step}.log" ;;
    1) note_rule1 "${step}" "${r1}" failed
       stop_session "STOP RULE 1 (${label}): a hard check against NVIDIA's code failed; see ${LOGS}/${step}.log" ;;
    *) if [ "${role}" = "other" ]; then
         note_rule1 "${step}" "NOT EVALUATED (the comparison ended with exit code ${LAST_RC}, without a verdict)" not_evaluated
         flag "comparison ${label}: ended with exit code ${LAST_RC}, without a verdict (124 = time limit, 125 = not started because the session cap is reached, 2 = usage or input error; running this script again reuses the finished forward passes): STOP RULE 1 IS NOT EVALUATED for this model in this session, and the session has no result of stop rule 2 for it; ${open_after}; see ${LOGS}/${step}.log"
       else
         note_rule1 "${step}" "NOT EVALUATED (the comparison ended with exit code ${LAST_RC})" not_evaluated
         stop_session "comparison (${label}) ended with exit code ${LAST_RC} (124 = time limit, 125 = session cap; running this script again reuses the finished forward passes); see ${LOGS}/${step}.log"
       fi ;;
  esac
}

# check_deployed LABEL DUMP_DIR [stop|flag]: after a dump, is NVIDIA's deployed arithmetic in it?
# On a machine that must have a graphics card (REQUIRE_GPU=1), a dump without any deployed run
# stops the session (third argument "stop", the default).  With "flag" it is only flagged: used
# for the Accurate model, which this session does not search.  Its rule 1b is then NOT
# EVALUATED, and the rule does not let that prevent the fault scan of the Fast model.
check_deployed() {
  local label="$1" ddir="$2" if_absent="${3:-stop}" tier
  tier="$(json_field "${ddir}/MANIFEST.json" deployed_tier)"
  say "dump ${label}: deployed 16-bit tier: ${tier}"
  if [ "${HAS_GPU}" = "1" ] && [ "${tier}" = "absent" ] && [ "${REQUIRE_GPU}" = "1" ] && [ "${if_absent}" = "stop" ]; then
    stop_session "dump ${label}: no run of NVIDIA's deployed 16-bit arithmetic succeeded although a graphics card is present; see the problems in ${ddir}/MANIFEST.json"
  fi
  if [ "${HAS_GPU}" = "1" ] && [ "${tier}" != "complete" ]; then
    flag "dump ${label}: the deployed 16-bit tier is '${tier}' (see the problems in ${ddir}/MANIFEST.json)"
  fi
}

# -----------------------------------------------------------------------------
say "Idea A, session 1.  Output: ${OUT}"
say "machine: $(nproc) logical CPUs; $(uname -sr); Kaggle: ${ON_KAGGLE}; session cap: ${SESSION_CAP_MIN} min, of which $(elapsed_min) already used"
if [ -n "${CAP_NOTE}" ]; then say "NOTE  ${CAP_NOTE}"; fi
if command -v free >/dev/null 2>&1; then free -g || true; fi

# ---- preflight ---------------------------------------------------------------
if [ -z "${PY}" ] || [ ! -x "${PY}" ]; then
  stop_session "Python interpreter not found (${PY:-none}): run vm/setup.sh first (or set IDEA_A_PYTHON to a full path)"
fi

# The author's yes, written in the rules file that travels with the code.  Nothing else of the
# session runs before this check.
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
  stop_session "the session does not start: REGLAS_DE_PARADA.md (SHA-256 ${RULES_SHA}) does not record the author's acceptance of the text of stop rule 1 that this code implements. The last line of its 'Segundo cambio' block must be the author's acceptance in the one form src/rules_gate.py accepts (it replaces the line that says the acceptance is pending), and the block without that line must be the pinned text. What the gate expected and what it found is printed above and kept in ${LOGS}/rules_gate.log (rules_gate.py exit code ${GATE_RC})"
fi
say "stop rules file: ${RULES_FILE}; SHA-256 ${RULES_SHA}; rules_gate.py found the author's acceptance of the pinned text of stop rule 1"

case "${MIN_EXACT_SHOTS}" in
  ''|*[!0-9]*) stop_session "MIN_EXACT_SHOTS must be a whole number (got '${MIN_EXACT_SHOTS}')" ;;
esac
if [ "${MIN_EXACT_SHOTS}" -lt 10000 ]; then
  stop_session "MIN_EXACT_SHOTS=${MIN_EXACT_SHOTS}: stop rule 1 asks for at least 10,000 shots per model; a smaller number is refused"
fi

if [ ! -f "${NVIDIA_DIR}/code/evaluation/logical_error_rate.py" ] || [ ! -d "${NVIDIA_DIR}/.git" ]; then
  stop_session "NVIDIA clone not found at ${NVIDIA_DIR}: run vm/setup.sh first (or set IDEA_A_NVIDIA_DIR)"
fi
HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ]; then
  stop_session "NVIDIA clone is at ${HEAD_NOW}, expected ${NVIDIA_COMMIT}"
fi
CODE_HASH="$( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )"
if [ -z "${CODE_HASH}" ]; then
  stop_session "could not compute the hash of the audit code under ${AUDIT_DIR}"
fi

# The graphics card: its name and its CUDA compute capability (a T4 is 7.5).
GPU_LINE="$("${PY}" -c 'import torch
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    print("%d %d %s" % (int(cap[0]), int(cap[1]), torch.cuda.get_device_name(0)))
else:
    print("none")' 2>/dev/null | tail -n 1)"
HAS_GPU=0
GPU_CAP_MAJOR=0
GPU_CAP_MINOR=0
GPU_NAME="none"
case "${GPU_LINE}" in
  "") stop_session "PyTorch could not be imported by ${PY}: run vm/setup.sh first" ;;
  none) GPU_TEXT="none visible to PyTorch" ;;
  *) HAS_GPU=1
     GPU_CAP_MAJOR="${GPU_LINE%% *}"
     GPU_REST="${GPU_LINE#* }"
     GPU_CAP_MINOR="${GPU_REST%% *}"
     GPU_NAME="${GPU_REST#* }"
     GPU_TEXT="${GPU_NAME} (CUDA compute capability ${GPU_CAP_MAJOR}.${GPU_CAP_MINOR})" ;;
esac
case "${GPU_CAP_MAJOR}" in
  ''|*[!0-9]*) stop_session "could not read the compute capability of the graphics card (PyTorch printed: ${GPU_LINE})" ;;
esac
case "${GPU_CAP_MINOR}" in
  ''|*[!0-9]*) stop_session "could not read the compute capability of the graphics card (PyTorch printed: ${GPU_LINE})" ;;
esac
say "python: ${PY}; NVIDIA clone: ${NVIDIA_DIR}; code hash: ${CODE_HASH}"
say "graphics card: ${GPU_TEXT}; reference device: ${REF_DEVICE}; REQUIRE_GPU=${REQUIRE_GPU}"
GPU_TOO_OLD=0
if [ "${HAS_GPU}" = "1" ]; then
  if [ "${GPU_CAP_MAJOR}" -lt "${MIN_GPU_CAPABILITY_MAJOR}" ]; then
    GPU_TOO_OLD=1
  elif [ "${GPU_CAP_MAJOR}" -eq "${MIN_GPU_CAPABILITY_MAJOR}" ] && [ "${GPU_CAP_MINOR}" -lt "${MIN_GPU_CAPABILITY_MINOR}" ]; then
    GPU_TOO_OLD=1
  fi
fi
if [ "${GPU_TOO_OLD}" = "1" ]; then
  stop_session "the graphics card is older than a T4: ${GPU_TEXT}; the rules ask for a T4 or newer, compute capability ${MIN_GPU_CAPABILITY_MAJOR}.${MIN_GPU_CAPABILITY_MINOR} or higher. On older cards NVIDIA's compile step does not work, so stop rule 1b could not be completed. On Kaggle choose the accelerator 'GPU T4 x2'"
fi
if [ "${HAS_GPU}" != "1" ] && [ "${REQUIRE_GPU}" = "1" ]; then
  stop_session "no graphics card is visible to PyTorch. NVIDIA's deployed 16-bit arithmetic exists only on a graphics card (on Kaggle: turn the accelerator 'GPU T4 x2' on). Without it stop rule 1b cannot be checked and stop rule 1 is not passed. Set REQUIRE_GPU=0 to run the rest anyway"
fi
if [ "${HAS_GPU}" != "1" ]; then
  flag "no graphics card: stop rule 1b (NVIDIA's deployed 16-bit arithmetic) cannot be checked in this session; STOP RULE 1 IS NOT PASSED from this session"
fi
FAST="${FAST_WEIGHTS:-$(find_weight "${FAST_NAME}")}"
ACC="${ACCURATE_WEIGHTS:-$(find_weight "${ACC_NAME}")}"
if [ -z "${FAST}" ] || [ ! -f "${FAST}" ]; then
  stop_session "Fast weight file not found (looked for ${FAST_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; or set FAST_WEIGHTS)"
fi
if [ "${DO_ACCURATE_D13}" = "1" ] && { [ -z "${ACC}" ] || [ ! -f "${ACC}" ]; }; then
  stop_session "Accurate weight file not found (looked for ${ACC_NAME} in ${WEIGHTS_DIR} and under /kaggle/input; set ACCURATE_WEIGHTS, or DO_ACCURATE_D13=0 to run without the Accurate model)"
fi
FREE_KB="$(df -Pk "${OUT}" | awk 'NR==2 {print $4}')"
FREE_KB="${FREE_KB:-0}"
say "free disk space in the output folder: $(( FREE_KB / 1024 / 1024 )) GB"
if [ "${FREE_KB}" -lt 10000000 ]; then
  stop_session "less than 10 GB of free disk space in ${OUT} (df reported ${FREE_KB} KB; the large outputs of the session are expected to take about 8 GB)"
fi

# ---- 00: weight files ----------------------------------------------------------
run_step 00_weights_fast 5 "${PY}" "${SRC}/st_reader.py" "${FAST}" \
  --expect-sha256 "${FAST_SHA}" --expect-size "${FAST_SIZE}" --require-published
[ "${LAST_RC}" = "0" ] || stop_session "the Fast weight file cannot be parsed or is not the published file (${LOGS}/00_weights_fast.log)"
mark_done 00_weights_fast
run_step 00_model_fast 5 "${PY}" "${SRC}/model.py" --inspect "${FAST}" --expect-sha256 "${FAST_SHA}"
[ "${LAST_RC}" = "0" ] || stop_session "the Fast weight file does not have the expected architecture (${LOGS}/00_model_fast.log)"
mark_done 00_model_fast
if [ "${DO_ACCURATE_D13}" = "1" ]; then
  run_step 00_weights_accurate 5 "${PY}" "${SRC}/st_reader.py" "${ACC}" \
    --expect-sha256 "${ACC_SHA}" --expect-size "${ACC_SIZE}" --require-published
  [ "${LAST_RC}" = "0" ] || stop_session "the Accurate weight file cannot be parsed or is not the published file (${LOGS}/00_weights_accurate.log)"
  mark_done 00_weights_accurate
  run_step 00_model_accurate 5 "${PY}" "${SRC}/model.py" --inspect "${ACC}" --expect-sha256 "${ACC_SHA}"
  [ "${LAST_RC}" = "0" ] || stop_session "the Accurate weight file does not have the expected architecture (${LOGS}/00_model_accurate.log)"
  mark_done 00_model_accurate
fi

# ---- 01: self-checks -----------------------------------------------------------
run_step 01_selfcheck 20 "${PY}" "${SRC}/tests/run_all.py"
[ "${LAST_RC}" = "0" ] || stop_session "self-checks failed (${LOGS}/01_selfcheck.log): fix before spending more machine time"
mark_done 01_selfcheck

# ---- 01b-c: smoke run at d = 3 with the real code and weights ------------------
# (01d, the d = 3 smoke scan, is a fault search on NVIDIA's Fast weights.  The rule counts it
#  as a search: it waits for stop rule 1 of the Fast model, so it sits with step 06, further down.)
# (d = 3 is below the receptive field of both models: a code-exercise run, not a result.
#  The dump starts four launcher runs of up to 12 min each, hence the limit of 50 min.)
if [ "${SMOKE}" = "1" ]; then
  run_step 01b_smoke_dump_d3 50 "${PY}" "${SRC}/reference_dump.py" \
    --repo "${NVIDIA_DIR}" --weights "fast=${FAST}" --out "${OUT}/smoke_ref_d3" \
    --distances 3 --bases X,Z --ps "${PS_LIST}" --shots 256 --calib-shots 64 \
    --device "${REF_DEVICE}" --variants "${REF_VARIANTS}" --runner "${REF_RUNNER}" --runner-timeout-min 12 --resume
  [ "${LAST_RC}" = "0" ] || stop_session "smoke run: the reference driver failed at d=3 (exit code ${LAST_RC}); see ${LOGS}/01b_smoke_dump_d3.log"
  mark_done 01b_smoke_dump_d3
  check_deployed "smoke d=3" "${OUT}/smoke_ref_d3"
  run_step 01c_smoke_compare_d3 10 "${PY}" "${SRC}/compare_reference.py" \
    --dump "${OUT}/smoke_ref_d3" --weights "fast=${FAST}" --out "${OUT}/smoke_compare_d3" --smoke
  case "${LAST_RC}" in
    0|3) mark_done 01c_smoke_compare_d3 ;;
    1) stop_session "smoke run: a hard check against NVIDIA's code already fails at d=3 (stop rule 1a); see ${LOGS}/01c_smoke_compare_d3.log" ;;
    *) stop_session "smoke run: the comparison ended with exit code ${LAST_RC} at d=3; see ${LOGS}/01c_smoke_compare_d3.log" ;;
  esac
fi

# ---- 02: reference dump, Fast, d = 9 -------------------------------------------
run_step 02_dump_fast_d9 120 "${PY}" "${SRC}/reference_dump.py" \
  --repo "${NVIDIA_DIR}" --weights "fast=${FAST}" --out "${OUT}/ref_fast_d9" \
  --distances 9 --bases X,Z --ps "${PS_LIST}" --shots "${SHOTS}" --calib-shots "${CALIB_SHOTS}" \
  --logit-shots "${SHOTS}" \
  --device "${REF_DEVICE}" --variants "${REF_VARIANTS}" --runner "${REF_RUNNER}" \
  --runner-timeout-min "${RUNNER_TIMEOUT_MIN}" --resume
case "${LAST_RC}" in
  0) mark_done 02_dump_fast_d9 ;;
  *) stop_session "reference dump (Fast, d=9) did not complete its exact tier: exit code ${LAST_RC} (124 = time limit; running this script again keeps the finished variants); see ${LOGS}/02_dump_fast_d9.log" ;;
esac
check_deployed "Fast d=9" "${OUT}/ref_fast_d9"

# ---- 03: comparison, Fast, d = 9  (STOP RULES 1a, 1b, 2) -----------------------
run_step 03_compare_fast_d9 180 "${PY}" "${SRC}/compare_reference.py" \
  --dump "${OUT}/ref_fast_d9" --weights "fast=${FAST}" --out "${OUT}/compare_fast_d9" \
  --min-exact-shots "${MIN_EXACT_SHOTS}"
handle_compare "Fast d=9" 03_compare_fast_d9 "${OUT}/compare_fast_d9"

# ---- 04-05: Accurate at d = 13 (the only distance the rules audit for Accurate) -
# These two steps also run when stop rule 1 was not passed for the Fast model in step 03: when
# only the cap fires, the rule has the comparisons of both models finished, and the session
# does the same when rule 1b of the Fast model is incomplete (or not evaluated, REQUIRE_GPU=0).
# What they find about the Accurate model: a real difference or stop rule 2 stops the session
# (before any fault search); the cap means that nothing is searched; rule 1b incomplete or not
# evaluated, or no verdict at all, is reported and does not prevent the fault scan of the Fast
# model.
if [ "${DO_ACCURATE_D13}" = "1" ]; then
  run_step 04_dump_accurate_d13 150 "${PY}" "${SRC}/reference_dump.py" \
    --repo "${NVIDIA_DIR}" --weights "accurate=${ACC}" --out "${OUT}/ref_accurate_d13" \
    --distances 13 --bases X,Z --ps "${PS_LIST}" --shots "${ACC_SHOTS}" --calib-shots "${ACC_CALIB_SHOTS}" \
    --logit-shots "${ACC_SHOTS}" \
    --device "${REF_DEVICE}" --variants "${REF_VARIANTS}" --runner "${REF_RUNNER}" \
    --runner-timeout-min "${RUNNER_TIMEOUT_MIN}" --resume
  if [ "${LAST_RC}" != "0" ]; then
    RULE1_ACC_D13="NOT EVALUATED (the reference dump of step 04 did not complete its exact tier, exit code ${LAST_RC}; the comparison of step 05 did not run)"
    RULE1_ACC_KIND="not_evaluated"
    flag "reference dump (Accurate, d=13) did not complete its exact tier: exit code ${LAST_RC} (124 = time limit, 125 = session cap); STOP RULE 1 IS NOT EVALUATED FOR THE ACCURATE MODEL in this session, and neither is stop rule 2 for that model. The rule does not let this prevent the fault scan of the Fast model, which runs if the Fast model has rule 1 passed; see ${LOGS}/04_dump_accurate_d13.log"
  else
    mark_done 04_dump_accurate_d13
    check_deployed "Accurate d=13" "${OUT}/ref_accurate_d13" flag
    run_step 05_compare_accurate_d13 240 "${PY}" "${SRC}/compare_reference.py" \
      --dump "${OUT}/ref_accurate_d13" --weights "accurate=${ACC}" --out "${OUT}/compare_accurate_d13" \
      --min-exact-shots "${MIN_EXACT_SHOTS}"
    handle_compare "Accurate d=13" 05_compare_accurate_d13 "${OUT}/compare_accurate_d13"
  fi
else
  RULE1_ACC_D13="NOT EVALUATED (DO_ACCURATE_D13=0: the Accurate model was left out of this session)"
  RULE1_ACC_KIND="not_evaluated"
  flag "DO_ACCURATE_D13=0: stop rules 1 and 2 are not evaluated for the Accurate model in this session. The rule does not let this prevent the fault scan of the Fast model, which runs if the Fast model has rule 1 passed"
fi

# ---- 06: single-fault scan, Fast, d = 9  (STOP RULE 2) -------------------------
# The fault search.  The rule (REGLAS_DE_PARADA.md, block "Segundo cambio", as made precise on
# 16-11-2026): the fault search in a model runs only if THAT model has parts 1a and 1b passed;
# if part 1b of that model is incomplete or not evaluated, or if the cap fires, it is not
# searched.  The other model incomplete or not evaluated does not prevent the search in the
# model that passed.  A real difference in either model stops everything: handle_compare has
# then stopped the session already (exit codes 1 and 4 of steps 03 and 05 never get here).
# This session searches ONE model, Fast: step 06 at d = 9 and, before it, the d = 3 smoke scan
# on the same weights (the rule counts the smoke scan as a search).  So the gate reads:
#   - the comparison summary of step 03 (Fast, d = 9) must say "RULE 1: PASS" in this run of
#     the script; anything else: nothing is searched;
#   - Accurate PASS: the scan runs;
#   - Accurate INCOMPLETE or NOT EVALUATED (rule 1b incomplete or not evaluated, its dump or
#     its comparison without a verdict, or the model left out): the scan of the Fast model
#     runs, and the state of the Accurate model is reported (flag, summary, exit code 11);
#   - the cap of rule 1b fired for the Accurate model: nothing is searched.  The rule says
#     that when only the cap fires the fault search is not done and the author decides; of
#     the other model it exempts "incomplete" and "not evaluated", not the cap;
#   - anything else about the Accurate model (exit code 0 or 3 with a summary that does not
#     say PASS): nothing is searched, because that state is none of those the rule exempts.
# No environment variable opens this gate.
SCAN_BLOCKED=""
OTHER_MODEL_OPEN=""
if [ "${RULE1_FAST_D9}" != "PASS" ]; then
  SCAN_BLOCKED="stop rule 1 is not passed for Fast at d = 9, the model the scan searches (${RULE1_FAST_D9}); the rule searches a model only when that model has parts 1a and 1b passed"
elif [ "${RULE1_ACC_D13}" = "PASS" ]; then
  :
elif [ "${RULE1_ACC_KIND}" = "incomplete" ] || [ "${RULE1_ACC_KIND}" = "not_evaluated" ]; then
  OTHER_MODEL_OPEN="Accurate at d = 13: ${RULE1_ACC_D13}"
elif [ "${RULE1_ACC_KIND}" = "cap" ]; then
  SCAN_BLOCKED="the cap of stop rule 1b fired for the Accurate model at d = 13 (${RULE1_ACC_D13}); when the cap fires the rule runs no fault search and the author decides"
else
  SCAN_BLOCKED="what the comparison of the Accurate model at d = 13 says about stop rule 1 is neither PASS, nor incomplete, nor not evaluated (${RULE1_ACC_D13}); the rule lets the fault scan of the Fast model go on only in those three cases"
fi
if [ -n "${SCAN_BLOCKED}" ]; then
  SCAN_STATE="NOT RUN: ${SCAN_BLOCKED}. Nothing was searched"
  say "SKIP  06_scan_fast_d9 and the d = 3 smoke scan: ${SCAN_STATE}"
  printf '%s\t%s\t%s\n' "06_scan_fast_d9" "not_run_gate_of_stop_rule_1" "0" >> "${OUT}/steps.tsv"
else
  if [ -n "${OTHER_MODEL_OPEN}" ]; then
    flag "fault scan: the comparison summary of the Fast model at d = 9 says RULE 1: PASS, so the rule lets the fault scan of the Fast model run. STOP RULE 1 IS NOT PASSED FOR THE ACCURATE MODEL (${OTHER_MODEL_OPEN}). The rule does not let an incomplete or not evaluated other model prevent the search in the model that passed. The Accurate model is not searched in this session"
  else
    say "stop rule 1: the comparison summaries of both models say PASS (Fast d=9: ${RULE1_FAST_D9}; Accurate d=13: ${RULE1_ACC_D13}); the fault scan of the Fast model may run"
  fi
  if [ "${SMOKE}" = "1" ]; then
    # 01d: the smoke scan at d = 3 (below the receptive field of the model: a code exercise)
    run_step 01d_smoke_scan_d3 10 "${PY}" "${SRC}/scan_weight1.py" \
      --weights "${FAST}" --expect-sha256 "${FAST_SHA}" --d 3 --bases X,Z --ps "${PS_LIST}" \
      --out "${OUT}/smoke_scan_d3" --compare-summary "${OUT}/smoke_compare_d3/compare_summary.json" \
      --verify-injection all
    case "${LAST_RC}" in
      0|4) mark_done 01d_smoke_scan_d3 ;;     # d = 3 is below the receptive field: rule 2 is not enforced there
      125) SCAN_STATE="NOT RUN: the session cap was reached before the d = 3 smoke scan that precedes step 06 could start (code 125)"
         stop_session "the d = 3 smoke scan and the single-fault scan (Fast, d=9) were not started: the session cap is reached (code 125); running this script again starts them" ;;
      *) SCAN_STATE="NOT RUN: the d = 3 smoke scan that precedes it ended with exit code ${LAST_RC}"
         stop_session "smoke run: the scan ended with exit code ${LAST_RC} at d=3; see ${LOGS}/01d_smoke_scan_d3.log" ;;
    esac
  fi
  SCAN_STATE="STARTED, NOT FINISHED (the script was interrupted during step 06)"
  run_step 06_scan_fast_d9 240 "${PY}" "${SRC}/scan_weight1.py" \
    --weights "${FAST}" --expect-sha256 "${FAST_SHA}" --d 9 --bases X,Z --ps "${PS_LIST}" \
    --out "${OUT}/scan_fast_d9" --compare-summary "${OUT}/compare_fast_d9/compare_summary.json"
  case "${LAST_RC}" in
    0) mark_done 06_scan_fast_d9
       SCAN_STATE="RUN: finished with exit code 0, in this call of the script or in an earlier one with the same code and arguments (results below)" ;;
    4) SCAN_STATE="RUN: stopped at once by stop rule 2 (exit code 4)"
       stop_session "STOP RULE 2: with zero faults the network proposes a correction (Fast, d=9); see ${OUT}/scan_fast_d9" ;;
    125) SCAN_STATE="NOT RUN: the session cap was reached before step 06 could start (code 125)"
       stop_session "single-fault scan (Fast, d=9) was not started: the session cap is reached (code 125); running this script again starts it" ;;
    *) SCAN_STATE="STARTED, NOT FINISHED: exit code ${LAST_RC} (124 = time limit; a later call resumes from the checkpoint)"
       stop_session "single-fault scan (Fast, d=9) ended with exit code ${LAST_RC} (124 = time limit; running this script again resumes from the checkpoint)" ;;
  esac
fi

# ---- 07-08: Fast at d = 13 (optional, off by default; a comparison, not a fault search) --
# It is not one of the two comparisons of stop rule 1 and it runs after the fault scan: a hard
# failure here stops the session at that point, when step 06 has already run.
if [ "${DO_FAST_D13}" = "1" ]; then
  run_step 07_dump_fast_d13 150 "${PY}" "${SRC}/reference_dump.py" \
    --repo "${NVIDIA_DIR}" --weights "fast=${FAST}" --out "${OUT}/ref_fast_d13" \
    --distances 13 --bases X,Z --ps "${PS_LIST}" --shots "${FAST_D13_SHOTS}" --calib-shots "${ACC_CALIB_SHOTS}" \
    --logit-shots "${FAST_D13_SHOTS}" \
    --device "${REF_DEVICE}" --variants "${REF_VARIANTS}" --runner "${REF_RUNNER}" \
    --runner-timeout-min "${RUNNER_TIMEOUT_MIN}" --resume
  if [ "${LAST_RC}" != "0" ]; then
    flag "reference dump (Fast, d=13) did not complete its exact tier: exit code ${LAST_RC}; see ${LOGS}/07_dump_fast_d13.log"
  else
    mark_done 07_dump_fast_d13
    check_deployed "Fast d=13" "${OUT}/ref_fast_d13"
    run_step 08_compare_fast_d13 180 "${PY}" "${SRC}/compare_reference.py" \
      --dump "${OUT}/ref_fast_d13" --weights "fast=${FAST}" --out "${OUT}/compare_fast_d13" \
      --min-exact-shots "${MIN_EXACT_SHOTS}"
    handle_compare "Fast d=13" 08_compare_fast_d13 "${OUT}/compare_fast_d13"
  fi
fi

# ---- final summary --------------------------------------------------------------
say "end of the sequence of steps after $(elapsed_min) min (steps.tsv says which steps ran)"
NOT_PASSED_MODELS=""
if [ "${RULE1_FAST_D9}" != "PASS" ]; then
  NOT_PASSED_MODELS="Fast d=9"
fi
if [ "${RULE1_ACC_D13}" != "PASS" ]; then
  NOT_PASSED_MODELS="${NOT_PASSED_MODELS}${NOT_PASSED_MODELS:+, }Accurate d=13"
fi
RULE1_BOTH="what the comparisons of this session say about stop rule 1: Fast at d = 9: ${RULE1_FAST_D9}; Accurate at d = 13: ${RULE1_ACC_D13}"
NO_STOP_SEEN="No comparison of this session ended with a failed hard check (exit code 1) or with stop rule 2 (exit code 4): either would have stopped the session at once"
if [ -n "${SCAN_BLOCKED}" ]; then
  STOP_TITLE="STOPPED: THE FAULT SCAN WAS NOT RUN; STOP RULE 1 IS NOT PASSED FOR: ${NOT_PASSED_MODELS}"
  if [ "${CAP_FIRED}" = "1" ]; then
    STOP_TITLE="${STOP_TITLE}; THE CAP OF STOP RULE 1b FIRED FOR: ${CAP_LABELS}"
  fi
  write_summary "${STOP_TITLE}" "${RULE1_BOTH}. ${NO_STOP_SEEN}. Why the fault scan was not run: ${SCAN_BLOCKED}. The author decides with the numbers"
  say "STOP: the fault scan was not run: ${SCAN_BLOCKED}. Nothing was shut down or deleted. The author decides what happens next."
  exit 10
fi
if [ -n "${OTHER_MODEL_OPEN}" ]; then
  write_summary "ENDED WITH STOP RULE 1 NOT PASSED FOR THE ACCURATE MODEL (incomplete or not evaluated); THE FAULT SCAN OF THE FAST MODEL WAS RUN" "${RULE1_BOTH}. ${NO_STOP_SEEN}. The rule searches a model when that model has parts 1a and 1b passed, and does not let an incomplete or not evaluated other model prevent it: the Fast model was searched (step 06), the Accurate model was not. Stop rule 1 stays open for the Accurate model: the author decides with the numbers"
  say "END: stop rule 1 is not passed for the Accurate model (${OTHER_MODEL_OPEN}); the fault scan of the Fast model was run. Nothing was shut down or deleted. The author decides what happens next."
  exit 11
fi
if [ -s "${OUT}/flags.txt" ]; then
  write_summary "FINISHED WITH FLAGS" ""
  say "Nothing was shut down or deleted."
  exit 3
fi
write_summary "FINISHED" ""
say "Nothing was shut down or deleted."
exit 0
