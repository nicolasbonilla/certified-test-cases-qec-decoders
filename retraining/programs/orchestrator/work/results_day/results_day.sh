#!/usr/bin/env bash
# results_day.sh -- private helper of the coordinator (not a registered tool, not part of any deposit).
# Runs the steps of paper/retraining/README.md "How to run after unblinding", in order, and stops at the first
# step that fails.  It does NOT decide to unblind: the coordinator passes the word UNBLIND as the first argument,
# and the script refuses unless every input of the registered tests is present (assemble_inputs.py plan).
#
#   bash orchestrator/work/results_day/results_day.sh UNBLIND [YYYYMMDD]
#
# Step logs go to orchestrator/work/results_day/logs/ ; lines that hold file sizes are filtered out of the copies.
set -u
ROOT="<working folder>"
cd "$ROOT" || exit 9
[ "${1:-}" = "UNBLIND" ] || { echo "REFUSED: first argument must be the word UNBLIND"; exit 2; }
DAY="${2:-$(date -u +%Y%m%d)}"
LOGS="orchestrator/work/results_day/logs"; mkdir -p "$LOGS"
MASK='s/nicolasbonil[a-z]*/<nombre>/g'
say() { echo "[$(date -u +%Y-%m-%dT%H:%MZ)] $*" | tee -a "$LOGS/steps.log"; }

# 0. every input of the registered tests present?
python -B orchestrator/tools/assemble_inputs.py plan > "$LOGS/plan.txt" 2>&1
if ! grep -q "confirmatory inputs all present: True" "$LOGS/plan.txt"; then
  say "REFUSED: the inputs of the registered tests are not all present"; grep -E "PROBLEM|NOTE|confirmatory" "$LOGS/plan.txt" | sed -E "$MASK" | cut -c1-200; exit 2
fi
if grep -q "PROBLEM" "$LOGS/plan.txt"; then say "REFUSED: the plan lists a PROBLEM"; grep "PROBLEM" "$LOGS/plan.txt" | sed -E "$MASK" | cut -c1-200; exit 2; fi

# 1. the unblinding record (date, time, ledger line count), written once
if [ ! -f orchestrator/UNBLINDED.txt ]; then
  N=$(wc -l < orchestrator/ledger.jsonl | tr -d ' ')
  NE=$(wc -l < orchestrator/eval_ledger.jsonl | tr -d ' ')
  V=$(grep -c '"verified"' orchestrator/ledger.jsonl)
  {
    echo "Unblinded on $(date -u +%Y-%m-%d) at $(date -u +%H:%M) UTC by the coordinator."
    echo "orchestrator/ledger.jsonl: $N lines (lines that hold the word \"verified\": $V); orchestrator/eval_ledger.jsonl: $NE lines."
    echo "Every training run of Sections 4-4.6 had ended and had its verified row; every input of the registered"
    echo "tests was present (orchestrator/tools/assemble_inputs.py plan). Descriptive measurements that were still"
    echo "running at this time are named in the paper as later."
  } > orchestrator/UNBLINDED.txt
  say "UNBLINDED.txt written (ledger lines: $N)"
else
  say "UNBLINDED.txt already there"
fi

# 2. fetch what is recorded but not on this disk
python -B orchestrator/tools/assemble_inputs.py fetch --execute > "$LOGS/fetch.txt" 2>&1; rc=$?
say "fetch rc=$rc"; [ $rc -eq 0 ] || { grep -v -i -E "bytes|[0-9] (k|M|G)i?B" "$LOGS/fetch.txt" | sed -E "$MASK" | tail -n 15 | cut -c1-200; exit 3; }

# 3. build and install the inputs of the tables (a new folder per try; a ledger written meanwhile -> try again)
ok=0
for t in 1 2 3 4 5; do
  OUT="runs/e2_final/${DAY}"; [ $t -gt 1 ] && OUT="runs/e2_final/${DAY}_try${t}"
  python -B orchestrator/tools/assemble_inputs.py build --out "$OUT" --allow-partial --install \
      --prefix-share 0.3 --prefix-share-source-file paper/retraining/prefix_share_source.txt > "$LOGS/build_$t.txt" 2>&1; rc=$?
  say "build try $t -> $OUT rc=$rc"
  if [ $rc -eq 0 ]; then ok=1; break; fi
  grep -E "REFUSED|PROBLEM" "$LOGS/build_$t.txt" | sed -E "$MASK" | cut -c1-240
  grep -q "a ledger changed" "$LOGS/build_$t.txt" || break
  sleep 20
done
[ $ok -eq 1 ] || exit 4

# 4. the tables
python -B paper/retraining/make_retraining_tables.py --check-inputs > "$LOGS/check_inputs.txt" 2>&1; rc=$?
say "check-inputs rc=$rc"; [ $rc -eq 0 ] || { tail -n 15 "$LOGS/check_inputs.txt" | sed -E "$MASK" | cut -c1-200; exit 5; }
python -B paper/retraining/make_retraining_tables.py > "$LOGS/tables.txt" 2>&1; rc=$?
say "tables rc=$rc"; [ $rc -eq 0 ] || { tail -n 25 "$LOGS/tables.txt" | sed -E "$MASK" | cut -c1-220; exit 6; }
python -B paper/retraining/make_supp_per_seed.py >> "$LOGS/tables.txt" 2>&1; rc=$?
say "per-seed table of the supplement rc=$rc"; [ $rc -eq 0 ] || { tail -n 5 "$LOGS/tables.txt" | cut -c1-220; exit 6; }
# 4b. the exploratory analyses decided after unblinding (deviation note of 2026-12-14): their own program and tables
python -B orchestrator/work/results_day/get_explore_pairs.py > "$LOGS/explore_pairs.txt" 2>&1; rc=$?
say "exploratory pairs: $(tail -n 1 "$LOGS/explore_pairs.txt" | sed -E "$MASK" | cut -c1-120) rc=$rc"; [ $rc -eq 0 ] || exit 6
E2DIR=$(python -B -c "import json;print(json.load(open('paper/retraining/inputs.json',encoding='utf-8'))['e2_dir'])")
python -B eval_programs_extra/explore_after_unblinding.py --dir "$E2DIR" --dir runs/e2_model/results \
    --eval-ledger orchestrator/eval_ledger.jsonl --out runs/explore/explore_after_unblinding.json > "$LOGS/explore.txt" 2>&1; rc=$?
say "exploratory analyses rc=$rc"; [ $rc -eq 0 ] || { tail -n 5 "$LOGS/explore.txt" | sed -E "$MASK" | cut -c1-220; exit 6; }
python -B paper/retraining/make_explore_tables.py >> "$LOGS/explore.txt" 2>&1; rc=$?
say "exploratory tables rc=$rc"; [ $rc -eq 0 ] || { tail -n 5 "$LOGS/explore.txt" | sed -E "$MASK" | cut -c1-220; exit 6; }

# 5. the draft
( cd paper && python -B make_v16_draft.py > "../$LOGS/draft.txt" 2>&1 \
  && pdflatex -interaction=nonstopmode -halt-on-error main_v16_draft.tex > "../$LOGS/tex1.txt" 2>&1 \
  ; bibtex main_v16_draft > "../$LOGS/bib.txt" 2>&1 \
  ; pdflatex -interaction=nonstopmode main_v16_draft.tex > "../$LOGS/tex2.txt" 2>&1 \
  ; pdflatex -interaction=nonstopmode main_v16_draft.tex > "../$LOGS/tex3.txt" 2>&1 )
say "draft: $(grep -c '^!' "$LOGS/tex3.txt") LaTeX errors; $(grep -E 'Output written' "$LOGS/tex3.txt" | sed -E 's/.*\(([0-9]+ pages).*/\1/')"
say "done: read paper/retraining/data/numbers.json and tables/*.tex"
