#!/bin/bash
# gcp_kit/jobs/e2_equiv/job.sh -- GPU equivalence check of the E2 programs on NVIDIA L4 (preregistration Section 6.2).
# Released model A0 only; no fine-tuned model is used. Frozen programs only (eval_programs/, registered); this script
# only calls them, exactly as kaggle/notebook_e2_equiv_cpu/e2_equiv_cpu.py did on CPU, but WITH the GPU engine.
#   s1 EQUIVALENCE OF THE FAST PROGRAM (verdict 1): e2_ler_fast.py (frozen: always two worker processes, one per basis;
#      on g2-standard-8 both share the single L4) on the frozen A0 test lists
#      (seed 1101; d = 9 at p = 0.006, 0.003, 0.0015, 0.001; d = 13 at 0.003; files
#      kaggle/resultados/2026-12-01_eval_test_gpu_v4/eval_test_gpu/e2), compared bit for bit by e2_equivalence.py with
#      the frozen model-role outputs "A0copy"; the calibration rule runs inside the frozen Evaluator for every
#      (d, basis): engine 'cudnn' (not the CPU fallback), max |logit_GPU - logit_f64| < tau/4 on 2,048 shots, 0 differ.
#   s2 LONGER LIST (reported): the frozen e2_ler.py --role a0 builds the first half of seed 1101's registered list at
#      d = 9, p = 0.003 (--scale 0.5, chunk 65,536: 1,179,648 shots); e2_ler_fast.py evaluates it; both must
#      agree bit for bit.
#   s3 THE FROZEN PROGRAM ON L4 (verdict 2, required): e2_ler.py --role model on the frozen lists
#      against the T4's A0copy; if PASS, the frozen program may evaluate on L4 (on g2-standard-8 one frozen process
#      is faster than the fast program with default threads).
#   s4 THROUGHPUT PROBE (reported, not part of either verdict), all on the s2 list and each checked bit for bit
#      against it: frozen e2_ler.py --role model with 1 process and with 2 concurrent processes (aggregate shots/s);
#      e2_ler_fast.py with its threads limited to (vCPUs / 2) per worker (its default run is s2). The fast program
#      cannot run with one worker without changing frozen code; that variant is not measured.
# Every step records GPU utilisation (nvidia-smi dmon, 5 s) and CPU utilisation (/proc/stat, 5 s), so GPU- and
# CPU-bound steps can be told apart. SPOT-SAFE: the work folder lives in $CKPT_DIR (pulled back on a new attempt);
# each step's outputs are uploaded to the bucket as soon as the step ends, with a marker holding the SHA-256 of its
# outputs; a new attempt skips every step whose marker verifies.
# Output: $OUT_DIR/e2_equiv.json (p6_e2_verdict.py: verdict of the fast program, verdict of the frozen program on L4,
# throughput and utilisation).  Until the fast program PASSES, the frozen e2_ler.py is used.
# Launch (estimate ~3.5-4 h with all steps; Spot):
#   ./run_job.sh --job e2-equiv-l4 --attempt 1 --hours 4.5 --machine-type g2-standard-8 --watch
set -euo pipefail
. "$CODE_DIR/audit/gcp_kit/jobs/lib/jobs_lib.sh"

A="$CODE_DIR/audit"
EP="$A/eval_programs"; SRC="$A/release/src"; PREP="$A/data_prep"
FROZEN="$A/kaggle/resultados/2026-12-01_eval_test_gpu_v4/eval_test_gpu/e2"
W="$P6_WEIGHTS"
E="$CKPT_DIR/e2eq"; mkdir -p "$E/steps" "$E/util"     # persistent across attempts (Spot-safe)
TL="${E2EQ_TIMEOUT_S:-7200}"     # a refused calibration ends a worker; the parent would wait forever without this
NCPU="$(nproc)"
BK="$(curl -sf --max-time 5 -H 'Metadata-Flavor: Google' \
      http://metadata.google.internal/computeMetadata/v1/instance/attributes/p6-bucket || true)"

p6_log "E2 GPU equivalence on L4, job $P6_JOB attempt $P6_ATTEMPT ($NCPU vCPUs)"
p6_check_disk 15
p6_verify_inputs
p6_setup_python
p6_env_record "$OUT_DIR/env.json"
NG="$(p6_gpu_count)"
[ "$NG" -ge 2 ] || p6_log "NOTE: $NG GPU: the fast program's two workers share one L4 (the CPU equivalence test used one process per basis)"
for f in lists.json summary_A0copy.json A0copy__s1101_d9_p0.003.npz A0__s1101_d13_p0.003.npz; do
  [ -f "$FROZEN/$f" ] || p6_die "frozen test file missing: $FROZEN/$f"
done

upload() {  # copy the work folder and the outputs to the bucket now (not only every few minutes)
  [ -n "$BK" ] || return 0
  timeout 900 gcloud storage rsync -r "$E" "gs://$BK/jobs/$P6_JOB/ckpt/e2eq" --quiet || p6_log "WARNING: upload of e2eq failed"
  timeout 600 gcloud storage rsync -r "$OUT_DIR" "gs://$BK/jobs/$P6_JOB/out" --quiet || p6_log "WARNING: upload of out failed"
}
step_done() {  # step_done STEP : true if the step's marker exists and every file it lists still has its SHA-256
  local m="$E/steps/$1.done"
  [ -f "$m" ] && ( cd "$E" && grep -v '^#' "$m" | sha256sum -c --quiet - ) 2>/dev/null
}
mark_done() {  # mark_done STEP FILE...  (paths relative to $E; every file must exist)
  local s="$1"; shift
  for f in "$@"; do [ -f "$E/$f" ] || { p6_log "$s: expected output $f missing: step NOT marked done"; return 0; }; done
  { echo "# step $s done in attempt $P6_ATTEMPT $(date -u +%FT%TZ)"; ( cd "$E" && sha256sum "$@" ); } > "$E/steps/$s.done"
}
fresh() {  # fresh DIR... : a partial output of an interrupted attempt is moved aside (never mixed, never deleted)
  for d in "$@"; do [ -e "$E/$d" ] && mv "$E/$d" "$E/$d.partial_a${P6_ATTEMPT}_$(date +%s)"; done; return 0
}
UTIL_PIDS=()
util_start() {  # util_start TAG : GPU (nvidia-smi dmon) and CPU (/proc/stat) every 5 s
  local t="$1"
  nvidia-smi dmon -s um -d 5 -o T > "$E/util/${t}_gpu_dmon.txt" 2>&1 & UTIL_PIDS+=($!)
  ( prev=($(head -1 /proc/stat)); while sleep 5; do cur=($(head -1 /proc/stat))
      tot=0; for i in 1 2 3 4 5 6 7 8; do tot=$((tot + cur[i] - prev[i])); done
      idle=$(( (cur[4] + cur[5]) - (prev[4] + prev[5]) ))
      [ "$tot" -gt 0 ] && echo "$(date +%s) $(( 100 * (tot - idle) / tot ))"; prev=("${cur[@]}"); done ) \
      > "$E/util/${t}_cpu_busy_pct.txt" & UTIL_PIDS+=($!)
  date +%s > "$E/util/${t}_t0"
}
util_stop() {  # util_stop TAG
  date +%s > "$E/util/${1}_t1"
  for p in "${UTIL_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; UTIL_PIDS=()
}
run() {  # run TAG ARGS...  (frozen program, output to $E/stdout/<tag>.txt and OUT_DIR)
  local tag="$1"; shift
  mkdir -p "$E/stdout"
  set +e
  ( cd "$E" && timeout "$TL" "$P6_PY" -B -u "$@" ) > "$E/stdout/${tag}.txt" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$E/stdout/${tag}.rc"
  cp "$E/stdout/${tag}.txt" "$OUT_DIR/${tag}_stdout_a${P6_ATTEMPT}.txt"   # per-attempt copies: never overwritten
  p6_log "$tag rc=$rc"
  return 0
}
POINTS5="9:0.006,9:0.003,9:0.0015,9:0.001,13:0.003"

# s1: the fast program on the frozen lists (verdict 1)
if step_done s1; then p6_log "s1 already done in an earlier attempt: skipped"; else
  fresh fast equivalence.json; util_start s1
  run e2_fast_l4 "$EP/e2_ler_fast.py" --lists "$FROZEN/lists.json" --a0-dir "$FROZEN" --a0-label A0 \
      --src "$SRC" --prep "$PREP" --weights "$W" --label A0fastL4 --out "$E/fast" --seeds 1101 --points "$POINTS5"
  run equivalence "$EP/e2_equivalence.py" "$FROZEN" A0copy "$E/fast" A0fastL4 "$FROZEN/lists.json" "$E/equivalence.json"
  util_stop s1; mark_done s1 fast/summary_A0fastL4.json equivalence.json; upload
fi

# s2: the longer list (frozen A0 role builds it), the fast program on it
if step_done s2a; then p6_log "s2a already done: skipped"; else
  fresh big; util_start s2a
  run big_a0_frozen "$EP/e2_ler.py" --role a0 --src "$SRC" --prep "$PREP" --weights "$W" --label A0big \
      --out "$E/big" --seeds 1101 --points 9:0.003 --scale 0.5 --chunk 65536
  util_stop s2a; mark_done s2a big/lists.json big/summary_A0big.json; upload
fi
if step_done s2b; then p6_log "s2b already done: skipped"; else
  fresh bigfast big_equivalence.json; util_start s2b
  run big_fast "$EP/e2_ler_fast.py" --lists "$E/big/lists.json" --a0-dir "$E/big" --a0-label A0big \
      --src "$SRC" --prep "$PREP" --weights "$W" --label A0bigfast --out "$E/bigfast" --seeds 1101 --points 9:0.003
  run big_equivalence "$EP/e2_equivalence.py" "$E/big" A0big "$E/bigfast" A0bigfast "$E/big/lists.json" \
      "$E/big_equivalence.json"
  util_stop s2b; mark_done s2b bigfast/summary_A0bigfast.json big_equivalence.json; upload
fi

# s3: the frozen program itself on L4 against the T4 outputs (verdict 2, required)
if step_done s3; then p6_log "s3 already done: skipped"; else
  fresh frozen frozen_equivalence.json; util_start s3
  run frozen_model_l4 "$EP/e2_ler.py" --role model --lists "$FROZEN/lists.json" --src "$SRC" --prep "$PREP" \
      --weights "$W" --label A0frozenL4 --out "$E/frozen" --seeds 1101 --points "$POINTS5"
  run frozen_equivalence "$EP/e2_equivalence.py" "$FROZEN" A0copy "$E/frozen" A0frozenL4 "$FROZEN/lists.json" \
      "$E/frozen_equivalence.json"
  util_stop s3; mark_done s3 frozen/summary_A0frozenL4.json frozen_equivalence.json; upload
fi

# s4: throughput probe on the s2 list (reported only; every output checked bit for bit against A0big)
BIGL="$E/big/lists.json"
if [ "${E2EQ_PROBE:-1}" = 1 ] && [ -f "$BIGL" ]; then
  if step_done p1; then p6_log "p1 already done: skipped"; else
    fresh probe_frozen1 p1_equivalence.json; util_start p1
    run p1_frozen_1proc "$EP/e2_ler.py" --role model --lists "$BIGL" --src "$SRC" --prep "$PREP" --weights "$W" \
        --label P1 --out "$E/probe_frozen1" --seeds 1101 --points 9:0.003
    run p1_equivalence "$EP/e2_equivalence.py" "$E/big" A0big "$E/probe_frozen1" P1 "$BIGL" "$E/p1_equivalence.json"
    util_stop p1; mark_done p1 probe_frozen1/summary_P1.json p1_equivalence.json; upload
  fi
  if step_done p2; then p6_log "p2 already done: skipped"; else
    fresh probe_frozen2a probe_frozen2b p2a_equivalence.json p2b_equivalence.json; util_start p2
    run p2a_frozen_2proc "$EP/e2_ler.py" --role model --lists "$BIGL" --src "$SRC" --prep "$PREP" --weights "$W" \
        --label P2a --out "$E/probe_frozen2a" --seeds 1101 --points 9:0.003 &
    PA=$!
    run p2b_frozen_2proc "$EP/e2_ler.py" --role model --lists "$BIGL" --src "$SRC" --prep "$PREP" --weights "$W" \
        --label P2b --out "$E/probe_frozen2b" --seeds 1101 --points 9:0.003
    wait "$PA" || true
    util_stop p2
    run p2a_equivalence "$EP/e2_equivalence.py" "$E/big" A0big "$E/probe_frozen2a" P2a "$BIGL" "$E/p2a_equivalence.json"
    run p2b_equivalence "$EP/e2_equivalence.py" "$E/big" A0big "$E/probe_frozen2b" P2b "$BIGL" "$E/p2b_equivalence.json"
    mark_done p2 probe_frozen2a/summary_P2a.json probe_frozen2b/summary_P2b.json p2a_equivalence.json \
        p2b_equivalence.json; upload
  fi
  if step_done p3; then p6_log "p3 already done: skipped"; else
    fresh probe_fastT p3_equivalence.json; util_start p3
    T=$(( NCPU / 2 )); [ "$T" -ge 1 ] || T=1
    OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T \
      run p3_fast_threads "$EP/e2_ler_fast.py" --lists "$BIGL" --a0-dir "$E/big" --a0-label A0big --src "$SRC" \
        --prep "$PREP" --weights "$W" --label P3 --out "$E/probe_fastT" --seeds 1101 --points 9:0.003
    echo "$T" > "$E/util/p3_threads_per_worker"
    run p3_equivalence "$EP/e2_equivalence.py" "$E/big" A0big "$E/probe_fastT" P3 "$BIGL" "$E/p3_equivalence.json"
    util_stop p3; mark_done p3 probe_fastT/summary_P3.json p3_equivalence.json; upload
  fi
fi

# throughput and utilisation table (reported, not part of the verdicts)
"$P6_PY" - "$E" "$NCPU" > "$E/probe.json" <<'PY'
import json, os, sys
E, ncpu = sys.argv[1], int(sys.argv[2])
key = "s1101_d9_p0.003"
def jl(p):
    p = os.path.join(E, p)
    return json.load(open(p)) if os.path.exists(p) else None
def pt(summ):
    s = jl(summ)
    return (s or {}).get("points", {}).get(key)
def util(tag):
    u = os.path.join(E, "util")
    out = {}
    try:
        t0 = int(open(os.path.join(u, tag + "_t0")).read()); t1 = int(open(os.path.join(u, tag + "_t1")).read())
        out["wall_s"] = t1 - t0
    except Exception:
        pass
    try:
        v = [int(l.split()[1]) for l in open(os.path.join(u, tag + "_cpu_busy_pct.txt")) if len(l.split()) == 2]
        out["cpu_busy_pct_mean"] = round(sum(v) / len(v), 1) if v else None
    except Exception:
        pass
    try:
        sm = []
        for l in open(os.path.join(u, tag + "_gpu_dmon.txt")):
            f = l.split()
            if f and not f[0].startswith("#") and len(f) >= 4 and f[2].isdigit():
                sm.append(int(f[2]))           # dmon -s um -o T: time, gpu, sm %, mem %, ...
        out["gpu_sm_pct_mean"] = round(sum(sm) / len(sm), 1) if sm else None
    except Exception:
        pass
    return out
def same(eq):
    e = jl(eq)
    return None if e is None else e.get("identical")
rows = {}
for tag, label, summs, eqs, procs in (
        ("s2a", "frozen e2_ler.py --role a0 (builds the list), 1 process", ["big/summary_A0big.json"], [], 1),
        ("s2b", "e2_ler_fast.py, 2 workers, default threads", ["bigfast/summary_A0bigfast.json"], ["big_equivalence.json"], 2),
        ("p1", "frozen e2_ler.py --role model, 1 process", ["probe_frozen1/summary_P1.json"], ["p1_equivalence.json"], 1),
        ("p2", "frozen e2_ler.py --role model, 2 concurrent processes", ["probe_frozen2a/summary_P2a.json",
         "probe_frozen2b/summary_P2b.json"], ["p2a_equivalence.json", "p2b_equivalence.json"], 2),
        ("p3", "e2_ler_fast.py, 2 workers, threads = vCPUs/2 per worker", ["probe_fastT/summary_P3.json"],
         ["p3_equivalence.json"], 2)):
    pts = [pt(s) for s in summs]
    if not all(pts):
        rows[tag] = {"what": label, "missing": True}
        continue
    shots = sum(p["shots"] for p in pts)
    u = util(tag)
    wall = u.get("wall_s") if len(pts) > 1 else max(p["seconds"] for p in pts)
    rows[tag] = {"what": label, "processes": procs, "shots": shots, "seconds": wall,
                 "shots_per_s": round(shots / wall, 1) if wall else None,
                 "identical_to_A0big": [same(e) for e in eqs], "utilisation": u}
json.dump({"vcpus": ncpu, "list": key + " (first half of seed 1101's registered list)", "rows": rows,
           "note": "seconds = the program's own per-point seconds (1 process) or the step's wall time (2 concurrent "
                   "processes); they include start-up and calibration"}, sys.stdout, indent=1, sort_keys=True)
PY
for f in equivalence.json fast/summary_A0fastL4.json big_equivalence.json big/summary_A0big.json \
         bigfast/summary_A0bigfast.json frozen_equivalence.json frozen/summary_A0frozenL4.json probe.json; do
  [ -f "$E/$f" ] && cp "$E/$f" "$OUT_DIR/" || true
done
cp -r "$E/util" "$E/steps" "$OUT_DIR/" 2>/dev/null || true
set +e
"$P6_PY" "$P6_LIB/p6_e2_verdict.py" --equiv "$E/equivalence.json" --fast-summary "$E/fast/summary_A0fastL4.json" \
    --big-equiv "$E/big_equivalence.json" --big-a0-summary "$E/big/summary_A0big.json" \
    --big-fast-summary "$E/bigfast/summary_A0bigfast.json" --frozen-equiv "$E/frozen_equivalence.json" \
    --frozen-summary "$E/frozen/summary_A0frozenL4.json" --probe "$E/probe.json" --env "$OUT_DIR/env.json" \
    --out "$OUT_DIR/e2_equiv.json"
set -e
p6_hash_outputs
upload
p6_log "verdict file: $OUT_DIR/e2_equiv.json"
exit 0      # the job finished; the verdicts are in e2_equiv.json
