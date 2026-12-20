#!/bin/bash
# gcp_kit/jobs/ws2shared_smoke/job.sh -- patch P7 on Google Cloud: the study's world size 2 as TWO RANKS SHARING ONE L4
# (gloo backend), on a 1-GPU VM (g2-standard-8; preregistration Section 8.3).  Released model only; models discarded.
#   (b) THE RESUME GATE in this configuration (the Google Cloud study venue): gcp_kit/jobs/resume_test/job.sh with
#       P6_SHARED_GPU=1 (A uninterrupted, A2 uninterrupted, B SIGKILLed at about 1/3 and 2/3, each >= 5 update attempts
#       after the last checkpoint, and resumed), arm A3, seed 1100, f = 5 %, WS2_UPDATES (36) update attempts, a
#       checkpoint every WS2_EVERY (7) (kills after the checkpoints at 7 and 21); a PASS writes gs://<bucket>/gate/RESUME_GATE_PASS_shared.json;
#   (a) the data streams: run A's batch hashes of rank 0 and rank 1 must equal those of the generators built for
#       logical ranks 0 and 1 and called directly (p6_stream_ref.py: the batches a true two-GPU run draws), and the two
#       ranks must differ (first WS2_HASH_STEPS = 8 of the 20 steps every run records); plus samples/s of run A and
#       the peak GPU memory of each process.
# Output: $OUT_DIR/ws2shared_smoke.json, verdict PASS only if (a) and (b) pass.  Estimated 30-35 min (not measured):
#   ./run_job.sh --job ws2shared-smoke-1 --attempt 1 --hours 0.75 --machine-type g2-standard-8 --watch
set -euo pipefail
. "$CODE_DIR/audit/gcp_kit/jobs/lib/jobs_lib.sh"
p6_trap_errors

export P6_SHARED_GPU=1
K="${WS2_HASH_STEPS:-8}"
export RT_ARM=A3 RT_SEED=1100 RT_FRAC=0.05
export RT_UPDATES="${WS2_UPDATES:-36}" RT_EVERY="${WS2_EVERY:-7}"
GATE_OUT="$OUT_DIR/resume_gate"; mkdir -p "$GATE_OUT"
p6_log "ws2shared smoke $P6_JOB attempt $P6_ATTEMPT: 2 ranks on $(p6_gpu_count) GPU(s), gloo; $RT_UPDATES updates"

# GPU memory of every process, sampled every 2 s while the gate runs
( while true; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | sed "s/^/$(date +%s),/" >> "$OUT_DIR/gpu_memory_samples.csv"; sleep 2; done ) &
SAMPLER=$!

# (b) the resume gate, unchanged program, shared-GPU configuration
set +e
OUT_DIR="$GATE_OUT" bash "$CODE_DIR/audit/gcp_kit/jobs/resume_test/job.sh"
GATE_RC=$?
set -e
[ "$GATE_RC" = 0 ] || p6_log "resume gate job exit code $GATE_RC (its ERROR line above; run logs in $GATE_OUT/run_*)"
kill "$SAMPLER" 2>/dev/null || true

# (a) reference streams from the same patched repository and pool
p6_setup_python
RT="$P6_WORK/rt_a${P6_ATTEMPT}"
[ -d "$RT/repo" ] || p6_die "the gate did not prepare its repository ($RT/repo)"
mkdir -p "$OUT_DIR/stream_ref_out"      # the batch hasher writes into this folder
set +e
( cd "$RT/repo" && env PREDECODER_BASE_SEED="$RT_SEED" P6_NOISE=mix P6_VAL_NOISE=config P6_FIXED_NPZ="$RT/pool.npz" \
    P6_FIXED_FRAC="$RT_FRAC" P6_DATA_PREP="$P6_DATA_PREP" P6_OUT_DIR="$OUT_DIR/stream_ref_out" \
    PYTHONPATH="$P6_LIB:$P6_DATA_PREP" "$P6_PY" -B "$P6_LIB/p6_stream_ref.py" --repo "$RT/repo" --steps "$K" \
    --out "$OUT_DIR/stream_ref.json" ) > "$OUT_DIR/stream_ref_stdout.txt" 2>&1
REF_RC=$?
set -e
p6_log "gate rc=$GATE_RC reference rc=$REF_RC"
if [ "$REF_RC" != 0 ]; then p6_log "reference streams FAILED; last lines of stream_ref_stdout.txt:"
  tail -25 "$OUT_DIR/stream_ref_stdout.txt" || true; fi

N_SAMPLES=$((RT_UPDATES * 2 * 2048 * 2))
"$P6_PY" "$P6_LIB/p6_speed.py" parse --log "$GATE_OUT/run_A/train_1.log" --name ws2shared_A --gpus 2 \
    --samples-per-epoch "$N_SAMPLES" --out "$OUT_DIR/speed_runA.json" > /dev/null 2>&1 || true

"$P6_PY" - "$OUT_DIR" "$GATE_OUT" "$K" <<'PY'
import collections, csv, json, os, sys
out, gate, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
rep = {"what": "world size 2 as two ranks sharing one GPU (patch P7, gloo)", "reasons": []}
def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None
# (a) streams
ref = jl(os.path.join(out, "stream_ref.json"))
runa = {}
for r in (0, 1):
    p = os.path.join(gate, "run_A", "batch_hashes_rank%d.jsonl" % r)
    runa[r] = {}
    if os.path.exists(p):
        for line in open(p):
            d = json.loads(line)
            if d.get("mode", "train") == "train":
                runa[r].setdefault(int(d["step"]), d["sha256"])
streams = {"steps_compared": K, "per_rank": {}}
if ref is None:
    rep["reasons"].append("no reference streams (see stream_ref_stdout.txt)")
else:
    for r in (0, 1):
        rh = ref["ranks"][str(r)]["hashes"]
        eq = [runa[r].get(s) == rh.get(str(s)) for s in range(K)]
        streams["per_rank"][str(r)] = {"equal_steps": sum(eq), "missing_in_run": [s for s in range(K) if s not in runa[r]]}
        if not all(eq):
            rep["reasons"].append("rank %d: %d of %d batches differ from the direct generator call" % (r, K - sum(eq), K))
    same = [s for s in range(K) if runa[0].get(s) and runa[0].get(s) == runa[1].get(s)]
    streams["ranks_share_a_batch_at_steps"] = same
    if same:
        rep["reasons"].append("ranks 0 and 1 drew identical batches at steps %s" % same)
rep["streams"] = streams
# speed and memory
sp = jl(os.path.join(out, "speed_runA.json"))
rep["samples_per_s_runA"] = (sp["train_epochs"][-1]["samples_per_s"] if sp and sp.get("train_epochs") else None)
fin = jl(os.path.join(gate, "run_A", "FINAL.json"))
rep["peak_cuda_memory_allocated_bytes_per_rank"] = (
    {str(r["rank"]): r.get("peak_cuda_memory_allocated_bytes") for r in fin["ranks"]} if fin else None)
if fin:
    rep["fingerprint_backend"] = fin["fingerprint"]["strict"].get("backend")
    rep["fingerprint_shared_gpu"] = fin["fingerprint"]["strict"].get("shared_gpu")
    if rep["fingerprint_backend"] != "gloo" or rep["fingerprint_shared_gpu"] is not True:
        rep["reasons"].append("run A did not record backend gloo / shared_gpu true")
peak = collections.defaultdict(int)
mp = os.path.join(out, "gpu_memory_samples.csv")
if os.path.exists(mp):
    for row in csv.reader(open(mp)):
        if len(row) >= 3 and row[2].strip().isdigit():
            peak[row[1].strip()] = max(peak[row[1].strip()], int(row[2]))
rep["nvidia_smi_peak_MiB_per_pid"] = dict(peak)
# (b) the gate
g = jl(os.path.join(gate, "resume_test.json"))
rep["resume_gate"] = {k: g.get(k) for k in ("verdict", "reason", "B_was_killed", "exit_codes",
                                            "ops_flagged_nondeterministic_by_pytorch")} if g else None
if not g or g.get("verdict") != "PASS":
    rep["reasons"].append("resume gate: %s" % (g.get("verdict") if g else "no result"))
rep["verdict"] = "PASS" if not rep["reasons"] else "FAIL"
json.dump(rep, open(os.path.join(out, "ws2shared_smoke.json"), "w"), indent=1, sort_keys=True, default=str)
print("WS2SHARED_VERDICT=%s %s" % (rep["verdict"], "; ".join(rep["reasons"])))
PY
p6_hash_outputs
exit 0      # the job finished; PASS / FAIL is in ws2shared_smoke.json
