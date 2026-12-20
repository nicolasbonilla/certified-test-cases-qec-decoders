#!/bin/bash
# gcp_kit/jobs/pilot_e1/job.sh -- the evaluation input of the rule for f (preregistration Sections 4.3 and 4.5) on the
# Google Cloud study venue: "A3's training-split fix rate (fp16 EMA, E1 definition)" for the two pilot A3 models (seed 1100,
# f = 1 % and 5 %).  Runs the FROZEN eval_programs/e1_certified.py unchanged, collection d9_train only, on each model's
# ema_fp16.safetensors copied from the private bucket (the training jobs' final records).  Pilot models are not
# results.  CPU work on the evaluation machine (g2-standard-8; stateless, Spot is fine).
# Output: $OUT_DIR/PILOT_E1.json in the same format as the Kaggle pilot E1 notebook.
set -euo pipefail
. "$CODE_DIR/audit/gcp_kit/jobs/lib/jobs_lib.sh"
p6_check_disk 15
p6_verify_inputs
p6_setup_python
p6_env_record "$OUT_DIR/env.json"
A="$CODE_DIR/audit"
BK="$(curl -sf --max-time 5 -H 'Metadata-Flavor: Google' \
      http://metadata.google.internal/computeMetadata/v1/instance/attributes/p6-bucket)"
JOBS="train-a3-s1100-f1-ws2s train-a3-s1100-f5-ws2s"
for j in $JOBS; do
  mkdir -p "$P6_WORK/pe1/$j"
  gcloud storage cp "gs://$BK/jobs/$j/ckpt/final/ema_fp16.safetensors" "gs://$BK/jobs/$j/ckpt/final/FINAL.json" \
      "$P6_WORK/pe1/$j/" --quiet || p6_die "final record of $j not in the bucket"
  set +e
  "$P6_PY" -B -u "$A/eval_programs/e1_certified.py" --src "$A/release/src" --prep "$A/data_prep" \
      --weights "$P6_WORK/pe1/$j/ema_fp16.safetensors" --label "$j" --data-dir "$A/release/data" \
      --split "$A/data_prep/split_d9_v2.json" --h1 "$A/data_prep/h1_certified_sample.json" \
      --overlap "$A/data_prep/overlap_report_d9.json" --out "$OUT_DIR/e1_$j.json" --collections d9_train \
      > "$OUT_DIR/e1_${j}_stdout.txt" 2>&1
  echo $? > "$P6_WORK/pe1/$j/rc"
  set -e
done
"$P6_PY" - "$OUT_DIR" "$P6_WORK/pe1" $JOBS <<'PY'
import hashlib, json, os, sys, importlib.metadata as md
out, work, jobs = sys.argv[1], sys.argv[2], sys.argv[3:]
res = {"jobs": jobs, "rule_input": "A3 training-split fix rate (fp16 EMA, E1 definition), preregistration Section 4.3",
       "versions": {k: md.version(k) for k in ("numpy", "stim", "PyMatching", "gmpy2", "torch")}}
for j in jobs:
    w = os.path.join(work, j, "ema_fp16.safetensors")
    rec = {"job": j, "rc": int(open(os.path.join(work, j, "rc")).read().strip()),
           "weights_sha256": hashlib.sha256(open(w, "rb").read()).hexdigest()}
    fin = json.load(open(os.path.join(work, j, "FINAL.json")))
    rec["listed_in_FINAL"] = fin["hashes"]["files_sha256"].get("ema_fp16.safetensors") == rec["weights_sha256"]
    p = os.path.join(out, "e1_%s.json" % j)
    if rec["rc"] == 0 and os.path.exists(p):
        s = json.load(open(p)).get("summary", {}).get("d9_train", {})
        rec.update({"n": s.get("n"), "fixed": s.get("fixed"), "proof_not_concluded": s.get("proof_not_concluded")})
    res[j] = rec
res["status"] = "DONE" if all(res[j]["rc"] == 0 and res[j].get("listed_in_FINAL") for j in jobs) else "FAILED"
json.dump(res, open(os.path.join(out, "PILOT_E1.json"), "w"), indent=1, sort_keys=True)
print("PILOT_E1 %s" % res["status"])
PY
p6_hash_outputs
