# gcp_kit/jobs/lib/jobs_lib.sh -- sourced by gcp_kit/jobs/*/job.sh INSIDE the VM (or the Kaggle kernel).
# Not executable on its own. Contract with vm_startup.sh: env P6_JOB P6_ATTEMPT CKPT_DIR OUT_DIR DATA_DIR CODE_DIR;
# cwd = $CODE_DIR; no internet (Private Google Access only): everything comes from the staged bucket copy.
#
# Layout staged by gcp_kit/stage_inputs.sh:
#   $CODE_DIR/STAGE_MANIFEST.sha256                 sha256 of every file of the code tarball
#   $CODE_DIR/nvidia/Ising-Decoding/                NVIDIA code at 2747f529 (Apache-2.0)
#   $CODE_DIR/nvidia/tree_2747f529.json             GitHub tree listing of that commit (git blob SHA-1 per file)
#   $CODE_DIR/audit/...                             our files at their project paths (data_prep/, gcp_kit/jobs/lib/, ...)
#   $DATA_DIR/DATA_MANIFEST.sha256, $DATA_DIR/nvidia/<released weights>, $DATA_DIR/p6/<converted cases, split>
#   <work>/wheels/{*.whl, requirements_p6.txt, SHA256SUMS, PYVERSION}
set -euo pipefail

: "${P6_JOB:?}" "${P6_ATTEMPT:?}" "${CKPT_DIR:?}" "${OUT_DIR:?}" "${DATA_DIR:?}" "${CODE_DIR:?}"
P6_WORK="$(cd "$(dirname "$DATA_DIR")" && pwd)"
P6_LIB="$CODE_DIR/audit/gcp_kit/jobs/lib"
P6_DATA_PREP="$CODE_DIR/audit/data_prep"
P6_NV_SRC="$CODE_DIR/nvidia/Ising-Decoding"
P6_NV_TREE="$CODE_DIR/nvidia/tree_2747f529.json"
P6_WHEELS="${P6_WHEELS:-$P6_WORK/wheels}"
P6_VENV="${P6_VENV:-$P6_WORK/venv}"
P6_WEIGHTS="$DATA_DIR/nvidia/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
export P6_LIB P6_DATA_PREP P6_WORK

p6_log() { printf '[p6-job %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
p6_die() { local r; r="$(printf '%s' "$*" | tr '"\\' "''")"; p6_log "STOP: $r"
           printf '{"status": "STOP", "reason": "%s", "attempt": "%s"}\n' "$r" "$P6_ATTEMPT" \
             > "$OUT_DIR/STATUS_attempt${P6_ATTEMPT}.json" || true; exit 3; }

p6_check_disk() {  # p6_check_disk MIN_FREE_GB
  local free; free="$(df -BG --output=avail "$P6_WORK" | tail -1 | tr -dc '0-9')"
  p6_log "free disk under $P6_WORK: ${free} GB (need ${1})"
  [ "${free:-0}" -ge "$1" ] || p6_die "only ${free} GB free on the boot disk; raise BOOT_DISK_GB in study_settings.env"
}

p6_verify_inputs() {
  ( cd "$CODE_DIR" && sha256sum --quiet -c STAGE_MANIFEST.sha256 ) || p6_die "code tarball content differs from its manifest"
  ( cd "$DATA_DIR" && sha256sum --quiet -c DATA_MANIFEST.sha256 ) || p6_die "data differ from DATA_MANIFEST.sha256"
  if [ "${P6_PY_EXTERNAL:-0}" = "1" ]; then
    p6_log "inputs verified (code, data); Python stack installed by the venue (P6_PY_EXTERNAL=1), see p6_stack_id"
    return 0
  fi
  ( cd "$P6_WHEELS" && sha256sum --quiet -c SHA256SUMS ) || p6_die "wheels differ from SHA256SUMS"
  p6_log "inputs verified (code, data, wheels) against their SHA-256 lists"
}

# Identity of the Python stack for the run fingerprint: the staged wheel list (Google Cloud) or, when the venue
# installs the pinned versions itself (Kaggle, P6_PY_EXTERNAL=1), the sha256 of the sorted `pip freeze` of the
# packages that matter, so a resume or a comparison across venues can never mix stacks silently.
p6_stack_id() {
  if [ "${P6_PY_EXTERNAL:-0}" = "1" ]; then
    printf 'pipfreeze:%s' "$("$P6_PY" -m pip freeze 2>/dev/null | grep -iE '^(torch|cuquantum|custabilizer|cupy|cuda-bindings|nvmath|nvidia-cudnn|nvidia-nccl|nvidia-cublas|numpy|scipy|stim|pymatching|hydra-core|omegaconf|safetensors|triton)[=_-]' | sort | sha256sum | cut -c1-64)"
  else
    printf 'wheels:%s' "$(sha256sum "$P6_WHEELS/SHA256SUMS" | cut -c1-64)"
  fi
}

p6_find_base_python() {
  local want c v
  want="$(cat "$P6_WHEELS/PYVERSION")"
  for c in ${P6_BASE_PY:-} "python$want" /opt/conda/bin/python3 "/usr/bin/python$want" "/usr/local/bin/python$want" \
           /opt/*/bin/python3 /opt/*/*/bin/python3 python3; do
    command -v "$c" >/dev/null 2>&1 || [ -x "$c" ] || continue
    v="$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
    p6_log "python candidate $c -> ${v:-not runnable}"
    if [ "$v" = "$want" ]; then P6_BASE_PY="$c"; return 0; fi
  done
  p6_die "no Python $want on this image (the wheels were staged for Python $want; P6_BASE_PY may name its path)"
}

p6_setup_python() {  # venv with the pinned stack of requirements_p6.txt, offline, installed once per VM
  local req_sha
  if [ "${P6_PY_EXTERNAL:-0}" = "1" ]; then       # Kaggle: the kernel installed requirements_p6.txt with pip itself
    : "${P6_PY:?P6_PY_EXTERNAL=1 needs P6_PY}"
    p6_log "Python stack installed by the venue: $P6_PY"
  else
  req_sha="$(sha256sum "$P6_WHEELS/requirements_p6.txt" | cut -c1-64)"
  if [ -f "$P6_VENV/.p6_ok" ] && [ "$(cat "$P6_VENV/.p6_ok")" = "$req_sha" ]; then
    p6_log "venv already set up ($P6_VENV)"
  else
    p6_find_base_python
    p6_log "creating venv with $P6_BASE_PY"
    if ! "$P6_BASE_PY" -m venv "$P6_VENV"; then
      p6_log "venv with pip failed; trying --without-pip and the staged pip wheel"
      "$P6_BASE_PY" -m venv --without-pip "$P6_VENV" || p6_die "cannot create a venv"
      local pipwhl; pipwhl="$(ls "$P6_WHEELS"/pip-*.whl | head -1)"
      "$P6_VENV/bin/python" "$pipwhl/pip" install --no-index "$pipwhl" || p6_die "cannot bootstrap pip offline"
    fi
    "$P6_VENV/bin/python" -m pip install --no-index --find-links "$P6_WHEELS" --no-build-isolation \
        -r "$P6_WHEELS/requirements_p6.txt" > "$OUT_DIR/pip_install_attempt${P6_ATTEMPT}.log" 2>&1 \
        || { tail -30 "$OUT_DIR/pip_install_attempt${P6_ATTEMPT}.log"; p6_die "offline pip install failed"; }
    echo "$req_sha" > "$P6_VENV/.p6_ok"
  fi
  P6_PY="$P6_VENV/bin/python"
  fi
  export P6_PY
  "$P6_PY" - <<'PY' || p6_die "the installed stack does not see CUDA or cuStabilizer"
import torch, sys
assert torch.cuda.is_available(), "torch sees no GPU"
from cuquantum.stabilizer.dem_sampling import BitMatrixSampler  # noqa: F401  (NVIDIA's sampler backend)
import cupy, stim, pymatching, hydra, omegaconf, safetensors  # noqa: F401
print("[p6-job] torch %s cuda %s cudnn %s gpus %d" % (torch.__version__, torch.version.cuda,
      torch.backends.cudnn.version(), torch.cuda.device_count()))
PY
}

p6_env_record() {  # p6_env_record OUTFILE
  local img drv
  img="$(curl -sf --max-time 5 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/image || echo unknown)"
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')"
  export P6_DRIVER="$drv" P6_IMAGE="$img"
  nvidia-smi > "$OUT_DIR/nvidia_smi_attempt${P6_ATTEMPT}.txt" 2>&1 || true
  "$P6_PY" - "$1" <<'PY'
import json, os, platform, subprocess, sys, torch
gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                       "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
keep = [l for l in frz if l.split("==")[0].lower().replace("_", "-") in {
    "torch", "cuquantum-python-cu12", "custabilizer-cu12", "cupy-cuda12x", "cuda-bindings", "stim", "pymatching",
    "numpy", "scipy", "hydra-core", "omegaconf", "safetensors", "nvidia-cudnn-cu12", "nvidia-nccl-cu12",
    "nvidia-cublas-cu12", "triton", "gmpy2"}]
rec = {"gpus": gpus, "driver": os.environ.get("P6_DRIVER"), "image": os.environ.get("P6_IMAGE"),
       "python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
       "cudnn": torch.backends.cudnn.version(), "device_count": torch.cuda.device_count(),
       "capability": list(torch.cuda.get_device_capability(0)), "pip_freeze_relevant": keep,
       "job": os.environ.get("P6_JOB"), "attempt": os.environ.get("P6_ATTEMPT"), "kernel": platform.release(),
       "venue": os.environ.get("P6_VENUE", "gcp-l4"), "py_external": os.environ.get("P6_PY_EXTERNAL", "0"),
       "shared_gpu": os.environ.get("P6_SHARED_GPU", "0") == "1"}
json.dump(rec, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print("[p6-job] env: %s | %s | torch %s | driver %s" % (gpus[0] if gpus else "?", rec["python"], rec["torch"],
                                                        rec["driver"]))
PY
}

p6_gpu_count() { nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' '; }

p6_prepare_repo() {  # p6_prepare_repo DST MODE  -> prints the patch diff sha256 into $P6_LAST_PATCH_SHA
  local dst="$1" mode="$2" line
  line="$("$P6_PY" "$P6_LIB/p6_prepare.py" repo --src "$P6_NV_SRC" --dst "$dst" --tree "$P6_NV_TREE" \
          --data-prep "$P6_DATA_PREP" --mode "$mode" --out-diff "$dst.patches.diff" | grep '^P6_PREPARE_JSON=')" \
     || p6_die "repo preparation failed ($mode)"
  echo "${line#P6_PREPARE_JSON=}" > "$dst.prepare.json"
  cp "$dst.patches.diff" "$OUT_DIR/$(basename "$dst").patches.diff"
  P6_LAST_PATCH_SHA="$("$P6_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["patch_diff_sha256"])' "$dst.prepare.json")"
  p6_log "repo $dst ($mode) ready; patch diff sha256 $P6_LAST_PATCH_SHA"
}

p6_place_weights() {  # p6_place_weights OUTBASE EXPERIMENT -> released weights as NVIDIA's epoch-0 model file
  local models="$1/$2/models"
  mkdir -p "$models"
  "$P6_PY" "$P6_LIB/p6_prepare.py" weights --safetensors "$P6_WEIGHTS" \
      --out "$models/PreDecoderModelMemory_v1.0.0.pt" | grep '^P6_PREPARE_JSON=' | sed 's/^P6_PREPARE_JSON=//' \
      > "$1/$2.weights.json" || p6_die "released weights check failed"
  grep -q '"ok": true' "$1/$2.weights.json" || p6_die "released weights check failed: $(cat "$1/$2.weights.json")"
}

# p6_run_trainer NAME REPO OUTBASE GPUS LOG [VAR=VALUE ...]
#   Runs NVIDIA's own launcher (code/scripts/local_run.sh -> torch.distributed.run -> workflows/run.py) with the
#   feasibility settings plus the given variables. Every process of the run carries P6_RUN_TAG in its environment,
#   so p6_kill_run can SIGKILL the whole tree (launcher, torchrun, every rank) at once, like a preemption.
#   With P6_NO_WAIT=1 it returns at once (P6_TRAIN_PID set); otherwise it waits and sets P6_RC and P6_WALL.
p6_run_trainer() {
  local name="$1" repo="$2" outbase="$3" gpus="$4" log="$5"; shift 5
  local devs
  if [ "${P6_SHARED_GPU:-0}" = "1" ]; then devs=0     # P7: GPUS logical ranks on ONE physical GPU (gloo)
  else devs="$(seq -s, 0 $((gpus - 1)))"; fi
  mkdir -p "$outbase/logs"
  P6_RUN_TAG="p6run-${name}-$$-${RANDOM}"
  P6_T0="$(date +%s.%N)"
  ( cd "$repo" && exec env EXPERIMENT_NAME="$name" WORKFLOW=train CONFIG_NAME=config_public FRESH_START=0 \
      GPUS="$gpus" CUDA_VISIBLE_DEVICES="$devs" TORCH_COMPILE=0 PYTHON_BIN="$P6_PY" \
      PREDECODER_BASE_OUTPUT_DIR="$outbase" PREDECODER_LOG_BASE_DIR="$outbase/logs" \
      PYTHONPATH="$P6_LIB:$P6_DATA_PREP" P6_RUN_TAG="$P6_RUN_TAG" P6_SHARED_GPU="${P6_SHARED_GPU:-0}" "$@" \
      bash code/scripts/local_run.sh ) \
      > "$log" 2>&1 &
  P6_TRAIN_PID=$!
  export P6_TRAIN_PID P6_RUN_TAG
  if [ -z "${P6_NO_WAIT:-}" ]; then p6_wait_trainer "$name"; fi
}

p6_wait_trainer() {
  set +e; wait "$P6_TRAIN_PID"; P6_RC=$?; set -e
  P6_WALL="$(awk -v a="$P6_T0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b - a}')"
  p6_log "trainer ${1:-} finished rc=$P6_RC in ${P6_WALL}s"
}

p6_kill_run() {  # SIGKILL every process whose environment holds this run's tag (no clean shutdown, no final sync)
  local tag="$1" p n=0
  for p in /proc/[0-9]*; do
    if tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -qx "P6_RUN_TAG=$tag"; then
      kill -KILL "${p#/proc/}" 2>/dev/null && n=$((n + 1))
    fi
  done
  p6_log "killed $n processes of $tag"
}

p6_trap_errors() {  # log the command that stops the job (exit code, file:line, command) to the VM log (only while set -e is on)
  set -E
  trap 'p6_err_rc=$?; case $- in *e*) p6_log "ERROR exit $p6_err_rc at ${BASH_SOURCE[0]##*/}:$LINENO: $BASH_COMMAND";; esac' ERR
}

p6_hash_outputs() { ( cd "$OUT_DIR" && find . -type f ! -name 'SHA256SUMS_*' -print0 | sort -z | xargs -0 sha256sum \
                      > "SHA256SUMS_attempt${P6_ATTEMPT}.txt" ) || true; }
