#!/usr/bin/env bash
# =============================================================================
# setup.sh -- prepare the cloud machine for "Idea A", session 1.
#             CLOUD MACHINE ONLY.  Never run on the laptop.
#
#   bash vm/setup.sh
#
# Two modes (IDEA_A_SETUP_MODE = vm | hosted | auto; auto = hosted when /kaggle/working
# exists, vm otherwise):
#
#   vm      a fresh Debian or Ubuntu machine (8 vCPU, no GPU).  Installs git and Python
#           venv support with apt, creates a virtual environment, installs PINNED versions
#           of numpy, stim, pymatching, mpmath, the CPU build of PyTorch and the three
#           packages NVIDIA's inference code imports (safetensors, omegaconf, hydra-core).
#           On such a machine only the exact tier of stop rule 1 can be evaluated: NVIDIA's
#           deployed 16-bit arithmetic needs a graphics card.
#   hosted  a notebook service that already has Python and a GPU build of PyTorch (the
#           private Kaggle notebook of REGLAS_DE_PARADA.md).  No apt, no virtual
#           environment, PyTorch and numpy are NOT touched; only the missing packages are
#           installed (pinned), under a constraints file that freezes the installed
#           PyTorch and numpy.  Needs internet access for pip and for the clone.
#
# Both modes then clone github.com/NVIDIA/Ising-Decoding into its own folder at the pinned
# commit, record versions and hashes, check that every import works, and write
# $WORK/setup_env.sh (the interpreter and the clone, read by vm/run_session1.sh).
#
# Like the session script, it does nothing until REGLAS_DE_PARADA.md (the copy next to src/
# and vm/) records the author's yes to the final text of stop rule 1: src/rules_gate.py is
# run as soon as a Python interpreter exists (at once in hosted mode; on a bare virtual
# machine right after apt has installed Python), before any Python package is installed and
# before NVIDIA's code is cloned.
#
# Which part is prepared (IDEA_A_SETUP_PART, added 2026-11-17 for session 2; the default "all" is
# exactly the behaviour of session 1):
#   all     everything above (session 1)
#   base    only what our own pipeline needs (hosted: stim and pymatching); NVIDIA's repository is
#           NOT cloned and none of its modules is imported (session 2, before its search)
#   nvidia  only what NVIDIA's code needs (hosted: omegaconf, hydra-core, safetensors), the clone at
#           the pinned commit and the import check (session 2, and only when its search found a hit)
# In vm mode the pinned packages are installed as before whatever the part; the part decides the
# clone and the import checks.
#
# It uses no secret and no token, downloads no weight file, deletes nothing, and never
# shuts the machine down.  It can be run again: existing pieces are reused.
#
# Folders (override with the environment variables in brackets):
#   $WORK          [IDEA_A_WORK]     default $HOME/ideaA_work; /kaggle/working/ideaA_work on
#                                    Kaggle (the only folder Kaggle keeps after the session)
#   $WORK/venv                       the virtual environment (vm mode)
#   NVIDIA's code  [IDEA_A_NVIDIA_PARENT]  default $WORK/nvidia (vm), /tmp/ideaA_nvidia (hosted),
#                                    never mixed with ours
#   $WORK/weights  [IDEA_A_WEIGHTS]  where the coordinator copies the two .safetensors files
#                                    (on Kaggle they are found under /kaggle/input instead)
#   $WORK/logs                       setup.log, pip_freeze.txt, hashes
#
# Versions were checked to exist on PyPI / download.pytorch.org on 2026-11-14 with
# wheels for CPython 3.11, 3.12 and 3.13 on x86_64 Linux.
# =============================================================================
set -euo pipefail

AUDIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${IDEA_A_SETUP_MODE:-auto}"
if [ "${MODE}" = "auto" ]; then
  if [ -d /kaggle/working ]; then MODE="hosted"; else MODE="vm"; fi
fi
case "${MODE}" in
  vm|hosted) ;;
  *) echo "SETUP FAILED: IDEA_A_SETUP_MODE must be vm, hosted or auto (got '${MODE}')"; exit 1 ;;
esac
PART="${IDEA_A_SETUP_PART:-all}"
case "${PART}" in
  all|base|nvidia) ;;
  *) echo "SETUP FAILED: IDEA_A_SETUP_PART must be all, base or nvidia (got '${PART}')"; exit 1 ;;
esac
if [ -d /kaggle/working ]; then
  DEFAULT_WORK="/kaggle/working/ideaA_work"
else
  DEFAULT_WORK="${HOME}/ideaA_work"
fi
WORK="${IDEA_A_WORK:-${DEFAULT_WORK}}"
VENV="${WORK}/venv"
if [ "${MODE}" = "hosted" ]; then
  DEFAULT_NVIDIA_PARENT="/tmp/ideaA_nvidia"
else
  DEFAULT_NVIDIA_PARENT="${WORK}/nvidia"
fi
NVIDIA_PARENT="${IDEA_A_NVIDIA_PARENT:-${DEFAULT_NVIDIA_PARENT}}"
NVIDIA_DIR="${NVIDIA_PARENT}/Ising-Decoding"
WEIGHTS_DIR="${IDEA_A_WEIGHTS:-${WORK}/weights}"
LOG_DIR="${WORK}/logs"

NVIDIA_URL="https://github.com/NVIDIA/Ising-Decoding.git"
NVIDIA_COMMIT="12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"

PIN_NUMPY="${PIN_NUMPY:-2.4.6}"
PIN_STIM="${PIN_STIM:-1.16.0}"
PIN_PYMATCHING="${PIN_PYMATCHING:-2.4.0}"
PIN_MPMATH="${PIN_MPMATH:-1.3.0}"
PIN_TORCH="${PIN_TORCH:-2.15.0+cpu}"
PIN_SAFETENSORS="${PIN_SAFETENSORS:-0.8.0}"
PIN_OMEGACONF="${PIN_OMEGACONF:-2.3.0}"
PIN_HYDRA="${PIN_HYDRA:-1.3.8}"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"

FAST_NAME="ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
FAST_SHA="22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
ACC_NAME="ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"
ACC_SHA="a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"

mkdir -p "${WORK}" "${LOG_DIR}" "${WEIGHTS_DIR}" "${NVIDIA_PARENT}"
exec > >(tee -a "${LOG_DIR}/setup.log") 2>&1

step() { echo; echo "===== [setup $(date -u +%Y-%m-%dT%H:%M:%SZ)] $* ====="; }
fail() { echo "SETUP FAILED: $*"; exit 1; }

step "0. where things are (mode: ${MODE}; part: ${PART})"
echo "audit code : ${AUDIT_DIR}"
echo "work folder: ${WORK}"
echo "NVIDIA code: ${NVIDIA_DIR}"
for f in src/_util.py src/st_reader.py src/circuit.py src/encode.py src/model.py src/pipeline.py \
         src/reference_dump.py src/compare_reference.py src/scan_weight1.py src/rules_gate.py \
         src/tests/run_all.py vm/run_session1.sh vm/collect_small_results.py REGLAS_DE_PARADA.md; do
  [ -f "${AUDIT_DIR}/${f}" ] || fail "missing ${AUDIT_DIR}/${f} (copy the whole L_decoder_audit/src and vm folders and REGLAS_DE_PARADA.md)"
done
bash -n "${AUDIT_DIR}/vm/run_session1.sh" || fail "vm/run_session1.sh has a shell syntax error (see above)"
echo "vm/run_session1.sh: shell syntax OK"
if [ -f "${AUDIT_DIR}/vm/run_session2.sh" ]; then
  bash -n "${AUDIT_DIR}/vm/run_session2.sh" || fail "vm/run_session2.sh has a shell syntax error (see above)"
  echo "vm/run_session2.sh: shell syntax OK"
fi

# The author's yes to the final text of stop rule 1, written in REGLAS_DE_PARADA.md.
# rules_gate PYTHON: stops the set-up unless the rules file records it.
rules_gate() {
  echo "checking the author's acceptance of stop rule 1 in ${AUDIT_DIR}/REGLAS_DE_PARADA.md"
  "$1" "${AUDIT_DIR}/src/rules_gate.py" --rules "${AUDIT_DIR}/REGLAS_DE_PARADA.md" \
    || fail "REGLAS_DE_PARADA.md does not record the author's acceptance of the final text of stop rule 1 (see the lines above): nothing is installed, nothing is cloned, nothing is run"
}
GATE_DONE=0
GATE_PY="${IDEA_A_PYTHON:-$(command -v python3 || true)}"
if [ -n "${GATE_PY}" ] && [ -x "${GATE_PY}" ]; then
  rules_gate "${GATE_PY}"
  GATE_DONE=1
else
  echo "no Python interpreter yet: the acceptance check runs right after the system packages are installed"
fi

step "1. machine"
uname -a
if [ -f /etc/os-release ]; then cat /etc/os-release; fi
if command -v lscpu >/dev/null 2>&1; then lscpu || true; fi
echo "logical CPUs: $(nproc)"
if command -v free >/dev/null 2>&1; then free -g || true; fi
df -h "${WORK}" || true
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is present on this machine:"
  nvidia-smi || true
else
  echo "nvidia-smi is not present: no graphics card (only the exact tier of stop rule 1 can be evaluated)"
fi

if [ "${MODE}" = "vm" ]; then
  step "2. system packages (apt)"
  SUDO=""
  if [ "$(id -u)" -ne 0 ]; then
    command -v sudo >/dev/null 2>&1 || fail "not root and sudo is not available"
    SUDO="sudo"
  fi
  export DEBIAN_FRONTEND=noninteractive
  ${SUDO} apt-get update -y
  ${SUDO} apt-get install -y --no-install-recommends git ca-certificates python3 python3-venv python3-pip coreutils

  pick_python() {
    local c v
    for c in python3.11 python3.12 python3.13 python3; do
      if command -v "${c}" >/dev/null 2>&1; then
        v="$("${c}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        case "${v}" in
          3.11|3.12|3.13) echo "${c}"; return 0 ;;
        esac
      fi
    done
    return 1
  }

  step "3. Python and virtual environment"
  PY_SYS="$(pick_python || true)"
  if [ -z "${PY_SYS}" ]; then
    echo "no Python 3.11-3.13 found; trying the python3.11 packages"
    ${SUDO} apt-get install -y --no-install-recommends python3.11 python3.11-venv || true
    PY_SYS="$(pick_python || true)"
  fi
  [ -n "${PY_SYS}" ] || fail "need Python 3.11, 3.12 or 3.13 (Debian 12 has 3.11; Ubuntu 24.04 has 3.12)"
  echo "system interpreter: ${PY_SYS} ($("${PY_SYS}" --version 2>&1))"
  if [ "${GATE_DONE}" != "1" ]; then
    rules_gate "$(command -v "${PY_SYS}")"
    GATE_DONE=1
  fi
  if [ -x "${VENV}/bin/python" ]; then
    echo "virtual environment already exists: ${VENV}"
  else
    if ! "${PY_SYS}" -m venv "${VENV}"; then
      echo "venv creation failed; installing ${PY_SYS}-venv and retrying"
      ${SUDO} apt-get install -y --no-install-recommends "${PY_SYS}-venv"
      "${PY_SYS}" -m venv "${VENV}"
    fi
  fi
  PY="${VENV}/bin/python"
  "${PY}" --version
  "${PY}" -m pip install --upgrade pip

  step "4. pinned Python packages (CPU build of PyTorch)"
  echo "numpy==${PIN_NUMPY} stim==${PIN_STIM} pymatching==${PIN_PYMATCHING} mpmath==${PIN_MPMATH}"
  echo "torch==${PIN_TORCH} safetensors==${PIN_SAFETENSORS} omegaconf==${PIN_OMEGACONF} hydra-core==${PIN_HYDRA}"
  "${PY}" -m pip install \
    --index-url https://pypi.org/simple \
    --extra-index-url "${TORCH_INDEX}" \
    "torch==${PIN_TORCH}" \
    "numpy==${PIN_NUMPY}" \
    "stim==${PIN_STIM}" \
    "pymatching==${PIN_PYMATCHING}" \
    "mpmath==${PIN_MPMATH}" \
    "safetensors==${PIN_SAFETENSORS}" \
    "omegaconf==${PIN_OMEGACONF}" \
    "hydra-core==${PIN_HYDRA}"
else
  step "2. system packages: none installed in hosted mode"
  command -v git >/dev/null 2>&1 || fail "git is not available on this machine"

  step "3. Python: the interpreter of the service"
  PY="${IDEA_A_PYTHON:-$(command -v python3 || true)}"
  [ -n "${PY}" ] && [ -x "${PY}" ] || fail "no python3 found (set IDEA_A_PYTHON to the full path of the interpreter)"
  PY_VER="$("${PY}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  case "${PY_VER}" in
    3.11|3.12|3.13) echo "interpreter: ${PY} (Python ${PY_VER})" ;;
    *) fail "Python ${PY_VER} found; NVIDIA's code needs 3.11, 3.12 or 3.13" ;;
  esac
  "${PY}" -c 'import torch, numpy' || fail "hosted mode expects PyTorch and numpy to be installed already"

  step "4. missing Python packages (PyTorch and numpy are frozen by a constraints file)"
  "${PY}" - > "${LOG_DIR}/constraints_hosted.txt" <<'PYEOF'
import numpy
import torch
print("numpy==%s" % (numpy.__version__,))
print("torch==%s" % (torch.__version__.split("+")[0],))
PYEOF
  echo "constraints:"
  cat "${LOG_DIR}/constraints_hosted.txt"
  case "${PART}" in
    base)   PKGS=("stim==${PIN_STIM}" "pymatching==${PIN_PYMATCHING}") ;;
    nvidia) PKGS=("omegaconf==${PIN_OMEGACONF}" "hydra-core==${PIN_HYDRA}") ;;
    *)      PKGS=("stim==${PIN_STIM}" "pymatching==${PIN_PYMATCHING}" "omegaconf==${PIN_OMEGACONF}" "hydra-core==${PIN_HYDRA}") ;;
  esac
  echo "installing ${PKGS[*]}"
  "${PY}" -m pip install --constraint "${LOG_DIR}/constraints_hosted.txt" "${PKGS[@]}" \
    || fail "pip could not install the pinned packages next to the installed numpy and PyTorch (is internet access on? see the pip message above)"
  if [ "${PART}" != "base" ] && ! "${PY}" -c 'import safetensors' >/dev/null 2>&1; then
    "${PY}" -m pip install --constraint "${LOG_DIR}/constraints_hosted.txt" "safetensors==${PIN_SAFETENSORS}" \
      || fail "pip could not install safetensors"
  fi
  if [ "${PART}" = "all" ] && ! "${PY}" -c 'import mpmath' >/dev/null 2>&1; then
    "${PY}" -m pip install --constraint "${LOG_DIR}/constraints_hosted.txt" "mpmath==${PIN_MPMATH}" \
      || fail "pip could not install mpmath"
  fi
fi

if [ "${PART}" = "base" ]; then
  step "5. NVIDIA's repository: NOT cloned (part 'base'; session 2 clones it only if its search finds a hit)"
else
step "5. NVIDIA/Ising-Decoding at commit ${NVIDIA_COMMIT}"
if [ -d "${NVIDIA_DIR}/.git" ]; then
  echo "clone already exists: ${NVIDIA_DIR}"
else
  git clone "${NVIDIA_URL}" "${NVIDIA_DIR}"
fi
HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD)"
if [ "${HEAD_NOW}" != "${NVIDIA_COMMIT}" ]; then
  git -C "${NVIDIA_DIR}" cat-file -e "${NVIDIA_COMMIT}^{commit}" 2>/dev/null \
    || git -C "${NVIDIA_DIR}" fetch origin "${NVIDIA_COMMIT}"
  git -C "${NVIDIA_DIR}" checkout --detach "${NVIDIA_COMMIT}"
fi
HEAD_NOW="$(git -C "${NVIDIA_DIR}" rev-parse HEAD)"
[ "${HEAD_NOW}" = "${NVIDIA_COMMIT}" ] || fail "the clone is at ${HEAD_NOW}, expected ${NVIDIA_COMMIT}"
echo "clone is at the pinned commit: ${HEAD_NOW}"
echo "local changes in the clone (must be empty):"
git -C "${NVIDIA_DIR}" status --porcelain
git -C "${NVIDIA_DIR}" log -1 --format='commit %H%ncommitted %cI%nsubject %s'
fi

step "6. versions, hashes, syntax and import checks"
"${PY}" -m pip freeze > "${LOG_DIR}/pip_freeze.txt"
echo "pip freeze written to ${LOG_DIR}/pip_freeze.txt ($(wc -l < "${LOG_DIR}/pip_freeze.txt") packages)"
( cd "${AUDIT_DIR}" && find src vm -type f \( -name '*.py' -o -name '*.sh' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) \
  > "${LOG_DIR}/audit_code_sha256.txt"
echo "sha256 of our own code written to ${LOG_DIR}/audit_code_sha256.txt:"
cat "${LOG_DIR}/audit_code_sha256.txt"
if [ "${PART}" != "base" ]; then
  git -C "${NVIDIA_DIR}" ls-files -s > "${LOG_DIR}/nvidia_tree_blobs.txt"
  echo "NVIDIA tree: $(wc -l < "${LOG_DIR}/nvidia_tree_blobs.txt") files listed in ${LOG_DIR}/nvidia_tree_blobs.txt"
fi

echo "syntax of our own Python files (parsed, not executed, nothing written):"
( cd "${AUDIT_DIR}" && find src vm -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 "${PY}" -c '
import ast
import sys
for path in sys.argv[1:]:
    with open(path, "r", encoding="utf-8") as f:
        ast.parse(f.read(), path)
print("%d files parse" % (len(sys.argv) - 1,))
' ) || fail "one of our Python files has a syntax error (see above)"

if [ "${PART}" != "all" ]; then
IDEA_A_SETUP_PART="${PART}" "${PY}" - <<'PYEOF'
import os
import sys
import numpy, torch
part = os.environ.get("IDEA_A_SETUP_PART")
names = ["stim", "pymatching"] + (["safetensors", "omegaconf", "hydra"] if part == "nvidia" else [])
print("python      ", sys.version.split()[0])
print("numpy       ", numpy.__version__)
print("torch       ", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| threads:", torch.get_num_threads())
if torch.cuda.is_available():
    print("graphics card", torch.cuda.get_device_name(0), "| cards:", torch.cuda.device_count(),
          "| CUDA", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
for name in names:
    mod = __import__(name)
    print("%-12s" % (name,), getattr(mod, "__version__", "unknown"))
PYEOF
else
"${PY}" - <<'PYEOF'
import sys
import numpy, stim, pymatching, mpmath, torch, safetensors, omegaconf, hydra
print("python      ", sys.version.split()[0])
print("numpy       ", numpy.__version__)
print("stim        ", stim.__version__)
print("pymatching  ", pymatching.__version__)
print("mpmath      ", mpmath.__version__)
print("torch       ", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| threads:", torch.get_num_threads())
if torch.cuda.is_available():
    print("graphics card", torch.cuda.get_device_name(0), "| cards:", torch.cuda.device_count(),
          "| CUDA", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
print("safetensors ", safetensors.__version__)
print("omegaconf   ", omegaconf.__version__)
print("hydra-core  ", hydra.__version__)
PYEOF
fi

if [ "${PART}" = "base" ]; then
  echo "NVIDIA's modules: not imported (part 'base': NVIDIA's repository is not cloned)"
else
echo "importing NVIDIA's inference modules (checks that nothing else is needed):"
( cd "${NVIDIA_DIR}" && PYTHONPATH="${NVIDIA_DIR}/code" "${PY}" - <<'PYEOF'
import qec.noise_model
import qec.surface_code.memory_circuit
import qec.surface_code.stim_sample_io
import workflows.config_validator
import export.safetensors_utils
import evaluation.logical_error_rate
print("NVIDIA modules needed by reference_dump.py import: OK")
try:
    import workflows.run
    print("NVIDIA workflows.run (its entry point, used for the unmodified program) imports: OK")
except Exception as exc:
    print("WARNING: NVIDIA workflows.run does not import: %s: %s" % (type(exc).__name__, exc))
    print("WARNING: NVIDIA's unmodified program will be recorded as failed (stop rule 1b incomplete)")
PYEOF
) || fail "NVIDIA's modules do not import with the installed packages (see the traceback above)"
fi

echo "weight files (nothing is downloaded):"
check_weight() {
  local name="$1" want="$2" path="" got
  if [ -f "${WEIGHTS_DIR}/${name}" ]; then
    path="${WEIGHTS_DIR}/${name}"
  elif [ -d /kaggle/input ]; then
    path="$(find /kaggle/input -type f -name "${name}" 2>/dev/null | head -n 1 || true)"
  fi
  if [ -n "${path}" ] && [ -f "${path}" ]; then
    got="$(sha256sum "${path}" | cut -d' ' -f1)"
    if [ "${got}" = "${want}" ]; then
      echo "  ${path}: present, sha256 matches the published value"
    else
      echo "  ${path}: present, but sha256 ${got} DOES NOT MATCH the published ${want}"
    fi
  else
    echo "  ${name}: not found in ${WEIGHTS_DIR} nor under /kaggle/input"
  fi
}
check_weight "${FAST_NAME}" "${FAST_SHA}"
check_weight "${ACC_NAME}" "${ACC_SHA}"

cat > "${WORK}/setup_env.sh" <<ENVEOF
# written by vm/setup.sh (mode ${MODE}); read by vm/run_session1.sh.
# Values already set in the environment win over these.
: "\${IDEA_A_PYTHON:=${PY}}"
: "\${IDEA_A_NVIDIA_DIR:=${NVIDIA_DIR}}"
export IDEA_A_PYTHON IDEA_A_NVIDIA_DIR
ENVEOF
echo "wrote ${WORK}/setup_env.sh:"
cat "${WORK}/setup_env.sh"

step "done"
echo "SETUP OK (part: ${PART})"
if [ "${PART}" = "all" ]; then
  echo "next: make the weight files available (${WEIGHTS_DIR}, or a Kaggle dataset), then run:"
  echo "      bash ${AUDIT_DIR}/vm/run_session1.sh"
  echo "(the session starts only if REGLAS_DE_PARADA.md records the author's acceptance of stop rule 1)"
fi
