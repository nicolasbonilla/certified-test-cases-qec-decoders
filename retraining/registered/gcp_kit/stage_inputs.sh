#!/usr/bin/env bash
# gcp_kit/stage_inputs.sh -- put everything the GPU jobs need into the PRIVATE bucket gs://$BUCKET.
# The VMs have NO internet (USE_NAT=0, Private Google Access only): vm_startup.sh pulls code/, wheels/, data/ and
# jobs/<JOB>/job.sh from the bucket, so all of it must be there, byte-checked, before the first launch.
#
#   PRINT_ONLY=1 ./stage_inputs.sh --all                  READ ONLY: lists every item with its local SHA-256, checks
#                                                         the registered ones against the registered MANIFEST, prints every
#                                                         command; downloads nothing, uploads nothing.
#   ./stage_inputs.sh --all --job speedtest-l4:speedtest --job resume-gate-1:resume_test
#   ./stage_inputs.sh --code            (or --wheels, --data; --job ID:KIND alone uploads job scripts only)
#   options: --pyver 3.12 (Python of the VM image), --weights PATH (released Fast weights; default: the local copy)
#
# What goes where (all private; NVIDIA's weights are under the NVIDIA Open Model License: never in a public place):
#   code/p6_code.tar.gz   nvidia/Ising-Decoding/ at commit 2747f529 (Apache-2.0; every file checked against its git
#                         blob SHA-1 from the commit tree) + nvidia/tree_2747f529.json
#                         audit/<path>: the files registered in the preregistration MANIFEST (hash must match),
#                         including the study's job files (patches P4h/P4v/P5h/P6R, gcp_kit/jobs/*), hashes recorded
#                         STAGE_MANIFEST.sha256 (checked again inside the VM by jobs_lib.sh)
#   wheels/               the pinned stack of gcp_kit/jobs/requirements_p6.txt (torch 2.11.0+cu128, cuquantum 26.11.0,
#                         ...: the Kaggle versions), for Python $PYVER on manylinux x86_64, + SHA256SUMS + PYVERSION
#   data/                 nvidia/<released Fast weights> (sha256 22db7ad2...0a05), p6/<converted certified cases,
#                         split_d9_v2, a5v3 controls>, DATA_MANIFEST.sha256
#   jobs/<ID>/job.sh      copy of gcp_kit/jobs/<KIND>/job.sh  (KIND = speedtest | resume_test | train | e2_equiv | ws2shared_smoke | pilot_e1)
# Heavy local work: none.  The wheel download is ~3-4 GB of network traffic (estimate); it can also be run from Cloud
# Shell (bash, gcloud already logged in) to spare the home connection: same command, same result.
. "$(cd "$(dirname "$0")" && pwd)/common.sh"

DO_CODE=0; DO_WHEELS=0; DO_DATA=0; JOBS=(); PYVER="3.12"
ROOT="$(cd "$KIT_DIR/.." && pwd)"
WEIGHTS="../downloads/nvidia_weights/fast/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
while [ $# -gt 0 ]; do
  case "$1" in
    --all) DO_CODE=1; DO_WHEELS=1; DO_DATA=1; shift ;;
    --code) DO_CODE=1; shift ;;
    --wheels) DO_WHEELS=1; shift ;;
    --data) DO_DATA=1; shift ;;
    --job) JOBS+=("$2"); shift 2 ;;
    --pyver) PYVER="$2"; shift 2 ;;
    --weights) WEIGHTS="$2"; shift 2 ;;
    *) fail "opcion desconocida: $1" ;;
  esac
done
[ "$DO_CODE$DO_WHEELS$DO_DATA" != "000" ] || [ "${#JOBS[@]}" -gt 0 ] || fail "nada que hacer: use --all, --code, --wheels, --data o --job ID:KIND"
[[ "$PYVER" =~ ^3\.[0-9]{1,2}$ ]] || fail "--pyver: por ejemplo 3.12"
require_filled PROJECT_ID BUCKET
STAGE=".stage/$(date +%Y%m%d_%H%M%S)"   # new folder per staging (nothing is overwritten); relative to the kit
                                        # (common.sh cd's there): safe for gcloud on Windows Git Bash
GB="gs://$BUCKET"

for j in "${JOBS[@]}"; do
  id="${j%%:*}"; kind="${j#*:}"
  [[ "$id" =~ ^[a-z][a-z0-9-]{0,40}$ ]] || fail "--job $j: el ID va en minusculas, cifras y guiones (como run_job.sh)"
  [ -f "jobs/$kind/job.sh" ] || fail "--job $j: no existe jobs/$kind/job.sh (speedtest | resume_test | train | e2_equiv | ws2shared_smoke | pilot_e1)"
  if [ "$kind" = train ]; then   # a study training job is uploaded only if study_gates.py allows it
    [[ "$id" =~ -ws2s($|-) ]] && v=gcp-l4x1-shared || v=gcp-l4x2
    "$PY" -B study_gates.py check --job "$id" --venue "$v" --provisioning standard \
      || fail "--job $j: las reglas del estudio no lo permiten (registro, sede, f; ver study_gates.py)"
    "$PY" -B launch_check.py || fail "--job $j: algun archivo que decide los lanzamientos no es el registrado"
  fi
done

if [ "$DO_CODE$DO_DATA" = "00" ] && [ "${#JOBS[@]}" -eq 0 ]; then
  # --wheels alone (e.g. from Cloud Shell, which holds only gcp_kit/): the wheels do not depend on the registered
  # files, and stage_tools.py wheels checks them against requirements_p6.txt below. Code/data keep the full check.
  say "== 1. Solo ruedas: la comprobacion de los archivos registrados se hace al subir codigo y datos"
else
say "== 1. Lista de lo que va al cubo y comprobacion local de huellas (solo lectura)"
"$PY" -B stage_tools.py list --root "$ROOT" --weights "$WEIGHTS" --pyver "$PYVER" \
  || fail "algun archivo registrado no coincide con su huella, o falta algo: no se sube nada."
fi
check_identity

if [ "$DO_CODE" = 1 ]; then
  step "Codigo de NVIDIA en el commit fijado, archivo por archivo, con su huella git" \
    "$PY" -B stage_tools.py nvidia --out "$STAGE/code/nvidia"
  step "Prueba de los parches sobre ese codigo (texto; no ejecuta nada de NVIDIA)" \
    "$PY" -B ../data_prep/test_nvidia_patches_p6.py "$STAGE/code/nvidia/Ising-Decoding"
  step "Nuestros archivos (todos comprobados contra un MANIFEST registrado)" \
    "$PY" -B stage_tools.py ours --root "$ROOT" --out "$STAGE/code"
  step "Paquete reproducible con su lista de huellas" \
    "$PY" -B stage_tools.py tar --src "$STAGE/code" --out "$STAGE/p6_code.tar.gz"
  if [ "${PRINT_ONLY:-0}" != "1" ]; then   # only the registered code package goes up
    want="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["code_manifest_sha256"])' \
            ../osf_registration/2026-12-05_preregistration/EXPECTED_HASHES.json)"
    got="$(sha256sum "$STAGE/code/STAGE_MANIFEST.sha256" | cut -c1-64)"
    [ "$got" = "$want" ] || fail "el paquete de codigo ($got) no es el registrado ($want): no se sube."
  fi
  step "Subir el paquete de codigo" G storage cp "$STAGE/p6_code.tar.gz" "$GB/code/p6_code.tar.gz"
  step "Subir su lista de huellas (la usa run_job.sh para la puerta de reanudacion)" \
    G storage cp "$STAGE/code/STAGE_MANIFEST.sha256" "$GB/code/STAGE_MANIFEST.sha256"
  if [ "${PRINT_ONLY:-0}" != "1" ]; then
    l="$(G storage hash "$STAGE/p6_code.tar.gz" --skip-md5 --format='value(crc32c_hash)')"
    r="$(G storage objects describe "$GB/code/p6_code.tar.gz" --format='value(crc32c_hash)')"
    [ "$l" = "$r" ] || fail "el paquete subido no coincide (crc32c local $l, cubo $r)"
    say "paquete de codigo comprobado en el cubo (crc32c $r)"
  fi
fi

if [ "$DO_WHEELS" = 1 ]; then
  # every manylinux tag up to glibc 2.35 (Ubuntu 22.04 VM image); e.g. nvidia-nccl-cu12 2.28.9 ships only as 2_18
  PLAT=(); for t in 35 34 33 32 31 30 29 28 27 26 25 24 23 22 21 20 19 18 17; do PLAT+=(--platform "manylinux_2_${t}_x86_64"); done
  PLAT+=(--platform manylinux2014_x86_64 --platform linux_x86_64)
  step "antlr4-python3-runtime 4.9.3 solo existe como fuente: se empaqueta como rueda pura (segundos)" \
    "$PY" -m pip wheel --no-deps --no-binary=:all: antlr4-python3-runtime==4.9.3 -w "$STAGE/wheels"
  step "Descargar las ruedas fijadas para Python $PYVER (Linux x86_64), con sus dependencias" \
    "$PY" -m pip download --dest "$STAGE/wheels" --only-binary=:all: --implementation cp --python-version "$PYVER" \
      "${PLAT[@]}" --find-links "$STAGE/wheels" --extra-index-url https://download.pytorch.org/whl/cu128 \
      -r jobs/requirements_p6.txt
  step "pip mismo (por si la imagen no trae ensurepip)" \
    "$PY" -m pip download --dest "$STAGE/wheels" --only-binary=:all: --no-deps pip
  step "Lista de huellas de las ruedas y comprobacion de que no falta ninguna fijada" \
    "$PY" -B stage_tools.py wheels --dir "$STAGE/wheels" --req jobs/requirements_p6.txt --pyver "$PYVER"
  step "Subir las ruedas" G storage rsync -r "$STAGE/wheels" "$GB/wheels"
fi

if [ "$DO_DATA" = 1 ]; then
  step "Pesos publicados (huella 22db7ad2...0a05) y casos convertidos, con DATA_MANIFEST.sha256" \
    "$PY" -B stage_tools.py data --root "$ROOT" --weights "$WEIGHTS" --out "$STAGE/data"
  step "Subir los datos (cubo privado)" G storage rsync -r "$STAGE/data" "$GB/data"
fi

for j in "${JOBS[@]}"; do
  id="${j%%:*}"; kind="${j#*:}"
  step "Subir el guion del trabajo $id ($kind)" G storage cp "jobs/$kind/job.sh" "$GB/jobs/$id/job.sh"
done

step "Lo que hay ahora en el cubo" G storage ls -l -r "$GB/code" "$GB/data" "$GB/jobs"
say "Hecho. Nada se ha lanzado; las maquinas se crean solo con run_job.sh."
