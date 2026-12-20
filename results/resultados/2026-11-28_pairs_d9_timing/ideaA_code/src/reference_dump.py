#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reference_dump.py -- THE ONE SCRIPT THAT IMPORTS AND RUNS NVIDIA'S CODE.
Run it on the cloud machine only, never on the laptop.

It needs: a clone of github.com/NVIDIA/Ising-Decoding at the pinned commit, the weight
files (downloaded by the researcher), and torch + stim + pymatching + safetensors +
omegaconf (+ hydra-core for NVIDIA's entry point).  It downloads nothing and imports
nothing from the researcher's own pipeline (the folder of this script is removed from
sys.path before NVIDIA's packages are imported, because NVIDIA has a package called
"model" and so do we).

It WORKS without a graphics card (exact tier only), but NVIDIA's deployed arithmetic
(16-bit floating point on a graphics card) exists only on a graphics card: with
--device auto (the default) a CUDA device is used when there is one.

For every case (model, distance, rounds, p) and every basis it writes:
    <B>/circuit.stim              str() of NVIDIA's stim circuit
    <B>/circuit_nvidia_raw.txt    the raw text NVIDIA's builder produced
    <B>/dem_decomposed.dem        the detector error model the runner hands to PyMatching
    <B>/dets.npy, <B>/obs.npy     N TEST shots sampled with a fixed Stim seed (uint8)
    <B>/pm_baseline_pred.npy      PyMatching alone on those shots
    <B>/aux_dets.npy, aux_obs.npy AUXILIARY shots: row 0 is the all-zero syndrome (stop
                                  rule 2 on NVIDIA's own module); rows 1.. are CALIBRATION
                                  shots sampled with a different seed (disjoint from the
                                  test shots; they fix the margin of stop rule 1b)
    <B>/aux_pm_baseline_pred.npy  PyMatching alone on the auxiliary shots
    <B>/maps.npz                  NVIDIA's parity matrices, grid maps and presence weights
    <B>/trainX_all.npy            the network input NVIDIA's code built, for EVERY test shot
    <B>/aux_trainX_all.npy        the same for every auxiliary shot (stop rule 1a compares the
                                  inputs on all shots, not on a sample); saved from the first
                                  variant that ran, every later variant is compared with it
    <B>/<variant>/...             test shots: thresholded decisions (all shots, bit-packed),
                                  pre_L, residual syndromes, PyMatching's prediction on the
                                  residual, final prediction, logits (first shots; ALL shots
                                  for the 16-bit variants); the same for the auxiliary shots
                                  with the logits of every shot (aux_*.npy)
    stim_samples/                 the test shots in NVIDIA's own offline file format
    runner_unmodified_compile1/   output of NVIDIA's UNMODIFIED program on those shots, with
    runner_unmodified_compile0/   torch.compile on (NVIDIA's default) and off
    case.json                     parameters, statuses, timings

Variants (all use NVIDIA's model class, NVIDIA's SafeTensors loader and NVIDIA's
PreDecoderMemoryEvalModule; a forward hook only READS the model's input and output):
    fp64                 the loaded model converted with .double(), input cast to double,
                         autocast off.  The exact-comparison tier (rounding ~1e-13).  Never
                         truncated: a run that cannot finish is a failure, not a short run.
    fp32                 the loaded model converted with .float(), autocast off.  Information.
    asshipped            fp16 weights, enable_fp16 = True, channels_last_3d, torch.compile
                         ON: exactly what NVIDIA's runner does by default.  On CUDA this is
                         the deployed 16-bit arithmetic.  Skipped on a CPU.  "torch_compile"
                         in the status only says that torch.compile was CALLED; what it
                         returned is examined after the warm-up call and recorded as
                         "torch_compile_confirmed" (True = the module is wrapped by
                         torch.compile, False = it is not, None = not checked).
    asshipped_nocompile  the same with torch.compile off (PREDECODER_TORCH_COMPILE=0, NVIDIA's
                         own switch).  On CUDA: deployed arithmetic, eager mode.  On a CPU
                         PyTorch's autocast computes in bfloat16, which is NOT the deployed
                         arithmetic (information only).
    fp16auto             CPU only, information: autocast forced to float16.
NVIDIA's unmodified program is run through its own launcher (code/scripts/local_run.sh, a
separate process in its own session, so that a launcher that hangs is killed together with
everything it started) when there is a graphics card; if the launcher fails, through the
function its entry point calls (workflows.run.run_surface) in this process.

The three variables NVIDIA's launcher exports before it starts Python (local_run.sh:229-231:
HDF5_USE_FILE_LOCKING=FALSE, CUDNN_V8_API_ENABLED=1, OMP_NUM_THREADS=$(nproc)) are set in this
process too, before numpy and PyTorch are imported, so that the hooked variants and the
unmodified program run under the same environment.

Differences from a plain run of the shipped launcher, all deliberate and recorded:
    * the shots are sampled here with a SEEDED Stim sampler (NVIDIA's sampler is unseeded)
      and handed to NVIDIA's code through its own offline file format;
    * GPUS=1 and PREDECODER_INFERENCE_NUM_WORKERS=0 (data loading only; no arithmetic);
    * PREDECODER_INFERENCE_LATENCY_SAMPLES=0 (skips a timing loop).

Session 2 (PLAN_SESION_2.md section 2, confirmation step 2; added 2026-11-17): with --shots-file
the test shots of each basis are READ from a .npz file (arrays dets_<B> (shots, detectors) and
obs_<B> (shots, 1), values 0/1: the syndromes of the hits of src/search_multi.py) instead of being
sampled; --shots must equal the number of rows.  Everything else is unchanged: the same variants,
NVIDIA's unmodified program on the same shots through its offline file format, the zero syndrome
as auxiliary shot 0 (use --calib-shots 0: no calibration shots are needed there).  Without
--shots-file the behaviour is exactly that of session 1.

Session 4 (PLAN_SESION_4.md section 3, added 2026-11-20): --no-zero-row (only with --shots-file and
--calib-shots 0) drops the all-zero auxiliary row, so that NVIDIA's code runs on no row that is not a
hit of the file (the author's yes of 2026-11-20 covers the hits only; stop rule 2 on NVIDIA's module
stands from session 1).  The auxiliary set is then empty: its arrays are written with 0 rows, the
variants record "zero_syndrome": null, and MANIFEST.json and case.json say "no_zero_row": true.  The
warm-up of the compiled variant uses the first row of the file (a hit), as before.  Without the switch
nothing changes for sessions 1-3.

Exit code: 0 = every case has a complete exact tier; 2 = something is missing
(see MANIFEST.json); 1 = crash.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
import types

SCHEMA = 4          # 4 (round 4): the compiled variant records what torch.compile returned
PINNED_COMMIT = "12bbeb13c5cfc1a064171ac91b07aea61f2eaae8"
CANDIDATE_CONFIGS = ("config_public", "config_qec_decoder_r9_fp8", "config_qec_decoder_r13_fp8")
ALL_VARIANTS = ("fp64", "fp32", "asshipped", "asshipped_nocompile", "fp16auto")
DEPLOYED_VARIANTS = ("asshipped", "asshipped_nocompile")
RUNNERS = (("compile1", 1, "asshipped"), ("compile0", 0, "asshipped_nocompile"))
CALIB_SEED_OFFSET = 5000000
_T0 = time.time()


# ----------------------------------------------------------------------------
# small self-contained helpers (no import from the researcher's pipeline)
# ----------------------------------------------------------------------------

def log(*parts):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sys.stdout.write("[%s +%8.1fs] %s\n" % (stamp, time.time() - _T0, " ".join(str(p) for p in parts)))
    sys.stdout.flush()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_array(np, arr):
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(("%s|%r|" % (a.dtype.str, a.shape)).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def _jsonable(o):
    try:
        import numpy as _np
        if isinstance(o, _np.integer):
            return int(o)
        if isinstance(o, _np.floating):
            return float(o)
        if isinstance(o, _np.bool_):
            return bool(o)
        if isinstance(o, _np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return repr(o)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_jsonable)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_npy(np, path, arr):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(arr))
    os.replace(tmp, path)


def write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def tail_text(path, n_lines=40):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        return lines[-n_lines:]
    except Exception as exc:
        return ["<cannot read %s: %r>" % (path, exc)]


def git_head(repo):
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=60)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    try:
        with open(os.path.join(repo, ".git", "HEAD"), "r", encoding="utf-8") as f:
            txt = f.read().strip()
        if txt.startswith("ref:"):
            ref = txt.split(None, 1)[1].strip()
            with open(os.path.join(repo, ".git", ref), "r", encoding="utf-8") as f:
                return f.read().strip()
        return txt
    except Exception:
        return "unknown"


def die(msg, code=1):
    log("FATAL: " + msg)
    sys.exit(code)


def seed_for(base, d, T, p, basis):
    """Deterministic Stim seed of one (distance, rounds, p, basis); independent of the model.
    The calibration shots of the same case use this value + CALIB_SEED_OFFSET."""
    return int(base) + 100000 * int(d) + 1000 * int(T) + 10 * int(round(float(p) * 10000)) + (0 if basis == "X" else 1)


# ----------------------------------------------------------------------------
# the environment and the processes of NVIDIA's launcher
# ----------------------------------------------------------------------------

def mirror_launcher_environment():
    """NVIDIA's launcher exports three variables before it starts Python
    (code/scripts/local_run.sh:229-231): HDF5_USE_FILE_LOCKING=FALSE, CUDNN_V8_API_ENABLED=1 and
    OMP_NUM_THREADS="$(nproc)".  The hooked variants run in THIS process, so the same three are
    set here.  It must be called before numpy and PyTorch are imported (OMP_NUM_THREADS is read
    when the OpenMP runtime starts).  The value of OMP_NUM_THREADS is taken from the same
    `nproc` command the launcher runs; the launcher, started later with this environment, then
    computes the same number.  Returns what was set and what was there before."""
    names = ("HDF5_USE_FILE_LOCKING", "CUDNN_V8_API_ENABLED", "OMP_NUM_THREADS")
    before = dict((k, os.environ.get(k)) for k in names)
    nproc = None
    source = "nproc"
    try:
        out = subprocess.run(["nproc"], capture_output=True, text=True, timeout=30)
        if out.returncode == 0 and out.stdout.strip().isdigit():
            nproc = int(out.stdout.strip())
    except Exception:
        nproc = None
    if nproc is None or nproc < 1:
        source = "os.sched_getaffinity (the nproc command was not usable)"
        try:
            nproc = len(os.sched_getaffinity(0))
        except Exception:
            nproc = os.cpu_count() or 1
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    os.environ["CUDNN_V8_API_ENABLED"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(int(nproc))
    return {"set": dict((k, os.environ[k]) for k in names), "before": before, "omp_num_threads_from": source,
            "launcher_lines": "code/scripts/local_run.sh:229-231"}


_LAUNCHERS = set()        # Popen objects of NVIDIA's launcher that may still be running


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def kill_launcher(proc, grace_s=20.0):
    """Stop NVIDIA's launcher AND everything it started.  The launcher is started as the leader
    of its own session, so its process group holds bash, the Python program it runs and `tee`:
    SIGTERM to the whole group, then SIGKILL to whatever is left after grace_s seconds.
    Returns a short description of what was needed."""
    if not hasattr(os, "killpg"):
        try:
            proc.kill()
        except Exception:
            pass
        return "no process groups on this system: only the launcher itself was killed"
    pgid = proc.pid
    proc.poll()                                    # reap the launcher if it has ended
    if not _group_alive(pgid):
        return "no process left"
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return "no process left"
    except Exception as exc:
        return "SIGTERM to the process group failed: %r" % (exc,)
    t_end = time.time() + float(grace_s)
    while time.time() < t_end:
        proc.poll()
        if not _group_alive(pgid):
            return "ended after SIGTERM"
        time.sleep(0.5)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return "ended after SIGTERM"
    except Exception as exc:
        return "SIGKILL to the process group failed: %r" % (exc,)
    try:
        proc.wait(timeout=30)
    except Exception:
        pass
    return "SIGKILL was needed"


def _on_sigterm(signum, _frame):
    """The session script bounds every step with `timeout`, which sends SIGTERM to this driver.
    NVIDIA's launcher runs in its own session, out of reach of that signal, so it is killed
    here before the driver exits (otherwise it would keep the graphics card and could later
    overwrite files of the dump)."""
    for proc in list(_LAUNCHERS):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
    if _LAUNCHERS:
        time.sleep(5.0)
        for proc in list(_LAUNCHERS):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    try:
        log("terminated by signal %d; NVIDIA's launcher processes were stopped first (%d running)"
            % (int(signum), len(_LAUNCHERS)))
    except Exception:
        pass
    os._exit(128 + int(signum))


# ----------------------------------------------------------------------------
# imports of third-party packages and of NVIDIA's code
# ----------------------------------------------------------------------------

def import_everything(code_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p if p else os.getcwd()) != here]
    sys.path.insert(0, code_dir)

    N = types.SimpleNamespace()
    import numpy as np
    import torch
    import stim
    import pymatching
    from omegaconf import OmegaConf
    N.np, N.torch, N.stim, N.pymatching, N.OmegaConf = np, torch, stim, pymatching, OmegaConf

    # ---- NVIDIA's code (Apache-2.0), imported unmodified -------------------
    from qec.noise_model import NoiseModel, resolve_test_noise_model
    from qec.surface_code.memory_circuit import MemoryCircuit
    from qec.surface_code.stim_sample_io import (
        build_stim_sample_metadata, write_metadata_json, write_stim_detector_samples)
    from qec.surface_code.data_mapping import (
        normalized_weight_mapping_Xstab_memory, normalized_weight_mapping_Zstab_memory)
    from workflows.config_validator import apply_public_defaults_and_model, validate_public_config
    from export.safetensors_utils import load_safetensors
    from evaluation.logical_error_rate import (
        PreDecoderMemoryEvalModule, _build_stab_maps, sample_predictions)
    N.NoiseModel, N.resolve_test_noise_model = NoiseModel, resolve_test_noise_model
    N.MemoryCircuit = MemoryCircuit
    N.build_stim_sample_metadata = build_stim_sample_metadata
    N.write_metadata_json = write_metadata_json
    N.write_stim_detector_samples = write_stim_detector_samples
    N.w_x_fn = normalized_weight_mapping_Xstab_memory
    N.w_z_fn = normalized_weight_mapping_Zstab_memory
    N.apply_public_defaults_and_model = apply_public_defaults_and_model
    N.validate_public_config = validate_public_config
    N.load_safetensors = load_safetensors
    N.PreDecoderMemoryEvalModule = PreDecoderMemoryEvalModule
    N._build_stab_maps = _build_stab_maps
    N.sample_predictions = sample_predictions
    for name in ("model", "evaluation", "workflows", "qec", "export"):
        f = getattr(sys.modules.get(name), "__file__", None) or ""
        if not os.path.abspath(f).startswith(os.path.abspath(code_dir)):
            die("package %r was imported from %r, not from NVIDIA's code folder %r" % (name, f, code_dir))

    class CastInput(torch.nn.Module):
        """Driver-side wrapper: casts the model input to the dtype of a converted model."""

        def __init__(self, inner, dtype):
            super().__init__()
            self.inner = inner
            self._dtype = dtype

        def forward(self, x):
            return self.inner(x.to(self._dtype))

    class ForceAutocast(torch.nn.Module):
        """Driver-side wrapper: runs the model inside an autocast context of a chosen dtype."""

        def __init__(self, inner, device_type, dtype):
            super().__init__()
            self.inner = inner
            self._device_type = device_type
            self._dtype = dtype

        def forward(self, x):
            with torch.autocast(device_type=self._device_type, dtype=self._dtype, enabled=True):
                return self.inner(x)

    N.CastInput, N.ForceAutocast = CastInput, ForceAutocast
    return N


def collect_versions(N, repo, code_dir, commit, device, launcher_env=None):
    torch = N.torch
    v = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": N.np.__version__,
        "torch": torch.__version__,
        "stim": getattr(N.stim, "__version__", "unknown"),
        "pymatching": getattr(N.pymatching, "__version__", "unknown"),
        "nvidia_repo": repo,
        "nvidia_commit": commit,
        "device": str(device),
        "torch_num_threads": int(torch.get_num_threads()),
        "cuda_available": bool(torch.cuda.is_available()),
        "driver_sha256": sha256_file(os.path.abspath(__file__)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "launcher_environment_mirrored": launcher_env,
    }
    for name in ("safetensors", "omegaconf", "hydra", "scipy", "networkx", "matplotlib", "mpmath", "triton"):
        try:
            mod = __import__(name)
            v[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            v[name] = "not importable: %r" % (exc,)
    probes = (
        ("torch_config", lambda: torch.__config__.show()),
        ("torch_cuda_version", lambda: torch.version.cuda),
        ("cudnn_version", lambda: torch.backends.cudnn.version()),
        ("cudnn_enabled", lambda: bool(torch.backends.cudnn.enabled)),
        ("cudnn_benchmark", lambda: bool(torch.backends.cudnn.benchmark)),
        ("cudnn_deterministic", lambda: bool(torch.backends.cudnn.deterministic)),
        ("default_allow_tf32_matmul", lambda: bool(torch.backends.cuda.matmul.allow_tf32)),
        ("default_allow_tf32_cudnn", lambda: bool(torch.backends.cudnn.allow_tf32)),
        ("gpu_count", lambda: int(torch.cuda.device_count())),
        ("gpu_name", lambda: torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        ("gpu_names_all", lambda: [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]),
        ("gpu_compute_capability", lambda: (list(torch.cuda.get_device_capability(0))
                                            if torch.cuda.is_available() else None)),
        ("mkldnn_available", lambda: bool(torch.backends.mkldnn.is_available())),
        ("autocast_cpu_default_dtype", lambda: str(torch.get_autocast_dtype("cpu"))),
        ("autocast_cuda_default_dtype", lambda: str(torch.get_autocast_dtype("cuda"))),
        ("which_gcc", lambda: shutil.which("gcc")),
        ("which_gxx", lambda: shutil.which("g++")),
        ("which_bash", lambda: shutil.which("bash")),
        ("which_nvidia_smi", lambda: shutil.which("nvidia-smi")),
    )
    for label, fn in probes:
        try:
            v[label] = fn()
        except Exception as exc:
            v[label] = "unavailable: %r" % (exc,)
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
            v["nvidia_smi"] = out.stdout.splitlines()
        except Exception as exc:
            v["nvidia_smi"] = ["unavailable: %r" % (exc,)]
    cpu = {"logical_cpus": os.cpu_count()}
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name") and "model_name" not in cpu:
                    cpu["model_name"] = line.split(":", 1)[1].strip()
                if line.startswith("flags") and "flags_of_interest" not in cpu:
                    flags = set(line.split(":", 1)[1].split())
                    wanted = ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl",
                              "avx512_bf16", "avx512_fp16", "amx_bf16", "amx_tile")
                    cpu["flags_of_interest"] = sorted(x for x in wanted if x in flags)
    except Exception as exc:
        cpu["error"] = repr(exc)
    v["cpu"] = cpu
    # SHA-256 of every NVIDIA source file that was imported, and of the shipped configurations
    files = {}
    root = os.path.abspath(code_dir) + os.sep
    for _name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and os.path.abspath(f).startswith(root) and os.path.isfile(f):
            files[os.path.relpath(os.path.abspath(f), repo).replace(os.sep, "/")] = sha256_file(f)
    for name in CANDIDATE_CONFIGS:
        path = os.path.join(repo, "conf", name + ".yaml")
        if os.path.isfile(path):
            files["conf/%s.yaml" % (name,)] = sha256_file(path)
    launcher = os.path.join(repo, "code", "scripts", "local_run.sh")
    if os.path.isfile(launcher):
        files["code/scripts/local_run.sh"] = sha256_file(launcher)
    v["nvidia_files_sha256"] = files
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=180)
        v["pip_freeze"] = out.stdout.splitlines()
    except Exception as exc:
        v["pip_freeze"] = ["unavailable: %r" % (exc,)]
    return v


# ----------------------------------------------------------------------------
# configuration, circuit, sampling
# ----------------------------------------------------------------------------

def pick_config(N, conf_dir, p):
    """(config name, p_override).  A shipped YAML whose 25-parameter dict is the single-p
    mapping of p is used as is (p_override None); otherwise config_public is used with
    data.noise_model replaced by NVIDIA's single-p shorthand {p: value}."""
    for name in CANDIDATE_CONFIGS:
        path = os.path.join(conf_dir, name + ".yaml")
        if not os.path.isfile(path):
            continue
        nm = N.OmegaConf.select(N.OmegaConf.load(path), "data.noise_model")
        if nm is None:
            continue
        dct = N.OmegaConf.to_container(nm, resolve=True)
        if not isinstance(dct, dict) or "p_prep_X" not in dct:
            continue
        ok = (abs(float(dct.get("p_prep_X", -1.0)) - 2.0 * p / 3.0) < 1e-12
              and abs(float(dct.get("p_idle_cnot_X", -1.0)) - p / 3.0) < 1e-12
              and abs(float(dct.get("p_cnot_IX", -1.0)) - p / 15.0) < 1e-12)
        if ok:
            return name, None
    return "config_public", float(p)


def build_cfg(N, conf_dir, config_name, model_id, d, T, p_override):
    """The configuration object exactly as NVIDIA's entry point builds it
    (code/workflows/run.py:189-192): load the YAML, set the user-level fields, validate,
    merge the hidden defaults.  Same steps as code/tests/test_inference_public_model.py:112-123."""
    cfg = N.OmegaConf.load(os.path.join(conf_dir, config_name + ".yaml"))
    cfg.model_id = model_id
    cfg.distance = int(d)
    cfg.n_rounds = int(T)
    cfg.workflow.task = "inference"
    if p_override is not None:
        cfg.data.noise_model = {"p": float(p_override)}
    spec = N.validate_public_config(cfg)
    return N.apply_public_defaults_and_model(cfg, spec)


def build_memory_circuit(N, merged, basis, noise_model=None):
    """NVIDIA's circuit, built with the call of code/data/datapipe_stim.py:144-156."""
    nm_mode = "given"
    if noise_model is None:
        noise_model, nm_mode = N.resolve_test_noise_model(merged)      # code/data/factory.py:90
    if noise_model is None:
        raise RuntimeError("the configuration resolved to no noise model")
    p_placeholder = float(noise_model.get_max_probability())
    circ = N.MemoryCircuit(
        distance=int(merged.distance),
        idle_error=p_placeholder,
        sqgate_error=p_placeholder,
        tqgate_error=p_placeholder,
        spam_error=(2.0 / 3.0) * p_placeholder,
        n_rounds=int(merged.n_rounds),
        basis=basis,
        code_rotation=str(merged.data.code_rotation).upper(),
        noise_model=noise_model,
        add_boundary_detectors=True,
    )
    circ.set_error_rates()
    return circ, noise_model, nm_mode


def sample_dets_and_obs(N, stim_circuit, seed, n):
    """n shots as (n, detectors + observables) uint8: NVIDIA's two calls
    (datapipe_stim.py:157-166) with a seed added to the first."""
    np = N.np
    meas = stim_circuit.compile_sampler(seed=int(seed)).sample(shots=int(n))
    converter = stim_circuit.compile_m2d_converter()
    return np.ascontiguousarray(
        np.asarray(converter.convert(measurements=meas, append_observables=True), dtype=np.uint8))


def auxiliary_rows(k_cal, no_zero_row=False):
    """(number of auxiliary shots, index of the first calibration shot): row 0 is the all-zero syndrome
    (stop rule 2 on NVIDIA's own module) unless --no-zero-row (session 4: NVIDIA's code runs on the hits
    only), then the k_cal calibration shots."""
    first = 0 if no_zero_row else 1
    return first + int(k_cal), first


def _empty_set_result(np, ndet, nvox, logits_tail, inputs_tail, logits_dtype):
    """The result of run_variant's run_set on a set of 0 shots (session 4, --no-zero-row: the auxiliary set is
    empty), with every array present and of 0 rows, so that the files of a variant keep their names."""
    return {"n": 0, "residual": np.zeros((0, int(ndet)), dtype=np.uint8), "preL": np.zeros(0, dtype=np.uint8),
            "pm": np.zeros(0, dtype=np.uint8), "final": np.zeros(0, dtype=np.uint8),
            "min_abs": np.zeros(0, dtype=np.float64), "dec_packed": np.zeros((0, (int(nvox) + 7) // 8), dtype=np.uint8),
            "logits": np.zeros((0,) + tuple(logits_tail), dtype=logits_dtype),
            "inputs": np.zeros((0,) + tuple(inputs_tail), dtype=np.float32), "logits_dtype": None,
            "input_dtype": None, "seconds": 0.0}


def read_shots_file(N, path, basis, n, ndet, nobs):
    """Session 2 (--shots-file): the n test shots of one basis read from a .npz file (dets_<B> of
    shape (n, ndet), obs_<B> of shape (n, nobs), values 0/1), returned in the layout of
    sample_dets_and_obs: (n, ndet + nobs) uint8.  Nothing is sampled."""
    np = N.np
    kd, ko = "dets_%s" % (basis,), "obs_%s" % (basis,)
    with np.load(path, allow_pickle=False) as z:
        if kd not in z.files or ko not in z.files:
            raise RuntimeError("%s has no arrays %s and %s (it holds %r)" % (path, kd, ko, sorted(z.files)))
        dets = np.asarray(z[kd])
        obs = np.asarray(z[ko])
    if dets.ndim != 2 or dets.shape != (n, ndet):
        raise RuntimeError("%s: %s has shape %r, expected %r (--shots must equal its number of rows)"
                           % (path, kd, dets.shape, (n, ndet)))
    obs = obs.reshape(dets.shape[0], -1)
    if obs.shape != (n, nobs):
        raise RuntimeError("%s: %s has shape %r, expected %r" % (path, ko, obs.shape, (n, nobs)))
    if not (np.isin(dets, (0, 1)).all() and np.isin(obs, (0, 1)).all()):
        raise RuntimeError("%s: detection events and observables must be 0 or 1" % (path,))
    return np.ascontiguousarray(np.concatenate([dets.astype(np.uint8), obs.astype(np.uint8)], axis=1))


# ----------------------------------------------------------------------------
# one variant of the network on one basis
# ----------------------------------------------------------------------------

def _keep_dtype(np, torch, dt):
    """numpy dtype that stores logits of torch dtype dt exactly."""
    if dt == torch.float64:
        return np.float64
    if dt == torch.float16:
        return np.float16
    return np.float32            # float32, and bfloat16 (every bfloat16 value is a float32)


def _dynamo_counters():
    """PyTorch's own counters of compiled frames and graphs (torch._dynamo.utils.counters, a
    private interface): ({"frames_total", "frames_ok", "unique_graphs"}, None), or (None, reason)
    when they cannot be read.  Information only: no verdict depends on them."""
    try:
        from torch._dynamo.utils import counters
        frames = counters["frames"]
        stats = counters["stats"]
        return {"frames_total": int(frames.get("total", 0)), "frames_ok": int(frames.get("ok", 0)),
                "unique_graphs": int(stats.get("unique_graphs", 0))}, None
    except Exception as exc:
        return None, "%s: %s" % (type(exc).__name__, exc)


def compiled_module_evidence(before, after, counters_before):
    """What torch.compile returned, examined AFTER the warm-up call.  NVIDIA's code sets its flag
    when it calls torch.compile (logical_error_rate.py:962-967); that call returns at once and
    compiles nothing by itself, so the flag does not show that the compiled mode ran.
      class_after_warmup     class of the object NVIDIA's module runs as its network
      is_optimized_module    NVIDIA's own test (logical_error_rate.py:61-67): an instance of
                             torch._dynamo.eval_frame.OptimizedModule; None when that class
                             cannot be imported
      same_object_as_before  True when torch.compile handed back the very object it was given
      confirmed              True  = the module is wrapped by torch.compile (confirmed_by says
                                     how: the isinstance test, or, when the class cannot be
                                     imported, its name and module);
                             False = it is not (the run was an eager run under another name);
                             None  = NOT CHECKED
      graphs_compiled_during_warmup, frames_compiled_during_warmup
                             from PyTorch's private counters; None = NOT CHECKED.  Information."""
    ev = {"class_after_warmup": "%s.%s" % (type(after).__module__, type(after).__qualname__),
          "class_before_compile": "%s.%s" % (type(before).__module__, type(before).__qualname__),
          "same_object_as_before": bool(after is before), "is_optimized_module": None,
          "is_optimized_module_error": None, "confirmed": None,
          "dynamo_counters_before_warmup": counters_before, "dynamo_counters_after_warmup": None,
          "dynamo_counters_error": None, "graphs_compiled_during_warmup": None,
          "frames_compiled_during_warmup": None}
    try:
        from torch._dynamo.eval_frame import OptimizedModule
        ev["is_optimized_module"] = bool(isinstance(after, OptimizedModule))
    except Exception as exc:
        ev["is_optimized_module_error"] = "%s: %s" % (type(exc).__name__, exc)
    if ev["is_optimized_module"] is True:
        ev["confirmed"] = True
        ev["confirmed_by"] = "isinstance of torch._dynamo.eval_frame.OptimizedModule"
    elif ev["same_object_as_before"] or ev["is_optimized_module"] is False:
        ev["confirmed"] = False
    elif type(after).__name__ == "OptimizedModule" and str(type(after).__module__).startswith("torch._dynamo"):
        ev["confirmed"] = True                 # the class could not be imported; its name and module are these
        ev["confirmed_by"] = "class name and module (the class itself could not be imported)"
    counters_after, err = _dynamo_counters()
    ev["dynamo_counters_after_warmup"] = counters_after
    ev["dynamo_counters_error"] = err
    if counters_after is not None and counters_before is not None:
        ev["graphs_compiled_during_warmup"] = counters_after["unique_graphs"] - counters_before["unique_graphs"]
        ev["frames_compiled_during_warmup"] = counters_after["frames_ok"] - counters_before["frames_ok"]
    return ev


def run_variant(N, ctx, dev, variant, basis, sets, matcher, det_model, bdir, batch_override=None):
    """sets = {"test": dets uint8 (n, ndet), "aux": dets uint8 (1 + K, ndet)}.
    Returns (status dict, inputs) where inputs is None or {"test": ..., "aux": ...}: the
    network input NVIDIA's code built (float32, (shots, 4, T, d, d)) for the test shots and for
    the auxiliary shots -- every shot with the default --input-shots -1.
    batch_override: batch size to use instead of the configured one (retry after an
    out-of-memory error; the shots are independent of each other, so only the choice of
    library kernel can depend on the batch size)."""
    np, torch = N.np, N.torch
    st = {"variant": variant, "status": "failed", "error": None, "n_shots": 0, "device": str(dev)}
    t_start = time.time()
    handle = None
    module = net = model = None
    inputs_out = None
    tf32_saved = (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))
    try:
        if variant == "fp16auto" and dev.type != "cpu":
            st["status"] = "skipped"
            st["error"] = "fp16auto is a CPU-only variant (on CUDA 'asshipped' already runs in fp16)"
            return st, None
        if variant == "asshipped" and dev.type == "cpu":
            st["status"] = "skipped"
            st["error"] = ("torch.compile on a CPU needs a C++ toolchain, and CPU autocast is bfloat16, "
                           "which is not the deployed arithmetic; use a graphics card")
            return st, None
        model, metadata = N.load_safetensors(ctx.weights_path, model_id=None, device=str(dev))
        cfg = build_cfg(N, ctx.conf_dir, ctx.config_name, ctx.model_id, ctx.d, ctx.T, ctx.p_override)
        cfg.test.meas_basis_test = basis
        quant = metadata.get("quant_format")
        deployed_like = variant in DEPLOYED_VARIANTS
        if deployed_like:
            if quant == "fp16":
                cfg.enable_fp16 = True                         # code/workflows/run.py:773-774
            net = model
        elif variant == "fp16auto":
            cfg.enable_fp16 = True
            net = N.ForceAutocast(model, dev.type, torch.float16)
        elif variant == "fp32":
            cfg.enable_fp16 = False
            net = model.float()
        elif variant == "fp64":
            cfg.enable_fp16 = False
            net = N.CastInput(model.double(), torch.float64)
        else:
            raise ValueError("unknown variant %r" % (variant,))

        # TF32 switches: as NVIDIA's entry point sets them (run.py:194-195) for the as-shipped
        # variants; off for the fp32 / fp64 variants, which must be plain IEEE arithmetic.
        # The previous values are restored in the finally block.
        if deployed_like or variant == "fp16auto":
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.enable_matmul_tf32)
            torch.backends.cudnn.allow_tf32 = bool(cfg.enable_cudnn_tf32)
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        st["allow_tf32"] = {"matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                            "cudnn": bool(torch.backends.cudnn.allow_tf32)}

        net.eval()                                             # logical_error_rate.py:948
        channels_last = False
        try:
            net = net.to(memory_format=torch.channels_last_3d)     # logical_error_rate.py:955-957
            channels_last = True
        except Exception as exc:
            st["channels_last_error"] = repr(exc)
        applied_compile = False
        net_before_compile = net
        counters_before_warmup = None
        compile_evidence = None
        if variant == "asshipped":
            net = torch.compile(net, mode="default")               # logical_error_rate.py:962-967
            applied_compile = True                                 # = torch.compile was CALLED
            counters_before_warmup, _ = _dynamo_counters()
        rotation = str(cfg.data.code_rotation)
        maps = N._build_stab_maps(int(cfg.distance), rotation)     # logical_error_rate.py:1127-1129
        module = N.PreDecoderMemoryEvalModule(net, cfg, maps, dev).to(dev)   # :1134
        module.eval()                                              # :1135

        captured = {}

        def hook(_mod, inputs, output):
            captured["x"] = inputs[0]
            captured["y"] = output

        handle = module.model.register_forward_hook(hook)
        want_tail = (4, int(ctx.T), int(ctx.d), int(ctx.d))

        def run_batch(dets_np, lo, hi):
            captured.clear()
            dets_only = torch.from_numpy(dets_np[lo:hi]).to(device=dev, dtype=torch.uint8).contiguous()
            out = module(dets_only)                                         # :1428
            if "y" not in captured:
                raise RuntimeError("the read-only hook on NVIDIA's network did not fire")
            pre_L = out[:, 0].to(torch.int32)                               # :1429
            residual = out[:, 1:].to(torch.int32)                           # :1430
            if residual.shape[1] != det_model.num_detectors:               # :1433-1437
                raise ValueError("residual has %d columns, the model has %d detectors"
                                 % (residual.shape[1], det_model.num_detectors))
            residual_cpu = residual.to("cpu")                               # :1440
            if dev.type == "cuda":
                torch.cuda.current_stream().synchronize()                   # :1441-1442
            residual_np = residual_cpu.numpy()                              # :1443
            pred_obs = matcher.decode_batch(residual_np)                    # :1457 (int32 array, as in the runner)
            pred_obs_t = torch.as_tensor(pred_obs, dtype=torch.long).view(-1).contiguous()   # :1466-1468
            pre_L_cpu = pre_L.cpu()                                         # :1467
            final_L = (pre_L_cpu + pred_obs_t).remainder_(2)                # :1469
            logits = captured["y"]
            if tuple(int(v) for v in logits.shape[1:]) != want_tail:
                raise ValueError("the network output has shape %r, expected (B, %d, %d, %d, %d)"
                                 % ((tuple(logits.shape),) + want_tail))
            dec = torch.stack([                                             # :736-747
                N.sample_predictions(logits[:, 0], module.th_data, module.sampling_mode, module.temperature_data),
                N.sample_predictions(logits[:, 1], module.th_data, module.sampling_mode, module.temperature_data),
                N.sample_predictions(logits[:, 2], module.th_syn, module.sampling_mode, module.temperature_syn),
                N.sample_predictions(logits[:, 3], module.th_syn, module.sampling_mode, module.temperature_syn),
            ], dim=1)
            return captured["x"], logits, dec, pre_L_cpu, residual_np, pred_obs_t, final_L

        exact_like = variant in ("fp64", "fp32")
        bs = int(batch_override) if batch_override else int(ctx.batch_exact if exact_like else ctx.batch)
        lowprec = not exact_like
        nvox = 4 * int(ctx.T) * int(ctx.d) * int(ctx.d)

        def run_set(label, dets_np, k_logits, k_inputs):
            n = int(dets_np.shape[0])
            ndet = int(dets_np.shape[1])
            k_logits = int(min(max(k_logits, 0), n))
            k_inputs = n if k_inputs < 0 else int(min(k_inputs, n))     # -1 = the input of every shot
            res = {
                "n": n,
                "residual": np.zeros((n, ndet), dtype=np.uint8),
                "preL": np.zeros(n, dtype=np.uint8),
                "pm": np.zeros(n, dtype=np.uint8),
                "final": np.zeros(n, dtype=np.uint8),
                "min_abs": np.zeros(n, dtype=np.float64),
                "dec_packed": np.zeros((n, (nvox + 7) // 8), dtype=np.uint8),
                "logits": None, "inputs": None, "logits_dtype": None, "input_dtype": None,
            }
            t_loop = time.time()
            last_report = t_loop
            for bi, lo in enumerate(range(0, n, bs)):
                hi = min(n, lo + bs)
                B = hi - lo
                t_b = time.time()
                x_in, logits, dec, pre_L_cpu, residual_np, pred_obs_t, final_L = run_batch(dets_np, lo, hi)
                lg64 = logits.detach().to("cpu").to(torch.float64)      # exact for fp16 / bf16 / fp32 / fp64
                if res["logits"] is None:
                    res["logits_dtype"] = str(logits.dtype)
                    res["input_dtype"] = str(x_in.dtype)
                    res["logits"] = np.zeros((k_logits,) + want_tail, dtype=_keep_dtype(np, torch, logits.dtype))
                    res["inputs"] = np.zeros((k_inputs,) + tuple(int(v) for v in x_in.shape[1:]), dtype=np.float32)
                dec_np = dec.detach().to("cpu").to(torch.uint8).contiguous().numpy()
                res["dec_packed"][lo:hi] = np.packbits(dec_np.reshape(B, -1), axis=1)
                res["residual"][lo:hi] = residual_np.astype(np.uint8)
                res["preL"][lo:hi] = pre_L_cpu.numpy().astype(np.uint8)
                res["pm"][lo:hi] = pred_obs_t.numpy().astype(np.uint8)
                res["final"][lo:hi] = final_L.numpy().astype(np.uint8)
                res["min_abs"][lo:hi] = lg64.abs().reshape(B, -1).min(dim=1).values.numpy()
                if lo < k_logits:
                    take = min(hi, k_logits) - lo
                    res["logits"][lo:lo + take] = lg64[:take].contiguous().numpy().astype(res["logits"].dtype)
                if lo < k_inputs:
                    take = min(hi, k_inputs) - lo
                    xin = x_in.detach().to("cpu").to(torch.float32).contiguous().numpy()
                    res["inputs"][lo:lo + take] = xin[:take]
                now = time.time()
                # Fail early instead of running into the step's time limit.  The second batch is
                # used for the projection because the first may include compilation.
                if bi == 1 and ctx.max_variant_min > 0 and hi < n:
                    projected = (now - t_b) / float(B) * float(n - hi) / 60.0
                    if projected > ctx.max_variant_min:
                        raise RuntimeError(
                            "variant %s basis %s (%s shots): %.4f s per shot, about %.0f min still to run, "
                            "more than --max-variant-min %.0f; not started in earnest (nothing is truncated)"
                            % (variant, basis, label, (now - t_b) / float(B), projected, ctx.max_variant_min))
                if now - last_report > 30.0:
                    last_report = now
                    log("    %s %s (%s): %d / %d shots, %.4f s per shot"
                        % (variant, basis, label, hi, n, (now - t_loop) / hi))
            res["seconds"] = time.time() - t_loop
            return res

        k_test_logits = len(sets["test"]) if (lowprec and ctx.lp_logit_shots < 0) else (
            ctx.lp_logit_shots if lowprec else ctx.logit_shots)
        with torch.inference_mode():                                        # :895
            if applied_compile:
                # _maybe_warmup_compile (logical_error_rate.py:561-569, called at :1374)
                with torch.no_grad():
                    warm = torch.as_tensor(sets["test"][:1], dtype=torch.float32, device=dev)
                    module(warm)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                if "y" not in captured:
                    raise RuntimeError("the read-only hook on NVIDIA's compiled network did not fire")
                # What torch.compile returned, examined after the warm-up call (the flag above only
                # says that torch.compile was called).  Never fatal: a failure here is "not checked".
                try:
                    compile_evidence = compiled_module_evidence(net_before_compile, module.model,
                                                                counters_before_warmup)
                except Exception as exc:
                    compile_evidence = {"confirmed": None, "error": "%s: %s" % (type(exc).__name__, exc)}
                log("    %s %s: after the warm-up NVIDIA's module runs %s; wrapped by torch.compile: %s; graphs "
                    "compiled during the warm-up (PyTorch's own counters, information): %s"
                    % (variant, basis, compile_evidence.get("class_after_warmup"),
                       {True: "CONFIRMED", False: "NO"}.get(compile_evidence.get("confirmed"), "NOT CHECKED"),
                       compile_evidence.get("graphs_compiled_during_warmup")
                       if compile_evidence.get("graphs_compiled_during_warmup") is not None else "NOT CHECKED"))
            test = run_set("test", sets["test"], k_test_logits, ctx.input_shots)
            if len(sets["aux"]) > 0:
                aux = run_set("auxiliary", sets["aux"], len(sets["aux"]), ctx.input_shots)
            else:
                # session 4 (--no-zero-row): no auxiliary shot at all; NVIDIA's module runs on the hits only
                aux = _empty_set_result(np, sets["test"].shape[1], nvox, want_tail, test["inputs"].shape[1:],
                                        test["logits"].dtype)

        vdir = os.path.join(bdir, variant)
        os.makedirs(vdir, exist_ok=True)
        save_npy(np, os.path.join(vdir, "decisions_packed.npy"), test["dec_packed"])
        save_npy(np, os.path.join(vdir, "residual.npy"), test["residual"])
        save_npy(np, os.path.join(vdir, "preL.npy"), test["preL"])
        save_npy(np, os.path.join(vdir, "pm_residual_pred.npy"), test["pm"])
        save_npy(np, os.path.join(vdir, "min_abs_logit.npy"), test["min_abs"])
        save_npy(np, os.path.join(vdir, "logits_first.npy"), test["logits"])
        save_npy(np, os.path.join(vdir, "aux_decisions_packed.npy"), aux["dec_packed"])
        save_npy(np, os.path.join(vdir, "aux_residual.npy"), aux["residual"])
        save_npy(np, os.path.join(vdir, "aux_preL.npy"), aux["preL"])
        save_npy(np, os.path.join(vdir, "aux_pm_residual_pred.npy"), aux["pm"])
        save_npy(np, os.path.join(vdir, "aux_final_pred.npy"), aux["final"])
        save_npy(np, os.path.join(vdir, "aux_logits.npy"), aux["logits"])
        save_npy(np, os.path.join(vdir, "final_pred.npy"), test["final"])     # written last: marks the variant complete
        inputs_out = {"test": test["inputs"], "aux": aux["inputs"]}
        zero_row = (not bool(getattr(ctx, "no_zero_row", False))) and int(aux["n"]) > 0
        if zero_row:
            zero_bits = np.unpackbits(aux["dec_packed"][0:1], axis=1, count=nvox)[0]
            zero_syndrome = {
                "decisions_equal_one_all_voxels": int(zero_bits.sum()),
                "residual_weight": int(aux["residual"][0].sum()),
                "pre_L": int(aux["preL"][0]),
                "largest_logit_all_voxels": float(aux["logits"][0].astype(np.float64).max()),
            }
        else:
            zero_syndrome = None            # session 4 (--no-zero-row): no zero-syndrome row was given to NVIDIA's code
        deployed = bool(deployed_like and dev.type == "cuda" and quant == "fp16"
                        and bool(cfg.enable_fp16) and test["logits_dtype"] == "torch.float16")
        st.update({
            "status": "ok",
            "n_shots": int(test["n"]),
            "n_shots_requested": int(len(sets["test"])),
            "n_aux": int(aux["n"]),
            "n_voxels": int(nvox),
            "n_logit_shots": int(test["logits"].shape[0]),
            "n_input_shots": int(test["inputs"].shape[0]),
            "n_aux_input_shots": int(aux["inputs"].shape[0]),
            "batch_size": bs,
            "seconds_per_shot": float(test["seconds"]) / float(max(1, test["n"])),
            "enable_fp16": bool(cfg.enable_fp16),
            "param_dtype": str(next(module.model.parameters()).dtype),
            "logits_dtype": test["logits_dtype"],
            "logits_stored_as": str(test["logits"].dtype),
            "logits_shape": list(want_tail),
            "input_dtype": test["input_dtype"],
            "channels_last_3d": channels_last,
            "th_data": float(module.th_data),
            "th_syn": float(module.th_syn),
            "sampling_mode": str(module.sampling_mode),
            "torch_compile": bool(applied_compile),              # torch.compile was CALLED (NVIDIA's own flag)
            "torch_compile_confirmed": ((compile_evidence or {}).get("confirmed") if applied_compile else None),
            "torch_compile_evidence": compile_evidence,
            "quant_format_metadata": quant,
            "deployed_arithmetic": deployed,
            "logical_errors": int((test["final"] != ctx.obs_test.reshape(-1)[:test["n"]]).sum()),
            "min_abs_logit_overall": float(test["min_abs"].min()),
            "decisions_equal_one": int(np.unpackbits(test["dec_packed"], axis=1, count=nvox).sum()),
            "zero_syndrome": zero_syndrome,
        })
        if not zero_row:
            st["zero_syndrome_row"] = "absent (--no-zero-row, PLAN_SESION_4.md section 3)"
    except Exception as exc:
        st["status"] = "failed"
        st["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:2000])
        st["traceback"] = traceback.format_exc()[-6000:]
        log("    variant %s basis %s on %s FAILED: %s" % (variant, basis, dev, st["error"][:600]))
    finally:
        if handle is not None:
            handle.remove()
        torch.backends.cuda.matmul.allow_tf32 = tf32_saved[0]
        torch.backends.cudnn.allow_tf32 = tf32_saved[1]
        module = net = model = None
        if dev.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        st["seconds"] = time.time() - t_start
    return st, inputs_out


# ----------------------------------------------------------------------------
# NVIDIA's unmodified program on the same shots
# ----------------------------------------------------------------------------

_RUNNER_FILES = ("observables", "pymatching_predictions",
                 "ising_decoding_pymatching_predictions", "predecoder_residual_detectors")


def _collect_runner_files(N, out_dir, bases, t_started):
    """The four arrays NVIDIA's program writes per basis.  Each file must have been written
    during THIS attempt (a file left by an earlier attempt is refused, not reused)."""
    np = N.np
    files = {}
    for b in bases:
        for name in _RUNNER_FILES:
            path = os.path.join(out_dir, "%s_%s.npy" % (b, name))
            if not os.path.isfile(path):
                raise RuntimeError("the program finished but did not write %s" % (path,))
            if os.path.getmtime(path) < t_started - 2.0:
                raise RuntimeError("%s was not written by this run (it is older than the start of the run)" % (path,))
            arr = np.load(path)
            files["%s_%s" % (b, name)] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    return files


def _ler_config_lines(lines):
    return [ln.strip() for ln in lines if "[LER Config]" in ln or "torch.compile not applied" in ln]


def run_launcher(N, ctx, case_dir, out_dir, bases, n_shots, compile_flag, timeout_s):
    """NVIDIA's own launcher, unmodified, in a separate process:
        WORKFLOW=inference ... bash code/scripts/local_run.sh
    (README 'offline decoding'; variables read at local_run.sh:55-66, 83-84, 234-242 and in
    evaluation/inference.py:82-90, data/factory.py:109, evaluation/logical_error_rate.py:120, 138, 963)."""
    st = {"method": "launcher", "status": "failed", "error": None}
    tag = "compile%d" % (compile_flag,)
    log_path = os.path.join(case_dir, "launcher_%s.log" % (tag,))
    env = dict(os.environ)
    for k in ("ONNX_WORKFLOW", "QUANT_FORMAT", "PREDECODER_SDR_NUM_WORKERS", "PREDECODER_EVAL_NUM_WORKERS",
              "PREDECODER_INFERENCE_MEAS_BASIS", "PREDECODER_STIM_STRICT_NOISE",
              "PREDECODER_ENABLE_TIMING_INSTRUMENTATION", "PREDECODER_PYTHON", "TORCH_COMPILE_MODE",
              "PREDECODER_TORCH_COMPILE_MODE", "PREDECODER_MODEL_CHECKPOINT_FILE", "NNODES", "SLURM_NNODES",
              "SLURM_NODEID", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK",
              "BASE_OUTPUT_DIR", "LOG_BASE_DIR", "CODE_ROOT", "PYTHONPATH"):
        env.pop(k, None)
    env.update({
        "WORKFLOW": "inference",
        "CONFIG_NAME": ctx.config_name,
        "DISTANCE": str(int(ctx.d)),
        "N_ROUNDS": str(int(ctx.T)),
        "GPUS": "1",
        "FRESH_START": "0",
        "EXPERIMENT_NAME": "ideaA_%s" % (tag,),
        "EXTRA_PARAMS": "model_id=%s" % (ctx.model_id,),
        "TORCH_COMPILE": str(int(compile_flag)),
        "PREDECODER_TORCH_COMPILE": str(int(compile_flag)),
        "PREDECODER_SAFETENSORS_CHECKPOINT": ctx.weights_path,
        "PREDECODER_STIM_SAMPLES_DIR": os.path.join(case_dir, "stim_samples"),
        "PREDECODER_DECODE_MODE": "ising_decoding_pymatching",
        "PREDECODER_DECODE_OUTPUT_DIR": out_dir,
        "PREDECODER_INFERENCE_NUM_SAMPLES": str(int(n_shots)),
        "PREDECODER_INFERENCE_LATENCY_SAMPLES": "0",
        "PREDECODER_INFERENCE_NUM_WORKERS": "0",
        "PREDECODER_BASE_OUTPUT_DIR": os.path.join(case_dir, "launcher_outputs"),
        "PREDECODER_LOG_BASE_DIR": os.path.join(case_dir, "launcher_logs"),
        "PYTHON_BIN": sys.executable,
        "PATH": os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", ""),
    })
    if len(bases) == 1:
        env["PREDECODER_INFERENCE_MEAS_BASIS"] = bases[0]
    st["environment"] = dict((k, env[k]) for k in sorted(env) if k.startswith("PREDECODER_") or k in (
        "WORKFLOW", "CONFIG_NAME", "DISTANCE", "N_ROUNDS", "GPUS", "FRESH_START", "EXPERIMENT_NAME",
        "EXTRA_PARAMS", "TORCH_COMPILE", "PYTHON_BIN"))
    st["command"] = "bash code/scripts/local_run.sh   (working directory: the clone; own session and process group)"
    st["log"] = log_path
    t_started = time.time()
    proc = None
    try:
        with open(log_path, "w", encoding="utf-8") as lf:
            # start_new_session: the launcher leads its own process group, which holds bash, the
            # Python program it starts and tee.  On a time-out the WHOLE group is killed
            # (kill_launcher); killing bash alone would leave `python run.py` running, holding the
            # graphics card and able to overwrite the runner_unmodified_* files later.
            proc = subprocess.Popen(["bash", os.path.join(ctx.repo, "code", "scripts", "local_run.sh")],
                                    cwd=ctx.repo, env=env, stdin=subprocess.DEVNULL, stdout=lf,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            _LAUNCHERS.add(proc)
            try:
                returncode = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                st["time_out_cleanup"] = kill_launcher(proc)
                raise
        st["returncode"] = int(returncode)
        tail = tail_text(log_path, 1000000)             # the whole log
        st["ler_config_lines"] = _ler_config_lines(tail)
        if returncode != 0:
            st["error"] = "the launcher exited with code %d" % (returncode,)
            st["log_tail"] = tail[-40:]
            return st
        st["files"] = _collect_runner_files(N, out_dir, bases, t_started)
        st["status"] = "ok"
    except subprocess.TimeoutExpired:
        st["error"] = ("the launcher did not finish within %.0f min; its whole process group was stopped (%s)"
                       % (timeout_s / 60.0, st.get("time_out_cleanup")))
        st["log_tail"] = tail_text(log_path, 40)
    except Exception as exc:
        st["error"] = "%s: %s" % (type(exc).__name__, exc)
        st["traceback"] = traceback.format_exc()[-4000:]
    finally:
        if proc is not None:
            # also after a normal end or a failure: nothing the launcher started may outlive it
            st["leftover_processes"] = kill_launcher(proc)
            _LAUNCHERS.discard(proc)
    return st


def run_inprocess(N, ctx, case_dir, out_dir, bases, n_shots, compile_flag):
    """Fallback: workflows.run.run_surface(cfg), the function NVIDIA's Hydra entry point calls
    (code/workflows/run.py:197-224), in this process, with the documented environment
    variables (README; code/tests/test_offline_stim_decoding.py:803-821)."""
    torch = N.torch
    st = {"method": "inprocess", "status": "failed", "error": None}
    tag = "compile%d" % (compile_flag,)
    env = {
        "PREDECODER_SAFETENSORS_CHECKPOINT": ctx.weights_path,
        "PREDECODER_STIM_SAMPLES_DIR": os.path.join(case_dir, "stim_samples"),
        "PREDECODER_DECODE_MODE": "ising_decoding_pymatching",
        "PREDECODER_DECODE_OUTPUT_DIR": out_dir,
        "PREDECODER_INFERENCE_NUM_SAMPLES": str(int(n_shots)),
        "PREDECODER_INFERENCE_LATENCY_SAMPLES": "0",
        "PREDECODER_INFERENCE_NUM_WORKERS": "0",
        "PREDECODER_TORCH_COMPILE": str(int(compile_flag)),
    }
    if len(bases) == 1:
        env["PREDECODER_INFERENCE_MEAS_BASIS"] = bases[0]
    unset = ["ONNX_WORKFLOW", "QUANT_FORMAT", "PREDECODER_SDR_NUM_WORKERS", "PREDECODER_EVAL_NUM_WORKERS",
             "PREDECODER_STIM_STRICT_NOISE", "PREDECODER_MODEL_CHECKPOINT_FILE"]
    if len(bases) != 1:
        unset.append("PREDECODER_INFERENCE_MEAS_BASIS")
    saved = dict((k, os.environ.get(k)) for k in list(env.keys()) + unset)
    st["environment"] = dict(env)
    tf32_saved = (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))
    buf = io.StringIO()
    t_started = time.time()
    try:
        for k in unset:
            os.environ.pop(k, None)
        os.environ.update(env)
        from workflows.run import run_surface            # imports hydra and NVIDIA's training module
        cfg = build_cfg(N, ctx.conf_dir, ctx.config_name, ctx.model_id, ctx.d, ctx.T, ctx.p_override)
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.enable_matmul_tf32)      # run.py:194
        torch.backends.cudnn.allow_tf32 = bool(cfg.enable_cudnn_tf32)             # run.py:195
        with contextlib.redirect_stdout(buf):
            run_surface(cfg)
        st["files"] = _collect_runner_files(N, out_dir, bases, t_started)
        st["status"] = "ok"
    except BaseException as exc:                        # also SystemExit raised inside the workflow
        if isinstance(exc, KeyboardInterrupt):
            raise
        st["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:2000])
        st["traceback"] = traceback.format_exc()[-4000:]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_saved[0]       # restored: later variants must not inherit them
        torch.backends.cudnn.allow_tf32 = tf32_saved[1]
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        text = buf.getvalue()
        try:
            write_text(os.path.join(case_dir, "inprocess_%s.log" % (tag,)), text)
        except Exception:
            pass
        st["ler_config_lines"] = _ler_config_lines(text.splitlines())
        if st["status"] != "ok":
            st["log_tail"] = text.splitlines()[-40:]
    return st


def run_unmodified(N, ctx, case_dir, bases, n_shots, compile_flag):
    tag = "compile%d" % (compile_flag,)
    out_dir = os.path.join(case_dir, "runner_unmodified_%s" % (tag,))
    os.makedirs(out_dir, exist_ok=True)
    base = {"status": "failed", "error": None, "n_shots": int(n_shots), "output_dir": out_dir,
            "compile": int(compile_flag), "device": str(ctx.device), "attempts": []}
    t0 = time.time()
    if n_shots <= 0 or ctx.runner_mode == "off":
        base["status"] = "skipped"
        base["error"] = "disabled (--runner off or --runner-shots 0)"
        return base
    if ctx.device.type == "cpu" and N.torch.cuda.is_available():
        base["status"] = "skipped"
        base["error"] = ("a graphics card is visible but --device cpu was requested; NVIDIA's program would "
                         "use the graphics card.  Use --device auto.")
        return base
    if ctx.device.type == "cpu" and ctx.runner_mode == "auto":
        base["status"] = "skipped"
        base["error"] = ("no graphics card: NVIDIA's launcher refuses to start and CPU autocast is bfloat16 "
                         "(not the deployed arithmetic).  Use --runner inprocess to run it anyway.")
        return base
    if ctx.device.type == "cpu" and compile_flag == 1:
        base["status"] = "skipped"
        base["error"] = "torch.compile is not attempted on a CPU"
        return base
    result = None
    launcher_possible = (ctx.device.type == "cuda" and ctx.p_override is None
                         and shutil.which("bash") is not None and shutil.which("nvidia-smi") is not None
                         and " " not in case_dir and " " not in ctx.repo and " " not in ctx.weights_path)
    if ctx.runner_mode in ("auto", "launcher"):
        if launcher_possible:
            log("    NVIDIA's launcher (torch.compile=%d), %d shots per basis" % (compile_flag, n_shots))
            result = run_launcher(N, ctx, case_dir, out_dir, bases, n_shots, compile_flag,
                                  60.0 * ctx.runner_timeout_min)
            base["attempts"].append(dict((k, result.get(k)) for k in ("method", "status", "error", "returncode")))
            if result["status"] != "ok":
                log("    launcher FAILED: %s" % (result.get("error"),))
                for line in (result.get("log_tail") or [])[-12:]:
                    log("        | " + line)
        else:
            base["attempts"].append({"method": "launcher", "status": "skipped",
                                     "error": "needs CUDA, bash, nvidia-smi, a shipped YAML for this p and "
                                              "paths without spaces"})
    if (result is None or result["status"] != "ok") and ctx.runner_mode in ("auto", "inprocess"):
        log("    NVIDIA's run_surface in this process (torch.compile=%d), %d shots per basis"
            % (compile_flag, n_shots))
        result = run_inprocess(N, ctx, case_dir, out_dir, bases, n_shots, compile_flag)
        base["attempts"].append(dict((k, result.get(k)) for k in ("method", "status", "error")))
        if result["status"] != "ok":
            log("    run_surface FAILED: %s" % (result.get("error"),))
    if result is not None:
        base.update(result)
    else:
        base["error"] = "no way of running NVIDIA's program could be attempted with --runner %s" % (ctx.runner_mode,)
    lines = base.get("ler_config_lines") or []
    joined = " ".join(lines)
    base["compile_reported_on"] = ("torch.compile=on" in joined) if lines else None
    base["compile_reported_on_means"] = ("NVIDIA's [LER Config] line is printed when torch.compile is called; "
                                         "nothing inside NVIDIA's process is examined (the program runs unmodified)")
    base["seconds"] = time.time() - t0
    return base


def quick_runner_check(N, case_dir, info, bases, out_dir, variant):
    """Immediate comparison of the unmodified program's arrays with the driver's own."""
    np = N.np
    res = {}
    for b in bases:
        bdir = os.path.join(case_dir, b)
        r = {}
        obs_r = np.load(os.path.join(out_dir, "%s_observables.npy" % (b,))).reshape(-1)
        base_r = np.load(os.path.join(out_dir, "%s_pymatching_predictions.npy" % (b,))).reshape(-1)
        fin_r = np.load(os.path.join(out_dir, "%s_ising_decoding_pymatching_predictions.npy" % (b,))).reshape(-1)
        res_r = np.load(os.path.join(out_dir, "%s_predecoder_residual_detectors.npy" % (b,)))
        n = int(obs_r.shape[0])
        r["n_shots"] = n
        obs = np.load(os.path.join(bdir, "obs.npy")).reshape(-1)
        base = np.load(os.path.join(bdir, "pm_baseline_pred.npy")).reshape(-1)
        r["observables_mismatches"] = int((obs_r != obs[:n]).sum())
        r["baseline_mismatches"] = int((base_r != base[:n]).sum())
        vst = info["bases"][b]["variants"].get(variant, {})
        if vst.get("status") == "ok":
            m = min(n, int(vst["n_shots"]))
            res_a = np.load(os.path.join(bdir, variant, "residual.npy"))[:m]
            fin_a = np.load(os.path.join(bdir, variant, "final_pred.npy"))[:m]
            r["compared_with"] = variant
            r["compared_on"] = m
            r["residual_shots_differing"] = int((res_r[:m].astype(np.uint8) != res_a).any(axis=1).sum())
            r["final_mismatches"] = int((fin_r[:m].astype(np.uint8) != fin_a).sum())
        r["logical_errors_pipeline"] = int((fin_r.astype(np.uint8) != obs_r.astype(np.uint8)).sum())
        r["logical_errors_baseline"] = int((base_r.astype(np.uint8) != obs_r.astype(np.uint8)).sum())
        res[b] = r
    return res


# ----------------------------------------------------------------------------
# one case
# ----------------------------------------------------------------------------

def _variant_files_present(bdir, variant):
    return (os.path.isfile(os.path.join(bdir, variant, "final_pred.npy"))
            and os.path.isfile(os.path.join(bdir, variant, "aux_logits.npy")))


def run_case(N, args, ctx, case_dir):
    np, torch = N.np, N.torch
    case_json = os.path.join(case_dir, "case.json")
    previous = None
    if os.path.isfile(case_json):
        try:
            previous = read_json(case_json)
        except Exception:
            previous = None
        if previous is not None and args.resume and previous.get("fingerprint") == ctx.fingerprint:
            log("  resuming case %s: finished variants are kept" % (ctx.case,))
        else:
            stale = "%s.stale.%s" % (case_dir, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
            os.replace(case_dir, stale)             # moved aside, never deleted
            log("  an older dump of case %s (other code, arguments or no --resume) was moved to %s"
                % (ctx.case, stale))
            previous = None
    os.makedirs(case_dir, exist_ok=True)
    merged = build_cfg(N, ctx.conf_dir, ctx.config_name, ctx.model_id, ctx.d, ctx.T, ctx.p_override)
    rotation = str(merged.data.code_rotation).upper()
    info = {
        "schema": SCHEMA, "case": ctx.case, "status": "running", "fingerprint": ctx.fingerprint,
        "model_key": ctx.model_key, "model_id": str(ctx.model_id),
        "weights_path": ctx.weights_path, "weights_sha256": ctx.weights_sha256,
        "weights_metadata": ctx.weights_metadata, "weights_n_params": ctx.n_params,
        "weights_state_dict": ctx.state_shapes,
        "distance": int(ctx.d), "n_rounds": int(ctx.T), "p": float(ctx.p),
        "config_name": ctx.config_name, "p_override": ctx.p_override,
        "code_rotation": rotation, "test_p_error": float(merged.test.p_error),
        "test_noise_model_mode": str(merged.test.noise_model),
        "runner_batch_size": int(merged.test.dataloader.batch_size),
        "device": str(ctx.device), "bases": {}, "runner_unmodified": {}, "nvidia_commit": ctx.commit,
        "deviations_from_a_plain_run_of_the_shipped_launcher": [
            "shots sampled here with a seeded Stim sampler and read by NVIDIA's code through its offline file format",
            "GPUS=1, PREDECODER_INFERENCE_NUM_WORKERS=0, PREDECODER_INFERENCE_LATENCY_SAMPLES=0",
            "the launcher is started as the leader of its own session, so that a time-out stops everything it started "
            "(process management only)"],
        "hooked_variants_environment": "HDF5_USE_FILE_LOCKING, CUDNN_V8_API_ENABLED and OMP_NUM_THREADS are set in the "
                                       "driver as NVIDIA's launcher sets them (local_run.sh:229-231); see versions.json",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if previous is not None:
        info["bases"] = previous.get("bases", {})
        info["runner_unmodified"] = previous.get("runner_unmodified", {})
    samples_dir = os.path.join(case_dir, "stim_samples")
    os.makedirs(samples_dir, exist_ok=True)
    n = int(args.shots)
    k_cal = int(args.calib_shots)

    for basis in ctx.bases:
        log("  basis %s: building NVIDIA's circuit, sampling %d test shots and %d calibration shots"
            % (basis, n, k_cal))
        bdir = os.path.join(case_dir, basis)
        os.makedirs(bdir, exist_ok=True)
        binfo = info["bases"].get(basis) or {"variants": {}}
        binfo.setdefault("variants", {})
        circ, noise_model, nm_mode = build_memory_circuit(N, merged, basis)
        stim_circuit = circ.stim_circuit
        circuit_text = str(stim_circuit) + "\n"
        write_text(os.path.join(bdir, "circuit.stim"), circuit_text)
        write_text(os.path.join(bdir, "circuit_nvidia_raw.txt"), circ.circuit)
        noise_params = dict((k, float(v)) for k, v in noise_model.canonical_parameters().items())
        info["noise_model"] = noise_params
        info["noise_model_sha256"] = noise_model.sha256()
        info["noise_model_mode"] = nm_mode
        # informative: does NVIDIA's single-p mapping give the same circuit?
        try:
            circ_p, _, _ = build_memory_circuit(N, merged, basis, noise_model=N.NoiseModel.from_single_p(float(ctx.p)))
            binfo["circuit_equals_single_p_mapping"] = bool(circ_p.stim_circuit == stim_circuit)
        except Exception as exc:
            binfo["circuit_equals_single_p_mapping"] = "error: %r" % (exc,)

        det_model = stim_circuit.detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True)          # logical_error_rate.py:1031-1033
        matcher = N.pymatching.Matching.from_detector_error_model(det_model)  # :1034
        dem_text = str(det_model) + "\n"
        write_text(os.path.join(bdir, "dem_decomposed.dem"), dem_text)
        nobs = int(stim_circuit.num_observables)
        ndet = int(det_model.num_detectors)
        if nobs != 1:
            raise RuntimeError("expected 1 observable, the circuit has %d" % (nobs,))

        seed = seed_for(args.seed, ctx.d, ctx.T, ctx.p, basis)
        if args.shots_file:
            # session 2: the hits' syndromes, read from the file instead of sampled
            dets_and_obs = read_shots_file(N, args.shots_file, basis, n, ndet, nobs)
            binfo["shots_source"] = "read from %s (SHA-256 %s); not sampled" % (args.shots_file, ctx.shots_file_sha256)
        else:
            dets_and_obs = sample_dets_and_obs(N, stim_circuit, seed, n)
        stim_dets = np.ascontiguousarray(dets_and_obs[:, :-nobs])             # logical_error_rate.py:1039
        stim_obs = np.ascontiguousarray(dets_and_obs[:, -nobs:])              # :1042
        if stim_dets.shape != (n, ndet):
            raise RuntimeError("test shots have shape %r, expected %r" % (stim_dets.shape, (n, ndet)))
        dets_hash = sha256_array(np, stim_dets)
        if binfo.get("dets_array_sha256") not in (None, dets_hash):
            raise RuntimeError("the seeded sampler did not reproduce the shots of the dump being resumed "
                               "(basis %s): start again in an empty output folder" % (basis,))
        # row 0 = no detection event at all, unless --no-zero-row (session 4: then no auxiliary row at all)
        n_aux, first_cal = auxiliary_rows(k_cal, getattr(args, "no_zero_row", False))
        aux = np.zeros((n_aux, ndet + nobs), dtype=np.uint8)
        if k_cal > 0:
            aux[first_cal:] = sample_dets_and_obs(N, stim_circuit, seed + CALIB_SEED_OFFSET, k_cal)
        aux_dets = np.ascontiguousarray(aux[:, :-nobs])
        aux_obs = np.ascontiguousarray(aux[:, -nobs:])
        baseline_pred = np.asarray(matcher.decode_batch(stim_dets), dtype=np.uint8).reshape(-1, nobs)  # :1056-1059
        if n_aux > 0:
            aux_baseline = np.asarray(matcher.decode_batch(aux_dets), dtype=np.uint8).reshape(-1, nobs)
        else:
            aux_baseline = np.zeros((0, nobs), dtype=np.uint8)
        save_npy(np, os.path.join(bdir, "dets.npy"), stim_dets)
        save_npy(np, os.path.join(bdir, "obs.npy"), stim_obs)
        save_npy(np, os.path.join(bdir, "pm_baseline_pred.npy"), baseline_pred)
        save_npy(np, os.path.join(bdir, "aux_dets.npy"), aux_dets)
        save_npy(np, os.path.join(bdir, "aux_obs.npy"), aux_obs)
        save_npy(np, os.path.join(bdir, "aux_pm_baseline_pred.npy"), aux_baseline)

        # the test shots in NVIDIA's offline format (export/generate_test_data.py:332-365)
        N.write_stim_detector_samples(
            path=os.path.join(samples_dir, "samples_%s.dets" % (basis,)),
            dets_and_obs=dets_and_obs,
            num_detectors=ndet,
            num_observables=nobs,
            sample_format="dets",
        )
        meta = N.build_stim_sample_metadata(
            distance=int(ctx.d), n_rounds=int(ctx.T), basis=basis, code_rotation=rotation,
            num_detectors=ndet, num_observables=nobs, num_shots=n,
            sample_format="dets", append_observables=True,
            p_error=float(merged.test.p_error),
            noise_model_label="25-param",
            noise_model_params=noise_model.canonical_parameters(),
            noise_model_sha256=noise_model.sha256(),
        )
        N.write_metadata_json(os.path.join(samples_dir, "metadata_%s.json" % (basis,)), meta)

        # NVIDIA's maps and parity matrices, for the comparison script
        maps = N._build_stab_maps(int(ctx.d), rotation)
        hx_code = np.asarray(circ.code.hx, dtype=np.uint8)
        hz_code = np.asarray(circ.code.hz, dtype=np.uint8)
        hx_hard = np.asarray(maps["Hx_i32"].cpu().numpy(), dtype=np.uint8)
        hz_hard = np.asarray(maps["Hz_i32"].cpu().numpy(), dtype=np.uint8)
        np.savez(
            os.path.join(bdir, "maps.npz"),
            Hx_hardcoded=hx_hard, Hz_hardcoded=hz_hard, hx_code=hx_code, hz_code=hz_code,
            stab_x=np.asarray(maps["stab_x"].cpu().numpy(), dtype=np.int64),
            stab_z=np.asarray(maps["stab_z"].cpu().numpy(), dtype=np.int64),
            w_x=np.asarray(N.w_x_fn(int(ctx.d), rotation).cpu().numpy(), dtype=np.float64),
            w_z=np.asarray(N.w_z_fn(int(ctx.d), rotation).cpu().numpy(), dtype=np.float64),
            lx_code=np.asarray(circ.code.lx, dtype=np.uint8).reshape(-1),
            lz_code=np.asarray(circ.code.lz, dtype=np.uint8).reshape(-1),
            data_qubits=np.asarray(circ.code.data_qubits, dtype=np.int64),
            xcheck_qubits=np.asarray(circ.code.xcheck_qubits, dtype=np.int64),
            zcheck_qubits=np.asarray(circ.code.zcheck_qubits, dtype=np.int64),
        )
        h_half = ndet // (2 * int(ctx.T))
        binfo.update({
            "seed": seed, "calib_seed": seed + CALIB_SEED_OFFSET, "n_shots": n,
            "n_aux": int(aux_dets.shape[0]), "n_calib": k_cal,
            "num_detectors": ndet,
            "num_qubits": int(stim_circuit.num_qubits),
            "num_measurements": int(stim_circuit.num_measurements),
            "circuit_sha256": sha256_text(circuit_text),
            "dem_sha256": sha256_text(dem_text),
            "dets_array_sha256": dets_hash,
            "aux_dets_array_sha256": sha256_array(np, aux_dets),
            "hardcoded_parity_equals_surfacecode_parity": bool(
                np.array_equal(hx_code, hx_hard) and np.array_equal(hz_code, hz_hard)),
            "baseline_logical_errors": int((baseline_pred != stim_obs).sum()),
            "detection_event_fraction": float(stim_dets.mean()),
            "readout_detectors_fired": int(stim_dets[:, -h_half:].sum()),
            "test_shots_without_any_detection_event": int((stim_dets.sum(axis=1) == 0).sum()),
        })
        if getattr(args, "no_zero_row", False):
            binfo["no_zero_row"] = True                  # session 4: no auxiliary row (PLAN_SESION_4.md section 3)
        info["bases"][basis] = binfo
        write_json(case_json, info)

        # The network input NVIDIA's code built, for every test shot and every auxiliary shot: saved
        # from the first variant that runs (fp64 comes first), compared with every later variant.
        inputs_saved = None
        tx_path = os.path.join(bdir, "trainX_all.npy")
        atx_path = os.path.join(bdir, "aux_trainX_all.npy")
        if previous is not None and os.path.isfile(tx_path) and os.path.isfile(atx_path):
            inputs_saved = {"test": np.load(tx_path, mmap_mode="r"),
                            # session 4 (--no-zero-row): the auxiliary array has 0 rows; read it without a memory map
                            "aux": np.load(atx_path, mmap_mode=None if getattr(args, "no_zero_row", False) else "r")}
        ctx.obs_test = stim_obs
        sets = {"test": stim_dets, "aux": aux_dets}
        for variant in ctx.variants:
            old = binfo["variants"].get(variant)
            if (old is not None and old.get("status") == "ok" and int(old.get("n_shots", -1)) == n
                    and int(old.get("n_aux", -1)) == int(aux_dets.shape[0])
                    and _variant_files_present(bdir, variant)):
                log("  basis %s: variant %s kept from the interrupted run" % (basis, variant))
                continue
            log("  basis %s: variant %s on %s" % (basis, variant, ctx.device))
            st, inputs = run_variant(N, ctx, ctx.device, variant, basis, sets, matcher, det_model, bdir)
            if (st["status"] == "failed" and ctx.device.type == "cuda"
                    and "out of memory" in str(st.get("error", "")).lower()):
                configured = int(ctx.batch_exact if variant in ("fp64", "fp32") else ctx.batch)
                smaller = max(32, configured // 4)
                log("  basis %s: variant %s ran out of graphics-card memory with batch %d; one retry with batch %d"
                    % (basis, variant, configured, smaller))
                first_error = st.get("error")
                st, inputs = run_variant(N, ctx, ctx.device, variant, basis, sets, matcher, det_model, bdir,
                                         batch_override=smaller)
                st["error_of_the_attempt_with_the_configured_batch"] = first_error
            if st["status"] == "failed" and variant == "fp64" and ctx.device.type == "cuda":
                log("  basis %s: the exact tier failed on the graphics card; trying it on the CPU" % (basis,))
                first_error = st.get("error")
                st, inputs = run_variant(N, ctx, torch.device("cpu"), variant, basis, sets, matcher,
                                         det_model, bdir)
                st["error_of_the_attempt_on_cuda"] = first_error
            if st["status"] == "ok":
                if inputs_saved is None:
                    save_npy(np, tx_path, inputs["test"])
                    save_npy(np, atx_path, inputs["aux"])
                    inputs_saved = inputs
                    binfo["trainX_from_variant"] = variant
                    binfo["trainX_shape"] = list(inputs["test"].shape)
                    binfo["aux_trainX_shape"] = list(inputs["aux"].shape)
                    binfo["trainX_values"] = sorted(float(v) for v in np.unique(inputs["test"]))
                # every shot of both sets, not a sample (stop rule 1a)
                st["trainX_identical_to_first_variant"] = bool(all(
                    tuple(inputs[k].shape) == tuple(inputs_saved[k].shape)
                    and np.array_equal(inputs[k], inputs_saved[k]) for k in ("test", "aux")))
                st["trainX_compared_with_variant"] = binfo.get("trainX_from_variant")
                log("    ok: %d shots in %.1f s (%.4f s per shot), logits %s, torch.compile called=%s (module "
                    "wrapped after the warm-up: %s), %d logical errors "
                    "(PyMatching alone: %d); zero syndrome: %s"
                    % (st["n_shots"], st["seconds"], st["seconds_per_shot"], st.get("logits_dtype"),
                       st.get("torch_compile"),
                       {True: "CONFIRMED", False: "NO"}.get(
                           st.get("torch_compile_confirmed"),
                           "NOT CHECKED" if st.get("torch_compile") else "not applicable"),
                       st["logical_errors"],
                       int((baseline_pred != stim_obs).sum()),
                       ("%d thresholded outputs equal to 1 over all voxels"
                        % (st["zero_syndrome"]["decisions_equal_one_all_voxels"],))
                       if st.get("zero_syndrome") is not None else "no zero-syndrome row (--no-zero-row)"))
            binfo["variants"][variant] = st
            info["bases"][basis] = binfo
            write_json(case_json, info)
        info["bases"][basis] = binfo
        write_json(case_json, info)

    info["status"] = "variants_done"
    write_json(case_json, info)

    # NVIDIA's unmodified program, twice: torch.compile on (its default) and off.
    n_runner = n if args.runner_shots < 0 else int(min(args.runner_shots, n))
    for tag, flag, variant in RUNNERS:
        old = info["runner_unmodified"].get(tag)
        if old is not None and old.get("status") == "ok" and int(old.get("n_shots", -1)) == n_runner:
            log("  unmodified program (%s): kept from the interrupted run" % (tag,))
            continue
        rst = run_unmodified(N, ctx, case_dir, list(ctx.bases), n_runner, flag)
        if rst["status"] == "ok":
            try:
                rst["quick_check"] = quick_runner_check(N, case_dir, info, list(ctx.bases), rst["output_dir"], variant)
                log("    unmodified program (%s, %s): %s"
                    % (tag, rst.get("method"), json.dumps(rst["quick_check"], sort_keys=True)))
            except Exception as exc:
                rst["quick_check_error"] = "%s: %s" % (type(exc).__name__, exc)
        else:
            log("    unmodified program (%s): %s (%s)" % (tag, rst["status"], rst.get("error")))
        info["runner_unmodified"][tag] = rst
        write_json(case_json, info)
    info["status"] = "complete"
    write_json(case_json, info)
    return info


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def parse_args(argv):
    ap = argparse.ArgumentParser(description="Reference dump from NVIDIA's code (cloud machine only).")
    ap.add_argument("--repo", required=True, help="clone of NVIDIA/Ising-Decoding at the pinned commit")
    ap.add_argument("--weights", action="append", required=True, metavar="KEY=PATH",
                    help="e.g. fast=/path/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--distances", default="9")
    ap.add_argument("--rounds", default="", help="comma list parallel to --distances (default: rounds = distance)")
    ap.add_argument("--bases", default="X,Z")
    ap.add_argument("--ps", default="0.006,0.003")
    ap.add_argument("--shots", type=int, default=10000, help="test shots per basis and per p")
    ap.add_argument("--calib-shots", type=int, default=1000,
                    help="calibration shots per basis and per p (other seed; they fix the margin of stop rule 1b)")
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--variants", default="auto",
                    help="'auto' = fp64,fp32,asshipped,asshipped_nocompile on CUDA and fp64 on a CPU; "
                         "or a comma list chosen from %s" % (",".join(ALL_VARIANTS),))
    ap.add_argument("--input-shots", type=int, default=-1,
                    help="shots (of the test set and of the auxiliary set) whose network input tensor is saved; "
                         "-1 = every shot, which is what stop rule 1a needs (the comparison refuses less)")
    ap.add_argument("--logit-shots", type=int, default=1000, help="test shots whose logits are saved (fp64, fp32)")
    ap.add_argument("--lp-logit-shots", type=int, default=-1,
                    help="test shots whose logits are saved for the 16-bit variants (-1 = all)")
    ap.add_argument("--batch", type=int, default=0,
                    help="batch of the as-shipped variants (0 = NVIDIA's own batch size on CUDA, 256 on a CPU)")
    ap.add_argument("--batch-exact", type=int, default=0,
                    help="batch of the fp64 / fp32 variants (0 = 256 on CUDA, 128 on a CPU)")
    ap.add_argument("--max-variant-min", type=float, default=120.0,
                    help="a variant whose projected running time on one basis exceeds this is recorded as "
                         "failed at once (0 = no limit); nothing is ever truncated")
    ap.add_argument("--device", default="auto", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave the default)")
    ap.add_argument("--runner", default="auto", choices=("auto", "launcher", "inprocess", "off"),
                    help="how NVIDIA's unmodified program is run: its launcher in a separate process, "
                         "run_surface in this process, auto = launcher then run_surface (CUDA only)")
    ap.add_argument("--runner-shots", type=int, default=-1,
                    help="shots per basis for NVIDIA's unmodified program (-1 = all, 0 = skip)")
    ap.add_argument("--runner-timeout-min", type=float, default=40.0)
    ap.add_argument("--expect-commit", default=PINNED_COMMIT)
    ap.add_argument("--allow-other-commit", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="keep finished cases and finished variants of an interrupted run with the same "
                         "code and arguments; anything else is moved aside and recomputed")
    ap.add_argument("--shots-file", default=None,
                    help="session 2: read the test shots of each basis from this .npz (dets_<B>, obs_<B>) instead "
                         "of sampling them; --shots must equal its number of rows")
    ap.add_argument("--no-zero-row", action="store_true",
                    help="session 4 (PLAN_SESION_4.md section 3): no all-zero auxiliary row, so that NVIDIA's code runs "
                         "on the rows of --shots-file only; needs --shots-file and --calib-shots 0 (without the "
                         "switch nothing changes)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Before anything imports numpy or PyTorch: the environment NVIDIA's launcher gives its Python.
    launcher_env = mirror_launcher_environment()
    # A SIGTERM (the session's time limit) must also stop NVIDIA's launcher, which runs in its own session.
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception as exc:                      # not in the main thread, or no such signal on this system
        log("WARNING: could not install the SIGTERM handler: %r" % (exc,))
    repo = os.path.abspath(args.repo)
    code_dir = os.path.join(repo, "code")
    conf_dir = os.path.join(repo, "conf")
    for path in (os.path.join(code_dir, "evaluation", "logical_error_rate.py"),
                 os.path.join(conf_dir, "config_public.yaml")):
        if not os.path.isfile(path):
            die("not an Ising-Decoding clone: %s is missing" % (path,))
    weights = {}
    for item in args.weights:
        if "=" not in item:
            die("--weights expects KEY=PATH, got %r" % (item,))
        key, path = item.split("=", 1)
        key = key.strip().lower()
        if not key or key in weights or not os.path.isfile(path):
            die("--weights: bad or repeated key, or file not found: %r" % (item,))
        weights[key] = os.path.abspath(path)
    distances = [int(t) for t in args.distances.split(",") if t.strip()]
    rounds = [int(t) for t in args.rounds.split(",") if t.strip()] if args.rounds.strip() else list(distances)
    if len(rounds) != len(distances):
        die("--rounds must list one value per distance")
    bases = [t.strip().upper() for t in args.bases.split(",") if t.strip()]
    if not bases or any(b not in ("X", "Z") for b in bases):
        die("--bases must be X, Z or X,Z")
    ps = [float(t) for t in args.ps.split(",") if t.strip()]
    if args.shots < 1 or args.calib_shots < 0:
        die("--shots must be positive and --calib-shots non-negative")
    if args.no_zero_row and (not args.shots_file or args.calib_shots != 0):
        die("--no-zero-row needs --shots-file and --calib-shots 0 (session 4: NVIDIA's code runs on the hits only)")
    shots_file_sha256 = None
    if args.shots_file:
        if not os.path.isfile(args.shots_file):
            die("--shots-file: file not found: %s" % (args.shots_file,))
        args.shots_file = os.path.abspath(args.shots_file)
        shots_file_sha256 = sha256_file(args.shots_file)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    commit = git_head(repo)
    log("NVIDIA repository: %s at commit %s" % (repo, commit))
    if commit != args.expect_commit and not args.allow_other_commit:
        die("the clone is at commit %s, expected %s (use --allow-other-commit to override)" % (commit, args.expect_commit))

    N = import_everything(code_dir)
    np, torch = N.np, N.torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        die("--device cuda requested but CUDA is not available")
    if args.variants.strip().lower() == "auto":
        variants = ["fp64", "fp32", "asshipped", "asshipped_nocompile"] if device.type == "cuda" else ["fp64"]
    else:
        variants = [t.strip() for t in args.variants.split(",") if t.strip()]
    if not variants or any(v not in ALL_VARIANTS for v in variants):
        die("--variants must be 'auto' or chosen from %r" % (ALL_VARIANTS,))
    versions = collect_versions(N, repo, code_dir, commit, device, launcher_env)
    write_json(os.path.join(out, "versions.json"), versions)
    log("torch %s, stim %s, pymatching %s, numpy %s, device %s (%s, compute capability %s), %d CPU threads"
        % (versions["torch"], versions["stim"], versions["pymatching"], versions["numpy"], device,
           versions.get("gpu_name"), versions.get("gpu_compute_capability"), versions["torch_num_threads"]))
    log("environment mirrored from NVIDIA's launcher: %s" % (json.dumps(launcher_env["set"], sort_keys=True),))
    log("variants: %s; unmodified program: %s" % (", ".join(variants), args.runner))
    if device.type != "cuda":
        log("WARNING: no graphics card is used.  NVIDIA's deployed 16-bit arithmetic is NOT exercised: "
            "stop rule 1b cannot be evaluated from this dump (the exact tier 1a can).")

    manifest = {
        "schema": SCHEMA, "argv": list(sys.argv), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nvidia_commit": commit, "base_seed": int(args.seed), "device": str(device), "variants": variants,
        "shots": int(args.shots), "calib_shots": int(args.calib_shots), "cases": [], "problems": [],
        "driver_sha256": versions["driver_sha256"],
        "shots_file": args.shots_file, "shots_file_sha256": shots_file_sha256,
    }
    if args.no_zero_row:
        manifest["no_zero_row"] = True            # session 4: NVIDIA's code ran on the rows of the shots file only
    manifest_path = os.path.join(out, "MANIFEST.json")
    write_json(manifest_path, manifest)

    for model_key, wpath in weights.items():
        wsha = sha256_file(wpath)
        log("model %s: %s (sha256 %s)" % (model_key, wpath, wsha))
        model0, meta0 = N.load_safetensors(wpath, model_id=None, device="cpu")
        mid_raw = str(meta0.get("model_id", "")).strip()
        model_id = int(mid_raw) if mid_raw.isdigit() else mid_raw
        state_shapes = dict((k, {"shape": list(v.shape), "dtype": str(v.dtype)}) for k, v in model0.state_dict().items())
        n_params = int(sum(p.numel() for p in model0.parameters()))
        log("  metadata %r; %d parameters; keys %s" % (meta0, n_params, ", ".join(state_shapes.keys())))
        del model0
        for d, T in zip(distances, rounds):
            for p in ps:
                case = "%s_d%d_T%d_p%.4f" % (model_key, d, T, p)
                case_dir = os.path.join(out, case)
                config_name, p_override = pick_config(N, conf_dir, p)
                merged0 = build_cfg(N, conf_dir, config_name, model_id, d, T, p_override)
                if args.batch > 0:
                    batch = int(args.batch)
                elif device.type == "cuda":
                    batch = int(merged0.test.dataloader.batch_size)
                else:
                    batch = 256
                batch_exact = int(args.batch_exact) if args.batch_exact > 0 else (256 if device.type == "cuda" else 128)
                fp_parts = {
                    "driver": versions["driver_sha256"], "weights": wsha, "d": d, "T": T, "p": p, "bases": bases,
                    "shots": args.shots, "calib": args.calib_shots, "seed": args.seed, "variants": variants,
                    "device": device.type, "batch": batch, "batch_exact": batch_exact,
                    "logit_shots": args.logit_shots, "lp_logit_shots": args.lp_logit_shots,
                    "input_shots": args.input_shots, "config": config_name, "p_override": p_override,
                    "commit": commit, "torch": versions["torch"], "stim": versions["stim"],
                    "pymatching": versions["pymatching"], "runner": args.runner,
                    "runner_shots": args.runner_shots, "shots_file_sha256": shots_file_sha256,
                }
                if args.no_zero_row:
                    fp_parts["no_zero_row"] = True      # session 4 only: the key is absent for sessions 1-3
                fingerprint = sha256_text(json.dumps(fp_parts, sort_keys=True))
                if args.resume and os.path.isfile(os.path.join(case_dir, "case.json")):
                    try:
                        prev = read_json(os.path.join(case_dir, "case.json"))
                        if prev.get("status") == "complete" and prev.get("fingerprint") == fingerprint:
                            log("case %s: already complete with the same code and arguments, kept (--resume)" % (case,))
                            if case not in manifest["cases"]:
                                manifest["cases"].append(case)
                            continue
                    except Exception:
                        pass
                ctx = types.SimpleNamespace(
                    case=case, model_key=model_key, model_id=model_id, weights_path=wpath,
                    weights_sha256=wsha, weights_metadata=dict(meta0), n_params=n_params,
                    state_shapes=state_shapes, d=d, T=T, p=p, bases=bases, variants=variants,
                    config_name=config_name, p_override=p_override, conf_dir=conf_dir, repo=repo,
                    device=device, batch=batch, batch_exact=batch_exact,
                    max_variant_min=float(args.max_variant_min), logit_shots=int(args.logit_shots),
                    lp_logit_shots=int(args.lp_logit_shots), input_shots=int(args.input_shots),
                    commit=commit, fingerprint=fingerprint, runner_mode=args.runner,
                    runner_timeout_min=float(args.runner_timeout_min), obs_test=None,
                    shots_file_sha256=shots_file_sha256, no_zero_row=bool(args.no_zero_row),
                )
                log("case %s: config %s%s; batch %d (as shipped) / %d (fp64, fp32)"
                    % (case, config_name, "" if p_override is None else " with noise_model {p: %g}" % (p_override,),
                       batch, batch_exact))
                t0 = time.time()
                try:
                    run_case(N, args, ctx, case_dir)
                except Exception as exc:
                    manifest["problems"].append("case %s crashed: %s: %s" % (case, type(exc).__name__, exc))
                    log("case %s CRASHED:\n%s" % (case, traceback.format_exc()))
                    write_json(manifest_path, manifest)
                    continue
                log("case %s: done in %.1f min" % (case, (time.time() - t0) / 60.0))
                if case not in manifest["cases"]:
                    manifest["cases"].append(case)
                write_json(manifest_path, manifest)

    # ---- what is complete? ------------------------------------------------------------
    exact_ok = True
    deployed_all_both = True
    deployed_all_any = True
    runner_all = True
    compile_confirmed = True
    for case in manifest["cases"]:
        try:
            info = read_json(os.path.join(out, case, "case.json"))
        except Exception:
            exact_ok = deployed_all_both = deployed_all_any = runner_all = compile_confirmed = False
            manifest["problems"].append("case %s: case.json unreadable" % (case,))
            continue
        for b in bases:
            vs = info.get("bases", {}).get(b, {}).get("variants", {})
            for v in variants:
                s = vs.get(v, {"status": "missing"})
                if s.get("status") != "ok":
                    manifest["problems"].append("case %s basis %s variant %s: %s (%s)"
                                                % (case, b, v, s.get("status"), s.get("error")))
            s = vs.get("fp64", {})
            if not (s.get("status") == "ok" and int(s.get("n_shots", 0)) == int(args.shots)):
                exact_ok = False
            dep = [v for v in DEPLOYED_VARIANTS
                   if vs.get(v, {}).get("status") == "ok" and vs[v].get("deployed_arithmetic")
                   and int(vs[v].get("n_shots", 0)) == int(args.shots)]
            if len(dep) < 2:
                deployed_all_both = False
            if len(dep) < 1:
                deployed_all_any = False
            if "asshipped" in dep and vs["asshipped"].get("torch_compile_confirmed") is not True:
                compile_confirmed = False
                manifest["problems"].append(
                    "case %s basis %s variant asshipped: torch.compile was called, but after the warm-up the module "
                    "is not confirmed as wrapped by it (torch_compile_confirmed=%r)"
                    % (case, b, vs["asshipped"].get("torch_compile_confirmed")))
        for tag, _flag, _variant in RUNNERS:
            r = info.get("runner_unmodified", {}).get(tag, {"status": "missing"})
            if r.get("status") != "ok":
                runner_all = False
                manifest["problems"].append("case %s unmodified program %s: %s (%s)"
                                            % (case, tag, r.get("status"), r.get("error")))
            elif r.get("compile_reported_on") is not (tag == "compile1"):
                compile_confirmed = False
                manifest["problems"].append(
                    "case %s unmodified program %s: NVIDIA's [LER Config] line does not confirm torch.compile=%s "
                    "(torch.compile=on found in it: %r; None = no such line was kept)"
                    % (case, tag, "on" if tag == "compile1" else "off", r.get("compile_reported_on")))
    n_expected = len(weights) * len(distances) * len(ps)
    if len(manifest["cases"]) < n_expected:
        exact_ok = False
        deployed_all_both = deployed_all_any = runner_all = compile_confirmed = False
    manifest["exact_tier_complete"] = bool(exact_ok)
    # "complete" = both hooked modes ran in deployed arithmetic on every shot, both unmodified runs
    # finished, AND the compiled mode is confirmed (wrapper class after the warm-up for the hooked
    # run; NVIDIA's log line for the unmodified runs).  Anything less is "partial".
    manifest["deployed_tier"] = ("complete" if (deployed_all_both and runner_all and compile_confirmed) else
                                 ("partial" if deployed_all_any else "absent"))
    manifest["compiled_mode_confirmed"] = (bool(compile_confirmed) if deployed_all_any else None)
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(manifest_path, manifest)
    log("cases written: %d of %d; problems recorded: %d" % (len(manifest["cases"]), n_expected, len(manifest["problems"])))
    for line in manifest["problems"]:
        log("  problem: " + line)
    log("deployed 16-bit tier (graphics card): %s" % (manifest["deployed_tier"],))
    log("RESULT: %s" % ("OK (exact tier complete)" if exact_ok else "INCOMPLETE (exact tier)"))
    return 0 if exact_ok else 2


if __name__ == "__main__":
    sys.exit(main())
