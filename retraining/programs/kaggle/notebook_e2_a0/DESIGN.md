# E2 role a0 on Kaggle T4 x2: design note (prepared 2026-12-06, NOT pushed)

**Status:** ready to push; nothing has been pushed to Kaggle and nothing was computed. Revised 2026-12-06 after an
independent review (fixes MAJOR 1-2, MINOR 3-10) and the coordinator's decisions: `--correlated` ON for all sessions;
2 threads per process; d = 17/21 venue decided after session 5; no deviation (noted by the coordinator in
`gcp_kit/RUN_LOG.md`); running while Google Cloud trains is allowed; pushes and merges are recorded in the NEW
append-only `orchestrator/eval_ledger.jsonl` (never `ledger.jsonl`). The files:

| File | Role |
|---|---|
| `kaggle/notebook_e2_a0/e2_a0_kaggle.py` | template of the private Kaggle script kernel; `SESSION = 1`, `QUOTA_H = None` |
| `kaggle/notebook_e2_a0/kernel-metadata.json` | template metadata: `KAGGLE_ACCOUNT/ideaa-e2-a0-s1`, `is_private: true`, T4 |
| `orchestrator/tools/push_e2_a0.py` | checks, builds `build/session<k>/` (SESSION = k, QUOTA_H = quota read now) and PRINTS the push command; `--record-push` appends the push row to `eval_ledger.jsonl` |
| `orchestrator/tools/merge_e2_a0.py` | after download: merges the sessions into one sealed `lists.json` + `A0__<list>.npz` folder; appends a `e2_a0_merged` row |

## 1. What runs

E2 "role a0" of the preregistration (Section 6.2): the released model A0 builds the registered shot lists and its own
per-shot outputs with the **frozen** `eval_programs/e2_ler.py --role a0`. All 36 registered lists (d = 9 at p = 0.006,
0.003, 0.0015, 0.001 for seeds 1101-1106; d = 11, 13, 17, 21 at p = 0.003 for seeds 1101-1103) are run, each as a
whole list, over 8 Kaggle sessions (5 firm, 3 provisional).

Inputs (both private datasets already used by the study; read from `orchestrator/p6_queue.py` lines 72-74 and the
earlier kernels' `kernel-metadata.json`):

- `KAGGLE_ACCOUNT/ideaa-p6-study-inputs`: `p6_code.tar.gz` (the registered code package; last upload 2026-12-05
  09:30 UTC per `orchestrator/ledger.jsonl` row 27, manifest 0ac2c6db..., tarball a6951263...), plus the converted
  case data (not needed by E2). No NVIDIA weights in it.
- `KAGGLE_ACCOUNT/ideaa-nvidia-ising-weights`: `ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors`
  (SHA-256 22db7ad2...). Never copied to the output; the notebook deletes any weight-like file found in
  `/kaggle/working` before the session ends.

Steps of one session (set-up steps logged with exit code and session-elapsed time; every pre-check subprocess runs
in an empty working folder `/tmp/e2a0/cwd_checks`, so nothing in the working directory is importable):

1. `nvidia-smi`: exactly two Tesla T4, else STOP. Records CPU model, logical CPUs, AVX2/AVX-512 flags, Python.
2. Code: unpack the tarball into `/tmp` (safe members only); **STAGE_MANIFEST.sha256 must hash to the registered
   0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d**; **every one of its 673 files** must match its
   line; `e2_ler.py`, `eval_common.py`, `eval_fp16.py` must also equal the hashes of the registration's Section 11
   (f21a8d93..., a35c4d59..., 57076e50...); no file outside the manifest may sit on e2_ler.py's import path
   (`audit/eval_programs`, `audit/release/src`, `audit/data_prep`). Any difference: STOP before computing.
3. Weights: the file with the registered SHA-256, else STOP.
4. Pins: `pip install stim==1.16.0 pymatching==2.4.0` (the pattern of the earlier T4 test kernel
   `kaggle/notebook_eval_test_gpu`); the versions a fresh interpreter imports are recorded (stim, pymatching, numpy,
   scipy, torch, CUDA, cuDNN); stim or PyMatching other than the pins: STOP.
5. GPU probe per process (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0` / `1`): the device each process
   will see must be a T4; its name, UUID, memory are recorded.
6. Registered lists: the notebook imports the verified `e2_ler.py` and reads `SEEDS`, `POINTS`, `CHUNK`; the session's
   lists must all be registered keys; it records whether the SESSIONS table names all 36 lists and its re-run entries.
7. **Stim platform check** (pass/fail only): the first chunk per basis of the five A0 test lists built by the frozen
   program on Kaggle T4 on 2026-12-01 (`audit/kaggle/resultados/2026-12-01_eval_test_gpu_v4/eval_test_gpu/e2/lists.json`,
   inside the verified package) is re-drawn with Stim on this machine and compared by SHA-256; it passes only if
   **exactly 10 chunks** (5 lists x 2 bases) were compared and all are identical. Those lists
   were re-drawn identically on L4 (Section 6.2 verdict 2), so a pass means the lists built here can be re-drawn by
   the L4 evaluations. A fail: STOP (minutes of quota lost, no list).
8. Two worker threads, one per GPU, each running its lists in order, **one e2_ler.py process per list**:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<g> OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2
python -B -u <CODE>/audit/eval_programs/e2_ler.py --role a0 --src <CODE>/audit/release/src --prep <CODE>/audit/data_prep
    --weights <A0> --label A0 --out <RES>/SEALED_DO_NOT_OPEN/<list> --seeds <s> --points <d>:<p>
    --chunk 65536 --scale 1.0 --correlated
```

   stdout -> `SEALED_DO_NOT_OPEN/<list>/e2_stdout.txt`, stderr -> `diagnostics/<list>.stderr.txt`; neither is printed.
9. After each list, pass/fail checks computed from the sealed files (nothing of them printed): `lists.json` holds
   exactly that list; chunk 65,536; no `TEST_ONLY_scale`; seed, d, p, rule and target equal to `e2_ler.POINTS`;
   2 chunk hashes per X/Z pair; the npz exists; `summary_A0.json` says role a0, label A0, the registered weights hash,
   engine `cudnn`, calibration ok and **the f64 agreement check with 0 differing shots for both bases (required)**;
   whether the correlated decoder ran is recorded as a boolean. A list that fails a check or exits non-zero is renamed
   `<list>.NOT_DONE` (kept sealed, never merged). Its start/end UTC and elapsed hours go ONLY to
   `SEALED_DO_NOT_OPEN/<list>/timing.json`.
10. End: per-list lines (key, process, exit code, status; no time) printed unstamped in key order, only now;
    `SESSION_MANIFEST.json`, `FILES.sha256` (every output file except the log), the SHA-256 of each file in the log,
    status DONE / PARTIAL / STOPPED.

Output layout (`/kaggle/working/e2a0_s<k>/`): `kernel_log.txt`, `SESSION_MANIFEST.json`, `FILES.sha256`,
`diagnostics/` (nvidia-smi, pip, versions, GPU probes, Stim check, per-list stderr), `SEALED_DO_NOT_OPEN/<list>/`
(`A0__<list>.npz`, `lists.json`, `summary_A0.json`, `e2_stdout.txt`, `timing.json`).

## 2. Why this is exactly the registered E2 role a0

Registration = `osf_registration/2026-12-05_preregistration/PREREGISTRATION.md` (line numbers below).

| Point | Registration | Here |
|---|---|---|
| A0's lists are built by the frozen program in role a0 | 6.2, lines 495-498 ("A0's own lists are built by `e2_ler.py --role a0`"); `DEVIATIONS_2026-12-01_addendum2.md` item 1 (line 6) | `e2_ler.py --role a0`, byte-identical from the registered package |
| On Kaggle T4 only the frozen program; split by whole lists; program and GPU per list recorded | 6.2 lines 510-513 ("Licence of use") | frozen program; whole lists; manifest records program, its SHA-256, package hash, process and GPU name/UUID per list |
| Remaining lists may run on Kaggle T4 x2, two lists in parallel | 10, lines 951-954 | two processes, one per T4 |
| Code package fixed by its manifest hash | 8.2 lines 671-676; 11 line 970; `EXPECTED_HASHES.json` | checked, plus every file and the Section 11 hashes of e2_ler.py (line 992), eval_common.py (997), eval_fp16.py (977) |
| A0 weights and hash; not redistributed | 2.1 lines 81-86; 11 line 969 | checked; never in the output |
| Seeds, points, lengths | 6.2 lines 471-486; `e2_ler.py` lines 37-46 (`CHUNK`, `SEEDS`, `POINTS`) | all 36 keys of `POINTS` (checked against the imported module), nothing else |
| Sampler seeds per (s, p, b[, d]); chunks of 65,536, X/Z alternating; stop after a full X/Z pair; chunk hashes recorded | 6.2 lines 471-476; `DEVIATIONS_2026-12-01.md` item 1 (lines 6-12); `e2_ler.py` lines 49-51, 96-97, 107-115, 136-140 | unchanged program; `--chunk 65536 --scale 1.0` (the defaults, `e2_ler.py` lines 66, 69) passed explicitly; scale 1.0 writes no `TEST_ONLY_scale` (line 80) |
| Per-shot outputs stored | 6.2 lines 487-488; `e2_ler.py` lines 145-149 | unchanged |
| Engine 'cudnn', calibration per (d, basis), agreement check | 6.2 lines 489-494 | unchanged; recorded per list (pass/fail booleans in the manifest) |
| One shot list per seed and point, shared by A0 and all arms | 6, lines 456-459 | one list per key; merged into one `lists.json` |
| Stim 1.16.0, PyMatching 2.4.0 | 6.2 line 476; 2.3 line 119 | installed and checked; STOP otherwise |
| Blind analysis | 8.11 lines 826-828 | Section 5 below |

**Flags.** My reading: the registration requires **no flag** beyond `--role a0` for A0's lists. Section 6.2 (lines
487-488) lists the stored per-shot items without correlated matching; correlated PyMatching is an alignment item,
"descriptive, outside the tests, may be dropped" (Section 6.7, lines 567-570: "implemented: `e2_ler.py
--correlated`"); `DEVIATIONS_2026-12-01.md` item 7 (line 28) and `e2_ler.py` lines 19-20 ("Optional (§11,
descriptive)"). `--correlated` does not change the lists, the chunk hashes or the registered arrays (`e2_ler.py`
lines 128-134 only append to `corr`; on an exception it records the error and switches itself off). It is
model-independent, so A0's run is the only cheap place to compute it, and the T4 rates the registration cites were
measured on role-a0 runs with `--correlated` (`kaggle/notebook_eval_test_gpu/eval_test_gpu.py`, the a0 call). The
notebook therefore sets `CORRELATED = True`. **A choice, not a registered requirement; fixed ON for every session by
the coordinator (Q1); `push_e2_a0.py` refuses otherwise and `merge_e2_a0.py` refuses a session without it.**

**Per-list processes give the same outputs as one process for many lists.** Each list has its own pair of Stim
samplers seeded only by (s, p, b[, d]) (`e2_ler.py` line 96); the network decisions are f64-exact; the `Evaluator`
carries only counters across lists. The one difference is bookkeeping: each list gets its own calibration and f64
agreement check (an extra ~2,048-shot check per basis per list, which is recorded in that list's `summary_A0.json`).

## 3. Splitting, concurrency, resume

- **Subsets:** `--seeds` and `--points` (`e2_ler.py` lines 64-65, 82-86) select whole lists; the program needs no
  change.
- **Files per run:** each run writes into its `--out`: `A0__<list>.npz` when that list ends (line 145), and
  `lists.json` and `summary_A0.json` **only when the whole run ends** (lines 158-160). Hence one process per list:
  a list's records never depend on a later list finishing.
- **Two concurrent processes:** separate `--out` folders, no shared files, no shared state (each process has its own
  matcher cache and GPU via `CUDA_VISIBLE_DEVICES`); safe.
- **Resume:** none. A list stopped before its end leaves no `lists.json` and must be re-run whole; so every list must
  fit in one session. The longest d = 9 list (p = 0.001, fixed 3x10^7 shots) is about 6 h.
  `DEADLINE_H = min(10.75, QUOTA_H - 0.5)`, where `QUOTA_H` is the remaining Kaggle GPU quota the launcher read when it
  built the session. A list starts only if
  `elapsed + E x slowdown + max(0.25 h, 0.2 x E x slowdown) <= DEADLINE_H`, with E the expected hours of **that** list
  and slowdown = elapsed/expected over the lists already completed by **either** process (>= 1). A list still running
  5 minutes (grace) after `DEADLINE_H` is stopped; one that ends inside the grace counts normally. `push --timeout`
  41,400 s (11.5 h) exceeds deadline + grace + 0.5 h (checked by the launcher); Kaggle's own limit is 12 h.
- **Re-runs.** A list not started, stopped or failed (`.NOT_DONE`) is re-run whole in a later session: add its key to
  a later session of `SESSIONS` (session 8 is the place) and rebuild. The launcher accepts a key named in two sessions
  only if (i) a complete download of the earlier session (`runs/e2_a0/session<j>/attempt<n>/`, never `*.partial`) has
  a manifest marking it not ok, (ii) no downloaded manifest marks it ok, and (iii) the re-run comes after the session
  that failed it. The merge tool refuses a list that is ok in two sessions.
- **Merge:** a per-list `lists.json` is a valid `--lists` file for that list; for the analysis
  (`eval_programs/hypotheses.py` reads one `lists.json` in its `e2_dir`, line 224) the lists are merged by
  `orchestrator/tools/merge_e2_a0.py` (union of the `lists` dictionaries, `chunk` 65,536, SHA-256 checks against the
  session manifests, duplicates refused, provenance per list), into a sealed folder (Section 7).

## 4. Schedule (estimates; hours = expected compute incl. per-list set-up; + 0.3 h session set-up)

Basis: the registration's sizing (Section 6.2 lines 477-484: ~1.2x10^5, ~2.2x10^6, ~1.7x10^7 and 3x10^7 shots at
p = 0.006, 0.003, 0.0015, 0.001) and the measured T4 rate of the frozen program, one process (Section 9 item 9,
lines 885-886: ~1,300-1,500 shots/s at d = 9, p <= 0.003; ~290 at p = 0.006). Per list: p = 0.006 0.25 h,
p = 0.003 0.6 h, p = 0.0015 3.4 h (2.8-4.2 h if A0's rate differs by 20 % from the sizing), p = 0.001 6.0 h (5.8-6.5 h).
d >= 11 (10^6 shots each): 0.8 / 1.5 / 3.5 / 7.0 h at d = 11 / 13 / 17 / 21 are extrapolations (the frozen program has
run only at d = 13 at test scale; at d >= 13 the GPU work grows like d^3 and the f64 rechecks up to like d^6).

Quota needed at push = max(1.25 x expected, HARD_DEADLINE_H + 0.5 h) = **11.25 h for every session** (a session may
run up to its deadline, so the quota must cover it).

| Session | GPU 0 (in order) | GPU 1 (in order) | Expected | Quota needed at push |
|---|---|---|---|---|
| 1 | s1101 d9: p0.006, p0.003, p0.001 (6.85 h) | s1101 d9 p0.0015, s1102 d9 p0.0015 (6.8 h) | 7.15 h | 11.25 h |
| 2 | s1102 d9: p0.006, p0.003, p0.001 | s1103 d9 p0.0015, s1104 d9 p0.0015 | 7.15 h | 11.25 h |
| 3 | s1103 d9: p0.006, p0.003, p0.001 | s1104 d9: p0.006, p0.003, p0.001 | 7.15 h | 11.25 h |
| 4 | s1105 d9: p0.006, p0.003, p0.001 | s1105 d9 p0.0015, s1106 d9 p0.0015 | 7.15 h | 11.25 h |
| 5 | s1106 d9: p0.006, p0.003, p0.001 | d11 s1101-1103, then d13 s1101-1103 (6.9 h) | 7.2 h | 11.25 h |
| 6 (provisional) | d17 s1101, d17 s1102 (7.0 h) | d21 s1101 (7.0 h) | 7.3 h | 11.25 h |
| 7 (provisional) | d21 s1102 | d21 s1103 | 7.3 h | 11.25 h |
| 8 (provisional) | d17 s1103 + any re-runs | re-runs | 3.8 h + | 11.25 h |

Totals: sessions 1-5 (all d = 9 lists, d = 11 and 13) about 35.8 session-h; sessions 6-8 about 18.4 session-h
(very uncertain); about 54 session-h in all. `python orchestrator/tools/push_e2_a0.py --plan` prints this table from
the notebook itself. Sessions 6-8 are re-planned (coordinator decision Q3, after session 5) from the d = 11/13 lists'
times, which are sealed: whoever re-plans reads `SEALED_DO_NOT_OPEN/<list>/timing.json` of those lists only after the
blind period allows it, or re-plans from the session-level elapsed time of session 5 (in the manifest) alone. Only the
SESSIONS table and EXPECTED_H change; the launcher re-checks coverage.

**Quota.** 30 GPU-h per week, reset Saturday 00:00 UTC (`p6_queue.py` line 300). A T4 x2 session costs its wall time
once (Kaggle smoke test: 8.86 min of session, 0.15 h of quota; `evidence/kaggle-smoke/KERNEL_STATUS.json` and ledger
rows 28-29). Section 8.7 (lines 761-762): push only if the remaining quota is at least 1.25 x the expected hours, with
the accelerator flag, and check at 15 minutes; here, stricter, at least HARD_DEADLINE_H + 0.5 = 11.25 h. The launcher
reads the quota with `python -m kaggle quota` (or takes `--quota-h`), refuses below 11.25 h, writes it into the
session as `QUOTA_H`, and prints a loud PRECONDITION banner when it cannot read it. Plan: week of 2026-12-05:
sessions 1-3 (~21.5 h; session 3 is pushed with ~15.5 h left); week of 2026-12-12: sessions 4-6 (~21.7 h); week of
2026-12-19: sessions 7-8 (~11 h). **The cross-venue
check needs Kaggle too** (Section 8.8 lines 778-781: 4 training runs of ~2.0 h, each pushed only with >= 2.5 h
remaining, ~8-10 h of quota in the week they run; plus check (d), ~1 session-h, Section 10 lines 955-956): those
runs come last in the training queue; when they are ready they take precedence, and an E2 session is not pushed if it
would leave less than ~10 h in that week. Later, Section 10's rule may also send fine-tuned-model lists to Kaggle T4
(0-57 session-h, lines 951-954), so finishing A0's lists now frees quota for then.

**One Kaggle GPU session at a time**: never push an E2 session while a study training kernel or another E2 session is
running or queued (each session has its own kernel slug `ideaa-e2-a0-s<k>`, so pushing session k+1 does not touch the
outputs of session k).

## 5. Blindness (Section 8.11, lines 826-828)

- The kernel log (`kernel_log.txt` and Kaggle's `<slug>.log`, which is the same stdout) holds only: step names, exit
  codes, statuses, session-level elapsed time of the set-up steps, GPU names, versions, the package/program/weights
  hashes, pass/fail of the checks and the SHA-256 of every output file. No count, rate, list length, number of chunks
  or shots, and **no per-list time**: per-list lines (key, process, exit code, status) are held back and printed
  unstamped, in key order, only after both processes have ended (Kaggle's own log stamps every stdout line with its
  time, so printing them as they happen would date each list's end).
- Per-list start/end UTC and elapsed hours exist only in `SEALED_DO_NOT_OPEN/<list>/timing.json`. The notebook uses
  timing internally (start decisions) without printing it.
- `e2_ler.py` prints one result line per list on stdout (`e2_ler.py` line 155: shots, pipeline errors, LER, event
  sums, SDR). That stdout is redirected to `SEALED_DO_NOT_OPEN/<list>/e2_stdout.txt`, never printed. Its stderr carries
  no print of the program (warnings/tracebacks only) and goes to `diagnostics/<list>.stderr.txt`, also never printed.
- `SESSION_MANIFEST.json` holds session-level start/end UTC and elapsed time, and per list only non-time fields:
  key, process, GPU, status, exit code, arguments, check booleans, file hashes; no number taken from the sealed files.
- Residual proxies, stated: (i) the session's total elapsed time and which lists were "not started (insufficient
  time)" are a very coarse proxy of the session's list lengths; (ii) file **sizes** of the npz files grow with the
  list length: do not open the Output tab of the kernel on Kaggle and do not list sizes of `SEALED_DO_NOT_OPEN/`.
- After download: read only `SESSION_MANIFEST.json`, `kernel_log.txt`, `FILES.sha256`; open a list's stderr file
  only if its exit code is non-zero, and report only the error type. `merge_e2_a0.py` prints only keys, counts and
  hashes, and keeps every per-list file (summary, stdout, lists.json, timing.json) under `SEALED_DO_NOT_OPEN/`;
  `PROVENANCE.json` has no time field.

## 6. Record keeping (per session, `SESSION_MANIFEST.json`)

Session number, venue `kaggle-t4x2`, program `audit/eval_programs/e2_ler.py (frozen)`, `accelerated_program_used:
false`, its SHA-256 and those of eval_common.py, eval_fp16.py and every `release/src` module, the package manifest
hash (and the tarball hash, with a flag whether it is the 2026-12-05 upload), the weights hash, `correlated`, the
versions, CPU model and flags, threads per process (2), GPUs from nvidia-smi and the device each process sees, the
Stim check, the deadline settings (QUOTA_H, DEADLINE_H, grace, margins), start/end UTC of the session; per list:
seed, d, p, process, GPU (name, UUID), program and package hashes, arguments, exit code, status, check booleans,
SHA-256 of each output file (per-list times: sealed `timing.json` only).

**Ledger.** `orchestrator/eval_ledger.jsonl` (new, append-only; `ledger.jsonl` is never touched: `p6_queue.py` is
hash-locked by `launch_check.py`, Section 8.7 lines 756-760). Rows: `e2_a0_push` (written by the launcher at build
time to `build/session<k>.push_row.json`, printed, and appended by `push_e2_a0.py <k> --record-push` after a
successful push; refused if the built script changed or the row is already there): session, kernel, private,
accelerator, program and package hashes, script SHA-256, lists, correlated, expected hours, quota at build, deadline,
push timeout. `e2_a0_merged` (appended by `merge_e2_a0.py`): output folder, sessions, lists merged, missing lists,
SHA-256 of the merged `lists.json` and of `PROVENANCE.json`. Both tools refuse a `--ledger` named `ledger.jsonl`.

## 7. After the sessions: download, merge, later use

1. Download each session into a NEW side folder and rename it only when complete (Section 8.7 practice; the
   launcher prints both commands):
   `python -m kaggle kernels output KAGGLE_ACCOUNT/ideaa-e2-a0-s<k> -p runs/e2_a0/session<k>/attempt<n>.partial`, then,
   if it exited 0 and `e2a0_s<k>/SESSION_MANIFEST.json` and `FILES.sha256` are present,
   `Rename-Item runs/e2_a0/session<k>/attempt<n>.partial attempt<n>`. The launcher and the merge tool ignore / refuse
   `*.partial` folders.
2. Merge (no GPU, prints no result):
   `python orchestrator/tools/merge_e2_a0.py --out runs/e2_a0/merged runs/e2_a0/session1/attempt1 ... --require-all`
   gives `runs/e2_a0/merged/PROVENANCE.json` (unsealed: which session, program and GPU built each list; no times) and
   `runs/e2_a0/merged/SEALED_DO_NOT_OPEN/` with `lists.json` (all 36 lists), `A0__<list>.npz` and `per_list/` (each
   list's own `lists.json`, `summary_A0.json`, sealed stdout, `timing.json`). It requires, for every list, `lists.json`,
   `A0__<list>.npz`, `summary_A0.json` and `e2_stdout.txt` in the session manifest with matching SHA-256, and refuses
   sessions whose correlated flag is not true or whose stim / PyMatching versions differ from the pins.
3. Fine-tuned models, L4, accelerated program (verdict 1), with `E=runs/e2_a0/merged/SEALED_DO_NOT_OPEN`:
   `python e2_ler_fast.py --lists $E/lists.json --a0-dir $E --a0-label A0 --src <src>
   --prep <prep> --weights <ema_fp16.safetensors> --label <arm_seed> --out <dir> [--seeds ..] [--points ..]`.
   It re-draws every chunk on L4 and refuses if a chunk hash differs, and recomputes PyMatching-alone on the first
   chunk of every list and basis and compares it with A0's T4 file: both are cross-platform checks of these lists.
4. Fine-tuned models on Kaggle T4 (frozen program only):
   `python e2_ler.py --role model --lists $E/lists.json --src <src> --prep <prep> --weights <w>
   --label <arm_seed> --out <dir> --seeds <s> --points <d>:<p>`; every requested list must be in the `--lists` file
   (a single list's `$E/per_list/<list>__lists.json` also works).
5. Analysis: `hypotheses.py` takes an `e2_dir` holding `lists.json` and every label's `<label>__<list>.npz`: a copy
   of `$E` plus the models' npz files (kept sealed until all training runs end).

## 8. Risks

1. **Two concurrent frozen processes on one T4 x2 machine were never measured.** The 1,300-1,500 shots/s are for one
   process; on L4 two frozen processes on one GPU gave far less than twice one, and CPU-thread oversubscription halved
   the accelerated program until threads were limited (Section 6.2 lines 515-518). Here each process has its own GPU
   and `OMP/MKL/OPENBLAS_NUM_THREADS = 2`. If the rate per process is still lower, the start guard skips lists rather
   than lose them; session 1's total elapsed time and its not-started lists show it, and the table is re-planned.
2. **Thread setting (accepted by the coordinator, Q2).** An environment setting; it can change only the summation
   order of f64 arithmetic, while every decision is the f64 decision (the L4 runs with 4 threads per worker gave
   identical outputs).
3. **d = 17 and 21 never ran in the frozen program**; time could exceed a session, and the T4's 16 GB may not hold
   batch 1,024 at d = 21 (about 5 GB per 128-channel activation). If so, the list fails or is stopped (no partial
   output); fall-back: the frozen `e2_ler.py --role a0` on the L4 machine (allowed, verdict 2), at GCP cost (decided
   after session 5, Q3).
4. **List lengths are set by A0's errors**; if A0's rate is lower than the sizing estimate, error-rule lists take
   longer (the guard handles it; at worst a list moves to session 8).
5. **Kaggle image drift** (Python, numpy, torch differ from the 2026-12-01 test): recorded; decisions are f64-exact;
   Stim and PyMatching pinned; the Stim check guards the lists.
6. **A session that Kaggle kills** (beyond 12 h, quota exhausted, or an infrastructure failure) may lose all its
   outputs, not only the running list: hence ~7 h sessions, the self-stop at min(10.75 h, quota - 0.5 h) and the
   11.25 h quota precondition.
7. **The inputs dataset version cannot be pinned** (Section 8.2 line 666): a later upload would be refused by the
   hash checks (no wrong code can run; the session would STOP). `prepare-inputs` is already locked after the first
   study push (`p6_queue.py` lines 676-678).
8. **Quota bookkeeping:** `p6_queue.py`'s fall-back quota estimate (used only when `kaggle quota` is unreadable)
   counts only its own pushes, not these sessions; keep `kaggle quota` readable before every push.

## 9. Decisions (coordinator, 2026-12-06) and what stays open

- **Q1** `--correlated` ON for all sessions (fixed; enforced by the launcher and the merge tool).
- **Q2** 2 threads per process (`THREADS_PER_PROCESS = 2`).
- **Q3** d = 17 and 21 for A0, T4 (sessions 6-8, provisional) or L4: **open, decided after session 5.**
- **Q4** No deviation (Section 6.2 lines 510-513 allow any whole list on T4 with the frozen program, recorded);
  the coordinator notes it in `gcp_kit/RUN_LOG.md`.
- **Q5** Confirmed: allowed while Google Cloud trains, provided no Kaggle training kernel runs at the same time.
- **Q6** Pushes and merges are recorded in `orchestrator/eval_ledger.jsonl` (Section 6).
