# Map of the audit code

This page explains the modules by what they do. Every program of the deposit is listed with its own
description in [`INVENTORY.md`](INVENTORY.md), which `tools/make_inventory.py` writes from the files themselves.

`src/`, `src_pairs_d9/`, `vm/` and `notebooks/` are the code **as it ran**, unchanged apart from one word: in
five test files of `src/tests/` the name of the author's Kaggle account is written `KAGGLE_ACCOUNT` (rule K1 of
`tools/assemble_release.py`; `results/FILTERED_FILES.tsv` lists them with the SHA-256 of the file that ran, and
level 0 uses that digest). With that exception `src/` and `vm/` are byte for byte the files of the last run
(the pre-specified measurement, run C): that run wrote the SHA-256 of each of them in
`results/resultados/2026-11-28_034748_medidaG_c/ideaA_results_small/code_files_sha256.txt`, and
`verify/verify.py --level 0` compares. Earlier runs ran earlier states of the same files; each run's own
`code_files_sha256.txt` records which. `src_pairs_d9/` is the code of the study of all pairs, which ran
afterwards from a dataset of its own.

Words used in the code: "my copy" = the audit's independent implementation; "the vendor" = NVIDIA; "hit" =
failing set; "demonstrated case" = certified failing set; "symptom" = syndrome; R4.2, R4.3, R4.4 = the three
certificates; "session" = a run of one stage (the paper's stages 1 to 6 are sessions 2 to 7; `README.md`,
"Stages and run folders"). The code refers to working documents that are not in the deposit (`reports/...`,
`kaggle/PASOS_...`); see `docs/WHAT_IS_NOT_INCLUDED.md`.

## The independent copy of the pipeline (what levels 1 and 2 of `verify/verify.py` import)

| module | what it does |
|---|---|
| `src/circuit.py` | builds the Stim memory circuit (`build_circuit(d, T, basis, p)`), its two detector error models (`dem_for_matching`: decomposed, the matching graph; `dem_plain`: undecomposed, the mechanisms), the list of mechanisms (`mechanisms_from_dem`: the index used everywhere), the syndrome of a set (`symptom_xor`) and the same by inserting faults in the noiseless circuit (`FaultInjector`, `verify_two_paths`) |
| `src/encode.py` | detection events to the network's input tensor; which output cells are decisions; the meaning of each output cell |
| `src/st_reader.py` | reads a `.safetensors` file with numpy only; the published names, sizes and SHA-256 of the two files |
| `src/model.py` | the network's forward pass in numpy, in double precision (`forward(net, x, "f64")`), with emulations of reduced precision used as information |
| `src/pipeline.py` | threshold, corrections, residual syndrome, logical frame; builds the PyMatching decoder as NVIDIA's runner does; `run_network`, `pm_decode` |
| `src/exact_matching.py` | **the exact-weight certificate** (R4.4): the matching graph read from PyMatching and rebuilt from the model, exact shortest paths in the graph doubled by the logical parity, a dynamic programme over subsets of events, the bound delta on PyMatching's weight discretisation, `r44_verdict` |
| `src/certify_interval.py` | **the interval certificate** (R4.3): centre-radius enclosure of every layer with a bound on the rounding of the computation itself, enclosure of the activation from four proved facts, tanh bracketed by MPFR through gmpy2, `certify` |
| `src/_util.py` | hashing, JSON, logging helpers |

## Validation against NVIDIA's code

| module | what it does |
|---|---|
| `src/reference_dump.py` | the one script that imports and runs NVIDIA's code: its network module in double precision and in 16 bits with and without compilation, and its unmodified program through its launcher; writes what `compare_reference.py` and `confirm_hits.py` read |
| `src/compare_reference.py` | rules 1 and 2: the copy against NVIDIA's dump, check by check; fixes the margin on calibration shots |
| `src/inspect_weights_header.py` | prints the header of a weight file without executing anything from it |
| `src/rules_gate.py` | refuses to start a run unless the rules carry the author's acceptance and the accepted text has the pinned digest |
| `src/scan_weight1.py` | every single mechanism through the pipeline (Fast model, d = 9) |

## Stages 1 to 3 (sessions 2 to 4)

| module | what it does |
|---|---|
| `src/search_multi.py` | the search of stage 1 (Fast model, d = 9, sets of 2 to 4): families A, B, C, the write-ahead ledger of rule 3, checkpoints, the records of the failing sets |
| `src/confirm_hits.py` | the failing sets through NVIDIA's code, compared with the copy: the first certificate |
| `src/transfer.py` | the image of a set in a code of another distance, at the level of circuit faults |
| `src/s3_common.py`, `src/session3.py` | stage 2: the two proofs for the 490 sets, the images at d = 11 and 13 |
| `src/s3_section4.py`, `src/rate_sums.py` | the certified floor on the 61 grid values and the sampled rates of PyMatching alone |
| `src/s3_summary.py` | the verdicts and the summary of stage 2 |
| `src/screen_torch.py` | the single-precision screen: a port of `model.py` to PyTorch for the graphics card, used from stage 3 on |
| `src/search4.py` | the search of stage 3 (Accurate model, d = 13, sets of 1 to 6): families S, T, D, A, B, the screen and the re-evaluation in double precision |
| `src/session4.py`, `src/s4_rule4.py` | stage 3: inputs, the two proofs on its failing sets, the guard that restarts the interval certificate before memory runs out |
| `src/s4_summary.py` | the verdicts and the summary of stage 3 |

## Stage 4 (session 5)

| module | what it does |
|---|---|
| `src/session5a.py`, `src/s5a_inputs.py` | part A: the driver, and the inputs pinned by SHA-256, with the certified sets of every model and distance in one internal format |
| `src/s5a_distance.py` | the fault distance of the circuits; the runner that gives a command its own process with a time limit |
| `src/s5a_radius.py` | the matcher's guarantee W < W_min / 2, completed, and the recorded failures of PyMatching alone; no network is evaluated |
| `src/s5a_ball.py` | an independent re-evaluation of the pre-decoder in ball arithmetic, with Arb through python-flint |
| `src/s5a_deposit.py` | runs the verification script of this deposit on the deposited data, as a test of the script |
| `src/s5a_summary.py` | the summary of part A |
| `src/session5b.py`, `src/s5b_core.py` | part B: the driver, and the numbers and decision rules of the plan as pure functions |
| `src/search5.py` | the search of part B (Fast model, sets of 2 to 4, one distance per call: 13, then 17, then 21) |
| `src/s5b_rule4.py`, `src/s5b_summary.py` | the two proofs on the list of failing sets of part B; its verdicts and summary |

## Stage 5 (session 6)

| module | what it does |
|---|---|
| `src/session6.py`, `src/s6_core.py` | the driver, and the numbers and decision rules of the plan as pure functions |
| `src/s6_families.py`, `src/search6.py` | how the candidates are produced (subsets of five to eight mechanisms of one minimum-weight logical path per basis at d = 17), and their evaluation |
| `src/s6_search_step.py` | the steps around the search: the inputs, the check of the port, the whole search step |
| `src/s6_ledger.py` | the ledger of rule 3 of the Fast model in this stage |
| `src/s6_rule4.py`, `src/s6_summary.py` | the two proofs on the one list of failing sets; the verdicts and summary |

## Stage 6 (session 7)

| module | what it does |
|---|---|
| `src/session7.py`, `src/s7_core.py` | the driver of both parts, and the numbers and decision rules of the plan as pure functions |
| `src/s7_eval.py` | part A: the 148 sets fixed in advance through the real circuits and the network, in double precision |
| `src/s7_ledger.py` | the ledger of rule 3 of the Fast model in this stage |
| `src/s7_rule4.py`, `src/s7_summary.py` | the two proofs on the failing sets of part A; the summary and the exit code of each part |

The file of the 148 sets and the script that wrote it are in `results/dataset_code/session7_inputs/`.

## The reading of the stored outputs

| file | what it does |
|---|---|
| `notebooks/mechanism_c.py` | what the Fast pre-decoder did on the candidates that stages 4 and 5 had stored and that are subsets of the one minimum-weight logical path per basis; no network is evaluated |
| `notebooks/mechanism_c7.py` | the same reading on what part A of stage 6 stored, made after its result was seen |

## The two sampled measurements

| module | what it does |
|---|---|
| `src/f_core.py`, `src/f_measure.py` | the exploratory measurement: its numbers, pins and pure rules; the sampling at d = 9 of the Fast pipeline and of PyMatching alone on the same shots |
| `src/f_reeval.py` | the audit's copy in double precision on the shots that can change a count |
| `src/f_ledger.py`, `src/f_stats.py`, `src/f_summary.py` | its ledger; its statistics and sentences (standard library only); its summary |
| `src/g_core.py`, `src/g_measure.py` | the pre-specified measurement: its numbers, pins and pure rules; the measurement of one run (the technical test, or run A, B or C) |
| `src/g_dump.py`, `src/g_vendor.py` | how this measurement runs NVIDIA's code without changing any file of it; the file handed to NVIDIA's code for one comparison, and the audit's own reading of what that code returned |
| `src/g_ledger.py`, `src/g_stats.py`, `src/g_summary.py` | its ledgers, one per run; its statistics and mechanical decisions (standard library only); the summary of one run |

## The study of all pairs at d = 9 (`src_pairs_d9/`)

| module | what it does |
|---|---|
| `src_pairs_d9/pq_core.py` | the pure core: the order of the pairs, the blocks, how a run resumes, the hashed sample, the ledger and the verdict |
| `src_pairs_d9/pq_run.py` | the driver on a graphics card: every pair screened once at both values of p, and the re-evaluation in double precision |
| `src_pairs_d9/pq_dual.py` | the launcher for two graphics cards: the split of the blocks, the merge of states and ledgers, the check across cards |
| `src_pairs_d9/tests/` | pure tests of the three, with stand-ins for the network, the circuits and the matcher |

The study uses, unchanged, the screen (`src/screen_torch.py`), the pipeline (`src/pipeline.py`) and the
double-precision re-evaluation (`src/f_reeval.py`) of the audit.

## Self-checks

`src/tests/run_all.py` runs the 154 self-checks of the modules of the validation and of stages 1 to 3 (small
codes, synthetic networks, hand-computed cases, mpmath as the reference of the interval arithmetic). The later
stages and the two measurements have test files of their own (`test_session5a.py`, `test_session5b.py`,
`test_session6.py`, `test_session7.py`, `test_measure_f.py`, `test_measure_g.py`). The self-checks ran as the
first step of every run of a stage or of a measurement, and their output is in each run's logs. For part B of
stage 4, for stages 5 and 6 and for both measurements they also ran alone beforehand, in a notebook without a
graphics card (the `notebooks/selfcheck_*.py` files; the folders of `results/resultados/` named *pruebas* and
*comprobacion*). The
self-checks need numpy, stim, pymatching and mpmath, and PyTorch for the screen and the searches that use it;
they read no weight file and nothing of NVIDIA.

These are the audit's own checks of its code. The checks of the **deposit** are `verify/verify.py` and
`tests/` at the top of the repository.

## Running a run

| file | what it does |
|---|---|
| `vm/setup.sh` | prepares the machine: versions, packages, and (only when NVIDIA's code is to run) the clone of its repository at the pinned commit |
| `vm/run_session1.sh` … `vm/run_session7b.sh`, `vm/run_measure_f.sh`, `vm/run_measure_g.sh` | the ordered steps of a run, each with its time limit, its log and its exit code |
| `vm/collect_small_results.py` | gathers the small result files and lists the large ones with their SHA-256 |
| `notebooks/ideaA_session1.py` … `ideaA_session7b.py`, `ideaA_measure_*.py`, `ideaA_pairs_d9_*.py` | the entry file of each Kaggle notebook: finds the code and the weight files, checks the acceptance of the rules, runs the steps, always writes the small results |

`docs/REPRODUCE.md` says what running a run again would need. It was not tried from this deposit.
