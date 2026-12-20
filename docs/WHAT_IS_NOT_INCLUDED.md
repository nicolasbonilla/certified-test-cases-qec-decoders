# What is not in this deposit, and why

Four things are excluded on principle, and `verify/verify.py --level 0` fails if one of them is found in the
tree (its group of checks "exclusions"). The rest of this page lists what else was left out and where its
digest is.

`results/EXCLUDED_FILES.tsv` lists every file of the stored results that is not here, with its size, its
SHA-256 and the rule that excluded it; `results/FILTERED_FILES.tsv` lists every deposited file in which
lines were changed, with the SHA-256 of the stored file and of the deposited one. The counts of this page are
those of the two lists:

| list | rule | files | what |
|---|---|---|---|
| excluded | V1 | 459 | the reference dumps of NVIDIA's code (section 2) |
| excluded | G1 | 60 | the same, for the pre-specified measurement (section 2) |
| excluded | G2 | 6 | the console logs of NVIDIA's reference dump in that measurement (section 2) |
| excluded | V2 | 60 | the logs that print the header of a weight file with statistics of each tensor (section 1) |
| excluded | V3 | 25 | the archives of the folders as downloaded (section 6) |
| excluded | S1 | 3 | files left out for their size and type (section 6) |
| excluded | Z0 | 47 | empty files |
| filtered | R1 | 41 | logs in which the statistics of the weight files were replaced by a marker (section 1) |
| filtered | P1 | 1 | a report in which the paths of the author's machine were replaced by placeholders (section 4) |
| filtered | K1 | 225 | files in which the name of the author's Kaggle account is written `KAGGLE_ACCOUNT` (section 4) |

A file changed by two rules is counted under each.

## 1. The weight files of the audited models — never

The two files belong to NVIDIA and are distributed by NVIDIA on Hugging Face under the NVIDIA Open Model
License. The deposit identifies them and nothing more:

| model | file | bytes | SHA-256 |
|---|---|---|---|
| Fast (model 1) | `ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors` | 1,826,360 | `22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05` |
| Accurate (model 4) | `ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors` | 3,596,688 | `a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b` |

Also excluded, as derived from the files themselves: the dump of their header with the minimum, the maximum
and the norms of each tensor.

- The logs that hold that dump in every run, `logs/00_weights_<model>.log` and `logs/00_model_<model>.log`,
  are not copied (rule **V2**).
- The console of a run repeats the last lines of those logs. In the copies of the console logs and of the
  logs of the runs (rule **R1**) the three statistics of each row were replaced by the words "three statistics
  of the weight file removed in the public deposit". `results/FILTERED_FILES.tsv` gives, for each of these
  files, the SHA-256 of the stored file and of the deposited one. Nothing else in those logs was changed.

What the deposit does say about the files is what the paper says: the number of layers, the kernel size, the
receptive field, the number of parameters and the 16-bit format, which are in the header's metadata and in
NVIDIA's own paper. Kept as results of the audit, not as statistics of the files: every output of the
network (logits, margins, decisions), and one number per model, the bound "from the weights alone" on the
rounding error of a logit, which is the reason why the first form of rule 1 could not be met
(`docs/RULES_AND_PLANS.md`); it appears in the summaries of the validation and in the logs.

## 2. NVIDIA's code and anything made by copying its content — never

One exception, in the fine-tuning study only: the patch files under `retraining/` that record our changes to
NVIDIA's training code show the lines of NVIDIA's files that surround each change and the lines that a change
removes. That repository is under the Apache License, Version 2.0, and `retraining/licenses/` holds its `LICENSE`
and `NOTICE` files. Everything below is about the audit.

The audit ran NVIDIA's public repository `github.com/NVIDIA/Ising-Decoding`, unmodified, at commit
`12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`, inside the runs. None of its files is here. The stored results
held, in eleven folders `ref_*` and `smoke_ref_*`, what the audit's driver wrote while running that code, and
in four folders `nvidia_k*` the same for the pre-specified measurement. **All 519 files of those folders were
left out** (rules **V1** and **G1**):

| files | what |
|---|---|
| 48 | `circuit_nvidia_raw.txt`: the circuit text written by NVIDIA's generator |
| 126 | `launcher_outputs/*/.hydra/*.yaml`: configuration dumps of NVIDIA's launcher |
| 42 | `launcher_outputs/*/config/config_*.yaml`: NVIDIA's configuration file as resolved |
| 50 | `*.overrides.txt`: the overrides given to it |
| 100 | `run.log`, `inference.log`: output of NVIDIA's program |
| 50 | `launcher_compile0.log`, `launcher_compile1.log`: console output of NVIDIA's launcher |
| 48 | `stim_samples/metadata_X.json`, `metadata_Z.json`: headers in NVIDIA's sample format |
| 25 | `case.json`: the audit driver's record of a case, which embeds NVIDIA's configuration and the header of the weight file |
| 15 | `MANIFEST.json`: the audit driver's record of the run |
| 15 | `versions.json`: package versions and the SHA-256 of NVIDIA's files, written by the audit driver |

The eleven folders are `ref_fast_d9`, `ref_accurate_d13` and `smoke_ref_d3` (validation), `ref_hits`
(stage 1), `ref_nvidia_fast_d11` and `ref_nvidia_fast_d13` (stage 2) and `ref_nvidia` (both runs of stage 3,
part B of stage 4, stage 5 and part B of stage 6). The four folders `nvidia_k1` to `nvidia_k4` are those of
the four comparisons of the pre-specified measurement (runs A, B and C). The last three kinds of file are the
audit's own, but they sit in those folders and repeat NVIDIA's content, so the whole folders went. Also left
out are the six console logs of NVIDIA's reference dump in that measurement, `04c_dump_k*.log` (rule **G2**).
`results/EXCLUDED_FILES.tsv` lists each of the 525 files with its size and SHA-256.

**What is kept about NVIDIA's code** is the audit's own comparison and digests:

- `compare_summary.json`, `compare_table.txt`, `margins.json` (validation): the comparison of the audit's copy
  with NVIDIA's code, check by check, with counts and verdicts;
- `confirm_hits.csv`, `confirm_summary.json`, `confirm_table.txt` (stages 1 to 6): for each failing set
  submitted, whether each run of NVIDIA's code returned the failure;
- for the pre-specified measurement, the audit's own records of the configuration (`g_config_k*.json`,
  `g_vendor_k*.json`, `g_config_setup.json`: names, digests and the keys that differ, no configuration text)
  and the counts of NVIDIA's outcomes on the shots given to it;
- `work/logs/nvidia_tree_blobs.txt`: the names and git blob hashes of the files of NVIDIA's repository at the
  pinned commit (names and hashes, no content);
- the logs of the audit's driver (`logs/*_dump_*.log`, `logs/*_setup_nvidia.log`), which report what was run
  and the counts obtained;
- `FILES_COPIED.tsv` and `LARGE_FILES_NOT_COPIED.tsv` of each run, which name the excluded files with
  their SHA-256.

`src/reference_dump.py` is the audit's driver: it imports and runs NVIDIA's code, and contains none of it.

## 3. Credentials — none exist in the material

No token, key or password was found in the material, and the programs of the runs use none. Files whose name
contains "api-key" or "token" were never opened while the deposit was assembled (there was none in the
material). Level 0 searches every text file for strings shaped like access tokens.

## 4. Paths of the author's machine, and the names of the Kaggle accounts

No file of the deposit contains an absolute path of a personal machine (level 0 checks it). The files of the
material that contained one were left out: the LaTeX build logs of the paper and the step-by-step
instructions for launching the Kaggle notebooks (section 6). In one report of `docs/session_reports/` such
paths were replaced by placeholders (rule **P1**). Paths that begin with `/kaggle/` are those of Kaggle's own
machines and are kept.

The name of the author's Kaggle account is in no file either. Kaggle prints the owner of a private dataset or
notebook in its paths (`/kaggle/input/datasets/<owner>/...`) and identifiers (`<owner>/ideaa-...`), so the name
stood in the stored results and logs, the reports, two plans and five test files. In the deposit it
is written `KAGGLE_ACCOUNT` everywhere (rule **K1** of `tools/assemble_release.py`); nothing else in those
files changes. `results/FILTERED_FILES.tsv` lists every file changed, with the SHA-256 of the stored file and
of the deposited one. Where a run recorded the digest of such a file (a plan, a test file, a result carried as
input by a later run), level 0 compares the recorded digest with that of the stored file, and it fails if
another owner name appears in any file. A file changed by this rule alone is the stored file again, byte for
byte, once the name is written back: `verify/verify.py --level 0 --account-name NAME` makes that comparison for
a reader who has the name. Under `retraining/` the same rule holds with its own list (`retraining/FILTERED_FILES.tsv`),
and the name of any other account under which a notebook ran is written `OTHER_KAGGLE_ACCOUNT` (rule **K2**).

## 5. In the repository as one archive, not as plain files: the large result files

Six stored result files of 18 to 41 MB (179 MB of JSON together) are listed with their SHA-256 in
`results/LARGE_FILES.tsv`. As plain files `.gitignore` keeps them out of the Git repository; the repository
holds them compressed, in `results/LARGE_FILES.zip` (5 MB). `python -I -B tools/large_results.py unpack`
writes them in place, each checked against its SHA-256 (`docs/REPRODUCE.md`). Before that, level 0 still
runs and passes, and says which checks it skipped. This is the only archive of the deposit, and level 0
checks that it holds those six files and nothing else. The outputs per shot of the fine-tuning study are numpy files
(`.npz`, under `retraining/` only); level 0 checks the name of every array they hold.

## 6. Left out by decision

| what | why it is not here | digest kept |
|---|---|---|
| the archives `*.tar.gz` of the folders as downloaded | duplicates of the folders that are here, and they embed the files of sections 1 and 2 (rule **V3**) | `results/EXCLUDED_FILES.tsv` |
| the checkpoint of the search of stage 3 (60 MB, a numpy archive with one row per candidate) and two blocks of the timing run of the study of all pairs (numpy archives) | size and binary format (rule **S1**) | `results/EXCLUDED_FILES.tsv` |
| the large outputs that stayed on Kaggle (several GB: per-shot arrays, the decisions of every run of NVIDIA's code, the blocks of the study of all pairs, the file of exact weights of stage 3) | never downloaded | `LARGE_FILES_NOT_COPIED.tsv` of each run, with SHA-256, where the run wrote one |
| an earlier folder of self-checks of the pre-specified measurement | superseded by the folder of self-checks that is here | — |
| working notes, the instructions for launching each Kaggle notebook and the metadata files of the Kaggle notebooks and datasets | written for the author's machine and account (section 4); `docs/REPRODUCE.md` says what a notebook needs | — |
| the earlier texts of the plans, which their change records mention | not part of the material assembled | the change record of the plan of stage 4 gives the digest of its first text |
| the working copy of NVIDIA's repository and of the model cards | section 2 | — |
| the log of the verification of the paper's references, earlier texts of the paper, LaTeX by-products | working files | — |

`paper/main.tex` and `paper/supplement_record.tex` are the author's sources with every comment removed; the
text is untouched.
