# retraining/ — the registered fine-tuning study

This folder holds the second part of the paper: a preregistered, blinded study that fine-tunes NVIDIA's released
pre-decoder on the certified failing sets of the audit and asks whether the failures go away and at what price
(the paper's section on the fine-tuning study). The plan was registered on OSF on 2026-12-05
(https://osf.io/r4m7a/), before any fine-tuned model existed. The registration was kept under embargo while the study ran and was made public when the paper was posted.

Everything here can be checked against that registration with Python alone:

```
python -I -B verify/verify_study.py
```

## What is here

| path | what it is |
|---|---|
| `registration/` | the three files uploaded to the registration (`PREREGISTRATION.md`, `MANIFEST.sha256`, `EXPECTED_HASHES.json`), the dated log of deviations (`DEVIATIONS_LOG.md`) and the analysis decisions written before any result was looked at (`ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md`) |
| `registered/` | every file that the registered manifest names, at its registered path: the frozen evaluation programs, the training patches, the splits and test sets, the evidence of the work done before registration |
| `records/` | what happened: the two run ledgers, the cost ledger, the price list and settings in use, and for every training run its logs and its final record |
| `programs/` | the tools that dispatched, collected and merged the runs, the program that writes every table and number of the paper's section, and the programs of the analyses added after the results were opened (`eval_programs_extra/`, with its own `README.md`); none of them was registered |
| `results/` | the evaluation outputs, the file that names which output feeds which table (`paper/retraining/inputs.json`), the generated tables and numbers, the pilot's outcome with the fraction of certified examples it selected (`orchestrator/F_CHOSEN.json`) and the record of when the results were opened (`orchestrator/UNBLINDED.txt`); also the outputs of the analyses added after that moment, which the paper labels as such (`runs/e1_a0w`, `runs/certify_new`, `runs/explore`), of the hardware comparison (`runs/e6`) and of the pair study of the fine-tuned models (`runs/pairs_d9_model`) |
| `REGISTERED_FILES.tsv` | one row per registered file: its registered path, its place in this deposit, the registered SHA-256, the SHA-256 of the deposited file, and the rule (below) if its bytes differ |
| `FILTERED_FILES.tsv` | every file whose bytes a rule changed, with the SHA-256 of the stored file and of the deposited one |
| `NOT_DEPOSITED.tsv` | every file that is deliberately absent, with its size, its SHA-256 and the reason |

The registered manifest has SHA-256
`71e5e39eea67de72cd8df60b49c1c6f8b55be8f2d47f9924d6ca4c0f6e001508`; it names 528 files, of which 508
are copied under `registered/` and 20 are files that the audit part of this deposit already holds
(`REGISTERED_FILES.tsv` gives their place).

## What the check establishes

`verify/verify_study.py` reads nothing outside the deposit and reports six checks:

1. `registration/MANIFEST.sha256` has the SHA-256 that the registration names.
2. Every file named by that manifest has exactly one row in `REGISTERED_FILES.tsv`, with the registered digest,
   and no row names any other file.
3. Every such file is in the deposit with the digest of its row; where the row says `identical`, that digest is
   the registered one.
4. Every file changed by a rule is listed in `FILTERED_FILES.tsv` with the digest of the stored file, which for a
   registered file is the registered digest.
5. With `--account-name NAME`: the registered files changed by rule K1 alone are the registered files again,
   byte for byte, once the name is written back (in memory only).
6. No weight file is in this folder, and no file listed in `NOT_DEPOSITED.tsv`.

Result on this deposit (2026-12-20): PASS, 6 checks with `--account-name`.

## Four rules changed bytes

The stored files are deposited as they are, with four exceptions that apply to text files only:

- **K1** — the name of the Kaggle account under which the private notebooks ran is written `KAGGLE_ACCOUNT`
  (the same rule as in the audit part).
- **K2** — the name of another Kaggle account under which some of the notebooks ran is written
  `OTHER_KAGGLE_ACCOUNT`.
- **L1** — a path of the machine that drove the runs is written `<working folder>` or `<home>`.
- **M1** — an e-mail address inside a record (a line that a ledger copied from a cloud tool's output) is written
  `<e-mail address>`. The rule applies under `records/` only; anywhere else the assembling tool refuses a file
  that holds an e-mail address.

90 files are affected (16 of them registered files). For each, `FILTERED_FILES.tsv` gives both
digests and the number of lines changed, so the registration stays checkable: the digest of the stored file is
the registered one, and check 5 restores the registered bytes for the files that K1 alone changed.

## What is not here

- **Weight files.** Neither NVIDIA's released weights nor the fine-tuned weights derived from them are
  redistributed. `NOT_DEPOSITED.tsv` lists each one with its size and SHA-256, and the final record of every
  training run (under `records/`) carries the digests of the weights it produced, so a reader who repeats a run
  can compare.
- **NVIDIA's code.** No file of NVIDIA's repository is here except its licence and notice files (`licenses/`).
  The patch files that record our changes to its training code (`repo_a*.patches.diff` in the record of every
  training run under `records/`, and the registered `patches_full.diff` under `registered/`) show, as every
  patch does, the lines of NVIDIA's files that surround each change and the lines that a change removes.
  That repository (`github.com/NVIDIA/Ising-Decoding`, commit `2747f529d7056e20ec3d70870a107801fdc7fa3c`) is
  under the Apache License, Version 2.0; `licenses/` holds its `LICENSE` and `NOTICE` files as they stand at
  that commit. The changes themselves are ours.
- **Credentials and account identifiers**, which the assembling tool refuses to copy.
- **Archives of files that are here one by one** (the packed copies of the pair study's small files), named in
  `NOT_DEPOSITED.tsv`.

## From the outputs to the paper

No number of the paper's section was typed by hand. `programs/paper/retraining/make_retraining_tables.py`
reads the files named by `results/paper/retraining/inputs.json`, calls the registered test programs
(`registered/eval_programs/hypotheses.py` and `stats.py`, whose SHA-256 it checks against the registration
before it imports them) and writes every table and every number, together with the digests of its inputs
(`results/paper/retraining/data/numbers.json`). The tables can be written again from the deposited files alone:

```
python -I -B tools/rebuild_study_tables.py . ../rebuild_scratch
```

This lays the four parts of `retraining/` over one scratch folder at the paths the files had when the study ran,
runs the table program and the two programs of the later analyses, and compares every rebuilt table and number
with the deposited one (times of writing and the name of the folder are left out of the comparison). It needs the
packages of `requirements-verify.txt`, about ten minutes on a laptop and no graphics card. Result on this
deposit (2026-12-20): PASS, every rebuilt table and number equals the deposited one.

## Order of events

- 2026-12-05: registration, with the evaluation programs frozen and hashed.
- After that: training runs and evaluations, with every event appended to the ledgers under `records/`. The
  evaluation outputs were kept sealed; the registration (its Section 8.11) allows a test result to be looked at
  only after all training runs have ended.
- Every departure from the registered plan is a dated entry of `registration/DEVIATIONS_LOG.md`, written before
  the step it concerns; the paper's Supplemental Material prints the full log.
- 2026-12-14, 10:13 (UTC): the results were opened, as recorded in `results/orchestrator/UNBLINDED.txt`.
- Measurements that the registration calls descriptive may have ended after that date; the paper says which.

## Reading the ledgers

- A row that says `ACCOUNT2` or `ACCOUNT3` is a Kaggle run under a second or a third account of the working
  group (the log of deviations has the dated entries); the programs and inputs are the same as under the first,
  and their digests are in the row.
- The three WiSE-FT models were written by one job. The evaluation queue (`programs/orchestrator/tools/
  eval_queue.py`) gives each of them its own model name, so that their outputs do not share a file.
