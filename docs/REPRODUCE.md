# REPRODUCE — what can be checked, at what cost, and what cannot

This is the referee's map, and it is meant to be **literally true**. Where a clean clone reaches a claim of
the paper, the row says how; where it cannot, the row says that instead, and why.

The audit ran in private Kaggle notebooks, on Tesla T4 graphics cards: the validation against NVIDIA's code,
six stages, two sampled measurements and a separate study of all pairs of faults at distance 9
(`README.md`, "Stages and run folders"). Running it again needs NVIDIA's weight files, NVIDIA's code and a
graphics card, and this deposit does not ask for that. It offers three levels of verification of increasing
cost, the last of which recomputes both proofs for the certified sets.

| level | what it establishes | needs | cost |
|---|---|---|---|
| **0** | the deposit is intact and consistent, and the paper's tables, figures and numbers follow from the deposited results | Python 3.11+, nothing else | seconds |
| **1** | for every certified set: the syndrome follows from the members, and the **exact-weight certificate** holds, recomputed from scratch | numpy, Stim, PyMatching | minutes |
| **2** | for the certified sets selected: the network's decisions in double precision and the **interval certificate**, recomputed from the weight files | level 1's packages, gmpy2, mpmath, **the weight files** | 44 minutes for the 506 sets of stages 4 to 6 (measured on a Kaggle processor) |
| beyond | the searches, the study of all pairs, the sampled measurements, and the third certificate: NVIDIA's unmodified code in 16-bit arithmetic on a graphics card | NVIDIA's code, a T4, the programs of the runs | not offered by this deposit: see the end |

**What the script has been run on** (the paper's Supplemental Material, "The verification script: what it has
been run on", states the same; the reports are in `verify/reference_reports/` or, for the first run of levels
1 and 2, in the stored results of the run that made them):

| level | on what | result |
|---|---|---|
| 0 | the full tree, large result files unpacked | PASS (2026-12-20): 585 checks, 0 failed, 0 skipped |
| 0 | a copy as a Git clone holds it (large result files in the archive only) | PASS (2026-12-20): 576 checks, 0 failed, 8 skipped |
| 1 | the 1,086 sets certified by stages 1 to 3, on the folder as it stood after stage 3 (part A of stage 4, 2026-11-21) | no set differed |
| 1 | the 506 sets certified by stages 4 to 6, on a copy of the folder, without and with `--fault-injection` (2026-11-28) | PASS both times: 506 sets compared, 0 failed |
| 2 | the 502 sets of the Fast model certified by stages 1 to 3 and 50 of the Accurate model drawn with a fixed seed (part A of stage 4, 2026-11-21) | no set differed |
| 2 | the 506 sets certified by stages 4 to 6 (2026-11-28, under `rules/PLAN_VERIFICACION_NIVEL2.md`) | PASS: 506 sets compared, 0 failed |

Every certified set of the Fast model has thus been through the three levels. For the Accurate model, whose
budget of candidates is spent, level 2 has covered the 50 sets drawn with a fixed seed; a reader with the
weight file can run it on all 584.

## Level 0

```
python -I -B verify/verify.py --level 0 --report level0.json
```

`-I` isolates Python from the environment and `-B` writes no bytecode: the check then touches nothing but
the report. Exit code 0 = PASS, 1 = at least one check failed.

What it checks, group by group:

1. **manifest** — every file has the SHA-256 listed in `MANIFEST.sha256` (and `data/MANIFEST.sha256`); no
   file is outside the lists; `results/LARGE_FILES.zip` holds the six large result files of
   `results/LARGE_FILES.tsv`, each with its listed SHA-256, and nothing else.
2. **exclusions** — no weight file, no archive or array other than `results/LARGE_FILES.zip` and the arrays of
   `retraining/` (each checked by its name), no folder of reference dumps of NVIDIA's code, no credential,
   no absolute path of a personal machine, no e-mail address other than the author's public one, no table of
   statistics of the weight files, no name of a Kaggle account (`docs/WHAT_IS_NOT_INCLUDED.md`).
3. **rules and code** — the files of `rules/` have the digests of `rules/SHA256SUMS` and the digests that
   each run recorded on Kaggle; the digest of its plan that each program pins (stages 3 to 6, both
   measurements, the study of all pairs with its two amendments in use) is that of the deposited plan; the
   accepted text of rule 1 is the pinned one; `src/` and `vm/` are the files that ran in the last run.
4. **stored results** — every file that a run listed on Kaggle (`FILES_COPIED.tsv`) is here with its
   SHA-256, or is in one of the documented lists (excluded, filtered, deduplicated, large); the counts by
   rule printed in `docs/WHAT_IS_NOT_INCLUDED.md` are those of the lists; the ledgers of rule 3 chain from
   run to run and stay within the cap.
5. **data from results** — `tools/build_data.py` writes `data/` again from `results/`, byte for byte.
6. **data consistency** — within each data file: the members' detectors add up to the syndrome where they
   are stored; "certified" holds exactly when the three certificates do; the inequalities of the exact-weight
   certificate hold with their margins; the classes are those of the definition; the counts of the study of
   all pairs add up; in the two files of sampled rates, each row is recomputed from its four counts (the
   rates, the ratio, the exact two-sided sign test and its decision), and each exact 95 % interval is verified
   at its stored bounds (each tail probability is 0.025).
7. **paper** — the tables row by row, the plotted coordinates of the figures, and the numbers of the text of
   every stage, of both sampled measurements and of the study of all pairs: each sentence that carries a
   number is rebuilt with numbers recomputed from the deposited results and searched in the sources of the
   paper (`paper/main.tex` and the figure and table files it reads). `docs/FIGURE_PROVENANCE.md` says, figure
   by figure and table by table, where the numbers come from and which check covers them, and names the few
   numbers that no check recomputes.
8. **paper scripts** — four of the paper's own scripts are run again and their outputs compared byte for
   byte: `paper/data/make_numbers.py` (the number files of stages 1 to 3), `paper/data/make_tab_three.py`
   (the table of the three-fault sets), `paper/figs/make_fig_case_data.py` and
   `paper/figs/make_fig_case3d_pairs.py` (the data of the figure of one three-fault set).

The scripts `paper/data/make_session*_numbers.py` and `paper/data/make_measure_*_numbers.py` wrote the number
files of stages 4 to 6 and of the two measurements (`paper/data/*_numbers.md`) from the author's working
folder. They are deposited as the origin of those files, and level 0 does not run them again: it compares the
numbers of those stages in the paper with the stored results directly (group 7).

`--account-name NAME`, for a reader who has the name of the Kaggle account that the deposit writes
`KAGGLE_ACCOUNT`, also compares the files changed by that rule alone with their stored SHA-256, byte for byte.

### Before and after unpacking the large result files

Six stored result files (179 MB of JSON, listed in `results/LARGE_FILES.tsv`) are kept in the repository as
one compressed archive, `results/LARGE_FILES.zip` (5 MB), and not as plain files. **On a fresh clone level 0
passes** and says what it skipped: the rebuild of three data files (`certified_accurate_d13.json`,
`uncertified_accurate_d13.csv`, `sessions.json`), which are then checked by their manifest and their internal
consistency only, and the re-run of `paper/data/make_numbers.py`. To run every check, unpack the files first;
it takes seconds and needs no network:

```
python -I -B tools/large_results.py unpack
python -I -B tools/large_results.py status
```

Each file is checked against its listed SHA-256 before it is written. The unpacked files are ignored by
Git.

## Level 1

```
pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0
python -B verify/verify.py --level 1 --report level1.json
```

For each of the 1,592 certified sets (stages 1 to 3: 490 + 11 + 1 of the Fast model and 584 of the Accurate
model; stages 4 to 6: 184 + 256 + 66 of the Fast model) it

1. builds the circuit at p = 0.006 with `src/circuit.py` and reads the mechanisms of its undecomposed
   detector error model; compares the numbers of detectors and mechanisms with the paper's (Supplemental Material,
   "Circuits and noise");
2. adds the members' detectors and logical flips modulo 2 and compares with the deposited `syndrome` and
   `logical_flip`;
3. at each p where the set is certified, builds the matcher as NVIDIA's runner does and computes the
   exact minimum weight of each logical class, for the raw and for the residual syndrome, with
   `src/exact_matching.py` (`r44_verdict`); compares the verdict and the classes exactly and the four
   weights to 1e-9 relative; and asks PyMatching itself for its prediction on both syndromes.

`--fault-injection` also inserts the faults of every set in the noiseless circuit and compares the simulated
detection events with the syndrome (slower). `--only-model fast` or `accurate` restricts the level to one
model, `--only-stages` to the 506 sets of stages 4 to 6.

Level 1 also recomputes the one number of the paper's text that needs the circuit and nothing else: the mean
number of faults per shot at d = 9, the sum of the probabilities of the mechanisms (Supplemental Material, "A proved floor
on the logical error probability").

What level 1 does **not** establish: that the residual syndrome is what the network produces (that is
level 2); that NVIDIA's code agrees (that is the first certificate, an observation made on Kaggle).

With another version of Stim the order of the mechanisms may differ, and with another version of PyMatching
the bound delta is not the derived one: the script prints the versions and says which differ.

## Level 2

Download the two files yourself from NVIDIA's repositories on Hugging Face,
`nvidia/Ising-Decoder-SurfaceCode-1-Fast` and `nvidia/Ising-Decoder-SurfaceCode-1-Accurate`, after
accepting NVIDIA's licence there. The names, sizes and SHA-256 are in `NOTICE`.

```
pip install -r requirements-verify.txt
python -B verify/verify.py --level 2 --weights-fast <file> --weights-accurate <file> --report level2.json
python -B verify/verify.py --level 2 --only-stages --weights-fast <file> --report level2_stages.json
```

The script computes the SHA-256 of each file first and stops with exit code 2 if a file is missing or is not
the audited one. Then, for each selected set, it

1. sets the deposited `syndrome` as the detection events, runs the network in double precision with
   `src/model.py` (through `src/pipeline.py`), and compares the residual syndrome, the logical frame and the
   number of accepted proposals with the deposited ones exactly (their text too, where the stored results
   keep it), and the smallest absolute logit to 1e-9 relative;
2. computes the interval enclosure of every decision with `src/certify_interval.py`, tanh being bracketed by
   MPFR through gmpy2 with directed rounding, and requires that the certificate holds, that every decision is
   certified on the side of the double-precision decision, and that the double-precision logits lie inside
   their intervals.

Two forward passes of the audit's copy per set: one in double precision and one in interval arithmetic.

Selection: with no option, the 1,086 sets certified by stages 1 to 3 (`--only-model fast` takes the 502 of
the Fast model, `--only-model accurate` the 584 of the Accurate model); `--only-stages` takes the 506 sets of
stages 4 to 6 and needs the Fast weight file only. For the Accurate model, `--sample-accurate N --seed S` takes
the sets at the positions `numpy.random.default_rng(S).choice(M, N, replace=False)` of
`data/certified_accurate_d13.json` (M = 584 sets, the first at position 0), in increasing position; the
report lists the positions drawn and the labels. `--passes-left N` refuses to run if the selection needs more
than N forward passes. The sets run in chunks of 25 (`--chunk`) in fresh processes, because the interval
certificate keeps about 0.1 GB of memory per set of the Accurate model.

Times on a Kaggle processor: about 1.5 s per set of the Fast model at d = 9 and 6 s per set of the Accurate
model (estimates from the runs); 44 minutes for the 506 sets of stages 4 to 6 (measured).

What level 2 does **not** establish: anything about 16-bit arithmetic or NVIDIA's code. It concerns the
real-valued function that the weight file defines.

## What each claim of the paper rests on, and where to check it

| claim | rests on | check |
|---|---|---|
| the sets, their syndromes and logical flips | members and the circuit | level 1 |
| PyMatching alone is right on each certified set, whatever the tie-breaking | exact class weights of the raw syndrome | level 1 |
| the matcher is wrong on the residual, whatever the tie-breaking | exact class weights of the residual | level 1 (given the residual), level 2 (the residual itself) |
| the decisions of the network do not depend on rounding | interval enclosure | level 2 |
| NVIDIA's unmodified code returns the same failure in 16-bit arithmetic on a T4 | the runs of NVIDIA's code in stages 1 to 6 | **not reproducible here**: recorded in `results/.../confirm_hits.csv` and `confirm_summary.json`, copied into `per_p[p].vendor_runs` of the data files; level 0 checks the copy |
| the audit's copy reproduces NVIDIA's code (rule 1) | the validation | **not reproducible here**: `results/resultados/2026-11-17_154931/.../compare_*/` |
| counts of candidates, failing sets, the budget | the searches and their ledgers | **not reproducible here** (the searches are not re-run); level 0 checks that the tables and the text follow from the stored summaries |
| no single fault and no pair of faults is a failing set of the Fast pipeline at d = 9 | the scan of all single mechanisms; the study of all pairs | **not reproducible here**: level 0 checks the counts of `data/pairs_d9_study.json` against the stored summary and ledger of the study |
| the predictions written in advance for d = 21 and their outcomes | the file of the 148 sets, fixed before stage 6 ran, and the results of stage 6 | level 0 (the outcomes by family, from the stored results); levels 1 and 2 for the certified sets among them |
| how a failure arises on a logical path | the reading of the outputs stored by stages 4 and 5 | level 0 (the counts, from the stored files of that reading); no network is evaluated by it |
| the certified floor on the logical error probability (Supplemental Material, "A proved floor on the logical error probability") | stage 2 | level 0 (stored values); the proofs at the 61 grid values are not recomputed by any level |
| the sampled rates of PyMatching alone at d = 9 | stage 2 | level 0 (stored values); not re-sampled |
| the sampled logical errors of the two measurements, their ratios and tests | the counts stored by the runs of each measurement | level 0 recomputes the rates, the ratios and the exact sign tests from the counts that the runs stored, verifies the exact 95 % intervals at their stored bounds, and compares the printed numbers with them (`data/rates_measure_f.csv`, `data/rates_measure_g.csv`); the decisions that the plans attach to the tests are compared as stored; the shots are not re-sampled, and NVIDIA's outcomes on them are recorded, not repeated |
| the values taken from NVIDIA's tables | NVIDIA's paper | not recomputed: `paper/data/external_reference_values.csv` holds them with their source |
| the rules and plans were written before the runs | the author's records | digests fix content, not dates: `docs/RULES_AND_PLANS.md` |

## The environment of the runs

Python 3.13.16, PyTorch 2.11.0 with CUDA 13.0, NumPy 2.1.3, Stim 1.16.0, PyMatching 2.4.0, gmpy2 2.2.1 with
MPFR 4.2.1, mpmath 1.3.0, on NVIDIA Tesla T4 graphics cards and the Intel Xeon processors of Kaggle
notebooks. The analyses that used no graphics card ran with Python 3.13.18. The full list of packages of a run
is in the file `pip_freeze.txt` of its logs, in the runs that wrote one.

For the sampled measurements the digest of the shots of every block is stored, because Stim gives the same
shots for a seed only on the same kind of machine.

## Beyond level 2: running a run again (not tried from this deposit)

The deposit holds what a run ran (`src/`, `src_pairs_d9/`, `vm/`, `notebooks/`, `rules/`) and what it read
from earlier runs (`results/SESSION_INPUTS.tsv` says where each input file is). It does **not** hold a tested
way to launch a run from a clone. What a run needed:

- a Kaggle notebook with Internet on, and a GPU T4 where the run uses one, whose entry file is the file of
  `notebooks/` for that run;
- a private dataset with the weight files under their published names;
- a private dataset with the code laid out as the scripts expect: `REGLAS_DE_PARADA.md` and the plans next
  to `src/` and `vm/`, and the input folders of the run with the files listed in
  `results/SESSION_INPUTS.tsv`;
- for the runs of NVIDIA's code only, a clone of NVIDIA's repository at the pinned commit, which
  `vm/setup.sh` makes inside the run.

The rules file must carry the acceptance line, or the programs refuse to start; the deposited one does. The
programs also pin the digest of their plan. The ledger of rule 3 is exhausted for the Accurate model and
nearly so for the Fast model (497,155 of 500,000), so no search can be extended under the rules: a new run
would be a new audit with its own rules, not a continuation of this one. The step-by-step instructions that
the author used on the author's own machine are not in the deposit (`docs/WHAT_IS_NOT_INCLUDED.md`).

## The examples

`examples/` holds three small programs for a first contact with the data (`examples/README.md`). They belong to
no level. `one_test_case.py` recomputes the syndrome and both runs of PyMatching of one certified set and reads
the rest from the record. `test_your_decoder.py` hands the syndrome of every certified set to a decoder and
counts: with the decoder `pymatching` it must be right on every set, and with `recorded-pipeline`, which replays
the pre-decoder's recorded output through the matcher, wrong on every set. Level 1 establishes the same, and
with the exact-weight certificate. They need the packages of level 1 and no weight file.

## Continuous integration

`.github/workflows/verify.yml` unpacks the large result files and runs level 0, its tests and level 1 on GitHub
at every push (Linux; Python 3.11 for level 0, Python 3.13 for level 1). No result of this deposit is taken from
those runs; the badge on the front page shows the state of the latest one. On the first upload of the deposit,
level 0 (585 checks, 0 failures) and level 1 (1,592 sets compared, none differed) passed there, and two tests of
level 0 failed because that run wrote its report into the top folder, where the check "no file outside the list"
counts it. The workflow now writes its reports to `verify/reports/`, which that check leaves out.
