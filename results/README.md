# The stored results of the runs

Every folder of `resultados/` is listed with its size and content in [`../docs/INVENTORY.md`](../docs/INVENTORY.md),
which `tools/make_inventory.py` writes from the folders themselves; the table below says what each one is.

This folder is the record of what ran on Kaggle: the small result files and the logs of every run, as
downloaded, **minus** what `docs/WHAT_IS_NOT_INCLUDED.md` lists. It is what `tools/build_data.py` reads to
write `data/`, and what the paper's scripts read to write `paper/data/`.

The layout is that of the author's working folder, so that the paths quoted in
`paper/data/numbers_for_text.md` and inside the code resolve here, and the paper's scripts run unchanged
with this folder as their first argument. The folder names are the original ones (Spanish: *resultados* =
results, *sesion* = session, *previa* = earlier, *pruebas* and *comprobacion* = self-checks, *medida* =
measurement, *analisis* = analysis, *parejas* = pairs). A "session" is a run of one stage: the paper's stages 1
to 6 are sessions 2 to 7.

## The runs

| folder of `resultados/` | in the paper | what ran |
|---|---|---|
| `2026-11-17_154931/` | validation (session 1) | the audit's copy against NVIDIA's code (rule 1), the empty syndrome (rule 2), all single mechanisms of the Fast model at d = 9 |
| `2026-11-18_144215_sesion2/` | stage 1 | the search at d = 9 (Fast model, sets of 2 to 4); NVIDIA's code on its 490 failing sets |
| `2026-11-19_204218_sesion3/` | stage 2, first push | stopped after two minutes at its self-checks; no certificate was computed |
| `2026-11-19_211645_sesion3/` | stage 2 | the two proofs for the 490 sets; the images at d = 11 and 13; the certified floor |
| `2026-11-20_182753_sesion4/` | stage 3, first run | the search at d = 13 (Accurate model); ended when the interval certificate ran out of memory |
| `2026-11-20_183039_sesion4_previa/` | stage 3 | the description of what travelled from the first run to the second |
| `2026-11-20_225137_sesion4/` | stage 3, second run | the certificates, under a guard that restarts their process; the summary of the stage |
| `2026-11-21_122622_sesion5a/`, `2026-11-21_124207_sesion5a/` | stage 4, part A, two starts | stopped in their first minutes, at the check of the inputs and at the self-checks; no analysis ran |
| `2026-11-21_175034_sesion5a/` | stage 4, part A | the analyses of the sets already found; the first run of levels 1 and 2 of the verification script |
| `2026-11-21_160601_sesion5b/` | stage 4, part B, first push | stopped at one self-check |
| `2026-11-21_162024_comprobacion_parteB/`, `2026-11-21_163600_comprobacion2_parteB/` | — | the self-checks of part B alone, in a notebook without a graphics card, before part B was sent again |
| `2026-11-21_233515_sesion5b/` | stage 4, part B | the search at d = 13, 17 and 21 (Fast model, sets of 2 to 4); the certificates of its failing sets |
| `2026-11-22_195518_sesion6_pruebas/`, `2026-11-25_154101_sesion6_pruebas2/` | — | the self-checks of stage 5 alone, before its run |
| `2026-11-25_174319_sesion6/` | stage 5 | the path search at d = 17; the certificates of its list of failing sets |
| `2026-11-25_193800_analisis_c/`, `2026-11-25_195109_analisis_c_v2/` | reading of the stored outputs | what the pre-decoder did on the candidates that stages 4 and 5 had stored; no network evaluated. The paper's numbers are those of the second folder |
| `2026-11-25_205947_sesion7_pruebas/`, `2026-11-25_215540_sesion7_pruebas2/`, `2026-11-25_223823_sesion7_pruebas3/`, `2026-11-26_150713_sesion7_pruebas4/` | — | the self-checks of stage 6 alone |
| `2026-11-25_210607_medida_f_pruebas/`, `2026-11-25_215540_medida_f_pruebas2/`, `2026-11-25_223823_medida_f_pruebas3/` | — | the self-checks of the exploratory measurement alone |
| `2026-11-26_043712_sesion7a/` | stage 6, part A | the 148 sets fixed in advance at d = 21, in double precision; the two proofs on the failing ones |
| `2026-11-26_045500_analisis_c7/` | reading of the stored outputs | the same reading on what part A of stage 6 stored |
| `2026-11-26_051500_sesion7a_prior/` | stage 6 | the files of part A that travelled to part B |
| `2026-11-26_152851_sesion7b/` | stage 6, part B | NVIDIA's code on the failing sets of d = 21, at p = 0.006 |
| `2026-11-26_145359_medidaF/` | the exploratory measurement | sampled logical errors of the Fast pipeline and of PyMatching alone at d = 9, four values of p |
| `2026-11-27_111158_medidaG_pruebas/` | — | the self-checks of the pre-specified measurement alone |
| `2026-11-27_114241_medidaG_t/` | the pre-specified measurement, technical test | the whole chain, NVIDIA's code included, on 512 shots |
| `2026-11-27_182404_medidaG_a/` | the pre-specified measurement, run A | the confirmation at d = 9 (Fast model, p = 0.0015 and 0.001) |
| `2026-11-27_222329_medidaG_b/` | the pre-specified measurement, run B | the prediction at d = 11 (Fast model, p = 0.0015) |
| `2026-11-28_034748_medidaG_c/` | the pre-specified measurement, run C | the Accurate model at d = 9 (p = 0.0015) |
| `2026-11-28_pairs_d9_timing/` | the study of all pairs | the short timing run; its blocks are not part of the enumeration |
| `2026-11-29_014331_pairs_d9_run2/`, `2026-11-29_101434_pairs_d9_run3/`, `2026-11-29_133615_pairs_d9_run4/` | the study of all pairs | the three full runs, each on two graphics cards: the summary of each run, of each card and of each check across cards |
| `2026-11-29_pairs_d9_run2_small/`, `2026-11-29_pairs_d9_run4_small/` | the study of all pairs | small result files downloaded apart; `2026-11-29_pairs_d9_run4_small/pairs_out/` holds the summary, the ledger and the state of the whole enumeration, from which `data/pairs_d9_study.json` is built |

The folder names carry the local time of the download; the times inside the files are UTC.

`dataset_code/` holds what travelled between runs and is not already in `resultados/`: `session4_prior/` (the
ledger of rule 3 and the checkpoints of the two proofs of the first run of stage 3), `session7_inputs/` (the
file of the 148 sets of stage 6 and the script that wrote it), and the declarations `SESSION*_EARLIER_RUNS.txt`
that a run read to know how many earlier runs of its stage had counted a pass.

Inside each `ideaA_results_small/`:

- `STATUS.txt`, `STATUS.json`: how the run ended, with the digests of the rules and of the plan;
- the run's own summary, count by count (`SESSION<N>_SUMMARY.txt`, `F_SUMMARY.txt`, `G_SUMMARY.txt`);
- `FILES_COPIED.tsv`: every small file, with its SHA-256, as listed on Kaggle;
  `LARGE_FILES_NOT_COPIED.tsv`: what stayed on Kaggle, with its SHA-256;
- `code_files_sha256.txt`: the SHA-256 of every file of the code that ran;
- `session_console.log`, `entry_log.txt`, `setup_console.log`: the logs of the notebook;
- the result files of each step and `logs/`, one log per step.

The folders of self-checks, of the reading of the stored outputs and of the study of all pairs have their own,
smaller layouts; `docs/INVENTORY.md` gives the top level of each.

## The lists of this folder

| file | what |
|---|---|
| `EXCLUDED_FILES.tsv` | every file of the stored results that is **not** here, with its size, its SHA-256 and the rule that excluded it (V1: reference dumps of NVIDIA's code; V2: header of the weight files; V3: archives; G1, G2: what NVIDIA's program wrote in the pre-specified measurement, and the console log of its reference dump there; S1: size; Z0: empty) |
| `FILTERED_FILES.tsv` | every file of the deposit, here or in another folder, in which lines were changed, with the SHA-256 of the stored file, the SHA-256 of the deposited file and the rule (R1: in console logs, the statistics of the weight files replaced by a marker; P1: in one report, the paths of the author's machine replaced by placeholders; K1: the name of the author's Kaggle account written `KAGGLE_ACCOUNT`). A file changed by K1 alone is the stored file again, byte for byte, once the name is written back |
| `DEDUPLICATED.tsv` | four files of the first run of stage 3 that are byte for byte the files of the second run, kept once |
| `LARGE_FILES.tsv`, `LARGE_FILES.zip` | six result files of 18 to 41 MB that the Git repository holds compressed in the archive, not as plain files; `python -I -B tools/large_results.py unpack` writes them in place |
| `SESSION_INPUTS.tsv` | the result files that later runs carried as inputs, and where the same bytes are here (for a file listed in `FILTERED_FILES.tsv`: the same bytes as its stored file) |

`verify/verify.py --level 0` checks every file here against `FILES_COPIED.tsv` of its run and these lists.

## Reading the results

The words of the result files are the working words of the audit: *hit* = failing set, *demonstrated* =
certified, *symptom* = syndrome, `s` and `sp` = the raw and the residual syndrome, `pre_L` = the logical
frame of the pre-decoder, R4.2 / R4.3 / R4.4 = the three certificates (NVIDIA's code as shipped, the
interval enclosure, the exact class weights), *my copy* = the audit's implementation, *the vendor* = NVIDIA.
`docs/DATA_FORMAT.md` describes the cleaned files of `data/`, which are easier to read than these.

The plans say that PyMatching alone corrects every set of fewer than d/2 faults "in the graph-like sense",
and that at finite p this is checked for each candidate, not assumed. It is **not** true at the audited
error rates: the searches contain four-fault sets at d = 9 and six-fault sets at d = 13 on which PyMatching
alone fails. The paper's Supplemental Material, "What the matcher alone does on small fault sets" states what the results
show; `docs/session_reports/README.md` says which sentences of the reports were corrected.
