# Session 7, part B: result (2026-11-26)

Plan: `PLAN_SESION_7.md`, sixth text, SHA-256 `a295bb3e…45d1ac` (equal to the pinned hash). Run: private Kaggle
notebook `KAGGLE_ACCOUNT/ideaa-session-7b`, version 1, one Tesla T4, 2026-11-26 15:20 (laptop time), 6.5 minutes,
**exit code 21** (at least one failing set certified at p = 0.006), no defect, no hard check failed, nothing
undecided, no flag other than the standing note on how NVIDIA's code was run. Code hash `544e8549…aed20`, the
one of part A and of the self-checks (run again, without a graphics card, on the dataset version sent:
`kaggle/resultados/2026-11-26_150713_sesion7_pruebas4/`, PASSED). Author's go-ahead: "por favor continua"
(2026-11-26), with the summary of part A given to him and my statement that part B would be sent when
measurement F had ended. Raw results: `kaggle/resultados/2026-11-26_152851_sesion7b/ideaA_results_small/`. My own
recount, joined with the hits of part A: `paper/data/make_session7b_numbers.py` →
`paper/data/session7b_numbers.md` ("Problems found: none").

## 1. What part B did

It evaluated no candidate and made no certificate of R4.3 or R4.4. It ran NVIDIA's unmodified code (commit
`12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`, through its launcher only) at d = T = 21, p = 0.006, on the 66 hits of
part A that satisfy the two proofs: 256 rows per basis (each hit repeated to fill the rows), 512 rows compared.

## 2. Result

| family | failing sets with the two proofs (part A) | reproduced by NVIDIA's code as shipped, p = 0.006 |
|---|---|---|
| P21-E2 (eight faults) | 41 | **41** |
| P21-T (seven or eight faults) | 25 (6 of seven faults, 19 of eight) | **25** (6 and 19) |

Every one of NVIDIA's runs returns the failure on every hit: the code as shipped with and without compilation,
the 16-bit runner with and without compilation, and its double-precision tier; my copy agrees with each
(`confirm_table.txt`). **These sets are therefore certified at p = 0.006** (R4.2, R4.3 and R4.4 hold). At
p = 0.003 they satisfy the two proofs only: NVIDIA's code was not run there, as the plan fixed.

No row was repeated by NVIDIA's driver: nothing was counted after being made, and the reserves of the plan of
session 6 were not touched.

## 3. The plan's sentences, as they apply now

- S7.01: P21-E1 0 of 41 fail; P21-E2 41 of 41 fail, 41 satisfy the two proofs, **41 are certified at p = 0.006**;
  P21-T 25 of 25 fail, 25 satisfy the two proofs, **25 are certified at p = 0.006**. Families apart, never added.
- S7.02: 0 of the 41 controls fail.
- S7.03: the smallest failing set that we know at d = 21 has 7 faults (certified at p = 0.006; six sets of that
  size), fewer than half the code distance (10.5); an upper bound, from sets built on one path per basis by a rule
  derived at d = 17. NOT said: that the smallest failing weight at d = 21 is 7; that fewer faults are corrected.
- S7.05: 3 (d = 9), 4 (d = 11, 13), 6 (d = 17), 7 (d = 21, certified at p = 0.006), beside half the distance; all
  upper bounds from searches and tests of different kinds; no law in d.
- S7.06, S7.07, S7.08: as before.
- **S7.09: our implementation agreed with NVIDIA's code at d = 21 on the 512 hit rows compared (circuit, network
  input, decisions) — 66 distinct hits, each row repeated, at p = 0.006. NOT "was validated at d = 21".**
- S7.04, S7.10: do not apply.

## 4. Rule 3 (Fast model)

493,513 (after part A) + 2,630 (2,560 rows of NVIDIA's module, 5 per row and basis; 66 passes of my copy by the
comparison program; 4 warm-up rows) = **496,143**. Session 7 counted 2,978 in all, every pass before it was made;
guard 496,708; cap 500,000. Left under the cap: 3,857, of which 2,692 and 600 are the two reserves of the plan of
session 6 (untouched). Part B's ledger was copied into `kaggle/dataset_code/session7_prior/` (step B4): **neither
part of session 7 is sent again.**

## 5. For the paper

Fill the marks `%% PENDING (coordinator): part B ...`: abstract and conclusion ("certified at $p=0.006$"),
`sec:predict` (S7.01, S7.03, S7.09), `sec:search`, Table I (a row for the 148 sets, families apart), Fig. 2 (a
point at d = 21, seven faults, marked as an upper bound from sets fixed in advance on one path, certified at
p = 0.006 only; no line), appendix (budget 496,143; how part B ran; nothing counted after being made).
