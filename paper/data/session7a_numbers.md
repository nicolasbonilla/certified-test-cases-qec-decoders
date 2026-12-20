# Session 7, part A: the numbers, counted again from the raw files

Source: `kaggle/resultados/2026-11-26_043712_sesion7a/ideaA_results_small/work/session7a`. Plan SHA-256 `a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac`; candidates file SHA-256 `424a9d40fb9c79a62fb017f2634ba24c6a30ce2dd627dceeb1695b2b3facc6e9`; weights `22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05`; precision: double precision (pipeline.run_network, mode f64); one pass per candidate; no single-precision screen.

## The 148 candidates, by family and basis (recount)

| family | predicted | basis | candidates | faults | hits at some p | at p = 0.006 | at p = 0.003 | at both | PyMatching alone wrong |
|---|---|---|---|---|---|---|---|---|---|
| P21-CTRL | does not fail | X | 21 | 6: 21 | 0 | 0 | 0 | 0 | 0 |
| P21-CTRL | does not fail | Z | 20 | 6: 20 | 0 | 0 | 0 | 0 | 0 |
| P21-E1 | fails | X | 21 | 7: 21 | 0 | 0 | 0 | 0 | 0 |
| P21-E1 | fails | Z | 20 | 7: 20 | 0 | 0 | 0 | 0 | 0 |
| P21-E2 | fails | X | 21 | 8: 21 | 21 | 21 | 21 | 21 | 0 |
| P21-E2 | fails | Z | 20 | 8: 20 | 20 | 20 | 20 | 20 | 0 |
| P21-T | fails | X | 10 | 7: 2, 8: 8 | 10 | 10 | 10 | 10 | 0 |
| P21-T | fails | Z | 15 | 7: 4, 8: 11 | 15 | 15 | 15 | 15 | 0 |

## The two proofs (R4.3 and R4.4), recounted hit by hit

| family | hits | two proofs at p = 0.006 | at p = 0.003 | at both |
|---|---|---|---|---|
| P21-CTRL | 0 | 0 | 0 | 0 |
| P21-E1 | 0 | 0 | 0 | 0 |
| P21-E2 | 41 | 41 | 41 | 41 |
| P21-T | 25 | 25 | 25 | 25 |

R4.3: certified 66, failed 0, not decided 0 of 66; library gmpy2 2.2.1, fallback False; largest radius of a decision logit 7.37e-08; smallest margin over radius 1.222e+06 (d21:Z:182); decisions per input [27321]; seconds per certificate mean 10.5.
R4.4: holds 132, does not hold 0, not decided 0 of 132 pairs; smallest gap between the two classes 3.253 (d21:Z:102, p = 0.006), 5.44e+05 times its bound.
Right class of the raw syndrome over W_min, by number of faults and p: 7 faults, p = 0.003: 0.3279 to 0.3443 (6); 7 faults, p = 0.006: 0.3269 to 0.3462 (6); 8 faults, p = 0.003: 0.3761 to 0.3925 (60); 8 faults, p = 0.006: 0.3752 to 0.3946 (60).
W_min of the four graphs at d = 21: {"d21_X_p0.003": [94.095208, 21, 0], "d21_X_p0.006": [79.521619, 21, 0], "d21_Z_p0.003": [94.621006, 21, 0], "d21_Z_p0.006": [80.047245, 21, 0]}.
Decision margins (double precision) of the hits, by family: P21-E2: smallest 0.2636, median 1.319 (41); P21-T: smallest 0.05111, median 0.638 (25).
(faults, events of the raw syndrome, events of the residual): sets, at p = 0.006: (7, 5, 1): 1, (7, 6, 1): 1, (7, 7, 1): 2, (7, 8, 1): 2, (8, 4, 1): 1, (8, 5, 1): 17, (8, 6, 1): 16, (8, 7, 1): 12, (8, 8, 1): 4, (8, 9, 1): 8, (8, 10, 1): 2.

## The seven-fault sets with the two proofs at both p (6)

- s7:P21-T:X:189, basis X, edges [10, 11, 12, 15, 16, 17, 19] (from d17:X:189), margin 0.9824
- s7:P21-T:X:870, basis X, edges [10, 11, 12, 15, 16, 17, 20] (from d17:X:870), margin 0.638
- s7:P21-T:Z:110, basis Z, edges [0, 2, 3, 6, 8, 9, 10] (from d17:Z:110), margin 1.3157
- s7:P21-T:Z:211, basis Z, edges [10, 11, 12, 14, 16, 17, 20] (from d17:Z:211), margin 1.1016
- s7:P21-T:Z:779, basis Z, edges [10, 11, 13, 14, 16, 18, 19] (from d17:Z:779), margin 0.3089
- s7:P21-T:Z:933, basis Z, edges [10, 11, 13, 14, 16, 17, 19] (from d17:Z:933), margin 0.3089

## Predictions against outcomes

- P21-CTRL (predicted: does not fail): 0 of 41 fail; prediction right for 41 of 41.
- P21-E1 (predicted: fails): 0 of 41 fail; prediction right for 0 of 41.
- P21-E2 (predicted: fails): 41 of 41 fail; prediction right for 41 of 41.
- P21-T (predicted: fails): 25 of 25 fail; prediction right for 25 of 25.

## Rule 3 (Fast model)

Ledger file: `{"by_use": {"candidates_f64": 148, "r43_passes": 132, "rule2_zero_syndrome": 2, "rule4_reevaluation": 66}, "cap": 500000, "created_utc": "2026-11-25T21:39:42Z", "evaluations_started": 348, "meaning": "passes started in this output folder, counted before each pass; never reset; the program starts no pass that would take the ledger above 496708 (PLAN_SESION_7.md section 3)", "meaning_by_use": "every forward pass of my copy of the Fast network (candidates, re-evaluations, R4.3) and every row of NVIDIA's module on the hits (5 per row and basis, p = 0.006), by use; written with the count, before the pass", "prior_evaluations": 493165, "session7_runs_in_prior": 0, "updated_utc": "2026-11-25T22:00:35Z", "weights_sha256": "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05", "writes": 220}`.
By use (as R4.3 saw it at its end): {"candidates_f64": 148, "r43_passes": 132, "rule2_zero_syndrome": 2, "rule4_reevaluation": 66}; counted by session 7: 348; total 493513; never above 496708.

## The session's own totals

- exit_code: 21
- exit_meaning: "AT LEAST ONE HIT WITH THE TWO PROOFS (R4.3 and R4.4 hold at the same p)"
- status: "THE STEPS ENDED"
- code_hash: "544e8549b1b143e878224e482199fe90fc5bfbc518f8283fc9e3daecc54aed20"
- minutes: "22 of 540"
- n_hits: 66
- hits_with_the_two_proofs: 66
- not_decided: []
- counted_after_being_made: {"any": false, "record": null, "rows_counted_after_being_made": 0, "rows_that_could_not_be_counted": 0}
- plan_sha256_of_the_file: "a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac"
- plan_sha256_pinned: "a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac"
- rules_sha256: "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"

## Consistency of this recount

Problems found: none.
