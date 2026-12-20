# Measurement F: the numbers, counted again from the stored blocks

Source: `kaggle/resultados/2026-11-26_145359_medidaF/ideaA_results_small`. Exit code 14 (at least one value of p was cut). Plan SHA-256 `{"file": "PLAN_MEDIDA_F.md", "sha256_found": "1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03", "sha256_pinned": "1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03"}`; code hash `{"code": {"files_sha256": {"_util.py": "ef4b951b24ea23730c0650612410b35677b0049efc1c4b8de9737598d9977ae7", "circuit.py": "323500578fd9c5cbc632aec328e2c898239b8f2a4431b38714e85ec8fb4581cc", "encode.py": "1431a21a663d809f48299caffade43b31f02124f687081dd2439766f5`; flags: []; numbers as planned: True.

| p | shots made (planned) | pipeline errors | matcher errors | n10 | n01 | n11 | sign test (two bases) | ratio | conditional 95 % interval | decision at 0.0125 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.003 | 1900000 (2000000) | 2347 | 2368 | 1654 | 1675 | 693 | 0.7289 | 0.9911 | 0.9443 to 1.04 | not significant |
| 0.002 | 3600000 (6000000) | 729 | 658 | 572 | 501 | 157 | 0.03255 | 1.108 | 1.008 to 1.217 | not significant |
| 0.0015 | 6600000 (12000000) | 387 | 276 | 322 | 211 | 65 | 1.744e-06 | 1.402 | 1.218 to 1.613 | more |
| 0.001 | 15600000 (40000000) | 181 | 88 | 161 | 68 | 20 | 7.086e-10 | 2.057 | 1.622 to 2.604 | more |

## Rates with their exact 95 % intervals (two bases together)

| p | pipeline rate | interval | matcher rate | interval | status | minutes (limit) |
|---|---|---|---|---|---|---|
| 0.003 | 0.001235 | 0.001186 to 0.001286 | 0.001246 | 0.001197 to 0.001298 | cut by its time limit | 31.8 (30) |
| 0.002 | 0.0002025 | 0.0001881 to 0.0002177 | 0.0001828 | 0.0001691 to 0.0001973 | cut by its time limit | 60.3 (60) |
| 0.0015 | 5.864e-05 | 5.294e-05 to 6.478e-05 | 4.182e-05 | 3.703e-05 to 4.705e-05 | cut by its time limit | 110.4 (110) |
| 0.001 | 1.16e-05 | 9.974e-06 to 1.342e-05 | 5.641e-06 | 4.524e-06 to 6.95e-06 | cut by its time limit | 260.7 (260) |

## Per basis (descriptive only: the two bases together decide a sentence)

| p | basis | shots | n10 | n01 | n11 | sign test |
|---|---|---|---|---|---|---|
| 0.003 | X | 1000000 | 826 | 894 | 351 | 0.1062 |
| 0.003 | Z | 900000 | 828 | 781 | 342 | 0.2515 |
| 0.002 | X | 1800000 | 275 | 255 | 70 | 0.4092 |
| 0.002 | Z | 1800000 | 297 | 246 | 87 | 0.0318 |
| 0.0015 | X | 3300000 | 148 | 111 | 37 | 0.0251 |
| 0.0015 | Z | 3300000 | 174 | 100 | 28 | 9.186e-06 |
| 0.001 | X | 7800000 | 69 | 30 | 10 | 0.0001109 |
| 0.001 | Z | 7800000 | 92 | 38 | 10 | 2.431e-06 |

## The screen against double precision

- p = 0.003: concordant shots with a screen decision inside the margin 55707; shots re-evaluated in all 8799; largest difference of a logit 4.96e-05 (near the threshold 1.5e-05); decisions differing inside the margin 0, outside 0; shots with a differing decision 0; outcomes changed 0.
- p = 0.002: concordant shots with a screen decision inside the margin 46080; shots re-evaluated in all 5604; largest difference of a logit 5.24e-05 (near the threshold 1.49e-05); decisions differing inside the margin 0, outside 0; shots with a differing decision 0; outcomes changed 0.
- p = 0.0015: concordant shots with a screen decision inside the margin 46786; shots re-evaluated in all 5282; largest difference of a logit 4.82e-05 (near the threshold 1.44e-05); decisions differing inside the margin 0, outside 0; shots with a differing decision 0; outcomes changed 0.
- p = 0.001: concordant shots with a screen decision inside the margin 49508; shots re-evaluated in all 5181; largest difference of a logit 5.15e-05 (near the threshold 1.52e-05); decisions differing inside the margin 2, outside 0; shots with a differing decision 2; outcomes changed 0.

## The ledger of the measurement (not the ledger of rule 3)

Screened shots 27700000 of the cap 60000000; double-precision passes 25668 of the cap 400000 (of the measurement 24866; port check and stop rule 2: {"port_check_f64": 800, "port_check_screen": 800, "rule2_f64": 2, "rule2_screen": 2}).
Blocks: 277, all with their own seed and their own SHA-256 of shots.

F.05 as the run gives it: {"applies": false, "between": null, "id": "F.05", "not_significant_above": [], "pattern": [{"better_or_equal_by_counts": true, "better_or_equal_by_sentences": true, "better_or_equal_strict": true, "decision": "not significant", "n01": 1675, "n10": 1654, "p": 0.003, "shots": 1900000, "three_pairs": [[1654, 1675], [1654, 1675], [1654, 1675]], "worse_by_counts": false, "worse_strict": false}, {"better_or_equal_by_counts": false, "better_or_equal_by_sentences": true, "better_or_equal_strict": false, "decision": "not significant", "n01": 501, "n10": 572, "p": 0.002, "shots": 3600000, "three_pairs": [[572, 501], [572, 501], [572, 501]], "worse_by_counts": true, "worse_strict": false}, {"better_or_

Port check: {"decisions_differing_inside_the_margin": 0, "decisions_differing_outside_the_margin": 0, "file": "f_port_check.json", "inputs": 800, "inputs_violating_a_limit": 0, "largest_difference_near_the_threshold": 7.6025232811360866e-06, "largest_difference_over_all_decisions": 4.593804406027857e-05, "non_finite_screen_logits": 0, "passed": true, "seconds_per_double_precision_pass": 0.035582228302955626}.

## Consistency of this recount

Problems found: none.
