# Session 5, part B: the numbers the paper quotes

Source: `kaggle/resultados/2026-11-21_233515_sesion5b/ideaA_results_small/work/session5b` (session exit code 21, status THE STEPS ENDED, 168 of 540 minutes; plan SHA-256 `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5`, equal to the pin: True).
Graphics card: Tesla T4 (CUDA compute capability 7.5). Code hash of src and vm: `dafd3f02bc187a39652b10abf42a728cbb2999c361bd3d4a80c74806ba151b03`. Earlier runs declared: 0.
Defects: `{"rule4": [], "screen_disagrees": {"13": null, "17": null, "21": null}, "searches": {"13": null, "17": null, "21": null}}`. Incomplete: none. Hits in all 184; on the list 184; certified failing sets 184; smallest number of faults of a certified set 4.

## The searches (candidates and hits per distance, family, basis and number of faults)

| d' | family | basis | budget | evaluated | 2 faults | 3 faults | 4 faults | hits (2 / 3 / 4 faults) | end |
|---|---|---|---|---|---|---|---|---|---|
| 13 | T' | X | 283 | 283 | 0 | 5 | 278 | 0 / 0 / 1 | budget used |
| 13 | T' | Z | 207 | 207 | 0 | 3 | 204 | 0 / 0 / 0 | budget used |
| 13 | A' | X | 6000 | 6000 | 390 | 1430 | 4180 | 0 / 0 / 5 | budget used |
| 13 | A' | Z | 6000 | 6000 | 295 | 1420 | 4285 | 0 / 0 / 0 | budget used |
| 13 | D' | X | 30000 | 30000 | 0 | 535 | 29465 | 0 / 0 / 65 | budget used |
| 13 | D' | Z | 30000 | 30000 | 0 | 441 | 29559 | 0 / 0 / 110 | budget used |
| 13 | B' | X | 8755 | 8755 | 249 | 2586 | 5920 | 0 / 0 / 3 | budget used |
| 13 | B' | Z | 8755 | 8755 | 373 | 2687 | 5695 | 0 / 0 / 0 | budget used |
| 17 | T' | X | 283 | 283 | 0 | 5 | 278 | 0 / 0 / 0 | budget used |
| 17 | T' | Z | 207 | 207 | 0 | 3 | 204 | 0 / 0 / 0 | budget used |
| 17 | A' | X | 7000 | 7000 | 272 | 1360 | 5368 | 0 / 0 / 0 | budget used |
| 17 | A' | Z | 7000 | 7000 | 266 | 1356 | 5378 | 0 / 0 / 0 | budget used |
| 17 | D' | X | 33000 | 33000 | 0 | 585 | 32415 | 0 / 0 / 0 | budget used |
| 17 | D' | Z | 33000 | 33000 | 0 | 483 | 32517 | 0 / 0 / 0 | budget used |
| 17 | B' | X | 9755 | 9755 | 203 | 2679 | 6873 | 0 / 0 / 0 | budget used |
| 17 | B' | Z | 9755 | 9755 | 275 | 2734 | 6746 | 0 / 0 / 0 | budget used |
| 21 | T' | X | 283 | 283 | 0 | 5 | 278 | 0 / 0 / 0 | budget used |
| 21 | T' | Z | 207 | 207 | 0 | 3 | 204 | 0 / 0 / 0 | budget used |
| 21 | A' | X | 8000 | 8000 | 210 | 1330 | 6460 | 0 / 0 / 0 | budget used |
| 21 | A' | Z | 8000 | 8000 | 210 | 1330 | 6460 | 0 / 0 / 0 | budget used |
| 21 | D' | X | 33000 | 33000 | 0 | 585 | 32415 | 0 / 0 / 0 | budget used |
| 21 | D' | Z | 33000 | 33000 | 0 | 480 | 32520 | 0 / 0 / 0 | budget used |
| 21 | B' | X | 8755 | 8755 | 198 | 2523 | 6034 | 0 / 0 / 0 | budget used |
| 21 | B' | Z | 8755 | 8755 | 191 | 2375 | 6189 | 0 / 0 / 0 | budget used |

| d' | candidates | T' | A' | D' | B' | with 2 faults | 3 faults | 4 faults | hits | certified | certified at both p | mechanisms X / Z | search ended | cut |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 13 | 90000 | 490 | 12000 | 60000 | 17510 | 1307 | 9107 | 79586 | 184 | 184 | 172 | 40073 / 40072 | True | None |
| 17 | 100000 | 490 | 14000 | 66000 | 19510 | 1016 | 9205 | 89779 | 0 | 0 | 0 | 94839 / 94838 | True | None |
| 21 | 100000 | 490 | 16000 | 66000 | 17510 | 809 | 8631 | 90560 | 0 | 0 | 0 | 185029 / 185028 | True | None |

d' = 13: PyMatching alone fails on {"X": 0, "Z": 0} candidates, both fail on {"X": 0, "Z": 0}; hits beyond the list {"X": 0, "Z": 0}; candidates counted in the ledger 90000; numbers as planned True; W_min of the matching graph at p = 0.006 (X / Z) 48.5534 / 49.0790 with paths of 13 / 13 edges; paths kept 12 / 134.
d' = 17: PyMatching alone fails on {"X": 0, "Z": 0} candidates, both fail on {"X": 0, "Z": 0}; hits beyond the list {"X": 0, "Z": 0}; candidates counted in the ledger 100000; numbers as planned True; W_min of the matching graph at p = 0.006 (X / Z) 64.0375 / 64.5631 with paths of 17 / 17 edges; paths kept 24 / 200.
d' = 21: PyMatching alone fails on {"X": 0, "Z": 0} candidates, both fail on {"X": 0, "Z": 0}; hits beyond the list {"X": 0, "Z": 0}; candidates counted in the ledger 100000; numbers as planned True; W_min of the matching graph at p = 0.006 (X / Z) 79.5216 / 80.0472 with paths of 21 / 21 edges; paths kept 40 / 200.

## The float32 screen against the double-precision copy

| d' | port check passed | Delta_near largest (X / Z) | Delta_all largest (X / Z) | re-evaluated in the search | screen hits | inside the margin | the 1 % sample | Delta_near largest | Delta_all largest | screened, not re-evaluated |
|---|---|---|---|---|---|---|---|---|---|---|
| 13 | True | 2.35e-05 / 1.6e-05 | 5.15e-05 / 5.05e-05 | 4470 | 184 | 3445 | 885 | 3.09e-05 | 6.59e-05 | 0 |
| 17 | True | 1.39e-05 / 1.47e-05 | 9.35e-05 / 9.88e-05 | 4660 | 0 | 3691 | 1003 | 1.85e-05 | 0.000106 | 0 |
| 21 | True | 2.04e-05 / 2.05e-05 | 9.73e-05 / 6.44e-05 | 4533 | 0 | 3550 | 1022 | 3.11e-05 | 6.48e-05 | 0 |

Totals of the screen reports: `{"13": {"decisions_inside_the_margin_that_differ (information)": 0, "evaluated": 90000, "pipeline_outcome_differs_screen_vs_double (re-evaluated)": 0, "reevaluated": 4470, "sample_1_percent": 885, "screen_decision_inside_the_margin": 3445, "screen_hit": 184, "screen_hits_not_hits_in_double_precision": 0}, "17": {"decisions_inside_the_margin_that_differ (information)": 0, "evaluated": 100000, "pipeline_outcome_differs_screen_vs_double (re-evaluated)": 0, "reevaluated": 4660, "sample_1_percent": 1003, "screen_decision_inside_the_margin": 3691, "screen_hit": 0, "screen_hits_not_hits_in_double_precision": 0}, "21": {"decisions_inside_the_margin_that_differ (information)": 0, "evaluated": 100000, "pipeline_outcome_differs_screen_vs_double (re-evaluated)": 0, "reevaluated": 4533, "sample_1_percent": 1022, "screen_decision_inside_the_margin": 3550, "screen_hit": 0, "screen_hits_not_hits_in_double_precision": 0}}`.
Zero syndrome (stop rule 2), decisions switched on by my copy / by the port, per distance and basis: {"13": {"X": [0, 0], "Z": [0, 0]}, "17": {"X": [0, 0], "Z": [0, 0]}, "21": {"X": [0, 0], "Z": [0, 0]}}.
Checks after each search (fault injection of D' placements; two paths to the detection events): {"13": {"X": {"family_d_injection": [563, true], "two_paths": [273, true]}, "Z": {"family_d_injection": [609, true], "two_paths": [310, true]}}, "17": {"X": {"family_d_injection": [500, true], "two_paths": [200, true]}, "Z": {"family_d_injection": [500, true], "two_paths": [200, true]}}, "21": {"X": {"family_d_injection": [500, true], "two_paths": [200, true]}, "Z": {"family_d_injection": [500, true], "two_paths": [200, true]}}}.

## The 184 hits at d' = 13, tallied from their own records

| family | basis | hits | certified at some p | at p = 0.006 | at p = 0.003 | at both | number of faults |
|---|---|---|---|---|---|---|---|
| T' | X | 1 | 1 | 1 | 1 | 1 | 4: 1 |
| A' | X | 5 | 5 | 5 | 5 | 5 | 4: 5 |
| D' | X | 65 | 65 | 65 | 61 | 61 | 4: 65 |
| D' | Z | 110 | 110 | 110 | 102 | 102 | 4: 110 |
| B' | X | 3 | 3 | 3 | 3 | 3 | 4: 3 |
| all | X, Z | 184 | 184 | 184 | 172 | 172 | 4: 184 |

Certified by family (tally): {"A'": 5, "B'": 3, "D'": 175, "T'": 1}; the summary says `{"A', 4 faults": 5, "B', 4 faults": 3, "D', 4 faults": 175, "T', 4 faults": 1}`.
Distinct sets (basis, members): 184 of 184 records; sets appearing more than once: 0.
Steps per p (tally of the records): p=0.003 R4.2 False: 12; p=0.003 R4.2 True: 172; p=0.003 R4.3 True: 184; p=0.003 R4.4 False: 12; p=0.003 R4.4 True: 172; p=0.003 hit False: 12; p=0.003 hit True: 172; p=0.003 verdict certified: 172; p=0.003 verdict not certified: 12; p=0.006 R4.2 True: 184; p=0.006 R4.3 True: 184; p=0.006 R4.4 True: 184; p=0.006 hit True: 184; p=0.006 verdict certified: 184.
Files of the certificates: R4.3 certified 184, failed 0, not decided 0 (of 184); R4.4 holds 356, does not hold 12, not decided 0 (of 368 pairs; at most 24 events); NVIDIA's comparison: examined 184, confirmed as shipped at some p 184, hard-check failures 0, errors 0.
NVIDIA's code: commit `12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`; compiled mode confirmed True; deployed tier complete; flags of the comparison: ["fast_d13_T13_p0.0060/X asshipped: 3 decisions differ from my double precision inside the margin (reported)", "fast_d13_T13_p0.0060/X asshipped_nocompile: 3 decisions differ from my double precision inside the margin (reported)", "fast_d13_T13_p0.0030/X asshipped: 3 decisions differ from my double precision inside the margin (reported)", "fast_d13_T13_p0.0030/X asshipped_nocompile: 3 decisions differ from my double precision inside the margin (reported)"].
  - fast_d13_T13_p0.0030/X: asshipped: differing decisions 3 (inside the margin 3, outside 0), pipeline failures 243; asshipped_nocompile: differing decisions 3 (inside the margin 3, outside 0), pipeline failures 243; fp64: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 243; mine_f64: differing decisions None (inside the margin None, outside None), pipeline failures 243; runner_compile0: differing decisions None (inside the margin None, outside None), pipeline failures 243; runner_compile1: differing decisions None (inside the margin None, outside None), pipeline failures 243
  - fast_d13_T13_p0.0030/Z: asshipped: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 238; asshipped_nocompile: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 238; fp64: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 238; mine_f64: differing decisions None (inside the margin None, outside None), pipeline failures 238; runner_compile0: differing decisions None (inside the margin None, outside None), pipeline failures 238; runner_compile1: differing decisions None (inside the margin None, outside None), pipeline failures 238
  - fast_d13_T13_p0.0060/X: asshipped: differing decisions 3 (inside the margin 3, outside 0), pipeline failures 256; asshipped_nocompile: differing decisions 3 (inside the margin 3, outside 0), pipeline failures 256; fp64: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 256; mine_f64: differing decisions None (inside the margin None, outside None), pipeline failures 256; runner_compile0: differing decisions None (inside the margin None, outside None), pipeline failures 256; runner_compile1: differing decisions None (inside the margin None, outside None), pipeline failures 256
  - fast_d13_T13_p0.0060/Z: asshipped: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 256; asshipped_nocompile: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 256; fp64: differing decisions 0 (inside the margin 0, outside 0), pipeline failures 256; mine_f64: differing decisions None (inside the margin None, outside None), pipeline failures 256; runner_compile0: differing decisions None (inside the margin None, outside None), pipeline failures 256; runner_compile1: differing decisions None (inside the margin None, outside None), pipeline failures 256

The pairs (set, p) on which a step fails (all at p = 0.003; the set is certified at p = 0.006 only):

- d13:X:11785 (family D', pattern X:6504), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.5259, wrong class 30.1386 (R4.4 holds: False)
- d13:X:21410 (family D', pattern X:7826), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 45.7119, wrong class 46.2783 (R4.4 holds: False)
- d13:X:23532 (family D', pattern X:123), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.8810, wrong class 30.1386 (R4.4 holds: False)
- d13:X:33950 (family D', pattern X:6504), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.5259, wrong class 30.1385 (R4.4 holds: False)
- d13:Z:13090 (family D', pattern Z:1463), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.8811, wrong class 30.0922 (R4.4 holds: False)
- d13:Z:14056 (family D', pattern Z:22534), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 30.6476, wrong class 31.3290 (R4.4 holds: False)
- d13:Z:17599 (family D', pattern Z:122), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.8811, wrong class 30.0922 (R4.4 holds: False)
- d13:Z:18413 (family D', pattern Z:118), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.8811, wrong class 30.0922 (R4.4 holds: False)
- d13:Z:20659 (family D', pattern Z:122), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.8811, wrong class 30.0922 (R4.4 holds: False)
- d13:Z:23336 (family D', pattern Z:1463), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 29.8811, wrong class 30.0922 (R4.4 holds: False)
- d13:Z:25307 (family D', pattern Z:22534), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 30.6476, wrong class 31.3291 (R4.4 holds: False)
- d13:Z:29432 (family D', pattern Z:123), p = 0.003: steps {"R4.2": false, "R4.3": true, "R4.4": false, "hit": false}; residual: right class 30.1106, wrong class 30.2742 (R4.4 holds: False)

Pairs not certified: 12 (the summary lists 12 disagreements between the certificates).

Events of the raw syndrome and of the residual syndrome (events of s, events of s'): (4, 1): 92 sets, (4, 2): 4 sets, (5, 1): 2 sets, (6, 1): 53 sets, (6, 2): 10 sets, (6, 3): 5 sets, (6, 4): 1 sets, (7, 1): 3 sets, (8, 1): 1 sets, (8, 2): 4 sets, (8, 3): 4 sets, (10, 1): 2 sets, (10, 5): 1 sets, (10, 7): 2 sets.
Smallest decision margin of a hit in double precision: 0.00180071 (d13:X:42649); the margin of rule 1b is 0.01438083915. Hits with a margin below it: 10.
R4.3: largest radius of a decision logit 7.82e-08; smallest margin over radius 43050.6 (d13:X:42649); library gmpy2 2.2.1, exact rounding True, fallback False.

## The matcher's guarantee on the certified pairs (right class, part of the graph that carries the observable)

| p | certified pairs | below | ratio W/W_min: min | median | max | whole weight: below | max ratio |
|---|---|---|---|---|---|---|---|
| 0.006 | 184 | 184 | 0.3189 | 0.3537 | 0.4300 | 147 | 0.6993 |
| 0.003 | 172 | 172 | 0.3172 | 0.3465 | 0.4110 | 141 | 0.6741 |

All verdicts on the certified pairs: {"p=0.003 below": 172, "p=0.006 below": 184}. On every decided pair (368): {"p=0.003 below": 184, "p=0.006 below": 184}. The session's own counts: `{"of_certified_sets": {"below": 356}, "of_every_decided_hit_and_p": {"below": 368}}`.
W_min of the four graphs at d = 13 (R4.4's step): {"d13_X_p0.003": [57.574967, 13, 0], "d13_X_p0.006": [48.553358, 13, 0], "d13_Z_p0.003": [58.100765, 13, 0], "d13_Z_p0.006": [49.078984, 13, 0]}.

## Family D' at d' = 13: which patterns of d = 9 fail when placed elsewhere

Basis X: 65 hits from 10 distinct patterns of the 283 placed: X:6504: 13, X:114: 12, X:6: 11, X:123: 8, X:61: 8, X:95: 7, X:12839: 3, X:21: 1, X:7826: 1, X:15314: 1.
  - X:6504 (13 failing placements): a in [2, 6]; b in [0, 2, 4, 6, 10]; dt in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]
  - X:114 (12 failing placements): a in [-1]; b in [-1, 1, 3]; dt in [0, 1, 2, 3, 4, 5, 8, 10]
  - X:6 (11 failing placements): a in [2]; b in [0, 2, 4, 6]; dt in [1, 2, 3, 4, 8, 10]
  - X:123 (8 failing placements): a in [-2, 2]; b in [-2, 0, 2, 4]; dt in [1, 2, 4, 7, 8, 9]
  - X:61 (8 failing placements): a in [1]; b in [1, 3, 5]; dt in [1, 2, 3, 6, 8, 9, 11]
  - X:95 (7 failing placements): a in [0]; b in [0, 2, 4]; dt in [3, 6, 7, 8, 9, 10, 11]
Basis Z: 110 hits from 17 distinct patterns of the 207 placed: Z:123: 16, Z:3407: 15, Z:4778: 14, Z:434: 14, Z:22534: 13, Z:13156: 9, Z:21: 7, Z:122: 5, Z:15109: 5, Z:5916: 3, Z:1463: 2, Z:654: 2, Z:6: 1, Z:316: 1, Z:118: 1, Z:9157: 1, Z:11422: 1.
  - Z:123 (16 failing placements): b in [2, 6]; a in [0, 2, 4, 6, 8]; dt in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
  - Z:3407 (15 failing placements): b in [-2]; a in [-2, 0, 2, 4]; dt in [3, 4, 5, 6, 7, 8, 9, 10]
  - Z:4778 (14 failing placements): b in [1]; a in [1, 3, 5, 7]; dt in [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]
  - Z:434 (14 failing placements): b in [2]; a in [0, 2, 4, 6, 8]; dt in [1, 3, 4, 5, 6, 7, 8, 9]
  - Z:22534 (13 failing placements): b in [0]; a in [0, 2, 4, 6]; dt in [1, 2, 3, 5, 6, 7, 8]
  - Z:13156 (9 failing placements): b in [0]; a in [0, 2, 6]; dt in [2, 3, 4, 5, 9]
  - Z:21 (7 failing placements): b in [-2]; a in [-2, 0, 2, 4, 6]; dt in [0, 1, 5, 6, 9, 11]
  - Z:122 (5 failing placements): b in [2, 6]; a in [0, 2, 6, 8]; dt in [2, 8, 10]
  - Z:15109 (5 failing placements): b in [0]; a in [2, 4]; dt in [2, 9, 10]

Hits and candidates of D' by distance from the nearest boundary (circuit.py's coordinates, one data-qubit step = 2), all three distances:

| d' | basis | distance from the boundary: candidates | hits |
|---|---|---|---|
| 13 | X | 0: 1361, 1: 7034, 2: 2736, 3: 6823, 4: 1933, 5: 4826, 6: 1278, 7: 2636, 8: 545, 9: 781, 10: 44, 11: 3 | 1: 10, 3: 5, 4: 1, 5: 49 |
| 13 | Z | 0: 1366, 1: 7258, 2: 2905, 3: 6653, 4: 2093, 5: 4580, 6: 1330, 7: 2509, 8: 608, 9: 640, 10: 45, 11: 13 | 1: 3, 2: 5, 3: 20, 4: 13, 5: 69 |
| 17 | X | 0: 1092, 1: 5531, 2: 2190, 3: 5937, 4: 1820, 5: 4789, 6: 1450, 7: 3626, 8: 1071, 9: 2551, 10: 723, 11: 1444, 12: 328, 13: 424, 14: 19, 15: 5 | none |
| 17 | Z | 0: 1085, 1: 5803, 2: 2355, 3: 5689, 4: 2018, 5: 4607, 6: 1567, 7: 3511, 8: 1119, 9: 2431, 10: 712, 11: 1402, 12: 323, 13: 352, 14: 25, 15: 1 | none |
| 21 | X | 0: 795, 1: 4485, 2: 1814, 3: 4760, 4: 1472, 5: 4069, 6: 1318, 7: 3471, 8: 1067, 9: 2850, 10: 850, 11: 2178, 12: 593, 13: 1500, 14: 442, 15: 856, 16: 212, 17: 255, 18: 12, 19: 1 | none |
| 21 | Z | 0: 824, 1: 4347, 2: 1849, 3: 4731, 4: 1638, 5: 3999, 6: 1422, 7: 3327, 8: 1174, 9: 2818, 10: 902, 11: 2162, 12: 701, 13: 1473, 14: 434, 15: 811, 16: 183, 17: 191, 18: 11, 19: 3 | none |

| d' | basis | candidates at a distance of at most 5 | hits there | candidates farther | hits there |
|---|---|---|---|---|---|
| 13 | X | 24713 | 65 | 5287 | 0 |
| 13 | Z | 24855 | 110 | 5145 | 0 |
| 17 | X | 21359 | 0 | 11641 | 0 |
| 17 | Z | 21557 | 0 | 11443 | 0 |
| 21 | X | 17395 | 0 | 15605 | 0 |
| 21 | Z | 17388 | 0 | 15612 | 0 |

Hits of D' by time shift at d' = 13: X {"0": 4, "1": 8, "10": 5, "11": 2, "2": 7, "3": 5, "4": 7, "5": 4, "6": 2, "7": 6, "8": 7, "9": 8}; Z {"0": 5, "1": 7, "10": 17, "11": 3, "2": 7, "3": 7, "4": 10, "5": 15, "6": 13, "7": 7, "8": 9, "9": 10}.
Fraction of D' candidates with four faults that are hits, over completed batches: {"13": {"X": {"candidates": 29465, "fraction": 0.002206007127099949, "hits": 65}, "Z": {"candidates": 29559, "fraction": 0.0037213708176866605, "hits": 110}}, "17": {"X": {"candidates": 32415, "fraction": 0.0, "hits": 0}, "Z": {"candidates": 32517, "fraction": 0.0, "hits": 0}}, "21": {"X": {"candidates": 32415, "fraction": 0.0, "hits": 0}, "Z": {"candidates": 32520, "fraction": 0.0, "hits": 0}}}.
Depth of the round-robin over the patterns (placements given per pattern), X / Z: {"13": {"X": {"given_max": 107, "given_max_not_exhausted": 107, "given_min": 48, "given_min_not_exhausted": 106, "patterns": 283, "patterns_exhausted": 4, "patterns_that_gave_nothing": 0}, "Z": {"given_max": 147, "given_max_not_exhausted": 147, "given_min": 43, "given_min_not_exhausted": 146, "patterns": 207, "patterns_exhausted": 3, "patterns_that_gave_nothing": 0}}, "17": {"X": {"given_max": 117, "given_max_not_exhausted": 117, "given_min": 96, "given_min_not_exhausted": 116, "patterns": 283, "patterns_exhausted": 4, "patterns_that_gave_nothing": 0}, "Z": {"given_max": 161, "given_max_not_exhausted": 161, "given_min": 89, "given_min_not_exhausted": 160, "patterns": 207, "patterns_exhausted": 3, "patterns_that_gave_nothing": 0}}, "21": {"X": {"given_max": 117, "given_max_not_exhausted": 117, "given_min": 116, "given_min_not_exhausted": 116, "patterns": 283, "patterns_exhausted": 0, "patterns_that_gave_nothing": 0}, "Z": {"given_max": 160, "given_max_not_exhausted": 160, "given_min": 151, "given_min_not_exhausted": 159, "patterns": 207, "patterns_exhausted": 1, "patterns_that_gave_nothing": 0}}}.

## Against the sets of the earlier sessions

Session 3 (Fast model, d = 13, images of the corner rule): 1 hit(s); of them among the 184 sets of this session: [('d13:X:17', 'X:95')].
Session 4 (Accurate model, d = 13): 22025 hits, 584 certified. Sets of this session (Fast model) that are also hits of the Accurate model: 43; also certified for the Accurate model: 43; certified for both models: 43 (by family of this session: {"D'": 43}).
(The comparison is by basis and mechanism indices of the same undecomposed model at d = 13; the set of session 3 above has the same indices in both sessions.)

## Rule 3 (Fast model)

Prior 132857 + started in this run 312935 = 445792 of 500000; left 54208.
Planned for part B 362000; counted in this run 312935; beyond the plan 0.
Counted apart: `{"confirm_hits_my_copy_f64_d13": 184, "nvidia_compile_warmup_rows_d13": 8, "nvidia_hooked_rows_d13": 3072, "nvidia_unmodified_program_rows_d13": 2048, "rule2_zero_syndrome_f64_d13": 2, "rule2_zero_syndrome_f64_d17": 2, "rule2_zero_syndrome_f64_d21": 2, "rule2_zero_syndrome_port_d13": 2, "rule2_zero_syndrome_port_d17": 2, "rule2_zero_syndrome_port_d21": 2}`.

## What the plan lets the result say (section 5, evaluated by the session)

- d' = 13: Four faults keep sufficing at d' = 13: 184 four-fault set(s) certified (R4.2, R4.3 and R4.4 hold at the same p), at p = 0.006, 0.003.
- d' = 17: No failing set of at most four faults was found at d' = 17, in a search of 100000 candidates; it is not a proof that none exists.
- d' = 17: At d' = 17 NVIDIA's code never ran: 'none found' is a statement about my copy, which was checked against NVIDIA's code at d = 9, 11 and 13 only.
- d' = 21: No failing set of at most four faults was found at d' = 21, in a search of 100000 candidates; it is not a proof that none exists.
- d' = 21: At d' = 21 NVIDIA's code never ran: 'none found' is a statement about my copy, which was checked against NVIDIA's code at d = 9, 11 and 13 only.
- No certified four-fault set at d' = 17 or 21: the sets found at d <= 13 were not found again at larger distance within this budget.
- Information: d' = 13 in this session: 184 certified four-fault set(s) (session 3 had certified one at d = 13 from the corner images).
- Family D' has no control (placements of patterns that do not fail at d = 9): its fractions are descriptive; no claim that failing patterns transfer in general, and no trend in d' is tested statistically.
- One further run, with no new candidate and the same code and order, may decide what was left 'not decided'; no other rerun after results are seen.
- Nothing in session 5 is a statement about logical error rates.

## Consistency of this extraction

Problems found: none.
