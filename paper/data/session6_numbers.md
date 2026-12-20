# Session 6: the numbers the paper quotes, counted again from the raw files

Source: `kaggle/resultados/2026-11-25_174319_sesion6/ideaA_results_small/work/session6` (session exit code 21, status THE STEPS ENDED, 46 of 540 minutes; plan SHA-256 `e04c20057b0499c3351efa42045316a8ced31b2cb1abbcb8bdb2b96d59b4a2d6`, equal to the pin: True).
Graphics card: Tesla T4 (CUDA compute capability 7.5). Code hash of src and vm: `9e5e77b5b5df621004dde9632cba4b4b58d7791a9b6b8192b388332ce4206ff4`. Earlier runs declared: 0. Defects: `{"rule4": [], "screen_disagrees": null, "search": null}`. Incomplete: none.

## The search: candidates and hits per family and basis (counted from the table of 39128 candidates)

| family | faults | basis | candidates | hits at either p | at p = 0.006 | at p = 0.003 | at both | PyMatching alone fails | both fail | re-evaluated in double precision |
|---|---|---|---|---|---|---|---|---|---|---|
| A7 | 7 | X | 400 | 16 | 16 | 16 | 16 | 0 | 0 | 29 |
| A7 | 7 | Z | 400 | 9 | 9 | 9 | 9 | 0 | 0 | 29 |
| A8 | 8 | X | 300 | 94 | 94 | 94 | 94 | 0 | 0 | 99 |
| A8 | 8 | Z | 300 | 76 | 76 | 76 | 76 | 0 | 0 | 91 |
| R7 | 7 | X | 300 | 51 | 51 | 51 | 51 | 0 | 0 | 68 |
| R7 | 7 | Z | 300 | 47 | 47 | 47 | 47 | 0 | 0 | 57 |
| A5 | 5 | X | 6188 | 0 | 0 | 0 | 0 | 0 | 0 | 233 |
| A5 | 5 | Z | 6188 | 0 | 0 | 0 | 0 | 0 | 0 | 245 |
| A6 | 6 | X | 12376 | 42 | 42 | 42 | 42 | 0 | 0 | 529 |
| A6 | 6 | Z | 12376 | 32 | 32 | 32 | 32 | 0 | 0 | 577 |
| all | 5-8 | X, Z | 39128 | 367 | 367 | 367 | 367 | 0 | 0 | 1957 |

Candidates by number of faults: {5: 12376, 6: 24752, 7: 1400, 8: 600}. Hits by number of faults: {5: 0, 6: 74, 7: 123, 8: 170}.
Re-evaluated 1957 (screen hits 367, a screen decision inside the margin 1243, the 1 % sample 384; a candidate may be in more than one group). Screen hits that are not hits in double precision, or the reverse: 0. Screened and not re-evaluated although they should have been: 0. In a batch that did not complete: 0. Decided by the screen alone: 37171.

Basis X, seven faults: A7 and R7 share 0 candidate subset(s); distinct failing subsets of seven: 67 (A7 16, R7 51, in both 0).
Basis Z, seven faults: A7 and R7 share 0 candidate subset(s); distinct failing subsets of seven: 56 (A7 9, R7 47, in both 0).

## The two samples: exact 95 % intervals for a sample without replacement, computed again here

| family | basis | drawn | population | hits | fraction | interval for the number of failing subsets | as fractions | the session's interval |
|---|---|---|---|---|---|---|---|---|
| A7 | X | 400 | 19448 | 16 | 0.0400 | 451 to 1242 | 0.0232 to 0.0639 | None |
| A7 | Z | 400 | 19448 | 9 | 0.0225 | 204 to 818 | 0.0105 to 0.0421 | None |
| A8 | X | 300 | 24310 | 94 | 0.3133 | 6359 to 8965 | 0.2616 to 0.3688 | None |
| A8 | Z | 300 | 24310 | 76 | 0.2533 | 4993 to 7443 | 0.2054 to 0.3062 | None |

(The session's summary text gives: A7 X 451 to 1,242; A7 Z 204 to 818; A8 X 6,359 to 8,965; A8 Z 4,993 to 7,443.)

## The list of rule 4 (the first 128 hits per basis by number of faults, then record)

On the list: 256 hits: A6, 6 faults, basis X: 42; A6, 6 faults, basis Z: 32; A7, 7 faults, basis X: 16; A7, 7 faults, basis Z: 9; A8, 8 faults, basis X: 19; A8, 8 faults, basis Z: 40; R7, 7 faults, basis X: 51; R7, 7 faults, basis Z: 47.
Hits beyond the list (not examined by any certificate: neither certified nor refuted): 111: A8, 8 faults, basis X: 75; A8, 8 faults, basis Z: 36.
Every hit of six faults and every hit of seven faults is on the list.

## The three certificates, recounted hit by hit

Certified (R4.2, R4.3 and R4.4 hold at the same p): 256 of the 256 hits of the list; at both p: 256. By family: A6, 6 faults, basis X: 42; A6, 6 faults, basis Z: 32; A7, 7 faults, basis X: 16; A7, 7 faults, basis Z: 9; A8, 8 faults, basis X: 19; A8, 8 faults, basis Z: 40; R7, 7 faults, basis X: 51; R7, 7 faults, basis Z: 47.
Certified by number of faults: {6: 74, 7: 123, 8: 59}.
R4.2 (NVIDIA's code, commit `12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`): 512 rows (hit, p), all with the eight columns true; compiled mode confirmed True; deployed tier complete; exact tier complete True; problems []; hard-check failures 0; errors 0; flags []; comparison exit code 30.
  - fast_d17_T17_p0.0030/X: asshipped: differing decisions 0, pipeline failures 256; asshipped_nocompile: differing decisions 0, pipeline failures 256; fp64: differing decisions 0, pipeline failures 256, largest logit difference 1.46e-12; mine_f64: differing decisions None, pipeline failures 256; runner_compile0: differing decisions None, pipeline failures 256; runner_compile1: differing decisions None, pipeline failures 256
  - fast_d17_T17_p0.0030/Z: asshipped: differing decisions 0, pipeline failures 256; asshipped_nocompile: differing decisions 0, pipeline failures 256; fp64: differing decisions 0, pipeline failures 256, largest logit difference 1.52e-12; mine_f64: differing decisions None, pipeline failures 256; runner_compile0: differing decisions None, pipeline failures 256; runner_compile1: differing decisions None, pipeline failures 256
  - fast_d17_T17_p0.0060/X: asshipped: differing decisions 0, pipeline failures 256; asshipped_nocompile: differing decisions 0, pipeline failures 256; fp64: differing decisions 0, pipeline failures 256, largest logit difference 1.46e-12; mine_f64: differing decisions None, pipeline failures 256; runner_compile0: differing decisions None, pipeline failures 256; runner_compile1: differing decisions None, pipeline failures 256
  - fast_d17_T17_p0.0060/Z: asshipped: differing decisions 0, pipeline failures 256; asshipped_nocompile: differing decisions 0, pipeline failures 256; fp64: differing decisions 0, pipeline failures 256, largest logit difference 1.52e-12; mine_f64: differing decisions None, pipeline failures 256; runner_compile0: differing decisions None, pipeline failures 256; runner_compile1: differing decisions None, pipeline failures 256
  (256 rows per basis and p: the 128 hits of the basis, each twice.)
R4.3: certified 256, failed 0, not decided 0 of 256; library gmpy2 2.2.1 (MPFR 4.2.1), exact rounding True, fallback False; largest radius of a decision logit 7.39e-08; smallest margin over radius 251019 (d17:X:352); decision voxels per input [14433]; seconds per certificate mean 4.24, max 4.46; starts of the step 1.
R4.4: holds 512, does not hold 0, not decided 0 of 512 pairs; at most 24 events. Smallest (gap between the two classes) / (PyMatching's discretisation bound) over the certified pairs: 2.882e+05 (d17:Z:523, p = 0.006).
Smallest decision margin of a hit of the list in double precision: 0.00907289 (d17:X:352); the margin of rule 1b is 0.01438083915; hits of the list with a margin below it: 5.
Over all 367 hits (table): smallest margin 0.00907289 (('X', 352)); hits with a margin below rule 1b's: [(('X', 352), 0.00907288993), (('X', 406), 0.00907288993), (('X', 461), 0.00907288993), (('X', 509), 0.00907288993), (('X', 595), 0.00907288993), (('X', 632), 0.00907288993), (('X', 642), 0.00907288993), (('Z', 235), 0.0122249663), (('Z', 517), 0.0128510763), (('Z', 662), 0.0128510763)].

Decision margins of the 256 certified sets (double precision): smallest 0.009073, median 0.6837, largest 2.115; above 0.042 (the largest 16-bit difference of the calibration): 247; inside the margin of rule 1b: 5.
R4.4, smallest gap between the two classes over the 512 pairs (raw or residual syndrome): 1.391 (d17:Z:523, p = 0.006), against a bound delta of at most 4.83e-06 there (ratio 2.88e+05).
Right class of the raw syndrome against W_min/2 with the WHOLE weight (both check types): p = 0.003 below: 256, p = 0.006 below: 256.
Number of events: raw syndrome 3 to 12; residual 1 to 7; a single residual event in 165 of the 256 certified sets.

Path 1, as the session recomputed it: basis X: comparison with the stored list 'equal', weight 64.037489, a logical operator True, rounds of its detectors [1], probabilities of its mechanisms at p = 0.006 {'0.007166': 14, '0.007561': 1, '0.01851': 1, '0.02043': 1}; basis Z: comparison with the stored list 'equal', weight 64.563115, a logical operator True, rounds of its detectors [1], probabilities of its mechanisms at p = 0.006 {'0.005586': 1, '0.007166': 13, '0.007561': 1, '0.01812': 1, '0.0185': 1}.
Detectors flipped per mechanism of the path: basis X: {1: 2, 2: 15}; basis Z: {1: 2, 2: 15}.

Detection events of the raw syndrome, by number of faults (faults, events): (6, 4): 9, (6, 5): 16, (6, 6): 22, (6, 7): 14, (6, 8): 9, (6, 9): 3, (6, 10): 1, (7, 3): 1, (7, 4): 8, (7, 5): 7, (7, 6): 22, (7, 7): 30, (7, 8): 29, (7, 9): 13, (7, 10): 9, (7, 11): 4, (8, 5): 4, (8, 6): 3, (8, 7): 13, (8, 8): 11, (8, 9): 14, (8, 10): 10, (8, 11): 2, (8, 12): 2.
Detection events of the residual syndrome (faults, events): (6, 1): 68, (6, 2): 2, (6, 3): 4, (7, 1): 74, (7, 2): 25, (7, 3): 16, (7, 4): 4, (7, 5): 2, (7, 7): 2, (8, 1): 23, (8, 2): 16, (8, 3): 10, (8, 4): 5, (8, 5): 4, (8, 7): 1.

## The matcher's guarantee on the certified pairs

| p | certified pairs | right class of the raw syndrome / W_min: min | median | max |
|---|---|---|---|---|
| 0.006 | 256 | 0.3453 | 0.4148 | 0.4892 |
| 0.003 | 256 | 0.3465 | 0.4144 | 0.4864 |
6 faults: 148 pairs, ratio 0.3453 to 0.3693.
7 faults: 246 pairs, ratio 0.3909 to 0.4293.
8 faults: 118 pairs, ratio 0.4508 to 0.4892.
W_min of the four graphs: {"d17_X_p0.003": [75.835088, 17, 0], "d17_X_p0.006": [64.037489, 17, 0], "d17_Z_p0.003": [76.360885, 17, 0], "d17_Z_p0.006": [64.563115, 17, 0]}. The session's verdict counts: `{"below": 512}`.

## The 74 failing sets of six faults: positions on the path (0 to 16, in path order)

Basis X (42): 0 1 4 5 7 8; 0 2 4 5 7 8; 0 2 4 6 7 8; 0 3 4 5 7 8; 0 3 4 6 7 8; 0 3 4 6 7 9; 1 2 4 5 7 8; 1 2 4 6 7 8; 1 3 4 5 7 8; 1 3 4 6 7 8; 1 3 4 6 7 9; 1 3 4 7 8 9; 1 3 5 6 8 9; 2 3 4 5 7 8; 2 3 4 6 7 8; 2 3 4 6 7 9; 2 3 4 7 8 9; 2 3 5 6 7 8; 2 3 5 6 7 9; 2 3 5 6 8 9; 6 8 10 12 13 15; 6 8 10 12 13 16; 7 8 9 12 13 14; 7 8 9 12 13 15; 7 8 10 12 13 15; 7 8 10 12 13 16; 7 9 10 12 13 15; 7 9 10 12 13 16; 7 9 10 12 14 15; 7 9 10 12 14 16; 8 9 10 12 13 15; 8 9 10 12 13 16; 8 9 10 12 14 15; 8 9 10 12 14 16; 8 9 10 12 15 16; 8 9 10 13 14 15; 8 9 10 13 14 16; 8 9 11 12 13 15; 8 9 11 12 13 16; 8 9 11 12 14 15; 8 9 11 12 14 16; 8 9 11 12 15 16.
  span (last position minus first): {6: 3, 7: 14, 8: 19, 9: 5, 10: 1}; sets with a mechanism at an end of the path (position 0 or 16): 17; how often each position appears: {0: 6, 1: 8, 2: 11, 3: 15, 4: 16, 5: 10, 6: 14, 7: 26, 8: 34, 9: 26, 10: 15, 11: 5, 12: 20, 13: 14, 14: 9, 15: 12, 16: 11}.
  sets inside positions 0 to 9: 20; inside positions 6 to 16: 22; in neither group: 0; in both: 0; largest position of the first group 9, smallest of the second 6.
Basis Z (32): 0 1 4 5 7 8; 0 1 4 6 7 8; 0 2 4 5 7 8; 0 2 4 6 7 8; 0 2 4 6 8 9; 0 3 4 5 7 8; 0 3 4 6 7 8; 0 3 4 6 7 9; 0 3 4 6 8 9; 1 2 4 5 7 8; 1 2 4 6 7 8; 1 2 4 6 8 9; 1 3 4 5 7 8; 1 3 4 6 7 8; 1 3 4 6 7 9; 1 3 4 6 8 9; 7 8 9 12 13 14; 7 9 10 12 13 14; 7 9 10 12 13 15; 7 9 10 12 13 16; 8 9 10 12 13 14; 8 9 10 12 13 15; 8 9 10 12 13 16; 8 9 10 12 14 15; 8 9 10 12 14 16; 8 9 10 12 15 16; 8 9 11 12 13 14; 8 9 11 12 13 15; 8 9 11 12 13 16; 8 9 11 12 14 15; 8 9 11 12 14 16; 8 9 11 12 15 16.
  span (last position minus first): {6: 2, 7: 10, 8: 16, 9: 4}; sets with a mechanism at an end of the path (position 0 or 16): 16; how often each position appears: {0: 9, 1: 9, 2: 6, 3: 8, 4: 16, 5: 5, 6: 11, 7: 16, 8: 27, 9: 22, 10: 9, 11: 6, 12: 16, 13: 10, 14: 8, 15: 7, 16: 7}.
  sets inside positions 0 to 9: 16; inside positions 6 to 16: 16; in neither group: 0; in both: 0; largest position of the first group 9, smallest of the second 7.
Basis X, 7 faults on the list (67): span {7: 1, 8: 10, 9: 16, 10: 13, 11: 6, 12: 3, 13: 8, 14: 8, 15: 2}; inside positions 0 to 9: 3; inside 6 to 16: 11; neither: 53.
Basis Z, 7 faults on the list (56): span {7: 1, 8: 3, 9: 15, 10: 16, 11: 10, 12: 3, 13: 4, 15: 3, 16: 1}; inside positions 0 to 9: 4; inside 6 to 16: 15; neither: 37.
Basis X, 8 faults on the list (19): span {10: 1, 11: 1, 12: 7, 13: 4, 14: 3, 15: 3}; inside positions 0 to 9: 0; inside 6 to 16: 0; neither: 19.
Basis Z, 8 faults on the list (40): span {9: 1, 10: 2, 11: 10, 12: 6, 13: 7, 14: 2, 15: 9, 16: 3}; inside positions 0 to 9: 0; inside 6 to 16: 2; neither: 38.

## The screen against double precision

Port check (100 inputs per basis): passed True; Delta_near largest X 1.15e-05, Z 1.41e-05 (limit 0.001); Delta_all largest X 9.19e-05, Z 9.46e-05 (limit 0.01).
In the search, over the 1957 re-evaluated candidates (table): Delta_near largest 1.19e-05; Delta_all largest 8.56e-05.

## Rule 3 (Fast model)

Prior 445792 + this session 47373 = 493165 of 500000; left 6835 (of which reserve 1: 2692 and reserve 2: 600, both untouched; 3543 of the planned 50916 not used).
By use: `{"nvidia_rows": 5120, "port_check_f64": 200, "port_check_screen": 200, "r43_passes": 512, "rule4_reevaluation": 256, "search_f64": 1957, "search_screen": 39128}`. Counted apart (not candidates of rule 3): `{"confirm_hits_my_copy_f64_d17": 256, "nvidia_compile_warmup_rows_d17": 8, "nvidia_hooked_rows_d17": 3072, "nvidia_unmodified_program_rows_d17": 2048, "rule2_zero_syndrome_f64_d17": 2, "rule2_zero_syndrome_port_d17": 2}`.

## What the plan lets the result say (section 5, as the session applied it)

- S5.01 [applies]: A failing set of 6 faults is certified at d = 17: R4.2, R4.3 and R4.4 hold at the same p for 74 set(s) of 6 faults (family A6; basis X, Z; p = 0.006, 0.003).  The smallest certified failing set that we know at d = 17 has 6 faults, fewer than half the code distance (8.5).  Like the values at the other distances, 6 is an upper bound on the smallest failing weight there.  Certified sets by number of faults: 6: 74, 7: 123, 8: 59.
- S5.02 [applies]: k = 6 comes from the subsets of one minimum-weight logical path per basis.  Nothing off that path was examined at five to eight faults.  In two of the three earlier searches the smallest failing set found off the logical paths had one fault fewer than the smallest on them (Fast, d = 9: 3 against 4; Accurate, d = 13: 4 against 5; Fast, d = 13: 4 and 4).  k is an upper bound of that kind.
- S5.03 [applies]: For every size below k = 6, what was examined: five faults: all 6,188 subsets of five mechanisms of one minimum-weight logical path per basis; no hit.  It is not said that the smallest failing weight at d = 17 is 6, nor that sets of fewer faults are corrected.
- S5.04 [does not apply]: Not applicable (at least one hit is certified).
- S5.05 [does not apply]: Not applicable (there are hits).
- S5.06 [applies]: A7 and A8 are the positive control of this session (session 5 had none at d = 17): their hits (A7: 25, A8: 170) show that these programs can find a failing set there.  They do not validate session 5's null at two to four faults.
- S5.07 [applies]: For the 37,171 candidates that the screen decided alone (of 39,128), 'not a failing set' rests on the measured agreement between the screen and double precision, not on a proof, and holds in double precision, not in the shipped 16-bit arithmetic; 1,243 candidates had a screen decision inside the margin of rule 1b (the screen's own count: it is what sent them to double precision), and 1,243 have the smallest |logit| of a decision of their stored record inside it (double precision where the candidate was re-evaluated, the screen otherwise).
- S5.08 [applies]: A7 and A8 are uniform samples, without replacement, of the subsets of that one path: A7 basis X: 16 hit(s) at either p among the 400 drawn of 19,448 (p = 0.006: 16, p = 0.003: 16); fraction 0.0400; exact 95 % interval for a sample without replacement (hypergeometric): 451 to 1,242 failing subsets of the 19,448 (0.0232 to 0.0639); A7 basis Z: 9 hit(s) at either p among the 400 drawn of 19,448 (p = 0.006: 9, p = 0.003: 9); fraction 0.0225; exact 95 % interval for a sample without replacement (hypergeometric): 204 to 818 failing subsets of the 19,448 (0.0105 to 0.0421); A8 basis X: 94 hit(s) at either p among the 300 drawn of 24,310 (p = 0.006: 94, p = 0.003: 94); fraction 0.3133; exact 95 % interval for a sample without replacement (hypergeometric): 6,359 to 8,965 failing subsets of the 24,310 (0.2616 to 0.3688); A8 basis Z: 76 hit(s) at either p among the 300 drawn of 24,310 (p = 0.006: 76, p = 0.003: 76); fraction 0.2533; exact 95 % interval for a sample without replacement (hypergeometric): 4,993 to 7,443 failing subsets of the 24,310 (0.2054 to 0.3062).  They say nothing about fault sets that do not lie on that path.  R7 is adaptive: no fraction of it estimates anything (R7: basis X 300 candidate(s), 51 hit(s), basis Z 300 candidate(s), 47 hit(s)); a seven-fault hit of R7 is a failing set like any other and is said to come from R7.
- S5.09 [applies]: With the results of the other distances the paper may list side by side the smallest certified failing weight known at each distance and half the code distance: d = 9: 3 (4.5); d = 11: 4 (5.5); d = 13: 4 (6.5); d = 17: 6 (8.5); d = 21: none known; two to four faults searched, five to ten not (10.5); with, at each distance, the sizes and families searched.  All are upper bounds, from searches of different sizes and families.  No law in d is fitted or tested, and the sentence that the smallest failing weight grows (or does not grow) with the distance is not written on their strength.  In a figure the value at d = 17 is marked as an upper bound from one path per basis, and no line joins the points.
- S5.10 [applies]: R4.2 ran: our implementation agreed with NVIDIA's code at d = 17 on the 256 hit(s) compared (256 rows per basis and p, the hit rows repeated; circuit, network input, decisions).  NOT 'was validated at d = 17'.
- S5.11 [does not apply]: No certified failing set has the right class of the raw syndrome above W_min/2 (verdicts of the certified (set, p): {'below': 512}).  For the comparison with the matcher the statement that counts is this verdict, not the number of faults against 8.5.
- S5.12 [applies]: Candidates on which PyMatching alone fails, by number of faults: {} (of which both fail: {}).  Such sets are not failing sets of the pipeline, whatever the pipeline does on them.
- S5.13 [does not apply]: No screen hit was left without its re-evaluation.
- S5.14 [applies]: One further run, with no new candidate and the same code (but for the driver's arguments, section 4) and order, may decide what was left 'not decided'; no other rerun after results are seen.
- S5.15 [applies]: Nothing in this session is a statement about logical error rates, and nothing in it supports a statement that the pipeline is worse than PyMatching at the error rates where they are benchmarked.

## Consistency of this recount

Problems found: none.
