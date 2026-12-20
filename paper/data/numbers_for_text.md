# Numbers for the text, from stored results only

Written by `make_numbers.py` (standard library; nothing simulated, decoded or evaluated). Every number is followed by the file and field it comes from. Paths are relative to `L_decoder_audit/kaggle/`:

- **S1** = `resultados/2026-11-17_154931/ideaA_results_small/work/session1`
- **S2** = `resultados/2026-11-18_144215_sesion2/ideaA_results_small/work/session2`
- **S3** = `resultados/2026-11-19_211645_sesion3/ideaA_results_small/work/session3`
- **S4a** = `resultados/2026-11-20_182753_sesion4/ideaA_results_small/work/session4`
- **S4** = `resultados/2026-11-20_225137_sesion4/ideaA_results_small/work/session4`
- **P4** = `dataset_code/session4_prior`

Scripts (copies of the scratch originals): `paper/data/make_numbers.py` (this file, `floor.csv`, `pm_sampled.csv`, `radius_ratios.csv`, `pm_alone_failures.csv`) and `paper/data/make_tab_three.py` (`paper/tables/tab_three.tex`, `paper/data/tab_three.csv`); both import `paper/figs/make_fig_case_data.py` for the closed-form geometry of `circuit.py`. Usage: `python -I -B <script> <.../L_decoder_audit/kaggle> <.../paper> <.../paper/figs>`.

Files written next to this one: `floor.csv`, `pm_sampled.csv` (section h), `radius_ratios.csv` (section e, one row per certified (set, p)), `pm_alone_failures.csv` (section g), `tab_three.csv` (the rows of `paper/tables/tab_three.tex`, with the stored text of every fault and its detectors).

Quantiles use linear interpolation between order statistics (position q(n-1)). "Certified" = verdict `demonstrated` of the stored record (the three certificates hold).

## a. Leading term of the floor (Fast, d = 9)

Member probabilities: S2 `search_fast_d9/fast_d9_T9_multi_hits.json`, `details_of_the_first_200_per_basis[*].members[*].probability` (stored for p = 0.003 and 0.006 only; 207 distinct mechanisms in X, 213 in Z).

Three-fault sets (all eight certified at both p: S3 `section1_results.json`, `hits[*].per_p`):

| set | prod q at p = 0.003 | prod q at p = 0.006 | prod (q/p) at 0.003 | prod (q/p) at 0.006 |
|---|---|---|---|---|
| X:1847 | 2.5798e-09 | 2.0542e-08 | 0.09555 | 0.09510 |
| X:2032 | 2.7225e-09 | 2.1673e-08 | 0.10083 | 0.10034 |
| X:3111 | 2.5798e-09 | 2.0542e-08 | 0.09555 | 0.09510 |
| X:10072 | 1.4366e-10 | 1.1466e-09 | 0.00532 | 0.00531 |
| X:10985 | 2.5798e-09 | 2.0542e-08 | 0.09555 | 0.09510 |
| Z:11602 | 3.0315e-10 | 2.4185e-09 | 0.01123 | 0.01120 |
| Z:16744 | 2.7225e-09 | 2.1673e-08 | 0.10083 | 0.10034 |
| Z:19028 | 9.5898e-11 | 7.6636e-10 | 0.00355 | 0.00355 |

- p = 0.003: sum of products X 1.0606e-08, Z 3.1216e-09, **total 1.3727e-08**; A_3 = sum of prod(q_e/p): X 0.39280, Z 0.11561, **total 0.50841**.
- p = 0.006: sum of products X 8.4444e-08, Z 2.4857e-08, **total 1.0930e-07**; A_3 = sum of prod(q_e/p): X 0.39094, Z 0.11508, **total 0.50602**.
- These are the products of the members' probabilities alone, without the factor prod(1 - q_j) over the other mechanisms that the stored floor contains (`rate_sums.py:7-9`). q_e/p is not exactly constant in p (e.g. 1.19718 at 0.003 and 1.19436 at 0.006 for the commonest mechanism), hence two values of A_3.

Four-fault sets: 482 in S3 `section1_results.json` (`hits[*]` with `n_faults` = 4). Member probabilities are stored for **426 of the 482**: 392 have their own detailed record in S2, and for 34 more every member also appears in some detailed record of the same basis.

| p | basis | four-fault sets certified at p | of which with stored probabilities | sum of prod q | A_4 = sum of prod(q/p) |
|---|---|---|---|---|---|
| 0.003 | X | 276 | 224 | 9.0706e-09 | 111.9831 |
| 0.003 | Z | 204 | 201 | 8.3453e-09 | 103.0283 |
| 0.003 | both | 480 | 425 | 1.7416e-08 | 215.0114 |
| 0.006 | X | 275 | 224 | 1.4333e-07 | 110.5967 |
| 0.006 | Z | 199 | 196 | 1.3189e-07 | 101.7677 |
| 0.006 | both | 474 | 420 | 2.7522e-07 | 212.3644 |

The four-fault sums are lower bounds of the full four-fault term (sets without stored probabilities are left out).

Cross-check with the stored floor at the lowest grid value p = 1e-05 (S3 `section4_results.json`, `grid_values.rows[k=0].per_basis`): F_X = 3.7687e-16, F_Z = 1.2513e-16, so F/p^3 = 0.3769 (X) and 0.1251 (Z), against A_3 = 0.3928 (X) and 0.1156 (Z) from the eight sets at p = 0.003. The stored floor also counts the time translations and the factor prod(1 - q): three-fault sets in its universe by (basis, kind): X/case: 5, Z/case: 3, Z/translation: 4 (`pipeline_sets[*]` with three members and `in_grid_universe`).
- At the grid value nearest to 0.003, p = 0.00316228 (k = 50): stored floor F_X + F_Z = 6.988e-15; A_3 p^3 with A_3 = 0.5084 gives 1.608e-08, 2.3e+06 times the stored floor, which also contains the factor prod(1 - q_j) over all the other mechanisms.
- With the lower bound A_4 >= 215.0 (p = 0.003), the four-fault term A_4 p^4 equals the three-fault term A_3 p^3 at p = A_3/A_4 <= 2.36e-03. At p = 0.003 the sums of products are 1.373e-08 (three faults) and at least 1.742e-08 (four faults); at p = 0.006, 1.093e-07 and at least 2.752e-07.

## b. Fast, d = 9: the 490 certified sets

Source: S3 `section1_results.json`, `hits[*]` (490; 480 certified at both p).

- Decision margin (`decision_margin_f64`, smallest |logit| over the 2,097 decisions): smallest **0.00123692** (Z:23238), median **0.2692**; n = 490; min 0.0012, Q1 0.0968, median 0.2692, Q3 0.7301, max 2.2874.
- Margin > 0.04161 (largest 16-bit calibration difference; S1 `compare_fast_d9/compare_summary.json`, `largest_calibration_difference.fast_d9_T9` = 0.0416074): **423 of 490**. Margin > 0.01438 (margin of rule 1b; same file, `margins.fast_d9_T9`): **472 of 490**.
- The same for the 480 certified at both p: smallest 0.00123692, median 0.2773; above 0.04161: 415; above 0.01438: 462.
- Certified margin m(F) = smallest (|centre| - radius) of the interval certificate (`r43.min_gap`): smallest 0.00123687 (Z:23238), median 0.2692; largest radius 8e-08 (`r43.max_radius`).
- Exact-weight certificate (`r44[p].gap_s`, `gap_sp`, `delta_s`, `delta_sp`) over the 970 certified (set, p): smallest gap **0.118497** (Z:20480, p = 0.003, residual; gap/delta = 3.14e+04); smallest gap/delta **2.76e+04** (Z:12573, p = 0.003, residual; gap 0.118497). Largest delta 6.14e-06.
- Largest number of detection events of a certified set (`r44[p].n_events_s`): **13** (Z:7802); of a residual (`n_events_sp`): 8 (X:13865). Distribution of the number of events over the 490: 2: 17, 3: 41, 4: 74, 5: 101, 6: 110, 7: 74, 8: 47, 9: 15, 10: 7, 11: 2, 12: 1, 13: 1.

## c. Accurate, d = 13: the 584 certified sets

Source: S4 `session4_summary.json`, `hits[*]` with `demonstrated_at_both_p` (584 sets: family A, 5 faults: 253, family D, 4 faults: 331).

- `margin_f64`: n = 584; min 0.0017, Q1 0.1749, median 0.4119, Q3 0.8240, max 1.9098.
- Margin > 0.03209 (largest 16-bit calibration difference; S1 `compare_accurate_d13/compare_summary.json`, `largest_calibration_difference.accurate_d13_T13`): **547 of 584**. Margin > 0.01403 (margin of rule 1b; `margins.accurate_d13_T13`): **572 of 584**.
  - family D: n = 331; min 0.0017, Q1 0.1891, median 0.3401, Q3 0.5907, max 1.6311; above 0.03209: 315; above 0.01403: 327.
  - family A: n = 253; min 0.0026, Q1 0.1543, median 0.5512, Q3 0.9010, max 1.9098; above 0.03209: 232; above 0.01403: 245.
- Certified margin m(F) (S4 `rule4/r43_results.json`, `items[*].r43.min_gap`): smallest 0.00173723 (X:54412), n = 584; min 0.0017, Q1 0.1749, median 0.4119, Q3 0.8240, max 1.9098; smallest |centre|/radius 341.3 (`r43_min_margin_over_radius`).
- Exact-weight certificate (P4 `r44_checkpoint.json`, `items["r44:<id>:<p>"]`; both p for all 584, 1168 items): smallest gap **0.407313** (Z:54365, p = 0.003, residual; gap/delta = 1.03e+05); smallest gap/delta **1.03e+05** (Z:54365, p = 0.003, residual). Largest number of detection events of a certified set: 8 (Z:81866); of a residual: 3.

## d. The vendor's runs as shipped

Variants (`confirm_hits.py`): `nvidia_fp64` = the vendor's module in double precision; `asshipped` = its 16-bit module with compilation; `asshipped_nocompile` = 16-bit without compilation; `runner_compile1/0` = the vendor's unmodified program with and without compilation. A flag is True when the set is a failure of that variant with PyMatching alone right (the OUTCOME); decision-by-decision differences are stored only as totals per run.

**Fast, d = 9 (S2 `confirm_hits/confirm_hits.csv`, 980 rows = 490 sets x 2 values of p; `confirm_summary.json`).**

- Outcome: confirmed as shipped at some p **490 of 490** (`hits_confirmed_as_shipped` = 490), at both p 480; all six variants True at both p for 480 sets; rows in which the variants disagree with one another: **0**.
- Decisions: `cases[*].runs[*].decisions_differing_from_my_f64` = [0] in all 12 (case, variant) entries (`fp64`, `asshipped`, `asshipped_nocompile` at both p and both bases). **All 490 sets have 16-bit decisions identical to the double-precision ones in every vendor variant.** Largest logit difference of the vendor's double precision: 1.35e-12.

**Accurate, d = 13 (S4 `confirm_nvidia/confirm_summary.json`, `confirm_hits.csv`): the first 2,000 failing sets of each basis in the order of the search (4,000 sets; all 584 certified ones are among them).**

| case | variant | decisions differing from double precision | inside the margin | outside | pipeline failures of 2,000 |
|---|---|---|---|---|---|
| accurate_d13_T13_p0.0030/X | fp64 | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0030/X | asshipped | 7 | 7 | 0 | 1998 |
| accurate_d13_T13_p0.0030/X | asshipped_nocompile | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0030/X | runner_compile1 | - | - | - | 1998 |
| accurate_d13_T13_p0.0030/X | runner_compile0 | - | - | - | 2000 |
| accurate_d13_T13_p0.0030/X | mine_f64 | - | - | - | 2000 |
| accurate_d13_T13_p0.0030/Z | fp64 | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0030/Z | asshipped | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0030/Z | asshipped_nocompile | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0030/Z | runner_compile1 | - | - | - | 2000 |
| accurate_d13_T13_p0.0030/Z | runner_compile0 | - | - | - | 2000 |
| accurate_d13_T13_p0.0030/Z | mine_f64 | - | - | - | 2000 |
| accurate_d13_T13_p0.0060/X | fp64 | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0060/X | asshipped | 7 | 7 | 0 | 1998 |
| accurate_d13_T13_p0.0060/X | asshipped_nocompile | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0060/X | runner_compile1 | - | - | - | 1998 |
| accurate_d13_T13_p0.0060/X | runner_compile0 | - | - | - | 2000 |
| accurate_d13_T13_p0.0060/X | mine_f64 | - | - | - | 2000 |
| accurate_d13_T13_p0.0060/Z | fp64 | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0060/Z | asshipped | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0060/Z | asshipped_nocompile | 0 | 0 | 0 | 2000 |
| accurate_d13_T13_p0.0060/Z | runner_compile1 | - | - | - | 2000 |
| accurate_d13_T13_p0.0060/Z | runner_compile0 | - | - | - | 2000 |
| accurate_d13_T13_p0.0060/Z | mine_f64 | - | - | - | 2000 |

- Outcome: `hits_confirmed_as_shipped` = 3998 of 4000. Sets whose variants disagree at some p: **X:96870, X:98108**. Of the 584 certified sets, 584 are in the file and all six variants are True at both p for 584.
- Decisions: the only run with differing decisions is `asshipped` (16 bits, compiled) in basis X: 7 decisions, all inside the margin (|logit| of double precision <= 0.01403, `confirm_hits.py:305-313`), the same count at both p (the network's output does not depend on p). `asshipped_nocompile` and `fp64`: 0 in both bases; basis Z: 0 in every variant. The file does not say in which rows the 7 decisions lie (per-row decisions are on Kaggle: `work/session4/ref_nvidia/accurate_d13_T13_p0.0060/X/asshipped/decisions_packed.npy`).
- What follows for the 584 certified sets: a differing decision needs a double-precision |logit| <= 0.01403, so the **572 sets with margin above 0.01403 have 16-bit decisions identical to the double-precision ones in every vendor variant**. For the other 12 (margin <= 0.01403; 6 in basis X, 6 in basis Z) identity holds in `asshipped_nocompile` and `fp64`; in `asshipped` it holds for all those of basis Z and cannot be decided locally for those of basis X: the two uncertified sets below hold at least 2 of the 7 differing decisions, so at most 5 certified sets of basis X contain one.

**The two sets X:96870 and X:98108** (S4 `confirm_nvidia/confirm_hits.csv`; `session4_summary.json`, `hits[*]`; `rule4/r43_results.json`; P4 `r44_checkpoint.json`, `items["r44:<id>:<p>"]`):

- **X:96870**: family A, 6 faults, members [1918, 2181, 2444, 2707, 3233, 4242], `margin_f64` = 0.001141, 5 detection events, residual of 2.
  - p = 0.003: mine_f64 True, nvidia_fp64 True, asshipped False, asshipped_nocompile True, runner_compile1 False, runner_compile0 True; `confirmed_as_shipped` False, `copies_agree` True.
  - p = 0.006: mine_f64 True, nvidia_fp64 True, asshipped False, asshipped_nocompile True, runner_compile1 False, runner_compile0 True; `confirmed_as_shipped` False, `copies_agree` True.
  - R4.3 (interval certificate): **not reached** (not reached: less than 3 min were left of the step's time limit (10 min) after 9768 s of certificates).
  - R4.4 (exact weights) at p = 0.003: holds = **True**; raw symptom right 26.5050 against wrong 31.0700; residual wrong 25.5735 against right 33.1921; `pre_L` = 0.
  - R4.4 (exact weights) at p = 0.006: holds = **True**; raw symptom right 22.3412 against wrong 26.2121; residual wrong 21.4101 against right 28.3327; `pre_L` = 0.
  - Verdict of the session (`per_p[*]`): p = 0.003: not demonstrated (failing: ["R4.2 (NVIDIA's module as shipped)"]; undecided: ['R4.3']); p = 0.006: not demonstrated (failing: ["R4.2 (NVIDIA's module as shipped)"]; undecided: ['R4.3']).
- **X:98108**: family A, 5 faults, members [1918, 2181, 2444, 2707, 3233], `margin_f64` = 0.001141, 4 detection events, residual of 2.
  - p = 0.003: mine_f64 True, nvidia_fp64 True, asshipped False, asshipped_nocompile True, runner_compile1 False, runner_compile0 True; `confirmed_as_shipped` False, `copies_agree` True.
  - p = 0.006: mine_f64 True, nvidia_fp64 True, asshipped False, asshipped_nocompile True, runner_compile1 False, runner_compile0 True; `confirmed_as_shipped` False, `copies_agree` True.
  - R4.3 (interval certificate): holds = **True**; smallest |centre| 0.00114101, `min_gap` 0.00113501, largest radius 1.04e-05, |centre|/radius >= 190.2; 4 decisions certified positive, 0 uncertain.
  - R4.4 (exact weights) at p = 0.003: holds = **True**; raw symptom right 22.8252 against wrong 34.7498; residual wrong 25.5735 against right 33.1921; `pre_L` = 0.
  - R4.4 (exact weights) at p = 0.006: holds = **True**; raw symptom right 19.3552 against wrong 29.1982; residual wrong 21.4101 against right 28.3327; `pre_L` = 0.
  - Verdict of the session (`per_p[*]`): p = 0.003: not demonstrated (failing: ["R4.2 (NVIDIA's module as shipped)"]; undecided: []); p = 0.006: not demonstrated (failing: ["R4.2 (NVIDIA's module as shipped)"]; undecided: []).
- Both are subsets of the exact minimum-weight path of basis X (S4a `search/s4_accurate_d13_X_paths.json`, `kept[0].mechanisms`, weight 48.5534): X:96870 True, X:98108 True.
- X:96870 is X:98108 plus mechanism 4242; both have the same smallest |logit| and the same residual events. In both, the runs WITH compilation (`asshipped`, `runner_compile1`) return the right outcome and the runs without compilation, the vendor's double precision and the audit's copy return the failure.

## e. The matcher's provable radius: W(s, right) against W_min(p)/2

Lemma used: for an exact minimum-weight matcher, W(s, right) < W_min/2 implies that it is right, because W(s, right) + W(s, wrong) >= W_min for every syndrome (two solutions of different class differ by a logical operator), with equality when s is the syndrome of a subset of a minimum-weight logical path.

**d = 9.** Stored exact minimum at p = 0.006 (Dijkstra on the matcher's graph): S2 `search_fast_d9/fast_d9_T9_multi_{X,Z}_paths.json`, `w_min` = 33.069228 (X), 33.594854 (Z); 9 edges; one path per basis.

| basis | p | family-A sets | W_right + W_wrong over them (min .. max) | min over all 490 raw symptoms | min over the residuals | 5-subsets of the path (S3 section 4) | stored W_min |
|---|---|---|---|---|---|---|---|
| X | 0.006 | 26 | 33.069228 .. 33.069228 | 33.069228 | 33.069228 | 126 sets, 33.069228 .. 33.069228 | 33.069228 |
| X | 0.003 | 26 | 39.314847 .. 39.314847 | 39.314847 | 39.314847 | 126 sets, 39.314847 .. 39.314847 | not stored |
| Z | 0.006 | 26 | 33.594854 .. 33.594854 | 33.594854 | 33.594854 | 126 sets, 33.594854 .. 33.594854 | 33.594854 |
| Z | 0.003 | 26 | 39.840645 .. 39.840645 | 39.840645 | 39.840645 | 126 sets, 39.840645 .. 39.840645 | not stored |

- At p = 0.006 the sums over the family-A sets and over the 5-subsets reproduce the stored W_min (differences: X 7.11e-15, Z 7.11e-15).
- At p = 0.003 the sums give the weight, at 0.003, of the path that is minimal at 0.006: **39.314847 (X), 39.840645 (Z)**. Every stored sum is >= W_min(0.003), so this is an UPPER bound of W_min(0.003); it equals W_min(0.003) if that path is still minimal at 0.003, which no stored number shows (the path finder ran at p = 0.006 only: `params.graph_p`). No stored raw symptom or residual gives a smaller sum.

Ratio W(s, right)/W_min(p) for every certified (set, p) (S3 `section1_results.json`, `hits[*].r44[p].W_s_right`; W_min as above: stored at 0.006, the upper bound at 0.003, so the ratios at 0.003 are LOWER bounds of the true ratios):

| basis (d = 9) | p | certified (set, p) | ratio < 0.5 | ratio >= 0.5 | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|---|---|---|---|
| X | 0.006 | 280 | 36 | 244 | 0.4415 | 0.5903 | 0.6820 | 0.7842 | 1.0718 |
| Z | 0.006 | 202 | 35 | 167 | 0.4026 | 0.5592 | 0.6391 | 0.7567 | 1.1085 |
| both | 0.006 | 482 | 71 | 411 | 0.4026 | 0.5792 | 0.6693 | 0.7773 | 1.1085 |
| X | 0.003 | 281 | 36 | 245 | 0.4419 | 0.5848 | 0.6758 | 0.7743 | 1.0250 |
| Z | 0.003 | 207 | 36 | 171 | 0.3917 | 0.5581 | 0.6354 | 0.7509 | 1.0740 |
| both | 0.003 | 488 | 72 | 416 | 0.3917 | 0.5754 | 0.6614 | 0.7623 | 1.0740 |

The logical-carrying component. In a memory experiment of basis B only the detectors of B-type checks can carry the observable, and the matcher's graph has no edge between the two types (S1 `compare_table.txt`, row `error model`: `cross-type components=0`). The stored records give the total weights and, in `r44[p].matching_s`, WHICH events are paired, but **no weight per pair**: the weight of the component alone is not stored. What is derivable: the type of every event (detector index, `circuit.py:379-409`), the number of pairs of the other type in the stored optimal pairing, and the lightest edge of the graph (S3 `section1_results.json`, `oracles.*.discretisation.min_weight`; for d = 13, S4a `session4_summary.json`, `r44.oracles.*.discretisation.min_weight`), hence an upper bound of the component.

- d = 9, p = 0.006: 77 of 482 certified sets have events of the basis type only (the component IS the whole symptom: 68 of them below 0.5); 405 also have events of the other type, for which only the upper bound W_right - (pairs of the other type) x (lightest edge, 2.5559 X / 2.5664 Z) is derivable: with it 48 of the 405 are below 0.5 (against 3 with the whole W_right). In all: **71 of 482 below 0.5 with the whole weight, 116 with the bound on the component**.
- d = 9, p = 0.003: 77 of 488 certified sets have events of the basis type only (the component IS the whole symptom: 68 of them below 0.5); 411 also have events of the other type, for which only the upper bound W_right - (pairs of the other type) x (lightest edge, 3.2487 X / 3.2591 Z) is derivable: with it 72 of the 411 are below 0.5 (against 4 with the whole W_right). In all: **72 of 488 below 0.5 with the whole weight, 140 with the bound on the component**.
- d = 9, p = 0.006: the exact weight of the basis-type component is derivable for **260 of 482** (77 with events of the basis type only, 183 by subtraction); its ratio to W_min: n = 260; min 0.3512, Q1 0.4609, median 0.4793, Q3 0.5095, max 0.5926. Classification against W_min/2: **inside 178** (exact) + 12 (by the upper bound), **outside 82** (exact), not determined 210.
- d = 9, p = 0.003: the exact weight of the basis-type component is derivable for **260 of 488** (77 with events of the basis type only, 183 by subtraction); its ratio to W_min: n = 260; min 0.3483, Q1 0.4583, median 0.4738, Q3 0.4992, max 0.5773. Classification against W_min/2: **inside 195** (exact) + 20 (by the upper bound), **outside 65** (exact), not determined 208.
- Subtraction: a stored syndrome whose events are all of one type fixes the weight of that part; the other part of any stored syndrome that shares it follows from W = W(basis type) + W(other type). Violations of this identity where both parts are known: 0.
- Sensitivity at p = 0.003 (W_min is an upper bound there): the largest ratio below 0.5 is 0.4921, so the 72 sets counted below 0.5 with the whole weight stay below for any W_min(0.003) >= 98.4 % of the value used.
- Consistency: pairs of the other type that carry the observable or mix types in the stored pairings: 0 (must be 0).
- **Z:11602 at p = 0.006**: W_right = 19.2304, W_wrong = 25.8529, W_min = 33.5949, W_min/2 = 16.7974; ratio 0.5724 (above 0.5). 2 events of Z type and 2 of X type, 1 X-type pair; lightest edge 2.5664, so the component weighs at most 16.6641: ratio at most 0.4960 (**below 0.5**).
  - exact weight of the Z-type component: not derivable from the stored records (no stored syndrome has the same Z-type or the same X-type events alone).
- **Z:11602 at p = 0.003**: W_right = 22.0051, W_wrong = 30.7106, W_min (upper bound) = 39.8406, W_min/2 = 19.9203; ratio 0.5523 (above 0.5). 2 events of Z type and 2 of X type, 1 X-type pair; lightest edge 3.2591, so the component weighs at most 18.7460: ratio at most 0.4705 (**below 0.5**).
  - exact weight of the Z-type component: not derivable from the stored records (no stored syndrome has the same Z-type or the same X-type events alone).
- The eight three-fault sets (ratio whole / bound on the component): X:1847 p=0.003 0.450 / 0.367 [inside (exact) 0.348]; X:1847 p=0.006 0.451 / 0.374 [inside (exact) 0.351]; X:2032 p=0.003 0.516 / 0.434 [inside (upper bound)]; X:2032 p=0.006 0.530 / 0.453 [inside (upper bound)]; X:3111 p=0.003 0.480 / 0.397 [inside (exact) 0.378]; X:3111 p=0.006 0.487 / 0.409 [inside (exact) 0.387]; X:10072 p=0.003 0.614 / 0.448 [inside (exact) 0.348]; X:10072 p=0.006 0.625 / 0.470 [inside (exact) 0.351]; X:10985 p=0.003 0.450 / 0.367 [inside (exact) 0.348]; X:10985 p=0.006 0.451 / 0.374 [inside (exact) 0.351]; Z:11602 p=0.003 0.552 / 0.471 [inside (upper bound)]; Z:11602 p=0.006 0.572 / 0.496 [inside (upper bound)]; Z:16744 p=0.003 0.552 / 0.471 [inside (exact) 0.391]; Z:16744 p=0.006 0.572 / 0.496 [inside (exact) 0.401]; Z:19028 p=0.003 0.629 / 0.547 [not determined]; Z:19028 p=0.006 0.663 / 0.587 [not determined].

**d = 13.** Stored exact minimum at p = 0.006: S4a `search/s4_accurate_d13_summary.json`, `path_finder.{X,Z}.w_min` = 48.553358 (X), 49.078984 (Z); 13 edges; family A used 27 (X) and 142 (Z) distinct paths of weight up to 49.1252 and 49.0791 (`kept_paths`, S4 `families.A.*.stats.largest_weight_used`).

| basis | p | family-A items in the local checkpoint | W_right + W_wrong (min .. max; distinct values) | items at the minimum | min over all items (raw) | min over the residuals | stored W_min |
|---|---|---|---|---|---|---|---|
| X | 0.006 | 3716 | 48.553358 .. 49.125229; 4 | 459 | 48.553358 | 48.553358 | 48.553358 |
| X | 0.003 | 3716 | 57.574967 .. 58.147168; 4 | 459 | 57.574967 | 57.574967 | not stored |
| Z | 0.006 | 664 | 49.078984 .. 49.079136; 3 | 32 | 49.078984 | 49.078984 | 49.078984 |
| Z | 0.003 | 664 | 58.100765 .. 58.100841; 3 | 32 | 58.100765 | 58.100765 | not stored |

- Source: P4 `r44_checkpoint.json` (10028 items = (set, p) decided in the first run of session 4; it holds both values of p for all 584 certified sets). Near-minimum paths exist, so the sums of family-A sets take several values; the MINIMUM is taken. At p = 0.006 it reproduces the stored W_min (differences: X 7.11e-15, Z 0.00e+00). At p = 0.003 the minimum, **57.574967 (X), 58.100765 (Z)**, is again an upper bound of W_min(0.003) (the lightest, at 0.003, of the paths that family A used), exact if one of them is still minimal there.

Ratio W(s, right)/W_min(p) for the 584 certified sets at both p (1168 (set, p); missing in the local checkpoint: 0):

| basis (d = 13) | p | certified (set, p) | ratio < 0.5 | ratio >= 0.5 | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|---|---|---|---|
| X | 0.006 | 300 | 300 | 0 | 0.3575 | 0.3986 | 0.3986 | 0.4934 | 0.4934 |
| Z | 0.006 | 284 | 273 | 11 | 0.3537 | 0.3918 | 0.3918 | 0.3944 | 0.6259 |
| both | 0.006 | 584 | 573 | 11 | 0.3537 | 0.3918 | 0.3986 | 0.4070 | 0.6259 |
| X | 0.003 | 300 | 300 | 0 | 0.3497 | 0.3964 | 0.3964 | 0.4763 | 0.4763 |
| Z | 0.003 | 284 | 273 | 11 | 0.3465 | 0.3787 | 0.3787 | 0.3929 | 0.6003 |
| both | 0.003 | 584 | 573 | 11 | 0.3465 | 0.3787 | 0.3964 | 0.4035 | 0.6003 |

- family D, p = 0.006: n = 331; min 0.3537, Q1 0.3918, median 0.3918, Q3 0.4934, max 0.6259; below 0.5: 320 of 331.
- family D, p = 0.003: n = 331; min 0.3465, Q1 0.3787, median 0.3787, Q3 0.4763, max 0.6003; below 0.5: 320 of 331.
- family A, p = 0.006: n = 253; min 0.3754, Q1 0.3944, median 0.3986, Q3 0.3986, max 0.4070; below 0.5: 253 of 253.
- family A, p = 0.003: n = 253; min 0.3768, Q1 0.3929, median 0.3964, Q3 0.3964, max 0.4035; below 0.5: 253 of 253.
- d = 13, p = 0.006: 437 of 584 certified sets have events of the basis type only (the component IS the whole symptom: 437 of them below 0.5); 147 also have events of the other type, for which only the upper bound W_right - (pairs of the other type) x (lightest edge, 2.5559 X / 2.5664 Z) is derivable: with it 137 of the 147 are below 0.5 (against 136 with the whole W_right). In all: **573 of 584 below 0.5 with the whole weight, 574 with the bound on the component**.
- d = 13, p = 0.003: 437 of 584 certified sets have events of the basis type only (the component IS the whole symptom: 437 of them below 0.5); 147 also have events of the other type, for which only the upper bound W_right - (pairs of the other type) x (lightest edge, 3.2487 X / 3.2591 Z) is derivable: with it 147 of the 147 are below 0.5 (against 136 with the whole W_right). In all: **573 of 584 below 0.5 with the whole weight, 584 with the bound on the component**.
- d = 13, p = 0.006: the exact weight of the basis-type component is derivable for **438 of 584** (437 with events of the basis type only, 1 by subtraction); its ratio to W_min: n = 438; min 0.3537, Q1 0.3918, median 0.3944, Q3 0.3986, max 0.4070. Classification against W_min/2: **inside 438** (exact) + 136 (by the upper bound), **outside 0** (exact), not determined 10.
- d = 13, p = 0.003: the exact weight of the basis-type component is derivable for **438 of 584** (437 with events of the basis type only, 1 by subtraction); its ratio to W_min: n = 438; min 0.3465, Q1 0.3787, median 0.3929, Q3 0.3964, max 0.4035. Classification against W_min/2: **inside 438** (exact) + 146 (by the upper bound), **outside 0** (exact), not determined 0.
- Subtraction: a stored syndrome whose events are all of one type fixes the weight of that part; the other part of any stored syndrome that shares it follows from W = W(basis type) + W(other type). Violations of this identity where both parts are known: 0.
- Sensitivity at p = 0.003: the largest ratio below 0.5 is 0.4763; the 573 sets stay below 0.5 for any W_min(0.003) >= 95.3 % of the value used.
- The sets with ratio >= 0.5 (whole weight): Z:76110 (family D, pattern Z:4451), Z:81619 (family D, pattern Z:5916), Z:81692 (family D, pattern Z:5916), Z:81753 (family D, pattern Z:5916), Z:81757 (family D, pattern Z:5916), Z:81803 (family D, pattern Z:5916), Z:81807 (family D, pattern Z:5916), Z:81836 (family D, pattern Z:5916), Z:81840 (family D, pattern Z:5916), Z:81856 (family D, pattern Z:5916), Z:81866 (family D, pattern Z:5916).
- Consistency: inconsistent pairs of the other type: 0 (must be 0). R4.4 `holds` False among these items: 0.

Every (set, p) is listed in `paper/data/radius_ratios.csv` (2138 rows).

## f. Accurate sets per pattern; fraction of path subsets that fail

Certified sets per pattern (S4 `session4_summary.json`, `hits[*]` with `demonstrated_at_both_p`; `case` = the d = 9 set of session 2 that was placed, `placement` = its translation):

| family | pattern (d = 9 set) | basis | faults | certified sets | residual weight: number of sets | placements dt (min..max) |
|---|---|---|---|---|---|---|
| D | X:6504 | X | 4 | 97 | 1: 88, 2: 9 | 0..10 |
| D | X:123 | X | 4 | 30 | 1: 30 | 1..10 |
| D | X:1622 | X | 4 | 20 | 1: 20 | 0..10 |
| D | X:419 | X | 4 | 2 | 2: 2 | 10..10 |
| D | X:899 | X | 4 | 1 | 1: 1 | 0..0 |
| D | Z:434 | Z | 4 | 109 | 1: 108, 2: 1 | 0..10 |
| D | Z:123 | Z | 4 | 44 | 1: 44 | 1..11 |
| D | Z:4778 | Z | 4 | 16 | 1: 16 | 0..9 |
| D | Z:5916 | Z | 4 | 10 | 2: 10 | 10..10 |
| D | Z:122 | Z | 4 | 1 | 1: 1 | 1..1 |
| D | Z:4451 | Z | 4 | 1 | 1: 1 | 1..1 |
| A | - | X | 5 | 150 | 1: 126, 2: 21, 3: 3 | - |
| A | - | Z | 5 | 103 | 1: 96, 2: 5, 3: 2 | - |

- Family D: **11 patterns**, 331 sets; family A: 253 sets (path subsets). Residual weight over all 584: 1: 531, 2: 48, 3: 5 (one event: 531 = 90.9 %). Per family: D 1: 309, 2: 22; A 1: 222, 2: 26, 3: 5.
- The two largest patterns: Z:434 (109 sets) and X:6504 (97 sets): 206 of the 331 family-D sets.
- Family D reached 132 + 121 of the 283 + 207 patterns (S4 `search/s4_accurate_d13_summary.json`, `families.D.*.stats.cases_reached`), 55000 + 55000 placements evaluated; failing placements 150 + 181.

Family A at d = 13, subsets of the (near-)minimum-weight logical paths (S4 `search/s4_accurate_d13_summary.json`, `bases.{X,Z}.per_family.A.by_size` and `.hits_by_size`; a hit = failing set of the double-precision copy at some p). Certification status from S4 `session4_summary.json`, `hits[*]` of family A:

| size | evaluated X | hits X | evaluated Z | hits Z | evaluated | hits | fraction | certified | not certified (a step fails) | undecided |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 6221 | 0 | 5419 | 0 | 11640 | 0 | 0.00 % | 0 | 0 | 0 |
| 4 | 14725 | 0 | 14231 | 0 | 28956 | 0 | 0.00 % | 0 | 0 | 0 |
| 5 | 29005 | 799 | 28680 | 664 | 57685 | 1463 | 2.54 % | 253 | 1 | 1209 |
| 6 | 40049 | 9711 | 41670 | 9974 | 81719 | 19685 | 24.09 % | 0 | 1 | 19684 |
| all | | | | | 180000 | 21148 | 11.75 % | 253 | 2 | 20893 |

- No subset of size 3 or 4 fails; 2.5 % of the 5-subsets and 24.1 % of the 6-subsets evaluated fail in double precision. "Undecided" = a certificate was not reached within the time limits (not refuted).

Family A at d = 9, subsets of the single minimum-weight path of each basis (9 edges) (S2 `search_fast_d9/fast_d9_T9_multi_summary.json`, `bases.{X,Z}.per_family.A.by_size`; hits and certification from S3 `section1_results.json`, `hits[*]` with `family` = "A"):

| size | evaluated X | hits X | evaluated Z | hits Z | evaluated | hits | fraction | certified at both p | at one p only |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 36 | 0 | 36 | 0 | 72 | 0 | 0.0 % | 0 | 0 |
| 3 | 84 | 0 | 84 | 0 | 168 | 0 | 0.0 % | 0 | 0 |
| 4 | 126 | 26 | 126 | 26 | 252 | 52 | 20.6 % | 52 | 0 |

- **52 of the 252 four-subsets of the two minimum-weight paths (20.6 %) are failing sets** (`per_family.A.hits` = 26 + 26); all 52 are certified at one p at least. Members inside the stored path (`fast_d9_T9_multi_{X,Z}_paths.json`, `exact_path_mechanisms`): 52 of 52.
- Sets of the other families whose members all lie on the stored path: 0.

## g. Failures of PyMatching alone that are recorded individually

The flagged lists hold only candidates that are hits, both-fail, inside the margin (and, at d = 13, the 1 % sample); a failure of PyMatching alone on a candidate outside those classes is counted in the summaries but not listed. One line per (set, p) at which PyMatching alone fails:

- d = 9 (S2 `search_fast_d9/fast_d9_T9_multi_flagged.csv`): **26 of the 27** (set, p) failures counted in `bases.*.per_p.*.pymatching_alone_failures` are listed; pipeline right in 0 of them.
- d = 13 (S4 `search/s4_accurate_d13_flagged.csv`): **9 of the 23** listed; pipeline right in 2 of them.

- d = 9, all candidates (`bases.{X,Z}.per_p`): X p = 0.003: 7 (both fail 7); X p = 0.006: 11 (both fail 10); Z p = 0.003: 2 (both fail 2); Z p = 0.006: 7 (both fail 7); in all 27 (set, p), both fail in 26, pipeline right in **1**.
- d = 13, all candidates (`bases.{X,Z}.per_p`): X p = 0.003: 7 (both fail 2); X p = 0.006: 11 (both fail 4); Z p = 0.003: 0 (both fail 0); Z p = 0.006: 5 (both fail 1); in all 23 (set, p), both fail in 7, pipeline right in **16**.

| d | basis | record | family | size | members | p | pipeline | members on a stored family-A path |
|---|---|---|---|---|---|---|---|---|
| 9 | X | 2850 | B | 4 | 1352 1369 1535 2674 | 0.006 | wrong (both fail) | 2 of 4 |
| 9 | X | 5031 | B | 4 | 587 1535 1560 2817 | 0.003 | wrong (both fail) | 1 of 4 |
| 9 | X | 5031 | B | 4 | 587 1535 1560 2817 | 0.006 | wrong (both fail) | 1 of 4 |
| 9 | X | 12806 | B | 4 | 509 1352 1376 2821 | 0.003 | wrong (both fail) | 1 of 4 |
| 9 | X | 12806 | B | 4 | 509 1352 1376 2821 | 0.006 | wrong (both fail) | 1 of 4 |
| 9 | X | 13884 | B | 4 | 585 1352 1368 1535 | 0.003 | wrong (both fail) | 2 of 4 |
| 9 | X | 13884 | B | 4 | 585 1352 1368 1535 | 0.006 | wrong (both fail) | 2 of 4 |
| 9 | X | 14670 | B | 4 | 585 1352 1382 1535 | 0.003 | wrong (both fail) | 2 of 4 |
| 9 | X | 14670 | B | 4 | 585 1352 1382 1535 | 0.006 | wrong (both fail) | 2 of 4 |
| 9 | X | 15686 | B | 4 | 509 1355 1376 2834 | 0.003 | wrong (both fail) | 0 of 4 |
| 9 | X | 15686 | B | 4 | 509 1355 1376 2834 | 0.006 | wrong (both fail) | 0 of 4 |
| 9 | X | 16790 | B | 4 | 508 509 1355 1376 | 0.003 | wrong (both fail) | 0 of 4 |
| 9 | X | 16790 | B | 4 | 508 509 1355 1376 | 0.006 | wrong (both fail) | 0 of 4 |
| 9 | X | 17180 | B | 4 | 509 1355 1376 2643 | 0.006 | wrong (both fail) | 0 of 4 |
| 9 | X | 19721 | B | 4 | 509 522 1352 1369 | 0.006 | wrong (both fail) | 1 of 4 |
| 9 | X | 22596 | B | 4 | 1552 1572 2989 4372 | 0.003 | wrong (both fail) | 0 of 4 |
| 9 | X | 22596 | B | 4 | 1552 1572 2989 4372 | 0.006 | wrong (both fail) | 0 of 4 |
| 9 | Z | 3848 | B | 4 | 90 169 1203 2084 | 0.006 | wrong (both fail) | 1 of 4 |
| 9 | Z | 7638 | B | 4 | 808 1941 2035 2088 | 0.006 | wrong (both fail) | 2 of 4 |
| 9 | Z | 9144 | B | 4 | 1014 1949 2984 2986 | 0.003 | wrong (both fail) | 0 of 4 |
| 9 | Z | 9144 | B | 4 | 1014 1949 2984 2986 | 0.006 | wrong (both fail) | 0 of 4 |
| 9 | Z | 11731 | B | 4 | 81 1604 2035 2187 | 0.006 | wrong (both fail) | 2 of 4 |
| 9 | Z | 21657 | B | 4 | 804 1196 1203 2089 | 0.003 | wrong (both fail) | 0 of 4 |
| 9 | Z | 21657 | B | 4 | 804 1196 1203 2089 | 0.006 | wrong (both fail) | 0 of 4 |
| 9 | Z | 22469 | B | 4 | 78 177 1226 2138 | 0.006 | wrong (both fail) | 1 of 4 |
| 9 | Z | 22534 | B | 4 | 1048 2084 2089 2961 | 0.006 | wrong (both fail) | 1 of 4 |
| 13 | X | 217409 | B | 6 | 7062 7075 7307 7547 10048 10071 | 0.003 | wrong (both fail) | at most 1 of 6 |
| 13 | X | 217409 | B | 6 | 7062 7075 7307 7547 10048 10071 | 0.006 | wrong (both fail) | at most 1 of 6 |
| 13 | X | 219064 | B | 6 | 8205 9054 9074 9294 9538 12018 | 0.006 | wrong (both fail) | at most 2 of 6 |
| 13 | X | 222308 | B | 6 | 23538 23551 23792 25412 26307 26524 | 0.003 | wrong (both fail) | at most 1 of 6 |
| 13 | X | 222308 | B | 6 | 23538 23551 23792 25412 26307 26524 | 0.006 | wrong (both fail) | at most 1 of 6 |
| 13 | X | 234121 | B | 6 | 7062 7075 7302 7575 10048 10071 | 0.003 | right | at most 2 of 6 |
| 13 | X | 234121 | B | 6 | 7062 7075 7302 7575 10048 10071 | 0.006 | right | at most 2 of 6 |
| 13 | X | 246893 | B | 6 | 10336 11903 12558 12578 12798 13042 | 0.006 | wrong (both fail) | at most 0 of 6 |
| 13 | Z | 200334 | B | 6 | 4145 4493 4562 4636 4922 4990 | 0.006 | wrong (both fail) | at most 5 of 6 |

- d = 9 by (size, family): 4 faults/B: 26; subsets of the family-A path: 0 of 26 lines (0 distinct sets of 17).
- d = 13 by (size, family): 6 faults/B: 9; subsets of one of the stored paths (S4a `search/s4_accurate_d13_{X,Z}_paths.json`, `kept[*].mechanisms`; the last column gives the largest overlap with one path): 0 of 9 lines.
- Smallest size listed: d = 9: 4 faults; d = 13: 6 faults.
- The same lines: `paper/data/pm_alone_failures.csv`. In S3 the PyMatching side of section 4 also certifies that all 252 five-subsets of the two d = 9 paths are failures of PyMatching alone at both p (`n_pymatching_sets_certified_at_both_p` = 252).

## h. Data files for the floor and for the sampled rates

- `paper/data/floor.csv`: 61 rows, k = 0..60, p = 10^(-5 + 3k/60). F_X, F_Z = exp of S3 `section4_results.json`, `grid_values.rows[*].per_basis.{X,Z}.log_F_pipe` (natural logarithm, `rate_sums.py:7-9`); n_X, n_Z = `n_pipe`, the sets counted at that value (certified with the matcher of that p; universe 296 + 219). The last four columns are the PyMatching side of the same rows (`log_F_PM`, `n_pm`: the 5-subsets of the family-A paths).
- Examples: p = 1e-5: F_X = 3.769e-16, F_Z = 1.251e-16 (n = 294, 219); p = 1e-4: F_X = 2.485e-13, F_Z = 8.616e-14; p = 1e-3: F_X = 3.749e-12, F_Z = 1.729e-12; p = 1e-2: F_X = 8.059e-28, F_Z = 6.161e-28 (n = 283, 213). Largest F_X + F_Z on the grid: 7.511e-12 at p = 0.000631.
- `paper/data/pm_sampled.csv`: PyMatching alone, d = 9, sampled (S3 `section4_results.json`, `ler_information.per_basis.{X,Z}.rows` and `.fit`): X: p = 0.006: 29515/1000000, p = 0.004: 4843/1000000, p = 0.003: 1258/1000000; Z: p = 0.006: 29329/1000000, p = 0.004: 4962/1000000, p = 0.003: 1262/1000000.
- Free power-law fit rate = A p^k of the three points: X k = **4.5460**, A = 3.7601e+08; Z k = **4.5283**, A = 3.4355e+08. Fixed exponent 5: A = 4.5296e+09 (X), 4.5616e+09 (Z), relative residuals -16.2 %, +4.4 %, +14.3 % (X), -17.3 %, +6.2 %, +13.9 % (Z).
- Free fit of basis X extrapolated: 6.999e-15 at p = 1e-5 and 2.461e-10 at p = 1e-4, against the floor F_X = 3.769e-16 and 2.485e-13.

## i. Session 1: logical errors on the test shots

S1 `compare_fast_d9/compare_table.txt` and `compare_accurate_d13/compare_table.txt`: rows `PyMatching alone (test shots)` (`logical errors=`) and `my post-processing + matcher on NVIDIA's decisions` (`pipeline logical errors=`), per variant of the vendor's module.

| model | p | basis | test shots | PyMatching alone | pipeline `asshipped` (16 bits, compiled) | `asshipped_nocompile` | `fp32` | `fp64` |
|---|---|---|---|---|---|---|---|---|
| fast | 0.006 | X | 10000 | 319 | 275 | 275 | 275 | 275 |
| fast | 0.006 | Z | 10000 | 288 | 252 | 253 | 253 | 253 |
| fast | 0.003 | X | 10000 | 14 | 12 | 12 | 12 | 12 |
| fast | 0.003 | Z | 10000 | 11 | 16 | 16 | 16 | 16 |
| accurate | 0.006 | X | 2550 | 59 | 46 | 46 | 46 | 46 |
| accurate | 0.006 | Z | 2550 | 48 | 38 | 38 | 38 | 38 |
| accurate | 0.003 | X | 2550 | 1 | 0 | 0 | 0 | 0 |
| accurate | 0.003 | Z | 2550 | 0 | 0 | 0 | 0 | 0 |

- accurate, p = 0.006, both bases (5100 shots): PyMatching alone **107**; pipeline 84 (`asshipped`), 84 (`asshipped_nocompile`), 84 (`fp64`).
- accurate, p = 0.003, both bases (5100 shots): PyMatching alone **1**; pipeline 0 (`asshipped`), 0 (`asshipped_nocompile`), 0 (`fp64`).
- fast, p = 0.006, both bases (20000 shots): PyMatching alone **607**; pipeline 527 (`asshipped`), 528 (`asshipped_nocompile`), 528 (`fp64`).
- fast, p = 0.003, both bases (20000 shots): PyMatching alone **25**; pipeline 28 (`asshipped`), 28 (`asshipped_nocompile`), 28 (`fp64`).

## Session 5, part A (2026-11-21)

The numbers of part A of session 5 are in `session5a_numbers.md` and `guarantee_table.csv`, written by
`make_session5a_numbers.py` from `kaggle/resultados/2026-11-21_175034_sesion5a/ideaA_results_small/work/session5a`.
They replace the earlier statements about the matcher's guarantee (573 of 584 at p = 0.006 was with whole-graph weights).
