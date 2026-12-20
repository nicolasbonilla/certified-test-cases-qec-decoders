# Measurement F: result (2026-11-26)

Plan: `PLAN_MEDIDA_F.md`, second text, SHA-256 `1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03`
(equal to the hash pinned in the code and printed by the run). Run: private Kaggle notebook
`KAGGLE_ACCOUNT/ideaa-measure-f`, version 1, one Tesla T4, started 2026-11-25 22:42 (laptop time), 468.9 minutes,
**exit code 14** (the measurement finished; at least one value of p was cut by the clock). Code hash of `src/` and
`vm/`: `544e8549…aed20`, the one of the self-checks and of session 7. Flags: none. Numbers as planned: yes. The
one run that the plan foresees; nothing is resumed or repeated. Raw results:
`kaggle/resultados/2026-11-26_145359_medidaF/ideaA_results_small/`. My own recount from the 277 stored blocks:
`paper/data/make_measure_f_numbers.py` → `paper/data/measure_f_numbers.md`, `measure_f_rates.csv`
("Problems found: none": sums, seeds, sign tests, intervals and sentences all reproduced).

**This is a separate study.** It was decided and planned on 2026-11-25, after all the results of sessions 1 to 6
were seen and because of them; it is not a stage of the audit, was not foreseen by `REGLAS_DE_PARADA.md`, has its
own ledger, and adds no candidate to the searches. Gate: `reports/44` (run only with conditions).

## 1. What was measured

d = T = 9, Fast model, bases X and Z, the audit's circuits, at p = 0.003, 0.002, 0.0015 and 0.001. On the same
sampled shots: logical errors of the pipeline (pre-decoder, then PyMatching) and of PyMatching alone. Pre-decoder
evaluated by the single-precision port of my copy on the graphics card; every discordant shot, and a hash-fixed
1-in-10 sample of the concordant shots with a decision inside the margin of rule 1b, re-evaluated in double
precision by my copy.

## 2. Result (two bases together; the sign test rejects below 0.05 / 4 = 0.0125)

| p | shots made (planned) | pipeline | matcher | n10 | n01 | n11 | sign test | ratio | conditional 95 % interval | sentence |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.003 | 1,900,000 (2,000,000) | 2,347 | 2,368 | 1,654 | 1,675 | 693 | 0.73 | 0.99 | 0.94 to 1.04 | F.03 not significant |
| 0.002 | 3,600,000 (6,000,000) | 729 | 658 | 572 | 501 | 157 | 0.033 | 1.11 | 1.01 to 1.22 | F.03 not significant |
| 0.0015 | 6,600,000 (12,000,000) | 387 | 276 | 322 | 211 | 65 | 1.7e-06 | 1.40 | 1.22 to 1.61 | **F.01 more** |
| 0.001 | 15,600,000 (40,000,000) | 181 | 88 | 161 | 68 | 20 | 7.1e-10 | 2.06 | 1.62 to 2.60 | **F.01 more** |

(n10: pipeline wrong only; n01: matcher wrong only; n11: both wrong.)

The sentences, as the plan fixed them and the run printed them:

- F.03: at p = 0.003, the difference is not significant at this sample size: 2347 against 2368 in 1900000 shots.
- F.03: at p = 0.002, the difference is not significant at this sample size: 729 against 658 in 3600000 shots
  (p-value 0.033, above the level 0.0125).
- **F.01: at p = 0.0015, d = 9, the Fast pipeline made more logical errors than PyMatching alone on the same
  shots: 387 against 276 in 6600000 shots; ratio 1.4 (95 % conditional interval 1.22 to 1.61).**
- **F.01: at p = 0.001, d = 9, the Fast pipeline made more logical errors than PyMatching alone on the same
  shots: 181 against 88 in 15600000 shots; ratio 2.06 (95 % conditional interval 1.62 to 2.6).**
- F.04, for all four p: cut by its time limit, given with the shots made (table).
- F.05 does not apply: at p = 0.002 the pipeline has more discordant errors than the matcher (572 against 501),
  so the pattern "more at the lower p, fewer or as many at the higher ones" does not hold. No crossing is stated.

The three pairs of discordant counts (final; the screen's alone; final plus what the sample implies) are equal at
every p: no outcome changed in double precision.

Rates with exact 95 % intervals: pipeline 1.235e-3, 2.03e-4, 5.86e-5, 1.16e-5; matcher 1.246e-3, 1.83e-4,
4.18e-5, 5.64e-6 (intervals in `measure_f_numbers.md`). Per basis the direction is the same at p = 0.0015 and
0.001 (X: 148/111 and 69/30; Z: 174/100 and 92/38); the tests per basis are descriptive only.

## 3. The screen against double precision

Port check at d = 9: passed (800 inputs; largest difference of a logit 4.6e-05). Stop rule 2: no correction on
the zero syndrome. Double-precision passes of the measurement: 24,866 — all 5,164 discordant shots and 19,702
sampled concordant in-margin shots (of 198,081); **outcomes changed: 0**; largest difference of a logit 5.2e-05;
decisions differing outside the margin 0, inside the margin 2 (two shots at p = 0.001, basis Z; outcome
unchanged). That the screen did not hide a discordant shot rests on this sample and this agreement, not on a
proof.

## 4. The ledger of the measurement (never added to the ledger of rule 3)

Screened shots 27,700,000 of the cap 60,000,000; double-precision passes 25,668 of the cap 400,000 (24,866 of the
measurement, 800 of the port check, 2 of stop rule 2); 802 screen passes apart. The ledger of rule 3 was not
read or written.

## 5. What must be said with the result, and what may not be said

Said with it (plan sections 2, 4 and 6):

- the counts are those of my copy (double precision on the discordant shots, single precision elsewhere), not of
  the vendor's 16-bit runner; rule 1 compared the two at p = 0.006 and 0.003 only;
- three of the four values of p lie below the vendor's tables, which stop at p = 0.003;
- the ratio's interval is conditional on the number of discordant shots and on n11; the intervals of the two
  rates assume a number of shots fixed in advance and are nominal to that extent (every p was cut by the clock; a
  cut depends on the clock and on the number of passes waiting, never on which decoder erred; the sign test stays
  exact);
- the 20,000 shots of rule 1 are not pooled with these;
- it was not part of the rules written in advance (to be said wherever a result is given, the abstract included);
  own section in the paper, headed as a separate measurement decided on 2026-11-25 after and because of the
  audit's results, with the plan's digest; the two ledgers side by side, never added;
- the two facts of plan section 6: (a) the gate was not kept in time (the self-check notebook ran, with random
  networks only, before the reader's text existed); (b) those self-checks had sampled the real circuits with the
  first text's seeds, so the seed base was changed and no shot of the measurement had been drawn before.

Not said: anything about other distances, models, noise models or the vendor's deployed arithmetic; that the
certified failing sets cause the difference; any extrapolation in p or d, any crossing point, any fitted curve;
that it meets, decides or redefines criterion (b) of rule 5; that it is a stage of the audit; that every forward
pass of the Fast network was counted against the cap; anything drawn from a single shot; that a number published
by the vendor is contradicted. No other sampled measurement is added to the paper after this one.

## 6. Consequences for the paper

- `sec:rates` is written from the sentences above, under those conditions.
- Sentences of the present draft that the result makes too strong, to be reworded: "the finding is therefore not
  evidence of a loss at present error rates" (abstract), "They are not a comparison of logical error rates"
  (introduction; it stays, limited to the certified sets), "They do not show that the pipelines are worse than the
  matcher at realistic error rates" (discussion), and the conclusion's last sentence. What may be said: at the
  vendor's benchmark values the difference is not significant in this sample at d = 9 (p = 0.003), and at the two
  lowest values measured, below the vendor's tables, the Fast pipeline made more logical errors than PyMatching
  alone, in our copy, at d = 9 only.
- The appendix sentence "every forward pass of the network was counted" is limited to the stages of the audit,
  and the count of this measurement is given beside the budget, not added.
