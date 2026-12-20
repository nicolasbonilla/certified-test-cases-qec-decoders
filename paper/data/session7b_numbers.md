# Session 7, part B: the numbers, counted again from the raw files

Source: `kaggle/resultados/2026-11-26_152851_sesion7b/ideaA_results_small`. Exit code 21; plan SHA-256 pinned `a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac`; code hash `544e8549b1b143e878224e482199fe90fc5bfbc518f8283fc9e3daecc54aed20`; NVIDIA's commit `12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`; outcome of R4.2: ran.

## NVIDIA's code on the hits of part A, by family (p = 0.006)

| family | hits of part A | sent | reproduced by the code as shipped | all of its runs and both copies agree | of seven faults | of eight faults |
|---|---|---|---|---|---|---|
| P21-CTRL | 0 | 0 | 0 | 0 | 0 | 0 |
| P21-E1 | 0 | 0 | 0 | 0 | 0 | 0 |
| P21-E2 | 41 | 41 | 41 | 41 | 0 | 41 |
| P21-T | 25 | 25 | 25 | 25 | 6 | 19 |

Runs of NVIDIA's code per hit (each must return the failure): asshipped, asshipped_nocompile, runner_compile0, runner_compile1, nvidia_fp64.
Hard checks failed: []; errors: []; incomplete: []; flags: [].
r42_outcome.json: {"comparison_exit_code": 30, "dump_exit_code": 0, "hits_confirmed_as_shipped": 66, "hits_examined": 66, "list_digest": "eb810b37a6410525663c658e4e41c78bfda751c15678d56d53da3497685cb3a3", "meaning": "(a) 'ran': every case of the dump is complete and the comparison ended with 30 or 0; (b) 'a hard check failed': a defect, everything stops; (c) 'not decided': anything else -- R4.2 is then not decided for EVERY hit, and the sets stay at 'the two proofs' (PLAN_SESION_7.md section 4)", "outcome": "ran", "p": 0.006, "part": "B", "prepared": true, "reasons": [], "rows_reserved": 2560, "utc": "2026-11-2.
Margin of rule 1b used: 0.014380839148401492. Versions: {"machine": "x86_64", "mpmath": "1.3.0", "numpy": "2.1.3", "platform": "Linux-6.18.55+-x86_64-with-glibc2.39", "pymatching": "2.4.0", "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]", "stim": "1.16.0"}.

## Rule 3 (Fast model)

Prior (after part A) 493513 + part B 2630 = **496143** (guard 496,708; cap 500,000). By use: {"confirm_hits_my_copy": 66, "nvidia_rows": 2560, "nvidia_warmup_rows": 4}.
Counted after being made: {"any": false, "record": null, "rows_counted_after_being_made": 0, "rows_that_could_not_be_counted": 0}. Left under the cap: 3857, of which the two reserves of the plan of session 6 are [2692, 600].

## The session's own totals

- exit_code: 21
- hits_certified_at_p0.006: 66
- hits_with_the_two_proofs: 66
- not_decided: []
- reported_apart_r42_does_not_hold: []
- minutes: "6 of 540"

## Consistency of this recount

Problems found: none.
