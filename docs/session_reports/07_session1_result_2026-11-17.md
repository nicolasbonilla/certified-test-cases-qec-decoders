# Idea A (P6), session 1 on Kaggle: result (coordinator, 2026-11-17)

Source of every number below: `kaggle/resultados/2026-11-17_154931/ideaA_results_small/` (`STATUS.txt`,
`SESSION1_SUMMARY.txt`, `work/session1/compare_*/compare_table.txt`), downloaded on 2026-11-17 with step 7 of
`kaggle/PASOS_KAGGLE.md`. Nothing below was recomputed on the laptop. The large outputs (about 7 GB) stay in the
private notebook output on Kaggle.

## What ran

- Private notebook `KAGGLE_ACCOUNT/ideaa-session-1`, version 1, pushed 2026-11-16 17:44 (local). Tesla T4 (CUDA compute
  capability 7.5), Python 3.13.16, PyTorch 2.11.0+cu130. 122.5 minutes of the 540 allowed. Cost: 0 EUR.
- Rules file as accepted: SHA-256 `e93c4866...58245a` (the value computed on the laptop before the upload); block
  "Segundo cambio" without its last line: SHA-256 `96c26cf3...2411d`, identical to the value pinned in the code.
- Session status: `SESSION FINISHED WITH FLAGS`, exit code 3 (all steps ran; both models passed rule 1; flags are
  information). Every step ended with exit code 0 or 3 (3 = passed with flags).

## Stop rules

| | Fast model, d = 9 | Accurate model, d = 13 |
|---|---|---|
| Rule 1a (exact copy, double precision) | PASS: 40,000 shots identical (10,000 required) | PASS: 10,200 shots identical (10,000 required) |
| Rule 1b (NVIDIA's 16-bit arithmetic on the GPU, both modes) | PASS | PASS |
| Margin of rule 1b (2 x largest calibration difference near the threshold) | 0.01438 | 0.01403 |
| Largest calibration difference over all decisions (hard limit 0.5) | 0.0416 | 0.0321 |
| Decisions inside the margin (cap: 1 per 10,000) | 3,494 of 83,880,000 (cap 8,388) | 1,947 of 65,371,800 (cap 6,537) |
| Shots with at least one decision inside the margin | 3,190 of 40,000 | 1,665 of 10,200 |
| Decisions per shot (as declared in the rules) | 2,097 (+81 cells read without effect) | 6,409 (+169 cells read without effect) |
| Rule 2 (zero syndrome: no correction) | PASS | PASS |
| Differences at cells read without effect (reported; do not count) | 18 | 6 |
| Logical errors on the test shots: pipeline / PyMatching alone | 556 / 632 | 84 / 108 |

In double precision the logits of NVIDIA's network and of the independent copy agree to about 1e-12 (auxiliary shots;
tolerance 1e-6).

## Single-fault scan (Fast model, d = 9, T = 9)

- Zero syndrome: no decision equal to 1; largest decision logit -4.70 (basis X) and -4.75 (basis Z).
- 11,899 mechanisms in basis X and 11,898 in basis Z (23,797 in all), each at p = 0.003 and p = 0.006:
  PyMatching alone fails on 0, the pipeline fails on 0, the pipeline fails where PyMatching alone succeeds on **0**.
- Mechanisms with a decision inside the margin: 2 (X) and 4 (Z). Two-path check on a sample of 500 per basis.
- So no single fault makes the network plus the classical decoder fail where the classical decoder alone succeeds.
  This answers weight 1 only. Weights 2 to 4 (below half the distance at d = 9) and the Accurate model at d = 13 are
  not searched yet.

## Limits to state in any write-up

1. Whether NVIDIA's unmodified program really generated optimised code cannot be checked from outside. Its own log
   says it calls `torch.compile`; in the run observed by the session the module is wrapped by `torch.compile` after
   the warm-up call (confirmed in every case), but PyTorch's own counters show a compiled graph in one case per model
   (p = 0.006, basis X) and none in the others. The rules treat this as information, and the report must say it.
2. The d = 3 runs are code exercises below the receptive field of the model, not results.
3. The logical-error counts above come from 10,000 shots per basis and rate (2,550 for the Accurate model); they are
   not a benchmark and carry their sampling error.
4. One Kaggle licence name had to be changed when the code dataset was created (`copyright-authors` refused, `other`
   used); it has no effect on what ran.

## What follows from the pre-declared rules

- Rule 1 and rule 2 are met for both models, so the search may go on in either model (rule 1, last item).
- Rule 3 caps the search at 500,000 candidates per model. At the measured 0.038 s per candidate for the Fast model
  (one at a time, double precision), 500,000 candidates take about 5.2 hours of a T4; the Accurate model at 0.204 s
  per shot would need batching to fit a session.
- Decision date of the probe: 2026-11-29. Weekly GPU quota: 30 hours, about 2 used; refresh 2026-11-21.
- Not done yet: the design of the search at weight 2 and above (which candidates, in which order, with which proof
  of a case that does not depend on rounding or on the matcher's tie-breaking: rule 4).
