# Idea A (P6), session 3 on Kaggle: result (coordinator, 2026-11-19)

> **Correction, 2026-11-21 (see `21_decision_y_correccion_2026-11-21.md`, section 3).** Sentences below that say "PyMatching alone corrects every set of up to N faults", or that derive a loss of correction radius relative to PyMatching from it, are NOT established and must not be repeated: the searches contain 4-fault sets (d = 9) and 6-fault sets (d = 13) on which PyMatching alone fails. What is established: each case has fewer faults than half the distance, and on each case PyMatching alone is right.

Source of every number: `kaggle/resultados/2026-11-19_211645_sesion3/ideaA_results_small/` (`STATUS.txt`,
`SESSION3_SUMMARY.txt`, `work/session3/session3_summary.json`, `section1_results.json`, `transfer_results.json`,
`section4_results.json`), downloaded with step 6 of `kaggle/PASOS_KAGGLE_S3.md`. Nothing was recomputed on the laptop.

## What ran

- Notebook `KAGGLE_ACCOUNT/ideaa-session-3`, version 2 (version 1 stopped at step 01 on three self-check defects and a
  wrongly refused gmpy2; fixed, `reports/12_session3_implementation_notes.md` "Round 4"). Private datasets and notebook,
  checked before each push. Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, gmpy2 2.2.1 (MPFR 4.2.1). 27.5 minutes.
  Cost 0 EUR.
- Rules SHA-256 `e93c4866...58245a` (accepted); plan SHA-256 `26a42827...68d6fb` (PLAN_SESION_3.md with the seven
  precisions of 2026-11-19, all written before anything ran). Self-checks: 110 passed, 0 failed.
- Exit 21: "AT LEAST ONE CONDITION OF RULE 5 HOLDS". Rule-3 ledgers: Fast 131,291 of 500,000; Accurate 48.

## Rule 4: demonstrated cases (section 1; Fast, d = 9, T = 9)

- **All 490 hits of session 2 are demonstrated at some p** (3 faults: 8, all at both p; 4 faults: 482; 480 at both p).
  The 10 hits that are hits at one p only fail, at the other p, R4.2, R4.4 and the re-evaluation together, as in
  session 2.
- R4.3 (rounding): rigorous interval certificate with tanh enclosed by MPFR with directed rounding, the three GELU
  facts proven by interval arithmetic; certified 490 of 490. Largest radius 8e-8; smallest |centre|/radius 2.84e4.
  The 1e-13 version (information) agrees on all 490.
- R4.4 (tie-breaking): exact class weights by dynamic programming, delta derived from PyMatching 2.4.0's source,
  holds on every demonstrated (hit, p). R4.2: NVIDIA's unmodified code as shipped (session 2, 980 of 980 rows).
- The eight 3-fault cases (X:1847, X:2032, X:3111, X:10072, X:10985, Z:11602, Z:16744, Z:19028) are demonstrated at
  p = 0.006 and 0.003: at d = 9 NVIDIA's released Fast pre-decoder followed by PyMatching does not correct every set of
  3 faults, while PyMatching alone corrects every set of up to 4.

## Sections 2-3: transfer to d' = 11 and 13

- 48 cases selected (8 with 3 faults, the first 40 with 4 faults), all 48 images possible at both d'.
- **Fast, d = 11: 11 demonstrated cases** (all 4-fault images; X:61, X:71, X:91, X:92, X:95, X:112, X:113, X:114, Z:61,
  Z:71, Z:91), each at both p, R4.3 and R4.4 holding, and confirmed by NVIDIA's module as shipped (11 of 11).
- **Fast, d = 13: 1 demonstrated case** (the image of X:95, 4 faults), at both p, confirmed by NVIDIA's module as
  shipped (1 of 1). At d = 13 PyMatching alone corrects every set of up to 6 faults.
- None of the eight 3-fault cases is a hit at d = 11 or 13.
- **Accurate, d = 13: no hit** among the 48 images (rule 5(a): no).

## Rule 5, as pre-declared

- **5(a) no**: no demonstrated case in the Accurate model.
- **5(c) no** as written in the plan (a 3-fault case demonstrated at d = 9, 11 and 13): d = 9 yes, d = 11 no, d = 13 no.
  Information that the plan did not make a condition: 4-fault cases are demonstrated at d = 11 (11) and d = 13 (1), so
  the Fast pipeline's guaranteed correction radius is at most 2 at d = 9 and at most 3 at d = 11 and 13, while
  PyMatching's is 4, 5 and 6. The gap does not close as d grows; it grows from 2 to 3. This is not 5(c) and must not
  be presented as 5(c).
- **5(b) YES** as defined in the plan: p* = 0.01 (the top of the grid), F_pipe >= F_PM at all 61 grid values, every
  value decided, every counted set certified at that value. At p = 1e-4: log F_pipe = -28.73, log F_PM = -38.84.

## What 5(b) means, and what it does not (read before any write-up)

- Both sides are LOWER BOUNDS made of explicit certified fault sets. The PyMatching side holds only the 126 5-subsets
  of the one minimum-weight logical path that family A found per basis (every translation in time was "not
  possible"); the true number of weight-5 failing sets of PyMatching is far larger. So F_PM is a severe undercount of
  PyMatching's logical error rate: at p = 0.006, F_PM is about e^-46 while PyMatching's sampled logical error rate is
  about 3e-2.
- Hence 5(b) does NOT show that the pipeline makes more logical errors than PyMatching at p > 1e-4. Against
  PyMatching's sampled rate extrapolated with the fit A p^5 (A = 4.5e9), the pipeline's certified lower bound F_pipe
  (about 3.3e-13 at p = 1e-4, 5e-16 at 1e-5) exceeds it only near p = 1e-5 and below (an extrapolation, not a
  measurement; the free-exponent fit puts it lower).
- What it does show rigorously: the pipeline's logical error rate contains a certified term that scales as p^3 (the
  3-fault sets), PyMatching's leading term scales as p^5; so below some physical error rate the released Fast pipeline
  must be worse than PyMatching alone, whatever it does at p ~ 1e-3.
- The pre-declared rule is met and stays met; any text must state 5(b) with these limits, and must not claim a loss
  at realistic error rates.

## What this is

Explicit, rigorously certified fault sets (interval arithmetic with correctly rounded tanh; exact matching with a
bound for PyMatching's integer weights; NVIDIA's own unmodified code in its shipped 16-bit arithmetic) on which the
open-weight NVIDIA "Ising" Fast pre-decoder followed by PyMatching returns the wrong logical outcome while PyMatching
alone returns the right one: 3 faults at d = 9, 4 faults at d = 11 and at d = 13. The Accurate model showed no case
on the 48 images tested (no search of its own was run).

## Next (rules, "Lo que hace el autor"; decision date 2026-11-29)

- The author decides: warn NVIDIA before any publication; an expert reader.
- Rule 7 before any write-up: a fresh check that no other group or NVIDIA has published such a check, and full-text
  reading of arXiv:2609.04557, 2607.28422, 2608.02030, 2611.18476, 2611.16271, 2610.26785, 2604.12841, 2208.01178.
- Nothing is public; the weight files stay private.
