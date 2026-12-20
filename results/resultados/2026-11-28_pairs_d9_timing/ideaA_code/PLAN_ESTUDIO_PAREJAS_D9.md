# Plan of a separate study: every pair of mechanisms at d = 9 (Fast model)

Written on 2026-11-28, before any code of this study was written or run and before any of its pairs was evaluated.

**This plan is written AFTER all results of the audit (sessions 1 to 7) and of measurements F and G were seen.**
It was decided by the author for one reason: to make the smallest failing weight of the Fast pipeline at d = 9
exact. The audit certified three-fault failing sets at d = 9 and evaluated every single mechanism (none fails),
but only 55,316 two-fault candidates; the weight "three" at d = 9 is therefore an upper bound. If no pair of
mechanisms is a failing set, the smallest failing weight at d = 9 is exactly three.

**This study is NOT a stage of the audit.** It was not foreseen by `REGLAS_DE_PARADA.md` and is not part of the
rules written in advance. It does NOT raise, use or touch the cap of rule 3: it has its own ledger, given beside the
audit's ledgers and never added to them. It adds no candidate to the audit's searches.

Rules file: `REGLAS_DE_PARADA.md` (unchanged). The programs of this study pin the SHA-256 of this file and refuse to
start if it differs.

## 1. What is evaluated

- Distance d = 9, T = 9 rounds, the Fast model (weight file
  `ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors`, SHA-256 `22db7ad2…0a05`), bases X and Z, the
  audit's circuits at p = 0.006 and p = 0.003 (circuit SHA-256 pinned to those of session 1's single-fault scan).
- The mechanisms are those of the undecomposed detector error model at p = 0.006, the index of a mechanism being
  its position in that model (the audit's convention); the set of symptoms must be the same at p = 0.003. Numbers
  of mechanisms: X 11,899; Z 11,898 (pinned; a different number stops the study before any pass).
- **Candidates: every unordered pair {i, j} of distinct mechanisms of one basis.** X: 70,787,151 pairs; Z:
  70,775,253 pairs; 141,562,404 in all. The syndrome of a pair is the sum modulo 2 of the two syndromes and its
  logical flip the sum of the two flips (Sec. "Fault sets and failing sets" of the paper).
- **Fixed deterministic order.** Within a basis, pairs are ordered lexicographically by (i, j) with i < j; the rank
  of (i, j) among n mechanisms is r = i(2n - i - 1)/2 + (j - i - 1). The ranks are cut into blocks of 250,000
  consecutive ranks (the last block of a basis is shorter): 284 blocks for X, 284 for Z. The blocks are taken in
  the order X block 0, 1, …, 283, then Z block 0, 1, …, 283.
- **Each pair is evaluated once by the screen**, at both values of p: the network does not depend on p, so one
  pass of the screen per pair; the matcher is run on the syndrome and on the residual at each p. The screen is the
  audit's single-precision port of my copy on the graphics card (`src/screen_torch.py`, unchanged), the matcher
  the audit's PyMatching construction (`src/pipeline.py`, unchanged).
- **Failing set** (paper's definition): at p, the pipeline is wrong and PyMatching alone is right.

## 2. Re-evaluation in double precision

Re-evaluated in double precision by my copy (`f_reeval.reevaluate`, i.e. `pipeline.run_network(..., mode="f64")`,
unchanged), with the matcher at both p:

1. every pair that the screen marks as failing at p = 0.006 or at p = 0.003;
2. every pair with a decision inside the margin of rule 1 (|screen logit| <= 0.014380839148401492, the margin of
   the Fast model measured in session 1; inclusive);
3. a 1 % sample fixed by a hash: the pair {i, j} of basis b is in the sample when the first 8 bytes (big-endian)
   of SHA-256 of the text `b:i,j` (i < j, decimal) are below floor(2^64 / 100) (the audit's sample text).

Every re-evaluated pair is compared with the screen with the audit's limits (largest difference of a decision
logit 1e-3 near the threshold, |logit| < 1, and 1e-2 over all decisions; a decision that differs while its screen
logit lies outside the margin; a screen logit that is not finite). Its outcome is the one in double precision.
A pair that is not re-evaluated keeps the screen's outcome, which is then "not failing".

**Every pair that fails in double precision (at either p) goes to the two proofs:** the interval enclosure of the
whole network (`src/certify_interval.py`) and the exact minimum weights of the two logical classes
(`src/exact_matching.py`), as session 6 does them (`s6_rule4.run_r43`, `run_r44`), in a later notebook of this
study, counted in this study's ledger. They are reported whatever they give.

**The vendor's code is NOT run in this study.** The author's condition on NVIDIA's code was lifted only for
measurement G. If a failing pair is found, its confirmation by the vendor's code needs the author's separate yes.

## 3. The ledger of this study

Its own ledger counts EVERY network pass, written before the pass is made: the screen (the pairs, stop rule 2,
the port check, the self-check, any pass made again after an interruption), double precision (the same uses), and
the interval passes of the proofs. It is given beside the audit's ledgers and never added to them. The short
timing run (section 5) is counted in it. A block of pairs is recorded only when its screening and all its
double-precision passes are finished; then a checkpoint is written. A pair counts as evaluated only in the block
whose record is written. If a notebook is cut inside a block, the passes made are in the ledger as "interrupted,
not recorded", the block is not recorded, and the next notebook makes that block again from its first pair; no
pair of a recorded block is evaluated again, and no pair is skipped (the next block is always the first one of the
fixed order that has no record).

## 4. Stop rules

- A disagreement between the screen and double precision outside the margin, or a limit of section 2 exceeded,
  or a screen logit that is not finite: the study stops (as in the audit). It is not resumed without the author.
- Stop rule 2: a correction on the zero syndrome (my copy or the screen), checked at the start of every notebook.
- The port check at the start of every notebook (128 pairs per basis, spread evenly over the ranks, screen against
  double precision with the limits of section 2) fails: the study stops.
- A defect (a pin differs, the rows of two evaluations do not correspond, counts do not add up): the study stops.
- A checkpoint is written after each block.

## 5. Where it runs, and how much

- Kaggle, private notebooks, accelerator T4 (one card), at most 9 hours each (`--timeout 32400`); the code in a new
  private dataset of this study; the weight file read in place from the existing private weights dataset, never
  copied into any output.
- First a SHORT timing run (at most 20 minutes of T4, blocks X 0 and Z 0 of the fixed order), counted in the
  ledger; its results are not part of the enumeration (the full runs evaluate those blocks again). From its
  throughput the projected GPU-hours and the number of notebooks are written in the log
  (`reports/58_exhaustive_pairs_d9_2026-11-28.md`) before the first full notebook is sent.
- Up to about 50 GPU-hours in all, over this week's Kaggle quota (27 h left on 2026-11-28) and next week's
  (refresh 2026-12-05 00:00 UTC). More needs the author's yes.
- Each full notebook resumes from the checkpoint of the previous one (attached as an input).

## 6. What may be said, fixed now

**Nothing partial is ever reported as exhaustive.**

(a) If every pair has been evaluated and no pair fails in double precision: "every pair of mechanisms at d=9 was
evaluated at p=0.003 and 0.006 and none is a failing set; with the single mechanisms, also all evaluated, the
smallest failing weight of the Fast pipeline at d=9 is three at both values of p, in the detector error model; that
a screened pair is not a failing set rests on the measured agreement of the screen with double precision, not on a
proof".

(b) If failing pairs exist (in double precision): their number per basis and p, how many are certified (satisfy
the two proofs), and that the smallest failing weight at d = 9 is two, reported whatever it is.

(c) If the enumeration is incomplete (and no failing pair was found): the fraction of pairs evaluated, per basis,
and no claim of exhaustiveness.
