# Plan of measurement G: a confirmation of the two sentences F.01 of measurement F, one prediction at a second distance, and the same comparison for the second model

Written on 2026-11-26, before any code of this measurement was written or run and before any of its shots was
drawn. Seventh text, of the same day (section 7 says what changed and why); nothing of the plan had run and no
program of it had been reviewed or sent anywhere. Author's decision: 2026-11-26, recorded in
`reports/49_si_del_autor_medida_G_2026-11-26.md` (what was put to him, the costs told to him, his literal answers,
how they are read).

**This plan is written AFTER the results of measurement F were seen, and because of them.** F found, at d = 9,
that the Fast pipeline made more logical errors than PyMatching alone on the same shots at p = 0.0015 and
p = 0.001 (`reports/46_measure_f_result_2026-11-26.md`; discordant counts 322 against 211 and 161 against 68).
F was itself decided after the results of the audit, so its finding is exploratory. G1 is the confirmation of
those two sentences: hypotheses, numbers of shots, seeds, tests and what may be said are fixed here before any of
its shots exists, and it is reported whatever it gives. G2 is a prediction at d = 11. G3 is the same comparison
for the Accurate model at d = 9, with no direction predicted.

Rules: `REGLAS_DE_PARADA.md`, SHA-256 `e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a`. Like F,
G is not a stage of the audit and was not foreseen by the rules. The programs of G pin the SHA-256 of this plan
and refuse to start if it differs.

## 0. What this plan withdraws, and who checks that

Three earlier commitments are touched. Each is said here and, once, in the paper.

1. **Condition A6 of F's gate.** `PLAN_MEDIDA_F.md`, section 4: "No other sampled measurement (another p, d or
   model, or more shots) is added to the paper after the results of this one are seen." The sentence was not
   offered freely: it is condition A6 of the independent reading that allowed F to run (`reports/44`, 1.6). F ran
   under it. The author withdraws it on 2026-11-26, after F's results were seen and because of them, for three
   things and no other. (i) G1: a confirmation, on fresh shots, of the two sentences F.01 (p = 0.0015 and 0.001,
   d = 9). This is "more shots". It cannot rescue a result that was not significant: p = 0.003 and 0.002, where F
   found none, are not measured again, and that choice was made with F's results in view. (ii) G2: one prediction
   at d = 11. This is "another d", exactly what A6 named. It confirms nothing that F measured, and the argument
   for (i) does not cover it; it rests only on being fixed before any shot at d = 11 exists and on being reported
   whatever it gives. (iii) G3: the same comparison for the Accurate model at d = 9 and p = 0.0015. This is
   "another model", which A6 also named. It confirms nothing that F measured and predicts no direction; like G2
   it rests only on being fixed before any of its shots exists and on being reported whatever it gives. It is
   asked because the Accurate model is the one that the vendor reports as improving on the matcher wherever it
   is reported, and a reader of a result about the Fast model will ask about it. The paper keeps F as
   exploratory, gives G1 as confirmatory, G2 as a prediction and G3 as a pre-specified comparison without a
   predicted direction, never pools them, and says that A6 was a condition of F's gate, that it was withdrawn,
   when, why and for which three things.
2. **The author's standing condition of 2026-11-21** (`reports/23`: NVIDIA's code, unmodified, at the pinned
   commit, in his private notebooks, only on the hits that a search finds). The author lifts it for this
   measurement (`reports/49`): NVIDIA's unmodified code at commit `12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`, in
   his private notebooks, on about 40,000 sampled shots of G. `REGLAS_DE_PARADA.md` ("Dónde se calcula") says "El
   programa de NVIDIA se ejecuta una sola vez, en esa máquina, como referencia"; sessions 2 to 7 already departed
   from it for the hits, each with the author's yes; G departs from it again, for sampled shots.
3. **Rule 3.** As in F (its section 0, both halves of the precedent), a sampled shot is not a candidate: G adds
   nothing to the searches and has ledgers of its own. One thing is new and was judged by the gate: the rows of
   NVIDIA's module. The whole precedent: (favourable) in session 1 the 40,000 sampled shots of rule 1 went
   through NVIDIA's code and are in no ledger; in session 4 (Accurate model) NVIDIA's rows on the hits were "not
   new candidates" and were "counted apart ... never added to the ledger". (Unfavourable) for the Fast model,
   sessions 3, 5, 6 and 7 charged them to rule 3, 5 per row, under the convention "every forward pass, the reading
   that searches less", not because a row is a candidate; session 7 charged even the warm-up rows, the passes of
   stop rule 2 and the comparison program's own passes; and session 4 removed the zero-syndrome row so that
   NVIDIA's code would run on no row that was not a hit. In G the rows are rows of sampled shots and go to G's own
   ledgers. Under the Fast model's convention 3,857 passes remain (565 of them free); G's caps for NVIDIA's module
   (2,430,000 passes in the three runs) are about 630 times that and more than the whole cap of rule 3. It may run
   only because a sampled shot is not a candidate. The price: the
   paper's statement that every pass of the Fast network and of NVIDIA's module was counted against the cap holds
   for the stages of the audit only, and the ledgers (rule 3 of each model, F, G-A, G-B, G-C) are given side by side
   and never added. The cap of rule 3 for the Accurate model is spent (500,000 of 500,000); G3 adds no candidate
   to it.

**Gate.** `reports/48_gate_measure_g_round1.md` (2026-11-26): an independent reader who did not write this plan
read its first text against the rules, F's plan, F's gate and F's result. Verdict: run only with conditions. This
text carries the conditions that belong to the plan (C1 to C13) and those of the reader's second pass on the
fifth text (K2, K4 to K9; the end of the same report); section 4 says how those that belong to
the paper are met. Before G-A is sent: the code of G is read by a reader who did not write it, and that reader
also reads this text against `reports/48`; no dataset version is sent and no notebook is run, not even a
self-check, before that reader's text exists.

## 1. The questions, with the answers predicted

**G1 (confirmation).** d = T = 9, Fast model, p = 0.0015 and p = 0.001, fresh shots. Predicted at each p: the
pipeline (pre-decoder, then PyMatching) makes MORE logical errors than PyMatching alone on the same shots
(n10 > n01). Basis: F's discordant counts, 322 against 211 in 6.6 million shots and 161 against 68 in 15.6
million.

**G2 (a prediction at a second distance).** d = T = 11, Fast model, p = 0.0015, fresh shots. Predicted: the same
direction (n10 > n01). No sampled shot at d = 11 exists in this work, so this is a prediction and not a
confirmation. Its basis is weak and is stated now: four-fault failing sets are certified at d = 11, where the
matcher's own lowest-weight failures need six faults; and the vendor's paper reports that the Fast model with
PyMatching underperforms PyMatching alone at d = 13 and above for p = 0.003. Neither fact fixes the sign at
d = 11 and p = 0.0015. G2 has moderate power (section 2).

**G3 (the second model; no direction predicted).** d = T = 9, Accurate model, p = 0.0015, fresh shots: on the
same shots, does the pipeline make more, fewer or as many logical errors as PyMatching alone? No direction is
predicted. What is known, all of it: the vendor's model card says of this model that distances below its
receptive field (d < 13) were not part of training or evaluation and that no performance is claimed there, and
the rules audited it at d = 13 only for that reason; the vendor's paper nevertheless tabulates it at d = 9, with
improvement factors 1.66 at p = 0.006 and 1.90 at p = 0.003, which point to "fewer"; F's result for the Fast
model at the same distance points the other way at lower p; the audit certified four-fault failing sets of this
model at d = 13 and searched no other distance; on the test shots of rule 1 at d = 13 and p = 0.006 its pipeline
made fewer logical errors than the matcher (84 against 107). d = 9 is chosen because at d = 13 and this p
PyMatching alone errs about once in a million shots (a hand estimate) and no run within reach could tell
anything. The price: G3 measures the model outside the range that the vendor's card covers. My copy of the
Accurate model was compared with the vendor's code at d = 13 only: at d = 9 the comparison is the one G itself
makes, on the rows handed to the vendor's code.

The author may withdraw G2 or G3 only before any result of G-A has been seen, by a dated entry in section 7; the
level stays 0.0125 if one is withdrawn; otherwise G-B and G-C are sent after G-A, in that order, whatever the
earlier runs gave.

## 2. What is measured, fixed now

As in `PLAN_MEDIDA_F.md` section 2 (circuits of the audit, PyMatching 2.4.0 on the decomposed detector error
model at the same p, Stim 1.16.0's compiled sampler, blocks of 100,000 shots alternating between the two bases,
the four counts per shot) except what follows.

| order k | run | model | d = T | p | shots per basis (FIXED) | time limit of the order | role |
|---|---|---|---|---|---|---|---|
| 1 | G-A | Fast | 9 | 0.0015 | 3,000,000 | 115 min | G1 |
| 2 | G-A | Fast | 9 | 0.001 | 7,000,000 | 265 min | G1 |
| 3 | G-B | Fast | 11 | 0.0015 | 4,000,000 | 360 min | G2 |
| 4 | G-C | Accurate | 9 | 0.0015 | 3,000,000 | 360 min | G3 |

**Seeds.** Block i of order k and basis b (0 for X, 1 for Z): 20900000 + 100000 x k + 50000 x b + i: blocks
21,000,000 to 21,000,029, 21,050,000 to 21,050,029, 21,100,000 to 21,100,069, 21,150,000 to 21,150,069,
21,200,000 to 21,200,039, 21,250,000 to 21,250,039, 21,300,000 to 21,300,029 and 21,350,000 to 21,350,029.
Port checks: 20890000 + 10 x k + b (20,890,010 to 20,890,041). None was used before: F's blocks are 20,377,000 to 20,727,077 (its formula reaches 20,727,199), its
void first text 20,367,000 to 20,717,199, its port checks 20,266,910 to 20,266,941, the self-checks 40,377,000 to
40,727,199 and 40,266,910 to 40,266,941; the other seed constants of `src/` are far from all of these. The
self-checks of G use the self-checks' own bases and never a seed of this table.

**Runs, order, minutes.** G-A is sent first, then G-B, then G-C, each whatever the earlier ones gave (section 1
says the one way G2 or G3 can be withdrawn); if a run is not sent, the paper says so and why. The code of the three runs has one hash; a
change between them needs a dated entry in section 7 and a reading of the change. Steps of G-A, in minutes:
set-up and self-checks 20; NVIDIA's set-up 15; stop rule 2 and port check 10; order 1, limit 115; order 2,
limit 265; NVIDIA's dump 60, comparison 15; summary 10; total 510 of at most 540. G-B: 20; 15; 10; order 3,
limit 360; NVIDIA's dump 80, comparison 15; summary 10; total 510. G-C: the same steps and minutes as G-B, with
order 4. NVIDIA's set-up (the clone at the pinned commit, the added configuration files with their checks,
NVIDIA's circuit built from them and compared with mine) is made before any block is drawn; a set-up that fails
there is a start that drew no shot. The dump and the comparison stay after the last order. The numbers of shots were chosen from F's
measured throughput (996 shots per second at d = 9, waits for double precision included) so that every order
ends inside its limit: order 1 needs about 100 minutes, order 2 about 234, order 3 between 240 and 333 if d = 11
is 1.8 to 2.5 times slower. The throughput of the Accurate model's screen at d = 9 was never measured: order 4
ends inside its limit if it is at least 278 shots per second, and is cut otherwise. **A cut** is made only by the three rules of F's program (the order's limit, the end
of its step, the backlog of passes waiting), which read the clock and the number of passes waiting and never a
count by decoder; an order ended by a signal or a kill is never "cut". A block in progress when an order's
limit ends is finished; the 30 minutes that the steps leave free in each run cover it. NVIDIA's code runs in the
same run, after
its last order, on the files written by that run. **One run of G-A, one of G-B and one of G-C**; section 5 says
what a run is.

**Expected power (stated before the data; hand estimates, recomputed by the pure self-checks before the run for
a number of discordant shots fixed at its expected value and a share of shots on which both are wrong equal to
F's at the same p, or at p = 0.0015 for orders 3 and 4, and corrected by a dated entry if a number differs).** If the true ratios are those F observed, G1 expects
about 293 against 192 discordant shots at p = 0.0015 and 144 against 61 at p = 0.001; at the level of section 4
the test rejects with probability about 0.97 at p = 0.0015 and above 0.99 at p = 0.001. F's ratios were reported
because they were significant and are likely to overstate the true ones: at the lower ends of F's conditional
intervals (1.22 and 1.62) the probabilities are about 0.55 and about 0.9. For G2, with PyMatching's rate at
d = 11 guessed at 7e-6 (about 56 errors of the matcher in 8 million shots), a true ratio of 1.5 would be detected
with probability about 0.45 (about 0.25 if the rate is 4e-6, about 0.7 if it is 1e-5), and a ratio of 1.3 with
probability about 0.2. A "not significant" at d = 11 is therefore a likely outcome and is not evidence of no
excess. For G3, with PyMatching's rate that F measured at d = 9 and p = 0.0015 (4.2e-5: about 250 errors of the
matcher in 6 million shots) and a share of shots on which both are wrong as for the Fast model, a true ratio of
1.3 would be detected with probability about 0.8, and a ratio of 1.2 or of 0.8 with probability about one half.

**Arithmetic, and what is re-evaluated.** The single-precision screen on the graphics card after a port check at
each (d, p) (100 sampled shots per basis; the limits of session 6, which are applied to the Accurate model's
screen in order 4 as well; a difference stops the session). Stop rule 2 (the zero syndrome gives no correction)
is checked before the shots, at each (d, p), on my copy and on the screen, and, when NVIDIA's code runs after the
orders, on its module through the zero-syndrome row of the file handed to it. Per order, the re-evaluated set
is E = D ∪ W ∪ S. D: every shot on which the screen's pipeline and the matcher differ. W (new in G): every shot
on which both are wrong by the screen; with D it holds every shot on which the matcher is wrong. S: of the shots
on which both are right and the screen has a decision inside the margin of rule 1b (N_in of them, the two bases
together), those fixed by the hash SHA-256 of the text `PLAN_MEDIDA_G|sample|k=..|b=..|i=..|j=..` (order, basis,
block, index of the shot in the block), 1 in 10 (s of them); F's clause "all of them if they are fewer than
20,000" does not apply. For the Fast model at d = 11 the margin is that of d = 9 (rule 1 was never run on sampled
shots at d = 11); for the Accurate model at d = 9 it is the margin that rule 1 measured for that model at
d = 13 (rule 1 was never run for it at d = 9); the paper says both.

**The vendor's outcome of a shot** is the final logical prediction that NVIDIA's unmodified program, started
through its launcher (`code/scripts/local_run.sh`) with the settings it ships (16-bit arithmetic,
`torch.compile` requested), writes for the first row that carries that shot in the file handed to it: the dump's
`runner_unmodified_compile1`. **The configuration.** NVIDIA ships configurations for p = 0.006 and p = 0.003
only, and its program refuses shots whose noise is not that of its configuration; with the settings it ships it
cannot run at any p of this plan. The noise model is a field that NVIDIA's public configuration tells its users
to edit. For each order the run therefore adds ONE configuration file to its clone of
NVIDIA's repository: the text of the shipped configuration of p = 0.003 (`config_public`) in which only the 25
lines of the noise parameters and the line of `model_id` (that of the order's model) are changed. The 25 values
are those that NVIDIA's own rule for a single noise strength gives at the order's p (`NoiseModel.from_single_p`
of NVIDIA's code, called in the run). They are not a multiple of the shipped ones: three of the 25, the idle
errors during preparation and measurement, are 2p/3 - 4p^2/9. Before writing the file the program checks that
this rule reproduces, to within 1e-12 (the tolerance of `reference_dump.pick_config`), the 25 values of each of
the two configurations that NVIDIA ships (p = 0.003 and p = 0.006), and that at the order's p it agrees, to the
precision with which the circuits are written, with the rule of my own circuit (`circuit.noise_from_single_p`);
it stops otherwise. The 25 values are written so that NVIDIA's loader reads back the same numbers, and this is
checked. No file of NVIDIA's code is changed:
the run records
the commit, the output of `git status` (one untracked file per order) and the digest of each file added. "The
settings it ships" means every setting of that configuration other than the noise strength, with the variables
with which every run of the audit started the launcher (the task, the distance and the rounds, one card, the
offline shots and where the results go, no data-loading workers, no timing loop); none of them changes the
arithmetic. The paper says, once, that the vendor ships no configuration below p = 0.003 and that the one used
is its shipped configuration with the 25 noise parameters set by the vendor's own single-strength rule at the
measured p. That the circuit which NVIDIA's code builds from it is mine at
that p is one of the checks that stop. Whether that program really compiled cannot be checked from outside
(`reports/07`, limit 1) and the paper says so. The three other as-shipped runs are the same program with
`PREDECODER_TORCH_COMPILE=0` (`runner_unmodified_compile0`) and NVIDIA's evaluation module called by our driver
with and without compilation (`asshipped`, `asshipped_nocompile`); they and the double-precision tier (`fp64`) are
recorded. Pairs (c) and (d) below are also computed with each of the three in place of the first, as a
description; a shot on which the four do not agree is listed. The first row of every file is the zero syndrome, so that each of the five runs sees it (stop rule 2). The two
bases of an order are handed the same number of rows; rows added to equalise them or to fill a batch are copies
of shots of the same file; copies of one shot that disagree inside a run are listed, and the first row decides. If the launcher
fails nothing replaces it (no call inside the driver's process).

**An order has the vendor's outcomes** only if, for both bases, the four as-shipped runs returned exactly the
rows handed in, on the graphics card in the deployed 16-bit arithmetic, the double-precision tier returned them
too (on the graphics card or on the processor), and the comparison finished every check on every row. That
`torch.compile` took effect is not required, since it cannot be checked. Otherwise the order has no pair (c) or
(d). **The comparison** is made by G's own program from what the run stored for every shot of E (its detection
events, its observable, PyMatching's prediction, the thresholded decisions, residual and prediction of my
double-precision copy, and the double-precision logits of my copy on every decision); it makes no further forward
pass of my copy. The check of rule 1a that the double-precision logits of NVIDIA's module equal mine to one
millionth is applied on every row.

**Checks that stop (exit 11, the code of rule 1; section 4's "no result" for every order of the run; the paper
reports the difference and what it means for the audit):** on any row, NVIDIA's circuit, its network input, its
PyMatching-alone prediction, or, in its double-precision tier, a decision, the residual or the prediction differs
from mine (rule 1a); in a 16-bit run, a decision differs from mine while my double-precision logit is outside the
margin of rule 1b, or the vendor's outcome differs from mine on a shot with no decision inside the margin (rule
1b); a correction on the zero-syndrome row (rule 2).

**Pairs of discordant counts, per order.** Every shot of E gets P64 (my copy, double precision) and PV (the
vendor's outcome). For A in {64, V}, the two bases together:

- n10_A = shots on which the matcher is right and the screen's pipeline is wrong (the part of D that the screen
  called "pipeline wrong only") on which P_A is wrong;
- n01_A = shots on which the matcher is wrong (the rest of D, and W) on which P_A is right;
- c_A = shots of S on which P_A is wrong;
- r(c) = (2 c N_in + s) // (2 s), in integers; if s = 0, r(c) = 0 and the report says that no shot was sampled.

(a) = (n10_64, n01_64); (b) = (n10_64 + r(c_64), n01_64); (c) = (n10_V, n01_V); (d) = (n10_V + r(c_V), n01_V);
(e) = the screen's own pair, as in F. What they are: n01_A is exact for arithmetic A over all N shots (the set of
shots on which the matcher is wrong does not depend on any pipeline, and all of them are re-evaluated); n10_A is
a lower bound (a shot on which only arithmetic A errs and the screen does not is seen only through the sample).
A rejection with n10 > n01 in (a) or (c) therefore cannot be produced by the shots that were not re-evaluated; a
rejection with n10 < n01 can, and rests on the sample through (b) and (d).

## 3. The count of this measurement

Three ledgers of their own, one per run, not shared (`g_ledger.json` of each run): shots screened,
double-precision passes, passes of NVIDIA's module (5 per row and basis, as the audit counts them), per order and
basis, written before each block or each dump. G-A: 20,000,000 screened shots, the 404 screen passes of the port
checks and of stop rule 2 apart; at most 40,000 double-precision passes; at most 410,000 passes of NVIDIA's
module. G-B: 8,000,000 screened shots, 202 apart; at most 100,000 double-precision passes; at most 1,010,000 passes
of NVIDIA's module (the fraction of shots with a decision inside the margin at d = 11 was never measured). G-C:
6,000,000 screened shots, 202 apart; at most 100,000 double-precision passes; at most 1,010,000 passes of NVIDIA's
module (that fraction was never measured for the Accurate model at d = 9 either). The caps of G-B and G-C are
set so that the clock, and not a cap, ends an order whose shots have many decisions inside the margin: an order
cut by its time limit keeps what section 4 allows a cut order, an order stopped by a cap has no result. In every
run the cap of NVIDIA's module cannot be reached before the cap of double-precision passes: a shot of E is at most
one row per basis, so the rows of a run are at most ten passes for each double-precision pass, the zero-syndrome
and warm-up rows and the minimum of 256 rows per basis added. A row
that NVIDIA's driver repeats by itself is counted after it was made, is reported, and does not stop the run or
take a sentence away. With F's densities G-A needs about 9,500 double-precision passes and 48,000 passes of
NVIDIA's module. The ledgers of rule 3 and of F are not read, written or changed.

## 4. What is reported, whatever the outcome

Per order and basis and for the two bases together: everything F's section 4 lists, for the pairs (a) to (e);
the vendor's outcomes against mine on every row; every start of each notebook; times; seeds; the SHA-256 of every
block of shots; the hashes of this plan (its first and its final text) and of the code; the versions of PyTorch, CUDA and of the
card, compared with those of session 1 (PyTorch 2.11.0+cu130, T4), a difference being said in the paper.

**The test.** For each order, the exact two-sided sign test of n10 against n01, the two bases together.
"Rejects" means that the exact two-sided p-value (twice the smaller tail of Binomial(n10 + n01, 1/2), at most 1)
is strictly below 0.05 / 4 = 0.0125 (four orders; the level that F used). The 95 % conditional interval of the
ratio is per order and is not adjusted for the four tests. The tests per basis are descriptive.

**What each outcome is called (decided mechanically).**

- **G.01, "confirmed" (orders 1 and 2):** only if, in a run that did not end with exit 15 or 11, a defect or an
  unexpected error, the order is complete, has the vendor's outcomes, and the test rejects with n10 > n01 for all
  five pairs (a) to (e). A cut order (exit 14) may be "confirmed" only with the
  cut said: the number of shots fixed in advance was not reached, the order was cut by its time limit at N shots.
- **G.02, "not confirmed" (orders 1 and 2):** every other case in which, in a run that did not end with exit 15
  or 11, a defect or an unexpected error, the order is complete or cut and has the vendor's outcomes. If the test rejects with n10 < n01 for all pairs, the confirmatory measurement found the
  opposite, and the paper says so.
- **G.03 (orders 3 and 4):** "more" (the test rejects with n10 > n01 for all five pairs), "fewer" (it rejects
  with n10 < n01 for all five), or "not significant"; when the pairs do not all reject in one direction the
  pairs are named. For order 3 "more" is the outcome predicted; for order 4 none is. If only the vendor's
  outcomes are missing for the order and no check failed, G.03 is said for pairs (a), (b) and (e) with the words
  "in our implementation only; NVIDIA's code did not complete" and, for order 4, "our implementation of the
  Accurate model was never compared with the vendor's code at d = 9".
- **G.07, "no result" (any order):** an order that is neither complete nor cut, or belongs to a run that ended
  with exit 15 or 11, a defect or an unexpected error, or (orders 1 and 2) has no vendor's outcomes. What the
  program had written is given as it stands and supports no sentence; if only the vendor's outcomes are missing
  and no check failed, the counts of pairs (a), (b) and (e) and their p-values are given as counts of our
  implementation, with the words "by the plan this is not a confirmation". **For what the paper may say of F,
  G.07 counts as G.02.**

**What is reported with each outcome, once, in the section of the paper that gives it.**

- With G.01: N; the pipeline's logical errors in our implementation (n10_64 plus the errors of P64 on the shots
  on which the matcher is wrong) against the matcher's; the ratio with its 95 % conditional interval; the sign
  test of the five pairs. For the vendor's code, per order: "on the R of these shots that were given to it (all
  those on which our implementation's pipeline and the matcher differed, all those on which the matcher was
  wrong, and one in ten of the others with a decision inside the margin), NVIDIA's unmodified program was wrong on
  n10_V shots on which PyMatching alone was right and right on n01_V of the Y shots on which PyMatching alone was
  wrong; it was not run on the other N - R shots", so that its count of errors on the N shots is a lower bound.
- With G.02: the same counts, the five p-values with the pairs that did not reject named, and the power that
  this plan gave the test under F's ratios (about 0.97 and above 0.99). The paper may not explain a failed
  confirmation by sample size.
- With G.03: the counts, the ratio with its conditional interval, the power stated in section 2 with the guess
  it rests on; if not significant, "this is not evidence of no excess and not evidence of one". With "more" at
  order 3 or 4 the vendor's sentence of G.01 is given. With "fewer", the result is said of our implementation;
  for NVIDIA's program the paper gives G.04 and pair (c), and adds that its errors on the N - R shots it was not
  given are not known, so that "fewer" is not established for it.
- **G.04, per order:** on how many of the rows NVIDIA's unmodified program, started through its launcher on our
  shots handed to it in its own offline file format, returned the same logical outcome as our implementation;
  the shots on which it did not; the decisions that differ, inside the margin. Not "validated".
- **G.06 (description):** the ratios of orders 1 and 2 side by side with those of F at the same p. No pooled
  estimate, no fitted curve, no extrapolation.

**In the paper.** By the author's editorial decision of 2026-11-26 (`reports/49`), results are stated plainly and
each fact of provenance is stated once, in the Methods and in the appendix, not in every sentence that gives a
result. The following is binding.

- Stated once, in the Methods (with the appendix for the record): F is exploratory, decided after the results of
  the audit; G was decided after F and because of it, by the same author with the same programs, with everything
  fixed before its shots; neither is a stage of the audit nor part of the rules written in advance; A6 was a
  condition of F's gate and was withdrawn on 2026-11-26 for G1, G2 and G3, and for nothing else; p = 0.003 and 0.002
  were not measured again, a choice made after F; the two readings (`reports/44`, `reports/48`) were internal
  readings by a reader who did not write the plans, with read-only access; the plan was registered internally
  only (its digests are in the private dataset version and are printed by the runs); the author's standing
  condition on NVIDIA's code was lifted for G; the ledgers side by side, never added; every start; a cut; a
  repeated row; the margins used at d = 11 and for the Accurate model at d = 9; that the technical test was made,
  and on how many shots; software versions if they differ.
- The headline about error rates, in the abstract and in the conclusion, is G's outcome and never F's numbers.
  With G.01 at a p the abstract may say: "in a separate, pre-specified measurement made to confirm an
  exploratory one, at d = 9 the Fast pipeline, in our implementation, made more logical errors than PyMatching
  alone on the same N shots at p = ..., below the vendor's tables: ... against ... (ratio ..., 95 % conditional
  interval ...)", and may add the vendor's sentence above; the same clause stands once in the conclusion.
  "Confirmatory" is used for G1 only, never "independent confirmation"; G2 is "a prediction at a second
  distance" and G3 "a pre-specified comparison". "Methods" is a section of the paper itself, not an appendix or
  a supplement; if the journal prints it after the main text, the main text has one sentence where G1's result
  is first given: "The effect was first seen in an exploratory measurement of ours; this one was specified
  afterwards, before any of its shots (Methods)." A table or figure that shows numbers of F and of G together
  heads them "exploratory" and "pre-specified". F is cited in the Methods as the exploratory measurement that
  prompted G; its counts are never pooled or averaged with G's.
- With G.02 or G.07 at a p: the abstract and the conclusion do not present an excess at that p as a finding;
  they say so in one sentence, in the place where G.01 would have stood ("a pre-specified measurement made to
  confirm an exploratory observation of an excess at p = ... did not confirm it", or "gave no result"). If F's
  observation at that p is mentioned anywhere else, it is in the same sentence as G's outcome, and it supports
  no other statement of the paper. The paper never says that F was confirmed: only F.01 at a named p can be.
- F's four results stay in the paper, in the Methods or an appendix: the table of counts at the four values of
  p, the two that were not significant included, and that every p was cut. None is removed.
- G2 and G3 are given apart from the confirmation and from each other. Whatever G2 gives: nothing on growth or
  persistence with distance, no line through d = 9 and 11. Whatever G3 gives: a statement about the Accurate
  model at d = 9 and p = 0.0015 and nothing else; if it is "fewer" or "not significant", the paper says so with
  the same weight as it gives the result of the Fast model. Every sentence that gives the result of G3, the
  abstract included, has the words "at d = 9, below this model's receptive field of 13, where the vendor's model
  card claims no performance". This is the scope of the result, not its provenance, and is not among the things
  said once. With "more", the paper does not present it as the failure of a performance that the vendor
  claims.
- This paragraph departs from the letter of `reports/48`, PA2 and C8, which asked for the clauses of provenance
  "in the same sentence wherever a result of G is given, the abstract included", and, for F's results, from the
  letter of F's own plan (its section 4, "In the paper") and of `reports/44`, 1.6-B1. They are stated once, as
  above.
  The departure is the author's, is recorded here before any shot, and changes no criterion.

**Not said, whatever the outcome:** anything about the Accurate model beyond order 4, other noise models, other
distances than those measured for each model, or values of p other than those measured; that the certified failing sets cause the excess;
any extrapolation or fitted law in p or d, or any statement that the excess grows or persists with the distance
beyond the two points measured; that a number published by the vendor is contradicted (its tables stop at
p = 0.003); that G meets, decides or redefines criterion (b) of rule 5; that G or F is a stage of the audit or
that every forward pass of the Fast network was counted against the cap; "the vendor's deployed arithmetic"
beyond what was run (its code as shipped, its released 16-bit runner, one type of graphics card, the rows
passed); "the shots that decide" without saying who chose them; "the vendor's pipeline made ... errors in N
shots" as an equality. **No shot becomes a case:** G keeps the detection events of the shots it re-evaluates (F
kept none) and NVIDIA's code is run on them; they exist only as the input of NVIDIA's code and for the deposit.
No certificate (R4.3, R4.4) is computed on any of them; none is turned into a fault set, counted with the
certified sets or compared with them; no statistic of their syndromes is reported; nothing is said about the
smallest failing weight at d = 9 or 11 from them.

## 5. Self-checks, exit codes, stops

Before any run is sent, and AFTER the reading of the code, its self-checks run on their own in a notebook
without a graphics card, with a random network and their own seeds, and must pass there; they include F's, the
pairs (a) to (e) on made-up outcomes with known answers, the exact power of section 2, and the writing and
reading back of the file given to NVIDIA's code. Exit codes as in F (0, 14, 10, 11, 15).

**A technical test before G-A (G-T).** NVIDIA's launcher has never been started with a configuration that
NVIDIA did not ship, and G would otherwise do it for the first time inside its one run. After the reading of the
code and the self-checks, one notebook on a T4 takes, for each order of the table, 64 shots per basis drawn with
the self-checks' seeds (never a seed of the table), and passes them through the whole chain: screen, double
precision, the file, NVIDIA's five runs with the added configuration, the comparison and its stopping checks.
It shows only that the chain runs and that the checks pass. The decoders' outcomes on those shots are not
reported and are not part of G (at these values of p a logical error among 128 shots is unlikely, and none is
looked for). Its passes are counted in a ledger of its own, given with the others. G-T is one start; a start
that fails before any row reaches NVIDIA's code may be sent again, and every start is listed. Its report gives:
that the chain ran; the result of every stopping check; the rows per second of each of NVIDIA's five runs; no
count of logical errors by decoder. If the launcher cannot run with the added configuration, G does not run as
planned: the author is told, and whatever replaces the definition of the vendor's outcome is a new text of this
plan, read again before anything runs. If a check of rule 1 or 2 fails in G-T, G does not run: the difference is
reported as rule 1 requires and a new text is read before anything runs. After G-T two things of this plan may
change, by a dated entry read before G-A, and no other: the definition of the vendor's outcome if the launcher
cannot run, and the minutes of NVIDIA's steps if the measured rate shows that they do not fit. The checks that
stop, the margins, the pairs, the level and the numbers of shots do not change after G-T. The paper says that G-T
was made and on how many shots.

After exit 15, exit 11, a "DEFECT" or an unexpected error of a program (whatever exit code it gives), G.07 is
said for every order of that run and nothing else. After exit 10 by a cap, a signal or a kill from outside, an
order that is complete or cut and has the vendor's outcomes keeps its sentences; every other order of the run
gets G.07. A stop by stop rule 2 or by a check of rule 1 is a run even if no shot of the table was drawn: it is
not sent again. A stop of a later run changes no sentence of an earlier one, unless its cause is a defect of a part of the programs that
the earlier run also used; then that run's sentences are withdrawn until the defect is understood, and the paper
says so. A start
that drew no shot of the table and handed no row to NVIDIA's code (a refused start, a failed set-up, a wrong card
or version) is not a run and may be sent again; the result's report lists every start, with the notebook's
version, time and reason. Once a block of the table was drawn the run's ledger is copied into the code dataset
and a later start refuses. A kill made by hand is recorded with its time and reason. The card must be a T4 or
newer (rule 1) or the start is refused. Before each run the free quota is read and must exceed the run by 2
hours.

## 6. What G does not do, and what comes after

It does not search, choose or keep fault sets; it evaluates no candidate of rule 3; it changes no rule,
threshold or definition; it does not reuse a shot of F. No order is added, repeated or extended after results
are seen. **After the results of G are seen, no further sampled measurement (another p, d, model or noise model,
more shots at a p or d already measured, a repetition of an order of F or G) is added to this paper, whatever G
gives: a "not confirmed", a "not significant" at d = 11, a cut order and a run without a result included.** If
this is ever withdrawn again, the paper says in its abstract that the commitment was withdrawn twice, and the
measurement added is given as exploratory whatever its design. Every reading that the implementer makes of this
plan is written in section 7, not in a notes file. The SHA-256 of the final text is printed by every run and
given in the paper with the SHA-256 of the first text.

## 7. Record of changes to this plan

- 2026-11-26, the same day, before any code of G existed and before any shot (the first text is kept in
  `versions/planG_first_text_2026-11-26/`, SHA-256
  140d4ba1d68c3e4a94abf162bc622a6a49ba503033a7faacfa81c4121aad6a73). Reason: the gate,
  `reports/48_gate_measure_g_round1.md` (run only with conditions; 5 blockers, 9 major, 10 minor), and the record
  of the author's decision, `reports/49`. Changed, by the gate's conditions C1 to C13: the title; section 0 (what
  is withdrawn is a condition of F's gate, for two named things; the author's standing condition named; the
  whole precedent for NVIDIA's rows); section 1 (the basis in n10 and n01; how G2 may be withdrawn); section 2
  (order 3 lowered from 5,000,000 to 4,000,000 shots per basis so that G-B fits in its session; time limits of
  the orders and minutes of every step; the ranges of the seeds; the power paragraph with the gate's numbers and
  those of the smaller order 3; the set W of the shots on which both are wrong; exact formulas of the pairs; the
  screen's own pair required, as in F; the definition of the vendor's outcome and of "has the vendor's
  outcomes"; the checks that stop; the zero-syndrome row); section 3 (one ledger per run, caps with room, rows
  repeated by NVIDIA's driver); section 4 ("rejects" defined; what each outcome is called, with a new "no result"
  that counts as "not confirmed" for what may be said of F; a cut order; what is reported with each outcome; what
  the paper says and where; no shot becomes a case); section 5 (stops, what a run is, the one-run mechanism);
  section 6 (the stopping commitment made checkable). Not adopted in its letter: the gate's wording that the
  clauses of provenance stand "in the same sentence wherever a result of G is given" (PA2, C8); by the author's
  editorial decision they are stated once, in the Methods and the appendix (section 4, "In the paper"). The
  gate's condition C12 (iv), a time stamp outside the author's machines, is met only by the private dataset
  version and the notebooks' logs; the paper says that the plan was registered internally only.
- 2026-11-26, a second time, the same day, before any shot and before any program of G had been reviewed or sent
  anywhere (the second text is kept in `versions/planG_second_text_2026-11-26/`, SHA-256
  824c0d781d66da16d110ffe78793850dd69d5b8973d49b7234f98d8dd91f7c94). Reason: the author's instruction of the
  same day, "quiero todo, al máximo nivel" (`reports/49`), and the question that a result about the Fast model
  alone leaves open. Added: G3, order 4, run G-C (the Accurate model at d = 9, p = 0.0015, 3,000,000 shots per
  basis, no direction predicted), with its seeds, steps, caps, power and margin; A6 is withdrawn for three things
  instead of two. Changed for all orders: the level, 0.05 / 4 instead of 0.05 / 3 (four orders), with the power
  paragraph restated at that level. Not changed: orders 1 to 3, their numbers of shots, seeds and limits, the
  pairs, the definitions, the outcomes and what is reported with them, the stops, the commitment of section 6.
  This text has not been read by the gate's reader; that reading is asked for before anything runs.
- 2026-11-26, a third time, the same day, before any shot and before any program of G existed (the third text is
  kept in `versions/planG_third_text_2026-11-26/`, SHA-256
  55c07e359d0ad56da00658ba3eaae4ae20aa9b37848b0d089596b46c0df3ad87). Reason: the implementer, asked to stop if the
  plan could not be implemented as written, stopped before writing any file. Found: (1) NVIDIA's launcher runs
  only with a configuration that NVIDIA ships, and it ships none below p = 0.003, so that with the second text's
  definition no order could have had the vendor's outcomes and "confirmed" was out of reach whatever the shots
  gave; (2) the formula of n01 counted, read literally, shots on which both decoders are right; (3) the
  zero-syndrome row reaches all five runs only as a row of the file; (4) the two bases need the same number of
  rows; (5) the comparison program of the audit re-evaluates my copy on every row, which the plan had not counted
  or timed; (6) five places where the text left a choice. Changed: section 2 (the added configuration and what
  "the settings it ships" means; the rows of the file; what "has the vendor's outcomes" requires; which program
  compares; the two formulas; a block in progress at the limit; how the power is recomputed), section 3 (404
  screen passes apart in G-A: 400 of the port checks and 4 of stop rule 2), section 5 (a technical test before
  G-A; a stop by rule 1 or 2 is a run). Not changed: the questions, the orders, the numbers of shots, the seeds,
  the limits, the level, the five pairs as section 2 explains them, the outcomes, the stops, the commitment of
  section 6.
- 2026-11-26, a fourth time, the same day, before any shot and before any program of G existed (the fourth text
  is kept in `versions/planG_fourth_text_2026-11-26/`, SHA-256
  f2e0b3f7a9370429981b4f704deaa8a60fd214197853762552ccda43aacd46c3). Reason: the implementer stopped again before
  writing any file. The fourth text built the added configuration by multiplying the 25 noise parameters of the
  shipped configuration by p / 0.003 and checked first that those of p = 0.006 are twice those of p = 0.003. That
  check fails on NVIDIA's own values (session 1 recorded them): three of the 25 follow 2p/3 - 4p^2/9. With the
  check every run would have stopped; without it NVIDIA's circuit would not have been mine and rule 1 would have
  stopped the run. Changed, in section 2: the 25 values are those of NVIDIA's own single-strength rule at the
  order's p, the check is that this rule reproduces both shipped configurations and agrees with my circuit's
  rule, the file is the shipped text with only those 25 lines and `model_id` changed, and the sentence for the
  paper says so. Also corrected, with no change of meaning: wording left from two orders and two runs ("the two
  runs", "both texts", "either run", "for G1 and G2", "A stop of G-B"), and "about 0.98" in section 4, which
  section 2 had already restated as "about 0.97" at the level 0.05 / 4.
- 2026-11-26, a fifth time, the same day, before any shot and before any program of G had been reviewed or sent
  anywhere (the fifth text is kept in `versions/planG_fifth_text_2026-11-26/`, SHA-256
  baef3abd5324de3d59123b50fd759c21e1089881e67b2ca0843c60905ebe881a). Reason: the gate reader's second pass, on
  the fifth text (`reports/48`, section 6: "may not run until ..."; 2 blockers, 7 major, 8 minor). Changed, by
  its points K2 and K4 to K9 and k1 to k8: section 1 (all that is known about the Accurate model at d = 9: the
  vendor's card claims no performance below its receptive field of 13, its paper tabulates improvement factors
  there that point to "fewer"; why d = 9 is measured all the same); section 2 (NVIDIA's set-up made before any
  block is drawn; the configuration described exactly; the logits stored for the checks of rule 1; r(c) when no
  shot was sampled; where stop rule 2 is checked on NVIDIA's module; the port-check limits for the Accurate
  model); section 4 (G.01 and G.02 only in a run that ended well; "fewer" is said of our implementation and is
  not established for NVIDIA's program; the words of the abstract; a failed confirmation stands where a
  successful one would have stood; F's four results stay in the paper; the scope of G3 in every sentence that
  gives it); section 5 (every outcome of the technical test, and the only two things that may change after it).
  The reader's blockers K1 and K3 are not matters of this text: they ask for the author's explicit answer on G3,
  with these facts and the real numbers of shots and hours before him, recorded in `reports/49`; if he does not
  give it before G-A is sent, a dated entry here withdraws G3.
- 2026-11-26, readings fixed by the implementer before any shot (no shot of the table existed, nothing had been
  sent anywhere; the programs are `src/g_*.py` and `vm/run_measure_g.sh`, described in
  `reports/50_measure_g_implementation_notes.md`). Each item: the words of the plan, the reading adopted, why.
  No other section is changed by this entry.
  1. "those fixed by the hash SHA-256 of the text ..., 1 in 10" (section 2). A shot is in S when the first 8
     bytes (big-endian) of that SHA-256 are below floor(2^64 / 10): the convention of F and of sessions 4 to 6.
     It depends on the shot's identity only and is fixed before anything is sampled.
  2. "Stop rule 2 ... is checked before the shots, at each (d, p), on my copy and on the screen" (section 2). One
     pass of my copy in double precision and one of the screen per order and basis (4 and 4 in G-A, 2 and 2 in G-B
     and G-C), counted before they are made. What my copy gives there (decisions, residual, prediction, logits) is
     what the zero-syndrome row of the file is compared with later.
  3. "at most 40,000 double-precision passes" (section 3) counts every double-precision pass of the run: the
     shots of E, the port checks and stop rule 2 (F's reading: counting more can only stop sooner). A block whose
     passes would pass the cap is not counted and the run stops with exit 10 by a cap.
  4. "at most ... passes of NVIDIA's module" (section 3). The rows of an order are reserved in one write before
     its dump: 5 per row and basis, and the warm-up row of each compiled run (2 per basis), as session 7 counted
     them. If they do not fit, that order's dump is not made, the order has no vendor's outcomes and the run ends
     with exit 10 by a cap; an order already dumped keeps what it has. A row "that NVIDIA's driver repeats by
     itself": each attempt that the driver's own record shows as made again is taken as every row of that run (an
     upper bound), written after it was made, and never refused, also beyond the cap.
  5. "rows added to equalise them or to fill a batch" (section 2). A file has max(256, 1 + the larger number of
     shots of the two bases) rows per basis; 256 is the minimum of sessions 2 to 7. Row 0 is the zero syndrome,
     rows 1 to n the n shots of E of that basis in the order (block, index in the block), and row r > n carries
     shot (r - 1) mod n. A basis without any shot (it cannot happen in a run) gets zero-syndrome rows only.
  6. How the dump is asked for (section 2). `reference_dump.py`, unchanged, with `--shots-file`, `--no-zero-row`
     (the zero syndrome is row 0 of the file, so each of the five runs sees it once and the driver adds no row of
     its own), `--calib-shots 0`, the variants `fp64`, `asshipped` and `asshipped_nocompile`, `--runner launcher`,
     and the double-precision logits of every row saved. NVIDIA's code runs with the machine's own cuBLAS setting,
     as in every session; my programs with the deterministic setting of session 4.
  7. "equal mine to one millionth" (section 2). On every decision of every row,
     |difference| <= 1e-6 + 1e-6 x |NVIDIA's logit|: the tolerance that the audit's comparison programs use.
  8. "a decision ... differs" and "a correction on the zero-syndrome row" (section 2, checks that stop) are tested
     on the decisions, the voxels that change the runner's output, as rules 1 and 2 count them. The unmodified
     program returns no decisions: for it a correction on the zero-syndrome row is a residual or a prediction that
     is not zero on that row.
  9. "the vendor's outcome differs from mine on a shot with no decision inside the margin" is applied as worded:
     to `runner_unmodified_compile1`, on the first row of each shot. The same difference in another run, or on a
     copy row, is listed and does not stop. "Inside the margin" means |my double-precision logit| <= margin,
     inclusive, as rule 1b.
  10. "returned exactly the rows handed in, on the graphics card in the deployed 16-bit arithmetic" (section 2).
      For the two runs of the module: the driver's own record (status, the file's number of rows, a CUDA device,
      16-bit weights and logits). For the two runs of the unmodified program: status, the file's number of rows,
      started through the launcher, arrays of the right shape and the file's observables returned; that they ran
      in 16 bits on the card cannot be checked from outside (the launcher refuses to start without a card). The
      case must have been run with the added configuration, at the pinned commit. A dump whose test shots are not
      the rows of the file is a defect of our programs (G.07 for every order of the run), not a vendor's outcome.
  11. The exit code of a run (sections 4 and 5). NVIDIA's code not completing (its dump fails, the launcher
      fails, the dump or the comparison runs out of its minutes) changes no exit code: the run ends with 0 or 14,
      the order has no vendor's outcomes, and section 4 applies (G.07 for orders 1 and 2; G.03 "in our
      implementation only" for orders 3 and 4). A failed check on NVIDIA's rows is exit 11. A defect or an
      unexpected error of the comparison is exit 10 with that cause. The cap of NVIDIA's module is exit 10 by a
      cap. After exit 10 by a cap, a signal or a kill, an order 3 or 4 without the vendor's outcomes gets G.07:
      the sentence of section 5 is applied before the clause of G.03, which says less.
  12. Which orders go to NVIDIA's code. Those that are complete or cut, when the measurement ended with 0 or 14,
      or with 10 by the cap of double-precision passes (so that "an order that is complete or cut and has the
      vendor's outcomes keeps its sentences" can hold after that cap). After a signal, a kill, exit 11 or 15, a
      defect or an unexpected error NVIDIA's code is not run. A notebook killed while NVIDIA's code or the
      comparison was running (no mark of the end of that step) is exit 10 by a kill from outside.
  13. "the order was cut by its time limit at N shots" (section 4). F's program has three kinds of cut and each
      keeps F's words (its time limit; the session's time cap; the end of the session's step); the cut said with
      the outcome names the kind and N.
  14. "One run" and "a later start refuses" (section 5). A run is spent once a block of the table was written
      into its ledger, once rows were written into it for NVIDIA's code, or once it was stopped by stop rule 2 or
      by a check of rule 1. The ledger of a spent run, copied into `g_prior/` of the code dataset, makes every
      later start of that run refuse before anything else is done. A start that is not spent is carried: its
      passes stay counted, once, and its start is listed. The technical test is not a run: nothing refuses it.
  15. The minutes inside a step (section 2). Of "set-up and self-checks 20": 6 for the set-up and the inputs, 6
      for the self-checks of the modules G stands on, 8 for G's own (every pure test and one whole small run with
      the file and a stand-in for the dump; the full set runs in the self-check notebook). The measurement step
      has 10, the limits of its orders, and 20 of the 30 free minutes. The dump minutes of G-A are shared order by
      order (each order gets the minutes left divided by the orders left), the comparison likewise; each run of the
      unmodified program has at most (its order's dump minutes less three) divided by four, in whole minutes, at
      least 2 and at most 20.
  16. The technical test (section 5). Every one of its 64 shots per basis is passed through the chain (double
      precision, the file, NVIDIA's five runs), since D, W and S would usually be empty; its checkpoint and its
      report hold no count by decoder. It makes stop rule 2 and the port check as a run does (100 shots per basis
      and order, the self-checks' seeds 40,266,910 to 40,266,941), and its blocks have the self-checks' seeds
      40,377,000 to 40,727,000. Its ledger: at most 512 screened shots, 2,000 double-precision passes and 12,000
      passes of NVIDIA's module. Its minutes are not the plan's: 20, 15, 10, 5 per order, 100 for the four dumps,
      15, 10.
  17. The added configuration (section 2). The file is `conf/config_ideaA_g_order<k>.yaml` (`..._gt_order<k>` in
      the technical test). Each of the 25 values is written as the shortest plain decimal text that reads back as
      the same double. "Reads back the same numbers" is checked through NVIDIA's own loader (its validator and its
      noise-model resolver), by exact equality. Also checked, and a failure stops the set-up: nothing else of the
      configuration differs from `config_public` (`model_id` apart), and the driver's configuration choice takes
      the file (otherwise the launcher would not be used). The shipped configuration of p = 0.006 is
      `config_qec_decoder_r9_fp8`. The program is `g_dump.py add-configs`, a process of its own with the sys.path
      discipline of `reference_dump.py`; the dump is `g_dump.py dump`, which runs `reference_dump.main()`
      unchanged after making the added file the one its configuration choice knows.
  18. The power (section 2). "A number of discordant shots fixed at its expected value": with E_M expected errors
      of the matcher (F's rate at the same p times the shots of the order; for G2 the guessed rate times
      8,000,000), b the share of them on which the pipeline is wrong too (F's: 65/276 at p = 0.0015, 20/88 at
      p = 0.001) and R the true ratio, n01 = (1 - b) E_M and n10 = (R - b) E_M; m is n10 + n01 rounded to the
      nearest integer and each discordant shot is "pipeline wrong only" with probability n10 / (n10 + n01). The
      lower ends of F's intervals are taken as computed from F's counts, not as rounded. Recomputed exactly by the
      pure self-checks, to four decimals: G1 at p = 0.0015, 0.9812 (section 2: about 0.97), and 0.5336 at the
      lower end (about 0.55); at p = 0.001, 0.9997 (above 0.99), and 0.8850 at the lower end (about 0.9). G2 at
      7e-6 and ratio 1.5, 0.5451 (about 0.45); at 4e-6, 0.2234 (about 0.25); at 1e-5, 0.7141 (about 0.7); at 7e-6
      and ratio 1.3, 0.1512 (about 0.2). G3 at ratio 1.3, 0.8431 (about 0.8); at 1.2, 0.4470, and at 0.8, 0.5912
      (about one half each). Where these differ from the hand estimates, this entry is the correction that
      section 2 foresees; the summary prints both.
  19. A precision on the seeds (section 2), not a reading. The Stim seeds that `reference_dump.py` derived in
      session 1 for the sampled shots of rule 1 at d = 9 (21,170,414 and 21,170,415 at p = 0.003; 21,170,714 and
      21,170,715 at p = 0.006) lie between the ranges of this plan and coincide with none of its seeds (the pure
      self-checks assert it); they were seeds of other circuits, at p = 0.003 and 0.006. Corrected by the
      implementer the same day, before this entry was handed over: a draft of the entry, the text with SHA-256
      a23be7f9fd653e01cf40b8d4369da691e845429d45ec46fe975c1bb2913fe7ba, gave four wrong numbers here (21,170,144,
      21,170,145, 21,170,174 and 21,170,175: the factor 10 of the driver's formula was left out) and worded the
      last limit of item 15 less exactly; nothing else differs between the two texts.
- 2026-11-26, a sixth time, the same day, before any shot, after the programs of G were written and before they
  were read by anyone else or sent anywhere (the sixth text with the implementer's readings is kept in
  `versions/planG_sixth_text_with_readings_2026-11-26/`, SHA-256
  5a92737f695dc904c87112c4ce9a035c121c879543aa538783d463e1b29c0db4). Reason: the implementer's warning that the
  cap of 40,000 double-precision passes is reached in G-B if more than 5 % of the shots have a decision inside
  the margin and in G-C if more than 6.6 % do, and that an order stopped by a cap has no result. That fraction
  was 0.3 % to 0.7 % for the Fast model at d = 9 at these p; it is not known at d = 11 and it is not known for
  the Accurate model, whose search at d = 13 had about 3 % of its candidates inside the margin. Changed, in
  section 3 only: for G-B and G-C, at most 100,000 double-precision passes (was 40,000) and at most 600,000
  passes of NVIDIA's module (was 250,000). G-A is unchanged. No question, order, number of shots, seed, limit,
  level, pair, outcome or stop changes. The total of NVIDIA's caps named in section 0 becomes 1,350,000 passes;
  the argument of section 0 does not depend on that number.
- 2026-11-27, an eighth time, before any shot, after the two independent readings of the programs of G
  (`reports/51_review_measure_g_code_core.md` and `reports/52_review_measure_g_code_vendor.md`: "must be fixed
  first"; together 2 blockers, 7 major, 25 minor, all of the programs) and before anything was sent anywhere (the
  seventh text is kept in `versions/planG_seventh_text_2026-11-26/`, SHA-256
  8c17f79971b7bb79a6347069f6f7f63feb08c796d0789d02efc6d87092520766). The programs were corrected; three readings
  that the code had left outside this section, and one change, are fixed here. No question, order, number of
  shots, seed, limit, level, pair, outcome or check that stops changes.
  20. Who failed in the vendor step (completes reading 11). "NVIDIA's code did not complete" is said only of a
      failure recorded inside one of NVIDIA's five runs (by the driver's own record, or an output of that run that
      is missing or has the wrong shape), of a dump or a comparison that ran out of its minutes (its elapsed time
      reached its limit, which the run script measures: an exit code 124 or 137 alone does not say it, since the
      kernel's out-of-memory kill gives 137 too), or of an order for which no time was left. Every other failure in
      the vendor step is an unexpected error of a program, and section 5 gives G.07 for every order of the run: the
      program that writes the file for NVIDIA's code or the one that reserves its rows in the ledger failing in
      any way, their time limits included; a comparison killed before its limit; a dump that ended by itself before
      any of NVIDIA's runs was recorded (no record of the dump, or no record of the case: the driver stopped on our
      arguments or our file, or crashed outside NVIDIA's runs); the guard that ends the dump if the driver would
      run NVIDIA's code with another configuration than the added file; the list of the orders that go to NVIDIA's
      code not readable. An index of the file that cannot be read after it was written, and a tracked file of
      NVIDIA's clone that changes during the dumps, are defects (G.07 for every order of the run). Where a choice
      was open the reading takes the one that gives a sentence less often.
  21. Two cases that the text did not name. An order cut before its first block was closed has no shot: it gets
      G.07 ("no shot was made") and is not sent to NVIDIA's code. After a kill from outside during the vendor
      step, an order whose comparison left nothing gets G.07 without the counts of our implementation, since they
      are given only "if ... no check failed" and the checks on its rows were not all made.
  22. Exit 15 is a run (section 5: "After exit 15 ... G.07 is said for every order of that run"), also when it
      comes before the first block (the port check, or a logit of the screen that is not a finite number at stop
      rule 2): its ledger is spent and a later start of it refuses. A failed port check could otherwise be sent
      again on another machine until it passed. A refused start (section 5) is not a run: its summary decides no
      outcome and says so, and the refusal of a run already made points to the start that made it.
  The change, in section 3: the caps of NVIDIA's module become 410,000 passes in G-A (was 150,000) and 1,010,000 in
  G-B and in G-C (were 600,000), so that in every run the cap of double-precision passes is reached first whatever
  the shots give: a shot of E is at most one row per basis, five passes per row and basis, with the zero-syndrome,
  warm-up and minimum rows added (in G-A, 402,578 passes at most). Before this text an order 2 of G-A could have
  lost its vendor's outcomes, and with them its confirmation, to that cap while its shots were all counted, if
  the shots of E had been about three times as dense as in F. The total named in section 0 becomes 2,430,000
  passes, about 630 times the 3,857 that remain under rule 3's cap for the Fast model; the argument of section 0
  does not depend on that number. Also changed in section 0: that number, which the sixth text had left at
  650,000. With F's densities G-A still needs about 48,000 passes of NVIDIA's module.
