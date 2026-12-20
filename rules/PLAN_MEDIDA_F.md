# Plan of measurement F: sampled logical error rates of the pipeline and of the matcher at lower p

Written on 2026-11-25, before any code of this measurement was written or run. Second text, of the same day
(section 6 says what changed and why), after the independent reader's gate; no shot of the measurement had been
made. Author's decision: 2026-11-25 ("por
favor vamos con todo al maximo nivel ... antes de hacer A"; `reports/39_si_del_autor_refuerzo_2026-11-25.md`), with
this condition, stated to him and accepted: **F is a separate study, a measurement with its own rules, its own
plan and its own count, and the paper says so; it does not raise the cap of rule 3 and adds no candidate to the
searches.**

**This plan is written AFTER all the results of sessions 1 to 6 were seen, and because of them.** The paper says
so wherever it reports this measurement.

## 0. Why this is not part of the audit's budget, and who checks that

Rule 3 of `REGLAS_DE_PARADA.md` caps the candidates of the search: "Como mucho 500 000 candidatos por modelo ...
No se amplía el tope después de mirar." A candidate is a fault set that a search chooses and evaluates. The cap
exists so that a search cannot go on until it finds something. This measurement chooses nothing: it draws shots at
random from the circuit, with seeds, numbers of shots and statistics fixed below, and reports every count. The
shots of rule 1 (40,000 for the Fast model) were sampled in the same way and were never counted in rule 3.

Two things must nevertheless be said, and the paper says them: (i) from session 3 on, the plans counted every
forward pass of the Fast network in the ledger of rule 3, and the paper's appendix said so; the passes of this
measurement are counted in a ledger of their own, not in that one; (ii) this measurement was decided after the
results were known.

**The whole precedent.** The argument from rule 1 is the favourable half. The other half: in sessions 5, 6 and 7
the inputs of the port checks, sampled shots among them, and in session 7 the two passes of stop rule 2, WERE
charged to the ledger of rule 3 (3,600; 400; 2). In this measurement the same kinds of pass (the port check and
stop rule 2: 1,604 passes) and every pass on a sampled shot are not charged to it. Under the convention of
sessions 3 to 7, 6,835 passes remained when this plan was written; this measurement makes several thousand times
that number. It may run only because a sampled shot is not a candidate. The price is that the sentence "every
forward pass of the network was counted" is no longer true of the Fast network as a whole: the paper limits it to
the stages of the audit and gives the count of this measurement beside it, the two never added.

**Gate.** Before anything of this plan runs, an independent reader, who did not write it, reads this plan against
`REGLAS_DE_PARADA.md` and the earlier plans and says whether running it is compatible with rule 3 and with what the
earlier plans promised. If the reader says no, nothing runs, the author is told, and the measurement is left for a
later, separate work. The reader's text is kept in `reports/`.

The reader's text is `reports/44_review_measure_f_round1.md` (2026-11-25). Its verdict: run only with conditions.
This second text carries those that belong to the plan; those that belong to the paper are listed in section 4.

## 1. The question

At d = T = 9, for the Fast model, at noise strengths below those of the vendor's tables (0.006 and 0.003): on the
same sampled shots, does the pipeline (pre-decoder, then PyMatching) make more, fewer, or as many logical errors
as PyMatching alone?

At d = 9 three-fault failing sets are certified, and the test shots of rule 1 gave 528 against 607 logical errors
at p = 0.006 and 28 against 25 at p = 0.003 (pipeline against matcher, 20,000 shots). The question is what happens
below.

## 2. What is measured, fixed now

Circuits: the memory experiment of the audit (`src/circuit.py`), d = T = 9, bases X and Z, at each p of the table.
The matcher: PyMatching 2.4.0 built from the decomposed detector error model of the circuit at the same p, as in
the audit. Shots: sampled from the circuit with Stim 1.16.0's compiled sampler, in blocks of 100,000. Block i
(i = 0, 1, 2, ...) of the p of order k (k = 1 to 4 in the table) and of basis b (0 for X, 1 for Z) has the seed
20277000 + 100000 x k + 50000 x b + i. The seeds used are stored. (The first text had the base 20267000; section 6
says why it was changed before any shot.)

| order | p | shots per basis (maximum) |
|---|---|---|
| 1 | 0.003 | 1,000,000 |
| 2 | 0.002 | 3,000,000 |
| 3 | 0.0015 | 6,000,000 |
| 4 | 0.001 | 20,000,000 |

Within a p, the two bases alternate block by block. **Time.** Each p has a limit (30, 60, 110 and 260 minutes);
with the set-up, the self-checks, the port check and the summary the steps of the session add up to 536 minutes.
A p whose limit ends is cut at the end of the block in progress and reported with the shots made. No block is
started that could not be finished, with the double-precision passes then waiting, before the end of its step. A
cut depends on the clock and on how many shots had to wait for double precision (the discordant ones and the
sampled in-margin ones), never on which of the two decoders erred: a shot on which only the pipeline is wrong and
a shot on which only the matcher is wrong cost one pass each. The sign test, which is conditional on the number
of discordant shots, stays exact; the intervals of the two rates assume a number of shots fixed in advance and
are nominal to that extent. No p is added, repeated or extended after results are seen. **One run:** the
measurement is not resumed and not repeated.

For every shot: o, the true logical flip (from the sampler); M, PyMatching's prediction on the detection events; P,
the pipeline's prediction (pre-decoder, residual, PyMatching on the residual, frame). Four counts per (p, basis):
both right; pipeline wrong only; matcher wrong only; both wrong.

**Arithmetic, and what is re-evaluated.** The pre-decoder is evaluated by the single-precision port of my copy on
the graphics card (`src/screen_torch.py`, the "screen" of sessions 4 to 6), after a port check at d = 9 (100
sampled shots per basis and p, the limits of session 6: a difference stops the session). Then, in double precision
with my copy (the one validated against the vendor's code by rule 1):
- every shot on which the screen's pipeline and the matcher differ (pipeline wrong only, matcher wrong only) is
  re-evaluated, and its counts are those of double precision;
- of the other shots that have a screen decision inside the margin of rule 1b, a sample fixed by a hash of the
  shot (1 in 10; all of them if they are fewer than 20,000 per p) is re-evaluated, and the number whose outcome
  changes is reported, with what it implies for the shots not re-evaluated.
The counts are therefore those of my double-precision copy on the discordant shots, and those of the screen
elsewhere; that the screen did not hide a discordant shot rests on the sample and on the measured agreement, not
on a proof. The vendor's 16-bit runner is not what is measured: rule 1 compared it with my copy at p = 0.006 and
0.003 only.

**What follows from the sample, fixed now.** Re-evaluating a discordant shot can only remove it from n10 or n01;
a concordant shot whose outcome changes in double precision would join them and is not moved. So for each p the
summary gives three pairs (n10, n01): (i) the final ones (double precision on the discordant shots); (ii) the
screen's alone; (iii) the final ones plus, per direction, the changes implied for the concordant in-margin shots
that were not re-evaluated (the changes observed in the sample, scaled by the inverse of the sampled fraction).
**F.01 or F.02 is said for a p only if the test rejects, in the same direction, for all three pairs; otherwise
F.03 is said, with the three p-values.** The ratio and its interval are given for pair (i).

**Stop rule 2** (zero syndrome: no correction) is checked before the shots. **NVIDIA's code is not run** in this
measurement (it runs on certified candidates only).

## 3. The count of this measurement

A ledger of its own (`f_ledger.json`): shots screened, double-precision passes, per p and basis, written before
each block. Its caps are the numbers of section 2 (60,000,000 screened shots; at most 400,000 double-precision
passes; if that second cap is reached the session stops and says so). The 800 inputs of the port check, through
the screen and through my copy, and the passes of stop rule 2 are in this ledger too. The ledger of rule 3 is not
read, written or changed by any program of this measurement.

## 4. What is reported, whatever the outcome

Per p and basis, and for the two bases together: shots made; the four counts; the logical error rates of the
pipeline and of the matcher with exact 95 % binomial intervals; the discordant counts n10 (pipeline wrong only)
and n01 (matcher wrong only), the exact two-sided binomial test of n10 against n01 (the sign test on discordant
pairs), and the ratio of the two rates with a 95 % interval obtained from the exact interval for n10/(n10 + n01).
That interval is conditional on the number of discordant shots and on the number of shots on which both are
wrong, and is called conditional wherever it is given. The tests per basis are descriptive: only the test of the
two bases together decides a sentence. The 20,000 shots of rule 1 are not pooled with these.
The re-evaluation counts; the shots whose outcome changed; times; seeds; hashes of this plan and of the code.

Sentences fixed now, per p (two bases together):

- F.01 if the test rejects at the 5 % level divided by four (four values of p) and n10 > n01: "at p = ..., d = 9,
  the Fast pipeline made more logical errors than PyMatching alone on the same shots: ... against ... in N shots;
  ratio ... (95 % interval ...)";
- F.02 if it rejects and n10 < n01: the same sentence with "fewer";
- F.03 otherwise: "at p = ..., the difference is not significant at this sample size: ... against ... in N shots";
- F.04 a p that was cut is given with the shots made and the words "cut by its time limit";
- F.05 if the pipeline is worse at the lower values of p and better or equal at the higher ones, the paper may say
  that the two rates cross between two named values of p, in this sample, at d = 9; it gives no crossing point
  beyond that bracket and fits no curve.

If F.05 is used and the difference at the higher p is not significant, the sentence says so: it is then a
change of sign in the sample.

Not said, whatever the outcome: anything about other distances, other models, other noise models or the vendor's
deployed arithmetic; that the certified failing sets cause the difference (the measurement does not identify the
faults of a shot); any extrapolation in p or in d. Also not said: (i) that this measurement meets, decides or
redefines criterion (b) of rule 5, whose outcome stays as the paper's appendix gives it; (ii) that it was foreseen
by `REGLAS_DE_PARADA.md` or is a stage of the audit; (iii) that every forward pass of the Fast network was counted
against the cap; (iv) anything drawn from a single shot: no shot of this measurement is turned into a fault set, a
candidate, a hit or a certified case, and none seeds a search, in this paper; (v) that a number published by the
vendor is contradicted: its tables stop at p = 0.003, and three of the four values of p here lie below them.

**In the paper** (conditions of the reader): the measurement has a section of its own, headed as a separate
measurement decided on 2026-11-25 after and because of the results of the audit, with the digest of this plan;
wherever one of its results is given, the abstract included, the same sentence says that it was not part of the
rules written in advance. The two ledgers are given side by side and never added. The sentence of the appendix on
"every forward pass" is limited to the stages of the audit. The sentence "they are not a comparison of logical
error rates" stays, limited to the certified sets. No other sampled measurement (another p, d or model, or more
shots) is added to the paper after the results of this one are seen.

## 5. Self-checks, exit codes, what it does not do

Before the session is sent to the graphics card, its self-checks run on their own in a notebook without one, with
a random network of the Fast architecture and small numbers of shots, and must pass there. They include: the four
counts add up to the shots; the same seeds give the same shots; the pipeline's prediction of a shot equals that of
`pipeline.run_pipeline` in double precision on a sample; the statistics on made-up counts with known answers.
Exit codes: 0 all four values of p ran to their number of shots; 14 at least one was cut; 10 stopped early; 11
rule 2; 15 the screen disagrees with my copy (in the port check, or on any shot re-evaluated).

**What may be said after a stop, fixed now.** After exit 15 no sentence is said for any p. After exit 10 (the cap
of double-precision passes, a signal, the notebook killed from outside), a p whose status is "complete" or "cut"
keeps its sentences, and the p that was in progress has none. Nothing is resumed or repeated.

It does not search, choose or keep fault sets; it does not evaluate any candidate of rule 3; it does not run
NVIDIA's code; it does not change any rule, threshold or definition; it makes no claim beyond section 4.

## 6. Record of changes to this plan

- 2026-11-25, the same day, before any shot of the measurement (the first text is kept in
  `versions/planF_first_text_2026-11-25/`, SHA-256
  2dc8a2e7f0f10bb0a46b11a163961d1b35c3b90821e40c4dc115565d2f50d4a1). Reason: the independent reader's gate and
  review, `reports/44_review_measure_f_round1.md` (verdict: run only with conditions; in the code two blockers,
  three major and ten minor points). Changed:
  - section 0: the whole precedent (port-check inputs and stop rule 2 were charged to rule 3 in sessions 5 to 7);
  - section 2: the session's steps add up to 536 minutes (the first text said "8 hours", which the four limits
    and the checks cannot fit); what a cut depends on; no block is started that could not be finished; one run;
    the rule for the sample of re-evaluated concordant shots and the three pairs of counts (the first text
    reported the sample and fixed no consequence);
  - section 2, the seeds: base 20277000 instead of 20267000 (see the facts below);
  - section 3: the port check and stop rule 2 are in the measurement's ledger;
  - section 4: the interval of the ratio is conditional; the tests per basis are descriptive; no pooling with the
    shots of rule 1; five more things not said; what the paper must do; no other sampled measurement afterwards;
  - section 5: exit 15 covers every re-evaluated shot; what may be said after exit 10 and 15.
  Precisions (readings fixed by the implementer before any shot, `reports/41_measure_f_implementation_notes.md`,
  section 3, and judged in `reports/44`, section 6), adopted except where this text says otherwise: the hash that
  fixes the sample is of the shot's identity (order of p, basis, block, index), not of its content; "fewer than
  20,000 per p" counts the concordant in-margin shots of the two bases together and is decided when the p ends;
  the test rejects when its p-value is below 0.0125; in F.05 "worse" means that F.01 holds and "better or equal"
  that n10 is not above n01; the port check uses the seeds 20266910 to 20266941; the versions must be Stim
  1.16.0 and PyMatching 2.4.0 or the session refuses to start.
  **Facts to be said with the result.** (a) The gate of section 0 was not kept in time: on 2026-11-25 at about
  20:00 UTC, before the reader's text existed, the coordinator sent a new version of the code dataset and ran the
  self-check notebook of section 5. It ran random networks only; the released weight file was parsed and never
  evaluated; no shot of the measurement was made and nothing was counted. (b) Those self-checks sampled the real
  circuits at p = 0.003 and 0.002 with the first text's seeds of blocks 0 and 1 (39 small blocks of 192 to 400
  shots), and their log shows PyMatching's errors on them (0 to 2 per block); no outcome of the Fast pipeline on
  them exists. For this reason the base of the seeds was changed, so that no shot of the measurement has been
  drawn before, and the self-checks now use a base of their own. Not changed: the question, the distance, the
  model, the four values of p, the numbers of shots, the limits of the four p, the level, the sentences F.01 to
  F.05, the caps.
