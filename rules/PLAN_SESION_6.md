# Plan of session 6: failing sets of five to eight faults of the Fast model at d = 17

Written on 2026-11-22, before any code of this session was written or run. Third text, of the same day (section 9
says what changed after the independent readings of the first text and of the code, and why). Nothing of the plan
had run when any of the three texts was written.
Author's decision: 2026-11-22 ("has el punto tres": the option offered to him as "a search for sets of 5 to 8
faults at distance 17, with the 54,208 evaluations that remain of the cap"; `reports/34_si_del_autor_sesion6`).

This plan is written AFTER the results of session 5 were seen. Session 5, part B, found no failing set of two to
four faults of the Fast model at d' = 17 and 21 among 100,000 candidates per distance (`reports/32`). That null is
the reason for this session. The paper says: that this search was decided on 2026-11-22, after and because of the
null of session 5, whose plan excluded sets above four faults; that d = 17 and not 21 was chosen for the budget,
so that five to ten faults at d = 21 stay unsearched; that the families were chosen knowing where session 5 had
and had not found failing sets; that the question of `REGLAS_DE_PARADA.md` names d = 9 and 13, and d = 17 lies
outside it, as in session 5; and that this is the last search of the Fast model: after it and its reserves the
ledger of rule 3 is full. Nothing in this plan changes a rule, a threshold, the cap, or the definition of a hit or
of a certificate.

Rules: `REGLAS_DE_PARADA.md`, SHA-256 `e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a`, as
accepted on 2026-11-16. The programs of this session pin the SHA-256 of this plan and refuse to start if it
differs.

## 0. The question, and the inputs

**Question.** At d = 17 (T = 17 rounds), where half the code distance is 8.5: among the subsets of five to eight
mechanisms of one minimum-weight logical path per basis, is there one on which the Fast pipeline is wrong and
PyMatching alone is right, and what is the smallest number of faults of such a set that this search finds and
certifies?

**Inputs** (each checked by SHA-256 before anything runs; a difference stops the session):

| input | what it gives | SHA-256 |
|---|---|---|
| `REGLAS_DE_PARADA.md` | the rules | `e93c4866…58245a` (above) |
| this file | the plan | pinned in `src/s6_core.py` |
| the Fast weight file | the network | `22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05` |
| `compare_fast_d9_summary.json` of session 1 | "RULE 1 PASS" and the margin of the Fast model | `cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433` |
| `s5b_rule3_ledger_fast.json` of session 5, part B | the prior of rule 3: 132,857 + 312,935 = 445,792 | `5a6ea5a692c225cb952b9808d013842f2238a26762ba9feaf28ea903982db115` |
| `s5b_fast_d17_summary.json` of session 5, part B | the SHA-256 of the four circuits at d' = 17, the numbers of mechanisms, W_min | `532b100ff9a2e00b083412b39d5a0673098ed6b6bee0b05aa2ba8c5ecf58809b` |
| `s5b_fast_d17_X_paths.json`, `s5b_fast_d17_Z_paths.json` of session 5, part B | path 1 of each basis at d' = 17 | `205e0322e1758126c139e0512c5f4c69015bdd5673ad6bc25aa53f03347f21ad`, `87f965f789bf82c4764d5234ef15420b140f18e302277fb2b451a17c3fc470b4` |

The four circuits at d = 17 must have the SHA-256 that session 5, part B, recorded (X basis: `e778f3e0…f5f479a`
at p = 0.006, `4f03e697…1f6b451` at p = 0.003; Z basis: `ac7334d4…696915e` and `aae2f9c2…bbe2929`; in full in
the input file), and the undecomposed models 94,839 (X) and 94,838 (Z) mechanisms; otherwise the session stops
before any pass. Every mechanism index of this plan is a position in the undecomposed model at p = 0.006.

Libraries: those of session 5, part B (Stim 1.16.0, PyMatching 2.4.0, gmpy2 pinned 2.2.1, the hosted image's
PyTorch, which is whatever Kaggle serves that day: it is recorded, and the port check is its test), installed by
`vm/setup.sh`. numpy's version is recorded (session 5, part B, ran 2.1.3): the stream of `Generator.choice` is not
promised across versions, so the indices drawn are stored in the small results. `src/s5a_radius.py` (part A's
module for the matcher's guarantee) must be present: the session refuses to start without it. NVIDIA's repository
at commit `12bbeb13c5cfc1a064171ac91b07aea61f2eaae8` is cloned only if the search finds hits, and runs on hits
only.

## 1. What is searched

Fast model, d' = 17, T = 17, both bases, p = 0.006 and 0.003. A **candidate** is a set F of 5 to 8 distinct
mechanisms of the undecomposed model of one basis at d' = 17; its canonical form is the increasing list of its
indices. Candidates are deduplicated as sets within a basis across all families. 39,128 candidates in all.

**Path 1.** In each basis, path 1 is the exact minimum-weight logical path of the plain Dijkstra search on the
matcher's graph at p = 0.006, each edge mapped to its undecomposed mechanism (the most probable if several), as in
PLAN_SESION_5.md section 2. Session 5, part B, computed and stored it (`kept[0].mechanisms` of the two input
files); it has 17 mechanisms in each basis. "Path order" below is the order of that stored list, which is the
order of the walk and is not increasing:

- X basis (weight 64.03748875113983): 2447, 2418, 2811, 3154, 3497, 3840, 4183, 4526, 4869, 5212, 5555, 5898,
  6241, 6584, 6927, 7270, 7554;
- Z basis (weight 64.5631147661998): 9063, 8989, 8895, 8806, 8712, 8623, 8529, 8440, 8346, 8257, 8163, 8074, 7980,
  7891, 7796, 7717, 7726.

It is one minimum-weight logical path per basis, not a representative one: the next paths that session 5 found in
the X basis are heavier by 3 parts in a million. This session computes path 1 again by the same procedure (no
randomised run of the path finder) and compares its mechanisms with the stored list. A different set of
mechanisms, or the same set in another order (the reverse included), is a defect and stops the session (exit code
13) before any candidate is screened. The session also checks that the 17 mechanisms, added up, give an empty
syndrome and flip the observable, and prints the rounds and positions in which they lie. (Session 5, part B,
evaluated all subsets of two to four mechanisms of these two paths; none is a hit.)

**Families**, in this order; within a family, basis X then basis Z:

| order | family | what | candidates (X + Z) |
|---|---|---|---|
| 1 | A7 | a uniform random sample without replacement of 400 of the C(17,7) = 19,448 subsets of seven, per basis | 800 |
| 2 | A8 | a uniform random sample without replacement of 300 of the C(17,8) = 24,310 subsets of eight, per basis | 600 |
| 3 | R7 | the subsets of seven obtained by removing one mechanism from a hit of A8, at most 300 per basis | at most 600 |
| 4 | A5 | ALL subsets of five mechanisms of path 1: C(17,5) = 6,188 per basis | 12,376 |
| 5 | A6 | ALL subsets of six mechanisms of path 1: C(17,6) = 12,376 per basis | 24,752 |

A5 and A6 are enumerated in the order of `itertools.combinations` over the path's mechanisms in path order.

The order is the positive control first. A7, A8 and R7 are 2,000 candidates at most and are the families in which
hits are expected; if the allowance of double-precision evaluations (section 3) or the time ended before them, the
session would have no failing set and no evidence that it could find one. If the allowance ends early in this
order, what is lost is the end of A6, and the paper then says "the first m in the order of enumeration" for the
basis concerned (section 5).

**The samples A7 and A8.** For size k and basis b, the list of all subsets of size k in the order of
`itertools.combinations` over the path's mechanisms in path order is indexed from 0. The sample is
`numpy.random.default_rng(seed).choice(C(17,k), size=n, replace=False, shuffle=True)`, and the candidates are
evaluated in the order in which `choice` returns them, so that a search cut before its end leaves a uniform sample
of what it evaluated. Seeds: A7 20266003 (X), 20266004 (Z); A8 20266005 (X), 20266006 (Z). The indices drawn are
stored.

**Family R7** (no random number, no score). After A8 of both bases: for each hit of A8 of the basis, in evaluation
order, its eight subsets of seven mechanisms, in the order of `itertools.combinations` over the hit's mechanisms in
path order; a subset already evaluated in any family is skipped and not counted; the family ends at 300 candidates
of the basis or when the hits of A8 are exhausted. A "hit of A8" is here a candidate of A8 that is a hit in double
precision (every screen hit is re-evaluated before the next batch, section 3). R7 is adaptive: it looks for
seven-fault failing sets inside the eight-fault ones that the sample holds, because a sample of 2 % of the subsets
of seven would probably miss them if they are few. Its counts are descriptive and estimate no fraction. If A8 of a
basis has no hit, R7 of that basis evaluates nothing.

**What is not searched, and why it is said now.** No candidate leaves path 1: there is no mutation family in this
session. The first text had one (10,624 candidates); the independent reading showed from the project's own data
that its seeds were chosen by a score unrelated to failure, that its chains hardly move, and that it gave 0 hits
in 19,510 candidates at d' = 17 in session 5 (`reports/34_review_plan6_round1.md`, M3), and that the candidates
are better spent on making size six exhaustive. The price is stated in section 5: in two of the three earlier
searches the smallest failing set found off the logical paths had one fault fewer than the smallest on them.
Families T and D of the earlier sessions are not used: all their candidates have at most four faults.

**Why five and six are exhaustive.** At d' = 13, each of the six X paths that session 5 examined has exactly one
failing subset at its smallest failing size (one of 715 subsets of four), and the Z paths none: at the smallest
failing size the failing subsets of a path are one or a few, which a sample would probably miss.

## 2. The ledger (rule 3)

The ledger counts what session 5 counted, the reading that searches less: every forward pass of my copy of the
Fast network (the screen, the double-precision evaluations, the re-evaluation of a hit before rule 4, R4.3's two
passes per hit) and NVIDIA's module on the hits (5 per row, basis and p). Counted apart, as before, and printed
with their sum beside the ledger: the stop-rule-2 passes (4), `confirm_hits.py`'s own pass (one per hit of the
list) and NVIDIA's warm-up rows. Prior: 445,792 (session 3: 131,291; session 5, part A: 1,566; part B: 312,935).
54,208 remain.

| use | passes |
|---|---|
| port check of the screen (100 inputs per basis, screen and double precision) | 400 |
| candidates, screened once each | 39,128 |
| double-precision evaluations of the search (screen hits, decisions inside the margin, the 1 % sample): at most | 5,500 |
| rule 4: one double-precision re-evaluation per hit of the list of section 4 (128 per basis) | 256 |
| R4.3: two interval passes per such hit | 512 |
| NVIDIA's module on those hits: 5 per row, basis and p; 256 rows per basis with hits (the hit rows repeated to 256, as in sessions 2 to 5) | 5,120 |
| **total planned for session 6** | **50,916** |
| reserve 1: only for a repeat of R4.2 (section 4) | 2,692 |
| reserve 2: a later run of the deposit's verification script (its third level) on a sample of at most 200 of the sets certified in session 5, part B, and in this session, 3 passes per set; before that, only for a repeat of R4.2 | 600 |

445,792 + 50,916 + 2,692 + 600 = 500,000. Every run of this session opens the same ledger; its prior is 445,792
plus what earlier runs of this session counted. In every run but the repeat of R4.2 the guard refuses a pass that
would take the session above 50,916. NVIDIA's rows are counted when they are reserved, before its code is
launched: a run of its code that crashes is already paid. The repeat of R4.2 counts NVIDIA's rows only, under a
use of its own; its guard is 54,208. It is made only for the whole list (never one basis of two), and only if its
rows (256 per basis with hits, times 2 values of p, times 5) fit in 54,208 minus what the session has counted. It
takes first what is unused of the 50,916, then reserve 1, then reserve 2. If it takes one pass of reserve 2, the
deposit's script is not run at its third level on any set of session 5, part B, or of this session, and the paper
says so. The reserved run of the deposit's script will have its own dated entry in the plan that governs it.
Unlike session 5, the passes outside the table have a use; it is these two and no other.

## 3. How a candidate is evaluated, and what is a hit

As PLAN_SESION_5.md section 3, at the one distance d' = 17:

- the float32 screen is the port of `src/model.py` used in sessions 4 and 5, loaded with the Fast weights. Its
  port check runs on 100 inputs per basis: 30 shots sampled at p = 0.006, 30 at p = 0.003, 20 subsets of five to
  eight mechanisms of path 1 (five of each size), 19 symptoms of five to eight random mechanisms of the model and
  the zero syndrome; seeds 20266051 (X), 20266052 (Z); limits Delta_near <= 1e-3 and Delta_all <= 0.01. The margin
  is that of the Fast model, 0.014380839148401492. (Session 5 ran the same port with 300 inputs per basis at this
  distance and passed; the limits are checked again on every candidate that the search re-evaluates.) The inputs
  of the port check are not candidates and are not stored as such;
- re-evaluated in double precision: every screen hit, every candidate with a screen decision inside the margin,
  and the 1 % sample defined by SHA-256 of the candidate's canonical form as in PLAN_SESION_4.md. Candidates are
  screened in batches of 256, and the re-evaluations of a batch are made before the next batch is screened, screen
  hits with fewest faults first, then decisions inside the margin, then the sample. No batch is screened unless
  256 evaluations of the allowance of 5,500 are left, so that every candidate of a screened batch can be
  re-evaluated; the search then ends there ("the allowance ended", counted), and at most 255 evaluations stay
  unused. The allowance is over all runs of the session. Hit fractions are reported over completed batches;
- the session stops (exit 15) if Delta_near > 1e-3 or Delta_all > 0.01 on any re-evaluated candidate, or if a
  decision outside the margin differs between the screen and double precision;
- stop rule 2 is checked at the start (zero syndrome, both bases, my copy in double precision and the port);
- two independent paths from a candidate to its detection events on 200 evaluated candidates per basis (seeds
  20266041 (X), 20266042 (Z)) and on every hit of the list of section 4;
- checks after the families, before rule 4: every candidate of A5 to A8 and of R7 is a subset of path 1 of the
  stated size; A5 has 6,188 and A6 12,376 distinct sets per basis when they ended; no index of a sample is drawn
  twice; every candidate of R7 is a hit of A8 less one mechanism. A failure is a defect (exit code 13).

A **hit** is a candidate on which, in double precision, at p = 0.006 or 0.003, the pipeline's prediction is wrong
and PyMatching alone is right. Candidates on which both fail, and candidates on which PyMatching alone fails, are
stored with their members (every one of them). The small results hold every candidate: basis, family, members,
size, the index of its subset, the outcome of the pipeline and of PyMatching alone at each p, the score s, the
smallest |logit| of a decision and its precision, and whether it was re-evaluated and why.

## 4. Demonstration (rule 4), only on hits

One list for the three certificates. The list of a basis: its first 128 hits by (number of faults, evaluation
order in the basis, which is the record number of the search). The steps run in the order R4.2, R4.3, R4.4, as in
sessions 4 and 5. R4.2 takes the whole list. R4.3 and R4.4 take the hits by number of faults and, inside one
number of faults, 25 from X then 25 from Z in turn, each in the order of its list; a basis with none left at that
size is skipped. Hits beyond the list are counted by size and are failing sets of my copy only.

1. **R4.2** (NVIDIA's module as shipped and its unmodified program, on the hits of the list only, with the
   `--no-zero-row` switch). Its hard checks (identical circuit, network input, PyMatching-alone decision and
   double-precision decisions) are the first comparison of my copy with NVIDIA's code at d = 17. NVIDIA's code has
   never been run by this audit at d = 17. R4.2 has three outcomes. (a) It ran: every case of the dump is
   complete and the comparison ended with its code 30 or 0. (b) A hard check failed (the comparison's code 1): a
   defect; the session stops (rule 1). (c) Anything else (NVIDIA's code could not be prepared; the dump crashed,
   was cut by its limit, or is incomplete in a basis, a p or a mode; the comparison ended with 7 or 9): R4.2 is
   "not decided" for EVERY hit of the list, and R4.3 and R4.4 run. A dump that is incomplete certifies nothing,
   whatever the comparison says of the cases that did run: no (hit, p) counts as held before R4.2 has the outcome
   (a). What the comparison found on the cases that ran is reported as information. The one further run of
   section 5 may then repeat
   R4.2 on the whole list, with `confirm_hits.py` and my copy unchanged (their SHA-256 compared with the first
   run's) and with changes only in the arguments of the driver or in the run script, written in section 9 before
   it; the same run decides what R4.3 and R4.4 left "not decided". There is no third run: a later run of any kind
   (one that screens nothing, or the repeat of R4.2) is the one further run, and the programs refuse another. In
   that run the passes that R4.3 and R4.4 still need are counted after the repeat's rows, and the split of the
   reserves that counts is the final one, which the summary prints. The repeat is made only
   if the cap leaves room for it (section 2); if it does not, the hits stay with the two proofs R4.3 and R4.4 and
   are not certified. Fixed now: `--batch-exact 64` (session 5 had 64 configured for d' = 21 and 128 for d' = 17,
   and passed neither: NVIDIA's code ran at d = 13 only, with the default; the double-precision tier at d = 17 is
   new), `--margin 0.014380839148401492`; of the 40 minutes, 10 for the set-up, 20 for the dump, 10 for the comparison.
2. **R4.3** (rigorous interval certificate, MPFR through gmpy2 pinned 2.2.1, under the memory guard of session 4):
   120 minutes in all, with a checkpoint after every hit. Hits not reached are "not decided" (counted). A
   certificate that the memory guard interrupts is repeated after the restart, and its passes are counted again
   (section 7, d).
3. **R4.4** (exact class weights with PyMatching's discretisation bound, up to 24 events; 20 if memory requires
   it, as in session 5): every hit of the list at each p, 40 minutes, the comparison with the matcher's guarantee
   (W_min/2, on the part of the graph that carries the observable, by part A's module only) included, after the
   certificates. A hit whose raw or residual syndrome has more events than the limit, or that is not reached, is
   "not decided".

A hit is a **certified failing set** at p if R4.2, R4.3 and R4.4 hold at that p.

## 5. What is reported, whatever the outcome

Candidates per family, basis and size; hits per family, basis and size, at either p and at each p; certified sets
by size and family; the smallest size of a hit and of a certified set; for A5 and A6 the number of hits among all
6,188 and 12,376 subsets per basis; for A7 and A8 the number of hits in each sample and, when a sample has none,
the largest number K of failing subsets of that path that this leaves possible at 95 % (the largest K with
C(N-K, n)/C(N, n) >= 0.05); for R7 its candidates and hits; the candidates on which PyMatching alone fails and on
which both fail, by size; screen hits that were not re-evaluated, by size; the smallest margin; the cases of
disagreement between the certificates; what was not decided and why; the verdicts of the matcher's guarantee; the
ledger and the passes counted apart; the screen's re-evaluation counts and Delta statistics; times; hashes of this
plan, of the rules and of the inputs. The summary applies the sentences below mechanically, each with an
identifier.

Read in advance, so that it cannot be bent afterwards:

- "A failing set of k faults is certified at d = 17" means: R4.2, R4.3 and R4.4 hold at the same p for at least
  one set of k faults; the paper names the smallest such k, the family and the p. The paper may then say that the
  smallest certified failing set that we know at d = 17 has k faults, fewer than half the code distance (8.5).
  Like the values at the other distances, k is an upper bound on the smallest failing weight there.
- k comes from the subsets of one logical path per basis. Nothing off that path was examined at five to eight
  faults. In two of the three earlier searches the smallest failing set found off the logical paths had one fault
  fewer than the smallest on them (Fast, d = 9: 3 against 4; Accurate, d = 13: 4 against 5; Fast, d = 13: 4 and
  4). The paper says that k is an upper bound of that kind.
- For every size below k the paper says what was examined and found empty: "all 6,188 (12,376) subsets of five
  (six) mechanisms of one minimum-weight logical path per basis" where the family ended; "the first m in the order
  of enumeration" where it did not, which is neither a sample nor "all"; for a sample of A7, its size and the
  number K above. It does not say that the smallest failing weight at d = 17 is k, nor that sets of fewer faults
  are corrected.
- Hits of which none is certified (a step fails or is "not decided") are reported as failing sets of my
  double-precision copy, with the step; no sentence about a certified set at d = 17 is then written.
- No hit at all: "none of the fault sets examined at d = 17 is a failing set of our implementation: all 6,188
  subsets of five mechanisms and all 12,376 subsets of six of one minimum-weight logical path per basis, and
  samples of 400 of the 19,448 subsets of seven and of 300 of the 24,310 subsets of eight" (with the numbers
  actually evaluated). Not written: "no failing set of five to eight faults was found at d = 17" without that
  list; any total that adds these candidates to those of session 5; that the pipeline corrects any number of
  faults at d = 17. NVIDIA's code then never ran at d = 17, and the statement is about my copy, which was compared
  with NVIDIA's code at d = 9, 11 and 13 only. Since a fifth to a quarter of such subsets fail at the largest size
  below half the distance elsewhere (Fast, d = 9, four faults: 52 of 252; Accurate, d = 13, six faults: 24 %), no
  hit at eight faults is reported as unexpected and unexplained, not as evidence of anything.
- A7 and A8 are the positive control of this session (session 5 had none at d = 17): their hits show that these
  programs can find a failing set there. They do not validate session 5's null at two to four faults.
- For the candidates that the screen decided alone, "not a failing set" rests on the measured agreement between
  the screen and double precision, not on a proof, and holds in double precision, not in the shipped 16-bit
  arithmetic; the number of candidates with a decision inside the margin is given. The paper says both.
- A7 and A8 are uniform samples, without replacement, of the subsets of that one path: their hit fractions
  estimate the fractions of those populations and may be given, per basis, with exact intervals for a sample
  without replacement (hypergeometric), or with Clopper-Pearson intervals named as conservative; a sample that the
  allowance or the time cut is given without an interval, and a sample without a hit is given with the number K
  above and no interval (the two would be two different bounds both called 95 %). Fractions are of hits at either p; the counts per p are
  given too. They say nothing about fault sets that do not lie on that path. R7 is adaptive: no fraction of it
  estimates anything; a seven-fault hit of R7 is a failing set like any other and is said to come from R7.
- With the results of the other distances, the paper may list side by side the smallest certified failing weight
  known at each distance (3 at d = 9, 4 at d = 11 and 13, what this session gives at d = 17) and half the code
  distance, with a line for d = 21 ("none known; two to four faults searched, five to ten not") and, at each
  distance, the sizes and families searched. All are upper bounds, from searches of different sizes and families.
  No law in d is fitted or tested, and the sentence that the smallest failing weight grows (or does not grow) with
  the distance is not written on their strength. In a figure the value at d = 17 is marked as an upper bound from
  one path per basis, and no line joins the points.
- If R4.2 runs: "our implementation agreed with NVIDIA's code at d = 17 on the N hit rows compared (circuit,
  network input, decisions)", not "was validated at d = 17". If a hard check fails: the nulls of session 5 at
  d = 17 and 21 are statements about a program that differs from NVIDIA's there, and the paper withdraws them
  until the difference is understood. If R4.2 could not run: the hits are failing sets of our implementation,
  which was compared with NVIDIA's code at d = 9, 11 and 13 only.
- A certified failing set on which the right class of the raw syndrome is above W_min/2 is reported as such:
  "above" does not mean that the matcher fails (R4.4 proves that it does not). The exact fault distance of the
  circuit was decided at no distance; for the comparison with the matcher the statement that counts is this
  verdict, not the number of faults against 8.5.
- The number of candidates on which PyMatching alone fails is reported by size. Such sets are not failing sets of
  the pipeline, whatever the pipeline does on them.
- Screen hits that were not re-evaluated are reported by size, and if one has fewer faults than the smallest hit
  the paper says so.
- One further run, with no new candidate and the same code (but for the driver's arguments, section 4) and order,
  may decide what was left "not decided"; no other rerun after results are seen.
- Nothing in this session is a statement about logical error rates, and nothing in it supports a statement that
  the pipeline is worse than PyMatching at the error rates where they are benchmarked.

## 6. Time

Within 9 hours of steps (the notebook's limit is 10), fixed now (minutes): set-up and input checks 15; self-checks
and the port check 30; the search 70 (of which 10 for the checks after the families); NVIDIA's set-up and R4.2 40;
R4.3 120; R4.4 40; summary 10. 325 in all; time that a step does not use is not moved to another step.

Estimates (not limits), from session 5, part B, at d' = 17: the screen 6.85 ms per candidate, about 5 minutes; a
double-precision evaluation 0.25 s, so at most 23 minutes for the allowance, of which about 2,300 evaluations are
expected (decisions inside the margin on path subsets grew from 0.7 % at two faults to 2.4 % at four); R4.3 about
6 s per set, so about 26 minutes for 256 hits, with a restart of its process about every 175 sets; R4.4: the raw
syndrome of a subset of the path has at most 16 events.

- The self-checks make no forward pass with the released weights (a random network of the same architecture); the
  first pass of the real network is the counted port check.
- A search that its time limit cut is not continued by a later run; a run stopped by a signal or a kill may be
  resumed as section 7 says.
- Before the session is sent to the queue of the graphics card, its self-checks are run on their own in a
  notebook without a graphics card, and must pass there (the lesson of session 5, `reports/30`). No new version of
  the code dataset is made while the session waits in the queue or runs (`reports/29`).

Exit codes of the session, as in session 5, part B: 0 all steps ran and no hit; 20 hits, none certified; 21 at
least one certified failing set; 14 the steps ended with something incomplete (the search cut, or a certificate
not completed); 10 stopped early (a refused start, a failed self-check, a port check or a search that could not
run); 11 stopped by rule 1 or 2 (a correction on the zero syndrome, or a failed hard check on NVIDIA's module);
13 a defect; 15 the screen disagrees with my copy.

## 7. If a run does not finish

As PLAN_SESION_4.md section 1 ("Earlier runs"): the ledger of a run that started any evaluation travels to the
next run and is added to the prior; the checkpoints of the search and of R4.3 and R4.4 may travel if the code
fingerprint, weights and arguments are unchanged; the run script declares earlier runs
(`SESSION6_EARLIER_RUNS.txt`, key `earlier_runs_of_session6`: the number of earlier runs that started any
evaluation).

The cap leaves room for one search. (a) The search writes its checkpoint after every batch and its list of hits
as soon as the last family ends. The fingerprint that a resumed start compares covers the weights, the numbers of
this plan and the files that produce and evaluate candidates, not the files of the reports, of the checks after
the search or of rule 4. (b) A later start with corrected code in those other files reads the stored candidates
and hits and screens nothing; the correction is written in section 9 before it. (c) A start that screens nothing
makes no port check; a start that screens makes one and counts it. (d) Passes that no row of section 2 foresees
(a second port check, a certificate repeated after R4.3's memory guard) come from what the rows of the search left
unused, never from the reserves; if nothing is left, the hits concerned are "not decided" (counted). (e) If a
start dies after screening and its checkpoint cannot be resumed, no new search is started: the author decides with
the ledger in front of him.

## 8. What session 6 does not do

- No candidate of the Accurate model (its budget is used up); no distance other than 17; no set of fewer than five
  or more than eight faults; no fault set off path 1; no other noise strength; no correlated matching.
- No change of any rule, threshold, budget or definition after looking at results; no NVIDIA code on anything but
  hits; no weight file or NVIDIA code leaves the private notebooks.
- No claim about logical error rates.

## 9. Record of changes to this plan

- 2026-11-22, before any code of session 6 was written or run (reason: an independent critical reading of the
  first text the same day, `reports/34_review_plan6_round1.md`, found one blocker, eight major and nine minor
  defects; the first text is kept in `versions/plan6_first_text_2026-11-22/`, SHA-256
  c18757032179b3a4e5751c3e5c9606fc7c17190515122e4690761977ec626c95). Changed:
  - the families (the blocker): size six is now enumerated in full in both bases instead of a sample of 28 %; the
    mutation family is removed; the samples of seven and eight are smaller (400 and 300 per basis instead of 1,500
    and 1,000) and are named the positive control; a family R7 without random numbers looks for seven-fault
    failing sets inside the eight-fault hits. 39,128 candidates instead of 35,000;
  - the ledger: the port check has 100 inputs per basis instead of 300, of which 20 are subsets of path 1; the
    allowance of double-precision evaluations is 5,500 instead of 7,000, and no batch is screened unless 256 of it
    are left; the list of rule 4 has 128 hits per basis instead of 300; NVIDIA's rows are stated with their floor
    of 256 per basis; the passes outside the table are two reserves with one stated use each, and the repeat of
    R4.2 has its own guard (the first text described the guard in three ways that could not all be coded); the
    reserve for the deposit's script covers a sample of at most 200 sets instead of 800 sets;
  - section 4: the three outcomes of R4.2 by exit code, and what the one further run may change; the arguments of
    the driver fixed; the order of the list and of R4.3 and R4.4 defined for one distance, alternating the bases;
  - section 5: sentences for hits at seven or eight faults only, for a family that did not end, for the first
    comparison with NVIDIA's code at d = 17 and what a failed hard check would mean for session 5's nulls; the
    "no hit" sentence lists what was examined instead of a total; a line for d = 21 in the list by distance;
    intervals for samples without replacement; "half the code distance";
  - section 0: three inputs added, the circuits at d = 17 pinned, numpy's version recorded;
  - sections 6 and 7: exit codes; estimates from session 5's measured times; what a second start may spend and
    that the cap leaves room for one search;
  - the first paragraph: what the paper must say about a search planned after a null.
  Not changed: the model, the distance, the sizes five to eight, the two values of p, the definition of a hit and
  of a certified failing set, the three certificates and their limits of events, the cap.
- 2026-11-22, a second time, before anything of the plan ran (the code was written and its self-checks had passed
  in a notebook without a graphics card, with a random network; no pass of the released network had been made and
  the ledger of rule 3 was untouched. Reason: the independent reading of the code,
  `reports/36_review_session6_round1.md`, which found no blocker, one major and fourteen minor points; the second
  text is kept in `versions/plan6_second_text_2026-11-22/`, SHA-256
  51ec284e2c180c8d6a85a655a20d07605598253c03938aaaacc6d065fb540a0c). Changed:
  - the order of the families: A7, A8, R7, then A5, A6 (it was A5, A6, A7, A8, R7), so that an allowance that
    ends early takes the end of A6 and not the positive control. No candidate, seed, sample, budget or definition
    changes;
  - section 4, outcome (c) of R4.2: an incomplete run of NVIDIA's code certifies nothing (the second text said
    "not decided for the hits concerned", which the code had read case by case: a hit could then be certified
    while the summary said that R4.2 had not run);
  - section 4: `--batch-exact 64` was configured in session 5 and never passed; that there is no third run is
    enforced by the programs; in the one further run the final split of the reserves is the one that counts;
  - section 5: a sample without a hit is given with K and no interval.
  The self-checks are run again in the notebook without a graphics card after the corrections of the code that
  the same reading asked for, and before the session is sent to the queue.
