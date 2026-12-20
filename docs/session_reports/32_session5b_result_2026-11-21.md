# Session 5, part B: result (2026-11-21)

Kernel `KAGGLE_ACCOUNT/ideaa-session-5b`, version 2 (second push; the first stopped at a self-check, `reports/30`),
Tesla T4. Sent 16:36, waited in Kaggle's queue until 20:43, ended 23:34 local time: 169 minutes of its 540.
Exit code 21, "at least one certified failing set of the Fast model". No defect, nothing incomplete, no search cut,
one flag (information: NVIDIA's repository was cloned because hits were found).
Plan text: fourth, SHA-256 `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5` (equal to the pin).
Rules: `e93c4866…58245a`. Code hash of `src` and `vm`: `dafd3f02…151b03`. Earlier runs declared: 0.
Graphics-card time used: 2.81 h (quota after the run: 2.87 of 30 h).

Small results: `kaggle/resultados/2026-11-21_233515_sesion5b/ideaA_results_small/`. The large outputs (the
network's decisions on every candidate, NVIDIA's outputs; 0.96 GB) stay on Kaggle, private.
The numbers the paper quotes, extracted by `paper/data/make_session5b_numbers.py`:
`paper/data/session5b_numbers.md` and `paper/data/larger_distances.csv`. The extraction tallies the 184 per-set
records and compares them with the session's totals, with the files of R4.3 and R4.4 and with NVIDIA's
comparison: no disagreement.

## The result in three lines

- **d' = 13:** 184 hits among 90,000 candidates, all with four faults, **all certified** (R4.2, R4.3 and R4.4) at
  p = 0.006 and 172 of them also at p = 0.003.
- **d' = 17 and d' = 21:** **no hit** among 100,000 candidates at each distance.
- No candidate with two or three faults is a hit at any of the three distances.

## The searches

| d' | candidates | T' | A' | D' | B' | 2 faults | 3 faults | 4 faults | hits | certified | at both p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 13 | 90,000 | 490 | 12,000 | 60,000 | 17,510 | 1,307 | 9,107 | 79,586 | 184 | 184 | 172 |
| 17 | 100,000 | 490 | 14,000 | 66,000 | 19,510 | 1,016 | 9,205 | 89,779 | 0 | 0 | 0 |
| 21 | 100,000 | 490 | 16,000 | 66,000 | 17,510 | 809 | 8,631 | 90,560 | 0 | 0 | 0 |

Every family used its whole budget at every distance; numbers as planned; no time limit fired.
PyMatching alone is right on every one of the 290,000 candidates at both p (no "PyMatching alone fails", no
"both fail").

The float32 screen against my double-precision copy: port checks passed at the three distances (300 inputs per
basis; largest difference of a logit 9.9e-5, near the threshold 2.3e-5). In the searches 4,470 / 4,660 / 4,533
candidates were re-evaluated in double precision (screen hits, decisions inside the margin, the 1 % sample):
largest difference of a logit 1.06e-4 (limit 0.01), near the threshold 3.1e-5 (limit 1e-3); no outcome differs
between the screen and double precision; no screen hit is contradicted; no candidate was left "screened, not
re-evaluated". Stop rule 2 (zero syndrome): no decision switched on at any distance, by my copy or by the port.
Fault-injection check of D' placements and the two-path check of the detection events: passed at every distance
and basis (500 + every D' hit; 200 + every hit).

## The 184 certified sets at d' = 13

| family | basis | hits | certified at p = 0.006 | at p = 0.003 | at both |
|---|---|---|---|---|---|
| T' (corner images of the 490 sets of d = 9) | X | 1 | 1 | 1 | 1 |
| A' (subsets of logical paths) | X | 5 | 5 | 5 | 5 |
| D' (placements of the 490 patterns) | X | 65 | 65 | 61 | 61 |
| D' | Z | 110 | 110 | 102 | 102 |
| B' (mutation search) | X | 3 | 3 | 3 | 3 |
| all | | 184 | 184 | 172 | 172 |

- 184 distinct sets. The T' hit is the set that session 3 had certified at d = 13 (image of X:95, members
  [1655, 1918, 2444, 2707]): 183 sets are new.
- **R4.2:** NVIDIA's code (commit `12bbeb13…`, compiled mode confirmed, deployed tier complete) examined 184 and
  confirmed 184 as shipped at some p; no hard-check failure. In double precision its decisions equal mine on every
  row (largest logit difference 1.6e-12). In its 16-bit module runs of the X basis, three decisions differ from my
  double precision, all inside the margin of rule 1b, in the runs with and without compilation and at both p; the
  outcomes are unchanged.
- **R4.3:** 184 certified, 0 failed, 0 not decided; gmpy2 2.2.1 with exact rounding, no fallback; largest radius
  7.8e-8; smallest margin over radius 4.3e4 (d13:X:42649). 498 s of the 90 minutes.
- **R4.4:** 368 pairs (set, p): holds 356, does not hold 12, not decided 0. The 12 are D' sets at p = 0.003: there
  the matcher decodes the residual correctly (the class that makes the pipeline right is lighter by 0.16 to 0.68),
  so the set is not a hit at p = 0.003; my copy and NVIDIA's code say the same. The plan counts them as
  "certificates disagree" because R4.3, which does not depend on p, holds. Smallest gap of a certified pair: 0.0134
  (d13:Z:25307 at p = 0.006, on the residual), about 3,400 times its own δ (3.96e-6). [Corrected 2026-11-22: the
  first text said 2,500, the gap of the residual divided by the δ of the raw syndrome.]
- Events: the raw syndromes have 4 to 10 detection events; the residual has a single event in 153 of the 184 sets
  and at most 7.
- Margins (smallest |logit| of a decision): median 0.33; 161 of 184 above 0.042; smallest 0.0018; **10 sets have a
  decision inside the margin of rule 1b (0.0144)**. For those the agreement of the 16-bit runs is an observation
  on one T4, as for the 12 such sets of session 4.
- **The matcher's guarantee:** on the part of the graph that carries the observable, the right class of the raw
  syndrome is below W_min/2 for all 184 at p = 0.006 and all 172 at p = 0.003 (ratio to W_min 0.32 to 0.43). With
  the whole weight: 147 of 184 and 141 of 172.

### Family D' at d' = 13

- 175 hits of 60,000 placements (0.29 %): X 65 of 30,000, Z 110 of 30,000; from 27 of the 490 patterns (10 in X,
  17 in Z). The largest contributions: Z:123 16, Z:3407 15, Z:4778 14, Z:434 14, X:6504 13, Z:22534 13, X:114 12,
  X:6 11.
- Time shifts: hits at every shift from 0 to 11 in both bases.
- **Position.** In the X basis the failing placements of a pattern share the displacement a (along x) and differ
  in b (along y) and in time; in the Z basis the reverse. Of the 15 patterns with at least five failing
  placements, 11 fail at one value of the shared displacement and 4 at two values that differ by four data-qubit
  steps (X:6504, X:123, Z:123, Z:122). [Added 2026-11-22: over all 27 patterns, 8 have a single failing placement;
  of the 19 others, 14 fail at one value and 5 at two (the fifth is Z:5916, with three failing placements). This
  analysis by axis was made after the results were seen; the plan's own statistic is the next item.] The shared direction is the one along which a logical error chain of that
  memory experiment crosses the patch (`circuit.py`: X_L on row 0, Z_L on column 0; a Z chain that flips X_L runs
  along x). This is a description of the 175 sets; how many placements at those positions do not fail is not in
  the small results (the candidates' placements are in the large outputs).
- **Distance from the nearest edge** (the plan's own statistic): every hit has a qubit within 5 coordinate units
  (the third row of data qubits) of an edge; 0 hits among the 10,432 placements farther from every edge. At
  d' = 17 and 21 there are 42,916 and 34,783 placements as close to an edge, and none is a hit.
- **Common with the Accurate model:** 43 of the 175 are also certified failing sets of the Accurate model
  (session 4, family D; same pattern and same placement in both sessions): patterns Z:434 14, X:6504 13, X:123 7,
  Z:4778 5, Z:5916 3, Z:123 1. All 43 are certified here at p = 0.006 and 40 at both p.

## d' = 17 and d' = 21: nothing found

At each distance: none of the 490 corner images, none of the 14,000 / 16,000 subsets of logical paths, none of the
66,000 placements (against 175 of 60,000 at d' = 13), none of the mutation search. None of the 3,109 placements
of the eight three-fault patterns at the three distances is a hit.

What this is and is not (the plan's section 5, written before the run):

- "No failing set of at most four faults was found at d' = 17 (21), in a search of 100,000 candidates; it is not a
  proof that none exists."
- Sets of five or more faults were not searched. Half the distance is 8.5 and 10.5 there.
- NVIDIA's code never ran at d' = 17 or 21 (it runs on hits only): "none found" is a statement about my copy,
  which was checked against NVIDIA's code at d = 9, 11 and 13 only. The screen was compared with my
  double-precision copy at each distance.
- For candidates that were not re-evaluated, "not a hit" rests on the measured differences between the screen and
  double precision, not on a proof.
- Family D' has no control; its fractions are descriptive; no trend in d' is tested statistically.
- "The sets found at d <= 13 were not found again at larger distance within this budget."
- Nothing in session 5 is a statement about logical error rates.

## Rule 3

Fast model: prior 132,857 + started in this run 312,935 = **445,792 of 500,000; 54,208 left**. Planned for part B
362,000; nothing beyond a planned row. Of the 312,935: 290,000 candidates screened, 3,600 in the port checks,
13,663 double-precision re-evaluations, 184 re-evaluations for rule 4, 368 passes of R4.3, 5,120 rows reserved for
NVIDIA's code. Counted apart: 12 zero-syndrome passes, 184 of `confirm_hits.py`'s own pass, NVIDIA's 3,072 hooked
rows, 2,048 rows of its unmodified program and 8 warm-up rows.

## What may be said, and what may not

May be said:
- The Fast pipeline has certified four-fault failing sets at d = 13: 184 (172 at both p), all inside the
  matcher's guarantee; 43 of them are certified for the Accurate pipeline as well.
- At d = 17 and 21, a search of 100,000 sets of two to four faults per distance, built in the same way, found no
  failing set.

May not be said:
- That no failing set of at most four faults exists at d = 17 or 21.
- That the pipeline is safe, or corrects up to any radius, at d = 17 or 21: larger sets were not searched.
- That the smallest failing weight grows with d as a result. It is what the data suggest and no more: the plan
  tests no trend.
- That failing patterns transfer between the models in general (no control).
- Anything about logical error rates.

## Consequence for the paper

The sentence of the outlook "a search at d = 15 to 21 would show whether four faults keep sufficing" now has its
answer for this budget: found at 13, not found at 17 and 21. The paragraph that warned of a term of order p^4 that
does not improve with distance has to say that the search gives no evidence for it. The open question is how the
smallest failing weight grows, which needs sets of five and more faults at d = 17 and 21 (not in session 5; rule 3
leaves 54,208 passes for the Fast model, and a new plan would be needed).

## After the hostile reading (2026-11-22)

The reading is in `paper/reviews/round3_session5b_reader.md`; what it found and what was changed is in
`reports/33_round3_hostile_reading_2026-11-22.md`. Its main point: the first text of the paper drew a trend in d
from the null result at d' = 17 and 21, against the list "may not be said" above. It also added limits to that
result that this report did not state: "not a hit" holds in double precision only (3,691 candidates at d' = 17 and
3,548 at d' = 21 have a decision inside the margin of rule 1b); the search has no positive control at those
distances; family A' reached three paths per basis at d' = 17 and two at d' = 21, and B' ended after 24 to 28 of
its 400 steps; and the five A' hits at d' = 13 are one shape (the third, fourth, sixth and seventh edge of a path)
on five paths, the same shape as the T' hit on a sixth.

## Not done yet

- (Done 2026-11-22, see above.) The independent hostile reading of session 5 (parts A and B) and of the new text of the paper.
- The deposit folder does not yet hold the data of session 5; its verification script has not been run on the
  184 new sets.
