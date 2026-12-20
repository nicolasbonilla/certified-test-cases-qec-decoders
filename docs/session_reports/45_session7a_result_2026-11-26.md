# Session 7, part A: result (2026-11-26)

Plan: `PLAN_SESION_7.md`, sixth text, SHA-256 `a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac`
(equal to the hash pinned in the code and printed by the run). Candidates file `s7_candidates.json`, SHA-256
`424a9d40fb9c79a62fb017f2634ba24c6a30ce2dd627dceeb1695b2b3facc6e9`, fixed before anything of the plan ran with the
released network. Run: private Kaggle notebook `KAGGLE_ACCOUNT/ideaa-session-7a`, version 1, no GPU,
2026-11-25 22:42 (laptop time), 22.5 minutes, exit code 21 ("at least one hit with the two proofs"), no defect, no
stop, nothing left undecided. Code hash of `src/` and `vm/`: `544e8549…aed20`, the one printed by the two
self-check runs. Raw results: `kaggle/resultados/2026-11-26_043712_sesion7a/ideaA_results_small/`. My own recount
from the raw files: `paper/data/make_session7a_numbers.py` → `paper/data/session7a_numbers.md`
("Problems found: none").

## 1. What the session was

Not a search. 148 sets of faults at d = T = 21 (Fast model), each a subset of the one minimum-weight logical path
per basis, written down in advance together with a prediction for each, from the description of the failures of
d = 17 (analysis C, `reports/42`). One double-precision pass of my copy per set, at p = 0.006 and 0.003; on every
hit, R4.3 (interval enclosure) and R4.4 (exact class weights). NVIDIA's code did not run (that is part B), so
**nothing here is "certified"**: a hit of part A "satisfies the two proofs".

## 2. Result, family by family (never added up)

| family | what it is | predicted | sets | fail | two proofs at both p |
|---|---|---|---|---|---|
| P21-CTRL | the six faults of a failing set of d = 17, alone | does not fail | 41 | **0** | – |
| P21-E1 | the same six, plus one fault after a gap of one edge (seven faults) | fails | 41 | **0** | – |
| P21-E2 | the same six, with the last run lengthened by two (eight faults) | fails | 41 | **41** | 41 |
| P21-T | 25 failing sets of d = 17 with seven or eight faults, placed at d = 21 | fails | 25 | **25** | 25 |

- Three predictions held in every case (CTRL 41 of 41, E2 41 of 41, T 25 of 25). **One was wrong in every case
  (E1, 0 of 41).** It is the one that the plan's second text had already marked as the least supported, before
  anything ran: the pre-decoder fills the gap of one edge and also corrects the isolated fault, so that the string
  it leaves has ten edges, not eleven.
- The 41 sources are 12 distinct patterns of six edges: "41 of 41" is not 41 independent tests.
- 66 hits, all at both p; R4.3 holds for 66 of 66 (gmpy2 2.2.1 / MPFR 4.2.1, no fallback; largest radius of a
  decision logit 7.4e-08; smallest margin over radius 1.2e+06); R4.4 holds for 132 of 132 (hit, p) pairs (smallest
  gap between the two classes 3.25). 6 hits have seven faults, 60 have eight.
- Smallest decision margin over the 148 candidates: 0.051 (rule 1b's margin is 0.0144): no candidate and no hit
  inside the margin.
- PyMatching alone is right on all 148. As at d = 17 this is **by construction** (the right class of the raw
  syndrome is the set's own edges: 0.327–0.346 of W_min for seven faults, 0.375–0.395 for eight), not a finding.

The six seven-fault sets (edges of path 1, counted from the path's first edge):

| set | basis | edges | from |
|---|---|---|---|
| s7:P21-T:X:189 | X | 10 11 12 15 16 17 19 | d17:X:189 |
| s7:P21-T:X:870 | X | 10 11 12 15 16 17 20 | d17:X:870 |
| s7:P21-T:Z:110 | Z | 0 2 3 6 8 9 10 | d17:Z:110 |
| s7:P21-T:Z:211 | Z | 10 11 12 14 16 17 20 | d17:Z:211 |
| s7:P21-T:Z:779 | Z | 10 11 13 14 16 18 19 | d17:Z:779 |
| s7:P21-T:Z:933 | Z | 10 11 13 14 16 17 19 | d17:Z:933 |

## 3. A reading of the stored events (no pass; information, outside the plan's sentences)

Script: scratch `p6_s7/string_left_s7a.py`; it reads `s7_candidates_results.json` only.

In all 148 candidates the pre-decoder leaves **exactly one event**, on the path. A set of path edges whose only
event is at one junction is the prefix or the suffix of the path that ends there; the number of accepted
proposals stored for the candidate fits exactly one of the two in 148 of 148 cases. With that reading:

| family | edges of the string left | pipeline |
|---|---|---|
| P21-CTRL | 9 (41 of 41) | right |
| P21-E1 | 10 (41 of 41) | right |
| P21-E2 | 11 (41 of 41) | wrong |
| P21-T | 11 (22), 12 (2), 13 (1) | wrong |

The pipeline is wrong exactly when the string left has 11 or more of the 21 edges (148 of 148): the lemma of
`reports/42` (a string heavier than half the path sends the single event to the wrong boundary), now on sets that
were written before being evaluated. In E1 the pre-decoder undid the added fault in 41 of 41 sets; in CTRL and E2
it undid none.

That first reading inferred the string from the stored events and the number of accepted proposals. It was then
**read directly from the accepted proposals themselves** (`dec_packed_hex`), with the project's own code and no
network: private notebook `KAGGLE_ACCOUNT/ideaa-c7-mechanism` v1 (no GPU, 0.7 minutes; program
`kaggle/notebook_c7_mechanism/mechanism_c7.py`; note of 2026-11-26 in `PLAN_ANALISIS_C.md`; results in
`kaggle/resultados/2026-11-26_045500_analisis_c7/`; it read the same results file, SHA-256 `6a53cd47…0a3bce`).
Found, for all 148 sets:

- every accepted proposal is the correction of an edge of path 1 (no other accepted proposal, none outside the
  mask); the residual syndrome is exactly the ends of F xor C; the stored events and frame bit are reproduced
  from the stored bits (148 of 148);
- the string left is one run from a boundary in all 148, with the lengths of the table above;
- its weight over the weight of the path: 0.424–0.431 (CTRL), 0.472–0.480 (E1), 0.520–0.528 (E2), 0.520–0.622
  (T), at both p; heavier than half exactly on the sets where the pipeline is wrong (148 of 148 at each p);
- corrections: CTRL 3 filling, none undoing a fault (41 of 41); E1 4 filling and 1 undoing a fault, the added one
  (41 of 41); E2 3 filling, none undoing (41 of 41); T 3 to 5 filling and 0 to 2 undoing.

It is a description, made after the results, of what one network did on 148 chosen sets on one path per basis;
it is not a law of the network.

## 4. The plan's sentences, as they apply after part A

- S7.01: of the 41 sets of seven faults predicted to fail (P21-E1), 0 are failing sets of our implementation; of
  the 41 sets of eight faults (P21-E2), 41 are, and 41 satisfy the two proofs; of the 25 failing sets of d = 17
  placed at d = 21 (P21-T), 25 are, and 25 satisfy the two proofs. Certified at p = 0.006: none yet (part B).
- S7.02: of the 41 control sets of six faults, predicted not to fail, 0 fail.
- S7.03: the smallest failing set that we know at d = 21 has 7 faults, fewer than half the code distance (10.5);
  it satisfies the two proofs and is not certified (said as such); it is an upper bound, from sets built on one
  path per basis by a rule derived at d = 17. NOT said: that the smallest failing weight at d = 21 is 7; that
  sets of fewer faults are corrected.
- S7.04: does not apply.
- S7.05: the list 3 (d = 9), 4 (d = 11, 13), 6 (d = 17), 7 (d = 21, two proofs) may be given side by side with
  half the distance; all are upper bounds from searches and tests of different kinds; no law in d is fitted.
- S7.06: inside the matcher's guarantee by construction; PyMatching alone right is not a finding.
- S7.07: nothing here is a statement about logical error rates.
- S7.08: part B is the one further run; it evaluates no candidate and decides R4.2 at p = 0.006 only.
- S7.09, S7.10: do not apply before part B.

## 5. Rule 3 (Fast model)

Prior 493,165. Session 7, part A: 2 (zero syndrome) + 148 (candidates) + 66 (re-evaluations) + 132 (R4.3 passes)
= 348, counted before each pass. **Total 493,513.** Guard of the plan 496,708; cap 500,000. Part B may take at
most 2,560 rows of NVIDIA's module + 148 passes of my copy + 4 warm-up rows.

## 6. What is not known, and what comes next

- Whether NVIDIA's code as shipped reproduces the 66 failures at p = 0.006: **part B** (GPU; needs a new version
  of the code dataset carrying `session7_prior/`, so it waits until measurement F has finished).
- Nothing was searched at d = 21 with five to eight faults beyond these 148 sets; session 5 found no failing set
  among 100,000 candidates of two to four faults there. Whether a set of six faults fails at d = 21 is open: the
  41 controls are 12 patterns on one path.
- The seven-fault sets all come from family P21-T (sets found at d = 17 by sampling); the rule "one more fault
  after a gap" (E1) does not give failing sets. The description of d = 17 transfers for the string that is left,
  not for every way of lengthening a set.
- Not done, by decision told to the author: time-shifted copies at d = 17, a second independent evaluation (Arb),
  a floor at d = 17.
