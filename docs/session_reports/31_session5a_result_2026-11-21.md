# Session 5, part A: result (2026-11-21)

Kernel `KAGGLE_ACCOUNT/ideaa-session-5a`, version 3, no graphics card. Started 13:06, ended about 17:30: 262 of its
550 minutes. Exit code 0, "all steps ran and every analysis ran to its end". No defect, no flag, nothing incomplete.
Plan text: fourth, SHA-256 `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5` (equal to the pin).
Rules: `e93c4866…58245a`. Code hash of `src` and `vm`: `73ca8b34…368eed`.

Small results: `kaggle/resultados/2026-11-21_175034_sesion5a/ideaA_results_small/`.
The numbers the paper quotes, extracted by `paper/data/make_session5a_numbers.py`:
`paper/data/session5a_numbers.md` and `paper/data/guarantee_table.csv`. The extraction also tallies the 4,894
per-set rows of `a23/a2_results.json` and finds them equal to the session's own table.

No new fault set was evaluated by either network. NVIDIA's code was not downloaded or run.

## A1. Fault distance of the circuits (p = 0.006, T = d): partly decided

| d | basis | matcher's graph (exact, graph-like) | undecomposed model, mechanisms with at most two detectors (exact) | heuristic search over all mechanisms | exact minimum over all mechanisms (MaxSAT) |
|---|---|---|---|---|---|
| 9 | X, Z | 9 | 9 | not decided (8 min limit) | not decided (40 min limit) |
| 11 | X, Z | 11 | 11 | not decided (12 GB limit) | not decided (25 min limit) |
| 13 | X, Z | 13 | 13 | not decided (12 GB limit) | not decided (25 min limit) |
| 17 | X, Z | 17 | (not asked) | | |
| 21 | X, Z | 21 | (not asked) | | |

The MaxSAT problem was read as the plan requires: its soft clauses are as many as the mechanisms of the
undecomposed model (11,899 at d = 9; 40,073 at d = 13), and the self-check at d = 3 decided and agreed with brute
force. RC2 did not finish in its limit. So the call fixed after the second stopped start (`reports/29`) works; the
instances are too hard for the time given.

What may be said: the shortest undetectable logical error made of mechanisms with at most two detectors has d
mechanisms; this is an upper bound on the fault distance. What may NOT be said: that the fault distance of these
circuits is d. It was not decided.

## A2. The matcher's guarantee, completed

W_min(p) is attained in all twelve graphs by a boundary-to-boundary path of d edges; no component joins the two
check types, so the restriction to the part of the graph that carries the observable is valid in every graph.

| | p = 0.006 | p = 0.003 |
|---|---|---|
| W_min, d = 9 (X / Z) | 33.069 / 33.595 | 39.315 / 39.841 |
| W_min, d = 11 (X / Z) | 40.811 / 41.337 | 48.445 / 48.971 |
| W_min, d = 13 (X / Z) | 48.553 / 49.079 | 57.575 / 58.101 |

Verdict of the right class of the raw syndrome, on the observable-carrying part ("below" = W < W_min/2 − δ; then
any exact minimum-weight matcher is guaranteed right):

| Sets | p = 0.006 | p = 0.003 |
|---|---|---|
| Accurate d = 13, certified (584) | 584 below | 584 below |
| Accurate d = 13, two proofs only (1,337) | 1,331 below, 6 above | 1,335 below, 2 above |
| Accurate d = 13, two proofs at p = 0.006 only (8) | 7 below, 1 above | |
| Fast d = 11, certified (11) | 11 below | 11 below |
| Fast d = 13, certified (1) | 1 below | 1 below |
| Fast d = 9, certified, three faults (8) | 8 below | 8 below |
| Fast d = 9, certified, four faults, path subsets (52) | 52 below | 52 below |
| Fast d = 9, certified, four faults, mutation search (422 / 428) | 203 below, 219 above | 232 below, 196 above |
| Fast d = 9, two proofs only (25) | 14 below, 11 above | 19 below, 6 above |

No verdict is "equal within δ" and none is undecided. Checks: 2,456 stored syndromes reproduced, the stored W_min
values of sessions 3 and 4 reproduced, no non-additive case.

This replaces the earlier statement of the paper (573 of 584 at p = 0.006, from whole-graph weights that also
count the events of the other check type): on the part that decides the logical outcome, all 584 are inside the
guarantee at both p.

Reading that must be kept: "above" does not mean that the matcher fails. For every certified set the exact-weight
certificate proves that the matcher is right. "Above" means only that this particular inequality does not
guarantee it. At d = 9 about 45 % of the certified sets are "above".

## A3. The recorded failures of PyMatching alone

All 35 pairs (set, p): 26 at d = 9 (four faults, session 2), 9 at d = 13 (six faults, session 4). In every one the
exact weights say "PyMatching alone surely fails" (wrong class lighter by more than δ), PyMatching's own prediction
agrees with the flagged lists, and both classes are "above": W(right)/W_min between 0.524 and 0.638 on the
carrier, W(wrong)/W_min between 0.514 and 0.566. None is a subset of a stored logical path. The 61 grid values of
session 3 were all done for the d = 9 sets (1,037 rows).

This is consistent with the lemma, as it must be: a failure of the matcher cannot lie below W_min/2.

## A4. Independent re-evaluation in ball arithmetic

python-flint 0.9.0 (Arb), 128 bits, in a module that computes the convolutions and the activation with its own
code. [Corrected 2026-11-22: it shares with the certificate not only the reader of the weight files, as first
written here, but also the network input (`encode.encode`) and the list of decisions
(`encode.decision_voxel_mask`); an error in those two would not be seen by this check.] 32 sets: the 8 three-fault sets at d = 9, the 11 certified sets at d = 11, the one at d = 13, the 4
certified sets of the Accurate model with the smallest margins, the set X:98108 (both proofs hold, the compiled
16-bit runs do not reproduce it; not among the 584), and 7 certified sets drawn with
`numpy.random.default_rng(20261121).choice(580, 7, replace=False)`.

Result: holds 32, does not hold 0, DEFECT 0. All 142,564 decisions are on the certified side; no ball contains
zero. Largest ball radius 1.33e-30; largest distance between a ball's midpoint and the double-precision logit
1.31e-13; smallest |midpoint| 0.001141 (X:98108).

What this is: a check of the implementation of R4.3 on 32 sets by a second program and a second library. What it
is not: a second certificate of the other 1,054 certified sets.

## A5. The deposit's verification script

Run on the copy of the deposit folder that travelled with the code (manifest SHA-256 `9e079995…15c8ac`):

| Level | Result |
|---|---|
| 0 (no download) | PASS, 136 checks |
| 1 (Stim and PyMatching) | PASS, 1,086 sets compared, 0 not reproduced |
| 2, Fast weights | PASS, 502 sets compared, 0 not reproduced |
| 2, Accurate weights, sample of 50 (seed 20261122) | PASS, 50 sets compared, 0 not reproduced |

The folder will change before any deposit (it will receive the data of session 5), so this tests the script and
the folder as they stood, not the final deposit.

## Rule 3

Fast model: prior 131,291 + 1,566 started in this run = 132,857 of 500,000, exactly part A's reservation (A4 60,
A5 1,506). Part B's prior is 132,857, as its code assumes. Counted apart, in no ledger (sets of the Accurate
model): A4 36, A5 100.

## Written into the paper

`paper/main.tex` (17 pages; the text before these changes is in `paper/versions/2026-11-21_draft3_before_session5a/`):
abstract, the fault-distance sentence of the definitions, the protocol (a last stage planned after the results),
the interval certificate (the re-evaluation with Arb), the guarantee at d = 9 and d = 13, the worked example
(15.36 against 16.80), the matcher's own failures, the outlook and the data-availability paragraph. Three
references were added and checked against Crossref (`paper/refs_verification.md`).

## After the hostile reading (2026-11-22)

The reading is in `paper/reviews/round3_session5a_reader.md`; what was changed is in
`reports/33_round3_hostile_reading_2026-11-22.md`. Every number above was reproduced from the raw rows. Points
that this report had wrong or left out:

- A1: in the matcher's graph what was counted is edges (d = 9 to 21); mechanisms with at most two detectors were
  counted in the undecomposed model at d = 9, 11 and 13 only. The exact (MaxSAT) search was not attempted at 17
  and 21. The heuristic search was restricted to mechanisms with at most four detectors.
- A5: level 0 passed its 136 checks on the folder's own copy of the paper, an EARLIER DRAFT (74 of the 136 checks
  are comparisons with that draft, which still said "573 of the 584"); it says nothing about the numbers that
  session 5 put into the text. Level 1 recomputed the syndromes from the listed mechanisms, without the option
  that inserts the faults into the circuit. Of the 1,566 passes counted in the ledger, 1,506 are A5's reservation
  (3 per set); the script makes 2 per set.
- A3 shows that the wrong class is lighter; it does not test why (the lightest explanations were not stored).
- The run used Python 3.13.18 and python-sat 1.9.dev24.

## Not done yet

- (Done 2026-11-22, see above.) An independent hostile reading of these results and of the new sentences of the
  paper.
- The deposit folder does not yet hold the data of session 5.
