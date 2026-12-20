# Report 42 — Analysis C: what the pre-decoder did on the stored candidates (2026-11-25)

Plan: `PLAN_ANALISIS_C.md` (written before it ran). Private Kaggle notebook without a graphics card
`KAGGLE_ACCOUNT/ideaa-c-mechanism`, versions 1 (6.2 min) and 2 (7.6 min; adds a third model, context tables and
the model's lists). **No network was evaluated: no weight file read, no forward pass, nothing counted in rule 3.**
Results: `kaggle/resultados/2026-11-25_193800_analisis_c/` (v1) and `kaggle/resultados/2026-11-25_195109_analisis_c_v2/`
(v2, the one quoted here). Everything below is a description made after the results of sessions 5B and 6 were seen.

## 1. What was read

The thresholded outputs (the screen's, packed bits) that sessions 5B and 6 stored for every candidate, for the
candidates that are subsets of path 1: 39,128 of session 6 (d = 17, five to eight edges) and 6,392 + 2,158 +
15,050 of session 5B (d = 17, 13, 21; two to four edges; at d = 21 all subsets of two to four edges of path 1).
62,728 candidates in all. For each: the accepted proposals, each classified as "the correction of edge i of the
path" (same detectors, same logical flip) or "other"; the residual rebuilt from them; the stored record. The
rebuilt residual weight and frame equal the stored ones on all 62,728 (0 differences).

## 2. A lemma, and its check

Let F be a subset of a minimum-weight logical path, C the set of path edges that the pre-decoder corrects, and
suppose that it accepts nothing else. The residual syndrome is that of R = F xor C. Its two classes contain R and
the rest of the path, P minus R, so their minimum weights are at most w(R) and w(P) - w(R); since the two minima
add up to at least W_min = w(P), both bounds are attained. A minimum-weight matcher therefore completes R by the
lighter of the two, and **the pipeline is wrong exactly when R weighs more than half the path.**

This is a consequence of the matching inequality, not an empirical finding. The stored data agree, as they must:
of the 57,861 candidates whose accepted proposals are all corrections of path edges (92.2 % of the 62,728), 296
have R heavier than half and the pipeline wrong, 57,565 have R lighter and the pipeline right, at both values of
p; no exception (35,351 + 6,050 + 1,992 + 14,468 by data set). The other 4,867 candidates have at least one
accepted proposal that is not the correction of a path edge: always a data correction of the same type in the
same round (round 1) on a qubit off the path.

## 3. What the pre-decoder corrects (the empirical content)

On the candidates with corrections of path edges only (session 6, d = 17, five to eight edges; in brackets the
subsets of two to four edges of session 5B at d = 17 / 13 / 21):

| piece of the fault string | what the pre-decoder did |
|---|---|
| an isolated fault (a run of one edge, not at a boundary) | corrected in 94.0 % of 87,339 cases (99.3 / 98.2 / 99.7 %) |
| two adjacent faults (a run of two) | corrected in 72.6 % of 28,033 (93.7 / 87.5 / 96.2 %) |
| a run of three | never corrected whole (partly in 40 % of 7,367) |
| a run of four edges or more | never touched (0 of 2,216; 0 of 72 in session 5B) |
| a gap of one edge between two runs | filled in 38.9 % of 41,627 (11.8 / 20.8 / 7.6 %) |
| a gap of two edges | filled in 8.4 % of 27,834, partly in 10.0 % (0.6 / 1.7 / 0.3 %) |
| a gap of three | never filled (partly in 2.2 % of 17,788) |
| a gap of four edges or more | never touched (0 of 24,471; 0 of 22,725 in session 5B) |
| a run that starts one edge from a boundary | extended to the boundary in 22.9 % of 17,639 (7.1 / 12.5 / 4.5 %) |
| a run that starts three edges or more from a boundary | never extended (0 of 19,603) |

So the pre-decoder acts at short range, on pieces of at most three edges, and the stretches it corrects are one
edge long in 106,269 of 135,436 cases and two edges long in 24,576. It accepts its proposals one by one and not as
a matching: on some sets it both fills a gap and corrects the isolated fault next to it, which leaves a detection
event in the middle (for instance the set of edges 0, 3, 4, 6, 7, 9 at d = 17). The percentages depend on the
context (the lengths of the neighbouring runs and gaps: tables "gap by its length and the runs on its two sides"
and "run by its length and the gaps on its two sides" of the summary), which is why they differ between the sets
of five to eight edges and those of two to four.

**How a failure arises.** When the faults form short runs separated by shorter gaps, filling the gaps costs fewer
corrections than removing the runs, and the pre-decoder fills them. The runs merge into one string that starts at
a boundary; its far end is one detection event with no partner within reach, which is left to the matcher. If the
merged string is longer than half the path, the matcher sends that event to the other boundary. On the 296 failing
candidates of session 6 with corrections of path edges only, the string left is one run from a boundary in 192
(nine edges in 122, ten in 45, eleven in 22, twelve in 2, thirteen in 1) and has several runs in 104. Example
(X:7848): faults on edges 0, 1, 4, 5, 7, 8; the pre-decoder corrects edges 2, 3 and 6; the string left is edges 0
to 8 (weight 33.95 at p = 0.006, against 30.08 for the other eight edges: the values of the stored exact-weight
certificate).

## 4. Models tried, and that they do not reproduce the data

As the plan fixed, every value tried is reported in the summary. None of the three families is a usable
description of the network:

- (a) R minimises corrections + c x (interior ends), c from 0.55 to 3.45: in the X basis of session 6, at best
  151 wrong outcomes (it misses 142 of the 203 failing sets), and it reproduces the string left on about 6,600 of
  the 19,564 candidates; the Z basis is in the summary.
- (b) "fill gaps of at most g, extend to a boundary at most kb, then correct runs of at most L": the variants with
  the fewest wrong outcomes are those that predict no failure at all.
- (c) greedy pairing of the nearest events (36 variants): the best has 583 wrong outcomes over the two bases of
  session 6 (170 failing sets predicted and found, 386 predicted only, 197 missed).

The reason is in section 3: the proposals are accepted one by one and depend on the context. No model of this
kind is used in the paper or in the plan of session 7.

## 5. What follows for the paper, and for session 7

- The mechanism can be stated without a model: the lemma of section 2, the table of section 3, the example.
- It replaces "PyMatching alone is right on all candidates" and "inside the matcher's guarantee" (properties of
  the family) by the statement that matters: what the pre-decoder leaves, and when that is too long.
- It suggests why the smallest failing sets on a path have about a third of the distance: the string left must
  exceed half the path, and the pre-decoder supplies the gaps. **This is a hypothesis, not a result:** the paper
  does not state a law in d on its strength. Session 7 tests one consequence at d = 21, with the sets and the
  predictions fixed in advance (`PLAN_SESION_7.md`, second text).
- Nothing here is a statement about logical error rates, nor about fault sets off the one path per basis.
