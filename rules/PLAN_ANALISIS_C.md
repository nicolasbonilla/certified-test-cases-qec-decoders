# Plan of analysis C: what the pre-decoder did on the candidates already evaluated

Written on 2026-11-25, before the analysis ran. Author's decision: 2026-11-25 (`reports/39_si_del_autor_refuerzo_2026-11-25.md`).

**This analysis is made AFTER all the results of sessions 1 to 6 were seen, and because of them.** Everything it
finds is a description made after the fact. The paper says so wherever it uses it.

## What it reads, and what it does not do

- It reads the outputs that sessions 5 (part B) and 6 stored in their private notebooks: for every candidate of
  those searches, the thresholded outputs of the network (the screen's, packed bits), the candidate's mechanisms
  and its stored record.
- **No network is evaluated: no weight file is read, no forward pass is made, nothing is counted in the ledger of
  rule 3.** NVIDIA's code is not downloaded. The only decoder computation is the reading of edge weights from the
  PyMatching graphs that the project's own code builds, and sums of those weights.
- It runs in a private Kaggle notebook without a graphics card (`kaggle/notebook_c_mechanism/`), with the code
  dataset as it is (no new version) and the outputs of the two session notebooks as inputs. Nothing runs on the
  laptop.

## The question

For the candidates that are subsets of the one minimum-weight logical path per basis ("path 1"), at d = 17
(session 6: 39,128 candidates of five to eight edges; session 5B: its subsets of two to four edges) and, if the
stored files allow it, at d = 13 and 21 (session 5B): **which corrections did the pre-decoder accept, what did it
leave, and what separates the candidates on which the pipeline fails from the others?**

## What is computed, fixed now

1. For every such candidate: the accepted proposals, each classified as "the correction of edge i of the path"
   (same detectors and same logical flip as that edge) or "other"; the residual syndrome rebuilt from them, which
   must equal the stored one (a mismatch is counted and reported, not hidden; the stored record is double
   precision where the candidate was re-evaluated, the stored bits are the screen's).
2. With F the fault set and C the set of path edges corrected, the string R = F xor C that the pre-decoder leaves.
   Statement to test on every candidate whose accepted proposals are all corrections of path edges: **the pipeline
   is wrong exactly when R weighs more than half the path** (weights of the matching graph at that p). Counted:
   agreements and disagreements, per basis, size and p.
3. Descriptive tables of the pre-decoder's behaviour on the path: by length of a gap between two runs of faults,
   how often the gap is corrected ("filled"); by length of a run, how often the run itself is corrected; by
   distance of a run from a boundary, how often it is extended to the boundary.
4. Two families of simple models, scored against the stored outcomes of all candidates (the string left; the
   pipeline's outcome): (a) a one-parameter model in which the pre-decoder leaves the string R that minimises
   (corrections made) + c x (ends of R that are not on a boundary), for c on a grid; (b) local rules "correct every
   gap of at most g edges, then every run of at most L edges". Their scores are reported for every value tried,
   not only for the best.

## What may be said

- These are descriptions of what one network did on the subsets of one path per basis, found after the results.
  They are not proofs about the network and say nothing about fault sets off that path.
- A model that reproduces the stored outcomes is a summary of them. It becomes evidence only if it predicts
  outcomes that were not used to build it: that test is session 7, whose plan is written after this analysis and
  before it runs, with the predictions fixed in it.
- No statement about logical error rates. No law in d is fitted to the smallest failing weights found so far; a
  dependence on d may be stated as a prediction of a model, to be tested in session 7, and as nothing more.

## Note of 2026-11-26: the same reading on the stored outputs of session 7, part A

Decided after the result of part A of session 7 was seen (`reports/45_session7a_result_2026-11-26.md`). Items 1
and 2 above are applied, unchanged, to the accepted proposals that part A stored for its 148 candidates at
d = T = 21 (`dec_packed_hex` in `s7_candidates_results.json`): which edges of path 1 were corrected, which string
was left, whether it weighs more than half the path at each p. No network is evaluated, no weight file is read,
nothing is counted in rule 3, no graphics card is used. Program: `kaggle/notebook_c7_mechanism/mechanism_c7.py`
(private notebook `KAGGLE_ACCOUNT/ideaa-c7-mechanism`; inputs: the code dataset as it is, and the output of
`ideaa-session-7a`). What may be said is what is said above: a description, made after the results, of what one
network did on 148 chosen subsets of one path per basis; items 3 and 4 are not repeated.
