# Report 37 — Session 6: the result (2026-11-25)

Fast model, d = 17, T = 17: sets of five to eight faults taken from ONE minimum-weight logical path per basis.
Plan: `PLAN_SESION_6.md`, third text, SHA-256 `e04c20057b0499c3351efa42045316a8ced31b2cb1abbcb8bdb2b96d59b4a2d6`.
The search was planned AFTER, and BECAUSE OF, the null result of session 5 at d = 17 (two to four faults); the
paper says so wherever it reports this result.

## 1. What ran

- Kaggle notebook `KAGGLE_ACCOUNT/ideaa-session-6` (private), version 1, one Tesla T4. Queued 2026-11-25 15:42,
  ran 16:57 to 17:43 (local time). One run; `earlier_runs_of_session6: 0`.
- Session exit code **21**: "at least one certified failing set of the Fast model". Set-up exit code 0. 46.7
  minutes of the 540 allowed. No step hit its time limit; R4.3 started once (its memory guard never fired).
- Hash of `src/` and `vm/` printed by the session: `9e5e77b5…4206ff4`, **the same** as the code that passed the
  self-checks in the notebook without a graphics card (`kaggle/resultados/2026-11-25_154101_sesion6_pruebas2/`,
  32 of 32). Rules SHA-256 `e93c4866…58245a`, accepted; plan SHA-256 equal to the pin; the five input files have
  the pinned digests; the four circuits at d = 17 have the digests that session 5 recorded.
- Step exit codes other than 0 are the expected ones: the search ended with 8 (`EXIT_HITS`), the comparison with
  NVIDIA's code with 30 (`EXIT_CONFIRMED`).
- Raw small results: `kaggle/resultados/2026-11-25_174319_sesion6/ideaA_results_small/`. The large outputs (the
  network's decisions on every candidate, NVIDIA's dumps) stay in the private notebook
  (`ideaA_large_outputs/session6.tar`, 0.48 GB).

## 2. The numbers, counted again from the raw files

`paper/data/make_session6_numbers.py` reads the table of all 39,128 candidates, the hits, the list, the files of
the three certificates and the ledger, recounts everything and compares it with the session's own summary. Its
output is `paper/data/session6_numbers.md`; **"Problems found: none"**. It also checks what the summary does not
print: that every candidate is a subset of path 1 of the stated size, that A5 and A6 are ALL subsets of five and
six of the 17 positions, that no subset is evaluated twice in a family, that every R7 candidate is an A8 hit
minus one mechanism, that the list is the first 128 hits per basis by (size, record), that the three
certificates were made on the members of the list, and the exact intervals of the two samples (recomputed with
integer arithmetic: equal to the session's).

| family | faults | basis | candidates | failing sets (at both p) |
|---|---|---|---|---|
| A5 (all subsets) | 5 | X / Z | 6,188 / 6,188 | 0 / 0 |
| A6 (all subsets) | 6 | X / Z | 12,376 / 12,376 | 42 / 32 |
| A7 (uniform sample of 19,448) | 7 | X / Z | 400 / 400 | 16 / 9 |
| A8 (uniform sample of 24,310) | 8 | X / Z | 300 / 300 | 94 / 76 |
| R7 (A8 hits minus one; adaptive) | 7 | X / Z | 300 / 300 | 51 / 47 |
| all | 5–8 | | 39,128 | 367 |

- Every failing set fails at both values of p. PyMatching alone is right on all 39,128 candidates at both p.
- Exact 95 % intervals (sample without replacement) for the number of failing subsets: A7 X 451 to 1,242 and Z
  204 to 818 of 19,448; A8 X 6,359 to 8,965 and Z 4,993 to 7,443 of 24,310. R7 estimates nothing.
- The screen: 1,957 candidates re-evaluated in double precision (367 screen hits, 1,243 with a decision inside
  the margin, 384 of the 1 % sample); largest logit difference 8.6e-5 (near the threshold 1.2e-5); no screen hit
  contradicted; no hit missed among the re-evaluated; 37,171 candidates decided by the screen alone.
- Path 1 recomputed: equal to the stored list in both bases; its mechanisms flip one or two detectors each, all
  in round 1; probabilities 5.6e-3 to 2.0e-2 at p = 0.006.

## 3. The certificates (rule 4), on the list of 128 per basis

The list holds all 74 six-fault hits, all 123 seven-fault hits (25 of A7, 98 of R7) and 59 of the 170
eight-fault hits. **All 256 pass R4.2, R4.3 and R4.4 at both values of p.** The other 111 eight-fault hits were
not examined: undecided, not refuted.

- **R4.2** (NVIDIA's code, commit `12bbeb13…`, as shipped): outcome "ran"; dump complete (deployed tier
  complete, exact tier complete, compiled mode confirmed, no problem); 512 rows (set, p), each confirmed in the
  four as-shipped runs; 0 decisions of the 16-bit module runs differ from mine; in double precision the largest
  logit difference is 1.5e-12. Not a validation of my copy at d = 17 on other inputs (sentence S5.10).
- **R4.3** (interval enclosure, gmpy2 2.2.1 / MPFR 4.2.1, no fallback): 256 of 256; largest radius 7.4e-8;
  smallest margin over radius 2.5e5; 14,433 decisions per input.
- **R4.4** (exact class weights, at most 24 events): 512 of 512 pairs; smallest gap 1.39 against a bound of
  4.8e-6; raw syndromes of 3 to 12 events, residual syndromes of 1 to 7; a single residual event in 165 sets.
- **Matcher's guarantee**: all 512 pairs "below" W_min/2 (W_min 64.04 / 64.56 at p = 0.006, 75.84 / 76.36 at
  0.003; paths of 17 edges; no component joins X and Z detectors). Ratio of the right class to W_min: 0.345 to
  0.369 (six faults), 0.391 to 0.429 (seven), 0.451 to 0.489 (eight). With the whole weight: all below as well.
- Margins: median 0.68; 247 of 256 above 0.042; smallest 0.0091; five certified sets have a decision inside the
  margin of rule 1b (ten of the 367 hits).

## 4. Rule 3

Fast model: 445,792 + 47,373 = **493,165 of 500,000**; 6,835 left, of which reserve 1 (2,692, the repeat of
R4.2 only) and reserve 2 (600, the deposit's check) are untouched and 3,543 of the planned 50,916 were not used
(the allowance of double-precision evaluations: 1,957 used of 5,500). By use: 400 port check, 39,128 screened
candidates, 1,957 double-precision evaluations, 256 re-evaluations, 512 interval passes, 5,120 NVIDIA rows.
No further run was needed: nothing was left "not decided". **There is no room for another search.**

## 5. What the plan lets the result say (applied mechanically by the session)

S5.01, S5.02, S5.03, S5.06, S5.07, S5.08, S5.09, S5.10, S5.12, S5.14 and S5.15 apply; S5.04, S5.05, S5.11 and
S5.13 do not. In short:

- A failing set of **six faults is certified at d = 17** (74 sets; both bases; both p). It is the smallest
  certified failing set that we know there, fewer than half the code distance (8.5), and an **upper bound**.
- It comes from the subsets of ONE path per basis. Nothing off that path was examined at five to eight faults.
  In two of the three earlier searches the smallest failing set off the paths had one fault fewer than on them.
- Five faults: all 6,188 subsets per basis, no hit. NOT said: that the smallest failing weight at d = 17 is six;
  that sets of fewer faults are corrected.
- A7 and A8 are the positive control that session 5 lacked at d = 17; they do not validate its null.
- Side by side: d = 9: 3; d = 11: 4; d = 13: 4; d = 17: 6; d = 21: none known (two to four faults sampled, five
  to ten not searched). All upper bounds from searches of different sizes and families. **No law in d is fitted
  or tested; neither "grows" nor "does not grow" is written.** In the figure no line joins the points.
- Nothing here is a statement about logical error rates.

A description made after the results were seen (flagged as such in the paper): each of the 74 six-fault sets
lies within eleven consecutive edges of its path; 36 lie among positions 0 to 9 and 38 among positions 6 to 16.

## 6. What changed in the paper (draft 7)

`paper/main.tex`, 21 pages, compiled without warnings of overfull boxes or undefined references; the changes
are the 44 passages of `integrate_s6.py` (kept in the session's scratch folder) and `figs/fig_sizes.tex`:
abstract; introduction (results and limits); setting (decisions at d = 17; the two-part graph at d = 17);
protocol (session 5 is now "the fourth stage", session 6 "the fifth", planned after and because of the null);
searches (new paragraph); certificates (which sets went to the vendor's code); Table I (new row and caption);
Fig. 2 (point at d = 17, labelled "subsets of one logical path per basis only", no line) and its caption;
Sec. V C (the null paragraph reworded; three new paragraphs; the side-by-side list); the matcher's guarantee;
the matcher alone; discussion (what the sets show and do not show; the scaling paragraph rewritten); outlook;
conclusion; data availability; appendix (budget 493,165; a stop check; incident (vi): the three texts of the
plan). Draft 6 is kept in `paper/versions/2026-11-22_draft6_after_round3/`.

## 7. Not done yet

- (Done the same evening: the independent hostile reading of the new text and its confirmation pass, see
  `reports/38_round4_hostile_reading_2026-11-25.md`. No number of this report was found wrong. Two of its
  statements were qualified: "all below W_min/2" and "PyMatching alone is right on all 39,128" hold by
  construction of the family, and the eight-fault sets are a close call for the matcher; the firm result is the
  74 six-fault sets. The paper is now draft 9, 22 pages, with a new Table III.)
- The deposit folder `release/` holds nothing of sessions 5 and 6; the paper says so. Levels 1 and 2 of the
  verification script on the new sets cost passes of rule 3 (reserve 2 holds 600): a dated plan entry and the
  author's yes are needed.
- Nothing was published and nobody was written to.
