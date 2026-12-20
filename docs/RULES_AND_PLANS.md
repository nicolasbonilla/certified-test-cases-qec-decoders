# The rules and the plans, written before the runs

Every file of `rules/` is listed with its title and its SHA-256 in [`INVENTORY.md`](INVENTORY.md), which
`tools/make_inventory.py` writes from the files themselves.

The audit followed rules written before any code ran, and each stage had a plan written before that stage
ran. The two sampled measurements, the reading of the stored outputs, the study of all pairs and the last
re-check of the verification script each had a plan of their own, written before they ran and after the
results that led to them; each plan says so in its first lines. The originals are in [`../rules/`](../rules/),
**byte for byte** except for one word in two files (the note under the table of digests): the rules in
Spanish, the plans in English, those of stages 1 to 4 with a short Spanish summary at the top. This page gives their
digests, says what a digest does and does not establish, and summarises each file in English. Where this
summary and an original differ, the original is the authority.

"Idea A" in these files is the working name of this audit, and a "session" is a run of one stage: the paper's
stages 1 to 6 are sessions 2 to 7 (`README.md`, "Stages and run folders"). "Hit" is the working word for what
the paper calls a failing set; "demonstrated case" for a certified failing set; "symptom" for syndrome; R4.2,
R4.3 and R4.4 are the three certificates of the paper's Methods, "The three certificates" (NVIDIA's code as
shipped, the interval enclosure, the exact class weights). "My copy" is the audit's independent implementation,
and "the vendor" is NVIDIA.

## Digests

`rules/SHA256SUMS` holds the SHA-256 of every file of `rules/`. It is written from the files by the tools
(`tools/assemble_release.py`, `tools/make_manifest.py`), never typed by hand, and
`verify/verify.py --level 0` compares the files with it **and with the digests that the runs themselves
recorded on Kaggle**, which are in the stored results.

| file | written | SHA-256 | recorded by |
|---|---|---|---|
| `REGLAS_DE_PARADA.md` | 14 Nov 2026; rule 1 rewritten twice that day; accepted 16 Nov 2026 | `e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a` | every run of the audit and of the two measurements (`STATUS.json`, field `rules_sha256`) |
| `PLAN_SESION_2.md` | 17 Nov 2026 | `46ba6131db1e22329b71c3f4fe0190c0a1ceb7b195b16b1aa4007518a76d736c` (the deposited text: one word replaced, see the note below) | stage 1 (`STATUS.json`, `plan_sha256`) recorded the digest of the stored text |
| `PLAN_SESION_3.md` | 18 Nov 2026, precisions of 19 Nov | `26a42827b37f1e2b567437a1e4d1205e5dd7c252a10231760fb217e38e68d6fb` | stage 2, both pushes |
| `PLAN_SESION_4.md` | 20 Nov 2026 | `0ef808920f5d2e307fedbc7c8e38d9a4b3ce55e2554a10010ccd63655e786305` | stage 3, both runs; pinned in `src/session4.py`, which refuses to start on another plan |
| `PLAN_SESION_5.md` | 21 Nov 2026, with dated changes of the same day (its section 9) | `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5` | stage 4, the run of each part that gave its results; the three starts that stopped at their first checks recorded the digest of the text as it stood before its last change, and level 0 reports it |
| `PLAN_SESION_6.md` | 22 Nov 2026 | `e04c20057b0499c3351efa42045316a8ced31b2cb1abbcb8bdb2b96d59b4a2d6` | stage 5 |
| `PLAN_ANALISIS_C.md` | 25 Nov 2026, note of 26 Nov | `ae608a0ac759350004478727b06f7b44e951adeba5fdbffbd00b99c86ff83e23` (the deposited text: one word replaced) | no run: the reading of the stored outputs wrote no record of digests |
| `PLAN_SESION_7.md` | 25 Nov 2026 | `a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac` | stage 6, both parts |
| `PLAN_MEDIDA_F.md` | 25 Nov 2026 | `1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03` | the run of the exploratory measurement |
| `PLAN_MEDIDA_G.md` | 26 Nov 2026, with dated entries until 27 Nov, before the first of its runs (its section 7) | `2f2e7074dc8843084355978d5f2a7900e11001a5f7dcbd7c762207154a208d02` | the technical test and the three runs of the pre-specified measurement |
| `PLAN_ESTUDIO_PAREJAS_D9.md` | 28 Nov 2026 | `e0b713bf2db563de1df56429123fafd0671dee76faea522c712206ab28554788` | pinned in `src_pairs_d9/pq_core.py`; recorded in the study's state file (`plan_sha256` of `pq_state.json`, copied into `data/pairs_d9_study.json`) |
| `PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md` | 28 Nov 2026 | `665535cf72fd52a8686b992a06e9f9be9205e76c289da08ee13e2fd9bdebba8e` | pinned in `src_pairs_d9/pq_core.py` |
| `PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_2.md` | 28 Nov 2026 | `70a8267fdce0ca1d7aa532a2b2d0bf96386fc8beaafcfe76f67888959f9eb2b5` | nowhere: this amendment was not used |
| `PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md` | 28 Nov 2026 | `07787ca406446dd0c53b8fc9e45dc584c495ab5039c9a3bca491052ef153d380` | pinned in `src_pairs_d9/pq_core.py` |
| `PLAN_VERIFICACION_NIVEL2.md` | 28 Nov 2026 | `f5f046e1b93e8b0b4ca215064cdda8d544ec6c4dff6e9d4dc391d0f2d6bfd508` | printed by the run itself (`verify/reference_reports/level2_stages_summary_2026-11-28.txt`) |

**One word replaced in two files.** `PLAN_SESION_2.md` and `PLAN_ANALISIS_C.md` each named once the author's
account on Kaggle, as the owner of a private notebook. In the deposit that name is written `KAGGLE_ACCOUNT`,
in these two files and in every other file (rule K1 of `tools/assemble_release.py`). Nothing else in the two
files differs from the stored texts. Their digests are therefore not those of the stored texts, and it is the
stored text of `PLAN_SESION_2.md` that stage 1 recorded:

| file | SHA-256 of the deposited text | SHA-256 of the stored text |
|---|---|---|
| `PLAN_SESION_2.md` | `46ba6131db1e22329b71c3f4fe0190c0a1ceb7b195b16b1aa4007518a76d736c` | `7fafe3edc345f7c33f4d32e48dae1d5a209290767b75744417222eeb9a49a62c` |
| `PLAN_ANALISIS_C.md` | `ae608a0ac759350004478727b06f7b44e951adeba5fdbffbd00b99c86ff83e23` | `18196f249f3d897ec47d7f191e3c82c8a9285fdf1b546ff8a3567fb524815473` |

`results/FILTERED_FILES.tsv` gives both digests for every file of the deposit changed in this way, and level 0
checks the deposited files against that list and the recorded digests against the stored ones. Writing the
name back in place of the word gives the stored text again, byte for byte; the name is not part of the
deposit, and `verify/verify.py --level 0 --account-name NAME` makes that comparison for a reader who has it.

From stage 3 on, the programs of a run pin the digest of its plan and refuse to start if the plan differs: the
pins are in `src/session4.py`, `src/s5a_inputs.py`, `src/s5b_core.py`, `src/s6_core.py`, `src/s7_core.py`,
`src/f_core.py`, `src/g_core.py` and `src_pairs_d9/pq_core.py`.

Two further digests tie the acceptance of rule 1 to its text. The programs do not start unless the
rules file carries the line of acceptance by the author, and unless the text of the block that the author
accepted (the "second change" of rule 1, without its last line) has the SHA-256
`96c26cf374ba10be7185d2afcdb3269677dbc507d8935fb4303a639c78e2411d`, pinned in `src/rules_gate.py`. Every
run wrote the outcome of that check in `rules_gate_entry.json`.

### What the digests establish, and what they do not

A digest fixes **content, not dates**. The stored results show that each run started with a rules file and a
plan of exactly this content, and the programs refused to start otherwise. They do not show when those files
were written. The rules and plans were not registered with a third party; their dates rest on the author's
records: the dates written inside the files, the dated change records at the end of each plan, the reports
in `docs/session_reports/`, and the time stamps that Kaggle wrote in the logs of each run (`results/`).
Earlier texts of the plans, which the change records mention, are not in this deposit
(`docs/WHAT_IS_NOT_INCLUDED.md`).

## `REGLAS_DE_PARADA.md` — the stop rules (Spanish)

**Question.** NVIDIA released two networks (Fast and Accurate) that correct errors before a classical
decoder. Is there a small set of faults, fewer than half the code distance, at the distances for which the
models are offered (9 and 13), on which network plus decoder are wrong and the decoder alone is right?

**Where it is computed.** Nothing on the author's laptop. After a first reading showed that NVIDIA's
program needs a graphics card, everything runs in private notebooks of the author's Kaggle account, with the
weight files in a private dataset.

**Rules.**

1. *Exact copy.* The audit's own implementation must give NVIDIA's output on at least 10,000 cases per
   model. In the accepted form (second change, accepted by the author on 16 Nov 2026 before anything ran) the
   rule has two parts. **1a**: with NVIDIA's code switched to double precision, everything must be
   identical: circuit, network inputs, every decision, residual syndrome, final answer. **1b**: with
   NVIDIA's code as shipped (graphics card, 16-bit arithmetic, with and without its optimisation step), no
   decision outside a margin may differ, and no final answer may differ on a case without a decision inside
   the margin. The margin is fixed beforehand on separate calibration cases: twice the largest difference
   between the shipped logits and the audit's, among decisions whose logit is within 1 of the threshold.
   Decisions inside the margin are counted; more than 1 in 10,000 stops the search. A "decision" is an output
   cell that can change NVIDIA's result: 2,097 per case at distance 9 and 6,409 at distance 13. A search
   runs in a model only if that model passed 1a and 1b. (The first form of the rule, a margin proved from the
   weights alone, is kept in the file for the record: it could not be met, because such a margin exceeds the
   network's own outputs.)
2. *Sanity.* If the network proposes a correction on the empty syndrome, stop and review the copy.
3. *Bounded search.* At most 500,000 candidates per model. The cap is not raised after looking.
4. *What counts as a demonstrated case.* The failure is checked without depending on floating-point rounding
   or on the decoder's tie-breaking, and holds in the reduced arithmetic in which NVIDIA deploys the network.
5. *What is worth a paper.* At least one of: (a) a demonstrated case in the Accurate model; (b) a failure
   that matters at realistic error rates (the crossing with the classical decoder above 1e-4 at distance 9,
   both sides counted in the same way); (c) a pattern that repeats and makes the loss grow with the code size.
6. *If only the weak case appears* (the Fast model loses one unit of distance and nothing else): publish the
   checker with a short note, with credit to the works that anticipated it, and stop.
7. *If another group publishes it first* (or NVIDIA publishes its own check): stop and decide again.

The file also fixes a spending cap (35 EUR; the runs cost nothing), a decision date (29 Nov 2026) and what
the author does in person: accept NVIDIA's download terms and download the weight files, accept or refuse the
change of rule 1, and decide whether NVIDIA is told before publication.

The question of the rules names the distances 9 and 13. Stages 4 to 6 look at larger distances, which lie
outside it; their plans say so, and so does the paper (Supplemental Material, "Stages of the audit").

## `PLAN_SESION_2.md` — stage 1: the search at distance 9 (Fast model)

The validation had passed rules 1 and 2 for both models and found no failing single fault. The plan fixes the
bounded search of rule 3 for sets of 2, 3 and 4 mechanisms of one basis at d = 9, p = 0.006 and 0.003:

- **Family A**: subsets of minimum-weight logical paths of the matching graph (up to 150,000 candidates per
  basis). **Family B**: a local mutation search seeded from A (75,000 per basis), with a score that counts
  the corrections proposed away from any detection event and the growth of the residual syndrome.
  **Family C**: pairs of mechanisms that share a detector (25,000 per basis). Seeds and budgets are fixed;
  unused budget does not move between families.
- A **hit** is a candidate on which, in double precision, the pipeline is wrong and PyMatching alone is
  right at some p. Candidates on which both fail are stored as information.
- Confirmation of a hit, in order: the audit's 16-bit emulation (information), NVIDIA's module as shipped
  on the hits only, an interval certificate, and independence from tie-breaking.
- Change record (17 Nov, before the run): the single faults already scanned count toward the cap (24,152);
  the run rebuilds the mechanism lists itself; the order of the families and of the random generators is
  made exact; at most 2,000 hits per basis go to NVIDIA's module.

## `PLAN_SESION_3.md` — stage 2: the two proofs, larger distances, the floor

Stage 1 had found 490 hits. The plan fixes:

1. **Rule 4 for the 490 hits.** R4.3: a forward pass in interval arithmetic that keeps every decision on its
   side of the threshold. R4.4: with the matcher's exact edge weights, the minimum weight of a correction in
   each logical class, for the raw syndrome and for the residual, exact for up to 20 detection events; it
   holds if the right class is strictly lighter on the raw syndrome and the wrong class strictly lighter on
   the residual, beyond a bound delta on PyMatching's weight discretisation.
2. **Rule 5(c)**: the three-fault cases and the first 40 four-fault cases are transferred to d = 11 and 13
   (same position relative to the nearest corner, same round) and evaluated with the Fast model. The rule
   holds if a three-fault case is demonstrated at d = 9, 11 and 13.
3. **Rule 5(a)**: the images at d = 13 are also evaluated with the Accurate model.
4. **Rule 5(b)**: both sides are sums of exact probabilities of explicit, certified fault sets: F_pipe over
   the demonstrated cases and their translations in time, F_PM over five-fault subsets of the logical paths on
   which PyMatching alone is certified to fail; p* is the largest of 61 grid values from 1e-5 to 1e-2 with
   F_pipe >= F_PM; the rule holds if p* > 1e-4. Both sides are lower bounds, and this is said wherever p* is
   printed.
- Change record (18 and 19 Nov, before the run): NVIDIA's code runs on the transferred hits only; the
  final round maps to the final round; a set counts at a grid value only if it is evaluated and certified at
  that value; the interval certificate must not rest on the accuracy of numpy's tanh, whose values are
  enclosed by a correctly rounded library (MPFR through gmpy2); grid values without a certified set on the
  PyMatching side are not counted as a comparison.

How the three criteria of rule 5 turned out is in the paper's Supplemental Material ("The three criteria of
significance, as they turned out").

## `PLAN_SESION_4.md` — stage 3: the search at distance 13 (Accurate model)

The remaining 499,952 candidates of the Accurate model's cap, sets of 1 to 6 mechanisms at d = 13:

- **S**: all 80,145 single mechanisms. **T**: the images of the 490 cases of d = 9. **D**: the same 490
  patterns placed elsewhere in space and time (55,000 per basis). **A**: subsets of minimum-weight and
  near-minimum-weight logical paths (90,000 per basis). **B**: the mutation search (the rest).
- Each candidate is counted once in the ledger, before its first evaluation. A **screen** in single
  precision on the graphics card (a port of the audit's own model code, not NVIDIA's) evaluates every
  candidate; every screen hit, every candidate with a decision inside the margin of rule 1b and a 1 % sample
  fixed by a hash are evaluated again in double precision; the run stops if the two disagree beyond fixed
  limits. A hit is a hit in double precision. That a screened candidate is not a hit rests on measured
  differences, not on a proof, and the plan says so.
- Demonstration on hits only: R4.2 on the first 2,000 hits of each basis (no other row is given to
  NVIDIA's code), R4.3 for 180 minutes in the order of increasing weight, R4.4 for 20 minutes with up to 24
  events. What a time limit does not reach is "not decided", counted, never assumed.
- Rule 5(a) holds if at least one demonstrated case exists.
- Rules for a repeated run: the ledger of an earlier run travels to the next and is added to its prior.
- Change record (20 Nov, before anything was written or run): the corrections after an independent critical
  reading of the plan, item by item.

## `PLAN_SESION_5.md` — stage 4: analyses of the sets already found; the search at distances 13, 17 and 21 (Fast model)

Written after the results of stages 1 to 3. Two parts, each in its own private notebook.

**Part A** (no graphics card, no new candidate), five analyses:

- **A1**: the fault distance of the circuits.
- **A2**: the matcher's guarantee, W < W_min / 2, completed for every certified set.
- **A3**: the recorded failures of PyMatching alone.
- **A4**: an independent re-evaluation of certified sets in ball arithmetic with a second library (Arb,
  through python-flint).
- **A5**: a run of this deposit's `verify/verify.py` at its three levels, as a test of the script (level 2 on
  every certified set of the Fast model and on 50 of the Accurate model drawn with a fixed seed).

**Part B** (one Tesla T4; d = 13, then 17, then 21): a search for failing sets of two to four mechanisms of
the Fast model, within what is left of its cap. Sizes of five and above are not searched: the question is
whether the smallest failing weight stays at four or below.

- **Families**, in this order at each distance: **T'**, the images of the 490 certified sets of d = 9;
  **A'**, subsets of minimum-weight and near-minimum-weight logical paths (12,000 / 14,000 / 16,000 at
  d = 13 / 17 / 21); **D'**, the 490 patterns placed elsewhere in space and time (60,000 / 66,000 / 66,000);
  **B'**, the mutation search (the rest). In all 90,000 candidates at d = 13 and 100,000 at each of d = 17
  and 21.
- Each candidate is screened once in single precision; the screen hits, the candidates with a decision
  inside the margin and a 1 % sample are evaluated again in double precision, as in stage 3.
- **The ledger.** For the Fast model the ledger counts every forward pass of the audit's copy of the network
  and the rows given to NVIDIA's module, not only new candidates; the plan gives the planned use, item by
  item.
- Demonstration (rule 4) on the hits of one list per basis and distance, with the three certificates.
- The plan states in advance how each outcome will be worded (its section 5), including that "no failing
  set of at most four faults was found" is not a proof that none exists. No candidate of the Accurate model
  is evaluated: its cap is exhausted.
- Change record (its section 9): the corrections of 21 Nov, made after a critical reading, before the runs
  they affect.

## `PLAN_SESION_6.md` — stage 5: failing sets of five to eight faults on a logical path at distance 17 (Fast model)

Written **after** the results of stage 4, which had found no failing set of two to four faults at d = 17 and
21, and because of that result. The plan says so in its first lines and fixes what the paper says about it:
that d = 17 and not 21 was chosen for the budget, and that the families were chosen knowing where stage 4 had
and had not found failing sets.

- **Path 1.** In each basis, the first exact minimum-weight logical path that stage 4 had stored at d = 17
  (17 mechanisms). The run computes it again and stops if it differs.
- **Candidates**: subsets of five to eight mechanisms of path 1; 39,128 in all. In this order: **A7**, a
  random sample of 400 of the 19,448 subsets of seven per basis; **A8**, 300 of the 24,310 subsets of eight
  per basis; **R7**, the subsets of seven obtained by removing one mechanism from a hit of A8 (at most 300
  per basis); **A5**, all 6,188 subsets of five per basis; **A6**, all 12,376 subsets of six per basis. The
  families in which hits are expected come first, as a positive control.
- **Demonstration (rule 4)** on one list: per basis, the first 128 hits by number of faults, then by record.
  R4.2 is the first comparison of the audit's copy with NVIDIA's code at d = 17. Hits beyond the list are
  counted by size and are failing sets of the audit's copy only.
- What is reported, whatever the outcome, is fixed in its section 5.

## `PLAN_ANALISIS_C.md` — the reading of the stored outputs

Written on 25 Nov 2026, **after** the results of stages 1 to 5 were seen, and because of them: everything it
finds is a description made after the fact, and the plan says that the paper says so wherever it uses it.

- It reads what stages 4 and 5 stored for every candidate (the thresholded outputs of the network from the
  screen, the mechanisms, the record). **No network is evaluated**, no weight file is read, nothing is counted
  in the ledger of rule 3, and NVIDIA's code is not used.
- **The question**: for the candidates that are subsets of path 1, which corrections did the pre-decoder
  accept, what did it leave, and what separates the candidates on which the pipeline fails from the others?
- **What may be said**: descriptions of what one network did on the subsets of one path per basis. They are
  not proofs about the network and say nothing about fault sets off that path. A model that reproduces the
  stored outcomes becomes evidence only if it predicts outcomes that were not used to build it; that test is
  stage 6.
- Note of 26 Nov: the same reading was applied to the stored outputs of stage 6 after its results were seen.

In the paper: Results, "How a failure arises on a logical path".

## `PLAN_SESION_7.md` — stage 6: predictions made at distance 17, tested at distance 21 (Fast model)

Written **after** the results of stage 5 and of the reading of the stored outputs, and because of them. The
stage is not a search by enumeration or by sampling: it evaluates 148 fault sets fixed in advance, all subsets
of path 1 at d = 21, each with the outcome predicted for it. For rule 3 it is counted like a search: every
forward pass is in the ledger.

| family | what | sets (X + Z) | faults | predicted |
|---|---|---|---|---|
| P21-CTRL | the six faults of a failing set of d = 17 | 21 + 20 | 6 | does not fail |
| P21-E1 | the six faults and one more, after a gap of one edge | 21 + 20 | 7 | fails |
| P21-E2 | the six faults and the two edges that lengthen the last run | 21 + 20 | 8 | fails |
| P21-T | a failing set of d = 17 with a string left of eleven edges or more, at the same distance from its boundary | 10 + 15 | 7 or 8 | fails |

- **Part A** (no graphics card): each set is evaluated once in double precision, with no screen; the two
  proofs on the hits. No set is added, changed or replaced after a result is seen.
- **Part B** (graphics card), only if part A leaves at least one hit with the two proofs: NVIDIA's code,
  unmodified, at the pinned commit, on those hits, at p = 0.006 only.
- The file of the 148 sets and the script that wrote it are in `results/dataset_code/session7_inputs/`.

In the paper: Supplemental Material, "Predictions written in advance for distance 21".

## `PLAN_MEDIDA_F.md` — the exploratory measurement of sampled error rates

Written on 25 Nov 2026, **after** the results of stages 1 to 5 were seen, and because of them. It is not a
stage of the audit and was not foreseen by the rules. It chooses no fault set: it draws shots at random from
the circuit. Its passes of the network are counted in a ledger of its own, not under the cap of rule 3.

- **What is measured**: Fast model, d = 9, both bases, at p = 0.003, 0.002, 0.0015 and 0.001 in that order;
  the logical errors of the pipeline and of PyMatching alone **on the same shots**. A screen in single
  precision evaluates every shot; the shots that can change a count are evaluated again in double precision
  by the audit's copy.
- **Fixed before any shot**: the largest number of shots and a time limit at each p, the seeds, the test (the
  exact two-sided sign test on the shots where exactly one of the two is wrong, at the level 0.05 / 4) and
  the sentences that each outcome allows (F.01 to F.05).
- Its section 4 said that no other sampled measurement would be added to the paper after its results were
  seen. The plan of the next measurement withdraws that sentence, for three things and no other, and says so.

## `PLAN_MEDIDA_G.md` — the pre-specified measurement of sampled error rates

Written on 26 Nov 2026, **after** the results of the exploratory measurement were seen, and because of them.
Hypotheses, numbers of shots, seeds, time limits, tests and what may be said, a failed confirmation included,
are fixed before any of its shots is drawn. Its section 0 names the earlier commitments that it withdraws.

- **Three parts**, each run once on new shots: a confirmation of the two excesses of the exploratory
  measurement (Fast model, d = 9, p = 0.0015 and 0.001; run G-A); a prediction at a second distance (Fast
  model, d = 11, p = 0.0015; run G-B); the same comparison for the Accurate model at d = 9, p = 0.0015, with
  no direction predicted (run G-C).
- **NVIDIA's code enters the test**: the shots on which the screen's two predictions differ, those on which
  the matcher is wrong, and a hashed sample of the others with a decision inside the margin are evaluated
  again in double precision and given to NVIDIA's unmodified program.
- A **technical test** of the whole chain (run G-T, 64 shots per basis for each comparison) comes first; the
  decoders' outcomes on its shots are not inspected.
- Three ledgers, one per run, apart from the ledger of rule 3. The decisions are mechanical: the programs
  apply the rules of the plan to the counts.

In the paper: Results, "Sampled logical error rates at noise below NVIDIA's tables"; Supplemental Material, "The sampled
measurements", "The exploratory measurement", "Provenance of the sampled
measurements".

## `PLAN_ESTUDIO_PAREJAS_D9.md` and its three amendments — the study of all pairs at distance 9

Written on 28 Nov 2026, **after** all the results of the audit and of both measurements were seen, for one
reason: to make the smallest failing weight of the Fast pipeline at d = 9 exact. The study is **not a stage of
the audit**. It does not raise, use or touch the cap of rule 3: it has a ledger of its own, given beside the
audit's ledgers and never added to them. NVIDIA's code is not run in it.

- **What is evaluated**: every unordered pair of distinct mechanisms of one basis, Fast model, d = 9, at
  p = 0.006 and 0.003: 70,787,151 pairs in the X basis and 70,775,253 in the Z basis, 141,562,404 in all, in
  a fixed order cut into blocks of 250,000.
- Each pair is evaluated once by the screen. Evaluated again in double precision: every pair that the screen
  marks as failing, every pair with a decision inside the margin of rule 1, and a 1 % sample fixed by a hash.
  A failing pair would go to the two proofs.
- **Stop rules**: a disagreement between the screen and double precision outside the margin, a correction on
  the empty syndrome, a failed check of the port at the start of a notebook, or a defect of the bookkeeping.
- **What may be said** is fixed for the three outcomes (every pair evaluated and none fails; failing pairs
  exist; the enumeration is incomplete), and nothing partial is reported as exhaustive. The sentence of the
  first outcome says that a screened pair is not a failing set by the measured agreement of the screen with
  double precision, not by a proof.
- **Amendment 1** (for speed only): both graphics cards of the machine, each on a disjoint half of the
  blocks; at the start of every such run both cards evaluate again a block already recorded and must return
  identical outcomes. **Amendment 2** (another type of card if none of the first type is available) was not
  used. **Amendment 3**: the first run with one card never ran, so the run with two cards is the first full
  run; nothing of the short timing run enters the enumeration.

In the paper: Results, "Three faults is the smallest failing weight of the Fast pipeline at distance 9";
Supplemental Material, "All pairs of faults at distance 9", "The study of all pairs of faults at
distance 9". The summary of the study is `data/pairs_d9_study.json`.

## `PLAN_VERIFICACION_NIVEL2.md` — level 2 of the verification script on the sets of stages 4 to 6

Written on 28 Nov 2026, after all the results had been seen and after level 1 of the script had passed on the
same sets. **A re-check only**: level 2 of `verify/verify.py` recomputes, for the 506 sets of the Fast model
certified by stages 4 to 6 (184 at d = 13, 256 at d = 17, 66 at d = 21), the decisions of the network in
double precision and the interval certificate from the released weight file, and compares them with the
stored values. It evaluates no new fault set and can add or remove no certified set. Its passes of the network
are counted with the Fast model's budget. The reports of the run are in `verify/reference_reports/`.
