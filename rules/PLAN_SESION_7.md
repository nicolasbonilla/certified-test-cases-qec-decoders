# Plan of session 7: a prediction made at d = 17, tested at d = 21 (Fast model)

Written on 2026-11-25, before any code of this session was written or run. Sixth text, of the same day (section 8
says what changed and why); nothing of the plan had run. Author's decision: 2026-11-25 ("por
favor vamos con todo al maximo nivel ... antes de hacer A"; `reports/39_si_del_autor_refuerzo_2026-11-25.md`).

**This plan is written AFTER the results of session 6 and of analysis C were seen, and because of them.** The plan
of session 6 said that session 6 was the last search of the Fast model. That sentence is no longer true: the author
decided on 2026-11-25, with the results in hand, to use part of what the cap of rule 3 leaves. The paper says so,
with this date, and no longer calls session 6 the last search. Session 7 is not a search by enumeration or by
sampling: it evaluates 148 fault sets fixed in advance, each with the outcome predicted for it. For rule 3 it is
counted like a search: every forward pass is in the ledger, and the paper never uses "not a search" to say that
rule 3 did not apply. Nothing in this plan changes a rule, a threshold, the cap, or the definition of a hit or of
a certificate.

Rules: `REGLAS_DE_PARADA.md`, SHA-256 `e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a`, as accepted
on 2026-11-16. The question written in the rules names d = 9 and 13; d = 21 lies outside it, as did sessions 5 and
6. The programs of this session pin the SHA-256 of this plan and refuse to start if it differs.

## 0. Where the prediction comes from

Analysis C (`PLAN_ANALISIS_C.md`; private notebook `ideaa-c-mechanism`, version 2; results in
`kaggle/resultados/2026-11-25_195109_analisis_c_v2/`) read the stored outputs of sessions 5B and 6 and evaluated no
network. On the 57,861 stored candidates that are subsets of path 1 and whose accepted proposals are all
corrections of path edges (d = 13, 17 and 21, both bases), the pipeline is wrong exactly when the string that the
pre-decoder leaves, R = F xor C, weighs more than half the path: no exception. This is not a discovery but a
consequence of how matching works (the two classes of the syndrome of R are R itself and the rest of the path,
and a minimum-weight matcher takes the lighter): the count checks the bookkeeping. What the data show is what the
pre-decoder corrects: it acts at short range (it never touched a run or a gap of four edges or more, in 62,728
stored cases), and it accepts its proposals one by one, not as a matching. On the six-fault failing sets of
d = 17 the pre-decoder fills the short gaps between the runs of faults and leaves one string of nine edges that
starts at a boundary; nine edges weigh more than half the path of seventeen.

The path of d = 21 has twenty-one edges, and a string that starts at a boundary weighs more than half of it from
eleven edges on. **Prediction.** If the pre-decoder acts on the first edges of the path at d = 21 as it does at
d = 17 (it is the same network, and the edges are of the same kind), then:

- the six faults of such a set, alone, are NOT a failing set at d = 21 (the string left has nine edges);
- the same six faults plus one fault two edges further along the path (a run of one edge after a gap of one edge)
  ARE a failing set, if the pre-decoder fills that gap too (the string left then has eleven edges);
- the same six faults plus the two edges that lengthen the last run up to the eleventh edge ARE a failing set;
- a failing set of seven or eight faults of d = 17 on which the string left already has eleven edges or more from
  a boundary IS a failing set at d = 21 when placed at the same distance from that boundary. This fourth
  prediction makes no guess about new faults; it assumes that the pre-decoder does near that boundary what it did
  at d = 17. That is not "the same local syndrome" in every case: in 16 of the 25 sets a fault lies outside the
  string left (it was corrected at d = 17); in 3 of them such a fault lies within two edges of the OTHER boundary
  at d = 17, and four edges further from it at d = 21; and six more sets have a fault, a correction or the end of
  the string three or four edges from that boundary, inside the network's receptive field. If such a fault is not
  corrected at d = 21 the string left only gets heavier, so the prediction stands for those sets too.

The simple models of analysis C (a one-parameter cost model, local rules, greedy pairing of the nearest events)
reproduce the stored outcomes badly (the best one has 583 wrong outcomes on the 39,128 candidates of session 6) and
are NOT used here. The prediction rests on the stored failing sets themselves.

## 1. Inputs (each checked by SHA-256 before anything runs; a difference stops the session)

| input (folder `session7_inputs/` of the code dataset) | what it gives | SHA-256 |
|---|---|---|
| `s7_candidates.json` | the 148 candidates at d = 21 used here, with their predictions (the file also lists 41 sets of a family `T17-SHIFT` that this session does NOT evaluate) | `424a9d40fb9c79a62fb017f2634ba24c6a30ce2dd627dceeb1695b2b3facc6e9` |
| `s5b_fast_d21_X_paths.json`, `s5b_fast_d21_Z_paths.json` | path 1 of each basis at d = 21 (`kept[0].mechanisms`, 21 mechanisms) | `34fd42a48c7bd24fed55c6d6ef8d428c79d55be3529e4a21bc2434a7c56a86db`, `255371843146dcc37670deec7ba80cec4bc59837443d238a1c5a521c4e1d4bf8` |
| `s5b_fast_d21_summary.json` | the SHA-256 of the four circuits at d = 21 and the numbers of mechanisms (185,029 X, 185,028 Z) | `784008cf51f505c25128bdc14e9c29f8d56ffacd07102a4d8f752b8e6fa08426` |
| `s6_rule3_ledger_fast.json` | the prior of rule 3: 445,792 + 47,373 = 493,165 | `ff5ebf67f4774e784aa43de11f325fb3f5bc34dfb72baf816f0982ee7a77dc6d` |
| `compare_fast_d9_summary.json` | "RULE 1 PASS" and the margin of the Fast model | `cca2a5a4c20ae082ad5f8e79b165b16d475931e0a2128425267d0de9b52c0433` |
| the Fast weight file | the network | `22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05` |

`s7_candidates.json` was written by `make_s7_candidates.py` (kept with the session's notes) from the table of
analysis C: the 74 six-fault failing sets of session 6, less 11 with an accepted proposal that is not the
correction of a path edge, less 4 on which the string left is not one run from a boundary, less 18 with a fault
outside the string left: **41 source sets** (X: 9 at the start of the path and 12 at its end; Z: 10 and 10), all
with a string left of nine edges. All 41 are certified at d = 17. They are 12 distinct patterns of six edges
(every one contains the eighth and the ninth edge from its boundary), placed in two bases and at the two ends of
the path: "x of 41" is therefore not 41 independent tests, and the summary gives the number of patterns. Edges
are numbered in the order in which path 1 is stored; a set at the end of
the path of d = 17 is moved by four edges, so that it keeps its distance from that boundary. The fourth family
has its own sources: the 25 failing sets of seven and eight faults of session 6 whose accepted proposals are all
corrections of path edges and on which the string left is one run of eleven edges or more from a boundary (22
with eleven edges, 2 with twelve, 1 with thirteen; X 10, Z 15; 6 of seven faults and 19 of eight). All 25 are
failing sets of my double-precision copy at d = 17; 14 are certified there, and 11, of eight faults, were beyond
the list of rule 4 of session 6 and are not.

The circuits at d = 21 must have the SHA-256 that session 5B recorded, and the undecomposed models the numbers of
mechanisms above; path 1 of each basis must be a chain of 21 mechanisms from boundary to boundary whose sum has an
empty syndrome and flips the observable, and the pinned path file must say that path 1 is the exact minimum-weight
path, with its weight equal to the stored W_min (the argument of section 0 needs a minimum-weight path).
Otherwise the session stops before any pass.

## 2. What is evaluated

Fast model, d = T = 21, both bases, p = 0.006 and 0.003. Exactly the 148 candidates of the four families:

| family | what | candidates (X + Z) | faults | predicted |
|---|---|---|---|---|
| P21-CTRL | the six faults of a source set | 21 + 20 | 6 | does not fail |
| P21-E1 | the six faults and one more, after a gap of one edge | 21 + 20 | 7 | fails |
| P21-E2 | the six faults and the two edges that lengthen the last run | 21 + 20 | 8 | fails |
| P21-T | a failing set of d = 17 with a string left of eleven edges or more, at the same distance from its boundary | 10 + 15 | 7 or 8 | fails |

Every candidate is evaluated once by my double-precision copy (no single-precision screen in this session). A
**hit** is, as always, a candidate on which the pipeline is wrong and PyMatching alone is right, at p = 0.006 or
0.003. Stop rule 2 (the zero syndrome) is checked at d = 21 before the candidates, as in session 6. No other fault
set is evaluated: no candidate is added, changed or replaced after a result is seen.

## 3. The ledger (rule 3)

Prior 493,165 (pinned). Of the 6,835 that remain, 2,692 and 600 are the two reserves of the plan of session 6 and
are not touched, except reserve 1 in the one case described below. This session may count at most **3,543**; the program refuses any pass that would take the ledger
above 496,708. Every forward pass is counted before it is made:

| use | planned |
|---|---|
| stop rule 2 at d = 21: the zero syndrome, both bases (my copy) | 2 |
| the 148 candidates, one double-precision pass each | 148 |
| rule 4: one double-precision re-evaluation per hit | at most 148 |
| R4.3: two interval passes per hit | at most 296 |
| part B: NVIDIA's module on the hits at p = 0.006, 5 per row and basis, 256 rows per basis with hits | at most 2,560 |
| part B: the pass that the comparison program makes of my copy on each distinct hit sent | at most 148 |
| total | at most 3,302 |

In session 6 the passes of stop rule 2 and the comparison program's own pass were counted apart from the ledger.
Here they are counted in it, like every other forward pass of this session. A certificate that has to be made
again after R4.3's memory guard is counted too, within what the table leaves unused; if nothing is left, the hit
concerned is "not decided".

**What the table leaves unused** is fixed: 3,543 - 3,302 = 241 passes. Two more uses come out of it, both counted
before they are made: the certificates made again in part A (above), and in part B the warm-up rows that NVIDIA's
module makes before its compiled runs (at most 4). Part A never takes the last 4 of the 241, so that part B can
always reserve them.

**The one kind of pass that cannot be counted before it is made.** The program that runs NVIDIA's code (the
driver of sessions 1 to 6, unchanged) repeats an attempt by itself after an out-of-memory error, or moves the
double-precision tier to the processor: rows are then passed again that nobody could reserve beforehand. NVIDIA's
code has never run at d = 21, so this cannot be excluded. To limit it, part B runs the unmodified program through
its launcher only (no rescue inside the driver's process). What remains is at most 2,048 rows, 2,050 passes with
the warm-up row that a repeated compiled run repeats. If it happens,
those rows are counted AFTER they were made, against reserve 1 of the plan of session 6 (2,692), whose only use,
a repeat of the vendor's runs of session 6, was never needed. The ledger file records the number, the summary
says it in its first lines, the exit code of part B is 14 (section 6 says which code is given when a hard check
fails or a defect is found), and the paper says how many
passes were counted after being made. The cap of 500,000 cannot be reached: 496,708 + 2,050 = 498,758. This choice
was made by the coordinator, written before any part ran, and told to the author with this plan; reserve 2 (600)
is not touched.

**If a part does not finish** (the notebook is killed from outside and its ledger is lost with the machine): the
worst case is taken as counted (part A 594 + 241; part B 2,712, and the 2,050 that the driver may have repeated),
nothing is assumed about results that were not written, and no part is sent again without the author.

## 4. Demonstration (rule 4), in two parts

**Part A (no graphics card).** On every hit, in the order (number of faults, basis X then Z, order of the file):
R4.3 (interval enclosure, gmpy2 pinned 2.2.1, as in session 6) and R4.4 (exact class weights, at most 24 events,
at each p), with the comparison of the right class of the raw syndrome with W_min/2 (part A's module of session
5). A hit on which R4.3 and R4.4 hold at p is a failing set that **satisfies the two proofs at p**. Time: 150
minutes for R4.3, 40 for R4.4; what they do not reach is "not decided" and is said.

**Part B (graphics card), only if part A leaves at least one hit with the two proofs.** NVIDIA's code at commit
`12bbeb13c5cfc1a064171ac91b07aea61f2eaae8`, unmodified, on the hits of part A that have the two proofs at
p = 0.006, **at p = 0.006 only** (the cap does
not leave room for both values of p: 5,120 passes), with the three outcomes and the strict reading of the plan of
session 6, section 4: (a) ran: a hit confirmed in the four as-shipped runs passes R4.2 at p = 0.006; (b) a hard
check fails: a defect, everything stops; (c) anything else: R4.2 is not decided for every hit, and the sets stay at
"the two proofs". A hit with R4.2, R4.3 and R4.4 at p = 0.006 is **certified at p = 0.006**. At p = 0.003 no set
of this session can be more than "the two proofs". NVIDIA's code has never run at d = 21; if it cannot (memory,
time), that is outcome (c) and is said. Part B is a second run of this plan, with the ledger and the results of
part A travelling with it; it evaluates no candidate. Its limits: set-up of NVIDIA's code 15 minutes, the dump
80, the comparison 10, the other steps 15 and 10.

**Part B makes no certificate of R4.3 or R4.4.** What part A leaves "not decided" in them stays not decided, and
a hit without the two proofs at p = 0.006 is not sent to NVIDIA's code. A hit on which R4.2 ran and does NOT
hold (an as-shipped run of NVIDIA's code gives the right outcome) is not a certified set and is not "the two
proofs, R4.2 not decided" either: it is reported apart, as "a failing set of our double-precision copy, with the
two proofs, that NVIDIA's code as shipped does not reproduce".

**Each part runs once.** The programs cannot see a second push of the same notebook: the coordinator makes none.
Part B packs its ledger with its results, and that ledger is copied next to part A's files the moment the results
are downloaded, so that a later start would find it. A part B that stopped before reserving anything in the
ledger (NVIDIA's code could not be set up) may be sent once more; one that reserved its passes may not.

## 5. What is reported, whatever the outcome

Per family and basis: candidates, hits at each p, hits with the two proofs at each p, hits certified at
p = 0.006, candidates on which PyMatching alone is wrong, the verdicts against W_min/2, margins, what was not
decided and why, the ledger, times, hashes. Sentences fixed now:

- S7.01 "Of the 41 (41) sets of seven (eight) faults predicted to fail at d = 21, x (y) are failing sets of our
  implementation; u (v) satisfy the two proofs; r (s) are certified at p = 0.006", and the same sentence for the
  25 sets of family P21-T ("of the 25 failing sets of our double-precision copy at d = 17, 14 of them certified
  there, placed at d = 21, ..."), the three families being given apart and never added up (totals over the
  families, where a program prints them, are bookkeeping and are not quoted). The summary gives, for each of the
  41 sources, the outcome of its control, of its seven-fault set and of its eight-fault set; a predicted set whose
  control fails is counted apart, since it then fails for a reason that the rule did not give. With the numbers
  found, zero included. The paper says that the sets and the predictions were fixed before the session, in a file whose
  digest it gives, and that they were built from the failing sets of d = 17.
- S7.02 "Of the 41 control sets of six faults, predicted not to fail, c fail." If c > 0 those are failing sets of
  six faults at d = 21 and are reported as such, against the prediction.
- S7.03 If at least one set is certified at p = 0.006 (or, when R4.2 was not decided for it, satisfies the two
  proofs, said as such): "the smallest
  failing set that we know at d = 21 has k faults, fewer than half the code distance (10.5); it is an upper bound,
  from sets built on one path per basis by a rule derived at d = 17". A set on which R4.2 ran and does not hold
  never enters this sentence. If the set is a control, the sentence says "against the prediction (S7.02)". Not
  said: that the smallest failing weight at d = 21 is k; that fewer faults are corrected.
- S7.04 If no predicted set fails: "the description of the failures of d = 17 did not predict failing sets at
  d = 21 (0 of 107)". The paper then says that the description does not transfer, and draws no other conclusion.
- S7.05 The list by distance (3 at d = 9, 4 at d = 11 and 13, 6 at d = 17, and what this session gives at d = 21)
  may be given side by side with half the distance. All are upper bounds from searches and tests of different
  kinds. No law in d is fitted. What may be said beyond the list is only what this plan tested: whether a rule
  written from the sets of d = 17 gave failing sets at d = 21, and in how many cases.
- S7.06 These sets are subsets of one path per basis, whose detectors lie in round 1; they are inside the
  matcher's guarantee by construction (eight edges of that path weigh less than half of it), so that PyMatching
  alone being right on them is not a finding.
- S7.07 Nothing in this session is a statement about logical error rates.
- S7.08 Part B is the one further run of this plan: it evaluates no candidate and decides R4.2 at p = 0.006 only.
  What R4.3 or R4.4 left "not decided" in part A stays not decided.
- S7.09 If R4.2 ran: "our implementation agreed with NVIDIA's code at d = 21 on the N hit rows compared (circuit,
  network input, decisions)", not "was validated at d = 21".
- S7.10 If a hard check on NVIDIA's code fails at d = 21 (exit code 11): the hits of part A, and the result of
  session 5 at d = 21 (no failing set among 100,000 candidates of two to four faults), are statements about a
  program that differs from NVIDIA's there, and the paper withdraws them until the difference is understood.

## 6. Time, self-checks, exit codes

Part A: set-up and input checks 15 minutes; self-checks 30; the 148 candidates 30; R4.3 150; R4.4 40; summary 10.
Before either part is sent, its self-checks run on their own in a notebook without a graphics card, with a random
network, and must pass there. No new version of the code dataset is made while a part waits or runs. Exit codes as
in session 6: 0 no hit; 20 hits, none with the two proofs (part A) or none certified (part B); 21 at least one hit
with the two proofs (part A) or certified (part B); 14 something not decided; 10 stopped early; 11 rule 1 or 2;
13 a defect. When 21 and 14 both apply the code is 21 and the summary lists what was not decided, except in the
case of section 3 (passes counted after being made), where the code is 14. A failed hard check (11) or a defect
(13) keeps its own code in every case; the summary then still says in its first lines that passes were counted
after being made.

## 7. What session 7 does not do

No search; no candidate outside the file; no other distance, model or noise strength; no single-precision screen;
no change of rule, threshold, budget or definition after results are seen; no NVIDIA code on anything but hits; no
weight file or NVIDIA code leaves the private notebooks; no claim about logical error rates. The family
`T17-SHIFT` of the candidates file (the same sets eight rounds later, at d = 17) is not evaluated in this session.

**What the author was offered and is not done here** (`reports/39`: "the cases at other times and places, and the
second independent check"; "the floor at d = 17"): this plan spends the free passes on d = 21. The same sets at a
later time (`T17-SHIFT`) are not evaluated, no set of d = 17 or 21 goes through the second, independent
evaluation of the network, and the floor at d = 17 is not computed; after this session nothing is left for them
under the cap. Reserve 2 of the plan of session 6 (600 passes) pays the third level of the deposit's verification
script on a sample of the sets of sessions 5B and 6 only: no pass is left for that level on a set of session 7,
and the paper says so.

## 8. Record of changes to this plan

- 2026-11-25, the same day, before any code of this session ran and before its code was finished (the first text
  is kept in `versions/plan7_first_text_2026-11-25/`, SHA-256
  b899e0c13bff37466099f318b996ef213fe351b527151b4c94227961f5f000fe; candidates file of the first text
  4f2b09471db7f7df1363bcd1a4ba02e159e82d36e59121d372bcd3c1be0e6e0c). Reason: while writing down the numbers of
  analysis C the coordinator saw two things. (i) The statement "wrong exactly when the string left is heavier than
  half the path" follows from the matching inequality and is not an empirical finding; section 0 now says so.
  (ii) The stored tables show that the pre-decoder accepts its proposals one by one: after a gap of one edge it
  often corrects an isolated fault as well as filling the gap before it (for instance on the set of edges 0, 3, 4,
  6, 7, 9 at d = 17), which would leave ten edges and not eleven on the sets of family P21-E1. The prediction of
  P21-E1 is left as written ("fails") and is therefore the least supported of the four. Changed: a fourth family,
  P21-T (25 sets), whose prediction rests on the same local syndrome near the same boundary and on nothing else;
  the candidates file (148 candidates at d = 21 instead of 123; the 123 are unchanged); the ledger (at most 3,152
  instead of 3,052); sentences S7.01 and S7.04. Not changed: the three first families and their predictions, the
  distance, the model, the values of p, the definitions, the certificates, the cap, the guard of 3,543.
- 2026-11-25, a second time, the same day, before anything of the plan ran (the code was written; only its tests
  without stim, torch or pymatching had run; the second text is kept in `versions/plan7_second_text_2026-11-25/`,
  SHA-256 ca15f9909d786a123eea06a26d9177451b614368ef7164e2884395d6b8491ad5). Reason: the implementer asked whether
  the passes of stop rule 2 and the comparison program's own pass of my copy count in the ledger; session 6 had
  counted them apart, and section 3 said "every forward pass". Changed: section 3 only. Those passes are counted
  in the ledger (two more rows, 2 and at most 148; total at most 3,302 instead of 3,152), and a certificate made
  again after the memory guard is counted within what the table leaves unused. No candidate, prediction,
  definition, certificate or sentence changes.
- 2026-11-25, a third time, the same day, before anything of the plan ran with the released network (the code was
  written; its self-checks had passed in a notebook without a graphics card, with a random network, 13 of 13; the
  third text is kept in `versions/plan7_third_text_2026-11-25/`, SHA-256
  9e71ecc189c439ccdfadbf9c0adb9a5c8124f414b099d7aea5978242104c657a). Reason: the independent review of the plan
  and of the code, `reports/43_review_session7_round1.md` (one blocker, in part B; three major; sixteen minor; it
  recounted the 148 candidates from the table and found them as stated). Changed:
  - section 3 (the blocker): the rows that the driver of NVIDIA's code repeats by itself cannot be counted before
    they are made; they are counted afterwards against reserve 1 of session 6, with exit code 14, and part B uses
    the launcher only; the fixed 241 and its two uses; what is assumed if a part does not finish;
  - section 4: which hits are sent to NVIDIA's code; part B's limits; part B makes no certificate of R4.3 or R4.4
    (the third text's S7.08 said that a further run could decide what was left undecided: it cannot); a hit that
    R4.2 refutes is reported apart; each part runs once, and how that is kept;
  - section 5: S7.01 (what the 25 sources of P21-T are; per-source outcomes; a set whose control fails), S7.03
    (never a set refuted by R4.2; a control set is "against the prediction"), S7.08 reworded, S7.09 and S7.10 new;
  - sections 0 and 1: "not a search" qualified; what the fourth prediction really assumes; the 41 sources are 12
    patterns; the gate also requires that path 1 is the exact minimum-weight path;
  - section 6: which exit code when two apply; section 7: what the author was offered and is not done.
  No candidate, prediction, definition or certificate changes; the candidates file is the same.
- 2026-11-25, a fourth time, the same day, before anything of the plan ran with the released network (the fourth
  text is kept in `versions/plan7_fourth_text_2026-11-25/`, SHA-256
  9370f0383e39e3e03b6cea4550ed7ab55b2674c1612d9e17fba098f5657cf8eb). Reason: the implementer asked which exit
  code part B gives when a hard check fails or a defect is found and passes were also counted after being made;
  section 3 said "14 whatever else it found". Changed: one sentence of section 6 (11 and 13 keep their own code).
  Nothing else.
- 2026-11-25, a fifth time, the same day, before anything of the plan ran with the released network (the fifth
  text is kept in `versions/plan7_fifth_text_2026-11-25/`, SHA-256
  f9bd1cc9a892ebd8e34e3a5bf9836511b8afe595de15afa5d52e0bf115c2f32e). Reason: the reviewer's confirmation pass
  (end of `reports/43_review_session7_round1.md`) found four inexact sentences in section 3, none of which changes
  what a program does. Changed, in section 3 only: the reserves "are not touched" except reserve 1 in the case
  described; the bound is 2,048 rows and 2,050 passes (a repeated compiled run repeats its warm-up row), so
  498,758 under the cap; "14 whatever else it found" now refers to section 6; the worst case of a part B that
  does not finish includes what the driver may have repeated.
