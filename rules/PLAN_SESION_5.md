# Idea A (P6): plan of session 5, written 2026-11-21 BEFORE anything of it is written or run

Resumen para el autor (en español): las sesiones 2 a 4 demostraron fallos concretos de los dos modelos de NVIDIA con
menos fallos que la mitad de la distancia (3 a tamaño 9; 4 a tamaños 11 y 13). La sesión 5 tiene dos partes, cada una
en su propio cuaderno privado de Kaggle. La **parte A** no usa la tarjeta gráfica ni busca nada nuevo: calcula la
distancia de fallos de los circuitos, completa la comparación de cada caso demostrado con la zona en la que el
corrector clásico tiene el acierto garantizado, analiza los pocos casos en que el corrector clásico solo falla,
repite la prueba del redondeo con una segunda biblioteca independiente y pone a prueba el programa de verificación
que irá en el depósito público. La **parte B** responde a la pregunta que queda abierta: si en códigos más grandes
(tamaños 13, 17 y 21, los de la tabla del propio artículo de NVIDIA) siguen bastando 4 fallos, o incluso 3 o 2, para
que el modelo rápido se equivoque donde el corrector clásico acierta. Usa lo que queda del tope de la regla 3 para el
modelo rápido. No se busca nada en el modelo preciso, cuyo tope está agotado. Todo lo que aparezca se demuestra como
en las sesiones 3 y 4. Lo que salga se publica igual, tanto si los fallos persisten como si no. Este plan no cambia
ninguna regla de `REGLAS_DE_PARADA.md`. Las correcciones del 21-11-2026, hechas tras una lectura crítica antes de
escribir o ejecutar nada, están en la sección 9.

The stop rules in `REGLAS_DE_PARADA.md` are not changed by this plan. It fixes, before any of it is written or runs,
what session 5 computes, in which order, with which seeds, budgets and time limits, and what will be reported. Any
later change is written in section 9 with a date and a reason, before the run it affects.

## 0. Facts this plan uses

- Rule-3 ledgers before session 5: Fast model 131,291 of 500,000 (`s3_rule3_ledger_fast.json` of session 3:
  24,152 + 97,756 + 9,383); Accurate model 500,000 of 500,000 (session 4). **No candidate of the Accurate model is
  evaluated in session 5.**
- The Fast model (model 1, receptive field 9) is offered by NVIDIA for d >= 9. Rule 1 (1a and 1b) and rule 2 passed
  for it at d = 9 in session 1; margin of rule 1(b): 0.014380839148401492; 2,097 decisions per shot at d = 9.
- Certified sets so far (`reports/14`, `reports/20`, `paper/data/numbers_for_text.md`): Fast, d = 9: 490 (8 with three
  faults); Fast, d = 11: 11; Fast, d = 13: 1 (from 48 corner images; no search of its own); Accurate, d = 13: 584.
  The two proofs also hold for 25 translations in time at d = 9 and for 1,337 more sets of the Accurate model.
- NVIDIA's table of improvement factors for model 1 at p = 0.003 (arXiv:2604.12841, Table 5, read in
  `reports/02`): 0.91, 0.84 and 0.70 at d = 13, 17 and 21. These are the distances of part B.
- Measured costs (sessions 1-4, Kaggle): my double-precision copy 0.038 s per shot (Fast, d = 9) and 0.204 s
  (Accurate, d = 13); the float32 screen of session 4 handled 499,952 candidates of the Accurate model at d = 13
  in about 2,000 s; R4.3 took 752 s for 490 Fast sets at d = 9 and about 6 s per Accurate set at d = 13, with a
  memory growth of about 0.1 GB per set (guard and restarts of `src/session4.py`, reports/16 round 5).
- The author's yes of 2026-11-21 (`reports/23_si_del_autor_sesion5_2026-11-21.md`). His standing condition:
  NVIDIA's code, unmodified, at commit 12bbeb13, only in his private Kaggle notebooks and ONLY on the hits that a
  search finds. So session 5 runs NVIDIA's code on no sampled shot: at the new distances the agreement of my copy
  with NVIDIA's code is checked on every submitted hit (circuit, network input and double-precision decisions
  identical: the hard checks of `confirm_hits.py`), as at d = 11 and 13 in session 3.
- Kaggle's free quota on 2026-11-21: 30 h of graphics card until 2026-11-28 (`kaggle quota`). Part A uses none.
- Inputs, pinned by SHA-256 in the code before the push (the program stops before anything else if one is missing
  or differs): session 3's `s3_rule3_ledger_fast.json`, `section1_results.json` and `transfer_results.json`;
  session 4's hits file, `r43_results.json`, `r44_checkpoint.json` and flagged list; session 2's hits file, flagged
  list and paths files; session 3's `section4_results.json` (the 25 translations) and `session3_summary.json`;
  session 4's `session4_summary.json` and the two files of logical paths at d = 13 of its first run; the folder
  `release/` as built before the push, by its manifest of SHA-256 digests; this plan and the rules. The
  `r44_checkpoint.json` is that of session 4's first run, which its second run adopted.

## 1. Part A (notebook `ideaa-session-5a`, no graphics card): five analyses, no new candidate

Part A evaluates no new fault set with either network. A4 and A5 re-evaluate sets that are already certified;
those passes are counted in the ledger for the Fast model (section 2) and apart for the Accurate model (as R4.3's
passes in session 4). Libraries added to the Kaggle image and pinned: `python-flint==0.9.0`,
`python-sat==1.9.dev24`; `gmpy2==2.2.1` as before.

**A1. Fault distance of the circuits.** For d = 9, 11, 13, both bases, p = 0.006 (the distance does not depend on
p), from the models that the candidates index (`circuit.py`):
1. `circuit.dem_for_matching(c).shortest_graphlike_error(ignore_ungraphlike_errors=False)` (the number of edges of
   the matcher's model in its shortest logical error; also at d = 17 and 21), and
   `circuit.dem_plain(c).shortest_graphlike_error(ignore_ungraphlike_errors=True)` (mechanisms with at most two
   detectors: an upper bound on item 3);
2. a heuristic upper bound on the number of mechanisms of the undecomposed model in an undetectable logical error:
   `c.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above=4,
   dont_explore_edges_with_degree_above=4, dont_explore_edges_increasing_symptom_degree=False)` on the circuit c at
   p = 0.006; its explained errors are mapped to mechanisms by their symptoms; a call that raises is "not decided";
3. the exact minimum number of mechanisms of the undecomposed model: `c.flattened().shortest_error_sat_problem()`
   on the circuit c at p = 0.006 with its repeat block written out, solved with RC2 of python-sat. (Stim 1.16.0
   offers this call on the circuit, not on the model: it builds the undecomposed model itself, and without a repeat
   block that model lists its errors as `circuit.dem_plain(c)` does. The soft clauses are matched to the mechanisms
   of `circuit.dem_plain(c)` by their count, and every solution is checked as said below. If Stim offers the call
   on neither object, or the clauses do not match the mechanisms, item 3 is "not decided".)
Every call of items 2 and 3 runs in its own process, killed at its limit or at 12 GB of memory: item 2, 8 minutes
per basis and distance; item 3, 40 minutes per basis at d = 9 and 25 minutes per basis at d = 11 and 13. A killed
call is "not decided". A solution is checked by adding the symptoms of its mechanisms (zero syndrome, observable
flipped). Reported: the numbers per (d, basis), whether the exact value equals d, and one minimum logical error as
a list of mechanisms. Nothing in the paper's claims depends on the outcome; the paper states it as found,
including "not decided".

**A2. The matcher's guarantee, completed.** For d = 9, 11, 13, both bases, p = 0.006 and 0.003: the exact smallest
weight W_min(p) of a logical path of the matching graph (Dijkstra in the graph doubled by observable parity, as
`exact_matching.py`). `circuit.dem_statistics` must give 0 components joining X-type and Z-type detectors at every
d used; otherwise only whole-graph weights are reported. For every certified set and every set that satisfies the
two proofs (section 0), at each p at which it does: the exact minimum weight W of each logical class of the raw
syndrome restricted to the detectors of the check type that carries the observable, its ratio to W_min(p), and the
verdict: "below" if W < W_min/2 - delta(W, W_min/2), "above" if W > W_min/2 + delta, otherwise "equal within delta"
(delta of `exact_matching.py`); the verdict is for the right class. Reported per model, distance, weight and
family. For the hits of part B, the same is computed inside its R4.4 step, with the same oracle, for every hit that
step decides.

**A3. The recorded failures of PyMatching alone.** The 26 pairs (set, p) of session 2 and the 9 pairs of session 4
that the flagged lists hold: the exact minimum weights of both classes (whole graph and observable-carrying part),
their ratio to W_min(p), PyMatching's own prediction, and whether the set is a subset of a stored logical path.
For the d = 9 sets also at the 61 grid values of session 3. No network is evaluated.

**A4. An independent re-evaluation in ball arithmetic.** With Arb through python-flint (if it cannot be installed
A4 is "not done" and said so), in a new module that indexes the weights W[o, c, a, b, g] from `st_reader` itself
and uses neither `model.py` nor `certify_interval.py` for the convolution or the activation: the network is
evaluated on the syndrome of a set with every number a ball (midpoint and radius, 128 bits; one matrix product of
balls per layer; the activation by Arb's own tanh and square root, with 0.044715 as the rational 44715/1000000).
R4.3's interval [lo, hi] of every decision is recomputed in part A (`certify_interval.interval_forward`, gmpy2
2.2.1). The check holds for a set if every decision ball excludes zero on the side of the double-precision
decision and overlaps [lo, hi] (both enclose the same real logit). A ball disjoint from [lo, hi], or excluding
zero on the other side, is a defect: the session stops and nothing is claimed for that set until it is understood.
Sets, in this order, until 150 minutes are used (those not reached are counted): the eight three-fault sets of the
Fast model at d = 9; its one certified set at d = 13 and its eleven at d = 11; then twelve sets of the Accurate
model at d = 13: the four certified sets with the smallest `min_abs_centre` of R4.3, the set X:98108 (both proofs
hold, not confirmed by NVIDIA's compiled run), and seven drawn with
`numpy.random.default_rng(20261121).choice(580, 7, replace=False)` over the other certified sets in R4.3's order.

**A5. The verification script of the public deposit.** The script that will accompany the paper (`release/verify/`)
is run on the deposited data files: its level 0 (consistency of the data, standard library); its level 1 (the
circuits and detector error models rebuilt, the syndrome of every certified set recomputed from its members, and
the exact-weight certificate recomputed, for all certified sets of sessions 3 and 4); and its level 2 (the
network's decisions in double precision and the interval certificate recomputed) for all 502 certified sets of the
Fast model and for 50 certified sets of the Accurate model drawn by the script's own option
(`--sample-accurate 50 --seed 20261122`: `default_rng(20261122).choice(M, 50, replace=False)` over its M certified
sets in the order of the data file). The deposit is rebuilt after the last entry of section 9, so that its copy of
this plan and the digest pinned in the script are the final ones. Each level runs with its default options
otherwise. Part A writes the passes of level 2 in its ledger before level 2 starts on a model (the table of
section 2 reserves 3 per set of the Fast model; the script makes 2). Exit code 2 of a level is "not done". Exit
code 1 is reported with its failing lines; a line saying that a set's syndrome, decisions or certificate is not
reproduced is a defect: nothing is claimed for that set until it is understood. A5 is a test of the script, not a
new result.

Time limits of part A (minutes): set-up and input checks 15; self-checks 30; A1 240; A2 and A3 45; A4 150; A5 60;
summary 10. 550 in all, inside Kaggle's 12 hours for a notebook without graphics card.

**Precisions of part A** (third entry of section 9, before anything ran):
- A1: the calls of item 1 share 8 minutes; those at d = 17 and 21 are made after item 3 with what is left of the
  step. An "exact minimum" that exceeds a checked upper bound is withdrawn and reported as "not decided".
- A2: W_min is the lightest closed walk of odd observable parity in the matching graph with the boundary as a node
  (a boundary-to-boundary path or an interior loop). The restriction to the check type that carries the observable
  also needs that no edge of the matcher joins the two check types and that no edge of the other type flips the
  observable; this is decided for each graph, and where it fails only whole-graph weights are reported. The eight
  sets of the Accurate model for which the exact-weight proof holds at p = 0.006 only are analysed apart.
- Defects that stop part A (exit 13), beyond those named above: in A2 and A3, a stored W_min or a stored syndrome
  that the recomputation does not reproduce, and a pair of class weights whose sum is below W_min (the lemma
  violated); in A4, a recomputed double-precision decision or R4.3 interval that contradicts the stored
  certificate of the set. After a defect at level 1 of A5, level 2 is not run.
- A4: a set is started only if 10 minutes of the limit are left; if gmpy2 is not available the recomputed interval
  uses mpmath, as R4.3 would.
- A5: level 2 is called once per model. A level that ends with exit code 1 and writes no report has failed to run:
  it is "not done", and then the passes of the next level are not spent.
- The self-checks of step 01 make no forward pass with the released weights: they use a random network of the same
  architecture. The released weight files are only read (digest, shapes, exact integer values).

## 2. Part B (notebook `ideaa-session-5b`, Tesla T4): what is searched

Fast model, d' = 13, then 17, then 21, with T = d' rounds, both bases, p = 0.006 and 0.003. A **candidate** is a set
F of 2 to 4 distinct mechanisms of the undecomposed model of one basis at d' (sizes 5 and above are not searched:
the question is whether the smallest failing weight stays at 4 or below). Candidates are deduplicated as sets within
a basis and distance across all families.

**The ledger (rule 3).** For the Fast model the ledger keeps what session 3 counted, the reading that searches
less: every forward pass of my copy of the Fast network (the screen, the double-precision evaluations, the
re-evaluation of a hit before rule 4, R4.3's two passes per hit) and NVIDIA's module on the hits (5 per row, basis
and p, as `session3.py` counted it). Stop-rule-2 passes and `confirm_hits.py`'s own pass are counted apart, as in
session 3. Prior 131,291; so at most 368,709 in session 5, parts A and B together, in all their runs. The guard of
`search_multi.Ledger` refuses any pass beyond 500,000. Planned use:

| use | passes |
|---|---|
| part A: A4 on 20 sets of the Fast model, 3 passes each (my copy; one call of `interval_forward`; the ball pass, counted although it is not my copy) | 60 |
| part A: A5 on the 502 certified sets of the Fast model, 3 passes each | 1,506 |
| port checks of the screen (300 inputs per basis and distance, screen and double precision) | 3,600 |
| candidates, screened once each: d' = 13: 90,000; 17: 100,000; 21: 100,000 | 290,000 |
| double-precision evaluations (screen hits, decisions inside the margin, the 1 % sample): at most 15,000 per distance | 45,000 |
| rule 4: one double-precision re-evaluation per hit of section 4's list (300 per basis and distance) | 1,800 |
| R4.3: two interval passes per such hit | 3,600 |
| NVIDIA's module on those hits: 5 per row, basis and p; at most 300 rows per basis and distance | 18,000 |
| **total planned** | **363,566** |

The 5,143 passes not planned are not used. Part A's 1,566 passes are reserved: the prior of part B is 132,857
whether or not part A has run; part A writes its own ledger file with the prior of 131,291 and refuses any pass
beyond 1,566 over all its runs (its ledger travels as section 7 says).

**Families**, in this order at each d', basis X then basis Z; the budgets of A', D' and B' are split in halves
between the bases, T' has the images of each basis (283 in X, 207 in Z):

| order | family | what | budget at d' = 13 / 17 / 21 |
|---|---|---|---|
| 1 | T' | the images at d' of the 490 certified sets of d = 9, by the transfer of PLAN_SESION_3.md section 2 (corner rule; final round to final round) | at most 490 each |
| 2 | A' | subsets of minimum-weight and near-minimum-weight logical paths of the matching graph at d' | 12,000 / 14,000 / 16,000 |
| 3 | D' | the 490 patterns of d = 9 placed elsewhere in space and time inside the d' patch | 60,000 / 66,000 / 66,000 |
| 4 | B' | local mutation search seeded from T', A' and D' | the rest: 17,510 / 19,510 / 17,510, plus what T', A' and D' of the basis do not use |

**Family T'.** As family T of PLAN_SESION_4.md (images computed by fault injection, `transfer.py`; images that are
"not possible" are counted by reason and not evaluated).

**Family A'.** Path 1 is the exact minimum-weight logical path of the plain Dijkstra at p = 0.006; 2,000 randomised
runs (perturbation (1 + 0.05 u), seed below) give further distinct paths, kept in increasing order of their original
weight, at most 200 per basis. Each path edge is mapped to its undecomposed mechanism (the most probable if several;
a path with an unmapped edge is dropped and counted). For each kept path in that order: all its subsets of size 4,
then all of size 3, then all of size 2, in the order of `itertools.combinations`, until the basis budget is used.
(The sizes are those of the question; at d' = 21 path 1 alone has 5,985 subsets of size 4.)

**Family D'.** A placement moves every fault of a pattern by one space vector (2a, 2b), a + b even, and one time
shift dt, with the validity rules of PLAN_SESION_4.md section 1 (image qubits of the same kind inside the patch;
round and position rules; the image instruction with the fault's name and arguments; each image fault a location of
the explanation table of the d' model). Patterns come in session 2's evaluation order with the eight three-fault
patterns first. For each pattern, in that order, the enumeration domain of PLAN_SESION_4.md (every (dt, a, b) in
lexicographic order, T's own placement removed) is permuted with `rng.permutation` (one generator per basis and
distance, seed below). Candidates are then taken round-robin: each pattern in turn gives its next placement that is
valid and not a duplicate (invalid ones counted by reason, duplicates counted, both skipped inside the turn); a
pattern with none left is skipped from then on. So a cut by budget or time leaves every pattern covered to the same
depth, and the placements sample the whole patch and all rounds, not the neighbourhood of a corner. (Reason: the
question of part B is the bulk of larger patches; session 4's nearest-first order reached 253 of 490 patterns.) A
seeded sample of 500 evaluated placements per basis and distance is checked by fault injection (the two paths of
`transfer.py`), and so is every hit of family D' on the list of section 4.

**Family B'.** As family B of PLAN_SESION_4.md, with sizes 2 to 4 (add only if |F| < 4, remove only if |F| > 2),
500 chains per basis seeded from the candidates of the basis and distance with the highest score s among T', A' and
D', at most 400 steps per chain.

Seeds: 20261121 + 100 d' + an offset (A': 0/1, B': 10/11, D': 20/21, fault-injection sample of D': 30/31,
two-path sample: 40/41, port check: 50/51; X/Z), all recorded in the output.

## 3. How a candidate is evaluated, and what is a hit

As PLAN_SESION_4.md section 2, with the Fast network and these differences:
- the float32 screen is the port of `src/model.py` written for session 4 (`screen_torch.py`), loaded with the Fast
  weights; its port check runs at each d' on 300 inputs per basis (100 shots sampled at p = 0.006, 100 at p = 0.003,
  99 symptoms of 2 to 4 random mechanisms and the zero syndrome) with the limits Delta_near <= 1e-3 and
  Delta_all <= 0.01; the margin is that of the Fast model, 0.014380839148401492;
- re-evaluated in double precision: every screen hit, every candidate with a screen decision inside the margin,
  and the 1 % sample defined by SHA-256 as in PLAN_SESION_4.md. Candidates are screened in batches of 256, and the
  re-evaluations of a batch are made before the next batch is screened, screen hits with fewest faults first, then
  decisions inside the margin, then the sample. When the allowance of a distance (section 2) ends, the candidates
  of the current batch still waiting are stored as "screened, not re-evaluated" (counted by cause); they are not
  hits; no further batch is screened at that distance. Hit fractions are reported over completed batches;
- the session stops (exit 15) if Delta_near > 1e-3 or Delta_all > 0.01 on any re-evaluated candidate, or if a
  decision outside the margin differs between the screen and double precision;
- stop rule 2 is checked at the start of each distance (zero syndrome, both bases, my copy in double precision and
  the port);
- two independent paths from a candidate to its detection events on 200 evaluated candidates per basis and distance
  and on every hit of the list of section 4.

A **hit** is a candidate on which, in double precision, at p = 0.006 or 0.003, the pipeline's prediction is wrong
and PyMatching alone is right. Candidates on which both fail, and candidates on which PyMatching alone fails, are
stored with their members (every one of them, not only the flagged ones).

## 4. Demonstration (rule 4), only on hits

One list for the three certificates, so that they meet on the same sets: per distance and basis, the first 300
hits (fewest faults first, then evaluation order). R4.2 takes all of it. R4.3 and R4.4 go through it by distance
21, 17, 13 in rotation, 25 hits at a time (both bases together, in the order of the list); a distance with fewer
left gives what it has and is then skipped. The steps run in the order R4.2, R4.3, R4.4, as in session 4.
1. **R4.3** (rigorous interval certificate, MPFR through gmpy2 pinned 2.2.1, under the memory guard of session 4):
   90 minutes in all. Hits not reached are "not decided" (counted).
2. **R4.2** (NVIDIA's module as shipped and its unmodified program, hits only, as PLAN_SESION_4.md section 3 with
   its `--no-zero-row` switch). Its hard checks (identical circuit, network input, PyMatching-alone decision and
   double-precision decisions) are the test of my copy at the new distances; a failure of a hard check is a defect
   and stops the session (rule 1).
3. **R4.4** (exact class weights with PyMatching's discretisation bound, up to 24 events): every hit of the list at
   each p, 20 minutes; hits not reached are "not decided".

A hit is a **certified failing set** at p if R4.2, R4.3 and R4.4 hold at that p.

## 5. What is reported, whatever the outcome

Per distance: candidates per family, basis and weight; hits; certified sets by weight and family; the smallest
weight of a certified failing set; for families A' and D' the fraction of candidates that are hits, by weight; for
D' the hits by time shift and by distance from the nearest boundary; the smallest margin; the cases of
disagreement between the certificates; the counts of what was not decided and why; the ledger; the screen's
re-evaluation counts and Delta statistics; times; hashes of this plan, of the rules and of the inputs.

Read in advance, so that it cannot be bent afterwards:
- "Four faults keep sufficing at d'" means: at least one four-fault set is certified at d', at one value of p at
  least; the paper names the p. A two-fault or three-fault certified set at any d' is reported as such; none found
  is reported as such.
- "No failing set of at most four faults was found at d'" means exactly that, in a search of the stated size; it is
  not a proof that none exists.
- Hits at d' of which none is certified (a step fails or is "not decided") are reported as failing sets of my
  double-precision copy; no sentence about four faults sufficing at d' is then written.
- At a d' with no hit, NVIDIA's code never ran: "none found" is then a statement about my copy, which was checked
  against NVIDIA's code at d = 9, 11 and 13 only. The paper says so.
- If certified four-fault sets exist at d' = 17 and 21, the paper will say that the smallest failing weight of the
  Fast pipeline is at most 4 at every distance tested from 11 to 21, while half the distance grows to 10.5; if
  they exist at some of the distances only, it will say at which; if at none, it will say that the sets found at
  d <= 13 were not found again at larger distance within this budget.
- Family D' has no control (placements of patterns that do not fail at d = 9): its fractions are descriptive; no
  claim that failing patterns transfer in general, and no trend in d' is tested statistically.
- One further run, with no new candidate and the same code and order, may decide what was left "not decided"; no
  other rerun after results are seen.
- Nothing in session 5 is a statement about logical error rates.

## 6. Time of part B

Within 9 hours of steps (the notebook's limit is 10), fixed now (minutes): set-up and input checks 15; self-checks
and the three port checks 45; search at d' = 13: 40; at 17: 80; at 21: 130; NVIDIA's set-up and R4.2: 50; R4.3: 90;
R4.4: 20; summary 10. 480 in all; time that a step does not use is not moved to another
step.

Estimates (not limits): the screen costs about 4e9, 9e9 and 1.7e10 floating-point operations per candidate at
d' = 13, 17, 21, a few minutes per distance on the T4, plus 3 to 4 ms per candidate outside the network; a
double-precision evaluation about 0.1 s, 0.25 s and 0.45 s. The searches fit their limits only if the fraction of
candidates re-evaluated stays below about 20 %, 14 % and 12 %: if a limit is reached the search of that distance is
cut, counted and said; family B' at d' = 21 is the likeliest to be cut. R4.3 about 5, 10 and 20 s per set, with a
restart of its process about every 40 sets at d' = 21.

**Precisions of part B** (third entry of section 9, before anything ran):
- The self-checks of step 01 make no forward pass with the released weights (a random network of the same
  architecture); the first pass of the real network is the counted port check at d' = 13.
- The 50 minutes of R4.2 are shared among the distances that have hits in the proportion 4 : 2 : 1 for d' = 21, 17,
  13, in that order.
- A search that its time limit cut is not continued by a later run (section 5: no new candidate after results are
  seen); a run stopped by a signal or a kill may be resumed as section 7 says.
- The comparison with the matcher's guarantee inside R4.4 is made after the certificates of that step, with what is
  left of its 20 minutes; what it does not reach is "not reached" (counted), and part A's analysis A2 can be
  repeated for those sets later without any new candidate.
- The 5,143 passes not planned cannot be used by any run: the ledger refuses a pass beyond the planned total.

## 7. If a run does not finish

As PLAN_SESION_4.md section 1 ("Earlier runs"): the ledger of a run that started any evaluation travels to the next
run and is added to the prior; the checkpoints of the search and of R4.3 and R4.4 may travel if the code
fingerprint, weights and arguments are unchanged; the run script declares earlier runs.

## 8. What session 5 does not do

- No candidate of the Accurate model; no change of any rule, threshold, budget or definition after looking at
  results; no NVIDIA code on anything but hits; no weight file or NVIDIA code leaves the private notebooks.
- No search at sizes above 4, no distance other than 13, 17 and 21, no other noise strength, no correlated
  matching.
- No claim about logical error rates, and no exhaustive enumeration (the pairs of mechanisms at d = 9 alone are
  about 1.4e8, far above the cap of rule 3).

## 9. Record of changes to this plan

- 2026-11-21, before anything of session 5 was written or run (reason: an independent critical reading of this plan
  the same day, `reports/24_review_plan5_round1.md`, found one blocker, eight major and four minor defects; the
  first text is kept in `versions/plan5_first_text_2026-11-21/`, SHA-256
  5ff8b4a7a9d18f5976f0f3b41b5212f5ad9d5c3ce3e8b3c3b1004d2862c87565). Changed:
  - A4's acceptance test (a 128-bit ball cannot contain R4.3's floating-point centre: it must overlap R4.3's
    interval, which part A recomputes); the independence of A4's module; its choice of sets made exact;
  - the ledger of section 2: it now counts what session 3 counted (the re-evaluation of a hit, NVIDIA's module on
    the hits), reserves part A's passes, and the list of rule 4 has 300 hits per basis and distance, not 400;
  - family D': the enumeration, its permutation, exhausted patterns and duplicates defined;
  - what happens when the double-precision allowance of a distance ends (section 3);
  - A1: the calls of Stim made exact, each long call in its own process with a limit; A2's test and its condition
    on the matching graph; libraries pinned;
  - section 4: one list for the three certificates; the rotation defined; section 6's exception removed;
  - section 5: readings added for the value of p, two-fault sets, hits without a certificate, a distance where
    NVIDIA's code never ran, family D' without a control, and reruns;
  - section 0: the list of inputs; section 6: the estimates corrected; seeds for the port check.
  - Added by the coordinator at the same time, before anything was written or run: A5 (the deposit's verification
    script is tested in part A), with its passes in the ledger.
- 2026-11-21, later the same day, before anything of session 5 was run (the programming had started; reason: the
  second reading of the corrected plan, `reports/24_review_plan5_round2.md`; the second text is kept in
  `versions/plan5_second_text_2026-11-21/`). Changed: the object of A1's second call and what happens if it raises;
  A2 for part B's hits moves from the summary step into the R4.4 step (new Dijkstra runs at d' = 21 do not fit a
  10-minute summary); two inputs added to section 0; A5 made to fit the deposit's script (its own sampling option,
  the deposit rebuilt after the last change of this plan, how its passes enter the ledger, what each exit code
  means); the wording of the first row of the ledger table; part A's ledger refuses passes beyond its reservation
  over all its runs; the order of the three steps of section 4 stated.
- 2026-11-21, a third time, before anything of session 5 was run (reason: the independent readings of the two
  programs, `reports/27_review_session5b_round1.md` and `reports/28_review_session5a_round1.md`, found that the
  code needed inputs and decisions that this plan did not state; the third text before this entry is kept in
  `versions/plan5_third_text_2026-11-21/`). Added: four inputs and the origin of the exact-weight checkpoint
  (section 0); the paragraph "Precisions of part A" (section 1); the paragraph "Precisions of part B" (section 6).
  Nothing was removed; no budget, seed, threshold, order or definition of a hit or of a certificate changed.
- 2026-11-21, a fourth time, before any analysis of part A ran (reason: part A's first push stopped in its first
  minute at the check of its inputs, because Kaggle had unpacked an archive inside the deposit's copy; that was
  corrected in the packaging, with no change of this plan. Its second push stopped in its self-checks: Stim 1.16.0
  does not offer `shortest_error_sat_problem` on the detector error model, as item 3 of A1 said, but on the
  circuit. In both pushes no pass of either network was made and nothing of this plan had run; the text before
  this entry is kept in `versions/before_sat_call_fix_2026-11-21/`). Changed: item 3 of A1 names the call on the
  circuit, with its repeat block written out (a reader of the corrected lines pointed out, before the third push,
  that Stim folds the repeated rounds when it builds the model for this call), and says what happens if Stim does
  not offer the call or its clauses do not match the mechanisms. Part B had been pushed with the third text (SHA-256
  fdc0ebee66aadf5a99e6b78f228a8eafed9c2da8bf541b674c7b247626aaae9e) and was still waiting in Kaggle's queue; this
  entry changes nothing of part B, which runs with that text.
