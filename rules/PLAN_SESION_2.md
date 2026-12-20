# Idea A (P6): plan of session 2, written 2026-11-17 BEFORE anything of it is run

Resumen para el autor (en español): la sesión 1 aprobó las reglas 1 y 2 en los dos modelos y no encontró ningún caso
con un solo fallo. La sesión 2 busca casos con 2, 3 y 4 fallos a la vez en el modelo «rápido» a distancia 9, con el
tope de la regla 3 (500 000 candidatos), en tres familias fijadas aquí antes de mirar nada. La sesión 3 hace la búsqueda
de un solo fallo en el modelo «preciso» a distancia 13. Si aparece un caso, se demuestra después (regla 4). Si se llega
al tope sin ningún caso demostrado, se para (regla 3). Este plan no cambia ninguna regla de `REGLAS_DE_PARADA.md`.

The stop rules in `REGLAS_DE_PARADA.md` are not changed by this plan. This plan fixes, before any of it runs, what
the bounded search of rule 3 searches, in which order, with which seeds and budgets, and what counts as a hit. Any
later change to it is written below with a date and a reason, before the run it affects.

## 0. Facts from session 1 that this plan uses (all from `kaggle/resultados/2026-11-17_154931/`)

- Fast, d = 9, T = 9: 11,899 mechanisms in basis X and 11,898 in basis Z (undecomposed DEM, one per distinct symptom);
  raw symptom weights 1-4; 0 single-fault witnesses at p = 0.006 and 0.003. After the pre-decoder, 11,180 (X) and
  11,172 (Z) single faults leave an empty residual; 719 and 722 leave one detection event; 4 (Z) leave three.
  Smallest decision margin over single faults: 0.0065 (X), 0.00078 (Z).
- My numpy copy in double precision: 0.0376 s per shot (Fast, d = 9, Kaggle CPU); 0.204 s (Accurate, d = 13).
- Margin of rule 1b: 0.01438 (Fast d = 9), 0.01403 (Accurate d = 13).
- The large outputs of session 1 (mechanism lists, per-mechanism decisions and residuals) are in the private output of
  notebook `KAGGLE_ACCOUNT/ideaa-session-1`; session 2 attaches it as an input and does not recompute them.

## 1. What is searched in session 2 (Fast model, d = 9, T = 9, both bases, p = 0.006 and 0.003)

A **candidate** is a set F of 2, 3 or 4 distinct mechanisms of the undecomposed DEM of one basis (4 = ceil(d/2) - 1).
Its symptom is the XOR of the members' symptoms, its observable flip the XOR of theirs. Each candidate is evaluated once
(both values of p share the network output; the matcher is run for each p). Candidates are deduplicated as sets within a
basis; a duplicate is not evaluated and not counted. **Budget: 500,000 evaluated candidates for the Fast model in all,
over both bases and all families (rule 3).** Order and budgets, fixed now:

| family | what | budget (X + Z) |
|---|---|---|
| A | subsets of near-minimum logical operators | 150,000 + 150,000 |
| B | local mutation search seeded from A | 75,000 + 75,000 |
| C | adjacent pairs (motifs) | 25,000 + 25,000 |

Budget not used by a family (because it has fewer candidates) is NOT moved to another family. Seeds: 20261117 + an
offset per family and basis (A: 0/1, B: 10/11, C: 20/21; X/Z), recorded in the output.

**Family A (structured).** From the decomposed DEM at p = 0.006 (the matcher's own graph), the session's code finds
minimum-weight logical operators: shortest paths, in the graph doubled by the parity of the observable, from the boundary
in layer 0 to the boundary in layer 1. Diversity by randomised Dijkstra: each run multiplies every edge weight by
(1 + 0.05 u), u uniform in [0, 1), and keeps the path only if its weight with the ORIGINAL weights equals the minimum
W_min (relative tolerance 1e-9). Runs continue until 2,000 distinct paths per basis are found or 20,000 runs are made.
Each path edge is mapped to the undecomposed mechanism whose symptom and observable flip equal the edge's (if several,
the most probable; if none, the path is dropped and counted). For each kept path, in the order found: all its subsets of
size 4, then of size 3, then of size 2, until the basis budget of A is used. Why: a set of at most 4 faults on a logical
of 9 is in general corrected by the matcher alone (at finite p this is checked for each candidate, not assumed), and the
pipeline fails on it only if the pre-decoder adds or moves faults along the logical; this is the failure the design of
2026-11-14 targets.

**Family B (local search).** Score of a candidate: s(F) = (number of decisions equal to 1 whose voxel is not in the
symptom of F) + (weight of the residual after pre-decoding) - (weight of the symptom of F), ties broken by the smaller
decision margin. Seeds: the 500 candidates of A per basis with the highest s. From each seed, steps of one mutation:
replace one member by a mechanism that shares a detector with it, or add one such mechanism (if |F| < 4), or remove one
member (if |F| > 2); a mutation is kept if s does not decrease; 150 steps per seed, then the next seed. Every mutation
evaluated counts toward the budget.

**Family C (motifs).** All pairs of mechanisms that share at least one detector, in a seeded random order (time-like pairs
of the same stabiliser, hook pairs and boundary pairs are all of this kind), until the basis budget of C is used. The
total number of such pairs is counted and reported, so that the fraction covered is known.

## 2. How a candidate is evaluated, and what is a hit

- **Screen:** my copy (`src/model.py`, `src/pipeline.py`), double precision, unchanged; batches; checkpoint every few
  minutes; a resumed run does not repeat a candidate. Per candidate it stores: members, symptom weight, decisions as a
  bit set, residual weight, the decision margin (min |logit| over decisions), the matcher's prediction alone and after the
  pre-decoder at each p, the true observable flip.
- **Hit (to be confirmed):** at some p, the pipeline's prediction is wrong and PyMatching alone is right. Also stored,
  as information: candidates where both fail (matcher failures at weight <= 4 at finite p) and candidates with a decision
  inside the margin of rule 1b.
- **Stop rule 2 is checked again at the start** (zero syndrome, both bases), as in session 1.
- A hit is only a candidate for a case. **Confirmation, in this order** (rule 4):
  1. the 16-bit emulation of my copy (information);
  2. NVIDIA's own module on the graphics card, as shipped (16-bit, both modes), at the pinned commit 12bbeb13, unmodified,
     in the private Kaggle notebook of session 2, ONLY on the hits (the author's yes of 2026-11-17,
     `reports/08_si_del_autor_2026-11-17.md`). If there is no hit, NVIDIA's program is not run in session 2;
  3. a certificate independent of rounding: interval arithmetic of the network (centre-radius bounds through the
     convolutions, enclosures of GELU) that keeps every decision on its side of the threshold;
  4. independence from the matcher's tie-breaking: a wrong-class correction of the residual lighter than half the
     weighted minimum logical (the weight lemma of the design), so every exact minimum-weight matcher fails.
  Steps 3 and 4 are written and reviewed only if session 2 finds a hit.

## 3. What session 2 does not do

- No search in the Accurate model (session 3: exhaustive single faults at d = 13, about 72,000 mechanisms, about 4 hours
  of CPU at the measured speed; they count toward that model's own 500,000).
- No new rule, no change of threshold, budget or definition after looking at results. No extension of the budget.
- No public file, no contact with anyone.

## 4. After session 2

- 500,000 candidates and no hit: the Fast search is exhausted at weights 2-4 within the cap; rule 3 stops the Fast
  model. Session 3 (Accurate) still runs, because rule 5 counts a case in the Accurate model on its own.
- A hit: confirmation (section 2), then rules 5 and 6 decide what it is worth. Decision date: 2026-11-29.

## 5. Record of changes to this plan

- 2026-11-17, before anything was written or run: confirmation step 2 (NVIDIA's module on the hits) is in session 2,
  after the author's yes of that day (`reports/08_si_del_autor_2026-11-17.md`); the first version of this plan left it
  to a later session.
- 2026-11-17, evening, before session 2 ran (reason: the review of the session-2 program, `reports/09`, rounds 1-3;
  decided by the coordinator, always in the reading that searches less):
  - **Rule 3 and session 1 (D1).** The single faults of the Fast model already scanned count toward the Fast model's
    500,000: the 23,797 of session 1 at d = 9 and the 355 of its d = 3 code exercise, 24,152 in all (the rules count the
    listing of faults as search; section 3 counts session 3's single faults toward the Accurate model's 500,000). The
    budgets of section 1 are unchanged; the program counts 24,152 as prior evaluations and stops when the total reaches
    500,000, which can cut at most 24,152 of the 25,000 candidates of family C, basis Z, the last in the order.
  - **Section 0, last item (D2).** Session 2 does not attach session 1's large outputs. It carries the two small files
    of session 1 it needs (the comparison summary of the Fast model and the single-fault scan summary, SHA-256 pinned)
    and rebuilds the mechanism lists from the circuit; it stops if their counts or the circuits' SHA-256 differ.
  - **Family A.** The exact minimum-weight path found by the plain Dijkstra on the original weights is the first path of
    family A (it counts toward the 2,000), then the distinct paths of the randomised runs. Distinct paths are distinct
    sets of edges of the matcher's graph (after PyMatching merges parallel edges); the 2,000 count minimum-weight paths
    before they are mapped to mechanisms (dropped paths are counted apart); one u per matcher edge per run, shared by
    both layers; the subsets of one size come in the order of `itertools.combinations` of the positions along the path.
  - **Family B.** The 500 chains may advance together, one step at a time; a proposal evaluated before is decided by its
    stored s, so each chain follows the same path as when the seeds run one after the other. A decision "whose voxel is
    not in the symptom of F" is a decision (rule 1's sense) equal to 1 whose (round, row, column) carries no detection
    event of F in the network input (channels 0 and 1). A mutation is drawn as: a move uniformly among the allowed
    ones, then a member uniformly, then (replace, add) a mechanism uniformly among those that share a detector with that
    member and are not in F; after 64 draws without an allowed mutation the step proposes nothing. A step whose
    proposal was evaluated before is still one of the 150 steps; it is not evaluated or counted, and its stored s
    decides whether it is kept. The acceptance compares the integer s only; the tie-break by the smaller decision margin
    orders the seeds, not the acceptance.
  - **Generators and order.** Family A's runs use numpy `default_rng(seed)`; chain k of family B
    `default_rng([seed, k])`; family C's order is `default_rng(seed).permutation` of the sorted list of pairs. Inside a
    family, basis X then basis Z.
  - **Hits and confirmation.** A hit is a hit of the double-precision screen; a candidate that fails only in the 16-bit
    emulation is reported and not sent to NVIDIA's module. The emulation runs inside the search step, before anything of
    NVIDIA's. Confirmation step 2 runs NVIDIA's module on a file of the hits with at least 256 rows per basis (hits
    repeated) and at most 2,000 distinct hits per basis (the first in evaluation order; a truncation is recorded), in
    double precision and in its two 16-bit modes, plus one all-zero syndrome (stop rule 2).
  - **Section 4, the case below the cap.** If the families of section 1 end (every budget used or every candidate
    exhausted) before 500,000 candidates are counted, with no hit, the search fixed here is exhausted; its unused budget
    is not spent later, because a family chosen after looking at results is not allowed (section 3); rule 3 stops the
    Fast model as in the first bullet of section 4.
