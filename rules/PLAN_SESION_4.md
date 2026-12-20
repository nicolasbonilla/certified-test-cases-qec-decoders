# Idea A (P6): plan of session 4, written 2026-11-20 BEFORE anything of it is written or run

Resumen para el autor (en español): la sesión 3 demostró casos en el modelo «rápido» (3 fallos a distancia 9; 4 a
distancias 11 y 13), pero en el modelo «preciso» solo se probaron 48 casos trasladados, y no falló ninguno. La sesión 4
es la búsqueda propia del modelo «preciso» a distancia 13, con todo lo que permite el tope de la regla 3 (500 000
candidatos por modelo; quedan 499 952 y todos tienen aquí un uso fijado): todos los fallos sueltos, los 490 casos del
modelo «rápido» llevados a distancia 13, esos mismos patrones colocados en otras posiciones del código y en otras
rondas, trozos de los caminos lógicos más ligeros y casi más ligeros, y una búsqueda local que recibe lo que las otras
familias no gasten, con conjuntos de 1 a 6 fallos. Una primera criba rápida se hace en la tarjeta gráfica; los casos
dudosos, los posibles fallos y una muestra del 1 % se repasan con mi copia exacta, y si la criba y la copia no
coinciden, la sesión se para. Todo caso que aparezca se demuestra como en la sesión 3 (programa de NVIDIA solo sobre esos
casos, sin depender del redondeo ni de los empates). Si sale al menos uno, se cumple la primera condición de la regla 5;
si la búsqueda se completa sin ninguno, la regla 3 para la búsqueda en este modelo. Este plan no cambia ninguna regla de
`REGLAS_DE_PARADA.md`. Las correcciones del 20-11-2026, hechas tras una lectura crítica antes de escribir o ejecutar
nada, están en la sección 7.

The stop rules in `REGLAS_DE_PARADA.md` are not changed by this plan. This plan fixes, before any of it is written or
runs, what the bounded search of rule 3 searches in the Accurate model, in which order, with which seeds and budgets,
what counts as a hit, and how a hit is demonstrated (rule 4) and scored (rule 5(a)). Any later change is written in
section 7 with a date and a reason, before the run it affects.

## 0. Facts this plan uses

- Accurate model (model 4, receptive field 13), offered by NVIDIA only at d = 13; here d = 13, T = 13, both bases,
  p = 0.006 and 0.003 (the values of sessions 1-3). Rule 1 (1a and 1b) and rule 2 passed for it in session 1
  (`kaggle/resultados/2026-11-17_154931/`); margin of rule 1b: 0.01403 (0.014029439426623824 in session 1's
  comparison summary); 6,409 decisions per shot.
- Rule-3 ledger of the Accurate model before session 4: 48 (session 3: its 48 images, one evaluation each). Cap
  500,000; so at most 499,952 candidates are evaluated in session 4, in all of its runs (section 1 says what is
  counted and how a later run starts).
- My numpy copy in double precision: 0.204 s per shot (Accurate, d = 13, Kaggle CPU). 500,000 shots at that speed
  would take 28 hours, so the screen runs on the graphics card (section 2).
- Session 3 (`reports/14_session3_result_2026-11-19.md`): 490 demonstrated cases of the Fast model at d = 9 (8 with 3
  faults), demonstrated 4-fault images at d = 11 (11) and d = 13 (1); the Accurate model had no hit on the 48 images
  tested. The certificates R4.3 (rigorous, MPFR) and R4.4 (exact matching) and the transfer (corner rule, final round
  to final round) are written, reviewed and ran on Kaggle.
- The d = 13 circuits (session 3, `logs/03_transfer.log`): 2,184 detectors per basis; 40,073 mechanisms of the
  undecomposed model in basis X and 40,072 in basis Z.
- The author's yes of 2026-11-20 (`reports/15_si_del_autor_2026-11-20.md`): NVIDIA's code, unmodified, at the pinned
  commit 12bbeb13, in the private Kaggle notebook of session 4, ONLY on the hits that the search finds.
- Inputs (in the new version of the code dataset `ideaa-decoder-audit-code`, folder `session3_inputs/`; SHA-256 as
  Kaggle listed them in session 3's `FILES_COPIED.tsv`; the program stops before anything else if a file is missing
  or differs): `section1_results.json` 843b3f74f5682663cb951c5c3c0b5b91cb5b5186b22c093ea2ee9ebacb9eebb3 (the 490
  cases: basis, id, members at d = 9, number of faults, `order`, verdict per p); `transfer_results.json`
  e32e5a511cfef57564027a13add4e06b54c59b9394253075f24680487483847d (the 48 images at d = 13, compared with family T's
  images of the same cases); `s3_rule3_ledger_accurate.json`
  91e410f7ca53d96bbd42ab2f63fcd46314f7d64177690c3161f14312cc021656 (the prior 48; weights
  a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b); `s3_rule3_ledger_fast.json`
  8e51bbe50ba2acad89f8c07e705b1856a8297c6023e40d63074bb9aa44dcbde5 (information: the Fast ledger is not touched);
  `session3_summary.json` 3a084b1e512ba1672cb0667b11aa17e4324b8942377a458977d32c586fa32b07 (exit 21, 490
  demonstrated). Also, as in session 3: session 1's `compare_accurate_d13_summary.json`
  cb993891657342a98a568525c0992813fcb87a601eeede091967b1c908c06690 (RULE 1 PASS, margin 0.014029439426623824) and the
  session-2 files pinned in `s3_common.SESSION2_FILES`; this plan (its SHA-256 is printed and pinned in the code after
  the last entry of section 7); the ledger (and checkpoint) of earlier runs of session 4, if any (section 1, folder
  `session4_prior/`).

## 1. What is searched (Accurate, d = 13, T = 13, both bases, p = 0.006 and 0.003)

A **candidate** is a set F of 1 to 6 distinct mechanisms of the undecomposed DEM of one basis (6 = ceil(13/2) - 1;
PyMatching alone corrects every set of up to 6 faults in the graph-like sense, at finite p this is checked for each
candidate, not assumed). Its symptom is the XOR of the members' symptoms, its observable flip the XOR of theirs.
Candidates are deduplicated as sets within a basis across all families; a duplicate is not evaluated and not counted.
Each candidate is counted once and screened once (both p share the network output; the matcher runs for each p);
section 2 says when it is evaluated again in double precision.

**Budget: 499,952 candidates for the Accurate model in all (rule 3), over all runs of session 4.**

**What the ledger counts.** Rule 3 caps candidates ("Como mucho 500 000 candidatos por modelo"). In session 4 the
ledger (the write-ahead file of `search_multi.Ledger`, never reset) counts each candidate once, written before its
first evaluation (the screen). Its re-evaluation in double precision (section 2), the passes of R4.3 (2 per hit) and
the rows of NVIDIA's module on the hits (section 3) are not new candidates: they are counted apart and reported, never
added to the ledger and never refused by its guard. (Sessions 2-3 counted every forward pass, the reading that searches
less; here that reading could leave no room for R4.2 and R4.3 on the hits the search finds.) A hit whose R4.2, R4.3 or
R4.4 is "not decided" may be demonstrated in a later run without new candidates.

**Earlier runs of session 4 (rule 3).** The prior of the Accurate ledger is 48, read from session 3's
`s3_rule3_ledger_accurate.json` (SHA-256 pinned, section 0). If a run of session 4 has started any evaluation of the
Accurate model and another push follows (after a stop, a cut by a time limit, a crash, or a failed push as happened in
session 3), the ledger file of that run (from its output) travels in the next version of the code dataset (folder
`session4_prior/`, SHA-256 printed) and its prior_evaluations + evaluations_started become the prior of the next run,
as session 3 did (`s3_common.prior_evaluations`). The run script declares whether an earlier run exists; the program
refuses to search when one is declared and its ledger is absent. The coordinator does not push again until that file
is retrieved; if it cannot be retrieved, the author decides before any new push. Counting an earlier run again can only
stop the search sooner. The earlier run's checkpoint (per candidate: members, s, decision margin, verdicts per p and
flags; not its decisions) may travel with its ledger: the next run then resumes exactly, as session 2's resume (the
same candidate streams; a stored candidate is not evaluated or counted again; its stored hits go on to rule 4), but
only if the earlier run did not stop with exit 15 (section 2) and the checkpoint's code fingerprint, weights and
arguments are those of the next run; otherwise the next run starts its work fresh and every candidate it evaluates is
counted again.

Families, in this order:

| order | family | what | budget |
|---|---|---|---|
| 1 | S | every single mechanism, both bases (the exhaustive single-fault scan left open since session 2) | all of them: 80,145 (40,073 X + 40,072 Z, session 3's `03_transfer.log`; recounted and checked) |
| 2 | T | the d = 13 images of the 490 demonstrated cases of session 3 (section 2 of PLAN_SESION_3.md, with its precisions) | at most 490 |
| 3 | D | the same 490 patterns placed elsewhere in space and time inside the d = 13 patch | 55,000 + 55,000 (X + Z) |
| 4 | A | subsets of minimum-weight and near-minimum-weight logical operators of the d = 13 graph | 90,000 + 90,000 |
| 5 | B | local mutation search seeded from S, T, D and A | 64,659 + 64,658, plus what T, D and A of the basis do not use |

Inside a family, basis X then basis Z. The budgets add up to the allowance: 80,145 + 490 + 110,000 + 180,000 + 129,317
= 499,952. Budget that family T, D or A does not use (its candidates exhausted) is added to family B of the same basis;
nothing else moves. If the ledger would pass 500,000 (for instance after an earlier run of session 4), the guard stops
the search there (the last family in the order is the one cut); this is counted and said. Seeds: 20261120 + an offset
per family and basis (A: 0/1, B: 10/11; X/Z); D's order is fixed and uses no seed; the sample of D's fault-injection
check uses 30/31 and the two-path check of section 2 uses 40/41; all recorded in the output.

**Family S.** Every mechanism of the undecomposed DEM of the basis, in index order.

**Family T.** For each of the 490 demonstrated cases of session 3 (its basis, its members at d = 9), its image at
d = 13 by the transfer of PLAN_SESION_3.md section 2 (corner rule; the final round maps to the final round), computed
as in session 3 (`transfer.py`, by fault injection). Images that are "not possible" are counted by reason and not
evaluated. (The 48 images already evaluated for the Accurate model in session 3 are evaluated again here; they are
counted again in the ledger, which can only stop the search sooner.) Before the search, the images of the 48 cases
that session 3 transferred must equal the d = 13 images in `transfer_results.json`, and every image of family T must
give the same verdict (possible or not, and then the same mechanisms) as its placement computed with family D's table;
a difference is a defect and the session stops before the search.

**Family D (motifs).** For each of the 490 demonstrated cases, in the order: the 8 three-fault cases, then the 482
four-fault cases, each group in session 2's evaluation order (field `order` of `section1_results.json`). A
**placement** moves every fault of the case (the representative circuit fault of each member at d = 9, as in the
transfer) by one space vector and one time shift:
  - space: (x, y) -> (x + 2a, y + 2b) in circuit.py's coordinates (one data-qubit step = 2), with a, b integers and
    a + b even (X and Z plaquettes keep their type), counted from the case's own d = 9 coordinates. Every image qubit
    must be a qubit of the d = 13 patch of the same kind (data, X ancilla, Z ancilla). Family T's image is the
    placement (a, b) = (0, 0), (0, 4), (4, 0) or (4, 4) of its corner, at dt = 0;
  - time: one shift dt for all faults of the placement. A fault of round r (`transfer.CircuitLayout`'s numbering) goes
    to round r + dt at the same position counted from the END of its round (as circuit.py writes the rounds: the
    position minus 4 when the fault leaves round 0, plus 4 when it enters round 0, unchanged between rounds 1..T-2;
    round 0 has four more instructions before its first TICK, the data preparation and the ancilla resets, and the
    same ones after it). The image round must be in 0..T-2 = 0..11 (round 12, the final one, has noiseless gates). A
    preparation error (a fault before the first TICK of its round) keeps its kind of round: from round 0 only dt = 0,
    from a bulk round only image rounds 1..11. A fault of the final round (or of the final data measurement) admits
    only dt = 0 and goes to the final round, as in family T;
  - the image instruction must have the fault's name and arguments, and the image qubits must form one target group
    of it (as `transfer.image_fault`). Each image fault must be a circuit location that Stim's explanation of the d = 13
    undecomposed model lists under one mechanism: one table per basis, `explain_detector_error_model_errors`
    (`reduce_to_one_representative_error=False`) over the whole model, built once. A location not in the table, or two
    faults with the same image mechanism, makes the placement "not possible" (counted by reason, not evaluated). A
    seeded sample of 1,000 evaluated placements per basis, and every hit of family D, are checked by fault injection
    (`transfer.py`'s two paths: the image faults injected together give the XOR of the image mechanisms' symptoms); a
    failure is a defect and stops the session.

For one case, the placements come in the order of increasing |a - a_T| + |b - b_T| + |dt| ((a_T, b_T) = family T's
placement; (0, 0) when T's image is not possible), ties in lexicographic order of (dt, a, b). Family T's placement is
a duplicate (of family T) and is not counted again. The basis budget of D is used in this order; the cases not reached
are counted. (Reason for the time rule: in session 3's transferred cases, 708 of 736 fault records lie in round 0, on
the two-qubit noise of CNOT layers 0-2.) These functions are new, in a session-4 module; `transfer.py` stays unchanged
for sessions 1-3.

**Family A (structured).** As family A of PLAN_SESION_2.md section 1 with its precisions of section 5, at d = 13 and
p = 0.006, except which paths are kept. Path 1 is the exact minimum-weight path of the plain Dijkstra; all 20,000
randomised runs are made (perturbation (1 + 0.05 u)), and every distinct path they return is kept whatever its weight
with the original weights (each weighs at most 1.05 W_min, because a perturbed weight is at least the original one and
the minimum path's perturbed weight is at most 1.05 W_min); the paths come in increasing order of that original weight
(ties: the order found), and the first 2,000 distinct paths per basis are kept. (Reason, known before session 4: at
d = 9 the minimum-weight path was unique in both bases, so minimum-weight paths alone would give about 4,004 subsets
per basis at d = 13.) Each path edge is mapped to its undecomposed mechanism (the most probable if several; a path with
an unmapped edge is dropped and counted). For each kept path in that order: all its subsets of size 6, then 5, then 4,
then 3, in the order of `itertools.combinations` of the positions along the path, until the basis budget of A is used.
Reported: W_min, the number of kept paths at W_min (relative 1e-9) and above it, and the largest weight used.

**Family B (local search).** As family B of PLAN_SESION_2.md (score s(F), mutations replace / add / remove, kept if s
does not decrease, chains advancing together, a proposal evaluated before decided by its stored s, with that plan's
precisions of its section 5), with sizes 1 to 6 (add only if |F| < 6, remove only if |F| > 1), seeded from the 500
candidates of the basis with the highest s among those evaluated in S, T, D and A (ties by the smaller decision margin,
taken in double precision when the candidate was re-evaluated and from the screen otherwise, then evaluation order).
The chains advance until the basis budget of B is used or each chain has made 1,000 steps (session 2's 150 steps per
chain gave 23,003 and 24,261 evaluations for 75,000 chain steps).

## 2. How a candidate is evaluated, and what is a hit

- **Screen on the graphics card.** A port of my copy (`src/model.py`) to PyTorch, written here from model.py's own
  definitions (NOT NVIDIA's code), in float32 on the T4:
  - each convolution as `model.conv3d_same` computes it: zero padding of one voxel on round, row and column at every
    layer, the 27 shifted copies side by side in model.py's row order (cross-correlation; the kernel axes are round,
    row, column) and one float32 matrix product (`torch.matmul`) per block, then the layer's bias on every output voxel
    (cuDNN's convolution, whose algorithm cuDNN chooses, is not used);
  - the file's fp16 weights and biases converted exactly to float32; the input (B, 4, T, d, d) exactly as
    `encode.encode` writes it (values 0, 1/2, 1);
  - GELU in its tanh form between layers (`torch.nn.functional.gelu(x, approximate='tanh')`, the constants and the
    order of operations that `model.gelu_tanh` copies) and nothing after the last layer;
  - `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`,
    `torch.set_float32_matmul_precision('highest')`, `torch.use_deterministic_algorithms(True)` with
    `CUBLAS_WORKSPACE_CONFIG=:4096:8` (a T4 has no TensorFloat-32; the switches guard against another card).
- **The screen's decisions decide nothing by themselves.** Its reference is `model.forward(net, x, 'f64')`; model.py's
  'f32', 'fp16' and 'bf16' modes (and its bias_mode) are emulations, not the reference.
  - every candidate that the screen flags as a hit at some p, and every candidate with a decision whose screen logit
    has |logit| <= 0.01403 (the margin of rule 1b, inclusive), is evaluated again by my numpy copy in double precision;
  - a 1 % sample of the other candidates is also evaluated again in double precision: a candidate is in it iff the
    first 8 bytes of the SHA-256 of the text '<basis>:<its mechanism indices in increasing order, in decimal,
    comma-separated>', read as a big-endian integer, are below floor(2^64 / 100);
  - for every candidate evaluated in double precision, Delta_near = the largest |logit_32 - logit_64| over its
    decisions with |logit_64| < 1 (the decisions on which rule 1b's margin was measured) and Delta_all = the largest
    over all its 6,409 decisions are recorded. The session stops (exit 15: "SESSION STOPPED: THE 32-BIT SCREEN
    DISAGREES WITH MY COPY"; the candidates counted so far stay counted) if Delta_near > 1e-3 or Delta_all > 0.01 for
    any of them, or if any decision whose screen logit has |logit| > 0.01403 differs between the screen and double
    precision;
  - step 01 compares the port with my copy on 1,000 inputs per basis (250 shots sampled from the circuit at
    p = 0.006, 250 at p = 0.003, 499 symptoms of 1 to 6 random mechanisms, and the zero syndrome), with the same limits;
    otherwise the session stops before the search;
  - what this rests on: a candidate decided by the screen alone has every decision with |logit_32| > 0.01403. One of
    its decisions differs in double precision only if |logit_32 - logit_64| >= |logit_32| > 0.01403 (when
    |logit_64| < 1) or >= 1 (when |logit_64| >= 1); both are excluded as long as the limits above (1e-3 near the
    threshold, 0.01 everywhere) hold for it too. No proven 32-bit bound of that size exists (R4.3's construction in
    32-bit gives about 2^29 times its double-precision radius), so this rests on the measured Delta, checked on every
    re-evaluated candidate: expected far below the limits for a correct port (session 1's largest 16-bit difference
    was 0.007 near the threshold and 0.032 over all decisions; float32 rounds 2^13 times more finely). The report says
    so and gives the number of re-evaluated candidates and the distribution of Delta_near and Delta_all (largest,
    99.9 % quantile, per family);
  - what is stored for a candidate (decisions, residual, s, decision margin, matching results) comes from double
    precision when it was re-evaluated, and from the screen otherwise.
- **Matching:** PyMatching alone and after the network, at each p, on the double-precision decisions for every
  candidate re-evaluated in double precision, and on the screen decisions for the others (a candidate whose screen is
  not a hit and whose decisions are all outside the margin is not a hit in double precision provided the 32-bit
  difference stays below the margin; this is measured as above, not proven).
- **Hit (to be demonstrated):** in double precision, at some p, the pipeline's prediction is wrong and PyMatching alone
  is right. Also stored, as information: candidates on which both fail, and candidates with a decision inside the
  margin.
- **Stop rule 2** is checked at the start (zero syndrome, both bases, my copy in double precision and the port).
- **Two independent paths** from a candidate to its detection events (DEM XOR against fault injection,
  `circuit.verify_two_paths`) on 200 evaluated candidates per basis (drawn with numpy `default_rng`, seed offsets 40/41)
  and on every hit, as session 2.
- Checkpoints every few minutes; a resumed run does not repeat a candidate (on Kaggle a new push starts its work fresh
  unless the earlier run's checkpoint travels and fits, and its ledger always starts from the earlier runs' ledgers:
  section 1).

## 3. Demonstration (rule 4), only on hits

In this order, for each hit (none of these passes is a new candidate: they are counted apart, section 1):
1. **R4.2:** NVIDIA's module as shipped (double precision, and its 16-bit run with and without its compile step) and,
   through its own launcher, its unmodified program, as in sessions 2 and 3, at the pinned commit, unmodified, in the
   private notebook, ONLY on the hits (the author's yes of 2026-11-20), with the driver and the confirmation of
   sessions 2 and 3 (`reference_dump.py --shots-file`, `confirm_hits.py`). The file for NVIDIA's module holds hit rows
   only: for each basis with hits, at most 2,000 distinct hits (the first in evaluation order; a truncation is
   counted), repeated to at least 256 rows. `reference_dump.py` adds the all-zero syndrome as auxiliary row 0 by
   default (sessions 1-3); in session 4 it is called with a new switch that drops that row (`--no-zero-row`, with
   `--calib-shots 0`; without the switch nothing changes for sessions 1-3), so that NVIDIA's code runs on no row that
   is not a hit (its compile warm-up uses the first row of the file, a hit; its timing loop stays off as in sessions
   1-3), and `confirm_hits.py` does not ask for that row. Stop rule 2 on NVIDIA's module stands from session 1 (both
   models); in session 4 it is checked on my copy and on the port (section 2). If there is no hit, NVIDIA's code is not
   downloaded or run.
2. **R4.3:** the rigorous certificate of session 3 (MPFR through gmpy2, pinned 2.2.1; the mpmath fallback within the
   budget otherwise), budget 180 minutes, in the order: fewest faults first, then evaluation order; hits not reached
   are "not decided" (counted).
3. **R4.4:** the exact class weights with PyMatching's discretisation bound, for every hit at each p, up to 24 events
   (the subset table at 24 events needs about 0.7 GB; `exact_matching.py` takes the limit as an argument and keeps its
   session-3 default of 20); more events: "not decided" (counted). Step limit 20 minutes (section 5), in R4.3's order;
   hits not reached are "not decided" (counted).

A hit is a **demonstrated case** at p if R4.2, R4.3 and R4.4 hold at that p.

## 4. Rule 5(a), and what is reported

- **Rule 5(a) holds** iff at least one demonstrated case exists in the Accurate model at d = 13.
- Reported: counts per family and basis (evaluated, hits, demonstrated, not decided and why); for family D the
  placements "not possible" by reason and the cases not reached; for family A W_min, the kept paths at W_min and above
  it, the largest weight used and the dropped paths; for family B the steps made; the smallest number of faults of a
  demonstrated case; the screen's re-evaluation counts (hits, inside the margin, the 1 % sample) and the distribution
  of Delta_near and Delta_all, with the statement that the screen rests on these measurements; the rule-3 ledger with
  its prior (session 3 and earlier runs of session 4) and, apart, the passes that are not candidates (re-evaluations,
  R4.3, NVIDIA's rows); the SHA-256 of this plan, of the rules and of the inputs of section 0; code hashes; every
  step's time, including the time to build the explanation tables and to generate family D.
- Rule 5(b) and 5(c) are not re-evaluated in session 4 (they were decided in session 3 for the Fast model).

## 5. Time

Within 9 hours of steps (the notebook's limit is 10), with these step limits, fixed now (minutes): set-up and checks
of the inputs 15; step 01 (all self-checks, old and new, among them the port check of section 2) 30; the search
(circuits, explanation tables, family A's paths, family T's images, the screen, the re-evaluations in double precision
and the matching, families S, T, D, A, B) 240; NVIDIA's set-up and R4.2, only if there are hits, 45; R4.3 180; R4.4 20
(in R4.3's order; hits not reached are "not decided", counted); the summary 10. 540 in all; time a step does not use
is not moved to another step.

Estimates (not limits): the screen about 3.8e15 floating-point operations (480,000 x 7.9e9), 15-45 minutes on the T4
in float32; the work on the processor per candidate (encoding, residual, four PyMatching decodings) about 2-4 ms,
15-30 minutes; the re-evaluation in double precision 0.204 s per candidate: the 1 % sample (about 4,800) 16 minutes,
the candidates with a decision inside the margin (2.6 % and 3.2 % of the candidates in session 2 at d = 9; at d = 13
there are three times as many decisions per shot, so 3-10 % is possible) 50-165 minutes; family A's 20,000 Dijkstra
runs per basis and the explanation tables a few minutes each; R4.3 about 7-9 s per hit (session 3: 752 s for 490 Fast
hits at d = 9; the Accurate network at d = 13 has five times as many activations), so 180 minutes certify about 1,200
hits; R4.4 at most about 15 s per hit and p at 24 events.

If the search's step limit is reached, the families not reached are counted and said; the search is then not
exhausted and rule 3 does not stop the Accurate model; a later run of session 4 continues it (section 1, earlier
runs).

If every family ends (budget used, candidates exhausted, or B's 1,000 steps per chain made) before the ledger reaches
500,000, with no demonstrated case, the search fixed here is exhausted: rule 3 stops the search in the Accurate model,
as in PLAN_SESION_2.md section 5 ("the case below the cap"). The unused part of the cap is reported and never spent
later. Hits left "not decided" may still be demonstrated in a later run without new candidates (section 1). If the
ledger reaches 500,000 with no demonstrated case, rule 3 stops the Accurate model as it says.

## 6. What session 4 does not do

- No search in the Fast model; no change of any rule, threshold, budget or definition after looking at results; no
  extension of the cap.
- NVIDIA's code runs only on the hits of this search (no zero-syndrome row, no calibration row: section 3).
- No public file, no contact with anyone (warning NVIDIA, or an expert reader, is the author's decision).
- No calculation on the laptop.

## 7. Record of changes to this plan

- 2026-11-20, before anything of session 4 was written or run (reason: an independent critical reading of this plan
  the same day found the defects below; the plan corrector changed the text in the places named; the rules, the cap of
  rule 3 and the author's yes of 2026-11-20 are unchanged; the first text is kept in
  `versions/2026-11-20_before_session4/PLAN_SESION_4.md`):
  - **Rule 3 across runs (B1).** Section 1, "Earlier runs of session 4": the ledger of an earlier run of session 4 is
    added to the prior of the next run (as session 3's `session3_prior/`); the run script declares an earlier run, and
    the program refuses to search when its ledger is missing. The earlier run's checkpoint may travel too, for an exact
    resume. Section 0 (inputs) and section 2 (last item) say so.
  - **What the ledger counts (B3).** Section 1: each candidate is counted once, before its screen; its re-evaluation in
    double precision, the passes of R4.3 and NVIDIA's rows on a hit are counted apart and never refused by the guard.
    Rule 3's text counts candidates; sessions 2-3 counted every forward pass, which here could leave no room for R4.2
    and R4.3 on the hits.
  - **The screen (B2, m1).** Section 2: the port is fixed exactly (convolutions as `model.conv3d_same`, GELU in tanh
    form, no TensorFloat-32, deterministic); the 1 % sample is fixed by SHA-256; every re-evaluated candidate is
    checked against two limits (1e-3 near the threshold, 0.01 over all decisions) and against any differing decision
    outside the margin; a failure stops the session with exit 15 (13 is session 3's "certificate module contradicted
    itself"); step 01 checks 1,000 inputs per basis; the report says that the screen rests on these measurements, not
    on a proof.
  - **NVIDIA's code only on hits (B4).** Section 3, R4.2: the file for NVIDIA's module holds hit rows only; the zero
    syndrome that `reference_dump.py` adds as auxiliary row 0 is dropped by a new switch (sessions 1-3 unchanged),
    because the author's yes covers no other row. Stop rule 2 on NVIDIA's module stands from session 1.
  - **Budgets and yields (M1).** Section 1: family S is exactly 80,145; family A keeps near-minimum paths (at most
    1.05 W_min) in increasing weight, because the minimum path was unique at d = 9; family B's chains run up to 1,000
    steps; budget that T, D or A does not use goes to B of the same basis; the 19,317 candidates that the first table
    left unassigned (it summed to 480,635) go to B (64,659 + 64,658), so the budgets add up to 499,952. Section 5: the
    case below the cap. The summary in Spanish is updated.
  - **Family D (M2, M3).** Section 1: placements by (a, b) with a + b even and one time shift counted from the end of
    the round; round 0 allowed; preparation errors keep their kind of round; the final round only at dt = 0;
    mechanisms from one table of Stim's explanation per basis, checked by fault injection on a sample and on every hit
    of D; family T's images compared with session 3's and with the table.
  - **Time (M4).** Section 5: a limit for every step, the estimates, and what a cut search means.
  - **Inputs (M5).** Section 0: the files session 4 reads, with SHA-256.
  - **R4.4 (m2).** Section 3: up to 24 events (about 0.7 GB), the limit an argument of `exact_matching.py` (default 20
    kept for session 3), 20 minutes.
  - **Seeds and checks (m3, m4).** Section 1: the tie-break margin of family B's seeds is taken in double precision when
    there is one; family D's order uses no seed (30/31 seed only the sample of its fault-injection check); section 2:
    session 2's two-path check on 200 candidates per basis (40/41) and on every hit.
