# Idea A (P6): plan of session 3, written 2026-11-18 BEFORE anything of it is run

Resumen para el autor (en español): la sesión 2 encontró 490 conjuntos de 3 o 4 fallos con los que la red «rápida» de
NVIDIA más el corrector clásico se equivocan y el corrector clásico solo acierta; el programa de NVIDIA, tal como se
publica, da lo mismo. Todavía no son «casos demostrados» (regla 4). La sesión 3 hace tres cosas, en este orden:
(1) demuestra o descarta cada uno de los 490 con dos pruebas que no dependen del redondeo de la máquina ni de cómo
desempata el corrector clásico; (2) traslada los casos demostrados a códigos más grandes (distancias 11 y 13) para ver
si el fallo se repite y la pérdida crece con el tamaño (regla 5, tercera condición), y al modelo «preciso» a distancia
13 (regla 5, primera condición); (3) calcula, de una forma fijada aquí, a partir de qué tasa de error el fallo pesa más
que el corrector clásico solo (regla 5, segunda condición). Este plan no cambia ninguna regla de `REGLAS_DE_PARADA.md`.

The stop rules are not changed by this plan. It fixes, before any of it runs, how session 3 decides rule 4 for the hits
of session 2 and evaluates the three conditions of rule 5. Changes are written in section 6, dated, before the run they
affect. Inputs: the hits of session 2 (`kaggle/resultados/2026-11-18_144215_sesion2/ideaA_results_small/work/session2/
search_fast_d9/fast_d9_T9_multi_hits.json`, its `..._hits_for_nvidia.json` and `confirm_hits/confirm_hits.csv`;
`reports/10_session2_result_2026-11-18.md`). The 490 hits are evaluated again from their member lists, not trusted.

## 1. Rule 4 for the hits of session 2 (Fast model, d = 9, T = 9, p = 0.006 and 0.003)

A hit H (a set of mechanisms of the undecomposed DEM of one basis) becomes a **demonstrated case at p** iff all of:

- **(R4.2) NVIDIA as shipped** at p: already established in session 2 (`confirm_hits.csv`, `confirmed_as_shipped` True
  at p). Not repeated.
- **(R4.3) Decisions independent of rounding.** A forward pass of the network on the input of H in interval
  arithmetic: inputs exact; weights the exact values of the fp16 file; every convolution as a centre-radius enclosure
  with a rigorous bound of the floating-point error of the sum (outward rounding or an a-priori bound of the type
  gamma_n = n u / (1 - n u) applied to the absolute sums); GELU in its tanh form enclosed on each interval (GELU is not
  monotone below about -0.75: the enclosure must use its minimum when the interval contains it); the bias added inside
  the enclosure. R4.3 holds iff for every decision voxel (rule 1's 2,097) the logit interval lies entirely on one side of
  the threshold 0 and the side equals the double-precision decision. The cells read without effect are not required.
- **(R4.4) Outcome independent of the matcher's tie-breaking.** With the exact edge weights of the matcher at p (the
  graph PyMatching builds from the decomposed DEM, before any integer rounding of its own), compute for the raw symptom s
  and for the residual s' after pre-decoding the minimum total weight of a correction in each of the two logical classes:
  W(s, right), W(s, wrong), W(s', right), W(s', wrong), where "right" for s' is the class that makes the pipeline's final
  answer right given the pre-decoder's own logical flip. Exact method: shortest paths between the events and to the
  boundary in the graph doubled by the observable parity, then a minimum over perfect matchings with the parity
  constraint by dynamic programming over subsets (exact for up to 20 events; a hit with more events is "not decided").
  R4.4 holds iff W(s, right) < W(s, wrong) - delta and W(s', wrong) < W(s', right) - delta, where delta bounds the
  weight discretisation of PyMatching (the implementer finds and documents it from PyMatching 2.4's source; if it cannot
  be bounded, delta = 1e-6 times the largest of the four weights, and this is said in the report). Then every exact
  minimum-weight matcher, whatever its tie rule, succeeds on s and fails on s'.

Order: the 8 three-fault hits first, then the 482 four-fault hits in the evaluation order of session 2. Time budget for
R4.3: 4 hours of the session; hits not reached are "not decided" and counted. R4.4 is run for all 490 before R4.3.
A hit for which R4.3 or R4.4 fails is "not demonstrated" (counted, kept, never re-tried with another method).

## 2. Rule 5, third condition: does the same failure appear in larger codes? (Fast model, d = 11 and d = 13, T = d)

For each demonstrated case at d = 9 with 3 faults, and for the first 40 demonstrated 4-fault cases (evaluation order):

- **Transfer.** Each fault of the case is a circuit-level fault (a Pauli on given qubits at a given instruction of a
  given round). Its image in the code of distance d' is the same Pauli at the qubits with the same coordinates relative
  to the corner of the patch nearest to the centre of the case's bounding box (the corner is the same for all faults of
  the case), at the same round (the final round maps to the final round: precision of 2026-11-19, section 6) and the
  same position of the instruction inside the round. If an image falls outside the
  patch or onto a different gate, the transfer is "not possible" (counted). The image of the case is the set of
  mechanisms of the d' circuit that contain those faults; if a fault maps to no unique mechanism, the transfer is "not
  possible".
- **Evaluation** at d' in the same way as session 2 (my copy in double precision; PyMatching alone and pipeline at
  p = 0.006 and 0.003), then R4.3 and R4.4 at d' for every transferred hit, then (R4.2) NVIDIA's module as shipped on
  the transferred hits **only if the author says yes** to running NVIDIA's code in session 3 (otherwise R4.2 at d' is
  "not decided" and the condition cannot be met in this session).
- **Rule 5(c) holds** iff at least one case with 3 faults is demonstrated (R4.2, R4.3, R4.4 at the same p) at d = 9, at
  d = 11 and at d = 13 (not necessarily the same case): the pipeline's guaranteed correction radius stays at most 2
  while PyMatching's (at least (d-1)/2 for the graph-like distance d) grows, so the loss grows with d.

## 3. Rule 5, first condition: the Accurate model at d = 13 (T = 13)

The images at d = 13 of section 2 (both bases) are also evaluated with the Accurate model, then R4.3 and R4.4 for its
hits, then R4.2 under the same yes as section 2. Each evaluated image counts toward the Accurate model's 500,000 of
rule 3. **Rule 5(a) holds** iff at least one image is a demonstrated case for the Accurate model. (The exhaustive
single-fault scan and a search of its own for the Accurate model are NOT in session 3.)

## 4. Rule 5, second condition: at which error rate does the failure outweigh the classical decoder? (d = 9)

"Counting both sides the same way" is fixed here as: both sides are sums of the exact probabilities of explicit fault
sets found by the same procedure and certified in the same way.

- **Pipeline side, F_pipe(p):** the demonstrated cases of section 1 and their translations in time (the same faults one
  round earlier or later, every shift that keeps all faults inside rounds 1..T-1; each translation evaluated and
  certified by R4.3 and R4.4, not assumed): F_pipe(p) = sum over distinct certified sets W of prod_{i in W} p_i(p) times
  prod over the other mechanisms of (1 - p_j(p)), with p_i(p) the mechanism probabilities of the circuit at physical
  error rate p (the circuit's own noise model at p).
- **PyMatching side, F_PM(p):** the same procedure for PyMatching alone: the subsets of size 5 of the minimum-weight
  logical paths of family A of session 2 (both bases) and their translations in time, each evaluated with PyMatching
  alone and kept iff PyMatching alone fails, certified by the analogue of R4.4 (W(s, wrong) < W(s, right) - delta).
- **p*** = the largest p on a grid of 61 values log-spaced from 1e-5 to 1e-2 at which F_pipe(p) >= F_PM(p); the grid
  values at which F_pipe and F_PM are evaluated are computed from the circuit at each p (mechanism probabilities change
  with p; the sets do not). Precised on 2026-11-19 (section 6): at each grid value a set counts only if it is
  evaluated and certified at that value.
- **Rule 5(b) holds** iff p* > 1e-4. Both sides are lower bounds of the two logical error rates; this is said wherever
  p* is printed. As information only (it does not decide rule 5(b)): PyMatching alone's logical error rate sampled at
  p = 0.006, 0.004, 0.003 (one million shots per p and basis in my copy), with its fit to a p^5 law.

## 5. What session 3 does not do

- No change of any rule, threshold, budget or definition after looking at results; no new search family at d = 9.
- No public file, no contact with anyone (warning NVIDIA, or an expert reader, is the author's decision: rules,
  "Lo que hace el autor").
- No calculation on the laptop.

## 6. Record of changes to this plan

- 2026-11-18, before anything was written or run: the author said yes to running NVIDIA's code in session 3, only on
  the transferred hits (`reports/11_si_del_autor_2026-11-18.md`), so R4.2 at d' is done in session 3 (sections 2-3).
- 2026-11-19, after the code was written and before anything of session 3 ran (`reports/13_precisiones_2026-11-19.md`):
  - **Section 2, "at the same round" (the author's decision):** a fault in the final round of the d = 9 circuit maps
    to the final round of the d' circuit; every other round keeps its number. (Read literally, the final round of
    d = 9 would land on a bulk round of d', where the instruction is a different one.)
  - **Section 4, the sets at each grid value (coordinator, author informed):** at each grid value p a set counts on
    either side only if it is evaluated and certified at that p: the matchers and R4.4 are built at that p (R4.3 does
    not depend on p). This replaces "(mechanism probabilities change with p; the sets do not)": without it, "both
    sides are lower bounds" would not be guaranteed at the grid values other than 0.006 and 0.003 (reading 1, M1).
  - **Section 2, "the first 40 demonstrated 4-fault cases (evaluation order)" (coordinator):** read literally, 40 in
    all, in session 2's evaluation order. No change.
  - **R4.3, the elementary functions (coordinator, author informed):** the enclosure must not rest on the accuracy of
    numpy's tanh or exp. Their values at interval endpoints are computed with directed rounding by a correctly rounded
    library (MPFR through gmpy2, or Arb through python-flint), installed on Kaggle; if neither installs, mpmath
    interval arithmetic is used within R4.3's budget, in the order 3-fault hits at d = 9, transferred hits (Fast,
    d = 11 then 13), Accurate images at d = 13, 4-fault hits at d = 9, translations of section 4; whatever the budget
    does not reach is "not decided" and counted, never assumed. The enclosure that assumes a relative error of 1e-13
    for numpy's functions is kept as information only (reading 1, M2). Precision of the same day (coordinator,
    round 3, item R2-R2r2-m4): the correctly rounded library is MPFR through gmpy2 (version pinned in the run script);
    Arb through python-flint is not used, because its code could not be tested before the run; if gmpy2 does not
    install, the mpmath fallback above applies.
  - **Section 4, grid values with no comparison (coordinator, before the run; reading 1 of round 3, R1-R1r3-m1):**
    at a grid value where no PyMatching-side set is certified (F_PM = 0), or where both sums are zero, there is no
    comparison: that value counts neither as F_pipe >= F_PM nor as F_pipe < F_PM; such values are counted and
    printed. (The literal text would count them as F_pipe >= F_PM. A sum of certified sets that is zero only says
    that nothing was certified there, so comparing it is not a comparison of the two decoders; by the reader's own
    argument such a value does not arise at d = 9.)
  - **R4.3, the gmpy2 version (coordinator, before the run; reading 2 of round 3, R2-R3-m4):** if pip cannot replace a
    gmpy2 that is already on the image, that version is used and recorded: MPFR rounds correctly in every version,
    and the backend checks itself against mpmath when it loads.
