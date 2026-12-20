# Idea A (P6), session 2 on Kaggle: result (coordinator, 2026-11-18)

Source of every number: `kaggle/resultados/2026-11-18_144215_sesion2/ideaA_results_small/` (`STATUS.txt`,
`SESSION2_SUMMARY.txt`, `work/session2/search_fast_d9/*`, `work/session2/confirm_hits/*`), downloaded on 2026-11-18
with step 6 of `kaggle/PASOS_KAGGLE_S2.md`. Nothing was recomputed on the laptop. Large outputs stay in the private
output of notebook `KAGGLE_ACCOUNT/ideaa-session-2`.

## What ran

- Private notebook `KAGGLE_ACCOUNT/ideaa-session-2`, version 1, pushed 2026-11-18 05:44 (local), code dataset version
  of the same morning. Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130. 78.2 minutes. Cost 0 EUR.
- Rules file SHA-256 `e93c4866...58245a` (accepted, block hash as pinned); plan file SHA-256
  `7fafe3ed...49a62c` (PLAN_SESION_2.md with section 5 of 2026-11-17 evening); prior evaluations 24,152 (plan §5, D1).
- Status: `SESSION ENDED: THE SEARCH FOUND AT LEAST ONE HIT` (exit 12). Steps: self-checks 0; search 8 (hits); NVIDIA
  set-up 0; dump of the hits with NVIDIA's code 0; confirmation 30 (at least one hit holds as shipped).

## The search (Fast model, d = 9, T = 9, p = 0.006 and 0.003)

| family | basis | budget | evaluated | how it ended |
|---|---|---|---|---|
| A | X | 150,000 | 246 | candidates exhausted (one distinct minimum-weight path found in 20,000 runs) |
| A | Z | 150,000 | 246 | candidates exhausted (one distinct minimum-weight path) |
| B | X | 75,000 | 23,003 | steps done |
| B | Z | 75,000 | 24,261 | steps done |
| C | X | 25,000 | 25,000 | budget used (2.4 % of the 1,039,873 adjacent pairs) |
| C | Z | 25,000 | 25,000 | budget used (2.4 % of 1,039,963) |

97,756 candidates evaluated (ledger of rule 3: 24,152 + 97,756 = 121,908 of 500,000; cap not reached). Stop rule 2:
no decision on the zero syndrome in either basis. W_min = 33.07 (X) and 33.59 (Z), 9 edges.

## Hits (pipeline wrong, PyMatching alone right, in my copy in double precision)

- **490 distinct hits**: basis X 283 (278 with 4 faults, **5 with 3 faults**), basis Z 207 (204 with 4, **3 with 3**).
  No hit with 2 faults. At p = 0.003: 281 (X) + 207 (Z); at p = 0.006: 280 (X) + 202 (Z). 472 of the 4-fault hits and all
  8 three-fault hits are hits at both values of p.
- Families (from the details of the first 200 per basis, 400 of 490): family A 26 + 26 (all with 4 faults, subsets of
  the one minimum-weight logical), family B the rest (all 8 three-fault hits are from family B). Family C (adjacent pairs)
  gave none.
- The three-fault hits each contain one or two faults of a rarer kind (a two-qubit Pauli that fires three or four
  detectors, probability about 2e-4 at p = 0.003) together with ordinary single-qubit faults (about 3.6e-3). Decision
  margins of the eight: 0.40, 0.021, 0.21, 0.35, 0.044, 0.57, 0.021, 0.43.
- Information, not hits: 17 candidates on which PyMatching alone also fails at some p; 2,864 with a decision inside the
  margin of rule 1b; my 16-bit emulation agrees with the double-precision verdict on every hit.

## Confirmation with NVIDIA's own code (plan section 2, step 2; author's yes of 2026-11-17)

- NVIDIA's repository cloned at the pinned commit 12bbeb13, unmodified, only because there were hits.
- On all 490 hits and both p (980 rows): NVIDIA's network in double precision, in its as-shipped 16-bit run with and
  without its compile step, and its unmodified program run twice, all give the pipeline failure; my copy and NVIDIA's
  agree on every row (`copies_agree` True 980 of 980). **Confirmed as shipped at some p: 490 of 490** (472 + 8 at both p,
  10 at one p).

## What this is, and what it is not yet

- It is: explicit sets of 3 and 4 circuit faults at d = 9 on which NVIDIA's released Fast pre-decoder followed by
  PyMatching returns the wrong logical outcome while PyMatching alone returns the right one, reproduced by NVIDIA's own
  unmodified code in its deployed arithmetic.
- It is NOT yet a "caso demostrado" (rule 4): two steps of the plan are still to be written, reviewed and run:
  step 3, a certificate independent of rounding (interval arithmetic of the network; some margins are small, 0.021);
  step 4, independence from the matcher's tie-breaking (the wrong-class correction of the residual strictly lighter, and
  the right class strictly lighter for the raw syndrome, with the matcher's exact weights).
- Rule 5 (what is worth an article) is not evaluated yet: (a) a case in the Accurate model, (b) the crossing with the
  classical decoder above 1e-4 at d = 9 counting both sides the same way, (c) a pattern that repeats and makes the loss
  grow with code size. A 3-fault failure at d = 9 means, if certified, that the pipeline's guaranteed correction radius
  is at most 2 faults where PyMatching's is 4; whether the same local patterns fail at d = 11 and 13 is (c).
- Rule 7: before any write-up, a fresh check that no other group or NVIDIA has published such a check. First check,
  2026-11-18 (arXiv API, titles and abstracts only, 5 queries on pre-decoder / predecoder / Ising + NVIDIA / neural
  decoder + fault distance): no work reports explicit low-weight fault sets on which NVIDIA's pre-decoders fail. Nearest:
  arXiv:2609.04557 (Sep 2026, "A Sim-to-Real Study of Surface-Code Decoder Benchmarking": "the first independent
  evaluation of NVIDIA's Ising pre-decoder on hardware", statistical, at distances below the receptive field; to be
  credited), arXiv:2607.28422 (QAdapt, compares logical error rates with Ising-Fast), arXiv:2608.02030 (Zero-G),
  arXiv:2611.18476 (Beyond Blossom), arXiv:2611.16271 (a review of hierarchical decoding). Not read beyond the
  abstracts; full texts to be read before any write-up.
- Decision date: 2026-11-29. The decisions of what to do with a demonstrated case (warn NVIDIA first, find an expert
  reader) are the author's (`REGLAS_DE_PARADA.md`, "Lo que hace el autor").
