# Exhaustive pairs at d = 9 — amendment 2 (2026-11-28, written before any run that uses it)

Decided by the author on 2026-11-28 (~14:55 local), before any block of the full runs had been evaluated, for one
reason only: Kaggle kept the first full run on a T4 card queued for about four hours.

1. Card. A full run may use one NVIDIA Tesla P100 card instead of T4 cards, when no T4 session is available.
   Nothing else changes: what is evaluated, the order of the pairs, the blocks, the thresholds, the margin of
   rule 1, the double-precision re-evaluation, the stop rules, the ledger and the sentences (a), (b), (c) of the
   plan (`PLAN_ESTUDIO_PAREJAS_D9.md`, SHA-256 e0b713bf...554788) and amendment 1 are unchanged.
2. Cross-check across cards. Block X-0000 was evaluated on a T4 card by the timing run. A run on a P100 card
   evaluates X-0000 as its first block. Before its results are used, a pure comparison checks, pair by pair, that
   the P100 run's outcomes of X-0000 at both p (screen predictions of the pipeline and of the matcher, the list of
   pairs re-evaluated in double precision, the double-precision outcomes and the counts) are identical to the
   T4 timing run's. Single-precision logits may differ in the last bits between cards; a pair whose screen
   decision is inside the margin is re-evaluated in double precision in either case, so outcomes must agree. Any
   difference in an outcome or in the list of pairs re-evaluated stops the study: no block of that run is used,
   and the difference is reported.
3. The cross-check's passes are counted in the study's ledger; block X-0000 is counted once.
4. The card type of every run is recorded in its summary and stated in the paper's description of the study.
