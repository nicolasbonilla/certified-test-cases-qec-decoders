# Amendment 1 to PLAN_ESTUDIO_PAREJAS_D9.md: both graphics cards from run 2 on

Written on 2026-11-28, after the timing run and while run 1 (one card) was queued, before run 2 and before any code
of this amendment was written or run. **Decided by the author on 2026-11-28, for speed only.** The pinned plan
(`PLAN_ESTUDIO_PAREJAS_D9.md`, SHA-256 `e0b713bf2db563de1df56429123fafd0671dee76faea522c712206ab28554788`) is not
edited; where they differ, this amendment applies from run 2 on. Run 1 is left exactly as it was sent.

Reason: the timing run showed that Kaggle's T4 machine has two Tesla T4 cards and that the card is the limit of the
screen (1,002 pairs/s on one card). Using both roughly halves the time.

## What does NOT change

What is evaluated (every pair, both bases, both p, the mechanisms and their indices), the blocks of 250,000 ranks,
the screen and double precision (the same, unchanged evaluation code), the margin and the limits, which pairs are
re-evaluated, the two proofs, the stop rules, the ledger's meaning, the budget and the sentences (a), (b), (c) of
plan section 6. A block is still recorded only when its screening and all its double-precision passes are done.

## What changes

1. **Two worker processes, one per card** (`CUDA_VISIBLE_DEVICES=0` and `=1`), each running the unchanged driver
   (`src/pq_run.py`) on its own blocks, with its own state (checkpoint) and ledger files.
2. **The split is fixed and deterministic:** block k of either basis belongs to card k mod 2 (blocks X-0, X-2, …,
   Z-0, Z-2, … to card 0; the odd ones to card 1). Each card takes, in the fixed order of plan section 1, the first
   block of its share that has no record. Blocks recorded earlier (run 1) are never evaluated again.
3. **A pure function merges** the states and ledgers of the two cards (and of the earlier notebooks) into one state
   and one ledger. A block recorded twice with different contents stops the study (it would have been evaluated
   twice); the same record inherited by both cards counts once. Every block is evaluated exactly once overall; the
   enumeration is complete when every block of the fixed order has exactly one record.
4. **Cross-check at the start of every run:** before any new block, both cards evaluate the same fixed block,
   X-0000 (already recorded by run 1), with the unchanged code. Their per-pair outcomes (by the screen and in double
   precision, at both p), their lists of re-evaluated pairs with the reasons, and their counts must be identical to
   each other and to the stored record of X-0000; otherwise the run stops with an exit code of its own (16) before
   any new block. These passes are counted in the study's ledger (uses `screen:crosscheck`, `f64:crosscheck`); the
   cross-check block is not recorded again and is not counted twice in the enumeration.
5. **If only one card is present,** the launcher says so and runs the single-card path of the plan (one worker
   taking every block without a record, in the fixed order), without the cross-check between cards.
6. **A worker that fails** (a stop rule, a defect, an error) stops the other one cleanly (it closes the blocks it
   can and writes its state); the run's exit code is that of the stop. After a cut of one or both workers, the next
   run merges what each recorded and goes on with the first block of each share that has no record.
7. Each card's driver uses one double-precision process (two in all), as the processor has four cores.

The programs of the study pin the SHA-256 of this file and refuse the two-card path if it differs.
