# Amendment 3 to PLAN_ESTUDIO_PAREJAS_D9.md: the two-card run is the first full run; the cross-check reference

Written on 2026-11-28, before the first full run of the study and before any code of this amendment was written or
run. Decided by the author on 2026-11-28. The pinned plan and amendment 1 are not edited; where they differ, this
amendment applies. (Amendment 2, a fallback to another card written by the coordinator, was not used.)

1. **Run 1 never ran.** It stayed queued on Kaggle for about four hours and the author cancelled it. No block of the
   enumeration has been evaluated. The two-card run (amendment 1) is the first full run; it is chained to the output
   of the timing run.
2. **Nothing of the timing run enters the enumeration** (plan section 5, unchanged): blocks X-0000 and Z-0000 of
   the timing run are not records of the enumeration, and every block of the fixed order (568 blocks, 284 per card)
   is evaluated by the full runs. Only the timing run's passes are in the ledger (once).
3. **The reference of the cross-check** (amendment 1, point 4, which said "already recorded by run 1"): the stored
   record of block X-0000 is the enumeration's own record when it exists; until then it is the timing run's record
   of X-0000 (same code, one card). The launcher keeps a copy of that reference in its output, so that the next run
   finds it. Everything else in amendment 1 point 4 is unchanged: both cards must give results identical to each
   other and to the reference, else exit 16 before any new block.

The programs of the study pin the SHA-256 of this file and refuse the two-card path if it differs.
