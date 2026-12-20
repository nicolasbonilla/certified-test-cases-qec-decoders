# PLAN_VERIFICACION_NIVEL2 — level 2 of the deposit's verification script on the sets of stages 4 to 6

**Date: 2026-11-28.** Written after all the results of the audit (stages 1 to 6, measurements F and G) had been
seen, and after level 1 of the script had passed on the same sets on Kaggle (506 sets, also with
`--fault-injection`). Decided by the author on 2026-11-28. It changes no earlier plan; the frozen plans
(`PLAN_SESION_5.md`, `PLAN_SESION_6.md`, `PLAN_SESION_7.md` and the others) are not edited, and their digests
stay as recorded.

## 1. Purpose

A re-check only. Level 2 of `verify/verify.py` recomputes, for sets that are already certified, the network's
decisions in double precision and the interval certificate, from the released weights, and compares them with
the values stored by the sessions. It is **not a search**: it evaluates no new fault set, adds no candidate,
and **cannot add or remove a certified set**. Its outcome is a statement about the deposit (whether its stored
values are reproduced), not a new result of the audit.

## 2. Selection, fixed now

**All the Fast-model sets certified by stages 4 to 6**, as the deposit's data files list them, and no other:

| stage | data file | sets | certified at |
|---|---|---|---|
| 4 (session 5, part B), d = T = 13 | `data/certified_fast_d13_search.json` | 184 | p = 0.006 (172 also at 0.003) |
| 5 (session 6), d = T = 17 | `data/certified_fast_d17.json` | 256 | both p |
| 6 (session 7), d = T = 21 | `data/certified_fast_d21.json` | 66 | p = 0.006 (the vendor's code ran at that p only) |
| | | **506** | |

Command: `python -B verify/verify.py --level 2 --only-stages --weights-fast <file>`. The network's decisions do
not depend on p (the pre-decoder reads the syndrome only); the comparison is made once per set.

**The Accurate model is not run.** Its budget of rule 3 is spent (500,000 of 500,000). Its level 2 stays the
earlier fixed-seed sample of 50 of its 584 certified sets (session 5, part A).

## 3. Passes and the budget of rule 3 (Fast model)

Per set, level 2 makes exactly **two forward passes** of the audit's copy of the Fast network: one in double
precision (`pipeline.run_network(..., mode="f64")`) and one in interval arithmetic
(`certify_interval.certify`, MPFR through gmpy2). No other pass is made: loading the weights, the self-test of
the interval library and the comparisons evaluate no network.

- Total: **506 x 2 = 1,012 passes** at most (a set whose process fails is not re-run).
- Fast model's ledger before: **496,143 of 500,000** spent, **3,857 left**.
- After: at most **497,155 of 500,000**, at least **2,845 left**. **The cap is not raised.**
- The program refuses to start if the selection would need more passes than are left.

This **supersedes** the allotment of `PLAN_SESION_6.md` (section 3, reserve 2): 600 passes for a run of the
script's third level on a sample of at most 200 of the sets certified in session 5 part B and session 6, at 3
passes per set. The change (all 506 sets of stages 4 to 6 instead of a sample of at most 200 of stages 4 and 5,
2 passes per set as the code makes them instead of 3) was decided **after the results were seen, by the author,
on 2026-11-28**. Nothing else of that plan changes.

The passes are recorded in a ledger entry, a JSON written by the notebook (`level2_stages_ledger.json`: the
passes counted by the program as it makes them, per data file and kind, with the prior 496,143 and the cap). It
is given beside the audit's ledgers and **added to the Fast model's count**.

## 4. Where it runs

On Kaggle, in a private notebook without a graphics card (the double-precision pass and the interval certificate
run on the CPU), with the weight file read from the private dataset where it already is; no weight file and no
output of the vendor's code is written to any output, dataset or deposit. Expected time, from the stored
interval certificates of the sessions (2.7 s per set at d = 13, 4.2 s at d = 17, 10.5 s at d = 21, plus the
double-precision pass and a process start every 25 sets): of the order of one hour.

## 5. Outcome rule

Compared per set with the stored values: the residual syndrome and the logical frame exactly, the number of
accepted proposals (and the decisions certified positive) exactly, "holds" of the interval certificate exactly,
every decision certified on the side of the double-precision decision with the double-precision logits inside
their intervals, and the smallest |logit| to 1e-9 relative.

**Any mismatch is reported in the paper as it is. Nothing is re-run to make it pass**, no tolerance is changed
after the run, and the run is made once.
