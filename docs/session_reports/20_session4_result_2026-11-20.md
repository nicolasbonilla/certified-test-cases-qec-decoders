# Idea A (P6), session 4 on Kaggle: result (coordinator, 2026-11-20)

> **Correction, 2026-11-21 (see `21_decision_y_correccion_2026-11-21.md`, section 3).** Sentences below that say "PyMatching alone corrects every set of up to N faults", or that derive a loss of correction radius relative to PyMatching from it, are NOT established and must not be repeated: the searches contain 4-fault sets (d = 9) and 6-fault sets (d = 13) on which PyMatching alone fails. What is established: each case has fewer faults than half the distance, and on each case PyMatching alone is right.

Source of every number: `kaggle/resultados/2026-11-20_225137_sesion4/ideaA_results_small/` (`STATUS.txt`,
`SESSION4_SUMMARY.txt`, `work/session4/session4_summary.json`, `rule4/r43_starts.json`, `rule4/r43_results.json`,
`confirm_nvidia/confirm_summary.json`), downloaded with step 6 of `kaggle/PASOS_KAGGLE_S4.md`. Nothing was recomputed
on the laptop; only the JSON files were read (short read-only scripts, `python -I -B`).

**Status of this report:** the coordinator's reading, then an independent hostile reading of the raw files
(2026-11-20/21, one reader, read-only scripts in the session scratchpad `p6_s4/hostile/`): **the claim was not
refuted**; its caveats are in the section "Hostile reading" below and are binding for any write-up.

## What ran

- Notebook `KAGGLE_ACCOUNT/ideaa-session-4`, version 2, pushed 2026-11-20 18:59 with the author's yes
  (`reports/19_si_del_autor_repetir_s4_2026-11-20.md`). Version 1 (first run, exit 14) finished the search and was
  killed by memory during R4.3 after 311 certificates (`reports/16_session4_implementation_notes.md`, "Round 5").
  Private datasets and notebook, checked before the push. Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, gmpy2 2.2.1
  (MPFR 4.2.1). 227.8 minutes. Cost 0 EUR (Kaggle's free weekly quota).
- Rules SHA-256 `e93c4866...58245a` (accepted 2026-11-16); plan SHA-256 `0ef80892...786305` (`PLAN_SESION_4.md`,
  pinned in the code, equal). Declared earlier runs of session 4: 1.
- Code: `code_files_sha256.txt` of the run equals the local `kaggle/dataset_code/` on all 70 listed files (the three
  unlisted local files are `PLAN_SESION_2.md`, `PLAN_SESION_3.md` and `dataset-metadata.json`, not used by session 4).
- Exit 21: "RULE 5(a) HOLDS: A DEMONSTRATED CASE IN THE ACCURATE MODEL". Defects: none (search, screen, rule 4).

## The search (unchanged from the first run)

- Resumed from the first run's checkpoint (SHA-256 `8ea341fb...`); 0 new candidates. Rule-3 ledger of the Accurate
  model: 48 (session 3) + 499,952 (first run) + 0 = 500,000, the cap, reached exactly as every family ended on its own.
- 22,025 hits (X 11,061; Z 10,964): family S 0 (all 80,145 single mechanisms), T 0, D 331 (all 4 faults), A 21,148
  (5-6 faults), B 546 (4-6 faults). Stop rule 2 (zero syndrome): 0 corrections in my copy and in the port, both bases.
- 32-bit screen: 42,591 candidates re-evaluated in double precision; screen hits that are not hits in double precision:
  0; Delta_near largest 2.97e-5 (limit 1e-3), Delta_all largest 6.1e-5 (limit 1e-2). The screen decides no hit; every
  hit is a double-precision hit of my copy.

## Rule 4 on the hits

- **R4.2 (NVIDIA's module as shipped, commit 12bbeb13, hits only):** the first 2,000 hits per basis in evaluation order
  were sent (truncation counted). Confirmed as shipped: 3,998 of 4,000. Not confirmed: X:96870 (A, 6 faults) and
  X:98108 (A, 5 faults), "not demonstrated". Hits beyond the first 2,000 per basis: "not decided" for R4.2.
- **R4.3 (rigorous certificate, MPFR through gmpy2 2.2.1, fallback not used):** certified 1,929, failed 0, not reached
  20,096. Reached: all 331 D hits, both 4-fault B hits, 1,463 five-fault A hits and 133 five-fault B hits (order: fewest
  faults first). The 1e-13 version (information) agrees on all 1,929.
  - The first start adopted the first run's 311 certificates (checkpoint SHA-256 `e510e16f...`): 311 + 144 = 455
    decided after it. 12 starts inside the 180 min (171 used); the memory guard stopped 11 of them at its 14.00 GB limit
    (peaks 14.00-14.02 GB; machine 31.35 GB), each after 138-149 certificates; the last start ended on the time limit
    (peak 7.20 GB). Sum: 311 + 1,618 = 1,929. Information: the process grows by about 0.1 GB per certificate; the cause
    is not established; no verdict depends on it (a cut certificate is made again from its start).
- **R4.4 (exact class weights, PyMatching 2.4.0's discretisation bound, up to 24 events):** 44,050 (hit, p): holds
  19,824, does not hold 12 (all family B, basis X, 5 faults, p = 0.003), not decided 24,214 (not reached; 0 for more
  than 24 events).

## Rule 5(a): YES

- **584 demonstrated cases, every one at both p = 0.003 and 0.006**, with R4.2, R4.3 and R4.4 holding and no step
  failing or undecided at either p:
  - **family D: 331 cases with 4 faults** (X 150, Z 181). They are placements, in space and time inside the d = 13
    patch, of 11 four-fault cases first demonstrated in the **Fast** model at d = 9 (session-3 cases X:123, X:419,
    X:899, X:1622, X:6504, Z:122, Z:123, Z:434, Z:4451, Z:4778, Z:5916; 1 to 109 placements each). Every D hit is
    demonstrated. Their corner images (family T, the transfer of session 3) are not hits; other placements are.
  - **family A: 253 cases with 5 faults** (X 150, Z 103): subsets of minimum-weight logical operators.
- Smallest number of faults of a demonstrated case: **4**. Session 3 recorded that at d = 13 PyMatching alone corrects
  every set of up to 6 faults (`reports/14_session3_result_2026-11-19.md`). So in the Accurate model at d = 13, at
  these two p, the pipeline does not correct every set of 4 faults (an upper bound of 3 on its guaranteed correction
  radius, from explicit sets; not a measured radius or distance), as for the Fast model at d = 13 in session 3.
- R4.3 margins of the demonstrated cases: smallest |centre|/radius 341 (A) and 616 (D); largest radius 1.4e-5. The
  smallest double-precision margin of a demonstrated case is 0.0017 (below the screen margin 0.014): its sign rests on
  R4.3 and on NVIDIA's module, not on the screen.
- Certified but not decided (R4.2 not reached): 2 four-fault B hits (X:214097, X:216506) and 1,209 five-fault A hits.
  They could be decided in a later run without new candidates; rule 5(a) does not need them.

## What this does not say (read before any write-up)

- Nothing about logical error rates at realistic p. These are specific rare fault configurations; never write that
  the pipeline is worse than PyMatching at realistic error rates.
- Rules 5(b) and 5(c) were not re-evaluated in session 4 (plan section 4).
- 20,096 hits were not reached by R4.3 and 24,214 (hit, p) by R4.4: "not decided", counted, not failures.
- "Demonstrated" is the plan's definition (section 3): it rests on my double-precision copy of the network, on NVIDIA's
  unmodified code at the pinned commit, on the interval certificate and on the exact matching weights.
- The Accurate model's corner images of session 3 (48) were not hits; the session-3 sentence "the Accurate model
  held" is superseded by this session for d = 13 and must not be repeated.

## Hostile reading (2026-11-21): not refuted; caveats

What it checked, with 0 mismatches over the 584 cases:
- **R4.2:** each case's row of the file for NVIDIA's module (first 2,000 hits per basis in record order, k = 2,000
  distinct rows, 1 copy each) carries the case's record and members. All eight flags of `confirm_summary.json` are
  True at both p (as shipped, without compile, the unmodified program with compile 1/0, my double precision, NVIDIA's
  double precision, confirmed as shipped, copies agree). `hard`, `errors` and `incomplete` are empty.
- **R4.3:** each case has its own certificate in `r43_results.json` with the same members (holds, 0 uncertain,
  0 contradicting, all 6,409 decisions certified, gmpy2). The interval centres match the case's double-precision
  margins within 0.003 radii.
- **R4.4:** each holds at both p; the gap is at least 0.407 and gap/delta at least 1.03e5; at most 8 events.
- **The verdict logic** (`s3_common.verdict`): a missing step gives "not decided", never "demonstrated".
- **Family D:** the fault-injection check covered every D hit (150 X, 181 Z) in both runs, and the two-path check
  covered the first 2,000 hits per basis (all 584). a + b is even and dt is in 0..11 for all 331.

Caveats, binding for any write-up:
1. **What was adopted from the first run.** All 1,168 R4.4 results of the 584 cases, and 311 of their R4.3
   certificates, come from the first run's checkpoints. They were adopted, not recomputed.
   - The checkpoints are written atomically (a temporary file, then a rename).
   - The fingerprints recomputed from the local code equal the stored ones (R4.3 `2ddac456...`, R4.4
     `e9dc9ef2...`).
   - The R4.4 inputs (events, observable, pre-decoder output) equal the second run's re-evaluation.
   - Do not write that R4.3 was recomputed in full in the final run.
2. **12 of the 584 cases have a decision inside the margin of rule 1(b)** (|logit| <= 0.014). Their 16-bit "as
   shipped" outcome is one observation on one Tesla T4. Two other hits (X:96870, X:98108) are not reproduced by
   NVIDIA's compiled 16-bit runs (7 decisions differ, inside the margin) and are "not demonstrated".
3. **The 584 are not independent failure modes.** 331 are space-time translates of 11 motifs (Z:434 109, X:6504 97,
   Z:123 44, X:123 30, the rest fewer). The other 253 are subsets of near-minimum-weight logical paths.
4. **No 6-fault and no family-B case is demonstrated.** 18,025 hits were never sent to NVIDIA's module, and 20,096
   were not reached by R4.3: "not decided". Only one GPU type (T4) was used.
5. **The memory guard and restarts** (`reports/16`, Round 5) were written and accepted with the author's yes
   (`reports/19`) before the second run.
   - They are not in section 7 of the plan, whose SHA-256 is pinned and unchanged.
   - They change no rule, threshold, budget, order, seed or definition that the plan fixes: R4.3 kept its 180-minute
     limit and its order, and no certificate was skipped, duplicated or attached to the wrong hit (`order_index`
     0-1928 is contiguous; 3,246 passes = 2 x 1,618 + 10 partial).
   - A strict reader may still want a dated plan entry. It cannot be added now, because the plan asks for changes
     "before the run it affects".
6. **Small points.**
   - R4.4's 18 minutes is the program's own limit inside the plan's 20-minute step, which keeps 2 minutes for
     writing (`R44_RESERVE_MIN=2` in `vm/run_session4.sh`). It only leaves more items "not decided".
   - One RuntimeWarning (inf - inf, `exact_matching.py:520`) is in a number kept as information only.
   - The second run's `r44_results.json` and the `.npz` file for NVIDIA are in the large outputs on Kaggle, not
     local. The 584 cases' R4.4 results are in the adopted checkpoint.

Safe to write (the reader's wording):
- "In NVIDIA's Accurate pre-decoder (weights SHA-256 a78bc059...e925b) followed by PyMatching 2.4.0, at d = 13,
  T = 13, we found 584 distinct fault sets (331 of 4 faults, 253 of 5) for which, at both p = 0.003 and p = 0.006,
  the pipeline's prediction is wrong while PyMatching alone is right."
- "For each, the sign of all 6,409 network decisions was certified by interval arithmetic with MPFR (smallest
  margin-to-radius ratio 341), and the matching outcome was checked with exact class weights beyond PyMatching's
  discretisation bound."
- "Each was reproduced in NVIDIA's module at commit 12bbeb13 in 16-bit arithmetic, with and without torch.compile,
  and in its unmodified program, on one Tesla T4."
- "The 4-fault sets are space-time translates of 11 motifs."

Not safe to write:
- Anything about logical error rates at realistic p ("raises the logical error rate").
- "584 independent failure modes".
- "The effective distance is reduced to N", or a general correction radius.
- "Fails on any hardware / in every deployment".
- "All 22,025 hits are failures of the pipeline".
- "Every 16-bit result is robust".
- "R4.3 was recomputed in full in the final run".

## Next

1. The sentence for session 4 in `reports/18_borrador_aviso_NVIDIA_2026-11-20.md` (written within the safe wording
   above).
2. The author's decisions (by 2026-11-29): notice to NVIDIA, expert reader, journal.
3. Before any write-up: rule 7 scoop check and the full-text reading listed in `reports/17_rule7_and_related_work_2026-11-20.md`.
