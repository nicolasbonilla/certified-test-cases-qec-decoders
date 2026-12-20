# 58. Separate study: every pair of mechanisms at d = 9 (log, 2026-11-28)

Plan: `PLAN_ESTUDIO_PAREJAS_D9.md`, SHA-256 `e0b713bf2db563de1df56429123fafd0671dee76faea522c712206ab28554788`,
written before any code of the study. Rules file unchanged (`e93c4866…245a`). Not a stage of the audit; own ledger;
the vendor's code is not run.

## Log

- 2026-11-28: plan written. Numbers: X 11,899 mechanisms, 70,787,151 pairs, 284 blocks of 250,000; Z 11,898
  mechanisms, 70,775,253 pairs, 284 blocks; 141,562,404 pairs in all. Re-evaluation: screen-failing at either p,
  decision inside 0.014380839148401492, 1 % hash sample (`b:i,j`, the audit's sample text).
- Reference throughput from measurement F (same screen, d = 9, one T4, with sampling and one matcher): about
  1,000 to 1,200 shots/s; a double-precision pass about 0.035 to 0.048 s on Kaggle's processor. At ~1,100 pairs/s
  the enumeration would need ~36 GPU-hours; the timing run decides.
- Code written (new modules only; the audit's modules are copied unchanged into the study's dataset folder
  `kaggle/pairs_d9_code/`): `src/pq_core.py` (pure: ranks, blocks, hash sample, state, ledger, verdict),
  `src/pq_run.py` (Kaggle driver: rule 2, tiny real self-check, port check, block loop with the screen,
  double precision in 2 separate processes, block records, failing pairs for the proofs), entry file
  `kaggle/notebook_pairs_d9_timing/ideaA_pairs_d9.py` (MODE timing; the full notebooks differ only in MODE/NOTEBOOK).
- Pure tests, run locally with `python -I -B`: `src/tests/test_pq_core.py` 14 passed;
  `src/tests/test_pq_run_mock.py` 5 passed (the driver with FAKE network/circuit/matcher modules: every pair once,
  counts against a brute-force recount, resume after a signal and after a block limit gives the same records, stop
  on a disagreement and refusal to resume, timing mode and its ledger, case (a)). The mock found and fixed one real
  defect: a block with no pair to re-evaluate would have crashed the comparison (numpy refuses reshape(0, -1)).
- Hand-off to the proofs: `pq_failing_pairs_f64.json` (keys of the audit's hit records). The proof notebook itself
  (a thin wrapper of `s6_rule4.run_r43/run_r44`, as session 7 does) is NOT written yet: it is needed only if a pair
  fails in double precision.
- Kaggle: private dataset `KAGGLE_ACCOUNT/ideaa-pairs-d9-code` created (`datasets create -p . --dir-mode zip`
  from inside the folder, no `-u`: private; status ready). Quota before the push: GPU 2.74 h used, 27.26 h left
  (refresh 2026-12-05 00:00 UTC). Timing notebook `KAGGLE_ACCOUNT/ideaa-pairs-d9-timing` version 1 pushed
  (private, T4, `--timeout 1200`), blocks X-0 and Z-0.

## Timing run (2026-11-28 10:02-10:13 UTC, 10.5 min, exit 0)

Output: `kaggle/resultados/2026-11-28_pairs_d9_timing/` (no weight file in it). Machine: 4 CPUs and TWO Tesla T4
(Kaggle's T4 shape now gives two cards); the study used one (`CUDA_VISIBLE_DEVICES=0`), as the plan says.
- Pins held (11,899 / 11,898 mechanisms, circuit hashes); rule 2: no correction; self-check passed (67 pairs per
  basis, symptoms by two routes, two-path check on 14 pairs per basis, screen independent of the batch: change 0);
  port check: largest logit difference 4.2e-05 (X) and 4.9e-05 (Z), no violation.
- X-0: 250,000 pairs in 242 s (1,031/s); Z-0: 250,000 in 256 s (975/s): **1,002 pairs/s**. In margin 110 and 172;
  sample 2,470 and 2,591; re-evaluated 2,579 and 2,763 (1.07 %); no failing pair by the screen or in double
  precision at either p; no outcome changed; largest difference 5.3e-05; no decision differing.
- Time split: 444 s of 499 s inside the screen's launch (the card is the limit); postprocess 44 s, matching 3 s.
  Double precision: 0.0645 s per pass per process with 2 processes (capacity ~31 passes/s, need ~11/s).
- Ledger of the timing run: screen 500,000 pairs + 256 port check + 396 self-check + 2 rule 2; double precision
  5,342 pairs + 256 + 2. Quota: 2.74 -> 2.92 h (0.18 h for 11 min: a T4 session counts once).

**Projection.** 141,562,404 pairs / 1,002 per s = 141,300 s = **39.2 h of screening**. A full notebook screens
for ~503 min (deadline 505 min, cap 525 min) = ~120 blocks of 250,000 (~30 M pairs). **568 blocks -> 5 notebooks**
(4 full + one of ~6.5 h), **about 41-43 GPU-hours** of sessions. This week (27.08 h left) holds 3 notebooks
(~26 h); notebooks 4 and 5 after the refresh of 2026-12-05 00:00 UTC. Within the plan's ~50 GPU-hours.
Using the second card would roughly halve this (the card is the limit), but the plan fixes one card: it would need
a dated change of the plan, decided by the author, before the run that uses it.

- Fix before the first full notebook (entry file only, not the dataset): the search of earlier states takes only
  the driver's own folder `pairs_out/` (with `blocks/`), not the small copy `pairs_small/`.

## Full notebooks

- run1: `KAGGLE_ACCOUNT/ideaa-pairs-d9-run1` version 1 pushed 2026-11-28 (private, T4, `--timeout 32400`; inputs:
  the weights, the code dataset, and the timing notebook's output for its ledger). Quota before: 2.92 h used.
  Status after the push: QUEUED. Expected: ~120 blocks (X-0000 .. X-0119).
- Next (after run1 ends): copy `kaggle/notebook_pairs_d9_run1/` to `notebook_pairs_d9_run2/`, set
  `NOTEBOOK = "ideaa-pairs-d9-run2"`, id/title `...-run2`, `kernel_sources` = [`KAGGLE_ACCOUNT/ideaa-pairs-d9-run1`]
  (the state is cumulative; the timing ledger is already inside run1's ledger), check `kaggle quota`, push with
  `--timeout 32400`. Read `pairs_small/PQ_SUMMARY.txt` of each run first: exit 15 or 5 stops the study.
  (SUPERSEDED for run 2 by amendment 1 below.)

## Amendment 1: both cards from run 2 on (author's decision, 2026-11-28)

- `PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md`, SHA-256
  `665535cf72fd52a8686b992a06e9f9be9205e76c289da08ee13e2fd9bdebba8e`, written before any of its code; pinned in
  `pq_core.AMENDMENT_SHA256` (the two-card path refuses to start if it differs). The plan's pin is unchanged. Run 1
  is left exactly as sent (dataset version 1, one card).
- Split: block k (either basis) to card k mod 2. After run 1's expected X-0000..X-0119: 448 blocks left, 224 per card.
- New code only: `src/pq_dual.py` (launcher: merges earlier states/ledgers, counts cards with torch, cross-check of
  X-0000 on both cards against each other and the stored record -> exit 16 on any difference before any new block,
  two workers `pq_run.py --part 0/1` with `CUDA_VISIBLE_DEVICES=0/1`, a failing worker stops the other, final merge
  into the one-card layout); in `pq_core`: `assigned`, `remaining`, `next_block/record_block(part)`, a validation
  that allows a card's share (records distinct, exact ranges, in the fixed order), `merge_states`,
  `merge_ledgers`, `crosscheck_differences`, uses `screen:crosscheck`/`f64:crosscheck`, mode `crosscheck`; in
  `pq_run`: bookkeeping only (`--part`, `--worker`, `--amendment`, the next block of the share, the cross-check
  uses). The evaluation code (screen, double precision, comparison, matcher) is unchanged. One card present: the
  launcher says so and runs the single-card path.
- Pure tests, local, `-I -B`: `test_pq_core.py` 14 passed; `test_pq_run_mock.py` 5 passed; new `test_pq_dual.py`
  7 passed (split at the real sizes covers the 448 remaining blocks once, 224/224, no overlap; merge of states and
  ledgers, a block with two different records refused, re-merging adds nothing; a two-card run equal block by block
  to a one-card run, chaining again finds nothing left and counts every block once; cut of both workers, then of one,
  then resume: same records, interrupted passes in the ledger; cross-check failure stops before any new block; a
  failing worker stops the other, the study is not resumed; one-card fallback). The tests found and fixed one real
  defect: two cuts of the same block were merged as one interrupted entry (passes under-counted).
- Chaining checked (in the tests, with run 1's layout): run 2's entry finds run 1's `pairs_out/` (with `blocks/`),
  the launcher merges it into `pairs_out/prior_merged/`, and writes its final merge into `pairs_out/` in the same
  layout, so run 3 chains from run 2 the same way (the workers' and cross-checks' folders are merged too; duplicates
  count once).
- Card count: the timing run's machine (shape `NvidiaTeslaT4`) showed 2 x Tesla T4; the launcher logs
  `torch.cuda.device_count()` at the start of every run and falls back if it is 1.

**Projection with two cards.** Run 1: ~120 blocks (~8.8 h of quota). Then ~117 blocks per card per run (cross-check
~7 min at each start): run 2 ~234 blocks (~8.8 h), run 3 the last ~214 (~8 h). **3 full runs in all, about 26
GPU-hours of quota** (a T4 session counted once with two cards, as in the timing run: 0.18 h for 11 min), against
~43 h with one card. This week's quota (27.08 h before run 1) holds run 1 + run 2 + run 3 with ~1.5 h to spare; if
it does not, run 3 waits for 2026-12-05. Caveat: the per-card rate with two cards is not measured yet (4 CPUs for
two drivers and two double-precision processes); run 2's first blocks give it.

### Run 2: exact commands (NOT pushed yet: run 1 is still queued, and the new dataset version must not be uploaded
### before run 1 has started, so that run 1 runs exactly the code it was sent with)

When run 1 has ended, read its summary first (exit 0 required; 15/5/11 stop the study):
```
$env:PYTHONIOENCODING="utf-8"; $k="<the kaggle command>"
& $k kernels status KAGGLE_ACCOUNT/ideaa-pairs-d9-run1
New-Item -ItemType Directory -Force "<working folder>\kaggle\resultados\2026-11-28_pairs_d9_run1"
cd "<working folder>\kaggle\resultados\2026-11-28_pairs_d9_run1"
& $k kernels output KAGGLE_ACCOUNT/ideaa-pairs-d9-run1 -p .
Get-Content .\pairs_small\PQ_SUMMARY.txt
```
Then the new code version and run 2:
```
cd "<working folder>\kaggle\pairs_d9_code"
& $k datasets version -p . -m "amendment 1: two cards (pq_dual.py); plan unchanged" --dir-mode zip
& $k datasets status KAGGLE_ACCOUNT/ideaa-pairs-d9-code        # wait for: ready
& $k quota
cd "<working folder>\kaggle\notebook_pairs_d9_run2"
& $k kernels push -p . --timeout 32400
```
(`notebook_pairs_d9_run2/`: MODE "dual", private, T4, inputs: the weights, the code dataset, run 1's output.)
Run 3: copy `notebook_pairs_d9_run2/` to `notebook_pairs_d9_run3/`, set NOTEBOOK and id/title to `...-run3` and
`kernel_sources` to [`KAGGLE_ACCOUNT/ideaa-pairs-d9-run2`]; nothing else changes.
(The commands above are SUPERSEDED by the section below.)

## Run 1 never ran; the two-card run is the first full run (author's decision, 2026-11-28)

- Run 1 (`ideaa-pairs-d9-run1`) stayed QUEUED for ~4 h: v1 pushed without `--accelerator`, v2 re-pushed by the
  coordinator with `--accelerator NvidiaTeslaT4` at 14:47, still queued. The author cancels its versions in the web
  UI. **No block of run 1 was evaluated; it is not used.**
- `PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_2.md` (a P100 fallback written by the coordinator) is moot and was NOT used;
  left as it is.
- `PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md`, SHA-256 `07787ca406446dd0c53b8fc9e45dc584c495ab5039c9a3bca491052ef153d380`,
  pinned in `pq_core.AMENDMENT3_SHA256` (the launcher refuses without it): run 1 never ran; the two-card run is chained
  to the timing run; **nothing of the timing run enters the enumeration** (plan section 5 unchanged: X-0000 and
  Z-0000 are evaluated again, so 568 blocks remain, 284 per card, not 566); the cross-check reference is the
  enumeration's own X-0000 when it exists, else the timing run's X-0000 (the launcher keeps a copy in
  `pairs_out/timing_reference/` so the next run finds it).
- Code (bookkeeping only): `pq_dual.find_reference` and the `--amendment3` pin. New pure test
  `test_chained_to_the_timing_run` (timing output only as input; the reference is the timing run's; X-0 evaluated
  by the enumeration; the timing passes counted once; the next run, chained to this output only, uses the
  enumeration's X-0000 and completes equal to a one-card run). Pure tests: 14 + 5 + 8 passed.
- `notebook_pairs_d9_run2/kernel-metadata.json`: `kernel_sources` = [`KAGGLE_ACCOUNT/ideaa-pairs-d9-timing`].
- Code dataset version 2 uploaded from inside the folder (`datasets version -p . --dir-mode zip`), status ready.
  Quota before the push: 2.92 h used, 27.08 h left.
- Push of run 2 (`kernels push -p . --accelerator NvidiaTeslaT4 --timeout 32400`) REFUSED by Kaggle: "Maximum batch
  GPU session count of 2 reached" (the two queued versions of run 1 hold both slots). A retry every 60 s for 10
  minutes was started; it needs the author's cancellation of run 1's versions to take effect.
- Retry: refused at 13:57 and 13:59 UTC; **pushed at 14:00 UTC** (`ideaa-pairs-d9-run2` version 1). Status QUEUED
  at 14:02 and **still QUEUED at 14:09:44** (10 minutes after the push). Run 1 can no longer be read
  ("kernels.get denied": apparently removed). Quota unchanged (2.92 h used): nothing is running.
- **The session of run 2 must print `torch.cuda.device_count() = 2`** in `driver_console.log` (launcher line);
  with 1 it says so and takes the single-card path.

**Projection (first full run with two cards).** 568 blocks, 284 per card, ~255 s per block per card, cross-check
~7 min per start: ~117 blocks per card per 8.4-h run -> run A ~234 blocks, run B ~234, run C the last ~100 (~3.8 h).
**3 runs, about 22 GPU-hours of quota** (8.8 + 8.8 + ~4), within this week's 27.08 h if the per-card rate holds
with two cards (not yet measured).
