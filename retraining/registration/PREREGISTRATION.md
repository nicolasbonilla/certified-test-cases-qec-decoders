# Fine-tuning a released neural pre-decoder on certified failure sets: preregistration

**Date:** 2026-12-05. **Status at registration:** no model of the study has been trained; no fine-tuned model has been
evaluated. Every training step run so far started from the released weights and was discarded; no trained model was
evaluated with the study's evaluation programs (E1-E6). Only NVIDIA's built-in validation loss and, in some short
runs, NVIDIA's built-in end-of-run LER check were computed and logged (Section 9).

**Registered files.** Three files are uploaded: this document, `MANIFEST.sha256` (SHA-256 71e5e39eea67de72cd8df60b49c1c6f8b55be8f2d47f9924d6ca4c0f6e001508) and
`EXPECTED_HASHES.json` (`osf_registration/2026-12-05_preregistration/EXPECTED_HASHES.json`). Code, data and run outputs
are identified by SHA-256 in `MANIFEST.sha256`; they will be released with the results. Paths in this document are
relative to the project folder; `evidence/<name>/<file>` stands for
`osf_registration/2026-12-05_preregistration/evidence/<name>/<file>`.

## Summary

NVIDIA's released Fast neural pre-decoder, followed by PyMatching, fails on small sets of three or four circuit faults
on which PyMatching alone succeeds; we certified 490 such sets at code distance 9 with two independent proofs. This
study asks whether a small fine-tuning of the released model with NVIDIA's own training code, with these certified
sets mixed into the training batches, (H1, primary) removes failures in new families of failing sets that share at
most one fault with any training case, found by an independent search before training, and (H2) lowers the logical
error rate at low physical error rates without raising it by more than 5 % at higher ones, beyond what a change of
training noise alone does. Five fine-tuned arms (A1-A5) are trained with six seeds each from the same data stream per
seed, plus a four-run pilot that fixes the fraction f of certified rows by a written rule, six runs of two
anti-forgetting variants and a third variant (WiSE-FT) that needs no training, all three reported in a separate table. Tests, their order, α, the statistics, guards against
"fixing by correcting less", and the sentences allowed for each outcome are fixed here. All study runs execute on one
venue (Google Cloud, two ranks sharing one NVIDIA L4), chosen before registration from the outcome of a shared-GPU
smoke test (Section 8.1); a pre-declared
check retrains a subset on Kaggle T4 × 2.

---

## 1. Background and question

### 1.1 Objects and notation

- **Pipeline.** A pre-decoder network reads the detection events of a surface-code memory experiment and proposes
  corrections; the remaining (residual) detection events are decoded by PyMatching. "PyMatching alone" decodes the raw
  detection events.
- **Symbols.** d = code distance; T = number of syndrome rounds (T = 9 at d = 9 unless stated); p = physical error rate
  of the circuit-level noise model; X / Z = memory basis (basis index 0 / 1 where a seed formula uses it); a *fault* =
  one mechanism of the detector error model (DEM); a *set* = a set of 3 or 4 faults; LER = logical error rate (logical
  errors per shot); SDR = syndrome density reduction of the pre-decoder: (raw detection events) / (residual detection
  events), each summed over the shots of the lists (Section 5.5); N = 2×10^7, the training budget per run, and
  N_run = 19,996,672, the samples actually drawn (Section 4.4); f = fraction of training examples that are certified
  rows (Section 4.3); E = f·N_run/(2·n_basis), the mean number of times each certified example is shown per run
  (n_basis = number of certified training examples of that basis); α = one-sided significance level of a test (the
  variants' own weights are written α_PCT and w, Section 4.6).
- **Failing set.** A set whose syndrome makes the pipeline decode wrongly while PyMatching alone decodes correctly, at a
  given p.
- **Certified failing set.** A failing set for which both proofs of the audit hold at that p: (R4.3) interval
  enclosure — every decision interval of the network, computed in interval arithmetic (MPFR via gmpy2 2.2.1), lies on
  the side of 0 of the double-precision decision; (R4.4) exact class weights — with a matching oracle limited to 24
  events, the correct class of the raw syndrome is strictly lighter (PyMatching alone is right whatever its
  tie-breaking) and the wrong class of the residual is strictly lighter (the pipeline is wrong).

### 1.2 What is known before the study

The released model (A0 below) fails on 490 certified sets at d = 9 (283 X, 207 Z) and on certified sets at
d = 11-21 (Section 3.4). These sets are concentrated on one motif (Section 3.2), which reflects where the audit's
search looked. A search made for this study on A0 (Section 3.5) finds failing local sets at a rate of about one in
4,000 (X) to 5,000 (Z). Trained decoders at the frontier (for example AlphaQubit 2, arXiv:2512.07737) train over a spread of noise
levels and report logical error rates, latency and throughput; they do not report worst-case behaviour or a smallest
failing weight. This study measures whether certified worst-case failures can be used as training data, and with what
side effects.

### 1.3 Questions

1. Does fine-tuning with certified failing sets (A3) fix more failing sets of **new families** than the same
   fine-tuning without them (A2)? (H1, primary.)
2. Does A3 lower the LER at p = 0.001 and 0.0015 relative to A0 (H2a) and relative to A2 (H2c), without raising it at
   p = 0.003 and 0.006 by more than 5 % relative to A0 (H2b)?
3. Descriptively: fixes of held-out variants of the trained motifs (H1b), new failures (E3-E5), forgetting, and
   alignment items (Section 6.7).

---

## 2. Model, code and data

### 2.1 Released model

- **A0:** NVIDIA Fast pre-decoder, model 1, receptive field R = 9, released file
  `ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors`, SHA-256
  22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05
  (912,772 parameters, fp16; `kaggle/resultados/2026-11-30_195632_train_feasibility/feas_results/summary.json`). The
  weights are exactly representable in fp16, so A0's fp16-rounded and fp32 evaluations coincide
  (`data_prep/phase_c_checks.json`). NVIDIA's weights and code are not redistributed.

### 2.2 Training code

NVIDIA Ising-Decoding at commit `2747f529d7056e20ec3d70870a107801fdc7fa3c`; every file is checked against its git blob
SHA-1 before use. Not changed: NVIDIA's model, loss (binary cross-entropy, BCE), optimiser (Lion), EMA of the weights,
HE canonicalisation of targets, and the data generator's logic. Changed, as recorded patches (text patches in
`data_prep/nvidia_patches.py` and `data_prep/nvidia_patches_p6.py`; runtime in `gcp_kit/jobs/lib/p6_resume.py`; the
unified diff of all patches applied to NVIDIA's files has SHA-256 efa4cb54b77319f69de64b4cd3706c4fab53146553e8d642233c1ab6ca592c83):

- **F1** learning rate 3e-5 (through NVIDIA's validator).
- **F2** fp16 automatic mixed precision (AMP) switch.
- **P1** training seed: `base_seed = int(os.environ["PREDECODER_BASE_SEED"])` (the run fails if absent); Python, NumPy
  and torch seeded with `base_seed + 7919·rank`.
- **P2h** per-step sampler seed: first 8 bytes (little-endian) of sha256("<base>/<rank>/<offset>/<step>") mod 2^62,
  so seed s + 1 is not seed s shifted by one step; cuStabilizer is
  reseeded on every call, so every batch is a function of (seed, rank, step).
- **P3** per-GPU batch 2,048 from step 0 (no initial 512 epoch).
- **P4h** arm noise: A1/A4 NVIDIA's upscaled training noise (6e-3, upscaling on); A2/A3/A5 the noise mix of
  `data_prep/noise_mix.py` (Section 4.2). At start-up the p = 0.006 member is checked equal to A1's noise (H and p,
  both bases); otherwise the run stops.
- **P4v** validation stream: the configuration noise model (p = 0.003, not upscaled), NVIDIA's 65,536 samples,
  identical for every arm of a seed.
- **P5h** fixed certified rows: `data_prep/certified_mix_v2.py` (Section 4.3).
- **P6R** exact resume and determinism switches (Section 8.4).
- **P7** world size 2 as two ranks sharing one GPU, active only with `P6_SHARED_GPU=1` (Section 8.1).
- **P8 / P9** the loss terms of the variants A3-L2SP and A3-PCT (Section 4.6).

Patch tests without a GPU: `data_prep/test_nvidia_patches_p6.py` (each patch applies exactly once to the pinned files,
the patched files compile, P7/P8/P9 change only the intended lines).

### 2.3 Evaluation code

Our implementation of the pipeline (double-precision network, PyMatching 2.4.0) and the two proofs, as used in the
audit (audit modules listed by hash in `MANIFEST.sha256`), called by the frozen evaluation programs of Section 6
(`eval_programs/`). NVIDIA's code is used for training only.

### 2.4 Evaluated weights

For every arm, the evaluated model is **the EMA weights at the end of the run, rounded to fp16** (primary); the fp32
EMA weights are a secondary column. They are exported by `data_prep/eval_fp16.py` (`export_fp16_safetensors`) as
`ema_fp16.safetensors`; the evaluation programs round to fp16 again (identity) and record both hashes.

---

## 3. Certified failure sets, splits, new families, matched controls

### 3.1 Conversion of the 490 d = 9 sets to training examples

- Pool: the 490 certified d = 9 sets (T = 9 = NVIDIA's training window). Each member fault is mapped to a circuit
  fault and then to NVIDIA's fault enumeration; NVIDIA's generator (unchanged except its sampling call) builds the
  input and the canonical target.
- **Choice of circuit fault when Stim merges several into one mechanism:** every candidate is converted; if all give
  the same target the choice does not matter; otherwise the fault with the largest NVIDIA column probability is used
  (ties: Stim's representative). Of 3,900 members (the 490 certified sets and the 489 sets of a first control set,
  `data_prep/a5v2_controls_d9.json`, not used for training), 470 are not invariant;
  the rule changed the fault of 194 members and the target of 186 examples (`data_prep/nvidia_targets_d9_v2.json`).
- **Checks every example must pass (else dropped and listed; none was dropped,
  `data_prep/conversion_failures_d9_v2.json` is empty):**
  1. Input: NVIDIA's generator input equals, bit for bit on all four channels, NVIDIA's transform of the stored
     syndrome and the input built inside NVIDIA's evaluation module: 490/490.
  2. Target, two routes: the target used as pre-decoder output leaves zero residual detection events and gives the
     stored logical flip through NVIDIA's evaluation module and through our residual code: 490/490 by both.
  3. A0 really fails as trained: A0 in our f64 implementation and through NVIDIA's loader in fp32 gives the stored
     decisions and residual (490/490); the pipeline fails at every certified p (p = 0.003: 488/488; p = 0.006:
     482/482); Hamming distance between A0's output and the target: median 7 bits (range 5-18). On a T4 with AMP fp16
     as in training, decisions, logical prediction and residual equal the fp32 ones for 979/979 examples (certified
     sets and controls; `kaggle/resultados/2026-11-30_seed_check/seed_check/summary.json`).
  Sources: `data_prep/nvidia_targets_d9_v2.json`, `data_prep/phase_c_checks.json`; targets in
  `data_prep/nvidia_targets_certified_d9_v2.npz`.

### 3.2 What the pool is

Statement used in all outward texts: "Of the 490 three- and four-fault sets at d = 9 on which we certified that the
Fast pipeline fails while PyMatching alone succeeds, 431 (88 %) contain a single data-qubit error between the first two
syndrome rounds on one diagonal of the data grid — a Z error on the main diagonal for X-basis memory (251 of 283), an
X error on the adjacent diagonal for Z-basis memory (180 of 207), most often on qubit (4,4) (132 sets) or (2,3) (103
sets) — which reflects where our search looked: moved to later rounds, 84 % of the movable sets still fail (1,301 of
1,546 at p = 0.003), and moved across the patch 59 % do (2,298 of 3,886), with no preference for moves along the
diagonal." Moved in time and space, 7,008 of 11,167 (62.8 %) still fail at p = 0.003. Sources:
`kaggle/resultados/2026-12-01_shift_test/shift/shift_test.json` (program `data_prep/kaggle_shift_test.py`).

- The audit's search was seeded from subsets of one near-minimum-weight logical path per basis and from local
  mutations of them; this, not the model, explains the concentration.
- Consequence, stated: no split of this pool, found by our search, can test generalisation to unseen failure
  mechanisms. The primary test therefore uses new families (Section 3.5).

**Sharing.** Two sets of the same basis share a fault when a member of one maps onto a member of the other by one
space-time translation (and, conservatively, one same-basis symmetry of the square: identity or 180° rotation).
Components of the graph "share ≥ k faults" (`data_prep/overlap_groups_d9.py`, output `data_prep/families_d9_v2.json`):
k = 1: 2 components (all 283 X sets, all 207 Z sets); k = 2: 24 components (largest 269 and 192); k = 3: 137
components (largest 158 and 96; 80 singletons).

### 3.3 Training split

- Unit: a component of "share ≥ 3" (translation + symmetry). Method (`data_prep/split_d9_v2.json`): per basis,
  components sorted by first case id, shuffled with `random.Random(20261130)`, then stably sorted largest first; each
  component goes to the part with the largest case deficit to 60/20/20.
- Result: X 170 / 57 / 56, Z 124 / 42 / 41 (train / validation / test); 294 training cases.
- By construction no held-out case shares ≥ 3 faults with a training case. Strata by the largest number of faults
  shared with any training case (1 / 2): test 28 / 69, validation 18 / 81 (`data_prep/overlap_report_d9.json`).
- **No held-out d = 9 case is free of faults shared with training:** every one shares ≥ 1 fault up to translation; of
  the 28 test cases sharing exactly one, 25 share an identical mechanism (`data_prep/split_d9_v2.json`). Held-out d = 9
  cases are therefore reported only as "held-out variants of the trained motifs" (H1b, descriptive).

### 3.4 Certified sets at other distances

Classes assigned by the frozen script `data_prep/overlap_groups_d9.py` (output `data_prep/overlap_report_d9.json`):
(a) "seen pattern, new distance" = the syndrome image of a training-split pattern, or sharing ≥ 3 faults with a
training case; (b) image of a held-out d = 9 case; (c) no d = 9 image.
- d = 13: 184 distinct sets (185 records; one set appears in both d = 13 files): 146 "seen pattern, new distance", 24
  images of held-out d = 9 cases, 14 with no d = 9 image. Of these 14, X:21410 shares 2 faults with a training case and
  is excluded; the other 13 share at most one fault with every training case (11 of them share two with a held-out
  d = 9 case). They are reported descriptively, not as another weak point.
- d = 11 (11 sets), d = 17 (256), d = 21 (66): all contain 3-4 faults of a training case. The d = 17 and d = 21 sets
  are subsets of 6-8-fault paths, a different class. All are reported per distance, never pooled.

### 3.5 New families (the primary test set)

**Search** (`data_prep/kaggle_fresh_search.py`, frozen): weight 3 or 4 (probability 1/2 each); the first mechanism
uniform over all mechanisms of the undecomposed DEM (p = 0.006) of each basis; the others uniform among mechanisms
whose first detector is within 4 coordinate units in x and y and 1 round of the first's; NumPy seed
20261130 + 10^6·basis + batch (basis index X = 0, Z = 1). Screened on one T4 with NVIDIA's model and evaluation module in AMP fp16, confirmed in
f64 by our implementation (`data_prep/kaggle_confirm_hits.py`), certified with both proofs before use.

**Result on A0** (`data_prep/fresh_search_confirmed_A0_d9.json`; hits in
`kaggle/resultados/2026-12-01_fresh_search/fresh/search_hits.json`): 3.0 h of one T4 screened 84,148,224 sets (7,786 per
second). Confirmed failing in f64: X 10,388 of 10,398 screen hits (2.47×10^-4 per set), Z 8,708 of 8,713
(2.07×10^-4); of them 682 (X) and 508 (Z) have weight 3. 9,312 X and 7,831 Z share at most one fault with every
training case; they form 8,716 X and 7,402 Z components of "share ≥ 3" (largest 7). "Share ≥ 1" and "share ≥ 2" do not
give usable groups: they percolate into one giant component through common fault shapes (share ≥ 2: largest component
9,283 of 9,312 X sets).

**Definitions.** A *new-family set* is a confirmed failing set that shares ≤ 1 fault (translation + symmetry) with
every training case and is not a certified case. *Groups* are the components of "share ≥ 3" (translation only) among
them.

**Overlap with training, measured on the H1 sample:** 30 of 600 sets (X 18, Z 12) share one identical mechanism with a
training case, none shares two, and 2 (Z) contain one of the six most frequent diagonal mechanisms of Section 3.2. By
contrast, of the 28 held-out d = 9 test cases sharing one fault, 25 share an identical mechanism. This, not the "≤ 1
fault up to translation" rule (which nearly every set meets), is why the H1 sets are called new families and the
held-out d = 9 cases are not. H1 is also reported without these 30 sets (descriptive).

**Sampling and replacement procedure** (fixed on 2026-12-01, before any certificate of these sets was computed; the
frozen order is reproducible from the hit file and the two seeds):
1. Pool per basis = every set of the search's hit file that is confirmed in f64, shares ≤ 1 fault (translation +
   same-basis symmetry) with every training case of the split of Section 3.3, and is not a certified set.
2. Groups = components of "share ≥ 3" (translation) among the pool.
3. The set of a group = its set with the lexicographically smallest sorted member tuple.
4. Frozen order = groups sorted by that tuple, then shuffled with `random.Random(20261130)` (X) and
   `random.Random(20261131)` (Z).
5. Certification as in the audit (interval enclosure, MPFR via gmpy2 2.2.1; exact class weights, up to 24 events) at
   p = 0.003 and 0.006; a set is certified if both proofs hold at one p or more.
6. Groups are taken in the frozen order until 300 are certified per basis; a group whose set is not certified is
   listed with its reason and replaced by the next group; the first 300 groups of each order are also reported as
   drawn (certified counts at each p).

**Rule.** The H1 test set is this frozen random sample of **300 groups per basis, one set per group**, each certified
with both proofs (failing at p = 0.003 or 0.006). H1 is testable only if at least **G_min = 10** groups are non-tied
(Δ_g ≠ 0, Section 5.1); otherwise H1 is declared "not testable", not "failed".

**Outcome of the procedure** (`data_prep/h1_certified_sample.json`, program `data_prep/kaggle_certify_h1.py`): a positive
control of 8 audit sets reproduced their stored certificates; all 600 drawn sets are certified at one p or more, so no
replacement was needed: X 288 at p = 0.003, 294 at p = 0.006 (282 at both); Z 295 and 295 (290 at both); the interval
certificate holds for all 600 (median 5.2 s per set).

### 3.6 Matched controls (arm A5)

- **Rule** (`data_prep/kaggle_a5v3.py`): per case and member, a replacement mechanism with the same round, NVIDIA time
  slot and fault kind and the same diagonal flag (diagonal = exactly the detectors of a single data-qubit error between
  rounds 0 and 1 on the main diagonal for X memory, on the adjacent diagonal for Z memory). Diagonal members are
  replaced by another diagonal mechanism (excluding the case's own); others by a non-diagonal one within 4 coordinate
  units. The syndrome-weight difference (detection events, control − case) is fixed per case cyclically to −1, 0, +1;
  a draw is kept only with
  that exact difference, the set non-empty and not certified, the pipeline and PyMatching alone both right at p = 0.003
  and 0.006 (f64), and A0's decision margin ≥ 0.05. Up to 60 rounds of 400 draws; seeds
  `random.Random("A5v3/20261130/<label>/<round>/<draw>")`; unmatched cases are listed, never relaxed.
- **Result** (`data_prep/a5v3_controls_d9.json`): 397 of 490 cases matched; syndrome-weight differences −1 / 0 / +1 =
  116 / 142 / 139; **207 of the 294 training cases have a control** (X 110, Z 97); 87 do not (no non-failing set with the same
  diagonal members was found, consistent with Section 3.2).
- A5 trains on these 207 controls at the same f, so its per-example exposure is 294/207 = 1.42 times A3's overall
  (X 170/110 = 1.55, Z 124/97 = 1.28; reported).
  A3 vs A5 is stated only as "failing motif sets vs matched non-failing sets".
- **Conversion of the controls** (2026-12-04, Kaggle CPU; `kaggle/notebook_a5v3_convert/a5v3_convert.py`, using
  `data_prep/kaggle_phase_a2.py`'s helpers, then `data_prep/kaggle_phase_b2.py` and `data_prep/kaggle_phase_c.py`
  unchanged, inputs checked against their SHA-256). All 397/397: stored detectors, NVIDIA key, fault kind and
  description of every member (1,581) equal; members' XOR equals the stored syndrome and logical flip; NVIDIA's input
  equal on all four channels to NVIDIA's transform of the stored syndrome; the target leaves zero residual and the
  right logical prediction by both routes; no member on a p = 0 column; A0 right at p = 0.003 and 0.006 on every
  control by both routes. Choice-of-fault rule: 231 of 1,581 members not invariant, 109 changed by the rule, 105
  targets changed. Output `data_prep/a5v3_conversion_2026-12-04/a5v3_convert/nvidia_targets_a5v3_controls_d9.npz`
  (SHA-256
  01289f57005b80690e4556e30e166496eee0153b3a09d20d65854dcb69b0ac65; checks in
  `data_prep/a5v3_conversion_2026-12-04/a5v3_convert/summary.json`).

### 3.7 Baselines without training

- **A0+W (fallback rule):** A0, but PyMatching alone whenever the residual has ≤ 1 detection event. It fixes 321 of
  the 490 certified cases (65.5 %; X 195, Z 126; `data_prep/overlap_report_d9.json`).
- **Oracle shared-fault baseline:** for a held-out case sharing ≥ 2 faults with a training case, the true targets of
  the shared faults are applied as pre-decoder output, then PyMatching. It fixes 69/69 test and 81/81 validation cases
  of stratum 2 (`data_prep/phase_c_checks.json`). It is a conservative bar, not a real memoriser (it sees the true
  faults); only stratum 1 can show more than copying.

---

## 4. Arms and training

### 4.1 Arms

- **A0:** released model; **A0+W:** A0 with the fallback rule (no training).
- **A1:** fine-tuning at NVIDIA's upscaled training noise (6e-3).
- **A2:** fine-tuning with the noise mix (Section 4.2).
- **A3:** A2 + the 294 training cases as fixed rows.
- **A4:** A1 + the same cases.
- **A5:** A2 + the 207 matched non-failing controls (same f).
- No arm with sampled (uncertified) failing shots: such shots cannot be matched to 3-4-fault sparse sets at a
  reasonable cost (failing shots at p ≤ 0.0015 carry many faults over all rounds and come from E2's own distribution).
  Consequently we do not claim that certification adds value over failures found by any other means (Section 7).

### 4.2 Noise

- A1/A4: NVIDIA's training noise: the configuration model (p = 0.003) upscaled to maximum group 6e-3, as in NVIDIA's
  training.
- A2/A3/A5: p ∈ {0.001, 0.0015, 0.002, 0.003, 0.006}, the configuration model scaled by p / max_group with NVIDIA's own
  arithmetic; the p of global micro-step s is P[int(sha256("pmix/<seed>/<s // 2>"), 16) mod 5], i.e. one p per
  optimiser update, constant over each X/Z pair and identical in all mixed arms of a seed. Checked: the p = 0.006
  member equals A1's per-column probabilities bit for bit (X and Z); A1 differs from the not-upscaled vector (maximum
  column p 0.004 vs 0.002) (`data_prep/nvidia_targets_d9_v2.json`).

### 4.3 Fixed rows and the fraction f

- f = fraction of **examples of the whole run** that are fixed rows. With c(s) = number of samples (all ranks) before
  global step s and B_s·W samples in step s, step s gets k(s) = ⌊f·(c(s) + B_s·W)⌋ − ⌊f·c(s)⌋ fixed rows, split
  between the two ranks without duplicates, so the run holds exactly ⌊f·N_run⌋ fixed rows. The rows chosen per step
  are a function of seed and step only.
- Exposure E = f·N_run/(2·n_basis) and the per-example use counts are reported per run.
- Pools (SHA-256 over the arrays case_id, basis, trainX, trainY, listed under `pool_arrays_sha256` in
  `EXPECTED_HASHES.json`; a different pool stops the run): A3, A4, A3-L2SP, A3-PCT = the 294 training cases
  (X 170, Z 124); A5 = the 207 matched controls of training cases (X 110, Z 97).
- **Rule for f (pilot, Section 4.5):** "f = the largest of {1 %, 5 %} for which A3's NVIDIA random-noise validation BCE
  at p = 0.003 (identical validation stream) is within 2 % of A1's and A3's training-split fix rate (fp16 EMA, E1
  definition) is ≥ 90 %; if neither passes, f = 1 %." Reading, fixed literally: BCE = the final validation BCE of the
  run (P4v stream, identical across arms); "within 2 %" = |BCE(A3) − BCE(A1)| ≤ 0.02 × BCE(A1), two-sided; fix rate =
  fixed / n on the d = 9 training collection (n = 294; a proof that does not conclude counts as not fixed), ≥ 0.90;
  **f = 5 % if A3 at 5 % passes, else 1 %.** No other reading is computed and no human choice is involved. A4 and A5 use
  the same f.

### 4.4 Settings fixed for every run

- **Budget N = 2×10^7 samples, as one epoch:** `PREDECODER_TRAIN_SAMPLES=20000000`, per-GPU batch 2,048, world size 2,
  2 accumulation steps → 4,882 micro-batches per rank (NVIDIA's floor) = 2,441 update attempts = N_run = 19,996,672
  samples.
  About 11 attempts are skipped at the start by the fp16 loss scaler (as in the short test runs) and are counted by
  NVIDIA's scheduler like the others. NVIDIA's warm-up (100 updates) and decay milestones [0.25, 0.5, 1.0] of the
  updates.
- Learning rate 3e-5; fp16 AMP; NVIDIA's loss and EMA; world size 2; per-GPU batch 2,048; effective batch 8,192.
- **Final model = the last checkpoint after the fixed budget; no early stopping.** NVIDIA's random-noise validation loss
  is logged, not used to select. NVIDIA's own end-of-run LER (8,192 samples) is not used.
- **Seeds:** study seeds 1101-1106; pilot seed 1100. For a seed, every arm receives the identical data stream (P1/P2h);
  only the replaced rows and the noise schedule differ. Checked before registration inside NVIDIA's training under
  data-parallel training with 2 ranks and the prefetch thread on (Section 9, item 8).
- All arms of a seed run on the same venue (Section 8.1).

### 4.5 Pilot

Seed 1100; arms A1, A2, A3 at f = 1 % and A3 at f = 5 % (4 runs); N = 2×10^7 as in the study. The pilot E1 (frozen
`eval_programs/e1_certified.py`, collection d = 9 training split, both pilot A3 models) is accepted only with exit code
0, n = 294 and the evaluated file's SHA-256 equal to the run's `ema_fp16` (Kaggle CPU notebook
`kaggle/notebook_p6_pilot_e1/p6_pilot_e1.py` or Google Cloud job `gcp_kit/jobs/pilot_e1/job.sh`). If the pilot E1 is
not accepted, the queue stops for a human (Section 8.7); it is rerun only after an infrastructure or tooling cause is
fixed and written down, never because of its numbers. The rule of Section 4.3 is then applied and written to
`orchestrator/F_CHOSEN.json`. Pilot models are not results.

### 4.6 Anti-forgetting variants (secondary; one separate table)

All three use A3's data stream at the same seed (noise mix, fixed rows with the chosen f, same P2h stream), A3's
settings, and θ0 = the released weights (fp16 file read as fp32). Seeds 1101-1103 only; never in the abstract or in
the outcome sentences R1-R5.
- **A3-L2SP** (P8; Li et al. 2018): objective = NVIDIA's loss + λ·‖θ − θ0‖², **λ = 0.01**, over every trainable
  parameter. NVIDIA sums the BCE over the elements of each micro-batch and divides the gradient by the samples of the
  update, so the term is added as λ·B·‖θ − θ0‖² per micro-batch of B samples, giving exactly λ·‖θ − θ0‖² per update.
- **A3-PCT** (P9; Yan et al. 2021, focal distillation): per sample, NVIDIA's loss + α_PCT · Σ over the target elements
  of [1 + β · 1(A0 right on that element)] · BCE(σ(student logit), σ(A0 logit)), **α_PCT = 1, β = 5**; "A0 right" = (A0 logit ≥
  0) equals the target element; the teacher is A0 in eval mode under the same fp16 autocast as the student; same
  reduction as NVIDIA's loss.
- **WiSE-FT** (Wortsman et al. 2022; no training; `gcp_kit/jobs/lib/p6_wiseft.py`): for seed s ∈ {1101, 1102, 1103},
  θ(w) = (1 − w)·θ0 + w·θ_A3,s (EMA fp32 weights of the A3 run of seed s), mixing weight (α in Wortsman et al.)
  **w ∈ {0.25, 0.5, 0.75, 1}**; w chosen per seed by the smallest NVIDIA random-noise validation BCE at p = 0.003 on the
  identical validation stream (P4v, base seed s, logical ranks 0 and 1, NVIDIA's 65,536 samples, model in eval mode
  under fp16 autocast; a tie goes to the larger w); the chosen model is rounded to fp16 and evaluated.
- **Runs:** A3-L2SP and A3-PCT × seeds 1101-1103 = 6 training runs, after the 30 main runs, on the study venue; the
  arm name is part of the run fingerprint.
- **Evaluation:** for each variant model and the A3 model of the same seed: E1 on the H1 set, the d = 9 training split
  and the d = 9 held-out cases; E2 at d = 9, p = 0.003 and 0.006 on the seed's registered lists; with the frozen
  programs. Descriptive only: Wilson intervals per fraction; the exact conditional interval of Section 5.3, two-sided
  95 %, for LER(variant)/LER(A3); no test, no α. Nothing in the hypotheses, tests or outcome sentences depends on them.

### 4.7 Runs of the study

Pilot 4 runs (seed 1100) + A1-A5 × seeds 1101-1106 (30 runs) + variants 6 runs = **40 training runs** on the study
venue, plus 4 runs of the cross-venue check (Section 8.8) on the other venue.

---

## 5. Hypotheses, tests, statistics, guards

Only the tests below are in the error-controlled family. H1b, H3 and every E3/E5 statement are descriptive.

### 5.1 H1 (primary): fixes in new families

On the H1 set (Section 3.5), for each group g, Δ_g = mean over the 6 seeds of [fixed(A3) − fixed(A2)], where
fixed ∈ {0, 1} follows the E1 definition (Section 6.1). Test: one-sided sign-flip permutation test of the mean Δ_g over
the non-tied groups (10^5 permutations; alternative A3 > A2; NumPy seed 20261201), with a bootstrap 95 % interval over
groups (10^4 resamples, same seed); α = 0.025. Testable only with ≥ 10 non-tied groups. Power: with 600 groups and a
true mean difference of one seed in six, power > 99 %. Robustness (reported, does not change the verdict): the
seed-level sign test, ties counting against H1. The 13 d = 13 sets of Section 3.4 and the d = 9 held-out variants are
reported next to it, descriptively; H1 is also reported without the 30 overlap sets.

### 5.2 H2a, H2c, H2b

- **H2a:** at d = 9, A3 makes fewer logical errors than A0 at low p: one Mantel-Haenszel test on discordant shots,
  strata = seed × p (6 seeds × p ∈ {0.001, 0.0015}), one-sided. For 1:1 matched shots the Mantel-Haenszel statistic is
  the exact conditional binomial test on the discordant counts summed over strata; that is what is computed.
- **H2c:** the same test, A3 vs A2.
- **H2b (non-inferiority on the LER):** at p = 0.003 and at p = 0.006 separately, the upper one-sided 97.5 % limit
  (α = 0.025) of LER(A3)/LER(A0), pooled over seeds (Section 5.3), is below **1.05**. Both points must pass.

### 5.3 H2b statistic

With paired shots, LER(A3)/LER(A0) = (n_both + n_A3only)/(n_both + n_A0only), where n_both = shots on which both are
wrong, n_A3only and n_A0only = shots on which only one is wrong. The 97.5 % upper limit is computed by the exact
conditional method on (n_A3only, n_A0only) with n_both fixed, summed over seeds. Power: with A0 making E_err errors and
a discordant share m/E_err, var(log ratio) ≈ m/E_err²; with six independent seed lists of E_err = 2,600 A0 errors each
(≈ 15,600 per point), power at a true ratio of 1 against 1.05 at one-sided α = 0.025 exceeds 99 % for m ≤ E_err.
**E_err = 2,600 per list is fixed.**

### 5.4 Order and family-wise error

Gatekeeping: H1 at α = 0.025; separately, whatever H1's outcome (including "not testable"), H2a → H2c → H2b in a fixed
sequence at α = 0.025 each step, each tested only if the previous one in the sequence is rejected. Family-wise error
≤ 0.05.

### 5.5 Guards against "fixing by correcting less"

At d = 9 and p = 0.001, 0.003 and 0.006, for A3 against A0 on the same lists, each as the point estimate pooled over
the six seeds (counts summed over the six lists):
- SDR(A3) ≥ 0.95·SDR(A0), with SDR = (raw detection events summed over the six lists) / (residual detection events
  summed over the six lists);
- fraction of shots with an empty pre-decoder output ≤ A0's + 1 percentage point;
- mean residual detection events ≤ 1.05 × A0's.
All must hold for H1, H2a and H2c to count. The "corrects less" index (among shots where A0 outputs something, the
fraction where the model outputs nothing) is reported, not a guard.

### 5.6 Descriptive statements

- **H1b:** held-out d = 9 variants by stratum (1 / 2), next to the oracle shared-fault baseline; in stratum 2 the oracle
  already fixes every case, so A3's fixes there are never evidence of learning; stratum 1 (28 test cases) is reported
  with intervals, without a test.
- **H3:** all single faults and pairs at d = 9 for seed 1101 of A3 (and A2); E3a/E5 counts for all models. The pair
  screen is "screen agreement with f64", not a proof, as in the audit.
- **Secondary comparisons (descriptive):** A4 vs A1 (cases without the noise change); A3 vs A5 ("failing motif sets vs
  matched non-failing sets"); A3 vs A0+W on E1 and E2 (paired differences with Newcombe's paired 95 % interval).
- **Per-point reporting:** every measured point is reported, favourable or not, with exact McNemar tests (mid-p
  secondary) and Newcombe/Fagerland intervals for paired counts, and all six per-seed values, never only the mean.

---

## 6. Evaluation programs E1-E6

The programs are frozen as the files of `eval_programs/` listed in `MANIFEST.sha256` (with the audit modules they
import). They were written and tested before any fine-tuned model existed, run only on A0 and on synthetic data
(Section 9, items 9-10). **One shot list per seed and point, shared by all arms of that seed and by A0; primary
numbers on fp16-rounded EMA weights.**

### 6.1 E1 — certified sets (`eval_programs/e1_certified.py`)

Collections, reported separately: H1 set (600; also without the 30 overlap sets); d = 9 held-out variants by stratum
(test 1: 28, test 2: 69, validation 1: 18, validation 2: 81); d = 9 training split (294); the 13 d = 13 sets of Section
3.4; d = 11 (11); d = 13 seen (146); d = 13 images of held-out cases (24); d = 17 (256); d = 21 (66). **"Fixed"** (every
set, including H1): the pipeline is right at every p at which the set is certified for A0, and both proofs certify that
verdict at those p; a proof that does not conclude counts as "not fixed" and is listed.

### 6.2 E2 — logical error rates on shot lists sized by events (`eval_programs/e2_ler.py`)

- **Shot lists.** Memory experiments with T = d rounds. For seed s ∈ {1101, …, 1106} and point (d, p), each basis b
  has its own Stim detector sampler with
  seed = first 8 bytes (big-endian) of sha256("E2/<s>/<p>/<b>") mod 2^63, with "/d<d>" appended for d ≥ 11. Shots are
  drawn in chunks of 65,536, X and Z alternating; the stopping rules are checked after each X/Z pair (so A0 makes at
  least the stated number of errors). Every chunk's SHA-256 is recorded by the A0 run; a model run refuses a list whose
  re-drawn chunks differ (stim 1.16.0 pinned). The six seed strata are independent.
- **Length set by A0** on each list: d = 9, p = 0.003 and 0.006 (H2b): until A0 makes ≥ 2,600 errors (≈ 2.2×10^6 shots
  at 0.003, where A0's LER ≈ 1.2×10^-3; ≈ 1.2×10^5 at 0.006, where A0's LER ≈ 2.3×10^-2 on a short test list);
  p = 0.0015 (H2a/H2c): ≥ 1,000 A0 errors (≈ 1.7×10^7 shots; A0's LER ≈ 5.75×10^-5); p = 0.001: 3×10^7 shots (≈ 260
  A0 errors; A0's LER ≈ 8.8×10^-6). These shot counts are estimates; A0's LER values are from earlier sampling
  measurements of A0 (`kaggle/resultados/2026-11-26_145359_medidaF/ideaA_results_small/f_results.json`,
  `kaggle/resultados/2026-11-27_182404_medidaG_a/ideaA_results_small/g_results.json`) and, at p = 0.006, from the A0
  test list (`kaggle/resultados/2026-12-01_eval_test_gpu_v4/eval_test_gpu/e2/summary_A0.json`); they only size the
  lists.
- d = 11, 13, 17, 21 at p = 0.003 (for the error-suppression factor Λ and NVIDIA's fit points): 10^6 shots per seed
  list, seeds 1101-1103, for A0 and A0+W and for A2 and A3 of seeds 1101-1103 only.
- **Per (model, list) stored per shot:** pipeline wrong, PyMatching alone wrong, A0+W wrong, empty output, raw and
  residual detection-event counts (SDR, residual load).
- **Arithmetic.** Every decision equals the f64 decision. Default engine ('cudnn'): a torch Conv3d port of our network
  (float32, TF32 off, deterministic cuDNN) with f64 recomputation of every shot whose smallest |logit| over the decision
  voxels is below τ = 10^-3; each run calibrates per (d, basis) on 2,048 shots and refuses unless
  max |logit_port − logit_f64| < τ/4. Alternative engine ('screen', the audit's 32-bit screen): every shot with smallest
  |logit| below 0.02 is recomputed in f64. Each run records an agreement check against pure f64 and the number of f64
  recomputations; the engine of every list is recorded.
- **Accelerated program** (`eval_programs/e2_ler_fast.py`) for the fine-tuned models: the two bases of each list run in
  two worker processes, and the PyMatching-alone results, which do not depend on the model, are taken from A0's file of
  the same list and recomputed and compared on the first chunk of every list and basis. A0's own lists are built by
  `e2_ler.py --role a0`. Design, lists, stopping rules and tests are unchanged.
- **Equivalence evidence.** (i) CPU, f64 decisions: on the A0 test lists (seed 1101; d = 9 at p = 0.006, 0.003, 0.0015,
  0.001; d = 13 at 0.003; chunks of 4,096) the accelerated program reproduces the frozen program's outputs bit for bit
  (every per-shot array, the shot counts, the event sums; 5 of 5 lists; `eval_programs/e2_equivalence.py`; outputs
  listed in `evidence/e2-equivalence-cpu/FILES.sha256`). (ii) NVIDIA L4 (`gcp_kit/jobs/e2_equiv/job.sh`, run with an
  earlier build of this job script, Section 12; A0 only;
  `evidence/e2-equivalence-l4/e2_equiv.json`, `evidence/e2-equivalence-l4/probe.json`): **verdict 1 PASS** — the
  accelerated program reproduces the frozen T4 outputs bit for bit on 5 of 5 lists and the frozen program's outputs on
  a 1,179,648-shot list (first half of seed 1101's registered list at d = 9, p = 0.003); GPU engine 'cudnn' for d = 9
  and 13, X and Z; calibration max |Δ| 8.5×10^-5 to 1.34×10^-4 < τ/4 = 2.5×10^-4; 0 of 2,048 shots differ from f64.
  **Verdict 2 PASS** — the frozen program on L4 reproduces its T4 outputs bit for bit under the same engine and
  calibration conditions.
- **Licence of use.** The accelerated program is used on L4 only (verdict 1); on any other GPU type it is used only
  after the same check passes on that type. Lists evaluated on Kaggle T4 use the frozen `e2_ler.py`. Because the
  outputs are per shot and f64-exact, an evaluation may be split across L4 and T4 by whole lists with identical results;
  which program and GPU type evaluated each list is recorded.
- **Evaluation machine:** Google Cloud g2-standard-8 (8 vCPU, one L4) with `e2_ler_fast.py`, run with
  OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 4 per worker (an environment setting; outputs checked
  identical). Measured on the 1,179,648-shot list: 2,234 shots/s (GPU 58 %, CPU 51 %); frozen program, one process,
  1,626 shots/s; frozen program, two concurrent processes, 1,017 shots/s in total; accelerated program with default
  threads 1,045 shots/s (the two workers oversubscribe the 8 vCPUs). All outputs identical. Larger machines are not
  used: at 51 % CPU and 58 % GPU the evaluation is not CPU-bound.
- **Any further speed-up** is an implementation change: it must reproduce the frozen outputs on A0 and be registered as
  a dated note (Section 13) before it evaluates any fine-tuned model.

### 6.3 E3 — fresh searches (`eval_programs/e3_search.py`)

- **E3a:** a frozen list of M = 10^6 local sets per basis from the generator of Section 3.5 with NumPy seed
  30261130 + 10^6·basis + batch (basis index X = 0, Z = 1; a seed range disjoint from the search's), evaluated on every
  model with the same list; sets that are training, certified or H1 sets are flagged. Drawn on 2026-12-01 on Kaggle CPU
  by `data_prep/kaggle_e3a_list.py`: file `kaggle/resultados/2026-12-01_e3a_list/e3a/e3a_list_d9.npz` (SHA-256
  fbbef6a16c322237e5d8acdb1a514fbb974f347032b0d24dd81df78a5b67cb5a; the content hash of the X and Z int32 arrays is
  in `kaggle/resultados/2026-12-01_e3a_list/e3a/stdout.txt`); 0 certified and 0 H1 sets in it; weight 3: 500,049 X and
  500,318 Z.
- **E3b** ("targeted at A0's weak points", descriptive): on each model, (i) re-evaluation of the 490 certified d = 9
  sets and (ii) the shift program `data_prep/kaggle_shift_test.py` (16,599 shifted images of these sets).
- **E3c:** all single faults and pairs at d = 9 for seed 1101 of A3 and of A2, with the audit's exhaustive pair program
  unchanged except that the weight hash it pins is the evaluated model's file hash.

### 6.4 E4 — negative flips

Shots on which A0 is right and the model is wrong, at every E2 point (from E2's per-shot outputs).

### 6.5 E5 — failure spectrum on local sets

The failing fraction among the E3a list, per model and weight, with 95 % (Clopper-Pearson) intervals; descriptive
(the failure-spectrum idea follows Beverland et al. 2025, arXiv:2511.15177, restricted here to local sets, since
uniformly random sets of a given weight would need about 10^12 evaluations).
A0 is expected to fail on about 210-250 sets per basis (measured base rate 2.1-2.5×10^-4), well above 50, so E5 is
feasible.

### 6.6 E6 — public hardware data (exploratory; `eval_programs/e6_hardware.py`)

- **Data:** Google's public surface-code datasets under CC BY 4.0: Sycamore 2023 (DOI 10.5281/zenodo.6804040; d = 3
  and 5, rounds 1-25 including T = d, with circuits, DEMs, hardware-fitted DEMs fitted on even shots for use on odd
  shots and vice versa, and published decoder predictions); Willow 2025 (DOI 10.5281/zenodo.13273331; only the
  d = 3/5/7 surface-code subset at 10, 13, 30 and 50 rounds; Willow uses the XZZX variant).
- **Scope, stated with every result:** d ≤ 7, below the Fast model's offered range (d ≥ 9) and its receptive field; a
  prior study (Manor et al., arXiv:2609.04557) found the released model worse than PyMatching there. Not part of the
  tests.
- **Mapping check first:** detectors reordered to NVIDIA's input as in arXiv:2609.04557; the reordered hardware DEM must
  have exactly the connectivity of NVIDIA's reference DEM at the same d and rounds, otherwise E6 is dropped with the
  reason.
- **Comparisons on identical hardware shots:** PyMatching with the SI1000 DEM; PyMatching with the hardware-fitted DEM
  (other-parity shots); Google's published predictions; A0 vs A3 and A2 (seed 1101) followed by PyMatching with the same
  DEM. Metrics: logical error per round fitted over rounds with bootstrap intervals; paired shot counts; the factor from
  d to d + 2. No fine-tuning on hardware shots.
- Implemented and tested on synthetic circuits only; the real data are not downloaded before the study's models exist.

### 6.7 Alignment items (descriptive, outside the tests, may be dropped)

Correlated PyMatching as a second baseline (implemented: `e2_ler.py --correlated`); the same worst-case tests (pairs at
d = 9, E5) on the baselines; Λ per arm from d = 9 and 11 (and 13-21) at p = 0.003; residual load and PyMatching time on
the residual vs the raw syndrome; deployment arithmetic (fp16 primary; FP8 on L4 secondary); one SI1000-noise point at
d = 9 and a longer memory experiment (T > 9) at d = 9 — the last two are not implemented in the frozen programs and are
reported only if added under Section 13. Stated as limits, not done: training at AlphaQubit scale; logical error rates
below about 10^-12; real-time FPGA/ASIC deployment; hardware data beyond E6.

---

## 7. Outcome map and allowed conclusions

Every result sentence carries the prefix: **"In a small fine-tuning of NVIDIA's released model with NVIDIA's training
code (commit 2747f529, patched as listed; N samples, about [x] % — 0.1-1 % — of NVIDIA's training),"**

- **(R1)** H1, H2a, H2c, H2b and the guards hold, and A3's LER at p = 0.006, pooled over the six seeds, is below A0+W's
  on the same lists (point estimate, with Newcombe's paired 95 % interval reported; not a test; one comparator): "[prefix] certified failure
  cases removed [x] % (A2, noise change only: [y] %) of failures in new families (failing sets that share at most one
  fault with any training case) found by an independent search, and reduced the logical error rate at p = 0.001 and
  0.0015 (one joint test), beyond what a change of training noise alone achieved, without increasing it at p = 0.003
  and 0.006 by more than 5 %, in our implementation."
- **(R1b)** H1 rejected and guards pass, but not all of H2a, H2c, H2b and the A0+W comparison hold: "[prefix] certified
  failure cases removed [x] % of failures in new families (A2, noise change only: [y] %); a reduction of the logical
  error rate beyond the noise change was [shown / not shown] at p = 0.001-0.0015; an increase at p = 0.003 and 0.006 of
  at most 5 % was [shown / not shown] (upper limits [u1], [u2])."
- **(R1')** H1 not testable (Section 3.5 rule), H1b shows fixes: "[prefix] … removed [x] % of held-out
  variants of the trained failure motifs (stratum 2: the oracle shared-fault baseline also fixes all; stratum 1:
  [x] %); whether it fixes other failures is [not testable]."
- **(R2)** H2a holds, H2c fails: "the reduction of the logical error rate was not shown to exceed that of the change of
  training noise alone (A2)."
- **(R3)** H1 tested and not rejected: "the fine-tuned models fixed the cases they saw and near-copies of them; fixing
  failures in new families was not shown ([x] % vs [y] % for A2)."
- **(R4)** New failures (E3/E4/E5): reported with their weights and certificates, whatever else holds.
- **(R5)** A guard fails: "fixes partly by correcting less", with the guard numbers.

**Never said:** that retraining restores a guarantee; anything about what NVIDIA's training at its scale would do (any
regression is attributed to our fine-tuning, not to the released model or NVIDIA's recipe); anything about NVIDIA's
unreleased models; results at points not measured; extrapolation in d or p; "unseen failure families" for d = 9
held-out cases; that certification adds value over failures found by any other means; "a weak point of the model" for
the diagonal concentration (Section 3.2); "new families" without the definition "failing sets sharing at most one fault
with any training case".

**Cross-venue check sentence** (Section 8.8), next to the main results: "the H1 effect of seeds 1101-1102 retrained on
<other venue> was / was not consistent with the main venue by the pre-declared criteria (a) and (b)". It does not
change the registered verdicts, which come from the main venue.

---

## 8. Implementation and run control

### 8.1 Venues and the venue rule

- **Two venues, world size 2 on both:** `kaggle-t4x2` (Kaggle, two T4 GPUs, NCCL) and `gcp-l4x1-shared` (Google Cloud
  g2-standard-8 in europe-west4, two ranks sharing one NVIDIA L4, gloo; job ids ending in `-ws2s`). The Google Cloud
  project's GPU quota is one GPU (a request for two was declined), so world size 2 there needs two ranks on one GPU.
- **Venue choice (made before registration):** because the shared-GPU smoke test (Section 8.3) passed — data streams
  and resume gate — every study run (pilot, main, variants) runs on `gcp-l4x1-shared` with Spot VMs and the
  cross-venue check runs on `kaggle-t4x2`; had it not passed, every study run would run on `kaggle-t4x2` and the check
  on `gcp-l4x1-shared` with standard VMs. This rule was written down after a first shared-GPU test had passed; at that
  time no study model and no study output existed.
- **Recorded:** the **study venue is `gcp-l4x1-shared`**, recorded in
  `orchestrator/STUDY_VENUE.txt` (SHA-256 a66382a60452b131b5ff0101f0e3c26776fe42bfadbfee5154191e82214b8e30); the cross-venue check runs on
  `kaggle-t4x2`. The venue never changes. Seeds 1101 and 1102 therefore always share the main venue. A seed is locked
  to its venue at its first push (`orchestrator/VENUE_LOCK.json`).
- **P7 (shared GPU).** Backend gloo; the physical device of logical rank r is `cuda:(r mod number_of_GPUs)`; DDP uses
  that index; the four `ReduceOp.AVG` all-reduces of epoch losses, SDR and LER become SUM / world size (gloo has no
  AVG); the data generators get the physical device while their rank arguments stay the logical ranks 0 and 1. With
  the switch off every changed line takes NVIDIA's original branch. Identical to a two-GPU run: each rank's data
  stream, the per-GPU and effective batch, the number of updates, the checkpoint content (one CUDA RNG state per rank).
  A stated risk avoided by gloo: NVIDIA's README at the pinned commit (lines 181-197) reports that the
  `nvidia-nccl-cu12==2.28.9` pinned by torch 2.11.0+cu128 can segfault on multi-rank NCCL operations with
  CUDA-13.x-family drivers (the pinned image's driver 580.178.04 reports CUDA 13.0). The Kaggle smoke test ran NCCL at
  world size 2 on the same driver without a problem.
- **Numerical consequences.** DDP's gradient all-reduce runs through gloo on host memory instead of NCCL; with two
  ranks each gradient element is one sum of two fp32 numbers, then divided by 2, so the reduction itself has no
  ordering freedom; results can still differ in the last bits from an NCCL run because the two ranks' kernels run
  interleaved on one device. Bitwise equality across venues is not expected (different GPU, kernels, TF32 on L4 only,
  driver, Python 3.12 vs 3.13); within a venue the resume gate tests bitwise reproducibility. The fingerprint records
  `shared_gpu` and `backend`; a shared-GPU run can never resume as, or be mixed with, an NCCL run.

### 8.2 Pinned software

- **Google Cloud image:** `pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261125` (project deeplearning-platform-release;
  driver 580.178.04, Python 3.12.3), launched with `--image=` (not the image family). All study settings (region,
  zones, image, machine, disk, checkpoint upload period, money rule) are in `gcp_kit/study_settings.env` (SHA-256
  dadd28102198cc599be148b5522869aa7ed97b7ea482303a07cfa1ec0cb47f62).
- **Python stack:** `gcp_kit/jobs/requirements_p6.txt` — torch 2.11.0+cu128, cuquantum-python-cu12 26.11.0,
  custabilizer-cu12 0.5.0, cupy-cuda12x 14.2.0, numpy 2.1.3, scipy 1.16.3, stim 1.16.0, PyMatching 2.4.0, hydra-core
  1.3.8, omegaconf 2.3.1, safetensors 0.8.0, gmpy2 2.2.1. Google Cloud: installed offline from wheels in a private
  bucket, every wheel checked by SHA-256 (Python 3.12).
- **Kaggle:** the private notebook `kaggle/notebook_p6_train/p6_train_kaggle.py` (GPU T4 × 2) unpacks the same code
  package and refuses it unless its manifest hash equals 0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d; rebuilds the same data folder (checked
  against `DATA_MANIFEST.sha256`; the released weights checked by SHA-256); runs `gcp_kit/jobs/train/job.sh` unchanged
  (`P6_PY_EXTERNAL=1`, `P6_VENUE=kaggle-t4x2`, NCCL). The pins are installed online as Python 3.13 wheels; the rest of
  Kaggle's image is not pinned. Every installed version is read from package metadata and recorded
  (`pip_pins_check.json`); a difference stops the run for torch, cuquantum-python-cu12, custabilizer-cu12, cupy-cuda12x,
  numpy, scipy, stim, PyMatching, hydra-core, omegaconf, safetensors, nvidia-cudnn-cu12, nvidia-nccl-cu12,
  cuda-bindings and nvmath-python; gmpy2 (evaluation only) may be missing and is recorded. A Kaggle run is never
  resumed: an interrupted run is retried from the released weights. The Kaggle dataset version cannot be pinned by the
  CLI; the code-package hash check replaces it. The pilot E1 notebook (CPU) uses Kaggle's CPU torch and records it.
- **Fingerprint.** The image name, driver, GPU type, torch, cuDNN, Python stack, venue, `shared_gpu`, backend and arm
  are part of every run's fingerprint; a run never resumes on a different one, and the switch `P6_ALLOW_ENV_CHANGE`
  (tests only) is refused for study runs.
- **Code package.** NVIDIA's files at the pinned commit (each checked against its git blob SHA-1), our code and data
  files used by the jobs, and a staging list; its manifest has SHA-256 **0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d**, which this registration
  fixes. `gcp_kit/stage_tools.py` refuses to stage a file that differs from `MANIFEST.sha256`;
  `gcp_kit/stage_inputs.sh` and the orchestrator refuse to upload or push a package whose manifest hash differs. The
  inputs are locked after the first study push. Every run record carries the code-package hash, the patch-diff hash
  efa4cb54b77319f69de64b4cd3706c4fab53146553e8d642233c1ab6ca592c83 and the pool hash; a run whose record differs from `EXPECTED_HASHES.json` is not DONE.

### 8.3 Shared-GPU smoke test

`gcp_kit/jobs/ws2shared_smoke/job.sh` (released weights only, outputs discarded): (a) the batches of ranks 0 and 1 for
the first 8 training steps must equal those of the generators of logical ranks 0 and 1 called directly
(`gcp_kit/jobs/lib/p6_stream_ref.py`: what a true two-GPU run draws), and the two ranks must differ; samples/s and the
peak GPU memory of each process are recorded; (b) the resume gate of Section 8.4 in this configuration. PASS only if
(a) and (b) pass. Result on the registered code package (`evidence/gcp-smoke-shared/ws2shared_smoke.json`,
`evidence/gcp-smoke-shared/stream_ref.json`, `evidence/gcp-smoke-shared/speed_runA.json`): **PASS** — the data streams
of both ranks equal the direct generator calls on all 8 compared steps and the ranks share no batch; resume gate PASS
(Section 8.4); about 2,800 samples/s for both ranks combined over a 72-micro-batch window; about 5.4 GB peak allocated
per rank. Earlier attempts failed for causes in our job scripts and in the checkpoint fingerprint, fixed before the
passing runs. Other attempts on Google Cloud were stopped by us before any verdict because the code package had
changed, or ran on intermediate builds of the code package and passed; every launched machine is recorded in the run ledger (`gcp_kit/ledger.csv`; copy as of registration: `evidence/run-ledgers/ledger.csv`).

### 8.4 Resume gate

- **Checkpoint design (P6R).** A checkpoint is written every 200 micro-batches per rank (100 update attempts, skipped
  ones included) and at the end of the epoch, atomically (temporary file, fsync, rename; a JSON sidecar with the SHA-256
  written after it; a checkpoint without a matching sidecar is ignored). It holds training weights, EMA weights, Lion
  state, LR scheduler, AMP GradScaler, update and micro-step counters, the cumulative generator step, the running loss,
  the best metric, and for every rank the Python, NumPy, torch-CPU and torch-CUDA RNG states. On restart the newest
  valid checkpoint is restored after every generator has been built (building one reseeds torch) and the generator step
  continues where it stopped.
- **Determinism switches, every run:** `cudnn.benchmark=False`, `cudnn.deterministic=True`,
  `torch.use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; every operation PyTorch
  flags as lacking a deterministic implementation is recorded in the run record and listed in the gate's verdict.
- **Test** (`gcp_kit/jobs/resume_test/job.sh`): world size 2 in the study configuration of the Google Cloud venue, the
  pinned image, stack and code package; arm A3, seed 1100, f = 5 %, 36 update attempts, a checkpoint every 7. Run A
  uninterrupted; run A2 uninterrupted again; run B killed twice with SIGKILL of the whole process tree (as a Spot
  preemption), after the checkpoints at 7 and 21 update attempts, each time when at least 5 more update attempts had
  run, then relaunched as a new attempt would be; B ends at 36. Models discarded; nothing evaluated.
- **Pass criterion:** B = A = A2 bit for bit — SHA-256 of the training and EMA weight tensors, Lion state, NVIDIA's
  final validation BCE, and a fixed metric (BCE and logits hash of the EMA model on one fixed batch of the p = 0.003
  validation stream) — and both kills happened and B resumed twice, each time from a checkpoint below the end.
  Otherwise FAIL (with the maximum absolute weight difference, the tensor, the first diverging micro-step and the
  flagged operations) or INVALID (a kill did not happen or no mid-run resume; repeated). A PASS writes a record with
  the code-package hash, image and driver.
- **Result** (`evidence/gcp-smoke-shared/resume_gate__resume_test.json`): **PASS** — B, killed twice and resumed from
  the checkpoints at 7 and 21 update attempts (micro-steps 14 and 42) with the steps after each checkpoint recomputed,
  equals A and A2 bit for bit on all compared fields at every compared checkpoint; no operation flagged as
  non-deterministic.
- **Consequences.** Google Cloud study runs use Spot VMs; a preempted run resumes from its last checkpoint (up to 8
  preemptions per run) and lists its resume points in its record. Resume reproduced an uninterrupted run bit for bit in
  the gate's short run with two kills; for full runs this is expected, not proven. `gcp_kit/run_job.sh` refuses Spot
  for any study run unless the PASS record exists and its code-package hash equals the staged one. The gate is rerun if
  the code package, the image or the Python stack changes.

### 8.5 Data-stream record and final record

- Every run, always on: SHA-256 of (X, Y) of the training batches of steps 0-19 and of the validation batches of steps
  10000-10015 (NVIDIA's validation uses 10000 + b and has 16 batches per rank) of each rank, in
  `batch_hashes_rank<r>.jsonl`.
- `FINAL.json` and the final weights (`ema_fp32.pt`, `train_fp32.pt`, `ema_fp16.safetensors`, with tensor hashes) are
  written right after the last epoch's validation, before NVIDIA's own end-of-run LER check (not used; a segmentation
  fault was seen twice at its end at world size 1, Section 9 items 1 and 12; NVIDIA's code has no switch to skip it). The exit code of that later
  step is recorded, not used.

### 8.6 What counts as DONE

A run is DONE only if its final record verifies (`gcp_kit/jobs/lib/p6_verify_final.py`): `FINAL.json` present; all
three weight files present with SHA-256 equal to the record (a smoke test, whose weights are deleted after a first
verification, is checked against the hashes recorded before deletion); arm, seed, f, N and venue equal to the run's;
world size 2; determinism on; lr 3e-5; fp16 on; per-GPU batch 2,048; on Google Cloud shared GPU and gloo, on Kaggle
NCCL; patch diff, code package and pool equal to `EXPECTED_HASHES.json`; micro-steps = ⌊N / (2,048 × 2)⌋ = 4,882; a
validation BCE recorded. Only runs with a `verified` ledger row enter evaluation; the weights of a failed attempt are
never evaluated.

### 8.7 Run queue, gates and the reset rule

- **Queue** (`orchestrator/p6_queue.py`, local), one GPU job at a time: pilot seed 1100 (A1, A2, A3 f = 1 %, A3 f = 5 %)
  → pilot E1 → rule for f → seeds 1101-1106 in turn, each seed's arms A1-A5 (A3, A4, A5 with the chosen f) → variants
  A3-L2SP and A3-PCT, seeds 1101-1103 → the cross-venue runs on the other venue. Every event is appended to
  `orchestrator/ledger.jsonl`.
- **Gates** (`gcp_kit/study_gates.py`, used by the orchestrator, `stage_inputs.sh` and `run_job.sh` alike): no study run
  is uploaded or launched unless `osf_registration/REGISTERED.txt` holds the OSF URL of this registration and the
  SHA-256 of its `MANIFEST.sha256`; the run's venue equals `orchestrator/STUDY_VENUE.txt` (the other venue for
  cross-venue runs); its seed is not locked to another venue; the pilot uses only A1, A2, A3 at 1 % or 5 %; seeds
  1101-1106 and the variants use the f of `F_CHOSEN.json`; variants only at seeds 1101-1103; on Google Cloud, Spot only
  with a resume-gate PASS record. Before every launch `gcp_kit/launch_check.py` checks that every launch-deciding file
  outside the code package (`study_gates.py`, `launch_check.py`, `run_job.sh`, `stage_inputs.sh`, `common.sh`,
  `cost_guard.py`, `vm_startup.sh`, `vm_shutdown.sh`, `study_settings.env`, `stage_tools.py`, `p6_queue.py`, both Kaggle
  notebooks, `EXPECTED_HASHES.json`, `orchestrator/STUDY_VENUE.txt`, `p6_verify_final.py`) still has its SHA-256 in
  `MANIFEST.sha256`; any difference refuses the launch.
- **Kaggle:** a run is pushed only if Kaggle's reported remaining GPU quota (30 GPU-h per week) is at least 1.25 × its
  expected hours; pushes carry the accelerator flag and each run is checked at 15 minutes. **Google Cloud:**
  `stage_inputs.sh` + `run_job.sh --watch`; zones tried in order on stockout; at most one VM at a time.
- **Failures.** A run that does not verify is retried once; a second failure, a download that fails three times, or a
  status unreadable for 2 h stops the queue (`orchestrator/HALT.txt`) for a human. A job already pushed is watched again
  after a restart, never pushed twice.
- **Reset rule (the only override).** After a halt a human may fix the cause and restart the queue. A job's failure
  count may be cleared only by a `failures_reset` ledger row (`p6_queue.py reset-failures`) that names an
  **infrastructure or tooling** cause in writing (for example a storage or quota error, a bug in our job scripts), never
  a numerical or training outcome (a loss, a validation BCE, a fix rate). Rows without such a cause are ignored. Every
  attempt, failed or not, stays in the ledger and is reported with its cause. Attempt numbers grow with every push of a
  job and are never reused; results are downloaded only into an empty `runs/<job>/attempt<n>` folder (via a side folder
  renamed when complete); on Google Cloud `run_job.sh` refuses an attempt number whose VM name or bucket status was
  already used.

### 8.8 Pre-declared cross-venue consistency check

- **Subset:** arms A2 and A3 (the contrast of H1 and H2c), seeds 1101 and 1102, the chosen f, N = 2×10^7, the same code
  package, patches and pinned versions, world size 2: 4 training runs on `kaggle-t4x2` (job ids ending in `-rep`). They
  never enter the registered analyses and are analysed only after the models of both venues exist. If the other
  venue is not available before the main analysis is final, the check is reported as not done, with the reason.
- **Quantity:** for seed s and venue V, D_s^V = mean over the 600 H1 groups of [fixed_s(A3) − fixed_s(A2)] (E1
  definition).
- **(a) Seed-level consistency:** from seeds 1103-1106 of the main venue only, mean m_D and standard deviation sd_D of
  D_s; half-width h = t_{0.975,3} · sd_D · √(1/4 + 1/2), with t_{0.975,3} = 3.182 (the 95 % prediction interval for the
  mean of two new seeds). Consistent if the mean of D_s^other over s ∈ {1101, 1102} lies in m_D ± h and, only when
  |m_D| > h, has the sign of m_D. If sd_D = 0: consistent if |mean − m_D| ≤ 1/12 (half the effect size used for H1's
  power).
- **(b) Paired differences:** δ_s = D_s^other − D_s^main for s = 1101 and 1102 (same seed, same data stream, same
  start); each consistent if |δ_s| ≤ 1/12. Reported with the per-group Δ_g on both venues (descriptive).
- **(c) Descriptive:** E1 fixed fractions per arm and collection (H1 set, d = 9 training split, d = 9 held-out) for each
  (arm, seed) on both venues, each with its Wilson score 95 % interval, and the paired difference other − main with
  Newcombe's hybrid score interval for paired proportions (Newcombe 1998, Stat Med 17:2635, method 10, no continuity
  correction); E2 at d = 9, p = 0.003 and 0.006 on the registered lists of seeds 1101 and 1102: LER of the other-venue
  vs the main-venue model of the same arm and seed on the same shots, with the exact conditional interval of Section
  5.3 taken two-sided (2.5 % in each tail).
- **(d) Evaluation-platform check** (expected bit-identical): the main-venue A3 models of seeds 1101 and 1102 are
  re-evaluated on the other GPU type for E1 (H1 set) and E2 at p = 0.003; per-set and per-shot outcomes must be
  identical; any difference is reported as a deviation.
- **Combined rule:** consistent if and only if (a) holds and |δ_s| ≤ 1/12 for both seeds; otherwise "not consistent".
  (c) and (d) are reported, not part of the rule. Reporting sentence: Section 7.

### 8.9 Money rule (Google Cloud)

The Google Cloud budget is EUR 269.43 for the budget period 2026-12-01 to 2027-02-26; no launch within 2 days of the
end of the budget period. **Own stop at 95 %** (EUR 255.96): `gcp_kit/cost_guard.py` refuses any launch whose worst
case — spend so far + a fixed reserve of EUR 5 + this attempt's hard bound (maximum run time × price × 1.25 for Spot) —
could cross 95 %. **Automatic billing cap at 97 %** (EUR 261.35). The budget is never exceeded. Prices are taken from
`gcp_kit/prices.json` (g2-standard-8 in europe-west4: USD 0.5383 per hour Spot, 0.8972 standard, counted 1:1 in EUR)
and refreshed before launches. Cloud spend is checked before and after every run. What does not fit within the 95 %
stop is reported, never silently dropped.

### 8.10 Records, release and communication

- Every run records: code-package hash, patch-diff hash, configuration, seeds, split and pool files, venue, data-stream
  hashes (training and validation), per-example use counts and noise-member counts, the training log, resume points,
  flagged non-deterministic operations, and the fp16 export hash of every final model.
- Fine-tuned checkpoints are kept private; publishing them is the author's decision; if published, they go under the
  NVIDIA Open Model License with its notice "Licensed by NVIDIA Corporation under the NVIDIA Open Model License".
- The description of Section 3.2 is sent to NVIDIA's lead author as written. The registered design is shared with the
  lead author of NVIDIA's model when the study starts; no reply is awaited, and none changes the design. Results are
  shared privately with NVIDIA before any publication.

### 8.11 Analysis discipline

- Blind analysis: the evaluation programs were written, tested on A0 and A0+W, frozen and hashed before any fine-tuned
  model existed; test sets are stored by hash; no test result is looked at before all runs end (the pilot E1 uses only
  the training split).
- Every number in reports and the paper is produced by a program from the stored outputs; nothing is copied by hand.
- Any outward text (paper, letters, registration) is checked sentence by sentence against the data before it is sent.
- Before the paper claims that anything is first, a targeted literature search for that exact claim is run and
  recorded; every reference is verified before citing.
- The paper cites the author's earlier work on certified training labels and on error bounds and self-tests of
  sample-based diagonalization only where the link is substantive: this study uses certificates of a learned
  component's failures to improve it and certify it again.

---

## 9. Work done before registration

Every run below started from the released weights or evaluated only A0 (or synthetic data). No study model exists.
Training steps were all discarded; none was evaluated with E1-E6. Their outputs fixed numbers of this design (throughputs, test
sets, controls, venue) and are reported as such in Methods.

1. **Feasibility of NVIDIA's trainer** (2026-11-30, Kaggle T4 × 2, 30.85 min;
   `kaggle/resultados/2026-11-30_195632_train_feasibility/feas_results/summary.json`): four short runs from the released
   weights at p = 0.003 without upscaling, learning rate 3e-5: a fp32 one-GPU probe (2 epochs of 40,960 samples) and
   fp32 one-GPU, AMP one-GPU and AMP two-GPU runs (2 epochs of 73,728 samples each). Throughput at per-GPU batch 2,048:
   2,751 samples/s on T4 × 2 with AMP (83 s overhead), 1,642 on one T4 with AMP, 290.6 in fp32. NVIDIA's validation
   loss and end-of-run LER check ran inside these runs; the fp32 probe ended with exit code 139 after both epochs.
   Checkpoints deleted.
2. **Data preparation** (2026-11-30; CPU and about 7 min of a T4): conversion and checks of Section 3.1; A0 on the
   converted examples (fp32 and fp16); the oracle shared-fault baseline (69/69, 81/81); the fallback coverage (321/490);
   the overlap structure and the split of Section 3.3. A first set of matched controls with looser rules
   (`data_prep/a5v2_controls_d9.json`, 489 matched) and first-pass split and target files (`data_prep/split_d9.json`,
   `data_prep/families_d9.json`, `data_prep/nvidia_targets_d9.json`) are kept and not used by any arm.
3. **Seed check of the data stream** (2026-11-30, Kaggle T4 × 2, 7.2 min;
   `kaggle/resultados/2026-11-30_seed_check/seed_check/summary.json`): with the real cuStabilizer sampler, P1, P3 and
   an additive per-step seed (base + 10^6·rank + offset + step; P2h replaced it because with it seed s + 1 equals seed
   s shifted by one step), two runs with the same seed gave identical per-step hashes for the A1 generator (20 steps),
   the noise mix (12) and the fixed-row wrapper on 2 ranks (12), and different hashes with seed 1102; the two ranks were
   disjoint over the first 6 steps; AMP fp16 decisions equal fp32 on 979/979 examples. Item 8 repeats the check with
   P2h.
4. **Shift test** (2026-12-01, CPU, about 20 min): 16,599 shifted images of the certified sets evaluated on A0
   (Section 3.2).
5. **Matched A5 controls** (2026-12-01, CPU, about 2 min): 397 controls (Section 3.6).
6. **Fresh search on A0** (2026-12-01, one T4, 3.0 h of search): Section 3.5.
7. **E3a list** drawn on Kaggle CPU (Section 6.3) and **certification of the H1 sample** on Kaggle CPU (Section 3.5).
8. **Seed test inside NVIDIA's training** (2026-12-01, Kaggle T4 × 2, about 10 min;
   `kaggle/resultados/2026-12-01_seed_ddp/seed_ddp/summary.json`): three runs of 20 steps from the released weights
   (seed 1100 twice, 1102 once), weights discarded, with patches P1, P2h, P3, F1, F2 and a test-only hashing patch,
   under data-parallel training with 2 ranks and the prefetch thread: the two seed-1100 runs gave identical SHA-256 for
   all 46 batches (42 training batches including the shape probe, 4 validation batches, both ranks); seed 1102 differed
   at every one and shared no hash with seed 1100; the two ranks differed.
9. **Evaluation-program tests on A0** (2026-12-01, Kaggle: two CPU sessions and four GPU sessions; outputs listed in
   `evidence/a0-tests/FILES.sha256`): E1 — A0 fixes 0 of the certified sets in every collection
   (`kaggle/resultados/2026-12-01_eval_test_cpu/eval_test_cpu/e1_A0.json`: H1 0/600, d = 9 training 0/294, …, d = 21
   0/66), and the proof path of "fixed" concludes on 24/24 non-failing control sets
   (`kaggle/resultados/2026-12-01_eval_test_cpu/eval_test_cpu/e1_A0_controls.json`); E2 — per-seed test lists built and
   re-drawn identically (5 of 5), GPU decisions identical to f64 on all checked shots; E3 — no single fault fails at
   d = 9 (11,899 X and 11,898 Z), all 490 certified sets still fail, and the registered local list gives failing
   fractions consistent with the search (first 50,000 sets per basis: X 13, 2.6×10^-4; Z 10, 2.0×10^-4;
   `kaggle/resultados/2026-12-01_eval_test_cpu2/eval_test_cpu2/e3a_A0_cpu.json`); a timing run of the pair program on
   A0; the hypothesis code returns the expected verdicts on synthetic scenarios (no effect, effect, collapse) and on A0
   against itself; E6 tested on synthetic circuits. Measured E2 throughput of the frozen program on one T4 session:
   about 1,300-1,500 shots/s at d = 9 and p ≤ 0.003, about 290 at p = 0.006.
10. **E2 equivalence on CPU** (2026-12-01, Kaggle CPU): Section 6.2 (i); per-shot CPU cost of the non-network stages at
    d = 9 (one core): encode 19-22 µs, post-processing 79-81 µs, PyMatching on the residual 7-49 µs
    (`eval_programs/e2_profile_cpu.py`; outputs in `evidence/e2-equivalence-cpu/FILES.sha256`).
11. **Conversion of the matched controls** (2026-12-04, Kaggle CPU, 1.6 min): Section 3.6.
12. **Speed test on one L4** (2026-12-04, g2-standard-8, world size 1; `evidence/speedtest-l4/speedtest.json`,
    `evidence/speedtest-l4/env.json`, `evidence/speedtest-l4/study_settings_FINAL.json`): (i) NVIDIA's trainer with the
    feasibility settings, two epochs of 73,728 samples (144 micro-batches of 512, then 36 of 2,048; 90 update attempts):
    2,254.7 samples/s at batch 2,048 (one T4: 1,642.0; ratio 1.37); (ii) the study code path, arm A1, seed 1100, one
    epoch of 60 micro-batches of 2,048 (122,880 samples) = 30 update attempts, 19 applied (the fp16 loss scale fell from
    65,536 to 32, skipping 11): 1,658.3 samples/s. This test used a preliminary build of the study patches (patch diff
    not the registered one; without P7, P8/P9, the data-stream hashes, the fp16 export and the early final record); it
    shows that the study code path wrote and closed a final record on one L4 and that no operation was flagged as
    non-deterministic. Disclosed and diagnosed: run (ii) printed four `RuntimeError: The buffer has already been freed`
    tracebacks after the final record was written, at interpreter shutdown, from a finaliser of cuStabilizer's sampler
    options (`cuquantum/stabilizer/_options.py` line 162 → `nvmath/memory.py` line 51) freeing a buffer whose memory pool
    was already released; exit code 0; they touch no tensor of the run (the validation sampler adds more finalisers, so
    they appear in study runs; they also appear in the smoke tests). Run (i) had none but ended with a segmentation fault
    in NVIDIA's end-of-run LER (world size 1, so not the NCCL issue). Both are monitored in every run record. A first
    attempt stopped during set-up (the image had Python 3.10); no training step ran.
13. **E2 equivalence and throughput on L4** (2026-12-04): Section 6.2 (ii). The job ran over three VM sessions: the
    first, with an earlier job script, was preempted before any verdict and did not upload its engine records; the
    second, with the job script that skips steps already verified, completed two steps before a preemption; the third,
    on a standard VM, completed the rest.
14. **Shared-GPU smoke test and resume gate** (Google Cloud, g2-standard-8, 2026-12-04 and 2026-12-05): Sections
    8.3-8.4. The passing run of record is on the registered code package; the other attempts are described in Section
    8.3.
15. **Kaggle T4 × 2 smoke test** of the training path (2026-12-05; `evidence/kaggle-smoke/KERNEL_STATUS.json`,
    `evidence/kaggle-smoke/verify_final.json`, `evidence/kaggle-smoke/pip_pins_check.json`,
    `evidence/kaggle-smoke/FINAL.json`, `evidence/kaggle-smoke/train_attempt6.log`): configured as arm A3, seed 1100, f = 5 %, 245,760 samples (60 micro-batches
    per rank, 30 update attempts), NCCL, world size 2, on the registered code package; passes if no pin deviates and
    the final record verifies (DONE): it passed; about 3,300 samples/s; weights discarded after verification. Other
    attempts were refused by our tooling checks (the Kaggle dataset still held an older code package; a pin check read
    a stale package record), never started (superseded while queued), or ran on intermediate code packages and passed;
    all attempts are kept and reported. One
    failure-count reset of 2026-12-05 was first written without a cause and re-entered the same day with the written
    cause "tooling"; both rows stay in the ledger.

**Compute used before registration.** Kaggle up to 2026-12-01 for preparation and checks: GPU 3.80 h (0.13 h seed
check, 3.50 h fresh-search session, 0.17 h seed test inside training) plus the feasibility runs (31 min); CPU about
1.2 h, plus the CPU sessions of items 7, 9 and 10. Not included in these totals: the four GPU sessions of item 9
(about 2.5 h) and the Kaggle smoke attempts of item 15 (about 0.5 h before the final rerun). Google Cloud: the runs of
items 12-14 cost about EUR 4.3 as measured in the run ledger (`evidence/run-ledgers/ledger.csv`), plus one stopped
attempt (EUR 0.15) and the final smoke reruns.

---

## 10. Cost and time estimates (*estimates*, from the measured rates above)

- **Scope:** the full design is run; no arm, seed or measurement of Sections 4-6.6 is cut for cost (only the
  alignment items of Section 6.7 may be dropped).
- **Measured rates:** shared-GPU training about 2,800 samples/s (both ranks); Kaggle T4 × 2 training about 3,300
  samples/s; E2 on L4 at d = 9, p = 0.003: 2,234 shots/s (accelerated program), 1,626 (frozen program).
- *Per run:* Google Cloud ≈ 2.0 h of training loop + 0.3 h of set-up and checks ≈ 2.3 h (A3-L2SP the same; A3-PCT ≈
  2.95 h, its teacher forward pass adding about one third of a training step per micro-batch); Kaggle ≈ 1.7 + 0.3 ≈
  2.0 h.
- *Training, 40 study runs on Google Cloud:* 37 × 2.3 h + 3 × 2.95 h ≈ 94 h of g2-standard-8 ≈ EUR 61 on Spot (USD
  0.5383/h counted 1:1 in EUR, + 15 % for preemptions, + 100 GB disk ≈ EUR 0.03/h: ≈ EUR 0.65 per useful hour) or ≈ EUR
  87 on standard VMs. Variants alone ≈ 15.8 h (≈ EUR 10 Spot); WiSE-FT ≈ minutes of GPU per seed.
- *Evaluation on g2-standard-8 at 2,234 shots/s:* E2 at d = 9 ≈ 5.3×10^7 shots per model-list ≈ 6.6 h × 36 (A0 on 6
  lists + 30 models) ≈ 237 h; ≈ 4 h for the variants, the cross-venue models and check (d); E2 at d = 11-21 ≈ 27-97 h;
  E3a/E5 ≈ 15-20 h; E1, E3c and re-certification on CPU (Kaggle CPU sessions; about 50-60 CPU-h in all).
- *Evaluation total:* ≈ 283-358 h ≈ EUR 183-231 on Spot (≈ EUR 262-331 standard). *Training plus evaluation:* ≈ EUR
  244-292 on Spot. On 2026-12-04, EUR 250.94 remained below the 95 % stop after the EUR 5 reserve; training plus
  evaluation fits only at the low end.
- *Rule:* Google Cloud trains and then evaluates whole lists while the 95 % stop allows; the remaining lists (≈ 0-72
  L4-hours, ≈ 0-57 session-h, 0-2 weeks; if Spot is unavailable and training uses standard VMs, ≈ 90-150 session-h,
  3-5 weeks) run with the frozen program on Kaggle T4 × 2 (two lists in parallel, ≈ 2 × 1,400 shots/s), which
  verdict 2 allows to mix with L4 lists. Every launch stays bounded by the 95 % stop.
- *Cross-venue check:* 4 Kaggle runs ≈ 8 session-h; E2 of the 4 retrained models at 2 points on L4 ≈ 1.2 h; check (d)
  on Kaggle T4 ≈ 1 session-h; E1 on CPU.

---

## 11. Files and hashes

Code, data and run outputs are identified by SHA-256 in `MANIFEST.sha256` (71e5e39eea67de72cd8df60b49c1c6f8b55be8f2d47f9924d6ca4c0f6e001508); they will be released with the
results. NVIDIA's code (commit 2747f529) and the released weights are not redistributed. Comments and record fields
inside some registered files use internal working labels and section numbers that differ from this document; the files
are registered exactly as they ran or will run. Key entries:

| Role | File | SHA-256 |
|---|---|---|
| Released weights (A0) | `ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors` | 22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05 |
| Code package manifest | `STAGE_MANIFEST.sha256` (inside the staged package) | 0ac2c6dbd6ec56202c0b03085307a2e0e3f78d34f60e0e758a8e8a489a153a0d |
| Study patch diff | applied to NVIDIA's files at 2747f529 | efa4cb54b77319f69de64b4cd3706c4fab53146553e8d642233c1ab6ca592c83 |
| Expected hashes | `osf_registration/2026-12-05_preregistration/EXPECTED_HASHES.json` | 95fea734790620cf52cce87d6355999a7bc39548c821521ef1622c3f4e96e02f |
| Patches | `data_prep/nvidia_patches.py` | cbb915a1f1c8fb91931776fc50e01bd7944d5aee79bfb0c23c694a14eec7a9c2 |
| Patches | `data_prep/nvidia_patches_p6.py` | 44482ef25386164d344e4939fd9317539f86894fd9cbc950024ff29dafa15855 |
| Noise mix | `data_prep/noise_mix.py` | 1a6cdee0900cee094af9f5e1aa252b65470bb319cf57f1cdc3f1ec0e2554666f |
| Fixed rows | `data_prep/certified_mix_v2.py` | bd802ecb8e9da7e63c09f449931bc2eac5c6e3d41c40e63ed31edc73f1dbe5bb |
| fp16 export | `data_prep/eval_fp16.py` | 57076e50cea305ea42e1082aa21140f134857865e1bac17c69cd3fed72d03b5a |
| Split | `data_prep/split_d9_v2.json` | 604c827c82453d5d3d54b0e1fcae56f175abf3978cd9bd96c89b64b5b2a6e5a9 |
| Overlap structure | `data_prep/families_d9_v2.json` | ac85b681116724d5860ebe19ac48a2ecad9e34fb8489509392ba608d2ea2c818 |
| Overlap report, distances, fallback | `data_prep/overlap_report_d9.json` | 5ad1e86955d9025a181a6cffae7ee1a900749822b45304c0a60d301b544d8f36 |
| Certified training targets | `data_prep/nvidia_targets_certified_d9_v2.npz` | aa7f3f415fc3a5ddda4aaab98e82c2364a71942132ea13a731811230f9cdbf4e |
| Conversion checks | `data_prep/nvidia_targets_d9_v2.json` | fcd0701f2bb647bfa6256ff08ac4c6187dbee2eed506cd5ded0f8763b7a933a8 |
| Matched controls | `data_prep/a5v3_controls_d9.json` | 7849202935d49974aabd9bdb7cf0e565f662499150fc11f712ad746a87fa438b |
| Matched control targets | `data_prep/a5v3_conversion_2026-12-04/a5v3_convert/nvidia_targets_a5v3_controls_d9.npz` | 01289f57005b80690e4556e30e166496eee0153b3a09d20d65854dcb69b0ac65 |
| Fresh search program | `data_prep/kaggle_fresh_search.py` | b6c0a5286d093d9f0d5fdea86f50a0501cbf9c2f75c95377d00940f92f8cfe0e |
| Fresh search hits | `kaggle/resultados/2026-12-01_fresh_search/fresh/search_hits.json` | 5b006170a70b26d4cdcb861f84ccb00869c0a30eca138685d7454e7bcc3f4c1b |
| Confirmed hits | `data_prep/fresh_search_confirmed_A0_d9.json` | 8f2701139c51813caed674fd10ae917dce9daa7bb9457ac8135f70ba853b268e |
| H1 test set | `data_prep/h1_certified_sample.json` | 017cfd8c4907b033f3664f6cab27529584cde2d8f4d36a78808f8ff8748d3389 |
| E3a list | `kaggle/resultados/2026-12-01_e3a_list/e3a/e3a_list_d9.npz` | fbbef6a16c322237e5d8acdb1a514fbb974f347032b0d24dd81df78a5b67cb5a |
| Shift program | `data_prep/kaggle_shift_test.py` | 03ad3b398a268e59bfc99f011a03fd676a6b19f444b9992ba171996a4036502f |
| E1 | `eval_programs/e1_certified.py` | 4d5e104be5851aa2a64bc87a15e466be683d4fd45edfd6432f4a1a6b3ee31431 |
| E2 | `eval_programs/e2_ler.py` | f21a8d93d0fa9b99d965af925592f1581af56fc853388e244e0ad28069054be3 |
| E2 accelerated | `eval_programs/e2_ler_fast.py` | 4fc6b08a633f833e361db60ffde35923e2f2eab67dec60448f8eddee813b0501 |
| E2 equivalence | `eval_programs/e2_equivalence.py` | b27b30f14ac5fbf9b0d9ffe890bb2050f46e3edc23dca2b9d6ca4c53425c90c4 |
| E3 | `eval_programs/e3_search.py` | 0a357ae2be07cb19e6b04880b2981528ca091497db229bc96724019e72193fa8 |
| E6 | `eval_programs/e6_hardware.py` | 55b22e765bb77d059e0d1baed9bd152fa4c03b006155f64a625761c109950056 |
| Shared evaluation code | `eval_programs/eval_common.py` | a35c4d59c06a0e46e83098223f2ba5bf5bed2f648fbb092f3da95aedd326a0ed |
| Hypotheses and guards | `eval_programs/hypotheses.py` | ee69dfd6f055b7216f8f16b7904b0756b2013c69a6bddc4833e8110796cca076 |
| Statistics | `eval_programs/stats.py` | b2a73745db2bfbc91afe756e212d0b9d8867fb036ca2a01e581e9b533513a4c1 |
| Training job | `gcp_kit/jobs/train/job.sh` | e5e6c0161eda0ab8cded87f2770bb1b5fbb8e6cd0cf8f63175a9299592fc5367 |
| Resume runtime | `gcp_kit/jobs/lib/p6_resume.py` | 4c038c885f4204efa5891310b66e6d601966c0fb7c3a61cbaaeb8f747ad412e8 |
| DONE verifier | `gcp_kit/jobs/lib/p6_verify_final.py` | fcfa97cc3c6faee3eaf20c177d9773396c4903639cb9d8c348165703565f8e5f |
| WiSE-FT tool | `gcp_kit/jobs/lib/p6_wiseft.py` | f40a05a9629370af2bc1bba4921e54ee725e37bfabe71d776d4604ff6feaf904 |
| Resume gate job | `gcp_kit/jobs/resume_test/job.sh` | 4da863f55a0d1be76d255b888ce13f02edfbd6785a9aa35e2b533e807918d14f |
| Shared-GPU smoke job | `gcp_kit/jobs/ws2shared_smoke/job.sh` | 895b530e55e621ed27c366038af57c25c599b8d56ae0f88ad9b0bf34240c4873 |
| E2 equivalence job | `gcp_kit/jobs/e2_equiv/job.sh` | ac2e9496333fdcbb244ec6a7adf0ae6a967dc0456ddb38bdde4488fe1fb58397 |
| Pilot E1 job | `gcp_kit/jobs/pilot_e1/job.sh` | ccd423e86e81fb108d9ce33752b1a08ef6dea27bdf6897df96f3374119476c45 |
| Python pins | `gcp_kit/jobs/requirements_p6.txt` | a6598b77a4d1416454b76f186efa400bf5fb2b3fd8fcdd9e86f8707bcf4f27fa |
| Study settings | `gcp_kit/study_settings.env` | dadd28102198cc599be148b5522869aa7ed97b7ea482303a07cfa1ec0cb47f62 |
| Gates | `gcp_kit/study_gates.py` | a7f6fe4fb87ac1ed5536750232343b957c167e5b1937b910416dd7d101860d16 |
| Launch check | `gcp_kit/launch_check.py` | 0b3d61e029d1d9bea894d7c7006b9e77425c75b8e1c0bcfb01ff4d5213d40383 |
| Launcher | `gcp_kit/run_job.sh` | 22d1d38290169aac7aa4c258a6525cb942ca46f3933d185db07c227fa55d959d |
| Money guard | `gcp_kit/cost_guard.py` | b31cd86837290e20e6a35667a7c45b5f4b69106023673d93435758a871129702 |
| Queue | `orchestrator/p6_queue.py` | b0dfae39b9b18811b82903dbecfa289ceef1a50ee335466597b1c7dea0533fab |
| Study venue | `orchestrator/STUDY_VENUE.txt` | a66382a60452b131b5ff0101f0e3c26776fe42bfadbfee5154191e82214b8e30 |
| Kaggle training notebook | `kaggle/notebook_p6_train/p6_train_kaggle.py` | 2903543b150d74bb518b81521a3dabc81e6fbe3518c63e945bc1a29a46a6d75d |
| Kaggle pilot E1 notebook | `kaggle/notebook_p6_pilot_e1/p6_pilot_e1.py` | 3251d532f22dcafa808eecdff857c316da8d7f6cf1f2e9bed13dacdecf50b3b8 |
| Smoke test (shared GPU) | `evidence/gcp-smoke-shared/ws2shared_smoke.json` | 0071eb0846f83a76953b39e84be89d272ced25707338cbb4a63b4a64c5d8dec2 |
| Resume gate | `evidence/gcp-smoke-shared/resume_gate__resume_test.json` | 34ae40f20776783dfb83ac23d1de3eed7867251c780674f846e7bd95cdc1880a |
| Kaggle smoke test | `evidence/kaggle-smoke/verify_final.json` | aa0ec619f2eb3c015487daa0142b2120de06b27b8552a449c65e09ac7db45443 |
| E2 on L4 | `evidence/e2-equivalence-l4/e2_equiv.json` | 2670ac2e3fa1ea18b81ab9a3182d513b4e09a697150453101b94152f85b2d645 |
| Speed test | `evidence/speedtest-l4/speedtest.json` | 69546ec82dcaa4e76cd2e1d358a5ff5b897346ba7ca5664178841de081a38da6 |

The pool hashes (arrays case_id, basis, trainX, trainY) of the 294 training cases and of the 207 matched controls, the
data-folder manifest hash, NVIDIA's commit and the Google Cloud image are in `EXPECTED_HASHES.json`. Long listings of
run outputs are hashed group files named in `MANIFEST.sha256` (`evidence/a0-tests/FILES.sha256`,
`evidence/e2-equivalence-cpu/FILES.sha256`, and groups of preparation runs and audit modules). The registration gate
file `osf_registration/REGISTERED.txt` will hold the OSF URL and the SHA-256 of `MANIFEST.sha256`.

---

## 12. What is not yet verified

- Full-length (2×10^7-sample) training runs.
- A real Spot preemption and resume inside a study run.
- The P8/P9 loss terms (A3-L2SP, A3-PCT) and the WiSE-FT tool.
- Both pilot E1 jobs (Kaggle CPU notebook and Google Cloud job).
- The orchestrator's real loop on Google Cloud.
- The speed test ran with an earlier build of its job script and of the training patches, and the E2 checks on L4 with
  an earlier build of their job script; the evaluation programs they called are the registered ones. The smoke tests
  and the resume gate ran on the registered code package.

---

## 13. Deviations policy

- This registration is an OSF Open-Ended Registration, embargoed for 2 years, with the option to make it public
  earlier (for example when the study's paper is posted).
- Any change to anything fixed here is written as a dated deviation note before the affected step is run, stating what
  changes, why, and whether any study output had been seen. Every deviation note is registered on OSF as a linked,
  dated update before the affected step is run, and reported in the paper. A note written after any fine-tuned model
  has been evaluated cannot change a test, its order, α, a test set, a shot list or an outcome sentence; any analysis it
  introduces is labelled exploratory.
- Implementation changes that must leave results unchanged (for example a faster evaluation engine) are used only after
  they reproduce the frozen outputs on A0 bit for bit, and are registered as such.
- Nothing measured is dropped: what does not fit within the budget or the 95 % stop, any run that fails, and any check
  that is not done (such as the cross-venue check) is reported with its reason. Every training attempt stays in the
  ledger and is reported with its cause; failure counts are cleared only under the reset rule of Section 8.7.
- The registered verdicts come only from the tests of Section 5, in the order of Section 5.4, on the study venue; the
  outcome sentences are those of Section 7.
