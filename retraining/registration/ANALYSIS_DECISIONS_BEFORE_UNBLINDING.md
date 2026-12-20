# Analysis and reporting decisions taken before unblinding

Written 2026-12-07, while training runs were still in progress and before any evaluation output of any fine-tuned
model had been opened or summarised (all such outputs are sealed; see Section 8.11 of the registration,
https://osf.io/r4m7a/). Its SHA-256 is recorded in `orchestrator/ledger.jsonl` (a `note` row) on the day it was
written; later changes go in a new dated section below, never by editing this one. Line numbers refer to
`osf_registration/2026-12-05_preregistration/PREREGISTRATION.md`.

## 1. Readings of the registered text (no change of design)

1. **H1 statistic (L399-400).** The test is exactly what the frozen `eval_programs/hypotheses.py` computes. Tables
   also show the mean over all 600 groups and its bootstrap interval, each labelled with what it averages over.
2. **Outcome labels.** The outcome is the label returned by the frozen `hypotheses.outcome`. If no registered
   sentence fits a combination of test results (for example H1 not shown while H2a, H2c and H2b all hold), the paper
   states the label returned and adds one plain descriptive sentence listing which tests held; no new label is made.
3. **Tests the fixed sequence does not reach (L425-427, L589-592).** Their values (for example the upper limits of
   R1b) are reported as descriptive and marked "not tested: the sequence stopped before this test".
4. **Result-sentence prefix (L580-581).** "[x] %" is N divided by the number of training samples that NVIDIA's own
   paper states for the released model, with that source cited. If that paper gives no such number, the prefix
   states "N = 2×10^7 samples" without a percentage.
5. **Variants interval (L381).** Reported per seed (the registered unit) and, as descriptive, pooled over seeds
   1101-1103.
6. **Cross-venue standard deviation (L784-785).** The sample standard deviation (n − 1), matching t(3).
7. **Λ (L570).** The d = 9 lists of seeds 1101-1103; the ratio LER(d)/LER(d+2).
8. **Holm adjustments across noise points** that the frozen code also returns are not registered; they appear only in
   the per-seed supplementary file, never in the main text.
9. **E1 for the cross-venue check (L797-799).** E1 runs on CPU only, so it cannot be "re-evaluated on the other GPU
   type"; the check's E1 is reported from the CPU runs, and the paper says so.
10. **Sentence R5.** "the fine-tuned model" is the subject of the registered sentence.

## 2. Measurements without a frozen program (each reported as a deviation)

- **A3 vs A0+W on E1.** Computed with a small new program defined now, before any result: a set counts as fixed by
  A0+W when, at every p at which it is certified, A0's residual has at most one detection event (the fallback then
  decodes with PyMatching alone, whose correctness on these sets is part of their certificates). The program is
  checked first against the audit's recorded A0 figures; it is descriptive.
- **E3c pairs.** The registered pair program needs audit modules outside the registered code package and about 100
  GPU-hours, which the budget does not cover. Run only if Kaggle GPU quota remains after every other registered
  measurement; otherwise reported as "not done (budget)".
- **E6, certificates for new E3a failures (R4), correlated PyMatching on fine-tuned models, the fp32 secondary
  column.** Optional or alignment items (Section 6.7 allows dropping alignment items). Each is done only if time and
  budget remain after the registered tests; otherwise reported as not done, with the reason.

## 3. Unblinding

Registered tests are computed and looked at only after every training run of Sections 4-4.6 has ended and its
`verified` row exists, by `paper/retraining/make_retraining_tables.py` after the coordinator creates
`orchestrator/UNBLINDED.txt` (date, time, the ledger line count). Descriptive measurements may finish later; the
paper says which numbers came later.

## 4. Added 2026-12-11 (before unblinding)

Written while training runs were still in progress (24 of the 36 Google Cloud study runs verified) and before any
evaluation output of any fine-tuned model had been opened or summarised. Sections 1-3 above are unchanged.

1. **[x] of the result-sentence prefix (item 1.4; L580-581).** NVIDIA states the number in the model card of the
   released model: "Training Data Size: 6.3×10^9 synthetic examples (generated on-the-fly; not stored persistently)"
   (Hugging Face, nvidia/Ising-Decoder-SurfaceCode-1-Fast, the repository revision the paper cites; local copy
   `downloads/nvidia_weights/fast/README.md`, SHA-256
   8d4efcc271bf8b8420a7dbc0a07a3611f62c5f6b44d2c2ea68d4323a738b301a, line 186). Hence
   x = 2×10^7 / 6.3×10^9 = 0.32 %, printed as "about 0.3 %" and cited to the model card; it lies inside the
   registered range 0.1-1 %. Item 1.4 named "NVIDIA's own paper"; the model card is NVIDIA's own statement about the
   released model and is the source used. It is a fact about NVIDIA's training, not a result of this study.
   Supplied to the tables as `prefix_share_pct = {"value": "0.3", "source": <the above>}`.
2. **Assembly of the inputs of the tables (paper/retraining/README.md decision 7).** Done by
   `orchestrator/tools/assemble_inputs.py` (written today, tested on invented data only). Its rules, fixed now: one
   result per (model, list) pair and per task, and two candidates stop the assembly (nothing is chosen between them);
   every file is tied to its ledger row by SHA-256; each pair's list record must be identical to the record of the
   final A0 merge; an assembly with anything missing is marked incomplete and lists what is missing. These are
   bookkeeping rules and select no result.
3. **The other decisions listed in paper/retraining/README.md** (2, 3, 4, 5, 6 and 9) are items 1.2, 1.3, the first
   bullet of Section 2, the second and third bullets of Section 2 (5 and 6), and item 1.8 above. Nothing is changed.

## 5. Added 2026-12-11, later the same day (before unblinding)

Written while training runs were still in progress (26 of the 36 Google Cloud study runs verified) and before any
evaluation output of any fine-tuned model had been opened or summarised. Sections 1-4 above are unchanged.

1. **Exact wording of the source of item 4.1.** The model card gives the number on two lines: line 185 is the
   heading "**Training Data Size:**" and line 186 reads "* Other: 6.3×10^9 synthetic examples (generated
   on-the-fly; not stored persistently)". Item 4.1 quoted the two joined as one phrase. The number, the file, its
   SHA-256, the value x = 0.32 % and its printed form "about 0.3 %" are unchanged. The source is supplied to the
   tables from the text file `paper/retraining/prefix_share_source.txt`, so that no command line rewrites it.
2. **Assembly of the inputs of the tables (item 4.2), after an independent review of the tool.** The rules of item
   4.2 stand. Added, all of them bookkeeping rules that select no result:
   (a) every JSON output (E1, E3a, E3b, shift, singles) must come from a session built with the verified weights of
   its model, and an E1 merged from parts must carry those weights and name only parts recorded as done;
   (b) a result evaluated against an earlier A0 merge whose files can no longer be read stops the assembly, unless
   the evaluating machine itself recorded the list record and the A0 file it used;
   (c) a recorded output whose file is missing is listed as missing, also when the design did not require it, and
   a result recorded for a model of the design that is not a verified model stops the assembly;
   (d) the two ledgers are read once and the assembly is refused if either changes meanwhile; the SHA-256 it
   records is that of the evaluation ledger up to the assembly's own row;
   (e) the inputs file itself says whether the assembly is complete and lists what is missing, and it is installed
   as the default inputs of the tables only when every input of the registered tests is present;
   (f) the value of item 4.1 must be a plain number inside the registered range 0.1-1.
