# Inventory of the deposit

Written by `tools/make_inventory.py` from the files themselves; do not edit by hand. Each program is described by the first words of its own header, each rule or plan by its title and SHA-256, each stored run by what its folder holds. The guides `docs/MODULE_MAP.md`, `docs/RULES_AND_PLANS.md`, `results/README.md` and `docs/FIGURE_PROVENANCE.md` explain the main items; this is the complete list.

## Programs

### `src/` (audit code as it ran; 86 files)

| file | its own description |
|---|---|
| `src/_util.py` | small shared helpers for the researcher's own pipeline. Standard library + numpy only. NOT imported by reference_dump.py (that script is self-contained on purpose: it is the only one that touches NVIDIA's code). |
| `src/certify_interval.py` | R4.3 of PLAN_SESION_3.md (section 1): "decisions independent of rounding". A forward pass of the pre-decoder (the layer structure of model.py: 3-D convolutions 3x3x3, zero padding 1, bias, GELU in its tanh form between layers, nothing after the last) in ... |
| `src/circuit.py` | independent construction of the Stim memory circuit that NVIDIA's Ising-Decoding runner uses for the surface code (orientation XV = public "O1"), its detector error models, a detector layout, and two independent ways of turning a set of error mechanisms into ... |
| `src/compare_reference.py` | stop rules 1 and 2: the researcher's own pipeline against the dump written by reference_dump.py (NVIDIA's code). No PyTorch and no NVIDIA code are imported. STOP RULE 1, FINAL TEXT (REGLAS_DE_PARADA.md, block "Segundo cambio"). |
| `src/confirm_hits.py` | confirmation step 2 of PLAN_SESION_2.md section 2: the hits of search_multi.py through NVIDIA's own module, compared with my copy. |
| `src/encode.py` | detection events -> the pre-decoder's input tensor, and the meaning of the output voxels (orientation XV = public "O1" only). |
| `src/exact_matching.py` | R4.4 of PLAN_SESION_3.md (section 1), "outcome independent of the matcher's tie-breaking", and its analogue for the PyMatching side F_PM of section 4. |
| `src/f_core.py` | the numbers, the pins and the pure rules of MEASUREMENT F (PLAN_MEDIDA_F.md, SECOND TEXT of 2026-11-25, written after the independent reader's gate, reports/44, and before any shot of the measurement): sampled logical error rates of the Fast pipeline and of ... |
| `src/f_ledger.py` | the ledger of MEASUREMENT F (PLAN_MEDIDA_F.md section 3): "A ledger of its own (f_ledger.json): shots screened, double-precision passes, per p and basis, written before each block. |
| `src/f_measure.py` | MEASUREMENT F (PLAN_MEDIDA_F.md, second text of 2026-11-25, after the independent reader's gate, reports/44, and before any shot of the measurement): at d = T = 9, Fast model, bases X and Z, at p = 0.003, 0.002, 0.0015 and 0.001 in that order, on the SAME ... |
| `src/f_reeval.py` | MY COPY IN DOUBLE PRECISION for MEASUREMENT F (PLAN_MEDIDA_F.md section 2, "Then, in double precision with my copy (the one validated against the vendor's code by rule 1)"). Needs numpy, pymatching and stim (through pipeline.py and circuit.py); NO torch. |
| `src/f_stats.py` | the statistics of MEASUREMENT F (PLAN_MEDIDA_F.md section 4) and the sentences F.01 to F.05, applied mechanically. STANDARD LIBRARY ONLY (no scipy, no numpy, no mpmath): a reader can run it anywhere. |
| `src/f_summary.py` | F_SUMMARY.txt and f_results.json of MEASUREMENT F, made from the checkpoint (f_checkpoint.json) and the ledger (f_ledger.json) WHATEVER HAPPENED to the session. |
| `src/g_core.py` | the numbers, the pins and the pure rules of MEASUREMENT G (PLAN_MEDIDA_G.md, eighth text of 2026-11-27: the implementer's readings and the entries after the two readings of the code are in its section 7): a confirmation of the two sentences F.01 of ... |
| `src/g_dump.py` | how MEASUREMENT G runs NVIDIA's code (PLAN_MEDIDA_G.md section 2, "The configuration"), WITHOUT changing reference_dump.py and without changing any file of NVIDIA's code. CLOUD MACHINE ONLY. |
| `src/g_ledger.py` | the ledgers of MEASUREMENT G (PLAN_MEDIDA_G.md section 3): "Three ledgers of their own, one per run, not shared (g_ledger.json of each run): shots screened, double-precision passes, passes of NVIDIA's module (5 per row and basis, as the audit counts them), ... |
| `src/g_measure.py` | the measurement of ONE RUN of MEASUREMENT G (PLAN_MEDIDA_G.md): run G-A (orders 1 and 2: Fast model, d = 9, p = 0.0015 and 0.001), G-B (order 3: Fast, d = 11, p = 0.0015), G-C (order 4: Accurate, d = 9, p = 0.0015), or the technical test G-T (plan section 5: ... |
| `src/g_stats.py` | the statistics and the MECHANICAL decisions of MEASUREMENT G (PLAN_MEDIDA_G.md sections 2, 4 and 5). STANDARD LIBRARY ONLY. |
| `src/g_summary.py` | G_SUMMARY.txt and g_results.json of ONE RUN of MEASUREMENT G (G-A, G-B, G-C, or the technical test G-T), made from what the run left WHATEVER HAPPENED: the checkpoint of the measurement (g_checkpoint.json), the ledger (g_ledger.json), and what the vendor step ... |
| `src/g_vendor.py` | NVIDIA's rows of MEASUREMENT G (PLAN_MEDIDA_G.md section 2, "The vendor's outcome of a shot", "An order has the vendor's outcomes", "Checks that stop"): the file handed to NVIDIA's code for one order, and, after the dump, G's OWN comparison "from what the run ... |
| `src/inspect_weights_header.py` | read-only look at a .safetensors file: no third-party library, nothing executed from the file. Prints size, SHA-256, the metadata, and each tensor's name, dtype, shape and byte range; checks that the byte ranges tile the data section exactly. |
| `src/model.py` | the pre-decoder's forward pass in numpy (no PyTorch). Network (reports/01_runner_spec.md section 4; NVIDIA code/model/predecoder.py:250-314): a stack of 3-D convolutions, kernel 3x3x3, stride 1, zero padding 1 AT EVERY LAYER, with bias; between layers GELU in ... |
| `src/pipeline.py` | threshold, corrections, residual syndrome, PyMatching and logical outcome, for "pre-decoder + PyMatching" and for PyMatching alone (orientation XV only). |
| `src/rate_sums.py` | the sums of PLAN_SESION_3.md section 4 (rule 5, second condition), the grid, p* and the p^5 fit of the sampled logical error rate (information). numpy and the standard library only. |
| `src/reference_dump.py` | THE ONE SCRIPT THAT IMPORTS AND RUNS NVIDIA'S CODE. Run it on the cloud machine only, never on the laptop. |
| `src/rules_gate.py` | the session refuses to start until the author's yes is written in the rules. REGLAS_DE_PARADA.md, block "Segundo cambio" (the final text of stop rule 1), says: "ES UNA PROPUESTA: vale solo cuando el autor diga que si, y hasta entonces no se ejecuta nada. |
| `src/s3_common.py` | what the steps of session 3 share (PLAN_SESION_3.md): the plan's numbers, the inputs of session 2 (SHA-256 pinned, read and cross-checked, never trusted for a verdict), the circuits, mechanisms, matchers and exact-matching oracles per distance and basis, my ... |
| `src/s3_section4.py` | PLAN_SESION_3.md section 4 (rule 5, second condition), d = 9, T = 9, both bases, with its precision of 2026-11-19 (section 6): "at each grid value p a set counts on either side only if it is evaluated and certified at that p: the matchers and R4.4 are built ... |
| `src/s3_summary.py` | the end of session 3: R4.2 at d' (read from confirm_hits.py's summaries of the transferred hits), the verdicts of rule 5 exactly as PLAN_SESION_3.md states them, session3_summary.json and SESSION3_SUMMARY.txt (every count of the plan, every verdict, the ... |
| `src/s4_rule4.py` | rule 4 on the hits of session 4 (PLAN_SESION_4.md section 3, written 2026-11-20 before anything of session 4 ran): R4.3 and R4.4 on the hits that search4.py found in the Accurate model at d = 13, T = 13. |
| `src/s4_summary.py` | the end of session 4 (PLAN_SESION_4.md sections 3 and 4, written 2026-11-20 before anything of session 4 ran): R4.2 read from confirm_hits.py's summary, R4.3 and R4.4 from s4_rule4.py's results, the verdict per (hit, p), rule 5(a), the status of rule 3, ... |
| `src/s5a_ball.py` | A4 of PLAN_SESION_5.md (section 1): an INDEPENDENT re-evaluation of the pre-decoder in ball arithmetic, with Arb through python-flint (pinned 0.9.0). Independence (plan, A4). |
| `src/s5a_deposit.py` | A5 of PLAN_SESION_5.md (section 1): the verification script of the public deposit is run on the deposited data files, as a test of the script. |
| `src/s5a_distance.py` | A1 of PLAN_SESION_5.md (section 1): the fault distance of the circuits, and the runner that gives a command its own process with a wall-clock limit (used by A1 and, without the memory limit, by A5). |
| `src/s5a_inputs.py` | the inputs of PART A of session 5 (PLAN_SESION_5.md sections 0 and 1), pinned by SHA-256, and the certified sets of every model and distance in ONE internal format. |
| `src/s5a_radius.py` | A2 and A3 of PLAN_SESION_5.md (section 1): the matcher's guarantee W < W_min / 2, completed, and the recorded failures of PyMatching alone. No network is evaluated anywhere in this file. |
| `src/s5a_summary.py` | the summary of PART A of session 5: SESSION5A_SUMMARY.txt and session5a_summary.json, with every number that PLAN_SESION_5.md section 1 says is reported. |
| `src/s5b_core.py` | the numbers and the decision rules of PART B of session 5 of Idea A (PLAN_SESION_5.md sections 2-7, written 2026-11-21 and corrected twice the same day, before anything of it ran), as PURE functions: standard library only (no numpy, no stim, no torch), so ... |
| `src/s5b_rule4.py` | rule 4 on the hits of PART B of session 5 (PLAN_SESION_5.md section 4 and, for A2, the last sentence of section 1's A2; written 2026-11-21 before anything of it ran): R4.3 and R4.4 on the ONE list of hits that search5.py wrote at d' = 13, 17 and 21 (per ... |
| `src/s5b_summary.py` | the end of PART B of session 5 (PLAN_SESION_5.md sections 4 and 5, written 2026-11-21 before anything of it ran). |
| `src/s6_core.py` | the numbers and the decision rules of session 6 of Idea A (PLAN_SESION_6.md, third text of 2026-11-22, written before anything of the plan ran), as constants and PURE functions: the standard library only (no numpy, no stim, no torch), so that every rule here ... |
| `src/s6_families.py` | how the candidates of session 6 are PRODUCED (PLAN_SESION_6.md section 1, second text of 2026-11-22, written before anything of it ran). |
| `src/s6_ledger.py` | the ledger of rule 3 of the Fast model in session 6 (PLAN_SESION_6.md section 2 and section 7 d, third text of 2026-11-22, written before anything of it ran). |
| `src/s6_rule4.py` | rule 4 on the hits of session 6 (PLAN_SESION_6.md section 4, second text of 2026-11-22, written before anything of it ran): R4.3 and R4.4 on the ONE list that the search wrote at d' = 17 (per basis the first 128 hits by number of faults, then record). |
| `src/s6_search_step.py` | the steps of session 6 around its candidate machinery (PLAN_SESION_6.md sections 0, 3 and 7, third text of 2026-11-22, written before anything of it ran): the inputs of plan section 0, the port check of 100 inputs per basis, the whole search step ... |
| `src/s6_summary.py` | the end of session 6 (PLAN_SESION_6.md sections 4, 5 and 6, third text of 2026-11-22, written before anything of it ran). |
| `src/s7_core.py` | the numbers and the decision rules of session 7 of Idea A (PLAN_SESION_7.md, sixth text of 2026-11-25, written before anything of the plan ran), as constants and PURE functions: the standard library only (no numpy, no stim, no torch), so that every rule here ... |
| `src/s7_eval.py` | what part A of session 7 does with the real circuits and the network before rule 4 (PLAN_SESION_7.md sections 1 to 3, fourth text of 2026-11-25, written before anything of it ran). Nothing from NVIDIA is imported. |
| `src/s7_ledger.py` | the ledger of rule 3 of the Fast model in session 7 (PLAN_SESION_7.md section 3, sixth text of 2026-11-25, written before anything of it ran), on the principles of s6_ledger.py. |
| `src/s7_rule4.py` | rule 4 on the hits of session 7, part A (PLAN_SESION_7.md section 4, fourth text of 2026-11-25, written before anything of it ran): R4.3 and R4.4 "exactly as session 6 does them". |
| `src/s7_summary.py` | the summary and the exit code of each part of session 7 (PLAN_SESION_7.md sections 5 and 6, sixth text of 2026-11-25). |
| `src/scan_weight1.py` | exhaustive single-fault scan of "pre-decoder + PyMatching". "Decision" below has the meaning of stop rule 1 (REGLAS_DE_PARADA.md): an output voxel that changes the result of NVIDIA's program (encode.decision_voxel_mask; 2,097 per shot at d = 9). |
| `src/screen_torch.py` | the 32-bit screen of PLAN_SESION_4.md section 2 (written 2026-11-20, before anything of it ran): a port of MY copy of the network (src/model.py) to PyTorch, written from model.py's own definitions. |
| `src/search4.py` | the candidate machinery of session 4 of Idea A (PLAN_SESION_4.md sections 1 and 2, written 2026-11-20 and corrected the same day, before anything of it ran): the Accurate model's own bounded search at d = 13, T = 13, both bases, p = 0.006 and 0.003. |
| `src/search5.py` | the candidate machinery of PART B of session 5 of Idea A (PLAN_SESION_5.md sections 2 and 3, written 2026-11-21 and corrected twice the same day, before anything of it ran): the Fast model's search at ONE distance d' per invocation (d' = 13, then 17, then 21; ... |
| `src/search6.py` | the candidate machinery of session 6 of Idea A (PLAN_SESION_6.md sections 1, 3 and 7, third text of 2026-11-22, written before anything of it ran): the Fast model's search at ONE distance, d' = 17, T = 17, both bases, p = 0.006 and 0.003, among the subsets of ... |
| `src/search_multi.py` | the bounded search of session 2 of Idea A, exactly as PLAN_SESION_2.md fixes it (written 2026-11-17, before anything of it ran): sets of 2, 3 and 4 circuit faults on which "pre-decoder + PyMatching" fails while PyMatching alone succeeds. |
| `src/session3.py` | the session driver of PLAN_SESION_3.md (written 2026-11-18, before anything of it ran). |
| `src/session4.py` | the session driver of PLAN_SESION_4.md (written 2026-11-20, after the plan's corrections of the same day and before anything of session 4 ran). |
| `src/session5a.py` | the driver of PART A of session 5 (PLAN_SESION_5.md section 1; sections 0, 2 and 7 for what they say about part A). No graphics card. No new fault set is evaluated by either network: A4 and A5 re-evaluate sets that are already certified. |
| `src/session5b.py` | the session driver of PART B of session 5 (PLAN_SESION_5.md sections 2-7, written 2026-11-21 and corrected twice the same day, before anything of it ran). |
| `src/session6.py` | the session driver of session 6 of Idea A (PLAN_SESION_6.md, third text of 2026-11-22, written before anything of it ran). |
| `src/session7.py` | the driver of session 7 of Idea A (PLAN_SESION_7.md, sixth text of 2026-11-25, written before anything of it ran). |
| `src/st_reader.py` | reader for .safetensors files with no third-party library except numpy. File layout (safetensors format): bytes 0..7 unsigned 64-bit little-endian integer N = length of the JSON header bytes 8..8+N-1 UTF-8 JSON object. |
| `src/transfer.py` | the image of a case (a set of mechanisms of the undecomposed detector error model) in another circuit, at the level of CIRCUIT FAULTS, as PLAN_SESION_3.md fixes it: section 2 (transfer to d' = 11, 13, T = d'): "Each fault of the case is a circuit-level fault ... |
| `src/tests/run_all.py` | runs every self-check of the researcher's own pipeline. python src/tests/run_all.py (from anywhere; needs numpy, stim, pymatching) python src/tests/run_all.py --session3 (also the self-checks of session 3; they need mpmath too) python src/tests/run_all.py ... |
| `src/tests/test_certify_interval.py` | Self-checks of certify_interval.py (R4.3 of PLAN_SESION_3.md), with small synthetic networks and mpmath as the high-precision reference. Nothing from NVIDIA is used and no weight file is read. A few minutes at most. |
| `src/tests/test_circuit.py` | Self-checks of circuit.py: the complete d = 3, T = 3 circuits written out by hand from a reading of NVIDIA's builder, structural counts, and agreement of the two independent paths from error mechanisms to detection events (XOR of model symptoms vs fault ... |
| `src/tests/test_encode.py` | Self-checks of encode.py: the d = 3 table derived by hand from NVIDIA's source (reports/01_runner_spec.md section 2.3), agreement of the two derivations at every distance used, masks, and the encode / inverse round trip. |
| `src/tests/test_exact_matching.py` | Self-checks of exact_matching.py (R4.4 of PLAN_SESION_3.md and its analogue for F_PM), at d = 3 and d = 5, in well under a few minutes. Nothing from NVIDIA is used; no weight file is read. |
| `src/tests/test_integration.py` | End-to-end self-checks of compare_reference.py and scan_weight1.py at d = 3, in seconds. |
| `src/tests/test_measure_f.py` | the self-checks of MEASUREMENT F (PLAN_MEDIDA_F.md section 5: "Before the session is sent to the graphics card, its self-checks run on their own in a notebook without one, with a random network of the Fast architecture and small numbers of shots, and must ... |
| `src/tests/test_measure_g.py` | the self-checks of MEASUREMENT G (PLAN_MEDIDA_G.md section 5: "Before any run is sent, and AFTER the reading of the code, its self-checks run on their own in a notebook without a graphics card, with a random network and their own seeds, and must pass there; ... |
| `src/tests/test_model.py` | Self-checks of model.py: hand-computed convolutions, GELU values, rounding rules, a brute-force convolution written with plain loops, and loading a synthetic checkpoint. |
| `src/tests/test_pipeline.py` | Self-checks of pipeline.py: the residual formulas against a second implementation written with plain loops, hand cases, the threshold, and an end-to-end run with a synthetic network that never proposes a correction. |
| `src/tests/test_rules_gate.py` | Self-checks of rules_gate.py on synthetic rule texts. The one rule they check (the same rule is stated in rules_gate.py, in kaggle/PASOS_KAGGLE.md and in the notes, section 12.5): the session starts only when the LAST line of the "Segundo cambio" block is, ... |
| `src/tests/test_screen_torch.py` | Self-checks of screen_torch.py (session 4, PLAN_SESION_4.md section 2): the PyTorch port of my copy, on small synthetic networks with fp16 weights (as the published files), on the processor and, when PyTorch sees one, on the graphics card. |
| `src/tests/test_search4.py` | Self-checks of search4.py (session 4, PLAN_SESION_4.md sections 1-2) on small codes (d = 3, 5, 7) with small synthetic networks and the 32-bit port on the processor. Nothing from NVIDIA is used and no weight file is read. |
| `src/tests/test_search_multi.py` | Self-checks of search_multi.py and confirm_hits.py (session 2), at d = 3 and d = 5, with small synthetic networks. Nothing from NVIDIA is used and the session's weight files are not read. |
| `src/tests/test_session3.py` | Self-checks of the session-3 driver (session3.py, s3_common.py, transfer.py, rate_sums.py, s3_section4.py), at d = 3, 5 and 7 with small synthetic networks. Nothing from NVIDIA is used and no weight file is read. A few minutes at most on Kaggle. |
| `src/tests/test_session4.py` | Self-checks of the session-4 driver (session4.py, s4_rule4.py, s4_summary.py) and of the session-4 switches of reference_dump.py (--no-zero-row), confirm_hits.py (--no-zero-row, --no-emulation) and exact_matching.py (the event limit as an argument), on small ... |
| `src/tests/test_session5a.py` | Self-checks of PART A of session 5 (s5a_inputs.py, s5a_distance.py, s5a_radius.py, s5a_ball.py, s5a_deposit.py, session5a.py, s5a_summary.py). |
| `src/tests/test_session5b.py` | the self-checks of PART B of session 5 (PLAN_SESION_5.md sections 2-7). They run on Kaggle in step 01 of vm/run_session5b.sh, after every self-check of sessions 1-4 (tests/run_all.py --session3 --session4, which is unchanged and does not list this file): ... |
| `src/tests/test_session6.py` | the self-checks of session 6 (PLAN_SESION_6.md, third text of 2026-11-22). They run on Kaggle in step 01 of vm/run_session6.sh, after the self-checks of sessions 1-5 (tests/run_all.py --session3 --session4 and tests/test_session5b.py, both unchanged), and ... |
| `src/tests/test_session7.py` | the self-checks of session 7 of Idea A (PLAN_SESION_7.md, sixth text of 2026-11-25), with their own runner (tests/run_all.py is unchanged and does not list this file). |
| `src/tests/test_st_reader.py` | Self-checks of st_reader.py on synthetic files written here by hand (struct + json). |

### `src_pairs_d9/` (code of the separate study of all pairs at d = 9; 6 files)

| file | its own description |
|---|---|
| `src_pairs_d9/pq_core.py` | the PURE core of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (written 2026-11-28, before this code): every unordered pair of distinct mechanisms of each basis at d = T = 9, Fast model, p = 0.006 and 0.003. |
| `src_pairs_d9/pq_dual.py` | launcher of amendment 1 (PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md, decided by the author on 2026-11-28): both graphics cards from run 2 on. |
| `src_pairs_d9/pq_run.py` | the driver of the separate study PLAN_ESTUDIO_PAREJAS_D9.md on a graphics card (Kaggle): every pair of mechanisms of each basis at d = T = 9, Fast model, screened once at p = 0.006 and 0.003; re-evaluation in double precision of the screen's failing pairs, of ... |
| `src_pairs_d9/tests/test_pq_core.py` | Pure tests of pq_core.py (PLAN_ESTUDIO_PAREJAS_D9.md): ordering, indexing, block boundaries, resume, the hash sample, the ledger and the verdict. No network, no circuit, no matcher, no simulation. python -I -B src/tests/test_pq_core.py |
| `src_pairs_d9/tests/test_pq_dual.py` | Pure tests of amendment 1 (two cards): the split, the merge of states and ledgers, the cross-check, resume after a cut of one or both workers, a failing worker stopping the run. |
| `src_pairs_d9/tests/test_pq_run_mock.py` | Pure tests of pq_run.py's bookkeeping with FAKE modules in place of the network, the circuits and the matcher (no network is evaluated, nothing is simulated or decoded): the whole loop on a small fake model of 30 and 29 mechanisms in blocks of 100 pairs -- ... |

### `vm/` (the ordered steps of each session (shell); 13 files)

| file | its own description |
|---|---|
| `vm/collect_small_results.py` | gather the SMALL results of a session into one folder, apart from the large outputs, so that only that folder has to be downloaded. |
| `vm/run_measure_f.sh` | the ordered steps of MEASUREMENT F (PLAN_MEDIDA_F.md, second text of 2026-11-25, after the independent reader's gate, reports/44, and before any shot of the measurement): sampled logical error rates of the Fast pipeline and of PyMatching alone on the same ... |
| `vm/run_measure_g.sh` | the ordered steps of ONE RUN of MEASUREMENT G (PLAN_MEDIDA_G.md): a confirmation of the two sentences F.01 of measurement F (run G-A: orders 1 and 2), one prediction at a second distance (run G-B: order 3), the same comparison for the second model (run G-C: ... |
| `vm/run_session1.sh` | the ordered steps of the FIRST session of "Idea A". CLOUD MACHINE ONLY. Run vm/setup.sh first. |
| `vm/run_session2.sh` | the ordered steps of the SECOND session of "Idea A" (PLAN_SESION_2.md). CLOUD MACHINE ONLY. Run vm/setup.sh first with IDEA_A_SETUP_PART=base (our own packages only; NVIDIA's repository is NOT cloned). |
| `vm/run_session3.sh` | the ordered steps of the THIRD session of "Idea A" (PLAN_SESION_3.md, written 2026-11-18 before anything of it ran). CLOUD MACHINE ONLY. Run vm/setup.sh first with IDEA_A_SETUP_PART=base (our own packages only; NVIDIA's repository is NOT cloned). |
| `vm/run_session4.sh` | the ordered steps of the FOURTH session of "Idea A" (PLAN_SESION_4.md, written 2026-11-20 and corrected the same day, before anything of it ran). CLOUD MACHINE ONLY (the private Kaggle notebook). |
| `vm/run_session5a.sh` | the ordered steps of PART A of the FIFTH session of "Idea A" (PLAN_SESION_5.md section 1, as it stands after the last entry of its section 9). CLOUD MACHINE ONLY (the private Kaggle notebook WITHOUT graphics card). |
| `vm/run_session5b.sh` | the ordered steps of PART B of the FIFTH session of "Idea A" (PLAN_SESION_5.md sections 2-7, written 2026-11-21 and corrected twice the same day, before anything of it ran). CLOUD MACHINE ONLY (the private Kaggle notebook ideaa-session-5b, one Tesla T4). |
| `vm/run_session6.sh` | the ordered steps of the SIXTH session of "Idea A" (PLAN_SESION_6.md, third text of 2026-11-22, written before any code of the session was written or run). CLOUD MACHINE ONLY (the private Kaggle notebook ideaa-session-6, one Tesla T4). |
| `vm/run_session7a.sh` | the ordered steps of PART A of the SEVENTH session of "Idea A" (PLAN_SESION_7.md, sixth text of 2026-11-25, written before any code of the session ran). CLOUD MACHINE ONLY (the private Kaggle notebook ideaa-session-7a, WITHOUT a graphics card). |
| `vm/run_session7b.sh` | the ordered steps of PART B of the SEVENTH session of "Idea A" (PLAN_SESION_7.md, sixth text of 2026-11-25, section 4: "Part B (graphics card), only if part A leaves at least one hit with the two proofs"). |
| `vm/setup.sh` | prepare the cloud machine for "Idea A", session 1. CLOUD MACHINE ONLY. Never run on the laptop. |

### `notebooks/` (entry files of the hosted notebooks; 25 files)

| file | its own description |
|---|---|
| `notebooks/ideaA_measure_f.py` | entry file of the PRIVATE Kaggle notebook that runs MEASUREMENT F of "Idea A" (PLAN_MEDIDA_F.md, second text: at d = T = 9, Fast model, bases X and Z, p = 0.003, 0.002, 0.0015 and 0.001, the logical errors of the pipeline and of PyMatching alone on the same ... |
| `notebooks/ideaA_measure_g_a.py` | Entry file of the PRIVATE Kaggle notebook of ONE RUN of MEASUREMENT G of "Idea A" (PLAN_MEDIDA_G.md). The four notebooks (G-T, the technical test; G-A; G-B; G-C) have the same entry file except for the line RUN below. |
| `notebooks/ideaA_measure_g_b.py` | Entry file of the PRIVATE Kaggle notebook of ONE RUN of MEASUREMENT G of "Idea A" (PLAN_MEDIDA_G.md). The four notebooks (G-T, the technical test; G-A; G-B; G-C) have the same entry file except for the line RUN below. |
| `notebooks/ideaA_measure_g_c.py` | Entry file of the PRIVATE Kaggle notebook of ONE RUN of MEASUREMENT G of "Idea A" (PLAN_MEDIDA_G.md). The four notebooks (G-T, the technical test; G-A; G-B; G-C) have the same entry file except for the line RUN below. |
| `notebooks/ideaA_measure_g_t.py` | Entry file of the PRIVATE Kaggle notebook of ONE RUN of MEASUREMENT G of "Idea A" (PLAN_MEDIDA_G.md). The four notebooks (G-T, the technical test; G-A; G-B; G-C) have the same entry file except for the line RUN below. |
| `notebooks/ideaA_pairs_d9_run2.py` | entry file of a PRIVATE Kaggle notebook of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (every pair of mechanisms at d = 9, Fast model). NOT a stage of the audit. |
| `notebooks/ideaA_pairs_d9_run3.py` | entry file of a PRIVATE Kaggle notebook of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (every pair of mechanisms at d = 9, Fast model). NOT a stage of the audit. |
| `notebooks/ideaA_pairs_d9_run4.py` | entry file of a PRIVATE Kaggle notebook of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (every pair of mechanisms at d = 9, Fast model). NOT a stage of the audit. |
| `notebooks/ideaA_pairs_d9_timing.py` | entry file of a PRIVATE Kaggle notebook of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (every pair of mechanisms at d = 9, Fast model). NOT a stage of the audit. |
| `notebooks/ideaA_session1.py` | entry file of the PRIVATE Kaggle notebook that runs session 1 of "Idea A". It holds no secret, no token and no password, and it downloads no weight file. |
| `notebooks/ideaA_session2.py` | entry file of the PRIVATE Kaggle notebook that runs session 2 of "Idea A" (PLAN_SESION_2.md: the bounded search with 2 to 4 faults in the Fast model at d = 9). It holds no secret, no token and no password, and it downloads no weight file. |
| `notebooks/ideaA_session3.py` | entry file of the PRIVATE Kaggle notebook that runs session 3 of "Idea A" (PLAN_SESION_3.md: rule 4 for the 490 hits of session 2; the transfer to d = 11 and 13 and the Accurate model at d = 13; the rate comparison of rule 5(b)). |
| `notebooks/ideaA_session4.py` | entry file of the PRIVATE Kaggle notebook that runs session 4 of "Idea A" (PLAN_SESION_4.md: the Accurate model's own search at d = 13, T = 13; rule 4 on its hits; rule 5(a)). It holds no secret, no token and no password, and it downloads no weight file. |
| `notebooks/ideaA_session5a.py` | entry file of the PRIVATE Kaggle notebook that runs PART A of session 5 of "Idea A" (PLAN_SESION_5.md section 1: the fault distance of the circuits, the matcher's guarantee completed, the recorded failures of PyMatching alone, an independent re-evaluation in ... |
| `notebooks/ideaA_session5b.py` | entry file of the PRIVATE Kaggle notebook that runs PART B of session 5 of "Idea A" (PLAN_SESION_5.md sections 2-7: the Fast model's search at d' = 13, 17 and 21; rule 4 on the hits of its list). |
| `notebooks/ideaA_session6.py` | entry file of the PRIVATE Kaggle notebook that runs session 6 of "Idea A" (PLAN_SESION_6.md: the Fast model at d' = 17, sets of five to eight faults on one minimum-weight logical path per basis; rule 4 on the hits of its list). |
| `notebooks/ideaA_session7a.py` | entry file of the PRIVATE Kaggle notebook that runs PART A of session 7 of "Idea A" (PLAN_SESION_7.md: the Fast model at d = T = 21; a fixed list of 148 fault sets, each with the outcome predicted for it; R4.3 and R4.4 on the hits). NO graphics card. |
| `notebooks/ideaA_session7b.py` | entry file of the PRIVATE Kaggle notebook that runs PART B of session 7 of "Idea A" (PLAN_SESION_7.md section 4: NVIDIA's code, unmodified, at the pinned commit, on the hits of part A that satisfy the two proofs, at d = 21 and p = 0.006 ONLY). |
| `notebooks/mechanism_c.py` | analysis C (PLAN_ANALISIS_C.md): what the Fast pre-decoder DID on the candidates that sessions 5B and 6 already evaluated and that are subsets of the one minimum-weight logical path per basis ("path 1"). |
| `notebooks/mechanism_c7.py` | analysis C applied to the stored outputs of session 7, part A (PLAN_ANALISIS_C.md, note of 2026-11-26). Decided AFTER the result of part A was seen. |
| `notebooks/selfcheck_5b.py` | runs ONLY the self-checks of part B of session 5 (src/tests/test_session5b.py) on a Kaggle machine WITHOUT a graphics card, with the packages the session installs, to see them pass before part B is sent again to the queue of the graphics cards (its first push ... |
| `notebooks/selfcheck_6.py` | runs ONLY the self-checks of session 6 (src/tests/test_session6.py) and those of session 5, part B (src/tests/test_session5b.py, unchanged) on a Kaggle machine WITHOUT a graphics card, with the packages the session installs, to see them pass BEFORE session 6 ... |
| `notebooks/selfcheck_7.py` | runs ONLY the self-checks of session 7 (src/tests/test_session7.py --all) and those of session 6 (src/tests/test_session6.py, unchanged: they exercise the modules of rule 4 that session 7 calls as they are) on a Kaggle machine WITHOUT a graphics card, with ... |
| `notebooks/selfcheck_f.py` | runs ONLY the self-checks of MEASUREMENT F (src/tests/test_measure_f.py) and those of the modules it stands on (src/tests/run_all.py with their names) on a Kaggle machine WITHOUT a graphics card, with the packages the session installs, to see them pass BEFORE ... |
| `notebooks/selfcheck_g.py` | runs ONLY the self-checks of MEASUREMENT G on a Kaggle machine WITHOUT a graphics card, with the packages a run installs, to see them pass BEFORE anything of G is sent to a graphics card (PLAN_MEDIDA_G.md section 5: "Before any run is sent, and AFTER the ... |

### `examples/` (small programs: one test case step by step, a decoder on all of them; 3 files)

| file | its own description |
|---|---|
| `examples/my_decoder.py` | template of a decoder for examples/test_your_decoder.py. Copy it and edit it: python -B examples/test_your_decoder.py --decoder examples/my_decoder.py As it stands it is a pre-decoder that corrects nothing, followed by PyMatching, so it gives the answers of ... |
| `examples/one_test_case.py` | one certified test case, step by step. pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0 python -B examples/one_test_case.py # the three-fault set of the paper's Fig. |
| `examples/test_your_decoder.py` | run a decoder on the certified test cases. pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0 python -B examples/test_your_decoder.py # PyMatching alone: right on every set python -B examples/test_your_decoder.py --decoder recorded-pipeline # the ... |

### `tools/` (tools of this deposit; 8 files)

| file | its own description |
|---|---|
| `tools/assemble_release.py` | how the deposit tree was assembled from the author's working folder. NOTE ON THE DEPOSITED TREE (added when the deposit was closed). This script wrote the audit part of the tree. |
| `tools/assemble_study.py` | the part of the deposit that holds the registered fine-tuning study: OUT/retraining/. python -I -B tools/assemble_study.py SRC OUT --account-name NAME --private-words FILE plan only: reads, hashes, writes nothing ... |
| `tools/build_data.py` | writes data/ from the stored session results in results/. Standard library only. python -I -B tools/build_data.py # rewrite data/ python -I -B tools/build_data.py --check # rebuild in memory and compare with data/ byte for byte Nothing is simulated, decoded ... |
| `tools/large_results.py` | the six stored result files that are too large to keep as plain files in the Git repository. Standard library only; no network. |
| `tools/make_figure_previews.py` | writes the PNG previews of the figures of the main text that README.md shows (docs/img/fig1.png ...), by cutting each figure out of the compiled PDF of the paper. |
| `tools/make_inventory.py` | writes docs/INVENTORY.md: one line for every program, rule or plan, stored run, figure source and reference report of this deposit, taken from the files themselves (the first sentence of a program's own description, the title of a plan and its SHA-256, the ... |
| `tools/make_manifest.py` | writes the three lists of digests of the deposit. Standard library only. python -I -B tools/make_manifest.py rules/SHA256SUMS the rules and the plans (computed from the files of rules/, never typed by hand) results/LARGE_FILES.tsv the stored result files of ... |
| `tools/rebuild_study_tables.py` | writes the tables of the fine-tuning study again from the deposited files alone, and compares them with the deposited tables. |

### `verify/` (the verification script; 2 files)

| file | its own description |
|---|---|
| `verify/verify.py` | checks the deposit at three levels. Python 3.11 or later. python verify/verify.py --level {0,1,2} [--data DIR] [--weights-fast PATH] [--weights-accurate PATH] [--only-model fast/accurate] [--sample-accurate N --seed S] --report REPORT.json python -I -B ... |
| `verify/verify_study.py` | checks the part of the deposit that holds the registered fine-tuning study (retraining/) against its registration. It needs Python only and reads nothing outside the deposit. |

### `tests/` (tests; 4 files)

| file | its own description |
|---|---|
| `tests/test_level0.py` | Tests of level 0 of verify/verify.py. Standard library only (unittest); about half a minute. |
| `tests/test_rebuild_study_tables.py` | Tests of tools/rebuild_study_tables.py on a small invented deposit (no file of the project is read). |
| `tests/test_rule_k1.py` | Tests of rule K1 of tools/assemble_release.py: the name of a Kaggle account replaced by one word in every text file of a folder. Standard library only (unittest); a second. |
| `tests/test_study.py` | Tests of tools/assemble_study.py and verify/verify_study.py on a small invented working folder (no file of the project is read). |

### `paper/data/` (programs that write the paper's number files; 9 files)

| file | its own description |
|---|---|
| `paper/data/make_measure_f_numbers.py` | the numbers of measurement F (PLAN_MEDIDA_F.md), counted again from the blocks stored in f_results.json and compared with the run's own totals, tests and intervals. |
| `paper/data/make_measure_g_numbers.py` | The numbers of measurement G for the paper, from the small results of each run (g_results.json), with independent re-checks: the counts of the closed blocks add up to the order's counts; the exact two-sided sign test is recomputed from n10 and n01 with ... |
| `paper/data/make_numbers.py` | paper/data/numbers_for_text.md, floor.csv, pm_sampled.csv and the per-set CSV files, from STORED results only. Standard library only; no simulation, no network pass, no decoder. |
| `paper/data/make_session5a_numbers.py` | the numbers of part A of session 5 that the paper quotes, read from the session's own result files (nothing is recomputed here except tallies of the per-set rows, which are compared with the session's own table). |
| `paper/data/make_session5b_numbers.py` | the numbers of part B of session 5 that the paper quotes, read from the session's own result files. |
| `paper/data/make_session6_numbers.py` | the numbers of session 6 that the paper quotes, counted again from the session's raw result files (the table of every candidate, the hits, the list, the three certificates, the ledger) and compared with the session's own summary. |
| `paper/data/make_session7a_numbers.py` | the numbers of session 7, part A, counted again from its raw result files and compared with its own summary. No network, circuit or matching is evaluated here. |
| `paper/data/make_session7b_numbers.py` | session 7, part B (NVIDIA's unmodified code on the failing sets of d = 21, at p = 0.006), counted again from its raw files and joined with the hits of part A. Nothing is evaluated here. |
| `paper/data/make_tab_three.py` | paper/tables/tab_three.tex and paper/data/tab_three.csv from STORED results only. Standard library only; no simulation, no network, no decoder. |

## Rules and plans (`rules/`, 15 files)

| file | title | SHA-256 of the file | in `rules/SHA256SUMS` |
|---|---|---|---|
| `rules/PLAN_ANALISIS_C.md` | Plan of analysis C: what the pre-decoder did on the candidates already evaluated | `ae608a0ac759350004478727b06f7b44e951adeba5fdbffbd00b99c86ff83e23` | same |
| `rules/PLAN_ESTUDIO_PAREJAS_D9.md` | Plan of a separate study: every pair of mechanisms at d = 9 (Fast model) | `e0b713bf2db563de1df56429123fafd0671dee76faea522c712206ab28554788` | same |
| `rules/PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md` | Amendment 1 to PLAN_ESTUDIO_PAREJAS_D9.md: both graphics cards from run 2 on | `665535cf72fd52a8686b992a06e9f9be9205e76c289da08ee13e2fd9bdebba8e` | same |
| `rules/PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_2.md` | Exhaustive pairs at d = 9 — amendment 2 (2026-11-28, written before any run that uses it) | `70a8267fdce0ca1d7aa532a2b2d0bf96386fc8beaafcfe76f67888959f9eb2b5` | same |
| `rules/PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md` | Amendment 3 to PLAN_ESTUDIO_PAREJAS_D9.md: the two-card run is the first full run; the cross-check reference | `07787ca406446dd0c53b8fc9e45dc584c495ab5039c9a3bca491052ef153d380` | same |
| `rules/PLAN_MEDIDA_F.md` | Plan of measurement F: sampled logical error rates of the pipeline and of the matcher at lower p | `1ddfaa0d46b376f8a5d98c1fc4a55d21f8e9ee561fcb7e3cd1b4fd4890192a03` | same |
| `rules/PLAN_MEDIDA_G.md` | Plan of measurement G: a confirmation of the two sentences F.01 of measurement F, one prediction at a second distance, and the same comparison for the second model | `2f2e7074dc8843084355978d5f2a7900e11001a5f7dcbd7c762207154a208d02` | same |
| `rules/PLAN_SESION_2.md` | Idea A (P6): plan of session 2, written 2026-11-17 BEFORE anything of it is run | `46ba6131db1e22329b71c3f4fe0190c0a1ceb7b195b16b1aa4007518a76d736c` | same |
| `rules/PLAN_SESION_3.md` | Idea A (P6): plan of session 3, written 2026-11-18 BEFORE anything of it is run | `26a42827b37f1e2b567437a1e4d1205e5dd7c252a10231760fb217e38e68d6fb` | same |
| `rules/PLAN_SESION_4.md` | Idea A (P6): plan of session 4, written 2026-11-20 BEFORE anything of it is written or run | `0ef808920f5d2e307fedbc7c8e38d9a4b3ce55e2554a10010ccd63655e786305` | same |
| `rules/PLAN_SESION_5.md` | Idea A (P6): plan of session 5, written 2026-11-21 BEFORE anything of it is written or run | `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5` | same |
| `rules/PLAN_SESION_6.md` | Plan of session 6: failing sets of five to eight faults of the Fast model at d = 17 | `e04c20057b0499c3351efa42045316a8ced31b2cb1abbcb8bdb2b96d59b4a2d6` | same |
| `rules/PLAN_SESION_7.md` | Plan of session 7: a prediction made at d = 17, tested at d = 21 (Fast model) | `a295bb3e406f9fc7173ba363591e71b8500560e17c02cc50c369a0080745d1ac` | same |
| `rules/PLAN_VERIFICACION_NIVEL2.md` | PLAN_VERIFICACION_NIVEL2 — level 2 of the deposit's verification script on the sets of stages 4 to 6 | `f5f046e1b93e8b0b4ca215064cdda8d544ec6c4dff6e9d4dc391d0f2d6bfd508` | same |
| `rules/REGLAS_DE_PARADA.md` | Idea A: prueba sobre los correctores de errores de NVIDIA. Reglas escritas antes de empezar | `e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a` | same |

## Stored runs (`results/resultados/`, 42 folders)

| folder | files | size | top level |
|---|---|---|---|
| `2026-11-17_154931` | 65 | 1.3 MB | `ideaA_results_small` |
| `2026-11-18_144215_sesion2` | 47 | 2.7 MB | `ideaA_results_small` |
| `2026-11-19_204218_sesion3` | 32 | 291.9 kB | `ideaA_results_small` |
| `2026-11-19_211645_sesion3` | 65 | 8.7 MB | `ideaA_results_small` |
| `2026-11-20_182753_sesion4` | 62 | 73.7 MB | `ideaA_results_small` |
| `2026-11-20_183039_sesion4_previa` | 3 | 1.6 kB | `ideaA_session4_prior` |
| `2026-11-20_225137_sesion4` | 77 | 84.3 MB | `ideaA_results_small` |
| `2026-11-21_122622_sesion5a` | 25 | 183.2 kB | `ideaA_results_small` |
| `2026-11-21_124207_sesion5a` | 40 | 2.0 MB | `ideaA_results_small` |
| `2026-11-21_160601_sesion5b` | 35 | 846.4 kB | `ideaA_results_small` |
| `2026-11-21_162024_comprobacion_parteB` | 5 | 245.6 kB | `SELFCHECK_RESULT.txt`, `ideaa-s5b-selfcheck.log`, `selfcheck_5b.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-21_163600_comprobacion2_parteB` | 5 | 247.8 kB | `SELFCHECK_RESULT.txt`, `ideaa-s5b-selfcheck.log`, `selfcheck_5b.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-21_175034_sesion5a` | 100 | 10.4 MB | `ideaA_results_small` |
| `2026-11-21_233515_sesion5b` | 103 | 8.0 MB | `ideaA_results_small` |
| `2026-11-22_195518_sesion6_pruebas` | 6 | 838.1 kB | `SELFCHECK_RESULT.txt`, `ideaa-s6-selfcheck.log`, `selfcheck_5b.log`, `selfcheck_6.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-25_154101_sesion6_pruebas2` | 6 | 892.3 kB | `SELFCHECK_RESULT.txt`, `ideaa-s6-selfcheck.log`, `selfcheck_5b.log`, `selfcheck_6.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-25_174319_sesion6` | 77 | 13.0 MB | `ideaA_results_small` |
| `2026-11-25_193800_analisis_c` | 8 | 5.1 MB | `MECHANISM_C_STATUS.txt`, `ideaa-c-mechanism.log`, `mechanism_c` |
| `2026-11-25_195109_analisis_c_v2` | 14 | 9.3 MB | `MECHANISM_C_STATUS.txt`, `ideaa-c-mechanism.log`, `mechanism_c` |
| `2026-11-25_205947_sesion7_pruebas` | 6 | 680.6 kB | `SELFCHECK_RESULT.txt`, `ideaa-s7-selfcheck.log`, `selfcheck_6.log`, `selfcheck_7.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-25_210607_medida_f_pruebas` | 5 | 244.2 kB | `SELFCHECK_RESULT.txt`, `ideaa-f-selfcheck.log`, `selfcheck_base.log`, `selfcheck_f.log`, `selfcheck_setup.log` |
| `2026-11-25_215540_medida_f_pruebas2` | 5 | 424.2 kB | `SELFCHECK_RESULT.txt`, `ideaa-f-selfcheck.log`, `selfcheck_base.log`, `selfcheck_f.log`, `selfcheck_setup.log` |
| `2026-11-25_215540_sesion7_pruebas2` | 6 | 681.9 kB | `SELFCHECK_RESULT.txt`, `ideaa-s7-selfcheck.log`, `selfcheck_6.log`, `selfcheck_7.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-25_223823_medida_f_pruebas3` | 5 | 1.3 MB | `SELFCHECK_RESULT.txt`, `ideaa-f-selfcheck.log`, `selfcheck_base.log`, `selfcheck_f.log`, `selfcheck_setup.log` |
| `2026-11-25_223823_sesion7_pruebas3` | 6 | 681.8 kB | `SELFCHECK_RESULT.txt`, `ideaa-s7-selfcheck.log`, `selfcheck_6.log`, `selfcheck_7.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-26_043712_sesion7a` | 49 | 3.7 MB | `ideaA_results_small` |
| `2026-11-26_045500_analisis_c7` | 5 | 48.5 kB | `MECHANISM_C7_STATUS.txt`, `ideaa-c7-mechanism.log`, `mechanism_c7` |
| `2026-11-26_051500_sesion7a_prior` | 10 | 2.6 MB | `ideaA_session7_prior` |
| `2026-11-26_145359_medidaF` | 43 | 5.2 MB | `ideaA_results_small` |
| `2026-11-26_150713_sesion7_pruebas4` | 6 | 681.9 kB | `SELFCHECK_RESULT.txt`, `ideaa-s7-selfcheck.log`, `selfcheck_6.log`, `selfcheck_7.log`, `selfcheck_gmpy2.log`, `selfcheck_setup.log` |
| `2026-11-26_152851_sesion7b` | 54 | 1.3 MB | `ideaA_results_small` |
| `2026-11-27_111158_medidaG_pruebas` | 7 | 1.4 MB | `SELFCHECK_RESULT.txt`, `ideaa-g-selfcheck.log`, `selfcheck_base.log`, `selfcheck_f.log`, `selfcheck_g.log`, `selfcheck_g_quick.log`, `selfcheck_setup.log` |
| `2026-11-27_114241_medidaG_t` | 83 | 1.2 MB | `ideaA_results_small` |
| `2026-11-27_182404_medidaG_a` | 71 | 2.9 MB | `ideaA_results_small` |
| `2026-11-27_222329_medidaG_b` | 61 | 1.5 MB | `ideaA_results_small` |
| `2026-11-28_034748_medidaG_c` | 64 | 1.3 MB | `ideaA_results_small` |
| `2026-11-28_pairs_d9_timing` | 126 | 4.3 MB | `ideaA_code`, `ideaA_work`, `pairs_out`, `pairs_small` |
| `2026-11-29_014331_pairs_d9_run2` | 8 | 5.6 kB | `pairs_out`, `pairs_small` |
| `2026-11-29_101434_pairs_d9_run3` | 5 | 4.2 kB | `pairs_out` |
| `2026-11-29_133615_pairs_d9_run4` | 7 | 4.4 kB | `pairs_out` |
| `2026-11-29_pairs_d9_run2_small` | 1 | 664 B | `pairs_out` |
| `2026-11-29_pairs_d9_run4_small` | 18 | 1.1 MB | `pairs_out` |

## Figure and table sources read by `paper/main.tex` or `paper/supplement_record.tex` (9)

| source | its own first comment |
|---|---|
| `paper/figs/figstyle.tex` | (no comment) |
| `paper/figs/fig_pipeline.tex` | (no comment) |
| `paper/figs/fig_sizes.tex` | (no comment) |
| `paper/figs/fig_case3d.tex` | (no comment) |
| `paper/figs/fig_mechanism.tex` | (no comment) |
| `paper/figs/fig_floor.tex` | (no comment) |
| `paper/figs/fig_pathfrac.tex` | (no comment) |
| `paper/tables/tab_three.tex` | (no comment) |
| `paper/figs/fig_rates.tex` | (no comment) |

In `paper/figs/` and read by neither document: `fig_case_params.tex`.

## Reference reports of the verification script (`verify/reference_reports/`, 11 files)

| file | size |
|---|---|
| `level0_2026-11-21.json` | 19.6 kB |
| `level0_2026-11-28.json` | 48.9 kB |
| `level0_2026-12-20.json` | 92.6 kB |
| `level0_clone_2026-11-21.json` | 20.6 kB |
| `level0_clone_2026-12-20.json` | 93.4 kB |
| `level1_stages_2026-11-28.json` | 420.6 kB |
| `level1_stages_fault_injection_2026-11-28.json` | 421.6 kB |
| `level1_stages_summary_2026-11-28.txt` | 1.2 kB |
| `level2_stages_2026-11-28.json` | 426.9 kB |
| `level2_stages_ledger_2026-11-28.json` | 1.0 kB |
| `level2_stages_summary_2026-11-28.txt` | 1.1 kB |
