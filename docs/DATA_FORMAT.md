# The data files

`data/` is written by `tools/build_data.py` from the stored results in `results/`, and by nothing else:
every value is copied from a result file, and each data file names its sources with their SHA-256
(`sources`). `verify/verify.py --level 0` rebuilds the files and compares them byte for byte.
`data/MANIFEST.sha256` lists the SHA-256 of every file of `data/`.

| file | what |
|---|---|
| `certified_fast_d9.json` | the 490 failing sets of the Fast pipeline at d = 9: all certified at one value of p at least, 480 at both |
| `certified_fast_d11.json` | the 11 certified sets at d = 11 (images of sets of d = 9) |
| `certified_fast_d13.json` | the 1 certified set at d = 13 (an image) |
| `certified_accurate_d13.json` | the 584 certified failing sets of the Accurate pipeline at d = 13 |
| `uncertified_accurate_d13.csv` | the other 21,441 failing sets of the Accurate pipeline, with their status |
| `two_proofs_only_fast_d9_time_translations.json` | the 38 translations in time of sets of d = 9 that are valid fault sets; 25 enter the floor |
| `transferred_images.csv` | the 48 images at d = 11 and 13, and what each pipeline did on each |
| `floor_fast_d9.csv` | the proved floor on the logical error probability (paper, Supplemental Material, "A proved floor on the logical error probability") on its 61 grid values |
| `sessions.json` | one entry per run of the validation and of stages 1 to 3 (sessions 1 to 4): status, digests, versions, the counts that the paper quotes; see below for the later stages |
| `ledgers.json` | the candidate ledgers of rule 3 up to the end of stage 3; see below for the later stages |
| `pairs_d9_study.json` | the study of all pairs of faults of the Fast model at d = 9: 141,562,404 pairs evaluated at both p, none a failing set |
| `certified_fast_d13_search.json` | stage 4 (session 5B): the 184 failing sets of the search at d = 13, all certified at p = 0.006, 172 at both p |
| `certified_fast_d17.json` | stage 5 (session 6): the 256 certified failing sets of the path search at d = 17 (74 of six faults, 123 of seven, 59 of eight), each at both p |
| `failing_fast_d17.csv` | stage 5: all 367 failing sets of that search; the 111 not on the list of the plan were not examined |
| `certified_fast_d21.json` | stage 6 (session 7): the 66 failing sets among the 148 fixed in advance at d = 21, certified at p = 0.006 |
| `candidates_fast_d21.csv` | stage 6: the 148 sets fixed in advance, with prediction, outcome and the string the pre-decoder leaves |
| `rates_measure_f.csv` | measurement F (exploratory), d = 9, Fast model: counts, rates, ratio and sign test per p and basis |
| `rates_measure_g.csv` | measurement G (pre-specified), runs A, B, C: the same per order and basis, and NVIDIA's outcome on the shots given to it |
| `session5/README.md` | where the data of stages 4 to 6 (sessions 5 to 7) and of measurements F and G are (hand-written) |

## Vocabulary

- **Mechanism**: one entry of Stim's *undecomposed* detector error model of the circuit: a set of detectors,
  a logical flip and a probability. A mechanism is named by its **index**: its position (from 0) among the
  `error` instructions of the model built by `src/circuit.py` as
  `circuit.dem_plain(circuit.build_circuit(d, T, basis, p=0.006))`, with Stim 1.16.0. The index belongs to
  one distance and one basis.
- **Detector index**: the index of the detector in the same circuit. `circuit.detector_layout(d, T, basis)`
  gives the check type, the check and the round of each.
- **Failing set**: a set of mechanisms on whose syndrome the pipeline predicts the wrong logical outcome and
  PyMatching alone the right one.
- **Certified at p**: the three certificates hold at that p.
- **p**: the two values 0.003 and 0.006, written as the strings `"0.003"` and `"0.006"`.
- **Label**: `<basis>:<record>`, the record being the number of the candidate in its search; for an image,
  `<label of the source set>@d11` or `@d13`; for a translation in time, the basis and the member indices.

## The four files of certified sets

One JSON object: header fields, then `sets`, one set per line.

### Header

| field | meaning |
|---|---|
| `model`, `distance`, `rounds` | `fast` or `accurate`; d; T = d |
| `weights` | name, bytes and SHA-256 of the weight file (not in the deposit) |
| `mechanism_index` | how the indices are defined (see above) |
| `p_values` | `["0.003", "0.006"]` |
| `matching_graphs` | per basis and p, what the exact-weight certificate recorded about the matching graph: number of edges, smallest and largest edge weight, PyMatching's normalising constant, `rho` (relative bound of the weight discretisation), `float_rel` (bound on the rounding of the sums), the version of PyMatching installed and of the source read |
| `library_of_the_interval_certificate` | the library that bracketed tanh (gmpy2 2.2.1, MPFR 4.2.1), with its self-test |
| `max_events_of_the_exact_weight_certificate` | Accurate model only: 24 (the other files used the default, 20) |
| `counts` | the counts of the file |
| `sources` | the result files read, with SHA-256 |

### One set

| field | meaning |
|---|---|
| `label`, `basis`, `n_faults`, `family` | the family of the search that produced the set: A = subsets of logical paths, B = mutation search, D = patterns of d = 9 placed elsewhere, T = image at another distance |
| `origin` | `record` and `order` in the search; for an image, `source_set`, `source_members`, `corner`, `round_shift`; for family D, `pattern` (the label of the d = 9 set) and `placement` (`a`, `b`: shift in units of two data-qubit steps; `dt`: shift in rounds) |
| `members` | the mechanism indices, increasing |
| `member_faults` | one entry per member, or `null` (see below) |
| `syndrome` | detector indices of the detection events of the set, s(F) |
| `residual` | detector indices of the residual syndrome s' that the pre-decoder leaves, in double precision |
| `logical_flip` | o(F), 0 or 1 |
| `predecoder_frame` | the logical frame of the accepted corrections, 0 or 1. The pipeline predicts `predecoder_frame` XOR the matcher's prediction on `residual` |
| `decision_margin` | the smallest absolute logit over the decisions, in double precision |
| `accepted_proposals` | Fast model at d = 9 only, for the 400 sets that have a detailed record: the accepted proposals as text, as stored; otherwise `null` |
| `interval_certificate` | see below |
| `per_p` | one entry per value of p, see below |
| `certified_at` | the values of p at which `per_p[p].certified` is true |

`member_faults[i]`, where the stored results give it:

- Fast model at d = 9: `index`, `representative_circuit_fault` (text: the Pauli, the qubits and the position
  of the instruction in the flattened circuit, as Stim's explanation of the model gives it), `detectors`
  (indices) and `detector_labels` (text), `flips_observable`, `probability` at both p. Stored for every member
  of 434 of the 490 sets; for the others some entries are `null`.
- Images at d = 11 and 13: `index`, `image_of_member` (the member of the d = 9 set), and
  `representative_circuit_fault` as a record (`pauli`, `gate`, `round`, `position_in_round`,
  `instruction_offset`, `gate_qubits` with their coordinates).
- Accurate model at d = 13: `null`. The stored results of that search keep the indices only. The paper's
  statement that each certified set was checked by inserting faults in the circuit rests on the run's own
  check (`two_path` in the results); level 1 of `verify.py` repeats it with `--fault-injection`.

`interval_certificate`:

| field | meaning |
|---|---|
| `holds` | every decision's interval lies strictly on one side of zero, the side of the double-precision decision |
| `min_ratio` | the smallest ratio of the absolute centre to the radius, over the decisions |
| `max_radius` | the largest radius of a decision's interval |
| `min_abs_centre`, `min_gap` | the smallest absolute centre; the smallest of (absolute centre minus radius): the certified margin m(F) of the paper |
| `n_decisions`, `n_positive`, `n_negative`, `n_uncertain`, `n_contradicting` | 2,097 decisions at d = 9, 3,861 at d = 11, 6,409 at d = 13; how many are certified accepted (positive) and rejected (negative) |
| `library` | `gmpy2` |

`per_p[p]`:

| field | meaning |
|---|---|
| `certified` | the three certificates hold at p |
| `failing_set_in_double_precision`, `pipeline_correct`, `pymatching_alone_correct` | the re-evaluation of the set by the audit's copy at p |
| `exact_weights.holds` | both inequalities of the exact-weight certificate hold (paper, Methods, "Independence from tie-breaking: exact class weights") |
| `exact_weights.raw` | for the raw syndrome: `right_class` (= `logical_flip`), `W_right` and `W_wrong` (exact minimum weights of the two classes), `gap` = `W_wrong` − `W_right`, `delta` (the bound that the gap must exceed), `n_events` |
| `exact_weights.residual` | for the residual: `right_class` = the class the matcher would have to return for the pipeline to be right (`logical_flip` XOR `predecoder_frame`), `W_right`, `W_wrong`, `gap` = `W_right` − `W_wrong`, `delta`, `n_events` |
| `exact_weights.pymatching_agrees` | PyMatching's own prediction is the certified class on both syndromes |
| `vendor_runs` | the runs of NVIDIA's code (the field names are those of the stored results). `mine_f64`: the audit's copy; `nvidia_fp64`: NVIDIA's module in double precision; `asshipped`: its 16-bit module with compilation; `asshipped_nocompile`: without; `runner_compile1`, `runner_compile0`: its unmodified program with and without compilation. `true` = that run returns the failure. `confirmed_as_shipped`: all four 16-bit runs do |
| `failing_steps`, `undecided_steps` | the steps of the stored verdict that fail or were not decided at p (empty when certified) |

Ten sets of `certified_fast_d9.json` are certified at one value of p only: at the other they are not failing
sets (the matcher's weights change the outcome), and `per_p` says so.

## `uncertified_accurate_d13.csv`

One row per failing set of the Accurate pipeline (in double precision) that is not certified. Columns:
`label`, `basis`, `record`, `family`, `n_faults`, `members` (indices separated by spaces), `pattern`
(family D), `syndrome_weight`, `residual_weight`, `logical_flip`, `predecoder_frame`, `decision_margin`,
`failing_set_at_0.003`, `failing_set_at_0.006`, then:

| column | values |
|---|---|
| `interval_certificate` | `holds`, or `not reached` (the time limit of the plan ended before this set) |
| `exact_weights_at_<p>` | `holds`, `fails`, `not decided` |
| `submitted_to_vendor_code` | whether the set was among the first 2,000 of its basis, which went to NVIDIA's code |
| `confirmed_as_shipped_at_<p>` | empty when not submitted |
| `verdict_at_<p>` | the stored verdict: `not decided` or `not demonstrated` |
| `status` | `undecided: a certificate was not reached` (20,085 sets); `both proofs hold at both p; not submitted to the vendor's code` (1,336); `a failing set at one value of p only; not certified at the other` (18); `the vendor's code does not return the failure in every run` (2). The values are written as the stored results write them; "the vendor's code" there is NVIDIA's code |

The 18 sets of the third kind come from the mutation search: 12 have five faults and fail at p = 0.006 only
(the exact-weight certificate holds there and, as it must, does not hold at 0.003), 6 have six faults and
were not reached by the certificates. The 2 sets of the last kind, X:96870 and X:98108, are subsets of the
minimum-weight logical path on which NVIDIA's compiled 16-bit runs return the right outcome and its runs
without compilation the failure (paper, Results, "Certified failing sets of the Accurate model at distance
13"). **Uncertified does not mean refuted**: these are failures of the audit's double-precision copy for which
a certificate was not reached, or holds at one value of p only.

The syndromes of these sets and their exact weights are in the stored results
(`results/.../rule4/r43_results.json`, `r44_results.json`), not in this file.

## `two_proofs_only_fast_d9_time_translations.json`

The translations in time of the d = 9 sets that are valid fault sets. Per set: `label`, `basis`, `members`,
`origin.source_set`, `origin.round_shift`, `syndrome`, `residual`, `logical_flip`, `predecoder_frame`,
`interval_certificate_holds`, `both_proofs_hold_at`, `counted_in_the_floor`, `reason`. **NVIDIA's code was
not run on these sets.** They are not certified failing sets; they enter the proved floor of the paper's
Supplemental Material only (with the 490 certified sets of d = 9, 515 sets in all).

## `floor_fast_d9.csv`

`k` (0 to 60), `p` = 10^(−5 + 3k/60), `F_pipe_X`, `F_pipe_Z`, `F_pipe` (their sum), `n_sets_X`, `n_sets_Z`
(the sets counted at that value: those for which both proofs hold with the matcher built at that p),
`ln_F_pipe_X`, `ln_F_pipe_Z` (the stored natural logarithms). `paper/data/floor.csv`, written by the paper's
own script, holds the same values and the PyMatching side.

## `sessions.json` and `ledgers.json`

`sessions.json`: for each session, `what` it did, `run` (its folder in `results/`), `record` (status line,
exit code, start and end in UTC, minutes, the digests of the rules and of the plan that the session recorded,
graphics card, Python and PyTorch versions), and the counts that the paper quotes from that session
(candidates by family and by weight, failing sets, failures of PyMatching alone, the validation of the copy,
the smallest weight of a logical path at p = 0.006, the logit on the empty syndrome, the certificates'
totals).

`ledgers.json`: for each ledger file of rule 3, the model, the session that wrote it, `prior_evaluations`,
`evaluations_started`, `total`, the cap, and the SHA-256 of the weight file it belongs to.

**Both files cover the validation and stages 1 to 3 only** (sessions 1 to 4): they were built before the later
stages ran, and are kept as built because the data checks of level 0 rebuild them byte for byte. Their last
entries say so: `sessions.json` lists session 5 as planned and not run when the file was built, and
`ledgers.json` gives 131,291 evaluations for the Fast model and 500,000 for the Accurate model at that time.
For stages 4 to 6, the study of all pairs and the two sampled measurements, the records are the stored results
of their runs in `results/`, and the account of the budget is in the Supplemental Material ("Budget of
candidates and ledgers"): 496,143 of the Fast model's 500,000 evaluations were spent when stage 6 ended, and
497,155 after the level-2 re-check of the 506 sets of stages 4 to 6. The study of all pairs and the sampled
measurements have ledgers of their own, never added to these.

## Numbers are stored as written by the runs

Floating-point values are copied with all their digits. The weights depend on the platform's logarithm in
the last digit: level 1 compares them to 1e-9 relative, the verdicts exactly.

## Stages 4, 5 and 6 of the paper

The paper's stages 4, 5 and 6 are the runs named sessions 5 (part B), 6 and 7. Their three files of sets,
`certified_fast_d13_search.json`, `certified_fast_d17.json` and `certified_fast_d21.json`, have the format of
the four files of certified sets above (schema `certified-failing-sets/1`, model `fast`, d = T = 13, 17, 21;
the mechanism index is that of `circuit.build_circuit(d, d, basis, p=0.006)`; `member_faults` is `null`), with
these differences:

- `max_events_of_the_exact_weight_certificate`: 24 (the value the three stages ran with).
- `counts`: the file's own counts, and `session_says`: the run's own totals, copied for comparison.
- `origin`: `record` and, where the session stored them, `case` and `placement` (family D of stage 4),
  `boundary_distance`, `positions_on_path_1` (positions, from 0, of the members along the first stored
  minimum-weight logical path), `parent_record` (stage 5, family R7: the failing set of eight faults the
  subset was taken from), `source` (stage 6: the set of d = 17 it comes from), `prediction`, `candidate`
  (stage 6: its label in the file of the 148 sets fixed in advance).
- `per_p[p].matcher_guarantee`: the stored reading of the matcher's guarantee at p on the part of the matching
  graph that carries the observable: `verdict` (`below` = the right class of the raw syndrome weighs less than
  half the smallest weight of a logical path), and, for stages 4 and 5, `W_right`, `w_min`, `ratio_right`
  (`W_right / w_min`), `scope`.
- Stage 4 (`certified_fast_d13_search.json`): the 184 failing sets of the search over 90,000 candidates; every
  one is certified at p = 0.006, 172 at both p. For the other 12, `per_p["0.003"]` names the steps that fail
  (the set is not a failing set at that p in the audit's copy).
- Stage 5 (`certified_fast_d17.json`): the 256 failing sets on the list of the plan (128 per basis), all
  certified at both p. Families: A6 (all subsets of six edges of the path), A7 and A8 (uniform samples of 400
  and 300 subsets of seven and eight edges per basis), R7 (subsets of seven edges taken from inside failing sets
  of eight). `counts` gives the candidates by number of faults and the samples drawn.
- Stage 6 (`certified_fast_d21.json`): the 66 failing sets among the 148 sets fixed in advance. NVIDIA's
  code was run at p = 0.006 only (the plan), so `certified_at` is `["0.006"]`; at p = 0.003,
  `per_p["0.003"].two_proofs` is true when the interval and exact-weight certificates hold,
  `vendor_runs.not_run` is true and `undecided_steps` names R4.2. The file of the 148 sets is
  `results/dataset_code/session7_inputs/s7_candidates.json` (its SHA-256 is in `sources`).

### `failing_fast_d17.csv`

One row per failing set of the path search at d = 17 (367 rows), after two or more lines starting with `#`
that name the sources with their SHA-256 (as the `sources` of the JSON files; a CSV reader must skip them).
Columns: `label` (`d17:<basis>:<record>`, the label of the JSON file), `basis`, `record`, `family`, `n_faults`,
`members`, `positions_on_path_1`, `parent_record`, `syndrome_weight`, `residual_weight`, `logical_flip`,
`predecoder_frame`, `decision_margin`, `failing_set_at_<p>`, `certified_at` (empty when not certified),
`status`: `certified at both p` (256) or `not examined by the certificates (beyond the list of the plan)` (111).

### `candidates_fast_d21.csv`

One row per set fixed in advance at d = 21 (148 rows), after the `#` lines of the sources. Columns: `id` (the
label of the file of the 148 sets), `family` (`P21-CTRL` = family (i) of the paper, the six faults alone;
`P21-E1` = (ii), one more fault after a gap; `P21-E2` = (iii), the last run lengthened; `P21-T` = (iv), the
sets of d = 17 placed), `basis`, `n_faults`, `positions_on_path_1`, `members`, `source_at_d17`, `prediction`,
`outcome`, `prediction_holds`, `failing_set_at_<p>`, `decision_margin`, `string_left_edges` (edges of the
string that the pre-decoder leaves, out of 21, from analysis C7 of its stored outputs), `string_left_one_run_from_a_boundary`,
`string_weight_over_path_at_0.006` (weight of that string over the weight of the path, at p = 0.006),
`certified_at`, `two_proofs_at_0.003`.

## The sampled measurements

### `rates_measure_f.csv` (measurement F, exploratory)

Fast model, d = T = 9. One row per value of p (0.003, 0.002, 0.0015, 0.001) and basis (`X`, `Z`, `both`), after
the `#` line of the source (`f_results.json`). Every value is copied from the stored statistics of the run:
`status` (`cut`: the time limit of that p ended before its planned number of shots), `shots_planned` (row
`both` only), `shots`, the four counts of the shots (`both_right`, `pipeline_wrong_only` = n10,
`matcher_wrong_only` = n01, `both_wrong` = n11), `err_pipeline` = n10 + n11, `err_matcher` = n01 + n11, the two
rates with their exact two-sided 95 % (Clopper-Pearson) intervals, `ratio` = `err_pipeline / err_matcher`
with its 95 % interval conditional on n10 + n01 and n11, `sign_p` (the exact two-sided sign test of n10
against n01), `sign_rejects` (at 0.0125), `decision_at_0.0125` (row `both`; the rows of one basis are
descriptive).

### `rates_measure_g.csv` (measurement G, pre-specified)

One row per order (1: Fast, d = 9, p = 0.0015; 2: Fast, d = 9, p = 0.001; 3: Fast, d = 11, p = 0.0015;
4: Accurate, d = 9, p = 0.0015) and basis, after the `#` lines of the sources (`g_results.json` of runs A, B and
C). Columns as in `rates_measure_f.csv`, and `run`, `order`, `role`, `role_kind`, `model`, `d`, `p`; on the row
`both`: `five_pairs_coincide` and `five_pairs_all_reject` (the five pairs of counts that the plan requires),
`decision` (the outcome named by the plan, e.g. `G.01 confirmed`), `shots_given_to_the_vendor`, `vendor_same`
and `vendor_different` (on how many of those shots NVIDIA's unmodified program returned, or did not return,
the audit's logical outcome), `vendor_decisions_differing_inside_the_margin` (per run of NVIDIA's 16-bit
module, with and without compilation); in these column names, as in the plans, "vendor" stands for NVIDIA.
The sign test of the row `both` is pair (a) of the plan, the audit's copy in double precision on the shots
re-evaluated; for one basis, the same pair restricted to that basis.

## The study of all pairs at d = 9

### `pairs_d9_study.json`

One JSON object (schema `pairs-d9-study/1`) summarising the evaluation of every unordered pair of distinct
mechanisms of the Fast model at d = T = 9, at p = 0.003 and 0.006. The study is not a stage of the audit: it
has a plan of its own (`rules/PLAN_ESTUDIO_PAREJAS_D9.md` and its three amendments, which changed only how the
work was spread over graphics cards), its code is in `src_pairs_d9/`, and its passes of the network are counted
in a ledger of its own, not under the cap of rule 3. NVIDIA's code was not run in it. Fields:

| field | meaning |
|---|---|
| `model`, `distance`, `rounds`, `p_values`, `weights` | `fast`, 9, 9, `["0.003", "0.006"]`, the weight file (name, bytes, SHA-256; not in the deposit) |
| `study`, `plan_sha256` | the plan and its SHA-256 |
| `complete`, `hits` | `true` when every block was evaluated; the failing sets found (none) |
| `per_basis` | per basis: `mechanisms`, `pairs`, `pairs_evaluated`, `blocks_done` of `blocks_in_all`, `screen_failing_at` and `failing_at` (per p, by the single-precision screen and in double precision), `in_margin` (pairs with a decision inside the margin of rule 1, the calibrated margin of the paper), `sample` (the pairs of the sample that the plan fixes), `reevaluated_in_double_precision`, `decisions_differing_outside_the_margin` (between the screen and double precision) |
| `totals` | the same summed over the two bases: 141,562,404 pairs, 1,563,754 re-evaluated in double precision, 0 failing |
| `ledger_of_the_study`, `ledger_never_added_to` | the passes of the network by kind (screen, double precision), and the statement that they are not added to the ledgers of rule 3 |
| `runs`, `timing_run` | one entry per run and card (`notebook`, `worker`, `mode`, start and end in UTC, passes, `status`); the timing run, whose blocks are not part of the enumeration |
| `sentence` | the sentence that the plan allows for this outcome |
| `sources` | the result files read, with SHA-256 |

That no pair fails is an exhaustive evaluation in the audit's implementation, not a proof: the screen evaluated
every pair, and 1,563,754 pairs, among them every pair with a decision inside the calibrated margin, were
evaluated again in double precision (paper, Results, "Three faults is the smallest failing weight of the Fast
pipeline at distance 9").
