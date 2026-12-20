# fig_case — one concrete failing fault set, drawn from stored results only

Case **Z:11602**: Fast pre-decoder, rotated surface code, d = 9, T = 9 rounds, Z-basis memory, three faults.
It is the 3-fault case with the largest stored decision margin (0.5666; the other seven: Z:19028 0.433,
X:1847 0.402, X:10072 0.353, X:3111 0.210, X:10985 0.043, X:2032 0.021, Z:16744 0.021).

Nothing was simulated, decoded or evaluated to make this figure. `make_fig_case_data.py` (standard library
only) reads three stored result files, parses their text fields and writes the data files;
`make_fig_case3d_pairs.py` adds the stored pairings; `fig_case3d.tex` draws them as a space-time view: a stack of
detector rounds seen from above, time upwards, once for the matcher alone and once for the pre-decoder followed by
the matcher.

## Files

| file | role |
|---|---|
| `fig_case3d.tex` | the figure (TikZ; reads the three data files below) |
| `fig_case_data.csv` | one row per drawn element: `code,layer,t,p,x,y,x2,y2,n` |
| `fig_case_params.tex` | `\FCd` (9), `\FCbasis` (Z), `\FCrounds` (1,2,3), `\FCcase` |
| `fig_case3d_pairs.csv` | one row per pair of the stored minimum-weight pairings: `set,a,kind,xa,ya,ta,b,xb,yb,tb,obs,side` |
| `fig_case_source.json` | the stored record of the case as read, the parsed values, what was derived, the 15 checks |
| `make_fig_case_data.py` | writes `fig_case_data.csv`, `fig_case_params.tex` and `fig_case_source.json` from the stored results (read-only) |
| `make_fig_case3d_pairs.py` | writes `fig_case3d_pairs.csv` from `fig_case_source.json` (read-only) |

Use in the paper (`paper/main.tex` does this; its preamble loads `tikz`, `pgfplots` and `figs/figstyle.tex`, and
defines `\FCdir` as `figs/`):

```latex
\begin{figure*}[t]\centering\input{figs/fig_case3d}\caption{...}\end{figure*}
```

The figure is two columns wide (17.6 cm by 8.0 cm). Text is set in the document's own fonts and nothing is scaled;
the colours and line weights are those of `figstyle.tex`. There is no title inside the figure.

Regenerate (or draw another of the eight 3-fault cases, e.g. `X:1847`), from the root of the deposit:

```
python -I -B paper/figs/make_fig_case_data.py results <output folder> [CASE]
python -I -B paper/figs/make_fig_case3d_pairs.py <the same output folder>
```

Level 0 of `verify/verify.py` runs both and compares the four files they write with the deposited ones, byte for
byte. In this file, a path that begins with `kaggle/` is the author's working folder; in the deposit it is
`results/`.

## What each element shows

One sheet per **detector round** t (a detector of round t compares the check measurements of rounds t and
t−1, `circuit.py:306-309`; numbering of the detectors, `circuit.py:24-26`). Coordinates are those of `circuit.py:16`: data qubit q = i·d + j at (2i+1, 2j+1);
x (row i) grows downwards, y (column j) to the right; checks sit at even (x, y).

| element | drawn as | comes from |
|---|---|---|
| X / Z checks, weight-2 edge checks, data qubits | white / grey tiles, half discs, grey dots | lattice formula `circuit.py:113-128` (no data) |
| data qubits of Z_L (column 0) | yellow band | `circuit.py:21, 156`; the observable of Z memory, `pipeline.py:85` |
| fault k and the detectors it flips | numbered diamond on the data qubit of the stored representative fault, lines to its detectors (dashed when the detector is not a neighbour of that qubit); a fault that flips detectors of two rounds is a vertical line between the two sheets | S2 `details…[*].members[k].detectors` and `.representative_circuit_fault` |
| detection event | disc on a tinted tile | S2 `details…[*].symptom` |
| detector flipped twice | small open circle | in two members' `detectors`, not in `symptom` |
| two events paired by a minimum-weight matching | band with a ring at each end: an arc, not a path; a bar for a pair with the boundary, on the side that the stored logical class of the pair implies | S3 `r44.matching_s`, `r44.matching_sp` (the lighter class), through `fig_case3d_pairs.csv` |
| pre-decoder Pauli correction | blue square on the data qubit; blue line to the checks it toggles; a blue bar when its chain leaves the patch through the boundary | S2 `details…[*].decisions_f64` ("X correction on data qubit 0 (row 0, col 0), round 1"); the line is derived, see below |
| pre-decoder measurement flip at t | blue vertical arrow between the sheets of rounds t and t+1 of that check, its head at the detector that remains as a residual event | S2 `decisions_f64` ("measurement flip of Z stabiliser 22 (cell row 3, col 5), round 2"); that it toggles the detector of round t+1 too is derived: `pipeline.py:73-74` |
| residual detection event | black ring | S2 `details…[*].residual_f64` |

S2 = `kaggle/resultados/2026-11-18_144215_sesion2/ideaA_results_small/work/session2/search_fast_d9/fast_d9_T9_multi_hits.json`,
key `details_of_the_first_200_per_basis`, the entry with `basis = "Z"`, `record = 11602`.
The detector strings carry index, type, check index, coordinates and round, e.g.
`"D85(Z-stab 5 @(2,4), round 1)"` (format of `scan_weight1.py:56-61`, layout of `circuit.py:379-409`).

### The stored numbers of this case

Faults (mechanisms of Stim's undecomposed detector error model at p = 0.006; probability at p = 0.006 / 0.003):

1. mechanism 1980, `X11 at flattened instruction 16 (PAULI_CHANNEL_2)`: X on data qubit 11 at (3,5);
   flips D85 = Z(2,4)@t=1 and D91 = Z(4,6)@t=1; 7.56e-3 / 3.79e-3.
2. mechanism 2043, `X21 at flattened instruction 77 (PAULI_CHANNEL_2)`: X on data qubit 21 at (5,7);
   flips D91 = Z(4,6)@t=1 and D176 = Z(6,8)@t=2; 8.00e-4 / 4.00e-4.
3. mechanism 2677, `Y31 Z143 at flattened instruction 182 (PAULI_CHANNEL_2)`: Y on data qubit 31 at (7,9)
   and Z on the ancilla of the check Z(8,10); flips D132 = X(6,10)@2, D138 = X(8,12)@2, D176 = Z(6,8)@2,
   D262 = Z(8,10)@3; 4.0e-4 / 2.0e-4.

Symptom: D85, D132, D138, D262 (weight 4). The fault set does not flip the observable.
Pre-decoder outputs equal to 1 (4 of the 2,097 decisions): X on data qubits 0 and 1 at round 1, Z on data
qubit 32 at round 2, measurement flip of Z check 22 at (8,10) at round 2. Its own logical flip `pre_L` = 1
(the X correction on qubit 0 lies on Z_L). Residual: D182 = Z(8,10)@t=2 (weight 1).
Decision margin (smallest |logit| over the decisions, double precision): 0.56656.

From S3 = `kaggle/resultados/2026-11-19_211645_sesion3/ideaA_results_small/work/session3/section1_results.json`,
`hits[*]` with `id = "Z:11602"` (not drawn; for the caption and the text):

* `r43`: interval certificate holds; 4 decisions certified positive, 2,093 negative, none uncertain; `min_gap` 0.56656.
* `r44` (exact minimum weight per logical class, PyMatching's graph):
  raw symptom, right class 19.230 against 25.853 at p = 0.006 (22.005 against 30.711 at p = 0.003), pairing of
  the lighter solution `matching_s[0]` = D85–D262 and D132–D138;
  residual, the **wrong** class is lighter: 14.553 against 19.042 at p = 0.006 (17.329 against 22.512 at
  p = 0.003), `matching_sp[0]` = D182 to the boundary without flipping the observable.
  `crosscheck_information`: PyMatching itself answered class 0 on both, so the pipeline returns
  `pre_L` ⊕ 0 = 1 while the true flip is 0.
* `r42` true at both p. `…/session2/confirm_hits/confirm_hits.csv`, rows `Z,11602`: the same outcome in NVIDIA's
  own module (float64, shipped float16 with and without compilation) and in its unmodified runner;
  `confirm_summary.json`: `decisions_differing_from_my_f64` = 0 in every variant, so the outputs drawn are
  also those of the shipped 16-bit module.

## Derived by closed formula (not stored), with the formula followed

* Coordinates of a data qubit from its index: `circuit.py:16`. Qubit ids of ancillas: `circuit.py:17-18, 158-160`.
* Coordinates of check s (used for the measurement flip, whose stored text gives the grid cell):
  `circuit.py:112-130`; the stored cell is checked against `encode.py:120-138`.
* Blue lines of a Pauli correction: the two check positions of the other type next to the qubit
  (`pipeline.py:67-68` with the supports of `circuit.py:141-152`); a position without a check is the boundary.
* Blue vertical arrow: a flip predicted at round t enters the residual of rounds t and t+1 (`pipeline.py:71-74`).
* Round and stage of each fault (not drawn; for the caption): instruction 16 = round 0 after CNOT layer 3 of 4;
  77 = round 1 after layer 2; 182 = round 2 after layer 2 — from the order of instructions in
  `circuit.py:223-337`; the reconstruction reproduces the stored gate name at every stored offset of the eight
  3-fault cases.

## Checks made on the stored numbers (all 15 pass; list in `fig_case_source.json`)

* every stored detector string agrees with `circuit.py:379-409` (index ↔ type, check, coordinates, round);
* symptom = XOR of the members' detectors; weights and number of decisions agree with the stored counts;
* **the residual and `pre_L` recomputed from the stored symptom and the stored decisions with the linear rule of
  `pipeline.py:46-86` equal the stored residual and `pre_L`** (arithmetic mod 2 on stored bits; no network, no decoder);
* session 3's `events_s`, `events_sp`, `obs`, `pre_L`, members and margin equal session 2's.

The same checks pass for the other seven 3-fault cases.

## What is NOT shown and what is NOT known locally

* **The matcher's paths.** No file, here or on Kaggle, holds the edges PyMatching chose. Stored are its
  predicted class and total weight, and the exact per-class minimum weights with one optimal *pairing* of events
  (`r44.matching_s`, `r44.matching_sp`). The figure draws each stored pairing as an arc between its two events,
  or as a bar to the boundary; it draws no path.
* **Logit values.** Only the margin and the certified signs are local. Per-voxel logits of this case are on
  Kaggle: `work/session2/ref_hits/fast_d9_T9_p0.0060/Z/fp64/logits_first.npy`, row 132
  (`fast_d9_T9_multi_hits_for_nvidia.json`: `rows.Z[132]` = record 11602).
* **The fault is a representative.** A mechanism is a class of circuit faults with the same symptom; the stored
  text names one of them (Stim's choice). The diamond marks the data qubit of that representative; the ancilla
  part of fault 3 is not marked, and how its Z component reaches X(8,12) is not stored (dashed line).
* The round in which each fault happens is not drawn (sheets are detector rounds); it is derived, see above.
* Outputs equal to 1 that the runner reads without effect (`[… not a decision]` in `decisions_f64`): none in this
  case; the generator writes them as code 9, which is not in the legend.
* Rounds t = 0 and t = 4…8 and the read-out detectors are not drawn: no event, no output equal to 1 and no
  residual event there (the stored lists are complete: 4 outputs listed, `n_decisions_on` = 4).

## Other cases

* The eight 3-fault d = 9 cases all have the full record in S2 and can be drawn with the same program.
  S2 holds this detail for the first 200 hits of each basis (400 of 490); for the other 90 only members,
  weights, margin and (in S3) the detector indices of symptom and residual are local, not the decisions.
* **Accurate model, d = 13 (e.g. X:49571): not drawable from local data.** Local: members (indices only),
  placement, margin, `pre_L`, and the detector indices of symptom and residual
  (`…sesion4/…/rule4/r43_results.json`, `items[*].reevaluation.events_s = [131, 262, 277, 284]`,
  `events_sp = [131]`, i.e. X(14,22)@1, X(4,12)@2, X(8,16)@2, X(10,18)@2 and residual X(14,22)@1 by
  `circuit.py:379-409`; pairings and class weights in `kaggle/dataset_code/session4_prior/r44_checkpoint.json`).
  Missing: **which three outputs of the network are 1**, and the detectors and representative fault of each
  member. On Kaggle: `work/session4/ref_nvidia/accurate_d13_T13_p0.0060/X/fp64/decisions_packed.npy`
  (2,198,128 bytes, row 0 = X:49571; `asshipped/` for float16), with `…/X/dets.npy` and `…/fp64/residual.npy`
  (listed in `LARGE_FILES_NOT_COPIED.tsv` of `2026-11-20_225137_sesion4`). The members' own detectors need the
  undecomposed model of the d = 13 circuit, which is rebuilt on Kaggle and stored nowhere.
