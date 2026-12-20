# P6: the author's decision of 2026-11-21, the extra test, and a correction to earlier reports

## 1. The author's decision (2026-11-21)

Asked what to do next with P6, the author chose "Escribir y una prueba extra": write the article and, in addition, a
short free session on Kaggle that repeats the cases with NVIDIA's program on another type of graphics card. He then
asked for the article to be written "al máximo nivel" with the session model set to Fable 5.2 (`/model fable`).
Nothing is sent to anyone: the notice to NVIDIA, the expert reader and the journal remain his decisions (by
2026-11-29).

## 2. The extra test on another card

[Left out of the deposited copy: a practical note on machines. Nothing was run. The limit "every as-shipped run
was made on one type of card (Tesla T4)" stays, and the article says it.]

## 3. Correction: "PyMatching alone corrects every set of up to (d-1)/2 faults" is not established

Reports 10, 14, 17 and 20, the first draft of the notice to NVIDIA (report 18) and the memory notes said that
PyMatching alone "corrects every set of up to 4 faults" at d = 9 (5 at d = 11, 6 at d = 13), and derived from it a
"loss of 2 to 3 units of correction radius". Found while preparing the article, before anything was sent:

- The plan never claimed it at finite p. `PLAN_SESION_4.md`, section 1: "PyMatching alone corrects every set of up to
  6 faults in the graph-like sense, at finite p this is checked for each candidate, not assumed".
- The project's own searches contain small sets on which PyMatching alone fails:
  - d = 9 (session 2, 97,756 candidates of 2 to 4 faults, `fast_d9_T9_multi_summary.json`): PyMatching alone fails
    on 7 (X) + 2 (Z) candidates at p = 0.003 and 11 (X) + 7 (Z) at p = 0.006, i.e. 27 of 195,512 (candidate, p)
    pairs. The 26 pairs listed individually (`fast_d9_T9_multi_flagged.csv`) all have 4 faults, and the pipeline
    fails on them too.
  - d = 13 (session 4, 499,952 candidates of 1 to 6 faults, `s4_accurate_d13_summary.json`): 7 (X) + 0 (Z) at
    p = 0.003 and 11 (X) + 5 (Z) at p = 0.006, i.e. 23 of 999,904 pairs. Those listed individually
    (`s4_accurate_d13_flagged.csv`, 9 pairs) all have 6 faults.
  - No single fault makes PyMatching alone fail at d = 9 (session 1, exhaustive) and none of the listed failures has
    fewer than 4 (d = 9) or 6 (d = 13) faults; the searches are not exhaustive above one fault.
- Why this is expected: the faults do not have equal probabilities (a specific two-qubit Pauli after a CNOT has
  probability p/15; merged mechanisms are more likely), and PyMatching minimises a weight built from them at the
  given p. A set of four rare faults can be less likely than a set of five common ones with the same syndrome in the
  other class. A counting guarantee of (d-1)/2 faults holds for a decoder that minimises the number of faults (or for
  p -> 0 with the weights re-computed), not for a weighted matcher at p = 0.003.

What is established, and what every text must say instead:
1. Each demonstrated case has fewer faults than half the code distance (3 < 9/2; 4 < 11/2; 4 < 13/2).
2. On each demonstrated case, at each p where it is demonstrated, PyMatching alone returns the right logical
   outcome on the same syndrome (R4.4, exact, independent of tie-breaking), and the pipeline returns the wrong one.
3. For comparison only: the smallest sets on which PyMatching alone was seen to fail in the same searches have 4
   faults at d = 9 and 6 faults at d = 13 (non-exhaustive searches; at one or both p).

Must not be written: "PyMatching alone corrects every set of up to N faults"; "the pipeline loses 2 to 3 units of
correction radius relative to PyMatching"; "PyMatching's leading term scales as p^5" (report 14: not established; the
4-fault sets above would contribute at order p^4 at the p where they fail). The sentences of rule 5(b) in report 14
that are lower bounds evaluated and certified at each grid value stay valid as lower bounds; their reading in terms of
exponents does not.

Files corrected on 2026-11-21: `reports/18_borrador_aviso_NVIDIA_2026-11-20.md` (the two bullets and a dated note);
this report supersedes the sentences named above in reports 10, 14, 17 and 20, which are left as written (dated
records) with a pointer added at the top of reports 14, 17 and 20; the memory note of P6.
