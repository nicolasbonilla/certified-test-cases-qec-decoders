# The result reports of the runs

Dated reports, copied byte for byte apart from the name of the author's Kaggle account, which is written
`KAGGLE_ACCOUNT`, and, in one report, the paths of the author's machine (both listed in
`results/FILTERED_FILES.tsv`), and of section 2 of report 21, a practical note on machines, which is left out and
marked as such. They were written after each run from the stored results (`results/`). They are
working records, not parts of the paper: they use the working words of the audit (*hit* = failing set,
*demonstrated case* = certified failing set, R4.2 / R4.3 / R4.4 = the three certificates, *session* = a run of
one stage, *the vendor* = NVIDIA) and refer to documents that are not in this deposit (other reports by number,
`kaggle/PASOS_...`, review notes; `docs/WHAT_IS_NOT_INCLUDED.md`).

| file | in the paper | what |
|---|---|---|
| `07_session1_result_2026-11-17.md` | validation | the validation of the copy, rules 1 and 2, the single mechanisms |
| `10_session2_result_2026-11-18.md` | stage 1 | the search at d = 9, NVIDIA's code on its failing sets |
| `14_session3_result_2026-11-19.md` | stage 2 | the two proofs, the images at d = 11 and 13, the floor |
| `20_session4_result_2026-11-20.md` | stage 3 | the search at d = 13 and its certificates, with a second, critical reading of the raw files |
| `21_decision_y_correccion_2026-11-21.md` | — | a correction to the earlier reports (its section 3), and the decision to write the paper |
| `29_session5a_three_pushes_2026-11-21.md` | stage 4, part A | the two starts that stopped at their first checks, and the third push |
| `30_session5b_first_push_stopped_2026-11-21.md` | stage 4, part B | the first push, stopped at one self-check |
| `31_session5a_result_2026-11-21.md` | stage 4, part A | the analyses of the sets already found; the first run of the verification script |
| `32_session5b_result_2026-11-21.md` | stage 4, part B | the search at d = 13, 17 and 21 |
| `37_session6_result_2026-11-25.md` | stage 5 | the path search at d = 17 |
| `42_analysis_c_mechanism_2026-11-25.md` | reading of the stored outputs | what the pre-decoder did on the stored candidates |
| `45_session7a_result_2026-11-26.md` | stage 6, part A | the 148 sets fixed in advance at d = 21 |
| `46_measure_f_result_2026-11-26.md` | the exploratory measurement | sampled logical errors at d = 9 |
| `47_session7b_result_2026-11-26.md` | stage 6, part B | NVIDIA's code on the failing sets of d = 21 |
| `58_exhaustive_pairs_d9_2026-11-28.md` | the study of all pairs | the log of its preparation, up to the first full run; its result is in `data/pairs_d9_study.json` |

There is no report of this kind for the pre-specified measurement: its counts are in
`data/rates_measure_g.csv` and in the summaries of its runs (`results/README.md`).

## Read section 3 of report 21 first

Reports 10, 14 and 20 contain sentences that are **not established** and that the paper does not make:
that PyMatching alone "corrects every set of up to N faults", that the pipeline "loses units of correction
radius" relative to it, and a reading of the sampled rates as a p^5 law. The searches themselves contain
four-fault sets at d = 9 and six-fault sets at d = 13 on which PyMatching alone fails. Report 21 says what is
established instead; reports 14 and 20 carry a pointer to it at their top, report 10 does not. The reports
were left as written because they are dated records.

Where a report and the paper differ, the paper is the statement of the results; where the paper and the
stored results differ, the stored results are the authority, and `verify/verify.py --level 0` is the check.
