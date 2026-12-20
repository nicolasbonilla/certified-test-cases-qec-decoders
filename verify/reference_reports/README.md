# Reports of the runs that the documentation quotes

`verify/verify.py` writes a JSON report at every run (by default under `verify/reports/`, which Git
ignores). The reports kept here are those of the runs quoted in `README.md`, in `docs/REPRODUCE.md` and in
the paper's Supplemental Material ("The verification script: what it has been run on").

## The deposit as it is

| file | level | where | result |
|---|---|---|---|
| `level0_2026-12-20.json` | 0 | the full tree, large result files unpacked | PASS: 585 checks, 0 failed, 12 informative, 0 skipped |
| `level0_clone_2026-12-20.json` | 0 | a copy of the tree as a Git clone holds it (large result files in the archive only) | PASS: 576 checks, 0 failed, 13 informative, 8 skipped |

Each of the two was written by a run made just before the report was put here; a run made now gives the same
counts.

## The sets of stages 4 to 6 (2026-11-28)

| file | level | where | result |
|---|---|---|---|
| `level1_stages_2026-11-28.json` | 1, `--only-stages` | a Kaggle notebook (Python 3.13.18; numpy 2.1.3, Stim 1.16.0, PyMatching 2.4.0), on a copy of the deposit folder checked against its list of digests | PASS: 21 checks, 0 failed, 5 informative; 506 sets compared, 0 failed |
| `level1_stages_fault_injection_2026-11-28.json` | 1, `--only-stages --fault-injection` | the same run | PASS: 27 checks, 0 failed, 5 informative; 506 sets compared, 0 failed |
| `level1_stages_summary_2026-11-28.txt` | | | the lines that the notebook of the two runs printed |
| `level2_stages_2026-11-28.json` | 2, `--only-stages` | a Kaggle notebook (four processors), the Fast weight file read from a private dataset after the check of its SHA-256, under `rules/PLAN_VERIFICACION_NIVEL2.md` | PASS: 12 checks, 0 failed, 3 informative; 506 sets compared, 0 failed; 43.9 minutes |
| `level2_stages_ledger_2026-11-28.json` | | | the count of the passes of the network of that run: 1,012, after which the Fast model's budget stands at 497,155 of 500,000 |
| `level2_stages_summary_2026-11-28.txt` | | | the lines that the notebook printed |

## Earlier states of the deposit, kept as dated records

| file | level | where | result |
|---|---|---|---|
| `level0_2026-11-21.json` | 0 | the author's laptop (Windows, Python 3.11.4), the tree as it stood after stage 3, large result files unpacked | PASS: 136 checks, 0 failed, 5 informative, 0 skipped |
| `level0_clone_2026-11-21.json` | 0 | the same machine, a copy of that tree as a Git clone holds it | PASS: 127 checks, 0 failed, 6 informative, 8 skipped |
| `level0_2026-11-28.json` | 0 | the same machine, the tree after stages 4 to 6 and both sampled measurements had been added, large result files unpacked | PASS: 321 checks, 0 failed, 8 informative, 0 skipped |

These three describe trees that held less than the deposit holds now, and a text of the paper as it then
stood; a run made now has more checks.

Levels 1 and 2 were first run in part A of stage 4, on the tree as it stood after stage 3 (the 1,086 sets then
certified at level 1; 502 sets of the Fast model and 50 of the Accurate model at level 2). Their reports are
in the stored results of that run
(`results/resultados/2026-11-21_175034_sesion5a/ideaA_results_small/work/session5a/a5/`).

What a report holds: the verdict; the counts; the versions of Python and, at levels 1 and 2, of the
packages; one entry per check (`group`, `check`, `status`, `detail`); and, at levels 1 and 2, one entry per
certified set with what was compared and the result. At level 2 with `--sample-accurate`, the positions that
were drawn and the labels of the sets.
