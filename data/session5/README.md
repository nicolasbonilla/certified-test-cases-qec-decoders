# Session 5 and later: where their data are

This folder held, when the deposit was first assembled (2026-11-21), the place of the results of session 5,
which had not run then. Sessions 5, 6 and 7 and measurements F and G have since run, and their data are
files of `data/` itself, written by `tools/build_data.py` (2026-11-28):

| stage of the paper | session | data file |
|---|---|---|
| stage 4: the search at d = 13 (Fast model) | 5, part B | `data/certified_fast_d13_search.json` |
| stage 5: the path search at d = 17 | 6 | `data/certified_fast_d17.json`, `data/failing_fast_d17.csv` |
| stage 6: the 148 sets fixed in advance at d = 21 | 7, parts A and B | `data/certified_fast_d21.json`, `data/candidates_fast_d21.csv` |
| the exploratory measurement | F | `data/rates_measure_f.csv` |
| the pre-specified measurement | G, runs A, B, C | `data/rates_measure_g.csv` |

Part A of session 5 (fault distance, the matcher's guarantee, ball arithmetic) has no data file of its own:
its stored results are in `results/resultados/2026-11-21_175034_sesion5a/`, and the numbers the paper takes
from them are in `paper/data/session5a_numbers.md`. The format of every file is in `docs/DATA_FORMAT.md`.
