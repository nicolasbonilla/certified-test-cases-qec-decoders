# Figure and table provenance: one authoritative source for each

**Rule of order:** every number of a figure or of a table comes from the source named in its row. Before editing a
figure or a table, check this page; after editing, run `python -I -B verify/verify.py --level 0`, which recomputes
every row marked "yes" and names its checks by label.

The manuscript is `paper/main.tex` (REVTeX 4.2). The label is the stable key; figure and table numbers are not used
on this page. No simulation, decoding or network evaluation ran to make any figure or table: all were assembled
from stored results. Each figure is a file of `paper/figs/`; `paper/figs/figstyle.tex` holds their common style.

## Figures

| label | file in `paper/figs/` | how the numbers enter | authoritative data | checked by level 0 |
|---|---|---|---|---|
| `fig:pipeline` | `fig_pipeline.tex` | a schematic; it reads `fig_case_params.tex` and `fig_case_data.csv` (the worked example) | as for `fig:case` | the two files it reads: **yes** (see `fig:case`); the schematic itself plots no other data |
| `fig:sizes` | `fig_sizes.tex` | coordinates typed in the file | the smallest `n_faults` of the certified sets of `data/certified_fast_d9.json`, `certified_fast_d11.json`, `certified_fast_d13.json`, `certified_accurate_d13.json`, `certified_fast_d17.json`, `certified_fast_d21.json`; for PyMatching alone, `paper/data/pm_alone_failures.csv` | **yes**: each list of coordinates |
| `fig:case` | `fig_case3d.tex` | reads `fig_case_params.tex`, `fig_case_data.csv` and `fig_case3d_pairs.csv` | the stored record of the set Z:11602 in `results/`, as copied into `fig_case_source.json`. `make_fig_case_data.py` writes the first two files and `fig_case_source.json`; `make_fig_case3d_pairs.py` writes the third from `fig_case_source.json` | **yes**: both scripts are run again and the four files compared byte for byte |
| `fig:mechanism` | `fig_mechanism.tex` | drawn by hand for one set | the set X:7848 of `data/certified_fast_d17.json` and its example in `results/resultados/2026-11-25_195109_analisis_c_v2/mechanism_c/mechanism_c_summary.json` | **yes**: the set, the corrected edges, the string left, the matcher's completion, the weights |
| `fig:floor` | `fig_floor.tex` | the line is read from `paper/data/floor.csv` when the paper is compiled; the triangles and the leading term are typed in the file | line: `data/floor_fast_d9.csv` (`paper/data/make_numbers.py` writes `paper/data/floor.csv` from the stored results). Triangles: the sampled rates of PyMatching alone, the two bases added, in `results/resultados/2026-11-19_211645_sesion3/.../session3/section4_results.json` (per basis also in `paper/data/pm_sampled.csv`) | **yes**: the points of `floor.csv` against `data/` (to 1e-9), the triangles, the leading term, the two numbers of the caption |
| `fig:pathfrac` | `fig_pathfrac.tex` | the heights of the bars are typed at the top of the file | `data/sessions.json` (candidates and failing sets by weight), `data/certified_fast_d9.json`, `data/certified_accurate_d13.json` | **yes**: every height and every label |
| `fig:rates` | `fig_rates.tex` | read from `paper/data/measure_f_rates.csv` when the paper is compiled | `data/rates_measure_f.csv` (`paper/data/make_measure_f_numbers.py` writes the file that the figure reads) | **yes**: the file read against `data/` (to 1e-5) |

The four previews that `README.md` shows (`docs/img/fig1.png` to `docs/img/fig4.png`) are pictures of the four
figures of the main text (`fig:pipeline`, `fig:sizes`, `fig:case`, `fig:mechanism`), cut from a compiled PDF of the
paper by `tools/make_figure_previews.py` at 300 dots per inch. Nothing is redrawn in them and no number is typed.

## Tables

| label | where | authoritative data | checked by level 0 |
|---|---|---|---|
| `tab:summary` | typed in `paper/main.tex` | `data/sessions.json` (candidates), the `data/certified_*.json` files (failing and certified sets) | **yes**: every row is rebuilt and compared cell by cell |
| `tab:mechanism` | typed in `paper/main.tex` | `results/resultados/2026-11-25_195109_analisis_c_v2/mechanism_c/mechanism_c_summary.json` and the list of candidates beside it | **yes**: every row and the two numbers of the caption |
| `tab:predict` | typed in `paper/main.tex` | `data/candidates_fast_d21.csv`, `data/certified_fast_d21.json` | **yes**: every family |
| `tab:byweight` | typed in `paper/main.tex` | `data/sessions.json` (the search for the Accurate model, by weight), `data/certified_accurate_d13.json` | **yes**: every row and the totals |
| `tab:confirm` | typed in `paper/main.tex` | `data/rates_measure_g.csv` | **yes**: every row, with its ratio, its interval and the outcome of its test |
| `tab:three` | `paper/tables/tab_three.tex` | written by `paper/data/make_tab_three.py` from the stored results of the search at d = 9 and of its certificates; the same rows are in `paper/data/tab_three.csv` | **yes**: the script is run again and both files compared byte for byte; the eight sets are those of `data/certified_fast_d9.json` |
| `tab:path17` | typed in `paper/main.tex` | `data/certified_fast_d17.json` (its counts and its sets) | **yes**: every row |
| `tab:margins` | typed in `paper/main.tex` | the `data/certified_*.json` files (radii, gaps, margins), `data/sessions.json` (the calibration) | **yes**: every row and the two values of the caption |
| `tab:rates` | typed in `paper/main.tex` | `data/rates_measure_f.csv` | **yes**: every row, with the ratios and their intervals |

## The numbers in the running text

Level 0 checks them by two routes.

1. **The paper's own scripts.** `paper/data/make_numbers.py` writes `numbers_for_text.md`, `floor.csv`,
   `pm_sampled.csv`, `radius_ratios.csv` and `pm_alone_failures.csv` from `results/`; the other `make_*.py` files of
   `paper/data/` write the numbers files of the later searches and of the two measurements. Level 0 runs
   `make_numbers.py`, `make_tab_three.py` and the two scripts of `fig:case` again and compares their outputs with
   the deposited files byte for byte (`make_numbers.py` only after `tools/large_results.py unpack`, see
   `docs/REPRODUCE.md`).
2. **Independent recomputation.** Without those scripts, `verify/verify.py` recomputes the sentences of the paper
   from `data/`, from the stored results, from the plans and rules in `rules/` and from the programs in `src/`, and
   searches each sentence, with its recomputed numbers, in `paper/main.tex` and in the figure and table files. The
   functions are `paper_statements` and `check_paper_*`.

The paths printed in `numbers_for_text.md` are relative to the author's working folder. In this deposit that folder
is `results/`: `resultados/<run>/...` is `results/resultados/<run>/...`, and `dataset_code/session4_prior/` is
`results/dataset_code/session4_prior/`. The scripts run unchanged:

```
python -I -B paper/data/make_numbers.py   results <output folder> paper/figs
python -I -B paper/data/make_tab_three.py results <output folder> paper/figs
python -I -B paper/figs/make_fig_case_data.py results <output folder>
python -I -B paper/figs/make_fig_case3d_pairs.py <the same output folder>
```

## What is not recomputed from the stored results

- **Values quoted from NVIDIA's preprint.** They are in `paper/data/external_reference_values.csv`, which names the
  tables they were read from. Level 0 checks the sentences against that file, not the file against its source.
- **The mean number of faults per shot** (Supplemental Material, section on the floor) needs the circuit: it is recomputed at level 1.
- Seven numbers of the text are settings, definitions or citations and have no check: the date, the "50 %" quoted
  from a cited work, the set {0, 1} (twice), 2^-53, 2^-29, and the number of the previous item at level 0.
- Statements that quote other works are not data of this deposit.
