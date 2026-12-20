# Session 5, part A: two stopped starts and the third push (2026-11-21)

Part A of session 5 was sent to Kaggle three times on 2026-11-21. The first two stopped in their first minutes, at
checks placed before any analysis. This note records what happened, what was changed, and what was not.

## What ran and what did not

| Push | Kernel version | Stopped at | Minutes | Exit code | Plan text (SHA-256) | Passes of a network |
|---|---|---|---|---|---|---|
| 1 | 1 | step 00, check of the inputs | 1.3 | 10 | `fdc0ebee…aaae9e` (third text) | 0 |
| 2 | 2 | self-checks | 4.1 | 10 | `fdc0ebee…aaae9e` (third text) | 0 |
| 3 | 3 | running when this note was written (sent 13:06) | | | `e1432218…6a9bb5` (fourth text) | |

In pushes 1 and 2 no analysis of the plan ran (A1 to A5 did not start), no pass of either NVIDIA network was made,
and NVIDIA's code was not downloaded. The rule-3 ledger of the Fast model is unchanged: 131,291 of 500,000. The
declaration `SESSION5A_EARLIER_RUNS.txt` still says 0. This is a choice, stated here so that it can be judged: the
plan (section 7) carries to the next run "the ledger of a run that started any evaluation", and neither stopped
start began one, so there is no ledger to carry. Read strictly, "the run script declares earlier runs" could be
taken to include refused starts; they are declared in this note and in the status file instead. The small result
folders of both stopped starts are kept:
`kaggle/resultados/2026-11-21_122622_sesion5a/` and `kaggle/resultados/2026-11-21_124207_sesion5a/`.

## Push 1: Kaggle unpacked an archive inside the deposit's copy

The deposit candidate contains `results/LARGE_FILES.zip`. Kaggle unpacks every `.zip` it finds in a dataset,
nested ones included, so the copy that reached the notebook no longer matched `RELEASE_CANDIDATE.sha256`, and
step 00 refused to start. That is the check working as intended.

Change: the archive travels under the name `LARGE_FILES.zip.kagglekeep`
(`kaggle/package_release_candidate.py`, `KAGGLE_ALIASES`), and the notebook entry gives it its name back in its
working copy before the manifest is compared (`kaggle/notebook_s5a/ideaA_session5a.py`, `TRAVEL_NAMES`). Only a
file name changes; the manifest keeps the deposit's own names. No change of the plan.

## Push 2: the call of item 3 of A1 does not exist where the plan said

The plan's item 3 of A1 (the exact fault distance by MaxSAT) named
`circuit.dem_plain(c).shortest_error_sat_problem()`. Stim 1.16.0 offers `shortest_error_sat_problem` on
`stim.Circuit`, not on `stim.DetectorErrorModel`, and the self-check at d = 3 failed with an `AttributeError`.
Neither review round of part A caught this: no reviewer could run Stim on the author's computer, where nothing
is calculated.

Change, in two steps, both before push 3:

1. The call is made on the circuit (plan, section 9, fourth entry; SHA-256 `7fdc351e…c84b9` at this point; this
   text was never sent to Kaggle).
2. A reader of the corrected lines pointed out that Stim folds the repeat block when it builds the model for this
   call, so the model's errors would not line up with the mechanisms of `circuit.dem_plain(c)` (which is built
   with the loops written out), and every size of interest would have come back "not decided". The call is now
   `c.flattened().shortest_error_sat_problem()`, and the plan says so (same fourth entry, reworded; SHA-256
   `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5`).

The same entry states what happens when the clauses cannot be read as mechanisms: item 3 is "not decided". A
value is reported only when the mechanisms of the solution, added up, give an empty syndrome and flip the
observable (this check was already in the code). The self-check at d = 3 now treats a call that raises as
"not decided" and prints a note, as the run does.

Kept texts of the plan: `versions/before_sat_call_fix_2026-11-21/` (third text, `fdc0ebee…`) and
`versions/plan5_fourth_entry_first_wording_2026-11-21/` (`7fdc351e…`, rebuilt from the current text by undoing
the rewording and checked against its recorded SHA-256).

What cannot be known before the run: whether Stim's clauses do line up with the mechanisms at d = 9, 11, 13.
If they do not, item 3 will be "not decided" and the paper will give the heuristic upper bounds of items 1 and 2
only. That would be reported as it is.

## Push 3: a second private copy of the code, so that part B is not disturbed

Part B was sent at 11:58 with the first private copy of the code (`KAGGLE_ACCOUNT/ideaa-decoder-audit-code`) and
was still in Kaggle's queue at 13:06. Its code pins the third text of the plan. It is not confirmed whether a
queued notebook reads the dataset version it was sent with or the newest one. Had the first copy been given the
fourth text and had Kaggle handed the newest version to part B, part B would have refused to start (nothing
spent, but its place in the queue lost and a new push needed).

So the first copy was left untouched, and the corrected folder was sent as a second private dataset,
`KAGGLE_ACCOUNT/ideaa-decoder-audit-code-s5a`, which only part A reads
(`kaggle/dataset_metadata_s5a.json`, `kaggle/push_code_copy_s5a.sh`; `kaggle/notebook_s5a/kernel-metadata.json`
names it). All three datasets and the notebook were checked to be private after the push
(`kaggle/comprobar_privado/2026-11-21_130635_sesion5a_tercer_envio/`,
`kaggle/comprobar_privado/2026-11-21_130649_cuaderno_sesion5a_tercer_envio/`).

No file of part B was changed: `src/s5b_core.py` still pins `fdc0ebee…aaae9e`, and the fourth entry of the plan
changes nothing of sections 2 to 7.

After part B has ended, the first copy can be brought up to date; until then it stays as part B was sent with.

## State of the pins at push 3

| What | SHA-256 |
|---|---|
| `REGLAS_DE_PARADA.md` | `e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a` |
| `PLAN_SESION_5.md` (fourth text, part A) | `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5` |
| `PLAN_SESION_5.md` (third text, part B) | `fdc0ebee66aadf5a99e6b78f228a8eafed9c2da8bf541b674c7b247626aaae9e` |
| `RELEASE_CANDIDATE.sha256` (deposit's copy, rebuilt after the fourth text) | `9e079995f3cbb7b95a37a8f31bc738211a08b2a31b42a7b8dd521bac5615c8ac` |

The deposit candidate was rebuilt after the plan changed and passes its level 0 (136 checks).

Local checks before push 3 (no calculation of the audit): the changed files parse; of the tests that need no
scientific package, 10 pass and 1 fails as expected on this computer
(`test_a5_the_real_script_refuses_level_2_without_the_weight_file`: the local copy holds the archive under its
travel name; on Kaggle the name is given back first); 13 are skipped here and run on Kaggle.
