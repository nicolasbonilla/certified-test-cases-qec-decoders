#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
assemble_release.py -- how the deposit tree was assembled from the author's working folder.

NOTE ON THE DEPOSITED TREE (added when the deposit was closed).  This script wrote the audit part of the tree.
Afterwards, and not by this script: paper/ was replaced by the sources of the paper as posted (comments removed, file
names without version numbers; paper/data/external_reference_values.csv added) and by the two PDFs compiled from
them, so PAPER_FILES below names the working files of this script's last run and not the files now in paper/;
retraining/ was written by tools/assemble_study.py; examples/ and docs/img/ were added;
README.md, documents under docs/, results/README.md, verify/reference_reports/README.md and verify/verify.py received
their final text.  MANIFEST.sha256, written last, lists the tree as deposited.

This script CANNOT be re-run from a clone of the deposit: its input is the author's private working
folder (the stored session results as downloaded from Kaggle, the rules and plans, the code dataset, the
paper).  It is kept in the deposit for transparency: it is the complete, executable statement of which
files were copied, which were left out and why, and which were filtered.

    python -I -B tools/assemble_release.py <working folder> <release folder> --account-name NAME [--dry-run]
    python -I -B tools/assemble_release.py <working folder> <release folder> --account-name NAME --only-rules
    python -I -B tools/assemble_release.py <working folder> <release folder> --account-name NAME --only-account-name

--only-rules copies the rules and the plans again and rewrites rules/SHA256SUMS, nothing else (the plan of a
session that has not run may still receive dated changes; run tools/make_manifest.py afterwards).
--only-account-name copies nothing: it applies rule K1 (below) to the release folder as it is.
--account-name gives the name of the author's Kaggle account, which rule K1 replaces.  The name is not written
in this tool or in any other file of the deposit.

Standard library only.  It copies; it never moves, edits or deletes anything in the working folder.
It never opens a file whose name contains "api-key", "apikey" or "token".

WHAT IT WRITES in <release folder>
    rules/                         the rules and the plans, byte for byte apart from rule K1 (two files), and
                                   rules/SHA256SUMS: the digests of the deposited files (never typed by hand)
    src/, vm/                      the audit code of the last run, byte for byte apart from rule K1 (five test
                                   files): exactly the files that the run listed in its code_files_sha256.txt,
                                   each checked against the SHA-256 it listed before rule K1 is applied
                                   (code written later for a session that has not run is NOT copied)
    notebooks/                     the entry file of each Kaggle notebook
    results/resultados/<run>/...   the stored small results of every run, minus the exclusions below
    results/dataset_code/...       the files that travelled from the first to the second run of session 4, and
                                   the input files of later sessions that are not already in results/
    results/EXCLUDED_FILES.tsv     every file of the results that was NOT copied: bytes, SHA-256, rule
    results/FILTERED_FILES.tsv     every file deposited with lines changed (in results/ or elsewhere): SHA-256
                                   of the stored file, SHA-256 of the deposited file, rule
    results/DEDUPLICATED.tsv       files of the first run of session 4 identical to the second run's
    results/SESSION_INPUTS.tsv     the input files each later session carried, and where they are here
    docs/session_reports/          the result reports (REPORTS), byte for byte apart from rules P1 and K1
    paper/                         the sources of the paper and the files they use (see the note above:
                                   PAPER_FILES is the list of this script's last run); the two PDFs of the
                                   paper were put there afterwards
    (2026-11-28: extended to sessions 5 to 7, analysis C, measurements F and G; src/ and vm/ are now the code of
    the last run, measurement G run C; src/, vm/ and paper/ are rewritten, files of an earlier assembly that are
    no longer listed are removed from the release folder; nothing is removed from the working folder.)

EXCLUSION RULES (column "rule" of EXCLUDED_FILES.tsv)
    V1  a folder ref_* or smoke_ref_*: the reference dumps of the vendor's code (its circuit text, its
        configuration dumps, the output of its launcher) and the records that the audit's driver wrote next
        to them, which embed the vendor's configuration and the header of the weight file
    V2  logs/00_weights_*.log and logs/00_model_*.log: the header of the weight file with per-tensor
        statistics (minimum, maximum, norms)
    V3  *.tar.gz: the archive of the same folder as downloaded (a duplicate, and it embeds V1 and V2)
    G1  (added 2026-11-28, measurement G) a folder nvidia_k*: what the vendor's program wrote for one order of
        measurement G (its launcher's outputs and logs, its configuration dumps, its circuit text, the case and
        version records written next to them)
    G2  (added 2026-11-28) a log 04c_*: the console output of the vendor's reference dump in measurement G
    G3  (added 2026-11-28) wherever found: a file circuit_nvidia_raw.txt, or a file under a folder
        launcher_outputs, launcher_logs, .hydra or stim_samples (raw dumps of the vendor's program); in the
        folders seen on 2026-11-28 these are all inside V1 or G1 folders already
    S1  a file left out for its size and type only (the audit's own): listed with its SHA-256
    Z0  an empty file
    (A run folder that the deposit does not take at all is named in SKIPPED_RUNS, with the reason.)

FILTER RULE (column "rule" of FILTERED_FILES.tsv)
    R1  in the copied text files, the per-tensor and per-layer statistics of the weight file that the session
        console repeats from the V2 logs are replaced by a marker; nothing else on the line changes
    P1  (2026-11-29) in the reports of PATH_FILTERED_REPORTS, the absolute paths of the author's machine are
        replaced by placeholders (<working folder>, <the kaggle command>); nothing else on the line changes
    K1  (2026-12-11) in every text file of the deposit, whoever wrote it, the name of the author's Kaggle
        account is replaced by the word KAGGLE_ACCOUNT; nothing else changes.  The name stood where Kaggle
        prints the owner of a private dataset or notebook: in paths /kaggle/input/datasets/<name>/... and in
        identifiers <name>/ideaa-...  It is the last step of the assembly.  A file that an earlier rule already
        changed has both rules in its row (R1+K1, P1+K1).  rules/SHA256SUMS is written again from the deposited
        files.  A file changed by K1 alone is the stored file again, byte for byte, once the word is replaced by
        the name: verify/verify.py --level 0 --account-name NAME checks it against the listed SHA-256.

ONE LINE OF THE PAPER SOURCE
    M1  a comment of paper/main.tex addressed to the author named the internal label of another work; the
        comment is shortened in the copy (PAPER_COMMENT below).  No line of the text of the paper changes.
"""
import hashlib
import os
import re
import shutil
import sys

RUNS = [
    ("2026-11-17_154931", "session 1"),
    ("2026-11-18_144215_sesion2", "session 2"),
    ("2026-11-19_204218_sesion3", "session 3, first push (stopped at its self-checks)"),
    ("2026-11-19_211645_sesion3", "session 3"),
    ("2026-11-20_182753_sesion4", "session 4, first run"),
    ("2026-11-20_225137_sesion4", "session 4, second run"),
    # added 2026-11-28: sessions 5, 6 and 7 (stages 4, 5 and 6 of the paper), the analysis of the mechanism
    # (C), the exploratory measurement F and the pre-specified measurement G, with their test runs
    ("2026-11-21_122622_sesion5a", "session 5A, first push"),
    ("2026-11-21_124207_sesion5a", "session 5A, second push"),
    ("2026-11-21_175034_sesion5a", "session 5A"),
    ("2026-11-21_160601_sesion5b", "session 5B, first push (stopped)"),
    ("2026-11-21_162024_comprobacion_parteB", "session 5B, check of part B"),
    ("2026-11-21_163600_comprobacion2_parteB", "session 5B, second check of part B"),
    ("2026-11-21_233515_sesion5b", "session 5B (stage 4: d = 13, 17, 21)"),
    ("2026-11-22_195518_sesion6_pruebas", "session 6, self-checks"),
    ("2026-11-25_154101_sesion6_pruebas2", "session 6, self-checks (second)"),
    ("2026-11-25_174319_sesion6", "session 6 (stage 5: path search at d = 17)"),
    ("2026-11-25_193800_analisis_c", "analysis C of the mechanism, first run"),
    ("2026-11-25_195109_analisis_c_v2", "analysis C of the mechanism"),
    ("2026-11-25_205947_sesion7_pruebas", "session 7, self-checks"),
    ("2026-11-25_215540_sesion7_pruebas2", "session 7, self-checks (second)"),
    ("2026-11-25_223823_sesion7_pruebas3", "session 7, self-checks (third)"),
    ("2026-11-26_150713_sesion7_pruebas4", "session 7, self-checks (fourth)"),
    ("2026-11-26_043712_sesion7a", "session 7A (stage 6: the 148 sets of d = 21)"),
    ("2026-11-26_045500_analisis_c7", "analysis C on the outputs of session 7A"),
    ("2026-11-26_051500_sesion7a_prior", "session 7A, the files carried to part B"),
    ("2026-11-26_152851_sesion7b", "session 7B (the vendor's code on the hits of 7A)"),
    ("2026-11-25_210607_medida_f_pruebas", "measurement F, self-checks"),
    ("2026-11-25_215540_medida_f_pruebas2", "measurement F, self-checks (second)"),
    ("2026-11-25_223823_medida_f_pruebas3", "measurement F, self-checks (third)"),
    ("2026-11-26_145359_medidaF", "measurement F (exploratory)"),
    ("2026-11-27_111158_medidaG_pruebas", "measurement G, self-checks"),
    ("2026-11-27_114241_medidaG_t", "measurement G, technical test T"),
    ("2026-11-27_182404_medidaG_a", "measurement G, run A"),
    ("2026-11-27_222329_medidaG_b", "measurement G, run B"),
    ("2026-11-28_034748_medidaG_c", "measurement G, run C (the last run)"),
    # added 2026-11-29: the separate study of all pairs of mechanisms at d = 9 (PLAN_ESTUDIO_PAREJAS_D9.md); the
    # folders *_small hold the small files of runs 2 to 4 downloaded from Kaggle on 2026-11-29 (summaries, ledgers,
    # state, failing pairs); the block files (*.npz) are listed with rule S1
    ("2026-11-28_pairs_d9_timing", "study of pairs at d = 9, timing run"),
    ("2026-11-29_014331_pairs_d9_run2", "study of pairs at d = 9, run 2"),
    ("2026-11-29_101434_pairs_d9_run3", "study of pairs at d = 9, run 3"),
    ("2026-11-29_133615_pairs_d9_run4", "study of pairs at d = 9, run 4"),
    ("2026-11-29_pairs_d9_run2_small", "study of pairs at d = 9, run 2, small files"),
    ("2026-11-29_pairs_d9_run4_small", "study of pairs at d = 9, run 4, small files (merged over runs 2 to 4)"),
]
# run folders of the working folder that the deposit does not take (named in the summary, not copied)
SKIPPED_RUNS = [("2026-11-27_105310_medidaG_pruebas", "not in the coordinator's list of the runs of measurement G "
                 "(2026-11-28); superseded by the self-checks of 111158")]
S4_FIRST, S4_SECOND = "2026-11-20_182753_sesion4", "2026-11-20_225137_sesion4"
LAST_RUN = "2026-11-28_034748_medidaG_c"                 # src/ and vm/ are the code that this run listed
LAST_RUN_CODE_HASH = "805f4f90b01425bcbcc544be6eb88aee76f2a6eaf954c071dc75bad8214ed488"
PRIOR_RUN = "2026-11-20_183039_sesion4_previa"
REPORTS = ["07_session1_result_2026-11-17.md", "10_session2_result_2026-11-18.md",
           "14_session3_result_2026-11-19.md", "20_session4_result_2026-11-20.md",
           "21_decision_y_correccion_2026-11-21.md",
           # added 2026-11-28
           "29_session5a_three_pushes_2026-11-21.md", "30_session5b_first_push_stopped_2026-11-21.md",
           "31_session5a_result_2026-11-21.md", "32_session5b_result_2026-11-21.md",
           "37_session6_result_2026-11-25.md", "42_analysis_c_mechanism_2026-11-25.md",
           "45_session7a_result_2026-11-26.md", "46_measure_f_result_2026-11-26.md",
           "47_session7b_result_2026-11-26.md", "58_exhaustive_pairs_d9_2026-11-28.md"]
RULE_FILES = ["REGLAS_DE_PARADA.md", "PLAN_SESION_2.md", "PLAN_SESION_3.md", "PLAN_SESION_4.md", "PLAN_SESION_5.md",
              "PLAN_SESION_6.md", "PLAN_SESION_7.md", "PLAN_MEDIDA_F.md", "PLAN_MEDIDA_G.md",
              "PLAN_VERIFICACION_NIVEL2.md",
              # the study of pairs at d = 9 (2026-11-28/29); amendment 2 was written and not used
              "PLAN_ESTUDIO_PAREJAS_D9.md", "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md",
              "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_2.md", "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md"]          # the last added 2026-11-28, written before level 2 of stages 4-6 ran
# a plan whose working copy is its code-dataset copy with a dated note appended at the end (checked as a prefix,
# line ends aside): the working copy is deposited
APPENDED_RULE_FILES = ["PLAN_ANALISIS_C.md"]
NOTEBOOKS = [("kaggle/notebook/ideaA_session1.py", "ideaA_session1.py"),
             ("kaggle/notebook_s2/ideaA_session2.py", "ideaA_session2.py"),
             ("kaggle/notebook_s3/ideaA_session3.py", "ideaA_session3.py"),
             ("kaggle/notebook_s4/ideaA_session4.py", "ideaA_session4.py")]
NOTEBOOKS += [("kaggle/%s/%s" % (folder, name), name) for folder, name in (
    ("notebook_s5a", "ideaA_session5a.py"), ("notebook_s5b", "ideaA_session5b.py"),
    ("notebook_s5b_selfcheck", "selfcheck_5b.py"), ("notebook_s6", "ideaA_session6.py"),
    ("notebook_s6_selfcheck", "selfcheck_6.py"), ("notebook_c_mechanism", "mechanism_c.py"),
    ("notebook_c7_mechanism", "mechanism_c7.py"), ("notebook_s7_selfcheck", "selfcheck_7.py"),
    ("notebook_s7a", "ideaA_session7a.py"), ("notebook_s7b", "ideaA_session7b.py"),
    ("notebook_f_selfcheck", "selfcheck_f.py"), ("notebook_f", "ideaA_measure_f.py"),
    ("notebook_g_selfcheck", "selfcheck_g.py"), ("notebook_g_t", "ideaA_measure_g_t.py"),
    ("notebook_g_a", "ideaA_measure_g_a.py"), ("notebook_g_b", "ideaA_measure_g_b.py"),
    ("notebook_g_c", "ideaA_measure_g_c.py"))]
# the study of pairs at d = 9: four notebooks with the same entry file name, deposited under distinct names (the
# notebook of a run 1 was deleted before it ran and is not taken)
NOTEBOOKS += [("kaggle/notebook_pairs_d9_%s/ideaA_pairs_d9.py" % r, "ideaA_pairs_d9_%s.py" % r)
              for r in ("timing", "run2", "run3", "run4")]
# the study's own code: the files of kaggle/pairs_d9_code/src/ that are not in src/ (every other file there is byte
# for byte the deposit's src/ or vm/, checked by the tool)
PAIRS_CODE = "kaggle/pairs_d9_code"
# files placed in the release folder by hand that the pruning of paper/ must not remove (2026-11-29)
PRUNE_KEEP = {"paper/main_v12.tex"}
PAIRS_OWN = ["src/pq_core.py", "src/pq_dual.py", "src/pq_run.py", "src/tests/test_pq_core.py", "src/tests/test_pq_dual.py",
             "src/tests/test_pq_run_mock.py"]
# the input folders that later sessions carried in the code dataset: each file is located in results/ by its
# SHA-256; a file not found there is copied to results/dataset_code/<folder>/ (or listed with rule S1 if large)
LATER_INPUT_FOLDERS = ["session5_inputs", "session5b_inputs", "session6_inputs", "session7_inputs", "session7_prior",
                       "g_prior"]
EARLIER_RUNS_NOTES = ["SESSION4_EARLIER_RUNS.txt", "SESSION5A_EARLIER_RUNS.txt", "SESSION5B_EARLIER_RUNS.txt",
                      "SESSION6_EARLIER_RUNS.txt", "SESSION7_EARLIER_RUNS.txt"]
INPUT_COPY_MAX_BYTES = 5000000
# The paper (2026-11-28): the twelfth draft, paper/main_v12.tex of the working folder, deposited as paper/main.tex,
# and exactly the files it reads (\input, pgfplots tables), the scripts that wrote them and the number files that
# the text cites, named one by one.  The deposit's paper/ is rewritten: files of an earlier list are removed.
# (source relative to the working folder, path in the deposit)
# 2026-11-29: the thirteenth draft, rewritten for readers (main_v13.tex), and the record of the audit moved out of it
# (supplement_record_v13.tex); both read the same figure and table files as the twelfth draft
# 2026-12-04: the fourteenth draft (main_v14.tex): new title and abstract, shorter sentences, same figure and table files
PAPER_FILES = [("paper/main_v14.tex", "paper/main.tex"), ("paper/supplement_record_v13.tex", "paper/supplement_record.tex"),
               ("paper/refs.bib", "paper/refs.bib")]
PAPER_FILES += [("paper/" + f, "paper/" + f) for f in (
    "figs/p6style.tex", "figs/fig_pipeline_v2.tex", "figs/fig_sizes_v11.tex", "figs/fig_case3d.tex",
    "figs/fig_mechanism_v11.tex", "figs/fig_floor.tex", "figs/fig_pathfrac.tex", "figs/fig_rates.tex",
    "figs/fig_case_params.tex", "figs/fig_case_data.csv", "figs/fig_case3d_pairs.csv", "figs/fig_case_source.json",
    "figs/fig_case_README.md", "figs/make_fig_case_data.py", "figs/make_fig_case3d_pairs.py",
    "tables/tab_three.tex",
    "data/numbers_for_text.md", "data/make_numbers.py", "data/make_tab_three.py", "data/floor.csv",
    "data/pm_sampled.csv", "data/radius_ratios.csv", "data/pm_alone_failures.csv", "data/tab_three.csv",
    "data/make_session5a_numbers.py", "data/session5a_numbers.md", "data/guarantee_table.csv",
    "data/make_session5b_numbers.py", "data/session5b_numbers.md", "data/larger_distances.csv",
    "data/make_session6_numbers.py", "data/session6_numbers.md", "data/d17_path_search.csv",
    "data/make_session7a_numbers.py", "data/session7a_numbers.md",
    "data/make_session7b_numbers.py", "data/session7b_numbers.md",
    "data/make_measure_f_numbers.py", "data/measure_f_numbers.md", "data/measure_f_rates.csv",
    "data/make_measure_g_numbers.py", "data/measure_g_numbers.md", "data/measure_g_rates.csv")]
# paper/main.pdf is NOT copied (as before): the PDF is built from these files.
DEDUP_MIN_BYTES = 100000
SIZE_ONLY = {"s4_accurate_d13_checkpoint.npz"}
TEXT_EXT = {".md", ".txt", ".json", ".csv", ".tsv", ".py", ".sh", ".log", ".tex", ".bib", ".rc", ""}
FORBIDDEN_NAME = ("api-key", "apikey", "token")

RX_VENDOR_DIR = re.compile(r"^(?:smoke_)?ref_[A-Za-z0-9_]*$")
RX_WEIGHT_LOG = re.compile(r"^00_(?:weights|model)_[a-z]+\.log$")
RX_VENDOR_G_DIR = re.compile(r"^nvidia_k[0-9]*$")                       # rule G1
RX_VENDOR_G_LOG = re.compile(r"^04c_.*")                                # rule G2 (inside a logs/ folder)
RAW_DUMP_DIRS = {"launcher_outputs", "launcher_logs", ".hydra", "stim_samples"}   # rule G3
RAW_DUMP_FILES = {"circuit_nvidia_raw.txt"}                             # rule G3
# a row of inspect_weights_header.py:   net.0.weight   F16   (128, 4, 3, 3, 3)   13824   -7.55   3.19   7.55
RX_TENSOR_ROW = re.compile(r"^(?P<pre>\s*(?:\|\s*)?net\.\d+\.(?:weight|bias)\s+\S+\s+\([^)]*\)\s+\d+)"
                           r"(?P<stats>(?:\s+[-+]?[0-9.]+(?:[eE][-+]?\d+)?){3})\s*$")
# a row of model.describe_net:          net.0   4   128   7.55078   2.33984   68.4382
RX_LAYER_ROW = re.compile(r"^(?P<pre>\s*(?:\|\s*)?net\.\d+\s+\d+\s+\d+)"
                          r"(?P<stats>(?:\s+[-+]?[0-9.]+(?:[eE][-+]?\d+)?){3})\s*$")
MARK = "   [three statistics of the weight file removed in the public deposit]"
# rule M1: (the comment line in the working source, whatever label it names; the line in the deposit)
PAPER_COMMENT = (re.compile(rb"%% AUTHOR: same author block as [^;\r\n]*; confirm the three affiliations for this paper\."),
                 b"%% AUTHOR: confirm the three affiliations for this paper.")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def forbidden(name):
    low = name.lower()
    return any(s in low for s in FORBIDDEN_NAME)


def filter_weight_statistics(raw):
    """(new bytes, number of lines changed).  Line ends are kept as they are."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw, 0
    out, n = [], 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        end = line[len(body):]
        m = RX_TENSOR_ROW.match(body) or RX_LAYER_ROW.match(body)
        if m:
            out.append(m.group("pre") + MARK + end)
            n += 1
        else:
            out.append(line)
    return ("".join(out).encode("utf-8"), n) if n else (raw, 0)


# rule P1 (2026-11-29): in the reports named here, the absolute paths of the author's machine (commands copied
# from a session) are replaced by placeholders; nothing else on the line changes
PATH_FILTERED_REPORTS = {"58_exhaustive_pairs_d9_2026-11-28.md"}
SEP = r"[\\/]+"
RX_LOCAL = [(re.compile(r"(?i)[a-z]:" + SEP + r"users" + SEP + r"[^\\/\s\"]+" + SEP + r"appdata" + SEP + r"roaming" + SEP
                        + r"python" + SEP + r"python\d+" + SEP + r"scripts" + SEP + r"kaggle\.exe"), "<the kaggle command>"),
            (re.compile(r"(?i)[a-z]:" + SEP + r"users" + SEP + r"[^\\/\s\"]+" + SEP + r"downloads" + SEP + r"proyecto_sqd_ml"
                        + SEP + r"quantum_for_ai" + SEP + r"l_decoder_audit"), "<working folder>")]


def filter_local_paths(raw):
    """(new bytes, number of lines changed): rule P1."""
    text = raw.decode("utf-8")
    out, n = [], 0
    for line in text.splitlines(keepends=True):
        new = line
        for rx, repl in RX_LOCAL:
            new = rx.sub(repl, new)
        n += new != line
        out.append(new)
    return "".join(out).encode("utf-8"), n


# rule K1 (2026-12-11): the name of the author's Kaggle account is replaced by ACCOUNT_TOKEN in every text file of
# the release folder, as the last step.  The name comes from the command line and is never written in a file.
ACCOUNT_TOKEN = "KAGGLE_ACCOUNT"
EARLIER_MARKS = (MARK.strip(), "<working folder>", "<the kaggle command>")     # a line that R1 or P1 changed
ACCOUNT_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
FILTERED_LIST = "results/FILTERED_FILES.tsv"
FILTERED_HEADER = ("path (in this deposit)", "sha256 of the stored file", "sha256 of the deposited file",
                   "lines changed", "rule")


def account_pattern(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", name or "") or name.upper() == ACCOUNT_TOKEN:
        raise RuntimeError("--account-name NAME is needed (rule K1), and NAME must be an account name")
    return re.compile(re.escape(name.encode("ascii")), re.I)


def replace_account_name(raw, name):
    """Rule K1 on the bytes of one file: (new bytes, lines changed, lines changed that no earlier rule had
    changed).  It refuses a file in which the name is written with other capitals, and a file that holds the
    word ACCOUNT_TOKEN next to the name: the stored bytes could not be put back from the deposited ones."""
    key, token = name.encode("ascii"), ACCOUNT_TOKEN.encode("ascii")
    found = account_pattern(name).findall(raw)
    if not found:
        return raw, 0, 0
    if any(x != key for x in found):
        raise RuntimeError("the account name is written with other capitals: decide by hand")
    if token in raw:
        raise RuntimeError("the file already holds the word %s next to the name: decide by hand" % ACCOUNT_TOKEN)
    out, n, fresh = [], 0, 0
    for line in raw.split(b"\n"):
        if key in line:
            n += 1
            fresh += not any(mark.encode("utf-8") in line for mark in EARLIER_MARKS)
            line = line.replace(key, token)
        out.append(line)
    return b"\n".join(out), n, fresh


def files_with_account_name(dst, name):
    """The files of the release folder that hold the name, in any capitals: in their bytes, in their path, or
    in a member of an archive.  Files named like a credential are not opened."""
    rx, found = account_pattern(name), []
    for dp, dn, fn in os.walk(dst):
        dn[:] = sorted(x for x in dn if x not in ACCOUNT_SKIP_DIRS)
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, dst).replace("\\", "/")
            if forbidden(f):
                print("not opened (its name looks like a credential file): %s" % rel)
                continue
            if rx.search(rel.encode("utf-8", "replace")):
                found.append((rel, "path"))
                continue
            if f.lower().endswith(".zip"):
                import zipfile
                with zipfile.ZipFile(p) as z:
                    if any(rx.search(z.read(m)) for m in z.namelist()):
                        found.append((rel, "archive"))
                continue
            with open(p, "rb") as fh:
                raw = fh.read()
            if rx.search(raw):
                found.append((rel, "binary" if b"\0" in raw else "text"))
    return found


def read_filtered(dst):
    """{deposited path: [sha256 of the stored file, sha256 of the deposited file, lines changed, rule]}."""
    rows, p = {}, os.path.join(dst, *FILTERED_LIST.split("/"))
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            for line in f.read().splitlines()[1:]:
                if line.strip():
                    rel, stored, deposited, n, rule = line.split("\t")
                    rows[rel] = [stored, deposited, int(n), rule]
    return rows


def write_filtered(dst, rows):
    p = os.path.join(dst, *FILTERED_LIST.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(FILTERED_HEADER) + "\n")
        for rel in sorted(rows):
            f.write("\t".join(str(x) for x in [rel] + list(rows[rel])) + "\n")


def account_pass(dst, name, dry, rows):
    """Rule K1 over the whole release folder.  rows ({path: [stored, deposited, lines, rule]}) is updated in
    place: a file with a row keeps the SHA-256 of its stored file and has its rule extended; a file without one
    gets a row whose first SHA-256 is that of the file before this pass (a copy made byte for byte: the stored
    file).  Returns the paths changed."""
    found = files_with_account_name(dst, name)
    odd = [rel for rel, kind in found if kind != "text"]
    if odd:
        raise RuntimeError("the account name is in a file that is not plain text, in an archive or in a file "
                           "name (decide by hand): %s" % ", ".join(odd))
    changed = []
    for rel, _ in found:
        p = os.path.join(dst, *rel.split("/"))
        with open(p, "rb") as f:
            raw = f.read()
        try:
            new, n, fresh = replace_account_name(raw, name)
        except RuntimeError as e:
            raise RuntimeError("%s: %s" % (rel, e))
        before, after = hashlib.sha256(raw).hexdigest(), hashlib.sha256(new).hexdigest()
        if rel in rows:
            if rows[rel][1] != before:
                raise RuntimeError("%s is not the file listed in %s" % (rel, FILTERED_LIST))
            rows[rel] = [rows[rel][0], after, rows[rel][2] + fresh, rows[rel][3] + "+K1"]
        else:
            rows[rel] = [before, after, n, "K1"]
        if not dry:
            with open(p, "wb") as f:
                f.write(new)
        changed.append(rel)
    if not dry:
        sums = os.path.join(dst, "rules", "SHA256SUMS")
        if any(rel.startswith("rules/") for rel in changed) and os.path.isfile(sums):
            with open(sums, encoding="utf-8") as f:
                names = [line.split("  ", 1)[1].rstrip("\n") for line in f if line.strip()]
            with open(sums, "w", encoding="utf-8", newline="\n") as f:
                f.writelines("%s  %s\n" % (sha256_file(os.path.join(dst, "rules", x)), x) for x in names)
        left = files_with_account_name(dst, name)
        if left:
            raise RuntimeError("the account name is still in %d file(s) after rule K1" % len(left))
    return changed


def finish_filtered(dst, name, dry, mine, written):
    """The last step: the rows of this run (mine), the rows of an earlier run for files that this run did not
    write (kept only if the file is still the listed one), then rule K1, then the list is written."""
    rows = dict((r[0], [r[1], r[2], r[3], r[4]]) for r in mine)
    for rel, row in read_filtered(dst).items():
        if rel in written or rel in rows:
            continue
        p = os.path.join(dst, *rel.split("/"))
        if not os.path.isfile(p) or sha256_file(p) != row[1]:
            raise RuntimeError("%s lists %s, which is not that file any more: decide by hand" % (FILTERED_LIST, rel))
        rows[rel] = row
    changed = account_pass(dst, name, dry, rows)
    if not dry:
        write_filtered(dst, rows)
    by_rule = {}
    for row in rows.values():
        by_rule[row[3]] = by_rule.get(row[3], 0) + 1
    print("rule K1%s: the account name replaced in %d files" % (" (dry run: nothing written)" if dry else "", len(changed)))
    print("files deposited with lines changed, by rule: %s" % ", ".join("%s: %d" % kv for kv in sorted(by_rule.items())))
    return rows


class Assembler(object):
    def __init__(self, src, dst, dry, account_name=None):
        self.src, self.dst, self.dry, self.account_name = src, dst, dry, account_name
        self.copied, self.excluded, self.filtered, self.dedup = [], [], [], []
        self.origin = {}                     # deposited path -> (source file, lines changed by the filter)
        self.bytes = 0

    def _put(self, s, rel_dst, allow_filter=False, path_filter=False):
        if forbidden(os.path.basename(s)):
            raise RuntimeError("refusing to open %r (its name looks like a credential file)" % (s,))
        d = os.path.join(self.dst, *rel_dst.split("/"))
        with open(s, "rb") as f:
            raw = f.read()
        new, n = raw, 0
        if allow_filter and os.path.splitext(s)[1].lower() in TEXT_EXT:
            new, n = filter_weight_statistics(raw)
        if n:
            self.filtered.append((rel_dst, hashlib.sha256(raw).hexdigest(), hashlib.sha256(new).hexdigest(), n, "R1"))
        if path_filter:
            new, n = filter_local_paths(raw)
            if n:
                self.filtered.append((rel_dst, hashlib.sha256(raw).hexdigest(), hashlib.sha256(new).hexdigest(), n, "P1"))
        if not self.dry:
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if n:
                with open(d, "wb") as f:
                    f.write(new)
            else:
                shutil.copyfile(s, d)
        self.copied.append(rel_dst)
        self.origin[rel_dst] = (s, n)
        self.bytes += len(new)

    def copy_tree(self, rel_src, rel_dst, skip_dirs=("__pycache__",), skip_ext=(".pyc",), only=None):
        root = os.path.join(self.src, *rel_src.split("/"))
        if not os.path.isdir(root):
            raise RuntimeError("missing folder %s" % (root,))
        for dp, dn, fn in os.walk(root):
            dn[:] = sorted(x for x in dn if x not in skip_dirs)
            for f in sorted(fn):
                if f.lower().endswith(skip_ext):
                    continue
                rel = os.path.relpath(os.path.join(dp, f), root).replace("\\", "/")
                if only is not None and not only(rel):
                    continue
                self._put(os.path.join(dp, f), rel_dst + "/" + rel)

    def results_run(self, run):
        root = os.path.join(self.src, "kaggle", "resultados", run)
        other = os.path.join(self.src, "kaggle", "resultados", S4_SECOND) if run == S4_FIRST else None
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for f in sorted(fn):
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root).replace("\\", "/")
                parts = rel.split("/")
                listed = "resultados/%s/%s" % (run, rel)
                size = os.path.getsize(p)
                rule = None
                if any(RX_VENDOR_DIR.match(x) for x in parts[:-1]):
                    rule = "V1"
                elif any(RX_VENDOR_G_DIR.match(x) for x in parts[:-1]):
                    rule = "G1"
                elif RX_VENDOR_G_LOG.match(f) and "logs" in parts[:-1]:
                    rule = "G2"
                elif f in RAW_DUMP_FILES or any(x in RAW_DUMP_DIRS for x in parts[:-1]):
                    rule = "G3"
                elif RX_WEIGHT_LOG.match(f) and "logs" in parts[:-1]:
                    rule = "V2"
                elif f.endswith(".tar.gz"):
                    rule = "V3"
                elif size == 0:
                    rule = "Z0"
                elif f in SIZE_ONLY or f.endswith(".npz"):
                    rule = "S1"
                if rule:
                    self.excluded.append((listed, size, sha256_file(p), rule))
                    continue
                if other is not None and size >= DEDUP_MIN_BYTES:
                    q = os.path.join(other, *parts)
                    if os.path.isfile(q) and os.path.getsize(q) == size and sha256_file(q) == sha256_file(p):
                        self.dedup.append((listed, "resultados/%s/%s" % (S4_SECOND, rel), size, sha256_file(p)))
                        continue
                self._put(p, "results/" + listed, allow_filter=True)

    def rules(self):
        lines = []
        for f in RULE_FILES:
            self._put(os.path.join(self.src, f), "rules/" + f)
            twin = os.path.join(self.src, "kaggle", "dataset_code", f)
            if os.path.isfile(twin) and sha256_file(twin) != sha256_file(os.path.join(self.src, f)):
                raise RuntimeError("%s differs from the copy in the code dataset" % (f,))
            lines.append("%s  %s\n" % (sha256_file(os.path.join(self.src, f)), f))
        for f in APPENDED_RULE_FILES:
            work = os.path.join(self.src, f)
            twin = os.path.join(self.src, "kaggle", "dataset_code", f)
            with open(work, "rb") as a, open(twin, "rb") as b:
                w, t = a.read().replace(b"\r\n", b"\n"), b.read().replace(b"\r\n", b"\n")
            if not w.startswith(t.rstrip(b"\n")):
                raise RuntimeError("%s: the code dataset's copy is not the beginning of the working copy" % (f,))
            self._put(work, "rules/" + f)
            lines.append("%s  %s\n" % (sha256_file(work), f))
        if not self.dry:
            with open(os.path.join(self.dst, "rules", "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as fh:
                fh.writelines(lines)
        return lines

    def code(self):
        """src/ and vm/: exactly the files that the last run listed on Kaggle in its code_files_sha256.txt, each
        with the SHA-256 it listed.  The working folder also holds code written later, for a session that has
        not run: that code is not copied (it is counted and named)."""
        listing = os.path.join(self.src, "kaggle", "resultados", LAST_RUN, "ideaA_results_small", "code_files_sha256.txt")
        ran = {}
        with open(listing, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    digest, rel = line.split()
                    if rel.startswith(("src/", "vm/")):
                        ran[rel] = digest
        # the run's code hash (vm/run_measure_g.sh: sha256sum of the *.py and *.sh files of src/ and vm/, sorted by
        # path, piped to sha256sum), recomputed from the listing
        text = "".join("%s  %s\n" % (ran[r], r) for r in sorted(ran) if r.endswith((".py", ".sh")))
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != LAST_RUN_CODE_HASH:
            raise RuntimeError("the listing of %s does not give the code hash that the run recorded" % (LAST_RUN,))
        for rel in sorted(ran):
            p = os.path.join(self.src, "kaggle", "dataset_code", *rel.split("/"))
            if not os.path.isfile(p) or sha256_file(p) != ran[rel]:
                raise RuntimeError("%s is no longer the file that ran in the last session (it was changed or removed "
                                   "in the working folder): take it from the session's own copy" % (rel,))
            self._put(p, rel)
        later = []
        for sub in ("src", "src/tests", "vm"):
            folder = os.path.join(self.src, "kaggle", "dataset_code", *sub.split("/"))
            later += [sub + "/" + f for f in sorted(os.listdir(folder))
                      if os.path.isfile(os.path.join(folder, f)) and sub + "/" + f not in ran and not f.endswith(".pyc")]
        self.later_code = later
        return len(ran)

    def run(self):
        self.rules()
        self.code()
        for s, name in NOTEBOOKS:
            self._put(os.path.join(self.src, *s.split("/")), "notebooks/" + name)
        for run, _ in RUNS:
            self.results_run(run)
        # what travelled from the first to the second run of session 4 (the code dataset's session4_prior/)
        prior_ds = os.path.join(self.src, "kaggle", "dataset_code", "session4_prior")
        prior_dl = os.path.join(self.src, "kaggle", "resultados", PRIOR_RUN, "ideaA_session4_prior")
        for f in sorted(os.listdir(prior_ds)):
            p = os.path.join(prior_ds, f)
            twin = os.path.join(prior_dl, f)
            if not (os.path.isfile(twin) and sha256_file(twin) == sha256_file(p)):
                raise RuntimeError("session4_prior/%s is not the file downloaded from the first run" % (f,))
            if f in SIZE_ONLY:
                self.excluded.append(("dataset_code/session4_prior/" + f, os.path.getsize(p), sha256_file(p), "S1"))
            else:
                self._put(p, "results/dataset_code/session4_prior/" + f)
        for f in sorted(os.listdir(prior_dl)):
            p = os.path.join(prior_dl, f)
            if os.path.isfile(os.path.join(prior_ds, f)):
                continue
            self._put(p, "results/resultados/%s/ideaA_session4_prior/%s" % (PRIOR_RUN, f))
        for note in EARLIER_RUNS_NOTES:
            self._put(os.path.join(self.src, "kaggle", "dataset_code", note), "results/dataset_code/" + note)
        tar = os.path.join(self.src, "kaggle", "resultados", PRIOR_RUN, "ideaA_session4_prior.tar.gz")
        if os.path.isfile(tar):
            self.excluded.append(("resultados/%s/ideaA_session4_prior.tar.gz" % (PRIOR_RUN,), os.path.getsize(tar),
                                  sha256_file(tar), "V3"))
        self.later_inputs()
        self.pairs_code()
        for f in REPORTS:
            self._put(os.path.join(self.src, "reports", f), "docs/session_reports/" + f, path_filter=f in PATH_FILTERED_REPORTS)
        for source, rel_dst in PAPER_FILES:
            self._put(os.path.join(self.src, *source.split("/")), rel_dst)
        self.paper_comment()
        self.prune()
        self.session_inputs()
        self.write_lists()
        self.last_step()

    def last_step(self):
        """Rule K1 and results/FILTERED_FILES.tsv.  In a dry run nothing was copied, so the release folder is
        not the one this run describes: the rule is not tried."""
        if self.dry:
            print("dry run: rule K1 not tried (use --only-account-name --dry-run on the release folder)")
            self.rows = dict((r[0], [r[1], r[2], r[3], r[4]]) for r in self.filtered)
        else:
            self.rows = finish_filtered(self.dst, self.account_name, False, self.filtered, set(self.copied))

    def pairs_code(self):
        """src_pairs_d9/: the study's own files; every other file of its code dataset must be the deposit's."""
        base = os.path.join(self.src, *PAIRS_CODE.split("/"))
        for sub in ("src", "src/tests", "vm"):
            for f in sorted(os.listdir(os.path.join(base, *sub.split("/")))):
                rel = sub + "/" + f
                p = os.path.join(base, *rel.split("/"))
                if not os.path.isfile(p) or f.endswith(".pyc") or rel in PAIRS_OWN:
                    continue
                q = os.path.join(self.src, "kaggle", "dataset_code", *rel.split("/"))
                if not os.path.isfile(q) or sha256_file(q) != sha256_file(p):
                    raise RuntimeError("%s/%s is not the file of the deposit's code" % (PAIRS_CODE, rel))
        for rel in PAIRS_OWN:
            self._put(os.path.join(base, *rel.split("/")), "src_pairs_d9/" + rel[len("src/"):])

    def later_inputs(self):
        """The input folders of sessions 5 to 7 and of measurement G in the code dataset: each file is located among
        the files already copied (same bytes); a file not found is copied to results/dataset_code/<folder>/, or,
        if larger than INPUT_COPY_MAX_BYTES, listed with rule S1."""
        by_digest = {}
        for rel in self.copied:
            origin, changed = self.origin[rel]
            if rel.startswith("results/") and not changed:
                by_digest.setdefault(sha256_file(origin), rel)
        self.later_rows = []
        for folder in LATER_INPUT_FOLDERS:
            base = os.path.join(self.src, "kaggle", "dataset_code", folder)
            for dp, dn, fn in os.walk(base):
                dn.sort()
                for f in sorted(fn):
                    p = os.path.join(dp, f)
                    rel = folder + "/" + os.path.relpath(p, base).replace("\\", "/")
                    digest = sha256_file(p)
                    if digest in by_digest:
                        self.later_rows.append((rel, digest, by_digest[digest]))
                    elif os.path.getsize(p) > INPUT_COPY_MAX_BYTES:
                        self.excluded.append(("dataset_code/" + rel, os.path.getsize(p), digest, "S1"))
                        self.later_rows.append((rel, digest, "NOT COPIED (size; listed in EXCLUDED_FILES.tsv)"))
                    else:
                        self._put(p, "results/dataset_code/" + rel)
                        self.later_rows.append((rel, digest, "results/dataset_code/" + rel))

    def prune(self):
        """src/, vm/ and paper/ of the deposit are exactly what this run wrote there: a file left by an earlier
        assembly that is no longer in the lists is removed (inside the release folder only)."""
        self.pruned = []
        written = set(self.copied)
        for top in ("src", "vm", "paper"):
            root = os.path.join(self.dst, top)
            if not os.path.isdir(root):
                continue
            for dp, dn, fn in os.walk(root):
                for f in fn:
                    rel = os.path.relpath(os.path.join(dp, f), self.dst).replace("\\", "/")
                    if rel in PRUNE_KEEP:
                        print("kept, not written by this tool (decide whether it belongs here): %s" % rel)
                        continue
                    if rel not in written and "__pycache__" not in rel:
                        self.pruned.append(rel)
                        if not self.dry:
                            os.remove(os.path.join(dp, f))

    def paper_comment(self):
        """Rule M1: one comment line of the copy of paper/main.tex; the same filter is applied to the record of the
        audit (paper/supplement_record.tex), which may hold no such line."""
        if self.dry:
            return
        path = os.path.join(self.dst, "paper", "supplement_record.tex")
        if os.path.isfile(path):
            with open(path, "rb") as f:
                raw = f.read()
            old, new = PAPER_COMMENT
            if old.findall(raw):
                with open(path, "wb") as f:
                    f.write(old.sub(new, raw))
                print("paper/supplement_record.tex: %d comment line(s) shortened (rule M1)" % len(old.findall(raw)))
            else:
                print("paper/supplement_record.tex: no line of rule M1")
        path = os.path.join(self.dst, "paper", "main.tex")
        with open(path, "rb") as f:
            raw = f.read()
        old, new = PAPER_COMMENT
        if len(old.findall(raw)) == 1:
            with open(path, "wb") as f:
                f.write(old.sub(new, raw))
            print("paper/main.tex: one comment line shortened (rule M1)")
        elif raw.count(new) != 1:
            raise RuntimeError("paper/main.tex: the comment line of rule M1 was not found; read the source again")

    def session_inputs(self):
        """The small result files that each later session carried as inputs (code dataset, session*_inputs/):
        where the same bytes are in results/."""
        rows = []
        rename = {"compare_accurate_d13_summary.json": "compare_accurate_d13/compare_summary.json",
                  "compare_fast_d9_summary.json": "compare_fast_d9/compare_summary.json",
                  "fast_d9_T9_scan_summary.json": "scan_fast_d9/fast_d9_T9_summary.json"}
        for folder in ("session1_inputs", "session2_inputs", "session3_inputs"):
            base = os.path.join(self.src, "kaggle", "dataset_code", folder)
            for f in sorted(os.listdir(base)):
                digest = sha256_file(os.path.join(base, f))
                found = ""
                want = rename.get(f, f)
                for rel in self.copied:
                    if rel.startswith("results/") and rel.endswith("/" + want):
                        origin, changed = self.origin[rel]
                        if not changed and sha256_file(origin) == digest:
                            found = rel
                            break
                rows.append((folder + "/" + f, digest, found or "NOT FOUND IN results/"))
        self.inputs = rows + list(self.later_rows)

    def write_lists(self):
        def w(name, header, rows):
            if self.dry:
                return
            p = os.path.join(self.dst, "results", name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write("\t".join(header) + "\n")
                for r in rows:
                    f.write("\t".join(str(x) for x in r) + "\n")
        w("EXCLUDED_FILES.tsv", ("path (relative to the author's kaggle/ folder)", "bytes", "sha256", "rule"),
          sorted(self.excluded))
        # FILTERED_FILES.tsv is written by last_step(), after rule K1
        w("DEDUPLICATED.tsv", ("path not copied", "identical file that is in results/", "bytes", "sha256"),
          sorted(self.dedup))
        w("SESSION_INPUTS.tsv", ("file in the code dataset", "sha256", "the same bytes in this deposit"), self.inputs)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    src, dst = os.path.abspath(argv[1]), os.path.abspath(argv[2])
    dry = "--dry-run" in argv[3:]
    name = argv[argv.index("--account-name") + 1] if "--account-name" in argv[3:-1] else None
    account_pattern(name)                                  # refuses to go on without the name (rule K1)
    if "--only-account-name" in argv[3:]:
        rows = read_filtered(dst)
        changed = account_pass(dst, name, dry, rows)
        if not dry:
            write_filtered(dst, rows)
        by_folder = {}
        for rel in changed:
            top = "/".join(rel.split("/")[:2]) if rel.count("/") > 1 else rel.split("/")[0]
            by_folder[top] = by_folder.get(top, 0) + 1
        print("rule K1%s: the account name replaced in %d files (%s)" % (
            " (dry run: nothing written)" if dry else "", len(changed),
            ", ".join("%s: %d" % kv for kv in sorted(by_folder.items()))))
        print("now run tools/build_data.py, tools/make_inventory.py and tools/make_manifest.py")
        return 0
    a = Assembler(src, dst, dry, name)
    if "--only-rules" in argv[3:]:
        a.rules()
        a.last_step()
        if not dry:
            with open(os.path.join(dst, "rules", "SHA256SUMS"), encoding="utf-8") as f:
                print(f.read().rstrip())
        print("rules/ refreshed%s; now run tools/make_manifest.py" % (" (dry run: nothing written)" if dry else ""))
        return 0
    a.run()
    by_rule = {}
    for _, size, _, rule in a.excluded:
        n, b = by_rule.get(rule, (0, 0))
        by_rule[rule] = (n + 1, b + size)
    print("copied %d files, %.1f MB%s" % (len(a.copied), a.bytes / 1e6, " (dry run: nothing written)" if dry else ""))
    for rule in sorted(by_rule):
        print("excluded by %s: %d files, %.1f MB" % (rule, by_rule[rule][0], by_rule[rule][1] / 1e6))
    print("code that ran in the last session: copied; %d later files of the working folder NOT copied%s"
          % (len(a.later_code), (": " + ", ".join(a.later_code)) if a.later_code else ""))
    print("deposited with lines changed: %d files, %d lines" % (len(a.rows), sum(r[2] for r in a.rows.values())))
    print("deduplicated: %d files, %.1f MB" % (len(a.dedup), sum(r[2] for r in a.dedup) / 1e6))
    missing = [r for r in a.inputs if r[2].startswith("NOT")]
    print("session inputs located in results/: %d of %d" % (len(a.inputs) - len(missing), len(a.inputs)))
    for r in missing:
        print("   not located:", r[0], "--", r[2])
    print("input files of later sessions copied to results/dataset_code/: %d"
          % sum(1 for r in a.later_rows if r[2] == "results/dataset_code/" + r[0]))
    print("files of an earlier assembly removed from src/, vm/, paper/: %d%s"
          % (len(a.pruned), (": " + ", ".join(a.pruned)) if a.pruned else ""))
    for run, why in SKIPPED_RUNS:
        print("run folder not taken: %s (%s)" % (run, why))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except RuntimeError as stop:
        print("STOPPED: %s" % stop)
        sys.exit(2)
