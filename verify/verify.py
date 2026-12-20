#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify.py -- checks the deposit at three levels.  Python 3.11 or later.

    python verify/verify.py --level {0,1,2} [--data DIR] [--weights-fast PATH] [--weights-accurate PATH]
                            [--only-model fast|accurate] [--sample-accurate N --seed S] --report REPORT.json

    python -I -B verify/verify.py --level 0 --report level0.json
    python -B    verify/verify.py --level 1 --report level1.json
    python -B    verify/verify.py --level 2 --weights-fast F.safetensors --weights-accurate A.safetensors --report level2.json

--data DIR   the folder of the data files (default: the data/ folder of this deposit, found from the place
             of this script, so that the command works from any working directory).
--report     where the JSON report is written (default: verify/reports/level<N>_report.json).

LEVEL 0  standard library only, seconds.  No simulation, no decoder, no network.
         - every file is the one listed in MANIFEST.sha256 and data/MANIFEST.sha256;
         - the rules and plans have the digests that the sessions recorded; the code is the code that ran;
         - no account name: the owner of the Kaggle datasets and notebooks is written KAGGLE_ACCOUNT in every file
           (the files changed are listed in results/FILTERED_FILES.tsv with the SHA-256 of the stored file; with
           --account-name NAME the files changed by that rule alone are compared with it byte for byte);
         - the stored results are the files the sessions listed, minus the documented exclusions;
         - data/ is exactly what tools/build_data.py writes from results/;
         - where the folder retraining/ is present (the registered fine-tuning study): the checks of
           verify/verify_study.py against its registration, one line each;
         - the data files are consistent with themselves;
         - the tables, the figure coordinates and the numbers of the paper's text are recomputed and compared
           (checks are named by the label of the figure or table, which does not change when they are renumbered);
         - the paper's own scripts regenerate paper/data, the table of three-fault sets and the data of the
           worked example byte for byte.

LEVEL 1  needs numpy, stim and pymatching (no weight file, no graphics card), minutes.
         For every certified set (Fast model at d = 9, 11 and 13; Accurate model at d = 13): rebuilds the
         circuit and the detector error models with src/circuit.py, recomputes the syndrome and the logical
         flip of the set from its members, and recomputes the exact-weight certificate with
         src/exact_matching.py for the raw and the residual syndromes at each p where the set is certified.
         Compared with the stored values: the verdict and the classes exactly, the four class weights to
         1e-9 relative.  Since 2026-11-28 also the sets of stages 4 to 6 (Fast model: the 184 of the search
         at d = 13, the 256 of d = 17, the 66 of d = 21 at p = 0.006); --only-stages takes those only.

LEVEL 2  needs level 1's packages, gmpy2, mpmath and the weight files, which are NOT in the deposit: the user
         downloads them from Hugging Face under NVIDIA's licence.  Their SHA-256 is checked first and the
         script stops (exit code 2) if a file is missing or is another file.  For each selected set it
         recomputes the network's decisions in double precision (src/model.py through src/pipeline.py) and
         the interval certificate (src/certify_interval.py, MPFR through gmpy2).  Compared with the stored
         values: the residual syndrome, the logical frame and the number of accepted proposals exactly (and
         their text where the stored results keep it), "holds" exactly, the smallest |logit| to 1e-9 relative.
         Two forward passes of the copy per set: one in double precision, one in interval arithmetic.
         Selection: --only-model fast takes every certified set of the Fast model (490 + 11 + 1);
         --only-model accurate the Accurate model's; without it, both.  For the Accurate model,
         --sample-accurate N --seed S takes the sets whose positions, in the order of
         data/certified_accurate_d13.json (first set = 0), are
             numpy.random.default_rng(S).choice(M, N, replace=False)        (M = the number of sets of the file)
         and processes them in increasing position.  The sets run in chunks of --chunk (25) in fresh
         processes, because the interval certificate keeps about 0.1 GB of memory per set of the Accurate model.
         --only-stages (added 2026-11-28, rules of PLAN_VERIFICACION_NIVEL2.md) takes exactly the 506 sets of
         stages 4 to 6 (Fast model: 184 at d = 13, 256 at d = 17, 66 at d = 21) and nothing else; the decisions
         do not depend on p, so each set is compared once.  --passes-left N refuses to run if the selection needs
         more than N passes.  The report counts the passes made (extra.forward_passes), process by process.

Each level prints one line per check and a PASS / FAIL summary, and writes a JSON report: the checks, and at
levels 1 and 2 one entry per set with what was compared and the result, with the versions of Python and of
the packages.  Exit code: 0 = everything selected passed; 1 = at least one mismatch; 2 = the level could not
run (a package or a weight file is missing, or a weight file has another SHA-256).

Levels 1 and 2 read the data folder and import src/ only; they need no other file.  They were written without
being run: docs/REPRODUCE.md says when and where they were first run.
"""
import argparse
import csv
import fractions
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = [os.path.join(ROOT, "data")]                  # --data replaces it
PS = ("0.003", "0.006")
VARIANTS = ("mine_f64", "nvidia_fp64", "asshipped", "asshipped_nocompile", "runner_compile1", "runner_compile0")
CERTIFIED_FILES = ("certified_fast_d9.json", "certified_fast_d11.json", "certified_fast_d13.json",
                   "certified_accurate_d13.json")
# stages 4, 5 and 6 of the paper (sessions 5B, 6, 7; added 2026-11-28): checked at level 0 and recomputed at
# level 1; level 2 does not select them (its selection is unchanged)
STAGE_FILES = ("certified_fast_d13_search.json", "certified_fast_d17.json", "certified_fast_d21.json")
REL_TOL = 1e-9                                           # class weights (level 1) and smallest |logit| (level 2)

# No digest of a rule or of a plan is typed in this script.  rules/SHA256SUMS is written from the files of
# rules/ by the tools; level 0 compares the files with it, and with the digests that each session recorded on
# Kaggle (STATUS.json of its results, and the session's own list of the code that ran).
RULES_FILE = "REGLAS_DE_PARADA.md"
PLAN_OF_RUN = {"S2": "PLAN_SESION_2.md", "S3first": "PLAN_SESION_3.md", "S3": "PLAN_SESION_3.md",
               "S4a": "PLAN_SESION_4.md", "S4": "PLAN_SESION_4.md",
               # added 2026-11-28
               "S5A": "PLAN_SESION_5.md", "S5B": "PLAN_SESION_5.md", "S6": "PLAN_SESION_6.md",
               "S7A": "PLAN_SESION_7.md", "S7B": "PLAN_SESION_7.md", "F": "PLAN_MEDIDA_F.md",
               "GT": "PLAN_MEDIDA_G.md", "GA": "PLAN_MEDIDA_G.md", "GB": "PLAN_MEDIDA_G.md", "GC": "PLAN_MEDIDA_G.md"}
# runs that recorded the digest of an earlier text of their plan (the plan received dated changes before the
# run that counts); level 0 names the digest, as information
EARLIER_PLAN_TEXT = {"S5A1": "PLAN_SESION_5.md", "S5A2": "PLAN_SESION_5.md", "S5B1": "PLAN_SESION_5.md"}
LAST_RUN = "GC"                                          # src/ and vm/ are the code that this run listed
# the weight files (paper/supplement_record.tex): published name, bytes, SHA-256.  They are not in the deposit.
WEIGHTS = {
    "fast": ("ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors", 1826360,
             "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"),
    "accurate": ("ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors", 3596688,
                 "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"),
}
# versions of the packages in the runs (paper, sec:copy)
PACKAGES = {"numpy": "2.1.3", "stim": "1.16.0", "pymatching": "2.4.0", "gmpy2": "2.2.1", "mpmath": "1.3.0"}
# detectors and mechanisms per basis (paper, sec:setting and app:repro)
MODEL_SIZES = {9: (720, {"X": 11899, "Z": 11898}), 11: (1320, {"X": 23214, "Z": 23213}),
               13: (2184, {"X": 40073, "Z": 40072})}
RUNS = {
    "S1": "results/resultados/2026-11-17_154931/ideaA_results_small",
    "S2": "results/resultados/2026-11-18_144215_sesion2/ideaA_results_small",
    "S3first": "results/resultados/2026-11-19_204218_sesion3/ideaA_results_small",
    "S3": "results/resultados/2026-11-19_211645_sesion3/ideaA_results_small",
    "S4a": "results/resultados/2026-11-20_182753_sesion4/ideaA_results_small",
    "S4": "results/resultados/2026-11-20_225137_sesion4/ideaA_results_small",
    # added 2026-11-28: the runs of sessions 5 to 7 and of measurements F and G that wrote STATUS.json and
    # FILES_COPIED.tsv (test runs and analyses without them are in results/ but are not listed here)
    "S5A1": "results/resultados/2026-11-21_122622_sesion5a/ideaA_results_small",
    "S5A2": "results/resultados/2026-11-21_124207_sesion5a/ideaA_results_small",
    "S5A": "results/resultados/2026-11-21_175034_sesion5a/ideaA_results_small",
    "S5B1": "results/resultados/2026-11-21_160601_sesion5b/ideaA_results_small",
    "S5B": "results/resultados/2026-11-21_233515_sesion5b/ideaA_results_small",
    "S6": "results/resultados/2026-11-25_174319_sesion6/ideaA_results_small",
    "S7A": "results/resultados/2026-11-26_043712_sesion7a/ideaA_results_small",
    "S7B": "results/resultados/2026-11-26_152851_sesion7b/ideaA_results_small",
    "F": "results/resultados/2026-11-26_145359_medidaF/ideaA_results_small",
    "GT": "results/resultados/2026-11-27_114241_medidaG_t/ideaA_results_small",
    "GA": "results/resultados/2026-11-27_182404_medidaG_a/ideaA_results_small",
    "GB": "results/resultados/2026-11-27_222329_medidaG_b/ideaA_results_small",
    "GC": "results/resultados/2026-11-28_034748_medidaG_c/ideaA_results_small",
}
LARGE_ARCHIVE = "results/LARGE_FILES.zip"
# files of paper/data that are a script's output followed by a dated note written by hand (the note must contain
# this text); found on 2026-11-28
RECORD_FILE = "paper/supplement_record.tex"
RECORD = [""]                                            # its squeezed text, read by check_paper
NOTES_APPENDED_BY_HAND = {"paper/data/numbers_for_text.md": "## Session 5, part A (2026-11-21)"}
NOT_IN_MANIFEST = ("MANIFEST.sha256",)
SKIP_DIRS = (".git", "__pycache__", "reports", ".pytest_cache")
FORBIDDEN_EXT = (".safetensors", ".npz", ".npy", ".pt", ".pth", ".onnx", ".tar", ".gz", ".zip", ".yaml", ".h5")
# the arrays of the fine-tuning study: allowed in retraining/ only, and every array of every file has one of these
# names (failure flags of the shots with their counts; the converted training rows; the matched-set search)
STUDY_ARRAYS = re.compile(r"^(?:pipe|pm|w|empty|corr|shots|raw_events|res_events|case_id|basis|split|trainX|trainY"
                          r"|fin\d+_\d+\.\d+|base_\d+\.\d+|min_abs\d+|X|Z|[XZ]_is_certified|[XZ]_is_h1|rank|i|j"
                          r"|reason|obs|pre_L_screen|pre_L_f\d+|delta_near|delta_all|flips_inside)\.npy$")
RX_VENDOR_DIR = re.compile(r"^(?:smoke_)?ref_[A-Za-z0-9_]*$")
# a path of a personal machine: a Windows or WSL user profile, or a home folder (written in pieces, so that
# this line does not match itself)
RX_LOCAL_PATH = re.compile(r"(?i)(?:\b[a-z]:[\\/]+users[\\/]|/mnt/[a-z]/users/|/c/" + r"users/|/home/[a-z0-9_.-]+/)")
RX_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
RX_SECRET = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{10,})\b")
# The owner of a Kaggle dataset or notebook: in a path of Kaggle's machines, and in an identifier
# <owner>/ideaa-...  In the deposit the owner is written ACCOUNT_TOKEN (rule K1 of tools/assemble_release.py).
RX_OWNER = re.compile(r"/kaggle/input/(?:datasets|notebooks)/([A-Za-z0-9_-]+)/")
RX_OWNER_ID = re.compile(r"([A-Za-z0-9_.-]+)/ideaa-")
RX_NOT_AN_OWNER = re.compile(r"^(?:input|working|20\d\d-\d\d-\d\d_[A-Za-z0-9_]+"          # a folder before "/ideaa-"
                             r"|s|\.|attempt\d+|pairs_d9_model|pairs-d9-a\ds\d+-[a-z0-9]+|a5v3_conversion_[0-9-]+"
                             r"|first-account)$")                       # "%s/ideaa-"; a name invented in a test
ACCOUNT_TOKEN = "KAGGLE_ACCOUNT"
ACCOUNT_TOKENS = {ACCOUNT_TOKEN, "OTHER_KAGGLE_ACCOUNT", "ACCOUNT", "ACCOUNT2", "ACCOUNT3"}        # rules K1 and K2
ACCOUNT_NAME = [None]                                    # --account-name (the author's own check; never stored)
FILTER_RULES = ("R1", "P1", "K1", "R1+K1", "P1+K1")
RX_WEIGHT_STAT = re.compile(r"^\s*(?:\|\s*)?net\.\d+(?:\.(?:weight|bias)\s+\S+\s+\([^)]*\)\s+\d+|\s+\d+\s+\d+)"
                            r"(?:\s+[-+]?[0-9.]+(?:[eE][-+]?\d+)?){3}\s*$", re.M)
ALLOWED_EMAILS = {"ngbonillav@unal.edu.co"}
TEXT_EXT = {".md", ".txt", ".jsonl", ".diff", ".env", ".json", ".csv", ".tsv", ".py", ".sh", ".log", ".tex", ".bib", ".rc", ".cff", ".yml",
            ".sha256", ""}


# ---------------------------------------------------------------------------------------------------------
# small tools
# ---------------------------------------------------------------------------------------------------------

def P(*parts):
    """A path of the deposit."""
    return os.path.join(ROOT, *[x for p in parts for x in p.split("/")])


def D(name):
    """A path of the data folder."""
    return os.path.join(DATA_DIR[0], *name.split("/"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def around(text, word, before, after):
    """The pieces of text around every occurrence of a plain word."""
    i = text.find(word)
    while i >= 0:
        yield text[max(0, i - before): i + len(word) + after]
        i = text.find(word, i + len(word))


def lines_with(text, word):
    """The lines of text that contain a plain word."""
    i = text.find(word)
    while i >= 0:
        start = text.rfind("\n", 0, i) + 1
        end = text.find("\n", i)
        end = len(text) if end < 0 else end
        yield text[start:end].rstrip("\r")
        i = text.find(word, end)


def jload(rel):
    with open(P(rel), encoding="utf-8") as f:
        return json.load(f)


def dload(name):
    with open(D(name), encoding="utf-8") as f:
        return json.load(f)


def read_tsv(rel):
    with open(P(rel), encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    return rows[0], rows[1:]


def filtered_files():
    """{deposited path: (SHA-256 of the stored file, SHA-256 of the deposited file, rule)}: the files deposited
    with lines changed (results/FILTERED_FILES.tsv; the rules are written in tools/assemble_release.py)."""
    _, rows = read_tsv("results/FILTERED_FILES.tsv")
    return dict((r[0], (r[1], r[2], r[4])) for r in rows)


def stored_sha256(rel, filtered):
    """The SHA-256 of the stored file behind a deposited file: the file's own, or, for a file deposited with
    lines changed, the one listed in FILTERED_FILES.tsv (None if the deposited file is not the listed one)."""
    mine = sha256_file(P(rel))
    if rel in filtered:
        return filtered[rel][0] if filtered[rel][1] == mine else None
    return mine


def tree_files():
    """Every file of the deposit (path with '/'), without the folders of SKIP_DIRS."""
    out = []
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = sorted(d for d in dn if d not in SKIP_DIRS)
        for f in sorted(fn):
            out.append(os.path.relpath(os.path.join(dp, f), ROOT).replace("\\", "/"))
    return out


def rel_diff(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


class Report(object):
    def __init__(self, level):
        self.level, self.rows, self.t0 = level, [], time.time()
        self.sets, self.packages, self.extra = [], {}, {}

    def add(self, group, name, ok, detail=""):
        """One check: ok is True (PASS), False (FAIL) or the words INFO / SKIP."""
        status = "PASS" if ok is True else ("FAIL" if ok is False else str(ok))
        self.rows.append({"group": group, "check": name, "status": status, "detail": str(detail)})
        print("[%s] %-18s %s%s" % (status, group, name, (" -- " + str(detail)) if detail else ""))
        sys.stdout.flush()
        return ok is True

    def add_set(self, entry, ok):
        """One certified set: what was compared (entry) and the result."""
        entry["result"] = "PASS" if ok else "FAIL"
        self.sets.append(entry)
        if not ok:
            rest = dict((k, v) for k, v in entry.items() if k not in ("label", "file"))
            print("[FAIL] set %s of %s: %s" % (entry.get("label"), entry.get("file"), json.dumps(rest, sort_keys=True)[:700]))
            sys.stdout.flush()
        return ok

    def count(self, status):
        return sum(1 for r in self.rows if r["status"] == status)

    def finish(self, path):
        n_pass, n_fail = self.count("PASS"), self.count("FAIL")
        sets_failed = sum(1 for e in self.sets if e["result"] != "PASS")
        verdict = "PASS" if n_fail == 0 and n_pass > 0 and sets_failed == 0 else "FAIL"
        out = {"deposit_check": "level %d" % self.level, "verdict": verdict,
               "summary": {"PASS": n_pass, "FAIL": n_fail, "INFO": self.count("INFO"), "SKIP": self.count("SKIP"),
                           "sets_compared": len(self.sets), "sets_failed": sets_failed},
               "python": sys.version.split()[0], "platform": sys.platform, "packages": self.packages,
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.t0)),
               "seconds": round(time.time() - self.t0, 1), "checks": self.rows, "sets": self.sets}
        out.update(self.extra)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
        print("")
        print("LEVEL %d: %s  (%d checks passed, %d failed, %d informative, %d skipped; %d sets compared, %d failed; %.1f s)"
              % (self.level, verdict, n_pass, n_fail, self.count("INFO"), self.count("SKIP"), len(self.sets),
                 sets_failed, time.time() - self.t0))
        print("report: %s" % (path,))
        return 0 if verdict == "PASS" else 1


# ---------------------------------------------------------------------------------------------------------
# LEVEL 0
# ---------------------------------------------------------------------------------------------------------

def read_manifest(path):
    listed = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                digest, rel = line.rstrip("\n").split("  ", 1)
                listed[rel] = digest
    return listed


def large_files():
    """{path: SHA-256} of the result files that are not in the Git repository (results/LARGE_FILES.tsv)."""
    if not os.path.isfile(P("results/LARGE_FILES.tsv")):
        return {}
    _, rows = read_tsv("results/LARGE_FILES.tsv")
    return dict((r[0], r[2]) for r in rows)


def large_absent():
    return sorted(rel for rel in large_files() if not os.path.isfile(P(rel)))


def check_manifests(rep):
    g = "manifest"
    files = tree_files()
    large = large_files()
    if not os.path.isfile(P("MANIFEST.sha256")):
        rep.add(g, "MANIFEST.sha256 exists", False, "write it with tools/make_manifest.py")
    else:
        listed = read_manifest(P("MANIFEST.sha256"))
        present = set(f for f in files if f not in NOT_IN_MANIFEST and f not in large)
        missing = sorted(set(listed) - present)
        extra = sorted(present - set(listed))
        rep.add(g, "every listed file is present (%d listed)" % len(listed), not missing, ", ".join(missing[:5]))
        rep.add(g, "no file outside the list", not extra, ", ".join(extra[:5]))
        bad = [rel for rel in sorted(set(listed) & present) if sha256_file(P(rel)) != listed[rel]]
        rep.add(g, "SHA-256 of every listed file", not bad, ", ".join(bad[:5]))
    # the large result files: in the repository as members of one archive, as plain files after "unpack"
    bad, members = [], set()
    if os.path.isfile(P(LARGE_ARCHIVE)):
        with zipfile.ZipFile(P(LARGE_ARCHIVE)) as z:
            members = set(z.namelist())
            for rel in sorted(members & set(large)):
                h = hashlib.sha256()
                with z.open(rel) as src:
                    for block in iter(lambda: src.read(1 << 20), b""):
                        h.update(block)
                if h.hexdigest() != large[rel]:
                    bad.append(rel)
    rep.add(g, "%s holds the %d large result files of results/LARGE_FILES.tsv, each with its listed SHA-256, and nothing else"
            % (LARGE_ARCHIVE, len(large)), bool(large) and members == set(large) and not bad,
            ", ".join(bad[:3] or sorted(members ^ set(large))[:3]))
    here = [rel for rel in sorted(large) if os.path.isfile(P(rel))]
    bad = [rel for rel in here if sha256_file(P(rel)) != large[rel]]
    rep.add(g, "large result files unpacked: %d of %d, each with its listed SHA-256" % (len(here), len(large)),
            not bad, ", ".join(bad[:5]))
    if len(here) < len(large):
        rep.add(g, "large result files that are not unpacked", "INFO",
                "%d files: the checks that read them are skipped; to run every check: "
                "python -I -B tools/large_results.py unpack" % (len(large) - len(here)))
    with open(P(".gitignore"), encoding="utf-8") as f:
        ignored = set(line.strip().lstrip("/") for line in f)
    rep.add(g, ".gitignore keeps the large result files out of the Git repository", set(large) <= ignored,
            ", ".join(sorted(set(large) - ignored)[:3]))
    d_listed = read_manifest(D("MANIFEST.sha256"))
    d_present = set()
    for dp, _, fn in os.walk(DATA_DIR[0]):
        d_present.update(os.path.relpath(os.path.join(dp, f), DATA_DIR[0]).replace("\\", "/") for f in fn)
    d_present.discard("MANIFEST.sha256")
    bad = [rel for rel in sorted(d_listed) if rel not in d_present or sha256_file(D(rel)) != d_listed[rel]]
    rep.add(g, "data/MANIFEST.sha256: %d data files" % len(d_listed), not bad and d_present == set(d_listed),
            ", ".join(bad[:5] or sorted(d_present ^ set(d_listed))[:5]))


def check_exclusions(rep):
    """Nothing of the vendor, no credential, no path of a personal machine."""
    g = "exclusions"
    files = tree_files()
    # one archive is allowed: the audit's own large result files, whose members are checked one by one
    # and the arrays of the fine-tuning study, whose names are checked one by one
    arrays = [f for f in files if f.startswith("retraining/") and f.endswith(".npz")]
    bad = [f for f in files if os.path.splitext(f)[1].lower() in FORBIDDEN_EXT and f != LARGE_ARCHIVE
           and f not in set(arrays)]
    rep.add(g, "no weight file, archive, array or configuration dump outside results/LARGE_FILES.zip and the arrays of "
               "retraining/",
            not bad, ", ".join(bad[:5]))
    if arrays:
        bad = []
        for f in arrays:
            with zipfile.ZipFile(P(f)) as z:
                bad += ["%s in %s" % (m, f) for m in z.namelist() if not STUDY_ARRAYS.match(m)]
        rep.add(g, "the %d array files of retraining/ hold the arrays of the study and nothing else" % len(arrays),
                not bad, ", ".join(bad[:5]))
    bad = [f for f in files if any(RX_VENDOR_DIR.match(part) for part in f.split("/")[:-1])
           or os.path.basename(f) == "circuit_nvidia_raw.txt"]
    rep.add(g, "no folder of vendor reference dumps (ref_*)", not bad, ", ".join(bad[:5]))
    bad = [f for f in files if any(s in os.path.basename(f).lower() for s in ("api-key", "apikey", "token", "kaggle.json"))]
    rep.add(g, "no file named like a credential", not bad, ", ".join(bad[:5]))
    # The patterns are applied to the neighbourhood of a plain word that each of them needs ("users", "@",
    # "hf_", "net.", ...): a plain search is fast, and the result files are 220 MB of text.
    paths, mails, secrets, stats, n_owner, other_owner, named, placeholders = [], [], [], [], 0, [], [], []
    name = (ACCOUNT_NAME[0] or "").lower()
    for f in files:
        if os.path.splitext(f)[1].lower() not in TEXT_EXT:
            continue
        text = read_bytes(P(f)).decode("utf-8", errors="replace")
        low = text.lower()
        if any(RX_LOCAL_PATH.search(piece) for word in ("users", "/home/") for piece in around(low, word, 12, 80)):
            paths.append(f)
        for found in sorted(set(x for piece in around(text, "@", 70, 80) for x in RX_EMAIL.findall(piece))):
            if (found.lower() not in ALLOWED_EMAILS and not found.startswith("RT@")       # RT@...: a macro of the paper
                    and not found.lower().endswith(".gserviceaccount.com")):               # an agent of the cloud
                mails.append("%s in %s" % (found, f))
        if any(RX_SECRET.search(piece) for word in ("hf_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "KGAT_")
               for piece in around(text, word, 2, 80)):
            secrets.append(f)
        if any(RX_WEIGHT_STAT.match(line) for line in lines_with(text, "net.")):
            stats.append(f)
        found = RX_OWNER.findall(text) + [x for piece in around(text, "/ideaa-", 60, 0) for x in RX_OWNER_ID.findall(piece)
                                          if not RX_NOT_AN_OWNER.match(x)]
        n_owner += bool(found)
        if set(found) - ACCOUNT_TOKENS:
            other_owner.append(f)
        if name and name in low:
            named.append(f)
        if f != "verify/verify.py" and ("TO-BE-ADDED" in text or "XXXX.XXXXX" in text):
            placeholders.append(f)
    rep.add(g, "placeholders of identifiers that do not exist yet (DOI, arXiv, dates)", "INFO",
            "%d files: %s" % (len(placeholders), ", ".join(placeholders)))
    rep.add(g, "no absolute path of a personal machine", not paths, ", ".join(paths[:5]))
    rep.add(g, "no e-mail address other than the author's public one", not mails, "; ".join(mails[:5]))
    rep.add(g, "no string shaped like an access token", not secrets, ", ".join(secrets[:5]))
    rep.add(g, "no table of per-tensor statistics of the weight files", not stats, ", ".join(stats[:5]))
    rep.add(g, "no account name: the owner of every Kaggle dataset and notebook is written %s" % ACCOUNT_TOKEN,
            not other_owner, "an owner is written in %d files%s"
            % (n_owner, "; another owner in: " + ", ".join(other_owner[:5]) if other_owner else ""))
    if name:
        for f in files:                                  # also the files that are not text, and the archive
            if os.path.splitext(f)[1].lower() not in TEXT_EXT and name.encode("utf-8") in read_bytes(P(f)).lower():
                named.append(f)
        if os.path.isfile(P(LARGE_ARCHIVE)):
            with zipfile.ZipFile(P(LARGE_ARCHIVE)) as z:
                named += [LARGE_ARCHIVE for m in z.namelist() if name.encode("utf-8") in z.read(m).lower()][:1]
        named += [f for f in files if name in f.lower()]
        rep.add(g, "--account-name: the name given is in no file, in any capitals", not named, ", ".join(named[:5]))


PAIRS_RUN = "results/resultados/2026-11-29_pairs_d9_run4_small/pairs_out"
LEVEL2_STAGES_SUMMARY = "verify/reference_reports/level2_stages_summary_2026-11-28.txt"
# the programs that pin the digest of their plan (the digest of the stored text): (file, constant, plan)
PLAN_PINS = [
    ("src/s5a_inputs.py", "PLAN5_SHA256", "PLAN_SESION_5.md"),
    ("src/s5b_core.py", "PLAN5_SHA256", "PLAN_SESION_5.md"),
    ("src/s6_core.py", "PLAN6_SHA256", "PLAN_SESION_6.md"),
    ("src/s7_core.py", "PLAN7_SHA256", "PLAN_SESION_7.md"),
    ("src/f_core.py", "PLAN_F_SHA256", "PLAN_MEDIDA_F.md"),
    ("src/g_core.py", "PLAN_G_SHA256", "PLAN_MEDIDA_G.md"),
    ("src_pairs_d9/pq_core.py", "PLAN_SHA256", "PLAN_ESTUDIO_PAREJAS_D9.md"),
    ("src_pairs_d9/pq_core.py", "AMENDMENT_SHA256", "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md"),
    ("src_pairs_d9/pq_core.py", "AMENDMENT3_SHA256", "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md"),
]


def check_rules_and_code(rep):
    g = "rules and code"
    filtered = filtered_files()
    shipped = read_manifest(P("rules/SHA256SUMS"))
    actual = dict((f[len("rules/"):], sha256_file(P(f))) for f in tree_files() if f.startswith("rules/") and f.endswith(".md"))
    # the digests that the sessions recorded are those of the stored texts: for a file deposited with the account
    # name replaced (rule K1), the stored digest is the one listed in results/FILTERED_FILES.tsv
    stored = dict((name, stored_sha256("rules/" + name, filtered)) for name in actual)
    k1 = sorted(name for name in actual if "rules/" + name in filtered)
    rep.add(g, "rules/SHA256SUMS lists the %d files of rules/ with their SHA-256" % len(actual), shipped == actual,
            ", ".join(sorted(k for k in set(shipped) | set(actual) if shipped.get(k) != actual.get(k))))
    recorded_rules, recorded_plans = set(), set()
    for key, run in sorted(RUNS.items()):
        st = jload(run + "/STATUS.json")
        recorded_rules.add(st.get("rules_sha256"))
        if key in PLAN_OF_RUN:
            recorded_plans.add(PLAN_OF_RUN[key])
            rep.add(g, "rules/%s has the digest recorded on Kaggle by the run %s" % (PLAN_OF_RUN[key], run.split("/")[2]),
                    st.get("plan_sha256") == stored.get(PLAN_OF_RUN[key]), str(st.get("plan_sha256"))[:16])
        elif key in EARLIER_PLAN_TEXT:
            rep.add(g, "the run %s recorded the digest of an earlier text of rules/%s" % (run.split("/")[2], EARLIER_PLAN_TEXT[key]),
                    "INFO", "recorded %s; the deposited text is %s" % (str(st.get("plan_sha256"))[:16],
                                                                       str(stored.get(EARLIER_PLAN_TEXT[key]))[:16]))
    rep.add(g, "rules/%s has the digest recorded on Kaggle by every run" % RULES_FILE,
            recorded_rules == {stored.get(RULES_FILE)}, "%d session folders" % len(RUNS))
    # the digest of its plan that each program pins; for the plans that no STATUS.json names, also the digest that
    # the study of all pairs stored and the one printed by the run of level 2 on the sets of stages 4 to 6
    for rel, constant, name in PLAN_PINS:
        with open(P(rel), encoding="utf-8") as f:
            found = re.search(r'^%s = "([0-9a-f]{64})"' % constant, f.read(), re.M)
        rep.add(g, "the digest pinned in %s is that of rules/%s" % (rel, name),
                bool(found) and found.group(1) == stored.get(name),
                "%s = %s" % (constant, found.group(1)[:16] if found else "(absent)"))
        recorded_plans.add(name)
    name = "PLAN_ESTUDIO_PAREJAS_D9.md"
    state = jload(PAIRS_RUN + "/pq_state.json")
    rep.add(g, "rules/%s has the digest that the study of all pairs stored (pq_state.json), copied into "
               "data/pairs_d9_study.json" % name,
            state.get("study") == name
            and state.get("plan_sha256") == stored.get(name) == dload("pairs_d9_study.json").get("plan_sha256"),
            str(state.get("plan_sha256"))[:16])
    name = "PLAN_VERIFICACION_NIVEL2.md"
    with open(P(LEVEL2_STAGES_SUMMARY), encoding="utf-8") as f:
        found = re.search(r"plan: %s SHA-256 ([0-9a-f]{64})" % re.escape(name), f.read())
    rep.add(g, "rules/%s has the digest printed by the run of level 2 on the sets of stages 4 to 6" % name,
            bool(found) and found.group(1) == stored.get(name), LEVEL2_STAGES_SUMMARY)
    recorded_plans.add(name)
    for name in sorted(set(actual) - recorded_plans - {RULES_FILE}):
        rep.add(g, "rules/%s: no run has recorded its digest and no program pins it" % name, "INFO",
                "SHA-256 %s" % actual[name])
    rep.add(g, "files of rules/ deposited with the account name replaced (rule K1): the digests above are those of "
               "their stored texts, listed in results/FILTERED_FILES.tsv", "INFO", ", ".join(k1) or "none")
    with open(P("src/session4.py"), encoding="utf-8") as f:
        found = re.search(r'^PLAN4_SHA256 = "([0-9a-f]{64})"', f.read(), re.M)
    rep.add(g, "the digest pinned in src/session4.py is that of rules/PLAN_SESION_4.md",
            bool(found) and found.group(1) == stored.get("PLAN_SESION_4.md"))
    with open(P("docs/RULES_AND_PLANS.md"), encoding="utf-8") as f:
        doc = f.read()
    printed = re.findall(r"`((?:REGLAS|PLAN)[A-Z_0-9]*\.md)`[^\n]*?`([0-9a-f]{64})`", doc)
    wrong = [name for name, digest in printed if actual.get(name) != digest]
    rep.add(g, "the %d digests printed in docs/RULES_AND_PLANS.md are those of the files" % len(printed),
            bool(printed) and not wrong, ", ".join(wrong))
    wrong = [name for name in k1 if str(stored[name]) not in doc]
    rep.add(g, "docs/RULES_AND_PLANS.md also prints the digest of the stored text of the %d files of rule K1" % len(k1),
            not wrong, ", ".join(wrong))
    gate = jload(RUNS["S4"] + "/rules_gate_entry.json")
    with open(P("src/rules_gate.py"), encoding="utf-8") as f:
        found = re.search(r'^PINNED_BLOCK_SHA256 = "([0-9a-f]{64})"', f.read(), re.M)
    rep.add(g, "the accepted block of rule 1 is the text pinned in src/rules_gate.py",
            bool(found) and gate["block_text_sha256"] == found.group(1) and gate["accepted"] is True,
            "accepted %s" % gate["acceptance_date"])
    # the code that ran in the last run, by that run's own list of digests
    listed, bad, n = read_manifest(P(RUNS[LAST_RUN] + "/code_files_sha256.txt")), [], 0
    for rel, digest in sorted(listed.items()):
        if rel.startswith(("src/", "vm/")):
            n += 1
            if not os.path.isfile(P(rel)) or stored_sha256(rel, filtered) != digest:
                bad.append(rel)
        elif rel in actual and stored[rel] != digest:
            bad.append(rel)
    here = [f for f in tree_files() if f.startswith(("src/", "vm/"))]
    extra = sorted(set(here) - set(listed))
    n_k1 = sum(1 for rel in here if rel in filtered)
    rep.add(g, "src/ and vm/ are the %d files that ran in the last session%s"
            % (n, " (%d of them with the account name replaced, rule K1)" % n_k1 if n_k1 else ""),
            n > 0 and not bad and not extra, ", ".join((bad + extra)[:5]))
    # the code hash that the last run recorded: sha256sum of the *.py and *.sh files of src/ and vm/, sorted by
    # path, piped to sha256sum (vm/run_measure_g.sh)
    # (from the digests of the stored files: those of FILTERED_FILES.tsv for the files of rule K1)
    text = "".join("%s  %s\n" % (stored_sha256(rel, filtered), rel) for rel in sorted(here) if rel.endswith((".py", ".sh")))
    recorded = (jload(RUNS[LAST_RUN] + "/g_results.json").get("session") or {}).get("code_hash")
    mine = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rep.add(g, "the code hash of src/ and vm/ is the one the last run recorded", mine == recorded,
            "%s (recorded %s)" % (mine[:16], str(recorded)[:16]))


def check_document_counts(rep):
    """The counts printed in docs/WHAT_IS_NOT_INCLUDED.md and in README.md against the two lists of results/."""
    g = "stored results"
    _, excl = read_tsv("results/EXCLUDED_FILES.tsv")
    _, filt = read_tsv("results/FILTERED_FILES.tsv")
    counts = {}                                          # a file changed by two rules is counted under each
    for kind, rules in [("excluded", r[3]) for r in excl] + [("filtered", r[4]) for r in filt]:
        for rule in re.findall(r"[A-Z][0-9]", rules):
            counts[(kind, rule)] = counts.get((kind, rule), 0) + 1
    with open(P("docs/WHAT_IS_NOT_INCLUDED.md"), encoding="utf-8") as f:
        doc = f.read()
    printed = dict(((kind, rule), int(n)) for kind, rule, n in
                   re.findall(r"^\| (excluded|filtered) \| ([A-Z][0-9]) \| ([0-9]+) \|", doc, re.M))
    rep.add(g, "docs/WHAT_IS_NOT_INCLUDED.md: the %d counts by rule are those of EXCLUDED_FILES.tsv and "
               "FILTERED_FILES.tsv" % len(printed), bool(printed) and printed == counts,
            ", ".join("%s %s: printed %s, listed %s" % (k[0], k[1], printed.get(k, "(absent)"), counts.get(k, 0))
                      for k in sorted(set(printed) | set(counts)) if printed.get(k) != counts.get(k)))
    # the table of section 2: the files of the reference folders (rules V1 and G1) by kind, each file once
    section = doc.split("\n## 2.")[1].split("\n## ")[0] if "\n## 2." in doc else ""
    kinds = []
    for n, cell in re.findall(r"^\| ([0-9]+) \| ([^|\n]+) \|$", section, re.M):
        patterns = re.findall(r"`([^`]+)`", cell.split(": ")[0])
        kinds.append((int(n), patterns, [re.compile("(^|/)" + "[^/]*".join(re.escape(x) for x in p.split("*")) + "$")
                                         for p in patterns]))
    ref = [r[0] for r in excl if r[3] in ("V1", "G1")]
    found, odd = [0] * len(kinds), []
    for rel in ref:
        hits = [i for i, kind in enumerate(kinds) if any(rx.search(rel) for rx in kind[2])]
        if len(hits) != 1:
            odd.append(rel)
        for i in hits:
            found[i] += 1
    wrong = ["%s: printed %d, listed %d" % (", ".join(k[1]), k[0], n) for k, n in zip(kinds, found) if k[0] != n]
    rep.add(g, "docs/WHAT_IS_NOT_INCLUDED.md: the table of the %d kinds of file of the reference folders counts each "
               "of the %d files of rules V1 and G1 once" % (len(kinds), len(ref)),
            bool(kinds) and not wrong and not odd, "; ".join(wrong + odd[:3]))
    n_all = len(ref) + counts.get(("excluded", "G2"), 0)
    with open(P("README.md"), encoding="utf-8") as f:
        readme = squeeze(f.read())
    sentences = [("docs/WHAT_IS_NOT_INCLUDED.md", squeeze(doc), "All %d files of those folders" % len(ref)),
                 ("docs/WHAT_IS_NOT_INCLUDED.md", squeeze(doc), "lists each of the %d files" % n_all),
                 ("README.md", readme, "(%d files under rules V1, G1 and G2" % n_all)]
    missing = ["%s: %s" % (where, text) for where, body, text in sentences if text not in body]
    rep.add(g, "the totals of the files left out as NVIDIA's (%d in the reference folders, %d with rule G2) are those "
               "printed in docs/WHAT_IS_NOT_INCLUDED.md and README.md" % (len(ref), n_all),
            not missing, "expected: " + "; ".join(missing) if missing else "")


def check_results(rep):
    """results/ against the lists that the sessions wrote on Kaggle (FILES_COPIED.tsv)."""
    g = "stored results"
    _, excl = read_tsv("results/EXCLUDED_FILES.tsv")
    _, filt = read_tsv("results/FILTERED_FILES.tsv")
    _, dedup = read_tsv("results/DEDUPLICATED.tsv")
    excluded = dict((r[0], r[2]) for r in excl)
    filtered = dict((r[0], (r[1], r[2])) for r in filt)
    deduped = dict((r[0], (r[1], r[3])) for r in dedup)
    large = large_files()

    def stored(rel):
        """The SHA-256 of the stored file behind a file of results/: computed (through FILTERED_FILES.tsv for a
        file deposited with lines changed), or the listed one of a large file that is not here."""
        return stored_sha256(rel, filtered3) if os.path.isfile(P(rel)) else large.get(rel)

    # every file deposited with lines changed is here, is the listed one, and names a known rule
    filtered3 = filtered_files()
    bad = [rel for rel, (_, deposited, rule) in sorted(filtered3.items())
           if not os.path.isfile(P(rel)) or sha256_file(P(rel)) != deposited or rule not in FILTER_RULES]
    by_rule = {}
    for _, _, rule in filtered3.values():
        by_rule[rule] = by_rule.get(rule, 0) + 1
    rep.add(g, "results/FILTERED_FILES.tsv: the %d files deposited with lines changed, each with its listed SHA-256"
            % len(filtered3), bool(filtered3) and not bad,
            ", ".join(bad[:4]) or ", ".join("%s: %d" % kv for kv in sorted(by_rule.items())))
    only_k1 = sorted(rel for rel, row in filtered3.items() if row[2] == "K1")
    if ACCOUNT_NAME[0]:
        token, name = ACCOUNT_TOKEN.encode("ascii"), ACCOUNT_NAME[0].encode("ascii")
        bad = [rel for rel in only_k1 if os.path.isfile(P(rel))
               and hashlib.sha256(read_bytes(P(rel)).replace(token, name)).hexdigest() != filtered3[rel][0]]
        rep.add(g, "--account-name: the %d files changed by rule K1 alone are the stored files again, byte for byte, "
                   "once the word is replaced by the name" % len(only_k1), not bad, ", ".join(bad[:4]))
    else:
        rep.add(g, "the %d files changed by rule K1 alone: with --account-name NAME they are compared byte for byte "
                   "with their stored SHA-256" % len(only_k1), "INFO", "not done in this run: the name is not in the deposit")

    for key, run in sorted(RUNS.items()):
        _, rows = read_tsv(run + "/FILES_COPIED.tsv")
        same = n_f = n_e = n_d = n_l = 0
        bad = []
        for digest, _size, rel in rows:
            dep = run + "/" + rel
            short = dep[len("results/"):]
            if os.path.isfile(P(dep)):
                if dep in filtered:
                    ok = filtered[dep][0] == digest and filtered[dep][1] == sha256_file(P(dep))
                    n_f += 1
                else:
                    ok = sha256_file(P(dep)) == digest
                    same += 1
            elif dep in large:
                ok = large[dep] == digest
                n_l += 1
            elif short in excluded:
                ok = excluded[short] == digest
                n_e += 1
            elif short in deduped:
                ok = deduped[short][1] == digest and stored("results/" + deduped[short][0]) == digest
                n_d += 1
            else:
                ok = False
            if not ok:
                bad.append(rel)
        rep.add(g, "%s: %d files as stored, %d filtered, %d excluded, %d deduplicated%s"
                % (run.split("/")[2], same, n_f, n_e, n_d, ", %d large and not here (digest listed)" % n_l if n_l else ""),
                bool(rows) and not bad, ", ".join(bad[:4]))
    counts = {}
    for r in excl:
        counts[r[3]] = counts.get(r[3], 0) + 1
    rep.add(g, "files left out, by rule (results/EXCLUDED_FILES.tsv)", "INFO", ", ".join("%s: %d" % kv for kv in sorted(counts.items())))
    _, inputs = read_tsv("results/SESSION_INPUTS.tsv")
    # a row may point to one of the large result files (its listed digest is used when it is not unpacked)
    bad = [r[0] for r in inputs if stored(r[2]) != r[1]]
    rep.add(g, "the %d input files carried by later sessions are in results/" % len(inputs), not bad, ", ".join(bad[:4]))
    led = dload("ledgers.json")
    chain = [(r["model"], r["prior_evaluations"], r["total"]) for r in led["ledgers"]]
    ok = (chain[1][1] == chain[0][2] and chain[3][1] == chain[2][2] and chain[4][1] == chain[3][2]
          and all(t <= led["cap_per_model"] for _, _, t in chain))
    rep.add(g, "the ledgers of rule 3 chain from session to session and stay within the cap", ok,
            "Fast %d, Accurate %d of %d" % (led["counted_when_this_file_was_built"]["fast"],
                                            led["counted_when_this_file_was_built"]["accurate"], led["cap_per_model"]))


def check_rebuild(rep):
    g = "data from results"
    spec = importlib.util.spec_from_file_location("build_data", P("tools/build_data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    built, skipped = mod.build_all()
    for name in sorted(built):
        same = os.path.isfile(D(name)) and read_bytes(D(name)) == built[name]
        rep.add(g, "data/%s is what tools/build_data.py writes" % name, same)
    for name in sorted(skipped):
        rep.add(g, "data/%s is what tools/build_data.py writes" % name, "SKIP",
                "it needs %s, a large result file that is not unpacked" % skipped[name])


def load_certified():
    return dict((name, dload(name)) for name in CERTIFIED_FILES + STAGE_FILES)


def unc_rows():
    with open(D("uncertified_accurate_d13.csv"), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def set_errors(s, distance):
    """The internal contradictions of one set of a certified file (empty list = consistent)."""
    errors = []

    def need(cond, what):
        if not cond:
            errors.append(what)

    need(s["members"] == sorted(set(s["members"])) and len(s["members"]) == s["n_faults"], "members")
    need(2 * s["n_faults"] < distance, "not fewer faults than half the distance")
    need(s["syndrome"] == sorted(set(s["syndrome"])) and s["residual"] == sorted(set(s["residual"])), "events")
    mf = s["member_faults"]
    if mf:
        need([x["index"] for x in mf if x] == [i for i, x in zip(s["members"], mf) if x], "order of member_faults")
    if mf and all(x and x.get("detectors") is not None for x in mf):
        acc, flip = set(), False
        for x in mf:
            acc ^= set(x["detectors"])
            flip ^= bool(x["flips_observable"])
        need(sorted(acc) == s["syndrome"], "the members' detectors do not add up to the syndrome")
        need(int(flip) == s["logical_flip"], "the members' logical flips do not add up")
    ic = s["interval_certificate"]
    need(ic["holds"] is True and ic["min_ratio"] > 1.0 and ic["n_uncertain"] == 0 and ic["n_contradicting"] == 0,
         "interval certificate")
    need(ic["n_positive"] + ic["n_negative"] == ic["n_decisions"], "decisions not all on one side")
    need(abs(s["decision_margin"] - ic["min_abs_centre"]) <= 2 * ic["max_radius"] + 1e-12, "margin and centre")
    need(0 < ic["min_gap"] <= s["decision_margin"] + 1e-12, "certified margin above the margin")
    need(s["certified_at"] == sorted(p for p in PS if s["per_p"][p]["certified"]), "certified_at")
    for p in PS:
        e = s["per_p"][p]
        x = e["exact_weights"]
        vendor_ok = e["vendor_runs"]["confirmed_as_shipped"] and all(e["vendor_runs"][v] for v in VARIANTS)
        failing = e["failing_set_in_double_precision"]
        need(failing == ((not e["pipeline_correct"]) and e["pymatching_alone_correct"]), "definition at %s" % p)
        need(e["certified"] == bool(failing and vendor_ok and ic["holds"] is True and x.get("holds") is True
                                    and not e["failing_steps"] and not e["undecided_steps"]),
             "certified at %s without the three certificates, or the reverse" % p)
        if x.get("holds") is not None:
            r, q = x["raw"], x["residual"]
            need(r["right_class"] == s["logical_flip"], "right class of the raw syndrome at %s" % p)
            need(q["right_class"] == s["logical_flip"] ^ s["predecoder_frame"], "right class of the residual at %s" % p)
            need(r["n_events"] == len(s["syndrome"]) and q["n_events"] == len(s["residual"]), "events at %s" % p)
            need(abs(r["gap"] - (r["W_wrong"] - r["W_right"])) <= 1e-9 and abs(q["gap"] - (q["W_right"] - q["W_wrong"])) <= 1e-9,
                 "gaps at %s" % p)
            need(x["holds"] == bool(r["gap"] > r["delta"] > 0 and q["gap"] > q["delta"] > 0), "inequalities at %s" % p)
            if x["holds"]:
                need(x["pymatching_agrees"] is True, "PyMatching's own prediction at %s" % p)
    return errors


RATE_FILES = ("rates_measure_f.csv", "rates_measure_g.csv")
SIGN_LEVEL = 0.05 / 4                                    # the level of each sign test in both plans


def binomial_lower_tail(n, k, theta):
    """P(X <= k) for X binomial(n, theta) with 0 < theta < 1, summed from the logarithms of its terms."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    log_t, log_1t = math.log(theta), math.log1p(-theta)
    log_c, terms = 0.0, []
    for i in range(k + 1):
        if i:
            log_c += math.log((n - i + 1) / i)
        terms.append(log_c + i * log_t + (n - i) * log_1t)
    top = max(terms)
    return math.exp(top) * math.fsum(math.exp(t - top) for t in terms)


def exact_interval_error(n, k, lo, hi, conf=0.95):
    """How far a stored two-sided interval for k of n is from the exact (Clopper-Pearson) one: the largest
    difference between a tail probability at a stored bound and (1 - conf) / 2, relative to that value.  With
    k = 0 the lower bound is 0 and with k = n the upper bound is 1."""
    a = (1.0 - conf) / 2.0
    if k == 0:
        e_lo = abs(lo)
    else:
        e_lo = abs(1.0 - binomial_lower_tail(n, k - 1, lo) - a) / a if 0.0 < lo < 1.0 else float("inf")
    if k == n:
        e_hi = abs(hi - 1.0)
    else:
        e_hi = abs(binomial_lower_tail(n, k, hi) - a) / a if 0.0 < hi < 1.0 else float("inf")
    return max(e_lo, e_hi)


def exact_sign_p(n10, n01):
    """The exact two-sided binomial test of n10 against n01 (probability 1/2 each), in exact arithmetic."""
    n, m = n10 + n01, min(n10, n01)
    c, total = 1, 0
    for i in range(m + 1):
        if i:
            c = c * (n - i + 1) // i
        total += c
    return float(min(fractions.Fraction(1), fractions.Fraction(2 * total, 2 ** n)))


def check_rates(rep):
    """The two files of sampled rates, each row from its own four counts: the sums, the two rates, the ratio, the
    exact two-sided sign test with its decision at 0.05 / 4, and the exact 95 % intervals (those of the rates on
    the shots; that of the ratio from the interval for the share of the discordant shots on which only the
    pipeline is wrong, the shots on which both are wrong being held fixed).  The bounds are not solved for again:
    the tail probability at each stored bound must be 0.025."""
    g = "data consistency"
    close = lambda a, b, tol: abs(a - b) <= tol * abs(b)
    for name in RATE_FILES:
        rows = csv_rows(name)
        sums, tests, worst = [], [], 0.0
        for r in rows:
            tag = " ".join(r[c] for c in ("run", "role", "p", "basis") if r.get(c))
            try:
                n10, n01, n11 = int(r["pipeline_wrong_only"]), int(r["matcher_wrong_only"]), int(r["both_wrong"])
                shots, e_p, e_m = int(r["shots"]), int(r["err_pipeline"]), int(r["err_matcher"])
                if not (int(r["both_right"]) + n10 + n01 + n11 == shots and e_p == n10 + n11 and e_m == n01 + n11
                        and close(float(r["rate_pipeline"]), e_p / shots, 1e-12)
                        and close(float(r["rate_matcher"]), e_m / shots, 1e-12)):
                    sums.append(tag)
                p_sign = exact_sign_p(n10, n01)
                if not (close(float(r["ratio"]), e_p / e_m, 1e-12) and close(float(r["sign_p"]), p_sign, 1e-9)
                        and r["sign_rejects"] == str(p_sign < SIGN_LEVEL)):
                    tests.append(tag)
                m = n10 + n01
                share = [(float(r[c]) * (m + n11) - n11) / (m * (1.0 + float(r[c]))) for c in ("ratio_lo", "ratio_hi")]
                worst = max(worst, exact_interval_error(m, n10, share[0], share[1]),
                            exact_interval_error(shots, e_p, float(r["rate_pipeline_lo"]), float(r["rate_pipeline_hi"])),
                            exact_interval_error(shots, e_m, float(r["rate_matcher_lo"]), float(r["rate_matcher_hi"])))
            except (KeyError, ValueError, ZeroDivisionError) as e:
                sums.append("%s (%s: %s)" % (tag, type(e).__name__, e))
        rep.add(g, "%s: in each of the %d rows the four counts add up to the shots, and the errors and the rate of "
                   "each decoder are those of the counts" % (name, len(rows)), bool(rows) and not sums, "; ".join(sums[:4]))
        rep.add(g, "%s: the ratio, the exact two-sided sign test and its decision at %s are those of the counts"
                % (name, SIGN_LEVEL), bool(rows) and not tests and not sums, "; ".join(tests[:4]))
        rep.add(g, "%s: the 95%% intervals of the two rates and of the ratio are the exact ones of the counts (each "
                   "tail 0.025 to one part in a million)" % name, bool(rows) and not sums and worst <= 1e-6,
                "largest relative difference of a tail: %.1e" % worst)


def check_data(rep, cert):
    g = "data consistency"
    for name in CERTIFIED_FILES + STAGE_FILES:
        sets = cert[name]["sets"]
        errors = [] if len(set(s["label"] for s in sets)) == len(sets) else ["labels are not unique"]
        n_xor = 0
        for s in sets:
            mf = s["member_faults"]
            n_xor += 1 if (mf and all(x and x.get("detectors") is not None for x in mf)) else 0
            errors.extend("%s: %s" % (s["label"], e) for e in set_errors(s, cert[name]["distance"]))
        rep.add(g, "%s: %d sets (%d with the detectors of every member)" % (name, len(sets), n_xor),
                not errors, "; ".join(errors[:4]))
    rows = unc_rows()
    labels = set(r["label"] for r in rows)
    acc = set(s["label"] for s in cert["certified_accurate_d13.json"]["sets"])
    head = cert["certified_accurate_d13.json"]["counts"]
    rep.add(g, "uncertified_accurate_d13.csv: %d sets, none of them certified" % len(rows),
            len(labels) == len(rows) and not (labels & acc)
            and len(rows) + len(acc) == head["failing_sets_in_double_precision"])
    bad = [r["label"] for r in rows if r["verdict_at_0.003"] == "demonstrated" and r["verdict_at_0.006"] == "demonstrated"]
    rep.add(g, "no uncertified set carries the verdict 'demonstrated' at both p", not bad, ", ".join(bad[:4]))
    check_rates(rep)


# ---- the paper -------------------------------------------------------------------------------------------

WORDS = {1: "one", 4: "four", 8: "eight", 11: "eleven", 12: "twelve"}


def ti(n):
    """An integer as the paper writes it in mathematics: thin spaces between thousands."""
    return "{:,}".format(int(n)).replace(",", "\\,")


def mth(n):
    return "$%s$" % ti(n)


def plain_or_math(n):
    """Plain below 1000, mathematics above, as in the tables."""
    return str(n) if n < 1000 else mth(n)


def sci(x, sig):
    mant, exp = ("%.*e" % (sig - 1, x)).split("e")
    return "%s\\times10^{%d}" % (mant, int(exp))


def short_e(x, digits):
    mant, exp = ("%.*e" % (digits, x)).split("e")
    return "%se%d" % (mant, int(exp))


def squeeze(text):
    return re.sub(r"\s+", " ", text)


def floor_rows():
    out = {}
    with open(D("floor_fast_d9.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["k"])] = {"p": float(r["p"]), "F": float(r["F_pipe"]), "n": int(r["n_sets_X"]) + int(r["n_sets_Z"])}
    return out


def recompute(cert):
    """The numbers of the paper, from the data folder only."""
    v = {}
    ses = dict((s["session"], s) for s in dload("sessions.json")["sessions"])
    f9 = cert["certified_fast_d9.json"]["sets"]
    acc = cert["certified_accurate_d13.json"]["sets"]
    unc = unc_rows()
    s1, s2, s4 = ses[1], ses[2], ses[4]
    v["ses"] = ses
    # Fast model, d = 9
    v["f9_singles"] = sum(x["mechanisms"] for x in s1["single_mechanisms_fast_d9"].values())
    v["f9_singles_abnormal"] = sum(x["abnormal"] for x in s1["single_mechanisms_fast_d9"].values())
    v["f9_candidates"] = sum(b["candidates"] for b in s2["per_basis"].values())
    v["f9_by_weight"] = dict((n, sum(fam[n] for b in s2["per_basis"].values()
                                     for fam in b["candidates_by_family_and_weight"].values())) for n in ("2", "3", "4"))
    v["f9_sets"] = len(f9)
    v["f9_both"] = sum(1 for s in f9 if len(s["certified_at"]) == 2)
    v["f9_some"] = sum(1 for s in f9 if s["certified_at"])
    v["f9_three"] = [s for s in f9 if s["n_faults"] == 3]
    v["f9_four"] = sum(1 for s in f9 if s["n_faults"] == 4)
    v["f9_path_hits"] = sum(b["failing_sets_by_family"]["A"] for b in s2["per_basis"].values())
    v["f9_path_four"] = sum(b["candidates_by_family_and_weight"]["A"]["4"] for b in s2["per_basis"].values())
    v["f9_max_radius"] = max(s["interval_certificate"]["max_radius"] for s in f9)
    v["f9_min_ratio"] = min(s["interval_certificate"]["min_ratio"] for s in f9)
    v["f9_min_gap"] = min(s["per_p"][p]["exact_weights"][k]["gap"] for s in f9 for p in s["certified_at"] for k in ("raw", "residual"))
    margins = [s["decision_margin"] for s in f9]
    v["f9_median_margin"], v["f9_min_margin"] = statistics.median(margins), min(margins)
    v["f9_above_cal"] = sum(1 for x in margins if x > s1["fast"]["largest_calibration_difference"])
    v["f9_pm_fail"] = sum(n for b in s2["per_basis"].values() for n in b["pymatching_alone_failures"].values())
    v["f11"], v["f13"] = len(cert["certified_fast_d11.json"]["sets"]), len(cert["certified_fast_d13.json"]["sets"])
    v["images"] = cert["certified_fast_d11.json"]["counts"]["images_evaluated"]
    # Accurate model, d = 13
    v["a_sets"] = len(acc)
    v["a_candidates"] = s4["candidates"]
    v["a_hits"] = s4["failing_sets_in_double_precision"]
    v["a_by_weight"] = s4["by_weight"]
    v["a_paths"] = s4["path_subsets_by_weight"]
    v["a_cert_by_weight"] = dict((n, sum(1 for s in acc if s["n_faults"] == n)) for n in range(1, 7))
    v["a_examined"] = cert["certified_accurate_d13.json"]["counts"]["examined_by_the_interval_certificate"]
    v["a_min_ratio"] = min(s["interval_certificate"]["min_ratio"] for s in acc)
    v["a_max_radius"] = max(s["interval_certificate"]["max_radius"] for s in acc)
    v["a_min_gap"] = min(s["per_p"][p]["exact_weights"][k]["gap"] for s in acc for p in PS for k in ("raw", "residual"))
    am = [s["decision_margin"] for s in acc]
    v["a_median_margin"], v["a_min_margin"] = statistics.median(am), min(am)
    v["a_above_cal"] = sum(1 for x in am if x > s1["accurate"]["largest_calibration_difference"])
    v["a_inside_margin"] = sum(1 for x in am if x <= s1["accurate"]["margin"])
    v["a_one_event"] = dict((fam, sum(1 for s in acc if s["family"] == fam and len(s["residual"]) == 1)) for fam in "DA")
    v["a_family"] = dict((fam, sum(1 for s in acc if s["family"] == fam)) for fam in "DA")
    patterns = {}
    for s in acc:
        if s["family"] == "D":
            patterns[s["origin"]["pattern"]] = patterns.get(s["origin"]["pattern"], 0) + 1
    v["a_patterns"] = sorted(patterns.values(), reverse=True)
    wmin = s4["smallest_weight_of_a_logical_path_at_0.006"]
    v["a_below_half"] = sum(1 for s in acc if s["per_p"]["0.006"]["exact_weights"]["raw"]["W_right"] / wmin[s["basis"]] < 0.5)
    v["a_wmin"], v["f9_wmin"] = wmin, s2["smallest_weight_of_a_logical_path_at_0.006"]
    v["a_pm_fail"] = sum(n for b in s4["pymatching_alone_failures"].values() for n in b.values())
    # the uncertified failing sets of the Accurate model
    exact_both = lambda r: r["exact_weights_at_0.003"] == "holds" and r["exact_weights_at_0.006"] == "holds"
    v["u_not_reached"] = sum(1 for r in unc if r["interval_certificate"] == "not reached")
    v["u_interval_holds"] = sum(1 for r in unc if r["interval_certificate"] == "holds")
    v["u_two_proofs"] = sum(1 for r in unc if r["status"].startswith("both proofs hold"))
    v["u_two_proofs_unconfirmed"] = sum(1 for r in unc if r["interval_certificate"] == "holds" and exact_both(r)
                                        and r["failing_set_at_0.003"] == "True" and r["failing_set_at_0.006"] == "True"
                                        and r["submitted_to_vendor_code"] == "True")
    six = [r for r in unc if r["family"] == "A" and r["n_faults"] == "6"]
    v["six_exact_both"] = sum(1 for r in six if exact_both(r))
    v["six_submitted"] = sum(1 for r in six if r["submitted_to_vendor_code"] == "True")
    v["six_confirmed"] = sum(1 for r in six if r["confirmed_as_shipped_at_0.003"] == "True"
                             and r["confirmed_as_shipped_at_0.006"] == "True")
    sub = dict((n, sum(1 for r in unc if r["submitted_to_vendor_code"] == "True" and r["n_faults"] == str(n))) for n in (4, 5, 6))
    v["submitted_by_weight"] = dict((n, sub[n] + v["a_cert_by_weight"][n]) for n in (4, 5, 6))
    # the leading coefficient of the floor: sum over the three-fault sets of the product of q_e / p at p = 0.003
    a3 = 0.0
    for s in v["f9_three"]:
        prod = 1.0
        for member in s["member_faults"]:
            prod *= member["probability"]["0.003"] / 0.003
        a3 += prod
    v["a3"] = a3
    return v


def paper_statements(v):
    """(where, the sentence as the paper must print it with the recomputed numbers).  The numbers of the margins
    are in Table tab:margins, checked cell by cell in check_paper."""
    ses, s1, s4 = v["ses"], v["ses"][1], v["ses"][4]
    x9 = [s for s in v["f9_three"] if s["basis"] == "X"]
    out = []
    add = lambda where, text: out.append((where, text))
    add("app:repro: single mechanisms at d = 9", "all $%s$ single mechanisms of the Fast model at $d=9$ were evaluated" % ti(v["f9_singles"]))
    add("app:repro: candidates by weight at d = 9", "evaluated $%s$ candidates of families A, B and C: $%s$ with two faults, "
        "$%s$ with three and $%s$ with four" % (ti(v["f9_candidates"]), ti(v["f9_by_weight"]["2"]), ti(v["f9_by_weight"]["3"]),
                                               ti(v["f9_by_weight"]["4"])))
    add("app:repro: single mechanisms at d = 13", "(S)~all $%s$ single mechanisms" % ti(v["a_by_weight"]["1"]["candidates"]))
    add("app:repro: re-evaluated in double precision", "Of the candidates, $%s$ were re-evaluated in double precision"
        % ti(s4["reevaluated_in_double_precision"]))
    add("app:copy: shots compared", "identical on $%s$ shots for the Fast model at $d=9$ and on $%s$ shots"
        % (ti(s1["fast"]["shots_compared_in_double_precision"]), ti(s1["accurate"]["shots_compared_in_double_precision"])))
    add("app:copy: margins", "$%.4f$ (Fast) and $%.4f$ (Accurate)" % (s1["fast"]["margin"], s1["accurate"]["margin"]))
    add("app:copy: decisions inside the margin", "$%s$ of $%s$ (Fast) and $%s$ of $%s$ (Accurate)"
        % (ti(s1["fast"]["decisions_inside_the_margin"]), sci(s1["fast"]["decisions_compared"], 2),
           ti(s1["accurate"]["decisions_inside_the_margin"]), sci(s1["accurate"]["decisions_compared"], 2)))
    zero = ses[3]["largest_decision_logit_on_the_empty_syndrome"]
    add("app:copy: the empty syndrome", "the largest decision logit is $%.2f$ (Fast) and $%.2f$ (Accurate)"
        % (max(s1["largest_decision_logit_on_the_empty_syndrome_fast_d9"].values()),
           max(zero["accurate_d13_X"], zero["accurate_d13_Z"])))
    add("sec:certified: failing sets by weight and basis at d = 9", "The search found %d failing sets: %d with three faults (%d in "
        "the $X$ basis, %d in the $Z$ basis;" % (v["f9_sets"], len(v["f9_three"]), len(x9), len(v["f9_three"]) - len(x9)))
    add("sec:certified: four-fault sets at d = 9", "Table~\\ref{tab:three} of Sec.~\\ref{app:repro}) and %d with four" % v["f9_four"])
    add("sec:certified: path subsets at d = 9", "Among the %d four-fault subsets of the one minimum-weight logical path found "
        "in each basis, %d are failing sets" % (v["f9_path_four"], v["f9_path_hits"]))
    add("sec:certified: certified at both p at d = 9", "All %d are certified at least at one value of $p$, and %d at both"
        % (v["f9_some"], v["f9_both"]))
    add("app:repro: smallest weight of a logical path at d = 9", "$\\Wmin=%.2f$ ($X$ basis) and $%.2f$ ($Z$ basis) at $d=9$ and $p=0.006$"
        % (v["f9_wmin"]["X"], v["f9_wmin"]["Z"]))
    ex = [s for s in v["f9_three"] if s["label"] == "Z:11602"][0]
    w6, w3 = ex["per_p"]["0.006"]["exact_weights"], ex["per_p"]["0.003"]["exact_weights"]
    add("app:repro: weights of the raw syndrome of the example", "The exact minimum weights of the raw syndrome are $%.2f$ for the "
        "right class against $%.2f$ for the other at $p=0.006$, and $%.2f$ against $%.2f$ at $p=0.003$"
        % (w6["raw"]["W_right"], w6["raw"]["W_wrong"], w3["raw"]["W_right"], w3["raw"]["W_wrong"]))
    add("app:repro: weights of the residual of the example", "For the residual syndrome the exact minimum weights are $%.2f$ "
        "for the class that the matcher returns against $%.2f$ for the other at $p=0.006$, "
        "and $%.2f$ against $%.2f$ at $p=0.003$" % (w6["residual"]["W_wrong"], w6["residual"]["W_right"],
                                                    w3["residual"]["W_wrong"], w3["residual"]["W_right"]))
    add("sec:example: margin of the example", "The margin $m(F)$ of this set is $%.3f$" % ex["decision_margin"])
    add("app:repro: decisions of the example", "%s decisions as positive and $%s$ as negative"
        % (WORDS[ex["interval_certificate"]["n_positive"]], ti(ex["interval_certificate"]["n_negative"])))
    add("sec:certified: images evaluated", "the %d \\emph{images} (family~T)" % v["images"])
    add("sec:certified: images", "%s are failing sets of the Fast pipeline at $d=11$ and %s at $d=13$"
        % (WORDS[v["f11"]].capitalize(), WORDS[v["f13"]]))
    bw = v["a_by_weight"]
    add("sec:accurate: failing sets by weight", "of which $%s$ fail in double precision: %s with four faults, $%s$ with five and "
        "$%s$ with six" % (ti(v["a_hits"]), ti(bw["4"]["failing_sets"]), ti(bw["5"]["failing_sets"]), ti(bw["6"]["failing_sets"])))
    add("sec:accurate: two or three faults", "None of the $%s$ candidates with two or three faults fails"
        % ti(bw["2"]["candidates"] + bw["3"]["candidates"]))
    add("sec:accurate: interval certificate examined", "the interval certificate examined $%s$ sets" % ti(v["a_examined"]))
    add("app:repro: exact weights decided", "reached a verdict in $%s$ evaluations (a set at one value of $p$) and held in all but %s"
        % (ti(s4["exact_weights"]["holds"] + s4["exact_weights"]["does_not_hold"]), WORDS[s4["exact_weights"]["does_not_hold"]]))
    sb = v["submitted_by_weight"]
    add("app:repro: submitted to the vendor's code", "The $%s$ sets given to NVIDIA's code are %d with four faults, %d with "
        "five and $%s$ with six" % (ti(s4["vendor_code"]["sets_submitted"]), sb[4], sb[5], ti(sb[6])))
    add("sec:accurate: confirmed as shipped", "confirmed $%s$ of $%s$ as shipped"
        % (ti(s4["vendor_code"]["confirmed_as_shipped"]), ti(s4["vendor_code"]["sets_submitted"])))
    add("sec:accurate: certified sets", "%d failing sets are certified at $d=13$, each at both values of $p$: %d with four faults "
        "and %d with five" % (v["a_sets"], v["a_cert_by_weight"][4], v["a_cert_by_weight"][5]))
    add("sec:accurate: patterns", "One pattern accounts for %d of them and another for %d" % (v["a_patterns"][0], v["a_patterns"][1]))
    add("sec:accurate: number of patterns", "one of %s four-fault failing sets of the Fast pipeline at $d=9$" % WORDS[len(v["a_patterns"])])
    add("sec:accurate: residual of one event", "In %d of them the pre-decoder leaves a single detection event (%d of the %d "
        "placements, %d of the %d path subsets)" % (sum(v["a_one_event"].values()), v["a_one_event"]["D"], v["a_family"]["D"],
                                                     v["a_one_event"]["A"], v["a_family"]["A"]))
    add("app:repro: whole weight below half of W_min, Accurate", "and %d of the %d of the Accurate model at each value of $p$"
        % (v["a_below_half"], v["a_sets"]))
    add("app:repro: both proofs at both p", "In all, $%s$ sets satisfy the two proofs at both values of $p$: the %d, the $%s$, "
        "and %s set that NVIDIA's code did not confirm"
        % (ti(v["a_sets"] + v["u_two_proofs_unconfirmed"] + v["u_two_proofs"]), v["a_sets"], ti(v["u_two_proofs"]),
           WORDS.get(v["u_two_proofs_unconfirmed"], v["u_two_proofs_unconfirmed"])))
    add("app:repro: not reached", "The $%s$ failing sets that the interval certificate did not reach are undecided"
        % ti(v["u_not_reached"]))
    add("app:repro: passed the interval certificate", "Of the $%s$ sets that passed the interval certificate and are not among "
        "the %d, $%s$ were not sent to NVIDIA's code" % (ti(v["u_interval_holds"]), v["a_sets"], ti(v["u_two_proofs"])))
    add("sec:accurate: six-fault path subsets", "holds at both values of $p$ for $%s$ of them, and NVIDIA's code returned the "
        "failure as shipped for $%s$ of the $%s$ submitted to it"
        % (ti(v["six_exact_both"]), ti(v["six_confirmed"]), ti(v["six_submitted"])))
    add("sec:pmalone: the matcher alone at d = 9", "it fails in %d of the $%s$ evaluations" % (v["f9_pm_fail"], ti(2 * v["f9_candidates"])))
    add("sec:pmalone: the matcher alone at d = 13", "it fails in %d of $%s$ evaluations" % (v["a_pm_fail"], ti(2 * v["a_candidates"])))
    floor = floor_rows()
    add("sec:floor: the floor at p = 1e-4", "At $p=10^{-4}$, %d of the %d sets are counted and $\\Fpipe=%s$"
        % (floor[20]["n"], dload("two_proofs_only_fast_d9_time_translations.json")["counts"]["sets_of_the_floor_in_all"],
           sci(floor[20]["F"], 2)))
    add("sec:floor: leading coefficient", "the leading term of the %s three-fault sets is $A_3p^3$ with $A_3=%.2f$"
        % (WORDS[len(v["f9_three"])], v["a3"]))
    add("fig:floor: leading term as plotted", "{%.3f*x^3}" % v["a3"])
    led = dload("ledgers.json")["ledgers"]
    add("record: budget of the Fast model before the search", "namely $%s$ before the search" % ti(led[0]["prior_evaluations"]))
    add("record: evaluations of stages 1 and 2", "$%s$ in stage~1; $%s$ evaluations in stage~2"
        % (ti(led[0]["evaluations_started"]), ti(led[1]["evaluations_started"])))
    add("record: budget of the Accurate model", "(%d images, then $%s$ in its own search"
        % (led[2]["total"], ti(led[3]["evaluations_started"])))
    return out


# ---- the paper: stages 4 to 6 and the two sampled measurements (added 2026-11-28) ------------------------

def csv_rows(name):
    """A data CSV whose first lines may name its sources ('#' lines)."""
    with open(D(name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def printed_number(cell):
    """('eq', value, half of the last printed unit) or ('gt', bound, 0) for a cell such as $1.54$, $4\\,725$,
    $4.1\\times10^{-8}$, $>10^{4}$, $1.0\\times10^{6}$, 0.3\\%; None if the cell holds no number."""
    c = cell.replace("$", "").replace("\\,", "").replace("{", "").replace("}", "").replace("\\%", "").strip()
    kind = "eq"
    if c.startswith(">"):
        kind, c = "gt", c[1:].strip()
    m = re.match(r"^(?:([-+]?\d+(?:\.\d+)?)\\times)?10\^([-+]?\d+)$", c)
    if m:
        mant = m.group(1) or "1"
        dec = len(mant.split(".")[1]) if "." in mant else 0
        scale = 10.0 ** int(m.group(2))
        return kind, float(mant) * scale, (0.5 * 10.0 ** -dec * scale if m.group(1) else 0.0)
    m = re.match(r"^[-+]?\d+(?:\.\d+)?$", c)
    if m:
        dec = len(c.split(".")[1]) if "." in c else 0
        return kind, float(c), 0.5 * 10.0 ** -dec
    return None


def number_agrees(cell, value, loose_int=False):
    """The printed cell is the value rounded to the printed precision.  loose_int: an integer printed with trailing
    zeros (3\\,400) is read as rounded to its first non-zero digits."""
    got = printed_number(cell)
    if got is None or value is None:
        return False
    kind, x, half = got
    if kind == "gt":
        return value > x
    if loose_int and x >= 100 and x == int(x):
        digits = str(int(x))
        half = 0.5 * 10 ** (len(digits) - len(digits.rstrip("0")))
    return abs(value - x) <= half * (1 + 1e-9) + 1e-12 * max(1.0, abs(x))


def plain_sci(n):
    """A number of shots as the text writes it: 6\\times10^6, 1.56\\times10^7."""
    n = int(n)
    e = len(str(n)) - 1
    mant = ("%.6f" % (n / 10.0 ** e)).rstrip("0").rstrip(".")
    return "%s\\times10^%d" % (mant, e) if mant != "1" else "10^%d" % e


def table_rows(raw, label):
    """The data rows of the tabular of the table with this label: lists of cells (text between &), squeezed."""
    i = raw.find("\\label{%s}" % label)
    if i < 0:
        return []
    j, k = raw.find("\\hline", i), raw.find("\\end{tabular}", i)
    body = raw[j + len("\\hline"):k]
    rows = []
    for line in squeeze(body).split("\\\\"):
        if line.strip():
            rows.append([x.strip() for x in line.split("&")])
    return rows


def compare_cells(rep, where, cells, expected):
    """expected: list of (column name, value, kind) with kind 'num' (compared to the printed precision), 'text'
    (equal after squeezing), or None (not compared).  One check per row, naming the cells that differ."""
    bad = []
    if len(cells) != len(expected):
        rep.add("paper", where, False, "the row has %d cells, %d expected: %s" % (len(cells), len(expected), " & ".join(cells)))
        return
    for cell, (name, value, kind) in zip(cells, expected):
        if kind == "num" and not number_agrees(cell, value):
            bad.append("%s: printed %s, data %r" % (name, cell, value))
        elif kind == "text" and squeeze(cell) != squeeze(value):
            bad.append("%s: printed %s, data %s" % (name, cell, value))
    rep.add("paper", where, not bad, "; ".join(bad))


def num_in_text(rep, tex, where, before, value, after="", pick=0):
    """The number printed between the words 'before' and 'after' (searched in the squeezed text) agrees with the
    value to its printed precision.  Used where the wording is fixed but the rounding is the paper's own."""
    k = tex.find(squeeze(before))
    if k < 0:
        rep.add("paper", where, False, "the words were not found: " + before)
        return
    rest = tex[k + len(squeeze(before)):]
    if after:
        e = rest.find(squeeze(after))
        rest = rest[:e] if e >= 0 else rest[:60]
    nums = re.findall(r"\$?>?\s*[-+]?\d[\d\\,]*(?:\.\d+)?(?:\\times10\^\{[-+]?\d+\})?\$?|\$10\^\{[-+]?\d+\}\$", rest[:80])
    cell = nums[pick] if len(nums) > pick else ""
    rep.add("paper", where, number_agrees(cell, value), "printed %s, data %r" % (cell or "(no number)", value))


def recompute_later(cert):
    """The numbers of stages 4 to 6 and of measurements F and G, from the data folder (and, for the ledgers of the
    budget and of the measurements, from the stored results that data/ does not copy)."""
    w = {}
    s13, s17, s21 = (cert[n]["sets"] for n in STAGE_FILES)
    w["s13"], w["s17"], w["s21"] = s13, s17, s21
    w["h13"], w["h17"], w["h21"] = (cert[n]["counts"] for n in STAGE_FILES)
    w["f17"] = csv_rows("failing_fast_d17.csv")
    w["c21"] = csv_rows("candidates_fast_d21.csv")
    w["rf"] = csv_rows("rates_measure_f.csv")
    w["rg"] = csv_rows("rates_measure_g.csv")
    s5b = jload(RUNS["S5B"] + "/work/session5b/session5b_summary.json")
    w["s5b"] = s5b
    w["led7b"] = jload(RUNS["S7B"] + "/ledger_of_part_B/s7_rule3_ledger_fast.json")
    w["led6"] = jload(RUNS["S6"] + "/work/session6/s6_rule3_ledger_fast.json")
    w["led5b"] = s5b["ledger"]
    w["f_ledger"] = jload(RUNS["F"] + "/f_ledger.json")
    w["g_ledger"] = dict((k, jload(RUNS[k] + "/g_results.json")["ledger"]["totals"]) for k in ("GA", "GB", "GC"))
    return w


def margins_row(sets, s1model, families=None):
    """The cells of Table tab:margins for a list of certified sets (Fast or Accurate)."""
    pairs = [(s["per_p"][p]["exact_weights"][k]["gap"], s["per_p"][p]["exact_weights"][k]["delta"])
             for s in sets for p in s["certified_at"] for k in ("raw", "residual")]
    margins = [s["decision_margin"] for s in sets]
    return {"n": len(sets), "radius": max(s["interval_certificate"]["max_radius"] for s in sets),
            "ratio": min(s["interval_certificate"]["min_ratio"] for s in sets), "gap": min(g for g, _ in pairs),
            "gap_delta": min(g / dl for g, dl in pairs), "median": statistics.median(margins), "smallest": min(margins),
            "above": sum(1 for x in margins if x > s1model["largest_calibration_difference"]),
            "inside": sum(1 for x in margins if x <= s1model["margin"])}


def check_paper_later(rep, raw, tex, v, cert):
    """Stages 4 to 6 (sessions 5B, 6, 7) and measurements F and G: the text, Tables tab:summary, tab:margins,
    tab:path17, tab:predict, tab:rates, tab:confirm, and the data read by Figs. fig:sizes, fig:floor, fig:rates."""
    g = "paper"
    w = recompute_later(cert)
    s1 = v["ses"][1]
    s13, s17, s21 = w["s13"], w["s17"], w["s21"]

    def in_text(where, text):
        # a check named "record: ..." looks in the record of the audit (paper/supplement_record.tex), the others in
        # the paper and its figure and table files
        found = squeeze(text) in (RECORD[0] if where.startswith("record:") else tex)
        rep.add(g, where, found, "" if found else "expected in the %s: " % ("record" if where.startswith("record:") else "text") + text)

    small = dict((n, min(s["n_faults"] for s in cert[n]["sets"] if s["certified_at"])) for n in CERTIFIED_FILES + STAGE_FILES)
    words = dict(list(WORDS.items()) + [(3, "three"), (6, "six"), (7, "seven")])
    d13w = min(small["certified_fast_d13.json"], small["certified_fast_d13_search.json"])
    in_text("abstract, introduction, sec:certified: smallest certified weights of the Fast model",
            "%s faults at $d=9$, %s at $d=11$ and $13$, %s at $d=17$ and %s at $d=21$"
            % (words[small["certified_fast_d9.json"]], words[small["certified_fast_d11.json"]] if small["certified_fast_d11.json"] == d13w
               else "%d (d = 11), %d (d = 13)" % (small["certified_fast_d11.json"], d13w),
               words[small["certified_fast_d17.json"]], words[small["certified_fast_d21.json"]]))
    # ---- stage 4: the search at d = 13 (and the samples at d = 17, 21) -----------------------------------
    d13 = w["s5b"]["per_distance"]["13"]
    by_w = {}
    for fam in d13["candidates_per_family_basis_weight"].values():
        for b in fam.values():
            for k, n in b.items():
                by_w[k] = by_w.get(k, 0) + n
    cert13 = [s for s in s13 if s["certified_at"]]
    both13 = [s for s in s13 if len(s["certified_at"]) == 2]
    fam13 = dict((f, sum(1 for s in s13 if s["family"] == f)) for f in "TDBA")
    pats = {}
    for s in s13:
        if s["family"] == "D":
            pats[s["origin"]["case"]] = pats.get(s["origin"]["case"], 0) + 1
    in_text("sec:certified: the search at d = 13", "The search of the Fast model at $d=13$, over $%s$ candidates of two to four faults, found %d "
            "failing sets, all with four faults: none of its $%s$ candidates with two faults and none of the $%s$ with three fails"
            % (ti(d13["candidates"]), len(s13), ti(by_w.get("2", 0)), ti(by_w.get("3", 0))))
    rep.add(g, "sec:certified: the 184 failing sets of d = 13 all have four faults",
            all(s["n_faults"] == 4 for s in s13), str(w["h13"]["by_n_faults"]))
    in_text("sec:certified: certified at d = 13", "All %d are certified at $p=0.006$ and %d at both values"
            % (sum(1 for s in s13 if "0.006" in s["certified_at"]), len(both13)))
    in_text("sec:certified: placements at d = 13", "Of the %d, %d are \\emph{placements} (family~D): the fault patterns of %d of "
            "the %d failing sets found at $d=9$" % (len(s13), fam13["D"], len(pats), v["f9_sets"]))
    in_text("app:repro: the 184 of d = 13 by family", "Of the %d failing sets at $d=13$, %s is the image already known, %d are "
            "placements, %s come from the mutation search and %s are subsets of logical paths"
            % (len(s13), WORDS.get(fam13["T"], fam13["T"]), fam13["D"], {3: "three"}.get(fam13["B"], fam13["B"]),
               {5: "five"}.get(fam13["A"], fam13["A"])))
    in_text("app:repro: the patterns of the placements of d = 13", "The %d placements belong to %d patterns, none of which "
            "accounts for more than %s" % (fam13["D"], len(pats), {16: "sixteen"}.get(max(pats.values()), max(pats.values()))))
    in_text("app:repro: not certified at p = 0.003 (d = 13)", "The %s of the %d that are not certified at $p=0.003$ fail at $p=0.006$ only"
            % (WORDS.get(len(s13) - len(both13), len(s13) - len(both13)), len(s13)))
    rep.add(g, "app:repro: the sets of d = 13 not certified at p = 0.003 are not failing sets at that p",
            all(not s["per_p"]["0.003"]["failing_set_in_double_precision"] for s in s13 if "0.003" not in s["certified_at"]))
    one13 = sum(1 for s in s13 if len(s["residual"]) == 1)
    one17 = sum(1 for s in s17 if len(s["residual"]) == 1)
    in_text("sec:discussion: a single residual event", "(%d of %d for the Accurate model, %d of %d for the Fast model) and in %d of "
            "the %d certified at $d=17$" % (sum(v["a_one_event"].values()), v["a_sets"], one13, len(s13), one17, len(s17)))
    acc_keys = dict((key_of_set(s), s) for s in cert["certified_accurate_d13.json"]["sets"])
    common = [s for s in s13 if key_of_set(s) in acc_keys]
    common_both = [s for s in common if len(s["certified_at"]) == 2 and len(acc_keys[key_of_set(s)]["certified_at"]) == 2]
    in_text("sec:accurate: sets certified for both models at d = 13", "%s are also certified failing sets of the Fast pipeline at "
            "$d=13$, with the same faults, %d of them at both values of $p$ for both models"
            % ({43: "Forty-three"}.get(len(common), str(len(common))), len(common_both)))
    for dist in ("17", "21"):
        pdist = w["s5b"]["per_distance"][dist]
        rep.add(g, "sec:certified: the search of stage 4 at d = %s: %d candidates, no failing set" % (dist, pdist["candidates"]),
                pdist["hits"] == 0 and "$%s$ candidates at each" % ti(pdist["candidates"]) in tex, "hits %s" % pdist["hits"])
        wts = {}
        for fam in pdist["candidates_per_family_basis_weight"].values():
            for b in fam.values():
                for k, n in b.items():
                    wts[k] = wts.get(k, 0) + n
        w["wts" + dist] = wts
    in_text("app:repro: candidates of stage 4 at d = 17 and 21 by weight", "at $d=17$, $%s$ candidates have two faults, $%s$ "
            "three and $%s$ four; at $d=21$, %s, $%s$ and $%s$"
            % (ti(w["wts17"]["2"]), ti(w["wts17"]["3"]), ti(w["wts17"]["4"]), plain_or_math(w["wts21"]["2"]).strip("$"),
               ti(w["wts21"]["3"]), ti(w["wts21"]["4"])))
    # ---- stage 5: the path search at d = 17 -------------------------------------------------------------
    h17 = w["h17"]
    f17 = w["f17"]
    fb = h17["failing_by_family_and_basis"]
    nf = lambda n: sum(1 for r in f17 if r["n_faults"] == str(n))
    cnf = lambda n: sum(1 for s in s17 if s["n_faults"] == n and s["certified_at"])
    in_text("sec:certified: no five-edge subset fails at d = 17", "None of the $%s$ subsets of five edges of the two paths fails, "
            "and %d of the $%s$ subsets of six edges do" % (ti(h17["candidates_by_n_faults"]["5"]), nf(6), ti(h17["candidates_by_n_faults"]["6"])))
    rep.add(g, "sec:certified: no failing set of five faults at d = 17 in the data", nf(5) == 0)
    # (the subsets of seven taken from inside failing sets of eight are a row of Table tab:path17, checked below)
    in_text("sec:certified: the samples of seven and eight at d = 17", "In uniform samples of %d subsets of seven edges and %d "
            "subsets of eight per basis, %d and %d of the seven-edge subsets fail in the two bases, and %d and %d of the "
            "eight-edge ones" % (h17["sampled_by_family_and_basis"]["A7"]["X"], h17["sampled_by_family_and_basis"]["A8"]["X"],
                                 fb.get("A7 X", 0), fb.get("A7 Z", 0), fb.get("A8 X", 0), fb.get("A8 Z", 0)))
    in_text("sec:certified: failing at d = 17", "In all, %d candidates fail, every one at both values of $p$" % len(f17))
    rep.add(g, "sec:certified: every failing set of d = 17 fails at both p",
            all(r["failing_set_at_0.003"] == "True" and r["failing_set_at_0.006"] == "True" for r in f17))
    # (two sentences of the text; six numbers)
    in_text("sec:certified: certified at d = 17", "The certificates were applied to all %d failing sets of six faults, all %d of "
            "seven and %d of the %d of eight. All %d sets examined are certified at both values of $p$; the other %d, all with "
            "eight faults, were not examined"
            % (nf(6), nf(7), cnf(8), nf(8), sum(1 for s in s17 if len(s["certified_at"]) == 2),
               h17["not_examined"]))
    rep.add(g, "sec:certified: every set of six and seven faults of d = 17 is certified", cnf(6) == nf(6) and cnf(7) == nf(7))
    six = [s for s in s17 if s["n_faults"] == 6]
    eight = [s for s in s17 if s["n_faults"] == 8]
    r6 = [s["per_p"][p]["matcher_guarantee"]["ratio_right"] for s in six for p in s["certified_at"]]
    m = re.search(r"The ratio of the weight of the right class to \$\\Wmin\$ is \$([0-9.]+)\$ to \$([0-9.]+)\$ for the "
                  r"six-fault sets at \$d=17\$", tex)
    rep.add(g, "app:repro: ratio to W_min of the six-fault sets of d = 17 (range, both p)",
            bool(m) and number_agrees(m.group(1), min(r6)) and number_agrees(m.group(2), max(r6)),
            "printed %s; data %.4f to %.4f" % (m.group(0) if m else "(not found)", min(r6), max(r6)))
    g8 = [s["per_p"]["0.006"]["exact_weights"]["raw"]["gap"] for s in eight]
    g6 = [s["per_p"]["0.006"]["exact_weights"]["raw"]["gap"] for s in six]
    m = re.search(r"differ in weight by \$([0-9.]+)\$ to \$([0-9.]+)\$ at \$p=0\.006\$", tex)
    rep.add(g, "app:repro: raw gap of the eight-fault sets of d = 17 at p = 0.006 (range)",
            bool(m) and number_agrees(m.group(1), min(g8)) and number_agrees(m.group(2), max(g8)),
            "printed %s; data %.4f to %.4f" % (m.group(0) if m else "(not found)", min(g8), max(g8)))
    m = re.search(r"against differences of \$([0-9.]+)\$ to \$([0-9.]+)\$ for the sets of six", tex)
    rep.add(g, "app:repro: raw gap of the six-fault sets of d = 17 at p = 0.006 (range)",
            bool(m) and number_agrees(m.group(1), min(g6)) and number_agrees(m.group(2), max(g6)),
            "printed %s; data %.4f to %.4f" % (m.group(0) if m else "(not found)", min(g6), max(g6)))
    # W_min at d = 13 and d = 17, both p (stored with the matcher's guarantee)
    wm = {}
    for dist, sets in (("13", s13), ("17", s17)):
        for s in sets:
            for p in PS:
                mg = s["per_p"][p].get("matcher_guarantee") or {}
                if mg.get("w_min") is not None:
                    wm[(dist, s["basis"], p)] = mg["w_min"]
    for dd in ("13", "17"):
        in_text("app:repro: W_min at d = %s" % dd, "At $d=%s$ it is $%.2f$ and $%.2f$ at $p=0.006$, and $%.2f$ and $%.2f$ at "
                "$p=0.003$" % ((dd,) + tuple(wm[(dd, b, p)] for p in ("0.006", "0.003") for b in "XZ")))
    rep.add(g, "app:repro: W_min at d = 13 of the Fast search equals that of the Accurate model's data",
            all(abs(wm[("13", b, "0.006")] - v["a_wmin"][b]) < 1e-9 for b in "XZ"))
    # whole weight below half W_min at d = 13 (Fast): W_right of the exact-weight certificate over w_min
    below = dict((p, sum(1 for s in s13 if p in s["certified_at"]
                         and s["per_p"][p]["exact_weights"]["raw"]["W_right"] < 0.5 * wm[("13", s["basis"], p)])) for p in PS)
    in_text("app:repro: whole weight below half of W_min at d = 13 (Fast)", "%d of the %d sets of the Fast model at $d=13$ are "
            "below $\\Wmin/2$ at $p=0.006$ and %d of the %d at $p=0.003$"
            % (below["0.006"], sum(1 for s in s13 if "0.006" in s["certified_at"]), below["0.003"],
               sum(1 for s in s13 if "0.003" in s["certified_at"])))
    rr = [s["per_p"][p]["matcher_guarantee"]["ratio_right"] for s in s13 for p in s["certified_at"]]
    m = re.search(r"at each value of \$p\$ at which it is certified \(ratios to \$\\Wmin\$ of \$([0-9.]+)\$ to \$([0-9.]+)\$\)", tex)
    rep.add(g, "app:repro: ratios to W_min of the sets certified at d = 13 (Fast search) lie in the printed range",
            bool(m) and all(s["per_p"][p]["matcher_guarantee"]["verdict"] == "below" for s in s13 for p in s["certified_at"])
            and float(m.group(1)) - 5e-4 <= min(rr) and max(rr) <= float(m.group(2)) + 5e-4,
            "printed %s to %s; data %.4f to %.4f (the images of d = 11 are not in the data)"
            % (m.group(1) if m else "?", m.group(2) if m else "?", min(rr), max(rr)))
    # the six-fault sets of d = 17: where they lie on the path (positions from 0; the paper numbers edges from 1)
    pos6 = [[int(x) for x in s["origin"]["positions_on_path_1"]] for s in six]
    spans = [max(q) - min(q) + 1 for q in pos6]
    in_text("app:repro: span of the six-fault sets of d = 17", "the %d six-fault sets span %s to %s consecutive edges, %d of them "
            "among edges 1 to 10 and %d among edges 7 to 17"
            % (len(six), {7: "seven"}.get(min(spans), min(spans)), {11: "eleven"}.get(max(spans), max(spans)),
               sum(1 for q in pos6 if max(q) <= 9), sum(1 for q in pos6 if min(q) >= 6)))
    in_text("app:repro: six-fault sets of d = 17 with a single residual event", "Of the %d six-fault sets that leave a single residual "
            "event, 67 leave it on one of the two central detectors"
            % sum(1 for s in six if len(s["residual"]) == 1))
    rep.add(g, "sec:certified: every six-fault set of d = 17 contains the eighth or the ninth edge",
            all(7 in q or 8 in q for q in pos6) and "contains the eighth or the ninth edge" in tex)
    a4 = dict((dist, sum(w["s5b"]["per_distance"][dist]["candidates_per_family_basis_weight"][b]["A"].get("4", 0) for b in "XZ"))
              for dist in ("13", "17", "21"))
    in_text("sec:discussion: four-fault path subsets of the Fast pipeline", "%s of $%s$ subsets of logical paths fail at $d=13$, and "
            "none of $%s$ at $d=17$ and $21$" % ({5: "five"}.get(fam13["A"], fam13["A"]), ti(a4["13"]), ti(a4["17"] + a4["21"])))
    every = [s for n in CERTIFIED_FILES + STAGE_FILES for s in cert[n]["sets"] if s["certified_at"]
             and n not in ("certified_fast_d11.json", "certified_fast_d13.json")]
    gd = min(s["per_p"][p]["exact_weights"][k]["gap"] / s["per_p"][p]["exact_weights"][k]["delta"]
             for s in every for p in s["certified_at"] for k in ("raw", "residual"))
    mr = min(s["interval_certificate"]["min_ratio"] for s in every)
    m = re.search(r"the exact logit of every decision lies at least (\d+) times the radius of its enclosing interval from zero, "
                  r"and the minimum weights of the two logical classes differ by about \$([0-9\\,]+)\$ times", tex)
    rep.add(g, "sec:certified: the widest margins over Table tab:margins (|z_v|/radius and gap/delta)",
            bool(m) and int(mr) == int(m.group(1)) and number_agrees(m.group(2), gd, loose_int=True),
            "printed %s; data %.1f and %.0f" % (m.group(0)[:60] + "..." if m else "(not found)", mr, gd))
    # ---- Table tab:path17 -------------------------------------------------------------------------------
    rows = table_rows(raw, "tab:path17")
    want = [("5", "all", "A5"), ("6", "all", "A6"), ("7", "sample", "A7"), ("7", "adaptive", "R7"), ("8", "sample", "A8")]
    certfam = lambda fam: sum(1 for s in s17 if s["family"] == fam and s["certified_at"])
    popul = {"5": 6188, "6": 12376, "7": 19448, "8": 24310}           # C(17, k): the subsets of one path of 17 edges
    from math import comb
    for (k, kind, fam), cells in zip(want, rows):
        ev = h17["evaluated_by_family_and_basis"][fam]
        evaluated = ev["X"] if ev["X"] == ev["Z"] else None
        fx, fz = fb.get(fam + " X", 0), fb.get(fam + " Z", 0)
        exp = [("weight", k, "text"), ("candidates", kind, "text"),
               ("subsets per basis", comb(17, int(k)) if kind != "adaptive" else "--", "num" if kind != "adaptive" else "text"),
               ("evaluated per basis", evaluated, "num"),
               ("fail", "%d, %d" % (fx, fz), "text"),
               ("certified", str(certfam(fam)) if certfam(fam) else "--", "text")]
        compare_cells(rep, "tab:path17, weight %s (%s)" % (k, kind), cells, exp)
    if len(rows) != len(want):
        rep.add(g, "tab:path17 has %d rows" % len(want), False, "%d rows" % len(rows))
    # ---- stage 6: d = 21 --------------------------------------------------------------------------------
    c21 = w["c21"]
    fams = [("P21-CTRL", "(i) six faults alone (6)"), ("P21-E1", "(ii) one more after a gap (7)"),
            ("P21-E2", "(iii) last run lengthened (8)"), ("P21-T", "(iv) $d=17$ sets placed (7, 8)")]
    rows = table_rows(raw, "tab:predict")
    fail21, cert21 = {}, {}
    for (fam, name), cells in zip(fams, rows):
        rs = [r for r in c21 if r["family"] == fam]
        nfail = sum(1 for r in rs if r["failing_set_at_0.003"] == "True" and r["failing_set_at_0.006"] == "True")
        nsome = sum(1 for r in rs if r["failing_set_at_0.003"] == "True" or r["failing_set_at_0.006"] == "True")
        ncert = sum(1 for r in rs if "0.006" in r["certified_at"].split())
        fail21[fam], cert21[fam] = nsome, ncert
        lens = sorted(set(int(r["string_left_edges"]) for r in rs))
        pred = set(r["prediction"] for r in rs)
        faults = sorted(set(int(r["n_faults"]) for r in rs))
        exp = [("family", "%s (%s)" % (name.rsplit(" (", 1)[0], ", ".join(str(x) for x in faults)), "text"),
               ("predicted to fail", "yes" if pred == {"fails"} else "no" if pred == {"does not fail"} else repr(pred), "text"),
               ("fail", "%d of %d" % (nfail, len(rs)), "text"),
               ("string left", "%d--%d" % (lens[0], lens[-1]) if len(lens) > 1 else str(lens[0]), "text"),
               ("certified", str(ncert) if ncert else "--", "text")]
        compare_cells(rep, "tab:predict, family %s" % fam, cells, exp)
        rep.add(g, "tab:predict, family %s: failing at one p is failing at both" % fam, nfail == nsome)
    rep.add(g, "tab:predict: the four families and 148 sets", len(rows) == 4 and len(c21) == 148 and
            sum(1 for r in c21 if r["family"] in dict(fams)) == 148, "%d rows, %d sets" % (len(rows), len(c21)))
    in_text("sec:predict: 148 sets written before evaluation", "we wrote %d fault sets to a file" % len(c21))
    in_text("sec:predict: lengthening the last run", "gives a failing set in every case, %d of %d" % (fail21["P21-E2"],
            sum(1 for r in c21 if r["family"] == "P21-E2")))
    in_text("sec:predict: one more after a gap", "Adding one fault after a gap of one edge gives none, %d of %d"
            % (fail21["P21-E1"], sum(1 for r in c21 if r["family"] == "P21-E1")))
    n7 = sum(1 for s in s21 if s["family"] == "P21-T" and s["n_faults"] == 7 and s["certified_at"])
    in_text("sec:predict: seven-fault sets of family (iv)", "%s sets of family~(iv) have seven faults" % {6: "Six"}.get(n7, str(n7)))
    rep.add(g, "sec:predict: no decision of the 148 sets lies inside the margin of rule 1",
            min(float(r["decision_margin"]) for r in c21) > s1["fast"]["margin"],
            "smallest margin %.4f, margin of rule 1 %.4f" % (min(float(r["decision_margin"]) for r in c21), s1["fast"]["margin"]))
    rep.add(g, "sec:predict: every failing set of d = 21 satisfies the two proofs at both p",
            all(s["per_p"]["0.003"]["two_proofs"] and s["per_p"]["0.006"]["two_proofs"] for s in s21))
    for fam, word in (("P21-CTRL", "family~(i)"), ("P21-E1", "family~(ii)"), ("P21-E2", "family~(iii)"), ("P21-T", "family~(iv)")):
        xs = [float(r["string_weight_over_path_at_0.006"]) for r in c21 if r["family"] == fam]
        m = re.search(r"\$([0-9.]+)\$ to \$([0-9.]+)\$ (?:of the path )?in %s(?![iv])" % re.escape(word), tex)
        rep.add(g, "sec:predict: weight of the string left over the path, %s (p = 0.006)" % word,
                bool(m) and number_agrees(m.group(1), min(xs)) and number_agrees(m.group(2), max(xs)),
                "printed %s; data %.4f to %.4f" % (m.group(0) if m else "(not found)", min(xs), max(xs)))
    in_text("tab:summary: the four families of d = 21", "Fast & 21 & %d fixed in advance & %d--%d & %s & %s, at $p=0.006$ & %s faults (%d sets) \\\\"
            % (len(c21), min(int(r["n_faults"]) for r in c21), max(int(r["n_faults"]) for r in c21),
               "; ".join(str(fail21[f]) for f, _ in fams), "; ".join(str(cert21[f]) if cert21[f] else "--" for f, _ in fams),
               small["certified_fast_d21.json"], sum(1 for s in s21 if s["n_faults"] == small["certified_fast_d21.json"] and s["certified_at"])))
    # ---- Table tab:summary: rows of stages 4 and 5 -------------------------------------------------------
    in_text("tab:summary: the search at d = 13 (stage 4)", "Fast & 13 & %s & 2--4 & %d & %d (%d) & %d faults (%d sets) \\\\"
            % (mth(d13["candidates"]), len(s13), len(cert13), len(both13), small["certified_fast_d13_search.json"],
               sum(1 for s in cert13 if s["n_faults"] == small["certified_fast_d13_search.json"])))
    for dist in ("17", "21"):
        pdist = w["s5b"]["per_distance"][dist]
        in_text("tab:summary: the search at d = %s (stage 4)" % dist, "Fast & %s & %s & 2--4 & %d & -- & -- \\\\"
                % (dist, mth(pdist["candidates"]), pdist["hits"]))
    in_text("tab:summary: the path search at d = 17 (stage 5)", "Fast & 17 & %s path subsets & %d--%d & %d & %d (%d) of %d examined "
            "& %d faults (%d sets) \\\\" % (mth(h17["candidates"]), min(int(k) for k in h17["candidates_by_n_faults"]),
                                            max(int(k) for k in h17["candidates_by_n_faults"]), len(f17),
                                            sum(1 for s in s17 if s["certified_at"]), sum(1 for s in s17 if len(s["certified_at"]) == 2),
                                            len(s17), small["certified_fast_d17.json"], cnf(small["certified_fast_d17.json"])))
    # ---- Table tab:margins ------------------------------------------------------------------------------
    rows = dict((r[0], r) for r in table_rows(raw, "tab:margins"))
    def margins_cells(m, n_text=None, med=None, smallest=None, above=None, inside=None):
        return [("certified sets", n_text or str(m["n"]), "text"), ("largest radius", m["radius"], "num"),
                ("smallest |z_v|/radius", m["ratio"], "num"), ("smallest gap", None, None),
                ("median margin", med, None if med is None else "num"),
                ("smallest margin", smallest, None if smallest is None else "num"),
                ("margin above the 16-bit difference", above, "text"), ("inside the margin of rule 1", inside, "text")]
    def gap_cell(rep_where, cell, m):
        mm = re.match(r"^\$([0-9.]+)\$ \((.*)\)$", cell.strip())
        ok = bool(mm) and number_agrees(mm.group(1), m["gap"]) and number_agrees(mm.group(2), m["gap_delta"], loose_int=True)
        rep.add(g, rep_where + ": smallest gap (in units of delta)", ok, "printed %s, data %.4f (%.4g)" % (cell, m["gap"], m["gap_delta"]))
    for label, sets, model in (("Fast, 9", cert["certified_fast_d9.json"]["sets"], s1["fast"]),
                               ("Fast, 13", s13, s1["fast"]), ("Fast, 17", s17, s1["fast"]),
                               ("Accurate, 13", cert["certified_accurate_d13.json"]["sets"], s1["accurate"])):
        m = margins_row([s for s in sets if s["certified_at"]], model)
        cells = rows.get(label)
        if not cells:
            rep.add(g, "tab:margins, row %s" % label, False, "row not found")
            continue
        exp = margins_cells(m, med=m["median"], smallest=m["smallest"], above="%d sets" % m["above"],
                            inside=("%d sets" % m["inside"]) if m["inside"] else "none")
        compare_cells(rep, "tab:margins, row %s" % label, cells[1:], exp)
        gap_cell("tab:margins, row %s" % label, cells[4], m)
    cells = rows.get("Fast, 21")
    e2 = [s for s in s21 if s["family"] == "P21-E2"]
    t4 = [s for s in s21 if s["family"] == "P21-T"]
    m = margins_row(s21, s1["fast"])
    me, mt = margins_row(e2, s1["fast"]), margins_row(t4, s1["fast"])
    if cells:
        exp = margins_cells(m, n_text="%d; %d" % (len(e2), len(t4)), med=None, smallest=None,
                            above="all sets" if m["above"] == m["n"] else "%d sets" % m["above"],
                            inside="none" if m["inside"] == 0 else "%d sets" % m["inside"])
        compare_cells(rep, "tab:margins, row Fast, 21", cells[1:], exp)
        gap_cell("tab:margins, row Fast, 21", cells[4], m)
        med = [x.strip() for x in cells[5].split(";")]
        sm = [x.strip() for x in cells[6].split(";")]
        rep.add(g, "tab:margins, row Fast, 21: median and smallest margin of families (iii) and (iv)",
                len(med) == 2 and len(sm) == 2 and number_agrees(med[0], me["median"]) and number_agrees(med[1], mt["median"])
                and number_agrees(sm[0], me["smallest"]) and number_agrees(sm[1], mt["smallest"]),
                "printed %s and %s; data %.4f; %.4f and %.4f; %.4f" % (cells[5], cells[6], me["median"], mt["median"],
                                                                       me["smallest"], mt["smallest"]))
    else:
        rep.add(g, "tab:margins, row Fast, 21", False, "row not found")
    # ---- the budget of the Fast model (stages 4 to 6) ---------------------------------------------------
    led5b, led6, led7b = w["led5b"], w["led6"], w["led7b"]
    total = led7b["prior_evaluations"] + led7b["evaluations_started"]
    stage6 = total - led6["prior_evaluations"] - led6["evaluations_started"]
    in_text("record: budget of the Fast model", "$%s$ of the $%s$ allowed, namely" % (ti(total), ti(led7b["cap"])))
    in_text("record: the search of stage 4 in the budget", "$%s$ in the search of stage~4" % ti(led5b["evaluations_started"]))
    in_text("record: stage 5 in the budget", "$%s$ in stage~5, namely its $%s$ candidates"
            % (ti(led6["evaluations_started"]), ti(h17["candidates"])))
    in_text("record: stage 6 in the budget", "$%s$ in stage~6" % ti(stage6))
    in_text("record: what remains of the budget", "Of the $%s$ that then remained" % ti(led7b["cap"] - total))
    in_text("record: what remained after stage 5", "$%s$ evaluations of the budget remained after it"
            % ti(led7b["cap"] - led6["prior_evaluations"] - led6["evaluations_started"]))
    # ---- measurement F (exploratory): Table tab:rates and the text ----------------------------------------
    rf = dict(((r["p"], r["basis"]), r) for r in w["rf"])
    rows = table_rows(raw, "tab:rates")
    p_cur = None
    seen = set()
    for cells in rows:
        if cells and cells[0]:
            p_cur = cells[0].strip("$")
        if len(cells) < 2:
            continue
        basis = cells[1].strip("$")
        r = rf.get((p_cur, basis))
        if r is None:
            rep.add(g, "tab:rates, row p = %s, %s" % (p_cur, basis), False, "no such row in data/rates_measure_f.csv")
            continue
        seen.add((p_cur, basis))
        mm = re.match(r"^\$([0-9.]+)\$ \(\$([0-9.]+)\$--\$([0-9.]+)\$\)$", cells[8]) if len(cells) > 8 else None
        exp = [("p", None, None), ("basis", None, None), ("shots", float(r["shots"]), "num"),
               ("errors, pipeline", float(r["err_pipeline"]), "num"), ("errors, PyMatching alone", float(r["err_matcher"]), "num"),
               ("n10", float(r["pipeline_wrong_only"]), "num"), ("n01", float(r["matcher_wrong_only"]), "num"),
               ("sign test", float(r["sign_p"]), "num"), ("ratio", None, None)]
        compare_cells(rep, "tab:rates, row p = %s, %s" % (p_cur, basis), cells, exp)
        rep.add(g, "tab:rates, row p = %s, %s: ratio and its interval" % (p_cur, basis),
                bool(mm) and number_agrees(mm.group(1), float(r["ratio"])) and number_agrees(mm.group(2), float(r["ratio_lo"]))
                and number_agrees(mm.group(3), float(r["ratio_hi"])),
                "printed %s; data %.4f (%.4f to %.4f)" % (cells[8] if len(cells) > 8 else "?", float(r["ratio"]),
                                                          float(r["ratio_lo"]), float(r["ratio_hi"])))
    rep.add(g, "tab:rates lists the 12 rows of data/rates_measure_f.csv", seen == set(rf), "%d of %d" % (len(seen), len(rf)))
    fb_ = lambda p: rf[(p, "both")]
    in_text("sec:ratesmethod: exploratory counts at p = 0.0015", "Fast pipeline made %s logical errors against %s for PyMatching "
            "alone in $%s$ shots at $p=0.0015$" % (fb_("0.0015")["err_pipeline"], fb_("0.0015")["err_matcher"], plain_sci(fb_("0.0015")["shots"])))
    in_text("sec:ratesmethod: exploratory counts at p = 0.001", "and %s against %s in $%s$ shots at $p=0.001$"
            % (fb_("0.001")["err_pipeline"], fb_("0.001")["err_matcher"], plain_sci(fb_("0.001")["shots"])))
    # (the two ratios of the exploratory measurement are printed once in the text, in the sentence checked next, and
    # in Table tab:rates)
    in_text("sec:rates: exploratory ratios side by side", "There the ratios were $%.2f$ ($%.2f$ to $%.2f$) at $p=0.0015$ and $%.2f$ "
            "($%.2f$ to $%.2f$) at $p=0.001$" % tuple(float(fb_(p)[k]) for p in ("0.0015", "0.001") for k in ("ratio", "ratio_lo", "ratio_hi")))
    in_text("sec:ratesmethod: exploratory counts at p = 0.003 and 0.002", "$%s$ against $%s$ in $%s$ shots and %s against %s in $%s$"
            % (ti(fb_("0.003")["err_pipeline"]), ti(fb_("0.003")["err_matcher"]), plain_sci(fb_("0.003")["shots"]),
               fb_("0.002")["err_pipeline"], fb_("0.002")["err_matcher"], plain_sci(fb_("0.002")["shots"])))
    rep.add(g, "sec:ratesmethod: not significant at p = 0.003 and 0.002, significant at 0.0015 and 0.001",
            [fb_(p)["sign_rejects"] for p in ("0.003", "0.002", "0.0015", "0.001")] == ["False", "False", "True", "True"])
    x = rf[("0.003", "X")]
    in_text("app:explor: the X basis at p = 0.003", "In our $10^6$ shots of the $X$ basis the pipeline made $%s$ logical errors "
            "against $%s$ for PyMatching alone, a ratio of $%.3f$. Its conditional interval, $%.3f$ to $%.3f$"
            % (ti(x["err_pipeline"]), ti(x["err_matcher"]), float(x["ratio"]), float(x["ratio_lo"]), float(x["ratio_hi"])))
    rep.add(g, "app:explor: 10^6 shots of the X basis at p = 0.003", int(x["shots"]) == 1000000, x["shots"])
    z = rf[("0.003", "Z")]
    in_text("app:explor: the Z basis at p = 0.003", "it made $%s$ against $%s$ in $9\\times10^5$ shots" % (ti(z["err_pipeline"]),
            ti(z["err_matcher"])))
    rep.add(g, "app:explor: 9x10^5 shots of the Z basis at p = 0.003", int(z["shots"]) == 900000, z["shots"])
    shots_f = sum(int(fb_(p)["shots"]) for p in ("0.003", "0.002", "0.0015", "0.001"))
    in_text("record: shots of the exploratory measurement", "records $%s$ sampled shots" % ti(shots_f))
    in_text("app:repro: double-precision re-evaluations of F", "None of these $%s$ re-evaluations changed an outcome"
            % ti(w["f_ledger"]["totals"]["double_precision_passes_of_the_measurement"]))
    pct = ["%d\\%%" % round(100.0 * int(fb_(p)["shots"]) / int(fb_(p)["shots_planned"])) for p in ("0.003", "0.002", "0.0015", "0.001")]
    in_text("app:repro: the share of the planned shots reached by F", "at $%s$, $%s$, $%s$ and $%s$ of that number"
            % tuple(pct))
    # the figure of the rates reads paper/data/measure_f_rates.csv: its values are those of data/
    with open(P("paper/data/measure_f_rates.csv"), encoding="utf-8", newline="") as f:
        pr = list(csv.DictReader(f))
    bad = []
    for r in pr:
        d_ = rf.get((r["p"], "both"))
        for k in ("shots", "err_pipeline", "err_matcher", "n10", "n01", "ratio", "ratio_lo", "ratio_hi", "rate_pipeline",
                  "rate_matcher", "sign_p"):
            mine = {"n10": "pipeline_wrong_only", "n01": "matcher_wrong_only"}.get(k, k)
            if d_ is None or rel_diff(float(r[k]), float(d_[mine])) > 1e-5:
                bad.append("%s %s" % (r["p"], k))
    rep.add(g, "fig:rates: paper/data/measure_f_rates.csv agrees with data/rates_measure_f.csv (to 1e-5)", not bad and len(pr) == 4,
            ", ".join(bad[:5]))
    # ---- measurement G (pre-specified): Table tab:confirm and the text ------------------------------------
    rg = dict(((r["order"], r["basis"]), r) for r in w["rg"])
    order_of = {("Fast", "9", "0.0015"): "1", ("Fast", "9", "0.001"): "2", ("Fast", "11", "0.0015"): "3",
                ("Accurate", "9", "0.0015"): "4"}
    rows = table_rows(raw, "tab:confirm")
    for cells in rows:
        model = cells[0].replace("$^{a}$", "").strip()
        key = (model, cells[1].strip(), cells[2].strip("$"))
        o = order_of.get(key)
        if o is None:
            rep.add(g, "tab:confirm, row %s" % (key,), False, "not an order of the measurement")
            continue
        r = rg[(o, "both")]
        mm = re.match(r"^\$([0-9.]+)\$ \(\$([0-9.]+)\$--\$([0-9.]+)\$\)$", cells[9])
        same = int(r["vendor_same"]) == int(r["shots_given_to_the_vendor"]) and int(r["vendor_different"]) == 0
        exp = [("model", None, None), ("d", None, None), ("p", float(r["p"]), "num"), ("shots", float(r["shots"]), "num"),
               ("errors, pipeline", float(r["err_pipeline"]), "num"), ("errors, PyMatching", float(r["err_matcher"]), "num"),
               ("n10", float(r["pipeline_wrong_only"]), "num"), ("n01", float(r["matcher_wrong_only"]), "num"),
               ("sign test", float(r["sign_p"]), "num"), ("ratio", None, None),
               ("given to the vendor", "%s, %s" % (mth(int(r["shots_given_to_the_vendor"])), "all same" if same else "NOT all same"), "text")]
        compare_cells(rep, "tab:confirm, order %s (%s, d = %s, p = %s)" % ((o,) + key), cells, exp)
        rep.add(g, "tab:confirm, order %s: ratio and its interval" % o,
                bool(mm) and number_agrees(mm.group(1), float(r["ratio"])) and number_agrees(mm.group(2), float(r["ratio_lo"]))
                and number_agrees(mm.group(3), float(r["ratio_hi"])),
                "printed %s; data %.4f (%.4f to %.4f)" % (cells[9], float(r["ratio"]), float(r["ratio_lo"]), float(r["ratio_hi"])))
        rep.add(g, "tab:confirm, order %s: the five pairs coincide and all reject at 0.0125 (%s)" % (o, r["decision"]),
                r["five_pairs_coincide"] == "True" and r["five_pairs_all_reject"] == "True" and float(r["sign_p"]) < 0.0125)
    rep.add(g, "tab:confirm has the four orders", len(rows) == 4, "%d rows" % len(rows))
    G = lambda o: rg[(o, "both")]
    for o, where in (("1", "p = 0.0015"), ("2", "p = 0.001")):
        r = G(o)
        notrun = int(r["shots"]) - int(r["shots_given_to_the_vendor"])
        rep.add(g, "sec:rates: shots not given to the vendor's code, order %s (%s)" % (o, where), "$%s$" % ti(notrun) in tex, ti(notrun))
    in_text("sec:rates: the sign tests of the confirmation", "$%s$ against $%s$ at $p=0.0015$ ($p$-value $%s$) and $%s$ against $%s$ at "
            "$p=0.001$ ($%s$)"
            % (G("1")["pipeline_wrong_only"], G("1")["matcher_wrong_only"], sci(float(G("1")["sign_p"]), 2),
               G("2")["pipeline_wrong_only"], G("2")["matcher_wrong_only"], sci(float(G("2")["sign_p"]), 2)))
    # (the two values of p are in two sentences; twelve numbers)
    in_text("sec:rates: the confirmation (text)", "At $p=0.0015$ it made %s logical errors against %s for PyMatching alone in $%s$ "
            "shots, a ratio of $%.2f$ ($95\\%%$ "
            "conditional interval $%.2f$ to $%.2f$). At $p=0.001$ it made %s against %s in $%s$ shots, a ratio of $%.2f$ "
            "($%.2f$ to $%.2f$)" % (G("1")["err_pipeline"], G("1")["err_matcher"], plain_sci(G("1")["shots"]), float(G("1")["ratio"]), float(G("1")["ratio_lo"]),
                                    float(G("1")["ratio_hi"]), G("2")["err_pipeline"], G("2")["err_matcher"], plain_sci(G("2")["shots"]),
                                    float(G("2")["ratio"]), float(G("2")["ratio_lo"]), float(G("2")["ratio_hi"])))
    # the abstract gives the two ratios rounded to one decimal; the conclusion gives them with their intervals
    in_text("abstract: the confirmation (ratios rounded)", "made about %.1f and %.1f times as many logical errors as PyMatching alone"
            % (float(G("1")["ratio"]), float(G("2")["ratio"])))
    in_text("conclusion: the confirmation", "the ratios were $%.2f$ ($95\\%%$ conditional interval $%.2f$ to $%.2f$) and $%.2f$ "
            "($%.2f$ to $%.2f$)" % (float(G("1")["ratio"]), float(G("1")["ratio_lo"]), float(G("1")["ratio_hi"]),
                                    float(G("2")["ratio"]), float(G("2")["ratio_lo"]), float(G("2")["ratio_hi"])))
    # one sentence gives the shots that NVIDIA's program received and those it was not run on, for the two values of
    # p; the counts n10 and n01 of each order are cells of Table tab:confirm and of the sign tests above; that
    # NVIDIA's program returned the same outcome on every shot given to it is checked for the four orders
    gv = dict((o, int(G(o)["shots_given_to_the_vendor"])) for o in "1234")
    in_text("sec:rates: shots given to the vendor's code and not given, orders 1 and 2", "At $d=9$ the program received $%s$ of "
            "the $%s$ shots at $p=0.0015$ and $%s$ of the $%s$ at $p=0.001$, $%s$ in all, and was not run on the other $%s$ and $%s$"
            % (ti(gv["1"]), plain_sci(G("1")["shots"]), ti(gv["2"]), plain_sci(G("2")["shots"]), ti(gv["1"] + gv["2"]),
               ti(int(G("1")["shots"]) - gv["1"]), ti(int(G("2")["shots"]) - gv["2"])))
    all_same = all(int(G(o)["vendor_same"]) == gv[o] and int(G(o)["vendor_different"]) == 0 for o in "1234")
    said = tex.count(squeeze("NVIDIA's unmodified program returned the same outcome"))
    rep.add(g, "introduction, sec:ratesmethod, conclusion: NVIDIA's program returned the same outcome on every shot given to it "
               "(the four orders in the data; the sentence in the text)", all_same and said >= 3,
            "same %s, different %s; the sentence occurs %d time(s)"
            % ([G(o)["vendor_same"] for o in "1234"], [G(o)["vendor_different"] for o in "1234"], said))
    dm = dict((o, json.loads(G(o)["vendor_decisions_differing_inside_the_margin"])) for o in "1234")
    in_text("sec:rates: decisions of the vendor's module differing inside the margin (orders 1, 2)",
            "The module took %d and %d decisions differently at $p=0.0015$ and $0.001$ with compilation, and %d and %d without it"
            % (dm["1"]["asshipped"], dm["2"]["asshipped"],
                                                                                dm["1"]["asshipped_nocompile"], dm["2"]["asshipped_nocompile"]))
    pb = dict((b, rg[("2", b)]) for b in "XZ")
    in_text("sec:rates: the Z basis at p = 0.001", "The exception is the $Z$ basis at $p=0.001$, with %s against %s ($p$-value $%.3f$)"
            % (pb["Z"]["pipeline_wrong_only"], pb["Z"]["matcher_wrong_only"], float(pb["Z"]["sign_p"])))
    n_rej = sum(1 for o in "12" for b in "XZ" if rg[(o, b)]["sign_rejects"] == "True"
                and int(rg[(o, b)]["pipeline_wrong_only"]) > int(rg[(o, b)]["matcher_wrong_only"]))
    rep.add(g, "sec:rates: each basis alone rejects in three of the four cases (orders 1, 2)", n_rej == 3, "%d of 4" % n_rej)
    rep.add(g, "sec:rates: each basis alone shows the excess (n10 > n01) in the four cases",
            all(int(rg[(o, b)]["pipeline_wrong_only"]) > int(rg[(o, b)]["matcher_wrong_only"]) for o in "12" for b in "XZ"))
    r3 = G("3")
    in_text("sec:rates: the prediction at d = 11", "made %s logical errors and PyMatching alone %s, a ratio of $%.2f$ ($95\\%%$ conditional "
            "interval $%.2f$ to $%.2f$)" % (r3["err_pipeline"], r3["err_matcher"], float(r3["ratio"]), float(r3["ratio_lo"]), float(r3["ratio_hi"])))
    in_text("sec:rates: the sign test at d = 11", "$%s$ against $%s$ ($p$-value $%s$;" % (r3["pipeline_wrong_only"],
            r3["matcher_wrong_only"], sci(float(r3["sign_p"]), 2)))
    num_in_text(rep, tex, "sec:rates: the matcher's rate at d = 11", "The matcher's measured rate turned out to be", float(r3["rate_matcher"]))
    in_text("sec:rates: shots given to the vendor's code and not given, and its module's decisions, at d = 11", "NVIDIA's "
            "program received $%s$ of the $%s$ shots and was not run on the other $%s$; its module took %d decisions differently "
            "from ours with compilation and %d without"
            % (ti(gv["3"]), plain_sci(r3["shots"]), ti(int(r3["shots"]) - gv["3"]), dm["3"]["asshipped"], dm["3"]["asshipped_nocompile"]))
    rep.add(g, "sec:rates: shots not given to the vendor at d = 11",
            "$%s$" % ti(int(r3["shots"]) - int(r3["shots_given_to_the_vendor"])) in tex, ti(int(r3["shots"]) - int(r3["shots_given_to_the_vendor"])))
    r4 = G("4")
    # (the direction in one sentence; the counts, the shots, the ratio and its interval in another)
    in_text("sec:rates: the Accurate model at d = 9: the direction", "The Accurate pipeline, in our implementation, made %s logical "
            "errors than PyMatching alone at $d=9$" % ("fewer" if int(r4["err_pipeline"]) < int(r4["err_matcher"]) else "more"))
    in_text("sec:rates: the Accurate model at d = 9", "claims no performance: %s against %s in $%s$ shots (ratio $%.2f$, $%.2f$ to "
            "$%.2f$)" % (r4["err_pipeline"], r4["err_matcher"], plain_sci(r4["shots"]), float(r4["ratio"]), float(r4["ratio_lo"]),
                         float(r4["ratio_hi"])))
    in_text("sec:rates: the sign test of the Accurate model", "$%s$ against $%s$ ($p$-value $%s$;" % (r4["pipeline_wrong_only"],
            r4["matcher_wrong_only"], sci(float(r4["sign_p"]), 2)))
    m = re.search(r"(?:performance, the|\. The) matcher's measured rate was \$([0-9.]+\\times10\^\{-?\d+\})\$", tex)
    rep.add(g, "sec:rates: the matcher's rate of the Accurate comparison", bool(m) and number_agrees(m.group(1), float(r4["rate_matcher"])),
            "printed %s; data %.4g" % (m.group(1) if m else "(not found)", float(r4["rate_matcher"])))
    in_text("sec:rates: shots given to the vendor's code and its module's decisions, Accurate", "NVIDIA's program received $%s$ "
            "of these shots; its module took %d decisions differently from ours with compilation and %d without"
            % (ti(gv["4"]), dm["4"]["asshipped"], dm["4"]["asshipped_nocompile"]))
    rep.add(g, "sec:rates: shots not given to the vendor, Accurate",
            "$%s$" % ti(int(r4["shots"]) - int(r4["shots_given_to_the_vendor"])) in tex, ti(int(r4["shots"]) - int(r4["shots_given_to_the_vendor"])))
    rf15 = fb_("0.0015")
    m = re.search(r"exploratory measurement found at \$d=9\$ and \$p=0\.0015\$ \(\$([0-9.]+\\times10\^\{-?\d+\})\$\)", tex)
    rep.add(g, "sec:rates: the matcher's rate of F at p = 0.0015", bool(m) and number_agrees(m.group(1), float(rf15["rate_matcher"])),
            "printed %s; data %.4g" % (m.group(1) if m else "(not found)", float(rf15["rate_matcher"])))
    gl = w["g_ledger"]
    in_text("sec:ratesmethod: shots of the three runs", "($2\\times10^7$, $8\\times10^6$ and $6\\times10^6$)")
    rep.add(g, "sec:ratesmethod: shots of the three runs in the data", [gl[k]["screened_shots"] for k in ("GA", "GB", "GC")]
            == [20000000, 8000000, 6000000], str([gl[k]["screened_shots"] for k in ("GA", "GB", "GC")]))
    in_text("sec:ratesmethod: double-precision passes and the vendor's module", "they needed $%s$, $%s$ and $%s$ double-precision passes "
            "and $%s$, $%s$ and $%s$ evaluations of NVIDIA's module"
            % tuple(ti(gl[k][f]) for f in ("double_precision_passes", "passes_of_nvidias_module") for k in ("GA", "GB", "GC")))
    # ---- Fig. fig:sizes (stages 4 to 6 added) and Fig. fig:floor (now read from paper/data/floor.csv) --------
    in_text("fig:sizes: smallest certified sets of the Fast pipeline", "coordinates {(9,%d) (11,%d) (12.78,%d)};"
            % (small["certified_fast_d9.json"], small["certified_fast_d11.json"],
               min(small["certified_fast_d13.json"], small["certified_fast_d13_search.json"])))
    in_text("fig:sizes: smallest certified set of the Accurate pipeline", "coordinates {(13.22,%d)};" % small["certified_accurate_d13.json"])
    in_text("fig:sizes: smallest certified path subsets at d = 17 and 21", "coordinates {(17,%d) (21,%d)};"
            % (small["certified_fast_d17.json"], small["certified_fast_d21.json"]))
    with open(P("paper/data/floor.csv"), encoding="utf-8", newline="") as f:
        pf = list(csv.DictReader(f))
    with open(D("floor_fast_d9.csv"), encoding="utf-8", newline="") as f:
        df = dict((r["k"], r) for r in csv.DictReader(f))
    bad = [r["k"] for r in pf if r["k"] not in df or rel_diff(float(r["F_X"]), float(df[r["k"]]["F_pipe_X"])) > 1e-9
           or rel_diff(float(r["F_Z"]), float(df[r["k"]]["F_pipe_Z"])) > 1e-9 or rel_diff(float(r["p"]), float(df[r["k"]]["p"])) > 1e-9]
    rep.add(g, "fig:floor: the %d points read from paper/data/floor.csv are those of data/floor_fast_d9.csv (to 1e-9)" % len(pf),
            bool(pf) and not bad and len(pf) == len(df), ", ".join(bad[:5]))
    rep.add(g, "fig:floor: the figure reads paper/data/floor.csv", "{\\FCdir ../data/floor.csv}" in raw)


def check_paper_pairs(rep, raw, tex, v, cert):
    """The study of all pairs of mechanisms at d = 9 (Sec. sec:pairs and the sentences that cite it; added
    2026-11-29): data/pairs_d9_study.json against the text."""
    g = "paper"
    s = dload("pairs_d9_study.json")
    pb, tot = s["per_basis"], s["totals"]

    def in_text(where, text):
        # a check named "record: ..." looks in the record of the audit (paper/supplement_record.tex), the others in
        # the paper and its figure and table files
        found = squeeze(text) in (RECORD[0] if where.startswith("record:") else tex)
        rep.add(g, where, found, "" if found else "expected in the %s: " % ("record" if where.startswith("record:") else "text") + text)

    ok = all(pb[b]["pairs"] == pb[b]["mechanisms"] * (pb[b]["mechanisms"] - 1) // 2 == pb[b]["pairs_evaluated"]
             and pb[b]["blocks_done"] == pb[b]["blocks_in_all"] for b in "XZ")
    rep.add("data consistency", "pairs_d9_study.json: every pair of each basis evaluated, every block done", ok and s["complete"])
    rep.add("data consistency", "pairs_d9_study.json: no failing pair in any run (hits empty, 0 at both p in both bases)",
            s["hits"] == [] and tot["failing_in_double_precision"] == 0
            and all(pb[b]["failing_at"][p] == 0 for b in "XZ" for p in PS), "hits %r" % (s["hits"][:3],))
    full = [r for r in s["runs"] if r["mode"] == "full"]
    rep.add("data consistency", "pairs_d9_study.json: the full runs screened every pair once and re-evaluated the counted pairs",
            tot["screen_pairs_of_the_full_runs"] == tot["pairs"] == pb["X"]["pairs"] + pb["Z"]["pairs"]
            and tot["f64_pairs_of_the_full_runs"] == tot["reevaluated_in_double_precision"]
            == pb["X"]["reevaluated_in_double_precision"] + pb["Z"]["reevaluated_in_double_precision"])
    in_text("sec:pairs: pairs per basis and in all", "the $%s$ pairs of the $X$ basis and the $%s$ of the $Z$ basis, $%s$ in all"
            % (ti(pb["X"]["pairs"]), ti(pb["Z"]["pairs"]), ti(tot["pairs"])))
    in_text("sec:certified: all pairs of mechanisms", "an enumeration of all $%s$ pairs of mechanisms found no failing set" % ti(tot["pairs"]))
    m = re.search(r"re-evaluated in double precision(?:,|\. These were) \$([0-9\\,]+)\$ pairs in all", tex)
    printed = int(m.group(1).replace("\\,", "")) if m else None
    enum, ledger = tot["reevaluated_in_double_precision"], s["ledger_of_the_study"]["f64:pairs"]
    if printed == enum:
        rep.add(g, "sec:pairs: pairs re-evaluated in double precision", True, "%d" % enum)
    elif printed is not None and printed == ledger:
        # the study's ledger counts also the timing run, whose blocks are not part of the enumeration
        rep.add(g, "sec:pairs: pairs re-evaluated in double precision -- MISMATCH, reported to the author", "INFO",
                "printed %d = the study's ledger (f64:pairs), which includes the %d of the timing run, whose blocks are "
                "not part of the enumeration; the enumeration re-evaluated %d pairs (X %d, Z %d)"
                % (printed, s["timing_run"]["uses"]["f64:pairs"], enum, pb["X"]["reevaluated_in_double_precision"],
                   pb["Z"]["reevaluated_in_double_precision"]))
    else:
        rep.add(g, "sec:pairs: pairs re-evaluated in double precision", False, "printed %r; data %d (ledger %d)" % (printed, enum, ledger))
    in_text("sec:pairs: single mechanisms", "No single mechanism produces a failure: on each of the $%s$ mechanisms, at both "
            "values of $p$" % ti(v["f9_singles"]))
    f9 = cert["certified_fast_d9.json"]["sets"]
    small = dict((p, min(x["n_faults"] for x in f9 if p in x["certified_at"])) for p in PS)
    words = {3: "three", 4: "four"}
    rep.add(g, "sec:pairs: no single mechanism and no pair fails at d = 9, and the smallest certified set has three faults at both p",
            v["f9_singles_abnormal"] == 0 and s["hits"] == [] and small == {"0.003": 3, "0.006": 3}, str(small))
    in_text("sec:pairs: the smallest failing weight at d = 9", "%s is therefore the smallest failing weight of the Fast pipeline at "
            "$d=9$, at both values of $p$" % str(words.get(small["0.006"], small["0.006"])).capitalize())
    in_text("introduction: every pair of mechanisms at d = 9", "At $d=9$ every pair of mechanisms, $%s$ in all, was also evaluated, "
            "in a separate enumeration, and none fails (Sec.~\\ref{sec:pairsres})" % ti(tot["pairs"]))
    in_text("introduction: every single mechanism at d = 9", "Every single mechanism was evaluated as well, and none fails.")
    ratio = tot["pairs"] / 500000.0
    m = re.search(r"at \$d=9\$, about (\d+) times the cap", tex)
    rep.add(g, "sec:protocol: the pairs are about 280 times the cap of rule 3", bool(m) and number_agrees(m.group(1), ratio, loose_int=True),
            "printed %s; data %.1f" % (m.group(1) if m else "(not found)", ratio))
    runs2 = sorted(set(r["notebook"] for r in full))
    rep.add(g, "sec:pairs: from its second run on, two cards at once", all(sum(1 for r in full if r["notebook"] == nb) == 2
                                                                           for nb in runs2) and len(runs2) == 3, ", ".join(runs2))
    # the record prints the digest on two lines of 32 characters under "Plan of the study of all pairs, SHA-256:"
    m = re.search(r"Plan of the study of all pairs, SHA-256:\}\\\\ \\quad ([0-9a-f]{32})\\\\ \\quad ([0-9a-f]{32})", RECORD[0])
    rep.add(g, "record: the SHA-256 of the plan of the study of pairs", bool(m) and m.group(1) + m.group(2) == s["plan_sha256"],
            s["plan_sha256"][:16])


def key_of_set(s):
    return "%s:%s" % (s["basis"], " ".join(str(m) for m in s["members"]))


MECHANISM_RUN = "results/resultados/2026-11-25_195109_analisis_c_v2/mechanism_c"


def check_paper_mechanism(rep, raw, tex, v, cert):
    """Sec. sec:mechanism with Table tab:mechanism and Fig. fig:mechanism, the paragraph of Appendix app:repro on the
    three models, and the bars of Fig. fig:pathfrac.  The first three are recomputed from the stored summary of the
    analysis that read the outputs kept by the searches (it evaluated no network) and from its list of the candidates
    of the path search at d = 17; the example of the figure, from its certified set in data/."""
    g = "paper"

    def in_text(where, text):
        found = squeeze(text) in tex
        rep.add(g, where, found, "" if found else "expected in the text: " + text)

    DS = jload(MECHANISM_RUN + "/mechanism_c_summary.json")["datasets"]
    blocks = [(n, b, DS[n]["bases"][b]) for n in sorted(DS) for b in "XZ"]
    both = lambda n, key, sub: sum(DS[n]["bases"][b][key].get(sub, 0) for b in "XZ")
    k_only = "consistent (only corrections of path edges; residual = ends of F xor C)"
    k_other = "with an accepted proposal that is not the correction of a path edge"
    n_all = sum(both(n, "counts", "candidates") for n in DS)
    only = sum(both(n, "counts", k_only) for n in DS)
    other = sum(both(n, "counts", k_other) for n in DS)
    small = sorted(n for n in DS if n != "s6_d17")             # the subsets of two to four edges
    rep.add(g, "sec:mechanism: the candidates read are those of d = 13, 17 and 21, each with its stored outputs",
            "s6_d17" in DS and DS["s6_d17"]["d"] == 17 and sorted(DS[n]["d"] for n in small) == [13, 17, 21]
            and only + other == n_all and all(DS[n]["table_rows"] == both(n, "counts", "candidates") for n in DS)
            and all(blk["with_stored_decisions"] == blk["subsets_of_path_1"] == blk["counts"]["candidates"]
                    for _n, _b, blk in blocks), "%d + %d = %d" % (only, other, n_all))
    in_text("sec:mechanism: candidates read", "They cover the $%s$ candidates of the searches at $d=13$, 17 and 21" % ti(n_all))
    in_text("sec:mechanism: only corrections of path edges", "On $%s$ of them every accepted proposal corrects an edge of the "
            "path" % ti(only))
    crit = {}
    for _n, _b, blk in blocks:
        for k, c in blk["criterion"].items():
            crit[k] = crit.get(k, 0) + c
    wrong = [crit.get("p=%s; R heavier than half; pipeline wrong" % p, 0) for p in ("0.003", "0.006")]
    right = [crit.get("p=%s; R lighter than half; pipeline right" % p, 0) for p in ("0.003", "0.006")]
    rep.add(g, "sec:mechanism: the criterion has no exception, at either p",
            len(crit) == 4 and wrong[0] == wrong[1] and right[0] == right[1] and wrong[1] + right[1] == only,
            "; ".join("%s: %d" % kv for kv in sorted(crit.items())))
    in_text("sec:mechanism: the criterion on the stored candidates", "the pipeline is wrong on all %d whose string is heavier than "
            "half the path and right on all $%s$ whose string is lighter" % (wrong[1], ti(right[1])))
    in_text("sec:mechanism: a correction off the path", "On the other $%s$ the pre-decoder also accepts a data correction off the "
            "path" % ti(other))
    off = [(k, blk["rounds_of_its_detectors"]) for _n, _b, blk in blocks for k in blk["other_proposals"]]
    rep.add(g, "sec:mechanism: every accepted proposal off the path is a data correction in the round of the path's detectors",
            bool(off) and all(re.fullmatch(r"[XZ] data correction @round \d+", k) and [int(k.rsplit(" ", 1)[1])] == rounds
                              for k, rounds in off), ", ".join(sorted(set(k for k, _r in off))))

    # ---- Table tab:mechanism: the runs and the gaps of the path search at d = 17 ----------------------------
    def pieces(n, key):
        out = {}
        for b in "XZ":
            for k, c in DS[n]["bases"][b][key].items():
                parts = k.split()
                kk = (int(parts[0]),) + tuple(parts[1:])
                out[kk] = out.get(kk, 0) + c
        return out

    def outcome(n, key, length, at_least=False):
        # (cases, {what the pre-decoder did: cases}) for the gaps of this length, or for the runs of this length that
        # do not touch a boundary (with at_least: every run or gap of at least this length)
        d = {}
        for k, c in pieces(n, key).items():
            if (k[0] >= length if at_least else k[0] == length) and (key == "gaps" or at_least or k[1] == "interior"):
                d[k[-1]] = d.get(k[-1], 0) + c
        return sum(d.values()), d

    pct = lambda c, t: "$%.0f\\%%$" % (100.0 * c / t)

    def did(d, t, whole, never):
        # the cell of the table: the share removed whole and, in brackets, the share removed in part
        if not d.get(whole, 0) and not d.get("partly", 0):
            return "never touched"
        return ("%s: %s" % (whole, pct(d[whole], t)) if d.get(whole, 0) else never) + (
            " (partly: %s)" % pct(d["partly"], t) if d.get("partly", 0) else "")

    rows = table_rows(raw, "tab:mechanism")
    want = [("Run of 1 edge", "runs", 1, False), ("Run of 2", "runs", 2, False), ("Run of 3", "runs", 3, False),
            ("Run of 4 or more", "runs", 4, True), ("Gap of 1 edge", "gaps", 1, False), ("Gap of 2", "gaps", 2, False),
            ("Gap of 3", "gaps", 3, False), ("Gap of 4 or more", "gaps", 4, True)]
    for (name, key, length, at_least), cells in zip(want, rows):
        t, d = outcome("s6_d17", key, length, at_least)
        compare_cells(rep, "tab:mechanism, %s" % name.lower(), cells,
                      [("piece", name, "text"), ("cases", mth(t), "text"),
                       ("what the pre-decoder did", did(d, t, "corrected" if key == "runs" else "filled",
                                                        "never whole" if key == "runs" else "never filled"), "text")])
    rep.add(g, "tab:mechanism: its eight rows", len(rows) == len(want), "%d rows" % len(rows))
    share = lambda n, key, length, what: (lambda t, d: 100.0 * d.get(what, 0) / t)(*outcome(n, key, length))
    r1, r2 = [share(n, "runs", 1, "corrected") for n in small], [share(n, "runs", 2, "corrected") for n in small]
    g1, g2 = [share(n, "gaps", 1, "filled") for n in small], [share(n, "gaps", 2, "filled") for n in small]
    in_text("tab:mechanism (caption): the subsets of two to four edges", "isolated faults and pairs are corrected more often "
            "($%.1f$ to $%.1f\\%%$ and $%.1f$ to $%.1f\\%%$, respectively, at $d=13$, 17 and 21), and gaps of one and of two "
            "edges are filled less often (at most $%.1f\\%%$ and $%.1f\\%%$, respectively)"
            % (min(r1), max(r1), min(r2), max(r2), max(g1), max(g2)))
    rep.add(g, "tab:mechanism (caption): more often, and less often, than in the rows of the table",
            min(r1) > share("s6_d17", "runs", 1, "corrected") and min(r2) > share("s6_d17", "runs", 2, "corrected")
            and max(g1) < share("s6_d17", "gaps", 1, "filled") and max(g2) < share("s6_d17", "gaps", 2, "filled"))
    long_pieces = [(key, k) for n in DS for key in ("runs", "gaps") for k in pieces(n, key) if k[0] >= 4]
    rep.add(g, "sec:mechanism: no run and no gap of four edges or more was touched, in any of the four sets of candidates",
            bool(long_pieces) and all(k[-1] == ("kept" if key == "runs" else "untouched") for key, k in long_pieces))
    in_text("sec:mechanism: where that holds", "on any of the $%s$ candidates on which it corrects path edges only" % ti(only))

    # ---- the strings left on the failing candidates ----------------------------------------------------------
    left = {}
    for _n, _b, blk in blocks:
        for k, c in blk["string_left_where_wrong"].items():
            kind, length = k.rsplit(" ", 1)
            left[(kind, int(length))] = left.get((kind, int(length)), 0) + c
    one = dict((ln, c) for (kind, ln), c in left.items() if kind == "one run from a boundary")
    several = sum(c for (kind, _ln), c in left.items() if kind == "other")
    rep.add(g, "sec:mechanism: the strings left on the failing candidates are all counted, none shorter than nine edges",
            sum(one.values()) + several == sum(left.values()) == wrong[1] and min(ln for _kind, ln in left) >= 9,
            "; ".join("%s %d: %d" % (kind, ln, c) for (kind, ln), c in sorted(left.items())))
    in_text("sec:mechanism: the string left on the failing candidates", "Among the %d failing candidates above, the string left is "
            "a single run from a boundary in %d. The run has nine edges in %d of them, ten in %d and eleven or more in %d. In "
            "the other %d it consists of several runs" % (wrong[1], sum(one.values()), one.get(9, 0), one.get(10, 0),
                                                           sum(c for ln, c in one.items() if ln >= 11), several))

    # ---- the path search at d = 17: what the account covers; the set of Fig. fig:mechanism ---------------------
    s6 = [blk for n, _b, blk in blocks if n == "s6_d17"]
    cand17 = sum(blk["counts"]["candidates"] for blk in s6)
    fail17 = sum(blk["counts"]["pipeline wrong at p=0.006"] for blk in s6)
    with open(P(MECHANISM_RUN + "/mechanism_c_s6_d17_candidates.csv"), encoding="utf-8", newline="") as f:
        cand = list(csv.DictReader(f))
    failing = [r for r in cand if r["wrong_p0.006"] == "1"]
    six = [r for r in failing if r["size"] == "6"]
    f17 = csv_rows("failing_fast_d17.csv")              # the uniform samples and the subsets taken from sets of eight
    rep.add(g, "sec:mechanism: the list of the candidates of the path search agrees with its summary and with data/",
            len(cand) == cand17 and len(failing) == fail17 == len(f17)
            and all(r["wrong_p0.003"] == r["wrong_p0.006"] for r in cand)
            and sum(1 for r in failing if r["consistent"] == "1") == wrong[1]
            and len(six) == sum(1 for r in f17 if r["family"] == "A6")
            and set((r["basis"], r["record"]) for r in failing) == set((r["basis"], r["record"]) for r in f17),
            "%d candidates, %d failing, %d of them in data/failing_fast_d17.csv" % (len(cand), len(failing), len(f17)))
    in_text("sec:mechanism: what the account covers", "The account covers %d of the %d failing sets of the path search. The other "
            "%d, among them %d of the %d six-fault sets, have a correction off the path"
            % (wrong[1], fail17, fail17 - wrong[1], sum(1 for r in six if r["consistent"] == "0"), len(six)))
    ex = [s for s in cert[STAGE_FILES[1]]["sets"] if s["label"] == "d17:X:7848"]
    row = [r for r in cand if r["basis"] == "X" and r["record"] == "7848"]
    if len(ex) != 1 or len(row) != 1:
        rep.add(g, "fig:mechanism: the set of the figure is in the data and in the list of candidates", False,
                "%d and %d records" % (len(ex), len(row)))
    else:
        s, r = ex[0], row[0]
        at6 = s["per_p"]["0.006"]
        raw6, res6 = at6["exact_weights"]["raw"], at6["exact_weights"]["residual"]
        F, C, R = r["F_edges"].split(), r["C_path_edges"].split(), r["R_edges"].split()
        edges = len(DS["s6_d17"]["bases"]["X"]["path"])
        rep.add(g, "fig:mechanism: the set of the figure (17 edges; 6 faults, 5 events; 3 corrections; a string of 9, 1 event)",
                edges == 17 and s["origin"]["positions_on_path_1"] == [int(x) for x in F] and len(F) == s["n_faults"] == 6
                and len(s["syndrome"]) == raw6["n_events"] == 5 and len(C) == 3 and r["n_other_proposals"] == "0"
                and sorted(R, key=int) == [str(i) for i in range(9)] and len(s["residual"]) == res6["n_events"] == 1
                and at6["pymatching_alone_correct"] and not at6["pipeline_correct"] and res6["W_wrong"] < res6["W_right"]
                and raw6["W_right"] < raw6["W_wrong"],
                "faults %s; corrections %s; string %s" % (" ".join(F), " ".join(C), " ".join(R)))
        in_text("fig:mechanism: the weights of the matcher alone", "six edges, weight %.1f; the other class needs eleven, %.1f"
                % (raw6["W_right"], raw6["W_wrong"]))
        in_text("fig:mechanism: the corrected edges", "corrects edges %d, %d and %d" % tuple(int(x) + 1 for x in C))
        in_text("fig:mechanism: the string left", "string left: nine edges, weight %.1f" % res6["W_right"])
        in_text("fig:mechanism: the matcher's completion", "eight edges, weight %.1f, against %.1f back along the string"
                % (res6["W_wrong"], res6["W_right"]))
        in_text("sec:mechanism: the example, the matcher alone", "by weight: $%.1f$ for the right class against $%.1f$ for the "
                "other" % (raw6["W_right"], raw6["W_wrong"]))

    # ---- Appendix app:repro: the three models, scored on the candidates of the path search (both bases) -------
    def scores(model):
        x, z = DS["s6_d17"]["bases"]["X"][model], DS["s6_d17"]["bases"]["Z"][model]
        out = []
        for name in sorted(set(x) | set(z)):
            fn, fp, tp, n = (x.get(name, {}).get(k, 0) + z.get(name, {}).get(k, 0) for k in ("FN", "FP", "TP", "n"))
            out.append((fn + fp, name, fn, fp, tp, n))
        return sorted(out)

    ma, mb, mc = scores("model_a"), scores("model_b"), scores("model_c")
    rep.add(g, "app:repro: every variant of the three models is scored on all candidates and all failing sets of the path search",
            all(n == cand17 and fn + tp == fail17 for m in (ma, mb, mc) for _w, _name, fn, _fp, tp, n in m),
            "%d, %d and %d variants" % (len(ma), len(mb), len(mc)))
    rep.add(g, "app:repro: one variant of the cost has the fewest wrong outcomes", ma[0][0] < ma[1][0],
            "%s: %d wrong outcomes; next %d" % (ma[0][1], ma[0][0], ma[1][0]))
    in_text("app:repro: the cost with the fewest wrong outcomes", "is wrong on %d of the $%s$ candidates of the path search and "
            "misses %d of its %d failing sets" % (ma[0][0], ti(cand17), ma[0][2], fail17))
    best_b = [x for x in mb if x[0] == mb[0][0]]
    rep.add(g, "app:repro: the local rules with the fewest wrong outcomes predict no failure",
            all(fp == 0 and tp == 0 for _w, _name, _fn, fp, tp, _n in best_b) and mb[0][0] == fail17,
            "%d variants with %d wrong outcomes" % (len(best_b), mb[0][0]))
    in_text("app:repro: the local rules", "predict no failure at all, which is %d wrong outcomes" % mb[0][0])
    best_c = [x for x in mc if x[0] == mc[0][0]]
    rep.add(g, "app:repro: the greedy pairings with the fewest wrong outcomes have the same counts",
            len(set(x[2:5] for x in best_c)) == 1, "%d variants with %d wrong outcomes" % (len(best_c), mc[0][0]))
    in_text("app:repro: the best greedy pairing", "The best greedy pairing finds %d of the %d while wrongly predicting %d other "
            "failures" % (mc[0][4], fail17, mc[0][3]))

    # ---- Fig. fig:pathfrac: the bars and their labels ---------------------------------------------------------
    with open(P("paper/figs/fig_pathfrac.tex"), encoding="utf-8") as f:
        bars = dict(re.findall(r"\\def\\(Pf[A-Za-z]+)\{([0-9.]+)\}", f.read()))
    paths, s2 = v["a_paths"], v["ses"][2]
    fast_c = dict((k, sum(b["candidates_by_family_and_weight"]["A"][k] for b in s2["per_basis"].values())) for k in "234")
    fast_f = dict((k, sum(1 for s in cert["certified_fast_d9.json"]["sets"] if s["family"] == "A" and s["n_faults"] == int(k)))
                  for k in "234")
    acc_a = [s for s in cert["certified_accurate_d13.json"]["sets"] if s["family"] == "A"]
    heights = {"PfFastFour": 100.0 * fast_f["4"] / fast_c["4"],
               "PfAccFive": 100.0 * paths["5"]["failing_sets"] / paths["5"]["candidates"],
               "PfAccFiveCert": 100.0 * len(acc_a) / paths["5"]["candidates"],
               "PfAccSix": 100.0 * paths["6"]["failing_sets"] / paths["6"]["candidates"]}
    rep.add(g, "fig:pathfrac: the heights of the bars (per cent of the path subsets that fail; certified ones in the dark bar)",
            set(bars) == set(heights) and all(abs(float(bars[k]) - heights[k]) <= 5.5e-6 * heights[k] for k in heights)
            and all(s["n_faults"] == 5 for s in acc_a) and fast_f["4"] == v["f9_path_hits"] and fast_c["4"] == v["f9_path_four"],
            "; ".join("%s printed %s, data %.6g" % (k, bars.get(k, "(absent)"), heights[k]) for k in sorted(heights)))
    labels = [("Fast", k, fast_f[k], fast_c[k], "\\PfFastFour") for k in "234"]
    labels += [("Accurate", k, paths[k]["failing_sets"], paths[k]["candidates"], "\\PfAcc" + {"5": "Five", "6": "Six"}.get(k, ""))
               for k in "3456"]
    for model, k, fail, total, macro in labels:
        in_text("fig:pathfrac: the label of the bar, %s, %s faults" % (model, k), "(axis cs:%s,%s) {%s\\\\of %s}"
                % (k, macro if fail else "0", ti(fail), ti(total)))


PLAN_OF_THE_CONFIRMATION = "rules/PLAN_MEDIDA_G.md"
EXTERNAL_VALUES = "paper/data/external_reference_values.csv"


def sign_test_power(e_m, ratio, share, more, alpha):
    """The probability that the exact two-sided sign test at the level alpha rejects in the stated direction, as the
    plan of the confirmatory measurement defines it (its section 7, entry 18): e_m errors of the matcher are
    expected, the pipeline is wrong too on a share of them, and ratio is the true ratio of the two error rates.
    Exact fractions throughout."""
    x10, x01 = (ratio - share) * e_m, (1 - share) * e_m
    total = x10 + x01
    m = int((2 * total.numerator + total.denominator) // (2 * total.denominator))    # the nearest integer
    q = x10 / total                                      # a discordant shot is "pipeline wrong only"
    low, tail = -1, 0                                    # the largest l with 2 P(Bin(m, 1/2) <= l) < alpha
    for i in range(m // 2 + 1):
        tail += math.comb(m, i)
        if fractions.Fraction(2 * tail, 2 ** m) >= alpha:
            break
        if 2 * i < m:
            low = i
    if low < 0:
        return 0.0
    a, b = q.numerator, q.denominator
    ks = range(m - low, m + 1) if more else range(0, low + 1)
    return float(fractions.Fraction(sum(math.comb(m, k) * a ** k * (b - a) ** (m - k) for k in ks), b ** m))


def check_paper_traced(rep, raw, tex, v, cert):
    """Numbers of the text that the numbers files of paper/data do not hold.  Each is recomputed here from data/, from
    the stored results of the searches and of the measurements, from the plan of the confirmatory measurement, from
    the programs in src/ or from paper/refs.bib; the sentence that prints it is then looked for in the paper."""
    g = "paper"

    def in_text(where, text):
        found = squeeze(text) in tex
        rep.add(g, where, found, "" if found else "expected in the text: " + text)

    close = lambda a, b: abs(a - b) <= 1e-9 * max(abs(a), abs(b))

    # ---- the floor (data/floor_fast_d9.csv) ---------------------------------------------------------------------
    fl = floor_rows()
    cube = [fl[k]["F"] / fl[k]["p"] ** 3 for k in range(21)]
    growth = fl[20]["F"] / fl[0]["F"]
    about = int(round(growth, -1))
    rep.add(g, "floor: between p = 1e-5 (k = 0) and 1e-4 (k = 20) the bound divided by p^3 falls at every grid value",
            close(fl[0]["p"], 1e-5) and close(fl[20]["p"], 1e-4) and all(x > y for x, y in zip(cube, cube[1:])),
            "the bound grows by a factor of %.2f; divided by p^3, from %.4f to %.4f" % (growth, cube[0], cube[-1]))
    in_text("sec:floor: the growth of the bound", "this bound grows by a factor of about $%d$" % about)
    in_text("app:floor: the growth of the bound", "by a factor of about $%d$ where a term of order $p^3$ alone would give "
            "$10^{3}$" % about)
    in_text("app:floor: the bound divided by p^3", "$\\Fpipe(p)/p^3$ falls from $%.2f$ to $%.2f$ over that range."
            % (cube[0], cube[-1]))
    in_text("fig:floor (caption): the growth of the bound", "(by a factor of about $%d$ between $p=10^{-5}$ and $10^{-4}$)"
            % about)
    k3 = min(fl, key=lambda k: abs(math.log(fl[k]["p"] / 0.003)))             # the grid value next to p = 0.003
    in_text("fig:floor (caption): the grid value at which the line ends", "the line is drawn up to the grid value $p=%s$"
            % sci(fl[k3]["p"], 2))
    in_text("app:floor: the floor at the grid value next to p = 0.003", "The floor at the grid value $p=%s$ is $%s$."
            % (sci(fl[k3]["p"], 2), sci(fl[k3]["F"], 1)))
    mf = dict((r["basis"], r) for r in csv_rows("rates_measure_f.csv") if r["p"] == "0.003")
    rate = lambda b: int(mf[b]["err_matcher"]) / float(mf[b]["shots"])
    added = rate("X") + rate("Z")
    orders = int(math.log10(added / fl[k3]["F"]))
    rep.add(g, "app:floor: whole orders of magnitude between that floor and the sampled rate of PyMatching alone",
            orders in WORDS, "%.2f" % math.log10(added / fl[k3]["F"]))
    in_text("app:floor: the sampled rate of PyMatching alone at p = 0.003",
            "That is %s orders of magnitude below the probability $%s$ with which PyMatching alone fails at $p=0.003$ (the "
            "two bases added, as for the floor; $%s$ per shot of one basis"
            % (WORDS.get(orders, "?"), sci(added, 2), sci(rate("both"), 3)))
    c9 = cert["certified_fast_d9.json"]["sets"]

    def leading(n, p):
        # the sum, over the certified sets of n faults whose members carry their probabilities, of the product of q_i / p
        total = 0.0
        for s in c9:
            members = s.get("member_faults") or []
            if s["n_faults"] == n and p in s["certified_at"] and members and all(m and m.get("probability") for m in members):
                product = 1.0
                for m in members:
                    product *= m["probability"][p] / float(p)
                total += product
        return total

    a4 = min(leading(4, p) for p in PS)                  # a lower bound: printed rounded down
    mant, exp = ("%.6e" % a4).split("e")
    in_text("app:floor: the leading terms of the three- and four-fault sets",
            "is $A_3p^3$ with $A_3=%.2f$. The four-fault sets add a term $A_4p^4$ with $A_4\\ge%.1f\\times10^{%d}$."
            % (leading(3, "0.003"), math.floor(float(mant) * 10) / 10.0, int(exp)))

    # ---- the eight three-fault sets -----------------------------------------------------------------------------
    three = [s for s in c9 if s["n_faults"] == 3]
    q3 = lambda m: m["probability"]["0.003"]
    members = [m for s in three for m in s["member_faults"]]
    rare = [q3(m) for m in members if q3(m) < 0.003]
    common = [q3(m) for m in members if q3(m) >= 0.003]
    with_common = [s for s in three if any(q3(m) >= 0.003 for m in s["member_faults"])]
    two_qubit = lambda m: len(m["representative_circuit_fault"].split(" at ")[0].split()) == 2
    rep.add(g, "three-fault sets: all but one hold a mechanism likelier than p; the rarest mechanisms are the two-qubit Pauli terms",
            len(three) == 8 and len(with_common) == 7 and all(two_qubit(m) == close(q3(m), min(rare)) for m in members),
            "%d of %d sets; probabilities at p = 0.003: %s"
            % (len(with_common), len(three), ", ".join(sorted(set("%.3e" % q3(m) for m in members)))))
    in_text("sec: the mechanisms of the three-fault sets",
            "Seven of the %s three-fault sets combine common mechanisms, of probability up to $%s$ at $p=0.003$, with rarer "
            "ones, of probability $%s$ (two-qubit Pauli terms) to $%s$; the eighth contains only rarer ones."
            % (WORDS[8], sci(max(common), 2), sci(min(rare), 1), sci(max(rare), 2)))
    with open(P("paper/data/tab_three.csv"), encoding="utf-8", newline="") as f:
        ex3 = sorted((r for r in csv.DictReader(f) if r["set"] == "Z:11602"), key=lambda r: int(r["k"]))
    stored = dict((m["index"], q3(m)) for s in three if s["label"] == "Z:11602" for m in s["member_faults"])
    rep.add(g, "app: the example Z:11602: its three probabilities in paper/data/tab_three.csv are those of data/",
            len(ex3) == 3 and all(close(float(r["q_0.003"]), stored.get(int(r["mechanism"]), 0.0)) for r in ex3))
    if len(ex3) == 3:
        q = [sci(float(r["q_0.003"]), 2) for r in ex3]
        in_text("app: the example Z:11602, the first fault", "after a controlled-NOT of round~%s (probability $%s$ at $p=0.003$)"
                % (ex3[0]["round"], q[0]))
        in_text("app: the example Z:11602, the second fault", "along the diagonal in round~%s ($%s$)" % (ex3[1]["round"], q[1]))
        in_text("app: the example Z:11602, the third fault", "The third is a two-qubit error in round~%s, $Y$ on the next data "
                "qubit and $Z$ on the ancilla of the adjacent $Z$ check ($%s$)." % (ex3[2]["round"], q[2]))

    # ---- the matcher's guarantee --------------------------------------------------------------------------------
    a2 = jload(RUNS["S5A"] + "/work/session5a/a23/a2_results.json")
    certified = [r for r in a2["rows"] if r["class"] == "certified"]
    t9 = [r for r in certified if r["model"] == "fast" and r["d"] == 9 and r["n_faults"] == 3]
    rr = [r["ratio_right"] for r in t9]
    rep.add(g, "guarantee: the eight three-fault sets, at both p, in the part of the graph that carries the observable",
            len(t9) == 2 * len(three) and len(set(r["id"] for r in t9)) == len(three)
            and all(r["scope"] == "carrier" and r["verdict"] == "below" for r in t9), "%.5f to %.5f" % (min(rr), max(rr)))
    in_text("sec:guarantee: the three-fault sets", "weighs, in that part of the graph, $%.3f$ to $%.3f$ of $\\Wmin$"
            % (min(rr), max(rr)))
    ex = dict((r["p"], r) for r in t9 if r["id"].endswith(":Z:11602"))
    whole = dict((p, s["per_p"][p]["exact_weights"]["raw"]["W_right"]) for s in three if s["label"] == "Z:11602" for p in PS)
    half = dict((p, a2["graphs"]["d9_Z"]["per_p"][p]["half_w_min"]) for p in PS)
    ok = sorted(ex) == sorted(PS) and sorted(whole) == sorted(PS)
    rep.add(g, "guarantee: the example Z:11602 is below half of W_min in that part of the graph, at both p",
            ok and all(ex[p]["W_right"] < half[p] and close(ex[p]["W_right"] / ex[p]["ratio_right"], 2 * half[p])
                       and close(ex[p]["whole"]["W_right"], whole[p]) for p in PS))
    if ok:
        in_text("sec:guarantee: the example Z:11602", "of the $%.2f$, that part contributes $%.2f$, which is below "
                "$\\Wmin/2=%.2f$" % (whole["0.006"], ex["0.006"]["W_right"], half["0.006"]))
        in_text("app: the example Z:11602, its weights at both p", "Of the $%.2f$, $%.2f$ belongs to the part of the graph "
                "that carries the observable, below $\\Wmin/2=%.2f$ ($%.2f$, below $\\Wmin/2=%.2f$, at $p=0.003$)."
                % (whole["0.006"], ex["0.006"]["W_right"], half["0.006"], ex["0.003"]["W_right"], half["0.003"]))
    acc = [r for r in certified if r["model"] == "accurate"]
    acc_sets = cert["certified_accurate_d13.json"]["sets"]
    fam = lambda f: [r["ratio_right"] for r in acc if r["family"] == f]
    rep.add(g, "guarantee: every certified set of the Accurate model, at both p",
            len(acc) == 2 * len(acc_sets) and len(set(r["id"] for r in acc)) == len(acc_sets)
            and all(r["verdict"] == "below" for r in acc) and sorted(set(r["family"] for r in acc)) == ["A", "D"])
    in_text("app: guarantee, the sets of the Accurate model", "It also holds for all %d sets of the Accurate model at both "
            "values ($%.3f$ to $%.3f$ for the placements, $%.3f$ to $%.3f$ for the path subsets)."
            % (len(acc_sets), min(fam("D")), max(fam("D")), min(fam("A")), max(fam("A"))))
    M17 = jload(MECHANISM_RUN + "/mechanism_c_summary.json")["datasets"]["s6_d17"]["bases"]
    c17 = cert["certified_fast_d17.json"]
    heavy = lambda p: max(sum(sorted(M17[b]["edge_weights"][p])[-8:]) / M17[b]["path_weight"][p] for b in "XZ")
    rep.add(g, "guarantee: at d = 17 the eight heaviest edges of a path weigh less than half of it, and no certified set weighs more",
            all(len(M17[b]["edge_weights"][p]) == 17 and close(sum(M17[b]["edge_weights"][p]), M17[b]["path_weight"][p])
                for b in "XZ" for p in PS) and all(heavy(p) < 0.5 for p in PS)
            and all(close(s["per_p"][p]["matcher_guarantee"]["w_min"], M17[s["basis"]]["path_weight"][p])
                    and s["per_p"][p]["matcher_guarantee"]["ratio_right"] <= heavy(p) * (1 + 1e-9)
                    for s in c17["sets"] for p in PS), "; ".join("p = %s: %.5f" % (p, heavy(p)) for p in PS))
    in_text("app: guarantee, the path subsets at d = 17", "(at $d=17$, at most $%.3f\\,\\Wmin$ at $p=0.006$ and "
            "$%.3f\\,\\Wmin$ at $p=0.003$)" % (heavy("0.006"), heavy("0.003")))
    six = [s["per_p"][p]["matcher_guarantee"]["ratio_right"] for s in c17["sets"] if s["n_faults"] == 6 for p in PS]
    w21 = jload(RUNS["S7A"] + "/work/session7a/rule4/r44_results.json")["a2"]["per_graph"]
    c21 = cert["certified_fast_d21.json"]
    r21 = [s["per_p"][p]["exact_weights"]["raw"]["W_right"] / w21["d21_%s_p%s" % (s["basis"], p)]["w_min"]
           for s in c21["sets"] for p in PS]
    rep.add(g, "guarantee: the certified sets at d = 21 are all the failing sets found there",
            len(c21["sets"]) == c21["counts"]["failing_sets_in_double_precision"], "%d sets" % len(c21["sets"]))
    in_text("app: guarantee, the ratios at d = 17 and 21", "The ratio of the weight of the right class to $\\Wmin$ is $%.3f$ to "
            "$%.3f$ for the six-fault sets at $d=17$ and $%.2f$ to $%.2f$ for the failing sets at $d=21$."
            % (min(six), max(six), min(r21), max(r21)))
    gap = lambda n: [s["per_p"]["0.006"]["exact_weights"]["raw"]["gap"] for s in c17["sets"] if s["n_faults"] == n]
    in_text("app: the eight-fault sets at d = 17, the difference between the two classes", "differ in weight by $%.2f$ to $%.2f$ "
            "at $p=0.006$, against differences of $%.1f$ to $%.1f$ for the sets of six"
            % (min(gap(8)), max(gap(8)), min(gap(6)), max(gap(6))))
    in_text("app: the eight-fault sets at d = 17, how much likelier the right class is", "only about %d to %d times likelier"
            % (round(math.exp(min(gap(8)))), round(math.exp(max(gap(8))), -1)))

    # ---- the searches -------------------------------------------------------------------------------------------
    S5 = dict((d, jload(RUNS["S5B"] + "/work/session5b/search_d%d/s5b_fast_d%d_summary.json" % (d, d))) for d in (13, 17, 21))
    pf5 = lambda d, f: [S5[d]["bases"][b]["per_family"][f] for b in "XZ"]
    n3 = lambda f: sum(x["by_weight"]["3"] for d in S5 for x in pf5(d, f))
    hits3 = sum(x["hits_by_weight"]["3"] for d in S5 for b in "XZ" for x in S5[d]["bases"][b]["per_family"].values())
    rep.add(g, "searches at d = 13, 17 and 21: no candidate of three faults fails; the images of the three-fault sets are among them",
            hits3 == 0 and n3("T") == len(S5) * len(three), "%d images, %d other placements" % (n3("T"), n3("D")))
    in_text("sec: the three-fault candidates at d = 13, 17 and 21", "the three-fault candidates include the images of the %s "
            "three-fault sets and $%s$ other placements of their patterns" % (WORDS[8], ti(n3("D"))))
    rep.add(g, "searches at d = 13, 17 and 21: PyMatching alone fails on no candidate, at either p",
            all(sorted(S5[d]["bases"][b]["per_p"]) == sorted(PS) for d in S5 for b in "XZ")
            and sum(x["pymatching_alone_failures"] for d in S5 for b in "XZ" for x in S5[d]["bases"][b]["per_p"].values()) == 0
            and all(S5[d]["evaluated_total"] == sum(x["evaluated"] for b in "XZ" for x in S5[d]["bases"][b]["per_family"].values())
                    for d in S5))
    in_text("app: PyMatching alone on the candidates of two to four faults", "it is right on every one of the $%s$ candidates at "
            "both values of $p$" % ti(sum(S5[d]["evaluated_total"] for d in S5)))
    d13 = pf5(13, "D")
    by = lambda key, test: sum(c for x in d13 for k, c in x["by_distance_from_the_nearest_boundary"][key].items() if test(int(k)))
    reach = max(int(k) for x in d13 for k, c in x["by_distance_from_the_nearest_boundary"]["hits"].items() if c)
    hits13, tried13 = sum(x["hits"] for x in d13), sum(x["evaluated"] for x in d13)
    shifts = sorted(set(int(k) for x in d13 for k, c in x["by_time_shift"]["hits"].items() if c))
    st13 = [S5[13]["families"]["D"][b]["stats"] for b in "XZ"]
    rep.add(g, "placements at d = 13: the failing ones lie within five half-spacings of an edge, and at every shift in time",
            reach == 5 and all("one data-qubit step = 2" in x["by_distance_from_the_nearest_boundary"]["unit"] for x in d13)
            and by("hits", lambda k: True) == hits13 and by("candidates", lambda k: True) == tried13
            and shifts == list(range(12)) and sum(x["placements_given"] for x in st13) == tried13,
            "the farthest failing placement: %d; shifts %s" % (reach, shifts))
    far = by("candidates", lambda k: k > reach)
    in_text("sec: the placements at d = 13, near an edge", "within two and a half data-qubit spacings of an edge of the patch, "
            "and none of the $%s$ placements farther from every edge fails" % ti(far))
    in_text("app: the placements at d = 13, near an edge", "None of the $%s$ placements that stay farther from every edge fails."
            % ti(far))
    in_text("app: the placements at d = 13, the failing share", "The %d failing placements are $%.1f\\%%$ of the $%s$ tried and "
            "occur at every shift in time from zero to eleven rounds." % (hits13, 100.0 * hits13 / tried13, ti(tried13)))
    in_text("app: the placements at d = 13, tried and listed", "This describes the placements that were tried, $%s$ of the $%s$ "
            "listed for the %d patterns." % (ti(tried13), ti(sum(x["placements_in_the_domains"] for x in st13)),
                                           sum(x["patterns"] for x in st13)))
    far_d = [x for d in (17, 21) for x in pf5(d, "D")]
    rep.add(g, "placements at d = 17 and 21: none fails", sum(x["hits"] for x in far_d) == 0)
    in_text("app: the placements at d = 17 and 21", "Among the $%s$ placements of the same patterns tried at $d=17$ and $21$, "
            "none fails." % ti(sum(x["evaluated"] for x in far_d)))
    k17 = c17["counts"]
    rep.add(g, "path subsets at d = 17: no subset of five edges fails",
            k17["failing_by_n_faults"].get("5", 0) == 0
            and sum(k17["failing_by_n_faults"].values()) == k17["failing_sets_in_double_precision"])
    in_text("sec: the path subsets of five and of six edges at d = 17", "None of the $%s$ subsets of five edges of the two "
            "paths fails, and %d of the $%s$ subsets of six edges do ($%.1f\\%%$)."
            % (ti(k17["candidates_by_n_faults"]["5"]), k17["failing_by_n_faults"]["6"], ti(k17["candidates_by_n_faults"]["6"]),
               100.0 * k17["failing_by_n_faults"]["6"] / k17["candidates_by_n_faults"]["6"]))

    def screen(s):
        # the screen against double precision on the re-evaluated candidates of a search.  A decision outside the
        # margin can differ only if the two logits differ by more than the margin.
        sr = s["screen_report"]
        return (sr["delta_all"]["largest"] < s["margin"] and sr["delta_all"]["n"] == sr["total"]["reevaluated"]
                and sr["total"]["screen_hits_not_hits_in_double_precision"] == 0
                and sr["total"]["pipeline_outcome_differs_screen_vs_double (re-evaluated)"] == 0,
                "The logits differed by at most $%s$, no decision outside the calibrated margin differed, and no failing "
                "set of the screen was contradicted." % sci(sr["delta_all"]["largest"], 2))

    s6 = jload(RUNS["S6"] + "/work/session6/search_d17/s6_fast_d17_summary.json")
    p1 = jload(RUNS["S6"] + "/work/session6/search_d17/s6_fast_d17_path1.json")
    where = [w for b in "XZ" for w in p1[b]["where"]]
    rep.add(g, "path search at d = 17: the seventeen mechanisms of each path, at p = 0.006, flip one or two detectors, all of round 1",
            s6["configuration"]["ref_p"] == 0.006
            and all(len(p1[b]["where"]) == 17 and close(p1[b]["weight"], M17[b]["path_weight"]["0.006"]) for b in "XZ")
            and all(len(w["detectors"]) in (1, 2) and all(x["round"] == 1 for x in w["detectors"]) for w in where))
    in_text("app: path search at d = 17, the probabilities of the mechanisms of the paths", "Their probabilities lie between "
            "$%s$ and $%s$ at $p=0.006$." % (sci(min(w["probability"] for w in where), 2),
                                           sci(max(w["probability"] for w in where), 2)))
    agrees, sentence = screen(s6)
    rep.add(g, "path search at d = 17: the screen against double precision on the re-evaluated candidates", agrees)
    in_text("app: path search at d = 17, the screen against double precision", sentence)
    b6 = [s6["bases"][b] for b in "XZ"]
    a5 = [x["per_family"]["A5"] for x in b6]
    alone = lambda xs: sum(x["evaluated"] - x["reevaluated"] for x in xs)
    tried = lambda xs: sum(x["evaluated"] for x in xs)
    rep.add(g, "path search at d = 17: the candidates that the screen alone decided",
            alone(b6) == sum(x["decided_by_the_screen_alone"] for x in b6) and tried(b6) == k17["candidates"]
            and tried(a5) == k17["candidates_by_n_faults"]["5"])
    in_text("app: path search at d = 17, decided by the screen alone", "The screen alone decided $%s$ of the $%s$ candidates, "
            "among them $%s$ of the $%s$ five-edge subsets of the two paths."
            % (ti(alone(b6)), ti(tried(b6)), ti(alone(a5)), ti(tried(a5))))
    s4 = jload(RUNS["S4"] + "/work/session4/search/s4_accurate_d13_summary.json")
    f4 = lambda f, key: sum(s4["bases"][b]["per_family"][f][key] for b in "XZ")
    in_text("sec: Accurate model at d = 13, the single mechanisms that the screen alone decided", "among them $%s$ of the single "
            "mechanisms" % ti(f4("S", "evaluated") - f4("S", "reevaluated")))
    st4 = [s4["families"]["D"][b]["stats"] for b in "XZ"]
    reached = sum(x["cases_reached"] for x in st4)
    in_text("app: Accurate model at d = 13, the placements", "(D)~$%s$ placements in space and time of the same patterns, which "
            "reached %d of the %d patterns;" % (ti(f4("D", "evaluated")), reached, sum(x["cases"] for x in st4)))
    in_text("app: Accurate model at d = 13, the path subsets and the mutation search", "(A)~$%s$ path subsets; and (B)~$%s$ "
            "candidates of the mutation search." % (ti(f4("A", "evaluated")), ti(f4("B", "evaluated"))))
    agrees, sentence = screen(s4)
    rep.add(g, "Accurate model at d = 13: the screen against double precision on the re-evaluated candidates", agrees)
    in_text("app: Accurate model at d = 13, the screen against double precision", sentence)
    placed = [s for s in acc_sets if s["family"] == "D"]
    patterns = len(set(s["origin"]["pattern"] for s in placed))
    rep.add(g, "Accurate model at d = 13: the failing placements are the certified sets of that family",
            f4("D", "hits") == len(placed) and patterns in WORDS, "%d sets of %d patterns" % (len(placed), patterns))
    in_text("app: Accurate model at d = 13, the failing placements", "Of the $%s$ placements tried there, $%.1f\\%%$ fail; they "
            "belong to %s of the %d patterns that the search reached."
            % (ti(f4("D", "evaluated")), 100.0 * f4("D", "hits") / f4("D", "evaluated"), WORDS.get(patterns, "?"), reached))
    unc = unc_rows()
    examined = lambda n: (sum(1 for s in acc_sets if s["n_faults"] == n)
                          + sum(1 for r in unc if int(r["n_faults"]) == n and r["interval_certificate"] == "holds"))
    rep.add(g, "Accurate model at d = 13: the interval certificate examined every failing set of weight four and none of weight six",
            examined(4) == v["a_by_weight"]["4"]["failing_sets"] and examined(6) == 0
            and sum(examined(n) for n in range(1, 7))
            == cert["certified_accurate_d13.json"]["counts"]["examined_by_the_interval_certificate"])
    in_text("sec: Accurate model at d = 13, what the interval certificate examined", "The interval certificate examined all %d "
            "failing sets of weight four, $%s$ of weight five and none of weight six." % (examined(4), ti(examined(5))))
    odd = [r for r in unc if r["status"].startswith("the vendor's code does not return the failure")]
    proved = [r for r in odd if r["interval_certificate"] == r["exact_weights_at_0.003"] == r["exact_weights_at_0.006"] == "holds"]
    rep.add(g, "Accurate model at d = 13: two path subsets that the vendor's code did not confirm; one, of five faults, has both proofs",
            len(odd) == 2 and all(r["family"] == "A" for r in odd) and len(proved) == 1 and proved[0]["n_faults"] == "5",
            ", ".join(r["label"] for r in odd))
    if proved:
        in_text("sec: Accurate model at d = 13, the margin of that set", "fails on it, with a margin $m(F)$ of $%.4f$"
                % float(proved[0]["decision_margin"]))

    # ---- sizes of the detector error models and of the networks -----------------------------------------------
    size = {}
    for d in (9, 11, 13):
        size[d] = dict((b, (a2["graphs"]["d%d_%s" % (d, b)]["detectors"], a2["graphs"]["d%d_%s" % (d, b)]["mechanisms"]))
                       for b in "XZ")
    later = dict((d, dict((b, (S5[d]["bases"][b]["num_detectors"], S5[d]["bases"][b]["num_mechanisms"])) for b in "XZ"))
                 for d in S5)
    same13 = later[13] == size[13]
    size.update(later)
    rep.add(g, "sizes of the detector error models: d (d^2 - 1) detectors per basis; the two sessions agree at d = 13",
            same13 and all(size[d][b][0] == d * (d * d - 1) for d in size for b in "XZ")
            and all(MODEL_SIZES[d] == (size[d]["X"][0], dict((b, size[d][b][1]) for b in "XZ")) for d in MODEL_SIZES))
    mech = lambda d: (ti(size[d]["X"][1]), ti(size[d]["Z"][1]))
    in_text("sec:setting: the mechanisms per basis", "Per basis there are $%s$ or $%s$ mechanisms at $d=9$ and $%s$ or $%s$ at "
            "$d=21$" % (mech(9) + mech(21)))
    in_text("app: sizes at d = 9", "Per basis there are $%s$ detectors and $%s$ ($X$ basis) or $%s$ ($Z$ basis) mechanisms at "
            "$d=9$." % ((ti(size[9]["X"][0]),) + mech(9)))
    for d in (11, 13):
        in_text("app: sizes at d = %d" % d, "At $d=%d$ there are $%s$ detectors and $%s$ or $%s$ mechanisms."
                % ((d, ti(size[d]["X"][0])) + mech(d)))
    in_text("app: sizes at d = 17 and 21", "At $d=17$ there are $%s$ or $%s$ mechanisms, and at $d=21$ there are $%s$ or $%s$."
            % (mech(17) + mech(21)))
    decisions = {}
    for name in cert:
        decisions.setdefault(cert[name]["distance"], set()).update(
            s["interval_certificate"]["n_decisions"] for s in cert[name]["sets"])
    rep.add(g, "decisions of the pre-decoder per shot: one number at each distance",
            sorted(decisions) == [9, 11, 13, 17, 21] and all(len(x) == 1 for x in decisions.values()),
            "; ".join("d = %d: %s" % (d, sorted(decisions[d])) for d in sorted(decisions)))
    one = lambda d: ti(min(decisions.get(d, {0})))
    in_text("app: the decisions per shot", "There are $%s$ per shot at $d=9$, $%s$ at $d=13$, $%s$ at $d=17$ and $%s$ at $d=21$."
            % (one(9), one(13), one(17), one(21)))
    with open(P("src/model.py"), encoding="utf-8") as f:
        expected = dict((k, (int(n_layers), int(n))) for k, n_layers, n in re.findall(r'"(\d+)": \((\d+), (\d+)\),', f.read()))
    count = lambda layers: (4 * 27 + 1) * 128 + (layers - 2) * (128 * 27 + 1) * 128 + (128 * 27 + 1) * 4
    rep.add(g, "networks: the parameter counts in src/model.py are those of 3x3x3 convolutions with 128 channels, 4 in and 4 out",
            sorted(expected) == ["1", "4"] and all(n == count(layers) for layers, n in expected.values()), str(expected))
    for key, start in (("1", ""), ("4", "The Accurate model (model~4) ")):
        layers, n = expected.get(key, (0, 0))
        in_text("sec:setting: the network of model %s" % key, "%shas %s layers, a receptive field of~%d and $%s$ parameters"
                % (start, {4: "four", 6: "six"}.get(layers, str(layers)), 2 * layers + 1, ti(n)))
    with open(P("src/certify_interval.py"), encoding="utf-8") as f:
        bracket = dict(re.findall(r"^GELU_XB_(LO|HI) = (-[0-9.]+)", f.read(), re.M))
    with open(P("src/tests/test_certify_interval.py"), encoding="utf-8") as f:
        bits = sorted(set(re.findall(r"iv\.prec = (\d+)", f.read())))
    rep.add(g, "app:proofs: the bracket of the minimum of the activation in src/certify_interval.py; one precision in its proof",
            sorted(bracket) == ["HI", "LO"] and len(bits) == 1, "%s; %s bits" % (sorted(bracket.items()), ", ".join(bits)))
    in_text("app:proofs: the bracket of the minimum of the activation", "an interval that avoids $(%s,%s)$"
            % (bracket.get("LO"), bracket.get("HI")))
    in_text("app:proofs: the precision of the interval arithmetic", "We prove the four facts with interval arithmetic at %s bits"
            % (bits[0] if bits else "?"))
    with open(P("paper/refs.bib"), encoding="utf-8") as f:
        entry = re.search(r"@misc\{rahman2026certified,(.*?)\n\}", f.read(), re.S)
    ident = re.search(r"eprint\s*=\s*\{([0-9.]+)\}", entry.group(1)) if entry else None
    posted = re.search(r"note\s*=\s*\{arXiv preprint, v1 \((\d+) Dec (\d{4})\)\}", entry.group(1)) if entry else None
    rep.add(g, "Note added: the entry of the preprint in paper/refs.bib (identifier and date of its first version)",
            bool(ident and posted))
    if ident and posted:
        in_text("Note added: the identifier and the date of the preprint", "(arXiv:%s, posted on %s~December %s)"
                % (ident.group(1), posted.group(1), posted.group(2)))

    # ---- the exploratory measurement (F) -----------------------------------------------------------------------
    F = jload(RUNS["F"] + "/f_results.json")
    fb = [F["per_p"][p]["both"] for p in F["p_in_the_plans_order"]]
    ag = [x["agreement_with_the_screen"] for x in fb]
    n_re = sum(sum(x["reevaluated"].values()) for x in fb)
    rep.add(g, "exploratory measurement: on the re-evaluated shots two decisions differ, both inside the margin; no outcome changes",
            len(fb) == 4 and n_re == sum(x["shots"] for x in ag)
            and sum(x["decisions_differing_inside_the_margin"] for x in ag) == 2
            and sum(x["decisions_differing_outside_the_margin"] for x in ag) == 0
            and sum(sum(x["changed"].values()) for x in fb) == 0)
    in_text("app: exploratory measurement, the screen against double precision", "On them the single- and double-precision "
            "logits agreed within $%s$, and two decisions differed, both inside the calibrated margin."
            % sci(max(x["delta_all_max"] for x in ag), 2))
    in_text("app: exploratory measurement, the re-evaluations", "None of these $%s$ re-evaluations changed an outcome." % ti(n_re))
    fx = mf["X"]
    # the values that the text quotes from NVIDIA's tables: read from the source, kept in a file that names it
    with open(P(EXTERNAL_VALUES), encoding="utf-8", newline="") as f:
        ext = list(csv.DictReader(line for line in f if not line.startswith("#")))
    with open(P("paper/refs.bib"), encoding="utf-8") as f:
        cited = re.search(r"@\w+\{chamberland2026fast,.*?\n\}", f.read(), re.S)
    eprint = re.search(r"eprint\s*=\s*\{([0-9.]+)\}", cited.group(0)) if cited else None
    factor = dict(((r["model"], r["p"], int(r["d"])), r["improvement_factor"]) for r in ext)
    fast3 = dict((d, float(x)) for (m, p, d), x in factor.items() if m == "1" and p == "0.003")
    under = sorted(d for d in fast3 if fast3[d] < 1)
    rep.add(g, "the values quoted from NVIDIA's tables (%s): X basis, the two values of p, one row per model, p and distance, "
            "from the preprint that the paper cites" % EXTERNAL_VALUES,
            len(factor) == len(ext) and all(r["basis"] == "X" for r in ext) and sorted(set(r["p"] for r in ext)) == sorted(PS)
            and eprint is not None and all(r["source"].startswith("arXiv:%sv" % eprint.group(1)) for r in ext)
            and sorted(set(r["model"] for r in ext)) == ["1", "4"],
            "%d values; the Fast model at p = 0.003 is below one at d = %s" % (len(ext), ", ".join(str(d) for d in under)))
    rep.add(g, "NVIDIA's tables: the Accurate model improves on the matcher wherever it is reported",
            all(float(x) > 1 for (m, p, d), x in factor.items() if m == "4") and sum(1 for k in factor if k[0] == "4") > 0)
    in_text("sec: what NVIDIA's tables say of the Accurate model", "in NVIDIA's tables, the Accurate model improves on the "
            "matcher wherever it is reported")
    in_text("sec: the two values of p of NVIDIA's tables", "at $p=0.006$, the training value, and at $p=0.003$, the two values "
            "of NVIDIA's tables")
    if len(under) == 3:
        where = "$d=%d$, $%d$ and $%d$ for $p=0.003$" % tuple(under)
        in_text("sec:intro: the improvement factors below one", "below one for that model at " + where)
        in_text("sec: the improvement factors below one and the failing sets", "for the Fast model at " + where)
    quoted = factor.get(("1", "0.003", 9))
    inverse = 1.0 / float(quoted) if quoted else 0.0
    rep.add(g, "app: exploratory measurement at p = 0.003, X basis: the interval of the ratio contains the inverse of the factor "
            "of NVIDIA's table at d = 9",
            bool(quoted) and int(fx["shots"]) == 10 ** 6 and float(fx["ratio_lo"]) < inverse < float(fx["ratio_hi"])
            and close(float(fx["ratio"]), int(fx["err_pipeline"]) / float(fx["err_matcher"])),
            "1/%s = %.4f" % (quoted or "?", inverse))
    if quoted:
        in_text("app: exploratory measurement at p = 0.003, the factor of NVIDIA's table", "NVIDIA's table gives the Fast "
                "model an improvement factor of $%s$ at $d=9$ in the $X$ basis" % quoted)
        in_text("app: exploratory measurement at p = 0.003, the factor of NVIDIA's table in the convention of the paper",
                "that is, $1/%s=%.2f$ in the convention of" % (quoted, inverse))
        in_text("app: exploratory measurement at p = 0.003, the X basis", "In our $10^6$ shots of the $X$ basis the pipeline made "
                "$%s$ logical errors against $%s$ for PyMatching alone, a ratio of $%.3f$. Its conditional interval, $%.3f$ to "
                "$%.3f$, contains $%.2f$." % (ti(fx["err_pipeline"]), ti(fx["err_matcher"]), float(fx["ratio"]),
                                            float(fx["ratio_lo"]), float(fx["ratio_hi"]), inverse))

    # ---- the power that the plan of the confirmatory measurement stated -----------------------------------------
    f15 = [r for r in csv_rows("rates_measure_f.csv") if r["p"] == "0.0015" and r["basis"] == "both"][0]
    n01, n11 = int(f15["matcher_wrong_only"]), int(f15["both_wrong"])
    Fr = fractions.Fraction
    share, alpha = Fr(n11, n01 + n11), Fr(5, 100) / 4
    e2 = lambda rate_per_million: Fr(rate_per_million, 10 ** 6) * 8000000          # 8 million shots at d = 11
    e3 = Fr((n01 + n11) * 6000000, int(f15["shots"]))                             # 6 million shots, F's rate at d = 9
    pw = [sign_test_power(e2(7), Fr(3, 2), share, True, alpha), sign_test_power(e2(4), Fr(3, 2), share, True, alpha),
          sign_test_power(e2(10), Fr(3, 2), share, True, alpha), sign_test_power(e2(7), Fr(13, 10), share, True, alpha),
          sign_test_power(e3, Fr(13, 10), share, True, alpha), sign_test_power(e3, Fr(6, 5), share, True, alpha),
          sign_test_power(e3, Fr(4, 5), share, False, alpha)]
    with open(P(PLAN_OF_THE_CONFIRMATION), encoding="utf-8") as f:
        plan = squeeze(f.read())
    by_hand = ("a true ratio of 1.5 would be detected with probability about 0.45 (about 0.25 if the rate is 4e-6, about 0.7 "
               "if it is 1e-5), and a ratio of 1.3 with probability about 0.2",
               "1.3 would be detected with probability about 0.8, and a ratio of 1.2 or of 0.8 with probability about one half")
    exact = ("G2 at 7e-6 and ratio 1.5, %.4f (about 0.45); at 4e-6, %.4f (about 0.25); at 1e-5, %.4f (about 0.7); at 7e-6 and "
             "ratio 1.3, %.4f (about 0.2). G3 at ratio 1.3, %.4f (about 0.8); at 1.2, %.4f, and at 0.8, %.4f" % tuple(pw))
    rep.add(g, "power: the plan of the confirmatory measurement states the estimates made by hand that the text quotes",
            all(x in plan for x in by_hand))
    rep.add(g, "power: the exact values recomputed here from the counts of the exploratory measurement are those that the plan records",
            exact in plan, ", ".join("%.4f" % x for x in pw))
    in_text("sec: the power of the test at d = 11", "a true ratio of $1.5$ would be detected with probability about $0.45$. For a "
            "rate of $4\\times10^{-6}$ it would be $0.25$, and for $10^{-5}$ about $0.7$; recomputed before the run, these were "
            "$%.2f$, $%.2f$ and $%.2f$. A ratio of $1.3$ would be detected with probability about $0.2$ (recomputed, $%.2f$)."
            % tuple(pw[:4]))
    in_text("sec: the power of the test with the Accurate model", "a probability of about $0.8$ of detecting a true ratio of "
            "$1.3$. For a ratio of $1.2$ or of $0.8$ the probability was about one half; recomputed before the run, the three "
            "values were $%.2f$, $%.2f$ and $%.2f$." % tuple(pw[4:]))


SELFCHECK_WITHOUT_A_CARD = "results/resultados/2026-11-21_162024_comprobacion_parteB/SELFCHECK_RESULT.txt"
RULES_OF_THE_AUDIT = "rules/REGLAS_DE_PARADA.md"
MORE_WORDS = {5: "five", 6: "six", 15: "fifteen"}


def session1_counts(name):
    """Logical errors on the test shots of session 1, read from its table: {(p, basis, who): (errors, shots)}.  The
    pipeline's are those of our implementation in double precision."""
    out = {}
    with open(P(RUNS["S1"] + "/work/session1/%s/compare_table.txt" % name), encoding="utf-8") as f:
        for line in f:
            c = re.split(r"\s{2,}", line.strip())
            if len(c) < 7 or "_p" not in c[0]:
                continue
            try:
                key = ("%g" % float(c[0].rsplit("_p", 1)[1]), c[1])
            except ValueError:
                continue
            m = re.fullmatch(r"logical errors=(\d+)", c[6])
            if m and c[2] == "struct" and c[3] == "PyMatching alone (test shots)":
                out[key + ("matcher",)] = (int(m.group(1)), int(c[4]))
            m = re.fullmatch(r"pipeline logical errors=(\d+) of (\d+) test shots", c[6])
            if m and c[2] == "fp64":
                out[key + ("pipeline",)] = (int(m.group(1)), int(m.group(2)))
    return out


def check_paper_traced_more(rep, raw, tex, v, cert):
    """A second group of numbers of the text that the numbers files of paper/data do not hold.  Each is recomputed
    from the stored results, from data/, from the plan and the rules or from the programs in src/; the sentence that
    prints it is then looked for in the paper."""
    g = "paper"

    def in_text(where, text):
        found = squeeze(text) in tex
        rep.add(g, where, found, "" if found else "expected in the text: " + text)

    close = lambda a, b: abs(a - b) <= 1e-9 * max(abs(a), abs(b))

    # ---- half the distance; the searches at d = 13, 17 and 21 ---------------------------------------------------
    ds = sorted(set(cert[n]["distance"] for n in CERTIFIED_FILES + STAGE_FILES if cert[n]["model"] == "fast"))
    rep.add(g, "the distances at which the Fast model has certified sets", ds == [9, 11, 13, 17, 21], str(ds))
    half = ["$%.1f$" % (d / 2.0) for d in ds] + ["?"] * 5
    in_text("sec: half the distance at the five distances", "Half the distance is %s, %s, %s, %s and %s at these five "
            "distances." % tuple(half[:5]))
    S5 = dict((d, jload(RUNS["S5B"] + "/work/session5b/search_d%d/s5b_fast_d%d_summary.json" % (d, d))) for d in (13, 17, 21))
    pf5 = lambda d, f: [S5[d]["bases"][b]["per_family"][f] for b in "XZ"]
    ev = lambda f: [sum(x["evaluated"] for x in pf5(d, f)) for d in (13, 17, 21)]
    tot5 = [S5[d]["screen_report"]["total"] for d in (13, 17, 21)]
    images = ev("T")
    rep.add(g, "searches at d = 13, 17 and 21: four families, the same images at each distance, path subsets of two to four edges",
            all(sorted(S5[d]["bases"][b]["per_family"]) == ["A", "B", "D", "T"] for d in S5 for b in "XZ")
            and len(set(images)) == 1 and all(sorted(x["by_weight"]) == ["2", "3", "4"] for d in S5 for x in pf5(d, "A"))
            and [sum(ev(f)[i] for f in "ABDT") for i in range(3)] == [t["evaluated"] for t in tot5],
            "%d images at each distance" % images[0])
    largest = max(int(k) for d in (17, 21) for f in "ABDT" for x in pf5(d, f) for k in x["by_weight"] if x["by_weight"][k])
    rep.add(g, "searches at d = 17 and 21: no candidate has more than four faults", largest == 4, "at most %d" % largest)
    in_text("app: searches at d = 17 and 21, the candidates against half the distance", "The candidates have at most four "
            "faults, while half the distance is %s and %s." % (half[3], half[4]))
    in_text("app: searches at d = 13, 17 and 21, the path subsets", "(A)~%s, %s and %s subsets of two to four edges of "
            "logical paths;" % tuple(mth(x) for x in ev("A")))
    in_text("app: searches at d = 13, 17 and 21, the placements and the mutation search", "(D)~%s, %s and %s placements of "
            "the %d patterns; and (B)~the remaining %s, %s and %s candidates, from the mutation search."
            % (tuple(mth(x) for x in ev("D")) + (images[0],) + tuple(mth(x) for x in ev("B"))))
    stats = [S5[d]["families"]["D"][b]["stats"] for d in (13, 17, 21) for b in "XZ"]
    few = [st["given_per_pattern"][i] for st in stats for i, e in enumerate(st["exhausted"]) if e]
    rep.add(g, "searches at d = 13, 17 and 21: the patterns whose valid placements were all tried",
            len(few) == sum(st["patterns_exhausted"] for st in stats) and len(few) in MORE_WORDS,
            "%d cases, %d to %d placements" % (len(few), min(few), max(few)))
    in_text("app: searches at d = 13, 17 and 21, patterns with fewer valid placements", "In %s cases a pattern has fewer "
            "valid placements at one of the distances, %d to %d, and all of them were tried."
            % (MORE_WORDS.get(len(few), "?"), min(few), max(few)))
    in_text("app: searches at d = 13, 17 and 21, the candidates re-evaluated", "Of the candidates, %s, %s and %s were "
            "re-evaluated in double precision." % tuple(mth(t["reevaluated"]) for t in tot5))
    rep.add(g, "searches at d = 17 and 21: no candidate fails; the same number of placements at both distances",
            sum(x["hits"] for d in (17, 21) for f in "ABDT" for x in pf5(d, f)) == 0
            and all(t["screen_hit"] == 0 for t in tot5[1:]) and ev("D")[1] == ev("D")[2])
    in_text("app: searches at d = 17 and 21, no candidate fails", "At $d=17$ and $21$ no candidate fails: none of the %d "
            "images, of the %s and %s subsets of logical paths, of the %s placements at each distance or of the candidates "
            "of the mutation search." % (images[0], mth(ev("A")[1]), mth(ev("A")[2]), mth(ev("D")[1])))
    inside = [sum(S5[d]["bases"][b]["inside_margin"] for b in "XZ") for d in (17, 21)]
    rep.add(g, "searches at d = 17 and 21: the decisions inside the margin in double precision are among those of the screen",
            all(n <= t["screen_decision_inside_the_margin"] <= t["reevaluated"] for n, t in zip(inside, tot5[1:])),
            "%d and %d; the screen had %d and %d" % (inside[0], inside[1], tot5[1]["screen_decision_inside_the_margin"],
                                                      tot5[2]["screen_decision_inside_the_margin"]))
    in_text("app: searches at d = 17 and 21, decisions inside the calibrated margin", "Of the candidates, %s at $d=17$ and "
            "%s at $d=21$ have a double-precision decision inside the calibrated margin" % (mth(inside[0]), mth(inside[1])))

    # ---- the placements at d = 13 that fail (the failing sets of the search, with their placements) -------------
    h13 = jload(RUNS["S5B"] + "/work/session5b/search_d13/s5b_fast_d13_hits.json")["hits"]
    by = {}
    for b in "XZ":
        for r in h13[b]:
            if r["family"] == "D":
                by.setdefault(r["case"], []).append(r["placement"])
    # the axis along which a logical error chain of the experiment crosses the patch: a in the X basis, b in the Z basis
    across = lambda case: "a" if case.startswith("X:") else "b"
    along = lambda case: "b" if case.startswith("X:") else "a"
    multi = sorted((case, pl) for case, pl in by.items() if len(pl) > 1)
    n_across = [sorted(set(x[across(case)] for x in pl)) for case, pl in multi]
    rep.add(g, "placements at d = 13: the failing placements of a pattern sit at one position or at two, four apart, along the axis of the chain",
            sum(len(pl) for pl in by.values()) == sum(x["hits"] for x in pf5(13, "D"))
            and all(len(s) == 1 or (len(s) == 2 and s[1] - s[0] == 4) for s in n_across),
            "%d patterns with failing placements, %d with more than one" % (len(by), len(multi)))
    two = sum(1 for s in n_across if len(s) == 2)
    in_text("app: placements at d = 13, positions along the axis of the chain", "Of the %d patterns with more than one "
            "failing placement, %d fail at a single position along that axis and %s at two positions, four data-qubit "
            "spacings apart." % (len(multi), len(multi) - two, MORE_WORDS.get(two, "?")))
    in_text("app: placements at d = 13, shifts in time and positions along the other axis", "In %d of the %d the failures "
            "occur at more than one shift in time, and in %d at more than one position parallel to the boundaries that such "
            "a chain joins." % (sum(1 for case, pl in multi if len(set(x["dt"] for x in pl)) > 1), len(multi),
                                sum(1 for case, pl in multi if len(set(x[along(case)] for x in pl)) > 1)))

    # ---- the path search at d = 17 ------------------------------------------------------------------------------
    s6 = jload(RUNS["S6"] + "/work/session6/search_d17/s6_fast_d17_summary.json")
    t6 = s6["screen_report"]["total"]
    with open(P(RUNS["S6"] + "/work/session6/search_d17/s6_fast_d17_candidates.csv"), encoding="utf-8", newline="") as f:
        rows6 = list(csv.DictReader(f))
    yes = lambda r, k: r[k] == "1"
    groups = ("screen_hit", "screen_decision_inside_the_margin", "sample_1_percent")
    again = [r for r in rows6 if yes(r, "reevaluated")]
    rep.add(g, "path search at d = 17: the candidates re-evaluated in double precision are those of three groups, which overlap",
            len(rows6) == t6["evaluated"] and len(again) == t6["reevaluated"]
            and all(sum(1 for r in rows6 if yes(r, k)) == t6[k] for k in groups)
            and all(yes(r, "reevaluated") == any(yes(r, k) for k in groups) for r in rows6)
            and sum(t6[k] for k in groups) > t6["reevaluated"],
            "%d candidates, %d re-evaluated" % (len(rows6), len(again)))
    in_text("app: path search at d = 17, the candidates re-evaluated", "Of the candidates, %s were re-evaluated in double "
            "precision." % mth(t6["reevaluated"]))
    in_text("app: path search at d = 17, the three groups", "They are the %d that the screen marked as failing sets, the %s "
            "with a decision inside the calibrated margin and the %d of the $1\\%%$ sample; these groups overlap."
            % (t6["screen_hit"], mth(t6["screen_decision_inside_the_margin"]), t6["sample_1_percent"]))
    a5 = [r for r in rows6 if r["family"] == "A5"]
    a5in = [r for r in a5 if yes(r, "screen_decision_inside_the_margin")]
    n_in = sum(s6["bases"][b]["per_family"]["A5"]["inside_margin"] for b in "XZ")
    rep.add(g, "path search at d = 17: every five-edge subset with a decision inside the margin was re-evaluated",
            len(a5in) == n_in and all(yes(r, "reevaluated") for r in a5in), "%d of the %d five-edge subsets" % (n_in, len(a5)))
    in_text("app: path search at d = 17, the five-edge subsets inside the margin", "Of the five-edge subsets, %d have a "
            "decision inside the calibrated margin; all %d were re-evaluated in double precision." % (n_in, n_in))
    a7, a8 = ([s6["bases"][b]["per_family"][f] for b in "XZ"] for f in ("A7", "A8"))
    rep.add(g, "path search at d = 17: the seven-edge and eight-edge subsets of a path of seventeen edges, and their intervals",
            all(x["population"] == math.comb(17, n) and x["size"] == n and x["kind"] == "sample"
                and 0 < x["interval"][0] < x["interval"][1] < x["population"] for n, pair in ((7, a7), (8, a8)) for x in pair))
    in_text("app: path search at d = 17, the interval for the seven-edge subsets", "For the %s seven-edge subsets they are "
            "%s to %s ($X$ basis) and %s to %s ($Z$ basis)."
            % ((mth(a7[0]["population"]),) + tuple(plain_or_math(n) for x in a7 for n in x["interval"])))
    in_text("app: path search at d = 17, the interval for the eight-edge subsets", "For the %s eight-edge subsets they are "
            "%s to %s and %s to %s." % ((mth(a8[0]["population"]),) + tuple(plain_or_math(n) for x in a8 for n in x["interval"])))
    with open(P(RUNS["S7B"] + "/SESSION7B_SUMMARY.txt"), encoding="utf-8") as f:
        m21 = re.search(r"agreed with NVIDIA's code at d = 21 on the (\d+) hit rows compared \(circuit, network input, "
                        r"decisions\) -- (\d+) distinct hit\(s\), each row repeated", squeeze(f.read()))
    sent17 = s6["nvidia_shots"]
    rep.add(g, "the vendor's code at d = 17 and 21: the sets compared at d = 17 are distinct; at d = 21 each failing set is repeated",
            m21 is not None and sent17["n_rows"] == sum(sent17["hits_per_basis"].values())
            and int(m21.group(2)) < int(m21.group(1)))
    if m21:
        in_text("app: the vendor's code at d = 17 and 21", "agreed on the %d sets compared at $d=17$ and on the %s rows "
                "compared at $d=21$, in which each failing set is repeated" % (sent17["n_rows"], m21.group(1)))

    # ---- the certified sets at d = 21 written from sets at d = 17; the figure of the mechanism -------------------
    labels17 = set(s["label"] for s in cert["certified_fast_d17.json"]["sets"])
    iv = [s for s in cert["certified_fast_d21.json"]["sets"] if s["family"] == "P21-T"]
    seven = [s for s in iv if s["n_faults"] == 7]
    from17 = [s for s in iv if s["origin"]["source"] in labels17]
    rep.add(g, "d = 21, family (iv): sets of seven or eight faults, each written from a failing set at d = 17",
            sorted(set(s["n_faults"] for s in iv)) == [7, 8] and all(s["origin"]["source"].startswith("d17:") for s in iv)
            and all(len(s["members"]) == s["n_faults"] for s in iv) and len(seven) in MORE_WORDS,
            "%d sets, %d of seven faults, %d written from sets certified at d = 17" % (len(iv), len(seven), len(from17)))
    in_text("sec: d = 21, family (iv)", "Family~(iv) consists of the %d failing sets of seven or eight faults at $d=17$ on "
            "which the string left is one run of eleven or more edges from a boundary; %d of them are among the sets "
            "certified at $d=17$." % (len(iv), len(from17)))
    in_text("sec: d = 21, the smallest certified sets", "%s sets of family~(iv) have seven faults, fewer than half the code "
            "distance, %s." % (MORE_WORDS.get(len(seven), "?").capitalize(), half[4]))
    drawn = jload(MECHANISM_RUN + "/mechanism_c_summary.json")["datasets"]["s6_d17"]["bases"]["X"]["examples"][0]
    in_text("fig:mechanism: the set drawn", "(set X:%d of the path search at $d=17$, Fast model; weights at $p=0.006$)"
            % drawn["record"])

    # ---- d = 9: subsets of the paths, the pairs, PyMatching alone -----------------------------------------------
    s2 = v["ses"][2]["per_basis"]
    n23 = sum(s2[b]["candidates_by_family_and_weight"]["A"][k] for b in "XZ" for k in ("2", "3"))
    a9 = [s for s in cert["certified_fast_d9.json"]["sets"] if s["family"] == "A"]
    rep.add(g, "d = 9: every failing subset of the logical paths is certified and has four faults, so none of two or three fails",
            len(a9) == sum(s2[b]["failing_sets_by_family"]["A"] for b in "XZ") and all(s["n_faults"] == 4 for s in a9),
            "%d subsets of two or three faults; %d failing subsets" % (n23, len(a9)))
    in_text("sec: d = 9, the subsets of two or three faults of the paths", "None of the %d subsets of two or three faults of "
            "these paths fails." % n23)
    in_text("sec: the fraction of failing path subsets with fewer faults", "none of the %d subsets of two or three edges "
            "at $d=9$" % n23)
    pairs = dload("pairs_d9_study.json")["totals"]["reevaluated_in_double_precision"]
    in_text("sec: the pairs at d = 9 evaluated again", "%s of them were evaluated again in double precision" % mth(pairs))
    in_text("app: the pairs at d = 9 evaluated again", "These were %s pairs in all." % mth(pairs))
    with open(P("paper/data/pm_alone_failures.csv"), encoding="utf-8", newline="") as f:
        alone = list(csv.DictReader(line for line in f if not line.startswith("#")))
    al9, al13 = ([r for r in alone if r["d"] == d] for d in ("9", "13"))
    rep.add(g, "PyMatching alone fails: the evaluations recorded at d = 9 are four-fault sets of the mutation search, none a path subset, the pipeline wrong on all",
            len(al9) + len(al13) == len(alone) and all(r["size"] == "4" and r["family"] == "B" and r["pipeline_ok"] == "False"
                                                       and r["subset_of_family_A_path"] == "False" for r in al9),
            "%d at d = 9, %d at d = 13" % (len(al9), len(al13)))
    in_text("sec: PyMatching alone fails, the recorded evaluations", "The search recorded %d of them individually." % len(al9))
    in_text("sec: PyMatching alone fails, what the recorded evaluations are", "All %d involve sets of four faults from the "
            "mutation search, none a subset of the logical path, and on all %d the pipeline fails as well."
            % (len(al9), len(al9)))
    in_text("app: PyMatching alone fails, the exact class weights", "We recomputed the exact class weights of the %d recorded "
            "evaluations (%d at $d=9$, %d at $d=13$)." % (len(alone), len(al9), len(al13)))

    # ---- the matcher's guarantee --------------------------------------------------------------------------------
    a2 = jload(RUNS["S5A"] + "/work/session5a/a23/a2_results.json")
    per = lambda d, b, p: a2["graphs"]["d%d_%s" % (d, b)]["per_p"][p]
    rep.add(g, "guarantee: at d = 9 and 13 the smallest weight of a logical path is that of a path of d edges, twice the stored half",
            all(close(x["w_min"], 2 * x["half_w_min"]) and close(x["w_min"], x["boundary_path_weight"])
                and x["boundary_path_edges"] == d for d in (9, 13) for b in "XZ" for p in PS for x in [per(d, b, p)]))
    in_text("app: guarantee, the smallest weight of a logical path at d = 9 and 13", "The smallest weight of a logical path "
            "is $\\Wmin=%.2f$ ($X$ basis) and $%.2f$ ($Z$ basis) at $d=9$ and $p=0.006$, and $%.2f$ and $%.2f$ at $p=0.003$. "
            "At $d=13$ it is $%.2f$ and $%.2f$ at $p=0.006$, and $%.2f$ and $%.2f$ at $p=0.003$."
            % tuple(per(d, b, p)["w_min"] for d in (9, 13) for p in ("0.006", "0.003") for b in "XZ"))
    four = [r for r in a2["rows"] if r["class"] == "certified" and r["model"] == "fast" and r["d"] == 9 and r["n_faults"] == 4
            and r["family"] != "A"]
    n4 = lambda p, verdict=None: sum(1 for r in four if r["p"] == p and verdict in (None, r["verdict"]))
    rep.add(g, "guarantee: the four-fault sets at d = 9 that are not path subsets, at each p at which they are certified",
            all(r["verdict"] in ("below", "above") and r["scope"] == "carrier" for r in four) and len(four) == n4("0.006") + n4("0.003"))
    in_text("app: guarantee, the other four-fault sets at d = 9", "Of the other four-fault sets at $d=9$, %d of the %d "
            "certified at $p=0.006$ are below $\\Wmin/2$, and %d of the %d certified at $p=0.003$."
            % (n4("0.006", "below"), n4("0.006"), n4("0.003", "below"), n4("0.003")))
    acc_sets = cert["certified_accurate_d13.json"]["sets"]
    rest = dict((p, [r for r in a2["rows"] if r["class"] == "two_proofs" and r["model"] == "accurate" and r["p"] == p]) for p in PS)
    rep.add(g, "guarantee: the sets of the Accurate model with the two proofs at both p that are not certified, the same sets at both p",
            sorted(r["id"] for r in rest["0.006"]) == sorted(r["id"] for r in rest["0.003"])
            and len(set(r["id"] for r in rest["0.006"])) == len(rest["0.006"])
            and all(r["verdict"] in ("below", "above") for p in PS for r in rest[p]))
    below = lambda p: sum(1 for r in rest[p] if r["verdict"] == "below")
    in_text("app: guarantee, the sets of the Accurate model that are not certified", "Of the %s that are not among the %d, "
            "%s are below $\\Wmin/2$ at $p=0.006$ and %s at $p=0.003$."
            % (mth(len(rest["0.006"])), len(acc_sets), mth(below("0.006")), mth(below("0.003"))))

    # ---- the Accurate model at d = 13 ---------------------------------------------------------------------------
    s4 = jload(RUNS["S4"] + "/work/session4/search/s4_accurate_d13_summary.json")
    sent = s4["nvidia_shots"]["hits_sent_per_basis"]
    rep.add(g, "Accurate model at d = 13: the failing sets given to the vendor's code, the same number in each basis, fewer than were found",
            sorted(sent) == ["X", "Z"] and sent["X"] == sent["Z"] == s4["configuration"]["nvidia_max_hits"]
            and all(s4["nvidia_shots"]["truncated"][b] and s4["nvidia_shots"]["hits_per_basis"][b] > sent[b] for b in "XZ"), str(sent))
    in_text("sec: Accurate model at d = 13, the sets given to the vendor's code", "NVIDIA's code received the first %s "
            "failing sets of each basis in the order of the search." % mth(sent["X"]))
    in_text("app: Accurate model at d = 13, the sets submitted", "For the Accurate model, the first %s of each basis in the "
            "order of the search were submitted." % mth(sent["X"]))
    unc = unc_rows()
    odd = [r for r in unc if r["status"].startswith("the vendor's code does not return the failure")]
    hits_a = sum(s4["bases"][b]["per_family"]["A"]["hits"] for b in "XZ")
    cert_a = sum(1 for s in acc_sets if s["family"] == "A")
    rep.add(g, "Accurate model at d = 13: the failing path subsets are the certified ones, two that the vendor's code did not confirm and the rest",
            len(odd) == 2 and all(r["family"] == "A" for r in odd)
            and sum(1 for r in unc if r["family"] == "A") == hits_a - cert_a,
            "%d failing path subsets, %d certified" % (hits_a, cert_a))
    in_text("fig:pathfrac: the failing path subsets that are not certified", "namely %s sets that the three certificates did "
            "not all reach within their time limits and the two sets that NVIDIA's compiled runs did not reproduce"
            % mth(hits_a - cert_a - len(odd)))

    # ---- the calibration and the test shots of session 1 --------------------------------------------------------
    s1 = v["ses"][1]
    worst = dict((m, s1[m]["largest_calibration_difference"]) for m in ("fast", "accurate"))
    in_text("sec: the errors of the 16-bit arithmetic", "up to $%.3f$ on a logit in our calibration" % worst["fast"])
    in_text("tab:margins caption: the largest differences of the calibration", "($%.3f$ for the Fast model, $%.3f$ for the "
            "Accurate model)" % (worst["fast"], worst["accurate"]))
    caps = [jload(RUNS["S1"] + "/work/session1/compare_%s/compare_summary.json" % m)["cap_one_in"]
            for m in ("fast_d9", "accurate_d13")]
    with open(P(RULES_OF_THE_AUDIT), encoding="utf-8") as f:
        rules = squeeze(f.read())
    rep.add(g, "calibration: decisions inside the margin, fewer than one per 10 000 in each model (the limit of the rules)",
            caps == [10000, 10000] and "1 por cada 10 000 decisiones" in rules
            and all(s1[m]["decisions_inside_the_margin"] * caps[0] < s1[m]["decisions_compared"] for m in ("fast", "accurate")))
    in_text("app: calibration, the decisions inside the margin", "%s of $%s$ (Fast) and %s of $%s$ (Accurate), below the limit "
            "of one per %s fixed in advance."
            % (mth(s1["fast"]["decisions_inside_the_margin"]), sci(s1["fast"]["decisions_compared"], 2),
               mth(s1["accurate"]["decisions_inside_the_margin"]), sci(s1["accurate"]["decisions_compared"], 2), mth(caps[0])))
    t1 = {"fast": session1_counts("compare_fast_d9"), "accurate": session1_counts("compare_accurate_d13")}
    n1 = lambda m, p, who, i=0: sum(t1[m][(p, b, who)][i] for b in "XZ")
    rep.add(g, "session 1: the logical errors on the test shots, per model, p, basis and decoder, on the same shots",
            all(sorted(t1[m]) == sorted((p, b, who) for p in PS for b in "XZ" for who in ("matcher", "pipeline"))
                and all(t1[m][(p, b, "matcher")][1] == t1[m][(p, b, "pipeline")][1] for p in PS for b in "XZ") for m in t1))
    in_text("app: session 1, the errors on the test shots at p = 0.006", "The counts are %d against %d for the Fast model at "
            "$d=9$ (%s shots) and %d against %d for the Accurate model at $d=13$ (%s shots)."
            % (n1("fast", "0.006", "pipeline"), n1("fast", "0.006", "matcher"), mth(n1("fast", "0.006", "matcher", 1)),
               n1("accurate", "0.006", "pipeline"), n1("accurate", "0.006", "matcher"), mth(n1("accurate", "0.006", "matcher", 1))))
    in_text("app: session 1, the errors on the test shots at p = 0.003", "At $p=0.003$ the counts are too small to show a "
            "difference: %d against %d (Fast) and %d against %d (Accurate)."
            % (n1("fast", "0.003", "pipeline"), n1("fast", "0.003", "matcher"),
               n1("accurate", "0.003", "pipeline"), n1("accurate", "0.003", "matcher")))

    # ---- the two measurements -----------------------------------------------------------------------------------
    F = jload(RUNS["F"] + "/f_results.json")
    order = sorted(F["per_p"], key=float, reverse=True)
    fp = [F["per_p"][p] for p in order]
    rep.add(g, "exploratory measurement: every p was cut by its time limit, at the end of a block of 10^5 shots",
            all(x["cut_by"] == "its time limit" and x["both"]["shots"] < x["shots_planned"]
                and x["both"]["shots"] % 100000 == 0 and (100 * x["both"]["shots"]) % x["shots_planned"] == 0 for x in fp))
    in_text("app: exploratory measurement, the time limits", "Every value of $p$ reached its time limit (%d, %d, %d and "
            "%d~minutes) before its largest number of shots and was cut at the end of a block, at $%d\\%%$, $%d\\%%$, $%d\\%%$ "
            "and $%d\\%%$ of that number." % (tuple(x["limit_min"] for x in fp)
                                             + tuple(100 * x["both"]["shots"] // x["shots_planned"] for x in fp)))
    with open(P(PLAN_OF_THE_CONFIRMATION), encoding="utf-8") as f:
        plan = squeeze(f.read())
    rep.add(g, "the level of the sign test, 0.05 / 4 = 0.0125: that of the exploratory measurement, kept by the plan of the confirmation",
            close(F["level_of_the_test_per_p"], 0.05 / 4) and len(fp) == 4
            and "strictly below 0.05 / 4 = 0.0125 (four orders; the level that F used)" in plan)
    in_text("sec: the level of the sign test", "It is applied to the counts of the two bases together, at the level "
            "$0.05/4=0.0125$.")
    in_text("sec: what the plan fixed", "the level $0.05/4$ for the four comparisons")
    shots = re.search(r"for each order of the table, (\d+) shots per basis", plan)
    rep.add(g, "the technical test of the confirmation: its shots per basis and in all, as the plan fixes them",
            shots is not None and "at most %d screened shots" % (int(shots.group(1)) * 2 * 4) in plan)
    if shots:
        in_text("sec: the technical test of the confirmation", "It used %s shots per basis for each of the four comparisons, "
                "%d shots in all" % (shots.group(1), int(shots.group(1)) * 2 * 4))

    # ---- the second evaluation of the network -------------------------------------------------------------------
    s5a = jload(RUNS["S5A"] + "/work/session5a/session5a_summary.json")
    probe = jload(RUNS["S5A"] + "/work/session5a/probe.json")
    balls = list(s5a["a4"]["items"].values())
    n_dec = sum(x["check"]["n_decisions"] for x in balls)
    radius = max(x["check"]["largest_radius"] for x in balls)
    rep.add(g, "second evaluation of the network: every decision on the side of the interval certificate, no ball contains zero, the ball of every decision logit below 2e-30",
            all(x["holds"] and x["check"]["n_side_ok"] == x["check"]["n_decisions"] and x["check"]["n_wrong_side"] == 0
                and x["check"]["n_contains_zero"] == 0 for x in balls) and max(x["d"] for x in balls) <= 13
            and radius < 2e-30 and s5a["a4"]["counts"]["holds"] == len(balls),
            "%d sets, %d decisions, largest radius %s" % (len(balls), n_dec, short_e(radius, 2)))
    in_text("sec: the second evaluation of the network", "A second program re-evaluated the network on %d sets with "
            "$d\\le13$" % len(balls))
    in_text("app: the second evaluation of the network, its arithmetic", "a second program re-evaluated the network on %d sets "
            "in ball arithmetic at %d bits with Arb" % (len(balls), probe["a4"]["prec_bits"]))
    in_text("app: the second evaluation of the network, its decisions", "Every one of the %s decisions lies on the side that "
            "the interval certificate found, and the ball of every decision logit has a radius below $2\\times10^{-30}$."
            % mth(n_dec))

    # ---- the versions of the programs ---------------------------------------------------------------------------
    runs = [s4, s6, F]
    python = sorted(set(x["versions"]["python"].split()[0] for x in runs))
    card = s4["screen_report"]["screen"]["settings"]
    gmp = s5a["a4"]["r43_backend"]
    vs = s4["versions"]
    rep.add(g, "versions: the same in the stored records of the searches and of the measurement, and those that this script asks for",
            len(python) == 1 and all(x["versions"][k] == vs[k] for x in runs for k in ("numpy", "stim", "pymatching"))
            and card["torch"] == F["versions"]["torch"] and gmp["name"] == "gmpy2"
            and all(PACKAGES[k] == w for k, w in (("numpy", vs["numpy"]), ("stim", vs["stim"]), ("pymatching", vs["pymatching"]),
                                                  ("gmpy2", gmp["version"]), ("mpmath", vs["mpmath"]))),
            "python %s, torch %s" % (", ".join(python), card["torch"]))
    in_text("sec: versions, Python and PyTorch", "Our programs use Python %s, PyTorch %s~" % (python[0], card["torch"].split("+")[0]))
    in_text("sec: versions, CUDA and NumPy", "with CUDA %s, NumPy %s~" % (card["cuda_runtime"], vs["numpy"]))
    in_text("sec: versions, the other packages", "Stim %s, PyMatching %s, gmpy2 %s with MPFR %s and mpmath %s~"
            % (vs["stim"], vs["pymatching"], gmp["version"], gmp["mpfr_version"].split()[-1], vs["mpmath"]))
    in_text("sec: the version of Stim", "(version %s). The \\emph{decomposed} model defines the matching graph." % vs["stim"])
    in_text("sec: the version of PyMatching", "(version %s). It is built from the decomposed model" % vs["pymatching"])
    in_text("app: the version of PyMatching whose source was read", "According to its source code (version %s), the integer "
            "weight of an edge" % vs["pymatching"])
    with open(P(SELFCHECK_WITHOUT_A_CARD), encoding="utf-8") as f:
        cpu = re.search(r"versions: python (\S+); torch ([0-9.]+)\+cpu;", f.read())
    rep.add(g, "versions of the analyses without a graphics card: the record of their self-check and that of the session's probe",
            cpu is not None and probe["python"].split()[0] == cpu.group(1) and probe["pins"]["python-flint"] == probe["a4"]["python_flint"]
            and probe["pins"]["python-sat"] == probe["a1"]["python-sat"])
    if cpu:
        in_text("sec: versions of the analyses without a graphics card", "Some analyses of the certified sets ran without a "
                "graphics card, on Python %s with PyTorch %s, python-flint %s and python-sat %s."
                % (cpu.group(1), cpu.group(2), probe["a4"]["python_flint"], probe["a1"]["python-sat"]))
    in_text("app: the second evaluation of the network, its library", "(through python-flint %s)" % probe["a4"]["python_flint"])

    # ---- the constants of the activation and of its enclosure ---------------------------------------------------
    with open(P("src/model.py"), encoding="utf-8") as f:
        kappa = re.search(r"^_K_KAPPA = ([0-9.]+)", f.read(), re.M)
    with open(P("src/certify_interval.py"), encoding="utf-8") as f:
        text = f.read()
    cst = dict((k, re.search(r"^%s = (-?[0-9.]+)" % k, text, re.M))
               for k in ("GELU_XB_LO", "GELU_XB_HI", "GELU_MIN_LOWER", "GELU_LIP_BRACKET"))
    ok = kappa is not None and all(cst.values())
    rep.add(g, "the constants of the activation and of its enclosure are in src/model.py and src/certify_interval.py", ok)
    if ok:
        kappa, cst = kappa.group(1), dict((k, m.group(1)) for k, m in cst.items())
        gelu = lambda x: 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + float(kappa) * x ** 3)))
        lo, hi = float(cst["GELU_XB_LO"]), float(cst["GELU_XB_HI"])
        xs = [lo + (hi - lo) * i / 20000 for i in range(20001)]
        lowest = min(gelu(x) for x in xs)
        slope = max(abs(gelu(b) - gelu(a)) / (b - a) for a, b in zip(xs, xs[1:]))
        rep.add(g, "the bounds of the enclosure between the two ends of the bracket, looked at in double precision on 20 001 points (a look, not the proof)",
                float(cst["GELU_MIN_LOWER"]) < lowest and slope < float(cst["GELU_LIP_BRACKET"])
                and gelu(lo) > gelu(lo + 1e-6) and gelu(hi) > gelu(hi - 1e-6),
                "smallest value %.5f, largest slope %.4f" % (lowest, slope))
        in_text("sec: the activation of the networks", "$g(x)=\\tfrac12 x\\,[1+\\tanh(\\sqrt{2/\\pi}\\,(x+%s\\,x^3))]$" % kappa)
        in_text("app: the enclosure of the activation, its two constants", "(iii)~its minimum is not below $%s$; and "
                "(iv)~$|g'|\\le %s$ between $%s$ and $%s$."
                % (cst["GELU_MIN_LOWER"], cst["GELU_LIP_BRACKET"], cst["GELU_XB_LO"], cst["GELU_XB_HI"]))
        in_text("app: the enclosure of the activation, the bound from below", "bound $g$ from below by the larger of $%s$ and "
                "the smaller of its values at the two ends of that part less $%s$ times its length"
                % (cst["GELU_MIN_LOWER"], cst["GELU_LIP_BRACKET"]))


def check_paper(rep, cert):
    g = "paper"
    # the text, and the figure and table files that it reads: a plot may carry its coordinates in main.tex or
    # in a file of its own, so the sentences and the coordinates are searched in all of them together.  The text
    # is the main text and its Supplemental Material: a sentence or a table may stand in either
    sources = ["paper/main.tex", RECORD_FILE] + sorted(f for f in tree_files() if f.startswith(("paper/figs/", "paper/tables/"))
                                                       and f.endswith(".tex"))
    raw = ""
    for rel in sources:
        with open(P(rel), encoding="utf-8") as f:
            raw += f.read() + "\n"
    tex = squeeze(raw)
    rep.add(g, "paper/main.tex", "INFO", "SHA-256 %s; with %d figure and table files" % (sha256_file(P("paper/main.tex")), len(sources) - 2))
    # the process material is in the record of the audit, a text of its own
    with open(P(RECORD_FILE), encoding="utf-8") as f:
        RECORD[0] = squeeze(f.read())
    rep.add(g, RECORD_FILE, "INFO", "SHA-256 %s" % sha256_file(P(RECORD_FILE)))
    v = recompute(cert)

    def in_text(where, text):
        # a check named "record: ..." looks in the record of the audit (paper/supplement_record.tex), the others in
        # the paper and its figure and table files
        found = squeeze(text) in (RECORD[0] if where.startswith("record:") else tex)
        rep.add(g, where, found, "" if found else "expected in the %s: " % ("record" if where.startswith("record:") else "text") + text)

    for where, text in paper_statements(v):
        in_text(where, text)
    # tab:summary
    acc_small = min(s["n_faults"] for s in cert["certified_accurate_d13.json"]["sets"])
    rows = [
        "Fast & 9 & %s & 1 (all) & %d & -- & -- \\\\" % (mth(v["f9_singles"]), v["f9_singles_abnormal"]),
        "Fast & 9 & %s & 2--4 & %d & %d (%d) & 3 faults (%d sets) \\\\"
        % (mth(v["f9_candidates"]), v["f9_sets"], v["f9_some"], v["f9_both"], len(v["f9_three"])),
        "Fast & 11 & %d images & 3--4 & %d & %d (%d) & 4 faults (%d sets) \\\\" % (v["images"], v["f11"], v["f11"], v["f11"], v["f11"]),
        "Fast & 13 & %d images & 3--4 & %d & %d (%d) & 4 faults (%d set) \\\\" % (v["images"], v["f13"], v["f13"], v["f13"], v["f13"]),
        "Accurate & 13 & %d images & 3--4 & %d & -- & -- \\\\" % (v["images"], v["ses"][3]["certified_images"]["accurate_d13"]),
        "Accurate & 13 & %s & 1--6 & %s & %d (%d) of %s examined & %d faults (%d sets) \\\\"
        % (mth(v["a_candidates"]), mth(v["a_hits"]), v["a_sets"], v["a_sets"], mth(v["a_examined"]), acc_small,
           v["a_cert_by_weight"][acc_small]),
    ]
    for i, row in enumerate(rows):
        in_text("tab:summary, row %d" % (i + 1), row)
    images = [s for name in ("certified_fast_d11.json", "certified_fast_d13.json") for s in cert[name]["sets"]]
    rep.add(g, "tab:summary: the certified images have four faults and are certified at both p",
            all(s["n_faults"] == 4 and len(s["certified_at"]) == 2 for s in images))
    # tab:byweight
    bw, paths, cw = v["a_by_weight"], v["a_paths"], v["a_cert_by_weight"]
    for n in range(1, 7):
        k = str(n)
        fail = bw[k]["failing_sets"]
        if k in paths:
            hits, cand = paths[k]["failing_sets"], paths[k]["candidates"]
            pct = 100.0 * hits / cand
            tail = (" ($%.1f\\%%$)" % pct if pct < 10 else " ($%.0f\\%%$)" % pct) if hits else ""
            path_cells = "%s & %s%s" % (mth(cand), plain_or_math(hits), tail)
        else:
            path_cells = "-- & --"
        in_text("tab:byweight, weight %d" % n, "%d & %s & %s & %s & %s \\\\"
                % (n, mth(bw[k]["candidates"]), plain_or_math(fail), "--" if fail == 0 else str(cw[n]), path_cells))
    rep.add(g, "tab:byweight: the weights add up to the candidates and to the failing sets",
            sum(x["candidates"] for x in bw.values()) == v["a_candidates"]
            and sum(x["failing_sets"] for x in bw.values()) == v["a_hits"])
    # fig:sizes (weights of the smallest failing sets): the smallest recorded failures of PyMatching alone; the
    # certified sets of the figure, and fig:floor (read from paper/data/floor.csv), are
    # checked in check_paper_later
    with open(P("paper/data/pm_alone_failures.csv"), encoding="utf-8", newline="") as f:
        recorded = [(int(r["d"]), int(r["size"])) for r in csv.DictReader(f)]
    in_text("fig:sizes: smallest recorded failure of PyMatching alone", "coordinates {%s};" % " ".join(
        "(%d,%d)" % (d, min(n for dd, n in recorded if dd == d)) for d in sorted(set(d for d, _ in recorded))))
    rates = {}
    for b in ("X", "Z"):
        for pt in jload(RUNS["S3"] + "/work/session3/section4_results.json")["ler_information"]["per_basis"][b]["fit"]["points"]:
            rates[pt["p"]] = rates.get(pt["p"], 0.0) + pt["rate"]
    pts = ["(%s,%s)" % (short_e(p, 0), short_e(rates[p], 4 if rates[p] >= 1e-2 else 3)) for p in sorted(rates)]
    in_text("fig:floor: sampled rates of PyMatching alone (X and Z added)", " ".join(pts))
    with open(P("paper/data/tab_three.csv"), encoding="utf-8", newline="") as f:
        in_table = sorted(set(r["set"] for r in csv.DictReader(f)))
    rep.add(g, "tab:three lists the %d three-fault sets of the data" % len(v["f9_three"]),
            sorted(s["label"] for s in v["f9_three"]) == in_table, ", ".join(in_table))
    check_paper_later(rep, raw, tex, v, cert)
    check_paper_pairs(rep, raw, tex, v, cert)
    check_paper_mechanism(rep, raw, tex, v, cert)
    check_paper_traced(rep, raw, tex, v, cert)
    check_paper_traced_more(rep, raw, tex, v, cert)


def check_paper_scripts(rep):
    """The paper's own scripts, run on results/, must write the deposited files again, byte for byte."""
    g = "paper scripts"
    with tempfile.TemporaryDirectory() as tmp:
        # a scratch copy of the layout of paper/: every output lands at <tmp>/<its path in the deposit>
        paper, figs = os.path.join(tmp, "paper"), os.path.join(tmp, "paper", "figs")
        for d in (os.path.join(paper, "data"), os.path.join(paper, "tables"), figs):
            os.makedirs(d)
        numbers = ("numbers_for_text.md", "floor.csv", "pm_sampled.csv", "radius_ratios.csv", "pm_alone_failures.csv")
        runs = [("paper/data/make_numbers.py", [P("results"), paper, P("paper/figs")], ["paper/data/" + n for n in numbers]),
                ("paper/data/make_tab_three.py", [P("results"), paper, P("paper/figs")],
                 ["paper/data/tab_three.csv", "paper/tables/tab_three.tex"]),
                ("paper/figs/make_fig_case_data.py", [P("results"), figs],
                 ["paper/figs/" + n for n in ("fig_case_data.csv", "fig_case_params.tex", "fig_case_source.json")]),
                # the pairings drawn in Fig. fig:case, reshaped from the source file that the script above has just written
                ("paper/figs/make_fig_case3d_pairs.py", [figs], ["paper/figs/fig_case3d_pairs.csv"])]
        absent = large_absent()
        for script, args, outputs in runs:
            if script.endswith("make_numbers.py") and absent:
                # the only one of these scripts that reads the results of session 4
                for rel in outputs:
                    rep.add(g, "%s is regenerated byte for byte" % rel, "SKIP",
                            "%s needs the %d large result files that are not unpacked" % (script, len(absent)))
                continue
            r = subprocess.run([sys.executable, "-I", "-B", P(script)] + args, capture_output=True, text=True)
            rep.add(g, "%s ran" % script, r.returncode == 0, (r.stderr or "").strip()[-300:])
            for rel in outputs:
                new = os.path.join(tmp, *rel.split("/"))
                same = os.path.isfile(new) and read_bytes(new) == read_bytes(P(rel))
                if not same and rel in NOTES_APPENDED_BY_HAND and os.path.isfile(new):
                    # the deposited file is the script's output followed by a dated note written by hand: the
                    # script's part is compared byte for byte, and the note is printed
                    mine, dep = read_bytes(new), read_bytes(P(rel))
                    note = dep[len(mine):].decode("utf-8", errors="replace")
                    rep.add(g, "%s is regenerated byte for byte, apart from a note appended by hand at its end" % rel,
                            dep.startswith(mine) and NOTES_APPENDED_BY_HAND[rel] in note,
                            "%d lines appended: %s" % (note.count("\n"), squeeze(note).strip()[:160]))
                    continue
                rep.add(g, "%s is regenerated byte for byte" % rel, same)


def check_study(rep, account_name=None):
    """The part of the deposit that holds the registered fine-tuning study (retraining/): the checks of
    verify/verify_study.py against its registration, one row each.  A copy that holds the audit part alone has no
    such folder; the row then says so."""
    g = "fine-tuning study"
    if not os.path.isdir(P("retraining")):
        rep.add(g, "retraining/ is not in this folder", "SKIP", "verify/verify_study.py has nothing to check here")
        return
    spec = importlib.util.spec_from_file_location("verify_study", P("verify/verify_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    buf, old = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        try:
            mod.main([ROOT] + (["--account-name", account_name] if account_name else []))
        except Exception as e:                       # a table of the study part is missing or cannot be read
            print("FAIL  verify/verify_study.py stopped  [%s: %s]" % (type(e).__name__, e))
    finally:
        sys.stdout = old
    n = 0
    for line in buf.getvalue().splitlines():
        word, _sep, text = line.partition("  ")
        if word in ("PASS", "FAIL", "INFO"):
            n += word != "INFO"
            rep.add(g, text.strip(), True if word == "PASS" else (False if word == "FAIL" else "INFO"))
    if n == 0:
        rep.add(g, "verify/verify_study.py reported no check", False)


def level0(args):
    rep = Report(0)
    check_manifests(rep)
    check_exclusions(rep)
    check_rules_and_code(rep)
    check_results(rep)
    check_document_counts(rep)
    if args.skip_rebuild:
        rep.add("data from results", "tools/build_data.py --check", "SKIP", "--skip-rebuild")
    else:
        check_rebuild(rep)
    cert = load_certified()
    check_data(rep, cert)
    check_paper(rep, cert)
    if args.skip_paper_scripts:
        rep.add("paper scripts", "the paper's scripts", "SKIP", "--skip-paper-scripts")
    else:
        check_paper_scripts(rep)
    check_study(rep, ACCOUNT_NAME[0])
    return rep.finish(args.report or P("verify/reports/level0_report.json"))


# ---------------------------------------------------------------------------------------------------------
# levels 1 and 2: what they share
# ---------------------------------------------------------------------------------------------------------

def import_packages(rep, names):
    """Import the named packages and record their versions.  False if one is missing (the level cannot run)."""
    for name in names:
        try:
            mod = __import__(name)
        except Exception as exc:
            print("LEVEL %d CANNOT RUN: the package %s cannot be imported (%s: %s)" % (rep.level, name, type(exc).__name__, exc))
            return False
        version = str(getattr(mod, "__version__", None) or (mod.version() if name == "gmpy2" else "unknown"))
        rep.packages[name] = version
        same = version == PACKAGES[name]
        rep.add("environment", "%s %s" % (name, version), True if same else "INFO",
                "" if same else "the sessions used %s" % PACKAGES[name])
    return True


def selected_files(args, stages=False):
    """The certified files of the selected models; with stages=True (level 1) also those of stages 4 to 6, or, with
    --only-stages, those only."""
    names = CERTIFIED_FILES + STAGE_FILES if stages else CERTIFIED_FILES
    if stages and getattr(args, "only_stages", False):
        names = STAGE_FILES
    return [name for name in names if not args.only_model or name.startswith("certified_%s_" % args.only_model)]


def tag_of(name):
    return name[len("certified_"):-len(".json")]


# ---------------------------------------------------------------------------------------------------------
# LEVEL 1: circuits, syndromes and the exact-weight certificate (numpy, stim, pymatching)
# ---------------------------------------------------------------------------------------------------------

def check_mean_number_of_faults(rep, circuit, cert):
    """The mean number of faults per shot that the appendix on the floor gives for the circuit of the Fast model at
    d = 9: the sum of the probabilities of the mechanisms, recomputed here from the circuit, in each basis."""
    g = "paper"
    head = cert["certified_fast_d9.json"]
    tex = ""
    for rel in ("paper/main.tex", RECORD_FILE):      # the appendix on the floor may stand in the Supplemental Material
        with open(P(rel), encoding="utf-8") as f:
            tex += squeeze(f.read()) + " "
    total = dict((p, [float(circuit.mechanisms_from_dem(circuit.dem_plain(
        circuit.build_circuit(head["distance"], head["rounds"], basis, p=p))).prob.sum()) for basis in "XZ"])
        for p in (1e-5, 0.003, 0.006))
    rates = sorted(s / p for p in total for s in total[p])
    faults = sorted(int(round(s)) for s in total[0.003])
    rep.add(g, "floor: the mean number of faults per shot at d = 9, the sum of the probabilities of the mechanisms of the circuit",
            sci(rates[0], 2) == sci(rates[-1], 2) and faults[0] == faults[-1] and faults[0] in MORE_WORDS,
            "%.2f and %.2f at p = 0.003; divided by p, %.0f to %.0f between p = 1e-5 and 0.006"
            % (total[0.003][0], total[0.003][1], rates[0], rates[-1]))
    text = "which is about $%s\\,p$: some %s faults at $p=0.003$." % (sci(rates[0], 2), MORE_WORDS.get(faults[0], "?"))
    found = squeeze(text) in tex
    rep.add(g, "app:floor: the mean number of faults per shot", found, "" if found else "expected in the text: " + text)


def level1(args):
    rep = Report(1)
    if not import_packages(rep, ("numpy", "stim", "pymatching")):
        return 2
    import numpy as np
    sys.path.insert(0, P("src"))
    import circuit
    import exact_matching
    import pipeline
    if args.sample_accurate:
        print("note: --sample-accurate applies to level 2; level 1 covers every certified set")
    cert = load_certified()
    check_mean_number_of_faults(rep, circuit, cert)
    worst = 0.0
    for name in selected_files(args, stages=True):
        head, sets = cert[name], cert[name]["sets"]
        d, T = head["distance"], head["rounds"]
        max_events = head.get("max_events_of_the_exact_weight_certificate")       # 24 in session 4; None = the default, 20
        for basis in ("X", "Z"):
            mine = [s for s in sets if s["basis"] == basis]
            if not mine:
                continue
            tag = "%s, basis %s" % (tag_of(name), basis)
            reference = circuit.build_circuit(d, T, basis, p=0.006)               # the mechanism index is that of p = 0.006
            mechs = circuit.mechanisms_from_dem(circuit.dem_plain(reference))
            mechs.assert_unique()
            if d in MODEL_SIZES:
                rep.add("circuit", "%s: %d detectors, %d mechanisms" % (tag, reference.num_detectors, mechs.n),
                        (reference.num_detectors, mechs.n) == (MODEL_SIZES[d][0], MODEL_SIZES[d][1][basis]),
                        "paper: %d and %d" % (MODEL_SIZES[d][0], MODEL_SIZES[d][1][basis]))
            else:
                rep.add("circuit", "%s: %d detectors, %d mechanisms" % (tag, reference.num_detectors, mechs.n), "INFO",
                        "the paper gives no size at d = %d" % d)
            entries, vectors = {}, {}
            for s in mine:
                dets, obs = circuit.symptom_xor(mechs, s["members"])
                dets, obs = np.asarray(dets, dtype=np.uint8), int(obs[0])
                vectors[s["label"]] = (dets, obs)
                stored_members = [x for x in (s["member_faults"] or []) if x and x.get("detectors") is not None]
                entries[s["label"]] = {
                    "file": name, "label": s["label"], "basis": basis, "members": s["members"],
                    "syndrome_equal": np.flatnonzero(dets).tolist() == s["syndrome"],
                    "logical_flip_equal": obs == s["logical_flip"],
                    "member_detectors_equal": (all(list(mechs.dets[x["index"]]) == x["detectors"] for x in stored_members)
                                               if stored_members else None),
                    "per_p": {}}
            if args.fault_injection:
                try:
                    n = circuit.verify_two_paths(reference, mechs, [s["members"] for s in mine])
                    rep.add("syndrome", "%s: the same syndromes by inserting the faults in the circuit (%d sets)" % (tag, n), True)
                except AssertionError as exc:
                    rep.add("syndrome", "%s: the same syndromes by inserting the faults in the circuit" % tag, False, str(exc)[:300])
            for p in PS:
                todo = [s for s in mine if p in s["certified_at"]]
                if not todo:
                    continue
                circ = reference if p == "0.006" else circuit.build_circuit(d, T, basis, p=float(p))
                oracle = exact_matching.MatchingOracle.from_circuit(circ, max_events=max_events)
                rep.add("exact weights", "%s, p = %s: the bound of the weight discretisation comes from PyMatching's source" % (tag, p),
                        bool(oracle.derived_delta), oracle.discretisation["delta_source"])
                for s in todo:
                    dets, obs = vectors[s["label"]]
                    residual = np.zeros(reference.num_detectors, dtype=np.uint8)
                    residual[s["residual"]] = 1
                    got = exact_matching.r44_verdict(oracle, dets, obs, s["predecoder_frame"], residual)
                    stored = s["per_p"][p]["exact_weights"]
                    e = {"holds": got["holds"], "stored_holds": stored["holds"], "verdict_equal": got["holds"] is stored["holds"]}
                    if got.get("decided"):
                        pairs = [(got["W_s_right"], stored["raw"]["W_right"]), (got["W_s_wrong"], stored["raw"]["W_wrong"]),
                                 (got["W_sp_right"], stored["residual"]["W_right"]), (got["W_sp_wrong"], stored["residual"]["W_wrong"])]
                        dev = max(rel_diff(float(a), float(b)) for a, b in pairs)
                        worst = max(worst, dev)
                        alone = int(pipeline.pm_decode(oracle.matcher, dets[None, :])[0])
                        after = int(pipeline.pm_decode(oracle.matcher, residual[None, :])[0]) ^ s["predecoder_frame"]
                        e.update({"largest_relative_difference_of_the_four_class_weights": dev,
                                  "class_weights_equal_to_1e-9": dev <= REL_TOL,
                                  "classes_equal": (got["right_class_s"], got["right_class_sp"])
                                  == (stored["raw"]["right_class"], stored["residual"]["right_class"]),
                                  "pymatching_alone_right_and_pipeline_wrong": alone == obs and after != obs})
                    else:
                        e["reason"] = got.get("reason")
                    entries[s["label"]]["per_p"][p] = e
                oracle.clear_cache()
            n_bad = 0
            for s in mine:
                e = entries[s["label"]]
                ok = (e["syndrome_equal"] and e["logical_flip_equal"] and e["member_detectors_equal"] is not False
                      and sorted(e["per_p"]) == s["certified_at"]
                      and all(x["verdict_equal"] and x.get("class_weights_equal_to_1e-9") and x.get("classes_equal")
                              and x.get("pymatching_alone_right_and_pipeline_wrong") for x in e["per_p"].values()))
                n_bad += 0 if rep.add_set(e, ok) else 1
            rep.add("sets", "%s: syndrome, logical flip and exact-weight certificate of %d sets equal the stored ones" % (tag, len(mine)),
                    n_bad == 0, "%d sets differ" % n_bad if n_bad else "")
    rep.add("exact weights", "largest relative difference of a class weight", "INFO", "%.3g (tolerance %.0e)" % (worst, REL_TOL))
    return rep.finish(args.report or P("verify/reports/level1_report.json"))


# ---------------------------------------------------------------------------------------------------------
# LEVEL 2: the network's decisions and the interval certificate (weights, numpy, gmpy2)
# ---------------------------------------------------------------------------------------------------------

def find_weights(args, models):
    """{model: path} for the weight files of the selected models; exit code 2 if one is missing or is another file."""
    found = {}
    for key in models:
        name, size, digest = WEIGHTS[key]
        path = getattr(args, "weights_" + key) or (os.path.join(args.weights_dir, name) if args.weights_dir else None)
        if not path or not os.path.isfile(path):
            print("LEVEL 2 CANNOT RUN: the %s weight file was not found." % key)
            print("  expected: %s (%d bytes, SHA-256 %s)" % (name, size, digest))
            print("  download it yourself from Hugging Face under NVIDIA's licence (docs/REPRODUCE.md) and pass --weights-%s <file>" % key)
            sys.exit(2)
        got = sha256_file(path)
        if got != digest or os.path.getsize(path) != size:
            print("LEVEL 2 REFUSES TO RUN: %s is not the audited file." % os.path.basename(path))
            print("  SHA-256 found   : %s (%d bytes)" % (got, os.path.getsize(path)))
            print("  SHA-256 expected: %s (%d bytes)" % (digest, size))
            sys.exit(2)
        found[key] = path
    return found


def level2_worker(spec):
    """One process: the sets of one data file at the given positions.  Writes its results as JSON."""
    import numpy as np
    DATA_DIR[0] = spec["data"]
    sys.path.insert(0, P("src"))
    import certify_interval as ci
    import encode
    import model
    import pipeline
    head = dload(spec["file"])
    key, d, T = head["model"], head["distance"], head["rounds"]
    net = model.load_net(spec["weights"], require_release_shape=True, expect_sha256=WEIGHTS[key][2])
    ci.register(key, net)
    backend = ci.rigorous_backend("gmpy2")                       # MPFR with directed rounding; no fallback here
    try:
        import scan_weight1                                      # the function that wrote the stored text of the proposals
        describe = scan_weight1._decision_text
    except Exception:
        describe = None
    ndet = 2 * T * ((d * d - 1) // 2)
    out = []
    passes = {"double_precision": 0, "interval": 0}             # forward passes of the copy, counted as they are made
    for position in spec["positions"]:
        s = head["sets"][position]
        dets = np.zeros((1, ndet), dtype=np.uint8)
        dets[0, s["syndrome"]] = 1
        passes["double_precision"] += 1
        o = pipeline.run_network(net, dets, d, T, s["basis"], mode="f64", keep_logits=1)
        logits = o["logits"][0]
        dec = pipeline.threshold(logits)
        x = encode.encode(dets, d, T, s["basis"])[0]
        passes["interval"] += 1
        holds, n_unc, ratio, det = ci.certify(key, x, dec, basis=s["basis"], logits_fp64=logits, max_listed=10, rigorous=backend)
        text = None
        if describe is not None and s.get("accepted_proposals") is not None:
            try:
                text = list(describe(dec.reshape(-1), d, T, s["basis"]))
            except Exception:
                text = None
        out.append({"position": int(position), "label": s["label"],
                    "residual": np.flatnonzero(o["residual"][0]).tolist(), "predecoder_frame": int(o["pre_L"][0]),
                    "accepted_proposals": int(o["n_dec_on"][0]), "accepted_proposals_text": text,
                    "decision_margin": float(o["margin_dec"][0]), "holds": bool(holds), "n_uncertain": int(n_unc),
                    "min_ratio": float(ratio), "min_gap": det.get("min_gap"), "max_radius": det.get("max_radius"),
                    "n_positive": det.get("n_certified_positive"), "n_negative": det.get("n_certified_negative"),
                    "f64_logits_inside": det.get("f64_logits_inside"),
                    "f64_logits_give_these_decisions": det.get("f64_logits_give_these_decisions")})
    with open(spec["out"], "w", encoding="utf-8") as f:
        json.dump({"backend": ci.backend_info(backend), "results": out, "passes": passes}, f)
    return 0


def level2(args):
    # --only-stages (added 2026-11-28, PLAN_VERIFICACION_NIVEL2.md): the sets of stages 4 to 6 only; without it the
    # selection is the earlier one, unchanged
    files = selected_files(args, stages=True) if args.only_stages else selected_files(args)
    cert = load_certified()
    if args.passes_left is not None:
        needed = 2 * sum(args.sample_accurate if (cert[name]["model"] == "accurate" and args.sample_accurate)
                         else len(cert[name]["sets"]) for name in files)
        if needed > args.passes_left:
            print("LEVEL 2 REFUSES TO RUN: the selection needs %d forward passes and %d are left under the cap"
                  % (needed, args.passes_left))
            return 2
        print("forward passes needed: %d (2 per set); left under the cap before the run: %d" % (needed, args.passes_left))
    weights = find_weights(args, sorted(set(cert[name]["model"] for name in files)))
    rep = Report(2)
    rep.extra["forward_passes"] = {"per_set": 2, "made": {}, "prior_left_under_the_cap": args.passes_left,
                                   "files": list(files)}
    for key in sorted(weights):
        rep.add("weights", "%s is the audited file" % WEIGHTS[key][0], True, "SHA-256 %s" % WEIGHTS[key][2])
    if not import_packages(rep, ("numpy", "stim", "pymatching", "gmpy2", "mpmath")):
        return 2
    import numpy as np
    worst_margin = worst_gap = 0.0
    flags = ["-I"] if sys.flags.isolated else []
    with tempfile.TemporaryDirectory() as tmp:
        for name in files:
            sets = cert[name]["sets"]
            positions = list(range(len(sets)))
            if cert[name]["model"] == "accurate" and args.sample_accurate:
                drawn = np.random.default_rng(args.seed).choice(len(sets), args.sample_accurate, replace=False)
                positions = sorted(int(i) for i in drawn)
                rep.extra["sample_of_the_accurate_model"] = {
                    "rule": "numpy.random.default_rng(seed).choice(M, N, replace=False) over the sets of %s in file order" % name,
                    "seed": args.seed, "M": len(sets), "N": args.sample_accurate, "drawn": [int(i) for i in drawn],
                    "labels": [sets[i]["label"] for i in positions]}
            tag = tag_of(name)
            results, backend, lost = {}, None, 0
            for start in range(0, len(positions), args.chunk):
                # a fresh process per chunk: the interval certificate keeps about 0.1 GB per set at d = 13
                spec = {"file": name, "positions": positions[start:start + args.chunk], "data": DATA_DIR[0],
                        "weights": weights[cert[name]["model"]], "out": os.path.join(tmp, "chunk.json")}
                if os.path.isfile(spec["out"]):
                    os.remove(spec["out"])
                r = subprocess.run([sys.executable] + flags + ["-B", os.path.abspath(__file__), "--level2-worker", json.dumps(spec)])
                if r.returncode != 0 or not os.path.isfile(spec["out"]):
                    lost += len(spec["positions"])
                    rep.add("interval", "%s: the process of positions %d to %d" % (tag, spec["positions"][0], spec["positions"][-1]),
                            False, "ended with code %d" % r.returncode)
                    continue
                with open(spec["out"], encoding="utf-8") as f:
                    chunk = json.load(f)
                backend = chunk["backend"]
                results.update((x["position"], x) for x in chunk["results"])
                made = rep.extra["forward_passes"]["made"].setdefault(name, {"double_precision": 0, "interval": 0})
                for k, n in (chunk.get("passes") or {}).items():
                    made[k] = made.get(k, 0) + n
                print("    %s: %d of %d sets done" % (tag, len(results), len(positions)))
                sys.stdout.flush()
            if backend:
                rep.packages["mpfr (through gmpy2)"] = backend["mpfr_version"]
                rep.add("interval", "%s: tanh enclosed by %s %s (%s), correctly rounded" % (tag, backend["name"], backend["version"], backend["mpfr_version"]),
                        backend["name"] == "gmpy2" and backend["exact_rounding"] is True)
            n_bad = 0
            for position in positions:
                s, x = sets[position], results.get(position)
                e = {"file": name, "label": s["label"], "basis": s["basis"], "position_in_the_file": position}
                if x is None:
                    e["not_computed"] = True
                    n_bad += 0 if rep.add_set(e, False) else 1
                    continue
                ic = s["interval_certificate"]
                dm = rel_diff(x["decision_margin"], s["decision_margin"])
                dg = rel_diff(x["min_gap"], ic["min_gap"]) if x["min_gap"] is not None else float("inf")
                worst_margin, worst_gap = max(worst_margin, dm), max(worst_gap, dg)
                e.update({"residual_equal": x["residual"] == s["residual"],
                          "logical_frame_equal": x["predecoder_frame"] == s["predecoder_frame"],
                          "accepted_proposals": x["accepted_proposals"],
                          "number_of_accepted_proposals_equal": x["accepted_proposals"] == ic["n_positive"] == x["n_positive"],
                          "text_of_accepted_proposals_equal": (None if x["accepted_proposals_text"] is None
                                                               else x["accepted_proposals_text"] == s["accepted_proposals"]),
                          "smallest_abs_logit": x["decision_margin"], "stored_smallest_abs_logit": s["decision_margin"],
                          "smallest_abs_logit_relative_difference": dm, "smallest_abs_logit_equal_to_1e-9": dm <= REL_TOL,
                          "holds": x["holds"], "stored_holds": ic["holds"], "holds_equal": x["holds"] is ic["holds"],
                          "decisions_all_certified": x["n_uncertain"] == 0 and x["n_positive"] + x["n_negative"] == ic["n_decisions"],
                          "double_precision_logits_inside_the_enclosure": x["f64_logits_inside"] is True
                          and x["f64_logits_give_these_decisions"] is True,
                          "certified_margin": x["min_gap"], "certified_margin_relative_difference": dg,
                          "smallest_ratio_centre_over_radius": x["min_ratio"]})
                ok = (e["residual_equal"] and e["logical_frame_equal"] and e["number_of_accepted_proposals_equal"]
                      and e["text_of_accepted_proposals_equal"] is not False and e["smallest_abs_logit_equal_to_1e-9"]
                      and e["holds_equal"] and e["holds"] and e["decisions_all_certified"]
                      and e["double_precision_logits_inside_the_enclosure"])
                n_bad += 0 if rep.add_set(e, bool(ok)) else 1
            rep.add("sets", "%s: decisions, residual, logical frame, margin and interval certificate of %d sets equal the stored ones"
                    % (tag, len(positions)), n_bad == 0 and lost == 0, "%d sets differ or were not computed" % n_bad if n_bad else "")
    rep.add("decisions", "largest relative difference of the smallest |logit|", "INFO", "%.3g (tolerance %.0e)" % (worst_margin, REL_TOL))
    rep.add("interval", "largest relative difference of the certified margin (not a pass criterion)", "INFO", "%.3g" % worst_gap)
    # a process that died may have made passes that it could not report: they are not in this count
    total = sum(n for m in rep.extra["forward_passes"]["made"].values() for n in m.values())
    rep.extra["forward_passes"]["total_made_and_reported"] = total
    rep.add("passes", "forward passes of the copy made by this run (counted as they were made)", "INFO",
            "%d: %s" % (total, json.dumps(rep.extra["forward_passes"]["made"], sort_keys=True)))
    return rep.finish(args.report or P("verify/reports/level2_report.json"))


# ---------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Checks the deposit at three levels (see the head of this file).")
    ap.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--data", metavar="DIR", help="the folder of the data files (default: the data/ folder of this deposit)")
    ap.add_argument("--weights-fast", metavar="PATH", help="level 2: the weight file of the Fast model")
    ap.add_argument("--weights-accurate", metavar="PATH", help="level 2: the weight file of the Accurate model")
    ap.add_argument("--weights-dir", metavar="DIR", help="level 2: a folder with the weight files under their published names")
    ap.add_argument("--only-model", choices=("fast", "accurate"), help="levels 1-2: only the certified sets of this model")
    ap.add_argument("--only-stages", action="store_true",
                    help="levels 1-2: only the sets of stages 4 to 6 (d = 13 search, d = 17, d = 21)")
    ap.add_argument("--passes-left", type=int, metavar="N",
                    help="level 2: refuse to run if the selection needs more than N forward passes (2 per set)")
    ap.add_argument("--sample-accurate", type=int, metavar="N", default=0,
                    help="level 2: N certified sets of the Accurate model, drawn with --seed")
    ap.add_argument("--seed", type=int, metavar="S", help="level 2: the seed of --sample-accurate")
    ap.add_argument("--report", metavar="REPORT.json", help="where to write the JSON report")
    ap.add_argument("--chunk", type=int, default=25, help="level 2: sets per process (default 25)")
    ap.add_argument("--fault-injection", action="store_true",
                    help="level 1: also insert the faults in the noiseless circuit and compare the detection events")
    ap.add_argument("--skip-rebuild", action="store_true", help="level 0: do not rebuild the data from results/")
    ap.add_argument("--account-name", metavar="NAME",
                    help="level 0: the Kaggle account name that the deposit writes %s (it is not in the deposit); the files "
                         "changed by that rule alone are then compared byte for byte with their stored SHA-256" % ACCOUNT_TOKEN)
    ap.add_argument("--skip-paper-scripts", action="store_true", help="level 0: do not run the paper's scripts")
    ap.add_argument("--level2-worker", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if sys.version_info < (3, 11):
        print("CANNOT RUN: Python 3.11 or later is needed (this is %s)" % sys.version.split()[0])
        return 2
    if args.level2_worker:
        return level2_worker(json.loads(args.level2_worker))
    if args.account_name:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", args.account_name) or args.account_name.upper() == ACCOUNT_TOKEN:
            print("CANNOT RUN: --account-name is not an account name")
            return 2
        ACCOUNT_NAME[0] = args.account_name
    if args.data:
        DATA_DIR[0] = os.path.abspath(args.data)
    if not os.path.isdir(DATA_DIR[0]):
        print("CANNOT RUN: the data folder %s does not exist" % DATA_DIR[0])
        return 2
    if args.sample_accurate:
        if args.seed is None or args.sample_accurate < 0 or args.chunk < 1:
            print("CANNOT RUN: --sample-accurate N needs --seed S")
            return 2
        if args.level == 2 and args.only_model == "fast":
            print("note: --sample-accurate has no effect with --only-model fast (every set of the Fast model is taken)")
        m_sets = len(dload("certified_accurate_d13.json")["sets"])
        if args.sample_accurate > m_sets:
            print("CANNOT RUN: --sample-accurate %d is more than the %d certified sets" % (args.sample_accurate, m_sets))
            return 2
    return {0: level0, 1: level1, 2: level2}[args.level](args)


if __name__ == "__main__":
    sys.exit(main())
