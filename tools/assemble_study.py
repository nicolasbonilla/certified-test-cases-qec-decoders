#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
assemble_study.py -- the part of the deposit that holds the registered fine-tuning study: OUT/retraining/.

    python -I -B tools/assemble_study.py SRC OUT --account-name NAME --private-words FILE
                      plan only: reads, hashes, writes nothing
    ... --write       writes OUT/retraining/ (which must not exist)
    ... --results     also the evaluation outputs; refused unless SRC/orchestrator/UNBLINDED.txt exists
    ... --release DIR the audit part of the deposit (default SRC/release), for registered files that are already in it

SRC is the working folder of the project, OUT the folder that receives retraining/.  Nothing in SRC is changed.

What it gathers (an explicit list; no folder is copied because it is there)
  registration/   the three files uploaded to the registration (PREREGISTRATION.md, MANIFEST.sha256,
                  EXPECTED_HASHES.json), the log of deviations and the decisions written before unblinding
  registered/     every file named by the registered MANIFEST.sha256 (its four group listings expanded), at its
                  registered path.  A file that the audit part already holds (registered path release/... or
                  kaggle/resultados/...) is not copied again: REGISTERED_FILES.tsv gives its place.  The digest of
                  every source is compared with the registered one first; a working copy changed since the
                  registration is taken from the frozen copies kept with the registration instead.
  records/        the run ledgers, the price list and settings in use, and for every training run its logs and
                  records.  Weight files are never copied: NOT_DEPOSITED.tsv lists them with size and SHA-256.
  programs/       the unregistered tools that dispatched, collected and merged (they produce no result)
  results/        with --results: the evaluation outputs named by paper/retraining/inputs.json, the tables and the
                  record of when the results were opened (orchestrator/UNBLINDED.txt)

Rules applied to every text file (the stored bytes are never changed in SRC)
  L1  a path of the author's machine is written <working folder> (the project folder) or <home> (anything else
      under the user's folder)
  K1  the name of the author's Kaggle account is written KAGGLE_ACCOUNT (same rule as the audit part; the name is
      given on the command line and is written in no file)
  K2  the name of another Kaggle account under which notebooks of the study ran is written OTHER_KAGGLE_ACCOUNT (the
      names are the 'account:' lines of the private list, and are written in no file of the deposit)
  M1  in the records only (ledgers and logs, which keep what the tools printed): an e-mail address is written
      <e-mail address>; addresses of service accounts and no-reply addresses stay.  Anywhere else an e-mail address
      is a PROBLEM.
FILTERED_FILES.tsv lists each changed file with the SHA-256 of the stored and of the deposited file.  For a
registered file the stored digest is the registered one, so the registration stays checkable (verify/verify.py).

Refusals (each is a PROBLEM; with any PROBLEM nothing is written): a registered file with no source of the
registered digest; a file name that looks like a credential; a weight file in the list; an archive (an archive
whose files all lie next to it is left out and named in NOT_DEPOSITED.tsv); after the rules, any text
that still holds the account name, a path of the machine, an e-mail address, a billing-account identifier, or
a word of the private list; a sealed evaluation output without --results; a file above 95 MB.  The private list
(--private-words FILE: one regular expression per line) is kept outside the deposit, as the account name is, and
the tool refuses a list that lies inside SRC/release or OUT.
It prints counts, paths and digests only, never the content of a file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble_release as AR  # noqa: E402  (rule K1, sha256_file)

PART = "retraining"
REG_DIR = "osf_registration/2026-12-05_preregistration"
UPLOADED = "osf_registration/PARA_SUBIR"
REGISTERED_NOTE = "osf_registration/REGISTERED.txt"            # line 1: address, line 2: SHA-256 of MANIFEST.sha256
FROZEN_COPIES = ["osf_registration/2026-12-04_addendum3/files"]   # copies kept with the registration
REGISTRATION_DOCS = ["osf_registration/DEVIATIONS_LOG.md", "osf_registration/ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md"]
RECORD_FILES = ["orchestrator/ledger.jsonl", "orchestrator/eval_ledger.jsonl", "gcp_kit/ledger.csv",
                "gcp_kit/prices.json", "orchestrator/tools/more_zones.json",
                "orchestrator/tools/study_settings_more_zones.env"]
RUN_FOLDERS = re.compile(r"^(?:smoke-)?train-[a-z0-9_-]+$")     # training runs, and the two smoke tests of the kit
RECORD_FOLDERS = ["runs/e2_conc_probe"]                          # the probe behind "two lists at once" (no result)
PROGRAMS = ["orchestrator/tools/" + n for n in (
    "account2.py", "test_account2.py", "assemble_inputs.py", "auto_dispatch.py", "close_unlaunched_push.py", "eval_loop.py", "eval_queue.py",
    "eval_runner.py", "kaggle_eval.py", "merge_e1_parts.py", "merge_e2_a0.py", "more_zones.py", "preemption_note.py",
    "push_e2_a0.py", "resume_after_pilot.py", "run_with_capacity_retry.py", "study_watchdog.py", "wiseft_queue.py",
    "test_assemble_inputs.py", "test_auto_dispatch.py", "test_eval_queue.py", "test_more_zones.py")] + [
    "paper/retraining/make_retraining_tables.py", "paper/retraining/test_make_retraining_tables.py",
    "paper/retraining/deviations_rows.json",                   # the generator's input for the table of deviations
    # written after the registration (each is named in the log of deviations or in the paper's Methods)
    "eval_programs_extra/README.md", "eval_programs_extra/certify_new_failures.py", "eval_programs_extra/e1_a0w.py",
    "eval_programs_extra/explore_after_unblinding.py",
    "paper/retraining/certify_new_driver.py", "paper/retraining/make_supp_per_seed.py",
    "paper/retraining/make_explore_tables.py", "paper/retraining/e6_coordinates_2025.py",
    "paper/retraining/e6_mapping_check.py", "paper/retraining/e6_mapping_diagnosis.py",
    "orchestrator/work/pairs/pairs_tool.py", "orchestrator/work/pairs/pairs_conductor.py",
    "kaggle/notebook_pairs_d9_model/build_pairs_model.py",
    "kaggle/notebook_e2_a0/e2_a0_kaggle.py", "kaggle/notebook_e2_a0/DESIGN.md",
    "kaggle/notebook_e1_a0w/e1_a0w_kaggle.py", "kaggle/notebook_e1_a0w/build_notebook.py",
    "kaggle/notebook_e1_a0w/notebook_template.py",
    "orchestrator/work/results_day/results_day.sh"]
RESULT_FOLDERS = ["runs/e2_a0", "runs/e2_model", "runs/kaggle_eval", "runs/pilot_e1", "runs/wiseft", "runs/e2_final",
                  "runs/e1_a0w", "runs/certify_new", "runs/e6", "runs/explore", "runs/pairs_d9_model",
                  "paper/retraining/tables", "paper/retraining/data"]
RESULT_FILES = ["paper/retraining/inputs.json",    # first: inputs_are_deposited() reads it
                "orchestrator/UNBLINDED.txt",      # the record of when the results were opened
                "orchestrator/F_CHOSEN.json"]      # the pilot's outcome and the fraction f chosen by the registered rule

SEALED = "SEALED_DO_NOT_OPEN"
WEIGHT_EXT = {".pt", ".pth", ".safetensors", ".ckpt", ".onnx", ".bin", ".engine"}
ARCHIVE_EXT = {".gz", ".tgz", ".tar", ".zip", ".7z"}      # the rules do not read inside an archive
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", ".stage"}
SKIP_EXT = {".pyc"}
MAX_BYTES = 95 * 1000 * 1000
RX_CREDENTIAL = re.compile(r"(?i)api[-_]?key|token|credential|secret|\.pem$|kaggle\.json$|config\.env$")

SEP = rb"[\\/]+"
RX_L1 = [(re.compile(rb"(?i)(?:[a-z]:" + SEP + rb"|/[a-z]/)users" + SEP + rb"[^\\/\s\"']+" + SEP + rb"downloads" + SEP
                     + rb"proyecto_sqd_ml" + SEP + rb"quantum_for_ai" + SEP + rb"l_decoder_audit"), b"<working folder>"),
         (re.compile(rb"(?i)(?:[a-z]:" + SEP + rb"|/[a-z]/)users" + SEP + rb"[^\\/\s\"']+"), b"<home>")]
RX_PATH_LEFT = re.compile(rb"(?i)[a-z]:" + SEP + rb"users\b|/[a-z]/users/|\bproyecto_sqd_ml\b")
RX_MAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|edu|de|co|io|ai|gov)\b")
RX_MAIL_OK = re.compile(rb"(?i)gserviceaccount\.com|noreply|@example\.")
RX_BILLING = re.compile(rb"\b[0-9A-F]{6}-[0-9A-F]{6}-[0-9A-F]{6}\b")
MAIL_TOKEN = b"<e-mail address>"
OTHER_TOKEN = b"OTHER_KAGGLE_ACCOUNT"

HEAD_REGISTERED = ("registered path", "place in this deposit", "registered sha256", "sha256 of the deposited file",
                   "rule", "source")
HEAD_FILTERED = ("path (in this deposit)", "sha256 of the stored file", "sha256 of the deposited file",
                 "lines changed", "rule")
HEAD_NOT = ("path (in the working folder)", "bytes", "sha256", "why it is not deposited")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def archive_is_loose(path):
    """True if every file of a .tar.gz also lies, under its name, next to the archive."""
    with tarfile.open(path) as t:
        names = [m.name for m in t.getmembers() if m.isfile()]
    top = os.path.dirname(path)
    return bool(names) and all(os.path.isfile(os.path.join(top, *os.path.normpath(n).split(os.sep))) for n in names)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_private_words(path):
    """The private list (--private-words FILE): one regular expression per line, case ignored.  A plain line is
    refused in every deposited text; 'allow: RX' is a form removed from a line before that test; 'look: RX' is not
    refused, the files that hold it are only named; 'account: NAME' is a name that rule K2 replaces, and is refused
    wherever it is left.  Returns (refused, allowed, look), each a pattern or None."""
    kinds = {"refuse": [], "allow": [], "look": []}
    for line in read_bytes(path).decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        kind = "refuse"
        if line.startswith("account:"):
            line = re.escape(line[len("account:"):].strip())
        for k in ("allow", "look"):
            if line.startswith(k + ":"):
                kind, line = k, line[len(k) + 1:].strip()
        kinds[kind].append(line)
    if not kinds["refuse"]:
        raise RuntimeError("the private list holds no word")

    def join(xs):
        return re.compile(("(?i)" + "|".join("(?:%s)" % x for x in xs)).encode("utf-8")) if xs else None
    return join(kinds["refuse"]), join(kinds["allow"]), join(kinds["look"])


def read_other_accounts(path):
    """The names that rule K2 replaces: the 'account:' lines of the private list, the longest first."""
    names = [line.strip()[len("account:"):].strip() for line in read_bytes(path).decode("utf-8").splitlines()
             if line.strip().startswith("account:")]
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", n) for n in names):
        raise RuntimeError("an 'account:' line of the private list does not hold one account name")
    return sorted(names, key=len, reverse=True)


def is_text(raw):
    return b"\0" not in raw[:8192]


def rule_l1(raw):
    """(new bytes, lines changed)."""
    out, n = [], 0
    for line in raw.split(b"\n"):
        new = line
        for rx, repl in RX_L1:
            new = rx.sub(repl, new)
        n += new != line
        out.append(new)
    return (b"\n".join(out), n) if n else (raw, 0)


def rule_m1(raw):
    """(new bytes, places changed): an e-mail address that a tool printed into a record."""
    n = [0]

    def one(m):
        if RX_MAIL_OK.search(m.group(0)):
            return m.group(0)
        n[0] += 1
        return MAIL_TOKEN
    new = RX_MAIL.sub(one, raw)
    return (new, n[0]) if n[0] else (raw, 0)


def rule_k2(raw, others):
    """(new bytes, places changed): the names of the other Kaggle accounts, in any capitals, as whole names."""
    n = 0
    for o in others:
        rx = re.compile(rb"(?i)(?<![A-Za-z0-9_])" + re.escape(o.encode("ascii")) + rb"(?![A-Za-z0-9_])")
        raw, k = rx.subn(OTHER_TOKEN, raw)
        n += k
    return raw, n


def apply_rules(raw, name, mail=False, others=()):
    """(deposited bytes, lines changed, rule or '').  Binary files are returned as they are.  mail: rule M1 too
    (records only).  others: the names that rule K2 replaces."""
    if not is_text(raw):
        return raw, 0, ""
    new, n1 = rule_l1(raw)
    new, n2, _fresh = AR.replace_account_name(new, name)
    new, n4 = rule_k2(new, others)
    new, n3 = rule_m1(new) if mail else (new, 0)
    rule = "+".join(r for r, n in (("L1", n1), ("K1", n2), ("K2", n4), ("M1", n3)) if n)
    lines = sum(1 for a, b in zip(raw.split(b"\n"), new.split(b"\n")) if a != b) if rule else 0
    return new, lines, rule


def leftovers(raw, name, words):
    """What the deposited bytes still hold that no public file may hold: [(what, number of places)].
    words = (refused, allowed, look) of read_private_words."""
    refused, allowed, _look = words
    out = []
    n = len(AR.account_pattern(name).findall(raw))
    if n:
        out.append(("the account name", n))
    if not is_text(raw):
        return out
    n = len(RX_PATH_LEFT.findall(raw))
    if n:
        out.append(("a path of the machine", n))
    n = sum(1 for m in RX_MAIL.finditer(raw) if not RX_MAIL_OK.search(m.group(0)))
    if n:
        out.append(("an e-mail address", n))
    n = len(RX_BILLING.findall(raw))
    if n:
        out.append(("the form of a billing-account identifier", n))
    lines = [i for i, line in enumerate(raw.split(b"\n"), 1)
             if refused.search(allowed.sub(b"", line) if allowed else line)]
    if lines:
        out.append(("a word of the private list, line(s) %s" % ", ".join(map(str, lines[:8]))
                    + (" ..." if len(lines) > 8 else ""), len(lines)))
    return out


def read_listing(path):
    """[(sha256, path, is a group listing)] of a registered listing."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#") or line.startswith("[NOT INCLUDED]"):
                continue
            m = re.match(r"^([0-9a-f]{64})  (.+?)(  \[group: \d+ files\])?$", line)
            if not m:
                raise RuntimeError("a line of %s is not understood: %s" % (path, line[:80]))
            rows.append((m.group(1), m.group(2), bool(m.group(3))))
    return rows


class Study(object):
    def __init__(self, src, out, name, private_words, release=None, results=False):
        self.src, self.out, self.name, self.results = src, out, name, results
        self.release = release or os.path.join(src, "release")
        if not private_words or not os.path.isfile(private_words):
            raise RuntimeError("--private-words FILE is needed (the private list, kept outside the deposit)")
        inside = os.path.abspath(private_words)
        for folder in (self.release, out):
            if os.path.commonpath([inside, os.path.abspath(folder)]) == os.path.abspath(folder):
                raise RuntimeError("the private list is inside %s: it must stay outside every deposit" % folder)
        self.words = read_private_words(private_words)
        self.others = read_other_accounts(private_words)
        self.items = []        # (group, source file, place under retraining/, registered digest or None)
        self.refs = []         # registered files already in the audit part: (registered path, place, digest)
        self.not_deposited = []
        self.problems = []
        self.notes = []
        self.by_eye = []
        AR.account_pattern(name)

    def s(self, rel):
        return os.path.join(self.src, *rel.split("/"))

    def problem(self, text):
        self.problems.append(text)

    def add(self, group, rel_src, place, registered=None, source_note=""):
        base = os.path.basename(rel_src)
        if RX_CREDENTIAL.search(base):
            return self.problem("%s: a file name that looks like a credential is in the list" % rel_src)
        if os.path.splitext(base)[1].lower() in WEIGHT_EXT:
            return self.problem("%s: a weight file is in the list" % rel_src)
        if os.path.splitext(base)[1].lower() in ARCHIVE_EXT:
            return self.problem("%s: an archive is in the list (the rules do not read inside it)" % rel_src)
        if SEALED in rel_src.split("/") and not self.results:
            return self.problem("%s: a sealed evaluation output needs --results" % rel_src)
        self.items.append((group, rel_src, place, registered, source_note))

    # ---- what is gathered
    def registration(self):
        note = read_bytes(self.s(REGISTERED_NOTE)).decode("utf-8").split()
        man = self.s(UPLOADED + "/MANIFEST.sha256")
        if len(note) < 2 or AR.sha256_file(man) != note[1]:
            self.problem("MANIFEST.sha256 does not have the digest written in %s" % REGISTERED_NOTE)
        if AR.sha256_file(man) != AR.sha256_file(self.s(REG_DIR + "/MANIFEST.sha256")):
            self.problem("the uploaded MANIFEST.sha256 and the one of %s differ" % REG_DIR)
        for n in ("PREREGISTRATION.md", "MANIFEST.sha256", "EXPECTED_HASHES.json"):
            self.add("registration", UPLOADED + "/" + n, "registration/" + n)
        for rel in REGISTRATION_DOCS:
            self.add("registration", rel, "registration/" + os.path.basename(rel))

    def registered(self):
        entries = {}
        for dig, path, group in read_listing(self.s(UPLOADED + "/MANIFEST.sha256")):
            entries.setdefault(path, dig)
            if group:
                for d2, p2, _g in read_listing(self.s(path)):
                    if entries.setdefault(p2, d2) != d2:
                        self.problem("%s is registered with two digests" % p2)
        filtered = AR.read_filtered(self.release) if os.path.isfile(os.path.join(self.release, AR.FILTERED_LIST)) else {}
        for path, dig in entries.items():
            place = None
            if path.startswith("release/"):
                place = path[len("release/"):]
            elif path.startswith("kaggle/resultados/"):
                cand = "results/resultados/" + path[len("kaggle/resultados/"):]
                if os.path.isfile(os.path.join(self.release, *cand.split("/"))):
                    place = cand
            if place is not None:
                full = os.path.join(self.release, *place.split("/"))
                own = AR.sha256_file(full) if os.path.isfile(full) else None
                row = filtered.get(place)
                stored = row[0] if row and row[1] == own else own
                if stored != dig:
                    self.problem("%s: the audit part holds %s with another stored digest" % (path, place))
                self.refs.append((path, place, dig, own, row[3] if row and row[1] == own else "identical"))
                continue
            source = None
            for cand in [path] + [c + "/" + path for c in FROZEN_COPIES]:
                if os.path.isfile(self.s(cand)) and AR.sha256_file(self.s(cand)) == dig:
                    source = cand
                    break
            if source is None:
                self.problem("%s: no source with the registered digest" % path)
                continue
            self.add("registered", source, "registered/" + path, registered=dig,
                     source_note="" if source == path else "frozen copy kept with the registration (the working "
                     "copy changed later; the one in use is under records/)")
        self.n_registered = len(entries)

    def walk(self, rel, group, place_prefix):
        top = self.s(rel)
        if not os.path.isdir(top):
            self.notes.append("%s does not exist yet" % rel)
            return
        for dp, dn, fn in os.walk(top):
            dn[:] = sorted(d for d in dn if d not in SKIP_DIRS)
            for f in sorted(fn):
                full = os.path.join(dp, f)
                r = os.path.relpath(full, self.src).replace(os.sep, "/")
                ext = os.path.splitext(f)[1].lower()
                if ext in SKIP_EXT:
                    continue
                if ext in WEIGHT_EXT:
                    self.not_deposited.append((r, os.path.getsize(full), AR.sha256_file(full),
                                               "weight file (not redistributed)"))
                    continue
                if f.endswith(".tar.gz") and archive_is_loose(full):
                    self.not_deposited.append((r, os.path.getsize(full), AR.sha256_file(full),
                                               "archive of files that are deposited one by one next to it"))
                    continue
                self.add(group, r, place_prefix + r)

    def records(self):
        for rel in RECORD_FILES:
            if os.path.isfile(self.s(rel)):
                self.add("records", rel, "records/" + rel)
            else:
                self.problem("%s: a record file is missing" % rel)
        runs = self.s("runs")
        other = []
        for d in sorted(os.listdir(runs)):
            if not os.path.isdir(os.path.join(runs, d)):
                continue
            if RUN_FOLDERS.match(d) or "runs/" + d in RECORD_FOLDERS:
                self.walk("runs/" + d, "records", "records/")
            elif "runs/" + d not in RESULT_FOLDERS:
                other.append(d)
        if other:
            self.notes.append("folders of runs/ that are in no list (decide before the freeze): " + ", ".join(other))

    def programs(self):
        for rel in PROGRAMS:
            if os.path.isfile(self.s(rel)):
                self.add("programs", rel, "programs/" + rel)
            else:
                self.problem("%s: a program of the list is missing" % rel)

    def result_files(self):
        if not self.results:
            return
        if not os.path.isfile(self.s("orchestrator/UNBLINDED.txt")):
            return self.problem("--results before orchestrator/UNBLINDED.txt exists: refused")
        for rel in RESULT_FILES:
            if os.path.isfile(self.s(rel)):
                self.add("results", rel, "results/" + rel)
            else:
                self.problem("%s is missing" % rel)
        for rel in RESULT_FOLDERS:
            self.walk(rel, "results", "results/")
        self.inputs_are_deposited()

    def inputs_are_deposited(self):
        """Every existing file or folder that paper/retraining/inputs.json names must be in a list of this deposit:
        the tables are written from those files, so a reader needs each of them."""
        rel_inputs = RESULT_FILES[0]
        if not os.path.isfile(self.s(rel_inputs)):
            return
        try:
            doc = json.loads(read_bytes(self.s(rel_inputs)).decode("utf-8"))
        except ValueError:
            return self.problem("%s is not a JSON file" % rel_inputs)
        named = set()

        def strings(x):
            if isinstance(x, dict):
                for v in x.values():
                    strings(v)
            elif isinstance(x, list):
                for v in x:
                    strings(v)
            elif isinstance(x, str):
                named.add(x)

        strings(doc)
        have = {it[1] for it in self.items}
        for v in sorted(named):
            rel = v.replace("\\", "/").rstrip("/")
            if not rel or "\n" in rel or len(rel) > 400:
                continue
            if os.path.isabs(rel) or re.match(r"^[A-Za-z]:", rel) or ".." in rel.split("/"):
                if os.path.exists(rel):
                    self.problem("%s names a path outside the working folder (entry not printed)" % rel_inputs)
                continue
            full = self.s(rel)
            if os.path.isfile(full) and rel not in have:
                self.problem("%s names %s, which is in no list of this deposit" % (rel_inputs, rel))
            elif os.path.isdir(full) and not any(h.startswith(rel + "/") for h in have):
                self.problem("%s names the folder %s, of which nothing is in this deposit" % (rel_inputs, rel))

    # ---- reading, rules, checks
    def process(self):
        """Reads every listed file once: [(group, place, stored digest, deposited bytes or None, lines, rule,
        registered digest, source, note)].  The bytes are kept only when a rule changed them."""
        rows, seen, size = [], {}, 0
        for group, rel, place, registered, note in self.items:
            if place in seen:
                self.problem("%s and %s would be written to the same place" % (seen[place], rel))
                continue
            seen[place] = rel
            full = self.s(rel)
            n = os.path.getsize(full)
            size += n
            if n > MAX_BYTES:
                self.problem("%s: %.0f MB, above the limit of one file" % (rel, n / 1e6))
                continue
            raw = read_bytes(full)
            stored = sha_bytes(raw)
            if registered and stored != registered:
                self.problem("%s: the source changed while it was read" % rel)
            try:
                new, lines, rule = apply_rules(raw, self.name, mail=(group == "records"), others=self.others)
            except RuntimeError as e:
                self.problem("%s: %s" % (rel, e))
                continue
            for what, k in leftovers(new, self.name, self.words):
                self.problem("%s still holds %s (%d)" % (rel, what, k))
            if self.words[2] and is_text(new) and self.words[2].search(new):
                self.by_eye.append(rel)
            rows.append((group, place, stored, new if rule else None, lines, rule, registered, rel, note))
        self.size = size
        return rows

    def run(self):
        self.registration()
        self.registered()
        self.records()
        self.programs()
        self.result_files()
        return self.process()


def tsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(head) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


def write(st, rows):
    top = os.path.join(st.out, PART)
    if os.path.exists(top):
        raise RuntimeError("%s exists already: move it away first (nothing is ever overwritten)" % top)
    reg, filt = [], []
    for group, place, stored, new, lines, rule, registered, rel, note in rows:
        dst = os.path.join(top, *place.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if new is None:
            with open(st.s(rel), "rb") as a, open(dst, "wb") as b:
                b.write(a.read())
            deposited = stored
        else:
            with open(dst, "wb") as b:
                b.write(new)
            deposited = sha_bytes(new)
            filt.append((PART + "/" + place, stored, deposited, lines, rule))
        if AR.sha256_file(dst) != deposited:
            raise RuntimeError("%s was not written as intended" % dst)
        if registered:
            reg.append((place[len("registered/"):], PART + "/" + place, registered, deposited, rule or "identical", note))
    for path, place, dig, own, rule in st.refs:
        reg.append((path, place, dig, own, rule, "in the audit part of the deposit"))
    tsv(os.path.join(top, "REGISTERED_FILES.tsv"), HEAD_REGISTERED, sorted(reg))
    tsv(os.path.join(top, "FILTERED_FILES.tsv"), HEAD_FILTERED, sorted(filt))
    tsv(os.path.join(top, "NOT_DEPOSITED.tsv"), HEAD_NOT, sorted(st.not_deposited))
    return len(reg), len(filt)


def main(argv):
    flags = {"--write", "--results"}
    name = argv[argv.index("--account-name") + 1] if "--account-name" in argv else None
    release = argv[argv.index("--release") + 1] if "--release" in argv else None
    private = argv[argv.index("--private-words") + 1] if "--private-words" in argv else None
    valued = ("--account-name", "--release", "--private-words")
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in valued)]
    if len(pos) != 2 or any(a.startswith("--") and a not in flags | set(valued) for a in argv):
        print(__doc__)
        return 2
    st = Study(os.path.abspath(pos[0]), os.path.abspath(pos[1]), name, private, release, "--results" in argv)
    rows = st.run()
    by = {}
    for r in rows:
        g = by.setdefault(r[0], [0, 0, 0])
        g[0] += 1
        g[1] += bool(r[5])
        g[2] += r[4]
    print("fine-tuning study: %d files read, %.1f MB" % (len(rows), st.size / 1e6))
    for g in ("registration", "registered", "records", "programs", "results"):
        if g in by:
            print("  %-13s %5d files, %4d changed by a rule (%d lines)" % (g, by[g][0], by[g][1], by[g][2]))
    rules = {}
    for r in rows:
        if r[5]:
            rules[r[5]] = rules.get(r[5], 0) + 1
    print("  rules: %s" % (", ".join("%s %d" % kv for kv in sorted(rules.items())) or "none"))
    print("  registered files: %d named by the registration = %d copied + %d already in the audit part"
          % (st.n_registered, sum(1 for r in rows if r[6]), len(st.refs)))
    for what in ("weight file", "archive"):
        sizes = [x[1] for x in st.not_deposited if x[3].startswith(what)]
        print("  %ss not deposited: %d (%.1f MB)" % (what, len(sizes), sum(sizes) / 1e6))
    if st.by_eye:
        st.notes.append("a 'look:' form of the private list is in %d file(s); read them once: %s"
                        % (len(st.by_eye), ", ".join(st.by_eye[:12]) + (" ..." if len(st.by_eye) > 12 else "")))
    for n in st.notes:
        print("  NOTE: " + n)
    for p in st.problems:
        print("  PROBLEM: " + p)
    if st.problems:
        print("STOPPED: %d problem(s); nothing was written" % len(st.problems))
        return 1
    if "--write" not in argv:
        print("plan only (nothing written); add --write to write %s" % os.path.join(st.out, PART))
        return 0
    n_reg, n_filt = write(st, rows)
    print("written: %s (%d rows in REGISTERED_FILES.tsv, %d in FILTERED_FILES.tsv)" % (os.path.join(st.out, PART),
                                                                                    n_reg, n_filt))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except RuntimeError as e:
        print("STOPPED: %s" % e)
        sys.exit(2)
