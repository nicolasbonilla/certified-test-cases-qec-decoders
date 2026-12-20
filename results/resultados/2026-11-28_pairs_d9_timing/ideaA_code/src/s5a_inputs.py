#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5a_inputs.py -- the inputs of PART A of session 5 (PLAN_SESION_5.md sections 0 and 1), pinned by SHA-256, and the
certified sets of every model and distance in ONE internal format.

STANDARD LIBRARY ONLY at import time (so that the loaders can be exercised without numpy); the one place that needs
numpy (the seeded draw of A4's seven sets) imports it inside the function.  Nothing from NVIDIA is imported.

WHAT IS PINNED (plan section 0: "the program stops before anything else if one is missing or differs")
  PLAN5_SHA256             PLAN_SESION_5.md after the last entry of its section 9 -- ONE constant
  RELEASE_MANIFEST_SHA256  the SHA-256 of RELEASE_CANDIDATE.sha256, the manifest (one line "digest  path" per file) of
                           release_candidate/, the copy of release/ that travels in the code dataset -- ONE constant,
                           written by kaggle/package_release_candidate.py --write-pin; while it is the placeholder
                           (64 zeros) check-inputs refuses to start
  INPUT_FILES              the files of session5_inputs/ (copies of the files Kaggle wrote in sessions 2, 3 and 4;
                           the digests are those of FILES_COPIED.tsv / LARGE_FILES_NOT_COPIED.tsv of each run)
The sixteen files are the plan's list (section 0, as it stands after the third entry of its section 9): session
3's s3_rule3_ledger_fast.json, section1_results.json, transfer_results.json, section4_results.json (the 25
translations) and session3_summary.json (which transferred sets of the Fast model at d = 11 and 13 are certified:
transfer_results.json holds R4.3 and R4.4, not NVIDIA's confirmation); session 4's hits file, r43_results.json,
r44_checkpoint.json (that of its FIRST run, 2026-11-20_182753, which the second run adopted; it holds both p for
every set that R4.3 certified), flagged list, session4_summary.json (which sets of the Accurate model carry the
three certificates) and the two files of logical paths at d = 13 of its first run (A3: "a subset of a stored
logical path" for the 9 pairs of session 4); session 2's hits file, flagged list and paths files.

THE INTERNAL FORMAT (build_universe -> a dict, written by check-inputs as <out>/certified_sets.json)
  sets      one record per set:
              id         "<model>_d<d>:<label>"          e.g. "fast_d9:X:1847", "accurate_d13:X:49571",
                                                         "fast_d9:tr:X:2817-2977-3146-3337" (a translation in time)
              model 'fast' | 'accurate';  d;  T (= d);  basis;  label;  members (mechanism indices of the undecomposed
              model at p = 0.006, sorted as stored);  n_faults;  family
              class      'certified'          the three certificates hold (R4.2, R4.3, R4.4) at every p of p_values
                         'two_proofs'         R4.3 and R4.4 hold at every p of p_values (plan section 0: 25
                                              translations in time at d = 9, 1,337 sets of the Accurate model)
                         'two_proofs_one_p'   R4.3 holds and R4.4 holds at ONE p only (8 sets of the Accurate model;
                                              not among the 1,337 of section 0; analysed apart, plan section 1,
                                              "Precisions of part A")
              p_values   the p (as '0.006' / '0.003') at which the class holds
              obs        the true observable flip of the fault set;  pre_L  the pre-decoder's own logical flip
              events_s   the detection events of the raw syndrome s (sorted detector indices)
              events_sp  those of the residual s'
              min_abs_centre   R4.3's smallest |centre| over the decisions (None when it is not stored)
              r43_order  the position in R4.3's order (session 4's order_index; the stored order elsewhere)
              source     the file the record was read from
  pm_alone  one record per SET of A3 (PyMatching alone fails at the p of p_values in the flagged list)
  paths     the stored logical paths: {'d9': {basis: {...}}, 'd13': {basis: {...}}}
  grid      the 61 grid values of session 3 (section4_results.json, 'grid')
  counts    the counts of plan section 0, all checked here (a difference is an InputError)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time

# ---- pinned before the push ------------------------------------------------------------------------------------
# PLAN_SESION_5.md as it stands after the last entry of its section 9 (fourth entry of 2026-11-21).  ONE constant:
# a further dated correction of the plan changes this value only.
PLAN5_SHA256 = "e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5"
RULES_SHA256_KNOWN = "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"
# The manifest of release_candidate/ (see the module docstring).  ONE constant, on ONE line, rewritten by
# kaggle/package_release_candidate.py --write-pin every time the deposit is rebuilt.
RELEASE_MANIFEST_SHA256 = "9e079995f3cbb7b95a37a8f31bc738211a08b2a31b42a7b8dd521bac5615c8ac"
RELEASE_NOT_PINNED = "0" * 64
RELEASE_DIR_NAME = "release_candidate"
RELEASE_MANIFEST_NAME = "RELEASE_CANDIDATE.sha256"
RELEASE_PLAN_COPY = "rules/PLAN_SESION_5.md"
RELEASE_VERIFY_SCRIPT = "verify/verify.py"

FAST_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
ACCURATE_SHA256 = "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
ACCURATE_NAME = "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"

# ---- rule 3 (plan sections 0 and 2) ------------------------------------------------------------------------------
RULE3_CAP = 500000
FAST_PRIOR = 131291                      # 24,152 + 97,756 + 9,383 (session 3's ledger of the Fast model)
S3_LEDGER_PRIOR, S3_LEDGER_STARTED = 121908, 9383
PART_A_RESERVED = {"A4": 60, "A5": 1506}  # the first two rows of the table of plan section 2
PART_A_RESERVED_TOTAL = 1566
PART_B_PRIOR = 132857                    # information: the prior of part B, whether or not part A has run
A4_PASSES_PER_SET = 3                    # my copy; one call of interval_forward; the ball pass
A5_FAST_SETS, A5_PASSES_RESERVED_PER_FAST_SET = 502, 3
A5_ACCURATE_SAMPLE, A5_ACCURATE_SEED, A5_PASSES_MADE_PER_SET = 50, 20261122, 2

PS = ("0.006", "0.003")
BASES = ("X", "Z")
A4_SEED, A4_DRAW_FROM, A4_DRAW = 20261121, 580, 7
A4_SMALLEST, A4_NAMED = 4, "X:98108"

INPUT_FILES = {
    # session 2 (2026-11-18_144215_sesion2): FILES_COPIED.tsv of that run
    "session2/fast_d9_T9_multi_hits.json": "4577e9eca6a5ae08e9cdc2d504a9e23e40d9273e45d6e1c9f6b8366840f7052b",
    "session2/fast_d9_T9_multi_flagged.csv": "06d31384be5cb4ccc230967f3dd677b26f9458241d91072b0a67b6805351558a",
    "session2/fast_d9_T9_multi_X_paths.json": "7d35aa17eea3ff6c2af2c6f25b4ad213859e8911ad2fa0b181d60c112913e3a8",
    "session2/fast_d9_T9_multi_Z_paths.json": "d71b86e433531db78044ddc3e1b2daa660f59aacdf2ff52b1488aa7057b082f5",
    # session 3 (2026-11-19_211645_sesion3)
    "session3/s3_rule3_ledger_fast.json": "8e51bbe50ba2acad89f8c07e705b1856a8297c6023e40d63074bb9aa44dcbde5",
    "session3/section1_results.json": "843b3f74f5682663cb951c5c3c0b5b91cb5b5186b22c093ea2ee9ebacb9eebb3",
    "session3/transfer_results.json": "e32e5a511cfef57564027a13add4e06b54c59b9394253075f24680487483847d",
    "session3/section4_results.json": "b5e36d8ce49e240dbbfcee954de95b2f0c6ecbea5c92d108c0784c7cb6517708",
    "session3/session3_summary.json": "3a084b1e512ba1672cb0667b11aa17e4324b8942377a458977d32c586fa32b07",
    # session 4 (2026-11-20_225137_sesion4; r44_checkpoint.json is the one of its first run, which travelled in
    # session4_prior/ and holds both p for every set that R4.3 certified; the paths files are the first run's)
    "session4/s4_accurate_d13_hits.json": "630e1edba15507f071487d61099fd5ef9515e6b289acd90a6c3667bfa1d46d81",
    "session4/s4_accurate_d13_flagged.csv": "d84722f4c6ed659b0b85062845e990b27dae7e43ac20b81eeaa7342c2775b2e1",
    "session4/r43_results.json": "19acde97b46e7245d5861e5892fc89df592e5feb3c13f9b7a585884887e8b0b7",
    "session4/r44_checkpoint.json": "f9a4c5ad2af2ebcfe5435c0f4b8415c8d42167c89ebc985658afdd38669e1fc5",
    "session4/session4_summary.json": "d5d34fb2d1844068d0f24612e34b8bf317c05bc8dd0428af492bce8bd3d7a664",
    "session4/s4_accurate_d13_X_paths.json": "883c00d74240e308ccfeac2aedeff26bd89d50d82ab45aac76102641612a6ad5",
    "session4/s4_accurate_d13_Z_paths.json": "2f37e11dd61ddb0f2b58a6ec784db646cd9c27857a67128f0fea164bf3635298",
}
# information: the four inputs that the third entry of the plan's section 9 added to its section 0
INPUTS_ADDED_BY_THE_THIRD_ENTRY = ("session3/session3_summary.json", "session4/session4_summary.json",
                                   "session4/s4_accurate_d13_X_paths.json", "session4/s4_accurate_d13_Z_paths.json")

# plan section 0, checked against the files (a difference is an InputError: nothing is evaluated)
EXPECTED = {"fast_d9_certified": 490, "fast_d9_certified_three_faults": 8, "fast_d9_certified_at_both_p": 480,
            "fast_d11_certified": 11, "fast_d13_certified": 1, "accurate_d13_certified": 584,
            "fast_d9_two_proofs_translations": 25, "accurate_d13_two_proofs": 1337,
            "pm_alone_pairs_session2": 26, "pm_alone_pairs_session4": 9, "grid_values": 61}
INTERNAL_NAME = "certified_sets.json"
INTERNAL_FORMAT = 1


class InputError(Exception):
    """An input is missing, is not the pinned file, or the files disagree with each other or with plan section 0."""


# ----------------------------------------------------------------------------
# small tools (standard library)
# ----------------------------------------------------------------------------

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _require(cond, text):
    if not cond:
        raise InputError(text)


def _ints(seq):
    return [int(v) for v in seq]


# ----------------------------------------------------------------------------
# the pins
# ----------------------------------------------------------------------------

def check_plan(path):
    """SHA-256 of PLAN_SESION_5.md; InputError unless it is the pinned file."""
    _require(bool(path) and os.path.isfile(path), "PLAN_SESION_5.md is not found (%r): the session cannot be tied to "
                                                  "its plan" % (path,))
    got = sha256_file(path)
    _require(got == PLAN5_SHA256, "PLAN_SESION_5.md has SHA-256 %s, but the code pins %s (the text after the last "
                                  "entry of its section 9): a changed plan needs the code to pin it first"
                                  % (got, PLAN5_SHA256))
    return got


def check_input_files(inputs_dir):
    """{relative name: sha256} of the files of session5_inputs/; InputError when one is missing or is another file."""
    out = {}
    for rel, want in sorted(INPUT_FILES.items()):
        path = os.path.join(inputs_dir, *rel.split("/"))
        _require(os.path.isfile(path), "%s is missing (the code dataset must carry session5_inputs/; "
                                       "kaggle/PASOS_KAGGLE_S5A.md, paso 1)" % (path,))
        got = sha256_file(path)
        _require(got == want, "%s has SHA-256 %s, not %s (the file written on Kaggle): it is not the session's file"
                              % (path, got, want))
        out[rel] = got
    return out


def read_manifest(path):
    """[(sha256, relative path)] of a manifest written by kaggle/package_release_candidate.py: one line
    '<64 hex digits><two blanks><path with forward slashes>' per file, sorted by path."""
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for n, line in enumerate(f.read().split("\n"), 1):
            if line == "":
                continue
            _require(len(line) > 66 and line[64:66] == "  " and all(c in "0123456789abcdef" for c in line[:64]),
                     "%s, line %d is not '<sha256>  <path>': %r" % (path, n, line[:120]))
            rel = line[66:]
            _require(not rel.startswith("/") and ".." not in rel.split("/") and "\\" not in rel,
                     "%s, line %d names a path outside the folder: %r" % (path, n, rel))
            rows.append((line[:64], rel))
    _require(len(rows) > 0, "%s lists no file" % (path,))
    _require([r[1] for r in rows] == sorted(set(r[1] for r in rows)), "%s is not sorted by path, or lists a path twice"
             % (path,))
    return rows


def list_tree(root):
    """Sorted relative paths (forward slashes) of every file under root (folders named __pycache__ are skipped:
    Python may write them when a script of the folder is run)."""
    out = []
    for folder, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in filenames:
            out.append(os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/"))
    return sorted(out)


def check_release(release_dir, manifest_path, pinned=None, plan_sha=None):
    """The copy of the deposit that travels in the code dataset is the pinned one (plan section 0: "the folder
    release/ as built before the push, by its manifest of SHA-256 digests"):
      the manifest file has the pinned SHA-256 (RELEASE_MANIFEST_SHA256; the placeholder is refused);
      every file it lists is in release_dir with that digest, and release_dir holds no other file;
      release_dir/rules/PLAN_SESION_5.md is the pinned plan (the deposit was rebuilt after the last plan change);
      release_dir/verify/verify.py is listed.
    Returns a dict (manifest_sha256, files, bytes).  InputError otherwise."""
    pinned = RELEASE_MANIFEST_SHA256 if pinned is None else str(pinned)
    plan_sha = PLAN5_SHA256 if plan_sha is None else str(plan_sha)
    _require(pinned != RELEASE_NOT_PINNED, "the release candidate is NOT PINNED: RELEASE_MANIFEST_SHA256 in "
             "src/s5a_inputs.py is still the placeholder; run kaggle/package_release_candidate.py --write-pin after the "
             "deposit is rebuilt (kaggle/PASOS_KAGGLE_S5A.md, paso 1)")
    _require(os.path.isdir(release_dir), "the folder %s is missing: the code dataset must carry the deposit's copy"
             % (release_dir,))
    _require(os.path.isfile(manifest_path), "the manifest %s is missing" % (manifest_path,))
    got = sha256_file(manifest_path)
    _require(got == pinned, "the manifest %s has SHA-256 %s, but the code pins %s: the deposit was rebuilt without "
                            "pinning it again (package_release_candidate.py --write-pin), or it is another file"
                            % (manifest_path, got, pinned))
    rows = read_manifest(manifest_path)
    listed = [r[1] for r in rows]
    present = list_tree(release_dir)
    missing = sorted(set(listed) - set(present))
    extra = sorted(set(present) - set(listed))
    _require(not missing and not extra, "the folder %s is not the one of its manifest: %d listed files are missing "
             "(first: %r), %d files are not listed (first: %r)" % (release_dir, len(missing), missing[:3], len(extra),
                                                                   extra[:3]))
    total = 0
    for digest, rel in rows:
        full = os.path.join(release_dir, *rel.split("/"))
        d = sha256_file(full)
        _require(d == digest, "%s has SHA-256 %s, its manifest says %s" % (full, d, digest))
        total += os.path.getsize(full)
    _require(RELEASE_VERIFY_SCRIPT in listed, "the deposit's copy holds no %s: A5 has nothing to run"
             % (RELEASE_VERIFY_SCRIPT,))
    _require(RELEASE_PLAN_COPY in listed, "the deposit's copy holds no %s" % (RELEASE_PLAN_COPY,))
    plan_copy = dict((rel, digest) for digest, rel in rows)[RELEASE_PLAN_COPY]
    _require(plan_copy == plan_sha, "the deposit's copy of the plan (%s, SHA-256 %s) is not the pinned plan (%s): the "
             "deposit must be rebuilt after the last change of PLAN_SESION_5.md (plan section 1, A5)"
             % (RELEASE_PLAN_COPY, plan_copy, plan_sha))
    return {"manifest_sha256": got, "files": len(rows), "bytes": int(total), "plan_copy_sha256": plan_copy}


def check_fast_ledger(ledger):
    """Session 3's ledger of the Fast model gives the prior of plan section 0: 121,908 + 9,383 = 131,291."""
    try:
        prior, started = int(ledger["prior_evaluations"]), int(ledger["evaluations_started"])
        cap, sha = int(ledger["cap"]), str(ledger["weights_sha256"])
    except Exception as exc:
        raise InputError("session 3's ledger of the Fast model is not readable (%r)" % (exc,))
    _require((prior, started, cap, sha) == (S3_LEDGER_PRIOR, S3_LEDGER_STARTED, RULE3_CAP, FAST_SHA256)
             and prior + started == FAST_PRIOR,
             "session 3's ledger of the Fast model does not give %d + %d = %d of %d for the Fast weights: %r"
             % (S3_LEDGER_PRIOR, S3_LEDGER_STARTED, FAST_PRIOR, RULE3_CAP, ledger))
    return prior + started


# ----------------------------------------------------------------------------
# the certified sets, in one format
# ----------------------------------------------------------------------------

def _record(model, d, basis, label, members, family, klass, p_values, obs, pre_L, events_s, events_sp,
            min_abs_centre, r43_order, source, extra=None, id_label=None):
    members = _ints(members)
    _require(len(set(members)) == len(members) and len(members) >= 1, "set %s has repeated or no members" % (label,))
    p_values = [str(p) for p in p_values]
    _require(p_values and all(p in PS for p in p_values) and len(set(p_values)) == len(p_values),
             "set %s: p values %r are not among %r" % (label, p_values, PS))
    rec = {"id": "%s_d%d:%s" % (model, int(d), id_label or label), "model": model, "d": int(d), "T": int(d),
           "basis": str(basis), "label": str(label), "members": members, "n_faults": len(members),
           "family": None if family is None else str(family), "class": klass,
           "p_values": [p for p in PS if p in p_values], "obs": int(obs) & 1, "pre_L": int(pre_L) & 1,
           "events_s": sorted(_ints(events_s)), "events_sp": sorted(_ints(events_sp)),
           "min_abs_centre": None if min_abs_centre is None else float(min_abs_centre),
           "r43_order": None if r43_order is None else int(r43_order), "source": source}
    _require(rec["basis"] in BASES, "set %s: basis %r" % (label, basis))
    if extra:
        rec.update(extra)
    return rec


def _r44_events(r44, label, p_values):
    """(events_s, events_sp, obs) from the stored R4.4 records of a set (they do not depend on p: checked)."""
    seen = None
    for p in PS:
        v = (r44 or {}).get(p)
        if v is None:
            continue
        cur = (sorted(_ints(v["events_s"])), sorted(_ints(v["events_sp"])), int(v["obs"]) & 1)
        _require(seen is None or seen == cur, "set %s: the stored events or observable differ between the two p" % (label,))
        seen = cur
    _require(seen is not None, "set %s: no stored R4.4 record carries its events" % (label,))
    for p in p_values:
        _require((r44 or {}).get(p, {}).get("holds") is True, "set %s is listed at p = %s but its stored R4.4 does not "
                                                               "hold there" % (label, p))
    return seen


def load_fast_d9(section1, source="session3/section1_results.json"):
    out = []
    hits = section1.get("hits") or []
    for k, h in enumerate(hits):
        label = str(h["id"])
        p_values = [str(p) for p in (h.get("demonstrated_at") or [])]
        _require(p_values, "%s: %s is not demonstrated at any p (plan section 0 says the 490 are)" % (source, label))
        for p in p_values:
            _require(h["per_p"][p]["verdict"] == "demonstrated", "%s: %s at p = %s is not 'demonstrated'" % (source, label, p))
        r43 = h.get("r43") or {}
        _require(r43.get("holds") is True, "%s: R4.3 of %s does not hold" % (source, label))
        ev_s, ev_sp, obs = _r44_events(h.get("r44"), label, p_values)
        _require(len(ev_s) == int(h["symptom_weight"]) and len(ev_sp) == int(h["residual_weight"]),
                 "%s: %s: the stored events do not have the stored weights" % (source, label))
        out.append(_record("fast", 9, h["basis"], label, h["members"], h.get("family"), "certified", p_values, obs,
                           h["pre_L"], ev_s, ev_sp, r43.get("min_abs_centre"), h.get("order", k), source,
                           extra={"decision_margin_f64": float(h["decision_margin_f64"])}))
    return out


def load_fast_images(summary3, transfer, source="session3/transfer_results.json"):
    """The certified images of the Fast model at d = 11 and d = 13 (session 3's transfer): which ones are certified
    is in session3_summary.json ('images'), their certificates and events in transfer_results.json."""
    cases = dict((str(c["id"]), c) for c in (transfer.get("cases") or []))
    out = []
    for key, dk, d in (("fast_d11", "d11", 11), ("fast_d13", "d13", 13)):
        for k, it in enumerate((summary3.get("images") or {}).get(key) or []):
            case = str(it["case"])
            p_values = [str(p) for p in (it.get("demonstrated_at") or [])]
            if not p_values:
                continue
            _require(case in cases, "session3_summary.json lists the image of %s at d = %d, transfer_results.json does "
                                    "not hold that case" % (case, d))
            ev = cases[case]["images"][dk]["evaluation"]["fast"]
            _require(sorted(_ints(ev["members"])) == sorted(_ints(it["members"])),
                     "the image of %s at d = %d has other members in the two files of session 3" % (case, d))
            for p in p_values:
                _require(it["per_p"][p]["verdict"] == "demonstrated", "image of %s at d = %d, p = %s: not 'demonstrated'"
                         % (case, d, p))
            r43 = ev.get("r43") or {}
            _require(r43.get("holds") is True, "the image of %s at d = %d: R4.3 does not hold" % (case, d))
            ev_s, ev_sp, obs = _r44_events(ev.get("r44"), "%s@d%d" % (case, d), p_values)
            out.append(_record("fast", d, cases[case]["basis"], case, ev["members"], "T", "certified", p_values, obs,
                               ev["pre_L"], ev_s, ev_sp, r43.get("min_abs_centre"), k, source,
                               extra={"image_of_the_d9_case": case, "decision_margin_f64": float(ev["decision_margin_f64"])}))
    return out


def load_translations(section4, source="session3/section4_results.json"):
    """The translations in time of d = 9 cases for which R4.3 and R4.4 hold (session 3, section 4; NVIDIA's module
    was not run on them: class 'two_proofs')."""
    out = []
    for k, s in enumerate(section4.get("pipeline_sets") or []):
        if s.get("kind") != "translation":
            continue
        p_values = [str(p) for p in (s.get("certified_at") or [])]
        if not p_values:
            continue
        _require(s.get("r43_holds") is True and (s.get("r43") or {}).get("holds") is True,
                 "%s: translation %s is listed as certified but its R4.3 does not hold" % (source, s.get("key")))
        for p in p_values:
            _require(((s.get("per_p") or {}).get(p) or {}).get("r44", {}).get("holds") is True,
                     "%s: translation %s at p = %s: R4.4 does not hold" % (source, s.get("key"), p))
        g = s["grid_input"]
        out.append(_record("fast", 9, s["basis"], str(s["key"]), s["members"], s.get("family"), "two_proofs", p_values,
                           g["obs"], g["pre_L"], g["events_s"], g["events_sp"], None, k, source,
                           extra={"translation_of": s.get("source"), "dround": s.get("dround")},
                           id_label="tr:%s" % (s["key"],)))
    return out


def load_accurate(summary4, r43res, r44ck, hits4, source="session4/r43_results.json"):
    """The sets of the Accurate model at d = 13: 'certified' = the verdict of session4_summary.json (demonstrated at
    both p); 'two_proofs' = R4.3 holds (r43_results.json) and R4.4 holds at both p (r44_checkpoint.json), not
    certified; 'two_proofs_one_p' = R4.3 holds and R4.4 holds at one p only."""
    items = r43res.get("items") or []
    r44 = r44ck.get("items") or {}
    by_hit = {}
    for b in BASES:
        for h in ((hits4.get("hits") or {}).get(b) or []):
            by_hit[(b, int(h["record"]))] = h
    certified = {}
    for h in summary4.get("hits") or []:
        if h.get("demonstrated_at_some_p"):
            _require(h.get("demonstrated_at_both_p") is True, "session4_summary.json: %s is demonstrated at one p only; "
                     "plan section 0 counts sets demonstrated at both" % (h.get("id"),))
            certified[str(h["id"])] = h
    out, seen = [], set()
    for it in items:
        label = str(it["id"])
        r43 = it.get("r43") or {}
        if r43.get("holds") is not True:
            _require(label not in certified, "session 4: %s is 'demonstrated' but its R4.3 record does not hold" % (label,))
            continue
        rv = it.get("reevaluation") or {}
        _require(sorted(_ints(rv["members"])) == sorted(_ints(it["members"])), "session 4: %s: members differ inside "
                                                                               "r43_results.json" % (label,))
        hh = by_hit.get((str(it["basis"]), int(it["record"])))
        _require(hh is not None and sorted(_ints(hh["members"])) == sorted(_ints(it["members"]))
                 and str(hh["family"]) == str(it["family"]),
                 "session 4: %s of r43_results.json is not the same set in the hits file" % (label,))
        holds = {}
        for p in PS:
            e = r44.get("r44:%s:%s" % (label, p))
            if e is None:
                holds[p] = None
                continue
            _require(sorted(_ints(e["members"])) == sorted(_ints(it["members"]))
                     and sorted(_ints(e["events_s"])) == sorted(_ints(rv["events_s"]))
                     and sorted(_ints(e["events_sp"])) == sorted(_ints(rv["events_sp"]))
                     and (int(e["obs"]) & 1, int(e["pre_L"]) & 1) == (int(rv["obs"]) & 1, int(rv["pre_L"]) & 1),
                     "session 4: %s at p = %s: r44_checkpoint.json and r43_results.json describe different inputs"
                     % (label, p))
            holds[p] = e.get("holds")
        ok = [p for p in PS if holds[p] is True]
        if label in certified:
            p_values = [str(p) for p in certified[label]["demonstrated_at"]]
            _require(sorted(p_values) == sorted(PS) and sorted(ok) == sorted(PS),
                     "session 4: %s is 'demonstrated' but R4.4 does not hold at both p in r44_checkpoint.json" % (label,))
            _require(sorted(_ints(certified[label]["members"])) == sorted(_ints(it["members"])),
                     "session 4: %s has other members in session4_summary.json" % (label,))
            klass = "certified"
        elif len(ok) == len(PS):
            klass, p_values = "two_proofs", list(PS)
        elif len(ok) == 1:
            klass, p_values = "two_proofs_one_p", ok
        else:
            continue
        seen.add(label)
        out.append(_record("accurate", 13, it["basis"], label, it["members"], it.get("family"), klass, p_values,
                           rv["obs"], rv["pre_L"], rv["events_s"], rv["events_sp"], r43.get("min_abs_centre"),
                           it.get("order_index"), source,
                           extra={"decision_margin_f64": float(rv["decision_margin_f64"]),
                                  "r44_holds": dict((p, holds[p]) for p in PS)}))
    lost = sorted(set(certified) - seen)
    _require(not lost, "session 4: %d 'demonstrated' sets have no R4.3 record that holds (first: %r)" % (len(lost), lost[:3]))
    return out


def load_pm_alone(flagged_path, session, model, d, margin_column):
    """The sets of a flagged list on which PyMatching alone fails at some p (A3): one record per set, p_values =
    the p at which the list says so."""
    out = []
    with open(flagged_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ps = []
            for p in PS:
                cell = str(row["pm_alone_ok_p%s" % (p,)]).strip()
                _require(cell in ("0", "1"), "%s: unexpected cell %r in pm_alone_ok_p%s" % (flagged_path, cell, p))
                if cell == "0":
                    ps.append(p)
            if not ps:
                continue
            members = _ints(row["members"].split())
            _require(len(set(members)) == len(members) and members, "%s: record %s has repeated or no members"
                     % (flagged_path, row.get("record")))
            pipe_col = "pipeline_f64_ok_p%s" if ("pipeline_f64_ok_p%s" % (PS[0],)) in row else "pipeline_ok_p%s"
            out.append({"id": "pm_s%d:%s:%d" % (int(session), row["basis"], int(row["record"])), "session": int(session),
                        "model_of_the_search": model, "d": int(d), "T": int(d), "basis": str(row["basis"]),
                        "label": "%s:%d" % (row["basis"], int(row["record"])), "record": int(row["record"]),
                        "members": members, "n_faults": len(members), "family": str(row["family"]),
                        "obs": int(row["obs"]) & 1, "p_values": ps, "symptom_weight": int(row["symptom_weight"]),
                        "hit_of_the_search": str(row["hit"]).strip() == "1",
                        "both_fail_flag": str(row["both_fail"]).strip() == "1",
                        "pipeline_ok_in_the_list": dict((p, str(row[pipe_col % (p,)]).strip() == "1") for p in PS),
                        "margin_in_the_list": float(row[margin_column])})
    return out


def load_paths(inputs_dir):
    """The stored logical paths: session 2's (d = 9, one per basis) and session 4's (d = 13, 27 and 142)."""
    out = {"d9": {}, "d13": {}}
    for b in BASES:
        j = read_json(os.path.join(inputs_dir, "session2", "fast_d9_T9_multi_%s_paths.json" % (b,)))
        out["d9"][b] = {"w_min": float(j["w_min"]), "graph_p": float(j["params"]["graph_p"]),
                        "paths": [_ints(p) for p in j["kept_mechanism_paths"]],
                        "weights": [float(j["w_min"])] * len(j["kept_mechanism_paths"]),
                        "source": "session2/fast_d9_T9_multi_%s_paths.json" % (b,)}
        j = read_json(os.path.join(inputs_dir, "session4", "s4_accurate_d13_%s_paths.json" % (b,)))
        out["d13"][b] = {"w_min": float(j["w_min"]), "graph_p": float(j["params"]["graph_p"]),
                         "paths": [_ints(k["mechanisms"]) for k in j["kept"]],
                         "weights": [float(k["weight"]) for k in j["kept"]],
                         "source": "session4/s4_accurate_d13_%s_paths.json" % (b,)}
        for key in ("d9", "d13"):
            _require(out[key][b]["paths"] and out[key][b]["graph_p"] == 0.006, "the stored paths of %s, basis %s, are "
                                                                              "empty or not those of p = 0.006" % (key, b))
    return out


def build_universe(inputs_dir, check_files=True):
    """Reads the pinned files and returns the internal format (module docstring), after every cross-check and every
    count of plan section 0.  InputError otherwise."""
    shas = check_input_files(inputs_dir) if check_files else {}
    j = lambda rel: read_json(os.path.join(inputs_dir, *rel.split("/")))
    check_fast_ledger(j("session3/s3_rule3_ledger_fast.json"))
    section1 = j("session3/section1_results.json")
    section4 = j("session3/section4_results.json")
    sets = load_fast_d9(section1)
    sets += load_fast_images(j("session3/session3_summary.json"), j("session3/transfer_results.json"))
    sets += load_translations(section4)
    sets += load_accurate(j("session4/session4_summary.json"), j("session4/r43_results.json"),
                          j("session4/r44_checkpoint.json"), j("session4/s4_accurate_d13_hits.json"))
    ids = [s["id"] for s in sets]
    _require(len(set(ids)) == len(ids), "two sets have the same id")
    # the hits file of session 2 lists the same 490 records as section 1 of session 3
    h2 = j("session2/fast_d9_T9_multi_hits.json")
    rec2 = set("%s:%d" % (b, int(r)) for b in BASES for r in ((h2.get("records_of_every_hit") or {}).get(b) or []))
    rec3 = set(s["label"] for s in sets if s["model"] == "fast" and s["d"] == 9 and s["class"] == "certified")
    _require(rec2 == rec3, "session 2's hits file and session 3's section 1 list different hits (%d and %d)"
             % (len(rec2), len(rec3)))
    pm = load_pm_alone(os.path.join(inputs_dir, "session2", "fast_d9_T9_multi_flagged.csv"), 2, "fast", 9, "margin_f64")
    pm += load_pm_alone(os.path.join(inputs_dir, "session4", "s4_accurate_d13_flagged.csv"), 4, "accurate", 13, "margin")
    grid = [float(v) for v in (section4.get("grid") or [])]
    sel = lambda **kw: [s for s in sets if all(s[k] == v for k, v in kw.items())]
    f9 = sel(model="fast", d=9, **{"class": "certified"})
    counts = {"fast_d9_certified": len(f9),
              "fast_d9_certified_three_faults": sum(1 for s in f9 if s["n_faults"] == 3),
              "fast_d9_certified_at_both_p": sum(1 for s in f9 if len(s["p_values"]) == 2),
              "fast_d11_certified": len(sel(model="fast", d=11, **{"class": "certified"})),
              "fast_d13_certified": len(sel(model="fast", d=13, **{"class": "certified"})),
              "accurate_d13_certified": len(sel(model="accurate", d=13, **{"class": "certified"})),
              "fast_d9_two_proofs_translations": len(sel(model="fast", d=9, **{"class": "two_proofs"})),
              "accurate_d13_two_proofs": len(sel(model="accurate", d=13, **{"class": "two_proofs"})),
              "pm_alone_pairs_session2": sum(len(r["p_values"]) for r in pm if r["session"] == 2),
              "pm_alone_pairs_session4": sum(len(r["p_values"]) for r in pm if r["session"] == 4),
              "grid_values": len(grid)}
    for key, want in sorted(EXPECTED.items()):
        _require(counts[key] == want, "the input files give %s = %d, PLAN_SESION_5.md section 0 says %d"
                 % (key, counts[key], want))
    counts["accurate_d13_two_proofs_at_one_p_only"] = len(sel(model="accurate", d=13, **{"class": "two_proofs_one_p"}))
    counts["pm_alone_sets_session2"] = sum(1 for r in pm if r["session"] == 2)
    counts["pm_alone_sets_session4"] = sum(1 for r in pm if r["session"] == 4)
    counts["sets_total"] = len(sets)
    _require(grid == sorted(grid) and len(set(grid)) == len(grid) and grid[0] > 0.0, "the grid of session 3 is not an "
                                                                                     "increasing list of positive values")
    return {"format": INTERNAL_FORMAT, "written_utc": utc_now(), "plan_sha256": PLAN5_SHA256, "input_sha256": shas,
            "sets": sets, "pm_alone": pm, "paths": load_paths(inputs_dir), "grid": grid, "counts": counts,
            "expected_counts_of_plan_section_0": dict(EXPECTED)}


def write_internal(out_dir, universe):
    """Writes <out>/certified_sets.json and returns (path, sha256)."""
    path = os.path.join(out_dir, INTERNAL_NAME)
    write_json(path, universe)
    return path, sha256_file(path)


def load_internal(out_dir, expect_sha256=None):
    """The internal file written by check-inputs in step 00 (its SHA-256 is recorded in inputs_check.json and must
    be the same: a later step never works on another list)."""
    path = os.path.join(out_dir, INTERNAL_NAME)
    _require(os.path.isfile(path), "%s is missing: step 00 (check-inputs) must run first" % (path,))
    if expect_sha256 is None:
        chk = os.path.join(out_dir, "inputs_check.json")
        _require(os.path.isfile(chk), "%s is missing: step 00 (check-inputs) must run first" % (chk,))
        expect_sha256 = read_json(chk).get("internal_sha256")
    got = sha256_file(path)
    _require(got == expect_sha256, "%s has SHA-256 %s; step 00 wrote %s" % (path, got, expect_sha256))
    u = read_json(path)
    _require(u.get("format") == INTERNAL_FORMAT and u.get("plan_sha256") == PLAN5_SHA256,
             "%s is not an internal file of this plan" % (path,))
    return u


# ----------------------------------------------------------------------------
# A4: which sets, in which order (plan section 1, A4)
# ----------------------------------------------------------------------------

def a4_population(sets):
    """(fast list in the plan's order, the four Accurate sets of smallest min_abs_centre, the named set, the other
    certified Accurate sets in R4.3's order).  No random draw here."""
    cert = [s for s in sets if s["class"] == "certified"]
    f9 = sorted([s for s in cert if s["model"] == "fast" and s["d"] == 9 and s["n_faults"] == 3],
                key=lambda s: s["r43_order"])
    f13 = sorted([s for s in cert if s["model"] == "fast" and s["d"] == 13], key=lambda s: s["r43_order"])
    f11 = sorted([s for s in cert if s["model"] == "fast" and s["d"] == 11], key=lambda s: s["r43_order"])
    acc = sorted([s for s in cert if s["model"] == "accurate"], key=lambda s: s["r43_order"])
    _require(all(s["min_abs_centre"] is not None for s in acc), "a certified set of the Accurate model has no stored "
                                                                "min_abs_centre")
    _require(len(set(s["r43_order"] for s in acc)) == len(acc), "R4.3's order of the Accurate sets is not a strict order")
    smallest = sorted(acc, key=lambda s: (s["min_abs_centre"], s["r43_order"]))[:A4_SMALLEST]
    chosen = set(s["id"] for s in smallest)
    others = [s for s in acc if s["id"] not in chosen]
    named = [s for s in sets if s["model"] == "accurate" and s["label"] == A4_NAMED]
    _require(len(named) == 1 and named[0]["class"] == "two_proofs",
             "the set %s is not a set of the Accurate model for which both proofs hold without NVIDIA's confirmation"
             % (A4_NAMED,))
    _require((len(f9), len(f13), len(f11), len(smallest), len(others)) == (8, 1, 11, A4_SMALLEST, A4_DRAW_FROM),
             "A4's population is not 8 + 1 + 11 Fast sets, %d smallest and %d other Accurate sets: %r"
             % (A4_SMALLEST, A4_DRAW_FROM, (len(f9), len(f13), len(f11), len(smallest), len(others))))
    return f9 + f13 + f11, smallest, named[0], others


def a4_selection(sets, draw=None):
    """The 32 sets of A4 in the plan's order: the eight three-fault sets of the Fast model at d = 9; its one
    certified set at d = 13 and its eleven at d = 11; then twelve sets of the Accurate model at d = 13: the four
    certified sets with the smallest min_abs_centre of R4.3, the set X:98108, and seven drawn with
    numpy.random.default_rng(20261121).choice(580, 7, replace=False) over the other certified sets in R4.3's order
    (taken in the order the draw returns them).  draw: the seven positions, for the self-checks; None = numpy's.
    Returns (list of {'id', 'group', 'position'}, info)."""
    fast, smallest, named, others = a4_population(sets)
    if draw is None:
        import numpy as np
        draw = [int(v) for v in np.random.default_rng(A4_SEED).choice(A4_DRAW_FROM, A4_DRAW, replace=False)]
        numpy_version = str(np.__version__)
    else:
        draw, numpy_version = [int(v) for v in draw], None
    _require(len(draw) == A4_DRAW and len(set(draw)) == A4_DRAW and all(0 <= v < A4_DRAW_FROM for v in draw),
             "the draw of A4 is not %d distinct positions below %d: %r" % (A4_DRAW, A4_DRAW_FROM, draw))
    order = []
    for s in fast:
        order.append({"id": s["id"], "group": "fast_d%d" % (s["d"],)})
    for s in smallest:
        order.append({"id": s["id"], "group": "accurate_d13: one of the four smallest min_abs_centre"})
    order.append({"id": named["id"], "group": "accurate_d13: the set %s (both proofs, not confirmed by NVIDIA's "
                                              "compiled run)" % (A4_NAMED,)})
    for v in draw:
        order.append({"id": others[v]["id"], "group": "accurate_d13: drawn (position %d of the %d others in R4.3's order)"
                                                      % (v, A4_DRAW_FROM)})
    for k, o in enumerate(order):
        o["position"] = k
    _require(len(set(o["id"] for o in order)) == len(order) == 32, "A4's list does not hold 32 distinct sets")
    info = {"seed": A4_SEED, "rule": "numpy.random.default_rng(%d).choice(%d, %d, replace=False)" % (A4_SEED, A4_DRAW_FROM, A4_DRAW),
            "drawn_positions": draw, "numpy_version": numpy_version,
            "smallest_min_abs_centre": [[s["id"], s["min_abs_centre"]] for s in smallest],
            "fast_sets": len(fast), "accurate_sets": len(order) - len(fast)}
    return order, info
