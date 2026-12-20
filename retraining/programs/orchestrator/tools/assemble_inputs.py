#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
assemble_inputs.py -- final assembly of every collected evaluation output for the tables of the retraining study
(gcp_kit/jobs/e2_model/DESIGN.md section 6 item 8; paper/retraining/README.md decision 7).  NOT a registered program:
it produces no result and changes none; it only gathers files that the evaluation tools already recorded in
orchestrator/eval_ledger.jsonl and ties each of them to its ledger row by SHA-256.

BLIND at every step.  Sealed files are only located, copied and hashed.  The merged lists.json files are parsed only to
hash each list record (exactly as eval_queue.a0_state does); no .npz and no result JSON is ever parsed.  It prints
only counts, labels, list keys, paths and SHA-256 values.  Marker files (PAIR_DONE.json, WISEFT_DONE.json,
MERGE_PROVENANCE.json), which hold hashes and checks and no outcome, are read as the collecting tools read them.

  plan                     what is recorded, what is on this disk and what is still missing.  Ledger rows, marker
                           files and os.path.isfile only (no .npz and no result JSON is opened or hashed); allowed
                           at any time.
  fetch [--execute]        sealed copies of the Google Cloud pairs (the evaluation loop collects without them):
                           gs://<bucket>/eval_results/e2_model/<label>__<list>/ -> runs/e2_model/results/<label>__<list>/,
                           every file checked against the pair's ledger row.  Without --execute it prints the commands
                           (for reading; run them with --execute, not by pasting).
  build --out DIR [--allow-partial] [--install] --prefix-share V --prefix-share-source-file FILE
                           checks everything (below), then writes
                             DIR/SEALED_DO_NOT_OPEN/lists.json            the final merged A0 lists
                             DIR/SEALED_DO_NOT_OPEN/A0__<list>.npz        A0, every registered list
                             DIR/SEALED_DO_NOT_OPEN/<label>__<list>.npz   every model pair (and the *_T4d pairs)
                             DIR/PROVENANCE.json                          unsealed: source, ledger row and hash of each file
                             DIR/inputs.json                              format p6-retraining-inputs/1 (the e2_dir is
                                                                          DIR/SEALED_DO_NOT_OPEN; the JSON outputs are
                                                                          referenced where they were collected); it
                                                                          also says `complete` and lists the `gaps`
                           and appends one `inputs_assembled` row to orchestrator/eval_ledger.jsonl.
                           A relative DIR is taken from the project folder.  Everything is written to DIR.partial and
                           renamed to DIR when complete: a refusal or a stop leaves no DIR.
                           --install also copies inputs.json to paper/retraining/inputs.json (never over an existing
                           file; only when every input of the registered tests is present).
                           --prefix-share is the [x] of the registered result sentence, in per cent (a plain number
                           between 0.1 and 1); its source is read from a text file (--prefix-share-source-file; a
                           relative path is taken from the project folder) so that no shell rewrites it.
                           Refuses on any PROBLEM.  Refuses on any GAP unless --allow-partial (then inputs.json,
                           PROVENANCE.json and the ledger row say complete = false and list the gaps).

Checks of `build` (each failure is a PROBLEM; nothing is ever chosen silently between two candidates):
  A0     the latest e2_a0_merged row, its PROVENANCE.json, lists.json and every A0 file (eval_queue.a0_state).
  pairs  one e2_model_pair_done row per (label, list); its list_record_sha256 equals the record of the FINAL merge; the
         lists file it was evaluated against is the lists.json of a recorded merge, and when that merge is an earlier
         one, its record (and, when its folder is on disk, its A0 file) for that list is identical to the final
         merge's; the weights hash is the verified model's.  Google Cloud: PAIR_DONE.json is the recorded marker and
         carries the same record, A0 file and file hashes (both written by the evaluating machine itself).  Kaggle:
         the session's built row carries the verified weights and the same lists file; an earlier merge that is no
         longer on disk is read from the copy of its lists file in kaggle/dataset_eval_models/build (same SHA-256),
         and without that copy the pair is a PROBLEM.  The sealed .npz has the recorded hash.
  *_T4d  (check (d), Kaggle T4): the task's row, the session's built row (weights of the base model, lists file of a
         recorded merge, record identical to the final merge, as for a Kaggle pair), the sealed .npz hash.
  JSON   E1, E3a, E3b, shift, E3c singles: one done task per (kind, label), named <kind>__<label>; the session's built
         row carries the verified weights of that label (A0: the released weights); file hash as recorded.  E1 merged
         from parts: the e1_parts_merged row carries the verified weights, every part it names is a done part task,
         MERGE_PROVENANCE.json is the recorded one and names the same output and weights.  A task named
         e1__<label>__p<n> is a part and never stands for the full E1.
         WiSE-FT: wiseft.json as recorded by WISEFT_DONE.json and the wiseft_model row.
  ledgers  orchestrator/eval_ledger.jsonl and orchestrator/ledger.jsonl are read once; if either changes while it is
         read or while the files are copied, nothing is kept (run again when nothing else is writing).  The SHA-256
         in PROVENANCE.json is that of the bytes that were read, which are the ledger up to the inputs_assembled row.

GAPS (expected by the design and not present): registered lists missing from the final A0 merge or A0 files not on
this disk; registered pairs (eval_queue.required_pairs on the full design: 30 main, 6 variant, 3 WiSE-FT, 4
cross-venue models); the two *_T4d pairs; E1 of every model; E3a and E3b + shift of A0 and the 30 main models; singles
of A3_1101 and A2_1101; wiseft.json of the three WiSE-FT models; any other recorded output whose file is not on this
disk; in `build`, a missing --prefix-share.  `confirmatory_ready` says whether the inputs of the registered tests are
all present and nothing is a PROBLEM (A0, A2, A3 x six seeds x four d = 9 points; E1 of A2, A3 x six seeds).

    python -B orchestrator/tools/assemble_inputs.py plan
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_queue as Q  # noqa: E402

BY = "orchestrator/tools/assemble_inputs.py"
SEALED = Q.SEALED
MAIN_ARMS = ("A1", "A2", "A3", "A4", "A5")
VARIANT_ARMS = ("A3L2SP", "A3PCT")
D9_POINTS = ("0.006", "0.003", "0.0015", "0.001")
JSON_NAME = {"e1": "e1_%s.json", "e3a": "e3a_%s.json", "e3b": "e3b_%s.json", "shift": "shift_%s.json",
             "e3c_singles": "singles_%s.json"}
JSON_KINDS = ("e1", "e3a", "e3b", "shift", "e3c_singles")
TASK_KIND = {"e1": ("e1",), "e3a": ("e3a",), "e3b": ("e3b", "shift"), "singles": ("e3c_singles",)}
DATASET_BUILDS = ("kaggle", "dataset_eval_models", "build")
SHARE_RE = re.compile(r"^\d+(\.\d+)?$")
PLAIN_ARG = re.compile(r"^[A-Za-z0-9_./:=@%+,-]+$")
SHARE_GAP = "the share of NVIDIA's training in the registered result sentence (--prefix-share with its source)"


def rel(ctx, p):
    return os.path.relpath(p, ctx.root).replace("\\", "/")


def abs_of(ctx, p):
    p = str(p or "").replace("\\", "/")
    return p if os.path.isabs(p) else os.path.join(ctx.root, *p.split("/"))


def read_bytes(p):
    if not os.path.exists(p):
        return b""
    with open(p, "rb") as f:
        return f.read()


def rows_of(raw):
    """The rows of a .jsonl file from its bytes (as eval_queue.read_jsonl reads the file)."""
    return [json.loads(l) for l in raw.decode("utf-8").split("\n") if l.strip()]


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def same(rs, fields):
    """True when every row of rs has the same values in these fields."""
    return len({json.dumps([x.get(k) for k in fields], sort_keys=True) for x in rs}) == 1


# ======================================================================================== the design
def design_models():
    """label -> {arm, seed, kind} of every model the design evaluates (no ledger needed)."""
    out = {}
    for s in Q.MAIN_SEEDS:
        for a in MAIN_ARMS:
            out["%s_%d" % (a, s)] = {"arm": a, "seed": s, "kind": "main"}
    for s in Q.VAR_SEEDS:
        for a in VARIANT_ARMS:
            out["%s_%d" % (a, s)] = {"arm": a, "seed": s, "kind": "variant"}
        out["WISE_%d" % s] = {"arm": "WISE", "seed": s, "kind": "wiseft"}
    for s in Q.REP_SEEDS:
        for a in ("A2", "A3"):
            out["%s_%d_rep" % (a, s)] = {"arm": a, "seed": s, "kind": "rep"}
    return out


def expected(reg):
    D = design_models()
    main = sorted(l for l, m in D.items() if m["kind"] == "main")
    return {
        "models": sorted(D),
        "a0_lists": sorted(reg),
        "pairs": sorted("%s:%s" % (p["label"], p["key"]) for p in Q.required_pairs(D, reg)),
        "t4d": sorted("A3_%d_T4d:s%d_d9_p0.003" % (s, s) for s in Q.REP_SEEDS),
        "e1": sorted(D),
        "e3a": ["A0"] + main, "e3b": ["A0"] + main, "shift": ["A0"] + main,
        "e3c_singles": ["A2_1101", "A3_1101"],
        "wiseft": sorted(l for l, m in D.items() if m["kind"] == "wiseft"),
        "confirmatory_pairs": sorted("%s_%d:s%d_d9_p%s" % (a, s, s, p) for a in ("A2", "A3") for s in Q.MAIN_SEEDS
                                     for p in D9_POINTS),
        "confirmatory_a0": sorted("s%d_d9_p%s" % (s, p) for s in Q.MAIN_SEEDS for p in D9_POINTS),
        "confirmatory_e1": sorted("%s_%d" % (a, s) for a in ("A2", "A3") for s in Q.MAIN_SEEDS),
    }


# ======================================================================================== earlier merges
class Merges(object):
    """Every e2_a0_merged row by lists.json hash; the records of an earlier merge are hashed on demand (never
    printed), from its folder or, when that is gone, from the copy of its lists file in a Kaggle dataset build."""

    def __init__(self, ctx, rows):
        self.ctx = ctx
        self.rows = {}
        for r in rows:
            if r.get("event") == "e2_a0_merged" and r.get("lists_json_sha256"):
                self.rows.setdefault(r["lists_json_sha256"], []).append(r)
        self.cache = {}

    def dataset_copy(self, lists_sha):
        """A copy of that lists file kept in a Kaggle dataset build folder (same bytes, checked by hash), or None."""
        base = os.path.join(self.ctx.root, *DATASET_BUILDS)
        if not os.path.isdir(base):
            return None
        for v in sorted(os.listdir(base)):
            p = os.path.join(base, v, "e2_lists__%s.dat" % lists_sha[:16])
            if os.path.isfile(p) and Q.sha256_file(p) == lists_sha:
                return p
        return None

    def records(self, lists_sha):
        """({key: record hash}, {key: A0 file hash} or None, where it was read) for that lists file, or None when
        neither the folder of a merge that wrote it (still the recorded one) nor a copy of the file is on disk."""
        if lists_sha in self.cache:
            return self.cache[lists_sha]
        got = None
        for r in reversed(self.rows.get(lists_sha, [])):
            out = abs_of(self.ctx, r["out"])
            lp, pp = os.path.join(out, SEALED, "lists.json"), os.path.join(out, "PROVENANCE.json")
            if (os.path.isfile(lp) and os.path.isfile(pp) and Q.sha256_file(lp) == lists_sha
                    and Q.sha256_file(pp) == r.get("provenance_sha256")):
                L = load_json(lp)                                             # only to hash each record
                P = load_json(pp).get("output_files_sha256") or {}
                got = ({k: Q.record_sha(v) for k, v in L["lists"].items()},
                       {k: P.get("%s/A0__%s.npz" % (SEALED, k)) for k in L["lists"]}, rel(self.ctx, out))
                break
        if got is None and lists_sha in self.rows:
            cp = self.dataset_copy(lists_sha)
            if cp:
                L = load_json(cp)                                             # only to hash each record
                got = ({k: Q.record_sha(v) for k, v in L["lists"].items()}, None, rel(self.ctx, cp))
        self.cache[lists_sha] = got
        return got


def tie_to_final(a0, merges, lists_sha, key, what, problems, notes, machine_record=False):
    """The lists file `what` was evaluated against vs the final merge, for one list.
    machine_record = True: the row is backed by a marker in which the evaluating machine itself wrote the list record
    and the A0 file it used (Google Cloud pairs; the caller compares that marker with the final merge).  Without it
    a lists file that can no longer be read leaves nothing to compare, and that is a PROBLEM."""
    if a0 is None:
        problems.append("%s: no A0 merge to compare with" % what)
        return
    if key not in a0["record"]:
        problems.append("%s: list %s is not in the final A0 merge" % (what, key))
        return
    if lists_sha == a0["lists_sha"]:
        return
    if lists_sha not in merges.rows:
        problems.append("%s: evaluated against a lists file (%s) that is no recorded A0 merge" % (what, str(lists_sha)[:16]))
        return
    got = merges.records(lists_sha)
    if got is None:
        if machine_record:
            notes.append("%s: its (earlier) A0 merge %s is no longer on disk; tied to the final merge by the list "
                         "record and the A0 file hash that the evaluating machine wrote in PAIR_DONE.json"
                         % (what, lists_sha[:16]))
        else:
            problems.append("%s: its (earlier) A0 merge %s is no longer on disk and no copy of its lists file is in "
                            "%s: the list it was evaluated on cannot be compared with the final merge (put the merge "
                            "folder back)" % (what, lists_sha[:16], "/".join(DATASET_BUILDS)))
        return
    recs, npz, where = got
    if recs.get(key) != a0["record"][key]:
        problems.append("%s: the list record of %s in the merge it used differs from the final merge" % (what, key))
    if npz is None:
        notes.append("%s: its (earlier) A0 merge %s is no longer on disk; its list record was compared with the final "
                     "merge from the copy of the lists file %s" % (what, lists_sha[:16], where))
    elif npz.get(key) != a0["npz"][key]:
        problems.append("%s: the A0 file of %s in the merge it used differs from the final merge" % (what, key))


# ======================================================================================== gather
def gather(ctx, deep):
    """Everything recorded, located on disk.  deep = False: existence only (plan).  deep = True: every hash (build)."""
    G = {"problems": [], "notes": [], "ignored": [], "pairs": {}, "t4d": {}, "json": {k: {} for k in JSON_NAME},
         "wiseft": {}, "a0": None, "a0_row": None, "a0_missing": []}
    P, N = G["problems"], G["notes"]
    reg = Q.registered_lists(ctx)
    D = design_models()
    G["reg"], G["expected"], G["design"] = reg, expected(reg), D
    # the two ledgers are read ONCE here; eval_queue reads them again below, so their bytes are compared at the end
    eval_raw, train_raw = read_bytes(ctx.eval_ledger), read_bytes(ctx.train_ledger)
    G["eval_raw"], G["train_raw"] = eval_raw, train_raw
    G["eval_ledger_sha256"] = hashlib.sha256(eval_raw).hexdigest()
    G["train_ledger_sha256"] = hashlib.sha256(train_raw).hexdigest()
    rows = rows_of(eval_raw)
    try:
        G["a0"] = Q.a0_state(ctx, verify_files=deep)
    except (Q.Refused, OSError, ValueError, KeyError) as e:
        P.append("A0 merge: %s" % e)
    a0 = G["a0"]
    if a0 is not None:
        G["a0_missing"] = [k for k in sorted(a0["npz"])
                           if not os.path.isfile(os.path.join(a0["out"], SEALED, "A0__%s.npz" % k))]
    mrows = [r for r in rows if r.get("event") == "e2_a0_merged"]
    G["a0_row"] = mrows[-1] if mrows else None
    merges = Merges(ctx, rows)
    models = Q.models(ctx)
    G["models"] = models
    # sessions of either Kaggle account: those of the second account (E2 pairs and E3a of fine-tuned models; their
    # names start with s2t) are built with their own event name (kaggle_eval.py --account2); their finished pairs
    # are the common e2_model_pair_done rows
    built = {r["session"]: r for r in rows if r.get("event") in ("kaggle_eval_built", "kaggle_eval_built_account2")}

    def file_state(path, want):
        if not os.path.isfile(path):
            return "missing"
        if deep and Q.sha256_file(path) != want:
            return "differs"
        return "ok"

    def base_of(lab):
        return re.sub(r"_T4d$", "", str(lab))

    def want_weights(lab):
        """The weights a result labelled `lab` must have been computed with; None: not a verified model."""
        b = base_of(lab)
        if b == "A0":
            return Q.A0_WEIGHTS_SHA
        return (models.get(b) or {}).get("weights_sha256")

    def not_a_model(lab, what):
        """A result of a label that is no verified model: of the design -> PROBLEM (never dropped silently)."""
        if base_of(lab) in D:
            P.append("%s: a result is recorded for %s, a model of the design that is not a verified model"
                     % (what, base_of(lab)))
        else:
            G["ignored"].append("%s: not a model of the study" % what)

    # ---- E2 pairs of the models
    by_pair = {}
    for r in rows:
        if r.get("event") == "e2_model_pair_done" and not r.get("exploratory"):   # class P5 of eval_queue.py: not
            by_pair.setdefault((r.get("label"), r.get("key")), []).append(r)      # registered, never in these tables
    for (lab, key), rs in sorted(by_pair.items(), key=str):
        what = "pair %s:%s" % (lab, key)
        if lab not in models:
            not_a_model(lab, "%s (%s)" % (what, rs[-1].get("job")))
            continue
        if len(rs) != 1:
            P.append("%s: %d e2_model_pair_done rows (one result per pair)" % (what, len(rs)))
            continue
        r = rs[0]
        fh = r.get("files_sha256") or {}
        name = "%s__%s.npz" % (lab, key)
        cands = [k for k in fh if k.split("/")[-1] == name]
        if len(cands) != 1:
            P.append("%s: its row names %d file(s) called %s" % (what, len(cands), name))
            continue
        relf = cands[0]
        gcp = str(r.get("venue", "")).startswith("gcp")
        if gcp:
            base = os.path.join(ctx.runs, "results", "%s__%s" % (lab, key))
        else:
            base = abs_of(ctx, r.get("path"))
        src = os.path.join(base, *relf.split("/"))
        if r.get("weights_sha256") != models[lab]["weights_sha256"]:
            P.append("%s: weights hash differs from the verified model" % what)
        if a0 is not None and r.get("list_record_sha256") != a0["record"].get(key):
            P.append("%s: list_record_sha256 differs from the final A0 merge" % what)
        tie_to_final(a0, merges, r.get("a0_lists_json_sha256"), key, what, P, N, machine_record=gcp)
        if gcp:
            mp = os.path.join(ctx.runs, "markers", "%s__%s" % (lab, key), "PAIR_DONE.json")
            if not os.path.isfile(mp):
                P.append("%s: PAIR_DONE.json is not on disk" % what)
            elif Q.sha256_file(mp) != r.get("marker_sha256"):
                P.append("%s: PAIR_DONE.json is not the recorded marker" % what)
            else:
                M = load_json(mp)
                if M.get("files_sha256") != fh or M.get("weights_sha256") != r.get("weights_sha256"):
                    P.append("%s: PAIR_DONE.json and its ledger row differ" % what)
                if a0 is not None and (M.get("list_record_sha256") != a0["record"].get(key)
                                       or M.get("a0_npz_sha256") != a0["npz"].get(key)):
                    P.append("%s: PAIR_DONE.json names another list record or A0 file than the final merge" % what)
        else:
            b = built.get(str(r.get("job", "")).split(":", 1)[-1])
            mt = ((b or {}).get("models_table") or {}).get(lab) or {}
            if not b or mt.get("sha256") != models[lab]["weights_sha256"]:
                P.append("%s: the Kaggle session's built row does not carry the verified weights" % what)
            elif ((b.get("lists_table") or {}).get("sha256")) != r.get("a0_lists_json_sha256"):
                P.append("%s: the Kaggle session's built row names another lists file than the pair's row" % what)
        st = file_state(src, fh[relf])
        if st == "differs":
            P.append("%s: the sealed file differs from its ledger row" % what)
        G["pairs"]["%s:%s" % (lab, key)] = {"label": lab, "key": key, "src": src, "sha256": fh[relf], "state": st,
                                            "venue": r.get("venue"), "job": r.get("job"), "gcp": gcp,
                                            "files_sha256": fh, "row_time_utc": r.get("time_utc")}

    # ---- Kaggle tasks: *_T4d pairs and the JSON outputs
    tasks = {}
    for r in rows:
        if r.get("event") == "kaggle_eval_task_done":
            tasks.setdefault(r.get("task"), []).append(r)
    merged_e1 = {}
    for r in rows:
        if r.get("event") == "e1_parts_merged":
            merged_e1.setdefault(r.get("label"), []).append(r)
    part_rows = {}
    for tid, rs in sorted(tasks.items(), key=str):
        r = rs[-1]
        kind, lab, key = r.get("kind"), r.get("label"), r.get("key")
        fh = r.get("files_sha256") or {}
        if len(rs) != 1 and not same(rs, ("files_sha256", "session", "path", "kind", "label", "key", "part")):
            P.append("task %s: %d done rows that differ (one result per task)" % (tid, len(rs)))
            continue
        base = abs_of(ctx, r.get("path"))
        b = built.get(r.get("session"))
        if kind == "e2":
            what = "pair %s:%s" % (lab, key)
            name = "%s__%s.npz" % (lab, key)
            cands = [k for k in fh if k.split("/")[-1] == name]
            base_lab = base_of(lab)
            if not str(lab).endswith("_T4d") or base_lab not in models or len(cands) != 1 or not b:
                P.append("%s (task %s): not a recorded *_T4d pair of a study model with one file" % (what, tid))
                continue
            if ((b.get("models_table") or {}).get(lab) or {}).get("sha256") != models[base_lab]["weights_sha256"]:
                P.append("%s: the session's built row does not carry the verified weights of %s" % (what, base_lab))
            tie_to_final(a0, merges, (b.get("lists_table") or {}).get("sha256"), key, what, P, N)
            src = os.path.join(base, *cands[0].split("/"))
            st = file_state(src, fh[cands[0]])
            if st == "differs":
                P.append("%s: the sealed file differs from its ledger row" % what)
            G["t4d"]["%s:%s" % (lab, key)] = {"label": lab, "key": key, "src": src, "sha256": fh[cands[0]], "state": st,
                                              "venue": "kaggle-t4x2", "job": "kaggle:%s" % r.get("session"), "gcp": False,
                                              "files_sha256": fh, "row_time_utc": r.get("time_utc")}
            continue
        if kind not in TASK_KIND:
            N.append("task %s: kind %r is not mapped to the tables" % (tid, kind))
            continue
        # a part of an E1 is known by its NAME (e1__<label>__p<n>), with or without the row's `part` field, and it
        # never stands for the full E1; every other task must be named <kind>__<label>
        is_part = kind == "e1" and bool(re.match(r"^e1__%s__p\d{1,2}$" % re.escape(str(lab)), str(tid)))
        if not is_part and (tid != "%s__%s" % (kind, lab) or r.get("part")):
            P.append("task %s: its name is not %s__%s, the kind and label of its row (or it is marked as a part)"
                     % (tid, kind, lab))
            continue
        want = want_weights(lab)
        if want is None:
            not_a_model(lab, "task %s" % tid)
            continue
        if (((b or {}).get("models_table") or {}).get(lab) or {}).get("sha256") != want:
            P.append("task %s: the session's built row does not carry the verified weights of %s" % (tid, base_of(lab)))
        if is_part:
            part_rows[tid] = r
            continue
        for out_kind in TASK_KIND[kind]:
            name = JSON_NAME[out_kind] % lab
            cands = [k for k in fh if k.split("/")[-1] == name]
            if len(cands) != 1:
                if out_kind != "shift":
                    P.append("task %s: its row names %d file(s) called %s" % (tid, len(cands), name))
                continue
            src = os.path.join(base, *cands[0].split("/"))
            st = file_state(src, fh[cands[0]])
            if st == "differs":
                P.append("%s of %s: the file differs from its ledger row" % (out_kind, lab))
            G["json"][out_kind][lab] = {"src": src, "sha256": fh[cands[0]], "state": st, "task": tid,
                                        "session": r.get("session"), "row_time_utc": r.get("time_utc")}
    for lab, rs in sorted(merged_e1.items(), key=str):
        what = "E1 of %s" % lab
        if not same(rs, ("files_sha256", "path", "task", "weights_sha256", "parts", "provenance_sha256")):
            P.append("%s: %d e1_parts_merged rows that differ" % (what, len(rs)))
            continue
        r = rs[-1]
        if lab not in models:
            not_a_model(lab, "%s (merged parts)" % what)
            continue
        fh = r.get("files_sha256") or {}
        cands = [k for k in fh if k.split("/")[-1] == JSON_NAME["e1"] % lab]
        if len(cands) != 1 or r.get("task") != "e1__%s" % lab:
            P.append("%s: its e1_parts_merged row names %d file(s) or another task" % (what, len(cands)))
            continue
        if lab in G["json"]["e1"]:
            P.append("%s: a full run and a merge of parts are both recorded" % what)
            continue
        if r.get("weights_sha256") != models[lab]["weights_sha256"]:
            P.append("%s: its e1_parts_merged row does not carry the verified weights" % what)
        parts = [str(t) for t in (r.get("parts") or [])]
        if not parts:
            P.append("%s: its e1_parts_merged row names no part" % what)
        for t in parts:
            if t not in part_rows:
                P.append("%s: part %s of its merge is not a done part task of this label" % (what, t))
        mdir = abs_of(ctx, r.get("path"))
        mp = os.path.join(mdir, "MERGE_PROVENANCE.json")
        if not os.path.isfile(mp):
            P.append("%s: MERGE_PROVENANCE.json is not on disk" % what)
        elif Q.sha256_file(mp) != r.get("provenance_sha256"):
            P.append("%s: MERGE_PROVENANCE.json is not the recorded one" % what)
        else:
            M = load_json(mp)                                                 # hashes and checks; no outcome
            if M.get("output_sha256") != fh[cands[0]] or M.get("weights_sha256") != r.get("weights_sha256"):
                P.append("%s: MERGE_PROVENANCE.json and its ledger row differ" % what)
        src = os.path.join(mdir, *cands[0].split("/"))
        st = file_state(src, fh[cands[0]])
        if st == "differs":
            P.append("%s: the merged file differs from its ledger row" % what)
        G["json"]["e1"][lab] = {"src": src, "sha256": fh[cands[0]], "state": st, "task": r.get("task"),
                                "session": "merged:%s" % ",".join(str(x) for x in (r.get("sessions") or [])),
                                "row_time_utc": r.get("time_utc")}
    parts_seen = {}
    for tid, r in part_rows.items():
        parts_seen.setdefault(r.get("label"), []).append(str(tid).rsplit("__", 1)[1])
    for lab, ps in sorted(parts_seen.items(), key=str):
        if lab not in G["json"]["e1"]:
            N.append("E1 of %s: parts %s are done but not merged (merge_e1_parts.py)" % (lab, ",".join(sorted(ps))))

    # ---- WiSE-FT records
    wrows = {}
    for r in rows:
        if r.get("event") == "wiseft_model":
            wrows.setdefault(r.get("label"), []).append(r)
    for lab, rs in sorted(wrows.items(), key=str):
        if len({x.get("sha256") for x in rs}) != 1:
            P.append("%s: %d wiseft_model rows with different weights" % (lab, len(rs)))
            continue
        if lab not in models or models[lab]["kind"] != "wiseft":
            not_a_model(lab, "wiseft_model row of %s" % lab)
            continue
        r = rs[-1]
        d = os.path.dirname(abs_of(ctx, r.get("local_path")))
        mp, src = os.path.join(d, "WISEFT_DONE.json"), os.path.join(d, SEALED, "wiseft.json")
        want = None
        if not os.path.isfile(mp):
            P.append("%s: WISEFT_DONE.json is not on disk" % lab)
        elif Q.sha256_file(mp) != r.get("marker_sha256"):
            P.append("%s: WISEFT_DONE.json is not the recorded marker" % lab)
        else:
            want = (load_json(mp).get("files_sha256") or {}).get("%s/wiseft.json" % SEALED)
            if not want:
                P.append("%s: WISEFT_DONE.json does not name wiseft.json" % lab)
        st = file_state(src, want) if want else ("ok" if os.path.isfile(src) and not deep else "missing")
        if st == "differs":
            P.append("%s: wiseft.json differs from WISEFT_DONE.json" % lab)
        G["wiseft"][lab] = {"src": src, "sha256": want, "state": st, "task": r.get("source_job"),
                            "session": r.get("source_job"), "row_time_utc": r.get("time_utc")}
    if read_bytes(ctx.eval_ledger) != eval_raw or read_bytes(ctx.train_ledger) != train_raw:
        P.append("a ledger changed while it was being read (something is still writing to it): run again")
    return G


def gaps(G):
    """Expected by the design and not present (rows missing, or files not on this disk), and every other recorded
    output whose file is not on this disk."""
    E, out = G["expected"], []
    a0 = G["a0"]
    have_a0 = set(a0["npz"]) if a0 else set()
    out += ["A0 list %s (not in the final merge)" % k for k in E["a0_lists"] if k not in have_a0]
    out += ["A0 file of list %s (not on this disk)" % k for k in G["a0_missing"]]
    if a0 and not (G["a0_row"] or {}).get("require_all"):
        out.append("the latest A0 merge was not made with --require-all")
    out += ["model %s (no verified training run / no wiseft_model row)" % m for m in E["models"] if m not in G["models"]]
    for name, exp, got in (("pair", E["pairs"], G["pairs"]), ("check (d) pair", E["t4d"], G["t4d"])):
        for k in exp:
            if k not in got:
                out.append("%s %s (no done row)" % (name, k))
        for k in sorted(got):
            if got[k]["state"] != "ok":
                out.append("%s %s%s (sealed file %s on this disk%s)"
                           % (name, k, "" if k in exp else ", recorded beyond the design's list", got[k]["state"],
                              ": run fetch" if got[k]["gcp"] else ""))
    for kind in JSON_KINDS:
        got = G["json"][kind]
        for lab in E[kind]:
            if lab not in got:
                out.append("%s of %s (no done task)" % (kind, lab))
        for lab in sorted(got):
            if got[lab]["state"] != "ok":
                out.append("%s of %s%s (file %s on this disk)"
                           % (kind, lab, "" if lab in E[kind] else ", recorded beyond the design's list",
                              got[lab]["state"]))
    for lab in E["wiseft"]:
        x = G["wiseft"].get(lab)
        if x is None or x["state"] != "ok":
            out.append("wiseft.json of %s" % lab)
    return out


def confirmatory_ready(G):
    """Every input of the registered tests is present, and nothing is a PROBLEM."""
    E, a0 = G["expected"], G["a0"]
    return bool(not G["problems"] and a0
                and all(k in a0["npz"] and k not in G["a0_missing"] for k in E["confirmatory_a0"])
                and all(k in G["pairs"] and G["pairs"][k]["state"] == "ok" for k in E["confirmatory_pairs"])
                and all(l in G["json"]["e1"] and G["json"]["e1"][l]["state"] == "ok" for l in E["confirmatory_e1"]))


def report(G, gp):
    E = G["expected"]
    a0 = G["a0"]
    print("A0 merge: %s" % ("none" if not a0 else "%d of %d registered lists, lists.json %s, require_all=%s; "
                            "A0 files on this disk: %d of %d"
                            % (len(a0["npz"]), len(E["a0_lists"]), a0["lists_sha"][:16],
                               bool((G["a0_row"] or {}).get("require_all")),
                               len(a0["npz"]) - len(G["a0_missing"]), len(a0["npz"]))))
    print("models (verified or recorded): %d of %d" % (len([m for m in E["models"] if m in G["models"]]), len(E["models"])))
    for name, exp, got in (("E2 pairs", E["pairs"], G["pairs"]), ("check (d) pairs", E["t4d"], G["t4d"])):
        done = [k for k in exp if k in got]
        print("%s: %d of %d recorded; sealed file on this disk for %d"
              % (name, len(done), len(exp), len([k for k in done if got[k]["state"] == "ok"])))
    extra = sorted(set(G["pairs"]) - set(E["pairs"]))
    if extra:
        print("pairs recorded beyond the design's list (copied too when their file is on this disk; a missing one "
              "is a gap): %s" % ", ".join(extra))
    for kind in JSON_KINDS:
        got = G["json"][kind]
        print("%s: %d of %d expected labels; %d other label(s)%s"
              % (kind, len([l for l in E[kind] if l in got and got[l]["state"] == "ok"]), len(E[kind]),
                 len([l for l in got if l not in E[kind]]),
                 "" if all(v["state"] == "ok" for v in got.values()) else "; some files not on this disk"))
    print("wiseft.json: %d of %d" % (len([l for l in E["wiseft"] if G["wiseft"].get(l, {}).get("state") == "ok"]),
                                     len(E["wiseft"])))
    print("confirmatory inputs all present: %s%s" % (confirmatory_ready(G), " (there are problems)" if G["problems"] else ""))
    for title, items in (("IGNORED", G["ignored"]), ("NOTE", G["notes"]), ("PROBLEM", G["problems"])):
        for x in items:
            print("%s: %s" % (title, x))
    print("gaps: %d" % len(gp))
    for x in gp[:400]:
        print("  GAP: %s" % x)
    if len(gp) > 400:
        print("  (and %d more gaps, not printed)" % (len(gp) - 400))


# ======================================================================================== commands
def cmd_plan(ctx, a):
    G = gather(ctx, deep=False)
    report(G, gaps(G))
    print("(plan: ledger rows, markers and file existence; no .npz and no result JSON was opened or hashed)")
    print("(build also needs --prefix-share V --prefix-share-source-file FILE; without them it reports one more gap)")
    return 1 if G["problems"] else 0


def shown(argv):
    """A command line for reading: every argument that is not a plain word is quoted."""
    return " ".join(x if PLAIN_ARG.match(x) else '"%s"' % x for x in argv)


def gcloud_on_path():
    """On the study's Windows PC `gcloud` is a .cmd file, which subprocess cannot start by its bare name.  The study's
    loops therefore run with orchestrator/tools/winbin (gcloud.exe, bash.exe) first on PATH (study_watchdog.py); the
    same is done here, so that `fetch --execute` also works from a plain shell (found in the rehearsal of
    2026-12-13: FileNotFoundError at the first rsync)."""
    wb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "winbin")
    if os.name == "nt" and os.path.isfile(os.path.join(wb, "gcloud.exe")):
        if wb not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = wb + os.pathsep + os.environ.get("PATH", "")


def cmd_fetch(ctx, a):
    G = gather(ctx, deep=False)
    todo = [v for _k, v in sorted(G["pairs"].items()) if v["gcp"]]
    b, n_ok, n_bad = Q.bucket(ctx), 0, 0
    if a.execute:
        gcloud_on_path()
    for v in todo:
        rdir = os.path.join(ctx.runs, "results", "%s__%s" % (v["label"], v["key"]))

        def verified():
            return all(os.path.isfile(os.path.join(rdir, *r.split("/"))) and
                       Q.sha256_file(os.path.join(rdir, *r.split("/"))) == h for r, h in v["files_sha256"].items())
        if verified():
            n_ok += 1
            continue
        argv = Q.gcloud_argv(ctx, "storage", "rsync", "-r", "gs://%s/eval_results/e2_model/%s__%s"
                             % (b, v["label"], v["key"]), rdir)
        if not a.execute:
            print(shown(argv))
            continue
        os.makedirs(rdir, exist_ok=True)
        try:
            rc, _out = Q.run(argv, timeout=3600)
        except OSError as e:                             # gcloud could not be started at all: say so and stop
            print("gcloud could not be started (%s: %s); nothing was copied for %s:%s or the pairs after it"
                  % (type(e).__name__, e, v["label"], v["key"]))
            return 3
        ok = rc == 0 and verified()
        n_ok += ok
        n_bad += not ok
        print("sealed copy of %s:%s: %s" % (v["label"], v["key"], "verified" if ok else "NOT verified (rc=%s)" % rc))
    print("Google Cloud pairs: %d; sealed copies verified on this disk: %d; failed: %d%s"
          % (len(todo), n_ok, n_bad, "" if a.execute else " (dry run: the commands above are for reading; "
                                                           "run them with fetch --execute, not by pasting)"))
    return 1 if n_bad else 0


def prefix_share(ctx, a):
    """(value, source) of the [x] of the registered result sentence, or (None, None) when it was not given."""
    given = [x for x in (a.prefix_share_source, a.prefix_share_source_file) if x]
    if len(given) > 1:
        raise Q.Refused("--prefix-share-source and --prefix-share-source-file: only one of the two")
    if bool(a.prefix_share) != bool(given):
        raise Q.Refused("--prefix-share and its source (--prefix-share-source-file FILE) go together")
    if not a.prefix_share:
        return None, None
    v = a.prefix_share.strip()
    if not SHARE_RE.match(v) or not 0.1 <= float(v) <= 1.0:
        raise Q.Refused("--prefix-share %r is not a plain number between 0.1 and 1 (per cent, the registered range)"
                        % a.prefix_share)
    if a.prefix_share_source_file:
        fp = abs_of(ctx, a.prefix_share_source_file)
        if not os.path.isfile(fp):
            raise Q.Refused("--prefix-share-source-file %s is not on disk" % a.prefix_share_source_file)
        with open(fp, encoding="utf-8") as f:
            text = f.read()
    else:
        text = a.prefix_share_source
    src = " ".join(text.split())
    if len(src) < 20:
        raise Q.Refused("the source of --prefix-share is empty or too short to be a citation")
    return v, src


def cmd_build(ctx, a):
    out = os.path.abspath(a.out if os.path.isabs(a.out) else os.path.join(ctx.root, a.out))
    tmp = out + ".partial"
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise Q.Refused("%s exists and is not empty (a new folder for every assembly)" % out)
    if not os.path.normcase(out + os.sep).startswith(os.path.normcase(ctx.root + os.sep)):
        raise Q.Refused("--out must be inside the project folder (inputs.json uses relative paths)")
    if os.path.exists(tmp):
        raise Q.Refused("%s exists (an assembly that was stopped half-way): look at it and remove it by hand first"
                        % rel(ctx, tmp))
    inst = os.path.join(ctx.root, "paper", "retraining", "inputs.json")
    inst_tmp = inst + ".partial"
    if a.install and (os.path.exists(inst) or os.path.exists(inst_tmp)):
        raise Q.Refused("%s (or its .partial) exists: move it away first (--install never replaces an inputs file)"
                        % rel(ctx, inst))
    share, share_src = prefix_share(ctx, a)
    fixed = {"ledger": "orchestrator/ledger.jsonl", "f_chosen": "orchestrator/F_CHOSEN.json"}
    for k in sorted(fixed):
        if not os.path.isfile(os.path.join(ctx.root, *fixed[k].split("/"))):
            raise Q.Refused("%s is not on disk" % fixed[k])
    G = gather(ctx, deep=True)
    gp = gaps(G)
    if share is None:
        gp.append(SHARE_GAP)
    report(G, gp)
    print("prefix share: %s" % ("not given" if share is None else "%s %% -- source: %s" % (share, share_src)))
    if G["problems"]:
        raise Q.Refused("%d problem(s): nothing written" % len(G["problems"]))
    if gp and not a.allow_partial:
        raise Q.Refused("%d gap(s): nothing written (--allow-partial writes an assembly marked incomplete)" % len(gp))
    a0 = G["a0"]
    if a0 is None:
        raise Q.Refused("no A0 merge: nothing to assemble")
    ready = confirmatory_ready(G)
    if a.install and not ready:
        raise Q.Refused("--install needs every input of the registered tests, and they are not all present: nothing "
                        "written (build without --install and give that inputs.json to the tables with --inputs)")
    try:
        return write_assembly(ctx, a, G, gp, out, tmp, inst, inst_tmp, fixed, share, share_src, ready)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)               # only this run's own unfinished folder and file
        if a.install and os.path.isfile(inst_tmp):
            os.remove(inst_tmp)
        raise


def write_assembly(ctx, a, G, gp, out, tmp, inst, inst_tmp, fixed, share, share_src, ready):
    """Everything is written under DIR.partial, checked, renamed to DIR, and only then recorded and installed."""
    a0 = G["a0"]
    sealed = os.path.join(tmp, SEALED)
    sealed_final = os.path.join(out, SEALED)
    os.makedirs(sealed)
    files, prov_e2 = {}, {}

    def put(src, name, want, info):
        dst = os.path.join(sealed, name)
        if os.path.exists(dst):
            raise Q.Refused("two sources for %s" % name)
        shutil.copyfile(src, dst)
        if Q.sha256_file(dst) != want:
            raise Q.Refused("the copy of %s does not have the recorded hash" % name)
        files["%s/%s" % (SEALED, name)] = want
        prov_e2[name] = dict(info, source=rel(ctx, src), sha256=want)

    put(a0["lists_path"], "lists.json", a0["lists_sha"], {"what": "final merged A0 lists", "merge": rel(ctx, a0["out"])})
    for key in sorted(a0["npz"]):
        put(os.path.join(a0["out"], SEALED, "A0__%s.npz" % key), "A0__%s.npz" % key, a0["npz"][key],
            {"label": "A0", "key": key, "list_record_sha256": a0["record"][key], "merge": rel(ctx, a0["out"])})
    for grp in ("pairs", "t4d"):
        for k, v in sorted(G[grp].items()):
            if v["state"] != "ok":
                continue
            put(v["src"], "%s__%s.npz" % (v["label"], v["key"]), v["sha256"],
                {"label": v["label"], "key": v["key"], "venue": v["venue"], "job": v["job"],
                 "list_record_sha256": a0["record"].get(v["key"]), "ledger_row_time_utc": v["row_time_utc"]})
    inputs = {"format": "p6-retraining-inputs/1", "e2_dir": rel(ctx, sealed_final), "ledger": fixed["ledger"],
              "f_chosen": fixed["f_chosen"], "complete": not gp, "gaps": list(gp), "confirmatory_ready": ready}
    prov_json = {}
    for kind in JSON_KINDS:
        inputs[kind] = {l: rel(ctx, v["src"]) for l, v in sorted(G["json"][kind].items()) if v["state"] == "ok"}
        prov_json[kind] = {l: {"path": rel(ctx, v["src"]), "sha256": v["sha256"], "task": v["task"],
                               "session": v["session"], "ledger_row_time_utc": v["row_time_utc"]}
                           for l, v in sorted(G["json"][kind].items()) if v["state"] == "ok"}
    inputs["wiseft"] = {l: rel(ctx, v["src"]) for l, v in sorted(G["wiseft"].items()) if v["state"] == "ok"}
    prov_json["wiseft"] = {l: {"path": rel(ctx, v["src"]), "sha256": v["sha256"], "job": v["task"],
                               "ledger_row_time_utc": v["row_time_utc"]}
                           for l, v in sorted(G["wiseft"].items()) if v["state"] == "ok"}
    if share is not None:
        inputs["prefix_share_pct"] = {"value": share, "source": share_src}
    ip = os.path.join(tmp, "inputs.json")
    with open(ip, "w", encoding="utf-8", newline="\n") as f:
        json.dump(inputs, f, indent=1, sort_keys=True)
    # the ledgers must still be the bytes that were read: the assembly describes exactly one state of them
    if read_bytes(ctx.eval_ledger) != G["eval_raw"] or read_bytes(ctx.train_ledger) != G["train_raw"]:
        raise Q.Refused("a ledger changed while the files were being copied (something is still writing to it): "
                        "nothing kept; run again when nothing else is writing")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prov = {"what": "assembly of the collected evaluation outputs for paper/retraining/make_retraining_tables.py",
            "by": BY, "time_utc": now, "complete": not gp, "gaps": gp, "notes": G["notes"], "ignored": G["ignored"],
            "confirmatory_ready": ready,
            "a0_merge": {"out": rel(ctx, a0["out"]), "lists_json_sha256": a0["lists_sha"],
                         "provenance_sha256": a0["prov_sha"], "require_all": bool((G["a0_row"] or {}).get("require_all"))},
            "eval_ledger_sha256_at_assembly": G["eval_ledger_sha256"],
            "eval_ledger_note": "the SHA-256 of orchestrator/eval_ledger.jsonl up to (not including) this assembly's "
                                "inputs_assembled row",
            "training_ledger_sha256_at_assembly": G["train_ledger_sha256"],
            "f_chosen_sha256": Q.sha256_file(os.path.join(ctx.root, *fixed["f_chosen"].split("/"))),
            "prefix_share_pct": inputs.get("prefix_share_pct"),
            "e2_dir_files": prov_e2, "json_inputs": prov_json, "inputs_json_sha256": Q.sha256_file(ip)}
    pp = os.path.join(tmp, "PROVENANCE.json")
    with open(pp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=1, sort_keys=True)
    prov_sha = Q.sha256_file(pp)
    installed = None
    if a.install:
        os.makedirs(os.path.dirname(inst), exist_ok=True)
        shutil.copyfile(ip, inst_tmp)
        if Q.sha256_file(inst_tmp) != prov["inputs_json_sha256"]:
            raise Q.Refused("the copy of inputs.json for --install does not have its hash")
        installed = rel(ctx, inst)
    if os.path.isdir(out):
        os.rmdir(out)                                        # it was empty (checked before anything was read)
    for attempt in range(5):                                 # a scanner may hold a new file for a moment (Windows)
        try:
            os.rename(tmp, out)
            break
        except OSError as e:
            if attempt == 4:
                raise Q.Refused("could not rename %s to its final name (%s): nothing kept" % (rel(ctx, tmp), e))
            time.sleep(2)
    row = {"event": "inputs_assembled", "by": BY, "time_utc": now, "out": rel(ctx, out), "complete": not gp,
           "n_gaps": len(gp), "confirmatory_ready": ready, "n_e2_files": len(prov_e2),
           "inputs_json_sha256": prov["inputs_json_sha256"], "provenance_sha256": prov_sha,
           "a0_lists_json_sha256": a0["lists_sha"], "installed_as": installed,
           "eval_ledger_sha256_before_this_row": G["eval_ledger_sha256"],
           "prefix_share_pct": (inputs.get("prefix_share_pct") or {}).get("value")}
    with open(ctx.eval_ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    if a.install:
        os.replace(inst_tmp, inst)
    print("assembled %d file(s) into %s; inputs.json sha256 %s; complete=%s; confirmatory_ready=%s; installed_as=%s"
          % (len(prov_e2), rel(ctx, sealed_final), prov["inputs_json_sha256"], not gp, ready, installed))
    if gp:
        print("INCOMPLETE: %d gap(s) are listed in inputs.json and PROVENANCE.json" % len(gp))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "fetch", "build"))
    ap.add_argument("--root", default=Q.DEFAULT_ROOT, help=argparse.SUPPRESS)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--prefix-share")
    ap.add_argument("--prefix-share-source-file")
    ap.add_argument("--prefix-share-source", help="the source as text (prefer --prefix-share-source-file: a shell "
                                                  "may rewrite quotes and backticks)")
    a = ap.parse_args(argv)
    ctx = Q.Ctx(a.root)
    try:
        if a.cmd == "plan":
            return cmd_plan(ctx, a)
        if a.cmd == "fetch":
            return cmd_fetch(ctx, a)
        if not a.out:
            raise Q.Refused("build needs --out DIR (for example runs/e2_final/<date>)")
        return cmd_build(ctx, a)
    except Q.Refused as e:
        print("REFUSED: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
