#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kaggle_eval.py -- Kaggle side of the evaluation of the fine-tuned models (design: gcp_kit/jobs/e2_model/DESIGN.md §7).
PRINTS commands only; it never pushes anything itself.  Never reads ~/.kaggle (the official CLI does, when YOU run the
printed commands).  Only appends to orchestrator/eval_ledger.jsonl (never ledger.jsonl).

  dataset [--build]                  B: private dataset KAGGLE_ACCOUNT/ideaa-p6-eval-models: <label>__ema_fp16.safetensors and
                                        <label>__FINAL.json of every verified evaluable model (seeds 1101+: main A1-A5,
                                        variants, cross-venue; WiSE-FT models from `wiseft_model` rows), each checked
                                        against the verified ledger row (and FINAL.json's own file hashes), plus the merged
                                        A0 lists file; MODELS_MANIFEST.json + SHA256SUMS.  New version = new build folder.
                                        Prints `kaggle datasets create` (first) or `datasets version`; NEVER --public.
  dataset-recorded --folder F        record that F was pushed as the dataset's next version (after you ran the command)
  cpu  [--session c001] [--tasks e1:A3_1101,e3b:A0,...] [--hours 9.5] [--build]
                                     C: Kaggle CPU session: E1, E3b, E3c singles (eval_models_kaggle.py MODE cpu)
  t4   [--session t001] [--tasks e2:A1_1106:s1106_d9_p0.001,e3a:A0,...] [--quota-h H] [--build]
                                     D: Kaggle T4 x2 session: frozen E2 (whole lists) + E3a/E5 (MODE t4)
  --account2                         t4, recorded, abandon, collect: a session of the SECOND Kaggle account (E2 pairs and
                                        E3a/E5 of fine-tuned models only; used through orchestrator/tools/account2.py
                                        eval-*; a task is never built while it is in an open session of the other account).  Its
                                        rows are kaggle_eval_*_account2; its claims and finished pairs are the common rows;
                                        its GPU rule (one session at a time, quota given by --quota-h) is its own.
  --reserve-h H                      t4, recorded (first account): H hours of quota are left aside for training runs
                                        of the queue (at least 2.6 h per run pushed and not resolved), so the session
                                        may run beside them; it counts on the quota minus H and ends by itself in time.
                                        Quota a T4 session needs: min(max(1.25 x expected, 11.25), 1.25 x expected + 1.0).
  recorded --session S              record the push of a built session (re-checks claims, other GPU sessions, quota);
                                        the claim that keeps its E2 pairs off Google Cloud is written at --build
  abandon --session S --reason TEXT  close a built session that was never pushed or produced nothing; release its claims
  collect --session S --path runs/kaggle_eval/<S>/attempt1     record finished tasks (hashes, statuses; nothing else)
  e1-split --label L --reason TEXT [--parts "p1=h1+d9_train;p2=d17"]
                                     record that the E1 of L runs as PARTS (one CPU session each, task ids e1__L__p1 ...,
                                        each an explicit disjoint list of collections; default: E1_SPLIT_MAIN /
                                        E1_SPLIT_SHORT).  After a part failed: give --parts for the collections not done
                                        and not running, with NEW part names.  The parts are merged by merge_e1_parts.py
                                        into one file identical to a full run's (results order, summary).

E1 parts (2026-12-08, session c006: the full E1 of A3_1101 was stopped at its 10.75-h deadline): `--tasks e1:L:p2` builds
the part p2 of L's latest e1_split_decided row; a full E1 is never built for a label with a split decision; parts never
overlap a done or running part of the same label.  `collect` records the status of every task not done and, for a FULL
E1 stopped at the deadline (killed_at_deadline), appends an e1_split_decided row with the default split, so that it is
rebuilt as parts (never retried whole).  A part that is not done is never merged and never rebuilt automatically.
An E1 task collected not ok (status from the collected row, or for rows collected before 2026-12-08 from the session's
SESSION_MANIFEST.json), or an E1 part of a session abandoned after its push, is never built again automatically, and
by hand only with --rebuild-failed (recorded in the built row as rebuild_of_not_ok).
Sessions holding an E1 part are padded by the notebook to the end of their deadline (not to 4 h): their length is the
same whether the part finished early, late or was stopped (eval_models_kaggle.py pad_target_h).

Without --tasks the next tasks are chosen automatically: CPU = E1 of A3/A2 (H1 primary) by seed, then E1 of the other
models (for a label with a split decision: its next part not done, not running and not failed), then E3b (30 main
models + A0, Section 5.6 L445-446), then E3c singles (A3_1101, A2_1101); T4 = the E2 pairs
Google Cloud will not reach, taken from the END of eval_queue.py's priority order (P4 of A1, then A4, then A5, latest
seeds first; the two venues meet in the middle and never run the same pair), then E3a/E5 (31 models) to fill the GPUs.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_queue as Q  # noqa: E402

USER = "KAGGLE_ACCOUNT"
DATASET = USER + "/ideaa-p6-eval-models"
INPUTS = USER + "/ideaa-p6-study-inputs"
NV_WEIGHTS = USER + "/ideaa-nvidia-ising-weights"
NB_REL = "kaggle/notebook_eval_models/eval_models_kaggle.py"
PUSH_TIMEOUT_S = 41400
A0 = {"file": Q.A0_WEIGHTS_NAME, "sha256": Q.A0_WEIGHTS_SHA, "kind": "released"}
EXP_T4 = {(9, "0.006"): 0.25, (9, "0.003"): 0.6, (9, "0.0015"): 3.4, (9, "0.001"): 6.0, (11, "0.003"): 0.8,
          (13, "0.003"): 1.5, (17, "0.003"): 3.5, (21, "0.003"): 7.0}
EXP = {"e3a": 0.8, "e1:main": 2.0, "e1:short": 1.0, "e3b": 0.6, "singles": 0.6}
T4_SESSION_H, CPU_SESSION_H, T4_QUOTA_NEED_H = 10.0, 9.5, 11.25
T4_SHORT_MARGIN_H = 1.0     # a T4 session shorter than the hard deadline: 1.25 x expected + this (see t4_quota_need)
TRAIN_RESERVE_H = 2.6       # quota left aside for ONE Kaggle training run of the queue (1.25 x about 2.1 h)
# A session of the SECOND Kaggle account (--account2; built, pushed and collected through account2.py).  Its rows carry
# another event name (kaggle_eval_built_account2, ...), so the unattended loop of the first account (auto_dispatch.py)
# never sees it; the claims and the finished pairs are the common rows.  Its kernel and its inputs are written with a
# placeholder in place of the account's name; account2.py puts the name into the private build folder when it pushes.
ACCOUNT2, SUFFIX2, A0_PUSH2 = "ACCOUNT2", "_account2", "e2_a0_push_account2"


# ======================================================================================== local model files
def local_files(ctx):
    """label -> {weights, final, kind, sha256, job}: local copies of the verified evaluable models, checked."""
    mods = Q.models(ctx)
    rows = {r.get("job"): r for r in Q.read_jsonl(ctx.train_ledger) if r.get("event") == "verified"}
    wise = {r["label"]: r for r in Q.read_jsonl(ctx.eval_ledger) if r.get("event") == "wiseft_model"}
    out, problems = {}, []
    for lab, m in sorted(mods.items()):
        if m["kind"] == "wiseft":
            w = os.path.join(ctx.root, *str(wise.get(lab, {}).get("local_path", "")).split("/"))
            fin = os.path.join(os.path.dirname(w), "WISEFT_DONE.json")
        else:
            base = os.path.join(ctx.root, *str(rows[m["model_job"]].get("path", "")).replace("\\", "/").split("/"))
            sub = ("p6run", "ckpt", "final") if m["kind"] == "rep" else ("final",)
            w = os.path.join(base, *sub, "ema_fp16.safetensors")
            fin = os.path.join(base, *sub, "FINAL.json")
        if not os.path.isfile(w) or Q.sha256_file(w) != m["weights_sha256"]:
            problems.append("%s: local weights missing or not the ledger's SHA-256" % lab)
            continue
        if m["kind"] != "wiseft":
            try:
                F = json.load(open(fin, encoding="utf-8"))
                if F["hashes"]["files_sha256"]["ema_fp16.safetensors"] != m["weights_sha256"]:
                    raise ValueError
            except Exception:  # noqa: BLE001
                problems.append("%s: FINAL.json missing or does not list the weights' SHA-256" % lab)
                continue
        out[lab] = {"weights": w, "final": fin if os.path.isfile(fin) else None, "kind": m["kind"],
                    "sha256": m["weights_sha256"], "job": m["model_job"], "seed": m["seed"], "arm": m["arm"]}
    return out, problems


def dataset_state(ctx):
    rows = [r for r in Q.read_jsonl(ctx.eval_ledger) if r.get("event") == "kaggle_eval_dataset"]
    return rows[-1] if rows else None


def cmd_dataset(ctx, a):
    files, problems = local_files(ctx)
    for p in problems:
        print("SKIPPED: " + p)
    a0 = Q.a0_state(ctx)
    last = dataset_state(ctx)
    ver = (last or {}).get("version", 0) + 1
    folder = os.path.join(ctx.root, "kaggle", "dataset_eval_models", "build", "v%d" % ver)
    print("dataset %s version %d: %d model(s): %s; A0 lists: %s" % (DATASET, ver, len(files), ", ".join(sorted(files)) or "-",
                                                                 "%d list(s)" % len(a0["npz"]) if a0 else "none"))
    if not files and not a0:
        print("nothing to put in the dataset yet")
        return 0
    if not a.build:
        print("(nothing written: add --build to create %s)" % os.path.relpath(folder, ctx.root))
        return 0
    if os.path.exists(folder):
        raise Q.Refused("%s exists already" % folder)
    os.makedirs(folder)
    man = {"what": "PRIVATE. Fine-tuned models of the preregistered study (NVIDIA Open Model License; never public) and "
                   "A0's merged E2 lists (sealed content; do not open)", "version": ver, "models": {}, "lists": None}
    for lab, f in sorted(files.items()):
        shutil.copyfile(f["weights"], os.path.join(folder, "%s__ema_fp16.safetensors" % lab))
        rec = {"job": f["job"], "kind": f["kind"], "seed": f["seed"], "arm": f["arm"], "ema_fp16_sha256": f["sha256"]}
        if f["final"]:
            nm = "%s__%s" % (lab, "WISEFT_DONE.json" if f["kind"] == "wiseft" else "FINAL.json")
            shutil.copyfile(f["final"], os.path.join(folder, nm))
            rec["record_file"], rec["record_sha256"] = nm, Q.sha256_file(f["final"])
        man["models"][lab] = rec
    if a0:
        nm = "e2_lists__%s.dat" % a0["lists_sha"][:16]     # review m2: not previewed by Kaggle; same bytes and hash
        shutil.copyfile(a0["lists_path"], os.path.join(folder, nm))
        man["lists"] = {"file": nm, "sha256": a0["lists_sha"], "keys": sorted(a0["npz"])}
    with open(os.path.join(folder, "LICENSE_NOTE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("Private research data. The *.safetensors files are derived from NVIDIA's released model and are "
                "Licensed by NVIDIA Corporation under the NVIDIA Open Model License. Not for redistribution.\n")
    with open(os.path.join(folder, "MODELS_MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    sums = {fn: Q.sha256_file(os.path.join(folder, fn)) for fn in sorted(os.listdir(folder))}
    with open(os.path.join(folder, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join("%s  %s\n" % (h, fn) for fn, h in sums.items()))
    with open(os.path.join(folder, "dataset-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"title": "IdeaA p6 eval models", "id": DATASET, "licenses": [{"name": "other"}]}, f, indent=1)
    rel = os.path.relpath(folder, ctx.root)
    print("built %s (%d files). Push it yourself from that folder (PRIVATE: never add --public):" % (rel, len(sums) + 2))
    if last is None:
        print("  cd %s; python -m kaggle datasets create -p . -q" % rel)
    else:
        print('  cd %s; python -m kaggle datasets version -p . -q -m "v%d: %s"' % (rel, ver, ",".join(sorted(files))))
    print("  (-q: no upload sizes printed. Never browse the dataset's file list on Kaggle: the lists file size grows "
          "with A0's list lengths.)")
    print("then: python -B orchestrator/tools/kaggle_eval.py dataset-recorded --folder %s" % rel)
    return 0


def cmd_dataset_recorded(ctx, a):
    folder = os.path.join(ctx.root, a.folder)
    man = json.load(open(os.path.join(folder, "MODELS_MANIFEST.json"), encoding="utf-8"))
    sums = {}
    for line in open(os.path.join(folder, "SHA256SUMS"), encoding="utf-8"):
        h, fn = line.strip().split("  ", 1)
        if Q.sha256_file(os.path.join(folder, fn)) != h:
            raise Q.Refused("%s changed after the build" % fn)
        sums[fn] = h
    Q.append_eval(ctx, "kaggle_eval_dataset", dataset=DATASET, version=man["version"], folder=a.folder.replace("\\", "/"),
                  models={k: v["ema_fp16_sha256"] for k, v in man["models"].items()}, lists=man.get("lists"),
                  sha256sums=sums, private=True)
    return 0


# ======================================================================================== sessions
def manifest_statuses(ctx, session):
    """{task id: status} from the collected session's SESSION_MANIFEST.json (runs/kaggle_eval/<S>/attempt1/**; the
    sealed folders are never entered); {} if there is none.  Used for collected rows that carry no not_ok_status."""
    base = os.path.join(ctx.root, "runs", "kaggle_eval", session, "attempt1")
    for r, dirs, fs in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not d.startswith(Q.SEALED))
        if "SESSION_MANIFEST.json" in fs:
            try:
                M = json.load(open(os.path.join(r, "SESSION_MANIFEST.json"), encoding="utf-8"))
                return {t: (rec or {}).get("status") for t, rec in (M.get("tasks") or {}).items()}
            except (OSError, ValueError, AttributeError):
                return {}
    return {}


def sessions(ctx, account2=False):
    """built / pushed / closed (collected or abandoned) sessions, finished task ids, task ids of sessions not closed;
    E1 parts: latest split decision per label, collections of every part ever built, task ids collected not ok.
    With account2: the sessions of the second account (rows kaggle_eval_*_account2); the finished tasks, the E1 split
    decisions and the merges are common to both accounts."""
    sfx = SUFFIX2 if account2 else ""
    built, pushes, closed, done = {}, {}, set(), set()
    splits, part_cols, not_ok = {}, {}, {}
    for r in Q.read_jsonl(ctx.eval_ledger):
        e = r.get("event")
        if e == "kaggle_eval_built" + sfx:
            built[r["session"]] = r
            part_cols.update(r.get("e1_parts") or {})
        elif e == "kaggle_eval_push" + sfx:
            pushes[r["session"]] = r
        elif e in ("kaggle_eval_collected" + sfx, "kaggle_eval_abandoned" + sfx):
            closed.add(r["session"])
            sts = r.get("not_ok_status")
            if r.get("not_ok") and sts is None:         # review B1: rows collected before 2026-12-08 (e.g. c006)
                sts = manifest_statuses(ctx, r["session"])
            for t in r.get("not_ok") or []:
                not_ok[t] = str((sts or {}).get(t) or "not ok")
            if e == "kaggle_eval_abandoned" + sfx and r.get("forced_after_push"):
                # review m1: an E1 PART of a session abandoned after its push may have run: never rebuilt
                # automatically (a never-pushed session ran nothing and is rebuilt, as before)
                for t in (built.get(r["session"]) or {}).get("task_ids", []):
                    if re.match(r"^e1__.+__p\d{1,2}$", t):
                        not_ok[t] = "abandoned after push"
        elif e == "kaggle_eval_task_done":
            done.add(r["task"])
        elif e == "e2_model_pair_done":
            done.add("e2__%s__%s" % (r["label"], r["key"]))
        elif e == "e1_split_decided":
            splits[r["label"]] = r
        elif e == "e1_parts_merged":                    # the merged file stands for the full E1 of the label
            done.add(r["task"])
    for t in done:
        not_ok.pop(t, None)
    open_tasks = {t for s, r in built.items() if s not in closed for t in r.get("task_ids", [])}
    return {"built": built, "pushed": pushes, "closed": closed, "done": done, "open_tasks": open_tasks,
            "splits": splits, "part_cols": part_cols, "not_ok": not_ok}


def model_table(ds, labels):
    tab = {}
    for lab in labels:
        base = re.sub(r"_T4d$", "", lab)
        if base == "A0":
            tab[lab] = dict(A0)
        else:
            tab[lab] = {"file": "%s__ema_fp16.safetensors" % base, "sha256": ds["models"][base], "kind": "finetuned"}
    return tab


def task_id(t):
    return ("%s__%s" % (t["kind"], t["label"]) + ("__%s" % t["key"] if t.get("key") else "")
            + ("__%s" % t["part"] if t.get("part") else ""))


SHORT = ("h1", "d9_train", "d9_val", "d9_test")
# the collections of a full ("main", --collections omitted) run of e1_certified.py: build_items with --a5v3 omitted (as
# the notebook runs it: controls_a5v3 never present) gives d9_<split part> for the 490 d = 9 cases (strata are a field of
# the d9_val / d9_test items, not collections), h1, and d11 / d13_c / d13_heldout / d13_seen / d17 / d21 (d = 13 X:21410
# excluded, the set in both d = 13 files once).  Equal to MAIN_COLLECTIONS of eval_models_kaggle.py (post_check).
MAIN_E1 = ("h1", "d9_train", "d9_val", "d9_test", "d11", "d13_c", "d13_heldout", "d13_seen", "d17", "d21")
# Default split of a main E1 into three CPU sessions (2026-12-08), by distance, collections being the smallest unit:
#   p1  all of d = 9 (H1, the primary test, and the d = 9 splits): 1,090 sets, the cheapest proofs (~5 s each, A0 tests)
#   p2  d = 11, the three d = 13 classes and d = 21: 11 + 183 + 66 sets
#   p3  d = 17 alone: 256 sets, the largest block of slow proofs
# A proof's cost grows with the volume (~d^3); if every set needed one, the weights (d = 9 units) would be about
# p1 1,090, p2 1,410, p3 1,725 (with ~d^4: 1,090 / 2,765 / 3,254); d = 17 cannot be split further by --collections.
E1_SPLIT_MAIN = (("p1", ("h1", "d9_train", "d9_val", "d9_test")),
                 ("p2", ("d11", "d13_c", "d13_heldout", "d13_seen", "d21")),
                 ("p3", ("d17",)))
E1_SPLIT_SHORT = (("p1", ("h1",)), ("p2", ("d9_train", "d9_val", "d9_test")))
PART_RE = re.compile(r"^p\d{1,2}$")


def ds_kind(ds, lab):
    if lab == "A0":
        return "released"
    m = re.match(r"^(A[1-5])_\d{4}$", lab)
    return "main" if m else "other"


def e1_required(ds, lab):
    """the collections of the full E1 of `lab` (what the merged file must cover exactly)."""
    return list(MAIN_E1) if ds_kind(ds, lab) == "main" else list(SHORT)


def e1_parts_of(S, lab):
    """{task id: collections} of every E1 part of `lab` ever built."""
    rx = re.compile(r"^e1__%s__(p\d{1,2})$" % re.escape(lab))
    return {tid: list(c) for tid, c in S["part_cols"].items() if rx.match(tid)}


def e1_task_problems(S, ds, t, rebuild_failed=False):
    """review of an E1 task before it is built: a part only while the full E1 is neither done nor running, never
    overlapping a done or running part, with the collections its split decision gives; a full E1 never for a label that
    is split (or has parts done or running); a task collected not ok (or a part abandoned after its push) only with
    --rebuild-failed (review B1/m1: a human decides)."""
    lab, tid = t["label"], t["id"]
    full = "e1__%s" % lab
    parts = e1_parts_of(S, lab)
    live = {p: c for p, c in parts.items() if p != tid and (p in S["done"] or p in S["open_tasks"])}
    probs = []
    if tid in S["not_ok"] and not rebuild_failed:
        probs.append("%s ended not ok before (%s): record a split (e1-split) or rebuild it explicitly with "
                     "--rebuild-failed" % (tid, S["not_ok"][tid]))
    if not t.get("part"):
        if lab in S["splits"] or live:
            probs.append("E1 of %s is split into parts (e1_split_decided) or has parts done/running: build its parts"
                         % lab)
        return probs
    if lab.endswith("_T4d") or lab == "A0":
        probs.append("%s: no E1 parts for %s" % (tid, lab))
    if full in S["done"] or full in S["open_tasks"]:
        probs.append("%s: the full E1 of %s is done (or merged) or in an open session" % (tid, lab))
    cols = list(t.get("collections") or [])
    req = e1_required(ds, lab)
    if not cols or len(set(cols)) != len(cols) or not set(cols) <= set(req):
        probs.append("%s: collections must be distinct, non-empty and among %s" % (tid, req))
    if tid in parts and sorted(parts[tid]) != sorted(cols):
        probs.append("%s was built before with other collections" % tid)
    for p, c in sorted(live.items()):
        if set(c) & set(cols):
            probs.append("%s overlaps %s (done or running) on %s" % (tid, p, sorted(set(c) & set(cols))))
    dec = S["splits"].get(lab)
    want = {x["part"]: x["collections"] for x in (dec or {}).get("parts", [])}
    if t["part"] not in want or sorted(want[t["part"]]) != sorted(cols):
        probs.append("%s is not a part of the latest e1_split_decided row of %s" % (tid, lab))
    return probs


def parse_tasks(spec, ds, splits=None):
    out = []
    for x in [s.strip() for s in spec.split(",") if s.strip()]:
        f = x.split(":")
        t = {"kind": f[0], "label": f[1]}
        if f[0] == "e2":
            t["key"] = f[2]
        if f[0] == "e1" and len(f) > 2:          # e1:LABEL:PART -- a part of the label's latest split decision
            dec = (splits or {}).get(f[1])
            want = {p["part"]: p["collections"] for p in (dec or {}).get("parts", [])}
            if f[2] not in want:
                raise Q.Refused("%s: no part %s in the latest e1_split_decided row of %s (record it with e1-split)"
                                % (x, f[2], f[1]))
            t["part"], t["collections"] = f[2], list(want[f[2]])
        elif f[0] == "e1":                       # *_T4d: check (d) of Section 8.8, H1 only (Q2, if decided so)
            t["collections"] = ["h1"] if f[1].endswith("_T4d") else (None if ds_kind(ds, f[1]) == "main" else list(SHORT))
        t["id"] = task_id(t)
        out.append(t)
    return out


def exp_h(ctx, t):
    if t["kind"] == "e2":
        return EXP_T4[Q.registered_lists(ctx)[t["key"]][1:]]
    if t["kind"] == "e1":
        return EXP["e1:main" if t.get("collections") is None else "e1:short"]
    return EXP[t["kind"]]


def auto_cpu(ds, done, busy, hours, S=None):
    """Review B1: ONE E1 task per CPU session (its run time would reveal how many sets the model fixes); sessions
    without E1 pack E3b / singles tasks (whose time does not depend on the outcome) up to `hours`.
    A label with a split decision (S["splits"]) gets its next part instead of the full E1: not done, not running and
    not collected not-ok (a failed part is never rebuilt automatically: a human records a new split)."""
    splits, not_ok = (S or {}).get("splits") or {}, (S or {}).get("not_ok") or {}
    labs = sorted(ds["models"], key=lambda l: (0 if l.split("_")[0] in ("A3", "A2") and ds_kind(ds, l) == "main" else 1,
                                               l.split("_")[1] if "_" in l else "", l))
    for lab in labs:
        if lab in splits:
            if "e1__%s" % lab in done or "e1__%s" % lab in busy:
                continue
            for p in splits[lab].get("parts", []):
                t = {"kind": "e1", "label": lab, "part": p["part"], "collections": list(p["collections"])}
                t["id"] = task_id(t)
                if t["id"] not in done and t["id"] not in busy and t["id"] not in not_ok:
                    return [t], EXP["e1:short"]
            continue
        t = {"kind": "e1", "label": lab, "collections": None if ds_kind(ds, lab) == "main" else list(SHORT)}
        t["id"] = task_id(t)
        # review B1 (2026-12-08): a full E1 collected not ok (e.g. c006, killed at the deadline) is never retried
        # whole automatically; a human records a split (e1-split) or rebuilds it explicitly (--rebuild-failed)
        if t["id"] not in done and t["id"] not in busy and t["id"] not in not_ok:
            return [t], EXP["e1:main" if t["collections"] is None else "e1:short"]
    cand = [{"kind": "e3b", "label": lab} for lab in ["A0"] + [l for l in sorted(ds["models"]) if ds_kind(ds, l) == "main"]]
    cand += [{"kind": "singles", "label": lab} for lab in ("A3_1101", "A2_1101") if lab in ds["models"]]
    tasks, h = [], 0.0
    for t in cand:
        t["id"] = task_id(t)
        if t["id"] in done or t["id"] in busy:
            continue
        if h + EXP[t["kind"]] > hours:
            break
        tasks.append(t)
        h += EXP[t["kind"]]
    return tasks, h


def auto_t4(ctx, ds, done, busy):
    """E2 pairs from the END of eval_queue's order (P4 A1 -> A4 -> A5, latest seeds first) that are not done, not claimed
    and not in an open Google Cloud job, then E3a (31 models) to fill the two GPUs (bins of <= 10 h)."""
    st = Q.eval_state(ctx)
    taken = set(st["done"]) | set(st["claimed"]) | Q.open_pairs(st)
    reg = Q.registered_lists(ctx)
    keys = set((ds.get("lists") or {}).get("keys", []))
    p4 = []
    for lab in ds["models"]:
        m = re.match(r"^(A1|A4|A5)_(\d{4})$", lab)
        if not m:
            continue
        for key, (s, d, p) in reg.items():
            if s == int(m.group(2)) and d == 9 and p in ("0.0015", "0.001") and key in keys:
                p4.append(({"kind": "e2", "label": lab, "key": key}, EXP_T4[(d, p)],
                           ({"A1": 0, "A4": 1, "A5": 2}[m.group(1)], -s, p)))
    cand = [(t, e) for t, e, _o in sorted(p4, key=lambda x: x[2]) if "%s:%s" % (t["label"], t["key"]) not in taken]
    cand += [({"kind": "e3a", "label": lab}, EXP["e3a"]) for lab in ["A0"] + [l for l in sorted(ds["models"])
                                                                              if ds_kind(ds, l) == "main"]]
    bins, load = {"p0": [], "p1": []}, {"p0": 0.0, "p1": 0.0}
    for t, e in cand:
        t["id"] = task_id(t)
        if t["id"] in done or t["id"] in busy:
            continue
        g = min(load, key=load.get)
        if load[g] + e > T4_SESSION_H:
            continue
        bins[g].append(t)
        load[g] += e
    return bins, load


def dataset_ready(a):
    """Review m5: after `datasets version`, no session is built until Kaggle reports the dataset ready."""
    if a.dataset_ready:
        return True, "given by --dataset-ready"
    try:
        p = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "status", DATASET], capture_output=True,
                           text=True, timeout=120)
        lines = [l.strip().lower() for l in (p.stdout or "").splitlines() if l.strip()]
        ok = p.returncode == 0 and bool(lines) and lines[-1] == "ready"        # exactly "ready" (not "already ...")
        return ok, (lines[-1][-80:] if lines else "no answer")
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__


def e2_pair_problems(ctx, pairs, own_session=None):
    """Review M1: an E2 pair may go to a Kaggle session only if it is not done, not claimed by another session and not
    in an open Google Cloud job."""
    st = Q.eval_state(ctx)
    gcp = Q.open_pairs(st)
    probs = []
    for p in pairs:
        if p in st["done"]:
            probs.append("%s is done already" % p)
        elif p in gcp:
            probs.append("%s is in an open Google Cloud job" % p)
        elif p in st["claimed"] and st["claimed"][p] != own_session:
            probs.append("%s is claimed by %s" % (p, st["claimed"][p]))
        elif own_session is not None and st["claimed"].get(p) != own_session:
            probs.append("%s is no longer claimed by %s" % (p, own_session))
    return probs


def build_session(ctx, a, mode):
    acc2 = bool(getattr(a, "account2", False))
    ds = dataset_state(ctx)
    if not ds:
        raise Q.Refused("no kaggle_eval_dataset row: build and push the dataset first (dataset --build)")
    if acc2 and (mode != "t4" or not a.tasks or not a.dataset_ready):
        raise Q.Refused("a session of the second account is built through account2.py eval-build: a T4 session with "
                        "--tasks, after that program compared the account's private copy of the recorded dataset "
                        "version with the local files (--dataset-ready)")
    ok, why = dataset_ready(a)
    if not ok:
        raise Q.Refused("Kaggle does not report the dataset %s ready (%s); wait after `datasets version`" % (DATASET, why))
    S = sessions(ctx, acc2)
    other_open = sessions(ctx, not acc2)["open_tasks"]     # tasks in open sessions of the OTHER account (2026-12-13:
    pre = "s2t" if acc2 else ("c" if mode == "cpu" else "t")   # E3a may run under either; a task runs once)
    n = 1 + sum(1 for s in S["built"] if s.startswith(pre))
    sess = a.session or ("%s%03d" % (pre, n))
    if sess in S["built"]:
        raise Q.Refused("session %s was built already" % sess)
    if mode == "cpu":
        if a.tasks:
            ts = parse_tasks(a.tasks, ds, S["splits"])
            if any(t["kind"] == "e1" for t in ts) and len(ts) != 1:
                raise Q.Refused("an E1 task runs alone in its CPU session (review B1)")
            tasks = {"p0": ts}
        else:
            tasks = {"p0": auto_cpu(ds, S["done"], S["open_tasks"], a.hours, S)[0]}
        tasks["p1"] = []
    elif a.tasks:
        tasks, load = {"p0": [], "p1": []}, {"p0": 0.0, "p1": 0.0}
        ts = parse_tasks(a.tasks, ds, S["splits"])
        if any(t.get("part") for t in ts):
            raise Q.Refused("E1 parts run in CPU sessions only")
        if any(t["kind"] == "e1" for t in ts) and len(ts) != 1:
            raise Q.Refused("the check (d) E1 runs ALONE in its T4 session (padded like a CPU session; it costs ~11 h of "
                            "GPU quota): review 2026-12-07 (3)")
        if acc2 and any(t["kind"] not in ("e2", "e3a") or t["label"] == "A0" or t["label"].endswith("_T4d")
                        for t in ts):
            raise Q.Refused("the second account runs E2 pairs and E3a of fine-tuned models only")
        for t in ts:
            g = min(load, key=load.get)
            tasks[g].append(t)
            load[g] += exp_h(ctx, t)
    else:
        tasks = auto_t4(ctx, ds, S["done"], S["open_tasks"] | other_open)[0]
    allt = tasks["p0"] + tasks["p1"]
    if not allt:
        print("nothing to run in a %s session now" % mode)
        return None
    bad = [t["id"] for t in allt if t["id"] in S["done"] or t["id"] in S["open_tasks"] or t["id"] in other_open]
    if bad:
        raise Q.Refused("tasks done or in an open session (of either account): %s" % bad)
    rb = bool(getattr(a, "rebuild_failed", False))
    probs = [p for t in allt if t["kind"] == "e1" and not t["label"].endswith("_T4d")
             for p in e1_task_problems(S, ds, t, rebuild_failed=rb)]
    if probs:
        raise Q.Refused("; ".join(probs))
    rebuilt = sorted(t["id"] for t in allt if t["id"] in S["not_ok"])
    pairs = ["%s:%s" % (t["label"], t["key"]) for t in allt if t["kind"] == "e2" and not t["label"].endswith("_T4d")]
    probs = e2_pair_problems(ctx, pairs)
    if probs:
        raise Q.Refused("; ".join(probs))
    labels = sorted({t["label"] for t in allt})
    for lab in labels:
        base = re.sub(r"_T4d$", "", lab)
        if base != "A0" and base not in ds["models"]:
            raise Q.Refused("%s is not in the recorded dataset version %s" % (base, ds["version"]))
    exp = max(sum(exp_h(ctx, t) for t in tasks[g]) for g in ("p0", "p1")) if mode == "t4" else None
    return {"session": sess, "tasks": tasks, "models": model_table(ds, labels), "lists": (
        {"file": ds["lists"]["file"], "sha256": ds["lists"]["sha256"]} if mode == "t4" and ds.get("lists") else None),
            "dataset_version": ds["version"], "expected_h": exp, "e2_pairs": pairs,
            "rebuild_of_not_ok": [t for t in rebuilt if t.startswith("e1__")]}


def read_quota(a):
    if a.quota_h is not None:
        return a.quota_h
    try:
        p = subprocess.run([sys.executable, "-m", "kaggle", "quota"], capture_output=True, text=True, timeout=120)
        m = re.search(r"^\s*GPU\s+([\d.]+)\s*h\s+([\d.]+)\s*h\b", p.stdout or "", flags=re.M)
        return float(m.group(2)) if (p.returncode == 0 and m) else None
    except Exception:  # noqa: BLE001
        return None


def t4_quota_need(expected_h):
    """Hours of GPU quota a T4 session needs.  The notebook ends its lists at min(10.75, quota - 0.5) h (its QUOTA_H
    is the quota this program hands it) and starts no list that would not end before that.  So a session whose GPUs
    carry at most expected_h needs 1.25 x expected + 1.0 h (0.5 h for the set-up and the start guard, 0.5 h kept
    under the quota), and never more than the first rule, max(1.25 x expected, hard deadline 10.75 + 0.5)."""
    e = expected_h or 0
    return min(max(1.25 * e, T4_QUOTA_NEED_H), 1.25 * e + T4_SHORT_MARGIN_H)


QUOTA_RULE = "min(max(1.25 x expected, deadline 10.75 + 0.5), 1.25 x expected + 1.0)"


def reserve_of(a):
    return float(getattr(a, "reserve_h", None) or 0.0)


def preconditions_t4(ctx, a, expected_h, own_session=None, account2=False):
    """Review M3: one Kaggle GPU session at a time -- no other T4 evaluation session built and not closed, every A0 E2
    session pushed so far already downloaded and merged, no unresolved Kaggle training push -- and enough quota.
    A T4 session may run beside training runs of the queue only when their hours are left aside (--reserve-h, at
    least TRAIN_RESERVE_H per unresolved run): the quota this session counts on, and the QUOTA_H its notebook gets,
    is the quota read minus that reserve, so the session ends by itself before it touches those hours.
    With account2 the same rule for the second account, whose GPU is another one: no other T4 evaluation session of
    that account built and not closed, every A0 E2 session pushed under it already downloaded, and enough quota --
    the quota is GIVEN (--quota-h; account2.py reads it), this program never asks Kaggle about that account."""
    probs = []
    if account2:
        S = sessions(ctx, True)
        other = [s for s, r in S["built"].items() if r.get("mode") == "t4" and s not in S["closed"] and s != own_session]
        if other:
            probs.append("another T4 evaluation session of the second account is built and not collected/abandoned: %s"
                         % other)
        a0_open = sorted({int(r["session"]) for r in Q.read_jsonl(ctx.eval_ledger) if r.get("event") == A0_PUSH2
                          if not os.path.isdir(os.path.join(ctx.root, "runs", "e2_a0", "session%d" % int(r["session"]),
                                                            "attempt1"))})
        if a0_open:
            probs.append("A0 E2 session(s) %s of the second account pushed but not yet downloaded (may still run)"
                         % a0_open)
        q = a.quota_h
        need = t4_quota_need(expected_h)
        if q is None:
            probs.append("the second account's GPU quota must be given (--quota-h, as account2.py reads it)")
        elif q < need:
            probs.append("Kaggle GPU quota %.2f h < %.2f h needed (%s)" % (q, need, QUOTA_RULE))
        return probs, q
    reserve = reserve_of(a)
    if reserve < 0:
        probs.append("--reserve-h cannot be negative")
    pushed = {}
    for r in Q.read_jsonl(ctx.train_ledger):
        if r.get("event") == "push":
            pushed[r.get("job")] = r
        elif r.get("event") in ("verified", "smoke_verified", "failed"):
            pushed.pop(r.get("job"), None)
    act = [j for j, r in pushed.items() if r.get("venue") == "kaggle-t4x2"]
    if act and reserve < TRAIN_RESERVE_H * len(act):
        probs.append("a Kaggle training run of the queue is pushed and not resolved: %s (a T4 session may run beside "
                     "it only with its hours left aside: --reserve-h, at least %.1f h per run)" % (act, TRAIN_RESERVE_H))
    S = sessions(ctx)
    other = [s for s, r in S["built"].items() if r.get("mode") == "t4" and s not in S["closed"] and s != own_session]
    if other:
        probs.append("another T4 evaluation session is built and not collected/abandoned: %s" % other)
    rows = Q.read_jsonl(ctx.eval_ledger)
    merged = " ".join(" ".join(r.get("sessions", [])).replace("\\", "/") for r in rows if r.get("event") == "e2_a0_merged")
    a0_open = sorted({int(r["session"]) for r in rows if r.get("event") == "e2_a0_push"
                      if not re.search(r"/session%d/" % int(r["session"]), merged + "/")})
    if a0_open:
        probs.append("A0 E2 session(s) %s pushed but not yet downloaded and merged (may still run)" % a0_open)
    q = read_quota(a)
    need = t4_quota_need(expected_h)
    if q is None:
        probs.append("Kaggle GPU quota unreadable: give --quota-h after checking `python -m kaggle quota`")
    else:
        q = round(q - reserve, 2)                       # what is left for THIS session (its notebook's QUOTA_H)
        if q < need:
            probs.append("Kaggle GPU quota %.2f h%s < %.2f h needed (%s)"
                         % (q, " (after the reserve of %.2f h)" % reserve if reserve else "", need, QUOTA_RULE))
    return probs, q


def write_session(ctx, s, mode, account2=False):
    owner = ACCOUNT2 if account2 else USER
    src = open(os.path.join(ctx.root, *NB_REL.split("/")), encoding="utf-8").read()
    block = ("# ---- BEGIN SESSION (written by orchestrator/tools/kaggle_eval.py) ------------------------------------------------\n"
             "MODE = %r\nSESSION = %r\nQUOTA_H = %r\nTASKS = %s\nMODELS = %s\nLISTS = %s\n"
             "# ---- END SESSION ------------------------------------------------------------------------------------------------\n"
             % (mode, s["session"], s.get("quota_h"), json.dumps(s["tasks"], indent=1, sort_keys=True).replace("null", "None"),
                json.dumps(s["models"], indent=1, sort_keys=True), repr(s["lists"])))
    i, j = src.index("# ---- BEGIN SESSION"), src.index("# ---- END SESSION")
    j = src.index("\n", j) + 1
    out = src[:i] + block + src[j:]
    folder = os.path.join(ctx.root, "kaggle", "notebook_eval_models", "build", s["session"])
    if os.path.exists(folder):
        raise Q.Refused("%s exists already" % folder)
    compile(out, "eval_models_kaggle.py", "exec")
    os.makedirs(folder)
    with open(os.path.join(folder, "eval_models_kaggle.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    srcs = [INPUTS, DATASET] + ([NV_WEIGHTS] if "A0" in s["models"] else [])
    if account2:                                        # that account's own private copies (account2.py)
        srcs = ["%s/%s" % (owner, x.split("/", 1)[1]) for x in (INPUTS, DATASET)]
    meta = {"id": "%s/ideaa-evalm-%s" % (owner, s["session"]), "title": "IdeaA evalm %s" % s["session"],
            "code_file": "eval_models_kaggle.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": mode == "t4", "enable_tpu": False, "enable_internet": True, "dataset_sources": srcs,
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if mode == "t4":
        meta["machine_shape"] = "NvidiaTeslaT4"
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f)
    row = {"session": s["session"], "mode": mode, "kernel": meta["id"], "private": True,
           "folder": os.path.relpath(folder, ctx.root).replace("\\", "/"),
           "script_sha256": Q.sha256_file(os.path.join(folder, "eval_models_kaggle.py")),
           "task_ids": [t["id"] for v in s["tasks"].values() for t in v], "dataset_version": s["dataset_version"],
           "expected_h": s["expected_h"], "quota_h_at_build": s.get("quota_h"), "e2_pairs": s["e2_pairs"],
           "models_table": s["models"], "lists_table": s["lists"]}
    if account2:
        row["account"] = "second"
    parts = {t["id"]: list(t["collections"]) for v in s["tasks"].values() for t in v if t.get("part")}
    if parts:                                           # E1 parts: their collections, explicit in the ledger
        row["e1_parts"] = parts
    if s.get("rebuild_of_not_ok"):                      # an E1 rebuilt after it ended not ok (--rebuild-failed)
        row["rebuild_of_not_ok"] = s["rebuild_of_not_ok"]
    return folder, meta, row


def cmd_session(ctx, a, mode):
    acc2 = bool(getattr(a, "account2", False))
    s = build_session(ctx, a, mode)
    if not s:
        return 0
    print("session %s (%s), dataset version %s:" % (s["session"], mode, s["dataset_version"]))
    for g in ("p0", "p1"):
        for t in s["tasks"][g]:
            print("  %s  %s%s" % (g, t["id"], "  collections %s" % ",".join(t["collections"]) if t.get("part") else ""))
    if mode == "t4":
        probs, s["quota_h"] = preconditions_t4(ctx, a, s["expected_h"], account2=acc2)
        for p in probs:
            print("REFUSED: " + p)
        if probs:
            return 3
    if not a.build:
        print("(nothing written: add --build)")
        return 0
    folder, meta, row = write_session(ctx, s, mode, account2=acc2)
    if mode == "t4" and not acc2 and reserve_of(a) > 0:   # hours left aside for training runs of the queue
        row["quota_reserve_h"] = reserve_of(a)
    Q.append_eval(ctx, "kaggle_eval_built" + (SUFFIX2 if acc2 else ""), **row)
    if s["e2_pairs"]:                                   # review M1: the claim is written at build time
        Q.append_eval(ctx, "e2_model_kaggle_claim", session=s["session"], pairs=s["e2_pairs"],
                      program="eval_programs/e2_ler.py (frozen)", program_sha256=Q.REGISTERED["audit/eval_programs/e2_ler.py"])
    rel = os.path.relpath(folder, ctx.root)
    if acc2:
        print("built %s for the second account (private kernel). Push, wait and collect it with "
              "orchestrator/tools/account2.py: eval-push, eval-wait, eval-collect --eval-session %s" % (rel, s["session"]))
        print("if it is never pushed or produces nothing: kaggle_eval.py abandon --account2 --session %s --reason TEXT"
              % s["session"])
        print("BLIND: never open the kernel's Output tab on Kaggle and never list file sizes inside SEALED_DO_NOT_OPEN/ "
              "(sizes and times there reflect results); read only SESSION_MANIFEST.json, kernel_log.txt, FILES.sha256.")
        return 0
    print("built %s. Push it yourself (private kernel):" % rel)
    if mode == "t4":
        print("  cd %s; python -m kaggle kernels push -p . --accelerator NvidiaTeslaT4 --timeout %d" % (rel, PUSH_TIMEOUT_S))
    else:
        print("  cd %s; python -m kaggle kernels push -p . --timeout %d" % (rel, PUSH_TIMEOUT_S))
    print("then: python -B orchestrator/tools/kaggle_eval.py recorded --session %s" % s["session"])
    print("if it is never pushed or produces nothing: kaggle_eval.py abandon --session %s --reason TEXT" % s["session"])
    print("download later into a NEW folder: python -m kaggle kernels output %s -p runs/kaggle_eval/%s/attempt1.partial"
          " (rename to attempt1 when complete)" % (meta["id"], s["session"]))
    print("BLIND: never open the kernel's Output tab on Kaggle and never list file sizes inside SEALED_DO_NOT_OPEN/ "
          "(sizes and times there reflect results); read only SESSION_MANIFEST.json, kernel_log.txt, FILES.sha256.")
    return 0


def cmd_recorded(ctx, a):
    acc2 = bool(getattr(a, "account2", False))
    S = sessions(ctx, acc2)
    row = S["built"].get(a.session)
    if not row:
        raise Q.Refused("session %s was not built by this tool" % a.session)
    if a.session in S["pushed"] or a.session in S["closed"]:
        raise Q.Refused("push of %s already recorded, or the session is closed" % a.session)
    if Q.sha256_file(os.path.join(ctx.root, row["folder"], "eval_models_kaggle.py")) != row["script_sha256"]:
        raise Q.Refused("the built script changed after the build")
    probs = e2_pair_problems(ctx, row["e2_pairs"], own_session=a.session)
    q = None
    if row["mode"] == "t4":
        p2, q = preconditions_t4(ctx, a, row["expected_h"], own_session=a.session,   # review M3: quota re-read now
                                 account2=acc2)
        probs += p2
    if probs:
        for p in probs:
            print("REFUSED: " + p)
        return 3
    Q.append_eval(ctx, "kaggle_eval_push" + (SUFFIX2 if acc2 else ""), session=a.session, mode=row["mode"],
                  kernel=row["kernel"], script_sha256=row["script_sha256"], task_ids=row["task_ids"],
                  e2_pairs=row["e2_pairs"], quota_h_at_push=q, **({"account": "second"} if acc2 else {}),
                  **({"quota_reserve_h": reserve_of(a)} if (row["mode"] == "t4" and not acc2 and reserve_of(a) > 0) else {}))
    return 0


def release_session_pairs(ctx, session, pairs_ok, reason):
    st = Q.eval_state(ctx)
    rel = sorted(p for p, sess in st["claimed"].items() if sess == session and p not in pairs_ok and p not in st["done"])
    if rel:
        Q.append_eval(ctx, "e2_model_kaggle_release", session=session, pairs=rel, reason=reason)
    return rel


def cmd_abandon(ctx, a):
    """Review M2: a built session that was never pushed, or that produced no usable output, is closed and its claims
    are released (recorded with the reason)."""
    acc2 = bool(getattr(a, "account2", False))
    S = sessions(ctx, acc2)
    if a.session not in S["built"] or a.session in S["closed"]:
        raise Q.Refused("session %s is not an open built session" % a.session)
    if not (a.reason or "").strip():
        raise Q.Refused("abandon needs --reason")
    if a.session in S["pushed"] and not a.force:             # review (6): a pushed session may still be running
        raise Q.Refused("session %s was recorded as pushed: abandon only with --force and a --reason saying it is "
                        "known to have ended (e.g. `kaggle kernels status` reports error/cancelled) without output"
                        % a.session)
    rel = release_session_pairs(ctx, a.session, set(), "abandoned: " + a.reason.strip())
    Q.append_eval(ctx, "kaggle_eval_abandoned" + (SUFFIX2 if acc2 else ""), session=a.session, reason=a.reason.strip(),
                  released=rel, forced_after_push=bool(a.session in S["pushed"]))
    print("session %s abandoned; %d claim(s) released" % (a.session, len(rel)))
    return 0


def cmd_collect(ctx, a):
    path = os.path.join(ctx.root, a.path)
    if path.rstrip("/\\").endswith(".partial"):
        raise Q.Refused("incomplete download (*.partial)")
    acc2 = bool(getattr(a, "account2", False))
    S = sessions(ctx, acc2)
    row = S["built"].get(a.session)
    if not row or a.session not in S["pushed"] or a.session in S["closed"]:
        raise Q.Refused("session not built and pushed by this tool, or already closed")
    mans = [os.path.join(r, "SESSION_MANIFEST.json") for r, _d, fs in os.walk(path) if "SESSION_MANIFEST.json" in fs]
    if len(mans) != 1:
        raise Q.Refused("expected one SESSION_MANIFEST.json (if the session produced nothing: abandon --session)")
    res = os.path.dirname(mans[0])
    M = json.load(open(mans[0], encoding="utf-8"))
    # review m3: the output is this session's, run by the built script, with the built task table, models and lists
    probs = []
    if M.get("session") != a.session:
        probs.append("another session's output")
    if M.get("code_manifest_sha256") != Q.REGISTERED["code_manifest_sha256"]:
        probs.append("not the registered code package")
    rt = M.get("script_sha256_runtime")
    if rt is None:                                          # review (1): Kaggle ran a converted copy; compare the pulled
        if not a.pulled_path:                               # source instead
            raise Q.Refused("the notebook could not hash its own file: run `python -m kaggle kernels pull %s -p "
                            "runs/kaggle_eval/%s/pulled` and repeat collect with --pulled-path runs/kaggle_eval/%s/pulled"
                            % (row["kernel"], a.session, a.session))
        pf = os.path.join(ctx.root, a.pulled_path, "eval_models_kaggle.py")
        if not os.path.isfile(pf) or Q.sha256_file(pf) != row["script_sha256"]:
            probs.append("the pulled kernel source is not the built script")
    elif rt != row["script_sha256"]:
        probs.append("the script that ran is not the built one (runtime hash %s)" % rt)
    tids = [t["id"] for v in (M.get("task_table") or {}).values() for t in v]
    if sorted(tids) != sorted(row["task_ids"]) or not set(M.get("tasks", {})) <= set(row["task_ids"]):
        probs.append("task table differs from the built one")
    if M.get("lists_table") != row.get("lists_table") or M.get("models_table") != row.get("models_table"):
        probs.append("models or lists table differs from the built one")
    if row.get("lists_table") and M.get("lists_json_sha256") != row["lists_table"]["sha256"]:
        probs.append("lists file hash differs")
    for tid, cols in sorted((row.get("e1_parts") or {}).items()):     # E1 parts: the collections that were run
        rec = (M.get("tasks") or {}).get(tid)
        if rec is not None and sorted(rec.get("collections") or []) != sorted(cols):
            probs.append("%s ran other collections than built" % tid)
    if probs:
        raise Q.Refused("; ".join(probs))
    st = Q.eval_state(ctx)
    a0 = Q.a0_state(ctx)
    ok, notok, ok_pairs, dup = [], [], set(), []
    for tid, rec in sorted(M.get("tasks", {}).items()):
        fh = rec.get("files_sha256") or {}
        if rec.get("status") != "ok" or not fh or not all(
                Q.sha256_file(os.path.join(res, *k.split("/"))) == h for k, h in fh.items()):
            notok.append(tid)
            continue
        if rec["kind"] == "e2" and not rec["label"].endswith("_T4d"):
            pk = "%s:%s" % (rec["label"], rec["key"])
            if pk in st["done"]:                         # review M1: never two results for one pair
                dup.append(pk)
                continue
            Q.append_eval(ctx, "e2_model_pair_done", label=rec["label"], key=rec["key"], job="kaggle:" + a.session,
                          attempt=None, files_sha256=fh, weights_sha256=rec.get("weights_sha256"),
                          program="audit/eval_programs/e2_ler.py (frozen)", gpu="Tesla T4", venue="kaggle-t4x2",
                          a0_lists_json_sha256=row["lists_table"]["sha256"],
                          list_record_sha256=(a0 or {}).get("record", {}).get(rec["key"]),
                          path=os.path.relpath(res, ctx.root).replace("\\", "/"),
                          # class P5 of eval_queue.py (not registered): the same mark as its Google Cloud rows carry,
                          # by which assemble_inputs.py leaves it out of the registered tables
                          **({"exploratory": True} if Q.is_explore_pair(rec["label"], rec["key"]) else {}))
            ok_pairs.add(pk)
        else:
            extra = {}
            if tid in (row.get("e1_parts") or {}):      # an E1 part: its collections and part name, explicit
                extra = {"part": tid.rsplit("__", 1)[1], "collections": list(row["e1_parts"][tid])}
            Q.append_eval(ctx, "kaggle_eval_task_done", task=tid, kind=rec["kind"], label=rec["label"], key=rec.get("key"),
                          session=a.session, files_sha256=fh, path=os.path.relpath(res, ctx.root).replace("\\", "/"),
                          **extra)
        ok.append(tid)
    rel = release_session_pairs(ctx, a.session, ok_pairs, "not done in the session")     # review M2: every other claim
    tasks_m = M.get("tasks") or {}
    Q.append_eval(ctx, "kaggle_eval_collected" + (SUFFIX2 if acc2 else ""), session=a.session, ok=ok, not_ok=notok,
                  duplicates_not_recorded=dup, released=rel, status=M.get("status"),
                  not_ok_status={t: str((tasks_m.get(t) or {}).get("status")) for t in notok})
    print("session %s: %d task(s) recorded, %d not done, %d claim(s) released, %d duplicate(s) not recorded"
          % (a.session, len(ok), len(notok), len(rel), len(dup)))
    for tid in notok:                                   # a FULL E1 stopped at the deadline is rebuilt as parts
        rec = tasks_m.get(tid) or {}
        lab = rec.get("label")
        if rec.get("kind") == "e1" and rec.get("status") == "killed_at_deadline" and tid == "e1__%s" % lab:
            S2 = sessions(ctx)
            if lab in S2["splits"] or lab.endswith("_T4d"):
                continue
            try:
                parts = record_split(ctx, S2, dataset_state(ctx), lab, None, "auto (kaggle_eval.py collect): the full E1 "
                                     "was stopped at the deadline (killed_at_deadline) in session %s" % a.session)
                print("E1 of %s stopped at the deadline: to be rebuilt as parts %s (e1_split_decided)"
                      % (lab, ", ".join(p["part"] for p in parts)))
            except Q.Refused as exc:
                print("E1 of %s stopped at the deadline; no split recorded (%s): use e1-split" % (lab, exc))
    return 0


def parse_parts(spec):
    """'p1=h1+d9_train;p2=d17' -> [{'part': 'p1', 'collections': ['h1', 'd9_train']}, ...]"""
    out = []
    for x in [s.strip() for s in (spec or "").split(";") if s.strip()]:
        name, _, cols = x.partition("=")
        out.append({"part": name.strip(), "collections": [c.strip() for c in cols.split("+") if c.strip()]})
    return out


def record_split(ctx, S, ds, lab, parts, reason):
    """Validate and append an e1_split_decided row: new part names, disjoint collections, which together with the
    parts done or running cover exactly the label's full E1.  parts None = the default split (no part may exist yet)."""
    if not ds or lab not in ds.get("models", {}) or lab.endswith("_T4d"):
        raise Q.Refused("%s is not a fine-tuned model of the recorded dataset" % lab)
    if not (reason or "").strip():
        raise Q.Refused("e1-split needs --reason")
    full = "e1__%s" % lab
    if full in S["done"] or full in S["open_tasks"]:
        raise Q.Refused("the full E1 of %s is done (or merged) or in an open session" % lab)
    req = e1_required(ds, lab)
    built = e1_parts_of(S, lab)
    used = {t.rsplit("__", 1)[1] for t in built}
    for r in Q.read_jsonl(ctx.eval_ledger):
        if r.get("event") == "e1_split_decided" and r.get("label") == lab:
            used |= {p["part"] for p in r.get("parts", [])}
    live = {t: c for t, c in built.items() if t in S["done"] or t in S["open_tasks"]}
    if parts is None:
        if used:
            raise Q.Refused("%s has parts already (%s): give --parts for the collections not done and not running, "
                            "with new part names" % (lab, ", ".join(sorted(used))))
        parts = [{"part": n, "collections": list(c)} for n, c in (E1_SPLIT_MAIN if ds_kind(ds, lab) == "main"
                                                                  else E1_SPLIT_SHORT)]
    names = [p["part"] for p in parts]
    if not parts or len(set(names)) != len(names) or not all(PART_RE.match(n) for n in names):
        raise Q.Refused("part names must be distinct, of the form p<number>")
    if set(names) & used:
        raise Q.Refused("part name(s) %s used before for %s: choose new ones" % (sorted(set(names) & used), lab))
    seen = []
    for p in parts:
        if not p["collections"] or not set(p["collections"]) <= set(req) or len(set(p["collections"])) != len(p["collections"]):
            raise Q.Refused("part %s: collections must be distinct, non-empty and among %s" % (p["part"], req))
        seen += p["collections"]
    taken = [c for cs in live.values() for c in cs]
    if len(set(seen)) != len(seen) or set(seen) & set(taken):
        raise Q.Refused("parts overlap each other or a part done/running (%s)" % sorted(live))
    if set(seen) | set(taken) != set(req):
        raise Q.Refused("parts + parts done/running must cover exactly %s; missing %s" % (
            req, sorted(set(req) - set(seen) - set(taken))))
    Q.append_eval(ctx, "e1_split_decided", label=lab, parts=parts, required=req, parts_done_or_running=sorted(live),
                  reason=reason.strip())
    return parts


def cmd_e1_split(ctx, a):
    parts = record_split(ctx, sessions(ctx), dataset_state(ctx), a.label or "", parse_parts(a.parts) if a.parts else None,
                         a.reason)
    print("E1 of %s split into %d part(s), one CPU session each:" % (a.label, len(parts)))
    for p in parts:
        print("  e1__%s__%s  collections %s" % (a.label, p["part"], ",".join(p["collections"])))
    print("build: python -B orchestrator/tools/kaggle_eval.py cpu --tasks e1:%s:<part> --build  (or let auto_dispatch "
          "build them); merge when all are done: python -B orchestrator/tools/merge_e1_parts.py --label %s"
          % (a.label, a.label))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("dataset", "dataset-recorded", "cpu", "t4", "recorded", "collect", "abandon",
                                    "e1-split"))
    ap.add_argument("--label", help="e1-split: the model label")
    ap.add_argument("--parts", help='e1-split: "p1=h1+d9_train;p2=d17" (default: E1_SPLIT_MAIN / E1_SPLIT_SHORT)')
    ap.add_argument("--rebuild-failed", action="store_true",
                    help="cpu/t4 --tasks: allow an E1 task that ended not ok before (a human decision; recorded)")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--folder")
    ap.add_argument("--session")
    ap.add_argument("--tasks")
    ap.add_argument("--hours", type=float, default=CPU_SESSION_H)
    ap.add_argument("--quota-h", type=float, default=None)
    ap.add_argument("--reserve-h", type=float, default=0.0,
                    help="t4, recorded (first account): hours of quota left aside for Kaggle training runs of the queue, "
                         "pushed or still to come; the session counts on the quota minus this")
    ap.add_argument("--account2", action="store_true",
                    help="t4, recorded, abandon, collect: a session of the second Kaggle account (through account2.py)")
    ap.add_argument("--dataset-ready", action="store_true", help="you checked `kaggle datasets status` says ready")
    ap.add_argument("--reason")
    ap.add_argument("--force", action="store_true", help="abandon: the pushed session is known to have ended")
    ap.add_argument("--pulled-path", help="collect: folder of `kaggle kernels pull <kernel>`")
    ap.add_argument("--path")
    ap.add_argument("--root", default=Q.DEFAULT_ROOT, help=argparse.SUPPRESS)
    if any("--public" in x for x in (argv if argv is not None else sys.argv)):
        print("REFUSED: nothing of this study is ever public")
        return 2
    a = ap.parse_args(argv)
    ctx = Q.Ctx(a.root)
    try:
        if a.cmd == "dataset":
            return cmd_dataset(ctx, a)
        if a.cmd == "dataset-recorded":
            return cmd_dataset_recorded(ctx, a)
        if a.cmd in ("cpu", "t4"):
            return cmd_session(ctx, a, a.cmd)
        if a.cmd == "recorded":
            return cmd_recorded(ctx, a)
        if a.cmd == "abandon":
            return cmd_abandon(ctx, a)
        if a.cmd == "e1-split":
            return cmd_e1_split(ctx, a)
        return cmd_collect(ctx, a)
    except Q.Refused as exc:
        print("REFUSED: %s" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
