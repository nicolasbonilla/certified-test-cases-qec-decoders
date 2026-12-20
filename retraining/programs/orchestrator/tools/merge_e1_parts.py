#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_e1_parts.py -- merges the E1 PARTS of one model (Kaggle CPU sessions e1__<label>__p<k>, each the frozen
e1_certified.py run with --collections <its part>; see kaggle_eval.py e1-split) into ONE E1 output file that is what a
single full run would have written:

  results   the full run's list in the full run's order: e1_certified.main() evaluates sorted(build_items(...),
            key=(d, basis)) with pool.map (order kept); build_items is recomputed here by the FROZEN e1_certified.py of
            the registered code package on the registered inputs (every hash checked), the same stable sort is applied,
            and each item takes its result from the part that ran its collection
  summary   recomputed by the summary lines of the frozen e1_certified.main() themselves (taken from the hash-checked
            file and executed on the merged results)
  program, model, model_info   those of the parts (identical in every part, or refused)
  seconds   the sum of the parts' seconds
  merged_from_parts   added: the parts (task, session, collections, file, SHA-256), the rule, this tool

Written to runs/kaggle_eval/e1_merged/<label>/SEALED_DO_NOT_OPEN/e1__<label>/e1_<label>.json (unsealed:
runs/kaggle_eval/e1_merged/<label>/MERGE_PROVENANCE.json); one 'e1_parts_merged' row in orchestrator/eval_ledger.jsonl
(task e1__<label>, path + files_sha256 as a kaggle_eval_task_done row, so the label's E1 counts as done).  For
hypotheses.py: {"e1": {"<label>": "runs/kaggle_eval/e1_merged/<label>/SEALED_DO_NOT_OPEN/e1__<label>/e1_<label>.json"}}.
The file is written under a temporary name and renamed when complete; if a run stopped before its ledger row, running
it again finds the identical file (same SHA-256) and only writes the provenance and the row (a different file there is
refused).

Refuses unless every part is recorded done by kaggle_eval.py collect (status ok) with every file's SHA-256 verified
again here against the ledger and its session manifest; all parts have the same label, weights SHA-256, model_info and
the registered program/code package; their collections are disjoint, are those they were built with, and together are
exactly the full E1's; each part's result ids are exactly its collections' registered items in the registered order.
A part that is not done (killed at the deadline, failed, running) is listed with its status and never merged.

BLIND: the sealed part files are read only by this program; it prints only part ids, check names with PASS/FAIL, the
output path and its SHA-256 -- never a result, a count, a summary or a time.

    python -B orchestrator/tools/merge_e1_parts.py --label A3_1101 [--parts e1__A3_1101__p1,e1__A3_1101__p2,...]
           [--code orchestrator/work/inputs_20261205_102850/code]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_queue as Q  # noqa: E402
import kaggle_eval as K  # noqa: E402

CODE_DEFAULT = "orchestrator/work/inputs_20261205_102850/code"     # the registered package (STAGE_MANIFEST 0ac2c6db...)
CODE_MANIFEST_SHA256 = Q.REGISTERED["code_manifest_sha256"]     # what the sessions ran (their manifests)
PACKAGE_MANIFEST_SHA256 = CODE_MANIFEST_SHA256                    # the local package read here (tests: a synthetic one)
E1_REL = "audit/eval_programs/e1_certified.py"
E1_SHA256 = "4d5e104be5851aa2a64bc87a15e466be683d4fd45edfd6432f4a1a6b3ee31431"     # Section 11 (= the notebook's)
INPUT_RELS = {"split": "audit/data_prep/split_d9_v2.json", "h1": "audit/data_prep/h1_certified_sample.json",
              "overlap": "audit/data_prep/overlap_report_d9.json"}
DATA_REL = "audit/release/data"
DATA_FILES = ("certified_fast_d9.json", "certified_fast_d11.json", "certified_fast_d13.json",
              "certified_fast_d13_search.json", "certified_fast_d17.json", "certified_fast_d21.json")
OUT_REL = "runs/kaggle_eval/e1_merged"
SEALED = Q.SEALED
MERGED_KEY = "merged_from_parts"
ORDER_RULE = ("results = the full run's order: sorted(build_items(collections of the full E1), key=(d, basis)), Python's "
              "stable sort, as e1_certified.main(); each item's result from the part that ran its collection")


class Refused(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Checks(object):
    """named structural checks; only the name and PASS/FAIL are ever printed."""

    def __init__(self, quiet=False):
        self.done, self.quiet = {}, quiet

    def __call__(self, name, ok, why):
        if name not in self.done or not ok:
            self.done[name] = bool(ok)
        if not ok:
            if not self.quiet:
                print("check %s: FAIL" % name)
            raise Refused("%s: %s" % (name, why))

    def report(self):
        if not self.quiet:
            for n in self.done:
                print("check %s: PASS" % n)


# ============================================================================================== the frozen program
def frozen_program(code_dir, manifest_sha=None, e1_sha=E1_SHA256):
    """(module e1_certified, summary code, input paths) from the registered code package, every file hash-checked."""
    manifest_sha = manifest_sha or PACKAGE_MANIFEST_SHA256
    man = os.path.join(code_dir, "STAGE_MANIFEST.sha256")
    if not os.path.isfile(man) or sha256(man) != manifest_sha:
        raise Refused("code package: STAGE_MANIFEST.sha256 missing or not the registered one")
    rows = {}
    for line in open(man, encoding="utf-8").read().splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            rows[rel] = h
    need = [E1_REL] + list(INPUT_RELS.values()) + ["%s/%s" % (DATA_REL, f) for f in DATA_FILES]
    for rel in need:
        p = os.path.join(code_dir, *rel.split("/"))
        if rel not in rows or not os.path.isfile(p) or sha256(p) != rows[rel]:
            raise Refused("code package: %s missing or not the manifest's file" % rel)
    e1p = os.path.join(code_dir, *E1_REL.split("/"))
    if rows[E1_REL] != e1_sha:
        raise Refused("code package: e1_certified.py is not the registered program")
    spec = importlib.util.spec_from_file_location("e1_certified_frozen_for_merge", e1p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paths = {k: os.path.join(code_dir, *v.split("/")) for k, v in INPUT_RELS.items()}
    paths["data_dir"] = os.path.join(code_dir, *DATA_REL.split("/"))
    return mod, summary_code(e1p), paths


def summary_code(e1_path):
    """the summary lines of e1_certified.main() (from `summ = {}` to the line before `out = {"program"`), compiled."""
    lines = open(e1_path, encoding="utf-8").read().splitlines()
    i = [k for k, l in enumerate(lines) if l.strip() == "summ = {}"]
    j = [k for k, l in enumerate(lines) if l.strip().startswith('out = {"program": "e1_certified.py"')]
    if len(i) != 1 or len(j) != 1 or not i[0] < j[0]:
        raise Refused("e1_certified.py: summary block not found")
    block = textwrap.dedent("\n".join(lines[i[0]:j[0]])) + "\n"
    if "summ[" not in block or "h1|without the 30 overlap sets" not in block:
        raise Refused("e1_certified.py: unexpected summary block")
    return compile(block, e1_path + ":main(summary)", "exec")


def full_items(e1, paths, collections):
    """build_items exactly as the full run calls it (collections None = every collection; --a5v3 never given)."""
    ns = argparse.Namespace(data_dir=paths["data_dir"], split=paths["split"], h1=paths["h1"], overlap=paths["overlap"],
                            a5v3=None, collections=collections, limit=0)
    return e1.build_items(ns)


def run_order(items):
    """the order of e1_certified.main(): sorted(items, key=lambda i: (i["d"], i["basis"])) (stable)."""
    return sorted(items, key=lambda i: (i["d"], i["basis"]))


# ============================================================================================== the merge itself
def merge_outputs(label, parts, items, required, summ_code, checks=None):
    """parts: [{"task", "collections", "data" (the part's e1 json)}]; items: build_items of the FULL run (in its
    order); required: the full run's collections.  Returns the merged dict (keys in main()'s order + MERGED_KEY
    without file details, filled by the caller)."""
    C = checks or Checks(quiet=True)
    C("labels_and_program", all(p["data"].get("program") == "e1_certified.py" and p["data"].get("model") == label
                                for p in parts), "a part is not an e1_certified.py output of %s" % label)
    mi = parts[0]["data"].get("model_info")
    C("model_info_identical", bool(mi) and all(p["data"].get("model_info") == mi for p in parts),
      "the parts' model_info differ")
    cols = [c for p in parts for c in p["collections"]]
    C("collections_disjoint", len(cols) == len(set(cols)), "two parts share a collection")
    C("collections_cover_full_run", set(cols) == set(required),
      "the parts' collections are not exactly the full E1's (missing %s, extra %s)"
      % (sorted(set(required) - set(cols)), sorted(set(cols) - set(required))))
    ids = [i["id"] for i in items]
    C("registered_item_ids_unique", len(ids) == len(set(ids)), "build_items gives an id twice")
    C("registered_items_are_the_full_collections", {i["collection"] for i in items} == set(required),
      "build_items does not give exactly the full E1's collections")
    by_id = {}
    for p in parts:
        res = p["data"].get("results")
        keys = {k.split("|")[0] for k in (p["data"].get("summary") or {})}
        C("part_collections_as_built", isinstance(res, list) and keys == set(p["collections"])
          and {r.get("collection") for r in res} <= set(p["collections"]),
          "%s: its output does not hold exactly its collections" % p["task"])
        want = run_order([i for i in items if i["collection"] in set(p["collections"])])
        C("part_order_is_registered_order", [r.get("id") for r in res] == [i["id"] for i in want],
          "%s: its result ids are not its collections' registered items in the registered order" % p["task"])
        C("part_items_match", all((r.get("collection"), r.get("d"), r.get("basis")) ==
                                  (i["collection"], i["d"], i["basis"]) for r, i in zip(res, want)),
          "%s: a result's collection/d/basis differs from its registered item" % p["task"])
        for r in res:
            by_id[r["id"]] = r
    C("items_exactly_full_run", set(by_id) == set(ids), "the parts' results are not exactly the full run's items")
    merged_res = [by_id[i["id"]] for i in run_order(items)]
    ns = {"res": merged_res}
    exec(summ_code, ns)                                 # noqa: S102  (the frozen program's own summary lines)
    summ = ns["summ"]
    ok = set(summ) == {k for p in parts for k in p["data"]["summary"]} and all(
        summ[k] == v for p in parts for k, v in p["data"]["summary"].items())
    C("summary_consistent_with_parts", ok, "the recomputed summary differs from the parts' own summaries")
    secs = round(sum(float(p["data"].get("seconds") or 0.0) for p in parts), 1)
    return {"program": "e1_certified.py", "model": label, "model_info": mi, "summary": summ, "results": merged_res,
            "seconds": secs}


# ============================================================================================== ledger + files
def done_parts(ctx, label):
    rx = re.compile(r"^e1__%s__(p\d{1,2})$" % re.escape(label))
    rows = {}
    for r in Q.read_jsonl(ctx.eval_ledger):
        if r.get("event") == "kaggle_eval_task_done" and rx.match(str(r.get("task", ""))):
            rows[r["task"]] = r
    return rows


def load_part(ctx, S, ds, label, tid, row, C):
    """re-verify one done part from its ledger row and its session manifest; returns {"task", ...,"data"}."""
    res = os.path.join(ctx.root, *str(row["path"]).split("/"))
    fh = row.get("files_sha256") or {}
    key = "%s/%s/e1_%s.json" % (SEALED, tid, label)
    C("part_output_recorded", key in fh, "%s: no recorded E1 output file" % tid)
    C("files_sha256_verified", all(os.path.isfile(os.path.join(res, *k.split("/")))
                                   and sha256(os.path.join(res, *k.split("/"))) == h for k, h in fh.items()),
      "%s: a file differs from its recorded SHA-256" % tid)
    mp = os.path.join(res, "SESSION_MANIFEST.json")
    M = json.load(open(mp, encoding="utf-8")) if os.path.isfile(mp) else {}
    rec = (M.get("tasks") or {}).get(tid) or {}
    built = S["part_cols"].get(tid)
    C("session_manifest_ok", M.get("session") == row.get("session") and rec.get("status") == "ok"
      and rec.get("files_sha256") == fh and rec.get("kind") == "e1" and rec.get("label") == label,
      "%s: its session manifest does not record it ok with these files" % tid)
    C("part_collections_as_built", built is not None and sorted(rec.get("collections") or []) == sorted(built)
      and sorted(row.get("collections") or built) == sorted(built), "%s: collections differ from the build" % tid)
    C("registered_program_and_package", M.get("code_manifest_sha256") == CODE_MANIFEST_SHA256 and
      (M.get("program_sha256") or {}).get(E1_REL) == E1_SHA256, "%s: not the registered program/package" % tid)
    wsha = (ds or {}).get("models", {}).get(label)
    C("weights_hash", bool(wsha) and rec.get("weights_sha256") == wsha, "%s: weights SHA-256 differs" % tid)
    data = json.load(open(os.path.join(res, *key.split("/")), encoding="utf-8"))
    C("weights_hash", (data.get("model_info") or {}).get("file_sha256") == wsha,
      "%s: the output's model_info is not these weights" % tid)
    return {"task": tid, "part": tid.rsplit("__", 1)[1], "session": row.get("session"), "collections": list(built),
            "file": os.path.relpath(os.path.join(res, *key.split("/")), ctx.root).replace("\\", "/"),
            "sha256": fh[key], "data": data}


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--parts", help="comma-separated part task ids (default: every done part of the label)")
    ap.add_argument("--code", default=CODE_DEFAULT, help="the registered code package folder (relative to the root)")
    ap.add_argument("--root", default=Q.DEFAULT_ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    ctx = Q.Ctx(a.root)
    lab = a.label
    S = K.sessions(ctx)
    ds = K.dataset_state(ctx)
    C = Checks()
    if not ds or lab not in ds.get("models", {}):
        raise Refused("%s is not a model of the recorded dataset" % lab)
    C("full_e1_not_done_or_merged", "e1__%s" % lab not in S["done"], "the E1 of %s is done or merged already" % lab)
    rows = done_parts(ctx, lab)
    if a.parts:
        want = [t.strip() for t in a.parts.split(",") if t.strip()]
        C("named_parts_done", all(t in rows for t in want), "not done: %s" % [t for t in want if t not in rows])
        rows = {t: rows[t] for t in want}
    required = K.e1_required(ds, lab)
    covered = {c for t in rows for c in S["part_cols"].get(t, [])}
    if covered != set(required):                         # list what is missing, with its parts' statuses (visible)
        for t, cols in sorted(K.e1_parts_of(S, lab).items()):
            if t not in rows and set(cols) - covered:
                st = S["not_ok"].get(t) or ("running (session not collected)" if t in S["open_tasks"] else "not done")
                print("part %s NOT DONE: %s" % (t, st))
    C("parts_present", bool(rows), "no done part of %s" % lab)
    parts = [load_part(ctx, S, ds, lab, t, rows[t], C) for t in sorted(rows, key=lambda x: int(x.rsplit("__p", 1)[1]))]
    e1, summ_code, paths = frozen_program(os.path.join(ctx.root, *a.code.replace("\\", "/").split("/")))
    items = full_items(e1, paths, None if ds_main(ds, lab) else ",".join(required))
    out = merge_outputs(lab, parts, items, required, summ_code, C)
    out_dir = os.path.join(ctx.root, *OUT_REL.split("/"), lab)
    out[MERGED_KEY] = {"tool": "orchestrator/tools/merge_e1_parts.py", "rule": ORDER_RULE,
                       "seconds": "sum of the parts' seconds",
                       "parts": [{k: p[k] for k in ("task", "part", "session", "collections", "file", "sha256")}
                                 for p in parts]}
    rel_file = "%s/e1__%s/e1_%s.json" % (SEALED, lab, lab)
    f = os.path.join(out_dir, *rel_file.split("/"))
    data = json.dumps(out, indent=1).encode("utf-8")          # as main(): json.dump(out, indent=1), "\n" line ends
    osha = hashlib.sha256(data).hexdigest()
    # review m5: the output is written under a temporary name and renamed when complete; a rerun after a stop between
    # the file and the ledger row finds the identical file (same SHA-256: the merge is deterministic) and only writes
    # the provenance and the row.  A different file already there is refused (a human looks).
    if os.path.isfile(f):
        C("existing_output_identical", sha256(f) == osha, "%s holds another file" % os.path.relpath(f, ctx.root))
    else:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f + ".tmp", "wb") as fo:
            fo.write(data)
        os.replace(f + ".tmp", f)
    C("output_written", sha256(f) == osha, "the written output does not hash as computed")
    prov = {"what": "E1 of %s merged from its parts (frozen e1_certified.py, one Kaggle CPU session per part)" % lab,
            "label": lab, "task": "e1__%s" % lab, "output_file": rel_file, "output_sha256": osha,
            "parts": out[MERGED_KEY]["parts"], "rule": ORDER_RULE, "code_package": a.code.replace("\\", "/"),
            "code_manifest_sha256": CODE_MANIFEST_SHA256, "e1_certified_sha256": E1_SHA256,
            "weights_sha256": ds["models"][lab], "checks": {k: ("PASS" if v else "FAIL") for k, v in C.done.items()}}
    pf = os.path.join(out_dir, "MERGE_PROVENANCE.json")
    with open(pf + ".tmp", "w", encoding="utf-8", newline="\n") as fo:
        json.dump(prov, fo, indent=1, sort_keys=True)
    os.replace(pf + ".tmp", pf)
    rel_dir = os.path.relpath(out_dir, ctx.root).replace("\\", "/")
    Q.append_eval(ctx, "e1_parts_merged", task="e1__%s" % lab, kind="e1", label=lab, parts=[p["task"] for p in parts],
                  sessions=[p["session"] for p in parts], path=rel_dir, files_sha256={rel_file: osha},
                  provenance_sha256=sha256(pf), weights_sha256=ds["models"][lab],
                  program="eval_programs/e1_certified.py (frozen)", program_sha256=E1_SHA256,
                  code_manifest_sha256=CODE_MANIFEST_SHA256)
    C.report()
    print("merged parts: %s" % ", ".join(p["task"] for p in parts))
    print("output: %s/%s" % (rel_dir, rel_file))
    print("sha256: %s" % osha)
    print('hypotheses.py config: "e1": {"%s": "%s/%s"}' % (lab, rel_dir, rel_file))
    return 0


def ds_main(ds, lab):
    return K.ds_kind(ds, lab) == "main"


def main(argv=None):
    try:
        return run(argv)
    except (Refused, Q.Refused) as exc:
        print("REFUSED: %s" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
