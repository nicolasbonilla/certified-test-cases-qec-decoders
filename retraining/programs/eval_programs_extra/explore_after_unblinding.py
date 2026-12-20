#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
explore_after_unblinding.py -- EXPLORATORY analyses decided on 2026-12-14, AFTER unblinding.  Not registered.

Nothing here is a test.  Nothing in the hypotheses, the outcome sentences or the registered tables depends on it.
The paper reports these numbers in a paragraph that says "exploratory, after unblinding".

Part W -- the fallback rule on the fine-tuned models (no new measurement)
    The frozen E2 program stores, for every model and every shot, the bit `w`: the outcome of "the pipeline, but
    PyMatching alone whenever the residual has at most one detection event" (PREREGISTRATION.md Sections 3.7, 4.1).
    The registration uses that bit for A0 only (A0+W).  Here it is read for the fine-tuned arms too: at d = 9 and
    each p, pooled over the six seeds, the errors of ARM and ARM+W next to A0, A0+W and PyMatching alone on the
    same shots, and the ratios ARM+W / A0+W and ARM+W / PyMatching alone.  An arm is reported at a point only when
    the lists of all six seeds are there.

Part L -- A3-L2SP at d = 9, p = 0.001 and 0.0015 (new measurement, by the frozen program, on the registered lists)
    The registration measures the variants at p = 0.003 and 0.006 only (Section 4.6).  Here, for the seeds whose
    lists are there (1101-1103): the errors of A3-L2SP, of A3 and of A0 on the same shots, with the ratios
    A3-L2SP / A3, A3-L2SP / A0 and, for reference on the same seeds, A3 / A0; the same with the fallback rule.

Ratios: LER(a)/LER(b) on paired shots with the two-sided 95 % exact conditional interval, computed exactly as in
paper/retraining/make_retraining_tables.py (ratio_ci): stats.ler_ratio_upper of the frozen eval_programs/stats.py.

Reads the per-shot files `<LABEL>__<KEY>.npz` with the frozen loader eval_programs/hypotheses.load_e2, from the
folders given with --dir (first match wins): a folder that holds the files, or a folder of per-pair downloads
(`<LABEL>__<KEY>/SEALED_DO_NOT_OPEN/<LABEL>__<KEY>.npz`).  With --eval-ledger, the SHA-256 of every model file read
is compared with the file hash of its `e2_model_pair_done` row; a file without such a row, or with another hash,
stops the program.  A0's files are those of the assembled folder (checked by assemble_inputs.py when it was built).

    python -B eval_programs_extra/explore_after_unblinding.py --dir runs/e2_final/<day>/e2 \
        --dir runs/e2_model/results --eval-ledger orchestrator/eval_ledger.jsonl --out runs/explore/explore.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "eval_programs"))
import hypotheses as H  # noqa: E402  (frozen)
import stats as ST  # noqa: E402  (frozen)

SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
VAR_SEEDS = (1101, 1102, 1103)
POINTS = ("0.001", "0.0015", "0.003", "0.006")
ARMS = ("A1", "A2", "A3", "A4", "A5")
SEALED = "SEALED_DO_NOT_OPEN"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ratio_ci(nb, na, nr):
    """As make_retraining_tables.ratio_ci: point and two-sided 95 % exact conditional interval of LER(a)/LER(b),
    from the counts both wrong, only a wrong, only b wrong."""
    point = (nb + na) / (nb + nr) if (nb + nr) else None
    up = ST.ler_ratio_upper(nb, na, nr, 0.975)
    inv = ST.ler_ratio_upper(nb, nr, na, 0.975)
    lo = 0.0 if math.isinf(inv) else (1.0 / inv if inv else float("inf"))
    return point, [lo, up]


class Files(object):
    def __init__(self, dirs, ledger):
        self.dirs = dirs
        self.used = {}
        self.want = None
        if ledger:
            self.want = {}
            with open(ledger, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("event") != "e2_model_pair_done":
                        continue
                    name = "%s__%s.npz" % (r.get("label"), r.get("key"))
                    hs = [h for k, h in (r.get("files_sha256") or {}).items() if k.split("/")[-1] == name]
                    self.want.setdefault(name, []).extend(hs)

    def folder(self, label, key):
        name = "%s__%s.npz" % (label, key)
        for d in self.dirs:
            for c in (d, os.path.join(d, "%s__%s" % (label, key), SEALED), os.path.join(d, "%s__%s" % (label, key))):
                if os.path.isfile(os.path.join(c, name)):
                    return c
        return None

    def has(self, label, key):
        return self.folder(label, key) is not None

    def load(self, label, key):
        c = self.folder(label, key)
        name = "%s__%s.npz" % (label, key)
        h = sha256(os.path.join(c, name))
        if label != "A0" and self.want is not None:
            if list(set(self.want.get(name, []))) != [h]:
                sys.exit("REFUSED: %s has SHA-256 %s; its e2_model_pair_done row(s) say %s"
                         % (name, h, sorted(set(self.want.get(name, []))) or "nothing"))
        self.used[name] = h
        return H.load_e2(c, label, key)


def add(acc, k, c):
    acc[k] = [x + y for x, y in zip(acc.get(k, [0, 0, 0, 0]), c)]


def with_ratios(acc):
    for k in [k for k in acc if "_vs_" in k]:
        nb, na, nr = acc[k][0], acc[k][1], acc[k][2]
        point, ci = ratio_ci(nb, na, nr)
        acc[k] = {"both_wrong": nb, "only_first_wrong": na, "only_second_wrong": nr, "both_right": acc[k][3],
                  "ratio_first_over_second": point, "ratio_ci95": ci}
    return acc


def part_w(F):
    out = {}
    for p in POINTS:
        keys = ["s%d_d9_p%s" % (s, p) for s in SEEDS]
        if not all(F.has("A0", k) for k in keys):
            out[p] = {"measured": False}
            continue
        arms = [a for a in ARMS if all(F.has("%s_%d" % (a, s), k) for s, k in zip(SEEDS, keys))]
        acc = {"measured": True, "arms": arms, "shots": 0, "errors": {}, "seeds_plusW_below_A0W": {}, "per_seed": {}}
        E = acc["errors"]
        for s, k in zip(SEEDS, keys):
            m0 = F.load("A0", k)
            acc["shots"] += m0["n"]
            ps = acc["per_seed"].setdefault(str(s), {})
            for nm, arr in (("A0", m0["pipe"]), ("A0+W", m0["w"]), ("PM", m0["pm"])):
                E[nm] = E.get(nm, 0) + int(arr.sum())
                ps[nm] = int(arr.sum())
            for a in arms:
                m = F.load("%s_%d" % (a, s), k)
                if m["n"] != m0["n"]:
                    sys.exit("REFUSED: %s_%d and A0 differ in shots on %s" % (a, s, k))
                for nm, arr in ((a, m["pipe"]), (a + "+W", m["w"])):
                    E[nm] = E.get(nm, 0) + int(arr.sum())
                    ps[nm] = int(arr.sum())
                add(acc, "%s+W_vs_A0+W" % a, H.paired(m["w"], m0["w"]))
                add(acc, "%s+W_vs_PM" % a, H.paired(m["w"], m0["pm"]))
                add(acc, "%s+W_vs_%s" % (a, a), H.paired(m["w"], m["pipe"]))
                acc["seeds_plusW_below_A0W"][a] = (acc["seeds_plusW_below_A0W"].get(a, 0)
                                                 + int(int(m["w"].sum()) < int(m0["w"].sum())))
                del m
            add(acc, "A0+W_vs_PM", H.paired(m0["w"], m0["pm"]))
            del m0
        out[p] = with_ratios(acc)
    return out


def part_l(F):
    out = {}
    for p in ("0.001", "0.0015"):
        seeds = [s for s in VAR_SEEDS if all(F.has(lab, "s%d_d9_p%s" % (s, p))
                                             for lab in ("A0", "A3_%d" % s, "A3L2SP_%d" % s))]
        acc = {"seeds": seeds, "shots": 0, "errors": {}, "per_seed": {}}
        E = acc["errors"]
        for s in seeds:
            k = "s%d_d9_p%s" % (s, p)
            m0, m3, ml = F.load("A0", k), F.load("A3_%d" % s, k), F.load("A3L2SP_%d" % s, k)
            if not (m0["n"] == m3["n"] == ml["n"]):
                sys.exit("REFUSED: shots differ on %s" % k)
            acc["shots"] += m0["n"]
            ps = acc["per_seed"].setdefault(str(s), {})
            for nm, arr in (("A0", m0["pipe"]), ("A0+W", m0["w"]), ("PM", m0["pm"]), ("A3", m3["pipe"]),
                            ("A3+W", m3["w"]), ("A3-L2SP", ml["pipe"]), ("A3-L2SP+W", ml["w"])):
                E[nm] = E.get(nm, 0) + int(arr.sum())
                ps[nm] = int(arr.sum())
            add(acc, "A3-L2SP_vs_A3", H.paired(ml["pipe"], m3["pipe"]))
            add(acc, "A3-L2SP_vs_A0", H.paired(ml["pipe"], m0["pipe"]))
            add(acc, "A3_vs_A0", H.paired(m3["pipe"], m0["pipe"]))
            add(acc, "A3-L2SP_vs_PM", H.paired(ml["pipe"], m0["pm"]))
            add(acc, "A3-L2SP+W_vs_A0+W", H.paired(ml["w"], m0["w"]))
            add(acc, "A3-L2SP+W_vs_A3+W", H.paired(ml["w"], m3["w"]))
            del m0, m3, ml
        out[p] = with_ratios(acc)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="exploratory analyses after unblinding (not registered)")
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--eval-ledger", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    F = Files(a.dir, a.eval_ledger)
    res = {"format": "p6-explore-after-unblinding/1",
           "status": "EXPLORATORY, decided and computed after unblinding (2026-12-14); not registered; no test",
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "program_sha256": sha256(os.path.abspath(__file__)),
           "frozen_code_sha256": {n: sha256(os.path.join(ROOT, "eval_programs", n)) for n in ("hypotheses.py", "stats.py")},
           "ledger_checked": bool(a.eval_ledger),
           "W_fallback_rule_on_models": part_w(F), "L_l2sp_low_p": part_l(F)}
    res["files_sha256"] = dict(sorted(F.used.items()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    for p, w in res["W_fallback_rule_on_models"].items():
        if not w.get("measured"):
            print("W p=%s: A0's lists not all there" % p)
            continue
        print("W p=%s shots %d arms %s errors %s" % (p, w["shots"], w["arms"], json.dumps(w["errors"], sort_keys=True)))
    for p, l in res["L_l2sp_low_p"].items():
        print("L p=%s seeds %s errors %s" % (p, l["seeds"], json.dumps(l["errors"], sort_keys=True)))
    print("written %s (%d files read)" % (a.out, len(F.used)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
