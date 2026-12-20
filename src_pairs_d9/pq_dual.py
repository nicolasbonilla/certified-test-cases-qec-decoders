#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pq_dual.py -- launcher of amendment 1 (PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md, decided by the author on 2026-11-28):
both graphics cards from run 2 on.  It starts the UNCHANGED driver src/pq_run.py as separate worker processes, one
per card (CUDA_VISIBLE_DEVICES=0 / 1), and merges their files with the pure functions of pq_core:

  1. the states and ledgers of the earlier notebooks (--prior) are merged (pq_core.merge_states / merge_ledgers) into
     <out>/prior_merged/ (with every block file, its SHA-256 checked);
  2. the number of cards is read from torch (said in the log).  With one card: the single-card path of the plan (one
     worker, every block without a record, in the fixed order), and no cross-check between cards;
  3. with two cards, the CROSS-CHECK: both cards evaluate block X-0000 (mode 'crosscheck', counted under
     screen:crosscheck / f64:crosscheck, never recorded as a block); their per-pair outcomes, re-evaluated pairs with
     reasons and counts must equal each other and the stored record (pq_core.crosscheck_differences), else exit 16
     before any new block;
  4. the two workers, '--part 0' and '--part 1' (block k to card k mod 2); a worker that ends with a stop, a defect
     or an error makes the launcher signal the other (it closes what it can and writes its state);
  5. ALWAYS at the end: the final merge into <out>/pq_state.json, pq_ledger.json, blocks/, the summary and the file of
     failing pairs -- the same layout as a one-card run, so the next notebook resumes from it unchanged.

Exit codes: those of pq_run (0, 5, 6, 10, 11, 15, 1) and 16 (the cross-check failed); a stop of any worker wins.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import pq_core as Q  # noqa: E402

STATE, LEDGER = "pq_state.json", "pq_ledger.json"
PRIORITY = (15, 5, 11, Q.EXIT_CROSSCHECK, 1, 10, 6, 0)       # the run's code: the first of these that occurred
T0 = time.time()
_SIG = {"v": None}


def log(text):
    print("[dual %s +%7.1fs] %s" % (Q.now_utc(), time.time() - T0, text))
    sys.stdout.flush()


def read_dir(d):
    sp, lp = os.path.join(d, STATE), os.path.join(d, LEDGER)
    if not (os.path.isfile(sp) and os.path.isfile(lp)):
        return None
    return {"dir": d, "state": Q.read_json(sp), "ledger": Q.read_json(lp)}


def merge_dirs(dirs, out_dir):
    """Merges the states and ledgers found in dirs into out_dir (with the block files).  Returns (state, ledger).
    Full states and their ledgers, the cross-checks' ledgers, and the timing run's passes (once, by its tag)."""
    items = [x for x in (read_dir(d) for d in dirs) if x and x["state"].get("study") == Q.PLAN_NAME]
    full = [x for x in items if x["state"].get("mode") == "full"]
    st = Q.merge_states([x["state"] for x in full]) if full else Q.new_state("full")
    led_in = [x["ledger"] for x in items if x["state"].get("mode") in ("full", "crosscheck")]
    led = Q.merge_ledgers(led_in, recorded_ids=[Q.block_id(r["basis"], r["k"]) for r in st["blocks"]])
    for x in items:
        if x["state"].get("mode") == "timing":
            tag = (x["ledger"].get("runs") or [{}])[0].get("started_utc")
            if tag not in led["timing_runs_included"]:
                for u, n in (x["ledger"].get("uses") or {}).items():
                    led["uses"][u] = int(led["uses"].get(u, 0)) + int(n)
                    key = "passes_not_attributed_to_a_run (the timing run)"
                    led[key][u] = int(led[key].get(u, 0)) + int(n)
                led["timing_runs_included"].append(tag)
    os.makedirs(os.path.join(out_dir, "blocks"), exist_ok=True)
    for r in st["blocks"]:
        dst = os.path.join(out_dir, r["file"])
        if not (os.path.isfile(dst) and Q.sha256_file(dst) == r["file_sha256"]):
            srcs = [os.path.join(x["dir"], r["file"]) for x in full if os.path.isfile(os.path.join(x["dir"], r["file"]))]
            good = [s for s in srcs if Q.sha256_file(s) == r["file_sha256"]]
            if not good:
                raise Q.StateError("no file with the recorded SHA-256 for block %s" % (Q.block_id(r["basis"], r["k"]),))
            if os.path.abspath(good[0]) != os.path.abspath(dst):
                shutil.copyfile(good[0], dst + ".tmp")
                os.replace(dst + ".tmp", dst)
    Q.write_json_atomic(os.path.join(out_dir, STATE), st)
    Q.write_json_atomic(os.path.join(out_dir, LEDGER), led)
    return st, led


def find_reference(dirs, st, prior_dir, out):
    """Amendment 3, point 3: the stored record of X-0000 -- the enumeration's own record when it exists, else the
    timing run's (copied into <out>/timing_reference/ so that the next run finds it).  Returns (name, file, counts) or
    None."""
    for r in st["blocks"]:
        if (r["basis"], int(r["k"])) == Q.CROSSCHECK_BLOCK:
            return ("stored record (the enumeration's)", os.path.join(prior_dir, r["file"]), r["counts"])
    for d in dirs:
        x = read_dir(d)
        if not x or x["state"].get("study") != Q.PLAN_NAME or x["state"].get("mode") != "timing":
            continue
        for r in x["state"].get("timing_blocks") or []:
            src = os.path.join(d, r["file"])
            if (r["basis"], int(r["k"])) == Q.CROSSCHECK_BLOCK and os.path.isfile(src) \
                    and Q.sha256_file(src) == r["file_sha256"]:
                keep = os.path.join(out, "timing_reference")
                os.makedirs(os.path.join(keep, "blocks"), exist_ok=True)
                if os.path.abspath(d) != os.path.abspath(keep):
                    shutil.copyfile(src, os.path.join(keep, r["file"]))
                    for name in (STATE, LEDGER):
                        shutil.copyfile(os.path.join(d, name), os.path.join(keep, name))
                return ("stored record (the timing run's)", os.path.join(keep, r["file"]), r["counts"])
    return None


def run_code(codes):
    for c in PRIORITY:
        if c in codes:
            return c
    return max(codes) if codes else 1


class _Proc(object):
    """A worker: a subprocess of pq_run.py."""

    def __init__(self, argv, gpu, log_path):
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self.lf = open(log_path, "a", encoding="utf-8")
        self.p = subprocess.Popen([sys.executable, "-B", os.path.join(HERE, "pq_run.py")] + argv, env=env,
                                  stdout=self.lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def poll(self):
        return self.p.poll()

    def stop(self):
        try:
            self.p.send_signal(signal.SIGTERM)
        except Exception:
            pass

    def wait(self, timeout=None):
        try:
            return self.p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None


def supervise(procs, poll_s=5.0, grace_s=140.0):
    """Waits for every worker.  When one ends with a code other than 0 (a stop, a defect, an error, a signal), the
    others are signalled (they close what they can and write their state).  A signal to the launcher is passed on.
    Returns the exit codes in order."""
    signalled = False
    t_sig = None
    while True:
        codes = [p.poll() for p in procs]
        if all(c is not None for c in codes):
            return codes
        bad = [c for c in codes if c not in (None, 0)]
        if (bad or _SIG["v"] is not None) and not signalled:
            for p, c in zip(procs, codes):
                if c is None:
                    p.stop()
            signalled, t_sig = True, time.time()
            log("a worker ended with %r (or a signal came): the other worker(s) are asked to stop" % (bad,))
        if signalled and time.time() - t_sig > grace_s:
            return [p.poll() if p.poll() is not None else 6 for p in procs]
        time.sleep(poll_s)


def gpu_count():
    try:
        out = subprocess.run([sys.executable, "-c", "import torch;print('N', torch.cuda.device_count())"],
                             capture_output=True, text=True, timeout=300)
        for ln in out.stdout.splitlines():
            if ln.startswith("N "):
                return int(ln.split()[1])
    except Exception:
        pass
    return 0


def main(argv=None, runner=None, n_gpus=None):
    ap = argparse.ArgumentParser()
    for name in ("--out", "--weights", "--plan", "--amendment", "--notebook"):
        ap.add_argument(name, required=True)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--amendment3", default=None, help="PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md")
    ap.add_argument("--prior", action="append", default=[])
    ap.add_argument("--deadline-epoch", default=None)
    ap.add_argument("--extra", action="append", default=[], help="an argument passed on to every worker (tests)")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, lambda n, f: _SIG.__setitem__("v", n))
        except Exception:
            pass
    runner = runner or (lambda args, gpu, name: _Proc(args, gpu, os.path.join(out, name + "_console.log")))
    code, codes, mode_text = 1, [], None
    try:
        if (Q.sha256_file(a.amendment) != Q.AMENDMENT_SHA256 or Q.sha256_file(a.plan) != Q.PLAN_SHA256
                or not (a.amendment3 and os.path.isfile(a.amendment3))
                or Q.sha256_file(a.amendment3) != Q.AMENDMENT3_SHA256):
            log("REFUSED: the plan, amendment 1 or amendment 3 differs from the pins of pq_core")
            return 10
        prior_dir = os.path.join(out, "prior_merged")
        st, _led = merge_dirs(a.prior, prior_dir)
        if st.get("stopped"):
            log("REFUSED: an earlier notebook STOPPED: %s" % (json.dumps(st["stopped"])[:300],))
            return 10
        log("earlier notebooks merged: %d blocks recorded; %d without a record (card 0: %d, card 1: %d)"
            % (len(st["blocks"]), len(Q.remaining(st)), len(Q.remaining(st, part=0)), len(Q.remaining(st, part=1))))
        n = gpu_count() if n_gpus is None else int(n_gpus)
        log("torch.cuda.device_count() = %d" % (n,))
        common = ["--weights", a.weights, "--plan", a.plan, "--amendment", a.amendment, "--notebook", a.notebook,
                  "--workers", "1"] + (["--rules", a.rules] if a.rules else []) + list(a.extra)
        if a.deadline_epoch:
            common += ["--deadline-epoch", str(a.deadline_epoch)]
        if n < 2:
            mode_text = "ONE card only: the single-card path of the plan (no cross-check between cards)"
            log(mode_text)
            codes = supervise([runner(["--mode", "full", "--out", os.path.join(out, "w0"), "--prior", prior_dir,
                                       "--worker", "single"] + common + ["--workers", "2"], None, "w0")])
            code = run_code(codes)
            return code
        mode_text = "two cards (amendment 1)"
        ref = find_reference(a.prior, st, prior_dir, out)
        if not ref:
            log("REFUSED: block %s has no stored record (neither the enumeration's nor the timing run's): the "
                "cross-check of amendment 1 cannot be made" % (Q.block_id(*Q.CROSSCHECK_BLOCK),))
            return 10
        log("cross-check reference: %s" % (ref[0],))
        bid = Q.block_id(*Q.CROSSCHECK_BLOCK)
        log("cross-check: both cards evaluate %s" % (bid,))
        cc = [runner(["--mode", "crosscheck", "--timing-blocks", "%s-%d" % Q.CROSSCHECK_BLOCK,
                      "--out", os.path.join(out, "cc%d" % g), "--worker", "cc%d" % g] + common, g, "cc%d" % g)
              for g in (0, 1)]
        codes = supervise(cc)
        if any(c != 0 for c in codes):
            code = run_code(codes)
            log("the cross-check runs ended with %r: no new block is started" % (codes,))
            return code
        results = [(ref[0], dict(np.load(ref[1])), ref[2])]
        for g in (0, 1):
            cs = Q.read_json(os.path.join(out, "cc%d" % g, STATE))
            rec = [r for r in cs.get("timing_blocks") or [] if (r["basis"], int(r["k"])) == Q.CROSSCHECK_BLOCK][0]
            results.append(("card %d" % g, dict(np.load(os.path.join(out, "cc%d" % g, rec["file"]))), rec["counts"]))
        diffs = Q.crosscheck_differences(results)
        Q.write_json_atomic(os.path.join(out, "PQ_CROSSCHECK.json"),
                            {"block": bid, "reference": ref[0], "identical": not diffs, "differences": diffs[:200],
                             "utc": Q.now_utc()})
        if diffs:
            log("CROSS-CHECK FAILED (%d differences; PQ_CROSSCHECK.json): the run stops before any new block"
                % (len(diffs),))
            return Q.EXIT_CROSSCHECK
        log("cross-check passed: the two cards and the stored record are identical on %s" % (bid,))
        ws = [runner(["--mode", "full", "--part", str(g), "--out", os.path.join(out, "w%d" % g), "--prior", prior_dir,
                      "--worker", "gpu%d" % g] + common, g, "w%d" % g) for g in (0, 1)]
        codes = supervise(ws)
        code = run_code(codes)
        return code
    except BaseException:
        log("LAUNCHER ERROR:\n" + traceback.format_exc())
        code = 1
        return code
    finally:
        try:
            final(out, a, code, codes, mode_text)
        except Exception:
            log("the final merge failed:\n" + traceback.format_exc())


def final(out, a, code, codes, mode_text):
    """The final merge into <out> (the layout of a one-card run), the verdict and the summary."""
    dirs = [os.path.join(out, x) for x in ("prior_merged", "w0", "w1", "cc0", "cc1")]
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        return
    st, led = merge_dirs(dirs, out)
    v = Q.verdict(st)
    hits = {"study": Q.PLAN_NAME, "plan_sha256": Q.PLAN_SHA256, "amendment_sha256": Q.AMENDMENT_SHA256,
            "mode": "full", "hits": st["failing_pairs_f64"],
            "what": "every pair failing in double precision, for the two proofs (merged over the cards)"}
    Q.write_json_atomic(os.path.join(out, "pq_failing_pairs_f64.json"), hits)
    summ = {"study": Q.PLAN_NAME, "amendment": Q.AMENDMENT_NAME, "exit_code": code, "worker_exit_codes": codes,
            "cards": mode_text, "verdict": v, "ledger": {"uses": led["uses"], "runs": len(led["runs"]),
                                                          "interrupted_not_recorded": led["interrupted_not_recorded"]},
            "blocks_recorded": len(st["blocks"]),
            "blocks_without_record": {"card 0": len(Q.remaining(st, part=0)), "card 1": len(Q.remaining(st, part=1))},
            "failing_pairs_f64": len(st["failing_pairs_f64"]), "utc": Q.now_utc()}
    Q.write_json_atomic(os.path.join(out, "pq_summary.json"), summ)
    if st.get("stopped"):
        Q.write_json_atomic(os.path.join(out, "PQ_STOPPED.json"), st["stopped"])
    lines = ["PAIRS AT d = 9 (PLAN_ESTUDIO_PAREJAS_D9.md + amendment 1) -- %s" % (mode_text,),
             "exit %s (workers %s)" % (code, codes),
             "case (%s): %s" % (v["case"], v["sentence"]),
             "blocks recorded %d of %d; X %d of %d, Z %d of %d" % (
                 len(st["blocks"]), len(Q.schedule()), v["per_basis"]["X"]["blocks_done"],
                 v["per_basis"]["X"]["blocks_in_all"], v["per_basis"]["Z"]["blocks_done"],
                 v["per_basis"]["Z"]["blocks_in_all"]),
             "ledger (own; never added to rule 3's): %s" % (json.dumps(led["uses"], sort_keys=True),)]
    with open(os.path.join(out, "PQ_SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for ln in lines:
        log(ln)


if __name__ == "__main__":
    sys.exit(main())
