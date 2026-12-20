#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
session5b.py -- the session driver of PART B of session 5 (PLAN_SESION_5.md sections 2-7, written 2026-11-21 and
corrected twice the same day, before anything of it ran).  One command per step of vm/run_session5b.sh:

  plan-pin       prints the pinned SHA-256 of PLAN_SESION_5.md (s5b_core.PLAN5_SHA256, the ONE constant of part B)
  declaration    reads SESSION5B_EARLIER_RUNS.txt (plan section 7) and prints the number declared (0 for a first run)
  check-inputs   the plan's pin; the arithmetic of the plan's tables (s5b_core.self_consistency); the pinned inputs
                 of session5b_inputs/ (SHA-256 in search5.INPUT_FILES), the 490 patterns, session 3's images at d = 13,
                 rule 1 PASS for the Fast model and its margin; the prior of rule 3 (132,857 plus an earlier run of
                 part B, refused when declared and absent) -- and the ledger file of this run is created
  port-check     --d D: the port check of one distance (search5.port_check5; 300 inputs per basis, counted in the
                 ledger); exit 15 when a limit is exceeded, 4 when the zero syndrome gives a correction
  search         --d D: plan sections 2-3 at one distance (search5.run_search5); its exit codes are passed on
  nvidia-rows    checks the files of the hits of the list for NVIDIA's module (hit rows only, no all-zero row) and
                 writes nvidia_d<D>/nvidia_plan.json; prints, per distance with hits, 'D bases n_rows distinct'
  nvidia-reserve --d D: reserves NVIDIA's rows of one distance in the ledger of rule 3 (5 per row, basis and p, as
                 session3.py counted it) BEFORE the dump is launched; refused (exit 2, the dump is then not launched)
                 when the cap of rule 3 does not leave room; idempotent for the same file
  nvidia-passes  after NVIDIA's module and confirm_hits.py ran: counts APART what their own records say was made
                 (information; confirm_hits.py's own pass of my copy is counted apart, plan section 2)
  r43            plan section 4, R4.3 (s5b_rule4.run_r43) under session 4's memory guard (session4.MemoryGuardClock)
  r44            plan section 4, R4.4 with A2 inside (s5b_rule4.run_r44)
  summarize      s5b_summary.py: the verdicts, every item of plan section 5, the readings fixed in advance,
                 session5b_summary.json, SESSION5B_SUMMARY.txt (it only formats: no network, no matcher)

Folders inside --out: the ledger s5b_rule3_ledger_fast.json and s5b_passes_counted_apart.json; inputs_check.json;
port_check_d<D>.json; search_d<D>/ (search5.py's outputs); nvidia_d<D>/ (nvidia_plan.json, ref_nvidia/, confirm_nvidia/);
rule4/; session5b_summary.json, SESSION5B_SUMMARY.txt.

Exit codes of the commands: 0 done; 1 error; 2 refused or usage; 3 nothing to do (no hit); 4 stop rule 2; 5 a defect;
6 not finished (signal, time limit, R4.3's memory guard; the checkpoint is written); 8 the search found hits; 15 the
32-bit screen disagrees with my copy.  Nothing from NVIDIA is imported.  The Accurate model is never loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

import s5b_core as K
from _util import log, read_json, sha256_file, write_json

LEDGER_NAME = "s5b_rule3_ledger_fast.json"          # search5.LEDGER_NAME (a self-check)
PASSES_NAME = "s5b_passes_counted_apart.json"       # search5.PASSES_NAME
NVIDIA_PLAN_FILE = "nvidia_plan.json"
ROTATION_ORDER = K.ROTATION_ORDER                   # plan section 4: 21, 17, 13 (a self-check replaces it by (5,))
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 3, 4, 5, 6
EXIT_HITS, EXIT_SCREEN = 8, 15


class Refused(Exception):
    """An input, a pin or a declaration is not what the plan fixes: nothing is evaluated (exit code 2)."""


def check_plan(path):
    if not path or not os.path.isfile(path):
        raise Refused("%s is not found (%r): the session cannot be tied to its plan" % (K.PLAN_NAME, path))
    got = sha256_file(path)
    if got != K.PLAN5_SHA256:
        raise Refused("%s has SHA-256 %s, but the code pins %s (the text after the last entry of its section 9): a "
                      "changed plan needs the code to pin it first" % (K.PLAN_NAME, got, K.PLAN5_SHA256))
    return got


def nvidia_dir(out, d):
    return os.path.join(out, "nvidia_d%d" % (int(d),))


def _dir(path):
    return path if (path and os.path.isdir(path)) else None


def _cfg(args, d=13, **kw):
    """The configuration of one distance with this run's folders (also used only to open the ledger)."""
    import search5 as S5
    sd = S5.search_dir(args.out, d)
    return S5.make_config(d, out=sd, ledger_path=os.path.join(args.out, LEDGER_NAME),
                          passes_path=os.path.join(args.out, PASSES_NAME), inputs_dir=args.inputs_dir,
                          prior_dir=_dir(args.prior_dir), earlier_runs=int(args.earlier_runs), **kw)


def _load_fast(path):
    import s3_common as C
    if not path or not os.path.isfile(path):
        raise Refused("the Fast weight file is not given or not found (%r)" % (path,))
    return C.load_model(path, "fast", C.FAST_SHA256)             # registered for certify_interval as 'fast'


def _screen(net, require_gpu):
    import screen_torch
    try:
        return screen_torch.TorchScreen(net, device="auto", require_gpu=bool(require_gpu))
    except screen_torch.ScreenSetupError as exc:
        raise Refused("the 32-bit screen cannot be built as the plan fixes it: %s" % (exc,))


def _distance(args):
    d = int(args.d or 0)
    if d not in K.DISTANCES:
        raise Refused("--d must be one of %r (PLAN_SESION_5.md section 2), got %r" % (K.DISTANCES, args.d))
    return d


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------

def cmd_declaration(args):
    if not args.file or not os.path.isfile(args.file):
        print("REFUSED: the declaration of earlier runs (%s) is missing: the code dataset must carry it (kaggle/"
              "PASOS_KAGGLE_S5B.md, paso 1)" % (args.file,))
        return EXIT_USAGE
    with open(args.file, "r", encoding="utf-8") as f:
        try:
            n = K.parse_declaration(f.read())
        except ValueError as exc:
            print("REFUSED: %s" % (exc,))
            return EXIT_USAGE
    print(n)
    return EXIT_OK


def cmd_check_inputs(args):
    import search4 as S4
    import search5 as S5
    K.self_consistency()
    plan_sha = check_plan(args.plan)
    rules_sha = sha256_file(args.rules) if (args.rules and os.path.isfile(args.rules)) else None
    shas = S5.check_inputs(args.inputs_dir)
    cfg = _cfg(args)
    inputs = S5.load_inputs(cfg, S5.FAST_SHA256)
    cases = inputs["cases"]
    ref = inputs["transfer_reference"] or {}
    ledger, info = S5.open_ledger(cfg, S5.FAST_SHA256)       # every guard across runs, here, before anything runs
    pdir = _dir(args.prior_dir)
    prior_files = dict((n, sha256_file(os.path.join(pdir, n))) for n in sorted(os.listdir(pdir))
                       if os.path.isfile(os.path.join(pdir, n))) if pdir else {}
    rep = {"plan_sha256": plan_sha, "plan_sha256_pinned": K.PLAN5_SHA256, "rules_sha256": rules_sha,
           "rules_sha256_is_the_known_one": rules_sha == K.RULES_SHA256_KNOWN, "inputs_sha256": shas,
           "patterns": len(cases), "patterns_per_basis": dict((b, sum(1 for c in cases if c["basis"] == b)) for b in K.BASES),
           "three_fault_patterns": sum(1 for c in cases if c["n_faults"] == 3), "session3_images_at_d13": len(ref),
           "rule1_fast": (inputs["session1"] or {}).get("rule1"), "margin_fast": (inputs["session1"] or {}).get("margin"),
           "earlier_runs_declared": int(args.earlier_runs), "prior_of_rule3": int(ledger.d["prior_evaluations"]),
           "prior_info": info, "ledger": ledger.report(), "planned_use": [list(r) for r in K.PLANNED_USE],
           "planned_total": K.PLANNED_TOTAL, "planned_part_b": K.planned_part_b(), "not_planned": K.NOT_PLANNED,
           "session5b_prior_files_sha256": prior_files, "checked_utc": S4._now()}
    write_json(os.path.join(args.out, "inputs_check.json"), rep)
    print("%s SHA-256 %s (the pinned value)" % (K.PLAN_NAME, plan_sha))
    print("REGLAS_DE_PARADA.md SHA-256 %s (%s)" % (rules_sha, "the accepted file" if rep["rules_sha256_is_the_known_one"]
                                                    else "NOT the file known at the time of writing; rules_gate.py decides"))
    print("inputs: %s" % (", ".join("%s %s" % (k, v[:12]) for k, v in sorted(shas.items())),))
    print("patterns: %d (%s); three-fault patterns %d; session 3's images at d = 13: %d; rule 1 of the Fast model: %s, "
          "margin %r" % (len(cases), rep["patterns_per_basis"], rep["three_fault_patterns"], len(ref), rep["rule1_fast"],
                         rep["margin_fast"]))
    print("rule 3, Fast model: prior %d (session 3: %d; reserved for part A: %d; earlier runs of part B: %d passes, %s "
          "run(s); declared earlier runs: %d); already started in this folder: %d; allowed: %d; planned for part B: %d%s"
          % (int(ledger.d["prior_evaluations"]), K.S3_FAST_TOTAL, K.PART_A_RESERVED, info.get("earlier_passes"),
             info.get("earlier_runs"), int(args.earlier_runs), ledger.started, ledger.allowance(), K.planned_part_b(),
             "; NOTE: " + info["note"] if info.get("note") else ""))
    for name, sha in sorted(prior_files.items()):
        print("session5b_prior/%s: SHA-256 %s" % (name, sha))
    print("RESULT: INPUTS OK")
    return EXIT_OK


def cmd_port_check(args):
    d = _distance(args)
    import search5 as S5                # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
    import search4 as S4
    net = _load_fast(args.fast)
    scr = _screen(net, args.require_gpu)
    cfg = _cfg(args, d)
    ledger, _info = S5.open_ledger(cfg, net.sha256)
    states = {}
    for b in K.BASES:
        st = S4.build_state(d, d, b)
        if d == 13 and (st.circuit_sha256 != S4.D13_CIRCUITS[b] or st.n_mech != S4.PLAN_S_COUNTS[b]):
            raise Refused("basis %s: the d = 13 circuits are not session 3's (%r, %d mechanisms)" % (b, st.circuit_sha256, st.n_mech))
        states[b] = st
    need = 2 * K.PORT_CHECK_INPUTS * len(K.BASES)
    if ledger.allowance() < need:
        raise Refused("the ledger of rule 3 leaves %d passes; the port check at d' = %d needs %d" % (ledger.allowance(), d, need))
    rep = S5.port_check5(net, scr, d, ledger, states=states, cfg=cfg,
                         out_path=os.path.join(args.out, "port_check_d%d.json" % (d,)))
    zero = dict((b, v.get("zero_syndrome_decisions_on")) for b, v in rep["bases"].items())
    nonfinite = dict((b, int(v.get("non_finite_screen_logits") or 0)) for b, v in rep["bases"].items())
    print("port check d' = %d: passed %s; screen %s; zero syndrome (decisions equal to 1): %s; screen logits not finite: %s"
          % (d, rep["passed"], dict((k, rep["screen"].get(k)) for k in ("device", "dtype", "gpu_name", "tf32_probe_exact")),
             zero, nonfinite))
    if any(int((v or {}).get("my_copy_f64") or 0) > 0 for v in zero.values()):
        print("RESULT: STOP RULE 2: a correction on the zero syndrome (my copy)")
        return EXIT_RULE2
    if any(n > 0 for n in nonfinite.values()):
        print("RESULT: SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (the port check: screen logits not finite)")
        return EXIT_SCREEN
    if any(int((v or {}).get("screen") or 0) > 0 for v in zero.values()):
        print("RESULT: STOP RULE 2: a correction on the zero syndrome (the port)")
        return EXIT_RULE2
    if not rep["passed"]:
        print("RESULT: SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (the port check at d' = %d)" % (d,))
        return EXIT_SCREEN
    print("RESULT: PORT CHECK PASSED")
    return EXIT_OK


def cmd_search(args):
    d = _distance(args)
    check_plan(args.plan)
    import search5 as S5                # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
    import search4 as S4
    net = _load_fast(args.fast)
    scr = _screen(net, args.require_gpu)
    S4.install_sigterm()
    cfg = _cfg(args, d, time_limit_min=float(args.time_limit_min or 0.0),
               extra={"plan_sha256": K.PLAN5_SHA256, "earlier_runs_declared": int(args.earlier_runs)})
    code, summary = S5.run_search5(net, scr, cfg)
    log("search d' = %d: exit code %s; ended %s; hits %s" % (d, code, summary.get("finished"), summary.get("hits_total")))
    return int(code)


def nvidia_plan(out, d):
    """The file of the hits of the list of one distance for NVIDIA's module, checked: its .npz has the SHA-256 its
    .json states, every basis has n_rows rows, no row is the all-zero syndrome (the author's yes covers the hits
    only).  Writes nvidia_d<d>/nvidia_plan.json (what an earlier call of this run reserved or counted is kept).
    Returns (exit code, plan): 3 without hits at this distance, 5 on a defect."""
    import numpy as np
    import search5 as S5
    sd, tag = S5.search_dir(out, d), S5.tag_of(d)
    meta_path = os.path.join(sd, "%s_hits_for_nvidia.json" % (tag,))
    npz = os.path.join(sd, "%s_hits_for_nvidia.npz" % (tag,))
    ndir = nvidia_dir(out, d)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    if not (os.path.isfile(meta_path) and os.path.isfile(npz)):
        return EXIT_NOTHING, {"run": False, "distance": int(d),
                              "reason": "no file of hits for NVIDIA's module at d' = %d (no hit on the list): NVIDIA's "
                                        "code is not run at this distance" % (d,)}
    os.makedirs(ndir, exist_ok=True)

    def defect(text):
        plan = {"run": False, "distance": int(d), "defect": text}
        write_json(plan_path, plan)
        return EXIT_DEFECT, plan

    meta = read_json(meta_path)
    sha = sha256_file(npz)
    if sha != meta.get("file_sha256"):
        return defect("the .npz has SHA-256 %s, its .json says %s" % (sha, meta.get("file_sha256")))
    bases = list(meta.get("bases") or [])
    n_rows = int(meta.get("n_rows") or 0)
    if int(meta.get("distance") or 0) != int(d) or meta.get("model") != "fast":
        return defect("the file says model %r, distance %r; expected the Fast model at d' = %d" % (meta.get("model"), meta.get("distance"), d))
    with np.load(npz, allow_pickle=False) as z:
        for b in bases:
            dets = np.asarray(z["dets_" + b])
            if dets.shape[0] != n_rows:
                return defect("basis %s has %d rows, the .json says %d" % (b, dets.shape[0], n_rows))
            if (dets.reshape(n_rows, -1).sum(axis=1) == 0).any():
                return defect("basis %s holds an all-zero row: NVIDIA's code must run on hits only" % (b,))
    per = dict((b, int(v)) for b, v in (meta.get("hits_per_basis") or {}).items())
    if any(v > K.LIST_LIMIT for v in per.values()) or n_rows > max(K.LIST_LIMIT, K.NVIDIA_MIN_ROWS):
        return defect("more than %d hits or rows in a basis (%r, %d rows): not the list of plan section 4" % (K.LIST_LIMIT, per, n_rows))
    b2, n2, passes = K.nvidia_rows(per)
    if b2 != bases or n2 != n_rows:
        return defect("the rows of the file (%r, %d) are not those the list gives (%r, %d)" % (bases, n_rows, b2, n2))
    plan = {"run": True, "distance": int(d), "file": npz, "meta": meta_path, "file_sha256": sha, "bases": ",".join(bases),
            "n_rows": n_rows, "distinct_hits_sent": int(sum(per.values())), "hits_per_basis": per,
            "ledger_passes_to_reserve": passes,
            "ledger_passes_meaning": "rows x bases x 2 p x 5 (fp64, asshipped, asshipped_nocompile, the unmodified program "
                                     "with and without torch.compile), reserved in the ledger of rule 3 BEFORE the dump is "
                                     "launched, as session3.py counted it (PLAN_SESION_5.md section 2)",
            "ledger_reserved": 0, "reserved_for_sha256": None, "passes_counted_apart": {}}
    old = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if old.get("file_sha256") == sha:
        for k in ("ledger_reserved", "reserved_for_sha256", "passes_counted_apart", "reserved_utc"):
            if k in old:
                plan[k] = old[k]
    write_json(plan_path, plan)
    return EXIT_OK, plan


def cmd_nvidia_rows(args):
    worst, any_run = EXIT_NOTHING, False
    for d in K.ROTATION_ORDER:
        code, plan = nvidia_plan(args.out, d)
        if code == EXIT_DEFECT:
            print("DEFECT d' = %d: %s" % (d, plan.get("defect")))
            worst = EXIT_DEFECT
        elif code == EXIT_OK:
            any_run = True
            print("NVIDIA_ROWS %d %s %d %d" % (d, plan["bases"], plan["n_rows"], plan["distinct_hits_sent"]))
        else:
            print("NO HIT d' = %d: %s" % (d, plan["reason"]))
    if worst == EXIT_DEFECT:
        return EXIT_DEFECT
    return EXIT_OK if any_run else EXIT_NOTHING


def cmd_nvidia_reserve(args):
    """NVIDIA's rows of one distance in the ledger of rule 3, BEFORE its dump is launched (write-ahead)."""
    d = _distance(args)
    import search4 as S4
    import search5 as S5
    plan_path = os.path.join(nvidia_dir(args.out, d), NVIDIA_PLAN_FILE)
    plan = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if not plan.get("run"):
        print("REFUSED: no plan for NVIDIA's module at d' = %d (%s)" % (d, plan.get("reason") or plan.get("defect")))
        return EXIT_USAGE
    need = int(plan["ledger_passes_to_reserve"])
    if plan.get("reserved_for_sha256") == plan.get("file_sha256") and int(plan.get("ledger_reserved") or 0) == need:
        print("RESULT: ALREADY RESERVED: %d passes for NVIDIA's rows at d' = %d" % (need, d))
        return EXIT_OK
    ledger, _info = S5.open_ledger(_cfg(args, d), S5.FAST_SHA256)
    if ledger.allowance() < need:
        print("RESULT: REFUSED: the ledger of rule 3 leaves %d passes; NVIDIA's rows at d' = %d need %d: the dump is not "
              "launched (R4.2 at this distance is 'not decided')" % (ledger.allowance(), d, need))
        return EXIT_USAGE
    ledger.count(K.use_key("nvidia_rows", d), need)              # on disk before NVIDIA's code runs
    plan.update({"ledger_reserved": need, "reserved_for_sha256": plan.get("file_sha256"), "reserved_utc": S4._now()})
    write_json(plan_path, plan)
    print("RESULT: RESERVED %d passes for NVIDIA's rows at d' = %d (%d rows x %d bases x %d p x %d); ledger: %d counted, %d "
          "left" % (need, d, int(plan["n_rows"]), len(str(plan["bases"]).split(",")), len(K.PS), K.NVIDIA_PASSES_PER_ROW,
                    ledger.total(), ledger.allowance()))
    return EXIT_OK


def cmd_nvidia_passes(args):
    """Counted APART (information, never in the ledger): what NVIDIA's own records say ran, and confirm_hits.py's own
    pass of my copy (plan section 2), per distance; idempotent (the counted values are kept in nvidia_plan.json)."""
    import session4 as S4D
    done_any = False
    for d in K.ROTATION_ORDER:
        ndir = nvidia_dir(args.out, d)
        plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
        plan = read_json(plan_path) if os.path.isfile(plan_path) else {}
        if not plan.get("run"):
            continue
        done_any = True
        counts, notes = S4D.nvidia_count_from_records(ndir)
        done = dict((str(k), int(v)) for k, v in (plan.get("passes_counted_apart") or {}).items())
        adds = {}
        for k, v in counts.items():
            delta = int(v) - int(done.get(k, 0))
            if delta > 0:
                adds["%s_d%d" % (k, d)] = delta
            done[k] = max(int(v), int(done.get(k, 0)))
        S4D._passes_add(os.path.join(args.out, PASSES_NAME), adds)
        plan["passes_counted_apart"] = done
        plan["passes_notes"] = notes
        write_json(plan_path, plan)
        print("d' = %d: from the records (counted apart): %s; reserved in the ledger before the dump: %s%s"
              % (d, json.dumps(counts, sort_keys=True), plan.get("ledger_reserved"),
                 "" if not notes else "; notes: " + " | ".join(notes)))
    if not done_any:
        print("NOTHING TO COUNT: NVIDIA's step was not planned at any distance")
        return EXIT_NOTHING
    return EXIT_OK


def _write_defect(out, name, exc):
    d = os.path.join(out, "rule4")
    os.makedirs(d, exist_ok=True)
    write_json(os.path.join(d, name), {"defect": "%s: %s" % (type(exc).__name__, exc)})


def cmd_r43(args):
    import s5b_rule4 as R               # first import of search5 / screen_torch inside
    import s3_common as C
    import search4 as S4
    import search5 as S5
    import session4 as S4D
    lists, searches = R.load_lists(args.out)
    if not any(lists.values()):
        print("NO HIT: nothing for R4.3")
        return EXIT_NOTHING
    net = _load_fast(args.fast)                 # the published Fast file (SHA-256 checked by the loader)
    ledger, _info = S5.open_ledger(_cfg(args), S5.FAST_SHA256)
    passes = S4.PassCounter(os.path.join(args.out, PASSES_NAME))
    C.install_sigterm()
    lim = S4D.r43_memory_limits(rss_at_start=S4D.rss_bytes())
    clock = S4D.MemoryGuardClock(C.Clock(float(args.time_limit_min or 0.0)), lim["rss_limit_bytes"],
                                 lim["mem_available_floor_bytes"])
    log("R4.3 memory guard: the process stops cleanly above %.2f GB of resident memory, or below %.2f GB of available "
        "memory (the run script starts the step again inside its 90 minutes)"
        % (lim["rss_limit_bytes"] / 2.0 ** 30, lim["mem_available_floor_bytes"] / 2.0 ** 30))
    uses = [K.use_key("r43_passes", d) for d in ROTATION_ORDER]
    before = sum(ledger.used(u, with_prior=False) for u in uses)
    started_utc = S4D._utc_now()
    try:
        code, res = R.run_r43(args.out, net, lists, searches, ledger, passes,
                              time_limit_min=float(args.time_limit_min or 0.0), restart=bool(args.restart), clock=clock,
                              prior_dir=_dir(args.prior_dir), inputs_dir=args.inputs_dir, rotation_order=ROTATION_ORDER)
    except (R.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r43.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    log("R4.3 memory guard: peak resident memory %.2f GB over %d checks" % (clock.peak_rss / 2.0 ** 30, clock.checks))
    memory_stop = code == EXIT_NOT_FINISHED and str(res.get("cut") or "").startswith(S4D.R43_MEMORY_CUT_PREFIX)
    S4D.record_r43_start(os.path.join(args.out, R.RULE4_DIR), code, res,
                         sum(ledger.used(u, with_prior=False) for u in uses) - before, clock, lim, memory_stop, started_utc)
    print("RESULT: R4.3 %s: certified %s, failed %s, not decided %s%s"
          % ("ended" if code == EXIT_OK else ("STOPPED BY ITS MEMORY GUARD" if memory_stop else "STOPPED"),
             res["certified"], res["failed"], res["not_decided"], "" if not res.get("cut") else " (cut: %s)" % (res["cut"],)))
    return code


def cmd_r44(args):
    import s5b_rule4 as R
    import s3_common as C
    import s4_rule4 as R4
    import search4 as S4
    import search5 as S5
    lists, searches = R.load_lists(args.out)
    if not any(lists.values()):
        print("NO HIT: nothing for R4.4")
        return EXIT_NOTHING
    if str(args.max_events) == "auto":
        me, mem = R4.max_events_from_memory(R4.mem_available_bytes())
    else:
        me = int(args.max_events)
        mem = {"max_events": me, "condition": "given on the command line (%s)" % (args.max_events,)}
    log("R4.4: up to %d events (%s)" % (me, mem.get("condition")))
    ledger, _info = S5.open_ledger(_cfg(args), S5.FAST_SHA256)
    passes = S4.PassCounter(os.path.join(args.out, PASSES_NAME))
    cache = {}

    def net_loader():
        if "net" not in cache:
            cache["net"] = _load_fast(args.fast)
        return cache["net"]

    C.install_sigterm()
    try:
        code, res = R.run_r44(args.out, lists, searches, ledger, passes, me, memory_info=mem,
                              time_limit_min=float(args.time_limit_min or 0.0), net_loader=net_loader,
                              restart=bool(args.restart), prior_dir=_dir(args.prior_dir), rotation_order=ROTATION_ORDER)
    except (R.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r44.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    print("RESULT: R4.4 %s: holds %s, does not hold %s, not decided %s%s; A2 verdicts %s (not reached inside the limit: "
          "%s)" % ("ended" if code == EXIT_OK else "STOPPED", res["holds"], res["does_not_hold"], res["not_decided"],
                   "" if not res.get("cut") else " (cut: %s)" % (res["cut"],),
                   json.dumps(res["a2"]["verdicts"], sort_keys=True), res["a2"]["not_reached"]))
    return code


def cmd_summarize(args):
    import s5b_summary as SUM
    code, _S = SUM.summarize(args.out, args)
    return code


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

COMMANDS = ("plan-pin", "declaration", "check-inputs", "port-check", "search", "nvidia-rows", "nvidia-reserve",
            "nvidia-passes", "r43", "r44", "summarize")


def build_parser():
    ap = argparse.ArgumentParser(description="Part B of session 5 of Idea A (PLAN_SESION_5.md sections 2-7).")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--out", default=None, help="the output folder of part B (all steps but plan-pin, declaration)")
    ap.add_argument("--d", type=int, default=0, help="the distance d' (13, 17 or 21): port-check, search, nvidia-reserve")
    ap.add_argument("--file", default=None, help="declaration: SESSION5B_EARLIER_RUNS.txt")
    ap.add_argument("--plan", default=None, help="PLAN_SESION_5.md (check-inputs, search)")
    ap.add_argument("--rules", default=None, help="REGLAS_DE_PARADA.md (check-inputs: its SHA-256 is recorded)")
    ap.add_argument("--inputs-dir", default=None, help="session5b_inputs/ of the code dataset")
    ap.add_argument("--prior-dir", default=None, help="optional: session5b_prior/ (the ledger, and the checkpoints, of "
                                                      "the last earlier run of part B)")
    ap.add_argument("--earlier-runs", type=int, default=0, help="the number of earlier runs of part B declared")
    ap.add_argument("--fast", default=None, help="the Fast .safetensors file")
    ap.add_argument("--require-gpu", action="store_true", help="the screen must run on a graphics card")
    ap.add_argument("--time-limit-min", type=float, default=0.0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--max-events", default="auto", help="r44: 'auto' (24 when the memory allows, else 20), or a number")
    ap.add_argument("--restart", action="store_true", help="r43, r44: move the step's checkpoint aside")
    for name in ("status", "reason", "rules-sha", "plan-sha", "code-hash", "gpu", "minutes", "declared", "stop-code"):
        ap.add_argument("--" + name, default="")
    ap.add_argument("--steps-tsv", default=None)
    ap.add_argument("--flags", default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "plan-pin":
        print(K.PLAN5_SHA256)
        return EXIT_OK
    if args.command == "declaration":
        return cmd_declaration(args)
    if not args.out:
        print("REFUSED: --out is needed")
        return EXIT_USAGE
    os.makedirs(args.out, exist_ok=True)
    import s3_common as C
    table = {"check-inputs": cmd_check_inputs, "port-check": cmd_port_check, "search": cmd_search,
             "nvidia-rows": cmd_nvidia_rows, "nvidia-reserve": cmd_nvidia_reserve, "nvidia-passes": cmd_nvidia_passes,
             "r43": cmd_r43, "r44": cmd_r44, "summarize": cmd_summarize}
    try:
        return table[args.command](args)
    except (Refused, C.InputError) as exc:
        log("REFUSED: %s" % (exc,))
        print("RESULT: REFUSED: %s" % (exc,))
        return EXIT_USAGE
    except C.Stop as exc:
        log("STOPPED (%s): %s" % (exc.kind, exc.reason))
        print("RESULT: NOT FINISHED: %s" % (exc.reason,))
        return EXIT_NOT_FINISHED
    except C.CertificateDefect as exc:
        log("DEFECT OF A CERTIFICATE MODULE: %s" % (exc,))
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    except (AssertionError, RuntimeError) as exc:
        traceback.print_exc()
        if "BUDGET GUARD" in str(exc):
            print("RESULT: BUDGET GUARD OF RULE 3: %s" % (exc,))
        elif isinstance(exc, RuntimeError) and "ledger" in str(exc):
            print("RESULT: REFUSED: %s" % (exc,))
            return EXIT_USAGE
        return EXIT_ERROR


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
