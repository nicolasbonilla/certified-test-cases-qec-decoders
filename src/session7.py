#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
session7.py -- the driver of session 7 of Idea A (PLAN_SESION_7.md, sixth text of 2026-11-25, written before
anything of it ran).  One command per step of vm/run_session7a.sh (part A, no graphics card) and vm/run_session7b.sh
(part B, graphics card):

  plan-pin        prints the pinned SHA-256 of PLAN_SESION_7.md (s7_core.PLAN7_SHA256, the ONE constant)
  declaration     reads SESSION7_EARLIER_RUNS.txt and prints the number declared (0 for part A, 1 for part B)
  check-inputs    the plan's pin; the plan's arithmetic; the SHA-256 of every input of plan section 1 and what the
                  inputs say; the candidates file (exactly 41 + 41 + 41 + 25 at d = 21); part A's module of session 5
                  (s5a_radius.py); the prior of rule 3 READ from the pinned ledger of session 6 (493,165) plus, in
                  part B, the ledger of part A; what the part may do (part A: no earlier run of session 7; part B:
                  the files of part A, and no part B before) -- and the ledger file of this run is created
  part A:
  candidates      the gate on the circuits (the four circuits and the numbers of mechanisms against their pins; path 1
                  of each basis is a chain from boundary to boundary) BEFORE any pass; stop rule 2 at d = 21; the 148
                  candidates, one double-precision pass each, counted first.  Exit 0 no hit; 8 hits; 4 stop rule 2;
                  5 a defect (path 1); 2 refused (a pin); 6 not finished
  r43, r44        rule 4 on the hits (s7_rule4.py: session 6's functions, called as they are), R4.3 under session 4's
                  memory guard
  part B:
  b-plan          the hits of part A with the two proofs at p = 0.006, their syndromes built again from their members
                  and compared with what part A certified; writes the file for NVIDIA's module and nvidia_plan.json;
                  prints 'NVIDIA_ROWS bases n_rows distinct passes'.  Exit 3 nothing to send; 5 a defect
  nvidia-reserve  reserves in the ledger, in ONE write BEFORE the dump: NVIDIA's rows (5 per row and basis, p = 0.006
                  only), confirm_hits.py's own pass of my copy on each distinct hit sent, NVIDIA's warm-up rows, and
                  the record 'part_b'; refused (exit 2) when a guard leaves no room
  nvidia-outcome  the outcome of R4.2 from the exit codes and the records (session 6's rule): exit 0 it ran; 3 'not
                  decided'; 11 a hard check failed
  nvidia-passes   compares what NVIDIA's records and confirm_hits.py's summary say ran with what was reserved; what
                  ran beyond the reserve is counted in the ledger then, and said (nothing is counted apart)
  both:
  summarize       s7_summary.py (--part a | b): it only reads files

Exit codes of the commands: 0 done; 1 error; 2 refused or usage; 3 nothing to do; 4 stop rule 2; 5 a defect; 6 not
finished (signal, time limit, R4.3's memory guard; the checkpoint is written); 8 hits; 11 a hard check of R4.2
failed.  Nothing from NVIDIA is imported.  The Accurate model is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

import s7_core as K
import s7_ledger as L

NVIDIA_PLAN_FILE = "nvidia_plan.json"
R42_OUTCOME_FILE = "r42_outcome.json"
MY_COPY_FILES = ("_util.py", "st_reader.py", "circuit.py", "encode.py", "model.py", "pipeline.py")   # _util._NUMERIC_SOURCES
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 3, 4, 5, 6
EXIT_HITS, EXIT_HARD = 8, 11
write_json = K.write_json_strict
Refused = K.Refused


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def check_plan(path):
    if not path or not os.path.isfile(path):
        raise Refused("%s is not found (%r): the session cannot be tied to its plan" % (K.PLAN_NAME, path))
    got = sha256_file(path)
    if got != K.PLAN7_SHA256:
        raise Refused("%s has SHA-256 %s, but the code pins %s: a changed plan needs the code to pin it first"
                      % (K.PLAN_NAME, got, K.PLAN7_SHA256))
    return got


def _dir(path):
    return path if (path and os.path.isdir(path)) else None


def _part(args):
    p = str(getattr(args, "part", "") or "a").lower()
    if p not in K.PARTS:
        raise Refused("--part must be a or b, got %r" % (p,))
    return p


def _open_ledger(args):
    """The ledger of this run, as every step opens it (the same prior, the same table), with what the part may do."""
    if not args.inputs_dir:
        raise Refused("--inputs-dir (%s/) is needed: the prior of rule 3 is read from the pinned ledger of session 6"
                      % (K.INPUTS_DIR_NAME,))
    led, info = L.open_ledger(os.path.join(args.out, K.LEDGER_NAME), K.FAST_SHA256,
                              os.path.join(args.inputs_dir, K.LEDGER_S6_FILE), prior_dir=_dir(args.prior_dir),
                              declared_runs=int(args.earlier_runs))
    why = L.part_refusal(_part(args), info)
    if why:
        raise Refused(why)
    return led, info


def _load_fast(path):
    import s3_common as C
    if not path or not os.path.isfile(path):
        raise Refused("the Fast weight file is not given or not found (%r)" % (path,))
    return C.load_model(path, "fast", C.FAST_SHA256)             # registered for certify_interval as 'fast'


def _said(args):
    """The six pinned inputs, checked by SHA-256 and by content (every command that uses them checks them again)."""
    import s7_eval as E
    shas = E.check_inputs(args.inputs_dir)
    return shas, E.read_inputs(args.inputs_dir)


def code_sha256():
    """The SHA-256 of confirm_hits.py, of the driver reference_dump.py and of my copy, as this run has them."""
    here = os.path.dirname(os.path.abspath(__file__))
    one = lambda name: sha256_file(os.path.join(here, name)) if os.path.isfile(os.path.join(here, name)) else None
    return {"confirm_hits.py": one("confirm_hits.py"), "reference_dump.py": one("reference_dump.py"),
            "my_copy": dict((n, one(n)) for n in MY_COPY_FILES)}


def versions():
    from _util import package_versions
    out = package_versions()
    for name in ("torch", "gmpy2"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", None) or (mod.version() if hasattr(mod, "version") else "unknown")
        except Exception as exc:
            out[name] = "NOT IMPORTABLE: %r" % (exc,)
    return out


def check_prior_files(prior_dir):
    """Part B: the files of part A that travelled in session7_prior/ -- the required ones are there; when the
    archive's SHA256SUMS.txt travelled too, every file it lists has its SHA-256; the results are those of this plan
    and of this candidates file, and complete.  Returns {name: sha256}.  Refused otherwise."""
    if not prior_dir:
        raise Refused("part B needs %s/ in the code dataset (the files of part A)" % (K.PRIOR_DIR_NAME,))
    missing = [n for n in K.PRIOR_REQUIRED if not os.path.isfile(os.path.join(prior_dir, n))]
    if missing:
        raise Refused("%s/ lacks %s: part B needs the ledger, the hit list and the certificate records of part A"
                      % (K.PRIOR_DIR_NAME, ", ".join(missing)))
    shas = dict((n, sha256_file(os.path.join(prior_dir, n))) for n in sorted(os.listdir(prior_dir))
                if os.path.isfile(os.path.join(prior_dir, n)))
    sums = os.path.join(prior_dir, "SHA256SUMS.txt")
    if os.path.isfile(sums):
        with open(sums, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[1] in shas and shas[parts[1]] != parts[0]:
                    raise Refused("%s/%s has SHA-256 %s, but part A's SHA256SUMS.txt says %s: the file changed on its way"
                                  % (K.PRIOR_DIR_NAME, parts[1], shas[parts[1]], parts[0]))
    res, hits = _read(os.path.join(prior_dir, K.RESULTS_FILE)), _read(os.path.join(prior_dir, K.HITS_FILE))
    for name, doc in ((K.RESULTS_FILE, res), (K.HITS_FILE, hits)):
        if doc.get("plan_sha256") != K.PLAN7_SHA256 or doc.get("candidates_file_sha256") != K.INPUT_FILES[K.CANDIDATES_FILE]:
            raise Refused("%s/%s was written for another plan or another candidates file" % (K.PRIOR_DIR_NAME, name))
        if doc.get("complete") is not True:
            raise Refused("%s/%s says that part A did not evaluate every candidate: part B does not start on an incomplete "
                          "part A" % (K.PRIOR_DIR_NAME, name))
    if int(res.get("n_evaluated") or 0) != K.N_CANDIDATES or int(res.get("n_hits") or 0) != len(hits.get("hits") or []):
        raise Refused("%s/: the results (%s evaluated, %s hits) and the hit list (%d hits) of part A do not agree"
                      % (K.PRIOR_DIR_NAME, res.get("n_evaluated"), res.get("n_hits"), len(hits.get("hits") or [])))
    return shas


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------

def cmd_declaration(args):
    if not args.file or not os.path.isfile(args.file):
        print("REFUSED: the declaration of earlier runs (%s) is missing: the code dataset must carry it (kaggle/"
              "PASOS_KAGGLE_S7.md)" % (args.file,))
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
    part = _part(args)
    K.self_consistency()
    plan_sha = check_plan(args.plan)
    rules_sha = sha256_file(args.rules) if (args.rules and os.path.isfile(args.rules)) else None
    shas, said = _said(args)
    here = os.path.dirname(os.path.abspath(__file__))
    radius_path = os.path.join(here, K.RADIUS_MODULE + ".py")
    if not os.path.isfile(radius_path):
        raise Refused("src/%s.py is missing: the comparison with W_min / 2 is made by that module only" % (K.RADIUS_MODULE,))
    if part == "a":
        import s7_rule4 as R7
        R7.R6.require_radius()                                   # Refused without the functions rule 4 calls
    ledger, info = _open_ledger(args)                            # every guard across the parts, before anything runs
    pdir = _dir(args.prior_dir)
    prior_files = check_prior_files(pdir) if part == "b" else (
        dict((n, sha256_file(os.path.join(pdir, n))) for n in sorted(os.listdir(pdir))
             if os.path.isfile(os.path.join(pdir, n))) if pdir else {})
    vers = versions()
    rep = {"part": part.upper(), "plan_sha256": plan_sha, "plan_sha256_pinned": K.PLAN7_SHA256, "rules_sha256": rules_sha,
           "rules_sha256_is_the_known_one": rules_sha == K.RULES_SHA256_KNOWN, "inputs_sha256": shas,
           "inputs_say": {"session1": said["session1"], "d21": said["d21"],
                          "path_1": dict((b, said["paths"][b]["mechanisms"]) for b in K.BASES),
                          "candidates": said["candidates_info"]},
           "radius_module": {"file": K.RADIUS_MODULE + ".py", "sha256": sha256_file(radius_path)},
           "versions": vers, "earlier_runs_declared": int(args.earlier_runs),
           "prior_of_rule3": int(ledger.d["prior_evaluations"]), "prior_info": info, "ledger": ledger.report(),
           "planned_use": [[t, v, list(u)] for t, v, u in K.PLANNED_USE], "session_may_count": K.SESSION_MAX,
           "never_above": K.GUARD_TOTAL, "code_sha256_for_r42": code_sha256(),
           "%s_files_sha256" % (K.PRIOR_DIR_NAME,): prior_files, "checked_utc": _now()}
    write_json(os.path.join(args.out, "inputs_check.json"), rep)
    print("%s SHA-256 %s (the pinned value)" % (K.PLAN_NAME, plan_sha))
    print("REGLAS_DE_PARADA.md SHA-256 %s (%s)" % (rules_sha, "the accepted file" if rep["rules_sha256_is_the_known_one"]
                                                    else "NOT the file known at the time of writing; rules_gate.py decides"))
    for name, sha in sorted(shas.items()):
        print("input %s: SHA-256 %s (the pinned value)" % (name, sha))
    ci = said["candidates_info"]
    print("the inputs say: rule 1 of the Fast model %s, margin %r; circuits at d = 21 and mechanisms (%d X, %d Z) as "
          "pinned; path 1: %d mechanisms per basis; candidates: %d in the four families %s, and %d of the family %s that "
          "are NOT evaluated" % (said["session1"]["rule1"], said["session1"]["margin"], K.N_MECH_D21["X"], K.N_MECH_D21["Z"],
                                 K.PATH_LEN, ci["evaluated"], json.dumps(ci["counts"], sort_keys=True),
                                 ci["not_evaluated"][K.NOT_EVALUATED_FAMILY], K.NOT_EVALUATED_FAMILY))
    print("libraries: %s" % (json.dumps(vers, sort_keys=True),))
    print("rule 3, Fast model: prior %d (read from the pinned ledger of session 6: %d + %d; earlier run of session 7: %d "
          "passes); already started in this folder: %d; session 7 may count %d in all (planned at most %d); never above %d"
          % (int(ledger.d["prior_evaluations"]), K.S6_PRIOR, K.S6_COUNTED, info.get("earlier_passes"), ledger.started,
             K.SESSION_MAX, K.PLANNED_TOTAL, K.GUARD_TOTAL))
    for name, sha in sorted(prior_files.items()):
        print("%s/%s: SHA-256 %s" % (K.PRIOR_DIR_NAME, name, sha))
    print("RESULT: INPUTS OK (part %s)" % (part.upper(),))
    return EXIT_OK


def cmd_candidates(args):
    import s7_eval as E
    import s3_common as C
    import search4 as S4
    if _part(args) != "a":
        raise Refused("the candidates are evaluated by part A only (part B evaluates no candidate)")
    check_plan(args.plan)
    shas, said = _said(args)
    net = _load_fast(args.fast)                                  # the published Fast file (SHA-256 checked by the loader)
    ledger, _info = _open_ledger(args)
    C.install_sigterm()
    clock = C.Clock(float(args.time_limit_min or 0.0))
    cdir = K.cand_dir(args.out)
    os.makedirs(cdir, exist_ok=True)
    gate_path = os.path.join(cdir, K.GATE_FILE)
    old_gate = _read(gate_path) if os.path.isfile(gate_path) else {}
    world = E.build_world(said)                                  # InputError: a pin differs; Defect: path 1.  No pass yet
    gate = dict(world["report"], plan_sha256=K.PLAN7_SHA256, inputs_sha256=shas, weights_sha256=net.sha256,
                written_utc=_now(), rule2=None)
    write_json(gate_path, gate)
    old_r2 = old_gate.get("rule2") or {}
    if ledger.used(K.U_RULE2, with_prior=False) >= len(K.BASES) and old_r2.get("fires") is False \
            and old_gate.get("weights_sha256") == net.sha256:
        # an earlier start of this step in this folder made (and counted) the two passes: they are not made again
        fires = False
        gate["rule2"] = dict(old_r2, made_by="an earlier start of this step in this folder; not made or counted again")
    else:
        zero, fires = E.zero_syndrome(net, world, ledger)        # each pass counted in the ledger before it is made
        gate["rule2"] = {"fires": bool(fires), "decisions_on": dict((b, int(zero[b]["n_decisions_on"])) for b in K.BASES),
                         "my_copy_f64": zero, "counted": "in the ledger of rule 3 (use %s), before each pass" % (K.U_RULE2,)}
    write_json(gate_path, gate)
    if fires:
        print("RESULT: STOP RULE 2: the zero syndrome gives a correction in my copy at d = %d (%s)"
              % (K.D, json.dumps(gate["rule2"]["decisions_on"], sort_keys=True)))
        return EXIT_RULE2
    complete, results, why = E.evaluate(net, world, said["candidates"], ledger, cdir, clock=clock,
                                        extra={"weights_sha256": net.sha256, "inputs_sha256": shas})
    n_hits = sum(1 for r in results.values() if r["hit"])
    tab = K.family_tables(said["candidates"], results, [])
    for f in K.FAMILIES:
        c = tab[f]["all"]
        print("family %-9s: %d of %d evaluated; hits %d (p = 0.006: %d; p = 0.003: %d); PyMatching alone wrong on %d; "
              "predicted: %s" % (f, c["evaluated"], c["candidates"], c["hits"], c["hits_p0.006"], c["hits_p0.003"],
                                 c["pymatching_alone_wrong"], K.FAM_PREDICTION[f]))
    print("rule 3: %d candidates counted in this folder; ledger total %d (never above %d)"
          % (ledger.used(K.U_CAND, with_prior=False), ledger.total(), K.GUARD_TOTAL))
    if not complete:
        print("RESULT: NOT FINISHED: %d of %d candidates evaluated (%s); hits so far: %d"
              % (len(results), K.N_CANDIDATES, why, n_hits))
        return EXIT_NOT_FINISHED
    print("RESULT: THE %d CANDIDATES WERE EVALUATED ONCE EACH: %d hit(s)" % (K.N_CANDIDATES, n_hits))
    return EXIT_HITS if n_hits else EXIT_OK


def _write_defect(out, name, exc, sub="rule4"):
    d = os.path.join(out, sub) if sub else out
    os.makedirs(d, exist_ok=True)
    write_json(os.path.join(d, name), {"defect": "%s: %s" % (type(exc).__name__, exc)})


def cmd_r43(args):
    import s7_rule4 as R7               # first import of search5 / screen_torch inside
    import s3_common as C
    import search4 as S4
    import session4 as S4D
    from _util import log
    order, _doc = R7.load_hits(K.cand_dir(args.out))
    if not order:
        print("NO HIT: nothing for R4.3")
        return EXIT_NOTHING
    _shas, said = _said(args)
    net = _load_fast(args.fast)
    ledger, _info = _open_ledger(args)
    passes = S4.PassCounter(None)               # nothing is counted apart in session 7: no file (s6_rule4 asks for one)
    C.install_sigterm()
    lim = S4D.r43_memory_limits(rss_at_start=S4D.rss_bytes())
    clock = S4D.MemoryGuardClock(C.Clock(float(args.time_limit_min or 0.0)), lim["rss_limit_bytes"],
                                 lim["mem_available_floor_bytes"])
    log("R4.3 memory guard: the process stops cleanly above %.2f GB of resident memory, or below %.2f GB of available "
        "memory (the run script starts the step again inside its %g minutes)"
        % (lim["rss_limit_bytes"] / 2.0 ** 30, lim["mem_available_floor_bytes"] / 2.0 ** 30, K.R43_BUDGET_MIN))
    uses = (K.U_R43, K.U_R43_AGAIN)
    before = sum(ledger.used(u, with_prior=False) for u in uses)
    started_utc = S4D._utc_now()
    try:
        code, res = R7.run_r43(args.out, net, order, said, ledger, passes,
                               time_limit_min=float(args.time_limit_min or 0.0), restart=bool(args.restart), clock=clock)
    except (R7.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r43.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    log("R4.3 memory guard: peak resident memory %.2f GB over %d checks" % (clock.peak_rss / 2.0 ** 30, clock.checks))
    memory_stop = code == EXIT_NOT_FINISHED and str(res.get("cut") or "").startswith(S4D.R43_MEMORY_CUT_PREFIX)
    S4D.record_r43_start(os.path.join(args.out, R7.RULE4_DIR), code, res,
                         sum(ledger.used(u, with_prior=False) for u in uses) - before, clock, lim, memory_stop, started_utc)
    print("RESULT: R4.3 %s: certified %s, failed %s, not decided %s%s"
          % ("ended" if code == EXIT_OK else ("STOPPED BY ITS MEMORY GUARD" if memory_stop else "STOPPED"),
             res["certified"], res["failed"], res["not_decided"], "" if not res.get("cut") else " (cut: %s)" % (res["cut"],)))
    return code


def cmd_r44(args):
    import s7_rule4 as R7
    import s3_common as C
    import s4_rule4 as R4
    import search4 as S4
    from _util import log
    order, _doc = R7.load_hits(K.cand_dir(args.out))
    if not order:
        print("NO HIT: nothing for R4.4")
        return EXIT_NOTHING
    _shas, said = _said(args)
    if str(args.max_events) == "auto":
        me, mem = R4.max_events_from_memory(R4.mem_available_bytes())
    else:
        me = int(args.max_events)
        mem = {"max_events": me, "condition": "given on the command line (%s)" % (args.max_events,)}
    log("R4.4: up to %d events (%s)" % (me, mem.get("condition")))
    ledger, _info = _open_ledger(args)
    passes = S4.PassCounter(None)               # nothing is counted apart in session 7: no file
    cache = {}

    def net_loader():
        if "net" not in cache:
            cache["net"] = _load_fast(args.fast)
        return cache["net"]

    C.install_sigterm()
    try:
        code, res = R7.run_r44(args.out, order, said, ledger, passes, me, memory_info=mem,
                               time_limit_min=float(args.time_limit_min or 0.0), net_loader=net_loader,
                               restart=bool(args.restart))
    except (R7.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r44.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    print("RESULT: R4.4 %s: holds %s, does not hold %s, not decided %s%s; W_min / 2: verdicts %s (not reached inside the "
          "limit: %s)" % ("ended" if code == EXIT_OK else "STOPPED", res["holds"], res["does_not_hold"], res["not_decided"],
                          "" if not res.get("cut") else " (cut: %s)" % (res["cut"],),
                          json.dumps(res["a2"]["verdicts"], sort_keys=True), res["a2"]["not_reached"]))
    return code


def cmd_b_plan(args):
    """Part B: which hits go to NVIDIA's module, and the file with their syndromes."""
    import s7_rule4 as R7
    if _part(args) != "b":
        raise Refused("b-plan belongs to part B")
    pdir = _dir(args.prior_dir)
    check_prior_files(pdir)
    _shas, said = _said(args)
    ndir = K.nvidia_dir(args.out)
    os.makedirs(ndir, exist_ok=True)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    r43, r44 =_read(os.path.join(pdir, "r43_results.json")), _read(os.path.join(pdir, "r44_results.json"))
    order, _doc = R7.load_hits(pdir)
    sent, vs = R7.hits_for_part_b(order, r43, r44)
    n_two = sum(1 for v in vs if v["two_proofs_at"])
    if not sent:
        plan = {"run": False, "distance": K.D, "hits_of_part_a": len(order), "hits_with_the_two_proofs_at_some_p": n_two,
                "reason": "no hit of part A satisfies the two proofs at p = %s (hits: %d; with the two proofs at some p: "
                          "%d): NVIDIA's code is not downloaded or run; nothing can be certified at p = %s"
                          % (K.PB_KEY, len(order), n_two, K.PB_KEY)}
        write_json(plan_path, plan)
        print("NOTHING TO SEND: %s" % (plan["reason"],))
        return EXIT_NOTHING
    digest = hashlib.sha256(K.list_digest_text(dict((b, [{"record": h["record"], "members": h["members"]}
                                                         for h in sent if h["basis"] == b]) for b in K.BASES
                                                    if any(h["basis"] == b for h in sent))).encode("utf-8")).hexdigest()
    npz = os.path.join(ndir, "%s_hits_for_nvidia.npz" % (K.NVIDIA_TAG,))
    meta_path = os.path.join(ndir, "%s_hits_for_nvidia.json" % (K.NVIDIA_TAG,))
    old = _read(plan_path) if os.path.isfile(plan_path) else {}
    if old.get("run") and old.get("list_digest") == digest and os.path.isfile(npz) and os.path.isfile(meta_path) \
            and sha256_file(npz) == old.get("file_sha256"):
        plan = old                                               # the same list and the same file: nothing is written again
    else:
        try:
            meta = R7.write_hits_for_nvidia(ndir, sent, r43, said)
        except R7.Rule4Defect as exc:
            _write_defect(args.out, "DEFECT_b_plan.json", exc, sub=None)
            write_json(plan_path, {"run": False, "distance": K.D, "defect": str(exc)})
            print("DEFECT: %s" % (exc,))
            return EXIT_DEFECT
        plan = {"run": True, "distance": K.D, "p": K.P_PART_B, "file": npz, "meta": meta_path,
                "file_sha256": meta["file_sha256"], "bases": ",".join(meta["bases"]), "n_rows": int(meta["n_rows"]),
                "distinct_hits_sent": int(sum(meta["hits_per_basis"].values())), "hits_per_basis": meta["hits_per_basis"],
                "hits_of_part_a": len(order), "hits_with_the_two_proofs_at_some_p": n_two, "list_digest": digest,
                "sent": [K.hit_id(K.D, h) for h in sent], "ledger_passes_to_reserve": int(meta["ledger_passes_to_reserve"]),
                "ledger_passes_meaning": "rows x bases x 1 p (0.006) x 5 (fp64, asshipped, asshipped_nocompile, the "
                                         "unmodified program with and without torch.compile), reserved in the ledger of "
                                         "rule 3 BEFORE the dump is launched (PLAN_SESION_7.md section 3)",
                "ledger_confirm_to_reserve": int(sum(meta["hits_per_basis"].values())),
                "ledger_confirm_meaning": "confirm_hits.py evaluates my copy once on each DISTINCT hit sent (per basis; "
                                          "the result is reused at every p): reserved with NVIDIA's rows",
                "ledger_warmup_to_reserve": K.NVIDIA_WARMUPS_PER_BASIS * len(meta["bases"]),
                "ledger_warmup_meaning": "one warm-up row of NVIDIA's module per basis before its compiled hooked run "
                                         "and one before the compiled run of its unmodified program: passes of "
                                         "NVIDIA's module that no row of the plan's table plans, from the unused part",
                "ledger_reserved": 0, "ledger_reserved_confirm": 0, "ledger_reserved_warmup": 0,
                "reserved_for_sha256": None, "rows_counted_after_being_made": 0, "rows_that_could_not_be_counted": 0}
        write_json(plan_path, plan)
    print("part A left %d hit(s); %d with the two proofs at some p; %d with the two proofs at p = %s are sent"
          % (len(order), n_two, len(sent), K.PB_KEY))
    print("NVIDIA_ROWS %s %d %d %d" % (plan["bases"], plan["n_rows"], plan["distinct_hits_sent"],
                                       plan["ledger_passes_to_reserve"]))
    return EXIT_OK


def cmd_nvidia_reserve(args):
    """NVIDIA's rows in the ledger of rule 3, BEFORE its dump is launched (write-ahead), with the record of part B in
    the same write."""
    plan_path = os.path.join(K.nvidia_dir(args.out), NVIDIA_PLAN_FILE)
    plan = _read(plan_path) if os.path.isfile(plan_path) else {}
    if not plan.get("run"):
        print("REFUSED: no plan for NVIDIA's module (%s)" % (plan.get("reason") or plan.get("defect"),))
        return EXIT_USAGE
    need = int(plan["ledger_passes_to_reserve"])
    if plan.get("reserved_for_sha256") == plan.get("file_sha256") and int(plan.get("ledger_reserved") or 0) == need:
        print("RESULT: ALREADY RESERVED: %d passes for NVIDIA's rows" % (need,))
        return EXIT_OK
    ledger, _info = _open_ledger(args)
    n_bases = len(str(plan["bases"]).split(","))
    conf = int(plan.get("ledger_confirm_to_reserve") or plan["distinct_hits_sent"])
    warm = int(plan.get("ledger_warmup_to_reserve") or K.NVIDIA_WARMUPS_PER_BASIS * n_bases)
    now = _now()
    # ONE write, before NVIDIA's code and before confirm_hits.py: NVIDIA's rows, the comparison's own pass of my copy on
    # each distinct hit, NVIDIA's warm-up rows, and the record of part B.  Either all of it fits or nothing is counted
    try:
        ledger.count_many([(K.U_NVIDIA, need), (K.U_CONFIRM, conf), (K.U_WARMUP, warm)], records={K.PART_B_KEY: {
            "rows": need, "confirm_hits_my_copy": conf, "nvidia_warmup_rows": warm, "p": K.P_PART_B,
            "list_digest": plan.get("list_digest"), "file_sha256": plan.get("file_sha256"),
            "code_sha256": code_sha256(), "utc": now,
            "meaning": "part B reserved NVIDIA's rows: it is THE one further run of session 7 (S7.08); a run whose "
                       "earlier ledger holds this record is refused"}})
    except AssertionError as exc:
        print("RESULT: REFUSED: the ledger of rule 3 does not leave room for part B (%d rows of NVIDIA's module, %d passes "
              "of the comparison's copy of mine, %d warm-up rows): %s: the dump is not launched (R4.2 is 'not decided')"
              % (need, conf, warm, exc))
        return EXIT_USAGE
    plan.update({"ledger_reserved": need, "ledger_reserved_confirm": conf, "ledger_reserved_warmup": warm,
                 "reserved_for_sha256": plan.get("file_sha256"), "reserved_utc": now})
    write_json(plan_path, plan)
    print("RESULT: RESERVED, in one write, before NVIDIA's code: %d passes for NVIDIA's rows (%d rows x %d bases x 1 p x "
          "%d), %d for confirm_hits.py's own pass of my copy on each distinct hit, %d for NVIDIA's warm-up rows; session 7 "
          "has counted %d; ledger total %d, never above %d"
          % (need, int(plan["n_rows"]), n_bases, K.NVIDIA_PASSES_PER_ROW, conf, warm, ledger.session_total(),
             ledger.total(), K.GUARD_TOTAL))
    return EXIT_OK


def _rc(text):
    t = str(text if text is not None else "").strip().lower()
    if t in ("", "none", "not-run"):
        return None
    try:
        return int(t)
    except ValueError:
        return None


def cmd_nvidia_outcome(args):
    """The outcome of R4.2, mechanically (plan section 4: the three outcomes of the plan of session 6)."""
    ndir = K.nvidia_dir(args.out)
    os.makedirs(ndir, exist_ok=True)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    plan = _read(plan_path) if os.path.isfile(plan_path) else {}
    man_path = os.path.join(ndir, "ref_nvidia", "MANIFEST.json")
    conf_path = os.path.join(ndir, "confirm_nvidia", "confirm_summary.json")
    man = _read(man_path) if os.path.isfile(man_path) else None
    conf = _read(conf_path) if os.path.isfile(conf_path) else None
    prepared = str(args.prepared).strip() == "1"
    reserved = int(plan.get("ledger_reserved") or 0) > 0
    dump_rc, confirm_rc = _rc(args.dump_rc), _rc(args.confirm_rc)
    outcome, reasons = K.r42_outcome(prepared, reserved, dump_rc, man is not None, confirm_rc,
                                     hard=(conf or {}).get("hard"), incomplete=(conf or {}).get("incomplete"),
                                     errors=(conf or {}).get("errors"), problems=(man or {}).get("problems"))
    rec = {"outcome": outcome, "reasons": reasons, "part": "B", "p": K.P_PART_B, "prepared": prepared,
           "rows_reserved": int(plan.get("ledger_reserved") or 0), "dump_exit_code": dump_rc,
           "comparison_exit_code": confirm_rc, "hits_examined": (conf or {}).get("hits_examined"),
           "hits_confirmed_as_shipped": (conf or {}).get("hits_confirmed_as_shipped"),
           "list_digest": plan.get("list_digest"), "utc": _now(),
           "meaning": "(a) 'ran': every case of the dump is complete and the comparison ended with 30 or 0; (b) 'a hard "
                      "check failed': a defect, everything stops; (c) 'not decided': anything else -- R4.2 is then not "
                      "decided for EVERY hit, and the sets stay at 'the two proofs' (PLAN_SESION_7.md section 4)"}
    write_json(os.path.join(ndir, R42_OUTCOME_FILE), rec)
    try:
        ledger, _info = _open_ledger(args)
        ledger.record("r42_outcome", dict((k, rec[k]) for k in ("outcome", "reasons", "rows_reserved", "dump_exit_code",
                                                                "comparison_exit_code", "utc")))
    except Exception as exc:
        print("NOTE: the outcome could not be written into the ledger file (%r); it is in %s" % (exc, R42_OUTCOME_FILE))
    print("RESULT: R4.2 OUTCOME: %s%s" % (outcome, "" if not reasons else " (%s)" % ("; ".join(reasons),)))
    return EXIT_OK if outcome == K.R42_RAN else (EXIT_HARD if outcome == K.R42_HARD else EXIT_NOTHING)


def cmd_nvidia_passes(args):
    """Plan section 3, "the one kind of pass that cannot be counted before it is made".  After the dump and the
    comparison: what really ran, from the driver's own records (every case.json of reference_dump.py: the attempts it
    made again by itself) and from confirm_hits.py's summary (session4.nvidia_count_from_records, which only reads
    files), AGAINST what part B reserved before the dump.  What ran beyond the reserve is written to the ledger AFTER
    the fact under its own use, against reserve 1 of session 6 (s7_ledger.count_after_the_fact: at most 2,048, never
    reserve 2, never the cap), with a record; the summary says it in its first lines and the exit code of part B is
    then 14.  Idempotent (what was counted is kept in nvidia_plan.json)."""
    import session4 as S4D
    ndir = K.nvidia_dir(args.out)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    plan = _read(plan_path) if os.path.isfile(plan_path) else {}
    if not plan.get("run") or not int(plan.get("ledger_reserved") or 0):
        print("NOTHING TO COMPARE: NVIDIA's rows were not reserved in this run (its code did not run)")
        return EXIT_NOTHING
    counts, notes = S4D.nvidia_count_from_records(ndir)
    n_rows = int(plan["n_rows"])
    reserved = {K.U_NVIDIA: int(plan.get("ledger_reserved") or 0), K.U_CONFIRM: int(plan.get("ledger_reserved_confirm") or 0),
                K.U_WARMUP: int(plan.get("ledger_reserved_warmup") or 0)}
    # the driver's own records: EVERY ref_nvidia/*/case.json that exists.  The driver writes case.json after every run
    # and lists a case in MANIFEST.json only when it returned: after a time limit or a crash the attempts it had made
    # again are on disk although the case is not listed, and they are read here too
    infos, read_cases = [], []
    ref = os.path.join(ndir, "ref_nvidia")
    man_path = os.path.join(ref, "MANIFEST.json")
    man = _read(man_path) if os.path.isfile(man_path) else {}
    listed = [str(c) for c in (man.get("cases") or [])]
    for name in (sorted(os.listdir(ref)) if os.path.isdir(ref) else []):
        cpath = os.path.join(ref, name, "case.json")
        if not os.path.isfile(cpath):
            continue
        try:
            infos.append(_read(cpath))
            read_cases.append(name)
        except Exception as exc:
            notes.append("case %s: its case.json cannot be read (%r): what it passed again, if anything, is not known"
                         % (name, exc))
    for case in listed:
        if case not in read_cases:
            notes.append("case %s is listed in MANIFEST.json and has no readable case.json: what it passed again, if "
                         "anything, is not known" % (case,))
    not_listed = [c for c in read_cases if c not in listed]
    if not_listed:
        notes.append("case.json read of case(s) that did not finish (not listed in MANIFEST.json): %s" % (", ".join(not_listed),))
    if not read_cases:
        notes.append("the dump left no case.json: what the driver passed again, if anything, is not in its records")
    beyond, what = K.passes_beyond_the_reserve(infos, n_rows, counts, reserved[K.U_CONFIRM], reserved[K.U_WARMUP])
    done = int(plan.get("rows_counted_after_being_made") or 0) + int(plan.get("rows_that_could_not_be_counted") or 0)
    plan["records_say"] = dict(counts, reserved_by_use=reserved, beyond_the_reserve=what,
                               passes_beyond_the_reserve=int(beyond), notes=notes)
    more = int(beyond) - done
    if more > 0:
        # plan section 3: counted AFTER they were made, against reserve 1 of session 6, with a record in the ledger;
        # the summary says it in its first lines and the exit code of part B is 14
        ledger, _info = _open_ledger(args)
        counted, left = ledger.count_after_the_fact(more, info={"what": what, "reserved_before_the_dump": reserved})
        plan["rows_counted_after_being_made"] = int(plan.get("rows_counted_after_being_made") or 0) + int(counted)
        plan["rows_that_could_not_be_counted"] = int(plan.get("rows_that_could_not_be_counted") or 0) + int(left)
        print("RESULT: %d PASSES WERE MADE BEYOND WHAT WAS RESERVED (%s): %d are counted in the ledger AFTER being made, "
              "against reserve 1 of session 6; %d could not be counted; ledger total %d (cap %d); the exit code of part B "
              "is 14, unless a hard check failed or a defect was found (11, 13) (PLAN_SESION_7.md sections 3 and 6)"
              % (more, json.dumps(what, sort_keys=True)[:1500], counted, left, ledger.total(), K.RULE3_CAP))
    write_json(plan_path, plan)
    print("reserved in the ledger before the dump: %s; the records say: %s; passes beyond the reserve: %d (counted after "
          "being made in all: %s; could not be counted: %s)%s"
          % (json.dumps(reserved, sort_keys=True), json.dumps(counts, sort_keys=True), int(beyond),
             plan.get("rows_counted_after_being_made") or 0, plan.get("rows_that_could_not_be_counted") or 0,
             "" if not notes else "; notes: " + " | ".join(notes)))
    return EXIT_OK


def cmd_summarize(args):
    import s7_summary as SUM
    code, _S = SUM.summarize(args.out, args, _part(args), prior_dir=_dir(args.prior_dir), inputs_dir=args.inputs_dir)
    return code


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

COMMANDS = ("plan-pin", "declaration", "check-inputs", "candidates", "r43", "r44", "b-plan", "nvidia-reserve",
            "nvidia-outcome", "nvidia-passes", "summarize")


def build_parser():
    ap = argparse.ArgumentParser(description="Session 7 of Idea A (PLAN_SESION_7.md).")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--out", default=None, help="the output folder of the run (all steps but plan-pin, declaration)")
    ap.add_argument("--part", default="a", help="a (no graphics card: the candidates, R4.3, R4.4) or b (R4.2)")
    ap.add_argument("--file", default=None, help="declaration: SESSION7_EARLIER_RUNS.txt")
    ap.add_argument("--plan", default=None, help="PLAN_SESION_7.md (check-inputs, candidates)")
    ap.add_argument("--rules", default=None, help="REGLAS_DE_PARADA.md (check-inputs: its SHA-256 is recorded)")
    ap.add_argument("--inputs-dir", default=None, help="session7_inputs/ of the code dataset")
    ap.add_argument("--prior-dir", default=None, help="session7_prior/ (part B: the files of part A)")
    ap.add_argument("--earlier-runs", type=int, default=0, help="the number of earlier runs of session 7 declared")
    ap.add_argument("--fast", default=None, help="the Fast .safetensors file")
    ap.add_argument("--time-limit-min", type=float, default=0.0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--max-events", default="auto", help="r44: 'auto' (24 when the memory allows, else 20), or a number")
    ap.add_argument("--restart", action="store_true", help="r43, r44: move the step's checkpoint aside")
    ap.add_argument("--prepared", default="0", help="nvidia-outcome: 1 when NVIDIA's code was prepared at the pinned commit")
    ap.add_argument("--dump-rc", default="none", help="nvidia-outcome: the dump's exit code, or 'none'")
    ap.add_argument("--confirm-rc", default="none", help="nvidia-outcome: the comparison's exit code, or 'none'")
    for name in ("status", "reason", "rules-sha", "plan-sha", "code-hash", "gpu", "minutes", "declared", "stop-code"):
        ap.add_argument("--" + name, default="")
    ap.add_argument("--steps-tsv", default=None)
    ap.add_argument("--flags", default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "plan-pin":
        print(K.PLAN7_SHA256)
        return EXIT_OK
    if args.command == "declaration":
        return cmd_declaration(args)
    if not args.out:
        print("REFUSED: --out is needed")
        return EXIT_USAGE
    os.makedirs(args.out, exist_ok=True)
    table = {"check-inputs": cmd_check_inputs, "candidates": cmd_candidates, "r43": cmd_r43, "r44": cmd_r44,
             "b-plan": cmd_b_plan, "nvidia-reserve": cmd_nvidia_reserve, "nvidia-outcome": cmd_nvidia_outcome,
             "nvidia-passes": cmd_nvidia_passes, "summarize": cmd_summarize}
    if args.command == "summarize":
        return table[args.command](args)              # it only reads files: nothing below is imported for it
    import s3_common as C
    import s4_rule4 as R4
    import search4 as S4
    from _util import log
    try:
        return table[args.command](args)
    except (Refused, C.InputError) as exc:
        log("REFUSED: %s" % (exc,))
        print("RESULT: REFUSED: %s" % (exc,))
        return EXIT_USAGE
    except (S4.Defect, R4.Rule4Defect) as exc:
        log("DEFECT: %s" % (exc,))
        try:
            _write_defect(args.out, "DEFECT_%s.json" % (args.command.replace("-", "_"),), exc, sub=None)
        except Exception:
            pass
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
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
