#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
session6.py -- the session driver of session 6 of Idea A (PLAN_SESION_6.md, third text of 2026-11-22, written
before anything of it ran).  One command per step of vm/run_session6.sh:

  plan-pin        prints the pinned SHA-256 of PLAN_SESION_6.md (s6_core.PLAN6_SHA256, the ONE constant)
  declaration     reads SESSION6_EARLIER_RUNS.txt (plan section 7) and prints the number declared (0 for a first run)
  check-inputs    the plan's pin; the arithmetic of the plan's tables (s6_core.self_consistency); the five pinned
                  inputs of session6_inputs/ and what they must say; part A's module s5a_radius.py (present, with
                  the functions rule 4 calls: the session refuses to start without it); the versions of numpy and of
                  the other libraries (recorded); the prior of rule 3 (445,792 plus an earlier run of session 6,
                  refused when declared and absent); what the mode asks for -- and the ledger file of this run is
                  created
  port-check      decides what this start does with the search (search6.start_plan) and, ONLY when it will screen,
                  makes the port check (100 inputs per basis, counted in the ledger).  Before that: the circuits and
                  the numbers of mechanisms against their pins, and path 1 computed again against the stored list.
                  Exit 0 passed; 3 this start screens nothing (no port check, nothing counted); 7 the ledger leaves
                  no room for a port check (this start cannot screen); 15 a limit is exceeded; 4 the zero syndrome
                  gives a correction; 5 a defect (path 1); 2 refused
  search          plan sections 1 and 3 (s6_search_step.run_search6); its exit codes are passed on
  nvidia-rows     checks the file of the hits of the list for NVIDIA's module (hit rows only, no all-zero row) and
                  writes nvidia_d17/nvidia_plan.json; prints 'NVIDIA_ROWS bases n_rows distinct passes'.  Exit 3
                  without hits; 9 when NVIDIA's rows were already reserved by an EARLIER run and this is not the
                  repeat of R4.2 (R4.2 is then not run again: the files of the earlier run, when they travelled, are
                  put where the summary reads them)
  nvidia-reserve  reserves NVIDIA's rows in the ledger of rule 3 (5 per row, basis and p) BEFORE the dump is launched;
                  in the mode repeat-r42 under the repeat's own use and guard (54,208), after the checks of plan
                  sections 2 and 4 (s6_core.repeat_r42_refusal); refused (exit 2, the dump is then not launched) when
                  a guard does not leave room; idempotent for the same file
  nvidia-outcome  the outcome of R4.2 from the exit codes and the records (s6_core.r42_outcome): exit 0 it ran; 3
                  'not decided'; 11 a hard check failed (the run script stops the session); written to
                  nvidia_d17/r42_outcome.json and into the ledger file (which travels)
  nvidia-passes   after NVIDIA's module and confirm_hits.py ran: counts APART what their own records say was made
  r43             plan section 4, R4.3 (s6_rule4.run_r43) under session 4's memory guard (session4.MemoryGuardClock)
  r44             plan section 4, R4.4 with the matcher's guarantee after it (s6_rule4.run_r44)
  summarize       s6_summary.py: the verdicts, every item of plan section 5, the fifteen sentences fixed in advance,
                  session6_summary.json, SESSION6_SUMMARY.txt (it only formats: no network, no matcher)

Modes (--mode; vm/run_session6.sh passes its own): 'session' (the default: everything); 'no-screen' (a later run that
screens nothing: no port check, the stored candidates are read); 'repeat-r42' (as no-screen, and R4.2 is the ONE
repeat of plan sections 2 and 4).  THERE IS NO THIRD RUN (plan section 4, third text): a run in a mode other than
'session' that reserves NVIDIA's rows or starts R4.3 or R4.4 writes the record 'further_run' into its ledger; a run
-- in any mode -- whose earlier ledger holds that record is refused in check-inputs (and again by nvidia-reserve,
r43 and r44).

Folders inside --out: the ledger s6_rule3_ledger_fast.json and s6_passes_counted_apart.json; inputs_check.json;
port_check_d17.json or port_check_decision.json; search_d17/ (the search's outputs); nvidia_d17/ (nvidia_plan.json,
r42_outcome.json, ref_nvidia/, confirm_nvidia/, earlier_run/); rule4/; session6_summary.json, SESSION6_SUMMARY.txt.

Exit codes of the commands: 0 done; 1 error; 2 refused or usage; 3 nothing to do; 4 stop rule 2; 5 a defect; 6 not
finished (signal, time limit, R4.3's memory guard; the checkpoint is written); 7 no room for a port check; 8 the
search found hits; 9 R4.2 belongs to an earlier run; 11 a hard check of R4.2 failed; 15 the 32-bit screen disagrees
with my copy.  Nothing from NVIDIA is imported.  The Accurate model is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback

import s6_core as K
import s6_ledger as L
from _util import log, read_json, sha256_file

NVIDIA_PLAN_FILE = "nvidia_plan.json"
R42_OUTCOME_FILE = "r42_outcome.json"
EARLIER_R42_DIR = "earlier_run"                     # s6_summary.EARLIER_R42_DIR (a self-check)
EARLIER_R42_FILES = {"r42_nvidia_plan.json": "nvidia_plan.json", "r42_outcome.json": "r42_outcome.json",
                     "r42_confirm_summary.json": "confirm_summary.json", "r42_MANIFEST.json": "MANIFEST.json",
                     "r42_hits_for_nvidia.json": "hits_for_nvidia.json"}       # in session6_prior/ -> in earlier_run/
MY_COPY_FILES = ("_util.py", "st_reader.py", "circuit.py", "encode.py", "model.py", "pipeline.py")   # _util._NUMERIC_SOURCES
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 3, 4, 5, 6
EXIT_NO_ROOM, EXIT_HITS, EXIT_EARLIER_RUN, EXIT_HARD, EXIT_SCREEN = 7, 8, 9, 11, 15
write_json = K.write_json_strict
Refused = K.Refused


def check_plan(path):
    if not path or not os.path.isfile(path):
        raise Refused("%s is not found (%r): the session cannot be tied to its plan" % (K.PLAN_NAME, path))
    got = sha256_file(path)
    if got != K.PLAN6_SHA256:
        raise Refused("%s has SHA-256 %s, but the code pins %s: a changed plan needs the code to pin it first"
                      % (K.PLAN_NAME, got, K.PLAN6_SHA256))
    return got


def _dir(path):
    return path if (path and os.path.isdir(path)) else None


def _mode(args):
    m = str(getattr(args, "mode", "") or "session")
    if m not in K.MODES:
        raise Refused("--mode must be one of %r, got %r" % (K.MODES, m))
    return m


def port_check_path(out, d=K.D):
    return os.path.join(out, "port_check_d%d.json" % (int(d),))


def _cfg(args, **kw):
    """The plan's configuration with this run's folders."""
    import search6 as S6
    mode = _mode(args)
    base = dict(out=K.search_dir(args.out), ledger_path=os.path.join(args.out, K.LEDGER_NAME),
                passes_path=os.path.join(args.out, K.PASSES_NAME), port_check_path=port_check_path(args.out),
                inputs_dir=args.inputs_dir, prior_dir=_dir(args.prior_dir), earlier_runs=int(args.earlier_runs),
                start_id=(getattr(args, "start_id", "") or None), no_screen=(mode != "session"))
    base.update(kw)
    return S6.make_config(**base)


def _open_ledger(args):
    """The ledger of this run, as every step opens it (the same prior, the same table)."""
    return L.open_ledger(os.path.join(args.out, K.LEDGER_NAME), K.FAST_SHA256, prior_dir=_dir(args.prior_dir),
                         declared_runs=int(args.earlier_runs), table=K.LEDGER_TABLE)


def _no_third_run(info):
    """Plan section 4, third text: "There is no third run: a later run of any kind (one that screens nothing, or the
    repeat of R4.2) is the one further run, and the programs refuse another."  info: what s6_ledger.read_prior says
    of the earlier run's ledger (the second value of _open_ledger).  Raises Refused when that ledger records that the
    one further run was already made (s6_core.third_run_refusal), whatever the mode of this run."""
    why = K.third_run_refusal((info or {}).get("records"))
    if why:
        raise Refused(why)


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


def code_sha256():
    """The SHA-256 of confirm_hits.py, of the driver reference_dump.py and of my copy (the numerical sources), as
    this run has them: recorded when R4.2's rows are reserved, compared before a repeat of R4.2 (plan section 4)."""
    here = os.path.dirname(os.path.abspath(__file__))
    one = lambda name: sha256_file(os.path.join(here, name)) if os.path.isfile(os.path.join(here, name)) else None
    return {"confirm_hits.py": one("confirm_hits.py"), "reference_dump.py": one("reference_dump.py"),
            "my_copy": dict((n, one(n)) for n in MY_COPY_FILES)}


def versions():
    """The versions of the libraries (plan section 0: numpy's and PyTorch's are recorded)."""
    from _util import package_versions
    out = package_versions()
    for name in ("torch", "gmpy2"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", None) or (mod.version() if hasattr(mod, "version") else "unknown")
        except Exception as exc:
            out[name] = "NOT IMPORTABLE: %r" % (exc,)
    return out


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------

def cmd_declaration(args):
    if not args.file or not os.path.isfile(args.file):
        print("REFUSED: the declaration of earlier runs (%s) is missing: the code dataset must carry it (kaggle/"
              "PASOS_KAGGLE_S6.md, paso 1)" % (args.file,))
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
    import s6_rule4 as R6
    import s6_search_step as ST
    import search4 as S4
    mode = _mode(args)
    K.self_consistency()
    plan_sha = check_plan(args.plan)
    rules_sha = sha256_file(args.rules) if (args.rules and os.path.isfile(args.rules)) else None
    shas = ST.check_inputs(args.inputs_dir)
    said = ST.read_inputs(args.inputs_dir)
    ext = R6.require_radius()                                    # Refused without part A's module
    here = os.path.dirname(os.path.abspath(__file__))
    radius_sha = sha256_file(os.path.join(here, K.RADIUS_MODULE + ".py"))
    ledger, info = _open_ledger(args)                            # every guard across runs, here, before anything runs
    _no_third_run(info)                                          # the one further run was already made: refused
    records = ledger.records()
    if mode != "session":
        if not info.get("earlier_ledger"):
            raise Refused("the mode '%s' is for a LATER run of session 6: it needs the ledger of the earlier run in %s/ "
                          "and the declaration of that run (PLAN_SESION_6.md section 7)" % (mode, K.PRIOR_DIR_NAME))
        if int(args.earlier_runs) < 1:
            raise Refused("the mode '%s' is for a later run: %s must declare the earlier run(s)" % (mode, K.DECLARATION_NAME))
    if mode == "repeat-r42" and not records.get("r42_first"):
        raise Refused("the mode 'repeat-r42' was asked for, but the ledger records no first R4.2 whose rows were "
                      "reserved: there is nothing to repeat (PLAN_SESION_6.md sections 2 and 4)")
    pdir = _dir(args.prior_dir)
    prior_files = dict((n, sha256_file(os.path.join(pdir, n))) for n in sorted(os.listdir(pdir))
                       if os.path.isfile(os.path.join(pdir, n))) if pdir else {}
    vers = versions()
    rep = {"plan_sha256": plan_sha, "plan_sha256_pinned": K.PLAN6_SHA256, "rules_sha256": rules_sha,
           "rules_sha256_is_the_known_one": rules_sha == K.RULES_SHA256_KNOWN, "inputs_sha256": shas,
           "inputs_say": said, "radius_module": {"file": K.RADIUS_MODULE + ".py", "sha256": radius_sha,
                                                 "functions": list(K.RADIUS_NEEDS), "module": getattr(ext, "__name__", None)},
           "versions": vers, "mode": mode, "earlier_runs_declared": int(args.earlier_runs),
           "prior_of_rule3": int(ledger.d["prior_evaluations"]), "prior_info": info, "ledger": ledger.report(),
           "planned_use": [[t, v, list(u)] for t, v, u in K.PLANNED_USE], "planned_total": K.PLANNED_TOTAL,
           "reserve_1": K.RESERVE_1, "reserve_2": K.RESERVE_2, "code_sha256_for_r42": code_sha256(),
           "%s_files_sha256" % (K.PRIOR_DIR_NAME,): prior_files, "checked_utc": S4._now()}
    write_json(os.path.join(args.out, "inputs_check.json"), rep)
    print("%s SHA-256 %s (the pinned value)" % (K.PLAN_NAME, plan_sha))
    print("REGLAS_DE_PARADA.md SHA-256 %s (%s)" % (rules_sha, "the accepted file" if rep["rules_sha256_is_the_known_one"]
                                                    else "NOT the file known at the time of writing; rules_gate.py decides"))
    print("inputs: %s" % (", ".join("%s %s" % (k, v[:12]) for k, v in sorted(shas.items())),))
    print("the inputs say: rule 1 of the Fast model %s, margin %r; prior of rule 3 %d + %d = %d; circuits at d' = 17 and "
          "mechanisms as pinned; path 1: X %d mechanisms of weight %r, Z %d of weight %r"
          % (said["session1"]["rule1"], said["session1"]["margin"], said["ledger_5b"]["prior_evaluations"],
             said["ledger_5b"]["evaluations_started"], said["ledger_5b"]["total"], len(said["paths"]["X"]["mechanisms"]),
             said["paths"]["X"]["weight"], len(said["paths"]["Z"]["mechanisms"]), said["paths"]["Z"]["weight"]))
    print("part A's module %s.py: present, SHA-256 %s" % (K.RADIUS_MODULE, radius_sha))
    print("libraries: %s" % (json.dumps(vers, sort_keys=True),))
    print("mode: %s" % (mode,))
    print("rule 3, Fast model: prior %d (base %d; earlier runs of session 6: %d passes, %s run(s); declared earlier "
          "runs: %d); already started in this folder: %d; planned for session 6: %d; left for the search: %d%s"
          % (int(ledger.d["prior_evaluations"]), K.PRIOR_S6, info.get("earlier_passes"), info.get("earlier_runs"),
             int(args.earlier_runs), ledger.started, K.PLANNED_TOTAL, ledger.allowance(),
             "; NOTE: " + info["note"] if info.get("note") else ""))
    for name, sha in sorted(prior_files.items()):
        print("%s/%s: SHA-256 %s" % (K.PRIOR_DIR_NAME, name, sha))
    print("RESULT: INPUTS OK")
    return EXIT_OK


def cmd_port_check(args):
    import s6_search_step as ST         # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
    import search6 as S6
    cfg = _cfg(args)
    decision_path = os.path.join(args.out, "port_check_decision.json")

    def none(why, code=EXIT_NOTHING):
        write_json(decision_path, {"port_check_made": False, "why": why, "mode": _mode(args), "utc": S6._now()})
        print("RESULT: NO PORT CHECK: %s" % (why,))
        return code

    if cfg["no_screen"]:
        return none("the mode '%s' screens nothing, and a start that screens nothing makes no port check (plan section "
                    "7 c)" % (_mode(args),))
    net = _load_fast(args.fast)
    scr = _screen(net, args.require_gpu)
    ST.load_inputs(cfg, net.sha256)
    ledger, _info = ST.open_ledger(cfg, net.sha256)
    world = S6.World6(cfg).build()                      # InputError: a pin differs; Defect: path 1
    fp_data, fp_code, _both = S6.fingerprints(cfg, net.sha256, world, getattr(scr, "dtype_name", None))
    plan = S6.start_plan(cfg, ledger, fp_data, fp_code)  # InputError: refused (plan section 7 e)
    if not plan["screens"]:
        return none("this start screens nothing: the search is '%s' (%s)" % (plan["how"], plan.get("note")))
    try:
        rep = ST.port_check6(net, scr, ledger, world, cfg, fp_data=fp_data, out_path=cfg["port_check_path"])
    except Refused as exc:
        return none(str(exc), EXIT_NO_ROOM)
    write_json(decision_path, {"port_check_made": True, "start": plan["how"], "passed": rep["passed"], "utc": S6._now()})
    zero = dict((b, v.get("zero_syndrome_decisions_on")) for b, v in rep["bases"].items())
    nonfinite = dict((b, int(v.get("non_finite_screen_logits") or 0)) for b, v in rep["bases"].items())
    print("port check d' = %d (start: %s): passed %s; screen %s; zero syndrome (decisions equal to 1): %s; screen logits "
          "not finite: %s" % (int(cfg["d"]), plan["how"], rep["passed"],
                              dict((k, rep["screen"].get(k)) for k in ("device", "dtype", "gpu_name", "tf32_probe_exact")),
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
    if not rep["limits_passed"]:
        print("RESULT: SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (the port check at d' = %d)" % (int(cfg["d"]),))
        return EXIT_SCREEN
    print("RESULT: PORT CHECK PASSED")
    return EXIT_OK


def cmd_search(args):
    check_plan(args.plan)
    import s6_search_step as ST         # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
    import search4 as S4
    net = _load_fast(args.fast)
    scr = _screen(net, args.require_gpu)
    S4.install_sigterm()
    cfg = _cfg(args, time_limit_min=float(args.time_limit_min or 0.0),
               extra={"plan_sha256": K.PLAN6_SHA256, "earlier_runs_declared": int(args.earlier_runs), "mode": _mode(args)})
    if getattr(args, "no_screen", False):
        cfg["no_screen"] = True
    code, summary = ST.run_search6(net, scr, cfg)
    log("search d' = %d: exit code %s; ended %s; all families ended %s; hits %s"
        % (int(cfg["d"]), code, summary.get("finished"), summary.get("all_families_ended"), summary.get("hits_total")))
    return int(code)


def nvidia_plan(out, d=K.D):
    """The file of the hits of the list for NVIDIA's module, checked: its .npz has the SHA-256 its .json states, every
    basis has n_rows rows, no row is the all-zero syndrome (NVIDIA's code runs on hits only), and its rows are those
    the list of plan section 4 gives.  Writes nvidia_d<d>/nvidia_plan.json (what an earlier call of this run reserved
    or counted is kept).  Returns (exit code, plan): 3 without hits, 5 on a defect."""
    import numpy as np
    sd, tag = K.search_dir(out, d), K.search_tag(d)
    meta_path = os.path.join(sd, "%s_hits_for_nvidia.json" % (tag,))
    npz = os.path.join(sd, "%s_hits_for_nvidia.npz" % (tag,))
    ndir = K.nvidia_dir(out, d)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    if not (os.path.isfile(meta_path) and os.path.isfile(npz)):
        return EXIT_NOTHING, {"run": False, "distance": int(d),
                              "reason": "no file of hits for NVIDIA's module (no hit on the list): NVIDIA's code is not run"}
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
        return defect("the file says model %r, distance %r; expected the Fast model at d' = %d"
                      % (meta.get("model"), meta.get("distance"), int(d)))
    with np.load(npz, allow_pickle=False) as z:
        for b in bases:
            dets = np.asarray(z["dets_" + b])
            if dets.shape[0] != n_rows:
                return defect("basis %s has %d rows, the .json says %d" % (b, dets.shape[0], n_rows))
            if (dets.reshape(n_rows, -1).sum(axis=1) == 0).any():
                return defect("basis %s holds an all-zero row: NVIDIA's code must run on hits only" % (b,))
    per = dict((b, int(v)) for b, v in (meta.get("hits_per_basis") or {}).items())
    if any(v > K.LIST_LIMIT for v in per.values()) or n_rows > max(K.LIST_LIMIT, K.NVIDIA_MIN_ROWS):
        return defect("more than %d hits or rows in a basis (%r, %d rows): not the list of plan section 4"
                      % (K.LIST_LIMIT, per, n_rows))
    b2, n2, passes = K.nvidia_rows(per)
    if b2 != bases or n2 != n_rows:
        return defect("the rows of the file (%r, %d) are not those the list gives (%r, %d)" % (bases, n_rows, b2, n2))
    digest = hashlib.sha256(K.list_digest_text(meta.get("rows")).encode("utf-8")).hexdigest()
    plan = {"run": True, "distance": int(d), "file": npz, "meta": meta_path, "file_sha256": sha, "bases": ",".join(bases),
            "n_rows": n_rows, "distinct_hits_sent": int(sum(per.values())), "hits_per_basis": per,
            "list_digest": digest, "ledger_passes_to_reserve": passes,
            "ledger_passes_meaning": "rows x bases x 2 p x 5 (fp64, asshipped, asshipped_nocompile, the unmodified program "
                                     "with and without torch.compile), reserved in the ledger of rule 3 BEFORE the dump is "
                                     "launched: a run of NVIDIA's code that crashes is already paid (PLAN_SESION_6.md "
                                     "section 2)",
            "ledger_reserved": 0, "reserved_for_sha256": None, "reserved_under": None, "passes_counted_apart": {}}
    old = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if old.get("file_sha256") == sha:
        for k in ("ledger_reserved", "reserved_for_sha256", "reserved_under", "passes_counted_apart", "reserved_utc",
                  "repeat_r42", "repeat_record"):
            if k in old:
                plan[k] = old[k]
    write_json(plan_path, plan)
    return EXIT_OK, plan


def bring_earlier_r42(out, prior_dir, d=K.D):
    """Copies the files of R4.2 of an earlier run, when they travelled in session6_prior/ (r42_*.json), to
    nvidia_d<d>/earlier_run/, where the summary reads them.  Returns the names copied."""
    got = []
    if not prior_dir:
        return got
    dest = os.path.join(K.nvidia_dir(out, d), EARLIER_R42_DIR)
    for src, name in sorted(EARLIER_R42_FILES.items()):
        p = os.path.join(prior_dir, src)
        if os.path.isfile(p):
            os.makedirs(dest, exist_ok=True)
            shutil.copyfile(p, os.path.join(dest, name))
            got.append(src)
    return got


def cmd_nvidia_rows(args):
    mode = _mode(args)
    code, plan = nvidia_plan(args.out)
    if code == EXIT_DEFECT:
        print("DEFECT: %s" % (plan.get("defect"),))
        return EXIT_DEFECT
    if code == EXIT_NOTHING:
        print("NO HIT: %s" % (plan["reason"],))
        return EXIT_NOTHING
    ledger, _info = _open_ledger(args)
    paid_before = int(ledger.d["by_use_in_prior"].get(K.U_NVIDIA, 0))
    if mode != "repeat-r42" and paid_before > 0:
        got = bring_earlier_r42(args.out, _dir(args.prior_dir))
        plan.update({"run": False, "earlier_run": True, "earlier_files": got,
                     "reason": "NVIDIA's rows (%d passes) were reserved by an earlier run of session 6: R4.2 is not run "
                               "again in the mode '%s' (its one repeat is the mode 'repeat-r42')" % (paid_before, mode)})
        write_json(os.path.join(K.nvidia_dir(args.out), NVIDIA_PLAN_FILE), plan)
        print("EARLIER RUN: %s; files of that run found here: %s" % (plan["reason"], ", ".join(got) or "none"))
        return EXIT_EARLIER_RUN
    if mode == "repeat-r42":
        bring_earlier_r42(args.out, _dir(args.prior_dir))         # the first run's files, for information
        plan["repeat_r42"] = True
        write_json(os.path.join(K.nvidia_dir(args.out), NVIDIA_PLAN_FILE), plan)
    print("NVIDIA_ROWS %s %d %d %d" % (plan["bases"], plan["n_rows"], plan["distinct_hits_sent"],
                                       plan["ledger_passes_to_reserve"]))
    return EXIT_OK


def cmd_nvidia_reserve(args):
    """NVIDIA's rows in the ledger of rule 3, BEFORE its dump is launched (write-ahead)."""
    import time
    mode = _mode(args)
    plan_path = os.path.join(K.nvidia_dir(args.out), NVIDIA_PLAN_FILE)
    plan = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if not plan.get("run"):
        print("REFUSED: no plan for NVIDIA's module (%s)" % (plan.get("reason") or plan.get("defect"),))
        return EXIT_USAGE
    need = int(plan["ledger_passes_to_reserve"])
    use = K.U_NVIDIA_REPEAT if mode == "repeat-r42" else K.U_NVIDIA
    if plan.get("reserved_for_sha256") == plan.get("file_sha256") and int(plan.get("ledger_reserved") or 0) == need \
            and plan.get("reserved_under") == use:
        print("RESULT: ALREADY RESERVED: %d passes for NVIDIA's rows (%s)" % (need, use))
        return EXIT_OK
    ledger, info = _open_ledger(args)
    _no_third_run(info)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if mode == "repeat-r42":
        why = K.repeat_r42_refusal(ledger.records(), plan.get("list_digest"), code_sha256())
        if why is None:
            ok, why = ledger.repeat_r42_check(need)
        if why is not None:
            print("RESULT: REFUSED: the repeat of R4.2 is not made: %s (PLAN_SESION_6.md sections 2 and 4): the dump is "
                  "not launched; the hits stay with the two proofs R4.3 and R4.4 and are not certified" % (why,))
            return EXIT_USAGE
        # the rows, their record and the record of the one further run in ONE write, before NVIDIA's code runs
        rec = ledger.reserve_repeat_r42(need, info={"list_digest": plan.get("list_digest"),
                                                   "file_sha256": plan.get("file_sha256")},
                                        records=ledger.further_run_records(mode, "nvidia-reserve"))
        plan["repeat_record"] = rec
        print("the repeat of R4.2 takes %d passes; as the session stands NOW: %d of what was unused of the %d planned, %d "
              "of reserve 1, %d of reserve 2%s.  The passes that R4.3 and R4.4 still need are counted after these rows: "
              "the split of the reserves that counts is the FINAL one, which the summary prints (plan section 4)"
              % (need, rec["from_what_was_unused_of_the_planned_total"], K.PLANNED_TOTAL, rec["from_reserve_1"],
                 rec["from_reserve_2"], "" if not rec["reserve_2_touched"] else
                 "  -- RESERVE 2 IS TOUCHED: the deposit's script is not run at its third level on any set of "
                 "session 5, part B, or of this session"))
    else:
        room, guard = ledger.room_for(K.U_NVIDIA)
        if room < need:
            print("RESULT: REFUSED: the ledger of rule 3 leaves %d passes for NVIDIA's rows (%s); they need %d: the dump "
                  "is not launched (R4.2 is 'not decided')" % (room, guard, need))
            return EXIT_USAGE
        # the rows AND the record that says they were reserved in ONE write, on disk before NVIDIA's code runs: a kill
        # can then never leave rows paid without their record (reports/36, m6); in a later run (mode no-screen) the
        # same write records the one further run
        records = {"r42_first": {"rows": need, "list_digest": plan.get("list_digest"),
                                 "file_sha256": plan.get("file_sha256"), "code_sha256": code_sha256(), "utc": now}}
        records.update(ledger.further_run_records(mode, "nvidia-reserve"))
        ledger.count(K.U_NVIDIA, need, records=records)
    plan.update({"ledger_reserved": need, "reserved_for_sha256": plan.get("file_sha256"), "reserved_under": use,
                 "reserved_utc": now})
    write_json(plan_path, plan)
    print("RESULT: RESERVED %d passes for NVIDIA's rows under %s (%d rows x %d bases x %d p x %d); the session has counted "
          "%d; ledger total %d of %d" % (need, use, int(plan["n_rows"]), len(str(plan["bases"]).split(",")), len(K.PS),
                                         K.NVIDIA_PASSES_PER_ROW, ledger.session_total(), ledger.total(), K.RULE3_CAP))
    return EXIT_OK


def _rc(text):
    """An exit code given on the command line: an integer, or None for 'none' / empty (the step was not launched)."""
    t = str(text if text is not None else "").strip().lower()
    if t in ("", "none", "not-run"):
        return None
    try:
        return int(t)
    except ValueError:
        return None


def cmd_nvidia_outcome(args):
    """The outcome of R4.2, mechanically (plan section 4), from what the run script saw and what the dump and the
    comparison recorded."""
    import time
    mode = _mode(args)
    ndir = K.nvidia_dir(args.out)
    os.makedirs(ndir, exist_ok=True)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    plan = read_json(plan_path) if os.path.isfile(plan_path) else {}
    man_path = os.path.join(ndir, "ref_nvidia", "MANIFEST.json")
    conf_path = os.path.join(ndir, "confirm_nvidia", "confirm_summary.json")
    man = read_json(man_path) if os.path.isfile(man_path) else None
    conf = read_json(conf_path) if os.path.isfile(conf_path) else None
    prepared = str(args.prepared).strip() == "1"
    reserved = int(plan.get("ledger_reserved") or 0) > 0
    dump_rc, confirm_rc = _rc(args.dump_rc), _rc(args.confirm_rc)
    outcome, reasons = K.r42_outcome(prepared, reserved, dump_rc, man is not None, confirm_rc,
                                     hard=(conf or {}).get("hard"), incomplete=(conf or {}).get("incomplete"),
                                     errors=(conf or {}).get("errors"), problems=(man or {}).get("problems"))
    rec = {"outcome": outcome, "reasons": reasons, "mode": mode, "repeat_r42": mode == "repeat-r42",
           "prepared": prepared, "rows_reserved": int(plan.get("ledger_reserved") or 0),
           "reserved_under": plan.get("reserved_under"), "dump_exit_code": dump_rc, "comparison_exit_code": confirm_rc,
           "hits_examined": (conf or {}).get("hits_examined"),
           "hits_confirmed_as_shipped": (conf or {}).get("hits_confirmed_as_shipped"),
           "list_digest": plan.get("list_digest"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "meaning": "(a) 'ran': every case of the dump is complete and the comparison ended with 30 or 0; (b) 'a hard "
                      "check failed': the comparison's code 1, a defect, the session stops; (c) 'not decided': anything "
                      "else (PLAN_SESION_6.md section 4)"}
    write_json(os.path.join(ndir, R42_OUTCOME_FILE), rec)
    try:
        ledger, _info = _open_ledger(args)
        ledger.record("r42_outcome_repeat" if mode == "repeat-r42" else "r42_outcome_first",
                      dict((k, rec[k]) for k in ("outcome", "reasons", "rows_reserved", "dump_exit_code",
                                                 "comparison_exit_code", "utc")))
    except Exception as exc:
        print("NOTE: the outcome could not be written into the ledger file (%r); it is in %s" % (exc, R42_OUTCOME_FILE))
    print("RESULT: R4.2 OUTCOME: %s%s" % (outcome, "" if not reasons else " (%s)" % ("; ".join(reasons),)))
    return EXIT_OK if outcome == K.R42_RAN else (EXIT_HARD if outcome == K.R42_HARD else EXIT_NOTHING)


def cmd_nvidia_passes(args):
    """Counted APART (information, never in the ledger): what NVIDIA's own records say ran, and confirm_hits.py's own
    pass of my copy (plan section 2); idempotent (the counted values are kept in nvidia_plan.json)."""
    import session4 as S4D
    d = K.D
    ndir = K.nvidia_dir(args.out)
    plan_path = os.path.join(ndir, NVIDIA_PLAN_FILE)
    plan = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if not plan.get("run"):
        print("NOTHING TO COUNT: NVIDIA's step was not planned in this run")
        return EXIT_NOTHING
    counts, notes = S4D.nvidia_count_from_records(ndir)
    done = dict((str(k), int(v)) for k, v in (plan.get("passes_counted_apart") or {}).items())
    adds = {}
    for k, v in counts.items():
        delta = int(v) - int(done.get(k, 0))
        if delta > 0:
            adds["%s_d%d%s" % (k, d, "_repeat" if plan.get("repeat_r42") else "")] = delta
        done[k] = max(int(v), int(done.get(k, 0)))
    S4D._passes_add(os.path.join(args.out, K.PASSES_NAME), adds)
    plan["passes_counted_apart"] = done
    plan["passes_notes"] = notes
    write_json(plan_path, plan)
    print("from the records (counted apart): %s; reserved in the ledger before the dump: %s%s"
          % (json.dumps(counts, sort_keys=True), plan.get("ledger_reserved"),
             "" if not notes else "; notes: " + " | ".join(notes)))
    return EXIT_OK


def _write_defect(out, name, exc):
    d = os.path.join(out, "rule4")
    os.makedirs(d, exist_ok=True)
    write_json(os.path.join(d, name), {"defect": "%s: %s" % (type(exc).__name__, exc)})


def cmd_r43(args):
    import s6_rule4 as R6               # first import of search5 / screen_torch inside
    import s3_common as C
    import search4 as S4
    import session4 as S4D
    _lists, order, search = R6.load_list(args.out)
    if not order:
        print("NO HIT: nothing for R4.3")
        return EXIT_NOTHING
    net = _load_fast(args.fast)                 # the published Fast file (SHA-256 checked by the loader)
    ledger, info = _open_ledger(args)
    _no_third_run(info)
    ledger.mark_further_run(_mode(args), "r43")  # in a mode other than 'session': this run is THE one further run
    passes = S4.PassCounter(os.path.join(args.out, K.PASSES_NAME))
    C.install_sigterm()
    lim = S4D.r43_memory_limits(rss_at_start=S4D.rss_bytes())
    clock = S4D.MemoryGuardClock(C.Clock(float(args.time_limit_min or 0.0)), lim["rss_limit_bytes"],
                                 lim["mem_available_floor_bytes"])
    log("R4.3 memory guard: the process stops cleanly above %.2f GB of resident memory, or below %.2f GB of available "
        "memory (the run script starts the step again inside its 120 minutes)"
        % (lim["rss_limit_bytes"] / 2.0 ** 30, lim["mem_available_floor_bytes"] / 2.0 ** 30))
    uses = (K.U_R43, K.U_R43_AGAIN)
    before = sum(ledger.used(u, with_prior=False) for u in uses)
    started_utc = S4D._utc_now()
    try:
        code, res = R6.run_r43(args.out, net, order, search, ledger, passes,
                               time_limit_min=float(args.time_limit_min or 0.0), restart=bool(args.restart), clock=clock,
                               prior_dir=_dir(args.prior_dir))
    except (R6.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r43.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    log("R4.3 memory guard: peak resident memory %.2f GB over %d checks" % (clock.peak_rss / 2.0 ** 30, clock.checks))
    memory_stop = code == EXIT_NOT_FINISHED and str(res.get("cut") or "").startswith(S4D.R43_MEMORY_CUT_PREFIX)
    S4D.record_r43_start(os.path.join(args.out, R6.RULE4_DIR), code, res,
                         sum(ledger.used(u, with_prior=False) for u in uses) - before, clock, lim, memory_stop, started_utc)
    print("RESULT: R4.3 %s: certified %s, failed %s, not decided %s%s"
          % ("ended" if code == EXIT_OK else ("STOPPED BY ITS MEMORY GUARD" if memory_stop else "STOPPED"),
             res["certified"], res["failed"], res["not_decided"], "" if not res.get("cut") else " (cut: %s)" % (res["cut"],)))
    return code


def cmd_r44(args):
    import s6_rule4 as R6
    import s3_common as C
    import s4_rule4 as R4
    import search4 as S4
    _lists, order, search = R6.load_list(args.out)
    if not order:
        print("NO HIT: nothing for R4.4")
        return EXIT_NOTHING
    if str(args.max_events) == "auto":
        me, mem = R4.max_events_from_memory(R4.mem_available_bytes())
    else:
        me = int(args.max_events)
        mem = {"max_events": me, "condition": "given on the command line (%s)" % (args.max_events,)}
    log("R4.4: up to %d events (%s)" % (me, mem.get("condition")))
    ledger, info = _open_ledger(args)
    _no_third_run(info)
    ledger.mark_further_run(_mode(args), "r44")  # in a mode other than 'session': this run is THE one further run
    passes = S4.PassCounter(os.path.join(args.out, K.PASSES_NAME))
    cache = {}

    def net_loader():
        if "net" not in cache:
            cache["net"] = _load_fast(args.fast)
        return cache["net"]

    C.install_sigterm()
    try:
        code, res = R6.run_r44(args.out, order, search, ledger, passes, me, memory_info=mem,
                               time_limit_min=float(args.time_limit_min or 0.0), net_loader=net_loader,
                               restart=bool(args.restart), prior_dir=_dir(args.prior_dir))
    except (R6.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r44.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    print("RESULT: R4.4 %s: holds %s, does not hold %s, not decided %s%s; the matcher's guarantee: verdicts %s (not reached "
          "inside the limit: %s)" % ("ended" if code == EXIT_OK else "STOPPED", res["holds"], res["does_not_hold"],
                                     res["not_decided"], "" if not res.get("cut") else " (cut: %s)" % (res["cut"],),
                                     json.dumps(res["a2"]["verdicts"], sort_keys=True), res["a2"]["not_reached"]))
    return code


def cmd_summarize(args):
    import s6_summary as SUM
    code, _S = SUM.summarize(args.out, args)
    return code


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

COMMANDS = ("plan-pin", "declaration", "check-inputs", "port-check", "search", "nvidia-rows", "nvidia-reserve",
            "nvidia-outcome", "nvidia-passes", "r43", "r44", "summarize")


def build_parser():
    ap = argparse.ArgumentParser(description="Session 6 of Idea A (PLAN_SESION_6.md).")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--out", default=None, help="the output folder of the session (all steps but plan-pin, declaration)")
    ap.add_argument("--mode", default="session", help="session (default), no-screen or repeat-r42")
    ap.add_argument("--file", default=None, help="declaration: SESSION6_EARLIER_RUNS.txt")
    ap.add_argument("--plan", default=None, help="PLAN_SESION_6.md (check-inputs, search)")
    ap.add_argument("--rules", default=None, help="REGLAS_DE_PARADA.md (check-inputs: its SHA-256 is recorded)")
    ap.add_argument("--inputs-dir", default=None, help="session6_inputs/ of the code dataset")
    ap.add_argument("--prior-dir", default=None, help="optional: session6_prior/ (the ledger, and the checkpoints, of "
                                                      "the last earlier run of session 6)")
    ap.add_argument("--earlier-runs", type=int, default=0, help="the number of earlier runs of session 6 declared")
    ap.add_argument("--fast", default=None, help="the Fast .safetensors file")
    ap.add_argument("--require-gpu", action="store_true", help="the screen must run on a graphics card")
    ap.add_argument("--start-id", default="", help="what names this start (port-check and search of one start agree)")
    ap.add_argument("--no-screen", action="store_true", help="search: screen nothing, read the stored candidates")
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
        print(K.PLAN6_SHA256)
        return EXIT_OK
    if args.command == "declaration":
        return cmd_declaration(args)
    if not args.out:
        print("REFUSED: --out is needed")
        return EXIT_USAGE
    os.makedirs(args.out, exist_ok=True)
    table = {"check-inputs": cmd_check_inputs, "port-check": cmd_port_check, "search": cmd_search,
             "nvidia-rows": cmd_nvidia_rows, "nvidia-reserve": cmd_nvidia_reserve, "nvidia-outcome": cmd_nvidia_outcome,
             "nvidia-passes": cmd_nvidia_passes, "r43": cmd_r43, "r44": cmd_r44, "summarize": cmd_summarize}
    if args.command == "summarize":
        return table[args.command](args)              # it only reads files: nothing below is imported for it
    import s3_common as C
    import search4 as S4
    try:
        return table[args.command](args)
    except (Refused, C.InputError) as exc:
        log("REFUSED: %s" % (exc,))
        print("RESULT: REFUSED: %s" % (exc,))
        return EXIT_USAGE
    except S4.Defect as exc:
        log("DEFECT: %s" % (exc,))
        try:
            write_json(os.path.join(args.out, "DEFECT_%s.json" % (args.command.replace("-", "_"),)), {"defect": str(exc)})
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
