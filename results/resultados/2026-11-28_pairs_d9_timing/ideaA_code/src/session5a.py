#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
session5a.py -- the driver of PART A of session 5 (PLAN_SESION_5.md section 1; sections 0, 2 and 7 for what they
say about part A).  No graphics card.  No new fault set is evaluated by either network: A4 and A5 re-evaluate sets
that are already certified.  Nothing from NVIDIA is imported or run.  One command per step of vm/run_session5a.sh:

  declaration   reads SESSION5A_EARLIER_RUNS.txt (plan section 7: the run script declares earlier runs) and prints
                the number declared (0 for a first run)
  probe         the versions and the interfaces of what part A adds (Stim's three calls, python-sat's RC2,
                python-flint's balls with the tiny self-test against the double-precision copy, gmpy2): prints them,
                writes probe.json; exit 0 = all usable, 3 = python-sat or python-flint missing or not as expected
                (A1's exact minimum is then 'not decided', A4 'not done'), 2 = Stim itself not usable
  check-inputs  plan section 0: PLAN_SESION_5.md is the pinned file; the files of session5_inputs/ and the deposit's
                copy release_candidate/ are the pinned ones; the certified sets are read into ONE internal file
                (certified_sets.json) with every count of section 0 checked; the prior of rule 3 for the Fast
                model (131,291) and what an earlier run of part A used (session5a_prior/)
  a1            the fault distance of the circuits (s5a_distance.py): every call in its own process
  a2a3          the matcher's guarantee completed, and the recorded failures of PyMatching alone (s5a_radius.py)
  a4            the independent re-evaluation in ball arithmetic (s5a_ball.py) against R4.3's interval recomputed
                here (certify_interval.interval_forward): 32 sets in the plan's order inside the step's time
  a5            the deposit's verification script, levels 0, 1 and 2 (s5a_deposit.py)
  summarize     s5a_summary.py: SESSION5A_SUMMARY.txt and session5a_summary.json

THE LEDGER OF RULE 3 (plan section 2).  Part A writes its own ledger file of the Fast model,
<out>/s5a_rule3_ledger_fast.json (search_multi.Ledger as it is: write-ahead, never reset), with the prior 131,291
(plus what an earlier run of part A used, plan section 7), and REFUSES ANY PASS BEYOND ITS RESERVATION OVER ALL ITS
RUNS: 60 for A4 (20 sets of the Fast model x 3: my copy; one call of interval_forward; the ball pass, counted
although it is not my copy) and 1,506 for A5 (502 sets x 3 reserved; the deposit's script makes 2), 1,566 in all.
The passes on sets of the Accurate model (A4: 12 sets x 3; A5: 50 sets x 2) are counted APART, never in a ledger
of rule 3 (as R4.3's passes in session 4).  PartALedger keeps both, per analysis, in <out>/s5a_passes.json.

Exit codes of the commands: 0 done; 1 error; 2 refused (inputs, pins, declaration) or usage; 3 not done (a library
is missing; nothing to do); 5 a DEFECT (the session stops); 6 not finished (time limit, signal, a call 'not done').
summarize: 0 every analysis ran to its end; 14 something is incomplete; 13 a defect.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                # also when Python is started with -I (the script's folder is then not added)
    sys.path.insert(0, _HERE)

import s5a_inputs as I

# PLAN_SESION_5.md section 1: the time limits of part A in minutes, 550 in all
STEP_LIMITS_MIN = (("00 set-up and input checks", 15), ("01 self-checks", 30), ("02 A1", 240), ("03 A2 and A3", 45),
                   ("04 A4", 150), ("05 A5", 60), ("06 the summary", 10))
SESSION_CAP_MIN = 550
DECLARATION_NAME = "SESSION5A_EARLIER_RUNS.txt"
DECLARATION_KEY = "earlier_runs_of_session5a"
PRIOR_DIR_NAME = "session5a_prior"
LEDGER_NAME = "s5a_rule3_ledger_fast.json"
PASSES_NAME = "s5a_passes.json"
A4_DIR, A4_RESULTS = "a4", "a4_results.json"
A4_MIN_LEFT_TO_START_MIN = 10.0          # a set of A4 is started only with this much of the step's time left
A4_CENTRE_REL_TOL = 1e-6                 # the recomputed interval's smallest |centre| against the stored certificate's
GMPY2_PIN = "2.2.1"                      # plan section 1: gmpy2 2.2.1; another version counts as not available
PROBE_FILE, INPUTS_FILE = "probe.json", "inputs_check.json"

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 3, 5, 6
_T0 = time.time()
_STOP = {"signal": None}


class Refused(Exception):
    """An input, a pin or a declaration is not what the plan fixes: nothing is evaluated (exit code 2)."""


class BudgetRefused(Exception):
    """A pass beyond part A's reservation of rule 3 (plan section 2): it is not made."""


class A4Defect(Exception):
    """A4: a stored set is not reproduced by my copy, or the certificate module contradicted itself."""


def log(*parts):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sys.stdout.write("[%s +%8.1fs] %s\n" % (stamp, time.time() - _T0, " ".join(str(p) for p in parts)))
    sys.stdout.flush()


def _on_signal(signum, _frame):
    _STOP["signal"] = int(signum)
    try:
        import s5a_distance
        s5a_distance.stop_current("signal %d" % (int(signum),))
    except Exception:
        pass


def install_sigterm():
    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except Exception as exc:
        log("WARNING: no SIGTERM handler: %r" % (exc,))


def stop_reason():
    return None if _STOP["signal"] is None else "signal %s" % (_STOP["signal"],)


# ----------------------------------------------------------------------------
# the declaration of earlier runs and the ledger of part A
# ----------------------------------------------------------------------------

def parse_declaration(text):
    """The number of earlier runs of part A declared in SESSION5A_EARLIER_RUNS.txt: one line
    'earlier_runs_of_session5a: N' (N >= 0); lines starting with '#' and empty lines are ignored.  Anything else
    is refused (ValueError)."""
    n = None
    for line in str(text).splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if ":" not in s:
            raise ValueError("a line of the declaration is not 'key: value': %r" % (s,))
        k, v = s.split(":", 1)
        if k.strip() != DECLARATION_KEY:
            raise ValueError("unknown key %r in the declaration (expected %r)" % (k.strip(), DECLARATION_KEY))
        if n is not None:
            raise ValueError("the declaration says %r twice" % (DECLARATION_KEY,))
        v = v.strip()
        if not v.isdigit():
            raise ValueError("%s must be a whole number >= 0, got %r" % (DECLARATION_KEY, v))
        n = int(v)
    if n is None:
        raise ValueError("the declaration holds no line %r" % (DECLARATION_KEY,))
    return n


def earlier_runs(prior_dir, declared):
    """What earlier runs of part A used of the reservation (plan section 7: "the ledger of a run that started any
    evaluation travels to the next run and is added to the prior").  Reads <prior_dir>/s5a_rule3_ledger_fast.json
    (the ledger of the LAST earlier run: its prior already holds the runs before it) and, beside it, s5a_passes.json
    (how the passes divide between A4 and A5).  Returns {'declared', 'fast_total', 'by_analysis': {'A4', 'A5'},
    'unattributed', 'ledger', 'note'}.  Refused: an earlier run declared and no ledger; a file that is not a part-A
    ledger of the Fast model; more than the reservation.  A ledger found although no run is declared is counted
    all the same (counting more can only stop sooner).  Passes of the ledger that s5a_passes.json does not attribute
    count against BOTH analyses."""
    declared = int(declared)
    out = {"declared": declared, "fast_total": 0, "by_analysis": {"A4": 0, "A5": 0}, "unattributed": 0, "ledger": None,
           "accurate_apart": {"A4": 0, "A5": 0}, "note": None}
    path = os.path.join(prior_dir, LEDGER_NAME) if prior_dir else None
    if not path or not os.path.isfile(path):
        if declared > 0:
            raise Refused("%d earlier run(s) of part A are declared, but %s/%s is not in the code dataset: the passes "
                          "they made cannot be added to the prior of rule 3 (kaggle/PASOS_KAGGLE_S5A.md, 'Si hay que "
                          "repetir la parte A')" % (declared, PRIOR_DIR_NAME, LEDGER_NAME))
        return out
    try:
        d = I.read_json(path)
        p_old, started, cap = int(d["prior_evaluations"]), int(d["evaluations_started"]), int(d["cap"])
        sha = str(d["weights_sha256"])
    except Exception as exc:
        raise Refused("%s is not a readable ledger of rule 3 (%r)" % (path, exc))
    total = p_old + started - I.FAST_PRIOR
    if sha != I.FAST_SHA256 or cap != I.RULE3_CAP or p_old < I.FAST_PRIOR or started < 0 or total > I.PART_A_RESERVED_TOTAL:
        raise Refused("%s is not a ledger of part A for the Fast model (weights %s, cap %d, prior %d >= %d, started %d, "
                      "at most %d passes in all its runs): it cannot be added to the prior"
                      % (path, sha, cap, p_old, I.FAST_PRIOR, started, I.PART_A_RESERVED_TOTAL))
    out.update({"fast_total": total, "ledger": {"file": path, "sha256": I.sha256_file(path), "prior_evaluations": p_old,
                                                "evaluations_started": started}})
    ppath = os.path.join(prior_dir, PASSES_NAME)
    cats = {"A4": 0, "A5": 0}
    if os.path.isfile(ppath):
        try:
            pj = I.read_json(ppath)
            for k in cats:
                cats[k] = int((pj.get("fast_all_runs") or {}).get(k, 0))
                out["accurate_apart"][k] = int((pj.get("accurate_apart_all_runs") or {}).get(k, 0))
        except Exception as exc:
            raise Refused("%s is not readable (%r)" % (ppath, exc))
    if min(cats.values()) < 0 or sum(cats.values()) > total:
        raise Refused("%s attributes %r passes, the ledger beside it counts %d" % (ppath, cats, total))
    out["by_analysis"] = cats
    out["unattributed"] = total - sum(cats.values())
    if declared == 0:
        out["note"] = ("%s/ holds a ledger although no earlier run is declared: it is counted all the same"
                       % (PRIOR_DIR_NAME,))
    return out


class PartALedger(object):
    """The ledger of rule 3 of the Fast model in part A's output folder, with the guard of part A's reservation.
    start(analysis, k) writes k passes in the ledger BEFORE they are made (search_multi.Ledger.start: flushed to
    disk) and refuses with BudgetRefused when the analysis would pass its reservation over all the runs of part A
    (A4: 60; A5: 1,506), or part A its 1,566.  apart(analysis, k) counts passes on sets of the Accurate model, which
    enter no ledger of rule 3.  ledger_factory: search_multi.Ledger (the self-checks pass a stand-in)."""

    def __init__(self, out_dir, earlier=None, ledger_factory=None):
        earlier = earlier or {"fast_total": 0, "by_analysis": {"A4": 0, "A5": 0}, "unattributed": 0,
                              "accurate_apart": {"A4": 0, "A5": 0}}
        if ledger_factory is None:
            import search_multi
            ledger_factory = search_multi.Ledger
        self.earlier = earlier
        self.prior = I.FAST_PRIOR + int(earlier["fast_total"])
        self.L = ledger_factory(os.path.join(out_dir, LEDGER_NAME), I.FAST_SHA256, I.RULE3_CAP, self.prior)
        self.path = os.path.join(out_dir, PASSES_NAME)
        self.this = {"A4": 0, "A5": 0}
        self.apart_this = {"A4": 0, "A5": 0}
        if os.path.isfile(self.path):
            old = I.read_json(self.path)
            for k in self.this:
                self.this[k] = int((old.get("fast_this_run") or {}).get(k, 0))
                self.apart_this[k] = int((old.get("accurate_apart_this_run") or {}).get(k, 0))
        if sum(self.this.values()) > self.L.started:
            raise Refused("%s attributes %d passes to this run, its ledger counts %d" % (self.path, sum(self.this.values()),
                                                                                      self.L.started))
        self.save()

    def unattributed(self):
        """Passes of the ledgers that no analysis is recorded for (an interruption between the two writes, or an
        earlier run without its s5a_passes.json): they count against both analyses."""
        return int(self.earlier["unattributed"]) + self.L.started - sum(self.this.values())

    def used(self, analysis):
        return int(self.earlier["by_analysis"][analysis]) + self.this[analysis] + self.unattributed()

    def left(self, analysis):
        total_left = I.PART_A_RESERVED_TOTAL - int(self.earlier["fast_total"]) - self.L.started
        return max(0, min(I.PART_A_RESERVED[analysis] - self.used(analysis), total_left))

    def start(self, analysis, k):
        k = int(k)
        if analysis not in I.PART_A_RESERVED:
            raise ValueError("unknown analysis %r" % (analysis,))
        if k < 0 or k > self.left(analysis):
            raise BudgetRefused("BUDGET GUARD OF PART A: %d more passes of the Fast model asked for %s, %d left of its "
                                "reservation of %d over all the runs of part A (PLAN_SESION_5.md section 2)"
                                % (k, analysis, self.left(analysis), I.PART_A_RESERVED[analysis]))
        self.L.start(k)                                # write-ahead; search_multi.Ledger's own guard is the cap of rule 3
        self.this[analysis] += k
        self.save()

    def apart(self, analysis, k):
        self.apart_this[analysis] += int(k)
        self.save()

    def info(self):
        all_runs = dict((k, int(self.earlier["by_analysis"][k]) + self.this[k]) for k in self.this)
        apart_all = dict((k, int((self.earlier.get("accurate_apart") or {}).get(k, 0)) + self.apart_this[k])
                         for k in self.apart_this)
        total = int(self.earlier["fast_total"]) + self.L.started
        return {"ledger_file": LEDGER_NAME, "weights_sha256": I.FAST_SHA256, "cap": I.RULE3_CAP,
                "prior_of_plan_section_0": I.FAST_PRIOR, "prior_of_this_run": self.prior,
                "started_in_this_run": self.L.started, "earlier_runs_of_part_a": int(self.earlier["fast_total"]),
                "part_a_all_runs": total, "total_of_the_fast_model": self.prior + self.L.started,
                "reserved": dict(I.PART_A_RESERVED), "reserved_total": I.PART_A_RESERVED_TOTAL,
                "fast_this_run": dict(self.this), "fast_earlier_runs": dict(self.earlier["by_analysis"]),
                "fast_all_runs": all_runs, "unattributed": self.unattributed(),
                "left": dict((k, self.left(k)) for k in self.this),
                "accurate_apart_this_run": dict(self.apart_this), "accurate_apart_all_runs": apart_all,
                "prior_of_part_b_whatever_part_a_did": I.PART_B_PRIOR,
                "meaning": "passes of the Fast network counted before they are made; part A never passes its "
                           "reservation; the passes on sets of the Accurate model are counted apart, in no ledger"}

    def save(self):
        d = self.info()
        d["updated_utc"] = I.utc_now()
        I.write_json(self.path, d)


def open_ledger(args):
    prior_dir = args.prior_dir if (args.prior_dir and os.path.isdir(args.prior_dir)) else None
    return PartALedger(args.out, earlier_runs(prior_dir, int(args.earlier_runs or 0)))


# ----------------------------------------------------------------------------
# commands: declaration, probe, check-inputs
# ----------------------------------------------------------------------------

def cmd_declaration(args):
    if not args.file or not os.path.isfile(args.file):
        print("REFUSED: the declaration of earlier runs (%s) is missing: the code dataset must carry it "
              "(kaggle/PASOS_KAGGLE_S5A.md, paso 1)" % (args.file,))
        return EXIT_USAGE
    with open(args.file, "r", encoding="utf-8") as f:
        try:
            n = parse_declaration(f.read())
        except ValueError as exc:
            print("REFUSED: %s" % (exc,))
            return EXIT_USAGE
    print(n)
    return EXIT_OK


def probe():
    """Versions and interfaces of what part A uses.  Returns (dict, exit code)."""
    import s5a_distance
    out = {"python": sys.version.replace("\n", " "), "checked_utc": I.utc_now(), "pins": {
        "python-flint": "0.9.0", "python-sat": "1.9.dev24", "gmpy2": "2.2.1", "stim": "1.16.0", "pymatching": "2.4.0"}}
    for name in ("numpy", "stim", "pymatching", "mpmath", "gmpy2"):
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", None) or (mod.version() if name == "gmpy2" else "unknown"))
        except Exception as exc:
            out[name] = "NOT IMPORTABLE: %s: %s" % (type(exc).__name__, exc)
    out["a1"] = s5a_distance.probe()
    try:
        import resource
        out["resource_rlimit_as"] = [int(v) for v in resource.getrlimit(resource.RLIMIT_AS)]
    except Exception as exc:
        out["resource_rlimit_as"] = "NOT AVAILABLE: %r" % (exc,)
    try:
        import s5a_ball
        info = dict(s5a_ball.load_flint())
        info["tiny_self_test"] = s5a_ball.tiny_self_test()
        info["usable"] = True
        out["a4"] = info
    except Exception as exc:
        out["a4"] = {"usable": False, "reason": "%s: %s" % (type(exc).__name__, str(exc)[:800])}
    try:
        _b, out["r43_backend"] = a4_backend()
    except Exception as exc:
        out["r43_backend"] = {"name": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:500])}
    code = EXIT_OK
    if not out["a1"].get("ok_stim") or str(out.get("pymatching", "")).startswith("NOT") \
            or isinstance(out["resource_rlimit_as"], str):
        code = EXIT_USAGE
    elif not out["a1"].get("ok_sat") or not out["a4"].get("usable") or not out["r43_backend"].get("name"):
        code = EXIT_NOTHING
    return out, code


def cmd_probe(args):
    out, code = probe()
    I.write_json(os.path.join(args.out, PROBE_FILE), out)
    a1, a4 = out["a1"], out["a4"]
    print("Python %s; numpy %s; stim %s; pymatching %s; mpmath %s; gmpy2 %s"
          % (sys.version.split()[0], out["numpy"], out["stim"], out["pymatching"], out["mpmath"], out["gmpy2"]))
    print("A1: Stim's calls present: %s; python-sat %s, RC2 on a problem of cost 2 gives %s; the process memory limit "
          "(RLIMIT_AS) now reads %s" % (json.dumps(a1.get("stim_methods"), sort_keys=True), a1.get("python-sat"),
                                        a1.get("rc2_tiny_cost"), out["resource_rlimit_as"]))
    for k in ("stim_error", "sat_error"):
        if a1.get(k):
            print("A1: %s: %s" % (k, a1[k]))
    if a4.get("usable"):
        print("A4: python-flint %s at %d bits; %s; tiny self-test against the double-precision copy: largest relative "
              "difference %.3g, largest logit radius %.3g" % (a4["python_flint"], a4["prec_bits"], "; ".join(a4["checks"]),
                                                              a4["tiny_self_test"]["largest_relative_difference_from_the_f64_copy"],
                                                              a4["tiny_self_test"]["largest_logit_radius"]))
    else:
        print("A4: python-flint CANNOT BE USED: %s" % (a4.get("reason"),))
    print("R4.3's rigorous library: %s %s" % (out["r43_backend"].get("name"), out["r43_backend"].get("version")
                                              or out["r43_backend"].get("error")))
    print("RESULT: %s" % ({EXIT_OK: "PROBE OK", EXIT_NOTHING: "PROBE: SOMETHING OPTIONAL IS MISSING (read the lines above)",
                           EXIT_USAGE: "PROBE FAILED: Stim, PyMatching or the memory limit cannot be used"}[code],))
    return code


def cmd_check_inputs(args):
    plan_sha = I.check_plan(args.plan)
    rules_sha = I.sha256_file(args.rules) if (args.rules and os.path.isfile(args.rules)) else None
    universe = I.build_universe(args.inputs_dir)
    release = I.check_release(args.release_dir, args.release_manifest)
    internal_path, internal_sha = I.write_internal(args.out, universe)
    prior_dir = args.prior_dir if (args.prior_dir and os.path.isdir(args.prior_dir)) else None
    earlier = earlier_runs(prior_dir, int(args.earlier_runs or 0))
    order, sel = I.a4_selection(universe["sets"])
    weights = {}
    for key, path, want in (("fast", args.fast, I.FAST_SHA256), ("accurate", args.accurate, I.ACCURATE_SHA256)):
        if not path or not os.path.isfile(path):
            raise Refused("the %s weight file is not given or not found (%r)" % (key, path))
        got = I.sha256_file(path)
        if got != want:
            raise Refused("the %s weight file %s has SHA-256 %s, not the published %s" % (key, path, got, want))
        weights[key] = got
    prior_files = {}
    if prior_dir:
        for name in sorted(os.listdir(prior_dir)):
            full = os.path.join(prior_dir, name)
            if os.path.isfile(full):
                prior_files[name] = I.sha256_file(full)
    rep = {"plan_sha256": plan_sha, "plan_sha256_pinned": I.PLAN5_SHA256, "rules_sha256": rules_sha,
           "rules_sha256_known": I.RULES_SHA256_KNOWN, "rules_sha256_is_the_known_one": rules_sha == I.RULES_SHA256_KNOWN,
           "input_sha256": universe["input_sha256"],
           "inputs_added_by_the_third_entry_of_the_plan": list(I.INPUTS_ADDED_BY_THE_THIRD_ENTRY),
           "release": release, "release_manifest_sha256_pinned": I.RELEASE_MANIFEST_SHA256, "counts": universe["counts"],
           "internal_file": os.path.basename(internal_path), "internal_sha256": internal_sha,
           "weights_sha256": weights, "a4_selection": {"order": order, "info": sel},
           "rule3": {"fast_prior_of_plan_section_0": I.FAST_PRIOR, "earlier_runs_of_part_a": earlier,
                     "prior_of_this_run": I.FAST_PRIOR + earlier["fast_total"], "reserved": dict(I.PART_A_RESERVED),
                     "left_before_this_run": I.PART_A_RESERVED_TOTAL - earlier["fast_total"]},
           "earlier_runs_declared": int(args.earlier_runs or 0), "session5a_prior_files_sha256": prior_files,
           "checked_utc": I.utc_now()}
    I.write_json(os.path.join(args.out, INPUTS_FILE), rep)
    c = universe["counts"]
    print("PLAN_SESION_5.md SHA-256 %s (the pinned value)" % (plan_sha,))
    print("REGLAS_DE_PARADA.md SHA-256 %s (%s)" % (rules_sha, "the accepted file" if rules_sha == I.RULES_SHA256_KNOWN
                                                    else "NOT the file known at the time of writing; rules_gate.py decides"))
    print("inputs of sessions 2-4: %d files with their pinned SHA-256 (the list of plan section 0)"
          % (len(universe["input_sha256"]),))
    print("the deposit's copy: %d files, %d bytes; manifest SHA-256 %s (the pinned value); its copy of the plan is the "
          "pinned plan" % (release["files"], release["bytes"], release["manifest_sha256"]))
    print("certified sets: Fast d=9 %d (%d with three faults, %d at both p), d=11 %d, d=13 %d; Accurate d=13 %d; two "
          "proofs only: %d translations in time at d=9, %d sets of the Accurate model (and %d more at one p only)"
          % (c["fast_d9_certified"], c["fast_d9_certified_three_faults"], c["fast_d9_certified_at_both_p"],
             c["fast_d11_certified"], c["fast_d13_certified"], c["accurate_d13_certified"],
             c["fast_d9_two_proofs_translations"], c["accurate_d13_two_proofs"], c["accurate_d13_two_proofs_at_one_p_only"]))
    print("A3: %d + %d pairs (set, p) of the flagged lists of sessions 2 and 4 (%d + %d sets); %d grid values"
          % (c["pm_alone_pairs_session2"], c["pm_alone_pairs_session4"], c["pm_alone_sets_session2"],
             c["pm_alone_sets_session4"], c["grid_values"]))
    print("A4: %d sets in the plan's order; the seven drawn positions: %s (numpy %s)"
          % (len(order), sel["drawn_positions"], sel["numpy_version"]))
    print("rule 3, Fast model: prior %d (plan section 0) + %d of earlier runs of part A (declared: %d)%s; part A may "
          "still use %d of its %d passes; internal file %s SHA-256 %s"
          % (I.FAST_PRIOR, earlier["fast_total"], int(args.earlier_runs or 0),
             "; NOTE: " + earlier["note"] if earlier.get("note") else "",
             I.PART_A_RESERVED_TOTAL - earlier["fast_total"], I.PART_A_RESERVED_TOTAL, os.path.basename(internal_path),
             internal_sha))
    print("RESULT: INPUTS OK")
    return EXIT_OK


# ----------------------------------------------------------------------------
# A1, A2 and A3
# ----------------------------------------------------------------------------

def cmd_a1(args):
    import s5a_distance
    I.load_internal(args.out)                           # step 00 ran (the pins hold); A1 itself reads no input file
    install_sigterm()
    code, res = s5a_distance.run_a1(args.out, float(args.time_limit_min or 0.0), restart=bool(args.restart), log=log)
    for key, row in sorted(res["summary"].items()):
        if "exact_minimum" in row:
            print("A1 %s: matcher's model %s edges; undecomposed model: graph-like %s, heuristic search %s, exact minimum "
                  "%s (%s); equals d: %s" % (key, row["matcher_model_edges"], row["plain_model_graphlike_mechanisms"],
                                             row["heuristic_upper_bound"], row["exact_minimum"], row["exact_status"],
                                             row["exact_equals_d"]))
        else:
            print("A1 %s: matcher's model %s edges (%s)" % (key, row["matcher_model_edges"], row["matcher_model_status"]))
    print("RESULT: A1 %s (%.1f min; calls not started: %d)" % ("ended" if code == 0 else "NOT FINISHED", res["minutes"],
                                                               len(res["not_started"])))
    return EXIT_OK if code == 0 else EXIT_NOT_FINISHED


def cmd_a2a3(args):
    import s5a_radius as R
    from _util import write_json
    universe = I.load_internal(args.out)
    install_sigterm()
    try:
        code, summary = R.run_a2a3(args.out, universe, time_limit_min=float(args.time_limit_min or 0.0), log=log,
                                   stop=stop_reason, write_json=write_json)
    except R.RadiusDefect as exc:
        os.makedirs(os.path.join(args.out, R.A23_DIR), exist_ok=True)
        I.write_json(os.path.join(args.out, R.A23_DIR, "DEFECT_a23.json"), {"defect": str(exc)})
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    print("RESULT: A2 and A3 %s: %s" % ("ended" if code == 0 else "NOT FINISHED", json.dumps(summary, sort_keys=True)))
    return EXIT_OK if code == 0 else EXIT_NOT_FINISHED


# ----------------------------------------------------------------------------
# A4
# ----------------------------------------------------------------------------

def a4_fingerprint():
    """What an adopted result of an earlier run must share: the code of the ball pass and of the interval pass, the
    plan and the two weight files."""
    from _util import code_fingerprint, sha256_text
    return sha256_text(json.dumps({"code": code_fingerprint(extra=("certify_interval.py", "s5a_ball.py", "s5a_inputs.py",
                                                                   "s5a_radius.py", "session5a.py")),
                                   "plan": I.PLAN5_SHA256, "fast": I.FAST_SHA256, "accurate": I.ACCURATE_SHA256},
                                  sort_keys=True))


def a4_backend():
    """(backend, info): the rigorous library with which A4 recomputes R4.3's interval.  gmpy2 EXACTLY at its pinned
    version 2.2.1 (MPFR, as R4.3 used); if gmpy2 is not available -- missing, unusable, or installed in another
    version, which counts as not available -- mpmath's interval arithmetic, as R4.3 would (plan section 1,
    "Precisions of part A"); (None, info) when neither can be used.  info says which one and why."""
    import certify_interval as ci
    note = None
    try:
        b = ci.rigorous_backend("gmpy2")
        if str(b.version) == GMPY2_PIN:
            return b, dict(ci.backend_info(b), gmpy2_pin=GMPY2_PIN, note=None)
        note = "gmpy2 %s is installed, not the pinned %s: it counts as not available" % (b.version, GMPY2_PIN)
    except Exception as exc:
        note = "gmpy2 cannot be used (%s: %s)" % (type(exc).__name__, str(exc)[:300])
    try:
        b = ci.rigorous_backend("mpmath_iv")
    except Exception as exc:
        return None, {"name": None, "gmpy2_pin": GMPY2_PIN, "note": note,
                      "error": "mpmath's interval arithmetic cannot be used either (%s: %s)" % (type(exc).__name__, str(exc)[:300])}
    return b, dict(ci.backend_info(b), gmpy2_pin=GMPY2_PIN,
                   note="%s; R4.3's interval is recomputed with mpmath interval arithmetic (slower)" % (note,))


def a4_one(s, net, layers, state, backend, count):
    """A4 for one set.  net: model.Net of the set's model (my copy); layers: s5a_ball's layers of the same weight
    file; state: s5a_radius.CodeState of (d, basis); backend: the rigorous library (a4_backend); count(): called
    before each of the three passes.  Returns the record (status 'holds', 'does not hold' or 'DEFECT' from the ball
    check).  A4Defect (plan section 1, "Precisions of part A": "a recomputed double-precision decision or R4.3
    interval that contradicts the stored certificate of the set"; and a stored syndrome that is not reproduced), each
    with the set and the numbers that disagree:
      the syndrome rebuilt from the members is not the stored one;
      my copy's decisions give another logical frame or another residual than the stored record;
      the recomputed interval is not finite, does not contain my double-precision logits, does not certify every
      decision (the stored certificate holds), or has another smallest |centre| than the stored certificate."""
    import numpy as np
    import certify_interval as ci
    import encode
    import pipeline
    import s5a_ball
    d, T, basis = s["d"], s["T"], s["basis"]
    t0 = time.time()
    events, obs = state.events_obs(s["members"])
    if events != s["events_s"] or obs != s["obs"]:
        raise A4Defect("%s: the syndrome rebuilt from its members %r is %r with observable %d; the stored one is %r with "
                       "observable %d" % (s["id"], s["members"], events[:40], obs, s["events_s"][:40], s["obs"]))
    dets = np.zeros((1, state.ndet), dtype=np.uint8)
    dets[0, events] = 1
    x = encode.encode(dets, d, T, basis)
    mask = encode.decision_voxel_mask(d, T, basis)
    count()                                                         # pass 1: my copy in double precision
    o = pipeline.run_network(net, dets, d, T, basis, mode="f64", keep_logits=1)
    logits = o["logits"][0]
    dec = pipeline.threshold(logits)
    residual = [int(i) for i in np.flatnonzero(o["residual"][0])]
    if int(o["pre_L"][0]) != s["pre_L"] or residual != s["events_sp"]:
        raise A4Defect("%s: the recomputed double-precision decisions contradict the stored certificate: they give the "
                       "logical frame %d and the residual %r; the stored record says %d and %r"
                       % (s["id"], int(o["pre_L"][0]), residual[:40], s["pre_L"], s["events_sp"][:40]))
    t1 = time.time()
    count()                                                         # pass 2: one call of interval_forward (R4.3's)
    iv = ci.interval_forward(net, x[0], rigorous=backend)
    t2 = time.time()
    rec = {"id": s["id"], "model": s["model"], "d": d, "basis": basis, "n_faults": s["n_faults"], "class": s["class"],
           "my_copy": {"decision_margin_f64": float(o["margin_dec"][0]), "decisions_on": int(o["n_dec_on"][0]),
                       "stored_decision_margin_f64": s.get("decision_margin_f64")},
           "passes_counted": 3, "defect": False}
    if not iv["finite"]:
        raise A4Defect("%s: the recomputed R4.3 interval contradicts the stored certificate: it is not finite (largest "
                       "radius per layer: %r), and the stored certificate holds"
                       % (s["id"], [l.get("max_radius") for l in iv["layers"]]))
    lo, hi, cen = iv["lo"], iv["hi"], iv["centre"]
    outside = ~((lo <= logits) & (logits <= hi))
    if outside.any():
        c, t, i, j = (int(v) for v in np.argwhere(outside)[0])
        raise A4Defect("%s: the recomputed R4.3 interval contradicts the stored certificate: at voxel (channel %d, round "
                       "%d, row %d, col %d) my double-precision logit %r lies outside the interval [%r, %r] (%d voxels in "
                       "all)" % (s["id"], c, t, i, j, float(logits[c, t, i, j]), float(lo[c, t, i, j]),
                                 float(hi[c, t, i, j]), int(outside.sum())))
    side = np.where(dec == 1, lo > 0.0, hi < 0.0)
    not_certified = mask & ~side
    m_now = float(np.abs(cen[mask]).min())
    rec["interval"] = {"decisions": int(mask.sum()), "decisions_certified_by_the_interval": int((side & mask).sum()),
                       "recomputed_r43_holds": bool(not not_certified.any()), "largest_radius": float(iv["radius"][mask].max()),
                       "min_abs_centre": m_now, "stored_min_abs_centre": s.get("min_abs_centre"),
                       "f64_logits_inside": True}
    if not_certified.any():
        c, t, i, j = (int(v) for v in np.argwhere(not_certified)[0])
        raise A4Defect("%s: the recomputed R4.3 interval contradicts the stored certificate, which holds: at decision "
                       "voxel (channel %d, round %d, row %d, col %d) the double-precision decision is %d and the interval "
                       "is [%r, %r] (%d decisions not certified)"
                       % (s["id"], c, t, i, j, int(dec[c, t, i, j]), float(lo[c, t, i, j]), float(hi[c, t, i, j]),
                          int(not_certified.sum())))
    stored = s.get("min_abs_centre")
    if stored is not None and abs(m_now - float(stored)) > A4_CENTRE_REL_TOL * max(abs(m_now), abs(float(stored))):
        raise A4Defect("%s: the recomputed R4.3 interval contradicts the stored certificate: its smallest |centre| over "
                       "the decisions is %r, the stored certificate says %r" % (s["id"], m_now, float(stored)))
    count()                                                         # pass 3: the ball pass
    rows, stats = s5a_ball.ball_forward(layers, x[0])
    chk = s5a_ball.check_set(rows, logits, dec, lo, hi, mask)
    t3 = time.time()
    first = (chk["listed"] or [None])[0]
    detail = "" if first is None else (
        "; first: voxel (channel %d, round %d, row %d, col %d): double-precision decision %d and logit %r, ball %r +/- %r, "
        "R4.3's interval [%r, %r]: the ball %s" % (first["channel"], first["round"], first["row"], first["col"],
                                                   first["decision_f64"], first["logit_f64"], first["ball_midpoint"],
                                                   first["ball_radius"], first["lo"], first["hi"], first["what"]))
    rec.update({"check": chk, "holds": bool(chk["holds"]), "defect": bool(chk["defect"]),
                "status": "DEFECT" if chk["defect"] else ("holds" if chk["holds"] else "does not hold"),
                "text": (("%d decision ball(s) disjoint from R4.3's interval, %d excluding zero on the other side%s"
                          % (chk["n_disjoint"], chk["n_wrong_side"], detail)) if chk["defect"] else
                         ("every decision ball excludes zero on the side of the double-precision decision and overlaps "
                          "R4.3's interval" if chk["holds"] else
                          "%d decision ball(s) contain zero%s" % (chk["n_contains_zero"], detail))),
                "ball": {"largest_logit_radius": stats["largest_logit_radius"],
                         "seconds_products": sum(l["seconds_product"] for l in stats["layers"]),
                         "seconds_activations": sum(l["seconds_activation"] for l in stats["layers"]),
                         "first_layer_sums_are_exact_balls": stats["layers"][0].get("sums_are_exact_balls")},
                "seconds": {"my_copy": t1 - t0, "interval": t2 - t1, "ball": t3 - t2}})
    return rec


def cmd_a4(args):
    import s5a_ball
    work = os.path.join(args.out, A4_DIR)
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, A4_RESULTS)
    universe = I.load_internal(args.out)
    order, sel = I.a4_selection(universe["sets"])
    by_id = dict((s["id"], s) for s in universe["sets"])
    res = {"plan": "PLAN_SESION_5.md section 1, A4", "order": order, "selection": sel, "items": {}, "done": False,
           "complete": False, "not_reached": [], "defect": None, "time_limit_min": float(args.time_limit_min or 0.0)}

    def save():
        res["written_utc"] = I.utc_now()
        res["counts"] = a4_counts(res)
        I.write_json(path, res)

    try:
        res["python_flint"] = dict(s5a_ball.load_flint())
        res["python_flint"]["tiny_self_test"] = s5a_ball.tiny_self_test()
    except s5a_ball.BallSetupError as exc:
        res["not_done_reason"] = "python-flint cannot be used: %s" % (exc,)
        save()
        print("RESULT: A4 NOT DONE: %s" % (res["not_done_reason"],))
        return EXIT_NOTHING
    import s3_common as C
    import s5a_radius as R
    backend, res["r43_backend"] = a4_backend()
    if res["r43_backend"].get("note"):
        log("A4: %s" % (res["r43_backend"]["note"],))
    if backend is None:
        res["not_done_reason"] = "no rigorous library for tanh could be used: R4.3's interval cannot be recomputed"
        save()
        print("RESULT: A4 NOT DONE: %s" % (res["not_done_reason"],))
        return EXIT_NOTHING
    res["done"] = True
    res["fingerprint"] = a4_fingerprint()
    ledger = open_ledger(args)
    install_sigterm()
    clock = C.Clock(float(args.time_limit_min or 0.0))
    # results of an earlier run of part A (plan section 7): adopted when the code, the plan and the weights are the same
    prior = os.path.join(args.prior_dir, A4_RESULTS) if (args.prior_dir and os.path.isdir(args.prior_dir)) else None
    adopted = {}
    if prior and os.path.isfile(prior):
        old = I.read_json(prior)
        if old.get("fingerprint") == res["fingerprint"]:
            adopted = dict((k, v) for k, v in (old.get("items") or {}).items() if v.get("status") in ("holds", "does not hold"))
        res["earlier_run"] = {"file": prior, "sha256": I.sha256_file(prior), "same_fingerprint": old.get("fingerprint") == res["fingerprint"],
                              "adopted": sorted(adopted)}
    nets, states = {}, {}
    paths = {"fast": (args.fast, I.FAST_SHA256), "accurate": (args.accurate, I.ACCURATE_SHA256)}
    cut = None
    for item in order:
        sid = item["id"]
        s = by_id[sid]
        if sid in adopted:
            rec = dict(adopted[sid])
            rec["adopted_from_an_earlier_run"] = True
            rec["passes_counted"] = 0
            res["items"][sid] = rec
            continue
        if cut is None:
            if stop_reason():
                cut = "stopped (%s)" % (stop_reason(),)
            elif clock.remaining_min() < A4_MIN_LEFT_TO_START_MIN:
                cut = "less than %g min were left of the step's time limit (%g min)" % (A4_MIN_LEFT_TO_START_MIN, clock.limit)
        if cut is not None:
            res["not_reached"].append(sid)
            res["items"][sid] = {"id": sid, "model": s["model"], "d": s["d"], "status": "not reached", "text": cut,
                                 "passes_counted": 0}
            continue
        key = s["model"]
        if key == "fast" and ledger.left("A4") < I.A4_PASSES_PER_SET:
            res["items"][sid] = {"id": sid, "model": key, "d": s["d"], "status": "not done", "passes_counted": 0,
                                 "text": "the ledger of part A has %d passes left for A4, a set needs %d (an earlier run "
                                         "used them)" % (ledger.left("A4"), I.A4_PASSES_PER_SET)}
            continue
        if key not in nets:
            wpath, wsha = paths[key]
            if not wpath or not os.path.isfile(wpath):
                raise Refused("the %s weight file is not given or not found (%r)" % (key, wpath))
            net = C.load_model(wpath, key, wsha)
            layers, lsha = s5a_ball.read_layers(wpath, expect_sha256=wsha)
            nets[key] = (net, layers)
            log("A4: %s weights loaded twice: my copy (model.py) and the ball layers (st_reader, %d layers, SHA-256 %s)"
                % (key, len(layers), lsha))
        sk = (s["d"], s["basis"])
        if sk not in states:
            states[sk] = R.CodeState(s["d"], s["basis"])
        count = (lambda: ledger.start("A4", 1)) if key == "fast" else (lambda: ledger.apart("A4", 1))
        t0 = time.time()
        try:
            rec = a4_one(s, nets[key][0], nets[key][1], states[sk], backend, count)
        except (A4Defect, R.RadiusDefect) as exc:
            rec = {"id": sid, "model": key, "d": s["d"], "status": "DEFECT", "defect": True, "holds": False,
                   "text": "%s: %s" % (type(exc).__name__, exc)}
        except s5a_ball.BallDefect as exc:
            # the ball arithmetic contradicted itself: not one of the plan's defects, and nothing can be said with
            # it: this set is 'not done' and no set after it is started
            rec = {"id": sid, "model": key, "d": s["d"], "status": "not done", "defect": False, "holds": False,
                   "text": "the ball arithmetic contradicted itself (%s): A4 stops here" % (exc,)}
            cut = "the ball arithmetic contradicted itself at %s: no later set was started" % (sid,)
        rec.update({"group": item["group"], "position": item["position"]})
        res["items"][sid] = rec
        log("A4 %2d/%d %s (%s): %s%s; %.1f s" % (item["position"] + 1, len(order), sid, item["group"], rec["status"],
                                                 "" if not rec.get("check") else
                                                 "; largest ball radius %.3g, largest |midpoint - f64| %.3g, smallest "
                                                 "|midpoint| %.6g" % (rec["check"]["largest_radius"],
                                                                      rec["check"]["largest_abs_midpoint_minus_f64"],
                                                                      rec["check"]["smallest_abs_midpoint"]),
                                                 time.time() - t0))
        save()
        if rec.get("defect"):
            res["defect"] = "%s: %s" % (sid, rec["text"])
            res["cut"] = "stopped by a defect"
            save()
            I.write_json(os.path.join(work, "DEFECT_a4.json"), {"defect": res["defect"], "item": rec})
            print("RESULT: DEFECT: A4: %s" % (res["defect"],))
            return EXIT_DEFECT
    res["cut"] = cut
    res["ledger"] = ledger.info()
    res["complete"] = all(v["status"] in ("holds", "does not hold") for v in res["items"].values()) and len(res["items"]) == len(order)
    save()
    c = res["counts"]
    print("RESULT: A4 %s: holds %d, does not hold %d, not reached %d, not done %d, adopted from an earlier run %d (of %d "
          "sets); passes: Fast %d in the ledger (%d left for A4), Accurate %d apart"
          % ("ended" if res["complete"] else "NOT FINISHED", c["holds"], c["does not hold"], c["not reached"], c["not done"],
             c["adopted"], len(order), res["ledger"]["fast_this_run"]["A4"], res["ledger"]["left"]["A4"],
             res["ledger"]["accurate_apart_this_run"]["A4"]))
    return EXIT_OK if res["complete"] else EXIT_NOT_FINISHED


def a4_counts(res):
    out = {"holds": 0, "does not hold": 0, "not reached": 0, "not done": 0, "DEFECT": 0, "adopted": 0}
    for v in (res.get("items") or {}).values():
        out[v.get("status")] = out.get(v.get("status"), 0) + 1
        out["adopted"] += 1 if v.get("adopted_from_an_earlier_run") else 0
    for model in ("fast", "accurate"):
        out[model] = dict((k, sum(1 for v in (res.get("items") or {}).values() if v.get("model") == model and v.get("status") == k))
                          for k in ("holds", "does not hold", "not reached", "not done", "DEFECT"))
    return out


# ----------------------------------------------------------------------------
# A5, the summary
# ----------------------------------------------------------------------------

def _level2_precheck():
    for name in ("gmpy2", "mpmath"):
        try:
            __import__(name)
        except Exception as exc:
            return "%s is not importable (%s): level 2 of the script cannot run" % (name, type(exc).__name__)
    return None


def cmd_a5(args):
    import s5a_deposit as D
    I.load_internal(args.out)
    ledger = open_ledger(args)
    install_sigterm()
    code, res = D.run_a5(args.out, args.release_dir, args.fast, args.accurate, float(args.time_limit_min or 0.0), ledger,
                         log=log, precheck=_level2_precheck)
    for name in res["order"]:
        c = res["calls"].get(name) or {}
        print("A5 %s: %s -- %s" % (name, c.get("status"), c.get("text")))
        for ln in (c.get("fail_lines") or [])[:10]:
            print("    %s" % (ln,))
    if code == 5:
        I.write_json(os.path.join(args.out, D.A5_DIR, "DEFECT_a5.json"), {"defect": res["defect"]})
        print("RESULT: DEFECT: A5: %s" % (res["defect"],))
        return EXIT_DEFECT
    print("RESULT: A5 %s; passes: Fast %d in the ledger, Accurate %d apart"
          % ("ended" if code == 0 else "NOT FINISHED (a level is 'not done')", ledger.info()["fast_this_run"]["A5"],
             ledger.info()["accurate_apart_this_run"]["A5"]))
    return EXIT_OK if code == 0 else EXIT_NOT_FINISHED


def cmd_summarize(args):
    import s5a_summary as SUM
    code, _S = SUM.summarize(args.out, args)
    return code


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

COMMANDS = ("declaration", "probe", "check-inputs", "a1", "a2a3", "a4", "a5", "summarize")


def build_parser():
    ap = argparse.ArgumentParser(description="Session 5, part A, of Idea A (PLAN_SESION_5.md section 1).")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--out", default=None, help="the output folder of part A (all steps but 'declaration')")
    ap.add_argument("--file", default=None, help="declaration: SESSION5A_EARLIER_RUNS.txt")
    ap.add_argument("--plan", default=None, help="PLAN_SESION_5.md (check-inputs)")
    ap.add_argument("--rules", default=None, help="REGLAS_DE_PARADA.md (check-inputs: its SHA-256 is recorded)")
    ap.add_argument("--inputs-dir", default=None, help="session5_inputs/ of the code dataset (check-inputs)")
    ap.add_argument("--release-dir", default=None, help="release_candidate/ of the code dataset (check-inputs, a5)")
    ap.add_argument("--release-manifest", default=None, help="RELEASE_CANDIDATE.sha256 (check-inputs)")
    ap.add_argument("--prior-dir", default=None, help="optional: session5a_prior/ (the ledger and the results of the "
                                                      "last earlier run of part A)")
    ap.add_argument("--earlier-runs", type=int, default=0, help="the number of earlier runs of part A declared")
    ap.add_argument("--fast", default=None, help="the Fast .safetensors file")
    ap.add_argument("--accurate", default=None, help="the Accurate .safetensors file")
    ap.add_argument("--time-limit-min", type=float, default=0.0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--restart", action="store_true", help="a1: make every call again")
    # summarize
    ap.add_argument("--status", default="")
    ap.add_argument("--reason", default="")
    ap.add_argument("--rules-sha", default="")
    ap.add_argument("--plan-sha", default="")
    ap.add_argument("--code-hash", default="")
    ap.add_argument("--steps-tsv", default=None)
    ap.add_argument("--flags", default=None)
    ap.add_argument("--minutes", default="")
    ap.add_argument("--declared", default="")
    ap.add_argument("--stop-code", default="", help="summarize: the exit code the run script stops with (10, 13), empty "
                                                    "when the steps ended")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "declaration":
        return cmd_declaration(args)
    if not args.out:
        print("REFUSED: --out is needed")
        return EXIT_USAGE
    os.makedirs(args.out, exist_ok=True)
    table = {"probe": cmd_probe, "check-inputs": cmd_check_inputs, "a1": cmd_a1, "a2a3": cmd_a2a3, "a4": cmd_a4,
             "a5": cmd_a5, "summarize": cmd_summarize}
    try:
        return table[args.command](args)
    except (Refused, I.InputError) as exc:
        log("REFUSED: %s" % (exc,))
        print("RESULT: REFUSED: %s" % (exc,))
        return EXIT_USAGE
    except BudgetRefused as exc:
        log("BUDGET GUARD: %s" % (exc,))
        print("RESULT: BUDGET GUARD OF PART A: %s" % (exc,))
        return EXIT_ERROR
    except AssertionError as exc:
        traceback.print_exc()
        if "BUDGET GUARD" in str(exc):
            print("RESULT: BUDGET GUARD OF RULE 3: %s" % (exc,))
        return EXIT_ERROR
    except Exception as exc:
        # a stop raised by a module of sessions 3-4 (s3_common.Stop, InputError, CertificateDefect), without importing
        # those modules where they are not needed
        name = type(exc).__name__
        if name == "Stop":
            print("RESULT: NOT FINISHED: %s" % (getattr(exc, "reason", exc),))
            return EXIT_NOT_FINISHED
        if name == "InputError":
            print("RESULT: REFUSED: %s" % (exc,))
            return EXIT_USAGE
        if name == "CertificateDefect":
            print("RESULT: DEFECT: %s" % (exc,))
            return EXIT_DEFECT
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
