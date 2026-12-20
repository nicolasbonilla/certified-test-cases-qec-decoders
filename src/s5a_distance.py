#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s5a_distance.py -- A1 of PLAN_SESION_5.md (section 1): the fault distance of the circuits, and the runner that
gives a command its own process with a wall-clock limit (used by A1 and, without the memory limit, by A5).

For d = 9, 11, 13, both bases, p = 0.006, T = d, from the models that the candidates index (circuit.py):
  item 1  circuit.dem_for_matching(c).shortest_graphlike_error(ignore_ungraphlike_errors=False)
              the number of edges of the matcher's model in its shortest logical error (also at d = 17 and 21)
          circuit.dem_plain(c).shortest_graphlike_error(ignore_ungraphlike_errors=True)
              mechanisms with at most two detectors: an upper bound on item 3
  item 2  c.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above=4,
              dont_explore_edges_with_degree_above=4, dont_explore_edges_increasing_symptom_degree=False)
              on the circuit c: a heuristic upper bound; its explained errors are mapped to mechanisms of the
              undecomposed model by their symptoms; a call that raises is "not decided"
  item 3  c.flattened().shortest_error_sat_problem() on the circuit c with its repeat block written out, solved
              with RC2 of python-sat: the exact minimum (plan, section 9, fourth entry of 2026-11-21: Stim 1.16.0
              offers this call on the circuit, not on the model; Stim builds the undecomposed model itself, and
              without a repeat block that model lists its errors as circuit.dem_plain(c) does; the soft clauses are
              matched to the mechanisms of circuit.dem_plain(c) by their count and by the check of every solution;
              if Stim offers the call on neither object, item 3 is "not decided")
EVERY call runs in its own process (this file, command 'worker').  The worker sets its own limit of 12 GB on its
address space (resource.RLIMIT_AS) before it imports anything heavy, and the parent kills its process group at the
wall-clock limit, counted from the start of the process (so the circuit, the model and the SAT problem are built
inside the limit): item 2, 8 minutes per basis and distance; item 3, 40 minutes per basis at d = 9 and 25 at d = 11
and 13 (the plan's numbers).  Item 1 is short; its calls get their own processes too and share ITEM1_TOTAL_MIN
minutes at d = 9, 11 and 13 (8 + 6 x 8 + 2 x 40 + 4 x 25 = 236 of the step's 240 minutes); its calls at d = 17 and 21
are made AFTER item 3, with what is left of the step (plan section 1, "Precisions of part A").  An "exact minimum"
that exceeds a checked upper bound is withdrawn and reported as "not decided" (the same paragraph).  A killed call, a
call that raises, and a solution that does not pass its check are "not decided".

THE CHECK OF A SOLUTION (plan: "by adding the symptoms of its mechanisms (zero syndrome, observable flipped)"):
xor_check() adds the symptoms (detectors and observables, modulo 2) of the listed mechanisms; the solution passes
when no detector is left and observable 0 is.  For items 2 and 3 every element must also be a mechanism of the
undecomposed model (found by its symptom) and no mechanism may appear twice.

HOW THE SAT SOLUTION IS READ.  Stim writes the problem in the old WDIMACS format ('p wcnf <variables> <clauses>
<top>', then '<weight> <literals> 0' per clause; weight = top marks a hard clause).  Its soft clauses are the unit
clauses '1 -v 0', one per error instruction of the flattened model with a non-zero probability, IN THE ORDER OF
THE INSTRUCTIONS (read in Stim's source, src/stim/search/sat/wcnf.cc, from memory; NOT verified here: no Stim on
the laptop).  The k-th soft clause is therefore taken as the k-th mechanism of circuit.mechanisms_from_dem.  If
that reading were wrong, the check of the solution fails and the call is "not decided"; the self-checks at d = 3
(tests/test_session5a.py) compare the result with a search of all sets of one and two mechanisms.
The text is parsed here (parse_wdimacs, standard library) and given to python-sat clause by clause, so that the
result does not depend on which WCNF dialects python-sat's own reader accepts.

Nothing from NVIDIA is imported.  Importing this module needs the standard library only.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

# ---- PLAN_SESION_5.md section 1, A1 ---------------------------------------------------------------------------
P_REF = 0.006
DISTANCES = (9, 11, 13)
GRAPHLIKE_ONLY_DISTANCES = (17, 21)
BASES = ("X", "Z")
MEMORY_LIMIT_BYTES = 12 * 2 ** 30
ITEM2_LIMIT_MIN = 8
ITEM3_LIMIT_MIN = {9: 40, 11: 25, 13: 25}
SEARCH_KWARGS = {"dont_explore_detection_event_sets_with_size_above": 4,
                 "dont_explore_edges_with_degree_above": 4,
                 "dont_explore_edges_increasing_symptom_degree": False}
# ---- implementation choices (not in the plan) ---------------------------------------------------------------------
ITEM1_TOTAL_MIN = 8                      # the calls of item 1 at d = 9, 11, 13 together (plan, "Precisions of part A")
LATE_CALL_MIN_WITHOUT_A_STEP_LIMIT = 30  # a call at d = 17 or 21 when no step limit is given (never on Kaggle)
ITEM1_CALL_MAX_MIN = 3                   # one call of item 1 at most
STEP_RESERVE_S = 30.0                    # a call is never given time past the step's own limit minus this
# "solved with RC2 of python-sat": RC2 as it is built without options (solver Glucose 3, no core minimisation, no
# core exhaustion, no trimming).  The values are written out so that the report records them.
RC2_OPTIONS = {"solver": "g3", "adapt": False, "exhaust": False, "incr": False, "minz": False, "trim": 0,
               "verbose": 0}
WORKER_OK, WORKER_ERROR, WORKER_NO_LIMIT, WORKER_MEMORY = 0, 96, 97, 98
RESULTS_NAME = "a1_results.json"
A1_DIR = "a1"
_CURRENT = {"proc": None, "stop": None}


# ----------------------------------------------------------------------------
# one command in its own process, with a wall-clock limit
# ----------------------------------------------------------------------------

def _kill_group(proc):
    """SIGKILL to the process group of proc (it was started in its own session), then to proc itself."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def stop_current(reason="signal"):
    """For a signal handler of the driver: kills the process that run_limited is waiting for and records why."""
    _CURRENT["stop"] = str(reason)
    proc = _CURRENT.get("proc")
    if proc is not None and proc.poll() is None:
        _kill_group(proc)


def stop_requested():
    return _CURRENT["stop"]


def run_limited(cmd, wall_s, log_path=None, cwd=None, env=None):
    """Runs cmd (a list) in its own session, its output appended to log_path, and kills its whole process group
    when wall_s seconds have passed.  Returns {'returncode', 'timed_out', 'seconds', 'signal', 'max_rss_kb_of_children',
    'stopped_by'}: returncode is None when the command could not be started (then 'error' says why); 'signal' is the
    signal number when the process was ended by one; 'max_rss_kb_of_children' is the largest resident memory of any
    child of this process so far (ru_maxrss, kB on Linux; information)."""
    t0 = time.time()
    out = {"returncode": None, "timed_out": False, "seconds": 0.0, "signal": None, "max_rss_kb_of_children": None,
           "stopped_by": None, "wall_limit_s": float(wall_s)}
    logf = None
    try:
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            logf = open(log_path, "ab")
        try:
            proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=logf if logf is not None else subprocess.DEVNULL,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            out["error"] = "%s: %s" % (type(exc).__name__, exc)
            return out
        _CURRENT["proc"] = proc
        try:
            rc = proc.wait(timeout=max(0.0, float(wall_s)))
        except subprocess.TimeoutExpired:
            out["timed_out"] = True
            _kill_group(proc)
            rc = proc.wait()
        finally:
            _CURRENT["proc"] = None
        if _CURRENT["stop"] is not None and not out["timed_out"]:
            out["stopped_by"] = _CURRENT["stop"]
        out["returncode"] = int(rc)
        if rc < 0:
            out["signal"] = int(-rc)
    finally:
        if logf is not None:
            logf.close()
        out["seconds"] = time.time() - t0
        try:
            import resource
            out["max_rss_kb_of_children"] = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        except Exception:
            pass
    return out


def set_memory_limit(n_bytes):
    """Limits the address space of THIS process to n_bytes (resource.RLIMIT_AS; an allocation beyond it fails, which
    Python shows as MemoryError and a C library as an abort).  Returns (soft, hard) as read back.  Raises when the
    limit cannot be set or is not the one asked for (the worker then refuses to work: exit code WORKER_NO_LIMIT)."""
    import resource
    n = int(n_bytes)
    _soft0, hard0 = resource.getrlimit(resource.RLIMIT_AS)
    limit = n if hard0 == resource.RLIM_INFINITY else min(n, int(hard0))
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft != limit or soft > n:
        raise RuntimeError("the memory limit read back is %r, %r was asked for" % (soft, limit))
    return int(soft), int(hard)


# ----------------------------------------------------------------------------
# pure helpers (standard library): the check of a solution, the WDIMACS text
# ----------------------------------------------------------------------------

def xor_check(symptoms):
    """symptoms: [(detectors, observables)] of the elements of a solution.  Adds them modulo 2.  'ok' when no
    detector is left (zero syndrome) and exactly observable 0 is (the observable is flipped)."""
    odd_d, odd_o = set(), set()
    n = 0
    for dets, obs in symptoms:
        n += 1
        for k in dets:
            odd_d ^= {int(k)}
        for k in obs:
            odd_o ^= {int(k)}
    return {"elements": n, "zero_syndrome": not odd_d, "observable_flipped": odd_o == {0},
            "ok": bool(n > 0 and not odd_d and odd_o == {0}), "detectors_left": sorted(odd_d)[:10],
            "n_detectors_left": len(odd_d), "observables_left": sorted(odd_o)}


def parse_wdimacs(text):
    """The old WDIMACS format: 'p wcnf <variables> <clauses> <top>', then one clause per line, '<weight> <literals>
    0'; lines starting with 'c' are comments.  Returns {'n_vars', 'n_clauses', 'top', 'hard': [clause], 'soft':
    [(weight, clause)]} with the clauses in the order of the text.  ValueError on anything else (a clause count
    that differs, a literal beyond the variables, a weight that is not a positive whole number, a missing 0)."""
    def whole(token, ln):
        """A weight written as a whole number ('1') or as a float with a whole value ('1.0', '1e+00')."""
        try:
            return int(token)
        except ValueError:
            v = float(token)
            if v != int(v):
                raise ValueError("line %d: the weight %r is not a whole number" % (ln, token))
            return int(v)

    n_vars = n_clauses = top = None
    hard, soft = [], []
    for ln, line in enumerate(str(text).splitlines(), 1):
        s = line.strip()
        if not s or s[0] == "c":
            continue
        if s[0] == "p":
            parts = s.split()
            if n_vars is not None or len(parts) != 5 or parts[1] != "wcnf":
                raise ValueError("line %d: not the one header 'p wcnf <variables> <clauses> <top>': %r" % (ln, s[:80]))
            n_vars, n_clauses, top = int(parts[2]), int(parts[3]), whole(parts[4], ln)
            if n_vars < 1 or n_clauses < 1 or top < 1:
                raise ValueError("line %d: header with a non-positive number: %r" % (ln, s))
            continue
        if n_vars is None:
            raise ValueError("line %d: a clause before the header" % (ln,))
        parts = s.split()
        if len(parts) < 3 or parts[-1] != "0":
            raise ValueError("line %d: a clause must be '<weight> <literals> 0': %r" % (ln, s[:80]))
        w = whole(parts[0], ln)
        lits = [int(v) for v in parts[1:-1]]
        if w < 1 or w > top or any(v == 0 or abs(v) > n_vars for v in lits):
            raise ValueError("line %d: weight or literal out of range: %r" % (ln, s[:80]))
        if w == top:
            hard.append(lits)
        else:
            soft.append((w, lits))
    if n_vars is None:
        raise ValueError("no header 'p wcnf ...'")
    if len(hard) + len(soft) != n_clauses:
        raise ValueError("the header announces %d clauses, the text holds %d" % (n_clauses, len(hard) + len(soft)))
    return {"n_vars": n_vars, "n_clauses": n_clauses, "top": top, "hard": hard, "soft": soft}


def soft_structure(parsed, n_mechanisms):
    """(ok, reason): the soft clauses are n_mechanisms unit clauses of weight 1 with a negative literal, on distinct
    variables (what the reading of the module docstring needs)."""
    soft = parsed["soft"]
    if len(soft) != int(n_mechanisms):
        return False, "%d soft clauses, %d mechanisms" % (len(soft), int(n_mechanisms))
    if any(w != 1 or len(cl) != 1 or cl[0] >= 0 for w, cl in soft):
        return False, "a soft clause is not '1 -v 0'"
    if len(set(-cl[0] for _w, cl in soft)) != len(soft):
        return False, "two soft clauses share a variable"
    return True, None


def lightest_logical_error_up_to_two(keys):
    """keys: [(detectors, observables)] of the mechanisms of an undecomposed model with one observable.  Returns 1
    if one mechanism alone is an undetectable logical error, 2 if two are (same detectors, different parity of
    observable 0), else None (every undetectable logical error has at least three mechanisms).  For the self-checks."""
    seen = {}
    best = None
    for dets, obs in keys:
        par = sum(1 for o in obs if int(o) == 0) & 1
        d = tuple(sorted(int(k) for k in dets))
        if not d and par:
            return 1
        if d in seen and seen[d] != par:
            best = 2
        seen.setdefault(d, par)
    return best


# ----------------------------------------------------------------------------
# the worker: one call of Stim or of the solver (runs in its own process)
# ----------------------------------------------------------------------------

def _components(dem):
    """[(detectors, observables)] of every component (the parts between '^' separators) of every error instruction
    of a detector error model, in order.  An instruction without separators gives one component."""
    out = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets, obs = set(), set()
        for t in inst.targets_copy():
            if t.is_separator():
                out.append((tuple(sorted(dets)), tuple(sorted(obs))))
                dets, obs = set(), set()
            elif t.is_relative_detector_id():
                dets ^= {int(t.val)}
            elif t.is_logical_observable_id():
                obs ^= {int(t.val)}
            else:
                raise AssertionError("unexpected target %r in %r" % (t, inst))
        out.append((tuple(sorted(dets)), tuple(sorted(obs))))
    return out


def _mechanism_table(circuit_mod, c):
    dem_p = circuit_mod.dem_plain(c)
    mechs = circuit_mod.mechanisms_from_dem(dem_p)
    mechs.assert_unique()
    return dem_p, mechs, dict((mechs.key(i), i) for i in range(mechs.n))


def _map_solution(keys, index):
    """keys of a solution -> (mechanism indices or None, problems)."""
    idx = [index.get((tuple(sorted(int(a) for a in k[0])), tuple(sorted(int(b) for b in k[1])))) for k in keys]
    problems = []
    n_unmapped = sum(1 for i in idx if i is None)
    if n_unmapped:
        problems.append("%d of its %d elements are not mechanisms of the undecomposed model" % (n_unmapped, len(idx)))
    found = [i for i in idx if i is not None]
    if len(set(found)) != len(found):
        problems.append("a mechanism appears twice")
    return idx, problems


def _solution_record(value, keys, idx, check, problems, extra=None):
    ok = bool(check["ok"] and not problems)
    rec = {"status": "decided" if ok else "not decided", "value": int(value) if ok else None,
           "value_before_the_check": int(value), "check": check,
           "solution": [{"mechanism": (None if i is None else int(i)), "detectors": [int(a) for a in k[0]],
                         "observables": [int(b) for b in k[1]]} for k, i in zip(keys, idx)]}
    if not ok:
        rec["reason"] = "the solution did not pass its check: %s" % ("; ".join(
            problems + ([] if check["ok"] else ["its symptoms do not add up to a zero syndrome with the observable "
                                                "flipped (%d detectors left, observables left %r)"
                                                % (check["n_detectors_left"], check["observables_left"])])),)
    if extra:
        rec.update(extra)
    return rec


def graphlike_matcher(circuit_mod, c):
    """Item 1, first call: the matcher's model."""
    t0 = time.time()
    dem_m = circuit_mod.dem_for_matching(c)
    err = dem_m.shortest_graphlike_error(ignore_ungraphlike_errors=False)
    comps = _components(err)
    check = xor_check(comps)
    ok = bool(check["ok"])
    rec = {"status": "decided" if ok else "not decided", "value": len(comps) if ok else None,
           "value_before_the_check": len(comps), "check": check,
           "error_instructions_returned": sum(1 for i in err.flattened() if i.type == "error"),
           "solution": [{"detectors": list(k[0]), "observables": list(k[1])} for k in comps],
           "seconds": time.time() - t0, "call": "circuit.dem_for_matching(c).shortest_graphlike_error("
                                                "ignore_ungraphlike_errors=False)"}
    if not ok:
        rec["reason"] = "the edges returned do not add up to a zero syndrome with the observable flipped"
    return rec


def graphlike_plain(circuit_mod, c, table=None):
    """Item 1, second call: the undecomposed model, mechanisms with at most two detectors."""
    t0 = time.time()
    dem_p, _mechs, index = table or _mechanism_table(circuit_mod, c)
    err = dem_p.shortest_graphlike_error(ignore_ungraphlike_errors=True)
    keys = _components(err)
    idx, problems = _map_solution(keys, index)
    if any(len(k[0]) > 2 for k in keys):
        problems.append("an element has more than two detectors")
    return _solution_record(len(keys), keys, idx, xor_check(keys), problems,
                            {"seconds": time.time() - t0, "call": "circuit.dem_plain(c).shortest_graphlike_error("
                                                                  "ignore_ungraphlike_errors=True)"})


def heuristic_search(circuit_mod, c, table=None):
    """Item 2: Stim's heuristic search on the circuit; the explained errors mapped to mechanisms by their symptoms."""
    t0 = time.time()
    _dem_p, _mechs, index = table or _mechanism_table(circuit_mod, c)
    t1 = time.time()
    errs = c.search_for_undetectable_logical_errors(**SEARCH_KWARGS)
    t2 = time.time()
    keys = []
    for ex in errs:
        dets, obs = set(), set()
        for term in ex.dem_error_terms:
            t = term.dem_target
            if t.is_relative_detector_id():
                dets ^= {int(t.val)}
            elif t.is_logical_observable_id():
                obs ^= {int(t.val)}
            else:
                raise AssertionError("unexpected explained term %r" % (t,))
        keys.append((tuple(sorted(dets)), tuple(sorted(obs))))
    idx, problems = _map_solution(keys, index)
    return _solution_record(len(keys), keys, idx, xor_check(keys), problems,
                            {"seconds": time.time() - t0, "seconds_of_the_search": t2 - t1,
                             "call": "c.search_for_undetectable_logical_errors(%s)" % (
                                 ", ".join("%s=%r" % kv for kv in sorted(SEARCH_KWARGS.items())),)})


def sat_problem_text(c, dem_p):
    """Stim's MaxSAT problem of the shortest undetectable logical error, and the call that gave it.  Stim 1.16.0
    offers it on the circuit (it builds the undecomposed model itself); a Stim that offers it on the model is used
    the same way.  Returns (None, None) when Stim offers the call on neither object (first failed push of part A,
    2026-11-21: 'DetectorErrorModel' object has no attribute 'shortest_error_sat_problem')."""
    if hasattr(c, "shortest_error_sat_problem"):
        # the repeat block written out first: Stim folds loops when it builds the model for this call, and a folded
        # model lists the errors of the repeated rounds otherwise than circuit.dem_plain(c) (flatten_loops=True) does
        flat = c.flattened() if hasattr(c, "flattened") else c
        return flat.shortest_error_sat_problem(), ("c.flattened().shortest_error_sat_problem()"
                                                   if flat is not c else "c.shortest_error_sat_problem()")
    if hasattr(dem_p, "shortest_error_sat_problem"):
        return dem_p.shortest_error_sat_problem(), "circuit.dem_plain(c).shortest_error_sat_problem()"
    return None, None


def sat_minimum(circuit_mod, c, table=None, rc2_options=None, progress=None):
    """Item 3: the exact minimum number of mechanisms, by Stim's MaxSAT problem and RC2."""
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF
    say = progress or (lambda _t: None)
    opts = dict(RC2_OPTIONS if rc2_options is None else rc2_options)
    t0 = time.time()
    dem_p, mechs, _index = table or _mechanism_table(circuit_mod, c)
    text, sat_call = sat_problem_text(c, dem_p)
    if text is None:
        return {"status": "not decided", "value": None, "seconds": time.time() - t0,
                "reason": "this Stim offers shortest_error_sat_problem neither on the circuit nor on the model"}
    t1 = time.time()
    parsed = parse_wdimacs(text)
    del text
    info = {"variables": parsed["n_vars"], "clauses": parsed["n_clauses"], "hard_clauses": len(parsed["hard"]),
            "soft_clauses": len(parsed["soft"]), "top": parsed["top"], "mechanisms": int(mechs.n),
            "soft_variables_are_1_to_n": [-cl[0] for _w, cl in parsed["soft"] if len(cl) == 1]
            == list(range(1, len(parsed["soft"]) + 1))}
    say("the MaxSAT problem: %(variables)d variables, %(hard_clauses)d hard and %(soft_clauses)d soft clauses" % info)
    structure_ok, why = soft_structure(parsed, mechs.n)
    wcnf = WCNF()
    for cl in parsed["hard"]:
        wcnf.append(cl)
    for w, cl in parsed["soft"]:
        wcnf.append(cl, weight=w)
    t2 = time.time()
    rc2 = RC2(wcnf, **opts)
    try:
        model = rc2.compute()
        cost = None if model is None else int(rc2.cost)
    finally:
        try:
            rc2.delete()
        except Exception:
            pass
    t3 = time.time()
    extra = {"seconds": t3 - t0, "seconds_stim_problem": t1 - t0, "seconds_parse_and_load": t2 - t1,
             "seconds_rc2": t3 - t2, "problem": info, "rc2_options": opts,
             "call": "%s, then pysat.examples.rc2.RC2(...).compute()" % (sat_call,)}
    if model is None:
        rec = {"status": "not decided", "value": None, "reason": "RC2 says the hard clauses cannot be satisfied: the "
                                                                "model would have no undetectable logical error"}
        rec.update(extra)
        return rec
    if not structure_ok:
        rec = {"status": "not decided", "value": None, "value_before_the_check": cost,
               "reason": "RC2 found cost %d, but the solution cannot be read as mechanisms (%s): it is not checked, so "
                         "it is not a result" % (cost, why)}
        rec.update(extra)
        return rec
    true_vars = set(int(v) for v in model if int(v) > 0)
    chosen = [k for k, (_w, cl) in enumerate(parsed["soft"]) if -cl[0] in true_vars]
    keys = [mechs.key(i) for i in chosen]
    problems = []
    if len(chosen) != cost:
        problems.append("RC2's cost is %d but %d soft clauses are falsified by its model" % (cost, len(chosen)))
    return _solution_record(cost, keys, chosen, xor_check(keys), problems, extra)


def _worker(task, out_path, mem_bytes):
    """One task in this process.  Writes its result (JSON, atomically) and returns the exit code."""
    t0 = time.time()
    res = {"task": task, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "status": "not decided",
           "pid": os.getpid()}

    def write():
        res["seconds_of_the_process"] = time.time() - t0
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, out_path)

    def say(text):
        sys.stdout.write("[worker %s +%7.1fs] %s\n" % (time.strftime("%H:%M:%SZ", time.gmtime()), time.time() - t0, text))
        sys.stdout.flush()

    kind = task.get("kind")
    if int(mem_bytes) > 0:
        try:
            res["memory_limit_bytes"] = set_memory_limit(mem_bytes)[0]
        except Exception as exc:
            res["reason"] = "the memory limit could not be set (%s: %s): the call was not made" % (type(exc).__name__, exc)
            write()
            return WORKER_NO_LIMIT
    else:
        res["memory_limit_bytes"] = None
    say("task %s; memory limit %s bytes" % (json.dumps(task, sort_keys=True), res["memory_limit_bytes"]))
    try:
        if kind == "sleep":                               # self-checks of the limits
            time.sleep(float(task["seconds"]))
            res.update({"status": "decided", "value": float(task["seconds"])})
        elif kind == "allocate":                          # self-checks of the limits
            block = bytearray(int(task["bytes"]))
            block[0] = 1
            block[-1] = 1
            res.update({"status": "decided", "value": len(block)})
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            import stim
            import circuit as circuit_mod
            res["versions"] = {"stim": str(stim.__version__), "python": sys.version.split()[0]}
            d, basis = int(task["d"]), str(task["basis"])
            c = circuit_mod.build_circuit(d, d, basis, p=P_REF)
            res["circuit"] = {"d": d, "T": d, "basis": basis, "p": P_REF, "detectors": int(c.num_detectors)}
            say("circuit built (%d detectors)" % (c.num_detectors,))
            if kind == "graphlike":
                parts = {}
                for name, fn in (("matcher_model", graphlike_matcher), ("plain_model", graphlike_plain)):
                    if name == "plain_model" and not task.get("with_plain"):
                        continue
                    try:
                        parts[name] = fn(circuit_mod, c)
                    except MemoryError:
                        raise
                    except Exception as exc:
                        parts[name] = {"status": "not decided", "value": None,
                                       "reason": "the call raised %s: %s" % (type(exc).__name__, str(exc)[:600])}
                    say("%s: %s, value %s" % (name, parts[name]["status"], parts[name].get("value")))
                res.update({"status": "decided", "parts": parts})
            elif kind in ("heuristic", "sat"):
                table = _mechanism_table(circuit_mod, c)
                res["circuit"]["mechanisms"] = int(table[1].n)
                say("undecomposed model: %d mechanisms" % (table[1].n,))
                if kind == "sat":
                    import pysat
                    res["versions"]["python-sat"] = str(getattr(pysat, "__version__", "unknown"))
                try:
                    part = heuristic_search(circuit_mod, c, table) if kind == "heuristic" else \
                        sat_minimum(circuit_mod, c, table, progress=say)
                except MemoryError:
                    raise
                except Exception as exc:
                    part = {"status": "not decided", "value": None,
                            "reason": "the call raised %s: %s" % (type(exc).__name__, str(exc)[:600])}
                res.update(part)
                say("%s: %s, value %s" % (kind, res["status"], res.get("value")))
            else:
                raise ValueError("unknown task kind %r" % (kind,))
    except MemoryError:
        res.update({"status": "not decided", "value": None,
                    "reason": "stopped at its memory limit of %s bytes (MemoryError)" % (res["memory_limit_bytes"],)})
        write()
        return WORKER_MEMORY
    except Exception as exc:
        import traceback
        traceback.print_exc()
        res.update({"status": "not decided", "value": None,
                    "reason": "the worker failed: %s: %s" % (type(exc).__name__, str(exc)[:600])})
        write()
        return WORKER_ERROR
    write()
    return WORKER_OK


# ----------------------------------------------------------------------------
# the driver of A1
# ----------------------------------------------------------------------------

def schedule():
    """The calls of A1 in the order they are made (plan section 1, A1 and "Precisions of part A"): item 1 at d = 9,
    11, 13 (both models; these calls share ITEM1_TOTAL_MIN minutes), then item 2, then item 3, each for d = 9, 11, 13
    and basis X then Z; LAST, item 1 at d = 17 and 21 (the matcher's model only; 'late': each gets what is left of the
    step).  'limit_min' is the plan's limit of the call (None for item 1)."""
    out = []
    for d in DISTANCES:
        for b in BASES:
            out.append({"name": "item1_d%d_%s" % (d, b), "item": 1, "limit_min": None, "late": False,
                        "task": {"kind": "graphlike", "d": d, "basis": b, "with_plain": True}})
    for d in DISTANCES:
        for b in BASES:
            out.append({"name": "item2_d%d_%s" % (d, b), "item": 2, "limit_min": ITEM2_LIMIT_MIN, "late": False,
                        "task": {"kind": "heuristic", "d": d, "basis": b}})
    for d in DISTANCES:
        for b in BASES:
            out.append({"name": "item3_d%d_%s" % (d, b), "item": 3, "limit_min": ITEM3_LIMIT_MIN[d], "late": False,
                        "task": {"kind": "sat", "d": d, "basis": b}})
    for d in GRAPHLIKE_ONLY_DISTANCES:
        for b in BASES:
            out.append({"name": "item1_d%d_%s" % (d, b), "item": 1, "limit_min": None, "late": True,
                        "task": {"kind": "graphlike", "d": d, "basis": b, "with_plain": False}})
    return out


def planned_minutes():
    """The largest time A1 can take before its last calls (item 1 at d = 17 and 21, which only use what is left of
    the step), with every other call at its limit (minutes)."""
    return ITEM1_TOTAL_MIN + sum(s["limit_min"] for s in schedule() if s["limit_min"] is not None)


def run_task(task, wall_s, work_dir, name, python=None, mem_bytes=MEMORY_LIMIT_BYTES):
    """One task in its own process.  Returns the record of the call: the worker's result when it wrote one, else
    'not decided' with the reason (killed at its limit, ended by a signal, ended without a result)."""
    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, name + ".json")
    log_path = os.path.join(work_dir, name + ".log")
    if os.path.isfile(out_path):
        os.replace(out_path, out_path + ".previous.%d" % (int(time.time()),))
    env = dict(os.environ)
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    cmd = [python or sys.executable, os.path.abspath(__file__), "worker", "--task", json.dumps(task, sort_keys=True),
           "--out", out_path, "--mem-bytes", str(int(mem_bytes))]
    run = run_limited(cmd, wall_s, log_path=log_path, env=env)
    rec = None
    if os.path.isfile(out_path) and not run["timed_out"]:
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            rec = None
    if rec is None:
        rec = {"task": task, "status": "not decided", "value": None}
        if run["timed_out"]:
            rec["reason"] = "killed at its limit of %.1f min" % (float(wall_s) / 60.0,)
        elif run.get("stopped_by"):
            rec["reason"] = "killed because the step was stopped (%s)" % (run["stopped_by"],)
        elif run["returncode"] is None:
            rec["reason"] = "the process could not be started (%s)" % (run.get("error"),)
        elif run["signal"] is not None:
            rec["reason"] = ("the process was ended by signal %d without a result (running into the memory limit of "
                             "%d bytes inside a compiled library is one cause; see %s)"
                             % (run["signal"], int(mem_bytes), os.path.basename(log_path)))
        else:
            rec["reason"] = "the process ended with exit code %s without a result (see %s)" % (
                run["returncode"], os.path.basename(log_path))
    elif run["returncode"] != WORKER_OK and rec.get("status") == "decided":
        rec.update({"status": "not decided", "reason": "the process ended with exit code %s after writing a result"
                                                       % (run["returncode"],)})
    rec["process"] = run
    rec["name"] = name
    return rec


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def summarise(calls):
    """The numbers of A1 per (d, basis) from the records of the calls ({name: record})."""
    rows = {}
    for d in DISTANCES + GRAPHLIKE_ONLY_DISTANCES:
        for b in BASES:
            g = calls.get("item1_d%d_%s" % (d, b)) or {}
            parts = g.get("parts") or {}
            row = {"d": d, "basis": b,
                   "matcher_model_edges": (parts.get("matcher_model") or {}).get("value"),
                   "matcher_model_status": (parts.get("matcher_model") or {}).get("status", g.get("status", "not run")),
                   "matcher_model_reason": (parts.get("matcher_model") or {}).get("reason", g.get("reason"))}
            if d in DISTANCES:
                h = calls.get("item2_d%d_%s" % (d, b)) or {}
                s = calls.get("item3_d%d_%s" % (d, b)) or {}
                pl = parts.get("plain_model") or {}
                row.update({"plain_model_graphlike_mechanisms": pl.get("value"),
                            "plain_model_graphlike_status": pl.get("status", g.get("status", "not run")),
                            "plain_model_graphlike_reason": pl.get("reason", g.get("reason")),
                            "heuristic_upper_bound": h.get("value"), "heuristic_status": h.get("status", "not run"),
                            "heuristic_reason": h.get("reason"),
                            "exact_minimum": s.get("value"), "exact_status": s.get("status", "not run"),
                            "exact_reason": s.get("reason"),
                            "exact_equals_d": (None if s.get("value") is None else bool(int(s["value"]) == d)),
                            "one_minimum_logical_error": (s.get("solution") if s.get("value") is not None else None),
                            "exact_seconds": s.get("seconds"), "exact_problem": s.get("problem")})
                bounds = [v for v in (row["plain_model_graphlike_mechanisms"], row["heuristic_upper_bound"]) if v is not None]
                row["smallest_upper_bound"] = min(bounds) if bounds else None
                # an exact minimum above an upper bound would be a contradiction between two checked solutions
                row["consistent"] = (None if row["exact_minimum"] is None or not bounds
                                     else bool(row["exact_minimum"] <= min(bounds)))
                if row["consistent"] is False:
                    # plan section 1, "Precisions of part A": an "exact minimum" that exceeds a checked upper bound
                    # is withdrawn and reported as "not decided"
                    row.update({"exact_minimum_withdrawn": row["exact_minimum"], "exact_minimum": None,
                                "exact_equals_d": None, "one_minimum_logical_error": None, "exact_status": "not decided",
                                "exact_reason": "withdrawn: RC2's value %d is above a checked upper bound (%d): it is "
                                                "not a minimum" % (row["exact_minimum"], min(bounds))})
            rows["d%d_%s" % (d, b)] = row
    return rows


def run_a1(out_dir, time_limit_min, python=None, restart=False, log=None):
    """All the calls of A1, one process each, inside time_limit_min minutes (the step's own limit as the run script
    passes it).  Writes <out>/a1/a1_results.json after every call.  Returns (exit code, results): 0 when every call
    was made (decided or not), 6 when the step was stopped or a call could not be started for lack of time."""
    say = log or (lambda t: sys.stdout.write(t + "\n"))
    work = os.path.join(out_dir, A1_DIR)
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, RESULTS_NAME)
    t0 = time.time()
    limit_s = 60.0 * float(time_limit_min) if float(time_limit_min or 0) > 0 else float("inf")
    calls = {}
    if os.path.isfile(path) and not restart:
        try:
            with open(path, "r", encoding="utf-8") as f:
                old = json.load(f)
            calls = dict((k, v) for k, v in (old.get("calls") or {}).items() if v.get("status") == "decided")
        except (OSError, ValueError):
            calls = {}
    kept = sorted(calls)
    item1_used = 0.0
    not_started = []
    res = {"plan": "PLAN_SESION_5.md section 1, A1", "p": P_REF, "memory_limit_bytes": MEMORY_LIMIT_BYTES,
           "limits_min": {"item1_all_calls": ITEM1_TOTAL_MIN, "item1_one_call": ITEM1_CALL_MAX_MIN,
                          "item2": ITEM2_LIMIT_MIN, "item3": dict(("d%d" % k, v) for k, v in ITEM3_LIMIT_MIN.items())},
           "planned_minutes_at_most": planned_minutes(), "search_kwargs": SEARCH_KWARGS, "rc2_options": RC2_OPTIONS,
           "calls_kept_from_an_earlier_start": kept, "time_limit_min": float(time_limit_min or 0)}

    def save(complete):
        res.update({"calls": calls, "summary": summarise(calls), "complete": bool(complete), "not_started": not_started,
                    "minutes": (time.time() - t0) / 60.0,
                    "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        _write(path, res)

    for s in schedule():
        name = s["name"]
        if name in calls:
            say("A1 %s: kept from an earlier start (%s)" % (name, calls[name].get("value")))
            continue
        if stop_requested():
            not_started.append({"name": name, "reason": "the step was stopped (%s)" % (stop_requested(),)})
            continue
        left_s = limit_s - (time.time() - t0) - STEP_RESERVE_S
        if s.get("late"):                              # d = 17, 21: what is left of the step
            want_s = left_s if left_s != float("inf") else 60.0 * LATE_CALL_MIN_WITHOUT_A_STEP_LIMIT
        elif s["item"] == 1:
            want_s = 60.0 * min(ITEM1_CALL_MAX_MIN, ITEM1_TOTAL_MIN - item1_used / 60.0)
        else:
            want_s = 60.0 * s["limit_min"]
        wall_s = min(want_s, left_s)
        if wall_s < 20.0:
            why = ("item 1's %d minutes are used" % (ITEM1_TOTAL_MIN,)) \
                if (s["item"] == 1 and not s.get("late") and want_s < 20.0) else \
                "the step's time limit leaves %.0f s" % (max(left_s, 0.0),)
            calls[name] = {"task": s["task"], "name": name, "status": "not decided", "value": None,
                           "reason": "not started: %s" % (why,)}
            not_started.append({"name": name, "reason": why})
            say("A1 %s: NOT STARTED (%s)" % (name, why))
            save(False)
            continue
        say("A1 %s: start (limit %.1f min%s)" % (name, wall_s / 60.0,
                                                  "" if wall_s >= want_s else ", cut by the step's limit"))
        rec = run_task(s["task"], wall_s, work, name, python=python)
        rec["limit_min_of_the_plan"] = s["limit_min"]
        rec["limit_min_used"] = wall_s / 60.0
        rec["limit_cut_by_the_step"] = bool(wall_s < want_s)
        if s["item"] == 1 and not s.get("late"):
            item1_used += float(rec["process"]["seconds"])
        calls[name] = rec
        say("A1 %s: %s%s after %.1f s" % (name, rec["status"],
                                           (", value %s" % (rec.get("value"),)) if rec.get("value") is not None else
                                           ("" if rec["status"] == "decided" else " (%s)" % (rec.get("reason"),)),
                                           rec["process"]["seconds"]))
        save(False)
    stopped = bool(stop_requested())
    complete = not stopped and not not_started
    res["stopped"] = stop_requested()
    save(complete)
    return (0 if complete else 6), res


def probe():
    """What A1 needs of Stim and python-sat, looked up without running anything long: versions, the presence of the
    three methods, and RC2 on a problem with a known answer (cost 2).  Returns a dict; 'ok_stim' and 'ok_sat' say
    whether items 1-2 and item 3 can run.  Nothing is raised."""
    out = {"ok_stim": False, "ok_sat": False}
    try:
        import stim
        out["stim"] = str(stim.__version__)
        need = {"DetectorErrorModel.shortest_graphlike_error": hasattr(stim.DetectorErrorModel, "shortest_graphlike_error"),
                "DetectorErrorModel.shortest_error_sat_problem": hasattr(stim.DetectorErrorModel, "shortest_error_sat_problem"),
                "Circuit.shortest_error_sat_problem": hasattr(stim.Circuit, "shortest_error_sat_problem"),
                "Circuit.search_for_undetectable_logical_errors": hasattr(stim.Circuit, "search_for_undetectable_logical_errors")}
        out["stim_methods"] = need
        out["ok_stim"] = bool(need["DetectorErrorModel.shortest_graphlike_error"]
                              and need["Circuit.search_for_undetectable_logical_errors"])
        out["ok_stim_sat_problem"] = bool(need["Circuit.shortest_error_sat_problem"]
                                          or need["DetectorErrorModel.shortest_error_sat_problem"])
        if out["ok_stim_sat_problem"]:
            # two mechanisms (D0; D0 L0): the shortest undetectable logical error has both
            tiny_c = stim.Circuit("X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
            tiny_d = tiny_c.detector_error_model()
            text, call = sat_problem_text(tiny_c, tiny_d)
            parsed = parse_wdimacs(text)
            n_tiny = sum(1 for inst in tiny_d.flattened() if inst.type == "error")
            out["tiny_problem"] = {"call": call, "variables": parsed["n_vars"], "hard": len(parsed["hard"]),
                                   "soft": len(parsed["soft"]), "mechanisms": n_tiny,
                                   "soft_structure": soft_structure(parsed, n_tiny)[0],
                                   "soft_variables": [-cl[0] for _w, cl in parsed["soft"] if len(cl) == 1]}
    except Exception as exc:
        out["stim_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:400])
    try:
        import pysat
        from pysat.examples.rc2 import RC2
        from pysat.formula import WCNF
        out["python-sat"] = str(getattr(pysat, "__version__", "unknown"))
        w = WCNF()
        for cl in ([1, 2], [2, 3], [1, 3]):                 # at least two of the three variables must be true
            w.append(cl)
        for v in (1, 2, 3):
            w.append([-v], weight=1)
        rc2 = RC2(w, **RC2_OPTIONS)
        try:
            model = rc2.compute()
            cost = None if model is None else int(rc2.cost)
        finally:
            rc2.delete()
        out["rc2_tiny_cost"] = cost
        out["ok_sat"] = bool(cost == 2 and model is not None and sum(1 for v in model if v > 0) == 2
                             and out.get("ok_stim_sat_problem"))
    except Exception as exc:
        out["sat_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:400])
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="A1 of session 5, part A: one call in this process (command 'worker').")
    ap.add_argument("command", choices=("worker",))
    ap.add_argument("--task", required=True, help="the task as JSON")
    ap.add_argument("--out", required=True, help="where the result is written (JSON)")
    ap.add_argument("--mem-bytes", type=int, default=MEMORY_LIMIT_BYTES, help="limit of the address space (0 = none)")
    args = ap.parse_args(argv)
    return _worker(json.loads(args.task), args.out, args.mem_bytes)


if __name__ == "__main__":
    sys.exit(main())
