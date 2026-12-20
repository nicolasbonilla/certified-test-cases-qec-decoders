#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
session4.py -- the session driver of PLAN_SESION_4.md (written 2026-11-20, after the plan's corrections of the same
day and before anything of session 4 ran).  One command per step of vm/run_session4.sh, in the plan's order:

  declaration   reads SESSION4_EARLIER_RUNS.txt (the run script's declaration of earlier runs of session 4,
                plan section 1) and prints the number declared (0 for a first run)
  check-inputs  plan section 0: PLAN_SESION_4.md must be the pinned file (PLAN4_SHA256, printed after the last
                entry of its section 7); the five session-3 files of session3_inputs/ (SHA-256 pinned in
                search4.py), the 490 cases and the 48 images; the session-1 and session-2 files of sessions 1-3
                (s3_common.check_input_files); rule 1 PASS for the Accurate model and its margin; the prior of rule 3
                (session 3's 48 plus an earlier run of session 4, refused when declared and absent)
  port-check    step 01, after the self-checks: the 32-bit port against my copy on 1,000 inputs per basis
                (search4.port_check; plan section 2); exit 15 when a limit is exceeded, 4 when the zero syndrome
                gives a correction (stop rule 2)
  search        plan sections 1 and 2: search4.run_search4 (stop rule 2 first, the families S, T, D, A, B, the
                screen, the re-evaluations, the ledger, the checks after the search, the hits and the file for
                NVIDIA's module); its exit codes are passed on
  nvidia-rows   only with hits: checks the file of hits for NVIDIA's module (hit rows only, no all-zero row) and
                records the passes it PLANS for NVIDIA's code (nvidia_plan.json; nothing is counted yet)
  nvidia-passes after NVIDIA's module and confirm_hits.py ran (or tried to): counts apart, never in the ledger of
                rule 3, the passes that NVIDIA's own records say were made (ref_nvidia/MANIFEST.json and each
                case.json: rows x runs with status ok, the compile warm-ups, the runs that did not finish) and
                confirm_hits.py's passes of my copy (its summary); idempotent (review round 2, R2-R2-r1-m1)
  r43           plan section 3, R4.3 (s4_rule4.run_r43): the rigorous certificate, 180 minutes, fewest faults first;
                with --s3-dir it also makes family D's fault-injection check on the hits of family D that the
                search's own check did not cover (review round 2, R2-R2-r1-m4)
  r44           plan section 3, R4.4 (s4_rule4.run_r44): exact matching at each p, up to 24 events when the memory
                allows, 20 minutes, in R4.3's order
                (both: an earlier run's checkpoint of the step that travelled in session4_prior/ is used when it
                fits, item by item for the same members, so that a hit left 'not decided' can be demonstrated in a
                later run without new candidates and without making the earlier certificates again)
  summarize     s4_summary.py: the verdicts, rule 5(a), rule 3, session4_summary.json, SESSION4_SUMMARY.txt

Folders inside --out: search/ (search4.py's outputs, the ledger of rule 3, the passes that are not candidates),
port_check.json, nvidia_plan.json, ref_nvidia/ and confirm_nvidia/ (written by reference_dump.py and
confirm_hits.py, run by the run script), rule4/ (R4.3, R4.4), session4_summary.json, SESSION4_SUMMARY.txt.

Exit codes of the commands: 0 done; 1 error; 2 refused (inputs, pins, checkpoint) or usage; 3 nothing to do
(no hit); 4 stop rule 2; 5 a defect (a check of the plan, a certificate module, the two paths); 6 not finished
(signal or time limit; the checkpoint is written); 8 the search found hits; 15 the 32-bit screen disagrees with my
copy.  summarize: 0 no hit, 14 no hit file after the search had started counting (whether there are hits is not
known; review round 3), 20 hits none demonstrated, 21 rule 5(a) holds, 11 a real difference or stop rule 2, 13 a
defect, 15 the screen disagrees (or the code the run script stopped with, --stop-code).  Nothing from NVIDIA is
imported.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

from _util import log, read_json, sha256_file, write_json

# ---- pinned before the run --------------------------------------------------------------------------------------
# PLAN_SESION_4.md as it stands after the last entry of its section 7 (2026-11-20).  A change of the plan changes
# this value: the session refuses to start until the code pins the new text (plan section 0).
PLAN4_SHA256 = "0ef808920f5d2e307fedbc7c8e38d9a4b3ce55e2554a10010ccd63655e786305"
# REGLAS_DE_PARADA.md as accepted (information here: rules_gate.py checks the author's acceptance)
RULES_SHA256_KNOWN = "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"
DECLARATION_NAME = "SESSION4_EARLIER_RUNS.txt"
DECLARATION_KEY = "earlier_runs_of_session4"
# PLAN_SESION_4.md section 5: the step limits in minutes, 540 in all; time a step does not use is not moved
STEP_LIMITS_MIN = (("00 set-up and the checks of the inputs", 15), ("01 self-checks and the port check", 30),
                   ("02 the search", 240), ("03 NVIDIA's set-up and R4.2 (only with hits)", 45), ("04 R4.3", 180),
                   ("05 R4.4", 20), ("06 the summary", 10))
SEARCH_DIR = "search"
SEARCH_TAG = "s4_accurate_d13"          # search4.DEFAULT_TAG (not imported where torch is not needed; a self-check)
PASSES_NAME = "s4_passes_not_candidates.json"   # search4.PASSES_NAME (the same)
PORT_CHECK_FILE, NVIDIA_PLAN_FILE = "port_check.json", "nvidia_plan.json"
NVIDIA_PASSES_PER_ROW = 5               # fp64, asshipped, asshipped_nocompile, the unmodified program twice (per p)
EMULATION_MAX_DISTINCT = 600            # confirm_hits.py's 16-bit emulation (information) only up to this many hits

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING, EXIT_RULE2, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 3, 4, 5, 6
EXIT_HITS, EXIT_SCREEN = 8, 15


class Refused(Exception):
    """An input, a pin or a declaration is not what the plan fixes: nothing is evaluated (exit code 2)."""


# ----------------------------------------------------------------------------
# the declaration of earlier runs, the plan's pin
# ----------------------------------------------------------------------------

def parse_declaration(text):
    """The number of earlier runs of session 4 declared in SESSION4_EARLIER_RUNS.txt: one line
    'earlier_runs_of_session4: N' (N >= 0); lines starting with '#' and empty lines are ignored.  Anything else is
    refused (ValueError): the run script then does not start."""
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


def check_plan(path):
    """SHA-256 of PLAN_SESION_4.md; Refused unless it is the pinned file."""
    if not path or not os.path.isfile(path):
        raise Refused("PLAN_SESION_4.md is not found (%r): the session cannot be tied to its plan" % (path,))
    got = sha256_file(path)
    if got != PLAN4_SHA256:
        raise Refused("PLAN_SESION_4.md has SHA-256 %s, but the code pins %s (the text after the last entry of its "
                      "section 7): a changed plan needs the code to pin it first" % (got, PLAN4_SHA256))
    return got


def _search_dir(out):
    d = os.path.join(out, SEARCH_DIR)
    os.makedirs(d, exist_ok=True)
    return d


def _prior_dir(path):
    return path if (path and os.path.isdir(path)) else None


def _load_accurate(path):
    import s3_common as C
    if not path or not os.path.isfile(path):
        raise Refused("the Accurate weight file is not given or not found (%r)" % (path,))
    return C.load_model(path, "accurate", C.ACCURATE_SHA256)        # registered for certify_interval as 'accurate'


# ----------------------------------------------------------------------------
# R4.3's memory guard (2026-11-20, after the first run of session 4; an implementation choice, not in the plan)
# ----------------------------------------------------------------------------
# In the first run the R4.3 process was killed by the machine (exit code 137 after 33 min of its 180, no time limit
# had fired) after 311 certificates, all kept in its checkpoint: its memory grew with every certificate (Kaggle's
# machine has about 30 GB).  Where the memory goes is not established (nothing in this folder keeps it; a native
# library is the likely place).  The guard: the R4.3 process stops cleanly (C.Stop of kind 'memory': the checkpoint
# and r43_results.json are written, exit code 6, the cut says 'stopped by a memory') when its resident memory passes
# R43_RSS_LIMIT_BYTES_MAX (or R43_RSS_LIMIT_FRACTION of the machine's memory, the smaller), or when the machine's
# available memory falls below R43_MEM_AVAILABLE_FLOOR_BYTES; vm/run_session4.sh then starts the step again inside
# the same 180 minutes.  The checkpoint carries every finished certificate (s3_common.Checkpoint, R4.3's own
# fingerprint, which does not cover this file), so no finished certificate is made twice and no verdict depends on a
# restart.  What a stop by the guard costs (s4_rule4.py is unchanged, so this is said, not mended): a certificate cut
# inside is made again from its start, and its partial rigorous pass stays counted in 'r43_passes' (so r43_passes can
# exceed twice the certificates); its seconds are not added to 'r43_seconds' (at most one certificate, about 6 s, per
# stop); the up to REEVAL_CHUNK - 1 hits already re-evaluated (and checked by two paths) for later certificates are
# re-evaluated and checked again by the next start, and counted again in 'rule4_reevaluation'.  Each start writes
# rule4/r43_starts.json (its passes, its finished certificates, its memory), which the run script reads.  Neither
# s4_rule4.py nor any file of a fingerprint is changed.
R43_RSS_LIMIT_BYTES_MAX = 14 * 2 ** 30
R43_RSS_LIMIT_FRACTION = 0.45
R43_RSS_HEADROOM_BYTES = 3 * 2 ** 30              # the limit is never less than the memory at start plus this
R43_RSS_LIMIT_FRACTION_HARD = 0.75                # ... nor more than this share of the machine's memory
R43_MEM_AVAILABLE_FLOOR_BYTES = 3 * 2 ** 30
R43_MEMORY_CHECK_EVERY_S = 1.0
R43_MEMORY_STOP_KIND = "memory"
R43_MEMORY_CUT_PREFIX = "stopped by a memory"     # s4_rule4.run_r43 writes the cut 'stopped by a <kind>: <reason>'


def _proc_field_bytes(path, field, text=None):
    """The value of 'field:' (in kB) of /proc/meminfo or /proc/self/status, in bytes; None when it cannot be read."""
    if text is None:
        try:
            with open(path, "r", encoding="ascii", errors="replace") as f:
                text = f.read()
        except OSError:
            return None
    for line in str(text).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == field + ":":
            try:
                v = int(parts[1])
            except ValueError:
                return None
            unit = parts[2].lower() if len(parts) > 2 else "b"
            return v * (1024 if unit == "kb" else 1)
    return None


def rss_bytes(status_text=None):
    return _proc_field_bytes("/proc/self/status", "VmRSS", status_text)


def mem_available_bytes(meminfo_text=None):
    return _proc_field_bytes("/proc/meminfo", "MemAvailable", meminfo_text)


def r43_memory_limits(rss_at_start=None, meminfo_text=None):
    """The guard's two numbers: the resident-memory limit of the R4.3 process and the floor of the machine's
    available memory.  The limit: the smaller of R43_RSS_LIMIT_BYTES_MAX and R43_RSS_LIMIT_FRACTION of MemTotal
    (R43_RSS_LIMIT_BYTES_MAX when MemTotal cannot be read); raised to rss_at_start + R43_RSS_HEADROOM_BYTES when the
    process already holds more at start (so that a start can always make certificates), but never above
    R43_RSS_LIMIT_FRACTION_HARD of MemTotal."""
    total = _proc_field_bytes("/proc/meminfo", "MemTotal", meminfo_text)
    limit = R43_RSS_LIMIT_BYTES_MAX if not total else min(R43_RSS_LIMIT_BYTES_MAX, int(R43_RSS_LIMIT_FRACTION * total))
    if rss_at_start is not None:
        limit = max(limit, int(rss_at_start) + int(R43_RSS_HEADROOM_BYTES))
        if total:
            limit = min(limit, int(R43_RSS_LIMIT_FRACTION_HARD * total))
    return {"rss_limit_bytes": int(limit), "mem_total_bytes": total, "rss_at_start_bytes": rss_at_start,
            "mem_available_floor_bytes": int(R43_MEM_AVAILABLE_FLOOR_BYTES)}


class MemoryGuardClock(object):
    """s3_common.Clock with R4.3's memory guard: check() (called inside a certificate, between batches of library
    calls) and check_signal() (between certificates) first do what the clock does (signal, time limit), then, at most
    once every R43_MEMORY_CHECK_EVERY_S seconds, read the process's resident memory and the machine's available
    memory and raise s3_common.Stop(kind='memory') when the first passes rss_limit or the second falls below
    avail_floor.  remaining_min(), minutes() and limit are the clock's.  The peak seen and the number of checks are
    kept (information); a line is logged at every new whole GB of resident memory."""

    def __init__(self, clock, rss_limit, avail_floor, rss_reader=rss_bytes, avail_reader=mem_available_bytes,
                 every_s=R43_MEMORY_CHECK_EVERY_S, now=None):
        import time as _time
        self._c = clock
        self.limit = clock.limit
        self.rss_limit = int(rss_limit)
        self.avail_floor = int(avail_floor)
        self._rss, self._avail = rss_reader, avail_reader
        self.every = float(every_s)
        self._now = now or _time.time
        self._last = None
        self.peak_rss = 0
        self.checks = 0
        self._logged_gb = 0

    def _memory(self):
        import s3_common as C
        t = self._now()
        if self._last is not None and t - self._last < self.every:
            return
        self._last = t
        self.checks += 1
        rss = self._rss()
        avail = self._avail()
        if rss is not None:
            self.peak_rss = max(self.peak_rss, int(rss))
            gb = int(rss // 2 ** 30)
            if gb > self._logged_gb:
                self._logged_gb = gb
                log("R4.3 memory guard: the process holds %.2f GB (limit %.2f GB; machine's available memory %s)"
                    % (rss / 2.0 ** 30, self.rss_limit / 2.0 ** 30,
                       "unknown" if avail is None else "%.2f GB" % (avail / 2.0 ** 30,)))
            if rss > self.rss_limit:
                # short on purpose: the cut is repeated in the reason of every hit not reached
                raise C.Stop("R4.3's memory guard: the process holds %.2f GB, above its limit of %.2f GB"
                             % (rss / 2.0 ** 30, self.rss_limit / 2.0 ** 30), kind=R43_MEMORY_STOP_KIND)
        if avail is not None and avail < self.avail_floor:
            raise C.Stop("R4.3's memory guard: %.2f GB available, below the floor of %.2f GB"
                         % (avail / 2.0 ** 30, self.avail_floor / 2.0 ** 30), kind=R43_MEMORY_STOP_KIND)

    def check(self):
        self._c.check()
        self._memory()

    def check_signal(self):
        self._c.check_signal()
        self._memory()

    def minutes(self):
        return self._c.minutes()

    def remaining_min(self):
        return self._c.remaining_min()

    def info(self):
        return {"rss_limit_bytes": self.rss_limit, "mem_available_floor_bytes": self.avail_floor,
                "peak_rss_bytes": int(self.peak_rss), "checks": int(self.checks), "every_s": self.every}


R43_STARTS_FILE = "r43_starts.json"               # in <out>/rule4/ (s4_rule4.RULE4_DIR, a self-check)


def _utc_now():
    import time as _time
    return _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime())


def record_r43_start(rule4_dir, code, res, passes_made, clock, lim, memory_stop, started_utc):
    """Appends this start of the R4.3 step to <rule4_dir>/r43_starts.json ({'starts': [...], 'last': {...}}, read by
    vm/run_session4.sh): its exit code, whether the memory guard stopped it, its R4.3 passes and its finished
    certificates (passes // 2: a finished certificate makes the rigorous pass and the 1e-13 one; a certificate cut by
    the guard or by R4.3's budget makes only the first), the hits decided after it, the guard's limits and the peak of
    the process's memory.  Returns the record."""
    os.makedirs(rule4_dir, exist_ok=True)
    path = os.path.join(rule4_dir, R43_STARTS_FILE)
    d = {"starts": []}
    if os.path.isfile(path):
        try:
            old = read_json(path)
            if isinstance(old, dict) and isinstance(old.get("starts"), list):
                d = old
        except (OSError, ValueError):
            pass
    rec = {"start": len(d["starts"]) + 1, "started_utc": started_utc, "ended_utc": _utc_now(), "exit_code": int(code),
           "stopped_by_the_memory_guard": bool(memory_stop), "cut": res.get("cut"),
           "r43_passes_in_this_start": int(passes_made),
           "certificates_finished_in_this_start": max(0, int(passes_made)) // 2,
           "hits_decided_after_this_start": int(res.get("n_hits") or 0) - int(res.get("not_reached") or 0),
           "n_hits": res.get("n_hits"), "memory": clock.info(), "limits": lim}
    d["starts"].append(rec)
    d["last"] = rec
    write_json(path, d)
    return rec


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------

def cmd_declaration(args):
    if not args.file or not os.path.isfile(args.file):
        print("REFUSED: the declaration of earlier runs (%s) is missing: the code dataset must carry it (kaggle/"
              "PASOS_KAGGLE_S4.md, paso 1)" % (args.file,))
        return EXIT_USAGE
    with open(args.file, "r", encoding="utf-8") as f:
        try:
            n = parse_declaration(f.read())
        except ValueError as exc:
            print("REFUSED: %s" % (exc,))
            return EXIT_USAGE
    print(n)
    return EXIT_OK


def cmd_check_inputs(args):
    import search4 as S4
    import s3_common as C
    plan_sha = check_plan(args.plan)
    rules_sha = sha256_file(args.rules) if (args.rules and os.path.isfile(args.rules)) else None
    s3 = S4.check_session3_inputs(args.s3_dir)
    cases = S4.load_cases(os.path.join(args.s3_dir, "section1_results.json"), check_counts=True)
    ref = S4.load_transfer_reference(os.path.join(args.s3_dir, "transfer_results.json"), d=S4.PLAN_D)
    s12 = C.check_input_files(args.s1_dir, args.s2_dir)
    cs = read_json(os.path.join(args.s1_dir, "compare_accurate_d13_summary.json"))
    m = (cs.get("margins") or {}).get("accurate_d13_T13")
    if cs.get("rule1") != "PASS" or m is None or float(m) != float(S4.MARGIN_ACCURATE):
        raise Refused("compare_accurate_d13_summary.json: RULE 1 %r, margin %r (the plan's margin is %r)"
                      % (cs.get("rule1"), m, S4.MARGIN_ACCURATE))
    pdir = _prior_dir(args.s4_prior_dir)
    cfg = S4.make_config(out=_search_dir(args.out), s3_inputs_dir=args.s3_dir, s1_dir=args.s1_dir, s2_dir=args.s2_dir,
                         s4_prior_dir=pdir, earlier_run_declared=int(args.earlier_runs) > 0,
                         earlier_runs=int(args.earlier_runs))
    # the prior of rule 3 with every guard across runs (round 2: a checkpoint without its ledger, an older ledger, a
    # ledger that does not count the declared number of runs): refused here, in step 00, before anything else runs
    prior, info = S4.prior_evaluations4(cfg, S4.ACCURATE_SHA256)
    prior_files = {}
    if pdir:
        for name in sorted(os.listdir(pdir)):
            full = os.path.join(pdir, name)
            if os.path.isfile(full):
                prior_files[name] = sha256_file(full)
    rep = {"plan_sha256": plan_sha, "plan_sha256_pinned": PLAN4_SHA256, "rules_sha256": rules_sha,
           "rules_sha256_known": RULES_SHA256_KNOWN, "rules_sha256_is_the_known_one": rules_sha == RULES_SHA256_KNOWN,
           "session3_inputs": s3, "sessions_1_2_inputs": s12, "cases": len(cases),
           "cases_per_basis": dict((b, sum(1 for c in cases if c["basis"] == b)) for b in S4.BASES),
           "three_fault_cases": sum(1 for c in cases if c["n_faults"] == 3), "transfer_reference_cases": len(ref),
           "rule1_accurate": cs.get("rule1"), "margin_accurate": float(m), "earlier_runs_declared": int(args.earlier_runs),
           "prior_of_rule3": prior, "prior_info": info, "session4_prior_files_sha256": prior_files,
           "checked_utc": S4._now()}
    write_json(os.path.join(args.out, "inputs_check.json"), rep)
    print("PLAN_SESION_4.md SHA-256 %s (the pinned value)" % (plan_sha,))
    print("REGLAS_DE_PARADA.md SHA-256 %s (%s)" % (rules_sha, "the accepted file" if rules_sha == RULES_SHA256_KNOWN else
                                                    "NOT the file known at the time of writing; rules_gate.py decides"))
    print("session-3 inputs: %s" % (", ".join("%s %s" % (k, v[:12]) for k, v in sorted(s3.items())),))
    print("cases: %d (%s); three-fault cases %d; session 3's images at d = 13: %d"
          % (len(cases), rep["cases_per_basis"], rep["three_fault_cases"], len(ref)))
    print("sessions 1-2 inputs: %d files with their pinned SHA-256; rule 1 of the Accurate model: %s, margin %r"
          % (len(s12), cs.get("rule1"), float(m)))
    print("rule 3, Accurate model: prior %d (session 3: %d; earlier runs of session 4: %d evaluations, %s run(s) that "
          "tested candidates; declared earlier runs: %d)%s"
          % (prior, info.get("session3_prior"), info.get("earlier_session4_evaluations"), info.get("earlier_session4_runs"),
             int(args.earlier_runs), "; NOTE: " + info["note"] if info.get("note") else ""))
    if info.get("earlier_session4_checkpoint"):
        ck = info["earlier_session4_checkpoint"]
        print("the earlier run's checkpoint: ledger total at its save %s <= the prior %d (stopped by: %s)"
              % (ck.get("ledger_total_at_save"), prior, ck.get("stopped_by")))
    for name, sha in sorted(prior_files.items()):
        print("session4_prior/%s: SHA-256 %s" % (name, sha))
    print("RESULT: INPUTS OK")
    return EXIT_OK


def cmd_port_check(args):
    import search4 as S4                # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
    import screen_torch
    net = _load_accurate(args.accurate)
    try:
        scr = screen_torch.TorchScreen(net, device="auto", require_gpu=bool(args.require_gpu))
    except screen_torch.ScreenSetupError as exc:
        raise Refused("the 32-bit screen cannot be built as the plan fixes it: %s" % (exc,))
    states = {}
    for b in S4.BASES:
        st = S4.build_state(S4.PLAN_D, S4.PLAN_T, b)
        if st.circuit_sha256 != S4.D13_CIRCUITS[b] or st.n_mech != S4.PLAN_S_COUNTS[b]:
            raise Refused("basis %s: the d = 13 circuits are not session 3's (%r, %d mechanisms)" % (b, st.circuit_sha256,
                                                                                                    st.n_mech))
        states[b] = st
    passes = S4.PassCounter(os.path.join(_search_dir(args.out), S4.PASSES_NAME))
    rep = S4.port_check(net, scr, states=states, cfg=S4.make_config(out=_search_dir(args.out)),
                        out_path=os.path.join(args.out, PORT_CHECK_FILE), passes=passes)
    passes.save()
    zero = dict((b, v.get("zero_syndrome_decisions_on")) for b, v in rep["bases"].items())
    nonfinite = dict((b, int(v.get("non_finite_screen_logits") or 0)) for b, v in rep["bases"].items())
    print("port check: passed %s; screen %s; zero syndrome (decisions equal to 1): %s; screen logits not finite: %s"
          % (rep["passed"], dict((k, rep["screen"].get(k)) for k in ("device", "dtype", "gpu_name", "tf32_probe_exact")),
             zero, nonfinite))
    # my copy's rule 2 first; then a port that is not finite (it cannot pass or fail rule 2: it disagrees with my
    # copy, exit 15; review round 2, R1-R1-M2); then a correction of the port (rule 2); then the limits
    if any(int((v or {}).get("my_copy_f64") or 0) > 0 for v in zero.values()):
        print("RESULT: STOP RULE 2: a correction on the zero syndrome (my copy)")
        return EXIT_RULE2
    if any(n > 0 for n in nonfinite.values()):
        print("RESULT: SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (step 01's port check: screen logits "
              "that are not finite)")
        return EXIT_SCREEN
    if any(int((v or {}).get("screen") or 0) > 0 for v in zero.values()):
        print("RESULT: STOP RULE 2: a correction on the zero syndrome (the port)")
        return EXIT_RULE2
    if not rep["passed"]:
        print("RESULT: SESSION STOPPED: THE 32-BIT SCREEN DISAGREES WITH MY COPY (step 01's port check)")
        return EXIT_SCREEN
    print("RESULT: PORT CHECK PASSED")
    return EXIT_OK


def cmd_search(args):
    check_plan(args.plan)
    import search4 as S4                # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
    import screen_torch
    net = _load_accurate(args.accurate)
    try:
        scr = screen_torch.TorchScreen(net, device="auto", require_gpu=bool(args.require_gpu))
    except screen_torch.ScreenSetupError as exc:
        raise Refused("the 32-bit screen cannot be built as the plan fixes it: %s" % (exc,))
    S4.install_sigterm()
    cfg = S4.make_config(out=_search_dir(args.out), s3_inputs_dir=args.s3_dir, s1_dir=args.s1_dir, s2_dir=args.s2_dir,
                         s4_prior_dir=_prior_dir(args.s4_prior_dir), earlier_run_declared=int(args.earlier_runs) > 0,
                         earlier_runs=int(args.earlier_runs), time_limit_min=float(args.time_limit_min or 0.0),
                         extra={"plan_sha256": PLAN4_SHA256, "earlier_runs_declared": int(args.earlier_runs)})
    code, summary = S4.run_search4(net, scr, cfg)
    log("search: exit code %s; finished %s; hits %s" % (code, summary.get("finished"), summary.get("hits_total")))
    return int(code)


def nvidia_plan(out, tag=None, passes=None):
    """The file of hits for NVIDIA's module (written by the search only when there are hits), checked: its .npz
    has the SHA-256 its .json states, every basis has n_rows rows, no row is the all-zero syndrome (the author's yes
    covers the hits only).  Records the passes PLANNED for NVIDIA's code (rows x bases x p x 5) and for
    confirm_hits.py; NOTHING is added to the pass counter here: NVIDIA's code has not run yet (no graphics card, a
    failed clone or a cut would make such a record false).  The passes are counted after the runs, from NVIDIA's own
    records, by nvidia_passes() (review round 2, R2-R2-r1-m1).  A defect is also written into nvidia_plan.json, so
    that the summary sees it.  Returns (exit code, plan dict): 3 without hits, 5 on a defect.  ('passes' is accepted
    for the callers of round 1 and not used.)"""
    import numpy as np
    tag = tag or SEARCH_TAG
    sd = _search_dir(out)
    meta_path = os.path.join(sd, "%s_hits_for_nvidia.json" % (tag,))
    npz = os.path.join(sd, "%s_hits_for_nvidia.npz" % (tag,))
    plan_path = os.path.join(out, NVIDIA_PLAN_FILE)
    if not (os.path.isfile(meta_path) and os.path.isfile(npz)):
        plan = {"run": False, "reason": "no file of hits for NVIDIA's module (the search found no hit): NVIDIA's code is "
                                        "not downloaded or run"}
        write_json(plan_path, plan)
        return EXIT_NOTHING, plan

    def defect(text):
        plan = {"run": False, "defect": text}
        write_json(plan_path, plan)
        return EXIT_DEFECT, plan

    meta = read_json(meta_path)
    sha = sha256_file(npz)
    if sha != meta.get("file_sha256"):
        return defect("the .npz has SHA-256 %s, its .json says %s" % (sha, meta.get("file_sha256")))
    bases = list(meta.get("bases") or [])
    n_rows = int(meta.get("n_rows") or 0)
    with np.load(npz, allow_pickle=False) as z:
        for b in bases:
            dets = np.asarray(z["dets_" + b])
            if dets.shape[0] != n_rows:
                return defect("basis %s has %d rows, the .json says %d" % (b, dets.shape[0], n_rows))
            if (dets.reshape(n_rows, -1).sum(axis=1) == 0).any():
                return defect("basis %s holds an all-zero row: NVIDIA's code must run on hits only (PLAN_SESION_4.md "
                              "section 3)" % (b,))
    distinct = int(sum(int(v) for v in (meta.get("hits_sent_per_basis") or {}).values()))
    emulation = distinct <= EMULATION_MAX_DISTINCT
    plan = {"run": True, "file": os.path.basename(npz), "file_sha256": sha, "bases": ",".join(bases), "n_rows": n_rows,
            "distinct_hits_sent": distinct, "hits_per_basis": meta.get("hits_per_basis"),
            "hits_sent_per_basis": meta.get("hits_sent_per_basis"), "truncated": meta.get("truncated"),
            "emulation": bool(emulation),
            "emulation_note": ("confirm_hits.py's 16-bit emulation is information only; it is skipped above %d distinct "
                               "hits to keep R4.2 within its 45 minutes" % (EMULATION_MAX_DISTINCT,)),
            "nvidia_passes_planned": n_rows * len(bases) * 2 * NVIDIA_PASSES_PER_ROW,
            "nvidia_passes_planned_meaning": ("rows x bases x 2 p x 5 (fp64, asshipped, asshipped_nocompile, the "
                                              "unmodified program with and without torch.compile), plus the compile "
                                              "warm-ups: a PLAN; what ran is counted from NVIDIA's own records after "
                                              "the runs (session4.py nvidia-passes), apart, never in the ledger"),
            "passes_counted": {}}
    old = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if old.get("file_sha256") == sha and isinstance(old.get("passes_counted"), dict):
        plan["passes_counted"] = old["passes_counted"]          # a re-run of this step: what was counted stays
    write_json(plan_path, plan)
    return EXIT_OK, plan


def _passes_add(path, adds):
    """Adds counts to the pass counter file (search4.PassCounter's format, without importing torch)."""
    import time as _t
    now = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())
    d = read_json(path) if os.path.isfile(path) else {
        "counts": {}, "meaning": "forward passes that are not candidates of rule 3 (re-evaluations, checks, R4.3, "
                                 "NVIDIA's rows); never added to the ledger, never refused by its guard",
        "created_utc": now}
    counts = dict((str(k), int(v)) for k, v in (d.get("counts") or {}).items())
    for k, v in adds.items():
        if int(v):
            counts[str(k)] = int(counts.get(str(k), 0)) + int(v)
    d["counts"] = counts
    d["updated_utc"] = now
    write_json(path, d)
    return counts


def nvidia_count_from_records(out):
    """What NVIDIA's code and confirm_hits.py's copy of mine did, from their own records (reads files only):
      nvidia_hooked_rows               rows x NVIDIA's hooked runs with status ok (fp64, asshipped, asshipped_nocompile;
                                       per p and basis; rows = test rows + auxiliary rows, the latter 0 in session 4)
      nvidia_unmodified_program_rows   rows x bases of each run of NVIDIA's unmodified program with status ok
      nvidia_compile_warmup_rows       1 per compiled hooked run with status ok (reference_dump.py's warm-up on the
                                       first row, a hit) and 1 per basis of each compiled unmodified run with status
                                       ok (NVIDIA's own _maybe_warmup_compile, logical_error_rate.py:561-569,
                                       called once per evaluation at :1374, on its first row, a hit)
      nvidia_runs_not_finished         runs or attempts of NVIDIA's code that did not finish (rows not known; each
                                       at most the hits' rows): a count of runs, not of rows
      confirm_hits_my_copy_f64         my copy on the distinct hits (once per basis, confirm_hits.py's summary)
      confirm_hits_emulation_fp16      my 16-bit emulation on them, when confirm_hits.py ran it
    Returns (counts, notes)."""
    counts = {"nvidia_hooked_rows": 0, "nvidia_unmodified_program_rows": 0, "nvidia_compile_warmup_rows": 0,
              "nvidia_runs_not_finished": 0, "confirm_hits_my_copy_f64": 0, "confirm_hits_emulation_fp16": 0}
    notes = []
    ref = os.path.join(out, "ref_nvidia")
    man_path = os.path.join(ref, "MANIFEST.json")
    if os.path.isfile(man_path):
        man = read_json(man_path)
        for case in (man.get("cases") or []):
            cpath = os.path.join(ref, case, "case.json")
            if not os.path.isfile(cpath):
                notes.append("case %s has no case.json" % (case,))
                continue
            info = read_json(cpath)
            bases = info.get("bases") or {}
            for b, binfo in sorted(bases.items()):
                for name, st in sorted((binfo.get("variants") or {}).items()):
                    for k in ("error_of_the_attempt_with_the_configured_batch", "error_of_the_attempt_on_cuda"):
                        if (st or {}).get(k):
                            counts["nvidia_runs_not_finished"] += 1
                    if (st or {}).get("status") == "ok":
                        rows = int(st.get("n_shots") or 0) + int(st.get("n_aux") or 0)
                        counts["nvidia_hooked_rows"] += rows
                        if bool(st.get("torch_compile", name == "asshipped")):
                            counts["nvidia_compile_warmup_rows"] += 1
                    elif (st or {}).get("status") != "skipped":         # 'skipped': NVIDIA's code was not started
                        counts["nvidia_runs_not_finished"] += 1
            n_bases = len(bases)
            for tag, r in sorted((info.get("runner_unmodified") or {}).items()):
                r = r or {}
                for att in (r.get("attempts") or []):
                    if (att or {}).get("status") not in ("ok", "skipped"):
                        counts["nvidia_runs_not_finished"] += 1
                if r.get("status") == "ok":
                    n = r.get("n_shots")
                    if n is None:
                        n = max([int((st or {}).get("n_shots") or 0) for binfo in bases.values()
                                 for st in (binfo.get("variants") or {}).values()] + [0])
                    counts["nvidia_unmodified_program_rows"] += int(n) * n_bases
                    if str(tag) == "compile1":
                        counts["nvidia_compile_warmup_rows"] += n_bases
    else:
        notes.append("NVIDIA's module left no MANIFEST.json: nothing of NVIDIA's is counted (it did not run, or left no "
                     "record)")
    cpath = os.path.join(out, "confirm_nvidia", "confirm_summary.json")
    if os.path.isfile(cpath):
        cs = read_json(cpath)
        per_basis = {}
        for key, R in (cs.get("cases") or {}).items():
            mine = ((R or {}).get("runs") or {}).get("mine_f64") or {}
            if mine.get("distinct_rows_computed") is not None:
                b = str((R or {}).get("basis"))
                per_basis[b] = max(per_basis.get(b, 0), int(mine["distinct_rows_computed"]))
        counts["confirm_hits_my_copy_f64"] = int(sum(per_basis.values()))
        if cs.get("lp_mode"):
            counts["confirm_hits_emulation_fp16"] = int(sum(per_basis.values()))
    elif os.path.isfile(man_path):
        notes.append("confirm_hits.py wrote no summary (it was not run, or was cut): its passes of my copy are not "
                     "counted")
    return counts, notes


def nvidia_passes(out):
    """Counts apart (never in the ledger of rule 3) what nvidia_count_from_records() finds, adding to the pass
    counter only what was not counted by an earlier call (idempotent: the counted values are kept in
    nvidia_plan.json).  Returns (exit code, dict): 3 when NVIDIA's step was not planned (no hit)."""
    plan_path = os.path.join(out, NVIDIA_PLAN_FILE)
    plan = read_json(plan_path) if os.path.isfile(plan_path) else {}
    if not plan.get("run"):
        return EXIT_NOTHING, {"reason": "NVIDIA's step was not planned (no hit, or a defect of the file of hits)"}
    counts, notes = nvidia_count_from_records(out)
    done = dict((str(k), int(v)) for k, v in (plan.get("passes_counted") or {}).items()) \
        if isinstance(plan.get("passes_counted"), dict) else {}
    adds = {}
    for k, v in counts.items():
        delta = int(v) - int(done.get(k, 0))
        if delta > 0:
            adds[k] = delta
        elif delta < 0:
            notes.append("%s: the records now give %d, %d were counted before (nothing is subtracted)" % (k, v, done[k]))
    total = _passes_add(os.path.join(_search_dir(out), PASSES_NAME), adds)
    for k, v in counts.items():
        done[k] = max(int(v), int(done.get(k, 0)))
    plan["passes_counted"] = done
    plan["passes_notes"] = notes
    write_json(plan_path, plan)
    return EXIT_OK, {"counted_from_the_records": counts, "added_now": adds, "counter": total, "notes": notes}


def cmd_nvidia_passes(args):
    code, res = nvidia_passes(args.out)
    if code == EXIT_NOTHING:
        print("NOTHING TO COUNT: %s" % (res["reason"],))
        return code
    print("NVIDIA'S PASSES (from its own records; counted apart, never in the ledger of rule 3): %s; added now: %s%s"
          % (json.dumps(res["counted_from_the_records"], sort_keys=True), json.dumps(res["added_now"], sort_keys=True),
             "" if not res["notes"] else "; notes: " + " | ".join(res["notes"])))
    return EXIT_OK


def cmd_nvidia_rows(args):
    code, plan = nvidia_plan(args.out)
    if code == EXIT_NOTHING:
        print("NO HIT: %s" % (plan["reason"],))
    elif code == EXIT_DEFECT:
        print("DEFECT: %s" % (plan.get("defect"),))
    else:
        print("NVIDIA'S MODULE ON THE HITS: %d rows per basis, bases %s, %d distinct hits sent, emulation %s"
              % (plan["n_rows"], plan["bases"], plan["distinct_hits_sent"], plan["emulation"]))
    return code


def _rule4_inputs(args):
    import search4 as S4
    sd = _search_dir(args.out)
    path = os.path.join(sd, "%s_hits.json" % (S4.DEFAULT_TAG,))
    if not os.path.isfile(path):
        return None, None
    hits = S4.load_hits(sd, S4.DEFAULT_TAG)
    try:
        summary = read_json(os.path.join(sd, "%s_summary.json" % (S4.DEFAULT_TAG,)))
    except (OSError, ValueError):
        summary = {}                     # then every hit is checked by two paths in the R4.3 step
    return hits, summary


def _write_defect(out, name, exc):
    d = os.path.join(out, "rule4")
    os.makedirs(d, exist_ok=True)
    write_json(os.path.join(d, name), {"defect": "%s: %s" % (type(exc).__name__, exc)})


def cmd_r43(args):
    import search4 as S4
    import s3_common as C
    import s4_rule4 as R
    hits, summary = _rule4_inputs(args)
    if not hits or not any(hits.get(b) for b in S4.BASES):
        print("NO HIT: nothing for R4.3")
        return EXIT_NOTHING
    net = _load_accurate(args.accurate)
    states = R.build_states([b for b in S4.BASES if hits.get(b)])
    passes = S4.PassCounter(os.path.join(_search_dir(args.out), S4.PASSES_NAME))
    C.install_sigterm()
    lim = r43_memory_limits(rss_at_start=rss_bytes())        # after the network, the states and the hits are loaded
    clock = MemoryGuardClock(C.Clock(float(args.time_limit_min or 0.0)), lim["rss_limit_bytes"],
                             lim["mem_available_floor_bytes"])
    log("R4.3 memory guard: the process holds %s at start; it stops cleanly above %.2f GB of resident memory, or below "
        "%.2f GB of available memory (machine's memory %s; the run script starts the step again inside its 180 minutes)"
        % ("an unknown amount" if lim["rss_at_start_bytes"] is None else "%.2f GB" % (lim["rss_at_start_bytes"] / 2.0 ** 30,),
           lim["rss_limit_bytes"] / 2.0 ** 30, lim["mem_available_floor_bytes"] / 2.0 ** 30,
           "unknown" if not lim["mem_total_bytes"] else "%.2f GB" % (lim["mem_total_bytes"] / 2.0 ** 30,)))
    passes_before = int(passes.counts().get("r43_passes", 0))
    started_utc = _utc_now()
    try:
        code, res = R.run_r43(args.out, net, "accurate", states, hits, summary, passes,
                              time_limit_min=float(args.time_limit_min or 0.0), restart=bool(args.restart),
                              clock=clock, prior_dir=_prior_dir(args.s4_prior_dir), s3_dir=args.s3_dir)
    except (R.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r43.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    log("R4.3 memory guard: peak resident memory %.2f GB over %d checks" % (clock.peak_rss / 2.0 ** 30, clock.checks))
    memory_stop = code == EXIT_NOT_FINISHED and str(res.get("cut") or "").startswith(R43_MEMORY_CUT_PREFIX)
    record_r43_start(os.path.join(args.out, R.RULE4_DIR), code, res,
                     int(passes.counts().get("r43_passes", 0)) - passes_before, clock, lim, memory_stop, started_utc)
    print("RESULT: R4.3 %s: certified %s, failed %s, not decided %s%s"
          % ("ended" if code == EXIT_OK else ("STOPPED BY ITS MEMORY GUARD" if memory_stop else "STOPPED"),
             res["certified"], res["failed"], res["not_decided"],
             "" if not res.get("cut") else " (cut: %s)" % (res["cut"],)))
    return code


def cmd_r44(args):
    import search4 as S4
    import s3_common as C
    import s4_rule4 as R
    hits, _summary = _rule4_inputs(args)
    if not hits or not any(hits.get(b) for b in S4.BASES):
        print("NO HIT: nothing for R4.4")
        return EXIT_NOTHING
    if str(args.max_events) == "auto":
        me, mem = R.max_events_from_memory(R.mem_available_bytes())
    else:
        me = int(args.max_events)
        mem = {"max_events": me, "condition": "given on the command line (%s)" % (args.max_events,)}
    log("R4.4: up to %d events (%s)" % (me, mem.get("condition")))
    states = R.build_states([b for b in S4.BASES if hits.get(b)])
    passes = S4.PassCounter(os.path.join(_search_dir(args.out), S4.PASSES_NAME))
    cache = {}

    def net_loader():
        if "net" not in cache:
            cache["net"] = _load_accurate(args.accurate)
        return cache["net"]

    C.install_sigterm()
    try:
        code, res = R.run_r44(args.out, states, hits, passes, me, memory_info=mem,
                              time_limit_min=float(args.time_limit_min or 0.0), net_loader=net_loader,
                              restart=bool(args.restart), prior_dir=_prior_dir(args.s4_prior_dir))
    except (R.Rule4Defect, C.CertificateDefect) as exc:
        _write_defect(args.out, "DEFECT_r44.json", exc)
        print("RESULT: DEFECT: %s" % (exc,))
        return EXIT_DEFECT
    print("RESULT: R4.4 %s: holds %s, does not hold %s, not decided %s%s"
          % ("ended" if code == EXIT_OK else "STOPPED", res["holds"], res["does_not_hold"], res["not_decided"],
             "" if not res.get("cut") else " (cut: %s)" % (res["cut"],)))
    return code


def cmd_summarize(args):
    import s4_summary as SUM
    args.plan_pin = PLAN4_SHA256
    code, _S = SUM.summarize(args.out, args)
    return code


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

COMMANDS = ("declaration", "check-inputs", "port-check", "search", "nvidia-rows", "nvidia-passes", "r43", "r44",
            "summarize")


def build_parser():
    ap = argparse.ArgumentParser(description="Session 4 of Idea A (PLAN_SESION_4.md).")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--out", default=None, help="the output folder of session 4 (all steps but 'declaration')")
    ap.add_argument("--file", default=None, help="declaration: SESSION4_EARLIER_RUNS.txt")
    ap.add_argument("--plan", default=None, help="PLAN_SESION_4.md (check-inputs, search)")
    ap.add_argument("--rules", default=None, help="REGLAS_DE_PARADA.md (check-inputs: its SHA-256 is recorded)")
    ap.add_argument("--s3-dir", default=None, help="session3_inputs/ of the code dataset (check-inputs, search; r43: for "
                                                   "family D's fault-injection check of the D hits the search did not "
                                                   "check)")
    ap.add_argument("--s1-dir", default=None, help="session1_inputs/ of the code dataset")
    ap.add_argument("--s2-dir", default=None, help="session2_inputs/ of the code dataset")
    ap.add_argument("--s4-prior-dir", default=None, help="optional: session4_prior/ (the ledger, and the checkpoint, of "
                                                         "the last earlier run of session 4)")
    ap.add_argument("--earlier-runs", type=int, default=0, help="the number of earlier runs of session 4 declared")
    ap.add_argument("--accurate", default=None, help="the Accurate .safetensors file")
    ap.add_argument("--require-gpu", action="store_true", help="the screen must run on a graphics card")
    ap.add_argument("--time-limit-min", type=float, default=0.0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--max-events", default="auto", help="r44: 'auto' (24 when the memory allows, else 20), or a number")
    ap.add_argument("--restart", action="store_true", help="r43, r44: move the step's checkpoint aside")
    # summarize
    ap.add_argument("--status", default="")
    ap.add_argument("--reason", default="")
    ap.add_argument("--rules-sha", default="")
    ap.add_argument("--plan-sha", default="")
    ap.add_argument("--code-hash", default="")
    ap.add_argument("--steps-tsv", default=None)
    ap.add_argument("--flags", default=None)
    ap.add_argument("--gpu", default="")
    ap.add_argument("--minutes", default="")
    ap.add_argument("--declared", default="")
    ap.add_argument("--stop-code", default="", help="summarize: the exit code the run script stops with (10, 11, 13, "
                                                    "15), empty when the steps ended: rule 3 and rule 5(a) are then "
                                                    "not decided")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "declaration":
        return cmd_declaration(args)
    if not args.out:
        print("REFUSED: --out is needed")
        return EXIT_USAGE
    os.makedirs(args.out, exist_ok=True)
    import s3_common as C
    try:
        if args.command == "check-inputs":
            return cmd_check_inputs(args)
        if args.command == "port-check":
            return cmd_port_check(args)
        if args.command == "search":
            return cmd_search(args)
        if args.command == "nvidia-rows":
            return cmd_nvidia_rows(args)
        if args.command == "nvidia-passes":
            return cmd_nvidia_passes(args)
        if args.command == "r43":
            return cmd_r43(args)
        if args.command == "r44":
            return cmd_r44(args)
        return cmd_summarize(args)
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
    except AssertionError as exc:
        traceback.print_exc()
        if "BUDGET GUARD" in str(exc):
            print("RESULT: BUDGET GUARD OF RULE 3: %s" % (exc,))
        return EXIT_ERROR


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
